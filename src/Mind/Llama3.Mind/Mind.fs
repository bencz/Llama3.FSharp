namespace Llama3.Mind

open System
open System.Buffers
open System.IO
open NodaTime
open Llama3.Storage

/// Why a mind could not be opened.
type MindError =
    /// A user or chat name that cannot name a directory.
    | InvalidName of name: string * reason: string
    /// Another owner (this process or another one) has the mind open.
    | Busy of path: string
    | Unavailable of path: string * reason: string
    /// The mind's journal is damaged on disk: the file, the byte offset and what was found.
    /// Nothing committed was changed.
    | Corrupt of file: string * offset: int64 * reason: string
    /// Committed record <c>lsn</c> is not a valid record of its kind (or could not be read back).
    | InvalidRecord of lsn: uint64 * reason: string
    /// A record this build cannot read because a newer build wrote it (an unknown kind, or a later
    /// version of a known one). Opening refuses instead of skipping truth it cannot read.
    | Unsupported of lsn: uint64 * kind: uint32 * reason: string

/// The kinds of record in a mind's journal.
module MindRecord =

    /// An episode (EpisodeCodec).
    [<Literal>]
    let Episode = 1u

/// Receives episodes in order; returning false stops the scan.
[<AbstractClass>]
type EpisodeVisitor() =
    abstract Visit: episode: Episode -> bool

/// One conversation's mind on disk: the directory <c>root/user/chat</c>, claimed for as long as the
/// mind is open, holding the mind's journal (the one truth: episodes, and later every other kind
/// of record a mind keeps) in <c>journal/</c>.
///
/// Say buffers an episode; Commit makes everything said so far durable at once (one group commit
/// per turn). Every member may be called from any thread.
[<Sealed>]
type Mind private (path: string, user: string, chat: string, claim: DirectoryClaim, journal: Journal) =

    /// Name of the journal directory inside a mind.
    static member JournalDirectory = "journal"

    /// The mind's directory (absolute).
    member _.Path = path
    member _.User = user
    member _.Chat = chat
    /// The last LSN made durable.
    member _.DurableLsn = journal.DurableLsn
    /// The last LSN appended, durable or not.
    member _.LastLsn = journal.LastLsn

    /// Records that <paramref name="speaker"/> said <paramref name="text"/> at <paramref name="said"/>,
    /// on the speaker's clock; returns the episode's LSN. Not durable until a Commit covers it.
    /// Raises ArgumentException, appending nothing, for text that is not well-formed Unicode or a
    /// zone whose id cannot be stored.
    member _.Say(speaker: Speaker, text: string, said: ZonedDateTime) : uint64 =
        ArgumentNullException.ThrowIfNull text
        let zoneId = said.Zone.Id
        match EpisodeCodec.zoneIdProblem zoneId with
        | ValueSome reason -> raise (ArgumentException(reason, nameof said))
        | ValueNone -> ()
        let size = EpisodeCodec.encodedSize zoneId text
        let buffer = ArrayPool<byte>.Shared.Rent size
        try
            EpisodeCodec.encode (Span(buffer, 0, size)) speaker (said.ToInstant()) zoneId said.Offset text
            journal.Append(MindRecord.Episode, ReadOnlySpan(buffer, 0, size))
        finally
            ArrayPool<byte>.Shared.Return buffer

    /// Makes everything said so far durable; returns the durable LSN.
    member _.Commit() : uint64 = journal.Commit()

    /// The committed episode <paramref name="lsn"/>.
    member _.Episode(lsn: uint64) : Episode =
        let struct (kind, payload) = journal.Read lsn
        if kind <> MindRecord.Episode then
            raise (ArgumentException($"Record %d{lsn} is not an episode", nameof lsn))
        match EpisodeCodec.problem (ReadOnlySpan payload) with
        | ValueSome reason -> raise (InvalidDataException $"Episode %d{lsn} of '%s{path}' is damaged: %s{reason}")
        | ValueNone -> EpisodeCodec.decode lsn (ReadOnlySpan payload)

    /// Calls <paramref name="visitor"/> for every committed episode from <paramref name="fromLsn"/>
    /// on, in order, until it returns false.
    member _.Episodes(fromLsn: uint64, visitor: EpisodeVisitor) =
        journal.Scan(fromLsn, { new RecordVisitor() with
                                  member _.Visit(lsn, kind, payload) =
                                      if kind <> MindRecord.Episode then true
                                      else
                                          match EpisodeCodec.problem payload with
                                          | ValueSome reason -> raise (InvalidDataException $"Episode %d{lsn} of '%s{path}' is damaged: %s{reason}")
                                          | ValueNone -> visitor.Visit(EpisodeCodec.decode lsn payload) })

    /// Opens (creating when missing) the mind of chat <paramref name="chat"/> of user
    /// <paramref name="user"/> under <paramref name="root"/>, and claims it. Every committed record
    /// is checked before the mind is handed out: a damaged or unknown one refuses the open.
    static member Open(root: string, user: string, chat: string, ?options: JournalOptions) : Result<Mind, MindError> =
        match MindNames.segment user, MindNames.segment chat with
        | Error reason, _ -> Error(InvalidName(user, reason))
        | _, Error reason -> Error(InvalidName(chat, reason))
        | Ok userSegment, Ok chatSegment ->
            let path = Path.Combine(Path.GetFullPath root, userSegment, chatSegment)
            match DirectoryClaim.Acquire path with
            | Error(Held p) -> Error(Busy p)
            | Error(ClaimError.Unavailable(p, reason)) -> Error(Unavailable(p, reason))
            | Ok claim ->
                let journalPath = Path.Combine(path, Mind.JournalDirectory)
                let opened =
                  try
                    match Journal.Open(journalPath, defaultArg options JournalOptions.Default) with
                    | Error(JournalError.Corrupt(file, offset, reason)) -> Error(Corrupt(file, offset, reason))
                    | Error(JournalError.Unreadable(p, reason)) -> Error(Unavailable(p, reason))
                    | Ok journal ->
                        let mutable failure = None
                        // The record the scan reached: where a read that fails failed.
                        let mutable reached = 1UL
                        try
                            try
                                journal.Scan(1UL, { new RecordVisitor() with
                                                      member _.Visit(lsn, kind, payload) =
                                                          reached <- lsn
                                                          if kind <> MindRecord.Episode then
                                                              failure <- Some(Unsupported(lsn, kind, "unknown record kind"))
                                                          elif EpisodeCodec.isNewerVersion payload then
                                                              failure <- Some(Unsupported(lsn, kind, $"episode version %d{payload.[0]}"))
                                                          else
                                                              match EpisodeCodec.problem payload with
                                                              | ValueSome reason -> failure <- Some(InvalidRecord(lsn, reason))
                                                              | ValueNone -> ()
                                                          reached <- lsn + 1UL
                                                          failure.IsNone })
                            with
                            | :? InvalidDataException as ex -> failure <- Some(InvalidRecord(reached, ex.Message))
                            | :? IOException as ex -> failure <- Some(Unavailable(journalPath, ex.Message))
                        with _ ->
                            (journal :> IDisposable).Dispose()
                            reraise ()
                        match failure with
                        | Some e ->
                            (journal :> IDisposable).Dispose()
                            Error e
                        | None -> Ok(new Mind(path, user, chat, claim, journal))
                  with _ ->
                    (claim :> IDisposable).Dispose()
                    reraise ()
                match opened with
                | Error _ -> (claim :> IDisposable).Dispose()
                | Ok _ -> ()
                opened

    interface IDisposable with
        member _.Dispose() =
            (journal :> IDisposable).Dispose()
            (claim :> IDisposable).Dispose()
