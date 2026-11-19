namespace Llama3.Mind

open System
open System.Buffers
open System.IO
open NodaTime
open Llama3.Storage

/// Why a mind could not be opened, or what verifying it found.
type MindError =
    /// A user or chat name that cannot name a directory.
    | InvalidName of name: string * reason: string
    /// Another owner (this process or another one) has the mind open.
    | Busy of path: string
    | Unavailable of path: string * reason: string
    /// The mind's files are damaged on disk: the file, the byte offset and what was found. Nothing
    /// committed was changed.
    | Corrupt of file: string * offset: int64 * reason: string
    /// Committed record <c>lsn</c> is intact on disk but is not a valid record of the mind's format.
    | InvalidRecord of lsn: uint64 * reason: string
    /// The mind holds records of a newer format than this build reads (MindFormat.Version): a
    /// newer build wrote it. Opening refuses instead of misreading or extending it.
    | NewerFormat of path: string * version: uint32

/// The kinds of record in a mind's journal (format version 1).
module MindRecord =

    /// An episode (EpisodeCodec).
    [<Literal>]
    let Episode = 1u

    /// Whether this build knows <paramref name="kind"/>.
    let isKnown (kind: uint32) = kind = Episode

/// Receives episodes in order; returning false stops the scan.
[<AbstractClass>]
type EpisodeVisitor() =
    abstract Visit: episode: Episode -> bool

/// One conversation's mind on disk: the directory <c>root/user/chat</c>, claimed for as long as the
/// mind is open, holding its format marker (MindFormat) and the mind's journal (the one truth:
/// episodes, and later every other kind of record a mind keeps) in <c>journal/</c>.
///
/// Opening reads no record but the last segment's: it checks the format marker and opens the journal,
/// whose cost grows with its number of segments, not with their bytes. Records are verified when they are read, and
/// Verify checks them all. Say buffers an episode; Commit makes everything said so far durable at
/// once (one group commit per turn). Every member may be called from any thread.
[<Sealed>]
type Mind private (path: string, user: string, chat: string, claim: DirectoryClaim, journal: Journal) =
    /// The views open over this mind, by directory: one instance each, closed with the mind.
    let views = Collections.Generic.Dictionary<string, struct (obj * (unit -> unit))>(StringComparer.Ordinal)
    let mutable closed = false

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
    /// What opening the mind's journal found and read.
    member _.Recovery = journal.Recovery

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

    /// The committed episode <paramref name="lsn"/>. Raises ArgumentException when the record is of
    /// another known kind, InvalidDataException when it is damaged or of no kind of the format.
    member this.Episode(lsn: uint64) : Episode =
        let struct (kind, payload) = journal.Read lsn
        this.DecodeEpisode(lsn, kind, ReadOnlySpan payload)

    /// The episode in committed record <paramref name="lsn"/> of <paramref name="kind"/>, read by
    /// the caller: ArgumentException for another known kind, InvalidDataException for damage.
    member internal _.DecodeEpisode(lsn: uint64, kind: uint32, payload: ReadOnlySpan<byte>) : Episode =
        if not (MindRecord.isKnown kind) then
            raise (InvalidDataException $"Record %d{lsn} of '%s{path}' is of no known kind (%d{kind})")
        if kind <> MindRecord.Episode then
            raise (ArgumentException($"Record %d{lsn} is not an episode", nameof lsn))
        match EpisodeCodec.problem payload with
        | ValueSome reason -> raise (InvalidDataException $"Episode %d{lsn} of '%s{path}' is damaged: %s{reason}")
        | ValueNone -> EpisodeCodec.decode lsn payload

    /// The view in <paramref name="directory"/>: the one already open, or the one
    /// <paramref name="create"/> opens (with the function that closes it), kept until the mind is
    /// closed.
    member internal _.View(directory: string, create: unit -> struct (obj * (unit -> unit))) : obj =
        lock views (fun () ->
            if closed then raise (ObjectDisposedException "Mind")
            match views.TryGetValue directory with
            | true, struct (view, _) -> view
            | _ ->
                let struct (view, closeView) = create ()
                views.[directory] <- struct (view, closeView)
                view)

    /// Committed record <paramref name="lsn"/> as stored (views derive from it).
    member internal _.Record(lsn: uint64) = journal.Read lsn

    /// Committed records from <paramref name="fromLsn"/> on, as stored (views derive from them).
    member internal _.Records(fromLsn: uint64, visitor: RecordVisitor) = journal.Scan(fromLsn, visitor)

    /// Calls <paramref name="visitor"/> for every committed episode from <paramref name="fromLsn"/>
    /// on, in order, until it returns false; records of other known kinds are passed over, damaged
    /// ones raise InvalidDataException.
    member _.Episodes(fromLsn: uint64, visitor: EpisodeVisitor) =
        journal.Scan(fromLsn, { new RecordVisitor() with
                                  member _.Visit(lsn, kind, payload) =
                                      if not (MindRecord.isKnown kind) then
                                          raise (InvalidDataException $"Record %d{lsn} of '%s{path}' is of no known kind (%d{kind})")
                                      elif kind <> MindRecord.Episode then true
                                      else
                                          match EpisodeCodec.problem payload with
                                          | ValueSome reason -> raise (InvalidDataException $"Episode %d{lsn} of '%s{path}' is damaged: %s{reason}")
                                          | ValueNone -> visitor.Visit(EpisodeCodec.decode lsn payload) })

    /// Reads and verifies every committed record, in one pass: the journal's checksums and lengths
    /// (Journal.Verify) and that each record is a valid record of the mind's format. Returns the
    /// first problem found. Its cost grows with the conversation: a host runs it as background work.
    member _.Verify() : Result<unit, MindError> =
        let mutable failure = None
        let check =
            { new RecordVisitor() with
                member _.Visit(lsn, kind, payload) =
                    if not (MindRecord.isKnown kind) then
                        failure <- Some(InvalidRecord(lsn, $"no record kind %d{kind} in format %d{MindFormat.Version}"))
                    else
                        match EpisodeCodec.problem payload with
                        | ValueSome reason -> failure <- Some(InvalidRecord(lsn, reason))
                        | ValueNone -> ()
                    failure.IsNone }
        match journal.Verify check, failure with
        | Error(JournalError.Corrupt(file, offset, reason)), _ -> Error(Corrupt(file, offset, reason))
        | Error(JournalError.Unreadable(p, reason)), _ -> Error(Unavailable(p, reason))
        | Ok(), Some e -> Error e
        | Ok(), None -> Ok()

    /// Opens (creating when missing) the mind of chat <paramref name="chat"/> of user
    /// <paramref name="user"/> under <paramref name="root"/>, and claims it. A mind written by a newer
    /// build (a format marker above MindFormat.Version) is refused, as is a damaged or missing
    /// marker next to a journal; nothing is changed and the claim is released.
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
                let formatPath = Path.Combine(path, MindFormat.FileName)
                let opened =
                    try
                        // A crash inside an atomic replacement of the marker leaves its temporary file.
                        for t in Directory.GetFiles(path, "*.tmp") do File.Delete t
                        let format =
                            if File.Exists formatPath then
                                match MindFormat.decode (ReadOnlySpan(File.ReadAllBytes formatPath)) with
                                | Error reason -> Error(Corrupt(formatPath, 0L, reason))
                                | Ok version when version > MindFormat.Version -> Error(NewerFormat(path, version))
                                | Ok 0u -> Error(Corrupt(formatPath, 0L, "the format file names version 0"))
                                | Ok _ -> Ok()
                            elif Directory.Exists journalPath then
                                Error(Corrupt(formatPath, 0L, "the format file is missing but the journal exists"))
                            else
                                // A new mind: the marker is durable before the journal exists.
                                MindFormat.create path
                                Ok()
                        match format with
                        | Error e -> Error e
                        | Ok() ->
                            match Journal.Open(journalPath, defaultArg options JournalOptions.Default) with
                            | Error(JournalError.Corrupt(file, offset, reason)) -> Error(Corrupt(file, offset, reason))
                            | Error(JournalError.Unreadable(p, reason)) -> Error(Unavailable(p, reason))
                            | Ok journal -> Ok(new Mind(path, user, chat, claim, journal))
                    with
                    | :? IOException as ex -> Error(Unavailable(path, ex.Message))
                    | :? UnauthorizedAccessException as ex -> Error(Unavailable(path, ex.Message))
                    | _ ->
                        (claim :> IDisposable).Dispose()
                        reraise ()
                match opened with
                | Error _ -> (claim :> IDisposable).Dispose()
                | Ok _ -> ()
                opened

    interface IDisposable with
        member _.Dispose() =
            let open' =
                lock views (fun () ->
                    closed <- true
                    let all = Seq.toArray views.Values
                    views.Clear()
                    all)
            for struct (_, closeView) in open' do closeView ()
            (journal :> IDisposable).Dispose()
            (claim :> IDisposable).Dispose()
