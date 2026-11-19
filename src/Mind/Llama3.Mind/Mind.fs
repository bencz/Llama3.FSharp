namespace Llama3.Mind

open System
open System.Buffers
open System.Collections
open System.IO
open System.IO.Hashing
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

/// How a mind is opened.
type MindOptions =
    { Journal: JournalOptions
      /// The pheromone's half-life: a deposit counts half as much after it. Part of the episode
      /// table's identity (a snapshot of another half-life is not used).
      HalfLife: Duration }

    static member Default = { Journal = JournalOptions.Default; HalfLife = Duration.FromDays 14 }

/// Receives episodes in order; returning false stops the scan.
[<AbstractClass>]
type EpisodeVisitor() =
    abstract Visit: episode: Episode -> bool

/// One conversation's mind on disk: the directory <c>root/user/chat</c>, claimed for as long as the
/// mind is open, holding its format marker (MindFormat), the mind's journal (the one truth:
/// episodes and the decisions made about them) in <c>journal/</c>, and in <c>snap/</c> a snapshot
/// of the episode table.
///
/// The episode table (EpisodeTable) is the state the journal implies: every episode's time, flags,
/// pheromone and replacement. Opening loads the snapshot when it is intact and made over this
/// journal, then applies the records after it; without one it applies every record once. Say and
/// Decide append and apply under one lock, so the table's rows follow the journal; readers of the
/// table need no lock. Commit makes everything appended durable at once (one group commit per turn).
[<Sealed>]
type Mind private (path: string, user: string, chat: string, claim: DirectoryClaim, journal: Journal, table: EpisodeTable, format0: uint32, snapshot0: uint64, replayed: uint64, skipped: uint64[]) =
    /// The views open over this mind, by directory: one instance each, closed with the mind.
    let views = Generic.Dictionary<string, struct (obj * (unit -> unit))>(StringComparer.Ordinal)
    let mutable closed = false
    let writeLock = obj ()
    let mutable format = format0
    /// The LSN the snapshot on disk was made at.
    let mutable snapshotLsn = snapshot0

    /// The hash that ties a snapshot to the record it was made at: kind and payload.
    static let tie (kind: uint32) (payload: byte[]) =
        XxHash64.HashToUInt64(ReadOnlySpan payload, int64 kind)

    static let snapshotPath (mindPath: string) = Path.Combine(mindPath, Mind.SnapshotDirectory, "episodes.snap")

    /// Name of the journal directory inside a mind.
    static member JournalDirectory = "journal"
    /// Name of the snapshot directory inside a mind.
    static member SnapshotDirectory = "snap"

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
    /// Records read into the episode table when the mind opened (those after its snapshot).
    member _.Replayed = replayed
    /// Records after the snapshot that the table could not apply when the mind opened (intact on
    /// disk but not valid records of the format, decisions naming no earlier episode, replacements
    /// closing a loop): left out of the table; Verify reports the first of them.
    member _.Skipped = skipped
    /// The record format version on disk.
    member _.Format = format
    /// The state of every episode; readable from any thread.
    member _.Table = table

    /// Whether this mind's format holds records of <paramref name="kind"/>.
    member internal _.Knows(kind: uint32) = MindRecord.isKnown format kind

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
            let instant = said.ToInstant()
            EpisodeCodec.encode (Span(buffer, 0, size)) speaker instant zoneId said.Offset text
            lock writeLock (fun () ->
                let lsn = journal.Append(MindRecord.Episode, ReadOnlySpan(buffer, 0, size))
                table.Add(lsn, instant, speaker) |> ignore
                lsn)
        finally
            ArrayPool<byte>.Shared.Return buffer

    /// Records <paramref name="decision"/>, made at <paramref name="at"/>, and applies it to the
    /// episode table; returns its LSN. Not durable until a Commit covers it. Raises
    /// ArgumentException, appending nothing, when it names no episode of the mind, when an episode
    /// would replace itself or close a loop of replacements, or when a Touch amount is not finite
    /// and positive. A mind of format 1 is raised to format 2 (durably) first.
    member _.Decide(decision: Decision, at: Instant) : uint64 =
        match DecisionCodec.problem decision with
        | ValueSome reason -> raise (ArgumentException(reason, nameof decision))
        | ValueNone -> ()
        let payload = ArrayPool<byte>.Shared.Rent DecisionCodec.Size
        try
          DecisionCodec.encode (Span(payload, 0, DecisionCodec.Size)) decision at
          lock writeLock (fun () ->
            if table.RowOf decision.Target < 0 then
                raise (ArgumentException($"LSN %d{decision.Target} is no episode of the mind", nameof decision))
            match decision with
            | Decision.Supersede(target, by) ->
                if table.RowOf by < 0 then raise (ArgumentException($"LSN %d{by} is no episode of the mind", nameof decision))
                if table.WouldLoop(target, by) then
                    raise (ArgumentException($"Replacing %d{target} by %d{by} would close a loop of replacements", nameof decision))
            | _ -> ()
            if format < 2u then
                MindFormat.write path 2u
                format <- 2u
            let lsn = journal.Append(DecisionCodec.kindOf decision, ReadOnlySpan(payload, 0, DecisionCodec.Size))
            table.Apply(decision, at)
            lsn)
        finally
            ArrayPool<byte>.Shared.Return payload

    /// Makes everything appended so far durable; returns the durable LSN.
    member _.Commit() : uint64 = journal.Commit()

    /// Whether writing a snapshot now is worth its cost: the records since the last one are at
    /// least as many as the table's rows (and at least 65536), so snapshots cost O(1) per record.
    member _.SnapshotDue =
        let tail = journal.LastLsn - snapshotLsn
        tail >= max 65536UL (uint64 table.Count)

    /// Commits, then writes the episode table as of the last record to <c>snap/</c>, replacing the
    /// previous snapshot (a cache: written to a temporary file and renamed, a failure leaves the old
    /// one or none). Appends wait meanwhile. Returns the LSN it was made at.
    member this.Snapshot() : uint64 =
        lock writeLock (fun () ->
            journal.Commit() |> ignore
            this.WriteSnapshot())

    /// Writes the snapshot as of the durable LSN when it differs from the last one (writer lock held;
    /// the table's rows are then exactly the records through that LSN, nothing being pending).
    member private _.WriteSnapshot() : uint64 =
            let applied = journal.DurableLsn
            if applied <> snapshotLsn then
                let tieValue =
                    if applied = 0UL then 0UL
                    else
                        let struct (kind, payload) = journal.Read applied
                        tie kind payload
                let file = snapshotPath path
                Directory.CreateDirectory(Path.GetDirectoryName file) |> ignore
                let temporary = file + "." + Guid.NewGuid().ToString "N" + ".tmp"
                try
                    do
                        use stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1 <<< 16)
                        table.WriteSnapshot(stream, applied, tieValue)
                    File.Move(temporary, file, true)
                    snapshotLsn <- applied
                with
                | :? IOException
                | :? UnauthorizedAccessException -> try File.Delete temporary with _ -> ()
            snapshotLsn

    /// The committed episode <paramref name="lsn"/>. Raises ArgumentException when the record is of
    /// another known kind, InvalidDataException when it is damaged or of no kind of the format.
    member this.Episode(lsn: uint64) : Episode =
        let struct (kind, payload) = journal.Read lsn
        this.DecodeEpisode(lsn, kind, ReadOnlySpan payload)

    /// The episode in committed record <paramref name="lsn"/> of <paramref name="kind"/>, read by
    /// the caller: ArgumentException for another known kind, InvalidDataException for damage.
    member internal _.DecodeEpisode(lsn: uint64, kind: uint32, payload: ReadOnlySpan<byte>) : Episode =
        if not (MindRecord.isKnown format kind) then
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
                                      if not (MindRecord.isKnown format kind) then
                                          raise (InvalidDataException $"Record %d{lsn} of '%s{path}' is of no known kind (%d{kind})")
                                      elif kind <> MindRecord.Episode then true
                                      else
                                          match EpisodeCodec.problem payload with
                                          | ValueSome reason -> raise (InvalidDataException $"Episode %d{lsn} of '%s{path}' is damaged: %s{reason}")
                                          | ValueNone -> visitor.Visit(EpisodeCodec.decode lsn payload) })

    /// Why record <paramref name="lsn"/> of <paramref name="kind"/> is not valid in a mind of
    /// <paramref name="version"/> whose earlier episodes are <paramref name="episodes"/> (LSNs
    /// below lsn), if it is not.
    static member internal RecordProblem(version: uint32, lsn: uint64, kind: uint32, payload: ReadOnlySpan<byte>, episodes: uint64 -> bool) =
        if not (MindRecord.isKnown version kind) then ValueSome $"no record kind %d{kind} in format %d{version}"
        elif kind = MindRecord.Episode then EpisodeCodec.problem payload
        else
            match DecisionCodec.decode kind payload with
            | Error reason -> ValueSome reason
            | Ok(struct (decision, _)) ->
                let invalid (e: uint64) = e >= lsn || not (episodes e)
                let target = decision.Target
                if invalid target then ValueSome $"the decision names LSN %d{target}, which is no earlier episode"
                else
                    match decision with
                    | Decision.Supersede(_, by) when invalid by -> ValueSome $"the decision names LSN %d{by}, which is no earlier episode"
                    | _ -> ValueNone

    /// Reads and verifies every committed record, in one pass: the journal's checksums and lengths
    /// (Journal.Verify) and that each record is a valid record of the mind's format (decisions name
    /// earlier episodes). Returns the first problem found. Its cost grows with the conversation: a
    /// host runs it as background work.
    member _.Verify() : Result<unit, MindError> =
        let mutable failure = None
        // Valid episodes are rows of the table; replacements are followed in a map of their own,
        // built in journal order, to find the loops the table refused.
        let isEpisode (e: uint64) = table.RowOf e >= 0
        let parents = Generic.Dictionary<uint64, uint64>()
        let loops (target: uint64) (by: uint64) =
            let mutable at = by
            let mutable found = false
            let mutable steps = 0
            while not found && at <> 0UL && steps <= parents.Count do
                if at = target then found <- true
                else
                    at <- (match parents.TryGetValue at with | true, p -> p | _ -> 0UL)
                    steps <- steps + 1
            found
        let check =
            { new RecordVisitor() with
                member _.Visit(lsn, kind, payload) =
                    match Mind.RecordProblem(format, lsn, kind, payload, isEpisode) with
                    | ValueSome reason -> failure <- Some(InvalidRecord(lsn, reason))
                    | ValueNone ->
                        if kind = MindRecord.Supersede then
                            match DecisionCodec.decode kind payload with
                            | Ok(struct (Decision.Supersede(target, by), _)) ->
                                if loops target by then failure <- Some(InvalidRecord(lsn, $"replacing %d{target} by %d{by} closes a loop"))
                                else parents.[target] <- by
                            | _ -> ()
                    failure.IsNone }
        match journal.Verify check, failure with
        | Error(JournalError.Corrupt(file, offset, reason)), _ -> Error(Corrupt(file, offset, reason))
        | Error(JournalError.Unreadable(p, reason)), _ -> Error(Unavailable(p, reason))
        | Ok(), Some e -> Error e
        | Ok(), None -> Ok()

    /// The episode table of a journal: from the snapshot when it is intact, of this half-life, not
    /// ahead of the journal and tied to the record it was made at; then every later record applied.
    /// Returns the table, the snapshot's LSN (0 without one), the records read and those it could
    /// not apply (skipped, as reads skip them; Verify reports them).
    static member private BuildTable(mindPath: string, journal: Journal, version: uint32, halfLife: Duration) =
        let loaded =
            try
                let file = snapshotPath mindPath
                if not (File.Exists file) then ValueNone
                else
                    use stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 1 <<< 16)
                    match EpisodeTable.TryLoad(stream, halfLife) with
                    | ValueSome(t, applied, tieValue) when applied <= journal.DurableLsn ->
                        let tied =
                            applied = 0UL
                            || (let struct (kind, payload) = journal.Read applied
                                tie kind payload = tieValue)
                        // Rows imply records: a snapshot of rows names the last record it applied.
                        let rowsFit = if t.Count = 0 then true else applied > 0UL && (t.State(t.Count - 1)).Lsn <= applied
                        if tied && rowsFit then ValueSome(struct (t, applied)) else ValueNone
                    | _ -> ValueNone
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ValueNone
        let struct (table, from) =
            match loaded with
            | ValueSome(struct (t, applied)) -> struct (t, applied)
            | ValueNone -> struct (EpisodeTable halfLife, 0UL)
        let skipped = Generic.List<uint64>()
        let mutable replayed = 0UL
        journal.Scan(from + 1UL, { new RecordVisitor() with
                                     member _.Visit(lsn, kind, payload) =
                                         replayed <- replayed + 1UL
                                         if not (MindRecord.isKnown version kind) then skipped.Add lsn
                                         elif kind = MindRecord.Episode then
                                             if (EpisodeCodec.problem payload).IsSome then skipped.Add lsn
                                             else
                                                 let struct (said, speaker) = EpisodeCodec.decodeHeader payload
                                                 table.Add(lsn, said, speaker) |> ignore
                                         else
                                             // Decisions name earlier episodes: rows already added.
                                             let named (e: uint64) = e < lsn && table.RowOf e >= 0
                                             match DecisionCodec.decode kind payload with
                                             | Ok(struct (Decision.Supersede(target, by), at)) ->
                                                 if named target && named by && not (table.WouldLoop(target, by)) then
                                                     table.Apply(Decision.Supersede(target, by), at)
                                                 else skipped.Add lsn
                                             | Ok(struct (decision, at)) ->
                                                 if named decision.Target then table.Apply(decision, at) else skipped.Add lsn
                                             | Error _ -> skipped.Add lsn
                                         true })
        struct (table, from, replayed, skipped.ToArray())

    /// Opens (creating when missing) the mind of chat <paramref name="chat"/> of user
    /// <paramref name="user"/> under <paramref name="root"/>, and claims it. A mind written by a newer
    /// build (a format marker above MindFormat.Version) is refused, as is a damaged or missing
    /// marker next to a journal; nothing is changed and the claim is released. Records the episode
    /// table cannot apply are left out of it (Skipped).
    static member Open(root: string, user: string, chat: string, ?options: MindOptions) : Result<Mind, MindError> =
        let options = defaultArg options MindOptions.Default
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
                        // A crash inside an atomic replacement leaves its temporary file.
                        for t in Directory.GetFiles(path, "*.tmp") do File.Delete t
                        let snapDirectory = Path.Combine(path, Mind.SnapshotDirectory)
                        if Directory.Exists snapDirectory then
                            for t in Directory.GetFiles(snapDirectory, "*.tmp") do File.Delete t
                        let format =
                            if File.Exists formatPath then
                                match MindFormat.decode (ReadOnlySpan(File.ReadAllBytes formatPath)) with
                                | Error reason -> Error(Corrupt(formatPath, 0L, reason))
                                | Ok version when version > MindFormat.Version -> Error(NewerFormat(path, version))
                                | Ok 0u -> Error(Corrupt(formatPath, 0L, "the format file names version 0"))
                                | Ok version -> Ok version
                            elif Directory.Exists journalPath then
                                Error(Corrupt(formatPath, 0L, "the format file is missing but the journal exists"))
                            else
                                // A new mind: the marker is durable before the journal exists.
                                MindFormat.write path MindFormat.Version
                                Ok MindFormat.Version
                        match format with
                        | Error e -> Error e
                        | Ok version ->
                            match Journal.Open(journalPath, options.Journal) with
                            | Error(JournalError.Corrupt(file, offset, reason)) -> Error(Corrupt(file, offset, reason))
                            | Error(JournalError.Unreadable(p, reason)) -> Error(Unavailable(p, reason))
                            | Ok journal ->
                                let built =
                                    try Ok(Mind.BuildTable(path, journal, version, options.HalfLife))
                                    with
                                    | :? InvalidDataException as ex -> Error(Corrupt(journalPath, 0L, ex.Message))
                                    | _ ->
                                        (journal :> IDisposable).Dispose()
                                        reraise ()
                                match built with
                                | Error e ->
                                    (journal :> IDisposable).Dispose()
                                    Error e
                                | Ok(struct (table, snapshot, replayed, skipped)) ->
                                    Ok(new Mind(path, user, chat, claim, journal, table, version, snapshot, replayed, skipped))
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
        member this.Dispose() =
            let open' =
                lock views (fun () ->
                    let wasClosed = closed
                    closed <- true
                    let all = Seq.toArray views.Values
                    views.Clear()
                    if wasClosed then None else Some all)
            match open' with
            | None -> ()
            | Some all ->
                try
                    try
                        for struct (_, closeView) in all do closeView ()
                    finally
                        // The table as of the last record, so the next opening applies nothing; only
                        // when nothing is pending, checked under the writer lock: closing never
                        // commits a turn.
                        lock writeLock (fun () ->
                            if journal.LastLsn = journal.DurableLsn then
                                try this.WriteSnapshot() |> ignore
                                with
                                | :? IOException
                                | :? InvalidDataException
                                | :? ObjectDisposedException -> ())
                finally
                    try (journal :> IDisposable).Dispose()
                    finally (claim :> IDisposable).Dispose()
