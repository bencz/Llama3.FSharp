namespace Llama3.Mind

open System
open System.Buffers
open System.Collections
open System.IO
open System.IO.Hashing
open System.Threading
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
    /// The mind holds records of an older format than this build reads (MindFormat.Version): an
    /// older build wrote it. Opening refuses instead of misreading it.
    | OlderFormat of path: string * version: uint32

/// How a mind is opened.
type MindOptions =
    { Journal: JournalOptions
      /// The salience's half-life: a deposit counts half as much after it. Part of the episode
      /// table's identity (a snapshot of another half-life is not used).
      HalfLife: Duration
      /// Events kept in RAM (the mind's event log keeps every one in its file).
      EventRing: int }

    static member Default = { Journal = JournalOptions.Default; HalfLife = Duration.FromDays 14; EventRing = 1024 }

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
/// salience and replacement. Opening loads the snapshot when it is intact and made over this
/// journal, then applies the records after it; without one it applies every record once. Say and
/// Decide append and apply under one lock, so the table's rows follow the journal; readers of the
/// table need no lock. Commit makes everything appended durable at once (one group commit per turn).
[<Sealed>]
type Mind private (path: string, user: string, chat: string, claim: DirectoryClaim, journal: Journal, table: EpisodeTable, events: EventLog, format: uint32, snapshot0: uint64, verified0: uint64, replayed: uint64, skipped: uint64[]) =
    /// The views open over this mind, by directory: one instance each, closed with the mind.
    let views = Generic.Dictionary<string, struct (obj * (unit -> unit))>(StringComparer.Ordinal)
    let mutable closed = false
    let writeLock = obj ()
    /// The LSN the snapshot on disk was made at.
    let mutable snapshotLsn = snapshot0
    /// Every record through this LSN was verified (VerifyTail), in this process or before the
    /// snapshot that says so.
    let mutable verifiedLsn = verified0
    /// The records the table could not apply at opening (VerifyTail reports them).
    let skippedSet = Generic.HashSet<uint64>(skipped)
    /// Serializes VerifyTail callers.
    let verifyLock = obj ()
    /// Serializes the writing and renaming of snapshot files (closing waits for one in flight).
    let snapshotLock = obj ()
    /// The LSN verified through that the last snapshot written holds.
    let mutable snapshotVerified = verified0
    /// Set by closing under the snapshot lock: no snapshot is written after it.
    let mutable snapshotsClosed = false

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
    /// The mind's events (EventLog).
    member _.Events = events
    /// Whether the mind was closed (its claim released).
    member _.IsClosed = lock views (fun () -> closed)

    /// Records an event that happened now, taking <paramref name="duration"/>.
    member internal _.Event(kind: EventKind, turn: uint64, duration: TimeSpan, a: int64, b: int64, c: int64) =
        events.Record
            { Kind = kind
              At = SystemClock.Instance.GetCurrentInstant()
              Turn = turn
              Duration = Duration.FromTimeSpan duration
              A = a
              B = b
              C = c }

    /// Whether this mind's format holds records of <paramref name="kind"/>.
    member internal _.Knows(kind: uint32) = MindRecord.isKnown format kind

    /// Records that <paramref name="origin"/> (a person through a client, or the model: the only
    /// sources of what a conversation says) said <paramref name="text"/> at <paramref name="said"/>,
    /// on the speaker's clock, with the reasoning that preceded it and the character ranges of text
    /// and reasoning the model wrote as control tokens, when there are; returns the episode's LSN.
    /// Not durable until a Commit covers it. Raises ArgumentException, appending nothing, for text
    /// that is not well-formed Unicode, markup that does not fit its text, a zone whose id or a
    /// client whose name cannot be stored.
    member _.Say(origin: EpisodeOrigin, text: string, said: ZonedDateTime, ?reasoning: string, ?textMarkup: struct (int * int)[], ?reasoningMarkup: struct (int * int)[]) : uint64 =
        ArgumentNullException.ThrowIfNull origin
        ArgumentNullException.ThrowIfNull text
        let reasoning = match reasoning with Some r -> ArgumentNullException.ThrowIfNull r; ValueSome r | None -> ValueNone
        let textMarkup = defaultArg textMarkup (Array.Empty())
        let reasoningMarkup = defaultArg reasoningMarkup (Array.Empty())
        let zoneId = said.Zone.Id
        match EpisodeCodec.zoneIdProblem zoneId with
        | ValueSome reason -> raise (ArgumentException(reason, nameof said))
        | ValueNone -> ()
        let size = EpisodeCodec.encodedSize origin zoneId text reasoning textMarkup reasoningMarkup
        let buffer = ArrayPool<byte>.Shared.Rent size
        try
            let instant = said.ToInstant()
            EpisodeCodec.encode (Span(buffer, 0, size)) origin instant zoneId said.Offset text reasoning textMarkup reasoningMarkup
            lock writeLock (fun () ->
                let lsn = journal.Append(MindRecord.Episode, ReadOnlySpan(buffer, 0, size))
                table.Add(lsn, instant, origin.Speaker) |> ignore
                lsn)
        finally
            ArrayPool<byte>.Shared.Return buffer

    /// Records what a turn showed the model; returns the record's LSN. Not durable until a Commit
    /// covers it. Raises ArgumentException, appending nothing, when the turn is not a user episode,
    /// the reply not an assistant episode, or a listed LSN no episode of the mind.
    member internal _.RecordShown(shown: Shown) : uint64 =
        match ShownCodec.problem shown with
        | ValueSome reason -> raise (ArgumentException(reason, nameof shown))
        | ValueNone -> ()
        let size = ShownCodec.encodedSize shown
        let buffer = ArrayPool<byte>.Shared.Rent size
        try
            ShownCodec.encode (Span(buffer, 0, size)) shown
            lock writeLock (fun () ->
                match Mind.ShownProblem(shown, Mind.SpeakerIn table) with
                | ValueSome reason -> raise (ArgumentException(reason, nameof shown))
                | ValueNone -> ()
                let lsn = journal.Append(MindRecord.Shown, ReadOnlySpan(buffer, 0, size))
                table.ApplyShown(lsn, shown)
                lsn)
        finally
            ArrayPool<byte>.Shared.Return buffer

    /// Who said the episode <paramref name="lsn"/> of <paramref name="table"/>, when it is one.
    static member internal SpeakerIn (table: EpisodeTable) (lsn: uint64) =
        let row = table.RowOf lsn
        if row < 0 then ValueNone
        elif (table.State row).Flags.HasFlag EpisodeFlags.Assistant then ValueSome Speaker.Assistant
        else ValueSome Speaker.User

    /// Why <paramref name="shown"/> does not name a user turn, an assistant reply and episodes, if it
    /// does not.
    static member internal ShownProblem(shown: Shown, episode: uint64 -> Speaker voption) =
        if episode shown.Turn <> ValueSome Speaker.User then ValueSome $"the turn %d{shown.Turn} is no user episode"
        elif episode shown.Reply <> ValueSome Speaker.Assistant then ValueSome $"the reply %d{shown.Reply} is no assistant episode"
        else
            match Array.tryFind (fun e -> (episode e).IsNone) (Array.append shown.Added shown.Removed) with
            | Some e -> ValueSome $"LSN %d{e} is no episode"
            | None -> ValueNone

    /// Why <paramref name="payload"/> is not an episode a mind holds.
    static member internal EpisodeProblem(payload: ReadOnlySpan<byte>) = EpisodeCodec.problem payload

    /// Records <paramref name="decision"/>, made at <paramref name="at"/>, and applies it to the
    /// episode table; returns its LSN. Not durable until a Commit covers it. Raises
    /// ArgumentException, appending nothing, when it names no episode of the mind, when an episode
    /// would replace itself, be replaced a second time (its current value is what a new value
    /// replaces) or close a loop of replacements, or when a Touch amount is not finite and positive.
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
                if table.IsReplaced target then
                    raise (ArgumentException($"Episode %d{target} is already replaced: replace its current value, %d{table.Current target}", nameof decision))
                if table.WouldLoop(target, by) then
                    raise (ArgumentException($"Replacing %d{target} by %d{by} would close a loop of replacements", nameof decision))
            | _ -> ()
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
    /// one or none). Appends wait only for the commit and a copy of the table (O(rows) memory
    /// copied); the file is written without the mind's lock. Returns the LSN of the last snapshot
    /// written. Raises OperationCanceledException, leaving the last snapshot, when
    /// <paramref name="cancellation"/> stops the write.
    member this.Snapshot(?cancellation: CancellationToken) : uint64 =
        let captured = lock writeLock (fun () -> journal.Commit() |> ignore; this.CaptureSnapshot())
        this.WriteCaptured(captured, defaultArg cancellation CancellationToken.None, false)

    /// What a snapshot as of the durable LSN holds, when it differs from the last one (another
    /// LSN, or more verified; writer lock held: the table's rows are then exactly the records
    /// through that LSN, nothing pending).
    member private _.CaptureSnapshot() : struct (EpisodeTableImage * uint64 * uint64 * uint64) voption =
        let applied = journal.DurableLsn
        if applied = Volatile.Read &snapshotLsn && min applied (Volatile.Read &verifiedLsn) <= Volatile.Read &snapshotVerified then ValueNone
        else
            let tieValue =
                if applied = 0UL then 0UL
                else
                    let struct (kind, payload) = journal.Read applied
                    tie kind payload
            ValueSome(struct (table.Capture(), applied, tieValue, min applied (Volatile.Read &verifiedLsn)))

    /// Writes a captured snapshot to <c>snap/</c> under the snapshot lock (a temporary file renamed
    /// over the old one; a failure or a cancellation leaves the old one or none, of two writers the
    /// later state stays); returns the LSN of the last snapshot written. Unless
    /// <paramref name="wait"/>, a write already running makes this one return without writing (the
    /// next due snapshot, or closing, writes it), so no caller waits for another's write.
    member private this.WriteCaptured(captured: struct (EpisodeTableImage * uint64 * uint64 * uint64) voption, cancellation: CancellationToken, wait: bool) : uint64 =
        match captured with
        | ValueNone -> ()
        | ValueSome(struct (image, applied, tieValue, verified)) ->
            use _ = image
            let started = Diagnostics.Stopwatch.GetTimestamp()
            let file = snapshotPath path
            let entered = if wait then (Monitor.Enter snapshotLock; true) else Monitor.TryEnter snapshotLock
            if entered then
              try
                if not snapshotsClosed && (applied > Volatile.Read &snapshotLsn || (applied = snapshotLsn && verified > snapshotVerified)) then
                    Directory.CreateDirectory(Path.GetDirectoryName file) |> ignore
                    let temporary = file + "." + Guid.NewGuid().ToString "N" + ".tmp"
                    try
                        do
                            use stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 1 <<< 16)
                            image.Write(stream, applied, tieValue, verified, cancellation)
                            // On the device before the rename: a power cut cannot leave the snapshot's
                            // name on bytes that never arrived (a damaged snapshot costs replaying
                            // every record).
                            stream.Flush true
                        File.Move(temporary, file, true)
                        Volatile.Write(&snapshotLsn, applied)
                        Volatile.Write(&snapshotVerified, verified)
                        this.Event(EventKind.Snapshot, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, int64 applied, int64 image.Rows, 0L)
                    with
                    | :? IOException
                    | :? UnauthorizedAccessException -> try File.Delete temporary with _ -> ()
                    | :? OperationCanceledException ->
                        (try File.Delete temporary with _ -> ())
                        reraise ()
              finally Monitor.Exit snapshotLock
        Volatile.Read &snapshotLsn

    /// Every record through this LSN was verified (VerifyTail).
    member _.VerifiedLsn = Volatile.Read &verifiedLsn

    /// Verifies the committed records after VerifiedLsn, once each: they read back intact (the
    /// journal's checksums and lengths) and are valid records of the mind's format that the table
    /// applied (a record it could not apply at opening is reported). VerifiedLsn advances record by
    /// record, so the work is O(records since the last call) and a cancelled call resumes where it
    /// stopped. Stops at the first problem, records it as a Verified event (none when there was
    /// nothing to verify) and returns it; VerifiedLsn then passes that record only, so the next
    /// call reports the next problem. Background work: a conversation runs it after each turn and
    /// when it opens, again after each invalid record. Raises OperationCanceledException when
    /// <paramref name="cancellation"/> stops it between two records.
    member this.VerifyTail(?cancellation: CancellationToken) : Result<unit, MindError> =
        let cancellation = defaultArg cancellation CancellationToken.None
        // Another call running advances VerifiedLsn for both: this one returns at once instead of
        // waiting for it (a turn that stops its caller never waits for another caller's run).
        if not (Monitor.TryEnter verifyLock) then Ok()
        else
        try
            let started = Diagnostics.Stopwatch.GetTimestamp()
            let from = Volatile.Read &verifiedLsn + 1UL
            let until = journal.DurableLsn
            if from > until then Ok()
            else
                let isEpisode = Mind.SpeakerIn table
                let mutable failure = None
                let mutable count = 0L
                let check =
                    { new RecordVisitor() with
                        member _.Visit(lsn, kind, payload) =
                            if lsn > until || cancellation.IsCancellationRequested then false
                            else
                                match Mind.RecordProblem(format, lsn, kind, payload, isEpisode) with
                                | ValueSome reason -> failure <- Some(InvalidRecord(lsn, reason))
                                | ValueNone ->
                                    if skippedSet.Contains lsn then
                                        failure <- Some(InvalidRecord(lsn, "the episode table could not apply it"))
                                count <- count + 1L
                                Volatile.Write(&verifiedLsn, lsn)
                                // A problem ends the call: VerifiedLsn passes the record (reported
                                // once) and the next call checks the records after it.
                                failure.IsNone }
                let result =
                    match journal.Verify(from, check), failure with
                    | Error(JournalError.Corrupt(file, offset, reason)), _ -> Error(Corrupt(file, offset, reason))
                    | Error(JournalError.Unreadable(p, reason)), _ -> Error(Unavailable(p, reason))
                    | Ok(), Some e -> Error e
                    | Ok(), None -> Ok()
                let firstProblem = match result with Error(InvalidRecord(lsn, _)) -> int64 lsn | _ -> 0L
                if count > 0L || result.IsError then
                    this.Event(EventKind.Verified, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, (if result.IsOk then 1L else 0L), firstProblem, count)
                cancellation.ThrowIfCancellationRequested()
                result
        finally Monitor.Exit verifyLock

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
        match Mind.EpisodeProblem payload with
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
                                          match Mind.EpisodeProblem payload with
                                          | ValueSome reason -> raise (InvalidDataException $"Episode %d{lsn} of '%s{path}' is damaged: %s{reason}")
                                          | ValueNone -> visitor.Visit(EpisodeCodec.decode lsn payload) })

    /// Why record <paramref name="lsn"/> of <paramref name="kind"/> is not valid in a mind of
    /// <paramref name="version"/> whose earlier episodes are <paramref name="episode"/> (LSNs below
    /// lsn, with their speakers), if it is not.
    static member internal RecordProblem(version: uint32, lsn: uint64, kind: uint32, payload: ReadOnlySpan<byte>, episode: uint64 -> Speaker voption) =
        let episodes (e: uint64) = (episode e).IsSome
        if not (MindRecord.isKnown version kind) then ValueSome $"no record kind %d{kind} in format %d{version}"
        elif kind = MindRecord.Episode then Mind.EpisodeProblem payload
        elif kind = MindRecord.Shown then
            match ShownCodec.decode payload with
            | Error reason -> ValueSome reason
            | Ok shown when shown.Reply >= lsn -> ValueSome $"the reply %d{shown.Reply} does not precede the record"
            | Ok shown -> Mind.ShownProblem(shown, episode)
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
    /// earlier episodes, replacements close no loop). Returns the first problem found. Its cost
    /// grows with the conversation: a maintenance tool (conversations run VerifyTail). Raises
    /// OperationCanceledException, recording nothing, when <paramref name="cancellation"/> stops it
    /// between two records.
    member this.Verify(?cancellation: CancellationToken) : Result<unit, MindError> =
        let cancellation = defaultArg cancellation CancellationToken.None
        let started = Diagnostics.Stopwatch.GetTimestamp()
        let mutable failure = None
        // Valid episodes are rows of the table; replacements are followed in a map of their own,
        // built in journal order, to find the loops the table refused.
        let isEpisode = Mind.SpeakerIn table
        // The replacement chains, as union-find links with path halving: a loop check is nearly
        // O(1), so the pass stays O(records) whatever the chains.
        let parents = Generic.Dictionary<uint64, uint64>()
        let chainEnd (e: uint64) =
            let mutable r = e
            let mutable going = true
            while going do
                match parents.TryGetValue r with
                | true, p ->
                    match parents.TryGetValue p with
                    | true, g ->
                        parents.[r] <- g
                        r <- g
                    | _ -> r <- p
                | _ -> going <- false
            r
        let loops (target: uint64) (by: uint64) = chainEnd by = target
        let check =
            { new RecordVisitor() with
                member _.Visit(lsn, kind, payload) =
                    match Mind.RecordProblem(format, lsn, kind, payload, isEpisode) with
                    | ValueSome reason -> failure <- Some(InvalidRecord(lsn, reason))
                    | ValueNone ->
                        if kind = MindRecord.Supersede then
                            match DecisionCodec.decode kind payload with
                            | Ok(struct (Decision.Supersede(target, by), _)) ->
                                if parents.ContainsKey target then failure <- Some(InvalidRecord(lsn, $"%d{target} is already replaced"))
                                elif loops target by then failure <- Some(InvalidRecord(lsn, $"replacing %d{target} by %d{by} closes a loop"))
                                else parents.[target] <- chainEnd by
                            | _ -> ()
                    failure.IsNone && not cancellation.IsCancellationRequested }
        let result =
            match journal.Verify check, failure with
            | Error(JournalError.Corrupt(file, offset, reason)), _ -> Error(Corrupt(file, offset, reason))
            | Error(JournalError.Unreadable(p, reason)), _ -> Error(Unavailable(p, reason))
            | Ok(), Some e -> Error e
            | Ok(), None -> Ok()
        cancellation.ThrowIfCancellationRequested()
        let firstProblem = match result with Error(InvalidRecord(lsn, _)) -> int64 lsn | _ -> 0L
        this.Event(EventKind.Verified, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, (if result.IsOk then 1L else 0L), firstProblem, 0L)
        result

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
                    | ValueSome(struct (t, applied, tieValue, verified)) when applied <= journal.DurableLsn ->
                        let tied =
                            applied = 0UL
                            || (let struct (kind, payload) = journal.Read applied
                                tie kind payload = tieValue)
                        // Rows imply records: a snapshot of rows names the last record it applied.
                        let rowsFit = if t.Count = 0 then true else applied > 0UL && (t.State(t.Count - 1)).Lsn <= applied
                        if tied && rowsFit then ValueSome(struct (t, applied, verified)) else ValueNone
                    | _ -> ValueNone
            with
            | :? IOException
            | :? UnauthorizedAccessException -> ValueNone
        let struct (table, from, verified) =
            match loaded with
            | ValueSome(struct (t, applied, verified)) -> struct (t, applied, verified)
            | ValueNone -> struct (EpisodeTable halfLife, 0UL, 0UL)
        let skipped = Generic.List<uint64>()
        let mutable replayed = 0UL
        journal.Scan(from + 1UL, { new RecordVisitor() with
                                     member _.Visit(lsn, kind, payload) =
                                         replayed <- replayed + 1UL
                                         if not (MindRecord.isKnown version kind) then skipped.Add lsn
                                         elif kind = MindRecord.Episode then
                                             if (Mind.EpisodeProblem payload).IsSome then skipped.Add lsn
                                             else
                                                 let struct (said, speaker) = EpisodeCodec.decodeHeader payload
                                                 table.Add(lsn, said, speaker) |> ignore
                                         elif kind = MindRecord.Shown then
                                             // What turns showed sets the rows' Shown flags; a
                                             // record the table cannot apply breaks the chain.
                                             match ShownCodec.decode payload with
                                             | Ok shown when shown.Reply < lsn && (Mind.ShownProblem(shown, Mind.SpeakerIn table)).IsNone ->
                                                 table.ApplyShown(lsn, shown)
                                             | _ ->
                                                 skipped.Add lsn
                                                 table.BreakShown()
                                         else
                                             // Decisions name earlier episodes: rows already added.
                                             let named (e: uint64) = e < lsn && table.RowOf e >= 0
                                             match DecisionCodec.decode kind payload with
                                             | Ok(struct (Decision.Supersede(target, by), at)) ->
                                                 if named target && named by && not (table.IsReplaced target) && not (table.WouldLoop(target, by)) then
                                                     table.Apply(Decision.Supersede(target, by), at)
                                                 else skipped.Add lsn
                                             | Ok(struct (decision, at)) ->
                                                 if named decision.Target then table.Apply(decision, at) else skipped.Add lsn
                                             | Error _ -> skipped.Add lsn
                                         true })
        struct (table, from, verified, replayed, skipped.ToArray())

    /// Opens (creating when missing) the mind of chat <paramref name="chat"/> of user
    /// <paramref name="user"/> under <paramref name="root"/>, and claims it. A mind written by a newer
    /// build (a format marker above MindFormat.Version) is refused, as is one an older build wrote
    /// (a marker below it) and a damaged or missing
    /// marker next to a journal; nothing is changed and the claim is released. Records the episode
    /// table cannot apply are left out of it (Skipped).
    static member Open(root: string, user: string, chat: string, ?options: MindOptions) : Result<Mind, MindError> =
        let options = defaultArg options MindOptions.Default
        let openedAt = Diagnostics.Stopwatch.GetTimestamp()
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
                                | Ok version when version < MindFormat.Version && version > 0u -> Error(OlderFormat(path, version))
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
                                | Ok(struct (table, snapshot, verified, replayed, skipped)) ->
                                    let events =
                                        try EventLog.Open(path, options.EventRing)
                                        with _ ->
                                            (journal :> IDisposable).Dispose()
                                            reraise ()
                                    let mind = new Mind(path, user, chat, claim, journal, table, events, version, snapshot, verified, replayed, skipped)
                                    try mind.Event(EventKind.Opened, 0UL, Diagnostics.Stopwatch.GetElapsedTime openedAt, int64 replayed, int64 skipped.Length, (if snapshot > 0UL then 1L else 0L))
                                    with _ ->
                                        (mind :> IDisposable).Dispose()
                                        reraise ()
                                    Ok mind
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
                                try this.WriteCaptured(this.CaptureSnapshot(), CancellationToken.None, true) |> ignore
                                with
                                | :? IOException
                                | :? InvalidDataException
                                | :? ObjectDisposedException -> ())
                finally
                    // A background snapshot still writing finishes (renamed or not) before the
                    // claim is released, and none starts after.
                    lock snapshotLock (fun () -> snapshotsClosed <- true)
                    try
                        try (events :> IDisposable).Dispose()
                        finally (journal :> IDisposable).Dispose()
                    finally (claim :> IDisposable).Dispose()
