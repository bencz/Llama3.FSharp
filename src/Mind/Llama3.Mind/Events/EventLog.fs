namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Threading
open NodaTime

/// What an event records. The meaning of an event's three numbers (A, B, C) depends on its kind.
type EventKind =
    /// The mind opened. A: records applied to the episode table; B: records it skipped; C: 1 when a
    /// snapshot was used.
    | Opened = 1us
    /// A snapshot of the episode table was written. A: its LSN; B: rows.
    | Snapshot = 2us
    /// The mind was verified. A: 1 when it is sound; B: the LSN of the first problem (0: none).
    | Verified = 3us
    /// A view caught up with the mind. A: the LSN it covers; B: records it added.
    | CaughtUp = 4us
    /// A turn began: the user's episode was recorded. A: its LSN.
    | TurnBegan = 16us
    /// The dialogue shown to the model was loaded. A: episodes shown; B: ChatSession.Position
    /// before the turn (what the session held after its last turn or restore).
    | Shown = 17us
    /// The conversation's session was restored from its file before the first turn after opening
    /// (a later restore inside a turn is not recorded). A: tokens restored; B: 0 when restored,
    /// else why not (1 damaged, 2 foreign, 3 too long, 4 none).
    | Restored = 18us
    /// The first token of the reply came. A: its position.
    | FirstToken = 19us
    /// The reply ended. A: reply tokens; B: prompt tokens fed; C: the reply episode's LSN.
    | Ended = 20us
    /// The conversation's cache was saved. A: tokens.
    | SessionSaved = 21us
    /// The turn was made durable. A: the durable LSN.
    | Committed = 22us
    /// Episodes were embedded (EmbeddingView). A: how many; B: the view's prefix after.
    | Embedded = 24us
    /// An episode could not be embedded. A: its row; B: 1 when it was stored as a zero vector (its
    /// text cannot be read or holds nothing to embed), 0 when the catch-up stopped (a file error).
    | EmbeddingFailed = 25us
    /// The reply's generation stopped. A: why (1 end of turn, 2 token limit, 3 context full,
    /// 4 cancelled, 5 halted by the hook between two tokens); B: the prompt's tokens; C: the tokens
    /// the conversation's session holds after it.
    | Stopped = 23us

/// One event: what happened, when, in which turn, how long it took and its numbers.
[<Struct>]
type MindEvent =
    { Kind: EventKind
      /// When it happened (UTC).
      At: Instant
      /// The turn it belongs to: the LSN of the turn's user episode (0 outside turns).
      Turn: uint64
      Duration: Duration
      A: int64
      B: int64
      C: int64 }

/// The binary form of events: a 64-byte file header (magic "LLEVENT1", version 1, record size 64,
/// CRC-32 of bytes 0..59 at 60), then 64-byte records: CRC-32 of bytes 4..63 at 0, kind u16 at 4,
/// zero u16 at 6, the instant in Unix nanoseconds i64 at 8, the turn u64 at 16, the duration in
/// nanoseconds i64 at 24, A, B, C i64 at 32, 40, 48, zero u64 at 56.
module internal EventCodec =

    [<Literal>]
    let Size = 64

    let Magic = BinaryPrimitives.ReadUInt64LittleEndian("LLEVENT1"B)

    let header () =
        let h = Array.zeroCreate<byte> Size
        BinaryPrimitives.WriteUInt64LittleEndian(Span h, Magic)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 8, 4), 1u)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 12, 4), uint32 Size)
        BinaryPrimitives.WriteUInt32LittleEndian(Span(h, 60, 4), Crc32.HashToUInt32(ReadOnlySpan(h, 0, 60)))
        h

    let isHeader (src: ReadOnlySpan<byte>) =
        src.Length >= Size
        && BinaryPrimitives.ReadUInt64LittleEndian src = Magic
        && BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 8) = 1u
        && BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 12) = uint32 Size
        && BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 60) = Crc32.HashToUInt32(src.Slice(0, 60))

    /// <paramref name="d"/> in nanoseconds, clamped to the int64 range (about 292 years each way):
    /// exact inside it, the nearest end past it.
    let nanosecondsOf (d: Duration) =
        if d >= Duration.FromNanoseconds Int64.MaxValue then Int64.MaxValue
        elif d <= Duration.FromNanoseconds Int64.MinValue then Int64.MinValue
        else d.ToInt64Nanoseconds()

    /// The event as a record holds it: its instant (since the epoch) and duration clamped by
    /// nanosecondsOf, so recording one never raises and the ring agrees with the file.
    let normalize (e: MindEvent) =
        { e with
            At = Instant.FromUnixTimeTicks(0L).PlusNanoseconds(nanosecondsOf (e.At - Instant.FromUnixTimeTicks 0L))
            Duration = Duration.FromNanoseconds(nanosecondsOf e.Duration) }

    let encode (dest: Span<byte>) (e: MindEvent) =
        dest.Slice(0, Size).Clear()
        BinaryPrimitives.WriteUInt16LittleEndian(dest.Slice 4, uint16 e.Kind)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 8, nanosecondsOf (e.At - Instant.FromUnixTimeTicks 0L))
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 16, e.Turn)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 24, nanosecondsOf e.Duration)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 32, e.A)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 40, e.B)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 48, e.C)
        BinaryPrimitives.WriteUInt32LittleEndian(dest, Crc32.HashToUInt32(Span<byte>.op_Implicit (dest.Slice(4, Size - 4))))

    /// The event a record holds, when it is intact.
    let tryDecode (src: ReadOnlySpan<byte>) =
        if src.Length < Size
           || BinaryPrimitives.ReadUInt32LittleEndian src <> Crc32.HashToUInt32(src.Slice(4, Size - 4))
           || BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 6) <> 0us
           || BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 56) <> 0UL then ValueNone
        else
            ValueSome
                { Kind = LanguagePrimitives.EnumOfValue(BinaryPrimitives.ReadUInt16LittleEndian(src.Slice 4))
                  At = Instant.FromUnixTimeTicks(0L).PlusNanoseconds(BinaryPrimitives.ReadInt64LittleEndian(src.Slice 8))
                  Turn = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 16)
                  Duration = Duration.FromNanoseconds(BinaryPrimitives.ReadInt64LittleEndian(src.Slice 24))
                  A = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 32)
                  B = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 40)
                  C = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 48) }

/// The events of a mind: telemetry for the mind's own loops (homeostasis) and for long tests, not
/// truth. Kept in <c>events.bin</c> in the mind's directory and in a ring of the most recent ones in
/// RAM. Each record is handed to the operating system as it comes (one write, no buffer in the
/// process), never flushed to the device: a crash of the process loses none, a power cut may lose
/// the last ones, never the file. A write that fails (a full disk) turns the log to RAM only: the
/// mind's real work never fails for its telemetry. Opening checks only the end (records are
/// appended whole, so a crash tears only the end): it cuts the records at the end that are not
/// intact and reads the last ones into the ring, whatever the file's length. A record damaged in
/// the middle is skipped by ReadAll. A header torn while the log was created (a prefix of a header)
/// is written again; a file whose header is not an event log's is never written: the log is then
/// kept in RAM only. Every member may be called from any thread.
[<Sealed>]
type EventLog private (path: string, stream0: FileStream option, ring: MindEvent[], held0: int64, count0: int64) =
    let gate = obj ()
    let mutable stream = stream0
    let record = Array.zeroCreate<byte> EventCodec.Size
    /// Events held by the ring so far (its write position).
    let mutable held = held0
    /// Events in the file (or, in RAM only, recorded).
    let mutable count = count0

    /// The file name inside a mind.
    static member FileName = "events.bin"

    /// Whether events reach the file (false: a foreign file was found, or a write failed; RAM only).
    member _.Persistent = lock gate (fun () -> stream.IsSome)
    member _.Path = path
    /// Events in the log (in the file and recorded since).
    member _.Count = Interlocked.Read &count

    /// Records an event. Never raises for the file: a failed write leaves the log in RAM only.
    member _.Record(e: MindEvent) =
        lock gate (fun () ->
            match stream with
            | Some s ->
                EventCodec.encode (Span record) e
                try
                    s.Write(record, 0, record.Length)
                with
                | :? IOException
                | :? ObjectDisposedException
                | :? UnauthorizedAccessException ->
                    // Cut a partial record so the file still ends at a whole one, then stay in RAM.
                    try s.SetLength(int64 EventCodec.Size * (count + 1L)) with _ -> ()
                    s.Dispose()
                    stream <- None
            | None -> ()
            ring.[int (held % int64 ring.Length)] <- EventCodec.normalize e
            held <- held + 1L
            count <- count + 1L)

    /// The most recent events, oldest first (at most the ring's size).
    member _.Recent(n: int) =
        lock gate (fun () ->
            let k = int (min (int64 (min n ring.Length)) held)
            Array.init k (fun i -> ring.[int ((held - int64 k + int64 i) % int64 ring.Length)]))

    /// Up to <paramref name="count"/> intact events of the file from record <paramref name="first"/>
    /// on, in order (a damaged record is skipped); without a file, from the ring.
    member this.Read(first: int64, count: int) : MindEvent[] =
        if first < 0L then raise (ArgumentOutOfRangeException(nameof first, first, "Not negative"))
        if count < 0 then raise (ArgumentOutOfRangeException(nameof count, count, "Not negative"))
        let file = lock gate (fun () -> stream.IsSome)
        if not file then
            let recent = this.Recent ring.Length
            let skip = int (min (int64 recent.Length) (max 0L (first - (this.Count - int64 recent.Length))))
            recent.[skip .. min (recent.Length - 1) (skip + count - 1)]
        else
            use reader = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite ||| FileShare.Delete, 1)
            let records = (reader.Length - int64 EventCodec.Size) / int64 EventCodec.Size
            let take = int (min (int64 count) (max 0L (records - first)))
            let events = Collections.Generic.List<MindEvent>(take)
            let chunk = Array.zeroCreate<byte> (EventCodec.Size * min (max take 1) 4096)
            let mutable at = first
            while at < first + int64 take do
                let n = int (min (int64 (chunk.Length / EventCodec.Size)) (first + int64 take - at))
                reader.Position <- int64 EventCodec.Size * (at + 1L)
                reader.ReadExactly(chunk, 0, n * EventCodec.Size)
                for i in 0 .. n - 1 do
                    match EventCodec.tryDecode (ReadOnlySpan(chunk, i * EventCodec.Size, EventCodec.Size)) with
                    | ValueSome e -> events.Add e
                    | ValueNone -> ()
                at <- at + int64 n
            events.ToArray()

    /// Every intact event of the file, in order; raises when they are more than an array holds
    /// (Read takes ranges).
    member this.ReadAll() : MindEvent[] =
        let n = this.Count
        if n > int64 (Array.MaxLength / 2) then invalidOp $"%d{n} events: read them in ranges"
        this.Read(0L, int n)

    /// Opens (creating when missing) the event log of the mind in <paramref name="mindPath"/>,
    /// keeping the last <paramref name="ringSize"/> events in RAM. A file that cannot be opened,
    /// read or written (no access, a full disk, a device) leaves the log in RAM only.
    static member Open(mindPath: string, ringSize: int) =
        if ringSize < 1 then raise (ArgumentOutOfRangeException(nameof ringSize, ringSize, "At least one"))
        let path = Path.Combine(mindPath, EventLog.FileName)
        let ring = Array.zeroCreate<MindEvent> ringSize
        try EventLog.OpenFile(path, ring)
        with
        | :? IOException
        | :? UnauthorizedAccessException -> new EventLog(path, None, ring, 0L, 0L)

    static member private OpenFile(path: string, ring: MindEvent[]) =
        let ringSize = ring.Length
        // No buffer in the process: each record is one write, seen at once by other readers.
        let stream = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.ReadWrite, 1)
        try
            // A header torn while the log was created (a prefix of it, or nothing) is begun again.
            let tornHeader =
                stream.Length < int64 EventCodec.Size
                && (let bytes = Array.zeroCreate<byte> (int stream.Length)
                    stream.ReadExactly(bytes, 0, bytes.Length)
                    ReadOnlySpan(EventCodec.header ()).StartsWith(ReadOnlySpan bytes))
            if tornHeader then
                stream.SetLength 0L
                stream.Position <- 0L
            if stream.Length = 0L then
                let written =
                    try
                        stream.Write(EventCodec.header (), 0, EventCodec.Size)
                        true
                    with :? IOException -> false
                if written then new EventLog(path, Some stream, ring, 0L, 0L)
                else
                    // No room for even the header (a full disk): the log lives in RAM.
                    stream.Dispose()
                    new EventLog(path, None, ring, 0L, 0L)
            else
                let header = Array.zeroCreate<byte> EventCodec.Size
                let got = stream.ReadAtLeast(Span header, EventCodec.Size, false)
                if got < EventCodec.Size || not (EventCodec.isHeader (ReadOnlySpan header)) then
                    // Not an event log (or a torn header): never overwritten, events stay in RAM.
                    stream.Dispose()
                    new EventLog(path, None, ring, 0L, 0L)
                else
                    // Records are appended whole, one after another: a crash can only tear the end.
                    // Whole records first, then from the last one back while they are not intact.
                    let record = Array.zeroCreate<byte> EventCodec.Size
                    let readAt (index: int64) =
                        stream.Position <- int64 EventCodec.Size * (index + 1L)
                        stream.ReadAtLeast(Span record, EventCodec.Size, false) = EventCodec.Size
                        && (EventCodec.tryDecode (ReadOnlySpan record)).IsSome
                    let mutable intact = (stream.Length - int64 EventCodec.Size) / int64 EventCodec.Size
                    while intact > 0L && not (readAt (intact - 1L)) do
                        intact <- intact - 1L
                    let goodLength = int64 EventCodec.Size * (intact + 1L)
                    if stream.Length <> goodLength then stream.SetLength goodLength
                    // The ring: the last records (one damaged in the middle is left out of it).
                    let first = max 0L (intact - int64 ringSize)
                    let mutable held = 0L
                    for index in first .. intact - 1L do
                        if readAt index then
                            match EventCodec.tryDecode (ReadOnlySpan record) with
                            | ValueSome e ->
                                ring.[int (held % int64 ringSize)] <- e
                                held <- held + 1L
                            | ValueNone -> ()
                    stream.Position <- goodLength
                    new EventLog(path, Some stream, ring, held, intact)
        with _ ->
            stream.Dispose()
            reraise ()

    interface IDisposable with
        member _.Dispose() =
            lock gate (fun () ->
                stream |> Option.iter (fun s -> s.Dispose())
                stream <- None)
