namespace Llama3.Mind

open System
open System.Buffers
open System.Buffers.Binary
open System.IO
open System.IO.Hashing
open System.Threading
open Llama3.Core
open Llama3.Storage

/// The tokens of a mind's episodes under one tokenizer: a view, derived from the mind's journal and
/// rebuilt from it whenever it is missing, damaged, stale or made by another tokenizer.
///
/// It lives in <c>mind/views/tokens-&lt;key&gt;/</c>, a journal whose record n derives from the mind's
/// record n and has the same kind: the XxHash64 of the mind record's payload (8 bytes), then for an
/// episode the token ids of its text (little-endian i32). The key combines the tokenizer's
/// fingerprint, the tokenizers' implementation version, the runtime's major version (its Unicode
/// tables) and the ids the tokenizer gives a fixed probe of texts in many scripts, so a tokenizer
/// that tokenizes differently under the same metadata gets another view. Views of other tokenizers
/// are never touched.
///
/// The mind owns its views: TokenView.Open returns the one instance of a key for as long as the
/// mind is open, and the mind closes it. CatchUp tokenizes the records committed since it last
/// ran, committing a segment's worth at a time (work for the background, not for a turn); calls are
/// serialized. Tokens may be called from any thread.
[<Sealed>]
type TokenView private (directory: string, key: Fingerprint, mind: Mind, tokenizer: ITokenizer, options: JournalOptions, initial: Journal) =
    let mutable journal = initial
    let catchUpLock = obj ()
    /// Set when the mind closes the view (under catchUpLock): nothing reopens it afterwards.
    let mutable closed = false
    /// Set before Close waits for the lock: a running catch-up stops at its next record and
    /// commits what it did, so closing never waits for a whole backlog.
    let mutable closing = false

    /// Texts in many scripts whose token ids enter the view key (escapes keep the source ASCII).
    static let probe =
        [| "The quick brown fox jumps over the lazy dog. 0123456789 +-*/=<>()[]{}"
           "  leading spaces, tabs\tand\nnew lines\r\n"
           "Ol\u00e1, cora\u00e7\u00e3o! \u00bfQu\u00e9 tal? Stra\u00dfe, \u00e6\u00f8\u00e5, \u0131stanbul"
           "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u0393\u03b5\u03b9\u03ac \u03c3\u03bf\u03c5"
           "\u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd \u0928\u092e\u0938\u094d\u0924\u0947 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"
           "\u4f60\u597d\u4e16\u754c \u3053\u3093\u306b\u3061\u306f \uc548\ub155\ud558\uc138\uc694"
           "e\u0301 \ud83d\udc4b\ud83c\udffd \ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67 x\u00b2 \u221e \u2192" |]

    /// The view key of a tokenizer: its fingerprint and what it makes of the probe.
    static member KeyOf(tokenizer: ITokenizer, tokenizerFingerprint: Fingerprint) =
        TokenView.KeyWith(tokenizer, tokenizerFingerprint, Tokenization.ImplementationVersion, Environment.Version.Major)

    /// The view key under a given tokenizer implementation version and runtime major version.
    static member internal KeyWith(tokenizer: ITokenizer, tokenizerFingerprint: Fingerprint, implementation: int, runtime: int) =
        let ids =
            probe
            |> Array.collect (fun text ->
                let tokens = tokenizer.Encode text
                Array.append [| tokens.Length |] tokens)
        let bytes = Array.zeroCreate<byte> (4 * ids.Length + 8)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 0, 4), implementation)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 4, 4), runtime)
        for i in 0 .. ids.Length - 1 do BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 8 + 4 * i, 4), ids.[i])
        Fingerprint.combine "llama3.view.tokens.v1" [ tokenizerFingerprint; Fingerprint.ofBytes "llama3.view.tokens.probe.v1" (ReadOnlySpan bytes) ]

    /// Name of the views directory inside a mind.
    static member ViewsDirectory = "views"

    /// The view's directory.
    member _.Directory = directory
    member _.Key = key
    /// The last mind LSN the view covers.
    member _.Covered = (Volatile.Read &journal).DurableLsn

    /// Tokenizes the mind's records committed since the view last caught up, committing whenever a
    /// segment's worth is buffered and at the end (or as soon as the mind starts closing). Returns
    /// the LSN the view now covers. When it
    /// fails (the tokenizer, a damaged mind record), what was not committed is dropped and the
    /// error is raised; the next call goes on from the last commit.
    member _.CatchUp() : uint64 =
        lock catchUpLock (fun () ->
            if closed then raise (ObjectDisposedException "TokenView")
            let started = Diagnostics.Stopwatch.GetTimestamp()
            let target = mind.DurableLsn
            let first = journal.DurableLsn + 1UL
            if first <= target then
                let mutable buffered = 0L
                try
                    mind.Records(first, { new RecordVisitor() with
                                            member _.Visit(lsn, kind, payload) =
                                                if lsn <= target then
                                                    // DecodeEpisode raises for damage and for kinds
                                                    // the mind's format does not have.
                                                    let ids =
                                                        if kind = MindRecord.Episode || not (mind.Knows kind) then
                                                            tokenizer.Encode((mind.DecodeEpisode(lsn, kind, payload)).Text)
                                                        else Array.Empty<int>()
                                                    let size = 8 + 4 * ids.Length
                                                    let record = ArrayPool<byte>.Shared.Rent size
                                                    try
                                                        BinaryPrimitives.WriteUInt64LittleEndian(Span(record, 0, 8), XxHash64.HashToUInt64 payload)
                                                        for i in 0 .. ids.Length - 1 do
                                                            BinaryPrimitives.WriteInt32LittleEndian(Span(record, 8 + 4 * i, 4), ids.[i])
                                                        let appended = journal.Append(kind, ReadOnlySpan(record, 0, size))
                                                        if appended <> lsn then
                                                            raise (InvalidOperationException $"The token view appended record %d{appended} for mind record %d{lsn}")
                                                    finally
                                                        ArrayPool<byte>.Shared.Return record
                                                    buffered <- buffered + int64 size
                                                    if buffered >= options.SegmentBytes then
                                                        journal.Commit() |> ignore
                                                        buffered <- 0L
                                                lsn < target && not (Volatile.Read &closing) })
                    journal.Commit() |> ignore
                with failure ->
                    // Records appended but not committed would be numbered after the next ones:
                    // reopening the journal drops them.
                    (journal :> IDisposable).Dispose()
                    match Journal.Open(directory, options) with
                    | Ok j -> Volatile.Write(&journal, j)
                    | Error e -> raise (IOException($"The token view in '%s{directory}' cannot be reopened: %A{e}", failure))
                    reraise ()
            mind.Event(EventKind.CaughtUp, 0UL, Diagnostics.Stopwatch.GetElapsedTime started, int64 journal.DurableLsn, int64 (journal.DurableLsn + 1UL - first), 0L)
            journal.DurableLsn)

    /// The token ids of episode <paramref name="lsn"/>: from the view when it covers it and its
    /// record reads back, else from the tokenizer (a damaged view record is a cache miss).
    member _.Tokens(lsn: uint64) : int[] =
        let current = Volatile.Read &journal
        let fromView =
            if lsn >= 1UL && lsn <= current.DurableLsn then
                try
                    let struct (kind, payload) = current.Read lsn
                    if kind <> MindRecord.Episode then raise (ArgumentException($"Record %d{lsn} is not an episode", nameof lsn))
                    if payload.Length < 8 || (payload.Length - 8) % 4 <> 0 then ValueNone
                    else ValueSome(Array.init ((payload.Length - 8) / 4) (fun i -> BinaryPrimitives.ReadInt32LittleEndian(ReadOnlySpan(payload, 8 + 4 * i, 4))))
                with
                // A damaged record, or a journal a failed catch-up is replacing: a cache miss.
                | :? InvalidDataException
                | :? ObjectDisposedException -> ValueNone
            else ValueNone
        match fromView with
        | ValueSome ids -> ids
        | ValueNone -> tokenizer.Encode((mind.Episode lsn).Text)

    /// Opens the view of <paramref name="tokenizer"/> over <paramref name="mind"/>: the instance the
    /// mind already holds for that key, or the view on disk when it can be used, or a new empty one
    /// in place of what cannot (damaged, ahead of the mind, derived from other text). Call CatchUp
    /// to bring it up to the mind. A view directory that cannot be read for another reason (no file
    /// handles, no access) raises instead of being removed.
    static member Open(mind: Mind, tokenizer: ITokenizer, tokenizerFingerprint: Fingerprint, ?options: JournalOptions) : TokenView =
        let key = TokenView.KeyOf(tokenizer, tokenizerFingerprint)
        let directory = Path.Combine(mind.Path, TokenView.ViewsDirectory, $"tokens-%O{key}")
        let options = defaultArg options JournalOptions.Default
        mind.View(directory, fun () ->
            let usable (journal: Journal) =
                let covered = journal.DurableLsn
                covered <= mind.DurableLsn
                && (covered = 0UL
                    || (let struct (kind, payload) = journal.Read covered
                        let struct (sourceKind, source) = mind.Record covered
                        kind = sourceKind && payload.Length >= 8
                        && BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan(payload, 0, 8)) = XxHash64.HashToUInt64(ReadOnlySpan source)))
            let journal =
                let fresh () =
                    // A cache: what cannot be used is removed and built again from the mind.
                    if Directory.Exists directory then Directory.Delete(directory, true)
                    match Journal.Open(directory, options) with
                    | Ok j -> j
                    | Error e -> raise (IOException $"The token view in '%s{directory}' cannot be created: %A{e}")
                match Journal.Open(directory, options) with
                | Ok journal ->
                    let ok =
                        try usable journal
                        with
                        | :? InvalidDataException -> false
                        | _ ->
                            (journal :> IDisposable).Dispose()
                            reraise ()
                    if ok then journal
                    else
                        (journal :> IDisposable).Dispose()
                        fresh ()
                | Error(JournalError.Corrupt _) -> fresh ()
                | Error(JournalError.Unreadable(path, reason)) -> raise (IOException $"The token view in '%s{path}' cannot be read: %s{reason}")
            let view = new TokenView(directory, key, mind, tokenizer, options, journal)
            struct (box view, view.Close)) :?> TokenView

    /// Closes the view's journal; only the mind that owns the view calls it, when it closes.
    member private _.Close() =
        Volatile.Write(&closing, true)
        lock catchUpLock (fun () ->
            closed <- true
            ((Volatile.Read &journal) :> IDisposable).Dispose())
