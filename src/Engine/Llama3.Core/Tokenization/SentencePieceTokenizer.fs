namespace Llama3.Core

open System
open System.Buffers
open System.Buffers.Binary
open System.IO
open System.Numerics
open System.Text

/// Polynomial hashing of byte strings modulo the Mersenne prime 2^61 - 1, with a base drawn at
/// random once per process: the hash of every prefix and suffix of a string comes in O(1) from its
/// prefix hashes, and no input can be built in advance to collide (a fixed modulus 2^64 would be
/// broken by Thue-Morse strings). Each byte enters as byte + 1, so leading zero bytes count.
module internal PieceHash =

    [<Literal>]
    let Prime = 0x1FFFFFFFFFFFFFFFUL

    /// a * b mod 2^61 - 1, for a and b below the prime: 2^61 = 1 folds the 122-bit product.
    let inline mulMod (a: uint64) (b: uint64) =
        let mutable low = 0UL
        let high = Math.BigMul(a, b, &low)
        let folded = ((high <<< 3) ||| (low >>> 61)) + (low &&& Prime)
        let folded = (folded &&& Prime) + (folded >>> 61)
        if folded >= Prime then folded - Prime else folded

    let inline addMod (a: uint64) (b: uint64) =
        let sum = a + b
        if sum >= Prime then sum - Prime else sum

    let inline subMod (a: uint64) (b: uint64) = if a >= b then a - b else a + Prime - b

    let ``base`` =
        let bytes = Security.Cryptography.RandomNumberGenerator.GetBytes 8
        256UL + BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan bytes) % (Prime - 512UL)

    let inline step (hash: uint64) (b: byte) = addMod (mulMod hash ``base``) (uint64 b + 1UL)

    let ofSpan (bytes: ReadOnlySpan<byte>) =
        let mutable hash = 0UL
        for b in bytes do hash <- step hash b
        hash

/// Byte strings (the tokenizer's pieces) to their first id, in an open-addressing table: a power of
/// two of slots, linear probing on PieceHash, bytes compared only when hashes match. Immutable once
/// built; lookups allocate nothing. Duplicate pieces keep their first id, as a dictionary filled in
/// id order would.
[<Sealed>]
type internal PieceTable(pieces: byte[][]) =
    let bits = max 4 (64 - BitOperations.LeadingZeroCount(uint64 (2 * pieces.Length)))
    let mask = (1 <<< bits) - 1
    let slots = Array.create (1 <<< bits) -1
    let hashes = pieces |> Array.map (fun p -> PieceHash.ofSpan (ReadOnlySpan p))
    let home (hash: uint64) = int ((hash * 0x9E3779B97F4A7C15UL) >>> (64 - bits))
    let find (hash: uint64) (bytes: ReadOnlySpan<byte>) =
        let mutable s = home hash
        while slots.[s] <> -1 && not (hashes.[slots.[s]] = hash && ReadOnlySpan(pieces.[slots.[s]]).SequenceEqual bytes) do
            s <- (s + 1) &&& mask
        s
    do
        for id in 0 .. pieces.Length - 1 do
            let s = find hashes.[id] (ReadOnlySpan pieces.[id])
            if slots.[s] = -1 then slots.[s] <- id

    /// The first id whose piece is <paramref name="bytes"/>, or -1.
    member _.Find(bytes: ReadOnlySpan<byte>) = slots.[find (PieceHash.ofSpan bytes) bytes]

    /// Find, given the PieceHash of the bytes.
    member _.FindHashed(hash: uint64, bytes: ReadOnlySpan<byte>) = slots.[find hash bytes]

/// Which piece two adjacent pieces merge into: (left id, right id) -> the first id whose piece is
/// their concatenation, for ids canonical in the PieceTable sense. Built once: every piece is cut
/// at every byte (prefix and suffix hashes from its prefix hashes, O(1) a cut), keeping the cuts
/// whose halves are pieces; and when the empty string is a piece, it merges with every piece into
/// that piece. A merge then costs one probe of an open-addressing table.
[<Sealed>]
type internal MergeTable(pieces: byte[][], table: PieceTable) =
    let found = Collections.Generic.List<struct (uint64 * int)>()
    do
        let mutable prefix = Array.zeroCreate<uint64> 64
        let mutable power = Array.zeroCreate<uint64> 64
        for v in 0 .. pieces.Length - 1 do
            let s = pieces.[v]
            if s.Length >= 2 && table.Find(ReadOnlySpan s) = v then
                if prefix.Length <= s.Length then
                    prefix <- Array.zeroCreate (2 * s.Length + 1)
                    power <- Array.zeroCreate (2 * s.Length + 1)
                prefix.[0] <- 0UL
                power.[0] <- 1UL
                for i in 0 .. s.Length - 1 do
                    prefix.[i + 1] <- PieceHash.step prefix.[i] s.[i]
                    power.[i + 1] <- PieceHash.mulMod power.[i] PieceHash.``base``
                let whole = prefix.[s.Length]
                for k in 1 .. s.Length - 1 do
                    let a = table.FindHashed(prefix.[k], ReadOnlySpan(s, 0, k))
                    if a >= 0 then
                        let suffix = PieceHash.subMod whole (PieceHash.mulMod prefix.[k] power.[s.Length - k])
                        let b = table.FindHashed(suffix, ReadOnlySpan(s, k, s.Length - k))
                        if b >= 0 then found.Add(struct ((uint64 a <<< 32) ||| uint64 b, v))
        let empty = table.Find ReadOnlySpan.Empty
        if empty >= 0 then
            for v in 0 .. pieces.Length - 1 do
                if table.Find(ReadOnlySpan pieces.[v]) = v then
                    found.Add(struct ((uint64 v <<< 32) ||| uint64 empty, v))
                    if v <> empty then found.Add(struct ((uint64 empty <<< 32) ||| uint64 v, v))
    let bits = max 4 (64 - BitOperations.LeadingZeroCount(uint64 (2 * found.Count)))
    let mask = (1 <<< bits) - 1
    let keys = Array.zeroCreate<uint64> (1 <<< bits)
    let values = Array.create (1 <<< bits) -1
    let home (key: uint64) = int ((key * 0x9E3779B97F4A7C15UL) >>> (64 - bits))
    do
        for struct (key, v) in found do
            let mutable s = home key
            while values.[s] <> -1 && keys.[s] <> key do s <- (s + 1) &&& mask
            keys.[s] <- key
            values.[s] <- v

    /// The merged piece of canonical ids <paramref name="left"/> and <paramref name="right"/>, or -1.
    member _.Find(left: int, right: int) =
        let key = (uint64 left <<< 32) ||| uint64 right
        let mutable s = home key
        while values.[s] <> -1 && keys.[s] <> key do s <- (s + 1) &&& mask
        values.[s]

/// A merge waiting in the queue. The key orders candidates as the reference greedy loop picks
/// them: highest score first, then the leftmost pair (its left symbol's index in the original
/// sequence, which merges never reorder).
[<Struct>]
type internal MergeCandidate =
    { Key: uint64
      Right: int
      LeftId: int
      RightId: int
      Merged: int }

/// The llama2.c tokenizer. Encoding gives exactly the ids of the reference algorithm (llama2.c's
/// encode: a dummy-prefix space, one piece per UTF-8 character or byte fallback, then repeatedly
/// the adjacent pair whose merged piece scores highest, the leftmost on ties, while one scores above
/// -1e10), so ids match llama3.cu. It gets them in O(n log n): merges come from a precomputed
/// table, candidates from a priority queue over a linked list of symbols, stale candidates are
/// skipped when they surface. Working memory is rented from the shared pools for each call (and
/// returned), so a long text holds nothing afterwards; in steady state encoding allocates only its
/// result.
[<Sealed>]
type SentencePieceTokenizer private (pieces: byte[][], scores: float32[], maxTokenLength: int) =
    let table = PieceTable pieces
    let merges = MergeTable(pieces, table)
    /// The first id of each id's piece: merges are looked up between canonical ids.
    let canonical = Array.init pieces.Length (fun i -> table.Find(ReadOnlySpan pieces.[i]))
    let space = table.Find(ReadOnlySpan " "B)

    /// A score as a key that sorts the highest score first: IEEE bits made monotonic, then
    /// inverted; -0.0 is +0.0, as the reference's comparison has it.
    static let rank (score: float32) =
        let bits = BitConverter.SingleToInt32Bits(if score = 0.0f then 0.0f else score)
        let ordered = if bits < 0 then ~~~(uint32 bits) else uint32 bits ||| 0x80000000u
        ~~~ordered

    static member Load(path: string, vocabSize: int) = SentencePieceTokenizer.Parse(File.ReadAllBytes path, vocabSize)

    /// The tokenizer the bytes of a llama2.c <c>tokenizer.bin</c> hold: its first
    /// <paramref name="vocabSize"/> pieces (the checkpoint's vocabulary size).
    static member Parse(bytes: byte[], vocabSize: int) =
        use stream = new MemoryStream(bytes, false)
        use r = new BinaryReader(stream)
        let maxLen = r.ReadInt32()
        let scores = Array.zeroCreate<float32> vocabSize
        let pieces =
            Array.init vocabSize (fun i ->
                scores.[i] <- r.ReadSingle()
                let len = r.ReadInt32()
                r.ReadBytes len)
        SentencePieceTokenizer(pieces, scores, maxLen)

    member _.MaxTokenLength = maxTokenLength
    member _.Scores = scores

    /// Queues the merge of symbols <paramref name="left"/> and <paramref name="right"/> when their
    /// pieces merge into one scoring above the reference's floor; returns the new queue size.
    member private _.Offer(ids: int[], heap: MergeCandidate[], size: int, left: int, right: int) =
        let merged = merges.Find(canonical.[ids.[left]], canonical.[ids.[right]])
        if merged < 0 || not (scores.[merged] > -1e10f) then size
        else
            let candidate = { Key = (uint64 (rank scores.[merged]) <<< 32) ||| uint64 (uint32 left); Right = right; LeftId = ids.[left]; RightId = ids.[right]; Merged = merged }
            let mutable i = size
            let mutable rising = true
            while rising && i > 0 do
                let parent = (i - 1) >>> 1
                if candidate.Key < heap.[parent].Key then
                    heap.[i] <- heap.[parent]
                    i <- parent
                else rising <- false
            heap.[i] <- candidate
            size + 1

    interface ITokenizer with
        member _.VocabSize = pieces.Length
        member _.BosId = Some 1
        member _.EosId = Some 2

        member this.Encode(text: string) =
            let byteCount = Encoding.UTF8.GetByteCount text
            if byteCount = 0 then Array.Empty<int>()
            else
                let symbols = byteCount + 1
                let bytes = ArrayPool<byte>.Shared.Rent byteCount
                let ids = ArrayPool<int>.Shared.Rent symbols
                let next = ArrayPool<int>.Shared.Rent symbols
                let prev = ArrayPool<int>.Shared.Rent symbols
                // Every merge removes a symbol and queues at most two candidates.
                let heap = ArrayPool<MergeCandidate>.Shared.Rent(3 * symbols)
                try
                    Encoding.UTF8.GetBytes(text, 0, text.Length, bytes, 0) |> ignore
                    // The dummy prefix, then one piece per UTF-8 character of at most 4 bytes, or
                    // its bytes one by one (byte_fallback: ids 3 to 258 are the bytes).
                    ids.[0] <- space
                    let mutable n = 1
                    let mutable start = 0
                    for i in 0 .. byteCount - 1 do
                        if (bytes.[i] &&& 0xC0uy) <> 0x80uy then start <- i
                        let length = i - start + 1
                        let following = if i + 1 < byteCount then bytes.[i + 1] else 0uy
                        if not ((following &&& 0xC0uy) = 0x80uy && length < 4) then
                            let id = table.Find(ReadOnlySpan(bytes, start, length))
                            if id <> -1 then
                                ids.[n] <- id
                                n <- n + 1
                            else
                                for b in start .. i do
                                    ids.[n] <- int bytes.[b] + 3
                                    n <- n + 1
                            start <- i + 1
                    for i in 0 .. n - 1 do
                        next.[i] <- i + 1
                        prev.[i] <- i - 1
                    next.[n - 1] <- -1
                    let mutable size = 0
                    for i in 0 .. n - 2 do size <- this.Offer(ids, heap, size, i, i + 1)
                    // Merge the best candidate while one is queued; a candidate whose symbols
                    // changed or went away since it was queued is stale and skipped. A removed
                    // symbol is marked by prev = -2 (no live symbol has it: the first one has -1).
                    while size > 0 do
                        let top = heap.[0]
                        size <- size - 1
                        let last = heap.[size]
                        let mutable i = 0
                        let mutable sinking = true
                        while sinking do
                            let l = 2 * i + 1
                            if l >= size then sinking <- false
                            else
                                let child = if l + 1 < size && heap.[l + 1].Key < heap.[l].Key then l + 1 else l
                                if heap.[child].Key < last.Key then
                                    heap.[i] <- heap.[child]
                                    i <- child
                                else sinking <- false
                        if size > 0 then heap.[i] <- last
                        let left = int (uint32 top.Key)
                        let right = top.Right
                        if prev.[left] <> -2 && prev.[right] <> -2 && next.[left] = right && ids.[left] = top.LeftId && ids.[right] = top.RightId then
                            ids.[left] <- top.Merged
                            let after = next.[right]
                            next.[left] <- after
                            prev.[right] <- -2
                            if after >= 0 then
                                prev.[after] <- left
                                size <- this.Offer(ids, heap, size, left, after)
                            if prev.[left] >= 0 then size <- this.Offer(ids, heap, size, prev.[left], left)
                    let mutable count = 0
                    let mutable i = 0
                    while i >= 0 do
                        count <- count + 1
                        i <- next.[i]
                    let result = Array.zeroCreate<int> count
                    i <- 0
                    for k in 0 .. count - 1 do
                        result.[k] <- ids.[i]
                        i <- next.[i]
                    result
                finally
                    ArrayPool<byte>.Shared.Return bytes
                    ArrayPool<int>.Shared.Return ids
                    ArrayPool<int>.Shared.Return next
                    ArrayPool<int>.Shared.Return prev
                    ArrayPool<MergeCandidate>.Shared.Return heap

        member _.Decode(previous: int, token: int) =
            let piece = pieces.[token]
            let piece =
                if previous = 1 && piece.Length > 0 && piece.[0] = ' 'B then piece.AsSpan(1).ToArray() else piece
            // Raw byte tokens look like "<0x0A>".
            let isHex (b: byte) = (b >= '0'B && b <= '9'B) || (b >= 'A'B && b <= 'F'B) || (b >= 'a'B && b <= 'f'B)
            let hexValue (b: byte) =
                if b <= '9'B then int (b - '0'B) elif b >= 'a'B then int (b - 'a'B) + 10 else int (b - 'A'B) + 10
            let decoded =
                if piece.Length >= 5 && piece.[0] = '<'B && piece.[1] = '0'B && piece.[2] = 'x'B && isHex piece.[3] then
                    let v = if isHex piece.[4] then (hexValue piece.[3] <<< 4) ||| hexValue piece.[4] else hexValue piece.[3]
                    [| byte v |]
                else piece
            // safe_printf: drop lone ASCII control bytes (bytes >= 0x80 are kept so UTF-8 can be reassembled).
            if decoded.Length = 1 then
                let b = decoded.[0]
                let printable = (b >= 0x20uy && b < 0x7Fuy) || (b >= 0x09uy && b <= 0x0Duy) || b >= 0x80uy
                if printable then decoded else Array.empty
            else decoded

        member _.TryGetSpecial(text: string) =
            match text with
            | "<s>" -> Some 1
            | "</s>" -> Some 2
            | _ -> None

        member _.Kind(token: int) =
            if token = 0 then TokenKind.Unknown
            elif token <= 2 then TokenKind.Control
            elif token < 259 then TokenKind.Byte
            else TokenKind.Normal

        member _.TokenText(token: int) = Encoding.UTF8.GetString pieces.[token]
