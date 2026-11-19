namespace Llama3.Core

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open System.Text

/// A byte trie of token texts, compacted: each node's children are a sorted range of edges (a byte
/// and a child), found by binary search; the root's children are direct (256 slots).
[<Sealed>]
type internal ByteTrie private (rootChildren: int[], childStart: int[], childCount: int[], edgeBytes: byte[], edgeChild: int[], value: int[]) =

    /// The trie of the keys <paramref name="take"/> accepts (value: the key's index; a key given
    /// twice keeps the last, as llama.cpp's trie does); empty keys are skipped.
    static member Build(keys: byte[][], take: int -> bool) =
        let children = Dictionary<struct (int * byte), int>()
        let values = List<int>([ -1 ])
        for k in 0 .. keys.Length - 1 do
            if take k && keys.[k].Length > 0 then
                let mutable node = 0
                for b in keys.[k] do
                    match children.TryGetValue(struct (node, b)) with
                    | true, child -> node <- child
                    | _ ->
                        let child = values.Count
                        values.Add -1
                        children.[struct (node, b)] <- child
                        node <- child
                values.[node] <- k
        let nodes = values.Count
        let counts = Array.zeroCreate<int> nodes
        for KeyValue(struct (parent, _), _) in children do counts.[parent] <- counts.[parent] + 1
        let start = Array.zeroCreate<int> nodes
        let mutable total = 0
        for n in 0 .. nodes - 1 do
            start.[n] <- total
            total <- total + counts.[n]
        let edgeBytes = Array.zeroCreate<byte> total
        let edgeChild = Array.zeroCreate<int> total
        let fill = Array.copy start
        for KeyValue(struct (parent, b), child) in children do
            edgeBytes.[fill.[parent]] <- b
            edgeChild.[fill.[parent]] <- child
            fill.[parent] <- fill.[parent] + 1
        for n in 0 .. nodes - 1 do
            if counts.[n] > 1 then Array.Sort(edgeBytes, edgeChild, start.[n], counts.[n])
        let root = Array.create 256 -1
        for i in start.[0] .. start.[0] + counts.[0] - 1 do root.[int edgeBytes.[i]] <- edgeChild.[i]
        ByteTrie(root, start, counts, edgeBytes, edgeChild, values.ToArray())

    /// The child of <paramref name="node"/> by <paramref name="b"/>, or -1.
    member _.Child(node: int, b: byte) =
        if node = 0 then rootChildren.[int b]
        else
            let mutable lo = childStart.[node]
            let mutable hi = lo + childCount.[node] - 1
            let mutable found = -1
            while found < 0 && lo <= hi do
                let mid = (lo + hi) >>> 1
                let m = edgeBytes.[mid]
                if m = b then found <- edgeChild.[mid]
                elif m < b then lo <- mid + 1
                else hi <- mid - 1
            found

    /// The key index that ends at <paramref name="node"/>, or -1.
    member _.Value(node: int) = value.[node]

/// The SentencePiece unigram tokenizer of GGUF <c>tokenizer.ggml.model = "t5"</c> (T5, XLM-RoBERTa,
/// bge-m3), giving llama.cpp's ids for plain text (no special-token parsing):
/// <list type="number">
/// <item>the text's UTF-8 bytes are split at the user-defined pieces, the longest pieces first
/// (equal lengths by id), each piece at its leftmost occurrences, so a found piece is its own
/// token;</item>
/// <item>each fragment left is normalized on its own: a prefix of a user-defined piece is kept as
/// it is, otherwise the longest key of the precompiled character map (an XOR-compressed compact
/// double array) is replaced by its string, otherwise one UTF-8 sequence is copied (a byte that
/// starts none becomes U+FFFD); spaces become U+2581 (a U+2581 before the first word, and runs of
/// spaces made one, as the vocabulary says);</item>
/// <item>the best segmentation of the normalized fragment by the sum of piece scores (in double
/// precision) is found by a Viterbi pass over a byte trie of the normal, user-defined and unused
/// pieces; a code point no piece covers is the unknown token with the lowest normal score minus
/// 10, and unknown tokens in a row become one.</item>
/// </list>
/// Splitting costs O(user-defined pieces x text bytes) (a vectorized search per piece); the rest is
/// linear in the text times the longest piece.
[<Sealed>]
type UnigramTokenizer
    private
    (
        pieces: string[],
        scores: float32[],
        kinds: TokenKind[],
        charsmap: uint32[],
        replacements: byte[],
        addSpacePrefix: bool,
        mergeSpaces: bool,
        bos: int option,
        eos: int option,
        unknown: int
    ) =
    let pieceBytes = pieces |> Array.map (fun p -> Encoding.UTF8.GetBytes p)
    let matcher =
        ByteTrie.Build(pieceBytes, fun k ->
            kinds.[k] = TokenKind.Normal || kinds.[k] = TokenKind.UserDefined || kinds.[k] = TokenKind.Unused)
    let userDefined = ByteTrie.Build(pieceBytes, fun k -> kinds.[k] = TokenKind.UserDefined)
    /// The user-defined pieces the text is split at: longest first, equal lengths by id.
    let splitters =
        [| for k in 0 .. kinds.Length - 1 do
               if kinds.[k] = TokenKind.UserDefined && pieceBytes.[k].Length > 0 then yield k |]
        |> Array.sortWith (fun a b -> match compare pieceBytes.[b].Length pieceBytes.[a].Length with 0 -> compare a b | c -> c)
    /// The lowest normal score minus 10, in single precision as llama.cpp computes it.
    let unknownScore =
        let mutable lowest = Single.MaxValue
        for k in 0 .. kinds.Length - 1 do
            if kinds.[k] = TokenKind.Normal then lowest <- min lowest scores.[k]
        float (lowest - 10.0f)
    let escapedSpace = [| 0xE2uy; 0x96uy; 0x81uy |]
    let replacementCharacter = [| 0xEFuy; 0xBFuy; 0xBDuy |]
    let specials =
        let d = Dictionary<string, int>(StringComparer.Ordinal)
        for k in 0 .. pieces.Length - 1 do
            // The last of two equal texts, as the tries keep it.
            if kinds.[k] = TokenKind.Control || kinds.[k] = TokenKind.UserDefined then d.[pieces.[k]] <- k
        d

    /// Bytes of the UTF-8 sequence a lead byte starts, by its high nibble (llama.cpp's table:
    /// 0-B one, C-D two, E three, F four), read from a packed nibble table.
    static let utf8Length (lead: byte) = int ((0x4322111111111111UL >>> (4 * (int lead >>> 4))) &&& 0xFUL)

    /// The longest prefix of <paramref name="input"/> at <paramref name="at"/> (before
    /// <paramref name="limit"/>) the character map replaces: (bytes consumed, replacement offset),
    /// or (0, 0).
    member private _.CharsmapPrefix(input: byte[], at: int, limit: int) =
        if charsmap.Length = 0 then struct (0, 0)
        else
            let packed (i: int) =
                if uint i >= uint charsmap.Length then raise (InvalidDataException "The precompiled character map is damaged")
                charsmap.[i]
            let baseOf (i: int) = let p = packed i in int ((p >>> 10) <<< int ((p &&& (1u <<< 9)) >>> 6))
            let mutable node = baseOf 0
            let mutable longest = 0
            let mutable offset = 0
            let mutable i = at
            let mutable going = true
            while going && i < limit do
                let c = input.[i]
                if c = 0uy then going <- false
                else
                    node <- node ^^^ int c
                    let p = packed node
                    if p &&& ((1u <<< 31) ||| 0xFFu) <> uint32 c then going <- false
                    else
                        let leaf = (p >>> 8) &&& 1u = 1u
                        node <- node ^^^ baseOf node
                        if leaf then
                            longest <- i - at + 1
                            offset <- int (packed node &&& ((1u <<< 31) - 1u))
                        i <- i + 1
            struct (longest, offset)

    /// The normalized bytes of input[start .. start + length - 1], one fragment.
    member private this.NormalizeFragment(input: byte[], start: int, length: int) : byte[] =
        let limit = start + length
        let output = List<byte>(length * 3)
        let mutable spacePrepended = false
        let mutable inWord = false
        let append (bytes: byte[]) (offset: int) (count: int) =
            for i in offset .. offset + count - 1 do
                let c = bytes.[i]
                if c <> 32uy then
                    if not inWord then
                        inWord <- true
                        if (addSpacePrefix && not spacePrepended) || mergeSpaces then
                            output.AddRange escapedSpace
                            spacePrepended <- true
                    output.Add c
                else
                    inWord <- false
                    if not mergeSpaces then output.AddRange escapedSpace
        let mutable at = start
        while at < limit do
            // A prefix of a user-defined piece (as far as its trie goes, a whole piece or not) is
            // kept as it is, as llama.cpp's normalizer keeps it.
            let mutable userLength = 0
            let mutable node = 0
            let mutable i = at
            while node >= 0 && i < limit do
                node <- userDefined.Child(node, input.[i])
                i <- i + 1
                if node >= 0 then userLength <- i - at
            if userLength > 0 then
                append input at userLength
                at <- at + userLength
            else
                let struct (matched, offset) = this.CharsmapPrefix(input, at, limit)
                if matched > 0 then
                    if offset >= replacements.Length then raise (InvalidDataException "The precompiled character map is damaged")
                    // A replacement ends at its NUL or at the end of the strings.
                    let mutable stop = offset
                    while stop < replacements.Length && replacements.[stop] <> 0uy do stop <- stop + 1
                    append replacements offset (stop - offset)
                    at <- at + matched
                else
                    // A whole UTF-8 sequence as it is; a byte that starts none becomes U+FFFD.
                    let n = utf8Length input.[at]
                    let valid = at + n <= limit && Text.Unicode.Utf8.IsValid(ReadOnlySpan(input, at, n))
                    if valid then
                        append input at n
                        at <- at + n
                    else
                        append replacementCharacter 0 3
                        at <- at + 1
        output.ToArray()

    /// The best segmentation of normalized bytes, appended to <paramref name="ids"/>.
    member private _.Segment(normalized: byte[], ids: List<int>) =
        let n = normalized.Length
        if n > 0 then
            let best = Array.create (n + 1) Double.NegativeInfinity
            let token = Array.create (n + 1) unknown
            let from = Array.zeroCreate<int> (n + 1)
            best.[0] <- 0.0
            let mutable at = 0
            while at < n do
                let width = min (utf8Length normalized.[at]) (n - at)
                let current = best.[at]
                let mutable whole = false
                let mutable node = 0
                let mutable i = at
                while node >= 0 && i < n do
                    node <- matcher.Child(node, normalized.[i])
                    i <- i + 1
                    if node >= 0 then
                        let id = matcher.Value node
                        if id >= 0 then
                            if i - at = width then whole <- true
                            let score = current + (if kinds.[id] = TokenKind.UserDefined then 0.0 else float scores.[id])
                            if score > best.[i] then
                                best.[i] <- score
                                token.[i] <- id
                                from.[i] <- at
                if not whole then
                    let score = current + unknownScore
                    if score > best.[at + width] then
                        best.[at + width] <- score
                        token.[at + width] <- unknown
                        from.[at + width] <- at
                at <- at + width
            // Back from the end; unknown tokens in a row become one.
            let first = ids.Count
            let mutable e = n
            let mutable previousUnknown = false
            while e > 0 do
                let t = token.[e]
                let isUnknown = t = unknown
                if not (previousUnknown && isUnknown) then ids.Add t
                previousUnknown <- isUnknown
                e <- from.[e]
            ids.Reverse(first, ids.Count - first)

    /// The fragments of <paramref name="input"/>: (start, length, -1) for text and (start, length,
    /// id) for a user-defined piece found in it, in order.
    member private _.Split(input: byte[]) =
        let mutable fragments = List<struct (int * int * int)>([ struct (0, input.Length, -1) ])
        let mutable next = List<struct (int * int * int)>()
        for id in splitters do
            let piece = pieceBytes.[id]
            next.Clear()
            for struct (start, length, token) in fragments do
                if token >= 0 then next.Add(struct (start, length, token))
                else
                    let mutable from = start
                    let limit = start + length
                    let mutable searching = true
                    while searching do
                        let found = ReadOnlySpan(input, from, limit - from).IndexOf(ReadOnlySpan piece)
                        if found < 0 then
                            if limit > from then next.Add(struct (from, limit - from, -1))
                            searching <- false
                        else
                            if found > 0 then next.Add(struct (from, found, -1))
                            next.Add(struct (from + found, piece.Length, id))
                            from <- from + found + piece.Length
            let swap = fragments
            fragments <- next
            next <- swap
        fragments

    /// The normalized bytes of <paramref name="text"/> taken as one fragment (no splitting at
    /// user-defined pieces).
    member this.Normalize(text: string) : byte[] =
        let input = Encoding.UTF8.GetBytes text
        this.NormalizeFragment(input, 0, input.Length)

    /// The token ids of <paramref name="text"/> (no BOS or EOS).
    member this.EncodeIds(text: string) : int[] =
        let input = Encoding.UTF8.GetBytes text
        let ids = List<int>()
        for struct (start, length, token) in this.Split input do
            if token >= 0 then ids.Add token
            else this.Segment(this.NormalizeFragment(input, start, length), ids)
        ids.ToArray()

    /// Creates the tokenizer from the <c>tokenizer.ggml.*</c> keys of a GGUF file whose model is
    /// "t5", with llama.cpp's defaults for missing flags (no space prefix, no merging).
    static member FromGguf(gguf: GgufFile) =
        let model = gguf.TryGetString "tokenizer.ggml.model" |> Option.defaultValue ""
        if model <> "t5" then raise (NotSupportedException $"GGUF tokenizer model '%s{model}' is not a unigram (t5) vocabulary")
        let pieces =
            match gguf.TryGet "tokenizer.ggml.tokens" with
            | Some(GStringArray t) -> t
            | _ -> raise (InvalidDataException "tokenizer.ggml.tokens missing")
        let scores =
            match gguf.TryGet "tokenizer.ggml.scores" with
            | Some(GFloatArray s) when s.Length = pieces.Length -> s |> Array.map float32
            | _ -> raise (InvalidDataException "tokenizer.ggml.scores missing or of another length")
        let kinds =
            match gguf.TryGet "tokenizer.ggml.token_type" with
            | Some(GIntArray k) when k.Length = pieces.Length -> k |> Array.map (fun v -> enum<TokenKind> (int v))
            | _ -> Array.create pieces.Length TokenKind.Normal
        let charsmap, replacements =
            match gguf.TryGet "tokenizer.ggml.precompiled_charsmap" with
            | Some(GIntArray bytes) when bytes.Length >= 4 ->
                let b = bytes |> Array.map byte
                let blob = BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan b)
                // The units, then at least one byte of replacement strings (llama.cpp's check).
                if blob % 4u <> 0u || int64 blob + 4L >= int64 b.Length then raise (InvalidDataException "The precompiled character map is damaged")
                let blob = int blob
                Array.init (blob / 4) (fun i -> BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(b, 4 + 4 * i, 4))), b.[4 + blob ..]
            | _ -> Array.empty, Array.empty
        let flag key fallback = gguf.TryGetBool key |> Option.defaultValue fallback
        let id key = gguf.TryGetInt key |> Option.map int
        let unknown =
            match id "tokenizer.ggml.unknown_token_id" with
            | Some u when u >= 0 && u < pieces.Length -> u
            | Some u -> raise (InvalidDataException $"The unknown token %d{u} is outside the vocabulary")
            | None -> raise (InvalidDataException "A unigram vocabulary needs tokenizer.ggml.unknown_token_id")
        if not (kinds |> Array.exists ((=) TokenKind.Normal)) then raise (InvalidDataException "A unigram vocabulary without normal pieces")
        let special key =
            match id key with
            | Some t when t < 0 || t >= pieces.Length -> raise (InvalidDataException $"%s{key} %d{t} is outside the vocabulary")
            | t -> t
        UnigramTokenizer(
            pieces, scores, kinds, charsmap, replacements,
            flag "tokenizer.ggml.add_space_prefix" false,
            flag "tokenizer.ggml.remove_extra_whitespaces" false,
            special "tokenizer.ggml.bos_token_id",
            special "tokenizer.ggml.eos_token_id",
            unknown)

    interface ITokenizer with
        member _.VocabSize = pieces.Length
        member _.BosId = bos
        member _.EosId = eos
        member this.Encode(text: string) = this.EncodeIds text
        member _.Decode(_previous: int, token: int) =
            // A normal piece with U+2581 as a space; a user-defined piece as it is (llama.cpp's
            // token_to_piece); nothing for other kinds.
            match kinds.[token] with
            | TokenKind.Normal -> Encoding.UTF8.GetBytes(pieces.[token].Replace('\u2581', ' '))
            | TokenKind.UserDefined -> Array.copy pieceBytes.[token]
            | _ -> Array.empty
        member _.TryGetSpecial(text: string) =
            match specials.TryGetValue text with
            | true, id -> Some id
            | _ -> None
        member _.Kind(token: int) = kinds.[token]
        member _.TokenText(token: int) = pieces.[token]
