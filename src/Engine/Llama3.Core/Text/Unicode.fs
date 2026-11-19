namespace Llama3.Core.Text

open System
open System.Buffers
open System.Buffers.Binary
open System.Text

/// A script, by its index in the Script property's values of this build's Unicode data.
[<Struct>]
type ScriptId =
    | ScriptId of int

    member s.Name = let (ScriptId i) = s in UnicodeData.ScriptNames.[i]

/// Unicode properties and folding from this build's Unicode data (UnicodeData, generated from the
/// Unicode Character Database by tools/unicode/generate.fsx), the same on every machine and runtime:
/// the runtime's own tables are of another version, and in invariant globalization mode it does
/// not normalize. A lookup is two array reads (blocks of 256 code points) and a shift.
[<RequireQualifiedAccess>]
module Unicode =

    /// The Unicode version of the data.
    let Version = UnicodeData.Version

    let private u16 (b64: string) =
        let bytes = Convert.FromBase64String b64
        Array.init (bytes.Length / 2) (fun i -> BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan(bytes, 2 * i, 2)))

    let private u32 (b64: string) =
        let bytes = Convert.FromBase64String b64
        Array.init (bytes.Length / 4) (fun i -> BinaryPrimitives.ReadUInt32LittleEndian(ReadOnlySpan(bytes, 4 * i, 4)))

    let private i32 (b64: string) =
        let bytes = Convert.FromBase64String b64
        Array.init (bytes.Length / 4) (fun i -> BinaryPrimitives.ReadInt32LittleEndian(ReadOnlySpan(bytes, 4 * i, 4)))

    let private stage1 = u16 UnicodeData.Stage1
    let private stage2 = u16 UnicodeData.Stage2
    let private values = u32 UnicodeData.Values
    let private foldKeys = i32 UnicodeData.FoldKeys
    let private foldOffsets = i32 UnicodeData.FoldOffsets
    let private foldPool = i32 UnicodeData.FoldPool
    let private reorderKeys = i32 UnicodeData.ReorderKeys
    let private reorderClasses = i32 UnicodeData.ReorderClasses

    /// The packed record of code point <paramref name="cp"/> (0 to 0x10FFFF; surrogates included).
    let inline private record (cp: int) =
        if uint cp > 0x10FFFFu then raise (ArgumentOutOfRangeException(nameof cp, cp, "Not a code point"))
        values.[int stage2.[(int stage1.[cp >>> 8] <<< 8) ||| (cp &&& 0xFF)]]

    let wordBreak (cp: int) : WordBreak = LanguagePrimitives.EnumOfValue(byte (record cp &&& 0x1Fu))
    let sentenceBreak (cp: int) : SentenceBreak = LanguagePrimitives.EnumOfValue(byte ((record cp >>> 5) &&& 0xFu))
    let generalCategory (cp: int) : GeneralCategory = LanguagePrimitives.EnumOfValue(byte ((record cp >>> 9) &&& 0x1Fu))
    let script (cp: int) = ScriptId(int ((record cp >>> 14) &&& 0xFFu))
    let isSentenceTerminal (cp: int) = record cp &&& (1u <<< 22) <> 0u
    let isExtendedPictographic (cp: int) = record cp &&& (1u <<< 23) <> 0u
    let isWhiteSpace (cp: int) = record cp &&& (1u <<< 24) <> 0u
    let isQuotationMark (cp: int) = record cp &&& (1u <<< 25) <> 0u
    let isDefaultIgnorable (cp: int) = record cp &&& (1u <<< 26) <> 0u

    /// Whether the general category is a letter (L*) or a number (N*).
    let isLetterOrNumber (cp: int) =
        let g = generalCategory cp
        g >= GeneralCategory.Lu && g <= GeneralCategory.Lo || g >= GeneralCategory.Nd && g <= GeneralCategory.No

    /// Every script of the data, by index.
    let Scripts = UnicodeData.ScriptNames |> Array.mapi (fun i _ -> ScriptId i)

    /// Whether a code point's folded form differs from it.
    let inline private changesUnderFold (cp: int) = record cp &&& (1u <<< 27) <> 0u

    /// The combining class of a code point when it is a kept mark of nonzero class (folding keeps it
    /// and canonical ordering applies), else 0.
    let private keptClass (cp: int) =
        if record cp &&& (1u <<< 28) = 0u then 0
        else reorderClasses.[Array.BinarySearch(reorderKeys, cp)]

    /// A growable buffer of code points from the shared pool.
    [<Struct>]
    type private Buffer =
        val mutable Items: int[]
        val mutable Count: int
        new(capacity: int) = { Items = ArrayPool<int>.Shared.Rent(max 16 capacity); Count = 0 }

        member b.Add(cp: int) =
            if b.Count = b.Items.Length then
                let bigger = ArrayPool<int>.Shared.Rent(b.Items.Length * 2)
                Array.Copy(b.Items, bigger, b.Count)
                ArrayPool<int>.Shared.Return b.Items
                b.Items <- bigger
            b.Items.[b.Count] <- cp
            b.Count <- b.Count + 1

    let private appendFold (cp: int) (into: byref<Buffer>) =
        if not (changesUnderFold cp) then into.Add cp
        else
            let s = cp - 0xAC00
            if s >= 0 && s < 11172 then
                // Hangul syllable: its jamo (NFKD), which fold to themselves.
                into.Add(0x1100 + s / 588)
                into.Add(0x1161 + (s % 588) / 28)
                if s % 28 <> 0 then into.Add(0x11A7 + s % 28)
            else
                let at = Array.BinarySearch(foldKeys, cp)
                for i in foldOffsets.[at] .. foldOffsets.[at + 1] - 1 do into.Add foldPool.[i]

    /// The folded form of a text, for comparing texts without regard to case, accents or
    /// compatibility forms: each code point's compatibility decomposition, full case folding and
    /// decomposition again, nonspacing marks dropped, then canonical ordering of the marks of
    /// nonzero combining class that are kept (a stable sort of each run by class). A lone
    /// surrogate becomes U+FFFD. Folding is idempotent on any string.
    let fold (text: string) =
        let mutable buffer = Buffer(text.Length + 16)
        try
            let mutable i = 0
            while i < text.Length do
                let c = text.[i]
                if Char.IsHighSurrogate c && i + 1 < text.Length && Char.IsLowSurrogate text.[i + 1] then
                    appendFold (Char.ConvertToUtf32(c, text.[i + 1])) &buffer
                    i <- i + 2
                elif Char.IsSurrogate c then
                    buffer.Add 0xFFFD
                    i <- i + 1
                else
                    appendFold (int c) &buffer
                    i <- i + 1
            let cps = buffer.Items
            let n = buffer.Count
            // Canonical ordering: an insertion sort of each run of kept marks by class (stable).
            let mutable j = 1
            while j < n do
                let k = keptClass cps.[j]
                if k > 0 then
                    let cp = cps.[j]
                    let mutable m = j
                    while m > 0 && keptClass cps.[m - 1] > k do
                        cps.[m] <- cps.[m - 1]
                        m <- m - 1
                    cps.[m] <- cp
                j <- j + 1
            let mutable chars = 0
            for x in 0 .. n - 1 do chars <- chars + (if cps.[x] > 0xFFFF then 2 else 1)
            String.Create(chars, struct (cps, n), fun span (struct (items, count)) ->
                let mutable at = 0
                for x in 0 .. count - 1 do
                    let cp = items.[x]
                    if cp > 0xFFFF then
                        span.[at] <- char (0xD800 + ((cp - 0x10000) >>> 10))
                        span.[at + 1] <- char (0xDC00 + ((cp - 0x10000) &&& 0x3FF))
                        at <- at + 2
                    else
                        span.[at] <- char cp
                        at <- at + 1)
        finally
            ArrayPool<int>.Shared.Return buffer.Items

/// The code points of a text with the UTF-16 offset each starts at (lone surrogates are code points
/// of their own), in arrays from the shared pool that the caller returns.
module internal CodePoints =

    let rent<'T> (n: int) = Buffers.ArrayPool<'T>.Shared.Rent(max 1 n)
    let giveBack<'T> (a: 'T[]) = Buffers.ArrayPool<'T>.Shared.Return a

    /// Code points, their starts (one more: the text's length) and their count.
    let decode (text: ReadOnlySpan<char>) =
        let cps = rent<int> text.Length
        let starts = rent<int> (text.Length + 1)
        let mutable n = 0
        let mutable i = 0
        while i < text.Length do
            let c = text.[i]
            starts.[n] <- i
            if Char.IsHighSurrogate c && i + 1 < text.Length && Char.IsLowSurrogate text.[i + 1] then
                cps.[n] <- Char.ConvertToUtf32(c, text.[i + 1])
                i <- i + 2
            else
                cps.[n] <- int c
                i <- i + 1
            n <- n + 1
        starts.[n] <- text.Length
        struct (cps, starts, n)
