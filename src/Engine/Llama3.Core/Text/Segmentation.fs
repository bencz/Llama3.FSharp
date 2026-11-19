namespace Llama3.Core.Text

open System
open Llama3.Core

/// Word and sentence boundaries by the rules of UAX #29 (Unicode Text Segmentation) of this build's
/// Unicode version, over this build's Unicode data: no word list, no language. Each pass is O(n):
/// the absorbed characters of rule WB4/SB5 are resolved by one forward pass, the next unabsorbed
/// character by one backward pass, the regional-indicator parity and the "SATerm Close* Sp*" context
/// by forward state, and the lookahead of rule SB8 by one backward pass.
[<RequireQualifiedAccess>]
module Segmentation =

    let inline private isAH (c: WordBreak) = c = WordBreak.ALetter || c = WordBreak.HebrewLetter
    let inline private isMidLetterQ (c: WordBreak) = c = WordBreak.MidLetter || c = WordBreak.MidNumLet || c = WordBreak.SingleQuote
    let inline private isMidNumQ (c: WordBreak) = c = WordBreak.MidNum || c = WordBreak.MidNumLet || c = WordBreak.SingleQuote
    let inline private isNewline (c: WordBreak) = c = WordBreak.Newline || c = WordBreak.CR || c = WordBreak.LF
    let inline private isWordIgnorable (c: WordBreak) = c = WordBreak.Extend || c = WordBreak.Format || c = WordBreak.ZWJ

    /// The offsets (UTF-16) of the word boundaries of <paramref name="text"/>, increasing, from 0 to
    /// its length; none for an empty text.
    let wordBoundaries (text: ReadOnlySpan<char>) : int[] =
        let struct (cps, starts, n) = CodePoints.decode text
        let c = CodePoints.rent<WordBreak> n
        let baseOf = CodePoints.rent<int> n
        let nextBase = CodePoints.rent<int> (n + 1)
        let riRun = CodePoints.rent<int> n
        try
          if n = 0 then Array.empty
          else
            for i in 0 .. n - 1 do c.[i] <- Unicode.wordBreak cps.[i]
            // WB4: a character absorbs the Extend, Format and ZWJ after it (not after a newline).
            for j in 0 .. n - 1 do
                baseOf.[j] <- if j > 0 && isWordIgnorable c.[j] && not (isNewline c.[j - 1]) then baseOf.[j - 1] else j
            // The next unabsorbed character after each index (n: none).
            nextBase.[n] <- n
            for j in n - 1 .. -1 .. 0 do
                nextBase.[j] <- if j + 1 < n && baseOf.[j + 1] = j + 1 then j + 1 else nextBase.[j + 1]
            // Regional indicators in a row (over unabsorbed characters) ending at each one.
            for j in 0 .. n - 1 do
                riRun.[j] <-
                    if baseOf.[j] = j && c.[j] = WordBreak.RegionalIndicator then
                        if j > 0 && c.[baseOf.[j - 1]] = WordBreak.RegionalIndicator then riRun.[baseOf.[j - 1]] + 1 else 1
                    else 0
            let boundaries = Collections.Generic.List<int>(n / 4 + 2)
            boundaries.Add 0
            for i in 1 .. n - 1 do
                let prevRaw = c.[i - 1]
                let next = c.[i]
                let joined =
                    if prevRaw = WordBreak.CR && next = WordBreak.LF then true // WB3
                    elif isNewline prevRaw || isNewline next then false // WB3a, WB3b
                    elif prevRaw = WordBreak.ZWJ && Unicode.isExtendedPictographic cps.[i] then true // WB3c
                    elif prevRaw = WordBreak.WSegSpace && next = WordBreak.WSegSpace then true // WB3d
                    elif isWordIgnorable next then true // WB4
                    else
                        let pb = baseOf.[i - 1]
                        let p = c.[pb]
                        let pp = if pb > 0 then ValueSome c.[baseOf.[pb - 1]] else ValueNone
                        let nn = if nextBase.[i] < n then ValueSome c.[nextBase.[i]] else ValueNone
                        let ppIs f = match pp with ValueSome x -> f x | ValueNone -> false
                        let nnIs f = match nn with ValueSome x -> f x | ValueNone -> false
                        if isAH p && isAH next then true // WB5
                        elif isAH p && isMidLetterQ next && nnIs isAH then true // WB6
                        elif ppIs isAH && isMidLetterQ p && isAH next then true // WB7
                        elif p = WordBreak.HebrewLetter && next = WordBreak.SingleQuote then true // WB7a
                        elif p = WordBreak.HebrewLetter && next = WordBreak.DoubleQuote && nnIs ((=) WordBreak.HebrewLetter) then true // WB7b
                        elif ppIs ((=) WordBreak.HebrewLetter) && p = WordBreak.DoubleQuote && next = WordBreak.HebrewLetter then true // WB7c
                        elif p = WordBreak.Numeric && next = WordBreak.Numeric then true // WB8
                        elif isAH p && next = WordBreak.Numeric then true // WB9
                        elif p = WordBreak.Numeric && isAH next then true // WB10
                        elif ppIs ((=) WordBreak.Numeric) && isMidNumQ p && next = WordBreak.Numeric then true // WB11
                        elif p = WordBreak.Numeric && isMidNumQ next && nnIs ((=) WordBreak.Numeric) then true // WB12
                        elif p = WordBreak.Katakana && next = WordBreak.Katakana then true // WB13
                        elif (isAH p || p = WordBreak.Numeric || p = WordBreak.Katakana || p = WordBreak.ExtendNumLet) && next = WordBreak.ExtendNumLet then true // WB13a
                        elif p = WordBreak.ExtendNumLet && (isAH next || next = WordBreak.Numeric || next = WordBreak.Katakana) then true // WB13b
                        elif p = WordBreak.RegionalIndicator && next = WordBreak.RegionalIndicator then riRun.[pb] % 2 = 1 // WB15, WB16
                        else false // WB999
                if not joined then boundaries.Add starts.[i]
            boundaries.Add text.Length
            boundaries.ToArray()
        finally
            CodePoints.giveBack cps
            CodePoints.giveBack starts
            CodePoints.giveBack c
            CodePoints.giveBack baseOf
            CodePoints.giveBack nextBase
            CodePoints.giveBack riRun

    let inline private isParaSep (c: SentenceBreak) = c = SentenceBreak.Sep || c = SentenceBreak.CR || c = SentenceBreak.LF
    let inline private isSATerm (c: SentenceBreak) = c = SentenceBreak.STerm || c = SentenceBreak.ATerm
    let inline private isSentenceIgnorable (c: SentenceBreak) = c = SentenceBreak.Extend || c = SentenceBreak.Format

    /// The offsets (UTF-16) of the sentence boundaries of <paramref name="text"/>, increasing, from 0
    /// to its length; none for an empty text.
    let sentenceBoundaries (text: ReadOnlySpan<char>) : int[] =
        let struct (cps, starts, n) = CodePoints.decode text
        let c = CodePoints.rent<SentenceBreak> n
        let baseOf = CodePoints.rent<int> n
        let term = CodePoints.rent<SentenceBreak> n
        let closing = CodePoints.rent<bool> n
        let blocker = CodePoints.rent<int> (n + 1)
        try
          if n = 0 then Array.empty
          else
            for i in 0 .. n - 1 do c.[i] <- Unicode.sentenceBreak cps.[i]
            // SB5: a character other than a paragraph separator absorbs the Extend and Format after it.
            for j in 0 .. n - 1 do
                baseOf.[j] <- if j > 0 && isSentenceIgnorable c.[j] && not (isParaSep c.[j - 1]) then baseOf.[j - 1] else j
            // After each unabsorbed character: the terminator of a "SATerm Close* Sp*" ending there
            // (Other when none) and whether only Close followed it.
            for j in 0 .. n - 1 do
                term.[j] <- SentenceBreak.Other
                closing.[j] <- false
                if baseOf.[j] = j then
                    let before = if j > 0 then baseOf.[j - 1] else -1
                    if isSATerm c.[j] then
                        term.[j] <- c.[j]
                        closing.[j] <- true
                    elif before >= 0 && term.[before] <> SentenceBreak.Other then
                        if c.[j] = SentenceBreak.Close && closing.[before] then
                            term.[j] <- term.[before]
                            closing.[j] <- true
                        elif c.[j] = SentenceBreak.Sp then
                            term.[j] <- term.[before]
                            closing.[j] <- false
            // SB8's lookahead: from each index, the first unabsorbed character that is OLetter,
            // Upper, Lower, a paragraph separator or a terminator (n: none).
            blocker.[n] <- n
            for j in n - 1 .. -1 .. 0 do
                let x = c.[j]
                blocker.[j] <-
                    if baseOf.[j] = j && (x = SentenceBreak.OLetter || x = SentenceBreak.Upper || x = SentenceBreak.Lower || isParaSep x || isSATerm x) then j
                    else blocker.[j + 1]
            let boundaries = Collections.Generic.List<int>(n / 16 + 2)
            boundaries.Add 0
            for i in 1 .. n - 1 do
                let prevRaw = c.[i - 1]
                let next = c.[i]
                let joined =
                    if prevRaw = SentenceBreak.CR && next = SentenceBreak.LF then true // SB3
                    elif isParaSep prevRaw then false // SB4
                    elif isSentenceIgnorable next then true // SB5
                    else
                        let pb = baseOf.[i - 1]
                        let p = c.[pb]
                        let pp = if pb > 0 then c.[baseOf.[pb - 1]] else SentenceBreak.Other
                        let t = term.[pb]
                        if p = SentenceBreak.ATerm && next = SentenceBreak.Numeric then true // SB6
                        elif pb > 0 && (pp = SentenceBreak.Upper || pp = SentenceBreak.Lower) && p = SentenceBreak.ATerm && next = SentenceBreak.Upper then true // SB7
                        elif t = SentenceBreak.ATerm && blocker.[i] < n && c.[blocker.[i]] = SentenceBreak.Lower then true // SB8
                        elif t <> SentenceBreak.Other && (next = SentenceBreak.SContinue || isSATerm next) then true // SB8a
                        elif t <> SentenceBreak.Other && closing.[pb] && (next = SentenceBreak.Close || next = SentenceBreak.Sp || isParaSep next) then true // SB9
                        elif t <> SentenceBreak.Other && (next = SentenceBreak.Sp || isParaSep next) then true // SB10
                        elif t <> SentenceBreak.Other then false // SB11
                        else true // SB998
                if not joined then boundaries.Add starts.[i]
            boundaries.Add text.Length
            boundaries.ToArray()
        finally
            CodePoints.giveBack cps
            CodePoints.giveBack starts
            CodePoints.giveBack c
            CodePoints.giveBack baseOf
            CodePoints.giveBack term
            CodePoints.giveBack closing
            CodePoints.giveBack blocker

    /// The words of <paramref name="text"/>: the segments between word boundaries that hold a
    /// letter or a number, as (start, length) in UTF-16 units.
    let words (text: string) : struct (int * int)[] =
        let b = wordBoundaries (text.AsSpan())
        [| for k in 0 .. b.Length - 2 do
               let start, finish = b.[k], b.[k + 1]
               let mutable i = start
               let mutable wordLike = false
               while not wordLike && i < finish do
                   let cp =
                       if Char.IsHighSurrogate text.[i] && i + 1 < finish && Char.IsLowSurrogate text.[i + 1] then Char.ConvertToUtf32(text.[i], text.[i + 1])
                       else int text.[i]
                   wordLike <- Unicode.isLetterOrNumber cp
                   i <- i + (if cp > 0xFFFF then 2 else 1)
               if wordLike then yield struct (start, finish - start) |]

    /// The sentences of <paramref name="text"/>, as (start, length) in UTF-16 units.
    let sentences (text: string) : struct (int * int)[] =
        let b = sentenceBoundaries (text.AsSpan())
        Array.init (max 0 (b.Length - 1)) (fun k -> struct (b.[k], b.[k + 1] - b.[k]))

/// Which tokens of a vocabulary end a sentence, from Unicode data.
[<RequireQualifiedAccess>]
module SentenceEnds =

    /// Whether a token's text ends a sentence: it holds a line or paragraph break, or its last
    /// character other than closing punctuation (Close), quotation marks, final punctuation and
    /// white space is a Sentence_Terminal.
    let endsSentence (tokenText: string) =
        let struct (cps, starts, n) = CodePoints.decode (tokenText.AsSpan())
        try
            let mutable breaks = false
            for i in 0 .. n - 1 do
                let sb = Unicode.sentenceBreak cps.[i]
                if sb = SentenceBreak.CR || sb = SentenceBreak.LF || sb = SentenceBreak.Sep then breaks <- true
            if breaks then true
            else
                let mutable i = n - 1
                let skippable (cp: int) =
                    Unicode.sentenceBreak cp = SentenceBreak.Close
                    || Unicode.isQuotationMark cp
                    || Unicode.isWhiteSpace cp
                    || Unicode.generalCategory cp = GeneralCategory.Pe
                    || Unicode.generalCategory cp = GeneralCategory.Pf
                while i >= 0 && skippable cps.[i] do i <- i - 1
                i >= 0 && Unicode.isSentenceTerminal cps.[i]
        finally
            CodePoints.giveBack cps
            CodePoints.giveBack starts

    /// One bit per token of <paramref name="tokenizer"/>: set for the normal and byte tokens whose
    /// bytes are whole UTF-8 text that ends a sentence (a byte token stands for its byte, as the
    /// newline of a SentencePiece vocabulary does).
    let ofVocabulary (tokenizer: ITokenizer) : uint64[] =
        let bits = Array.zeroCreate<uint64> ((tokenizer.VocabSize + 63) / 64)
        for id in 0 .. tokenizer.VocabSize - 1 do
            let kind = tokenizer.Kind id
            if kind = TokenKind.Normal || kind = TokenKind.Byte then
                let bytes = tokenizer.Decode(id, id)
                if Text.Unicode.Utf8.IsValid(ReadOnlySpan bytes) && endsSentence (Text.Encoding.UTF8.GetString bytes) then
                    bits.[id >>> 6] <- bits.[id >>> 6] ||| (1UL <<< (id &&& 63))
        bits

    /// Whether token <paramref name="id"/> is set in <paramref name="bits"/>.
    let inline isEnd (bits: uint64[]) (id: int) = (bits.[id >>> 6] >>> (id &&& 63)) &&& 1UL = 1UL
