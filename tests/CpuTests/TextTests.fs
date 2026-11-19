/// Text by Unicode data: word and sentence boundaries pass every case of the UAX #29 conformance
/// tests of the data's version; properties decode as the Unicode Character Database gives them;
/// folding is idempotent, drops every nonspacing mark and joins case, accents and compatibility
/// forms in every script; sentence ends are found in token texts and vocabularies; adversarial
/// inputs (long runs of regional indicators, marks, spaces after a period) stay linear.
module Llama3.Tests.TextTests

open System
open System.Diagnostics
open System.IO
open System.Text
open Xunit
open Llama3.Core
open Llama3.Core.Text

let private dataPath (name: string) = Path.Combine(AppContext.BaseDirectory, "data", "ucd", name)

/// A conformance line ("/ 0041 x 0308 / 0020 /") as its text and the expected boundaries.
let private parseCase (line: string) =
    let sb = StringBuilder()
    let boundaries = Collections.Generic.List<int>()
    for part in line.Split(' ', StringSplitOptions.RemoveEmptyEntries) do
        match part with
        | "/" -> boundaries.Add sb.Length
        | "x" -> ()
        | hex ->
            let cp = Convert.ToInt32(hex, 16)
            // Surrogate code points stand for themselves (a lone surrogate).
            if cp >= 0xD800 && cp <= 0xDFFF then sb.Append(char cp) |> ignore
            else sb.Append(Char.ConvertFromUtf32 cp) |> ignore
    sb.ToString(), boundaries.ToArray()

let private conformance (file: string) (boundaries: string -> int[]) =
    let lines = File.ReadAllLines(dataPath file)
    Assert.StartsWith($"# %s{file} of Unicode %s{Unicode.Version}", lines.[0])
    let cases = lines |> Array.filter (fun l -> not (l.StartsWith "#"))
    Assert.True(cases.Length > 400)
    let failures =
        [ for line in cases do
              let text, expected = parseCase line
              let actual = boundaries text
              if actual <> expected then yield $"%s{line}: %A{actual}" ]
    Assert.True(failures.IsEmpty, String.Join("\n", failures |> List.truncate 10))

[<Fact>]
let ``word boundaries pass every UAX 29 conformance case`` () =
    conformance "WordBreakTest.txt" (fun t -> Segmentation.wordBoundaries (t.AsSpan()))

[<Fact>]
let ``sentence boundaries pass every UAX 29 conformance case`` () =
    conformance "SentenceBreakTest.txt" (fun t -> Segmentation.sentenceBoundaries (t.AsSpan()))

[<Fact>]
let ``properties decode as the Unicode Character Database gives them`` () =
    Assert.Equal("18.0.0", Unicode.Version)
    Assert.Equal(WordBreak.ALetter, Unicode.wordBreak (int 'A'))
    Assert.Equal(WordBreak.Numeric, Unicode.wordBreak (int '7'))
    Assert.Equal(WordBreak.MidNumLet, Unicode.wordBreak (int '.'))
    Assert.Equal(WordBreak.Katakana, Unicode.wordBreak 0x30A2)
    Assert.Equal(WordBreak.RegionalIndicator, Unicode.wordBreak 0x1F1E7)
    Assert.Equal(SentenceBreak.ATerm, Unicode.sentenceBreak (int '.'))
    Assert.Equal(SentenceBreak.STerm, Unicode.sentenceBreak 0x3002)
    Assert.Equal(SentenceBreak.Lower, Unicode.sentenceBreak (int 'a'))
    Assert.Equal(GeneralCategory.Mn, Unicode.generalCategory 0x0301)
    Assert.Equal(GeneralCategory.Lo, Unicode.generalCategory 0x4E00)
    Assert.Equal(GeneralCategory.Cs, Unicode.generalCategory 0xD800)
    Assert.Equal(GeneralCategory.Cn, Unicode.generalCategory 0x10FFFF)
    Assert.Equal("Latin", (Unicode.script (int 'A')).Name)
    Assert.Equal("Arabic", (Unicode.script 0x0627).Name)
    Assert.Equal("Han", (Unicode.script 0x4E00).Name)
    Assert.Equal("Hangul", (Unicode.script 0xD55C).Name)
    Assert.Equal("Common", (Unicode.script (int ' ')).Name)
    Assert.Equal("Inherited", (Unicode.script 0x0301).Name)
    Assert.Equal("Unknown", (Unicode.script 0x10FFFF).Name)
    Assert.True(Unicode.isSentenceTerminal (int '!') && Unicode.isSentenceTerminal 0x3002 && Unicode.isSentenceTerminal 0x0964)
    Assert.False(Unicode.isSentenceTerminal (int ','))
    Assert.True(Unicode.isExtendedPictographic 0x1F600 && not (Unicode.isExtendedPictographic (int 'a')))
    Assert.True(Unicode.isWhiteSpace 0x3000 && Unicode.isQuotationMark 0x201C && Unicode.isDefaultIgnorable 0x200B)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> Unicode.wordBreak 0x110000 |> ignore) |> ignore
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> Unicode.wordBreak -1 |> ignore) |> ignore
    // The runtime's categories (another Unicode version) agree wherever both assign a character,
    // but for characters whose category Unicode changed between versions.
    let differ =
        [ for cp in 0 .. 0x10FFFF do
              if cp < 0xD800 || cp > 0xDFFF then
                  let ours = Unicode.generalCategory cp
                  let runtime = Globalization.CharUnicodeInfo.GetUnicodeCategory cp
                  if ours <> GeneralCategory.Cn && runtime <> Globalization.UnicodeCategory.OtherNotAssigned then
                      let name = (string ours)
                      let expected =
                          match runtime with
                          | Globalization.UnicodeCategory.UppercaseLetter -> "Lu"
                          | Globalization.UnicodeCategory.LowercaseLetter -> "Ll"
                          | Globalization.UnicodeCategory.TitlecaseLetter -> "Lt"
                          | Globalization.UnicodeCategory.ModifierLetter -> "Lm"
                          | Globalization.UnicodeCategory.OtherLetter -> "Lo"
                          | Globalization.UnicodeCategory.NonSpacingMark -> "Mn"
                          | Globalization.UnicodeCategory.SpacingCombiningMark -> "Mc"
                          | Globalization.UnicodeCategory.EnclosingMark -> "Me"
                          | Globalization.UnicodeCategory.DecimalDigitNumber -> "Nd"
                          | Globalization.UnicodeCategory.LetterNumber -> "Nl"
                          | Globalization.UnicodeCategory.OtherNumber -> "No"
                          | Globalization.UnicodeCategory.ConnectorPunctuation -> "Pc"
                          | Globalization.UnicodeCategory.DashPunctuation -> "Pd"
                          | Globalization.UnicodeCategory.OpenPunctuation -> "Ps"
                          | Globalization.UnicodeCategory.ClosePunctuation -> "Pe"
                          | Globalization.UnicodeCategory.InitialQuotePunctuation -> "Pi"
                          | Globalization.UnicodeCategory.FinalQuotePunctuation -> "Pf"
                          | Globalization.UnicodeCategory.OtherPunctuation -> "Po"
                          | Globalization.UnicodeCategory.MathSymbol -> "Sm"
                          | Globalization.UnicodeCategory.CurrencySymbol -> "Sc"
                          | Globalization.UnicodeCategory.ModifierSymbol -> "Sk"
                          | Globalization.UnicodeCategory.OtherSymbol -> "So"
                          | Globalization.UnicodeCategory.SpaceSeparator -> "Zs"
                          | Globalization.UnicodeCategory.LineSeparator -> "Zl"
                          | Globalization.UnicodeCategory.ParagraphSeparator -> "Zp"
                          | Globalization.UnicodeCategory.Control -> "Cc"
                          | Globalization.UnicodeCategory.Format -> "Cf"
                          | Globalization.UnicodeCategory.PrivateUse -> "Co"
                          | other -> string other
                      if name <> expected then yield cp ]
    // A handful at most: category changes between versions are rare and deliberate.
    Assert.True(differ.Length <= 16, $"%d{differ.Length} differences: %A{differ |> List.truncate 20}")

[<Fact>]
let ``folding is idempotent, drops nonspacing marks and joins case, accents and compatibility forms`` () =
    for cp in 0 .. 0x10FFFF do
        if cp < 0xD800 || cp > 0xDFFF then
            let once = Unicode.fold (Char.ConvertFromUtf32 cp)
            let twice = Unicode.fold once
            if once <> twice then failwith $"U+%04X{cp}: not idempotent"
            for r in once.EnumerateRunes() do
                if Unicode.generalCategory r.Value = GeneralCategory.Mn then failwith $"U+%04X{cp}: folds to a nonspacing mark"
    let same (a: string) (b: string) = Assert.Equal(Unicode.fold a, Unicode.fold b)
    same "Stra\u00dfe" "STRASSE"
    same "\ufb01ne" "FINE"
    same "S\u00e3o Paulo" "SAO PAULO"
    same "Sa\u0303o" "S\u00e3o"
    same "\u03c3\u03bf\u03c6\u03cc\u03c2" "\u03a3\u039f\u03a6\u039f\u03a3"
    same "\u01c4" "dz"
    same "\u0130stanbul" "istanbul"
    same "\uff21\uff42\uff43" "abc"
    same "\u2460" "1"
    // A Hangul syllable folds to its conjoining jamo (NFKD), as written jamo by jamo.
    same "\ud55c\uad6d" "\u1112\u1161\u11ab\u1100\u116e\u11a8"
    Assert.Equal("\u1112\u1161\u11ab", Unicode.fold "\ud55c")
    same "\u00c5ngstr\u00f6m" "\u212bngstrom"
    Assert.NotEqual<string>(Unicode.fold "Lisboa", Unicode.fold "Lisbon")
    // Lone surrogates become U+FFFD, so a mark dropped between two halves never joins them.
    let lone = string (char 0xD800)
    Assert.Equal("a\ufffdb", Unicode.fold ("A" + lone + "B"))
    let halves = string (char 0xD835) + "\u0301" + string (char 0xDC00)
    Assert.Equal("\ufffd\ufffd", Unicode.fold halves)
    // Kept marks of nonzero combining class (not Mn) are put in canonical order.
    same "x\U0001D16D\U0001D165" "x\U0001D165\U0001D16D"
    same "\u1B05\u1B44\u1B05" "\u1B05\u1B44\u1B05"
    // Idempotent on strings: random texts of letters, marks of every kind, surrogate halves,
    // ligatures and Hangul.
    let alphabet =
        [| 0x41; 0x61; 0xC5; 0x212B; 0x0301; 0x0308; 0x093E; 0x1B44; 0x1D165; 0x1D16D; 0x1D400; 0xFB01; 0xD55C; 0x3134
           0x03A3; 0x03C2; 0x0130; 0xD800; 0xDC00; 0xD835; 0x20; 0x2E; 0x4E00; 0x1F600; 0x200D |]
    let rng = Random 5
    for _ in 1 .. 20000 do
        let sb = StringBuilder()
        for _ in 1 .. rng.Next(1, 12) do
            let cp = alphabet.[rng.Next alphabet.Length]
            if cp >= 0xD800 && cp <= 0xDFFF then sb.Append(char cp) |> ignore else sb.Append(Char.ConvertFromUtf32 cp) |> ignore
        let text = sb.ToString()
        let once = Unicode.fold text
        Assert.Equal(once, Unicode.fold once)
    Assert.Equal("a", Unicode.fold "\U0001D400")

[<Fact>]
let ``words are the segments that hold a letter or a number`` () =
    let words (text: string) = Segmentation.words text |> Array.map (fun (struct (s, l)) -> text.Substring(s, l))
    Assert.Equal<string[]>([| "Hello"; "world"; "It's"; "3.14"; "o'clock" |], words "Hello, world! It's 3.14 o'clock.")
    Assert.Equal<string[]>([| "\u4f60"; "\u597d"; "\u4e16"; "\u754c" |], words "\u4f60\u597d\u4e16\u754c")
    Assert.Equal<string[]>([| "\u0645\u0631\u062d\u0628\u0627"; "123" |], words "\u0645\u0631\u062d\u0628\u0627 123!")
    Assert.Equal<string[]>([| "e\u0301te\u0301" |], words "e\u0301te\u0301 \U0001F600 \U0001F1E7\U0001F1F7")
    Assert.Equal<string[]>([| "\u30ab\u30bf\u30ab\u30ca" |], words "\u30ab\u30bf\u30ab\u30ca")
    Assert.Empty(words "")
    Assert.Empty(words " .,;!? \u2014 ")
    Assert.Equal<string[]>([| "a"; "b" |], words ("a" + string (char 0xDC00) + "b"))

[<Fact>]
let ``sentences are cut where UAX 29 cuts them`` () =
    let sentences (text: string) = Segmentation.sentences text |> Array.map (fun (struct (s, l)) -> text.Substring(s, l))
    Assert.Equal<string[]>([| "It rained. "; "Then it stopped!  "; "Did it? "; "Yes." |], sentences "It rained. Then it stopped!  Did it? Yes.")
    Assert.Equal<string[]>([| "The value is 3.14 here. "; "Next." |], sentences "The value is 3.14 here. Next.")
    Assert.Equal<string[]>([| "\u4eca\u5929\u4e0b\u96e8\u3002"; "\u660e\u5929\u653e\u6674\u3002" |], sentences "\u4eca\u5929\u4e0b\u96e8\u3002\u660e\u5929\u653e\u6674\u3002")
    Assert.Equal<string[]>([| "Line one\n"; "line two" |], sentences "Line one\nline two")
    Assert.Empty(sentences "")

[<Fact>]
let ``sentence ends are found in token texts`` () =
    for t in [ "."; " end."; "!"; "?\""; ")."; ".)"; "\u3002"; "\u0964"; "word\n"; "\u2029"; "!\u201d "; "?)" ] do
        Assert.True(SentenceEnds.endsSentence t, t)
    for t in [ ""; "word"; ","; ";"; " the"; "e.g"; "\u2014"; "(" ] do
        Assert.False(SentenceEnds.endsSentence t, t)

[<Fact>]
let ``a vocabulary's sentence ends are the normal tokens whose text ends a sentence`` () =
    let dir = Directory.CreateTempSubdirectory("llama3-text-").FullName
    try
        let path = GgufWriter.writeModel dir "vocab" (ReferenceModel.synthetic 3 GgmlType.Q8_0 false) 1
        let tokenizer = (ModelLoader.load path None LoadOptions.Default).Tokenizer
        let bits = SentenceEnds.ofVocabulary tokenizer
        Assert.Equal((tokenizer.VocabSize + 63) / 64, bits.Length)
        let strict = UTF8Encoding(false, true)
        let mutable ends = 0
        for id in 0 .. tokenizer.VocabSize - 1 do
            let expected =
                tokenizer.Kind id = TokenKind.Normal
                && (try SentenceEnds.endsSentence (strict.GetString(tokenizer.Decode(id, id))) with :? ArgumentException -> false)
            Assert.Equal(expected, SentenceEnds.isEnd bits id)
            if expected then ends <- ends + 1
        Assert.True(ends > 0)
        // Known tokens, not the formula: a period and a newline end a sentence, a comma does not.
        let only (text: string) = match tokenizer.Encode text with [| id |] -> id | ids -> failwith $"%s{text}: %A{ids}"
        Assert.True(SentenceEnds.isEnd bits (only "."))
        Assert.True(SentenceEnds.isEnd bits (only "\n"))
        Assert.False(SentenceEnds.isEnd bits (only ","))
        // Control tokens never end a sentence, whatever their text.
        for id in 0 .. tokenizer.VocabSize - 1 do
            if tokenizer.Kind id = TokenKind.Control then Assert.False(SentenceEnds.isEnd bits id)
    finally
        Directory.Delete(dir, true)

[<Fact>]
let ``adversarial runs stay linear`` () =
    let timed (f: unit -> 'a) =
        let sw = Stopwatch.StartNew()
        let r = f ()
        r, sw.Elapsed
    let n = 400_000
    // Regional indicators: pairs join, so a run of 2k flags has k words.
    let flags = String.replicate n "\U0001F1E7"
    let b, t1 = timed (fun () -> Segmentation.wordBoundaries (flags.AsSpan()))
    Assert.Equal(n / 2 + 1, b.Length)
    // A letter with a long run of marks is one word.
    let marks = "a" + String.replicate n "\u0301"
    let w, t2 = timed (fun () -> Segmentation.wordBoundaries (marks.AsSpan()))
    Assert.Equal<int[]>([| 0; marks.Length |], w)
    // A period, a long run of spaces and a lowercase letter: SB8 joins them into one sentence.
    let spaces = "an a." + String.replicate n " " + "b"
    let s, t3 = timed (fun () -> Segmentation.sentenceBoundaries (spaces.AsSpan()))
    Assert.Equal<int[]>([| 0; spaces.Length |], s)
    // With a run of spaces and digits before the lowercase letter, still one sentence.
    let digits = "an a. " + String.replicate n "1 " + "b"
    let d, t4 = timed (fun () -> Segmentation.sentenceBoundaries (digits.AsSpan()))
    Assert.Equal<int[]>([| 0; digits.Length |], d)
    for t in [ t1; t2; t3; t4 ] do Assert.True(t < TimeSpan.FromSeconds 5.0, $"%A{t}")

[<Fact>]
let ``a SentencePiece vocabulary's newline and period bytes end sentences`` () =
    let tok = SentencePieceTokenizer.Load(TestSupport.storiesTokenizer, 32000) :> ITokenizer
    let bits = SentenceEnds.ofVocabulary tok
    // The newline exists only as the byte token <0x0A>.
    Assert.Equal(TokenKind.Byte, tok.Kind 13)
    Assert.True(SentenceEnds.isEnd bits 13)
    Assert.True(SentenceEnds.isEnd bits (Array.last (tok.Encode "end.")))
    Assert.False(SentenceEnds.isEnd bits (Array.last (tok.Encode "end,")))
    // Byte tokens of partial UTF-8 never end a sentence; control tokens never do.
    Assert.False(SentenceEnds.isEnd bits (3 + 0xE2))
    for id in 0 .. 2 do Assert.False(SentenceEnds.isEnd bits id)
