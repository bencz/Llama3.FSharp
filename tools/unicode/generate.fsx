// Generates src/Engine/Llama3.Core/Text/UnicodeData.fs (the Unicode properties and folding data
// the engine uses) and the ASCII copies of the UAX #29 conformance tests under
// tests/CpuTests/data/ucd/, from a Unicode Character Database directory.
//
//   dotnet fsi tools/unicode/generate.fsx /usr/share/unicode/ucd
//
// Run from the repository root. The output depends only on the UCD files.

open System
open System.Collections.Generic
open System.IO
open System.Text

let ucd = match fsi.CommandLineArgs with [| _; dir |] -> dir | _ -> failwith "usage: generate.fsx <ucd directory>"
let readLines (name: string) = File.ReadAllLines(Path.Combine(ucd, name))

/// The version, from the first line of Scripts.txt ("# Scripts-18.0.0.txt").
let version =
    let first = (readLines "Scripts.txt").[0]
    let i = first.IndexOf '-'
    first.Substring(i + 1, first.IndexOf(".txt") - i - 1)

/// Lines of a property file as (first, last, value), comments and blanks dropped.
let ranges (name: string) =
    [| for line in readLines name do
           let body = match line.IndexOf '#' with -1 -> line | i -> line.Substring(0, i)
           if body.Trim() <> "" then
               let fields = body.Split(';') |> Array.map (fun f -> f.Trim())
               let first, last =
                   match fields.[0].Split("..") with
                   | [| a |] -> Convert.ToInt32(a, 16), Convert.ToInt32(a, 16)
                   | [| a; b |] -> Convert.ToInt32(a, 16), Convert.ToInt32(b, 16)
                   | _ -> failwith line
               yield first, last, fields.[1] |]

let size = 0x110000

let enumerate (defaultValue: string) (file: string) (filter: string -> bool) =
    let values = Array.create size defaultValue
    for first, last, v in ranges file do
        if filter v then
            for cp in first .. last do values.[cp] <- v
    values

// Word_Break and Sentence_Break, in the order of the generated enums.
let wordBreakNames =
    [| "Other"; "CR"; "LF"; "Newline"; "Extend"; "ZWJ"; "Regional_Indicator"; "Format"; "Katakana"; "Hebrew_Letter"
       "ALetter"; "Single_Quote"; "Double_Quote"; "MidNumLet"; "MidLetter"; "MidNum"; "Numeric"; "ExtendNumLet"; "WSegSpace" |]
let sentenceBreakNames =
    [| "Other"; "CR"; "LF"; "Extend"; "Sep"; "Format"; "Sp"; "Lower"; "Upper"; "OLetter"; "Numeric"; "ATerm"; "STerm"
       "Close"; "SContinue" |]
let generalCategoryNames =
    [| "Cn"; "Lu"; "Ll"; "Lt"; "Lm"; "Lo"; "Mn"; "Mc"; "Me"; "Nd"; "Nl"; "No"; "Pc"; "Pd"; "Ps"; "Pe"; "Pi"; "Pf"; "Po"
       "Sm"; "Sc"; "Sk"; "So"; "Zs"; "Zl"; "Zp"; "Cc"; "Cf"; "Cs"; "Co" |]

let wordBreak = enumerate "Other" "auxiliary/WordBreakProperty.txt" (fun _ -> true)
let sentenceBreak = enumerate "Other" "auxiliary/SentenceBreakProperty.txt" (fun _ -> true)
let scripts = enumerate "Unknown" "Scripts.txt" (fun _ -> true)
let flag (file: string) (name: string) =
    let values = Array.zeroCreate<bool> size
    for first, last, v in ranges file do
        if v = name then
            for cp in first .. last do values.[cp] <- true
    values
let sentenceTerminal = flag "PropList.txt" "Sentence_Terminal"
let whiteSpace = flag "PropList.txt" "White_Space"
let quotationMark = flag "PropList.txt" "Quotation_Mark"
let extendedPictographic = flag "emoji/emoji-data.txt" "Extended_Pictographic"
let defaultIgnorable = flag "DerivedCoreProperties.txt" "Default_Ignorable_Code_Point"

// UnicodeData.txt: general category and decompositions (ranges given as First/Last pairs).
let generalCategory = Array.create size "Cn"
let combiningClass = Array.zeroCreate<int> size
let decomposition = Dictionary<int, int[] * bool>() // code points, compatibility
do
    let lines = readLines "UnicodeData.txt"
    let mutable i = 0
    while i < lines.Length do
        let f = lines.[i].Split(';')
        let cp = Convert.ToInt32(f.[0], 16)
        if f.[1].EndsWith ", First>" then
            let g = lines.[i + 1].Split(';')
            for c in cp .. Convert.ToInt32(g.[0], 16) do generalCategory.[c] <- f.[2]
            i <- i + 2
        else
            generalCategory.[cp] <- f.[2]
            combiningClass.[cp] <- int f.[3]
            if f.[5] <> "" then
                let parts = f.[5].Split(' ')
                let compat = parts.[0].StartsWith "<"
                let cps = parts |> Array.filter (fun p -> not (p.StartsWith "<")) |> Array.map (fun p -> Convert.ToInt32(p, 16))
                decomposition.[cp] <- (cps, compat)
            i <- i + 1

// Full case folding (statuses C and F).
let caseFolding = Dictionary<int, int[]>()
for line in readLines "CaseFolding.txt" do
    let body = match line.IndexOf '#' with -1 -> line | i -> line.Substring(0, i)
    if body.Trim() <> "" then
        let f = body.Split(';') |> Array.map (fun s -> s.Trim())
        if f.[1] = "C" || f.[1] = "F" then
            caseFolding.[Convert.ToInt32(f.[0], 16)] <- f.[2].Split(' ') |> Array.map (fun p -> Convert.ToInt32(p, 16))

/// Hangul syllables decompose algorithmically (L V T jamo).
let hangul (cp: int) =
    let s = cp - 0xAC00
    if s < 0 || s >= 11172 then None
    else
        let l = 0x1100 + s / 588
        let v = 0x1161 + (s % 588) / 28
        let t = s % 28
        Some(if t = 0 then [| l; v |] else [| l; v; 0x11A7 + t |])

let rec nfkd (cp: int) : int[] =
    match hangul cp with
    | Some jamo -> jamo
    | None ->
        match decomposition.TryGetValue cp with
        | true, (cps, _) -> cps |> Array.collect nfkd
        | _ -> [| cp |]

/// The folded form of one code point: NFKD, full case folding, NFKD again, nonspacing marks
/// dropped. (The engine reorders the marks of nonzero combining class that are kept.)
let fold (cp: int) =
    nfkd cp
    |> Array.collect (fun c -> match caseFolding.TryGetValue c with | true, f -> f | _ -> [| c |])
    |> Array.collect nfkd
    |> Array.filter (fun c -> generalCategory.[c] <> "Mn")

let scriptNames = scripts |> Array.distinct |> Array.sort |> Array.filter ((<>) "Unknown") |> Array.append [| "Unknown" |]
let scriptIndex = scriptNames |> Array.mapi (fun i s -> s, i) |> dict

// Packed record per code point:
//   bits 0-4 Word_Break, 5-8 Sentence_Break, 9-13 General_Category, 14-21 Script,
//   22 Sentence_Terminal, 23 Extended_Pictographic, 24 White_Space, 25 Quotation_Mark,
//   26 Default_Ignorable_Code_Point, 27 changes under folding, 28 a kept mark of nonzero combining
//   class (not Mn, class above 0: canonical ordering applies to it).
let packed =
    Array.init size (fun cp ->
        let index (names: string[]) (v: string) =
            match Array.tryFindIndex ((=) v) names with
            | Some i -> uint32 i
            | None -> failwith $"unknown value %s{v} at %04X{cp}"
        index wordBreakNames wordBreak.[cp]
        ||| (index sentenceBreakNames sentenceBreak.[cp] <<< 5)
        ||| (index generalCategoryNames generalCategory.[cp] <<< 9)
        ||| (uint32 scriptIndex.[scripts.[cp]] <<< 14)
        ||| (if sentenceTerminal.[cp] then 1u <<< 22 else 0u)
        ||| (if extendedPictographic.[cp] then 1u <<< 23 else 0u)
        ||| (if whiteSpace.[cp] then 1u <<< 24 else 0u)
        ||| (if quotationMark.[cp] then 1u <<< 25 else 0u)
        ||| (if defaultIgnorable.[cp] then 1u <<< 26 else 0u)
        ||| (if generalCategory.[cp] <> "Cs" && fold cp <> [| cp |] then 1u <<< 27 else 0u)
        ||| (if combiningClass.[cp] > 0 && generalCategory.[cp] <> "Mn" then 1u <<< 28 else 0u))

if scriptNames.Length > 256 then failwith "more than 256 scripts"

// Two stages: blocks of 256 code points, each block a list of indices into the distinct values.
let values = packed |> Array.distinct
if values.Length > 65536 then failwith "too many distinct records"
let valueIndex = values |> Array.mapi (fun i v -> v, uint16 i) |> dict
let blocks = Dictionary<string, int>()
let blockData = List<uint16[]>()
let stage1 =
    Array.init (size / 256) (fun b ->
        let block = Array.init 256 (fun i -> valueIndex.[packed.[b * 256 + i]])
        let key = Convert.ToBase64String(Array.collect (fun (x: uint16) -> BitConverter.GetBytes x) block)
        match blocks.TryGetValue key with
        | true, id -> uint16 id
        | _ ->
            blocks.[key] <- blockData.Count
            blockData.Add block
            uint16 (blockData.Count - 1))

// Folding: code points whose folded form differs, increasing, with offsets into a UTF-32 pool.
// Hangul syllables are left out: the engine decomposes them algorithmically.
let folds = [| for cp in 0 .. size - 1 do
                  if generalCategory.[cp] <> "Cs" && (hangul cp).IsNone then
                      let f = fold cp
                      if f <> [| cp |] then yield cp, f |]
let foldKeys = folds |> Array.map fst
let foldOffsets = Array.zeroCreate<int> (folds.Length + 1)
let pool = List<int>()
folds |> Array.iteri (fun i (_, f) ->
    foldOffsets.[i] <- pool.Count
    pool.AddRange f)
foldOffsets.[folds.Length] <- pool.Count

// The combining class of the kept marks (bit 28), increasing code points with their class.
let reorderKeys = [| for cp in 0 .. size - 1 do if combiningClass.[cp] > 0 && generalCategory.[cp] <> "Mn" then yield cp |]
let reorderClasses = reorderKeys |> Array.map (fun cp -> combiningClass.[cp])

let base64OfU16 (xs: uint16[]) = Convert.ToBase64String(Array.collect (fun (x: uint16) -> BitConverter.GetBytes x) xs)
let base64OfU32 (xs: uint32[]) = Convert.ToBase64String(Array.collect (fun (x: uint32) -> BitConverter.GetBytes x) xs)
let base64OfI32 (xs: int[]) = Convert.ToBase64String(Array.collect (fun (x: int) -> BitConverter.GetBytes x) xs)

/// A long string as F# source lines of a concatenation.
let literal (s: string) =
    let width = 96
    [ for i in 0 .. width .. s.Length - 1 -> "        \"" + s.Substring(i, min width (s.Length - i)) + "\"" ]
    |> String.concat "\n        + "
    |> fun body -> if s.Length = 0 then "        \"\"" else body

let enumOf (name: string) (doc: string) (names: string[]) =
    let caseName (n: string) = n.Replace("_", "")
    let cases = names |> Array.mapi (fun i n -> sprintf "    | %s = %duy" (caseName n) i) |> String.concat "\n"
    $"/// %s{doc}\ntype %s{name} =\n%s{cases}\n"

let source =
    let sb = StringBuilder()
    let add (s: string) = sb.Append(s).Append('\n') |> ignore
    add "// Generated by tools/unicode/generate.fsx from the Unicode Character Database. Do not edit."
    add "namespace Llama3.Core.Text"
    add ""
    add (enumOf "WordBreak" "The Word_Break property (UAX #29)." wordBreakNames)
    add (enumOf "SentenceBreak" "The Sentence_Break property (UAX #29)." sentenceBreakNames)
    add (enumOf "GeneralCategory" "The General_Category property, by its short alias (Cn: unassigned)." generalCategoryNames)
    add "/// The data the Unicode module reads: the version, the script names, the two-stage table of"
    add "/// packed properties and the folding table, as little-endian arrays in base64."
    add "module internal UnicodeData ="
    add ""
    add $"    let Version = \"%s{version}\""
    add ""
    add "    /// Script names (index 0: Unknown), by the Script property's long alias."
    add "    let ScriptNames ="
    add ("        [| " + (scriptNames |> Array.map (fun s -> "\"" + s + "\"") |> String.concat "; ") + " |]")
    add ""
    add "    /// Stage 1: a block id (u16) per 256 code points."
    add "    let Stage1 ="
    add (literal (base64OfU16 stage1))
    add ""
    add "    /// Stage 2: blocks of 256 indices (u16) into Values."
    add "    let Stage2 ="
    add (literal (base64OfU16 (blockData |> Seq.concat |> Array.ofSeq)))
    add ""
    add "    /// Distinct packed records (u32): Word_Break bits 0-4, Sentence_Break 5-8, General_Category"
    add "    /// 9-13, Script 14-21, then flags Sentence_Terminal 22, Extended_Pictographic 23, White_Space"
    add "    /// 24, Quotation_Mark 25, Default_Ignorable_Code_Point 26, changes under folding 27, a kept"
    add "    /// mark of nonzero combining class 28."
    add "    let Values ="
    add (literal (base64OfU32 values))
    add ""
    add "    /// Code points whose folded form differs from them (i32, increasing), Hangul syllables aside."
    add "    let FoldKeys ="
    add (literal (base64OfI32 foldKeys))
    add ""
    add "    /// Offsets (i32) of each folded form in FoldPool, one more than the keys."
    add "    let FoldOffsets ="
    add (literal (base64OfI32 foldOffsets))
    add ""
    add "    /// The folded forms, code points (i32) one after another."
    add "    let FoldPool ="
    add (literal (base64OfI32 (pool.ToArray())))
    add ""
    add "    /// The kept marks of nonzero combining class (i32, increasing) and their classes (i32)."
    add "    let ReorderKeys ="
    add (literal (base64OfI32 reorderKeys))
    add "    let ReorderClasses ="
    add (literal (base64OfI32 reorderClasses))
    sb.ToString()

File.WriteAllText("src/Engine/Llama3.Core/Text/UnicodeData.fs", source)

// The conformance tests, in ASCII: code points in hex, "/" for a break and "x" for none.
let testOut = "tests/CpuTests/data/ucd"
Directory.CreateDirectory testOut |> ignore
for name in [ "WordBreakTest.txt"; "SentenceBreakTest.txt" ] do
    let lines =
        [| yield $"# %s{name} of Unicode %s{version}, in ASCII: code points in hex, '/' a break, 'x' none."
           for line in readLines ("auxiliary/" + name) do
               let body = match line.IndexOf '#' with -1 -> line | i -> line.Substring(0, i)
               if body.Trim() <> "" then
                   yield body.Trim().Replace("\u00f7", "/").Replace("\u00d7", "x").Replace("\t", " ") |]
    File.WriteAllLines(Path.Combine(testOut, name), lines)

printfn $"Unicode %s{version}: %d{values.Length} records, %d{blockData.Count} blocks, %d{folds.Length} folds (%d{pool.Count} code points), %d{reorderKeys.Length} kept marks, %d{scriptNames.Length} scripts"
