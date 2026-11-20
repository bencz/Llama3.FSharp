/// The passages of a text: in order, without overlap, covering every character but white space
/// between them, each within the token budget, whole sentences joined while they fit, a sentence over
/// the budget cut at its words, a stretch with no boundary halved, surrogate pairs never split; over
/// every script, long texts and adversarial counters.
module Llama3.Tests.PassagesTests

open System
open Xunit
open Llama3.Mind

/// Tokens by a simple rule: a word of letters or digits is a token per 4 characters (at least 1),
/// any other non-space character a token, plus 2 for the embedder's own tokens around a text.
let private count (text: string) =
    let mutable n = 2
    let mutable run = 0
    for c in text do
        if Char.IsLetterOrDigit c || Char.IsSurrogate c then run <- run + 1
        else
            if run > 0 then n <- n + max 1 (run / 4)
            run <- 0
            if not (Char.IsWhiteSpace c) then n <- n + 1
    if run > 0 then n <- n + max 1 (run / 4)
    n

/// The invariants every split keeps.
let private check (text: string) (budget: int) (spans: struct (int * int)[]) =
    let mutable last = 0
    for struct (a, b) in spans do
        Assert.True(a >= last && b > a && b <= text.Length, $"span [%d{a}, %d{b}) after %d{last}")
        // Only white space between spans.
        Assert.True(String.IsNullOrWhiteSpace(text.Substring(last, a - last)), $"text left out before %d{a}")
        Assert.False(String.IsNullOrWhiteSpace(text.Substring(a, b - a)))
        Assert.True(count (text.Substring(a, b - a)) <= budget || b - a = 1 || (b - a = 2 && Char.IsHighSurrogate text.[a]), $"[%d{a}, %d{b}) over the budget")
        Assert.False(a > 0 && Char.IsLowSurrogate text.[a] && Char.IsHighSurrogate text.[a - 1], $"a surrogate pair split at %d{a}")
        last <- b
    Assert.True(String.IsNullOrWhiteSpace(text.Substring last), "text left out at the end")

[<Fact>]
let ``empty and blank texts have no passage, a short one is one passage`` () =
    for blank in [ ""; " "; "\n\t  　" ] do Assert.Empty(Passages.split blank count 16)
    let short = "Eu moro em Curitiba."
    Assert.Equal<struct (int * int)[]>([| struct (0, short.Length) |], Passages.split short count 256)
    Assert.Throws<ArgumentOutOfRangeException>(fun () -> Passages.split short count 0 |> ignore) |> ignore

[<Fact>]
let ``sentences are joined while they fit and a long text is covered by many passages`` () =
    let sentence (i: int) = $"Sentence number %d{i} talks about the bridge and the tide. "
    let text = String.Join("", [| for i in 1 .. 400 -> sentence i |])
    for budget in [ 12; 16; 40; 100; 1000 ] do
        let spans = Passages.split text count budget
        check text budget spans
        // Passages end where sentences end when every sentence fits.
        if count (sentence 1) <= budget then
            for struct (_, b) in spans do Assert.True(b = text.Length || text.[b - 2] = '.', $"a passage ends inside a sentence at %d{b}")
        // As many sentences per passage as fit: every sentence counts the same here.
        let t = count (sentence 1)
        if t <= budget then Assert.Equal((400 + budget / t - 1) / (budget / t), spans.Length)

[<Fact>]
let ``a sentence over the budget is cut at its words and a stretch with no boundary is halved`` () =
    let long = String.Join(" ", Array.init 300 (fun i -> $"word%d{i}")) + "."
    check long 10 (Passages.split long count 10)
    let blob = String('x', 5000)
    let spans = Passages.split blob count 7
    check blob 7 spans
    Assert.True(spans.Length > 100)
    // Every character alone over the budget: one character per passage, nothing lost.
    let symbols = String('#', 50)
    check symbols 1 (Passages.split symbols (fun t -> 3 * t.Length) 1)

[<Fact>]
let ``every script, emoji and surrogate pairs keep their passages whole`` () =
    let text =
        String.concat " "
            [ "你好，世界。今天天气很好。"
              "مرحبا بالعالم. "
              "Привет, мир! "
              "\U0001F468‍\U0001F469‍\U0001F467 family \U0001F600\U0001F600\U0001F600. "
              String.replicate 200 "\U0001D400" ]
    for budget in [ 1; 3; 8; 64 ] do check text budget (Passages.split text count budget)

/// Counters that do not add up (a piece's count is not the sum of its parts' counts): the spans
/// keep their order, cover the text and stay within the budget by the counter's own count of each
/// whole span (a single code point excepted), also when joining costs more than the pieces (a
/// tokenizer that merges across the joint the other way).
[<Fact>]
let ``counters that do not add up still give spans in order within the budget`` () =
    let text = String.Join(" ", Array.init 300 (fun i -> $"w%d{i % 17}.")) + " " + String('z', 900)
    // Less than additive (shared tokens merge), a toll per piece, and more than additive (a joined
    // text costs more than its parts).
    let counters =
        [ (fun (t: string) -> (t.Length + 7) / 8)
          (fun (t: string) -> 5 + t.Length / 3)
          (fun (t: string) -> 1 + t.Length * t.Length / 64) ]
    for counter in counters do
        for budget in [ 6; 20; 90 ] do
            let spans = Passages.split text counter budget
            let mutable last = 0
            for struct (a, b) in spans do
                Assert.True(a >= last && b > a)
                Assert.True(String.IsNullOrWhiteSpace(text.Substring(last, a - last)))
                Assert.True(b - a = 1 || counter (text.Substring(a, b - a)) <= budget, $"[%d{a}, %d{b}) over %d{budget}")
                last <- b
            Assert.True(String.IsNullOrWhiteSpace(text.Substring last))


/// A piece with no token that splitting a span isolates (a control character a normalizer strips)
/// is left out instead of becoming a passage with nothing to embed.
[<Fact>]
let ``a piece of no token isolated by a split is left out`` () =
    // Sentences: "Aaaa. ", "\u0001. ", "Bbbb. ", "Cccc.".
    let text = "Aaaa. \u0001. Bbbb. Cccc."
    // Letters are tokens, and a span of more than one sentence costs three times its letters.
    let counter (t: string) =
        let letters = t |> Seq.filter Char.IsLetter |> Seq.length
        if (t |> Seq.filter ((=) '.') |> Seq.length) > 1 then 3 * letters else letters
    let spans = Passages.split text counter 8
    Assert.Equal<string[]>([| "Aaaa. "; "Bbbb. "; "Cccc." |], spans |> Array.map (fun (struct (a, b)) -> text.Substring(a, b - a)))
