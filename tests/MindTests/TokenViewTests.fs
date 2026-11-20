/// Token views: one per tokenizer, derived from the mind's journal, caught up as the mind grows,
/// rebuilt from the text when missing, damaged, ahead of the mind or derived from other text, and
/// never touching the views of other tokenizers.
module Llama3.Tests.TokenViewTests

open System
open System.IO
open System.Security.Cryptography
open NodaTime
open Xunit
open Llama3.Core
open Llama3.Storage
open Llama3.Mind
open Llama3.Tests.TestSupport

let private tempRoot () = Directory.CreateTempSubdirectory("llama3-view-").FullName

let private openMind (root: string) (chat: string) =
    match Mind.Open(root, "ana", chat, { MindOptions.Default with Journal = { SegmentBytes = 4096L } }) with
    | Ok m -> m
    | Error e -> failwith $"%A{e}"

let private close (d: IDisposable) = d.Dispose()

/// The stories (SentencePiece) tokenizer and a byte-level BPE one: two real tokenizers.
let private sentencePiece = lazy (SentencePieceTokenizer.Load(storiesTokenizer, 32000) :> ITokenizer)
let private sentencePieceFingerprint = lazy (Fingerprint.ofLlama2cTokenizer (ReadOnlySpan(File.ReadAllBytes storiesTokenizer)) 32000)

let private bpe (merges: string[]) =
    let tokens, kinds, _ = GgufWriter.vocabulary 300
    BpeTokenizer(tokens, kinds |> Array.map enum<TokenKind>, merges, "qwen2", None, None) :> ITokenizer

let private bpeFingerprint = Fingerprint.ofBytes "llama3.test.bpe" (ReadOnlySpan "synthetic"B)

let private texts =
    [| "eu moro em Curitiba"
       "agora estou morando em S\u00e3o Paulo"
       "\u4f60\u597d\uff0c\u4e16\u754c"
       "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645"
       ""
       "the then in thin \ud83d\udc4b\ud83c\udffd"
       String.replicate 300 "palavra " |]

let private say (m: Mind) (i: int) (text: string) =
    m.Say((if i % 2 = 0 then EpisodeTests.person else EpisodeTests.cortex), text, Instant.FromUnixTimeSeconds(1_700_000_000L + int64 i).InUtc()) |> ignore

let private snapshot (dir: string) =
    Directory.GetFiles(dir, "*", SearchOption.AllDirectories)
    |> Array.sort
    |> Array.map (fun p -> p, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes p)))

let private openView (m: Mind) (t: ITokenizer) (fp: Fingerprint) = TokenView.Open(m, t, fp, { SegmentBytes = 4096L })

[<Fact>]
let ``each tokenizer has its own view, caught up from the mind and exact`` () =
    let root = tempRoot ()
    try
        let m = openMind root "chat"
        try
            texts |> Array.iteri (say m)
            m.Commit() |> ignore
            let other = bpe [| "\u0120 t"; "h e"; "\u0120t he"; "i n" |]
            let a = openView m sentencePiece.Value sentencePieceFingerprint.Value
            let b = openView m other bpeFingerprint
            Assert.NotEqual(a.Key, b.Key)
            Assert.NotEqual<string>(a.Directory, b.Directory)
            Assert.Equal(0UL, a.Covered)
            // Not caught up yet: tokens come from the tokenizer.
            Assert.Equal<int[]>(sentencePiece.Value.Encode texts.[1], a.Tokens 2UL)
            Assert.Equal(uint64 texts.Length, a.CatchUp())
            Assert.Equal(uint64 texts.Length, b.CatchUp())
            for i in 0 .. texts.Length - 1 do
                Assert.Equal<int[]>(sentencePiece.Value.Encode texts.[i], a.Tokens(uint64 (i + 1)))
                Assert.Equal<int[]>(other.Encode texts.[i], b.Tokens(uint64 (i + 1)))
            // The mind grows; uncommitted episodes are not taken; the views follow.
            for i in 0 .. 199 do say m (100 + i) $"mais %d{i} \u00e7"
            m.Commit() |> ignore
            say m 999 "ainda nao confirmado"
            Assert.Equal(uint64 texts.Length + 200UL, a.CatchUp())
            Assert.Equal(a.Covered, a.CatchUp())
            Assert.Equal<int[]>(sentencePiece.Value.Encode "mais 150 \u00e7", a.Tokens(uint64 texts.Length + 151UL))
            Assert.True(Directory.GetFiles(a.Directory, "*.seg").Length > 1)
        finally
            close m
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``switching tokenizers rebuilds only that tokenizer's view, and switching back reuses the first`` () =
    let root = tempRoot ()
    try
        let m = openMind root "chat"
        try
            texts |> Array.iteri (say m)
            m.Commit() |> ignore
            let other = bpe [| "\u0120 t"; "h e" |]
            let aDir =
                let a = openView m sentencePiece.Value sentencePieceFingerprint.Value
                a.CatchUp() |> ignore
                a.Directory
            let before = snapshot aDir
            do
                let b = openView m other bpeFingerprint
                b.CatchUp() |> ignore
            // The first view was not touched, and opens as it was.
            Assert.Equal<(string * string)[]>(before, snapshot aDir)
            let a = openView m sentencePiece.Value sentencePieceFingerprint.Value
            Assert.Equal(uint64 texts.Length, a.Covered)
            Assert.Equal<(string * string)[]>(before, snapshot aDir)
            // Same metadata fingerprint, other behaviour (other merges): another view.
            let c = openView m (bpe [| "i n" |]) bpeFingerprint
            Assert.NotEqual(TokenView.KeyOf(other, bpeFingerprint), c.Key)
            Assert.Equal(TokenView.KeyOf(other, bpeFingerprint), TokenView.KeyOf(bpe [| "\u0120 t"; "h e" |], bpeFingerprint))
        finally
            close m
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``views that cannot be used are rebuilt from the text`` () =
    let root = tempRoot ()
    try
        let viewDir =
            let m = openMind root "chat"
            texts |> Array.iteri (say m)
            m.Commit() |> ignore
            let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
            v.CatchUp() |> ignore
            let d = v.Directory
            close m
            d
        let saved = Path.Combine(root, "saved-view")
        let copy (source: string) (dest: string) =
            if Directory.Exists dest then Directory.Delete(dest, true)
            Directory.CreateDirectory dest |> ignore
            for f in Directory.GetFiles source do File.Copy(f, Path.Combine(dest, Path.GetFileName f))
        copy viewDir saved
        let rebuiltRight (name: string) (damage: unit -> unit) =
            copy saved viewDir
            damage ()
            let m = openMind root "chat"
            try
                let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
                v.CatchUp() |> ignore
                Assert.True(v.Covered = m.DurableLsn, name)
                for lsn in 1UL .. m.DurableLsn do
                    Assert.Equal<int[]>(sentencePiece.Value.Encode (m.Episode lsn).Text, v.Tokens lsn)
            finally
                close m
        rebuiltRight "deleted" (fun () -> Directory.Delete(viewDir, true))
        rebuiltRight "damaged last segment" (fun () ->
            let last = Directory.GetFiles(viewDir, "*.seg") |> Array.sort |> Array.last
            let b = File.ReadAllBytes last
            b.[b.Length - 5] <- b.[b.Length - 5] ^^^ 1uy
            File.WriteAllBytes(last, b))
        rebuiltRight "commit file gone" (fun () -> File.Delete(Path.Combine(viewDir, JournalFormat.CommitFileName)))
        rebuiltRight "garbage" (fun () ->
            Directory.Delete(viewDir, true)
            Directory.CreateDirectory viewDir |> ignore
            File.WriteAllBytes(Path.Combine(viewDir, JournalFormat.segmentName 1UL), [| 1uy; 2uy; 3uy |]))
        // The view is ahead of the mind: a mind restored to fewer records under an old view.
        do
            let otherRoot = tempRoot ()
            try
                let m = openMind otherRoot "chat"
                texts.[.. 2] |> Array.iteri (say m)
                m.Commit() |> ignore
                let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
                v.CatchUp() |> ignore
                let ahead = v.Directory
                close m
                copy saved ahead
                let m = openMind otherRoot "chat"
                let again = openView m sentencePiece.Value sentencePieceFingerprint.Value
                Assert.Equal(0UL, again.Covered)
                Assert.Equal(3UL, again.CatchUp())
                close m
            finally
                Directory.Delete(otherRoot, true)
        // The view derives from other text with as many records: its last record does not match.
        do
            let otherRoot = tempRoot ()
            try
                let m = openMind otherRoot "chat"
                texts |> Array.iteri (fun i t -> say m i (t + " outro"))
                m.Commit() |> ignore
                let dir = (openView m sentencePiece.Value sentencePieceFingerprint.Value).Directory
                close m
                copy saved dir
                let m = openMind otherRoot "chat"
                let again = openView m sentencePiece.Value sentencePieceFingerprint.Value
                Assert.Equal(0UL, again.Covered)
                again.CatchUp() |> ignore
                Assert.Equal<int[]>(sentencePiece.Value.Encode (texts.[0] + " outro"), again.Tokens 1UL)
                close m
            finally
                Directory.Delete(otherRoot, true)
    finally
        Directory.Delete(root, true)

/// A real tokenizer that fails once on one text: a fault at the boundary, the view under test.
type private FailingOnce(inner: ITokenizer, poison: string) =
    let mutable failed = false
    interface ITokenizer with
        member _.VocabSize = inner.VocabSize
        member _.BosId = inner.BosId
        member _.EosId = inner.EosId
        member _.Encode text =
            if text = poison && not failed then
                failed <- true
                raise (InvalidOperationException "tokenizer failure")
            inner.Encode text
        member _.Decode(previous, token) = inner.Decode(previous, token)
        member _.TryGetSpecial text = inner.TryGetSpecial text
        member _.Kind token = inner.Kind token
        member _.TokenText token = inner.TokenText token

[<Fact>]
let ``a catch-up that fails midway drops what it did not commit and resumes exactly`` () =
    let root = tempRoot ()
    try
        let m = openMind root "chat"
        try
            let poison = "falha aqui"
            // Two short episodes after the long one (whose size forces a commit) stay pending when
            // the third fails.
            let all = Array.append texts [| "a"; "b"; poison; "depois da falha"; "\u4e2d\u6587" |]
            all |> Array.iteri (say m)
            m.Commit() |> ignore
            let tokenizer = FailingOnce(sentencePiece.Value, poison) :> ITokenizer
            // Small segments: some records are committed before the failure, some are not.
            let v = TokenView.Open(m, tokenizer, sentencePieceFingerprint.Value, { SegmentBytes = 256L })
            Assert.Throws<InvalidOperationException>(fun () -> v.CatchUp() |> ignore) |> ignore
            // Committed in segment-sized steps before the failure, not past it.
            Assert.True(v.Covered > 0UL && v.Covered < uint64 texts.Length + 3UL, $"covered %d{v.Covered}")
            Assert.Equal(uint64 all.Length, v.CatchUp())
            for i in 0 .. all.Length - 1 do
                Assert.Equal<int[]>(sentencePiece.Value.Encode all.[i], v.Tokens(uint64 (i + 1)))
            // One instance per key: opening again gives the same view.
            Assert.Same(v, TokenView.Open(m, sentencePiece.Value, sentencePieceFingerprint.Value))
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> v.Tokens 0UL |> ignore) |> ignore
            Assert.Throws<ArgumentOutOfRangeException>(fun () -> v.Tokens(uint64 all.Length + 1UL) |> ignore) |> ignore
        finally
            close m
        // Closed with the mind; a new mind gives a new instance over the same files.
        let m = openMind root "chat"
        try
            let v = TokenView.Open(m, sentencePiece.Value, sentencePieceFingerprint.Value)
            Assert.Equal(uint64 texts.Length + 5UL, v.Covered)
        finally
            close m
        Assert.Throws<ObjectDisposedException>(fun () -> TokenView.Open(m, sentencePiece.Value, sentencePieceFingerprint.Value) |> ignore) |> ignore
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``a damaged view record is a cache miss, never wrong tokens`` () =
    let root = tempRoot ()
    try
        let m = openMind root "chat"
        try
            for i in 0 .. 299 do say m i $"texto numero %d{i} \u00e7\u00e3o"
            m.Commit() |> ignore
            let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
            v.CatchUp() |> ignore
            // Damage a record in the middle of a sealed view segment, behind the view's back.
            let segments = Directory.GetFiles(v.Directory, "*.seg") |> Array.sort
            Assert.True(segments.Length > 2)
            let b = File.ReadAllBytes segments.[1]
            b.[64 + 40] <- b.[64 + 40] ^^^ 0x01uy
            do
                use s = new FileStream(segments.[1], FileMode.Open, FileAccess.Write, FileShare.ReadWrite)
                s.Write(b, 0, b.Length)
            for lsn in 1UL .. 300UL do
                Assert.Equal<int[]>(sentencePiece.Value.Encode (m.Episode lsn).Text, v.Tokens lsn)
        finally
            close m
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``views refuse work after their mind closes, read beside a catch-up, and are keyed by versions`` () =
    let root = tempRoot ()
    try
        let m = openMind root "chat"
        let v =
            for i in 0 .. 399 do say m i $"frase %d{i} com acentos \u00e1\u00e9\u00ed e \u4e2d"
            m.Commit() |> ignore
            openView m sentencePiece.Value sentencePieceFingerprint.Value
        // Readers beside a catch-up always get exact tokens.
        let catchUp = Threading.Tasks.Task.Run(fun () -> v.CatchUp())
        let readers =
            [| for r in 0 .. 3 ->
                   Threading.Tasks.Task.Run(fun () ->
                       let rng = Random r
                       for _ in 1 .. 300 do
                           let lsn = uint64 (rng.Next(1, 401))
                           let expected = sentencePiece.Value.Encode (m.Episode lsn).Text
                           if v.Tokens lsn <> expected then failwith $"record %d{lsn}") |]
        Assert.Equal(400UL, catchUp.Result)
        Threading.Tasks.Task.WaitAll readers
        close m
        // Closed with the mind: no catch-up, and nothing left open on its files.
        Assert.Throws<ObjectDisposedException>(fun () -> v.CatchUp() |> ignore) |> ignore
        let m = openMind root "chat"
        try
            let again = openView m sentencePiece.Value sentencePieceFingerprint.Value
            Assert.NotSame(v, again)
            Assert.Equal(400UL, again.Covered)
            m.Say(EpisodeTests.person, "mais uma", Instant.FromUnixTimeSeconds(1_800_000_000L).InUtc()) |> ignore
            m.Commit() |> ignore
            Assert.Equal(401UL, again.CatchUp())
        finally
            close m
        // The implementation and runtime versions are part of the key.
        let tok = sentencePiece.Value
        let fp = sentencePieceFingerprint.Value
        let baseKey = TokenView.KeyWith(tok, fp, 1, 11)
        Assert.Equal(TokenView.KeyOf(tok, fp), TokenView.KeyWith(tok, fp, Tokenization.ImplementationVersion, Environment.Version.Major))
        Assert.NotEqual(baseKey, TokenView.KeyWith(tok, fp, 2, 11))
        Assert.NotEqual(baseKey, TokenView.KeyWith(tok, fp, 1, 12))
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``a view that cannot be read is not removed, and records of no kind stop a catch-up`` () =
    if not (OperatingSystem.IsLinux()) then Assert.Skip "needs Unix permissions"
    let root = tempRoot ()
    try
        let dir =
            let m = openMind root "chat"
            texts |> Array.iteri (say m)
            m.Commit() |> ignore
            let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
            v.CatchUp() |> ignore
            let d = v.Directory
            close m
            d
        let before = Directory.GetFiles dir |> Array.sort
        File.SetUnixFileMode(dir, UnixFileMode.None)
        try
            let m = openMind root "chat"
            try
                Assert.ThrowsAny<IOException>(fun () -> openView m sentencePiece.Value sentencePieceFingerprint.Value |> ignore) |> ignore
            finally
                close m
        finally
            File.SetUnixFileMode(dir, UnixFileMode.UserRead ||| UnixFileMode.UserWrite ||| UnixFileMode.UserExecute)
        Assert.Equal<string[]>(before, Directory.GetFiles dir |> Array.sort)
        // A record of a kind the mind's format does not have, written behind its back.
        let mindPath =
            let m = openMind root "chat"
            let p = m.Path
            close m
            p
        match Journal.Open(Path.Combine(mindPath, Mind.JournalDirectory), { SegmentBytes = 4096L }) with
        | Ok j ->
            j.Append(77u, ReadOnlySpan "x"B) |> ignore
            j.Commit() |> ignore
            (j :> IDisposable).Dispose()
        | Error e -> failwith $"%A{e}"
        let m = openMind root "chat"
        try
            m.Say(EpisodeTests.person, "depois", Instant.FromUnixTimeSeconds(1_800_000_000L).InUtc()) |> ignore
            m.Commit() |> ignore
            let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
            Assert.Throws<InvalidDataException>(fun () -> v.CatchUp() |> ignore) |> ignore
            Assert.Equal(uint64 texts.Length, v.Covered)
            Assert.Throws<InvalidDataException>(fun () -> v.Tokens(uint64 texts.Length + 1UL) |> ignore) |> ignore
        finally
            close m
    finally
        Directory.Delete(root, true)

[<Fact>]
let ``closing a mind stops a running catch-up at its next record`` () =
    let root = tempRoot ()
    try
        let total = 3000
        let m = openMind root "long"
        for i in 0 .. total - 1 do say m i (String.replicate 20 $"palavra %d{i} ")
        m.Commit() |> ignore
        let v = openView m sentencePiece.Value sentencePieceFingerprint.Value
        let running = Threading.Tasks.Task.Run(fun () -> v.CatchUp())
        Threading.Thread.Sleep 20
        close m
        // It ends without error, having committed what it did (all of it, if it was quick).
        let covered = running.Result
        Assert.True(covered <= uint64 total)
        let m = openMind root "long"
        try
            let again = openView m sentencePiece.Value sentencePieceFingerprint.Value
            Assert.Equal(covered, again.Covered)
            Assert.Equal(uint64 total, again.CatchUp())
            Assert.Equal<int[]>(sentencePiece.Value.Encode (m.Episode(uint64 total)).Text, again.Tokens(uint64 total))
        finally
            close m
    finally
        Directory.Delete(root, true)
