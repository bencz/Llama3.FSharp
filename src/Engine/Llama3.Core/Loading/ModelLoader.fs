namespace Llama3.Core

open System
open System.IO
open System.Collections.Generic
open System.Threading
open System.Threading.Tasks

module ModelLoader =

    // ------------------------------------------------------------------------------------------
    // llama2.c checkpoint (stories15M.bin & co.), the format consumed by llama3.cu.
    // ------------------------------------------------------------------------------------------

    /// Raises IOException when a model file no longer has the stamp it had before it was read: the
    /// loaded content would not be what the file now holds.
    let ensureUnchanged (paths: string[]) (stamps: FileStamp[]) =
        Array.iter2 (fun (p: string) (s: FileStamp) ->
            if FileStamp.Of p <> s then raise (IOException $"'%s{p}' changed while the model was loaded")) paths stamps

    /// Reads a llama2.c checkpoint: 7 int32 header followed by float32 tensors grouped by kind.
    /// The expected file size is derived from the header and checked before any weight is read.
    let loadLlama2C (checkpointPath: string) (tokenizerPath: string) : LoadedModel =
        if not (File.Exists tokenizerPath) then
            raise (FileNotFoundException($"Tokenizer for llama2.c checkpoint not found: %s{tokenizerPath}", tokenizerPath))
        let stamps = [| FileStamp.Of checkpointPath; FileStamp.Of tokenizerPath |]
        let tokenizerBytes = File.ReadAllBytes tokenizerPath
        use stream = new FileStream(checkpointPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 <<< 20)
        use r = new BinaryReader(stream)
        if stream.Length < 28L then raise (InvalidDataException $"'%s{checkpointPath}' is too small to be a llama2.c checkpoint")
        let dim = r.ReadInt32()
        let hidden = r.ReadInt32()
        let nLayers = r.ReadInt32()
        let nHeads = r.ReadInt32()
        let nKvHeads = r.ReadInt32()
        let vocabRaw = r.ReadInt32()
        let seqLen = r.ReadInt32()
        if dim <= 0 || hidden <= 0 || nLayers <= 0 || nHeads <= 0 || nKvHeads <= 0 || vocabRaw = 0 || vocabRaw = Int32.MinValue || seqLen <= 0 || dim % nHeads <> 0
           || nKvHeads > nHeads || nHeads % nKvHeads <> 0 then
            raise (InvalidDataException $"'%s{checkpointPath}' is not a llama2.c checkpoint (implausible header)")
        // Negative vocab size signals an untied classifier.
        let shared = vocabRaw > 0
        let vocab = abs vocabRaw
        let headDim = dim / nHeads
        let kvDim = nKvHeads * headDim
        // In checked arithmetic: a header whose sizes overflow 64 bits is no checkpoint of a file.
        let floats =
            try
                let mul (a: int64) (b: int64) = Checked.(*) a b
                let add (a: int64) (b: int64) = Checked.(+) a b
                let d = int64 dim
                let perLayer = add (add (add (2L * d) (mul (2L * d) d)) (mul (2L * d) (int64 kvDim))) (mul (3L * d) (int64 hidden))
                let classifier = if shared then 0L else mul (int64 vocab) d
                let total = add (add (add (add (mul (int64 vocab) d) (mul (int64 nLayers) perLayer)) d) (mul (int64 seqLen) (int64 headDim))) classifier
                add 28L (mul total 4L) |> ignore
                total
            with :? OverflowException -> raise (InvalidDataException $"'%s{checkpointPath}' is not a llama2.c checkpoint (sizes overflow)")
        if 28L + floats * 4L <> stream.Length then
            raise (InvalidDataException $"'%s{checkpointPath}' has %d{stream.Length} bytes; its header implies %d{28L + floats * 4L}")
        let config =
            { Architecture = Llama2C
              Dim = dim
              HiddenDim = hidden
              NumLayers = nLayers
              NumHeads = nHeads
              NumKvHeads = nKvHeads
              HeadDim = headDim
              VocabSize = vocab
              ContextLength = seqLen
              RopeTheta = 10000.0f
              RopeScaling = RopeScaling.None
              RopeMode = Interleaved
              NormEps = 1e-5f
              Moe = None
              Inkling = None }.Validate()

        let read (name: string) (cols: int) (rows: int) =
            let bytes = int64 cols * int64 rows * 4L
            if bytes > int64 Array.MaxLength then raise (NotSupportedException $"Tensor '%s{name}' exceeds the 2 GiB host tensor limit")
            let data = r.ReadBytes(int bytes)
            if int64 data.Length <> bytes then raise (EndOfStreamException $"Checkpoint truncated at '%s{name}'")
            let shape = if rows = 1 then [| int64 cols |] else [| int64 cols; int64 rows |]
            HostTensor(name, GgmlType.F32, shape, data)

        let perLayer (kind: string) (cols: int) (rows: int) =
            Array.init nLayers (fun l -> read $"blk.%d{l}.%s{kind}" cols rows)

        let embedding = read "token_embd.weight" dim vocab
        let attnNorm = perLayer "attn_norm.weight" dim 1
        let wq = perLayer "attn_q.weight" dim (nHeads * headDim)
        let wk = perLayer "attn_k.weight" dim kvDim
        let wv = perLayer "attn_v.weight" dim kvDim
        let wo = perLayer "attn_output.weight" (nHeads * headDim) dim
        let ffnNorm = perLayer "ffn_norm.weight" dim 1
        let w1 = perLayer "ffn_gate.weight" dim hidden
        let w2 = perLayer "ffn_down.weight" hidden dim
        let w3 = perLayer "ffn_up.weight" dim hidden
        let outputNorm = read "output_norm.weight" dim 1
        // Legacy freq_cis_real / freq_cis_imag tables (RoPE is computed on the fly).
        stream.Seek(int64 seqLen * int64 headDim * 4L, SeekOrigin.Current) |> ignore
        let output = if shared then embedding else read "output.weight" dim vocab

        let layers =
            Array.init nLayers (fun l ->
                { Attention =
                    { Norm = attnNorm.[l]
                      Wq = wq.[l]
                      Wk = wk.[l]
                      Wv = wv.[l]
                      Wo = wo.[l]
                      Bq = None
                      Bk = None
                      Bv = None
                      QNorm = None
                      KNorm = None }
                  Ffn = { Norm = ffnNorm.[l]; Block = Dense { Gate = w1.[l]; Up = w3.[l]; Down = w2.[l] } } })

        let model =
            ModelValidation.model
                { Config = config
                  TokenEmbedding = embedding
                  Layers = layers
                  OutputNorm = outputNorm
                  Output = output
                  RopeFreqFactors = None
                  Inkling = None }
        { Name = Path.GetFileNameWithoutExtension checkpointPath
          SourcePath = checkpointPath
          SourceFiles = [| Path.GetFullPath checkpointPath; Path.GetFullPath tokenizerPath |]
          SourceStamps = (ensureUnchanged [| checkpointPath; tokenizerPath |] stamps; stamps)
          Model = model
          Tokenizer = SentencePieceTokenizer.Parse(tokenizerBytes, vocab)
          TokenizerFingerprint = Fingerprint.ofLlama2cTokenizer (ReadOnlySpan tokenizerBytes) vocab
          Protocol = None
          ProtocolError = None
          AddBos = true
          AddEos = false
          Pooling = NoPooling
          // llama3.cu stops when the model emits BOS (=1), which delimits stories.
          StopTokens = Set.singleton 1
          Sampling = SamplingSettings.Default
          SamplingIgnored = []
          Resources = [] }

    // ------------------------------------------------------------------------------------------
    // GGUF (the configuration it describes is read by GgufConfig)
    // ------------------------------------------------------------------------------------------

    /// All files of a (possibly split) GGUF model, in split order, with each file's stamp taken
    /// before the file is opened.
    let splitFilesStamped (path: string) : struct (GgufFile[] * FileStamp[]) =
        let firstStamp = FileStamp.Of path
        let first = GgufFile.Open path
        match first.TryGetInt "split.count" with
        | Some count when count > 1L ->
            let m = Text.RegularExpressions.Regex.Match(Path.GetFileName path, @"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
            if not m.Success || int m.Groups.[2].Value <> 1 then
                raise (InvalidDataException $"'%s{path}' is split in %d{count} files: open the first one (<prefix>-00001-of-%05d{count}.gguf)")
            let dir = Path.GetDirectoryName(Path.GetFullPath path)
            let stamps = Array.zeroCreate<FileStamp> (int count)
            stamps.[0] <- firstStamp
            let files =
                Array.init (int count) (fun i ->
                    if i = 0 then first
                    else
                        let part = Path.Combine(dir, $"%s{m.Groups.[1].Value}-%05d{i + 1}-of-%05d{count}.gguf")
                        if not (File.Exists part) then raise (FileNotFoundException($"Missing GGUF split %d{i + 1}/%d{count}: %s{part}", part))
                        stamps.[i] <- FileStamp.Of part
                        GgufFile.Open part)
            // A tensor in two parts is damage (llama.cpp refuses it too; each file already refuses its
            // own repeated names).
            let names = HashSet<string>(files |> Array.sumBy _.Tensors.Length, StringComparer.Ordinal)
            for f in files do
                for info in f.Tensors do
                    if not (names.Add info.Name) then raise (InvalidDataException $"Tensor '%s{info.Name}' appears in more than one split file")
            struct (files, stamps)
        | _ -> struct ([| first |], [| firstStamp |])

    /// Tensor directory of a model across its splits (types and shapes only; used for planning).
    let tensorDirectory (files: GgufFile[]) (config: ModelConfig) : (GgufTensorInfo * int)[] =
        GgufConfig.tensorNames config
        |> Array.choose (fun name ->
            files |> Array.tryFindIndex (fun f -> (f.TryFindTensor name).IsSome)
            |> Option.map (fun i -> (files.[i].TryFindTensor name).Value, i))

    /// The conversation protocol of a GGUF model: its chat template with the special-token texts
    /// Hugging Face passes to every template (bos_token, eos_token, unk_token, pad_token). Returns
    /// the error instead when the template is present but cannot be parsed or probed.
    let chatProtocol (gguf: GgufFile) (tokenizer: ITokenizer) : ModelProtocol option * string option =
        let tokens = match gguf.TryGet "tokenizer.ggml.tokens" with Some(GStringArray t) -> t | _ -> Array.empty
        let constants =
            [ for name, key in
                  [ "bos_token", "tokenizer.ggml.bos_token_id"
                    "eos_token", "tokenizer.ggml.eos_token_id"
                    "unk_token", "tokenizer.ggml.unknown_token_id"
                    "pad_token", "tokenizer.ggml.padding_token_id" ] do
                  match gguf.TryGetTokenId key with
                  | Some id when id >= 0 && id < tokens.Length -> yield name, tokens.[id]
                  | _ -> () ]
        match gguf.TryGetString "tokenizer.chat_template" with
        | None -> None, None
        | Some source ->
            try Some(ModelProtocol.Create(source, tokenizer, constants)), None
            with :? Jinja.TemplateException as ex -> None, Some ex.Message

    /// Tokens that end generation, from metadata and the chat template only: EOS, the end-of-turn
    /// and end-of-message ids, the padding id when it is a control token, the token that closes
    /// an assistant turn, the tokens that structure turns (a model that opens a new turn has
    /// finished its own), and every control token the chat template never writes (end-of-text
    /// and other markers outside the conversation format). Control tokens the template writes
    /// that are not turn structure (tool-call and channel markers) are output, and so are the
    /// tokens of the reasoning and answer frames and the tool-call delimiters. EOS and the
    /// template's end of turn always stop; a metadata end of turn or of message that is a frame's
    /// token or a tool-call delimiter (an end of message that closes every span of a turn) stops
    /// only when the template has no end of turn of its own.
    let stopTokens (tokenizer: ITokenizer) (metadata: StopMetadata) (protocol: ModelProtocol option) : Set<int> =
        let delimiters =
            match protocol with
            | Some p ->
                [ for f in Option.toList p.Reasoning @ [ p.Answer ] do yield! f.Tokens
                  for d in Option.toList p.ToolCall do
                      yield d.Open
                      yield d.Close ]
            | None -> []
            |> Set.ofList
        let inVocabulary t = t >= 0 && t < tokenizer.VocabSize
        let isControl t = tokenizer.Kind t = TokenKind.Control
        let ownEnd = protocol |> Option.bind (fun p -> p.EndOfTurn)
        let metadataEnds = Option.toList metadata.EndOfTurn @ Option.toList metadata.EndOfMessage
        [ yield! Option.toList tokenizer.EosId
          yield! Option.toList ownEnd
          yield! metadataEnds |> List.filter (fun t -> ownEnd.IsNone || not (delimiters.Contains t))
          yield!
              [ yield! metadata.Padding |> Option.filter (fun t -> inVocabulary t && isControl t) |> Option.toList
                match protocol with
                | Some p ->
                    yield! p.Structural
                    for t in 0 .. tokenizer.VocabSize - 1 do
                        if isControl t && not (p.Mentioned.Contains t) then yield t
                | None ->
                    for t in 0 .. tokenizer.VocabSize - 1 do
                        if isControl t then yield t ]
              |> List.filter (fun t -> not (delimiters.Contains t)) ]
        |> List.filter (fun t -> t >= 0 && t < tokenizer.VocabSize)
        |> Set.ofList

    /// <paramref name="convert"/> applied to a loaded tensor, keeping <paramref name="resources"/>
    /// exact: an original in unmanaged memory (NativeStorage) is freed as soon as it is converted,
    /// a result in unmanaged memory joins them.
    let internal converted (resources: List<IDisposable>) (convert: HostTensor -> HostTensor) (t: HostTensor) =
        let r = convert t
        if not (obj.ReferenceEquals(r, t)) then
            match t.Storage with
            | :? NativeStorage as n ->
                resources.Remove n |> ignore
                TensorStorages.release n
            | _ -> ()
            match r.Storage with
            | :? NativeStorage as n -> resources.Add n
            | _ -> ()
        r

    /// The tensors of <paramref name="directory"/> (each with the index of its file in
    /// <paramref name="files"/>; every name once, as splitFilesStamped ensures), by name: mapped
    /// from the files (populated, or prefetched) when <paramref name="options"/> map them, else read
    /// into memory with at most Concurrency reads in flight. The mappings it makes are added to
    /// <paramref name="resources"/>, which the caller releases with the model (or on failure).
    let internal readTensors
        (files: GgufFile[]) (directory: (GgufTensorInfo * int)[]) (options: LoadOptions) (cancellation: CancellationToken)
        (resources: List<IDisposable>) : Dictionary<string, HostTensor> =
        if options.UseMmap then
            let mapped = files |> Array.map (fun f -> let m = new MappedFile(f.Path) in resources.Add m; m)
            for m in mapped do
                if options.Populate then m.Populate options.Concurrency else m.Prefetch(0L, m.Length)
            directory
            |> Array.map (fun (info, file) ->
                KeyValuePair(info.Name, HostTensor(info.Name, info.Type, info.Shape, MappedStorage(mapped.[file], info.FileOffset, info.SizeInBytes))))
            |> Dictionary
        else
            let handles =
                files |> Array.map (fun f ->
                    let h = File.OpenHandle(f.Path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess ||| FileOptions.Asynchronous)
                    resources.Add h
                    h)
            // A payload in unmanaged memory joins the resources as soon as its read completes, so a
            // load that fails after it frees it with the rest.
            let own (t: HostTensor) =
                match t.Storage with
                | :? NativeStorage as n -> lock resources (fun () -> resources.Add n)
                | _ -> ()
                t
            // FSharp.Core 11 Task.parallelLimit: bounded reads in flight, no blocked threads,
            // input order preserved, siblings cancelled on the first failure.
            let tensors =
                directory
                |> Seq.map (fun (info, file) -> fun (token: CancellationToken) ->
                    backgroundTask {
                        let! t = files.[file].ReadTensorAsync(handles.[file], info, token)
                        return own t
                    })
                |> Task.parallelLimit (max 1 options.Concurrency) cancellation
                |> fun t -> t.GetAwaiter().GetResult()
            // Handles are only needed while reading.
            for h in handles do
                h.Dispose()
                resources.Remove h |> ignore
            tensors |> Array.map (fun t -> KeyValuePair(t.Name, t)) |> Dictionary

    /// Loads a GGUF model (single or split). With mmap every tensor is a view of its file, populated
    /// or prefetched as <paramref name="options"/> say; otherwise payloads are read with bounded
    /// concurrency through asynchronous positional I/O (readTensors).
    let loadGguf (path: string) (options: LoadOptions) (cancellation: CancellationToken) : LoadedModel =
        let struct (files, stamps) = splitFilesStamped path
        let gguf = files.[0]
        let config = GgufConfig.configOf gguf
        // The tokenizer is validated before any weight is touched.
        let tokenizer = BpeTokenizer.FromGguf gguf
        let itok = tokenizer :> ITokenizer
        if itok.VocabSize < config.VocabSize then
            raise (InvalidDataException $"Tokenizer has %d{itok.VocabSize} tokens but the model emits %d{config.VocabSize} logits")
        // Inkling's logits are its unpadded vocabulary: a tokenizer of another size is not its own.
        if config.Architecture = Inkling2 && itok.VocabSize <> config.VocabSize then
            raise (InvalidDataException $"Tokenizer has %d{itok.VocabSize} tokens for an unpadded vocabulary of %d{config.VocabSize}")
        // Every tensor of the file is one the model uses: a bias or a correction the forward pass
        // does not apply would otherwise be dropped silently.
        let known = HashSet<string>(GgufConfig.tensorNames config, StringComparer.Ordinal)
        let unknown = files |> Seq.collect _.Tensors |> Seq.map _.Name |> Seq.filter (known.Contains >> not) |> Seq.truncate 8 |> List.ofSeq
        if not unknown.IsEmpty then
            raise (InvalidDataException $"""%A{config.Architecture} has no use for tensor(s) %s{String.Join(", ", unknown)}""")
        let directory = tensorDirectory files config
        let resources = List<IDisposable>()
        try
            let loaded = readTensors files directory options cancellation resources

            /// Takes a tensor out of the loaded set, so converted originals become garbage immediately.
            let take name =
                match loaded.TryGetValue name with
                | true, t ->
                    loaded.Remove name |> ignore
                    Some t
                | _ -> None
            let tensor name = take name |> Option.defaultWith (fun () -> raise (InvalidDataException $"Tensor '%s{name}' missing"))
            let computeFormat = converted resources TensorConversion.toComputeFormat
            let singleVector = converted resources TensorConversion.toSingleVector
            let matrix name = computeFormat (tensor name)
            let vector name = singleVector (tensor name)
            let optVector name = take name |> Option.map singleVector

            let inkling =
                if config.Architecture <> Inkling2 then None
                else
                    let opt name = take name |> Option.map singleVector
                    Some
                        { TokenNorm = vector "token_embd_norm.weight"
                          OutputQuery = vector "output_res_query.weight"
                          Layers =
                            Array.init config.NumLayers (fun l ->
                                let n (s: string) = $"blk.%d{l}.%s{s}"
                                let loop =
                                    match take (n "loop_msg_query.weight") with
                                    | None -> None
                                    | Some q ->
                                        let gates (g: string) = [| for c in [ "q"; "k"; "v"; "ffn" ] -> matrix (n $"loop_%s{c}_ctrl_%s{g}.weight") |]
                                        Some
                                            { MessageQuery = singleVector q
                                              Down = gates "down"
                                              Gain = gates "gain"
                                              Forget = gates "forget" }
                                { Norm = opt (n "attn_norm.weight")
                                  QNorm = opt (n "attn_q_inp_norm.weight")
                                  KNorm = opt (n "attn_k_inp_norm.weight")
                                  VNorm = opt (n "attn_v_inp_norm.weight")
                                  Wq = matrix (n "attn_q.weight")
                                  Wk = matrix (n "attn_k.weight")
                                  Wv = matrix (n "attn_v.weight")
                                  Wo = matrix (n "attn_output.weight")
                                  Gate = matrix (n "attn_gate.weight")
                                  QClip = vector (n "attn_q_clip.weight")
                                  Sink = matrix (n "attn_sink_proj.weight")
                                  Relative = matrix (n "attn_rel.weight")
                                  RelativeBias = vector (n "attn_rel_bias.weight")
                                  RelativeClip = vector (n "attn_rel_clip.weight")
                                  KConv = vector (n "attn_k_conv.weight")
                                  VConv = vector (n "attn_v_conv.weight")
                                  AttentionConv = vector (n "attn_post_conv.weight")
                                  FfnConv = vector (n "ffn_post_conv.weight")
                                  KTaps = take (n "attn_k_conv_proj.weight") |> Option.map computeFormat
                                  VTaps = take (n "attn_v_conv_proj.weight") |> Option.map computeFormat
                                  AttentionQuery = opt (n "attn_res_query.weight")
                                  FfnQuery = vector (n "ffn_res_query.weight")
                                  FfnNorm = vector (n "ffn_norm.weight")
                                  Router = matrix (n "ffn_gate_inp.weight")
                                  RouterBias = opt (n "exp_probs_b.bias")
                                  GateUp = matrix (n "ffn_gate_up_exps.weight")
                                  Down = matrix (n "ffn_down_exps.weight")
                                  Loop = loop }) }
            let layers =
                if inkling.IsSome then Array.empty
                else
                Array.init config.NumLayers (fun l ->
                    let n (s: string) = $"blk.%d{l}.%s{s}"
                    let block =
                        match config.Moe with
                        | Some _ ->
                            Moe
                                { Router = matrix (n "ffn_gate_inp.weight")
                                  GateExperts = matrix (n "ffn_gate_exps.weight")
                                  UpExperts = matrix (n "ffn_up_exps.weight")
                                  DownExperts = matrix (n "ffn_down_exps.weight") }
                        | None ->
                            Dense
                                { Gate = matrix (n "ffn_gate.weight")
                                  Up = matrix (n "ffn_up.weight")
                                  Down = matrix (n "ffn_down.weight") }
                    { Attention =
                        { Norm = vector (n "attn_norm.weight")
                          Wq = matrix (n "attn_q.weight")
                          Wk = matrix (n "attn_k.weight")
                          Wv = matrix (n "attn_v.weight")
                          Wo = matrix (n "attn_output.weight")
                          Bq = optVector (n "attn_q.bias")
                          Bk = optVector (n "attn_k.bias")
                          Bv = optVector (n "attn_v.bias")
                          QNorm = optVector (n "attn_q_norm.weight")
                          KNorm = optVector (n "attn_k_norm.weight") }
                      Ffn = { Norm = vector (n "ffn_norm.weight"); Block = block } })

            let rawEmbedding = tensor "token_embd.weight"
            let embedding, output =
                match take "output.weight" with
                | Some o -> rawEmbedding, computeFormat o
                | None ->
                    // Tied classifier: the same tensor must be consumable by matvec kernels.
                    let e = computeFormat rawEmbedding
                    e, e
            let model =
                ModelValidation.model
                    { Config = config
                      TokenEmbedding = embedding
                      Layers = layers
                      OutputNorm = vector "output_norm.weight"
                      Output = output
                      RopeFreqFactors = optVector "rope_freqs.weight"
                      Inkling = inkling }

            let protocol, protocolError = chatProtocol gguf itok
            let stopTokens = stopTokens itok (StopMetadata.Of gguf) protocol |> Set.filter (fun t -> t < config.VocabSize)
            let sampling =
                let d = SamplingSettings.Default
                let f key fallback = gguf.TryGetFloat key |> Option.map float32 |> Option.defaultValue fallback
                // Integers past 32 bits are damage; a value of another type is no default (the
                // built-in one stays).
                let i key fallback =
                    match gguf.TryGet key with
                    | Some(GInt _ | GUInt _ as v) -> GgufConfig.narrow key v
                    | _ -> fallback
                { d with
                    Temperature = f "general.sampling.temp" d.Temperature
                    TopK = i "general.sampling.top_k" d.TopK
                    TopP = f "general.sampling.top_p" d.TopP
                    MinP = f "general.sampling.min_p" d.MinP
                    RepetitionPenalty = f "general.sampling.penalty_repeat" d.RepetitionPenalty
                    // llama.cpp's -1 is the whole context.
                    RepetitionWindow = (match i "general.sampling.penalty_last_n" d.RepetitionWindow with -1 -> Int32.MaxValue | n -> n) }
            // An invalid value leaves its field at the generic default (fields are checked one by
            // one), and is reported.
            let sampling, samplingIgnored =
                let d = SamplingSettings.Default
                let problems = sampling.Problems
                let invalid field = problems |> List.exists (fun (f, _) -> f = field)
                { sampling with
                    Temperature = (if invalid "Temperature" then d.Temperature else sampling.Temperature)
                    TopK = (if invalid "TopK" then d.TopK else sampling.TopK)
                    TopP = (if invalid "TopP" then d.TopP else sampling.TopP)
                    MinP = (if invalid "MinP" then d.MinP else sampling.MinP)
                    RepetitionPenalty = (if invalid "RepetitionPenalty" then d.RepetitionPenalty else sampling.RepetitionPenalty)
                    RepetitionWindow = (if invalid "RepetitionWindow" then d.RepetitionWindow else sampling.RepetitionWindow) },
                let key =
                    function
                    | "Temperature" -> "general.sampling.temp"
                    | "TopK" -> "general.sampling.top_k"
                    | "TopP" -> "general.sampling.top_p"
                    | "MinP" -> "general.sampling.min_p"
                    | "RepetitionPenalty" -> "general.sampling.penalty_repeat"
                    | _ -> "general.sampling.penalty_last_n"
                problems |> List.map (fun (field, reason) -> $"%s{key field} (%s{field}) %s{reason}")
            let addBos =
                gguf.TryGetBool "tokenizer.ggml.add_bos_token"
                |> Option.defaultValue (config.Architecture = Llama)

            { Name = gguf.TryGetString "general.name" |> Option.defaultValue (Path.GetFileNameWithoutExtension path)
              SourcePath = path
              SourceFiles = files |> Array.map (fun f -> Path.GetFullPath f.Path)
              SourceStamps = (ensureUnchanged (files |> Array.map (fun f -> f.Path)) stamps; stamps)
              Model = model
              Tokenizer = tokenizer
              TokenizerFingerprint = Fingerprint.ofGgufTokenizer gguf.Metadata
              Protocol = protocol
              ProtocolError = protocolError
              AddBos = addBos && itok.BosId.IsSome
              AddEos = (gguf.TryGetBool "tokenizer.ggml.add_eos_token" |> Option.defaultValue false) && itok.EosId.IsSome
              Pooling =
                  let key = (gguf.TryGetString "general.architecture" |> Option.defaultValue "") + ".pooling_type"
                  match gguf.TryGet key with
                  | Some v -> Pooling.OfGguf(int64 (GgufConfig.narrow key v))
                  | None -> NoPooling
              StopTokens = stopTokens
              Sampling = sampling
              SamplingIgnored = samplingIgnored
              Resources = List.ofSeq resources }
        with _ ->
            for r in resources do r.Dispose()
            reraise ()

    /// True when the file starts with the GGUF magic.
    let isGguf (path: string) =
        use s = File.OpenRead path
        let header = Array.zeroCreate<byte> 4
        s.Read(header, 0, 4) = 4 && header = "GGUF"B

    let private tokenizerFor (path: string) (tokenizerPath: string option) =
        tokenizerPath |> Option.defaultWith (fun () -> Path.Combine(Path.GetDirectoryName(Path.GetFullPath path), "tokenizer.bin"))

    /// Picks the loader from the file content (GGUF magic); anything else must be a llama2.c
    /// checkpoint, whose header and size are validated.
    let load (path: string) (tokenizerPath: string option) (options: LoadOptions) : LoadedModel =
        if not (File.Exists path) then raise (FileNotFoundException($"Model file not found: %s{path}", path))
        if isGguf path then loadGguf path options CancellationToken.None
        else loadLlama2C path (tokenizerFor path tokenizerPath)
