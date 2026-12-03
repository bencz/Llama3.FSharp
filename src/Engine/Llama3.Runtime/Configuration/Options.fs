namespace Llama3

open System
open System.Buffers.Binary
open System.IO.Hashing
open Llama3.Backend.Cpu
open Llama3.Simd

/// The identity of the values an engine computes for a model and an input, beyond the model's
/// content: caches of computed values (a conversation's keys and values, a view's embeddings) are
/// keyed by it, so values computed another way are never mixed with them. It keys the engine's
/// approximation choices (int8 activations, their outlier policy, the implementation version);
/// rounding-order differences between ISA families and between devices are not keyed (caches stay
/// portable across machines and plans, close but not bit-identical there), and the thread count and
/// the step size give the same bits.
[<RequireQualifiedAccess>]
module EngineNumerics =

    /// The version of the engine's numerics: raised by every change that alters a value the engine
    /// computes for the same model, input, ISA family and device (a kernel, RoPE, attention, a
    /// quantization, an accumulation order), so caches of the old values are no longer taken.
    [<Literal>]
    let Version = 6

    /// The key of an engine whose CPU computes with int8 activations under policy
    /// <paramref name="cpu"/> and whose GPUs under <paramref name="gpu"/> (ValueNone: float
    /// activations, or no product of a weight taking int8 activations on that device). An engine
    /// without GPU int8 hashes the 16 bytes it always did; GPU int8 appends its own flag and policy.
    let key (cpu: OutlierPolicy voption) (gpu: OutlierPolicy voption) : uint64 =
        let bytes = Array.zeroCreate<byte> (if gpu.IsSome then 24 else 16)
        BinaryPrimitives.WriteInt32LittleEndian(Span(bytes, 0, 4), Version)
        match cpu with
        | ValueSome policy ->
            bytes.[4] <- 1uy
            BinaryPrimitives.WriteSingleLittleEndian(Span(bytes, 8, 4), policy.Ratio)
            BinaryPrimitives.WriteSingleLittleEndian(Span(bytes, 12, 4), policy.Dominance)
        | ValueNone -> ()
        match gpu with
        | ValueSome policy ->
            bytes.[5] <- 1uy
            BinaryPrimitives.WriteSingleLittleEndian(Span(bytes, 16, 4), policy.Ratio)
            BinaryPrimitives.WriteSingleLittleEndian(Span(bytes, 20, 4), policy.Dominance)
        | ValueNone -> ()
        XxHash64.HashToUInt64(ReadOnlySpan bytes)

/// Where inference runs.
type ExecutionMode =
    /// Everything on the CPU; no GPU is touched.
    | CpuOnly
    /// Every layer computes on the GPU. Weights that do not fit in VRAM are streamed from pinned
    /// host memory (offloading) instead of falling back to the CPU.
    | GpuOnly
    /// Layers are split between GPU and CPU according to the memory budget (default).
    | Hybrid

/// A compute device.
type Device =
    | CPU
    | CUDA of deviceId: int

/// What Hybrid does with layers that do not fit in the GPU budget.
type OffloadStrategy =
    /// Run them on the CPU (activations cross PCIe once per token).
    | CpuCompute
    /// Run them on the GPU, paging their weights in from pinned RAM every token.
    | StreamWeights

/// Where the KV cache of GPU layers lives.
type KvCachePlacement =
    /// Next to the layer's compute (fastest).
    | WithCompute
    /// Always in host RAM; attention of GPU layers runs on the CPU (saves VRAM for weights).
    | HostMemory

type ModelOptions =
    { ExecutionMode: ExecutionMode
      /// Devices to use. Empty = every CUDA device of the machine; listing only <c>CPU</c> is
      /// equivalent to CpuOnly. Layers are pipelined across the listed GPUs in order.
      Devices: Device list
      /// When the requested GPU is missing or too small, run on the CPU instead of failing.
      UseCpuFallback: bool
      /// Upper bound on VRAM used per GPU for weights, KV cache and buffers.
      GpuMemoryLimitMB: int option
      /// VRAM left free per GPU for the CUDA context, kernel images and other processes
      /// (None = max(256 MiB, 1/64 of the device's memory)).
      GpuReserveMB: int option
      /// CPU worker threads (0 = physical cores).
      CpuThreads: int
      /// Hybrid: force this many layers onto the GPU (None = as many as fit).
      GpuLayers: int option
      Offload: OffloadStrategy
      KvCache: KvCachePlacement
      /// Positions one sequence may reach (None = min(model context, 4096)).
      ContextLength: int option
      /// Tokens the KV pool holds for every sequence together, at least ContextLength (None =
      /// derived from memory: what the budget of the GPUs that hold keys and values leaves after
      /// the plan, at least one context; one context when some layer keeps them in host memory).
      KvPoolTokens: int option
      /// Recurrent state slots of a model with recurrent state (Inkling 2's convolution histories):
      /// each sequence holds one for its live state and one per checkpoint it keeps (None = one per
      /// block of the KV pool; a slot's memory is taken when it is first written).
      StateSlots: int option
      /// Tokens per KV block (a power of two).
      KvBlockSize: int
      /// Rows of a forward step, shared by the sequences decoding (one each) and chunks of prompts
      /// (the CPU reads each weight row once per step, not once per row).
      StepTokens: int
      /// Rows of a step whose logits are taken (a sequence decoding, a prompt's last token, a
      /// scored row): what sizes the logits buffers and the step's block tables. Above it, prompts
      /// stop one token short and scoring continues in the next step; beyond StepTokens it is
      /// StepTokens.
      StepSequences: int
      /// Recordings kept per run of layer parts a GPU computes with nothing for the host in between
      /// (CUDA graphs: Transformer.RecordingsPerRegion): a step of a shape seen before replays the
      /// run's recording in one launch; 0 launches every kernel of every step.
      DeviceGraphs: int
      /// CPU integer dot products for quantized weights (faster, slightly less precise).
      QuantizedCpuActivations: bool
      /// GPU integer products with int8 activations for the weights that have an integer kernel
      /// (Q8_0, Q4_K, Q6_K), on devices with dp4a (sm_61 and later; others keep the float path), under
      /// ActivationOutliers; false keeps the exact float path.
      QuantizedGpuActivations: bool
      /// With quantized activations (CPU or GPU), the outlier elements kept in float and multiplied
      /// by their weights alone (<see cref="OutlierPolicy"/>; OutlierPolicy.Off disables it).
      ActivationOutliers: OutlierPolicy
      /// CPU kernel implementation; None = autotuned per format on this machine.
      CpuIsa: CpuIsa option
      /// Tokenizer for llama2.c checkpoints (default: tokenizer.bin next to the model).
      TokenizerPath: string option
      /// Map the model file instead of reading it (llama.cpp default): instant start, the page
      /// cache is shared with other processes, no 2 GiB limit per tensor.
      UseMmap: bool
      /// Tensor reads in flight when not mapping (None = one per logical processor).
      LoadConcurrency: int option }

    static member Default =
        { ExecutionMode = Hybrid
          Devices = []
          UseCpuFallback = true
          GpuMemoryLimitMB = None
          GpuReserveMB = None
          CpuThreads = 0
          GpuLayers = None
          Offload = CpuCompute
          KvCache = WithCompute
          ContextLength = None
          KvPoolTokens = None
          StateSlots = None
          KvBlockSize = 16
          StepTokens = 512
          StepSequences = 128
          DeviceGraphs = 32
          QuantizedCpuActivations = true
          QuantizedGpuActivations = true
          ActivationOutliers = OutlierPolicy.Default
          CpuIsa = None
          TokenizerPath = None
          UseMmap = true
          LoadConcurrency = None }
