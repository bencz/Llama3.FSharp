namespace Llama3.Runtime

open System
open Llama3.Core

/// Byte requirements of every placeable component of a model for a KV pool of a given size.
type MemoryEstimate =
    { /// Attention weights of each decoder block (device layout).
      AttentionWeights: int64[]
      /// Feed-forward weights of each decoder block (dense FFN or router + all experts).
      FfnWeights: int64[]
      /// Sparse model: FFN parts dominate and are placed independently of attention.
      IsMoe: bool
      /// Keys + values of one layer for every token of the pool (float32, whole blocks).
      KvPerLayer: int64
      /// Keys + values of one layer for one token (float32).
      KvPerToken: int64
      /// Final norm + classifier.
      Output: int64
      /// Activation buffers and step indices of one device workspace for a step of the maximum
      /// size (the classifier output of its sampled rows included).
      Workspace: int64
      /// Token embedding table (always host-resident).
      Embedding: int64 }

    member e.LayerCount = e.AttentionWeights.Length
    member e.LayerWeights(layer: int) = e.AttentionWeights.[layer] + e.FfnWeights.[layer]
    member e.TotalWeights = Array.sum e.AttentionWeights + Array.sum e.FfnWeights + e.Output

/// How an accelerator stores and allocates, for a memory estimate.
type DeviceAccounting =
    { /// Bytes of a tensor in the accelerator's storage layout.
      TensorBytes: HostTensor -> int64
      /// What the accelerator rounds an allocation up to.
      Granularity: int64
      /// Bytes of the tables the accelerator uploads for the model's formats (0: none).
      TableBytes: HostModel -> int64
      /// Whether its products quantize activations (a buffer of int8 rows).
      Int8Rows: bool }

module MemoryManager =

    /// VRAM kept free for the CUDA context, kernel images, allocator slack and other processes:
    /// the explicit setting, else max(256 MiB, 1/64 of the device), since the context and allocator
    /// overhead grow with the device (more SMs, larger page tables).
    let gpuReserveBytes (total: int64) (reserveMB: int option) =
        match reserveMB with
        | Some mb when mb >= 0 -> int64 mb <<< 20
        | Some mb -> raise (ArgumentOutOfRangeException("GpuReserveMB", mb, "must not be negative"))
        | None -> max (256L <<< 20) (total / 64L)

    /// <paramref name="device"/> says how the accelerator stores and allocates (DeviceAccounting);
    /// every allocation counted is padded to its granularity: the resident weights of a layer part
    /// are one packed allocation (WeightPacking.layout), each workspace group one (WorkspaceShapes,
    /// as AllocateMany packs it), the KV pool one with its summaries another;
    /// <paramref name="poolTokens"/> is what the KV pool holds and <paramref name="limits"/> bound
    /// a step (its rows, sampled rows and block-table entries).
    let estimate (device: DeviceAccounting) (model: HostModel) (poolTokens: int) (blockSize: int) (limits: StepLimits) : MemoryEstimate =
        let granularity = device.Granularity
        if granularity <= 0L then invalidArg (nameof device) "An allocation granularity must be positive"
        let padded (bytes: int64) = (bytes + granularity - 1L) / granularity * granularity
        let deviceBytes = device.TensorBytes
        let c = model.Config
        let r = int64 limits.MaxRows
        let size (tensors: HostTensor list) =
            let struct (_, total) = WeightPacking.layout (tensors |> List.distinct |> List.map deviceBytes |> Array.ofList)
            padded total
        let widest =
            [ c.Dim; c.QDim; c.HiddenDim; (match c.Moe with Some m -> m.ExpertHiddenDim | None -> 0) ] |> List.max
        let blocks = int64 (Numerics.divUp poolTokens blockSize)
        /// One allocation of a workspace group (WorkspaceShapes), packed as AllocateMany packs it.
        let group (struct (shapes, lengths): struct (struct (int * int)[] * int[])) =
            let struct (_, total) = WeightPacking.layout (WeightPacking.groupSizes shapes lengths)
            padded total
        let moeScratch =
            match c.Moe with
            | Some m -> group (WorkspaceShapes.moe c m limits)
            | None -> 0L
        { AttentionWeights = model.Layers |> Array.map (fun l -> size l.Attention.Tensors)
          FfnWeights = model.Layers |> Array.map (fun l -> size l.Ffn.Tensors)
          IsMoe = c.Moe.IsSome
          KvPerLayer = 2L * blocks * int64 blockSize * int64 c.KvDim * 4L
          KvPerToken = 2L * int64 c.KvDim * 4L
          Output = size [ model.OutputNorm; model.Output ]
          Workspace =
            group (WorkspaceShapes.activations c limits)
            + group (WorkspaceShapes.classifier c limits)
            + moeScratch
            // The RoPE frequency table: one float64 per pair.
            + padded (8L * int64 (c.HeadDim / 2))
            // The KV pool's allocation and its summaries' (the layers' keys and values are counted
            // unpadded in KvPerLayer).
            + 2L * granularity
            // The int8 activation rows of the widest product input, when its products take them
            // (QuantizedKernels.rowWords: packed int8, scales, outlier masks, block sums).
            + (if device.Int8Rows then padded (4L * r * int64 (Llama3.Backend.Cuda.QuantizedKernels.rowWords widest)) else 0L)
            // The tables the device uploads for the model's formats (the IQ grids).
            + (match device.TableBytes model with 0L -> 0L | bytes -> padded bytes)
          Embedding = model.TokenEmbedding.SizeInBytes }

    /// Usable GPU bytes: free memory minus the reserve, capped by the user limit.
    let gpuBudget (free: int64) (total: int64) (reserveMB: int option) (limitMB: int option) =
        let available = max 0L (free - gpuReserveBytes total reserveMB)
        match limitMB with
        | Some mb -> min available (int64 mb <<< 20)
        | None -> available

    /// The accounting of a plan over <paramref name="gpus"/>: their device layout, the coarsest of
    /// their allocation granularities (every GPU's allocations padded to it), their tables, and
    /// int8 rows when any of them quantizes activations.
    let accountingOf (gpus: IComputeBackend list) : DeviceAccounting =
        { TensorBytes = Llama3.Backend.Cuda.GpuLayout.deviceBytes
          Granularity = gpus |> List.choose (fun b -> b.MemoryInfo |> Option.map (fun m -> m.AllocationGranularity)) |> List.fold max 1L
          TableBytes = Llama3.Backend.Cuda.GpuLayout.tableBytes
          Int8Rows = gpus |> List.exists (function :? Llama3.Backend.Cuda.CudaBackend as c -> c.Int8Activations.IsSome | _ -> false) }

    let formatBytes (bytes: int64) =
        let b = float bytes
        if b >= 1073741824.0 then $"%.2f{b / 1073741824.0} GiB"
        elif b >= 1048576.0 then $"%.1f{b / 1048576.0} MiB"
        elif b >= 1024.0 then $"%.1f{b / 1024.0} KiB"
        else $"%d{bytes} B"

    /// A plan note for each of <paramref name="gpus"/> whose allocation granularity was measured
    /// (its driver cannot report it).
    let granularityNotes (gpus: IComputeBackend list) =
        [ for b in gpus do
              match b with
              | :? Llama3.Backend.Cuda.CudaBackend as c when c.Device.GranularityMeasured ->
                  yield $"%s{c.Device.Name}: the driver does not report its allocation granularity; measured %s{formatBytes c.Device.AllocationGranularity}"
              | _ -> () ]
