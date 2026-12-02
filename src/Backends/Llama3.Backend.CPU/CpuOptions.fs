namespace Llama3.Backend.Cpu

open Llama3.Simd

type CpuOptions =
    { /// Worker threads for matrix-vector products (0 = physical cores, see CpuTopology).
      Threads: int
      /// Quantize activations to int8 for Q8_0/Q4_K/Q6_K weights (llama.cpp-style integer dot
      /// products). Disable for bit-closer parity with float reference implementations.
      QuantizedActivations: bool
      /// Kernel implementation; None = measured per format on this machine (see <see cref="Autotune"/>).
      Isa: CpuIsa option
      /// With quantized activations, the elements kept in float (see <see cref="OutlierPolicy"/>).
      Outliers: OutlierPolicy }

    static member Default = { Threads = 0; QuantizedActivations = true; Isa = None; Outliers = OutlierPolicy.Default }
