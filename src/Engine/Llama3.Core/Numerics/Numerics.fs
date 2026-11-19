namespace Llama3.Core

open System
open System.Buffers.Binary
open System.Runtime.CompilerServices

/// Scalar conversions between the storage formats found in checkpoints and float32.
/// Every routine is branch-light and bit-exact with respect to IEEE 754.
module Numerics =

    /// IEEE 754 binary16 bits to float32, exactly: Llama3.Simd's HalfLanes.scalar (integer rebias,
    /// no subnormal operand), the scalar form of the conversion every vector width uses.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let halfBitsToSingle (h: uint16) : float32 = Llama3.Simd.HalfLanes.scalar h

    /// binary16 -> float32 (halfBitsToSingle).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let halfToSingle (bits: uint16) : float32 = Llama3.Simd.HalfLanes.scalar bits

    /// Reads a little-endian binary16 at <paramref name="offset"/> and widens it.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let readHalf (data: ReadOnlySpan<byte>) (offset: int) : float32 =
        Llama3.Simd.HalfLanes.scalar (BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(offset, 2)))

    /// bfloat16 is the upper half of a float32.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let bfloat16ToSingle (bits: uint16) : float32 =
        BitConverter.UInt32BitsToSingle(uint32 bits <<< 16)

    /// Round-to-nearest-even float32 -> binary16 (used by tests and by the quantizers).
    let singleToHalfBits (value: float32) : uint16 = BitConverter.HalfToUInt16Bits(Half.op_Explicit value)

    /// Integer ceiling division for non-negative operands.
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let divUp (a: int) (b: int) = (a + b - 1) / b

    /// Rounds <paramref name="value"/> up to a multiple of <paramref name="alignment"/> (power of two).
    [<MethodImpl(MethodImplOptions.AggressiveInlining)>]
    let alignUp (value: int64) (alignment: int64) = (value + alignment - 1L) &&& ~~~(alignment - 1L)
