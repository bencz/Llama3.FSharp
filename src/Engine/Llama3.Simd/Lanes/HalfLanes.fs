namespace Llama3.Simd

open System
open System.Numerics
open System.Runtime.Intrinsics

/// IEEE half (in the low 16 bits of each 32-bit lane) to single precision, exactly and branch free,
/// at every vector width, with no subnormal operand (an Intel core without DAZ pays a microcode
/// assist for one): the exponent and mantissa are shifted into place and the exponent rebiased by
/// an integer add; lanes that were infinity or NaN get the rest of the all-ones exponent (keeping a
/// NaN's payload); lanes that were zero or subnormal get the hidden bit and 2^-14 subtracted as a
/// float (both operands normal, the difference exact); masks select between them and the sign is
/// ORed back. Every width computes the same bits as the scalar form.
[<RequireQualifiedAccess>]
module HalfLanes =

    /// The half exponent field shifted into a single's exponent position.
    [<Literal>]
    let ShiftedExponent = 0x0F800000u

    /// (127 - 15) << 23: rebiases a half exponent to a single's.
    [<Literal>]
    let Rebias = 0x38000000u

    /// 2^-14 as float32 bits (the hidden bit of a rebiased subnormal).
    [<Literal>]
    let Magic = 0x38800000u

    let scalar (h: uint16) : float32 =
        let em = (uint32 h &&& 0x7FFFu) <<< 13
        let e = em &&& ShiftedExponent
        let adjusted = em + Rebias
        let bits =
            if e = ShiftedExponent then adjusted + Rebias
            elif e = 0u then BitConverter.SingleToUInt32Bits(BitConverter.UInt32BitsToSingle(adjusted + 0x00800000u) - BitConverter.UInt32BitsToSingle Magic)
            else adjusted
        BitConverter.UInt32BitsToSingle(bits ||| ((uint32 h &&& 0x8000u) <<< 16))

    let inline vector (h: Vector<uint32>) : Vector<float32> =
        let em = Vector.ShiftLeft(h &&& Vector<uint32>(0x7FFFu), 13)
        let e = em &&& Vector<uint32>(ShiftedExponent)
        let adjusted = em + Vector<uint32>(Rebias)
        let normal = adjusted + (Vector.Equals(e, Vector<uint32>(ShiftedExponent)) &&& Vector<uint32>(Rebias))
        let tiny = Vector.AsVectorUInt32(Vector.AsVectorSingle(adjusted + Vector<uint32>(0x00800000u)) - Vector.AsVectorSingle(Vector<uint32>(Magic)))
        let bits = Vector.ConditionalSelect(Vector.Equals(e, Vector<uint32>.Zero), tiny, normal)
        Vector.AsVectorSingle(bits ||| Vector.ShiftLeft(h &&& Vector<uint32>(0x8000u), 16))

    let inline v128 (h: Vector128<uint32>) : Vector128<float32> =
        let em = Vector128.ShiftLeft(h &&& Vector128.Create 0x7FFFu, 13)
        let e = em &&& Vector128.Create ShiftedExponent
        let adjusted = em + Vector128.Create Rebias
        let normal = adjusted + (Vector128.Equals(e, Vector128.Create ShiftedExponent) &&& Vector128.Create Rebias)
        let tiny = Vector128.AsUInt32(Vector128.AsSingle(adjusted + Vector128.Create 0x00800000u) - Vector128.AsSingle(Vector128.Create Magic))
        let bits = Vector128.ConditionalSelect(Vector128.Equals(e, Vector128<uint32>.Zero), tiny, normal)
        Vector128.AsSingle(bits ||| Vector128.ShiftLeft(h &&& Vector128.Create 0x8000u, 16))

    let inline v256 (h: Vector256<uint32>) : Vector256<float32> =
        let em = Vector256.ShiftLeft(h &&& Vector256.Create 0x7FFFu, 13)
        let e = em &&& Vector256.Create ShiftedExponent
        let adjusted = em + Vector256.Create Rebias
        let normal = adjusted + (Vector256.Equals(e, Vector256.Create ShiftedExponent) &&& Vector256.Create Rebias)
        let tiny = Vector256.AsUInt32(Vector256.AsSingle(adjusted + Vector256.Create 0x00800000u) - Vector256.AsSingle(Vector256.Create Magic))
        let bits = Vector256.ConditionalSelect(Vector256.Equals(e, Vector256<uint32>.Zero), tiny, normal)
        Vector256.AsSingle(bits ||| Vector256.ShiftLeft(h &&& Vector256.Create 0x8000u, 16))

    let inline v512 (h: Vector512<uint32>) : Vector512<float32> =
        let em = Vector512.ShiftLeft(h &&& Vector512.Create 0x7FFFu, 13)
        let e = em &&& Vector512.Create ShiftedExponent
        let adjusted = em + Vector512.Create Rebias
        let normal = adjusted + (Vector512.Equals(e, Vector512.Create ShiftedExponent) &&& Vector512.Create Rebias)
        let tiny = Vector512.AsUInt32(Vector512.AsSingle(adjusted + Vector512.Create 0x00800000u) - Vector512.AsSingle(Vector512.Create Magic))
        let bits = Vector512.ConditionalSelect(Vector512.Equals(e, Vector512<uint32>.Zero), tiny, normal)
        Vector512.AsSingle(bits ||| Vector512.ShiftLeft(h &&& Vector512.Create 0x8000u, 16))
