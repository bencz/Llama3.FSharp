namespace Llama3.Mind

open System
open System.Buffers.Binary
open NodaTime

/// A decision the mind makes about an episode after it was said. Decisions are records of the
/// mind's journal, dated when they were made; episodes themselves are never rewritten.
[<RequireQualifiedAccess; Struct>]
type Decision =
    /// The cortex attended to the episode (what its attention read of it, not that the episode was
    /// shown or reached a turn): deposits <c>amount</c> of pheromone.
    | Touch of target: uint64 * amount: float32
    /// The episode must not enter the cortex's state any more.
    | Suppress of target: uint64
    /// The episode is replaced by episode <c>by</c>: it becomes history, not noise.
    | Supersede of target: uint64 * by: uint64

    /// The episode the decision is about.
    member d.Target =
        match d with
        | Touch(target, _)
        | Suppress target
        | Supersede(target, _) -> target

/// The binary form of a decision in a journal record (the record kind says which decision):
///
/// | offset | size | field |
/// |---|---|---|
/// | 0 | 1 | version (1) |
/// | 1 | 7 | zero |
/// | 8 | 8 | target episode LSN |
/// | 16 | 8 | Unix seconds of the instant it was made (floored) |
/// | 24 | 4 | nanoseconds within that second |
/// | 28 | 4 | Touch: the amount (finite, above 0); otherwise zero |
/// | 32 | 8 | Supersede: the replacing episode's LSN; otherwise zero |
///
/// Decoding accepts exactly what encoding produces.
module internal DecisionCodec =

    [<Literal>]
    let Version = 1uy

    [<Literal>]
    let Size = 40

    let private minSeconds = Instant.MinValue.ToUnixTimeSeconds()
    let private maxSeconds = Instant.MaxValue.ToUnixTimeSeconds()

    /// Why the decision cannot be stored, if it cannot (the episodes it names are checked by the
    /// mind, which knows them).
    let problem (decision: Decision) =
        match decision with
        | Decision.Touch(target, amount) ->
            if target = 0UL then ValueSome "the target is LSN 0"
            elif not (Single.IsFinite amount) || amount <= 0.0f then ValueSome "the amount is not a finite positive number"
            else ValueNone
        | Decision.Suppress target -> if target = 0UL then ValueSome "the target is LSN 0" else ValueNone
        | Decision.Supersede(target, by) ->
            if target = 0UL || by = 0UL then ValueSome "an LSN is 0"
            elif target = by then ValueSome "an episode cannot replace itself"
            else ValueNone

    /// The journal record kind of a decision.
    let kindOf (decision: Decision) =
        match decision with
        | Decision.Touch _ -> MindRecord.Touch
        | Decision.Suppress _ -> MindRecord.Suppress
        | Decision.Supersede _ -> MindRecord.Supersede

    let encode (dest: Span<byte>) (decision: Decision) (at: Instant) =
        let seconds = at.ToUnixTimeSeconds()
        let nanos = (at - Instant.FromUnixTimeSeconds seconds).ToInt64Nanoseconds()
        dest.Slice(0, Size).Clear()
        dest.[0] <- Version
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 8, decision.Target)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 16, seconds)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 24, int nanos)
        match decision with
        | Decision.Touch(_, amount) -> BinaryPrimitives.WriteSingleLittleEndian(dest.Slice 28, amount)
        | Decision.Suppress _ -> ()
        | Decision.Supersede(_, by) -> BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 32, by)

    /// The decision and its instant in a record of <paramref name="kind"/>, or why the payload is
    /// not one. Allocates nothing when the payload is valid.
    let decode (kind: uint32) (src: ReadOnlySpan<byte>) : Result<struct (Decision * Instant), string> =
        if src.Length <> Size then Error "a decision is 40 bytes"
        elif src.[0] <> Version then Error $"unknown decision version %d{src.[0]}"
        elif src.Slice(1, 7).IndexOfAnyExcept(0uy) >= 0 then Error "reserved bytes are not zero"
        else
            let target = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 8)
            let seconds = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 16)
            let nanos = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 24)
            let amountBits = BinaryPrimitives.ReadUInt32LittleEndian(src.Slice 28)
            let by = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 32)
            if seconds < minSeconds || seconds > maxSeconds then Error "the instant is out of range"
            elif nanos < 0 || nanos > 999_999_999 then Error "the nanoseconds are out of range"
            else
                let decision =
                    if kind = MindRecord.Touch && by = 0UL then
                        ValueSome(Decision.Touch(target, BitConverter.UInt32BitsToSingle amountBits))
                    elif kind = MindRecord.Suppress && amountBits = 0u && by = 0UL then ValueSome(Decision.Suppress target)
                    elif kind = MindRecord.Supersede && amountBits = 0u then ValueSome(Decision.Supersede(target, by))
                    else ValueNone
                match decision with
                | ValueNone -> Error "fields that the decision does not use are not zero"
                | ValueSome d ->
                    match problem d with
                    | ValueSome reason -> Error reason
                    | ValueNone -> Ok(struct (d, Instant.FromUnixTimeSeconds(seconds).PlusNanoseconds(int64 nanos)))
