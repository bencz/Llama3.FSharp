namespace Llama3.Mind

open System
open System.Buffers.Binary

/// What a turn showed the model: the episodes rendered before the turn's user episode, as a change
/// to what the previous turn showed (the Shown record before it in the journal; nothing before the
/// first) or, for a rebase, whole, and the clock the chat template read. A rebase restarts the
/// chain: records before it (an invalid one included) do not count. The model's cache after the turn holds exactly
/// the rendering of the shown episodes, the user episode and the reply, so a conversation reopened
/// from this record renders the same tokens and continues where its cache stopped.
type Shown =
    { /// The turn's user episode.
      Turn: uint64
      /// The reply the turn generated (an assistant episode after Turn).
      Reply: uint64
      /// The local time the template's clock reported (strftime_now).
      Clock: DateTime
      /// Added is the whole set shown (Removed is empty), not a change.
      Rebase: bool
      /// Episodes shown that the previous turn did not show, increasing.
      Added: uint64[]
      /// Episodes the previous turn showed that this one did not, increasing.
      Removed: uint64[] }

/// The binary form of a Shown record:
///
/// | offset | size | field |
/// |---|---|---|
/// | 0 | 1 | version (1) |
/// | 1 | 1 | flags: 1 rebase, else 0 |
/// | 2 | 6 | zero |
/// | 8 | 8 | turn (user episode LSN) |
/// | 16 | 8 | reply (assistant episode LSN) |
/// | 24 | 8 | the template clock: DateTime ticks |
/// | 32 | 4 | added count |
/// | 36 | 4 | removed count |
/// | 40 | 8 | zero |
/// | 48 | | added LSNs, then removed LSNs (u64 each) |
///
/// Decoding accepts exactly what encoding produces from a valid Shown: lists strictly increasing,
/// disjoint, every LSN above 0 and below the turn, the reply after the turn, nothing removed by a
/// rebase, sizes adding up to the payload. That the LSNs name episodes of the right speakers is the
/// mind's check.
module internal ShownCodec =

    [<Literal>]
    let Version = 1uy

    [<Literal>]
    let HeaderSize = 48

    let private increasingBelow (limit: uint64) (lsns: ReadOnlySpan<uint64>) =
        let mutable ok = true
        let mutable previous = 0UL
        for lsn in lsns do
            ok <- ok && lsn > previous && lsn < limit
            previous <- lsn
        ok

    /// Whether two increasing lists share an element (a merge, O(a + r)).
    let private intersect (a: ReadOnlySpan<uint64>) (b: ReadOnlySpan<uint64>) =
        let mutable i = 0
        let mutable j = 0
        let mutable found = false
        while not found && i < a.Length && j < b.Length do
            if a.[i] = b.[j] then found <- true
            elif a.[i] < b.[j] then i <- i + 1
            else j <- j + 1
        found

    let private listsProblem (turn: uint64) (reply: uint64) (ticks: int64) (rebase: bool) (added: ReadOnlySpan<uint64>) (removed: ReadOnlySpan<uint64>) =
        if turn = 0UL then ValueSome "the turn is LSN 0"
        elif rebase && removed.Length > 0 then ValueSome "a rebase removes nothing"
        elif reply <= turn then ValueSome "the reply does not follow the turn"
        elif ticks < 0L || ticks > DateTime.MaxValue.Ticks then ValueSome "the clock is out of range"
        elif not (increasingBelow turn added) then ValueSome "added episodes are not increasing LSNs before the turn"
        elif not (increasingBelow turn removed) then ValueSome "removed episodes are not increasing LSNs before the turn"
        elif intersect added removed then ValueSome "an episode is both added and removed"
        else ValueNone

    /// Why <paramref name="shown"/> cannot be stored, if it cannot.
    let problem (shown: Shown) =
        if shown.Added.Length > Int32.MaxValue / 16 || shown.Removed.Length > Int32.MaxValue / 16 then ValueSome "too many episodes"
        else listsProblem shown.Turn shown.Reply shown.Clock.Ticks shown.Rebase (ReadOnlySpan shown.Added) (ReadOnlySpan shown.Removed)

    let encodedSize (shown: Shown) = HeaderSize + 8 * (shown.Added.Length + shown.Removed.Length)

    /// Writes <paramref name="shown"/> into <paramref name="dest"/>, exactly encodedSize bytes.
    let encode (dest: Span<byte>) (shown: Shown) =
        dest.Slice(0, HeaderSize).Clear()
        dest.[0] <- Version
        dest.[1] <- (if shown.Rebase then 1uy else 0uy)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 8, shown.Turn)
        BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice 16, shown.Reply)
        BinaryPrimitives.WriteInt64LittleEndian(dest.Slice 24, shown.Clock.Ticks)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 32, shown.Added.Length)
        BinaryPrimitives.WriteInt32LittleEndian(dest.Slice 36, shown.Removed.Length)
        let mutable at = HeaderSize
        for list in [| shown.Added; shown.Removed |] do
            for lsn in list do
                BinaryPrimitives.WriteUInt64LittleEndian(dest.Slice at, lsn)
                at <- at + 8

    let private lsnsAt (src: ReadOnlySpan<byte>) (count: int) =
        let lsns = Array.zeroCreate<uint64> count
        for i in 0 .. count - 1 do lsns.[i] <- BinaryPrimitives.ReadUInt64LittleEndian(src.Slice(8 * i))
        lsns

    /// The Shown in <paramref name="src"/>, or why the payload is not one.
    let decode (src: ReadOnlySpan<byte>) : Result<Shown, string> =
        if src.Length < HeaderSize then Error "the payload is shorter than a Shown header"
        elif src.[0] <> Version then Error $"unknown Shown version %d{src.[0]}"
        elif src.[1] > 1uy || src.Slice(2, 6).IndexOfAnyExcept(0uy) >= 0 || src.Slice(40, 8).IndexOfAnyExcept(0uy) >= 0 then
            Error "reserved bytes are not zero"
        else
            let added = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 32)
            let removed = BinaryPrimitives.ReadInt32LittleEndian(src.Slice 36)
            if added < 0 || removed < 0 || int64 HeaderSize + 8L * (int64 added + int64 removed) <> int64 src.Length then
                Error "the sizes do not add up to the payload"
            else
                let shown =
                    { Turn = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 8)
                      Reply = BinaryPrimitives.ReadUInt64LittleEndian(src.Slice 16)
                      Clock = DateTime(min (max 0L (BinaryPrimitives.ReadInt64LittleEndian(src.Slice 24))) DateTime.MaxValue.Ticks)
                      Rebase = (src.[1] = 1uy)
                      Added = lsnsAt (src.Slice HeaderSize) added
                      Removed = lsnsAt (src.Slice(HeaderSize + 8 * added)) removed }
                let ticks = BinaryPrimitives.ReadInt64LittleEndian(src.Slice 24)
                match listsProblem shown.Turn shown.Reply ticks shown.Rebase (ReadOnlySpan shown.Added) (ReadOnlySpan shown.Removed) with
                | ValueSome reason -> Error reason
                | ValueNone -> Ok shown
