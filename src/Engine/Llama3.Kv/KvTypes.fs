namespace Llama3.Kv

/// Sizes of the KV manager. Derived from the device by the caller (blocks that fit after weights
/// and workspaces); nothing here assumes a machine.
type KvConfig =
    { /// Tokens per block (a power of two).
      BlockSize: int
      /// Blocks in the device pool.
      Blocks: int
      /// Blocks sessions may pin between their requests (the session budget), counted once each
      /// however many sessions or live sequences share them.
      SessionBudgetBlocks: int
      /// Recurrent state slots (0 for attention-only models).
      StateSlots: int
      /// The most checkpoints a sequence keeps (and plans in one step) of its recurrent state. Below
      /// it the retention keeps one per power of two of distance (at most log2 of the computed
      /// blocks + 1); at it the oldest go first.
      CheckpointsPerSequence: int }

    member c.Validate() =
        if c.BlockSize <= 0 || c.BlockSize &&& (c.BlockSize - 1) <> 0 then
            invalidArg "BlockSize" $"Block size must be a positive power of two, got %d{c.BlockSize}"
        if c.Blocks <= 0 then invalidArg "Blocks" "The pool needs at least one block"
        if c.SessionBudgetBlocks < 0 || c.SessionBudgetBlocks > c.Blocks then
            invalidArg "SessionBudgetBlocks" $"Session budget must be within [0, %d{c.Blocks}]"
        if c.StateSlots < 0 then invalidArg "StateSlots" "State slots cannot be negative"
        if c.StateSlots > 0 && c.CheckpointsPerSequence < 1 then
            invalidArg "CheckpointsPerSequence" "Recurrent models need at least one checkpoint per sequence"
        c

/// A request's view of the KV it needs.
type OpenRequest =
    { Tokens: int[]
      /// One entry per token.
      Provenance: Provenance[]
      /// Prefix-cache namespace of the blocks from the one containing <see cref="SaltOffset"/>
      /// onwards (0 = shared with everyone).
      Salt: uint64
      SaltOffset: int
      ExtraKey: uint64
      /// Continue this session's parked sequence, and park under it afterwards.
      Session: string voption
      /// Lower is more urgent.
      Priority: int }

/// Device copy of a whole block (copy-on-write). Apply in the order given, before the step that
/// writes into <c>Destination</c>.
[<Struct>]
type BlockCopy = { Source: int; Destination: int }

/// Device copy of a recurrent state slot; <c>Source = -1</c> resets <c>Destination</c> to the
/// initial state. Apply in the order given, before the next step.
[<Struct>]
type StateCopy = { Source: int; Destination: int }

/// Snapshot of the manager's occupancy.
type KvStats =
    { FreeBlocks: int
      ReclaimableBlocks: int
      /// Blocks pinned by sessions (the quantity the session budget bounds).
      ParkedBlocks: int
      HashedBlocks: int
      Sessions: int
      AvailableStateSlots: int }
