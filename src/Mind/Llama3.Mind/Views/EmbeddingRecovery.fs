namespace Llama3.Mind

open System
open System.Buffers.Binary
open System.Collections.Generic
open System.IO
open Microsoft.Win32.SafeHandles

/// An embedding view's files brought back at opening (EmbeddingView). The headers vouch for the
/// passages and the episode prefix they cover; what they vouch for must be this mind's (an intact
/// record of another mind among the last ones proves the view is not, damage alone does not). A
/// signature file that is not the view's or is shorter than what the header vouches for is
/// rebuilt from the records. Past what is vouched for, whole runs of records of the mind's
/// committed episodes are kept (the log is cut after the last one), each signature written again
/// from its record. An entry is kept when it is intact, names its row's episode and its passages
/// are that row's; past the prefix it must also point at the start of its episode's run. What
/// cannot be used is begun again, empty.
module internal EmbeddingRecovery =

    /// What opening keeps: the passages, the episode prefix, the entries (row, first passage,
    /// count) and each passage's owner row (-1: none).
    [<Struct; NoEquality; NoComparison>]
    type Recovered = { Passages: int; Prefix: int; Entries: struct (int * int * int)[]; Owners: int[] }

    /// The records in <paramref name="file"/> past its header, of <paramref name="size"/> bytes.
    let private available (file: SafeFileHandle) (size: int) =
        int ((max 0L (RandomAccess.GetLength file - int64 EmbeddingCodec.HeaderSize)) / int64 size)

    /// The view's files kept as they can be used, or ValueNone when they cannot.
    let private tryRecover (mind: Mind) (format: EmbeddingFormat) (dim: int) (budget: int)
                           (passageFile: SafeFileHandle) (signatureFile: SafeFileHandle) (episodeFile: SafeFileHandle) =
        let recordSize = EmbeddingCodec.recordSize format dim
        let signatureSize = EmbeddingCodec.signatureSize dim
        let words = EmbeddingCodec.signatureWords dim
        let table = mind.Table
        let header (file: SafeFileHandle) (magic: uint64) = EmbeddingCodec.readHeader file magic format dim budget
        let record = Array.zeroCreate<byte> recordSize
        let sigBytes = Array.zeroCreate<byte> signatureSize
        let scratch = Array.zeroCreate<float32> dim
        let signature = Array.zeroCreate<uint64> words
        // Each episode's tie is computed once.
        let ties = Dictionary<uint64, uint64>()
        let tieOf (lsn: uint64) =
            match ties.TryGetValue lsn with
            | true, t -> t
            | _ ->
                let t = EmbeddingCodec.tieOf mind lsn
                ties.[lsn] <- t
                t
        let readRecord (p: int) = RandomAccess.Read(passageFile, Span record, EmbeddingCodec.offset p recordSize) = recordSize
        let intact () = let struct (ok, _, _) = EmbeddingCodec.check (ReadOnlySpan record) in ok
        /// Passage p's record is intact and names a committed episode of the mind (its LSN, its
        /// payload's tie); the record stays in `record`. Its row, or -1.
        let rowOf (p: int) =
            if not (readRecord p) then -1
            else
                let struct (ok, lsn, tie) = EmbeddingCodec.check (ReadOnlySpan record)
                if not ok || lsn > mind.DurableLsn then -1
                else
                    let row = table.RowOf lsn
                    if row >= 0 && tieOf lsn = tie then row else -1
        /// Writes passage p's signature record from its record (in `record`) and row.
        let writeSignature (p: int) (row: int) =
            EmbeddingCodec.storedSignature format dim (ReadOnlySpan record) scratch (Span signature)
            let struct (_, _, part, parts) = EmbeddingCodec.spanOf (ReadOnlySpan record)
            EmbeddingCodec.signatureRecord (ReadOnlySpan signature) row part parts sigBytes
            RandomAccess.Write(signatureFile, ReadOnlySpan sigBytes, EmbeddingCodec.offset p signatureSize)
        let entryAt (row: int) (into: byte[]) =
            RandomAccess.Read(episodeFile, Span into, EmbeddingCodec.offset row EmbeddingCodec.EntrySize) = EmbeddingCodec.EntrySize
            && (let struct (ok, _, _, _) = EmbeddingCodec.readEntry (ReadOnlySpan into) in ok)
        match header passageFile EmbeddingCodec.PassageMagic, header episodeFile EmbeddingCodec.EpisodeMagic with
        | ValueSome claimedCount, ValueSome claimedPrefix
            when claimedCount >= 0L && claimedCount <= int64 Int32.MaxValue && claimedPrefix >= 0L && claimedPrefix <= int64 table.Count ->
            let present = available passageFile recordSize
            // A log shorter than its header (the device lost its end) keeps what is left.
            let short = claimedCount > int64 present
            let vouched = int (min claimedCount (int64 present))
            let claimedPrefix = int claimedPrefix
            // What the headers vouch for must be this mind's: the last intact passage record and
            // the last intact entry among the last ones they vouch for (an intact record of another
            // mind proves the view is not this one's; damage alone does not).
            let foreignPassage =
                let mutable p = vouched - 1
                let mutable verdict = ValueNone
                while verdict.IsNone && p >= 0 && p >= vouched - 16 do
                    if readRecord p && intact () then verdict <- ValueSome(rowOf p < 0)
                    p <- p - 1
                match verdict with
                | ValueSome v -> v
                | ValueNone -> vouched > 0
            let foreignEntry =
                let e = Array.zeroCreate<byte> EmbeddingCodec.EntrySize
                let mutable row = claimedPrefix - 1
                let mutable verdict = ValueNone
                while verdict.IsNone && row >= 0 && row >= claimedPrefix - 16 do
                    if entryAt row e then verdict <- ValueSome(BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan e) <> (table.State row).Lsn)
                    row <- row - 1
                match verdict with
                | ValueSome v -> v
                | ValueNone -> claimedPrefix > 0
            if foreignPassage || foreignEntry then ValueNone
            else
            // The signature file: rebuilt from the records when it is not the view's or is shorter
            // than what the header vouches for.
            let rebuild = (header signatureFile EmbeddingCodec.SignatureMagic).IsNone || available signatureFile signatureSize < vouched
            if rebuild then
                // Not the view's while it is rebuilt: a crash on the way rebuilds it again.
                RandomAccess.Write(signatureFile, ReadOnlySpan(Array.zeroCreate<byte> EmbeddingCodec.HeaderSize), 0L)
                RandomAccess.FlushToDisk signatureFile
                RandomAccess.SetLength(signatureFile, EmbeddingCodec.offset present signatureSize)
                for p in 0 .. vouched - 1 do
                    let row = rowOf p
                    if readRecord p then writeSignature p row
            // Trusted: the passages vouched for, back to the start of the last run that still has a
            // record of the mind when the log was cut short.
            let trusted =
                if not short then vouched
                else
                    let mutable last = vouched - 1
                    while last >= 0 && rowOf last < 0 do last <- last - 1
                    if last < 0 then 0 else (let struct (_, _, part, _) = EmbeddingCodec.spanOf (ReadOnlySpan record) in max 0 (last - part))
            // Past it: whole runs of records of the mind's episodes (part 0 .. parts - 1 of one
            // episode in a row), each signature written again from its record.
            let mutable kept = trusted
            let mutable p = trusted
            let mutable going = true
            while going && p < present do
                let row = rowOf p
                // The run's first record must be part 0: the loop below checks every part from
                // k = 0, so a first record of another part ends the scan there.
                let struct (_, _, _, parts) = EmbeddingCodec.spanOf (ReadOnlySpan record)
                if row < 0 || parts < 1 || int64 p + int64 parts > int64 present then going <- false
                else
                    let lsn = (table.State row).Lsn
                    let mutable whole = true
                    for k in 0 .. parts - 1 do
                        if whole then
                            whole <- rowOf (p + k) = row
                                     && (let struct (_, _, part', parts') = EmbeddingCodec.spanOf (ReadOnlySpan record) in part' = k && parts' = parts)
                                     && BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan record) = lsn
                            // The signature record of a passage past the header is written again
                            // from its record (the two files' tails are not ordered).
                            if whole then writeSignature (p + k) row
                    if whole then
                        p <- p + parts
                        kept <- p
                    else going <- false
            // The passages' owners, from their signature records.
            let owners = Array.zeroCreate<int> kept
            do
                let batch = 4096
                let bytes = Array.zeroCreate<byte> (batch * signatureSize)
                let mutable first = 0
                while first < kept do
                    let n = min batch (kept - first)
                    let got = RandomAccess.Read(signatureFile, Span(bytes, 0, n * signatureSize), EmbeddingCodec.offset first signatureSize)
                    for i in 0 .. n - 1 do
                        let row =
                            if (i + 1) * signatureSize <= got then
                                let struct (row, _, _) = EmbeddingCodec.signatureFields (ReadOnlySpan(bytes, i * signatureSize, signatureSize)) words
                                row
                            else -1
                        owners.[first + i] <- if row >= 0 && row < table.Count then row else -1
                    first <- first + n
            // The entries: those the prefix vouches for (unless the log was cut short) need only be
            // intact and of their row's episode; past it, they must also point at the episode's run
            // of kept passages. Others are cleared.
            let vouchedPrefix = if short then 0 else claimedPrefix
            let entries = List<struct (int * int * int)>()
            let mutable prefix = -1
            let mutable last = -1
            do
                // Read in batches; each entry checked against its row and its passages' owners (all
                // of the run must be the row's).
                let rows = min (available episodeFile EmbeddingCodec.EntrySize) table.Count
                let batch = 4096
                let bytes = Array.zeroCreate<byte> (batch * EmbeddingCodec.EntrySize)
                let e = Array.zeroCreate<byte> EmbeddingCodec.EntrySize
                let mutable start = 0
                while start < rows do
                    let n' = min batch (rows - start)
                    let got = RandomAccess.Read(episodeFile, Span(bytes, 0, n' * EmbeddingCodec.EntrySize), EmbeddingCodec.offset start EmbeddingCodec.EntrySize)
                    for i in 0 .. n' - 1 do
                        let row = start + i
                        Array.Clear e
                        if (i + 1) * EmbeddingCodec.EntrySize <= got then Array.blit bytes (i * EmbeddingCodec.EntrySize) e 0 EmbeddingCodec.EntrySize
                        let lsn = (table.State row).Lsn
                        let struct (intactEntry, entryLsn, first, n) = EmbeddingCodec.readEntry (ReadOnlySpan e)
                        let ok =
                            intactEntry && entryLsn = lsn && lsn <> 0UL && lsn <= mind.DurableLsn
                            && first >= 0 && n >= 0 && int64 first + int64 n <= int64 kept
                            && (let mutable mine = true
                                for q in first .. first + n - 1 do if owners.[q] <> row then mine <- false
                                mine)
                            && (row < vouchedPrefix
                                || n = 0
                                || (rowOf first = row && (let struct (_, _, part, parts) = EmbeddingCodec.spanOf (ReadOnlySpan record) in part = 0 && parts = n)))
                        if ok then
                            entries.Add(struct (row, first, n))
                            last <- row
                        else
                            if prefix < 0 then prefix <- row
                            if e |> Array.exists ((<>) 0uy) then
                                Array.Clear e
                                RandomAccess.Write(episodeFile, ReadOnlySpan e, EmbeddingCodec.offset row EmbeddingCodec.EntrySize)
                    start <- start + n'
            let prefix = if prefix < 0 then last + 1 else prefix
            // Everything past what is kept is cut.
            RandomAccess.SetLength(passageFile, EmbeddingCodec.offset kept recordSize)
            RandomAccess.SetLength(signatureFile, EmbeddingCodec.offset kept signatureSize)
            RandomAccess.SetLength(episodeFile, EmbeddingCodec.offset (last + 1) EmbeddingCodec.EntrySize)
            if rebuild then
                RandomAccess.FlushToDisk signatureFile
                RandomAccess.Write(signatureFile, ReadOnlySpan(EmbeddingCodec.header EmbeddingCodec.SignatureMagic format dim budget 0), 0L)
            // The headers say what is now on the device.
            if int64 kept <> claimedCount || prefix <> claimedPrefix then
                EmbeddingCodec.writeHeaders passageFile signatureFile episodeFile format dim budget kept prefix
            ValueSome { Passages = kept; Prefix = prefix; Entries = entries.ToArray(); Owners = owners }
        | _ -> ValueNone

    /// Recovers the view's files over <paramref name="mind"/>: what can be used is kept (and the
    /// files cut and their headers written to match), else the files are begun again, empty, their
    /// headers written once the empty files are on the device (a cache).
    let recover (mind: Mind) (format: EmbeddingFormat) (dim: int) (budget: int)
                (passageFile: SafeFileHandle) (signatureFile: SafeFileHandle) (episodeFile: SafeFileHandle) =
        match tryRecover mind format dim budget passageFile signatureFile episodeFile with
        | ValueSome r -> r
        | ValueNone ->
            for h in [ passageFile; signatureFile; episodeFile ] do RandomAccess.SetLength(h, 0L)
            for h in [ passageFile; signatureFile; episodeFile ] do RandomAccess.FlushToDisk h
            RandomAccess.Write(signatureFile, ReadOnlySpan(EmbeddingCodec.header EmbeddingCodec.SignatureMagic format dim budget 0), 0L)
            EmbeddingCodec.writeHeaders passageFile signatureFile episodeFile format dim budget 0 0
            { Passages = 0; Prefix = 0; Entries = Array.empty; Owners = Array.empty }
