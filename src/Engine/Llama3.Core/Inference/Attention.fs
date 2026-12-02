namespace Llama3.Core

module Attention =

    let private runOn (ws: Workspace) (pool: IKvPool) (layer: int) (rows: int) (summaryCount: int) (spec: AttentionSpec) =
        let b = ws.Backend
        b.WriteKv(pool, layer, ws.K, ws.V, rows, ws.Slots)
        if summaryCount > 0 then b.SummarizeKeys(pool, layer, ws.Slots, ws.SummaryRows, summaryCount)
        b.Attention(ws.AttOut, ws.Q, rows, pool, layer, ws.AttentionRows, spec)

    /// Writes k and v of every row into the pool, refreshes the key summaries of the blocks the
    /// step wrote, and attends q over the positions of each row. When the pool lives on another
    /// device than the projections, q/k/v cross over through host memory and only the attention
    /// output comes back. Both workspaces hold the step's indices.
    let step
        (compute: Workspace)
        (kvSide: Workspace)
        (pool: IKvPool)
        (layer: int)
        (staging: HostStaging)
        (rows: int)
        (summaryCount: int)
        (spec: AttentionSpec)
        =
        if obj.ReferenceEquals(compute, kvSide) then runOn compute pool layer rows summaryCount spec
        else
            let cb = compute.Backend
            let kb = kvSide.Backend
            cb.Download(compute.Q, staging.Q, rows)
            cb.Download(compute.K, staging.K, rows)
            cb.Download(compute.V, staging.V, rows)
            kb.Upload(staging.Q, kvSide.Q, rows)
            kb.Upload(staging.K, kvSide.K, rows)
            kb.Upload(staging.V, kvSide.V, rows)
            runOn kvSide pool layer rows summaryCount spec
            kb.Download(kvSide.AttOut, staging.AttOut, rows)
            cb.Upload(staging.AttOut, compute.AttOut, rows)
