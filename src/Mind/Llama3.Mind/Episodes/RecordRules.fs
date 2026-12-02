namespace Llama3.Mind

/// The rules a decision meets against the episode table it applies to, shared by the writer
/// (Mind.Decide refuses it) and the opening (Mind's table build skips it): one definition, so what
/// can be written is exactly what opening applies.
module internal RecordRules =

    /// Why <paramref name="decision"/> cannot apply to <paramref name="table"/> as it stands (the
    /// records before the decision applied: every row is an earlier episode), if it cannot: its
    /// target and, for a replacement, its new value are episodes of the table; an episode is
    /// replaced once (its current value is what a new value replaces) and a replacement closes no
    /// loop.
    let decisionProblem (table: EpisodeTable) (decision: Decision) : string voption =
        let named (e: uint64) = table.RowOf e >= 0
        if not (named decision.Target) then ValueSome $"LSN %d{decision.Target} is no episode of the mind"
        else
            match decision with
            | Decision.Supersede(target, by) ->
                if not (named by) then ValueSome $"LSN %d{by} is no episode of the mind"
                elif table.IsReplaced target then
                    ValueSome $"Episode %d{target} is already replaced: replace its current value, %d{table.Current target}"
                elif table.WouldLoop(target, by) then ValueSome $"Replacing %d{target} by %d{by} would close a loop of replacements"
                else ValueNone
            | _ -> ValueNone
