/// Bounded waits for the threads and tasks a test starts: a broken protocol (a deadlock, a lost
/// wake-up) fails the test, naming what never finished, instead of hanging the whole run. Depends
/// on nothing of the engine, so every test project may link it.
module Llama3.Tests.TestWaits

open System
open System.Threading
open System.Threading.Tasks
open Xunit

/// The longest a test waits for work it started. Generous, so that a loaded machine only slows a
/// test down; only a hang reaches it.
let Patience = TimeSpan.FromMinutes 2.0

let private hung (what: string) (patience: TimeSpan) = Assert.Fail $"%s{what} did not finish within %O{patience} (a hang)"

/// Waits for <paramref name="task"/> at most <paramref name="patience"/>; its failure propagates as
/// Task.Wait raises it.
let forTaskWithin (patience: TimeSpan) (what: string) (task: Task) = if not (task.Wait patience) then hung what patience

/// Waits for <paramref name="thread"/> to end, at most <paramref name="patience"/>.
let forThreadWithin (patience: TimeSpan) (what: string) (thread: Thread) = if not (thread.Join patience) then hung what patience

/// Waits for <paramref name="task"/> (Patience).
let forTask (what: string) (task: Task) = forTaskWithin Patience what task

/// Waits for every task of <paramref name="tasks"/>, at most <paramref name="patience"/>; their
/// failures propagate as Task.WaitAll raises them.
let forTasksWithin (patience: TimeSpan) (what: string) (tasks: seq<#Task>) =
    if not (Task.WaitAll(tasks |> Seq.map (fun t -> t :> Task) |> Array.ofSeq, patience)) then hung what patience

/// Waits for every task of <paramref name="tasks"/> (Patience).
let forTasks (what: string) (tasks: seq<#Task>) = forTasksWithin Patience what tasks

/// The result of <paramref name="task"/>, once it finished (Patience).
let result (what: string) (task: Task<'T>) =
    forTask what task
    task.Result

/// The results of <paramref name="tasks"/>, in order, once they all finished (Patience).
let results (what: string) (tasks: Task<'T>[]) =
    forTasks what tasks
    tasks |> Array.map _.Result

/// Waits for <paramref name="thread"/> to end (Patience).
let forThread (what: string) (thread: Thread) = forThreadWithin Patience what thread

/// Runs <paramref name="body"/> on another thread and waits for it (Patience): a test whose body
/// may hang (a pool or admission protocol under test) fails instead.
let within (what: string) (body: unit -> unit) = forTask what (Task.Run body)
