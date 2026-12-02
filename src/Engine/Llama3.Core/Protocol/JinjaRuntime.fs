namespace Llama3.Core.Jinja

open System
open System.Collections.Generic
open Llama3.Core.Jinja.JinjaOperations
open Llama3.Core.Jinja.JinjaFilters

/// Variable scope: a frame per loop iteration, macro call and with block, chained to the
/// enclosing one.
[<Sealed>]
type internal Frame(parent: Frame voption) =
    let vars = Dictionary<string, Value>(StringComparer.Ordinal)

    member _.TryFindLocal(name: string) =
        match vars.TryGetValue name with
        | true, v -> ValueSome v
        | _ -> ValueNone

    member this.TryFind(name: string) =
        match this.TryFindLocal name with
        | ValueSome v -> ValueSome v
        | ValueNone ->
            match parent with
            | ValueSome p -> p.TryFind name
            | ValueNone -> ValueNone

    member _.Set(name: string, value: Value) = vars.[name] <- value

[<Struct>]
type internal Flow =
    | Proceed
    | BreakLoop
    | ContinueLoop

/// A parsed template (Jinja2 as Hugging Face configures it for chat templates: trim_blocks,
/// lstrip_blocks, loop controls, immutable sandbox, tojson without HTML escaping, the globals
/// raise_exception and strftime_now). Parse once, render many times; rendering is thread-safe.
/// Every failure, hostile input included (nesting, recursion, overflow), is a TemplateException.
[<Sealed>]
type Template private (body: Statement list) =

    /// Jinja2's sandbox limit on range().
    static let maxRange = 100000
    /// Nested macro calls allowed before rendering fails (guards hostile templates).
    static let maxDepth = 256

    static member Parse(source: string) =
        try Template(Parser.parse (Lexer.tokenize source))
        with
        | :? TemplateException -> reraise ()
        | ex -> raise (TemplateException $"cannot parse the template: %s{ex.Message}")

    /// Renders with <paramref name="variables"/> as the template context; <paramref name="now"/> is
    /// what strftime_now formats.
    member _.Render(variables: (string * Value) seq, now: DateTime) : JString =
        let fail = Value.fail
        let mutable depth = 0

        let rec arguments (frame: Frame) (positional: Expr list) (named: (string * Expr) list) =
            { Positional = positional |> List.map (eval frame); Named = named |> List.map (fun (n, x) -> n, eval frame x) }

        and eval (frame: Frame) (e: Expr) : Value =
            // Limits compound (macros through blocks through expressions): the stack decides.
            if not (Runtime.CompilerServices.RuntimeHelpers.TryEnsureSufficientExecutionStack()) then fail "template nested too deeply"
            match e with
            | Const v -> v
            | Var n -> (match frame.TryFind n with ValueSome v -> v | ValueNone -> Undefined n)
            | Attr(o, name) -> getAttr (eval frame o) name
            | Item(o, k) -> getItem (eval frame o) (eval frame k)
            | Slice(o, a, b, c) ->
                let part x = match x with Some ex -> eval frame ex | None -> Null
                slice (eval frame o) (part a) (part b) (part c)
            | Call(f, positional, named) -> callValue (eval frame f) (arguments frame positional named)
            | Filter(v, name, positional, named) -> filter name (eval frame v) (arguments frame positional named)
            | Test(v, name, args) -> Bool(test name (eval frame v) (args |> List.map (eval frame)))
            | Not x -> Bool(not (Value.truthy (eval frame x)))
            | Negate x ->
                match eval frame x with
                | Int i -> Int(Checked.(~-) i)
                | Float f -> Float -f
                | Bool b -> Int(if b then -1L else 0L)
                | Undefined _ as u -> undefinedError u
                | other -> fail $"bad operand type for unary -: '%s{Value.typeName other}'"
            | Plus x ->
                match eval frame x with
                | Int _ | Float _ as n -> n
                | Bool b -> Int(if b then 1L else 0L)
                | Undefined _ as u -> undefinedError u
                | other -> fail $"bad operand type for unary +: '%s{Value.typeName other}'"
            | Binary(op, x, y) -> binary op (eval frame x) (eval frame y)
            | And(x, y) -> (let l = eval frame x in if Value.truthy l then eval frame y else l)
            | Or(x, y) -> (let l = eval frame x in if Value.truthy l then l else eval frame y)
            | Compare(first, ops) ->
                let mutable left = eval frame first
                let mutable ok = true
                let mutable rest = ops
                while ok && not rest.IsEmpty do
                    let (op, ex) = rest.Head
                    let right = eval frame ex
                    ok <- compareOp op left right
                    left <- right
                    rest <- rest.Tail
                Bool ok
            | Conditional(v, c, otherwise) ->
                if Value.truthy (eval frame c) then eval frame v
                else
                    match otherwise with
                    | Some o -> eval frame o
                    | None -> Undefined "conditional"
            | ListLiteral items -> PyList(items |> List.map (eval frame) |> Array.ofList)
            | TupleLiteral items -> PyTuple(items |> List.map (eval frame) |> Array.ofList)
            | DictLiteral pairs -> Dict(JDict(pairs |> List.map (fun (k, x) -> eval frame k, eval frame x)))

        and bind (frame: Frame) (target: Target) (v: Value) =
            match target with
            | Bind n -> frame.Set(n, v)
            | BindAttribute(ns, attribute) ->
                match frame.TryFind ns with
                | ValueSome(Namespace d) -> d.Set(JString.Control attribute, v)
                | _ -> fail $"cannot assign attribute on non-namespace object '%s{ns}'"
            | Unpack targets ->
                let items = iterate v
                if items.Length <> targets.Length then fail $"cannot unpack %d{items.Length} values into %d{targets.Length} targets"
                List.iteri (fun i t -> bind frame t items.[i]) targets

        and capture (frame: Frame) (body: Statement list) =
            let out = JStringBuilder()
            exec frame out body |> ignore
            out.ToJString()

        and exec (frame: Frame) (out: JStringBuilder) (body: Statement list) : Flow =
            let mutable flow = Proceed
            let mutable rest = body
            while flow = Proceed && not rest.IsEmpty do
                flow <- execOne frame out rest.Head
                rest <- rest.Tail
            flow

        and execOne (frame: Frame) (out: JStringBuilder) (statement: Statement) : Flow =
            if not (Runtime.CompilerServices.RuntimeHelpers.TryEnsureSufficientExecutionStack()) then fail "template nested too deeply"
            match statement with
            | Text t ->
                out.Append(JString.Control t)
                Proceed
            | Output e ->
                out.Append(Value.toJString (eval frame e))
                Proceed
            | If(branches, otherwise) ->
                match branches |> List.tryFind (fun (c, _) -> Value.truthy (eval frame c)) with
                | Some(_, b) -> exec frame out b
                | None -> exec frame out otherwise
            | For(target, iterable, condition, body, otherwise) ->
                let all = iterate (eval frame iterable)
                let items =
                    match condition with
                    | None -> all
                    | Some c ->
                        let filterFrame = Frame(ValueSome frame)
                        all
                        |> Array.filter (fun item ->
                            bind filterFrame target item
                            Value.truthy (eval filterFrame c))
                if items.Length = 0 then exec frame out otherwise
                else
                    let n = items.Length
                    let mutable lastChanged = ValueNone
                    let mutable i = 0
                    let mutable stop = false
                    while not stop && i < n do
                        let index = i
                        // Every iteration starts from a fresh scope, as in Jinja2.
                        let iteration = Frame(ValueSome frame)
                        bind iteration target items.[i]
                        let loop =
                            JDict.OfNames(
                                [| "index", Int(int64 (i + 1))
                                   "index0", Int(int64 i)
                                   "revindex", Int(int64 (n - i))
                                   "revindex0", Int(int64 (n - i - 1))
                                   "first", Bool(i = 0)
                                   "last", Bool(i = n - 1)
                                   "length", Int(int64 n)
                                   "depth", Int 1L
                                   "depth0", Int 0L
                                   "previtem", (if i > 0 then items.[i - 1] else Undefined "previtem")
                                   "nextitem", (if i < n - 1 then items.[i + 1] else Undefined "nextitem")
                                   "cycle",
                                   Function(fun a ->
                                       if a.Positional.IsEmpty then fail "no items for cycling given"
                                       a.Positional.[index % a.Positional.Length])
                                   "changed",
                                   Function(fun a ->
                                       let current = PyTuple(List.toArray a.Positional)
                                       match lastChanged with
                                       | ValueSome previous when Value.equals previous current -> Bool false
                                       | _ ->
                                           lastChanged <- ValueSome current
                                           Bool true) |]
                            )
                        iteration.Set("loop", Dict loop)
                        match exec iteration out body with
                        | BreakLoop -> stop <- true
                        | _ -> ()
                        i <- i + 1
                    Proceed
            | Set(target, e) ->
                bind frame target (eval frame e)
                Proceed
            | SetBlock(target, body) ->
                bind frame target (Str(capture (Frame(ValueSome frame)) body))
                Proceed
            | Macro(name, parameters, body) ->
                let definition = frame
                let macro (a: Arguments) =
                    if a.Positional.Length > parameters.Length then fail $"macro '%s{name}' takes not more than %d{parameters.Length} arguments"
                    for (n, _) in a.Named do
                        if not (parameters |> List.exists (fun (p, _) -> p = n)) then fail $"macro '%s{name}' takes no keyword argument '%s{n}'"
                    depth <- depth + 1
                    try
                        if depth > maxDepth then fail $"macro calls nested deeper than %d{maxDepth}"
                        let callFrame = Frame(ValueSome definition)
                        parameters
                        |> List.iteri (fun i (p, fallback) ->
                            let value =
                                match a.Named |> List.tryFind (fun (n, _) -> n = p) with
                                | Some(_, v) -> v
                                | None ->
                                    if i < a.Positional.Length then a.Positional.[i]
                                    else
                                        match fallback with
                                        | Some d -> eval callFrame d
                                        | None -> Undefined p
                            callFrame.Set(p, value))
                        Str(capture callFrame body)
                    finally
                        depth <- depth - 1
                frame.Set(name, Function macro)
                Proceed
            | FilterBlock(name, positional, named, body) ->
                let content = capture (Frame(ValueSome frame)) body
                out.Append(Value.toJString (filter name (Str content) (arguments frame positional named)))
                Proceed
            | With(assignments, body) ->
                let inner = Frame(ValueSome frame)
                for (t, e) in assignments do
                    bind inner t (eval frame e)
                exec inner out body
            | Block body -> exec frame out body
            | Break -> BreakLoop
            | Continue -> ContinueLoop

        let globals = Frame(ValueNone)
        globals.Set(
            "range",
            Function(fun a ->
                let ints = a.Positional |> List.map (fun v -> match asInt v with ValueSome i -> i | ValueNone -> fail "range() arguments must be integers")
                let start, stop, step =
                    match ints with
                    | [ stop ] -> 0L, stop, 1L
                    | [ start; stop ] -> start, stop, 1L
                    | [ start; stop; step ] -> start, stop, step
                    | _ -> fail "range() takes 1 to 3 arguments"
                if step = 0L then fail "range() arg 3 must not be zero"
                let span = if step > 0L then float stop - float start else float start - float stop
                let count = if span <= 0.0 then 0.0 else Math.Ceiling(span / abs (float step))
                if count > float maxRange then fail $"range too big, maximum size for range is %d{maxRange}"
                PyList(Array.init (int count) (fun i -> Int(start + int64 i * step))))
        )
        globals.Set(
            "namespace",
            Function(fun a ->
                let ns = JNamespace()
                for p in a.Positional do
                    match p with
                    | Dict x ->
                        for (k, v) in x.Pairs do
                            match k with
                            | Str name -> ns.Set(name, v)
                            | other -> fail $"namespace() keywords must be strings, not %s{Value.typeName other}"
                    | other -> fail $"namespace() takes a mapping, not %s{Value.typeName other}"
                for (k, v) in a.Named do ns.Set(JString.Control k, v)
                Namespace ns)
        )
        globals.Set("dict", Function(fun a -> Dict(JDict.OfNames a.Named)))
        globals.Set("raise_exception", Function(fun a -> fail (match a.Positional with m :: _ -> Value.toText m | [] -> "raise_exception")))
        globals.Set(
            "strftime_now",
            Function(fun a ->
                let format = match a.Positional with f :: _ -> Value.toJString f | [] -> JString.Empty
                Str(JString.Derived(PyString.strftime format.Text now, format.HasData)))
        )
        let context = Frame(ValueSome globals)
        for (k, v) in variables do context.Set(k, v)
        let out = JStringBuilder()
        try
            exec (Frame(ValueSome context)) out body |> ignore
        with
        | :? TemplateException -> reraise ()
        | ex -> raise (TemplateException ex.Message)
        out.ToJString()
