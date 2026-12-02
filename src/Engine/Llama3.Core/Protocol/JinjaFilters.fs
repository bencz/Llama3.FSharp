namespace Llama3.Core.Jinja

open System
open System.Collections.Generic
open System.Text
open Llama3.Core.Jinja.JinjaOperations

/// The tests (<c>is</c>) and filters (<c>|</c>) of the Jinja runtime, as Jinja2 defines them.
/// Stateless: they read and build values; a filter that calls a value runs the callee.
module internal JinjaFilters =

    let private fail msg = Value.fail msg

    let rec test (name: string) (v: Value) (args: Value list) : bool =
        let argument i = if i < args.Length then args.[i] else fail $"test '%s{name}' needs an argument"
        let cased (t: string) = t |> Seq.exists (fun c -> Char.IsUpper c || Char.IsLower c)
        match name with
        | "defined" -> (match v with Undefined _ -> false | _ -> true)
        | "undefined" -> (match v with Undefined _ -> true | _ -> false)
        | "none" -> (match v with Null -> true | _ -> false)
        | "boolean" -> (match v with Bool _ -> true | _ -> false)
        | "true" -> (match v with Bool true -> true | _ -> false)
        | "false" -> (match v with Bool false -> true | _ -> false)
        | "integer" -> (match v with Int _ -> true | _ -> false)
        | "float" -> (match v with Float _ -> true | _ -> false)
        | "number" -> (match v with Int _ | Float _ | Bool _ -> true | _ -> false)
        | "string" -> (match v with Str _ -> true | _ -> false)
        | "mapping" -> (match v with Dict _ -> true | _ -> false)
        | "iterable" -> (match v with Str _ | Items _ | Dict _ | Undefined _ -> true | _ -> false)
        | "sequence" -> (match v with Str _ | Items _ | Dict _ | Undefined _ -> true | _ -> false)
        | "callable" -> (match v with Function _ -> true | _ -> false)
        | "sameas" ->
            match v, argument 0 with
            | Namespace x, Namespace y -> obj.ReferenceEquals(x, y)
            // CPython shares one object per small integer.
            | Int x, Int y -> x = y && x >= -5L && x <= 256L
            | (Null | Bool _ | Undefined _ as x), y -> Value.equals x y && (match y with Null | Bool _ | Undefined _ -> true | _ -> false)
            | _ -> false
        | "eq" | "equalto" | "==" -> compareOp CompareOp.Equal v (argument 0)
        | "ne" | "!=" -> compareOp CompareOp.NotEqual v (argument 0)
        | "lt" | "lessthan" | "<" -> compareOp CompareOp.Less v (argument 0)
        | "le" | "<=" -> compareOp CompareOp.LessEqual v (argument 0)
        | "gt" | "greaterthan" | ">" -> compareOp CompareOp.Greater v (argument 0)
        | "ge" | ">=" -> compareOp CompareOp.GreaterEqual v (argument 0)
        | "in" -> contains (argument 0) v
        | "odd" -> (match asInt v with ValueSome i -> i % 2L <> 0L | _ -> fail "odd needs an integer")
        | "even" -> (match asInt v with ValueSome i -> i % 2L = 0L | _ -> fail "even needs an integer")
        | "divisibleby" ->
            match asInt v, asInt (argument 0) with
            | ValueSome x, ValueSome y when y <> 0L -> x % y = 0L
            | _ -> fail "divisibleby needs integers"
        | "lower" -> (let t = Value.toText v in cased t && not (t |> Seq.exists Char.IsUpper))
        | "upper" -> (let t = Value.toText v in cased t && not (t |> Seq.exists Char.IsLower))
        | "escaped" -> false
        | other -> fail $"no test named '%s{other}'"

    /// Sort key with Jinja's case folding for strings.
    and sortKey (caseSensitive: bool) (v: Value) =
        match v with
        | Str s when not caseSensitive -> Str(JString.Control(s.Text.ToLowerInvariant()))
        | other -> other

    and attributePath (v: Value) (path: string) =
        path.Split '.' |> Array.fold (fun acc part -> match Int32.TryParse part with | true, i -> getItem acc (Int(int64 i)) | _ -> getAttr acc part) v

    /// Python's float() of a string: decimal and exponent forms, inf, infinity and nan.
    and parseFloat (text: string) = Value.pythonFloat text

    and filter (name: string) (v: Value) (a: Arguments) : Value =
        match name with
        | "abs" ->
            match v with
            | Int i -> if i = Int64.MinValue then fail "integer overflow" else Int(abs i)
            | Float f -> Float(abs f)
            | Bool b -> Int(if b then 1L else 0L)
            | other -> fail $"bad operand type for abs(): '%s{Value.typeName other}'"
        | "attr" -> getAttr v (keyText (argOr a 0 "name" Null))
        | "capitalize" -> Str((Value.toJString v).Mapped(PyString.capitalize (Value.toText v)))
        | "center" -> callValue (stringMethod (Value.toJString v) "center") { Positional = [ Int(int64 (intArg a 0 "width" 80)) ]; Named = [] }
        | "count" | "length" -> Int(int64 (length v))
        | "d" | "default" ->
            let fallback = argOr a 0 "default_value" (Value.str "")
            let useBoolean = boolArg a 1 "boolean" false
            match v with
            | Undefined _ -> fallback
            | other when useBoolean && not (Value.truthy other) -> fallback
            | other -> other
        | "dictsort" ->
            match v with
            | Dict d ->
                let caseSensitive = boolArg a 0 "case_sensitive" false
                let byValue = (match argOr a 1 "by" (Value.str "key") with Str s -> s.Text = "value" | _ -> false)
                let reverse = boolArg a 2 "reverse" false
                let pairs = d.Pairs |> Seq.map (fun (k, x) -> PyTuple [| k; x |]) |> Seq.toArray
                let key (p: Value) = match p with PyTuple [| k; x |] -> sortKey caseSensitive (if byValue then x else k) | _ -> p
                // A stable sort, the comparison flipped for reverse (equal keys keep their order,
                // as Python's sorted).
                let order = if reverse then -1 else 1
                PyList(pairs |> List.ofArray |> List.sortWith (fun x y -> order * Value.compareValues (key x) (key y)) |> Array.ofList)
            | other -> fail $"dictsort needs a mapping, got %s{Value.typeName other}"
        | "escape" | "e" | "forceescape" ->
            let s = Value.toJString v
            let escaped = s.Text.Replace("&", "&amp;").Replace("<", "&lt;").Replace(">", "&gt;").Replace("\"", "&#34;").Replace("'", "&#39;")
            Str(JString.Derived(escaped, s.HasData))
        | "first" -> (let items = iterate v in if items.Length > 0 then items.[0] else Undefined "first")
        | "last" -> (let items = iterate v in if items.Length > 0 then items.[items.Length - 1] else Undefined "last")
        | "float" ->
            let fallback = argOr a 0 "default" (Float 0.0)
            match v with
            | Float _ -> v
            | Int i -> Float(float i)
            | Bool b -> Float(if b then 1.0 else 0.0)
            | Str s -> (match parseFloat s.Text with ValueSome f -> Float f | ValueNone -> fallback)
            | _ -> fallback
        | "int" ->
            // jinja2's do_int: int(text, base) for a string, int(value) otherwise, then
            // int(float(value)); the default when both fail. Where Python would grow a big
            // integer, rendering fails; int(inf) of a float value is Python's OverflowError.
            let fallback = argOr a 0 "default" (Int 0L)
            let numberBase = intArg a 1 "base" 10
            let tooLarge () = fail "integer too large for int64"
            match v with
            | Int _ -> v
            | Bool b -> Int(if b then 1L else 0L)
            | Float f when Double.IsInfinity f -> fail "cannot convert float infinity to integer"
            | Float f ->
                match Value.truncate f with
                | ValueSome(Some i) -> Int i
                | ValueSome None -> tooLarge ()
                | ValueNone -> fallback
            | Str s ->
                match Value.pythonInt s.Text numberBase with
                | ValueSome(Some i) -> Int i
                | ValueSome None -> tooLarge ()
                | ValueNone ->
                    match parseFloat s.Text with
                    | ValueSome f when Double.IsInfinity f -> fallback
                    | ValueSome f ->
                        match Value.truncate f with
                        | ValueSome(Some i) -> Int i
                        | ValueSome None -> tooLarge ()
                        | ValueNone -> fallback
                    | ValueNone -> fallback
            | _ -> fallback
        | "items" ->
            match v with
            | Dict _ -> callValue (getAttr v "items") Arguments.Empty
            | Undefined _ -> PyList Array.empty
            | other -> fail $"items needs a mapping, got %s{Value.typeName other}"
        | "join" ->
            let sep = defaultArg (stringArg a 0 "d") JString.Empty
            let attribute = stringArg a 1 "attribute"
            let out = JStringBuilder()
            iterate v
            |> Array.iteri (fun i item ->
                if i > 0 then out.Append sep
                let item = match attribute with Some p -> attributePath item p.Text | None -> item
                out.Append(Value.toJString item))
            Str(out.ToJString())
        | "list" -> PyList(iterate v)
        | "lower" -> Str((Value.toJString v).Mapped((Value.toText v).ToLowerInvariant()))
        | "upper" -> Str((Value.toJString v).Mapped((Value.toText v).ToUpperInvariant()))
        | "title" -> Str((Value.toJString v).Mapped(PyString.titleFilter (Value.toText v)))
        | "map" ->
            match arg a -1 "attribute" with
            | ValueSome(Str path) ->
                let fallback = arg a -1 "default"
                PyList(
                    iterate v
                    |> Array.map (fun item ->
                        match attributePath item path.Text, fallback with
                        | Undefined _, ValueSome d -> d
                        | x, _ -> x)
                )
            | _ ->
                match a.Positional with
                | Str f :: rest -> PyList(iterate v |> Array.map (fun item -> filter f.Text item { Positional = rest; Named = a.Named }))
                | _ -> fail "map needs a filter name or attribute="
        | "max" | "min" ->
            let caseSensitive = boolArg a 0 "case_sensitive" false
            let attribute = stringArg a 1 "attribute"
            let items = iterate v
            if items.Length = 0 then Undefined name
            else
                let key item = sortKey caseSensitive (match attribute with Some p -> attributePath item p.Text | None -> item)
                let pick = if name = "max" then (fun c -> c > 0) else (fun c -> c < 0)
                items |> Array.reduce (fun best item -> if pick (Value.compareValues (key item) (key best)) then item else best)
        | "reject" | "select" ->
            let keep = name = "select"
            let items = iterate v
            match a.Positional with
            | Str t :: rest -> PyList(items |> Array.filter (fun item -> test t.Text item rest = keep))
            | _ -> PyList(items |> Array.filter (fun item -> Value.truthy item = keep))
        | "rejectattr" | "selectattr" ->
            let keep = name = "selectattr"
            match a.Positional with
            | Str path :: rest ->
                let check item =
                    let x = attributePath item path.Text
                    match rest with
                    | Str t :: testArgs -> test t.Text x testArgs
                    | _ -> Value.truthy x
                PyList(iterate v |> Array.filter (fun item -> check item = keep))
            | _ -> fail $"%s{name} needs an attribute name"
        | "replace" ->
            let o = defaultArg (stringArg a 0 "old") JString.Empty
            let n = defaultArg (stringArg a 1 "new") JString.Empty
            Str(PyString.replace (Value.toJString v) o n (intArg a 2 "count" -1))
        | "reverse" ->
            match v with
            | Str _ -> slice v Null Null (Int -1L)
            | other -> PyList(Array.rev (iterate other))
        | "round" ->
            let precision = intArg a 0 "precision" 0
            let method' = match stringArg a 1 "method" with Some m -> m.Text | None -> "common"
            let scale = Math.Pow(10.0, float precision)
            match method', v with
            | "common", Int i ->
                // round() of an int is an int: half to even at 10^-precision.
                if precision >= 0 then v
                else
                    let unit' = power 10L (int64 -precision)
                    let q = i / unit'
                    let r = i % unit'
                    let q = if r < 0L then q - 1L else q
                    let r = if r < 0L then r + unit' else r
                    let up = 2L * r > unit' || (2L * r = unit' && q % 2L <> 0L)
                    Int(Checked.(*) (if up then q + 1L else q) unit')
            | "common", _ -> Float(PyString.round (defaultValueArg (number v) 0.0) precision)
            | "ceil", _ -> Float(Math.Ceiling(defaultValueArg (number v) 0.0 * scale) / scale)
            | "floor", _ -> Float(Math.Floor(defaultValueArg (number v) 0.0 * scale) / scale)
            | other, _ -> fail $"method must be common, ceil or floor, not %s{other}"
        | "safe" -> v
        | "sort" ->
            let reverse = boolArg a 0 "reverse" false
            let caseSensitive = boolArg a 1 "case_sensitive" false
            let attribute = stringArg a 2 "attribute"
            let key item = sortKey caseSensitive (match attribute with Some p -> attributePath item p.Text | None -> item)
            let order = if reverse then -1 else 1
            PyList(iterate v |> List.ofArray |> List.sortWith (fun x y -> order * Value.compareValues (key x) (key y)) |> Array.ofList)
        | "string" -> Str(Value.toJString v)
        | "sum" ->
            let attribute = stringArg a 0 "attribute"
            let start = argOr a 1 "start" (Int 0L)
            iterate v |> Array.fold (fun acc item -> binary BinaryOp.Add acc (match attribute with Some p -> attributePath item p.Text | None -> item)) start
        | "tojson" ->
            let ensureAscii = boolArg a 0 "ensure_ascii" false
            let indent =
                match arg a 1 "indent" with
                | ValueSome(Int i) -> Some(Value.JsonIndent.Spaces(int (Checked.int32 i)))
                | ValueSome(Bool b) -> Some(Value.JsonIndent.Spaces(if b then 1 else 0))
                | ValueSome(Str s) -> Some(Value.JsonIndent.Text s)
                | _ -> None
            let separators =
                match arg a 2 "separators" with
                | ValueSome(Items [| Str x; Str y |]) -> Some(x, y)
                | _ -> None
            let sortKeys = boolArg a 3 "sort_keys" false
            Str(Value.toJson v indent sortKeys ensureAscii separators)
        | "trim" -> Str(PyString.strip (Value.toJString v) (stringArg a 0 "chars" |> Option.map (fun c -> c.Text)) true true)
        | "truncate" ->
            let s = Value.toJString v
            let n = intArg a 0 "length" 255
            let killWords = boolArg a 1 "killwords" false
            let ending = defaultArg (stringArg a 2 "end") (JString.Control "...")
            let leeway = intArg a 3 "leeway" 5
            if s.Length <= n + leeway then Str s
            elif killWords then Str(JString.Concat(s.Sub(0, max 0 (n - ending.Length)), ending))
            else
                let cut = s.Text.Substring(0, max 0 (n - ending.Length))
                let lastSpace = cut.LastIndexOf ' '
                let keep = if lastSpace >= 0 then lastSpace else cut.Length
                Str(JString.Concat(s.Sub(0, keep), ending))
        | "unique" ->
            let caseSensitive = boolArg a 0 "case_sensitive" false
            let attribute = stringArg a 1 "attribute"
            let seen = HashSet<Value>(PyEquality.Comparer)
            let result = ResizeArray<Value>()
            for item in iterate v do
                let key = sortKey caseSensitive (match attribute with Some p -> attributePath item p.Text | None -> item)
                if seen.Add key then result.Add item
            PyList(result.ToArray())
        | "wordcount" -> Int(int64 (RegularExpressions.Regex.Matches(Value.toText v, @"\w+").Count))
        | "indent" ->
            // Jinja2's do_indent: a newline is appended, the lines are split, and every line
            // but the first (and blank ones unless blank=true) gets the indentation.
            let width =
                match argOr a 0 "width" (Int 4L) with
                | Str s -> s
                | other -> JString.Control(String(' ', int (max 0L (defaultValueArg (asInt other) 4L))))
            let first = boolArg a 1 "first" false
            let blank = boolArg a 2 "blank" false
            let newline = JString.Control "\n"
            let lines = PyString.splitLines (JString.Concat(Value.toJString v, newline)) false
            let out = JStringBuilder()
            if first then out.Append width
            lines
            |> List.iteri (fun i line ->
                if i > 0 then
                    out.Append newline
                    if blank || line.Length > 0 then out.Append width
                out.Append line)
            Str(out.ToJString())
        | "format" -> Str(percentFormat (Value.toJString v) (List.toArray a.Positional))
        | "pprint" -> Str(JString.Derived(Value.repr v, Value.hasData v))
        | other -> fail $"no filter named '%s{other}'"
