namespace Llama3.Core.Jinja

open System
open System.Collections.Generic
open System.Globalization
open System.Text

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

/// Python string methods over provenance-tracking strings.
module internal PyString =

    let private fail = Value.fail

    let isSpace = Value.isSpace

    /// [start, end) after stripping <paramref name="chars"/> (None = whitespace) from the chosen sides.
    let stripBounds (text: string) (chars: string option) (left: bool) (right: bool) =
        let strip (c: char) =
            match chars with
            | Some set -> set.IndexOf c >= 0
            | None -> isSpace c
        let mutable a = 0
        let mutable b = text.Length
        if left then
            while a < b && strip text.[a] do a <- a + 1
        if right then
            while b > a && strip text.[b - 1] do b <- b - 1
        struct (a, b)

    let strip (s: JString) (chars: string option) left right =
        let struct (a, b) = stripBounds s.Text chars left right
        s.Sub(a, b - a)

    /// str.split / str.rsplit.
    let split (s: JString) (sep: string option) (maxsplit: int) (fromRight: bool) : JString list =
        let text = s.Text
        match sep with
        | Some "" -> fail "empty separator"
        | Some sep ->
            let parts = ResizeArray<struct (int * int)>()
            if not fromRight then
                let mutable start = 0
                let mutable splits = 0
                let mutable i = text.IndexOf(sep, StringComparison.Ordinal)
                while i >= 0 && (maxsplit < 0 || splits < maxsplit) do
                    parts.Add(struct (start, i - start))
                    start <- i + sep.Length
                    splits <- splits + 1
                    i <- text.IndexOf(sep, start, StringComparison.Ordinal)
                parts.Add(struct (start, text.Length - start))
            else
                let mutable stop = text.Length
                let mutable splits = 0
                let mutable i = if stop >= sep.Length then text.LastIndexOf(sep, stop - 1, stop, StringComparison.Ordinal) else -1
                while i >= 0 && (maxsplit < 0 || splits < maxsplit) do
                    parts.Insert(0, struct (i + sep.Length, stop - i - sep.Length))
                    stop <- i
                    splits <- splits + 1
                    i <- if stop >= sep.Length then text.LastIndexOf(sep, stop - 1, stop, StringComparison.Ordinal) else -1
                parts.Insert(0, struct (0, stop))
            [ for struct (a, n) in parts -> s.Sub(a, n) ]
        | None ->
            // Runs of whitespace; the remainder after maxsplit keeps its inner spacing.
            let parts = ResizeArray<struct (int * int)>()
            if not fromRight then
                let mutable i = 0
                let mutable splits = 0
                while i < text.Length do
                    while i < text.Length && isSpace text.[i] do i <- i + 1
                    if i < text.Length then
                        if maxsplit >= 0 && splits = maxsplit then
                            parts.Add(struct (i, text.Length - i))
                            i <- text.Length
                        else
                            let start = i
                            while i < text.Length && not (isSpace text.[i]) do i <- i + 1
                            parts.Add(struct (start, i - start))
                            splits <- splits + 1
            else
                let mutable i = text.Length
                let mutable splits = 0
                while i > 0 do
                    while i > 0 && isSpace text.[i - 1] do i <- i - 1
                    if i > 0 then
                        if maxsplit >= 0 && splits = maxsplit then
                            parts.Insert(0, struct (0, i))
                            i <- 0
                        else
                            let stop = i
                            while i > 0 && not (isSpace text.[i - 1]) do i <- i - 1
                            parts.Insert(0, struct (i, stop - i))
                            splits <- splits + 1
            [ for struct (a, n) in parts -> s.Sub(a, n) ]

    let splitLines (s: JString) (keepEnds: bool) =
        let text = s.Text
        let result = ResizeArray<JString>()
        let mutable start = 0
        let mutable i = 0
        let isBreak (c: char) =
            c = '\n' || c = '\r' || c = '\u000b' || c = '\u000c' || c = '\u001c' || c = '\u001d' || c = '\u001e'
            || c = '\u0085' || c = '\u2028' || c = '\u2029'
        while i < text.Length do
            if isBreak text.[i] then
                let breakLength = if text.[i] = '\r' && i + 1 < text.Length && text.[i + 1] = '\n' then 2 else 1
                let stop = if keepEnds then i + breakLength else i
                result.Add(s.Sub(start, stop - start))
                i <- i + breakLength
                start <- i
            else i <- i + 1
        if start < text.Length then result.Add(s.Sub(start, text.Length - start))
        List.ofSeq result

    let replace (s: JString) (oldValue: JString) (newValue: JString) (count: int) =
        let text = s.Text
        let o = oldValue.Text
        let out = JStringBuilder()
        let mutable replaced = 0
        if o.Length = 0 then
            // Python inserts the replacement around every character.
            let mutable i = 0
            while i <= text.Length do
                if count < 0 || replaced < count then
                    out.Append newValue
                    replaced <- replaced + 1
                if i < text.Length then out.Append(s.Sub(i, 1))
                i <- i + 1
        else
            let mutable start = 0
            let mutable i = text.IndexOf(o, StringComparison.Ordinal)
            while i >= 0 && (count < 0 || replaced < count) do
                out.Append(s.Sub(start, i - start))
                out.Append newValue
                start <- i + o.Length
                replaced <- replaced + 1
                i <- text.IndexOf(o, start, StringComparison.Ordinal)
            out.Append(s.Sub(start, text.Length - start))
        out.ToJString()

    /// Jinja2's title filter: every run between separators (whitespace, -, (, {, [, &lt;) gets its
    /// first character upper-cased and the rest lower-cased.
    let titleFilter (text: string) =
        let sb = StringBuilder(text.Length)
        let isSeparator (c: char) = isSpace c || c = '-' || c = '(' || c = '{' || c = '[' || c = '<'
        let mutable startOfWord = true
        for c in text do
            if isSeparator c then
                sb.Append c |> ignore
                startOfWord <- true
            else
                sb.Append(if startOfWord then Char.ToUpperInvariant c else Char.ToLowerInvariant c) |> ignore
                startOfWord <- false
        sb.ToString()

    /// Python str.title.
    let title (text: string) =
        let sb = StringBuilder(text.Length)
        let mutable previousCased = false
        for c in text do
            if Char.IsLetter c then
                sb.Append(if previousCased then Char.ToLowerInvariant c else Char.ToUpperInvariant c) |> ignore
                previousCased <- true
            else
                sb.Append c |> ignore
                previousCased <- false
        sb.ToString()

    /// Python's round(x, ndigits): the exact binary value rounded half to even, then the decimal
    /// result converted back to the nearest double.
    let round (x: float) (digits: int) =
        if Double.IsNaN x || Double.IsInfinity x || x = 0.0 then x
        else
            let bits = BitConverter.DoubleToInt64Bits x
            let exponentBits = int ((bits >>> 52) &&& 0x7FFL)
            let fraction = bits &&& 0xFFFFFFFFFFFFFL
            let mantissa = if exponentBits = 0 then fraction else fraction ||| (1L <<< 52)
            let exponent = (if exponentBits = 0 then 1 else exponentBits) - 1075
            // |x| * 10^digits = num / den exactly.
            let mutable num = Numerics.BigInteger mantissa
            let mutable den = Numerics.BigInteger.One
            if exponent >= 0 then num <- num <<< exponent else den <- den <<< -exponent
            if digits >= 0 then num <- num * Numerics.BigInteger.Pow(Numerics.BigInteger 10, digits)
            else den <- den * Numerics.BigInteger.Pow(Numerics.BigInteger 10, -digits)
            let struct (quotient, remainder) = Numerics.BigInteger.DivRem(num, den)
            let twice = remainder * Numerics.BigInteger 2
            let rounded =
                if twice > den || (twice = den && not quotient.IsEven) then quotient + Numerics.BigInteger.One else quotient
            let text =
                if digits > 0 then
                    let s = rounded.ToString().PadLeft(digits + 1, '0')
                    s.Substring(0, s.Length - digits) + "." + s.Substring(s.Length - digits)
                elif digits = 0 then rounded.ToString()
                else rounded.ToString() + String('0', -digits)
            let magnitude = Double.Parse(text, CultureInfo.InvariantCulture)
            if x < 0.0 then -magnitude else magnitude

    let capitalize (text: string) =
        if text.Length = 0 then text
        else string (Char.ToUpperInvariant text.[0]) + text.Substring(1).ToLowerInvariant()

    let swapCase (text: string) =
        String(text.ToCharArray() |> Array.map (fun c -> if Char.IsUpper c then Char.ToLowerInvariant c elif Char.IsLower c then Char.ToUpperInvariant c else c))

    /// Python's C-locale strftime on a naive local time (%z and %Z are empty, as for
    /// datetime.now()).
    let strftime (format: string) (t: DateTime) =
        let days = [| "Sunday"; "Monday"; "Tuesday"; "Wednesday"; "Thursday"; "Friday"; "Saturday" |]
        let months = [| "January"; "February"; "March"; "April"; "May"; "June"; "July"; "August"; "September"; "October"; "November"; "December" |]
        let sb = StringBuilder()
        let mutable i = 0
        let two (n: int) = n.ToString("00", CultureInfo.InvariantCulture)
        while i < format.Length do
            let c = format.[i]
            if c = '%' && i + 1 < format.Length then
                let noPad = format.[i + 1] = '-' && i + 2 < format.Length
                let spec = if noPad then format.[i + 2] else format.[i + 1]
                let pad (n: int) (width: int) = if noPad then string n else n.ToString(String('0', width), CultureInfo.InvariantCulture)
                let hour12 = let h = t.Hour % 12 in if h = 0 then 12 else h
                let text =
                    match spec with
                    | 'a' -> Some(days.[int t.DayOfWeek].Substring(0, 3))
                    | 'A' -> Some days.[int t.DayOfWeek]
                    | 'b' | 'h' -> Some(months.[t.Month - 1].Substring(0, 3))
                    | 'B' -> Some months.[t.Month - 1]
                    | 'c' -> Some(sprintf "%s %s %2d %s:%s:%s %d" (days.[int t.DayOfWeek].Substring(0, 3)) (months.[t.Month - 1].Substring(0, 3)) t.Day (two t.Hour) (two t.Minute) (two t.Second) t.Year)
                    | 'd' -> Some(pad t.Day 2)
                    | 'e' -> Some(if noPad then string t.Day else (string t.Day).PadLeft 2)
                    | 'f' -> Some((t.Ticks % TimeSpan.TicksPerSecond / 10L).ToString("000000", CultureInfo.InvariantCulture))
                    | 'H' -> Some(pad t.Hour 2)
                    | 'I' -> Some(pad hour12 2)
                    | 'j' -> Some(pad t.DayOfYear 3)
                    | 'm' -> Some(pad t.Month 2)
                    | 'M' -> Some(pad t.Minute 2)
                    | 'p' -> Some(if t.Hour < 12 then "AM" else "PM")
                    | 'S' -> Some(pad t.Second 2)
                    | 'u' -> Some(string (if t.DayOfWeek = DayOfWeek.Sunday then 7 else int t.DayOfWeek))
                    | 'w' -> Some(string (int t.DayOfWeek))
                    | 'x' -> Some(sprintf "%s/%s/%s" (two t.Month) (two t.Day) (two (t.Year % 100)))
                    | 'X' -> Some(sprintf "%s:%s:%s" (two t.Hour) (two t.Minute) (two t.Second))
                    | 'y' -> Some(pad (t.Year % 100) 2)
                    | 'Y' -> Some(string t.Year)
                    | 'z' | 'Z' -> Some ""
                    | '%' -> Some "%"
                    | _ -> None
                match text with
                | Some s ->
                    sb.Append s |> ignore
                    i <- i + (if noPad then 3 else 2)
                | None ->
                    sb.Append c |> ignore
                    i <- i + 1
            else
                sb.Append c |> ignore
                i <- i + 1
        sb.ToString()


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

        let rec arg (a: Arguments) (index: int) (name: string) =
            match a.Named |> List.tryFind (fun (n, _) -> n = name) with
            | Some(_, v) -> ValueSome v
            | None -> if index >= 0 && index < a.Positional.Length then ValueSome a.Positional.[index] else ValueNone

        and argOr (a: Arguments) index name (fallback: Value) = match arg a index name with ValueSome v -> v | ValueNone -> fallback

        and intArg (a: Arguments) index name (fallback: int) =
            match arg a index name with
            | ValueSome(Int i) -> int (Checked.int32 i)
            | ValueSome(Bool b) -> (if b then 1 else 0)
            | ValueSome(Null | Undefined _) | ValueNone -> fallback
            | ValueSome other -> fail $"expected an integer, got %s{Value.typeName other}"

        and stringArg (a: Arguments) index name =
            match arg a index name with
            | ValueSome(Str s) -> Some s
            | ValueSome(Null | Undefined _) | ValueNone -> None
            | ValueSome other -> fail $"expected a string, got %s{Value.typeName other}"

        and boolArg (a: Arguments) index name fallback =
            match arg a index name with
            | ValueSome v -> Value.truthy v
            | ValueNone -> fallback

        and undefinedError (v: Value) : 'a =
            match v with
            | Undefined n -> fail $"'%s{n}' is undefined"
            | _ -> fail "undefined value"

        /// The code points of a string, each with its provenance.
        and characters (s: JString) =
            let t = s.Text
            let result = ResizeArray<Value>(t.Length)
            let mutable i = 0
            while i < t.Length do
                let n = if Char.IsSurrogatePair(t, i) then 2 else 1
                result.Add(Str(s.Sub(i, n)))
                i <- i + n
            result.ToArray()

        /// Iterating a value (for loops and filters).
        and iterate (v: Value) : Value[] =
            match v with
            | Items l -> l
            | Dict d -> Seq.toArray d.Keys
            | Str s -> characters s
            | Undefined _ -> Array.empty
            | other -> fail $"'%s{Value.typeName other}' object is not iterable"

        and length (v: Value) =
            match v with
            | Str s -> s.CodePoints
            | Items l -> l.Length
            | Dict d -> d.Count
            | Undefined _ -> 0
            | other -> fail $"object of type '%s{Value.typeName other}' has no len()"

        and keyText (v: Value) =
            match v with
            | Str s -> s.Text
            | other -> Value.toText other

        and contains (container: Value) (item: Value) =
            match container with
            | Str c ->
                match item with
                | Str i -> c.Text.Contains(i.Text, StringComparison.Ordinal)
                | other -> fail $"'in <string>' requires string as left operand, not %s{Value.typeName other}"
            | Items l -> l |> Array.exists (Value.equals item)
            | Dict d -> d.ContainsKey item
            | Undefined _ -> false
            | other -> fail $"argument of type '%s{Value.typeName other}' is not iterable"

        /// Python slice indices over a sequence of <paramref name="n"/> items.
        and sliceIndices (n: int) (start: Value) (stop: Value) (step: Value) =
            let opt v =
                match v with
                | Int i -> ValueSome(int (max -2147483648L (min 2147483647L i)))
                | Bool b -> ValueSome(if b then 1 else 0)
                | Null | Undefined _ -> ValueNone
                | other -> fail $"slice indices must be integers or None, not %s{Value.typeName other}"
            let step = defaultValueArg (opt step) 1
            if step = 0 then fail "slice step cannot be zero"
            let clamp (v: int) (low: int) (high: int) = max low (min high v)
            let norm v low high = if v < 0 then clamp (v + n) low high else clamp v low high
            if step > 0 then
                let a = match opt start with ValueSome s -> norm s 0 n | ValueNone -> 0
                let b = match opt stop with ValueSome s -> norm s 0 n | ValueNone -> n
                struct (a, b, step)
            else
                let a = match opt start with ValueSome s -> norm s -1 (n - 1) | ValueNone -> n - 1
                let b = match opt stop with ValueSome s -> norm s -1 (n - 1) | ValueNone -> -1
                struct (a, b, step)

        and sliceItems (items: 'T[]) (start: Value) (stop: Value) (step: Value) =
            let struct (a, b, k) = sliceIndices items.Length start stop step
            let result = ResizeArray<'T>()
            let mutable i = a
            while (k > 0 && i < b) || (k < 0 && i > b) do
                result.Add items.[i]
                i <- i + k
            result.ToArray()

        and slice (v: Value) (start: Value) (stop: Value) (step: Value) =
            match v with
            | PyList l -> PyList(sliceItems l start stop step)
            | PyTuple l -> PyTuple(sliceItems l start stop step)
            | Str s ->
                match step with
                | Null | Undefined _ | Int 1L ->
                    // A plain range is one substring.
                    let struct (a, b, _) = sliceIndices s.CodePoints start stop (Int 1L)
                    let x = s.OffsetOf a
                    let y = s.OffsetOf(max a b)
                    Str(s.Sub(x, y - x))
                | _ ->
                    let out = JStringBuilder()
                    for c in sliceItems (characters s) start stop step do
                        match c with
                        | Str piece -> out.Append piece
                        | _ -> ()
                    Str(out.ToJString())
            | Undefined _ -> undefinedError v
            | other -> fail $"'%s{Value.typeName other}' object is not subscriptable"

        and getItem (o: Value) (key: Value) =
            match o, key with
            | Undefined _, _ -> undefinedError o
            | Items l, (Int _ | Bool _) ->
                let i = match key with Int i -> i | Bool b -> (if b then 1L else 0L) | _ -> 0L
                let i = if i < 0L then i + int64 l.Length else i
                if i >= 0L && i < int64 l.Length then l.[int i] else Undefined $"%s{Value.typeName o} index"
            | Str s, Int i ->
                let n = int64 s.CodePoints
                let i = if i < 0L then i + n else i
                if i >= 0L && i < n then
                    let x = s.OffsetOf(int i)
                    Str(s.Sub(x, (if Char.IsSurrogatePair(s.Text, x) then 2 else 1)))
                else Undefined "string index"
            | Dict d, _ ->
                match d.TryFind key with
                | ValueSome v -> v
                | ValueNone -> (match key with Str k -> getAttr o k.Text | _ -> Undefined(keyText key))
            | _, Str k -> getAttr o k.Text
            | _ -> Undefined(keyText key)

        and getAttr (o: Value) (name: string) : Value =
            match o with
            | Undefined _ -> undefinedError o
            | Dict d ->
                match name with
                | "items" -> Function(fun _ -> PyList(d.Pairs |> Seq.map (fun (k, v) -> PyTuple [| k; v |]) |> Seq.toArray))
                | "keys" -> Function(fun _ -> PyList(Seq.toArray d.Keys))
                | "values" -> Function(fun _ -> PyList(d.Pairs |> Seq.map snd |> Seq.toArray))
                | "get" ->
                    Function(fun a ->
                        match d.TryFind(argOr a 0 "key" Null) with
                        | ValueSome v -> v
                        | ValueNone -> argOr a 1 "default" Null)
                | "copy" -> Function(fun _ -> o)
                | _ ->
                    match d.TryFindName name with
                    | ValueSome v -> v
                    | ValueNone -> Undefined name
            | Namespace n ->
                match n.TryFind name with
                | ValueSome v -> v
                | ValueNone -> Undefined name
            | Str s -> stringMethod s name
            | Items l ->
                match name with
                | "count" -> Function(fun a -> let x = argOr a 0 "x" Null in Int(int64 (l |> Array.filter (Value.equals x) |> Array.length)))
                | "index" ->
                    Function(fun a ->
                        let x = argOr a 0 "x" Null
                        match Array.tryFindIndex (Value.equals x) l with
                        | Some i -> Int(int64 i)
                        | None -> fail "value is not in list")
                | _ -> Undefined name
            | _ -> Undefined name

        /// Python's start/end arguments of str methods, as UTF-16 offsets; None when start lies
        /// past the end (Python then fails every match, even of an empty string).
        and window (text: string) (a: Arguments) (startIndex: int) =
            let n = Value.codePoints text
            let norm (v: int) = if v < 0 then max 0 (v + n) else v
            let start = norm (intArg a startIndex "start" 0)
            let stop = min n (norm (intArg a (startIndex + 1) "end" n))
            if start > n then None
            else Some(struct (Value.offsetOf text start, Value.offsetOf text (max start stop)))

        and stringMethod (s: JString) (name: string) : Value =
            let text = s.Text
            let mapped (f: string -> string) = Function(fun _ -> Str(s.Mapped(f text)))
            let cased () = text |> Seq.exists (fun c -> Char.IsUpper c || Char.IsLower c)
            let predicate (f: char -> bool) = Function(fun _ -> Bool(text.Length > 0 && text |> Seq.forall f))
            let affixes (a: Arguments) =
                match arg a 0 "prefix" with
                | ValueSome(Str p) -> [ p.Text ]
                | ValueSome(PyTuple l) -> l |> Array.map (function Str p -> p.Text | other -> fail $"tuple for startswith/endswith must only contain str, not %s{Value.typeName other}") |> List.ofArray
                | ValueSome other -> fail $"startswith/endswith first arg must be str or a tuple of str, not %s{Value.typeName other}"
                | ValueNone -> fail "startswith/endswith take at least 1 argument"
            let partition (fromRight: bool) =
                Function(fun a ->
                    let sep = (stringArg a 0 "sep" |> Option.defaultWith (fun () -> fail "partition needs a separator")).Text
                    if sep.Length = 0 then fail "empty separator"
                    let i = if fromRight then text.LastIndexOf(sep, StringComparison.Ordinal) else text.IndexOf(sep, StringComparison.Ordinal)
                    let empty = Str JString.Empty
                    if i < 0 then (if fromRight then PyTuple [| empty; empty; Str s |] else PyTuple [| Str s; empty; empty |])
                    else PyTuple [| Str(s.Sub(0, i)); Str(s.Sub(i, sep.Length)); Str(s.Sub(i + sep.Length, text.Length - i - sep.Length)) |])
            match name with
            | "strip" -> Function(fun a -> Str(PyString.strip s (stringArg a 0 "chars" |> Option.map (fun c -> c.Text)) true true))
            | "lstrip" -> Function(fun a -> Str(PyString.strip s (stringArg a 0 "chars" |> Option.map (fun c -> c.Text)) true false))
            | "rstrip" -> Function(fun a -> Str(PyString.strip s (stringArg a 0 "chars" |> Option.map (fun c -> c.Text)) false true))
            | "split" | "rsplit" ->
                Function(fun a ->
                    let sep = stringArg a 0 "sep" |> Option.map (fun c -> c.Text)
                    PyList(PyString.split s sep (intArg a 1 "maxsplit" -1) (name = "rsplit") |> List.map Str |> Array.ofList))
            | "splitlines" -> Function(fun a -> PyList(PyString.splitLines s (boolArg a 0 "keepends" false) |> List.map Str |> Array.ofList))
            | "partition" -> partition false
            | "rpartition" -> partition true
            | "startswith" | "endswith" ->
                Function(fun a ->
                    let candidates = affixes a
                    match window text a 1 with
                    | None -> Bool false
                    | Some(struct (x, y)) ->
                        let w = text.Substring(x, y - x)
                        Bool(candidates |> List.exists (fun p -> if name = "startswith" then w.StartsWith(p, StringComparison.Ordinal) else w.EndsWith(p, StringComparison.Ordinal))))
            | "upper" -> mapped (fun t -> t.ToUpperInvariant())
            | "lower" | "casefold" -> mapped (fun t -> t.ToLowerInvariant())
            | "title" -> mapped PyString.title
            | "capitalize" -> mapped PyString.capitalize
            | "swapcase" -> mapped PyString.swapCase
            | "replace" ->
                Function(fun a ->
                    let o = defaultArg (stringArg a 0 "old") JString.Empty
                    let n = defaultArg (stringArg a 1 "new") JString.Empty
                    Str(PyString.replace s o n (intArg a 2 "count" -1)))
            | "find" | "index" | "rfind" | "rindex" ->
                Function(fun a ->
                    let sub = (defaultArg (stringArg a 0 "sub") JString.Empty).Text
                    let found =
                        match window text a 1 with
                        | None -> -1
                        | Some(struct (x, y)) ->
                            let w = text.Substring(x, y - x)
                            let i = if name.StartsWith 'r' then w.LastIndexOf(sub, StringComparison.Ordinal) else w.IndexOf(sub, StringComparison.Ordinal)
                            if i < 0 then -1 else Value.codePointAt text (x + i)
                    if found < 0 && name.EndsWith "index" then fail "substring not found"
                    Int(int64 found))
            | "count" ->
                Function(fun a ->
                    let sub = (defaultArg (stringArg a 0 "sub") JString.Empty).Text
                    match window text a 1 with
                    | None -> Int 0L
                    | Some(struct (x, y)) ->
                        let w = text.Substring(x, y - x)
                        if sub.Length = 0 then Int(int64 (Value.codePoints w + 1))
                        else
                            let mutable n = 0L
                            let mutable i = w.IndexOf(sub, StringComparison.Ordinal)
                            while i >= 0 do
                                n <- n + 1L
                                i <- w.IndexOf(sub, i + sub.Length, StringComparison.Ordinal)
                            Int n)
            | "join" ->
                Function(fun a ->
                    let out = JStringBuilder()
                    iterate (argOr a 0 "iterable" (PyList Array.empty))
                    |> Array.iteri (fun i item ->
                        if i > 0 then out.Append s
                        match item with
                        | Str x -> out.Append x
                        | other -> fail $"sequence item %d{i}: expected str instance, %s{Value.typeName other} found")
                    Str(out.ToJString()))
            | "removeprefix" ->
                Function(fun a ->
                    let p = (defaultArg (stringArg a 0 "prefix") JString.Empty).Text
                    Str(if p.Length > 0 && text.StartsWith(p, StringComparison.Ordinal) then s.Sub(p.Length, text.Length - p.Length) else s))
            | "removesuffix" ->
                Function(fun a ->
                    let p = (defaultArg (stringArg a 0 "suffix") JString.Empty).Text
                    Str(if p.Length > 0 && text.EndsWith(p, StringComparison.Ordinal) then s.Sub(0, text.Length - p.Length) else s))
            | "ljust" | "rjust" | "center" | "zfill" ->
                Function(fun a ->
                    let width = intArg a 0 "width" 0
                    let fill =
                        if name = "zfill" then JString.Control "0"
                        else
                            match stringArg a 1 "fillchar" with
                            | None -> JString.Control " "
                            | Some f when Value.codePoints f.Text = 1 -> f
                            | Some _ -> fail "The fill character must be exactly one character long"
                    let n = Value.codePoints text
                    if width <= n then Str s
                    else
                        let total = width - n
                        let left, right =
                            match name with
                            | "ljust" -> 0, total
                            | "rjust" | "zfill" -> total, 0
                            | _ -> let l = total / 2 + (total &&& width &&& 1) in l, total - l
                        let out = JStringBuilder()
                        let pad k = for _ in 1 .. k do out.Append fill
                        if name = "zfill" && text.Length > 0 && (text.[0] = '-' || text.[0] = '+') then
                            out.Append(s.Sub(0, 1))
                            pad left
                            out.Append(s.Sub(1, text.Length - 1))
                        else
                            pad left
                            out.Append s
                            pad right
                        Str(out.ToJString()))
            | "isdigit" | "isdecimal" | "isnumeric" -> predicate Char.IsDigit
            | "isalpha" -> predicate Char.IsLetter
            | "isalnum" -> predicate Char.IsLetterOrDigit
            | "isspace" -> predicate PyString.isSpace
            | "islower" -> Function(fun _ -> Bool(cased () && not (text |> Seq.exists Char.IsUpper)))
            | "isupper" -> Function(fun _ -> Bool(cased () && not (text |> Seq.exists Char.IsLower)))
            | "format" -> Function(fun a -> Str(formatBraces s a))
            | _ -> Undefined name

        /// str.format with automatic and explicit field numbers and keyword fields.
        and formatBraces (s: JString) (a: Arguments) =
            let text = s.Text
            let out = JStringBuilder()
            let mutable i = 0
            let mutable auto = 0
            let mutable literalStart = 0
            let flush upTo = out.Append(s.Sub(literalStart, upTo - literalStart))
            while i < text.Length do
                if (text.[i] = '{' || text.[i] = '}') && i + 1 < text.Length && text.[i + 1] = text.[i] then
                    flush (i + 1)
                    i <- i + 2
                    literalStart <- i
                elif text.[i] = '{' then
                    flush i
                    let close = text.IndexOf('}', i)
                    if close < 0 then fail "single '{' encountered in format string"
                    let field = text.Substring(i + 1, close - i - 1)
                    let fieldName = match field.IndexOf ':' with -1 -> field | k -> field.Substring(0, k)
                    let value =
                        if fieldName = "" then
                            let v = if auto < a.Positional.Length then a.Positional.[auto] else fail "replacement index out of range"
                            auto <- auto + 1
                            v
                        else
                            match Int32.TryParse fieldName with
                            | true, k when k < a.Positional.Length -> a.Positional.[k]
                            | true, _ -> fail "replacement index out of range"
                            | _ ->
                                match a.Named |> List.tryFind (fun (n, _) -> n = fieldName) with
                                | Some(_, v) -> v
                                | None -> fail $"KeyError: '%s{fieldName}'"
                    out.Append(Value.toJString value)
                    i <- close + 1
                    literalStart <- i
                elif text.[i] = '}' then fail "single '}' encountered in format string"
                else i <- i + 1
            flush text.Length
            out.ToJString()

        /// printf-style formatting ("%s" % x and the format filter): flags - + space 0 #, width,
        /// precision, conversions s r a d i u x X o c f F e E g G and %%.
        and percentFormat (s: JString) (values: Value[]) =
            let text = s.Text
            let out = JStringBuilder()
            let mutable i = 0
            let mutable k = 0
            let mutable literalStart = 0
            let next () =
                if k >= values.Length then fail "not enough arguments for format string"
                k <- k + 1
                values.[k - 1]
            let number (v: Value) =
                match v with
                | Int n -> float n
                | Float f -> f
                | Bool b -> (if b then 1.0 else 0.0)
                | other -> fail $"must be real number, not %s{Value.typeName other}"
            let integer (v: Value) =
                match v with
                | Int n -> n
                | Bool b -> (if b then 1L else 0L)
                | Float f -> int64 (Math.Truncate f)
                | other -> fail $"%%d format: a real number is required, not %s{Value.typeName other}"
            while i < text.Length do
                if text.[i] = '%' then
                    out.Append(s.Sub(literalStart, i - literalStart))
                    let mutable j = i + 1
                    let flags = StringBuilder()
                    while j < text.Length && "-+ 0#".IndexOf text.[j] >= 0 do
                        flags.Append text.[j] |> ignore
                        j <- j + 1
                    let readNumber () =
                        let start = j
                        while j < text.Length && Char.IsDigit text.[j] do j <- j + 1
                        if j > start then Some(int (text.Substring(start, j - start))) else None
                    let width = readNumber ()
                    let precision =
                        if j < text.Length && text.[j] = '.' then
                            j <- j + 1
                            Some(defaultArg (readNumber ()) 0)
                        else None
                    if j >= text.Length then fail "incomplete format"
                    let f = flags.ToString()
                    let leftAlign = f.Contains '-'
                    let zero = f.Contains '0' && not leftAlign
                    let sign (negative: bool) = if negative then "-" elif f.Contains '+' then "+" elif f.Contains ' ' then " " else ""
                    let numeric (negative: bool) (digits: string) =
                        let sg = sign negative
                        match width with
                        | Some w when zero && sg.Length + digits.Length < w -> sg + digits.PadLeft(w - sg.Length, '0')
                        | _ -> sg + digits
                    let piece: JString =
                        match text.[j] with
                        | '%' -> JString.Control "%"
                        | 's' | 'r' | 'a' ->
                            let v = next ()
                            let t = if text.[j] = 's' then Value.toJString v else JString.Derived(Value.repr v, Value.hasData v)
                            match precision with
                            | Some p when p < t.Length -> t.Sub(0, p)
                            | _ -> t
                        | 'd' | 'i' | 'u' ->
                            let n = integer (next ())
                            JString.Control(numeric (n < 0L) (string (abs n)))
                        | 'x' | 'X' | 'o' ->
                            let n = integer (next ())
                            let digits =
                                match text.[j] with
                                | 'o' -> Convert.ToString(abs n, 8)
                                | 'x' -> (abs n).ToString("x", CultureInfo.InvariantCulture)
                                | _ -> (abs n).ToString("X", CultureInfo.InvariantCulture)
                            let prefix = if f.Contains '#' then (match text.[j] with 'o' -> "0o" | 'x' -> "0x" | _ -> "0X") else ""
                            JString.Control(numeric (n < 0L) (prefix + digits))
                        | 'c' ->
                            match next () with
                            | Int n -> JString.Control(Char.ConvertFromUtf32(int n))
                            | Str c when Value.codePoints c.Text = 1 -> c
                            | _ -> fail "%c requires an int or a single character"
                        | 'f' | 'F' | 'e' | 'E' | 'g' | 'G' as conversion ->
                            let x = number (next ())
                            let p = defaultArg precision 6
                            let body =
                                if Double.IsNaN x then "nan"
                                elif Double.IsInfinity x then "inf"
                                else
                                    let a = abs x
                                    match conversion with
                                    | 'f' | 'F' -> a.ToString("F" + string p, CultureInfo.InvariantCulture)
                                    | 'e' | 'E' ->
                                        let m = a.ToString((if conversion = 'e' then "e" else "E") + string p, CultureInfo.InvariantCulture)
                                        // .NET writes three exponent digits; Python writes at least two.
                                        let e = m.IndexOfAny [| 'e'; 'E' |]
                                        let exponent = int (m.Substring(e + 1))
                                        m.Substring(0, e + 1) + (if exponent < 0 then "-" else "+") + (abs exponent).ToString("00", CultureInfo.InvariantCulture)
                                    | _ ->
                                        let p = max 1 p
                                        let exponent = if a = 0.0 then 0 else int (Math.Floor(Math.Log10 a))
                                        if exponent < -4 || exponent >= p then
                                            let m = a.ToString((if conversion = 'g' then "e" else "E") + string (p - 1), CultureInfo.InvariantCulture)
                                            let e = m.IndexOfAny [| 'e'; 'E' |]
                                            let mantissa = m.Substring(0, e)
                                            let mantissa = if f.Contains '#' || not (mantissa.Contains '.') then mantissa else mantissa.TrimEnd('0').TrimEnd('.')
                                            let ex = int (m.Substring(e + 1))
                                            mantissa + string m.[e] + (if ex < 0 then "-" else "+") + (abs ex).ToString("00", CultureInfo.InvariantCulture)
                                        else
                                            let fixedText = a.ToString("F" + string (max 0 (p - 1 - exponent)), CultureInfo.InvariantCulture)
                                            if f.Contains '#' || not (fixedText.Contains '.') then fixedText else fixedText.TrimEnd('0').TrimEnd('.')
                            JString.Control(numeric (x < 0.0 || (x = 0.0 && 1.0 / x < 0.0)) (if conversion = 'F' || conversion = 'E' || conversion = 'G' then body.ToUpperInvariant() else body))
                        | other -> fail $"unsupported format character '%c{other}'"
                    let padded =
                        match width with
                        | Some w when Value.codePoints piece.Text < w ->
                            let pad = JString.Control(String(' ', w - Value.codePoints piece.Text))
                            if leftAlign then JString.Concat(piece, pad) else JString.Concat(pad, piece)
                        | _ -> piece
                    out.Append padded
                    i <- j + 1
                    literalStart <- i
                else i <- i + 1
            if k < values.Length then fail "not all arguments converted during string formatting"
            out.Append(s.Sub(literalStart, text.Length - literalStart))
            out.ToJString()

        and number (v: Value) =
            match v with
            | Int i -> ValueSome(float i)
            | Float f -> ValueSome f
            | Bool b -> ValueSome(if b then 1.0 else 0.0)
            | _ -> ValueNone

        and asInt (v: Value) =
            match v with
            | Int i -> ValueSome i
            | Bool b -> ValueSome(if b then 1L else 0L)
            | _ -> ValueNone

        /// Integer power by squaring; overflow is an error (Python would switch to big integers).
        and power (b: int64) (e: int64) =
            let mutable result = 1L
            let mutable x = b
            let mutable n = e
            while n > 0L do
                if n &&& 1L = 1L then result <- Checked.(*) result x
                n <- n >>> 1
                if n > 0L then x <- Checked.(*) x x
            result

        and repeat (x: JString) (n: int64) =
            let out = JStringBuilder()
            if n > 0L && x.Length > 0 then
                // The longest string .NET holds.
                if n > int64 (0x3FFFFFDF / x.Length) then fail "string repetition too large"
                for _ in 1L .. n do out.Append x
            out.ToJString()

        and binary (op: BinaryOp) (a: Value) (b: Value) : Value =
            match a, b with
            | Undefined _, _ when op <> BinaryOp.Concat -> undefinedError a
            | _, Undefined _ when op <> BinaryOp.Concat -> undefinedError b
            | _ ->
            let typeError () = fail $"unsupported operand types for %A{op}: '%s{Value.typeName a}' and '%s{Value.typeName b}'"
            match op with
            | BinaryOp.Concat ->
                let out = JStringBuilder()
                out.Append(Value.toJString a)
                out.Append(Value.toJString b)
                Str(out.ToJString())
            | BinaryOp.Add ->
                match a, b with
                | Str x, Str y -> Str(JString.Concat(x, y))
                | PyList x, PyList y -> PyList(Array.append x y)
                | PyTuple x, PyTuple y -> PyTuple(Array.append x y)
                | _ ->
                    match asInt a, asInt b with
                    | ValueSome x, ValueSome y -> Int(Checked.(+) x y)
                    | _ ->
                        match number a, number b with
                        | ValueSome x, ValueSome y -> Float(x + y)
                        | _ -> typeError ()
            | BinaryOp.Multiply ->
                match a, b with
                | Str x, (Int _ | Bool _) -> Str(repeat x (defaultValueArg (asInt b) 0L))
                | (Int _ | Bool _), Str x -> Str(repeat x (defaultValueArg (asInt a) 0L))
                | Items x, (Int _ | Bool _)
                | (Int _ | Bool _), Items x ->
                    let n = max 0L (defaultValueArg (asInt (match a with Items _ -> b | _ -> a)) 0L)
                    let items =
                        if n = 0L || x.Length = 0 then Array.empty
                        elif n > int64 (Array.MaxLength / x.Length) then fail "list repetition too large"
                        else
                            let items = Array.zeroCreate<Value> (int n * x.Length)
                            for k in 0 .. int n - 1 do Array.blit x 0 items (k * x.Length) x.Length
                            items
                    match a, b with
                    | PyTuple _, _ | _, PyTuple _ -> PyTuple items
                    | _ -> PyList items
                | _ ->
                    match asInt a, asInt b with
                    | ValueSome x, ValueSome y -> Int(Checked.(*) x y)
                    | _ ->
                        match number a, number b with
                        | ValueSome x, ValueSome y -> Float(x * y)
                        | _ -> typeError ()
            | BinaryOp.Modulo when (match a with Str _ -> true | _ -> false) ->
                let s = match a with Str s -> s | _ -> JString.Empty
                let values = match b with PyTuple l -> l | other -> [| other |]
                Str(percentFormat s values)
            | _ ->
                match asInt a, asInt b, number a, number b with
                | ValueSome x, ValueSome y, _, _ when op <> BinaryOp.Divide && not (op = BinaryOp.Power && y < 0L) ->
                    match op with
                    | BinaryOp.Subtract -> Int(Checked.(-) x y)
                    | BinaryOp.FloorDivide ->
                        if y = 0L then fail "integer division or modulo by zero"
                        let q = x / y
                        Int(if (x % y <> 0L) && ((x < 0L) <> (y < 0L)) then q - 1L else q)
                    | BinaryOp.Modulo ->
                        if y = 0L then fail "integer division or modulo by zero"
                        let m = x % y
                        Int(if m <> 0L && ((m < 0L) <> (y < 0L)) then m + y else m)
                    | _ -> Int(power x y)
                | _, _, ValueSome x, ValueSome y ->
                    match op with
                    | BinaryOp.Subtract -> Float(x - y)
                    | BinaryOp.Divide ->
                        if y = 0.0 then fail "division by zero"
                        Float(x / y)
                    | BinaryOp.FloorDivide ->
                        if y = 0.0 then fail "float floor division by zero"
                        Float(Math.Floor(x / y))
                    | BinaryOp.Modulo ->
                        if y = 0.0 then fail "float modulo"
                        let m = x % y
                        Float(if m <> 0.0 && ((m < 0.0) <> (y < 0.0)) then m + y else m)
                    | _ -> Float(Math.Pow(x, y))
                | _ -> typeError ()

        and compareOp (op: CompareOp) (a: Value) (b: Value) =
            match op with
            | CompareOp.Equal -> Value.equals a b
            | CompareOp.NotEqual -> not (Value.equals a b)
            | CompareOp.Less -> Value.compareValues a b < 0
            | CompareOp.LessEqual -> Value.compareValues a b <= 0
            | CompareOp.Greater -> Value.compareValues a b > 0
            | CompareOp.GreaterEqual -> Value.compareValues a b >= 0
            | CompareOp.In -> contains b a
            | CompareOp.NotIn -> not (contains b a)

        and callValue (f: Value) (a: Arguments) =
            match f with
            | Function fn -> fn a
            | Undefined _ -> undefinedError f
            | other -> fail $"'%s{Value.typeName other}' object is not callable"

        and test (name: string) (v: Value) (args: Value list) : bool =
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

        and arguments (frame: Frame) (positional: Expr list) (named: (string * Expr) list) =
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
