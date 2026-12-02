namespace Llama3.Core.Jinja

open System
open System.Globalization
open System.Text

/// The operations of the Jinja runtime on values, as Python and Jinja2 define them: call
/// arguments, iteration, length, membership, indexing and slicing (by code point), attributes and
/// the methods of dicts, lists and strings, str.format and printf-style formatting, the arithmetic
/// and comparison operators, and calling a value. Stateless: they read and build values; calling a
/// value runs the callee (a macro runs with its template's render state).
module internal JinjaOperations =

    let private fail msg = Value.fail msg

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
