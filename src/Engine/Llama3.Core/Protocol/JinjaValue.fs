namespace Llama3.Core.Jinja

open System
open System.Collections.Generic
open System.Globalization
open System.Text

/// A template could not be parsed or rendered (including <c>raise_exception</c> in the template).
type TemplateException(message: string) =
    inherit Exception(message)

/// A string whose characters remember where they came from. Ranges marked as data were produced
/// from message content (or derived from it); everything else is template text. Only template text
/// may later be read as control-token markup, so user content can never forge a control token.
///
/// Invariant: <c>Data</c> holds half-open UTF-16 ranges, sorted, disjoint and non-adjacent, all
/// inside the text.
[<Sealed>]
type JString private (text: string, data: struct (int * int)[]) =
    static let empty = JString("", Array.empty)
    // Code points, counted once: length and indexing are O(1) for strings without surrogates.
    let mutable codePoints = -1

    member _.Text = text
    member _.Data = data
    member _.HasData = data.Length > 0
    member _.Length = text.Length

    /// Number of code points (Python's len), computed once.
    member _.CodePoints =
        if codePoints < 0 then
            let mutable n = 0
            let mutable i = 0
            while i < text.Length do
                i <- i + (if Char.IsSurrogatePair(text, i) then 2 else 1)
                n <- n + 1
            codePoints <- n
        codePoints

    /// UTF-16 offset of code point <paramref name="cp"/> (clamped to the end): O(1) when the
    /// string has no surrogate pairs.
    member this.OffsetOf(cp: int) =
        if this.CodePoints = text.Length then max 0 (min cp text.Length)
        else
            let mutable i = 0
            let mutable n = 0
            while n < cp && i < text.Length do
                i <- i + (if Char.IsSurrogatePair(text, i) then 2 else 1)
                n <- n + 1
            i

    static member Empty = empty
    /// Template text.
    static member Control(text: string) = if text.Length = 0 then empty else JString(text, Array.empty)
    /// Text that comes from message content.
    static member OfData(text: string) = if text.Length = 0 then empty else JString(text, [| struct (0, text.Length) |])
    /// A result whose characters do not map back to positions of its source: all data when any
    /// input was data.
    static member Derived(text: string, tainted: bool) = if tainted then JString.OfData text else JString.Control text
    /// Data except the given character ranges, which are template text (any order, clipped to
    /// the text).
    static member DataExcept(text: string, control: (int * int) seq) =
        let marks = Array.zeroCreate<bool> text.Length
        for (a, b) in control do
            for i in max 0 a .. min text.Length b - 1 do marks.[i] <- true
        let ranges = ResizeArray<struct (int * int)>()
        let mutable i = 0
        while i < text.Length do
            if marks.[i] then i <- i + 1
            else
                let start = i
                while i < text.Length && not marks.[i] do i <- i + 1
                ranges.Add(struct (start, i))
        JString(text, ranges.ToArray())

    /// A string with the given data ranges (already sorted, disjoint and non-adjacent).
    static member internal OfRanges(text: string, ranges: struct (int * int)[]) = JString(text, ranges)
    /// Same-length transformation of this string (case mapping): the ranges carry over.
    member _.Mapped(newText: string) =
        if newText.Length = text.Length then JString(newText, data) else JString.Derived(newText, data.Length > 0)

    /// Characters [start, start + length).
    member this.Sub(start: int, length: int) =
        if start = 0 && length = text.Length then this
        elif length <= 0 then empty
        else
            let stop = start + length
            let ranges = ResizeArray<struct (int * int)>()
            for struct (a, b) in data do
                let a' = max a start
                let b' = min b stop
                if a' < b' then ranges.Add(struct (a' - start, b' - start))
            JString(text.Substring(start, length), ranges.ToArray())

    static member Concat(a: JString, b: JString) =
        if a.Length = 0 then b
        elif b.Length = 0 then a
        else
            let ranges = ResizeArray<struct (int * int)>(a.Data)
            let shift = a.Length
            for struct (x, y) in b.Data do
                let x' = x + shift
                let y' = y + shift
                if ranges.Count > 0 && (let struct (_, q) = ranges.[ranges.Count - 1] in q = x') then
                    let struct (p, _) = ranges.[ranges.Count - 1]
                    ranges.[ranges.Count - 1] <- struct (p, y')
                else ranges.Add(struct (x', y'))
            JString(a.Text + b.Text, ranges.ToArray())

    /// Calls <paramref name="f"/> on each maximal run of template text or data, in order.
    member _.Segments(f: string -> bool -> unit) =
        let mutable at = 0
        for struct (a, b) in data do
            if a > at then f (text.Substring(at, a - at)) false
            f (text.Substring(a, b - a)) true
            at <- b
        if at < text.Length then f (text.Substring at) false

    override _.ToString() = text

/// Accumulates rendered output, keeping the provenance of every character.
[<Sealed>]
type JStringBuilder() =
    let text = StringBuilder()
    let ranges = ResizeArray<struct (int * int)>()

    member _.Length = text.Length

    member _.Append(s: JString) =
        let shift = text.Length
        for struct (a, b) in s.Data do
            let a' = a + shift
            let b' = b + shift
            if ranges.Count > 0 && (let struct (_, q) = ranges.[ranges.Count - 1] in q = a') then
                let struct (p, _) = ranges.[ranges.Count - 1]
                ranges.[ranges.Count - 1] <- struct (p, b')
            else ranges.Add(struct (a', b'))
        text.Append(s.Text) |> ignore

    /// Append merges touching ranges, so the ranges are already in the form JString requires.
    member _.ToJString() = JString.OfRanges(text.ToString(), ranges.ToArray())

/// Arguments of a call: positional values and keyword arguments in source order.
type Arguments =
    { Positional: Value list
      Named: (string * Value) list }

    static member Empty = { Positional = []; Named = [] }

/// A value of the template language (Python semantics, as Jinja2 evaluates them).
and [<NoEquality; NoComparison>] Value =
    /// A missing name, attribute or item (its name, for messages).
    | Undefined of string
    | Null
    | Bool of bool
    | Int of int64
    | Float of float
    | Str of JString
    | PyList of Value[]
    /// An immutable sequence: prints as (a, b) and never equals a list, as in Python.
    | PyTuple of Value[]
    | Dict of JDict
    /// <c>namespace(...)</c>: the one mutable object (attributes assigned by <c>set ns.x</c>).
    | Namespace of JNamespace
    | Function of (Arguments -> Value)

/// Python equality and hashing, shared by the value functions and dictionary keys. Recursion is
/// bounded (a namespace can hold itself).
and [<AbstractClass; Sealed>] PyEquality private () =
    static member val MaxDepth = 256

    static member Equals(a: Value, b: Value, depth: int) : bool =
        if depth > PyEquality.MaxDepth then raise (TemplateException "values nested too deeply to compare")
        let num v =
            match v with
            | Int i -> float i
            | Float f -> f
            | Bool true -> 1.0
            | _ -> 0.0
        match a, b with
        | Int x, Int y -> x = y
        | (Int _ | Float _ | Bool _), (Int _ | Float _ | Bool _) -> num a = num b
        | Str x, Str y -> String.Equals(x.Text, y.Text, StringComparison.Ordinal)
        | Null, Null -> true
        | Undefined _, Undefined _ -> true
        | PyList x, PyList y
        | PyTuple x, PyTuple y -> x.Length = y.Length && Array.forall2 (fun p q -> PyEquality.Equals(p, q, depth + 1)) x y
        | Dict x, Dict y ->
            x.Count = y.Count
            && x.Pairs |> Seq.forall (fun (k, v) -> match y.TryFind k with ValueSome w -> PyEquality.Equals(v, w, depth + 1) | ValueNone -> false)
        | Namespace x, Namespace y -> obj.ReferenceEquals(x, y)
        | _ -> false

    /// Python's hash contract: equal values hash alike (1, 1.0 and True included).
    static member Hash(v: Value, depth: int) : int =
        if depth > PyEquality.MaxDepth then raise (TemplateException "values nested too deeply to hash")
        match v with
        | Null -> 0x5F3759DF
        | Bool b -> (if b then 1L else 0L).GetHashCode()
        | Int i -> i.GetHashCode()
        | Float f when Math.Floor f = f && abs f < 9.2e18 -> (int64 f).GetHashCode()
        | Float f -> f.GetHashCode()
        | Str s -> StringComparer.Ordinal.GetHashCode s.Text
        | PyTuple items -> items |> Array.fold (fun h x -> HashCode.Combine(h, PyEquality.Hash(x, depth + 1))) 17
        | other ->
            let name =
                match other with
                | PyList _ -> "list"
                | Dict _ -> "dict"
                | Namespace _ -> "Namespace"
                | Function _ -> "function"
                | _ -> "Undefined"
            raise (TemplateException $"unhashable type: '%s{name}'")

    static member Comparer =
        { new IEqualityComparer<Value> with
            member _.Equals(a, b) = PyEquality.Equals(a, b, 0)
            member _.GetHashCode v = PyEquality.Hash(v, 0) }

/// Insertion-ordered dictionary with Python keys (strings keep their provenance).
and [<Sealed>] JDict(entries: (Value * Value) seq) =
    let keys = ResizeArray<Value>()
    let map = Dictionary<Value, Value>(PyEquality.Comparer)

    do
        for (k, v) in entries do
            if not (map.ContainsKey k) then keys.Add k
            map.[k] <- v

    /// Keys that are template text (records the engine builds, loop objects).
    static member OfNames(entries: (string * Value) seq) = JDict(entries |> Seq.map (fun (k, v) -> Str(JString.Control k), v))

    member _.Keys = keys :> IReadOnlyList<Value>
    member _.Count = keys.Count

    member _.TryFind(key: Value) =
        match key with
        | Str _ | Int _ | Float _ | Bool _ | Null | PyTuple _ ->
            match map.TryGetValue key with
            | true, v -> ValueSome v
            | _ -> ValueNone
        | _ -> ValueNone

    member this.TryFindName(name: string) = this.TryFind(Str(JString.Control name))
    member this.ContainsKey(key: Value) = (this.TryFind key).IsSome
    member _.Pairs = keys |> Seq.map (fun k -> k, map.[k])

/// The attributes of a namespace object, in insertion order, each name with its provenance.
and [<Sealed>] JNamespace() =
    let names = ResizeArray<JString>()
    let map = Dictionary<string, Value>(StringComparer.Ordinal)

    member _.TryFind(name: string) =
        match map.TryGetValue name with
        | true, v -> ValueSome v
        | _ -> ValueNone

    member _.Set(name: JString, value: Value) =
        if not (map.ContainsKey name.Text) then names.Add name
        map.[name.Text] <- value

    member _.Pairs = names |> Seq.map (fun n -> n, map.[n.Text])

[<AutoOpen>]
module ValuePatterns =
    /// Lists and tuples alike.
    let (|Items|_|) (v: Value) =
        match v with
        | PyList l
        | PyTuple l -> Some l
        | _ -> None

module Value =

    let str (s: string) = Str(JString.Control s)
    let data (s: string) = Str(JString.OfData s)

    let fail (message: string) : 'a = raise (TemplateException message)

    let private deeper (depth: int) =
        if depth > PyEquality.MaxDepth then fail "value nested too deeply"
        depth + 1

    /// Python truthiness.
    let truthy v =
        match v with
        | Undefined _ | Null -> false
        | Bool b -> b
        | Int i -> i <> 0L
        | Float f -> f <> 0.0
        | Str s -> s.Length > 0
        | PyList l | PyTuple l -> l.Length > 0
        | Dict d -> d.Count > 0
        | Namespace _ | Function _ -> true

    /// Python's str.isspace for one UTF-16 unit (Unicode whitespace plus the separators 0x1C-0x1F).
    let isSpace (c: char) = Char.IsWhiteSpace c || (c >= '\u001c' && c <= '\u001f')

    /// The value of digit <paramref name="c"/> in bases up to 36 (36 for a character that is none).
    let private digitValue (c: char) =
        if c >= '0' && c <= '9' then int c - int '0'
        elif c >= 'a' && c <= 'z' then int c - int 'a' + 10
        elif c >= 'A' && c <= 'Z' then int c - int 'A' + 10
        else 36

    /// The value of decimal digit <paramref name="cp"/> (category Nd): Unicode places every
    /// decimal digit in runs of ten from 0 to 9, adjacent runs one after another.
    let private decimalValue (cp: int) =
        let mutable start = cp
        while start > 0 && Llama3.Core.Text.Unicode.generalCategory (start - 1) = Llama3.Core.Text.GeneralCategory.Nd do start <- start - 1
        (cp - start) % 10

    /// <paramref name="text"/> as CPython reads numbers (_PyUnicode_TransformDecimalAndSpaceToASCII,
    /// then the ASCII strip): ASCII below DEL kept, other whitespace a space, a decimal digit of any
    /// script its ASCII digit, anything else (an unpaired surrogate included) '?', which no number
    /// holds; then the ASCII whitespace (space, \t, \n, \v, \f, \r) at both ends removed.
    let private numberText (text: string) =
        let sb = StringBuilder(text.Length)
        let mutable i = 0
        while i < text.Length do
            let c = text.[i]
            if c < '\u007f' then
                sb.Append c |> ignore
                i <- i + 1
            else
                let cp, width =
                    if Char.IsHighSurrogate c && i + 1 < text.Length && Char.IsLowSurrogate text.[i + 1] then Char.ConvertToUtf32(c, text.[i + 1]), 2
                    elif Char.IsSurrogate c then -1, 1
                    else int c, 1
                if cp < 0 then sb.Append '?' |> ignore
                elif Llama3.Core.Text.Unicode.isWhiteSpace cp then sb.Append ' ' |> ignore
                elif Llama3.Core.Text.Unicode.generalCategory cp = Llama3.Core.Text.GeneralCategory.Nd then sb.Append(char (int '0' + decimalValue cp)) |> ignore
                else sb.Append '?' |> ignore
                i <- i + width
        let s = sb.ToString()
        let isAsciiSpace (c: char) = c = ' ' || (c >= '\t' && c <= '\r')
        let mutable a = 0
        let mutable b = s.Length
        while a < b && isAsciiSpace s.[a] do a <- a + 1
        while b > a && isAsciiSpace s.[b - 1] do b <- b - 1
        s.Substring(a, b - a)

    /// <paramref name="text"/> read as Python's int(text, base) (through numberText): whitespace
    /// around, a sign, the base's prefix (any of 0x, 0o, 0b for base 0, where a number without one
    /// is decimal and starts with 0 only when it is zero), digits up to the base (2 to 36) with
    /// single underscores between them or after the prefix. ValueNone when it is not one (an
    /// invalid base included); ValueSome None when it is one past int64.
    let internal pythonInt (text: string) (radix: int) : int64 option voption =
        if radix <> 0 && (radix < 2 || radix > 36) then ValueNone
        else
            let s = numberText text
            let mutable i = 0
            let negative = s.Length > 0 && s.[0] = '-'
            if s.Length > 0 && (s.[0] = '-' || s.[0] = '+') then i <- 1
            let mutable b = radix
            let mutable prefixed = false
            if s.Length - i >= 2 && s.[i] = '0' then
                let p = match Char.ToLowerInvariant s.[i + 1] with 'x' -> 16 | 'o' -> 8 | 'b' -> 2 | _ -> 0
                if p <> 0 && (radix = 0 || radix = p) then
                    b <- p
                    prefixed <- true
                    i <- i + 2
                    if i < s.Length && s.[i] = '_' then i <- i + 1
            if b = 0 then b <- 10
            let first = i
            let limit = if negative then 1UL <<< 63 else uint64 Int64.MaxValue
            let mutable magnitude = 0UL
            let mutable digits = 0
            let mutable ok = true
            let mutable afterUnderscore = false
            let mutable tooLarge = false
            let mutable nonZero = false
            while ok && i < s.Length do
                let c = s.[i]
                if c = '_' then
                    if digits = 0 || afterUnderscore then ok <- false else afterUnderscore <- true
                else
                    let d = digitValue c
                    if d >= b then ok <- false
                    else
                        digits <- digits + 1
                        afterUnderscore <- false
                        if d <> 0 then nonZero <- true
                        if not tooLarge then
                            if magnitude > (limit - uint64 d) / uint64 b then tooLarge <- true
                            else magnitude <- magnitude * uint64 b + uint64 d
                i <- i + 1
            if not ok || digits = 0 || afterUnderscore then ValueNone
            elif radix = 0 && not prefixed && s.[first] = '0' && nonZero then ValueNone
            elif tooLarge then ValueSome None
            elif negative then ValueSome(Some(if magnitude = (1UL <<< 63) then Int64.MinValue else -(int64 magnitude)))
            else ValueSome(Some(int64 magnitude))

    /// <paramref name="text"/> read as Python's float(text) (through numberText): whitespace
    /// around, a sign, inf, infinity or nan in any case, or a decimal number (digits, a point, an
    /// exponent) whose underscores each stand between two digits. ValueNone when it is not one.
    let internal pythonFloat (text: string) : float voption =
        let s = (numberText text).AsSpan()
        let body = if s.Length > 0 && (s.[0] = '-' || s.[0] = '+') then s.Slice 1 else s
        let negative = s.Length > 0 && s.[0] = '-'
        if body.Equals("inf".AsSpan(), StringComparison.OrdinalIgnoreCase) || body.Equals("infinity".AsSpan(), StringComparison.OrdinalIgnoreCase) then ValueSome(if negative then Double.NegativeInfinity else Double.PositiveInfinity)
        elif body.Equals("nan".AsSpan(), StringComparison.OrdinalIgnoreCase) then ValueSome Double.NaN
        else
            let mutable ok = s.Length > 0
            for k in 0 .. s.Length - 1 do
                if s.[k] = '_' && (k = 0 || k = s.Length - 1 || not (Char.IsAsciiDigit s.[k - 1]) || not (Char.IsAsciiDigit s.[k + 1])) then ok <- false
                elif not (Char.IsAsciiDigit s.[k] || s.[k] = '_' || s.[k] = '.' || s.[k] = 'e' || s.[k] = 'E' || s.[k] = '+' || s.[k] = '-') then ok <- false
            if not ok then ValueNone
            else
                match Double.TryParse(s.ToString().Replace("_", ""), NumberStyles.AllowLeadingSign ||| NumberStyles.AllowDecimalPoint ||| NumberStyles.AllowExponent, CultureInfo.InvariantCulture) with
                | true, f -> ValueSome f
                | _ -> ValueNone

    /// Python's int(f) within int64: ValueSome None past it, ValueNone for NaN.
    let internal truncate (f: float) : int64 option voption =
        if Double.IsNaN f then ValueNone
        elif f >= -9223372036854775808.0 && f < 9223372036854775808.0 then ValueSome(Some(int64 (Math.Truncate f)))
        else ValueSome None

    let typeName v =
        match v with
        | Undefined _ -> "Undefined"
        | Null -> "NoneType"
        | Bool _ -> "bool"
        | Int _ -> "int"
        | Float _ -> "float"
        | Str _ -> "str"
        | PyList _ -> "list"
        | PyTuple _ -> "tuple"
        | Dict _ -> "dict"
        | Namespace _ -> "Namespace"
        | Function _ -> "function"

    /// Python's float repr: shortest round-trip digits, fixed notation for exponents in [-4, 16).
    let formatFloat (d: float) =
        if Double.IsNaN d then "nan"
        elif Double.IsPositiveInfinity d then "inf"
        elif Double.IsNegativeInfinity d then "-inf"
        elif d = 0.0 then (if 1.0 / d < 0.0 then "-0.0" else "0.0")
        else
            // Shortest round-trip digits: try increasing precision.
            let mutable digits = ""
            let mutable exponent = 0
            let mutable found = false
            let mutable p = 1
            while not found && p <= 17 do
                let s = Math.Abs(d).ToString("E" + string (p - 1), CultureInfo.InvariantCulture)
                if Double.Parse((if d < 0.0 then "-" else "") + s, CultureInfo.InvariantCulture) = d then
                    let e = s.IndexOf 'E'
                    digits <- s.Substring(0, e).Replace(".", "")
                    exponent <- Int32.Parse(s.Substring(e + 1), CultureInfo.InvariantCulture)
                    found <- true
                p <- p + 1
            if not found then d.ToString("R", CultureInfo.InvariantCulture)
            else
                let digits = digits.TrimEnd('0')
                let digits = if digits.Length = 0 then "0" else digits
                let sign = if d < 0.0 then "-" else ""
                if exponent >= -4 && exponent < 16 then
                    if exponent >= 0 then
                        let intPart =
                            if digits.Length > exponent + 1 then digits.Substring(0, exponent + 1)
                            else digits + String('0', exponent + 1 - digits.Length)
                        let frac = if digits.Length > exponent + 1 then digits.Substring(exponent + 1) else "0"
                        sign + intPart + "." + frac
                    else sign + "0." + String('0', -exponent - 1) + digits
                else
                    let mantissa = if digits.Length > 1 then digits.Substring(0, 1) + "." + digits.Substring 1 else digits
                    let e = if exponent < 0 then "-" + (string -exponent).PadLeft(2, '0') else "+" + (string exponent).PadLeft(2, '0')
                    sign + mantissa + "e" + e

    /// Python repr of a string (single quotes unless the text holds one and no double quote).
    let reprString (s: string) =
        let quote = if s.Contains '\'' && not (s.Contains '"') then '"' else '\''
        let sb = StringBuilder()
        sb.Append quote |> ignore
        for c in s do
            match c with
            | '\\' -> sb.Append "\\\\" |> ignore
            | '\n' -> sb.Append "\\n" |> ignore
            | '\r' -> sb.Append "\\r" |> ignore
            | '\t' -> sb.Append "\\t" |> ignore
            | c when c = quote -> sb.Append('\\').Append(c) |> ignore
            | c when c < ' ' || c = '\u007f' -> sb.AppendFormat("\\x{0:x2}", int c) |> ignore
            | c -> sb.Append c |> ignore
        sb.Append quote |> ignore
        sb.ToString()

    /// Whether any string inside the value (keys included) carries data.
    let hasData v =
        let rec go v depth =
            match v with
            | Str s -> s.HasData
            | PyList l | PyTuple l -> l |> Array.exists (fun x -> go x (deeper depth))
            | Dict d -> d.Pairs |> Seq.exists (fun (k, x) -> go k (deeper depth) || go x (deeper depth))
            | Namespace n -> n.Pairs |> Seq.exists (fun (k, x) -> k.HasData || go x (deeper depth))
            | _ -> false
        go v 0

    /// Python repr (str of containers).
    let repr v =
        let rec go v depth =
            match v with
            | Str s -> reprString s.Text
            | PyList l -> "[" + String.Join(", ", l |> Array.map (fun x -> go x (deeper depth))) + "]"
            | PyTuple [| single |] -> "(" + go single (deeper depth) + ",)"
            | PyTuple l -> "(" + String.Join(", ", l |> Array.map (fun x -> go x (deeper depth))) + ")"
            | Dict d -> "{" + String.Join(", ", d.Pairs |> Seq.map (fun (k, x) -> go k (deeper depth) + ": " + go x (deeper depth))) + "}"
            | Namespace n ->
                "<Namespace {" + String.Join(", ", n.Pairs |> Seq.map (fun (k, x) -> reprString k.Text + ": " + go x (deeper depth))) + "}>"
            | Undefined _ -> ""
            | Null -> "None"
            | Bool true -> "True"
            | Bool false -> "False"
            | Int i -> string i
            | Float f -> formatFloat f
            | Function _ -> "<function>"
        go v 0

    /// Python str (what {{ }} prints; an undefined value prints nothing).
    let toText v =
        match v with
        | Str s -> s.Text
        | other -> repr other

    /// str() with provenance: strings keep theirs, other values are data when they contain data.
    let toJString v =
        match v with
        | Str s -> s
        | other -> JString.Derived(toText other, hasData other)

    /// Python ==.
    let equals a b = PyEquality.Equals(a, b, 0)

    /// Code points of a string compared in order (Python string ordering).
    let compareText (x: string) (y: string) =
        let mutable i = 0
        let mutable j = 0
        let mutable result = 0
        while result = 0 && i < x.Length && j < y.Length do
            let a = Char.ConvertToUtf32(x, i)
            let b = Char.ConvertToUtf32(y, j)
            result <- compare a b
            i <- i + (if Char.IsSurrogatePair(x, i) then 2 else 1)
            j <- j + (if Char.IsSurrogatePair(y, j) then 2 else 1)
        if result <> 0 then result
        else compare (x.Length - i) (y.Length - j)

    /// Python ordering (&lt; and friends); mixing unrelated types is an error, as in Python.
    let compareValues a b =
        let num v =
            match v with
            | Int i -> ValueSome(float i)
            | Float f -> ValueSome f
            | Bool b -> ValueSome(if b then 1.0 else 0.0)
            | _ -> ValueNone
        let rec go a b depth =
            match a, b with
            | Int x, Int y -> compare x y
            | Str x, Str y -> compareText x.Text y.Text
            | PyList x, PyList y
            | PyTuple x, PyTuple y ->
                let n = min x.Length y.Length
                let mutable i = 0
                let mutable r = 0
                while r = 0 && i < n do
                    r <- go x.[i] y.[i] (deeper depth)
                    i <- i + 1
                if r <> 0 then r else compare x.Length y.Length
            | _ ->
                match num a, num b with
                | ValueSome x, ValueSome y -> compare x y
                | _ -> fail $"'<' not supported between instances of '%s{typeName a}' and '%s{typeName b}'"
        go a b 0

    /// Number of code points (Python len of a str).
    let codePoints (s: string) =
        let mutable n = 0
        let mutable i = 0
        while i < s.Length do
            i <- i + (if Char.IsSurrogatePair(s, i) then 2 else 1)
            n <- n + 1
        n

    /// UTF-16 offset of code point <paramref name="cp"/> (clamped to the end).
    let offsetOf (s: string) (cp: int) =
        let mutable i = 0
        let mutable n = 0
        while n < cp && i < s.Length do
            i <- i + (if Char.IsSurrogatePair(s, i) then 2 else 1)
            n <- n + 1
        i

    /// Code point index of UTF-16 offset <paramref name="offset"/>.
    let codePointAt (s: string) (offset: int) = codePoints (s.Substring(0, offset))

    /// Indentation of json.dumps: a number of spaces or a string.
    [<RequireQualifiedAccess>]
    type JsonIndent =
        | Spaces of int
        | Text of JString

    /// Python json.dumps with Hugging Face's tojson defaults (ensure_ascii off, separators
    /// ", " and ": ", or "," and ": " with an indent). The result is data when the value or any
    /// formatting argument is.
    let toJson (v: Value) (indent: JsonIndent option) (sortKeys: bool) (ensureAscii: bool) (separators: (JString * JString) option) =
        let sb = StringBuilder()
        let writeString (s: string) =
            sb.Append '"' |> ignore
            for c in s do
                match c with
                | '"' -> sb.Append "\\\"" |> ignore
                | '\\' -> sb.Append "\\\\" |> ignore
                | '\n' -> sb.Append "\\n" |> ignore
                | '\r' -> sb.Append "\\r" |> ignore
                | '\t' -> sb.Append "\\t" |> ignore
                | '\b' -> sb.Append "\\b" |> ignore
                | '\f' -> sb.Append "\\f" |> ignore
                | c when c < ' ' || (ensureAscii && c >= '\u007f') -> sb.AppendFormat("\\u{0:x4}", int c) |> ignore
                | c -> sb.Append c |> ignore
            sb.Append '"' |> ignore
        let itemSeparator, keySeparator =
            match separators with
            | Some(item, key) -> item.Text, key.Text
            | None -> (if indent.IsSome then "," else ", "), ": "
        let unit' =
            match indent with
            | Some(JsonIndent.Spaces n) -> Some(String(' ', max 0 n))
            | Some(JsonIndent.Text t) -> Some t.Text
            | None -> None
        let newline (level: int) =
            match unit' with
            | Some u ->
                sb.Append '\n' |> ignore
                for _ in 1 .. level do sb.Append u |> ignore
            | None -> ()
        let number v =
            match v with
            | Float f when Double.IsNaN f -> "NaN"
            | Float f when Double.IsPositiveInfinity f -> "Infinity"
            | Float f when Double.IsNegativeInfinity f -> "-Infinity"
            | Float f -> formatFloat f
            | Int i -> string i
            | _ -> ""
        // json.dumps turns these keys into strings; other keys are an error.
        let keyText (k: Value) =
            match k with
            | Str s -> s.Text
            | Int _ | Float _ -> number k
            | Bool b -> (if b then "true" else "false")
            | Null -> "null"
            | other -> fail $"keys must be str, int, float, bool or None, not %s{typeName other}"
        let rec write v level =
            if level > PyEquality.MaxDepth then fail "value nested too deeply for JSON"
            match v with
            | Null -> sb.Append "null" |> ignore
            | Bool b -> sb.Append(if b then "true" else "false") |> ignore
            | Int _ | Float _ -> sb.Append(number v) |> ignore
            | Str s -> writeString s.Text
            | PyList items
            | PyTuple items ->
                if items.Length = 0 then sb.Append "[]" |> ignore
                else
                    sb.Append '[' |> ignore
                    items
                    |> Array.iteri (fun i item ->
                        if i > 0 then sb.Append itemSeparator |> ignore
                        newline (level + 1)
                        write item (level + 1))
                    newline level
                    sb.Append ']' |> ignore
            | Dict d ->
                if d.Count = 0 then sb.Append "{}" |> ignore
                else
                    let pairs = d.Pairs |> Seq.map (fun (k, x) -> keyText k, x) |> Seq.toArray
                    let pairs = if sortKeys then pairs |> Array.sortWith (fun (a, _) (b, _) -> compareText a b) else pairs
                    sb.Append '{' |> ignore
                    pairs
                    |> Array.iteri (fun i (k, item) ->
                        if i > 0 then sb.Append itemSeparator |> ignore
                        newline (level + 1)
                        writeString k
                        sb.Append keySeparator |> ignore
                        write item (level + 1))
                    newline level
                    sb.Append '}' |> ignore
            | other -> fail $"Object of type %s{typeName other} is not JSON serializable"
        write v 0
        let formatData =
            (match separators with Some(a, b) -> a.HasData || b.HasData | None -> false)
            || (match indent with Some(JsonIndent.Text t) -> t.HasData | _ -> false)
        JString.Derived(sb.ToString(), hasData v || formatData)

    /// Converts a parsed JSON document (tool schemas, tool-call arguments) into a value; every
    /// string in it, keys included, is data.
    let rec ofJson (e: System.Text.Json.JsonElement) =
        match e.ValueKind with
        | System.Text.Json.JsonValueKind.Object -> Dict(JDict(e.EnumerateObject() |> Seq.map (fun p -> data p.Name, ofJson p.Value) |> Seq.toArray))
        | System.Text.Json.JsonValueKind.Array -> PyList(e.EnumerateArray() |> Seq.map ofJson |> Seq.toArray)
        | System.Text.Json.JsonValueKind.String -> data (e.GetString())
        | System.Text.Json.JsonValueKind.Number ->
            match e.TryGetInt64() with
            | true, i -> Int i
            | _ -> Float(e.GetDouble())
        | System.Text.Json.JsonValueKind.True -> Bool true
        | System.Text.Json.JsonValueKind.False -> Bool false
        | _ -> Null
