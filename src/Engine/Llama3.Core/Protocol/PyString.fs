namespace Llama3.Core.Jinja

open System
open System.Globalization
open System.Text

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
