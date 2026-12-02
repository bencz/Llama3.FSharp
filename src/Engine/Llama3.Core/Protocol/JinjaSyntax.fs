namespace Llama3.Core.Jinja

open System
open System.Globalization
open System.Text

/// A token inside a tag.
[<RequireQualifiedAccess>]
type Token =
    | Name of string
    | String of string
    | Integer of int64
    | Number of float
    | Operator of string
    | End

[<RequireQualifiedAccess>]
type BinaryOp =
    | Add
    | Subtract
    | Multiply
    | Divide
    | FloorDivide
    | Modulo
    | Power
    /// ~ (string concatenation of any two values)
    | Concat

[<RequireQualifiedAccess>]
type CompareOp =
    | Equal
    | NotEqual
    | Less
    | LessEqual
    | Greater
    | GreaterEqual
    | In
    | NotIn

/// Expressions (Jinja2 grammar).
type Expr =
    | Const of Value
    | Var of string
    | Attr of Expr * string
    | Item of Expr * Expr
    | Slice of Expr * Expr option * Expr option * Expr option
    | Call of Expr * Expr list * (string * Expr) list
    | Filter of Expr * string * Expr list * (string * Expr) list
    | Test of Expr * string * Expr list
    | Not of Expr
    | Negate of Expr
    | Plus of Expr
    | Binary of BinaryOp * Expr * Expr
    | And of Expr * Expr
    | Or of Expr * Expr
    /// A chain such as a &lt; b &lt;= c.
    | Compare of Expr * (CompareOp * Expr) list
    /// value if condition else otherwise
    | Conditional of value: Expr * condition: Expr * otherwise: Expr option
    | ListLiteral of Expr list
    | TupleLiteral of Expr list
    | DictLiteral of (Expr * Expr) list

/// Left side of an assignment or loop variable.
type Target =
    | Bind of string
    /// <c>ns.attribute</c> (namespace objects only).
    | BindAttribute of string * string
    | Unpack of Target list

type Statement =
    | Text of string
    | Output of Expr
    | If of (Expr * Statement list) list * Statement list
    | For of Target * Expr * filter: Expr option * body: Statement list * otherwise: Statement list
    | Set of Target * Expr
    | SetBlock of Target * Statement list
    | Macro of string * (string * Expr option) list * Statement list
    | FilterBlock of string * Expr list * (string * Expr) list * Statement list
    | With of (Target * Expr) list * Statement list
    /// A block rendered as is (Hugging Face's generation markers).
    | Block of Statement list
    | Break
    | Continue

/// A tag or a run of text after whitespace control.
[<RequireQualifiedAccess>]
type Piece =
    | Text of string
    | Output of Token[] * line: int
    | Statement of Token[] * line: int

/// Template lexer with Hugging Face's environment: trim_blocks and lstrip_blocks on,
/// keep_trailing_newline off, newlines normalized to \n.
module Lexer =

    let private operators =
        [| "//"; "**"; "=="; "!="; ">="; "<="; "+"; "-"; "/"; "*"; "%"; "~"; "["; "]"; "("; ")"; "{"; "}"; ">"; "<"; "="; "."; ":"; "|"; ","; ";" |]

    /// \r\n and \r become \n; one trailing newline is dropped.
    let normalize (source: string) =
        let s = source.Replace("\r\n", "\n").Replace('\r', '\n')
        if s.EndsWith '\n' then s.Substring(0, s.Length - 1) else s

    let private unescape (body: string) (line: int) =
        let sb = StringBuilder()
        let mutable i = 0
        let hex (start: int) (count: int) =
            match
                if start + count > body.Length then None
                else
                    match Int32.TryParse(body.AsSpan(start, count), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture) with
                    | true, v -> Some v
                    | _ -> None
            with
            | Some v -> v
            | None -> raise (TemplateException $"line %d{line}: truncated or invalid escape in string literal")
        while i < body.Length do
            let c = body.[i]
            if c = '\\' && i + 1 < body.Length then
                let e = body.[i + 1]
                i <- i + 2
                match e with
                | 'n' -> sb.Append '\n' |> ignore
                | 't' -> sb.Append '\t' |> ignore
                | 'r' -> sb.Append '\r' |> ignore
                | 'b' -> sb.Append '\b' |> ignore
                | 'f' -> sb.Append '\f' |> ignore
                | 'v' -> sb.Append '\v' |> ignore
                | 'a' -> sb.Append '\a' |> ignore
                | '\\' -> sb.Append '\\' |> ignore
                | '\'' -> sb.Append '\'' |> ignore
                | '"' -> sb.Append '"' |> ignore
                | '\n' -> ()
                | 'x' ->
                    sb.Append(char (hex i 2)) |> ignore
                    i <- i + 2
                | 'u' ->
                    sb.Append(char (hex i 4)) |> ignore
                    i <- i + 4
                | 'U' ->
                    let code = hex i 8
                    if code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF) then
                        raise (TemplateException $"line %d{line}: illegal Unicode character in string literal")
                    sb.Append(Char.ConvertFromUtf32 code) |> ignore
                    i <- i + 8
                | d when d >= '0' && d <= '7' ->
                    let mutable v = int d - int '0'
                    let mutable n = 1
                    while n < 3 && i < body.Length && body.[i] >= '0' && body.[i] <= '7' do
                        v <- v * 8 + int body.[i] - int '0'
                        i <- i + 1
                        n <- n + 1
                    sb.Append(char v) |> ignore
                | other -> sb.Append('\\').Append(other) |> ignore
            else
                sb.Append c |> ignore
                i <- i + 1
        sb.ToString()

    let private isNameStart (c: char) = Char.IsLetter c || c = '_'
    let private isNamePart (c: char) = Char.IsLetterOrDigit c || c = '_'

    /// Pieces of <paramref name="source"/>, with whitespace control applied to the text.
    let tokenize (source: string) : Piece[] =
        let src = normalize source
        let pieces = ResizeArray<Piece>()
        /// The end of the 0x / 0o / 0b literal at <paramref name="at"/>: the digits of its base, each
        /// after at most one underscore; <paramref name="at"/> itself when no digit follows.
        let radixEnd (at: int) =
            if at + 2 > src.Length || "xXoObB".IndexOf src.[at + 1] < 0 then at
            else
                let radix = match Char.ToLowerInvariant src.[at + 1] with 'x' -> 16 | 'o' -> 8 | _ -> 2
                let inBase (c: char) = Uri.IsHexDigit c && Uri.FromHex c < radix
                let mutable q = at + 2
                let mutable go = true
                while go do
                    if q < src.Length && inBase src.[q] then q <- q + 1
                    elif q + 1 < src.Length && src.[q] = '_' && inBase src.[q + 1] then q <- q + 2
                    else go <- false
                if q = at + 2 then at else q

        let lineAt (offset: int) =
            let mutable n = 1
            for i in 0 .. min offset src.Length - 1 do
                if src.[i] = '\n' then n <- n + 1
            n
        let fail offset (message: string) = raise (TemplateException $"line %d{lineAt offset}: %s{message}")
        let mutable pos = 0
        let mutable lineStarting = true
        // Strip the whitespace a "-" closing modifier consumed from the following text.
        let consumeSpaces (from: int) =
            let mutable p = from
            while p < src.Length && Value.isSpace src.[p] do p <- p + 1
            p
        let addText (text: string) = if text.Length > 0 then pieces.Add(Piece.Text text)
        let precedingText (text: string) (modifier: char) (isBlock: bool) =
            if modifier = '-' then
                let mutable e = text.Length
                while e > 0 && Value.isSpace text.[e - 1] do e <- e - 1
                text.Substring(0, e)
            elif modifier <> '+' && isBlock then
                let lpos = text.LastIndexOf '\n' + 1
                if (lpos > 0 || lineStarting) && lpos < text.Length && Seq.forall Value.isSpace (text.Substring lpos) then text.Substring(0, lpos)
                else text
            else text
        // After a block or comment end: "-" eats all whitespace, "+" nothing, otherwise one newline.
        let afterBlockEnd (endStart: int) (endLength: int) (modifier: char) =
            let after = endStart + endLength
            let stop =
                if modifier = '-' then consumeSpaces after
                elif modifier = '+' then after
                elif after < src.Length && src.[after] = '\n' then after + 1
                else after
            lineStarting <- stop > endStart && src.[stop - 1] = '\n'
            stop
        while pos < src.Length do
            let next =
                let a = src.IndexOf("{{", pos, StringComparison.Ordinal)
                let b = src.IndexOf("{%", pos, StringComparison.Ordinal)
                let c = src.IndexOf("{#", pos, StringComparison.Ordinal)
                [ a; b; c ] |> List.filter (fun x -> x >= 0) |> function [] -> -1 | xs -> List.min xs
            if next < 0 then
                addText (src.Substring pos)
                pos <- src.Length
            else
                let kind = src.[next + 1]
                let mutable p = next + 2
                let modifier = if p < src.Length && (src.[p] = '-' || src.[p] = '+') then (p <- p + 1; src.[p - 1]) else ' '
                addText (precedingText (src.Substring(pos, next - pos)) modifier (kind <> '{'))
                match kind with
                | '#' ->
                    let close = src.IndexOf("#}", p, StringComparison.Ordinal)
                    if close < 0 then fail next "unterminated comment"
                    let endModifier = if close > p && (src.[close - 1] = '-' || src.[close - 1] = '+') then src.[close - 1] else ' '
                    pos <- afterBlockEnd close 2 endModifier
                | _ ->
                    let isOutput = kind = '{'
                    let closing = if isOutput then "}}" else "%}"
                    let tokens = ResizeArray<Token>()
                    let mutable depth = 0
                    let mutable finished = false
                    while not finished do
                        while p < src.Length && Value.isSpace src.[p] do p <- p + 1
                        if p >= src.Length then fail next "unterminated tag"
                        let c = src.[p]
                        let at (s: string) = String.CompareOrdinal(src, p, s, 0, s.Length) = 0
                        let radixStop = if c = '0' then radixEnd p else p
                        if depth = 0 && (at ("-" + closing) || at ("+" + closing) || at closing) then
                            let endModifier = if c = '-' || c = '+' then c else ' '
                            let endStart = if endModifier <> ' ' then p + 1 else p
                            // Output tags and {% raw %} keep the newline after them.
                            let isRaw = not isOutput && tokens.Count = 1 && tokens.[0] = Token.Name "raw"
                            if isOutput || isRaw then
                                pos <- if endModifier = '-' then consumeSpaces (endStart + 2) else endStart + 2
                                lineStarting <- pos > endStart && src.[pos - 1] = '\n'
                            else pos <- afterBlockEnd endStart 2 endModifier
                            finished <- true
                        elif c = '\'' || c = '"' then
                            let start = p + 1
                            let mutable q = start
                            while q < src.Length && src.[q] <> c do
                                q <- q + (if src.[q] = '\\' then 2 else 1)
                            if q >= src.Length then fail p "unterminated string literal"
                            tokens.Add(Token.String(unescape (src.Substring(start, q - start)) (lineAt p)))
                            p <- q + 1
                        elif radixStop > p then
                            // 0x / 0o / 0b integer literals: the digits of the base, each after at
                            // most one underscore (jinja2's 0x(_?[0-9a-f])+); a prefix with no such
                            // digit is the decimal 0 and a name.
                            let start = p
                            p <- radixStop
                            match Value.pythonInt (src.Substring(start, p - start)) 0 with
                            | ValueSome(Some v) -> tokens.Add(Token.Integer v)
                            | _ -> fail start "integer literal too large"
                        elif Char.IsAsciiDigit c then
                            let start = p
                            let digits () =
                                while p < src.Length && (Char.IsAsciiDigit src.[p] || (src.[p] = '_' && p + 1 < src.Length && Char.IsAsciiDigit src.[p + 1])) do
                                    p <- p + 1
                            digits ()
                            let mutable isFloat = false
                            if p + 1 < src.Length && src.[p] = '.' && Char.IsAsciiDigit src.[p + 1] then
                                p <- p + 1
                                digits ()
                                isFloat <- true
                            if p < src.Length && (src.[p] = 'e' || src.[p] = 'E') then
                                let save = p
                                p <- p + 1
                                if p < src.Length && (src.[p] = '+' || src.[p] = '-') then p <- p + 1
                                if p < src.Length && Char.IsAsciiDigit src.[p] then
                                    digits ()
                                    isFloat <- true
                                else p <- save
                            let text = src.Substring(start, p - start)
                            if isFloat then tokens.Add(Token.Number(Double.Parse(text.Replace("_", ""), CultureInfo.InvariantCulture)))
                            else
                                // A decimal with a leading zero is zero or invalid, as in Python.
                                match Value.pythonInt text 0 with
                                | ValueSome(Some v) -> tokens.Add(Token.Integer v)
                                | ValueSome None -> fail start "integer literal too large"
                                | ValueNone -> fail start "invalid integer literal (a leading zero)"
                        elif isNameStart c then
                            let start = p
                            while p < src.Length && isNamePart src.[p] do p <- p + 1
                            tokens.Add(Token.Name(src.Substring(start, p - start)))
                        else
                            match operators |> Array.tryFind at with
                            | Some op ->
                                if op = "(" || op = "[" || op = "{" then depth <- depth + 1
                                elif op = ")" || op = "]" || op = "}" then depth <- depth - 1
                                tokens.Add(Token.Operator op)
                                p <- p + op.Length
                            | None -> fail p $"unexpected character '%c{c}'"
                    let line = lineAt next
                    let toks = tokens.ToArray()
                    if isOutput then pieces.Add(Piece.Output(toks, line))
                    elif toks.Length = 1 && toks.[0] = Token.Name "raw" then
                        // Raw block: verbatim up to {% endraw %}.
                        let m = RegularExpressions.Regex.Match(src.Substring pos, @"\{%([-+]?)\s*endraw\s*([-+]?)%\}")
                        if not m.Success then fail next "unterminated raw block"
                        let body = src.Substring(pos, m.Index)
                        addText (precedingText body (if m.Groups.[1].Value = "" then ' ' else m.Groups.[1].Value.[0]) true)
                        let endModifier = if m.Groups.[2].Value = "" then ' ' else m.Groups.[2].Value.[0]
                        pos <- afterBlockEnd (pos + m.Index + m.Length - 2) 2 endModifier
                    else pieces.Add(Piece.Statement(toks, line))
        pieces.ToArray()

/// Parser over the lexer's pieces.
module Parser =

    /// Nesting allowed in expressions and blocks (deeper input is rejected, not recursed into).
    [<Literal>]
    let MaxNesting = 256

    type private Stream(tokens: Token[], line: int) =
        let mutable i = 0
        let mutable depth = 0
        member _.Line = line
        member _.Peek = if i < tokens.Length then tokens.[i] else Token.End
        member _.PeekAt k = if i + k < tokens.Length then tokens.[i + k] else Token.End
        member _.Advance() = i <- i + 1
        member this.Next() =
            let t = this.Peek
            i <- i + 1
            t
        member this.IsOp(op: string) = this.Peek = Token.Operator op
        member this.IsName(name: string) = this.Peek = Token.Name name
        member this.Fail(message: string) : 'a = raise (TemplateException $"line %d{line}: %s{message}")
        member this.Expect(op: string) =
            if this.IsOp op then this.Advance() else this.Fail $"expected '%s{op}', got %A{this.Peek}"
        member this.ExpectName() =
            match this.Next() with
            | Token.Name n -> n
            | other -> this.Fail $"expected a name, got %A{other}"
        member this.AtEnd = this.Peek = Token.End
        /// Enters one level of nesting; the caller leaves it with Leave.
        member this.Enter() =
            depth <- depth + 1
            if depth > MaxNesting || not (Runtime.CompilerServices.RuntimeHelpers.TryEnsureSufficientExecutionStack()) then
                this.Fail $"expression nested deeper than %d{MaxNesting}"
        member _.Leave() = depth <- depth - 1

    let private compareOps =
        dict [ "==", CompareOp.Equal; "!=", CompareOp.NotEqual; "<", CompareOp.Less; "<=", CompareOp.LessEqual
               ">", CompareOp.Greater; ">=", CompareOp.GreaterEqual ]

    let rec private expression (s: Stream) (withConditional: bool) : Expr =
        s.Enter()
        let e = if withConditional then conditional s else orExpr s
        s.Leave()
        e

    and private conditional (s: Stream) =
        let mutable e = orExpr s
        while s.IsName "if" do
            s.Advance()
            let condition = orExpr s
            let otherwise =
                if s.IsName "else" then
                    s.Advance()
                    s.Enter()
                    let e = conditional s
                    s.Leave()
                    Some e
                else None
            e <- Conditional(e, condition, otherwise)
        e

    and private orExpr s =
        let mutable e = andExpr s
        while s.IsName "or" do
            s.Advance()
            e <- Or(e, andExpr s)
        e

    and private andExpr s =
        let mutable e = notExpr s
        while s.IsName "and" do
            s.Advance()
            e <- And(e, notExpr s)
        e

    and private notExpr (s: Stream) =
        if s.IsName "not" then
            s.Advance()
            s.Enter()
            let e = Not(notExpr s)
            s.Leave()
            e
        else compareExpr s

    and private compareExpr s =
        let first = math1 s
        let ops = ResizeArray<CompareOp * Expr>()
        let mutable go = true
        while go do
            match s.Peek with
            | Token.Operator op when compareOps.ContainsKey op ->
                s.Advance()
                ops.Add(compareOps.[op], math1 s)
            | Token.Name "in" ->
                s.Advance()
                ops.Add(CompareOp.In, math1 s)
            | Token.Name "not" when s.PeekAt 1 = Token.Name "in" ->
                s.Advance()
                s.Advance()
                ops.Add(CompareOp.NotIn, math1 s)
            | _ -> go <- false
        if ops.Count = 0 then first else Compare(first, List.ofSeq ops)

    and private math1 s =
        let mutable e = concat s
        while s.IsOp "+" || s.IsOp "-" do
            let op = if s.Next() = Token.Operator "+" then BinaryOp.Add else BinaryOp.Subtract
            e <- Binary(op, e, concat s)
        e

    and private concat s =
        let mutable e = math2 s
        while s.IsOp "~" do
            s.Advance()
            e <- Binary(BinaryOp.Concat, e, math2 s)
        e

    and private math2 s =
        let mutable e = pow s
        while s.IsOp "*" || s.IsOp "/" || s.IsOp "//" || s.IsOp "%" do
            let op =
                match s.Next() with
                | Token.Operator "*" -> BinaryOp.Multiply
                | Token.Operator "/" -> BinaryOp.Divide
                | Token.Operator "//" -> BinaryOp.FloorDivide
                | _ -> BinaryOp.Modulo
            e <- Binary(op, e, pow s)
        e

    and private pow s =
        let mutable e = unary s true
        while s.IsOp "**" do
            s.Advance()
            e <- Binary(BinaryOp.Power, e, unary s true)
        e

    and private unary (s: Stream) (withFilter: bool) =
        let node =
            if s.IsOp "-" || s.IsOp "+" then
                let negate = s.Next() = Token.Operator "-"
                s.Enter()
                let inner = unary s false
                s.Leave()
                if negate then Negate inner else Plus inner
            else primary s
        let node = postfix s node
        if withFilter then filterExpr s node else node

    and private primary (s: Stream) : Expr =
        match s.Next() with
        | Token.Name("true" | "True") -> Const(Bool true)
        | Token.Name("false" | "False") -> Const(Bool false)
        | Token.Name("none" | "None") -> Const Null
        | Token.Name n -> Var n
        | Token.String first ->
            let sb = StringBuilder(first)
            let mutable go = true
            while go do
                match s.Peek with
                | Token.String more ->
                    s.Advance()
                    sb.Append more |> ignore
                | _ -> go <- false
            Const(Value.str (sb.ToString()))
        | Token.Integer i -> Const(Int i)
        | Token.Number f -> Const(Float f)
        | Token.Operator "(" ->
            if s.IsOp ")" then
                s.Advance()
                TupleLiteral []
            else
                let first = expression s true
                if s.IsOp "," then
                    let items = ResizeArray [ first ]
                    while s.IsOp "," do
                        s.Advance()
                        if not (s.IsOp ")") then items.Add(expression s true)
                    s.Expect ")"
                    TupleLiteral(List.ofSeq items)
                else
                    s.Expect ")"
                    first
        | Token.Operator "[" ->
            let items = ResizeArray()
            while not (s.IsOp "]") do
                if items.Count > 0 then s.Expect ","
                if not (s.IsOp "]") then items.Add(expression s true)
            s.Expect "]"
            ListLiteral(List.ofSeq items)
        | Token.Operator "{" ->
            let items = ResizeArray()
            while not (s.IsOp "}") do
                if items.Count > 0 then s.Expect ","
                if not (s.IsOp "}") then
                    let k = expression s true
                    s.Expect ":"
                    items.Add(k, expression s true)
            s.Expect "}"
            DictLiteral(List.ofSeq items)
        | other -> s.Fail $"unexpected %A{other}"

    and private postfix (s: Stream) (node: Expr) =
        let mutable n = node
        let mutable go = true
        while go do
            if s.IsOp "." then
                s.Advance()
                match s.Next() with
                | Token.Name a -> n <- Attr(n, a)
                | Token.Integer i -> n <- Item(n, Const(Int i))
                | other -> s.Fail $"expected an attribute name, got %A{other}"
            elif s.IsOp "[" then
                s.Advance()
                n <- subscript s n
            elif s.IsOp "(" then n <- call s n
            else go <- false
        n

    and private subscript (s: Stream) (node: Expr) =
        let part () = if s.IsOp ":" || s.IsOp "]" || s.IsOp "," then None else Some(expression s true)
        let first = part ()
        if s.IsOp ":" then
            s.Advance()
            let stop = part ()
            let step =
                if s.IsOp ":" then
                    s.Advance()
                    part ()
                else None
            s.Expect "]"
            Slice(node, first, stop, step)
        else
            let items = ResizeArray(Option.toList first)
            while s.IsOp "," do
                s.Advance()
                if not (s.IsOp "]") then items.Add(expression s true)
            s.Expect "]"
            match List.ofSeq items with
            | [ single ] -> Item(node, single)
            | many -> Item(node, TupleLiteral many)

    and private arguments (s: Stream) =
        s.Expect "("
        let positional = ResizeArray()
        let named = ResizeArray()
        while not (s.IsOp ")") do
            if positional.Count + named.Count > 0 then s.Expect ","
            if not (s.IsOp ")") then
                match s.Peek, s.PeekAt 1 with
                | Token.Name n, Token.Operator "=" ->
                    s.Advance()
                    s.Advance()
                    named.Add(n, expression s true)
                | Token.Operator("*" | "**"), _ -> s.Fail "argument unpacking is not supported"
                | _ -> positional.Add(expression s true)
        s.Expect ")"
        List.ofSeq positional, List.ofSeq named

    and private call (s: Stream) (node: Expr) =
        let positional, named = arguments s
        Call(node, positional, named)

    and private dottedName (s: Stream) =
        let mutable name = s.ExpectName()
        while s.IsOp "." && (match s.PeekAt 1 with Token.Name _ -> true | _ -> false) do
            s.Advance()
            name <- name + "." + s.ExpectName()
        name

    and private filterExpr (s: Stream) (node: Expr) =
        let mutable n = node
        let mutable go = true
        while go do
            if s.IsOp "|" then
                s.Advance()
                let name = dottedName s
                let positional, named = if s.IsOp "(" then arguments s else [], []
                n <- Filter(n, name, positional, named)
            elif s.IsName "is" then
                s.Advance()
                let negated =
                    if s.IsName "not" then
                        s.Advance()
                        true
                    else false
                let name = dottedName s
                let args =
                    if s.IsOp "(" then fst (arguments s)
                    else
                        match s.Peek with
                        | Token.Name("else" | "or" | "and") -> []
                        | Token.Name _ | Token.String _ | Token.Integer _ | Token.Number _ | Token.Operator("(" | "[" | "{") ->
                            [ postfix s (primary s) ]
                        | _ -> []
                let test = Test(n, name, args)
                n <- if negated then Not test else test
            elif s.IsOp "(" then n <- call s n
            else go <- false
        n

    /// Comma-separated expressions without parentheses (a tuple when there is a comma).
    let private tuple (s: Stream) (withConditional: bool) =
        let first = expression s withConditional
        if s.IsOp "," then
            let items = ResizeArray [ first ]
            while s.IsOp "," do
                s.Advance()
                if not s.AtEnd && not (s.IsName "in") && not (s.IsOp "=") then items.Add(expression s withConditional)
            TupleLiteral(List.ofSeq items)
        else first

    let rec private target (s: Stream) =
        let one () =
            if s.IsOp "(" then
                s.Advance()
                s.Enter()
                let t = target s
                s.Leave()
                s.Expect ")"
                t
            else
                let name = s.ExpectName()
                if s.IsOp "." then
                    s.Advance()
                    BindAttribute(name, s.ExpectName())
                else Bind name
        let first = one ()
        if s.IsOp "," then
            let items = ResizeArray [ first ]
            while s.IsOp "," do
                s.Advance()
                if not (s.IsName "in") && not (s.IsOp "=") && not (s.IsOp ")") then items.Add(one ())
            Unpack(List.ofSeq items)
        else first

    let private finish (s: Stream) = if not s.AtEnd then s.Fail $"unexpected %A{s.Peek} at the end of the tag"

    /// Parses the pieces of a template into statements.
    let parse (pieces: Piece[]) : Statement list =
        let mutable index = 0
        let mutable nesting = 0
        /// Statements up to one of the end tags; returns them with the end tag's stream.
        let rec block (ends: string list) : Statement list * string * Stream option =
            nesting <- nesting + 1
            if nesting > MaxNesting then raise (TemplateException $"blocks nested deeper than %d{MaxNesting}")
            let body = ResizeArray<Statement>()
            let mutable result = None
            while result.IsNone do
                if index >= pieces.Length then
                    if ends.IsEmpty then result <- Some("", None)
                    else raise (TemplateException $"unexpected end of template, expected one of %A{ends}")
                else
                    let piece = pieces.[index]
                    index <- index + 1
                    match piece with
                    | Piece.Text t -> body.Add(Text t)
                    | Piece.Output(tokens, line) ->
                        let s = Stream(tokens, line)
                        let e = expression s true
                        finish s
                        body.Add(Output e)
                    | Piece.Statement(tokens, line) ->
                        let s = Stream(tokens, line)
                        let keyword = s.ExpectName()
                        if List.contains keyword ends then result <- Some(keyword, Some s)
                        else body.Add(statement keyword s)
            let keyword, stream = result.Value
            nesting <- nesting - 1
            List.ofSeq body, keyword, stream

        and statement (keyword: string) (s: Stream) : Statement =
            match keyword with
            | "if" ->
                let branches = ResizeArray<Expr * Statement list>()
                let mutable condition = expression s true
                finish s
                let mutable otherwise = []
                let mutable go = true
                while go do
                    let body, ending, stream = block [ "elif"; "else"; "endif" ]
                    branches.Add(condition, body)
                    match ending, stream with
                    | "elif", Some st ->
                        condition <- expression st true
                        finish st
                    | "else", Some st ->
                        finish st
                        let body, _, st2 = block [ "endif" ]
                        st2 |> Option.iter finish
                        otherwise <- body
                        go <- false
                    | _, st ->
                        st |> Option.iter finish
                        go <- false
                If(List.ofSeq branches, otherwise)
            | "for" ->
                let t = target s
                if not (s.IsName "in") then s.Fail "expected 'in' in a for loop"
                s.Advance()
                let iterable = tuple s false
                let filter =
                    if s.IsName "if" then
                        s.Advance()
                        Some(expression s true)
                    else None
                if s.IsName "recursive" then s.Fail "recursive loops are not supported"
                finish s
                let body, ending, st = block [ "else"; "endfor" ]
                st |> Option.iter finish
                let otherwise =
                    if ending = "else" then
                        let b, _, st2 = block [ "endfor" ]
                        st2 |> Option.iter finish
                        b
                    else []
                For(t, iterable, filter, body, otherwise)
            | "set" ->
                let t = target s
                if s.IsOp "=" then
                    s.Advance()
                    let e = tuple s true
                    finish s
                    Set(t, e)
                else
                    finish s
                    let body, _, st = block [ "endset" ]
                    st |> Option.iter finish
                    SetBlock(t, body)
            | "macro" ->
                let name = s.ExpectName()
                s.Expect "("
                let parameters = ResizeArray()
                while not (s.IsOp ")") do
                    if parameters.Count > 0 then s.Expect ","
                    if not (s.IsOp ")") then
                        let p = s.ExpectName()
                        if s.IsOp "=" then
                            s.Advance()
                            parameters.Add(p, Some(expression s true))
                        else parameters.Add(p, None)
                s.Expect ")"
                finish s
                let body, _, st = block [ "endmacro" ]
                st |> Option.iter finish
                Macro(name, List.ofSeq parameters, body)
            | "filter" ->
                let name = dottedName s
                let positional, named = if s.IsOp "(" then arguments s else [], []
                finish s
                let body, _, st = block [ "endfilter" ]
                st |> Option.iter finish
                FilterBlock(name, positional, named, body)
            | "with" ->
                let assignments = ResizeArray()
                while not s.AtEnd do
                    if assignments.Count > 0 then s.Expect ","
                    let t = target s
                    s.Expect "="
                    assignments.Add(t, expression s true)
                let body, _, st = block [ "endwith" ]
                st |> Option.iter finish
                With(List.ofSeq assignments, body)
            | "generation" ->
                finish s
                let body, _, st = block [ "endgeneration" ]
                st |> Option.iter finish
                Block body
            | "break" ->
                finish s
                Break
            | "continue" ->
                finish s
                Continue
            | other -> s.Fail $"unknown tag '%s{other}'"

        let body, _, _ = block []
        body
