namespace Llama3.Simd

/// erfc by the Chebyshev fit of Numerical Recipes (erfcc): erfc(z) = t exp(-z^2 + P(t)),
/// t = 2 / (2 + z), z >= 0, relative error below 1.2e-7 for every z, so GELU keeps single
/// precision in its small negative tail. P is written once over any number type with + and *
/// (a double or a vector of doubles at any width), so every width evaluates the same expression.
[<RequireQualifiedAccess>]
module Erfc =

    /// The polynomial P(t) in Horner form; <paramref name="c"/> lifts a coefficient.
    let inline polynomial (t: ^V) ([<InlineIfLambda>] c: float -> ^V) : ^V =
        c -1.26551223 + t * (c 1.00002368 + t * (c 0.37409196 + t * (c 0.09678418 + t * (c -0.18628806
            + t * (c 0.27886807 + t * (c -1.13520398 + t * (c 1.48851587 + t * (c -0.82215223 + t * c 0.17087277))))))))

    /// erfc(u) for any u.
    let scalar (u: float) =
        let z = abs u
        let t = 2.0 / (2.0 + z)
        let a = t * exp (-z * z + polynomial t id)
        if u >= 0.0 then a else 2.0 - a

    /// GELU below this is smaller than the least double (Phi(-60) is about 1e-785): lanes are
    /// clamped to it, so -infinity gives -0 instead of -infinity * 0. A NaN fails the comparison
    /// and stays NaN.
    [<Literal>]
    let GeluFloor = -60.0

    /// GELU of one double: v * erfc(-v / sqrt 2) / 2, v clamped below at GeluFloor.
    let gelu (x: float) =
        let v = if x < GeluFloor then GeluFloor else x
        0.5 * v * scalar (-v * (1.0 / sqrt 2.0))
