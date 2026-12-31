# stats.sampling: random variates of any density (`src/sampling`)

SciPy's `scipy.stats.sampling` over a distribution of `mojolearn.stats`, or over a density, its derivative and its distribution function
given as saved `mojolearn.ops` programs. A sampler is one float64 array, its table (`sampling/words.mojo`), which the setup makes once.

| Class | Needs | Setup | Draws |
|---|---|---|---|
| `NumericalInversePolynomial` | pdf | integrates and inverts the density in pieces | `ppf` of a uniform; `qrvs` |
| `NumericalInverseHermite` | cdf; pdf (order 3); dpdf (order 5) | inverts the distribution function in pieces | as above |
| `FastGeneratorInversion` | a distribution | the first, order 5, 1e-10, of the distribution without its loc and scale | as above, moved by them; both, and the seed, may be set anew with no new setup |
| `TransformedDensityRejection` | pdf, dpdf | tangents of -1 / sqrt(pdf) or log(pdf) | rejection; the squeeze saves most densities |
| `SimpleRatioUniforms` | pdf, its area, its mode | a box | rejection, 1 in 4 or better |
| `RatioUniforms` | pdf, the box | none | rejection |
| `DiscreteAliasUrn`, `DiscreteGuideTable` | probabilities | an alias table; summed probabilities and a guide | one uniform pair; `ppf` |

A density no sampler can be made of (not T-concave, 0 at every point looked at, negative, a tail that does not fall) is refused as
`UNURANError`, SciPy's class, a `RuntimeError` in Python and the refusal's class word in every other language; a wrong argument is a
`ValueError`. `DiscreteGuideTable.ppf(0)` is one below the first number, as in SciPy's source; its page does not say so.

## The draws

Draw e of a seed is stream (6, e) of `randstreams/stream.mojo`; block r of it gives the two uniforms of round r. A rejection answers
the first round of its own stream that is accepted, so grouping, device and core count change no draw, and a longer call begins with
a shorter one's draws. Each round costs what is still open: the open draws are listed by block sums and their prefixes. After 4,096
rounds a call stops with an error, not with a wrong number.

A sampler holds a seed, given at its construction, to one `rvs` call or by `set_random_state` for the calls after it, and no stream that
moves on: `rvs()` twice gives the same draws until the seed is set anew.

## The inverses

A piece holds x = x0 + v (c1 + (v - n1) (c2 + ..)), v = u - its lower probability, and is judged in probability: u to x by the
polynomial, x back by the distribution function. Pieces over `u_resolution` are cut in two, all in the same round. Where only the density
is known, the five-point rule that integrates it is held to the sum of its two halves, so a pole or a jump is cut until what lies beside
it no longer counts. The host makes the pieces' polynomials, over the cores where there are thousands of pieces. Where the mass is
comes from one look at the density 2^-60 .. 2^100 away from the centre on both sides (`sampling/reach.mojo`); a tail is cut where
|x - centre| f(x) is under a hundredth of `u_resolution` of the area, which bounds a tail |x|^-(1 + a) as well as a light one. A second peak
far narrower than its distance from the centre can be missed: give `center`, or `domain`.

## The gradient

`numerical_inverse_ppf(u, dist | pdf, args, loc, scale)` makes the table and inverts it in one call, and has a derivative rule
(`sampling/rules_sampling.mojo`). x = loc + scale z(u; a) with F(z; a) = u, so

    dx/du = scale / f(z)     dx/da = -scale (dF/da)(z) / f(z)     dx/dloc = 1     dx/dscale = z

f here is the density over its integral I. 1 / f is the derivative of the piece's polynomial. For a program, with J(z) the integral of
dpdf/da up to z, dF/da = (J(z) - u J(all)) / I: J by the table's pieces and the five-point rule, dpdf/da by the program's forward
derivative. For a distribution, dF/da is a central difference of its distribution function over 2^-17 of the parameter. Uniform numbers u held
fixed make this the reparameterised draw. The two products (`numerical_inverse_ppf_vjp`, `sampler_ppf_vjp`) are linear in the gradient they are
given and have a rule in it, but for `grad_args`, a sum whose terms no call answers. A rejection's draw jumps as a parameter moves: its gradient is refused in words.

A program that calls it can be trained or solved through: the verify test `identity.w1237.solve-through` finds a density's rate from
its median by one Newton step.

## Tests

`src/core/schema/verify_lanes.d/stats_sampling_w1237.json` and `src/capi/tests/function_conformance_stats_sampling.json`; the fault arms are
in `src/sampling/sabotage`.
