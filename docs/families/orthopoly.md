# Polynomials as values (`orthopoly/`)

scipy.special's `legendre` .. `sh_jacobi` and numpy's `poly1d`, by one form of a polynomial value: seven arrays (`coef`,
`nodes`, `weights`, `limits`, `normcoef`, `monic`, `evaluation`), the object `poly1d` in the languages that have classes.
Schema: `src/core/schema/functions/special_orthopoly.json`; table `mojolearn.special.orthopoly.v1`; unit `orthopoly`.

| File | What it holds |
|---|---|
| `families.mojo` | each family's differential equation, weight function, leading coefficient, norm and body of values |
| `cells.mojo` | one unit of each step, called alike by the host's loop and by the kernel |
| `run.mojo` | the arrays of one call and the steps over them, on the host's cores or as one launch each |
| `orthopoly_fn_entry.mojo` | the thirty operations |
| `rules_orthopoly.mojo` | the derivative rules |

What is shared: the values are `core/special_orth_d64.mojo`'s, the bodies of `eval_*`; the Gauss rules and their refusals are
`core/special_orth_rule.mojo`'s, the bodies of `roots_*`. The derivatives in `alpha`, `beta`, `p` and `q` are
`core/special_orth_slope_d64.mojo`'s, served by the `eval_*` functions themselves.

## The coefficients

The coefficient of x^j follows from those of x^(j + 1) and x^(j + 2) by the family's differential equation:

    c_j = -((j + 2) (j + 1) q0 c_j+2 + (j + 1) (q1 + j q2) c_j+1) / ((n - j) (q3 + (n + j) q4))

Every family but Jacobi's with alpha other than beta has one of the two terms, so a coefficient is a product of ratios with no
subtraction, right to a few units in the last place. Each coefficient is made by itself, so all of them run at once.

## The derivative in a parameter

The recurrence in the degree and the derivative of each of its steps run together (product and quotient rule, term by term). For
P_n^(alpha, beta) at x = 1 + y, with d_k the difference of two degrees over C(k + alpha, k):

    d_k+1 = ((t + 1) (t + 2) y P_k + 2 k (k + beta) (t + 2) / t d_k) / (2 (k + alpha + 1) (k + s + 1)),   t = 2 k + s, s = alpha + beta

and C(n + alpha, n) has the logarithmic derivative sum 1 / (alpha + k), k = 1 .. n. By hand: P_1 has (x + 1) / 2 in alpha and
(x - 1) / 2 in beta; C_2 has (2 + 4 alpha) x^2 - 1; L_2 has (2 alpha + 3) / 2 - x.

## The norm

The square root of the integral of p^2 times the weight function, at every degree. SciPy's `normcoef` is 1 at degree 0 of the
Jacobi families and doubled at degree 0 of `chebyc`; ours is the integral's.
