# Polynomials as values (`orthopoly/`)

scipy.special's `legendre` .. `sh_jacobi` and numpy's `poly1d`, by one form of a polynomial value: seven arrays (`coef`,
`nodes`, `weights`, `limits`, `normcoef`, `monic`, `evaluation`), the object `poly1d` in the languages that have classes.
Schema: `src/core/schema/functions/special_orthopoly.json`; table `mojolearn.special.orthopoly.v1`; unit `orthopoly`.

| File | What it holds |
|---|---|
| `families.mojo` | each family's differential equation, weight function, leading coefficient, norm and body of values |
| `cells.mojo` | one unit of each step, called alike by the host's loop and by the kernel |
| `core/cell_call.mojo` | the arrays of one call and the steps over them, on the host's cores or as one launch each (shared with `pce/`) |
| `orthopoly_fn_entry.mojo` | the thirty-six operations |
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

The square root of the integral of p^2 times the weight function. At degree 0 it is SciPy's number, which is not that root in
every family: 1 for Jacobi's and the five SciPy makes of it, 2 sqrt(8 pi) for `chebyc`. The reference's value is the contract.

## The roots' gradient

p(z) = 0 gives dz / dc_k = -z^k / p'(z). With G the gradient in a root (d / d real + i d / d imaginary) the coefficient of x^k
gets the sum over the roots of -Re(conj(G) z^k / p'(z)). By hand: x^2 - 3 x + 2 has p' = -1 at 1 and 1 at 2, so the root 1 moves
by (1, 1, 1) and the root 2 by -(4, 2, 1). A root is taken for a multiple one, and refused, where |p'(z)| is at most n 2^-23 of
the sum of the sizes of its terms: a double root found to float64's rounding, or rounded to float32, leaves no more.

## A polynomial of a polynomial, and a division read back

p(q) joins p's coefficients two by two, lower half plus upper half times q^(2^l), so it takes as many levels as their count has
bits; the gradient in p's coefficients is the same tree from its top down. With coef = q other + r, the gradient L in coef has
r's gradient in its last places and, read backwards, the quotient of what is left of q's gradient by other in its first; other's
is minus L correlated with q. A division is one chain, so `poly1d_polydiv` takes a batch as rows, a unit of the launch each.
