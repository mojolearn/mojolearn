# Polynomial chaos expansions (`pce/`)

Chaospy's interface over the distributions of `mojolearn.stats`: `J`, `generate_expansion`, `generate_quadrature`,
`fit_quadrature`, `fit_regression`, a fitted `Polynomial` and its statistics.
Schema: `src/core/schema/functions/pce.json`; table `mojolearn.pce.functions.v1`; unit `pce`.

| File | What it holds |
|---|---|
| `words.mojo` | a joint law and an expansion as one float64 array each |
| `recurrence.mojo` | a distribution's three-term recurrence, in closed form or by Stieltjes' procedure |
| `quadrature.mojo` | the rules of one variable, the sparse grid, which products an expansion holds |
| `laws.mojo` | the maps between uniform numbers and a joint law, draws, and their gradients |
| `cells.mojo` | one unit of each step, called alike by the host's loop and by the kernel |
| `pulls.mojo` | the gradients of the rules and of the recurrences in the distributions' own numbers |
| `pce_fn_entry.mojo` | the twenty-nine operations |
| `rules_pce.mojo` | the eleven derivative rules |
| `core/cell_call.mojo` | the arrays of one call and the steps over them (shared with `orthopoly/` and `sensitivity/`) |

What is shared: the distributions and their quantiles, tails and densities (`core/dist_law_run.mojo`, run by the laws' own unit),
the Jacobi matrices of `core/special_orth_d64.mojo`, `linalg.lstsq`, and every linear estimator for a sparse regression.

## The polynomials

A variable's polynomials follow p_(k+1) = (x - a_k) p_k - b_k p_(k-1), and p_k has the mean square b_1 .. b_k. The steps carry the
orthonormal ones, psi_k = p_k / sqrt(b_1 .. b_k), whose values stay near 1; polynomial j of the expansion is the product of its
variables' psi times s_j, the root of its norm (1 with `normed=True`). By hand, the uniform law on [-1, 1]: b_k = k^2 / (4 k^2 - 1),
so 1, x, x^2 - 1/3 have the norms 1, 1/3, 4/45.

Any distribution without a closed form is stood for by the nodes of its own integral, its table's rows or its whole numbers, over
which a_k and b_k are quotients of sums. A distribution whose tail leaves a needed moment without a value is refused.

## The rules

Gauss' node i is the number with i eigenvalues of the recurrence's matrix below it, found by halvings, so every node is a unit of
its own; its weight is 1 / (psi_0^2 + .. + psi_(n-1)^2). Clenshaw and Curtis' weights take the density and are divided by their sum.
Leja's nodes begin at the mean, and each next one is where sqrt(density) times the distances to those before it is greatest; its weights
are the means of the nodes' Lagrange polynomials. Smolyak's grid sums the full grids of the levels l with l_d <= o_d and |l| <= L, the
greatest order: with s = L - |l| and m variables below their own order, (-1)^s C(m - 1, s) of each, 1 where m is 0.

In the distributions' numbers: a Gauss node moves by v' dT v, v its unit eigenvector of the recurrence's matrix T, its weight by v's
first entry; a_k and b_k move with a shift, a scale and the shapes of the closed forms, or through the adjoint of Stieltjes'
procedure (a table, a mixture).

## The statistics

With g_j = c_j s_j: the mean is g_0, the covariance of two outputs the sum of g g' over j > 0, a Sobol' index the part of that sum
whose polynomials hold the variables asked for. The third and fourth moments go by the square of the centred polynomial, q = the
sum of g_i g_j E(Psi_i Psi_j Psi_m) for every m: E f^3 is the sum of q_m g_m and E f^4 that of q_m^2, with no quadrature in several
variables. By hand, f = x^2 - 1/3: E f^3 = E f^4 = 16/945, so the skewness is 2 sqrt(5) / 7 and the kurtosis 15/7.

## The gradients

In the coefficients every statistic's gradient is a sum of the same arrays. A regression c = Phi^+ f has in f the gradient
Z = (Phi^T)^+ g, `linalg.lstsq` again; in the points, with W = Phi^+ Z and the residual r, the slopes of the polynomial with the
coefficients W against r less those of the fitted one against Z. A percentile's gradient is that of the two draws it stands between.

## Chaospy's forms

`p(q0, q1)` takes an array or a number a variable, `p(x)` one array (D, n); in Python a variable goes by its name too, `p(1, q1=x)`, and every variable takes a value. `E(p, dist)`, `Sens_m(p, dist)` and
the others take the law second: it must be the one the expansion was made for, since the statistics are read off the coefficients.

Where `generate_quadrature` is given no rule, each variable has one by its law, as in Chaospy: a continuous one Clenshaw and Curtis', a
discrete one its own values and their masses. Of a discrete law with more than order + 1 values the nodes are Gauss'. Clenshaw and Curtis'
rule lies on the two ends of a support, and Chaospy's documentation states none for a law without finite ends: a normal or an exponential
variable then has Gauss' rule of its law, and so has one whose density is infinite at an end (arcsine) or 0 at every node (beta(2, 2) at
its two ends, order 1). Named, `rule='clenshaw_curtis'` is refused for these laws.

A sparse grid of unequal orders o_d is the sum above over every level l with l_d <= o_d and |l| <= L = max o_d, and no other bound: the
orders (3, 1, 1) hold the level (1, 1, 1).

## What is not served

A gradient in the `expansion` argument of a value, a fit or a statistic, or in the `joint` argument of a map: those are the structure
of a model there. A distribution's parameters are reached through the nodes, the weights and the norms. A distribution with a shape
that has no closed recurrence, a truncation and other maps have no gradient in their numbers. Leja's rule is of continuous
distributions. Dependent variables have no expansion of their own: use independent ones and carry the points over by `inv` and `fwd`.
