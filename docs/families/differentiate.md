# Numerical differentiation (`mojolearn.differentiate`)

`scipy.differentiate` over a caller's function given as a saved `mojolearn.ops` program. Code: `src/differentiate/`; schema:
`src/core/schema/functions/differentiate.json`; verify tests: `src/core/schema/verify_lanes.d/differentiate_w1240.json`; native check:
`src/checks/native_tests/differentiate_check.mojo`; the unit `differentiate`.

| public name | what it answers |
|---|---|
| `differentiate.derivative` | f' of a function of one variable, element by element, with an error estimate |
| `differentiate.jacobian` | the Jacobian, or the gradient, of a function of several variables at many points |
| `differentiate.hessian` | the Hessian |
| `differentiate.check_gradient` | the Jacobian of the program's own derivative rules beside the numerical one, and their difference |
| `differentiate.difference_vjp` | the gradient of a number whose gradient in one of the first three is given: what a recorded call runs backward |
| `differentiate.propagate` | the mean and the covariance of a program's answer at uncertain inputs: 'linear', 'unscented', 'monte_carlo' or 'pce' |
| `differentiate.group_columns` | the columns of a sparse pattern in groups that share no row |
| `differentiate.sparse_jacobian` | the exact Jacobian of a known pattern, a forward sweep a group |
| `differentiate.precision_plan` | the number format that can hold each tensor within an error of the answer, by the formats' own bounds and the answer's slopes |
| `differentiate.hold_formats` | the tensors with their numbers in such formats, as float32 |

## Uncertain inputs and sparse Jacobians

`propagate(f, mean, cov, method=)` runs `src/differentiate/propagate_body.mojo`'s stages, a launch each, in binary64. The unscented points and weights are
Wan and van der Merwe's with alpha = 1, beta = 2 and kappa = 0 by default: the customary alpha = 0.001 weighs the middle point by about -1 / alpha^2,
which cancels six digits. The normal draws are the library's counter-based stream, so they are the same on every device. Zero eigenvalues of `cov` are
allowed; a negative one gives NaN. 'pce' projects the program on the orthonormal Hermite polynomials of total degree at most `order`, the terms in
`mojolearn.pce`'s own order (`src/pce/degrees.mojo`), over the full Gauss grid of order + 1 nodes an input: its points grow as (order + 1)^n, so it is for
a few inputs. Its gradient is its own formula with the program's exact slopes (`rules_propagate.mojo`); for 'linear' that takes
the program's second derivatives.

`group_columns(A)` is the greedy colouring in the columns' order, whatever device runs it. `sparse_jacobian(f, x, sparsity)` seeds one sweep a group. An
entry the pattern misses is wrong in the answer. A program that calls functions of the library has no forward sweep and is refused in words.

`precision_plan(values, budget, slopes, shapes)` takes tensors and slopes from anywhere; `precision_plan(x, budget, f=objective)` takes a saved program and
plans its own tensors: inputs, parameters and the answer of every operation (`src/differentiate/program_nodes.mojo`). The parameters are made inputs of the
lowered program, so one reverse sweep a value of the answer has every slope. `hold_formats(x, formats, f=objective)` runs the program with each of them held
in its format and answers what comes out, the check of a plan that the first order alone is not. In both, what every call gives (`budget`, `formats`) stands
before what a call with `f` leaves out (`slopes`, `shapes`): a required argument behind an optional one has no form in a language with positional arguments.

### The bound of a plan

A format with p fraction bits holds, at the scale 2^s, the numbers 2^s k 2^(e - p) with the whole numbers k up to 2^(p + 1) and the exponents e from its
least one, e0, to its largest. Around a number x the spacing of those numbers is u(x) = 2^(max(floor(log2 |x|) - s, e0) - p + s), and the nearest of them is at
most half of it away, ties included (Higham, Accuracy and Stability of Numerical Algorithms, 2002, theorem 2.2, stated there for the relative error
2^(-p - 1) of a number in the normal range; below 2^(e0 + s) the spacing no longer shrinks). A number past the format's largest one, M 2^s, becomes that one,
so

    |x - fl(x)| <= max(u(x) / 2, |x| - M 2^s)

| format | p | e0 | M | scale 2^s |
|---|---|---|---|---|
| FP32 | | | | held exactly |
| bfloat16 | 7 | -126 | | 1 |
| FP16 | 10 | -14 | 65504 | one a tensor |
| FP8, MXFP8 (E4M3) | 3 | -6 | 448 | one a tensor; one for 32 numbers of a row |
| INT8 | 6 | 6 | 127 | one a row |
| FP4, MXFP4 (E2M1) | 1 | 0 | 6 | one a tensor; one for 32 numbers of a row |
| INT4 | 2 | 2 | 7 | one a row |

An integer's numbers have one spacing, 2^s, which p = e0 says. The scale is the largest power of two not above the largest magnitude that shares it, over the
format's largest power of two. `tools/ops/format_record.py` `error_bound` is the same bound, which the kernels that pack and unpack are held to. With g the
answer's slope in a number x, the answer moves by g (fl(x) - x) to first order (Taylor), so a tensor costs at most the sum of |g| times the bound over its
numbers, and a plan the sum of its tensors'. What is not in it: the second order, and the rounding of the operations themselves, which run in float32.

**By hand**, a program of three operations: y = w x, s = the sum of y, f = s s, with w = (2, 4) at x = (1, 1/2): y = (2, 2), s = 4, f = 16. The slopes are
1 in f, 2 s = 8 in s, (8, 8) in y, 8 x = (8, 4) in w and 8 w = (16, 32) in x. In FP16 half the spacing around 2^k is 2^(k - 11): x costs
16 / 2048 + 32 / 4096 = 1/64, w 8 / 1024 + 4 / 512 = 1/64, y 2 (8 / 1024) = 1/64, s 8 / 512 = 1/64 and f 1 / 128. It saves 3 bytes of 8 for a tensor of two
numbers and 1 of 4 for one number, so the changes by bytes for error are x, w and y (192 each), f (128) and s (64); bfloat16, eight times the error for at most
one byte more, comes after them all. A budget of 0.06 has room for the first four, 3/64 + 1/128 = 0.0546875, and not for s: the plan is FP16 for x, w, y and f
and FP32 for s (the verify test identity.w1396.precision-three-operations).

## What it is for beside automatic differentiation

A saved program has exact derivatives, and every optimizer here uses them. A finite difference serves where they are in question or
absent: checking the rules a program's gradient is made of (`check_gradient`), and a program whose gradient is not the function's
derivative (`detach`).

## A program that calls functions of the library

A program with `Session.function` nodes has no instructions to run inside a launch. `derivative`, `jacobian`, `hessian` and
`check_gradient` take it all the same: a unit's iteration is stopped at each evaluation (`src/differentiate/ladder_asked.mojo`), every
unit's point goes to one replay of the program where it is elementwise in its points, else to a replay of its own, and the unit goes on
from the answer (`src/optimize/points_asked_run.mojo`). The points, the estimates and the tests are the functions the other route calls.
The function's values are then float32 numbers, so an estimate is good to about 1e-7 over the step: a tolerance under that ends
with status -1 or -2. So `rtol`'s default is float32's for such a program, 3.45e-4, and one given between 0 and 2^-20 is refused in
words. `check_gradient` compares with the program's own backward, a pull a value. `difference_vjp` takes
such a program for `of='derivative'` and `'jacobian'` (lane w1265; written, not compiled, not run): f'' along the direction moved is the difference of
two pulls weighed by the gradient given, about four digits. Of a Hessian it is refused in words: that gradient is a third derivative, a
difference of differences of float32 pulls, which keeps no digits.

## The stencils

h shrinks by c = `step_factor` each iteration; n = `order` / 2 rounded up. Iteration i reads, in units of h c^-i,

    central      0, +- t_p,  t_p = c^-p,       p = 0 .. n - 1
    one-sided    0, s_q,     s_q = c^(-q / 2),  q = 0 .. 2 n - 1       (their negatives to the left)

Both sets contain all but two points of the next iteration's, so each iteration after the first evaluates f twice. The estimate is
the derivative at 0 of the polynomial through the values. With the basis polynomials of Lagrange, whose derivative at 0 for a node a != 0 is
(1 / a) prod_(b != a, 0) b / (b - a):

    central      w_p = 1 / (2 t_p) prod_(m != p) t_m^2 / (t_m^2 - t_p^2)     times f(t_p) - f(-t_p)
    one-sided    w_q = 1 / s_q prod_(m != q) s_m / (s_m - s_q)               times f(s_q) - f(0)

SciPy solves a Vandermonde system for the same numbers. The products are made once a call, on the host, in float64. Since the
weights add up to 0 with f(0)'s, sums over differences need no weight for it, and a constant has the derivative 0 exactly.
For order 4 and c = 2: -1/6 and 4/3. The error of an order 2 n central estimate is f^(2n+1) h^(2n) / (2n+1)! prod t_p^2.

## The iteration

An element's error is the distance between its last two estimates. It ends with status 0 where the error is under
atol + rtol |df|, -3 where the estimate (or x) is not finite, -1 where the error is more than ten times the last one, -2 after `maxiter`
iterations: SciPy's tests, in its order, with its defaults for float64.

`nfev` is SciPy's: f(x) once, then 2 n points, then 2 an iteration. A central stencil reads f(x) with the weight 0, as SciPy's does, so a function that
is no number at x has no derivative there (status -3) whatever its values beside x are. The outer stencil of a Hessian likewise: its
count is the sum over the inner derivatives at x and at each outer point.

One unit (an element; a variable of a point; a pair of variables of a point) runs all its iterations in one thread, so a call is one launch and
nothing is read back between two iterations. The values a unit follows (the outputs of a program of several) stop each by
itself. SciPy runs the elements together and drops those that ended: the answers are the same, since no element reads another's.

The Hessian nests the iteration: the outer stencil moves x_i, its values are derivatives in x_j found to a hundredth of the
tolerance. Each pair i >= j is computed once and stands in both places. An rtol under 100 epsilons is raised to that for the inner one,
with SciPy's warning.

**Precision.** The program, the stencil and the sums are evaluated in binary64 (`usermodel/eval.mojo` over 64-bit words, as the
quadrature functions do), on Apple's GPUs by integer arithmetic. In float32 a difference with h = 2^-5 keeps five digits at best.

## Differences from SciPy

* f is a program, not a Python function; `callback` takes only None, and so does `derivative`'s `kwargs`, since a program's inputs have no
  names.
* A Hessian's `nfev` is that of the pair i >= j, which is computed once: SciPy computes both orders and counts each.
* `preserve_shape=True`: a program of one x that answers several values (as `integrate.tanhsinh` takes one), or a program that takes
  all of x and answers as many.
* `jacobian` and `hessian` take `args`, numbers every point shares.
* `step_factor` 0 and 1 are refused in words; `order` is at most 512 and `maxiter` at most 1,048,576.

## The gradient

The answer of `derivative` approximates f', whose derivative is f''. So its gradient is not taken through the stencil: for the
direction v that a unit moved (x, or variable j) and the gradient g given in the program's values, one sweep forward over reverse of the program
(`um_backward_tangent`) gives

    sum_o g_o d/dz (df_o / dv)     for every input z, x's and args', at once

exactly but for float32's rounding, at the cost of about four evaluations a unit. For a Hessian that would need third derivatives, which the
evaluator does not form: with t_z = df / dz, exact by one forward sweep, d(d2f / dx_i dx_j) / dz is the Hessian of t_z, found by the Hessian's own
formula. Where an array was broadcast, the terms of the elements that read one number are added up, in runs of 256, one thread a run.

`difference_vjp` is linear in the gradient it is given, so a recorded one of a derivative has its gradient there: one more call of it, with x and args
written out over the grid and a gradient of ones, answers every d(df_e)/dx and d(df_e)/dargs. In x and args it would need third derivatives:
refused in words.

By hand, for f = k x^2: df = 2 k x, d(df)/dx = 2 k, d(df)/dk = 2 x.
