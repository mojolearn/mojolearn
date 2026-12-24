# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SciPy's finite-difference derivatives of a solve, written ONCE (lane w829, 2026-12-24) for the kernels and the host
tasks: hess='2-point' and '3-point' of minimize, jac= and hess= of NonlinearConstraint (scipy/optimize/_numdiff.py).

  difference_product   H v from gradients (`_linear_operator_difference`): minimize's objective, or a constraint's values
                       weighted by their multipliers (kind OBJ_WEIGHED)
                         forward  (g(x + h v) - g(x)) / h                     h = eps^(1/2) max(1, |x|) / |v|
                         central  (g(x + h v) - g(x - h v)) / (2 h)           h = eps^(1/3) max(1, |x|) / |v|
  difference_column    column k of a program's Jacobian from its values (`_dense_difference`)
                         forward  (f(x + h e_k) - f(x)) / h                   h = eps^(1/2) sign(x_k) max(1, |x_k|)
                         central  (f(x + h e_k) - f(x - h e_k)) / (2 h)       h = eps^(1/3) max(1, |x_k|)
                       divided by the step that float32 made, as SciPy's

eps is float32's, the word the programs run in (SciPy's rule: the precision of f and x). SciPy's product has no factor
max(1, |x|): its float64 step resolves any x in use, a float32 step of 3.5e-4 does not move an x of 10^4. For |x| <= 1 the
two steps are one.

'cs', the complex step, is the imaginary part of g(x + i h v) / h. Its error is of order h^2 = eps, one rounding, and
its first order term is what the exact product computes by its tangent sweep (usermodel/eval.mojo
`um_hessian_product`): the callers run that sweep for it, and nothing here. A constraint's word is then DIFF_EXACT
(`difference_scheme`); the objective's stays DIFF_COMPLEX, whose products scipy's njev counts, a gradient each
(`difference_gradients`).

The callers hold these behind a compile-time parameter, so a solve with the exact derivatives compiles none of it.
Module state: none."""
from checks.numerics import _nd_add, _nd_div, _nd_mul, _nd_sub
from optimize.kept_body import kept_times
from optimize.linalg_body import PF, opt_abs, opt_dot, opt_max, opt_norm_inf, opt_sqrt
from optimize.objective_body import opt_hessian_product, opt_objective
from usermodel.eval import um_backward, um_forward, um_header, um_load_inputs, um_read_inputs, um_ref
from usermodel.words import UH_OUT, UH_SLOTS

comptime DIFF_EXACT = 0
comptime DIFF_FORWARD = 1
comptime DIFF_CENTRAL = 2
comptime DIFF_COMPLEX = 3  # the objective's hess='cs': the exact product, a gradient in scipy's count
comptime DIFF_KEPT = 4     # minimize's word of a Hessian kept by BFGS or SR1 (kept_body.mojo), no scheme of this file's

# ---- where a solve's Hessian comes from (`hessian_along`), a compile-time word
comptime HOW_EXACT = 0
comptime HOW_DIFFERENCE = 1
comptime HOW_KEPT = 2

#: a program's values weighted by `b` (`m` of them; `alpha` < 0: by -b), the kind of `difference_product` beside words.mojo's
comptime OBJ_WEIGHED = 100

comptime _ROOT = Float32(3.4526698300124393e-04)  # float32's eps^(1/2)
comptime _CUBE = Float32(4.92156660115185e-03)    # eps^(1/3)

# ---- the schemes of trust-constr's derivatives (trust_constr_body.mojo DIFF), a word each
comptime DF_HESS = 0       # the objective's Hessian
comptime DF_EQ_JAC = 1     # the program that is 0
comptime DF_IQ_JAC = 2     # the program that is at least 0
comptime DF_EQ_HESS = 3
comptime DF_IQ_HESS = 4
comptime DF_LEN = 5


def difference_scheme(word: Int) -> Int:
    """The scheme of a constraint's word: 1 '2-point', 2 '3-point', 3 'cs' (module note)."""
    return word if word == DIFF_FORWARD or word == DIFF_CENTRAL else DIFF_EXACT


@always_inline
def difference_gradients(scheme: Int) -> Int:
    """The gradients one Hessian product of `scheme` evaluates in scipy, which counts them in njev."""
    if scheme == DIFF_CENTRAL:
        return 2
    return 0 if scheme == DIFF_EXACT else 1


@always_inline
def rule_weigh(plan: PF, count: Int, scr: PF, v: PF, sign: Bool):
    """The adjoints of the values weighted by v (`sign`: by -v), which `um_hessian_product` reads."""
    var slots = um_header(plan, UH_SLOTS)
    var adj = scr + slots
    for e in range(slots):  # small-loop(over the program's words)
        adj[e] = Float32(0)
    var first = um_header(plan, UH_OUT)
    if first >= 0:
        for i in range(count):  # small-loop(over the program's values)
            adj[first + i] = -v[i] if sign else v[i]
        um_backward(plan, scr)


@always_inline
def _slope(kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, tmp: PF):
    """The gradient at x of an objective (words.mojo OBJ_*), or of OBJ_WEIGHED's sum, into g."""
    if kind != OBJ_WEIGHED:
        _ = opt_objective(kind, x, n, A, b, m, alpha, g, True, tmp)
        return
    um_load_inputs(A, tmp, x)
    um_forward(A, tmp)
    rule_weigh(A, m, tmp, b, alpha < Float32(0))
    um_read_inputs(A, tmp + um_header(A, UH_SLOTS), g)


@always_inline
def _moved(dst: PF, x: PF, h: Float32, v: PF, n: Int):
    for j in range(n):  # small-loop(over the variables)
        dst[j] = _nd_add(x[j], _nd_mul(h, v[j]))


@always_inline
def difference_product(scheme: Int, kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, v: PF, hv: PF,
                       tmp: PF, spare: PF):
    """hv = H v by `scheme` (module note). `g`: the gradient at x (the forward difference reads it; it may be spare + n);
    `tmp`: the words of one evaluation; `spare`: 2 n words."""
    var size = opt_sqrt(opt_dot(v, v, n))
    if not (size > Float32(0)):
        for j in range(n):  # small-loop(over the variables)
            hv[j] = Float32(0)
        return
    var central = scheme == DIFF_CENTRAL
    var h = _nd_div(_nd_mul(_CUBE if central else _ROOT, opt_max(Float32(1), opt_norm_inf(x, n))), size)
    var below = spare + n
    _moved(spare, x, h, v, n)
    _slope(kind, spare, n, A, b, m, alpha, hv, tmp)
    if central:
        _moved(spare, x, -h, v, n)
        _slope(kind, spare, n, A, b, m, alpha, below, tmp)
        h = _nd_mul(Float32(2), h)
        for j in range(n):  # small-loop(over the variables)
            hv[j] = _nd_div(_nd_sub(hv[j], below[j]), h)
    else:
        for j in range(n):  # small-loop(over the variables)
            hv[j] = _nd_div(_nd_sub(hv[j], g[j]), h)


@always_inline
def hessian_along[HOW: Int](scheme: Int, kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF,
                            g: PF, v: PF, hv: PF, work: PF, spare: PF):
    """hv = the objective's Hessian at x times v: exact (`state`: the gradient's words at x); HOW_DIFFERENCE: by `scheme` (g
    and `spare`: `difference_product`; DIFF_COMPLEX and DIFF_EXACT: exact); HOW_KEPT: the matrix a quasi-Newton formula
    keeps, which `work` then is."""
    comptime if HOW == HOW_DIFFERENCE:
        if scheme == DIFF_FORWARD or scheme == DIFF_CENTRAL:
            difference_product(scheme, kind, x, n, A, b, m, alpha, g, v, hv, work, spare)
        else:
            opt_hessian_product(kind, x, n, A, b, m, alpha, state, v, hv, work)
    elif HOW == HOW_KEPT:
        kept_times(work, v, n, hv)
    else:
        opt_hessian_product(kind, x, n, A, b, m, alpha, state, v, hv, work)


@always_inline
def difference_column(scheme: Int, plan: PF, x: PF, n: Int, k: Int, held: PF, scr: PF, xt: PF, dst: PF, count: Int):
    """d output / d x_k by `scheme`: `count` words. `held`: the program's words evaluated at x (only read); `scr`: S words;
    `xt`: n words."""
    for j in range(n):  # small-loop(over the variables)
        xt[j] = x[j]
    var central = scheme == DIFF_CENTRAL
    var h = _nd_mul(_CUBE if central else _ROOT, opt_max(Float32(1), opt_abs(x[k])))
    if not central and x[k] < Float32(0):
        h = -h
    var first = um_header(plan, UH_OUT)
    xt[k] = _nd_add(x[k], h)
    var width = _nd_sub(xt[k], x[k])
    um_load_inputs(plan, scr, xt)
    um_forward(plan, scr)
    var at = um_ref(plan, scr, first)
    for e in range(count):  # small-loop(over the program's values)
        dst[e] = at[e]
    if central:
        var above = xt[k]
        xt[k] = _nd_sub(x[k], h)
        width = _nd_sub(above, xt[k])
        um_load_inputs(plan, scr, xt)
        um_forward(plan, scr)
    else:
        at = um_ref(plan, held, first)
    for e in range(count):  # small-loop(over the program's values)
        dst[e] = _nd_div(_nd_sub(dst[e], at[e]), width)
