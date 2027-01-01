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
                       divided by the step that float32 made, as SciPy's; h by finite_diff_rel_step, and turned round, cut
                       or taken on one side beside a bound, as SciPy's (`difference_step`)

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
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub
from optimize.given_product import given_product
from optimize.kept_body import kept_times
from optimize.linalg_body import PF, opt_abs, opt_dot, opt_max, opt_min, opt_norm_inf, opt_sqrt
from optimize.asked_rules import ask_rule_values, rules_objective  # lane w1254: the asking instances
from optimize.objective_body import opt_hessian_product
from optimize.usermodel_objective import OBJ_ASKED  # lane w1401: `asked_product`
from usermodel.asked import ask_exact
from usermodel.asked_vector import ask_second
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_load_inputs, um_read_inputs, um_ref
from usermodel.words import UH_OUT, UH_SLOTS

comptime DIFF_EXACT = 0
comptime DIFF_FORWARD = 1
comptime DIFF_CENTRAL = 2
comptime DIFF_COMPLEX = 3  # the objective's hess='cs': the exact product, a gradient in scipy's count
comptime DIFF_KEPT = 4     # the word of a Hessian kept by BFGS or SR1 (kept_body.mojo), no scheme of this file's
comptime DIFF_GIVEN = 5    # minimize's hessp: the caller's own program of the product (given_product.mojo)
comptime DIFF_ASKED = 6    # lane w1401, an asking instance alone: the exact product of an objective whose program calls the library (`hessian_along`)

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
# ---- behind them (`marks`), n words each: finite_diff_rel_step (0: the default step), the sides a Jacobian's steps stay
# inside, lower then upper; then the settings of the matrix a constraint's Hessian is kept in (words.mojo KF_*)
comptime DF_MARKS = 3

comptime _NO_SIDE = Float32(1.0e30)  # as minimize's bounds: such a side is none


def difference_scheme(word: Int) -> Int:
    """The scheme of a constraint's word: 1 '2-point', 2 '3-point', 3 'cs' (module note)."""
    return word if word == DIFF_FORWARD or word == DIFF_CENTRAL else DIFF_EXACT


@always_inline
def asked_scheme(scheme: Int) -> Int:
    """The scheme of a Hessian of a program that calls the library (lane w1254): the caller's difference ('2-point',
    '3-point'), or, where the exact one was asked for, DIFF_ASKED (lane w1401): the replay's own second derivative where
    its rounds answer one, else the central difference of two gradients (`hessian_along`). The same float32 operations on
    every column either way."""
    if scheme == DIFF_EXACT or scheme == DIFF_COMPLEX:
        return DIFF_ASKED
    return scheme if scheme == DIFF_FORWARD else DIFF_CENTRAL


@always_inline
def difference_gradients(scheme: Int) -> Int:
    """The gradients one Hessian product of `scheme` evaluates in scipy, which counts them in njev. (DIFF_ASKED: none, as
    an exact product; where its rounds fell back on differences the two gradients a product are not in this count.)"""
    if scheme == DIFF_CENTRAL:
        return 2
    return 0 if scheme == DIFF_EXACT or scheme == DIFF_GIVEN or scheme == DIFF_ASKED else 1


@always_inline
def rule_weigh(plan: PF, count: Int, scr: PF, v: PF, sign: Bool):
    """The adjoints of the values weighted by v (`sign`: by -v), which `um_hessian_product` reads."""
    var adj = um_adjoints_zeroed(plan, scr)
    var first = um_header(plan, UH_OUT)
    if first >= 0:
        for i in range(count):  # small-loop(over the program's values)
            adj[unsafe_offset=first + i] = -v[unsafe_offset=i] if sign else v[unsafe_offset=i]
        um_backward(plan, scr)


@always_inline
def _slope[ASKS: Bool = False](kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, tmp: PF):
    """The gradient at x of an objective (words.mojo OBJ_*), or of OBJ_WEIGHED's sum, into g. ASKS (lane w1254): the
    objective may be one whose program calls the library (optimize/asked_rules.mojo)."""
    if kind != OBJ_WEIGHED:
        _ = rules_objective[ASKS](kind, x, n, A, b, m, alpha, g, True, tmp)
        return
    um_load_inputs(A, tmp, x)
    um_forward(A, tmp)
    rule_weigh(A, m, tmp, b, alpha < Float32(0))
    um_read_inputs(A, tmp.unsafe_offset(um_header(A, UH_SLOTS)), g)


@always_inline
def _moved(dst: PF, x: PF, h: Float32, v: PF, n: Int):
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_mul(h, v[unsafe_offset=j]))


@always_inline
def difference_product[ASKS: Bool = False](scheme: Int, kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32,
                                           g: PF, v: PF, hv: PF, tmp: PF, spare: PF, rel: Float32):
    """hv = H v by `scheme` (module note). `g`: the gradient at x (the forward difference reads it; it may be spare + n);
    `tmp`: the words of one evaluation; `spare`: 2 n words. `rel`: scipy's finite_diff_rel_step, the step over |v| (0: the
    default). ASKS: `_slope`; where a gradient is pending the words are of no use and the caller leaves."""
    var size = opt_sqrt(opt_dot(v, v, n))
    if not (size > Float32(0)):
        for j in range(n):  # small-loop(over the variables)
            hv[unsafe_offset=j] = Float32(0)
        return
    var central = scheme == DIFF_CENTRAL
    var reach = rel
    if rel == Float32(0):
        reach = _nd_mul(_CUBE if central else _ROOT, opt_max(Float32(1), opt_norm_inf(x, n)))
    var h = _nd_div(reach, size)
    var below = spare.unsafe_offset(n)
    _moved(spare, x, h, v, n)
    _slope[ASKS](kind, spare, n, A, b, m, alpha, hv, tmp)
    if central:
        _moved(spare, x, -h, v, n)
        _slope[ASKS](kind, spare, n, A, b, m, alpha, below, tmp)
        h = _nd_mul(Float32(2), h)
        for j in range(n):  # small-loop(over the variables)
            hv[unsafe_offset=j] = _nd_div(_nd_sub(hv[unsafe_offset=j], below[unsafe_offset=j]), h)
    else:
        for j in range(n):  # small-loop(over the variables)
            hv[unsafe_offset=j] = _nd_div(_nd_sub(hv[unsafe_offset=j], g[unsafe_offset=j]), h)


@always_inline
def hessian_along[HOW: Int, ASKS: Bool = False](scheme: Int, kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32,
                                                state: PF, g: PF, v: PF, hv: PF, work: PF, spare: PF):
    """hv = the objective's Hessian at x times v: exact (`state`: the gradient's words at x); HOW_DIFFERENCE: by `scheme` (g
    and `spare`: `difference_product`; DIFF_GIVEN: the caller's program; DIFF_COMPLEX and DIFF_EXACT: exact); HOW_KEPT: the matrix a quasi-Newton formula
    keeps, which `work` then is. ASKS: an objective whose program calls the library: its callers name `asked_scheme`'s, its
    product asked of the rounds (minimize's hessp, or the replay's second derivative) or a difference."""
    comptime if HOW == HOW_DIFFERENCE:
        var how = scheme
        comptime if ASKS:
            # lane w1401, DIFF_ASKED (one compare a product of an asking instance, none of any other): an objective whose
            # program calls the library (OBJ_ASKED: A its tape, b its state) asks the product itself, ONE ask
            # (usermodel/asked_vector.mojo `ask_second`: the replay's second derivative, through every function the
            # program calls), where its rounds answer one (usermodel/asked.mojo `ask_exact`: the tape's word, which the
            # rounds clear when the replay refuses a second derivative). Else, and for every other objective of such an
            # instance, the central difference of two gradients, as before, by the one `difference_product` below
            if scheme == DIFF_ASKED:
                if kind == OBJ_ASKED:
                    if ask_exact(A):
                        ask_second(A, b, x, v, hv)
                        return
                how = DIFF_CENTRAL
        if how == DIFF_FORWARD or how == DIFF_CENTRAL:
            difference_product[ASKS](how, kind, x, n, A, b, m, alpha, g, v, hv, work, spare, Float32(0))
        elif how == DIFF_GIVEN:
            given_product(A, x, v, n, hv, work)
        else:
            opt_hessian_product(kind, x, n, A, b, m, alpha, state, v, hv, work)
    elif HOW == HOW_KEPT:
        kept_times(work, v, n, hv)
    else:
        opt_hessian_product(kind, x, n, A, b, m, alpha, state, v, hv, work)


@always_inline
def difference_step(central: Bool, x: Float32, rel: Float32, lo: Float32, hi: Float32, mut one_sided: Bool) -> Float32:
    """scipy's step of one variable at x (`_compute_absolute_step`, then `_adjust_scheme_to_bounds`): `rel` |x|, or by
    default (`rel` 0, or a step that does not move x) eps^(1/2) or eps^(1/3) of the larger of 1 and |x|, away from 0; then
    inside [lo, hi] (a side of magnitude 1e30 or more, or no number, is none). Forward: turned round where it leaves and
    the other way has room, else to the farther side. Central: where one of its two points would leave, both points on the
    farther side (`one_sided`: at h and 2 h), or, if that is no shorter than to the nearer side, the central pair that
    reaches it. 0: the two sides meet at x."""
    var h = _nd_mul(_CUBE if central else _ROOT, opt_max(Float32(1), opt_abs(x)))
    if rel != Float32(0):
        var asked = _nd_mul(rel, opt_abs(x))
        if _nd_sub(_nd_add(x, -asked if x < Float32(0) else asked), x) != Float32(0):
            h = asked
    if x < Float32(0):
        h = -h
    var below = _nd_sub(x, lo) if opt_abs(lo) < _NO_SIDE else _nd_inf()
    var above = _nd_sub(hi, x) if opt_abs(hi) < _NO_SIDE else _nd_inf()
    one_sided = False
    if not central:
        if opt_abs(h) <= opt_max(below, above):
            var room = above if h > Float32(0) else below
            return h if opt_abs(h) <= room else -h
        return above if above >= below else -below
    h = opt_abs(h)
    if below >= h and above >= h:
        return h
    var far = opt_max(below, above)
    var near = opt_min(below, above)
    h = opt_min(h, _nd_mul(Float32(0.5), far))
    if h <= near:
        return near
    one_sided = True
    return h if above >= below else -h


@always_inline
def _values_at[ASKS: Bool](plan: PF, xt: PF, n: Int, scr: PF, first: Int, count: Int, state: PF, table: PF) -> PF:
    """The program's values at xt: where they stand in `scr` after an evaluation there. ASKS: the rows of an asked program
    (asked_rules.mojo), written to `scr`."""
    comptime if ASKS:
        ask_rule_values(plan, state, table, count, xt, n, scr)
        return scr
    else:
        um_load_inputs(plan, scr, xt)
        um_forward(plan, scr)
        return um_ref(plan, scr, first)


@always_inline
def _held_values[ASKS: Bool](plan: PF, held: PF, first: Int) -> PF:
    """The program's values among the words `held` of an evaluation; ASKS: `held` is the rows themselves."""
    comptime if ASKS:
        return held
    else:
        return um_ref(plan, held, first)


@always_inline
def difference_column(scheme: Int, plan: PF, x: PF, n: Int, k: Int, held: PF, scr: PF, xt: PF, dst: PF, count: Int,
                      rel: Float32, lo: Float32, hi: Float32):
    """`difference_column_of` a program the point evaluator runs."""
    difference_column_of[False](scheme, plan, x, n, k, held, scr, xt, dst, count, rel, lo, hi, plan, plan)


@always_inline
def difference_column_of[ASKS: Bool](
    scheme: Int, plan: PF, x: PF, n: Int, k: Int, held: PF, scr: PF, xt: PF, dst: PF, count: Int, rel: Float32,
    lo: Float32, hi: Float32, state: PF, table: PF):
    """d output / d x_k by `scheme`: `count` words. `held`: the program's words evaluated at x (only read); `scr`: S words;
    `xt`: n words. `rel`, `lo`, `hi`: `difference_step`. ASKS (lane w1254): `plan` is the tape of a program that calls the
    library, `state` and `table` its ask state and row table, `held` its rows at x, `scr` `count` words."""
    for j in range(n):  # small-loop(over the variables)
        xt[unsafe_offset=j] = x[unsafe_offset=j]
    var central = scheme == DIFF_CENTRAL
    var one_sided = False
    var h = difference_step(central, x[unsafe_offset=k], rel, lo, hi, one_sided)
    if h == Float32(0):  # a variable that its bounds hold still
        for e in range(count):  # small-loop(over the program's values)
            dst[unsafe_offset=e] = Float32(0)
        return
    var first = um_header(plan, UH_OUT)
    xt[unsafe_offset=k] = _nd_add(x[unsafe_offset=k], h)
    var width = _nd_sub(xt[unsafe_offset=k], x[unsafe_offset=k])
    var at = _values_at[ASKS](plan, xt, n, scr, first, count, state, table)
    for e in range(count):  # small-loop(over the program's values)
        dst[unsafe_offset=e] = at[unsafe_offset=e]
    if one_sided:  # (-3 f(x) + 4 f(x + h) - f(x + 2 h)) over the step to x + 2 h
        xt[unsafe_offset=k] = _nd_add(x[unsafe_offset=k], _nd_mul(Float32(2), h))
        width = _nd_sub(xt[unsafe_offset=k], x[unsafe_offset=k])
        at = _values_at[ASKS](plan, xt, n, scr, first, count, state, table)
        var here = _held_values[ASKS](plan, held, first)
        for e in range(count):  # small-loop(over the program's values)
            var rise = _nd_sub(_nd_mul(Float32(4), dst[unsafe_offset=e]), _nd_mul(Float32(3), here[unsafe_offset=e]))
            dst[unsafe_offset=e] = _nd_div(_nd_sub(rise, at[unsafe_offset=e]), width)
        return
    if central:
        var above = xt[unsafe_offset=k]
        xt[unsafe_offset=k] = _nd_sub(x[unsafe_offset=k], h)
        width = _nd_sub(above, xt[unsafe_offset=k])
        at = _values_at[ASKS](plan, xt, n, scr, first, count, state, table)
    else:
        at = _held_values[ASKS](plan, held, first)
    for e in range(count):  # small-loop(over the program's values)
        dst[unsafe_offset=e] = _nd_div(_nd_sub(dst[unsafe_offset=e], at[unsafe_offset=e]), width)
