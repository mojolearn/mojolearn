# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METHODS' OWN ARITHMETIC over the unknowns of a least-squares solve: what optimize/lsq_drive_cells.mojo's stages and optimize/trf_linear_body.mojo call
between their vectors. Lane S10e, 2027-01-02: these stood in optimize/lsq_body.mojo over float32; their statements are the same, over the numbers of the
solve's word W (core/width_num.mojo). The pinned decisions L1 to L5 are that file's note; of binary64 words eps is 2^-52.

No launch, no allocation, no state."""
from core.width_num import Num, NumWords, nabs as opt_abs, neps, nfix, ninf as _nd_inf, nint
from optimize.lsq_model import model_column_scale
from optimize.width_numbers import (
    nadd as _nd_add, ndiv as _nd_div, ndot as opt_dot, nmax as opt_max, nmin as opt_min, nmul as _nd_mul, nnext, nsqrt as opt_sqrt, nsub as _nd_sub,
)


@always_inline
def lsq_root_eps[W: DType]() -> Num[W]:
    """The square root of the word's epsilon: 2^-11.5 rounded, or 2^-26."""
    comptime if W == DType.uint64:
        return nfix[W, 1.4901161193847656e-08]()
    else:
        return nfix[W, 3.4526698300124393e-04]()


@always_inline
def column_scales[W: DType](norms: NumWords[W], n: Int, keep: Bool, scale: NumWords[W]):
    """`model_column_scale` of every column, from the norms a model leaves (`LsqProblem.model_queue`)."""
    for k in range(n):  # small-loop(over the unknowns)
        scale[k] = Num[W](model_column_scale(norms[k].w, keep, scale[k].w))


@always_inline
def curve_of[W: DType](bent: Num[W], diag: NumWords[W], bounded: Bool, u: NumWords[W], v: NumWords[W], n: Int) -> Num[W]:
    """u^T (A^T A) v for the scaled Jacobian A of the iteration, where (J diag(d) u) . (J diag(d) v) is `bent`
    (`LsqModel.curves`): with bounds, their diagonal block added."""
    var acc = bent
    if bounded:
        for k in range(n):  # small-loop(over the unknowns)
            acc = _nd_add(acc, _nd_mul(diag[k], _nd_mul(u[k], v[k])))
    return acc


@always_inline
def to_bound[W: DType](x: NumWords[W], s: NumWords[W], lo: NumWords[W], hi: NumWords[W], n: Int) -> Num[W]:
    """scipy's `step_size_to_bound`: the t >= 0 at which x + t s first meets a bound."""
    var t = _nd_inf[W]()
    for k in range(n):  # small-loop(over the unknowns)
        if s[k] != nint[W](0):
            t = opt_min(t, opt_max(_nd_div(_nd_sub(lo[k], x[k]), s[k]), _nd_div(_nd_sub(hi[k], x[k]), s[k])))
    return t


@always_inline
def to_region[W: DType](p: NumWords[W], s: NumWords[W], n: Int, delta: Num[W]) -> Num[W]:
    """scipy's `intersect_trust_region`: the larger t with |p + t s| = delta (p inside)."""
    var a = opt_dot(s, s, n)
    if a == nint[W](0):
        return nint[W](0)
    var b = opt_dot(p, s, n)
    var c = opt_min(_nd_sub(opt_dot(p, p, n), _nd_mul(delta, delta)), nint[W](0))
    var root = opt_sqrt(_nd_sub(_nd_mul(b, b), _nd_mul(a, c)))
    var q = -_nd_add(b, root if b >= nint[W](0) else -root)
    if q == nint[W](0):
        return nint[W](0)
    return opt_max(_nd_div(q, a), _nd_div(c, q))


@always_inline
def least_on[W: DType](a: Num[W], b: Num[W], lo: Num[W], hi: Num[W], c: Num[W], mut value: Num[W]) -> Num[W]:
    """scipy's `minimize_quadratic_1d`: the least of a t^2 + b t + c on [lo, hi], its value in `value`."""
    var t = lo
    value = _nd_add(_nd_mul(lo, _nd_add(_nd_mul(a, lo), b)), c)
    var y = _nd_add(_nd_mul(hi, _nd_add(_nd_mul(a, hi), b)), c)
    if y < value:
        t = hi
        value = y
    if a != nint[W](0):
        var e = _nd_div(_nd_mul(nfix[W, -0.5](), b), a)
        if lo < e and e < hi:
            y = _nd_add(_nd_mul(e, _nd_add(_nd_mul(a, e), b)), c)
            if y < value:
                t = e
                value = y
    return t


@always_inline
def lsq_make_feasible[W: DType](x: NumWords[W], lo: NumWords[W], hi: NumWords[W], n: Int, touch: Bool):
    """scipy's `make_strictly_feasible`: a coordinate on (or, without `touch`, within L3 of) a bound moves inside, by
    one number of the word with `touch`, else by L3's distance."""
    var eps = neps[W]()
    for k in range(n):  # small-loop(over the unknowns)
        var below = _nd_sub(x[k], lo[k])
        var above = _nd_sub(hi[k], x[k])
        var a = _nd_mul(_nd_mul(nint[W](4), eps), opt_max(nint[W](1), opt_abs(lo[k])))
        var b = _nd_mul(_nd_mul(nint[W](4), eps), opt_max(nint[W](1), opt_abs(hi[k])))
        var v = x[k]
        if touch:
            if x[k] <= lo[k]:
                v = nnext(lo[k], True)
            elif x[k] >= hi[k]:
                v = nnext(hi[k], False)
        elif opt_abs(lo[k]) < _nd_inf[W]() and below <= opt_min(above, a):
            v = _nd_add(lo[k], a)
        elif opt_abs(hi[k]) < _nd_inf[W]() and above <= opt_min(below, b):
            v = _nd_sub(hi[k], b)
        if v < lo[k] or v > hi[k]:
            v = _nd_mul(nfix[W, 0.5](), _nd_add(lo[k], hi[k]))
        x[k] = v


@always_inline
def lsq_feasible_start[W: DType](lo: Num[W], hi: Num[W]) -> Num[W]:
    """scipy's `_initialize_feasible` for one parameter (curve_fit without p0): 1, the middle of two finite bounds, or
    1 inside a single one. The one body (audit w1334): optimize/lsq_fn_entry.mojo `_start` on host bounds,
    optimize/lsq_drive.mojo `lsq_bounds_kernel` on bounds that lie on the device."""
    if lo > -_nd_inf[W]() and hi < _nd_inf[W]():
        return _nd_mul(nfix[W, 0.5](), _nd_add(lo, hi))
    if lo > -_nd_inf[W]():
        return _nd_add(lo, nint[W](1))
    if hi < _nd_inf[W]():
        return _nd_sub(hi, nint[W](1))
    return nint[W](1)


@always_inline
def lsq_active_code[W: DType](x: Num[W], lo: Num[W], hi: Num[W], xtol: Num[W]) -> Int:
    """scipy's `find_active_constraints` for one variable: -1 at its lower bound, 1 at its upper one, 0 between, within
    xtol of it. The one body: `lsq_active` on host words, optimize/lsq_drive_cells.mojo `active_cell` on the solve's."""
    var below = _nd_sub(x, lo)
    var above = _nd_sub(hi, x)
    var code = 0
    if opt_abs(lo) < _nd_inf[W]() and below <= opt_min(above, _nd_mul(xtol, opt_max(nint[W](1), opt_abs(lo)))):
        code = -1
    if opt_abs(hi) < _nd_inf[W]() and above <= opt_min(below, _nd_mul(xtol, opt_max(nint[W](1), opt_abs(hi)))):
        code = 1
    return code


def lsq_active[W: DType](x: NumWords[W], lo: NumWords[W], hi: NumWords[W], n: Int, xtol: Num[W], dst: MutPointer[Int32, MutUntrackedOrigin]):
    """scipy's `find_active_constraints`: -1 at a lower bound, 1 at an upper one, 0 between, within xtol of it."""
    for k in range(n):  # small-loop(over the unknowns)
        dst[unsafe_offset=k] = Int32(lsq_active_code(x[k], lo[k], hi[k], xtol))


@always_inline
def ending_of[W: DType](fallen: Num[W], cost: Num[W], dx: Num[W], xn: Num[W], ratio: Num[W], ftol: Num[W], xtol: Num[W]) -> Int:
    """scipy's `check_termination`; -1: go on."""
    var by_f = fallen < _nd_mul(ftol, cost) and ratio > nfix[W, 0.25]()
    var by_x = dx < _nd_mul(xtol, _nd_add(xtol, xn))
    if by_f and by_x:
        return 4
    if by_f:
        return 2
    return 3 if by_x else -1


@always_inline
def dogleg_box[W: DType](x: NumWords[W], newton: NumWords[W], g: NumWords[W], held: NumWords[W], qa: Num[W], qb: Num[W], reach: Num[W],
                             scale: NumWords[W], lo: NumWords[W], hi: NumWords[W], n: Int, low: NumWords[W], high: NumWords[W], step: NumWords[W],
                             diff: NumWords[W], hit: NumWords[W]) -> Bool:
    """dogbox.py's `dogleg_step` over the variables with held[k] = 0: the Newton step inside the box of the bounds and
    of `reach` times scale, else the point where the path from the Cauchy step to it leaves the box. hit[k]: -1 or 1
    where a bound of the problem stops it. True when the trust region's own side does."""
    var whole = True
    for k in range(n):  # small-loop(over the unknowns)
        var r = _nd_mul(reach, scale[k])
        low[k] = opt_max(_nd_sub(lo[k], x[k]), -r)
        high[k] = opt_min(_nd_sub(hi[k], x[k]), r)
        hit[k] = nint[W](0)
        if held[k] == nint[W](0) and (newton[k] < low[k] or newton[k] > high[k]):
            whole = False
    if whole:
        for k in range(n):  # small-loop(over the unknowns)
            step[k] = newton[k]
        return False
    var most = _nd_inf[W]()
    for k in range(n):  # small-loop(over the unknowns): the room along -g
        if held[k] == nint[W](0) and g[k] != nint[W](0):
            most = opt_min(most, opt_max(_nd_div(low[k], -g[k]), _nd_div(high[k], -g[k])))
    var value = nint[W](0)
    var t = least_on(qa, qb, nint[W](0), most, nint[W](0), value)
    var least = _nd_inf[W]()
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_mul(-t, g[k]) if held[k] == nint[W](0) else nint[W](0)
        diff[k] = _nd_sub(newton[k], step[k])
        if diff[k] != nint[W](0):
            least = opt_min(least, opt_max(_nd_div(_nd_sub(low[k], step[k]), diff[k]), _nd_div(_nd_sub(high[k], step[k]), diff[k])))
    var region = False
    for k in range(n):  # small-loop(over the unknowns): the sides that stop the path
        if diff[k] == nint[W](0):
            continue
        if opt_max(_nd_div(_nd_sub(low[k], step[k]), diff[k]), _nd_div(_nd_sub(high[k], step[k]), diff[k])) == least:
            var r = _nd_mul(reach, scale[k])
            if diff[k] < nint[W](0):
                if low[k] == _nd_sub(lo[k], x[k]):
                    hit[k] = nint[W](-1)
                if low[k] == -r:
                    region = True
            else:
                if high[k] == _nd_sub(hi[k], x[k]):
                    hit[k] = nint[W](1)
                if high[k] == r:
                    region = True
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_add(step[k], _nd_mul(least, diff[k]))
    return region
