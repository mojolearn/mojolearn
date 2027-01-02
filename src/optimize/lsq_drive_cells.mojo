# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE METHODS OF LEAST SQUARES AS STAGES OVER THE SOLVE'S OWN WORDS (lane w1328, 2026-12-31; AGENTS.md part 2 "The GPU
path", "One body per operation"): what scipy's trf and dogbox and MINPACK's lm do with the unknowns between two passes
over the data, written once, for every column.

Before, these statements were three host functions (optimize/lsq_body.mojo `lsq_lm`, `lsq_trf`, `lsq_dogbox`) over host
lists: the point, its gradient, the scale and the step were the host's, each operation of the model was handed host
vectors and read vectors back, and a start, a solution or a gradient that a session held on the device crossed at every
use. Here the same statements, in their order, read and write ONE strip of words (optimize/lsq_drive_words.mojo)
and the model's own (optimize/lsq_model.mojo `home`, its diagonal, its products), wherever those lie:

    a GPU library   thread 0 of one launch a stage (optimize/lsq_drive.mojo `lsq_drive_kernel`), the words device memory
    a CPU library   the calling thread, the words lists

so the host column and every vendor run one body. A stage is serial on purpose: it is some tens of statements over n
words between launches that cost n^2 to n^3 (the factorizations) and m (the data), its sums are ascending (optimize/
lsq_body.mojo L5), and cut into launches of a thread an unknown it would cost more launches than it saves words.

WHAT A STAGE LEAVES: the head's words. The host reads them (DH_READ words) where the next launches depend on them:
whether More's walk asks for another damped factorization (DH_GO, DH_ROOT), which products of a step's image are needed
(DH_BENT, DH_INSIDE, DH_LOW, DH_HIGH), how many columns are free (DH_KEPT), and what follows a judged trial (DH_NEXT).
A stage that runs behind a stage that ended the solve does nothing (its first test is DH_STATUS), so what the host queued
ahead of a read moves no word.

THE WORD (lane S10e): the strip's and the model's words are W, float32 or binary64, and a number of them is core/width_num.mojo's `Num`, whose
comparisons are the word's; the arithmetic keeps the names it had over float32, whose operations these are.

No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS: none of its own (the words are `NumWords`)."""
from core.width_num import Num, NumWords, nabs as opt_abs, nfix, ninf as _nd_inf, nint
from optimize.lsq_cells import LOSS_LINEAR, LSQ_BAD_START
from optimize.lsq_drive_words import (
    DH_ALPHA, DH_BENT, DH_COST, DH_COST_TRY, DH_DELTA, DH_FALLEN, DH_FINITE, DH_FIRST, DH_FNORM, DH_FRESH, DH_GN, DH_GO,
    DH_HIGH, DH_INSIDE, DH_KEPT, DH_LENGTH, DH_LOW, DH_NEED, DH_NEXT, DH_NFEV, DH_NJEV, DH_NORM_TRY, DH_OPTIMALITY,
    DH_OUTSIDE, DH_PREDICTED, DH_QA, DH_QB, DH_RANK, DH_REGION, DH_RIDGE, DH_ROOT, DH_STATUS, DH_S_BENT, DH_S_FULL,
    DH_S_SIZE, DH_S_TURNED, DH_THETA, DH_WIDEST, DH_W_ALPHA, DH_W_LOWER, DH_W_TRIALS, DH_W_UPPER, DH_XNORM, DH_X_SIZE,
    DN_CURVE, DN_END, DN_MODEL, DN_RADIUS, DS_BOUNDED, DS_DAMP, DS_FACTOR, DS_FTOL, DS_F_SCALE, DS_GTOL, DS_JAC, DS_LM,
    DS_LOSS, DS_MAX_NFEV, DS_XTOL, DV_AH, DV_C, DV_D, DV_DIAG, DV_DIFF, DV_DV, DV_GH, DV_HELD, DV_HI, DV_HIGH, DV_HIT,
    DV_LO, DV_LOW, DV_NEWTON, DV_ON, DV_PH, DV_RH, DV_SCALE, DV_STEP, DV_TP, DV_V, DV_X, DV_XN, OPT_AGAIN, OPT_CURVED,
    OPT_INSIDE, OPT_LSMR, OPT_WALK, ST_ACTIVE, ST_BEGIN, ST_DOG_DECIDE, ST_DOG_FIRST, ST_DOG_MODEL, ST_DOG_NEWTON,
    ST_DOG_RANK, ST_JUDGE, ST_LM_DECIDE, ST_LM_END, ST_LM_MODEL, ST_PLANE_A, ST_PLANE_B, ST_PLANE_C, ST_PLANE_D,
    ST_PLANE_STEP, ST_RANK, ST_REGION, ST_SELECT_A, ST_SELECT_B, ST_START, ST_TRF_DECIDE, ST_TRF_FIRST, ST_TRF_MODEL,
    dv_at,
)
from optimize.lsq_lsmr_body import plane_a_cell, plane_b_cell, plane_c_cell, plane_d_cell, plane_step_cell
from optimize.lsq_model import MH_GRADIENT, MH_NORMS, MH_STEP
from optimize.lsq_region import (
    REGION_TRIALS, RegionStart, RegionWalk, region_damped, region_finish, region_full_rank, region_norm, region_rank_of,
)
from optimize.lsq_steps import (
    column_scales as _column_scales, curve_of as _curve, dogleg_box as _dogleg_box, ending_of as _status, least_on as _least_on,
    lsq_active_code, lsq_make_feasible, lsq_root_eps, to_bound as _to_bound, to_region as _to_region,
)
from optimize.simplex_body import VI
from optimize.width_numbers import (
    nadd as _nd_add, ndiv as _nd_div, ndot as opt_dot, nmax as opt_max, nmin as opt_min, nmul as _nd_mul, nnorm_inf as opt_norm_inf,
    nsqrt as opt_sqrt, nsub as _nd_sub,
)


@always_inline
def _vec[W: DType](w: NumWords[W], n: Int, v: Int) -> NumWords[W]:
    """Vector v of the strip."""
    return w.words_from(dv_at(n, v))


@always_inline
def _dd[W: DType](w: NumWords[W], d: NumWords[W], n: Int) -> NumWords[W]:
    """The diagonal D of the iteration: the model's own for lm (MINPACK scales in place), else the strip's DV_D."""
    if w[DS_LM] != nint[W](0):
        return d
    return _vec(w, n, DV_D)


@always_inline
def _add_one[W: DType](w: NumWords[W], at: Int) -> Num[W]:
    """A count of the head, one more (whole numbers below 2^24: exact)."""
    var v = _nd_add(w[at], nint[W](1))
    w[at] = v
    return v


# ---------------------------------------------------------------- what every method shares


@always_inline
def trial_cell[W: DType](w: NumWords[W], sums: NumWords[W], left: Int):
    """A trial point's cost from the last `left` words of its terms' sum (optimize/lsq_cells.mojo THE SUM), added
    ascending: the cost, |r| (read by lm, whose loss is linear: the terms are the squares) and whether every residual is
    finite (a NaN term says one is not)."""
    var total = nint[W](0)
    for i in range(left):  # small-loop(the sum's last words: at most LSQ_SUM_BLOCK)
        total = _nd_add(total, sums[i])
    var cost = _nd_mul(nfix[W, 0.5](), total)
    if w[DS_LOSS] != nint[W](LOSS_LINEAR):
        cost = _nd_mul(_nd_mul(nfix[W, 0.5](), _nd_mul(w[DS_F_SCALE], w[DS_F_SCALE])), total)
    w[DH_COST_TRY] = cost
    w[DH_NORM_TRY] = opt_sqrt(total)
    w[DH_FINITE] = nint[W](1) if total == total else nint[W](0)


@always_inline
def start_cell[W: DType](w: NumWords[W], n: Int, opt: Int):
    """Before the first cost: whether the start lies outside the bounds (the entry refuses it in scipy's words) and,
    OPT_INSIDE, scipy's `make_strictly_feasible` of a start on a bound (trf; dogbox starts on a bound as it is given)."""
    var x = _vec(w, n, DV_X)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var outside = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        if not (x[k] >= lo[k] and x[k] <= hi[k]):
            outside = nint[W](1)
    w[DH_OUTSIDE] = outside
    if outside == nint[W](0) and (opt & OPT_INSIDE) != 0:
        lsq_make_feasible(x, lo, hi, n, False)


@always_inline
def begin_cell[W: DType](w: NumWords[W], sums: NumWords[W], left: Int):
    """The cost at the start: the solve's first numbers, or status -2 where a residual there is not finite."""
    trial_cell(w, sums, left)
    w[DH_NFEV] = nint[W](1)
    w[DH_NJEV] = nint[W](0)
    w[DH_GO] = nint[W](0)
    w[DH_NEXT] = nint[W](DN_MODEL)
    w[DH_ALPHA] = nint[W](0)
    w[DH_DELTA] = nint[W](0)
    w[DH_XNORM] = nint[W](0)
    w[DH_FIRST] = nint[W](1)
    w[DH_FRESH] = nint[W](0)
    if w[DH_FINITE] == nint[W](0):
        w[DH_STATUS] = nint[W](LSQ_BAD_START)
        return
    w[DH_STATUS] = nint[W](-1)
    w[DH_COST] = w[DH_COST_TRY]
    w[DH_FNORM] = w[DH_NORM_TRY]


@always_inline
def _start_of[W: DType](w: NumWords[W]) -> RegionStart[W]:
    var start = RegionStart[W]()
    start.full = w[DH_S_FULL] != nint[W](0)
    start.size = w[DH_S_SIZE]
    start.turned = w[DH_S_TURNED]
    start.bent = w[DH_S_BENT]
    return start


@always_inline
def _walk_of[W: DType](w: NumWords[W]) -> RegionWalk[W]:
    var walk = RegionWalk[W]()
    walk.alpha = w[DH_W_ALPHA]
    walk.lower = w[DH_W_LOWER]
    walk.upper = w[DH_W_UPPER]
    walk.delta = w[DH_DELTA]
    return walk


@always_inline
def _walk_keep[W: DType](w: NumWords[W], walk: RegionWalk[W]):
    w[DH_W_ALPHA] = walk.alpha
    w[DH_W_LOWER] = walk.lower
    w[DH_W_UPPER] = walk.upper
    w[DH_ROOT] = opt_sqrt(walk.alpha)


@always_inline
def select_a_cell[W: DType](w: NumWords[W], n: Int):
    """trf.py's `select_step` up to the products it asks of the column: the trust-region step DV_PH in x's variables;
    where it leaves the bounds, the step cut at the bound, its reflection there (DV_RH), the scaled steepest descent
    step (DV_AH) and the interval of the reflected step's length. The host reads DH_INSIDE, DH_LOW and DH_HIGH: they say
    how many images the products are of (optimize/lsq_drive.mojo `_select_count`)."""
    var x = _vec(w, n, DV_X)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var d = _vec(w, n, DV_D)
    var gh = _vec(w, n, DV_GH)
    var ph = _vec(w, n, DV_PH)
    var ah = _vec(w, n, DV_AH)
    var rh = _vec(w, n, DV_RH)
    var step = _vec(w, n, DV_STEP)
    var t = _vec(w, n, DV_TP)
    var inside = True
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_mul(d[k], ph[k])
        var v = _nd_add(x[k], step[k])
        if v < lo[k] or v > hi[k]:
            inside = False
    if inside:
        w[DH_INSIDE] = nint[W](1)
        return
    w[DH_INSIDE] = nint[W](0)
    var stride = _to_bound(x, step, lo, hi, n)
    # the reflected direction, and the step cut at the bound
    for k in range(n):  # small-loop(over the unknowns)
        var hit = step[k] != nint[W](0) and opt_max(_nd_div(_nd_sub(lo[k], x[k]), step[k]),
                                                    _nd_div(_nd_sub(hi[k], x[k]), step[k])) == stride
        rh[k] = -ph[k] if hit else ph[k]
        ph[k] = _nd_mul(stride, ph[k])
        t[k] = _nd_add(x[k], _nd_mul(stride, step[k]))  # the point on the bound
        step[k] = _nd_mul(d[k], rh[k])                  # the reflected direction in x's variables
    var to_region = _to_region(ph, rh, n, w[DH_DELTA])
    var to_bound = _to_bound(t, step, lo, hi, n)
    var reach = opt_min(to_bound, to_region)
    var low = nint[W](0)
    var high = nint[W](-1)
    if reach > nint[W](0):
        low = _nd_div(_nd_mul(_nd_sub(nint[W](1), w[DH_THETA]), stride), reach)
        high = _nd_mul(w[DH_THETA], to_bound) if reach == to_bound else to_region
    for k in range(n):  # small-loop(over the unknowns): the scaled steepest descent step
        ah[k] = -gh[k]
    w[DH_LOW] = low
    w[DH_HIGH] = high


@always_inline
def select_b_cell[W: DType](w: NumWords[W], work: NumWords[W], n: Int, pairs_at: Int):
    """`select_step` behind its products (at `pairs_at`: 0 ph ph, 2 ah ah, 3 ph rh, 5 rh rh): DV_PH becomes the best of
    the step pulled back from the bound, its reflection and the steepest descent step, DV_STEP the same in x's
    variables, DH_PREDICTED the predicted reduction; then the trial point, strictly inside."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var x = _vec(w, n, DV_X)
    var xn = _vec(w, n, DV_XN)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var d = _vec(w, n, DV_D)
    var diag = _vec(w, n, DV_DIAG)
    var gh = _vec(w, n, DV_GH)
    var ph = _vec(w, n, DV_PH)
    var ah = _vec(w, n, DV_AH)
    var rh = _vec(w, n, DV_RH)
    var step = _vec(w, n, DV_STEP)
    var half = nfix[W, 0.5]()
    var predicted = nint[W](0)
    if w[DH_INSIDE] != nint[W](0):
        var bent = w[DH_BENT]
        if not (bent >= nint[W](0)):
            bent = work[pairs_at]
        var curve = _curve(bent, diag, True, ph, ph, n)
        predicted = -_nd_add(_nd_mul(half, curve), opt_dot(gh, ph, n))
    else:
        var theta = w[DH_THETA]
        var low = w[DH_LOW]
        var high = w[DH_HIGH]
        var r_value = _nd_inf[W]()
        # the pulled-back step's own curvature: theta^2 times that of the step it is pulled back from
        var p_whole = _curve(work[pairs_at], diag, True, ph, ph, n)
        var p_curve = _nd_mul(_nd_mul(theta, theta), p_whole)
        if low <= high:
            var qa = _nd_mul(half, _curve(work[pairs_at + 5], diag, True, rh, rh, n))
            var qb = _nd_add(opt_dot(gh, rh, n), _curve(work[pairs_at + 3], diag, True, ph, rh, n))
            var qc = _nd_add(_nd_mul(half, p_whole), opt_dot(gh, ph, n))
            var along = _least_on(qa, qb, low, high, qc, r_value)
            for k in range(n):  # small-loop(over the unknowns)
                rh[k] = _nd_add(_nd_mul(along, rh[k]), ph[k])
        for k in range(n):  # small-loop(over the unknowns): strictly inside
            ph[k] = _nd_mul(theta, ph[k])
        var p_value = _nd_add(_nd_mul(half, p_curve), opt_dot(gh, ph, n))
        # the scaled steepest descent step
        for k in range(n):  # small-loop(over the unknowns)
            step[k] = _nd_mul(d[k], ah[k])
        var a_region = _nd_div(w[DH_DELTA], region_norm(ah, n))
        var a_bound = _to_bound(x, step, lo, hi, n)
        var a_most = _nd_mul(theta, a_bound) if a_bound < a_region else a_region
        var a_value = nint[W](0)
        var s = _least_on(_nd_mul(half, _curve(work[pairs_at + 2], diag, True, ah, ah, n)),
                          opt_dot(gh, ah, n), nint[W](0), a_most, nint[W](0), a_value)
        var value = a_value
        if p_value < r_value and p_value < a_value:
            value = p_value
        elif r_value < p_value and r_value < a_value:
            value = r_value
            for k in range(n):  # small-loop(over the unknowns)
                ph[k] = rh[k]
        else:
            for k in range(n):  # small-loop(over the unknowns)
                ph[k] = _nd_mul(s, ah[k])
        for k in range(n):  # small-loop(over the unknowns)
            step[k] = _nd_mul(d[k], ph[k])
        predicted = -value
    w[DH_PREDICTED] = predicted
    for k in range(n):  # small-loop(over the unknowns)
        xn[k] = _nd_add(x[k], step[k])
    lsq_make_feasible(xn, lo, hi, n, True)


@always_inline
def step_done_cell[W: DType](w: NumWords[W], d: NumWords[W], n: Int):
    """Behind a step (DV_PH, with DH_BENT and DH_ALPHA): without bounds the point it leads to, x + D p; with bounds
    `select_step`'s first part, which makes the point after the products it asks for."""
    if w[DS_BOUNDED] != nint[W](0):
        select_a_cell(w, n)
        return
    var x = _vec(w, n, DV_X)
    var xn = _vec(w, n, DV_XN)
    var ph = _vec(w, n, DV_PH)
    var dd = _dd(w, d, n)
    for k in range(n):  # small-loop(over the unknowns)
        xn[k] = _nd_add(x[k], _nd_mul(dd[k], ph[k]))


@always_inline
def walk_start_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], n: Int, points: Int, opened: Bool):
    """`_Region.open` (`opened`: the Gauss-Newton solve is the model's latest: what it says is kept, and its step, which
    the damped solves write over) and `_Region.step` before its first trial, for the radius DH_DELTA from the damping
    DH_ALPHA: the Gauss-Newton step itself where it lies inside (DH_GO 0, and what follows a step), else the first
    damping to try (DH_GO 1, DH_ROOT)."""
    var newton = _vec(w, n, DV_NEWTON)
    var gh = _vec(w, n, DV_GH)
    var ph = _vec(w, n, DV_PH)
    if opened:
        var rows = points + n if w[DS_BOUNDED] != nint[W](0) else points
        var first = RegionStart[W](home, n, rows)
        w[DH_S_FULL] = nint[W](1) if first.full else nint[W](0)
        w[DH_S_SIZE] = first.size
        w[DH_S_TURNED] = first.turned
        w[DH_S_BENT] = first.bent
        for k in range(n):  # small-loop(over the unknowns)
            newton[k] = home[MH_STEP * n + k]
    var start = _start_of(w)
    var delta = w[DH_DELTA]
    if start.inside(delta):
        for k in range(n):  # small-loop(over the unknowns)
            ph[k] = -newton[k]
        w[DH_ALPHA] = nint[W](0)
        w[DH_BENT] = start.bent
        w[DH_GO] = nint[W](0)
        step_done_cell(w, d, n)
        return
    var gn = region_norm(gh, n)
    var walk = RegionWalk[W](start,gn, delta, w[DH_ALPHA])
    walk.aim()
    _walk_keep(w, walk)
    w[DH_GN] = gn
    w[DH_W_TRIALS] = nint[W](0)
    w[DH_GO] = nint[W](1)


@always_inline
def judge_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], n: Int):
    """One trial of More's walk, behind the damped solve of DH_ROOT (`home`): the walk's end (the step put on the border,
    DH_GO 0, and what follows a step) or the next damping to try. At most REGION_TRIALS trials."""
    if w[DH_GO] == nint[W](0):
        return
    var gh = _vec(w, n, DV_GH)
    var ph = _vec(w, n, DV_PH)
    var walk = _walk_of(w)
    var norm = nint[W](0)
    var slope = nint[W](0)
    var bent = nint[W](0)
    var solved = region_damped(home, n, ph, norm, slope, bent)
    var trials = _add_one(w, DH_W_TRIALS)
    if walk.judge(solved, norm, slope) or trials == nint[W](REGION_TRIALS):
        w[DH_ALPHA] = walk.alpha
        region_finish(solved, norm, w[DH_DELTA], w[DH_GN], gh, n, ph, bent)
        w[DH_BENT] = bent
        w[DH_GO] = nint[W](0)
        step_done_cell(w, d, n)
        return
    walk.aim()
    _walk_keep(w, walk)


@always_inline
def active_cell[W: DType](w: NumWords[W], n: Int):
    """scipy's `find_active_constraints` at the solution, as float32 codes in DV_HIT (the entry makes int32 of them)."""
    var x = _vec(w, n, DV_X)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var code = _vec(w, n, DV_HIT)
    for k in range(n):  # small-loop(over the unknowns)
        code[k] = nint[W](lsq_active_code(x[k], lo[k], hi[k], w[DS_XTOL]))


@always_inline
def rank_cell[W: DType](w: NumWords[W], t: NumWords[W], n: Int, points: Int):
    """Whether the last model's Jacobian has full rank (optimize/lsq_body.mojo L2), from its triangle's diagonal where it
    lies; a problem of fewer residuals than unknowns has not."""
    var full = points >= n and region_rank_of(t, n, n + 2, points)
    w[DH_RANK] = nint[W](1) if full else nint[W](0)


# ---------------------------------------------------------------- lm


@always_inline
def lm_model_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], n: Int, points: Int, opt: Int):
    """MINPACK's lmder between a new model and its first step: the largest cosine between the residuals and a column
    (its test is gtol's), the first radius from |x / d| (the scale the model made of its norms is d itself), D g; OPT_WALK:
    the walk's start."""
    if w[DH_STATUS] >= nint[W](0):
        return
    _ = _add_one(w, DH_NJEV)
    w[DH_FRESH] = nint[W](1)
    var x = _vec(w, n, DV_X)
    var gh = _vec(w, n, DV_GH)
    var ph = _vec(w, n, DV_PH)
    var fnorm = w[DH_FNORM]
    # the cosine of the angle between r and the columns
    var cosine = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        var c = home[MH_NORMS * n + k]
        if c > nint[W](0) and fnorm > nint[W](0):
            cosine = opt_max(cosine, opt_abs(_nd_div(_nd_div(home[MH_GRADIENT * n + k], fnorm), c)))
    if w[DH_FIRST] != nint[W](0):
        for k in range(n):  # small-loop(over the unknowns)
            ph[k] = _nd_div(x[k], d[k])
        var xnorm = region_norm(ph, n)
        var delta = _nd_mul(w[DS_FACTOR], xnorm)
        if not (delta > nint[W](0)):
            delta = w[DS_FACTOR]
        w[DH_XNORM] = xnorm
        w[DH_DELTA] = delta
    if cosine <= w[DS_GTOL]:
        w[DH_STATUS] = nint[W](1)
        w[DH_NEXT] = nint[W](DN_END)
        w[DH_GO] = nint[W](0)
        return
    for k in range(n):  # small-loop(over the unknowns)
        gh[k] = _nd_mul(d[k], home[MH_GRADIENT * n + k])
    if (opt & OPT_WALK) != 0:
        walk_start_cell(w, home, d, n, points, True)


@always_inline
def lm_decide_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], sums: NumWords[W], work: NumWords[W], n: Int, points: Int, left: Int, pairs_at: Int, opt: Int):
    """lmder behind a trial point's cost: the actual and the predicted reduction, the radius and the damping they give,
    the move where the ratio allows it, and the tests (scipy's status: 2 ftol, 3 xtol, 4 both, 0 max_nfev). A step whose
    solve did not say its image's square (DH_BENT below 0) is judged once that product lies at `pairs_at` (OPT_CURVED;
    without it DH_NEXT asks for it). OPT_WALK: where the trial is refused, the next walk's start."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var bent = w[DH_BENT]
    if not (bent >= nint[W](0)):
        if (opt & OPT_CURVED) == 0:
            w[DH_NEXT] = nint[W](DN_CURVE)
            return
        bent = work[pairs_at]
    trial_cell(w, sums, left)
    var x = _vec(w, n, DV_X)
    var xn = _vec(w, n, DV_XN)
    var ph = _vec(w, n, DV_PH)
    var pnorm = region_norm(ph, n)
    var delta = w[DH_DELTA]
    var par = w[DH_ALPHA]
    var fnorm = w[DH_FNORM]
    var xnorm = w[DH_XNORM]
    if w[DH_FIRST] != nint[W](0):
        delta = opt_min(delta, pnorm)
    var nfev = _add_one(w, DH_NFEV)
    var f1 = w[DH_NORM_TRY]  # a trial that is not finite has a norm that is not: it lowers nothing below
    var actual = nint[W](-1)
    if _nd_mul(nfix[W, 0.1](), f1) < fnorm:
        var q = _nd_div(f1, fnorm)
        actual = _nd_sub(nint[W](1), _nd_mul(q, q))
    var t1 = _nd_div(opt_sqrt(bent), fnorm)
    var t2 = _nd_div(_nd_mul(opt_sqrt(par), pnorm), fnorm)
    var s1 = _nd_mul(t1, t1)
    var s2 = _nd_mul(t2, t2)
    var predicted = _nd_add(s1, _nd_mul(nint[W](2), s2))
    var slope = -_nd_add(s1, s2)
    var ratio = nint[W](0)
    if predicted != nint[W](0):
        ratio = _nd_div(actual, predicted)
    if not (ratio > nfix[W, 0.25]()):
        var cut = nfix[W, 0.5]()
        if actual < nint[W](0):
            cut = _nd_div(_nd_mul(nfix[W, 0.5](), slope), _nd_add(slope, _nd_mul(nfix[W, 0.5](), actual)))
        if not (_nd_mul(nfix[W, 0.1](), f1) < fnorm) or not (cut >= nfix[W, 0.1]()):
            cut = nfix[W, 0.1]()
        delta = _nd_mul(cut, opt_min(delta, _nd_mul(nint[W](10), pnorm)))
        par = _nd_div(par, cut)
    elif par == nint[W](0) or ratio >= nfix[W, 0.75]():
        delta = _nd_mul(nint[W](2), pnorm)
        par = _nd_mul(nfix[W, 0.5](), par)
    var moved = ratio >= nfix[W, 1.0e-4]()
    if moved:
        for k in range(n):  # small-loop(over the unknowns)
            x[k] = xn[k]
            ph[k] = _nd_div(x[k], d[k])
        # this trial is the point; the model (J, r) is the old point's until the next one is made
        w[DH_COST] = w[DH_COST_TRY]
        w[DH_FRESH] = nint[W](0)
        w[DH_FIRST] = nint[W](0)
        xnorm = region_norm(ph, n)
        fnorm = f1
    var by_f = opt_abs(actual) <= w[DS_FTOL] and predicted <= w[DS_FTOL] and ratio <= nint[W](2)
    var by_x = delta <= _nd_mul(w[DS_XTOL], xnorm)
    var status = nint[W](-1)
    if by_f and by_x:
        status = nint[W](4)
    elif by_f:
        status = nint[W](2)
    elif by_x:
        status = nint[W](3)
    elif nfev >= w[DS_MAX_NFEV]:
        status = nint[W](0)
    elif not (delta > nint[W](0)):
        status = nint[W](3)  # the radius is gone: no step of the word is left
    w[DH_DELTA] = delta
    w[DH_ALPHA] = par
    w[DH_FNORM] = fnorm
    w[DH_XNORM] = xnorm
    w[DH_STATUS] = status
    if status >= nint[W](0):
        w[DH_NEXT] = nint[W](DN_END)
    elif moved:
        w[DH_NEXT] = nint[W](DN_MODEL)
    else:
        w[DH_NEXT] = nint[W](DN_RADIUS)
        if (opt & OPT_WALK) != 0:
            walk_start_cell(w, home, d, n, points, False)


@always_inline
def lm_end_cell[W: DType](w: NumWords[W], home: NumWords[W], n: Int, opt: Int):
    """The end of lm: the optimality is the gradient's largest entry (OPT_AGAIN: the model was made once more, at an x the
    last trial moved, so the gradient is x's)."""
    if (opt & OPT_AGAIN) != 0:
        _ = _add_one(w, DH_NJEV)
    w[DH_OPTIMALITY] = opt_norm_inf(home.words_from(MH_GRADIENT * n), n)


# ---------------------------------------------------------------- trf


@always_inline
def trf_top_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], n: Int, points: Int, opt: Int):
    """The top of trf's iteration: Coleman and Li's factors (the distance to the bound the gradient points at, else 1),
    the optimality and gtol's test, the end where a status is set or the evaluations are used up; else the scaled
    variables: D, the bounds' diagonal block, D g. OPT_WALK (without bounds: the Gauss-Newton solve came with the model):
    the walk's start."""
    var x = _vec(w, n, DV_X)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var scale = _vec(w, n, DV_SCALE)
    var v = _vec(w, n, DV_V)
    var dv = _vec(w, n, DV_DV)
    var dd = _vec(w, n, DV_D)
    var diag = _vec(w, n, DV_DIAG)
    var gh = _vec(w, n, DV_GH)
    var g = home.words_from(MH_GRADIENT * n)
    var bounded = w[DS_BOUNDED] != nint[W](0)
    var gn = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        v[k] = nint[W](1)
        dv[k] = nint[W](0)
        if bounded:
            if g[k] < nint[W](0) and hi[k] < _nd_inf[W]():
                v[k] = _nd_sub(hi[k], x[k])
                dv[k] = nint[W](-1)
            elif g[k] > nint[W](0) and lo[k] > -_nd_inf[W]():
                v[k] = _nd_sub(x[k], lo[k])
                dv[k] = nint[W](1)
        gn = opt_max(gn, opt_abs(_nd_mul(g[k], v[k])))
    w[DH_OPTIMALITY] = gn
    if gn < w[DS_GTOL]:
        w[DH_STATUS] = nint[W](1)
    w[DH_GO] = nint[W](0)
    if w[DH_STATUS] >= nint[W](0) or w[DH_NFEV] >= w[DS_MAX_NFEV]:
        w[DH_STATUS] = opt_max(w[DH_STATUS], nint[W](0))
        w[DH_NEXT] = nint[W](DN_END)
        return
    for k in range(n):  # small-loop(over the unknowns): the scaled variables
        if dv[k] != nint[W](0):
            v[k] = _nd_div(v[k], scale[k])
        dd[k] = _nd_mul(opt_sqrt(v[k]), scale[k])
        diag[k] = _nd_mul(_nd_mul(g[k], dv[k]), scale[k])
        gh[k] = _nd_mul(dd[k], g[k])
    w[DH_THETA] = opt_max(nfix[W, 0.995](), _nd_sub(nint[W](1), gn))
    w[DH_X_SIZE] = region_norm(x, n)
    w[DH_FALLEN] = nint[W](-1)
    w[DH_NEXT] = nint[W](DN_RADIUS)
    if (opt & OPT_WALK) != 0:
        walk_start_cell(w, home, d, n, points, True)


@always_inline
def trf_first_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], n: Int, points: Int, opt: Int):
    """trf behind its first model: the scale from the columns' norms (x_scale='jac'), the first radius |x0 / scale|, by
    the first Coleman-Li factors with bounds; then the iteration's top."""
    var x = _vec(w, n, DV_X)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var scale = _vec(w, n, DV_SCALE)
    var g = home.words_from(MH_GRADIENT * n)
    var bounded = w[DS_BOUNDED] != nint[W](0)
    w[DH_NJEV] = nint[W](1)
    if w[DS_JAC] != nint[W](0):
        _column_scales(home.words_from(MH_NORMS * n), n, False, scale)
    var delta = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        var u = _nd_div(x[k], scale[k])
        if bounded:
            var c = nint[W](1)
            if g[k] < nint[W](0) and hi[k] < _nd_inf[W]():
                c = _nd_div(_nd_sub(hi[k], x[k]), scale[k])
            elif g[k] > nint[W](0) and lo[k] > -_nd_inf[W]():
                c = _nd_div(_nd_sub(x[k], lo[k]), scale[k])
            u = _nd_div(u, opt_sqrt(c))
        delta = _nd_add(delta, _nd_mul(u, u))
    delta = opt_sqrt(delta)
    if not (delta > nint[W](0)) or not (delta < _nd_inf[W]()):
        delta = nint[W](1)
    w[DH_DELTA] = delta
    w[DH_ALPHA] = nint[W](0)
    trf_top_cell(w, home, d, n, points, opt)


@always_inline
def trf_model_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], n: Int, points: Int, opt: Int):
    """trf behind the model of a point it moved to: the scale never above its last value; then the iteration's top."""
    _ = _add_one(w, DH_NJEV)
    if w[DS_JAC] != nint[W](0):
        _column_scales(home.words_from(MH_NORMS * n), n, True, _vec(w, n, DV_SCALE))
    trf_top_cell(w, home, d, n, points, opt)


@always_inline
def trf_decide_cell[W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], sums: NumWords[W], work: NumWords[W], n: Int, points: Int, left: Int, pairs_at: Int, opt: Int):
    """trf behind a trial point's cost: the ratio of the actual to the predicted reduction, the radius it gives (and the
    damping carried to it), scipy's `check_termination`, and what follows: another radius (OPT_WALK: its walk's start;
    OPT_LSMR: the plane's step), the move to the trial point, or the end. Without bounds the predicted reduction is made
    here, from the step's image's square: DH_BENT, or the product at `pairs_at` (OPT_CURVED; without it DH_NEXT asks)."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var x = _vec(w, n, DV_X)
    var xn = _vec(w, n, DV_XN)
    var dd = _vec(w, n, DV_D)
    var gh = _vec(w, n, DV_GH)
    var ph = _vec(w, n, DV_PH)
    var step = _vec(w, n, DV_STEP)
    var predicted = w[DH_PREDICTED]
    if w[DS_BOUNDED] == nint[W](0):
        var bent = w[DH_BENT]
        if not (bent >= nint[W](0)):
            if (opt & OPT_CURVED) == 0:
                w[DH_NEXT] = nint[W](DN_CURVE)
                return
            bent = work[pairs_at]
        predicted = -_nd_add(_nd_mul(nfix[W, 0.5](), bent), opt_dot(gh, ph, n))
        for k in range(n):  # small-loop(over the unknowns)
            step[k] = _nd_mul(dd[k], ph[k])
    trial_cell(w, sums, left)
    var used_up = _add_one(w, DH_NFEV) >= w[DS_MAX_NFEV]
    var length = region_norm(ph, n)
    var delta = w[DH_DELTA]
    var alpha = w[DH_ALPHA]
    var fallen = w[DH_FALLEN]
    var status = nint[W](-1)
    var leave = False  # the radii of this iteration are done
    if w[DH_FINITE] == nint[W](0):
        delta = _nd_mul(nfix[W, 0.25](), length)
        leave = not (delta > nint[W](0)) or used_up
    else:
        var cost = w[DH_COST_TRY]
        fallen = _nd_sub(w[DH_COST], cost)
        var ratio = nint[W](0)
        if predicted > nint[W](0):
            ratio = _nd_div(fallen, predicted)
        elif predicted == nint[W](0) and fallen == nint[W](0):
            ratio = nint[W](1)
        var wider = delta
        if ratio < nfix[W, 0.25]():
            wider = _nd_mul(nfix[W, 0.25](), length)
        elif ratio > nfix[W, 0.75]() and length > _nd_mul(nfix[W, 0.95](), delta):
            wider = _nd_mul(nint[W](2), delta)
        var met = _status(fallen, w[DH_COST], region_norm(step, n), w[DH_X_SIZE], ratio, w[DS_FTOL], w[DS_XTOL])
        status = nint[W](met)
        if fallen > nint[W](0):
            w[DH_COST] = cost
        if met >= 0:
            leave = True
        elif not (wider > nint[W](0)):
            status = nint[W](3)  # the radius is gone: no step of the word is left
            leave = True
        else:
            alpha = _nd_mul(alpha, _nd_div(delta, wider))
            delta = wider
            leave = not (fallen <= nint[W](0)) or used_up  # (costs that overflow have no difference: no radius helps)
    w[DH_FALLEN] = fallen
    w[DH_DELTA] = delta
    w[DH_ALPHA] = alpha
    w[DH_STATUS] = status
    if not leave:
        w[DH_NEXT] = nint[W](DN_RADIUS)
        if (opt & OPT_LSMR) != 0:
            plane_step_cell(w, n)
            step_done_cell(w, d, n)
        elif (opt & OPT_WALK) != 0:
            walk_start_cell(w, home, d, n, points, False)
        return
    if fallen > nint[W](0):
        for k in range(n):  # small-loop(over the unknowns)
            x[k] = xn[k]
        w[DH_NEXT] = nint[W](DN_MODEL)  # (a status set here stands: the top that follows the new model ends the solve)
        return
    # no finite trial at any radius, or the evaluations are used up
    w[DH_STATUS] = opt_max(status, nint[W](0))
    w[DH_NEXT] = nint[W](DN_END)


# ---------------------------------------------------------------- dogbox


@always_inline
def dog_step_cell[W: DType](w: NumWords[W], n: Int):
    """dogbox.py's `dogleg_step` for the radius DH_DELTA, and the trial point it leads to: inside the bounds, on the bound
    that stopped it."""
    var x = _vec(w, n, DV_X)
    var xn = _vec(w, n, DV_XN)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var scale = _vec(w, n, DV_SCALE)
    var gf = _vec(w, n, DV_GH)
    var newton = _vec(w, n, DV_NEWTON)
    var step = _vec(w, n, DV_STEP)
    var held = _vec(w, n, DV_HELD)
    var hit = _vec(w, n, DV_HIT)
    var region = _dogleg_box(x, newton, gf, held, w[DH_QA], w[DH_QB], w[DH_DELTA], scale,
                             lo, hi, n, _vec(w, n, DV_LOW), _vec(w, n, DV_HIGH), step,
                             _vec(w, n, DV_DIFF), hit)
    var length = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        xn[k] = opt_min(opt_max(_nd_add(x[k], step[k]), lo[k]), hi[k])
        if held[k] == nint[W](0) and hit[k] != nint[W](0):
            xn[k] = lo[k] if hit[k] < nint[W](0) else hi[k]
        length = opt_max(length, opt_abs(_nd_div(step[k], scale[k])))
    w[DH_REGION] = nint[W](1) if region else nint[W](0)
    w[DH_LENGTH] = length


@always_inline
def dog_top_cell[W: DType](w: NumWords[W], home: NumWords[W], free: VI, n: Int, opt: Int):
    """The top of dogbox's iteration: a variable on a bound that the gradient pushes against is held; the optimality and
    gtol's test, the end where a status is set or the evaluations are used up; else the free columns for the Newton step
    (their numbers ascending in `free`, their count and widest norm in the head; OPT_LSMR: LSMR's own diagonal and
    damping in DV_DIAG and DV_C)."""
    var scale = _vec(w, n, DV_SCALE)
    var on = _vec(w, n, DV_ON)
    var held = _vec(w, n, DV_HELD)
    var gf = _vec(w, n, DV_GH)
    var newton = _vec(w, n, DV_NEWTON)
    var g = home.words_from(MH_GRADIENT * n)
    for k in range(n):  # small-loop(over the unknowns)
        held[k] = nint[W](1) if _nd_mul(on[k], g[k]) < nint[W](0) else nint[W](0)
        gf[k] = g[k] if held[k] == nint[W](0) else nint[W](0)
    var optimality = opt_norm_inf(gf, n)
    w[DH_OPTIMALITY] = optimality
    if optimality < w[DS_GTOL]:
        w[DH_STATUS] = nint[W](1)
    if w[DH_STATUS] >= nint[W](0) or w[DH_NFEV] >= w[DS_MAX_NFEV]:
        w[DH_STATUS] = opt_max(w[DH_STATUS], nint[W](0))
        w[DH_NEXT] = nint[W](DN_END)
        return
    w[DH_NEXT] = nint[W](DN_RADIUS)
    if (opt & OPT_LSMR) != 0:
        var own = _vec(w, n, DV_DIAG)
        var damp = _vec(w, n, DV_C)
        for k in range(n):  # small-loop(over the unknowns)
            own[k] = scale[k] if held[k] == nint[W](0) else nint[W](0)
            damp[k] = opt_abs(w[DS_DAMP])
        return
    var kept = 0
    var widest = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        newton[k] = nint[W](0)
        if held[k] == nint[W](0):
            free[kept] = Int32(k)
            kept += 1
            widest = opt_max(widest, home[MH_NORMS * n + k])
    w[DH_KEPT] = nint[W](kept)
    w[DH_WIDEST] = widest
    w[DH_RIDGE] = _nd_mul(lsq_root_eps[W](), widest)
    w[DH_NEED] = nint[W](0)


@always_inline
def dog_first_cell[W: DType](w: NumWords[W], home: NumWords[W], free: VI, n: Int, opt: Int):
    """dogbox behind its first model: the scale from the columns' norms (x_scale='jac'), the first radius, the largest
    |x0 / scale|, and which variables start on a bound; then the iteration's top."""
    var x = _vec(w, n, DV_X)
    var lo = _vec(w, n, DV_LO)
    var hi = _vec(w, n, DV_HI)
    var scale = _vec(w, n, DV_SCALE)
    var on = _vec(w, n, DV_ON)
    w[DH_NJEV] = nint[W](1)
    if w[DS_JAC] != nint[W](0):
        _column_scales(home.words_from(MH_NORMS * n), n, False, scale)
    var delta = nint[W](0)
    for k in range(n):  # small-loop(over the unknowns)
        delta = opt_max(delta, opt_abs(_nd_div(x[k], scale[k])))
        on[k] = nint[W](-1) if x[k] == lo[k] else (nint[W](1) if x[k] == hi[k] else nint[W](0))
    if not (delta > nint[W](0)) or not (delta < _nd_inf[W]()):
        delta = nint[W](1)
    w[DH_DELTA] = delta
    dog_top_cell(w, home, free, n, opt)


@always_inline
def dog_model_cell[W: DType](w: NumWords[W], home: NumWords[W], free: VI, n: Int, opt: Int):
    """dogbox behind the model of a point it moved to: the scale never above its last value; then the iteration's top."""
    _ = _add_one(w, DH_NJEV)
    if w[DS_JAC] != nint[W](0):
        _column_scales(home.words_from(MH_NORMS * n), n, True, _vec(w, n, DV_SCALE))
    dog_top_cell(w, home, free, n, opt)


@always_inline
def dog_rank_cell[W: DType](w: NumWords[W], home: NumWords[W], points: Int):
    """Behind the free columns' solve: whether they have less than full rank (L2: the triangle's diagonal is the solve's
    first words), so that the solve is made again with the ridge sqrt(eps) |J| (DH_NEED, DH_RIDGE)."""
    var kept = w[DH_KEPT].count()
    var again = not region_full_rank(home, kept, points) and w[DH_RIDGE] > nint[W](0)
    w[DH_NEED] = nint[W](1) if again else nint[W](0)


@always_inline
def dog_newton_cell[W: DType](w: NumWords[W], home: NumWords[W], work: NumWords[W], free: VI, n: Int, pairs_at: Int, opt: Int):
    """dogbox's Newton step into DV_NEWTON: the free columns' solve put in its places (free columns of zeros alone, or a
    system that overflows: no step), or (OPT_LSMR) LSMR's in the variables it scaled; the Cauchy step's quadratic from
    |J g|^2 at `pairs_at`; then the first dogleg."""
    var x = _vec(w, n, DV_X)
    var gf = _vec(w, n, DV_GH)
    var newton = _vec(w, n, DV_NEWTON)
    if (opt & OPT_LSMR) != 0:
        var own = _vec(w, n, DV_DIAG)
        for k in range(n):  # small-loop(over the unknowns)
            newton[k] = _nd_mul(own[k], newton[k])
    else:
        var kept = w[DH_KEPT].count()
        var widest = w[DH_WIDEST]
        for c in range(kept):  # small-loop(over the free unknowns)
            var p = home[kept + c]
            newton[Int(free[c])] = p if widest > nint[W](0) and opt_abs(p) < _nd_inf[W]() else nint[W](0)
    w[DH_QA] = _nd_mul(nfix[W, 0.5](), work[pairs_at])
    w[DH_QB] = -opt_dot(gf, gf, n)
    w[DH_X_SIZE] = region_norm(x, n)
    w[DH_FALLEN] = nint[W](-1)
    dog_step_cell(w, n)


@always_inline
def dog_decide_cell[W: DType](w: NumWords[W], sums: NumWords[W], work: NumWords[W], n: Int, left: Int, pairs_at: Int):
    """dogbox behind a trial point's cost and |J step|^2 (at `pairs_at`): the ratio, the radius it gives, scipy's
    `check_termination`, and what follows: another dogleg (made here), the move to the trial point (a free variable is on
    the bound that stopped it), or the end."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var x = _vec(w, n, DV_X)
    var xn = _vec(w, n, DV_XN)
    var gf = _vec(w, n, DV_GH)
    var step = _vec(w, n, DV_STEP)
    var on = _vec(w, n, DV_ON)
    var held = _vec(w, n, DV_HELD)
    var hit = _vec(w, n, DV_HIT)
    trial_cell(w, sums, left)
    var predicted = -_nd_add(_nd_mul(nfix[W, 0.5](), work[pairs_at]), opt_dot(gf, step, n))
    var used_up = _add_one(w, DH_NFEV) >= w[DS_MAX_NFEV]
    var length = w[DH_LENGTH]
    var delta = w[DH_DELTA]
    var fallen = w[DH_FALLEN]
    var status = nint[W](-1)
    var leave = False  # the radii of this iteration are done
    if w[DH_FINITE] == nint[W](0):
        delta = _nd_mul(nfix[W, 0.25](), length)
        leave = not (delta > nint[W](0)) or used_up
    else:
        var cost = w[DH_COST_TRY]
        fallen = _nd_sub(w[DH_COST], cost)
        var ratio = nint[W](0)
        if predicted > nint[W](0):
            ratio = _nd_div(fallen, predicted)
        elif predicted == nint[W](0) and fallen == nint[W](0):
            ratio = nint[W](1)
        if ratio < nfix[W, 0.25]():
            delta = _nd_mul(nfix[W, 0.25](), length)
        elif ratio > nfix[W, 0.75]() and w[DH_REGION] != nint[W](0):
            delta = _nd_mul(nint[W](2), delta)
        var met = _status(fallen, w[DH_COST], region_norm(step, n), w[DH_X_SIZE], ratio, w[DS_FTOL], w[DS_XTOL])
        status = nint[W](met)
        if fallen > nint[W](0):
            w[DH_COST] = cost
        if met >= 0:
            leave = True
        elif not (delta > nint[W](0)):
            status = nint[W](3)  # the radius is gone: no step of the word is left
            leave = True
        else:
            leave = not (fallen <= nint[W](0)) or used_up  # (as trf's)
    w[DH_FALLEN] = fallen
    w[DH_DELTA] = delta
    w[DH_STATUS] = status
    if not leave:
        w[DH_NEXT] = nint[W](DN_RADIUS)
        dog_step_cell(w, n)
        return
    if fallen > nint[W](0):
        for k in range(n):  # small-loop(over the unknowns)
            if held[k] == nint[W](0):
                on[k] = hit[k]
            x[k] = xn[k]
        w[DH_NEXT] = nint[W](DN_MODEL)  # (a status set here stands: the top that follows the new model ends the solve)
        return
    # no finite trial at any radius, or the evaluations are used up
    w[DH_STATUS] = opt_max(status, nint[W](0))
    w[DH_NEXT] = nint[W](DN_END)


# ---------------------------------------------------------------- one stage


@always_inline
def drive_cell[S: Int, W: DType](w: NumWords[W], home: NumWords[W], d: NumWords[W], sums: NumWords[W], work: NumWords[W], t: NumWords[W],
                                 free: VI, n: Int, points: Int, left: Int, pairs_at: Int, opt: Int):
    """Stage S (optimize/lsq_drive_words.mojo ST_*) of the solve whose strip is w. `home`, `d`, `work`, `t`: the model's
    vectors of its last operation, its diagonal, its words of `curves` and its triangle (optimize/lsq_model.mojo); `sums`
    and `left`: where the last trial's sum lies; `free`: dogbox's free columns; `points`: the residuals' count;
    `pairs_at`: where the products lie in `work`; `opt`: OPT_*."""
    comptime if S == ST_START:
        start_cell(w, n, opt)
    elif S == ST_BEGIN:
        begin_cell(w, sums, left)
    elif S == ST_JUDGE:
        judge_cell(w, home, d, n)
    elif S == ST_LM_MODEL:
        lm_model_cell(w, home, d, n, points, opt)
    elif S == ST_LM_DECIDE:
        lm_decide_cell(w, home, d, sums, work, n, points, left, pairs_at, opt)
    elif S == ST_LM_END:
        lm_end_cell(w, home, n, opt)
    elif S == ST_TRF_FIRST:
        trf_first_cell(w, home, d, n, points, opt)
    elif S == ST_TRF_MODEL:
        trf_model_cell(w, home, d, n, points, opt)
    elif S == ST_REGION:
        if w[DH_STATUS] < nint[W](0):
            walk_start_cell(w, home, d, n, points, True)
    elif S == ST_SELECT_A:
        if w[DH_STATUS] < nint[W](0):
            select_a_cell(w, n)
    elif S == ST_SELECT_B:
        select_b_cell(w, work, n, pairs_at)
    elif S == ST_TRF_DECIDE:
        trf_decide_cell(w, home, d, sums, work, n, points, left, pairs_at, opt)
    elif S == ST_DOG_FIRST:
        dog_first_cell(w, home, free, n, opt)
    elif S == ST_DOG_MODEL:
        dog_model_cell(w, home, free, n, opt)
    elif S == ST_DOG_RANK:
        dog_rank_cell(w, home, points)
    elif S == ST_DOG_NEWTON:
        dog_newton_cell(w, home, work, free, n, pairs_at, opt)
    elif S == ST_DOG_DECIDE:
        dog_decide_cell(w, sums, work, n, left, pairs_at)
    elif S == ST_PLANE_A:
        plane_a_cell(w, n)
    elif S == ST_PLANE_B:
        plane_b_cell(w, work, n, pairs_at)
    elif S == ST_PLANE_C:
        plane_c_cell(w, n)
    elif S == ST_PLANE_D:
        plane_d_cell(w, work, n, pairs_at)
        plane_step_cell(w, n)
        if w[DH_STATUS] < nint[W](0):
            step_done_cell(w, d, n)
    elif S == ST_PLANE_STEP:
        plane_step_cell(w, n)
        if w[DH_STATUS] < nint[W](0):
            step_done_cell(w, d, n)
    elif S == ST_ACTIVE:
        active_cell(w, n)
    else:
        rank_cell(w, t, n, points)
