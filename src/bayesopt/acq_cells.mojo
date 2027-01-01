# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARITHMETIC OF A POSTERIOR AND OF THE ACQUISITION FUNCTIONS, one function a launch; a host task's turn and a device thread run the same
ones (bayesopt/cells.mojo). The driver: bayesopt/acquire.mojo; the words: bayesopt/words.mojo; the mathematics: docs/families/bayesopt.md.

POINTS. B batches of q points in d variables, for m outputs; "place t" of an output o is t = b q + i. With k the covariances of a point with the
training points and v = L^-1 k,
    mean = ymean + sd (mu + k' alpha),        C_ij = sd^2 (k(x_i, x_j) - v_i' v_j).
THE FRONT is F points that stand for every batch: the columns of C are the front's, then the batch's own. Its mean, v, factor and samples were
made once (bayesopt/words.mojo `front_places`), so a batch costs q F, not (q + F)^3.

THE PULL. An acquisition function leaves its derivatives g in the means and G in C (as numbers of their own, C_ij and C_ji apart); then
    in v_i     vb_i = -sd^2 [sum_j (G_ij + G_ji) v_j + sum_f G_if v_f],
    in k_i     kb_i = sd g_i alpha + L^-T vb_i,
    in x_i     sum_t kb_it d k(x_i, x_t) + sum_j (G_ij + G_ji) sd^2 d k(x_i, x_j) + sum_f G_if sd^2 d k(x_i, x_f).
The gradients in the model's own numbers are read off the same vb and kb (bayesopt/model_pull_cells.mojo).

THE SAMPLES of a q-batch function are f = mean + L z, z the normal quantiles of a scrambled Sobol sequence that stays the same, so the value is a
smooth function of the points (J. Wilson, F. Hutter and M. Deisenroth, 2018). C = L L' is taken back by S = L^-T Phi(L' Lbar) L^-1, Phi the lower
triangle with half the diagonal.
No allocation, no state. `scr`: the unit's own words."""
from checks.numerics import _nd_inf
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfma, dfrom_f32, dfrom_int, dgt,
    disnan, dlog, dlt, dmax, dmul, dneg, dsqrt, dsub, dto_f32, dto_int,
)
from core.special_d64 import sd_log1p, sd_ndtr, sd_ndtri
from core.tails_d64 import d_log_ndtr, d_mills, d_norm_logpdf
from optimize.linalg_body import PF
from optimize.quad_words import QuadArgs
from randstreams.qmc import QmcWP, sobol_word_at
from usermodel.asked import ASK_PENDING, ask_pending, ask_pending_row, ask_row_at
from bayesopt.fit_cells import bo_on, bw
from bayesopt.kernel import BW, bo_distance2, bo_kernel, bo_log_h
from bayesopt.volume_cells import bo_scalar, bo_scalar_pull, bo_volume, bo_volume_expected, bo_waiting_drawn
from bayesopt.words import (
    AH_BEST, AH_BETA, AH_ETA, AH_FAT, AH_FB, AH_LIMITED, AH_OBJECTIVE, AH_SIGN, AH_TAU_MAX, AH_TAU_RELU, AH_TOP, AK_CEI, AK_EHVI, AK_EI, AK_KG,
    AK_LOG_CEI, AK_LOG_EI, AK_MEAN, AK_PI, AK_Q_EHVI, AK_Q_EI, AK_Q_LOG_EI, AK_Q_NEHVI, AK_Q_NEI, AK_Q_NPAREGO, AK_Q_UCB, AK_UCB, MODEL_MAGIC, MR_KERNEL, MR_MAGIC, MR_MEAN,
    MR_NOISE, MR_SCALE, MR_YMEAN, MR_YSD, PK_ON_MEAN, PK_ON_REF, PK_REF, PK_SLOPES, PK_TOP, W_ACT, W_B, W_BOXES, W_COV, W_D, W_F, W_GB, W_GC, W_GM, W_GOALS,
    W_GMF, W_GN, W_GR, W_GT, W_GX, W_HEAD, W_KB, W_KS, W_LF, W_LIMITS, W_M, W_MEAN, W_MF, W_MODEL, W_N, W_PICK, W_Q, W_REF, W_S, W_TOP, W_V,
    W_VAL, W_VB, W_VF, W_X, W_XF, W_XU, W_ZF, W_ZQ, model_cols, model_rows,
)

comptime _VARIANCE_LEAST = UInt64(0x3D719799812DEA11)  # 1e-12
comptime BO_JITTER = UInt64(0x3E112E0BE826D695)        # 1e-9 of the prior's variance, on the diagonal of a covariance that is factored
comptime _PI_HALF = UInt64(0x3FF921FB54442D18)
comptime _TENTH = UInt64(0x3FB999999999999A)
comptime _ROOT_THIRD = UInt64(0x3FE279A74590331C)      # 1 / sqrt 3
comptime _TWO_THIRDS = UInt64(0x3FE5555555555555)
comptime _TWO_POW_M32 = UInt64(0x3DF0000000000000)


# ---------------------------------------------------------------- the model's parts


@always_inline
def _model(w: BW, o: Int, row: Int) -> BW:
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    return w.unsafe_offset(bw(w, W_MODEL) + (o * model_rows(n) + row) * model_cols(n, d))


@always_inline
def _number(w: BW, o: Int, row: Int, place: Int) -> D64:
    """Number `place` of the model's row n + row."""
    return _model(w, o, bw(w, W_N) + row)[unsafe_offset=bw(w, W_D) + place]


@always_inline
def _kind(w: BW, o: Int) -> Int:
    return dto_int(_number(w, o, 2, MR_KERNEL))


@always_inline
def _lengths(w: BW, o: Int) -> BW:
    return _model(w, o, bw(w, W_N) + 2)


@always_inline
def bo_cross(u: Int, w: BW):
    """BC_CROSS. k(x, X_j): unit (place of a point, j), the places of every output behind one another."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var points = bw(w, W_B) * bw(w, W_Q)
    var t = u // n
    var o = t // points
    var point = t - o * points
    if not bo_on(w, point // bw(w, W_Q)):
        return
    var slope = D64_ZERO
    var r2 = bo_distance2(w.unsafe_offset(bw(w, W_XU) + point * d), _model(w, o, u - t * n), _lengths(w, o), d)
    w[unsafe_offset=bw(w, W_KS) + u] = bo_kernel(_kind(w, o), r2, _number(w, o, 0, MR_SCALE), slope)


@always_inline
def bo_solve(u: Int, w: BW):
    """BC_SOLVE. Number u % n of L^-1 k."""
    var n = bw(w, W_N)
    var points = bw(w, W_B) * bw(w, W_Q)
    var t = u // n
    var o = t // points
    if not bo_on(w, (t - o * points) // bw(w, W_Q)):
        return
    var i = u - t * n
    var row = _model(w, o, i).unsafe_offset(bw(w, W_D))
    var k = w.unsafe_offset(bw(w, W_KS) + t * n)
    var total = D64_ZERO
    for j in range(i + 1):  # the row
        total = dfma(row[unsafe_offset=j], k[unsafe_offset=j], total)
    w[unsafe_offset=bw(w, W_V) + u] = total


@always_inline
def bo_vbar(u: Int, a: QuadArgs, w: BW):
    """BC_VBAR. The gradient in number u % n of a point's v (module note THE PULL); i0: where one that is given already stands, laid out the same
    way (0: none)."""
    var n = bw(w, W_N)
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var points = bw(w, W_B) * q
    var t = u // n
    var o = t // points
    var point = t - o * points
    var b = point // q
    if not bo_on(w, b):
        return
    var i = point - b * q
    var e = u - t * n
    var gc = w.unsafe_offset(bw(w, W_GC) + (o * points + b * q) * (f + q))
    var front = w.unsafe_offset(bw(w, W_VF) + o * f * n + e)
    var own = w.unsafe_offset(bw(w, W_V) + (o * points + b * q) * n + e)
    var total = D64_ZERO
    for c in range(f):  # the front
        total = dfma(gc[unsafe_offset=i * (f + q) + c], front[unsafe_offset=c * n], total)
    for j in range(q):  # the batch's points
        total = dfma(dadd(gc[unsafe_offset=i * (f + q) + f + j], gc[unsafe_offset=j * (f + q) + f + i]), own[unsafe_offset=j * n], total)
    var sd = _number(w, o, 1, MR_YSD)
    total = dneg(dmul(dmul(sd, sd), total))
    if a.i0 != 0:
        total = dadd(total, w[unsafe_offset=a.i0 + u])
    w[unsafe_offset=bw(w, W_VB) + u] = total


@always_inline
def bo_kbar(u: Int, w: BW):
    """BC_KBAR. The gradient in a point's covariance with training point u % n: sd g alpha + L^-T of the one in v."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var points = bw(w, W_B) * bw(w, W_Q)
    var t = u // n
    var o = t // points
    if not bo_on(w, (t - o * points) // bw(w, W_Q)):
        return
    var j = u - t * n
    var inverse = _model(w, o, 0).unsafe_offset(d + j)
    var cols = model_cols(n, d)
    var v = w.unsafe_offset(bw(w, W_VB) + t * n)
    var total = dmul(dmul(_number(w, o, 1, MR_YSD), w[unsafe_offset=bw(w, W_GM) + t]), _model(w, o, j)[unsafe_offset=d + n])
    for i in range(j, n):  # column j of L^-1
        total = dfma(inverse[unsafe_offset=i * cols], v[unsafe_offset=i], total)
    w[unsafe_offset=bw(w, W_KB) + u] = total


@always_inline
def _dot(a: BW, b: BW, n: Int) -> D64:
    var total = D64_ZERO
    for e in range(n):  # the numbers
        total = dfma(a[unsafe_offset=e], b[unsafe_offset=e], total)
    return total


@always_inline
def bo_moments(u: Int, w: BW):
    """BC_MOMENTS. The mean of one point of one output, and its covariances with the front and with its batch's points. NaN of an array that is no
    model."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var points = bw(w, W_B) * q
    var o = u // points
    var t = u - o * points
    var b = t // q
    if not bo_on(w, b):
        return
    var sd = _number(w, o, 1, MR_YSD)
    var squared = dmul(sd, sd)
    var scale = _number(w, o, 0, MR_SCALE)
    var k = w.unsafe_offset(bw(w, W_KS) + u * n)
    var v = w.unsafe_offset(bw(w, W_V) + u * n)
    var at = w.unsafe_offset(bw(w, W_XU) + t * d)
    var mean = _number(w, o, 0, MR_MEAN)
    var alpha = _model(w, o, 0).unsafe_offset(d + n)
    var cols = model_cols(n, d)
    for i in range(n):  # the training points
        mean = dfma(k[unsafe_offset=i], alpha[unsafe_offset=i * cols], mean)
    var fine = deq(_number(w, o, 0, MR_MAGIC), dfrom_int(MODEL_MAGIC))
    w[unsafe_offset=bw(w, W_MEAN) + u] = dfma(sd, mean, _number(w, o, 1, MR_YMEAN)) if fine else D64_NAN
    var row = w.unsafe_offset(bw(w, W_COV) + u * (f + q))
    var slope = D64_ZERO
    # (places and the kernel's numbers read once a point, not once a covariance: the row's stores are words of the same run)
    var kind = _kind(w, o)
    var lengths = _lengths(w, o)
    var front = w.unsafe_offset(bw(w, W_XF))
    var own = w.unsafe_offset(bw(w, W_XU) + b * q * d)
    var front_v = w.unsafe_offset(bw(w, W_VF) + o * f * n)
    var own_v = w.unsafe_offset(bw(w, W_V) + (o * points + b * q) * n)
    for c in range(f + q):  # the front, then the batch's points
        var other = front.unsafe_offset(c * d) if c < f else own.unsafe_offset((c - f) * d)
        var theirs = front_v.unsafe_offset(c * n) if c < f else own_v.unsafe_offset((c - f) * n)
        var prior = bo_kernel(kind, bo_distance2(at, other, lengths, d), scale, slope)
        row[unsafe_offset=c] = dmul(squared, dsub(prior, _dot(v, theirs, n)))


@always_inline
def _toward(kind: Int, lengths: BW, scale: D64, d: Int, at: BW, other: BW, weight: D64, to: BW):
    """weight times the derivative of k(at, other) in `at`, added to the d numbers at `to`; in the unit box' variables. The output's kernel, its
    lengthscales and its scale are the caller's, read once."""
    var slope = D64_ZERO
    _ = bo_kernel(kind, bo_distance2(at, other, lengths, d), scale, slope)
    var part = dneg(dmul(weight, slope))
    for j in range(d):  # the variables
        var l = lengths[unsafe_offset=j]
        to[unsafe_offset=j] = dfma(part, ddiv(dsub(at[unsafe_offset=j], other[unsafe_offset=j]), dmul(l, l)), to[unsafe_offset=j])


@always_inline
def bo_pull(t: Int, a: QuadArgs, w: BW):
    """BC_PULL. The gradient in point t's d variables (module note THE PULL); i0: where a gradient in the points of the unit box that is given
    already stands (0: none)."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var points = bw(w, W_B) * q
    var b = t // q
    if not bo_on(w, b):
        return
    var i = t - b * q
    var to = w.unsafe_offset(bw(w, W_GX) + t * d)
    for j in range(d):  # the variables
        to[unsafe_offset=j] = w[unsafe_offset=a.i0 + t * d + j] if a.i0 != 0 else D64_ZERO
    var at = w.unsafe_offset(bw(w, W_XU) + t * d)
    var front = w.unsafe_offset(bw(w, W_XF))
    var own = w.unsafe_offset(bw(w, W_XU) + b * q * d)
    var cols = model_cols(n, d)
    for o in range(bw(w, W_M)):  # the outputs
        var sd = _number(w, o, 1, MR_YSD)
        var squared = dmul(sd, sd)
        var kind = _kind(w, o)
        var lengths = _lengths(w, o)
        var scale = _number(w, o, 0, MR_SCALE)
        var trained = _model(w, o, 0)
        var gc = w.unsafe_offset(bw(w, W_GC) + (o * points + b * q) * (f + q))
        var gk = w.unsafe_offset(bw(w, W_KB) + (o * points + t) * n)
        for e in range(n):  # the training points
            _toward(kind, lengths, scale, d, at, trained.unsafe_offset(e * cols), gk[unsafe_offset=e], to)
        for j in range(f + q):  # the covariances' own prior (a point with itself: its distance is 0, and so is the slope)
            var weight = gc[unsafe_offset=i * (f + q) + j]
            if j >= f:
                weight = dadd(weight, gc[unsafe_offset=(j - f) * (f + q) + f + i])
            var other = front.unsafe_offset(j * d) if j < f else own.unsafe_offset((j - f) * d)
            _toward(kind, lengths, scale, d, at, other, dmul(squared, weight), to)
    var widths = _model(w, 0, n + 1)
    for j in range(d):  # the variables, in the caller's units
        to[unsafe_offset=j] = ddiv(to[unsafe_offset=j], widths[unsafe_offset=j])


@always_inline
def bo_spread(u: Int, a: QuadArgs, w: BW):
    """BC_SPREAD. The variance of point u of the outputs' points, out of its covariances, to i0 + u; i2: 1 with the noise of an observation."""
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var points = bw(w, W_B) * q
    var o = u // points
    var v = dmax(w[unsafe_offset=bw(w, W_COV) + u * (f + q) + f + (u - o * points) % q], D64_ZERO)
    if a.i2 != 0:
        var sd = _number(w, o, 1, MR_YSD)
        v = dfma(dmul(sd, sd), _number(w, o, 0, MR_NOISE), v)
    w[unsafe_offset=a.i0 + u] = v


@always_inline
def bo_turn(u: Int, a: QuadArgs, w: BW):
    """BC_TURN. i2 the points, i3 the outputs."""
    var o = u // a.i2
    w[unsafe_offset=a.i1 + (u - o * a.i2) * a.i3 + o] = w[unsafe_offset=a.i0 + u]


@always_inline
def bo_blocks(u: Int, a: QuadArgs, w: BW):
    """BC_BLOCKS. Number u of (batch, output, q, q) at i0, out of the covariances; the diagonals are the variances at i1."""
    var q = bw(w, W_Q)
    var m = bw(w, W_M)
    var j = u % q
    var i = (u // q) % q
    var o = (u // (q * q)) % m
    var b = u // (q * q * m)
    var row = (o * bw(w, W_B) + b) * q + i
    w[unsafe_offset=a.i0 + u] = w[unsafe_offset=a.i1 + row] if i == j else w[unsafe_offset=bw(w, W_COV) + row * q + j]


@always_inline
def bo_seeded(u: Int, a: QuadArgs, w: BW):
    """BC_SEEDED. Of point u of the outputs' points, the given gradients in the mean (i0), the variance (i1) and the covariances (i2: a batch, an
    output, q x q), 0 where none is given, where the pull reads them. The given ones: a batch, a point, an output."""
    var m = bw(w, W_M)
    var q = bw(w, W_Q)
    var points = bw(w, W_B) * q
    var o = u // points
    var t = u - o * points
    var b = t // q
    var i = t - b * q
    w[unsafe_offset=bw(w, W_GM) + u] = w[unsafe_offset=a.i0 + t * m + o] if a.i0 != 0 else D64_ZERO
    var row = w.unsafe_offset(bw(w, W_GC) + u * q)
    for j in range(q):  # the batch's points
        var g = w[unsafe_offset=a.i2 + ((b * m + o) * q + i) * q + j] if a.i2 != 0 else D64_ZERO
        if j == i and a.i1 != 0:
            g = dadd(g, w[unsafe_offset=a.i1 + t * m + o])
        row[unsafe_offset=j] = g


# ---------------------------------------------------------------- the normal numbers and the front


@always_inline
def bo_normal(u: Int, a: QuadArgs, w: BW, table: QmcWP):
    """BC_NORMAL. Normal number u = (sample, column) of the i1 columns from i2 on, to i0 + u: the quantile of the middle of the Sobol word's cell, so
    never infinite. i3: the table's dimensions."""
    var s = u // a.i1
    var word = sobol_word_at(table, a.i3, a.i2 + u - s * a.i1, UInt64(s))
    w[unsafe_offset=a.i0 + u] = sd_ndtri(dmul(dadd(dfrom_int(Int(word)), D64_HALF), _TWO_POW_M32))


struct _Counted(ImplicitlyCopyable, Movable):
    """What the items of a unit's samples read of the function's head, read once a unit: an item is taken a sample a point, and its stores are
    words of the same run."""
    var m: Int
    var objective: Int
    var limited: Bool
    var fat: Bool
    var limits: Int   # the place of the bounds, two an output
    var eta: D64
    var relu: D64     # the improvement's softplus' width
    var root: D64     # sqrt(beta pi / 2), of the upper confidence bound alone
    var goals: Int    # of a random scalarization: the objectives, and where its numbers stand
    var scaled: Int

    @always_inline
    def __init__(out self, w: BW, rooted: Bool):
        var head = w.unsafe_offset(bw(w, W_HEAD))
        self.m = bw(w, W_M)
        self.objective = dto_int(head[unsafe_offset=AH_OBJECTIVE])
        self.limited = head[unsafe_offset=AH_LIMITED] != D64_ZERO
        self.fat = head[unsafe_offset=AH_FAT] != D64_ZERO
        self.limits = bw(w, W_LIMITS)
        self.eta = head[unsafe_offset=AH_ETA]
        self.relu = head[unsafe_offset=AH_TAU_RELU]
        self.root = dsqrt(dmul(head[unsafe_offset=AH_BETA], _PI_HALF)) if rooted else D64_ZERO
        self.goals = bw(w, W_GOALS)
        self.scaled = bw(w, W_BOXES)


@always_inline
def _aim[KIND: Int](w: BW, h: _Counted, f: BW, step: Int) -> D64:
    """The number of one sample of one point that is to be large: the objective's, or of AK_Q_NPAREGO the scalarization of the objectives."""
    comptime if KIND == AK_Q_NPAREGO:
        return bo_scalar(w, h.scaled, h.goals, f, step)
    else:
        return f[unsafe_offset=h.objective * step]


@always_inline
def _aimed[KIND: Int](w: BW, h: _Counted, f: BW, step: Int, slope: D64, slopes: BW):
    """`slope`, the derivative in that number, added to the ones in the outputs' samples."""
    comptime if KIND == AK_Q_NPAREGO:
        bo_scalar_pull(w, h.scaled, h.goals, f, step, slope, slopes)
    else:
        slopes[unsafe_offset=h.objective] = dadd(slopes[unsafe_offset=h.objective], slope)


@always_inline
def _within(limits: BW, o: Int, v: D64) -> Bool:
    return not dlt(v, limits[unsafe_offset=2 * o]) and not dgt(v, limits[unsafe_offset=2 * o + 1])


@always_inline
def _soft(x: D64, tau: D64, fat: Bool, mut slope: D64) -> D64:
    """tau softplus(x / tau), and where `fat` tau / 10 over 1 + (x / tau)^2 more, whose tail keeps a gradient; its derivative."""
    var t = ddiv(x, tau)
    var e = dexp(dneg(dabs(t)))
    var value = dadd(dmax(t, D64_ZERO), sd_log1p(e))
    slope = ddiv(D64_ONE if dgt(t, D64_ZERO) else e, dadd(D64_ONE, e))
    if fat:
        var c = ddiv(D64_ONE, dfma(t, t, D64_ONE))
        value = dfma(_TENTH, c, value)
        slope = dsub(slope, dmul(dmul(_TENTH, D64_TWO), dmul(t, dmul(c, c))))
    return dmul(tau, value)


@always_inline
def _log_allowed(x: D64, eta: D64, fat: Bool, mut slope: D64) -> D64:
    """log of the logistic function of t = x / eta, or where `fat` of the step s whose tails fall as 1 / t^2, and its derivative. s(t) = c(-t) below
    0 and 1 - c(t) above, c(a) = (2/3) / (1 + u^2) with u = a + 1 / sqrt 3: the one place and height at which a tail of that shape meets the other
    at 1/2 with its slope and its second derivative, which is 0 there."""
    var t = ddiv(x, eta)
    if fat:
        var u = dadd(dabs(t), _ROOT_THIRD)
        var over_u = ddiv(D64_ONE, dfma(u, u, D64_ONE))
        var tail = dmul(_TWO_THIRDS, over_u)
        slope = ddiv(dmul(D64_TWO, dmul(u, over_u)), eta)  # (of -log c in a)
        if not dgt(t, D64_ZERO):
            return dlog(tail)
        slope = dmul(slope, ddiv(tail, dsub(D64_ONE, tail)))
        return sd_log1p(dneg(tail))
    var e = dexp(dneg(dabs(t)))
    var over = dadd(D64_ONE, e)
    slope = ddiv(ddiv(e if dgt(t, D64_ZERO) else D64_ONE, over), eta)
    return dsub(dneg(sd_log1p(e)), D64_ZERO if dgt(t, D64_ZERO) else dabs(t))


@always_inline
def _allowed(w: BW, h: _Counted, f: BW, step: Int, slopes: BW) -> D64:
    """The logarithm of how far one sample of one point is within the outputs' bounds (f its outputs, `step` apart), its derivatives in them."""
    var total = D64_ZERO
    for o in range(h.m):  # the outputs
        slopes[unsafe_offset=o] = D64_ZERO
        for side in range(2):  # the lower bound, the upper one
            var bound = w[unsafe_offset=h.limits + 2 * o + side]
            if disnan(bound):
                continue
            var room = dsub(f[unsafe_offset=o * step], bound)
            if side == 1:
                room = dneg(room)
            var slope = D64_ZERO
            total = dadd(total, _log_allowed(room, h.eta, h.fat, slope))
            slopes[unsafe_offset=o] = dadd(slopes[unsafe_offset=o], slope if side == 0 else dneg(slope))
    return total


@always_inline
def _item[KIND: Int](w: BW, h: _Counted, f: BW, step: Int, mean: D64, ref_: D64, slopes: BW, mut on_mean: D64, mut on_ref: D64) -> D64:
    """What one point's sample adds to a q-batch function before the largest is taken, with its derivatives in the outputs' samples (`slopes`, m), in
    the mean and in the number an improvement is counted from."""
    var objective = h.objective
    var limited = h.limited
    var y = _aim[KIND](w, h, f, step)
    on_mean = D64_ZERO
    on_ref = D64_ZERO
    comptime if KIND == AK_Q_UCB:
        for o in range(h.m):  # the outputs
            slopes[unsafe_offset=o] = D64_ZERO
        var c = h.root
        var e = dsub(y, mean)
        var signed = c if dgt(e, D64_ZERO) else dneg(c)
        slopes[unsafe_offset=objective] = signed
        on_mean = dsub(D64_ONE, signed)
        return dfma(c, dabs(e), mean)
    var allowed = D64_ZERO
    if limited:
        allowed = _allowed(w, h, f, step, slopes)
    else:
        for o in range(h.m):  # the outputs
            slopes[unsafe_offset=o] = D64_ZERO
    var x = dsub(y, ref_)
    comptime if KIND == AK_Q_LOG_EI:
        var slope = D64_ZERO
        var gain = _soft(x, h.relu, h.fat, slope)
        var over = ddiv(slope, gain)
        slopes[unsafe_offset=objective] = dadd(slopes[unsafe_offset=objective], over)
        on_ref = dneg(over)
        return dadd(dlog(gain), allowed)
    else:
        if not dgt(x, D64_ZERO):
            for o in range(h.m):  # the outputs
                slopes[unsafe_offset=o] = D64_ZERO
            return x if disnan(x) else D64_ZERO
        var share = dexp(allowed) if limited else D64_ONE
        var value = dmul(x, share)
        for o in range(h.m):  # the outputs
            slopes[unsafe_offset=o] = dmul(value, slopes[unsafe_offset=o])
        _aimed[KIND](w, h, f, step, share, slopes)
        on_ref = dneg(share)
        return value


@always_inline
def bo_front_drawn(s: Int, w: BW, m: Int, outputs: Int, f: Int, to: BW):
    """Sample s of the outcomes of the front's points, F numbers for each of the first `outputs` of the m outputs."""
    var means = w.unsafe_offset(bw(w, W_MF))
    for o in range(outputs):  # the outputs
        var l = w.unsafe_offset(bw(w, W_LF) + o * f * f)
        var z = w.unsafe_offset(bw(w, W_ZF) + (s * m + o) * f)
        for i in range(f):  # the front's points
            to[unsafe_offset=o * f + i] = dadd(means[unsafe_offset=o * f + i], _dot(l.unsafe_offset(i * f), z, i + 1))


@always_inline
def _referred[KIND: Int](s: Int, w: BW, h: _Counted, scr: BW, mut from_: Int, mut top: D64, mut where_top: Int) -> D64:
    """Sample s of the front: what an improvement is counted from (the best of the baseline's points that is within the bounds, the least of them
    where none is; else the number given), and which point that is (-1: none); the best item of the pending points (-inf: there is none), and its
    point. scr: F m + m words, the front's samples left in the first F m."""
    var m = h.m
    var f = bw(w, W_F)
    var head = w.unsafe_offset(bw(w, W_HEAD))
    var base = dto_int(head[unsafe_offset=AH_FB])
    var objective = h.objective
    var means = w.unsafe_offset(bw(w, W_MF))
    var limits = w.unsafe_offset(h.limits)
    bo_front_drawn(s, w, m, m, f, scr)
    var ref_ = head[unsafe_offset=AH_BEST]
    from_ = -1
    if base > 0:
        var best = D64_NEG_INF
        var least = D64_INF
        var where_best = 0
        var where_least = 0
        for i in range(base):  # the baseline's points
            var fine = True
            for o in range(m):  # the outputs
                fine = fine and _within(limits, o, scr[unsafe_offset=o * f + i])
            var y = _aim[KIND](w, h, scr.unsafe_offset(i), f)
            if fine and dgt(y, best):
                best = y
                where_best = i
            if dlt(y, least):
                least = y
                where_least = i
        var some = dgt(best, D64_NEG_INF)
        ref_ = best if some else least
        from_ = where_best if some else where_least
    top = D64_NEG_INF
    where_top = -1
    var on_mean = D64_ZERO
    var on_ref = D64_ZERO
    for i in range(base, f):  # the pending points
        var item = _item[KIND](w, h, scr.unsafe_offset(i), f, means[unsafe_offset=objective * f + i], ref_, scr.unsafe_offset(f * m),
                               on_mean, on_ref)
        if dgt(item, top) or disnan(item):
            top = item
            where_top = i
    return ref_


@always_inline
def bo_reference[KIND: Int](s: Int, w: BW, scr: BW):
    """BC_REFERENCE. The two numbers of sample s of the front, where every batch reads them."""
    var from_ = 0
    var where_top = 0
    var top = D64_ZERO
    w[unsafe_offset=bw(w, W_REF) + s] = _referred[KIND](s, w, _Counted(w, KIND == AK_Q_UCB), scr, from_, top, where_top)
    w[unsafe_offset=bw(w, W_TOP) + s] = top


@always_inline
def bo_pick[KIND: Int](s: Int, a: QuadArgs, w: BW, scr: BW):
    """BC_PICK. What the two numbers of sample s move with (words.mojo PK_*, 4 + m of them), the gradients given in them standing at i0 + s and
    i1 + s: the point the reference is and the gradient in its sample, the pending point whose item is the best and those in its samples and mean."""
    var m = bw(w, W_M)
    var f = bw(w, W_F)
    var h = _Counted(w, KIND == AK_Q_UCB)
    var objective = h.objective
    var on_reference = w[unsafe_offset=a.i0 + s]
    var on_top = w[unsafe_offset=a.i1 + s]
    var from_ = 0
    var where_top = 0
    var top = D64_ZERO
    var ref_ = _referred[KIND](s, w, h, scr, from_, top, where_top)
    var to = w.unsafe_offset(bw(w, W_PICK) + s * (PK_SLOPES + m))
    var slopes = to.unsafe_offset(PK_SLOPES)
    var on_mean = D64_ZERO
    for o in range(m):  # the outputs
        slopes[unsafe_offset=o] = D64_ZERO
    if where_top >= 0:
        var on_ref = D64_ZERO
        _ = _item[KIND](w, h, scr.unsafe_offset(where_top), f, w[unsafe_offset=bw(w, W_MF) + objective * f + where_top], ref_, slopes, on_mean, on_ref)
        for o in range(m):  # the outputs
            slopes[unsafe_offset=o] = dmul(on_top, slopes[unsafe_offset=o])
        on_reference = dfma(on_top, on_ref, on_reference)
    to[unsafe_offset=PK_REF] = dfrom_int(from_)
    to[unsafe_offset=PK_ON_REF] = on_reference
    to[unsafe_offset=PK_TOP] = dfrom_int(where_top)
    to[unsafe_offset=PK_ON_MEAN] = dmul(on_top, on_mean)


# ---------------------------------------------------------------- the values


@always_inline
def _normal_mass(low: D64, high: D64, mut on_low: D64, mut on_high: D64) -> D64:
    """log P(low < Z < high), a bound that is NaN being none, and its derivatives in the two."""
    on_low = D64_ZERO
    on_high = D64_ZERO
    if disnan(low) and disnan(high):
        return D64_ZERO
    if disnan(high):  # P(Z > low) = Phi(-low)
        on_low = dneg(d_mills(low))
        return d_log_ndtr(dneg(low))
    if disnan(low):
        on_high = d_mills(dneg(high))
        return d_log_ndtr(high)
    var turned = dgt(low, D64_ZERO)  # (the two tails that are both small: no digits are lost between them)
    var mass = dsub(sd_ndtr(dneg(low)), sd_ndtr(dneg(high))) if turned else dsub(sd_ndtr(high), sd_ndtr(low))
    on_low = dneg(ddiv(dexp(d_norm_logpdf(low)), mass))
    on_high = ddiv(dexp(d_norm_logpdf(high)), mass)
    return dlog(mass)


@always_inline
def _analytic[KIND: Int, WHOLE: Bool](b: Int, w: BW):
    """The value of the one point of batch b in closed form: mu and sigma its mean and deviation. WHOLE: with the gradient in best_f."""
    var m = bw(w, W_M)
    var batches = bw(w, W_B)
    var head = w.unsafe_offset(bw(w, W_HEAD))
    var objective = dto_int(head[unsafe_offset=AH_OBJECTIVE])
    var sign = head[unsafe_offset=AH_SIGN]
    var gm = w.unsafe_offset(bw(w, W_GM))
    var gc = w.unsafe_offset(bw(w, W_GC))
    for o in range(m):  # the outputs
        gm[unsafe_offset=o * batches + b] = D64_ZERO
        gc[unsafe_offset=o * batches + b] = D64_ZERO
    var mine = objective * batches + b
    var mean = w[unsafe_offset=bw(w, W_MEAN) + mine]
    var variance = w[unsafe_offset=bw(w, W_COV) + mine]
    var held = dlt(variance, _VARIANCE_LEAST)
    var sigma = dsqrt(_VARIANCE_LEAST if held else variance)
    var value: D64
    var on_mean = D64_ZERO
    var on_sigma = D64_ZERO
    comptime if KIND == AK_MEAN:
        value = dmul(sign, mean)
        on_mean = sign
    elif KIND == AK_UCB:
        var c = dsqrt(head[unsafe_offset=AH_BETA])
        value = dfma(sign, mean, dmul(c, sigma))
        on_mean = sign
        on_sigma = c
    elif KIND == AK_PI:
        var u = dmul(sign, ddiv(dsub(mean, head[unsafe_offset=AH_BEST]), sigma))
        value = sd_ndtr(u)
        var density = ddiv(dexp(d_norm_logpdf(u)), sigma)
        on_mean = dmul(sign, density)
        on_sigma = dneg(dmul(u, density))
    else:
        var u = dmul(sign, ddiv(dsub(mean, head[unsafe_offset=AH_BEST]), sigma))
        var ratio = D64_ZERO
        var logged = dadd(bo_log_h(u, ratio), dlog(sigma))
        on_mean = dmul(sign, ddiv(ratio, sigma))
        on_sigma = ddiv(dsub(D64_ONE, dmul(ratio, u)), sigma)
        comptime if KIND == AK_CEI or KIND == AK_LOG_CEI:
            for o in range(m):  # the bounded outputs, each its own process
                var low = w[unsafe_offset=bw(w, W_LIMITS) + 2 * o]
                var high = w[unsafe_offset=bw(w, W_LIMITS) + 2 * o + 1]
                if disnan(low) and disnan(high):
                    continue
                var at = o * batches + b
                var center = w[unsafe_offset=bw(w, W_MEAN) + at]
                var spread = w[unsafe_offset=bw(w, W_COV) + at]
                var still = dlt(spread, _VARIANCE_LEAST)
                var deviation = dsqrt(_VARIANCE_LEAST if still else spread)
                var from_ = ddiv(dsub(low, center), deviation)
                var to = ddiv(dsub(high, center), deviation)
                var on_low = D64_ZERO
                var on_high = D64_ZERO
                logged = dadd(logged, _normal_mass(from_, to, on_low, on_high))
                gm[unsafe_offset=at] = dneg(ddiv(dadd(on_low, on_high), deviation))
                if not still:
                    # d / d variance = d / d deviation over 2 deviation
                    var turn = dadd(D64_ZERO if disnan(low) else dmul(on_low, from_), D64_ZERO if disnan(high) else dmul(on_high, to))
                    gc[unsafe_offset=at] = dneg(ddiv(turn, dmul(D64_TWO, dmul(deviation, deviation))))
        value = logged
        comptime if KIND == AK_EI or KIND == AK_CEI:
            value = dexp(logged)
            on_mean = dmul(value, on_mean)
            on_sigma = dmul(value, on_sigma)
            comptime if KIND == AK_CEI:
                for o in range(m):  # the outputs
                    gm[unsafe_offset=o * batches + b] = dmul(value, gm[unsafe_offset=o * batches + b])
                    gc[unsafe_offset=o * batches + b] = dmul(value, gc[unsafe_offset=o * batches + b])
    comptime if WHOLE:  # (an improvement is in mean - best_f)
        w[unsafe_offset=bw(w, W_GB) + b] = D64_ZERO if KIND == AK_MEAN or KIND == AK_UCB else dneg(on_mean)
    gm[unsafe_offset=mine] = dadd(gm[unsafe_offset=mine], on_mean)
    if not held:
        gc[unsafe_offset=mine] = dadd(gc[unsafe_offset=mine], ddiv(on_sigma, dmul(D64_TWO, sigma)))
    w[unsafe_offset=bw(w, W_VAL) + b] = value


@always_inline
def _knowledge[WHOLE: Bool](b: Int, w: BW):
    """AK_KG. WHOLE: with the gradients in the front's means, their largest and the noise. How much the largest mean over the front's points and the point itself is expected to rise by one observation there: the mean over the
    samples of max_j (mean_j + sign C_xj z / sqrt(C_xx + noise)) less the largest mean now, z a sample of the observation."""
    var f = bw(w, W_F)
    var batches = bw(w, W_B)
    var samples = bw(w, W_S)
    var head = w.unsafe_offset(bw(w, W_HEAD))
    var sign = head[unsafe_offset=AH_SIGN]
    var mean = w[unsafe_offset=bw(w, W_MEAN) + b]
    var cov = w.unsafe_offset(bw(w, W_COV) + b * (f + 1))
    var gc = w.unsafe_offset(bw(w, W_GC) + b * (f + 1))
    for j in range(f + 1):  # the front's points and the point
        gc[unsafe_offset=j] = D64_ZERO
    comptime if WHOLE:
        for j in range(f):  # the front's points
            w[unsafe_offset=bw(w, W_GMF) + b * f + j] = D64_ZERO
    var sd = _number(w, 0, 1, MR_YSD)
    var whole = dfma(dmul(sd, sd), _number(w, 0, 0, MR_NOISE), dmax(cov[unsafe_offset=f], _VARIANCE_LEAST))
    var root = dsqrt(whole)
    var total = D64_ZERO
    var on_mean = D64_ZERO
    var on_whole = D64_ZERO
    var over = ddiv(D64_ONE, dfrom_int(samples))
    var normals = w.unsafe_offset(bw(w, W_ZQ))
    var means = w.unsafe_offset(bw(w, W_MF))
    var m = bw(w, W_M)
    var own = dmul(sign, mean)
    for s in range(samples):  # the samples
        var z = ddiv(normals[unsafe_offset=s * m], root)
        var best = dfma(z, cov[unsafe_offset=f], own)
        var where_best = f
        for j in range(f):  # the front's points
            var v = dfma(z, cov[unsafe_offset=j], dmul(sign, means[unsafe_offset=j]))
            if dgt(v, best):
                best = v
                where_best = j
        total = dadd(total, best)
        gc[unsafe_offset=where_best] = dadd(gc[unsafe_offset=where_best], dmul(over, z))
        on_whole = dadd(on_whole, dmul(z, cov[unsafe_offset=where_best]))
        if where_best == f:
            on_mean = dadd(on_mean, over)
        else:
            comptime if WHOLE:
                var at = bw(w, W_GMF) + b * f + where_best
                w[unsafe_offset=at] = dadd(w[unsafe_offset=at], dmul(sign, over))
    comptime if WHOLE:
        w[unsafe_offset=bw(w, W_GN) + b] = dneg(dmul(over, ddiv(on_whole, dmul(D64_TWO, whole))))
        w[unsafe_offset=bw(w, W_GB) + b] = D64_ZERO if dgt(dmul(sign, mean), head[unsafe_offset=AH_TOP]) else dneg(D64_ONE)
    gc[unsafe_offset=f] = dsub(gc[unsafe_offset=f], dmul(over, ddiv(on_whole, dmul(D64_TWO, whole))))
    w[unsafe_offset=bw(w, W_GM) + b] = dmul(sign, on_mean)
    w[unsafe_offset=bw(w, W_VAL) + b] = dsub(dmul(over, total), dmax(head[unsafe_offset=AH_TOP], dmul(sign, mean)))
    if dgt(dmul(sign, mean), head[unsafe_offset=AH_TOP]):
        w[unsafe_offset=bw(w, W_GM) + b] = dmul(sign, dsub(on_mean, D64_ONE))


@always_inline
def _jitter(w: BW, o: Int) -> D64:
    """What is added to the diagonal of a covariance of output o before it is factored: points that coincide leave it singular."""
    var sd = _number(w, o, 1, MR_YSD)
    return dmul(BO_JITTER, dmul(dmul(sd, sd), _number(w, o, 0, MR_SCALE)))


@always_inline
def bo_jitter(o: Int, a: QuadArgs, w: BW):
    """BC_JITTER."""
    w[unsafe_offset=a.i0 + o] = _jitter(w, o)


@always_inline
def bo_sample_slots(m: Int, q: Int, f: Int, s: Int) -> Int:
    """The words `_sampled` takes: an output's factor rows and their derivatives, then the samples' numbers."""
    return m * (2 * q * (f + q) + 2 * q) + q * m + 3 * q + s + 3 * q * q


@always_inline
def _factored(w: BW, scr: BW, o: Int, b: Int):
    """Output o's rows of the joint factor for batch b: q rows of F + q numbers at scr[0]: L_qF, then the factor of what the front leaves of C."""
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var wide = f + q
    var cov = w.unsafe_offset(bw(w, W_COV) + (o * bw(w, W_B) + b) * q * wide)
    var front = bw(w, W_LF) + o * f * f
    var jitter = _jitter(w, o)
    for i in range(q):  # the points
        chol_forward_d64(w, front, f, cov, i * wide, 1, scr, i * wide, 1)
    for i in range(q):  # the points
        for j in range(q):  # what is left, whole, then its factor in its place
            var left = D64_ZERO
            if j <= i:
                left = dsub(cov[unsafe_offset=i * wide + f + j], _dot(scr.unsafe_offset(i * wide), scr.unsafe_offset(j * wide), f))
                if j == i:
                    left = dadd(left, jitter)
            scr[unsafe_offset=i * wide + f + j] = left


@always_inline
def _accumulated(w: BW, scr: BW, slopes: BW, front_normals: BW, own_normals: BW, share: D64, k: Int, s: Int, m: Int, q: Int, f: Int, each: Int):
    """Point k's derivatives in its outputs' samples s, times `share`, into those in its means and in its rows of the factors."""
    var wide = f + q
    for o in range(m):  # the outputs
        var g = dmul(share, slopes[unsafe_offset=k * m + o])
        if g == D64_ZERO:
            continue
        var own = scr.unsafe_offset(o * each)
        var row = own.unsafe_offset(q * wide + k * wide)
        var zf = front_normals.unsafe_offset((s * m + o) * f)
        var zq = own_normals.unsafe_offset((s * m + o) * q)
        own[unsafe_offset=2 * q * wide + q + k] = dadd(own[unsafe_offset=2 * q * wide + q + k], g)
        for e in range(f):  # the front's numbers
            row[unsafe_offset=e] = dfma(g, zf[unsafe_offset=e], row[unsafe_offset=e])
        for e in range(k + 1):  # the batch's
            row[unsafe_offset=f + e] = dfma(g, zq[unsafe_offset=e], row[unsafe_offset=f + e])


@always_inline
def _sampled[KIND: Int, WHOLE: Bool](b: Int, w: BW, scr: BW):
    """The q-batch functions: the mean over the samples of the largest item, or the logarithm of that mean. WHOLE: with the gradients in the front's
    two numbers of each sample."""
    var m = bw(w, W_M)
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var samples = bw(w, W_S)
    var batches = bw(w, W_B)
    var wide = f + q
    var h = _Counted(w, KIND == AK_Q_UCB)
    var objective = h.objective
    var tau = w[unsafe_offset=bw(w, W_HEAD) + AH_TAU_MAX]
    var fat = h.fat
    # (the places of what a sample reads, once: its stores are words of the same run)
    var means = w.unsafe_offset(bw(w, W_MEAN) + b * q)
    var front_normals = w.unsafe_offset(bw(w, W_ZF))
    var own_normals = w.unsafe_offset(bw(w, W_ZQ))
    var refs = w.unsafe_offset(bw(w, W_REF))
    var tops = w.unsafe_offset(bw(w, W_TOP))
    var waiting_drawn = bo_waiting_drawn(w)  # (of AK_Q_EHVI alone)
    comptime LOGS = KIND == AK_Q_LOG_EI
    var each = 2 * q * wide + 2 * q      # an output's: the rows, their derivatives, the samples of the points, the means' derivatives
    var slopes = scr.unsafe_offset(m * each)            # q m
    var items = slopes.unsafe_offset(q * m)             # q
    var on_means = items.unsafe_offset(q)               # q
    var on_refs = on_means.unsafe_offset(q)             # q
    var logs = on_refs.unsafe_offset(q)                 # the samples
    var square = logs.unsafe_offset(samples)            # three q x q
    for o in range(m):  # the outputs
        var own = scr.unsafe_offset(o * each)
        _factored(w, own, o, b)
        for i in range(q):  # the points: the square part apart, factored, and put back
            for j in range(q):  # its row
                square[unsafe_offset=i * q + j] = own[unsafe_offset=i * wide + f + j]
        var fine = chol_factor_d64(square, 0, 0, q) == 0
        for i in range(q):  # the points
            for j in range(q):  # its row
                own[unsafe_offset=i * wide + f + j] = square[unsafe_offset=i * q + j] if fine else D64_NAN
        for e in range(q * wide):  # their derivatives
            own[unsafe_offset=q * wide + e] = D64_ZERO
        for i in range(q):  # the means' derivatives
            own[unsafe_offset=2 * q * wide + q + i] = D64_ZERO
    var over = ddiv(D64_ONE, dfrom_int(samples))
    var most = D64_NEG_INF
    var total = D64_ZERO
    # a mean's logarithm takes the samples' weights from all of them, so its samples are made twice: the values, then the derivatives
    for turn in range(2 if LOGS else 1):  # the passes
        for s in range(samples):  # the samples
            for o in range(m):  # the outputs
                var own = scr.unsafe_offset(o * each)
                var zf = front_normals.unsafe_offset((s * m + o) * f)
                var zq = own_normals.unsafe_offset((s * m + o) * q)
                for i in range(q):  # the points
                    var y = dadd(means[unsafe_offset=o * batches * q + i], _dot(own.unsafe_offset(i * wide), zf, f))
                    own[unsafe_offset=2 * q * wide + i] = dadd(y, _dot(own.unsafe_offset(i * wide + f), zq, i + 1))
            comptime if KIND == AK_Q_EHVI or KIND == AK_Q_NEHVI:
                # the volume the points add together, whose slopes are in every sample of them; of the front that is given the pending points
                # are members of the batch, and what they have by themselves was made once
                comptime if KIND == AK_Q_NEHVI:
                    total = dadd(total, bo_volume(w, m, h.goals, q, s, scr.unsafe_offset(2 * q * wide), each, 0, scr, square.unsafe_offset(3 * q * q),
                                                  slopes))
                else:
                    total = dadd(dadd(total, tops[unsafe_offset=s]),
                                 bo_volume(w, m, h.goals, q, 0, scr.unsafe_offset(2 * q * wide), each, f, waiting_drawn.unsafe_offset(s * h.goals * f),
                                           square.unsafe_offset(3 * q * q), slopes))
                for k in range(q):  # the points
                    _accumulated(w, scr, slopes, front_normals, own_normals, over, k, s, m, q, f, each)
                continue
            var ref_ = refs[unsafe_offset=s]
            var waiting = tops[unsafe_offset=s]  # (the best of the pending ones)
            var best = waiting
            var where_best = -1
            for i in range(q):  # the points
                var on_mean = D64_ZERO
                var on_ref = D64_ZERO
                items[unsafe_offset=i] = _item[KIND](w, h, scr.unsafe_offset(2 * q * wide + i), each,
                                                     means[unsafe_offset=objective * batches * q + i], ref_,
                                                     slopes.unsafe_offset(i * m), on_mean, on_ref)
                on_means[unsafe_offset=i] = on_mean
                comptime if WHOLE:
                    on_refs[unsafe_offset=i] = on_ref
                if dgt(items[unsafe_offset=i], best) or disnan(items[unsafe_offset=i]):
                    best = items[unsafe_offset=i]
                    where_best = i
            var weight = over
            var sum = D64_ONE
            comptime if LOGS:
                # the largest made smooth: M + tau log sum_i p((M - l_i) / tau), p(t) = 1 / (1 + t + t^2 / 2), or e^-t
                sum = D64_ZERO
                for i in range(q + 1):  # the points, and the best of the pending ones
                    var l = items[unsafe_offset=i] if i < q else waiting
                    if l != D64_NEG_INF:
                        sum = dadd(sum, _share(ddiv(dsub(best, l), tau), fat))
                var smooth = dfma(tau, dlog(sum), best)
                if turn == 0:
                    logs[unsafe_offset=s] = smooth
                    most = dmax(most, smooth) if not disnan(smooth) else smooth
                    if s == samples - 1:
                        for e in range(samples):  # the samples
                            total = dadd(total, dexp(dsub(logs[unsafe_offset=e], most)))
                    continue
                weight = ddiv(dexp(dsub(logs[unsafe_offset=s], most)), total)
            else:
                total = dadd(total, best)
            var rest = D64_ONE
            var moved = D64_ZERO  # the gradient in ref_
            var on_top = weight if where_best < 0 else D64_ZERO  # and in the best pending item
            for i in range(q + 1):  # the points; last the largest one's part, what the others leave of 1
                var k = i
                var share = D64_ONE
                comptime if LOGS:
                    if i == q:
                        k = where_best
                        share = rest
                        if waiting != D64_NEG_INF and where_best >= 0:
                            var t = ddiv(dsub(best, waiting), tau)
                            var part = ddiv(_share_slope(t, fat), sum)
                            share = dsub(share, part)
                            comptime if WHOLE:
                                on_top = dmul(part, weight)
                        elif where_best < 0:
                            comptime if WHOLE:
                                on_top = dmul(rest, weight)
                    elif i == where_best:
                        continue
                    else:
                        share = ddiv(_share_slope(ddiv(dsub(best, items[unsafe_offset=i]), tau), fat), sum)
                        rest = dsub(rest, share)
                else:
                    if i < q:
                        continue
                    k = where_best
                if k < 0:
                    continue
                share = dmul(share, weight)
                comptime if WHOLE:
                    moved = dfma(share, on_refs[unsafe_offset=k], moved)
                _accumulated(w, scr, slopes, front_normals, own_normals, share, k, s, m, q, f, each)
                var mine = scr.unsafe_offset(objective * each + 2 * q * wide + q + k)
                mine[unsafe_offset=0] = dfma(share, on_means[unsafe_offset=k], mine[unsafe_offset=0])
            comptime if WHOLE:
                w[unsafe_offset=bw(w, W_GR) + b * samples + s] = moved
                w[unsafe_offset=bw(w, W_GT) + b * samples + s] = on_top
    comptime if LOGS:
        w[unsafe_offset=bw(w, W_VAL) + b] = dadd(most, dlog(dmul(total, over)))
    else:
        w[unsafe_offset=bw(w, W_VAL) + b] = dmul(total, over)
    for o in range(m):  # the outputs
        _unfactored(w, scr.unsafe_offset(o * each), square, o, b)


@always_inline
def _share(t: D64, fat: Bool) -> D64:
    if not fat:
        return dexp(dneg(t))
    return ddiv(D64_ONE, dadd(D64_ONE, dfma(D64_HALF, dmul(t, t), t)))


@always_inline
def _share_slope(t: D64, fat: Bool) -> D64:
    """-p'(t)."""
    var p = _share(t, fat)
    return dmul(dadd(D64_ONE, t), dmul(p, p)) if fat else p


@always_inline
def _unfactored(w: BW, own: BW, square: BW, o: Int, b: Int):
    """Output o's derivatives in its factor's rows, taken back to its means and covariances (module note THE SAMPLES). square: 3 q x q."""
    var q = bw(w, W_Q)
    var f = bw(w, W_F)
    var wide = f + q
    var points = (o * bw(w, W_B) + b) * q
    var bars = own.unsafe_offset(q * wide)
    var l = square
    var phi = square.unsafe_offset(q * q)
    var turned = square.unsafe_offset(2 * q * q)
    for i in range(q):  # the points
        w[unsafe_offset=bw(w, W_GM) + points + i] = own[unsafe_offset=2 * q * wide + q + i]
        for j in range(q):  # the factor's row
            l[unsafe_offset=i * q + j] = own[unsafe_offset=i * wide + f + j]
    for i in range(q):  # Phi(L' Lbar)
        for j in range(q):  # its row
            var t = D64_ZERO
            if j <= i:
                for e in range(i, q):  # the rows below
                    t = dfma(l[unsafe_offset=e * q + i], bars[unsafe_offset=e * wide + f + j], t)
                if j == i:
                    t = dmul(D64_HALF, t)
            phi[unsafe_offset=i * q + j] = t
    for j in range(q):  # L^-T of it, a column a solve
        chol_backward_d64(l, 0, q, phi, j, q, j, q)
    for i in range(q):  # and L^-1 on its right, a row a solve
        chol_backward_d64(l, 0, q, phi, i * q, 1, i * q, 1)
    for i in range(q):  # the symmetric part
        for j in range(q):  # its row
            turned[unsafe_offset=i * q + j] = dmul(D64_HALF, dadd(phi[unsafe_offset=i * q + j], phi[unsafe_offset=j * q + i]))
    var gc = w.unsafe_offset(bw(w, W_GC) + points * wide)
    for i in range(q):  # the points
        for e in range(f):  # what L_qF gives beside the samples: -2 S L_qF
            var t = bars[unsafe_offset=i * wide + e]
            for j in range(q):  # the points
                t = dfma(dneg(dmul(D64_TWO, turned[unsafe_offset=i * q + j])), own[unsafe_offset=j * wide + e], t)
            gc[unsafe_offset=i * wide + e] = t
        chol_backward_d64(w.unsafe_offset(bw(w, W_LF) + o * f * f), 0, f, gc, i * wide, 1, i * wide, 1)
        for j in range(q):  # the batch's own
            gc[unsafe_offset=i * wide + f + j] = turned[unsafe_offset=i * q + j]


@always_inline
def bo_value[KIND: Int, WHOLE: Bool](b: Int, w: BW, scr: BW):
    """BC_VALUE + KIND. Batch b's value and its derivatives in the means and covariances; WHOLE: and in what else of the array it reads."""
    if not bo_on(w, b):
        return
    comptime if KIND == AK_EHVI:
        bo_volume_expected[WHOLE](b, w, scr)
    elif KIND >= AK_Q_EI:
        _sampled[KIND, WHOLE](b, w, scr)
    elif KIND == AK_KG:
        _knowledge[WHOLE](b, w)
    else:
        _analytic[KIND, WHOLE](b, w)


# ---------------------------------------------------------------- a search over the points


@always_inline
def bo_raw(u: Int, a: QuadArgs, w: BW, table: QmcWP):
    """BC_RAW. Number u of the raw points, from point i2 of the sequence of i3 dimensions on: in the box at i1 (d least, d widths), rounded to
    float32 as a search holds it, to i0 + u."""
    var d = bw(w, W_D)
    var i = u // a.i3
    var c = u - i * a.i3
    var j = c % d
    var share = dmul(dadd(dfrom_int(Int(sobol_word_at(table, a.i3, c, UInt64(a.i2 + i)))), D64_HALF), _TWO_POW_M32)
    w[unsafe_offset=a.i0 + u] = dfrom_f32(dto_f32(dfma(share, w[unsafe_offset=a.i1 + d + j], w[unsafe_offset=a.i1 + j])))


@always_inline
def bo_asked(b: Int, a: QuadArgs, w: BW, s: PF):
    """BC_ASKED. The point search b asks, into X (the tapes: bayesopt/fit_cells.mojo `bo_theta`)."""
    var state = s.unsafe_offset(a.i2 + b * a.i3)
    var asked = ask_pending(state) == ASK_PENDING
    w[unsafe_offset=bw(w, W_ACT) + b] = UInt64(1) if asked else UInt64(0)
    if not asked:
        return
    var point = s.unsafe_offset(a.i0 + b * a.i1 + ask_row_at(a.i4, 1 + a.i4, ask_pending_row(state)) + 1)
    for e in range(a.i4):  # the variables of the batch
        w[unsafe_offset=bw(w, W_X) + b * a.i4 + e] = dfrom_f32(point[unsafe_offset=e])


@always_inline
def bo_told(b: Int, a: QuadArgs, w: BW, s: PF):
    """BC_TOLD. Minus batch b's value and gradient, into the row that asked; a value that is no number is +inf, with no slope."""
    if not bo_on(w, b):
        return
    var row = s.unsafe_offset(a.i0 + b * a.i1 + ask_row_at(a.i4, 1 + a.i4, ask_pending_row(s.unsafe_offset(a.i2 + b * a.i3))) + 1 + 2 * a.i4)
    var cost = dto_f32(dneg(w[unsafe_offset=bw(w, W_VAL) + b]))
    var fine = cost < _nd_inf() and cost > -_nd_inf()
    row[unsafe_offset=0] = cost if fine else _nd_inf()
    for e in range(a.i4):  # the variables of the batch
        row[unsafe_offset=1 + e] = dto_f32(dneg(w[unsafe_offset=bw(w, W_GX) + b * a.i4 + e])) if fine else Float32(0)


@always_inline
def bo_chosen(u: Int, a: QuadArgs, w: BW, s: PF):
    """BC_CHOSEN. Number u of the starts: start u // i4 is the raw point whose place stands at i1, of those at i0; to single i2 + u."""
    var r = u // a.i4
    s[unsafe_offset=a.i2 + u] = dto_f32(w[unsafe_offset=a.i0 + bw(w, a.i1 + r) * a.i4 + u - r * a.i4])
