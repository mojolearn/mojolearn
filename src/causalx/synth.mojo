# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SYNTHETIC CONTROL (lane w1363, 2026-12-31): what the treated unit would have been, as a weighted mean of units that were not treated.

THE WEIGHTS of Abadie, Diamond and Hainmueller (2010): w >= 0 with sum 1 that makes (x1 - X0 w)' V (x1 - X0 w) least, X the predictors
of the time before the treatment (the outcomes of that time where none are given) and V their importance, a number each: equal, the
inverse of each predictor's variance over the units, or the caller's. V is fixed: the outer search of some programs for a V, whose
answer depends on where it starts, is not made.

AUGMENTED (Ben-Michael, Feller and Rothstein 2021): a ridge regression on the predictors takes off what the weights leave,
    w + (x1 - X0 w)' (X0c X0c' + ridge I)^-1 X0c,   X0c the predictors less their mean over the donors;
it still adds to 1 and may be negative.

INFERENCE by placebos in space: every donor is taken for the treated unit in its turn, its weights found among the other donors, and the
p-value is the share of units, the treated one among them, whose ratio of the mean squared gap after the treatment to that before it is
at least the treated unit's. Ratios are compared as products, so a gap of 0 before the treatment is no division.

SYNTHETIC DIFFERENCE IN DIFFERENCES (Arkhangelsky et al. 2021): weights w of the donors and weights l of the times before, each with a
free level (taken out as the mean over the rows of its problem) and the first with a ridge zeta^2 T0, zeta = (N1 T1)^(1/4) times the
standard deviation of the donors' first differences before the treatment; then
    tau = (mean after of Y1 - l'Y1 before) - w' (the same of the donors).
Its standard error is that of the placebos: each donor for the treated unit with weights of its own and the same l, their tau's
standard deviation over the root of the number of treated units.

ALL PLACEBOS ARE ONE BATCH of the weights' solver. THE HOST reads two numbers a unit. CARE: once a fit; a loop over the placebos is
made only for the ridge, whose system each of them has of its own. State: none. Unsafe memory operations: none."""
from std.math import isfinite
from core.d64_words import dsqrt64
from core.tails64 import nan64, normal_sf2
from causalx.steps import cx_column, cx_field, cx_number, cx_refused, cx_root, cx_solved
from causalx.weights import cx_put_back, cx_simplex, cx_without
from checks.numerics import pinned_mul_f64
from decomposition.planar_kit import KitPair, MxIntPtr, mx_over, mx_rows
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_joined, dm_matrix, dm_words  # (rows joined in rounds, a few host words on the kit and home: the one bodies)
from x_decomp.cells import OP_RECIP, OP_SQ, OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

comptime SY_EQUAL = 0
comptime SY_INVERSE_VARIANCE = 1
comptime SY_GIVEN = 2


struct SynthMade(Movable):
    var weights: Int
    var synthetic: Int
    var gap: Int
    #: (times, donors), -1 without placebos
    var placebos: Int
    var att: Float64
    var rmspe_before: Float64
    var rmspe_after: Float64
    var pvalue: Float64

    def __init__(out self):
        self.weights = -1
        self.synthetic = -1
        self.gap = -1
        self.placebos = -1
        self.att = nan64()
        self.rmspe_before = nan64()
        self.rmspe_after = nan64()
        self.pvalue = nan64()


def _one_unit(mut kit: LinKit, y: Int) raises -> Int:
    """The mean of the treated units' columns."""
    var m = kit.c(y)
    return y if m == 1 else kit.ew(OP_SCALE, kit._sum(y, False), scalar=1.0 / Float64(m))


def _augmented(mut kit: LinKit, x1: Int, x0: Int, w: Int, ridge: Float64, who: String) raises -> Int:
    """The weights w (n, 1) with the ridge regression's part (module note), by the smaller of its two systems."""
    var p = kit.r(x0)
    var n = kit.c(x0)
    var mean = kit.ew(OP_SCALE, kit._sum(x0, False), scalar=1.0 / Float64(n))
    var centred = kit.ew(OP_SUB, x0, mean)
    var left = kit.ew(OP_SUB, x1, kit.mm(x0, w))
    var side = min(p, n)
    var square = kit.mm(centred, centred, tb=True) if p <= n else kit.mm(centred, centred, ta=True)
    var system = kit.ew(OP_ADD, square, kit.ew(OP_SCALE, kit.eye(side, side), scalar=ridge))
    var what = String("the ridge system has no solution: take a larger ridge")
    var more: Int
    if p <= n:
        more = kit.mm(centred, cx_solved(kit, system, left, who, what), ta=True)
    else:
        more = cx_solved(kit, system, kit.mm(centred, left, ta=True), who, what)
    return kit.ew(OP_ADD, w, more)


def _gap_squares(mut kit: LinKit, gaps: Int, first: Int) raises -> List[Float32]:
    """Of gaps (times, units) each unit's mean square before the time `first`, then each one's from it on."""
    var t = kit.r(gaps)
    var squares = kit.ew(OP_SQ, gaps)
    var before = kit.ew(OP_SCALE, kit._sum(mx_rows(kit, squares, 0, first), True), scalar=1.0 / Float64(first))
    var after = kit.ew(OP_SCALE, kit._sum(mx_rows(kit, squares, first, t), True), scalar=1.0 / Float64(t - first))
    return dm_words(kit, kit.hstack2(before, after))


def synth_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y1_in: Int, y0: Int, first: Int, x1_in: Int, x0_in: Int, v_form: Int, v: Int,
                            ridge: Float64, placebo: Bool, threshold: Float64, who: String, mut held: List[Planar]) raises -> SynthMade:
    """The fit of the module note. y1_in (T, treated units), y0 (T, donors); `first`: how many times lie before the treatment; x1_in
    (p, 1 or the treated units) and x0_in (p, donors) or -1; v (p, 1) with SY_GIVEN; ridge 0: none; threshold: a placebo whose mean
    squared gap before the treatment is more than this many times the treated unit's is left out of the p-value (0: none is)."""
    var t = kit.r(y0)
    var n = kit.c(y0)
    var y1 = _one_unit(kit, y1_in)
    var x1 = mx_rows(kit, y1, 0, first)
    var x0 = mx_rows(kit, y0, 0, first)
    if x0_in >= 0:
        x1 = _one_unit(kit, x1_in)
        x0 = x0_in
    var p = kit.r(x0)
    if v_form == SY_GIVEN:
        var least = -Float64(kit.max_word(kit.ew(OP_SCALE, v, scalar=-1.0)))
        if least < 0.0:
            raise cx_refused(who, "V must not be negative, got " + String(least))
        var root = kit.ew(OP_SQRT, v)
        x1 = kit.ew(OP_MUL, x1, root)
        x0 = kit.ew(OP_MUL, x0, root)
    elif v_form == SY_INVERSE_VARIANCE:
        var whole = kit.hstack2(x1, x0)
        var mean = kit.ew(OP_SCALE, kit._sum(whole, False), scalar=1.0 / Float64(n + 1))
        var spread = kit.ew(OP_SCALE, kit._sum(kit.ew(OP_SQ, kit.ew(OP_SUB, whole, mean)), False), scalar=1.0 / Float64(n))
        # (a predictor that is the same number for every unit says nothing: its weight is 0, as 1 / 0 is here)
        var root = kit.ew(OP_RECIP, kit.ew(OP_SQRT, spread))
        x1 = kit.ew(OP_MUL, x1, root)
        x0 = kit.ew(OP_MUL, x0, root)
    var made = SynthMade()
    var w = kit.reshape(cx_simplex[DEVICE](kit, x0, kit.reshape(x1, 1, p), 1, who, held), n, 1)
    if ridge > 0.0:
        w = _augmented(kit, x1, x0, w, ridge, who)
    made.weights = w
    made.synthetic = kit.mm(y0, w)
    made.gap = kit.ew(OP_SUB, y1, made.synthetic)
    var own = _gap_squares(kit, made.gap, first)
    made.rmspe_before = cx_root(Float64(own[0]))
    made.rmspe_after = cx_root(Float64(own[1]))
    made.att = Float64(kit.total_word(mx_rows(kit, made.gap, first, t))) / Float64(t - first)
    if not placebo:
        return made^
    if n < 3:
        raise cx_refused(who, "placebos need three donors or more: a donor is compared with the others; take placebo = False")
    var others = cx_without[DEVICE](kit, x0, who, held)
    var found = cx_simplex[DEVICE](kit, others, kit.transpose(x0), n, who, held)
    if ridge > 0.0:
        var rows = List[KitPair](capacity=n)
        for j in range(n):  # driver-loop: over the placebos, a system each
            var one = kit.reshape(mx_rows(kit, found, j, j + 1), n - 1, 1)
            var more = _augmented(kit, cx_column(kit, x0, j), mx_rows(kit, others, j * p, (j + 1) * p), one, ridge, who)
            rows.append(KitPair(kit.reshape(more, 1, n - 1), -1))
        found = dm_joined(kit, rows^, False).re
    var all = cx_put_back[DEVICE](kit, found, held)
    made.placebos = kit.ew(OP_SUB, y0, kit.mm(y0, all, tb=True))
    var each = _gap_squares(kit, made.placebos, first)
    var before = Float64(own[0])
    var after = Float64(own[1])
    var count = 1
    var units = 1
    for j in range(n):  # small-loop(the placebos)
        var b = Float64(each[j])
        if threshold > 0.0 and b > threshold * before:
            continue
        units += 1
        # after_j / before_j >= after / before, with no division
        if Float64(each[n + j]) * before >= after * b:
            count += 1
    made.pvalue = Float64(count) / Float64(units)
    return made^


def synth_answers(a: MxIntPtr, mut kit: LinKit, made: SynthMade) raises:
    var t = kit.r(made.gap)
    var n = kit.r(made.weights)
    cx_field(a, kit, String("weights"), [n], made.weights)
    cx_field(a, kit, String("synthetic"), [t], made.synthetic)
    cx_field(a, kit, String("gap"), [t], made.gap)
    cx_number(a, String("att"), made.att)
    cx_number(a, String("rmspe_pre"), made.rmspe_before)
    cx_number(a, String("rmspe_post"), made.rmspe_after)
    cx_number(a, String("pvalue"), made.pvalue)
    if made.placebos >= 0:
        cx_field(a, kit, String("placebo_gaps"), [t, n], made.placebos)
    else:
        cx_field(a, kit, String("placebo_gaps"), [t, 0], made.gap)


# ---------------------------------------------------------------- synthetic difference in differences


struct SynthDidMade(Movable):
    var unit_weights: Int
    var time_weights: Int
    #: y1 less the donors' weighted mean, less its own weighted mean before the treatment
    var gap: Int
    var att: Float64
    var error: Float64
    var pvalue: Float64
    var zeta: Float64

    def __init__(out self):
        self.unit_weights = -1
        self.time_weights = -1
        self.gap = -1
        self.att = nan64()
        self.error = nan64()
        self.pvalue = nan64()
        self.zeta = 0.0


def _level_out(mut kit: LinKit, x: Int) raises -> Int:
    """x less the mean of each column: the free level of a problem taken out."""
    var mean = kit.ew(OP_SCALE, kit._sum(x, True), scalar=1.0 / Float64(kit.r(x)))
    return kit.ew(OP_SUB, x, mean)


def _with_ridge(mut kit: LinKit, x: Int, by: Float64) raises -> Int:
    """x with by times the identity under it."""
    var n = kit.c(x)
    return mx_over(kit, x, kit.ew(OP_SCALE, kit.eye(n, n), scalar=by))


def _with_zeros(mut kit: LinKit, side: Int, count: Int) raises -> Int:
    """The column `side` (rows, 1) as a row with `count` zeros behind it."""
    return kit.hstack2(kit.reshape(side, 1, kit.r(side)), kit.zeros(1, count))


def synth_did_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, y1_in: Int, y0: Int, first: Int, zeta_given: Float64, inference: Bool,
                                who: String, mut held: List[Planar]) raises -> SynthDidMade:
    """The fit of the module note; zeta_given below 0: the paper's own."""
    var t = kit.r(y0)
    var n = kit.c(y0)
    var treated = kit.c(y1_in)
    var y1 = _one_unit(kit, y1_in)
    var past = mx_rows(kit, y0, 0, first)
    var made = SynthDidMade()
    # the size of the noise: the donors' first differences before the treatment
    var sigma = 0.0
    if first > 1:
        var steps = kit.ew(OP_SUB, mx_rows(kit, past, 1, first), mx_rows(kit, past, 0, first - 1))
        var count = (first - 1) * n
        if count > 1:
            var line = kit.reshape(steps, count, 1)
            sigma = cx_root(Float64(kit.total_word(kit.ew(OP_SQ, _level_out(kit, line)))) / Float64(count - 1))
    made.zeta = zeta_given
    if zeta_given < 0.0:
        made.zeta = dsqrt64(dsqrt64(Float64(treated) * Float64(t - first))) * sigma
    var ridge = made.zeta * dsqrt64(Float64(first))
    var c = _with_ridge(kit, _level_out(kit, past), ridge)
    var d = _with_zeros(kit, _level_out(kit, mx_rows(kit, y1, 0, first)), n)
    made.unit_weights = kit.reshape(cx_simplex[DEVICE](kit, c, d, 1, who, held), n, 1)
    # the times' weights: the donors are the rows
    var turned = kit.transpose(past)
    var later = kit.ew(OP_SCALE, kit._sum(mx_rows(kit, y0, first, t), True), scalar=1.0 / Float64(t - first))
    var small = 1e-6 * sigma * dsqrt64(Float64(n))
    var tc = _with_ridge(kit, _level_out(kit, turned), small)
    var td = _with_zeros(kit, _level_out(kit, kit.reshape(later, n, 1)), first)
    made.time_weights = kit.reshape(cx_simplex[DEVICE](kit, tc, td, 1, who, held), first, 1)
    # each unit's path less its own weighted mean before the treatment, and its mean after
    var base0 = kit.mm(made.time_weights, past, ta=True)
    var base1 = kit.mm(made.time_weights, mx_rows(kit, y1, 0, first), ta=True)
    var moved0 = kit.ew(OP_SUB, y0, base0)
    var moved1 = kit.ew(OP_SUB, y1, base1)
    made.gap = kit.ew(OP_SUB, moved1, kit.mm(moved0, made.unit_weights))
    made.att = Float64(kit.total_word(mx_rows(kit, made.gap, first, t))) / Float64(t - first)
    if not inference:
        return made^
    if n < 3:
        raise cx_refused(who, "the placebos' standard error needs three donors or more; take inference = False")
    # every donor for the treated unit: the same ridge, the other donors
    var alone = _level_out(kit, past)
    var others = cx_without[DEVICE](kit, alone, who, held)
    var found = _ridged[DEVICE](kit, others, kit.transpose(alone), ridge, n, who, held)
    var all = cx_put_back[DEVICE](kit, found, held)
    var effects = kit.ew(OP_SUB, moved0, kit.mm(moved0, all, tb=True))
    var taus = kit.ew(OP_SCALE, kit._sum(mx_rows(kit, effects, first, t), True), scalar=1.0 / Float64(t - first))
    var words = dm_words(kit, taus)
    var mean = 0.0
    for j in range(n):  # small-loop(the placebos)
        mean += Float64(words[j])
    mean /= Float64(n)
    var square = 0.0
    for j in range(n):  # small-loop(the placebos)
        var apart = Float64(words[j]) - mean
        square += pinned_mul_f64(apart, apart)  # (rounded by itself: an Arm host would fuse it with the sum, an x86-64 one would not)
    made.error = cx_root(square / Float64(n - 1) / Float64(treated))
    if made.error > 0.0 and isfinite(made.att):
        made.pvalue = normal_sf2(made.att / made.error)
    return made^


def _ridged[DEVICE: Bool](mut kit: LinKit, stack: Int, sides: Int, ridge: Float64, batch: Int, who: String, mut held: List[Planar]) raises -> Int:
    """The weights of the problems of the stack (batch rows, n), each with ridge times the identity under its matrix: the rows are
    gathered from the stack and from one such block, which every problem reads."""
    var n = kit.c(stack)
    var rows = kit.r(stack) // batch
    var whole = mx_over(kit, stack, kit.ew(OP_SCALE, kit.eye(n, n), scalar=ridge))
    var places = List[Float32](capacity=batch * (rows + n))
    for b in range(batch):  # small-loop(a row's index)
        for r in range(rows):
            places.append(Float32(b * rows + r))
        for r in range(n):
            places.append(Float32(batch * rows + r))
    var c = kit.take_rows(whole, dm_matrix(kit, places, 1, len(places)))
    return cx_simplex[DEVICE](kit, c, kit.hstack2(sides, kit.zeros(batch, n)), batch, who, held)


def synth_did_answers(a: MxIntPtr, mut kit: LinKit, made: SynthDidMade) raises:
    cx_number(a, String("att"), made.att)
    cx_number(a, String("std_error"), made.error)
    cx_number(a, String("pvalue"), made.pvalue)
    cx_field(a, kit, String("unit_weights"), [kit.r(made.unit_weights)], made.unit_weights)
    cx_field(a, kit, String("time_weights"), [kit.r(made.time_weights)], made.time_weights)
    cx_field(a, kit, String("gap"), [kit.r(made.gap)], made.gap)
    cx_number(a, String("zeta"), made.zeta)
