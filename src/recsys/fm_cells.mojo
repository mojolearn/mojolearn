# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FACTORIZATION MACHINES (Rendle 2010) and field-aware ones (Juan et al. 2016), one body: a feature j of field a_j has a row of `rank` numbers
V_j,b for every field b, and

    score(x) = w0 + sum_j w_j x_j + sum_(i < j) <V_i,a_j , V_j,a_i> x_i x_j.

A plain machine is the one with a single field. THE PAIRS ARE NOT WALKED: with T_a,b = sum over field a's features of x_j V_j,b the pair sum is
1/2 sum_a,b <T_a,b , T_b,a> - 1/2 sum_j x_j^2 |V_j,a_j|^2, one visit a stored number (a plain machine: 1/2 |sum x_j V_j|^2 - 1/2 sum x_j^2 |V_j|^2).
The gradient in V_j,b is x_j T_b,a_j, less x_j^2 V_j,b where b is j's own field.

THE PARAMETERS are one run: w0, the d numbers of w, then V by feature, field and number. A fit's step is two launches, a thread a row of the
batch for the scores and a thread a PARAMETER for its gradient, over the entries of its feature in the batch, and its step of Adam
(sequence/opt_torch_body.mojo): each thread writes its own number alone.

THE INTS: RI_K the rank, RI_A the fields, RI_B the rows of a batch; q the features' fields. float32 by the pinned operations; no state."""
from cde.column import CdeCell
from checks.numerics import identical_sigmoid
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_s
from core.softplus32 import softplus32
from optimize.linalg_body import opt_sum_sq
from pkpd.bodies import FPtr, IPtr
from recsys.words import RI_A, RI_B, RI_COLS, RI_K, RI_ROWS, ri, ri_at, ri_from
from sequence.opt_torch_body import torch_adam_element

# what `FmScore` makes of a score
comptime FM_RAW = 0
comptime FM_SQUARED = 1
comptime FM_LOGISTIC = 2

# the floats of a fit: Adam's, the penalties, then two numbers a step
comptime FE_BETA1 = 0
comptime FE_C1 = 1
comptime FE_BETA2 = 2
comptime FE_C2 = 3
comptime FE_EPS = 4
comptime FE_REG_W = 5
comptime FE_REG_V = 6
comptime FE_STEPS = 8


@always_inline
def _field[FIELDED: Bool](q: IPtr, j: Int) -> Int:
    return Int(q[unsafe_offset=j]) if FIELDED else 0


@always_inline
def fm_sums_words(rank: Int, fields: Int) -> Int:
    """The numbers of one row's T."""
    return fields * fields * rank


@always_inline
def _fm_score[FIELDED: Bool](row: Int, w: FPtr, x: FPtr, t: FPtr, p: IPtr, q: IPtr) -> Float32:
    """Row `row`'s score; its T is left at t."""
    var rank = ri(p, RI_K)
    var fields = ri(p, RI_A)
    var wide = fields * rank
    var v = w.unsafe_offset(1 + ri(p, RI_COLS))
    for s in range(fields * wide):
        t[unsafe_offset=s] = Float32(0)
    var sum = w[unsafe_offset=0]
    var own = Float32(0)
    for e in range(ri_from[0](p, row), ri_from[0](p, row + 1)):
        var j = ri_at[0](p, e)
        var by = x[unsafe_offset=e]
        var a = _field[FIELDED](q, j)
        var vj = v.unsafe_offset(j * wide)
        var ta = t.unsafe_offset(a * wide)
        sum = pk_fma(by, w[unsafe_offset=1 + j], sum)
        for s in range(wide):
            ta[unsafe_offset=s] = pk_fma(by, vj[unsafe_offset=s], ta[unsafe_offset=s])
        own = pk_fma(pk_m(by, by), opt_sum_sq(vj.unsafe_offset(a * rank), rank), own)
    var pairs = Float32(0)
    for a in range(fields):
        for b in range(fields):
            for s in range(rank):
                pairs = pk_fma(t[unsafe_offset=a * wide + b * rank + s], t[unsafe_offset=b * wide + a * rank + s], pairs)
    return pk_fma(Float32(0.5), pk_s(pairs, own), sum)


struct FmScore[FIELDED: Bool, MAKES: Int](CdeCell):
    """Row `item`: a the parameters, b the targets, d side 0's values, e[0] the weight of a row, g the T, one a slot. FM_RAW: the score at h[item].
    Else the loss at h[slot], 1/2 (score - y)^2 or ln(1 + e^(-y score)) with y 1 for a target above 0 and -1 for another, and at f[slot] the weight
    times its derivative in the score. k: 1, the rows of a batch lie from slot 0 on."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var t = g.unsafe_offset(slot * fm_sums_words(ri(p, RI_K), ri(p, RI_A)))
        var score = _fm_score[Self.FIELDED](item, a, d, t, p, q)
        comptime if Self.MAKES == FM_RAW:
            h[unsafe_offset=item] = score
        elif Self.MAKES == FM_SQUARED:
            var off = pk_s(score, b[unsafe_offset=item])
            h[unsafe_offset=slot] = pk_m(Float32(0.5), pk_m(off, off))
            f[unsafe_offset=slot] = pk_m(e[unsafe_offset=0], off)
        else:
            var sign = Float32(1) if b[unsafe_offset=item] > Float32(0) else Float32(-1)
            var margin = pk_m(sign, score)
            h[unsafe_offset=slot] = softplus32(-margin)
            f[unsafe_offset=slot] = -pk_m(pk_m(e[unsafe_offset=0], sign), identical_sigmoid(-margin))


@always_inline
def _first_from(p: IPtr, j: Int, row: Int) -> Int:
    """The first entry of feature j in row `row` or a later one: a bisection."""
    var low = ri_from[1](p, j)
    var high = ri_from[1](p, j + 1)
    while low < high:
        var middle = (low + high) // 2
        if ri_at[1](p, middle) < row:
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def _fm_slope[FIELDED: Bool](place: Int, lo: Int, hi: Int, v: Float32, x: FPtr, t: FPtr, slopes: FPtr, p: IPtr, q: IPtr) -> Float32:
    """The gradient in parameter `place` >= 1, whose value is v, of the rows lo .. hi - 1, whose T and slopes lie from the first of them on."""
    var cols = ri(p, RI_COLS)
    var sum = Float32(0)
    if place <= cols:
        var j = place - 1
        for e in range(_first_from(p, j, lo), ri_from[1](p, j + 1)):
            var row = ri_at[1](p, e)
            if row >= hi:
                break
            sum = pk_fma(slopes[unsafe_offset=row - lo], x[unsafe_offset=e], sum)
        return sum
    var rank = ri(p, RI_K)
    var fields = ri(p, RI_A)
    var wide = fields * rank
    var at = place - 1 - cols
    var j = at // wide
    var b = (at - j * wide) // rank
    var s = at - j * wide - b * rank
    var a = _field[FIELDED](q, j)
    var from_t = b * wide + a * rank + s
    for e in range(_first_from(p, j, lo), ri_from[1](p, j + 1)):
        var row = ri_at[1](p, e)
        if row >= hi:
            break
        var by = x[unsafe_offset=e]
        var way = t[unsafe_offset=(row - lo) * fields * wide + from_t]
        if a == b:
            way = pk_s(way, pk_m(by, v))
        sum = pk_fma(pk_m(slopes[unsafe_offset=row - lo], by), way, sum)
    return sum


struct FmStep[FIELDED: Bool](CdeCell):
    """Parameter `item` moved in step k of a fit: a the parameters, b the batch's T, c[0] the sum of its slopes, d side 1's values, e the floats FE_*,
    f the slopes, g and h Adam's moments."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var rows = ri(p, RI_ROWS)
        var batch = ri(p, RI_B)
        var lo = (k % ((rows + batch - 1) // batch)) * batch
        var own = a[unsafe_offset=item]
        var slope = c[unsafe_offset=0]
        var decay = Float32(0)
        if item > 0:
            slope = _fm_slope[Self.FIELDED](item, lo, min(rows, lo + batch), own, d, b, f, p, q)
            decay = e[unsafe_offset=FE_REG_W] if item <= ri(p, RI_COLS) else e[unsafe_offset=FE_REG_V]
        var made = torch_adam_element[False](
            own, slope, g[unsafe_offset=item], h[unsafe_offset=item], False, decay, Float32(1), e[unsafe_offset=FE_BETA1], e[unsafe_offset=FE_C1],
            e[unsafe_offset=FE_BETA2], e[unsafe_offset=FE_C2], e[unsafe_offset=FE_STEPS + 2 * k], e[unsafe_offset=FE_EPS],
            e[unsafe_offset=FE_STEPS + 2 * k + 1])
        a[unsafe_offset=item] = made[0]
        g[unsafe_offset=item] = made[1]
        h[unsafe_offset=item] = made[2]


struct FmGradient[FIELDED: Bool](CdeCell):
    """The gradient in parameter k + `item` (at least 1) at h[item], from the rows' gradients f: a, b, d as in `FmStep`, every row at once."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        h[unsafe_offset=item] = _fm_slope[Self.FIELDED](k + item, 0, ri(p, RI_ROWS), a[unsafe_offset=k + item], d, b, f, p, q)


struct FmRowBack[FIELDED: Bool](CdeCell):
    """The gradient in every number of row `item` of a dense X at h, rows x columns: a the parameters, b the T, d side 0's values, f the rows'
    gradients."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var rank = ri(p, RI_K)
        var fields = ri(p, RI_A)
        var wide = fields * rank
        var cols = ri(p, RI_COLS)
        var t = b.unsafe_offset(item * fields * wide)
        var v = a.unsafe_offset(1 + cols)
        var at = ri_from[0](p, item)
        var last = ri_from[0](p, item + 1)
        for j in range(cols):
            var vj = v.unsafe_offset(j * wide)
            var field = _field[Self.FIELDED](q, j)
            var way = a[unsafe_offset=1 + j]
            for b_ in range(fields):
                for s in range(rank):
                    way = pk_fma(vj[unsafe_offset=b_ * rank + s], t[unsafe_offset=b_ * wide + field * rank + s], way)
            if at < last and ri_at[0](p, at) == j:  # (the number itself; a 0 is not stored)
                way = pk_s(way, pk_m(d[unsafe_offset=at], opt_sum_sq(vj.unsafe_offset(field * rank), rank)))
                at += 1
            h[unsafe_offset=item * cols + j] = pk_m(f[unsafe_offset=item], way)


struct FmLink[LABEL: Bool](CdeCell):
    """Of score `item` at a: the probability of the class 1 at h, or (LABEL) the class at q, 1 where the score is above 0, else -1."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        comptime if Self.LABEL:
            q[unsafe_offset=item] = Int32(1) if a[unsafe_offset=item] > Float32(0) else Int32(-1)
        else:
            h[unsafe_offset=item] = identical_sigmoid(a[unsafe_offset=item])
