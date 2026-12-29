# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE KERNEL BODIES OF TOPK AND LOGSUMEXP (sub-lane session-ops-extra, 2026-11-25).
#
# One `@always_inline` body per code, shared by HostExec and DeviceExec through sequence/dispatch.mojo, so the host
# column and every GPU run the same words. Codes OP_SOX_FIRST..OP_SOX_LAST (6980..6999, the range the session-ops
# brief assigns this sub-lane). The drivers, the tape records and the backward rules are autograd/session_ops_extra.mojo.
# Only what no existing body does is here: the order key of a top-k line and its read-out, and the logsumexp row with
# its VJP. The sort itself is the embedding's bitonic stage (OP_EMB_SORT_STAGE, autograd/embedding_ops.mojo), the
# gather is OP_SCT_KEYS + OP_EMB_GATHER and the gather's backward is OP_EMB_FOLD.
#
# TOPK KEYS. Each line of x (every position of the other axes) is laid out on its own block of Lp words (Lp the power
# of two >= the axis length V), one (key, value) pair a word pair: value = the position j along the axis, key = an
# int32 whose ASCENDING order is the order the top-k wants, so the embedding's ascending (key, value) network sorts it
# and equal keys keep ascending positions: THE LOWEST INDEX WINS A TIE, on every vendor (exact integers, no float
# compare, no atomics). For largest=True the key is ~ord(v), for largest=False ord(v), where ord is the monotone int32
# image of the float (ftz first; -0.0 is +0.0, so the two zeros tie and the lower index wins; every NaN is one value
# larger than +inf, as torch.topk orders it). Padding words (j >= V) take INT32_MAX and a value above every real
# position, so they sort after every real element.
#
# The network's last merge sorts a block ascending when its block number is even and descending when it is odd (the
# bitonic network's direction bit `i & Lp`), so the read-out takes slot r of an even line and slot Lp - 1 - r of an
# odd one; the pairs of every stage stay inside one aligned block (partner distance < merge size <= Lp).
#
# LOGSUMEXP. Row t of a (rows, cols) matrix: m the row maximum and log_total = log(sum exp(x - m)) EXACTLY as
# log-softmax computes them (autograd/ops.mojo op_ag_softmax_fwd; core/lse_line.mojo lse_line_best / lse_line_expsum, the
# fold32 order, the maximum's own 1 left out), result = ftz(m + log1p(rest)): the log-softmax's own max-shift fold, so a row of
# large scores stays finite. SETTLED: a row whose maximum is infinite returns that maximum (+inf, or -inf for a row
# of only -inf) and NaN when the row holds a NaN; its VJP is 0 for every element (the shift is undefined there).
# THE VJP is the row's softmax times the upstream word, from the forward's own m and shifted sum (kept per row when
# the op records): g * exp(x - m) / total, never exp(x - result), whose shift is rounded at the scores' magnitude.
from std.memory import bitcast
from std.sys import is_defined
from sequence.ops import FP, Args, ld, st, sub, mul
from checks.numerics import ftz, identical_mul, identical_div
from core.lse_line import (
    lse_exp, lse_div, lse_finish_rest, lse_line_best, lse_line_expsum, lse_load, lse_rest_at, lse_settle_nan,
    lse_settle_value, lse_total,
)

comptime OP_SOX_TOPK_PACK = 6980
comptime OP_SOX_TOPK_OUT = 6981
comptime OP_SOX_LSE = 6982
comptime OP_SOX_LSE_VJP = 6983
#: -D MOJOLEARN_AG_FAST_LSE_ROW_CELL (default off, no A/B yet: docs/plans/OPEN_WORK_0.9.2.md section G): the OP_SOX_LSE launch of a
#: logsumexp function's gradient (i3 = 1, autograd/row_adjoint.mojo) folds a line of 32 values or more on a cell of 32 lanes
#: (sequence/coop.mojo `coop_row_lse`, the same words). Off: one thread a line, the launch the session's forward makes.
comptime SOX_LSE_CELL = is_defined["MOJOLEARN_AG_FAST_LSE_ROW_CELL"]()
# 2026-12-16: the class losses' target words (ignore_index; autograd/session_loss_options.mojo)
comptime OP_SOX_IDS_KEEP = 6984
comptime OP_SOX_ONE_HOT_IGNORE = 6985
comptime OP_SOX_CODES_IDS = 6986
# 2026-12-16: the separable resampling weights of interpolate's modes without a kernel of their own
# (autograd/session_resample.mojo): one code per filter (the filter a compile-time parameter, never a run-time switch)
comptime OP_SOX_RS_LINEAR = 6987
comptime OP_SOX_RS_LINEAR_AA = 6988
comptime OP_SOX_RS_CUBIC = 6989
comptime OP_SOX_RS_CUBIC_AA = 6990
comptime OP_SOX_RS_NEAREST_EXACT = 6991
comptime OP_SOX_RS_AREA = 6992
# lane w1088: the bag of each position of an embedding_bag (autograd/session_ops_extra.mojo sox_bag_ids)
comptime OP_SOX_BAG_IDS = 6993
comptime OP_SOX_BAG_CHECK = 6994
comptime OP_SOX_FIRST = 6980
comptime OP_SOX_LAST = 6999

comptime _SOX_I32_MAX = 2147483647
comptime _SOX_I32_MIN = -2147483648


@always_inline
def _sox_ld_i(p: FP, i: Int) -> Int:
    """The int32 held as bits in word i of p."""
    return Int(bitcast[DType.int32](p.unsafe_load(i)))


@always_inline
def _sox_st_i(p: FP, i: Int, v: Int):
    """Word i of p holds int32 v as its bit pattern."""
    p.unsafe_store(i, bitcast[DType.float32](Int32(v)))


@always_inline
def _sox_infinite(v: Float32) -> Bool:
    """True for +inf and -inf (inf - inf is NaN; a finite v gives 0; a NaN is not infinite)."""
    return v == v and not (v - v == Float32(0.0))


@always_inline
def sox_order_key(v: Float32, largest: Bool) -> Int:
    """The int32 sort key of value v: ascending keys are descending values for `largest`, ascending values
    otherwise. v is flushed first; -0.0 and +0.0 are one key; every NaN is one key above +inf (first for
    `largest`, last otherwise, before the padding)."""
    var w = ftz(v)
    if w != w:
        return _SOX_I32_MIN if largest else _SOX_I32_MAX
    if w == Float32(0.0):
        w = Float32(0.0)
    var s = bitcast[DType.int32](w)
    var o = s if Bool(s >= Int32(0)) else s ^ Int32(0x7FFFFFFF)
    return Int(~o) if largest else Int(o)


@always_inline
def op_sox_topk_pack(t: Int, a: Args):
    """Word t of the padded line layout: line l = t // Lp, slot j = t % Lp; x seen as (O, V, I), line l = o I + i.
    keys[t] = the order key of x[(o V + j) I + i] for j < V, else INT32_MAX; values[t] = j. p0 x, p1 keys (int32
    words), p2 values (int32 words); i0 V, i1 I, i2 Lp, i3 1 for largest."""
    var lp = a.i2
    var line = t // lp
    var j = t - line * lp
    var key = _SOX_I32_MAX
    if j < a.i0:
        var inner = a.i1
        var o = line // inner
        var i = line - o * inner
        key = sox_order_key(a.p0.unsafe_load((o * a.i0 + j) * inner + i), a.i3 != 0)
    _sox_st_i(a.p1, t, key)
    _sox_st_i(a.p2, t, j)


@always_inline
def op_sox_topk_out(t: Int, a: Args):
    """Output word t = (o, r, i) of the (O, k, I) indices: the position of rank r of line o I + i, read from the
    sorted values (slot r of an even line, Lp - 1 - r of an odd one: the network's direction bit). p0 the sorted
    values, p1 the indices (int32 words); i0 k, i1 I, i2 Lp."""
    var inner = a.i1
    var ki = a.i0 * inner
    var o = t // ki
    var rem = t - o * ki
    var r = rem // inner
    var i = rem - r * inner
    var line = o * inner + i
    var slot = r if (line & 1) == 0 else a.i2 - 1 - r
    _sox_st_i(a.p1, t, _sox_ld_i(a.p0, line * a.i2 + slot))


# TOMBSTONE-NOTE (lane w530-t5, 2026-12-20): sox_lse_max, sox_lse_settled and sox_lse_total are gone: the row is
# core/lse_line.mojo's line (stride 1), the one body the public special.logsumexp shares (lse_line_max,
# lse_settle_nan / lse_settle_value, lse_line_expsum, lse_finish_rest). The FAST build's hardware-max scan and serial sum
# (the `not ROW_COOP` branches) take the identical route's statements too: bits change in `fast` only.
# Code recoverable at 5027208c0e.


@always_inline
def op_sox_lse(t: Int, a: Args):
    """Row t: out[t] = logsumexp of x's row t. p0 x (rows, cols), p1 out (rows); i0 cols. i2 1 when the row's
    backward is wanted: p2[t] takes the row maximum m and p3[t] the shifted sum, or +0.0 for a settled row (the VJP's
    "no gradient" mark; a real sum is at least 1). p2 and p3 are unbound when i2 is 0."""
    var base = t * a.i0
    var best = lse_line_best(a.p0, base, 1, a.i0)
    var m = lse_load(a.p0, base, 1, best)
    var total = Float32(0.0)
    var result: Float32
    if _sox_infinite(m):
        var first = lse_settle_nan[False](a.p0, a.p0, base, 1, a.i0)
        var word = ld(a.p0, base + first) if first >= 0 else Float32(0.0)
        result = lse_settle_value(m, word, first >= 0, 1)[0]
    else:
        var at = lse_rest_at(m, best)
        var rest = lse_line_expsum(a.p0, base, 1, a.i0, m, at)
        total = lse_total(rest, at)
        result = lse_finish_rest(m, rest, at)
    st(a.p1, t, result)
    if a.i2 != 0:
        st(a.p2, t, m)
        st(a.p3, t, total)


@always_inline
def op_sox_lse_vjp(t: Int, a: Args):
    """Element t = (r, c): dx = g[r] * exp(x - m[r]) / total[r], the forward's own shifted exponential over its
    own sum, so the row's gradients are the softmax of the row and add up to g[r] whatever the size of the scores.
    (exp(x - out[r]) is NOT used: out = m + log(total) is rounded at the scores' magnitude, and for scores near
    1e8 that rounding is larger than log(total) itself, which turned [0.5, 0.5] into [1, 1].) 0 when total[r] is
    not a positive number: a settled row, or a row holding a NaN. p0 x (rows, cols), p1 total (rows), p2 the
    upstream gradient (rows), p3 dx (rows, cols), p4 m (rows); i0 cols. Every word written once."""
    var r = t // a.i0
    var total = ld(a.p1, r)
    if not (total > Float32(0.0)):
        st(a.p3, t, Float32(0.0))
        return
    st(a.p3, t, mul(ld(a.p2, r), lse_div(lse_exp(ld(a.p0, t), ld(a.p4, r)), total)))


# ---------------------------------------------------------------- class targets with ignore_index (2026-12-16)
# The class losses' targets (autograd/session_loss_options.mojo): torch's ignore_index, class weights and label
# smoothing. One thread a word; nothing is read outside the ids buffer's n words.
@always_inline
def op_sox_ids_keep(t: Int, a: Args):
    """OP_SOX_IDS_KEEP: p1[t] = 0 where the id p0[t] is the ignored id i2, else the id (int32 words): the words
    the embedding's first-bad search admits, so only an id that is neither a class nor ignored is refused."""
    var id = _sox_ld_i(a.p0, t)
    _sox_st_i(a.p1, t, 0 if id == a.i2 else id)


@always_inline
def op_sox_one_hot_ignore(t: Int, a: Args):
    """OP_SOX_ONE_HOT_IGNORE: p1 (n, i0) = the one-hot rows of the int32 ids p0, a row of zeros where the id is the
    ignored id i2 or no class in [0, i0) (nothing is read for it). With i3 = 1 (a session's call) an id that is
    neither a class nor i2 sets the session's code flag p3[0] = 1 (from its row's first thread; every such row
    stores the same 1), read with the session's next read-back (autograd/ops_api.mojo, the deferred code check)."""
    var r = t // a.i0
    var c = t - r * a.i0
    var id = _sox_ld_i(a.p0, r)
    a.p1.unsafe_store(t, Float32(1.0) if (id == c and id != a.i2) else Float32(0.0))
    if c == 0 and a.i3 != 0 and (id < 0 or id >= a.i0) and id != a.i2:
        a.p3.unsafe_store(0, Float32(1))


@always_inline
def op_sox_codes_ids(t: Int, a: Args):
    """OP_SOX_CODES_IDS: p1[t] = the class code p0[t] (a float value) as an int32 word: a whole number in the int32
    range as itself, anything else (a fraction, an infinity, a NaN) as INT32_MIN, which no class is (the search
    then refuses it, naming the float value)."""
    var v = a.p0.unsafe_load(t)
    var id = _SOX_I32_MIN
    if v >= Float32(-2147483648.0) and v < Float32(2147483648.0):
        var w = Int(v)
        if Float32(w) == v:
            id = w
    _sox_st_i(a.p1, t, id)


# ---------------------------------------------------------------- the bags of embedding_bag (lane w1088)
@always_inline
def op_sox_bag_ids(t: Int, a: Args):
    """OP_SOX_BAG_IDS: p1[t] = the bag of position t, or i0 (one past the last bag) where t is in none: its id p0[t] is
    the padding row i1 (-1: none), or it lies at or after the end i3. i2 > 0: bags of i2 positions each. i2 0: the bag is
    the last of the i0 ascending offsets p2 that is at most t (of equal offsets the earlier bags are empty), found by
    bisection."""
    var bag = a.i0
    if t < a.i3 and _sox_ld_i(a.p0, t) != a.i1:
        if a.i2 > 0:
            bag = t // a.i2
        else:
            var lo = 0
            var hi = a.i0
            while hi - lo > 1:  # p2[lo] <= t, and p2[hi] > t or hi is the end: at most 31 halvings
                var mid = (lo + hi) // 2
                if _sox_ld_i(a.p2, mid) <= t:
                    lo = mid
                else:
                    hi = mid
            bag = lo
    _sox_st_i(a.p1, t, bag)


@always_inline
def op_sox_bag_check(k: Int, a: Args):
    """OP_SOX_BAG_CHECK: offset k of the i0 offsets p0 against torch's rule: p1[0] = 1 when the first is not 0, p1[1] = 1
    when one is smaller than the one before it, p1[2] = 1 when the last is past the i1 positions, p1[3] = the last offset
    (every thread that writes a word writes the same value)."""
    var v = _sox_ld_i(a.p0, k)
    if k == 0:
        if v != 0:
            _sox_st_i(a.p1, 0, 1)
    elif v < _sox_ld_i(a.p0, k - 1):
        _sox_st_i(a.p1, 1, 1)
    if k == a.i0 - 1:
        if v > a.i1:
            _sox_st_i(a.p1, 2, 1)
        _sox_st_i(a.p1, 3, v)


# ---------------------------------------------------------------- resampling weights (2026-12-16)
# One thread an output index o: row o of W (OUT x IN, p0) is zeroed, then the filter's weights of the input
# indices o reads are added (a clamped index can be met twice: its weights add, as torch's clamped reads sum).
# i0 IN, i1 OUT, i2 align_corners, f0 the axis's scale (torch's area_pixel_compute_scale, nearest-exact's
# compute_scales_value), rounded to float32 once on the host. torch's formulas (aten UpSample.h, UpSampleKernel.cpp).
comptime _RS_CUBIC_A = Float32(-0.75)      # torch's bicubic convolution
comptime _RS_CUBIC_AA_A = Float32(-0.5)    # torch's antialiased bicubic filter


@always_inline
def _rs_floor(x: Float32) -> Int:
    var f = Int(x)
    if Float32(f) > x:
        f -= 1
    return f


@always_inline
def _rs_add(a: Args, o: Int, i: Int, w: Float32):
    var at = o * a.i0 + i
    a.p0.unsafe_store(at, ftz(a.p0.unsafe_load(at) + w))


@always_inline
def _m(x: Float32, y: Float32) -> Float32:
    """x * y, never fused with a neighbouring add (identical_mul: the same word on every vendor)."""
    return ftz(identical_mul(x, y))


@always_inline
def _rs_cc1(x: Float32) -> Float32:
    """torch's cubic_convolution1: ((A + 2) x - (A + 3)) x x + 1."""
    return ftz(_m(_m(ftz(_m(_RS_CUBIC_A + 2, x) - (_RS_CUBIC_A + 3)), x), x) + 1)


@always_inline
def _rs_cc2(x: Float32) -> Float32:
    """torch's cubic_convolution2: ((A x - 5 A) x + 8 A) x - 4 A."""
    var t = ftz(_m(_RS_CUBIC_A, x) - _m(Float32(5), _RS_CUBIC_A))
    t = ftz(_m(t, x) + _m(Float32(8), _RS_CUBIC_A))
    return ftz(_m(t, x) - _m(Float32(4), _RS_CUBIC_A))


@always_inline
def _rs_filter[CUBIC: Bool](x0: Float32) -> Float32:
    """torch's antialias filters: the triangle (bilinear) or the cubic with a = -0.5 (bicubic)."""
    var x = x0 if x0 >= 0 else -x0
    comptime if CUBIC:
        if x < 1:
            return ftz(_m(_m(ftz(_m(_RS_CUBIC_AA_A + 2, x) - (_RS_CUBIC_AA_A + 3)), x), x) + 1)
        if x < 2:
            var t = ftz(_m(ftz(x - 5), x) + 8)
            return _m(ftz(_m(t, x) - 4), _RS_CUBIC_AA_A)
        return Float32(0)
    else:
        return ftz(Float32(1) - x) if x < 1 else Float32(0)


@always_inline
def _rs_source(o: Int, scale: Float32, align: Bool) -> Float32:
    """torch's area_pixel_compute_source_index before its clamp: scale o, or scale (o + 0.5) - 0.5."""
    if align:
        return _m(scale, Float32(o))
    return ftz(_m(scale, ftz(Float32(o) + Float32(0.5))) - Float32(0.5))


@always_inline
def op_sox_resample_weights[KIND: Int](o: Int, a: Args):
    """Row o of the OUT x IN weights of filter KIND (the module's header above)."""
    var IN = a.i0
    var OUT = a.i1
    var align = a.i2 != 0
    var scale = a.f0
    for i in range(IN):
        a.p0.unsafe_store(o * IN + i, Float32(0))
    comptime if KIND == OP_SOX_RS_LINEAR:
        var src = _rs_source(o, scale, align)
        if src < 0:
            src = Float32(0)
        var i0 = min(Int(src), IN - 1)
        var i1 = i0 + 1 if i0 < IN - 1 else i0
        var l1 = ftz(src - Float32(i0))
        _rs_add(a, o, i0, ftz(Float32(1) - l1))
        _rs_add(a, o, i1, l1)
    elif KIND == OP_SOX_RS_CUBIC:
        var src = _rs_source(o, scale, align)
        var base = _rs_floor(src)
        var t = ftz(src - Float32(base))
        _rs_add(a, o, min(max(base - 1, 0), IN - 1), _rs_cc2(ftz(t + 1)))
        _rs_add(a, o, min(max(base, 0), IN - 1), _rs_cc1(t))
        _rs_add(a, o, min(max(base + 1, 0), IN - 1), _rs_cc1(ftz(Float32(1) - t)))
        _rs_add(a, o, min(max(base + 2, 0), IN - 1), _rs_cc2(ftz(Float32(2) - t)))
    elif KIND == OP_SOX_RS_LINEAR_AA or KIND == OP_SOX_RS_CUBIC_AA:
        comptime cubic = KIND == OP_SOX_RS_CUBIC_AA
        var half = Float32(2) if cubic else Float32(1)   # interp_size / 2
        var support = _m(half, scale) if scale >= 1 else half
        var invscale = ftz(identical_div(Float32(1), scale)) if scale >= 1 else Float32(1)
        var center = _m(scale, ftz(Float32(o) + Float32(0.5)))
        var xmin = max(Int(ftz(ftz(center - support) + Float32(0.5))), 0)
        var xmax = min(Int(ftz(ftz(center + support) + Float32(0.5))), IN)
        var total = Float32(0)
        for j in range(xmin, xmax):
            total = ftz(total + _rs_filter[cubic](_m(ftz(ftz(Float32(j) - center) + Float32(0.5)), invscale)))
        for j in range(xmin, xmax):
            var w = _rs_filter[cubic](_m(ftz(ftz(Float32(j) - center) + Float32(0.5)), invscale))
            _rs_add(a, o, j, ftz(identical_div(w, total)) if total != 0 else Float32(0))
    elif KIND == OP_SOX_RS_NEAREST_EXACT:
        var src = min(_rs_floor(_m(ftz(Float32(o) + Float32(0.5)), scale)), IN - 1)
        _rs_add(a, o, max(src, 0), Float32(1))
    elif KIND == OP_SOX_RS_AREA:
        var start = (o * IN) // OUT
        var end = ((o + 1) * IN + OUT - 1) // OUT
        var w = ftz(identical_div(Float32(1), Float32(end - start)))
        for j in range(start, end):
            _rs_add(a, o, j, w)


@always_inline
def apply_session_ops_extra[OP: Int](t: Int, a: Args):
    comptime if OP >= OP_SOX_RS_LINEAR and OP <= OP_SOX_RS_AREA:
        op_sox_resample_weights[OP](t, a)
    elif OP == OP_SOX_IDS_KEEP:
        op_sox_ids_keep(t, a)
    elif OP == OP_SOX_ONE_HOT_IGNORE:
        op_sox_one_hot_ignore(t, a)
    elif OP == OP_SOX_CODES_IDS:
        op_sox_codes_ids(t, a)
    elif OP == OP_SOX_BAG_IDS:
        op_sox_bag_ids(t, a)
    elif OP == OP_SOX_BAG_CHECK:
        op_sox_bag_check(t, a)
    elif OP == OP_SOX_TOPK_PACK:
        op_sox_topk_pack(t, a)
    elif OP == OP_SOX_TOPK_OUT:
        op_sox_topk_out(t, a)
    elif OP == OP_SOX_LSE:
        op_sox_lse(t, a)
    elif OP == OP_SOX_LSE_VJP:
        op_sox_lse_vjp(t, a)
