# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU-safe half of `gbdt/grid_creator/border_types.mojo` (lane
rehearsal-suite-green, 2026-10-08): the six border types' tables and
per-column functions, moved verbatim so the host oracle imports no `std.gpu`
module. The device file imports every name back.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu

from checks.numerics import ftz, pinned_mul_f32, portable_divf
from core.soft_f64 import (
    sf64_add,
    sf64_from_int,
    sf64_gt,
    sf64_lt,
    sf64_mul,
    sf64_neg,
)
from gbdt.grid_creator.binarization import (
    BORDER_TYPE_GREEDY_LOG_SUM,
    BORDER_TYPE_GREEDY_MIN_ENTROPY,
    BORDER_TYPE_MAX_LOG_SUM,
    BORDER_TYPE_MEDIAN,
    BORDER_TYPE_MIN_ENTROPY,
    BORDER_TYPE_UNIFORM,
    BORDER_TYPE_UNIFORM_AND_QUANTILES,
    BORDER_TYPES_SABOTAGE,
)
from gbdt.grid_creator.gls_borders_cells import (
    border_key,
    gls_column,
    gls_log_table_entry,
    key_value,
)

comptime BT_EPS12 = UInt64(0x3D719799812DEA11)  # 1e-12, their `Eps`

#: Lane perf-trees-misc (2026-11-05): the exact dynamic program's double
#: adds and compares run on the hardware binary64 unit wherever there is one
#: (NVIDIA, AMD, the host), soft binary64 only on the Apple GPU. The soft
#: operations are SoftFloat's correctly rounded IEEE add and the IEEE
#: ordered compare (+0 == -0; no NaN reaches the DP: every operand is a
#: finite table entry or a sum of them, and no sum comes near the subnormal
#: range), so every word is the one the soft path returned and the columns
#: keep their bits; the DP no longer spends a few hundred integer
#: instructions per add on the devices that have the unit.
# TOMBSTONE: MOJOLEARN_GBDT_BT_HW_F64_OFF (DELETE-OLD-PATH, soft binary64 DP everywhere, EXP:2272 CANDIDATE, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 533f4a23f1.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_BT_HW_F64_OFF.patch; record in docs/TOMBSTONES.md.


@always_inline
def _dp_add(a: UInt64, b: UInt64) -> UInt64:
    """`sf64_add`, on the binary64 unit where there is one."""
    comptime if not is_apple_gpu():
        return bitcast[DType.uint64](bitcast[DType.float64](a) + bitcast[DType.float64](b))
    else:
        return sf64_add(a, b)


@always_inline
def _dp_lt(a: UInt64, b: UInt64) -> Bool:
    """`sf64_lt` (non-NaN operands), on the binary64 unit where there is one."""
    comptime if not is_apple_gpu():
        return bitcast[DType.float64](a) < bitcast[DType.float64](b)
    else:
        return sf64_lt(a, b)


@always_inline
def _dp_gt(a: UInt64, b: UInt64) -> Bool:
    return _dp_lt(b, a)


# ---- the tables ---------------------------------------------------------------


@always_inline
def border_table_entry(w: Int, border_type: Int) -> UInt64:
    """Entry `w` of the type's table, soft binary64:
    GreedyLogSum `log(w + 1e-8)` (the score `-Penalty<MaxSumLog>`),
    GreedyMinEntropy `-(w * log(w + 1e-8))` (the score `-Penalty<MinEntropy>`),
    MaxLogSum `-log(w + 1e-8)` (`Penalty<MaxSumLog>`),
    MinEntropy `w * log(w + 1e-8)` (`Penalty<MinEntropy>`, the product
    unfused as `_penalty_min_entropy`'s `@no_inline` keeps it). The other
    types read no table (0)."""
    var lg = gls_log_table_entry(w)
    if border_type == BORDER_TYPE_GREEDY_LOG_SUM:
        return lg
    if border_type == BORDER_TYPE_MAX_LOG_SUM:
        return sf64_neg(lg)
    if border_type == BORDER_TYPE_MIN_ENTROPY:
        return sf64_mul(sf64_from_int(w), lg)
    if border_type == BORDER_TYPE_GREEDY_MIN_ENTROPY:
        return sf64_neg(sf64_mul(sf64_from_int(w), lg))
    return UInt64(0)


# ---- SetQuantization ------------------------------------------------------------


def finish_borders(dst: MutPointer[Float32, MutAnyOrigin], count: Int) -> Int:
    """`select_borders`' tail: -0.0 as +0.0, ascending (insertion by the
    twiddled key, which is float order once no -0.0 is left), duplicates
    merged, then the sabotage arm."""
    for i in range(count):
        if dst[unsafe_offset=i] == Float32(0.0):
            dst[unsafe_offset=i] = Float32(0.0)
    for i in range(1, count):
        var v = dst[unsafe_offset=i]
        var kv = border_key(v)
        var j = i
        while j > 0 and border_key(dst[unsafe_offset=j - 1]) > kv:
            dst[unsafe_offset=j] = dst[unsafe_offset=j - 1]
            j -= 1
        dst[unsafe_offset=j] = v
    var w = 0
    for i in range(count):
        if i == 0 or dst[unsafe_offset=i] != dst[unsafe_offset=w - 1]:
            dst[unsafe_offset=w] = dst[unsafe_offset=i]
            w += 1
    comptime if BORDER_TYPES_SABOTAGE:
        if w > 0:
            var mid = w // 2
            for i in range(mid, w - 1):
                dst[unsafe_offset=i] = dst[unsafe_offset=i + 1]
            w -= 1
    return w


# ---- Median, Uniform, UniformAndQuantiles ----------------------------------------


@always_inline
def _lower_bound(keys: MutPointer[UInt32, MutAnyOrigin], n: Int, value: Float32) -> Int:
    """`LowerBound` by float compare over the sorted keys (-0.0 and +0.0
    sit together, so `v < value` holds on a prefix)."""
    var lo = 0
    var hi = n
    while lo < hi:
        var m = lo + (hi - lo) // 2
        if key_value(keys[unsafe_offset=m]) < value:
            lo = m + 1
        else:
            hi = m
    return lo


def _regular_border(keys: MutPointer[UInt32, MutAnyOrigin], n: Int, border: Float32) -> Float32:
    """`binarization._regular_border` over the sorted keys, products pinned."""
    var lb = _lower_bound(keys, n, border)
    if lb == n:
        var back = key_value(keys[unsafe_offset=n - 1])
        return max(ftz(pinned_mul_f32(Float32(2.0), back)), ftz(back + Float32(1.0)))
    if lb == 0:
        var front = key_value(keys[unsafe_offset=0])
        return min(ftz(pinned_mul_f32(Float32(0.5), front)), ftz(pinned_mul_f32(Float32(2.0), front)))
    var a = key_value(keys[unsafe_offset=lb])
    var b = key_value(keys[unsafe_offset=lb - 1])
    var res = ftz(pinned_mul_f32(ftz(a + b), Float32(0.5)))
    if res == a:
        res = b
    return res


def _median_borders(
    keys: MutPointer[UInt32, MutAnyOrigin], n: Int, count: Int,
    dst: MutPointer[Float32, MutAnyOrigin], start: Int,
) -> Int:
    """`binarization._median_borders`; returns the new fill of `dst`."""
    var w = start
    if n == 0:
        return w
    var first = key_value(keys[unsafe_offset=0])
    if first == key_value(keys[unsafe_offset=n - 1]):
        return w
    for i in range(count):
        var i1 = (i + 1) * n // (count + 1)
        if i1 > n - 1:
            i1 = n - 1
        var val1 = key_value(keys[unsafe_offset=i1])
        if val1 != first:
            dst[unsafe_offset=w] = _regular_border(keys, n, val1)
            w += 1
    return w


@always_inline
def _uniform_value(min_value: Float32, max_value: Float32, i: Int, parts: Int) -> Float32:
    """`binarization._uniform_value`: float32, one rounding per operation,
    each flushed; the product pinned, the division `portable_divf`."""
    var span = ftz(max_value - min_value)
    var scaled = ftz(pinned_mul_f32(Float32(i + 1), span))
    var step = portable_divf(scaled, Float32(parts))
    return ftz(min_value + step)


def simple_column(
    keys: MutPointer[UInt32, MutAnyOrigin], n: Int, max_borders: Int, border_type: Int,
    dst: MutPointer[Float32, MutAnyOrigin],
) -> Int:
    """Median, Uniform or UniformAndQuantiles over `n` sorted NaN-free keys
    (`select_borders`' three arms), then `finish_borders`."""
    if n == 0 or max_borders <= 0:
        return 0
    var lo = key_value(keys[unsafe_offset=0])
    var hi = key_value(keys[unsafe_offset=n - 1])
    var w = 0
    if border_type == BORDER_TYPE_MEDIAN:
        w = _median_borders(keys, n, max_borders, dst, 0)
    elif border_type == BORDER_TYPE_UNIFORM:
        if lo == hi:
            return 0
        for i in range(max_borders):
            dst[unsafe_offset=w] = _uniform_value(lo, hi, i, max_borders + 1)
            w += 1
    else:
        if lo == hi:
            return 0
        var half = max_borders // 2
        w = _median_borders(keys, n, max_borders - half, dst, 0)
        for i in range(half):
            dst[unsafe_offset=w] = _regular_border(keys, n, _uniform_value(lo, hi, i, half + 1))
            w += 1
    return finish_borders(dst, w)


# ---- MaxLogSum, MinEntropy: the exact dynamic program ------------------------------


@always_inline
def _pen(
    tab: MutPointer[UInt64, MutAnyOrigin], sw: MutPointer[Int32, MutAnyOrigin], a: Int, b: Int
) -> UInt64:
    """`Penalty(sweights[a] - sweights[b])`: the counts are integers."""
    return tab[unsafe_offset=Int(sw[unsafe_offset=a]) - Int(sw[unsafe_offset=b])]


def exact_column(
    keys: MutPointer[UInt32, MutAnyOrigin],
    n: Int,
    max_borders: Int,
    tab: MutPointer[UInt64, MutAnyOrigin],
    f64s: MutPointer[UInt64, MutAnyOrigin],
    i32s: MutPointer[Int32, MutAnyOrigin],
    uniq: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
) -> Int:
    """`binarization._exact_best_split` (their `TExactBinarizer`, mode
    E_RLM2, `flush=True`) over `n` sorted NaN-free keys, in soft binary64.
    Scratch: `f64s` holds 4 * n words (current error, previous error, e1,
    e2), `i32s` holds 3 * n + max(0, max_borders - 1) * n + max_borders
    (sweights, bs1, bs2, best solutions, thresholds), `uniq` n floats."""
    if n == 0 or max_borders <= 0:
        return 0
    # their unique values plus per-value weights, as running counts
    var sw = i32s
    var wsize = 0
    for i in range(n):
        var v = key_value(keys[unsafe_offset=i])
        if i > 0 and v == key_value(keys[unsafe_offset=i - 1]):
            sw[unsafe_offset=wsize - 1] = sw[unsafe_offset=wsize - 1] + 1
        else:
            uniq[unsafe_offset=wsize] = v
            var run = Int32(1)
            if wsize > 0:
                run = sw[unsafe_offset=wsize - 1] + 1
            sw[unsafe_offset=wsize] = run
            wsize += 1
    var bins = max_borders + 1
    var thr = i32s.unsafe_offset(3 * n).unsafe_offset(max(0, max_borders - 1) * n)
    if wsize <= bins:
        for i in range(wsize - 1):
            thr[unsafe_offset=i] = Int32(i)
        for i in range(wsize - 1, bins - 1):
            thr[unsafe_offset=i] = Int32(wsize - 1)
        return _thresholds_to_borders(thr, bins - 1, uniq, wsize, dst)

    var dsize = wsize - bins + 1
    # `prev` holds the previous layer's errors and `e1` this layer's: every
    # `e1[k]` is final once reconciliation passes `k` (later `k` only touch
    # higher indices), so their `cur[k] = e1[k]` followed by the next
    # layer's `prev[i] = cur[i]` is the two pointers swapped at the end of
    # the layer (lane perf-trees-misc, 2026-11-05: two O(dsize) serial
    # copies per layer gone, the same values read). Plane `f64s + n` is
    # unused.
    var prev = f64s
    var e1 = f64s.unsafe_offset(2 * n)
    var e2 = f64s.unsafe_offset(3 * n)
    var bs1 = i32s.unsafe_offset(n)
    var bs2 = i32s.unsafe_offset(2 * n)
    var best = i32s.unsafe_offset(3 * n)
    for i in range(dsize):
        prev[unsafe_offset=i] = tab[unsafe_offset=Int(sw[unsafe_offset=i])]
        bs1[unsafe_offset=i] = 0
        bs2[unsafe_offset=i] = 0
        e1[unsafe_offset=i] = UInt64(0)
        e2[unsafe_offset=i] = UInt64(0)

    for l in range(bins - 2):
        # their "First forward loop"
        var fi = 0
        for j in range(dsize):
            var best_error = _dp_add(prev[unsafe_offset=fi], _pen(tab, sw, l + j + 1, l + fi))
            fi += 1
            while fi <= j:
                var new_error = _dp_add(prev[unsafe_offset=fi], _pen(tab, sw, l + j + 1, l + fi))
                if _dp_gt(new_error, _dp_add(best_error, BT_EPS12)):
                    break
                best_error = new_error
                fi += 1
            fi -= 1
            bs1[unsafe_offset=j] = Int32(fi)
            e1[unsafe_offset=j] = best_error

        # their "First inverted loop"
        var vi = 0
        for j in range(dsize):
            if j > vi:
                vi = j
            var maxi = dsize - Int(bs1[unsafe_offset=dsize - j - 1]) - 1
            if vi + 1 >= maxi:
                bs2[unsafe_offset=dsize - j - 1] = bs1[unsafe_offset=dsize - j - 1]
                e2[unsafe_offset=dsize - j - 1] = e1[unsafe_offset=dsize - j - 1]
                vi = maxi
                continue
            var best_error = e1[unsafe_offset=dsize - j - 1]
            while vi + 1 < maxi:
                var new_error = _dp_add(
                    prev[unsafe_offset=dsize - vi - 1], _pen(tab, sw, l + dsize - j, l + dsize - vi - 1)
                )
                if _dp_lt(_dp_add(new_error, BT_EPS12), best_error):
                    best_error = new_error
                    break
                vi += 1
            if vi + 1 >= maxi:
                vi = maxi
            else:
                vi += 1
                while vi + 1 < maxi:
                    var new_error = _dp_add(
                        prev[unsafe_offset=dsize - vi - 1], _pen(tab, sw, l + dsize - j, l + dsize - vi - 1)
                    )
                    if _dp_gt(new_error, _dp_add(best_error, BT_EPS12)):
                        break
                    best_error = new_error
                    vi += 1
                vi -= 1
            bs2[unsafe_offset=dsize - j - 1] = Int32(dsize - vi - 1)
            e2[unsafe_offset=dsize - j - 1] = best_error

        # their reconciliation: rebuild until the two bounds meet
        for k in range(dsize):
            while Int(bs1[unsafe_offset=k]) + 1 < Int(bs2[unsafe_offset=k]):
                var maxj = dsize

                # "Forward loop"
                var ri = Int(bs1[unsafe_offset=k]) + 2
                var j = k
                while j < maxj:
                    if ri <= Int(bs1[unsafe_offset=j]):
                        maxj = j
                        break
                    var maxi = Int(bs2[unsafe_offset=j])
                    if ri + 1 >= maxi:
                        ri = maxi
                        bs1[unsafe_offset=j] = Int32(ri)
                        e1[unsafe_offset=j] = e2[unsafe_offset=j]
                        j += 1
                        continue
                    var best_error = e2[unsafe_offset=j]
                    while ri + 1 < maxi:
                        var new_error = _dp_add(prev[unsafe_offset=ri], _pen(tab, sw, l + j + 1, l + ri))
                        if _dp_lt(_dp_add(new_error, BT_EPS12), best_error):
                            best_error = new_error
                            break
                        ri += 1
                    if ri + 1 >= maxi:
                        ri = maxi
                    else:
                        ri += 1
                        while ri + 1 < maxi:
                            var new_error = _dp_add(prev[unsafe_offset=ri], _pen(tab, sw, l + j + 1, l + ri))
                            if _dp_gt(new_error, _dp_add(best_error, BT_EPS12)):
                                break
                            best_error = new_error
                            ri += 1
                        ri -= 1
                    bs1[unsafe_offset=j] = Int32(ri)
                    e1[unsafe_offset=j] = best_error
                    j += 1

                # "Inverted loop"
                var j1 = dsize - maxj
                var j2 = dsize - k
                var qi = dsize - Int(bs2[unsafe_offset=dsize - j1 - 1]) - 1 + 2
                var jj = j1
                while jj < j2:
                    var maxi = dsize - Int(bs1[unsafe_offset=dsize - jj - 1]) - 1
                    if qi + 1 >= maxi:
                        bs2[unsafe_offset=dsize - jj - 1] = bs1[unsafe_offset=dsize - jj - 1]
                        e2[unsafe_offset=dsize - jj - 1] = e1[unsafe_offset=dsize - jj - 1]
                        qi = maxi
                        jj += 1
                        continue
                    var best_error = e1[unsafe_offset=dsize - jj - 1]
                    while qi + 1 < maxi:
                        var new_error = _dp_add(
                            prev[unsafe_offset=dsize - qi - 1], _pen(tab, sw, l + dsize - jj, l + dsize - qi - 1)
                        )
                        if _dp_lt(_dp_add(new_error, BT_EPS12), best_error):
                            best_error = new_error
                            break
                        qi += 1
                    if qi + 1 >= maxi:
                        qi = maxi
                    else:
                        qi += 1
                        while qi + 1 < maxi:
                            var new_error = _dp_add(
                                prev[unsafe_offset=dsize - qi - 1], _pen(tab, sw, l + dsize - jj, l + dsize - qi - 1)
                            )
                            if _dp_gt(new_error, _dp_add(best_error, BT_EPS12)):
                                break
                            best_error = new_error
                            qi += 1
                        qi -= 1
                    bs2[unsafe_offset=dsize - jj - 1] = Int32(dsize - qi - 1)
                    e2[unsafe_offset=dsize - jj - 1] = best_error
                    jj += 1

            # "Everything is fine now!" (their `cur[k] = e1[k]`: the swap below)
            best[unsafe_offset=l * dsize + k] = bs1[unsafe_offset=k]
        var done = e1
        e1 = prev
        prev = done

    # their "Last match": `<`, the FIRST index wins a tie
    var l_last = bins - 2
    var j_last = dsize - 1
    var best_index = 0
    var best_error = _dp_add(prev[unsafe_offset=0], _pen(tab, sw, l_last + j_last + 1, l_last))
    for i in range(1, j_last + 1):
        var new_error = _dp_add(prev[unsafe_offset=i], _pen(tab, sw, l_last + j_last + 1, l_last + i))
        if _dp_lt(new_error, best_error):
            best_error = new_error
            best_index = i

    thr[unsafe_offset=bins - 2] = Int32(best_index)
    var l_back = bins - 2
    while l_back > 0:
        best_index = Int(best[unsafe_offset=(l_back - 1) * dsize + best_index])
        thr[unsafe_offset=l_back - 1] = Int32(best_index)
        l_back -= 1
    # their "Adjust", undoing the `l` offset baked into dsize
    for i in range(bins - 1):
        thr[unsafe_offset=i] = thr[unsafe_offset=i] + Int32(i)
    return _thresholds_to_borders(thr, bins - 1, uniq, wsize, dst)


def _thresholds_to_borders(
    thr: MutPointer[Int32, MutAnyOrigin], n_thr: Int,
    uniq: MutPointer[Float32, MutAnyOrigin], wsize: Int,
    dst: MutPointer[Float32, MutAnyOrigin],
) -> Int:
    """`binarization._thresholds_to_borders` (flush): the flushed midpoint
    after each threshold but the last value's, then `finish_borders` (their
    set, sorted; the halving is a pinned exact product)."""
    var w = 0
    for k in range(n_thr):
        var t = Int(thr[unsafe_offset=k])
        if t + 1 == wsize:
            continue
        dst[unsafe_offset=w] = ftz(pinned_mul_f32(ftz(uniq[unsafe_offset=t] + uniq[unsafe_offset=t + 1]), Float32(0.5)))
        w += 1
    return finish_borders(dst, w)


# ---- the per-column dispatch -----------------------------------------------------


def border_type_column(
    border_type: Int,
    keys: MutPointer[UInt32, MutAnyOrigin],
    n: Int,
    max_borders: Int,
    tab: MutPointer[UInt64, MutAnyOrigin],
    h_start: MutPointer[Int32, MutAnyOrigin],
    h_end: MutPointer[Int32, MutAnyOrigin],
    h_split: MutPointer[Int32, MutAnyOrigin],
    h_score: MutPointer[UInt64, MutAnyOrigin],
    f64s: MutPointer[UInt64, MutAnyOrigin],
    i32s: MutPointer[Int32, MutAnyOrigin],
    uniq: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
) -> Int:
    """One column's non-GreedyLogSum grid (no NaN sentinel)."""
    if border_type == BORDER_TYPE_GREEDY_MIN_ENTROPY:
        var nb = gls_column(keys, n, max_borders, tab, h_start, h_end, h_split, h_score, dst)
        return finish_borders(dst, nb)
    if border_type == BORDER_TYPE_MAX_LOG_SUM or border_type == BORDER_TYPE_MIN_ENTROPY:
        return exact_column(keys, n, max_borders, tab, f64s, i32s, uniq, dst)
    return simple_column(keys, n, max_borders, border_type, dst)


@always_inline
def exact_i32_words(n: Int, border_count: Int) -> Int:
    """`exact_column`'s Int32 scratch per column for `n` keys and a budget of
    at most `border_count`."""
    return 3 * n + max(0, border_count - 1) * n + max(1, border_count)
