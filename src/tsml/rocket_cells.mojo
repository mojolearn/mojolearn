# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF THE CONVOLUTION KERNEL TRANSFORMS of time series, in float32 with one rounding a product and sum
(checks/numerics.mojo `identical_mul_add`), the same words on the host and on every GPU. A series' float32 bits stand in the arena's
int32 words.

ROCKET (Dempster, Petitjean and Webb 2020): a kernel of 7, 9 or 11 weights, normal draws less their mean, a bias between -1 and 1, a
dilation 2^u with u uniform up to the longest that fits, and with even chance a padding of half its span. Its two features of a series
are the share of the sums that are positive and the greatest sum. Kernel k's draws are streams 3 k, 3 k + 1 and 3 k + 2 of the seed and
nothing else, so the kernels are the same on every run and device, and the first K of more are K's.

MINIROCKET (Dempster, Schmidt and Webb 2021): the 84 kernels of nine weights, three of them 2 and six -1, at a fixed set of dilations;
a feature is the share of a series' sums above a bias, a quantile of the sums of one training series drawn for the kernel and the
dilation. MULTIROCKET (Tan, Dempster, Bergmeir and Webb 2022): four features in the place of one, of the series and of its first
differences: the share above the bias, the longest stretch above it, the mean of what is above, and the mean place of it.

A thread makes a feature pair, or a feature, of one series whole. No launch, no allocation, no state."""
from checks.numerics import ftz, identical_div, identical_mul_add
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dfloor, dfrom_f32, dfrom_int, dgt, dlog, dmul, dsqrt, dsub, dto_f32, dto_int,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.sparse_make_body import sort_key
from randstreams.stream import rs_normal_at, rs_permutation_at, rs_stream, rs_u32_at, rs_uniform_at, rs_unit
from std.memory import bitcast
from tsml.words import (
    FQ_BY_LIST, FQ_BY_VALUE, FQ_GRAD, FQ_LIST, FQ_LISTS, FQ_T, TK_MR_DIFF_BACK, TK_MR_FIT_SEND, TK_MR_SEND, TK_MR_TALLY, MQ_AT, MQ_BIAS, MQ_DIL, MQ_F, MQ_FORM, MQ_KERNEL, MQ_OUT, MQ_ROW, MQ_T, MQ_X, MR_LENGTH, RK_LONGEST, RQ_BIAS, RQ_C,
    RQ_CHANNEL, RQ_COUNT, RQ_DILATION, RQ_K, RQ_LENGTH, RQ_OUT, RQ_PADDING, RQ_T, RQ_WEIGHT, RQ_WIDE, RQ_X, TK_MR_APPLY, TK_MR_BIAS,
    TK_MR_CONV, TK_MR_DIFF, TK_MR_KEY, TK_RK_APPLY, TK_RK_BACK, TK_RK_KERNEL, TK_RK_SCALE, TK_RK_SCALE_BACK, TK_RK_SEND,
)

#: what a deviation is divided by more than itself, so that a constant series is 0 and not a NaN: 1e-8
comptime _TINY = UInt64(0x3E45798EE2308C3A)
#: the golden ratio, whose multiples' fractions are the quantiles of MiniROCKET's biases
comptime _GOLDEN = UInt64(0x3FF9E3779B97F4A8)
comptime _LEAST = Float32(-3.4028235e38)
comptime _MINUS_ONE = UInt64(0xBFF0000000000000)


@always_inline
def _real(i: StepInt32s, k: Int) -> Float32:
    return bitcast[DType.float32](i.load(k))


@always_inline
def _put(i: StepInt32s, k: Int, x: Float32):
    i.store(k, bitcast[DType.int32](x))


@always_inline
def _power_of_two(u: Float32, most: D64) -> Int:
    """The whole part of 2^(u log2(most))."""
    return dto_int(dexp(dmul(dfrom_f32(u), dlog(most))))


struct _Scan(ImplicitlyCopyable, Movable):
    """What a kernel of ROCKET finds over one series."""
    var positive: Int
    var places: Int
    var most: Float32
    var where_: Int

    @always_inline
    def __init__(out self):
        self.positive = 0
        self.places = 0
        self.most = _LEAST
        self.where_ = 0


@always_inline
def _scan(i: StepInt32s, s: Int, series: Int, k: Int) -> _Scan:
    """Kernel k over a series: every sum, in the order of their first times."""
    var times = Int(i.load(s + RQ_T))
    var x = Int(i.load(s + RQ_X)) + series * Int(i.load(s + RQ_C)) * times
    var wide = Int(i.load(s + RQ_WIDE))
    var length = Int(i.load(Int(i.load(s + RQ_LENGTH)) + k))
    var dilation = Int(i.load(Int(i.load(s + RQ_DILATION)) + k))
    var padding = Int(i.load(Int(i.load(s + RQ_PADDING)) + k))
    var count = Int(i.load(Int(i.load(s + RQ_COUNT)) + k))
    var channel = Int(i.load(s + RQ_CHANNEL)) + k * wide
    var weight = Int(i.load(s + RQ_WEIGHT)) + k * wide * RK_LONGEST
    var bias = _real(i, Int(i.load(s + RQ_BIAS)) + k)
    var made = _Scan()
    for first in range(-padding, times + padding - (length - 1) * dilation):  # the kernel's places
        var acc = bias
        for c in range(count):  # the channels it reads
            var row = x + Int(i.load(channel + c)) * times
            for j in range(length):  # its weights
                var at = first + j * dilation
                if at >= 0 and at < times:
                    acc = ftz(identical_mul_add(_real(i, weight + c * RK_LONGEST + j), _real(i, row + at), acc))
        made.places += 1
        if acc > Float32(0):
            made.positive += 1
        if acc > made.most:
            made.most = acc
            made.where_ = first
    return made


@always_inline
def _of_84(kernel: Int, j: Int) -> Bool:
    """Whether weight j of kernel `kernel` is 2: the kernels are the 84 choices of three places of nine, in their order."""
    var left = kernel
    for a in range(7):  # the first place
        var with_a = (8 - a) * (7 - a) // 2
        if left >= with_a:
            left -= with_a
            continue
        for b in range(a + 1, 8):  # the second
            var with_b = 8 - b
            if left >= with_b:
                left -= with_b
                continue
            return j == a or j == b or j == b + 1 + left
    return False


@always_inline
def _sum_84(i: StepInt32s, x: Int, times: Int, threes: Int, dilation: Int, place: Int) -> Float32:
    """The sum at a place of the kernel whose weights 2 are the bits of `threes`, what lies outside the series 0."""
    var acc = Float32(0)
    for j in range(MR_LENGTH):  # its weights
        var at = place + (j - MR_LENGTH // 2) * dilation
        if at >= 0 and at < times:
            acc = ftz(identical_mul_add(Float32(2) if ((threes >> j) & 1) != 0 else Float32(-1), _real(i, x + at), acc))
    return acc


@always_inline
def twos_of(kernel: Int) -> Int:
    """The places of kernel `kernel`'s weights 2, as bits."""
    var made = 0
    for j in range(MR_LENGTH):  # the weights
        if _of_84(kernel, j):
            made |= 1 << j
    return made


@always_inline
def _quantile_at(f: Int, times: Int) -> D64:
    """Where feature f's quantile stands among `times` sorted sums: the fraction of f + 1 golden ratios of the way from the first to the
    last."""
    var turn = dmul(dfrom_int(f + 1), _GOLDEN)
    return dmul(dsub(turn, dfloor(turn)), dfrom_int(times - 1))


@always_inline
def _weight_84(threes: Int, j: Int) -> D64:
    """Weight j of the kernel whose 2s are the bits of `threes`."""
    return D64_TWO if ((threes >> j) & 1) != 0 else _MINUS_ONE


@always_inline
def rocket_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (tsml/words.mojo); each says its numbers."""
    comptime if KIND == TK_RK_KERNEL:  # the description at a0, the seed a1
        var s = q.a0
        var words = rs_stream(UInt64(q.a1), UInt64(3 * t))
        var normals = rs_stream(UInt64(q.a1), UInt64(3 * t + 1))
        var order = rs_stream(UInt64(q.a1), UInt64(3 * t + 2))
        var times = Int(i.load(s + RQ_T))
        var channels = Int(i.load(s + RQ_C))
        var wide = Int(i.load(s + RQ_WIDE))
        var length = 7 + 2 * Int(rs_u32_at(words, UInt64(0)) % 3)
        var dilation = 1
        if times - 1 > length - 1:
            dilation = max(1, _power_of_two(rs_unit(rs_u32_at(words, UInt64(2))), ddiv(dfrom_int(times - 1), dfrom_int(length - 1))))
        var span = (length - 1) * dilation
        var padding = span // 2 if (rs_u32_at(words, UInt64(3)) >> 31) == 1 or span >= times else 0
        var limit = min(channels, length)
        var count = 1
        if limit > 1:
            count = min(limit, max(1, _power_of_two(rs_unit(rs_u32_at(words, UInt64(4))), dfrom_int(limit + 1))))
        i.store(Int(i.load(s + RQ_LENGTH)) + t, Int32(length))
        i.store(Int(i.load(s + RQ_DILATION)) + t, Int32(dilation))
        i.store(Int(i.load(s + RQ_PADDING)) + t, Int32(padding))
        i.store(Int(i.load(s + RQ_COUNT)) + t, Int32(count))
        _put(i, Int(i.load(s + RQ_BIAS)) + t, rs_uniform_at(words, UInt64(1), Float32(-1), Float32(2)))
        for c in range(wide):  # the channels' places
            var at = Int(i.load(s + RQ_WEIGHT)) + (t * wide + c) * RK_LONGEST
            var used = c < count
            i.store(Int(i.load(s + RQ_CHANNEL)) + t * wide + c,
                    Int32(Int(rs_permutation_at(order, UInt64(channels), UInt64(c)))) if used else Int32(0))
            var sum = Float32(0)
            if used:
                for j in range(length):  # the weights
                    sum = ftz(sum + rs_normal_at(normals, UInt64(c * RK_LONGEST + j), Float32(0), Float32(1)))
            var mean = ftz(identical_div(sum, Float32(length)))
            for j in range(RK_LONGEST):  # the weights' places
                if used and j < length:
                    _put(i, at + j, ftz(rs_normal_at(normals, UInt64(c * RK_LONGEST + j), Float32(0), Float32(1)) - mean))
                else:
                    i.store(at + j, Int32(0))
    elif KIND == TK_RK_SCALE:  # channel t of the series at a0, of a1 times; to a2
        var x = q.a0 + t * q.a1
        var sum = D64_ZERO
        for k in range(q.a1):  # its times
            sum = dadd(sum, dfrom_f32(_real(i, x + k)))
        var mean = ddiv(sum, dfrom_int(q.a1))
        var squares = D64_ZERO
        for k in range(q.a1):  # its times
            var gap = dsub(dfrom_f32(_real(i, x + k)), mean)
            squares = dadd(squares, dmul(gap, gap))
        var over = dadd(dsqrt(ddiv(squares, dfrom_int(q.a1))), _TINY)
        for k in range(q.a1):  # its times
            _put(i, q.a2 + t * q.a1 + k, ftz(dto_f32(ddiv(dsub(dfrom_f32(_real(i, x + k)), mean), over))))
    elif KIND == TK_RK_APPLY:  # kernel t % K over series t // K, from item a1 on
        var s = q.a0
        var item = q.a1 + t
        var kernels = Int(i.load(s + RQ_K))
        var series = item // kernels
        var made = _scan(i, s, series, item - series * kernels)
        var to = Int(i.load(s + RQ_OUT)) + 2 * item
        _put(i, to, ftz(identical_div(Float32(made.positive), Float32(made.places))))
        _put(i, to + 1, made.most)
    elif KIND == TK_RK_BACK:  # where the greatest sum begins: to a2
        var kernels = Int(i.load(q.a0 + RQ_K))
        var item = q.a1 + t
        var series = item // kernels
        i.store(q.a2 + item, Int32(_scan(i, q.a0, series, item - series * kernels).where_))
    elif KIND == TK_RK_SEND:  # number t of the series' gradient, to a3; the features' at a1, the places at a2
        var s = q.a0
        var times = Int(i.load(s + RQ_T))
        var kernels = Int(i.load(s + RQ_K))
        var channels = Int(i.load(s + RQ_C))
        var wide = Int(i.load(s + RQ_WIDE))
        var line = t // times
        var time = t - line * times
        var series = line // channels
        var own = line - series * channels
        var acc = D64_ZERO
        for k in range(kernels):  # the kernels
            var g = u.load(q.a1 + 2 * (series * kernels + k) + 1)
            if deq(g, D64_ZERO):
                continue
            var away = time - Int(i.load(q.a2 + series * kernels + k))
            var dilation = Int(i.load(Int(i.load(s + RQ_DILATION)) + k))
            if away < 0 or away % dilation != 0 or away // dilation >= Int(i.load(Int(i.load(s + RQ_LENGTH)) + k)):
                continue
            for c in range(Int(i.load(Int(i.load(s + RQ_COUNT)) + k))):  # the channels it reads
                if Int(i.load(Int(i.load(s + RQ_CHANNEL)) + k * wide + c)) == own:
                    var w = _real(i, Int(i.load(s + RQ_WEIGHT)) + (k * wide + c) * RK_LONGEST + away // dilation)
                    acc = dadd(acc, dmul(g, dfrom_f32(w)))
        u.store(q.a3 + t, acc)
    elif KIND == TK_RK_SCALE_BACK:  # channel t of the series at a0, of a1 times; the scaled ones' gradient at a2, to a3
        # z = (x - mean) / s, s = deviation + 1e-8: x gets (g - mean g) / s less (x - mean) / (T deviation) times <g, x - mean> / s^2
        var x = q.a0 + t * q.a1
        var g = q.a2 + t * q.a1
        var count = dfrom_int(q.a1)
        var sum = D64_ZERO
        var sum_g = D64_ZERO
        for k in range(q.a1):  # its times
            sum = dadd(sum, dfrom_f32(_real(i, x + k)))
            sum_g = dadd(sum_g, u.load(g + k))
        var mean = ddiv(sum, count)
        var squares = D64_ZERO
        var along = D64_ZERO
        for k in range(q.a1):  # its times
            var gap = dsub(dfrom_f32(_real(i, x + k)), mean)
            squares = dadd(squares, dmul(gap, gap))
            along = dadd(along, dmul(u.load(g + k), gap))
        var deviation = dsqrt(ddiv(squares, count))
        var over = dadd(deviation, _TINY)
        var bend = D64_ZERO
        if dgt(deviation, D64_ZERO):
            bend = ddiv(along, dmul(dmul(count, deviation), dmul(over, over)))
        for k in range(q.a1):  # its times
            var gap = dsub(dfrom_f32(_real(i, x + k)), mean)
            u.store(q.a3 + t * q.a1 + k, dsub(ddiv(dsub(u.load(g + k), ddiv(sum_g, count)), over), dmul(gap, bend)))
    elif KIND == TK_MR_CONV:  # place t % a1 of list t // a1, whose three ints at a2 + 3 list are the series of a0 drawn for it, its
        # kernel's 2s as bits and its dilation; to word a3
        var which = t // q.a1
        var own = q.a2 + 3 * which
        var made = _sum_84(i, q.a0 + Int(i.load(own)) * q.a1, q.a1, Int(i.load(own + 1)), Int(i.load(own + 2)), t - which * q.a1)
        u.store(q.a3 + t, dfrom_f32(made))
    elif KIND == TK_MR_KEY:  # word a1 + t: the list, of a2 sums, of the sum int a0 + t names
        u.store(q.a1 + t, sort_key(Int(i.load(q.a0 + t)) // q.a2))
    elif KIND == TK_MR_BIAS:  # feature t: its list int a0 + t; the order by list at a1, by value at a2, the sums at a3, a4 a list; to a5
        var place = _quantile_at(t, q.a4)
        var low = dto_int(place)
        var start = Int(i.load(q.a0 + t)) * q.a4
        var a = u.load(q.a3 + Int(i.load(q.a2 + Int(i.load(q.a1 + start + low)))))
        var b = u.load(q.a3 + Int(i.load(q.a2 + Int(i.load(q.a1 + start + min(low + 1, q.a4 - 1))))))
        _put(i, q.a5 + t, ftz(dto_f32(dadd(a, dmul(dsub(b, a), dsub(place, dfrom_int(low)))))))
    elif KIND == TK_MR_APPLY:  # feature t % F of series t // F, from item a1 on
        var s = q.a0
        var item = q.a1 + t
        var features = Int(i.load(s + MQ_F))
        var series = item // features
        var f = item - series * features
        var times = Int(i.load(s + MQ_T))
        var x = Int(i.load(s + MQ_X)) + series * times
        var dilation = Int(i.load(Int(i.load(s + MQ_DIL)) + f))
        var inner = Int(i.load(Int(i.load(s + MQ_FORM)) + f)) * (MR_LENGTH // 2) * dilation
        var threes = twos_of(Int(i.load(Int(i.load(s + MQ_KERNEL)) + f)))
        var bias = _real(i, Int(i.load(s + MQ_BIAS)) + f)
        var above = 0
        var run = 0
        var longest = 0
        var places = 0
        var sum = Float32(0)
        for place in range(inner, times - inner):  # the places: all, or those whose sum lies in the series whole
            var here = _sum_84(i, x, times, threes, dilation, place)
            if here > bias:
                above += 1
                comptime if BITS == 1:
                    run += 1
                    longest = max(longest, run)
                    places += place - inner
                    sum = ftz(sum + ftz(here - bias))
            else:
                run = 0
        var to = Int(i.load(s + MQ_OUT)) + series * Int(i.load(s + MQ_ROW)) + Int(i.load(s + MQ_AT)) + f
        _put(i, to, ftz(identical_div(Float32(above), Float32(times - 2 * inner))))
        comptime if BITS == 1:
            _put(i, to + features, Float32(longest))
            _put(i, to + 2 * features, ftz(identical_div(sum, Float32(above))) if above > 0 else Float32(0))
            _put(i, to + 3 * features, ftz(identical_div(Float32(places), Float32(above))) if above > 0 else Float32(-1))
    elif KIND == TK_MR_TALLY:  # feature t % F of series t // F, from item a1 on; the features' gradient at a2, rows of ROW: what reaches a
        # sum above the bias, the mean's gradient over how many there are, to a3 + item, and what the bias gets to a4 + item
        var s = q.a0
        var item = q.a1 + t
        var features = Int(i.load(s + MQ_F))
        var series = item // features
        var f = item - series * features
        var g = u.load(q.a2 + series * Int(i.load(s + MQ_ROW)) + Int(i.load(s + MQ_AT)) + 2 * features + f)
        var above = 0
        if not deq(g, D64_ZERO):
            var times = Int(i.load(s + MQ_T))
            var x = Int(i.load(s + MQ_X)) + series * times
            var dilation = Int(i.load(Int(i.load(s + MQ_DIL)) + f))
            var inner = Int(i.load(Int(i.load(s + MQ_FORM)) + f)) * (MR_LENGTH // 2) * dilation
            var threes = twos_of(Int(i.load(Int(i.load(s + MQ_KERNEL)) + f)))
            var bias = _real(i, Int(i.load(s + MQ_BIAS)) + f)
            for place in range(inner, times - inner):  # the places
                if _sum_84(i, x, times, threes, dilation, place) > bias:
                    above += 1
        u.store(q.a3 + item, ddiv(g, dfrom_int(above)) if above > 0 else D64_ZERO)
        u.store(q.a4 + item, dmul(_MINUS_ONE, g) if above > 0 else D64_ZERO)
    elif KIND == TK_MR_SEND:  # number t of the series, rows of T: the sums above their bias that it is under, of the a2 features from a1
        # on, each times its weight; TK_MR_TALLY's numbers at a3; added to a4 + t
        var s = q.a0
        var times = Int(i.load(s + MQ_T))
        var features = Int(i.load(s + MQ_F))
        var series = t // times
        var time = t - series * times
        var x = Int(i.load(s + MQ_X)) + series * times
        var acc = u.load(q.a4 + t)
        for f in range(q.a1, q.a1 + q.a2):  # the features
            var g = u.load(q.a3 + series * features + f)
            if deq(g, D64_ZERO):
                continue
            var dilation = Int(i.load(Int(i.load(s + MQ_DIL)) + f))
            var inner = Int(i.load(Int(i.load(s + MQ_FORM)) + f)) * (MR_LENGTH // 2) * dilation
            var threes = twos_of(Int(i.load(Int(i.load(s + MQ_KERNEL)) + f)))
            var bias = _real(i, Int(i.load(s + MQ_BIAS)) + f)
            for j in range(MR_LENGTH):  # the weights that may stand on it
                var place = time - (j - MR_LENGTH // 2) * dilation
                if place >= inner and place < times - inner and _sum_84(i, x, times, threes, dilation, place) > bias:
                    acc = dadd(acc, dmul(g, _weight_84(threes, j)))
        u.store(q.a4 + t, acc)
    elif KIND == TK_MR_FIT_SEND:  # number t of the fitted series, rows of T, from the a2 biases from a1 on; added to a3 + t. A bias lies
        # between two sums of its list, and moves with both by its place between them
        var s = q.a0
        var times = Int(i.load(s + FQ_T))
        var series = t // times
        var time = t - series * times
        var acc = u.load(q.a3 + t)
        for f in range(q.a1, q.a1 + q.a2):  # the biases
            var list = Int(i.load(Int(i.load(s + FQ_LIST)) + f))
            var own = Int(i.load(s + FQ_LISTS)) + 3 * list
            if Int(i.load(own)) != series:
                continue
            var g = u.load(Int(i.load(s + FQ_GRAD)) + f)
            var threes = Int(i.load(own + 1))
            var dilation = Int(i.load(own + 2))
            var at = _quantile_at(f, times)
            var low = dto_int(at)
            var share = dsub(at, dfrom_int(low))
            for side in range(2):  # the sum below the place, and the one above
                var rank = Int(i.load(Int(i.load(s + FQ_BY_LIST)) + list * times + min(low + side, times - 1)))
                var place = Int(i.load(Int(i.load(s + FQ_BY_VALUE)) + rank)) - list * times
                var away = time - place + (MR_LENGTH // 2) * dilation
                if away < 0 or away % dilation != 0 or away // dilation >= MR_LENGTH:
                    continue
                var part = share if side == 1 else dsub(D64_ONE, share)
                acc = dadd(acc, dmul(dmul(g, part), _weight_84(threes, away // dilation)))
        u.store(q.a3 + t, acc)
    elif KIND == TK_MR_DIFF_BACK:  # number t of the series, rows of a1: what it gets through the differences on its two sides, whose
        # gradient, rows of a1 - 1, is at a0; added to a2 + t
        var row = t // q.a1
        var time = t - row * q.a1
        var at = q.a0 + row * (q.a1 - 1) + time
        var acc = u.load(q.a2 + t)
        if time > 0:
            acc = dadd(acc, u.load(at - 1))
        if time < q.a1 - 1:
            acc = dsub(acc, u.load(at))
        u.store(q.a2 + t, acc)
    else:
        comptime assert KIND == TK_MR_DIFF  # number t of the differences, rows of a1 - 1, of the series at a0, rows of a1; to a2
        var row = t // (q.a1 - 1)
        var at = q.a0 + row * q.a1 + t - row * (q.a1 - 1)
        _put(i, q.a2 + t, ftz(_real(i, at + 1) - _real(i, at)))
