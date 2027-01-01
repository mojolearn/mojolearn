# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLS OF THE CONVOLUTION KERNEL TRANSFORMS, OF SHAPELETS AND OF SERIES SCALED AND RESAMPLED, over tsml/rocket_cells.mojo,
tsml/shapelet_cells.mojo and tsml/series_cells.mojo.

THE SERIES OF THE TRANSFORMS are (series, channels, times), or (series, times) of one channel: the layout of the transforms' own library,
sktime; the distances' is (series, times, coordinates), tslearn's.

A TRANSFORM of n series by K kernels is launches of at most _WORK products each, every one over kernels and series together: no loop over
kernels. Which dilations MiniROCKET has is the host's, a few numbers that the series' length decides.

CARE: once per call; a fit's loop has one description and no upload, and waits nowhere but at its end. No state."""
from core.d64_words import dadd, ddiv, dexp, dfloor, dfrom_int, dlog, dmul, dto_int, dw
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_F64, fn_lent
from core.step_run import StepInts
from formats.list_words import OK_PRODUCT, OK_WITH, OW_AXPY
from formats.sparse_make_body import MK_FROM_F32, MK_TO_F32
from randstreams.stream import rs_integer_at, rs_stream
from tsml.metric_calls import _fitted, classes_of, named
from tsml.request import (
    Answers, Request, TA_BIAS, TA_BIAS2, TA_CHANNELS, TA_CLASSES, TA_GRAD, TA_INTS, TA_INTS2, TA_START, TA_WEIGHTS, TA_X, TF_FIRST,
    TF_RATE, TF_RIDGE, TF_SECOND, TP_BATCH, TP_BY_SERIES, TP_COUNT, TP_FORM, TP_LIMIT, TP_MOST, TP_NORMALIZED, TP_SEED, TP_SIZE, TP_WORD, as_wide,
    looked, series_set,
)
from tsml.rocket_cells import twos_of
from tsml.run import SeriesSet, TsRun
from tsml.words import (
    FQ_BY_LIST, FQ_BY_VALUE, FQ_GRAD, FQ_LIST, FQ_LISTS, FQ_T, FQ_WORDS, TK_MR_DIFF_BACK, TK_MR_FIT_SEND, TK_MR_SEND, TK_MR_TALLY,
    HQ_D, HQ_K, HQ_L, HQ_LS, HQ_LX, HQ_S, HQ_T, HQ_WHERE, HQ_WORDS, HQ_X, MQ_AT, MQ_BIAS, MQ_DIL, MQ_F, MQ_FORM, MQ_KERNEL, MQ_OUT,
    MQ_ROW, MQ_T, MQ_WORDS, MQ_X, MR_KERNELS, MR_LENGTH, RK_LONGEST, RQ_BIAS, RQ_C, RQ_CHANNEL, RQ_COUNT, RQ_DILATION, RQ_K, RQ_LENGTH,
    RQ_OUT, RQ_PADDING, RQ_T, RQ_WEIGHT, RQ_WIDE, RQ_WORDS, RQ_X, SH_RUN, TF_SHORT, TK_KM_LENGTH, TK_MR_APPLY, TK_MR_BIAS, TK_MR_CONV, TK_MR_DIFF,
    TK_MR_KEY, TK_RK_APPLY, TK_RK_BACK, TK_RK_KERNEL, TK_RK_SCALE, TK_RK_SCALE_BACK, TK_RK_SEND, TK_SC_APPLY, TK_SC_RESIZE, TK_SC_STATS,
    TK_SC_PAIR, TK_SC_PART,
    TK_SH_BACK_S, TK_SH_BACK_X, TK_SH_DRAW, TK_SH_ERROR, TK_SH_LOGIT, TK_SH_NEAR, TK_SH_SLOPE,
)

#: the products of one launch, about: a launch a screen's driver lets end
comptime _WORK = 1 << 31


# ---------------------------------------------------------------- the series of the transforms


struct _Panel(ImplicitlyCopyable, Movable):
    """(series, channels, times) float32 bits at int `at`."""
    var at: Int
    var n: Int
    var channels: Int
    var times: Int

    def __init__(out self, at: Int, n: Int, channels: Int, times: Int):
        self.at = at
        self.n = n
        self.channels = channels
        self.times = times

    def each(self) -> Int:
        return self.channels * self.times


def _panel(mut r: TsRun, q: Request) raises -> _Panel:
    """X as float32 bits, looked at for what is not finite (a member's may be float64, rounded once here)."""
    var x = q.array(TA_X)
    if not x.given() or x.rank() < 2 or x.rank() > 3 or x.count() < 1:
        raise q.refused("X is a set of series, (series, channels, times) or (series, times)")
    var channels = x.dims[1] if x.rank() == 3 else 1
    var times = x.dims[2] if x.rank() == 3 else x.dims[1]
    var count = x.count()
    var bits: Int
    if (x.dtype & ~DEVICE_ARRAY_BIT) == FN_F64:
        bits = r.m.take_ints(count)
        var wide = r.mark()
        var given = r.array(x)
        r.m.run.run[MK_TO_F32](count, 2 * count, StepInts(given, bits))
        r.back(wide)
    else:
        bits = r.labels(x)  # (the one copy of X into the arena: it is looked at there)
    var held = r.mark()
    var words = r.m.take_words(count)
    r.m.run.run[MK_FROM_F32](count, 2 * count, StepInts(bits, words))
    r.check(words, count)
    r.checked(String(q.who), String("X"))
    r.back(held)
    return _Panel(bits, x.dims[0], channels, times)


def _scaled(mut r: TsRun, x: _Panel) raises -> _Panel:
    """Every channel of every series less its mean and over its deviation."""
    var to = r.m.take_ints(x.n * x.each())
    r.step[TK_RK_SCALE](x.n * x.channels, 12 * x.n * x.each(), x.at, x.times, to)
    return _Panel(to, x.n, x.channels, x.times)


def _scaled_back(mut r: TsRun, given: _Panel, back: Int) raises -> Int:
    """What the series `given` get of the gradient at word `back` in their scaled ones: its word."""
    var numbers = given.n * given.each()
    var own = r.m.take_words(numbers)
    r.step[TK_RK_SCALE_BACK](given.n * given.channels, 20 * numbers, given.at, given.times, back, own)
    return own


def _float_bits(mut r: TsRun, q: Request, k: Int, count: Int, name: String) raises -> Int:
    """A float32 array of the fit."""
    var x = q.array(k)
    if not x.given() or x.count() != count:
        raise q.refused(name + " holds " + String(count) + " numbers of the fit, got " + String(x.count()))
    return r.labels(x)


# ---------------------------------------------------------------- ROCKET


def rocket_fit(q: Request) raises -> Int:
    """The kernels, drawn: of X the extents alone are read."""
    var x = q.array(TA_X)
    if not x.given() or x.rank() < 2 or x.rank() > 3 or x.count() < 1:
        raise q.refused("X is a set of series, (series, channels, times) or (series, times)")
    var channels = x.dims[1] if x.rank() == 3 else 1
    var times = x.dims[2] if x.rank() == 3 else x.dims[1]
    var kernels = q.at_least(TP_COUNT, String("num_kernels"), 1)
    var wide = min(channels, RK_LONGEST)
    var r = TsRun(kernels * (5 + wide * (1 + RK_LONGEST)) + 64, 16)
    var d = List[Int](length=RQ_WORDS, fill=0)
    d[RQ_C] = channels
    d[RQ_T] = times
    d[RQ_K] = kernels
    d[RQ_WIDE] = wide
    d[RQ_LENGTH] = r.m.take_ints(4 * kernels)
    d[RQ_DILATION] = d[RQ_LENGTH] + kernels
    d[RQ_PADDING] = d[RQ_LENGTH] + 2 * kernels
    d[RQ_COUNT] = d[RQ_LENGTH] + 3 * kernels
    d[RQ_CHANNEL] = r.m.take_ints(kernels * wide)
    d[RQ_BIAS] = r.m.take_ints(kernels)
    d[RQ_WEIGHT] = r.m.take_ints(kernels * wide * RK_LONGEST)
    var s = r.table(d)
    r.step[TK_RK_KERNEL](kernels, 2000 * kernels * wide, s, q.whole(TP_SEED))
    var answers = Answers(r.lent, q)
    answers.put_whole(r, String("parameters_"), [4, kernels], d[RQ_LENGTH])
    answers.put_whole(r, String("channels_"), [kernels, wide], d[RQ_CHANNEL])
    answers.put_bits(r, String("biases_"), [kernels], d[RQ_BIAS])
    answers.put_bits(r, String("weights_"), [kernels, wide, RK_LONGEST], d[RQ_WEIGHT])
    return answers.mint(r)


def _rocket(mut r: TsRun, q: Request, x: _Panel) raises -> List[Int]:
    """The fitted kernels over the panel x: their description, and after it the word it stands at."""
    _fitted(q, TA_INTS)
    var p = q.array(TA_INTS)
    var c = q.array(TA_CHANNELS)
    if p.rank() != 2 or p.dims[0] != 4 or c.rank() != 2 or c.dims[0] != p.dims[1]:
        raise q.refused("parameters_ and channels_ are a fit's")
    var kernels = p.dims[1]
    var wide = c.dims[1]
    if wide != min(x.channels, RK_LONGEST):
        raise q.refused("X has " + String(x.channels) + " channels, which are not the fitted series'")
    var d = List[Int](length=RQ_WORDS, fill=0)
    d[RQ_X] = x.at
    d[RQ_C] = x.channels
    d[RQ_T] = x.times
    d[RQ_K] = kernels
    d[RQ_WIDE] = wide
    d[RQ_LENGTH] = r.labels(p)
    d[RQ_DILATION] = d[RQ_LENGTH] + kernels
    d[RQ_PADDING] = d[RQ_LENGTH] + 2 * kernels
    d[RQ_COUNT] = d[RQ_LENGTH] + 3 * kernels
    d[RQ_CHANNEL] = r.labels(c)
    d[RQ_BIAS] = _float_bits(r, q, TA_BIAS, kernels, String("biases_"))
    d[RQ_WEIGHT] = _float_bits(r, q, TA_WEIGHTS, kernels * wide * RK_LONGEST, String("weights_"))
    d[RQ_OUT] = r.m.take_ints(2 * kernels * x.n)
    d.append(r.table(d))
    return d^


def _ranged(items: Int, work: Int) -> Int:
    """The items of a launch."""
    return max(1, min(items, _WORK // max(work, 1)))


def rocket_transform(q: Request) raises -> Int:
    """The transform (form 0), and (form 1) what X gets of a gradient in it: the greatest sums move with X, the shares do not."""
    var r = TsRun(1 << 14, 1 << 14)
    var given = _panel(r, q)
    var scaled = q.whole(TP_NORMALIZED) != 0
    var x = _scaled(r, given) if scaled else given
    var d = _rocket(r, q, x)
    var s = d[RQ_WORDS]
    var kernels = d[RQ_K]
    var items = x.n * kernels
    var work = 2 * x.times * 11 * min(x.channels, 4)
    var most = _ranged(items, work)
    var answers = Answers(r.lent, q)
    if q.whole(TP_FORM) == 0:
        for first in range(0, items, most):  # driver-loop: over the launches' ranges
            var count = min(most, items - first)
            r.step[TK_RK_APPLY](count, count * work, s, first)
        answers.put_bits(r, String("features"), [x.n, 2 * kernels], d[RQ_OUT])
        return answers.mint(r)
    var gradient = _gradient(r, q, 2 * items)
    var places = r.m.take_ints(items)
    for first in range(0, items, most):  # driver-loop: over the launches' ranges
        var count = min(most, items - first)
        r.step[TK_RK_BACK](count, count * work, s, first, places)
    var numbers = x.n * x.each()
    var back = r.m.take_words(numbers)
    r.step[TK_RK_SEND](numbers, 4 * numbers * kernels, s, gradient, places, back)
    if scaled:
        back = _scaled_back(r, given, back)
    answers.put(r, String("grad1"), q.array(TA_X).dims, back)
    return answers.mint(r)


# ---------------------------------------------------------------- MiniROCKET and MultiROCKET


struct _Dilations(Movable):
    """MiniROCKET's dilations for a length of series, and how many features of each kernel each has."""
    var dilation: List[Int]
    var features: List[Int]
    var each: Int  # the features of a kernel

    def __init__(out self, times: Int, features: Int, most: Int):
        """The distinct whole parts of 2^e, e at even steps from 0 to log2((times - 1) / 8); a dilation's features in proportion to how many
        of the steps fell on it, the remainder one each from the first on."""
        self.dilation = List[Int]()
        self.features = List[Int]()
        self.each = features // MR_KERNELS
        var steps = min(self.each, most)
        var top = dlog(ddiv(dfrom_int(times - 1), dfrom_int(MR_LENGTH - 1)))
        for k in range(steps):  # small-loop(at most max_dilations_per_kernel steps)
            var e = dw(0.0) if steps == 1 else ddiv(dmul(top, dfrom_int(k)), dfrom_int(steps - 1))
            # (the last step is log2 itself: its power is the whole number where it is one, and its logarithm's rounding is made good)
            var here = dto_int(dfloor(dadd(dexp(e), dw(1e-9))))
            if len(self.dilation) > 0 and self.dilation[len(self.dilation) - 1] == here:
                self.features[len(self.features) - 1] += 1
            else:
                self.dilation.append(here)
                self.features.append(1)
        var given = 0
        for k in range(len(self.features)):  # small-loop(the dilations)
            self.features[k] = self.features[k] * self.each // steps
            given += self.features[k]
        var k = 0
        while given < self.each:  # small-loop(the remainder, fewer than the dilations)
            self.features[k] += 1
            given += 1
            k = (k + 1) % len(self.features)


struct _MiniFit(ImplicitlyCopyable, Movable):
    """The features of one representation: their numbers (dilation, form, kernel; rows) and their biases."""
    var table: Int
    var bias: Int
    var features: Int

    def __init__(out self, table: Int, bias: Int, features: Int):
        self.table = table
        self.bias = bias
        self.features = features


struct _Sorted(ImplicitlyCopyable, Movable):
    """The sums of MiniROCKET's lists, one a kernel and dilation over a series drawn for it, and their order within each list: place p of
    list a is sum `by_value[by_list[a times + p]]`. `lists`: each list's series, kernel's 2s and dilation."""
    var lists: Int
    var sums: Int
    var by_value: Int
    var by_list: Int

    def __init__(out self, mut r: TsRun, x: _Panel, dilation: List[Int], seed: Int) raises:
        """List a 84 + k is kernel k's at dilation a; its series is the first draw of the seed's stream of the list's number."""
        var count = len(dilation) * MR_KERNELS
        var twos = List[Int](capacity=MR_KERNELS)
        for k in range(MR_KERNELS):  # driver-loop: over the 84 kernels
            twos.append(twos_of(k))
        var words = List[Int](capacity=3 * count)
        for a in range(len(dilation)):  # driver-loop: over the dilations
            for k in range(MR_KERNELS):  # driver-loop: over the 84 kernels
                words.append(Int(rs_integer_at(rs_stream(UInt64(seed), UInt64(a * MR_KERNELS + k)), UInt64(0), Int64(0), UInt64(x.n))))
                words.append(twos[k])
                words.append(dilation[a])
        self.lists = r.table(words)
        var numbers = count * x.times
        self.sums = r.m.take_words(numbers)
        r.step[TK_MR_CONV](numbers, 2 * MR_LENGTH * numbers, x.at, x.times, self.lists, self.sums)
        self.by_value = r.m.order(self.sums, numbers)
        var key = r.m.take_words(numbers)
        r.step[TK_MR_KEY](numbers, numbers, self.by_value, key, x.times)
        self.by_list = r.m.order(key, numbers)


def _mini_table(made: _Dilations) -> List[Int]:
    """The features' dilations, forms and kernels, and after them the list each is of (`_Sorted`)."""
    var total = made.each * MR_KERNELS
    var words = List[Int](length=4 * total, fill=0)
    var f = 0
    for a in range(len(made.dilation)):  # driver-loop: over the dilations
        for k in range(MR_KERNELS):  # driver-loop: over the 84 kernels
            for _ in range(made.features[a]):  # driver-loop: over a kernel's features at a dilation
                words[f] = made.dilation[a]
                words[total + f] = (a % 2 + k) % 2
                words[2 * total + f] = k
                words[3 * total + f] = a * MR_KERNELS + k
                f += 1
    return words^


def _mini_fitted(mut r: TsRun, x: _Panel, features: Int, most: Int, seed: Int) raises -> _MiniFit:
    var made = _Dilations(x.times, features, most)
    var total = made.each * MR_KERNELS
    var table = r.table(_mini_table(made))
    var bias = r.m.take_ints(total)
    var held = r.mark()
    var own = _Sorted(r, x, made.dilation, seed)
    r.step[TK_MR_BIAS](total, 60 * total, table + 3 * total, own.by_list, own.by_value, own.sums, x.times, bias)
    r.back(held)
    return _MiniFit(table, bias, total)


def _long_enough(q: Request, x: _Panel, least: Int) raises:
    if x.channels != 1:
        raise q.refused("X has " + String(x.channels) + " channels: this transform takes series of one; Rocket takes several")
    if x.times < least:
        raise q.refused("the series have at least " + String(least) + " times, got " + String(x.times))


def _differences(mut r: TsRun, x: _Panel) raises -> _Panel:
    var to = r.m.take_ints(x.n * (x.times - 1))
    r.step[TK_MR_DIFF](x.n * (x.times - 1), x.n * x.times, x.at, x.times, to)
    return _Panel(to, x.n, 1, x.times - 1)


def mini_fit(q: Request) raises -> Int:
    """MiniRocket's fit, and (form 1) MultiRocket's: of the series and of their first differences."""
    var multi = q.whole(TP_FORM) == 1
    var r = TsRun(1 << 15, 1 << 15)
    var x = _panel(r, q)
    _long_enough(q, x, MR_LENGTH + (1 if multi else 0))
    var features = q.at_least(TP_COUNT, String("num_kernels"), MR_KERNELS)
    var most = q.at_least(TP_LIMIT, String("max_dilations_per_kernel"), 1)
    if q.whole(TP_NORMALIZED) != 0:
        x = _scaled(r, x)
    var made = _mini_fitted(r, x, features, most, q.whole(TP_SEED))
    var answers = Answers(r.lent, q)
    answers.put_whole(r, String("parameters_"), [3, made.features], made.table)
    answers.put_bits(r, String("biases_"), [made.features], made.bias)
    if multi:
        var apart = _differences(r, x)
        var other = _mini_fitted(r, apart, features, most, q.whole(TP_SEED) + 1)
        answers.put_whole(r, String("parameters_diff_"), [3, other.features], other.table)
        answers.put_bits(r, String("biases_diff_"), [other.features], other.bias)
    return answers.mint(r)


def mini_fit_back(q: Request) raises -> Int:
    """mini_rocket_fit_vjp: what the series get of a gradient in the biases of a fit with these settings. A bias lies between two sums of its
    kernel over the series drawn for it and moves with the numbers under both; which two stands still between two ties."""
    var r = TsRun(1 << 15, 1 << 15)
    var x = _panel(r, q)
    _long_enough(q, x, MR_LENGTH)
    var made = _Dilations(x.times, q.at_least(TP_COUNT, String("num_kernels"), MR_KERNELS),
                          q.at_least(TP_LIMIT, String("max_dilations_per_kernel"), 1))
    var total = made.each * MR_KERNELS
    var given = _gradient(r, q, total)
    var words = _mini_table(made)
    var own = _Sorted(r, x, made.dilation, q.whole(TP_SEED))
    var d = List[Int](length=FQ_WORDS, fill=0)
    d[FQ_T] = x.times
    d[FQ_LIST] = r.table(words) + 3 * total
    d[FQ_LISTS] = own.lists
    d[FQ_BY_LIST] = own.by_list
    d[FQ_BY_VALUE] = own.by_value
    d[FQ_GRAD] = given
    var s = r.table(d)
    var numbers = x.n * x.times
    var back = r.filled(numbers, 0.0)
    var most = _ranged(total, 20 * numbers)
    for first in range(0, total, most):  # driver-loop: over the launches' ranges
        var count = min(most, total - first)
        r.step[TK_MR_FIT_SEND](numbers, 20 * numbers * count, s, first, count, back)
    var answers = Answers(r.lent)
    answers.put(r, String("grad1"), q.array(TA_X).dims, back)
    return answers.mint(r)


def _gradient(mut r: TsRun, q: Request, count: Int) raises -> Int:
    """The array grad, of `count` numbers."""
    var g = q.array(TA_GRAD)
    if not g.given() or g.count() != count:
        raise q.refused("grad holds a number for each of the " + String(count) + " answers, got " + String(g.count()))
    var given = r.array(g)
    r.check(given, count)
    r.checked(String(q.who), String("grad"))
    return given


def _mini_of(mut r: TsRun, q: Request, ints: Int, bias: Int) raises -> _MiniFit:
    _fitted(q, ints)
    var p = q.array(ints)
    if p.rank() != 2 or p.dims[0] != 3:
        raise q.refused("the parameters are a fit's")
    var table = r.labels(p)
    return _MiniFit(table, _float_bits(r, q, bias, p.dims[1], String("the biases")), p.dims[1])


def _mini_described(mut r: TsRun, x: _Panel, fit: _MiniFit, to: Int, row: Int, at: Int) raises -> Int:
    """The fitted features over the series x: their description."""
    var d = List[Int](length=MQ_WORDS, fill=0)
    d[MQ_X] = x.at
    d[MQ_T] = x.times
    d[MQ_DIL] = fit.table
    d[MQ_FORM] = fit.table + fit.features
    d[MQ_KERNEL] = fit.table + 2 * fit.features
    d[MQ_BIAS] = fit.bias
    d[MQ_OUT] = to
    d[MQ_F] = fit.features
    d[MQ_ROW] = row
    d[MQ_AT] = at
    return r.table(d)


def _mini_applied[MULTI: Bool](mut r: TsRun, x: _Panel, fit: _MiniFit, to: Int, row: Int, at: Int) raises:
    var s = _mini_described(r, x, fit, to, row, at)
    var items = x.n * fit.features
    var work = 2 * MR_LENGTH * x.times
    var most = _ranged(items, work)
    for first in range(0, items, most):  # driver-loop: over the launches' ranges
        var count = min(most, items - first)
        r.step[TK_MR_APPLY, 1 if MULTI else 0](count, count * work, s, first)


def _means_back(mut r: TsRun, x: _Panel, fit: _MiniFit, given: Int, row: Int, at: Int, to: Int) raises -> Int:
    """Of the means of what is above the bias, the third of MultiRocket's features: their gradient (`given`, rows of `row` numbers, these
    features' from `at` on) added to word `to` on for the series x, and what the biases get: its word."""
    var s = _mini_described(r, x, fit, 0, row, at)
    var items = x.n * fit.features
    var tally = r.m.take_words(items)
    var shares = r.m.take_words(items)
    var work = 2 * MR_LENGTH * x.times
    var most = _ranged(items, work)
    for first in range(0, items, most):  # driver-loop: over the launches' ranges
        var count = min(most, items - first)
        r.step[TK_MR_TALLY](count, count * work, s, first, given, tally, shares)
    var numbers = x.n * x.times
    most = _ranged(fit.features, 2 * MR_LENGTH * MR_LENGTH * numbers)
    for first in range(0, fit.features, most):  # driver-loop: over the launches' ranges
        var count = min(most, fit.features - first)
        r.step[TK_MR_SEND](numbers, 2 * MR_LENGTH * MR_LENGTH * numbers * count, s, first, count, tally, to)
    return r.folded(r.turned(shares, x.n, fit.features), x.n, fit.features)


def multi_back(q: Request) raises -> Int:
    """multi_rocket_vjp: what the series and the biases get of a gradient in MultiRocket's features. The mean of what is above a bias moves
    with the numbers under the sums that are above it, and against the bias; the share, the longest stretch and the mean place are counts
    and stand still between two jumps."""
    var r = TsRun(1 << 15, 1 << 15)
    var given = _panel(r, q)
    _long_enough(q, given, MR_LENGTH + 1)
    var scaled = q.whole(TP_NORMALIZED) != 0
    var x = _scaled(r, given) if scaled else given
    var fit = _mini_of(r, q, TA_INTS, TA_BIAS)
    var other = _mini_of(r, q, TA_INTS2, TA_BIAS2)
    var row = 4 * (fit.features + other.features)
    var gradient = _gradient(r, q, x.n * row)
    var apart = _differences(r, x)
    var numbers = x.n * x.times
    var back = r.filled(numbers, 0.0)
    var own = _means_back(r, x, fit, gradient, row, 0, back)
    var of_differences = r.filled(x.n * apart.times, 0.0)
    var others = _means_back(r, apart, other, gradient, row, 4 * fit.features, of_differences)
    r.step[TK_MR_DIFF_BACK](numbers, 2 * numbers, of_differences, x.times, back)
    if scaled:
        back = _scaled_back(r, given, back)
    var answers = Answers(r.lent)
    answers.put(r, String("grad1"), q.array(TA_X).dims, back)
    answers.put(r, String("grad2"), [fit.features], own)
    answers.put(r, String("grad3"), [other.features], others)
    return answers.mint(r)


def mini_transform(q: Request) raises -> Int:
    """MiniRocket's transform, and (form 1) MultiRocket's: (series, features)."""
    var multi = q.whole(TP_FORM) == 1
    var r = TsRun(1 << 15, 1 << 14)
    var x = _panel(r, q)
    _long_enough(q, x, MR_LENGTH + (1 if multi else 0))
    if q.whole(TP_NORMALIZED) != 0:
        x = _scaled(r, x)
    var fit = _mini_of(r, q, TA_INTS, TA_BIAS)
    var answers = Answers(r.lent, q)
    if not multi:
        var to = r.m.take_ints(x.n * fit.features)
        _mini_applied[False](r, x, fit, to, fit.features, 0)
        answers.put_bits(r, String("features"), [x.n, fit.features], to)
        return answers.mint(r)
    var other = _mini_of(r, q, TA_INTS2, TA_BIAS2)
    var apart = _differences(r, x)
    var row = 4 * (fit.features + other.features)
    var to = r.m.take_ints(x.n * row)
    _mini_applied[True](r, x, fit, to, row, 0)
    _mini_applied[True](r, apart, other, to, row, 4 * fit.features)
    answers.put_bits(r, String("features"), [x.n, row], to)
    return answers.mint(r)


# ---------------------------------------------------------------- shapelets


struct _Shapes(ImplicitlyCopyable, Movable):
    """Series and shapelets laid out: the description, and where the windows' places stand."""
    var s: Int
    var x: SeriesSet
    var k: SeriesSet
    var where_: Int

    def __init__(out self, mut r: TsRun, x: SeriesSet, k: SeriesSet, rows: Int) raises:
        """`rows`: the series of the widest launch."""
        self.x = x
        self.k = k
        self.where_ = r.m.take_ints(rows * k.count)
        var d = List[Int](length=HQ_WORDS, fill=0)
        d[HQ_X] = x.at
        d[HQ_T] = x.times
        d[HQ_D] = x.d
        d[HQ_LX] = x.lengths
        d[HQ_S] = k.at
        d[HQ_K] = k.count
        d[HQ_L] = k.times
        d[HQ_LS] = k.lengths
        d[HQ_WHERE] = self.where_
        self.s = r.table(d)

    def near(self, mut r: TsRun, first: Int, rows: Int, to: Int) raises:
        """The distances of `rows` series from series `first` on."""
        r.step[TK_SH_NEAR](rows * self.k.count, 3 * rows * self.k.count * self.x.times * self.k.each(), self.s, to, first)

    def shapelets_back(self, mut r: TsRun, given: Int, first: Int, rows: Int) raises -> Int:
        """What the shapelets get of the distances' gradient at word `given`."""
        var numbers = self.k.count * self.k.each()
        var runs = (rows + SH_RUN - 1) // SH_RUN
        var parts = r.m.take_words(numbers * runs)
        r.step[TK_SH_BACK_S](numbers * runs, 4 * numbers * rows, self.s, parts, given, rows, runs, first)
        return r.folded(parts, runs, numbers)


def _short(mut r: TsRun, q: Request) raises:
    """The refusal of a series shorter than a shapelet. Waits."""
    if r.read_ints(TF_SHORT, 1)[0] != 0:
        raise q.refused("a series is shorter than a shapelet: no window of it can be compared")


def shapelet_distances(q: Request) raises -> Int:
    """shapelet_transform (form 0), its gradient (form 1)."""
    var r = TsRun(4096, 1 << 16)
    var x = series_set(r, q, TA_X, String("X"))
    _fitted(q, TA_START)
    var k = series_set(r, q, TA_START, String("shapelets"))
    as_wide(q, x, k)
    looked(r, q)
    var shapes = _Shapes(r, x, k, x.count)
    var cells = x.count * k.count
    var apart = r.m.take_words(cells)
    shapes.near(r, 0, x.count, apart)
    _short(r, q)
    var answers = Answers(r.lent)
    if q.whole(TP_FORM) == 0:
        answers.put(r, String("distances"), [x.count, k.count], apart)
        answers.put_whole(r, String("locations"), [x.count, k.count], shapes.where_)
        return answers.mint(r)
    var given = _gradient(r, q, cells)
    var to_x = r.m.take_words(x.count * x.each())
    r.step[TK_SH_BACK_X](x.count * x.each(), 4 * x.count * x.each() * k.count, shapes.s, to_x, given)
    var to_k = shapes.shapelets_back(r, given, 0, x.count)
    answers.put(r, String("grad1"), q.array(TA_X).dims, to_x)
    answers.put(r, String("grad2"), q.array(TA_START).dims, to_k)
    return answers.mint(r)


def _sizes(q: Request, x: SeriesSet, classes: Int) raises -> List[Int]:
    """The shapelets' lengths, one each: the rows (length, count) of n_shapelets_per_size, or Grabocka's rule: total_lengths lengths, the
    multiples of shapelet_length times the series' times, and of each the whole part of log10(the windows of all series times one less
    than the classes)."""
    var made = List[Int]()
    var given = q.array(TA_INTS)
    if given.given() and given.count() > 0:
        if given.rank() != 2 or given.dims[1] != 2:
            raise q.refused("n_shapelets_per_size holds rows (length, number of shapelets)")
        var words = fn_lent[DType.int32](given.address, given.count())
        for k in range(given.dims[0]):  # small-loop(the sizes)
            var length = Int(words[2 * k])
            if length < 1 or length > x.times or Int(words[2 * k + 1]) < 1:
                raise q.refused("a shapelet's length is from 1 to the series' " + String(x.times) + " times, and its count at least 1")
            for _ in range(Int(words[2 * k + 1])):  # small-loop(the shapelets)
                made.append(length)
        return made^
    var share = q.real(TF_FIRST)
    if not (share > 0.0) or not (share <= 1.0):
        raise q.refused("shapelet_length is above 0 and at most 1, got " + String(share))
    var base = max(1, Int(share * Float64(x.times)))
    for k in range(q.at_least(TP_SIZE, String("total_lengths"), 1)):  # small-loop(the sizes)
        var length = base * (k + 1)
        if length > x.times:
            break
        var windows = x.count * (x.times - length + 1) * max(classes - 1, 1)
        var count = 0
        while windows >= 10:  # small-loop(the digits)
            windows //= 10
            count += 1
        for _ in range(max(count, 1)):  # small-loop(the shapelets)
            made.append(length)
    return made^


def shapelets_fit(q: Request) raises -> Int:
    """LearningShapelets' fit: shapelets that begin as windows of the series, and a softmax over their distances, moved down the gradient of
    the cross-entropy by batches of the series in their order."""
    var r = TsRun(1 << 14, 1 << 16)
    var x = series_set(r, q, TA_X, String("X"))
    looked(r, q)
    var codes = 0
    var classes = 0
    var c = classes_of(r, q, x.count, codes, classes)
    if c < 2:
        raise q.refused("y holds at least two classes")
    var batch = min(q.at_least(TP_BATCH, String("batch_size"), 1), x.count)
    var shapelets: SeriesSet
    if q.array(TA_START).given():
        if q.array(TA_INTS).given():
            raise q.refused("n_shapelets_per_size and init_shapelets both say which shapelets there are: give one")
        shapelets = series_set(r, q, TA_START, String("init_shapelets"))
        as_wide(q, x, shapelets)
        looked(r, q)
    else:
        var sizes = _sizes(q, x, c)
        var longest = 1
        for j in range(len(sizes)):  # small-loop(the shapelets)
            longest = max(longest, sizes[j])
        var lengths = r.table(sizes)
        shapelets = SeriesSet(r.m.take_words(len(sizes) * longest * x.d), len(sizes), longest, x.d, lengths)
    var k = shapelets.count
    var longest = shapelets.times
    var shapes = _Shapes(r, x, shapelets, batch)
    if not q.array(TA_START).given():
        r.step[TK_SH_DRAW](k, 4 * k * shapelets.each(), shapes.s, x.count, q.whole(TP_SEED))
    var weights = r.filled((k + 1) * c, 0.0)  # (k, c), and after them the biases
    var apart = r.m.take_words(batch * k)
    var scores = r.m.take_words(batch * c)
    var errors = r.m.take_words(batch * c)
    var back = r.m.take_words(batch * k)
    var losses = r.m.take_words(x.count)
    var rate = q.above_zero(TF_RATE, String("learning_rate"))
    var ridge = q.real(TF_RIDGE)
    if not (ridge >= 0.0):
        raise q.refused("weight_regularizer is not negative")
    var down = r.number(-rate)
    var shrink = r.number(-2.0 * rate * ridge)
    var epochs = q.at_least(TP_MOST, String("max_iter"), 1)
    var held = r.mark()
    for epoch in range(epochs):  # driver-loop: over the passes
        if epoch == 1:  # (the first pass has compared every series: a short one is refused here and not after the last)
            _short(r, q)
        for first in range(0, x.count, batch):  # driver-loop: over the batches
            var rows = min(batch, x.count - first)
            shapes.near(r, first, rows, apart)
            r.step[TK_SH_LOGIT](rows * c, 2 * rows * c * k, apart, weights, weights + k * c, k, c, scores)
            r.step[TK_SH_ERROR](rows, 100 * rows * c, scores, c, errors, codes + first, rows, losses + first)
            # (the distances' gradient before the weights move)
            r.step[OK_PRODUCT](rows * k, 2 * rows * k * c, errors, weights, back, rows, k, c)
            var runs = (rows + SH_RUN - 1) // SH_RUN
            var parts = r.m.take_words((k + 1) * c * runs)
            r.step[TK_SH_SLOPE]((k + 1) * c * runs, 2 * (k + 1) * c * rows, apart, errors, parts, k, c, runs, rows)
            var slope = r.folded(parts, runs, (k + 1) * c)
            var moved = shapes.shapelets_back(r, back, first, rows)
            if ridge > 0.0:
                r.step[OK_WITH, OW_AXPY](k * c, 2 * k * c, weights, weights, weights, shrink)
            r.step[OK_WITH, OW_AXPY]((k + 1) * c, 2 * (k + 1) * c, weights, slope, weights, down)
            r.step[OK_WITH, OW_AXPY](k * shapelets.each(), 2 * k * shapelets.each(), shapelets.at, moved, shapelets.at, down)
            r.back(held)
    _short(r, q)
    var total = r.folded(losses, x.count)
    var answers = Answers(r.lent, q)
    answers.put(r, String("shapelets_"), [k, longest, x.d], shapelets.at)
    answers.put(r, String("coef_"), [k, c], weights)
    answers.put(r, String("intercept_"), [c], weights + k * c)
    answers.put_whole(r, String("classes_"), [c], classes)
    var mean = r.read(total, 1)[0] / Float64(x.count)
    var loss = r.number(mean)
    answers.put(r, String("loss_"), List[Int](), loss)
    return answers.mint(r)


def shapelets_apply(q: Request) raises -> Int:
    """LearningShapelets' predict (form 0) and predict_proba (form 1)."""
    var r = TsRun(4096, 1 << 16)
    _fitted(q, TA_START)
    var x = series_set(r, q, TA_X, String("X"))
    var k = series_set(r, q, TA_START, String("shapelets_"))
    as_wide(q, x, k)
    looked(r, q)
    var given = q.array(TA_CLASSES)
    var c = given.count()
    var w = q.array(TA_WEIGHTS)
    var b = q.array(TA_BIAS)
    if w.count() != k.count * c or b.count() != c:
        raise q.refused("coef_ and intercept_ are the fit's")
    var weights = r.array(w)
    var biases = r.array(b)
    var shapes = _Shapes(r, x, k, x.count)
    var apart = r.m.take_words(x.count * k.count)
    shapes.near(r, 0, x.count, apart)
    _short(r, q)
    var scores = r.m.take_words(x.count * c)
    r.step[TK_SH_LOGIT](x.count * c, 2 * x.count * c * k.count, apart, weights, biases, k.count, c, scores)
    var answers = Answers(r.lent, q)
    if q.whole(TP_FORM) == 1:
        var shares = r.m.take_words(x.count * c)
        r.step[TK_SH_ERROR, 1](x.count, 100 * x.count * c, scores, c, shares)
        answers.put(r, String("probabilities"), [x.count, c], shares)
        return answers.mint(r)
    var best = r.m.take_ints(x.count)
    r.step[TK_SH_ERROR, 2](x.count, x.count * c, scores, c, best)
    answers.put_whole(r, String("labels"), [x.count], named(r, r.labels(given), best, x.count))
    return answers.mint(r)


# ---------------------------------------------------------------- series scaled and resampled


def _over_series[PART: Int](mut r: TsRun, x: SeriesSet, about: Int = 0) raises -> Int:
    """TK_SC_PART's number of each coordinate over the times of every series: x.d words, a series at a time and those folded."""
    var parts = r.m.take_words(x.count * x.d)
    r.step[TK_SC_PART, PART](x.count * x.d, 3 * x.count * x.each(), x.at, x.times, x.d, x.lengths, parts, x.count, about)
    return r.folded[PART >= 2](parts, x.count, x.d)


def scale(q: Request) raises -> Int:
    """TimeSeriesScalerMeanVariance (form 0) and TimeSeriesScalerMinMax (form 1)."""
    var r = TsRun(4096, 1 << 14)
    var x = series_set(r, q, TA_X, String("X"))
    looked(r, q)
    if q.whole(TP_WORD) == 0 and x.d > 1:  # per_feature=False: a series' coordinates are one list of numbers, scaled by one pair
        var lengths = r.m.take_ints(x.count)
        r.step[TK_KM_LENGTH, 3](x.count, x.count, x.lengths, lengths, x.d)
        x = SeriesSet(x.at, x.count, x.times * x.d, 1, lengths)
    var together = q.whole(TP_BY_SERIES) == 0  # per_timeseries=False: one pair a coordinate, from the times of every series
    var count = x.d if together else x.count * x.d
    var own = r.m.take_words(2 * count)
    var first = q.real(TF_FIRST)
    var second = q.real(TF_SECOND)
    var numbers = x.count * x.each()
    if q.whole(TP_FORM) == 1:
        var pair = fn_lent[DType.float64](q.a[unsafe_offset=TA_GRAD], 2)  # (value_range, two numbers of the host's)
        first = pair[0]
        second = pair[1]
        if not (second > first):
            raise q.refused("value_range is a pair (least, greatest), the second above the first")
        if together:
            var least = _over_series[3](r, x)
            var most = _over_series[2](r, x)
            r.step[TK_SC_PAIR, 2](count, 4 * count, least, most, own)
        else:
            r.step[TK_SC_STATS, 1](count, 2 * numbers, x.at, x.times, x.d, x.lengths, own)
        second = second - first
    elif together:
        var times = r.m.take_words(x.count)
        r.step[TK_SC_PART, 4](x.count, x.count, x.at, x.times, x.d, x.lengths, times, x.count)
        var all = r.folded(times, x.count)
        var sums = _over_series[0](r, x)
        r.step[TK_SC_PAIR](count, 8 * count, sums, all, own)
        var squares = _over_series[1](r, x, own)
        r.step[TK_SC_PAIR, 1](count, 16 * count, squares, all, own)
    else:
        r.step[TK_SC_STATS](count, 8 * numbers, x.at, x.times, x.d, x.lengths, own)
    var line = r.numbers([second, first])
    var made = r.m.take_words(numbers)
    if together:
        r.step[TK_SC_APPLY, 1](numbers, 8 * numbers, x.at, x.times, x.d, x.lengths, own, line, made)
    else:
        r.step[TK_SC_APPLY](numbers, 8 * numbers, x.at, x.times, x.d, x.lengths, own, line, made)
    var answers = Answers(r.lent)
    answers.put(r, String("X_scaled"), q.array(TA_X).dims, made)
    return answers.mint(r)


def resize(q: Request) raises -> Int:
    """TimeSeriesResampler."""
    var r = TsRun(4096, 1 << 14)
    var x = series_set(r, q, TA_X, String("X"))
    looked(r, q)
    var size = q.whole(TP_SIZE)
    if size < 1:  # as many as the longest series has
        var lengths = r.read_ints(x.lengths, x.count)
        size = 1
        for k in range(x.count):  # small-loop(the series' lengths, a number each)
            size = max(size, Int(lengths[k]))
    var numbers = x.count * size * x.d
    var made = r.m.take_words(numbers)
    r.step[TK_SC_RESIZE](numbers, 8 * numbers, x.at, x.times, x.d, x.lengths, size, made)
    var answers = Answers(r.lent)
    answers.put(r, String("X_resampled"), [x.count, size, x.d], made)
    return answers.mint(r)
