# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER OF THE DETECTORS AND THE QUANTILE: a record made, and a batch folded into it. A batch is one launch, a unit a stream, or, of a very long
one, a launch a run of rows: no device thread then runs longer than a GPU lets one. The record stays on the column between two of them, so how a
stream is cut, by the caller or here, changes no word. Nothing comes home. State: none."""
from core.d64_words import dw
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from streaming.request import Given, StreamAnswers
from streaming.words import (
    AD_USED, DD_LEN, DD_P_LEAST, DD_SUM_LEAST, DD_S_LEAST, DK_ADWIN, DK_DDM, DK_EDDM, DK_KSWIN, DK_PAGE_HINKLEY, DK_QUANTILE, DT_KIND, ED_LEN, KW_RING,
    PH_DOWN_MOST, PH_LEN, PH_UP_LEAST, QT_LEN, QT_PLACE, QT_Q, QT_WANTED, SC_DETECT, SC_QUANTILE_BACK, SC_TELL, SC_WINDOW_PULL,
    adwin_words,
)

#: the numbers a launch's longest unit works through: a GPU ends a launch that runs for seconds
comptime _LAUNCH_WORK = 4194304


def detector_words(kind: Int, most: Int, window: Int) -> Int:
    """The words of one stream's record."""
    if kind == DK_ADWIN:
        return adwin_words(most)
    if kind == DK_DDM:
        return DD_LEN
    if kind == DK_EDDM:
        return ED_LEN
    if kind == DK_PAGE_HINKLEY:
        return PH_LEN
    if kind == DK_KSWIN:
        return KW_RING + window
    return QT_LEN


def _infinite() -> Float64:
    return Float64(1) / Float64(0)


def ks_critical(stat: Int, alpha: Float64) -> Int:
    """The least k for which two samples of n = `stat` numbers whose distributions differ by k / n somewhere are a change: k / n above 0.1, and the
    chance of it under one law at most alpha. Of two samples of one size that chance is exactly
        2 sum_{j = 1, 2, ..} (-1)^(j - 1) C(2 n, n - j k) / C(2 n, n)
    (B. V. Gnedenko and V. S. Korolyuk, 1951), each ratio the product of (n - i) / (n + 1 + i) over i < j k."""
    for k in range(1, stat + 1):  # small-loop(the distances there are)
        var chance = 0.0
        var share = 1.0
        var sign = 1.0
        for i in range(stat):  # small-loop(the steps of the walk)
            share = share * (Float64(stat - i) / Float64(stat + 1 + i))
            if (i + 1) % k == 0:
                chance += sign * share
                sign = -sign
        if 2.0 * chance <= alpha and 10 * k > stat:
            return k
    return stat + 1


struct DetectorAsked(Movable):
    """The settings of a new record, by place."""

    var kind: Int
    var numbers: List[Float64]

    def __init__(out self, kind: Int, words: Int):
        self.kind = kind
        self.numbers = List[Float64](length=words, fill=0.0)
        self.numbers[DT_KIND] = Float64(kind)
        if kind == DK_ADWIN:
            self.numbers[AD_USED] = 1.0
        elif kind == DK_DDM:
            self.numbers[DD_P_LEAST] = _infinite()
            self.numbers[DD_S_LEAST] = _infinite()
            self.numbers[DD_SUM_LEAST] = _infinite()
        elif kind == DK_PAGE_HINKLEY:
            self.numbers[PH_UP_LEAST] = _infinite()
            self.numbers[PH_DOWN_MOST] = -_infinite()

    def set_quantile(mut self, q: Float64):
        self.numbers[QT_Q] = q
        var wanted: List[Float64] = [1.0, 1.0 + 2.0 * q, 1.0 + 4.0 * q, 3.0 + 2.0 * q, 5.0]
        for k in range(5):  # small-loop(the five markers)
            self.numbers[QT_PLACE + k] = Float64(k + 1)
            self.numbers[QT_WANTED + k] = wanted[k]


struct DetectorAnswers(Movable):
    """Where the answers of a call go: the record, the three numbers every detector has, then ADWIN's window or the quantile's value."""

    var state: Given
    var told: List[Given]

    def __init__(out self, mut answers: StreamAnswers, kind: Int, streams: Int, words: Int, alone: Bool) raises:
        """`alone`: one stream, whose answers are numbers and not arrays."""
        self.state = answers.add("state", [streams, words], MEMBER_F64)
        self.told = List[Given]()
        var shape = List[Int]()
        if not alone:
            shape.append(streams)
        if kind == DK_QUANTILE:
            for _ in range(3):  # small-loop(what a quantile has not)
                self.told.append(Given())
            self.told.append(answers.add("value", shape, MEMBER_F64))
            return
        self.told.append(answers.add("drift_detected", shape, MEMBER_I64))
        if kind == DK_DDM or kind == DK_EDDM:
            self.told.append(answers.add("warning_detected", shape, MEMBER_I64))
        else:
            self.told.append(Given())
        self.told.append(answers.add("n_detections", shape, MEMBER_I64))
        if kind == DK_ADWIN:
            self.told.append(answers.add("estimation", shape, MEMBER_F64))
            self.told.append(answers.add("width", shape, MEMBER_I64))
            self.told.append(answers.add("total", shape, MEMBER_F64))
            self.told.append(answers.add("variance", shape, MEMBER_F64))


comptime _TOLD = 7


def _tell_on[C: WordColumn, KIND: Int](mut c: C, streams: Int, words: Int, at: Int, to: DetectorAnswers) raises:
    c.run[SC_TELL, KIND](streams, 0, 0, 32, QuadArgs(0, words, at, streams))
    c.give(0, streams * words, to.state.address, True, to.state.there)
    for k in range(len(to.told)):  # small-loop(the answers)
        c.give(at + k * streams, streams, to.told[k].address, True, to.told[k].there)


def detector_made_on[C: WordColumn](asked: DetectorAsked, streams: Int, to: DetectorAnswers) raises:
    """`streams` empty records."""
    var words = len(asked.numbers)
    var c = C(streams * words + _TOLD * streams, 1)
    var all = List[UInt64](capacity=streams * words)
    for _ in range(streams):  # small-loop(the streams)
        for k in range(words):  # small-loop(a record)
            all.append(dw(asked.numbers[k]))
    c.put(0, all^)
    if asked.kind == DK_ADWIN:
        _tell_on[C, DK_ADWIN](c, streams, words, streams * words, to)
    elif asked.kind == DK_QUANTILE:
        _tell_on[C, DK_QUANTILE](c, streams, words, streams * words, to)
    else:
        _tell_on[C, DK_DDM](c, streams, words, streams * words, to)
    c.finish()


def window_pulled_on[C: WordColumn](state: Given, streams: Int, words: Int, x: Given, n: Int, bars: List[Given], to: Given) raises:
    """The gradient in n rows of `streams` values, of a number whose gradients in the windows' means, totals and variances are `bars` (one without
    an address: 0); `state` the records after the rows."""
    var x_at = streams * words
    var bars_at = x_at + n * streams
    var made = bars_at + 3 * streams
    var c = C(made + n * streams, 1)
    c.load(0, state.address, streams * words, state.wide, state.there)
    c.load(x_at, x.address, n * streams, x.wide, x.there)
    for k in range(3):  # small-loop(the three answers)
        if bars[k].address == 0:
            c.put(bars_at + k * streams, List[UInt64](length=streams, fill=UInt64(0)))
        else:
            c.load(bars_at + k * streams, bars[k].address, streams, bars[k].wide, bars[k].there)
    c.run[SC_WINDOW_PULL](n * streams, 0, 0, 16, QuadArgs(0, words, x_at, streams, n, bars_at, made))
    c.give(made, n * streams, to.address, to.wide, to.there)
    c.finish()


def quantile_pulled_on[C: WordColumn](state: Given, streams: Int, x: Given, n: Int, bar: Given, to: Given) raises:
    """The gradient in n rows of `streams` values, of a number whose gradients in the estimates after them are `bar`; `state` the records BEFORE the
    rows. The values are folded as detector_fed_on folds them, each record kept as it stood, and then gone through backwards."""
    var x_at = streams * QT_LEN
    var kept = x_at + n * streams
    var bars = kept + n * streams * QT_LEN
    var given = bars + 5 * streams
    var made = given + streams
    var c = C(made + n * streams, 1)
    c.load(0, state.address, streams * QT_LEN, state.wide, state.there)
    c.load(x_at, x.address, n * streams, x.wide, x.there)
    c.load(given, bar.address, streams, bar.wide, bar.there)
    var span = _LAUNCH_WORK // 128
    var first = 0
    while first < n:  # driver-loop: over the launches of a long batch, as in detector_fed_on
        var count = min(span, n - first)
        c.run[SC_QUANTILE_BACK, 0](streams, 0, 0, 96 * count, QuadArgs(0, x_at, kept, bars, made, first, count, streams))
        first += count
    c.run[SC_QUANTILE_BACK, 2](streams, 0, 0, 16, QuadArgs(0, x_at, kept, bars, given))
    while first > 0:  # driver-loop: over the same launches from the last to the first
        var count = min(span, first)
        first -= count
        c.run[SC_QUANTILE_BACK, 1](streams, 0, 0, 128 * count, QuadArgs(0, x_at, kept, bars, made, first, count, streams))
    c.give(made, n * streams, to.address, to.wide, to.there)
    c.finish()


def detector_fed_on[C: WordColumn, KIND: Int](state: Given, streams: Int, words: Int, x: Given, n: Int, work: Int, changes: Given, warnings: Given,
                                              to: DetectorAnswers) raises:
    """n rows of `streams` values into the records. `work`: the operations of a value."""
    var x_at = streams * words
    var flags = x_at + n * streams
    var warned = flags + n * streams
    var told = warned + n * streams
    var c = C(told + _TOLD * streams, 1)
    c.load(0, state.address, streams * words, state.wide, state.there)
    c.load(x_at, x.address, n * streams, x.wide, x.there)
    var span = max(_LAUNCH_WORK // work, 1)
    var slots = 2 * (words - KW_RING) if KIND == DK_KSWIN else 0
    var first = 0
    while first < n:  # driver-loop: over the launches of a long batch, each of which goes on from the record the one before left
        var count = min(span, n - first)
        c.run[SC_DETECT, KIND](streams, slots, 0, work * count, QuadArgs(0, words, x_at, flags, warned, first, count, streams))
        first += count
    c.give(flags, n * streams, changes.address, True, changes.there)
    c.give(warned, n * streams, warnings.address, True, warnings.there)
    _tell_on[C, KIND](c, streams, words, told, to)
    c.finish()
