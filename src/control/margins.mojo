# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STABILITY MARGINS OF A LOOP (lane w1314), for control.margin, over the frequency response the library has (signal.system_freqresp).

  the gain margin    1 / |H(i w)| where the response crosses the negative real axis, Im H = 0 and Re H < 0
  the phase margin   180 degrees and the angle of H(i w), in (-180, 180], where |H| = 1
Of several crossings the one nearest to instability: the gain margin nearest to 1 as a factor, the phase margin of least size.

THE SEARCH. The response is read on the frequencies the system's own poles and zeros place (or, of a sampled system, on the half circle), and beyond
their ends by decades, where the response is a power of the frequency: a gain that is 1 out there crosses once. A crossing is a change of
sign between two frequencies; every interval that holds one is cut into _CUTS parts, all of them in one call, until its ends are neighbours in
float64. A change of sign at a pole on the axis is no crossing: there the numbers do not close in on 0, or on 1. TWO CROSSINGS BETWEEN TWO
NEIGHBOURING FREQUENCIES of the first grid are not seen; the grid has _GRID.

WHAT COMES HOME: the response, two numbers a frequency; where the next ones are read depends on it. SERIAL BY NATURE in the _ROUNDS rounds; the
frequencies of a round are one launch. The arithmetic here is on 64-bit words, one rounding an operation: the same on every host. No state."""
from control.linear_run import LinearRun, library_words
from core.library_call import LibraryCall
from core.atan_d64 import datan2_words
from core.d64_words import D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfma, dgt, dle, dlt, dmul, dneg, dsub, dv, dw
from core.member_schema_types import SCHEMA_VALUE_INT, SchemaValue
from core.verify_c import verify_c_result_free

comptime _GRID = 2000
comptime _CUTS = 16
comptime _ROUNDS = 13         # 16^13 = 2^52: from a decade to float64's spacing
comptime _DECADES = 30        # past either end, for |H| = 1
comptime _NEAR = 6            # below the first frequency of a sampled system, for the sign of Im H
comptime _PI = dw(3.141592653589793)
comptime _DEGREES = dw(57.29577951308232)
comptime _CLOSED = dw(1.0e-3)  # how near to a crossing's own number the ends of its last interval are


struct Margins(ImplicitlyCopyable, Movable):
    """float64 words: the gain margin and the frequency it stands at, the phase margin (degrees) and its own. Without a crossing: infinite, at no
    frequency (NaN)."""

    var gain: D64
    var gain_nearness: D64  # the factor from 1, at least 1
    var phase_at: D64       # where the PHASE crosses: the gain margin's frequency
    var phase: D64
    var gain_at: D64        # where the GAIN is 1: the phase margin's

    def __init__(out self):
        self.gain = D64_INF
        self.gain_nearness = D64_INF
        self.phase_at = D64_NAN
        self.phase = D64_INF
        self.gain_at = D64_NAN

    def crossed(mut self, w: D64, size: D64):
        """A gain margin 1 / size at the frequency w."""
        var margin = ddiv(D64_ONE, size)
        var nearness = margin if dgt(margin, D64_ONE) else size
        if dlt(nearness, self.gain_nearness):
            self.gain_nearness = nearness
            self.gain = margin
            self.phase_at = w

    def turned(mut self, w: D64, re: D64, im: D64):
        """A phase margin at the frequency w, where the response is re + i im: the angle of its negative."""
        var angle = dmul(_DEGREES, datan2_words(dneg(im), dneg(re)))
        if dlt(dabs(angle), dabs(self.phase)):
            self.phase = angle
            self.gain_at = w


struct _Loop(Movable):
    """The system where signal reads it."""

    var places: List[Int]
    var n: Int
    var there: Bool
    var discrete: Bool
    var function: Int  # signal's, found at the first response (-1: not yet)

    def __init__(out self, mut run: LinearRun, a: Int, b: Int, c: Int, d: Int, discrete: Bool) raises:
        self.places = [run.placed(a), run.placed(b), run.placed(c), run.placed(d)]
        self.n = run.kit.r(a)
        self.there = run.kit.resident
        self.discrete = discrete
        self.function = -1

    def response(mut self, mut w: List[UInt64]) raises -> List[UInt64]:
        """H at the frequencies w, (re, im) a frequency; without any: at _GRID that the system places, which are then w. A sampled system's are
        in radians a sample."""
        var call = LibraryCall(String("signal.system_freqresp"))
        call.array(String("A"), self.places[0], self.there, [self.n, self.n])
        call.array(String("B"), self.places[1], self.there, [self.n, 1])
        call.array(String("C"), self.places[2], self.there, [1, self.n])
        call.array(String("D"), self.places[3], self.there, [1, 1])
        var step: List[Float64] = [1.0]  # (a response in radians a sample is the same at every step)
        if self.discrete:
            call.number(String("dt"), Int(step.unsafe_ptr()))
        var given = len(w) > 0
        var count = len(w) if given else _GRID
        if given:
            var numbers = List[Float64](capacity=count)
            for k in range(count):  # small-loop(the search's frequencies)
                numbers.append(dv(w[k]))
            call.setting(String("w"), SchemaValue(numbers^))
        else:
            call.setting(String("n"), SchemaValue(SCHEMA_VALUE_INT, Float64(count), String("")))
        if self.function < 0:
            self.function = call.found()
        var handle = call.run_of(self.function)
        _ = len(step)  # read through its address during the call
        var made = List[UInt64]()
        try:
            if not given:
                w = library_words(handle, String("w"), count)
            made = library_words(handle, String("H"), 2 * count)
        finally:
            verify_c_result_free(handle)
        return made^


def _side(re: D64, im: D64, of_gain: Bool) -> Int:
    """The sign of |H|^2 - 1, or of Im H; 0 for 0 and for no number."""
    var above = im
    if of_gain:
        above = dsub(dfma(re, re, dmul(im, im)), D64_ONE)
    if dgt(above, D64_ZERO):
        return 1
    return -1 if dlt(above, D64_ZERO) else 0


def _between(w: List[UInt64], h: List[UInt64], first: Int, count: Int, of_gain: Bool, only_first: Bool, mut low: List[UInt64], mut high: List[UInt64]):
    """The intervals of the `count` ascending frequencies from `first` on whose ends lie on two sides, appended (`only_first`: the first one)."""
    var last = 0
    var at = first
    for k in range(first, first + count):  # small-loop(the search's frequencies)
        var side = _side(h[2 * k], h[2 * k + 1], of_gain)
        if side == 0:
            continue
        if last != 0 and side != last:
            low.append(w[at])
            high.append(w[k])
            if only_first:
                return
        last = side
        at = k


struct _Read(Movable):
    """Frequencies, ascending, and the response at each."""

    var w: List[UInt64]
    var h: List[UInt64]

    def __init__(out self):
        self.w = List[UInt64]()
        self.h = List[UInt64]()

    def put(mut self, w: List[UInt64], h: List[UInt64], first: Int, end: Int):
        """The frequencies first .. end - 1 of a reading."""
        self.w.extend(Span(w)[first : end])
        self.h.extend(Span(h)[2 * first : 2 * end])


def stability_margins(mut run: LinearRun, a: Int, b: Int, c: Int, d: Int, discrete: Bool) raises -> Margins:
    """The margins of the system of one input and one output (module note); a sampled system's frequencies in radians a sample."""
    var loop = _Loop(run, a, b, c, d, discrete)
    var w = List[UInt64]()
    var h = loop.response(w)
    # the decades past the ends: below, ascending, then above (a sampled system has none above)
    var least = w[1] if discrete else w[0]
    var most = w[len(w) - 1]
    var ends = List[UInt64]()
    var by = 1.0
    var powers = List[Float64]()
    for _ in range(_DECADES):  # small-loop(the decades)
        by *= 10.0
        powers.append(by)
    for k in range(_DECADES):  # small-loop(the decades below, the lowest first)
        ends.append(ddiv(least, dw(powers[_DECADES - 1 - k])))
    var above = 0
    if discrete:
        ends.append(_PI)
    else:
        above = _DECADES
        for k in range(_DECADES):  # small-loop(the decades above)
            ends.append(dmul(most, dw(powers[k])))
    var far = loop.response(ends)
    var low = List[UInt64]()
    var high = List[UInt64]()
    # where Im H changes its sign: on the grid, whose ends lie past every pole and zero (further out rounding decides the sign)
    var near = _NEAR if discrete else 0
    var start = 1 if discrete else 0  # (at 0 a sampled response is real)
    var phase = _Read()
    phase.put(ends, far, _DECADES - near, _DECADES)
    phase.put(w, h, start, len(w))
    _between(phase.w, phase.h, 0, len(phase.w), False, False, low, high)
    var phases = len(low)
    # and where |H| passes 1
    var size_read = _Read()
    size_read.put(ends, far, 0, _DECADES)
    size_read.put(w, h, start, len(w))
    size_read.put(ends, far, _DECADES, _DECADES + above)
    _between(size_read.w, size_read.h, 0, len(size_read.w), True, False, low, high)
    var made = Margins()
    if discrete:
        # half a turn a sample: the response is real there, and the last frequency there is
        var re = far[2 * _DECADES]
        if dlt(re, D64_ZERO) and dlt(dabs(re), D64_INF) and dle(dabs(far[2 * _DECADES + 1]), dmul(_CLOSED, dabs(re))):
            made.crossed(_PI, dabs(re))
    var count = len(low)
    if count == 0:
        return made
    for _ in range(_ROUNDS):  # driver-loop: over the rounds, each inside the intervals of the one before
        var points = List[UInt64](capacity=count * (_CUTS + 1))
        for k in range(count):  # small-loop(the crossings)
            var part = dmul(dsub(high[k], low[k]), dw(1.0 / Float64(_CUTS)))
            for j in range(_CUTS):  # small-loop(the cuts)
                points.append(dfma(part, dw(Float64(j)), low[k]))
            points.append(high[k])
        var there = loop.response(points)
        for k in range(count):  # small-loop(as above)
            var one_low = List[UInt64]()
            var one_high = List[UInt64]()
            _between(points, there, k * (_CUTS + 1), _CUTS + 1, k >= phases, True, one_low, one_high)
            if len(one_low) > 0:
                low[k] = one_low[0]
                high[k] = one_high[0]
    var last = low.copy()
    last.extend(Span(high))
    var held = loop.response(last)
    for k in range(count):  # small-loop(as above)
        var re = held[2 * k]
        var im = held[2 * k + 1]
        var other_re = held[2 * (count + k)]
        var other_im = held[2 * (count + k) + 1]
        if k < phases:
            if (dlt(re, D64_ZERO) and dlt(other_re, D64_ZERO) and dle(dabs(im), dmul(_CLOSED, dabs(re)))
                    and dle(dabs(other_im), dmul(_CLOSED, dabs(other_re)))):
                made.crossed(low[k], dabs(re))
            continue
        var size = dfma(re, re, dmul(im, im))
        var other = dfma(other_re, other_re, dmul(other_im, other_im))
        if dle(dabs(dsub(size, D64_ONE)), _CLOSED) and dle(dabs(dsub(other, D64_ONE)), _CLOSED):
            made.turned(low[k], re, im)
    return made
