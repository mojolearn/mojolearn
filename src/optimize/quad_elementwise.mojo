# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's elementwise functions (lane w751): tanhsinh, one integral an element of arrays that broadcast, and
nsum, one series an element, written against a column (optimize/quad_column.mojo). What an element knows stays in the
column's words; a round is a few launches over every element, the ones that have ended doing nothing, and the driver
reads one word an element: whether it goes on.

A LEVEL of tanhsinh evaluates every element at both sides of the abscissas the level adds; the abscissas of a level are
made once (scipy's pair cache). A long series is summed in blocks of whole runs, so where a block ends changes no word.

scipy's settings for float64 values: the base step from float64's smallest normal number, rtol = eps^0.75 (tanhsinh) or
eps^0.5 (nsum), eps = 2^-52."""
from checks.numerics import identical_exp64, identical_log64, identical_mul64
from core.d64_words import dsqrt64, dv, dw
from optimize.quad_adaptive import QuadProgram
from optimize.quad_column import QUAD_MOST_VALUES, QuadColumn
from optimize.quad_words import (
    NS_COUNT, NS_ERR, NS_LEN, NS_NFEV, NS_STATUS, NS_SUM, QC_FIELD, QC_NS_BEGIN, QC_NS_END, QC_NS_FOLD, QC_NS_GATHER,
    QC_LOGS, QC_NS_PICK, QC_NS_VALUE, QC_PICKS, QC_SPREAD, QC_TS_BEGIN, QC_TS_PAIR, QC_TS_POINT, QC_TS_RUN,
    QC_TS_STEP, QUAD_RUN, QuadArgs, TS_BASE, TS_ERR, TS_FLIP, TS_LEN, TS_NFEV, TS_NIT, TS_RUN, TS_S1, TS_STATUS,
    TSS_GOES_ON, quad_runs, ts_level_count, ts_level_first,
)

#: The words before the elements': the base step, atol and rtol.
comptime _SETTINGS = 3
comptime QUAD_EPS_LOG = Float64(-36.043653389117156)  # log(2^-52) = -52 log 2
#: scipy's levels of the integrals nsum takes
comptime _NS_MIN_LEVEL = 2
comptime _NS_MAX_LEVEL = 10


#: a source that is no array of the caller: 0, 1, 2, .. (the values of a program that answers several)
comptime QUAD_COUNTING = -1


@fieldwise_init
struct QuadSource(Copyable, Movable):
    """An array of the caller: its float64 numbers (address 0: the one number 1; QUAD_COUNTING) and its strides along the
    answer's axes, 0 where it repeats."""

    var address: Int
    var count: Int
    var strides: List[Int]


struct ElementAnswer(Movable):
    """The answers, one an element: two numbers and the integers scipy gives."""

    var value: List[Float64]
    var error: List[Float64]
    var status: List[Int]
    var nfev: List[Int]
    var levels: List[Int]
    var turned: Bool          # some element's limits fall
    var angle: List[Float64]  # with log=True: the imaginary part of a logarithm, pi of a negative integral

    def __init__(out self, count: Int):
        self.turned = False
        self.angle = List[Float64]()
        self.value = List[Float64](capacity=count)
        self.error = List[Float64](capacity=count)
        self.status = List[Int](capacity=count)
        self.nfev = List[Int](capacity=count)
        self.levels = List[Int](capacity=count)


def quad_base_step() -> Float64:
    """scipy's `_get_base_step`: asinh(log(2 / fmin - 1) / pi) / 8 for fmin = 4 times the smallest normal float64: 2 /
    fmin is 2^1021 (less 1, the same float64), whose logarithm is 1021 log 2."""
    var x = 707.70327135170416092 / 3.141592653589793
    return identical_log64(x + dsqrt64(identical_mul64(x, x) + 1.0)) / Float64(TS_BASE)


struct _Elements(Movable):
    """Where the elements' words stand in the column's."""

    var program: QuadProgram
    var fields: Int   # an element's own words before the program's other inputs
    var tail: Int     # and those inputs
    var stride: Int   # an element's state
    var geometry: Int
    var sources: Int  # the sources' count
    var words: Int
    var states: Int
    var pairs: Int
    var end: Int      # what follows is a round's
    var together: Int
    var made: Int     # the levels whose pairs are made

    def __init__(out self, program: QuadProgram, fields: Int, stride: Int, sources: Int, picks: Bool = False):
        """`picks`: the last source is the number of the element's value of the program (QC_PICKS)."""
        self.program = program
        self.fields = fields
        self.tail = sources - fields - (1 if picks else 0)
        self.stride = stride
        self.geometry = _SETTINGS
        self.sources = sources
        self.words = 0
        self.states = 0
        self.pairs = 0
        self.end = 0
        self.together = 1
        self.made = 0

    def place[C: QuadColumn](mut self, mut c: C, shape: List[Int], sources: List[QuadSource], count: Int, maxlevel: Int,
                             atol: Float64, rtol: Float64) raises:
        """The caller's arrays into the column, once, and the places of the parts."""
        self.together = max(min(QUAD_MOST_VALUES // (2 * max(ts_level_count(maxlevel), 1024)), count), 1)
        var arrays = self.geometry + 9 + 9 * self.sources
        var total = 0
        for s in range(len(sources)):  # small-loop(the arrays)
            total += sources[s].count
        self.words = arrays + total
        self.states = self.words + self.together * self.sources
        self.pairs = self.states + self.together * self.stride
        self.end = self.pairs + 2 * (ts_level_first(maxlevel) + ts_level_count(maxlevel))
        c.room(0, self.end)
        var head = List[UInt64](capacity=arrays)
        head.append(dw(quad_base_step()))
        head.append(dw(atol))
        head.append(dw(rtol))
        head.append(UInt64(len(shape)))
        for k in range(8):  # small-loop(the axes)
            head.append(UInt64(shape[k] if k < len(shape) else 1))
        var at = arrays
        for s in range(len(sources)):  # small-loop(the arrays)
            head.append(UInt64(at))
            for k in range(8):  # small-loop(the axes)
                head.append(UInt64(sources[s].strides[k] if k < len(shape) else 0))
            if sources[s].address == 0:  # nsum's step, not given
                c.put(at, List[UInt64](length=1, fill=dw(1.0)))
            elif sources[s].address == QUAD_COUNTING:
                var numbers = List[UInt64](capacity=sources[s].count)
                for k in range(sources[s].count):  # small-loop(the values a program answers)
                    numbers.append(dw(Float64(k)))
                c.put(at, numbers^)
            else:
                c.put_array(at, sources[s].address, sources[s].count)
            at += sources[s].count
        c.put(0, head^)

    def args(self) -> QuadArgs:
        return QuadArgs(i0=self.states, i1=self.stride, i2=self.words, i3=self.sources, i4=self.tail, i9=self.program.at)

    def spread[C: QuadColumn](self, mut c: C, first: Int, count: Int) raises:
        c.run[QC_SPREAD](count, 0, 16 * self.sources, QuadArgs(self.geometry, self.sources, self.words, self.sources,
                                                               first))

    def column[C: QuadColumn](self, mut c: C, count: Int, field: Int) raises -> List[UInt64]:
        """One word of every element's state."""
        c.room(self.end, self.end + count)
        c.run[QC_FIELD](count, 0, 1, QuadArgs(self.states + field, self.stride, self.end))
        return c.take(self.end, count)

    def goes_on[C: QuadColumn](self, mut c: C, count: Int) raises -> Bool:
        var status = self.column(c, count, TS_STATUS)
        for e in range(count):  # driver-loop: over the elements' status words (whether there is a next round)
            if status[e] == UInt64(TSS_GOES_ON):
                return True
        return False

    def integrate[C: QuadColumn, POINT: Int = QC_TS_POINT](mut self, mut c: C, count: Int, minlevel: Int,
                                                           maxlevel: Int, kind: Int = 0, second: Int = 0,
                                                           power: Int = 0) raises:
        """The levels, from 0 .. minlevel at once, until every element has ended or maxlevel is done. POINT: the launch that
        makes the values, QC_TS_POINT's or one that weighs them (optimize/density_cells.mojo, by `kind`, `second`,
        `power`); of logarithms (QC_LOGS), so are the sums."""
        comptime SUMS = POINT // QC_LOGS % 2 * QC_LOGS
        if not self.goes_on(c, count):
            return
        var slots = self.program.slots
        var low = 0
        var level = minlevel
        while True:  # driver-loop: over the levels
            while self.made <= level:  # driver-loop: over the levels whose abscissas are not made yet
                var k = self.made
                c.run[QC_TS_PAIR](ts_level_count(k), 0, 100, QuadArgs(self.pairs + 2 * ts_level_first(k), k, 0))
                self.made += 1
            var values = self.end
            for k in range(low, level + 1):  # small-loop(the levels of a round)
                values += count * 2 * quad_runs(ts_level_count(k)) * TS_RUN
            c.room(self.end, values + count * 2 * ts_level_count(level) + (count * 2 if level == 1 else 0))
            var at = self.end
            for k in range(low, level + 1):  # small-loop(the levels of a round)
                var n = ts_level_count(k)
                var runs = quad_runs(n)
                var a = self.args()
                a.i2 = self.words + self.fields
                a.i5 = self.pairs + 2 * ts_level_first(k)
                a.i6 = n
                a.i7 = values
                a.i8 = at
                a.i10 = kind
                a.i11 = second
                a.i12 = power
                c.run[POINT](count * 2 * n, slots, 8 * slots, a)
                c.run[QC_TS_RUN + SUMS](count * 2 * runs, 0, 8 * (n // runs), a)
                at += count * 2 * runs * TS_RUN
            c.run[QC_TS_STEP + SUMS](count, 0, 100, QuadArgs(self.states, self.stride, self.end, low, level, count, 0))
            if level >= maxlevel or not self.goes_on(c, count):
                return
            level += 1
            low = level


def tanhsinh_run[C: QuadColumn, LOG: Bool, PICK: Bool](
    mut c: C, program: QuadProgram, shape: List[Int], sources: List[QuadSource], count: Int, minlevel: Int, maxlevel: Int,
    atol: Float64, rtol: Float64) raises -> ElementAnswer:
    """scipy's `tanhsinh` for `count` elements of `shape`; the sources are a, b and the program's inputs after x. LOG: the
    program answers the integrand's logarithm, atol and rtol are logarithms, and so are the answers (`angle`: pi where the
    limits fall and the integral is negative). PICK (preserve_shape): the last source is the number of the element's
    value of the program."""
    comptime MORE = (QC_LOGS if LOG else 0) + (QC_PICKS if PICK else 0)
    var answer = ElementAnswer(count)
    var own = _Elements(program, 2, TS_LEN, len(sources), PICK)
    own.place(c, shape, sources, count, maxlevel, atol, rtol)
    var first = 0
    while first < count:  # driver-loop: over the parts of the elements (one unless they are many)
        var n = min(own.together, count - first)
        own.spread(c, first, n)
        c.run[QC_TS_BEGIN + MORE](n, program.slots, 8 * program.slots, own.args())
        own.integrate[C, QC_TS_POINT + MORE](c, n, min(minlevel, maxlevel), maxlevel)
        var states = c.take(own.states, n * TS_LEN)
        for e in range(n):  # driver-loop: over the elements (PACK)
            var at = e * TS_LEN
            var value = dv(states[at + TS_S1])
            var turned = states[at + TS_FLIP] != UInt64(0)
            answer.turned = answer.turned or turned
            comptime if LOG:
                answer.value.append(value)
                answer.angle.append(3.141592653589793 if turned else 0.0)
            else:
                answer.value.append(-value if turned else value)
            answer.error.append(dv(states[at + TS_ERR]))
            var status = Int(states[at + TS_STATUS])
            answer.status.append(-2 if status == TSS_GOES_ON else -status)
            answer.nfev.append(Int(states[at + TS_NFEV]))
            var made = Int(states[at + TS_NIT])
            answer.levels.append(min(minlevel, maxlevel) + made - 1 if made > 0 else -1)
        first += n
    return answer^


def nsum_run[C: QuadColumn, LOG: Bool](
    mut c: C, program: QuadProgram, shape: List[Int], sources: List[QuadSource], count: Int, maxterms: Int, atol: Float64,
    rtol: Float64) raises -> ElementAnswer:
    """scipy's `nsum` for `count` elements of `shape`; the sources are a, b, step and the program's inputs after x. LOG:
    the program answers the terms' logarithms, atol and rtol are logarithms, and so are the answers."""
    comptime MORE = QC_LOGS if LOG else 0
    var answer = ElementAnswer(count)
    var own = _Elements(program, 3, TS_LEN + NS_LEN, len(sources))
    own.place(c, shape, sources, count, _NS_MAX_LEVEL, atol, rtol)
    var places = 1  # 1, 2, 4, .. below maxterms, then maxterms
    while maxterms > 1 and (1 << places) <= maxterms:  # small-loop(the powers of 2)
        places += 1
    var slots = program.slots
    var first = 0
    while first < count:  # driver-loop: over the parts of the elements (one unless they are many)
        var n = min(own.together, count - first)
        own.spread(c, first, n)
        var a = own.args()
        a.i5 = maxterms
        c.run[QC_NS_BEGIN + MORE](n, 0, 40, a)
        var ends = own.args()
        ends.i5 = 1  # the integral over the whole series
        c.run[QC_TS_BEGIN + MORE](n, slots, 8 * slots, ends)
        own.integrate[C, QC_TS_POINT + MORE](c, n, _NS_MIN_LEVEL, _NS_MAX_LEVEL)
        c.room(own.end, own.end + n * 2 * places)
        a.i6 = 2 * places
        a.i7 = own.end
        a.i8 = 0
        a.i11 = 0  # the search for the last term
        c.run[QC_NS_VALUE + MORE](n * 2 * places, slots, 8 * slots, a)
        a.i6 = places
        c.run[QC_NS_PICK + MORE](n, slots, 8 * slots, a)
        a.i11 = 1  # the terms
        var counts = own.column(c, n, TS_LEN + NS_COUNT)
        var most = 0
        for e in range(n):  # driver-loop: over the elements' counts (how many blocks the longest series takes)
            most = max(most, Int(counts[e]))
        var block = max(min(quad_runs(most) * QUAD_RUN, QUAD_MOST_VALUES // n // QUAD_RUN * QUAD_RUN), QUAD_RUN)
        var start = 0
        while start < most:  # driver-loop: over the blocks of the longest series
            var terms = min(block, most - start)
            var runs = quad_runs(terms)
            c.room(own.end, own.end + n * (terms + runs))
            a.i6 = terms
            a.i7 = own.end
            a.i8 = start
            a.i10 = own.end + n * terms
            c.run[QC_NS_VALUE + MORE](n * terms, slots, 8 * slots, a)
            c.run[QC_NS_FOLD + MORE](n * runs, 0, terms // runs, a)
            c.run[QC_NS_GATHER + MORE](n, 0, runs, a)
            start += terms
        ends.i5 = 2  # the integral from the first term left out
        c.run[QC_TS_BEGIN + MORE](n, slots, 8 * slots, ends)
        own.integrate[C, QC_TS_POINT + MORE](c, n, _NS_MIN_LEVEL, _NS_MAX_LEVEL)
        c.run[QC_NS_END + MORE](n, 0, 30, own.args())
        var stride = TS_LEN + NS_LEN
        var states = c.take(own.states, n * stride)
        for e in range(n):  # driver-loop: over the elements (PACK)
            var at = e * stride + TS_LEN
            answer.value.append(dv(states[at + NS_SUM]))
            answer.error.append(dv(states[at + NS_ERR]))
            answer.status.append(-Int(states[at + NS_STATUS]))
            answer.nfev.append(Int(states[at + NS_NFEV]))
        first += n
    return answer^


def quad_default_rtol(power: Float64) -> Float64:
    """scipy's default rtol: float64's eps to the power."""
    return identical_exp64(identical_mul64(power, QUAD_EPS_LOG))
