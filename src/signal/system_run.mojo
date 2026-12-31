# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LINEAR SYSTEM AS WORDS ON A COLUMN (lane w1281, 2026-12-31): the system a call gives, (num, den), (zeros, poles, gain) or (A, B,
C, D), read where its arrays lie, its state-space form, and the matrix steps that the simulations, the responses and the sampled
systems are made of (signal/system_cells.mojo, signal/form_cells.mojo, run by signal/form_run.mojo `FormRun` on the library's
column; the same steps in the same order on both, so the same words).

THE STATES of a system are four matrices one after another, A (n x n), B (n x inputs), C (outputs x n) and D (outputs x inputs),
row-major float64 words. How many states a transfer function has is its denominator's length without its leading zeros: the head
comes home for it (signal/form_cells.mojo FH_STATES), and no coefficient does.

THE EXPONENTIAL is the diagonal Pade approximant of order 8 of the matrix scaled below 1/2, squared back; the library's other
matrix exponential (pkpd/expm_bodies.mojo) is float32 and a batch's.

CARE: once per call. LIFETIMES: a run that another one's queued copy reads (`hand_over`) is named again after that one's wait. No
state."""
from core.d64_words import D64_ONE, dv, dw
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_C128, FN_F64, FnArray, FnIntPtr, fn_shape_text
from signal.design_cells import DC_COPY, StepArgs
from signal.filter_forms import matrix_shaped, states_shaped
from signal.form_cells import (
    FC_NORMAL, FC_PAIR, FC_POLYNOMIALS, FC_REAL, FC_ROOTS, FC_SPAN, FC_STATES, FC_TRANSFER, FC_UNSLOW, FH_DEN, FH_NORM,
    FH_ROOTS, FH_ROOTS_STATUS, FH_STATES, FH_STATUS, FORM_HEAD, form_roots_words, form_spaced, form_transfer_words,
)
from signal.form_run import FormRun, form_refused
from signal.design_words import zpk2tf_ws_words
from signal.more_cells import LTI_BLOCK
from signal.more_request import mo_array
from signal.samples_run import few_words, samples_words
from signal.sig_math import m64
from signal.system_cells import (
    SC_BACK, SC_BELOW, SC_HELD, SC_HOLD, SC_NORM, SC_PIVOT, SC_PLUS, SC_SCALED, SC_SLOWEST, SC_TIMES, SC_UNIT,
)


# ---------------------------------------------------------------- matrices


def hand_over[DEVICE: Bool](mut to: FormRun[DEVICE], at: Int, mut src: FormRun[DEVICE], place: Int, count: Int) raises:
    """`count` words of one run at `place` as another's from `at` on; the first is named again after the second one's wait. The
    answers of the second stay where the first one's do."""
    to.stay.there = to.stay.there or src.stay.there
    if count == 0:
        return
    comptime if DEVICE:
        to.run.lend(at, src.run.address(place), count, FN_F64)
    else:
        to.run.put(at, src.run.take(place, count))


def copied[DEVICE: Bool](mut t: FormRun[DEVICE], src: Int, dst: Int, count: Int) raises:
    t.run.run[DC_COPY](count, count, StepArgs(src, dst))


def times[DEVICE: Bool](mut t: FormRun[DEVICE], a: Int, b: Int, dst: Int, n: Int, k: Int, m: Int) raises:
    """(n x k) at a times (k x m) at b, an element a thread, or split over the host's cores where it is large."""
    t.run.run[SC_TIMES](n * m, 2 * n * k * m, StepArgs(a, b, dst, k, m))


def plus[DEVICE: Bool](mut t: FormRun[DEVICE], a: Int, b: Int, dst: Int, count: Int, by: Float64) raises:
    """a + by b."""
    t.run.run[SC_PLUS](count, 2 * count, StepArgs(a, b, dst, d0=dw(by)))


def scaled[DEVICE: Bool](mut t: FormRun[DEVICE], src: Int, dst: Int, count: Int, by: Float64) raises:
    t.run.run[SC_SCALED](count, count, StepArgs(src, dst, d0=dw(by)))


def unit[DEVICE: Bool](mut t: FormRun[DEVICE], at: Int, n: Int) raises:
    t.run.run[SC_UNIT](n * n, n * n, StepArgs(at, n))


def solved[DEVICE: Bool](mut t: FormRun[DEVICE], a: Int, n: Int, b: Int, m: Int) raises:
    """The n x m matrix at b becomes a^-1 b, the n x n one at a is used up; a singular one is the head's status."""
    for k in range(n):  # driver-loop: over the pivots
        var args = StepArgs(a, n, b, m, k)
        t.run.run[SC_PIVOT](1, 2 * n + m, args)
        t.run.run[SC_BELOW](n - 1 - k, 2 * (n - 1 - k) * (n - k + m), args)
    t.run.run[SC_BACK](m, n * n * m, StepArgs(a, n, b, m))


def exponential_words(n: Int) -> Int:
    return 6 * n * n


def exponential[DEVICE: Bool](mut t: FormRun[DEVICE], a: Int, n: Int, room: Int) raises -> Int:
    """exp of the n x n matrix at a (module note): where it is, in the room (`exponential_words`). Waits for the matrix's norm, which
    says how often it is halved."""
    var size = n * n
    t.run.run[SC_NORM](1, size, StepArgs(a, n, d0=D64_ONE))
    var norm = dv(t.run.take(FH_NORM, 1)[0])
    if norm - norm != 0.0:
        raise Error("ValueError: mojolearn.signal: a system's matrix must hold finite numbers")
    var squarings = 0
    var by = Float64(1)
    while m64(norm, by) > 0.5:  # small-loop(the halvings: at most 1100)
        by *= 0.5
        squarings += 1
    var small = room
    var power = small + size
    var after = power + size
    var top = after + size
    var low = top + size
    var spare = low + size
    scaled(t, a, small, size, by)
    unit(t, power, n)
    unit(t, top, n)
    unit(t, low, n)
    var c = Float64(1)
    for k in range(1, 9):  # driver-loop: over the approximant's terms
        c = m64(c, Float64(9 - k)) / Float64(k * (17 - k))
        times(t, small, power, after, n, n, n)
        swap(power, after)
        plus(t, top, power, top, size, c)
        plus(t, low, power, low, size, c if k % 2 == 0 else -c)
    solved(t, low, n, top, n)
    for _ in range(squarings):  # driver-loop: over the squarings
        times(t, top, top, spare, n, n, n)
        swap(top, spare)
    return top


def held_words(n: Int, m: Int) -> Int:
    """`held_step`'s room, of an input on a line between the samples (the larger)."""
    var size = n + 2 * m
    return size * size + exponential_words(size)


def held_step[DEVICE: Bool](mut t: FormRun[DEVICE], states: Int, n: Int, m: Int, dt: Float64, interp: Bool, dst: Int, room: Int) raises:
    """The step of dt of the continuous system whose A and B are at `states`, x' = a x + b0 u + b1 u', its input held or on a line between
    the samples (SciPy's lsim): a, b0, b1 one after another at `dst`."""
    var size = n + (2 * m if interp else m)
    t.run.run[SC_HOLD](size * size, size * size, StepArgs(states, states + n * n, n, m, size, room, d0=dw(dt)))
    var e = exponential(t, room, size, room + size * size)
    t.run.run[SC_HELD](n * n + 2 * n * m, 2 * n * (n + 2 * m), StepArgs(e, size, n, m, dst))


def powers_count(blocks: Int, n: Int) -> Int:
    """How many powers of a system's step a simulation of `blocks` blocks past the first reads: over 1, 2, 4 .. blocks."""
    var count = 0
    if n > 0:
        while (1 << count) <= blocks:  # small-loop(the doublings: at most 57)
            count += 1
    return count


def powers_made[DEVICE: Bool](mut t: FormRun[DEVICE], step: Int, n: Int, count: Int, dst: Int, room: Int) raises:
    """The `count` powers of the n x n step at `step` over 1, 2, 4 .. blocks of LTI_BLOCK steps, one after another at `dst`; the room:
    two matrices."""
    if count == 0:
        return
    var src = step
    var to = room
    var other = room + n * n
    var reach = 1
    while reach < LTI_BLOCK:  # driver-loop: over the squarings
        times(t, src, src, to, n, n, n)
        src = to
        swap(to, other)
        reach *= 2
    copied(t, src, dst, n * n)
    for k in range(1, count):  # driver-loop: over the squarings
        times(t, dst + (k - 1) * n * n, dst + (k - 1) * n * n, dst + k * n * n, n, n, n)


# ---------------------------------------------------------------- the system


def _numbers_in(x: FnArray) -> Int:
    return x.count() if x.address != 0 else 0


def line_given(x: FnArray, what: String) raises -> Int:
    """How many numbers a vector of a system holds, wherever it lies."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    return _numbers_in(x)


def real_line(x: FnArray, what: String) raises -> Int:
    """`line_given` of real numbers."""
    if (x.dtype & ~DEVICE_ARRAY_BIT) == FN_C128:
        raise Error("TypeError: mojolearn.signal: " + what + " must be real")
    return line_given(x, what)


def one_number(x: FnArray) raises -> Float64:
    """The one number of an array, on the host: a step, which says how many of them a call takes. One lent on the device comes home,
    counted (signal/samples_run.mojo `few_words`)."""
    if on_device(x.dtype):
        return dv(few_words(x.address, 1, x.dtype & ~DEVICE_ARRAY_BIT)[0])
    return dv(samples_words[DType.float64](x.address, 1)[0])


struct SystemRun[DEVICE: Bool](Movable):
    """A system's words and the form they came in: 2 (num, den), 3 (zeros, poles, gain), 4 (A, B, C, D)."""
    var t: FormRun[Self.DEVICE]
    var form: Int
    #: the states' place (module note) and sizes
    var at: Int
    var n: Int
    var inputs: Int
    var outputs: Int
    #: forms 2 and 3: the words of the numerators, `cols` a row, and of the denominator behind them; the pairs of both
    var b: Int
    var cols: Int
    var a: Int
    var count: Int
    var b_pairs: Int
    var a_pairs: Int
    #: form 3: the pairs of the roots, and the gain's word
    var z: Int
    var zeros: Int
    var p: Int
    var poles: Int
    var k: Int
    #: a discrete system's step
    var dt: Float64

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, discrete: Bool, fname: String) raises:
        """Arrays 0 .. 4 of a request of signal/more_request.mojo, the items given; a discrete system's last is dt."""
        var given = 0
        while given < 5 and a[unsafe_offset=given] != 0:  # small-loop(at most five items)
            given += 1
        var form = given - 1 if discrete else given
        if form < 2 or form > 4:
            raise Error("ValueError: mojolearn.signal." + fname + ": system must hold (num, den), (zeros, poles, gain) or "
                + "(A, B, C, D)" + (", and dt last" if discrete else "") + "; it has " + String(given) + " items")
        self.form = form
        self.dt = 0.0
        var step_lent = False  # (of a call lent its dt alone the answers stay too)
        if discrete:
            var step = mo_array(a, q, given - 1)
            step_lent = on_device(step.dtype)
            if real_line(step, String("dt")) != 1:
                raise Error("ValueError: mojolearn.signal." + fname + ": dt must be one positive number")
            self.dt = one_number(step)
            if not (self.dt > 0.0):
                raise Error("ValueError: mojolearn.signal." + fname + ": dt must be one positive number")
        self.at = FORM_HEAD
        self.n = 0
        self.inputs = 1
        self.outputs = 1
        self.b = FORM_HEAD
        self.cols = 0
        self.a = 0
        self.count = 0
        self.b_pairs = 0
        self.a_pairs = 0
        self.z = FORM_HEAD
        self.zeros = 0
        self.p = 0
        self.poles = 0
        self.k = 0
        var first = mo_array(a, q, 0)
        var second = mo_array(a, q, 1)
        if form == 4:
            var third = mo_array(a, q, 2)
            var fourth = mo_array(a, q, 3)
            var n = 0
            var inputs = 0
            var outputs = 0
            states_shaped(first, second, third, fourth, n, inputs, outputs)
            self.n = n
            self.inputs = inputs
            self.outputs = outputs
            self.t = FormRun[Self.DEVICE](FORM_HEAD + (n + outputs) * (n + inputs), 1)
            self.t.stay.there = step_lent
            self.t.numbers(FORM_HEAD, first)
            self.t.numbers(FORM_HEAD + n * n, second)
            self.t.numbers(FORM_HEAD + n * (n + inputs), third)
            self.t.numbers(FORM_HEAD + n * (n + inputs) + outputs * n, fourth)
            return
        var rows = 1
        var third = mo_array(a, q, 2)
        if form == 3:
            self.zeros = line_given(first, String("zeros"))
            self.poles = line_given(second, String("poles"))
            if real_line(third, String("gain")) != 1:
                raise Error("ValueError: mojolearn.signal." + fname + ": the gain must be one number")
            self.p = self.z + 2 * self.zeros
            self.k = self.p + 2 * self.poles
            self.cols = self.zeros + 1
            self.count = self.poles + 1
            # (the two flags and the pairs that zpk2tf makes stand between)
            self.b = self.k + 1 + 2 + 2 * (self.cols + self.count)
        else:
            var cols = 0
            matrix_shaped(first, String("num"), rows, cols)
            self.cols = cols
            self.count = real_line(second, String("den"))
        self.outputs = rows
        var many = rows * self.cols
        self.a = self.b + many
        self.b_pairs = self.a + self.count
        self.a_pairs = self.b_pairs + 2 * many
        var num = self.a_pairs + 2 * self.count
        var den = num + 2 * many
        var made = den + 2 * self.count
        var most = max(self.count - 1, 1)
        self.at = made + 2 * (most + rows) * (most + 1)
        var room = self.at + (most + rows) * (most + 1)
        self.t = FormRun[Self.DEVICE](room + (2 * zpk2tf_ws_words(self.zeros, self.poles) if form == 3 else 0),
                                     max(self.zeros, self.poles))
        self.t.stay.there = step_lent
        if form == 3:
            self.t.pairs(self.z, first)
            self.t.pairs(self.p, second)
            self.t.numbers(self.k, third)
            self.t.run.run[FC_POLYNOMIALS](2, 8 * most * most, StepArgs(self.z, self.zeros, self.poles, self.k + 1, room))
            self.t.run.run[FC_REAL](self.cols + self.count, self.cols + self.count, StepArgs(self.k + 3, self.b))
        else:
            self.t.numbers(self.b, first)
            self.t.numbers(self.a, second)
        self.t.run.run[FC_PAIR](many + self.count, 2 * (many + self.count), StepArgs(self.b, self.b_pairs))
        self.t.run.run[FC_NORMAL](1, 40 * (many + self.count),
                                  StepArgs(self.b_pairs, rows, self.cols, self.a_pairs, self.count, num, den, 0))
        self.t.run.run[FC_STATES](1, 10 * most * (most + rows), StepArgs(num, rows, den, made))
        var head = self.t.head()
        form_refused(Int(head[FH_STATUS]))
        self.n = Int(head[FH_STATES])
        var words = (self.n + rows) * (self.n + 1)
        self.t.run.run[FC_REAL](words, words, StepArgs(made, self.at))

    def words(self) -> Int:
        """How many words the states take."""
        return (self.n + self.outputs) * (self.n + self.inputs)


# ---------------------------------------------------------------- its transfer function, its roots


struct SystemRoots[DEVICE: Bool](Movable):
    """The zeros, the poles and the gain of a system, as the pairs of a run (the head's counts and FH_GAIN)."""
    var t: FormRun[Self.DEVICE]
    var z: Int
    var p: Int
    #: two words more, for a call's own
    var more: Int

    def __init__(out self, mut s: SystemRun[Self.DEVICE], which: Int) raises:
        """Of one output, from input `which`. A system of states is taken through its transfer function, with its time scaled by a power
        of two where its coefficients are too large for the search for their roots, and keeps a numerator below 1e-14 (lane
        w834)."""
        var states = s.form == 4
        var cols = s.n + 1 if states else s.cols
        var count = s.n + 1 if states else s.count
        var longer = max(max(cols, count), max(s.zeros, s.poles))
        if s.form == 3:
            self.z = FORM_HEAD
            self.p = self.z + 2 * s.zeros
            self.more = self.p + 2 * s.poles
            self.t = FormRun[Self.DEVICE](self.more + 2, 1)
            hand_over(self.t, self.z, s.t, s.z, 2 * (s.zeros + s.poles))
            self.t.run.put(FH_ROOTS, [UInt64(s.zeros), UInt64(s.poles)])
            return
        var given = FORM_HEAD
        var coefficients = given + (s.words() if states else 0)
        var pairs = coefficients + (cols + count if states else 0)
        var plain = pairs + 2 * (cols + count)
        self.z = plain + 2 * (cols + count)
        self.p = self.z + 2 * longer
        var room = self.p + 2 * longer
        self.more = room + max(2 * form_roots_words(longer), form_transfer_words(s.n, 1))
        self.t = FormRun[Self.DEVICE](self.more + 2, 1)
        if states:
            hand_over(self.t, given, s.t, s.at, s.words())
            self.t.run.run[FC_TRANSFER](1, 8 * s.n * s.n * (s.n + 1),
                                        StepArgs(given, s.n, s.inputs, 1, which, coefficients, room, 1))
            self.t.run.run[FC_PAIR](cols + count, 2 * (cols + count), StepArgs(coefficients, pairs))
        else:
            hand_over(self.t, pairs, s.t, s.b_pairs, 2 * (cols + count))
        self.t.run.run[FC_NORMAL](1, 40 * (cols + count), StepArgs(pairs, 1, cols, pairs + 2 * cols, count, plain, plain + 2 * cols,
                                                                   1 if states else 0))
        self.t.run.run[FC_ROOTS](2, 1000 * longer * longer,
                                 StepArgs(plain, plain + 2 * cols, self.z, self.p, room, form_roots_words(longer)))
        if states:
            self.t.run.run[FC_UNSLOW](1, 8 * longer, StepArgs(self.z, self.p))


def roots_refused(head: List[UInt64]) raises:
    """The refusals of FC_NORMAL and of FC_ROOTS."""
    form_refused(Int(head[FH_STATUS]))
    for which in range(2):  # small-loop(the zeros and the poles)
        form_refused(Int(head[FH_ROOTS_STATUS + which]))


def frequencies_from[DEVICE: Bool](mut t: FormRun[DEVICE], z: Int, p: Int, at: Int, count: Int) raises -> List[Float64]:
    """scipy.signal.findfreqs of the roots at z and p (the head's counts), as numbers of the host: the ends' logarithms come home, and
    the `count` frequencies are equally spaced between them. `at`: two words."""
    t.run.run[FC_SPAN](1, 400, StepArgs(z, p, at))
    roots_refused(t.head())
    var ends = t.run.take(at, 2)
    var w = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the frequencies)
        w.append(dv(form_spaced(i, count, ends[0], ends[1])))
    return w^


def system_frequencies[DEVICE: Bool](mut s: SystemRun[DEVICE], count: Int) raises -> List[Float64]:
    """The frequencies of a response of the system of one input and one output that is given none."""
    var roots = SystemRoots[DEVICE](s, 0)
    return frequencies_from(roots.t, roots.z, roots.p, roots.more, count)


def slowest_mode[DEVICE: Bool](mut s: SystemRun[DEVICE]) raises -> Float64:
    """The least size of the real part of an eigenvalue of A, as its characteristic polynomial's roots: how far a response's own times
    reach."""
    var line = s.n + 1
    var given = FORM_HEAD
    var den = given + s.words()
    var pairs = den + line
    var p = pairs + 2 * line
    var room = p + 2 * line
    var t = FormRun[DEVICE](room + max(form_roots_words(line), form_transfer_words(s.n, 0)), 1)
    hand_over(t, given, s.t, s.at, s.words())
    t.run.run[FC_TRANSFER](1, 4 * s.n * s.n * s.n, StepArgs(given, s.n, s.inputs, 0, 0, den, room, 1))
    t.run.run[FC_PAIR](line, 2 * line, StepArgs(den, pairs))
    t.run.put(FH_DEN, [UInt64(line)])
    t.run.run[FC_ROOTS](1, 1000 * line * line, StepArgs(0, pairs, 0, p, room - form_roots_words(line), form_roots_words(line), 1))
    t.run.run[SC_SLOWEST](1, 4 * line, StepArgs(p))
    var head = t.head()
    form_refused(Int(head[FH_ROOTS_STATUS + 1]))
    return dv(head[FH_NORM])
