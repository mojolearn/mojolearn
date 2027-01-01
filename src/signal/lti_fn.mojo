# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.signal's LINEAR SYSTEMS AS FUNCTIONS (SciPy 1.18.1, _ltisys.py, _lti_conversion.py; lane w752b, 2026-12-23):
lsim, impulse, step, dlsim, dimpulse, dstep, freqresp, bode and cont2discrete, of a system given by its values: (num,
den), (zeros, poles, gain) or (A, B, C, D), a discrete one with its dt last.

A SYSTEM'S OWN MATRICES (signal/system_run.mojo): the change of form, the matrix exponential and the solves of the conversions
are steps over one run of float64 words on the library's column, as the simulation and the response are, wherever the system's
arrays lie: none of its numbers comes home but what the host decides by, a count of states, a status, a norm, the ends of a grid
of frequencies or times that the call leaves open. The answers stay on the device when an array of the call was lent there
(signal/form_run.mojo `FormRun.stay`).

A SIMULATION goes over its steps in blocks (signal/more_cells.mojo THE BLOCKS OF A SIMULATION): each block's steps from
rest, then every output, run on the device for a device request, one thread a block. Between them each block's first state
is owed to the block before it: a scan over the blocks on the same column (signal/samples_run.mojo `carry_run`), so no
state passes through the host; the powers of the system's matrix it reads are made beside the step. A system has any number of
states: past LTI_FRAME_STATES a block holds them in the run's buffer and not in its frame.

A FREQUENCY RESPONSE of four matrices is C (z I - A)^-1 B + D itself (signal/more_cells.mojo `state_response`, one thread a
frequency), A brought to Hessenberg form first. SciPy goes through the transfer function's coefficients, or its
roots: sums of products of all the poles, which leave float64's range or cancel for a few dozen states. The other two forms
are read as they are given.

AN INPUT ON THE DEVICE (lane w910; lsim's U, dlsim's u) is read where it lies by both runs. Of a call lent any array there the
answers stay there. The times are the caller's list, or the steps' arithmetic.

CARE: once per call. No state."""
from std.math import floor
from max.gpu.host import DeviceBuffer
from core.d64_words import dv, dw
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_C128, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from signal.design_cells import StepArgs
from signal.device.coef_device import coef_put
from signal.form_cells import (
    FC_PAIR, FC_ROOTS, FH_COLS, FH_GAIN, FH_NORM, FH_ROOTS, FH_STATUS, FORM_HEAD, form_roots_words, form_transfer_words,
)
from signal.form_run import FORM_PAIRS, FORM_WORDS, FormRun, form_refused
from signal.form_steps import FQ_HESSENBERG, FQ_TRANSFER
from signal.more_cells import (
    BLOCK_STEPS, FLAG_RUN, LTI_BLOCK, LTI_FRAME_STATES, MC_LEVEL, MC_LINEAR, MC_STATE_RESPONSE, MC_TURNS,
    MC_UNWRAPPED,
)
from signal.more_request import mo_array, mo_list, mo_word
from signal.result_put import put_vector
from signal.samples_cells import (
    SA_RESPONSE_ANALOG, SA_RESPONSE_DIGITAL, SA_RESPONSE_ROOTS_ANALOG, SA_RESPONSE_ROOTS_DIGITAL,
)
from signal.samples_fn_entry import samples_here, samples_of
from signal.samples_run import SampleTables, blocks_run, carry_run, few_words, samples_kept, samples_list, samples_run
from signal.sig_math import PI64, m64
from signal.system_cells import (
    SC_LEAD, SC_MOST, SC_MOVED, SC_RAISED, SC_SIDE, SC_TURNED,
)
from signal.system_run import (
    SystemRun, copied, exponential, exponential_words, hand_over, held_step, held_words, plus, powers_count, powers_made,
    roots_refused, scaled, slowest_mode, solved, system_frequencies, times, unit,
)

#: cont2discrete's methods
comptime C2D_GBT = 0
comptime C2D_ZOH = 1
comptime C2D_FOH = 2
comptime C2D_IMPULSE = 3
comptime C2D_BILINEAR = 4
comptime C2D_EULER = 5  # 6: the backward difference


def _one_of_each[DEVICE: Bool](s: SystemRun[DEVICE], fname: String) raises:
    if s.inputs != 1 or s.outputs != 1:
        raise Error("ValueError: " + fname + "() requires a SISO (single input, single output) system.")


def put_line(mut stay: LentAnswers, mut r: FnResult, which: Int, values: List[Float64]) raises:
    """A field of numbers the host made (times, frequencies), beside answers that stay on the device or on the host."""
    if not stay.there or len(values) == 0:
        put_vector(r, which, values)
        return
    coef_put(values, stay.alloc(r, which, [len(values)]))
    _ = len(values)  # read by the copy above, which has waited


# ---------------------------------------------------------------- the simulation


def _append(mut words: List[UInt64], values: List[Float64]):
    for i in range(len(values)):  # small-loop(a system's numbers)
        words.append(dw(values[i]))


def _block_work(n: Int, m: Int) -> Int:
    """The scalar operations of a block of steps."""
    return 2 * LTI_BLOCK * n * (n + 2 * m)


@fieldwise_init
struct StepTable(ImplicitlyCopyable, Movable):
    """The places of a simulation's words in its run: the step x_{n+1} = a x_n + b0 u_n + b1 u_{n+1}, y_n = c x_n + d u_n (a, b0, b1, c, d
    one after another), then the first state, then the powers of a that the scan over the blocks reads, then a room of `room` words."""
    var n: Int
    var m: Int
    var outputs: Int
    var powers: Int

    def words(self) -> Int:
        return (self.n + self.outputs) * (self.n + self.m) + self.n * self.m

    def gains(self) -> Int:
        """Where c is."""
        return FORM_HEAD + self.n * (self.n + 2 * self.m)

    def first(self) -> Int:
        return FORM_HEAD + self.words()

    def power(self) -> Int:
        return self.first() + self.n

    def room(self) -> Int:
        return self.power() + self.powers * self.n * self.n


def step_table(n: Int, m: Int, outputs: Int, count: Int) -> StepTable:
    return StepTable(n, m, outputs, powers_count((count - 1) // LTI_BLOCK, n))


struct Simulation[DEVICE: Bool](Movable):
    """The `count` steps of a system under the inputs u (one row a step), ready to be read."""
    var t: SampleTables
    var count: Int
    var states: Int
    var inputs: Int
    var outputs: Int

    def __init__(out self, mut plan: FormRun[Self.DEVICE], table: StepTable, var u: List[UInt64], count: Int, u_there: Int = 0,
                 u_dtype: Int = FN_F64, powered: Bool = False) raises:
        """`plan` holds the table's words but its powers, which are made here, and lives until the last run is read. `u_there` (lane
        w910): the inputs lie at this device address, `u_dtype` numbers, and u is empty. `powered`: an earlier simulation of as many
        steps made the powers in this plan, and its status was read."""
        var n = table.n
        var m = table.m
        self.count = count
        self.states = n
        self.inputs = m
        self.outputs = table.outputs
        if not powered:
            powers_made(plan, FORM_HEAD, n, table.powers, table.power(), table.room())
            form_refused(Int(plan.run.take(FH_STATUS, 1)[0]))
        var q: List[Int64] = [Int64(n), Int64(m), Int64(table.outputs), Int64(count), 0]
        # the system and its inputs are read by both runs: uploaded once
        var words = List[UInt64]()
        comptime if not Self.DEVICE:
            if table.words() > 0:
                words = plan.run.take(FORM_HEAD, table.words())
        self.t = SampleTables(words^, u^, List[UInt64](), q^, True, True)
        comptime if Self.DEVICE:
            self.t.lend_a(plan.run.address(FORM_HEAD), table.words(), FN_F64)
        if u_there != 0:
            self.t.lend_b(u_there, count * m, u_dtype)
        # every block that has one after it, from rest; then the blocks' first states
        var blocks = (count - 1) // LTI_BLOCK
        var wide = n > LTI_FRAME_STATES
        if blocks == 0 or n == 0:
            comptime if Self.DEVICE:
                self.t.lend_c_words(plan.run.address(table.first()), max(n, 1))
            else:
                var firsts = plan.run.take(table.first(), max(n, 1))
                swap(self.t.c, firsts)  # (a nested field is replaced by a swap, never by an assignment)
            return
        comptime if Self.DEVICE:
            carry_run[Self.DEVICE](self.t, List[UInt64](), n, blocks, List[UInt64](), wide, _block_work(n, m),
                                   plan.run.address(table.first()), table.powers)
        else:
            carry_run[Self.DEVICE](self.t, plan.run.take(table.power(), table.powers * n * n), n, blocks,
                                   plan.run.take(table.first(), n), wide, _block_work(n, m))

    def read_into(mut self, outputs: Int, states: Int = 0, there: Bool = False) raises:
        """count x outputs values at `outputs`, and count x states values at `states` (0: not asked), in one run; `there`:
        both are device memory."""
        self.t.there = there
        self.t.q[4] = Int64(1 if states != 0 else 0)
        var blocks = (self.count - 1) // LTI_BLOCK + 1
        var work = _block_work(self.states, self.inputs + self.outputs)
        var kept = self.count * self.states if states != 0 else 0
        # the states of a step in the items' frames where they fit, else in the run's buffer, two states' words an item
        if self.states > LTI_FRAME_STATES:
            blocks_run[BLOCK_STEPS, True, Self.DEVICE](self.t, blocks, work, outputs, self.count * self.outputs, states, kept,
                                                       2 * self.states)
        else:
            blocks_run[BLOCK_STEPS, False, Self.DEVICE](self.t, blocks, work, outputs, self.count * self.outputs, states,
                                                        kept)


def _squeezed(rows: Int, cols: Int) -> List[Int]:
    var shape = List[Int]()
    if rows != 1:
        shape.append(rows)
    if cols != 1:
        shape.append(cols)
    return shape^


def _equally_spaced(t: List[Float64]) raises -> Float64:
    var dt = t[1] - t[0]
    for i in range(1, len(t)):  # small-loop(the caller's times)
        if not (abs(t[i] - t[i - 1] - dt) <= 1e-8 + m64(1e-5, abs(dt))):
            raise Error("ValueError: Time steps are not equally spaced.")
    return dt


def _first_state(x0: List[Float64], n: Int) raises -> List[UInt64]:
    """The first state's words (one 0 for a system without a state)."""
    if len(x0) == 0:
        return List[UInt64](length=max(n, 1), fill=0)
    if len(x0) != n:
        raise Error("ValueError: mojolearn.signal: the first state must hold " + String(n) + " numbers, got "
            + String(len(x0)))
    var words = List[UInt64](capacity=n)
    _append(words, x0)
    return words^


def _simulated[DEVICE: Bool](
    mut s: SystemRun[DEVICE], t: List[Float64], var u: List[UInt64], x0: List[Float64], kick: Bool, interp: Bool,
    with_states: Bool, names: List[String], u_there: Int = 0, u_dtype: Int = FN_F64
) raises -> FnResult:
    """lsim's answer: T, yout and (with_states) xout. kick: the first state and the input's column more. With the system or the
    inputs on the device (`u_there`), the answers stay there."""
    var n = s.n
    var m = s.inputs
    var count = len(t)
    if count == 0:
        raise Error("ValueError: mojolearn.signal: T must hold at least one time")
    if not (t[0] >= 0.0):
        raise Error("ValueError: Initial time must be nonnegative")
    var table = step_table(n, m, s.outputs, count)
    # the room: a copy of the states, then a step's or the first time's own
    # (past the one word that stands for the first state of a system of none: `_first_state`)
    var given = table.room() + 1
    var room = given + s.words()
    var plan = FormRun[DEVICE](room + max(held_words(n, m), n * n + n + exponential_words(n)) + 2 * n * n + 1, 1)
    hand_over(plan, given, s.t, s.at, s.words())
    var first = table.first()
    plan.run.put(first, _first_state(x0, n))
    if kick:
        plus(plan, first, given + n * n, first, n, 1.0)
    if t[0] > 0.0:
        # forward to the first time without input
        scaled(plan, given, room, n * n, t[0])
        var e = exponential(plan, room, n, room + n * n + n)
        times(plan, e, first, room + n * n, n, n, 1)
        copied(plan, room + n * n, first, n)
    if count > 1:
        held_step(plan, given, n, m, _equally_spaced(t), interp, FORM_HEAD, room)
    else:
        unit(plan, FORM_HEAD, n)
        plan.run.clear(FORM_HEAD + n * n, 2 * n * m)
    copied(plan, given + n * (n + m), table.gains(), s.outputs * (n + m))
    var run = Simulation[DEVICE](plan, table, u^, count, u_there, u_dtype)
    var out = FnResult(names.copy(), List[Int](length=len(names), fill=FN_F64))
    # (states of no system, and outputs of none, are fields of no word: the run writes neither)
    var stay = LentAnswers(s.t.stay.there or u_there != 0)
    put_line(stay, out, 0, t)
    var outputs = stay.alloc(out, 1, _squeezed(count, s.outputs))
    run.read_into(outputs, stay.alloc(out, 2, _squeezed(count, n)) if with_states else 0, stay.there)
    _ = plan^  # its words are read by the runs above, which have waited
    stay.give(out)
    return out^


def _times_given[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut s: SystemRun[DEVICE]) raises -> List[Float64]:
    """T (list 1), or impulse's and step's own: word 1 T given, 2 N given, 3 N."""
    if mo_word(q, 1) != 0 or a[unsafe_offset=7] != 0:
        return mo_list(a, q, 1)
    var count = mo_word(q, 3) if mo_word(q, 2) != 0 else 100
    if count < 1:
        raise Error("ValueError: mojolearn.signal: N must be positive, got " + String(count))
    # seven time constants of the slowest mode
    var slow = slowest_mode(s)
    var reach = 7.0 * (1.0 / (slow if slow != 0.0 else Float64(1)))
    var t = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the response's times)
        t.append(m64(reach, Float64(i)) / Float64(max(count - 1, 1)))
    return t^


def _number_of(x: FnArray, there: Bool) raises -> Float64:
    """An array of no axes as its number."""
    if there:
        return dv(few_words(x.address, 1, x.dtype)[0])
    return dv(samples_of(x)[0])


def simulate_input[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """lsim: arrays 0 .. 3 the system, 5 U (None: no input); lists 0 X0, 1 T; word 0 interp."""
    var s = SystemRun[DEVICE](a, q, False, String("lsim"))
    var t = mo_list(a, q, 1)
    var count = len(t)
    var m = s.inputs
    var ux = mo_array(a, q, 5)
    var there = on_device_array(ux)
    var u: List[UInt64]
    if ux.address == 0 or (ux.rank() == 0 and _number_of(ux, there) == 0.0):
        there = False
        u = List[UInt64](length=count * m, fill=0)
    else:
        var rows = ux.dims[0] if ux.rank() > 0 else 1
        var cols = ux.dims[1] if ux.rank() > 1 else 1
        if ux.rank() > 2:
            raise Error("ValueError: mojolearn.signal.lsim: U must be 1-D or 2-D, got shape " + fn_shape_text(ux.dims))
        if rows != count:
            raise Error("ValueError: U must have the same number of rows as elements in T.")
        if cols != m:
            raise Error("ValueError: System does not define that many inputs.")
        there = there and ux.count() > 0
        u = samples_here(ux, there)
    var names: List[String] = [String("T"), String("yout"), String("xout")]
    return _simulated[DEVICE](s, t, u^, mo_list(a, q, 0), False, mo_word(q, 0) != 0, True, names,
                                     ux.address if there else 0, ux.dtype)


def respond[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, kick: Bool) raises -> FnResult:
    """impulse (kick: the input's column as the first state) and step (an input of ones): list 0 X0, 1 T; words 1 .. 3."""
    var s = SystemRun[DEVICE](a, q, False, String("impulse") if kick else String("step"))
    if s.inputs != 1:
        raise Error("ValueError: System does not define that many inputs.")
    var t = _times_given(a, q, s)
    var u = List[UInt64](length=len(t), fill=dw(Float64(0) if kick else Float64(1)))
    var names: List[String] = [String("T"), String("yout")]
    return _simulated[DEVICE](s, t, u^, mo_list(a, q, 0), kick, False, False, names)


# ---------------------------------------------------------------- discrete systems


def _sampled[DEVICE: Bool](t: List[Float64], var u: List[UInt64], m: Int, dt: Float64, mut count: Int,
                           mut stop: Float64, mut kept: List[DeviceBuffer[DType.uint64]]) raises -> List[UInt64]:
    """The inputs given at the times t (none: at every step) at the system's own steps, on a line between them: the list
    answered, or, interpolated on a GPU, a buffer appended to `kept` (lane w910a: they came down and went up again)."""
    _steps_counted(t, len(u) // max(m, 1), m, dt, count, stop)
    if len(t) == 0:
        return u^
    if len(t) == 1:
        # one time is the end of the simulation, as scipy's, and an input known there alone: 0 at the steps before it (scipy's
        # answer for them too: its linear spline through one point has no width; the end itself it reads past its knots, a
        # defect not followed: the value given there is the input there)
        var alone = List[UInt64](length=count * m, fill=0)
        if count > 1 or stop == 0.0:
            for j in range(m):  # small-loop(the inputs)
                alone[(count - 1) * m + j] = u[j]
        return alone^
    var table = _between(t, u^, m, stop, count)
    comptime if DEVICE:
        kept.append(samples_kept[MC_LINEAR](table, count * m, 100))
        return List[UInt64]()
    else:
        return samples_list[MC_LINEAR, 1, False](table, count * m, 100)


def _between(t: List[Float64], var u: List[UInt64], m: Int, stop: Float64, count: Int) raises -> SampleTables:
    """MC_LINEAR's tables: the inputs u, m at each of the times t, read at `count` steps from 0 to `stop`."""
    var times = List[UInt64]()
    _append(times, t)
    var spacing = stop / Float64(max(count - 1, 1))
    return SampleTables(times^, u^, [dw(spacing)], [Int64(len(t)), Int64(m)])


def _steps_counted(t: List[Float64], rows: Int, m: Int, dt: Float64, mut count: Int, mut stop: Float64) raises:
    """The steps a simulation has, and the last one's time: `rows` inputs at the times t (none: one at every step)."""
    if len(t) == 0:
        count = rows
        stop = m64(Float64(rows - 1), dt)
        return
    if len(t) != rows:
        raise Error("ValueError: Shapes of x (" + String(len(t)) + ",) and y (" + String(rows) + ", " + String(m)
            + ") are incompatible")
    stop = t[len(t) - 1]
    count = Int(floor(stop / dt)) + 1
    if count < 1:
        raise Error("ValueError: mojolearn.signal: the last time must not be negative")
    for i in range(1, len(t)):  # small-loop(the caller's times)
        if not (t[i] > t[i - 1]):
            raise Error("ValueError: Expect x to not have duplicates or be unsorted")


def _step_times(count: Int, stop: Float64) -> List[Float64]:
    var t = List[Float64](capacity=count)
    for i in range(count):  # small-loop(the times: an arithmetic run)
        t.append(stop if i == count - 1 and count > 1 else m64(stop, Float64(i)) / Float64(max(count - 1, 1)))
    return t^


def _own_plan[DEVICE: Bool](mut s: SystemRun[DEVICE], table: StepTable, x0: List[Float64]) raises -> FormRun[DEVICE]:
    """A discrete system's run: its own step, and the first state."""
    var n = s.n
    var m = s.inputs
    var plan = FormRun[DEVICE](table.room() + 2 * n * n + 1, 1)
    hand_over(plan, FORM_HEAD, s.t, s.at, n * (n + m))
    plan.run.clear(FORM_HEAD + n * (n + m), n * m)
    hand_over(plan, table.gains(), s.t, s.at + n * (n + m), s.outputs * (n + m))
    plan.run.put(table.first(), _first_state(x0, n))
    return plan^


def simulate_steps[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """dlsim: arrays 0 .. 4 the system with its dt last, 5 u; lists 0 x0, 1 t."""
    var s = SystemRun[DEVICE](a, q, True, String("dlsim"))
    var ux = mo_array(a, q, 5)
    var there = on_device_array(ux)
    var rows = ux.dims[0] if ux.rank() > 0 else 1
    var cols = ux.dims[1] if ux.rank() > 1 else 1
    if ux.rank() > 2 or cols != s.inputs or rows < 1:
        raise Error("ValueError: mojolearn.signal.dlsim: u must be (steps, " + String(s.inputs) + "), got shape "
            + fn_shape_text(ux.dims))
    var count = 0
    var stop = Float64(0)
    var given_times = mo_list(a, q, 1)
    var lent = there and ux.count() > 0
    var stay = LentAnswers(s.t.stay.there or lent)
    var u: List[UInt64]
    var u_there = 0
    var u_dtype = FN_F64
    var kept = List[DeviceBuffer[DType.uint64]]()  # the inputs at the system's own steps, made on the device
    if not lent:
        u = _sampled[DEVICE](given_times, samples_of(ux), cols, s.dt, count, stop, kept)
    elif len(given_times) == 1:  # the one row, which a host list places at its step
        u = _sampled[DEVICE](given_times, few_words(ux.address, ux.count(), ux.dtype), cols, s.dt, count, stop, kept)
    else:
        u = List[UInt64]()
        _steps_counted(given_times, rows, cols, s.dt, count, stop)
        u_there = ux.address
        u_dtype = ux.dtype
        comptime if DEVICE:
            if len(given_times) > 0:
                var table = _between(given_times, List[UInt64](), cols, stop, count)
                table.lend_b(ux.address, ux.count(), ux.dtype)
                kept.append(samples_kept[MC_LINEAR](table, count * cols, 100))
    if len(kept) > 0:
        u_there = Int(kept[0].unsafe_ptr())
        u_dtype = FN_F64
    var table = step_table(s.n, s.inputs, s.outputs, count)
    var plan = _own_plan(s, table, mo_list(a, q, 0))
    var run = Simulation[DEVICE](plan, table, u^, count, u_there, u_dtype)
    var names: List[String] = [String("tout"), String("yout"), String("xout")]
    var out = FnResult(names^, List[Int](length=3, fill=FN_F64))
    put_line(stay, out, 0, _step_times(count, stop))
    var outputs = stay.alloc(out, 1, [count, s.outputs])
    run.read_into(outputs, stay.alloc(out, 2, [count, s.n]) if s.form == 4 else 0, stay.there)
    _ = kept^  # read by the run, which has waited
    _ = plan^
    stay.give(out)
    return out^


def respond_steps[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, kick: Bool) raises -> FnResult:
    """dimpulse and dstep: every input in turn; list 0 x0, 1 t; words 2 n given, 3 n."""
    var s = SystemRun[DEVICE](a, q, True, String("dimpulse") if kick else String("dstep"))
    var m = s.inputs
    var t = mo_list(a, q, 1)
    var rows = len(t)
    if rows == 0:  # the system's own steps: no input is read between two times
        rows = mo_word(q, 3) if mo_word(q, 2) != 0 else 100
        if rows < 1:
            raise Error("ValueError: mojolearn.signal: n must be positive, got " + String(rows))
    var names: List[String] = [String("tout"), String("yout")]
    var out = FnResult(names^, List[Int](length=2, fill=FN_F64))
    var stay = LentAnswers(s.t.stay.there)
    var dst = 0
    # the system's own run, one for every input: its step, its first state and its powers are the same ones, for the steps are
    # counted by the times alone (made anew an input, with a wait for its status: lane w1411)
    var plans = List[FormRun[DEVICE]]()
    for i in range(m):  # driver-loop: over the system's inputs
        var u = List[UInt64](length=rows * m, fill=0)
        for k in range(1 if kick else rows):  # small-loop(an input of ones)
            u[k * m + i] = dw(Float64(1))
        var count = 0
        var stop = Float64(0)
        var kept = List[DeviceBuffer[DType.uint64]]()
        var given = _sampled[DEVICE](t, u^, m, s.dt, count, stop, kept)
        var table = step_table(s.n, m, s.outputs, count)
        if i == 0:
            put_line(stay, out, 0, _step_times(count, stop))
            dst = stay.alloc(out, 1, [m, count, s.outputs])
            plans.append(_own_plan(s, table, mo_list(a, q, 0)))
        var run = Simulation[DEVICE](plans[0], table, given^, count, Int(kept[0].unsafe_ptr()) if len(kept) > 0 else 0, FN_F64,
                                     i > 0)
        run.read_into(dst + 8 * i * count * s.outputs, 0, stay.there)
        _ = kept^  # read by the run, which has waited
    _ = len(plans)  # its words are read by the runs above, which have waited
    stay.give(out)
    return out^


# ---------------------------------------------------------------- the frequency response


struct _Response[DEVICE: Bool](Movable):
    """What a response of a system is read from: the tables of its cell, and the words that they may lie in."""
    var t: SampleTables
    var plan: FormRun[Self.DEVICE]
    var work: Int

    def __init__(out self, mut s: SystemRun[Self.DEVICE], w: List[Float64], discrete: Bool) raises:
        """At the frequencies w: of a system of four matrices MC_STATE_RESPONSE's, of roots the response of roots', else that of
        coefficients (a discrete system's polynomials in z as ones in 1 / z: the shorter starts with zeros)."""
        var c = List[UInt64](capacity=len(w) + 1)
        _append(c, w)
        var at_a = FORM_HEAD
        var words_a = 0
        var at_b = 0
        var words_b = 0
        var gain = 0
        var q: List[Int64]
        if s.form == 4:
            var n = s.n
            words_a = n * n + 2 * n + 1
            var h = at_a + words_a
            self.plan = FormRun[Self.DEVICE](h + n * n + 1, 1)
            hand_over(self.plan, h, s.t, s.at, n * n)
            hand_over(self.plan, at_a + n * n, s.t, s.at + n * n, 2 * n + 1)
            self.plan.run.team[FQ_HESSENBERG](StepArgs(h, n, at_a + n * n, at_a + n * n + n))
            self.plan.run.run[SC_TURNED](n * n, n * n, StepArgs(h, n, n, at_a))  # by columns, as the cell goes over it
            q = [Int64(n), Int64(1 if discrete else 0)]
            self.work = 20 * n * (n + 4)
        elif s.form == 3:
            words_a = 2 * s.zeros
            words_b = 2 * s.poles
            at_b = at_a + words_a
            gain = at_b + words_b
            self.plan = FormRun[Self.DEVICE](gain + 1, 1)
            hand_over(self.plan, at_a, s.t, s.z, words_a + words_b + 1)
            q = [Int64(s.zeros), Int64(s.poles), Int64(len(w))]
            self.work = 20 * (words_a + words_b)
        else:
            var most = max(s.cols, s.count)
            var nb = most if discrete else s.cols
            var na = most if discrete else s.count
            words_a = 2 * nb
            words_b = 2 * na
            at_b = at_a + words_a
            var given = at_b + words_b
            self.plan = FormRun[Self.DEVICE](given + s.cols + s.count, 1)
            hand_over(self.plan, given, s.t, s.b, s.cols + s.count)
            self.plan.run.run[SC_RAISED](nb, nb, StepArgs(given, nb - s.cols, at_a))
            self.plan.run.run[SC_RAISED](na, na, StepArgs(given + s.cols, na - s.count, at_b))
            q = [Int64(nb), Int64(na)]
            self.work = 20 * (words_a + words_b)
        comptime if Self.DEVICE:
            if gain != 0:
                c.append(0)
            self.t = SampleTables(List[UInt64](), List[UInt64](), c^, q^, True, True)
            if words_a > 0:
                self.t.lend_a(self.plan.run.address(at_a), words_a, FN_F64)
            if words_b > 0:
                self.t.lend_b(self.plan.run.address(at_b), words_b, FN_F64)
            if gain != 0:
                self.t.lend_c(len(w), self.plan.run.address(gain), FN_F64)
        else:
            if gain != 0:
                c.append(self.plan.run.take(gain, 1)[0])
            self.t = SampleTables(self.plan.run.take(at_a, words_a) if words_a > 0 else List[UInt64](),
                                  self.plan.run.take(at_b, words_b) if words_b > 0 else List[UInt64](), c^, q^, True, True)


def _answered[OP: Int, DEVICE: Bool](
    mut r: _Response[DEVICE], w: List[Float64], shown: List[Float64], levels: Bool
) raises -> FnResult:
    """freqresp's answer, or (levels) bode's: the responses at w by the cell OP; `shown`: the frequencies the answer lists."""
    var count = len(w)
    if levels:
        comptime if DEVICE:
            return _levels_there[OP, DEVICE](r, w, shown)
        else:
            var h = samples_list[OP, 2, False](r.t, count, r.work)
            _sides_at_zero[OP](r.t, w, r.work, h)
            return _levels(h^, shown)
    var names: List[String] = [String("w"), String("H")]
    var dtypes: List[Int] = [FN_F64, FN_C128]
    var out = FnResult(names^, dtypes^)
    var stay = LentAnswers(r.plan.stay.there)
    put_line(stay, out, 0, shown)
    r.t.there = stay.there
    samples_run[OP, DType.uint64, 2, DEVICE](r.t, count, r.work, stay.alloc(out, 1, [count]))
    stay.give(out)
    return out^


def _responded[DEVICE: Bool](mut s: SystemRun[DEVICE], w: List[Float64], shown: List[Float64], discrete: Bool,
                                          levels: Bool) raises -> FnResult:
    var r = _Response[DEVICE](s, w, discrete)
    if s.form == 4:
        return _answered[MC_STATE_RESPONSE, DEVICE](r, w, shown, levels)
    if s.form == 3:
        if discrete:
            return _answered[SA_RESPONSE_ROOTS_DIGITAL, DEVICE](r, w, shown, levels)
        return _answered[SA_RESPONSE_ROOTS_ANALOG, DEVICE](r, w, shown, levels)
    if discrete:
        return _answered[SA_RESPONSE_DIGITAL, DEVICE](r, w, shown, levels)
    return _answered[SA_RESPONSE_ANALOG, DEVICE](r, w, shown, levels)


def respond_frequencies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, levels: Bool) raises -> FnResult:
    """freqresp, and bode (levels: decibels and degrees): list 1 w; words 1 w given, 3 n."""
    var fname = String("freqresp")
    var s = SystemRun[DEVICE](a, q, False, fname)
    _one_of_each(s, fname)
    var w = mo_list(a, q, 1)
    if mo_word(q, 1) == 0 and a[unsafe_offset=7] == 0:
        w = system_frequencies(s, mo_word(q, 3))  # (the roots are asked for here alone, as SciPy's: given w, none is refused)
    return _responded[DEVICE](s, w, w, False, levels)


def respond_steps_frequencies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, levels: Bool) raises -> FnResult:
    """dfreqresp, and dbode (levels) of a discrete system (lane w804), the words of `respond_frequencies` and word 4 whole:
    the response at exp(i w), w in radians a sample; None is n of them equally spaced from 0 to pi (2 pi: whole), the end
    left out. dbode answers w over dt."""
    var fname = String("dbode") if levels else String("dfreqresp")
    var s = SystemRun[DEVICE](a, q, True, fname)
    _one_of_each(s, fname)
    var w = mo_list(a, q, 1)
    if mo_word(q, 1) == 0 and a[unsafe_offset=7] == 0:
        var n = mo_word(q, 3)
        if n < 0:
            raise Error("ValueError: worN must be nonnegative, got " + String(n))
        var end = Float64(2.0 if mo_word(q, 4) != 0 else 1.0)
        w = List[Float64](capacity=n)
        for i in range(n):  # small-loop(the frequencies)
            w.append(m64(m64(Float64(i), end) / Float64(n), PI64))
    return _responded[DEVICE](s, w, _scaled_down(w, s.dt) if levels else w.copy(), True, levels)


def _scaled_down(w: List[Float64], by: Float64) -> List[Float64]:
    """Radians a sample as radians a second."""
    var made = List[Float64](capacity=len(w))
    for i in range(len(w)):  # small-loop(the frequencies)
        made.append(w[i] / by)
    return made^


def _sides_at_zero[OP: Int](mut t: SampleTables, w: List[Float64], work: Int, mut h: List[UInt64]) raises:
    """The CPU library's (the device's: SC_SIDE in `_levels_there`). Where the response at the frequency 0 is a number below 0 its
    angle is 180 or -180 by the sign of an imaginary part that is 0: the sign it has just above 0 is given to it (h, the responses at w), so that the angle goes on from there without a
    turn (lane w869: SciPy leaves the sign to the rounding of its roots). t: the operands of OP's run; the one more response, at
    1e-150, is asked for only where there is such a number."""
    var asked = False
    var side = UInt64(0)
    for i in range(len(w)):  # small-loop(the frequencies)
        if w[i] == 0.0 and dv(h[2 * i + 1]) == 0.0 and dv(h[2 * i]) < 0.0:
            if not asked:
                t.c[0] = dw(1e-150)
                var above = samples_list[OP, 2, False](t, 1, work)
                side = UInt64(0x8000000000000000) if dv(above[1]) < 0.0 else UInt64(0)  # (the zero below 0, or 0)
                asked = True
            h[2 * i + 1] = side


def _turned_runs(turned: List[UInt64], count: Int) -> List[Int64]:
    """MC_UNWRAPPED's words: the count, and the turns before each run of frequencies."""
    var words: List[Int64] = [Int64(count)]
    var turns = Int64(0)
    for r in range((count + FLAG_RUN - 1) // FLAG_RUN):  # driver-loop: over the runs of frequencies
        words.append(turns)
        turns += Int64(Int(dv(turned[r])))
    return words^


def _level_fields() -> FnResult:
    var names: List[String] = [String("w"), String("mag"), String("phase")]
    return FnResult(names^, List[Int](length=3, fill=FN_F64))


def _levels(var h: List[UInt64], w: List[Float64]) raises -> FnResult:
    """w, and the size in decibels and the continuous angle in degrees of the responses h, in the CPU library."""
    var count = len(w)
    var table = SampleTables(h^, List[UInt64](), List[UInt64](), List[Int64]())
    var level = samples_list[MC_LEVEL, 2, False](table, count, 200)
    # numpy.unwrap: the turns taken back add up along the frequencies, a whole number a run of them
    var angles = SampleTables(level^, List[UInt64](), List[UInt64](), [Int64(count)], True)
    angles.q = _turned_runs(samples_list[MC_TURNS, 1, False](angles, (count + FLAG_RUN - 1) // FLAG_RUN, 10 * FLAG_RUN), count)
    var out = _level_fields()
    put_vector(out, 0, w)
    var mag = out.alloc(1, [count])
    samples_run[MC_UNWRAPPED, DType.uint64, 2, False, True](angles, count, 5 * FLAG_RUN, mag, out.alloc(2, [count]))
    return out^


def _levels_there[OP: Int, DEVICE: Bool](mut r: _Response[DEVICE], w: List[Float64], shown: List[Float64]) raises -> FnResult:
    """`_sides_at_zero` and `_levels` in a GPU library: the responses, their sizes and angles are made on the device, and stay there
    when the system lies there; the whole turns of each run of FLAG_RUN frequencies come home for every call."""
    var count = len(w)
    var out = _level_fields()
    if count == 0:
        put_vector(out, 0, shown)
        put_vector(out, 1, List[Float64]())
        put_vector(out, 2, List[Float64]())
        return out^
    var runs = (count + FLAG_RUN - 1) // FLAG_RUN
    var h = FORM_HEAD
    var at_w = h + 2 * count
    var side = at_w + count
    var level = side + 2
    var turned = level + 2 * count
    var t = FormRun[DEVICE](turned + runs, 1)
    r.t.there = True
    samples_run[OP, DType.uint64, 2, DEVICE](r.t, count, r.work, t.run.address(h))
    var at_zero = False
    for i in range(count):  # small-loop(the caller's frequencies)
        at_zero = at_zero or w[i] == 0.0
    if at_zero:
        r.t.c[0] = dw(1e-150)
        samples_run[OP, DType.uint64, 2, DEVICE](r.t, 1, r.work, t.run.address(side))
        var words = List[UInt64](capacity=count)
        _append(words, w)
        t.run.put(at_w, words)
        t.run.run[SC_SIDE](count, count, StepArgs(h, at_w, side))
    var table = SampleTables(List[UInt64](), List[UInt64](), List[UInt64](), List[Int64]())
    table.lend_a(t.run.address(h), 2 * count, FN_F64)
    table.there = True
    samples_run[MC_LEVEL, DType.uint64, 2, DEVICE](table, count, 200, t.run.address(level))
    var angles = SampleTables(List[UInt64](), List[UInt64](), List[UInt64](), [Int64(count)])
    angles.lend_a(t.run.address(level), 2 * count, FN_F64)
    angles.there = True
    samples_run[MC_TURNS, DType.uint64, 1, DEVICE](angles, runs, 10 * FLAG_RUN, t.run.address(turned))
    angles.q = _turned_runs(t.run.take(turned, runs), count)
    var stay = LentAnswers(r.plan.stay.there)
    angles.there = stay.there
    put_line(stay, out, 0, shown)
    var mag = stay.alloc(out, 1, [count])
    samples_run[MC_UNWRAPPED, DType.uint64, 2, DEVICE, True](angles, count, 5 * FLAG_RUN, mag, stay.alloc(out, 2, [count]))
    _ = t^  # its words are read by the runs above, which have waited
    stay.give(out)
    return out^


# ---------------------------------------------------------------- cont2discrete


def _discrete_words(n: Int, m: Int, outputs: Int) -> Int:
    """`_discrete`'s room."""
    return max(2 * n * n + 2 * outputs * n + outputs * m,
               n * (n + 2 * m) + outputs * m + max(held_words(n, m), n * n + exponential_words(n) + n * m))


def _discrete[DEVICE: Bool](mut t: FormRun[DEVICE], given: Int, dst: Int, n: Int, m: Int, outputs: Int, dt: Float64, method: Int,
                           alpha: Float64, room: Int) raises:
    """The states at `given` sampled at steps of dt, at `dst`."""
    var b = given + n * n
    var c = b + n * m
    var d = c + outputs * n
    var made_b = dst + n * n
    var made_c = made_b + n * m
    var made_d = made_c + outputs * n
    if method == C2D_GBT:
        # (each solve uses its matrix up)
        var left = room
        var used = left + n * n
        var turned = used + n * n
        var through = turned + outputs * n
        unit(t, left, n)
        plus(t, left, given, left, n * n, -m64(alpha, dt))
        unit(t, dst, n)
        plus(t, dst, given, dst, n * n, m64(1.0 - alpha, dt))
        copied(t, left, used, n * n)
        solved(t, used, n, dst, n)
        scaled(t, b, made_b, n * m, dt)
        copied(t, left, used, n * n)
        solved(t, used, n, made_b, m)
        t.run.run[SC_TURNED](n * n, n * n, StepArgs(left, n, n, used))
        t.run.run[SC_TURNED](outputs * n, outputs * n, StepArgs(c, outputs, n, turned))
        solved(t, used, n, turned, outputs)
        t.run.run[SC_TURNED](outputs * n, outputs * n, StepArgs(turned, n, outputs, made_c))
        times(t, c, made_b, through, outputs, n, m)
        plus(t, d, through, made_d, outputs * m, alpha)
        return
    copied(t, c, made_c, outputs * n)
    if method == C2D_IMPULSE:
        t.run.run[SC_MOST](1, outputs * m, StepArgs(d, outputs * m))
        if not (dv(t.run.take(FH_NORM, 1)[0]) <= 1e-8):
            raise Error("ValueError: Impulse method is only applicable to strictly proper systems")
        scaled(t, given, room, n * n, dt)
        copied(t, exponential(t, room, n, room + n * n), dst, n * n)
        times(t, dst, b, room, n, n, m)
        scaled(t, room, made_b, n * m, dt)
        times(t, c, b, room, outputs, n, m)
        scaled(t, room, made_d, outputs * m, dt)
        return
    var through = room + n * (n + 2 * m)
    held_step(t, given, n, m, dt, method == C2D_FOH, room, through + max(outputs, n) * m)
    var b0 = room + n * n
    copied(t, room, dst, n * n)
    if method == C2D_ZOH:
        copied(t, b0, made_b, n * m)
        copied(t, d, made_d, outputs * m)
        return
    # the triangle hold: the late half of the input moved into the state and the output
    times(t, room, b0 + n * m, through, n, n, m)
    plus(t, b0, through, made_b, n * m, 1.0)
    times(t, c, b0 + n * m, through, outputs, n, m)
    plus(t, d, through, made_d, outputs * m, 1.0)


def to_discrete[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """cont2discrete: arrays 0 .. 3 the system; float 0 dt, 1 alpha; words 0 the method (C2D_*), 1 alpha given."""
    var s = SystemRun[DEVICE](a, q, False, String("cont2discrete"))
    var alpha = f[unsafe_offset=1]
    var method = mo_word(q, 0)
    if method >= C2D_BILINEAR:
        # the generalized bilinear transform with its weight named: 1/2, 0 (Euler's step) or 1 (the backward one)
        alpha = Float64(0.5) if method == C2D_BILINEAR else Float64(method - C2D_EULER)
        method = C2D_GBT
    elif method == C2D_GBT:
        if mo_word(q, 1) == 0:
            raise Error("ValueError: Alpha parameter must be specified for the generalized bilinear transform (gbt) method")
        if not (alpha >= 0.0 and alpha <= 1.0):
            raise Error("ValueError: Alpha parameter must be within the interval [0,1] for the gbt method")
    var dt = f[unsafe_offset=0]
    var n = s.n
    var m = s.inputs
    var outputs = s.outputs
    var line = n + 1
    # the words: the system, the one made, its transfer function, its roots, dt
    var given = FORM_HEAD
    var made = given + s.words()
    var num = made + s.words()
    var pairs = num + (outputs + 1) * line
    var z = pairs + 4 * line
    var p = z + 2 * line
    var roots = p + 2 * line
    var step = roots + 2 * (s.zeros + s.poles) + 1
    var room = step + 1
    var t = FormRun[DEVICE](room + max(_discrete_words(n, m, outputs) + max(outputs, n) * m,
                                      max(form_transfer_words(n, outputs), 2 * form_roots_words(line))), 1)
    hand_over(t, given, s.t, s.at, s.words())
    _discrete(t, given, made, n, m, outputs, dt, method, alpha, room)
    var names: List[String] = [
        String("num"), String("den"), String("zeros"), String("poles"), String("gain"), String("A"), String("B"),
        String("C"), String("D"), String("dt"),
    ]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_C128, FN_C128, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64]
    var out = FnResult(names^, dtypes^)
    t.number(step, dt)
    if s.form == 4:
        form_refused(Int(t.head()[FH_STATUS]))
        t.answer(out, 5, made, [n, n], FORM_WORDS)
        t.answer(out, 6, made + n * n, [n, m], FORM_WORDS)
        t.answer(out, 7, made + n * (n + m), [outputs, n], FORM_WORDS)
        t.answer(out, 8, made + n * (n + m) + outputs * n, [outputs, m], FORM_WORDS)
    else:
        t.run.team[FQ_TRANSFER](StepArgs(made, n, m, outputs, 0, num, room, 0))
        if s.form == 2:
            form_refused(Int(t.head()[FH_STATUS]))
            t.answer(out, 0, num, [outputs, line], FORM_WORDS)
            t.answer(out, 1, num + outputs * line, [line], FORM_WORDS)
        else:
            t.run.run[SC_LEAD](1, line, StepArgs(num, line))
            t.run.run[FC_PAIR](2 * line, 4 * line, StepArgs(num, pairs))
            t.run.put(FH_COLS, [UInt64(line), UInt64(line)])
            t.run.run[FC_ROOTS](2, 1000 * line * line,
                                StepArgs(pairs, pairs + 2 * line, z, p, room, form_roots_words(line)))
            hand_over(t, roots, s.t, s.z, 2 * (s.zeros + s.poles) + 1)
            t.run.run[SC_MOVED](1, 100 * line, StepArgs(roots, s.zeros, roots + 2 * s.zeros, s.poles, z, p, room,
                                                        1 if method == C2D_GBT else 0, d0=dw(dt), d1=dw(alpha)))
            var head = t.head()
            roots_refused(head)
            t.answer(out, 2, z, [Int(head[FH_ROOTS])], FORM_PAIRS)
            t.answer(out, 3, p, [Int(head[FH_ROOTS + 1])], FORM_PAIRS)
            t.answer(out, 4, FH_GAIN, List[Int](), FORM_WORDS)
    t.answer(out, 9, step, List[Int](), FORM_WORDS)
    t.give(out)
    _ = s^  # (its words are read by the copies above, which have waited)
    return out^
