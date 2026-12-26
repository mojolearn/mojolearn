# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.signal's LINEAR SYSTEMS AS FUNCTIONS (SciPy 1.18.1, _ltisys.py, _lti_conversion.py; lane w752b, 2026-12-23):
lsim, impulse, step, dlsim, dimpulse, dstep, freqresp, bode and cont2discrete, of a system given by its values: (num,
den), (zeros, poles, gain) or (A, B, C, D), a discrete one with its dt last.

A SYSTEM'S OWN MATRICES are a few dozen float64 numbers: the change of form (signal/filter_forms.mojo), the matrix
exponential and the solves of the conversions run on the host with the other designs, every product pinned. The library's
other matrix exponential (pkpd/expm_bodies.mojo) is float32 and a batch's; a sampled system needs float64, so `expm64`
is written here: the diagonal Pade approximant of order 8 of the matrix scaled below 1/2, squared back.

A SIMULATION goes over its steps in blocks (signal/more_cells.mojo THE BLOCKS OF A SIMULATION): each block's steps from
rest, then every output, run on the device for a device request, one thread a block. Between them each block's first state
is owed to the block before it: a chain of blocks, run as a simulation of its own (`_carried`), so the host carries at
most 64 blocks' states a call. A system has any number of states: past LTI_FRAME_STATES a block holds them in the run's
buffer and not in its frame (`_blocks`).

A FREQUENCY RESPONSE of four matrices is C (z I - A)^-1 B + D itself (signal/more_cells.mojo `state_response`, one thread a
frequency), A brought to Hessenberg form on the host first. SciPy goes through the transfer function's coefficients, or its
roots: sums of products of all the poles, which leave float64's range or cancel for a few dozen states. The other two forms
are read as they are given.

AN INPUT ON THE DEVICE (lane w910; lsim's U, dlsim's u) is read where it lies by both runs, and the outputs and states stay
there. The times are the caller's list, or the steps' arithmetic: host fields. The blocks' first states still pass through
the host, one row for every LTI_BLOCK steps, as in every call.

CARE: once per call. No state."""
from std.math import floor
from core.d64_words import dv, dw
from core.device_lent import LentAnswers, on_device_array
from core.fn_entry_kit import FN_C128, FN_F64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from core.host_parallel import host_parallelize
from core.special_elem_d64 import sx_sincos
from signal.design import Zpk, zpk2tf_a, zpk2tf_b
from signal.filter_forms import (
    RootForm, StateForm, matrix_given, state_poles, state_roots, states_given, states_tf, tf_roots, tf_states, to_hessenberg,
)
from signal.more_cells import (
    BLOCK_FORCED, BLOCK_STEPS, FLAG_RUN, LTI_BLOCK, LTI_FRAME_STATES, MC_LEVEL, MC_LINEAR, MC_STATE_RESPONSE, MC_TURNS,
    MC_UNWRAPPED,
)
from signal.more_request import mo_array, mo_complex, mo_list, mo_numbers, mo_word
from signal.poly_math import poly_real, poly_roots, roots_in_order
from signal.result_put import put_complex, put_f64, put_number, put_vector
from signal.samples_cells import (
    SA_RESPONSE_ANALOG, SA_RESPONSE_DIGITAL, SA_RESPONSE_ROOTS_ANALOG, SA_RESPONSE_ROOTS_DIGITAL,
)
from signal.samples_fn_entry import analog_frequencies, samples_here, samples_of
from signal.samples_run import SampleTables, blocks_run, few_words, samples_list, samples_run
from signal.sig_math import C64, PI64, c64_div, c64_mul, exp64, m64

#: cont2discrete's methods
comptime C2D_GBT = 0
comptime C2D_ZOH = 1
comptime C2D_FOH = 2
comptime C2D_IMPULSE = 3
comptime C2D_BILINEAR = 4
comptime C2D_EULER = 5  # 6: the backward difference

#: the products of a matrix product from which its rows are split over the host's cores (that of 64 states)
comptime _SPLIT_WORK = 262144


# ---------------------------------------------------------------- small dense matrices, row-major


@always_inline
def _times_row(mut c: List[Float64], a: List[Float64], b: List[Float64], i: Int, k: Int, m: Int):
    """Row i of the product, each sum with the inner index ascending."""
    for j in range(m):  # small-loop(a system's states)
        var s = Float64(0)
        for l in range(k):  # small-loop(a system's states)
            s += m64(a[i * k + l], b[l * m + j])
        c[i * m + j] = s


def _times(a: List[Float64], b: List[Float64], n: Int, k: Int, m: Int) -> List[Float64]:
    """(n x k) (k x m). A large product's rows are split over the host's cores."""
    var c = List[Float64](length=n * m, fill=Float64(0))
    if n * k * m < _SPLIT_WORK:
        for i in range(n):  # small-loop(a system's states)
            _times_row(c, a, b, i, k, m)
        return c^

    def row(i: Int) {mut c, imm a, imm b, imm k, imm m}:
        _times_row(c, a, b, i, k, m)

    host_parallelize(row, n, 2 * n * k * m)
    return c^


def _scaled(a: List[Float64], by: Float64) -> List[Float64]:
    var c = List[Float64](capacity=len(a))
    for i in range(len(a)):  # small-loop(a system's numbers)
        c.append(m64(a[i], by))
    return c^


def _plus(a: List[Float64], b: List[Float64], by: Float64) -> List[Float64]:
    """a + by b."""
    var c = List[Float64](capacity=len(a))
    for i in range(len(a)):  # small-loop(a system's numbers)
        c.append(a[i] + m64(by, b[i]))
    return c^


def _unit(n: Int) -> List[Float64]:
    var c = List[Float64](length=n * n, fill=Float64(0))
    for i in range(n):  # small-loop(a system's states)
        c[i * n + i] = Float64(1)
    return c^


def _turned(a: List[Float64], rows: Int, cols: Int) -> List[Float64]:
    var c = List[Float64](length=rows * cols, fill=Float64(0))
    for i in range(rows):  # small-loop(a system's states)
        for j in range(cols):  # small-loop(a system's states)
            c[j * rows + i] = a[i * cols + j]
    return c^


def _solved(a_in: List[Float64], b_in: List[Float64], n: Int, m: Int) raises -> List[Float64]:
    """a^-1 b by elimination with the largest pivot (of equals the first)."""
    var a = a_in.copy()
    var b = b_in.copy()
    for k in range(n):  # small-loop(a system's states)
        var best = k
        for i in range(k + 1, n):  # small-loop(the rows below)
            if abs(a[i * n + k]) > abs(a[best * n + k]):
                best = i
        var pivot = a[best * n + k]
        if pivot == 0.0 or pivot != pivot:
            raise Error("LinAlgError: Matrix is singular.")
        if best != k:
            for j in range(n):  # small-loop(a row)
                var v = a[k * n + j]
                a[k * n + j] = a[best * n + j]
                a[best * n + j] = v
            for j in range(m):  # small-loop(a row)
                var v = b[k * m + j]
                b[k * m + j] = b[best * m + j]
                b[best * m + j] = v
        for i in range(k + 1, n):  # small-loop(the rows below)
            var f = a[i * n + k] / pivot
            if f == 0.0:
                continue
            for j in range(k, n):  # small-loop(a row)
                a[i * n + j] = a[i * n + j] - m64(f, a[k * n + j])
            for j in range(m):  # small-loop(a row)
                b[i * m + j] = b[i * m + j] - m64(f, b[k * m + j])
    for k in range(n - 1, -1, -1):  # small-loop(the unknowns, the last first)
        for j in range(m):  # small-loop(the right-hand sides)
            var s = b[k * m + j]
            for i in range(k + 1, n):  # small-loop(the unknowns after it)
                s -= m64(a[k * n + i], b[i * m + j])
            b[k * m + j] = s / a[k * n + k]
    return b^


def expm64(a_in: List[Float64], n: Int) raises -> List[Float64]:
    """exp of an n x n matrix (module note)."""
    var norm = Float64(0)
    for i in range(n):  # small-loop(the rows)
        var s = Float64(0)
        for j in range(n):  # small-loop(a row)
            s += abs(a_in[i * n + j])
        norm = max(norm, s)
    if norm - norm != 0.0:
        raise Error("ValueError: mojolearn.signal: a system's matrix must hold finite numbers")
    var squarings = 0
    var by = Float64(1)
    while m64(norm, by) > 0.5:  # small-loop(the halvings: at most 1100)
        by *= 0.5
        squarings += 1
    var a = _scaled(a_in, by)
    var power = _unit(n)
    var top = _unit(n)
    var low = _unit(n)
    var c = Float64(1)
    for k in range(1, 9):  # small-loop(the approximant's terms)
        c = m64(c, Float64(9 - k)) / Float64(k * (17 - k))
        power = _times(a, power, n, n, n)
        top = _plus(top, power, c)
        low = _plus(low, power, c if k % 2 == 0 else -c)
    var e = _solved(low, top, n, n)
    for _ in range(squarings):  # small-loop(the squarings)
        e = _times(e, e, n, n, n)
    return e^


# ---------------------------------------------------------------- the system


struct System(Movable):
    """A system's values and the form they came in: 2 (num, den), 3 (zeros, poles, gain), 4 (A, B, C, D)."""
    var form: Int
    var states: StateForm
    var b: List[Float64]
    var a: List[Float64]
    var roots: Zpk
    var dt: Float64

    def __init__(out self, form: Int):
        self.form = form
        self.states = StateForm(0, 0, 0)
        self.b = List[Float64]()
        self.a = List[Float64]()
        self.roots = Zpk()
        self.dt = 0.0


def read_system(a: FnIntPtr, q: FnIntPtr, discrete: Bool, fname: String) raises -> System:
    """Arrays 0 .. 4, the items given; a discrete system's last is dt."""
    var given = 0
    while given < 5 and a[given] != 0:  # small-loop(at most five items)
        given += 1
    var form = given - 1 if discrete else given
    if form < 2 or form > 4:
        raise Error("ValueError: mojolearn.signal." + fname + ": system must hold (num, den), (zeros, poles, gain) or "
            + "(A, B, C, D)" + (", and dt last" if discrete else "") + "; it has " + String(given) + " items")
    var s = System(form)
    if discrete:
        var dt = mo_numbers(mo_array(a, q, given - 1), String("dt"))
        if len(dt) != 1 or not (dt[0] > 0.0):
            raise Error("ValueError: mojolearn.signal." + fname + ": dt must be one positive number")
        s.dt = dt[0]
    if form == 4:
        s.states = states_given(mo_array(a, q, 0), mo_array(a, q, 1), mo_array(a, q, 2), mo_array(a, q, 3))
        return s^
    if form == 3:
        s.roots.z = mo_complex(mo_array(a, q, 0), String("zeros"))
        s.roots.p = mo_complex(mo_array(a, q, 1), String("poles"))
        var k = mo_numbers(mo_array(a, q, 2), String("gain"))
        if len(k) != 1:
            raise Error("ValueError: mojolearn.signal." + fname + ": the gain must be one number")
        s.roots.k = k[0]
        s.b = zpk2tf_b(s.roots)
        s.a = zpk2tf_a(s.roots)
        s.states = tf_states(s.b, 1, len(s.b), s.a)
        return s^
    var rows = 0
    var cols = 0
    s.b = matrix_given(mo_array(a, q, 0), String("num"), rows, cols)
    s.a = mo_numbers(mo_array(a, q, 1), String("den"))
    s.states = tf_states(s.b, rows, cols, s.a)
    return s^


def _one_of_each(s: StateForm, fname: String) raises:
    if s.inputs != 1 or s.outputs != 1:
        raise Error("ValueError: " + fname + "() requires a SISO (single input, single output) system.")


# ---------------------------------------------------------------- the simulation


struct Steps(Movable):
    """x_{n+1} = a x_n + b0 u_n + b1 u_{n+1}, y_n = c x_n + d u_n."""
    var a: List[Float64]
    var b0: List[Float64]
    var b1: List[Float64]

    def __init__(out self, var a: List[Float64], var b0: List[Float64], var b1: List[Float64]):
        self.a = a^
        self.b0 = b0^
        self.b1 = b1^


def _append(mut words: List[UInt64], values: List[Float64]):
    for i in range(len(values)):  # small-loop(a system's numbers)
        words.append(dw(values[i]))


def _block_work(n: Int, m: Int) -> Int:
    """The scalar operations of a block of steps."""
    return 2 * LTI_BLOCK * n * (n + 2 * m)


def _blocks[WHAT: Int, DEVICE: Bool](mut t: SampleTables, n: Int, blocks: Int, work: Int, dst: Int, first: Int,
                                     states: Int = 0, rest: Int = 0) raises:
    """`blocks_run` of a system of n states: held in the items' frames where they fit, else in the run's buffer, two states'
    words an item. Chosen once a launch."""
    if n > LTI_FRAME_STATES:
        blocks_run[WHAT, True, DEVICE](t, blocks, work, dst, first, states, rest, 2 * n)
    else:
        blocks_run[WHAT, False, DEVICE](t, blocks, work, dst, first, states, rest)


def _carried[DEVICE: Bool](step: List[Float64], n: Int, var forced: List[UInt64], x0: List[Float64], blocks: Int
                           ) raises -> List[UInt64]:
    """The first states of blocks 0 .. `blocks`: x_{b+1} = step^LTI_BLOCK x_b + forced_b, a chain of blocks. It is the
    simulation of that system, whose own blocks are LTI_BLOCK times fewer: on the column until at most LTI_BLOCK are
    left, which the host carries (at most 64 small products a call, whatever the number of steps)."""
    var whole = step.copy()
    var reach = 1
    while reach < LTI_BLOCK:  # small-loop(the squarings)
        whole = _times(whole, whole, n, n, n)
        reach *= 2
    var firsts = List[UInt64]()
    if blocks <= LTI_BLOCK:
        _append(firsts, x0)
        var x = x0.copy()
        for b in range(blocks):  # driver-loop: over at most LTI_BLOCK blocks
            x = _times(whole, x, n, n, 1)
            for i in range(n):  # small-loop(a system's states)
                x[i] += dv(forced[b * n + i])
                firsts.append(dw(x[i]))
        return firsts^
    # A = step^LTI_BLOCK, B0 the unit matrix, B1 zero, no output; its last step reads one row of inputs further
    var words = List[UInt64]()
    _append(words, whole)
    _append(words, _unit(n))
    _append(words, List[Float64](length=n * n, fill=Float64(0)))
    for _ in range(n):  # small-loop(a system's states)
        forced.append(0)
    var count = blocks + 1
    var t = SampleTables(words^, forced^, List[UInt64](), [Int64(n), Int64(n), 0, Int64(count), 1], True, True)
    var above = blocks // LTI_BLOCK
    var next = List[UInt64](unsafe_uninit_length=max(above * n, 1))
    _blocks[BLOCK_FORCED, DEVICE](t, n, above, _block_work(n, n), Int(next.unsafe_ptr()), above * n)
    _ = len(next)  # written through its address above
    t.c = _carried[DEVICE](whole, n, next^, x0, above)
    firsts = List[UInt64](unsafe_uninit_length=count * n)
    _blocks[BLOCK_STEPS, DEVICE](t, n, above + 1, _block_work(n, n), 0, 0, Int(firsts.unsafe_ptr()), count * n)
    _ = len(firsts)  # written through its address above
    return firsts^


struct Simulation[DEVICE: Bool](Movable):
    """The steps of a system from x0 under the inputs u (one row a step), ready to be read."""
    var t: SampleTables
    var count: Int
    var states: Int
    var inputs: Int
    var outputs: Int

    def __init__(out self, s: StateForm, step: Steps, var u: List[UInt64], x0: List[Float64], count: Int,
                 u_there: Int = 0, u_dtype: Int = FN_F64) raises:
        """`u_there` (lane w910): the inputs lie at this device address, `u_dtype` numbers, and u is empty."""
        var n = s.n
        var m = s.inputs
        self.count = count
        self.states = n
        self.inputs = m
        self.outputs = s.outputs
        var words = List[UInt64]()
        _append(words, step.a)
        _append(words, step.b0)
        _append(words, step.b1)
        _append(words, s.c)
        _append(words, s.d)
        var q: List[Int64] = [Int64(n), Int64(m), Int64(s.outputs), Int64(count), 0]
        # the system and its inputs are read by both runs: uploaded once
        self.t = SampleTables(words^, u^, List[UInt64](), q^, True, True)
        if u_there != 0:
            self.t.lend_b(u_there, count * m, u_dtype)
        # every block that has one after it, from rest; then the blocks' first states
        var blocks = (count - 1) // LTI_BLOCK
        if blocks == 0 or n == 0:
            var firsts = List[UInt64]()
            _append(firsts, x0)
            if n == 0:
                firsts.append(0)
            swap(self.t.c, firsts)  # (a nested field is replaced by a swap, never by an assignment)
            return
        var forced = List[UInt64](unsafe_uninit_length=blocks * n)
        _blocks[BLOCK_FORCED, Self.DEVICE](self.t, n, blocks, _block_work(n, m), Int(forced.unsafe_ptr()), blocks * n)
        _ = len(forced)  # written through its address above
        var carried = _carried[Self.DEVICE](step.a, n, forced^, x0, blocks)
        swap(self.t.c, carried)

    def read_into(mut self, outputs: Int, states: Int = 0, there: Bool = False) raises:
        """count x outputs values at `outputs`, and count x states values at `states` (0: not asked), in one run; `there`:
        both are device memory."""
        self.t.there = there
        self.t.q[4] = Int64(1 if states != 0 else 0)
        _blocks[BLOCK_STEPS, Self.DEVICE](
            self.t, self.states, (self.count - 1) // LTI_BLOCK + 1, _block_work(self.states, self.inputs + self.outputs),
            outputs, self.count * self.outputs, states, self.count * self.states if states != 0 else 0)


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


def _held(s: StateForm, dt: Float64, interp: Bool) raises -> Steps:
    """The continuous system's step of dt: its input held, or on a line between the samples (SciPy's lsim)."""
    var n = s.n
    var m = s.inputs
    var size = n + (2 * m if interp else m)
    var big = List[Float64](length=size * size, fill=Float64(0))
    for i in range(n):  # small-loop(a system's states)
        for j in range(n):  # small-loop(a system's states)
            big[i * size + j] = m64(s.a[i * n + j], dt)
        for j in range(m):  # small-loop(a system's inputs)
            big[i * size + n + j] = m64(s.b[i * m + j], dt)
    if interp:
        for j in range(m):  # small-loop(a system's inputs)
            big[(n + j) * size + n + m + j] = Float64(1)
    var e = expm64(big, size)
    var a = List[Float64]()
    var b0 = List[Float64]()
    var b1 = List[Float64]()
    for i in range(n):  # small-loop(a system's states)
        for j in range(n):  # small-loop(a system's states)
            a.append(e[i * size + j])
        for j in range(m):  # small-loop(a system's inputs)
            var late = e[i * size + n + m + j] if interp else Float64(0)
            b1.append(late)
            b0.append(e[i * size + n + j] - late)
    return Steps(a^, b0^, b1^)


def _first_state(x0: List[Float64], n: Int) raises -> List[Float64]:
    if len(x0) == 0:
        return List[Float64](length=n, fill=Float64(0))
    if len(x0) != n:
        raise Error("ValueError: mojolearn.signal: the first state must hold " + String(n) + " numbers, got "
            + String(len(x0)))
    return x0.copy()


def _simulated[DEVICE: Bool](s: StateForm, t: List[Float64], var u: List[UInt64], x0: List[Float64], interp: Bool,
                             with_states: Bool, names: List[String], u_there: Int = 0, u_dtype: Int = FN_F64) raises -> FnResult:
    """lsim's answer: T, yout and (with_states) xout; with the inputs on the device (`u_there`), yout and xout stay there."""
    var n = s.n
    var count = len(t)
    if count == 0:
        raise Error("ValueError: mojolearn.signal: T must hold at least one time")
    if not (t[0] >= 0.0):
        raise Error("ValueError: Initial time must be nonnegative")
    var first = _first_state(x0, n)
    if t[0] > 0.0:
        # forward to the first time without input
        first = _times(expm64(_scaled(s.a, t[0]), n), first, n, n, 1)
    var step: Steps
    if count > 1:
        step = _held(s, _equally_spaced(t), interp)
    else:
        var still = List[Float64](length=n * s.inputs, fill=Float64(0))
        step = Steps(_unit(n), still.copy(), still.copy())
    var run = Simulation[DEVICE](s, step, u^, first, count, u_there, u_dtype)
    var out = FnResult(names.copy(), List[Int](length=len(names), fill=FN_F64))
    put_vector(out, 0, t)
    # (states of no system, and outputs of none, are fields of no word: the run writes neither)
    var stay = LentAnswers(u_there != 0)
    var outputs = stay.alloc(out, 1, _squeezed(count, s.outputs))
    run.read_into(outputs, stay.alloc(out, 2, _squeezed(count, n)) if with_states else 0, stay.there)
    stay.give(out)
    return out^


def _times_given(a: FnIntPtr, q: FnIntPtr, s: StateForm) raises -> List[Float64]:
    """T (list 1), or impulse's and step's own: word 1 T given, 2 N given, 3 N."""
    if mo_word(q, 1) != 0 or a[7] != 0:
        return mo_list(a, q, 1)
    var count = mo_word(q, 3) if mo_word(q, 2) != 0 else 100
    if count < 1:
        raise Error("ValueError: mojolearn.signal: N must be positive, got " + String(count))
    # seven time constants of the slowest mode
    var modes = state_poles(s.a, s.n)
    var slow = Float64(0)
    for i in range(len(modes)):  # small-loop(a system's modes)
        slow = abs(modes[i].re) if i == 0 else min(slow, abs(modes[i].re))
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
    var s = read_system(a, q, False, String("lsim"))
    var t = mo_list(a, q, 1)
    var count = len(t)
    var m = s.states.inputs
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
    return _simulated[DEVICE](s.states, t, u^, mo_list(a, q, 0), mo_word(q, 0) != 0, True, names,
                              ux.address if there else 0, ux.dtype)


def respond[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, kick: Bool) raises -> FnResult:
    """impulse (kick: the input's column as the first state) and step (an input of ones): list 0 X0, 1 T; words 1 .. 3."""
    var fname = String("impulse") if kick else String("step")
    var s = read_system(a, q, False, fname)
    if s.states.inputs != 1:
        raise Error("ValueError: System does not define that many inputs.")
    var t = _times_given(a, q, s.states)
    var x0 = _first_state(mo_list(a, q, 0), s.states.n)
    var fill = dw(Float64(0) if kick else Float64(1))
    if kick:
        x0 = _plus(x0, s.states.b, Float64(1))
    var u = List[UInt64](length=len(t), fill=fill)
    var names: List[String] = [String("T"), String("yout")]
    return _simulated[DEVICE](s.states, t, u^, x0, False, False, names)


# ---------------------------------------------------------------- discrete systems


def _sampled[DEVICE: Bool](t: List[Float64], var u: List[UInt64], m: Int, dt: Float64, mut count: Int,
                           mut stop: Float64) raises -> List[UInt64]:
    """The inputs given at the times t (none: at every step) at the system's own steps, on a line between them."""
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
    return samples_list[MC_LINEAR, 1, DEVICE](table, count * m, 100)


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


def _own_steps(s: StateForm) -> Steps:
    return Steps(s.a.copy(), s.b.copy(), List[Float64](length=s.n * s.inputs, fill=Float64(0)))


def simulate_steps[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """dlsim: arrays 0 .. 4 the system with its dt last, 5 u; lists 0 x0, 1 t."""
    var s = read_system(a, q, True, String("dlsim"))
    var ux = mo_array(a, q, 5)
    var there = on_device_array(ux)
    var rows = ux.dims[0] if ux.rank() > 0 else 1
    var cols = ux.dims[1] if ux.rank() > 1 else 1
    if ux.rank() > 2 or cols != s.states.inputs or rows < 1:
        raise Error("ValueError: mojolearn.signal.dlsim: u must be (steps, " + String(s.states.inputs) + "), got shape "
            + fn_shape_text(ux.dims))
    var count = 0
    var stop = Float64(0)
    var times = mo_list(a, q, 1)
    var stay = LentAnswers(there and ux.count() > 0)
    var u: List[UInt64]
    var u_there = 0
    var u_dtype = FN_F64
    if not stay.there:
        u = _sampled[DEVICE](times, samples_of(ux), cols, s.dt, count, stop)
    elif len(times) == 1:  # the one row, which a host list places at its step
        u = _sampled[DEVICE](times, few_words(ux.address, ux.count(), ux.dtype), cols, s.dt, count, stop)
    else:
        u = List[UInt64]()
        _steps_counted(times, rows, cols, s.dt, count, stop)
        u_there = ux.address
        u_dtype = ux.dtype
        if len(times) > 0:  # the inputs at the system's own steps, in words of the call's own
            var table = _between(times, List[UInt64](), cols, stop, count)
            table.lend_b(ux.address, ux.count(), ux.dtype)
            table.there = True
            u_there = stay.room(2 * count * cols)
            u_dtype = FN_F64
            samples_run[MC_LINEAR, DType.uint64, 1, DEVICE](table, count * cols, 100, u_there)
    var run = Simulation[DEVICE](s.states, _own_steps(s.states), u^, _first_state(mo_list(a, q, 0), s.states.n), count,
                                 u_there, u_dtype)
    var names: List[String] = [String("tout"), String("yout"), String("xout")]
    var out = FnResult(names^, List[Int](length=3, fill=FN_F64))
    put_vector(out, 0, _step_times(count, stop))
    var outputs = stay.alloc(out, 1, [count, s.states.outputs])
    run.read_into(outputs, stay.alloc(out, 2, [count, s.states.n]) if s.form == 4 else 0, stay.there)
    stay.give(out)
    return out^


def respond_steps[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, kick: Bool) raises -> FnResult:
    """dimpulse and dstep: every input in turn; list 0 x0, 1 t; words 2 n given, 3 n."""
    var s = read_system(a, q, True, String("dimpulse") if kick else String("dstep"))
    var m = s.states.inputs
    var t = mo_list(a, q, 1)
    var rows = len(t)
    if rows == 0:  # the system's own steps: no input is read between two times
        rows = mo_word(q, 3) if mo_word(q, 2) != 0 else 100
        if rows < 1:
            raise Error("ValueError: mojolearn.signal: n must be positive, got " + String(rows))
    var x0 = _first_state(mo_list(a, q, 0), s.states.n)
    var names: List[String] = [String("tout"), String("yout")]
    var out = FnResult(names^, List[Int](length=2, fill=FN_F64))
    var dst = 0
    for i in range(m):  # driver-loop: over the system's inputs
        var u = List[UInt64](length=rows * m, fill=0)
        for k in range(1 if kick else rows):  # small-loop(an input of ones)
            u[k * m + i] = dw(Float64(1))
        var count = 0
        var stop = Float64(0)
        var given = _sampled[DEVICE](t, u^, m, s.dt, count, stop)
        if i == 0:
            put_vector(out, 0, _step_times(count, stop))
            dst = out.alloc(1, [m, count, s.states.outputs])
        var run = Simulation[DEVICE](s.states, _own_steps(s.states), given^, x0, count)
        run.read_into(dst + 8 * i * count * s.states.outputs)
    return out^


# ---------------------------------------------------------------- the frequency response


def respond_frequencies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, levels: Bool) raises -> FnResult:
    """freqresp, and bode (levels: decibels and degrees): list 1 w; words 1 w given, 3 n."""
    var fname = String("freqresp")
    var s = read_system(a, q, False, fname)
    _one_of_each(s.states, fname)
    var w = mo_list(a, q, 1)
    if s.form == 4:
        if mo_word(q, 1) == 0 and a[7] == 0:
            var form = state_roots(s.states, 0, True)  # (its numerator below 1e-14 kept: lane w834)
            w = analog_frequencies(form.z, form.p, mo_word(q, 3))
        return _states_answered[DEVICE](s.states, w, w, False, levels)
    var t: SampleTables
    var roots = s.form == 3
    if roots:
        if mo_word(q, 1) == 0 and a[7] == 0:
            w = analog_frequencies(s.roots.z, s.roots.p, mo_word(q, 3))
        var c = List[UInt64]()
        _append(c, w)
        c.append(dw(s.roots.k))
        t = SampleTables(_pairs(s.roots.z), _pairs(s.roots.p), c^,
                         [Int64(len(s.roots.z)), Int64(len(s.roots.p)), Int64(len(w))])
    else:
        # the numerator without the leading zeros a change of form leaves
        var form = tf_roots(s.b, s.a)
        if mo_word(q, 1) == 0 and a[7] == 0:
            w = analog_frequencies(form.z, form.p, mo_word(q, 3))
        var c = List[UInt64]()
        _append(c, w)
        t = SampleTables(_pairs(poly_real(s.b)), _pairs(poly_real(s.a)), c^, [Int64(len(s.b)), Int64(len(s.a))])
    var count = len(w)
    var work = 20 * (len(t.a) + len(t.b))
    if not levels:
        var names: List[String] = [String("w"), String("H")]
        var dtypes: List[Int] = [FN_F64, FN_C128]
        var out = FnResult(names^, dtypes^)
        put_vector(out, 0, w)
        var dst = out.alloc(1, [count])
        if roots:
            samples_run[SA_RESPONSE_ROOTS_ANALOG, DType.uint64, 2, DEVICE](t, count, work, dst)
        else:
            samples_run[SA_RESPONSE_ANALOG, DType.uint64, 2, DEVICE](t, count, work, dst)
        return out^
    var h: List[UInt64]
    if roots:
        h = samples_list[SA_RESPONSE_ROOTS_ANALOG, 2, DEVICE](t, count, work)
        _sides_at_zero[SA_RESPONSE_ROOTS_ANALOG, DEVICE](t, w, work, h)
    else:
        h = samples_list[SA_RESPONSE_ANALOG, 2, DEVICE](t, count, work)
        _sides_at_zero[SA_RESPONSE_ANALOG, DEVICE](t, w, work, h)
    return _levels[DEVICE](h^, w)


def respond_steps_frequencies[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, levels: Bool) raises -> FnResult:
    """dfreqresp, and dbode (levels) of a discrete system (lane w804), the words of `respond_frequencies` and word 4 whole:
    the response at exp(i w), w in radians a sample; None is n of them equally spaced from 0 to pi (2 pi: whole), the end
    left out. dbode answers w over dt."""
    var fname = String("dbode") if levels else String("dfreqresp")
    var s = read_system(a, q, True, fname)
    _one_of_each(s.states, fname)
    var w = mo_list(a, q, 1)
    if mo_word(q, 1) == 0 and a[7] == 0:
        var n = mo_word(q, 3)
        if n < 0:
            raise Error("ValueError: worN must be nonnegative, got " + String(n))
        var end = Float64(2.0 if mo_word(q, 4) != 0 else 1.0)
        w = List[Float64](capacity=n)
        for i in range(n):  # small-loop(the frequencies)
            w.append(m64(m64(Float64(i), end) / Float64(n), PI64))
    if s.form == 4:
        return _states_answered[DEVICE](s.states, w, _scaled_down(w, s.dt) if levels else w.copy(), True, levels)
    var count = len(w)
    var c = List[UInt64]()
    _append(c, w)
    var t: SampleTables
    var roots = s.form == 3
    if roots:
        c.append(dw(s.roots.k))
        t = SampleTables(_pairs(s.roots.z), _pairs(s.roots.p), c^,
                         [Int64(len(s.roots.z)), Int64(len(s.roots.p)), Int64(count)])
    else:
        # polynomials in z as ones in 1 / z: the shorter starts with zeros
        var most = max(len(s.b), len(s.a))
        t = SampleTables(_pairs(poly_real(_led_by_zeros(s.b, most))), _pairs(poly_real(_led_by_zeros(s.a, most))), c^,
                         [Int64(most), Int64(most)])
    var work = 20 * (len(t.a) + len(t.b))
    if not levels:
        var names: List[String] = [String("w"), String("H")]
        var dtypes: List[Int] = [FN_F64, FN_C128]
        var out = FnResult(names^, dtypes^)
        put_vector(out, 0, w)
        var dst = out.alloc(1, [count])
        if roots:
            samples_run[SA_RESPONSE_ROOTS_DIGITAL, DType.uint64, 2, DEVICE](t, count, work, dst)
        else:
            samples_run[SA_RESPONSE_DIGITAL, DType.uint64, 2, DEVICE](t, count, work, dst)
        return out^
    var h: List[UInt64]
    if roots:
        h = samples_list[SA_RESPONSE_ROOTS_DIGITAL, 2, DEVICE](t, count, work)
        _sides_at_zero[SA_RESPONSE_ROOTS_DIGITAL, DEVICE](t, w, work, h)
    else:
        h = samples_list[SA_RESPONSE_DIGITAL, 2, DEVICE](t, count, work)
        _sides_at_zero[SA_RESPONSE_DIGITAL, DEVICE](t, w, work, h)
    return _levels[DEVICE](h^, _scaled_down(w, s.dt))


def _scaled_down(w: List[Float64], by: Float64) -> List[Float64]:
    """Radians a sample as radians a second."""
    var made = List[Float64](capacity=len(w))
    for i in range(len(w)):  # small-loop(the frequencies)
        made.append(w[i] / by)
    return made^


def _states_answered[DEVICE: Bool](s: StateForm, w: List[Float64], shown: List[Float64], discrete: Bool, levels: Bool
                                   ) raises -> FnResult:
    """The responses at w of a system of matrices, one input and one output (module note), as freqresp's answer or (levels)
    bode's; `shown`: the frequencies the answer lists."""
    var n = s.n
    var h = s.a.copy()
    var b = s.b.copy()
    var c = s.c.copy()
    to_hessenberg[True](h, n, b, c)
    var words = List[UInt64](capacity=n * n + 2 * n + 1)
    _append(words, _turned(h, n, n))  # by columns, as the cell goes over it
    _append(words, b)
    _append(words, c)
    _append(words, s.d)
    var at = List[UInt64](capacity=len(w))
    _append(at, w)
    var t = SampleTables(words^, List[UInt64](), at^, [Int64(n), Int64(1 if discrete else 0)])
    var work = 20 * n * (n + 4)
    if levels:
        var made = samples_list[MC_STATE_RESPONSE, 2, DEVICE](t, len(w), work)
        _sides_at_zero[MC_STATE_RESPONSE, DEVICE](t, w, work, made)
        return _levels[DEVICE](made^, shown)
    var names: List[String] = [String("w"), String("H")]
    var dtypes: List[Int] = [FN_F64, FN_C128]
    var out = FnResult(names^, dtypes^)
    put_vector(out, 0, shown)
    samples_run[MC_STATE_RESPONSE, DType.uint64, 2, DEVICE](t, len(w), work, out.alloc(1, [len(w)]))
    return out^


def _led_by_zeros(p: List[Float64], length: Int) -> List[Float64]:
    var made = List[Float64](length=length - len(p), fill=Float64(0))
    made.extend(p.copy())
    return made^


def _sides_at_zero[OP: Int, DEVICE: Bool](mut t: SampleTables, w: List[Float64], work: Int, mut h: List[UInt64]) raises:
    """Where the response at the frequency 0 is a number below 0 its angle is 180 or -180 by the sign of an imaginary part that is 0:
    the sign it has just above 0 is given to it (h, the responses at w), so that the angle goes on from there without a
    turn (lane w869: SciPy leaves the sign to the rounding of its roots). t: the operands of OP's run; the one more response, at
    1e-150, is asked for only where there is such a number."""
    var asked = False
    var side = UInt64(0)
    for i in range(len(w)):  # small-loop(the frequencies)
        if w[i] == 0.0 and dv(h[2 * i + 1]) == 0.0 and dv(h[2 * i]) < 0.0:
            if not asked:
                t.c[0] = dw(1e-150)
                var above = samples_list[OP, 2, DEVICE](t, 1, work)
                side = UInt64(0x8000000000000000) if dv(above[1]) < 0.0 else UInt64(0)  # (the zero below 0, or 0)
                asked = True
            h[2 * i + 1] = side


def _levels[DEVICE: Bool](var h: List[UInt64], w: List[Float64]) raises -> FnResult:
    """w, and the size in decibels and the continuous angle in degrees of the responses h."""
    var count = len(w)
    var table = SampleTables(h^, List[UInt64](), List[UInt64](), List[Int64]())
    var level = samples_list[MC_LEVEL, 2, DEVICE](table, count, 200)
    # numpy.unwrap: the turns taken back add up along the frequencies, a whole number a run of them
    var angles = SampleTables(level^, List[UInt64](), List[UInt64](), [Int64(count)], True)
    var runs = (count + FLAG_RUN - 1) // FLAG_RUN
    var turned = samples_list[MC_TURNS, 1, DEVICE](angles, runs, 10 * FLAG_RUN)
    var words: List[Int64] = [Int64(count)]
    var turns = Int64(0)
    for r in range(runs):  # driver-loop: over the runs of frequencies
        words.append(turns)
        turns += Int64(Int(dv(turned[r])))
    angles.q = words^
    var names: List[String] = [String("w"), String("mag"), String("phase")]
    var out = FnResult(names^, List[Int](length=3, fill=FN_F64))
    put_vector(out, 0, w)
    var mag = out.alloc(1, [count])
    samples_run[MC_UNWRAPPED, DType.uint64, 2, DEVICE, True](angles, count, 5 * FLAG_RUN, mag, out.alloc(2, [count]))
    return out^


def _pairs(values: List[C64]) -> List[UInt64]:
    var w = List[UInt64](capacity=2 * len(values))
    for i in range(len(values)):  # small-loop(a system's roots or coefficients)
        w.append(dw(values[i].re))
        w.append(dw(values[i].im))
    return w^


# ---------------------------------------------------------------- cont2discrete


def _discrete(s: StateForm, dt: Float64, method: Int, alpha: Float64) raises -> StateForm:
    var n = s.n
    var m = s.inputs
    var made = StateForm(n, m, s.outputs)
    if method == C2D_GBT:
        var left = _plus(_unit(n), s.a, -m64(alpha, dt))
        made.a = _solved(left, _plus(_unit(n), s.a, m64(1.0 - alpha, dt)), n, n)
        made.b = _solved(left, _scaled(s.b, dt), n, m)
        made.c = _turned(_solved(_turned(left, n, n), _turned(s.c, s.outputs, n), n, s.outputs), n, s.outputs)
        made.d = _plus(s.d, _times(s.c, made.b, s.outputs, n, m), alpha)
        return made^
    made.c = s.c.copy()
    if method == C2D_IMPULSE:
        for i in range(len(s.d)):  # small-loop(a system's numbers)
            if not (abs(s.d[i]) <= 1e-8):
                raise Error("ValueError: Impulse method is only applicable to strictly proper systems")
        made.a = expm64(_scaled(s.a, dt), n)
        made.b = _scaled(_times(made.a, s.b, n, n, m), dt)
        made.d = _scaled(_times(s.c, s.b, s.outputs, n, m), dt)
        return made^
    var step = _held(s, dt, method == C2D_FOH)
    made.a = step.a.copy()
    if method == C2D_ZOH:
        made.b = step.b0.copy()
        made.d = s.d.copy()
        return made^
    # the triangle hold: the late half of the input moved into the state and the output
    made.b = _plus(step.b0, _times(step.a, step.b1, n, n, m), Float64(1))
    made.d = _plus(s.d, _times(s.c, step.b1, s.outputs, n, m), Float64(1))
    return made^


def _bilinear_side(roots: List[C64], dt: Float64, alpha: Float64, mut moved: List[C64], mut lead: C64) -> Bool:
    """Each root r under s = (z - 1) / (dt (alpha z + 1 - alpha)): (1 + (1 - alpha) dt r) / (1 - alpha dt r), and `lead` the product
    of the 1 - alpha dt r. False: one of these is 0, a root at infinity."""
    lead = C64(1.0, 0.0)
    for i in range(len(roots)):  # small-loop(a system's roots)
        var late = m64(alpha, dt)
        var soon = m64(1.0 - alpha, dt)
        var below = C64(1.0 - m64(late, roots[i].re), -m64(late, roots[i].im))
        if below.re == 0.0 and below.im == 0.0:
            return False
        lead = c64_mul(lead, below)
        moved.append(c64_div(C64(1.0 + m64(soon, roots[i].re), m64(soon, roots[i].im)), below))
    return True


def _roots_moved(given: Zpk, dt: Float64, method: Int, alpha: Float64, mut made: RootForm) raises:
    """The sampled system's poles from the given ones, e^(p dt), or what the bilinear transform makes of each, and with the
    transform its zeros and gain too: the ones in `made` are the roots of the multiplied out polynomials, whose digits a dozen
    poles near 1, those of a fast sampling, use up (SciPy's are those; lane w831). In the same order."""
    if len(given.p) == 0 or len(given.p) != len(made.p):
        return
    var poles = List[C64](capacity=len(given.p))
    if method != C2D_GBT:
        for i in range(len(given.p)):  # small-loop(a system's poles)
            var wave = sx_sincos(dw(m64(given.p[i].im, dt)))
            var size = exp64(m64(given.p[i].re, dt))
            poles.append(C64(m64(size, dv(wave[1])), m64(size, dv(wave[0]))))
        roots_in_order(poles)
        made.p = poles^
        return
    var below = C64(1.0, 0.0)
    if not _bilinear_side(given.p, dt, alpha, poles, below):
        return
    roots_in_order(poles)
    made.p = poles^
    var zeros = List[C64](capacity=len(given.p))
    var above = C64(1.0, 0.0)
    if not _bilinear_side(given.z, dt, alpha, zeros, above):
        return
    var gain = m64(given.k, c64_div(above, below).re)
    for _ in range(len(given.p) - len(given.z)):  # small-loop(the zeros at infinity): dt (alpha z + 1 - alpha) each
        gain = m64(gain, dt)
        if alpha > 0.0:
            gain = m64(gain, alpha)
            zeros.append(C64((alpha - 1.0) / alpha, 0.0))
    roots_in_order(zeros)
    made.z = zeros^
    made.k = gain


def to_discrete(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """cont2discrete: arrays 0 .. 3 the system; float 0 dt, 1 alpha; words 0 the method (C2D_*), 1 alpha given."""
    var s = read_system(a, q, False, String("cont2discrete"))
    var alpha = f[1]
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
    var made = _discrete(s.states, f[0], method, alpha)
    var names: List[String] = [
        String("num"), String("den"), String("zeros"), String("poles"), String("gain"), String("A"), String("B"),
        String("C"), String("D"), String("dt"),
    ]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_C128, FN_C128, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64, FN_F64]
    var out = FnResult(names^, dtypes^)
    if s.form == 4:
        put_f64(out, 5, made.a, [made.n, made.n])
        put_f64(out, 6, made.b, [made.n, made.inputs])
        put_f64(out, 7, made.c, [made.outputs, made.n])
        put_f64(out, 8, made.d, [made.outputs, made.inputs])
    else:
        var den = List[Float64]()
        var num = states_tf(made, 0, den)
        if s.form == 2:
            put_f64(out, 0, num, [made.outputs, made.n + 1])
            put_vector(out, 1, den)
        else:
            # (without normalize's threshold of 1e-14, under which the whole numerator of a fast sampling lies)
            var roots = RootForm()
            var lead = 0
            while lead < made.n and num[lead] == 0.0:  # small-loop(the numerator's leading zeros)
                lead += 1
            roots.k = num[lead]
            roots.z = poly_roots(poly_real(num))
            roots.p = poly_roots(poly_real(den))
            _roots_moved(s.roots, f[0], method, alpha, roots)
            put_complex(out, 2, roots.z, [len(roots.z)])
            put_complex(out, 3, roots.p, [len(roots.p)])
            put_number(out, 4, roots.k)
    put_number(out, 9, f[0])
    return out^
