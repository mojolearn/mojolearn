# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.signal's SYSTEM CLASSES (lane w804, 2026-12-23; _ltisys.py): the table
"mojolearn.signal.systems.v1", one instance per column, for core/schema/functions/signal_systems.json: what StateSpace,
TransferFunction, ZerosPolesGain, lti and dlti call. A system comes as the numbers its class holds, (num, den), (zeros,
poles, gain) or (A, B, C, D), and dt, a positive number for a discrete one and None or 0 for a continuous one. A response is
the function's that already computes it (signal/lti_fn.mojo: lsim, impulse, step, freqresp, bode, or dlsim, dimpulse, dstep,
dfreqresp, dbode), called with its own request; a change of form is signal/form_cells.mojo's. No number is computed here. A
system whose arrays lie on the device is read there and its answers stay there (lane w1281; signal/system_run.mojo): what comes
home is dt, one number, which says whether the system is a discrete one and how many steps it takes, and the counts and the
status the host decides by.

THE REQUEST (descriptor): addresses 0 .. 10 the arrays num, den, zeros, poles, gain, A, B, C, D, dt, U (system_states: 0 ..
3 the system's items in their order), 11 X0 and 12 T or w as lists; ints 9 k array k's rank, 9 k + 1 .. its extents, 99 + k
its dtype, 110 and 111 the lists' counts, 112 .. the words (SY_W_*); floats 0 the step to_discrete is asked for, 1 alpha.
CARE: once per call. No state."""
from core.device_write import on_device
from core.fn_entry_kit import FN_C128, FN_F64, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_floats, fn_ints
from core.fn_words import fn_word_int
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.design_cells import StepArgs
from signal.filter_forms import matrix_shaped
from signal.form_cells import (
    FC_NORMAL, FC_PAIR, FC_TRANSFER, FH_COLS, FH_DEN, FH_GAIN, FH_NORM, FH_ROOTS, FH_STATUS, FORM_HEAD, form_transfer_words,
)
from signal.form_run import FORM_PAIRS, FORM_REALS, FORM_WORDS, FormRun, form_refused
from signal.lti_fn import (
    respond, respond_frequencies, respond_steps, respond_steps_frequencies, simulate_input, simulate_steps, to_discrete,
)
from signal.more_request import MO_ADDRESSES, MO_FLOATS, MO_INTS
from signal.system_run import SystemRoots, SystemRun, hand_over, line_given, one_number, roots_refused
from signal.system_sums import SA_LAST, SA_SERIES, system_sum

comptime SY_ABI = "mojolearn.signal.systems.v1"
comptime SY_OPERATION_COUNT = SA_LAST + 1
comptime SY_OPERATIONS = "0 system_states -;1 system_tf -;2 system_output -;3 system_impulse -;4 system_step -;5 system_freqresp -;6 system_bode -;7 system_to_tf -;8 system_to_zpk -;9 system_to_ss -;10 system_tf_to_discrete -;11 system_zpk_to_discrete -;12 system_ss_to_discrete -;13 system_series -;14 system_parallel -;15 system_scale -;16 system_offset -;17 system_negated -"
comptime SY_ADDRESSES = 13
comptime SY_INTS = 120
comptime SY_FLOATS = 4

comptime SY_STATES = 0
comptime SY_TF = 1
comptime SY_OUTPUT = 2
comptime SY_IMPULSE = 3
comptime SY_STEP = 4
comptime SY_FREQRESP = 5
comptime SY_BODE = 6
comptime SY_TO_TF = 7
comptime SY_TO_ZPK = 8
comptime SY_TO_SS = 9
comptime SY_TF_TO_DISCRETE = 10

comptime _DT = 9
comptime _U = 10
comptime _W = 112
#: words: 0 interp, 2 N given, 3 N, 4 whole (the ones lti_fn reads at the same places), 5 to_discrete's method, 6 alpha
#: given, 7 the input to_tf and to_zpk take or whether system_states is of a discrete system
comptime _W_METHOD = 5
comptime _W_ALPHA = 6
comptime _W_INPUT = 7


struct _Call(Movable):
    """A request of the table "mojolearn.signal.more.v1", whose layout lti_fn reads."""
    var a: List[Int]
    var q: List[Int]
    var f: List[Float64]
    var items: Int

    def __init__(out self):
        self.a = List[Int](length=MO_ADDRESSES, fill=0)
        self.q = List[Int](length=MO_INTS, fill=0)
        self.f = List[Float64](length=MO_FLOATS, fill=0.0)
        self.items = 0

    def lend(mut self, a: FnIntPtr, q: FnIntPtr, src: Int, dst: Int):
        """Array `src` of this table's request as array `dst` of that one's."""
        self.a[dst] = a[unsafe_offset=src]
        for k in range(9):  # small-loop(an array's rank and extents)
            self.q[9 * dst + k] = q[unsafe_offset=9 * src + k]
        self.q[54 + dst] = q[unsafe_offset=99 + src]

    def item(mut self, a: FnIntPtr, q: FnIntPtr, src: Int):
        """The system's next item."""
        self.lend(a, q, src, self.items)
        if self.a[self.items] == 0 and q[unsafe_offset=9 * src] > 0:  # (no zeros or no poles: given, and never read)
            self.a[self.items] = Int(self.q.unsafe_ptr())
        self.items += 1


def _step_of(a: FnIntPtr, q: FnIntPtr) raises -> Float64:
    """dt: 0 for a continuous system."""
    var x = fn_array(a, q, _DT, 9 * _DT, 99 + _DT)
    var count = line_given(x, String("dt"))
    if count == 0:
        return 0.0
    var step = one_number(x) if count == 1 else -1.0
    if not (step >= 0.0) or step - step != 0.0:
        raise Error("ValueError: mojolearn.signal: dt must be one positive number, or None for a continuous system")
    return step


def _lent(q: FnIntPtr) -> Bool:
    """Whether an array of the system (or the other one's, or K) lies on the device: the dtype words of the arrays 0 .. 8."""
    var words = 0
    for k in range(9):  # small-loop(the arrays before dt)
        words |= q[unsafe_offset=99 + k]
    return on_device(words)


def _call(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, discrete: Bool) raises -> _Call:
    """The request with the system's items, dt last for a discrete one, and what the responses take."""
    var made = _Call()
    if a[unsafe_offset=5] != 0:
        for k in range(5, 9):  # small-loop(A, B, C, D)
            made.item(a, q, k)
    elif a[unsafe_offset=4] != 0:
        for k in range(2, 5):  # small-loop(zeros, poles, gain)
            made.item(a, q, k)
    elif a[unsafe_offset=0] != 0:
        made.item(a, q, 0)
        made.item(a, q, 1)
    else:
        raise Error("TypeError: mojolearn.signal: no system: give num and den, or zeros, poles and gain, or A, B, C and D")
    if discrete:
        made.item(a, q, _DT)
    if a[unsafe_offset=_U] != 0:
        made.lend(a, q, _U, 5)
    for k in range(2):  # small-loop(X0, then T or w)
        made.a[6 + k] = a[unsafe_offset=11 + k]
        made.q[60 + k] = q[unsafe_offset=110 + k]
    for k in range(5):  # small-loop(the responses' words)
        made.q[70 + k] = q[unsafe_offset=_W + k]
    return made^


def _at(mut values: List[Int]) -> FnIntPtr:
    return values.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


def _responded[DEVICE: Bool, THERE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    var discrete = _step_of(a, q) > 0.0
    var call = _call(a, q, f, discrete)
    var ca = _at(call.a)
    var cq = _at(call.q)
    var made: FnResult
    if operation == SY_OUTPUT:
        if discrete and a[unsafe_offset=_U] == 0:
            raise Error("TypeError: mojolearn.signal: the output of a discrete system needs its input u")
        if not discrete and a[unsafe_offset=12] == 0:
            raise Error("TypeError: mojolearn.signal: the output of a continuous system needs its times T")
        made = simulate_steps[DEVICE, THERE](ca, cq) if discrete else simulate_input[DEVICE, THERE](ca, cq)
    elif operation == SY_IMPULSE or operation == SY_STEP:
        var kick = operation == SY_IMPULSE
        made = respond_steps[DEVICE, THERE](ca, cq, kick) if discrete else respond[DEVICE, THERE](ca, cq, kick)
    else:
        var levels = operation == SY_BODE
        if discrete:
            made = respond_steps_frequencies[DEVICE, THERE](ca, cq, levels)
        else:
            made = respond_frequencies[DEVICE, THERE](ca, cq, levels)
    _ = len(call.a) + len(call.q)  # read through the pointers above
    for k in range(len(made.fields)):  # small-loop(two or three fields)
        if made.fields[k].name == "T" or made.fields[k].name == "tout":
            made.fields[k].name = String("t")
    return made^


def _normal_tf[THERE: Bool](mut t: FormRun[THERE], pairs: Int, rows: Int, cols: Int, count: Int, plain: Int, own: Bool) raises -> FnResult:
    """num, one row for each output, a vector for one, and den: normalize's of the pairs at `pairs`, the numerators and the denominator
    behind them; `plain`: room of as many. own: numerators that a change of form made (signal/form_cells.mojo `form_normal`)."""
    var many = rows * cols
    t.run.run[FC_NORMAL](1, 40 * (many + count), StepArgs(pairs, rows, cols, pairs + 2 * many, count, plain, plain + 2 * many,
                                                          1 if own else 0))
    var head = t.head()
    form_refused(Int(head[FH_STATUS]))
    var kept = Int(head[FH_COLS])
    var shape: List[Int] = [kept]
    if rows != 1:
        shape = [rows, kept]
    var names: List[String] = [String("num"), String("den")]
    var made = FnResult(names^, List[Int](length=2, fill=FN_F64))
    t.answer(made, 0, plain, shape, FORM_REALS)
    t.answer(made, 1, plain + 2 * many, [Int(head[FH_DEN])], FORM_REALS)
    t.give(made)
    return made^


def _transfer_function[THERE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """system_tf: a transfer function as TransferFunction holds it."""
    var above = fn_array(a, q, 0, 0, 99)
    var below = fn_array(a, q, 1, 9, 100)
    var rows = 0
    var cols = 0
    matrix_shaped(above, String("num"), rows, cols)
    var count = line_given(below, String("den"))
    var words = 2 * (rows * cols + count)
    var t = FormRun[THERE](FORM_HEAD + 2 * words, max(rows * cols, count))
    t.pairs(FORM_HEAD, above)
    t.pairs(FORM_HEAD + 2 * rows * cols, below)
    _ = _step_of(a, q)
    return _normal_tf(t, FORM_HEAD, rows, cols, count, FORM_HEAD + words, False)


def _put_states[THERE: Bool](mut made: FnResult, mut s: SystemRun[THERE]) raises:
    s.t.answer(made, 0, s.at, [s.n, s.n], FORM_WORDS)
    s.t.answer(made, 1, s.at + s.n * s.n, [s.n, s.inputs], FORM_WORDS)
    s.t.answer(made, 2, s.at + s.n * (s.n + s.inputs), [s.outputs, s.n], FORM_WORDS)
    s.t.answer(made, 3, s.at + s.n * (s.n + s.inputs) + s.outputs * s.n, [s.outputs, s.inputs], FORM_WORDS)


def _zpk_fields() -> FnResult:
    var names: List[String] = [String("zeros"), String("poles"), String("gain")]
    var kinds: List[Int] = [FN_C128, FN_C128, FN_F64]
    return FnResult(names^, kinds^)


def _ss_fields(step: Bool) -> FnResult:
    var names: List[String] = [String("A"), String("B"), String("C"), String("D")]
    if step:
        names.append(String("dt"))
    var count = len(names)
    return FnResult(names^, List[Int](length=count, fill=FN_F64))


def _changed[THERE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """to_tf, to_zpk and to_ss."""
    var call = _call(a, q, f, False)
    var s = SystemRun[THERE](_at(call.a), _at(call.q), False, String("system"))
    _ = len(call.a) + len(call.q)
    if operation == SY_TO_SS:
        var made = _ss_fields(False)
        _put_states(made, s)
        s.t.give(made)
        return made^
    var which = 0
    if s.form == 4:
        which = fn_word_int(q, _W + _W_INPUT)
        if which >= s.inputs or which < -s.inputs:
            raise Error("ValueError: System does not have the input specified.")
        if which < 0:
            which += s.inputs
    if operation == SY_TO_TF:
        var cols = s.n + 1 if s.form == 4 else s.cols
        var count = s.n + 1 if s.form == 4 else s.count
        var many = s.outputs * cols + count
        var pairs = FORM_HEAD
        var plain = pairs + 2 * many
        var given = plain + 2 * many
        var made_words = given + (s.words() if s.form == 4 else 0)
        var room = made_words + many
        var t = FormRun[THERE](room + form_transfer_words(s.n, s.outputs), many)
        if s.form == 4:
            hand_over(t, given, s.t, s.at, s.words())
            t.run.run[FC_TRANSFER](1, 4 * s.n * s.n * (s.n + s.outputs),
                                   StepArgs(given, s.n, s.inputs, s.outputs, which, made_words, room, 0))
            t.run.run[FC_PAIR](many, 2 * many, StepArgs(made_words, pairs))
        else:
            hand_over(t, pairs, s.t, s.b_pairs, 2 * many)
        var made = _normal_tf(t, pairs, s.outputs, cols, count, plain, s.form != 2)
        _ = s^  # (its words are read by the copy above, which has waited)
        return made^
    var made = _zpk_fields()
    if s.form == 3:
        s.t.answer(made, 0, s.z, [s.zeros], FORM_PAIRS)
        s.t.answer(made, 1, s.p, [s.poles], FORM_PAIRS)
        s.t.answer(made, 2, s.k, List[Int](), FORM_WORDS)
        s.t.give(made)
        return made^
    if s.outputs != 1:
        raise Error("ValueError: mojolearn.signal: zeros, poles and gain are those of one output; the system has "
                    + String(s.outputs))
    var roots = SystemRoots[THERE](s, which)
    var head = roots.t.head()
    roots_refused(head)
    _ = s^  # (its words are read by the copies above, which have waited)
    roots.t.answer(made, 0, roots.z, [Int(head[FH_ROOTS])], FORM_PAIRS)
    roots.t.answer(made, 1, roots.p, [Int(head[FH_ROOTS + 1])], FORM_PAIRS)
    roots.t.answer(made, 2, FH_GAIN, List[Int](), FORM_WORDS)
    roots.t.give(made)
    return made^


def _stepped[THERE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """to_discrete: cont2discrete's answer in the system's own form."""
    if _step_of(a, q) > 0.0:
        raise Error("AttributeError: mojolearn.signal: to_discrete is of a continuous system, and this one has a dt")
    var call = _call(a, q, f, False)
    call.q[70] = fn_word_int(q, _W + _W_METHOD)
    call.q[71] = fn_word_int(q, _W + _W_ALPHA)
    call.f[0] = f[unsafe_offset=0]
    call.f[1] = f[unsafe_offset=1]
    var numbers: FnF64Ptr = call.f.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var made = to_discrete[THERE](_at(call.a), _at(call.q), numbers)
    _ = len(call.a) + len(call.q) + len(call.f)
    for k in range(len(made.fields)):  # small-loop(the form's fields)
        if made.fields[k].name == "num" and made.fields[k].rows == 1:  # one output: a vector, as the class holds it
            made.fields[k].rank = 1
            made.fields[k].rows = made.fields[k].cols
            made.fields[k].cols = 0
    return made^


def _run[DEVICE: Bool, THERE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """THERE: an array of the system lies on the device (`_lent`)."""
    if operation >= SY_OUTPUT and operation <= SY_BODE:
        return _responded[DEVICE, THERE](operation, a, q, f)
    if operation >= SY_TO_TF and operation <= SY_TO_SS:
        return _changed[THERE](operation, a, q, f)
    if operation >= SA_SERIES:
        return system_sum[THERE](operation, a, q)
    if operation >= SY_TF_TO_DISCRETE:
        return _stepped[THERE](a, q, f)
    if operation == SY_TF:
        return _transfer_function[THERE](a, q)
    # system_states: lti's and dlti's items, two, three or four of them
    var call = _Call()
    for k in range(4):  # small-loop(the items)
        if a[unsafe_offset=k] != 0:
            if call.items != k:
                raise Error("ValueError: mojolearn.signal: the system's items must be given in their order")
            call.item(a, q, k)
    var s = SystemRun[THERE](_at(call.a), _at(call.q), False, String("lti"))
    _ = len(call.a) + len(call.q)
    var made = _ss_fields(True)
    _put_states(made, s)
    var step = _step_of(a, q)
    if fn_word_int(q, _W + _W_INPUT) == 0:
        step = 0.0
    elif step == 0.0:
        step = 1.0  # (SciPy's dt=True: a step that is not named)
    s.t.number(FH_NORM, step)  # (a word of the head that the form is done with)
    s.t.answer(made, 4, FH_NORM, List[Int](), FORM_WORDS)
    s.t.give(made)
    return made^


def signal_systems_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.signal.systems.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SY_ADDRESSES or np != SY_INTS or nf != SY_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.signal systems entry: the request layout differs")
        if operation < 0 or operation >= SY_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.signal systems entry: unknown operation " + String(operation))
        var fields: FnResult
        if _lent(fn_ints(pp)):
            comptime if DEVICE:
                fields = _run[DEVICE, True](operation, fn_ints(aa), fn_ints(pp), fn_floats(ff))
            else:
                raise Error("RuntimeError: mojolearn.signal systems entry: a device array in the CPU library")
        else:
            fields = _run[DEVICE, False](operation, fn_ints(aa), fn_ints(pp), fn_floats(ff))
        fn_ints(result)[unsafe_offset=0] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
