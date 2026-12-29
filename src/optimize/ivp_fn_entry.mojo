# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""integrate.solve_ivp behind the C interface (lane w741; scipy/integrate/_ivp/ivp.py `solve_ivp`): operation 13 of the
optimize family's function entry, whose program form and family table it uses (the integrations are the table's
operation 6: optimize/ivp_body.mojo on both columns); and integrate.odeint, operation 15 (`odeint_run`), LSODA.

THE FUNCTION f(t, y, *args) and the events are UserObjectives, minimize's own form of a caller's function (a saved
mojolearn.ops program: optimize/fn_shared.mojo `opt_objective_plan`), never a Python callable: the first input holds t
(one value), the second y (n values), the others args' numbers in order; f's program answers dy/dt (n values), the
events' one value an event, all of them in one program, with scipy's attributes `terminal` and `direction` as
arguments of the call. The Jacobian of BDF and Radau is f's program differentiated, or jac: one more program, which
answers the n x n matrix a row a component of f, or that matrix itself.

A BATCH: y0 (B, n) integrates B initial states at once, one device thread or host task slice a state, each with its own
steps. At t_eval, what a state does not reach is NaN; without it, t and y are lists of one array a state.

THE REQUEST (optimize/optimize_fn_entry.mojo's layout; this function's own words):
  arrays 0  y0; 1 t_span; 2 t_eval; 3 args; 4 terminal; 5 direction (float32, float64, float64, float32, float64 twice)
  ints  72  f's UserObjective handle; 73 the events' (0: none); 79 the method; 76 first_step given;
        77 rtol's form (0 a number, 1 an array), 78 atol's; 80, 81 the arrays' lengths (addresses 8, 9);
        75 jac's form (IVJ_*), 74 its UserObjective handle; 82, 83 the matrix's length and columns (address 10)
  floats 0  first_step; 1 max_step; 2 rtol; 3 atol
  ints  56, 59  the dtype words of y0 and args, which a session may lend on the device (lane w922a)
Python-free, no state. Once per call: one copy of the programs' plans; the records are taken when a state's is full.

ON A GPU (lane w922a; optimize/ivp_lent.mojo) the workspace, the ints and the states at t_eval stay on the device between two
full records of a call. Of a call that was lent an array, y and interpolants stay there. t, ts and the counts are host numbers
in every call: the clock gives the times back in float64. So are the events' arrays, one an event and as long as its count, and
a batch's own steps, a list with an array a state: those are put in the states' order on the device and come home once."""
from checks.numerics import _nd_inf, _nd_nan
from core.device_lent import LENT_INFINITE, LENT_NAN, device_view, lent_marks, publish_words
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import _opt_ctx, _up, _up_i32
from optimize.ivp_lent import IvpHeld, ivp_gather_launch
from optimize.lent_parts import I_DTYPE
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_fill, f5_flags, f5_singles, f5_words32, f5_count, f5_field, f5_floats, f5_ints, f5_text_field, f5_addr, f5_mint, f5_shape_text,
)
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_array import result_notices_append, ResultNesting
from core.result_store import ResultArray
from optimize.fn_shared import opt_shape, opt_objective_plan, opt_put
from optimize.ivp_body import ivp_ints, ivp_record_words, ivp_words
from core.rk_tableau import rk23_words, dop853_words  # lane w883: the tableaus' one home
from optimize.lsoda_body import LSODA_NOTES, ivs_implicit
from optimize.dense_steps import ds_words
from optimize.lsoda_table import ADAMS_ORDERS, BDF_ORDERS, LsodaOptions, lsoda_words, vode_option_words
from optimize.words import (
    OPT_OP_IVP, IV_N, IV_NT, IV_NE, IV_COUNT, IV_METHOD, IV_FLOATS, IV_PB, IV_FUN, IV_EVENTS, IV_ARGS, IV_TIMES,
    IV_SIGNS, IV_LIMITS, IV_NARGS, IV_FUN_SLOTS, IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM, IV_RESUME, IV_LEN,
    IN_STATE, IN_FAIL, IN_STEPS, IN_HITS, IN_TIMES, IN_NFEV, IN_NJEV, IN_NLU, IVP_FINISHED, IVP_EVENT, IVP_FULL,
    IV_JAC_FORM, IV_JAC, IV_JAC_SLOTS, IVJ_EXACT, IVJ_PROGRAM, IVJ_CONSTANT, opt_range, IVJ_COLUMNS, IV_NOTES,
    IVP_METHOD_LSODA, LSODA_NO_SCALE, LSODA_EXCESS, IV_DENSE, IV_JAC_ARGS, IV_JAC_NARGS, IVP_METHOD_VODE, IV_CONTROL,
    IV_STOP_ROW,
)
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RK23, PK_METHOD_DOP853, PK_METHOD_RADAU
from pkpd.ode_bodies import PK_ODE_TOO_SMALL, ode_implicit
from usermodel.arith import int_word, word_int
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_D, UH_INST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_OP, UI_WORDS, UO_MATMUL, uh_in_size,
    uh_in_slot, um_is_binary,
)

comptime OPTIMIZE_FN_SOLVE_IVP = 13
comptime OPTIMIZE_FN_ODEINT = 15  # scipy's older name for the same integrations (`odeint_run`)

comptime _WHERE = "mojolearn.integrate.solve_ivp"
comptime _I_FUN = 72
comptime _I_EVENTS = 73
comptime _I_JAC = 74
comptime _I_JAC_FORM = 75  # IVJ_* (optimize/words.mojo), as the schema's forms write it
comptime _I_FIRST_GIVEN = 76
comptime _I_RTOL = 77
comptime _I_ATOL = 78
comptime _I_METHOD = 79
comptime _I_RTOL_COUNT = 80
comptime _I_ATOL_COUNT = 81
comptime _I_JAC_COUNT = 82
comptime _I_JAC_COLS = 83
comptime _I_RTOL_NONE = 82  # odeint's own four
comptime _I_ATOL_NONE = 83
comptime _I_FULL_OUTPUT = 84
comptime _I_TFIRST = 85
comptime _I_DENSE = 85  # solve_ivp's dense_output (lane w813)
comptime _I_KEPT = 84   # solve_ivp's kept output is asked (lane w1100; the schema's "kept_output"; odeint's full_output word)
comptime _KEPT_FIELD = "steps_kept"
comptime _I_ADJOINT = 71  # solve_ivp's adjoint (the schema's spellings: 0 None, 1 'discrete', 2 'continuous')
comptime _ADJOINT_CONTINUOUS = 2
comptime _I_MOST_STEPS = 73  # and mxstep, mxordn and mxords, where solve_ivp's request has its events' handle, whether
comptime _I_ADAMS_ORDER = 76  # first_step is given, and the method
comptime _I_BDF_ORDER = 79
comptime _A_RTOL = 8
comptime _A_ATOL = 9
comptime _A_JAC = 10
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3
comptime _F_LBAND = 4     # LSODA's: the band's two sides (-1: None), then the shortest step (solve_ivp: -1: None)
comptime _F_MIN_STEP = 6
comptime _F_COL_DERIV = 7  # odeint's

#: The steps one launch takes a state: it bounds a launch's time, and the record a stepwise answer keeps between two of
#: them (512 rows of 1 + n words). Where a launch ends changes no word of the answer.
comptime _STEPS = 512
#: The event rows a state's record holds beside one step's worst case; a state with more is taken up again.
comptime _ROOM = 16
#: scipy's smallest rtol, 100 EPS, for float32
comptime _RTOL_MIN = Float32(1.1920928955078125e-05)
#: the smallest normal float32: a step given smaller is taken as that
comptime _TINY = Float32(1.1754943508222875e-38)



def _program(handle: Int, name: String, n: Int, nargs: Int, where: String, t_last: Bool,
             numbers: String = "args") raises -> List[Float32]:
    """The plan of f or of the events, its inputs t (1 value), y (n) and args (nargs); `t_last`: the program takes y
    before t (odeint's order), and the plan returned t before y."""
    var plan = opt_objective_plan(handle, where, name + " must be a mojolearn.optimize.UserObjective")
    var t_at = 1 if t_last else 0
    if um_plan_header(plan, UH_NIN) < 2 or um_plan_header(plan, uh_in_size(t_at)) != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + ("y as its first input, t (one value)"
                    if t_last else "t (one value) as its first input, y") + " as its second and args as the others")
    if um_plan_header(plan, uh_in_size(1 - t_at)) != n:
        raise Error("ValueError: " + where + ": y0 holds " + String(n) + " values; the " + ("first" if t_last
                    else "second") + " input of the program of " + name + ", y, holds "
                    + String(um_plan_header(plan, uh_in_size(1 - t_at))))
    var rest = um_plan_header(plan, UH_D) - 1 - n
    if rest != nargs:
        raise Error("ValueError: " + where + ": " + numbers + " holds " + String(nargs) + " numbers; the program of " + name
                    + " takes " + String(rest) + " after t and y")
    if t_last:
        _time_first(plan, n)
    return plan^


def _moved(word: Float32, n: Int) -> Float32:
    """A reference word of a plan whose first n + 1 scratch words are (y, t), in the plan where they are (t, y)."""
    var r = word_int(word)
    if r < 0 or r > n:
        return word
    return int_word(0 if r == n else r + 1)


def _time_first(mut plan: List[Float32], n: Int):
    """The plan of a program of (y, t, ..) as one of (t, y, ..): the inputs hold the first scratch words in their order
    (usermodel/lower.mojo), and a reference is a value's first word, so y's words 0 .. n - 1 become 1 .. n and t's word n
    becomes 0. Once per call; the steps run the plan as any other."""
    var at = um_plan_header(plan, UH_INST)
    for s in range(um_plan_header(plan, UH_NINST)):  # the program's instructions (admission, once per call)
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        plan[w + UI_A] = _moved(plan[w + UI_A], n)  # (an instruction never writes an input)
        if um_is_binary(op) or op == UO_MATMUL:
            plan[w + UI_B] = _moved(plan[w + UI_B], n)
    plan[UH_OUT] = _moved(plan[UH_OUT], n)
    plan[uh_in_size(0)] = int_word(1)
    plan[uh_in_slot(0)] = int_word(0)
    plan[uh_in_size(1)] = int_word(n)
    plan[uh_in_slot(1)] = int_word(1)


def _tolerance(a: F5IntPtr, form: Int, address: Int, count: Int, value: Float64, n: Int, wrong: String,
               mut dst: List[Float32]) raises:
    """One tolerance as n words: a number for every component, or one a component."""
    if form == 0:
        for _ in range(n):  # admission: the components
            dst.append(Float32(value))
        return
    if count != n:
        raise Error(wrong)
    var src = f5_floats(a[unsafe_offset=address])
    for i in range(n):  # admission: the components
        dst.append(Float32(src[unsafe_offset=i]))


def _attribute(a: F5IntPtr, q: F5IntPtr, slot: Int, ne: Int, name: String) raises -> List[Float64]:
    """An event attribute as one value an event: absent (0), one for every event, or one each."""
    var v = List[Float64](length=ne, fill=Float64(0))
    if a[unsafe_offset=slot] == 0:
        return v^
    var shape = opt_shape(q, slot)
    if len(shape) > 1 or (len(shape) == 1 and shape[0] != ne):
        raise Error("ValueError: " + String(_WHERE) + ": " + name + " must be one value, or one for each of the "
                    + String(ne) + " events, got shape " + f5_shape_text(shape))
    var src = f5_floats(a[unsafe_offset=slot])
    for e in range(ne):  # small-loop(the events)
        v[e] = src[unsafe_offset=e] if len(shape) == 1 else src[unsafe_offset=0]
    return v^


def _limits(terminal: List[Float64]) raises -> List[Float32]:
    """scipy's `prepare_events`: the count at which each event ends the integration, 0 for never."""
    var limits = List[Float32](capacity=len(terminal))
    for e in range(len(terminal)):  # small-loop(the events)
        var v = terminal[e]
        if not (v >= Float64(0)) or v > Float64(2147483647) or Float64(Int(v)) != v:
            raise Error("ValueError: The `terminal` attribute of each event must be a boolean or positive integer.")
        limits.append(int_word(Int(v)))
    return limits^


def _times(a: F5IntPtr, q: F5IntPtr, t0: Float64, tf: Float64) raises -> List[Float32]:
    """t_eval as float32 times since t0 (scipy's checks, in its words)."""
    var shape = opt_shape(q, 2)
    if len(shape) != 1:
        raise Error("ValueError: `t_eval` must be 1-dimensional.")
    var src = f5_floats(a[unsafe_offset=2])
    var low = min(t0, tf)
    var high = max(t0, tf)
    var times = List[Float32](capacity=shape[0])
    for k in range(shape[0]):  # admission: the times
        if not (src[unsafe_offset=k] >= low and src[unsafe_offset=k] <= high):
            raise Error("ValueError: Values in `t_eval` are not within `t_span`.")
        times.append(Float32(abs(src[unsafe_offset=k] - t0)))
    for k in range(1, shape[0]):  # admission: the times' order
        if (tf > t0 and src[unsafe_offset=k] <= src[unsafe_offset=k - 1]) or (tf < t0 and src[unsafe_offset=k] >= src[unsafe_offset=k - 1]):
            raise Error("ValueError: Values in `t_eval` are not properly sorted.")
    return times^


struct _Clock(Copyable, Movable):
    """The solver's time back to the caller's: t0 +- the time since t0, tf at the end."""

    var t0: Float64
    var tf: Float64
    var span: Float32

    def __init__(out self, t0: Float64, tf: Float64):
        self.t0 = t0
        self.tf = tf
        self.span = Float32(abs(tf - t0))

    @always_inline
    def at(self, tl: Float32) -> Float64:
        if tl == self.span:
            return self.tf
        return self.t0 + Float64(tl) if self.tf >= self.t0 else self.t0 - Float64(tl)


struct _Records(Movable):
    """The rows taken so far: the steps' times and states of a stepwise answer, and the events, in the order they were
    taken, each with the initial state it is of."""

    var step_state: List[Int]
    var step_t: List[Float64]
    var step_y: List[Float32]
    var dense: List[Float32]
    var state: List[Int]
    var event: List[Int]
    var event_t: List[Float64]
    var event_y: List[Float32]

    def __init__(out self):
        self.step_state = List[Int]()
        self.step_t = List[Float64]()
        self.step_y = List[Float32]()
        self.dense = List[Float32]()
        self.state = List[Int]()
        self.event = List[Int]()
        self.event_t = List[Float64]()
        self.event_y = List[Float32]()

    def take(mut self, rec: List[Float32], at: Int, steps_at: Int, steps: Int, hits: Int, n: Int, state: Int,
             clock: _Clock, dense: Int):
        """One state's record, its first word rec[at]: `steps` step rows, each with its interpolant's `dense` words, and
        `hits` event rows after `steps_at` words."""
        var words = Span(rec)
        for r in range(steps):  # driver-loop: over the recorded steps
            var row = at + r * (1 + n + dense)
            self.step_state.append(state)
            self.step_t.append(clock.at(rec[row]))
            self.step_y.extend(words[row + 1 : row + 1 + n])
            self.dense.extend(words[row + 1 + n : row + 1 + n + dense])
        for r in range(hits):  # driver-loop: over the recorded events
            var row = at + steps_at + r * (2 + n)
            self.state.append(state)
            self.event.append(word_int(rec[row]))
            self.event_t.append(clock.at(rec[row + 1]))
            self.event_y.extend(words[row + 2 : row + 2 + n])


def _message(state: Int, fail: Int) -> String:
    if state == IVP_FINISHED:
        return "The solver successfully reached the end of the integration interval."
    if state == IVP_EVENT:
        return "A termination event occurred."
    if fail == PK_ODE_TOO_SMALL:
        return "Required step size is less than spacing between numbers."
    if fail == LSODA_NO_SCALE:
        return "atol is 0 and a component of the state is 0: its error has no scale."
    if fail == LSODA_EXCESS:
        return "The next time was not reached in mxstep steps."
    return "The solution is no longer finite."


def _event_fields(rec: _Records, ne: Int, B: Int, is_batch: Bool, n: Int, mut fields: List[ResultArray],
                  mut nesting: ResultNesting) raises:
    """scipy's t_events and y_events: a list with one array an event. A batch's arrays hold a row a state, as long as
    the longest, NaN past a state's own events."""
    var count = len(rec.event)
    var seen = List[Int](length=ne * B, fill=0)
    for r in range(count):  # driver-loop: over the recorded events
        seen[rec.event[r] * B + rec.state[r]] += 1
    var gap = _nd_nan()
    var base = len(fields)  # the events' times, one field each, then their states
    var width = List[Int]()
    var t_at = List[Int](capacity=ne)
    var y_at = List[Int](capacity=ne)
    for e in range(ne):  # small-loop(the events)
        var most = 0
        for b in range(B):  # driver-loop: over the states
            most = max(most, seen[e * B + b])
        width.append(most)
        var shape = List[Int]()
        if is_batch:
            shape.append(B)
        shape.append(most)
        fields.append(f5_field("t_events." + String(e), MEMBER_F64, shape, False))
        t_at.append(f5_addr(fields[base + e]))
        var tp = f5_floats(t_at[e])
        for k in range(B * most):  # PACK: the rows a state may not fill
            tp[unsafe_offset=k] = Float64(gap)
    for e in range(ne):  # small-loop(the events)
        var shape = List[Int]()
        if is_batch:
            shape.append(B)
        shape.append(width[e])
        shape.append(n)
        fields.append(f5_field("y_events." + String(e), MEMBER_F32, shape, False))
        y_at.append(f5_addr(fields[base + ne + e]))
        var yp = f5_singles(y_at[e])
        for k in range(B * width[e] * n):  # PACK: their states
            yp[unsafe_offset=k] = gap
    for k in range(ne * B):  # driver-loop: over the events and states
        seen[k] = 0
    for r in range(count):  # driver-loop: over the recorded events
        var e = rec.event[r]
        var at = rec.state[r] * width[e] + seen[e * B + rec.state[r]]
        seen[e * B + rec.state[r]] += 1
        f5_floats(t_at[e])[unsafe_offset=at] = rec.event_t[r]
        var yp = f5_singles(y_at[e])
        for i in range(n):  # PACK: one event's state
            yp[unsafe_offset=at * n + i] = rec.event_y[r * n + i]
    nesting.as_list("t_events", ne)
    nesting.as_list("y_events", ne)


def _state_field(states: List[Float32], reached: List[Int], shape: List[Int], B: Int, n: Int, m: Int,
                 stored: Int) raises -> ResultArray:
    """scipy's y, (n, m) or (B, n, m): `states` holds `stored` rows of n words a state, the first reached[b] of them
    written; the others are NaN."""
    var field = f5_field("y", MEMBER_F32, shape, False)
    var dst = f5_addr(field)
    var gap = _nd_nan()

    def pack(b: Int) {imm states, imm reached, imm dst, imm n, imm m, imm stored, imm gap}:
        var y = f5_singles(dst).unsafe_offset(b * n * m)
        for i in range(n):  # PACK: a row a component
            for k in range(m):  # PACK: the times, NaN where the state never came
                y[unsafe_offset=i * m + k] = states[(b * stored + k) * n + i] if k < reached[b] else gap

    host_parallelize(pack, B, B * n * m)
    return field^


def _step_lists(first: List[Int], B: Int, n: Int, mut fields: List[ResultArray], mut t_at: List[Int],
                mut y_at: List[Int]) raises:
    """The fields of t and y of a batch at the solver's own steps, an array a state, and their addresses: state b takes
    the steps first[b] .. first[b + 1] - 1 of every state's."""
    for b in range(B):  # driver-loop: over the states
        fields.append(f5_field("t." + String(b), MEMBER_F64, List[Int](length=1, fill=first[b + 1] - first[b]), False))
        t_at.append(f5_addr(fields[len(fields) - 1]))
    for b in range(B):  # driver-loop: over the states
        var shape: List[Int] = [n, first[b + 1] - first[b]]
        fields.append(f5_field("y." + String(b), MEMBER_F32, shape, False))
        y_at.append(f5_addr(fields[len(fields) - 1]))


def _step_fields_there(mut held: IvpHeld, clock: _Clock, y0: Int, y0_there: Bool, B: Int, n: Int,
                       mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
    """`_step_fields` in a GPU library: the recorded rows are the device's, which put them in the states' order
    (optimize/ivp_lent.mojo `batch_home`); the host copies each state's words into its array and gives its times back in
    float64."""
    var counts = held.batch_counts(B)
    var first = List[Int](capacity=B + 1)
    first.append(0)
    for b in range(B):  # driver-loop: over the states
        first.append(first[b] + counts[b])
    var rows = first[B]
    var y = List[Float32](unsafe_uninit_length=max(rows * n, 1))  # both written whole by `batch_home` (but each start's time)
    var times = List[Float32](unsafe_uninit_length=max(rows, 1))
    held.batch_home(y0, y0_there, B, n, first, y, times)
    var t_at = List[Int](capacity=B)
    var y_at = List[Int](capacity=B)
    _step_lists(first, B, n, fields, t_at, y_at)

    def pack(b: Int) {imm y, imm times, imm first, imm clock, imm t_at, imm y_at, imm n}:
        var t = f5_floats(t_at[b])
        var dst = f5_singles(y_at[b])
        var m = first[b + 1] - first[b]
        t[unsafe_offset=0] = clock.t0
        for k in range(1, m):  # PACK: one state's times
            t[unsafe_offset=k] = clock.at(times[first[b] + k])
        for k in range(n * m):  # PACK: its states, in y's order already
            dst[unsafe_offset=k] = y[first[b] * n + k]

    host_parallelize(pack, B, rows * (1 + n))
    nesting.as_list("t", B)
    nesting.as_list("y", B)


def _step_fields(rec: _Records, B: Int, n: Int, mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
    """t and y of a batch at the solver's own steps, a CPU library's: a list each, with one array a state, (m_b,) and
    (n, m_b), since every state takes its own steps. The recorded rows stand in the order of the launches: they are sorted by state (a
    counting sort, which keeps a state's order), then each state's arrays are written by one host task."""
    var rows = len(rec.step_t)
    var first = List[Int](length=B + 1, fill=0)  # where each state's rows begin in `order`
    for r in range(rows):  # driver-loop: over the recorded steps
        first[rec.step_state[r] + 1] += 1
    for b in range(B):  # driver-loop: over the states
        first[b + 1] += first[b]
    var order = List[Int](length=rows, fill=0)
    var put = first.copy()
    for r in range(rows):  # driver-loop: over the recorded steps
        var b = rec.step_state[r]
        order[put[b]] = r
        put[b] += 1
    var t_at = List[Int](capacity=B)
    var y_at = List[Int](capacity=B)
    _step_lists(first, B, n, fields, t_at, y_at)

    def pack(b: Int) {imm rec, imm first, imm order, imm t_at, imm y_at, imm n}:
        var t = f5_floats(t_at[b])
        var y = f5_singles(y_at[b])
        var m = first[b + 1] - first[b]
        for k in range(m):  # PACK: one state's steps
            var r = order[first[b] + k]
            t[unsafe_offset=k] = rec.step_t[r]
            for i in range(n):  # PACK: a row a component
                y[unsafe_offset=i * m + k] = rec.step_y[r * n + i]

    host_parallelize(pack, B, rows * (1 + n))
    nesting.as_list("t", B)
    nesting.as_list("y", B)


def solve_ivp_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `solve_ivp`."""
    var notices = List[String]()
    var own = LsodaOptions()
    var given = String("")  # of the options that only LSODA reads
    _band(f, own, "lband", "uband", String(_WHERE), given)
    if f[unsafe_offset=_F_MIN_STEP] >= 0.0:
        own.min_step = f[unsafe_offset=_F_MIN_STEP]
        given += ("" if given.byte_length() == 0 else ", ") + "`min_step`"
    elif f[unsafe_offset=_F_MIN_STEP] != -1.0:
        raise Error("ValueError: " + String(_WHERE) + ": min_step must be a number of at least 0, or None")
    if q[unsafe_offset=_I_DENSE] != 0 and a[unsafe_offset=0] != 0 and len(opt_shape(q, 0)) != 1:
        raise Error("ValueError: " + String(_WHERE) + ": dense_output takes one initial state, y0 of shape (n,)")
    var held = IvpHeld(ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3) != 0)
    # lane w1100 (audit w1100a): THE KEPT OUTPUT (core/function_call.mojo FUNCTION_KEEPS_OUTPUT; the schema's "kept_output").
    # A Session's recording node whose input requires a gradient writes 1 into this int; the derivative of a 'Radau' step
    # reads the step's stages off its interpolant (autograd/rules_implicit_ivp.mojo), so such a call of one state keeps its
    # steps' rows as dense_output=True does and answers them under the kept field's name, with no `ts` (the rows' own heads
    # hold the times). No other caller sets the int: one compare for every other call, and nothing more is kept or made.
    # Under adjoint='continuous', and beside events, no rule reads a step (audit w1100b): none is kept
    var keeps = (q[unsafe_offset=_I_KEPT] != 0 and q[unsafe_offset=_I_DENSE] == 0
                 and q[unsafe_offset=_I_ADJOINT] != _ADJOINT_CONTINUOUS and q[unsafe_offset=_I_EVENTS] == 0
                 and q[unsafe_offset=_I_METHOD] == PK_METHOD_RADAU and a[unsafe_offset=0] != 0 and len(opt_shape(q, 0)) == 1)
    var fields = _ivp_fields(a, q, f, table, String(_WHERE), "fun", False, own, given, notices,
                             q[unsafe_offset=_I_DENSE] != 0 or keeps, held)
    if keeps:
        var at = 0
        while at < len(fields):  # small-loop(the answer's ten or so fields, once per such call)
            if fields[at].name == "ts":
                _ = fields.pop(at)
                continue
            if fields[at].name == "interpolants":
                fields[at].name = String(_KEPT_FIELD)
            at += 1
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _band(f: F5FloatPtr, mut own: LsodaOptions, lower: String, upper: String, where: String, mut given: String) raises:
    """The Jacobian's band: J[i, j] is 0 unless j - upper <= i <= j + lower. Where one side is given the other is 0, as
    scipy has it. -1: None. `given` takes the names of the sides that are."""
    var names: List[String] = [lower, upper]
    var sides = List[Int]()
    for k in range(2):  # small-loop(the band's two sides)
        var v = f[unsafe_offset=_F_LBAND + k]
        if v != -1.0:
            if not (v >= 0.0) or v > 16777216.0 or Float64(Int(v)) != v:
                raise Error("ValueError: " + where + ": " + names[k] + " must be a whole number of at least 0, or None")
            given += ("" if given.byte_length() == 0 else ", ") + "`" + names[k] + "`"
        sides.append(Int(v))
    if sides[0] < 0 and sides[1] < 0:
        return
    own.lower = max(sides[0], 0)
    own.upper = max(sides[1], 0)


struct IvpPlan(Movable):
    """A call's integration, admitted and laid out: the ints and the float block of the family table's operation 6, the
    states' count and extents, and the words one state's workspace, ints and record take."""

    var p: List[Int]
    var c: List[Float32]
    var clock: _Clock
    var B: Int
    var n: Int
    var ne: Int
    var is_batch: Bool
    var words: Int
    var ints: Int
    var row: Int
    # lane w922a: y0 and args that lie on the device. The words of such args are no words of `c`: their place is behind it
    var y0_there: Bool
    var args_there: Int  # their device address (0: `c` holds them)
    var own_jac_args: Bool

    def lay(mut self):
        """The float block's length, and the place of args that lie on the device: after every word the host has made."""
        self.p[IV_FLOATS] = len(self.c)
        if self.args_there == 0:
            return
        self.p[IV_ARGS] = len(self.c)
        if not self.own_jac_args:
            self.p[IV_JAC_ARGS] = len(self.c)
        self.p[IV_FLOATS] = len(self.c) + self.p[IV_NARGS]

    def lend(mut self, held: Int, ints_at: Int):
        """The operation's lent words (words.mojo OW_LENT): bits `held` of what the caller holds on the device, and what
        the call was lent; `ints_at`: OW_STATE_INTS."""
        var there = self.args_there != 0
        var first = self.p[IV_ARGS] if there else 0
        var count = self.p[IV_NARGS] if there else 0
        self.p.resize(IV_LEN, 0)
        self.p.append(held | (1 if self.y0_there else 0))
        self.p.append(first)
        self.p.append(self.args_there)
        self.p.append(count)
        self.p.append(0)
        self.p.append(ints_at)
        self.p.append(0)

    def __init__(out self, var p: List[Int], var c: List[Float32], clock: _Clock, B: Int, is_batch: Bool, y0_there: Bool,
                 args_there: Int, own_jac_args: Bool):
        self.y0_there = y0_there
        self.args_there = args_there
        self.own_jac_args = own_jac_args
        self.n = p[IV_N]
        self.ne = p[IV_NE]
        self.words = ivp_words(p[IV_METHOD], self.n, self.ne, p[IV_FUN_SLOTS], p[IV_JAC_SLOTS], p[IV_EVENT_SLOTS])
        self.ints = ivp_ints(p[IV_METHOD], self.n, self.ne)
        self.row = ivp_record_words(self.n, self.ne, p[IV_RECORD] != 0, p[IV_STEPS], p[IV_ROOM], p[IV_DENSE])
        self.p = p^
        self.c = c^
        self.clock = clock.copy()
        self.B = B
        self.is_batch = is_batch


#: `ivp_plan`'s `lent`: y0 lies on the device; args do
comptime IVP_LENT_Y0 = 1
comptime IVP_LENT_ARGS = 2


def ivp_lent_bits(q: F5IntPtr, y0: Int, args: Int) -> Int:
    """The bits IVP_LENT_* of a request whose ints `y0` and `args` are those arrays' dtype words."""
    return (IVP_LENT_Y0 if on_device(q[unsafe_offset=y0]) else 0) | (IVP_LENT_ARGS if on_device(q[unsafe_offset=args]) else 0)


def _finite(address: Int, count: Int, there: Bool) raises -> Bool:
    """Whether y0's `count` words are finite: the host's scan, or one launch over words on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            return (lent_marks(_opt_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    return host_all_finite_f32(f5_singles(address), count)


def ivp_plan(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, fun_name: String, t_last: Bool, own: LsodaOptions,
             own_given: String, mut notices: List[String], lent: Int = 0) raises -> IvpPlan:
    """The call read, in scipy's order of refusals (t_span, t_eval, then the solver's own checks of y0, max_step,
    the tolerances and first_step), then the programs, which take t before y, or after it with `t_last`. `own`: what
    only LSODA reads, `own_given` the names of what the caller gave of it. `lent`: IVP_LENT_*, the arrays on the device."""
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var span_shape = opt_shape(q, 1)
    if len(span_shape) != 1 or span_shape[0] != 2:
        raise Error("ValueError: " + where + ": t_span must hold two times, (t0, tf), got shape "
                    + f5_shape_text(span_shape))
    var span = f5_floats(a[unsafe_offset=1])
    var clock = _Clock(span[unsafe_offset=0], span[unsafe_offset=1])
    if not (clock.span < _nd_inf()) or not (abs(Float32(clock.t0)) < _nd_inf()):
        raise Error("ValueError: " + where + ": the times of t_span must be finite float32 numbers")
    var times = List[Float32]()
    if a[unsafe_offset=2] != 0:
        times = _times(a, q, clock.t0, clock.tf)
    var y_shape = opt_shape(q, 0)
    if len(y_shape) != 1 and len(y_shape) != 2:
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var is_batch = len(y_shape) == 2
    var B = y_shape[0] if is_batch else 1
    var n = y_shape[len(y_shape) - 1]
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    if not _finite(a[unsafe_offset=0], B * n, lent & IVP_LENT_Y0 != 0):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    var method = q[unsafe_offset=_I_METHOD]
    var max_step = f[unsafe_offset=_F_MAX]
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    var tol = List[Float32](capacity=2 * n)
    _tolerance(a, q[unsafe_offset=_I_RTOL], _A_RTOL, q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n, "ValueError: " + where + ": rtol must be a "
               + "number or hold one for each of the " + String(n) + " components of y0", tol)
    var jac_form = q[unsafe_offset=_I_JAC_FORM]
    var multistep = method == IVP_METHOD_LSODA or method == IVP_METHOD_VODE
    var banded = multistep and own.lower >= 0
    if banded and (own.lower >= n or own.upper >= n):  # ODEPACK's own refusal
        raise Error("ValueError: " + where + ": the Jacobian's band must be narrower than the " + String(n)
                    + " components of y0, got " + String(own.lower) + " diagonals below the main one and "
                    + String(own.upper) + " above")
    var idle = String("")  # scipy's `warn_extraneous`
    if jac_form != IVJ_EXACT and not ivs_implicit(method):
        jac_form = IVJ_EXACT
        idle = "`jac`"
    if own_given.byte_length() > 0 and not multistep:
        idle += ("" if idle.byte_length() == 0 else ", ") + own_given
    if idle.byte_length() > 0:
        notices.append("The following arguments have no effect for a chosen solver: " + idle + ".")
    var raised = False
    for i in range(n):  # admission: rtol's floor
        if not (tol[i] >= _RTOL_MIN):
            raised = True
            tol[i] = _RTOL_MIN
    if raised:
        notices.append("At least one element of `rtol` is too small. Setting `rtol = np.maximum(rtol, "
                       + "1.1920928955078125e-05)`.")
    if ode_implicit(method):
        for i in range(1, n):  # admission: one Newton tolerance needs one rtol
            if tol[i] != tol[0]:
                raise Error("ValueError: " + where + ": method='" + ("BDF" if method == PK_METHOD_BDF else "Radau")
                            + "' takes one rtol for every component (atol may hold one each)")
    _tolerance(a, q[unsafe_offset=_I_ATOL], _A_ATOL, q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n, "ValueError: `atol` has wrong shape.", tol)
    for i in range(n, 2 * n):  # admission: atol
        if not (tol[i] >= Float32(0)):
            raise Error("ValueError: `atol` must be positive.")
    var first_step = Float64(0)
    if q[unsafe_offset=_I_FIRST_GIVEN] != 0:
        first_step = f[unsafe_offset=_F_FIRST]
        if not (first_step > Float64(0)):
            raise Error("ValueError: `first_step` must be positive.")
        if first_step > abs(clock.tf - clock.t0):
            raise Error("ValueError: `first_step` exceeds bounds.")
    if jac_form == IVJ_CONSTANT and (q[unsafe_offset=_I_JAC_COLS] != n or q[unsafe_offset=_I_JAC_COUNT] != n * n):
        var cols = q[unsafe_offset=_I_JAC_COLS]
        var given = List[Int](length=1, fill=q[unsafe_offset=_I_JAC_COUNT])
        if cols > 0:
            given = [q[unsafe_offset=_I_JAC_COUNT] // cols, cols]
        var wanted: List[Int] = [n, n]
        raise Error("ValueError: `jac` is expected to have shape " + f5_shape_text(wanted) + ", but actually has "
                    + f5_shape_text(given) + ".")
    if q[unsafe_offset=_I_EVENTS] == 0 and (a[unsafe_offset=4] != 0 or a[unsafe_offset=5] != 0):
        raise Error("ValueError: " + where + ": terminal and direction describe events, and none are given")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give " + fun_name + ", a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program of t and y that answers dy/dt")
    # the programs, after everything a call can be refused for without them
    var nargs = f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0
    var fun = _program(q[unsafe_offset=_I_FUN], fun_name, n, nargs, where, t_last)
    if um_plan_header(fun, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of " + fun_name + " answers " + String(um_plan_header(fun, UH_OUTN))
                    + " values; dy/dt has the " + String(n) + " of y0")
    var jac = List[Float32]()  # the program's plan, or the matrix's words
    var jac_slots = 0
    if jac_form == IVJ_PROGRAM or jac_form == IVJ_COLUMNS:
        var jac_name = String("Dfun") if fun_name == "func" else String("jac")
        jac = _program(q[unsafe_offset=_I_JAC], jac_name, n, len(own.jac_args) if own.own_jac_args else nargs, where, t_last,
                       "jac_params" if own.own_jac_args else "args")
        jac_slots = um_plan_header(jac, UH_SLOTS)
        if banded:  # scipy's packed form, a row a diagonal
            if um_plan_header(jac, UH_OUTN) != (own.lower + own.upper + 1) * n:
                raise Error("ValueError: " + where + ": the program of " + jac_name + " answers "
                            + String(um_plan_header(jac, UH_OUTN)) + " values; a Jacobian with " + String(own.lower)
                            + " diagonals below the main one and " + String(own.upper) + " above has "
                            + String((own.lower + own.upper + 1) * n) + ", d f_i / d y_j at [i - j + "
                            + String(own.upper) + ", j]")
        elif um_plan_header(jac, UH_OUTN) != n * n:
            raise Error("ValueError: " + where + ": the program of " + jac_name + " answers " + String(um_plan_header(jac, UH_OUTN))
                        + " values; the Jacobian of " + String(n) + " components has " + String(n * n)
                        + ", d f_i / d y_j at [i, j]")
    elif jac_form == IVJ_CONSTANT:
        for k in range(n * n):  # admission: the matrix
            jac.append(Float32(f5_floats(a[unsafe_offset=_A_JAC])[unsafe_offset=k]))
    var events = List[Float32]()
    var ne = 0
    if q[unsafe_offset=_I_EVENTS] != 0:
        events = _program(q[unsafe_offset=_I_EVENTS], "events", n, nargs, where, t_last)
        ne = um_plan_header(events, UH_OUTN)
    var limits = _limits(_attribute(a, q, 4, ne, "terminal"))
    var direction = _attribute(a, q, 5, ne, "direction")
    # the call's floats: IC_*, then the parts the ints place
    var nt = len(times)
    var stepwise = a[unsafe_offset=2] == 0
    var p = List[Int](length=IV_LEN, fill=0)
    var c = List[Float32]()
    c.append(Float32(clock.t0))
    c.append(Float32(1) if clock.tf >= clock.t0 else Float32(-1))
    c.append(clock.span)
    c.append(tol[0])
    c.append(max(Float32(max_step), _TINY))
    c.append(max(Float32(first_step), _TINY) if q[unsafe_offset=_I_FIRST_GIVEN] != 0 else Float32(0))
    p[IV_PB] = len(c)
    c.extend(tol^)
    if method == IVP_METHOD_LSODA:
        c.extend(lsoda_words(own, clock.t0, clock.tf))
    elif method == IVP_METHOD_VODE:
        c.extend(vode_option_words(own, clock.t0, clock.tf))
    else:
        # the method's coefficient words (core/rk_tableau.mojo; none for RK45, BDF and Radau)
        if method == PK_METHOD_RK23:
            c.extend(rk23_words())
        elif method == PK_METHOD_DOP853:
            c.extend(dop853_words())
        c.extend(own.control.copy())
        p[IV_CONTROL] = 1 if len(own.control) > 0 else 0
    p[IV_FUN] = len(c)
    p[IV_FUN_SLOTS] = um_plan_header(fun, UH_SLOTS)
    c.extend(fun^)
    p[IV_JAC_FORM] = jac_form
    p[IV_JAC] = len(c)
    p[IV_JAC_SLOTS] = jac_slots
    c.extend(jac^)
    p[IV_EVENTS] = len(c)
    if ne > 0:
        p[IV_EVENT_SLOTS] = um_plan_header(events, UH_SLOTS)
    c.extend(events^)
    p[IV_ARGS] = len(c)
    p[IV_NARGS] = nargs
    var args_there = a[unsafe_offset=3] if nargs > 0 and lent & IVP_LENT_ARGS != 0 else 0
    if nargs > 0 and args_there == 0:
        c.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=3]), length=nargs))
    p[IV_JAC_ARGS] = len(c) if own.own_jac_args else p[IV_ARGS]
    p[IV_JAC_NARGS] = len(own.jac_args) if own.own_jac_args else nargs
    c.extend(own.jac_args.copy())
    p[IV_TIMES] = len(c)
    c.extend(times^)
    p[IV_SIGNS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(Float32(direction[e]))
    p[IV_LIMITS] = len(c)
    c.extend(limits^)
    p[IV_N] = n
    p[IV_NT] = nt
    p[IV_NE] = ne
    p[IV_METHOD] = method
    p[IV_RECORD] = 1 if stepwise else 0
    p[IV_STEPS] = _STEPS
    p[IV_ROOM] = (_STEPS if B == 1 else _ROOM) + ne
    if own.notes:
        p[IV_NOTES] = LSODA_NOTES
    p[IV_STOP_ROW] = 1 if own.stop_row else 0
    var plan = IvpPlan(p^, c^, clock, B, is_batch, lent & IVP_LENT_Y0 != 0, args_there, own.own_jac_args)
    plan.lay()
    return plan^


def _ivp_fields(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, where: String, fun_name: String,
                t_last: Bool, own: LsodaOptions, own_given: String,
                mut notices: List[String], dense: Bool, mut held: IvpHeld, gathers: Bool = False) raises -> List[ResultArray]:
    """solve_ivp's answer (`ivp_plan` reads the call); with LSODA's `notes` it has the field "notes" too, LSODA_NOTES
    words a time of t_eval, NaN where the integration did not come. `dense` (one state): the fields "ts", the times of the
    solver's own steps, and "interpolants", a row a step (optimize/dense_steps.mojo), kept as the steps are taken. `held`: the
    call's device words, made by the caller. `gathers` (odeint, one state): of a call that was lent an array the rows at t_eval
    are left there for the caller, who then gives `held`, and there is no field y."""
    var plan = ivp_plan(a, q, f, where, fun_name, t_last, own, own_given, notices,
                        ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3))
    var kept = ds_words(plan.p[IV_METHOD], plan.n) if dense else 0
    if dense:
        plan.p[IV_RECORD] = 1
        plan.p[IV_DENSE] = kept
        plan.row = ivp_record_words(plan.n, plan.ne, True, plan.p[IV_STEPS], plan.p[IV_ROOM], kept)
    var y0_there = plan.y0_there
    # lane w922a: what the call keeps on the device (module note). `states_stay`: y at t_eval; `rows_stay`: the records of one
    # state's own steps, for y and the interpolants
    var states_stay = held.stays and plan.p[IV_NT] > 0
    var rows_stay = held.stays and not plan.is_batch and plan.p[IV_RECORD] != 0
    # lane w996: `rows_there`: one state's records are kept on the device until the call ends, in a GPU library whether or
    # not the call was lent an array: y is turned to scipy's (n, m) there and comes home once (`step_states_home`), where
    # every record came home a row a step and the CPU turned them (`_state_field`). A CPU library: never
    var rows_there = rows_stay
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        rows_there = not plan.is_batch and plan.p[IV_RECORD] != 0
    var batch_there = False
    var wide = plan.n + plan.p[IV_NOTES]  # the words at one time of t_eval
    var most = opt_range(plan.words + plan.ints + plan.row + plan.p[IV_NT] * wide, plan.B)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        held.open(most * plan.words, most * plan.ints, most * plan.p[IV_NT] * wide)
        # a batch at the solver's own steps: each record is packed on the device before the next is written over it
        batch_there = plan.is_batch and plan.p[IV_RECORD] != 0 and not dense
        if batch_there:
            held.open_batch(most * plan.row)
        plan.lend(1 << 2 | 1 << 4 | (1 << 3 if rows_there or batch_there else 0), held.iw)
    ref p = plan.p
    ref c = plan.c
    var clock = plan.clock.copy()
    var B = plan.B
    var n = plan.n
    var ne = plan.ne
    var is_batch = plan.is_batch
    var nt = p[IV_NT]
    var stepwise = nt == 0 and a[unsafe_offset=2] == 0
    var words = plan.words
    var ints = plan.ints
    var row = plan.row
    # the answers a state gives: its status words, and with t_eval its states there
    var one = List[Int]()
    if is_batch:
        one.append(B)
    var status = f5_field("status", MEMBER_I32, one, False)
    var nfev = f5_field("nfev", MEMBER_I32, one, False)
    var njev = f5_field("njev", MEMBER_I32, one, False)
    var nlu = f5_field("nlu", MEMBER_I32, one, False)
    var success = f5_field("success", MEMBER_U8, one, True)
    var status_at = f5_words32(f5_addr(status))  # (the five fields are moved into the answer below)
    var nfev_at = f5_words32(f5_addr(nfev))
    var njev_at = f5_words32(f5_addr(njev))
    var nlu_at = f5_words32(f5_addr(nlu))
    var success_at = f5_flags(f5_addr(success))
    var texts = List[String]()
    var reached = List[Int](capacity=B)
    # (the rows at t_eval as the integration writes them: a CPU library's. A GPU library holds them on the device alone)
    var at_times = List[Float32](unsafe_uninit_length=max(B * nt * wide, 1) if MEMBER_ROUTE_COLUMN_HOST else 1)
    var rec = _Records()
    if (stepwise or dense) and not batch_there:  # scipy's first point is the start (a batch's in a GPU library: `batch_home`)
        for b in range(B):  # driver-loop: over the states
            rec.step_state.append(b)
            rec.step_t.append(clock.t0)
        if not rows_there:  # a CPU library's: y0 is the host's
            rec.step_y.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=0]), length=B * n))  # y0
    # (the workspace and the record, up to 256 MiB, are written by the integrations before they are read: a fill would
    # be a second pass over them; the few ints a state are filled. A GPU library holds the workspace on the device alone)
    var ws = List[Float32](unsafe_uninit_length=most * words if MEMBER_ROUTE_COLUMN_HOST else 1)
    var iw = List[Int32](length=most * ints, fill=Int32(0))
    var rows = List[Float32](unsafe_uninit_length=1 if rows_there or batch_there else max(most * row, 1))
    var y_home = List[ResultArray]()  # lane w996: y at t_eval, turned on the device, of a GPU call that was lent nothing
    var notes_home = List[Float32]()  # and LSODA's words of those times
    var y_at = 0  # the device address of y at t_eval, where it stays
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        p[IV_COUNT] = count
        p[IV_RESUME] = 0
        var more = True
        while more:  # driver-loop: over the calls a full record needs
            var states_at = held.states
            var ws_at = held.ws
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                states_at = Int(at_times.unsafe_ptr()) + first * nt * wide * 4
                ws_at = Int(ws.unsafe_ptr())
            var rows_at = held.raw if batch_there else (held.record(row) if rows_there else Int(rows.unsafe_ptr()))
            _ = native_descriptor_call(table, OPT_OP_IVP,
                [a[unsafe_offset=0] + first * n * 4, Int(c.unsafe_ptr()), states_at, rows_at, ws_at, Int(iw.unsafe_ptr())], p,
                List[Float64]())
            more = False
            var events_at = p[IV_STEPS] * (1 + n + kept) if p[IV_RECORD] != 0 else 0
            if rows_there:  # (one state: the steps' times come home, and its few events' rows)
                var steps = Int(iw[IN_STEPS])
                var hits = Int(iw[IN_HITS])
                held.steps.append(steps)
                rec.take(held.rows_home(rows_at, 0, 1, 1 + n + kept, steps), 0, 0, steps, 0, 0, 0, clock, 0)
                if hits > 0:
                    rec.take(held.rows_home(rows_at, events_at, 2 + n, 2 + n, hits), 0, 0, 0, hits, n, 0, clock, 0)
                more = Int(iw[IN_STATE]) == IVP_FULL
            elif batch_there:  # (the step rows stay, packed; the events' few come home)
                var hit_rows = held.batch_taken(first, count, row, n, events_at, iw, ints)
                var hit_at = 0
                for t in range(count):  # driver-loop: over the states' status words
                    var hits = Int(iw[t * ints + IN_HITS])
                    rec.take(hit_rows, hit_at, 0, 0, hits, n, first + t, clock, 0)
                    hit_at += hits * (2 + n)
                    more = more or Int(iw[t * ints + IN_STATE]) == IVP_FULL
            else:
                for t in range(count):  # driver-loop: over the states' status words
                    var at = t * ints
                    rec.take(rows, t * row, events_at, Int(iw[at + IN_STEPS]), Int(iw[at + IN_HITS]), n, first + t, clock,
                             kept)
                    more = more or Int(iw[at + IN_STATE]) == IVP_FULL
            p[IV_RESUME] = 1
        for t in range(count):  # driver-loop: over the states (PACK of their status words)
            var at = t * ints
            var state = Int(iw[at + IN_STATE])
            var b = first + t
            status_at[unsafe_offset=b] = Int32(0 if state == IVP_FINISHED else (1 if state == IVP_EVENT else -1))
            nfev_at[unsafe_offset=b] = iw[at + IN_NFEV]
            njev_at[unsafe_offset=b] = iw[at + IN_NJEV]
            nlu_at[unsafe_offset=b] = iw[at + IN_NLU]
            if state == IVP_FINISHED or state == IVP_EVENT:
                success_at[unsafe_offset=b] = UInt8(1)
            texts.append(_message(state, Int(iw[at + IN_FAIL])))
            reached.append(Int(iw[at + IN_TIMES]))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:  # the states at t_eval, before the next range's are written over them
            if not states_stay:
                var m = nt if is_batch else reached[0]
                if nt > 0 and m > 0:
                    # lane w996: the rows at t_eval are turned to scipy's (n, m) on the device and come home so
                    # (`states_home`): they came home a row a time and the CPU turned them (`_state_field`)
                    if first == 0:
                        var y_shape = one.copy()
                        y_shape.append(n)
                        y_shape.append(m)
                        y_home.append(f5_field("y", MEMBER_F32, y_shape, False))
                    held.states_home(f5_addr(y_home[0]) + 4 * first * n * m, count, n, nt, m, wide, ints)
                if nt > 0 and own.notes:
                    var part = held.rows_home(held.states, n, LSODA_NOTES, wide, count * nt)
                    notes_home.extend(Span(part)[0 : count * nt * LSODA_NOTES])
            elif gathers:
                held.reached = reached[0]
            else:
                var m = nt if is_batch else reached[0]
                if m > 0:
                    if first == 0:  # (behind t, and behind LSODA's notes where the call has them)
                        var y_shape = one.copy()
                        y_shape.append(n)
                        y_shape.append(m)
                        y_at = held.made.make(String("y"), MEMBER_F32, y_shape, 4 * B * n * m, 2 if own.notes else 1)
                    held.states_answer(y_at + 4 * first * n * m, count, n, nt, m, wide, ints)
        first += count
    _ = len(c)
    _ = len(ws)
    _ = len(iw)
    _ = len(rows)
    _ = len(at_times)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    if own.notes and states_stay:  # (odeint's, one state: LSODA's words alone come home)
        var notes = held.rows_home(held.states, n, LSODA_NOTES, wide, nt)
        for k in range(reached[0] * LSODA_NOTES, nt * LSODA_NOTES):  # PACK: the times it did not come to
            notes[k] = _nd_nan()
        var noted: List[Int] = [nt, LSODA_NOTES]
        fields.append(opt_put("notes", notes, 0, noted))
    elif own.notes:
        var notes = List[Float32](capacity=B * nt * LSODA_NOTES)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var states = List[Float32](capacity=B * nt * n)
            for k in range(B * nt):  # PACK: each time's words, parted into the state's and LSODA's
                for i in range(n):  # PACK: the state's
                    states.append(at_times[k * wide + i])
                for i in range(LSODA_NOTES):  # PACK: LSODA's
                    notes.append(at_times[k * wide + n + i] if k % nt < reached[k // nt] else _nd_nan())
            swap(at_times, states)
        else:
            # lane w996: LSODA's words came home cut from the rows on the device (`notes_home`); the states' never
            # came as rows (`states_home`)
            for k in range(B * nt):  # PACK: LSODA's few words a time, NaN where the integration did not come
                for i in range(LSODA_NOTES):  # PACK: one time's
                    notes.append(notes_home[k * LSODA_NOTES + i] if k % nt < reached[k // nt] else _nd_nan())
        var noted: List[Int] = [B * nt, LSODA_NOTES]
        fields.append(opt_put("notes", notes, 0, noted))
    if batch_there:
        _step_fields_there(held, clock, a[unsafe_offset=0], y0_there, B, n, fields, nesting)
    elif stepwise and is_batch:
        _step_fields(rec, B, n, fields, nesting)
    else:
        var m = len(rec.step_t) if stepwise else (nt if is_batch else reached[0])
        var t_out = f5_field("t", MEMBER_F64, List[Int](length=1, fill=m), False)
        var tp = f5_floats(f5_addr(t_out))
        for k in range(m):  # PACK: the times
            tp[unsafe_offset=k] = rec.step_t[k] if stepwise else f5_floats(a[unsafe_offset=2])[unsafe_offset=k]
        fields.append(t_out^)
        var shape = one.copy()
        shape.append(n)
        shape.append(m)
        if stepwise and rows_stay:
            held.step_states(fields, shape, a[unsafe_offset=0], y0_there, n, m, 1 + n + kept)
        elif stepwise and rows_there:
            # lane w996: a GPU call that was lent nothing: turned on the device, home once (`rows_there`'s note)
            var y = f5_field("y", MEMBER_F32, shape, False)
            held.step_states_home(f5_addr(y), a[unsafe_offset=0], y0_there, n, m, 1 + n + kept)
            fields.append(y^)
        elif stepwise:
            reached[0] = m
            fields.append(_state_field(rec.step_y, reached, shape, B, n, m, m))
        elif y_at == 0 and not (gathers and states_stay):  # (else y stays on the device: made above, or by the caller)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                fields.append(_state_field(at_times, reached, shape, B, n, m, nt))
            else:
                if len(y_home) == 0:  # (no time was reached: y holds no column)
                    y_home.append(f5_field("y", MEMBER_F32, shape, False))
                fields.append(y_home.pop())  # lane w996: turned on the device (`states_home`), in its place here
    if ne > 0:
        _event_fields(rec, ne, B, is_batch, n, fields, nesting)
    var nested = nesting.fields()
    for k in range(len(nested)):  # small-loop(the three nesting fields)
        fields.append(nested[k].copy())
    fields.append(nfev^)
    fields.append(njev^)
    fields.append(nlu^)
    fields.append(status^)
    fields.append(f5_text_field("message", texts, 1 if is_batch else 0))
    fields.append(success^)
    if dense:
        var steps = len(rec.step_t) - 1
        var ts = f5_field("ts", MEMBER_F64, List[Int](length=1, fill=steps + 1), False)
        f5_fill(ts, rec.step_t)
        fields.append(ts^)
        if rows_stay and steps > 0:
            held.interpolants(fields, n, kept, steps)
        elif rows_there and steps > 0:  # lane w996: the records are the device's: their rows' ends cut there, home once
            fields.append(opt_put("interpolants", held.interpolants_home(n, kept, steps), 0, [steps, kept]))
        else:
            fields.append(opt_put("interpolants", rec.dense, 0, [steps, kept]))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y_at != 0:
            publish_words(_opt_ctx(), y_at, B * n * (nt if is_batch else reached[0]), MEMBER_F32)
        if not (gathers and states_stay):
            held.give(fields)
    return fields^


# ---------------------------------------------------------------- odeint


def _field_address(fields: List[ResultArray], name: String) raises -> Int:
    for k in range(len(fields)):  # small-loop(the answer's ten or so fields)
        if fields[k].name == name:
            return f5_addr(fields[k])
    raise Error("RuntimeError: mojolearn.integrate.odeint: solve_ivp answered no " + name)


def _count(fields: List[ResultArray], name: String) raises -> Int:
    """The first number of one of the answer's int32 fields."""
    return Int(f5_words32(_field_address(fields, name))[unsafe_offset=0])


def _information(notes: List[Float32], row: List[Int], t0: Float64, along: Float64, message: String,
                 mut fields: List[ResultArray]) raises:
    """scipy's infodict: a value for each time after the first (`row`: the distinct time each is), from LSODA's words
    of the distinct times (optimize/lsoda_body.mojo `lsoda_answered`). Of an integration that stopped, the time it went
    toward has the words at the stop (IV_STOP_ROW); a time after that is NaN, or 0 for a count."""
    var count = len(row) - 1
    var real: List[String] = ["hu", "tcur", "tsw"]
    for w in range(3):  # small-loop(the real numbers)
        var field = f5_field("infodict." + real[w], MEMBER_F64, List[Int](length=1, fill=count), False)
        var dst = f5_floats(f5_addr(field))
        for k in range(count):  # PACK: the times
            var v = Float64(notes[row[k + 1] * LSODA_NOTES + w])
            dst[unsafe_offset=k] = v if w == 0 else t0 + (v if along > 0.0 else -v)
        fields.append(field^)
    var whole: List[String] = ["nst", "nfe", "nje", "nqu", "mused"]
    for w in range(5):  # small-loop(the counts)
        var field = f5_field("infodict." + whole[w], MEMBER_I32, List[Int](length=1, fill=count), False)
        var dst = f5_words32(f5_addr(field))
        for k in range(count):  # PACK: the times
            var v = notes[row[k + 1] * LSODA_NOTES + 3 + w]
            dst[unsafe_offset=k] = Int32(Int(v)) if v == v else Int32(0)
        fields.append(field^)
    var texts = List[String]()
    texts.append(message)
    fields.append(f5_text_field("infodict.message", texts, 0))


def _order(value: Int, highest: Int, name: String, where: String) raises -> Int:
    """mxordn or mxords, as LSODA reads them: 0 is the highest order, and a larger one is that."""
    if value < 0:
        raise Error("ValueError: " + where + ": " + name + " must be at least 0, got " + String(value))
    return highest if value == 0 else min(value, highest)


def _rows_there(mut held: IvpHeld, row: List[Int], y0: Int, y0_there: Bool, shape: List[Int], wide: Int, distinct: Int,
                mut fields: List[ResultArray]) raises:
    """odeint's y, `shape` (times, n), on the device: each time's row of the held ones (`wide` words; of one distinct time
    none was made, and every row is y0's); the call's one last wait."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var n = shape[1]
        var index = List[Int32](capacity=len(row))
        for k in range(len(row)):  # admission: the times
            index.append(Int32(row[k]))
        var rows = _up_i32(ctx, index)
        var start = _up(ctx, y0, n, y0_there)
        var address = held.made.make(String("y"), MEMBER_F32, shape, 4 * len(row) * n, 0)
        var dst = device_view[DType.float32](ctx, address, len(row) * n)
        var src = device_view[DType.float32](ctx, held.states if distinct > 1 else address, distinct * wide)
        ivp_gather_launch(ctx, src, rows, start, dst, n, wide, held.reached, len(row))
        publish_words(ctx, address, len(row) * n, MEMBER_F32)
        held.give(fields)
        _ = rows^
        _ = start^
        _ = src^
        _ = dst^


def odeint_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `odeint`: its signature and form of answer over LSODA, which it is in scipy (optimize/lsoda_body.mojo).
    The request is solve_ivp's, but for ints 82 and 83, whether rtol and atol are None, 84 full_output, 85 tfirst, 73
    mxstep, 76 mxordn, 79 mxords, float 6 hmin and 7 col_deriv, address 2 t, the times, t[0] that of y0, address 4
    tcrit, and address 1 none."""
    var where = String("mojolearn.integrate.odeint")
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=2] == 0:
        raise Error("TypeError: " + where + ": y0 and t are required")
    var y_shape = opt_shape(q, 0)
    if len(y_shape) > 1:
        raise Error("ValueError: " + where + ": y0 must be 1-dimensional, got shape " + f5_shape_text(y_shape)
                    + " (solve_ivp takes a batch of initial states)")
    var t_shape = opt_shape(q, 2)
    if len(t_shape) != 1 or t_shape[0] < 1:
        raise Error("ValueError: " + where + ": t must be a 1-dimensional array of one time or more, got shape "
                    + f5_shape_text(t_shape))
    var n = f5_count(y_shape)
    var count = t_shape[0]
    var t = f5_floats(a[unsafe_offset=2])
    # the times without repeats, and the one each row is at
    var times = List[Float64](capacity=count)
    var row = List[Int](capacity=count)
    times.append(t[unsafe_offset=0])
    row.append(0)
    for k in range(1, count):  # admission: the times
        if t[unsafe_offset=k] != t[unsafe_offset=k - 1]:
            if not (abs(t[unsafe_offset=k]) < Float64(_nd_inf())) or (len(times) > 1
                                                        and (t[unsafe_offset=k] > t[unsafe_offset=k - 1]) != (times[1] > times[0])):
                raise Error("ValueError: The values in t must be monotonically increasing or monotonically decreasing; "
                            + "repeated values are allowed.")
            times.append(t[unsafe_offset=k])
        row.append(len(times) - 1)
    var distinct = len(times)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var shape: List[Int] = [count, n]
    # lane w922a: y0 or args on the device: so is y, made there of the held rows (`_rows_there`)
    var held = IvpHeld(n > 0 and ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3) != 0)
    var y = f5_field("y", MEMBER_F32, List[Int](length=1, fill=1) if held.stays else shape.copy(), False)
    var dst = f5_addr(y)
    var own = LsodaOptions()
    var given = String("")
    _band(f, own, "ml", "mu", where, given)
    own.adams_order = _order(q[unsafe_offset=_I_ADAMS_ORDER], ADAMS_ORDERS, "mxordn", where)
    own.bdf_order = _order(q[unsafe_offset=_I_BDF_ORDER], BDF_ORDERS, "mxords", where)
    own.most_steps = q[unsafe_offset=_I_MOST_STEPS]
    own.min_step = f[unsafe_offset=_F_MIN_STEP]
    own.notes = q[unsafe_offset=_I_FULL_OUTPUT] != 0
    own.stop_row = True
    if own.most_steps < 0 or own.most_steps > 16777216 or not (own.min_step >= 0.0):
        raise Error("ValueError: " + where + ": mxstep must be in [0, 16777216] and hmin at least 0")
    if a[unsafe_offset=4] != 0:  # tcrit
        var critical = opt_shape(q, 4)
        if len(critical) > 1:
            raise Error("ValueError: " + where + ": tcrit must be 1-dimensional, got shape " + f5_shape_text(critical))
        for k in range(f5_count(critical)):  # admission: the critical times
            own.critical.append(f5_floats(a[unsafe_offset=4])[unsafe_offset=k])
    var notes = List[Float32](length=distinct * LSODA_NOTES, fill=Float32(0))
    var along = 1.0
    var message = String("Nothing was done; the integration time was 0.")
    if distinct == 1:
        if not held.stays:
            for k in range(count):  # PACK: y0 at every time
                for i in range(n):  # PACK: the components
                    f5_singles(dst)[unsafe_offset=k * n + i] = f5_singles(a[unsafe_offset=0])[unsafe_offset=i]
    else:
        var span: List[Float64] = [times[0], times[distinct - 1]]
        var addresses = List[Int](capacity=16)
        for k in range(16):  # small-loop(the request's addresses)
            addresses.append(a[unsafe_offset=k])
        addresses[1] = Int(span.unsafe_ptr())
        addresses[2] = Int(times.unsafe_ptr())
        var ints = List[Int](capacity=86)
        for k in range(86):  # small-loop(the request's integers)
            ints.append(q[unsafe_offset=k])
        ints[0] = 2  # a batch of one: a row it does not reach is NaN, not left out
        ints[8] = 1
        ints[9] = n
        ints[1] = 1
        ints[16] = 2
        ints[24] = distinct
        addresses[4] = 0
        own.first_time = abs(times[1] - times[0])
        along = span[1] - span[0]
        ints[_I_EVENTS] = 0
        ints[_I_METHOD] = IVP_METHOD_LSODA
        if ints[_I_JAC_FORM] == IVJ_PROGRAM and f[unsafe_offset=_F_COL_DERIV] != 0.0:
            ints[_I_JAC_FORM] = IVJ_COLUMNS
        ints[_I_JAC_COUNT] = 0
        ints[_I_JAC_COLS] = 0
        var floats = List[Float64](capacity=8)
        for k in range(8):  # small-loop(the request's floats)
            floats.append(f[unsafe_offset=k])
        if q[unsafe_offset=_I_RTOL_NONE] != 0:
            ints[_I_RTOL] = 0
            floats[_F_RTOL] = Float64(_RTOL_MIN)
        if q[unsafe_offset=_I_ATOL_NONE] != 0:
            ints[_I_ATOL] = 0
            floats[_F_ATOL] = 1.49012e-8  # scipy's
        if not (f[unsafe_offset=_F_FIRST] >= 0.0) or not (f[unsafe_offset=_F_MAX] >= 0.0):
            raise Error("ValueError: " + where + ": h0 and hmax must be numbers of at least 0")
        ints[_I_FIRST_GIVEN] = 1 if f[unsafe_offset=_F_FIRST] > 0.0 else 0
        floats[_F_FIRST] = min(f[unsafe_offset=_F_FIRST], abs(span[1] - span[0]))
        floats[_F_MAX] = f[unsafe_offset=_F_MAX] if f[unsafe_offset=_F_MAX] > 0.0 else Float64(_nd_inf())
        var found = _ivp_fields(f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())),
                                f5_floats(Int(floats.unsafe_ptr())), table, where, "func", q[unsafe_offset=_I_TFIRST] == 0, own, given,
                                notices, False, held, True)
        _ = len(span)  # (read through their addresses by the integration)
        _ = len(times)
        _ = len(addresses)
        _ = len(ints)
        _ = len(floats)
        if not held.stays:
            var src = _field_address(found, "y")  # (1, n, distinct)

            def pack(k: Int) {imm row, imm src, imm dst, imm n, imm distinct}:
                for i in range(n):  # PACK: one time's components
                    f5_singles(dst)[unsafe_offset=k * n + i] = f5_singles(src)[unsafe_offset=i * distinct + row[k]]

            host_parallelize(pack, count, count * n)
            for k in range(count):  # PACK: y0 itself at its own time (a step's polynomial meets it only within the tolerance)
                if row[k] > 0:
                    break
                for i in range(n):  # PACK: the components
                    f5_singles(dst)[unsafe_offset=k * n + i] = f5_singles(a[unsafe_offset=0])[unsafe_offset=i]
        if own.notes:
            var words = f5_singles(_field_address(found, "notes"))
            for k in range(LSODA_NOTES, distinct * LSODA_NOTES):  # PACK: the words of the times after the first
                notes[k] = words[unsafe_offset=k]
        message = "Integration successful."
        if _count(found, "status") != 0:
            message = String("The integration stopped before the last time: its step fell below the spacing of float32 ")
            message += "numbers, mxstep steps did not reach the next time, or a value was not finite; the row of the time "
            message += "it went toward holds the state where it stopped, and the rows after it are NaN."
            notices.append(message + " Run with full_output = 1 to get quantitative information.")
        _ = len(found)
    if held.stays:
        _rows_there(held, row, a[unsafe_offset=0], on_device(q[unsafe_offset=I_DTYPE]), shape, n + (LSODA_NOTES if own.notes else 0), distinct, fields)
    else:
        fields.append(y^)
    if own.notes:
        _information(notes, row, times[0], along, message, fields)
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)
