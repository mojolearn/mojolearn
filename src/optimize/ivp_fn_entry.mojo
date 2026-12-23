# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""integrate.solve_ivp behind the C interface (lane w741; scipy/integrate/_ivp/ivp.py `solve_ivp`): operation 13 of the
optimize family's function entry, whose program form and family table it uses (the integrations are the table's
operation 6: optimize/ivp_body.mojo on both columns); and integrate.odeint, operation 14 (`odeint_run`).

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
Python-free, no state. Once per call: one copy of the programs' plans; the records are taken when a state's is full."""
from checks.numerics import _nd_inf, _nd_nan
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_count, f5_field, f5_floats, f5_ints, f5_text_field, f5_addr, f5_mint, f5_shape_text,
)
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_array import result_notices_append, ResultNesting
from core.result_store import ResultArray
from optimize.fn_shared import opt_shape, opt_objective_plan
from optimize.ivp_body import ivp_ints, ivp_record_words, ivp_words
from optimize.ivp_tableau import ivp_tableau
from optimize.words import (
    OPT_OP_IVP, IV_N, IV_NT, IV_NE, IV_COUNT, IV_METHOD, IV_FLOATS, IV_PB, IV_FUN, IV_EVENTS, IV_ARGS, IV_TIMES,
    IV_SIGNS, IV_LIMITS, IV_NARGS, IV_FUN_SLOTS, IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM, IV_RESUME, IV_LEN,
    IN_STATE, IN_FAIL, IN_STEPS, IN_HITS, IN_TIMES, IN_NFEV, IN_NJEV, IN_NLU, IVP_FINISHED, IVP_EVENT, IVP_FULL,
    IV_JAC_FORM, IV_JAC, IV_JAC_SLOTS, IVJ_EXACT, IVJ_PROGRAM, IVJ_CONSTANT, opt_range,
)
from pkpd.codes import PK_METHOD_BDF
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
comptime _A_RTOL = 8
comptime _A_ATOL = 9
comptime _A_JAC = 10
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3

#: The steps one launch takes a state: it bounds a launch's time, and the record a stepwise answer keeps between two of
#: them (512 rows of 1 + n words). Where a launch ends changes no word of the answer.
comptime _STEPS = 512
#: The event rows a state's record holds beside one step's worst case; a state with more is taken up again.
comptime _ROOM = 16
#: scipy's smallest rtol, 100 EPS, for float32
comptime _RTOL_MIN = Float32(1.1920928955078125e-05)
#: the smallest normal float32: a step given smaller is taken as that
comptime _TINY = Float32(1.1754943508222875e-38)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def _program(handle: Int, name: String, n: Int, nargs: Int, where: String, t_last: Bool) raises -> List[Float32]:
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
        raise Error("ValueError: " + where + ": args holds " + String(nargs) + " numbers; the program of " + name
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
    var src = _F64P(unsafe_from_address=a[address])
    for i in range(n):  # admission: the components
        dst.append(Float32(src[i]))


def _attribute(a: F5IntPtr, q: F5IntPtr, slot: Int, ne: Int, name: String) raises -> List[Float64]:
    """An event attribute as one value an event: absent (0), one for every event, or one each."""
    var v = List[Float64](length=ne, fill=Float64(0))
    if a[slot] == 0:
        return v^
    var shape = opt_shape(q, slot)
    if len(shape) > 1 or (len(shape) == 1 and shape[0] != ne):
        raise Error("ValueError: " + String(_WHERE) + ": " + name + " must be one value, or one for each of the "
                    + String(ne) + " events, got shape " + f5_shape_text(shape))
    var src = _F64P(unsafe_from_address=a[slot])
    for e in range(ne):  # small-loop(the events)
        v[e] = src[e] if len(shape) == 1 else src[0]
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
    var src = _F64P(unsafe_from_address=a[2])
    var low = min(t0, tf)
    var high = max(t0, tf)
    var times = List[Float32](capacity=shape[0])
    for k in range(shape[0]):  # admission: the times
        if not (src[k] >= low and src[k] <= high):
            raise Error("ValueError: Values in `t_eval` are not within `t_span`.")
        times.append(Float32(abs(src[k] - t0)))
    for k in range(1, shape[0]):  # admission: the times' order
        if (tf > t0 and src[k] <= src[k - 1]) or (tf < t0 and src[k] >= src[k - 1]):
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
    var state: List[Int]
    var event: List[Int]
    var event_t: List[Float64]
    var event_y: List[Float32]

    def __init__(out self):
        self.step_state = List[Int]()
        self.step_t = List[Float64]()
        self.step_y = List[Float32]()
        self.state = List[Int]()
        self.event = List[Int]()
        self.event_t = List[Float64]()
        self.event_y = List[Float32]()

    def take(mut self, rec: List[Float32], at: Int, steps_at: Int, steps: Int, hits: Int, n: Int, state: Int,
             clock: _Clock):
        """One state's record, its first word rec[at]: `steps` step rows, and `hits` event rows after `steps_at`
        words."""
        var words = Span(rec)
        for r in range(steps):  # driver-loop: over the recorded steps
            var row = at + r * (1 + n)
            self.step_state.append(state)
            self.step_t.append(clock.at(rec[row]))
            self.step_y.extend(words[row + 1 : row + 1 + n])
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
        var tp = _F64P(unsafe_from_address=t_at[e])
        for k in range(B * most):  # PACK: the rows a state may not fill
            tp[k] = Float64(gap)
    for e in range(ne):  # small-loop(the events)
        var shape = List[Int]()
        if is_batch:
            shape.append(B)
        shape.append(width[e])
        shape.append(n)
        fields.append(f5_field("y_events." + String(e), MEMBER_F32, shape, False))
        y_at.append(f5_addr(fields[base + ne + e]))
        var yp = _F32P(unsafe_from_address=y_at[e])
        for k in range(B * width[e] * n):  # PACK: their states
            yp[k] = gap
    for k in range(ne * B):  # driver-loop: over the events and states
        seen[k] = 0
    for r in range(count):  # driver-loop: over the recorded events
        var e = rec.event[r]
        var at = rec.state[r] * width[e] + seen[e * B + rec.state[r]]
        seen[e * B + rec.state[r]] += 1
        _F64P(unsafe_from_address=t_at[e])[at] = rec.event_t[r]
        var yp = _F32P(unsafe_from_address=y_at[e])
        for i in range(n):  # PACK: one event's state
            yp[at * n + i] = rec.event_y[r * n + i]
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
        var y = _F32P(unsafe_from_address=dst) + b * n * m
        for i in range(n):  # PACK: a row a component
            for k in range(m):  # PACK: the times, NaN where the state never came
                y[i * m + k] = states[(b * stored + k) * n + i] if k < reached[b] else gap

    host_parallelize(pack, B, B * n * m)
    return field^


def _step_fields(rec: _Records, B: Int, n: Int, mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
    """t and y of a batch at the solver's own steps: a list each, with one array a state, (m_b,) and (n, m_b), since
    every state takes its own steps. The recorded rows stand in the order of the launches: they are sorted by state (a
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
    for b in range(B):  # driver-loop: over the states
        fields.append(f5_field("t." + String(b), MEMBER_F64, List[Int](length=1, fill=first[b + 1] - first[b]), False))
        t_at.append(f5_addr(fields[len(fields) - 1]))
    for b in range(B):  # driver-loop: over the states
        var shape: List[Int] = [n, first[b + 1] - first[b]]
        fields.append(f5_field("y." + String(b), MEMBER_F32, shape, False))
        y_at.append(f5_addr(fields[len(fields) - 1]))

    def pack(b: Int) {imm rec, imm first, imm order, imm t_at, imm y_at, imm n}:
        var t = _F64P(unsafe_from_address=t_at[b])
        var y = _F32P(unsafe_from_address=y_at[b])
        var m = first[b + 1] - first[b]
        for k in range(m):  # PACK: one state's steps
            var r = order[first[b] + k]
            t[k] = rec.step_t[r]
            for i in range(n):  # PACK: a row a component
                y[i * m + k] = rec.step_y[r * n + i]

    host_parallelize(pack, B, rows * (1 + n))
    nesting.as_list("t", B)
    nesting.as_list("y", B)


def solve_ivp_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `solve_ivp`."""
    var notices = List[String]()
    var fields = _ivp_fields(a, q, f, table, String(_WHERE), "fun", False, notices)
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _ivp_fields(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, where: String, fun_name: String,
                t_last: Bool, mut notices: List[String]) raises -> List[ResultArray]:
    """solve_ivp's answer, in scipy's order of refusals (t_span, t_eval, then the solver's own checks of y0, max_step,
    the tolerances and first_step), then the programs, which take t before y, or after it with `t_last`."""
    if a[0] == 0 or a[1] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var span_shape = opt_shape(q, 1)
    if len(span_shape) != 1 or span_shape[0] != 2:
        raise Error("ValueError: " + where + ": t_span must hold two times, (t0, tf), got shape "
                    + f5_shape_text(span_shape))
    var span = _F64P(unsafe_from_address=a[1])
    var clock = _Clock(span[0], span[1])
    if not (clock.span < _nd_inf()) or not (abs(Float32(clock.t0)) < _nd_inf()):
        raise Error("ValueError: " + where + ": the times of t_span must be finite float32 numbers")
    var times = List[Float32]()
    if a[2] != 0:
        times = _times(a, q, clock.t0, clock.tf)
    var y_shape = opt_shape(q, 0)
    if len(y_shape) != 1 and len(y_shape) != 2:
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var is_batch = len(y_shape) == 2
    var B = y_shape[0] if is_batch else 1
    var n = y_shape[len(y_shape) - 1]
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    if not host_all_finite_f32(_F32P(unsafe_from_address=a[0]), B * n):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    var method = q[_I_METHOD]
    var max_step = f[_F_MAX]
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    var tol = List[Float32](capacity=2 * n)
    _tolerance(a, q[_I_RTOL], _A_RTOL, q[_I_RTOL_COUNT], f[_F_RTOL], n, "ValueError: " + where + ": rtol must be a "
               + "number or hold one for each of the " + String(n) + " components of y0", tol)
    var jac_form = q[_I_JAC_FORM]
    if jac_form != IVJ_EXACT and not ode_implicit(method):  # scipy's `warn_extraneous`
        jac_form = IVJ_EXACT
        notices.append("The following arguments have no effect for a chosen solver: `jac`.")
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
    _tolerance(a, q[_I_ATOL], _A_ATOL, q[_I_ATOL_COUNT], f[_F_ATOL], n, "ValueError: `atol` has wrong shape.", tol)
    for i in range(n, 2 * n):  # admission: atol
        if not (tol[i] >= Float32(0)):
            raise Error("ValueError: `atol` must be positive.")
    var first_step = Float64(0)
    if q[_I_FIRST_GIVEN] != 0:
        first_step = f[_F_FIRST]
        if not (first_step > Float64(0)):
            raise Error("ValueError: `first_step` must be positive.")
        if first_step > abs(clock.tf - clock.t0):
            raise Error("ValueError: `first_step` exceeds bounds.")
    if jac_form == IVJ_CONSTANT and (q[_I_JAC_COLS] != n or q[_I_JAC_COUNT] != n * n):
        var cols = q[_I_JAC_COLS]
        var given = List[Int](length=1, fill=q[_I_JAC_COUNT])
        if cols > 0:
            given = [q[_I_JAC_COUNT] // cols, cols]
        var wanted: List[Int] = [n, n]
        raise Error("ValueError: `jac` is expected to have shape " + f5_shape_text(wanted) + ", but actually has "
                    + f5_shape_text(given) + ".")
    if q[_I_EVENTS] == 0 and (a[4] != 0 or a[5] != 0):
        raise Error("ValueError: " + where + ": terminal and direction describe events, and none are given")
    if q[_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give " + fun_name + ", a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program of t and y that answers dy/dt")
    # the programs, after everything a call can be refused for without them
    var nargs = f5_count(opt_shape(q, 3)) if a[3] != 0 else 0
    var fun = _program(q[_I_FUN], fun_name, n, nargs, where, t_last)
    if um_plan_header(fun, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of " + fun_name + " answers " + String(um_plan_header(fun, UH_OUTN))
                    + " values; dy/dt has the " + String(n) + " of y0")
    var jac = List[Float32]()  # the program's plan, or the matrix's words
    var jac_slots = 0
    if jac_form == IVJ_PROGRAM:
        var jac_name = String("Dfun") if fun_name == "func" else String("jac")
        jac = _program(q[_I_JAC], jac_name, n, nargs, where, t_last)
        jac_slots = um_plan_header(jac, UH_SLOTS)
        if um_plan_header(jac, UH_OUTN) != n * n:
            raise Error("ValueError: " + where + ": the program of " + jac_name + " answers " + String(um_plan_header(jac, UH_OUTN))
                        + " values; the Jacobian of " + String(n) + " components has " + String(n * n)
                        + ", d f_i / d y_j at [i, j]")
    elif jac_form == IVJ_CONSTANT:
        for k in range(n * n):  # admission: the matrix
            jac.append(Float32(_F64P(unsafe_from_address=a[_A_JAC])[k]))
    var events = List[Float32]()
    var ne = 0
    if q[_I_EVENTS] != 0:
        events = _program(q[_I_EVENTS], "events", n, nargs, where, t_last)
        ne = um_plan_header(events, UH_OUTN)
    var limits = _limits(_attribute(a, q, 4, ne, "terminal"))
    var direction = _attribute(a, q, 5, ne, "direction")
    # the call's floats: IC_*, then the parts the ints place
    var nt = len(times)
    var stepwise = a[2] == 0
    var p = List[Int](length=IV_LEN, fill=0)
    var c = List[Float32]()
    c.append(Float32(clock.t0))
    c.append(Float32(1) if clock.tf >= clock.t0 else Float32(-1))
    c.append(clock.span)
    c.append(tol[0])
    c.append(max(Float32(max_step), _TINY))
    c.append(max(Float32(first_step), _TINY) if q[_I_FIRST_GIVEN] != 0 else Float32(0))
    p[IV_PB] = len(c)
    c.extend(tol^)
    c.extend(ivp_tableau(method))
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
    if nargs > 0:
        c.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=a[3]), length=nargs))
    p[IV_TIMES] = len(c)
    c.extend(times^)
    p[IV_SIGNS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(Float32(direction[e]))
    p[IV_LIMITS] = len(c)
    c.extend(limits^)
    p[IV_FLOATS] = len(c)
    p[IV_N] = n
    p[IV_NT] = nt
    p[IV_NE] = ne
    p[IV_METHOD] = method
    p[IV_RECORD] = 1 if stepwise else 0
    p[IV_STEPS] = _STEPS
    p[IV_ROOM] = (_STEPS if B == 1 else _ROOM) + ne
    var words = ivp_words(method, n, ne, p[IV_FUN_SLOTS], jac_slots, p[IV_EVENT_SLOTS])
    var ints = ivp_ints(method, n, ne)
    var row = ivp_record_words(n, ne, stepwise, p[IV_STEPS], p[IV_ROOM])
    var most = opt_range(words + ints + row + nt * n, B)
    # the answers a state gives: its status words, and with t_eval its states there
    var one = List[Int]()
    if is_batch:
        one.append(B)
    var status = f5_field("status", MEMBER_I32, one, False)
    var nfev = f5_field("nfev", MEMBER_I32, one, False)
    var njev = f5_field("njev", MEMBER_I32, one, False)
    var nlu = f5_field("nlu", MEMBER_I32, one, False)
    var success = f5_field("success", MEMBER_U8, one, True)
    var status_at = _I32P(unsafe_from_address=f5_addr(status))  # (the five fields are moved into the answer below)
    var nfev_at = _I32P(unsafe_from_address=f5_addr(nfev))
    var njev_at = _I32P(unsafe_from_address=f5_addr(njev))
    var nlu_at = _I32P(unsafe_from_address=f5_addr(nlu))
    var success_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(success))
    var texts = List[String]()
    var reached = List[Int](capacity=B)
    var at_times = List[Float32](unsafe_uninit_length=max(B * nt * n, 1))
    var rec = _Records()
    if stepwise:  # scipy's first point is the start
        for b in range(B):  # driver-loop: over the states
            rec.step_state.append(b)
            rec.step_t.append(clock.t0)
        rec.step_y.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=a[0]), length=B * n))  # y0
    # (the workspace and the record, up to 256 MiB, are written by the integrations before they are read: a fill would
    # be a second pass over them; the few ints a state are filled)
    var ws = List[Float32](unsafe_uninit_length=most * words)
    var iw = List[Int32](length=most * ints, fill=Int32(0))
    var rows = List[Float32](unsafe_uninit_length=max(most * row, 1))
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        p[IV_COUNT] = count
        p[IV_RESUME] = 0
        var more = True
        while more:  # driver-loop: over the calls a full record needs
            _ = native_descriptor_call(table, OPT_OP_IVP,
                [a[0] + first * n * 4, Int(c.unsafe_ptr()), Int(at_times.unsafe_ptr()) + first * nt * n * 4,
                 Int(rows.unsafe_ptr()), Int(ws.unsafe_ptr()), Int(iw.unsafe_ptr())], p, List[Float64]())
            more = False
            for t in range(count):  # driver-loop: over the states' status words
                var at = t * ints
                rec.take(rows, t * row, p[IV_STEPS] * (1 + n) if stepwise else 0, Int(iw[at + IN_STEPS]),
                         Int(iw[at + IN_HITS]), n, first + t, clock)
                more = more or Int(iw[at + IN_STATE]) == IVP_FULL
            p[IV_RESUME] = 1
        for t in range(count):  # driver-loop: over the states (PACK of their status words)
            var at = t * ints
            var state = Int(iw[at + IN_STATE])
            var b = first + t
            status_at[b] = Int32(0 if state == IVP_FINISHED else (1 if state == IVP_EVENT else -1))
            nfev_at[b] = iw[at + IN_NFEV]
            njev_at[b] = iw[at + IN_NJEV]
            nlu_at[b] = iw[at + IN_NLU]
            if state == IVP_FINISHED or state == IVP_EVENT:
                success_at[b] = UInt8(1)
            texts.append(_message(state, Int(iw[at + IN_FAIL])))
            reached.append(Int(iw[at + IN_TIMES]))
        first += count
    _ = len(c)
    _ = len(ws)
    _ = len(iw)
    _ = len(rows)
    _ = len(at_times)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    if stepwise and is_batch:
        _step_fields(rec, B, n, fields, nesting)
    else:
        var m = len(rec.step_t) if stepwise else (nt if is_batch else reached[0])
        var t_out = f5_field("t", MEMBER_F64, List[Int](length=1, fill=m), False)
        var tp = _F64P(unsafe_from_address=f5_addr(t_out))
        for k in range(m):  # PACK: the times
            tp[k] = rec.step_t[k] if stepwise else _F64P(unsafe_from_address=a[2])[k]
        fields.append(t_out^)
        var shape = one.copy()
        shape.append(n)
        shape.append(m)
        if stepwise:
            reached[0] = m
            fields.append(_state_field(rec.step_y, reached, shape, B, n, m, m))
        else:
            fields.append(_state_field(at_times, reached, shape, B, n, m, nt))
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
    return fields^


# ---------------------------------------------------------------- odeint


def _field_address(fields: List[ResultArray], name: String) raises -> Int:
    for k in range(len(fields)):  # small-loop(the answer's ten or so fields)
        if fields[k].name == name:
            return f5_addr(fields[k])
    raise Error("RuntimeError: mojolearn.integrate.odeint: solve_ivp answered no " + name)


def _count(fields: List[ResultArray], name: String) raises -> Int:
    """The first number of one of the answer's int32 fields."""
    return Int(_I32P(unsafe_from_address=_field_address(fields, name))[0])


def _count_field(name: String, value: Int) -> ResultArray:
    var field = f5_field(name, MEMBER_I32, List[Int](), False)
    _I32P(unsafe_from_address=f5_addr(field))[0] = Int32(value)
    return field^


def odeint_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `odeint`: its signature and form of answer over solve_ivp's variable order BDF method (it names an
    interface: the LSODA of scipy's is not here). The request is solve_ivp's, but for ints 82 and 83, whether rtol and
    atol are None, 84 full_output, 85 tfirst, address 2 t, the times, t[0] that of y0, and address 1 none."""
    var where = String("mojolearn.integrate.odeint")
    if a[0] == 0 or a[2] == 0:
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
    var t = _F64P(unsafe_from_address=a[2])
    # the times without repeats, and the one each row is at
    var times = List[Float64](capacity=count)
    var row = List[Int](capacity=count)
    times.append(t[0])
    row.append(0)
    for k in range(1, count):  # admission: the times
        if t[k] != t[k - 1]:
            if not (abs(t[k]) < Float64(_nd_inf())) or (len(times) > 1
                                                        and (t[k] > t[k - 1]) != (times[1] > times[0])):
                raise Error("ValueError: The values in t must be monotonically increasing or monotonically decreasing; "
                            + "repeated values are allowed.")
            times.append(t[k])
        row.append(len(times) - 1)
    var distinct = len(times)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var shape: List[Int] = [count, n]
    var y = f5_field("y", MEMBER_F32, shape, False)
    var dst = f5_addr(y)
    var nfev = 0
    var njev = 0
    var message = String("Nothing was done; the integration time was 0.")
    if distinct == 1:
        for k in range(count):  # PACK: y0 at every time
            for i in range(n):  # PACK: the components
                _F32P(unsafe_from_address=dst)[k * n + i] = _F32P(unsafe_from_address=a[0])[i]
    else:
        var span: List[Float64] = [times[0], times[distinct - 1]]
        var addresses = List[Int](capacity=15)
        for k in range(15):  # small-loop(the request's addresses)
            addresses.append(a[k])
        addresses[1] = Int(span.unsafe_ptr())
        addresses[2] = Int(times.unsafe_ptr())
        var ints = List[Int](capacity=86)
        for k in range(86):  # small-loop(the request's integers)
            ints.append(q[k])
        ints[0] = 2  # a batch of one: a row it does not reach is NaN, not left out
        ints[8] = 1
        ints[9] = n
        ints[1] = 1
        ints[16] = 2
        ints[24] = distinct
        ints[_I_EVENTS] = 0
        ints[_I_METHOD] = PK_METHOD_BDF
        ints[_I_JAC_COUNT] = 0
        ints[_I_JAC_COLS] = 0
        var floats = List[Float64](capacity=8)
        for k in range(8):  # small-loop(the request's floats)
            floats.append(f[k])
        if q[_I_RTOL_NONE] != 0:
            ints[_I_RTOL] = 0
            floats[_F_RTOL] = Float64(_RTOL_MIN)
        if q[_I_ATOL_NONE] != 0:
            ints[_I_ATOL] = 0
            floats[_F_ATOL] = 1.49012e-8  # scipy's
        if not (f[_F_FIRST] >= 0.0) or not (f[_F_MAX] >= 0.0):
            raise Error("ValueError: " + where + ": h0 and hmax must be numbers of at least 0")
        ints[_I_FIRST_GIVEN] = 1 if f[_F_FIRST] > 0.0 else 0
        floats[_F_FIRST] = min(f[_F_FIRST], abs(span[1] - span[0]))
        floats[_F_MAX] = f[_F_MAX] if f[_F_MAX] > 0.0 else Float64(_nd_inf())
        var found = _ivp_fields(f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())),
                                f5_floats(Int(floats.unsafe_ptr())), table, where, "func", q[_I_TFIRST] == 0, notices)
        _ = len(span)  # (read through their addresses by the integration)
        _ = len(times)
        _ = len(addresses)
        _ = len(ints)
        _ = len(floats)
        var src = _field_address(found, "y")  # (1, n, distinct)

        def pack(k: Int) {imm row, imm src, imm dst, imm n, imm distinct}:
            for i in range(n):  # PACK: one time's components
                _F32P(unsafe_from_address=dst)[k * n + i] = _F32P(unsafe_from_address=src)[i * distinct + row[k]]

        host_parallelize(pack, count, count * n)
        nfev = _count(found, "nfev")
        njev = _count(found, "njev")
        message = "Integration successful."
        if _count(found, "status") != 0:
            message = String("The integration stopped before the last time: its step fell below the spacing of float32 ")
            message += "numbers, or a value was not finite; the rows it did not reach are NaN."
            notices.append(message + " Run with full_output = 1 to get quantitative information.")
        _ = len(found)
    fields.append(y^)
    if q[_I_FULL_OUTPUT] != 0:
        fields.append(_count_field("infodict.nfe", nfev))
        fields.append(_count_field("infodict.nje", njev))
        var texts = List[String]()
        texts.append(message)
        fields.append(f5_text_field("infodict.message", texts, 0))
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)
