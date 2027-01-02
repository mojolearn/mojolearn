# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN INTEGRATION RUN AND ANSWERED, ONCE: an admitted call (`IvpPlan`) through the family table's operation 6, a launch after
another while a state's record fills, and scipy's result made of what the states wrote: t, y, t_events, y_events, the counts,
the status in words and, with dense output, the interpolants. Moved out of optimize/ivp_fn_entry.mojo (bodies unchanged) when
the differential-algebraic solver (dae/dae_entry.mojo) became its second user: that file keeps what solve_ivp and odeint admit.

THE TABLE IS THE CALLER'S: operation 6 of optimize's own (`optimize_ivp_device`, `optimize_ivp_host`), or a function that runs
other equations through the same loop (optimize/ivp_body.mojo `stepper_problem`).

ON A GPU (lane w922a; optimize/ivp_lent.mojo) the workspace, the ints and the states at t_eval stay on the device between two
full records of a call. Of a call that was lent an array, y and interpolants stay there. t, ts and the counts are host numbers
in every call: the clock gives the times back in float64. So are the events' arrays, one an event and as long as its count, and
a batch's own steps, a list with an array a state: those are put in the states' order on the device and come home once.

THE WORD W of a call (lane S10) is its stepper's (optimize/ivp_body.mojo): float32, or a float64 as its 64 bits, in the float block,
the workspace, the records and the states. `IvpPlan` is the float32 plan. Every function here serves both; what LSODA adds
(`noted`) is float32's alone.

Each once per call; no state."""
from checks.numerics import _nd_nan
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_marks, publish_words
from core.fn_f5_shared import (
    f5_addr, f5_field, f5_fill, f5_flags, f5_floats, f5_shape_text, f5_singles, f5_text_field, f5_words32,
)
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.width_words import uabs, uge, ule, ult, unan, upos_inf
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_array import ResultNesting
from core.result_store import ResultArray
from optimize.asked_ivp import asked_ivp  # lane w1253: programs that call the library
from optimize.asked_stepper import AskedSteps
from optimize.device import _opt_ctx
from optimize.dense_steps import ds_words
from optimize.hybrid_words import HYBRID_CROWDED_TEXT, HYBRID_NOT_FINITE_TEXT, RESET_LOG_HEAD, hybrid_ints, hybrid_words
from optimize.ivp_body import ivp_ints, ivp_record_words, ivp_words
from optimize.ivp_lent import StepperHeld
from optimize.lsoda_body import LSODA_NOTES
from optimize.stepper_call import StepperTime, stepper_bytes, stepper_dtype, stepper_states, stepper_words
from optimize.words import (
    IN_FAIL, IN_HITS, IN_NFEV, IN_NJEV, IN_NLU, IN_STATE, IN_STEPS, IN_TIMES, IVP_EVENT, IVP_FINISHED, IVP_FULL, IV_ARGS,
    IV_ASKS, IV_COUNT, IV_DENSE, IV_EVENT_SLOTS, IV_FLOATS, IV_FUN_SLOTS, IV_JAC_ARGS, IV_JAC_SLOTS, IV_LEN, IV_METHOD, IV_N, IV_NARGS,
    IV_NE, IV_NOTES, IV_NT, IV_PAIR, IV_RECORD, IV_RESUME, IV_ROOM, IV_STEPS, LSODA_EXCESS, LSODA_NO_SCALE, OPT_OP_IVP, opt_range,
    HYBRID_CROWDED, HYBRID_NOT_FINITE, HYBRID_NO_START, IV_HYBRID, IV_RESET_SLOTS, IV_RESET_SPARE, IV_TIMES,
)
from pkpd.ode_bodies import PK_ODE_TOO_SMALL, ode_eps
from pkpd.width_steps import oint, om, omax, onum, onumber, oword
from usermodel.arith import word_int


struct _Records[W: DType](Movable):
    """The rows taken so far: the steps' times and states of a stepwise answer, and the events, in the order they were
    taken, each with the initial state it is of."""

    var step_state: List[Int]
    var step_t: List[Float64]
    var step_y: List[Scalar[Self.W]]
    var dense: List[Scalar[Self.W]]
    var state: List[Int]
    var event: List[Int]
    var event_t: List[Float64]
    var event_y: List[Scalar[Self.W]]

    def __init__(out self):
        self.step_state = List[Int]()
        self.step_t = List[Float64]()
        self.step_y = List[Scalar[Self.W]]()
        self.dense = List[Scalar[Self.W]]()
        self.state = List[Int]()
        self.event = List[Int]()
        self.event_t = List[Float64]()
        self.event_y = List[Scalar[Self.W]]()

    def take(mut self, rec: List[Scalar[Self.W]], at: Int, steps_at: Int, steps: Int, hits: Int, n: Int, state: Int,
             clock: StepperTime[Self.W], dense: Int):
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


def _words_field[W: DType, //](name: String, words: List[Scalar[W]], shape: List[Int]) raises -> ResultArray:
    """A field of the answer of `shape`, its words `words`."""
    var field = f5_field(name, stepper_dtype[W](), shape, False)
    f5_fill(field, words)
    return field^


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
    if fail == HYBRID_CROWDED:
        return String(HYBRID_CROWDED_TEXT)
    if fail == HYBRID_NOT_FINITE:
        return String(HYBRID_NOT_FINITE_TEXT)
    if fail == HYBRID_NO_START:
        return "No state near the one a reset left satisfies the algebraic equations."
    return "The solution is no longer finite."


def _event_fields[W: DType](rec: _Records[W], ne: Int, B: Int, is_batch: Bool, n: Int, mut fields: List[ResultArray],
                  mut nesting: ResultNesting, sides: Int) raises:
    """scipy's t_events and y_events: a list with one array an event. A batch's arrays hold a row a state, as long as
    the longest, NaN past a state's own events. `sides` 2 (lane S5: with resets): each event gave two rows, its own and, as
    event ne + e, the state after its reset, and there is y_resets behind, as y_events."""
    var count = len(rec.event)
    var seen = List[Int](length=sides * ne * B, fill=0)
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
    for e in range(sides * ne):  # small-loop(the events, and the sides of each)
        var which = e % ne
        var shape = List[Int]()
        if is_batch:
            shape.append(B)
        shape.append(width[which])
        shape.append(n)
        fields.append(f5_field(("y_events." if e < ne else "y_resets.") + String(which), stepper_dtype[W](), shape, False))
        y_at.append(f5_addr(fields[base + ne + e]))
        var yp = stepper_words[W](y_at[e])
        for k in range(B * width[which] * n):  # PACK: their states
            yp[unsafe_offset=k] = unan[W]()
    for k in range(sides * ne * B):  # driver-loop: over the events and states
        seen[k] = 0
    for r in range(count):  # driver-loop: over the recorded events
        var e = rec.event[r]
        var at = rec.state[r] * width[e % ne] + seen[e * B + rec.state[r]]
        seen[e * B + rec.state[r]] += 1
        if e < ne:
            f5_floats(t_at[e])[unsafe_offset=at] = rec.event_t[r]
        var yp = stepper_words[W](y_at[e])
        for i in range(n):  # PACK: one event's state
            yp[unsafe_offset=at * n + i] = rec.event_y[r * n + i]
    nesting.as_list("t_events", ne)
    nesting.as_list("y_events", ne)
    if sides > 1:
        nesting.as_list("y_resets", ne)


def reset_rows[W: DType, //](rec: _Records[W], ne: Int, n: Int, B: Int, is_batch: Bool, t0: Float64, times: List[Scalar[W]], asked: Int,
                             reached: List[Int]) raises -> ResultArray:
    """The kept output of a call with resets (lane S5; optimize/rules_hybrid_ivp.mojo reads it), (1 + events, words), of a batch (B, 1 + most, words) with
    the most events a state has. A state's first row: how many events it has, how many times of t_eval it reached, and the time of the last of either (t0
    without one). Then a row an event, in the order they happened (optimize/hybrid_words.mojo RESET_LOG_HEAD); behind a state's own, rows whose event is -1,
    which stand behind every time of t_eval and at the state's last time.
    `times`: t_eval since t0, as the integration compared them; `asked`: the address of the caller's."""
    var wide = RESET_LOG_HEAD + 2 * n
    var counts = List[Int](length=B, fill=0)
    for r in range(len(rec.event) // 2):  # driver-loop: over the recorded events
        counts[rec.state[2 * r]] += 1
    var most = 0
    for b in range(B):  # driver-loop: over the states
        most = max(most, counts[b])
    # lane w1463 (lane w1457's task 2; optimize/rules_hybrid_ivp.mojo IN FLOAT64): THE ROWS ARE THE SOLVE'S OWN WORD W, where
    # they were float32 numbers whatever the solve: a float64 solve's events keep their float64 times and states, which
    # its rule reads as float64 numbers (the field is then float64, a float64 tensor of the session). The whole numbers
    # of a row (which event, a count) are numbers of the word too, exact in both. A float32 solve writes the words it
    # wrote: `oword` of a float32 word's number is that word
    var rows = List[Scalar[W]](length=B * (1 + most) * wide, fill=oword[W](0.0))
    for b in range(B):  # driver-loop: over the states
        var first = b * (1 + most) * wide
        rows[first] = oword[W](Float64(counts[b]))
        rows[first + 1] = oword[W](Float64(reached[b]))
        rows[first + 2] = oword[W](f5_floats(asked)[unsafe_offset=reached[b] - 1]) if reached[b] > 0 else oword[W](t0)
        for j in range(counts[b], most):  # driver-loop: over the rows it does not fill
            rows[first + (1 + j) * wide] = oword[W](-1.0)
        counts[b] = 0
    var seen = List[Int](length=B * ne, fill=0)
    var before = List[Int](length=B, fill=0)
    for r in range(len(rec.event) // 2):  # driver-loop: over the recorded events (a state's own in their order)
        var e = rec.event[2 * r]
        var b = rec.state[2 * r]
        var at = (b * (1 + most) + 1 + counts[b]) * wide
        # (the time since t0 again: the integration's own number, which the clock added in float64)
        var since = oword[W](abs(rec.event_t[2 * r] - t0))
        while before[b] < len(times) and ule(times[before[b]], since):  # driver-loop: over the times of t_eval
            before[b] += 1
        rows[at] = oword[W](Float64(e))
        rows[at + 1] = oword[W](Float64(seen[b * ne + e]))
        rows[at + 2] = oword[W](Float64(before[b]))
        rows[at + 3] = oword[W](rec.event_t[2 * r])
        for i in range(2 * n):  # PACK: the state before it and the one after
            rows[at + RESET_LOG_HEAD + i] = rec.event_y[2 * r * n + i]
        seen[b * ne + e] += 1
        counts[b] += 1
        if before[b] >= reached[b]:  # (behind every time it reached)
            rows[b * (1 + most) * wide + 2] = oword[W](rec.event_t[2 * r])
    for b in range(B):  # driver-loop: over the states
        for j in range(counts[b], most):  # driver-loop: over the rows it does not fill: behind every time of t_eval, at its last time
            var at = (b * (1 + most) + 1 + j) * wide
            var last_time = rows[b * (1 + most) * wide + 2]  # (read before the list is written: no element of it is lent)
            rows[at + 2] = oword[W](Float64(len(times)))
            rows[at + 3] = last_time
    var shape = List[Int]()
    if is_batch:
        shape.append(B)
    shape.append(1 + most)
    shape.append(wide)
    return _words_field("steps_kept", rows, shape)


def _step_lists[W: DType](first: List[Int], B: Int, n: Int, mut fields: List[ResultArray], mut t_at: List[Int],
                          mut y_at: List[Int]) raises:
    """The fields of t and y of a batch at the solver's own steps, an array a state, and their addresses: state b takes
    the steps first[b] .. first[b + 1] - 1 of every state's."""
    for b in range(B):  # driver-loop: over the states
        fields.append(f5_field("t." + String(b), MEMBER_F64, List[Int](length=1, fill=first[b + 1] - first[b]), False))
        t_at.append(f5_addr(fields[len(fields) - 1]))
    for b in range(B):  # driver-loop: over the states
        var shape: List[Int] = [n, first[b + 1] - first[b]]
        fields.append(f5_field("y." + String(b), stepper_dtype[W](), shape, False))
        y_at.append(f5_addr(fields[len(fields) - 1]))


def _step_fields_there[W: DType](mut held: StepperHeld[W], clock: StepperTime[W], y0: Int, y0_there: Bool, B: Int, n: Int,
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
    var y = List[Scalar[W]](unsafe_uninit_length=max(rows * n, 1))  # both written whole by `batch_home` (but each start's time)
    var times = List[Scalar[W]](unsafe_uninit_length=max(rows, 1))
    held.batch_home(y0, y0_there, B, n, first, y, times)
    var t_at = List[Int](capacity=B)
    var y_at = List[Int](capacity=B)
    _step_lists[W](first, B, n, fields, t_at, y_at)

    def pack(b: Int) {imm y, imm times, imm first, imm clock, imm t_at, imm y_at, imm n}:
        var t = f5_floats(t_at[b])
        var dst = stepper_words[W](y_at[b])
        var m = first[b + 1] - first[b]
        t[unsafe_offset=0] = clock.t0
        for k in range(1, m):  # PACK: one state's times
            t[unsafe_offset=k] = clock.at(times[first[b] + k])
        for k in range(n * m):  # PACK: its states, in y's order already
            dst[unsafe_offset=k] = y[first[b] * n + k]

    host_parallelize(pack, B, rows * (1 + n))
    nesting.as_list("t", B)
    nesting.as_list("y", B)


def _step_fields[W: DType](rec: _Records[W], B: Int, n: Int, mut fields: List[ResultArray], mut nesting: ResultNesting) raises:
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
    _step_lists[W](first, B, n, fields, t_at, y_at)

    def pack(b: Int) {imm rec, imm first, imm order, imm t_at, imm y_at, imm n}:
        var t = f5_floats(t_at[b])
        var y = stepper_words[W](y_at[b])
        var m = first[b + 1] - first[b]
        for k in range(m):  # PACK: one state's steps
            var r = order[first[b] + k]
            t[unsafe_offset=k] = rec.step_t[r]
            for i in range(n):  # PACK: a row a component
                y[unsafe_offset=i * m + k] = rec.step_y[r * n + i]

    host_parallelize(pack, B, rows * (1 + n))
    nesting.as_list("t", B)
    nesting.as_list("y", B)


# ---------------------------------------------------------------- the checks of a call whose steps are the solver's own
#: The steps one launch takes a state: it bounds a launch's time, and the record a stepwise answer keeps between two of
#: them (512 rows of 1 + n words). Where a launch ends changes no word of the answer.
comptime STEPPER_STEPS = 512
#: The event rows a state's record holds beside one step's worst case; a state with more is taken up again.
comptime STEPPER_ROOM = 16


@always_inline
def stepper_tiny[W: DType]() -> Scalar[W]:
    """The word's smallest normal number: a step given smaller is taken as that."""
    return onum[W, 2.2250738585072014e-308]() if W == DType.uint64 else onum[W, 1.1754943508222875e-38]()


@always_inline
def stepper_rtol_min[W: DType]() -> Scalar[W]:
    """scipy's smallest rtol, 100 EPS of the word the states are in: 1.19e-5 in float32, 2.22e-14 in float64."""
    return om(oint[W](100), ode_eps[W]())


def stepper_span[W: DType = DType.float32](address: Int, shape: List[Int], where: String) raises -> StepperTime[W]:
    """t_span: two times that are finite in the integration's word."""
    if len(shape) != 1 or shape[0] != 2:
        raise Error("ValueError: " + where + ": t_span must hold two times, (t0, tf), got shape " + f5_shape_text(shape))
    var span = f5_floats(address)
    var clock = StepperTime[W](span[unsafe_offset=0], span[unsafe_offset=1])
    if not ult(clock.span, upos_inf[W]()) or not ult(uabs(oword[W](clock.t0)), upos_inf[W]()):
        raise Error("ValueError: " + where + ": the times of t_span must be finite "
                    + ("float64" if W == DType.uint64 else "float32") + " numbers")
    return clock^


def stepper_rtol_floor[W: DType, //](mut tol: List[Scalar[W]], n: Int, mut notices: List[String]):
    """The first n words of `tol`, rtol, raised to the word's smallest (`stepper_rtol_min`) with scipy's warning."""
    var raised = False
    var least = stepper_rtol_min[W]()
    for i in range(n):  # admission: rtol's floor
        if not uge(tol[i], least):
            raised = True
            tol[i] = least
    if raised:
        notices.append("At least one element of `rtol` is too small. Setting `rtol = np.maximum(rtol, "
                       + ("2.220446049250313e-14" if W == DType.uint64 else "1.1920928955078125e-05") + ")`.")


def stepper_one_rtol[W: DType, //](tol: List[Scalar[W]], n: Int, method: String, where: String) raises:
    """An implicit method's Newton tolerance needs one rtol."""
    for i in range(1, n):  # admission: the components
        if tol[i] != tol[0]:
            raise Error("ValueError: " + where + ": method='" + method
                        + "' takes one rtol for every component (atol may hold one each)")


def stepper_first_step[W: DType, //](given: Bool, value: Float64, clock: StepperTime[W]) raises -> Scalar[W]:
    """first_step as the solver reads it: 0 where it is the solver's to choose."""
    if not given:
        return oint[W](0)
    if not (value > Float64(0)):
        raise Error("ValueError: `first_step` must be positive.")
    if value > abs(clock.tf - clock.t0):
        raise Error("ValueError: `first_step` exceeds bounds.")
    return omax(oword[W](value), stepper_tiny[W]())


def stepper_finite[W: DType = DType.float32](address: Int, count: Int, there: Bool) raises -> Bool:
    """Whether a start's `count` words are finite: the host's scan, or one launch over words on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            comptime bits = DType.uint64 if W == DType.uint64 else DType.uint32
            return (lent_marks[bits](_opt_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    comptime if W == DType.uint64:
        return host_all_finite_f64(f5_floats(address), count)
    else:
        return host_all_finite_f32(f5_singles(address), count)


#: the plan of a float32 integration
comptime IvpPlan = StepperPlan[DType.float32]


struct StepperPlan[W: DType](Movable):
    """A call's integration, admitted and laid out: the ints and the float block of the family table's operation 6, the
    states' count and extents, and the words one state's workspace, ints and record take."""

    var p: List[Int]
    var c: List[Scalar[Self.W]]
    var clock: StepperTime[Self.W]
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
    # lane w1253: the programs of a call that call the library (optimize/asked_stepper.mojo); off for every other
    var asked: AskedSteps
    # lane S5: the answer has the resets' rows, for a recording node (`reset_rows`)
    var logged: Bool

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

    def __init__(out self, var p: List[Int], var c: List[Scalar[Self.W]], clock: StepperTime[Self.W], B: Int, is_batch: Bool, y0_there: Bool,
                 args_there: Int, own_jac_args: Bool):
        self.y0_there = y0_there
        self.args_there = args_there
        self.own_jac_args = own_jac_args
        self.asked = AskedSteps()
        self.logged = False
        self.n = p[IV_N]
        self.ne = p[IV_NE]
        self.words = ivp_words(p[IV_METHOD], self.n, self.ne, p[IV_FUN_SLOTS], p[IV_JAC_SLOTS], p[IV_EVENT_SLOTS])
        self.ints = ivp_ints(p[IV_METHOD], self.n, self.ne) if p[IV_ASKS] == 0 else ivp_ints[True](p[IV_METHOD], self.n, self.ne)
        if p[IV_HYBRID] != 0:  # lane S5: with resets
            self.words += hybrid_words(p[IV_RESET_SLOTS], p[IV_RESET_SPARE])
            self.ints += hybrid_ints(self.ne)
        self.row = ivp_record_words(self.n, self.ne, p[IV_RECORD] != 0, p[IV_STEPS], p[IV_ROOM], p[IV_DENSE])
        self.p = p^
        self.c = c^
        self.clock = clock.copy()
        self.B = B
        self.is_batch = is_batch


def stepper_operation[W: DType, //](table: NativeDescriptorCall, addresses: List[Int], mut plan: StepperPlan[W]) raises:
    """One call of operation 6 for an admitted plan, whose float block stands at addresses[1]: the operation, or (lane
    w1253) its rounds where the programs call the library. One test a call of the operation."""
    comptime if W == DType.float32:  # (no program that calls the library is run in float64: optimize/ivp_fn_entry.mojo)
        if plan.asked.on:
            asked_ivp(table, addresses, plan.p, rebind[List[Float32]](plan.c), plan.asked, plan.words, plan.ints)
            return
    _ = native_descriptor_call(table, OPT_OP_IVP, addresses, plan.p, List[Float64]())


def stepper_answer[W: DType, //](mut plan: StepperPlan[W], y0: Int, start: Int, t_eval: Int, table: NativeDescriptorCall, dense: Bool,
                                 noted: Bool, mut held: StepperHeld[W], gathers: Bool = False) raises -> List[ResultArray]:
    """The integration of an admitted call, and scipy's answer. `y0`: the states' address, (B, n), the answer's first point;
    `start`: what operation 6 begins from, y0 itself or, with IV_PAIR, the states and their slopes (B, 2 n); both lie where
    plan.y0_there says. `t_eval`: the caller's float64 times, 0 for the solver's own steps. With LSODA's `noted` it has the field
    "notes" too, LSODA_NOTES words a time of t_eval, NaN where the integration did not come. `dense` (one state): the fields
    "ts", the times of the solver's own steps, and "interpolants", a row a step (optimize/dense_steps.mojo), kept as the steps
    are taken. `held`: the call's device words, made by the caller. `gathers` (odeint, one state): of a call that was lent an
    array the rows at t_eval are left there for the caller, who then gives `held`, and there is no field y."""
    comptime each = stepper_bytes[W]()
    comptime dtype = stepper_dtype[W]()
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
    # every record came home a row a step and the CPU turned them (`stepper_states`). A CPU library: never
    var rows_there = rows_stay
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        rows_there = not plan.is_batch and plan.p[IV_RECORD] != 0
    var batch_there = False
    var wide = plan.n + plan.p[IV_NOTES]  # the words at one time of t_eval
    var most = opt_range((plan.words + plan.row + plan.p[IV_NT] * wide) * (each // 4) + plan.ints, plan.B)  # (in 32-bit words)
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
    var stepwise = nt == 0 and t_eval == 0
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
    var at_times = List[Scalar[W]](unsafe_uninit_length=max(B * nt * wide, 1) if MEMBER_ROUTE_COLUMN_HOST else 1)
    var rec = _Records[W]()
    if (stepwise or dense) and not batch_there:  # scipy's first point is the start (a batch's in a GPU library: `batch_home`)
        for b in range(B):  # driver-loop: over the states
            rec.step_state.append(b)
            rec.step_t.append(clock.t0)
        if not rows_there:  # a CPU library's: y0 is the host's
            rec.step_y.extend(Span(unsafe_ptr=stepper_words[W](y0), length=B * n))  # y0
    # (the workspace and the record, up to 256 MiB, are written by the integrations before they are read: a fill would
    # be a second pass over them; the few ints a state are filled. A GPU library holds the workspace on the device alone)
    var ws = List[Scalar[W]](unsafe_uninit_length=most * words if MEMBER_ROUTE_COLUMN_HOST else 1)
    var iw = List[Int32](length=most * ints, fill=Int32(0))
    var rows = List[Scalar[W]](unsafe_uninit_length=1 if rows_there or batch_there else max(most * row, 1))
    var y_home = List[ResultArray]()  # lane w996: y at t_eval, turned on the device, of a GPU call that was lent nothing
    var notes_home = List[Scalar[W]]()  # and LSODA's words of those times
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
                states_at = Int(at_times.unsafe_ptr()) + first * nt * wide * each
                ws_at = Int(ws.unsafe_ptr())
            var rows_at = held.raw if batch_there else (held.record(row) if rows_there else Int(rows.unsafe_ptr()))
            stepper_operation(table,
                [start + first * n * (1 + p[IV_PAIR]) * each, Int(c.unsafe_ptr()), states_at, rows_at, ws_at, Int(iw.unsafe_ptr())], plan)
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
                    # (`states_home`): they came home a row a time and the CPU turned them (`stepper_states`)
                    if first == 0:
                        var y_shape = one.copy()
                        y_shape.append(n)
                        y_shape.append(m)
                        y_home.append(f5_field("y", dtype, y_shape, False))
                    held.states_home(f5_addr(y_home[0]) + each * first * n * m, count, n, nt, m, wide, ints)
                if nt > 0 and noted:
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
                        y_at = held.made.make(String("y"), dtype, y_shape, each * B * n * m, 2 if noted else 1)
                    held.states_answer(y_at + each * first * n * m, count, n, nt, m, wide, ints)
        first += count
    _ = len(c)
    _ = len(ws)
    _ = len(iw)
    _ = len(rows)
    _ = len(at_times)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    if noted and states_stay:  # (odeint's, one state: LSODA's words alone come home)
        var notes = held.rows_home(held.states, n, LSODA_NOTES, wide, nt)
        for k in range(reached[0] * LSODA_NOTES, nt * LSODA_NOTES):  # PACK: the times it did not come to
            notes[k] = unan[W]()
        var shaped: List[Int] = [nt, LSODA_NOTES]
        fields.append(_words_field("notes", notes, shaped))
    elif noted:
        var notes = List[Scalar[W]](capacity=B * nt * LSODA_NOTES)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var states = List[Scalar[W]](capacity=B * nt * n)
            for k in range(B * nt):  # PACK: each time's words, parted into the state's and LSODA's
                for i in range(n):  # PACK: the state's
                    states.append(at_times[k * wide + i])
                for i in range(LSODA_NOTES):  # PACK: LSODA's
                    notes.append(at_times[k * wide + n + i] if k % nt < reached[k // nt] else unan[W]())
            swap(at_times, states)
        else:
            # lane w996: LSODA's words came home cut from the rows on the device (`notes_home`); the states' never
            # came as rows (`states_home`)
            for k in range(B * nt):  # PACK: LSODA's few words a time, NaN where the integration did not come
                for i in range(LSODA_NOTES):  # PACK: one time's
                    notes.append(notes_home[k * LSODA_NOTES + i] if k % nt < reached[k // nt] else unan[W]())
        var shaped: List[Int] = [B * nt, LSODA_NOTES]
        fields.append(_words_field("notes", notes, shaped))
    if batch_there:
        _step_fields_there(held, clock, y0, y0_there, B, n, fields, nesting)
    elif stepwise and is_batch:
        _step_fields(rec, B, n, fields, nesting)
    else:
        var m = len(rec.step_t) if stepwise else (nt if is_batch else reached[0])
        var t_out = f5_field("t", MEMBER_F64, List[Int](length=1, fill=m), False)
        var tp = f5_floats(f5_addr(t_out))
        for k in range(m):  # PACK: the times
            tp[unsafe_offset=k] = rec.step_t[k] if stepwise else f5_floats(t_eval)[unsafe_offset=k]
        fields.append(t_out^)
        var shape = one.copy()
        shape.append(n)
        shape.append(m)
        if stepwise and rows_stay:
            held.step_states(fields, shape, y0, y0_there, n, m, 1 + n + kept)
        elif stepwise and rows_there:
            # lane w996: a GPU call that was lent nothing: turned on the device, home once (`rows_there`'s note)
            var y = f5_field("y", dtype, shape, False)
            held.step_states_home(f5_addr(y), y0, y0_there, n, m, 1 + n + kept)
            fields.append(y^)
        elif stepwise:
            reached[0] = m
            fields.append(stepper_states(rec.step_y, reached, shape, B, n, m, m))
        elif y_at == 0 and not (gathers and states_stay):  # (else y stays on the device: made above, or by the caller)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                fields.append(stepper_states(at_times, reached, shape, B, n, m, nt))
            else:
                if len(y_home) == 0:  # (no time was reached: y holds no column)
                    y_home.append(f5_field("y", dtype, shape, False))
                fields.append(y_home.pop())  # lane w996: turned on the device (`states_home`), in its place here
    if ne > 0:
        _event_fields(rec, ne, B, is_batch, n, fields, nesting, 2 if p[IV_HYBRID] != 0 else 1)
    if plan.logged:
        var asked_times = List[Scalar[W]](capacity=max(nt, 1))
        asked_times.extend(Span(c)[p[IV_TIMES] : p[IV_TIMES] + nt])
        if stepwise:  # (no time was asked: what stood in `reached` counts the steps)
            reached = List[Int](length=B, fill=0)
        fields.append(reset_rows(rec, ne, n, B, is_batch, clock.t0, asked_times, t_eval, reached))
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
            fields.append(_words_field("interpolants", held.interpolants_home(n, kept, steps), [steps, kept]))
        else:
            fields.append(_words_field("interpolants", rec.dense, [steps, kept]))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y_at != 0:
            publish_words(_opt_ctx(), y_at, B * n * (nt if is_batch else reached[0]), dtype)
        if not (gathers and states_stay):
            held.give(fields)
    return fields^
