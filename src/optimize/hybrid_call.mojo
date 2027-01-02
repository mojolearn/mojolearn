# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SOLVER ADMITS OF RESETS (lanes S5 and S5a; integrate.solve_ivp, integrate.forward_sensitivity, dae.solve_dae, dde.solve_dde): `reset`, a
UserObjective over a saved program of (t, y, *args) that answers the state after an event, and `event_times`, the scheduled times. The integration is
optimize/hybrid_body.mojo's; the delay equations' own is in dde/solve_body.mojo (their program reads the delayed states too), which shares what is
checked here.

  resets_given    the two arguments of a request into `ResetsGiven` (optimize/hybrid_words.mojo), which goes with the call's options
  resets_at_steps  reset_steps of a request
  resets_of       the same as resets_given, of a request with event_times' shape
  resets_scheduled  the scheduled times as one more event, the last, of the attributes an event has
  resets_dues     the scheduled times since t0
  resets_rows     the reset program against the events it answers
  resets_laid     an admitted call's words of them: behind everything else of the call's float block

THE RESET PROGRAM answers n values an event, the events' program's in its order, and behind them, where there are scheduled times, n values for all of them or n
for each, and last, with `reset_steps` (lane S14a), n values for the end of every accepted step (optimize/hybrid_body.mojo AT EVERY STEP). Where
`event_times` stands alone no state is changed: the method begins anew there, which a right side that jumps at a known time asks for.

CARE: once a call; a call without the three arguments pays three tests. State: none. Unsafe memory operations: none but the family's typed reads."""
from core.fn_f5_shared import F5IntPtr, f5_floats, f5_lent, f5_shape_text
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_shape
from optimize.hybrid_words import ResetsGiven
from optimize.root_body import RR_LEN
from optimize.stepper_call import StepperTime, stepper_checked, stepper_plan, stepper_times, stepper_wrong
from optimize.words import (
    IV_HYBRID, IV_NE, IV_RESET, IV_RESET_SLOTS, IV_RESET_SPARE, IV_ROOM, IV_STEPS, IV_STEP_ROW, IV_TIMED, IV_TIMED_AT, IV_TIMED_ROWS,
)
from usermodel.arith import int_word
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUTN, UH_SLOTS


def resets_given(handle: Int, times_at: Int, times_count: Int, where: String, mut resets: ResetsGiven) raises:
    """`handle`: reset's UserObjective (0: none); `times_at`: the address of event_times' float64 numbers (0: none)."""
    resets.on = handle != 0 or times_at != 0
    if handle != 0:
        var given = GivenProgram(handle)
        if given.asks():
            raise Error("ValueError: " + where + ": the program of reset calls functions of the library (Session.function); a reset is evaluated inside "
                        + "the integration, where each state has its own events: write it from the mathematical operations of mojolearn.ops")
        resets.program = given.take(where, stepper_wrong("reset"))
        swap(resets.wide, given.wide)
    if times_at != 0:
        resets.times = f5_lent[DType.float64](times_at, times_count)


def resets_at_steps(asked: Float64, handle: Int, where: String) raises -> Bool:
    """`ResetsGiven.steps` of a request. `asked`: reset_steps, 1 or 0; `handle`: reset's UserObjective."""
    if asked != 0.0 and handle == 0:
        raise Error("ValueError: " + where + ": reset_steps takes the end of every step to the last row of reset, and no reset is given")
    return asked != 0.0


def resets_of(a: F5IntPtr, q: F5IntPtr, k: Int, handle: Int, where: String) raises -> ResetsGiven:
    """`resets_given` of a request that holds event_times as its array k, its rank and its extents where optimize/fn_shared.mojo `opt_shape` reads them."""
    var count = 0
    if a[unsafe_offset=k] != 0:
        var shape = opt_shape(q, k)
        if len(shape) != 1 or shape[0] < 1:
            raise Error("ValueError: " + where + ": event_times must be a 1-dimensional array of one time or more, got shape " + f5_shape_text(shape))
        count = shape[0]
    var resets = ResetsGiven()
    resets_given(handle, a[unsafe_offset=k], count, where, resets)
    return resets^


def resets_scheduled(resets: ResetsGiven, asks: Bool, where: String, mut ne: Int, mut direction: List[Float64], mut limits: List[Float32]) raises:
    """`ne` counts the scheduled times as one more event, the last, which has no direction and no count that ends the integration. `asks`: a program of
    the call calls the library."""
    if asks:
        raise Error("ValueError: " + where + ": a program of this call calls functions of the library (Session.function), which the integration "
                    + "replays a step at a time; with reset or event_times every program is of the mathematical operations of mojolearn.ops")
    if len(resets.times) > 0:
        ne += 1
        direction.append(0.0)
        limits.append(int_word(0))


def resets_dues[W: DType, //](resets: ResetsGiven, clock: StepperTime[W], gates: Int, where: String) raises -> List[Scalar[W]]:
    """The scheduled times as the integration reads them, since t0 (none: an empty list). `gates`: the events that the events' program has."""
    var timed = len(resets.times)
    if timed == 0:
        if gates == 0 and not resets.steps:
            raise Error("ValueError: " + where + ": reset gives the state after an event, and there is none: give events, event_times or both")
        return List[Scalar[W]]()
    var shape = List[Int](length=1, fill=timed)
    var dues = stepper_times[W](f5_floats(Int(resets.times.unsafe_ptr())), shape, clock.t0, clock.tf, String("event_times"))
    _ = len(resets.times)  # (read through its address above)
    for k in range(1, timed):  # admission: the scheduled times
        if dues[k] == dues[k - 1]:
            raise Error("ValueError: " + where + ": two of event_times are one " + ("float64" if W == DType.uint64 else "float32")
                        + " time since t0")
    return dues^


def resets_rows(resets: ResetsGiven, n: Int, rest: Int, gates: Int, where: String, numbers: String, mut slots: Int) raises -> Bool:
    """The reset program checked: of (t, y, `rest` numbers more, which `numbers` names), with a row of n values an event. Answers whether it has a row for
    each scheduled time; `slots`: the words of its scratch."""
    var timed = len(resets.times)
    var last = 1 if resets.steps else 0  # (the row of every step, behind all others)
    var plan = stepper_checked(resets.program.copy(), "reset", n, rest, where, False, numbers)
    var answers = um_plan_header(plan, UH_OUTN)
    var least = (gates + (1 if timed > 0 else 0) + last) * n
    var most = (gates + timed + last) * n
    if answers != least and answers != most:
        var words = String(least) if least == most else String(least) + " or " + String(most)
        raise Error("ValueError: " + where + ": the program of reset answers " + String(answers) + " values; it answers the " + String(n)
                    + " of y after each event, " + words + ": a row for each of the " + String(gates) + " events"
                    + (", then one for event_times or one for each of them" if timed > 0 else "")
                    + (", then one for the end of every step (reset_steps)" if resets.steps else ""))
    slots = um_plan_header(plan, UH_SLOTS)
    return answers == most and most != least


def resets_laid[W: DType, //](resets: ResetsGiven, mut p: List[Int], mut c: List[Scalar[W]], clock: StepperTime[W], n: Int,
                              nargs: Int, gates: Int, spare: Int, where: String) raises:
    """`gates`: the events that the events' program has; `spare`: IV_RESET_SPARE. p[IV_NE] counts the scheduled times already. The reset program
    goes into the block in the block's word (`stepper_plan`)."""
    var dues = resets_dues(resets, clock, gates, where)
    p[IV_HYBRID] = 1
    p[IV_RESET_SPARE] = spare
    p[IV_STEPS] = max(p[IV_STEPS], 2)  # (a step that ends at a reset has two rows of the record)
    p[IV_ROOM] += 2 * p[IV_NE]  # (two rows an event: a step's worst case beside the room)
    p[IV_TIMED] = len(dues)
    p[IV_TIMED_AT] = len(c)
    c.extend(dues^)
    if len(resets.program) > 0:
        var slots = 0
        var each = resets_rows(resets, n, nargs, gates, where, String("args"), slots)
        p[IV_TIMED_ROWS] = 1 if each else 0
        if resets.steps:
            p[IV_STEP_ROW] = 1 + gates + (len(resets.times) if each else min(len(resets.times), 1))
        if p[IV_NE] == 0:  # (the words of the loop that optimize/ivp_body.mojo `ivp_words` counts with the events alone)
            p[IV_RESET_SPARE] += n + RR_LEN
        p[IV_RESET_SLOTS] = slots
        p[IV_RESET] = len(c)
        stepper_plan(c, resets.program, resets.wide)
