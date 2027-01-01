# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT solve_ivp AND forward_sensitivity ADMIT OF RESETS (lane S5): `reset`, a UserObjective over a saved program of (t, y, *args) that answers the
state after an event, and `event_times`, the scheduled times. The integration is optimize/hybrid_body.mojo's.

  resets_given    the two arguments of a request into `ResetsGiven` (optimize/hybrid_words.mojo), which goes with the call's options
  resets_laid     an admitted call's words of them: behind everything else of optimize/ivp_fn_entry.mojo `ivp_plan_of`'s float block

THE RESET PROGRAM answers n values an event, the events' program's in its order, and behind them, where there are scheduled times, n values for all of them or n
for each. Where `event_times` stands alone no state is changed: the method begins anew there, which a right side that jumps at a known time asks for.

CARE: once a call; a call without the two arguments pays two tests. State: none. Unsafe memory operations: none but the family's typed reads."""
from core.fn_f5_shared import f5_floats, f5_lent
from optimize.asked_programs import GivenProgram
from optimize.hybrid_words import ResetsGiven
from optimize.stepper_call import StepperClock, stepper_checked, stepper_times, stepper_wrong
from optimize.words import (
    IV_HYBRID, IV_NE, IV_RESET, IV_RESET_SLOTS, IV_ROOM, IV_TIMED, IV_TIMED_AT, IV_TIMED_ROWS,
)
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
    if times_at != 0:
        resets.times = f5_lent[DType.float64](times_at, times_count)


def resets_laid(resets: ResetsGiven, mut p: List[Int], mut c: List[Float32], clock: StepperClock, n: Int, nargs: Int, gates: Int,
                where: String) raises:
    """`gates`: the events that the events' program has. p[IV_NE] counts the scheduled times already."""
    var timed = len(resets.times)
    if gates == 0 and timed == 0:
        raise Error("ValueError: " + where + ": reset gives the state after an event, and there is none: give events, event_times or both")
    p[IV_HYBRID] = 1
    p[IV_ROOM] += 2 * p[IV_NE]  # (two rows an event: a step's worst case beside the room)
    if timed > 0:
        var shape = List[Int](length=1, fill=timed)
        var dues = stepper_times(f5_floats(Int(resets.times.unsafe_ptr())), shape, clock.t0, clock.tf, String("event_times"))
        _ = len(resets.times)  # (read through its address above)
        for k in range(1, timed):  # admission: the scheduled times
            if dues[k] == dues[k - 1]:
                raise Error("ValueError: " + where + ": two of event_times are one float32 time since t0")
        p[IV_TIMED] = timed
        p[IV_TIMED_AT] = len(c)
        c.extend(dues^)
    if len(resets.program) > 0:
        var plan = stepper_checked(resets.program.copy(), "reset", n, nargs, where, False)
        var answers = um_plan_header(plan, UH_OUTN)
        var least = (gates + (1 if timed > 0 else 0)) * n
        var most = (gates + timed) * n
        if answers != least and answers != most:
            var words = String(least) if least == most else String(least) + " or " + String(most)
            raise Error("ValueError: " + where + ": the program of reset answers " + String(answers) + " values; it answers the " + String(n)
                        + " of y after each event, " + words + ": a row for each of the " + String(gates) + " events"
                        + (", then one for event_times or one for each of them" if timed > 0 else ""))
        p[IV_TIMED_ROWS] = 1 if answers == most and most != least else 0
        p[IV_RESET_SLOTS] = um_plan_header(plan, UH_SLOTS)
        p[IV_RESET] = len(c)
        c.extend(plan^)
