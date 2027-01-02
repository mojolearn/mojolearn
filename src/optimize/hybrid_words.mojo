# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL WITH RESETS HOLDS BESIDE ITS SOLVER'S OWN WORDS (lane S5; optimize/hybrid_body.mojo is the integration): one state's words and ints, and
what the entry was given (`ResetsGiven`), which goes with the call's options (optimize/lsoda_table.mojo) and is laid into the request by
optimize/hybrid_call.mojo.

A leaf: it imports the written numbers of a program alone (autograd/program_literals.mojo). No state, no allocation but the lists a call gives."""
from autograd.program_literals import ProgramLiterals

# ---- one state's float words, behind the events' (optimize/ivp_body.mojo `ivp_words`): the time of its last reset (-1: none yet), then the
# reset program's scratch and IV_RESET_SPARE
comptime HW_TIME = 0
comptime HW_LEN = 1
# ---- its ints, behind the events': a word an event (1: it happened at HW_TIME), then these
comptime HI_NEXT = 0     # the scheduled times that are past
comptime HI_RESTART = 1  # HB_*: what the method waits for
comptime HI_LEN = 2
comptime HB_RUNS = 0     # nothing
comptime HB_FIRST = 1    # its start at t0
comptime HB_ANEW = 2     # its start after a reset
comptime HB_YOUNG = 3    # it has begun and made no step


#: the head of a row of the resets' log (optimize/stepper_answer.mojo `reset_rows`): the event's number, which of its own it is, the times of t_eval
#: before it, its time; then the state before it and the state after it, n words each
comptime RESET_LOG_HEAD = 4

#: what a result's message says where a reset ends the integration
comptime HYBRID_CROWDED_TEXT = "An event happened again at the time of its last reset: its times accumulate, and the integration can go no further."
comptime HYBRID_NOT_FINITE_TEXT = "A reset answered a value that is not finite."

#: an event whose value moves along the solution by no more than this part of the sum of its terms only touches 0, to float32's precision: the square root
#: of its spacing, as optimize/rules_solvers.mojo DEGENERATE, which the adjoint's guard compares with
comptime HYBRID_TOUCH = Float32(3.4526698e-4)
#: and to float64's, 2^-26 (optimize/rules_adjoint_ivp.mojo DEGENERATE_WIDE)
comptime HYBRID_TOUCH_WIDE = 1.4901161193847656e-08


@always_inline
def hybrid_words(slots: Int, spare: Int) -> Int:
    """`slots`: IV_RESET_SLOTS; `spare`: IV_RESET_SPARE."""
    return HW_LEN + slots + spare


@always_inline
def hybrid_ints(ne: Int) -> Int:
    """`ne`: IV_NE."""
    return ne + HI_LEN


struct ResetsGiven(Movable):
    """The reset program and the scheduled times of a call."""

    var on: Bool               # either was given
    var program: List[Float32] # the reset program's plan (empty: none was given)
    var wide: ProgramLiterals  # its numbers as they were written, for a solve in float64
    var times: List[Float64]   # event_times, the caller's
    var steps: Bool            # reset_steps: the last row of the program is every accepted step's (optimize/hybrid_body.mojo AT EVERY STEP)
    var logged: Bool           # a recording node asked the resets' rows (optimize/stepper_answer.mojo `reset_rows`)

    def __init__(out self):
        self.on = False
        self.program = List[Float32]()
        self.wide = ProgramLiterals()
        self.times = List[Float64]()
        self.steps = False
        self.logged = False
