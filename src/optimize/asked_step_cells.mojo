# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE STEP RUN AGAIN WITH THE ANSWERS IT WAS GIVEN (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)):
the words and the cells by which a stepper's kernel evaluates programs that call the library. usermodel/asked.mojo is the
same mechanism for a body that saves a few arrays an iteration; a stepper's saved step is its WHOLE workspace and its ints,
its asks are of several programs (the right-hand side, the events, the Jacobian), and an answer is a vector or a matrix.

A ROUND (optimize/asked_stepper.mojo) is one run of the family's operation, then a replay for each state that asked what it
had no answer for. In a run a state keeps its workspace and ints (`step_save`), takes a step, and answers its k-th evaluation
since the step began from row k of its tape. At the first evaluation without a row the point is kept, every evaluation from
there on answers zeros, and when the step returns the workspace and the ints are put back (`step_restore`): nothing of such a
step is kept. A step that asked nothing it was not answered stands, and its rows are spent.

THE TAPE of a state, in the call's float block (prm) at IV_ASKS + state * IV_ASK_STRIDE:
    the rows it holds, then a row an evaluation: [the program | the point, d words | the answer, IV_ASK_ROOM words]
THE SCRATCH of a state, where the programs' own scratch stands otherwise (`step_scratch_words`):
    SA_*  the head, whole numbers as bit patterns (usermodel/arith.mojo `int_word`)
    then the point being evaluated (d), the point kept for the replay (d), the zeros (IV_ASK_ROOM), and the saved workspace
THE REPORT, behind a state's ints and their saved copy (SR_*): what the host reads of a run, with the ints it reads anyway.

THE CHECK. A row answers evaluation k only if it records the program and the point's bits evaluation k asks; else the state
reports STEP_DIVERGED and the call is refused: its answers would be another point's.

CARE: compiled only into kernels instantiated with ASKS. No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS: the
words are read through the pointers the body already holds."""
from usermodel.arith import UF32P, int_word, word_int

comptime FPtr = UF32P  # (the steppers' own names of the same two pointers)
comptime IPtr = MutPointer[Int32, MutAnyOrigin]

# ---- the programs a row is of
comptime STEP_ASK_FUN = 1     # f(t, y): d = 1 + n words (t, y); answers n (a stochastic equation's drift)
comptime STEP_ASK_EVENTS = 2  # the events' values at (t, y)
comptime STEP_ASK_JAC = 3     # the Jacobian at (t, y), as the caller's program or the service answers it
comptime STEP_ASK_SPREAD = 4  # a stochastic equation's diffusion at (t, y)
comptime STEP_ASK_DELAYS = 5  # a delay equation's delays at (t, y), and its history at t
comptime STEP_ASK_HISTORY = 6
comptime STEP_ASK_KINDS = 7   # one past the last

# ---- the scratch's head
comptime SA_CURSOR = 0  # the evaluations since the step began
comptime SA_STATE = 1   # STEP_*
comptime SA_KIND = 2    # the pending evaluation's program
comptime SA_ROW = 3     # and its row
comptime SA_TAPE = 4    # where the state's tape begins in prm
comptime SA_PAST = 5    # 1: this run is past the step its tape's rows answer
comptime SA_BEGUN = 6   # 1: the state has begun (the evaluations at the start were all answered)
comptime SA_LEN = 7

comptime STEP_RUNNING = 0
comptime STEP_PENDING = 1
comptime STEP_DIVERGED = 2

# ---- the report
comptime SR_STATE = 0
comptime SR_KIND = 1
comptime SR_ROW = 2
comptime SR_POINT = 3


@always_inline
def step_scratch_words(d: Int, room: Int, saved: Int) -> Int:
    return SA_LEN + 2 * d + room + saved


@always_inline
def step_report_ints(d: Int) -> Int:
    return SR_POINT + d


@always_inline
def step_saved_at(d: Int, room: Int) -> Int:
    """Where the saved workspace stands in the scratch."""
    return SA_LEN + 2 * d + room


@always_inline
def step_row_words(d: Int, room: Int) -> Int:
    return 1 + d + room


@always_inline
def step_run_begins(scr: FPtr, tape: Int, d: Int, room: Int):
    """A run of a state begins: nothing is pending, and its evaluations are counted from the saved step."""
    scr[unsafe_offset=SA_CURSOR] = int_word(0)
    scr[unsafe_offset=SA_STATE] = int_word(STEP_RUNNING)
    scr[unsafe_offset=SA_KIND] = int_word(0)
    scr[unsafe_offset=SA_ROW] = int_word(0)
    scr[unsafe_offset=SA_TAPE] = int_word(tape)
    scr[unsafe_offset=SA_PAST] = int_word(0)
    for e in range(2 * d + room):  # small-loop(the points and the zeros, once a run)
        scr[unsafe_offset=SA_LEN + e] = Float32(0)


@always_inline
def step_taken(scr: FPtr):
    """A step stands: the tape's rows answered it and are spent."""
    scr[unsafe_offset=SA_PAST] = int_word(1)
    scr[unsafe_offset=SA_CURSOR] = int_word(0)


@always_inline
def step_point(scr: FPtr) -> FPtr:
    """Where the caller puts the point (d words) before `step_ask`."""
    return scr.unsafe_offset(SA_LEN)


@always_inline
def step_ask(prm: FPtr, scr: FPtr, d: Int, room: Int, kind: Int) -> FPtr:
    """The answer of program `kind` at the point in `step_point`: its row's words, or zeros (module note)."""
    var point = scr.unsafe_offset(SA_LEN)
    var zeros = scr.unsafe_offset(SA_LEN + 2 * d)
    if word_int(scr[unsafe_offset=SA_STATE]) != STEP_RUNNING:
        return zeros
    var cursor = word_int(scr[unsafe_offset=SA_CURSOR])
    scr[unsafe_offset=SA_CURSOR] = int_word(cursor + 1)
    var tape = prm.unsafe_offset(word_int(scr[unsafe_offset=SA_TAPE]))
    if word_int(scr[unsafe_offset=SA_PAST]) == 0 and cursor < word_int(tape[unsafe_offset=0]):
        var row = tape.unsafe_offset(1 + cursor * step_row_words(d, room))
        var same = word_int(row[unsafe_offset=0]) == kind
        for e in range(d):  # small-loop(the point's words: THE CHECK)
            same = same and word_int(row[unsafe_offset=1 + e]) == word_int(point[unsafe_offset=e])
        if same:
            return row.unsafe_offset(1 + d)
        scr[unsafe_offset=SA_STATE] = int_word(STEP_DIVERGED)
        return zeros
    scr[unsafe_offset=SA_STATE] = int_word(STEP_PENDING)
    scr[unsafe_offset=SA_KIND] = int_word(kind)
    scr[unsafe_offset=SA_ROW] = int_word(cursor)
    for e in range(d):  # small-loop(the point's words)
        scr[unsafe_offset=SA_LEN + d + e] = point[unsafe_offset=e]
    return zeros


@always_inline
def step_report(scr: FPtr, d: Int, report: IPtr):
    """What the host reads of the run."""
    report[unsafe_offset=SR_STATE] = Int32(word_int(scr[unsafe_offset=SA_STATE]))
    report[unsafe_offset=SR_KIND] = Int32(word_int(scr[unsafe_offset=SA_KIND]))
    report[unsafe_offset=SR_ROW] = Int32(word_int(scr[unsafe_offset=SA_ROW]))
    for e in range(d):  # small-loop(the point's words, as their bits)
        report[unsafe_offset=SR_POINT + e] = Int32(word_int(scr[unsafe_offset=SA_LEN + d + e]))


@always_inline
def step_copy(src: FPtr, dst: FPtr, count: Int):
    for e in range(count):  # small-loop(a part of the workspace, twice a run at most)
        dst[unsafe_offset=e] = src[unsafe_offset=e]


@always_inline
def step_copy_ints(src: IPtr, dst: IPtr, count: Int):
    for e in range(count):  # small-loop(a state's ints: whole numbers are never copied as floats)
        dst[unsafe_offset=e] = src[unsafe_offset=e]
