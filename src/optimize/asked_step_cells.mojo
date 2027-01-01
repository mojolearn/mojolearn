# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE STEP RUN AGAIN WITH THE ANSWERS IT WAS GIVEN (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)):
the words and the cells by which a stepper's kernel evaluates programs that call the library. usermodel/asked.mojo is the
same mechanism for a body that saves a few arrays an iteration; a stepper's saved step is its WHOLE workspace and its ints,
its asks are of several programs (the right-hand side, the events, the Jacobian), an answer is a vector or a matrix, and the
evaluations of a step have no bound (a step is tried again until its error is small enough), so its tape can grow.

A ROUND (optimize/asked_stepper.mojo) is one run of the family's operation, then a replay for each state that asked what it
had no answer for. In a run a state keeps its workspace and ints, takes a step, and answers its k-th evaluation since the
step began from row k of its tape. At the first evaluation without a row the cell MAKES the row (the program and the point),
every evaluation from there on answers zeros, and when the step returns the workspace and the ints are put back: nothing of
such a step is kept. The replay reads the point in the row and writes the answer into the row, where the tape lies: no word
of either comes to the host. A step that asked nothing it was not answered stands, and its rows are spent.

THE TAPES of a call's states stand behind its float block (prm), from word `tape` on, row k of every state before row k + 1 of
any, so that a longer tape is the shorter one's words and more behind them:
    row k of state t, at (k * states + t) * `step_row_words`: [the program | the point, d words | the answer, `room` words]
THE SCRATCH of a state, where the programs' own scratch stands otherwise (`step_scratch_words`):
    SA_*  the head, whole numbers as bit patterns (usermodel/arith.mojo `int_word`); SA_ROWS lasts from run to run
    then the point being evaluated (d), zeros and NaNs (`room` each), and the saved workspace
THE REPORT, behind a state's ints and their saved copy (SR_*): what the host reads of a run, with the ints it reads anyway.

THE CHECK. A row answers evaluation k only if it records the program and the point's bits evaluation k asks; else the state
reports STEP_DIVERGED and the call is refused: its answers would be another point's.

ASKED TWICE. A program asked again at a point whose row this step has read already (a mass matrix for the residual and for the
matrices, a step's start for the step and for its first half) is answered from that row: no row, no replay and no round of its
own, and SA_CURSOR, which counts the rows and not the asks, stays. Every run of the step finds the same row, for it looks only
at those before the cursor.

A POINT THAT IS NO NUMBER (a trial whose values overflowed, or that reached past what a delay equation knows) is not asked:
its answer is NaN, which the step's own test refuses, and a function of the library need not take one.

CARE: compiled only into kernels instantiated with ASKS. No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS: the
words are read and written through the pointers the body already holds."""
from checks.numerics import _nd_nan
from usermodel.arith import UF32P, int_word, word_int

comptime FPtr = UF32P  # (the steppers' own names of the same two pointers)
comptime IPtr = MutPointer[Int32, MutAnyOrigin]

# ---- the programs a row is of
comptime STEP_ASK_FUN = 1     # f(t, y): d = 1 + n words; answers n (a stochastic equation's drift)
comptime STEP_ASK_EVENTS = 2  # the events' values at (t, y)
comptime STEP_ASK_JAC = 3     # the Jacobian at (t, y), as the caller's program answers it
comptime STEP_ASK_SPREAD = 4  # a stochastic equation's diffusion at (t, y)
comptime STEP_ASK_DELAYS = 5  # a delay equation's delays at (t, y), and its history at t
comptime STEP_ASK_HISTORY = 6
comptime STEP_ASK_KINDS = 7   # one past the last program's
#: STEP_ASK_SLOPES + k: the derivative of program k's m values in the words of its point, m rows of d words, by pulls
comptime STEP_ASK_SLOPES = 8
#: STEP_ASK_PULLS + k (lane w1265, the gradient of a solve): ONE pull of program k. The point is EVERY number the program
#: takes, args behind the state, then the cotangent, a word a value of the program; the answer is the gradient, a word a
#: number the program takes (optimize/asked_stepper.mojo THE BACKWARD PASS)
comptime STEP_ASK_PULLS = 16

# ---- the scratch's head
comptime SA_CURSOR = 0  # the rows read since the step began (ASKED TWICE)
comptime SA_STATE = 1   # STEP_*
comptime SA_KIND = 2    # the pending evaluation's program
comptime SA_ROW = 3     # and its row
comptime SA_FIRST = 4   # where the state's row 0 begins in prm
comptime SA_EACH = 5    # the words from one of its rows to the next
comptime SA_CAP = 6     # the rows a tape has room for
comptime SA_ROWS = 7    # the rows it holds, of the step that is being taken
comptime SA_BEGUN = 8   # 1: the state has begun (the evaluations at the start were all answered)
comptime SA_LEN = 9

comptime STEP_RUNNING = 0
comptime STEP_PENDING = 1
comptime STEP_DIVERGED = 2
comptime STEP_LONGER = 3  # its tape is full: the rounds make every tape longer

# ---- the report
comptime SR_STATE = 0
comptime SR_KIND = 1
comptime SR_ROW = 2
comptime SR_LEN = 3


@always_inline
def step_scratch_words(d: Int, room: Int, saved: Int) -> Int:
    return SA_LEN + d + 2 * room + saved


@always_inline
def step_saved_at(d: Int, room: Int) -> Int:
    """Where the saved workspace stands in the scratch."""
    return SA_LEN + d + 2 * room


@always_inline
def step_row_words(d: Int, room: Int) -> Int:
    return 1 + d + room


@always_inline
def step_run_begins(scr: FPtr, tape: Int, states: Int, which: Int, rows: Int, d: Int, room: Int, start: Bool):
    """A run of state `which` of `states` begins: nothing is pending, and its evaluations are counted from the saved step.
    `rows`: what a tape has room for; `start`: the call's first run of a state that has not begun."""
    var wide = step_row_words(d, room)
    if start:
        scr[unsafe_offset=SA_ROWS] = int_word(0)
        scr[unsafe_offset=SA_BEGUN] = int_word(0)
    scr[unsafe_offset=SA_CURSOR] = int_word(0)
    scr[unsafe_offset=SA_STATE] = int_word(STEP_RUNNING)
    scr[unsafe_offset=SA_KIND] = int_word(0)
    scr[unsafe_offset=SA_ROW] = int_word(0)
    scr[unsafe_offset=SA_FIRST] = int_word(tape + which * wide)
    scr[unsafe_offset=SA_EACH] = int_word(states * wide)
    scr[unsafe_offset=SA_CAP] = int_word(rows)
    for e in range(d + room):  # small-loop(the point and the zeros, once a run)
        scr[unsafe_offset=SA_LEN + e] = Float32(0)
    for e in range(room):  # small-loop(the NaNs, once a run)
        scr[unsafe_offset=SA_LEN + d + room + e] = _nd_nan()


@always_inline
def step_taken(scr: FPtr):
    """A step stands: the tape's rows answered it and are spent."""
    scr[unsafe_offset=SA_ROWS] = int_word(0)
    scr[unsafe_offset=SA_CURSOR] = int_word(0)


@always_inline
def step_asked(scr: FPtr) -> Bool:
    """Whether the step met an evaluation the tape does not answer: nothing of it is kept."""
    return word_int(scr[unsafe_offset=SA_STATE]) != STEP_RUNNING


@always_inline
def step_point(scr: FPtr) -> FPtr:
    """Where the caller puts the point (d words, in the order the program takes them) before `step_ask`."""
    return scr.unsafe_offset(SA_LEN)


@always_inline
def step_row_is(row: FPtr, point: FPtr, d: Int, kind: Int) -> Bool:
    """Whether a row records program `kind` at the point, bit for bit; it ends at the first word that differs."""
    if word_int(row[unsafe_offset=0]) != kind:
        return False
    for e in range(d):  # small-loop(the point's words)
        if word_int(row[unsafe_offset=1 + e]) != word_int(point[unsafe_offset=e]):
            return False
    return True


@always_inline
def step_ask(prm: FPtr, scr: FPtr, d: Int, room: Int, kind: Int) -> FPtr:
    """The answer of program `kind` at the point in `step_point`: its row's words, or zeros (module note)."""
    var point = scr.unsafe_offset(SA_LEN)
    var zeros = scr.unsafe_offset(SA_LEN + d)
    if step_asked(scr):
        return zeros
    for e in range(d):  # small-loop(the point's words)
        if point[unsafe_offset=e] != point[unsafe_offset=e]:
            return scr.unsafe_offset(SA_LEN + d + room)
    var cursor = word_int(scr[unsafe_offset=SA_CURSOR])
    var first = prm.unsafe_offset(word_int(scr[unsafe_offset=SA_FIRST]))
    var each = word_int(scr[unsafe_offset=SA_EACH])
    for k in range(cursor):  # small-loop(the rows this step has read: ASKED TWICE; a row differs at its first words)
        var held = first.unsafe_offset(k * each)
        if step_row_is(held, point, d, kind):
            return held.unsafe_offset(1 + d)
    scr[unsafe_offset=SA_CURSOR] = int_word(cursor + 1)
    if cursor >= word_int(scr[unsafe_offset=SA_CAP]):
        scr[unsafe_offset=SA_STATE] = int_word(STEP_LONGER)
        return zeros
    var row = first.unsafe_offset(cursor * each)
    if cursor < word_int(scr[unsafe_offset=SA_ROWS]):
        if step_row_is(row, point, d, kind):  # (THE CHECK)
            return row.unsafe_offset(1 + d)
        scr[unsafe_offset=SA_STATE] = int_word(STEP_DIVERGED)
        return zeros
    row[unsafe_offset=0] = int_word(kind)
    for e in range(d):  # small-loop(the point's words, into the row this evaluation makes)
        row[unsafe_offset=1 + e] = point[unsafe_offset=e]
    scr[unsafe_offset=SA_ROWS] = int_word(cursor + 1)
    scr[unsafe_offset=SA_STATE] = int_word(STEP_PENDING)
    scr[unsafe_offset=SA_KIND] = int_word(kind)
    scr[unsafe_offset=SA_ROW] = int_word(cursor)
    return zeros


@always_inline
def step_report(scr: FPtr, report: IPtr):
    """What the host reads of the run."""
    report[unsafe_offset=SR_STATE] = Int32(word_int(scr[unsafe_offset=SA_STATE]))
    report[unsafe_offset=SR_KIND] = Int32(word_int(scr[unsafe_offset=SA_KIND]))
    report[unsafe_offset=SR_ROW] = Int32(word_int(scr[unsafe_offset=SA_ROW]))


@always_inline
def step_copy(src: FPtr, dst: FPtr, count: Int):
    for e in range(count):  # small-loop(a part of the workspace, twice a run at most)
        dst[unsafe_offset=e] = src[unsafe_offset=e]


@always_inline
def step_copy_ints(src: IPtr, dst: IPtr, count: Int):
    for e in range(count):  # small-loop(a state's ints: whole numbers are never copied as floats)
        dst[unsafe_offset=e] = src[unsafe_offset=e]
