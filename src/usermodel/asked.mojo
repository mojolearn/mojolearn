# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ASKING EVALUATOR (lane w1245, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the second implementation
of what a solver's body asks of a user's program. The first is usermodel/eval.mojo, which runs the program's plan inside
the solver's kernel. A program that calls a function of the library (a `Session.function` node) has no plan: a function
is a whole call of the library, with launches of its own. So the body is handed THE ANSWERS instead.

HOW. A solver's body is deterministic: given the same answers it asks the same points in the same order. A solve is
therefore run in ROUNDS (optimize/asked_run.mojo), each from THE LAST SAVED ITERATION with one more answer. In a run,
the cells below answer the k-th evaluation since that iteration began from row k of the problem's TAPE. At the first
evaluation the tape has no row for, the point is kept in the problem's STATE words, every evaluation from there on
answers zeros, and the body leaves before it keeps anything of that iteration. Between two runs the program is replayed
at the kept point (usermodel/replay.mojo) and its answer becomes one more row.

THE TAPE KEEPS ITSELF (lane w1252, 2026-12-31). The cell that meets the evaluation with no answer writes that row's
head where the tape lies (its kind, its point, a zero direction) and counts the row; the replay then reads the point IN
THE ROW and writes the answer INTO THE ROW (optimize/asked_run.mojo gives it the two places). So on a GPU library the
tape is device words from the first round to the last, and no word of a point or of an answer comes to the host; on
the CPU library the same statements write a host list. A tape has room for the rows of one iteration (AT_ROOM, the
method's bound); a run that asks one more ends ASK_DIVERGED and writes nothing past the tape. Before, the rounds built
each row on the host (`ask_tape_row`, deleted) from a point the operation brought home.

THE SAVED ITERATION (the coordinator's item 1a, 2026-12-31). Where an iteration ends the body calls `ask_boundary`, keeps
its few numbers (`ask_keep`) and its arrays (`ask_store`) in the state's words, and the tape's rows are spent: the next
evaluation is row 0 of a new iteration. A later run begins there (`ask_resumes`, `ask_kept`, `ask_load`). So a round
reads again at most the answers of ONE iteration: for L-BFGS its line search's trials (at most maxls - 1), for
Nelder-Mead an iteration's points (at most n, a shrink; the first simplex's n + 1 before the first boundary). The
state's words are the one thing that lasts from round to round: device words on a GPU library, kept by the rounds.

THE TAPE of a problem (float32 words, read only here; whole numbers as bit patterns, usermodel/arith.mojo `int_word`):
    a plan's header, UH_WORDS words, of NO instruction and NO input, whose output is constant word 0 (AT_NAN). The
        operations size and send the block as they do a plan (optimize/usermodel_objective.mojo `user_data_words`,
        `user_variables`, `user_scratch`), and the plain evaluator, handed a tape by a mistake, answers NaN and writes
        nothing
    AT_NAN        a NaN
    AT_D          the words of a point (the program's variables)
    AT_ANSWER     the answer words a row holds
    AT_ANSWERED   the rows the tape holds (written by the cell that makes a row)
    AT_ROOM       the rows the tape has room for
    AT_SECOND     1 where the rounds answer a product with the program's second derivative exactly (`ask_exact`; lane w1401)
    rows          from AT_HEAD on, `ask_row_words` each: [the ask's kind | the point, d | the direction, d | the answer]
THE STATE of a problem (`ask_state_words`; zero before the first run, written here, kept between runs):
    AS_CURSOR     the evaluations made since the iteration began
    AS_STATE      ASK_RUNNING, ASK_PENDING (the point and the kind are kept) or ASK_DIVERGED
    AS_KIND       the pending ask's kind; ASK_ENDED once the problem has ended
    AS_ROW        the pending ask's row (0: the first of an iteration, and the tape's earlier rows are spent)
    AS_RESUMES    1 once an iteration is saved
    AS_MARK       the saved iteration's mark (the body's own count of it)
    AS_FRESH      1 while this run is past the iteration its tape's rows answer
    AS_SKIP       evaluations to answer with zeros and not to count (a body's statements that a later run passes again
                  before it loads what it saved)
    AS_KEPT       ASK_KEPT numbers of the saved iteration
    then the pending point, d words, its direction, d words, and the body's saved arrays

THE CHECK. A row is the answer of evaluation k only if evaluation k is the one the row records: its kind and the bits of
its point (and of its direction) are compared when it is read. A run that asks anything else is not the run the tape
was made by, and ends ASK_DIVERGED: its answers would be another point's. d compares an evaluation, on this route only.

A FAMILY'S TAPE AND STATE (what a body's family gives the operation; optimize/asked_run.mojo is the model): one tape a
problem, `ask_tape_begin(d, outputs, answer, rows)` with `rows` the most evaluations the body makes between two saved
iterations, lent to the operation so that the cells' writes stay (a GPU library: device words); one state a problem,
`ask_state_words` zeros before the first run, kept between runs. After a run that ended pending the family replays the
program with its point at `ask_row_at(..) + 1` of the tape and its answer at `ask_row_at(..) + 1 + 2 d`, for the row the
state names (`ask_pending_row`), before it runs the operation again.

CARE: these cells are compiled into a kernel only where its body is instantiated with `ASKS` (optimize/objective_body.mojo
`opt_objective`): no existing kernel holds a statement of this module. No launch, no allocation. State: none.
UNSAFE MEMORY OPERATIONS: the words are read and written through the pointers the body already holds (the family's form:
usermodel/eval.mojo); none is made from an address here."""
from checks.numerics import _nd_nan
from usermodel.arith import UF32P, int_word, word_int
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS,
    UH_VERSION, UH_WORDS, UM_MAGIC, UM_VERSION,
)

# ---- the tape's words after the header
comptime AT_NAN = 0
comptime AT_D = 1
comptime AT_ANSWER = 2
comptime AT_ANSWERED = 3
comptime AT_ROOM = 4
comptime AT_SECOND = 5
comptime AT_HEAD = 6

# ---- the state's words
comptime AS_CURSOR = 0
comptime AS_STATE = 1
comptime AS_KIND = 2
comptime AS_ROW = 3
comptime AS_RESUMES = 4
comptime AS_MARK = 5
comptime AS_FRESH = 6
comptime AS_SKIP = 7
comptime AS_KEPT = 8
#: the numbers a body keeps of a saved iteration
comptime ASK_KEPT = 8
comptime AS_POINT = AS_KEPT + ASK_KEPT

comptime ASK_RUNNING = 0
comptime ASK_PENDING = 1
comptime ASK_DIVERGED = 2

# ---- the kinds of an ask, and the word that stands there once the problem has ended (`ask_ends`)
comptime ASK_ENDED = -1
#: the program's value at the point: `AT_ANSWER` >= the program's output words
comptime ASK_VALUE = 1
#: a scalar program's value, then its gradient in the point's words: `AT_ANSWER` >= 1 + d
comptime ASK_VALUE_GRAD = 2


@always_inline
def ask_row_words(d: Int, answer: Int) -> Int:
    """The words of one row of a tape."""
    return 1 + 2 * d + answer


@always_inline
def ask_state_words(d: Int, saved: Int = 0) -> Int:
    """The words of a problem's state whose body saves `saved` words of arrays an iteration."""
    return AS_POINT + 2 * d + saved


@always_inline
def ask_run_begins(state: UF32P):
    """A run of a problem begins: nothing is pending, and its evaluations are counted from the saved iteration."""
    state[unsafe_offset=AS_CURSOR] = int_word(0)
    state[unsafe_offset=AS_STATE] = int_word(ASK_RUNNING)
    state[unsafe_offset=AS_FRESH] = int_word(0)
    state[unsafe_offset=AS_SKIP] = int_word(0)


@always_inline
def ask_ends(state: UF32P):
    """A problem's run came to its end with nothing pending: its answers stand, and the later rounds of the batch leave it."""
    state[unsafe_offset=AS_KIND] = int_word(ASK_ENDED)


@always_inline
def ask_ended(state: UF32P) -> Bool:
    return word_int(state[unsafe_offset=AS_KIND]) == ASK_ENDED


@always_inline
def ask_resumes(state: UF32P) -> Bool:
    """Whether an iteration is saved: the run begins there, not at the problem's start."""
    return word_int(state[unsafe_offset=AS_RESUMES]) != 0


@always_inline
def ask_boundary(state: UF32P, mark: Int) -> Bool:
    """An iteration of the body's count `mark` begins with nothing pending. True: it is a NEW one, and the caller saves
    it (`ask_keep`, `ask_store`); the tape's rows answered the iteration before and are spent. False: it is the saved
    one, which this run began at."""
    if word_int(state[unsafe_offset=AS_RESUMES]) != 0 and word_int(state[unsafe_offset=AS_MARK]) == mark:
        return False
    state[unsafe_offset=AS_RESUMES] = int_word(1)
    state[unsafe_offset=AS_MARK] = int_word(mark)
    state[unsafe_offset=AS_FRESH] = int_word(1)
    state[unsafe_offset=AS_CURSOR] = int_word(0)
    return True


@always_inline
def ask_keep(state: UF32P, k: Int, word: Float32):
    """Number k (< ASK_KEPT) of the saved iteration; a whole number as `int_word` of it."""
    state[unsafe_offset=AS_KEPT + k] = word


@always_inline
def ask_kept(state: UF32P, k: Int) -> Float32:
    return state[unsafe_offset=AS_KEPT + k]


@always_inline
def ask_store(state: UF32P, d: Int, at: Int, src: UF32P, count: Int):
    """`count` words of the body's into its saved arrays from word `at` on."""
    var dst = state.unsafe_offset(AS_POINT + 2 * d + at)
    for e in range(count):  # small-loop(a saved array's words, once an iteration)
        dst[unsafe_offset=e] = src[unsafe_offset=e]


@always_inline
def ask_load(state: UF32P, d: Int, at: Int, dst: UF32P, count: Int):
    """`ask_store`'s words back, once a run."""
    var src = state.unsafe_offset(AS_POINT + 2 * d + at)
    for e in range(count):  # small-loop(a saved array's words, once a run)
        dst[unsafe_offset=e] = src[unsafe_offset=e]


@always_inline
def ask_skip(state: UF32P, count: Int):
    """The next `count` evaluations answer zeros and are not counted."""
    state[unsafe_offset=AS_SKIP] = int_word(count)


@always_inline
def ask_tape_words(d: Int, answer: Int, rows: Int) -> Int:
    """The words of a problem's tape of `rows` rows."""
    return UH_WORDS + AT_HEAD + rows * ask_row_words(d, answer)


@always_inline
def _ask_row(tape: UF32P, state: UF32P, kind: Int, x: UF32P) -> Int:
    """The row that answers the evaluation of kind `kind` at x, the next of this run; -1: none (the tape has none, or an
    earlier evaluation of this run had none, or the run diverged), and the caller answers zeros."""
    var base = tape.unsafe_offset(UH_WORDS)
    var d = word_int(base[unsafe_offset=AT_D])
    var skip = word_int(state[unsafe_offset=AS_SKIP])
    if skip > 0:
        state[unsafe_offset=AS_SKIP] = int_word(skip - 1)
        return -1
    var cursor = word_int(state[unsafe_offset=AS_CURSOR])
    state[unsafe_offset=AS_CURSOR] = int_word(cursor + 1)
    if word_int(state[unsafe_offset=AS_STATE]) != ASK_RUNNING:
        return -1
    # (the rows answer the iteration this run began at; past it, none does)
    if word_int(state[unsafe_offset=AS_FRESH]) == 0 and cursor < word_int(base[unsafe_offset=AT_ANSWERED]):
        var row = base.unsafe_offset(AT_HEAD + cursor * ask_row_words(d, word_int(base[unsafe_offset=AT_ANSWER])))
        var same = word_int(row[unsafe_offset=0]) == kind
        for e in range(d):  # small-loop(the point's words: THE CHECK)
            same = same and word_int(row[unsafe_offset=1 + e]) == word_int(x[unsafe_offset=e])
        if same:
            return cursor
        state[unsafe_offset=AS_STATE] = int_word(ASK_DIVERGED)
        return -1
    # the first evaluation the tape has no answer for. A tape has room for one iteration's rows (the method's bound): a
    # run that asks one more is not one the tape can answer, and nothing is written past it
    if cursor >= word_int(base[unsafe_offset=AT_ROOM]):
        state[unsafe_offset=AS_STATE] = int_word(ASK_DIVERGED)
        return -1
    # its point is kept for the replay, and ITS ROW IS MADE HERE, where the tape lies (lane w1252; module note): the
    # kind, the point, a zero direction, and the count of rows. The answer's words are the replay's to write
    state[unsafe_offset=AS_STATE] = int_word(ASK_PENDING)
    state[unsafe_offset=AS_KIND] = int_word(kind)
    state[unsafe_offset=AS_ROW] = int_word(cursor)
    var made = base.unsafe_offset(AT_HEAD + cursor * ask_row_words(d, word_int(base[unsafe_offset=AT_ANSWER])))
    made[unsafe_offset=0] = int_word(kind)
    for e in range(d):  # small-loop(the point's words)
        state[unsafe_offset=AS_POINT + e] = x[unsafe_offset=e]
        state[unsafe_offset=AS_POINT + d + e] = Float32(0.0)
        made[unsafe_offset=1 + e] = x[unsafe_offset=e]
        made[unsafe_offset=1 + d + e] = Float32(0.0)
    base[unsafe_offset=AT_ANSWERED] = int_word(cursor + 1)
    return -1


@always_inline
def ask_value_grad(tape: UF32P, state: UF32P, x: UF32P, g: UF32P, want_grad: Bool) -> Float32:
    """A scalar program's value at x, and with `want_grad` its gradient into g (d words): usermodel/eval.mojo `um_value`
    and `um_value_grad` of a program that has no plan. Zeros where the tape has no answer (module note)."""
    var base = tape.unsafe_offset(UH_WORDS)
    var d = word_int(base[unsafe_offset=AT_D])
    var found = _ask_row(tape, state, ASK_VALUE_GRAD if want_grad else ASK_VALUE, x)
    if found < 0:
        if want_grad:
            for e in range(d):  # small-loop(the gradient's words)
                g[unsafe_offset=e] = Float32(0.0)
        return Float32(0.0)
    var answer = base.unsafe_offset(AT_HEAD + found * ask_row_words(d, word_int(base[unsafe_offset=AT_ANSWER])) + 1 + 2 * d)
    if want_grad:
        for e in range(d):  # small-loop(the gradient's words)
            g[unsafe_offset=e] = answer[unsafe_offset=1 + e]
    return answer[unsafe_offset=0]


@always_inline
def ask_pending(state: UF32P) -> Int:
    """A finished run's ASK_* word."""
    return word_int(state[unsafe_offset=AS_STATE])


@always_inline
def ask_hand_out(state: UF32P, d: Int, point: UF32P) -> Int:
    """A pending run's point into `point` (d words: an output of the operation that the solve does not hold its own
    numbers in carries it to the rounds); the ask's kind."""
    for e in range(d):  # small-loop(the point's words)
        point[unsafe_offset=e] = state[unsafe_offset=AS_POINT + e]
    return word_int(state[unsafe_offset=AS_KIND])


@always_inline
def ask_pending_row(state: UF32P) -> Int:
    """The row a pending ask's answer takes: 0 for the first evaluation of an iteration."""
    return word_int(state[unsafe_offset=AS_ROW])


# ---------------------------------------------------------------- the host's side: a tape's first words, its rows' places


@always_inline
def ask_row_at(d: Int, answer: Int, row: Int) -> Int:
    """The word of a tape at which row `row` begins: its kind; its point at the next word, its answer 1 + 2 d on."""
    return UH_WORDS + AT_HEAD + row * ask_row_words(d, answer)


def ask_tape_begin(d: Int, outputs: Int, answer: Int, rows: Int, second: Bool = False) -> List[Float32]:
    """The tape of a problem of d variables whose program answers `outputs` words, with room for `rows` rows of
    `answer` answer words and none made yet (zeros: the cells make the rows). Once a problem. `second` (lane w1401): the
    family's rounds answer an ASK_SECOND (usermodel/asked_vector.mojo), the product with the program's second derivative,
    which the cells then ask where an exact Hessian's product is wanted (`ask_exact`)."""
    var tape = List[Float32](length=ask_tape_words(d, answer, rows), fill=Float32(0.0))
    tape[UH_MAGIC] = int_word(UM_MAGIC)
    tape[UH_VERSION] = int_word(UM_VERSION)
    tape[UH_NINST] = int_word(0)
    # (the objective's scratch in a body's workspace, 2 S words, is not read: one word)
    tape[UH_SLOTS] = int_word(1)
    tape[UH_D] = int_word(d)
    tape[UH_NIN] = int_word(0)
    tape[UH_INST] = int_word(UH_WORDS)
    tape[UH_CONST] = int_word(UH_WORDS)
    tape[UH_NCONST] = int_word(AT_HEAD + rows * ask_row_words(d, answer))  # (its rows are its block's words)
    tape[UH_OUT] = int_word(-1)
    tape[UH_OUTN] = int_word(outputs)
    tape[UH_OUT_ROWS] = int_word(1)
    tape[UH_OUT_COLS] = int_word(outputs)
    tape[UH_WORDS + AT_NAN] = _nd_nan()
    tape[UH_WORDS + AT_D] = int_word(d)
    tape[UH_WORDS + AT_ANSWER] = int_word(answer)
    tape[UH_WORDS + AT_ANSWERED] = int_word(0)
    tape[UH_WORDS + AT_ROOM] = int_word(rows)
    if second:  # (the word of zeros that stands there says no; it is written for a family that answers one alone)
        tape[UH_WORDS + AT_SECOND] = int_word(1)
    return tape^


@always_inline
def ask_exact(tape: UF32P) -> Bool:
    """Whether the rounds of this tape's family answer a product with the program's second derivative (AT_SECOND): one
    word read a product of an asking instance. The rounds clear it where the replay refuses such a product (a rule that
    cannot be differentiated in its inputs), and the cells then take the difference of two gradients, as before lane
    w1401."""
    return word_int(tape[unsafe_offset=UH_WORDS + AT_SECOND]) != 0

# (lane w1252: `ask_tape_row`, which built a row on the host from a point and an answer brought there, is deleted with
# its one caller's use: the cell that asks makes the row (`_ask_row`) and the replay writes the answer into it.)
