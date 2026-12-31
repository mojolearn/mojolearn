# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ASKING EVALUATOR (lane w1245, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the second implementation
of what a solver's body asks of a user's program. The first is usermodel/eval.mojo, which runs the program's plan inside
the solver's kernel. A program that calls a function of the library (a `Session.function` node) has no plan: a function
is a whole call of the library, with launches of its own. So the body is handed THE ANSWERS instead.

HOW. A solver's body is deterministic: given the same answers it asks the same points in the same order. A solve is
therefore run again and again from its start, each time with one more answer (the rounds: optimize/asked_run.mojo). In
a run, the cells below answer evaluation k from row k of the problem's TAPE. At the first evaluation the tape has no row
for, the point is kept in the problem's STATE words and every evaluation from there on answers zeros: a zero value and a
zero gradient stop a descent method at once, and whatever such a run writes is thrown away. Between two runs the program
is replayed at the kept point (usermodel/replay.mojo) and its answer becomes one more row.

THE TAPE of a problem (float32 words, read only here; whole numbers as bit patterns, usermodel/arith.mojo `int_word`):
    a plan's header, UH_WORDS words, of NO instruction and NO input, whose output is constant word 0 (AT_NAN). The
        operations size and send the block as they do a plan (optimize/usermodel_objective.mojo `user_data_words`,
        `user_variables`, `user_scratch`), and the plain evaluator, handed a tape by a mistake, answers NaN and writes
        nothing
    AT_NAN        a NaN
    AT_D          the words of a point (the program's variables)
    AT_ANSWER     the answer words a row holds
    AT_ANSWERED   the rows the tape holds
    rows          from AT_HEAD on, `ask_row_words` each: [the ask's kind | the point, d | the direction, d | the answer]
THE STATE of a problem (ASK_STATE words + 2 d, zero when a run begins, written here):
    AS_CURSOR     the evaluations this run has made
    AS_STATE      ASK_RUNNING, ASK_PENDING (the point and the kind are kept) or ASK_DIVERGED
    AS_KIND       the pending ask's kind
    then the pending point, d words, and its direction, d words

THE CHECK. A row is the answer of evaluation k only if evaluation k is the one the row records: its kind and the bits of
its point (and of its direction) are compared when it is read. A run that asks anything else is not the run the tape
was made by, and ends ASK_DIVERGED: its answers would be another point's. d compares an evaluation, on this route only.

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
comptime AT_HEAD = 4

# ---- the state's words
comptime AS_CURSOR = 0
comptime AS_STATE = 1
comptime AS_KIND = 2
comptime AS_POINT = 3

comptime ASK_RUNNING = 0
comptime ASK_PENDING = 1
comptime ASK_DIVERGED = 2

# ---- the kinds of an ask
#: the program's value at the point: `AT_ANSWER` >= the program's output words
comptime ASK_VALUE = 1
#: a scalar program's value, then its gradient in the point's words: `AT_ANSWER` >= 1 + d
comptime ASK_VALUE_GRAD = 2


@always_inline
def ask_row_words(d: Int, answer: Int) -> Int:
    """The words of one row of a tape."""
    return 1 + 2 * d + answer


@always_inline
def ask_state_words(d: Int) -> Int:
    """The words of a problem's state."""
    return AS_POINT + 2 * d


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
    var cursor = word_int(state[unsafe_offset=AS_CURSOR])
    state[unsafe_offset=AS_CURSOR] = int_word(cursor + 1)
    if word_int(state[unsafe_offset=AS_STATE]) != ASK_RUNNING:
        return -1
    if cursor < word_int(base[unsafe_offset=AT_ANSWERED]):
        var row = base.unsafe_offset(AT_HEAD + cursor * ask_row_words(d, word_int(base[unsafe_offset=AT_ANSWER])))
        var same = word_int(row[unsafe_offset=0]) == kind
        for e in range(d):  # small-loop(the point's words: THE CHECK)
            same = same and word_int(row[unsafe_offset=1 + e]) == word_int(x[unsafe_offset=e])
        if same:
            return cursor
        state[unsafe_offset=AS_STATE] = int_word(ASK_DIVERGED)
        return -1
    # the first evaluation the tape has no answer for: its point is kept for the replay
    state[unsafe_offset=AS_STATE] = int_word(ASK_PENDING)
    state[unsafe_offset=AS_KIND] = int_word(kind)
    for e in range(d):  # small-loop(the point's words)
        state[unsafe_offset=AS_POINT + e] = x[unsafe_offset=e]
        state[unsafe_offset=AS_POINT + d + e] = Float32(0.0)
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
def ask_hand_out(state: UF32P, d: Int, point: UF32P, direction: UF32P) -> Int:
    """A pending run's point into `point` and its direction into `direction` (d words each: an operation's own outputs
    carry them to the rounds); the ask's kind."""
    for e in range(d):  # small-loop(the point's words)
        point[unsafe_offset=e] = state[unsafe_offset=AS_POINT + e]
        direction[unsafe_offset=e] = state[unsafe_offset=AS_POINT + d + e]
    return word_int(state[unsafe_offset=AS_KIND])


# ---------------------------------------------------------------- the host's side: a tape under construction


def ask_tape_begin(d: Int, outputs: Int, answer: Int) -> List[Float32]:
    """The tape of a problem of d variables whose program answers `outputs` words, with no row yet. Once a problem."""
    var tape = List[Float32](length=UH_WORDS + AT_HEAD, fill=Float32(0.0))
    tape[UH_MAGIC] = int_word(UM_MAGIC)
    tape[UH_VERSION] = int_word(UM_VERSION)
    tape[UH_NINST] = int_word(0)
    # (a problem's scratch, 2 S words, is the state's: optimize/usermodel_objective.mojo `user_scratch`)
    tape[UH_SLOTS] = int_word((ask_state_words(d) + 1) // 2)
    tape[UH_D] = int_word(d)
    tape[UH_NIN] = int_word(0)
    tape[UH_INST] = int_word(UH_WORDS)
    tape[UH_CONST] = int_word(UH_WORDS)
    tape[UH_NCONST] = int_word(AT_HEAD)
    tape[UH_OUT] = int_word(-1)
    tape[UH_OUTN] = int_word(outputs)
    tape[UH_OUT_ROWS] = int_word(1)
    tape[UH_OUT_COLS] = int_word(outputs)
    tape[UH_WORDS + AT_NAN] = _nd_nan()
    tape[UH_WORDS + AT_D] = int_word(d)
    tape[UH_WORDS + AT_ANSWER] = int_word(answer)
    tape[UH_WORDS + AT_ANSWERED] = int_word(0)
    return tape^


def ask_tape_row(mut tape: List[Float32], kind: Int, point: List[Float32], at: Int, answer: List[Float32]) raises:
    """One more row: the ask of kind `kind` at the d words of `point` from `at` on, and its answer (the row's answer words
    it does not fill are zero). Once an evaluation of a problem."""
    var d = word_int(tape[UH_WORDS + AT_D])
    var room = word_int(tape[UH_WORDS + AT_ANSWER])
    if len(answer) > room:
        raise Error("RuntimeError: a program's answer holds " + String(len(answer)) + " words; its tape's rows hold "
                    + String(room))
    tape.append(int_word(kind))
    for e in range(d):  # small-loop(the point's words)
        tape.append(point[at + e])
    for _ in range(d):  # small-loop(the direction's words: none of these kinds has one)
        tape.append(Float32(0.0))
    for e in range(room):  # small-loop(the answer's words)
        tape.append(answer[e] if e < len(answer) else Float32(0.0))
    var rows = word_int(tape[UH_WORDS + AT_ANSWERED]) + 1
    tape[UH_WORDS + AT_ANSWERED] = int_word(rows)
    tape[UH_NCONST] = int_word(AT_HEAD + rows * ask_row_words(d, room))
