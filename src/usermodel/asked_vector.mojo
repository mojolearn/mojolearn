# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ASKING EVALUATOR OF A VECTOR PROGRAM (lane w1255, 2026-12-31): what usermodel/asked.mojo's `ask_value_grad` is for a
scalar program, for one of m output words. The tape, the state, the check and the rule of a run are that file's.

  ask_outputs    the m words of the output (`um_outputs` of a program that has no plan): an ASK_VALUE
  ask_pull       J^T u for a cotangent u of the caller's: ASK_PULL. Its row holds u in the direction's words, so m <= d,
                 and u is compared when the row is read, as the point is
  ask_jacobian   J by rows: ASK_JACOBIAN, whose answer is the m words of the output, then the m rows of d words

Each answers zeros where the tape has no answer, as `ask_value_grad` does; its caller leaves before it keeps anything.

CARE: compiled into a kernel only where a body is instantiated with `ASKS`. No launch, no allocation, no state.
UNSAFE MEMORY OPERATIONS: the pointers are the body's (the family's form: usermodel/eval.mojo)."""
from usermodel.arith import UF32P, int_word, word_int
from usermodel.asked import (
    AS_CURSOR, AS_ROW, AS_STATE, ASK_DIVERGED, ASK_PENDING, ASK_VALUE, AT_ANSWER, AT_D, AT_HEAD, _ask_row, ask_row_words,
)
from usermodel.words import UH_WORDS

#: J^T u: `AT_ANSWER` >= d
comptime ASK_PULL = 5
#: the output, then J by rows: `AT_ANSWER` >= m + m d
comptime ASK_JACOBIAN = 6
#: J v (lane w1261): `AT_ANSWER` >= m
comptime ASK_PUSH = 7
#: H v of a program of one number (lane w1401): `AT_ANSWER` >= d + 1
comptime ASK_SECOND = 8


@always_inline
def _row(tape: UF32P, row: Int) -> UF32P:
    """Row `row` of the tape, its kind's word first."""
    var base = tape.unsafe_offset(UH_WORDS)
    return base.unsafe_offset(AT_HEAD + row * ask_row_words(word_int(base[unsafe_offset=AT_D]),
                                                            word_int(base[unsafe_offset=AT_ANSWER])))


@always_inline
def _take(tape: UF32P, found: Int, d: Int, first: Int, dst: UF32P, count: Int):
    """`count` words of row `found`'s answer from word `first` on into dst; zeros where there is no row."""
    if found < 0:
        for e in range(count):  # small-loop(an answer's words)
            dst[unsafe_offset=e] = Float32(0.0)
        return
    var answer = _row(tape, found).unsafe_offset(1 + 2 * d + first)
    for e in range(count):  # small-loop(an answer's words)
        dst[unsafe_offset=e] = answer[unsafe_offset=e]


@always_inline
def ask_outputs(tape: UF32P, state: UF32P, x: UF32P, dst: UF32P, m: Int):
    """The program's m output words at x into dst (module note)."""
    var d = word_int(tape[unsafe_offset=UH_WORDS + AT_D])
    _take(tape, _ask_row(tape, state, ASK_VALUE, x), d, 0, dst, m)


@always_inline
def ask_jacobian(tape: UF32P, state: UF32P, x: UF32P, dst: UF32P, m: Int):
    """J at x into dst, m rows of d words."""
    var d = word_int(tape[unsafe_offset=UH_WORDS + AT_D])
    _take(tape, _ask_row(tape, state, ASK_JACOBIAN, x), d, m, dst, m * d)


@always_inline
def ask_pull(tape: UF32P, state: UF32P, x: UF32P, u: UF32P, dst: UF32P, m: Int):
    """J^T u at x into dst (d words), u of m <= d words."""
    var d = word_int(tape[unsafe_offset=UH_WORDS + AT_D])
    var found = _ask_row(tape, state, ASK_PULL, x)
    if found >= 0:
        var held = _row(tape, found).unsafe_offset(1 + d)
        var same = True
        for e in range(m):  # small-loop(the cotangent's words: THE CHECK)
            same = same and word_int(held[unsafe_offset=e]) == word_int(u[unsafe_offset=e])
        if not same:
            state[unsafe_offset=AS_STATE] = int_word(ASK_DIVERGED)
            found = -1
    elif (word_int(state[unsafe_offset=AS_STATE]) == ASK_PENDING
            and word_int(state[unsafe_offset=AS_ROW]) == word_int(state[unsafe_offset=AS_CURSOR]) - 1):
        # this call is the pending one (a later one of the run has counted on): its row takes the cotangent
        var made = _row(tape, word_int(state[unsafe_offset=AS_ROW])).unsafe_offset(1 + d)
        for e in range(m):  # small-loop(the cotangent's words)
            made[unsafe_offset=e] = u[unsafe_offset=e]
    _take(tape, found, d, 0, dst, d)


@always_inline
def ask_push(tape: UF32P, state: UF32P, x: UF32P, v: UF32P, dst: UF32P, m: Int):
    """J v at x into dst (m words), v a direction of d words (lane w1261: the door's double pull,
    autograd/program_slots_push.mojo). The row holds v in the direction's words, compared when the row is read, as
    `ask_pull`'s cotangent is; `AT_ANSWER` >= m."""
    _ask_along(tape, state, ASK_PUSH, x, v, dst, m)


@always_inline
def ask_second(tape: UF32P, state: UF32P, x: UF32P, v: UF32P, dst: UF32P):
    """H v at x into dst (d words), H the second derivative of a program of ONE number and v a direction of d words
    (lane w1401: usermodel/replay.mojo `second_slots`, the gradient of the recorded pull). The row is `ask_push`'s: v in
    the direction's words, compared when the row is read; `AT_ANSWER` >= d + 1 (the product, then the program's value,
    which nobody reads). Asked only of a tape whose rounds answer it (usermodel/asked.mojo `ask_exact`)."""
    _ask_along(tape, state, ASK_SECOND, x, v, dst, word_int(tape[unsafe_offset=UH_WORDS + AT_D]))


@always_inline
def _ask_along(tape: UF32P, state: UF32P, kind: Int, x: UF32P, v: UF32P, dst: UF32P, m: Int):
    """The ask of kind `kind` at x along the direction v, d words, whose answer's first m words go into dst: `ask_push`'s
    statements, which `ask_second` shares (one body; the kind is a constant of each caller)."""
    var d = word_int(tape[unsafe_offset=UH_WORDS + AT_D])
    var found = _ask_row(tape, state, kind, x)
    if found >= 0:
        var held = _row(tape, found).unsafe_offset(1 + d)
        var same = True
        for e in range(d):  # small-loop(the direction's words: THE CHECK)
            same = same and word_int(held[unsafe_offset=e]) == word_int(v[unsafe_offset=e])
        if not same:
            state[unsafe_offset=AS_STATE] = int_word(ASK_DIVERGED)
            found = -1
    elif (word_int(state[unsafe_offset=AS_STATE]) == ASK_PENDING
            and word_int(state[unsafe_offset=AS_ROW]) == word_int(state[unsafe_offset=AS_CURSOR]) - 1):
        # this call is the pending one: its row takes the direction
        var made = _row(tape, word_int(state[unsafe_offset=AS_ROW])).unsafe_offset(1 + d)
        for e in range(d):  # small-loop(the direction's words)
            made[unsafe_offset=e] = v[unsafe_offset=e]
    _take(tape, found, d, 0, dst, m)
