# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CONSTRAINED BODY ASKS OF PROGRAMS THAT CALL THE LIBRARY (lane w1254, 2026-12-31): the cells between a solver's
body and usermodel/asked.mojo where a problem has more than its objective, or an objective that calls nothing beside a
constraint that does.

  AskedPrograms     where a problem's three programs keep their states and tapes, and what a body asks of them together:
                    `begin`, `resumes`, `boundary`, `ended`
  rules_objective   the objective: asked where its kind is OBJ_ASKED, else optimize/objective_body.mojo's
  ask_rule_values   a constraint program's rows at a point: sign c[pick] + added for each row, c the program's values
  ask_rule_slopes   the same rows' coefficients where the program answers ONE value: its gradient, one ask

THREE STATES A PROBLEM (usermodel/asked.mojo THE STATE), objective, equalities, inequalities, in this order: the first with
the body's saved arrays behind it, the other two without. Each program counts its own evaluations and has its own tape. A
run may meet a pending evaluation of two programs AT ONE POINT (both are then replayed in one round); a body never
evaluates at a point that depends on an answer that is pending: it leaves first (`ended`). A saved step spends the rows of
every tape, of a program too that no evaluation has reached since (`boundary` empties them: one program's pending ask
leaves the others' rows of the step before standing, and the next run would read them for its own).

THE ROW TABLE of an asked constraint, where its plan would stand (float32 words): the program's values, then 3 words a row:
the value the row reads, its sign, the number added. minimize's eq_constraint and ineq_constraint have the plain table
(value r, 1, 0); a NonlinearConstraint's limits are the rows' signs and numbers (optimize/value_objects.mojo).

CARE: compiled into the asking instances alone (`comptime if ASKS`). No launch, no allocation, no state."""
from checks.numerics import _nd_add, _nd_mul
from optimize.linalg_body import PF
from optimize.objective_body import opt_objective
from optimize.usermodel_objective import OBJ_ASKED, asked_objective
from usermodel.arith import int_word, word_int
from usermodel.asked import (
    ASK_RUNNING, ASK_VALUE, ASK_VALUE_GRAD, AT_ANSWER, AT_ANSWERED, _ask_row, ask_boundary, ask_pending, ask_resumes,
    ask_row_at, ask_run_begins,
)
from usermodel.words import UH_WORDS

#: the row table: its first row, a row's words
comptime RT_ROWS = 1
comptime RT_LEN = 3
#: a problem's programs
comptime ASKED_OBJECTIVE = 0
comptime ASKED_EQ = 1
comptime ASKED_IQ = 2


struct AskedPrograms(Copyable, Movable):
    """Where the states and the tapes of one problem's programs stand among the words `s` of its run (optimize/asked_cells.mojo
    lays them), and which of the programs are asked (bit k of `on`). Whole numbers alone: every method is handed `s`. The
    instances that ask nothing are given one made empty, which they never read."""

    var on: Int
    var state: Int     # program 0's state; the others' stand `others` on, `each` words apart
    var others: Int
    var each: Int
    var tape: Int      # each program's tape
    var tape_eq: Int
    var tape_iq: Int

    @always_inline
    def __init__(out self):
        self.on = 0
        self.state = 0
        self.others = 0
        self.each = 0
        self.tape = 0
        self.tape_eq = 0
        self.tape_iq = 0

    @always_inline
    def asks(self, k: Int) -> Bool:
        """Whether program k calls the library: its tape is read, not a plan."""
        return (self.on >> k) & 1 != 0

    @always_inline
    def state_of(self, s: PF, k: Int) -> PF:
        if k == 0:
            return s.unsafe_offset(self.state)
        return s.unsafe_offset(self.others + (k - 1) * self.each)

    @always_inline
    def tape_of(self, s: PF, k: Int) -> PF:
        var at = self.tape
        if k == ASKED_EQ:
            at = self.tape_eq
        elif k == ASKED_IQ:
            at = self.tape_iq
        return s.unsafe_offset(at)

    @always_inline
    def begin(self, s: PF):
        """A run of the problem begins."""
        for k in range(3):  # small-loop(the three programs)
            ask_run_begins(self.state_of(s, k))

    @always_inline
    def resumes(self, s: PF) -> Bool:
        """Whether a step is saved: the run begins there."""
        return ask_resumes(self.state_of(s, 0))

    @always_inline
    def ended(self, s: PF) -> Bool:
        """Whether an evaluation of any of the programs is pending (or its run diverged): the body leaves."""
        for k in range(3):  # small-loop(the three programs)
            if ask_pending(self.state_of(s, k)) != ASK_RUNNING:
                return True
        return False

    @always_inline
    def boundary(self, s: PF, mark: Int) -> Bool:
        """`ask_boundary` of the three programs at one place of the body, one answer for all: each is always asked with the
        others and by the same mark. True: a new step, whose saving is the caller's; no tape holds a row of it yet."""
        var fresh = ask_boundary(self.state_of(s, 0), mark)
        for k in range(1, 3):  # small-loop(the constraints' programs)
            _ = ask_boundary(self.state_of(s, k), mark)
        if fresh:
            for k in range(3):  # small-loop(the three programs)
                if self.asks(k):
                    self.tape_of(s, k)[unsafe_offset=UH_WORDS + AT_ANSWERED] = int_word(0)
        return fresh


@always_inline
def rules_objective[ASKS: Bool](kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, want_grad: Bool,
                                tmp: PF) -> Float32:
    """`opt_objective` of any objective; in an asking instance one whose program calls the library is asked (A its tape, b
    its state)."""
    comptime if ASKS:
        if kind == OBJ_ASKED:
            return asked_objective(A, b, x, g, want_grad)
    return opt_objective(kind, x, n, A, b, m, alpha, g, want_grad, tmp)


@always_inline
def _answer_at(tape: PF, n: Int, row: Int) -> PF:
    """The answer's words of a row of the tape."""
    var answer = word_int(tape[unsafe_offset=UH_WORDS + AT_ANSWER])
    return tape.unsafe_offset(ask_row_at(n, answer, row) + 1 + 2 * n)


@always_inline
def ask_rule_values(tape: PF, state: PF, table: PF, rows: Int, x: PF, n: Int, dst: PF):
    """The rows' values at x; zeros where the tape has no answer."""
    var found = _ask_row(tape, state, ASK_VALUE, x)
    if found < 0:
        for r in range(rows):  # small-loop(over the rows)
            dst[unsafe_offset=r] = Float32(0)
        return
    var c = _answer_at(tape, n, found)
    for r in range(rows):  # small-loop(over the rows)
        var row = table.unsafe_offset(RT_ROWS + r * RT_LEN)
        dst[unsafe_offset=r] = _nd_add(_nd_mul(row[unsafe_offset=1], c[unsafe_offset=Int(row[unsafe_offset=0])]), row[unsafe_offset=2])


@always_inline
def ask_rule_slopes(tape: PF, state: PF, table: PF, rows: Int, x: PF, n: Int, C: PF):
    """The rows' coefficients at x (n words each) of a program of ONE value, by its gradient; zeros where the tape has no
    answer."""
    var found = _ask_row(tape, state, ASK_VALUE_GRAD, x)
    if found < 0:
        for e in range(rows * n):  # small-loop(over the rows' words)
            C[unsafe_offset=e] = Float32(0)
        return
    var g = _answer_at(tape, n, found).unsafe_offset(1)
    for r in range(rows):  # small-loop(over the rows)
        var sign = table[unsafe_offset=RT_ROWS + r * RT_LEN + 1]
        for j in range(n):  # small-loop(over the variables)
            C[unsafe_offset=r * n + j] = _nd_mul(sign, g[unsafe_offset=j])


@always_inline
def ask_one_value(table: PF) -> Bool:
    """Whether the asked program of a row table answers one value (`ask_rule_slopes` serves it)."""
    return table[unsafe_offset=0] == Float32(1)
