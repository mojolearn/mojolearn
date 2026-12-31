# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF A VECTOR PROGRAM THAT CALLS THE LIBRARY (lane w1255, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): the one service every solver family asks for J^T u and for J. The program is replayed where its point lies
(usermodel/replay.mojo, THE CONTRACT); a program without a function node keeps its plan and its forward sweeps
(usermodel/eval.mojo) and never comes here.

  value     the program's m output words at a point of n variables
  pull      J^T u for a cotangent u of m words, with the value: the program's own backward, seeded with u
  jacobian  J, one row an output word, with the value: m pulls, each written where its row belongs

  push      J v for a direction v of n words, with the value (lane w1261): the pull of the pull
  columns   J by columns, n pushes with unit directions on one replay: where the variables are few and the outputs many

PULLS AND PUSHES. A function's derivative is its rule, a backward program; no function has a forward rule. The door's
double pull (autograd/program_slots_push.mojo) runs that program as recorded operations and differentiates it once more,
so a program whose rules are built of operations with a recorded derivative has J v too; one that is not is refused in
the session's words, and J then costs its rows (`by_columns` says which is cheaper by the counts; the family tries the
columns once a solve and keeps what it learnt).

THE UNIT COTANGENTS are one window of 2 m words (`pull_window`): zeros but for word m, which is 1. The cotangent of row e
begins at word m - e, so no word is written between two pulls.

WHAT A FAMILY KEEPS ALIVE: what the replay's contract says, and the window and the args as long as this value.

CARE: once a solve: the session, the program, the window's upload (the family's). Once a value, a pull or a Jacobian: one
call of the replay's door (`evaluate_slots`, `pull_slots`). State: none beyond the replay's own. UNSAFE MEMORY OPERATIONS: none (the addresses are the family's words)."""
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from usermodel.arith import int_word
from usermodel.replay import Lent, ProgramReplay
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS,
    UH_VERSION, UH_WORDS, UM_MAGIC, UM_VERSION,
)


def pull_window(m: Int) -> List[Float32]:
    """The words the unit cotangents of m outputs are read from (module note)."""
    var words = List[Float32](length=2 * m, fill=Float32(0.0))
    words[m] = Float32(1.0)
    return words^


def replayed_plan(d: Int, outputs: Int) -> List[Float32]:
    """The header that stands where the plan of a replayed program of d variables would: no instruction, no input, and as
    many values as the program answers, of which the output is the first: whoever reads the plan's output reads the words
    a replay left at the beginning of the values."""
    var plan = List[Float32](length=UH_WORDS, fill=Float32(0.0))
    plan[UH_MAGIC] = int_word(UM_MAGIC)
    plan[UH_VERSION] = int_word(UM_VERSION)
    plan[UH_NINST] = int_word(0)
    plan[UH_SLOTS] = int_word(max(outputs, 1))
    plan[UH_D] = int_word(d)
    plan[UH_NIN] = int_word(0)
    plan[UH_INST] = int_word(UH_WORDS)
    plan[UH_CONST] = int_word(UH_WORDS)
    plan[UH_NCONST] = int_word(0)
    plan[UH_OUT] = int_word(0)
    plan[UH_OUTN] = int_word(outputs)
    plan[UH_OUT_ROWS] = int_word(1)
    plan[UH_OUT_COLS] = int_word(outputs)
    return plan^


struct ProgramDerivatives(Movable):
    """A saved program in a session of its own, with its pulls (module note). `close` on every way out."""

    var replay: ProgramReplay
    var n: Int  # the variables
    var m: Int  # the output's words
    var args: Lent
    var window: Lent

    def __init__(out self, path: String, where: String, n: Int, data: Int = 0) raises:
        """The program saved at `path`, whose n variables are its first inputs, whole, behind `data` inputs that are
        not (curve_fit's xdata: 1). `where` names the public function in a refusal."""
        self.replay = ProgramReplay(path, where)
        self.n = n
        self.m = self.replay.outputs
        self.args = Lent(0, 0)
        self.window = Lent(0, 0)
        try:
            self.replay.variables_are(n, data)
        except problem:
            self.replay.close()
            raise problem^

    def lent(mut self, args: Lent, window: Lent):
        """Where the inputs that are no variable stand, one behind another, and `pull_window`'s words. Before a value."""
        self.args = args
        self.window = window

    def value(mut self, point: Lent, value: Lent) raises:
        """The m words of the output at `value`."""
        var args = self.args
        var window = self.window
        self.replay.evaluate_slots(point, args, value, value, window, False)

    def pull(mut self, point: Lent, cotangent: Lent, value: Lent, dst: Lent) raises:
        """J^T u at `dst` (n words) for the m words u at `cotangent`; the output at `value`."""
        var args = self.args
        self.replay.pull_slots(point, args, value, cotangent, dst, 0, 0, 1)

    def jacobian(mut self, point: Lent, value: Lent, rows: Lent, stride: Int) raises:
        """J at `rows`: row e, n words, begins e `stride` words on; the output at `value`."""
        var args = self.args
        var units = Lent(self.window.base, self.window.at + self.m)  # (row 0's; each next one a word before it)
        self.replay.pull_slots(point, args, value, units, rows, -1, stride, self.m)

    def push(mut self, point: Lent, direction: Lent, value: Lent, dst: Lent) raises:
        """J v at `dst` (m words) for the n words v at `direction`; the output at `value` (lane w1261: the door's
        double pull; refused in the session's words where a rule of the program is first order alone)."""
        var args = self.args
        self.replay.push_slots(point, args, value, direction, dst, 0, 0, 1)

    def by_columns(self) -> Bool:
        """Whether a Jacobian of this program is cheaper by its columns (n products J e_j on one replay) than by its
        rows (m pulls on one replay), FROM THE COUNTS ALONE: both forms make the replay once; the columns add the
        recorded pull and n backwards through it, each about two pulls' work, the rows m pulls: so where 2 n + 1 < m.
        A family asks once a solve and keeps the answer; it falls back on the rows where the first `columns` is
        refused (a rule that is first order alone)."""
        return 2 * self.n + 1 < self.m

    def columns(mut self, point: Lent, value: Lent, cols: Lent, units: Lent) raises:
        """J BY COLUMNS at `cols`: column j, the m words dF / dx_j, begins j * m words on (J's transpose, row-major);
        the output at `value`. `units`: `pull_window(n)`'s words, as the family lent them (zeros but for word n)."""
        var args = self.args
        var first = Lent(units.base, units.at + self.n)  # (direction 0's; each next one a word before it)
        self.replay.push_slots(point, args, value, first, cols, -1, self.m, self.n)

    def count_crossed(self) raises:
        """Once a solve, after its last evaluation: what the program's own function nodes moved between the host and the
        device at a replay is noted on the process's hand-off counter, which the record of a session that runs the solve
        as a node reads (as optimize/asked_run.mojo THE COUNT). Nothing in a CPU library."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            for _ in range(self.replay.crossed()):  # small-loop(the transfers of one replay's function nodes)
                lent_home_counted()

    def close(mut self):
        """The program and its session freed; never raises."""
        self.replay.close()
