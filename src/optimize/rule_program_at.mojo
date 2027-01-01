# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM AT SOME POINTS, AS A STATED RULE WRITES IT (lane w1354; was differentiate/rules_propagate.mojo's own, and optimize/rules_robust.mojo reads it
too): its values y = f(held) + f'(held) (points - held), with the numbers it is given both as they move and as they stand.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _spread
from optimize.program_slopes import ProgramQuestion, ProgramSlopes, program_at_rows


struct ProgramAt(Movable):
    """A program at some points: the rows of numbers it is given, as they move and as they stand."""
    var program: String
    var slopes: ProgramSlopes
    var rows: Int
    var held: Int

    def __init__(out self, mut s: RuleStatement, program: String, points: Int, args: Int) raises:
        """`points` (count, n), then args' numbers, the same at every point."""
        self.program = program.copy()
        self.slopes = ProgramSlopes(program)
        self.rows = points
        if args >= 0:
            var k = s.p.shapes[args].count()
            var line = s.p.reshape(args, [1, k])
            self.rows = s.p.join([points, _spread(s.p, line, [s.p.dim(points, 0), k])], 1)
        self.held = s.hold(self.rows)

    def moved(self, mut s: RuleStatement, value: Int, slope: Int) raises -> Int:
        """(count, 1): `value` with the slopes (count, numbers) in the numbers the program is given."""
        var still = s.hold(value)
        var steep = s.hold(slope)
        var step = s.p.sub(self.rows, self.held)
        var part = s.p.sum(s.p.mul(steep, step), [1])
        return s.p.add(still, part)

    def one(self, mut s: RuleStatement, mut value: Int, mut slope: Int) raises:
        """Of a program of one value: it, (count, 1), and its slopes, (count, numbers), as they stand."""
        value = program_at_rows(s.p, self.program, self.held, 1)
        slope = program_at_rows(s.p, self.slopes.slopes(0, 0, self.slopes.numbers), self.held, self.slopes.numbers)

    def values(self, mut s: RuleStatement) raises -> Int:
        """(count, values)."""
        var count = s.p.dim(self.rows, 0)
        var numbers = self.slopes.numbers
        var many = self.slopes.values
        var columns = List[Int]()
        if self.slopes.called.byte_length() > 0:
            var asked = ProgramQuestion(s.p, self.slopes.called, self.held, many)
            for i in range(many):  # small-loop(the program's values)
                var slope = s.p.reshape(s.p.narrow(asked.slopes, 1, i, 1), [count, numbers])
                columns.append(self.moved(s, s.p.narrow(asked.values, 1, i, 1), slope))
            return s.p.join(columns, 1)
        var found = program_at_rows(s.p, self.program, self.held, many)
        for i in range(many):  # small-loop(as above)
            var slope = program_at_rows(s.p, self.slopes.slopes(i, 0, numbers), self.held, numbers)
            columns.append(self.moved(s, s.p.narrow(found, 1, i, 1), slope))
        return s.p.join(columns, 1)

    def bent(self, mut s: RuleStatement, weights: Int, n: Int, mut curve: Int, mut turned: Int) raises:
        """Of a program of one value, summed over the points with the `weights` (count, 1), which stand: its second derivatives in its first n numbers,
        `curve` (n, n), as they stand; and the change of its slopes in them, `turned` (n, 1), which is 0 and moves with every number of the points. n
        evaluations of a derived program's own derivative."""
        var numbers = self.slopes.numbers
        var inner = ProgramSlopes(self.slopes.slopes(0, 0, n))
        var step = s.p.sub(self.rows, self.held)
        var across = s.p.transpose(weights)
        var lines = List[Int]()
        var cells = List[Int]()
        for j in range(n):  # small-loop(the numbers asked)
            var slope = s.hold(program_at_rows(s.p, inner.slopes(j, 0, numbers), self.held, numbers))
            lines.append(s.p.matmul(across, s.p.narrow(slope, 1, 0, n)))
            var part = s.p.sum(s.p.mul(slope, step), [1])
            cells.append(s.p.matmul(across, part))
        curve = s.p.join(lines, 0)
        turned = s.p.join(cells, 0)

    def jacobian(self, mut s: RuleStatement, n: Int) raises -> Int:
        """(values, n) at the one point, in the first n numbers."""
        var numbers = self.slopes.numbers
        var lines = List[Int]()
        for i in range(self.slopes.values):  # small-loop(the program's values)
            var derived = self.slopes.slopes(i, 0, n)
            var found = program_at_rows(s.p, derived, self.held, n)
            var inner = ProgramSlopes(derived)
            var cells = List[Int]()
            for j in range(n):  # small-loop(the numbers asked)
                var slope = program_at_rows(s.p, inner.slopes(j, 0, numbers), self.held, numbers)
                cells.append(self.moved(s, s.p.narrow(found, 1, j, 1), slope))
            lines.append(s.p.join(cells, 1))
        return s.p.join(lines, 0)
