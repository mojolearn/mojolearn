# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM AT SOME POINTS, AS A STATED RULE WRITES IT (lane w1354; was differentiate/rules_propagate.mojo's own, and optimize/rules_robust.mojo reads it
too): its values y = f(held) + f'(held) (points - held), with the numbers it is given both as they move and as they stand.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _spread
from optimize.program_slopes import ProgramQuestion, ProgramSlopes, program_at_rows

#: the numbers of one evaluation of `ProgramAt.bent`'s program at many places: 2^26, 256 MiB
comptime _ROOM = 1 << 26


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
        `curve` (n, n), as they stand; and the change of its slopes in them, `turned` (n, 1), which is 0 and moves with every number of the points. ONE
        derived program, the slopes' own derivative along a direction that is a further input, at every point along every e_j (lane w1432: it was a program a
        number): as many directions an evaluation as _ROOM numbers hold, one at least."""
        var numbers = self.slopes.numbers
        var count = s.p.dim(self.rows, 0)
        var along = ProgramSlopes(self.slopes.slopes(0, 0, n)).slopes_weighed(0, numbers)
        var step = s.p.reshape(s.p.sub(self.rows, self.held), [count, 1, numbers])
        var share = s.p.reshape(weights, [count, 1, 1])
        var still = s.p.reshape(self.held, [count, 1, numbers])
        var every = s.p.pattern(n, RULE_EQ)
        var most = max(_ROOM // (count * (numbers + n)), 1)
        var lines = List[Int]()
        var cells = List[Int]()
        var first = 0
        while first < n:  # driver-loop: over the blocks of directions, once per binding
            var many = min(most, n - first)
            var ways = s.p.reshape(s.p.narrow(every, 0, first, many), [1, many, n])
            var places = s.p.join([_spread(s.p, still, [count, many, numbers]), _spread(s.p, ways, [count, many, n])], 2)
            var found = program_at_rows(s.p, along, s.p.reshape(places, [count * many, numbers + n]), numbers)
            var slope = s.hold(s.p.mul(s.p.reshape(found, [count, many, numbers]), share))
            lines.append(s.p.reshape(s.p.sum(s.p.narrow(slope, 2, 0, n), [0]), [many, n]))
            cells.append(s.p.reshape(s.p.sum(s.p.mul(slope, step), [0, 2]), [many, 1]))
            first += many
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
