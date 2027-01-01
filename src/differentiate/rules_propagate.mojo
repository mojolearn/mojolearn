# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF propagate AND OF sparse_jacobian inside a recorded program.

propagate (22870), as its own formula (autograd/function_rule_state.mojo), in mean, cov and args:
  the points      mu + U L', U the deviates the call answers, which move with nothing, and L the Cholesky factor of cov's symmetric part
  the values      the program's at those points, with its slopes there (optimize/program_slopes.mojo): y = f(held) + f'(held) (points - held)
  the answers     the weighted sums of the values; for 'linear' f(mu) and J cov J', J's own slopes being the program's second derivatives (the
                  derived program of a derived program), one evaluation of it a number of J
A cov with a zero variance has a factor of its own in the function and none in linalg.cholesky: its gradient is refused there by the guard. A
program that calls functions of the library is asked a point at a time (`ProgramQuestion`) for the values alone: 'linear' serves the mean then.

sparse_jacobian (22871): of jac ONE call of differentiate.difference_vjp(of='jacobian') with the gradient where the pattern has an entry; of fun
the program's own slopes, as above. The pattern and the groups move nothing.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_NE, rule_mark
from autograd.function_rule_state import STATED_NO_RULE, RuleStatement, stated_beside, stated_checked, stated_close, stated_open, stated_reads_all
from autograd.function_rule_steps import _spread
from core.member_schema_types import SCHEMA_VALUE_BOOL, SchemaValue
from core.native_json_value import JsonDoc, json_member, json_write
from optimize.program_slopes import ProgramQuestion, ProgramSlopes, program_at_rows
from optimize.rule_arguments import rule_opened, rule_program_of

comptime PROPAGATE_RULE = 22870
comptime SPARSE_RULE = 22871
#: propagate's deviates among its outputs (core/schema/functions/differentiate_uncertain.json)
comptime _DEVIATES = 3
#: the numbers of J one rule writes out: each is one evaluation of a derived program
comptime _MOST_SLOPES = 1024


def _program(call: RuleCall) raises -> String:
    """The saved program of f, "" where it can not be read."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    return String("") if root < 0 else rule_program_of(doc, root, String("f"))


struct _At(Movable):
    """A program at some points as the rules write it: the rows of numbers it is given, as they move and as they stand."""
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

    def jacobian(self, mut s: RuleStatement, n: Int) raises -> Int:
        """(values, n) at the one point, in the first n numbers."""
        var numbers = self.slopes.numbers
        var lines = List[Int]()
        for i in range(self.slopes.values):  # small-loop(the program's values)
            var derived = self.slopes.slopes(i, 0, n)
            var found = program_at_rows(s.p, derived, self.held, n)
            var inner = ProgramSlopes(derived)
            var cells = List[Int]()
            for j in range(n):  # small-loop(the uncertain inputs)
                var slope = program_at_rows(s.p, inner.slopes(j, 0, numbers), self.held, numbers)
                cells.append(self.moved(s, s.p.narrow(found, 1, j, 1), slope))
            lines.append(s.p.join(cells, 1))
        return s.p.join(lines, 0)


# ================================================================================================ propagate


def propagate_points(call: RuleCall) -> Int:
    """The points of a call that is not linear; 0 of one that is."""
    var method = call.text("method", "linear")
    if method == "unscented":
        return 2 * call.in_shapes[call.array("mean")].count() + 1
    return call.whole("size", 1024) if method == "monte_carlo" else 0


def propagate_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    var points = propagate_points(call)
    if points > 0:
        outputs.append(_DEVIATES)
        dims.append([points, call.in_shapes[call.array("mean")].count()])


def propagate_admits(call: RuleCall) raises -> Bool:
    return call.array("mean") >= 0 and call.array("cov") >= 0 and call.output < _DEVIATES and stated_reads_all(call, True)


def _weighted(mut s: RuleStatement, points: Int, first: Float64, other: Float64) raises -> Int:
    """(points, 1): a weight a point."""
    return s.p.join([s.p.full([1, 1], Float32(first)), s.p.full([points - 1, 1], Float32(other))], 0)


def propagate_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The answer `call.output` (module note), -1: no rule for these arguments."""
    var program = _program(call)
    if program.byte_length() == 0:
        return -1
    var mean = s.arg(String("mean"))
    var n = s.p.shapes[mean].count()
    var cov = s.p.reshape(s.arg(String("cov")), [n, n])
    var points = propagate_points(call)
    var row = s.p.reshape(mean, [1, n])
    if points == 0:
        var at = _At(s, program, row, s.arg(String("args")))
        var m = at.slopes.values
        if call.output == 0:
            var made = at.values(s)
            stated_checked(s, made, s.answer)
            return stated_beside(s, made)  # (to first order the mean does not move with cov: its gradient there is 0)
        if at.slopes.called.byte_length() > 0 or m * n > _MOST_SLOPES:
            return -1
        var j = at.jacobian(s, n)
        if call.output == 2:
            stated_checked(s, j, s.answer)
            return stated_beside(s, j)
        var half = s.p.matmul(j, s.p.scale(s.p.add(cov, s.p.transpose(cov)), Float32(0.5)))
        var spread = s.p.matmul(half, s.p.transpose(j))
        stated_checked(s, spread, s.answer)
        return spread
    if call.output > 1:
        return -1
    var lower = SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
    var whole = s.p.scale(s.p.add(cov, s.p.transpose(cov)), Float32(0.5))
    var factor = s.call_with(String("linalg.cholesky"), [String("a")], [whole], [String("lower")], [lower.copy()], [n, n])
    var deviates = s.hold(s.p.reshape(s.others[0], [points, n]))
    var at = _At(s, program, s.p.add(row, s.p.matmul(deviates, s.p.transpose(factor))), s.arg(String("args")))
    var values = at.values(s)
    var centre = 1.0 / Float64(points)
    var other = centre
    var centre_cov = 1.0 / Float64(points - 1)
    var other_cov = centre_cov
    if call.text("method", "linear") == "unscented":
        # (propagate_entry.mojo `_weights`)
        var alpha = call.real("alpha", 1.0)
        var reach = alpha * alpha * (Float64(n) + call.real("kappa", 0.0))
        centre = 1.0 - Float64(n) / reach
        other = 0.5 / reach
        centre_cov = centre + (1.0 - alpha * alpha + call.real("beta", 2.0))
        other_cov = other
    var shares = _weighted(s, points, centre, other)
    var middle = s.p.matmul(s.p.transpose(shares), values)  # (1, m)
    if call.output == 0:
        stated_checked(s, middle, s.answer)
        return middle
    var apart = s.p.sub(values, middle)
    var weights = _weighted(s, points, centre_cov, other_cov)
    var spread = s.p.matmul(s.p.transpose(s.p.mul(apart, weights)), apart)
    stated_checked(s, spread, s.answer)
    return spread


# ================================================================================================ sparse_jacobian


def _sparse_values(call: RuleCall, mut r: RuleBuild, program: String) raises -> Bool:
    """fun's gradient, for the backward's program and the guard's."""
    var outputs = List[Int]()
    var dims = List[List[Int]]()
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, outputs, dims)
        var x = s.arg(String("x"))
        var at = _At(s, program, s.p.reshape(x, [1, s.p.shapes[x].count()]), s.arg(String("args")))
        var made = at.values(s)
        stated_checked(s, made, s.answer)
        try:
            stated_close(call, r, s, made)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def sparse_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The programs of sparse_jacobian (module note). False: none for these arguments."""
    var x_at = call.array("x")
    var args_at = call.array("args")
    var pattern_at = call.array("sparsity")
    var program = _program(call)
    if call.output > 1 or x_at < 0 or pattern_at < 0 or program.byte_length() == 0 or not stated_reads_all(call, True):
        return False
    if r.wants(pattern_at) or not (r.wants(x_at) or r.wants(args_at)):
        return not r.wants(pattern_at)  # (the pattern asks for a gradient: refused by its name)
    if x_at == args_at or x_at == pattern_at or args_at == pattern_at:
        return False
    if call.output == 0:
        return _sparse_values(call, r, program)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var bytes = List[UInt8]()
    json_write(doc, json_member(doc, root, "f"), bytes)
    var members = String("\"f\": ") + String(from_utf8=Span(bytes)) + ", \"of\": \"jacobian\", " + rule_mark(String("x"), 0) + ", "
    var kept: List[Int] = [r.keep_input(x_at)]
    if args_at >= 0:
        members += rule_mark(String("args"), 1) + ", "
        kept.append(r.keep_input(args_at))
    var pattern = r.keep_input(pattern_at)
    var given = r.gradient()
    ref p = r.backward
    var on = p.compare(RULE_NE, pattern, p.number(pattern, Float32(0)))
    var shape = call.in_shapes[pattern_at].dims()
    var masked = p.mul(on, given)
    if shape[0] == 1:
        masked = p.reshape(masked, [shape[1]])  # (of one value the Jacobian is the gradient, a vector)
    members += rule_mark(String("grad"), len(kept))
    kept.append(masked)
    var x_bar = p.call(String("differentiate.difference_vjp"), kept, members, call.in_shapes[x_at].dims())
    if args_at >= 0 and r.wants(args_at):
        r.give(args_at, p.output(x_bar, 1, call.in_shapes[args_at].dims()))
    r.give(x_at, x_bar)
    r.refuse_answer(False, String("a number of the Jacobian is not finite, and has no derivative"))
    return True
