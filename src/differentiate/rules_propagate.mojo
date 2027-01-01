# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF propagate AND OF sparse_jacobian inside a recorded program.

propagate (22870), as its own formula (autograd/function_rule_state.mojo), in mean, cov and args:
  the points      mu + U L', U the deviates the call answers, which move with nothing, and L the Cholesky factor of cov's symmetric part
  the values      the program's at those points, with its slopes there (optimize/program_slopes.mojo): y = f(held) + f'(held) (points - held)
  the answers     the weighted sums of the values; for 'linear' f(mu) and J cov J', J's own slopes being the program's second derivatives (the
                  derived program of a derived program), one evaluation of it a number of J; for 'pce' the coefficients, the weights the call answers
                  times the values, the first of them, and the sum of the others' products
A cov with a zero variance has a factor of its own in the function and none in linalg.cholesky: its gradient is refused there by the guard. A
program that calls functions of the library is asked a point at a time (`ProgramQuestion`) for the values alone: 'linear' serves the mean then.

sparse_jacobian (22871): of jac ONE call of differentiate.difference_vjp(of='jacobian') with the gradient where the pattern has an entry; of fun
the program's own slopes, as above. The pattern and the groups move nothing.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_NE, rule_mark
from autograd.function_rule_state import STATED_NO_RULE, RuleStatement, stated_beside, stated_checked, stated_close, stated_open, stated_reads_all
from core.member_schema_types import SCHEMA_VALUE_BOOL, SchemaValue
from core.native_json_value import JsonDoc, json_member, json_write
from differentiate.propagate_grid import pg_sparse_grid
from optimize.rule_arguments import rule_opened, rule_program_of
from optimize.rule_program_at import ProgramAt

comptime PROPAGATE_RULE = 22870
comptime SPARSE_RULE = 22871
#: propagate's deviates among its outputs (core/schema/functions/differentiate_uncertain.json)
comptime _DEVIATES = 3
comptime _COEF = 4
comptime _WEIGHTS = 5
#: the numbers of J one rule writes out: each is one evaluation of a derived program
comptime _MOST_SLOPES = 1024
#: 'pce': order's default (core/schema/functions/differentiate.json)
comptime _ORDER = 2


def _program(call: RuleCall) raises -> String:
    """The saved program of f, "" where it can not be read."""
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    return String("") if root < 0 else rule_program_of(doc, root, String("f"))


# ================================================================================================ propagate


def propagate_points(call: RuleCall) raises -> Int:
    """The points of a call that is not linear; 0 of one that is."""
    var method = call.text("method", "linear")
    if method == "unscented":
        return 2 * call.in_shapes[call.array("mean")].count() + 1
    if method == "pce" and call.text("grid", "tensor") == "smolyak":
        # (lane w1419) the points of a sparse grid are counted where they meet: the grid itself says how many. Once per binding
        var grid = pg_sparse_grid(call.in_shapes[call.array("mean")].count(), max(call.whole("order", _ORDER), 1),
                                  String("mojolearn.differentiate.propagate"))
        return len(grid.w)
    if method == "pce":
        var points = 1
        for _ in range(call.in_shapes[call.array("mean")].count()):  # small-loop(the uncertain inputs)
            points *= call.whole("order", _ORDER) + 1
        return points
    return call.whole("size", 1024) if method == "monte_carlo" else 0


def _terms(call: RuleCall, n: Int) -> Int:
    """The polynomials of 'pce', C(n + order, n); 0 of another method."""
    if call.text("method", "linear") != "pce":
        return 0
    var order = call.whole("order", _ORDER)
    var terms = 1
    for k in range(1, order + 1):  # small-loop(the degrees: at most 100)
        terms = terms * (n + k) // k
    return terms


def propagate_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    var points = propagate_points(call)
    if points > 0:
        var n = call.in_shapes[call.array("mean")].count()
        outputs.append(_DEVIATES)
        dims.append([points, n])
        var terms = _terms(call, n)
        if terms > 0:
            outputs.append(_WEIGHTS)
            dims.append([terms, points])


def propagate_admits(call: RuleCall) raises -> Bool:
    return (call.array("mean") >= 0 and call.array("cov") >= 0 and (call.output < _DEVIATES or call.output == _COEF)
            and stated_reads_all(call, True))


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
        var at = ProgramAt(s, program, row, s.arg(String("args")))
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
    var terms = _terms(call, n)
    if call.output > 1 and not (terms > 0 and call.output == _COEF):
        return -1
    var lower = SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
    var whole = s.p.scale(s.p.add(cov, s.p.transpose(cov)), Float32(0.5))
    var factor = s.call_with(String("linalg.cholesky"), [String("a")], [whole], [String("lower")], [lower.copy()], [n, n])
    var deviates = s.hold(s.p.reshape(s.others[0], [points, n]))
    var places = s.p.add(row, s.p.matmul(deviates, s.p.transpose(factor)))
    var at = ProgramAt(s, program, places, s.arg(String("args")))
    var values = at.values(s)
    if terms > 0:
        var shared = s.hold(s.p.reshape(s.others[1], [terms, points]))
        var made = s.p.matmul(shared, values)  # (terms, m)
        if call.output == 0:
            made = s.p.narrow(made, 0, 0, 1)
        elif call.output == 1:
            var behind = s.p.narrow(made, 0, 1, terms - 1)
            made = s.p.matmul(s.p.transpose(behind), behind)
        stated_checked(s, made, s.answer)
        return made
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
        var place = s.p.reshape(x, [1, s.p.shapes[x].count()])
        var at = ProgramAt(s, program, place, s.arg(String("args")))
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
