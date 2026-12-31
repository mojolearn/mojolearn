# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A BOUNDARY VALUE PROBLEM'S SOLUTION (lane w1248, 2026-12-31): integrate.solve_bvp's y, p, yp and x in the mesh x it is
given, whose two ends are the ends of the problem; answered by optimize/rule_rows_integrate.mojo.

THE IMPLICIT FUNCTION THEOREM ON THE SOLVER'S OWN EQUATIONS (optimize/bvp.mojo; Kierzenka and Shampine). With f_i = fun(x_i, y_i, p), h =
x_(i+1) - x_i and the middle y_m = (y_i + y_(i+1)) / 2 - h (f_(i+1) - f_i) / 8, the converged y and p solve
    y_(i+1) - y_i - h (f_i + f_(i+1) + 4 f_m) / 6 = 0  on every interval,      bc(y_0, y_last, p) = 0.
Their derivatives in y and p are a matrix K, in the nodes x a matrix C, and (dy, dp) = -K^-1 C dx. The derivatives of the two programs are
exact, a program each at all nodes and middles side by side (optimize/program_slopes.mojo). The nodes the solver added stand at
fixed shares of the intervals they were put into, so the last mesh moves linearly with the first.

With a singular term f is f + S y / (x - a), and D f at a itself, D the pseudoinverse of I - S (`_with_singular`; audit w1248a): S is held,
and every interval moves with a, the first node.

WHAT THE SOLUTION DEPENDS ON among the function's arguments is the mesh alone: fun and bc take no numbers but x, y and p. The guesses y
and p do not move a converged solution: gradient 0. fun and bc may call functions of the library (lane w1265): their values and derivatives are then
a question a node and a middle, `ProgramQuestion`, for one of all of them side by side. NOT SERVED: S's own numbers; a solution of more than 2,048 numbers (K is dense here);
the spline sol (its values at the nodes are y and yp).

HOW MANY NODES the last mesh has is in no shape of p: it is read from the call's record (`bvp_extent`).
CARE: once per node, output and set of shapes; the loops are over the equations' components. State: none. Unsafe memory operations: none."""
from core.native_json_value import JsonDoc
from core.result_store import result_at
from autograd.function_node_words import FnOut
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ, RULE_GE, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, stated_beside, stated_close, stated_open
from autograd.function_rule_steps import _add_at, _counting, _index
from optimize.program_slopes import ProgramQuestion, ProgramSlopes, program_at_rows
from optimize.rule_arguments import rule_absent, rule_opened, rule_program_of

comptime BVP_RULE = 23201

#: the numbers of a solution, all nodes' and the parameters'
comptime _MOST_UNKNOWNS = 2048


def bvp_words() -> String:
    return String(". Its rule serves x, y and p: the solution y, the parameters p, the slopes yp and the mesh, in the mesh x whose ends "
                  + "are the problem's (a converged solution does not depend on the guesses y and p); S is a constant of the equations. To "
                  + "differentiate in a number of the equations, make it one of the parameters p and add the condition that fixes it")


def bvp_extent(names: List[String], outs: List[FnOut]) raises -> Int:
    """The nodes of the last mesh, from the call's record; 0 where it holds none."""
    for k in range(len(names)):  # small-loop(the call's outputs: name compares only)
        if names[k] == "x" and k < len(outs) and outs[k].result != 0:
            return result_at(outs[k].result)[].arrays[outs[k].field].count()
    return 0


def bvp_rule(call: RuleCall, mut r: RuleBuild, nodes: Int) raises -> Bool:
    """The programs of solve_bvp's rule, whose last mesh has `nodes` nodes; False: none for these arguments."""
    var guess = call.array(String("y"))
    var mesh = call.array(String("x"))
    var known = call.array(String("p"))
    var singular = call.array(String("S"))
    if call.complex or call.output < 1 or call.output > 4 or nodes < 2 or guess < 0 or mesh < 0 or r.wants(singular):
        return False
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0 or (singular < 0 and not rule_absent(doc, root, String("S"))) or (known < 0 and not rule_absent(doc, root, String("p"))):
        return False
    var fun = rule_program_of(doc, root, String("fun"))
    var bc = rule_program_of(doc, root, String("bc"))
    if fun.byte_length() == 0 or bc.byte_length() == 0 or call.in_shapes[guess].ndim != 2 or call.in_shapes[mesh].ndim != 1:
        return False
    var n = call.in_shapes[guess].d[0]
    var k = 0 if known < 0 else call.in_shapes[known].count()
    if n * nodes + k > _MOST_UNKNOWNS:
        return False
    var outputs: List[Int] = [2, 3]
    var dims = List[List[Int]]()
    dims.append([nodes])
    dims.append([n, nodes])
    if k > 0:
        outputs.append(1)
        dims.append([k])
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = stated_open(call, r, side, outputs, dims)
        var y = _solution(call, s, fun, bc, n, nodes, k)
        if y < 0:
            return False
        try:
            stated_close(call, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def _spread_mesh(mut s: RuleStatement, first: Int, last: Int) raises -> Int:
    """The last mesh as it moves with the first: each node at its share of the interval it lies in."""
    var m = s.p.dim(last, 0)
    var count = s.p.dim(first, 0)
    var still = s.hold(first)
    var nodes = s.hold(last)
    var place = s.p.full([m], Float32(0))
    if count > 2:
        var inner = s.p.reshape(s.p.narrow(still, 0, 1, count - 2), [1, count - 2])
        place = s.p.reshape(s.p.sum(s.p.compare(RULE_GE, s.p.reshape(nodes, [m, 1]), inner), [1]), [m])
    var after = s.p.add(place, s.p.full([1], Float32(1)))
    var x0 = _index(s.p, still, [place], [m])
    var x1 = _index(s.p, still, [after], [m])
    var share = s.p.div(s.p.sub(nodes, x0), s.p.sub(x1, x0))
    var step = s.p.sub(first, still)
    var d0 = _index(s.p, step, [place], [m])
    var d1 = _index(s.p, step, [after], [m])
    return s.p.add(nodes, s.p.add(d0, s.p.mul(share, s.p.sub(d1, d0))))


def _slopes_at(mut s: RuleStatement, slopes: ProgramSlopes, rows: Int) raises -> Int:
    """(rows, values, numbers): the derivatives of a program at each row of the numbers it takes."""
    if slopes.called.byte_length() > 0:  # (lane w1265: the program calls functions of the library)
        return ProgramQuestion(s.p, slopes.called, rows, slopes.values).slopes
    var count = s.p.dim(rows, 0)
    var parts = List[Int]()
    for i in range(slopes.values):  # small-loop(the program's answers)
        var one = program_at_rows(s.p, slopes.slopes(i, 0, slopes.numbers), rows, slopes.numbers)
        parts.append(s.p.reshape(one, [count, 1, slopes.numbers]))
    return s.p.join(parts, 1)


def _both_at(mut s: RuleStatement, slopes: ProgramSlopes, program: String, rows: Int, mut j: Int) raises -> Int:
    """The answers (rows, values) of `program` at each row, and their derivatives into j (`_slopes_at`): of a program that calls functions
    of the library both are one question a row."""
    if slopes.called.byte_length() > 0:
        var asked = ProgramQuestion(s.p, slopes.called, rows, slopes.values)
        j = asked.slopes
        return asked.values
    var f = program_at_rows(s.p, program, rows, slopes.values)
    j = _slopes_at(s, slopes, rows)
    return f


struct _Singular(Copyable, Movable):
    """The equations' right-hand side at some places with the singular term in it: the values (places, n, 1), their derivatives in x, y
    and p (places, n, 1 + n + k), and in a, the first node (places, n, 1)."""
    var f: Int
    var j: Int
    var by_a: Int

    def __init__(out self, f: Int, j: Int, by_a: Int):
        self.f = f
        self.j = j
        self.by_a = by_a


def _with_singular(mut s: RuleStatement, term: Int, f: Int, j: Int, x: Int, y: Int, a: Int, k: Int, begins: Bool) raises -> _Singular:
    """f + S y / (x - a) at the places x (places,) with the states y (places, n); at a itself, the first place where `begins`, D f with D
    the pseudoinverse of I - S (optimize/bvp.mojo; Shampine): S, a and the places still, the derivatives by the quotient's rule."""
    var places = s.p.dim(y, 0)
    var n = s.p.dim(y, 1)
    var one = s.p.reshape(term, [1, n, n])
    var over = s.formula(String("where(gt(x-a,0),1/where(gt(x-a,0),x-a,1),0)"), [String("x"), String("a")],
                         [s.p.reshape(x, [places, 1, 1]), s.p.reshape(a, [1, 1, 1])])
    var pulled = s.p.matmul(one, s.p.reshape(y, [places, n, 1]))  # S y
    var value = f
    var slope = j
    if begins:
        var rest = s.p.sub(s.p.pattern(n, RULE_EQ), term)
        var inverse = s.p.reshape(s.p.call(String("linalg.pinv"), [rest], rule_mark(String("a"), 0), [n, n]), [1, n, n])
        var head = s.p.compare(RULE_EQ, over, s.p.full([1, 1, 1], Float32(0)))
        value = s.p.pick(head, s.p.matmul(inverse, f), f)
        slope = s.p.pick(head, s.p.matmul(inverse, j), j)
    var by_a = s.p.mul(pulled, s.p.mul(over, over))
    var parts: List[Int] = [s.p.scale(by_a, Float32(-1)), s.p.mul(one, over)]
    if k > 0:
        parts.append(s.p.full([places, n, k], Float32(0)))
    return _Singular(s.p.add(value, s.p.mul(pulled, over)), s.p.add(slope, s.p.join(parts, 2)), by_a)


def _placed(mut s: RuleStatement, blocks: Int, size: Int, wide: Int, row_step: Int, first_row: Int, column_step: Int,
            first_column: Int) raises -> Int:
    """The matrix (size, wide) with block t of `blocks` (t, rows, columns) at row first_row + t row_step and column first_column + t
    column_step."""
    var count = s.p.dim(blocks, 0)
    var n = s.p.dim(blocks, 1)
    var c = s.p.dim(blocks, 2)
    var t = s.p.reshape(_counting(s.p, count), [count, 1, 1])
    var i = s.p.add(s.p.scale(t, Float32(row_step)), s.p.reshape(_counting(s.p, n), [1, n, 1]))
    var j = s.p.add(s.p.scale(t, Float32(column_step)), s.p.reshape(_counting(s.p, c), [1, 1, c]))
    i = s.p.add(i, s.p.full([1, 1, 1], Float32(first_row)))
    j = s.p.add(j, s.p.full([1, 1, 1], Float32(first_column)))
    return _add_at(s.p, [size, wide], [i, j], [count, n, c], blocks)


def _solution(call: RuleCall, mut s: RuleStatement, fun: String, bc: String, n: Int, m: Int, k: Int) raises -> Int:
    var by_f = ProgramSlopes(fun)
    var by_bc = ProgramSlopes(bc)
    if by_f.numbers != 1 + n + k or by_f.values != n or by_bc.numbers != 2 * n + k or by_bc.values != n + k:
        return -1
    var x = _spread_mesh(s, s.arg(String("x")), s.others[0])
    if call.output == 2:
        return stated_beside(s, x)
    var nodes = s.hold(x)
    var y = s.p.transpose(s.hold(s.others[1]))  # (m, n)
    var last = m - 1
    var size = n * m + k
    var h = s.p.reshape(s.p.sub(s.p.narrow(nodes, 0, 1, last), s.p.narrow(nodes, 0, 0, last)), [last, 1, 1])
    # the numbers fun takes at the nodes, and what it answers and how that moves
    var parts: List[Int] = [s.p.reshape(nodes, [m, 1]), y]
    if k > 0:
        parts.append(s.p.add(s.p.reshape(s.hold(s.others[2]), [1, k]), s.p.full([m, 1], Float32(0))))
    var rows = s.p.join(parts, 1)
    var j = -1  # (m, n, 1 + n + k)
    var f = s.p.reshape(_both_at(s, by_f, fun, rows, j), [m, n, 1])
    var term = s.arg(String("S"))  # the singular term's matrix, held
    var origin = s.p.narrow(nodes, 0, 0, 1)
    var by_a = -1
    if term >= 0:
        if s.p.rank(term) != 2 or s.p.dim(term, 0) != n or s.p.dim(term, 1) != n:
            return -1
        term = s.hold(term)
        var whole = _with_singular(s, term, f, j, nodes, y, origin, k, True)
        f = whole.f
        j = whole.j
        by_a = whole.by_a
    var f0 = s.p.narrow(f, 0, 0, last)
    var f1 = s.p.narrow(f, 0, 1, last)
    var between = s.p.sub(f1, f0)
    # and at the middles
    var y_middle = s.p.scale(s.p.add(s.p.narrow(y, 0, 0, last), s.p.narrow(y, 0, 1, last)), Float32(0.5))
    y_middle = s.p.sub(y_middle, s.p.reshape(s.p.scale(s.p.mul(h, between), Float32(0.125)), [last, n]))
    var x_middle = s.p.scale(s.p.add(s.p.narrow(nodes, 0, 0, last), s.p.narrow(nodes, 0, 1, last)), Float32(0.5))
    var middle_parts: List[Int] = [s.p.reshape(x_middle, [last, 1]), y_middle]
    if k > 0:
        middle_parts.append(s.p.narrow(parts[2], 0, 0, last))
    var middles = s.p.join(middle_parts, 1)
    var j_middle = -1
    var f_middle = s.p.reshape(_both_at(s, by_f, fun, middles, j_middle), [last, n, 1])
    var middle_by_a = -1
    if term >= 0:
        var whole = _with_singular(s, term, f_middle, j_middle, x_middle, y_middle, origin, k, False)
        f_middle = whole.f
        j_middle = whole.j
        middle_by_a = whole.by_a
    var j0 = s.p.narrow(j, 0, 0, last)
    var j1 = s.p.narrow(j, 0, 1, last)
    var a0 = s.p.narrow(j0, 2, 1, n)
    var a1 = s.p.narrow(j1, 2, 1, n)
    var a_middle = s.p.narrow(j_middle, 2, 1, n)
    var unit = s.p.reshape(s.p.pattern(n, RULE_EQ), [1, n, n])
    var half = s.p.scale(unit, Float32(0.5))
    var eighth = s.p.scale(h, Float32(0.125))
    var sixth = s.p.scale(h, Float32(1.0 / 6.0))
    # an interval's equation in the states at its two ends
    var in0 = s.p.add(a0, s.p.scale(s.p.matmul(a_middle, s.p.add(half, s.p.mul(eighth, a0))), Float32(4)))
    var in1 = s.p.add(a1, s.p.scale(s.p.matmul(a_middle, s.p.sub(half, s.p.mul(eighth, a1))), Float32(4)))
    var left = s.p.scale(s.p.add(unit, s.p.mul(sixth, in0)), Float32(-1))
    var right = s.p.sub(unit, s.p.mul(sixth, in1))
    var system = s.p.add(_placed(s, left, size, size, n, 0, n, 0), _placed(s, right, size, size, n, 0, n, n))
    if k > 0:
        var p0 = s.p.narrow(j0, 2, 1 + n, k)
        var p1 = s.p.narrow(j1, 2, 1 + n, k)
        var p_middle = s.p.sub(s.p.narrow(j_middle, 2, 1 + n, k), s.p.matmul(a_middle, s.p.mul(eighth, s.p.sub(p1, p0))))
        var in_p = s.p.mul(sixth, s.p.add(s.p.add(p0, p1), s.p.scale(p_middle, Float32(4))))
        system = s.p.sub(system, _placed(s, in_p, size, size, n, 0, 0, n * m))
    # the boundary conditions
    var ends: List[Int] = [s.p.narrow(y, 0, 0, 1), s.p.narrow(y, 0, last, 1)]
    if k > 0:
        ends.append(s.p.reshape(s.hold(s.others[2]), [1, k]))
    var b = _slopes_at(s, by_bc, s.p.join(ends, 1))  # (1, n + k, 2 n + k)
    system = s.p.add(system, _placed(s, s.p.narrow(b, 2, 0, n), size, size, 0, n * last, 0, 0))
    system = s.p.add(system, _placed(s, s.p.narrow(b, 2, n, n), size, size, 0, n * last, 0, n * last))
    if k > 0:
        system = s.p.add(system, _placed(s, s.p.narrow(b, 2, 2 * n, k), size, size, 0, n * last, 0, n * m))
    # an interval's equation in its two nodes
    var fx0 = s.p.narrow(j0, 2, 0, 1)
    var fx1 = s.p.narrow(j1, 2, 0, 1)
    var fx_half = s.p.scale(s.p.narrow(j_middle, 2, 0, 1), Float32(0.5))
    var mean = s.p.scale(s.p.add(s.p.add(f0, f1), s.p.scale(f_middle, Float32(4))), Float32(1.0 / 6.0))
    var turn = s.p.scale(between, Float32(0.125))
    var at0 = s.p.add(fx_half, s.p.matmul(a_middle, s.p.add(turn, s.p.mul(eighth, fx0))))
    var at1 = s.p.sub(fx_half, s.p.matmul(a_middle, s.p.add(turn, s.p.mul(eighth, fx1))))
    var c0 = s.p.sub(mean, s.p.mul(sixth, s.p.add(fx0, s.p.scale(at0, Float32(4)))))
    var c1 = s.p.scale(s.p.add(mean, s.p.mul(sixth, s.p.add(fx1, s.p.scale(at1, Float32(4))))), Float32(-1))
    var by_x = s.p.add(_placed(s, c0, size, m, n, 0, 1, 0), _placed(s, c1, size, m, n, 0, 1, 1))
    if term >= 0:  # (every interval reads the first node: x - a)
        var a_first = s.p.narrow(by_a, 0, 0, last)
        var a_after = s.p.narrow(by_a, 0, 1, last)
        var a_middles = s.p.sub(middle_by_a, s.p.matmul(a_middle, s.p.mul(eighth, s.p.sub(a_after, a_first))))
        var in_a = s.p.mul(sixth, s.p.add(s.p.add(a_first, a_after), s.p.scale(a_middles, Float32(4))))
        by_x = s.p.sub(by_x, _placed(s, in_a, size, m, n, 0, 0, 0))
    var inverse = s.p.call(String("linalg.inv"), [system], rule_mark(String("a"), 0), [size, size])
    var step = s.p.reshape(s.p.sub(x, nodes), [m, 1])
    var move = s.p.scale(s.p.matmul(inverse, s.p.matmul(by_x, step)), Float32(-1))
    var known = s.hold(s.answer)
    if call.output == 1:
        return stated_beside(s, s.p.add(known, s.p.reshape(s.p.narrow(move, 0, n * m, k), call.out_shape.dims())))
    var moved = s.p.reshape(s.p.narrow(move, 0, 0, n * m), [m, n])
    if call.output == 3:
        return stated_beside(s, s.p.add(known, s.p.transpose(moved)))
    # yp = fun(x, y, p)
    var steps: List[Int] = [step, moved]
    if k > 0:
        steps.append(s.p.add(s.p.reshape(s.p.narrow(move, 0, n * m, k), [1, k]), s.p.full([m, 1], Float32(0))))
    var all = s.p.reshape(s.p.join(steps, 1), [m, 1 + n + k, 1])
    var turned = s.p.reshape(s.p.matmul(j, all), [m, n])
    if term >= 0:
        turned = s.p.add(turned, s.p.mul(s.p.reshape(by_a, [m, n]), s.p.narrow(step, 0, 0, 1)))
    return stated_beside(s, s.p.add(known, s.p.transpose(turned)))
