# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF AN OPERATOR IN ITS PROGRAMS' ARGUMENTS (lane w1188, 2026-12-30): `operator_pull_plan`, the steps
(operators/steps.mojo) of

    G(x, y)_j  =  sum over the pairs (x, y) of  d (y^T A(args) x) / d args_j,

one number for each of the numbers the operator's programs hold, in the order of the tree. It is all a derivative of a
solver needs of an operator beside its two products: a solution's, an eigenvalue's and a singular value's gradients in args
are G of the answer and of one more solve or of the vectors (spectral/rules_operator.mojo).

THE RULES, for a node N with the vector x before it and the cotangent y behind it (d (y^T N x), each part a node of its own):
  a program      the pullback of its program at (x, args, y) (usermodel/lower.mojo `um_pull_plan`), one evaluation a pair
  A^T            y^T A^T x = x^T A y: A at (y, x)
  a A            A at (x, a y)
  A + B          each at (x, y)
  A B            A at (B x, y), B at (x, A^T y)
  A^p            A at (A^j x, (A^T)^(p-1-j) y) for each j < p
  block diag     each block at its parts
  A kron B       x is a matrix X, y a matrix Y: A at the rows of (X B^T)^T and Y^T, B at the rows of X and of A^T Y
What holds no program with arguments is passed over, and no product is made for it alone. A product and a power ask for the
transpose's product of what stands to the left; an operator without it is refused in words.

The pairs' numbers are added in runs of UM_RUN, the runs' sums again (ST_MEET): one fixed order on every column.

Host code, once a call. State: none."""
from operators.steps import (
    IN_ANSWER, IN_SOURCE, OF_PULL, OperatorPlan, OpPlace, ST_ADD, ST_COPY, ST_MEET, ST_SCALE, ST_TURN, node_steps,
    program_steps,
)
from operators.words import (
    OG_ARGS, OG_PULL, ON_AUGMENTED, ON_BLOCKS, ON_COLS, ON_HEAD, ON_KIND, ON_KRON, ON_POWER, ON_PRODUCT, ON_PROGRAM, ON_ROWS,
    ON_SCALED, ON_SUM, ON_TURNED, ON_WAYS, ON_WORDS, OW_ADJOINT, OW_HEAD, OperatorView, OpWords, op_float, op_int, op_words,
    operator_args_count, operator_programs,
)
from usermodel.stages import UM_RUN, um_runs


def operator_pull_plan(a: OperatorView, pairs: Int, who: String) raises -> OperatorPlan:
    """The plan of G over `pairs` pairs, run once as a product of one vector: its source is the `pairs` rows of x, then the
    `pairs` rows of y; its answer the operator_args_count(a) numbers. Of float32 numbers."""
    if a.wide:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the gradient of an operator of float64 numbers is not computed: gradients are "
            + "float32; make it with dtype='float32' to differentiate it")
    var p = op_words(a.address)
    var total = operator_args_count(a)
    var plan = OperatorPlan(total, pairs * (a.cols + a.rows), 1)
    var programs = operator_programs(p, a.count)
    var places = List[Int]()  # by program with arguments: its node, where its numbers stand, whether they have a term yet
    var at = 0
    for k in range(len(programs)):  # small-loop(the operator's programs)
        var count = op_int(p, programs[k] + ON_HEAD + OG_ARGS)
        if count > 0:
            places.append(programs[k])
            places.append(at)
            places.append(0)
        at += count
    _pull(plan, p, OW_HEAD, pairs, OpPlace(IN_SOURCE, 0, a.cols), OpPlace(IN_SOURCE, pairs * a.cols, a.rows), places, who)
    return plan^


def _moves(p: OpWords, at: Int, places: List[Int]) -> Bool:
    """Whether the node at word `at` holds a program with arguments."""
    var stop = at + op_int(p, at + ON_WORDS)
    for k in range(0, len(places), 3):  # small-loop(the operator's programs)
        if places[k] >= at and places[k] < stop:
            return True
    return False


def _transposed(p: OpWords, at: Int, who: String) raises:
    if op_int(p, at + ON_WAYS) & OW_ADJOINT == 0:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the gradient in args of a product of operators multiplies "
            + "by the transpose of its left factor, and that operator has no rmatvec")


def _pull(mut plan: OperatorPlan, p: OpWords, at: Int, pairs: Int, x: OpPlace, y: OpPlace, mut places: List[Int],
          who: String) raises:
    """The terms of the node at word `at` over `pairs` pairs (module note THE RULES)."""
    if not _moves(p, at, places):
        return
    var kind = op_int(p, at + ON_KIND)
    var body = at + ON_HEAD
    var rows = op_int(p, at + ON_ROWS)
    var cols = op_int(p, at + ON_COLS)
    if kind == ON_PROGRAM:
        _program(plan, p, at, pairs, x, y, places, who)
    elif kind == ON_TURNED:
        _pull(plan, p, body, pairs, y, x, places, who)
    elif kind == ON_SCALED:
        var scaled = plan.room(pairs, rows)
        plan.put(ST_SCALE, pairs, rows, y, scaled, alpha=op_float(p, body))
        _pull(plan, p, body + 1, pairs, x, scaled, places, who)
    elif kind == ON_SUM:
        _pull(plan, p, body, pairs, x, y, places, who)
        _pull(plan, p, body + op_int(p, body + ON_WORDS), pairs, x, y, places, who)
    elif kind == ON_PRODUCT:
        var second = body + op_int(p, body + ON_WORDS)
        var between = op_int(p, second + ON_ROWS)
        if _moves(p, body, places):
            var seen = plan.room(pairs, between)
            node_steps(plan, p, second, False, pairs, x, seen, who)
            _pull(plan, p, body, pairs, seen, y, places, who)
        if _moves(p, second, places):
            _transposed(p, body, who)
            var back = plan.room(pairs, between)
            node_steps(plan, p, body, True, pairs, y, back, who)
            _pull(plan, p, second, pairs, x, back, places, who)
    elif kind == ON_POWER:
        var times = op_int(p, body)
        if times == 0:  # (the identity: 0 times the terms of one factor, so its numbers are written)
            var none = plan.room(pairs, rows)
            plan.put(ST_SCALE, pairs, rows, y, none, alpha=Float32(0.0))
            _pull(plan, p, body + 1, pairs, x, none, places, who)
            return
        var seen: List[OpPlace] = [x]  # A^j x
        for j in range(1, times):  # driver-loop: over the factors of a power
            var next = plan.room(pairs, rows)
            plan.bounded(who)
            node_steps(plan, p, body + 1, False, pairs, seen[j - 1], next, who)
            seen.append(next)
        if times > 1:
            _transposed(p, body + 1, who)
        var back = y
        for step in range(times):  # driver-loop: over the factors of a power, the last applied first
            plan.bounded(who)
            _pull(plan, p, body + 1, pairs, seen[times - 1 - step], back, places, who)
            if step < times - 1:
                var next = plan.room(pairs, rows)
                node_steps(plan, p, body + 1, True, pairs, back, next, who)
                back = next
    elif kind == ON_BLOCKS:
        var child = body + 1
        var down = 0
        var across = 0
        for _ in range(op_int(p, body)):  # driver-loop: over the blocks
            _pull(plan, p, child, pairs, x.moved(across), y.moved(down), places, who)
            down += op_int(p, child + ON_ROWS)
            across += op_int(p, child + ON_COLS)
            child += op_int(p, child + ON_WORDS)
    elif kind == ON_KRON:
        var second = body + op_int(p, body + ON_WORDS)
        var a_out = op_int(p, body + ON_ROWS)
        var a_in = op_int(p, body + ON_COLS)
        var b_out = op_int(p, second + ON_ROWS)
        var b_in = op_int(p, second + ON_COLS)
        # the rows of X one after another for every pair, and the rows of Y^T
        var lines = plan.room(pairs, cols)
        plan.put(ST_COPY, pairs, cols, x, lines)
        var turned = plan.room(pairs, rows)
        plan.put(ST_TURN, pairs, rows, y, turned, first=a_out, many=b_out)
        var of_x = OpPlace(lines.of, lines.at, b_in)
        var of_y = OpPlace(turned.of, turned.at, a_out)
        if _moves(p, body, places):
            var z = plan.room(pairs, a_in * b_out)
            node_steps(plan, p, second, False, pairs * a_in, of_x, OpPlace(z.of, z.at, b_out), who)
            var zt = plan.room(pairs, a_in * b_out)
            plan.put(ST_TURN, pairs, a_in * b_out, z, zt, first=a_in, many=b_out)
            _pull(plan, p, body, pairs * b_out, OpPlace(zt.of, zt.at, a_in), of_y, places, who)
        if _moves(p, second, places):
            _transposed(p, body, who)
            var z = plan.room(pairs, b_out * a_in)
            node_steps(plan, p, body, True, pairs * b_out, of_y, OpPlace(z.of, z.at, a_in), who)
            var zt = plan.room(pairs, b_out * a_in)
            plan.put(ST_TURN, pairs, b_out * a_in, z, zt, first=b_out, many=a_in)
            _pull(plan, p, second, pairs * a_in, of_x, OpPlace(zt.of, zt.at, b_out), places, who)
    elif kind == ON_AUGMENTED:
        # x = (u, v), y = (s, t): s^T A v + t^T A^T u
        var a_rows = op_int(p, body + ON_ROWS)
        _pull(plan, p, body, pairs, x.moved(a_rows), y, places, who)
        _pull(plan, p, body, pairs, y.moved(a_rows), x, places, who)


def _program(mut plan: OperatorPlan, p: OpWords, at: Int, pairs: Int, x: OpPlace, y: OpPlace, mut places: List[Int],
             who: String) raises:
    var count = op_int(p, at + ON_HEAD + OG_ARGS)
    if op_int(p, at + ON_HEAD + OG_PULL) == 0:
        raise Error("RuntimeError: mojolearn core: a linear operator's program holds no gradient in its arguments")
    var one = 0
    while places[one] != at:  # small-loop(the operator's programs)
        one += 3
    var to = OpPlace(IN_ANSWER, places[one + 1], count)
    var first = places[one + 2] == 0
    places[one + 2] = 1
    var term = to if first else plan.room(1, count)
    if pairs == 1:
        program_steps(plan, p, at, OF_PULL, 1, x, y, term)
    else:
        var each = plan.room(pairs, count)
        program_steps(plan, p, at, OF_PULL, pairs, x, y, each)
        var by = plan.room(1, pairs * count)
        plan.put(ST_TURN, 1, pairs * count, each, by, first=pairs, many=count)
        var terms = pairs
        while terms > 1:  # driver-loop: over the levels of a long sum
            var runs = um_runs(terms)
            var into = term if runs == 1 else plan.room(1, count * runs)
            plan.put(ST_MEET, 1, count * runs, by, into, many=runs, terms=terms, work=2 * min(UM_RUN, terms))
            by = into
            terms = runs
    if not first:
        plan.put(ST_ADD, 1, count, term, to)
