# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS A RULE'S PROGRAM IS WRITTEN WITH BESIDE THE KIT'S (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"): an
elementwise expression lowered into a program (`_formula`, `rule_lowered`), a value repeated to given extents (`_spread`),
the numbers 0 .. n - 1 (`_counting`), a read at whole-number places and its adjoint (`_index`, `_add_at`), and, for a rule whose
backward solves a system, a solve that answers no number where it stopped short (`solve_reached`, `solve_status`). Moved here
unchanged from the maps' rules (interpolate/rules_maps.mojo today), which twenty rule modules and the deriver
(autograd/function_rule_state.mojo) imported them from: they read them here, so none imports another family's rules.

CARE: each runs when a rule is bound, once per node, output and set of shapes; the loops are over an expression's nodes,
names and axes. State: none. Unsafe memory operations: none."""
from autograd.rankn import ShapeN, rn_broadcast
from autograd.function_rule_kit import RuleBuild, RuleProgram, RULE_EQ, RULE_GT
from autograd.function_rules_expr import RuleGraph, rule_build, rule_diff

# session operation codes the kit has no method for (autograd/ops_api.mojo OPS_*, nn_scatter.mojo; not imported: the
# session's unit compiles no rule)
comptime _OP_CUMSUM = 75
comptime _OP_INDEX = 76
comptime _OP_SCATTER_ND = 117
# the expression graph's nodes that are no session operation (autograd/function_rules_expr.mojo _G_*)
comptime _NODE_INPUT = -1
comptime _NODE_NUMBER = -2
comptime _NODE_CALL = -3
comptime _NODE_PART = -4
comptime _NODE_NAMED = -5
comptime _NODE_MUL = 4
comptime _NODE_WHERE = 68
comptime _NODE_COMPARE = 69


def _formula(mut p: RuleProgram, text: String, names: List[String], values: List[Int],
             by: List[String]) raises -> List[Int]:
    """The values of the expressions `text` holds (autograd/function_rules_expr.mojo THE EXPRESSIONS) over the named values
    of `p`; with `by`, for each expression its derivative in each value `by` names."""
    var g = RuleGraph()
    var ids = List[Int]()
    for k in range(len(names)):  # small-loop(the expression's names)
        ids.append(g.input(k))
    var wanted = rule_build(g, text, names, ids)
    if len(by) > 0:
        var slopes = List[Int]()
        for j in range(len(wanted)):  # small-loop(the expressions)
            for b in range(len(by)):  # small-loop(the variables)
                for k in range(len(names)):  # small-loop(as above)
                    if names[k] == by[b]:
                        slopes.append(rule_diff(g, wanted[j], ids[k]))
        wanted = slopes^
    return rule_lowered(p, g, wanted, values)


def rule_lowered(mut p: RuleProgram, g: RuleGraph, wanted: List[Int], values: List[Int]) raises -> List[Int]:
    """The nodes `wanted` of a graph whose input k is value values[k] of `p`, as values of `p` (lane w1106: `_formula`'s own
    loop, the same statements, for a rule that differentiates its graph twice)."""
    # only the nodes an answer reads
    var count = len(g.nodes)
    var used = List[Bool](length=count, fill=False)
    for j in range(len(wanted)):  # small-loop(the answers)
        used[wanted[j]] = True
    for back in range(count):  # small-loop(one rule's nodes, the last first)
        var k = count - 1 - back
        if not used[k]:
            continue
        if g.nodes[k].op == _NODE_NAMED:
            if g.nodes[k].ints[0] < 0:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: the value of " + g.nodes[k].text)
            used[g.nodes[k].ints[0]] = True
            continue
        for j in range(len(g.nodes[k].args)):  # small-loop(one node's operands)
            if j == 0 and g.nodes[k].op == _NODE_MUL and g.nodes[g.nodes[k].args[0]].op == _NODE_NUMBER:
                continue
            used[g.nodes[k].args[j]] = True
    var at = List[Int](length=count, fill=-1)
    for k in range(count):  # small-loop(one rule's nodes, each after its operands)
        if not used[k]:
            continue
        var node = g.nodes[k].copy()
        if node.op == _NODE_INPUT:
            at[k] = values[node.ints[0]]
        elif node.op == _NODE_NUMBER:
            # (lane w1463: a float64 program holds the expression's number itself; a float32 one the node it held)
            at[k] = p.full_exact([1], Float32(node.value), node.value)
        elif node.op == _NODE_NAMED:
            at[k] = at[node.ints[0]]
        elif node.op == _NODE_MUL and g.nodes[node.args[0]].op == _NODE_NUMBER:
            at[k] = p.scale_exact(at[node.args[1]], Float32(g.nodes[node.args[0]].value), g.nodes[node.args[0]].value)
        elif node.op == _NODE_WHERE:
            at[k] = p.pick(at[node.args[0]], at[node.args[1]], at[node.args[2]])
        elif node.op == _NODE_COMPARE:
            at[k] = p.compare(node.ints[0], at[node.args[0]], at[node.args[1]])
        elif node.op == _NODE_CALL:
            var members = String("")
            var args = List[Int]()
            var shape = p.shapes[at[node.args[0]]]
            for j in range(len(node.args)):  # small-loop(one call's arrays)
                members += String(", \"" if j > 0 else "\"") + node.keys[j] + "\": {\"@input\": " + String(j) + "}"
                args.append(at[node.args[j]])
                shape = rn_broadcast(shape, p.shapes[at[node.args[j]]])
            at[k] = p.call(node.text, args, members + node.extra, shape.dims())
        elif node.op == _NODE_PART:
            var shape = p.dims(at[node.args[0]])
            at[k] = p.output(at[node.args[0]], node.ints[0], shape)
        elif len(node.args) == 2:
            at[k] = p._binary(node.op, at[node.args[0]], at[node.args[1]])
        else:
            at[k] = p._unary(node.op, at[node.args[0]])
    var answers = List[Int]()
    for j in range(len(wanted)):  # small-loop(the answers)
        answers.append(at[wanted[j]])
    return answers^


def _spread(mut p: RuleProgram, v: Int, dims: List[Int]) raises -> Int:
    """v repeated to the extents `dims`."""
    var none = p.full(dims, Float32(0))
    var shape = p.dims(v)
    var same = len(shape) == len(dims)
    if same:
        for k in range(len(dims)):  # small-loop(the axes)
            same = same and shape[k] == dims[k]
    return v if same else p.add(v, none)


def _from_last(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """v's last axis moved to stand at `axis`."""
    var order = List[Int]()
    var last = p.rank(v) - 1
    for k in range(last):  # small-loop(the axes)
        if k == axis:
            order.append(last)
        order.append(k)
    if axis == last:
        order.append(last)
    return p.permute(v, order)


def _not_positive(mut q: RuleProgram, v: Int) raises -> Int:
    """One value, 1 where an element of v is not above 0 (a NaN included)."""
    var none = q.number(v, Float32(0))
    var above = q.compare(RULE_GT, v, none)
    var at = q.compare(RULE_EQ, above, none)
    return q.worst(at)


def _counting(mut p: RuleProgram, n: Int) raises -> Int:
    """0, 1, .., n - 1: float32 numbers in both widths (lane w1478: the session's cumulative sum adds float32 words, so in
    a float64 program its ones are written as float32 numbers, as the kit's own `_places` writes them; before, a float64
    program's ones were float64 numbers, whose halves the sum would have added. A float64 operation that meets the
    counts widens them, exact). In a float32 program: the statements that stood here."""
    var was = p.float32_on()
    var ones = p.full([n], Float32(1))
    p.float32_off(was)
    var shape = p.shapes[ones]
    return p.node(_OP_CUMSUM, [ones], [0, 1, 0], List[Float32](), shape)


def _index(mut p: RuleProgram, v: Int, places: List[Int], shape: List[Int]) raises -> Int:
    """v read at whole-number places (float values), one array of them for each of its first axes, which broadcast to
    `shape`: `shape` and v's other axes."""
    var args: List[Int] = [v]
    var axes = List[Int]()
    for k in range(len(places)):  # small-loop(the indexed axes)
        args.append(places[k])
        axes.append(k)
    var dims = shape.copy()
    for d in range(len(places), p.rank(v)):  # small-loop(the axes)
        dims.append(p.dim(v, d))
    return p.node(_OP_INDEX, args, axes, List[Float32](), ShapeN.of(dims))


def _add_at(mut p: RuleProgram, dims: List[Int], places: List[Int], shape: List[Int], rows: Int) raises -> Int:
    """The adjoint of `_index`: zeros of extents `dims` with every row of `rows`, (`shape`, the other extents), added at its
    place. One order of the additions on every column (autograd/nn_scatter.mojo nn_scatter_nd)."""
    var columns = List[Int]()
    var last = shape.copy()
    last.append(1)
    for k in range(len(places)):  # small-loop(the indexed axes)
        columns.append(p.reshape(_spread(p, places[k], shape), last))
    var at = p.join(columns, -1)
    var zeros = p.full(dims, Float32(0))
    return p.node(_OP_SCATTER_ND, [zeros, at, rows], [1], List[Float32](), ShapeN.of(dims))


def solve_reached(mut p: RuleProgram, solved: Int, fails: String) raises -> Int:
    """The answer of a solve of the backward, no number where its status `i`, its output 1, says it stopped short (`fails` not
    0)."""
    var status = p.output(solved, 1, List[Int]())
    var word = p.reshape(p.values(status, True), [1])
    var bad = _formula(p, fails, [String("i")], [word], List[String]())[0]
    var good = p.sub(p.number(bad, Float32(1)), bad)
    return p.div(solved, good)


def solve_status(mut r: RuleBuild, fails: String) raises -> Int:
    """The guard's flag of a solver's own status (its output 1)."""
    var status = r.guard.output(r.n, 1, List[Int]())
    var word = r.guard.reshape(r.guard.values(status, True), [1])
    return _formula(r.guard, fails, [String("i")], [word], List[String]())[0]
