# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS OF A RULE THAT CALLS ITS OWN FUNCTION AGAIN, OR LAYS ARRAYS OUT AROUND SUCH A CALL (lane w1110b, 2026-12-30; AGENTS.md
"Where a body lives"): the node's named values as the members of another call (`_settings`), the function on the node's
arrays (`_again`), the arrays kept for the backward (`_keep_others`), an axis moved first or last, rows taken and summed by
their number, an answer that reads q neighbouring values (`_tiles`, `_Picked`), and one that reads a product of such lines
(`_broadcast_places`, `_product_back`: ndimage's taps, a tensor grid's splines). Moved here unchanged from the maps' rules
(interpolate/rules_maps.mojo today), whose module note (HOW A RULE USES THE LIBRARY) says how they are used, so that a family
that needs one imports no other family's rules.

CARE: each runs when a rule is bound, once per node, output and set of shapes; the loops are over names and axes. State:
none. Unsafe memory operations: none."""
from core.member_schema_types import SchemaValue
from core.native_json_value import JsonDoc, json_member, json_parse, json_write
from autograd.rankn import ShapeN
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GE, RULE_GT, RULE_LT
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _spread, _counting, _index, _add_at
from autograd.rule_text import rule_value_text as _value_text

# session operation codes the kit has no method for (as autograd/function_rule_steps.mojo's)
comptime _OP_TANH = 8  # autograd/ops_api.mojo OPS_TANH, as autograd/function_rule_state.mojo names it
comptime _OP_TAKE = 41
comptime _OP_SEGMENT_SUM = 114


# ================================================================================================ calls again
def _settings(call: RuleCall, without: List[String]) -> String:
    """The node's named values but the device (the kit's `tail` has it) and those of `without`, as JSON members that each
    begin with a comma."""
    var text = String("")
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        var kept = call.keys[k] != "device"
        for j in range(len(without)):  # small-loop(a few names)
            if call.keys[k] == without[j]:
                kept = False
        if kept:
            var fine = True
            text += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    return text^


def _marks(mut args: List[Int], name: String, v: Int) -> String:
    """The member that names value v, put after the operands `args`, for array argument `name`."""
    args.append(v)
    return rule_mark(name, len(args) - 1)


def _whole_given(call: RuleCall, name: String) raises -> String:
    """Array argument `name` as the node's arguments write its numbers ({"@array": [1, 1]}), "" for a tensor's. The degrees k
    and the orders nu of a tensor grid are whole numbers, which the function takes as nothing else, and the numbers of a
    call reach a rule as float tensors (autograd/function_args.mojo `rule_numbers`): the rule's own call of
    interpolate.ndbspline was refused "k of dtype code 0 is not accepted" (lane w937). Once per such argument per binding."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var at = json_member(doc, root, name)
    if json_member(doc, at, "@array") < 0:
        return String("")
    var bytes = List[UInt8]()
    json_write(doc, at, bytes)
    return String(from_utf8=Span(bytes))


def _again(mut p: RuleProgram, call: RuleCall, name: String, arrays: List[Int], settings: String,
           dims: List[Int]) raises -> Int:
    """Function `name` on the node's array arguments, argument j being value arrays[j] (below 0: left out)."""
    var members = String("")
    var args = List[Int]()
    var whole = name == "interpolate.ndbspline" or name == "interpolate.ndppoly"
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if arrays[j] < 0:
            continue
        if whole and (call.array_keys[j] == "k" or call.array_keys[j] == "nu"):
            var given = _whole_given(call, call.array_keys[j])
            if given.byte_length() > 0:
                members += (String(", ") if members.byte_length() > 0 else String("")) + "\"" + call.array_keys[j] + "\": "
                members += given
                continue
        # (the items of an array list stand one behind another under one key)
        var first = True
        var last = True
        for i in range(len(call.array_keys)):  # small-loop(as above)
            if call.array_keys[i] == call.array_keys[j] and arrays[i] >= 0:
                if i < j:
                    first = False
                if i > j:
                    last = False
        if first:
            if members.byte_length() > 0:
                members += ", "
            members += String("\"") + call.array_keys[j] + "\": "
            if not last:
                members += "["
        else:
            members += ", "
        members += String("{\"@input\": ") + String(len(args)) + "}"
        if last and not first:
            members += "]"
        args.append(arrays[j])
    return p.call(name, args, members + settings, dims)


def _keep_others(mut r: RuleBuild, call: RuleCall, but: Int) -> List[Int]:
    """Every array argument but number `but` kept for the backward: its value there, by argument (-1 for `but`)."""
    var kept = List[Int]()
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        kept.append(-1 if j == but else r.keep_input(call.array_inputs[j]))
    return kept^


def _entry(call: RuleCall, name: String) -> Int:
    """The place of array argument `name` among the node's, -1 when it was not given."""
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[j] == name:
            return j
    return -1


def _wants_only(call: RuleCall, r: RuleBuild, served: List[String]) -> Bool:
    """Every array argument that needs a gradient is one of `served`."""
    for j in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if not r.wants(call.array_inputs[j]):
            continue
        var found = False
        for k in range(len(served)):  # small-loop(a few names)
            if call.array_keys[j] == served[k]:
                found = True
        if not found:
            return False
    return True


def rule_reads_all(call: RuleCall) raises -> Bool:
    """Whether every argument of a map can be written into a call of a function again, and none is an array the answer is
    written into (what fills a part of the answer passes: no rule hands it on, and NaN is the usual one). The first statement
    of every map's rule: the maps' module's own until lane w1110b."""
    for k in range(len(call.values)):  # small-loop(the node's named values)
        var fine = True
        _ = _value_text(call.values[k], fine)
        if not fine and not (call.keys[k].startswith("fill_value") or call.keys[k] == "left" or call.keys[k] == "right"):
            return False
    return call.array("output") < 0 and call.array("out") < 0


# ================================================================================================ a dense layer in a statement
def _dense(mut s: RuleStatement, h: Int, weight: Int, bias: Int) raises -> Int:
    """h W' + b, W in torch's layout (outputs, inputs)."""
    var turned = s.p.transpose(weight)
    var y = s.p.matmul(h, turned)
    return s.p.add(y, bias)


def _bent(mut s: RuleStatement, h: Int, tanh: Bool) raises -> Int:
    """The activation: tanh, or a ReLU whose slope at 0 is 0."""
    if tanh:
        return s.p._unary(_OP_TANH, h)
    var none = s.p.number(h, Float32(0))
    var up = s.p.compare(RULE_GT, h, none)
    return s.p.pick(up, h, none)


# ================================================================================================ layout
def _count(dims: List[Int], start: Int, end: Int) -> Int:
    var n = 1
    for k in range(start, end):  # small-loop(the axes)
        n *= dims[k]
    return n


def _to_last(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    var order = List[Int]()
    for k in range(p.rank(v)):  # small-loop(the axes)
        if k != axis:
            order.append(k)
    order.append(axis)
    return p.permute(v, order)


def _points_first(mut p: RuleProgram, v: Int, at: Int, points: Int) raises -> Int:
    """v, whose axes at .. at + points - 1 are the points', as (points, the rest): two axes."""
    var order = List[Int]()
    for k in range(points):  # small-loop(the axes)
        order.append(at + k)
    for k in range(p.rank(v)):  # small-loop(the axes)
        if k < at or k >= at + points:
            order.append(k)
    var moved = p.permute(v, order)
    var dims = p.dims(moved)
    return p.reshape(moved, [_count(dims, 0, points), _count(dims, points, len(dims))])


def _eye(mut p: RuleProgram, n: Int) raises -> Int:
    return p.pattern(n, RULE_EQ)


def _take(mut p: RuleProgram, v: Int, ids: Int, n: Int) raises -> Int:
    """The rows of v that the n whole numbers `ids` name."""
    var dims = p.dims(v)
    dims[0] = n
    return p.node(_OP_TAKE, [v, ids], [0], List[Float32](), ShapeN.of(dims))


def _scatter(mut p: RuleProgram, rows: Int, ids: Int, n: Int) raises -> Int:
    """(n, width): row s is the sum of the rows whose number is s."""
    return p.node(_OP_SEGMENT_SUM, [rows, ids], [n], List[Float32](), ShapeN.of([n, p.dim(rows, 1)]))


def _axis_front(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """v as (its extent along `axis`, the rest): two axes."""
    return _points_first(p, v, axis, 1)


def _axis_home(mut p: RuleProgram, v: Int, dims: List[Int], axis: Int) raises -> Int:
    """The other way: v, (dims[axis], the rest), as an array of extents `dims`."""
    var front: List[Int] = [dims[axis]]
    var order = List[Int]()
    for d in range(len(dims)):  # small-loop(the axes)
        if d != axis:
            front.append(dims[d])
        order.append(0 if d == axis else (d + 1 if d < axis else d))
    return p.permute(p.reshape(v, front), order)


def _tiles(mut p: RuleProgram, n: Int, q: Int) raises -> Int:
    """(n, q): row i has its 1 in column i mod q."""
    var times = (n + q - 1) // q
    var block = p.reshape(_eye(p, q), [1, q, q])
    var many = _spread(p, block, [times, q, q])
    return p.narrow(p.reshape(many, [times * q, q]), 0, 0, n)


def _broadcast_places(mut p: RuleProgram, at: List[Int], m: Int, mut shape: List[Int]) raises -> List[Int]:
    """The axes' places (m, q_d), each with an axis of its own behind the m; `shape` what they broadcast to."""
    shape = List[Int](length=1, fill=m)
    for d in range(len(at)):  # small-loop(the axes)
        shape.append(p.dim(at[d], 1))
    var made = List[Int]()
    for d in range(len(at)):  # small-loop(the axes)
        var own = List[Int](length=len(at) + 1, fill=1)
        own[0] = m
        own[d + 1] = p.dim(at[d], 1)
        made.append(p.reshape(at[d], own))
    return made^


def _product_back(mut p: RuleProgram, held: List[Int], at: List[Int], weights: Int, g: Int, m: Int) raises -> Int:
    """(held.., curves): the gradient of the values whose products of `weights` (m, q0 q1 ..) make the answers, g (m, curves)."""
    var curves = p.dim(g, 1)
    var shape = List[Int]()
    var places = _broadcast_places(p, at, m, shape)
    var rows = p.mul(p.reshape(weights, [m, p.dim(weights, 1), 1]), p.reshape(g, [m, 1, curves]))
    var wide = shape.copy()
    wide.append(curves)
    var dims = held.copy()
    dims.append(curves)
    return _add_at(p, dims, places, shape, p.reshape(rows, wide))


struct _Picked(Movable):
    """Answers that read q neighbouring ones of n values, the first at `first`: the places (m, q) and, `pick`, (m, q, q),
    which column of a table over `_tiles` holds each of them. An answer may read past the values' ends (`loose`): `held`
    is then 0 there, and the place a value's own."""
    var m: Int
    var n: Int
    var q: Int
    var at: Int
    var pick: Int

    def __init__(out self, mut p: RuleProgram, first: Int, m: Int, n: Int, q: Int, loose: Bool) raises:
        self.m = m
        self.n = n
        self.q = q
        self.at = p.add(p.reshape(first, [m, 1]), p.reshape(_counting(p, q), [1, q]))
        var held = -1
        if loose:
            held = p.mul(p.compare(RULE_GE, self.at, p.number(self.at, Float32(0))),
                         p.compare(RULE_LT, self.at, p.number(self.at, Float32(n))))
            self.at = p.mul(self.at, held)
        self.pick = _index(p, _tiles(p, n, q), [self.at], [m, q])
        if loose:
            self.pick = p.mul(self.pick, p.reshape(held, [m, q, 1]))

    def back(self, mut p: RuleProgram, table: Int, g: Int) raises -> Int:
        """(n, curves): the gradient of the values, `table` (m, per, q) the answers for `_tiles`, g (m, per, curves)."""
        var curves = p.dim(g, 2)
        var rows = p.matmul(self.pick, p.matmul(p.transpose(table), g))
        return _add_at(p, [self.n, curves], [self.at], [self.m, self.q], p.reshape(rows, [self.m, self.q, curves]))

    def weights(self, mut p: RuleProgram, table: Int) raises -> Int:
        """(m, q): the weight of each value read, `table` (m, q) the answers for `_tiles`."""
        return p.reshape(p.matmul(self.pick, p.reshape(table, [self.m, self.q, 1])), [self.m, self.q])
