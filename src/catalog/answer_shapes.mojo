# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHAPE OF AN ANSWER THAT SYMBOLS CAN NOT SAY (lane w1378): the rules an entry names in `rule` of an answer, for a session's own
operations (src/core/schema/session_operations.tsv) and the products. Each is the operation's own, as NumPy and PyTorch have it:

  same        the first tensor's
  broadcast   all of them, aligned at their last axes, a length of 1 stretched
  matmul      a product of matrices; a tensor of one axis is a row on the left and a column on the right; transpose_a, transpose_b
  outer       the two counts
  transpose   the axes a and b exchanged, the last two by default
  permute     the axes in the order dims
  reshape     shape, one -1 worked out; the counts must agree
  unsqueeze   a length of 1 put in at dim
  squeeze     without the axis dim where it is 1; without dim, without every 1
  expand      shape, which the tensor's axes must stretch to; -1 keeps one
  cat, stack  the tensors joined along dim; along a new axis dim
  reduce      without the axes dim (every one by default), or with a 1 there under keepdim
  loss        one number; with reduction='none' it is not said here (a class's loss has no axis of classes)

A rule reads the lengths of the tensors and the numbers the step gives, and refuses in words what the operation would refuse. Serial by
nature: a few axes a step. No state."""
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_TRUE, JsonDoc, json_count, json_item, json_kind, json_member, json_number_int, json_string,
)


def shape_text(dims: List[Int]) -> String:
    var text = String("(")
    for k in range(len(dims)):  # small-loop(a shape's axes)
        text += (", " if k > 0 else "") + String(dims[k])
    return text + ("," if len(dims) == 1 else "") + ")"


def broadcast_shapes(a: List[Int], b: List[Int]) raises -> List[Int]:
    """The NumPy broadcast of two shapes."""
    var rank = max(len(a), len(b))
    var dims = List[Int](length=rank, fill=1)
    for k in range(rank):  # small-loop(a shape's axes, last to first)
        var one = a[len(a) - 1 - k] if k < len(a) else 1
        var two = b[len(b) - 1 - k] if k < len(b) else 1
        if one != two and one != 1 and two != 1:
            raise Error("the shapes " + shape_text(a) + " and " + shape_text(b) + " do not broadcast")
        dims[rank - 1 - k] = one if two == 1 else two
    return dims^


def _axis(axis: Int, rank: Int) raises -> Int:
    if axis < -rank or axis >= rank:
        raise Error("axis " + String(axis) + " is out of range for a tensor of " + String(rank) + " axes")
    return axis + rank if axis < 0 else axis


def _given(plan: JsonDoc, values: Int, name: String, other: String) -> Int:
    """The value a step gives under either name, -1 for neither or null."""
    var node = json_member(plan, values, name)
    if json_kind(plan, node) == JSON_NULL:
        node = json_member(plan, values, other)
    return -1 if json_kind(plan, node) == JSON_NULL else node


def _wholes(plan: JsonDoc, node: Int, name: String) raises -> List[Int]:
    """A whole number, or a list of them."""
    var numbers = List[Int]()
    if json_kind(plan, node) == JSON_NUMBER:
        numbers.append(json_number_int(plan, node))
        return numbers^
    for k in range(json_count(plan, node)):  # small-loop(a shape's axes)
        var item = json_item(plan, node, k)
        if json_kind(plan, item) != JSON_NUMBER:
            raise Error(name + " must be a whole number or a list of them")
        numbers.append(json_number_int(plan, item))
    if json_kind(plan, node) != JSON_ARRAY:
        raise Error(name + " must be a whole number or a list of them")
    return numbers^


def _whole(plan: JsonDoc, node: Int, name: String, default: Int) raises -> Int:
    if node < 0:
        return default
    var numbers = _wholes(plan, node, name)
    if len(numbers) != 1:
        raise Error(name + " must be one whole number")
    return numbers[0]


def _count(dims: List[Int]) -> Int:
    var count = 1
    for k in range(len(dims)):  # small-loop(a shape's axes)
        count *= dims[k]
    return count


def _turned(dims: List[Int]) -> List[Int]:
    """A matrix's shape with its last two axes exchanged; a vector's as it is."""
    var turned = dims.copy()
    var rank = len(dims)
    if rank >= 2:
        turned[rank - 1] = dims[rank - 2]
        turned[rank - 2] = dims[rank - 1]
    return turned^


def _product(a: List[Int], b: List[Int]) raises -> List[Int]:
    if len(a) == 0 or len(b) == 0:
        raise Error("a product of matrices takes tensors of one axis or more")
    var left = a.copy()
    var right = b.copy()
    if len(a) == 1:
        left.insert(0, 1)
    if len(b) == 1:
        right.append(1)
    var m = len(left)
    var n = len(right)
    if left[m - 1] != right[n - 2]:
        raise Error("the first has " + String(left[m - 1]) + " columns and the second " + String(right[n - 2]) + " rows: the shapes are "
                    + shape_text(a) + " and " + shape_text(b))
    var lead = List[Int]()
    for k in range(m - 2):  # small-loop(a stack's axes)
        lead.append(left[k])
    var other = List[Int]()
    for k in range(n - 2):  # small-loop(a stack's axes)
        other.append(right[k])
    var dims = broadcast_shapes(lead, other)
    if len(a) > 1:
        dims.append(left[m - 2])
    if len(b) > 1:
        dims.append(right[n - 1])
    return dims^


def _reshaped(dims: List[Int], var wanted: List[Int]) raises -> List[Int]:
    var open_at = -1
    var rest = 1
    for k in range(len(wanted)):  # small-loop(a shape's axes)
        if wanted[k] == -1 and open_at < 0:
            open_at = k
        elif wanted[k] < 1:
            raise Error("shape must hold whole numbers of 1 or more, and one -1 at most, got " + shape_text(wanted))
        else:
            rest *= wanted[k]
    var count = _count(dims)
    if count % rest != 0 or (open_at < 0 and count != rest):
        raise Error("a tensor of the shape " + shape_text(dims) + " has " + String(count) + " numbers, which " + shape_text(wanted)
                    + " does not hold")
    if open_at >= 0:
        wanted[open_at] = count // rest
    return wanted^


def _expanded(dims: List[Int], var wanted: List[Int]) raises -> List[Int]:
    var ahead = len(wanted) - len(dims)
    if ahead < 0:
        raise Error("a tensor of the shape " + shape_text(dims) + " does not expand to fewer axes, " + shape_text(wanted))
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if wanted[ahead + k] == -1:
            wanted[ahead + k] = dims[k]
        elif dims[k] != 1 and dims[k] != wanted[ahead + k]:
            raise Error("a tensor of the shape " + shape_text(dims) + " does not expand to " + shape_text(wanted))
    return wanted^


def _joined(given: List[List[Int]], axis: Int, fresh: Bool) raises -> List[Int]:
    """cat, and, `fresh`, stack."""
    var dims = given[0].copy()
    var at = _axis(axis, len(dims) + (1 if fresh else 0))
    var total = 0
    for t in range(len(given)):  # small-loop(the tensors joined)
        var alike = len(given[t]) == len(dims)
        for k in range(len(dims) if alike else 0):  # small-loop(a shape's axes)
            alike = alike and (given[t][k] == dims[k] or (k == at and not fresh))
        if not alike:
            raise Error("the tensors joined must agree on every other axis, got " + shape_text(dims) + " and " + shape_text(given[t]))
        total += 0 if fresh else given[t][at]
    if fresh:
        dims.insert(at, len(given))
    else:
        dims[at] = total
    return dims^


def _reduced(plan: JsonDoc, values: Int, dims: List[Int]) raises -> List[Int]:
    var node = _given(plan, values, String("dim"), String("axis"))
    var keeps = json_kind(plan, _given(plan, values, String("keepdim"), String("keepdims"))) == JSON_TRUE
    var gone = List[Bool](length=len(dims), fill=node < 0)
    if node >= 0:
        var axes = _wholes(plan, node, String("dim"))
        for k in range(len(axes)):  # small-loop(the axes reduced)
            gone[_axis(axes[k], len(dims))] = True
    var left = List[Int]()
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if not gone[k]:
            left.append(dims[k])
        elif keeps:
            left.append(1)
    return left^


def _permuted(plan: JsonDoc, values: Int, dims: List[Int]) raises -> List[Int]:
    var order = _wholes(plan, _given(plan, values, String("dims"), String("axes")), String("dims"))
    var seen = List[Bool](length=len(dims), fill=False)
    var turned = List[Int]()
    for k in range(len(order)):  # small-loop(a shape's axes)
        var at = _axis(order[k], len(dims))
        if seen[at]:
            raise Error("dims names axis " + String(at) + " twice")
        seen[at] = True
        turned.append(dims[at])
    if len(order) != len(dims):
        raise Error("dims must name each of the " + String(len(dims)) + " axes once, got " + String(len(order)))
    return turned^


def _squeezed(plan: JsonDoc, values: Int, dims: List[Int]) raises -> List[Int]:
    var node = _given(plan, values, String("dim"), String("axis"))
    var at = _axis(_whole(plan, node, String("dim"), 0), len(dims)) if node >= 0 else -1
    var left = List[Int]()
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if dims[k] != 1 or (at >= 0 and k != at):
            left.append(dims[k])
    return left^


def answer_shape(rule: String, plan: JsonDoc, values: Int, given: List[List[Int]], mut known: Bool) raises -> List[Int]:
    """The shape of an answer by `rule` (module note): `given`, the shapes of the step's tensors in the order of the arguments, one at least;
    `values`, the node of the step's other arguments (-1: none). `known` False where the rule can not say; a step that the operation would
    refuse raises its reason."""
    known = True
    if rule == "same":
        return given[0].copy()
    if rule == "broadcast":
        var dims = given[0].copy()
        for t in range(1, len(given)):  # small-loop(the step's tensors)
            dims = broadcast_shapes(dims, given[t])
        return dims^
    if rule == "matmul" and len(given) == 2:
        var left = given[0].copy()
        var right = given[1].copy()
        if json_kind(plan, json_member(plan, values, "transpose_a")) == JSON_TRUE:
            left = _turned(left)
        if json_kind(plan, json_member(plan, values, "transpose_b")) == JSON_TRUE:
            right = _turned(right)
        return _product(left, right)
    if rule == "outer" and len(given) == 2:
        var counts: List[Int] = [_count(given[0]), _count(given[1])]
        return counts^
    if rule == "transpose":
        var dims = given[0].copy()
        var one = _axis(_whole(plan, _given(plan, values, String("a"), String("a")), String("a"), -2), len(dims))
        var two = _axis(_whole(plan, _given(plan, values, String("b"), String("b")), String("b"), -1), len(dims))
        var kept = dims[one]
        dims[one] = dims[two]
        dims[two] = kept
        return dims^
    if rule == "permute":
        return _permuted(plan, values, given[0])
    if rule == "reshape":
        return _reshaped(given[0], _wholes(plan, json_member(plan, values, "shape"), String("shape")))
    if rule == "expand":
        return _expanded(given[0], _wholes(plan, json_member(plan, values, "shape"), String("shape")))
    if rule == "unsqueeze":
        var dims = given[0].copy()
        var node = _given(plan, values, String("dim"), String("axis"))
        if node < 0:
            raise Error("dim is required")
        dims.insert(_axis(_whole(plan, node, String("dim"), 0), len(dims) + 1), 1)
        return dims^
    if rule == "squeeze":
        return _squeezed(plan, values, given[0])
    if rule == "cat" or rule == "stack":
        return _joined(given, _whole(plan, _given(plan, values, String("dim"), String("axis")), String("dim"), 0), rule == "stack")
    if rule == "reduce":
        return _reduced(plan, values, given[0])
    if rule == "loss" and json_string(plan, json_member(plan, values, "reduction")) != "none":
        return List[Int]()
    known = False
    return List[Int]()
