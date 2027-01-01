# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHAPE OF AN ANSWER THAT SYMBOLS CAN NOT SAY (lane w1378): the rules an entry names in `rule` of an answer, for a session's own
operations (src/core/schema/session_operations.tsv) and the products. Each is the operation's own, as NumPy and PyTorch have it:

  same        the first tensor's
  broadcast   all of them, aligned at their last axes, a length of 1 stretched
  matmul      a product of matrices; a tensor of one axis is a row on the left and a column on the right; transpose_a, transpose_b
  weighted    the first tensor's, its last axis as long as the second, a linear map's weight, has rows; of one axis it is one row, (1, o)
  outer       the two counts
  transpose   the axes a and b exchanged, the last two by default
  permute     the axes in the order dims
  reshape     shape, one -1 worked out; the counts must agree
  unsqueeze   a length of 1 put in at dim
  squeeze     without the axis dim where it is 1; without dim, without every 1
  expand      shape, which the tensor's axes must stretch to; -1 keeps one
  cat, stack  the tensors joined along dim; along a new axis dim
  reduce      without the axes dim (every one by default), or with a 1 there under keepdim
  reduce_all  reduce of several tensors: axes of 1 put in front until they have one count, and what the axes dim leave broadcast
  paired      reduce of samples that are paired value by value: they broadcast on the axes that go too; read flat, they hold one count
              (paired_or_one: or one of them a single number)
  matched     as paired, and along the axes that go a length of 1 is not stretched
  one_shape   reduce of samples of one shape
  but_along   reduce of samples of one shape but for the axes that go
  lead        the axes that the "..." of the tensors' shapes stand for, broadcast: of "[...,k]" those before the last, of "[...]" every one
  derivatives  an axis of diff_n + 1, and behind it broadcast
  drawn       size, which the tensors broadcast to; without it their broadcast, its leading axes of 1 dropped: a law's draws
  reduce_one  the same of one axis; of a tensor of that axis alone, one number in an axis of its own
  alike       the first tensor's, which every other must have
  items       each tensor holds one number or as many as the largest: the first's that holds as many, (1,) where each is a number
  each_matrix  the first tensor's axes before its last two: a number for each matrix of a stack
  pairs       two axes: the rows of the first and of the second, of the first alone its rows twice
  convolved   of two tensors of one count of axes, each axis by mode: 'full' n1 + n2 - 1, 'same' n1, 'valid' the longer less the shorter and
              one. Under 'valid' one of the two covers the other on every axis
  convolved_axes  the same along axes, every one by default; on another the two are paired, a length of 1 stretched, which 'valid' does not
              count either
  one_or_alike  each tensor holds one number, or has the one shape of every other that holds more: that shape
  along       the first tensor's, its axis dim (axis) as long as the number m, num, N or n of the call says, or as it is where that is None
  along_each  the first tensor's, each axis that axes (axis) names as long as s (shape, n) says: a Fourier transform of an array of numbers
  halved      the same, the last of those axes n // 2 + 1 long: of real numbers, the half that says the rest
  doubled     the same, the last of those axes 2 (m - 1) long where no length is given: back to real numbers
  loss        one number, as a tensor of 1 by 1; with reduction='none' a number for each of the input, whose shape the target must have
  class_loss  the same, with reduction='none' a number for each position: the input's shape without its last axis, the classes
  sequence_loss  the same, with reduction='none' a number for each of the input's axis 1, the sequences
  flatten     the axes start_dim to end_dim made one
  pad         pad's pairs of counts, before and after, added to the axes from the last one backwards
  tile        each axis as many times as reps (sizes) says, axes added in front where it lists more
  topk        k of the axis dim
  index_select  the axis dim as long as the second tensor has numbers
  slice       the positions start to stop of the axis dim, step apart
  repeat_interleave  the axis dim, each of it repeats times
  gather      the second tensor's, which must agree with the first on every axis but dim
  scatter_add, scatter, scatter_nd  the first's, held against the index and the source
  segments    num_segments rows for the first's
  embedding   the first tensor's (the ids), and the width of the second (the table)
  embedding_bag  a row for each bag
  one_hot     the first tensor's, and num_classes
  index       the index tensors' broadcast in the place of the axes they index
  einsum      what equation says
  fft, rfft, irfft  the transformed axes as long as n (s) says; of complex numbers, a last axis of 2; rfft keeps n // 2 + 1
  full, arange  the numbers of the call alone: shape; start, stop and step
  attention   the query's, its last axis as wide as value; the heads of the query are a multiple of the keys' (enable_gqa) or as many, and
              attn_mask stretches to the scores, batch by (heads by) queries by keys. Under num_heads the heads are cut from the query's last
              axis, which the answer keeps, and attn_mask is queries by keys, or batch * num_heads of those
  projected   steps by sequences by the columns of weight_hh: the hidden size, or under weight_hr the projection's, which is smaller

The last two read the tensors by their arguments' names (`shape_by_names`), for which of them are given decides what the others must be.

A rule reads the lengths of the tensors and the numbers the step gives, and refuses in words what the operation would refuse. The rules
from reduce on read those numbers with the entry's defaults (catalog/call_numbers.mojo). Serial by nature: a few axes a step. No
state."""
from catalog.call_numbers import CallNumbers
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_NUMBER, JSON_TRUE, JsonDoc, json_count, json_item, json_kind, json_member, json_number_int,
)

#: a slice's stop that is left out: past every axis's end
comptime _PAST_END = 1 << 60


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


def _gone(rank: Int, call: CallNumbers) raises -> List[Bool]:
    """Which of `rank` axes dim (axis) names, its default where the call leaves it out; every one where it is None."""
    var named = call.either("dim", "axis")
    var gone = List[Bool](length=rank, fill=not call.given(named))
    var axes = call.wholes(named)
    for k in range(len(axes)):  # small-loop(the axes reduced)
        gone[_axis(axes[k], rank)] = True
    return gone^


def _reduced(dims: List[Int], call: CallNumbers) raises -> List[Int]:
    """Without the axes dim (axis), or with a 1 there under keepdim."""
    var keeps = call.whole(call.either("keepdim", "keepdims"), 0, 0) != 0
    var gone = _gone(len(dims), call)
    var left = List[Int]()
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if not gone[k]:
            left.append(dims[k])
        elif keeps:
            left.append(1)
    return left^


def _reduced_all(given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    """reduce_all, as SciPy's tests read the axis of their samples (x_prep/axis_plan.mojo `_aligned`, `_broadcast`): each sample may have a
    length of its own along the axes that go."""
    var rank = 0
    for t in range(len(given)):  # small-loop(the step's tensors)
        rank = max(rank, len(given[t]))
    var left = List[Int]()
    for t in range(len(given)):  # small-loop(the step's tensors)
        var dims = given[t].copy()
        while len(dims) < rank:  # small-loop(a shape's axes)
            dims.insert(0, 1)
        left = broadcast_shapes(left, _reduced(dims, call))
    return left^


def _reduced_samples(rule: String, given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    """paired (x_prep/stats_summary_entry.mojo `_paired_plan`), paired_or_one and matched (x_prep/stats_measures_entry.mojo
    `_kendalltau`, `_paired`), one_shape and but_along (x_prep/stats_entry.mojo `_same_features`): reduce of samples, and what each holds them to."""
    var rank = 0
    var most = 1
    for t in range(len(given)):  # small-loop(the step's tensors)
        rank = max(rank, len(given[t]))
        most = max(most, _count(given[t]))
    if not call.given(call.either("dim", "axis")):  # (the samples are read flat)
        for t in range(len(given)):  # small-loop(the step's tensors)
            var numbers = _count(given[t])
            if rule != "but_along" and numbers != most and (numbers != 1 or rule != "paired_or_one"):
                raise Error("the samples are paired, a value beside a value, and one has " + String(numbers) + " where another has "
                            + String(most))
        return _reduced(List[Int](length=len(given[0]) if rule == "paired" else rank, fill=1), call)  # (paired keeps the first's axes)
    var gone = _gone(rank, call)
    var first = List[Int]()
    var whole = List[Int]()
    for t in range(len(given)):  # small-loop(the step's tensors)
        var dims = given[t].copy()
        if len(dims) != rank and (rule == "one_shape" or rule == "but_along"):
            raise Error("the samples must have one count of axes, got " + shape_text(given[0]) + " and "
                        + shape_text(given[t if t > 0 else len(given) - 1]))
        while len(dims) < rank:  # small-loop(a shape's axes)
            dims.insert(0, 1)
        if t == 0:
            first = dims.copy()
        for k in range(rank):  # small-loop(a shape's axes)
            if dims[k] == first[k]:
                continue
            if gone[k] and (rule == "matched" or rule == "one_shape"):
                raise Error("the samples are paired along axis " + String(k) + ", a value beside a value, and are " + String(first[k])
                            + " and " + String(dims[k]) + " long there")
            if not gone[k] and (rule == "one_shape" or rule == "but_along"):
                raise Error("the samples must have one shape except along axis, got " + shape_text(given[0]) + " and " + shape_text(given[t]))
            if gone[k] and rule == "but_along":
                dims[k] = first[k]  # (each sample has a length of its own there)
        whole = broadcast_shapes(whole, dims)
    return _reduced(whole, call)


def _drawn(given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    """drawn (core/stats_dist_entry.mojo `_rvs_shape`)."""
    var base = List[Int]()
    for t in range(len(given)):  # small-loop(the step's tensors)
        base = broadcast_shapes(base, given[t])
    while len(base) > 0 and base[0] == 1:  # small-loop(a shape's axes)
        _ = base.pop(0)
    if not call.given("size"):
        return base^
    var size = call.wholes("size")
    for k in range(len(size)):  # small-loop(a shape's axes)
        if size[k] < 0:
            raise Error("size must hold whole numbers of 0 or more, got " + shape_text(size))
    var wanted = size.copy()
    while len(wanted) < len(base):  # small-loop(a shape's axes)
        wanted.insert(0, 1)
    var ahead = len(wanted) - len(base)
    for k in range(len(base)):  # small-loop(a shape's axes)
        if base[k] != 1 and base[k] != wanted[ahead + k]:
            raise Error("size, " + shape_text(size) + ", does not match the shape that the parameters broadcast to, " + shape_text(base))
    return wanted^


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
    var asked = List[Bool](length=len(dims), fill=node < 0)
    if node >= 0:
        var axes = _wholes(plan, node, String("dim"))
        for k in range(len(axes)):  # small-loop(the axes squeezed)
            asked[_axis(axes[k], len(dims))] = True
    var left = List[Int]()
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if dims[k] != 1 or not asked[k]:
            left.append(dims[k])
    return left^


# ---- the rules that read the call's numbers


def _same_shape(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(a shape's axes)
        if a[k] != b[k]:
            return False
    return True


def _dim(call: CallNumbers, default: Int, rank: Int) raises -> Int:
    """The one axis that dim, or axis, names."""
    return _axis(call.whole(call.either("dim", "axis"), 0, default), rank)


def _lost(rule: String, dims: List[Int], call: CallNumbers) raises -> List[Int]:
    """A loss: one number, or under reduction='none' one for each that the rule says."""
    if call.word("reduction") != "none":
        var one: List[Int] = [1, 1]
        return one^
    if rule == "loss":
        return dims.copy()
    if rule == "sequence_loss":
        if len(dims) < 2:
            raise Error("the input needs an axis of steps and one of sequences, and is " + shape_text(dims))
        var rows: List[Int] = [dims[1]]
        return rows^
    var positions = dims.copy()
    if len(positions) > 0:
        _ = positions.pop()
    return positions^


def _padded(dims: List[Int], call: CallNumbers) raises -> List[Int]:
    var counts = call.wholes("pad")
    var rank = len(dims)
    if len(counts) == 0 or len(counts) % 2 != 0 or len(counts) // 2 > rank:
        raise Error("pad must list pairs of counts, before and after, for the last axes of a tensor of " + String(rank) + " axes, got "
                    + String(len(counts)) + " counts")
    var left = dims.copy()
    for p in range(len(counts) // 2):  # small-loop(a shape's axes, last to first)
        left[rank - 1 - p] += counts[2 * p] + counts[2 * p + 1]
        if left[rank - 1 - p] < 1:
            raise Error("pad leaves nothing of axis " + String(rank - 1 - p))
    return left^


def _flattened(dims: List[Int], call: CallNumbers) raises -> List[Int]:
    var rank = max(len(dims), 1)
    var first = _axis(call.whole("start_dim", 0, 0), rank)
    var last = _axis(call.whole("end_dim", 0, -1), rank)
    if last < first:
        raise Error("end_dim must not come before start_dim")
    var left = List[Int]()
    var many = 1
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if k < first or k > last:
            left.append(dims[k])
            continue
        many *= dims[k]
        if k == last:
            left.append(many)
    if len(dims) == 0:
        left.append(1)
    return left^


def _tiled(dims: List[Int], call: CallNumbers) raises -> List[Int]:
    var counts = call.wholes(call.either("reps", "sizes"))
    while len(counts) < len(dims):  # small-loop(a shape's axes)
        counts.insert(0, 1)
    if len(counts) > 4:
        raise Error("at most 4 axes can be repeated, and there are " + String(len(counts)))
    var ahead = len(counts) - len(dims)
    for k in range(len(counts)):  # small-loop(a shape's axes)
        if counts[k] < 1:
            raise Error("every count of repeats must be at least 1, got " + shape_text(counts))
        if k >= ahead:
            counts[k] *= dims[k - ahead]
    return counts^


def _sliced(length: Int, call: CallNumbers) raises -> Int:
    """How many positions start:stop:step picks of `length`, by Python's rule."""
    var step = call.whole("step", 0, 1)
    if step < 1:
        raise Error("step must be at least 1 (flip reverses an axis), got " + String(step))
    var first = call.whole("start", 0, 0)
    var stop = call.whole("stop", 0, _PAST_END) if call.given("stop") else _PAST_END
    first = min(max(first + length if first < 0 else first, 0), length)
    stop = min(max(stop + length if stop < 0 else stop, 0), length)
    if stop <= first:
        raise Error("the slice is empty: the axis is " + String(length) + " long")
    return (stop - first + step - 1) // step


def _along(rule: String, given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    """The rules that give the axis dim another length."""
    var dims = given[0].copy()
    var at = _dim(call, -1, len(dims))
    if rule == "topk":
        var k = call.whole("k", 0, 1)
        if k < 1 or k > dims[at]:
            raise Error("k must be from 1 to " + String(dims[at]) + ", the length of axis " + String(at) + ", got " + String(k))
        dims[at] = k
    elif rule == "slice":
        dims[at] = _sliced(dims[at], call)
    elif rule == "index_select":
        if len(given) < 2:
            raise Error("index is required")
        dims[at] = _count(given[1])
    else:
        var repeats = call.whole("repeats", 0, 1)
        if repeats < 1:
            raise Error("repeats must be at least 1, got " + String(repeats))
        dims[at] *= repeats
    return dims^


def _indexed(rule: String, given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    """gather, scatter_add and scatter: the index, and the source, held against the first tensor; the answer's shape."""
    var rank = len(given[0])
    for t in range(1, len(given)):  # small-loop(the step's tensors)
        if len(given[t]) != rank:
            raise Error("the tensors must have one count of axes, got " + shape_text(given[0]) + " and " + shape_text(given[t]))
    var at = _dim(call, 0, rank)
    ref index = given[1]
    for k in range(rank):  # small-loop(a shape's axes)
        if rule == "scatter":
            if (len(given) > 2 and index[k] > given[2][k]) or (k != at and index[k] > given[0][k]):
                raise Error("the index, " + shape_text(index) + ", must be no longer than the source on any axis, nor than the input, "
                            + shape_text(given[0]) + ", on any but axis " + String(at))
        elif k != at and index[k] != given[0][k]:
            raise Error("the index, " + shape_text(index) + ", must have the input's length, " + shape_text(given[0]) + ", on every axis but "
                        + String(at))
    if rule == "gather":
        return index.copy()
    if rule == "scatter_add" and len(given) > 2 and not _same_shape(index, given[2]):
        raise Error("the index, " + shape_text(index) + ", must have the shape of src, " + shape_text(given[2]))
    return given[0].copy()


def _scattered(given: List[List[Int]]) raises -> List[Int]:
    """scatter_nd: updates has the shape of indices without its last axis, then the data's axes behind those that axis names."""
    ref data = given[0]
    ref indices = given[1]
    var named = indices[len(indices) - 1] if len(indices) > 0 else 0
    if named < 1 or named > len(data):
        raise Error("the last axis of indices must be from 1 to " + String(len(data)) + " long, the count of data's axes, and indices is "
                    + shape_text(indices))
    var wanted = List[Int]()
    for k in range(len(indices) - 1):  # small-loop(a shape's axes)
        wanted.append(indices[k])
    for k in range(named, len(data)):  # small-loop(a shape's axes)
        wanted.append(data[k])
    var updates = given[2].copy()
    while len(wanted) > 0 and wanted[0] == 1:  # small-loop(axes of length 1 in front move nothing)
        _ = wanted.pop(0)
    while len(updates) > 0 and updates[0] == 1:  # small-loop(axes of length 1 in front move nothing)
        _ = updates.pop(0)
    if not _same_shape(wanted, updates):
        raise Error("updates must have the shape of indices without its last axis, then of data from axis " + String(named) + " on, and is "
                    + shape_text(given[2]))
    return data.copy()


def _bagged(given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    ref ids = given[0]
    ref table = given[1]
    if len(table) != 2 or (len(ids) != 1 and len(ids) != 2):
        raise Error("weight has two axes and input one or two, got " + shape_text(table) + " and " + shape_text(ids))
    var bags = ids[0]
    if len(ids) == 1:
        if len(given) < 3 or len(given[2]) != 1:
            raise Error("an input of one axis needs offsets, a list of where each bag starts")
        bags = given[2][0] - (1 if call.whole("include_last_offset", 0, 0) != 0 else 0)
        if bags < 1:
            raise Error("offsets must name one bag at least")
    var dims: List[Int] = [bags, table[1]]
    return dims^


def _picked(given: List[List[Int]], call: CallNumbers) raises -> List[Int]:
    """index: the index tensors broadcast, and stand where the first indexed axis stood when the indexed axes are neighbours, else first."""
    ref dims = given[0]
    var count = len(given) - 1
    if count < 1 or count > len(dims):
        raise Error("a tensor of " + String(len(dims)) + " axes takes from 1 to as many index tensors, got " + String(count))
    var axes = call.wholes("axes")
    for k in range(len(axes), count if len(axes) == 0 else 0):  # small-loop(the indexed axes: the first ones by default)
        axes.append(k)
    if len(axes) != count:
        raise Error("axes must name an axis for each of the " + String(count) + " index tensors, got " + String(len(axes)))
    var together = True
    for k in range(count):  # small-loop(the indexed axes)
        axes[k] = _axis(axes[k], len(dims))
        if k > 0 and axes[k] <= axes[k - 1]:
            raise Error("the indexed axes must be distinct and ascending")
        together = together and (k == 0 or axes[k] == axes[k - 1] + 1)
    var spread = given[1].copy()
    for t in range(2, len(given)):  # small-loop(the index tensors)
        spread = broadcast_shapes(spread, given[t])
    var left = List[Int]()
    if not together:
        left = spread.copy()
    for k in range(len(dims)):  # small-loop(a shape's axes)
        if together and k == axes[0]:
            for a in range(len(spread)):  # small-loop(a shape's axes)
                left.append(spread[a])
        if k not in axes:
            left.append(dims[k])
    return left^


def _of_term(dims: List[Int], letters: Int) -> List[Int]:
    """An operand as its term reads it: where it has more axes than the term has letters, without leading, then trailing, axes of 1."""
    var left = dims.copy()
    while len(left) > letters and left[0] == 1:  # small-loop(a shape's axes)
        _ = left.pop(0)
    while len(left) > letters and left[len(left) - 1] == 1:  # small-loop(a shape's axes)
        _ = left.pop()
    return left^


def _summed(given: List[List[Int]], call: CallNumbers, mut known: Bool) raises -> List[Int]:
    """einsum, of an equation without "..."."""
    var equation = call.word("equation").replace(" ", "")
    if equation.byte_length() == 0 or equation.find(".") >= 0:
        known = False
        return List[Int]()
    var arrow = equation.find("->")
    var left = String(equation[byte=0:arrow]) if arrow >= 0 else equation.copy()
    var said = List[String]()
    var cut = left.split(",")
    for t in range(len(cut)):  # small-loop(the operands)
        said.append(String(cut[t]))
    _ = left.byte_length()
    if len(said) != len(given):
        raise Error("the equation has " + String(len(said)) + " operand terms, and " + String(len(given)) + " operands are given")
    var sizes = List[Int](length=128, fill=0)
    var seen = List[Int](length=128, fill=0)
    for t in range(len(said)):  # small-loop(the operands)
        var letters = said[t].as_bytes()
        var dims = _of_term(given[t], len(letters))
        if len(dims) != len(letters):
            raise Error("the term '" + said[t] + "' names " + String(len(letters)) + " axes, and its operand is " + shape_text(given[t]))
        for k in range(len(letters)):  # small-loop(a shape's axes)
            var letter = Int(letters[k])
            if letter >= 128:
                raise Error("an axis is named by a letter from a to z or A to Z")
            if sizes[letter] > 1 and dims[k] > 1 and sizes[letter] != dims[k]:
                raise Error("the axis '" + String(said[t][byte=k:k + 1]) + "' is " + String(sizes[letter]) + " and " + String(dims[k]) + " long")
            sizes[letter] = max(sizes[letter], dims[k])
            seen[letter] += 1
    var answer = List[Int]()
    if arrow < 0:
        for letter in range(128):  # small-loop(the letters: those named once, in order)
            if seen[letter] == 1:
                answer.append(sizes[letter])
        return answer^
    var behind = String(equation[byte=arrow + 2:equation.byte_length()])
    var letters = behind.as_bytes()
    for k in range(len(letters)):  # small-loop(a shape's axes)
        var letter = Int(letters[k])
        if letter >= 128 or seen[letter] == 0:
            raise Error("the answer's axis '" + String(behind[byte=k:k + 1]) + "' is in no operand's term")
        answer.append(sizes[letter])
    return answer^


def _transformed(rule: String, dims: List[Int], call: CallNumbers) raises -> List[Int]:
    """A Fourier transform: of the one axis dim (n), or of those dim lists (s), every one where neither is given. Complex numbers are a last
    axis of 2, which dim does not count."""
    var left = dims.copy()
    if rule != "rfft":
        if len(dims) < 2 or dims[len(dims) - 1] != 2:
            raise Error("the input is complex: its last axis, of 2, holds the real and the imaginary part, and it is " + shape_text(dims))
        _ = left.pop()
    var rank = len(left)
    var lengths = call.wholes(call.either("s", "n"))
    var axes = call.wholes("dim")
    if len(lengths) > rank:
        raise Error("s names " + String(len(lengths)) + " axes, more than the input has")
    for k in range(rank - len(lengths) if len(lengths) > 0 else 0, rank if len(axes) == 0 else 0):  # small-loop(the last axes, or all)
        axes.append(k)
    if len(axes) > 3 or (len(lengths) > 0 and len(lengths) != len(axes)):
        raise Error("a transform takes at most 3 axes, with a length for each, got " + String(len(axes)) + " and " + String(len(lengths)))
    for i in range(len(axes)):  # small-loop(the transformed axes)
        var at = _axis(axes[i], rank)
        var length = lengths[i] if len(lengths) > 0 else -1
        var last = i == len(axes) - 1
        if length == -1:
            length = 2 * (left[at] - 1) if rule == "irfft" and last else left[at]
        if length < 1:
            raise Error("a transform of " + String(length) + " points is none")
        left[at] = length // 2 + 1 if rule == "rfft" and last else length
    if rule != "irfft":
        left.append(2)
    return left^


def _ranged(call: CallNumbers) raises -> List[Int]:
    var first = call.real("start", 0, Float64(0))
    var stop = call.real("stop", 0, Float64(0))
    if not call.given("stop"):  # (one number is the stop)
        stop = first
        first = Float64(0)
    var step = call.real("step", 0, Float64(1))
    if step == Float64(0):
        raise Error("step must not be 0")
    var span = (stop - first) / step
    if not (span > Float64(0)) or span > Float64(_PAST_END):
        raise Error("the range is empty")
    var count = Int(span)
    if Float64(count) < span:
        count += 1
    var dims: List[Int] = [count]
    return dims^


def _itemed(given: List[List[Int]]) raises -> List[Int]:
    """The shape of the first tensor that has as many numbers as the largest; each has that many or one (astro/astro_run.mojo `astro_plan`)."""
    var most = 1
    for t in range(len(given)):  # small-loop(the step's tensors)
        most = max(most, _count(given[t]))
    var first = -1
    for t in range(len(given)):  # small-loop(the step's tensors)
        var numbers = _count(given[t])
        if numbers != most and numbers != 1:
            raise Error("a tensor has " + String(numbers) + " numbers where the others have " + String(most) + ": one, or as many as the others")
        if first < 0 and numbers == most and (most > 1 or len(given[t]) > 0):
            first = t
    if first < 0:
        return List[Int](length=1, fill=1)
    return given[first].copy()


def _one_or_alike(given: List[List[Int]]) raises -> List[Int]:
    """The one shape of the tensors that hold more than one number; of numbers alone the first's that has an axis (mcrisk/mcrisk_run.mojo
    `McBroadcast`)."""
    var most = -1
    var first = -1
    for t in range(len(given)):  # small-loop(the step's tensors)
        if _count(given[t]) == 1:
            if first < 0 and len(given[t]) > 0:
                first = t
        elif most < 0:
            most = t
        elif not _same_shape(given[most], given[t]):
            raise Error("a tensor has the shape " + shape_text(given[t]) + " where another has " + shape_text(given[most])
                        + ": each holds one number, or has the one shape of the others")
    if most < 0 and first < 0:
        return List[Int]()
    return given[most if most >= 0 else first].copy()


def _convolved_shape(one: List[Int], two: List[Int], call: CallNumbers, by_axes: Bool) raises -> List[Int]:
    """convolved (signal/fn_entry.mojo, signal.convolve) and, `by_axes`, convolved_axes (signal/spectral_fn.mojo `convolve_spectra`): that
    one stretches an axis of length 1 whether axes names it or not, which every mode's count says too."""
    var rank = len(one)
    if len(two) != rank:
        raise Error("the two must have one count of axes, and are " + shape_text(one) + " and " + shape_text(two))
    var mode = call.word("mode")
    var chosen = List[Bool](length=rank, fill=not call.given("axes"))
    var axes = call.wholes("axes")
    for k in range(len(axes)):  # small-loop(the convolved axes)
        chosen[_axis(axes[k], rank)] = True
    var left = List[Int]()
    var covers = True
    var covered = True
    for k in range(rank):  # small-loop(a shape's axes)
        var longer = max(one[k], two[k])
        var shorter = min(one[k], two[k])
        if not chosen[k] and longer != shorter and shorter != 1:
            raise Error("axis " + String(k) + " is not convolved, and the two are " + String(one[k]) + " and " + String(two[k]) + " long on it")
        if chosen[k] and (shorter != 1 or not by_axes):
            covers = covers and one[k] >= two[k]
            covered = covered and two[k] >= one[k]
        if mode == "same":
            left.append(one[k])
        elif not chosen[k]:
            left.append(longer)
        else:
            left.append(longer - shorter + 1 if mode == "valid" else longer + shorter - 1)
    if mode == "valid" and not covers and not covered:
        raise Error("for mode='valid' one must be at least as long as the other on every axis, and they are " + shape_text(one) + " and "
                    + shape_text(two))
    return left^


def _lengthened(dims: List[Int], call: CallNumbers) raises -> List[Int]:
    """along: the axis dim as long as the call's m, num, N or n, the first of them that it gives."""
    var left = dims.copy()
    var at = _dim(call, -1, len(dims))
    var named: List[String] = ["m", "num", "N", "n"]
    for k in range(len(named)):  # small-loop(four names)
        if call.given(named[k]):
            left[at] = call.whole(named[k], 0, left[at])
            if left[at] < 1:
                raise Error(named[k] + " must be at least 1, got " + String(left[at]))
            return left^
    return left^


def _resized(rule: String, dims: List[Int], call: CallNumbers) raises -> List[Int]:
    """along_each, halved and doubled: a transform of the arrays of numbers, whose pairs are one complex number each and no axis. Its axes
    are those axes (axis) lists, else the last as many as it has lengths, else every one; its lengths s (shape, n), -1 for the array's."""
    var left = dims.copy()
    var rank = len(dims)
    var axes = call.wholes(call.either("axes", "axis"))
    var lengths = call.wholes(call.either("s", "shape") if call.given("s") or call.given("shape") else String("n"))
    if len(lengths) > rank:
        raise Error("there are " + String(len(lengths)) + " lengths, and the input has " + String(rank) + " axes")
    for k in range(rank - len(lengths) if len(lengths) > 0 else 0, rank if len(axes) == 0 else 0):  # small-loop(the last axes, or all)
        axes.append(k)
    if len(lengths) > 0 and len(lengths) != len(axes):
        raise Error("there are " + String(len(axes)) + " axes and " + String(len(lengths)) + " lengths")
    for i in range(len(axes)):  # small-loop(the transformed axes)
        var at = _axis(axes[i], rank)
        var last = i == len(axes) - 1
        var length = lengths[i] if len(lengths) > 0 else -1
        if length == -1:
            length = 2 * (left[at] - 1) if rule == "doubled" and last else left[at]
        if length < 1:
            raise Error("a transform of " + String(length) + " points is none")
        left[at] = length // 2 + 1 if rule == "halved" and last else length
    return left^


def _by_call(rule: String, given: List[List[Int]], call: CallNumbers, mut known: Bool) raises -> List[Int]:
    """The rules of the module note from reduce_one on; `known` False for a word that is none of them, or for too few tensors."""
    known = True
    var count = len(given)
    if rule == "drawn":
        return _drawn(given, call)
    if rule == "arange":
        return _ranged(call)
    if rule == "full":
        var dims = call.wholes("shape")
        for k in range(len(dims)):  # small-loop(a shape's axes)
            if dims[k] < 1:
                raise Error("shape must hold whole numbers of 1 or more, got " + shape_text(dims))
        known = len(dims) > 0
        return dims^
    if count == 0:
        known = False
        return List[Int]()
    if rule == "loss" or rule == "class_loss" or rule == "sequence_loss":
        if rule == "loss" and count > 1 and not _same_shape(given[0], given[1]):
            raise Error("target must have the input's shape, " + shape_text(given[0]) + ", and is " + shape_text(given[1]))
        return _lost(rule, given[0], call)
    if rule == "alike":
        for t in range(1, count):  # small-loop(the step's tensors)
            if not _same_shape(given[0], given[t]):
                raise Error("the tensors must have one shape, got " + shape_text(given[0]) + " and " + shape_text(given[t]))
        return given[0].copy()
    if rule == "paired" or rule == "paired_or_one" or rule == "matched" or rule == "one_shape" or rule == "but_along":
        return _reduced_samples(rule, given, call)
    if rule == "items":
        return _itemed(given)
    if rule == "one_or_alike":
        return _one_or_alike(given)
    if rule == "along":
        return _lengthened(given[0], call)
    if rule == "along_each" or rule == "halved" or rule == "doubled":
        known = call.whole("pairs", 0, 0) == 0  # (under pairs=True a real array's last axis may be the pair)
        return _resized(rule, given[0], call) if known else List[Int]()
    if count > 1 and (rule == "convolved" or rule == "convolved_axes"):
        return _convolved_shape(given[0], given[1], call, rule == "convolved_axes")
    if rule == "pairs" and len(given[0]) > 0:
        var pair: List[Int] = [given[0][0], given[1][0] if count > 1 and len(given[1]) > 0 else given[0][0]]
        return pair^
    if rule == "each_matrix" and len(given[0]) > 1:
        var dims = given[0].copy()
        _ = dims.pop()
        _ = dims.pop()
        return dims^
    if rule == "pad":
        return _padded(given[0], call)
    if rule == "flatten":
        return _flattened(given[0], call)
    if rule == "tile":
        return _tiled(given[0], call)
    if rule == "topk" or rule == "slice" or rule == "index_select" or rule == "repeat_interleave":
        return _along(rule, given, call)
    if rule == "one_hot":
        var dims = given[0].copy()
        var classes = call.whole("num_classes", 0, 0)
        if classes < 1:
            raise Error("num_classes must be at least 1, got " + String(classes))
        dims.append(classes)
        return dims^
    if rule == "einsum":
        return _summed(given, call, known)
    if rule == "fft" or rule == "rfft" or rule == "irfft":
        return _transformed(rule, given[0], call)
    if rule == "segments":
        var dims = given[0].copy()
        var segments = call.whole("num_segments", 0, 0)
        if len(dims) < 1 or segments < 1:
            raise Error("data needs an axis of rows, and num_segments must be at least 1, got " + String(segments))
        if count > 1 and _count(given[1]) != dims[0]:
            raise Error("segment_ids must hold one id for each of the " + String(dims[0]) + " rows of data, and holds " + String(_count(given[1])))
        dims[0] = segments
        return dims^
    if count > 1 and (rule == "gather" or rule == "scatter_add" or rule == "scatter"):
        return _indexed(rule, given, call)
    if count > 2 and rule == "scatter_nd":
        return _scattered(given)
    if count > 1 and rule == "index":
        return _picked(given, call)
    if count > 1 and rule == "embedding_bag":
        return _bagged(given, call)
    if count > 1 and rule == "embedding" and len(given[1]) > 0:
        var dims = given[0].copy()
        dims.append(given[1][len(given[1]) - 1])
        return dims^
    known = False
    return List[Int]()


# ---- the rules that read the tensors by their names


def _at_name(names: List[String], name: String) -> Int:
    for k in range(len(names)):  # small-loop(the step's tensors)
        if names[k] == name:
            return k
    return -1


def _attended(names: List[String], given: List[List[Int]], call: CallNumbers, mut known: Bool) raises -> List[Int]:
    """attention (autograd/nn_qkv.mojo `qkv_attention`, `_mask_strides`; autograd/session_ops_rest.mojo `sor_multihead_attention`
    under num_heads). What the symbols of the entry's shapes hold is not held again: one batch, one width of query and key, one length and
    count of heads of key and value."""
    var q = _at_name(names, String("query"))
    var k = _at_name(names, String("key"))
    var v = _at_name(names, String("value"))
    known = q >= 0 and k >= 0 and v >= 0
    if not known:
        return List[Int]()
    var dims = given[q].copy()
    var rank = len(dims)
    if len(given[k]) != rank or len(given[v]) != rank:
        raise Error("query, key and value must have one count of axes, and are " + shape_text(dims) + ", " + shape_text(given[k]) + " and "
                    + shape_text(given[v]))
    known = rank == 3 or rank == 4
    if not known:
        return List[Int]()
    var scores = dims.copy()
    scores[rank - 1] = given[k][rank - 2]
    if call.given("num_heads"):
        var heads = call.whole("num_heads", 0, 1)
        if heads < 1 or dims[rank - 1] % heads != 0:
            raise Error("the query's last axis, " + String(dims[rank - 1]) + " long, must be a multiple of num_heads, " + String(heads))
        # (a mask of every head: queries by keys, or one of those for each sequence and head, as session_ops_rest.mojo holds it)
        var masked = _at_name(names, String("attn_mask"))
        var one: List[Int] = [scores[rank - 2], scores[rank - 1]]
        var each: List[Int] = [dims[0] * heads, one[0], one[1]]
        if masked >= 0 and not _same_shape(given[masked], one) and not _same_shape(given[masked], each):
            raise Error("attn_mask must be " + shape_text(one) + " or " + shape_text(each) + ", and is " + shape_text(given[masked]))
        return dims^
    else:
        dims[rank - 1] = given[v][rank - 1]
        if rank == 4:
            var heads = given[k][1]
            if scores[1] != heads and call.whole("enable_gqa", 0, 0) == 0:
                raise Error("the query has " + String(scores[1]) + " heads and the keys " + String(heads)
                            + ": give enable_gqa=True for grouped-query attention")
            if heads < 1 or scores[1] % heads != 0:
                raise Error("the heads of the query, " + String(scores[1]) + ", must be a multiple of those of the keys, " + String(heads))
    var m = _at_name(names, String("attn_mask"))
    if m >= 0:
        ref mask = given[m]
        var ahead = len(scores) - len(mask)
        var fits = ahead >= 0
        for a in range(len(mask) if fits else 0):  # small-loop(a shape's axes)
            fits = fits and (mask[a] == 1 or mask[a] == scores[ahead + a])
        if not fits:
            raise Error("attn_mask, " + shape_text(mask) + ", does not stretch to the scores, " + shape_text(scores))
    return dims^


def _projected(names: List[String], given: List[List[Int]], mut known: Bool) raises -> List[Int]:
    """projected (autograd/rules_recurrent.mojo `rnn_scan_op`; autograd/projected_lstm.mojo under weight_hr)."""
    var x = _at_name(names, String("input"))
    var w = _at_name(names, String("weight_hh"))
    known = x >= 0 and w >= 0 and len(given[x]) == 3 and len(given[w]) == 2
    if not known:
        return List[Int]()
    var width = given[w][1]
    var r = _at_name(names, String("weight_hr"))
    if r < 0:
        if given[w][0] != 4 * width:
            raise Error("without weight_hr, weight_hh must be (4 * hidden, hidden), and is " + shape_text(given[w]))
    elif width >= given[w][0] // 4:
        raise Error("under weight_hr, (projection, hidden), the projection must be smaller than the hidden size, and weight_hh is "
                    + shape_text(given[w]))
    var dims: List[Int] = [given[x][0], given[x][1], width]
    return dims^


def reads_names(rule: String) -> Bool:
    """Whether `rule` is one of `shape_by_names`, and not of `answer_shape`."""
    return rule == "attention" or rule == "projected"


def shape_by_names(rule: String, names: List[String], given: List[List[Int]], call: CallNumbers, mut known: Bool) raises -> List[Int]:
    """`answer_shape`, by a rule that reads the tensors by their arguments' names: names[k] is the argument that `given[k]` is the shape of."""
    return _attended(names, given, call, known) if rule == "attention" else _projected(names, given, known)


def answer_shape(rule: String, plan: JsonDoc, values: Int, given: List[List[Int]], call: CallNumbers, mut known: Bool) raises -> List[Int]:
    """The shape of an answer by `rule` (module note): `given`, the shapes of the step's tensors in the order of the arguments; `values`, the
    node of the step's other arguments (-1: none), and `call` the same with the entry's defaults. `known` False where the rule can not
    say; a step that the operation would refuse raises its reason."""
    var said = _by_call(rule, given, call, known)
    if known or len(given) == 0:
        return said^
    known = True
    if rule == "same":
        return given[0].copy()
    if rule == "broadcast" or rule == "lead" or rule == "derivatives":  # (of lead `given` are the leading axes alone: composition.mojo `_ruled`)
        var dims = given[0].copy()
        for t in range(1, len(given)):  # small-loop(the step's tensors)
            dims = broadcast_shapes(dims, given[t])
        if rule == "derivatives":
            dims.insert(0, call.whole("diff_n", 0, 0) + 1)
        return dims^
    if rule == "matmul" and len(given) == 2:
        var left = given[0].copy()
        var right = given[1].copy()
        if json_kind(plan, json_member(plan, values, "transpose_a")) == JSON_TRUE:
            left = _turned(left)
        if json_kind(plan, json_member(plan, values, "transpose_b")) == JSON_TRUE:
            right = _turned(right)
        return _product(left, right)
    if rule == "weighted" and len(given) > 1 and len(given[0]) > 0 and len(given[1]) == 2:
        var dims = given[0].copy()
        if len(dims) == 1:
            dims.insert(0, 1)
        dims[len(dims) - 1] = given[1][0]
        return dims^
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
        return _reduced(given[0], call)
    if rule == "reduce_all":
        return _reduced_all(given, call)
    if rule == "reduce_one":
        var left = _reduced(given[0], call)
        if len(left) == 0:
            left.append(1)
        return left^
    known = False
    return List[Int]()
