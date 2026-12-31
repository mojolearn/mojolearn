# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF ndimage's DISTANCE TRANSFORMS IN THE SPACING (lane w1248, 2026-12-31; a file of its own since audit w1248a, so that this
unit compiles nothing of a user's program), answered by image/rule_rows_image.mojo.

  distance_transform_edt, distance_transform_bf   the distance to the nearest zero z_i is sqrt(sum over the axes of (s_a (i_a - z_a))^2):
                         its gradient in the spacing s, at the zeros the function finds. The input is a mask

TIES. A distance is the least of the distances to the zeros, a selected value (torch.amin's kind): of several nearest zeros the one the
function names gives the slope. At one spacing for every axis an element beside a zero along each axis has such a tie.
CARE: once per node, output and set of shapes; the loops are over axes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting

comptime SPACING_RULE = 23502


def spacing_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return SPACING_RULE if name == "ndimage.distance_transform_edt" or name == "ndimage.distance_transform_bf" else -1


def spacing_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if spacing_find(name) < 0:
        return String("")
    return String(". Its rule serves sampling, of the Euclidean distance; the input is a mask")


def spacing_admits(call: RuleCall) -> Bool:
    """Whether the formula reads every tensor given for a setting: `sampling` alone."""
    for i in range(len(call.in_shapes)):  # small-loop(the node's inputs)
        var listed = False
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            listed = listed or call.array_inputs[k] == i
        if not listed:
            return False
    return call.array(String("distances")) < 0 and call.array(String("indices")) < 0


def spacing_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The Euclidean distance in the spacing, at the nearest zeros the function names; -1 where these arguments have none."""
    if call.complex or call.output != 0:
        return -1
    var spacing = s.arg(String("sampling"))
    var at = -1
    for k in range(len(s.array_keys)):  # small-loop(the node's array arguments)
        if s.array_keys[k] == "input":
            at = s.raw[k]
    if spacing < 0 or at < 0 or s.p.rank(at) < 1:
        return -1
    if call.text("metric", String("euclidean")) != "euclidean":
        return -1  # (the other metrics count steps, and read no spacing)
    var dims = s.p.dims(at)
    var rank = len(dims)
    if s.p.shapes[spacing].count() != 1 and s.p.shapes[spacing].count() != rank:
        return -1
    var full: List[Int] = [rank]
    for k in range(rank):  # small-loop(the array's axes)
        full.append(dims[k])
    var line = s.p.line(spacing)
    var members = rule_mark(String("input"), 0) + ", \"sampling\": {\"@value\": 1}, \"return_indices\": true"
    var found = s.p.call(call.name, [at, s.hold(line)], members, dims)
    var nearest = s.p.values(s.p.output(found, 1, full), True)
    var total = -1
    for a in range(rank):  # small-loop(the array's axes)
        var ones = List[Int](length=rank, fill=1)
        ones[a] = dims[a]
        var here = s.p.reshape(_counting(s.p, dims[a]), ones)
        var there = s.p.reshape(s.p.narrow(nearest, 0, a, 1), dims)
        var size = line if s.p.dim(line, 0) == 1 else s.p.narrow(line, 0, a, 1)
        var leg = s.p.mul(s.p.sub(here, there), size)
        var square = s.p.mul(leg, leg)
        total = square if total < 0 else s.p.add(total, square)
    var made = s.formula(String("where(gt(t,0),sqrt(where(gt(t,0),t,1)),0)"), [String("t")], [total])
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)
