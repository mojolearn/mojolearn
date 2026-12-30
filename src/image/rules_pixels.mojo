# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""feature_extraction.image.img_to_graph AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the function since lane w1110e, answered by image/rule_rows_image.mojo), over autograd/function_rule_state.mojo: |x_i - x_j| of
two neighbours, the values on the diagonal.

CARE: once per node, output and set of shapes; one loop over an image's axes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _counting, _index
from autograd.rule_sparse import sparse_lines

comptime PIXELS_RULE = EMBEDDINGS_FIRST + 3


def pixels_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "feature_extraction.image.img_to_graph":
        return String("")
    return String(". Its rule serves an image of at most 4096 pixels, without a mask")


def pixels_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The places of a sparse graph's values, which their statement reads, and their extents."""
    var image = call.array("img")
    if call.output == 1 and image >= 0:
        outputs = [STATED_WHOLE + 2, STATED_WHOLE + 3]
        dims = [[call.out_shape.count()], [call.in_shapes[image].count() + 1]]


def pixels_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The graph's formula, -1 where these arguments have none here."""
    var x = s.arg(String("img"))
    if call.complex or x < 0 or s.arg(String("mask")) >= 0 or s.p.rank(x) < 2 or s.p.rank(x) > 3:
        return -1
    var n = s.p.shapes[x].count()
    if n > 4096:
        return -1
    var line = s.p.line(x)
    # how many steps apart two pixels are, over the axes
    var apart = s.p.full([n, n], Float32(0))
    var place = _counting(s.p, n)
    var step = n
    for axis in range(s.p.rank(x)):  # small-loop(the image's axes: at most 3)
        var extent = s.p.dim(x, axis)
        step = step // extent
        var names: List[String] = [String("k"), String("s"), String("e")]
        var at = s.formula(String("Q=floor((k+0.5)/s); Q-e*floor((Q+0.5)/e)"), names, [place, s.constant(Float64(step)), s.constant(Float64(extent))])
        apart = s.p.add(apart, s.p.abs(s.p.sub(s.p.reshape(at, [n, 1]), s.p.reshape(at, [1, n]))))
    var beside = s.p.compare(RULE_EQ, apart, s.p.number(apart, Float32(1)))
    var steps = s.p.abs(s.p.sub(s.p.reshape(line, [n, 1]), s.p.reshape(line, [1, n])))
    var table = s.p.add(s.p.mul(steps, beside), s.p.mul(s.p.pattern(n, RULE_EQ), s.p.reshape(line, [n, 1])))
    if call.output == 0:
        stated_checked(s, table, s.answer)
        return s.p.reshape(table, call.out_shape.dims())
    if call.output != 1 or len(s.others) != 2:
        return -1
    var count = call.out_shape.count()
    var made = _index(s.p, table, [sparse_lines(s, s.others[1], count), s.others[0]], [count])
    stated_checked(s, made, s.answer)
    return made
