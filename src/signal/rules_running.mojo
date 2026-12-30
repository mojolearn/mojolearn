# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUNNING SUMS AND PRODUCTS (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; in the unit of their entry
table, `special`, since lane w1110e, answered by signal/rule_rows_special.mojo). cumsum: the running sum of G from the end. cumprod,
y_t = x_0 .. x_t: dx_i = sum_(t >= i) G_t y_t / x_i, refused where an element is 0.

CARE: the programs are built once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ

comptime RUNNING_RULE = 8963

comptime _OP_CUMSUM = 75  # autograd/ops_api.mojo's, which the kit has no method for


def running_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of cumsum or cumprod into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    var a = call.array("a")
    if a < 0 or call.in_ids[a]:
        return False
    var dims = call.in_shapes[a].dims()
    var axis = 0
    if call.at("axis") < 0:
        dims = [call.in_shapes[a].count()]
    else:
        axis = call.whole("axis", 0)
        if axis < 0:
            axis += len(dims)
        if axis < 0 or axis >= len(dims):
            return False
    var product = call.name == "cumprod"
    var x = -1
    var y = -1
    if product:
        var none = r.guard.number(a, Float32(0))
        var empty = r.guard.compare(RULE_EQ, a, none)
        r.refuse_if(empty, String("an element is 0, which the products after it cannot be divided by"))
        x = r.keep_input(a)
        y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var flow = p.reshape(g, dims)
    if product:
        var answers = p.reshape(y, dims)
        flow = p.mul(flow, answers)
    var shape = p.shapes[flow]
    var sums = p.node(_OP_CUMSUM, [flow], [axis, 0, 1], List[Float32](), shape)
    var back = p.reshape(sums, call.in_shapes[a].dims())
    if product:
        back = p.div(back, x)
    r.give(a, back)
    return True
