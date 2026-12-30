# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN AREA AND A DIVERGENCE (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since lane
w1110e, answered by metricsfn/rule_rows_metrics.mojo): metrics.auc is the trapezoid rule's sum, its sign that of the direction of x;
metrics.kl_divergence sum P log(P / Q): log(P / Q) + 1 and -P / Q.

CARE: the programs are built once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_GT
from autograd.function_rule_steps import _not_positive

comptime AREAS_RULE = 8966

comptime _OP_LOG = 10  # autograd/ops_api.mojo's, which the kit has no method for


def areas_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of one of the two into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    return _area(call, r) if call.name == "metrics.auc" else _divergence(call, r)


def _area(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ix = call.array("x")
    var iy = call.array("y")
    if ix < 0 or iy < 0 or call.in_shapes[ix].ndim != 1 or call.in_shapes[iy].ndim != 1:
        return False
    var n = call.in_shapes[ix].d[0]
    if n < 2 or call.in_shapes[iy].d[0] != n:
        return False
    var x = r.keep_input(ix)
    var y = r.keep_input(iy)
    var g = r.gradient()
    ref p = r.backward
    x = p.values(x, call.in_ids[ix])
    y = p.values(y, call.in_ids[iy])
    var first = p.narrow(x, 0, 0, 1)
    var last = p.narrow(x, 0, n - 1, 1)
    var falls = p.compare(RULE_GT, first, last)
    var down = p.number(first, Float32(-1))
    var up = p.number(first, Float32(1))
    var side = p.pick(falls, down, up)
    var weight = p.reshape(g, [1])
    weight = p.mul(weight, side)
    weight = p.scale(weight, Float32(0.5))
    var x_later = p.narrow(x, 0, 1, n - 1)
    var x_earlier = p.narrow(x, 0, 0, n - 1)
    var y_later = p.narrow(y, 0, 1, n - 1)
    var y_earlier = p.narrow(y, 0, 0, n - 1)
    var widths = p.sub(x_later, x_earlier)
    var heights = p.add(y_later, y_earlier)
    widths = p.mul(widths, weight)
    heights = p.mul(heights, weight)
    var width_begins = p.pad(widths, 0, 0, 1)
    var width_ends = p.pad(widths, 0, 1, 0)
    var by_y = p.add(width_begins, width_ends)
    var height_begins = p.pad(heights, 0, 0, 1)
    var height_ends = p.pad(heights, 0, 1, 0)
    var by_x = p.sub(height_ends, height_begins)
    r.give(iy, by_y)
    r.give(ix, by_x)
    return True


def _divergence(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ip = call.array("P")
    var iq = call.array("Q")
    if (ip < 0 or iq < 0 or call.in_ids[ip] or call.in_ids[iq] or call.in_shapes[ip].ndim != 1
            or call.in_shapes[iq].ndim != 1):  # (a column beside a line would spread into a matrix)
        return False
    var flag = _not_positive(r.guard, iq)
    if r.wants(ip):
        var more = _not_positive(r.guard, ip)
        flag = r.guard.add(flag, more)
    r.refuse_if(flag, String("a probability is not above 0, where its logarithm has no derivative"))
    var a = r.keep_input(ip)
    var b = r.keep_input(iq)
    var g = r.gradient()
    ref p = r.backward
    var weight = p.reshape(g, List[Int](length=p.rank(a), fill=1))
    var ratio = p.div(a, b)
    if r.wants(ip):
        var logs = p._unary(_OP_LOG, ratio)
        var one = p.number(logs, Float32(1))
        var slope = p.add(logs, one)
        var back = p.mul(slope, weight)
        r.give(ip, back)
    if r.wants(iq):
        var pulled = p.mul(ratio, weight)
        var back = p.scale(pulled, Float32(-1))
        r.give(iq, back)
    return True
