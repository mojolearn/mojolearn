# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cluster's TWO FUNCTIONS WITH A DERIVATIVE (lanes w1106g and w1097a; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
functions since lane w1110e, answered by cluster/rule_rows_cluster.mojo):

  cluster.estimate_bandwidth         the mean distance to the k-th neighbour, its own formula (autograd/function_rule_state.mojo)
  cluster.vq.whiten                  a matrix over its columns' deviations (autograd/function_rule_scaled.mojo)

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_rows import _apart_squared
from autograd.function_rule_scaled import scaled_by_columns
from autograd.function_rule_state import RuleStatement, stated_checked

comptime WHITEN_RULE = 8967
comptime BANDWIDTH_RULE = EMBEDDINGS_FIRST + 5

comptime _MOST_VALUES = 67108864


def cluster_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "cluster.estimate_bandwidth":
        return String(". Its rule serves the data; the settings are constants")
    if name == "cluster.vq.whiten":
        return String(". Its rule serves a matrix")
    return String("")


def whiten_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of whiten into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    var x = call.array("obs")
    return x >= 0 and scaled_by_columns(call, r, x, String("standard"), False)


def bandwidth_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The bandwidth's formula, -1 where these arguments have none here."""
    var x = s.arg(String("X"))
    if call.complex or x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    var drawn = call.whole("n_samples", 0)
    if n * n * s.p.dim(x, 1) > _MOST_VALUES or drawn > 0 and drawn < n:
        return -1
    var k = max(1, Int(Float64(n) * call.real("quantile", 0.3)))
    if k > n:
        return -1
    var ordered = s.sorted(_apart_squared(s, x))
    var each = s.formula(String("where(gt(d,0),sqrt(where(gt(d,0),d,1)),0)"), [String("d")], [s.p.narrow(ordered, 1, k - 1, 1)])
    var made = s.p.reshape(s.mean(each, [0]), call.out_shape.dims())
    stated_checked(s, made, s.answer, "0.0001")
    return made
