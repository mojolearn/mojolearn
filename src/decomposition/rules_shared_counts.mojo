# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARE OF TWO ROWS OF COUNTS AS ITS OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
functions since lane w1110d, answered by decomposition/rule_rows_graphs.mojo): minmax_similarity and fingerprint_distances with
metric='minmax', sum of min(x, y) over sum of max(x, y) (autograd/function_rule_state.mojo). min and max of two equal counts take
half each. Packed bits (metric='tanimoto') have no rule.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement

comptime SHARED_COUNTS_FIRST = 21109

comptime _MOST_VALUES = 67108864


def shared_counts_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return SHARED_COUNTS_FIRST if name == "minmax_similarity" or name == "fingerprint_distances" else -1


def shared_counts_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves real counts (metric='minmax')") if shared_counts_find(name) >= 0 else String("")


def shared_counts_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula, -1 where these arguments have none here."""
    if call.complex or call.output != 0:
        return -1
    if call.name == "fingerprint_distances" and call.text("metric", String("tanimoto")) != "minmax":
        return -1  # (packed bits)
    var x = s.arg(String("X"))
    var y = s.arg(String("Y"))
    if y < 0:
        y = x
    if x < 0 or s.p.rank(x) != 2 or s.p.rank(y) != 2 or s.p.dim(x, 1) != s.p.dim(y, 1):
        return -1
    var n = s.p.dim(x, 0)
    var m = s.p.dim(y, 0)
    var w = s.p.dim(x, 1)
    if n * m * w > _MOST_VALUES:
        return -1
    var a = s.p.reshape(x, [n, 1, w])
    var b = s.p.reshape(y, [1, m, w])
    var share = s.formula(String("where(gt(b,0),t/where(gt(b,0),b,1),0)"), [String("t"), String("b")],
                          [s.p.sum(s.least_of(a, b), [2]), s.p.sum(s.most_of(a, b), [2])])
    if call.name == "minmax_similarity":
        return share
    return s.p.scale(share, Float32(-1))  # (the distance is 1 less it: the slope is the same)
