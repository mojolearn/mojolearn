# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE POWER TRANSFORM OF A TABLE'S COLUMNS AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the statistics' transforms since lane w1110e, answered by metricsfn/rule_rows_samples.mojo), over autograd/function_rule_state.mojo:
preprocessing.power_transform, each column at its best lambda, which moves with it, then centred and scaled. The transforms and the
best lambda's implicit rule are the statistics' (metricsfn/rules_power_transform.mojo), one body for both.

CARE: once per node and set of shapes; the loop is over the columns. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_checked
from metricsfn.rules_power_transform import power_best_lambda as _best_lambda, power_transformed as _transformed

comptime POWERS_RULE = 21114

comptime _MOST_COLUMNS = 64


def powers_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves the data; the settings are constants") if name == "preprocessing.power_transform" else String("")


def powers_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The transformed columns, -1 where these arguments have no formula here."""
    var x = s.arg(String("X"))
    if call.complex or x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if d > _MOST_COLUMNS or n < 2:
        return -1
    var johnson = call.text("method", String("yeo-johnson")) != "box-cox"
    var made = List[Int]()
    for j in range(d):  # driver-loop: over the columns, a lambda each
        var column = s.p.reshape(s.p.narrow(x, 1, j, 1), [n])
        var finder = String("stats.yeojohnson_normmax") if johnson else String("stats.boxcox_normmax")
        var words = String("\"x\": {\"@input\": 0}")
        if not johnson:
            words += ", \"method\": \"mle\""
        var found = s.p.reshape(s.p.call(finder, [s.hold(column)], words, List[Int]()), [1])
        var best = _best_lambda(s, column, found, johnson)
        var turned = _transformed(s, column, best, johnson)
        if call.truth("standardize", True):
            var apart = s.p.sub(turned, s.mean(turned, [0]))
            turned = s.p.div(apart, s.p.sqrt(s.mean(s.p.mul(apart, apart), [0])))
        made.append(s.p.reshape(turned, [n, 1]))
    var all = s.p.join(made, 1)
    stated_checked(s, all, s.answer, "0.0001")
    return all
