# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS THE TIME SERIES RULES SHARE (tsml/rules_tsml.mojo, tsml/rules_tsml_fits.mojo): a set of series in one shape, a setting of the
node handed on, the distances of two sets under the node's own metric. CARE: once per binding. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue


def as_sets(mut s: RuleStatement, x: Int) raises -> Int:
    """A set of series as (series, times, d)."""
    var rank = s.p.rank(x)
    if rank == 1:
        return s.p.reshape(x, [1, s.p.dim(x, 0), 1])
    if rank == 2:
        return s.p.reshape(x, [s.p.dim(x, 0), s.p.dim(x, 1), 1])
    return x


def own_value(call: RuleCall, key: String, mut keys: List[String], mut values: List[SchemaValue]):
    """The node's own value of `key`, where it named one."""
    var k = call.at(key)
    if k >= 0:
        keys.append(key.copy())
        values.append(call.values[k].copy())


def metric_values(call: RuleCall, metric: String, mut keys: List[String], mut values: List[SchemaValue]):
    """The node's own settings of a distance: gamma of 'softdtw', the band of 'dtw'."""
    if metric == "softdtw":
        own_value(call, String("gamma"), keys, values)
        return
    own_value(call, String("global_constraint"), keys, values)
    own_value(call, String("sakoe_chiba_radius"), keys, values)
    own_value(call, String("itakura_max_slope"), keys, values)


def sets_apart(call: RuleCall, mut s: RuleStatement, x: Int, c: Int, metric: String) raises -> Int:
    """The distances of the sets x and c, (n, times, d) each, under `metric` with the node's own settings of it: (n of x, n of c)."""
    var dims: List[Int] = [s.p.dim(x, 0), s.p.dim(c, 0)]
    var keys = List[String]()
    var values = List[SchemaValue]()
    var name = String("tsml.cdist_soft_dtw") if metric == "softdtw" else String("tsml.cdist_dtw")
    if metric == "euclidean":  # (the alignment that stays on the diagonal)
        keys.append(String("global_constraint"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("sakoe_chiba")))
        keys.append(String("sakoe_chiba_radius"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(0), String("")))
    else:
        metric_values(call, metric, keys, values)
    return s.call_with(name, [String("dataset1"), String("dataset2")], [x, c], keys, values, dims)
