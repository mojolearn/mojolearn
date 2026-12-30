# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""preprocessing'S SCALES (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since lane
w1110e, answered by x_prep/rule_rows_utils.mojo): scale, minmax_scale, maxabs_scale and normalize, the one body of the functions and of
the classes' fit_transform (autograd/function_rule_scaled.mojo); add_dummy_feature, whose first column is a number of the call.

CARE: the programs are built once per binding. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_scaled import scaled_by_columns, scaled_by_rows

comptime SCALES_RULE = 8964


def scales_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if (name == "preprocessing.scale" or name == "preprocessing.minmax_scale" or name == "preprocessing.maxabs_scale"
            or name == "preprocessing.normalize" or name == "preprocessing.add_dummy_feature"):
        return SCALES_RULE
    return -1


def scales_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if scales_find(name) < 0 or name == "preprocessing.add_dummy_feature":
        return String("")
    return String(". Its rule serves a matrix (normalize: each sample to unit norm)")


def scales_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of one of them into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2:
        return False
    if call.name == "preprocessing.add_dummy_feature":
        var g = r.gradient()
        var own = r.backward.narrow(g, 1, 1, call.in_shapes[x].d[1])
        r.give(x, own)
        return True
    if call.in_ids[x]:
        return False
    if call.name == "preprocessing.normalize":
        return call.whole("axis", 1) == 1 and scaled_by_rows(call, r, x)
    var axis = call.whole("axis", 0)
    if axis != 0 and axis != 1:
        return False
    var what = String("standard")
    if call.name == "preprocessing.minmax_scale":
        what = String("range")
    elif call.name == "preprocessing.maxabs_scale":
        what = String("largest")
    return scaled_by_columns(call, r, x, what, axis == 1)
