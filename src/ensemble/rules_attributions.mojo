# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TREEEXPLAINER'S ATTRIBUTIONS OF A LOSS, IN ITS LABELS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered
by ensemble/rule_rows_trees.mojo. With model_output='log_loss' the function explained is the loss of a row at its label y, (y - f)^2 of a
regressor, log(1 + e^f) - y f of a binary classifier. An attribution is linear in the function it explains, and y^2 is the same for every
set of features and takes no part: so an attribution is AFFINE in y, and its slope is its value at y + 1 less its value at y.

In X, the rows explained, and in the background it is constant between the trees' thresholds: a backward that asks for that gradient is
refused by its name. The other outputs do not read y.

CARE: a recorded call whose y requires a gradient explains its rows once more. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import ANSWERS_ONE_ON


def attributed_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The attributions at the labels one further on; False: no rule for these arguments."""
    var y = call.array("y")
    if (y < 0 or call.array("X") < 0 or call.named("@fit") or call.in_ids[y] or call.output != 0
            or call.text("model_output", String("raw")) != "log_loss" or call.out_shape.ndim < 2):
        return False
    if call.in_shapes[y].count() != call.out_shape.d[0]:
        return False
    names.append(String(ANSWERS_ONE_ON) + String(call.name[byte=call.name.find(".") + 1:]))
    dims.append(call.out_shape.dims())
    return True


def attributed_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The answer, moving with y at its slope (module note)."""
    var column = List[Int](length=call.out_shape.ndim, fill=1)
    column[0] = call.out_shape.d[0]
    var y = s.p.reshape(s.arg(String("y")), column)
    return s.along(s.hold(s.answer), y, s.p.sub(s.others[0], s.answer))
