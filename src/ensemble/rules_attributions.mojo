# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TREEEXPLAINER'S ATTRIBUTIONS OF A LOSS, IN ITS LABELS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered
by ensemble/rule_rows_trees.mojo. With model_output='log_loss' the function explained is the loss of a row at its label y, (y - f)^2 of a
regressor, log(1 + e^f) - y f of a binary classifier. An attribution is linear in the function it explains, and y^2 is the same for every
set of features and takes no part: so an attribution is AFFINE in y, and its slope is its value at y + 1 less its value at y.

In X, the rows explained, and in the background it is constant between the trees' thresholds: a backward that asks for that gradient is
refused by its name. The other outputs do not read y.

THE COALITIONS OF THE EXPLAINERS OF ANY MODEL (`shares_answered`, audit w1249a) are made here too, for the session's composition of such
an explainer (autograd/member_compose_explained.mojo), which asks for them through the rule door: the draws and their weighted least
squares are the trees' family's (xtrees/coalition_shares.mojo), and the session's unit compiles none of it.

CARE: a recorded call whose y requires a gradient explains its rows once more. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import ANSWERS_ONE_ON
from autograd.rule_door import RuleAsk, RuleMade
from xtrees.coalition_shares import CoalitionShares, KernelSchedule, kernel_shares, permutation_count, permutation_shares


def shares_answered(ask: RuleAsk, mut made: RuleMade) raises:
    """The masks and the shares of one call of an explainer (autograd/rule_door.mojo RULE_COMPOSED_SHARES). Once per recorded call
    whose X requires a gradient."""
    var n = ask.extent
    var d = ask.output
    var asked = ask.array_inputs[0]
    var seed = ask.array_inputs[1]
    var kernel = ask.name == "KernelExplainer"
    var schedule = KernelSchedule(d if kernel else 1, asked)  # (of one feature: none, no draw)
    var count = schedule.drawn() + 2 if kernel else permutation_count(d, asked)
    if (not kernel and asked < 1) or n * count * d > ask.array_inputs[2]:
        made.text = String("its mixed rows hold too many words: ask for fewer rows, coalitions or background rows")
        return
    var shares: CoalitionShares
    if kernel:
        shares = kernel_shares(n, d, schedule, seed)
    else:
        shares = permutation_shares(n, d, asked, seed)
    if shares.unsettled:
        made.text = String("its coalitions are too few to settle every feature's value")
        return
    made.number = shares.count
    made.value.numbers = List[Float64](capacity=2 * n * count * d)
    for i in range(len(shares.masks)):  # native data loop (the masks' words, once a recorded call)
        made.value.numbers.append(Float64(shares.masks[i]))
    for i in range(len(shares.shares)):  # native data loop (the shares' words)
        made.value.numbers.append(Float64(shares.shares[i]))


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
