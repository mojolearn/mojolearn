# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CLASSIFIER MEMBER'S CLASS CODES LEFT ON THE DEVICE (lane w1132c; its own file since lane w1177, when the boosting rounds
of an AdaBoost asked it beside the ensembles' predictions): one body for every composition that reads a member's predicted
classes in a slot. No state."""
from core.member_abi import (
    MemberCall, MemberPlan, member_call, member_call_of, member_outputs_of, MEMBER_CODES_OF_DECISION,
    MEMBER_CODES_OF_PROBA, MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_I32, MEMBER_OP_DECISION,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
)
from core.member_device_io import (
    MemberHandoff, member_handoff_columns, member_handoff_largest, member_handoff_new, member_x_word,
)
from core.member_families import MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE
from core.member_predict_dst import MemberLeft, member_handoff_zeros


def member_codes_leave(mask: Int) -> Bool:
    """Whether a classifier of these capabilities leaves its class codes in a slot (`member_codes_there`): said, or read off
    its rows there."""
    return (mask & MEMBER_DEVICE_DST_CODES) != 0 or ((mask & MEMBER_DEVICE_DST_PREDICT) != 0
                                                     and (mask & (MEMBER_CODES_OF_DECISION | MEMBER_CODES_OF_PROBA)) != 0)


def member_codes_there(plan: MemberPlan, mut ask: MemberCall, rows: Int, classes: Int, mask: Int) raises -> MemberHandoff:
    """The fitted member's class codes over the `rows` rows that `ask` holds, in a fresh int32 slot, the caller's to free:
    written by its predict (MEMBER_DEVICE_DST_CODES), or read off its decisions or probabilities on the device
    (MEMBER_CODES_OF_*). `ask`: a call of the member's state with its option words and its X (core/member_abi.mojo
    `member_call_staged`). `mask`: what that state answers it can do (MEMBER_OP_CAPABILITIES), which a caller that predicts
    again keeps."""
    if (mask & MEMBER_DEVICE_DST_CODES) != 0:
        var codes = MemberLeft(member_handoff_new(plan.route, rows, 1, MEMBER_I32))
        ask.dst = codes.slot.view()
        _ = member_call(plan.member, MEMBER_OP_PREDICT, ask)
        var said = MemberHandoff()
        swap(said, codes.slot)
        return said^
    var op = MEMBER_OP_DECISION if (mask & MEMBER_CODES_OF_DECISION) != 0 else MEMBER_OP_PREDICT_PROBA
    var sized = member_call_of(plan, ask.state)
    var width = max(member_outputs_of(plan, sized, op), 1)
    var answer = MemberLeft(member_handoff_new(plan.route, rows, width))
    ask.dst = answer.slot.view()
    _ = member_call(plan.member, op, ask)
    if width == 1 and op == MEMBER_OP_PREDICT_PROBA:
        # (one column of probabilities is a fit on rows of one class, whose code is 0: not a sign, as one decision is)
        var one = MemberLeft(member_handoff_new(plan.route, rows, 1, MEMBER_I32))
        member_handoff_zeros(plan.route, member_x_word(one.slot.view()), rows, 1)
        var zeros = MemberHandoff()
        swap(zeros, one.slot)
        _ = answer.slot.given()  # written by the call above
        return zeros^
    var largest = member_handoff_largest(answer.slot, classes)
    _ = answer.slot.given()  # read by the launch above
    return largest^


def member_votes_outputs(plan: MemberPlan, mask: Int) -> Bool:
    """Whether a classifier of SEVERAL OUTPUTS leaves the votes its class codes are read off in a slot (lane w1177): a forest,
    extra-trees or a tree, whose predict is, output by output, the first largest of predict_proba's float32 votes, each
    output's classes side by side (ensemble/forest_member_run.mojo `_multi_predict`, `_predict_handed`)."""
    return (mask & MEMBER_DEVICE_DST_PREDICT) != 0 and (
        plan.family == MEMBER_FAMILY_FOREST or plan.family == MEMBER_FAMILY_EXTRA_TREES or plan.family == MEMBER_FAMILY_TREE)


def member_codes_by_output(plan: MemberPlan, mut ask: MemberCall, rows: Int, counts: List[Int]) raises -> MemberHandoff:
    """The class codes of a classifier of several outputs that leaves its votes there (`member_votes_outputs`): rows x outputs
    int32 codes in a fresh slot, the caller's to free. `counts`: how many classes each output has of this member's fit.
    One prediction, and three launches an output."""
    var total = 0
    for j in range(len(counts)):  # small-loop(the outputs)
        total += counts[j]
    var votes = MemberLeft(member_handoff_new(plan.route, rows, total))
    ask.dst = votes.slot.view()
    _ = member_call(plan.member, MEMBER_OP_PREDICT_PROBA, ask)
    var whole = MemberLeft(member_handoff_new(plan.route, rows, len(counts), MEMBER_I32))
    var one: List[Int32] = [Int32(0)]
    var first = 0
    for j in range(len(counts)):  # small-loop(the outputs: one column of codes each)
        var column = MemberLeft(MemberHandoff())
        if counts[j] == 1:  # (one class: its code is 0, not a vote's sign)
            column.slot = member_handoff_new(plan.route, rows, 1, MEMBER_I32)
            member_handoff_zeros(plan.route, member_x_word(column.slot.view()), rows, 1)
        else:
            var takes = List[Int32](capacity=counts[j])
            for c in range(counts[j]):  # small-loop(the output's classes)
                takes.append(Int32(first + c))
            var block = MemberLeft(member_handoff_new(plan.route, rows, counts[j]))
            member_handoff_columns(plan.route, votes.slot.view(), takes, block.slot.view(), 0, 1.0)
            column.slot = member_handoff_largest(block.slot, counts[j])
            _ = block.slot.given()  # read by the launch above
        member_handoff_columns(plan.route, column.slot.view(), one, whole.slot.view(), j, 1.0)
        _ = column.slot.given()  # read by the launch above
        first += counts[j]
    _ = votes.slot.given()
    var codes = MemberHandoff()
    swap(codes, whole.slot)
    return codes^
