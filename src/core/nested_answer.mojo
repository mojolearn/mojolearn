# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NESTED ESTIMATOR'S ANSWER WHERE ITS HOLDER WANTS IT (lane w1072; moved out of ensemble/nested_regressor_entry.mojo
`_predict` when a boosting's starting estimator became the second caller): the float32 rows of a fitted member's PREDICT
or PREDICT_PROBA, X and the destination each a host address or a hand-off slot's word (core/member_device_io.mojo).

Its callers: RANSACRegressor's nested regressor (ensemble/nested_regressor_entry.mojo) and the estimator a boosting
starts from (ensemble/nested_start_entry.mojo). Once per nested call, nothing per row here. SECOND BINARY: the unit that
holds its two callers; no state."""
from core.abi.abi_core import MemberPlan, member_call, member_call_of, member_outputs_of, MEMBER_OP_CAPABILITIES
from core.abi.abi_nested import member_call_staged
from core.member_chain import member_step_block, member_step_dtype, member_step_into
from core.io.io_core import (
    member_device_dst, member_device_x, member_handoff_home, member_handoff_write_list, member_word_view, member_words_view,
)


def nested_answer_into(plan: MemberPlan, state: Int, name: String, operation: Int, x: Int, n: Int, d: Int, cols: Int,
                       dst: Int, told: Int = 0) raises -> Int:
    """The fitted `state`'s `operation` over the n x d float32 rows at `x`, written as n x cols float32 at `dst`. A slot is
    read and written by the member itself where it says so; else its words come home, or go up, once, counted. An
    estimator (`name`) of another width than the `cols` it was fitted for is refused. `told`: what the caller knows of the rows
    (core/abi/abi_finite.mojo MEMBER_X_NONFINITE: they may hold a missing value). Answers the call's `crossed`."""
    var asked = member_call_of(plan, state)
    var k = member_outputs_of(plan, asked, operation)
    if k != cols:
        raise Error("ValueError: " + name + " predicts " + String(k) + " columns of the " + String(cols)
                    + " it was fitted on")
    var call = member_call_staged(plan, state)
    call.x = member_word_view(x, n, d)
    call.flags |= told
    var mask = 0
    if x < 0 or dst < 0:
        var able = member_call_of(plan, state)
        mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, able)
    var home = List[Float32]()
    if x < 0 and not member_device_x(mask, operation):
        home = member_handoff_home(plan.route, call.x)
        call.x = member_words_view(home, n, d)
        call.crossed += 1
    if dst >= 0:
        member_step_into(plan, call, operation, n, cols, member_step_dtype(asked), dst)
    elif member_device_dst(mask, operation):
        call.dst = member_word_view(dst, n, cols)
        _ = member_call(plan.member, operation, call)
    else:
        var block = List[Float32]()
        member_step_block(plan, call, operation, n, cols, member_step_dtype(asked), block)
        member_handoff_write_list(plan.route, member_word_view(dst, n, cols), block)
        call.crossed += 1
    _ = len(home)  # read through X's view above
    return call.crossed
