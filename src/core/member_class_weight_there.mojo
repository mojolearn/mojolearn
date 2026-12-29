# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CLASS WEIGHTS OF A CLASSIFIER MEMBER WHOSE CLASS CODES LIE IN A DEVICE SLOT (lane w1090c; core/member_abi.mojo
MEMBER_DEVICE_Y_FIT): core/member_class_weight.mojo's steps for a fit that was handed y in a hand-off slot, done where the
codes lie. Before, such a fit brought its codes home for the class weights alone (`member_y_home`: glm/logistic_member.mojo,
glm/linear_svm_member.mojo, svm/kernel_svm_member.mojo).

  member_cw_rows_there    the rows step (LogisticRegression, LinearSVC): the same per-class plan
                          (`member_cw_rows_plan`: its narrowing and its refusals, on the host, k words), 'balanced' from
                          the class counts counted on the device (k integers home), then the rows made by one launch
                          (the class word gathered, ONE float32 product with the row's weight: the host's statement).
  member_cw_table_there   the float64 step (SVC): 'balanced' from those counts, a dict as it is.
  member_class_counts_there  the counts themselves, refused as the host's are for a code outside the classes.

Bits: the counts are integers; the ratios, the narrowing and the product are the host's statements on the same words, so a
fit on codes in a slot has the row weights of the fit on the host's codes, on every column. A module of its own: only the
members that read y in a slot import the hand-off's transport with it.

COST: once a fit given class weights and codes in a slot. Nothing for any other fit. No state."""
from core.device_route import DeviceRoute
from core.member_abi import MemberMatrix
from core.member_class_weight import (
    member_cw_balanced, member_cw_ratios, member_cw_rows_plan, member_cw_mode, member_cw_dict_ready, member_cw_value,
    MEMBER_CW_BALANCED,
)
from core.member_device_io import (
    MemberHandoff, member_handoff_class_counts, member_handoff_class_weight_rows, member_handoff_input,
)
from core.fold_x_word import fold_x_slot
from core.member_device_io import member_x_word
from core.member_predict_dst import MemberLeft


def member_class_counts_there(route: DeviceRoute, codes: MemberMatrix, k: Int) raises -> List[Int64]:
    """The k class counts of a fit's int32 class codes in a slot (`codes`: its hand-off view, or its word), counted on the
    device; a code outside 0 .. k-1 refused in core/member_class_weight.mojo `member_cw_counts`' words."""
    var counts = List[Int64]()
    if not member_handoff_class_counts(route, codes, k, counts):
        raise Error("x_trees code_counts: a class code outside [0, n_classes)")
    return counts^


def member_cw_rows_there(route: DeviceRoute, params: List[Float64], start: Int, codes: MemberMatrix, n: Int, k: Int,
                         sample: Int, absent: String, mut held: List[MemberLeft], given: Int = 0) raises -> Int:
    """`member_cw_rows` for class codes in a slot: the address word of the fit's float32 row weights, THE FOLD X WORD of a
    slot `held` owns until the fit returned. `sample`: the caller's sample weights as its entry reads them, a host address
    or a slot's word (0: none); host weights are put on the device once, the upload the entry would have made of them.
    Every class weight 1: `sample` itself, or n ones (made by the same launch from a table of ones: 1 x 1)."""
    var counts = List[Int64]()
    if member_cw_balanced(params, start, given):
        counts = member_class_counts_there(route, codes, k)
    var plan = member_cw_rows_plan(params, start, n, k, absent, given, counts)
    if plan.all_one and sample != 0:
        return sample
    var weights = -1
    if sample < 0:
        weights = fold_x_slot(sample)
    elif sample > 0:
        held.append(MemberLeft(member_handoff_input(route, sample, n, 1)))
        weights = held[len(held) - 1].slot.slot
    var rows = MemberHandoff()
    if plan.all_one:
        var ones = List[Float32](length=k, fill=Float32(1.0))
        rows = member_handoff_class_weight_rows(route, codes, ones, weights)
    else:
        rows = member_handoff_class_weight_rows(route, codes, plan.words, weights)
    var word = member_x_word(rows.view())
    held.append(MemberLeft(rows^))
    return word


def member_cw_table_there(route: DeviceRoute, params: List[Float64], start: Int, codes: MemberMatrix, n: Int, k: Int,
                          absent: String) raises -> List[Float64]:
    """`member_cw_table_f64` for class codes in a slot (SVC's k float64 class weights): 'balanced' from the counts counted
    on the device, a dict's values as they are."""
    if member_cw_mode(params, start) == MEMBER_CW_BALANCED:
        return member_cw_ratios(member_class_counts_there(route, codes, k), n, k)
    member_cw_dict_ready(params, start, k, absent)
    var values = List[Float64](capacity=k)
    for c in range(k):  # small-loop(the classes: the table read at UNPACK, once a fit)
        values.append(member_cw_value(params, start, c))
    return values^
