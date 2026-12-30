# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cross_val_predict'S RESPONSES THAT STAY ON THE DEVICE (lane w1177): what a fold's estimator answers for the rows the fold
holds out, left in a slot of the hand-off store and put where the caller's rows are, for a caller that lent X on the device
(model_selection/msel_cv_entry.mojo `_cross_val_predict`; the RUN: model_selection/msel_search_run.mojo, `respond_dtype`
below 0). It is the device form of that file's `_place_response` and `_place_multi_proba`:

  `response_left`     one fold's answer in the MEMBER'S OWN type, in a slot: int32 class codes or cluster numbers, float32 or
                      float64 rows; its logarithm where asked, taken there; and its columns at the classes the whole y has,
                      where the fold's training rows lacked some (0 there, or the type's lowest number, as scikit-learn's
                      `_enforce_prediction_order` fills them)
  `responses_ordered` the folds' answers in the order of the caller's rows, in one slot (core/member_slot_folds.mojo
                      `slot_rows_in_order`)
  `response_columns_refuse`  the refusals of an answer whose columns are not the classes', one body for both forms

A member that leaves no such answer in a slot writes host words, which go up once, counted. No state. COST: once a fold: one
or two questions of the fitted state, its prediction, and a launch for each of the steps above that the fold asks for."""
from std.memory import bitcast
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.matrix_shape_text import matrix_shape_text
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_call_of, member_outputs_of, MEMBER_DEVICE_DST_CODES,
    MEMBER_DEVICE_DST_PREDICT, MEMBER_F32, MEMBER_F64, MEMBER_HOME_HANDOFF, MEMBER_I32, MEMBER_I64, MEMBER_OP_CAPABILITIES,
    MEMBER_OP_DECISION, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE_SAMPLES, MEMBER_PROBA_F32_EXACT,
)
from core.member_codes_there import member_codes_by_output, member_codes_leave, member_codes_there, member_votes_outputs
from core.member_convert import member_convert
from core.member_device_io import (
    MemberHandoff, member_handoff_label_codes, member_handoff_new, member_handoff_put, member_handoff_recoded,
    member_handoff_widened, member_x_word,
)
from core.member_families import MEMBER_FAMILY_ISOLATION_FOREST
from core.member_notices import MEMBER_LACKING_STRATIFY
from core.member_predict_dst import MemberLeft, member_handoff_floats
from core.member_slot_folds import slot_codes_by_output, slot_columns_placed, slot_rows_in_order
from xtrees.glue_calls import xt_forest_log_proba


def response_columns_refuse(op: Int, count: Int, cols: Int, width: Int, m: Int, k: Int) raises:
    """An answer of `cols` columns for `width` placed ones, refused where they do not agree: of a fold that holds every class
    (`m` 0), or `m` of the `k` classes (scikit-learn's `_enforce_prediction_order`: a decision_function of an irregular width,
    or of two classes or fewer). Once a fold."""
    if m > 0 and op != MEMBER_OP_PREDICT:
        if op == MEMBER_OP_DECISION:
            if cols != 1 and cols != m:
                raise Error("ValueError: Output shape " + matrix_shape_text(count, cols) + " of decision_function does "
                            + "not match number of classes (" + String(m) + ") in fold. Irregular "
                            + "decision_function outputs are not currently supported by cross_val_predict")
            if m <= 2:
                raise Error("ValueError: Only " + String(m) + " class/es in training fold, but " + String(k)
                            + " in overall dataset. This is not supported for decision_function with imbalanced "
                            + "folds. " + MEMBER_LACKING_STRATIFY)
        if cols != m or width != k:
            raise Error("mojolearn: internal error (please report it): a fold member holding " + String(m)
                        + " classes answered " + String(cols) + " columns for " + String(k) + " placed")
    elif cols != width:
        raise Error("mojolearn: internal error (please report it): a cv tool response of " + String(cols)
                    + " columns for " + String(width) + " placed")


@always_inline
def response_dtype(out_dtype: Int, codes: Bool = False) -> Int:
    """The type of a response in a slot, of a member whose OUTPUTS says `out_dtype`: its own, and int32 for integers and for
    a classifier's predicted `codes`, whatever type it says them in (a ClassifierChain: float64)."""
    return MEMBER_I32 if codes or out_dtype == MEMBER_I64 or out_dtype == MEMBER_I32 else out_dtype


def _codes_of_numbers(route: DeviceRoute, numbers: MemberHandoff) raises -> MemberHandoff:
    """The class codes that the float slot `numbers` says as numbers, rows x columns int32 in a slot the caller frees: its
    distinct numbers are found on the device, and each row's place among them becomes the number itself. Three launches; the
    distinct numbers alone come home."""
    var narrow = MemberLeft(MemberHandoff())
    if numbers.dtype == MEMBER_F64:
        narrow.slot = member_handoff_floats(route, numbers)  # (a class code is exact in float32)
    var values = List[UInt64]()
    var view = narrow.slot.view() if narrow.slot.given() else numbers.view()
    var codes = MemberLeft(member_handoff_label_codes(route, view, values))
    _ = narrow.slot.given()  # read by the coding above
    if not codes.slot.given():
        raise Error("mojolearn: internal error (please report it): a classifier's predicted codes are not whole numbers")
    var place = List[Int32](capacity=len(values))
    for c in range(len(values)):  # small-loop(the classes it named)
        place.append(Int32(bitcast[DType.float64](values[c])))
    member_handoff_recoded(codes.slot, place)
    var made = MemberHandoff()
    swap(made, codes.slot)
    made.rows = numbers.rows
    made.cols = numbers.cols
    made.dtype = MEMBER_I32
    return made^


def response_places(counts: List[Int], held: List[List[Int32]]) -> List[Int32]:
    """Where a fold's columns stand among those of every class, of one output or of several one after another (`counts`: each
    output's classes; `held`: those the fold holds where it lacks one, else empty). Empty when no output lacks a class."""
    var places = List[Int32]()
    var first = 0
    var lacks = False
    for j in range(len(counts)):  # small-loop(the outputs)
        lacks = lacks or len(held[j]) > 0
        for c in range(len(held[j]) if len(held[j]) > 0 else counts[j]):  # small-loop(the classes the fold holds)
            places.append(Int32(first) + (held[j][c] if len(held[j]) > 0 else Int32(c)))
        first += counts[j]
    if not lacks:
        places.clear()
    return places^


def _codes_table(counts: List[Int], held: List[List[Int32]]) -> List[Int32]:
    """Each output's table from a fold's class codes to the classes' (`slot_codes_by_output`); empty when none lacks one."""
    var longest = 1
    var lacks = False
    for j in range(len(counts)):  # small-loop(the outputs)
        lacks = lacks or len(held[j]) > 0
        longest = max(longest, counts[j])
    var table = List[Int32]()
    for j in range(len(counts) if lacks else 0):  # small-loop(the outputs)
        for c in range(longest):  # small-loop(the classes)
            table.append(held[j][c] if c < len(held[j]) else Int32(c))
    return table^


def _host_answer(plan: MemberPlan, mut call: MemberCall, op: Int, count: Int, cols: Int, out_dtype: Int) raises -> MemberHandoff:
    """The answer of a member that leaves none of this kind in a slot: written into host words of its own type and put in a
    slot once, counted (core/member_device_io.mojo `member_handoff_put`)."""
    var words = List[Int64](length=max(count * cols, 1), fill=Int64(0))  # (eight bytes hold an element of any type)
    call.dst = MemberMatrix(Int(words.unsafe_ptr()), count, cols, out_dtype)
    _ = member_call(plan.member, op, call)
    var up = MemberHandoff()
    if out_dtype == MEMBER_I64:
        var narrow = List[Int32](length=max(count * cols, 1), fill=Int32(0))
        member_convert(Int(words.unsafe_ptr()), MEMBER_I64, cols, Int(narrow.unsafe_ptr()), MEMBER_I32, count, cols, False)
        up = member_handoff_put(plan.route, Int(narrow.unsafe_ptr()), count, cols)
        _ = len(narrow)  # read through its address by the upload
    else:
        up = member_handoff_put(plan.route, Int(words.unsafe_ptr()), count, cols * (2 if out_dtype == MEMBER_F64 else 1))
        up.cols = cols
    up.dtype = response_dtype(out_dtype)
    _ = len(words)  # written and read through its address above
    return up^


def response_left(plan: MemberPlan, mut call: MemberCall, op: Int, classifier: Bool, count: Int, out_dtype: Int, width: Int,
                  counts: List[Int], held: List[List[Int32]], log: Bool, glue: EntryRef) raises -> MemberLeft:
    """What the fitted member answers for the `count` rows that `call` holds, as `width` columns in a slot (module note).
    `out_dtype`: the type its OUTPUTS says. `counts`, `held`: `response_places`' (a classifier's; one empty list and a count of
    0 for one output that lacks nothing). `glue`: the entry whose program takes the logarithm, on the store of the slot."""
    var route = plan.route
    var asked = member_call_of(plan, call.state)
    var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, asked)
    var sized = member_call_of(plan, call.state)
    var cols = max(member_outputs_of(plan, sized, op), 1)
    var outputs = len(counts)
    var m = len(held[0]) if outputs == 1 else 0
    var places = List[Int32]()
    if op == MEMBER_OP_PREDICT:
        cols = width
    elif outputs > 1:
        places = response_places(counts, held)
        response_columns_refuse(op, count, cols, len(places) if len(places) > 0 else width, 0, 0)
    else:
        response_columns_refuse(op, count, cols, width, m, counts[0])
        places = response_places(counts, held)
    var dtype = response_dtype(out_dtype)
    var left = MemberLeft(MemberHandoff())
    var leaves = (mask & MEMBER_DEVICE_DST_PREDICT) != 0
    if dtype == MEMBER_I32:
        if classifier and op == MEMBER_OP_PREDICT and cols == 1 and member_codes_leave(mask):
            left.slot = member_codes_there(plan, call, count, plan.classes, mask)
        elif (mask & MEMBER_DEVICE_DST_CODES) != 0:
            left.slot = member_handoff_new(route, count, cols, MEMBER_I32)
            call.dst = left.slot.view()
            _ = member_call(plan.member, op, call)
        elif classifier and op == MEMBER_OP_PREDICT and outputs > 1 and member_votes_outputs(plan, mask):
            left.slot = member_codes_by_output(plan, call, count, plan.class_counts)
    elif dtype == MEMBER_F64:
        if leaves and sized.y.home == MEMBER_HOME_HANDOFF:  # (float64 rows in a slot of them: core/member_handed_dst.mojo)
            left.slot = member_handoff_new(route, count, cols, MEMBER_F64)
            call.dst = left.slot.view()
            _ = member_call(plan.member, op, call)
        elif leaves and (mask & MEMBER_PROBA_F32_EXACT) != 0 and (op == MEMBER_OP_PREDICT_PROBA or (
                plan.family == MEMBER_FAMILY_ISOLATION_FOREST
                and (op == MEMBER_OP_DECISION or op == MEMBER_OP_SCORE_SAMPLES))):
            # (a float64 answer the member computes in float32: those words, widened there, exactly)
            var narrow = MemberLeft(member_handoff_new(route, count, cols))
            call.dst = narrow.slot.view()
            _ = member_call(plan.member, op, call)
            left.slot = member_handoff_widened(route, narrow.slot)
            _ = narrow.slot.given()  # read by the launch above
    elif leaves and dtype == MEMBER_F32:
        left.slot = member_handoff_new(route, count, cols)
        call.dst = left.slot.view()
        _ = member_call(plan.member, op, call)
    if not left.slot.given():
        left.slot = _host_answer(plan, call, op, count, cols, out_dtype)
    if log:
        # each probability's logarithm in binary64, rounded once to the member's own type (the host form: `_log_word`)
        _ = xt_forest_log_proba(glue, member_x_word(left.slot.view()), count * cols)
    if op == MEMBER_OP_PREDICT and classifier and dtype != MEMBER_I32:
        var codes = MemberLeft(_codes_of_numbers(route, left.slot))
        swap(left.slot, codes.slot)
    if op == MEMBER_OP_PREDICT:
        var table = _codes_table(counts, held) if classifier else List[Int32]()
        if len(table) > 0:
            var mapped = MemberLeft(slot_codes_by_output(left.slot, table))
            swap(left.slot, mapped.slot)
    elif len(places) > 0:
        var placed = MemberLeft(slot_columns_placed(route, left.slot, places, width, log or op == MEMBER_OP_DECISION))
        swap(left.slot, placed.slot)
    return left^


def responses_ordered(route: DeviceRoute, parts: List[MemberLeft], te_at: List[Int], te_n: List[Int], n: Int, width: Int,
                      dtype: Int) raises -> MemberHandoff:
    """The folds' answers (`parts`: `te_n[f]` rows x `width` elements of `dtype` a fold) as the caller's n rows, in a slot the
    caller frees."""
    var whole = slot_rows_in_order(route, parts, te_at, te_n, n, width * (2 if dtype == MEMBER_F64 else 1))
    whole.cols = width
    whole.dtype = dtype
    return whole^
