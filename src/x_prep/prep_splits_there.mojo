# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLITS OF A TargetEncoder FIT WHOSE y LIES IN A HAND-OFF SLOT (lane w1179): model_selection/msel_member_splits.mojo
`msel_call_sides` for such a y. A splitter of the rows alone reads no label; a stratifying one reads the class codes, or
codes the numbers, where they lie (model_selection/msel_split_spec_run.mojo, THE CODES IN A DEVICE SLOT), where its programs
read the store that holds the slot; elsewhere y comes home once, counted. Two callers: the fit of a state with a splitter
(x_prep/prep_target_splits.mojo) and a composition's (x_prep/prep_member.mojo `_fit_target_c`). Once per fit_transform given
a splitter; no state."""
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_I32
from core.io.io_core import member_handoff_home, member_is_handoff, member_words_view, member_x_word
from core.io.io_words import member_handoff_label_codes
from core.member_predict_dst import MemberLeft
from core.msel_split_words import MselSides, MselSplitSpec, msel_spec_stratified
from core.seam_front_words import PrepSplitsHeld
from model_selection.msel_member_splits import msel_call_sides, msel_split_rows
from model_selection.msel_split_spec_run import (
    MselGroupCodes, msel_spec_copy, msel_spec_sides, msel_spec_sides_targets, msel_spec_slot_ok,
)


def prep_sides_there(spec: MselSplitSpec, mut call: MemberCall, n: Int) raises -> MselSides:
    """The splits of the call's n rows by `spec`; a y in host words is `msel_call_sides`' own."""
    var y = call.y
    if not member_is_handoff(y) or not msel_spec_stratified(spec.kind):
        return msel_call_sides(spec, call, n)
    if msel_spec_slot_ok(spec, call.route.mode, call.route.vendor):
        if call.classes > 0:
            return msel_spec_sides(spec, n, member_x_word(y), call.classes, MselGroupCodes())
        if y.dtype != MEMBER_I32:
            return msel_spec_sides_targets(spec, n, member_x_word(y), 0, 0, MselGroupCodes(), 1)
        var classes = List[UInt64]()
        var codes = MemberLeft(member_handoff_label_codes(call.route, y, classes))
        var sides = msel_spec_sides(spec, n, member_x_word(codes.slot.view()), len(classes), MselGroupCodes())
        _ = codes.slot.given()  # read through its word above
        return sides^
    var home = member_handoff_home(call.route, y)
    call.y = MemberMatrix(member_words_view(home, y.rows, y.cols).data, y.rows, y.cols, y.dtype)
    try:
        var sides = msel_call_sides(spec, call, n)
        call.y = y
        _ = len(home)  # read through the call's view above
        return sides^
    except error:
        call.y = y
        raise error^


def prep_word_splits_there(word: Float64, mut call: MemberCall, n: Int, mut held: PrepSplitsHeld) raises -> MemberMatrix:
    """model_selection/msel_member_splits.mojo `msel_word_splits` for a y in a slot: `word` minus a splitter spec's handle."""
    held.sides = prep_sides_there(msel_spec_copy(Int(-word)), call, n)
    if held.sides.splits() == 0:
        raise Error("mojolearn: cv produced no (train, test) split")
    return msel_split_rows(held)
