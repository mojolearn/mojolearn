# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPSEL UNIT'S ANSWER TO THE HOST DOOR'S TARGETENCODER SEAMS (lane untangle-front, 2026-12-09; asked by
capi/split/unit_prepsel.mojo `_answer`): the split form of core/seam_door_family.mojo sends TargetEncoder's cv splits
of a fit_transform and its cv capture at construction here (core/seam_ids_front.mojo layouts), each answered with the
direct call the single form makes. Once per Prep fit_transform given a splitter or folds / per Prep construction."""
from core.split_unit import split_int
from core.abi.abi_core import MemberCall
from core.member_schema_state import MemberSchemaRecord
from core.seam_front_words import PrepSplitsHeld
from core.seam_ids_front import SEAM_PREP_TARGET_SPLITS, SEAM_PREP_TARGET_CV_CAPTURE
from x_prep.prep_target_splits import prep_target_splits, prep_target_cv_capture

comptime _RecordAt = MutPointer[MemberSchemaRecord, MutUntrackedOrigin]


def front_seam_prepsel_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is one of TargetEncoder's seams (answered); False otherwise."""
    if seam == SEAM_PREP_TARGET_SPLITS:
        var record = _RecordAt(unsafe_from_address=split_int(aa, na, 0))
        var call = MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var est = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        var held = MutPointer[PrepSplitsHeld, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
        MutPointer[Bool, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))[] = prep_target_splits(
            record[], call[], est[], held[])
        return True
    if seam == SEAM_PREP_TARGET_CV_CAPTURE:
        prep_target_cv_capture(_RecordAt(unsafe_from_address=split_int(aa, na, 0))[])
        return True
    return False
