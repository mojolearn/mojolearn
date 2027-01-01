# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ExtraTreesClassifier and ExtraTreesRegressor as MEMBERS (core/member_abi.mojo), family 15 (`MEMBER_FAMILY_EXTRA_TREES`).

One entry, `extra_trees_member_v2`, named by the family's route rows
(xtrees/member_route_rows_fam2c.mojo). The RUN is the shared forest member RUN
(ensemble/forest_member_run.mojo: parameter words, views, kinds, blocks and the
route slot it reads, `route.entry` = the column's forest entry); this file
holds only the family's store and its entry. Kind 0 is the
classifier, kind 1 the regressor.
"""
from ensemble.forest_member_run import fm_member
from core.abi.abi_core import member_call_from_spans
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report

# V8 (hand-numbers, 2026-12-08): ForestMemberStore's layout moved again (lane lack-a2's forest blocks, version 8;
# the name had stayed V7). V7: lane fix-slots (lanes M-TREES items 3 / 4). V11 (lane stores-rest, 2026-12-11): the
# store became core/member_store.mojo's MemberStoreTable[ForestMemberSlot] (ensemble/forest_member_run.mojo).
comptime _STORE_NAME: StaticString = "MojolearnExtraTreesMemberStoreV19"


def extra_trees_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of ExtraTreesClassifier and ExtraTreesRegressor (schema `MEMBER_ABI`)."""
    try:
        # (lane w665) `notices` True: an ExtraTrees fit's notices reach its caller (the warm start's UserWarning, and the
        # partial out-of-bag one `_forest_oob` recorded, which no caller read while the family advertised none)
        var word = fm_member[_STORE_NAME, False, True](operation, member_call_from_spans(operation, aa, na, np, nf), "ExtraTrees")
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
