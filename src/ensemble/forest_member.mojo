# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RandomForestClassifier and RandomForestRegressor as MEMBERS (core/member_abi.mojo), family 14 (`MEMBER_FAMILY_FOREST`).

One entry, `forest_member_v2`, named by the family's route row
(ensemble/member_route_rows_forest.mojo). The RUN is the shared forest member RUN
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
comptime _STORE_NAME: StaticString = "MojolearnForestMemberStoreV19"


def forest_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of RandomForestClassifier and RandomForestRegressor (schema `MEMBER_ABI`)."""
    try:
        var word = fm_member[_STORE_NAME, True, True](operation, member_call_from_spans(operation, aa, na, np, nf), "RandomForest")
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
