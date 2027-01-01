# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DecisionTreeClassifier and DecisionTreeRegressor (splitter='best') as MEMBERS (core/member_abi.mojo), family 13 (`MEMBER_FAMILY_TREE`).

One entry, `tree_member_v2`, named by the family's route rows
(xtrees/member_route_rows_fam2c.mojo). The RUN is the shared forest member RUN
(ensemble/forest_member_run.mojo: parameter words, views, kinds, blocks and the
route slot it reads, `route.entry` = the column's forest entry); this file
holds only the family's store and its entry. Kind 0 is the
classifier, kind 1 the regressor.

SPLITTER='RANDOM' (lane M-TREES, pass 3): a tree made by name on the C path
with splitter='random' hands NEW words in the ExtraTrees layout (word 1 = 1:
its inner one-tree ExtraTrees estimator's, core/tree_schema.mojo); the shared
RUN fits and predicts such a state on the route's `second`, the ExtraTrees
image's forest entry (core/forest_member_run.mojo `_route_entry`,
core/member_route_rows_fam2c.mojo `tree_route_row`). The Python door still
fits its own inner ExtraTrees estimator on the ExtraTrees member (its routes
carry no second), so its words never take that form.
"""
from ensemble.forest_member_run import fm_member
from core.abi.abi_core import member_call_from_spans
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report

# V8 (hand-numbers, 2026-12-08): ForestMemberStore's layout moved again (lane lack-a2's forest blocks, version 8;
# the name had stayed V7). V7: lane fix-slots (lanes M-TREES items 3 / 4). V11 (lane stores-rest, 2026-12-11): the
# store became core/member_store.mojo's MemberStoreTable[ForestMemberSlot] (ensemble/forest_member_run.mojo).
comptime _STORE_NAME: StaticString = "MojolearnTreeMemberStoreV19"


def tree_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of DecisionTreeClassifier and DecisionTreeRegressor (splitter='best') (schema `MEMBER_ABI`)."""
    try:
        # (lane w1048) the family carries fit notices now (the third word True): a regressor's criterion='friedman_mse'
        # is answered with scikit-learn's FutureWarning (ensemble/forest_member_run.mojo `_fit`); no other tree fit
        # makes one, and a caller reads a fitted unit's notice words once (one export a fit, nothing in a loop)
        var word = fm_member[_STORE_NAME, True, True](operation, member_call_from_spans(operation, aa, na, np, nf), "DecisionTree")
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
