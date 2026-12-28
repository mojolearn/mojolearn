# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DecisionTreeClassifier and DecisionTreeRegressor (splitter='best') as MEMBERS (core/member_abi.mojo), family 13 (`MEMBER_FAMILY_TREE`).

One entry, `tree_member_v2`, published by each image that serves the
family's forest entry (`tree_member_publish_image`, beside the image's
forest entry publication). The RUN is the shared forest member RUN
(core/forest_member_run.mojo: parameter words, views, kinds, blocks and the
route slot it reads, `route.entry` = the image's forest entry); this file
holds only the family's store and its publication. Kind 0 is the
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
from checks.numerics import GLOBAL_NUMERIC_MODE
from ensemble.forest_member_run import fm_member, fm_store_address
from gbdt.gbdt_entry_table import gbdt_vendor_word
from core.member_abi import member_publish, member_call_from_spans
from core.member_families import MEMBER_FAMILY_TREE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.shared_slot import SharedSlot
from core.native_descriptor_call import native_descriptor_report

# V8 (hand-numbers, 2026-12-08): ForestMemberStore's layout moved again (lane lack-a2's forest blocks, version 8;
# the name had stayed V7). V7: lane fix-slots (lanes M-TREES items 3 / 4). V11 (lane stores-rest, 2026-12-11): the
# store became core/member_store.mojo's MemberStoreTable[ForestMemberSlot] (ensemble/forest_member_run.mojo).
comptime _STORE_NAME: StaticString = "MojolearnTreeMemberStoreV18"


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


def tree_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's Tree member entry."""
    member_publish[MEMBER_FAMILY_TREE](mode, vendor, publisher, tree_member_v2)


struct TreeMemberUnkeyed(Defaultable, Movable):
    """The Tree member entry of an image with no vendor word (a build for vendor "none"), held for the image
    lifetime (wave 6 lane L3e, the form of metrics/r2_entry_device.mojo `MetricsR2Unkeyed`): the member table has
    no slot for it (vendor words 0-3) and the image publishes no `rf_native_key`, so its address is handed to the
    bridge (`rf_tree_member_unkeyed`) and DecisionTree's get_depth / get_n_leaves call this entry's stateless
    FM_QUERY_TREE_SHAPE directly (before wave 6 such an image served them through the x_trees image's by-name
    `x_trees_tree_shape`). No other operation is reached through it."""

    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(tree_member_v2)


comptime _TREE_UNKEYED = SharedSlot[TreeMemberUnkeyed, ("MojolearnTreeMemberUnkeyedIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnTreeMemberUnkeyedFastV1")]


def tree_member_unkeyed_address(vendor: StaticString) raises -> Int:
    """0 on an image whose vendor word the member table keys (its entry is published there); else the address of
    the image-lifetime entry list above (one NativeDescriptorCall)."""
    if gbdt_vendor_word(vendor) >= 0:
        return 0
    var unkeyed = _TREE_UNKEYED.get_or_create_ptr()
    return Int(unkeyed[].entries.unsafe_ptr())


def tree_member_publish_image(vendor: StaticString) raises:
    """The one publication line of an image's module initialization, after
    its forest entry is published: the image's tier and the vendor word of
    the string it exports (a build with no vendor word publishes nothing,
    as its forest entry)."""
    var word = gbdt_vendor_word(vendor)
    if word < 0:
        return
    tree_member_publish(Int(GLOBAL_NUMERIC_MODE), word, fm_store_address[_STORE_NAME]())
