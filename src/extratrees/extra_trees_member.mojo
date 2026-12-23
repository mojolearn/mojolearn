# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ExtraTreesClassifier and ExtraTreesRegressor as MEMBERS (core/member_abi.mojo), family 15 (`MEMBER_FAMILY_EXTRA_TREES`).

One entry, `extra_trees_member_v2`, published by each image that serves the
family's forest entry (`extra_trees_member_publish_image`, beside the image's
forest entry publication). The RUN is the shared forest member RUN
(core/forest_member_run.mojo: parameter words, views, kinds, blocks and the
route slot it reads, `route.entry` = the image's forest entry); this file
holds only the family's store and its publication. Kind 0 is the
classifier, kind 1 the regressor.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from ensemble.forest_member_run import fm_member, fm_store_address
from gbdt.gbdt_entry_table import gbdt_vendor_word
from core.member_abi import member_publish, member_call_from_spans
from core.member_families import MEMBER_FAMILY_EXTRA_TREES
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report

# V8 (hand-numbers, 2026-12-08): ForestMemberStore's layout moved again (lane lack-a2's forest blocks, version 8;
# the name had stayed V7). V7: lane fix-slots (lanes M-TREES items 3 / 4). V11 (lane stores-rest, 2026-12-11): the
# store became core/member_store.mojo's MemberStoreTable[ForestMemberSlot] (ensemble/forest_member_run.mojo).
comptime _STORE_NAME: StaticString = "MojolearnExtraTreesMemberStoreV18"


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


def extra_trees_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's ExtraTrees member entry."""
    member_publish[MEMBER_FAMILY_EXTRA_TREES](mode, vendor, publisher, extra_trees_member_v2)


def extra_trees_member_publish_image(vendor: StaticString) raises:
    """The one publication line of an image's module initialization, after
    its forest entry is published: the image's tier and the vendor word of
    the string it exports (a build with no vendor word publishes nothing,
    as its forest entry)."""
    var word = gbdt_vendor_word(vendor)
    if word < 0:
        return
    extra_trees_member_publish(Int(GLOBAL_NUMERIC_MODE), word, fm_store_address[_STORE_NAME]())
