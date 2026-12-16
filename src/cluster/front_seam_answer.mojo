# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER UNIT'S ANSWER TO THE HOST DOOR'S OUTLIER-LABEL SEAM (lane untangle-front, 2026-12-09; asked by
capi/split/unit_cluster.mojo `_seam`): the split form of core/seam_door_family.mojo sends RadiusNeighborsClassifier's
outlier_label block here (core/seam_ids_front.mojo layout: addresses [record, classes, the caller's List[Int32]], ints
[seam, codes_count, outputs]), answered with the direct call the single form makes. Once per such fit."""
from core.split_unit import split_int
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.seam_ids_front import SEAM_OUTLIER_LABEL_BLOCK
from cluster.member_outlier_label import outlier_label_block


def front_seam_cluster_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is the outlier-label block (answered); False otherwise."""
    if seam == SEAM_OUTLIER_LABEL_BLOCK:
        var record = MutPointer[MemberSchemaRecord, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var classes = MutPointer[List[MemberLabels], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = outlier_label_block(
            record[], classes[], split_int(pp, np, 1), split_int(pp, np, 2))
        return True
    return False
