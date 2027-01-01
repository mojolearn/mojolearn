# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S CALLS INTO FAMILY CODE (lane untangle-front, 2026-12-09; the form of core/seam_neural.mojo):
core/member_host_door.mojo calls a family's own body at four places, each once per user operation; this module holds
the one call of each, so the door imports no family module. In the single library each is the direct call, inlined
(@always_inline: no call added, the same module edges the door had). A split build stages
capi/split/front/core/seam_door_family.mojo over this file: the same names through the family's unit
(core/split_unit.mojo SPLIT_OP_SEAM; ids core/seam_ids_front.mojo; the unit answers with the direct call).

  seam_outlier_label_block        RadiusNeighborsClassifier's outlier_label block (the Neighbors family's unit): once
                                  per such fit given a label
  seam_prep_target_splits         TargetEncoder's cv splits of one fit_transform (the Prep family's unit): once per Prep
                                  fit_transform; the split form answers an integer cv (no folds, no spec) without the unit
  seam_prep_target_cv_capture     TargetEncoder's cv spec copied at construction: once per Prep construction /
                                  set_params
  seam_sequential_layers_result   Sequential.layers (the NnSequential family's unit): once per read of the property

None of them sits in a loop over rows, elements, steps, layers or members; the words they share with the door
(SEQUENTIAL_LAYERS_QUERY, PrepSplitsHeld) are core/seam_front_words.mojo's."""
from core.abi.abi_core import MemberCall, MemberPlan
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.result_store import ResultArray
from core.seam_front_words import PrepSplitsHeld
from cluster.member_outlier_label import outlier_label_block
from x_prep.prep_target_splits import prep_target_splits, prep_target_cv_capture
from autograd.sequential_layers_result import sequential_layers_result


@always_inline
def seam_outlier_label_block(record: MemberSchemaRecord, classes: List[MemberLabels], codes_count: Int,
                             outputs: Int) raises -> List[Int32]:
    """cluster/member_outlier_label.mojo `outlier_label_block`."""
    return outlier_label_block(record, classes, codes_count, outputs)


@always_inline
def seam_prep_target_splits(record: MemberSchemaRecord, mut call: MemberCall, est: String,
                            mut held: PrepSplitsHeld) raises -> Bool:
    """x_prep/prep_target_splits.mojo `prep_target_splits`."""
    return prep_target_splits(record, call, est, held)


@always_inline
def seam_prep_target_cv_capture(mut record: MemberSchemaRecord) raises:
    """x_prep/prep_target_splits.mojo `prep_target_cv_capture` (raises only in the split form: the unit's call)."""
    prep_target_cv_capture(record)


@always_inline
def seam_sequential_layers_result(plan: MemberPlan, state: Int, mut result: List[ResultArray]) raises:
    """autograd/sequential_layers_result.mojo `sequential_layers_result`."""
    sequential_layers_result(plan, state, result)
