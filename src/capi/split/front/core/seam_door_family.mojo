# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_door_family.mojo IN A SPLIT BUILD (lane untangle-front, 2026-12-09; staged over it by
tools/ops/capi_split.py): the same names, each through the entry of the unit that holds the family (core/split_unit.mojo
SPLIT_OP_SEAM; ids and layouts core/seam_ids_front.mojo; the units answer with the direct call:
cluster/front_seam_answer.mojo, metricsfn/front_seam_answer.mojo, sequence/front_seam_answer.mojo). Once per fit,
construction or property read (the single form's notes). Imports no family module."""
from core.member_abi import MemberCall, MemberPlan
from core.member_labels_types import MemberLabels
from core.member_schema_state import MemberSchemaRecord
from core.result_store import ResultArray
from core.seam_front_words import PrepSplitsHeld
from core.member_families import MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_PREP, MEMBER_FAMILY_NN_SEQUENTIAL
from core.split_unit import split_unit_seam
from core.split_unit_map_families import split_unit_of_family
from core.seam_ids_front import (
    SEAM_OUTLIER_LABEL_BLOCK, SEAM_PREP_TARGET_SPLITS, SEAM_PREP_TARGET_CV_CAPTURE, SEAM_SEQUENTIAL_LAYERS,
)


def seam_outlier_label_block(record: MemberSchemaRecord, classes: List[MemberLabels], codes_count: Int,
                             outputs: Int) raises -> List[Int32]:
    var out = List[Int32]()
    var addresses: List[Int] = [Int(UnsafePointer(to=record)), Int(UnsafePointer(to=classes)),
        Int(UnsafePointer(to=out))]
    var ints: List[Int] = [codes_count, outputs]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_NEIGHBORS), SEAM_OUTLIER_LABEL_BLOCK, addresses, ints^)
    _ = record
    _ = classes
    return out^


def seam_prep_target_splits(record: MemberSchemaRecord, mut call: MemberCall, est: String,
                            mut held: PrepSplitsHeld) raises -> Bool:
    if len(record.fold_test_ends) == 0 and len(record.cv_spec) == 0:
        return False  # an integer cv: the single form's first test (x_prep/prep_target_splits.mojo), without the unit
    var done = False
    var addresses: List[Int] = [Int(UnsafePointer(to=record)), Int(UnsafePointer(to=call)), Int(UnsafePointer(to=est)),
        Int(UnsafePointer(to=held)), Int(UnsafePointer(to=done))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_PREP), SEAM_PREP_TARGET_SPLITS, addresses, ints^)
    _ = record
    _ = call
    _ = est
    _ = held
    return done


def seam_prep_target_cv_capture(mut record: MemberSchemaRecord) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=record))]
    var ints = List[Int]()
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_PREP), SEAM_PREP_TARGET_CV_CAPTURE, addresses, ints^)
    _ = record


def seam_sequential_layers_result(plan: MemberPlan, state: Int, mut result: List[ResultArray]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=result))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_NN_SEQUENTIAL), SEAM_SEQUENTIAL_LAYERS, addresses, ints^)
    _ = plan
    _ = result
