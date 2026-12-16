# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_seq_steps.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names, through the entry of the unit that holds SEQUENCE (SPLIT_OP_SEAM with
SEAM_SEQ_VALID_CLASSES / SEAM_SEQ_STEP_WEIGHTS; the unit answers with core/sequence_steps_run.mojo
`sequence_steps_run_answer`). Once per fit / score of a SEQUENCE classifier given lengths. Imports no family module."""
from core.member_labels_types import MemberLabels
from core.member_families import MEMBER_FAMILY_SEQUENCE
from core.split_unit import split_unit_seam
from core.split_unit_map_families import split_unit_of_family
from core.seam_ids_b import SEAM_SEQ_VALID_CLASSES, SEAM_SEQ_STEP_WEIGHTS


def seam_sequence_valid_step_classes(mut labels: MemberLabels, mut codes: List[Int32], n: Int, steps: Int,
                                     lengths: Int) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=labels)), Int(UnsafePointer(to=codes))]
    var ints: List[Int] = [n, steps, lengths]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SEQUENCE), SEAM_SEQ_VALID_CLASSES, addresses, ints^)
    _ = labels
    _ = codes


def seam_sequence_step_weights(n: Int, steps: Int, lengths: List[Float32], sw: Int,
                               sw_steps: Bool) raises -> List[Float32]:
    var out = List[Float32]()
    var addresses: List[Int] = [Int(UnsafePointer(to=lengths)), Int(UnsafePointer(to=out))]
    var ints: List[Int] = [n, steps, sw, 1 if sw_steps else 0]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SEQUENCE), SEAM_SEQ_STEP_WEIGHTS, addresses, ints^)
    _ = lengths
    return out^
