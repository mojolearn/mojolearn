# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_verify_evidence.mojo IN A SPLIT BUILD (sub-lane split-verify; staged over it by tools/ops/capi_split.py):
the cross-vendor test's one command, a role, through the evidence unit's entry. Once per role. Imports no family and
not the lane run."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_EVIDENCE
from core.split_verify import SEAM_VERIFY_MULTI_GPU_ROLE


def seam_multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    var answer = False
    var addresses: List[Int] = [Int(UnsafePointer(to=out_path)), Int(UnsafePointer(to=mode)),
                                Int(UnsafePointer(to=answer))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_EVIDENCE, SEAM_VERIFY_MULTI_GPU_ROLE, addresses, ints^)
    _ = out_path
    _ = mode
    return answer
