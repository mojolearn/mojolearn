# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_verify_evidence.mojo IN A SPLIT BUILD (sub-lane split-verify; staged over it by tools/ops/capi_split.py):
the multi-GPU evidence test's two commands through the evidence unit's entry. Once per command. Imports no family and
not the lane run."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_EVIDENCE
from core.split_verify import SEAM_VERIFY_MULTI_GPU, SEAM_VERIFY_MULTI_GPU_ROLE


def seam_multi_gpu_evidence(out_path: String, max_devices: Int, processes: Int, parts: Int) raises -> Bool:
    var answer = False
    var addresses: List[Int] = [Int(UnsafePointer(to=out_path)), Int(UnsafePointer(to=answer))]
    var ints: List[Int] = [max_devices, processes, parts]
    _ = split_unit_seam(SPLIT_UNIT_EVIDENCE, SEAM_VERIFY_MULTI_GPU, addresses, ints^)
    _ = out_path
    return answer


def seam_multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    var answer = False
    var addresses: List[Int] = [Int(UnsafePointer(to=out_path)), Int(UnsafePointer(to=mode)),
                                Int(UnsafePointer(to=answer))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_EVIDENCE, SEAM_VERIFY_MULTI_GPU_ROLE, addresses, ints^)
    _ = out_path
    _ = mode
    return answer
