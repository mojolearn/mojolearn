# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTI-GPU EVIDENCE TEST'S SEAM (sub-lane split-verify, 2026-12-08): the internal entry
mojolearn_verify_multi_gpu (capi/mojolearn_core_capi.mojo; only the release check tests/native/release_multi_gpu.mojo
calls it) runs the
evidence of composed models, which runs verify lanes in-process (core/multi_gpu_evidence.mojo, over
core/verify_run.mojo). In the single library the direct calls, inlined (the same code as before). A split build stages
capi/split/front/core/seam_verify_evidence.mojo over this file: each command through the evidence unit's entry
(core/split_verify.mojo SEAM_VERIFY_MULTI_GPU / SEAM_VERIFY_MULTI_GPU_ROLE), so the front compiles neither the
evidence test nor the lane run. Once per command."""
from core.multi_gpu_evidence import multi_gpu_evidence, multi_gpu_evidence_role


@always_inline
def seam_multi_gpu_evidence(out_path: String, max_devices: Int, processes: Int, parts: Int) raises -> Bool:
    return multi_gpu_evidence(out_path, max_devices, processes, parts)


@always_inline
def seam_multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    return multi_gpu_evidence_role(out_path, mode)
