# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VENDOR TEST'S SEAM (sub-lane split-verify, 2026-12-08; lane w507, 2026-12-19): the internal entry
mojolearn_verify_multi_gpu (capi/mojolearn_core_capi.mojo; only the one-time test's program
tests/native/cross_vendor_once.mojo calls it) runs one role of the cross-vendor test (core/multi_gpu_evidence.mojo, over
core/verify_run.mojo). In the single library the direct call, inlined. A split build stages
capi/split/front/core/seam_verify_evidence.mojo over this file: the role through the evidence unit's entry
(core/split_verify.mojo SEAM_VERIFY_MULTI_GPU_ROLE), so the front compiles neither the test nor the lane run. Once per
role."""
from core.multi_gpu_evidence import multi_gpu_evidence_role


@always_inline
def seam_multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    return multi_gpu_evidence_role(out_path, mode)
