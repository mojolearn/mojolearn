# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE JOINT AMD + NVIDIA TEST (two GPUs of DIFFERENT vendors, AT THE SAME TIME, training ONE model).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-vendor-training.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-19 and 2026-12-23.)
# ============================================================================================================
"""THE ONE-TIME CROSS-VENDOR TEST'S PROGRAM (lane w507, 2026-12-19; not a native check: no `# native-check` line, so no
tier plans it and no release runs it). Started by tools/ops/cross_vendor_once_job.sh, once per role, on an NVIDIA and an
AMD machine training one causal transformer language model together (lane w604; or on one machine's CPU library by
`tools/ops/cross_vendor_once.sh rehearse`; docs/verification/CROSS_VENDOR_ONCE.md): one call of the library's internal C function
`mojolearn_verify_multi_gpu` with the role's document path (MOJOLEARN_XV_OUT) and words (MOJOLEARN_XV_MODE), then the
process ends; a refusal prints the core's words and exits non-zero. Every verdict is the core's
(src/core/multi_gpu_evidence.mojo, judged behind the C function); this program only starts it. Linked against the
built C library (mojo_api, as every linked program: tools/ops/native_testsuite.sh `program`)."""
from std.os import getenv
from std.ffi import external_call
from mojo_api.capi_pack import c_text, capi_check

comptime XV_OUT_ENV = "MOJOLEARN_XV_OUT"
comptime XV_MODE_ENV = "MOJOLEARN_XV_MODE"


def main() raises:
    var out_path = String(getenv(XV_OUT_ENV))
    var mode = String(getenv(XV_MODE_ENV))
    if out_path.byte_length() == 0 or mode.byte_length() == 0:
        raise Error("cross_vendor_once: set " + String(XV_OUT_ENV) + " (the role's document) and " + String(XV_MODE_ENV)
                    + " (its words: coordinator, worker, reference or compare ...)")
    var out_c = c_text(out_path)
    var mode_c = c_text(mode)
    var rc = external_call["mojolearn_verify_multi_gpu", Int](Int(out_c.unsafe_ptr()), Int(mode_c.unsafe_ptr()))
    _ = len(out_c)  # read through its address by the call
    _ = len(mode_c)
    capi_check(rc)
