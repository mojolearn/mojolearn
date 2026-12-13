# SPDX-License-Identifier: Apache-2.0
"""The Mamba-3 carried-state piece shapes and names, read by the Mamba door's
carried-state call (bindings/samba_inference_native_door.mojo `_m3_state_call`,
bindings/mamba_public_native_door.mojo). Typed Mojo only, no Python import
(tools/python_free_dirs.sh). The rest of this file (the Samba stack's
admission checks, program words, host embedding and head, loss) was removed
with Samba (Andrew, 2026-12-01)."""


def _m3_shapes(b: Int, h: Int) -> List[List[Int]]:
    var result = List[List[Int]]()
    result.append([b, h, 32])
    result.append([b, h, 64, 128])
    result.append([b, 64, h, 128])
    result.append([b, 64, h, 128])
    result.append([b, 64, h, 64])
    result.append([b, 64, h])
    result.append([b, 64, h])
    result.append([b, 64, h])
    result.append([b, h, 128])
    result.append([b, h, 64])
    return result^


def _m3_names() -> List[String]:
    return [String("theta"), String("h"), String("buffer_qrot"), String("buffer_krot"),
            String("buffer_v"), String("buffer_dt"), String("buffer_sig"), String("buffer_adt"),
            String("pending_k"), String("pending_v")]
