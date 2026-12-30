# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The finite check of a CausalLM's top-level weights (transformer/causal_lm_core.mojo)."""
from core.host_finite_scan import host_all_finite_f32


def causal_lm_check_finite(ptr: MutPointer[Float32, MutUntrackedOrigin], n: Int) raises:
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_f32(ptr, n):
        raise Error("CausalLM: top-level weight is not finite")
