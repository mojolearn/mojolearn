# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A metric's sample_weight check: finite and nonnegative entries, a positive total, in the metric's words. Moved
unchanged out of metrics/metrics_reg_run.mojo by lane untangle-front (2026-12-09): core/member_host_door.mojo's
composed score admits a score's sample_weight with it, and shared code never imports family code. metrics_reg_run.mojo
imports it back. Once per weighted metric call or score; three host scans of the weights, as before."""
from core.host_finite_scan import host_all_finite_f32
from core.family_cast_impl import family_min_f32, family_max_f32


def reg_check_weights(address: Int, n: Int, caller: String) raises:
    """`_metrics_impl._sample_weight_f32`'s values: finite and nonnegative,
    a positive total (`_reg_weights`)."""
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    if not host_all_finite_f32(words, n) or (n > 0 and family_min_f32(words, n) < 0):
        raise Error("mojolearn " + caller + ": sample_weight must have finite nonnegative entries")
    if n == 0 or not family_max_f32(words, n) > 0:
        raise Error("mojolearn " + caller + ": sample_weight must have positive total weight")
