# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE ROW OF THE SOFTMAX LOSS (the mathematics and DEVIATION 705: glm_softmax.mojo, whose kernels call it, as do Newton's
second derivatives, newton.mojo, and the steps of 'sag' and 'saga', sag_steps.mojo, on both columns). A leaf: no device
import, no state."""
from checks.numerics import ftz
from core.lse_line import lse_exp, lse_finish

#: Their seed for the per-row max (`T etaMax = -1e9`), exactly representable.
comptime SOFTMAX_MAX_SEED = Float32(-1e9)


@always_inline
def softmax_row_max(
    z: MutPointer[Float32, MutAnyOrigin], i: Int, n_classes: Int
) -> Float32:
    """Phase 1's SELECTION over the `C` logits of row `i`: a serial
    ascending scan with a strict `>` from the seed, so the lower index wins
    a tie and `+0.0` / `-0.0` are never adjudicated by a hardware max
    (ADDENDUM 11). The VALUE is theirs (`raft::max` over the same
    operands); only the tie and signed-zero rule is pinned."""
    var eta_max = SOFTMAX_MAX_SEED
    for c in range(n_classes):
        var v = z.unsafe_load(c + n_classes * i)
        if v > eta_max:
            eta_max = v
    return eta_max


@always_inline
def softmax_row(z: MutPointer[Float32, MutAnyOrigin], i: Int, C: Int, label: Float32) -> Float32:
    """Phases 1 to 3 of row `i`: its dZ in place of its logits; returns `lse - eta_y` (0 when the label matched no
    class). The one body of its callers."""
    # Phase 1: the max (selection) and the label's logit.
    var eta_max = softmax_row_max(z, i, C)
    var delta = False
    var eta_y = Float32(0.0)
    for c in range(C):
        if Float32(c) == label:
            delta = True
            eta_y = z.unsafe_load(c + C * i)
    # Phase 2: lse = etaMax + log(sum exp(eta - etaMax)), serial ascending.
    var s = Float32(0.0)
    for c in range(C):
        s = ftz(s + lse_exp(z.unsafe_load(c + C * i), eta_max))
    var lse = lse_finish(eta_max, s)
    # Phase 3: dZ = exp(eta - lse) - (c == label).
    for c in range(C):
        var p = lse_exp(z.unsafe_load(c + C * i), lse)
        var d = Float32(1.0) if Float32(c) == label else Float32(0.0)
        z.unsafe_store(c + C * i, ftz(p - d))
    return ftz(lse - eta_y) if delta else Float32(0.0)
