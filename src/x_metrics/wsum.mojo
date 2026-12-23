# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTED COUNT'S SUMS, one body (lane w708b; moved unchanged from x_metrics/cm_epi.mojo `_wsum_leaf` /
`_wsum_fold`, lane box-run-2-fix): the matched rows' weight and the total weight of n rows, each a soft binary64 sum
(core/soft_f64.mojo: integer arithmetic, so an Apple GPU, NVIDIA, AMD and the host compute one word) of the float32
weights widened exactly.

Two callers run it: the metrics program's weighted accuracy / hamming / zero-one stages (cm_epi's KIND_WSUM_LEAF and
KIND_WSUM_FOLD, the public accuracy_score), and x_linear's XL_OP_HITS with weights (x_linear/path_sums.mojo), which
counts on the device the rows a cross-validated classifier fit classifies: the same leaves, the same tree, so the same
bits as accuracy_score's.

THE ORDER: WSUM_BLOCK rows a leaf, ascending from 0.0; then the leaves folded by a fixed tree, slot a + stride into
slot a for stride 1, 2, 4, ... It depends on n only. No launch or allocation here."""
from core.soft_f64 import SF64_ZERO, sf64_add, sf64_from_f32
from x_metrics.common import FP, ld, ldi
from x_metrics.tail import ld64, st64

#: rows per leaf unit. A constant of the source, never of a launch, a core count or a vendor.
comptime WSUM_BLOCK = 256


@always_inline
def wsum_blocks(n: Int) -> Int:
    """The leaves of n rows, at least one."""
    return max((n + WSUM_BLOCK - 1) // WSUM_BLOCK, 1)


@always_inline
def wsum_leaf_at(t: Int, matches: FP, m_at: Int, weights: FP, w_at: Int, slots: FP, s_at: Int, n: Int, k: Int):
    """Leaf t: rows [t * WSUM_BLOCK, min(n, (t + 1) * WSUM_BLOCK)) in ascending order, from 0.0: every weight
    (word w_at + r, flushed, widened exactly) into the total, and into the hit when the Int32 word m_at + r of
    `matches` is a label in [0, k). Writes [hit, total] (4 words) at s_at + 4t."""
    var lo = t * WSUM_BLOCK
    var hi = min(n, lo + WSUM_BLOCK)
    var hit = SF64_ZERO
    var tot = SF64_ZERO
    for r in range(lo, hi):
        var w = sf64_from_f32(ld(weights, w_at + r))
        tot = sf64_add(tot, w)
        var m = ldi(matches, m_at + r)
        if m >= 0 and m < k:
            hit = sf64_add(hit, w)
    st64(slots, s_at + 4 * t, hit)
    st64(slots, s_at + 4 * t + 2, tot)


@always_inline
def wsum_fold_at(t: Int, slots: FP, s_at: Int, stride: Int, nb: Int):
    """Unit t of one level of the fixed tree fold over the nb leaf slots: slot a + stride added into slot a,
    a = 2 * stride * t (both channels), when a + stride < nb. Levels stride = 1, 2, 4, ... while stride < nb leave
    the sums in slot 0; no unit reads a slot another unit of the same level writes."""
    var a = 2 * stride * t
    var b = a + stride
    if b >= nb:
        return
    st64(slots, s_at + 4 * a, sf64_add(ld64(slots, s_at + 4 * a), ld64(slots, s_at + 4 * b)))
    st64(slots, s_at + 4 * a + 2, sf64_add(ld64(slots, s_at + 4 * a + 2), ld64(slots, s_at + 4 * b + 2)))


@always_inline
def wsum_fold_units(nb: Int, stride: Int) -> Int:
    """The units of the level `stride`."""
    return (nb - stride + 2 * stride - 1) // (2 * stride)
