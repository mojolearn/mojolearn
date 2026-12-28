# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE graph bodies shared by x_cnn's layers (`mojolearn.GCNConv`, `mojolearn.SAGEConv`: x_cnn/ops.mojo `spmm_at`,
`gcn_deg_at`, `gcn_norm_at`) and the functions of `mojolearn.neuralops` (neuralops/no_body.mojo `no_agg_point`,
`no_gcn_deg_point`, `no_gcn_norm_point`, `no_mean_scale_point`) (lane nf-neural-ops, 2026-12-01, round 2: one body
per operation). No GPU import.

A CSR view is one Int32 array q = [rowptr (rows + 1) | col (cap) | third block (cap)]; the slots of row r are
q[r] .. q[r + 1] - 1, in ascending (neighbour, edge id) order. x_cnn's third block holds the slot's row and its
per-slot values are in slot order (`eid_base` < 0: the value of slot s is vals[s]); neuralops' third block holds the
edge id and its per-edge values are in edge order (`eid_base` >= 0: the value of slot s is
vals[eid * heads + head]). The arithmetic is the same either way: the row's terms in slot order, folded by
`NoFold` (neuralops/no_fold.mojo, the pinned GEMM contract's fold: for rows of at most 128 slots the ordered chain
x_cnn always used).
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul, identical_div, identical_rsqrt
from neuralops.no_fold import NoFold

comptime GFPtr = MutPointer[Float32, MutAnyOrigin]
comptime GFIPtr = MutPointer[Int32, MutAnyOrigin]

#: The term of slot s (neighbour c, value v): SUM h[c, f]; COEF v * h[c, f]; DIV h[c, f] / v; EDGE h[eid, f] (a
#: per-edge row: messages, edge gradients; neuralops only).
comptime GF_SUM = 0
comptime GF_COEF = 1
comptime GF_DIV = 2
comptime GF_EDGE = 3


@always_inline
def graph_row_fold(h: GFPtr, vals: GFPtr, q: GFIPtr, lo: Int, hi: Int, col_base: Int, eid_base: Int,
                   f_count: Int, f: Int, mode: Int, heads: Int, head: Int) -> Float32:
    """The fold over slots lo .. hi - 1 of the mode's term for column f (module docstring). Each operand is
    flushed as read; a product or quotient is flushed before it is added."""
    var fold = NoFold(hi - lo)
    for s in range(lo, hi):  # the row's slots, in CSR order (ascending neighbour, then edge id)
        if mode == GF_EDGE:
            fold.push(ftz(h[unsafe_offset=Int(q[unsafe_offset=eid_base + s]) * f_count + f]))
            continue
        var c = Int(q[unsafe_offset=col_base + s])
        var v = ftz(h[unsafe_offset=c * f_count + f])
        if mode != GF_SUM:
            var vi = s
            if eid_base >= 0:
                vi = Int(q[unsafe_offset=eid_base + s]) * heads + head
            if mode == GF_COEF:
                v = ftz(identical_mul(ftz(vals[unsafe_offset=vi]), v))
            else:
                v = ftz(identical_div(v, ftz(vals[unsafe_offset=vi])))
        fold.push(v)
    return fold.result()


@always_inline
def graph_mean(v: Float32, count: Int) -> Float32:
    """PyG's mean of a neighbourhood fold: v / count, flushed; +0.0 for an empty row."""
    if count > 0:
        return ftz(identical_div(ftz(v), Float32(count)))
    return Float32(0)


@always_inline
def gcn_dis(deg: Float32) -> Float32:
    """PyG gcn_norm's deg^-1/2: the portable reciprocal square root when deg > 0, +0.0 when it is 0 (the masked inf), and
    not a number for a negative sum of edge weights or a NaN, which PyG's mask leaves as they are."""
    if deg > Float32(0):
        return ftz(identical_rsqrt(deg))
    return Float32(0) if deg == Float32(0) else bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def gcn_norm_value(dis_src: Float32, w: Float32, dis_dst: Float32) -> Float32:
    """dis[src] * w * dis[dst], left to right as PyG's `deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]`."""
    var t = ftz(identical_mul(ftz(dis_src), ftz(w)))
    return ftz(identical_mul(t, ftz(dis_dst)))
