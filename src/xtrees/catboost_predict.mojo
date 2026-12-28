# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn.
"""CatBoost tree traversal and raw scoring, shared by the host and GPU runners."""

from std.memory import bitcast
from core.soft_f64 import sf64_add, sf64_mul, sf64_to_f32
from xtrees.catboost_split import catboost_gt
from xtrees.tree_import import IMP_F_DEFAULT_LEFT
from xtrees.tree_import_units import F32P, I32P

comptime U64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def catboost_node_right(node: Int, xv: Float32, thr: F32P, flags: I32P) -> Bool:
    """Split `node`'s decision for the RAW input value xv (never flushed): `x > border` on the stored float32 bits,
    NaN right only for a nan_right split (no IMP_F_DEFAULT_LEFT) whose border is not +inf. The one body of the
    CatBoost decision: the scorers (`catboost_leaf`) and TreeSHAP (xtrees/shap_imported.mojo `_shap_child`) call it,
    so the explanation walks the branch the prediction takes, subnormal inputs included (lane cxc-catboost)."""
    var nan_right = (Int(flags[unsafe_offset=node]) & IMP_F_DEFAULT_LEFT) == 0
    return catboost_gt(bitcast[DType.uint32](xv), bitcast[DType.uint32](thr[unsafe_offset=node]), nan_right)


@always_inline
def catboost_leaf(t: Int, row: Int, x: F32P, off: I32P, feat: I32P, thr: F32P, left: I32P,
                 right: I32P, flags: I32P) -> Int:
    var root = Int(off[unsafe_offset=t])
    var node = root
    while feat[unsafe_offset=node] >= 0:  # tree walk: each split selects the next model node
        var go_right = catboost_node_right(node, x[unsafe_offset=row + Int(feat[unsafe_offset=node])], thr, flags)
        node = root + Int(right[unsafe_offset=node] if go_right else left[unsafe_offset=node])
    return node


@always_inline
def catboost_margin_unit(u: Int, d: Int, k: Int, t0: Int, t1: Int, x: F32P, off: I32P, feat: I32P,
                        thr: F32P, left: I32P, right: I32P, flags: I32P, leaves: U64P, scale: UInt64,
                        bias: U64P, dst: F32P):
    var j = u % k
    var row = (u // k) * d
    var total = UInt64(0)
    # One copy of each tree per output, contiguous in the model's order.
    for t in range(t0 + j, t1, k):
        var g = catboost_leaf(t, row, x, off, feat, thr, left, right, flags)
        total = sf64_add(total, leaves[unsafe_offset=g])
    total = sf64_mul(total, scale)
    if t0 == 0:
        total = sf64_add(total, bias[unsafe_offset=j])
    dst[unsafe_offset=u] = sf64_to_f32(total)


@always_inline
def catboost_leaf_unit(u: Int, d: Int, count: Int, t0: Int, k: Int, x: F32P, off: I32P, feat: I32P,
                      thr: F32P, left: I32P, right: I32P, flags: I32P, leaf_id: I32P, dst: I32P):
    var t = t0 + (u % count) * k
    var g = catboost_leaf(t, (u // count) * d, x, off, feat, thr, left, right, flags)
    dst[unsafe_offset=u] = leaf_id[unsafe_offset=g]
