# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn.
"""CatBoost tree traversal and raw scoring, shared by the host and GPU runners."""

from std.memory import bitcast
from core.soft_f64 import sf64_add, sf64_mul, sf64_to_f32
from xtrees.tree_import import IMP_F_DEFAULT_LEFT
from xtrees.tree_import_units import F32P, I32P

comptime U64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def _ordered(bits: UInt32) -> UInt32:
    # IEEE numeric order, including subnormals. Both signed zeros compare equal.
    if (bits << 1) == 0:
        return UInt32(0x80000000)
    return ~bits if (bits >> 31) != 0 else (bits ^ UInt32(0x80000000))


@always_inline
def catboost_leaf(t: Int, row: Int, x: F32P, off: I32P, feat: I32P, thr: F32P, left: I32P,
                 right: I32P, flags: I32P) -> Int:
    var root = Int(off[t])
    var node = root
    while feat[node] >= 0:  # tree walk: each split selects the next model node
        var bits = bitcast[DType.uint32](x[row + Int(feat[node])])
        var go_left = _ordered(bits) <= _ordered(bitcast[DType.uint32](thr[node]))
        if (bits & UInt32(0x7fffffff)) > UInt32(0x7f800000):
            go_left = (Int(flags[node]) & IMP_F_DEFAULT_LEFT) != 0
        node = root + Int(left[node] if go_left else right[node])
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
        total = sf64_add(total, leaves[g])
    total = sf64_mul(total, scale)
    if t0 == 0:
        total = sf64_add(total, bias[j])
    dst[u] = sf64_to_f32(total)


@always_inline
def catboost_leaf_unit(u: Int, d: Int, count: Int, t0: Int, k: Int, x: F32P, off: I32P, feat: I32P,
                      thr: F32P, left: I32P, right: I32P, flags: I32P, leaf_id: I32P, dst: I32P):
    var t = t0 + (u % count) * k
    var g = catboost_leaf(t, (u // count) * d, x, off, feat, thr, left, right, flags)
    dst[u] = leaf_id[g]
