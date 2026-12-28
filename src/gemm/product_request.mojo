# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SHAPES OF A PRODUCT REQUEST, read once (lane w970, 2026-12-27): `[m, n, k, op]` of a descriptor call's two
any-rank arrays and its two transpose flags, with the refusals in words. The one reading of the products of the tables
mojolearn.fp8.functions.v1 (gemm/operand_fn_entry.mojo: matmul_fp8, matmul_fp16, matmul_fp4) and
mojolearn.fp64.functions.v1 (gemm/f64_fn_entry.mojo: matmul_fp64); it was the middle of gemm/operand_fn_entry.mojo
`_matmul`. A leaf: the request's readers (core/fn_f5_shared.mojo) and the three operation numbers; no kernel, no cell.
Once a call; nothing per element. State: none."""
from core.fn_f5_shared import F5IntPtr, f5_rank_shape, f5_shape_text
from gemm.contract import OP_NN, OP_NT, OP_TN

#: a product's and an operand's largest element count (a kernel counts in Int32)
comptime PRODUCT_MAX_COUNT = 1073741824


def _bool_text(v: Bool) -> String:
    return String("True") if v else String("False")


def product_request_extents(
    who: String, q: F5IntPtr, rank_a: Int, rank_b: Int, transpose_a: Int, transpose_b: Int
) raises -> List[Int]:
    """`[m, n, k, op]` of the request `q`: a's rank at int slot `rank_a` with its extents after it, b's at `rank_b`, the
    transpose flags at their slots. Refused in words: an operand that is not 2-D, both transposes together, contracted
    extents that differ, an operand or a product past 2^30 elements."""
    var sa = f5_rank_shape(q, rank_a, rank_a + 1)
    var sb = f5_rank_shape(q, rank_b, rank_b + 1)
    if len(sa) != 2 or len(sb) != 2:
        raise Error("ValueError: " + who + ": a and b must each have two axes, got a.shape=" + f5_shape_text(sa)
            + " and b.shape=" + f5_shape_text(sb))
    var ta = q[unsafe_offset=transpose_a] != 0
    var tb = q[unsafe_offset=transpose_b] != 0
    if ta and tb:
        raise Error("ValueError: " + who + ": transpose_a and transpose_b together is not one of the three products"
            + " served (a @ b, a @ b.T, a.T @ b); write (b @ a).T with the flags swapped")
    var op = OP_NN
    var m = sa[0]
    var k = sa[1]
    var kb_extent = sb[0]
    var n = sb[1]
    if ta:
        op = OP_TN
        k = sa[0]
        m = sa[1]
    elif tb:
        op = OP_NT
        n = sb[0]
        kb_extent = sb[1]
    if k != kb_extent:
        raise Error("ValueError: " + who + ": the contracted extents differ, a gives " + String(k) + " and b gives "
            + String(kb_extent) + " (a.shape=" + f5_shape_text(sa) + ", b.shape=" + f5_shape_text(sb) + ", transpose_a="
            + _bool_text(ta) + ", transpose_b=" + _bool_text(tb) + ")")
    if m > 0 and n > 0 and k > 0 and (
        m > PRODUCT_MAX_COUNT // n or m > PRODUCT_MAX_COUNT // k or n > PRODUCT_MAX_COUNT // k
    ):
        raise Error("ValueError: " + who + ": the product and each operand hold at most 2^30 elements, got a.shape="
            + f5_shape_text(sa) + " and b.shape=" + f5_shape_text(sb))
    var answer: List[Int] = [m, n, k, op]
    return answer^
