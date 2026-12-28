# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BINARY64 MATRIX PRODUCT: the one body (lane w970, 2026-12-27; docs/plans/OPEN_WORK_0.9.2.md section E1c). The host
column (gemm/host/f64_host.mojo) and the device kernel (gemm/f64_device.mojo) inline `f64_cell`, so their bits agree by
construction. A leaf: it imports the float64 words (core/d64_words.mojo), the three operation numbers and nothing else:
no file of the float32 product and none of the reduced operand formats (gemm/operand_cells.mojo), so an edit of either
rebuilds no library that holds this one, and the reverse.

THE DEFINITION. C = op(A) . op(B) with A, B and C binary64, each a UInt64 word an element (the bits of the double).
A cell is ONE CHAIN from +0.0, p ascending:

    acc <- fusedMultiplyAdd(A[i, p], B[p, j], acc)        the exact product added, ONE rounding a step

to nearest, ties to even, with subnormals kept (binary64 has no flush here). The fused operation is asked for by name;
it is never a compiler's contraction. A NaN cell is the one canonical quiet NaN (`dcanon`).

THE LIBRARY'S ONE FLOAT64 PRODUCT RULE (audit w972a, 2026-12-27). linalg.matmul_fp64, a layer of the multi-layer
perceptron with operand_format='float64' (sequence/mlp_f64_step.mojo) and a linear layer of a float64 `nn.Sequential`
(sequence/seq_wide.mojo W_LINEAR_FWD / _DW / _DX, released with it) are this chain: the same words for the same operands
(checks/native_tests/seq_wide_check.mojo compares the last with this cell). The float32 profile's step is a fused
multiply-add too. Until that audit this cell rounded the product first, a second rule and one rounding more a step.

WHY THE SAME BITS ON EVERY COLUMN, and how a device with native doubles holds them. The operation is
core/d64_words.mojo `dfma`: on the Apple GPU, which has no float64, core/soft_f64.mojo `sf64_fma`, correctly rounded
integer arithmetic (Berkeley SoftFloat's construction); on the host, NVIDIA and AMD the binary64 unit's fused
multiply-add on the bitcast words. IEEE 754 fixes its result in round-to-nearest-even, so the soft words and the native
unit give the same word at every step, and the chain's order is the same loop: the same bits.

WHY ONE CHAIN, where the float32 product folds a tree of leaves: the tree's stack is float32 registers
(gemm/checks/gemm_fold.mojo), and a second stack of 64-bit words would put the soft operation at several sites of an
Apple kernel. ONE fused multiply-add at one site in one loop is the kernel's inlined body (AGENTS.md part 6, a Metal
kernel's inlined size: about 700 instructions).

`fast`: nothing here reads the numeric mode; a `fast` library runs this computation. There is no fast-only branch."""
# PROVENANCE: ~/mojolearn-evidence/w970/PROVENANCE.md. IEEE Std 754-2019: 3.4 (binary64), 4.3.1 (roundTiesToEven), 5.4.1
# (fusedMultiplyAdd is correctly rounded). The words and their soft arithmetic are core/d64_words.mojo and
# core/soft_f64.mojo of this repository, called and not restated. No MAX source or MAX-licensed material was read.
from core.d64_words import D64_ZERO, dcanon, dfma
from gemm.contract import OP_NN, OP_NT, OP_TN

#: a request's largest element count of an operand or of the product (a kernel counts in Int32)
comptime F64_MAX_COUNT = 1073741824


@always_inline
def f64_strides(op: Int, m: Int, n: Int, k: Int) -> Tuple[Int, Int, Int, Int]:
    """`(a_si, a_sp, b_sp, b_sj)`: A_eff[i, p] = a[i * a_si + p * a_sp] and B_eff[p, j] = b[p * b_sp + j * b_sj], the
    float32 contract's section 3 (gemm/checks/gemm_identical.mojo `gemm_operand_strides`, the same four cases; restated
    because that module is the float32 product's GPU file; checks/native_tests/f64_gemm_check.mojo compares them)."""
    var a_si = k
    var a_sp = 1
    if op == OP_TN:
        a_si = 1
        a_sp = m
    var b_sp = n
    var b_sj = 1
    if op == OP_NT:
        b_sp = 1
        b_sj = k
    return (a_si, a_sp, b_sp, b_sj)


@always_inline
def f64_cell[oa: MutOrigin, ob: MutOrigin](
    a: MutPointer[UInt64, oa], b: MutPointer[UInt64, ob], a_row: Int, a_sp: Int, b_col: Int, b_sp: Int, k: Int
) -> UInt64:
    """C[i, j] as a word: `a_row` = i * a_si, `b_col` = j * b_sj. The chain of the module note: one `dfma` a
    step, at one site."""
    var acc = D64_ZERO
    for p in range(k):
        acc = dfma(a.unsafe_load(a_row + p * a_sp), b.unsafe_load(p * b_sp + b_col), acc)
    return dcanon(acc)


def f64_gemm_check(who: String, addresses: List[Int], params: List[Int]) raises:
    """The product's request, on both columns: addresses (c, a, b), binary64 words; params (m, n, k, op)."""
    if len(addresses) != 3 or len(params) != 4:
        raise Error("RuntimeError: mojolearn fp64 entry: " + who + " takes 3 addresses (c, a, b) and the params m, n, k, op")
    var m = params[0]
    var n = params[1]
    var k = params[2]
    var op = params[3]
    if m <= 0 or n <= 0 or k <= 0:
        raise Error(who + ": m, n and k must all be positive, got m=" + String(m) + " n=" + String(n) + " k=" + String(k))
    if op != OP_NN and op != OP_NT and op != OP_TN:
        raise Error(who + ": op must be 0 (OP_NN), 1 (OP_NT) or 2 (OP_TN), got " + String(op))
    if m > F64_MAX_COUNT // n or m > F64_MAX_COUNT // k or n > F64_MAX_COUNT // k:
        raise Error(who + ": the product and each operand hold at most 2^30 elements, got m=" + String(m) + " n="
                    + String(n) + " k=" + String(k))
    if addresses[0] == 0 or addresses[1] == 0 or addresses[2] == 0:
        raise Error("mojolearn: null buffer address")
