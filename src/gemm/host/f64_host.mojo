# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BINARY64 MATRIX PRODUCT on the host column (lane w970, 2026-12-27): the product of the table
mojolearn.fp64.functions.v1 (gemm/f64_fn_entry.mojo), the host twin of gemm/f64_device.mojo. Every cell is
gemm/f64_cells.mojo's one body, and that file has the definition and why the bits are the same on every column.

THE SPLIT. A cell is a function of one row of op(A) and one column of op(B): the rows of C are the units, cut by the
one minimum-work rule (core/host_predict_threads.mojo). A thread count moves no bit.

A LEAF: it imports the body and the split, and no linear algebra beside them. State: none."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gemm.f64_cells import f64_cell, f64_gemm_check, f64_strides

comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]

#: The scalar operations of one step of a cell (two loads, the fused multiply-add, the strides), for the split's rule.
comptime _STEP_WORK = 6


def _words(address: Int) raises -> _U64P:
    if address == 0:
        raise Error("mojolearn: null buffer address")
    return _U64P(unsafe_from_address=address)


def f64_gemm_host_run(c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, op: Int) raises:
    """C[m x n] = op(A) . op(B) into the binary64 words at `c_at`: `f64_gemm_host_strides` with the operation's four
    strides."""
    var strides = f64_strides(op, m, n, k)
    f64_gemm_host_strides(c_at, a_at, b_at, m, n, k, strides[0], strides[1], strides[2], strides[3])


@always_inline  # (CARE: linalg.matmul_fp64's host call pays no call for the body having been taken out)
def f64_gemm_host_strides(
    c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int
) raises:
    """THE product on the host: C[i, j] = the chain over p of A[i * a_si + p * a_sp] * B[p * b_sp + j * b_sj] into the
    binary64 words at `c_at`, the four strides themselves (gemm/f64_device.mojo `f64_gemm_enqueue`'s twin; lane w972: a
    caller that reads an operand transposed, as a layer's backward does, passes its strides and copies nothing). The
    statements `f64_gemm_host_run` held, the strides given."""
    var c = _words(c_at)
    var a = _words(a_at)
    var b = _words(b_at)
    # the whole call's steps for the split's rule, held below 2^62 (m * n and k are each at most 2^30)
    var tasks = host_predict_task_count_work(m, min(m * n, 1 << 26) * min(k, 1 << 26) * _STEP_WORK)
    var chunk = host_predict_chunk(m, tasks)

    def _part(task: Int) {imm c, imm a, imm b, imm m, imm n, imm k, imm a_si, imm a_sp, imm b_sp, imm b_sj, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, m)):  # parallel: this task's rows of C
            var into = c.unsafe_offset(i * n)
            var a_row = i * a_si
            for j in range(n):
                into.unsafe_store(j, f64_cell(a, b, a_row, a_sp, j * b_sj, b_sp, k))

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def f64_gemm_native(a: List[Int], p: List[Int]) raises -> Int:
    """The product: addresses (c, a, b), params (m, n, k, op); returns the cells."""
    f64_gemm_check("matmul_fp64", a, p)
    f64_gemm_host_run(a[0], a[1], a[2], p[0], p[1], p[2], p[3])
    return p[0] * p[1]
