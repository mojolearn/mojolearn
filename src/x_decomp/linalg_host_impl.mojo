# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host entries of `bindings/_mojolearn_linalg_host.mojo`: the reads,
oracle calls and result copies each door ran with the GIL released, moved
here with no Python import (lane thin-core, 2026-10-21: a pure move, no bit
change). The binding keeps the argument checks and calls one function."""
from core.hostptr import f32_ptr, read_f32, read_i8, read_i32, read_u16
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from cholesky.host.chol_oracle import (
    CholHostFactor,
    chol_host_potrf,
    chol_host_solve,
)
from cholesky.host.chol_oracle import chol_host_factor_run as cholesky_factor_host_run  # lane dedup-core: the one body
from gemm.host.identical_gemm import gemm_oracle
from x_decomp.linalg_public import (
    host_qr_r,
    host_svdvals,
)
from gemm.host.gemm_lowbit_oracle import (
    gemm_bf16_both_oracle,
    gemm_bf16_oracle,
    gemm_int8_oracle,
    narrow_bf16,
    quantize_rows_int8,
    widen_bf16,
)
from gemm.contract import BF16_BOTH, BF16_LEFT
# lane w58-finish (2026-12-13): the two low-bit unpacks moved word for word to the leaf x_decomp/lowbit_host_run.mojo
# (a module that only unpacks packed weights imports the leaf and compiles none of the entries below); imported back,
# so every importer of this module finds `dequantize_int8_host_run` and `from_bf16_host_run` where it did
from x_decomp.lowbit_host_run import dequantize_int8_host_run, from_bf16_host_run
from gemm.f16_widen import f16_bits_to_f32
from gemm.host.gemm_int15_oracle import (
    Int15Rows,
    dequantize_rows_int15,
    gemm_int15_oracle,
    join_int15,
    quantize_rows_int15,
    split_int15,
)


def gemm_host_run(cp: MutPointer[Float32, MutUntrackedOrigin], a_address: Int, b_address: Int, op: Int, m: Int, n: Int, k: Int) raises -> Int:
    """The GIL-free body of `gemm_binding` (moved word for word)."""
    var a = read_f32(a_address, m * k)
    var b = read_f32(b_address, n * k)
    # THE ONE LINE THAT COMPUTES ANYTHING.
    var c = gemm_oracle(a, b, op, m, n, k)
    for i in range(m * n):
        cp[unsafe_offset=i] = c[i]
    return m * n


def cholesky_solve_host_run(factor: CholHostFactor, b: List[Float32], n: Int, nrhs: Int, xp: MutPointer[Float32, MutUntrackedOrigin], check_finite: Bool = True) raises:
    """The GIL-free body of `cholesky_solve_binding` (moved word for word)."""
    var x = chol_host_solve(factor, b, nrhs, check_finite)
    for i in range(n * nrhs):
        xp.unsafe_store(i, x[i])
    _ = x^


def gemm_bf16_host_run(cp: MutPointer[Float32, MutUntrackedOrigin], a_address: Int, b_address: Int, op: Int, m: Int, n: Int, k: Int, form: Int) raises -> Int:
    """The bf16 product on the host. `form` (gemm/contract.mojo): the bits are b's (BF16_RIGHT), both operands'
    (BF16_BOTH) or a's (BF16_LEFT); the other operand is float32 numbers."""
    var c: List[Float32]
    if form == BF16_LEFT:
        # the profile is the float32 product of the widened operands
        var left = widen_bf16(read_u16(a_address, m * k))
        c = gemm_oracle(left, read_f32(b_address, n * k), op, m, n, k)
    elif form == BF16_BOTH:
        c = gemm_bf16_both_oracle(read_u16(a_address, m * k), read_u16(b_address, n * k), op, m, n, k)
    else:
        var b = read_u16(b_address, n * k)
        var a = read_f32(a_address, m * k)
        c = gemm_bf16_oracle(a, b, op, m, n, k)
    for i in range(m * n):
        cp[unsafe_offset=i] = c[i]
    return m * n


def gemm_int8_host_run(cp: MutPointer[Float32, MutUntrackedOrigin], qa_address: Int, ea_address: Int, qb_address: Int, eb_address: Int, m: Int, n: Int, k: Int) raises -> Int:
    """The GIL-free body of `gemm_int8_binding` (moved word for word)."""
    var qa = read_i8(qa_address, m * k)
    var ea = read_i32(ea_address, m)
    var qb = read_i8(qb_address, n * k)
    var eb = read_i32(eb_address, n)
    var c = gemm_int8_oracle(qa, ea, qb, eb, m, n, k)
    for i in range(m * n):
        cp[unsafe_offset=i] = c[i]
    return m * n


def quantize_int8_host_run(qp: MutPointer[Int8, MutUntrackedOrigin], ep: MutPointer[Int32, MutUntrackedOrigin], x_address: Int, rows: Int, cols: Int) raises -> Int:
    """The GIL-free body of `quantize_int8_binding` (moved word for word)."""
    var x = read_f32(x_address, rows * cols)
    var qr = quantize_rows_int8(x, rows, cols)
    for i in range(rows * cols):
        qp[unsafe_offset=i] = qr.q[i]
    for r in range(rows):
        ep[unsafe_offset=r] = qr.e[r]
    return rows * cols


def to_bf16_host_run(dp: MutPointer[UInt16, MutUntrackedOrigin], src_address: Int, count: Int) raises:
    """The GIL-free body of `to_bf16_binding` (moved word for word)."""
    var x = read_f32(src_address, count)
    var bits = narrow_bf16(x)
    for i in range(count):
        dp[unsafe_offset=i] = bits[i]


def from_f16_host_run(dp: MutPointer[Float32, MutUntrackedOrigin], src_address: Int, count: Int) raises:
    """The GIL-free body of `from_f16_binding` (moved word for word)."""
    var bits = read_u16(src_address, count)
    for i in range(count):
        dp[unsafe_offset=i] = f16_bits_to_f32(bits[i])


def qr_r_host_run(a: List[Float32], n_rows: Int, n_cols: Int, rp: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """The GIL-free body of `qr_r_binding` (moved word for word)."""
    var r = host_qr_r(a, n_rows, n_cols)
    for i in range(n_cols * n_cols):
        rp.unsafe_store(i, r[i])
    _ = r^


def svdvals_host_run(a: List[Float32], n_rows: Int, n_cols: Int, sp: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """The GIL-free body of `svdvals_binding` (moved word for word)."""
    var s = host_svdvals(a, n_rows, n_cols)
    for i in range(n_cols):
        sp.unsafe_store(i, s[i])
    _ = s^


def read_f32_transposed(address: Int, rows: Int, cols: Int) raises -> List[Float32]:
    """The `rows x cols` C-order float32 matrix at `address`, read as its
    transpose (`cols x rows`, C order): data movement only."""
    if rows * cols <= 0:
        return List[Float32]()
    var src = f32_ptr(address)
    var out = List[Float32](unsafe_uninit_length=rows * cols)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr()))
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def _part(t: Int) {imm src, imm dst, imm rows, imm cols, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for i in range(lo, hi):  # parallel: this task's source rows
            for j in range(cols):
                dst.unsafe_store(j * rows + i, src.unsafe_load(i * cols + j))

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)
    _ = out  # keep the list alive through the tasks above
    return out^


def svdvals_host_at_run(address: Int, n_rows: Int, n_cols: Int, wide: Bool,
                        sp: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """The GIL-free body of the host image's `svdvals_binding` (lane
    vdf-linalg2, 2026-11-24): the operand at `address` read once; `wide`:
    it is the wide `n_cols x n_rows` matrix and its transpose is read (the
    GPU image transposes on the device: decomposition/linalg_public_device.mojo
    `device_svdvals_at`). Data movement only: the same words reach
    `host_svdvals`, so the values are the same bits."""
    var a = read_f32_transposed(address, n_cols, n_rows) if wide else read_f32(address, n_rows * n_cols)
    svdvals_host_run(a, n_rows, n_cols, sp)
    _ = a^


def gemm_int15_host_run(cp: MutPointer[Float32, MutUntrackedOrigin], ah_address: Int, al_address: Int, ea_address: Int, bh_address: Int, bl_address: Int, eb_address: Int, m: Int, n: Int, k: Int) raises -> Int:
    """The GIL-free body of `gemm_int15_binding` (moved word for word)."""
    var qa = join_int15(read_i8(ah_address, m * k), read_i8(al_address, m * k))
    var ea = read_i32(ea_address, m)
    var qb = join_int15(read_i8(bh_address, n * k), read_i8(bl_address, n * k))
    var eb = read_i32(eb_address, n)
    var c = gemm_int15_oracle(qa, ea, qb, eb, m, n, k)
    for i in range(m * n):
        cp[unsafe_offset=i] = c[i]
    return m * n


def quantize_int15_host_run(hp: MutPointer[Int8, MutUntrackedOrigin], lp: MutPointer[Int8, MutUntrackedOrigin], ep: MutPointer[Int32, MutUntrackedOrigin], x_address: Int, rows: Int, cols: Int) raises -> Int:
    """The GIL-free body of `quantize_int15_binding` (moved word for word)."""
    var x = read_f32(x_address, rows * cols)
    var qr = quantize_rows_int15(x, rows, cols)
    var planes = split_int15(qr.q)
    for i in range(rows * cols):
        hp[unsafe_offset=i] = planes.hi[i]
        lp[unsafe_offset=i] = planes.lo[i]
    for r in range(rows):
        ep[unsafe_offset=r] = qr.e[r]
    return rows * cols


def dequantize_int15_host_run(yp: MutPointer[Float32, MutUntrackedOrigin], h_address: Int, l_address: Int, e_address: Int, rows: Int, cols: Int) raises -> Int:
    """The GIL-free body of `dequantize_int15_binding` (moved word for word)."""
    var q = join_int15(read_i8(h_address, rows * cols), read_i8(l_address, rows * cols))
    var e = read_i32(e_address, rows)
    var y = dequantize_rows_int15(Int15Rows(q^, e^, rows, cols))
    for i in range(rows * cols):
        yp[unsafe_offset=i] = y[i]
    return rows * cols


# cholesky_factor_host_run: deleted by lane dedup-core (2026-12-10); the one body is cholesky/host/chol_oracle.mojo
# `chol_host_factor_run`, imported above under this name (gemm/host/linalg_dispatch.mojo imports it from here).
