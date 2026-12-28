# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TWO LOW-BIT UNPACKS OF THE HOST COLUMN (lane w58-finish, 2026-12-13): `dequantize_int8_host_run` and
`from_bf16_host_run`, moved word for word out of x_decomp/linalg_host_impl.mojo, which imports them back (every
importer of that module finds them where it did). A leaf: it imports the host reads (core/hostptr.mojo) and the
low-bit oracle (gemm/host/gemm_lowbit_oracle.mojo) and nothing else, so a module that only unpacks packed weights (a
byte-LM `load_parameters` of bf16 or int8 tensors, training/byte_lm_member.mojo: once per tensor of a load) does not
compile the Cholesky, QR, SVD, GEMM and int15 host entries beside them. Direct calls of plain functions, as before;
no seam, no table."""
from core.hostptr import read_i8, read_i32, read_u16
from gemm.host.gemm_lowbit_oracle import Int8Rows, dequantize_rows_int8, widen_bf16


def dequantize_int8_host_run(yp: MutPointer[Float32, MutUntrackedOrigin], q_address: Int, e_address: Int, rows: Int, cols: Int) raises -> Int:
    """The GIL-free body of `dequantize_int8_binding` (moved word for word)."""
    var q = read_i8(q_address, rows * cols)
    var e = read_i32(e_address, rows)
    var y = dequantize_rows_int8(Int8Rows(q^, e^, rows, cols))
    for i in range(rows * cols):
        yp[unsafe_offset=i] = y[i]
    return rows * cols


def from_bf16_host_run(dp: MutPointer[Float32, MutUntrackedOrigin], src_address: Int, count: Int) raises:
    """The GIL-free body of `from_bf16_binding` (moved word for word)."""
    var bits = read_u16(src_address, count)
    var x = widen_bf16(bits)
    for i in range(count):
        dp[unsafe_offset=i] = x[i]
