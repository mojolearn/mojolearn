# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of the linalg low-bit owner (bindings/linalg_ops_lowbit_door.mojo):
the native provider's operation code of each linalg binding entry. Typed Mojo
only, no Python import (tools/python_free_dirs.sh). The codes are the
provider's ABI (unchanged); each `lin_call` site passes its operation's code
(lane bw2-linalg, 2026-11-20: `lin_op_code`, up to fifteen String compares
per call, is deleted)."""

comptime LIN_OP_GEMM = 0
comptime LIN_OP_GEMM_BF16 = 1
comptime LIN_OP_GEMM_INT8 = 2
comptime LIN_OP_QUANTIZE_INT8 = 3
comptime LIN_OP_DEQUANTIZE_INT8 = 4
comptime LIN_OP_GEMM_INT15 = 5
comptime LIN_OP_QUANTIZE_INT15 = 6
comptime LIN_OP_DEQUANTIZE_INT15 = 7
comptime LIN_OP_TO_BF16 = 8
comptime LIN_OP_FROM_BF16 = 9
comptime LIN_OP_FROM_F16 = 10
comptime LIN_OP_LINALG_NUMERIC_MODE = 11
comptime LIN_OP_LINALG_PROFILE_VERSION = 12
comptime LIN_OP_LOWBIT_PROFILE_VERSION = 13
comptime LIN_OP_INT15_PROFILE_VERSION = 14
# Operation 15 is retired: LIN_OP_GEMM_FUSED (the Apple fast epilogue arm, refused in every build) was deleted
# 2026-12-16 (recoverable at 83a4028f3c); the number is not reused.
# lane vdf-linalg4 (2026-11-24): the training device-array forms (gemm/linalg_dev_arrays.mojo): the address words
# are pool handles. GPU identical sets only; the host table refuses them.
comptime LIN_OP_GEMM_DEV = 16
comptime LIN_OP_TO_BF16_DEV = 17
comptime LIN_OP_FROM_BF16_DEV = 18
comptime LIN_OP_QUANTIZE_INT8_DEV = 19
comptime LIN_OP_DEQUANTIZE_INT8_DEV = 20
comptime LIN_OP_GEMM_BF16_DEV = 21
comptime LIN_OP_GEMM_INT8_DEV = 22
# lane vdf-linalg5 (2026-11-24): the fifteen-bit trio and from_f16 on training device arrays.
comptime LIN_OP_QUANTIZE_INT15_DEV = 23
comptime LIN_OP_DEQUANTIZE_INT15_DEV = 24
comptime LIN_OP_GEMM_INT15_DEV = 25
comptime LIN_OP_FROM_F16_DEV = 26
comptime LIN_OP_SVDVALS_DEV = 27
comptime LIN_OP_QR_R_DEV = 28
# lane vdf-linalg6: a device array's storage words into a fresh device array (pack_one 'float32', same-format repack).
comptime LIN_OP_COPY_DEV = 29
# The operation count the door admits (gemm/linalg_dispatch.mojo
# LINALG_NATIVE_OPERATION_COUNT).
# lane typed-core-L8 wave 4e: svdvals and qr(mode='r') on host addresses (the by-name `svdvals` / `qr_r` entries).
comptime LIN_OP_SVDVALS = 30
comptime LIN_OP_QR_R = 31
# lane typed-core-L8 wave 4f: the Cholesky estimator's CPU image entries (were the by-name `cholesky_factor`,
# `cholesky_solve`, `cholesky_profile_jitter`). Float words cross as their binary64 bit patterns in the integer span
# (the table carries no float span): exact.
comptime LIN_OP_CHOL_FACTOR = 32
comptime LIN_OP_CHOL_SOLVE = 33
comptime LIN_OP_CHOL_JITTER = 34
# lane XG-A, wave 7b (the GIL-window decision, option (a)): the two-phase form of qr(mode='r') (31) and the Cholesky
# solve (33) (gemm/host/linalg_dispatch.mojo `linalg_loaded_host_address`): LOAD with the GIL held makes the copies
# the host image's one-call body makes (the device image copies nothing: handle 0), ON_LOADED runs the rest released,
# FREE releases the handle.
comptime LIN_OP_LOAD = 35
comptime LIN_OP_ON_LOADED = 36
comptime LIN_OP_FREE = 37
# lane w530-t6 (2026-12-20): linalg.solve_triangular's substitution on host addresses, on both columns
# (cholesky/host/trsm_host.mojo `solve_triangular_host_run`, cholesky/estimator.mojo `solve_triangular_device`):
# addresses (a, b, x_out), params (n, nrhs, lower, trans, unit_diagonal); returns 0. Ops 32-33 (the Cholesky factor
# and solve) are served on the GPU columns too from this lane on (linalg.cholesky / cho_factor / cho_solve).
comptime LIN_OP_TRSM = 38
# lane w705b (2026-12-22): linalg.matmul of a stack in one call, on both columns: addresses (c, a, b), params (m, n, k,
# op, then for each axis of the broadcast its extent and the matrices a and b advance by along it: gemm/stack_axes.mojo);
# returns 0.
comptime LIN_OP_GEMM_STACK = 39
comptime LIN_OPERATION_COUNT = 40
