# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LARGE SEQUENCE PRODUCTS ON THE MATRIX UNIT (lane fx-fast-matrix-units, 2026-11-19).

The sequence executor's side of the matrix-units route of a `fast` build on NVIDIA and AMD
(gemm/fast_matrix_units.mojo: what the route is, where it is compiled, the error bound, the size rule). DEFAULT
there since 2026-11-20 (lane fx-verdicts6, A/B abf2 on the NVIDIA L40S, arm fast-matrix-units-tf32-all: the MLP
rows that run through this executor, mlp-clf and mlp-reg fit 0.96-0.97 and infer 0.85-0.95, quality equal);
the `_OFF` define of the old exact route is deleted (2026-11-25, TOMBSTONE in checks/mode_policy.mojo). Where the route constant is False (every
identical build) nothing here is compiled into a launch and `DeviceExec._launch` is unchanged.

WHAT MOVES. A plain dense GEMM launch of the executor (OP_GEMM, OP_GEMM_EPI, OP_AGK_GEMM_EPI: the forward and
dInput products of the tape and of the hand MLP) that the size rule takes runs `linalg.matmul` (TF32 operands,
FP32 accumulation) in place of the 16 x 16 tile or the packed body. An epilogue opcode then runs its follower
as its own launch, OP_GEMM_EPI_TAIL on the stored words, in FP32: the bias add and the activation are not
relaxed. This is the launch pair `HostExec` and the packed route (sequence/gemm_packed_route.mojo) already run.

WHICH ADDRESSINGS. The executor's operands are strided: A(m, k) = p0[m i3 + k i4], B(k, n) = p1[k i5 + n i6].
`linalg.matmul` takes contiguous row-major operands and has `transpose_b` only, so the route takes
    A row-major m x k      (i3 = K, i4 = 1), and
    B row-major k x n      (i5 = N, i6 = 1)   -> transpose_b False, or
    B row-major n x k      (i5 = 1, i6 = K)   -> transpose_b True.
A TRANSPOSED A (i3 = 1, i4 = M: the weight gradient X^T dY of the tape, a third of a training step's product
work) is routed since lane fx-fast-nvidia-routes (2026-11-19): `linalg.matmul` documents `transpose_a` as
unsupported, so `DeviceExec._launch` takes an m k scratch from the executor's own allocator (`_alloc`: the
idle list of an owned executor, the pool of a pooled one; an exact-count reuse after the first step),
`transpose_kernel` (data movement only) writes A row-major into it, the product is the row-major form over
it, and the scratch is returned with `free` (it is released at the executor's next sync, after the queue
that reads it has drained). Per call: one allocator take and one free (short host list scans), two launches.
NOT ROUTED (today's FP32 route kept): the accumulate form (i7 != 0), a C that is not dense
(i8 != N), the column-sum launches (i11 != 0), every product the split-K rule or the coop rule takes first
(they are tested before this rule), every product under the size rule, the host column.

COST PER CALL on the route: seven integer tests, then one launch (two with a follower); no lookup, allocation,
lock or wait.
"""
from gemm.fast_matrix_units import GEMM_FAST_MATRIX_UNITS
# The route's two size tests and two launches (MAX `linalg.matmul`) are in
# sequence/gemm_matrix_units_route_fast.mojo (fast-only): `DeviceExec._launch` imports them inside its
# `comptime if SEQ_GEMM_MATRIX_UNITS` branch, never at module level. This file keeps what every build reads.

#: The route on the sequence executor: a `fast` build on NVIDIA or AMD (one compile-time constant).
comptime SEQ_GEMM_MATRIX_UNITS = GEMM_FAST_MATRIX_UNITS

#: `seq_gemm_matrix_units_on`'s answers: keep today's route, B stored k x n, B stored n x k.
comptime SMU_NONE = 0
comptime SMU_NN = 1
comptime SMU_NT = 2
