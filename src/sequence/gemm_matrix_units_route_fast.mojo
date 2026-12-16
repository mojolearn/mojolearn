# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The bodies of the sequence executor's matrix-units route of `fast` on NVIDIA and AMD: the two size tests and the
two launches on MAX `linalg.matmul`. Moved unchanged out of sequence/gemm_matrix_units_route.mojo, which keeps the
route's constant and its SMU_* answers (every build reads those) and the description of the route.
`DeviceExec._launch` (sequence/exec_device.mojo) imports these four inside its
`comptime if SEQ_GEMM_MATRIX_UNITS and (...)` branch (`SEQ_GEMM_MATRIX_UNITS` is `GEMM_FAST_MATRIX_UNITS`, whose
route constant has the term `FAST_BUILD`, checks/mode_policy.mojo: False in every identical build), so an
identical build never names MAX's matmul through the sequence executor."""
from core.column_stats import CUDA_MAX_GRID_YZ, TRANSPOSE_TILE, transpose_kernel
from layout import TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from max.gpu.host import DeviceContext

from sequence.ops import Args, OP_GEMM, OP_GEMM_EPI
from autograd.ops import OP_AGK_GEMM_EPI
from gemm.fast_matrix_units import matrix_units_takes
from sequence.gemm_matrix_units_route import SEQ_GEMM_MATRIX_UNITS, SMU_NONE, SMU_NN, SMU_NT


@always_inline
def seq_gemm_matrix_units_on[OP: Int](a: Args) -> Int:
    """SMU_* for one launch of OP_GEMM, OP_GEMM_EPI or OP_AGK_GEMM_EPI (i0 = M, i1 = N, i2 = K): the plain
    dense form with a row-major A, a B in one of the two row-major addressings, and the size rule.
    `DeviceExec._launch` asks after its split-K and coop tests."""
    comptime assert OP == OP_GEMM or OP == OP_GEMM_EPI or OP == OP_AGK_GEMM_EPI, "seq_gemm_matrix_units_on: a GEMM opcode"
    comptime if not SEQ_GEMM_MATRIX_UNITS:
        return SMU_NONE
    if a.i7 != 0 or a.i8 != a.i1 or a.i11 != 0:
        return SMU_NONE
    if a.i3 != a.i2 or a.i4 != 1:
        return SMU_NONE
    if not matrix_units_takes(a.i0, a.i1, a.i2):
        return SMU_NONE
    if a.i5 == a.i1 and a.i6 == 1:
        return SMU_NN
    if a.i5 == 1 and a.i6 == a.i2:
        # lane max-kernels-ab (MAX matmul for every fast product, no size rule): at N == 1 the n x k B is the
        # same contiguous k-vector as a k x 1 B, and `transpose_b=True` at n == 1 leaves rows of C unwritten
        # (gemm/checks/gemm_identical.mojo `_fast_vendor_gemm`), so the NN form takes it.
        return SMU_NN if a.i1 == 1 else SMU_NT
    return SMU_NONE


def seq_gemm_matrix_units_launch(ctx: DeviceContext, a: Args, form: Int) raises:
    """The product of a GEMM launch `seq_gemm_matrix_units_on` selected (form = SMU_NN or SMU_NT), queued on
    `linalg.matmul`: C = p2 (m x n, dense), A = p0 (m x k), B = p1 (k x n, or n x k for SMU_NT). One
    asynchronous launch, no workspace, no wait; the pointers are the executor's own (live to its sync). The
    epilogue, if any, is the caller's next launch."""
    comptime if SEQ_GEMM_MATRIX_UNITS:
        var pc = a.p2.unsafe_origin_cast[MutAnyOrigin]()
        var pa = a.p0.unsafe_origin_cast[MutAnyOrigin]()
        var pb = a.p1.unsafe_origin_cast[MutAnyOrigin]()
        var tc = TileTensor(ptr=pc, layout=row_major(a.i0, a.i1))
        var ta = TileTensor(ptr=pa, layout=row_major(a.i0, a.i2))
        if form == SMU_NT:
            var tbt = TileTensor(ptr=pb, layout=row_major(a.i1, a.i2))
            matmul[transpose_b=True, target="gpu"](tc, ta, tbt, ctx)
            return
        var tb = TileTensor(ptr=pb, layout=row_major(a.i2, a.i1))
        matmul[transpose_b=False, target="gpu"](tc, ta, tb, ctx)


@always_inline
def seq_gemm_matrix_units_ta_on[OP: Int](a: Args) -> Int:
    """SMU_* for a launch whose A is stored transposed (k x m row-major: i3 = 1, i4 = M), else SMU_NONE. The
    same plain dense form, B addressings and size rule as `seq_gemm_matrix_units_on`, which is asked first (a
    row-major A never reaches this test as a transposed one: K >= 32 under the rule, so i3 = 1 is not i3 = K)."""
    comptime assert OP == OP_GEMM or OP == OP_GEMM_EPI or OP == OP_AGK_GEMM_EPI, "seq_gemm_matrix_units_ta_on: a GEMM opcode"
    comptime if not SEQ_GEMM_MATRIX_UNITS:
        return SMU_NONE
    if a.i7 != 0 or a.i8 != a.i1 or a.i11 != 0:
        return SMU_NONE
    if a.i3 != 1 or a.i4 != a.i0:
        return SMU_NONE
    if not matrix_units_takes(a.i0, a.i1, a.i2):
        return SMU_NONE
    if a.i5 == a.i1 and a.i6 == 1:
        return SMU_NN
    if a.i5 == 1 and a.i6 == a.i2:
        # N == 1: the NN form (see `seq_gemm_matrix_units_on`)
        return SMU_NN if a.i1 == 1 else SMU_NT
    return SMU_NONE


def seq_gemm_matrix_units_ta_launch(
    ctx: DeviceContext, a: Args, form: Int, scratch: MutPointer[Float32, MutAnyOrigin]
) raises:
    """The product of a launch `seq_gemm_matrix_units_ta_on` selected: `scratch[m x k] = p0[k x m]^T`
    (`transpose_kernel`, the launch of core/gemm.mojo::gemm_tn_via_transpose), then C = scratch . B on
    `linalg.matmul`. Two asynchronous launches, no wait; `scratch` holds m k floats and stays live to the
    executor's next sync (the caller frees it through the executor, which retires it until then)."""
    comptime if SEQ_GEMM_MATRIX_UNITS:
        var m = a.i0
        var k = a.i2
        var pa = a.p0.unsafe_origin_cast[MutAnyOrigin]()
        var ps = scratch
        ctx.enqueue_function[transpose_kernel](
            ps,
            pa,
            Int32(k),
            Int32(m),
            grid_dim=(
                (m + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                min((k + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, CUDA_MAX_GRID_YZ),
                1,
            ),
            block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
        )
        var pc = a.p2.unsafe_origin_cast[MutAnyOrigin]()
        var pb = a.p1.unsafe_origin_cast[MutAnyOrigin]()
        var tc = TileTensor(ptr=pc, layout=row_major(m, a.i1))
        var ta = TileTensor(ptr=ps, layout=row_major(m, k))
        if form == SMU_NT:
            var tbt = TileTensor(ptr=pb, layout=row_major(a.i1, k))
            matmul[transpose_b=True, target="gpu"](tc, ta, tbt, ctx)
            return
        var tb = TileTensor(ptr=pb, layout=row_major(k, a.i1))
        matmul[transpose_b=False, target="gpu"](tc, ta, tb, ctx)
