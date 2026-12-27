# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Implemented tail of the Mamba-2 block backward.

This module deliberately claims only the residual/output-projection seam:

    residual.out = input.x + out_proj(gnorm.out)

Given ``d_residual``, it computes the output-projection derivatives, then the
gated RMSNorm derivatives ``d_gate`` and ``d_norm_weight``. The residual
contribution to ``d_x`` is exactly ``d_residual`` and remains caller-owned;
the incomplete reference path is not silently added here. The SiLU gate is
also differentiated, producing the SSD-input and z-slice gradients. The
D-skip seam produces `d_scan`, the partial x contribution, and `dD`. No SSD
recurrence, convolution, input projection, or block-norm derivative is claimed.
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx

from checks.numerics import (
    identical_mul,
    ftz,
    identical_div,
    identical_mul_add,
    identical_rsqrt,
    identical_sigmoid,
    identical_silu,
)
from autograd.kernels.mamba2_proj import (
    PROJ2_OUT,
    PROJ2_IN,
    RED2_GNORM_W,
    RED2_NORM_W,
    RED2_D,
    mamba2_backward_ones_floats,
    mamba2_backward_proj_a_into,
    mamba2_backward_proj_a_workspace_max_floats,
    mamba2_backward_proj_b_into,
    mamba2_backward_proj_b_workspace_max_floats,
    mamba2_backward_reduce_into,
    mamba2_backward_reduce_workspace_max_floats,
)
from mamba.checks.mamba2_fixture import Mamba2Dims
from mamba.impl.modeling.modeling_mamba import mamba_scratch
# one body per operation (lane neural-blocks-3, 2026-11-22): the kernels below call these thread bodies
from autograd.kernels.mamba2_ssd_body import (
    mamba2_d_skip_backward_cell,
)
# TOMBSTONE: MOJOLEARN_IDN_MAMBA_BWD_FOLDS (unmeasured opt-in arm, EXP:2271 PENDING) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at 52ec70d943.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA_BWD_FOLDS.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: MOJOLEARN_IDN_MAMBA_BWD_FOLDS (lane/expdel2-23-neural) was False: its v2 norm backward
# (lanes, tree, mamba2_gnorm_backward_cell_kernel), the caller-owned norm_fold scratch and the launcher's fold
# parameter are removed; autograd/kernels/mamba_bwd_folds.mojo has no importer left.)


comptime M2_BWD_TPB = 128


def _grid(n: Int) -> Int:
    var g = (n + M2_BWD_TPB - 1) // M2_BWD_TPB
    if g < 1:
        return 1
    return g


def mamba2_gnorm_backward_kernel(
    d_gate: MutPointer[Float32, MutAnyOrigin],
    weight_product: MutPointer[Float32, MutAnyOrigin],
    d_gnorm: MutPointer[Float32, MutAnyOrigin],
    gate: MutPointer[Float32, MutAnyOrigin],
    sumsq: MutPointer[Float32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    width_in: Int32,
):
    mamba2_gnorm_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_gate, weight_product, d_gnorm, gate, sumsq, weight, m_in, width_in)


@always_inline
def mamba2_gnorm_backward_kernel_cell(gid_: Int,
    d_gate: MutPointer[Float32, MutAnyOrigin],
    weight_product: MutPointer[Float32, MutAnyOrigin],
    d_gnorm: MutPointer[Float32, MutAnyOrigin],
    gate: MutPointer[Float32, MutAnyOrigin],
    sumsq: MutPointer[Float32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    width_in: Int32,
):
    """Backward of S21's gated RMSNorm, one thread per token row.

    The feature reduction is serial ascending and stays in one thread. The
    weight product is materialized separately, then reduced over tokens by
    the existing ones-vector GEMM-v1 route.
    """
    var m = Int(m_in)
    var width = Int(width_in)
    var t = gid_
    if t >= m:
        return
    var rstd = ftz(
        identical_rsqrt(
            ftz(
                ftz(identical_div(sumsq.unsafe_load(t), Float32(width)))
                + Float32(0.00001)
            )
        )
    )
    var inner_dot = Float32(0.0)
    for j in range(width):
        var dinner = ftz(
            identical_mul(
                ftz(d_gnorm.unsafe_load(t * width + j)),
                ftz(weight.unsafe_load(j)),
            )
        )
        inner_dot = ftz(
            identical_mul_add(
                dinner,
                ftz(gate.unsafe_load(t * width + j)),
                inner_dot,
            )
        )
    var r2 = ftz(identical_mul(rstd, rstd))
    var scale = ftz(
        identical_div(ftz(identical_mul(r2, rstd)), Float32(width))
    )
    for j in range(width):
        var cell = t * width + j
        var dj = ftz(d_gnorm.unsafe_load(cell))
        var gj = ftz(gate.unsafe_load(cell))
        var dinner = ftz(identical_mul(dj, ftz(weight.unsafe_load(j))))
        var first = ftz(identical_mul(rstd, dinner))
        var second = ftz(
            identical_mul(ftz(identical_mul(scale, gj)), inner_dot)
        )
        d_gate.unsafe_store(cell, ftz(ftz(first) - ftz(second)))
        var normalized = ftz(identical_mul(gj, rstd))
        weight_product.unsafe_store(cell, ftz(identical_mul(dj, normalized)))


def _m2_gnorm_backward_launch(
    ctx: DeviceContext,
    mut d_gate: DeviceBuffer[DType.float32],
    mut weight_product: DeviceBuffer[DType.float32],
    mut d_gnorm: DeviceBuffer[DType.float32],
    mut gate: DeviceBuffer[DType.float32],
    mut sumsq: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    m: Int,
    width: Int,
) raises:
    """The norm backward (one serial thread per row). ASYNCHRONOUS."""
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l1_a0 = d_gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a1 = weight_product.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a2 = d_gnorm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a3 = gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a4 = sumsq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a5 = weight.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a6 = Int32(m)
        var _l1_a7 = Int32(width)
        def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5, imm _l1_a6, imm _l1_a7}:
            mamba2_gnorm_backward_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5, _l1_a6, _l1_a7)
        host_launch(_launch_1, launch_count((_grid(m), 1, 1), (M2_BWD_TPB, 1, 1)), 8 * width)  # (lane w944a: this launch and the D-skip one stated 0; one index's scalar operations from its cell's loops)
    else:
        ctx.enqueue_function[mamba2_gnorm_backward_kernel](
            d_gate.unsafe_ptr(),
            weight_product.unsafe_ptr(),
            d_gnorm.unsafe_ptr(),
            gate.unsafe_ptr(),
            sumsq.unsafe_ptr(),
            weight.unsafe_ptr(),
            Int32(m),
            Int32(width),
            grid_dim=(_grid(m), 1, 1),
            block_dim=(M2_BWD_TPB, 1, 1),
        )


def mamba2_silu_gate_backward_kernel(
    d_skip: MutPointer[Float32, MutAnyOrigin],
    d_z: MutPointer[Float32, MutAnyOrigin],
    d_gate: MutPointer[Float32, MutAnyOrigin],
    skip: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    width_in: Int32,
    dip_in: Int32,
):
    mamba2_silu_gate_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_skip, d_z, d_gate, skip, in_proj, n_in, width_in, dip_in)


@always_inline
def mamba2_silu_gate_backward_kernel_cell(gid_: Int,
    d_skip: MutPointer[Float32, MutAnyOrigin],
    d_z: MutPointer[Float32, MutAnyOrigin],
    d_gate: MutPointer[Float32, MutAnyOrigin],
    skip: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    width_in: Int32,
    dip_in: Int32,
):
    """Backward of ``gate = skip * silu(z)``; z is in_proj's first slice."""
    var n = Int(n_in)
    var width = Int(width_in)
    var dip = Int(dip_in)
    var cell = gid_
    if cell >= n:
        return
    var t = cell // width
    var j = cell % width
    var dg = ftz(d_gate.unsafe_load(cell))
    var sk = ftz(skip.unsafe_load(cell))
    var z = ftz(in_proj.unsafe_load(t * dip + j))
    d_skip.unsafe_store(cell, ftz(identical_mul(dg, identical_silu(z))))
    var sig = ftz(identical_sigmoid(z))
    var middle = ftz(
        identical_mul_add(z, ftz(Float32(1.0) - sig), Float32(1.0))
    )
    var prime = ftz(identical_mul(sig, middle))
    d_z.unsafe_store(cell, ftz(identical_mul(ftz(identical_mul(dg, sk)), prime)))


def mamba2_d_skip_backward_kernel(
    d_scan: MutPointer[Float32, MutAnyOrigin],
    d_x_from_d: MutPointer[Float32, MutAnyOrigin],
    d_d_product: MutPointer[Float32, MutAnyOrigin],
    d_skip: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    d_weight: MutPointer[Float32, MutAnyOrigin],
    cells_in: Int32,
    width_in: Int32,
    conv_width_in: Int32,
    head_dim_in: Int32,
):
    mamba2_d_skip_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_scan, d_x_from_d, d_d_product, d_skip, xbc, d_weight, cells_in, width_in, conv_width_in, head_dim_in)


@always_inline
def mamba2_d_skip_backward_kernel_cell(gid_: Int,
    d_scan: MutPointer[Float32, MutAnyOrigin],
    d_x_from_d: MutPointer[Float32, MutAnyOrigin],
    d_d_product: MutPointer[Float32, MutAnyOrigin],
    d_skip: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    d_weight: MutPointer[Float32, MutAnyOrigin],
    cells_in: Int32,
    width_in: Int32,
    conv_width_in: Int32,
    head_dim_in: Int32,
):
    """Backward of S20 ``skip = scan + D[h] * x[h,p]``.

    One thread owns a token/head and folds p ascending for the per-token dD
    product. The later token reduction is the existing GEMM-v1 route.
    """
    var th = gid_
    mamba2_d_skip_backward_cell(th, d_scan, d_x_from_d, d_d_product, d_skip, xbc, d_weight, cells_in, width_in, conv_width_in, head_dim_in)


struct Mamba2BackwardTail(Movable):
    """Caller-owned outputs for the implemented tail seam."""

    var d_gnorm: DeviceBuffer[DType.float32]  # [M, d_inner]
    var d_w_out: DeviceBuffer[DType.float32]  # [d_model, d_inner]
    var d_gate: DeviceBuffer[DType.float32]  # [M, d_inner]
    var d_gnorm_w: DeviceBuffer[DType.float32]  # [d_inner]
    var d_skip: DeviceBuffer[DType.float32]  # [M, d_inner]
    var d_z: DeviceBuffer[DType.float32]  # [M, d_inner]
    var d_scan: DeviceBuffer[DType.float32]  # [M, d_inner]
    var d_x_from_d: DeviceBuffer[DType.float32]  # [M, d_inner], partial
    var d_d_product: DeviceBuffer[DType.float32]  # [M, H]
    var d_d: DeviceBuffer[DType.float32]  # [H]
    var d_in_proj: DeviceBuffer[DType.float32]
    var d_norm: DeviceBuffer[DType.float32]
    var d_w_in: DeviceBuffer[DType.float32]
    var d_block_x: DeviceBuffer[DType.float32]
    var d_block_w: DeviceBuffer[DType.float32]
    var block_product: DeviceBuffer[DType.float32]
    var gnorm_weight_product: DeviceBuffer[DType.float32]  # [M, d_inner]
    var ones: DeviceBuffer[DType.float32]  # [M]
    var reduction_workspace: DeviceBuffer[DType.float32]
    var workspace: DeviceBuffer[DType.float32]
    #: MOJOLEARN_IDN_MAMBA_BWD_FOLDS row-dot scratch (1 float when off).

    def __init__(
        out self, ctx: DeviceContext, dims: Mamba2Dims, m: Int
    ) raises:
        var ng = m * dims.d_inner
        if ng < 1:
            ng = 1
        var nw = dims.d_model * dims.d_inner
        if nw < 1:
            nw = 1
        self.d_gnorm = mamba_scratch(ctx, ng)
        self.d_w_out = mamba_scratch(ctx, nw)
        self.d_gate = mamba_scratch(ctx, ng)
        self.d_skip = mamba_scratch(ctx, ng)
        self.d_z = mamba_scratch(ctx, ng)
        self.d_scan = mamba_scratch(ctx, ng)
        self.d_x_from_d = mamba_scratch(ctx, ng)
        var ndp = m * dims.nheads
        if ndp < 1:
            ndp = 1
        self.d_d_product = mamba_scratch(ctx, ndp)
        var nd = dims.nheads
        if nd < 1:
            nd = 1
        self.d_d = mamba_scratch(ctx, nd)
        self.d_in_proj = mamba_scratch(ctx, m*dims.d_in_proj())
        self.d_norm = mamba_scratch(ctx, m*dims.d_model)
        self.d_w_in = mamba_scratch(ctx, dims.d_in_proj()*dims.d_model)
        self.d_block_x = mamba_scratch(ctx, m*dims.d_model)
        self.d_block_w = mamba_scratch(ctx, dims.d_model)
        self.block_product = mamba_scratch(ctx, m*dims.d_model)
        var ngw = dims.d_inner
        if ngw < 1:
            ngw = 1
        self.d_gnorm_w = mamba_scratch(ctx, ngw)
        self.gnorm_weight_product = mamba_scratch(ctx, ng)
        var no = mamba2_backward_ones_floats(m)
        if no < 1:
            no = 1
        self.ones = mamba_scratch(ctx, no)
        self.ones.enqueue_fill(Float32(1.0))
        var wa = mamba2_backward_proj_a_workspace_max_floats(
            PROJ2_OUT, dims, m
        )
        var wb = mamba2_backward_proj_b_workspace_max_floats(
            PROJ2_OUT, dims, m
        )
        var ws = wa
        if wb > ws:
            ws = wb
        wa = mamba2_backward_proj_a_workspace_max_floats(PROJ2_IN, dims, m)
        if wa > ws:
            ws = wa
        wb = mamba2_backward_proj_b_workspace_max_floats(PROJ2_IN, dims, m)
        if wb > ws:
            ws = wb
        if ws < 1:
            ws = 1
        self.workspace = mamba_scratch(ctx, ws)
        var rws = mamba2_backward_reduce_workspace_max_floats(
            RED2_GNORM_W, dims, m
        )
        if rws < 1:
            rws = 1
        self.reduction_workspace = mamba_scratch(ctx, rws)


def mamba2_backward_tail_into(
    ctx: DeviceContext,
    mut out: Mamba2BackwardTail,
    mut d_residual: DeviceBuffer[DType.float32],
    mut gnorm_out: DeviceBuffer[DType.float32],
    mut w_out: DeviceBuffer[DType.float32],
    dims: Mamba2Dims,
    m: Int,
) raises:
    """Enqueue the two exact derivatives of the output projection.

    ``out_proj`` is ``OP_NT`` at ``[M, d_model, d_inner]``. These launchers
    derive both transpose routes from that forward call, so this composer
    introduces no independent shape table or floating-point order.
    """
    mamba2_backward_proj_a_into(
        ctx,
        out.d_gnorm,
        d_residual,
        w_out,
        out.workspace,
        PROJ2_OUT,
        dims,
        m,
    )
    mamba2_backward_proj_b_into(
        ctx,
        out.d_w_out,
        d_residual,
        gnorm_out,
        out.workspace,
        PROJ2_OUT,
        dims,
        m,
    )


def mamba2_backward_gnorm_into(
    ctx: DeviceContext,
    mut out: Mamba2BackwardTail,
    mut gate: DeviceBuffer[DType.float32],
    mut sumsq: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    dims: Mamba2Dims,
    m: Int,
) raises:
    """Continue the partial backward through S21 gated RMSNorm.

    Requires ``out.d_gnorm`` from ``mamba2_backward_tail_into``. Produces
    ``d_gate`` and ``d_gnorm_w``; it intentionally stops before the SiLU gate
    and SSD output join.
    """
    if m < 1:
        return
    _m2_gnorm_backward_launch(
        ctx,
        out.d_gate,
        out.gnorm_weight_product,
        out.d_gnorm,
        gate,
        sumsq,
        weight,
        m,
        dims.d_inner,
    )
    mamba2_backward_reduce_into(
        ctx,
        out.d_gnorm_w,
        out.gnorm_weight_product,
        out.ones,
        out.reduction_workspace,
        RED2_GNORM_W,
        dims,
        m,
    )


def mamba2_backward_silu_gate_into(
    ctx: DeviceContext,
    mut out: Mamba2BackwardTail,
    mut skip: DeviceBuffer[DType.float32],
    mut in_proj: DeviceBuffer[DType.float32],
    dims: Mamba2Dims,
    m: Int,
) raises:
    """Continue through S21's pre-norm SiLU gate and stop at the SSD seam."""
    var n = m * dims.d_inner
    if n < 1:
        return
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l2_a0 = out.d_skip.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a1 = out.d_z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a2 = out.d_gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a3 = skip.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a4 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a5 = Int32(n)
        var _l2_a6 = Int32(dims.d_inner)
        var _l2_a7 = Int32(dims.d_in_proj())
        def _launch_2(gid_: Int) {imm _l2_a0, imm _l2_a1, imm _l2_a2, imm _l2_a3, imm _l2_a4, imm _l2_a5, imm _l2_a6, imm _l2_a7}:
            mamba2_silu_gate_backward_kernel_cell(gid_, _l2_a0, _l2_a1, _l2_a2, _l2_a3, _l2_a4, _l2_a5, _l2_a6, _l2_a7)
        host_launch(_launch_2, launch_count((_grid(n), 1, 1), (M2_BWD_TPB, 1, 1)), 96)
    else:
        ctx.enqueue_function[mamba2_silu_gate_backward_kernel](
            out.d_skip.unsafe_ptr(),
            out.d_z.unsafe_ptr(),
            out.d_gate.unsafe_ptr(),
            skip.unsafe_ptr(),
            in_proj.unsafe_ptr(),
            Int32(n),
            Int32(dims.d_inner),
            Int32(dims.d_in_proj()),
            grid_dim=(_grid(n), 1, 1),
            block_dim=(M2_BWD_TPB, 1, 1),
        )


def mamba2_backward_d_skip_into(
    ctx: DeviceContext,
    mut out: Mamba2BackwardTail,
    mut xbc: DeviceBuffer[DType.float32],
    mut d_weight: DeviceBuffer[DType.float32],
    dims: Mamba2Dims,
    m: Int,
) raises:
    """Continue through S20 and stop at the chunked SSD scan output."""
    var cells = m * dims.nheads
    if cells < 1:
        return
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l3_a0 = out.d_scan.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a1 = out.d_x_from_d.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a2 = out.d_d_product.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a3 = out.d_skip.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a4 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a5 = d_weight.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a6 = Int32(cells)
        var _l3_a7 = Int32(dims.d_inner)
        var _l3_a8 = Int32(dims.conv_dim())
        var _l3_a9 = Int32(dims.d_inner // dims.nheads)
        def _launch_3(gid_: Int) {imm _l3_a0, imm _l3_a1, imm _l3_a2, imm _l3_a3, imm _l3_a4, imm _l3_a5, imm _l3_a6, imm _l3_a7, imm _l3_a8, imm _l3_a9}:
            mamba2_d_skip_backward_kernel_cell(gid_, _l3_a0, _l3_a1, _l3_a2, _l3_a3, _l3_a4, _l3_a5, _l3_a6, _l3_a7, _l3_a8, _l3_a9)
        host_launch(_launch_3, launch_count((_grid(cells), 1, 1), (M2_BWD_TPB, 1, 1)), 4 * (dims.d_inner // dims.nheads) + 16)
    else:
        ctx.enqueue_function[mamba2_d_skip_backward_kernel](
            out.d_scan.unsafe_ptr(),
            out.d_x_from_d.unsafe_ptr(),
            out.d_d_product.unsafe_ptr(),
            out.d_skip.unsafe_ptr(),
            xbc.unsafe_ptr(),
            d_weight.unsafe_ptr(),
            Int32(cells),
            Int32(dims.d_inner),
            Int32(dims.conv_dim()),
            Int32(dims.d_inner // dims.nheads),
            grid_dim=(_grid(cells), 1, 1),
            block_dim=(M2_BWD_TPB, 1, 1),
        )
    mamba2_backward_reduce_into(
        ctx,
        out.d_d,
        out.d_d_product,
        out.ones,
        out.reduction_workspace,
        RED2_D,
        dims,
        m,
    )


def mamba2_pack_inproj_grad_kernel(
    dst: MutPointer[Float32, MutAnyOrigin], z: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin], dt: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32, di_in: Int32, cd_in: Int32, dip_in: Int32, nh_in: Int32,
):
    mamba2_pack_inproj_grad_kernel_cell(Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x), dst, z, xbc, dt, m_in, di_in, cd_in, dip_in, nh_in)


@always_inline
def mamba2_pack_inproj_grad_kernel_cell(gid_: Int,
    dst: MutPointer[Float32, MutAnyOrigin], z: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin], dt: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32, di_in: Int32, cd_in: Int32, dip_in: Int32, nh_in: Int32,
):
    var m=Int(m_in); var di=Int(di_in); var cd=Int(cd_in); var dip=Int(dip_in); var nh=Int(nh_in)
    var i = gid_
    if i>=m*dip: return
    var r=i//dip; var c=i-r*dip
    if c<di: dst.unsafe_store(i,z.unsafe_load(r*di+c))
    elif c<di+cd: dst.unsafe_store(i,xbc.unsafe_load(r*cd+c-di))
    else: dst.unsafe_store(i,dt.unsafe_load(r*nh+c-di-cd))


def mamba2_backward_input_projection_into(
    ctx: DeviceContext, mut out: Mamba2BackwardTail,
    mut d_xbc: DeviceBuffer[DType.float32], mut d_dt: DeviceBuffer[DType.float32],
    mut norm: DeviceBuffer[DType.float32], mut weight: DeviceBuffer[DType.float32],
    dims: Mamba2Dims, m: Int,
) raises:
    var n=m*dims.d_in_proj()
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l4_a0 = out.d_in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a1 = out.d_z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a2 = d_xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a3 = d_dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a4 = Int32(m)
        var _l4_a5 = Int32(dims.d_inner)
        var _l4_a6 = Int32(dims.conv_dim())
        var _l4_a7 = Int32(dims.d_in_proj())
        var _l4_a8 = Int32(dims.nheads)
        def _launch_4(gid_: Int) {imm _l4_a0, imm _l4_a1, imm _l4_a2, imm _l4_a3, imm _l4_a4, imm _l4_a5, imm _l4_a6, imm _l4_a7, imm _l4_a8}:
            mamba2_pack_inproj_grad_kernel_cell(gid_, _l4_a0, _l4_a1, _l4_a2, _l4_a3, _l4_a4, _l4_a5, _l4_a6, _l4_a7, _l4_a8)
        host_launch(_launch_4, launch_count((_grid(n),1,1), (M2_BWD_TPB,1,1)), 8)
    else:
        ctx.enqueue_function[mamba2_pack_inproj_grad_kernel](out.d_in_proj.unsafe_ptr(),out.d_z.unsafe_ptr(),d_xbc.unsafe_ptr(),d_dt.unsafe_ptr(),Int32(m),Int32(dims.d_inner),Int32(dims.conv_dim()),Int32(dims.d_in_proj()),Int32(dims.nheads),grid_dim=(_grid(n),1,1),block_dim=(M2_BWD_TPB,1,1))
    mamba2_backward_proj_a_into(ctx,out.d_norm,out.d_in_proj,weight,out.workspace,PROJ2_IN,dims,m)
    mamba2_backward_proj_b_into(ctx,out.d_w_in,out.d_in_proj,norm,out.workspace,PROJ2_IN,dims,m)


def mamba2_residual_join_kernel(dst: MutPointer[Float32,MutAnyOrigin], b: MutPointer[Float32,MutAnyOrigin], n: Int32):
    mamba2_residual_join_kernel_cell(Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x), dst, b, n)


@always_inline
def mamba2_residual_join_kernel_cell(gid_: Int, dst: MutPointer[Float32,MutAnyOrigin], b: MutPointer[Float32,MutAnyOrigin], n: Int32):
    var i = gid_
    if i<Int(n): dst.unsafe_store(i,ftz(ftz(dst.unsafe_load(i))+ftz(b.unsafe_load(i))))


def mamba2_backward_block_norm_into(ctx: DeviceContext, mut out: Mamba2BackwardTail, mut residual: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32], mut sumsq: DeviceBuffer[DType.float32], mut weight: DeviceBuffer[DType.float32], dims: Mamba2Dims, m: Int) raises:
    _m2_gnorm_backward_launch(ctx,out.d_block_x,out.block_product,out.d_norm,x,sumsq,weight,m,dims.d_model)
    mamba2_backward_reduce_into(ctx,out.d_block_w,out.block_product,out.ones,out.reduction_workspace,RED2_NORM_W,dims,m)
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l5_a0 = out.d_block_x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a1 = residual.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a2 = Int32(m*dims.d_model)
        def _launch_5(gid_: Int) {imm _l5_a0, imm _l5_a1, imm _l5_a2}:
            mamba2_residual_join_kernel_cell(gid_, _l5_a0, _l5_a1, _l5_a2)
        host_launch(_launch_5, launch_count((_grid(m*dims.d_model),1,1), (M2_BWD_TPB,1,1)), 8)
    else:
        ctx.enqueue_function[mamba2_residual_join_kernel](out.d_block_x.unsafe_ptr(),residual.unsafe_ptr(),Int32(m*dims.d_model),grid_dim=(_grid(m*dims.d_model),1,1),block_dim=(M2_BWD_TPB,1,1))
