# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""First executable slice of the pinned Mamba-2 SSD backward.

This module implements the S18 direct pass-state contraction and the reverse
inter-chunk state recurrence from DEVIATION 1342. It consumes the output
gradient plus an optional final-state
gradient, and emits gradients of incoming states and chunk increments along
with per-cell scale products for DEVIATION 1345's later P*N contraction.

No intra-chunk, B/C, A/dt, or projection gradient is claimed here.
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.sys.compile import is_defined
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch) term deleted 2026-11-15 by lane/expdel2-23-neural (non-owner, owner expdel2-37-series); code recoverable at 62f98b1ca0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-23-neural.patch; record in docs/TOMBSTONES.md.
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from mamba.impl.modules.afn_defines import IDN_M2_SSD_TILES

from checks.numerics import (
    identical_mul,
    ftz,
    identical_exp,
    identical_mul_add,
    identical_sigmoid,
    identical_softplus,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from gemm.neural_dispatch import (
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NN
from mamba.checks.mamba2_fixture import M2_D_STATE, M2_HEADDIM
from mamba.impl.modeling.modeling_mamba import mamba_scratch
# one body per operation (lane neural-blocks-3, 2026-11-22): the kernels below call these thread bodies
from autograd.kernels.mamba2_ssd_body import (
    mamba2_cstate_ddecay_cell,
    mamba2_s18_direct_dpass_cell,
    mamba2_s18_dc_ddacs_cell,
    mamba2_cb_backward_cell,
    mamba2_decay_to_dacs_cell,
    mamba2_postconv_merge_cell,
    mamba2_cstate_dxd_db_cell,
    mamba2_seg_backward_cell,
    mamba2_ydiag_matrix_backward_cell,
    mamba2_reverse_cumsum_cell,
    mamba2_ydiag_xd_backward_cell,
    m2_fold_rows_partial_cell,
    m2_fold_tiles_cell,
    mamba2_da_cell_body,
    mamba2_merge_dacs_cell,
    mamba2_scale_to_dacs_cell,
    mamba2_reverse_chunk_state_cell,
    m2_fma_step,
    m2_product,
    m2_fold2,
    IDN_M2_BWD_CELL,
    IDN_M2_BWD_FOLD_TILED,
    M2_BWD_FOLD_ROWS,
    m2_fold_rows_per_tile,
    m2_fold_tiles,
    m2_exp_step,
    m2_sum,
)


# TOMBSTONE: MOJOLEARN_IDN_M2_GRAD_FOLD (unmeasured opt-in arms 1 and 2) uses deleted 2026-11-15 by lane/expdel2-23-neural (non-owner, the read is mamba/impl/ops/neural_gradient_profile.mojo); code recoverable at d788d4c3f4.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M2_GRAD_FOLD.expdel2-23-neural.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_M2_GRAD_FOLD (unmeasured opt-in arms 1 (NN39 tile tree) and 2 (NI44 128-row leaves) of the Mamba-2 gradient fold) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 92dbaa2ecb.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M2_GRAD_FOLD.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: mamba/impl/ops/neural_gradient_profile.mojo deleted: IDN_M2_GRAD_FOLD_ARM, NN39_M2_GRAD_TREE and nn39_gradient_tree had no importer.)

comptime M2_SSD_BWD_TPB = 128

# ---------------------------------------------------------------------------
# lane nr-mamba (2026-10-04), roadmap B6. IDENTICAL only; every column
# (NVIDIA, AMD, Apple and the host column) runs this same source.
#
# IDN_M2_BWD_CELL (IDENTICAL; FAST keeps main's kernels): the conv backward's per-cell
# parts (d_conv, d_in) and the S9/S10 per-cell parts (d_dt, d_dtraw) run one
# thread per cell, where main ran one thread per channel (conv, over B x L)
# or per head (nh threads in all, over B x T). Each cell is the same chain,
# so they keep their bits. The weight-gradient folds (conv_w, conv_b, A /
# A_log, dt_bias) run as row-tile partials then a fold over the tiles.
#
# IDN_M2_BWD_FOLD_TILED (default ON with IDN_M2_BWD_CELL; `-D
# MOJOLEARN_IDN_M2_BWD_FOLD_TILED_OFF` keeps one tile of all rows, which is
# main's serial chain and main's bits): each fold is M2_BWD_FOLD_ROWS rows
# per tile, ascending inside the tile from +0 (main's chain on that range),
# then the tiles ascending, seeded with tile 0 (never +0 + tile 0, which
# would turn a -0 tile into +0). BITS CHANGE for d_conv_w, d_conv_b, d_A,
# d_A_log and d_dt_bias only: they are terminal weight gradients, nothing
# upstream reads them (the optimizer state follows them). The tile height
# is a constant, not a shape rule.
# ---------------------------------------------------------------------------
# TOMBSTONE: MOJOLEARN_IDN_M2_BWD_CELL_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at a6c819032b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M2_BWD_CELL_OFF.patch; record in docs/TOMBSTONES.md.
# IDN_M2_BWD_CELL, IDN_M2_BWD_FOLD_TILED, M2_BWD_FOLD_ROWS, m2_fold_rows_per_tile and m2_fold_tiles moved to
# autograd/kernels/mamba2_ssd_body.mojo (2026-11-22: the generic SSD op reads them too); imported above.


# THE HOST LAUNCHES' WORK (lane w944a, 2026-12-26). A launch whose kernel holds a loop stated 0 (unknown) to
# core/host_column.mojo `host_launch`, so every such launch of more than one index forked the pool, however small.
# Each now states one index's scalar operations, read from the loops of its cell (mamba2_ssd_body.mojo): about four a
# term of a chain (two loads, a multiply-add, a flush), forty where a term takes an exponential. A thread count only.
def _grid(n: Int) -> Int:
    var g = (n + M2_SSD_BWD_TPB - 1) // M2_SSD_BWD_TPB
    if g < 1:
        return 1
    return g


struct Mamba2SSDBackwardState(Movable):
    """Outputs of the reverse inter-chunk recurrence."""

    var direct_d_pass: DeviceBuffer[DType.float32]  # [B,C,H,P,N], S18 only
    var d_c_yoff: DeviceBuffer[DType.float32]  # [B,T,N], S18 only
    var d_dacs_yoff: DeviceBuffer[DType.float32]  # [B,H,C,Q], S18 only
    var d_pass: DeviceBuffer[DType.float32]  # [B,C,H,P,N], S17 + S18
    var d_cstate: DeviceBuffer[DType.float32]  # [B,C,H,P,N]
    var d_scale_product: DeviceBuffer[DType.float32]  # [B,C,H,P,N]
    var d_initial: DeviceBuffer[DType.float32]  # [B,H,P,N]
    var d_decay_cstate: DeviceBuffer[DType.float32]  # [B,H,C,Q]

    def __init__(
        out self, ctx: DeviceContext, b: Int, nc: Int, nh: Int
    ) raises:
        var state_cells = b * nc * nh * M2_HEADDIM * M2_D_STATE
        if state_cells < 1:
            state_cells = 1
        var boundary_cells = b * nh * M2_HEADDIM * M2_D_STATE
        if boundary_cells < 1:
            boundary_cells = 1
        self.direct_d_pass = mamba_scratch(ctx, state_cells)
        # T is not known to this state constructor; these are sized by the
        # enclosing chunk extent. The poison gate (DEVIATION 2712) ran with
        # these unfilled under NaN and carried the canonical hashes: every
        # row a kernel reads is written first, so scratch like the rest.
        self.d_c_yoff = mamba_scratch(ctx,
            b * nc * 256 * M2_D_STATE
        )
        self.d_dacs_yoff = mamba_scratch(ctx,
            b * nh * nc * 256
        )
        self.d_pass = mamba_scratch(ctx, state_cells)
        self.d_cstate = mamba_scratch(ctx, state_cells)
        self.d_scale_product = mamba_scratch(ctx,
            state_cells
        )
        self.d_initial = mamba_scratch(ctx, boundary_cells)
        self.d_decay_cstate = mamba_scratch(ctx,
            b * nh * nc * 256
        )


def mamba2_cstate_ddecay_kernel(
    d_decay: MutPointer[Float32, MutAnyOrigin],
    d_cstate: MutPointer[Float32, MutAnyOrigin],
    xd: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32,
    cd_in: Int32, nc_in: Int32, q_in: Int32,
):
    mamba2_cstate_ddecay_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_decay, d_cstate, xd, xbc, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


@always_inline
def mamba2_cstate_ddecay_kernel_cell(gid_: Int,
    d_decay: MutPointer[Float32, MutAnyOrigin],
    d_cstate: MutPointer[Float32, MutAnyOrigin],
    xd: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32,
    cd_in: Int32, nc_in: Int32, q_in: Int32,
):
    """Cstate's decay adjoint; one owner contracts p-major then n."""
    var cell = gid_
    mamba2_cstate_ddecay_cell(cell, d_decay, d_cstate, xd, xbc, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


def mamba2_cstate_ddecay_into(
    ctx: DeviceContext, mut output: Mamba2SSDBackwardState,
    mut xd: DeviceBuffer[DType.float32], mut xbc: DeviceBuffer[DType.float32],
    b: Int, t: Int, nh: Int, di: Int, cd: Int, nc: Int, qv: Int,
) raises:
    var cells = b * nh * nc * qv
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l1_a0 = output.d_decay_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a1 = output.d_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a2 = xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a3 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a4 = Int32(b)
        var _l1_a5 = Int32(t)
        var _l1_a6 = Int32(nh)
        var _l1_a7 = Int32(di)
        var _l1_a8 = Int32(cd)
        var _l1_a9 = Int32(nc)
        var _l1_a10 = Int32(qv)
        def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5, imm _l1_a6, imm _l1_a7, imm _l1_a8, imm _l1_a9, imm _l1_a10}:
            mamba2_cstate_ddecay_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5, _l1_a6, _l1_a7, _l1_a8, _l1_a9, _l1_a10)
        host_launch(_launch_1, launch_count((_grid(cells), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * M2_HEADDIM * M2_D_STATE)
    else:
        ctx.enqueue_function[mamba2_cstate_ddecay_kernel](
            output.d_decay_cstate.unsafe_ptr(), output.d_cstate.unsafe_ptr(),
            xd.unsafe_ptr(), xbc.unsafe_ptr(), Int32(b), Int32(t), Int32(nh),
            Int32(di), Int32(cd), Int32(nc), Int32(qv),
            grid_dim=(_grid(cells), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )


def mamba2_s18_direct_dpass_kernel(
    direct_d_pass: MutPointer[Float32, MutAnyOrigin],
    d_yoff: MutPointer[Float32, MutAnyOrigin],  # [B,T,H,P]
    xbc: MutPointer[Float32, MutAnyOrigin],  # [B,T,CD]
    dacs: MutPointer[Float32, MutAnyOrigin],  # [B,H,C,Q]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    mamba2_s18_direct_dpass_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), direct_d_pass, d_yoff, xbc, dacs, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


@always_inline
def mamba2_s18_direct_dpass_kernel_cell(gid_: Int,
    direct_d_pass: MutPointer[Float32, MutAnyOrigin],
    d_yoff: MutPointer[Float32, MutAnyOrigin],  # [B,T,H,P]
    xbc: MutPointer[Float32, MutAnyOrigin],  # [B,T,CD]
    dacs: MutPointer[Float32, MutAnyOrigin],  # [B,H,C,Q]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    """S18: contract d_yoff * exp(dacs) with C into direct d_pass.

    One thread owns one `(b,c,h,p,n)` output.  The Q contraction retains the
    forward contract's ascending 128-cell leaves and two-leaf balanced fold;
    rows beyond T are structural zeroes and are never read.
    """
    var cell = gid_
    mamba2_s18_direct_dpass_cell(cell, direct_d_pass, d_yoff, xbc, dacs, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


def mamba2_s18_dc_ddacs_kernel(
    d_c: MutPointer[Float32, MutAnyOrigin],
    d_dacs: MutPointer[Float32, MutAnyOrigin],
    d_yoff: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    pass_states: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    mamba2_s18_dc_ddacs_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_c, d_dacs, d_yoff, xbc, pass_states, dacs, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


@always_inline
def mamba2_s18_dc_ddacs_kernel_cell(gid_: Int,
    d_c: MutPointer[Float32, MutAnyOrigin],
    d_dacs: MutPointer[Float32, MutAnyOrigin],
    d_yoff: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    pass_states: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    """S18 dC and the yoff contribution to d_dacs, without atomics."""
    var cell = gid_
    mamba2_s18_dc_ddacs_cell(cell, d_c, d_dacs, d_yoff, xbc, pass_states, dacs, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


def mamba2_cb_backward_kernel(
    d_b: MutPointer[Float32, MutAnyOrigin],
    d_c: MutPointer[Float32, MutAnyOrigin],
    d_cb: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, di_in: Int32, cd_in: Int32,
    nc_in: Int32, q_in: Int32,
):
    mamba2_cb_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_b, d_c, d_cb, xbc, b_in, t_in, di_in, cd_in, nc_in, q_in)


@always_inline
def mamba2_cb_backward_kernel_cell(gid_: Int,
    d_b: MutPointer[Float32, MutAnyOrigin],
    d_c: MutPointer[Float32, MutAnyOrigin],
    d_cb: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, di_in: Int32, cd_in: Int32,
    nc_in: Int32, q_in: Int32,
):
    var cell = gid_
    mamba2_cb_backward_cell(cell, d_b, d_c, d_cb, xbc, b_in, t_in, di_in, cd_in, nc_in, q_in)


def mamba2_s18_direct_dpass_into(
    ctx: DeviceContext,
    mut output: Mamba2SSDBackwardState,
    mut d_yoff: DeviceBuffer[DType.float32],
    mut xbc: DeviceBuffer[DType.float32],
    mut pass_states: DeviceBuffer[DType.float32],
    mut dacs: DeviceBuffer[DType.float32],
    b: Int,
    t_work: Int,
    nh: Int,
    di: Int,
    cd: Int,
    nc: Int,
    qv: Int,
) raises:
    var cells = b * nc * nh * M2_HEADDIM * M2_D_STATE
    if cells < 1:
        return
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l2_a0 = output.direct_d_pass.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a1 = d_yoff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a2 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a3 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a4 = Int32(b)
        var _l2_a5 = Int32(t_work)
        var _l2_a6 = Int32(nh)
        var _l2_a7 = Int32(di)
        var _l2_a8 = Int32(cd)
        var _l2_a9 = Int32(nc)
        var _l2_a10 = Int32(qv)
        def _launch_2(gid_: Int) {imm _l2_a0, imm _l2_a1, imm _l2_a2, imm _l2_a3, imm _l2_a4, imm _l2_a5, imm _l2_a6, imm _l2_a7, imm _l2_a8, imm _l2_a9, imm _l2_a10}:
            mamba2_s18_direct_dpass_kernel_cell(gid_, _l2_a0, _l2_a1, _l2_a2, _l2_a3, _l2_a4, _l2_a5, _l2_a6, _l2_a7, _l2_a8, _l2_a9, _l2_a10)
        host_launch(_launch_2, launch_count((_grid(cells), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 40 * qv)
    else:
        ctx.enqueue_function[mamba2_s18_direct_dpass_kernel](
            output.direct_d_pass.unsafe_ptr(), d_yoff.unsafe_ptr(), xbc.unsafe_ptr(),
            dacs.unsafe_ptr(), Int32(b), Int32(t_work), Int32(nh), Int32(di),
            Int32(cd), Int32(nc), Int32(qv),
            grid_dim=(_grid(cells), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    var extra_cells = b * nh * nc * qv
    var dc_cells = b * t_work * M2_D_STATE
    if dc_cells > extra_cells:
        extra_cells = dc_cells
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l3_a0 = output.d_c_yoff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a1 = output.d_dacs_yoff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a2 = d_yoff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a3 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a4 = pass_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a5 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a6 = Int32(b)
        var _l3_a7 = Int32(t_work)
        var _l3_a8 = Int32(nh)
        var _l3_a9 = Int32(di)
        var _l3_a10 = Int32(cd)
        var _l3_a11 = Int32(nc)
        var _l3_a12 = Int32(qv)
        def _launch_3(gid_: Int) {imm _l3_a0, imm _l3_a1, imm _l3_a2, imm _l3_a3, imm _l3_a4, imm _l3_a5, imm _l3_a6, imm _l3_a7, imm _l3_a8, imm _l3_a9, imm _l3_a10, imm _l3_a11, imm _l3_a12}:
            mamba2_s18_dc_ddacs_kernel_cell(gid_, _l3_a0, _l3_a1, _l3_a2, _l3_a3, _l3_a4, _l3_a5, _l3_a6, _l3_a7, _l3_a8, _l3_a9, _l3_a10, _l3_a11, _l3_a12)
        host_launch(_launch_3, launch_count((_grid(extra_cells), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * M2_HEADDIM * (nh + M2_D_STATE) + 64)
    else:
        ctx.enqueue_function[mamba2_s18_dc_ddacs_kernel](
            output.d_c_yoff.unsafe_ptr(), output.d_dacs_yoff.unsafe_ptr(),
            d_yoff.unsafe_ptr(), xbc.unsafe_ptr(), pass_states.unsafe_ptr(),
            dacs.unsafe_ptr(), Int32(b), Int32(t_work), Int32(nh), Int32(di),
            Int32(cd), Int32(nc), Int32(qv), grid_dim=(_grid(extra_cells), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )


struct Mamba2SSDScaleReduction(Movable):
    """Storage for DEVIATION 1345's certified P*N contraction."""

    var d_scale: DeviceBuffer[DType.float32]  # [B,C,H]
    var ones_pn: DeviceBuffer[DType.float32]  # [P*N]
    var workspace: DeviceBuffer[DType.float32]
    var d_dacs_state: DeviceBuffer[DType.float32]  # [B,H,C,Q]
    var d_dacs_total: DeviceBuffer[DType.float32]  # S18 yoff + S17 state
    var d_dacs_decay: DeviceBuffer[DType.float32]  # S15 cstate decay

    def __init__(
        out self, ctx: DeviceContext, b: Int, nc: Int, nh: Int, qv: Int
    ) raises:
        var rows = b * nc * nh
        if rows < 1:
            rows = 1
        var pn = M2_HEADDIM * M2_D_STATE
        self.d_scale = mamba_scratch(ctx, rows)
        self.ones_pn = mamba_scratch(ctx, pn)
        self.ones_pn.enqueue_fill(Float32(1.0))
        var ws = identical_gemm_workspace_max_floats(rows, 1, pn)
        self.workspace = mamba_scratch(ctx, ws)
        self.d_dacs_state = mamba_scratch(ctx,
            rows * qv
        )
        self.d_dacs_state.enqueue_fill(Float32(0.0))
        self.d_dacs_total = mamba_scratch(ctx, rows * qv)
        self.d_dacs_decay = mamba_scratch(ctx, rows * qv)


def mamba2_decay_to_dacs_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    d_decay: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32,
    q_in: Int32,
):
    mamba2_decay_to_dacs_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), dst, d_decay, decay, rows_in, q_in)


@always_inline
def mamba2_decay_to_dacs_kernel_cell(gid_: Int,
    dst: MutPointer[Float32, MutAnyOrigin],
    d_decay: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32,
    q_in: Int32,
):
    """Reverse exp(dacs[last]-dacs[i]); last-minus-last cancels."""
    var row = gid_
    mamba2_decay_to_dacs_cell(row, dst, d_decay, decay, rows_in, q_in)


struct Mamba2SSDDiscretizeBackward(Movable):
    var d_da: DeviceBuffer[DType.float32]  # [B,T,H]
    var d_a: DeviceBuffer[DType.float32]  # [H]
    var d_a_log: DeviceBuffer[DType.float32]  # [H]
    var d_dt: DeviceBuffer[DType.float32]  # [B,T,H], S10 contribution
    var d_dtraw: DeviceBuffer[DType.float32]  # [B,T,H], current partial
    var d_dt_bias: DeviceBuffer[DType.float32]  # [H], current partial
    var d_xd_ydiag: DeviceBuffer[DType.float32]  # [B,T,H,P]
    var d_x_from_xd: DeviceBuffer[DType.float32]  # [B,T,H,P]
    var d_dt_from_xd: DeviceBuffer[DType.float32]  # [B,T,H]
    var d_dt_merged: DeviceBuffer[DType.float32]  # current partial sum
    var d_cb_ydiag: DeviceBuffer[DType.float32]  # [B,C,Q,Q]
    var d_seg_ydiag: DeviceBuffer[DType.float32]  # [B,C,H,Q,Q]
    var d_b_cb: DeviceBuffer[DType.float32]  # [B,T,N]
    var d_c_cb: DeviceBuffer[DType.float32]  # [B,T,N]
    var d_xd_cstate: DeviceBuffer[DType.float32]  # [B,T,H,P]
    var d_xd_total: DeviceBuffer[DType.float32]
    var d_b_cstate: DeviceBuffer[DType.float32]  # [B,T,N]
    var d_b_total: DeviceBuffer[DType.float32]  # cb + cstate
    var d_c_total: DeviceBuffer[DType.float32]  # yoff + cb
    var d_x_total: DeviceBuffer[DType.float32]  # D skip + xd
    var d_da_seg: DeviceBuffer[DType.float32]  # [B,T,H]
    var d_da_total: DeviceBuffer[DType.float32]  # S11 + segment
    var fold_part: DeviceBuffer[DType.float32]  # [tiles(B*T), H], B6 folds

    def __init__(out self, ctx: DeviceContext, b: Int, t: Int, nh: Int) raises:
        self.d_da = mamba_scratch(ctx, b * t * nh)
        self.d_a = mamba_scratch(ctx, nh)
        self.d_a_log = mamba_scratch(ctx, nh)
        self.d_dt = mamba_scratch(ctx, b * t * nh)
        self.d_dtraw = mamba_scratch(ctx, b * t * nh)
        self.d_dt_bias = mamba_scratch(ctx, nh)
        self.d_xd_ydiag = mamba_scratch(ctx,
            b * t * nh * M2_HEADDIM
        )
        self.d_x_from_xd = mamba_scratch(ctx,
            b * t * nh * M2_HEADDIM
        )
        self.d_dt_from_xd = mamba_scratch(ctx, b * t * nh)
        self.d_dt_merged = mamba_scratch(ctx, b * t * nh)
        var nc = (t + 255) // 256
        self.d_cb_ydiag = mamba_scratch(ctx,
            b * nc * 256 * 256
        )
        self.d_seg_ydiag = mamba_scratch(ctx,
            b * nc * nh * 256 * 256
        )
        self.d_b_cb = mamba_scratch(ctx, b * t * M2_D_STATE)
        self.d_c_cb = mamba_scratch(ctx, b * t * M2_D_STATE)
        self.d_xd_cstate = mamba_scratch(ctx, b*t*nh*M2_HEADDIM)
        self.d_xd_total = mamba_scratch(ctx, b*t*nh*M2_HEADDIM)
        self.d_b_cstate = mamba_scratch(ctx, b*t*M2_D_STATE)
        self.d_b_total = mamba_scratch(ctx, b*t*M2_D_STATE)
        self.d_c_total = mamba_scratch(ctx, b*t*M2_D_STATE)
        self.d_x_total = mamba_scratch(ctx, b*t*nh*M2_HEADDIM)
        self.d_da_seg = mamba_scratch(ctx, b * t * nh)
        self.d_da_total = mamba_scratch(ctx, b * t * nh)
        var fold_cells = 1
        comptime if IDN_M2_BWD_CELL:
            fold_cells = m2_fold_tiles(b * t) * nh
        self.fold_part = mamba_scratch(ctx, fold_cells)


struct Mamba2ConvBackward(Movable):
    var d_conv: DeviceBuffer[DType.float32]
    var d_in_xbc: DeviceBuffer[DType.float32]
    var d_w: DeviceBuffer[DType.float32]
    var d_b: DeviceBuffer[DType.float32]
    var fold_part: DeviceBuffer[DType.float32]  # [tiles(B*L), CD*4 + CD]

    def __init__(out self, ctx: DeviceContext, b: Int, l: Int, cd: Int) raises:
        self.d_conv = mamba_scratch(ctx, b*l*cd)
        self.d_in_xbc = mamba_scratch(ctx, b*l*cd)
        self.d_w = mamba_scratch(ctx, cd*4)
        self.d_b = mamba_scratch(ctx, cd)
        var fold_cells = 1
        comptime if IDN_M2_BWD_CELL:
            fold_cells = m2_fold_tiles(b * l) * cd * 5
        self.fold_part = mamba_scratch(ctx, fold_cells)


def mamba2_conv_backward_kernel(
    d_conv: MutPointer[Float32, MutAnyOrigin], d_in: MutPointer[Float32, MutAnyOrigin],
    d_w: MutPointer[Float32, MutAnyOrigin], d_b: MutPointer[Float32, MutAnyOrigin],
    dx: MutPointer[Float32, MutAnyOrigin], dbv: MutPointer[Float32, MutAnyOrigin],
    dcv: MutPointer[Float32, MutAnyOrigin], conv: MutPointer[Float32, MutAnyOrigin],
    inp: MutPointer[Float32, MutAnyOrigin], w: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, di_in: Int32, cd_in: Int32, dip_in: Int32,
):
    mamba2_conv_backward_kernel_cell(Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x), d_conv, d_in, d_w, d_b, dx, dbv, dcv, conv, inp, w, b_in, l_in, di_in, cd_in, dip_in)


@always_inline
def mamba2_conv_backward_kernel_cell(gid_: Int,
    d_conv: MutPointer[Float32, MutAnyOrigin], d_in: MutPointer[Float32, MutAnyOrigin],
    d_w: MutPointer[Float32, MutAnyOrigin], d_b: MutPointer[Float32, MutAnyOrigin],
    dx: MutPointer[Float32, MutAnyOrigin], dbv: MutPointer[Float32, MutAnyOrigin],
    dcv: MutPointer[Float32, MutAnyOrigin], conv: MutPointer[Float32, MutAnyOrigin],
    inp: MutPointer[Float32, MutAnyOrigin], w: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, di_in: Int32, cd_in: Int32, dip_in: Int32,
):
    var b=Int(b_in); var l=Int(l_in); var di=Int(di_in); var cd=Int(cd_in); var dip=Int(dip_in)
    var d = gid_
    if d>=cd: return
    var bias=Float32(0.0)
    var gw0=Float32(0.0); var gw1=Float32(0.0); var gw2=Float32(0.0); var gw3=Float32(0.0)
    for bb in range(b):
        for t in range(l):
            var up: Float32
            if d<di: up=ftz(dx.unsafe_load((bb*l+t)*di+d))
            elif d<di+M2_D_STATE: up=ftz(dbv.unsafe_load((bb*l+t)*M2_D_STATE+d-di))
            else: up=ftz(dcv.unsafe_load((bb*l+t)*M2_D_STATE+d-di-M2_D_STATE))
            var cv=ftz(conv.unsafe_load((bb*l+t)*cd+d)); var sig=ftz(identical_sigmoid(cv))
            var deriv=ftz(sig+ftz(identical_mul(cv,ftz(identical_mul(sig,ftz(1.0-sig))))))
            var g=ftz(identical_mul(up,deriv)); d_conv.unsafe_store((bb*l+t)*cd+d,g)
            bias=ftz(bias+g)
            for k in range(4):
                var p=t-3+k
                if p>=0:
                    var xv=ftz(inp.unsafe_load((bb*l+p)*dip+di+d))
                    if k==0: gw0=ftz(identical_mul_add(g,xv,gw0))
                    elif k==1: gw1=ftz(identical_mul_add(g,xv,gw1))
                    elif k==2: gw2=ftz(identical_mul_add(g,xv,gw2))
                    else: gw3=ftz(identical_mul_add(g,xv,gw3))
        for t in range(l):
            var gi=Float32(0.0)
            for lag in range(4):
                var ot=t+lag
                if ot<l:
                    gi=ftz(identical_mul_add(ftz(d_conv.unsafe_load((bb*l+ot)*cd+d)),ftz(w.unsafe_load(d*4+3-lag)),gi))
            d_in.unsafe_store((bb*l+t)*cd+d,gi)
    d_w.unsafe_store(d*4,gw0); d_w.unsafe_store(d*4+1,gw1)
    d_w.unsafe_store(d*4+2,gw2); d_w.unsafe_store(d*4+3,gw3); d_b.unsafe_store(d,bias)


def mamba2_conv_backward_prefill_into(
    ctx: DeviceContext, mut output: Mamba2ConvBackward,
    mut merged: Mamba2SSDDiscretizeBackward,
    mut conv: DeviceBuffer[DType.float32],
    mut inp: DeviceBuffer[DType.float32],
    mut w: DeviceBuffer[DType.float32],
    b: Int, l: Int, di: Int, cd: Int, dip: Int, q0: Int,
) raises:
    if q0 != 0:
        raise Error("mamba2 conv backward supports prefill q0=0 only")
    comptime if IDN_M2_BWD_CELL:
        var rows = b * l
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l4_a0 = output.d_conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l4_a1 = merged.d_x_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l4_a2 = merged.d_b_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l4_a3 = merged.d_c_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l4_a4 = conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l4_a5 = Int32(rows)
            var _l4_a6 = Int32(di)
            var _l4_a7 = Int32(cd)
            def _launch_4(gid_: Int) {imm _l4_a0, imm _l4_a1, imm _l4_a2, imm _l4_a3, imm _l4_a4, imm _l4_a5, imm _l4_a6, imm _l4_a7}:
                mamba2_conv_backward_dconv_cell_kernel_cell(gid_, _l4_a0, _l4_a1, _l4_a2, _l4_a3, _l4_a4, _l4_a5, _l4_a6, _l4_a7)
            host_launch(_launch_4, launch_count((_grid(rows * cd), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 67)
        else:
            ctx.enqueue_function[mamba2_conv_backward_dconv_cell_kernel](
                output.d_conv.unsafe_ptr(), merged.d_x_total.unsafe_ptr(),
                merged.d_b_total.unsafe_ptr(), merged.d_c_total.unsafe_ptr(),
                conv.unsafe_ptr(), Int32(rows), Int32(di), Int32(cd),
                grid_dim=(_grid(rows * cd), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l5_a0 = output.d_in_xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a1 = output.d_conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a2 = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a3 = Int32(b)
            var _l5_a4 = Int32(l)
            var _l5_a5 = Int32(cd)
            def _launch_5(gid_: Int) {imm _l5_a0, imm _l5_a1, imm _l5_a2, imm _l5_a3, imm _l5_a4, imm _l5_a5}:
                mamba2_conv_backward_din_cell_kernel_cell(gid_, _l5_a0, _l5_a1, _l5_a2, _l5_a3, _l5_a4, _l5_a5)
            host_launch(_launch_5, launch_count((_grid(rows * cd), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 16)
        else:
            ctx.enqueue_function[mamba2_conv_backward_din_cell_kernel](
                output.d_in_xbc.unsafe_ptr(), output.d_conv.unsafe_ptr(), w.unsafe_ptr(),
                Int32(b), Int32(l), Int32(cd),
                grid_dim=(_grid(rows * cd), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        var per = m2_fold_rows_per_tile(rows)
        var tiles = m2_fold_tiles(rows)
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l6_a0 = output.fold_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a1 = output.d_conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a2 = inp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a3 = Int32(b)
            var _l6_a4 = Int32(l)
            var _l6_a5 = Int32(di)
            var _l6_a6 = Int32(cd)
            var _l6_a7 = Int32(dip)
            var _l6_a8 = Int32(per)
            var _l6_a9 = Int32(tiles)
            def _launch_6(gid_: Int) {imm _l6_a0, imm _l6_a1, imm _l6_a2, imm _l6_a3, imm _l6_a4, imm _l6_a5, imm _l6_a6, imm _l6_a7, imm _l6_a8, imm _l6_a9}:
                mamba2_conv_dw_partial_kernel_cell(gid_, _l6_a0, _l6_a1, _l6_a2, _l6_a3, _l6_a4, _l6_a5, _l6_a6, _l6_a7, _l6_a8, _l6_a9)
            host_launch(_launch_6, launch_count((_grid(tiles * cd), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 8 * per)
        else:
            ctx.enqueue_function[mamba2_conv_dw_partial_kernel](
                output.fold_part.unsafe_ptr(), output.d_conv.unsafe_ptr(), inp.unsafe_ptr(),
                Int32(b), Int32(l), Int32(di), Int32(cd), Int32(dip),
                Int32(per), Int32(tiles),
                grid_dim=(_grid(tiles * cd), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l7_a0 = output.d_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l7_a1 = output.d_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l7_a2 = output.d_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l7_a3 = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l7_a4 = output.fold_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l7_a5 = Int32(tiles)
            var _l7_a6 = Int32(cd * 5)
            var _l7_a7 = Int32(cd * 4)
            var _l7_a8 = Int32(0)
            def _launch_7(gid_: Int) {imm _l7_a0, imm _l7_a1, imm _l7_a2, imm _l7_a3, imm _l7_a4, imm _l7_a5, imm _l7_a6, imm _l7_a7, imm _l7_a8}:
                m2_fold_tiles_kernel_cell(gid_, _l7_a0, _l7_a1, _l7_a2, _l7_a3, _l7_a4, _l7_a5, _l7_a6, _l7_a7, _l7_a8)
            host_launch(_launch_7, launch_count((_grid(cd * 5), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 2 * tiles)
        else:
            ctx.enqueue_function[m2_fold_tiles_kernel](
                output.d_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), output.d_b.unsafe_ptr(), output.d_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                w.unsafe_ptr(), output.fold_part.unsafe_ptr(),
                Int32(tiles), Int32(cd * 5), Int32(cd * 4), Int32(0),
                grid_dim=(_grid(cd * 5), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l8_a0 = output.d_conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a1 = output.d_in_xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a2 = output.d_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a3 = output.d_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a4 = merged.d_x_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a5 = merged.d_b_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a6 = merged.d_c_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a7 = conv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a8 = inp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a9 = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l8_a10 = Int32(b)
            var _l8_a11 = Int32(l)
            var _l8_a12 = Int32(di)
            var _l8_a13 = Int32(cd)
            var _l8_a14 = Int32(dip)
            def _launch_8(gid_: Int) {imm _l8_a0, imm _l8_a1, imm _l8_a2, imm _l8_a3, imm _l8_a4, imm _l8_a5, imm _l8_a6, imm _l8_a7, imm _l8_a8, imm _l8_a9, imm _l8_a10, imm _l8_a11, imm _l8_a12, imm _l8_a13, imm _l8_a14}:
                mamba2_conv_backward_kernel_cell(gid_, _l8_a0, _l8_a1, _l8_a2, _l8_a3, _l8_a4, _l8_a5, _l8_a6, _l8_a7, _l8_a8, _l8_a9, _l8_a10, _l8_a11, _l8_a12, _l8_a13, _l8_a14)
            host_launch(_launch_8, launch_count((_grid(cd),1,1), (M2_SSD_BWD_TPB,1,1)), 32 * b * l)
        else:
            ctx.enqueue_function[mamba2_conv_backward_kernel](
                output.d_conv.unsafe_ptr(), output.d_in_xbc.unsafe_ptr(), output.d_w.unsafe_ptr(),
                output.d_b.unsafe_ptr(), merged.d_x_total.unsafe_ptr(),
                merged.d_b_total.unsafe_ptr(), merged.d_c_total.unsafe_ptr(),
                conv.unsafe_ptr(), inp.unsafe_ptr(), w.unsafe_ptr(), Int32(b), Int32(l),
                Int32(di), Int32(cd), Int32(dip), grid_dim=(_grid(cd),1,1),
                block_dim=(M2_SSD_BWD_TPB,1,1),
            )


def mamba2_postconv_merge_kernel(
    d_c_total: MutPointer[Float32, MutAnyOrigin],
    d_x_total: MutPointer[Float32, MutAnyOrigin],
    d_c_yoff: MutPointer[Float32, MutAnyOrigin],
    d_c_cb: MutPointer[Float32, MutAnyOrigin],
    d_x_d: MutPointer[Float32, MutAnyOrigin],
    d_x_xd: MutPointer[Float32, MutAnyOrigin],
    c_cells_in: Int32,
    x_cells_in: Int32,
):
    mamba2_postconv_merge_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_c_total, d_x_total, d_c_yoff, d_c_cb, d_x_d, d_x_xd, c_cells_in, x_cells_in)


@always_inline
def mamba2_postconv_merge_kernel_cell(gid_: Int,
    d_c_total: MutPointer[Float32, MutAnyOrigin],
    d_x_total: MutPointer[Float32, MutAnyOrigin],
    d_c_yoff: MutPointer[Float32, MutAnyOrigin],
    d_c_cb: MutPointer[Float32, MutAnyOrigin],
    d_x_d: MutPointer[Float32, MutAnyOrigin],
    d_x_xd: MutPointer[Float32, MutAnyOrigin],
    c_cells_in: Int32,
    x_cells_in: Int32,
):
    var i = gid_
    mamba2_postconv_merge_cell(i, d_c_total, d_x_total, d_c_yoff, d_c_cb, d_x_d, d_x_xd, c_cells_in, x_cells_in)


def mamba2_postconv_merge_into(
    ctx: DeviceContext,
    mut output: Mamba2SSDDiscretizeBackward,
    mut ssd: Mamba2SSDBackwardState,
    mut d_x_d: DeviceBuffer[DType.float32],
    b: Int, t: Int, nh: Int,
) raises:
    var cc = b * t * M2_D_STATE
    var xc = b * t * nh * M2_HEADDIM
    var cells = xc
    if cc > cells:
        cells = cc
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l9_a0 = output.d_c_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a1 = output.d_x_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a2 = ssd.d_c_yoff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a3 = output.d_c_cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a4 = d_x_d.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a5 = output.d_x_from_xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a6 = Int32(cc)
        var _l9_a7 = Int32(xc)
        def _launch_9(gid_: Int) {imm _l9_a0, imm _l9_a1, imm _l9_a2, imm _l9_a3, imm _l9_a4, imm _l9_a5, imm _l9_a6, imm _l9_a7}:
            mamba2_postconv_merge_kernel_cell(gid_, _l9_a0, _l9_a1, _l9_a2, _l9_a3, _l9_a4, _l9_a5, _l9_a6, _l9_a7)
        host_launch(_launch_9, launch_count((_grid(cells), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 8)
    else:
        ctx.enqueue_function[mamba2_postconv_merge_kernel](
            output.d_c_total.unsafe_ptr(), output.d_x_total.unsafe_ptr(),
            ssd.d_c_yoff.unsafe_ptr(), output.d_c_cb.unsafe_ptr(),
            d_x_d.unsafe_ptr(), output.d_x_from_xd.unsafe_ptr(), Int32(cc), Int32(xc),
            grid_dim=(_grid(cells), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
def mamba2_cstate_dxd_db_kernel(
    d_xd: MutPointer[Float32, MutAnyOrigin], d_b: MutPointer[Float32, MutAnyOrigin],
    d_b_total: MutPointer[Float32, MutAnyOrigin], d_b_cb: MutPointer[Float32, MutAnyOrigin],
    d_cstate: MutPointer[Float32, MutAnyOrigin], xd: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin], decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32, cd_in: Int32,
    nc_in: Int32, q_in: Int32,
):
    mamba2_cstate_dxd_db_kernel_cell(Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x), d_xd, d_b, d_b_total, d_b_cb, d_cstate, xd, xbc, decay, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


@always_inline
def mamba2_cstate_dxd_db_kernel_cell(gid_: Int,
    d_xd: MutPointer[Float32, MutAnyOrigin], d_b: MutPointer[Float32, MutAnyOrigin],
    d_b_total: MutPointer[Float32, MutAnyOrigin], d_b_cb: MutPointer[Float32, MutAnyOrigin],
    d_cstate: MutPointer[Float32, MutAnyOrigin], xd: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin], decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32, cd_in: Int32,
    nc_in: Int32, q_in: Int32,
):
    var cell = gid_
    mamba2_cstate_dxd_db_cell(cell, d_xd, d_b, d_b_total, d_b_cb, d_cstate, xd, xbc, decay, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)
def mamba2_seg_backward_kernel(
    d_da_seg: MutPointer[Float32, MutAnyOrigin],
    d_da_total: MutPointer[Float32, MutAnyOrigin],
    d_seg: MutPointer[Float32, MutAnyOrigin],
    seg: MutPointer[Float32, MutAnyOrigin],
    d_da_s11: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    mamba2_seg_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_da_seg, d_da_total, d_seg, seg, d_da_s11, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def mamba2_seg_backward_kernel_cell(gid_: Int,
    d_da_seg: MutPointer[Float32, MutAnyOrigin],
    d_da_total: MutPointer[Float32, MutAnyOrigin],
    d_seg: MutPointer[Float32, MutAnyOrigin],
    seg: MutPointer[Float32, MutAnyOrigin],
    d_da_s11: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    var cell = gid_
    mamba2_seg_backward_cell(cell, d_da_seg, d_da_total, d_seg, seg, d_da_s11, b_in, t_in, nh_in, nc_in, q_in)


def mamba2_ydiag_matrix_backward_kernel(
    d_cb: MutPointer[Float32, MutAnyOrigin],
    d_seg: MutPointer[Float32, MutAnyOrigin],
    d_y: MutPointer[Float32, MutAnyOrigin],
    xd: MutPointer[Float32, MutAnyOrigin],
    cb: MutPointer[Float32, MutAnyOrigin],
    seg: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    mamba2_ydiag_matrix_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_cb, d_seg, d_y, xd, cb, seg, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def mamba2_ydiag_matrix_backward_kernel_cell(gid_: Int,
    d_cb: MutPointer[Float32, MutAnyOrigin],
    d_seg: MutPointer[Float32, MutAnyOrigin],
    d_y: MutPointer[Float32, MutAnyOrigin],
    xd: MutPointer[Float32, MutAnyOrigin],
    cb: MutPointer[Float32, MutAnyOrigin],
    seg: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    """Reverse M=cb*seg and ydiag=M@xd for every matrix cell."""
    var cell = gid_
    mamba2_ydiag_matrix_backward_cell(cell, d_cb, d_seg, d_y, xd, cb, seg, b_in, t_in, nh_in, nc_in, q_in)


def mamba2_reverse_cumsum_kernel(
    d_da: MutPointer[Float32, MutAnyOrigin],
    d_dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    mamba2_reverse_cumsum_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_da, d_dacs, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def mamba2_reverse_cumsum_kernel_cell(gid_: Int,
    d_da: MutPointer[Float32, MutAnyOrigin],
    d_dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    """Reverse S11, including padded-copy gradients at the last real cell."""
    var cell = gid_
    mamba2_reverse_cumsum_cell(cell, d_da, d_dacs, b_in, t_in, nh_in, nc_in, q_in)


def mamba2_da_product_backward_kernel(
    d_a: MutPointer[Float32, MutAnyOrigin],
    d_a_log: MutPointer[Float32, MutAnyOrigin],
    d_dt: MutPointer[Float32, MutAnyOrigin],
    d_da: MutPointer[Float32, MutAnyOrigin],
    dt: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32, nh_in: Int32,
):
    mamba2_da_product_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_a, d_a_log, d_dt, d_da, dt, a, bt_in, nh_in)


@always_inline
def mamba2_da_product_backward_kernel_cell(gid_: Int,
    d_a: MutPointer[Float32, MutAnyOrigin],
    d_a_log: MutPointer[Float32, MutAnyOrigin],
    d_dt: MutPointer[Float32, MutAnyOrigin],
    d_da: MutPointer[Float32, MutAnyOrigin],
    dt: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32, nh_in: Int32,
):
    """Reverse S10 da=dt*A; one thread owns each head's dA reduction."""
    var bt = Int(bt_in)
    var nh = Int(nh_in)
    var hh = gid_
    if hh >= nh:
        return
    var av = ftz(a.unsafe_load(hh))
    var acc = Float32(0.0)
    for row in range(bt):
        var idx = row * nh + hh
        var upstream = ftz(d_da.unsafe_load(idx))
        d_dt.unsafe_store(idx, ftz(identical_mul(upstream, av)))
        acc = ftz(identical_mul_add(
            ftz(dt.unsafe_load(idx)), upstream, acc
        ))
    d_a.unsafe_store(hh, acc)
    # A = -exp(A_log), hence dA/dA_log = A with the recorded A bits.
    d_a_log.unsafe_store(hh, ftz(identical_mul(acc, av)))


def mamba2_dt_backward_kernel(
    d_dtraw: MutPointer[Float32, MutAnyOrigin],
    d_dt_bias: MutPointer[Float32, MutAnyOrigin],
    d_dt: MutPointer[Float32, MutAnyOrigin],
    dtraw: MutPointer[Float32, MutAnyOrigin],
    dt_bias: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32,
    nh_in: Int32,
    dt_lo: Float32,
    dt_hi: Float32,
):
    mamba2_dt_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_dtraw, d_dt_bias, d_dt, dtraw, dt_bias, bt_in, nh_in, dt_lo, dt_hi)


@always_inline
def mamba2_dt_backward_kernel_cell(gid_: Int,
    d_dtraw: MutPointer[Float32, MutAnyOrigin],
    d_dt_bias: MutPointer[Float32, MutAnyOrigin],
    d_dt: MutPointer[Float32, MutAnyOrigin],
    dtraw: MutPointer[Float32, MutAnyOrigin],
    dt_bias: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32,
    nh_in: Int32,
    dt_lo: Float32,
    dt_hi: Float32,
):
    """Reverse S9 for the currently accumulated d_dt contribution."""
    var bt = Int(bt_in)
    var nh = Int(nh_in)
    var hh = gid_
    if hh >= nh:
        return
    var bias = ftz(dt_bias.unsafe_load(hh))
    var dbias = Float32(0.0)
    for row in range(bt):
        var idx = row * nh + hh
        var biased = ftz(ftz(dtraw.unsafe_load(idx)) + bias)
        var sp = ftz(identical_softplus(biased))
        var local = Float32(0.0)
        if sp >= dt_lo and sp <= dt_hi:
            local = ftz(identical_mul(
                ftz(d_dt.unsafe_load(idx)), ftz(identical_sigmoid(biased))
            ))
        d_dtraw.unsafe_store(idx, local)
        dbias = ftz(dbias + local)
    d_dt_bias.unsafe_store(hh, dbias)


def mamba2_ydiag_xd_backward_kernel(
    d_xd: MutPointer[Float32, MutAnyOrigin],
    d_x: MutPointer[Float32, MutAnyOrigin],
    d_dt_xd: MutPointer[Float32, MutAnyOrigin],
    d_dt_merged: MutPointer[Float32, MutAnyOrigin],
    d_y: MutPointer[Float32, MutAnyOrigin],
    cb_g: MutPointer[Float32, MutAnyOrigin],
    seg_l: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    dt: MutPointer[Float32, MutAnyOrigin],
    d_dt_da: MutPointer[Float32, MutAnyOrigin],
    d_xd_cstate: MutPointer[Float32, MutAnyOrigin],
    d_xd_total: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32,
    cd_in: Int32, nc_in: Int32, q_in: Int32,
):
    mamba2_ydiag_xd_backward_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_xd, d_x, d_dt_xd, d_dt_merged, d_y, cb_g, seg_l, xbc, dt, d_dt_da, d_xd_cstate, d_xd_total, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


@always_inline
def mamba2_ydiag_xd_backward_kernel_cell(gid_: Int,
    d_xd: MutPointer[Float32, MutAnyOrigin],
    d_x: MutPointer[Float32, MutAnyOrigin],
    d_dt_xd: MutPointer[Float32, MutAnyOrigin],
    d_dt_merged: MutPointer[Float32, MutAnyOrigin],
    d_y: MutPointer[Float32, MutAnyOrigin],
    cb_g: MutPointer[Float32, MutAnyOrigin],
    seg_l: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    dt: MutPointer[Float32, MutAnyOrigin],
    d_dt_da: MutPointer[Float32, MutAnyOrigin],
    d_xd_cstate: MutPointer[Float32, MutAnyOrigin],
    d_xd_total: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32,
    cd_in: Int32, nc_in: Int32, q_in: Int32,
):
    """Reverse ydiag only, then reverse xd=dt*x and merge current d_dt."""
    var cell = gid_
    mamba2_ydiag_xd_backward_cell(cell, d_xd, d_x, d_dt_xd, d_dt_merged, d_y, cb_g, seg_l, xbc, dt, d_dt_da, d_xd_cstate, d_xd_total, b_in, t_in, nh_in, di_in, cd_in, nc_in, q_in)


def mamba2_ydiag_xd_backward_tile_kernel(
    d_xd: MutPointer[Float32, MutAnyOrigin],
    d_x: MutPointer[Float32, MutAnyOrigin],
    d_dt_xd: MutPointer[Float32, MutAnyOrigin],
    d_dt_merged: MutPointer[Float32, MutAnyOrigin],
    d_y: MutPointer[Float32, MutAnyOrigin],
    cb_g: MutPointer[Float32, MutAnyOrigin],
    seg_l: MutPointer[Float32, MutAnyOrigin],
    xbc: MutPointer[Float32, MutAnyOrigin],
    dt: MutPointer[Float32, MutAnyOrigin],
    d_dt_da: MutPointer[Float32, MutAnyOrigin],
    d_xd_cstate: MutPointer[Float32, MutAnyOrigin],
    d_xd_total: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, di_in: Int32,
    cd_in: Int32, nc_in: Int32, q_in: Int32,
):
    """IDN_M2_SSD_TILES (roadmap B1, backward twin): one block per (b, t, h)
    of `mamba2_ydiag_xd_backward_kernel`, one thread per p. The column of
    M = G o L below the row (ii = jj .. real) is formed once in shared memory
    instead of once per p; each p's chain is the cell kernel's (ii ascending
    from +0.0), and thread 0 folds d_dt over p ascending as the cell kernel
    did. Same bits."""
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var cd = Int(cd_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var cell = Int(block_idx.x)
    var pp = Int(thread_idx.x)
    var bb = cell // (t_work * nh)
    var rem = cell - bb * t_work * nh
    var tt = rem // nh
    var hh = rem - tt * nh
    var cc = tt // qv
    var jj = tt - cc * qv
    var real = t_work - cc * qv
    if real > qv:
        real = qv
    var m_s = stack_allocation[
        256, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var dxd_s = stack_allocation[
        M2_HEADDIM, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var ii = jj + pp
    while ii < real:
        m_s[unsafe_offset=ii] = m2_product(
            ftz(cb_g.unsafe_load(((bb * nc + cc) * qv + ii) * qv + jj)),
            ftz(seg_l.unsafe_load(
                (((bb * nc + cc) * nh + hh) * qv + ii) * qv + jj
            )))
        ii += M2_HEADDIM
    barrier()
    var dxd = Float32(0.0)
    for i2 in range(jj, real):
        var dy = ftz(d_y.unsafe_load(
            ((bb * t_work + cc * qv + i2) * nh + hh) * M2_HEADDIM + pp
        ))
        dxd = m2_fma_step(m_s[unsafe_offset=i2], dy, dxd)
    d_xd.unsafe_store(cell * M2_HEADDIM + pp, dxd)
    dxd = ftz(dxd + ftz(d_xd_cstate.unsafe_load(cell * M2_HEADDIM + pp)))
    d_xd_total.unsafe_store(cell * M2_HEADDIM + pp, dxd)
    var dtv = ftz(dt.unsafe_load(cell))
    d_x.unsafe_store(cell * M2_HEADDIM + pp, m2_product(dxd, dtv))
    dxd_s[unsafe_offset=pp] = dxd
    barrier()
    if pp == 0:
        var ddt = Float32(0.0)
        for p2 in range(M2_HEADDIM):
            var xp = ftz(xbc.unsafe_load(
                (bb * t_work + tt) * cd + hh * M2_HEADDIM + p2
            ))
            ddt = m2_fma_step(xp, dxd_s[unsafe_offset=p2], ddt)
        d_dt_xd.unsafe_store(cell, ddt)
        d_dt_merged.unsafe_store(
            cell, ftz(ftz(d_dt_da.unsafe_load(cell)) + ddt)
        )


# ---------------------------------------------------------------------------
# IDN_M2_BWD_CELL kernels (roadmap B6; see the define's note at the top).
# ---------------------------------------------------------------------------


def mamba2_conv_backward_dconv_cell_kernel(
    d_conv: MutPointer[Float32, MutAnyOrigin],
    dx: MutPointer[Float32, MutAnyOrigin], dbv: MutPointer[Float32, MutAnyOrigin],
    dcv: MutPointer[Float32, MutAnyOrigin], conv: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32, di_in: Int32, cd_in: Int32,
):
    mamba2_conv_backward_dconv_cell_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_conv, dx, dbv, dcv, conv, rows_in, di_in, cd_in)


@always_inline
def mamba2_conv_backward_dconv_cell_kernel_cell(gid_: Int,
    d_conv: MutPointer[Float32, MutAnyOrigin],
    dx: MutPointer[Float32, MutAnyOrigin], dbv: MutPointer[Float32, MutAnyOrigin],
    dcv: MutPointer[Float32, MutAnyOrigin], conv: MutPointer[Float32, MutAnyOrigin],
    rows_in: Int32, di_in: Int32, cd_in: Int32,
):
    """d_conv = up * silu'(conv), one thread per [B*L, CD] cell (the chain
    of `mamba2_conv_backward_kernel`'s first walk, same bits)."""
    var rows = Int(rows_in); var di = Int(di_in); var cd = Int(cd_in)
    var cell = gid_
    if cell >= rows * cd:
        return
    var r = cell // cd
    var d = cell - r * cd
    var up: Float32
    if d < di:
        up = ftz(dx.unsafe_load(r * di + d))
    elif d < di + M2_D_STATE:
        up = ftz(dbv.unsafe_load(r * M2_D_STATE + d - di))
    else:
        up = ftz(dcv.unsafe_load(r * M2_D_STATE + d - di - M2_D_STATE))
    var cv = ftz(conv.unsafe_load(cell))
    var sig = ftz(identical_sigmoid(cv))
    var deriv = ftz(sig + ftz(identical_mul(cv, ftz(identical_mul(sig, ftz(1.0 - sig))))))
    d_conv.unsafe_store(cell, ftz(identical_mul(up, deriv)))


def mamba2_conv_backward_din_cell_kernel(
    d_in: MutPointer[Float32, MutAnyOrigin], d_conv: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, cd_in: Int32,
):
    mamba2_conv_backward_din_cell_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_in, d_conv, w, b_in, l_in, cd_in)


@always_inline
def mamba2_conv_backward_din_cell_kernel_cell(gid_: Int,
    d_in: MutPointer[Float32, MutAnyOrigin], d_conv: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, cd_in: Int32,
):
    """d_in[t] = sum over lag 0..3 of d_conv[t + lag] * w[3 - lag], lag
    ascending from +0, one thread per [B*L, CD] cell (same bits)."""
    var b = Int(b_in); var l = Int(l_in); var cd = Int(cd_in)
    var cell = gid_
    if cell >= b * l * cd:
        return
    var r = cell // cd
    var d = cell - r * cd
    var bb = r // l
    var t = r - bb * l
    var gi = Float32(0.0)
    for lag in range(4):
        var ot = t + lag
        if ot < l:
            gi = ftz(identical_mul_add(
                ftz(d_conv.unsafe_load((bb * l + ot) * cd + d)),
                ftz(w.unsafe_load(d * 4 + 3 - lag)), gi))
    d_in.unsafe_store(cell, gi)


def mamba2_conv_dw_partial_kernel(
    part: MutPointer[Float32, MutAnyOrigin],  # [tiles, CD*4 + CD]
    d_conv: MutPointer[Float32, MutAnyOrigin], inp: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, di_in: Int32, cd_in: Int32, dip_in: Int32,
    per_in: Int32, tiles_in: Int32,
):
    mamba2_conv_dw_partial_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), part, d_conv, inp, b_in, l_in, di_in, cd_in, dip_in, per_in, tiles_in)


@always_inline
def mamba2_conv_dw_partial_kernel_cell(gid_: Int,
    part: MutPointer[Float32, MutAnyOrigin],  # [tiles, CD*4 + CD]
    d_conv: MutPointer[Float32, MutAnyOrigin], inp: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, di_in: Int32, cd_in: Int32, dip_in: Int32,
    per_in: Int32, tiles_in: Int32,
):
    """One thread per (tile, channel): conv_w's four tap chains and conv_b's
    chain over the tile's rows ascending from +0 (main's chains on that row
    range). Columns d*4 + k hold tap k, CD*4 + d the bias."""
    var b = Int(b_in); var l = Int(l_in); var di = Int(di_in); var cd = Int(cd_in)
    var dip = Int(dip_in); var per = Int(per_in); var tiles = Int(tiles_in)
    var cell = gid_
    if cell >= tiles * cd:
        return
    var tile = cell // cd
    var d = cell - tile * cd
    var r0 = tile * per
    var r1 = r0 + per
    if r1 > b * l:
        r1 = b * l
    var bias = Float32(0.0)
    var gw0 = Float32(0.0); var gw1 = Float32(0.0)
    var gw2 = Float32(0.0); var gw3 = Float32(0.0)
    for r in range(r0, r1):
        var bb = r // l
        var t = r - bb * l
        var g = ftz(d_conv.unsafe_load(r * cd + d))
        bias = ftz(bias + g)
        for k in range(4):
            var p = t - 3 + k
            if p >= 0:
                var xv = ftz(inp.unsafe_load((bb * l + p) * dip + di + d))
                if k == 0: gw0 = ftz(identical_mul_add(g, xv, gw0))
                elif k == 1: gw1 = ftz(identical_mul_add(g, xv, gw1))
                elif k == 2: gw2 = ftz(identical_mul_add(g, xv, gw2))
                else: gw3 = ftz(identical_mul_add(g, xv, gw3))
    var cols = cd * 5
    part.unsafe_store(tile * cols + d * 4, gw0)
    part.unsafe_store(tile * cols + d * 4 + 1, gw1)
    part.unsafe_store(tile * cols + d * 4 + 2, gw2)
    part.unsafe_store(tile * cols + d * 4 + 3, gw3)
    part.unsafe_store(tile * cols + cd * 4 + d, bias)


def m2_fold_rows_partial_kernel(
    part: MutPointer[Float32, MutAnyOrigin],  # [tiles, cols]
    x: MutPointer[Float32, MutAnyOrigin],  # [rows, cols]
    y: MutPointer[Float32, MutAnyOrigin],  # [rows, cols] when is_dot
    rows_in: Int32, cols_in: Int32, per_in: Int32, tiles_in: Int32,
    is_dot: Int32,
):
    m2_fold_rows_partial_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), part, x, y, rows_in, cols_in, per_in, tiles_in, is_dot)


@always_inline
def m2_fold_rows_partial_kernel_cell(gid_: Int,
    part: MutPointer[Float32, MutAnyOrigin],  # [tiles, cols]
    x: MutPointer[Float32, MutAnyOrigin],  # [rows, cols]
    y: MutPointer[Float32, MutAnyOrigin],  # [rows, cols] when is_dot
    rows_in: Int32, cols_in: Int32, per_in: Int32, tiles_in: Int32,
    is_dot: Int32,
):
    """One thread per (tile, column): the column's chain over the tile's
    rows ascending from +0, `acc = fma(x, y, acc)` (is_dot) or
    `acc = acc + x`, each step flushed (main's chains on that row range)."""
    var cell = gid_
    m2_fold_rows_partial_cell(cell, part, x, y, rows_in, cols_in, per_in, tiles_in, is_dot)


def m2_fold_tiles_kernel(
    out_a: MutPointer[Float32, MutAnyOrigin],  # columns [0, split)
    out_b: MutPointer[Float32, MutAnyOrigin],  # columns [split, cols)
    out_s: MutPointer[Float32, MutAnyOrigin],  # acc * scale, when has_scale
    scale: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],  # [tiles, cols]
    tiles_in: Int32, cols_in: Int32, split_in: Int32, has_scale: Int32,
):
    m2_fold_tiles_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), out_a, out_b, out_s, scale, part, tiles_in, cols_in, split_in, has_scale)


@always_inline
def m2_fold_tiles_kernel_cell(gid_: Int,
    out_a: MutPointer[Float32, MutAnyOrigin],  # columns [0, split)
    out_b: MutPointer[Float32, MutAnyOrigin],  # columns [split, cols)
    out_s: MutPointer[Float32, MutAnyOrigin],  # acc * scale, when has_scale
    scale: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],  # [tiles, cols]
    tiles_in: Int32, cols_in: Int32, split_in: Int32, has_scale: Int32,
):
    """One thread per column: the tiles ascending, seeded with tile 0 (so a
    single tile is its chain verbatim and a -0 tile stays -0)."""
    var c = gid_
    m2_fold_tiles_cell(c, out_a, out_b, out_s, scale, part, tiles_in, cols_in, split_in, has_scale)


def mamba2_da_cell_kernel(
    d_dt: MutPointer[Float32, MutAnyOrigin],
    d_da: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32, nh_in: Int32,
):
    mamba2_da_cell_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_dt, d_da, a, bt_in, nh_in)


@always_inline
def mamba2_da_cell_kernel_cell(gid_: Int,
    d_dt: MutPointer[Float32, MutAnyOrigin],
    d_da: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32, nh_in: Int32,
):
    """Reverse S10 per cell: d_dt = d_da * A (same bits)."""
    var idx = gid_
    mamba2_da_cell_body(idx, d_dt, d_da, a, bt_in, nh_in)


def mamba2_dt_cell_kernel(
    d_dtraw: MutPointer[Float32, MutAnyOrigin],
    d_dt: MutPointer[Float32, MutAnyOrigin],
    dtraw: MutPointer[Float32, MutAnyOrigin],
    dt_bias: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32, nh_in: Int32, dt_lo: Float32, dt_hi: Float32,
):
    mamba2_dt_cell_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_dtraw, d_dt, dtraw, dt_bias, bt_in, nh_in, dt_lo, dt_hi)


@always_inline
def mamba2_dt_cell_kernel_cell(gid_: Int,
    d_dtraw: MutPointer[Float32, MutAnyOrigin],
    d_dt: MutPointer[Float32, MutAnyOrigin],
    dtraw: MutPointer[Float32, MutAnyOrigin],
    dt_bias: MutPointer[Float32, MutAnyOrigin],
    bt_in: Int32, nh_in: Int32, dt_lo: Float32, dt_hi: Float32,
):
    """Reverse S9 per cell (same bits); dt_bias folds from d_dtraw after."""
    var bt = Int(bt_in); var nh = Int(nh_in)
    var idx = gid_
    if idx >= bt * nh:
        return
    var hh = idx - (idx // nh) * nh
    var biased = ftz(ftz(dtraw.unsafe_load(idx)) + ftz(dt_bias.unsafe_load(hh)))
    var sp = ftz(identical_softplus(biased))
    var local = Float32(0.0)
    if sp >= dt_lo and sp <= dt_hi:
        local = ftz(identical_mul(
            ftz(d_dt.unsafe_load(idx)), ftz(identical_sigmoid(biased))))
    d_dtraw.unsafe_store(idx, local)


def _m2_da_product_into(
    ctx: DeviceContext, mut output: Mamba2SSDDiscretizeBackward,
    use_total: Bool,
    mut dt: DeviceBuffer[DType.float32], mut a: DeviceBuffer[DType.float32],
    bt: Int, nh: Int,
) raises:
    """`mamba2_da_product_backward_kernel` as cells + a row-tile fold; the
    upstream is `d_da_total` when use_total, else `d_da`."""
    var d_da_ptr: MutPointer[Float32, MutAnyOrigin] = (
        output.d_da.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    )
    if use_total:
        d_da_ptr = output.d_da_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    comptime if IDN_M2_BWD_CELL:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l10_a0 = output.d_dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a1 = d_da_ptr
            var _l10_a2 = a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a3 = Int32(bt)
            var _l10_a4 = Int32(nh)
            def _launch_10(gid_: Int) {imm _l10_a0, imm _l10_a1, imm _l10_a2, imm _l10_a3, imm _l10_a4}:
                mamba2_da_cell_kernel_cell(gid_, _l10_a0, _l10_a1, _l10_a2, _l10_a3, _l10_a4)
            host_launch(_launch_10, launch_count((_grid(bt * nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 40)
        else:
            ctx.enqueue_function[mamba2_da_cell_kernel](
                output.d_dt.unsafe_ptr(), d_da_ptr, a.unsafe_ptr(), Int32(bt), Int32(nh),
                grid_dim=(_grid(bt * nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        var per = m2_fold_rows_per_tile(bt)
        var tiles = m2_fold_tiles(bt)
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l11_a0 = output.fold_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l11_a1 = dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l11_a2 = d_da_ptr
            var _l11_a3 = Int32(bt)
            var _l11_a4 = Int32(nh)
            var _l11_a5 = Int32(per)
            var _l11_a6 = Int32(tiles)
            var _l11_a7 = Int32(1)
            def _launch_11(gid_: Int) {imm _l11_a0, imm _l11_a1, imm _l11_a2, imm _l11_a3, imm _l11_a4, imm _l11_a5, imm _l11_a6, imm _l11_a7}:
                m2_fold_rows_partial_kernel_cell(gid_, _l11_a0, _l11_a1, _l11_a2, _l11_a3, _l11_a4, _l11_a5, _l11_a6, _l11_a7)
            host_launch(_launch_11, launch_count((_grid(tiles * nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 2 * per)
        else:
            ctx.enqueue_function[m2_fold_rows_partial_kernel](
                output.fold_part.unsafe_ptr(), dt.unsafe_ptr(), d_da_ptr,
                Int32(bt), Int32(nh), Int32(per), Int32(tiles), Int32(1),
                grid_dim=(_grid(tiles * nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l12_a0 = output.d_a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a1 = output.d_a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a2 = output.d_a_log.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a3 = a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a4 = output.fold_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a5 = Int32(tiles)
            var _l12_a6 = Int32(nh)
            var _l12_a7 = Int32(nh)
            var _l12_a8 = Int32(1)
            def _launch_12(gid_: Int) {imm _l12_a0, imm _l12_a1, imm _l12_a2, imm _l12_a3, imm _l12_a4, imm _l12_a5, imm _l12_a6, imm _l12_a7, imm _l12_a8}:
                m2_fold_tiles_kernel_cell(gid_, _l12_a0, _l12_a1, _l12_a2, _l12_a3, _l12_a4, _l12_a5, _l12_a6, _l12_a7, _l12_a8)
            host_launch(_launch_12, launch_count((_grid(nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 2 * tiles)
        else:
            ctx.enqueue_function[m2_fold_tiles_kernel](
                output.d_a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), output.d_a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), output.d_a_log.unsafe_ptr(),
                a.unsafe_ptr(), output.fold_part.unsafe_ptr(),
                Int32(tiles), Int32(nh), Int32(nh), Int32(1),
                grid_dim=(_grid(nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l13_a0 = output.d_a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a1 = output.d_a_log.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a2 = output.d_dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a3 = d_da_ptr
            var _l13_a4 = dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a5 = a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a6 = Int32(bt)
            var _l13_a7 = Int32(nh)
            def _launch_13(gid_: Int) {imm _l13_a0, imm _l13_a1, imm _l13_a2, imm _l13_a3, imm _l13_a4, imm _l13_a5, imm _l13_a6, imm _l13_a7}:
                mamba2_da_product_backward_kernel_cell(gid_, _l13_a0, _l13_a1, _l13_a2, _l13_a3, _l13_a4, _l13_a5, _l13_a6, _l13_a7)
            host_launch(_launch_13, launch_count((_grid(nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * bt)
        else:
            ctx.enqueue_function[mamba2_da_product_backward_kernel](
                output.d_a.unsafe_ptr(), output.d_a_log.unsafe_ptr(), output.d_dt.unsafe_ptr(),
                d_da_ptr, dt.unsafe_ptr(), a.unsafe_ptr(), Int32(bt), Int32(nh),
                grid_dim=(_grid(nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )


def mamba2_reverse_cumsum_and_da_into(
    ctx: DeviceContext,
    mut output: Mamba2SSDDiscretizeBackward,
    mut d_dacs: DeviceBuffer[DType.float32],
    mut dt: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    b: Int, t_work: Int, nh: Int, nc: Int, qv: Int,
) raises:
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l14_a0 = output.d_da.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l14_a1 = d_dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l14_a2 = Int32(b)
        var _l14_a3 = Int32(t_work)
        var _l14_a4 = Int32(nh)
        var _l14_a5 = Int32(nc)
        var _l14_a6 = Int32(qv)
        def _launch_14(gid_: Int) {imm _l14_a0, imm _l14_a1, imm _l14_a2, imm _l14_a3, imm _l14_a4, imm _l14_a5, imm _l14_a6}:
            mamba2_reverse_cumsum_kernel_cell(gid_, _l14_a0, _l14_a1, _l14_a2, _l14_a3, _l14_a4, _l14_a5, _l14_a6)
        host_launch(_launch_14, launch_count((_grid(b * nh * nc), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * qv)
    else:
        ctx.enqueue_function[mamba2_reverse_cumsum_kernel](
            output.d_da.unsafe_ptr(), d_dacs.unsafe_ptr(), Int32(b), Int32(t_work),
            Int32(nh), Int32(nc), Int32(qv), grid_dim=(_grid(b * nh * nc), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    _m2_da_product_into(
        ctx, output, False, dt, a, b * t_work, nh
    )


def mamba2_ydiag_xd_and_partial_dt_into(
    ctx: DeviceContext,
    mut output: Mamba2SSDDiscretizeBackward,
    mut d_y: DeviceBuffer[DType.float32],
    mut cb_g: DeviceBuffer[DType.float32],
    mut seg_l: DeviceBuffer[DType.float32],
    mut xd: DeviceBuffer[DType.float32],
    mut xbc: DeviceBuffer[DType.float32],
    mut dt: DeviceBuffer[DType.float32],
    mut a: DeviceBuffer[DType.float32],
    mut dtraw: DeviceBuffer[DType.float32],
    mut dt_bias: DeviceBuffer[DType.float32],
    mut d_cstate: DeviceBuffer[DType.float32],
    mut decay: DeviceBuffer[DType.float32],
    b: Int, t_work: Int, nh: Int, di: Int, cd: Int, nc: Int, qv: Int,
    dt_lo: Float32, dt_hi: Float32,
) raises:
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l15_a0 = output.d_cb_ydiag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a1 = output.d_seg_ydiag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a2 = d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a3 = xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a4 = cb_g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a5 = seg_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a6 = Int32(b)
        var _l15_a7 = Int32(t_work)
        var _l15_a8 = Int32(nh)
        var _l15_a9 = Int32(nc)
        var _l15_a10 = Int32(qv)
        def _launch_15(gid_: Int) {imm _l15_a0, imm _l15_a1, imm _l15_a2, imm _l15_a3, imm _l15_a4, imm _l15_a5, imm _l15_a6, imm _l15_a7, imm _l15_a8, imm _l15_a9, imm _l15_a10}:
            mamba2_ydiag_matrix_backward_kernel_cell(gid_, _l15_a0, _l15_a1, _l15_a2, _l15_a3, _l15_a4, _l15_a5, _l15_a6, _l15_a7, _l15_a8, _l15_a9, _l15_a10)
        host_launch(_launch_15, launch_count((_grid(b * nc * qv * qv), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * nh * M2_HEADDIM)
    else:
        ctx.enqueue_function[mamba2_ydiag_matrix_backward_kernel](
            output.d_cb_ydiag.unsafe_ptr(), output.d_seg_ydiag.unsafe_ptr(),
            d_y.unsafe_ptr(), xd.unsafe_ptr(), cb_g.unsafe_ptr(), seg_l.unsafe_ptr(),
            Int32(b), Int32(t_work), Int32(nh), Int32(nc), Int32(qv),
            grid_dim=(_grid(b * nc * qv * qv), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l16_a0 = output.d_b_cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l16_a1 = output.d_c_cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l16_a2 = output.d_cb_ydiag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l16_a3 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l16_a4 = Int32(b)
        var _l16_a5 = Int32(t_work)
        var _l16_a6 = Int32(di)
        var _l16_a7 = Int32(cd)
        var _l16_a8 = Int32(nc)
        var _l16_a9 = Int32(qv)
        def _launch_16(gid_: Int) {imm _l16_a0, imm _l16_a1, imm _l16_a2, imm _l16_a3, imm _l16_a4, imm _l16_a5, imm _l16_a6, imm _l16_a7, imm _l16_a8, imm _l16_a9}:
            mamba2_cb_backward_kernel_cell(gid_, _l16_a0, _l16_a1, _l16_a2, _l16_a3, _l16_a4, _l16_a5, _l16_a6, _l16_a7, _l16_a8, _l16_a9)
        host_launch(_launch_16, launch_count((_grid(b * t_work * M2_D_STATE), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 8 * qv)
    else:
        ctx.enqueue_function[mamba2_cb_backward_kernel](
            output.d_b_cb.unsafe_ptr(), output.d_c_cb.unsafe_ptr(),
            output.d_cb_ydiag.unsafe_ptr(), xbc.unsafe_ptr(), Int32(b), Int32(t_work),
            Int32(di), Int32(cd), Int32(nc), Int32(qv),
            grid_dim=(_grid(b * t_work * M2_D_STATE), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    var cstate_cells = b * t_work * nh * M2_HEADDIM
    if b * t_work * M2_D_STATE > cstate_cells:
        cstate_cells = b * t_work * M2_D_STATE
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l17_a0 = output.d_xd_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a1 = output.d_b_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a2 = output.d_b_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a3 = output.d_b_cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a4 = d_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a5 = xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a6 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a7 = decay.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l17_a8 = Int32(b)
        var _l17_a9 = Int32(t_work)
        var _l17_a10 = Int32(nh)
        var _l17_a11 = Int32(di)
        var _l17_a12 = Int32(cd)
        var _l17_a13 = Int32(nc)
        var _l17_a14 = Int32(qv)
        def _launch_17(gid_: Int) {imm _l17_a0, imm _l17_a1, imm _l17_a2, imm _l17_a3, imm _l17_a4, imm _l17_a5, imm _l17_a6, imm _l17_a7, imm _l17_a8, imm _l17_a9, imm _l17_a10, imm _l17_a11, imm _l17_a12, imm _l17_a13, imm _l17_a14}:
            mamba2_cstate_dxd_db_kernel_cell(gid_, _l17_a0, _l17_a1, _l17_a2, _l17_a3, _l17_a4, _l17_a5, _l17_a6, _l17_a7, _l17_a8, _l17_a9, _l17_a10, _l17_a11, _l17_a12, _l17_a13, _l17_a14)
        host_launch(_launch_17, launch_count((_grid(cstate_cells),1,1), (M2_SSD_BWD_TPB,1,1)), 4 * (M2_D_STATE + nh * M2_HEADDIM))
    else:
        ctx.enqueue_function[mamba2_cstate_dxd_db_kernel](
            output.d_xd_cstate.unsafe_ptr(), output.d_b_cstate.unsafe_ptr(),
            output.d_b_total.unsafe_ptr(), output.d_b_cb.unsafe_ptr(), d_cstate.unsafe_ptr(),
            xd.unsafe_ptr(), xbc.unsafe_ptr(), decay.unsafe_ptr(), Int32(b), Int32(t_work),
            Int32(nh), Int32(di), Int32(cd), Int32(nc), Int32(qv),
            grid_dim=(_grid(cstate_cells),1,1), block_dim=(M2_SSD_BWD_TPB,1,1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l18_a0 = output.d_da_seg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l18_a1 = output.d_da_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l18_a2 = output.d_seg_ydiag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l18_a3 = seg_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l18_a4 = output.d_da.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l18_a5 = Int32(b)
        var _l18_a6 = Int32(t_work)
        var _l18_a7 = Int32(nh)
        var _l18_a8 = Int32(nc)
        var _l18_a9 = Int32(qv)
        def _launch_18(gid_: Int) {imm _l18_a0, imm _l18_a1, imm _l18_a2, imm _l18_a3, imm _l18_a4, imm _l18_a5, imm _l18_a6, imm _l18_a7, imm _l18_a8, imm _l18_a9}:
            mamba2_seg_backward_kernel_cell(gid_, _l18_a0, _l18_a1, _l18_a2, _l18_a3, _l18_a4, _l18_a5, _l18_a6, _l18_a7, _l18_a8, _l18_a9)
        host_launch(_launch_18, launch_count((_grid(b * t_work * nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), qv * qv)
    else:
        ctx.enqueue_function[mamba2_seg_backward_kernel](
            output.d_da_seg.unsafe_ptr(), output.d_da_total.unsafe_ptr(),
            output.d_seg_ydiag.unsafe_ptr(), seg_l.unsafe_ptr(), output.d_da.unsafe_ptr(),
            Int32(b), Int32(t_work), Int32(nh), Int32(nc), Int32(qv),
            grid_dim=(_grid(b * t_work * nh), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    _m2_da_product_into(
        ctx, output, True, dt, a, b * t_work, nh
    )
    comptime if IDN_M2_SSD_TILES:
        comptime if HOST_COLUMN:
            raise Error("mamba host column: mamba2_ydiag_xd_backward_tile_kernel uses threadgroup shared memory; the host column takes the unshared arm")
        else:
            ctx.enqueue_function[mamba2_ydiag_xd_backward_tile_kernel](
                output.d_xd_ydiag.unsafe_ptr(), output.d_x_from_xd.unsafe_ptr(),
                output.d_dt_from_xd.unsafe_ptr(), output.d_dt_merged.unsafe_ptr(),
                d_y.unsafe_ptr(), cb_g.unsafe_ptr(), seg_l.unsafe_ptr(),
                xbc.unsafe_ptr(), dt.unsafe_ptr(), output.d_dt.unsafe_ptr(),
                output.d_xd_cstate.unsafe_ptr(),
                output.d_xd_total.unsafe_ptr(),
                Int32(b), Int32(t_work), Int32(nh), Int32(di), Int32(cd),
                Int32(nc), Int32(qv), grid_dim=(b * t_work * nh, 1, 1),
                block_dim=(M2_HEADDIM, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l20_a0 = output.d_xd_ydiag.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a1 = output.d_x_from_xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a2 = output.d_dt_from_xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a3 = output.d_dt_merged.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a4 = d_y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a5 = cb_g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a6 = seg_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a7 = xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a8 = dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a9 = output.d_dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a10 = output.d_xd_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a11 = output.d_xd_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l20_a12 = Int32(b)
            var _l20_a13 = Int32(t_work)
            var _l20_a14 = Int32(nh)
            var _l20_a15 = Int32(di)
            var _l20_a16 = Int32(cd)
            var _l20_a17 = Int32(nc)
            var _l20_a18 = Int32(qv)
            def _launch_20(gid_: Int) {imm _l20_a0, imm _l20_a1, imm _l20_a2, imm _l20_a3, imm _l20_a4, imm _l20_a5, imm _l20_a6, imm _l20_a7, imm _l20_a8, imm _l20_a9, imm _l20_a10, imm _l20_a11, imm _l20_a12, imm _l20_a13, imm _l20_a14, imm _l20_a15, imm _l20_a16, imm _l20_a17, imm _l20_a18}:
                mamba2_ydiag_xd_backward_kernel_cell(gid_, _l20_a0, _l20_a1, _l20_a2, _l20_a3, _l20_a4, _l20_a5, _l20_a6, _l20_a7, _l20_a8, _l20_a9, _l20_a10, _l20_a11, _l20_a12, _l20_a13, _l20_a14, _l20_a15, _l20_a16, _l20_a17, _l20_a18)
            host_launch(_launch_20, launch_count((_grid(b * t_work * nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * M2_HEADDIM * qv)
        else:
            ctx.enqueue_function[mamba2_ydiag_xd_backward_kernel](
                output.d_xd_ydiag.unsafe_ptr(), output.d_x_from_xd.unsafe_ptr(),
                output.d_dt_from_xd.unsafe_ptr(), output.d_dt_merged.unsafe_ptr(),
                d_y.unsafe_ptr(), cb_g.unsafe_ptr(), seg_l.unsafe_ptr(),
                xbc.unsafe_ptr(), dt.unsafe_ptr(), output.d_dt.unsafe_ptr(),
                output.d_xd_cstate.unsafe_ptr(),
                output.d_xd_total.unsafe_ptr(),
                Int32(b), Int32(t_work), Int32(nh), Int32(di), Int32(cd),
                Int32(nc), Int32(qv), grid_dim=(_grid(b * t_work * nh), 1, 1),
                block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
    comptime if IDN_M2_BWD_CELL:
        var bt = b * t_work
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l21_a0 = output.d_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a1 = output.d_dt_merged.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a2 = dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a3 = dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a4 = Int32(bt)
            var _l21_a5 = Int32(nh)
            var _l21_a6 = dt_lo
            var _l21_a7 = dt_hi
            def _launch_21(gid_: Int) {imm _l21_a0, imm _l21_a1, imm _l21_a2, imm _l21_a3, imm _l21_a4, imm _l21_a5, imm _l21_a6, imm _l21_a7}:
                mamba2_dt_cell_kernel_cell(gid_, _l21_a0, _l21_a1, _l21_a2, _l21_a3, _l21_a4, _l21_a5, _l21_a6, _l21_a7)
            host_launch(_launch_21, launch_count((_grid(bt * nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 84)
        else:
            ctx.enqueue_function[mamba2_dt_cell_kernel](
                output.d_dtraw.unsafe_ptr(), output.d_dt_merged.unsafe_ptr(),
                dtraw.unsafe_ptr(), dt_bias.unsafe_ptr(),
                Int32(bt), Int32(nh), dt_lo, dt_hi,
                grid_dim=(_grid(bt * nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        var per = m2_fold_rows_per_tile(bt)
        var tiles = m2_fold_tiles(bt)
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l22_a0 = output.fold_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l22_a1 = output.d_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l22_a2 = output.d_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l22_a3 = Int32(bt)
            var _l22_a4 = Int32(nh)
            var _l22_a5 = Int32(per)
            var _l22_a6 = Int32(tiles)
            var _l22_a7 = Int32(0)
            def _launch_22(gid_: Int) {imm _l22_a0, imm _l22_a1, imm _l22_a2, imm _l22_a3, imm _l22_a4, imm _l22_a5, imm _l22_a6, imm _l22_a7}:
                m2_fold_rows_partial_kernel_cell(gid_, _l22_a0, _l22_a1, _l22_a2, _l22_a3, _l22_a4, _l22_a5, _l22_a6, _l22_a7)
            host_launch(_launch_22, launch_count((_grid(tiles * nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 2 * per)
        else:
            ctx.enqueue_function[m2_fold_rows_partial_kernel](
                output.fold_part.unsafe_ptr(), output.d_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                output.d_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                Int32(bt), Int32(nh), Int32(per), Int32(tiles), Int32(0),
                grid_dim=(_grid(tiles * nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l23_a0 = output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l23_a1 = output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l23_a2 = output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l23_a3 = dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l23_a4 = output.fold_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l23_a5 = Int32(tiles)
            var _l23_a6 = Int32(nh)
            var _l23_a7 = Int32(nh)
            var _l23_a8 = Int32(0)
            def _launch_23(gid_: Int) {imm _l23_a0, imm _l23_a1, imm _l23_a2, imm _l23_a3, imm _l23_a4, imm _l23_a5, imm _l23_a6, imm _l23_a7, imm _l23_a8}:
                m2_fold_tiles_kernel_cell(gid_, _l23_a0, _l23_a1, _l23_a2, _l23_a3, _l23_a4, _l23_a5, _l23_a6, _l23_a7, _l23_a8)
            host_launch(_launch_23, launch_count((_grid(nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 2 * tiles)
        else:
            ctx.enqueue_function[m2_fold_tiles_kernel](
                output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dt_bias.unsafe_ptr(),
                output.fold_part.unsafe_ptr(),
                Int32(tiles), Int32(nh), Int32(nh), Int32(0),
                grid_dim=(_grid(nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l24_a0 = output.d_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l24_a1 = output.d_dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l24_a2 = output.d_dt_merged.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l24_a3 = dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l24_a4 = dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l24_a5 = Int32(b * t_work)
            var _l24_a6 = Int32(nh)
            var _l24_a7 = dt_lo
            var _l24_a8 = dt_hi
            def _launch_24(gid_: Int) {imm _l24_a0, imm _l24_a1, imm _l24_a2, imm _l24_a3, imm _l24_a4, imm _l24_a5, imm _l24_a6, imm _l24_a7, imm _l24_a8}:
                mamba2_dt_backward_kernel_cell(gid_, _l24_a0, _l24_a1, _l24_a2, _l24_a3, _l24_a4, _l24_a5, _l24_a6, _l24_a7, _l24_a8)
            host_launch(_launch_24, launch_count((_grid(nh), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * b * t_work)
        else:
            ctx.enqueue_function[mamba2_dt_backward_kernel](
                output.d_dtraw.unsafe_ptr(), output.d_dt_bias.unsafe_ptr(),
                output.d_dt_merged.unsafe_ptr(), dtraw.unsafe_ptr(), dt_bias.unsafe_ptr(),
                Int32(b * t_work), Int32(nh), dt_lo, dt_hi,
                grid_dim=(_grid(nh), 1, 1), block_dim=(M2_SSD_BWD_TPB, 1, 1),
            )


def mamba2_merge_dacs_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    yoff: MutPointer[Float32, MutAnyOrigin],
    state: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    mamba2_merge_dacs_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), dst, yoff, state, decay, n_in)


@always_inline
def mamba2_merge_dacs_kernel_cell(gid_: Int,
    dst: MutPointer[Float32, MutAnyOrigin],
    yoff: MutPointer[Float32, MutAnyOrigin],
    state: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    var i = gid_
    mamba2_merge_dacs_cell(i, dst, yoff, state, decay, n_in)


def mamba2_scale_to_dacs_kernel(
    d_dacs_state: MutPointer[Float32, MutAnyOrigin],
    d_scale: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    nc_in: Int32,
    nh_in: Int32,
    q_in: Int32,
):
    mamba2_scale_to_dacs_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_dacs_state, d_scale, dacs, b_in, nc_in, nh_in, q_in)


@always_inline
def mamba2_scale_to_dacs_kernel_cell(gid_: Int,
    d_dacs_state: MutPointer[Float32, MutAnyOrigin],
    d_scale: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    nc_in: Int32,
    nh_in: Int32,
    q_in: Int32,
):
    """Chain dscale through scale=exp(dacs[last]); other q cells stay zero."""
    var row = gid_
    mamba2_scale_to_dacs_cell(row, d_dacs_state, d_scale, dacs, b_in, nc_in, nh_in, q_in)


def mamba2_reverse_chunk_state_kernel(
    d_pass: MutPointer[Float32, MutAnyOrigin],
    d_cstate: MutPointer[Float32, MutAnyOrigin],
    d_scale_product: MutPointer[Float32, MutAnyOrigin],
    d_initial: MutPointer[Float32, MutAnyOrigin],
    direct_d_pass: MutPointer[Float32, MutAnyOrigin],
    d_final: MutPointer[Float32, MutAnyOrigin],
    pass_states: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    mamba2_reverse_chunk_state_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), d_pass, d_cstate, d_scale_product, d_initial, direct_d_pass, d_final, pass_states, dacs, b_in, nh_in, nc_in, q_in)


@always_inline
def mamba2_reverse_chunk_state_kernel_cell(gid_: Int,
    d_pass: MutPointer[Float32, MutAnyOrigin],
    d_cstate: MutPointer[Float32, MutAnyOrigin],
    d_scale_product: MutPointer[Float32, MutAnyOrigin],
    d_initial: MutPointer[Float32, MutAnyOrigin],
    direct_d_pass: MutPointer[Float32, MutAnyOrigin],
    d_final: MutPointer[Float32, MutAnyOrigin],
    pass_states: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    """Reverse S17 with one thread owning one complete chunk chain.

    Forward is ``h_after[c] = fma(scale[c], pass[c], cstate[c])`` and
    ``pass[c+1] = h_after[c]``. Therefore descending c writes
    ``d_cstate[c] = carry`` and
    ``d_pass[c] = fma(scale[c], carry, direct[c])``. The fused join and
    descending direction are the pinned recurrence, not an execution choice.
    """
    var cell = gid_
    mamba2_reverse_chunk_state_cell(cell, d_pass, d_cstate, d_scale_product, d_initial, direct_d_pass, d_final, pass_states, dacs, b_in, nh_in, nc_in, q_in)


def mamba2_reverse_chunk_state_into(
    ctx: DeviceContext,
    mut output: Mamba2SSDBackwardState,
    mut d_final: DeviceBuffer[DType.float32],
    mut pass_states: DeviceBuffer[DType.float32],
    mut dacs: DeviceBuffer[DType.float32],
    b: Int,
    nh: Int,
    nc: Int,
    qv: Int,
) raises:
    """Enqueue the reverse inter-chunk recurrence; all buffers caller-owned."""
    var chains = b * nh * M2_HEADDIM * M2_D_STATE
    if chains < 1 or nc < 1:
        return
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l25_a0 = output.d_pass.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a1 = output.d_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a2 = output.d_scale_product.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a3 = output.d_initial.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a4 = output.direct_d_pass.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a5 = d_final.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a6 = pass_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a7 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l25_a8 = Int32(b)
        var _l25_a9 = Int32(nh)
        var _l25_a10 = Int32(nc)
        var _l25_a11 = Int32(qv)
        def _launch_25(gid_: Int) {imm _l25_a0, imm _l25_a1, imm _l25_a2, imm _l25_a3, imm _l25_a4, imm _l25_a5, imm _l25_a6, imm _l25_a7, imm _l25_a8, imm _l25_a9, imm _l25_a10, imm _l25_a11}:
            mamba2_reverse_chunk_state_kernel_cell(gid_, _l25_a0, _l25_a1, _l25_a2, _l25_a3, _l25_a4, _l25_a5, _l25_a6, _l25_a7, _l25_a8, _l25_a9, _l25_a10, _l25_a11)
        host_launch(_launch_25, launch_count((_grid(chains), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 8 * nc)
    else:
        ctx.enqueue_function[mamba2_reverse_chunk_state_kernel](
            output.d_pass.unsafe_ptr(),
            output.d_cstate.unsafe_ptr(),
            output.d_scale_product.unsafe_ptr(),
            output.d_initial.unsafe_ptr(),
            output.direct_d_pass.unsafe_ptr(),
            d_final.unsafe_ptr(),
            pass_states.unsafe_ptr(),
            dacs.unsafe_ptr(),
            Int32(b),
            Int32(nh),
            Int32(nc),
            Int32(qv),
            grid_dim=(_grid(chains), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )


def mamba2_reduce_scale_product_into(
    ctx: DeviceContext,
    mut reduction: Mamba2SSDScaleReduction,
    mut state: Mamba2SSDBackwardState,
    mut dacs: DeviceBuffer[DType.float32],
    mut decay: DeviceBuffer[DType.float32],
    b: Int,
    nc: Int,
    nh: Int,
    qv: Int,
) raises:
    """Reduce P*N products into one scale gradient per chunk/head.

    ``d_scale_product`` is row-major `[B,C,H,P,N]`; treating its first three
    axes as GEMM rows makes contracted index `p*N+n`, exactly DEVIATION 1345's
    pinned p-major linearization. GEMM-v1 supplies 64 leaves of 128 and its
    six-level balanced fold. No local reduction spelling exists here.
    """
    var rows = b * nc * nh
    if rows < 1:
        return
    comptime pn = M2_HEADDIM * M2_D_STATE
    identical_gemm_into(
        ctx,
        reduction.d_scale,
        state.d_scale_product,
        reduction.ones_pn,
        reduction.workspace,
        rows,
        1,
        pn,
        OP_NN,
    )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l26_a0 = reduction.d_dacs_state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l26_a1 = reduction.d_scale.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l26_a2 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l26_a3 = Int32(b)
        var _l26_a4 = Int32(nc)
        var _l26_a5 = Int32(nh)
        var _l26_a6 = Int32(qv)
        def _launch_26(gid_: Int) {imm _l26_a0, imm _l26_a1, imm _l26_a2, imm _l26_a3, imm _l26_a4, imm _l26_a5, imm _l26_a6}:
            mamba2_scale_to_dacs_kernel_cell(gid_, _l26_a0, _l26_a1, _l26_a2, _l26_a3, _l26_a4, _l26_a5, _l26_a6)
        host_launch(_launch_26, launch_count((_grid(rows), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 40)
    else:
        ctx.enqueue_function[mamba2_scale_to_dacs_kernel](
            reduction.d_dacs_state.unsafe_ptr(),
            reduction.d_scale.unsafe_ptr(),
            dacs.unsafe_ptr(),
            Int32(b),
            Int32(nc),
            Int32(nh),
            Int32(qv),
            grid_dim=(_grid(rows), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l27_a0 = reduction.d_dacs_decay.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l27_a1 = state.d_decay_cstate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l27_a2 = decay.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l27_a3 = Int32(rows)
        var _l27_a4 = Int32(qv)
        def _launch_27(gid_: Int) {imm _l27_a0, imm _l27_a1, imm _l27_a2, imm _l27_a3, imm _l27_a4}:
            mamba2_decay_to_dacs_kernel_cell(gid_, _l27_a0, _l27_a1, _l27_a2, _l27_a3, _l27_a4)
        host_launch(_launch_27, launch_count((_grid(rows), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 4 * qv)
    else:
        ctx.enqueue_function[mamba2_decay_to_dacs_kernel](
            reduction.d_dacs_decay.unsafe_ptr(), state.d_decay_cstate.unsafe_ptr(),
            decay.unsafe_ptr(), Int32(rows), Int32(qv),
            grid_dim=(_grid(rows), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
    var dacs_cells = rows * qv
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l28_a0 = reduction.d_dacs_total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l28_a1 = state.d_dacs_yoff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l28_a2 = reduction.d_dacs_state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l28_a3 = reduction.d_dacs_decay.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l28_a4 = Int32(dacs_cells)
        def _launch_28(gid_: Int) {imm _l28_a0, imm _l28_a1, imm _l28_a2, imm _l28_a3, imm _l28_a4}:
            mamba2_merge_dacs_kernel_cell(gid_, _l28_a0, _l28_a1, _l28_a2, _l28_a3, _l28_a4)
        host_launch(_launch_28, launch_count((_grid(dacs_cells), 1, 1), (M2_SSD_BWD_TPB, 1, 1)), 8)
    else:
        ctx.enqueue_function[mamba2_merge_dacs_kernel](
            reduction.d_dacs_total.unsafe_ptr(), state.d_dacs_yoff.unsafe_ptr(),
            reduction.d_dacs_state.unsafe_ptr(), reduction.d_dacs_decay.unsafe_ptr(),
            Int32(dacs_cells),
            grid_dim=(_grid(dacs_cells), 1, 1),
            block_dim=(M2_SSD_BWD_TPB, 1, 1),
        )
