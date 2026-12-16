# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Routing, workspace sizing, and topology declarations for Mamba-1 backward."""

# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN=1 (NN34 affine_prefix: profile/state/branches in this file; LOSER avg 2.30x mamba1-forward) deleted 2026-10-11 by 291629888; code recoverable at 291629888^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN_1.patch
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys.compile import is_defined

from gemm.contract import OP_NT
from gemm.neural_dispatch import identical_gemm_workspace_max_floats
from gemm.neural_backward import (
    gemm_backward_a_call,
    gemm_backward_b_call,
    gemm_backward_call_name,
    identical_gemm_backward_a_into,
    identical_gemm_backward_a_workspace_max_floats,
    identical_gemm_backward_b_into,
    identical_gemm_backward_b_workspace_max_floats,
    identical_gemm_backward_bias_into,
    identical_gemm_backward_bias_ones_floats,
    identical_gemm_backward_bias_workspace_max_floats,
)
from mamba.checks.mamba_fixture import D_CONV, D_STATE, MambaDims

from autograd.kernels.mamba1_scan import (
    bwd_da_partial_floats,
    bwd_dh_floats,
    bwd_h_checkpoint_floats,
    mamba_backward_scan_sabotage_name,
    mamba_bwd_da_into,
    mamba_bwd_da_log_into,
    mamba_bwd_dbc_into,
    mamba_bwd_param_fold_into,
    selective_scan_bwd_scan_into,
    selective_scan_checkpoint_fn,
)
from autograd.kernels.mamba1 import (
    mamba_backward_block_sabotage_name,
    mamba_bwd_concat_p_into,
    mamba_bwd_concat_xp_into,
    mamba_bwd_conv_tap_product_into,
    mamba_bwd_ddtp_into,
    mamba_bwd_dhin_into,
    mamba_bwd_du_join_into,
    mamba_bwd_gate_into,
    mamba_bwd_norm_into,
)



comptime SAB_BWD_PROJ_SWAP = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_BWD_PROJ_SWAP"
]()
comptime SAB_BWD_WS_FROM_FORWARD = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_BWD_WS_FROM_FORWARD"
]()
comptime SAB_BWD_CONV_TAP_SLOT = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_BWD_CONV_TAP_SLOT"
]()

comptime ANY_BWD_SABOTAGE = (
    SAB_BWD_PROJ_SWAP or SAB_BWD_WS_FROM_FORWARD or SAB_BWD_CONV_TAP_SLOT
)


def mamba_backward_sabotage_name() -> String:
    """Which sabotage this binary compiled with, for a check's banner. A check must print THIS, plus `gemm_backward_sabotage_name()`, plus `mamba_block_sabotage_name()` and `mamba_scan_sabotage_name()`, because a backward binary can carry a forward sabotage and a gemm sabotage as well and a banner naming only one of the four mislabels the run."""
    comptime if SAB_BWD_PROJ_SWAP:
        return String("BWD_PROJ_SWAP")
    comptime if SAB_BWD_WS_FROM_FORWARD:
        return String("BWD_WS_FROM_FORWARD")
    comptime if SAB_BWD_CONV_TAP_SLOT:
        return String("BWD_CONV_TAP_SLOT")
    return String("none")


comptime PROJ_IN = 0
comptime PROJ_X = 1
comptime PROJ_DT = 2
comptime PROJ_OUT = 3

comptime PROJ_COUNT = 4


def mamba_proj_name(which: Int) -> String:
    if which == PROJ_IN:
        return String("in_proj")
    if which == PROJ_X:
        return String("x_proj")
    if which == PROJ_DT:
        return String("dt_proj")
    if which == PROJ_OUT:
        return String("out_proj")
    return String("?")


def mamba_proj_forward_call(
    which: Int, dims: MambaDims, m: Int
) -> Tuple[Int, Int, Int, Int]:
    """`(op, m, n, k)` of the FORWARD projection, from the block's dimensions. It reads `which`, the three dimensions and `m`, and nothing else, so a backward call at any shape gets a deterministic plan for the same reason a forward one does."""
    var dm = dims.d_model
    var di = dims.d_inner
    var r = dims.dt_rank
    var xr = dims.x_proj_rows()
    if which == PROJ_IN:
        return (OP_NT, m, 2 * di, dm)
    if which == PROJ_X:
        return (OP_NT, m, xr, di)
    if which == PROJ_DT:
        return (OP_NT, m, di, r)
    return (OP_NT, m, dm, di)


def mamba_backward_proj_a_into(
    ctx: DeviceContext,
    mut d_input: DeviceBuffer[DType.float32],
    mut d_output: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: MambaDims,
    m: Int,
) raises:
    """The ACTIVATION gradient of projection `which`, into `d_input`. `ws` must hold at least `mamba_backward_proj_a_workspace_max_floats(which, dims, m)` floats."""
    var fwd = mamba_proj_forward_call(which, dims, m)
    comptime if SAB_BWD_PROJ_SWAP:
        identical_gemm_backward_b_into(
            ctx, d_input, d_output, weight, ws, fwd[1], fwd[2], fwd[3], fwd[0]
        )
        return
    identical_gemm_backward_a_into(
        ctx, d_input, d_output, weight, ws, fwd[1], fwd[2], fwd[3], fwd[0]
    )


def mamba_backward_proj_b_into(
    ctx: DeviceContext,
    mut d_weight: DeviceBuffer[DType.float32],
    mut d_output: DeviceBuffer[DType.float32],
    mut input_stage: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: MambaDims,
    m: Int,
) raises:
    """The WEIGHT gradient of projection `which`, into `d_weight`. ASYNCHRONOUS, caller-owned buffers."""
    var fwd = mamba_proj_forward_call(which, dims, m)
    comptime if SAB_BWD_PROJ_SWAP:
        identical_gemm_backward_a_into(
            ctx,
            d_weight,
            d_output,
            input_stage,
            ws,
            fwd[1],
            fwd[2],
            fwd[3],
            fwd[0],
        )
        return
    identical_gemm_backward_b_into(
        ctx,
        d_weight,
        d_output,
        input_stage,
        ws,
        fwd[1],
        fwd[2],
        fwd[3],
        fwd[0],
    )



comptime RED_D = 0
comptime RED_DT_BIAS = 1
comptime RED_CONV_BIAS = 2
comptime RED_CONV_W_TAP0 = 3
comptime RED_CONV_W_TAP1 = 4
comptime RED_CONV_W_TAP2 = 5
comptime RED_CONV_W_TAP3 = 6
comptime RED_NORM_W = 7

comptime RED_COUNT = 8


def mamba_reduction_width(which: Int, dims: MambaDims) -> Int:
    """`W`, the length of the reduced vector."""
    if which == RED_NORM_W:
        return dims.d_model
    return dims.d_inner


def mamba_reduction_tap(which: Int) -> Int:
    """The conv tap index `k` a `RED_CONV_W_*` id writes, or `-1`. Gate MB1 must assert the fixture is asymmetric before counting this arm as covered."""
    if which < RED_CONV_W_TAP0 or which > RED_CONV_W_TAP3:
        return -1
    var k = which - RED_CONV_W_TAP0
    comptime if SAB_BWD_CONV_TAP_SLOT:
        return (D_CONV - 1) - k
    return k


def mamba_backward_reduce_into(
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    mut src: DeviceBuffer[DType.float32],
    mut ones: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: MambaDims,
    m: Int,
) raises:
    """`output[w] = sum over the M rows of src[M, W]`, as a v1 `OP_NN` at `(1, W, M)`. For a `RED_CONV_W_*` id the caller writes into `output[d * D_CONV + mamba_reduction_tap(which)]` for each `d`, since the conv weight is `[d_inner, D_CONV]` row-major, and this launcher writes a CONTIGUOUS `[W]` vector."""
    identical_gemm_backward_bias_into(
        ctx, output, src, ones, ws, m, mamba_reduction_width(which, dims)
    )


def mamba_backward_proj_a_workspace_max_floats(
    which: Int, dims: MambaDims, m: Int
) -> Int:
    var fwd = mamba_proj_forward_call(which, dims, m)
    comptime if SAB_BWD_WS_FROM_FORWARD:
        return identical_gemm_workspace_max_floats(fwd[1], fwd[2], fwd[3])
    return identical_gemm_backward_a_workspace_max_floats(
        fwd[0], fwd[1], fwd[2], fwd[3]
    )


def mamba_backward_proj_b_workspace_max_floats(
    which: Int, dims: MambaDims, m: Int
) -> Int:
    """The `dB` sizing, and the one most likely to surprise, because `k'` is the token count and a plan chosen at one batch size is not the plan chosen at another."""
    var fwd = mamba_proj_forward_call(which, dims, m)
    comptime if SAB_BWD_WS_FROM_FORWARD:
        return identical_gemm_workspace_max_floats(fwd[1], fwd[2], fwd[3])
    return identical_gemm_backward_b_workspace_max_floats(
        fwd[0], fwd[1], fwd[2], fwd[3]
    )


def mamba_backward_reduce_workspace_max_floats(
    which: Int, dims: MambaDims, m: Int
) -> Int:
    return identical_gemm_backward_bias_workspace_max_floats(
        m, mamba_reduction_width(which, dims)
    )


def mamba_backward_workspace_max_floats(dims: MambaDims, m: Int) -> Int:
    """ONE number a backward pass can allocate once and reuse for all fourteen routed calls at this shape."""
    var w = 1
    for i in range(PROJ_COUNT):
        var wa = mamba_backward_proj_a_workspace_max_floats(i, dims, m)
        if wa > w:
            w = wa
        var wb = mamba_backward_proj_b_workspace_max_floats(i, dims, m)
        if wb > w:
            w = wb
    for i in range(RED_COUNT):
        var wr = mamba_backward_reduce_workspace_max_floats(i, dims, m)
        if wr > w:
            w = wr
    return w



comptime T1_DA_INDEX_OFFSET = 1

comptime T5_SEED_IS_POSITIVE_ZERO = True
comptime TOPO_T1 = 0
comptime TOPO_T2 = 1
comptime TOPO_T3 = 2
comptime TOPO_T4 = 3
comptime TOPO_T5 = 4
comptime TOPO_T6 = 5
comptime TOPO_T7 = 6
comptime TOPO_T8 = 7
comptime TOPO_S14B = 8
comptime TOPO_COUNT = 9


def mamba_backward_topology_site(which: Int) -> String:
    """`"T1 file::function"`, the kernel that implements one declaration."""
    if which == TOPO_T1:
        return String(
            "T1 autograd/kernels/mamba1_scan.mojo"
            "::selective_scan_bwd_scan_kernel"
        )
    if which == TOPO_T2:
        return String(
            "T2 autograd/kernels/mamba1_scan.mojo"
            "::selective_scan_checkpoint_kernel (producer),"
            " ::selective_scan_bwd_scan_kernel (reader)"
        )
    if which == TOPO_T3:
        return String(
            "T3 autograd/kernels/mamba1_scan.mojo"
            "::mamba_bwd_dbc_kernel"
        )
    if which == TOPO_T4:
        return String(
            "T4 autograd/kernels/mamba1_scan.mojo"
            "::mamba_bwd_da_partial_kernel"
        )
    if which == TOPO_T5:
        return String(
            "T5 autograd/kernels/mamba1_scan.mojo"
            "::mamba_bwd_param_fold_kernel"
        )
    if which == TOPO_T6:
        return String(
            "T6 mamba/impl/modeling/"
            "modeling_mamba_backward.mojo::mamba_bwd_du_join_kernel"
        )
    if which == TOPO_T7:
        return String(
            "T7 mamba/impl/modeling/"
            "modeling_mamba_backward.mojo::mamba_bwd_norm_kernel"
        )
    if which == TOPO_T8:
        return String(
            "T8 mamba/impl/modeling/"
            "modeling_mamba_backward.mojo::mamba_bwd_norm_kernel (the final"
            " store; THE ABSORPTION SITE)"
        )
    if which == TOPO_S14B:
        return String(
            "S14b mamba/impl/modeling/"
            "modeling_mamba_backward.mojo::mamba_bwd_ddtp_kernel"
        )
    return String("?")

