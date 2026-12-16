# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Routing, workspace sizing, and topology declarations for Mamba-3 backward."""

from checks.numerics import identical_mul
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys.compile import is_defined

from gemm.contract import OP_NN, OP_NT, contract_leaf_size, leaf_count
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
from mamba.checks.mamba3_fixture import (
    M3_CHUNK_SIZE,
    M3_D_STATE,
    M3_HEADDIM,
    M3_NUM_ROPE_ANGLES,
    Mamba3Dims,
)



comptime SAB_BWD3_PROJ_SWAP = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_BWD_PROJ_SWAP"
]()
comptime SAB_BWD3_WS_FROM_FORWARD = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_BWD_WS_FROM_FORWARD"
]()
comptime SAB_BWD3_ROTATE_HALF_SPLIT = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_BWD_ROTATE_HALF_SPLIT"
]()
comptime SAB_BWD3_BIAS_WIDTH_HEADS_ONLY = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_BWD_BIAS_WIDTH_HEADS_ONLY"
]()

comptime ANY_BWD3_SABOTAGE = (
    SAB_BWD3_PROJ_SWAP
    or SAB_BWD3_WS_FROM_FORWARD
    or SAB_BWD3_ROTATE_HALF_SPLIT
    or SAB_BWD3_BIAS_WIDTH_HEADS_ONLY
)


def mamba3_backward_sabotage_name() -> String:
    """Which sabotage this binary compiled with, for a check's banner. A check must print THIS, plus `gemm_backward_sabotage_name()`, plus the forward block's and the SISO core's own names, because a backward binary can carry a forward sabotage and a gemm sabotage as well."""
    comptime if SAB_BWD3_PROJ_SWAP:
        return String("BWD3_PROJ_SWAP")
    comptime if SAB_BWD3_WS_FROM_FORWARD:
        return String("BWD3_WS_FROM_FORWARD")
    comptime if SAB_BWD3_ROTATE_HALF_SPLIT:
        return String("BWD3_ROTATE_HALF_SPLIT")
    comptime if SAB_BWD3_BIAS_WIDTH_HEADS_ONLY:
        return String("BWD3_BIAS_WIDTH_HEADS_ONLY")
    return String("none")


comptime PROJ3_IN = 0
comptime PROJ3_OUT = 1

comptime PROJ3_COUNT = 2


def mamba3_proj_name(which: Int) -> String:
    if which == PROJ3_IN:
        return String("in_proj")
    if which == PROJ3_OUT:
        return String("out_proj")
    return String("?")


def mamba3_proj_forward_call(
    which: Int, dims: Mamba3Dims, m: Int
) -> Tuple[Int, Int, Int, Int]:
    """`(op, m, n, k)` of the FORWARD projection, from the block's dimensions."""
    var dm = dims.d_model
    var di = dims.d_inner
    if which == PROJ3_IN:
        return (OP_NT, m, dims.d_in_proj(), dm)
    return (OP_NT, m, dm, di)


def mamba3_backward_proj_a_into(
    ctx: DeviceContext,
    mut d_input: DeviceBuffer[DType.float32],
    mut d_output: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: Mamba3Dims,
    m: Int,
) raises:
    """The ACTIVATION gradient of projection `which`, into `d_input`. ASYNCHRONOUS, caller-owned buffers, `[[mojo-buffer-freed-at-last-use]]`."""
    var fwd = mamba3_proj_forward_call(which, dims, m)
    comptime if SAB_BWD3_PROJ_SWAP:
        identical_gemm_backward_b_into(
            ctx, d_input, d_output, weight, ws, fwd[1], fwd[2], fwd[3], fwd[0]
        )
        return
    identical_gemm_backward_a_into(
        ctx, d_input, d_output, weight, ws, fwd[1], fwd[2], fwd[3], fwd[0]
    )


def mamba3_backward_proj_b_into(
    ctx: DeviceContext,
    mut d_weight: DeviceBuffer[DType.float32],
    mut d_output: DeviceBuffer[DType.float32],
    mut input_stage: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: Mamba3Dims,
    m: Int,
) raises:
    """The WEIGHT gradient of projection `which`, into `d_weight`. ASYNCHRONOUS, caller-owned buffers."""
    var fwd = mamba3_proj_forward_call(which, dims, m)
    comptime if SAB_BWD3_PROJ_SWAP:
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



comptime RED3_D = 0
comptime RED3_DT_BIAS = 1
comptime RED3_BNORM_W = 2
comptime RED3_CNORM_W = 3
comptime RED3_B_BIAS = 4
comptime RED3_C_BIAS = 5
comptime RED3_NORM_W = 6

comptime RED3_COUNT = 7


def mamba3_bias_reduction_width(dims: Mamba3Dims) -> Int:
    """`H * N`, the width of one `[H, N]` bias plane reduced over tokens."""
    comptime if SAB_BWD3_BIAS_WIDTH_HEADS_ONLY:
        return dims.nheads
    return dims.nheads * M3_D_STATE


def mamba3_reduction_width(which: Int, dims: Mamba3Dims) -> Int:
    """`W`, the length of the reduced vector."""
    if which == RED3_NORM_W:
        return dims.d_model
    if which == RED3_BNORM_W or which == RED3_CNORM_W:
        return M3_D_STATE
    if which == RED3_B_BIAS or which == RED3_C_BIAS:
        return mamba3_bias_reduction_width(dims)
    return dims.nheads


def mamba3_backward_reduce_into(
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    mut src: DeviceBuffer[DType.float32],
    mut ones: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: Mamba3Dims,
    m: Int,
) raises:
    """`output[w] = sum over the M rows of src[M, W]`, as a v1 `OP_NN` at `(1, W, M)`. ASYNCHRONOUS, caller-owned buffers, INCLUDING `ones` and `src`."""
    identical_gemm_backward_bias_into(
        ctx, output, src, ones, ws, m, mamba3_reduction_width(which, dims)
    )


def mamba3_backward_ones_floats(m: Int) -> Int:
    """How long the shared ones vector is."""
    return identical_gemm_backward_bias_ones_floats(m)




comptime CELL3_DCOEF = 0  #: D10, `dcoef[i,h] = sum_p dY * v`; serves dD too
comptime CELL3_DE17 = 1  #: D15, `de17[i,h] = sum_p dY_pre * dot17`
comptime CELL3_DQ_ROT_17 = 2  #: D16, `dq_rot = sum_p d_dot17 * h`
comptime CELL3_DH_IN_17 = 3  #: D17, `dh_in = sum_i d_dot17 * q_rot`
comptime CELL3_DM = 4  #: D18, `dM[i,j,h] = sum_p dY_pre * v[j]`
comptime CELL3_DV_16 = 5  #: D19, TRANSPOSED STRICT mask
comptime CELL3_DQ_ROT_16 = 6  #: D23, `dq_rot = sum_j ds * k_scaled`
comptime CELL3_DK_SCALED_16 = 7  #: D24, TRANSPOSED STRICT mask
comptime CELL3_DSCALE_C = 8  #: D26, the ONLY multi-leaf cell in this backward
comptime CELL3_DK_SCALED_20 = 9  #: D29, `sum_p dincr * v_dec`
comptime CELL3_DV_DEC = 10  #: D30, `sum_n dincr * k_scaled`
comptime CELL3_D_DREV = 11  #: D32, `sum_p dv_dec * v`
comptime CELL3_DSCALE_15 = 12  #: D38, `dscale[i,h] = sum_n dk_scaled * k_rot`
comptime CELL3_DDT_10 = 13  #: D71, `ddt_10[t,h] = sum_r d_inc * a`

def mamba3_backward_cell_k(which: Int) -> Int:
    """The CONTRACTED LENGTH of one backward cell."""
    if which == CELL3_DCOEF:
        return M3_HEADDIM
    if which == CELL3_DE17:
        return M3_HEADDIM
    if which == CELL3_DQ_ROT_17:
        return M3_HEADDIM
    if which == CELL3_DH_IN_17:
        return M3_CHUNK_SIZE
    if which == CELL3_DM:
        return M3_HEADDIM
    if which == CELL3_DV_16:
        return M3_CHUNK_SIZE
    if which == CELL3_DQ_ROT_16:
        return M3_CHUNK_SIZE
    if which == CELL3_DK_SCALED_16:
        return M3_CHUNK_SIZE
    if which == CELL3_DSCALE_C:
        return M3_HEADDIM * M3_D_STATE
    if which == CELL3_DK_SCALED_20:
        return M3_HEADDIM
    if which == CELL3_DV_DEC:
        return M3_D_STATE
    if which == CELL3_D_DREV:
        return M3_HEADDIM
    if which == CELL3_DSCALE_15:
        return M3_D_STATE
    if which == CELL3_DDT_10:
        return M3_NUM_ROPE_ANGLES
    return 0


def mamba3_backward_proj_a_workspace_max_floats(
    which: Int, dims: Mamba3Dims, m: Int
) -> Int:
    var fwd = mamba3_proj_forward_call(which, dims, m)
    comptime if SAB_BWD3_WS_FROM_FORWARD:
        return identical_gemm_workspace_max_floats(fwd[1], fwd[2], fwd[3])
    return identical_gemm_backward_a_workspace_max_floats(
        fwd[0], fwd[1], fwd[2], fwd[3]
    )


def mamba3_backward_proj_b_workspace_max_floats(
    which: Int, dims: Mamba3Dims, m: Int
) -> Int:
    """The `dB` sizing, and the one most likely to surprise, because `k'` is the token count and a plan chosen at one batch size is not the plan chosen at another."""
    var fwd = mamba3_proj_forward_call(which, dims, m)
    comptime if SAB_BWD3_WS_FROM_FORWARD:
        return identical_gemm_workspace_max_floats(fwd[1], fwd[2], fwd[3])
    return identical_gemm_backward_b_workspace_max_floats(
        fwd[0], fwd[1], fwd[2], fwd[3]
    )


def mamba3_backward_reduce_workspace_max_floats(
    which: Int, dims: Mamba3Dims, m: Int
) -> Int:
    return identical_gemm_backward_bias_workspace_max_floats(
        m, mamba3_reduction_width(which, dims)
    )


def mamba3_backward_workspace_max_floats(dims: Mamba3Dims, m: Int) -> Int:
    """ONE number a backward pass can allocate once and reuse for all eleven routed calls at this shape."""
    var w = 1
    for i in range(PROJ3_COUNT):
        var wa = mamba3_backward_proj_a_workspace_max_floats(i, dims, m)
        if wa > w:
            w = wa
        var wb = mamba3_backward_proj_b_workspace_max_floats(i, dims, m)
        if wb > w:
            w = wb
    for i in range(RED3_COUNT):
        var wr = mamba3_backward_reduce_workspace_max_floats(i, dims, m)
        if wr > w:
            w = wr
    return w


comptime B3T1_SCALE_INDEX_OFFSET = 1
comptime B3T1_WITNESSED_FROM_L = 129

comptime B3T3_SITES = 2
comptime B3T3_H_FOLD_IS_ONE_LEAF_BELOW_DMODEL = 4096
comptime M3_1_TENSORS = 2
comptime M3_1_EXPRESSIONS_PER_PAIR = 4
comptime B3_JOIN_SITES = 9
comptime B3T7_SITES = 3
comptime TOPO3_T1_CHUNK = 0
comptime TOPO3_T3_HEAD = 1
comptime TOPO3_INHERITED_M2 = 2
comptime TOPO3_M3_1_ROT = 3
comptime TOPO3_M3_2_DTHETA = 4
comptime TOPO3_M3_3_CHAIN = 5
comptime TOPO3_M3_4_SHIFT = 6
comptime TOPO3_M3_5_HEAVY = 7
comptime TOPO3_MOD2PI = 8
comptime TOPO3_JOIN = 9
comptime TOPO3_T7_NORM = 10
comptime TOPO3_T8_ABSORB = 11

def mamba3_backward_topology_name(which: Int) -> String:
    if which == TOPO3_T1_CHUNK:
        return String("T1@chunks 1362 reverse chunk recurrence")
    if which == TOPO3_T3_HEAD:
        return String("T3 1363 head fold at H, after the rotation")
    if which == TOPO3_INHERITED_M2:
        return String("1364 mamba2 backward 1345-1349, inherited")
    if which == TOPO3_M3_1_ROT:
        return String("M3-1 1365 transposed rotation, inner ftz barrier")
    if which == TOPO3_M3_2_DTHETA:
        return String("M3-2 1366 dtheta, collapsed spelling")
    if which == TOPO3_M3_3_CHAIN:
        return String("M3-3 1367 whole-sequence reverse angle chain")
    if which == TOPO3_M3_4_SHIFT:
        return String("M3-4 1368 trapezoid shifted leg, a gather")
    if which == TOPO3_M3_5_HEAVY:
        return String("M3-5 1369 heavy_tail derivative")
    if which == TOPO3_MOD2PI:
        return String("1370 mod2pi Jacobian, a structural copy")
    if which == TOPO3_JOIN:
        return String("JOIN 1371 ascending seam order, 9 sites")
    if which == TOPO3_T7_NORM:
        return String("T7 1372 RMSNorm backward, 3 sites")
    if which == TOPO3_T8_ABSORB:
        return String("T8 1373 residual absorption")
    return String("?")

