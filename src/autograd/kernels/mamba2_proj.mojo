# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Routing, workspace sizing, and topology declarations for Mamba-2 backward."""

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
from mamba.checks.mamba2_fixture import (
    M2_CHUNK_SIZE,
    M2_D_CONV,
    M2_D_STATE,
    M2_HEADDIM,
    Mamba2Dims,
)



comptime SAB_BWD2_PROJ_SWAP = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_BWD_PROJ_SWAP"
]()
comptime SAB_BWD2_WS_FROM_FORWARD = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_BWD_WS_FROM_FORWARD"
]()
comptime SAB_BWD2_DD_TOKENS_FIRST = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_BWD_DD_TOKENS_FIRST"
]()
comptime SAB_BWD2_CONV_TAP_SLOT = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_BWD_CONV_TAP_SLOT"
]()

comptime ANY_BWD2_SABOTAGE = (
    SAB_BWD2_PROJ_SWAP
    or SAB_BWD2_WS_FROM_FORWARD
    or SAB_BWD2_DD_TOKENS_FIRST
    or SAB_BWD2_CONV_TAP_SLOT
)


def mamba2_backward_sabotage_name() -> String:
    """Which sabotage this binary compiled with, for a check's banner. A check must print THIS, plus `gemm_backward_sabotage_name()`, plus the forward block's and the SSD core's own sabotage names, because a backward binary can carry a forward sabotage and a gemm sabotage as well and a banner naming only one of them mislabels the run."""
    comptime if SAB_BWD2_PROJ_SWAP:
        return String("BWD2_PROJ_SWAP")
    comptime if SAB_BWD2_WS_FROM_FORWARD:
        return String("BWD2_WS_FROM_FORWARD")
    comptime if SAB_BWD2_DD_TOKENS_FIRST:
        return String("BWD2_DD_TOKENS_FIRST")
    comptime if SAB_BWD2_CONV_TAP_SLOT:
        return String("BWD2_CONV_TAP_SLOT")
    return String("none")


comptime PROJ2_IN = 0
comptime PROJ2_OUT = 1

comptime PROJ2_COUNT = 2


def mamba2_proj_name(which: Int) -> String:
    if which == PROJ2_IN:
        return String("in_proj")
    if which == PROJ2_OUT:
        return String("out_proj")
    return String("?")


def mamba2_proj_forward_call(
    which: Int, dims: Mamba2Dims, m: Int
) -> Tuple[Int, Int, Int, Int]:
    """`(op, m, n, k)` of the FORWARD projection, from the block's dimensions."""
    var dm = dims.d_model
    var di = dims.d_inner
    if which == PROJ2_IN:
        return (OP_NT, m, dims.d_in_proj(), dm)
    return (OP_NT, m, dm, di)


def mamba2_backward_proj_a_into(
    ctx: DeviceContext,
    mut d_input: DeviceBuffer[DType.float32],
    mut d_output: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: Mamba2Dims,
    m: Int,
) raises:
    """The ACTIVATION gradient of projection `which`, into `d_input`. `ws` must hold at least `mamba2_backward_proj_a_workspace_max_floats(which, dims, m)` floats."""
    var fwd = mamba2_proj_forward_call(which, dims, m)
    comptime if SAB_BWD2_PROJ_SWAP:
        identical_gemm_backward_b_into(
            ctx, d_input, d_output, weight, ws, fwd[1], fwd[2], fwd[3], fwd[0]
        )
        return
    identical_gemm_backward_a_into(
        ctx, d_input, d_output, weight, ws, fwd[1], fwd[2], fwd[3], fwd[0]
    )


def mamba2_backward_proj_b_into(
    ctx: DeviceContext,
    mut d_weight: DeviceBuffer[DType.float32],
    mut d_output: DeviceBuffer[DType.float32],
    mut input_stage: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: Mamba2Dims,
    m: Int,
) raises:
    """The WEIGHT gradient of projection `which`, into `d_weight`. ASYNCHRONOUS, caller-owned buffers."""
    var fwd = mamba2_proj_forward_call(which, dims, m)
    comptime if SAB_BWD2_PROJ_SWAP:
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



comptime RED2_D = 0
comptime RED2_DT_BIAS = 1
comptime RED2_A_LOG = 2
comptime RED2_CONV_BIAS = 3
comptime RED2_CONV_W_TAP0 = 4
comptime RED2_CONV_W_TAP3 = 7
comptime RED2_NORM_W = 8
comptime RED2_GNORM_W = 9

comptime RED2_COUNT = 10


def mamba2_reduction_width(which: Int, dims: Mamba2Dims) -> Int:
    """`W`, the length of the reduced vector."""
    if which == RED2_NORM_W:
        return dims.d_model
    if which == RED2_GNORM_W:
        return dims.d_inner
    if which == RED2_CONV_BIAS or (
        which >= RED2_CONV_W_TAP0 and which <= RED2_CONV_W_TAP3
    ):
        return dims.conv_dim()
    return dims.nheads


def mamba2_reduction_tap(which: Int) -> Int:
    """The conv tap index `k` a `RED2_CONV_W_*` id writes, or `-1`. The gate must assert the fixture is asymmetric before counting this arm as covered."""
    if which < RED2_CONV_W_TAP0 or which > RED2_CONV_W_TAP3:
        return -1
    var k = which - RED2_CONV_W_TAP0
    comptime if SAB_BWD2_CONV_TAP_SLOT:
        return (M2_D_CONV - 1) - k
    return k


def mamba2_backward_reduce_into(
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    mut src: DeviceBuffer[DType.float32],
    mut ones: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    which: Int,
    dims: Mamba2Dims,
    m: Int,
) raises:
    """`output[w] = sum over the M rows of src[M, W]`, as a v1 `OP_NN` at `(1, W, M)`. For a `RED2_CONV_W_*` id the caller writes into `output[d * M2_D_CONV + mamba2_reduction_tap(which)]` for each `d`, since the conv weight is `[CD, D_CONV]` row-major and this launcher writes a CONTIGUOUS `[W]` vector."""
    identical_gemm_backward_bias_into(
        ctx, output, src, ones, ws, m, mamba2_reduction_width(which, dims)
    )


def mamba2_backward_ones_floats(m: Int) -> Int:
    """How long the shared ones vector is."""
    return identical_gemm_backward_bias_ones_floats(m)



comptime CELL2_DE18 = 0  #: C20, `de18[i,h] = sum_p dY_off * dot18`
comptime CELL2_DH_PREV = 1  #: C22, `dh_prev = sum_i d_dot18 * C`
comptime CELL2_DBDEC = 2  #: C27, `dBdec = sum_p dcstate * X_d`
comptime CELL2_DXD_16 = 3  #: C28, `dX_d_16 = sum_n dcstate * B_decay`
comptime CELL2_DDECAY = 4  #: C29, `ddecay = sum_n dBdec * B`
comptime CELL2_DM = 5  #: C33, `dM[i,j,h] = sum_p dY_diag * X_d[j]`
comptime CELL2_DXD_14 = 6  #: C34, the TRANSPOSED mask, DEVIATION 1346
comptime CELL2_DC_12 = 7  #: C38, `dC_12[i,n] = sum_j dG * B[j,n]`
comptime CELL2_DB_12 = 8  #: C39, `dB_12[j,n] = sum_i dG * C[i,n]`
comptime CELL2_DDT_X = 9  #: C44, `ddt_x[l,h] = sum_p dX_d * x`
comptime CELL2_DSCALE = 10  #: C24, DEVIATION 1345, the longest crossing fold
comptime CELL2_DD_INNER = 11  #: DEVIATION 1344's inner fold over headdim

def mamba2_backward_cell_k(which: Int) -> Int:
    """The CONTRACTED LENGTH of one intra-chunk backward cell."""
    if which == CELL2_DE18:
        return M2_HEADDIM
    if which == CELL2_DH_PREV:
        return M2_CHUNK_SIZE
    if which == CELL2_DBDEC:
        return M2_HEADDIM
    if which == CELL2_DXD_16:
        return M2_D_STATE
    if which == CELL2_DDECAY:
        return M2_D_STATE
    if which == CELL2_DM:
        return M2_HEADDIM
    if which == CELL2_DXD_14:
        return M2_CHUNK_SIZE
    if which == CELL2_DC_12:
        return M2_CHUNK_SIZE
    if which == CELL2_DB_12:
        return M2_CHUNK_SIZE
    if which == CELL2_DDT_X:
        return M2_HEADDIM
    if which == CELL2_DSCALE:
        return M2_HEADDIM * M2_D_STATE
    if which == CELL2_DD_INNER:
        return M2_HEADDIM
    return 0


def mamba2_backward_proj_a_workspace_max_floats(
    which: Int, dims: Mamba2Dims, m: Int
) -> Int:
    var fwd = mamba2_proj_forward_call(which, dims, m)
    comptime if SAB_BWD2_WS_FROM_FORWARD:
        return identical_gemm_workspace_max_floats(fwd[1], fwd[2], fwd[3])
    return identical_gemm_backward_a_workspace_max_floats(
        fwd[0], fwd[1], fwd[2], fwd[3]
    )


def mamba2_backward_proj_b_workspace_max_floats(
    which: Int, dims: Mamba2Dims, m: Int
) -> Int:
    """The `dB` sizing, and the one most likely to surprise, because `k'` is the token count and a plan chosen at one batch size is not the plan chosen at another."""
    var fwd = mamba2_proj_forward_call(which, dims, m)
    comptime if SAB_BWD2_WS_FROM_FORWARD:
        return identical_gemm_workspace_max_floats(fwd[1], fwd[2], fwd[3])
    return identical_gemm_backward_b_workspace_max_floats(
        fwd[0], fwd[1], fwd[2], fwd[3]
    )


def mamba2_backward_reduce_workspace_max_floats(
    which: Int, dims: Mamba2Dims, m: Int
) -> Int:
    return identical_gemm_backward_bias_workspace_max_floats(
        m, mamba2_reduction_width(which, dims)
    )


comptime B2T1_SCALE_INDEX_OFFSET = 1
comptime B2T3_SITES = 3
comptime B2T3_H_FOLD_IS_ONE_LEAF_BELOW_DMODEL = 4096
comptime B2T3_DI_TREE_NEEDS_DMODEL_AT_LEAST = 128

comptime B2_JOIN_SITES = 5
comptime B2T7_SITES = 2
comptime TOPO2_T1_CHUNK = 0
comptime TOPO2_T3_SHARED = 1
comptime TOPO2_M2_1_DD = 2
comptime TOPO2_M2_2_DSCALE = 3
comptime TOPO2_M2_3_TRANSPOSED = 4
comptime TOPO2_M2_4_SEGSUM = 5
comptime TOPO2_M2_5_CUMSUM = 6
comptime TOPO2_M2_6_CLAMP = 7
comptime TOPO2_JOIN = 8
comptime TOPO2_T7_NORM = 9
comptime TOPO2_T8_ABSORB = 10

def mamba2_backward_topology_name(which: Int) -> String:
    if which == TOPO2_T1_CHUNK:
        return String("T1@chunks 1342 reverse chunk recurrence")
    if which == TOPO2_T3_SHARED:
        return String("T3 1343 shared-channel fold, di and H")
    if which == TOPO2_M2_1_DD:
        return String("M2-1 1344 dD, headdim then tokens")
    if which == TOPO2_M2_2_DSCALE:
        return String("M2-2 1345 dscale_c at k = P*N")
    if which == TOPO2_M2_3_TRANSPOSED:
        return String("M2-3 1346 transposed mask at full Q")
    if which == TOPO2_M2_4_SEGSUM:
        return String("M2-4 1347 segsum rectangle, prefix then suffix")
    if which == TOPO2_M2_5_CUMSUM:
        return String("M2-5 1348 in-chunk suffix cumsum")
    if which == TOPO2_M2_6_CLAMP:
        return String("M2-6 1349 clamp derivative, total-order mask")
    if which == TOPO2_JOIN:
        return String("JOIN 1350 ascending seam order, 5 sites")
    if which == TOPO2_T7_NORM:
        return String("T7 1351 RMSNorm backward, 2 sites")
    if which == TOPO2_T8_ABSORB:
        return String("T8 1352 residual absorption")
    return String("?")

