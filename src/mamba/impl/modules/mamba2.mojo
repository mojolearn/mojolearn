# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mamba_ssm/modules/mamba2.py::Mamba2.forward`, the non-mem-eff arm
(:209-276), plus `::step` (:278-343) and `::allocate_inference_cache`
(:345-355), state-spaces/mamba `e9594ce`; block order
`Mamba2Block.forward` (transformers d56c55b modeling_mamba2.py:617-631) --
ON THE DEVICE, under profile `mojolearn.identical.mamba2.fp32.v1`
(`mamba/IDENTICAL_MAMBA2_CONTRACT.md`, commit e3b46e95). Arithmetic order is fixed
by that contract; a change needs a DEVIATION. Seams S1-S9 and S20-S22, composed around the SSD core
(`mamba/impl/modules/ssd_minimal.mojo`, S10-S19 + h_last).

THE ENTRY POINT is `mamba2_block_forward`. Prefill is a fresh zero
`Mamba2DeviceState`; the decode step is the SAME function at `l == 1`
carrying the three-piece state (DEVIATION 786: decode is PREFILL
RESUMPTION -- the call rebuilds the open chunk from the buffer and runs
the chunked arithmetic; the carried state is the conv window, the
boundary h and the intra-chunk buffer, contract section 5). ONE spelling
for both paths is what makes gate (d) a theorem the gate verifies. The
reference per-token recurrence (mamba2.py:310-322 /
`selective_state_update_ref`:277-282) rounds differently BY CONSTRUCTION
and is kept in this file ONLY as the required-RED arm
STEP_UPSTREAM_RECURRENCE.

INHERITED MACHINERY, REUSED, NOT RESPELLED (the contract's inheritance
column): S1-S3 and S21's fold/rstd/products run through the Mamba-1
device kernel `modeling_mamba.mojo::mamba_rms_norm` VERBATIM (same
function, same eps bits -- one spelling in the tree); S5 through its
`mamba_a_from_a_log_kernel`; the residual through its
`residual_add_kernel`; upload/download/zeros and the refusal walk through
its helpers; every projection through `gemm_identical.mojo::
identical_gemm` (OP_NT in `gemm_oracle`'s numbering -- the orientation
trap is that file's header note, honored here by importing OP_NT from
gemm_oracle and nothing else). The CONV kernel (S6) is a NEW TRANSCRIPTION
of the inherited spelling (bias-SEEDED accumulator, taps ascending,
window read -- mamba1 S13 + DEVIATION 721 verbatim) because the Mamba-1
kernel hard-addresses its `[M, 2*d_inner]` in_proj layout and this
block's xBC sits at column offset d_inner of a `[M, d_in_proj]` buffer;
only the ADDRESSING differs, the arithmetic is character for character
the same chain, and editing the Mamba-1 file to parameterize it is not
this lane's to do.

DEVIATIONS: 786 (this file's decode), 787 (gated RMSNorm gate-first,
reusing the S1-S3 machinery), 788 (`identical_clamp` at S9), 789's block
half (dt binds at S10 inside the core; this file hands the core
post-clamp dt), 790 (working-sequence stage shapes; the card records the
new-token slice of every token-shaped SSD stage -- a copy). The refusal
walk caches the weight names after the first call, DEVIATION 1886's
pattern, for DEVIATION 1886's reasons.

THE SABOTAGE ARMS THIS FILE OWNS (contract 8f):

    MOJOLEARN_MAMBA2_SABOTAGE_S6_BIAS_LAST         taps from +0.0, bias added last
    MOJOLEARN_MAMBA2_SABOTAGE_S6_TAPS_REVERSED     taps k descending
    MOJOLEARN_MAMBA2_SABOTAGE_CLAMP_BEFORE_SOFTPLUS  S9 order swapped
    MOJOLEARN_MAMBA2_SABOTAGE_GATE_NORM_BEFORE     norm_before_gate=True spelling
    MOJOLEARN_MAMBA2_SABOTAGE_STEP_UPSTREAM_RECURRENCE  mamba2.py:310-322 in decode

EVERYTHING HERE IS RUN OWED; no kernel has compiled or run. Commands live
in `mamba/checks/mamba2_check.mojo`.
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
# Public Mamba forward keeps full-FP32 projection operands in every mode.
# False bypasses NVIDIA TF32 vendor dispatch; IDENTICAL arithmetic is unchanged.
from mamba.impl.modules.idn_gemm_ws import IDN_MAMBA_GEMM_WS, mamba_proj_gemm

# ORIENTATION NUMBERING: gemm_oracle's OP_NT = 1 (OP_NN = 0, OP_TN = 2),
# the numbering identical_gemm reads -- NOT bench/gemm_shapes.mojo's
# OP_NT = 0. The Mamba-1 header's trap note applies verbatim.
from gemm.contract import OP_NT

from checks.numerics import (
    identical_mul,
    ftz,
    identical_clamp,
    identical_exp,
    identical_mul_add,
    identical_silu,
    identical_softplus,
)
from mamba.checks.mamba2_fixture import (
    M2_CHUNK_SIZE,
    M2_D_CONV,
    M2_D_STATE,
    M2_HEADDIM,
    Mamba2Dims,
    Mamba2Weights,
)
from mamba.impl.modules.ssd_minimal import (
    MAMBA2_TPB,
    SSD_ANY_SABOTAGE,
    m2_n_chunks,
    m2_q_eff,
    ssd_forward,
    ssd_sabotage_name,
)
#: lane afn-mamba (2026-10-03): Apple FAST experiment switches (arena views
#: and the one-readback refusal); every use is a `comptime if` whose other
#: arm is main's spelling unchanged.
from mamba.impl.modules.afn_defines import (
    MAMBA_DEVICE_REFUSAL,
    IDN_MAMBA_CONV_CELL,
)
from mamba.impl.modules.afn_arena import MambaArena
from mamba.impl.modules.afn_refusal import AfnRefusalBatch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE (with _SPLITK and AFN_EPI_ALL: neural MERGED-UNMEASURED FAST+Apple matrix-unit
# in_proj/out_proj route; AFN_MAMBA_PROJ_ROUTE folded False) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 21b1e860c2.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE, MOJOLEARN_AFN_MAMBA_PROJ_SPLITK, MOJOLEARN_AFN_EPI_ALL (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural with mamba/impl/modules/afn_proj_gemm.mojo; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_SPLITK (the split-K arm of the deleted matrix-unit in_proj/out_proj route) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# TOMBSTONE: MOJOLEARN_AFN_EPI_ALL (the umbrella of the deleted epilogue arms: Mamba PROJ_EPILOGUE/SPLITK and the Samba head GEMM) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch
from mamba.impl.modeling.modeling_mamba import (
    mamba_a_from_a_log_kernel, mamba_a_from_a_log_kernel_cell,
    mamba_download,
    MAMBA_GUARD,
    MAMBA_POISON_OVERREAD,
    mamba_rms_norm,
    mamba_upload,
    mamba_device_alloc,
    mamba_zeros,
    _refuse_nonfinite_named_host,
    residual_add_kernel, residual_add_kernel_cell,
)
# one body per operation (lane neural-blocks-3, 2026-11-22): the kernels below call these thread bodies
from autograd.kernels.mamba2_ssd_body import (
    m2_skip_cell,
)


def _grid(n: Int) -> Int:
    var g = (n + MAMBA2_TPB - 1) // MAMBA2_TPB
    if g < 1:
        return 1
    return g


# ===========================================================================
# Sabotage arms (see header).
# ===========================================================================

comptime SAB_S6_BIAS_LAST = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_S6_BIAS_LAST"
]()
comptime SAB_S6_TAPS_REVERSED = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_S6_TAPS_REVERSED"
]()
comptime SAB_CLAMP_BEFORE_SOFTPLUS = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_CLAMP_BEFORE_SOFTPLUS"
]()
comptime SAB_GATE_NORM_BEFORE = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_GATE_NORM_BEFORE"
]()
comptime SAB_STEP_UPSTREAM_RECURRENCE = is_defined[
    "MOJOLEARN_MAMBA2_SABOTAGE_STEP_UPSTREAM_RECURRENCE"
]()

comptime BLOCK2_ANY_SABOTAGE = (
    SAB_S6_BIAS_LAST
    or SAB_S6_TAPS_REVERSED
    or SAB_CLAMP_BEFORE_SOFTPLUS
    or SAB_GATE_NORM_BEFORE
    or SAB_STEP_UPSTREAM_RECURRENCE
    or SSD_ANY_SABOTAGE
)

def _m2_stage_sync(ctx: DeviceContext, trace: IdentityTrace) raises:
    """Keep traced stage boundaries; production uses ordered queue edges."""
    if trace.enabled:
        ctx.synchronize()


def mamba2_sabotage_name() -> String:
    comptime if SAB_S6_BIAS_LAST:
        return String("S6_BIAS_LAST")
    comptime if SAB_S6_TAPS_REVERSED:
        return String("S6_TAPS_REVERSED")
    comptime if SAB_CLAMP_BEFORE_SOFTPLUS:
        return String("CLAMP_BEFORE_SOFTPLUS")
    comptime if SAB_GATE_NORM_BEFORE:
        return String("GATE_NORM_BEFORE")
    comptime if SAB_STEP_UPSTREAM_RECURRENCE:
        return String("STEP_UPSTREAM_RECURRENCE")
    return ssd_sabotage_name()


# ===========================================================================
# Device-side parameters, state and stages
# ===========================================================================


struct Mamba2DeviceWeights(Movable):
    """One block's parameters on the device, reference shapes
    (`Mamba2Weights`'s table), row-major, contiguous. `weights_checked` is
    DEVIATION 1886's cache: the ten weight names are refusal-walked once,
    x and the state on every call."""

    var dims: Mamba2Dims
    var weights_checked: Bool
    var norm_w: DeviceBuffer[DType.float32]  # [d_model]
    var w_in: DeviceBuffer[DType.float32]  # [d_in_proj, d_model]
    var conv_w: DeviceBuffer[DType.float32]  # [conv_dim, 4]
    var conv_b: DeviceBuffer[DType.float32]  # [conv_dim]
    var dt_bias: DeviceBuffer[DType.float32]  # [H]
    var a_log: DeviceBuffer[DType.float32]  # [H]
    var d_skip: DeviceBuffer[DType.float32]  # [H]
    var gnorm_w: DeviceBuffer[DType.float32]  # [d_inner]
    var w_out: DeviceBuffer[DType.float32]  # [d_model, d_inner]

    def __init__(out self, ctx: DeviceContext, w: Mamba2Weights) raises:
        self.dims = w.dims.copy()
        self.weights_checked = False
        self.norm_w = mamba_upload(ctx, w.norm_w)
        self.w_in = mamba_upload(ctx, w.w_in)
        self.conv_w = mamba_upload(ctx, w.conv_w)
        self.conv_b = mamba_upload(ctx, w.conv_b)
        self.dt_bias = mamba_upload(ctx, w.dt_bias)
        self.a_log = mamba_upload(ctx, w.a_log)
        self.d_skip = mamba_upload(ctx, w.d_skip)
        self.gnorm_w = mamba_upload(ctx, w.gnorm_w)
        self.w_out = mamba_upload(ctx, w.w_out)

    def __init__(out self, ctx: DeviceContext, dims: Mamba2Dims) raises:
        """Storage only for live public weights; caller refreshes every byte.
        Preserve allocation poison/guard policy without temporary host Lists.
        """
        self.dims = dims.copy()
        self.weights_checked = False
        var sizes = _m2_weight_sizes(dims)
        self.norm_w = mamba_device_alloc(ctx, max(1, sizes[0]))
        self.w_in = mamba_device_alloc(ctx, max(1, sizes[1]))
        self.conv_w = mamba_device_alloc(ctx, max(1, sizes[2]))
        self.conv_b = mamba_device_alloc(ctx, max(1, sizes[3]))
        self.dt_bias = mamba_device_alloc(ctx, max(1, sizes[4]))
        self.a_log = mamba_device_alloc(ctx, max(1, sizes[5]))
        self.d_skip = mamba_device_alloc(ctx, max(1, sizes[6]))
        self.gnorm_w = mamba_device_alloc(ctx, max(1, sizes[7]))
        self.w_out = mamba_device_alloc(ctx, max(1, sizes[8]))

    def __init__(
        out self, ctx: DeviceContext, dims: Mamba2Dims, mut arena: MambaArena
    ) raises:
        """lane afn-mamba (the arena, IDN_MAMBA_ARENA): the nine weights as
        views of the caller's arena, `_m2_weight_sizes` order; the caller
        copies the values in (no upload wait per weight)."""
        self.dims = dims.copy()
        self.weights_checked = False
        var s = _m2_weight_sizes(dims)
        self.norm_w = arena.take(ctx, s[0])
        self.w_in = arena.take(ctx, s[1])
        self.conv_w = arena.take(ctx, s[2])
        self.conv_b = arena.take(ctx, s[3])
        self.dt_bias = arena.take(ctx, s[4])
        self.a_log = arena.take(ctx, s[5])
        self.d_skip = arena.take(ctx, s[6])
        self.gnorm_w = arena.take(ctx, s[7])
        self.w_out = arena.take(ctx, s[8])


def _m2_weight_sizes(dims: Mamba2Dims) -> List[Int]:
    """Logical lengths of `Mamba2DeviceWeights`' fields, in field order."""
    var dm = dims.d_model
    var di = dims.d_inner
    var cd = dims.conv_dim()
    var dip = dims.d_in_proj()
    var nh = dims.nheads
    var s: List[Int] = [dm, dip * dm, cd * M2_D_CONV, cd, nh, nh, nh, di, dm * di]
    return s^


def _m2_state_sizes(b: Int, dims: Mamba2Dims) -> List[Int]:
    """Logical lengths of `Mamba2DeviceState`'s fields, in field order."""
    var cd = dims.conv_dim()
    var nh = dims.nheads
    var s: List[Int] = [
        b * cd * M2_D_CONV,
        b * nh * M2_HEADDIM * M2_D_STATE,
        b * M2_CHUNK_SIZE * cd,
        b * M2_CHUNK_SIZE * nh,
    ]
    return s^


def _m2_stage_sizes(b: Int, l: Int, q0: Int, dims: Mamba2Dims) -> List[Int]:
    """Logical lengths of `Mamba2DeviceStages`' fields, in field order."""
    var m = b * l
    var t = q0 + l
    var nc = m2_n_chunks(t)
    var qv = m2_q_eff()
    var dm = dims.d_model
    var di = dims.d_inner
    var cd = dims.conv_dim()
    var dip = dims.d_in_proj()
    var nh = dims.nheads
    comptime p_dim = M2_HEADDIM
    comptime n_state = M2_D_STATE
    var s: List[Int] = [
        m, m * dm, m * dip, nh, m * cd, m * cd, b * cd * M2_D_CONV,
        b * t * nh, b * t * nh, b * t * cd, b * t * nh * p_dim, b * t * nh,
        b * nh * nc * qv, b * nc * nh * qv * qv, b * nc * qv * qv,
        b * t * nh * p_dim, b * nh * nc * qv, b * nc * nh * p_dim * n_state,
        b * nc * nh * p_dim * n_state, b * t * nh * p_dim, b * t * nh * p_dim,
        b * nh * p_dim * n_state, m * nh * p_dim, m * di, m, m * di, m * dm, m * dm,
    ]
    return s^


def mamba2_arena_floats(b: Int, l: Int, q0: Int, dims: Mamba2Dims) -> Int:
    """The arena one Mamba-2 block call needs: weights, state, stages and
    the input x (lane afn-mamba, MOJOLEARN_AFN_MAMBA_ARENA)."""
    var t = MambaArena.total(_m2_weight_sizes(dims), MAMBA_GUARD)
    t += MambaArena.total(_m2_state_sizes(b, dims), MAMBA_GUARD)
    return t + mamba2_arena_work_floats(b, l, q0, dims)


def mamba2_arena_work_floats(b: Int, l: Int, q0: Int, dims: Mamba2Dims) -> Int:
    """Transient stage/input suffix; fixed weight/state views precede it."""
    return (MambaArena.total(_m2_stage_sizes(b, l, q0, dims), MAMBA_GUARD)
            + MambaArena.slot(b * l * dims.d_model, MAMBA_GUARD))


struct Mamba2DeviceState(Movable):
    """Contract section 5's THREE-piece state on the device (the oracle's
    `Mamba2State`, same layouts): conv window [B, CD, 4] (PRE-conv xBC,
    oldest first), boundary h [B, H, P, N], and the open chunk's buffer --
    `buf_xbc` [B, Q, CD] post-conv/post-SiLU rows and `buf_dtraw`
    [B, Q, H] raw dt rows, `buf_len` of them valid. Zeros before the
    first token (`allocate_inference_cache`, mamba2.py:345-355)."""

    var b: Int
    var dims: Mamba2Dims
    var buf_len: Int
    var conv_win: DeviceBuffer[DType.float32]
    var h: DeviceBuffer[DType.float32]
    var buf_xbc: DeviceBuffer[DType.float32]
    var buf_dtraw: DeviceBuffer[DType.float32]

    def __init__(
        out self, ctx: DeviceContext, b: Int, dims: Mamba2Dims
    ) raises:
        self.b = b
        self.dims = dims.copy()
        self.buf_len = 0
        var cd = dims.conv_dim()
        self.conv_win = mamba_zeros(ctx, b * cd * M2_D_CONV)
        self.h = mamba_zeros(
            ctx, b * dims.nheads * M2_HEADDIM * M2_D_STATE
        )
        self.buf_xbc = mamba_zeros(ctx, b * M2_CHUNK_SIZE * cd)
        self.buf_dtraw = mamba_zeros(ctx, b * M2_CHUNK_SIZE * dims.nheads)

    def __init__(
        out self, ctx: DeviceContext, b: Int, dims: Mamba2Dims, mut arena: MambaArena
    ) raises:
        """lane afn-mamba (the arena, IDN_MAMBA_ARENA): zero views of the
        caller's arena (its one fill is the zeros)."""
        self.b = b
        self.dims = dims.copy()
        self.buf_len = 0
        var s = _m2_state_sizes(b, dims)
        self.conv_win = arena.take(ctx, s[0])
        self.h = arena.take(ctx, s[1])
        self.buf_xbc = arena.take(ctx, s[2])
        self.buf_dtraw = arena.take(ctx, s[3])


def allocate_inference_cache(
    ctx: DeviceContext, batch_size: Int, dims: Mamba2Dims
) raises -> Mamba2DeviceState:
    """Their :345-355: ZERO state, `max_seqlen`/dtype/device dropped for
    mamba1 DEVIATION 734's reasons; the third piece (the buffer) is
    DEVIATION 786's addition and is zeros too."""
    return Mamba2DeviceState(ctx, batch_size, dims)


struct Mamba2DeviceStages(Movable):
    """Every recorded stage of one block call plus the SSD working
    buffers. Token stages are [M = B*l, ...] over the NEW tokens; SSD
    token-shaped buffers are WORKING-shaped [B, T = q0+l, ...] and the
    card records their new-token slice (DEVIATION 790). Chunk-shaped
    stages cover the working chunks at `m2_q_eff()`."""

    var b: Int
    var l: Int
    var q0: Int
    var t_work: Int
    var nc: Int
    var dims: Mamba2Dims
    var norm_sumsq: DeviceBuffer[DType.float32]  # [M]
    var norm_out: DeviceBuffer[DType.float32]  # [M, dm]
    var in_proj: DeviceBuffer[DType.float32]  # [M, dip]
    var a_out: DeviceBuffer[DType.float32]  # [H]
    var conv_out: DeviceBuffer[DType.float32]  # [M, CD]
    var silu_out: DeviceBuffer[DType.float32]  # [M, CD]
    var conv_win: DeviceBuffer[DType.float32]  # [B, CD, 4]
    var dtraw_work: DeviceBuffer[DType.float32]  # [B, T, H] raw
    var dt_work: DeviceBuffer[DType.float32]  # [B, T, H] post-S9
    var xbc_work: DeviceBuffer[DType.float32]  # [B, T, CD] post-SiLU
    var xd_work: DeviceBuffer[DType.float32]  # [B, T, H, P]
    var da_work: DeviceBuffer[DType.float32]  # [B, T, H]
    var dacs: DeviceBuffer[DType.float32]  # [B, H, C, Q]
    var seg_l: DeviceBuffer[DType.float32]  # [B, C, H, Q, Q]
    var cb_g: DeviceBuffer[DType.float32]  # [B, C, Q, Q]
    var ydiag_work: DeviceBuffer[DType.float32]  # [B, T, H, P]
    var decay: DeviceBuffer[DType.float32]  # [B, H, C, Q]
    var cstate: DeviceBuffer[DType.float32]  # [B, C, H, P, N]
    var pass_states: DeviceBuffer[DType.float32]  # [B, C, H, P, N]
    var yoff_work: DeviceBuffer[DType.float32]  # [B, T, H, P]
    var y_work: DeviceBuffer[DType.float32]  # [B, T, H, P]
    var h_last: DeviceBuffer[DType.float32]  # [B, H, P, N]
    var skip_out: DeviceBuffer[DType.float32]  # [M, H, P]
    var gnorm_gate: DeviceBuffer[DType.float32]  # [M, d_inner]
    var gnorm_sumsq: DeviceBuffer[DType.float32]  # [M]
    var gnorm_out: DeviceBuffer[DType.float32]  # [M, d_inner]
    var out_proj: DeviceBuffer[DType.float32]  # [M, dm]
    var residual_out: DeviceBuffer[DType.float32]  # [M, dm]

    def __init__(
        out self,
        ctx: DeviceContext,
        b: Int,
        l: Int,
        q0: Int,
        dims: Mamba2Dims,
    ) raises:
        self.b = b
        self.l = l
        self.q0 = q0
        self.t_work = q0 + l
        self.nc = m2_n_chunks(self.t_work)
        self.dims = dims.copy()
        var m = b * l
        var t = self.t_work
        var nc = self.nc
        var qv = m2_q_eff()
        var dm = dims.d_model
        var di = dims.d_inner
        var cd = dims.conv_dim()
        var dip = dims.d_in_proj()
        var nh = dims.nheads
        comptime p_dim = M2_HEADDIM
        comptime n_state = M2_D_STATE
        self.norm_sumsq = mamba_zeros(ctx, m)
        self.norm_out = mamba_zeros(ctx, m * dm)
        self.in_proj = mamba_zeros(ctx, m * dip)
        self.a_out = mamba_zeros(ctx, nh)
        self.conv_out = mamba_zeros(ctx, m * cd)
        self.silu_out = mamba_zeros(ctx, m * cd)
        self.conv_win = mamba_zeros(ctx, b * cd * M2_D_CONV)
        self.dtraw_work = mamba_zeros(ctx, b * t * nh)
        self.dt_work = mamba_zeros(ctx, b * t * nh)
        self.xbc_work = mamba_zeros(ctx, b * t * cd)
        self.xd_work = mamba_zeros(ctx, b * t * nh * p_dim)
        self.da_work = mamba_zeros(ctx, b * t * nh)
        self.dacs = mamba_zeros(ctx, b * nh * nc * qv)
        self.seg_l = mamba_zeros(ctx, b * nc * nh * qv * qv)
        self.cb_g = mamba_zeros(ctx, b * nc * qv * qv)
        self.ydiag_work = mamba_zeros(ctx, b * t * nh * p_dim)
        self.decay = mamba_zeros(ctx, b * nh * nc * qv)
        self.cstate = mamba_zeros(ctx, b * nc * nh * p_dim * n_state)
        self.pass_states = mamba_zeros(ctx, b * nc * nh * p_dim * n_state)
        self.yoff_work = mamba_zeros(ctx, b * t * nh * p_dim)
        self.y_work = mamba_zeros(ctx, b * t * nh * p_dim)
        self.h_last = mamba_zeros(ctx, b * nh * p_dim * n_state)
        self.skip_out = mamba_zeros(ctx, m * nh * p_dim)
        self.gnorm_gate = mamba_zeros(ctx, m * di)
        self.gnorm_sumsq = mamba_zeros(ctx, m)
        self.gnorm_out = mamba_zeros(ctx, m * di)
        self.out_proj = mamba_zeros(ctx, m * dm)
        self.residual_out = mamba_zeros(ctx, m * dm)

    def rezero(mut self) raises:
        """Lane fix-mamba12-forward-exec:
        the held stages made ready for the next forward on the buffers
        already held (no allocation, no wait). Not for a guarded (poison)
        build, whose fills cover a body view.

        Lane fix-wave2-leftovers (audit NOTE block_step_ops.mojo:1028): a
        stage is refilled only where some route of `mamba2_block_forward`
        (held sets are L > 1 only, so the l == 1 step arm never runs on
        them) leaves it partly or wholly unwritten. Written whole by every
        route, so the zeros were overwritten before any read (same bits):
          norm_sumsq [M], norm_out [M,dm]: mamba_rms_norm (rows / tree);
          in_proj [M,dip]: mamba_proj_gemm;
          a_out [H]: a_from_a_log over nh;
          conv_out, silu_out [M,CD]: every conv arm (plain, cell, nn35 pair)
            stores both per (b, token, c); conv_win [B,CD,4]: the window
            kernel over b*cd*4;
          xbc_work [B,T,CD], dtraw_work, dt_work [B,T,H]: the assemble and
            dt kernels over b*t_work*(cd | nh), prefix q0 rows included;
          skip_out [M,H,P]: m2_skip_kernel over m*nh*p;
          gnorm_gate, gnorm_out [M,di], gnorm_sumsq [M]: both gate-norm
            orders (mamba_rms_norm + m2_gate_kernel over m*di);
          residual_out [M,dm]: residual_add_kernel;
          out_proj [M,dm]: mamba_proj_gemm, C stored whole.
        KEPT: the twelve SSD working and chunk buffers (ssd_forward takes
        trace.enabled and skips trace-only intermediates when it is off, and
        chunk-shaped buffers are padded to nc * Q >= T)."""
        self.xd_work.enqueue_fill(Float32(0.0))
        self.da_work.enqueue_fill(Float32(0.0))
        self.dacs.enqueue_fill(Float32(0.0))
        self.seg_l.enqueue_fill(Float32(0.0))
        self.cb_g.enqueue_fill(Float32(0.0))
        self.ydiag_work.enqueue_fill(Float32(0.0))
        self.decay.enqueue_fill(Float32(0.0))
        self.cstate.enqueue_fill(Float32(0.0))
        self.pass_states.enqueue_fill(Float32(0.0))
        self.yoff_work.enqueue_fill(Float32(0.0))
        self.y_work.enqueue_fill(Float32(0.0))
        self.h_last.enqueue_fill(Float32(0.0))

    def __init__(
        out self,
        ctx: DeviceContext,
        b: Int,
        l: Int,
        q0: Int,
        dims: Mamba2Dims,
        mut arena: MambaArena,
    ) raises:
        """lane afn-mamba (the arena, IDN_MAMBA_ARENA): the twenty-eight stages
        as zero views of the caller's arena, `_m2_stage_sizes` order, no
        allocation and no wait per stage."""
        self.b = b
        self.l = l
        self.q0 = q0
        self.t_work = q0 + l
        self.nc = m2_n_chunks(self.t_work)
        self.dims = dims.copy()
        var s = _m2_stage_sizes(b, l, q0, dims)
        self.norm_sumsq = arena.take(ctx, s[0])
        self.norm_out = arena.take(ctx, s[1])
        self.in_proj = arena.take(ctx, s[2])
        self.a_out = arena.take(ctx, s[3])
        self.conv_out = arena.take(ctx, s[4])
        self.silu_out = arena.take(ctx, s[5])
        self.conv_win = arena.take(ctx, s[6])
        self.dtraw_work = arena.take(ctx, s[7])
        self.dt_work = arena.take(ctx, s[8])
        self.xbc_work = arena.take(ctx, s[9])
        self.xd_work = arena.take(ctx, s[10])
        self.da_work = arena.take(ctx, s[11])
        self.dacs = arena.take(ctx, s[12])
        self.seg_l = arena.take(ctx, s[13])
        self.cb_g = arena.take(ctx, s[14])
        self.ydiag_work = arena.take(ctx, s[15])
        self.decay = arena.take(ctx, s[16])
        self.cstate = arena.take(ctx, s[17])
        self.pass_states = arena.take(ctx, s[18])
        self.yoff_work = arena.take(ctx, s[19])
        self.y_work = arena.take(ctx, s[20])
        self.h_last = arena.take(ctx, s[21])
        self.skip_out = arena.take(ctx, s[22])
        self.gnorm_gate = arena.take(ctx, s[23])
        self.gnorm_sumsq = arena.take(ctx, s[24])
        self.gnorm_out = arena.take(ctx, s[25])
        self.out_proj = arena.take(ctx, s[26])
        self.residual_out = arena.take(ctx, s[27])


# ===========================================================================
# S6/S7 -- the causal depthwise conv over xBC + SiLU (mamba2.py:230-242).
# The INHERITED spelling (mamba1 S13 + DEVIATION 721): bias-SEEDED
# accumulator, taps k = 0..3 ascending (oldest first), one fma per tap,
# pre-sequence positions read the WINDOW. One thread per (batch, channel)
# walking l ascending. Only the ADDRESSING differs from the Mamba-1
# kernel: xBC sits at column offset d_inner of [M, d_in_proj].
# ===========================================================================


def m2_conv_kernel(
    conv_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    conv_w: MutPointer[Float32, MutAnyOrigin],  # [CD, 4]
    conv_b: MutPointer[Float32, MutAnyOrigin],  # [CD]
    win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    m2_conv_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), conv_out, silu_out, in_proj, conv_w, conv_b, win, b_in, l_in, di_in, cd_in, dip_in)


@always_inline
def m2_conv_kernel_cell(gid_: Int,
    conv_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    conv_w: MutPointer[Float32, MutAnyOrigin],  # [CD, 4]
    conv_b: MutPointer[Float32, MutAnyOrigin],  # [CD]
    win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    var b = Int(b_in)
    var l = Int(l_in)
    var di = Int(di_in)
    var cd = Int(cd_in)
    var dip = Int(dip_in)
    var cell = gid_
    if cell >= b * cd:
        return
    var bb = cell // cd
    var d = cell - bb * cd
    for li in range(l):
        var acc = ftz(conv_b.unsafe_load(d))
        comptime if SAB_S6_BIAS_LAST:
            acc = Float32(0.0)
        for kk in range(M2_D_CONV):
            var k = kk
            comptime if SAB_S6_TAPS_REVERSED:
                k = M2_D_CONV - 1 - kk
            var p = li - (M2_D_CONV - 1) + k
            var xv: Float32
            if p >= 0:
                xv = in_proj.unsafe_load((bb * l + p) * dip + di + d)
            else:
                xv = win.unsafe_load(
                    (bb * cd + d) * M2_D_CONV + (M2_D_CONV + p)
                )
            acc = ftz(
                identical_mul_add(
                    ftz(conv_w.unsafe_load(d * M2_D_CONV + k)), ftz(xv), acc
                )
            )
        comptime if SAB_S6_BIAS_LAST:
            acc = ftz(acc + ftz(conv_b.unsafe_load(d)))
        conv_out.unsafe_store((bb * l + li) * cd + d, acc)
        silu_out.unsafe_store(
            (bb * l + li) * cd + d, ftz(identical_silu(acc))
        )


# TOMBSTONE: MOJOLEARN_NN35_CONV_PAIR (unmeasured opt-in arm: two tokens per conv thread) deleted 2026-11-15 by lane/expdel2-27-neural (non-owner); code recoverable at d54d3d8b00.
# Restore: git apply experiments/removed/MOJOLEARN_NN35_CONV_PAIR.expdel2-27-neural.patch


def m2_conv_cell_kernel(
    conv_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    conv_w: MutPointer[Float32, MutAnyOrigin],  # [CD, 4]
    conv_b: MutPointer[Float32, MutAnyOrigin],  # [CD]
    win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    m2_conv_cell_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), conv_out, silu_out, in_proj, conv_w, conv_b, win, b_in, l_in, di_in, cd_in, dip_in)


@always_inline
def m2_conv_cell_kernel_cell(gid_: Int,
    conv_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    conv_w: MutPointer[Float32, MutAnyOrigin],  # [CD, 4]
    conv_b: MutPointer[Float32, MutAnyOrigin],  # [CD]
    win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    """IDN_MAMBA_CONV_CELL (roadmap B2): `m2_conv_kernel`'s per-position
    body, one thread per (batch, position, channel) cell of [M, CD]. The
    same bias-seeded taps 0..3 ascending, so the same bits."""
    var b = Int(b_in)
    var l = Int(l_in)
    var di = Int(di_in)
    var cd = Int(cd_in)
    var dip = Int(dip_in)
    var cell = gid_
    if cell >= b * l * cd:
        return
    var row = cell // cd
    var d = cell - row * cd
    var bb = row // l
    var li = row - bb * l
    var acc = ftz(conv_b.unsafe_load(d))
    comptime if SAB_S6_BIAS_LAST:
        acc = Float32(0.0)
    for kk in range(M2_D_CONV):
        var k = kk
        comptime if SAB_S6_TAPS_REVERSED:
            k = M2_D_CONV - 1 - kk
        var p = li - (M2_D_CONV - 1) + k
        var xv: Float32
        if p >= 0:
            xv = in_proj.unsafe_load((bb * l + p) * dip + di + d)
        else:
            xv = win.unsafe_load((bb * cd + d) * M2_D_CONV + (M2_D_CONV + p))
        acc = ftz(
            identical_mul_add(
                ftz(conv_w.unsafe_load(d * M2_D_CONV + k)), ftz(xv), acc
            )
        )
    comptime if SAB_S6_BIAS_LAST:
        acc = ftz(acc + ftz(conv_b.unsafe_load(d)))
    conv_out.unsafe_store(cell, acc)
    silu_out.unsafe_store(cell, ftz(identical_silu(acc)))


def m2_conv_window_kernel(
    new_win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    old_win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    m2_conv_window_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), new_win, in_proj, old_win, b_in, l_in, di_in, cd_in, dip_in)


@always_inline
def m2_conv_window_kernel_cell(gid_: Int,
    new_win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    old_win: MutPointer[Float32, MutAnyOrigin],  # [B, CD, 4]
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    """The window AFTER the call: the last d_conv PRE-conv xBC inputs
    (copies; out of place, mamba1 DEVIATION 726's reasons)."""
    var b = Int(b_in)
    var l = Int(l_in)
    var di = Int(di_in)
    var cd = Int(cd_in)
    var dip = Int(dip_in)
    var cell = gid_
    if cell >= b * cd * M2_D_CONV:
        return
    var bb = cell // (cd * M2_D_CONV)
    var rem = cell - bb * cd * M2_D_CONV
    var d = rem // M2_D_CONV
    var j = rem - d * M2_D_CONV
    var p = l - M2_D_CONV + j
    if p >= 0:
        new_win.unsafe_store(
            cell, in_proj.unsafe_load((bb * l + p) * dip + di + d)
        )
    else:
        new_win.unsafe_store(
            cell,
            old_win.unsafe_load((bb * cd + d) * M2_D_CONV + (M2_D_CONV + p)),
        )


# ===========================================================================
# Working-sequence assembly (copies, not seams): buffered rows ++ new rows.
# ===========================================================================


def m2_assemble_xbc_kernel(
    xbc_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, CD]
    buf_xbc: MutPointer[Float32, MutAnyOrigin],  # [B, Q, CD]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    cd_in: Int32,
    q_cap_in: Int32,
):
    m2_assemble_xbc_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), xbc_work, buf_xbc, silu_out, b_in, l_in, q0_in, cd_in, q_cap_in)


@always_inline
def m2_assemble_xbc_kernel_cell(gid_: Int,
    xbc_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, CD]
    buf_xbc: MutPointer[Float32, MutAnyOrigin],  # [B, Q, CD]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    cd_in: Int32,
    q_cap_in: Int32,
):
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var cd = Int(cd_in)
    var q_cap = Int(q_cap_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * t_work * cd:
        return
    var bb = cell // (t_work * cd)
    var rem = cell - bb * t_work * cd
    var t = rem // cd
    var d = rem - t * cd
    if t < q0:
        xbc_work.unsafe_store(cell, buf_xbc.unsafe_load((bb * q_cap + t) * cd + d))
    else:
        var v = silu_out.unsafe_load((bb * l + (t - q0)) * cd + d)
        comptime if MAMBA_POISON_OVERREAD:
            # the band's sabotage: read the first element PAST silu_out's
            # logical end ([B, L, cd]); NaN only if the guard band is there
            var probe = silu_out.unsafe_load(b * l * cd + (d % 16))
            if probe != probe:
                v = probe
        xbc_work.unsafe_store(cell, v)


def m2_assemble_dtraw_kernel(
    dtraw_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    buf_dtraw: MutPointer[Float32, MutAnyOrigin],  # [B, Q, H]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
    q_cap_in: Int32,
):
    m2_assemble_dtraw_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), dtraw_work, buf_dtraw, in_proj, b_in, l_in, q0_in, nh_in, di_in, cd_in, dip_in, q_cap_in)


@always_inline
def m2_assemble_dtraw_kernel_cell(gid_: Int,
    dtraw_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    buf_dtraw: MutPointer[Float32, MutAnyOrigin],  # [B, Q, H]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
    q_cap_in: Int32,
):
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var di = Int(di_in)
    var cd = Int(cd_in)
    var dip = Int(dip_in)
    var q_cap = Int(q_cap_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * t_work * nh:
        return
    var bb = cell // (t_work * nh)
    var rem = cell - bb * t_work * nh
    var t = rem // nh
    var hh = rem - t * nh
    if t < q0:
        dtraw_work.unsafe_store(
            cell, buf_dtraw.unsafe_load((bb * q_cap + t) * nh + hh)
        )
    else:
        dtraw_work.unsafe_store(
            cell,
            in_proj.unsafe_load((bb * l + (t - q0)) * dip + di + cd + hh),
        )


# ===========================================================================
# S9 -- dt = identical_clamp(softplus(dt_raw + dt_bias), lo, hi), bias ->
# softplus -> clamp IN THAT ORDER (`_chunk_cumsum_fwd_kernel`:73-81; HF
# :272-276; DEVIATION 788). Over the WORKING rows (S9 is re-derived for
# buffered rows from their raw dt: a pure function of the same bits).
# ===========================================================================


def m2_dt_kernel(
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dtraw_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dt_bias: MutPointer[Float32, MutAnyOrigin],  # [H]
    n_in: Int32,  # B * T * H
    nh_in: Int32,
    dt_lo: Float32,
    dt_hi: Float32,
):
    m2_dt_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), dt_work, dtraw_work, dt_bias, n_in, nh_in, dt_lo, dt_hi)


@always_inline
def m2_dt_kernel_cell(gid_: Int,
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dtraw_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dt_bias: MutPointer[Float32, MutAnyOrigin],  # [H]
    n_in: Int32,  # B * T * H
    nh_in: Int32,
    dt_lo: Float32,
    dt_hi: Float32,
):
    var n = Int(n_in)
    var nh = Int(nh_in)
    var cell = gid_
    if cell >= n:
        return
    var hh = cell - (cell // nh) * nh
    var biased = ftz(
        ftz(dtraw_work.unsafe_load(cell)) + ftz(dt_bias.unsafe_load(hh))
    )
    comptime if SAB_CLAMP_BEFORE_SOFTPLUS:
        # SABOTAGE: the S9 order swapped -- clamp the biased value, then
        # softplus. Witnessed only by an ACTIVE dt_limit fixture.
        var clamped = ftz(identical_clamp(biased, dt_lo, dt_hi))
        dt_work.unsafe_store(cell, ftz(identical_softplus(clamped)))
    else:
        var sp = ftz(identical_softplus(biased))
        dt_work.unsafe_store(cell, ftz(identical_clamp(sp, dt_lo, dt_hi)))


# ===========================================================================
# Buffer update (copies): keep the last r = T mod Q working rows.
# ===========================================================================


def m2_buffer_update_kernel(
    buf_xbc: MutPointer[Float32, MutAnyOrigin],  # [B, Q, CD]
    buf_dtraw: MutPointer[Float32, MutAnyOrigin],  # [B, Q, H]
    xbc_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, CD]
    dtraw_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    r_in: Int32,
    cd_in: Int32,
    nh_in: Int32,
    q_cap_in: Int32,
):
    m2_buffer_update_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), buf_xbc, buf_dtraw, xbc_work, dtraw_work, b_in, t_in, r_in, cd_in, nh_in, q_cap_in)


@always_inline
def m2_buffer_update_kernel_cell(gid_: Int,
    buf_xbc: MutPointer[Float32, MutAnyOrigin],  # [B, Q, CD]
    buf_dtraw: MutPointer[Float32, MutAnyOrigin],  # [B, Q, H]
    xbc_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, CD]
    dtraw_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    r_in: Int32,
    cd_in: Int32,
    nh_in: Int32,
    q_cap_in: Int32,
):
    var b = Int(b_in)
    var t_work = Int(t_in)
    var r = Int(r_in)
    var cd = Int(cd_in)
    var nh = Int(nh_in)
    var q_cap = Int(q_cap_in)
    var cell = gid_
    if cell >= b * r * (cd + nh):
        return
    var bb = cell // (r * (cd + nh))
    var rem = cell - bb * r * (cd + nh)
    var t = rem // (cd + nh)
    var d = rem - t * (cd + nh)
    var src = t_work - r + t
    if d < cd:
        buf_xbc.unsafe_store(
            (bb * q_cap + t) * cd + d,
            xbc_work.unsafe_load((bb * t_work + src) * cd + d),
        )
    else:
        buf_dtraw.unsafe_store(
            (bb * q_cap + t) * nh + (d - cd),
            dtraw_work.unsafe_load((bb * t_work + src) * nh + (d - cd)),
        )


# ===========================================================================
# S20 -- out = Y + x * D[h]: D-residual from UNDISCRETIZED post-conv x,
# PRODUCT + add, D LAST (HF :284-285, :338-339; mamba1 S11's decision).
# Reads the working Y at row q0 + li, writes the [M, H, P] stage.
# ===========================================================================


def m2_skip_kernel(
    skip_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    y_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    d_skip: MutPointer[Float32, MutAnyOrigin],  # [H]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    cd_in: Int32,
):
    m2_skip_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), skip_out, y_work, silu_out, d_skip, b_in, l_in, q0_in, nh_in, cd_in)


@always_inline
def m2_skip_kernel_cell(gid_: Int,
    skip_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    y_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [M, CD]
    d_skip: MutPointer[Float32, MutAnyOrigin],  # [H]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    cd_in: Int32,
):
    var cell = gid_
    m2_skip_cell(cell, skip_out, y_work, silu_out, d_skip, b_in, l_in, q0_in, nh_in, cd_in)


# ===========================================================================
# S21's gate -- y_g = y * silu(z), gate BEFORE norm (norm_before_gate =
# False, rms_norm_ref:26-27; DEVIATION 787). The fold/rstd/products after
# it are the REUSED Mamba-1 mamba_rms_norm. skip_out [M, H, P] and the
# gate row [M, d_ssm] are the same bytes (d = h*P + p).
# ===========================================================================


def m2_gate_kernel(
    gate_out: MutPointer[Float32, MutAnyOrigin],  # [M, d_inner]
    y_in: MutPointer[Float32, MutAnyOrigin],  # [M, d_inner]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    n_in: Int32,  # M * d_inner
    di_in: Int32,
    dip_in: Int32,
):
    m2_gate_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), gate_out, y_in, in_proj, n_in, di_in, dip_in)


@always_inline
def m2_gate_kernel_cell(gid_: Int,
    gate_out: MutPointer[Float32, MutAnyOrigin],  # [M, d_inner]
    y_in: MutPointer[Float32, MutAnyOrigin],  # [M, d_inner]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    n_in: Int32,  # M * d_inner
    di_in: Int32,
    dip_in: Int32,
):
    var n = Int(n_in)
    var di = Int(di_in)
    var dip = Int(dip_in)
    var cell = gid_
    if cell >= n:
        return
    var t = cell // di
    var j = cell - t * di
    var z = ftz(in_proj.unsafe_load(t * dip + j))
    gate_out.unsafe_store(
        cell,
        ftz(
            identical_mul(
                ftz(y_in.unsafe_load(cell)), ftz(identical_silu(z))
            )
        ),
    )


# ===========================================================================
# THE REQUIRED-RED ARM: STEP_UPSTREAM_RECURRENCE (mamba2.py:310-322 /
# selective_state_update_ref:277-282). The reference torch step's own
# rounding: dt WITHOUT the clamp, dA = exp(dt*A), dBx = (dt*B)*x pairing,
# h = h*dA + dBx (unfused mul/add as torch rounds it), y = C.h_new,
# y += D*x. One thread per (b, h, p); h updated IN PLACE. Exists to be
# falsified by gate (d); never the profile.
# ===========================================================================


def m2_step_upstream_kernel(
    skip_out: MutPointer[Float32, MutAnyOrigin],  # [M = B, H, P]
    h_state: MutPointer[Float32, MutAnyOrigin],  # [B, H, P, N]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [B, CD] (l = 1)
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [B, dip]
    dt_bias: MutPointer[Float32, MutAnyOrigin],  # [H]
    a_out: MutPointer[Float32, MutAnyOrigin],  # [H]
    d_skip: MutPointer[Float32, MutAnyOrigin],  # [H]
    b_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    m2_step_upstream_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), skip_out, h_state, silu_out, in_proj, dt_bias, a_out, d_skip, b_in, nh_in, di_in, cd_in, dip_in)


@always_inline
def m2_step_upstream_kernel_cell(gid_: Int,
    skip_out: MutPointer[Float32, MutAnyOrigin],  # [M = B, H, P]
    h_state: MutPointer[Float32, MutAnyOrigin],  # [B, H, P, N]
    silu_out: MutPointer[Float32, MutAnyOrigin],  # [B, CD] (l = 1)
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [B, dip]
    dt_bias: MutPointer[Float32, MutAnyOrigin],  # [H]
    a_out: MutPointer[Float32, MutAnyOrigin],  # [H]
    d_skip: MutPointer[Float32, MutAnyOrigin],  # [H]
    b_in: Int32,
    nh_in: Int32,
    di_in: Int32,
    cd_in: Int32,
    dip_in: Int32,
):
    var b = Int(b_in)
    var nh = Int(nh_in)
    var di = Int(di_in)
    var cd = Int(cd_in)
    var dip = Int(dip_in)
    comptime n_state = M2_D_STATE
    var cell = gid_
    if cell >= b * nh * M2_HEADDIM:
        return
    var bb = cell // (nh * M2_HEADDIM)
    var rem = cell - bb * nh * M2_HEADDIM
    var hh = rem // M2_HEADDIM
    var p = rem - hh * M2_HEADDIM
    # dt = softplus(dt_raw + bias) -- NO clamp in their step (:313).
    var raw = ftz(in_proj.unsafe_load(bb * dip + di + cd + hh))
    var dtv = ftz(identical_softplus(ftz(raw + ftz(dt_bias.unsafe_load(hh)))))
    var dav = ftz(identical_exp(ftz(identical_mul(dtv, ftz(a_out.unsafe_load(hh))))))
    var xv = ftz(silu_out.unsafe_load(bb * cd + hh * M2_HEADDIM + p))
    var acc = Float32(0.0)
    for n in range(n_state):
        var bv = ftz(silu_out.unsafe_load(bb * cd + di + n))
        var db = ftz(identical_mul(dtv, bv))  # (dt * B) first (:277)
        var dbx = ftz(identical_mul(db, xv))  # ... then * x
        var hidx = ((bb * nh + hh) * M2_HEADDIM + p) * n_state + n
        var hprev = ftz(h_state.unsafe_load(hidx))
        # h*dA + dBx, TWO roundings (torch's mul then add).
        var hnew = ftz(ftz(identical_mul(hprev, dav)) + dbx)
        h_state.unsafe_store(hidx, hnew)
        var cv = ftz(silu_out.unsafe_load(bb * cd + di + n_state + n))
        acc = ftz(identical_mul_add(cv, hnew, acc))
    var prod = ftz(identical_mul(xv, ftz(d_skip.unsafe_load(hh))))
    skip_out.unsafe_store(cell, ftz(ftz(acc) + prod))


# ===========================================================================
# Refusal (contract section 6): every named input, BY BITS, before any
# recorded stage. Weight names cached after the first call (DEVIATION
# 1886's pattern); x and the state walked every call.
# ===========================================================================


def mamba2_refuse_bad_inputs(
    ctx: DeviceContext,
    mut w: Mamba2DeviceWeights,
    mut x: DeviceBuffer[DType.float32],
    mut state: Mamba2DeviceState,
    b: Int,
    l: Int,
) raises:
    var dims = w.dims.copy()
    var dm = dims.d_model
    var di = dims.d_inner
    var cd = dims.conv_dim()
    var dip = dims.d_in_proj()
    var nh = dims.nheads
    comptime if MAMBA_DEVICE_REFUSAL:
        # lane afn-mamba: the same names in the same order, reduced on the
        # device, ONE readback (afn_refusal.mojo).
        var batch = AfnRefusalBatch(ctx, 14)
        batch.add(ctx, String("x"), x, b * l * dm)
        if not w.weights_checked:
            batch.add(ctx, String("norm.weight"), w.norm_w, dm)
            batch.add(ctx, String("in_proj.weight"), w.w_in, dip * dm)
            batch.add(ctx, String("conv1d.weight"), w.conv_w, cd * M2_D_CONV)
            batch.add(ctx, String("conv1d.bias"), w.conv_b, cd)
            batch.add(ctx, String("dt_bias"), w.dt_bias, nh)
            batch.add(ctx, String("A_log"), w.a_log, nh)
            batch.add(ctx, String("D"), w.d_skip, nh)
            batch.add(ctx, String("norm_gated.weight"), w.gnorm_w, di)
            batch.add(ctx, String("out_proj.weight"), w.w_out, dm * di)
            w.weights_checked = True
        batch.add(ctx, String("state.conv_win"), state.conv_win, b * cd * M2_D_CONV)
        batch.add(ctx, String("state.h"), state.h, b * nh * M2_HEADDIM * M2_D_STATE)
        batch.add(ctx, String("state.buf_xbc"), state.buf_xbc, b * M2_CHUNK_SIZE * cd)
        batch.add(ctx, String("state.buf_dtraw"), state.buf_dtraw, b * M2_CHUNK_SIZE * nh)
        batch.finish(ctx)
        return
    _refuse_nonfinite_named_host("x", mamba_download(ctx, x, b * l * dm))
    if not w.weights_checked:
        _refuse_nonfinite_named_host(
            "norm.weight", mamba_download(ctx, w.norm_w, dm)
        )
        _refuse_nonfinite_named_host(
            "in_proj.weight", mamba_download(ctx, w.w_in, dip * dm)
        )
        _refuse_nonfinite_named_host(
            "conv1d.weight", mamba_download(ctx, w.conv_w, cd * M2_D_CONV)
        )
        _refuse_nonfinite_named_host(
            "conv1d.bias", mamba_download(ctx, w.conv_b, cd)
        )
        _refuse_nonfinite_named_host(
            "dt_bias", mamba_download(ctx, w.dt_bias, nh)
        )
        _refuse_nonfinite_named_host("A_log", mamba_download(ctx, w.a_log, nh))
        _refuse_nonfinite_named_host("D", mamba_download(ctx, w.d_skip, nh))
        _refuse_nonfinite_named_host(
            "norm_gated.weight", mamba_download(ctx, w.gnorm_w, di)
        )
        _refuse_nonfinite_named_host(
            "out_proj.weight", mamba_download(ctx, w.w_out, dm * di)
        )
        w.weights_checked = True
    _refuse_nonfinite_named_host(
        "state.conv_win",
        mamba_download(ctx, state.conv_win, b * cd * M2_D_CONV),
    )
    _refuse_nonfinite_named_host(
        "state.h",
        mamba_download(ctx, state.h, b * nh * M2_HEADDIM * M2_D_STATE),
    )
    _refuse_nonfinite_named_host(
        "state.buf_xbc",
        mamba_download(ctx, state.buf_xbc, b * M2_CHUNK_SIZE * cd),
    )
    _refuse_nonfinite_named_host(
        "state.buf_dtraw",
        mamba_download(ctx, state.buf_dtraw, b * M2_CHUNK_SIZE * nh),
    )


# ===========================================================================
# Card recording helpers (DEVIATION 790: token-shaped SSD stages are
# recorded as the NEW-token slice of the working buffer; a copy).
# ===========================================================================


def _record_work_slice(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    tag: String,
    mut buf: DeviceBuffer[DType.float32],
    b: Int,
    l: Int,
    q0: Int,
    width: Int,
) raises:
    """Record rows [q0, q0+l) of a [B, T, width] working buffer as the
    [M, width] card stage. Disabled tracing must not download and repack
    a buffer that record_list_f32 immediately discards."""
    if not trace.enabled:
        return
    var t_work = q0 + l
    var whole = mamba_download(ctx, buf, b * t_work * width)
    var out = List[Float32]()
    for bb in range(b):
        for li in range(l):
            for j in range(width):
                out.append(whole[((bb * t_work) + (q0 + li)) * width + j])
    trace.record_list_f32(tag, out)


# ===========================================================================
# THE ENTRY POINT
# ===========================================================================


def mamba2_block_forward(
    ctx: DeviceContext,
    mut stages: Mamba2DeviceStages,
    mut state: Mamba2DeviceState,
    mut w: Mamba2DeviceWeights,
    mut x: DeviceBuffer[DType.float32],
    b: Int,
    l: Int,
    dt_lo: Float32,
    dt_hi: Float32,
    mut trace: IdentityTrace,
    prefix: String,
) raises:
    """One block call (Mamba2Block.forward around the non-mem-eff mixer),
    every stage of contract section 7 recorded under `prefix` in the
    section's order. Prefill = fresh zero state; decode = same entry,
    state carried (DEVIATION 786)."""
    if b <= 0 or l <= 0:
        raise Error(
            "mamba2_block_forward: B and L must be positive, got B="
            + String(b)
            + " L="
            + String(l)
        )
    if stages.b != b or stages.l != l or stages.q0 != state.buf_len:
        raise Error(
            "mamba2_block_forward: stages were built for B="
            + String(stages.b)
            + " L="
            + String(stages.l)
            + " q0="
            + String(stages.q0)
            + " but the call is B="
            + String(b)
            + " L="
            + String(l)
            + " q0="
            + String(state.buf_len)
        )
    if state.b != b or state.dims.d_model != stages.dims.d_model:
        raise Error("mamba2_block_forward: the state's shape is not the call's")
    if w.dims.d_model != stages.dims.d_model:
        raise Error(
            "mamba2_block_forward: the weights' d_model is not the stages'"
        )

    mamba2_refuse_bad_inputs(ctx, w, x, state, b, l)

    var dims = stages.dims.copy()
    var dm = dims.d_model
    var di = dims.d_inner
    var cd = dims.conv_dim()
    var dip = dims.d_in_proj()
    var nh = dims.nheads
    comptime p_dim = M2_HEADDIM
    comptime n_state = M2_D_STATE
    var m = b * l
    var q0 = state.buf_len
    var t_work = q0 + l
    var qv = m2_q_eff()
    var nc = stages.nc

    trace.record_device[DType.float32](ctx, prefix + ".input.x", x, m * dm)

    # ---- S1-S3: the block RMSNorm, the REUSED Mamba-1 kernel.
    mamba_rms_norm(
        ctx, stages.norm_sumsq, stages.norm_out, x, w.norm_w, m, dm
    )
    _m2_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".norm.sumsq", stages.norm_sumsq, m
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".norm.out", stages.norm_out, m * dm
    )

    # ---- S4: in_proj (mamba2.py:211), gemm v1 OP_NT, k = d_model.
    mamba_proj_gemm(
        ctx, stages.in_proj, stages.norm_out, w.w_in, m, dip, dm, OP_NT
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".in_proj.out", stages.in_proj, m * dip
    )

    # ---- S5: A = -exp(A_log) (mamba2.py:182), the REUSED Mamba-1 kernel.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l1_a0 = stages.a_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a1 = w.a_log.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a2 = Int32(nh)
        def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2}:
            mamba_a_from_a_log_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2)
        host_launch(_launch_1, launch_count((_grid(nh), 1, 1), (MAMBA2_TPB, 1, 1)), 40)  # (lane w944a: these launches stated 0; one index's scalar operations from its cell's loops)
    else:
        ctx.enqueue_function[mamba_a_from_a_log_kernel](
            stages.a_out.unsafe_ptr(),
            w.a_log.unsafe_ptr(),
            Int32(nh),
            grid_dim=(_grid(nh), 1, 1),
            block_dim=(MAMBA2_TPB, 1, 1),
        )
    _m2_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".A.out", stages.a_out, nh
    )

    # ---- S6/S7: conv + SiLU over xBC; window updated out of place.
    comptime if IDN_MAMBA_CONV_CELL:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l2_a0 = stages.conv_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l2_a1 = stages.silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l2_a2 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l2_a3 = w.conv_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l2_a4 = w.conv_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l2_a5 = state.conv_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l2_a6 = Int32(b)
            var _l2_a7 = Int32(l)
            var _l2_a8 = Int32(di)
            var _l2_a9 = Int32(cd)
            var _l2_a10 = Int32(dip)
            def _launch_2(gid_: Int) {imm _l2_a0, imm _l2_a1, imm _l2_a2, imm _l2_a3, imm _l2_a4, imm _l2_a5, imm _l2_a6, imm _l2_a7, imm _l2_a8, imm _l2_a9, imm _l2_a10}:
                m2_conv_cell_kernel_cell(gid_, _l2_a0, _l2_a1, _l2_a2, _l2_a3, _l2_a4, _l2_a5, _l2_a6, _l2_a7, _l2_a8, _l2_a9, _l2_a10)
            host_launch(_launch_2, launch_count((_grid(b * l * cd), 1, 1), (MAMBA2_TPB, 1, 1)), 4 * M2_D_CONV + 48)
        else:
            ctx.enqueue_function[m2_conv_cell_kernel](
                stages.conv_out.unsafe_ptr(),
                stages.silu_out.unsafe_ptr(),
                stages.in_proj.unsafe_ptr(),
                w.conv_w.unsafe_ptr(),
                w.conv_b.unsafe_ptr(),
                state.conv_win.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(di),
                Int32(cd),
                Int32(dip),
                grid_dim=(_grid(b * l * cd), 1, 1),
                block_dim=(MAMBA2_TPB, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l3_a0 = stages.conv_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l3_a1 = stages.silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l3_a2 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l3_a3 = w.conv_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l3_a4 = w.conv_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l3_a5 = state.conv_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l3_a6 = Int32(b)
            var _l3_a7 = Int32(l)
            var _l3_a8 = Int32(di)
            var _l3_a9 = Int32(cd)
            var _l3_a10 = Int32(dip)
            def _launch_3(gid_: Int) {imm _l3_a0, imm _l3_a1, imm _l3_a2, imm _l3_a3, imm _l3_a4, imm _l3_a5, imm _l3_a6, imm _l3_a7, imm _l3_a8, imm _l3_a9, imm _l3_a10}:
                m2_conv_kernel_cell(gid_, _l3_a0, _l3_a1, _l3_a2, _l3_a3, _l3_a4, _l3_a5, _l3_a6, _l3_a7, _l3_a8, _l3_a9, _l3_a10)
            host_launch(_launch_3, launch_count((_grid(b * cd), 1, 1), (MAMBA2_TPB, 1, 1)), l * (4 * M2_D_CONV + 48))
        else:
            ctx.enqueue_function[m2_conv_kernel](
                stages.conv_out.unsafe_ptr(),
                stages.silu_out.unsafe_ptr(),
                stages.in_proj.unsafe_ptr(),
                w.conv_w.unsafe_ptr(),
                w.conv_b.unsafe_ptr(),
                state.conv_win.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(di),
                Int32(cd),
                Int32(dip),
                grid_dim=(_grid(b * cd), 1, 1),
                block_dim=(MAMBA2_TPB, 1, 1),
            )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l4_a0 = stages.conv_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a1 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a2 = state.conv_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a3 = Int32(b)
        var _l4_a4 = Int32(l)
        var _l4_a5 = Int32(di)
        var _l4_a6 = Int32(cd)
        var _l4_a7 = Int32(dip)
        def _launch_4(gid_: Int) {imm _l4_a0, imm _l4_a1, imm _l4_a2, imm _l4_a3, imm _l4_a4, imm _l4_a5, imm _l4_a6, imm _l4_a7}:
            m2_conv_window_kernel_cell(gid_, _l4_a0, _l4_a1, _l4_a2, _l4_a3, _l4_a4, _l4_a5, _l4_a6, _l4_a7)
        host_launch(_launch_4, launch_count((_grid(b * cd * M2_D_CONV), 1, 1), (MAMBA2_TPB, 1, 1)), 22)
    else:
        ctx.enqueue_function[m2_conv_window_kernel](
            stages.conv_win.unsafe_ptr(),
            stages.in_proj.unsafe_ptr(),
            state.conv_win.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(di),
            Int32(cd),
            Int32(dip),
            grid_dim=(_grid(b * cd * M2_D_CONV), 1, 1),
            block_dim=(MAMBA2_TPB, 1, 1),
        )
    _m2_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".conv.out", stages.conv_out, m * cd
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".silu.out", stages.silu_out, m * cd
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".conv.window", stages.conv_win, b * cd * M2_D_CONV
    )
    ctx.enqueue_copy(dst_buf=state.conv_win, src_buf=stages.conv_win)
    _m2_stage_sync(ctx, trace)

    # ---- working-sequence assembly (copies) + S9 over working rows.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l5_a0 = stages.xbc_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a1 = state.buf_xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a2 = stages.silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a3 = Int32(b)
        var _l5_a4 = Int32(l)
        var _l5_a5 = Int32(q0)
        var _l5_a6 = Int32(cd)
        var _l5_a7 = Int32(M2_CHUNK_SIZE)
        def _launch_5(gid_: Int) {imm _l5_a0, imm _l5_a1, imm _l5_a2, imm _l5_a3, imm _l5_a4, imm _l5_a5, imm _l5_a6, imm _l5_a7}:
            m2_assemble_xbc_kernel_cell(gid_, _l5_a0, _l5_a1, _l5_a2, _l5_a3, _l5_a4, _l5_a5, _l5_a6, _l5_a7)
        host_launch(_launch_5, launch_count((_grid(b * t_work * cd), 1, 1), (MAMBA2_TPB, 1, 1)), 22)
    else:
        ctx.enqueue_function[m2_assemble_xbc_kernel](
            stages.xbc_work.unsafe_ptr(),
            state.buf_xbc.unsafe_ptr(),
            stages.silu_out.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(cd),
            Int32(M2_CHUNK_SIZE),
            grid_dim=(_grid(b * t_work * cd), 1, 1),
            block_dim=(MAMBA2_TPB, 1, 1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l6_a0 = stages.dtraw_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a1 = state.buf_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a2 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a3 = Int32(b)
        var _l6_a4 = Int32(l)
        var _l6_a5 = Int32(q0)
        var _l6_a6 = Int32(nh)
        var _l6_a7 = Int32(di)
        var _l6_a8 = Int32(cd)
        var _l6_a9 = Int32(dip)
        var _l6_a10 = Int32(M2_CHUNK_SIZE)
        def _launch_6(gid_: Int) {imm _l6_a0, imm _l6_a1, imm _l6_a2, imm _l6_a3, imm _l6_a4, imm _l6_a5, imm _l6_a6, imm _l6_a7, imm _l6_a8, imm _l6_a9, imm _l6_a10}:
            m2_assemble_dtraw_kernel_cell(gid_, _l6_a0, _l6_a1, _l6_a2, _l6_a3, _l6_a4, _l6_a5, _l6_a6, _l6_a7, _l6_a8, _l6_a9, _l6_a10)
        host_launch(_launch_6, launch_count((_grid(b * t_work * nh), 1, 1), (MAMBA2_TPB, 1, 1)), 25)
    else:
        ctx.enqueue_function[m2_assemble_dtraw_kernel](
            stages.dtraw_work.unsafe_ptr(),
            state.buf_dtraw.unsafe_ptr(),
            stages.in_proj.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(nh),
            Int32(di),
            Int32(cd),
            Int32(dip),
            Int32(M2_CHUNK_SIZE),
            grid_dim=(_grid(b * t_work * nh), 1, 1),
            block_dim=(MAMBA2_TPB, 1, 1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l7_a0 = stages.dt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a1 = stages.dtraw_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a2 = w.dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a3 = Int32(b * t_work * nh)
        var _l7_a4 = Int32(nh)
        var _l7_a5 = dt_lo
        var _l7_a6 = dt_hi
        def _launch_7(gid_: Int) {imm _l7_a0, imm _l7_a1, imm _l7_a2, imm _l7_a3, imm _l7_a4, imm _l7_a5, imm _l7_a6}:
            m2_dt_kernel_cell(gid_, _l7_a0, _l7_a1, _l7_a2, _l7_a3, _l7_a4, _l7_a5, _l7_a6)
        host_launch(_launch_7, launch_count((_grid(b * t_work * nh), 1, 1), (MAMBA2_TPB, 1, 1)), 109)
    else:
        ctx.enqueue_function[m2_dt_kernel](
            stages.dt_work.unsafe_ptr(),
            stages.dtraw_work.unsafe_ptr(),
            w.dt_bias.unsafe_ptr(),
            Int32(b * t_work * nh),
            Int32(nh),
            dt_lo,
            dt_hi,
            grid_dim=(_grid(b * t_work * nh), 1, 1),
            block_dim=(MAMBA2_TPB, 1, 1),
        )
    _m2_stage_sync(ctx, trace)
    _record_work_slice(
        ctx, trace, prefix + ".dt.out", stages.dt_work, b, l, q0, nh
    )

    # THE REQUIRED-RED ARM (DEVIATION 786): the reference step's own
    # per-token recurrence replaces the resumption for the new token --
    # AND IT ENGAGES ONLY AT l == 1. A decode gate legitimately runs a
    # PREFILL leg (l > 1) through this same entry point before its
    # single-token steps, and the arm must leave those forwards untouched
    # (found at first arming: an unconditional raise here killed the armed
    # build inside its own reference prefill, before the arm's test was
    # ever reached). At l > 1 the armed build runs the profile path below,
    # clean; at l == 1 it substitutes the reference spelling and gate (d)
    # must FAIL on the decode token. `step_arm_engaged` is constant False
    # in every unarmed build and the branch compiles away.
    var step_arm_engaged = False
    comptime if SAB_STEP_UPSTREAM_RECURRENCE:
        if l == 1:
            step_arm_engaged = True
            comptime if HOST_COLUMN:
                ctx.synchronize()
                var _l8_a0 = stages.skip_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a1 = state.h.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a2 = stages.silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a3 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a4 = w.dt_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a5 = stages.a_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a6 = w.d_skip.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l8_a7 = Int32(b)
                var _l8_a8 = Int32(nh)
                var _l8_a9 = Int32(di)
                var _l8_a10 = Int32(cd)
                var _l8_a11 = Int32(dip)
                def _launch_8(gid_: Int) {imm _l8_a0, imm _l8_a1, imm _l8_a2, imm _l8_a3, imm _l8_a4, imm _l8_a5, imm _l8_a6, imm _l8_a7, imm _l8_a8, imm _l8_a9, imm _l8_a10, imm _l8_a11}:
                    m2_step_upstream_kernel_cell(gid_, _l8_a0, _l8_a1, _l8_a2, _l8_a3, _l8_a4, _l8_a5, _l8_a6, _l8_a7, _l8_a8, _l8_a9, _l8_a10, _l8_a11)
                host_launch(_launch_8, launch_count((_grid(b * nh * p_dim), 1, 1), (MAMBA2_TPB, 1, 1)), 8 * M2_D_STATE + 48)
            else:
                ctx.enqueue_function[m2_step_upstream_kernel](
                    stages.skip_out.unsafe_ptr(),
                    state.h.unsafe_ptr(),
                    stages.silu_out.unsafe_ptr(),
                    stages.in_proj.unsafe_ptr(),
                    w.dt_bias.unsafe_ptr(),
                    stages.a_out.unsafe_ptr(),
                    w.d_skip.unsafe_ptr(),
                    Int32(b),
                    Int32(nh),
                    Int32(di),
                    Int32(cd),
                    Int32(dip),
                    grid_dim=(_grid(b * nh * p_dim), 1, 1),
                    block_dim=(MAMBA2_TPB, 1, 1),
                )
            _m2_stage_sync(ctx, trace)
            # The card's SSD stages are not produced by this spelling;
            # record the working buffers as they stand (zeros) so the tag
            # list stays section 7's -- the gate reads skip.out onward,
            # which is where this arm must bite.
    if not step_arm_engaged:
        # ---- S10-S19 + h_last: the SSD core over the working sequence.
        ssd_forward(
            ctx,
            stages.xd_work,
            stages.da_work,
            stages.dacs,
            stages.seg_l,
            stages.cb_g,
            stages.ydiag_work,
            stages.decay,
            stages.cstate,
            stages.pass_states,
            stages.yoff_work,
            stages.y_work,
            stages.h_last,
            stages.xbc_work,
            stages.dt_work,
            stages.a_out,
            state.h,
            b,
            t_work,
            di,
            cd,
            nh,
            trace.enabled,
        )

    _record_work_slice(
        ctx, trace, prefix + ".xd.out", stages.xd_work, b, l, q0, nh * p_dim
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".dacs.out", stages.dacs, b * nh * nc * qv
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".seg.L", stages.seg_l, b * nc * nh * qv * qv
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".cb.G", stages.cb_g, b * nc * qv * qv
    )
    _record_work_slice(
        ctx,
        trace,
        prefix + ".ydiag.out",
        stages.ydiag_work,
        b,
        l,
        q0,
        nh * p_dim,
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".decay.states", stages.decay, b * nh * nc * qv
    )
    trace.record_device[DType.float32](
        ctx,
        prefix + ".cstate.out",
        stages.cstate,
        b * nc * nh * p_dim * n_state,
    )
    trace.record_device[DType.float32](
        ctx,
        prefix + ".pass.states",
        stages.pass_states,
        b * nc * nh * p_dim * n_state,
    )
    _record_work_slice(
        ctx,
        trace,
        prefix + ".yoff.out",
        stages.yoff_work,
        b,
        l,
        q0,
        nh * p_dim,
    )
    _record_work_slice(
        ctx, trace, prefix + ".scan.y", stages.y_work, b, l, q0, nh * p_dim
    )

    # ---- the buffer update: keep the last r = T mod Q working rows
    #      (copies; r == 0 empties the buffer). NOT run on an ENGAGED step
    #      arm, whose spelling carries no buffer; an armed build's l > 1
    #      prefill leg runs it normally.
    if not step_arm_engaged:
        var r = t_work - (t_work // qv) * qv
        if r > 0:
            comptime if HOST_COLUMN:
                ctx.synchronize()
                var _l9_a0 = state.buf_xbc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l9_a1 = state.buf_dtraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l9_a2 = stages.xbc_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l9_a3 = stages.dtraw_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l9_a4 = Int32(b)
                var _l9_a5 = Int32(t_work)
                var _l9_a6 = Int32(r)
                var _l9_a7 = Int32(cd)
                var _l9_a8 = Int32(nh)
                var _l9_a9 = Int32(M2_CHUNK_SIZE)
                def _launch_9(gid_: Int) {imm _l9_a0, imm _l9_a1, imm _l9_a2, imm _l9_a3, imm _l9_a4, imm _l9_a5, imm _l9_a6, imm _l9_a7, imm _l9_a8, imm _l9_a9}:
                    m2_buffer_update_kernel_cell(gid_, _l9_a0, _l9_a1, _l9_a2, _l9_a3, _l9_a4, _l9_a5, _l9_a6, _l9_a7, _l9_a8, _l9_a9)
                host_launch(_launch_9, launch_count((_grid(b * r * (cd + nh)), 1, 1), (MAMBA2_TPB, 1, 1)), 24)
            else:
                ctx.enqueue_function[m2_buffer_update_kernel](
                    state.buf_xbc.unsafe_ptr(),
                    state.buf_dtraw.unsafe_ptr(),
                    stages.xbc_work.unsafe_ptr(),
                    stages.dtraw_work.unsafe_ptr(),
                    Int32(b),
                    Int32(t_work),
                    Int32(r),
                    Int32(cd),
                    Int32(nh),
                    Int32(M2_CHUNK_SIZE),
                    grid_dim=(_grid(b * r * (cd + nh)), 1, 1),
                    block_dim=(MAMBA2_TPB, 1, 1),
                )
            _m2_stage_sync(ctx, trace)
        state.buf_len = r

    # ---- S20: the D residual (skipped by an ENGAGED step arm, which
    #      wrote skip_out itself).
    if not step_arm_engaged:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l10_a0 = stages.skip_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a1 = stages.y_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a2 = stages.silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a3 = w.d_skip.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a4 = Int32(b)
            var _l10_a5 = Int32(l)
            var _l10_a6 = Int32(q0)
            var _l10_a7 = Int32(nh)
            var _l10_a8 = Int32(cd)
            def _launch_10(gid_: Int) {imm _l10_a0, imm _l10_a1, imm _l10_a2, imm _l10_a3, imm _l10_a4, imm _l10_a5, imm _l10_a6, imm _l10_a7, imm _l10_a8}:
                m2_skip_kernel_cell(gid_, _l10_a0, _l10_a1, _l10_a2, _l10_a3, _l10_a4, _l10_a5, _l10_a6, _l10_a7, _l10_a8)
            host_launch(_launch_10, launch_count((_grid(m * nh * p_dim), 1, 1), (MAMBA2_TPB, 1, 1)), 16)
        else:
            ctx.enqueue_function[m2_skip_kernel](
                stages.skip_out.unsafe_ptr(),
                stages.y_work.unsafe_ptr(),
                stages.silu_out.unsafe_ptr(),
                w.d_skip.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(q0),
                Int32(nh),
                Int32(cd),
                grid_dim=(_grid(m * nh * p_dim), 1, 1),
                block_dim=(MAMBA2_TPB, 1, 1),
            )
        _m2_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".skip.out", stages.skip_out, m * nh * p_dim
    )

    # ---- S21: gate FIRST (DEVIATION 787), then the REUSED Mamba-1
    #      RMSNorm machinery over d_ssm = d_inner.
    comptime if SAB_GATE_NORM_BEFORE:
        # SABOTAGE: norm_before_gate=True's spelling -- norm skip_out
        # first, gate AFTER. gnorm.gate then holds the pre-gate normed
        # rows, and everything from gnorm.gate onward must move.
        mamba_rms_norm(
            ctx,
            stages.gnorm_sumsq,
            stages.gnorm_gate,
            stages.skip_out,
            w.gnorm_w,
            m,
            di,
        )
        _m2_stage_sync(ctx, trace)
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l11_a0 = stages.gnorm_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l11_a1 = stages.gnorm_gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l11_a2 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l11_a3 = Int32(m * di)
            var _l11_a4 = Int32(di)
            var _l11_a5 = Int32(dip)
            def _launch_11(gid_: Int) {imm _l11_a0, imm _l11_a1, imm _l11_a2, imm _l11_a3, imm _l11_a4, imm _l11_a5}:
                m2_gate_kernel_cell(gid_, _l11_a0, _l11_a1, _l11_a2, _l11_a3, _l11_a4, _l11_a5)
            host_launch(_launch_11, launch_count((_grid(m * di), 1, 1), (MAMBA2_TPB, 1, 1)), 51)
        else:
            ctx.enqueue_function[m2_gate_kernel](
                stages.gnorm_out.unsafe_ptr(),
                stages.gnorm_gate.unsafe_ptr(),
                stages.in_proj.unsafe_ptr(),
                Int32(m * di),
                Int32(di),
                Int32(dip),
                grid_dim=(_grid(m * di), 1, 1),
                block_dim=(MAMBA2_TPB, 1, 1),
            )
        _m2_stage_sync(ctx, trace)
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l12_a0 = stages.gnorm_gate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a1 = stages.skip_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a2 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l12_a3 = Int32(m * di)
            var _l12_a4 = Int32(di)
            var _l12_a5 = Int32(dip)
            def _launch_12(gid_: Int) {imm _l12_a0, imm _l12_a1, imm _l12_a2, imm _l12_a3, imm _l12_a4, imm _l12_a5}:
                m2_gate_kernel_cell(gid_, _l12_a0, _l12_a1, _l12_a2, _l12_a3, _l12_a4, _l12_a5)
            host_launch(_launch_12, launch_count((_grid(m * di), 1, 1), (MAMBA2_TPB, 1, 1)), 51)
        else:
            ctx.enqueue_function[m2_gate_kernel](
                stages.gnorm_gate.unsafe_ptr(),
                stages.skip_out.unsafe_ptr(),
                stages.in_proj.unsafe_ptr(),
                Int32(m * di),
                Int32(di),
                Int32(dip),
                grid_dim=(_grid(m * di), 1, 1),
                block_dim=(MAMBA2_TPB, 1, 1),
            )
        _m2_stage_sync(ctx, trace)
        mamba_rms_norm(
            ctx,
            stages.gnorm_sumsq,
            stages.gnorm_out,
            stages.gnorm_gate,
            w.gnorm_w,
            m,
            di,
        )
        _m2_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".gnorm.gate", stages.gnorm_gate, m * di
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".gnorm.sumsq", stages.gnorm_sumsq, m
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".gnorm.out", stages.gnorm_out, m * di
    )

    # ---- S4: out_proj (mamba2.py:275), gemm v1 OP_NT, k = d_inner.
    # ---- S22: residual (HF :630), the REUSED Mamba-1 kernel.
    mamba_proj_gemm(
        ctx, stages.out_proj, stages.gnorm_out, w.w_out, m, dm, di, OP_NT
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".out_proj.out", stages.out_proj, m * dm
    )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l13_a0 = stages.residual_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l13_a1 = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l13_a2 = stages.out_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l13_a3 = Int32(m * dm)
        def _launch_13(gid_: Int) {imm _l13_a0, imm _l13_a1, imm _l13_a2, imm _l13_a3}:
            residual_add_kernel_cell(gid_, _l13_a0, _l13_a1, _l13_a2, _l13_a3)
        host_launch(_launch_13, launch_count((_grid(m * dm), 1, 1), (MAMBA2_TPB, 1, 1)), 8)
    else:
        ctx.enqueue_function[residual_add_kernel](
            stages.residual_out.unsafe_ptr(),
            x.unsafe_ptr(),
            stages.out_proj.unsafe_ptr(),
            Int32(m * dm),
            grid_dim=(_grid(m * dm), 1, 1),
            block_dim=(MAMBA2_TPB, 1, 1),
        )
    _m2_stage_sync(ctx, trace)
    comptime if IDN_MAMBA_GEMM_WS:
        # lane fam-lm: the projection GEMMs no longer wait (idn_gemm_ws.mojo),
        # so the forward completes here, once, before any caller can release
        # an operand; main's out_proj GEMM wait stood two launches earlier.
        if not trace.enabled:
            ctx.synchronize()
    trace.record_device[DType.float32](
        ctx, prefix + ".residual.out", stages.residual_out, m * dm
    )

    # ---- section 5's report stage.
    trace.record_device[DType.float32](
        ctx, prefix + ".ssd.h_last", stages.h_last, b * nh * p_dim * n_state
    )


def mamba2_step(
    ctx: DeviceContext,
    mut stages: Mamba2DeviceStages,
    mut state: Mamba2DeviceState,
    mut w: Mamba2DeviceWeights,
    mut x_token: DeviceBuffer[DType.float32],
    b: Int,
    dt_lo: Float32,
    dt_hi: Float32,
    mut trace: IdentityTrace,
    prefix: String,
) raises:
    """`Mamba2.step`'s semantics (:280 "1 token at a time"), the profile's
    spelling: `mamba2_block_forward` at l = 1 with the state carried --
    prefill resumption, DEVIATION 786. No arithmetic of its own."""
    mamba2_block_forward(
        ctx, stages, state, w, x_token, b, 1, dt_lo, dt_hi, trace, prefix
    )
