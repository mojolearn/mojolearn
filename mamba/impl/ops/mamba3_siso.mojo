# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Mamba-3 SISO core ON THE DEVICE -- seams S7-S20 and S22 plus the
four report pieces -- under profile `mojolearn.identical.mamba3.siso.fp32.v1`
(`mamba/IDENTICAL_MAMBA3_CONTRACT.md`).

Reference: the chunked schedule SHAPE is
`mamba_ssm/ops/triton/mamba3/mamba3_siso_fwd.py::mamba3_siso_fwd_kernel`
(state-spaces/mamba `e9594ce`; phase 1 :276-351, phase 2 :353-451, the
final-state pick :709-729) with the VALUES pinned to
`tests/ops/triton/test_mamba3_siso.py::mamba3_siso_fwd_ref` (:149-340) as
the contract's section 4 spells them; the angle chain's shape is
`ops/triton/mamba3/angle_dt.py` (:83-122) with its per-chunk mod placement
REFUSED (DEVIATION 829). The kernel's exp2*log2e respelling, its PTX
`cos.approx`/`sin.approx`/`tanh.approx` (utils.py:13-69), its inert
`min(., 0.0)` guard (:412) and its `tl.cumsum`/`tl.sum`/`tl.dot` trees are
NOT pinned -- `identical_exp`, DEVIATION 820's `portable_cosf`/
`portable_sinf`, `identical_tanh`/`identical_sigmoid` and the mamba2
S11/DEVIATION-782 serial spellings are inherited over them. The block
around this core is `mamba/impl/modules/mamba3.mojo`; the host
oracle `mamba/checks/mamba3_oracle.mojo` is the ANSWER bit for bit, and
this file is an independent transcription of the same order sharing only
`checks/numerics.mojo` with it.

WHY NO FLOAT CROSSES A THREAD BOUNDARY IN THIS FILE (the mamba2 rule,
unchanged): every kernel owns its output cell entirely -- the angle
recurrence is one thread per (b, h, angle-index) serial chain; the dacs
cumsum and each segsum column are one thread per serial chain; every
contraction cell (S14's QK dot, S16's s and its fold, S17's read-out,
S20's increment) is one thread computing its gemm-v1 leaf IN REGISTERS
(every core contraction has k <= 128, ONE leaf -- see DEVIATION 834); the
inter-chunk pass is one thread per (b, h, p, n) walking chunks serially.
No shared memory, no warp primitive, no atomic, no cross-block reduction.
Contract clauses 8(b) and 8(c) are properties of this SHAPE.

THE DEVIATIONS IMPLEMENTED HERE (contract section 9 + the oracle's; cited,
never renumbered): 827 (`m3_q_eff()` below is the ONE place the
CHUNK_SIZE_32 arm may rebuild Q); 828 (portable trig pair on the one
rotation spelling both paths share; interleaved (2i, 2i+1) pairs;
UNFUSED two-product rotation; pairs >= num_rope_angles are STRUCTURAL
identity -- biased values copied, no trig ever computed); 829 (per-token
serial angle recurrence, mod 2pi EVERY step; ANGLE_MOD_PER_CHUNK and
ANGLE_MOD_AT_END are this file's arms); 830 (strict-causal S16 with the
diagonal STRUCTURAL +0.0; the diagonal rides S14's gamma-scaled
pre-rotation dot into S18's one add; DIAG_INCLUDE_SUBTRACT is the arm);
831/832 (the working-sequence schedule: the serial pass hands the block
the state ENTERING THE LAST WORKING CHUNK -- the sealed boundary -- as
the carried h, and `h_last` after the final padded chunk as the report);
833 (`y = ftz(ystate + yintra)`, ystate first -- the kernel's accumulator
order, fwd:406-418); S22's resumption correction takes the NORMATIVE
reference's scalar-first association (:266-267) over the kernel's
(fwd:371), the RESUME_KERNEL_ASSOC arm keeping the kernel's.

DEVIATION 834 (NEW, this file owns it) -- FOLD_SERIAL_ZERO_SEED HAS NO
WITNESSABLE IN-CORE SITE AT Q = 64. Contract section 8f lists the arm as
an inherited survivor, but every contraction this core spells has
k <= 128 (in_proj/out_proj are the gemm lane's own code; in-core k is 128
for the n-contractions and Q = 64 for the j/row folds), and
`contract_leaf_size` makes k <= 128 ONE serial ascending leaf -- the
"serial chain replaces the balanced fold" arm is then bit-identical to
the profile, i.e. VACUOUS BY CONSTRUCTION, and an arm that cannot be
witnessed may not be credited (the contract's own 8f rule, which
outranks the survivor list). The flag is still DEFINED here so the armed
build exists and REFUSES BY NAME in the check (never passes, never
silently skips); the fold arm's real site stays the gemm lane's own
certified arms at k > 128.

THE SABOTAGE ARMS THIS FILE OWNS (contract 8f; each a compile-time
alternative spelling of ONE clause, OFF unless -D-named; the check
INVERTS its verdict when one is armed):

    MOJOLEARN_MAMBA3_SABOTAGE_SEGSUM_DESCENDING    dacs/seg folds reversed
    MOJOLEARN_MAMBA3_SABOTAGE_CHUNK_SIZE_32        Q rebuilt at 32 (827's falsifier)
    MOJOLEARN_MAMBA3_SABOTAGE_TRAP_LEFT_ONLY       S15 consumes gamma, not scale (Euler)
    MOJOLEARN_MAMBA3_SABOTAGE_ANGLE_MOD_PER_CHUNK  angle_dt.py's mod placement
    MOJOLEARN_MAMBA3_SABOTAGE_ANGLE_MOD_AT_END     fwd_ref's mod placement
    MOJOLEARN_MAMBA3_SABOTAGE_ROTATE_HALF_SPLIT    the MIMO (i, i+N/2) pairing (828's falsifier)
    MOJOLEARN_MAMBA3_SABOTAGE_DIAG_INCLUDE_SUBTRACT  fwd_ref's diagonal at S18 (830's falsifier)
    MOJOLEARN_MAMBA3_SABOTAGE_STATE_TERM_SCALE_FIRST  S17 decay-into-q before the contraction
    MOJOLEARN_MAMBA3_SABOTAGE_RESUME_KERNEL_ASSOC  S22 spelled with fwd:371's association
    MOJOLEARN_MAMBA3_SABOTAGE_FOLD_SERIAL_ZERO_SEED  DEFINED, refused VACUOUS (DEVIATION 834)

The block file owns A_FLOOR_UNCLAMPED and STEP_UPSTREAM_RECURRENCE.

TRAP_LEFT_ONLY is spelled at S15 (the CONSUMPTION site: k_scaled uses
gamma instead of scale) rather than inside S9, ON PURPOSE: the contract's
8f table requires the arm's FIRST moved stage to be `kscale.out`, and
`trap.scale` is itself a recorded stage that an S9-site arm would move
first. The armed build's trap.scale stays the profile's; only what the
fold consumes changes -- one clause, one site.

Padding (contract section 3): every intra-chunk structure is ALWAYS
length Q; a padded row's q/k/v/dt/sigma/ADT contribute exact-zero
products; padded dacs positions COPY the last real value; the LAST REAL
TOKEN's shifted operands are STRUCTURAL +0.0 (its beta' leg belongs to
the next call -- the trapezoid's seam).

EVERYTHING HERE IS RUN OWED. No kernel below has compiled or run; the
commands live in `mamba/checks/mamba3_check.mojo`'s header.
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu import block_dim, block_idx, thread_idx
from std.time import perf_counter_ns
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext

from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.kernel_matrix import COLUMN_AMD, COLUMN_NVIDIA, TARGET_COLUMN, column_max_block_size, lib_smem_page_fits_for

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
# Mamba-3 (lane neural-blocks-3-m3): the trapezoid's math, written once (S8's ADT and sigma, S9's gamma
# and beta'); the generic op and the decode step call the same bodies
from autograd.kernels.mamba3_trapezoid_body import (
    SAB3_TRAP_LEFT_ONLY,
    m3_adt,
    m3_trap_sigma,
    m3_trap_gamma,
    m3_trap_beta_pre,
)
from checks.numerics import (
    identical_mul,
    ftz,
    identical_div,
    identical_exp,
    identical_mul_add,
    identical_sigmoid,
    identical_silu,
    identical_tanh,
    portable_cosf,
    portable_sinf,
)
# TOMBSTONE: MOJOLEARN_AFN_MAMBA3_SISO_FUSED (with MOJOLEARN_AFN26_MAMBA3_THREADS64/256) (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch
from mamba.checks.mamba3_fixture import (
    M3_CHUNK_SIZE,
    M3_D_STATE,
    M3_HEADDIM,
    M3_NUM_ROPE_ANGLES,
    M3_PI,
    M3_TWO_PI,
)


def m3_phase_tick(ctx: DeviceContext, mut tick: Int, name: String) raises:
    comptime if is_defined["MOJOLEARN_MAMBA3_PHASE_TIMERS"]():
        ctx.synchronize()
        var now = Int(perf_counter_ns())
        print("M3_PHASE", name, Float64(now - tick) / 1e6)
        tick = now


def m3_mod_2pi(x: Float32) -> Float32:
    """DEVIATION 829's composed mod: `ftz(x - identical_mul(2pi,
    floor(identical_div(x, 2pi))))`, floor exact, 2pi the pinned bits
    (0x40C90FDB). This file's own transcription of the composition, the
    pinned_mul rule."""
    from std.math import floor

    # ONE rounding, as every 0.8.19 build computed it: the old pin,
    # `fma(a, b, -0.0)`, folded to a contractable product that fused
    # into this subtract. Spelled out now that pinned_mul truly pins (lane/pinned-mul-contract-free).
    return ftz(
        identical_mul_add(-M3_TWO_PI, floor(identical_div(x, M3_TWO_PI)), x)
    )


# ===========================================================================
# Sabotage arms (see header).
# ===========================================================================

comptime SAB3_SEGSUM_DESCENDING = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_SEGSUM_DESCENDING"
]()
comptime SAB3_CHUNK_SIZE_32 = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_CHUNK_SIZE_32"
]()
# SAB3_TRAP_LEFT_ONLY is defined in autograd/kernels/mamba3_trapezoid_body.mojo (the trapezoid's state
# body reads it too) and imported above (lane neural-blocks-3-m3, 2026-11-22).
comptime SAB3_ANGLE_MOD_PER_CHUNK = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_ANGLE_MOD_PER_CHUNK"
]()
comptime SAB3_ANGLE_MOD_AT_END = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_ANGLE_MOD_AT_END"
]()
comptime SAB3_ROTATE_HALF_SPLIT = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_ROTATE_HALF_SPLIT"
]()
comptime SAB3_DIAG_INCLUDE_SUBTRACT = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_DIAG_INCLUDE_SUBTRACT"
]()
comptime SAB3_STATE_TERM_SCALE_FIRST = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_STATE_TERM_SCALE_FIRST"
]()
comptime SAB3_RESUME_KERNEL_ASSOC = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_RESUME_KERNEL_ASSOC"
]()
comptime SAB3_FOLD_SERIAL_ZERO_SEED = is_defined[
    "MOJOLEARN_MAMBA3_SABOTAGE_FOLD_SERIAL_ZERO_SEED"
]()

comptime SISO3_ANY_SABOTAGE = (
    SAB3_SEGSUM_DESCENDING
    or SAB3_CHUNK_SIZE_32
    or SAB3_TRAP_LEFT_ONLY
    or SAB3_ANGLE_MOD_PER_CHUNK
    or SAB3_ANGLE_MOD_AT_END
    or SAB3_ROTATE_HALF_SPLIT
    or SAB3_DIAG_INCLUDE_SUBTRACT
    or SAB3_STATE_TERM_SCALE_FIRST
    or SAB3_RESUME_KERNEL_ASSOC
    or SAB3_FOLD_SERIAL_ZERO_SEED
)


def siso3_sabotage_name() -> String:
    comptime if SAB3_SEGSUM_DESCENDING:
        return String("SEGSUM_DESCENDING")
    comptime if SAB3_CHUNK_SIZE_32:
        return String("CHUNK_SIZE_32")
    comptime if SAB3_TRAP_LEFT_ONLY:
        return String("TRAP_LEFT_ONLY")
    comptime if SAB3_ANGLE_MOD_PER_CHUNK:
        return String("ANGLE_MOD_PER_CHUNK")
    comptime if SAB3_ANGLE_MOD_AT_END:
        return String("ANGLE_MOD_AT_END")
    comptime if SAB3_ROTATE_HALF_SPLIT:
        return String("ROTATE_HALF_SPLIT")
    comptime if SAB3_DIAG_INCLUDE_SUBTRACT:
        return String("DIAG_INCLUDE_SUBTRACT")
    comptime if SAB3_STATE_TERM_SCALE_FIRST:
        return String("STATE_TERM_SCALE_FIRST")
    comptime if SAB3_RESUME_KERNEL_ASSOC:
        return String("RESUME_KERNEL_ASSOC")
    comptime if SAB3_FOLD_SERIAL_ZERO_SEED:
        return String("FOLD_SERIAL_ZERO_SEED")
    return String("none")


def m3_q_eff() -> Int:
    """THE chunk size the build runs. DEVIATION 827 (783's standing at
    the new value): Q = 64 is a profile constant; this function is the
    ONE site the CHUNK_SIZE_32 arm may touch, and everything downstream
    derives from its answer."""
    comptime if SAB3_CHUNK_SIZE_32:
        return 32
    return M3_CHUNK_SIZE


def m3_n_chunks(t_work: Int) -> Int:
    var qv = m3_q_eff()
    var nc = (t_work + qv - 1) // qv
    if nc < 1:
        nc = 1
    return nc


# ===========================================================================
# Launch geometry: an EXECUTION-plan quantity. No kernel reads block
# geometry in any expression that reaches a fold boundary or a seed.
# ===========================================================================

comptime MAMBA3_TPB = 128


def _grid(n: Int) -> Int:
    var g = (n + MAMBA3_TPB - 1) // MAMBA3_TPB
    if g < 1:
        return 1
    return g


# ===========================================================================
# S7 (ADT = A * dt, PRODUCT) + S8 (sigma(trap)) for the NEW working rows,
# plus the dt copy into the working array. One thread per (b, li, h).
# ===========================================================================


def m3_pre_kernel(
    adt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    sig_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    a_new: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    dt_new: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    dip_in: Int32,
    c_trap_in: Int32,
):
    m3_pre_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), adt_work, sig_work, dt_work, a_new, dt_new, in_proj, b_in, l_in, q0_in, nh_in, dip_in, c_trap_in)


@always_inline
def m3_pre_kernel_cell(gid_: Int,
    adt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    sig_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    a_new: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    dt_new: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    dip_in: Int32,
    c_trap_in: Int32,
):
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var dip = Int(dip_in)
    var c_trap = Int(c_trap_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * l * nh:
        return
    var bb = cell // (l * nh)
    var rem = cell - bb * l * nh
    var li = rem // nh
    var hh = rem - li * nh
    var mm = bb * l + li
    var widx = (bb * t_work + q0 + li) * nh + hh
    var dtv = dt_new.unsafe_load(mm * nh + hh)
    dt_work.unsafe_store(widx, dtv)  # copy, not a seam
    adt_work.unsafe_store(widx, m3_adt(a_new.unsafe_load(mm * nh + hh), dtv))
    sig_work.unsafe_store(widx, m3_trap_sigma(in_proj.unsafe_load(mm * dip + c_trap + hh)))


# ===========================================================================
# S9 -- gamma, beta', scale over ALL working rows. The shifted operands
# past the sequence end are STRUCTURAL +0.0 (the trapezoid's seam). One
# thread per (b, t, h).
# ===========================================================================


def m3_scale_kernel(
    gamma_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    betap_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    scale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    sig_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
):
    m3_scale_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), gamma_work, betap_work, scale_work, dt_work, sig_work, b_in, t_in, nh_in)


@always_inline
def m3_scale_kernel_cell(gid_: Int,
    gamma_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    betap_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    scale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    sig_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
):
    var b = Int(b_in)
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var cell = gid_
    if cell >= b * t_work * nh:
        return
    var bb = cell // (t_work * nh)
    var rem = cell - bb * t_work * nh
    var t = rem // nh
    var hh = rem - t * nh
    var g = m3_trap_gamma(dt_work.unsafe_load(cell), sig_work.unsafe_load(cell))
    var bp = Float32(0.0)
    if t + 1 < t_work:
        var nxt = (bb * t_work + t + 1) * nh + hh
        bp = m3_trap_beta_pre(dt_work.unsafe_load(nxt), sig_work.unsafe_load(nxt))
    gamma_work.unsafe_store(cell, g)
    betap_work.unsafe_store(cell, bp)
    scale_work.unsafe_store(cell, ftz(g + bp))


# ===========================================================================
# S10 -- the angle recurrence: SERIAL per token, mod 2pi EVERY step
# (DEVIATION 829), theta_-1 = the carried angle state. One thread per
# (b, h, angle-index) walking the NEW tokens. Owns ANGLE_MOD_PER_CHUNK
# (angle_dt.py:104-117's placement) and ANGLE_MOD_AT_END (fwd_ref
# :252-257's placement) -- both differ from the profile exactly when a
# 2pi-seam crossing occurs before the last token, the witnessed property.
# ===========================================================================


def m3_angle_rate(raw: Float32) -> Float32:
    """Shared S10 rate, so diagnostic captures use the exact forward operand."""
    return ftz(identical_mul(identical_tanh(ftz(raw)), M3_PI))


# TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_ANGLE_INCREMENT (unmeasured old path: the S10 increment computed inside the serial angle chain; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at ed49dbc8f8.
# Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_ANGLE_INCREMENT.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.


def m3_angle_increment_kernel(
    increments: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    dt_work: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, q0_in: Int32, nh_in: Int32,
    dip_in: Int32, c_ang_in: Int32,
):
    m3_angle_increment_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), increments, in_proj, dt_work, b_in, l_in, q0_in, nh_in, dip_in, c_ang_in)


@always_inline
def m3_angle_increment_kernel_cell(gid_: Int,
    increments: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    dt_work: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, q0_in: Int32, nh_in: Int32,
    dip_in: Int32, c_ang_in: Int32,
):
    # tanh and rate*dt are independent of the recurrent angle. Materialize
    # their already-rounded result in theta_out before its owning chain
    # consumes and overwrites it. The serial mod-2pi chain is unchanged.
    comptime r_ang = M3_NUM_ROPE_ANGLES
    var cell = gid_
    var l = Int(l_in)
    var nh = Int(nh_in)
    var q0 = Int(q0_in)
    if cell >= Int(b_in) * l * nh * r_ang:
        return
    var mm = cell // (nh * r_ang)
    var bb = mm // l
    var li = mm % l
    var hh = (cell // r_ang) % nh
    var r = cell % r_ang
    var a = m3_angle_rate(in_proj.unsafe_load(mm * Int(dip_in) + Int(c_ang_in) + r))
    var inc = ftz(identical_mul(a, ftz(dt_work.unsafe_load((bb * (q0 + l) + q0 + li) * nh + hh))))
    increments.unsafe_store(cell, inc)


def m3_angle_kernel(
    theta_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, R]
    theta_state: MutPointer[Float32, MutAnyOrigin],  # [B, H, R] in/out
    theta_last: MutPointer[Float32, MutAnyOrigin],  # [B, H, R] report
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    dip_in: Int32,
    c_ang_in: Int32,
):
    m3_angle_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), theta_out, theta_state, theta_last, in_proj, dt_work, b_in, l_in, q0_in, nh_in, dip_in, c_ang_in)


@always_inline
def m3_angle_kernel_cell(gid_: Int,
    theta_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, R]
    theta_state: MutPointer[Float32, MutAnyOrigin],  # [B, H, R] in/out
    theta_last: MutPointer[Float32, MutAnyOrigin],  # [B, H, R] report
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    dip_in: Int32,
    c_ang_in: Int32,
):
    comptime r_ang = M3_NUM_ROPE_ANGLES
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var dip = Int(dip_in)
    var c_ang = Int(c_ang_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * nh * r_ang:
        return
    var bb = cell // (nh * r_ang)
    var rem = cell - bb * nh * r_ang
    var hh = rem // r_ang
    var r = rem - hh * r_ang
    var run = ftz(theta_state.unsafe_load(cell))
    var qv = m3_q_eff()
    for li in range(l):
        var mm = bb * l + li
        var inc = theta_out.unsafe_load((mm * nh + hh) * r_ang + r)
        comptime if SAB3_ANGLE_MOD_PER_CHUNK:
            # SABOTAGE (829's falsifier 1): accumulate UNMODDED within a
            # working chunk, mod the OUTPUTS per element and the running
            # state only at chunk boundaries (angle_dt.py:104-117).
            run = ftz(run + inc)
            theta_out.unsafe_store((mm * nh + hh) * r_ang + r, m3_mod_2pi(run))
            if ((q0 + li + 1) - ((q0 + li + 1) // qv) * qv) == 0:
                run = m3_mod_2pi(run)
        else:
            comptime if SAB3_ANGLE_MOD_AT_END:
                # SABOTAGE (829's falsifier 2): the whole-sequence cumsum
                # unmodded, mod once per emitted element (fwd_ref
                # :252-257); the carried state is the modded last value.
                run = ftz(run + inc)
                theta_out.unsafe_store(
                    (mm * nh + hh) * r_ang + r, m3_mod_2pi(run)
                )
            else:
                run = m3_mod_2pi(ftz(run + inc))
                theta_out.unsafe_store((mm * nh + hh) * r_ang + r, run)
    comptime if SAB3_ANGLE_MOD_PER_CHUNK:
        run = m3_mod_2pi(run)
    comptime if SAB3_ANGLE_MOD_AT_END:
        run = m3_mod_2pi(run)
    theta_state.unsafe_store(cell, run)
    theta_last.unsafe_store(cell, run)


# TOMBSTONE: MOJOLEARN_IDN_M3_ANGLE_PARALLEL (unmeasured opt-in arm: the exact-integer parallel S10 angle chain; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 42ef6d7c75.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_ANGLE_PARALLEL.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_M3_ANGLE_BLOCK_32 (unmeasured timing arm of the M3_ANGLE_PARALLEL candidate; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 1ec110c4c3.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_ANGLE_BLOCK_32.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_M3_ANGLE_BLOCK_128 (unmeasured timing arm of the M3_ANGLE_PARALLEL candidate; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 9129bd2aa9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_ANGLE_BLOCK_128.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: M3_ANGLE_PARALLEL = False, the M3_ANGLE_Q_* / M3_ANGLE_INV_TWO_PI constants and the
# m3_angle_q_to_theta / _round / _from_inc / _from_state helpers removed with the folded arm of mamba/impl/modules/mamba3.mojo.)


# TOMBSTONE: MOJOLEARN_IDN_M3_ANGLE_PARALLEL (unmeasured opt-in arm: the exact-integer parallel S10 angle chain; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 42ef6d7c75.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_ANGLE_PARALLEL.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.


# ===========================================================================
# S12 (bias AFTER the norm) + S11/S13 (portable trig pair, interleaved
# (2i, 2i+1) pairs, UNFUSED two-product rotation; pairs >= R structurally
# unrotated -- DEVIATION 828). One thread per (b, li, h, pair). Owns
# ROTATE_HALF_SPLIT (the MIMO (i, i+N/2) pairing, mamba3.py:360-363's own
# note names it as the OTHER permutation).
# ===========================================================================


def m3_rot_kernel(
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    theta_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, R]
    bcb: MutPointer[Float32, MutAnyOrigin],  # [M, N] normed B
    bcc: MutPointer[Float32, MutAnyOrigin],  # [M, N] normed C
    b_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    c_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
):
    m3_rot_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), rotq_work, rotk_work, theta_out, bcb, bcc, b_bias, c_bias, b_in, l_in, q0_in, nh_in)


@always_inline
def m3_rot_kernel_cell(gid_: Int,
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    theta_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, R]
    bcb: MutPointer[Float32, MutAnyOrigin],  # [M, N] normed B
    bcc: MutPointer[Float32, MutAnyOrigin],  # [M, N] normed C
    b_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    c_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime r_ang = M3_NUM_ROPE_ANGLES
    comptime n_pairs = M3_D_STATE // 2
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * l * nh * n_pairs:
        return
    var bb = cell // (l * nh * n_pairs)
    var rem = cell - bb * l * nh * n_pairs
    var li = rem // (nh * n_pairs)
    var rem2 = rem - li * nh * n_pairs
    var hh = rem2 // n_pairs
    var j = rem2 - hh * n_pairs
    var mm = bb * l + li
    var e0 = 2 * j
    var e1 = 2 * j + 1
    var rotated = j < r_ang
    var th_idx = j
    comptime if SAB3_ROTATE_HALF_SPLIT:
        # SABOTAGE (828's falsifier): the MIMO half-split permutation --
        # element j paired with element j + N/2, angle j, for j < R;
        # elements [R, N/2) and [N/2 + R, N) unrotated.
        e0 = j
        e1 = j + n_state // 2
        rotated = j < r_ang
        th_idx = j
    var q0v = ftz(
        ftz(bcc.unsafe_load(mm * n_state + e0))
        + ftz(c_bias.unsafe_load(hh * n_state + e0))
    )
    var q1v = ftz(
        ftz(bcc.unsafe_load(mm * n_state + e1))
        + ftz(c_bias.unsafe_load(hh * n_state + e1))
    )
    var k0v = ftz(
        ftz(bcb.unsafe_load(mm * n_state + e0))
        + ftz(b_bias.unsafe_load(hh * n_state + e0))
    )
    var k1v = ftz(
        ftz(bcb.unsafe_load(mm * n_state + e1))
        + ftz(b_bias.unsafe_load(hh * n_state + e1))
    )
    var base = ((bb * t_work + q0 + li) * nh + hh) * n_state
    if rotated:
        var th = ftz(
            theta_out.unsafe_load((mm * nh + hh) * r_ang + th_idx)
        )
        var cv = ftz(portable_cosf(th))
        var sv = ftz(portable_sinf(th))
        rotq_work.unsafe_store(
            base + e0,
            ftz(ftz(identical_mul(q0v, cv)) - ftz(identical_mul(q1v, sv))),
        )
        rotq_work.unsafe_store(
            base + e1,
            ftz(ftz(identical_mul(q0v, sv)) + ftz(identical_mul(q1v, cv))),
        )
        rotk_work.unsafe_store(
            base + e0,
            ftz(ftz(identical_mul(k0v, cv)) - ftz(identical_mul(k1v, sv))),
        )
        rotk_work.unsafe_store(
            base + e1,
            ftz(ftz(identical_mul(k0v, sv)) + ftz(identical_mul(k1v, cv))),
        )
    else:
        # STRUCTURAL identity: never-computed trig (DEVIATION 828 --
        # bit-equal to the references' cos-1/sin-0 pad spellings).
        rotq_work.unsafe_store(base + e0, q0v)
        rotq_work.unsafe_store(base + e1, q1v)
        rotk_work.unsafe_store(base + e0, k0v)
        rotk_work.unsafe_store(base + e1, k1v)


# ===========================================================================
# S14 -- the pre-rotation QK dot: gemm v1 cell over n (k = 128, ONE serial
# ascending leaf), then times gamma (DEVIATION 830). One thread per
# (b, li, h); the biased operands are recomputed with S12's exact
# spelling (a pure function of the same bits).
# ===========================================================================


def m3_qkdot_kernel(
    qkdot: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    bcb: MutPointer[Float32, MutAnyOrigin],  # [M, N]
    bcc: MutPointer[Float32, MutAnyOrigin],  # [M, N]
    b_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    c_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    gamma_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
):
    m3_qkdot_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), qkdot, bcb, bcc, b_bias, c_bias, gamma_work, b_in, l_in, q0_in, nh_in)


@always_inline
def m3_qkdot_kernel_cell(gid_: Int,
    qkdot: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    bcb: MutPointer[Float32, MutAnyOrigin],  # [M, N]
    bcc: MutPointer[Float32, MutAnyOrigin],  # [M, N]
    b_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    c_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N]
    gamma_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
):
    comptime n_state = M3_D_STATE
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * l * nh:
        return
    var bb = cell // (l * nh)
    var rem = cell - bb * l * nh
    var li = rem // nh
    var hh = rem - li * nh
    var mm = bb * l + li
    var acc = Float32(0.0)
    for n in range(n_state):
        var qv = ftz(
            ftz(bcc.unsafe_load(mm * n_state + n))
            + ftz(c_bias.unsafe_load(hh * n_state + n))
        )
        var kv = ftz(
            ftz(bcb.unsafe_load(mm * n_state + n))
            + ftz(b_bias.unsafe_load(hh * n_state + n))
        )
        acc = ftz(identical_mul_add(qv, kv, acc))
    qkdot.unsafe_store(
        mm * nh + hh,
        ftz(
            identical_mul(
                ftz(acc),
                gamma_work.unsafe_load((bb * t_work + q0 + li) * nh + hh),
            )
        ),
    )


# ===========================================================================
# S15 -- K scaling over ALL working rows (the carried k-state and the
# k_last report are PRE-scale). One thread per element. Owns
# TRAP_LEFT_ONLY (consumes gamma instead of scale -- Euler, no trapezoid).
# ===========================================================================


def m3_kscale_kernel(
    kscale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    scale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    gamma_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    n_in: Int32,  # B * T * H * N
):
    m3_kscale_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), kscale_work, rotk_work, scale_work, gamma_work, n_in)


@always_inline
def m3_kscale_kernel_cell(gid_: Int,
    kscale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    scale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    gamma_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    n_in: Int32,  # B * T * H * N
):
    comptime n_state = M3_D_STATE
    var n = Int(n_in)
    var cell = gid_
    if cell >= n:
        return
    var row = cell // n_state  # (b, t, h)
    var sc: Float32
    comptime if SAB3_TRAP_LEFT_ONLY:
        sc = gamma_work.unsafe_load(row)
    else:
        sc = scale_work.unsafe_load(row)
    kscale_work.unsafe_store(
        cell, ftz(identical_mul(ftz(rotk_work.unsafe_load(cell)), sc))
    )


# ===========================================================================
# mamba2 S11 inherited -- the per-chunk cumsum of ADT, SERIAL ASCENDING;
# the chunk boundary is a hard reset; padded positions COPY the last real
# value. One thread per (b, h, c).
# ===========================================================================


def m3_dacs_kernel(
    dacs: MutPointer[Float32, MutAnyOrigin],  # [B, H, C, Q]
    adt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_dacs_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), dacs, adt_work, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def m3_dacs_kernel_cell(gid_: Int,
    dacs: MutPointer[Float32, MutAnyOrigin],  # [B, H, C, Q]
    adt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    var b = Int(b_in)
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var cell = gid_
    if cell >= b * nh * nc:
        return
    var bb = cell // (nh * nc)
    var rem = cell - bb * nh * nc
    var hh = rem // nc
    var c = rem - hh * nc
    var c0 = c * qv
    var real = t_work - c0
    if real > qv:
        real = qv
    var run = Float32(0.0)
    for i in range(qv):
        if i < real:
            var v = ftz(
                adt_work.unsafe_load((bb * t_work + c0 + i) * nh + hh)
            )
            comptime if SAB3_SEGSUM_DESCENDING:
                # SABOTAGE: rebuild THIS prefix by a descending fold.
                var acc = Float32(0.0)
                var k = i
                while k >= 0:
                    acc = ftz(
                        acc
                        + ftz(
                            adt_work.unsafe_load(
                                (bb * t_work + c0 + k) * nh + hh
                            )
                        )
                    )
                    k -= 1
                run = acc
            else:
                if i == 0:
                    run = v
                else:
                    run = ftz(run + v)
        # else: COPY of the last real value, not an add.
        dacs.unsafe_store(((bb * nh + hh) * nc + c) * qv + i, run)


# ===========================================================================
# S16's decay -- L = exp(segsum), STRICT triangle: +0.0 ON and above the
# diagonal, STRUCTURAL (DEVIATIONS 782 inherited + 830's strict mask).
# Column-serial rebuild, one thread per (b, c, h, j).
# ===========================================================================


def m3_seg_l_kernel(
    seg_l: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    adt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_seg_l_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), seg_l, adt_work, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def m3_seg_l_kernel_cell(gid_: Int,
    seg_l: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    adt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    var b = Int(b_in)
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var cell = gid_
    if cell >= b * nc * nh * qv:
        return
    var bb = cell // (nc * nh * qv)
    var rem = cell - bb * nc * nh * qv
    var c = rem // (nh * qv)
    var rem2 = rem - c * nh * qv
    var hh = rem2 // qv
    var j = rem2 - hh * qv
    var c0 = c * qv
    var real = t_work - c0
    if real > qv:
        real = qv
    var lbase = (((bb * nc + c) * nh + hh) * qv) * qv
    # On and above the diagonal: +0.0, STRUCTURAL -- written, never
    # computed (the diagonal is DEVIATION 830's, moved to S14/S18).
    for i in range(j + 1):
        seg_l.unsafe_store(lbase + i * qv + j, Float32(0.0))
    var acc = Float32(0.0)
    for i in range(j + 1, qv):
        if i < real:
            comptime if SAB3_SEGSUM_DESCENDING:
                var a2 = Float32(0.0)
                var k = i
                while k > j:
                    a2 = ftz(
                        a2
                        + ftz(
                            adt_work.unsafe_load(
                                (bb * t_work + c0 + k) * nh + hh
                            )
                        )
                    )
                    k -= 1
                acc = a2
            else:
                acc = ftz(
                    acc
                    + ftz(
                        adt_work.unsafe_load((bb * t_work + c0 + i) * nh + hh)
                    )
                )
        seg_l.unsafe_store(lbase + i * qv + j, ftz(identical_exp(acc)))


# ===========================================================================
# S22 -- the pending Input_States correction: the NORMATIVE reference's
# scalar-first association (fwd_ref :266-267), `c = identical_mul(dt_1,
# ftz(1 - sigma_1))`, `t = identical_mul(identical_mul(v_st, k_st), c)`,
# `h0 = ftz(h_in + t)`. dt_1/sigma_1 are the call's FIRST token's (the
# state guard makes a pending call fresh, so q0 = 0). One thread per
# (b, h, p, n). Owns RESUME_KERNEL_ASSOC (the kernel's fwd:371
# association, ((v*k)*dt)*(1-sigma) -- refused by seam S22).
# ===========================================================================


def m3_resume_kernel(
    h_state: MutPointer[Float32, MutAnyOrigin],  # [B, H, P, N] in/out
    pend_k: MutPointer[Float32, MutAnyOrigin],  # [B, H, N]
    pend_v: MutPointer[Float32, MutAnyOrigin],  # [B, H, P]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    sig_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
):
    m3_resume_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), h_state, pend_k, pend_v, dt_work, sig_work, b_in, t_in, nh_in)


@always_inline
def m3_resume_kernel_cell(gid_: Int,
    h_state: MutPointer[Float32, MutAnyOrigin],  # [B, H, P, N] in/out
    pend_k: MutPointer[Float32, MutAnyOrigin],  # [B, H, N]
    pend_v: MutPointer[Float32, MutAnyOrigin],  # [B, H, P]
    dt_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    sig_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    var b = Int(b_in)
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var pn = p_dim * n_state
    var cell = gid_
    if cell >= b * nh * pn:
        return
    var bb = cell // (nh * pn)
    var rem = cell - bb * nh * pn
    var hh = rem // pn
    var i = rem - hh * pn
    var p = i // n_state
    var n = i - p * n_state
    var dt1 = ftz(dt_work.unsafe_load((bb * t_work + 0) * nh + hh))
    var om = ftz(
        Float32(1.0) - ftz(sig_work.unsafe_load((bb * t_work + 0) * nh + hh))
    )
    var vk = ftz(
        identical_mul(
            ftz(pend_v.unsafe_load((bb * nh + hh) * p_dim + p)),
            ftz(pend_k.unsafe_load((bb * nh + hh) * n_state + n)),
        )
    )
    var tv: Float32
    comptime if SAB3_RESUME_KERNEL_ASSOC:
        # SABOTAGE: the kernel's association -- ((v*k)*dt)*(1-sigma),
        # fwd:371 -- where the profile folds the scalar FIRST.
        tv = ftz(identical_mul(ftz(identical_mul(vk, dt1)), om))
    else:
        var csc = ftz(identical_mul(dt1, om))
        tv = ftz(identical_mul(vk, csc))
    h_state.unsafe_store(cell, ftz(ftz(h_state.unsafe_load(cell)) + tv))


# ===========================================================================
# S20 -- the SERIAL inter-chunk pass: one thread per (b, h, p, n) walking
# chunks ascending. Writes pass_states (the state ENTERING each working
# chunk), h_last (after the FINAL padded chunk -- the report), and the
# carried h = the state entering the LAST working chunk (DEVIATION
# 832(i)'s sealed boundary) back into h_state. The increment is a gemm v1
# cell at k = Q = 64 (ONE leaf) over `(v ⊙ exp(da_cs_rev))^T . k_scaled`;
# the update is mamba2 S17's ONE-rounding fused fma.
# ===========================================================================


# Execution-only factorization of S20: exponentials depend on (b,h,c,j),
# not on either state axis. qk_s is scratch until m3_qk_s_kernel overwrites
# it below. Every increment still owns its full ascending Q-term fold;
# the state recurrence still walks chunks serially. No arithmetic reassociation.
# TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_STATEPASS (unmeasured old path: the fused serial state pass in place of decay + increment + scan; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 8c5ab3e7af.
# Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_STATEPASS.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.


# ONE BODY PER OPERATION, THE EXCEPTION (lane neural-blocks-3-m3, 2026-11-22): S14-S20 below spell the
# trapezoid recurrence (autograd/kernels/mamba3_trapezoid_body.mojo m3_trap_state / m3_trap_readout, the
# decode step's and the generic trapezoid_scan op's bodies) as a CHUNKED contraction: intra-chunk
# qk_s / yintra plus the inter-chunk state pass, another summation order, which is why the prefill is
# parallel over the chunk. They keep their own math. The comparing checks: mamba/checks/mamba3_check.mojo
# (every corpus case against the host oracle on the device; its L = 1 cases run the decode step) and
# checks/native_tests/mamba3_prefix_step.mojo (a forward equals its prefix forward plus one step).
def m3_state_decay_kernel(
    decay: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    count_in: Int32,
    q_in: Int32,
):
    m3_state_decay_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), decay, dacs, count_in, q_in)


@always_inline
def m3_state_decay_kernel_cell(gid_: Int,
    decay: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    count_in: Int32,
    q_in: Int32,
):
    var cell = gid_
    var qv = Int(q_in)
    if cell >= Int(count_in) * (qv + 1):
        return
    var chunk = cell // (qv + 1)
    var j = cell % (qv + 1)
    var dl = ftz(dacs.unsafe_load(chunk * qv + qv - 1))
    var arg = dl
    if j < qv:
        arg = ftz(dl - ftz(dacs.unsafe_load(chunk * qv + j)))
    decay.unsafe_store(cell, ftz(identical_exp(arg)))


def m3_state_increment_kernel(
    increments: MutPointer[Float32, MutAnyOrigin],
    kscale_work: MutPointer[Float32, MutAnyOrigin],
    v_work: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_state_increment_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), increments, kscale_work, v_work, decay, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def m3_state_increment_kernel_cell(gid_: Int,
    increments: MutPointer[Float32, MutAnyOrigin],
    kscale_work: MutPointer[Float32, MutAnyOrigin],
    v_work: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    comptime pn = p_dim * n_state
    var cell = gid_
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var t_work = Int(t_in)
    if cell >= Int(b_in) * nc * nh * pn:
        return
    var bb = cell // (nc * nh * pn)
    var c = (cell // (nh * pn)) % nc
    var hh = (cell // pn) % nh
    var p = (cell // n_state) % p_dim
    var n = cell % n_state
    var c0 = c * qv
    var dbase = ((bb * nh + hh) * nc + c) * (qv + 1)
    var acc = Float32(0.0)
    for j in range(qv):
        var vsv = Float32(0.0)
        var ksv = Float32(0.0)
        if c0 + j < t_work:
            var e = decay.unsafe_load(dbase + j)
            vsv = ftz(identical_mul(
                ftz(v_work.unsafe_load(((bb * t_work + c0 + j) * nh + hh) * p_dim + p)), e,
            ))
            ksv = ftz(kscale_work.unsafe_load(((bb * t_work + c0 + j) * nh + hh) * n_state + n))
        # Include all padded +0.0 terms, exactly as in the serial kernel.
        acc = ftz(identical_mul_add(vsv, ksv, acc))
    increments.unsafe_store(cell, acc)

# P_TILE P rows by N_TILE N columns. Shared memory carries only independently
# rounded operands; each thread retains all Q products in their original order.
# Compared with shared-V, K is reused across eight P owners and decayed V
# across 32 N owners. The final ragged chunk still contributes Q padded terms.
def m3_state_increment_tiled_kernel[P_TILE: Int = 8, N_TILE: Int = 32](
    increments: MutPointer[Float32, MutAnyOrigin],
    kscale_work: MutPointer[Float32, MutAnyOrigin],
    v_work: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    comptime assert P_TILE * N_TILE == 256
    comptime assert M3_HEADDIM % P_TILE == 0
    comptime assert M3_D_STATE % N_TILE == 0
    var sv = stack_allocation[M3_CHUNK_SIZE * P_TILE, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var sk = stack_allocation[M3_CHUNK_SIZE * N_TILE, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var tile = Int(block_idx.x)
    comptime n_tiles = M3_D_STATE // N_TILE
    comptime p_tiles = M3_HEADDIM // P_TILE
    var nbase = (tile % n_tiles) * N_TILE
    tile = tile // n_tiles
    var pbase = (tile % p_tiles) * P_TILE
    tile = tile // p_tiles
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var tw = Int(t_in)
    var hh = tile % nh
    var c = (tile // nh) % nc
    var bb = tile // (nh * nc)
    var c0 = c * qv
    var dbase = ((bb * nh + hh) * nc + c) * (qv + 1)
    var ix = tid
    while ix < qv * P_TILE:
        var j = ix // P_TILE
        var pp = pbase + ix % P_TILE
        var v = Float32(0.0)
        if c0 + j < tw:
            v = ftz(identical_mul(ftz(v_work.unsafe_load(((bb * tw + c0 + j) * nh + hh) * M3_HEADDIM + pp)), decay.unsafe_load(dbase + j)))
        sv[ix] = v
        ix += 256
    ix = tid
    while ix < qv * N_TILE:
        var j = ix // N_TILE
        var nn = nbase + ix % N_TILE
        var k = Float32(0.0)
        if c0 + j < tw:
            k = ftz(kscale_work.unsafe_load(((bb * tw + c0 + j) * nh + hh) * M3_D_STATE + nn))
        sk[ix] = k
        ix += 256
    barrier()
    var pp = tid // N_TILE
    var nn = tid % N_TILE
    var acc = Float32(0.0)
    for j in range(qv):
        acc = ftz(identical_mul_add(sv[j * P_TILE + pp], sk[j * N_TILE + nn], acc))
    var cell = (((bb * nc + c) * nh + hh) * M3_HEADDIM + pbase + pp) * M3_D_STATE + nbase + nn
    increments.unsafe_store(cell, acc)


def m3_state_increment_shared_v_kernel(
    increments: MutPointer[Float32, MutAnyOrigin],
    kscale_work: MutPointer[Float32, MutAnyOrigin],
    v_work: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_state_increment_shared_v_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), increments, kscale_work, v_work, decay, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def m3_state_increment_shared_v_kernel_cell(gid_: Int,
    increments: MutPointer[Float32, MutAnyOrigin],
    kscale_work: MutPointer[Float32, MutAnyOrigin],
    v_work: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    comptime pn = p_dim * n_state
    var cell = gid_
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var t_work = Int(t_in)
    if cell >= Int(b_in) * nc * nh * pn:
        return
    var bb = cell // (nc * nh * pn)
    var c = (cell // (nh * pn)) % nc
    var hh = (cell // pn) % nh
    var p = (cell // n_state) % p_dim
    var n = cell % n_state
    var c0 = c * qv
    var dbase = ((bb * nh + hh) * nc + c) * (qv + 1)
    # Two P owners share each independently rounded decayed V operand
    # over all 128 N owners. The floating-point accumulation stays private.
    var sv = stack_allocation[128, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < qv * 2:
        var jj = tid // 2
        var pp = (p // 2) * 2 + tid % 2
        var value = Float32(0.0)
        if c0 + jj < t_work:
            value = ftz(identical_mul(ftz(v_work.unsafe_load(((bb * t_work + c0 + jj) * nh + hh) * p_dim + pp)), decay.unsafe_load(dbase + jj)))
        sv[tid] = value
    barrier()
    var acc = Float32(0.0)
    for j in range(qv):
        var vsv = sv[j * 2 + p % 2]
        var ksv = Float32(0.0)
        if c0 + j < t_work:
            ksv = ftz(kscale_work.unsafe_load(((bb * t_work + c0 + j) * nh + hh) * n_state + n))
        acc = ftz(identical_mul_add(vsv, ksv, acc))
    increments.unsafe_store(cell, acc)


def m3_state_scan_kernel(
    pass_states: MutPointer[Float32, MutAnyOrigin],
    h_last: MutPointer[Float32, MutAnyOrigin],
    h_state: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_state_scan_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), pass_states, h_last, h_state, decay, b_in, nh_in, nc_in, q_in)


@always_inline
def m3_state_scan_kernel_cell(gid_: Int,
    pass_states: MutPointer[Float32, MutAnyOrigin],
    h_last: MutPointer[Float32, MutAnyOrigin],
    h_state: MutPointer[Float32, MutAnyOrigin],
    decay: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    comptime pn = M3_HEADDIM * M3_D_STATE
    var cell = gid_
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    if cell >= Int(b_in) * nh * pn:
        return
    var bb = cell // (nh * pn)
    var hh = (cell // pn) % nh
    var i = cell % pn
    var h = ftz(h_state.unsafe_load(cell))
    var sealed = h
    for c in range(nc):
        var ix = ((bb * nc + c) * nh + hh) * pn + i
        var acc = pass_states.unsafe_load(ix)
        pass_states.unsafe_store(ix, h)
        if c == nc - 1:
            sealed = h
        var scale_c = decay.unsafe_load(((bb * nh + hh) * nc + c) * (qv + 1) + qv)
        h = ftz(identical_mul_add(scale_c, ftz(h), ftz(acc)))
    h_last.unsafe_store(cell, h)
    h_state.unsafe_store(cell, sealed)


# TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_STATEPASS (unmeasured old path: the fused serial state pass in place of decay + increment + scan; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 8c5ab3e7af.
# Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_STATEPASS.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.


# ===========================================================================
# S16's s matrix -- s[i][j] = q_rot_i . k_scaled_j, a gemm v1 cell over n
# (k = 128, ONE leaf), computed for the STRICT triangle only; +0.0
# written elsewhere (an unrecorded working scratch; the recorded stage is
# seg.L). One thread per (b, c, h, i, j).
# ===========================================================================


# Same shared operand tile as ystate; each strict-lower-triangle cell
# owns its complete ascending N fold. Other cells remain structural +0.
def m3_qk_s_tiled_kernel(
    qk_s: MutPointer[Float32, MutAnyOrigin],
    rotq_work: MutPointer[Float32, MutAnyOrigin],
    kscale_work: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, t_in: Int32, nh_in: Int32, nc_in: Int32, q_in: Int32,
):
    var sq = stack_allocation[256, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var sk = stack_allocation[1056, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var tw = Int(t_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var tile = Int(block_idx.x)
    var jbase = (tile % (qv // 32)) * 32
    tile = tile // (qv // 32)
    var ibase = (tile % (qv // 8)) * 8
    tile = tile // (qv // 8)
    var hh = tile % nh
    tile = tile // nh
    var c = tile % nc
    var bb = tile // nc
    var row = tid // 32
    var col = tid % 32
    var i = ibase + row
    var j = jbase + col
    var real = min(qv, tw - c * qv)
    if jbase >= ibase + 8 or ibase >= real:
        qk_s.unsafe_store((((bb * nc + c) * nh + hh) * qv + i) * qv + j, Float32(0.0))
        return
    var acc = Float32(0.0)
    for k0 in range(0, M3_D_STATE, 32):
        var qword = Float32(0.0)
        if i < real:
            qword = ftz(rotq_work.unsafe_load(((bb * tw + c * qv + i) * nh + hh) * M3_D_STATE + k0 + col))
        sq[row * 32 + col] = qword
        for group in range(4):
            var kj = row + group * 8
            var kword = Float32(0.0)
            if jbase + kj < real:
                kword = ftz(kscale_work.unsafe_load(((bb * tw + c * qv + jbase + kj) * nh + hh) * M3_D_STATE + k0 + col))
            sk[col * 33 + kj] = kword
        barrier()
        if j < i and i < real:
            for kk in range(32):
                acc = ftz(identical_mul_add(sq[row * 32 + kk], sk[kk * 33 + col], acc))
        barrier()
    qk_s.unsafe_store((((bb * nc + c) * nh + hh) * qv + i) * qv + j, ftz(acc))


def m3_qk_s_kernel(
    qk_s: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    kscale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_qk_s_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), qk_s, rotq_work, kscale_work, b_in, t_in, nh_in, nc_in, q_in)


@always_inline
def m3_qk_s_kernel_cell(gid_: Int,
    qk_s: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    kscale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    comptime n_state = M3_D_STATE
    var b = Int(b_in)
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var cell = gid_
    if cell >= b * nc * nh * qv * qv:
        return
    var bb = cell // (nc * nh * qv * qv)
    var rem = cell - bb * nc * nh * qv * qv
    var c = rem // (nh * qv * qv)
    var rem2 = rem - c * nh * qv * qv
    var hh = rem2 // (qv * qv)
    var rem3 = rem2 - hh * qv * qv
    var i = rem3 // qv
    var j = rem3 - i * qv
    var c0 = c * qv
    var real = t_work - c0
    if real > qv:
        real = qv
    var out = Float32(0.0)
    if j < i and i < real:
        var ti = bb * t_work + c0 + i
        var tj = bb * t_work + c0 + j
        var acc = Float32(0.0)
        for n in range(n_state):
            acc = ftz(
                identical_mul_add(
                    ftz(rotq_work.unsafe_load((ti * nh + hh) * n_state + n)),
                    ftz(
                        kscale_work.unsafe_load((tj * nh + hh) * n_state + n)
                    ),
                    acc,
                )
            )
        out = ftz(acc)
    qk_s.unsafe_store(cell, out)


# ===========================================================================
# S16 -- Y_intra for the NEW rows: M = s ⊙ L (PRODUCT, structural +0.0 on
# and above the diagonal), folded against v over the chunk positions --
# a gemm v1 cell at k = Q = 64 (ONE leaf). One thread per (b, li, h, p).
# ===========================================================================


# Eight working-token rows by 32 channels. Shared values are only the
# independently rounded causal coefficient and copied V operands. Each output
# still executes all Q FMA steps, including future and padded structural zeros.
def m3_yintra_tiled_kernel(
    yintra: MutPointer[Float32, MutAnyOrigin],
    qk_s: MutPointer[Float32, MutAnyOrigin],
    seg_l: MutPointer[Float32, MutAnyOrigin],
    v_work: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, q0_in: Int32, nh_in: Int32,
    nc_in: Int32, q_in: Int32,
):
    var sm = stack_allocation[512, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var sv = stack_allocation[2048, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var tw = q0 + l
    var tiles_t = (tw + 7) // 8
    var tile = Int(block_idx.x)
    var pbase = (tile % 2) * 32
    tile = tile // 2
    var tbase = (tile % tiles_t) * 8
    tile = tile // tiles_t
    var hh = tile % nh
    var bb = tile // nh
    # Entirely buffered tiles produce no output; return is block-uniform.
    if tbase + 8 <= q0:
        return
    var c = tbase // qv
    var row = tid // 32
    var pp = tid % 32
    var t = tbase + row
    var ii = t - c * qv
    var sbase = (((bb * nc + c) * nh + hh) * qv + ii) * qv
    var jj = pp
    while jj < qv:
        var coefficient = Float32(0.0)
        if t >= q0 and t < tw and jj < ii:
            coefficient = ftz(identical_mul(ftz(qk_s.unsafe_load(sbase + jj)), ftz(seg_l.unsafe_load(sbase + jj))))
        sm[row * 64 + jj] = coefficient
        jj += 32
    var ix = tid
    while ix < qv * 32:
        var j = ix // 32
        var p = pbase + ix % 32
        var value = Float32(0.0)
        if c * qv + j < tw:
            value = ftz(v_work.unsafe_load(((bb * tw + c * qv + j) * nh + hh) * M3_HEADDIM + p))
        sv[ix] = value
        ix += 256
    barrier()
    var acc = Float32(0.0)
    for j in range(qv):
        acc = ftz(identical_mul_add(sm[row * 64 + j], sv[j * 32 + pp], acc))
    if t >= q0 and t < tw:
        var cell = ((bb * l + t - q0) * nh + hh) * M3_HEADDIM + pbase + pp
        yintra.unsafe_store(cell, ftz(acc))


def m3_yintra_kernel(
    yintra: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    qk_s: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    seg_l: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    v_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_yintra_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), yintra, qk_s, seg_l, v_work, b_in, l_in, q0_in, nh_in, nc_in, q_in)


@always_inline
def m3_yintra_kernel_cell(gid_: Int,
    yintra: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    qk_s: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    seg_l: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, Q, Q]
    v_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    comptime p_dim = M3_HEADDIM
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * l * nh * p_dim:
        return
    var bb = cell // (l * nh * p_dim)
    var rem = cell - bb * l * nh * p_dim
    var li = rem // (nh * p_dim)
    var rem2 = rem - li * nh * p_dim
    var hh = rem2 // p_dim
    var p = rem2 - hh * p_dim
    var t = q0 + li
    var c = t // qv
    var ii = t - c * qv
    var sbase = (((bb * nc + c) * nh + hh) * qv + ii) * qv
    var acc = Float32(0.0)
    for jj in range(qv):
        var m_ij = Float32(0.0)
        if jj < ii:
            m_ij = ftz(
                identical_mul(
                    ftz(qk_s.unsafe_load(sbase + jj)),
                    ftz(seg_l.unsafe_load(sbase + jj)),
                )
            )
        var xv = Float32(0.0)
        if c * qv + jj < t_work:
            xv = ftz(
                v_work.unsafe_load(
                    ((bb * t_work + c * qv + jj) * nh + hh) * p_dim + p
                )
            )
        acc = ftz(identical_mul_add(m_ij, xv, acc))
    yintra.unsafe_store(cell, ftz(acc))


# ===========================================================================
# S17 -- Y_state for the NEW rows: (q_rot . h_entering) over n (gemm v1
# cell, k = 128, ONE leaf), then * exp(da_cs_i), da_cs INCLUSIVE of token
# i (mamba2 S11/S18 inherited). One thread per (b, li, h, p). Owns
# STATE_TERM_SCALE_FIRST (decay folded into q BEFORE the contraction).
# ===========================================================================


# Eight independent token rows by 32 independent channels. Cooperative
# operand loads preserve each output's ascending N fold, including FTZ.
# The 33-column shared stride avoids bank conflicts in both directions.
def m3_ystate_tiled_kernel(
    ystate: MutPointer[Float32, MutAnyOrigin],
    rotq_work: MutPointer[Float32, MutAnyOrigin],
    pass_states: MutPointer[Float32, MutAnyOrigin],
    dacs: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32, l_in: Int32, q0_in: Int32, nh_in: Int32,
    nc_in: Int32, q_in: Int32,
):
    var sq = stack_allocation[256, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var sh = stack_allocation[1056, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var tw = q0 + l
    var tiles_t = (tw + 7) // 8
    var tile = Int(block_idx.x)
    var pbase = (tile % 2) * 32
    tile = tile // 2
    var tbase = (tile % tiles_t) * 8
    tile = tile // tiles_t
    var hh = tile % nh
    var bb = tile // nh
    var c = tbase // qv
    var row = tid // 32
    var pp = tid % 32
    var t = tbase + row
    var acc = Float32(0.0)
    var e_i = Float32(0.0)
    if t >= q0 and t < tw:
        e_i = ftz(identical_exp(ftz(dacs.unsafe_load(((bb * nh + hh) * nc + c) * qv + t - c * qv))))
    for k0 in range(0, M3_D_STATE, 32):
        var qword = Float32(0.0)
        if t < tw:
            qword = ftz(rotq_work.unsafe_load(((bb * tw + t) * nh + hh) * M3_D_STATE + k0 + pp))
        sq[row * 32 + pp] = qword
        for group in range(4):
            var hp = row + group * 8
            sh[pp * 33 + hp] = ftz(pass_states.unsafe_load(((((bb * nc + c) * nh + hh) * M3_HEADDIM) + pbase + hp) * M3_D_STATE + k0 + pp))
        barrier()
        for kk in range(32):
            var qword2 = sq[row * 32 + kk]
            var hword = sh[kk * 33 + pp]
            comptime if SAB3_STATE_TERM_SCALE_FIRST:
                acc = ftz(identical_mul_add(ftz(identical_mul(qword2, e_i)), hword, acc))
            else:
                acc = ftz(identical_mul_add(qword2, hword, acc))
        barrier()
    if t >= q0 and t < tw:
        var cell = ((bb * l + t - q0) * nh + hh) * M3_HEADDIM + pbase + pp
        comptime if SAB3_STATE_TERM_SCALE_FIRST:
            ystate.unsafe_store(cell, ftz(acc))
        else:
            ystate.unsafe_store(cell, ftz(identical_mul(ftz(acc), e_i)))


def m3_ystate_kernel(
    ystate: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    pass_states: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, P, N]
    dacs: MutPointer[Float32, MutAnyOrigin],  # [B, H, C, Q]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    m3_ystate_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), ystate, rotq_work, pass_states, dacs, b_in, l_in, q0_in, nh_in, nc_in, q_in)


@always_inline
def m3_ystate_kernel_cell(gid_: Int,
    ystate: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    pass_states: MutPointer[Float32, MutAnyOrigin],  # [B, C, H, P, N]
    dacs: MutPointer[Float32, MutAnyOrigin],  # [B, H, C, Q]
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    nc_in: Int32,
    q_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var nc = Int(nc_in)
    var qv = Int(q_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * l * nh * p_dim:
        return
    var bb = cell // (l * nh * p_dim)
    var rem = cell - bb * l * nh * p_dim
    var li = rem // (nh * p_dim)
    var rem2 = rem - li * nh * p_dim
    var hh = rem2 // p_dim
    var p = rem2 - hh * p_dim
    var t = q0 + li
    var c = t // qv
    var ii = t - c * qv
    var e_i = ftz(
        identical_exp(
            ftz(dacs.unsafe_load(((bb * nh + hh) * nc + c) * qv + ii))
        )
    )
    var pbase = ((((bb * nc + c) * nh + hh) * p_dim) + p) * n_state
    var acc = Float32(0.0)
    for n in range(n_state):
        var qv2 = ftz(
            rotq_work.unsafe_load(((bb * t_work + t) * nh + hh) * n_state + n)
        )
        var hv = ftz(pass_states.unsafe_load(pbase + n))
        comptime if SAB3_STATE_TERM_SCALE_FIRST:
            # SABOTAGE: decay into q BEFORE the contraction (contract 8f).
            acc = ftz(
                identical_mul_add(ftz(identical_mul(qv2, e_i)), hv, acc)
            )
        else:
            acc = ftz(identical_mul_add(qv2, hv, acc))
    comptime if SAB3_STATE_TERM_SCALE_FIRST:
        ystate.unsafe_store(cell, ftz(acc))
    else:
        ystate.unsafe_store(cell, ftz(identical_mul(ftz(acc), e_i)))


# ===========================================================================
# S18 (diagonal + D skip, ONE add on top of DEVIATION 833's Y-combine) +
# S19 (Z gate, the ONE-division silu). One thread per (b, li, h, p). Owns
# DIAG_INCLUDE_SUBTRACT (fwd_ref's diagonal: full-scale rotated dot minus
# beta' times the pre-rotation dot, :282/:297/:309 -- equal in exact
# arithmetic, different bits; DEVIATION 830's required-RED arm, spelled at
# THIS site so it moves skip.out first and nothing earlier).
# ===========================================================================


def m3_skip_gate_kernel(
    skip_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    gate_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    yintra: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    ystate: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    qkdot: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    v_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    d_skip: MutPointer[Float32, MutAnyOrigin],  # [H]
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N] (DIAG arm)
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N] (DIAG arm)
    bcb: MutPointer[Float32, MutAnyOrigin],  # [M, N] (DIAG arm)
    bcc: MutPointer[Float32, MutAnyOrigin],  # [M, N] (DIAG arm)
    b_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N] (DIAG arm)
    c_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N] (DIAG arm)
    scale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H] (DIAG arm)
    betap_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H] (DIAG arm)
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    dip_in: Int32,
    c_z_in: Int32,
):
    m3_skip_gate_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), skip_out, gate_out, yintra, ystate, qkdot, v_work, in_proj, d_skip, rotq_work, rotk_work, bcb, bcc, b_bias, c_bias, scale_work, betap_work, b_in, l_in, q0_in, nh_in, dip_in, c_z_in)


@always_inline
def m3_skip_gate_kernel_cell(gid_: Int,
    skip_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    gate_out: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    yintra: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    ystate: MutPointer[Float32, MutAnyOrigin],  # [M, H, P]
    qkdot: MutPointer[Float32, MutAnyOrigin],  # [M, H]
    v_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    in_proj: MutPointer[Float32, MutAnyOrigin],  # [M, dip]
    d_skip: MutPointer[Float32, MutAnyOrigin],  # [H]
    rotq_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N] (DIAG arm)
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N] (DIAG arm)
    bcb: MutPointer[Float32, MutAnyOrigin],  # [M, N] (DIAG arm)
    bcc: MutPointer[Float32, MutAnyOrigin],  # [M, N] (DIAG arm)
    b_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N] (DIAG arm)
    c_bias: MutPointer[Float32, MutAnyOrigin],  # [H, N] (DIAG arm)
    scale_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H] (DIAG arm)
    betap_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H] (DIAG arm)
    b_in: Int32,
    l_in: Int32,
    q0_in: Int32,
    nh_in: Int32,
    dip_in: Int32,
    c_z_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    var b = Int(b_in)
    var l = Int(l_in)
    var q0 = Int(q0_in)
    var nh = Int(nh_in)
    var dip = Int(dip_in)
    var c_z = Int(c_z_in)
    var t_work = q0 + l
    var cell = gid_
    if cell >= b * l * nh * p_dim:
        return
    var bb = cell // (l * nh * p_dim)
    var rem = cell - bb * l * nh * p_dim
    var li = rem // (nh * p_dim)
    var rem2 = rem - li * nh * p_dim
    var hh = rem2 // p_dim
    var p = rem2 - hh * p_dim
    var mm = bb * l + li
    var t = q0 + li
    # DEVIATION 833: y = ftz(ystate + yintra), ystate the left operand.
    var y0 = ftz(
        ftz(ystate.unsafe_load(cell)) + ftz(yintra.unsafe_load(cell))
    )
    var tval: Float32
    comptime if SAB3_DIAG_INCLUDE_SUBTRACT:
        # SABOTAGE (830's falsifier): the fwd_ref diagonal -- full scale
        # on the ROTATED dot, minus beta' times the PRE-rotation dot.
        # Witnessed by any nonzero-angle fixture: rotation ROUNDING
        # separates q_rot.k_rot from q.k even though exact arithmetic
        # does not.
        var dr = Float32(0.0)
        var dp = Float32(0.0)
        for n in range(n_state):
            dr = ftz(
                identical_mul_add(
                    ftz(
                        rotq_work.unsafe_load(
                            ((bb * t_work + t) * nh + hh) * n_state + n
                        )
                    ),
                    ftz(
                        rotk_work.unsafe_load(
                            ((bb * t_work + t) * nh + hh) * n_state + n
                        )
                    ),
                    dr,
                )
            )
            var qv = ftz(
                ftz(bcc.unsafe_load(mm * n_state + n))
                + ftz(c_bias.unsafe_load(hh * n_state + n))
            )
            var kv = ftz(
                ftz(bcb.unsafe_load(mm * n_state + n))
                + ftz(b_bias.unsafe_load(hh * n_state + n))
            )
            dp = ftz(identical_mul_add(qv, kv, dp))
        var widx = (bb * t_work + t) * nh + hh
        var d_ref = ftz(
            ftz(identical_mul(ftz(dr), scale_work.unsafe_load(widx)))
            - ftz(identical_mul(ftz(dp), betap_work.unsafe_load(widx)))
        )
        tval = ftz(ftz(d_skip.unsafe_load(hh)) + d_ref)
    else:
        tval = ftz(
            ftz(d_skip.unsafe_load(hh))
            + ftz(qkdot.unsafe_load(mm * nh + hh))
        )
    var pv = ftz(
        identical_mul(
            tval,
            ftz(
                v_work.unsafe_load(((bb * t_work + t) * nh + hh) * p_dim + p)
            ),
        )
    )
    var sk = ftz(y0 + pv)
    skip_out.unsafe_store(cell, sk)
    var zv = ftz(in_proj.unsafe_load(mm * dip + c_z + hh * p_dim + p))
    gate_out.unsafe_store(
        cell, ftz(identical_mul(ftz(sk), ftz(identical_silu(zv))))
    )


# ===========================================================================
# The k_last / v_last reports: post-bias post-rotation PRE-scale k and
# raw v of the LAST REAL working row (fwd wrapper :709-729). Copies.
# ===========================================================================


def m3_reports_kernel(
    k_last: MutPointer[Float32, MutAnyOrigin],  # [B, H, N]
    v_last: MutPointer[Float32, MutAnyOrigin],  # [B, H, P]
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    v_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
):
    m3_reports_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), k_last, v_last, rotk_work, v_work, b_in, t_in, nh_in)


@always_inline
def m3_reports_kernel_cell(gid_: Int,
    k_last: MutPointer[Float32, MutAnyOrigin],  # [B, H, N]
    v_last: MutPointer[Float32, MutAnyOrigin],  # [B, H, P]
    rotk_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, N]
    v_work: MutPointer[Float32, MutAnyOrigin],  # [B, T, H, P]
    b_in: Int32,
    t_in: Int32,
    nh_in: Int32,
):
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    var b = Int(b_in)
    var t_work = Int(t_in)
    var nh = Int(nh_in)
    var cell = gid_
    if cell >= b * nh * (n_state + p_dim):
        return
    var bb = cell // (nh * (n_state + p_dim))
    var rem = cell - bb * nh * (n_state + p_dim)
    var hh = rem // (n_state + p_dim)
    var d = rem - hh * (n_state + p_dim)
    var last = bb * t_work + (t_work - 1)
    if d < n_state:
        k_last.unsafe_store(
            (bb * nh + hh) * n_state + d,
            rotk_work.unsafe_load((last * nh + hh) * n_state + d),
        )
    else:
        var p = d - n_state
        v_last.unsafe_store(
            (bb * nh + hh) * p_dim + p,
            v_work.unsafe_load((last * nh + hh) * p_dim + p),
        )


# ===========================================================================
# THE LAUNCHER: seams S7-S20, S22 + the four reports over the working
# sequence. All buffers are the CALLER's fields (the block's
# stages/state structs); this function only launches and synchronizes.
# Stage recording is the block's (one place, one prefix, contract section
# 7's order). `[[mojo-buffer-freed-at-last-use]]`: no scratch is
# allocated here.
# ===========================================================================


def m3_siso_forward(
    ctx: DeviceContext,
    mut adt_work: DeviceBuffer[DType.float32],
    mut sig_work: DeviceBuffer[DType.float32],
    mut dt_work: DeviceBuffer[DType.float32],
    mut gamma_work: DeviceBuffer[DType.float32],
    mut betap_work: DeviceBuffer[DType.float32],
    mut scale_work: DeviceBuffer[DType.float32],
    mut theta_out: DeviceBuffer[DType.float32],
    mut theta_last: DeviceBuffer[DType.float32],
    mut rotq_work: DeviceBuffer[DType.float32],
    mut rotk_work: DeviceBuffer[DType.float32],
    mut qkdot: DeviceBuffer[DType.float32],
    mut kscale_work: DeviceBuffer[DType.float32],
    mut v_work: DeviceBuffer[DType.float32],
    mut dacs: DeviceBuffer[DType.float32],
    mut seg_l: DeviceBuffer[DType.float32],
    mut qk_s: DeviceBuffer[DType.float32],
    mut pass_states: DeviceBuffer[DType.float32],
    mut yintra: DeviceBuffer[DType.float32],
    mut ystate: DeviceBuffer[DType.float32],
    mut skip_out: DeviceBuffer[DType.float32],
    mut gate_out: DeviceBuffer[DType.float32],
    mut h_last: DeviceBuffer[DType.float32],
    mut k_last: DeviceBuffer[DType.float32],
    mut v_last: DeviceBuffer[DType.float32],
    mut a_new: DeviceBuffer[DType.float32],
    mut dt_new: DeviceBuffer[DType.float32],
    mut in_proj: DeviceBuffer[DType.float32],
    mut bcb: DeviceBuffer[DType.float32],
    mut bcc: DeviceBuffer[DType.float32],
    mut b_bias: DeviceBuffer[DType.float32],
    mut c_bias: DeviceBuffer[DType.float32],
    mut d_skip: DeviceBuffer[DType.float32],
    mut theta_state: DeviceBuffer[DType.float32],
    mut h_state: DeviceBuffer[DType.float32],
    mut pend_k: DeviceBuffer[DType.float32],
    mut pend_v: DeviceBuffer[DType.float32],
    apply_resume: Bool,
    b: Int,
    l: Int,
    q0: Int,
    nh: Int,
    dip: Int,
    c_z: Int,
    c_trap: Int,
    c_ang: Int,
) raises:
    """One SISO core pass over the working sequence (q0 buffered rows,
    whose q/k/v/dt/sigma/ADT slots of the working arrays the block
    pre-filled from its state buffer, ++ l new rows). `h_state` enters as
    the carried boundary (S22-corrected here when `apply_resume`) and
    leaves as the state ENTERING THE LAST WORKING CHUNK (DEVIATION
    832(i)); `theta_state` advances through the new tokens; `h_last` /
    `k_last` / `v_last` / `theta_last` are the reports. SYNCHRONIZES
    before returning."""
    var phase_tick = 0
    comptime if is_defined["MOJOLEARN_MAMBA3_PHASE_TIMERS"]():
        phase_tick = Int(perf_counter_ns())
    var t_work = q0 + l
    var qv = m3_q_eff()
    var nc = m3_n_chunks(t_work)
    comptime n_state = M3_D_STATE
    comptime p_dim = M3_HEADDIM
    comptime r_ang = M3_NUM_ROPE_ANGLES

    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l1_a0 = adt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a1 = sig_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a2 = dt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a3 = a_new.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a4 = dt_new.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a5 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a6 = Int32(b)
        var _l1_a7 = Int32(l)
        var _l1_a8 = Int32(q0)
        var _l1_a9 = Int32(nh)
        var _l1_a10 = Int32(dip)
        var _l1_a11 = Int32(c_trap)
        def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5, imm _l1_a6, imm _l1_a7, imm _l1_a8, imm _l1_a9, imm _l1_a10, imm _l1_a11}:
            m3_pre_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5, _l1_a6, _l1_a7, _l1_a8, _l1_a9, _l1_a10, _l1_a11)
        host_launch(_launch_1, launch_count((_grid(b * l * nh), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_pre_kernel](
            adt_work.unsafe_ptr(),
            sig_work.unsafe_ptr(),
            dt_work.unsafe_ptr(),
            a_new.unsafe_ptr(),
            dt_new.unsafe_ptr(),
            in_proj.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(nh),
            Int32(dip),
            Int32(c_trap),
            grid_dim=(_grid(b * l * nh), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_pre_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l2_a0 = gamma_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a1 = betap_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a2 = scale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a3 = dt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a4 = sig_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a5 = Int32(b)
        var _l2_a6 = Int32(t_work)
        var _l2_a7 = Int32(nh)
        def _launch_2(gid_: Int) {imm _l2_a0, imm _l2_a1, imm _l2_a2, imm _l2_a3, imm _l2_a4, imm _l2_a5, imm _l2_a6, imm _l2_a7}:
            m3_scale_kernel_cell(gid_, _l2_a0, _l2_a1, _l2_a2, _l2_a3, _l2_a4, _l2_a5, _l2_a6, _l2_a7)
        host_launch(_launch_2, launch_count((_grid(b * t_work * nh), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_scale_kernel](
            gamma_work.unsafe_ptr(),
            betap_work.unsafe_ptr(),
            scale_work.unsafe_ptr(),
            dt_work.unsafe_ptr(),
            sig_work.unsafe_ptr(),
            Int32(b),
            Int32(t_work),
            Int32(nh),
            grid_dim=(_grid(b * t_work * nh), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_scale_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l3_a0 = theta_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a1 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a2 = dt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a3 = Int32(b)
        var _l3_a4 = Int32(l)
        var _l3_a5 = Int32(q0)
        var _l3_a6 = Int32(nh)
        var _l3_a7 = Int32(dip)
        var _l3_a8 = Int32(c_ang)
        def _launch_3(gid_: Int) {imm _l3_a0, imm _l3_a1, imm _l3_a2, imm _l3_a3, imm _l3_a4, imm _l3_a5, imm _l3_a6, imm _l3_a7, imm _l3_a8}:
            m3_angle_increment_kernel_cell(gid_, _l3_a0, _l3_a1, _l3_a2, _l3_a3, _l3_a4, _l3_a5, _l3_a6, _l3_a7, _l3_a8)
        host_launch(_launch_3, launch_count((_grid(b * l * nh * r_ang), 1, 1), (MAMBA3_TPB, 1, 1)), 52)
    else:
        ctx.enqueue_function[m3_angle_increment_kernel](
            theta_out.unsafe_ptr(), in_proj.unsafe_ptr(), dt_work.unsafe_ptr(),
            Int32(b), Int32(l), Int32(q0), Int32(nh), Int32(dip), Int32(c_ang),
            grid_dim=(_grid(b * l * nh * r_ang), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_angle_increment_kernel"))
    # TOMBSTONE: MOJOLEARN_IDN_M3_ANGLE_PARALLEL (unmeasured opt-in arm: the exact-integer parallel S10 angle chain; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 42ef6d7c75.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_ANGLE_PARALLEL.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l4_a0 = theta_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a1 = theta_state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a2 = theta_last.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a3 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a4 = dt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a5 = Int32(b)
        var _l4_a6 = Int32(l)
        var _l4_a7 = Int32(q0)
        var _l4_a8 = Int32(nh)
        var _l4_a9 = Int32(dip)
        var _l4_a10 = Int32(c_ang)
        def _launch_4(gid_: Int) {imm _l4_a0, imm _l4_a1, imm _l4_a2, imm _l4_a3, imm _l4_a4, imm _l4_a5, imm _l4_a6, imm _l4_a7, imm _l4_a8, imm _l4_a9, imm _l4_a10}:
            m3_angle_kernel_cell(gid_, _l4_a0, _l4_a1, _l4_a2, _l4_a3, _l4_a4, _l4_a5, _l4_a6, _l4_a7, _l4_a8, _l4_a9, _l4_a10)
        host_launch(_launch_4, launch_count((_grid(b * nh * r_ang), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_angle_kernel](
            theta_out.unsafe_ptr(),
            theta_state.unsafe_ptr(),
            theta_last.unsafe_ptr(),
            in_proj.unsafe_ptr(),
            dt_work.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(nh),
            Int32(dip),
            Int32(c_ang),
            grid_dim=(_grid(b * nh * r_ang), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_angle_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l5_a0 = rotq_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a1 = rotk_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a2 = theta_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a3 = bcb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a4 = bcc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a5 = b_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a6 = c_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l5_a7 = Int32(b)
        var _l5_a8 = Int32(l)
        var _l5_a9 = Int32(q0)
        var _l5_a10 = Int32(nh)
        def _launch_5(gid_: Int) {imm _l5_a0, imm _l5_a1, imm _l5_a2, imm _l5_a3, imm _l5_a4, imm _l5_a5, imm _l5_a6, imm _l5_a7, imm _l5_a8, imm _l5_a9, imm _l5_a10}:
            m3_rot_kernel_cell(gid_, _l5_a0, _l5_a1, _l5_a2, _l5_a3, _l5_a4, _l5_a5, _l5_a6, _l5_a7, _l5_a8, _l5_a9, _l5_a10)
        host_launch(_launch_5, launch_count((_grid(b * l * nh * (n_state // 2)), 1, 1), (MAMBA3_TPB, 1, 1)), 205)
    else:
        ctx.enqueue_function[m3_rot_kernel](
            rotq_work.unsafe_ptr(),
            rotk_work.unsafe_ptr(),
            theta_out.unsafe_ptr(),
            bcb.unsafe_ptr(),
            bcc.unsafe_ptr(),
            b_bias.unsafe_ptr(),
            c_bias.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(nh),
            grid_dim=(_grid(b * l * nh * (n_state // 2)), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_rot_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l6_a0 = qkdot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a1 = bcb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a2 = bcc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a3 = b_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a4 = c_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a5 = gamma_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l6_a6 = Int32(b)
        var _l6_a7 = Int32(l)
        var _l6_a8 = Int32(q0)
        var _l6_a9 = Int32(nh)
        def _launch_6(gid_: Int) {imm _l6_a0, imm _l6_a1, imm _l6_a2, imm _l6_a3, imm _l6_a4, imm _l6_a5, imm _l6_a6, imm _l6_a7, imm _l6_a8, imm _l6_a9}:
            m3_qkdot_kernel_cell(gid_, _l6_a0, _l6_a1, _l6_a2, _l6_a3, _l6_a4, _l6_a5, _l6_a6, _l6_a7, _l6_a8, _l6_a9)
        host_launch(_launch_6, launch_count((_grid(b * l * nh), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_qkdot_kernel](
            qkdot.unsafe_ptr(),
            bcb.unsafe_ptr(),
            bcc.unsafe_ptr(),
            b_bias.unsafe_ptr(),
            c_bias.unsafe_ptr(),
            gamma_work.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(nh),
            grid_dim=(_grid(b * l * nh), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_qkdot_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l7_a0 = kscale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a1 = rotk_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a2 = scale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a3 = gamma_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a4 = Int32(b * t_work * nh * n_state)
        def _launch_7(gid_: Int) {imm _l7_a0, imm _l7_a1, imm _l7_a2, imm _l7_a3, imm _l7_a4}:
            m3_kscale_kernel_cell(gid_, _l7_a0, _l7_a1, _l7_a2, _l7_a3, _l7_a4)
        host_launch(_launch_7, launch_count((_grid(b * t_work * nh * n_state), 1, 1), (MAMBA3_TPB, 1, 1)), 20)
    else:
        ctx.enqueue_function[m3_kscale_kernel](
            kscale_work.unsafe_ptr(),
            rotk_work.unsafe_ptr(),
            scale_work.unsafe_ptr(),
            gamma_work.unsafe_ptr(),
            Int32(b * t_work * nh * n_state),
            grid_dim=(_grid(b * t_work * nh * n_state), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_kscale_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l8_a0 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l8_a1 = adt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l8_a2 = Int32(b)
        var _l8_a3 = Int32(t_work)
        var _l8_a4 = Int32(nh)
        var _l8_a5 = Int32(nc)
        var _l8_a6 = Int32(qv)
        def _launch_8(gid_: Int) {imm _l8_a0, imm _l8_a1, imm _l8_a2, imm _l8_a3, imm _l8_a4, imm _l8_a5, imm _l8_a6}:
            m3_dacs_kernel_cell(gid_, _l8_a0, _l8_a1, _l8_a2, _l8_a3, _l8_a4, _l8_a5, _l8_a6)
        host_launch(_launch_8, launch_count((_grid(b * nh * nc), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_dacs_kernel](
            dacs.unsafe_ptr(),
            adt_work.unsafe_ptr(),
            Int32(b),
            Int32(t_work),
            Int32(nh),
            Int32(nc),
            Int32(qv),
            grid_dim=(_grid(b * nh * nc), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_dacs_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l9_a0 = seg_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a1 = adt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a2 = Int32(b)
        var _l9_a3 = Int32(t_work)
        var _l9_a4 = Int32(nh)
        var _l9_a5 = Int32(nc)
        var _l9_a6 = Int32(qv)
        def _launch_9(gid_: Int) {imm _l9_a0, imm _l9_a1, imm _l9_a2, imm _l9_a3, imm _l9_a4, imm _l9_a5, imm _l9_a6}:
            m3_seg_l_kernel_cell(gid_, _l9_a0, _l9_a1, _l9_a2, _l9_a3, _l9_a4, _l9_a5, _l9_a6)
        host_launch(_launch_9, launch_count((_grid(b * nc * nh * qv), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_seg_l_kernel](
            seg_l.unsafe_ptr(),
            adt_work.unsafe_ptr(),
            Int32(b),
            Int32(t_work),
            Int32(nh),
            Int32(nc),
            Int32(qv),
            grid_dim=(_grid(b * nc * nh * qv), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_seg_l_kernel"))
    if apply_resume:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l10_a0 = h_state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a1 = pend_k.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a2 = pend_v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a3 = dt_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a4 = sig_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l10_a5 = Int32(b)
            var _l10_a6 = Int32(t_work)
            var _l10_a7 = Int32(nh)
            def _launch_10(gid_: Int) {imm _l10_a0, imm _l10_a1, imm _l10_a2, imm _l10_a3, imm _l10_a4, imm _l10_a5, imm _l10_a6, imm _l10_a7}:
                m3_resume_kernel_cell(gid_, _l10_a0, _l10_a1, _l10_a2, _l10_a3, _l10_a4, _l10_a5, _l10_a6, _l10_a7)
            host_launch(_launch_10, launch_count((_grid(b * nh * p_dim * n_state), 1, 1), (MAMBA3_TPB, 1, 1)), 66)
        else:
            ctx.enqueue_function[m3_resume_kernel](
                h_state.unsafe_ptr(),
                pend_k.unsafe_ptr(),
                pend_v.unsafe_ptr(),
                dt_work.unsafe_ptr(),
                sig_work.unsafe_ptr(),
                Int32(b),
                Int32(t_work),
                Int32(nh),
                grid_dim=(_grid(b * nh * p_dim * n_state), 1, 1),
                block_dim=(MAMBA3_TPB, 1, 1),
            )
        m3_phase_tick(ctx, phase_tick, String("m3_resume_kernel"))
    # TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_STATEPASS (unmeasured old path: the fused serial state pass in place of decay + increment + scan; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 8c5ab3e7af.
    # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_STATEPASS.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
    # qk_s has B*C*H*Q*Q cells; Q>=32, so Q+1 decay entries fit.
    # Its lifetime as decay scratch ends before the QK kernel below.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l11_a0 = qk_s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l11_a1 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l11_a2 = Int32(b * nh * nc)
        var _l11_a3 = Int32(qv)
        def _launch_11(gid_: Int) {imm _l11_a0, imm _l11_a1, imm _l11_a2, imm _l11_a3}:
            m3_state_decay_kernel_cell(gid_, _l11_a0, _l11_a1, _l11_a2, _l11_a3)
        host_launch(_launch_11, launch_count((_grid(b * nh * nc * (qv + 1)), 1, 1), (MAMBA3_TPB, 1, 1)), 43)
    else:
        ctx.enqueue_function[m3_state_decay_kernel](
            qk_s.unsafe_ptr(), dacs.unsafe_ptr(), Int32(b * nh * nc), Int32(qv),
            grid_dim=(_grid(b * nh * nc * (qv + 1)), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_state_decay_kernel"))
    # One million increment cells provides ample independent tile work.
    # Only tiny and original large grid cases have been priced; the cutoff
    # is an occupancy guard, not a measured optimum across intermediate sizes.
    # Apple retains its prior default until separately performance-validated.
    var use_increment_tile = False
    comptime if column_max_block_size(TARGET_COLUMN) >= 256 and (not HOST_COLUMN and lib_smem_page_fits_for[TARGET_COLUMN, 10240]()):
        # TOMBSTONE: MOJOLEARN_MAMBA3_TILED_INCREMENT (unmeasured opt-in arm: the state-increment tile on every column that fits, Apple included; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 17dfff96d5.
        # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_TILED_INCREMENT.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_INCREMENT_TILE (unmeasured old path: no increment tile on NVIDIA and AMD; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 2c7e9967c3.
        # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_INCREMENT_TILE.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        comptime if TARGET_COLUMN == COLUMN_NVIDIA or TARGET_COLUMN == COLUMN_AMD:
            use_increment_tile = b * nc * nh >= 128
    if use_increment_tile:
        # AMD MI300X: six-way interleaved medians were 0.349/0.374 of
        # its prior shared-V path. NVIDIA RTX 4090: 0.957/0.951 of the
        # prior 8x32 tile. Both used the two large public shapes, and
        # every direct scalar/shared-V/8x32/16x16 cell was equal.
        # TOMBSTONE: MOJOLEARN_MAMBA3_BALANCED_INCREMENT_TILE (unmeasured opt-in arm: the 16 x 16 increment tile off NVIDIA and AMD; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 0e3f2a5d45.
        # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_BALANCED_INCREMENT_TILE.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        comptime if TARGET_COLUMN == COLUMN_AMD or TARGET_COLUMN == COLUMN_NVIDIA:
            comptime if HOST_COLUMN:
                raise Error("mamba host column: m3_state_increment_tiled_kernel uses threadgroup shared memory; the host column takes the unshared arm")
            else:
                ctx.enqueue_function[m3_state_increment_tiled_kernel[16, 16]](
                    pass_states.unsafe_ptr(), kscale_work.unsafe_ptr(),
                    v_work.unsafe_ptr(), qk_s.unsafe_ptr(),
                    Int32(b), Int32(t_work), Int32(nh), Int32(nc), Int32(qv),
                    grid_dim=(b * nc * nh * 32, 1, 1), block_dim=(256, 1, 1),
                )
        # (the 8 x 32 tile was reached only through MOJOLEARN_MAMBA3_TILED_INCREMENT off NVIDIA / AMD)
    # TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_INCREMENT_V (unmeasured old path: the scalar state increment where shared V fits; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 641484de4f.
    # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_INCREMENT_V.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
    elif (not HOST_COLUMN and lib_smem_page_fits_for[TARGET_COLUMN, 512]()):
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l13_a0 = pass_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a1 = kscale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a2 = v_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a3 = qk_s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l13_a4 = Int32(b)
            var _l13_a5 = Int32(t_work)
            var _l13_a6 = Int32(nh)
            var _l13_a7 = Int32(nc)
            var _l13_a8 = Int32(qv)
            def _launch_13(gid_: Int) {imm _l13_a0, imm _l13_a1, imm _l13_a2, imm _l13_a3, imm _l13_a4, imm _l13_a5, imm _l13_a6, imm _l13_a7, imm _l13_a8}:
                m3_state_increment_shared_v_kernel_cell(gid_, _l13_a0, _l13_a1, _l13_a2, _l13_a3, _l13_a4, _l13_a5, _l13_a6, _l13_a7, _l13_a8)
            host_launch(_launch_13, launch_count(((b * nc * nh * p_dim * n_state + 255) // 256, 1, 1), (256, 1, 1)), 0)
        else:
            ctx.enqueue_function[m3_state_increment_shared_v_kernel](
                pass_states.unsafe_ptr(), kscale_work.unsafe_ptr(),
                v_work.unsafe_ptr(), qk_s.unsafe_ptr(),
                Int32(b), Int32(t_work), Int32(nh), Int32(nc), Int32(qv),
                grid_dim=((b * nc * nh * p_dim * n_state + 255) // 256, 1, 1),
                block_dim=(256, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l14_a0 = pass_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l14_a1 = kscale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l14_a2 = v_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l14_a3 = qk_s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l14_a4 = Int32(b)
            var _l14_a5 = Int32(t_work)
            var _l14_a6 = Int32(nh)
            var _l14_a7 = Int32(nc)
            var _l14_a8 = Int32(qv)
            def _launch_14(gid_: Int) {imm _l14_a0, imm _l14_a1, imm _l14_a2, imm _l14_a3, imm _l14_a4, imm _l14_a5, imm _l14_a6, imm _l14_a7, imm _l14_a8}:
                m3_state_increment_kernel_cell(gid_, _l14_a0, _l14_a1, _l14_a2, _l14_a3, _l14_a4, _l14_a5, _l14_a6, _l14_a7, _l14_a8)
            host_launch(_launch_14, launch_count((_grid(b * nc * nh * p_dim * n_state), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
        else:
            ctx.enqueue_function[m3_state_increment_kernel](
                pass_states.unsafe_ptr(), kscale_work.unsafe_ptr(),
                v_work.unsafe_ptr(), qk_s.unsafe_ptr(),
                Int32(b), Int32(t_work), Int32(nh), Int32(nc), Int32(qv),
                grid_dim=(_grid(b * nc * nh * p_dim * n_state), 1, 1),
                block_dim=(MAMBA3_TPB, 1, 1),
            )
    m3_phase_tick(ctx, phase_tick, String("m3_state_increment_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l15_a0 = pass_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a1 = h_last.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a2 = h_state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a3 = qk_s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l15_a4 = Int32(b)
        var _l15_a5 = Int32(nh)
        var _l15_a6 = Int32(nc)
        var _l15_a7 = Int32(qv)
        def _launch_15(gid_: Int) {imm _l15_a0, imm _l15_a1, imm _l15_a2, imm _l15_a3, imm _l15_a4, imm _l15_a5, imm _l15_a6, imm _l15_a7}:
            m3_state_scan_kernel_cell(gid_, _l15_a0, _l15_a1, _l15_a2, _l15_a3, _l15_a4, _l15_a5, _l15_a6, _l15_a7)
        host_launch(_launch_15, launch_count((_grid(b * nh * p_dim * n_state), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_state_scan_kernel](
            pass_states.unsafe_ptr(), h_last.unsafe_ptr(), h_state.unsafe_ptr(),
            qk_s.unsafe_ptr(), Int32(b), Int32(nh), Int32(nc), Int32(qv),
            grid_dim=(_grid(b * nh * p_dim * n_state), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_state_scan_kernel"))
    # TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_QKS (unmeasured old path: the scalar qk_s kernel where the tile fits; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at acdae84cf3.
    # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_QKS.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
    comptime if (not HOST_COLUMN and lib_smem_page_fits_for[TARGET_COLUMN, 5248]()):
        comptime if HOST_COLUMN:
            raise Error("mamba host column: m3_qk_s_tiled_kernel uses threadgroup shared memory; the host column takes the unshared arm")
        else:
            ctx.enqueue_function[m3_qk_s_tiled_kernel](
                qk_s.unsafe_ptr(),
                rotq_work.unsafe_ptr(),
                kscale_work.unsafe_ptr(),
                Int32(b),
                Int32(t_work),
                Int32(nh),
                Int32(nc),
                Int32(qv),
                grid_dim=(b * nc * nh * (qv // 8) * (qv // 32), 1, 1),
                block_dim=(256, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l17_a0 = qk_s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l17_a1 = rotq_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l17_a2 = kscale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l17_a3 = Int32(b)
            var _l17_a4 = Int32(t_work)
            var _l17_a5 = Int32(nh)
            var _l17_a6 = Int32(nc)
            var _l17_a7 = Int32(qv)
            def _launch_17(gid_: Int) {imm _l17_a0, imm _l17_a1, imm _l17_a2, imm _l17_a3, imm _l17_a4, imm _l17_a5, imm _l17_a6, imm _l17_a7}:
                m3_qk_s_kernel_cell(gid_, _l17_a0, _l17_a1, _l17_a2, _l17_a3, _l17_a4, _l17_a5, _l17_a6, _l17_a7)
            host_launch(_launch_17, launch_count((_grid(b * nc * nh * qv * qv), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
        else:
            ctx.enqueue_function[m3_qk_s_kernel](
                qk_s.unsafe_ptr(),
                rotq_work.unsafe_ptr(),
                kscale_work.unsafe_ptr(),
                Int32(b),
                Int32(t_work),
                Int32(nh),
                Int32(nc),
                Int32(qv),
                grid_dim=(_grid(b * nc * nh * qv * qv), 1, 1),
                block_dim=(MAMBA3_TPB, 1, 1),
            )
    m3_phase_tick(ctx, phase_tick, String("m3_qk_s_kernel"))
    # Keep tiny and unpriced columns on their existing launch. The group
    # threshold supplies ample tile work; it is not an intermediate-size tune.
    # Host keeps the same scalar chains.
    var use_yintra_tile = False
    comptime if column_max_block_size(TARGET_COLUMN) >= 256 and (not HOST_COLUMN and lib_smem_page_fits_for[TARGET_COLUMN, 10240]()):
        # TOMBSTONE: MOJOLEARN_IDN_M3_YINTRA_RESOURCE_TILE (unmeasured opt-in arm NI42: the y-intra tile on every GPU that fits, IDENTICAL; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at f484785e59.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_M3_YINTRA_RESOURCE_TILE.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_MAMBA3_TILED_YINTRA (unmeasured opt-in arm: the y-intra tile on every column that fits; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at f4af7989dd.
        # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_TILED_YINTRA.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_YINTRA (unmeasured old path: no y-intra tile on NVIDIA; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 3b67ed3496.
        # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_YINTRA.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
        comptime if TARGET_COLUMN == COLUMN_NVIDIA:
            use_yintra_tile = b * nc * nh >= 128
    if use_yintra_tile:
        comptime if HOST_COLUMN:
            raise Error("mamba host column: m3_yintra_tiled_kernel uses threadgroup shared memory; the host column takes the unshared arm")
        else:
            ctx.enqueue_function[m3_yintra_tiled_kernel](
                yintra.unsafe_ptr(), qk_s.unsafe_ptr(), seg_l.unsafe_ptr(), v_work.unsafe_ptr(),
                Int32(b), Int32(l), Int32(q0), Int32(nh), Int32(nc), Int32(qv),
                grid_dim=(b * nh * ((q0 + l + 7) // 8) * 2, 1, 1),
                block_dim=(256, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l19_a0 = yintra.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l19_a1 = qk_s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l19_a2 = seg_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l19_a3 = v_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l19_a4 = Int32(b)
            var _l19_a5 = Int32(l)
            var _l19_a6 = Int32(q0)
            var _l19_a7 = Int32(nh)
            var _l19_a8 = Int32(nc)
            var _l19_a9 = Int32(qv)
            def _launch_19(gid_: Int) {imm _l19_a0, imm _l19_a1, imm _l19_a2, imm _l19_a3, imm _l19_a4, imm _l19_a5, imm _l19_a6, imm _l19_a7, imm _l19_a8, imm _l19_a9}:
                m3_yintra_kernel_cell(gid_, _l19_a0, _l19_a1, _l19_a2, _l19_a3, _l19_a4, _l19_a5, _l19_a6, _l19_a7, _l19_a8, _l19_a9)
            host_launch(_launch_19, launch_count((_grid(b * l * nh * p_dim), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
        else:
            ctx.enqueue_function[m3_yintra_kernel](
                yintra.unsafe_ptr(),
                qk_s.unsafe_ptr(),
                seg_l.unsafe_ptr(),
                v_work.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(q0),
                Int32(nh),
                Int32(nc),
                Int32(qv),
                grid_dim=(_grid(b * l * nh * p_dim), 1, 1),
                block_dim=(MAMBA3_TPB, 1, 1),
            )
    m3_phase_tick(ctx, phase_tick, String("m3_yintra_kernel"))
    # TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_YSTATE (unmeasured old path: the scalar y-state kernel where the tile fits; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 84eefc33e6.
    # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_YSTATE.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
    comptime if (not HOST_COLUMN and lib_smem_page_fits_for[TARGET_COLUMN, 5248]()):
        comptime if HOST_COLUMN:
            raise Error("mamba host column: m3_ystate_tiled_kernel uses threadgroup shared memory; the host column takes the unshared arm")
        else:
            ctx.enqueue_function[m3_ystate_tiled_kernel](
                ystate.unsafe_ptr(),
                rotq_work.unsafe_ptr(),
                pass_states.unsafe_ptr(),
                dacs.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(q0),
                Int32(nh),
                Int32(nc),
                Int32(qv),
                grid_dim=(b * nh * ((q0 + l + 7) // 8) * 2, 1, 1),
                block_dim=(256, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l21_a0 = ystate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a1 = rotq_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a2 = pass_states.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a3 = dacs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l21_a4 = Int32(b)
            var _l21_a5 = Int32(l)
            var _l21_a6 = Int32(q0)
            var _l21_a7 = Int32(nh)
            var _l21_a8 = Int32(nc)
            var _l21_a9 = Int32(qv)
            def _launch_21(gid_: Int) {imm _l21_a0, imm _l21_a1, imm _l21_a2, imm _l21_a3, imm _l21_a4, imm _l21_a5, imm _l21_a6, imm _l21_a7, imm _l21_a8, imm _l21_a9}:
                m3_ystate_kernel_cell(gid_, _l21_a0, _l21_a1, _l21_a2, _l21_a3, _l21_a4, _l21_a5, _l21_a6, _l21_a7, _l21_a8, _l21_a9)
            host_launch(_launch_21, launch_count((_grid(b * l * nh * p_dim), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
        else:
            ctx.enqueue_function[m3_ystate_kernel](
                ystate.unsafe_ptr(),
                rotq_work.unsafe_ptr(),
                pass_states.unsafe_ptr(),
                dacs.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(q0),
                Int32(nh),
                Int32(nc),
                Int32(qv),
                grid_dim=(_grid(b * l * nh * p_dim), 1, 1),
                block_dim=(MAMBA3_TPB, 1, 1),
            )
    m3_phase_tick(ctx, phase_tick, String("m3_ystate_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l22_a0 = skip_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a1 = gate_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a2 = yintra.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a3 = ystate.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a4 = qkdot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a5 = v_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a6 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a7 = d_skip.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a8 = rotq_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a9 = rotk_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a10 = bcb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a11 = bcc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a12 = b_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a13 = c_bias.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a14 = scale_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a15 = betap_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l22_a16 = Int32(b)
        var _l22_a17 = Int32(l)
        var _l22_a18 = Int32(q0)
        var _l22_a19 = Int32(nh)
        var _l22_a20 = Int32(dip)
        var _l22_a21 = Int32(c_z)
        def _launch_22(gid_: Int) {imm _l22_a0, imm _l22_a1, imm _l22_a2, imm _l22_a3, imm _l22_a4, imm _l22_a5, imm _l22_a6, imm _l22_a7, imm _l22_a8, imm _l22_a9, imm _l22_a10, imm _l22_a11, imm _l22_a12, imm _l22_a13, imm _l22_a14, imm _l22_a15, imm _l22_a16, imm _l22_a17, imm _l22_a18, imm _l22_a19, imm _l22_a20, imm _l22_a21}:
            m3_skip_gate_kernel_cell(gid_, _l22_a0, _l22_a1, _l22_a2, _l22_a3, _l22_a4, _l22_a5, _l22_a6, _l22_a7, _l22_a8, _l22_a9, _l22_a10, _l22_a11, _l22_a12, _l22_a13, _l22_a14, _l22_a15, _l22_a16, _l22_a17, _l22_a18, _l22_a19, _l22_a20, _l22_a21)
        host_launch(_launch_22, launch_count((_grid(b * l * nh * p_dim), 1, 1), (MAMBA3_TPB, 1, 1)), 0)
    else:
        ctx.enqueue_function[m3_skip_gate_kernel](
            skip_out.unsafe_ptr(),
            gate_out.unsafe_ptr(),
            yintra.unsafe_ptr(),
            ystate.unsafe_ptr(),
            qkdot.unsafe_ptr(),
            v_work.unsafe_ptr(),
            in_proj.unsafe_ptr(),
            d_skip.unsafe_ptr(),
            rotq_work.unsafe_ptr(),
            rotk_work.unsafe_ptr(),
            bcb.unsafe_ptr(),
            bcc.unsafe_ptr(),
            b_bias.unsafe_ptr(),
            c_bias.unsafe_ptr(),
            scale_work.unsafe_ptr(),
            betap_work.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(q0),
            Int32(nh),
            Int32(dip),
            Int32(c_z),
            grid_dim=(_grid(b * l * nh * p_dim), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_skip_gate_kernel"))
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l23_a0 = k_last.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l23_a1 = v_last.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l23_a2 = rotk_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l23_a3 = v_work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l23_a4 = Int32(b)
        var _l23_a5 = Int32(t_work)
        var _l23_a6 = Int32(nh)
        def _launch_23(gid_: Int) {imm _l23_a0, imm _l23_a1, imm _l23_a2, imm _l23_a3, imm _l23_a4, imm _l23_a5, imm _l23_a6}:
            m3_reports_kernel_cell(gid_, _l23_a0, _l23_a1, _l23_a2, _l23_a3, _l23_a4, _l23_a5, _l23_a6)
        host_launch(_launch_23, launch_count((_grid(b * nh * (n_state + p_dim)), 1, 1), (MAMBA3_TPB, 1, 1)), 24)
    else:
        ctx.enqueue_function[m3_reports_kernel](
            k_last.unsafe_ptr(),
            v_last.unsafe_ptr(),
            rotk_work.unsafe_ptr(),
            v_work.unsafe_ptr(),
            Int32(b),
            Int32(t_work),
            Int32(nh),
            grid_dim=(_grid(b * nh * (n_state + p_dim)), 1, 1),
            block_dim=(MAMBA3_TPB, 1, 1),
        )
    m3_phase_tick(ctx, phase_tick, String("m3_reports_kernel"))
    # The fused build's launches share one in-order queue; its caller
    # waits once at the end of the call.
    ctx.synchronize()
