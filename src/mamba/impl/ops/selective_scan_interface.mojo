# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mamba_ssm/ops/selective_scan_interface.py::selective_scan_ref`, on device.

THE ENTRY SIGNATURE, verbatim, so the caller has one place to read it:

    selective_scan_fn(
        ctx: DeviceContext,
        mut out: DeviceBuffer[DType.float32],       # [M, dim]  S11, stage skip.out
        mut y: DeviceBuffer[DType.float32],         # [M, dim]  S5-S10, stage scan.y
        mut h_state: DeviceBuffer[DType.float32],   # [B, dim, 16] IN and OUT, stage scan.h
        mut u: DeviceBuffer[DType.float32],         # [M, dim]      reference `u`
        mut delta: DeviceBuffer[DType.float32],     # [M, dim]      reference `delta`, POST-softplus
        mut A: DeviceBuffer[DType.float32],         # [dim, 16]     reference `A`
        mut B: DeviceBuffer[DType.float32],         # [M, 16]       reference `B`
        mut C: DeviceBuffer[DType.float32],         # [M, 16]       reference `C`
        mut D: DeviceBuffer[DType.float32],         # [dim]         reference `D`
        batch: Int, seqlen: Int, dim: Int,
        z: Bool, delta_bias: Bool,                  # PRESENCE flags; True is REFUSED (DEVIATION 723)
        delta_softplus: Bool,                       # True is REFUSED (DEVIATION 723)
        return_last_state: Bool,                    # False is REFUSED (DEVIATION 723)
        mut trace: IdentityTrace, prefix: String,
        block_size: Int = 64,
    ) raises

`M = B * L` token-major, exactly the layouts
`mamba/checks/mamba_oracle.mojo::selective_scan_oracle` uses for the same
values (`u`, `delta` `[M, d_inner]`; `a` `[d_inner, D_STATE]`; `bmat`, `cmat`
`[M, D_STATE]`; `h_state` `[B, d_inner, D_STATE]`). That oracle is the
INTERFACE AUTHORITY and this file invents no convention beside it: the only
additions are `out`/`D` (the oracle's block applies seam S11 after the scan
returns; the seam is this lane's, so it is applied here and both results are
written) and the `ctx`/`trace`/`block_size` machinery a device launch needs.

Arguments after the outputs are the reference's ORDER and NAMES --
`(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)`,
`selective_scan_interface.py:127-128`. Outputs come first because the device
kernel shape this file takes does that (`max/kernels/src/state_space/
selective_scan.mojo::selective_scan_fwd_gpu:95-105`, `output` then `x` then
`out_z` then `u`).

WHAT IS FOLLOWED, AND FROM WHICH SOURCE
---------------------------------------
- The ARITHMETIC and its rounding ORDER: `selective_scan_ref` (state-spaces/
  mamba `e9594ce`, `mamba_ssm/ops/selective_scan_interface.py:127-193`),
  seams S5-S11 of `mamba/IDENTICAL_MAMBA_CONTRACT.md` section 4, profile
  `mojolearn.identical.mamba1.fp32.v1`.
- The KERNEL SHAPE: `selective_scan_fwd_gpu` (modular/modular `10d978e`,
  `max/kernels/src/state_space/selective_scan.mojo:74+`). One thread per
  `(batch, dim)` pair, serial over the sequence, `DSTATE = 16` held in
  registers. DEVIATION 722 records what of that kernel is taken and what is
  refused.

**THE TWO SOURCES DISAGREE ABOUT ROUNDING AND THE REFERENCE WINS.** At S8 the
CUDA kernel forms `B * (delta * u)` (`csrc/selective_scan/
selective_scan_fwd_kernel.cuh:162` computes `delta_u_vals = delta * u`, `:222`
multiplies `B_vals[i] * delta_u_vals[r][i]`) and MAX follows it
(`selective_scan.mojo:309` `var delta_u = delta_val * u_val`, `:321`
`var b_t = B_vals * delta_u`). The reference pairs the other way, `(delta * B)
* u` -- `torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)` contracts its
operands left to right, and HuggingFace spells the same order explicitly
(`modeling_mamba.py:214-215`, `discrete_B = dt * B` then `deltaB_u =
discrete_B * u`). At S11 the CUDA kernel SEEDS its output accumulator with
`D * u` (`:163`) and adds the C-h terms onto it (`:266`), D FIRST; the
reference adds `u * D` to the finished `y`, D LAST (`:189`). **MAX does NOT
follow the CUDA kernel here** -- `selective_scan.mojo:323`, `:328-329` reduces
the C-h terms first and then does `output_val += D_val * u_val`, D last, which
is the reference's order and this profile's -- so a reader who took S8 from
MAX must not assume S11 came from there too. Contract section 4 pins the
REFERENCE's order at both seams. Fixtures F5 and F6 separate them, and the
sabotage switches below are how this file is shown to be on the right side of
each. **Do not "fix" either seam toward the kernel.**

WHAT THIS FILE DOES NOT DO
---------------------------
S12 (`out * silu(z)`, stage `gate.out`) and S14 (`delta = softplus(dt +
bias)`, stage `softplus.out`) are recorded stages of the BLOCK
(`mamba/impl/modeling/modeling_mamba.mojo`), not of the
scan, so this file refuses `z`, `delta_bias` and `delta_softplus` rather than
carrying a second spelling of a seam it does not own. DEVIATION 723.

`refuse_nonfinite` (contract section 6, row 39) is the DRIVER's door: it runs
once over the inputs and the weights before any recorded stage. Nothing here
re-tests, and nothing here can produce a NaN from finite inputs under the
profile's ranges.

THE DEVIATIONS THIS FILE USES
-----------------------------
**DEVIATION 720** (shared with `mamba_oracle.mojo:41-54`, its host spelling):
`pinned_mul`, a multiply spelled `identical_mul_add(a, b, -0.0)` so no codegen
can contract it into a neighboring add and so a `-0.0` product survives.

**DEVIATION 722**: the KERNEL SHAPE is MAX's `selective_scan_fwd_gpu` and not
the reference's loop structure, and the parts of MAX's kernel that would move
bits are refused. TAKEN: one thread per `(batch, dim)` pair with a linear
thread id and a bounds check (`:174-179`); the whole `DSTATE` state vector in
registers (`:186-190`); A's row for the thread's dim hoisted out of the token
loop (`:215-220`); the sequence walked serially, ascending, one token at a
time (`:246-330`). REFUSED, each because it is a different arithmetic and not
a different schedule: the `exp2(A * LOG2E * delta)` substitution for
`exp(delta * A)` (`:38`, `:215-220`, `:320` -- an extra rounding in the LOG2E
product, and `exp2` is not `exp`; `SAB_S5_EXP2`); the `B * (delta * u)`
pairing at S8 (`:309`, `:321`; `SAB_S8_CUDA_PAIRING`); the SIMD tree fold
`(state * C_vals).reduce_add()` at S10 (`:323`) in place of the serial
ascending fma chain (`SAB_S10_DESCENDING` breaks the same clause a different
way). NOT IMPLEMENTED AT ALL, because they serve a backward pass and a schedule
this profile does not have: the `TILE_SIZE = 8` staging with its pre-loaded
B/C tiles and buffered stores (`:243-330`), the `cum_a` / `cum_b` running
products, the `x` checkpoint tensor and its chunking, the group/`n_groups`
fan-out, and the `out_z` fused gate.

Also under 722, and it is a departure from the REFERENCE's shape rather than
MAX's: the reference materializes `deltaA` and `deltaB_u` as full
`[B, D, L, N]` tensors BEFORE the recurrence (ref:162, :167) and this kernel
computes each element inside the recurrence, at the moment it is used. Every
one of those elements is a pure function of its own `(b, d, l, n)` inputs, so
moving the computation moves no bit; what it buys is that the kernel needs no
storage that grows with `L`, which is what lets one thread own a whole
sequence.

**DEVIATION 723**: the entry point matches the reference's argument order and
names but REFUSES four of the configurations the reference admits, each refused BY NAME
at the door rather than implemented and left untested (`reached-but-inert`).
`z` and `delta_bias` are presence flags and True raises, because S12 and S14
are the block's recorded stages; `delta_softplus` True raises for the same
reason; `return_last_state` False raises because `h_state` is in-and-out on
every call. Three branches of `selective_scan_ref` are likewise NOT implemented
and cannot be reached from this signature: the complex-`A` arm (`:152-156`,
`:185-186` -- FP32 real only, contract section 3), the non-variable `B`/`C`
arm (`:163-164`, `:176-177` -- Mamba-1's `x_proj` always makes both
per-token), and the 4-D grouped `B`/`C` arms with their `repeat` fan-out
(`:168-170`, `:171-172`, `:181-182`), since the profile is `n_groups = 1`.

**DEVIATION 724 IS NOT USED BY THIS FILE** and remains free for the lane.

`[[mojo-buffer-freed-at-last-use]]`: every buffer here is the CALLER's and
the caller keeps it alive past `ctx.synchronize()`.
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu import block_dim, block_idx, thread_idx
from std.math import exp2
from std.sys.compile import is_defined

from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
from checks.numerics import ftz, identical_exp, identical_mul_add, identical_mul, GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

from mamba.impl.ops.m1_persistent_scan import m1_persistent_scan
# TOMBSTONE: MOJOLEARN_AFN_MAMBA1_CHUNKSCAN (with MOJOLEARN_AFN26_MAMBA1_CHUNKS16/64) (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch
# The scan's math is written once (Andrew, 2026-11-22: one body per operation): the seams, the whole
# thread body and the sabotage arms below live in autograd/kernels/mamba1_scan_body.mojo, which the
# kernels here, the backward's kernels and the generic SelectiveScan op all call. The arms are imported
# (and so still importable from this module); their documentation stays here, beside the seams.
from autograd.kernels.mamba1_scan_body import (
    ANY_SABOTAGE,
    SAB_S5_EXP2,
    SAB_S8_CUDA_PAIRING,
    SAB_S9_UNFUSED,
    SAB_S10_DESCENDING,
    SAB_S11_D_FIRST,
    m1_scan_cell,
)


# ===========================================================================
# CONSTANTS
# ===========================================================================

comptime MAX_DSTATE = 16
"""`MAX_DSTATE` in BOTH device kernels -- `selective_scan.mojo:39` and
`selective_scan_fwd_kernel.cuh`'s `MAX_DSTATE` -- and `d_state` in contract
section 3. Declared here rather than imported from
`mamba/checks/mamba_fixture.mojo` because both reference kernels declare it
themselves, and because the device spelling is an INDEPENDENT transcription
of the arithmetic (the oracle's header states that separation); the only
things shared with the host side are the seam functions in
`checks/numerics.mojo`."""


# ===========================================================================
# THE SABOTAGE SWITCHES
# ===========================================================================
# OFF in every build that does not name them. Each is a specific way to break
# a seam this file pins, reachable by a plausible implementer -- three of the
# five are what you get by implementing from the CUDA kernel or from MAX instead
# of from the reference, which is exactly the mistake this lane's contract
# was written to prevent. A gate that has never failed is a gate nobody has
# tested.
#
#     tools/with_identical_mode.sh pixi run mojo run \
#         -D MOJOLEARN_MAMBA_SABOTAGE_S8_CUDA_PAIRING=1 \
#         -I . mamba/checks/mamba_check.mojo
#
#: S8 pairs the CUDA way, `B * (delta * u)` (cuh:162 with :222, and MAX
#: `selective_scan.mojo:309`, `:321`), instead of the reference's `(delta * B) *
#: u`. Contract section 4 seam S8, fixture F5.
#: S9 rounds TWICE -- `ftz(identical_mul(deltaA, h))` then `ftz(... + deltaB_u)`
#: -- which is the torch reference's own literal spelling (`x = deltaA[:, :,
#: i] * x + deltaB_u[:, :, i]`, ref:175) and is what an implementer gets by
#: writing `a * h + b` on a backend that does not contract. Contract section
#: 4 seam S9 pins the FUSED single rounding; fixture F2.
#: S11 seeds the fold accumulator with `D * u` and lets the C-h terms
#: accumulate onto it, D FIRST -- the CUDA kernel's shape (cuh:163). The
#: profile adds `u * D` to the FINISHED y, D last. Fixture F6.
#: S10 folds n DESCENDING instead of ascending. The einsum's fold order is
#: torch-internal, so the contract pins the CUDA kernel's ascending
#: `state_idx` walk (cuh:168-266); a descending fold is the same set of terms
#: in a different order and rounds differently.
#: S6 computes `exp2(A * LOG2E * delta)` instead of `exp(delta * A)` -- MAX's
#: optimization (`selective_scan.mojo:38`, `:215-220`, `:320`) and the CUDA
#: kernel's (`cuh:174-176`, `:222`). A DIFFERENT FUNCTION: the LOG2E product
#: is a rounding the reference does not have, and `exp2` is not `exp`.
#: Contract section 4 seam S5-S6, and row 12's whole argument.

# WHAT EACH SABOTAGE WAS MEASURED TO DO, 2026-08-23, Apple M4 through MAX,
# IDENTICAL mode, device card diffed against `mamba_block_oracle`'s. Every
# one of the five FAILS the diff, and the SHAPE AT WHICH IT FIRST FAILS is
# the part worth reading:
#
#   S8_CUDA_PAIRING   fails at b=1 l=1 d_model=8,  1 ulp on scan.y and scan.h
#   S11_D_FIRST       fails at b=1 l=1 d_model=8,  and it moves scan.y by the
#                     WHOLE `D * u` term, not by an ulp, because the seed
#                     leaks into the stage recorded before D
#   S10_DESCENDING    fails at b=1 l=1 d_model=8,  1 ulp on scan.y
#   S9_UNFUSED        agrees at every L = 1 shape, first fails at L = 4
#   S5_EXP2           agrees at every L = 1 shape, first fails at L = 4
#
# **A FIXTURE WHOSE ONLY SHAPE IS L = 1 CANNOT SEE S5, S6 OR S9 AT ALL**, and
# that is structural rather than unlucky: at the first token `h` is the zero
# state, so `h = fma(deltaA, 0, deltaB_u)` is `deltaB_u` for EVERY value of
# `deltaA` and for either rounding. `deltaA` -- and with it the whole of the
# exp seam -- is multiplied by zero. The gate shapes in contract section 3
# carry L in {4, 16, 64, 257} and are therefore fine, but gate D's decode arm
# is exactly an L = 1 call, so a decode-only fixture is blind to three of the
# seven seams this file owns and must never be the only arm. Recorded here
# because the next person to trim a fixture for speed will reach for L = 1.
# (The same shape boundary shows in FAST mode, which agrees with the host
# oracle at every L = 1 shape and diverges from L = 4 on: same reason.)



# `-D MOJOLEARN_IDN_M1_SCAN=<arm>` (lane/grid-prune 2026-10-07): ONE switch
# for the alternative Mamba-1 scans: 2 state_window (NI38), 3 persistent
# (arm 1 affine_prefix, NN34, deleted 2026-10-11: TOMBSTONE below). Replaces
# MOJOLEARN_NN34_AFFINE_PREFIX, MOJOLEARN_IDN_M1_STATE_WINDOW and
# MOJOLEARN_IDN_M1_PERSISTENT_SCAN (refused in
# core/six_lane_experiment_guards.mojo), whose crosses were refused or inert.
# PROMOTED 2026-10-11 (grid g50ebe26a5, arm m1_scan=persistent vs today's defaults, one run per arm): mamba1-forward gaussian
# NV L40S 5.563 -> 3.550 ms (v1242), AMD MI325X 9.934 -> 3.204 ms (a1350); avg ratio 0.454 (state_window=2: 0.468);
# hash 602f9ec5 on both vendors. Arm 3 (persistent) is the only alternative scan left.
# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN (the Mamba-1 scan arm switch, EXP:2071; arm 3 persistent is the promoted default, arms 0 (old scan) and 2 (NI38 state_window) go; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at fcaa656130.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
comptime M1_SCAN = 3
# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN=1 (NN34 affine_prefix Mamba-1 scan; LOSER: mamba1-forward gaussian NV 5.40 -> 10.41 ms (1.93), AMD 3.14 -> 8.38 ms (2.67), avg 2.30, vs arm 3 persistent) deleted 2026-10-11 by 291629888; code recoverable at 291629888^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN_1.patch (neural_scan_profile.mojo, neural_mamba_scan.mojo and the host/gen twins come back with it); record in docs/TOMBSTONES.md.
comptime M1_SCAN_PERSISTENT = 3
# lane/neural-fusions (L13): the persistent chunked scan, one launch, bits
# unchanged (m1_persistent_scan.mojo). Exclusive with the NI38 window arm.
# The native host keeps the shipped serial kernel (the same graph).
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-28-neural; code recoverable at 9cf14671a2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-28-neural.patch; record in docs/TOMBSTONES.md.
from autograd.neural_fast_nvamd import NF_M1_PERSISTENT_SCAN  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime IDN_M1_PERSISTENT_SCAN = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_M1_PERSISTENT_SCAN)
    and M1_SCAN == M1_SCAN_PERSISTENT
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
    and not ANY_SABOTAGE
)


def mamba_scan_sabotage_name() -> String:
    """Which sabotage this binary compiled with, for a gate's banner."""
    comptime if SAB_S8_CUDA_PAIRING:
        return String("S8_CUDA_PAIRING")
    comptime if SAB_S9_UNFUSED:
        return String("S9_UNFUSED")
    comptime if SAB_S11_D_FIRST:
        return String("S11_D_FIRST")
    comptime if SAB_S10_DESCENDING:
        return String("S10_DESCENDING")
    comptime if SAB_S5_EXP2:
        return String("S5_EXP2")
    return String("none")


# ===========================================================================
# THE KERNEL
# ===========================================================================


def selective_scan_fwd_kernel[
    DSTATE: Int
](
    out_ptr: MutPointer[Float32, MutAnyOrigin],
    y_ptr: MutPointer[Float32, MutAnyOrigin],
    h_ptr: MutPointer[Float32, MutAnyOrigin],
    u_ptr: MutPointer[Float32, MutAnyOrigin],
    delta_ptr: MutPointer[Float32, MutAnyOrigin],
    a_ptr: MutPointer[Float32, MutAnyOrigin],
    b_ptr: MutPointer[Float32, MutAnyOrigin],
    c_ptr: MutPointer[Float32, MutAnyOrigin],
    d_ptr: MutPointer[Float32, MutAnyOrigin],
    batch_in: Int32,
    seqlen_in: Int32,
    dim_in: Int32,
):
    selective_scan_fwd_kernel_cell[DSTATE](Int(block_dim.x) * Int(block_idx.x) + Int(thread_idx.x), out_ptr, y_ptr, h_ptr, u_ptr, delta_ptr, a_ptr, b_ptr, c_ptr, d_ptr, batch_in, seqlen_in, dim_in)


@always_inline
def selective_scan_fwd_kernel_cell[
    DSTATE: Int
](gid_: Int,
    out_ptr: MutPointer[Float32, MutAnyOrigin],
    y_ptr: MutPointer[Float32, MutAnyOrigin],
    h_ptr: MutPointer[Float32, MutAnyOrigin],
    u_ptr: MutPointer[Float32, MutAnyOrigin],
    delta_ptr: MutPointer[Float32, MutAnyOrigin],
    a_ptr: MutPointer[Float32, MutAnyOrigin],
    b_ptr: MutPointer[Float32, MutAnyOrigin],
    c_ptr: MutPointer[Float32, MutAnyOrigin],
    d_ptr: MutPointer[Float32, MutAnyOrigin],
    batch_in: Int32,
    seqlen_in: Int32,
    dim_in: Int32,
):
    """One `(batch, dim)` pair per thread, the whole sequence in order.

    THE SHAPE IS MAX'S (`selective_scan_fwd_gpu:174-179`): `thread_id =
    block_dim.x * block_idx.x + thread_idx.x`, bounds check, `b, d =
    divmod(thread_id, dim)`, `DSTATE` state values in registers. THE ORDER IS
    THE REFERENCE'S (`selective_scan_ref:160-187`), line for line:

        :162  deltaA   = exp(delta * A)        S5 `pinned_mul`, S6 `identical_exp`
        :167  deltaB_u = (delta * B) * u       S7 then S8, both `pinned_mul`
        :175  h        = deltaA * h + deltaB_u S9, ONE rounding through fma
        :180  y        = sum_n h[n] * C[n]     S10, serial ascending n from +0.0
        :189  out      = y + u * D             S11, PRODUCT then add, unfused

    WHY NOTHING HERE CAN DEPEND ON THE LAUNCH. A thread owns a whole `(b, d)`
    recurrence: every product, every fma and every fold addition of every one
    of its cells happens in its own registers, and no float crosses a thread
    boundary anywhere in this file -- there is no shared memory, no
    reduction, no atomic. So `block_size` and the grid decide only WHICH
    thread holds a pair, never the sequence of values accumulated into it,
    and batch-composition invariance (contract section 8(c)) is a property of
    the kernel's shape rather than of a check that happens to pass. That is
    the same structural argument `gemm/checks/gemm_identical.mojo`'s
    header makes for its FLAT plan, and it is why Mamba's serial-over-L scan
    can have the clause vLLM's batch-invariant mode cannot give it.

    `y_ptr` and `out_ptr` are both written because both are recorded stages
    (`scan.y` before D, `skip.out` after). The reference computes them in one
    expression, `out = y if D is None else y + u * rearrange(D, ...)`; the
    intermediate is the same value either way and writing it costs a store,
    not a rounding.
    """
    # The body is m1_scan_cell (autograd/kernels/mamba1_scan_body.mojo): this thread's S5-S11 chain,
    # line for line the text that stood here (each seam is documented above and in that file).
    var batch = Int(batch_in)
    var seqlen = Int(seqlen_in)
    var dim = Int(dim_in)
    var thread_id = gid_
    m1_scan_cell[DSTATE](
        thread_id, out_ptr, y_ptr, h_ptr, u_ptr, delta_ptr, a_ptr, b_ptr, c_ptr, d_ptr,
        batch, seqlen, dim,
    )


# ===========================================================================
# THE LAUNCHER
# ===========================================================================


def selective_scan_fn(
    ctx: DeviceContext,
    mut output: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32],
    mut h_state: DeviceBuffer[DType.float32],
    mut u: DeviceBuffer[DType.float32],
    mut delta: DeviceBuffer[DType.float32],
    mut A: DeviceBuffer[DType.float32],
    mut B: DeviceBuffer[DType.float32],
    mut C: DeviceBuffer[DType.float32],
    mut D: DeviceBuffer[DType.float32],
    batch: Int,
    seqlen: Int,
    dim: Int,
    z: Bool,
    delta_bias: Bool,
    delta_softplus: Bool,
    return_last_state: Bool,
    mut trace: IdentityTrace,
    prefix: String,
    block_size: Int = 64,
) raises:
    """`selective_scan_fn(u, delta, A, B, C, D, z, delta_bias,
    delta_softplus, return_last_state)` (`selective_scan_interface.py:118-125`)
    under profile `mojolearn.identical.mamba1.fp32.v1`, seams S5-S11.

    ARGUMENT NAMES AND ORDER ARE THE REFERENCE'S. `z` and `delta_bias` are
    PRESENCE flags rather than buffers -- `False` is the reference's `None` -- and
    both are REFUSED when True (DEVIATION 723): the profile's block owns S12
    (`gate.output`) and S14 (`softplus.output`) as recorded stages of its own, and
    a second spelling of a seam this file does not own is a second place for
    it to drift. `delta` arrives POST-softplus for the same reason, exactly
    as `selective_scan_oracle` receives it. `return_last_state` is pinned
    True: `h_state` is in-and-output on every call, because it is both the
    recorded stage `scan.h` and the state a decode step carries.

    STAGES RECORDED HERE, and the driver must not record them again (the
    trace's tag-uniqueness invariant raises on a duplicate):

        <prefix>.scan.y      [M, dim]        S5-S10, before D
        <prefix>.scan.h      [B, dim, 16]    the state after the last token
        <prefix>.skip.output    [M, dim]        S11

    THAT IS CONTRACT SECTION 7'S CARD ORDER, `scan.y`, `scan.h`, `skip.output`,
    and it is the order these records are emitted in. It is NOT the order the
    seams run in -- S11 is computed inside the token loop, before the final
    state is stored -- and the difference does not matter, because a record is
    a hash of a finished buffer taken after the launch has drained. What DOES
    matter is that the differ aligns two traces by their TAG SEQUENCES
    (`core/identity_trace.mojo`'s rule 2 and the uniqueness invariant), so a
    driver emitting the card in one order and this file in another would make
    every stage after the first transposition align against the wrong record.
    The card order is the contract's; the emission order follows it.

    `block_size` is an EXECUTION plan quantity in the sense of the gemm
    charter's split: no float crosses a thread boundary in the kernel, so
    varying it must move no bit, and a gate that varies it is testing that
    claim rather than choosing a number. It is never read by any expression
    that reaches a seam.
    """
    if z:
        raise Error(
            "selective_scan_fn: z REFUSED. Seam S12 (output * silu(z), stage"
            " gate.output) belongs to the block, mamba/impl/modeling/"
            "models/mamba/modeling_mamba.mojo, not to the scan"
            " (DEVIATION 723)"
        )
    if delta_bias:
        raise Error(
            "selective_scan_fn: delta_bias REFUSED. Seam S14 (delta ="
            " softplus(dt + bias), stage softplus.output) belongs to the block;"
            " pass delta already softplused, as selective_scan_oracle takes"
            " it (DEVIATION 723)"
        )
    if delta_softplus:
        raise Error(
            "selective_scan_fn: delta_softplus REFUSED. Seam S14 belongs to"
            " the block and softplus.output is its recorded stage"
            " (DEVIATION 723)"
        )
    if not return_last_state:
        raise Error(
            "selective_scan_fn: return_last_state False REFUSED. h_state is"
            " in-and-output on every call: it is the recorded stage scan.h and"
            " the state a decode step carries (contract section 5,"
            " DEVIATION 723)"
        )
    if batch < 0 or seqlen < 0 or dim < 0:
        raise Error(
            "selective_scan_fn: negative shape (batch="
            + String(batch)
            + " seqlen="
            + String(seqlen)
            + " dim="
            + String(dim)
            + ")"
        )
    if block_size < 1:
        raise Error(
            "selective_scan_fn: block_size must be >= 1, got "
            + String(block_size)
        )

    var m = batch * seqlen
    _require(len(u), m * dim, "u", "[M, dim]")
    _require(len(delta), m * dim, "delta", "[M, dim]")
    _require(len(A), dim * MAX_DSTATE, "A", "[dim, 16]")
    _require(len(B), m * MAX_DSTATE, "B", "[M, 16]")
    _require(len(C), m * MAX_DSTATE, "C", "[M, 16]")
    _require(len(D), dim, "D", "[dim]")
    _require(len(y), m * dim, "y", "[M, dim]")
    _require(len(output), m * dim, "output", "[M, dim]")
    _require(
        len(h_state), batch * dim * MAX_DSTATE, "h_state", "[B, dim, 16]"
    )

    var total = batch * dim
    if total > 0:
        # TOMBSTONE: MOJOLEARN_IDN_MAMBA1_CHUNKED_SCAN (REJECTED: breaks decode==prefill at 64-token chunk boundaries) deleted 2026-10-28 by lane/mamba-folds; code recoverable at lane/mamba-folds@db803a1337 (never reached main).
        # Restore: no patch (code never reached main); git show db803a1337 for m1_chunked_scan.mojo and its wiring; see docs/TOMBSTONES.md.
        # The refusal lives here, in the area's own module (the pre-push rebuild fence refuses edits to
        # core/six_lane_experiment_guards.mojo, which 81 bindings import).
        comptime assert not is_defined["MOJOLEARN_IDN_MAMBA1_CHUNKED_SCAN"](), "removed: MOJOLEARN_IDN_MAMBA1_CHUNKED_SCAN REJECTED 2026-10-28 (breaks decode==prefill at 64-token chunk boundaries; never on main, lane/mamba-folds@db803a1337); see docs/TOMBSTONES.md"
        comptime if IDN_M1_PERSISTENT_SCAN:
            m1_persistent_scan[MAX_DSTATE](
                ctx, output, y, h_state, u, delta, A, B, C, D, batch, seqlen, dim
            )
        else:
            var grid = (total + block_size - 1) // block_size
            comptime if HOST_COLUMN:
                ctx.synchronize()
                var _l1_a0 = output.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a1 = y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a2 = h_state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a3 = u.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a4 = delta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a5 = A.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a6 = B.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a7 = C.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a8 = D.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
                var _l1_a9 = Int32(batch)
                var _l1_a10 = Int32(seqlen)
                var _l1_a11 = Int32(dim)
                def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5, imm _l1_a6, imm _l1_a7, imm _l1_a8, imm _l1_a9, imm _l1_a10, imm _l1_a11}:
                    selective_scan_fwd_kernel_cell[MAX_DSTATE](gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5, _l1_a6, _l1_a7, _l1_a8, _l1_a9, _l1_a10, _l1_a11)
                host_launch(_launch_1, launch_count((grid, 1, 1), (block_size, 1, 1)), 0)
            else:
                comptime kern = selective_scan_fwd_kernel[MAX_DSTATE]
                ctx.enqueue_function[kern](
                    output.unsafe_ptr(),
                    y.unsafe_ptr(),
                    h_state.unsafe_ptr(),
                    u.unsafe_ptr(),
                    delta.unsafe_ptr(),
                    A.unsafe_ptr(),
                    B.unsafe_ptr(),
                    C.unsafe_ptr(),
                    D.unsafe_ptr(),
                    Int32(batch),
                    Int32(seqlen),
                    Int32(dim),
                    grid_dim=(grid, 1, 1),
                    block_dim=(block_size, 1, 1),
                )
        ctx.synchronize()

    # CONTRACT SECTION 7's card order, exactly: scan.y, scan.h, skip.output.
    trace.record_device(ctx, prefix + ".scan.y", y, m * dim)
    trace.record_device(
        ctx, prefix + ".scan.h", h_state, batch * dim * MAX_DSTATE
    )
    trace.record_device(ctx, prefix + ".skip.output", output, m * dim)


def _require(got: Int, want: Int, name: String, shape: String) raises:
    """A buffer that is the wrong size is a CALLER bug, and it is caught by
    name here rather than by an out-of-bounds device read that returns
    plausible bits."""
    if got < want:
        raise Error(
            "selective_scan_fn: buffer '"
            + name
            + "' holds "
            + String(got)
            + " floats, needs "
            + String(want)
            + " for "
            + shape
        )
