# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`transformers/models/mamba/modeling_mamba.py`: ONE Mamba-1 block, on the
device, under profile `mojolearn.identical.mamba1.fp32.v1`. Arithmetic order
is fixed by that profile; a change needs a DEVIATION.

Reference: `src/transformers/models/mamba/modeling_mamba.py`
(huggingface/transformers `d56c55b`). Partial, inference only.
What is implemented here, symbol by symbol:

| reference | lines | here |
|---|---|---|
| `MambaRMSNorm.forward` | :495-499 | `mamba_rms_norm_kernel`, `mamba_rms_norm` |
| `causal_conv1d_fn` (the torch fallback) | :81-100 | `causal_conv1d_fn_kernel`, `causal_conv1d_fn` |
| `mamba_selective_scan` (the torch fallback) | :175-280 | `mamba_selective_scan` |
| `MambaMixer.forward` | :359-483 | `mamba_mixer_forward` |
| `MambaBlock.forward` | :505-530 | `mamba_block_forward` |

The recurrence itself is NOT here. `mamba_selective_scan` is the reference's
FALLBACK for `selective_scan_fn`, and this file keeps that split: the
recurrent core lives in
`mamba/impl/ops/selective_scan_interface.mojo` (state-spaces/mamba
`e9594ce`, `selective_scan_ref` :127-193), which this file CALLS. The four
projections are not here either: `nn.Linear` is cuBLAS in the reference and
`gemm.fp32.v1` here (`gemm/checks/gemm_identical.mojo::identical_gemm`,
IDENTITY_PATHS row 40).

THE CONTRACT IS `mamba/IDENTICAL_MAMBA_CONTRACT.md` AND IT IS FROZEN. Section
4's seam table decides every rounding below; section 7's stage list decides
every tag. The host oracle `mamba/checks/mamba_oracle.mojo` is the ANSWER,
bit for bit -- this file is an independent transcription of the same order
into kernels, and the two share only the seam functions themselves
(`ftz`, `identical_mul_add`, `identical_exp`, `identical_div`,
`identical_rsqrt`, `identical_silu`, `identical_softplus`), by design.

THE SEAM SPLIT ACROSS THE TWO IMPLEMENTED FILES
-------------------------------------------
This file owns S1-S4 (RMSNorm), S12 (the z gate), S13 (the conv tap chain),
S14 (the softplus), S15 (`A = -exp(A_log)`), S16 (the residual add) and the
four S17 calls. `selective_scan_interface.mojo` owns S5-S11, which includes
the `D` skip -- its DEVIATION 723 refuses `z`, `delta_bias` and
`delta_softplus` for exactly the reason this file refuses to compute S11:
a seam with two spellings is a seam with two places to drift. It also EMITS
the three stages `scan.y`, `skip.out` and `scan.h`, so nothing here records
them (`core/identity_trace.mojo`'s tag-uniqueness invariant raises on a
duplicate, which is the loud failure that keeps the split honest).

WHY NO FLOAT CROSSES A THREAD BOUNDARY IN THIS FILE
----------------------------------------------------
Every kernel below owns its output cell entirely. The RMSNorm fold is one
thread per token row (contract S1: "one fold per row, no block fold"); the
conv is one thread per (batch, channel) walking `l` ascending, which is MAX's
`causal_conv1d.mojo:188-205` shape and the CUDA `causal_conv1d` kernel's;
every other seam is one thread per output cell. There is no shared memory, no
warp primitive, no atomic and no cross-block reduction anywhere in this file.
So clause (b) of contract section 8 (the same bits on 8 repeated launches) and
clause (c) (batch-composition invariance) are properties of the SHAPE of these
kernels, not of a check that happens to pass -- the gemm lane's argument at
its own `gemm_identical.mojo` header, made here for the same reason.

`[[mojo-buffer-freed-at-last-use]]`: every buffer this file hands to a kernel
is a FIELD of `MambaDeviceWeights`, `MambaDeviceState` or `MambaDeviceStages`,
whose lifetime is the struct's. No launcher below allocates a scratch buffer
and returns without waiting.

DEVIATIONS
----------
This file owns 725 through 731. 720 (`pinned_mul`) and 721 (the conv's bias
SEED in both the prefill and the decode path) are the oracle's and the
contract's; 722 and 723 are the scan file's. They are cited, not renumbered.

**DEVIATION 725 -- the execution plan.** The reference is torch ops over whole
tensors; there is no reference kernel decomposition for the
elementwise seams. The plan here is one thread per output cell for every seam
except S1 (one thread per token row, because the fold is per row) and S13
(one thread per (batch, channel), because the conv chain is serial in `l` and
that is MAX's and the CUDA kernel's shape). This is an EXECUTION plan quantity
in `archive/plans/IDENTICAL_GEMM_PLAN.md`'s sense: it decides which thread computes a cell,
never the sequence of values accumulated into it.

**DEVIATION 726 -- the conv window is computed OUT OF PLACE.** The window
after the call is written into `MambaDeviceStages.conv_win` and copied into
`MambaDeviceState.conv_win` afterwards. At `L < d_conv` a thread's four new
window slots overlap the four old ones it still has to read, so an in-place
roll reads its own writes. The reference is out of place too (`causal_conv1d.py`'s
`conv_state.copy_(hidden_states_new[:, :, -state_len:])` copies from a
CONCATENATION, not from `conv_state`), so this matches them; the note exists
only because the in-place spelling is the tempting one and `L >= 4` hides it.

**DEVIATION 727 -- the fallback's bundled steps are SPLIT.**
`mamba_selective_scan` (:202-205, :268, :271) applies `delta_bias`, the
softplus, the `D` skip and the `z` gate around the recurrence, and returns one
tensor. Contract section 7 requires `softplus.out`, `scan.y`, `skip.out` and
`gate.out` as four separate recorded stages. S14 and S12 therefore stay in
THIS file's kernels; S11 goes down with the recurrence because the scan file
owns that seam (its DEVIATION 723); and the recurrent core is called with `z`
and `delta_bias` NOT PRESENT and `delta_softplus` False. Same arithmetic, same
order, four stages instead of one. The reference's own kernel path splits the same
way when `mamba_selective_state_update` is used, so the split is theirs.

**DEVIATION 728 -- `torch.split` is MATERIALIZED.** `torch.split(...)` (:437)
returns views and `gemm.fp32.v1` accepts only contiguous row-major operands
(gemm contract section 2), so `dt`, `B` and `C` are copied into three
contiguous buffers. A copy is not a seam (contract section 4's last sentence)
and the copy kernel touches no arithmetic.

**DEVIATION 729 -- `refuse_nonfinite` reads the device buffers back.**
Contract section 6 refuses a NaN or an infinity BY NAME before any recorded
stage, because NaN payloads are vendor-shaped (row 39 measured three payloads
for one IEEE answer) and a certified stage may not contain one. A kernel
cannot raise, so the entry copies each named input to the host and tests it
there, BY BITS and not by compares (Metal flushes compare operands, row 49).
It costs a drain per input; this profile publishes no timing number (contract
section 9), so the cost buys the clause outright. The host twin of this test
is `mamba_oracle.mojo::refuse_nonfinite` and the two must say the same thing;
it is not imported, because the oracle's header reserves cross-imports to the
SEAM functions and a refusal policy is not one.

**DEVIATION 730 -- `chunk(2, dim=1)` is a COLUMN OFFSET, not a copy.**
`projected_states.chunk(2, dim=1)` (:396) splits `in_proj.out` into the conv
input and the gate. Both halves are read in place from the `[M, 2*d_inner]`
stage buffer at column offsets `0` and `d_inner`. No copy, no seam, and the
recorded `in_proj.out` stage is the whole thing exactly as section 7 lists it.

**DEVIATION 731 -- `ftz` on EVERY buffer load.** Contract section 4 requires
every operand loaded from a buffer to pass `ftz`. The host oracle omits the
flush at two loads whose values were already flushed when they were stored
(`skip_out` into S12, `out_proj` into S16). This file spells the flush at
both: it cannot move a bit (the stored value is flushed) and the contract's
rule is per LOAD, not per value.

THE `OP_NT` TRAP, WRITTEN DOWN SO NOBODY PAYS FOR IT TWICE
-----------------------------------------------------------
Two files in this repository number the GEMM orientations DIFFERENTLY.
`bench/gemm_shapes.mojo` is `OP_NT = 0, OP_TN = 1, OP_NN = 2`.
`gemm/checks/gemm_oracle.mojo` is `OP_NN = 0, OP_NT = 1, OP_TN = 2`, and
that is the numbering `identical_gemm` reads. Passing the bench table's codes
to the GEMM once produced a whole card of plausible, in-bounds, WRONG products
that no assertion caught, because `in_proj.weight` at `[2*d_inner, d_model]`
has exactly as many elements read as `[d_model, 2*d_inner]`. **Every call
below goes through `_gemm_op_nt`, which imports `OP_NT` from `gemm_oracle`
and says which numbering it is in.** The sabotage arm `S17_OP_NUMBERING` is
that mistake, planted, so a gate proves it is caught.

WHAT IS GATED SO FAR, AND WHAT IS NOT
--------------------------------------
GREEN: one shape, B = 1, L = 4, d_model = 8, IDENTICAL mode, all sixteen
computed stages bit-identical to `mamba_oracle.mojo::mamba_block_oracle`,
and all seventeen tags of contract section 7 emitted once each in order.

OWED, and nothing here may be read as covering it: the rest of contract
section 3's shape sweep (B in {1,2,3}, L in {1,4,16,64,257}, d_model 16),
FAST mode, the eight-launch repeat of clause (b), the batch-composition
clause (c), the decode-equals-prefill clause (d) at this composition point,
the row-39 planted-value audit of clause (e), and every one of the six
sabotage arms below -- ALL SIX ARE UNRUN. A sabotage nobody has fired is not
a gate, so no clause in section 4 is falsified by anything in this file yet.
The machine was crashed by parallel builds on 2026-08-23 and the lane was
cut to one tiny run; that is why, and the list above is the debt.

WHAT `NUMERIC_FAST` DOES HERE
------------------------------
Everything, with the pins compiled away, on the same code and the same
launches. FAST makes no identity claim (contract section 8's last sentence).
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from autograd.rms_norm_body import rms_sq_step, rms_rstd, rms_scale
from autograd.kernels.mamba1_scan_body import m1_a_from_a_log
from core.step_phase import step_count_sync
from std.memory import bitcast
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
# Public Mamba forward keeps full-FP32 projection operands in every mode.
# False bypasses NVIDIA TF32 vendor dispatch; IDENTICAL arithmetic is unchanged.
from mamba.impl.modules.idn_gemm_ws import mamba_proj_gemm

# ORIENTATION NUMBERING: this `OP_NT` is `gemm_oracle`'s, where
# `OP_NN = 0, OP_NT = 1, OP_TN = 2`. It is NOT `bench/gemm_shapes.mojo`'s
# `OP_NT = 0`. `identical_gemm` reads this one. See the header's trap note.
from gemm.contract import OP_NN, OP_NT

# `MambaConfig`'s constants and its derived shape
# (`configuration_mamba.py`: `state_size` 16, `conv_kernel` 4,
# `layer_norm_epsilon` 1e-5, `intermediate_size = expand * hidden_size`,
# `time_step_rank = ceil(hidden_size / 16)`). This lane has no implemented
# `configuration_mamba.mojo`; the values live once, in the fixture, and are
# read from there rather than copied, because a config constant with two
# homes is a config constant that drifts.
from mamba.checks.mamba_fixture import (
    D_CONV,
    D_STATE,
    MambaDims,
    MambaWeights,
    RMS_EPS,
)
# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN=1 (NN34 affine_prefix: profile/state/branches in this file; LOSER avg 2.30x mamba1-forward) deleted 2026-10-11 by 291629888; code recoverable at 291629888^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN_1.patch
#: lane afn-mamba (2026-10-03): Apple FAST experiment switches. Every use
#: below is a `comptime if` whose other arm is main's spelling unchanged.
from mamba.impl.modules.afn_defines import (
    MAMBA_DEVICE_REFUSAL,
    IDN_MAMBA_ALLOC_NOWAIT,
    IDN_MAMBA_ARENA,
    IDN_MAMBA_CONV_CELL,
)
from mamba.impl.modules.afn_arena import MambaArena
from mamba.checks.mamba_rms_fold import (
    IDN_MAMBA_RMS_TREE,
    MAMBA_RMS_LANES,
    mamba_rms_tree,
)
from mamba.impl.modules.afn_refusal import AfnRefusalBatch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE (with _SPLITK and AFN_EPI_ALL: neural MERGED-UNMEASURED FAST+Apple matrix-unit
# in_proj/out_proj route; AFN_MAMBA_PROJ_ROUTE folded False) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 21b1e860c2.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE, MOJOLEARN_AFN_MAMBA_PROJ_SPLITK, MOJOLEARN_AFN_EPI_ALL (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural with mamba/impl/modules/afn_proj_gemm.mojo; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch
from mamba.impl.ops.selective_scan_interface import (
    selective_scan_fn,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL,
    identical_mul,
    ftz,
    identical_div,
    identical_exp,
    identical_log1p,
    identical_mul_add,
    identical_rsqrt,
    identical_silu,
    identical_softplus,
)


# ===========================================================================
# THE SABOTAGE ARMS (rung 4: a clause nobody can falsify is not a clause)
#
# Each one is a named, compile-time alternative spelling of ONE seam decision
# in contract section 4, reachable by a plausible implementer. OFF in every
# build that does not name them:
#
#     tools/with_identical_mode.sh pixi run mojo run \
#         -D MOJOLEARN_MAMBA_SABOTAGE_S14_THRESHOLD_10=1 \
#         -I . mamba/checks/mamba_check.mojo
#
# The names are disjoint from `selective_scan_interface.mojo`'s five
# (S5, S8, S9, S10, S11), so one driver can arm any of the twelve.
#
# THE TWELFTH IS NOT THIS LANE'S. `SAB_BATCHINV_NORM_CHUNK_FROM_M`
# below belongs to `checks/batch_invariance_check.mojo` and is not in
# contract section 8's clause (f) list; it lives here because it has to
# be inside the RMSNorm kernel, and it carries the `BATCHINV` prefix
# rather than an `S` number so that a reader can tell at a glance which
# gate owns it. This comment said ELEVEN until it was added.
# ===========================================================================

comptime SAB_S14_THRESHOLD_10 = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_S14_THRESHOLD_10"
]()
"""S14: move the softplus guard from `x <= 20` to `x <= 10`. Contract
section 4's softplus note is the thing to read before believing a gate that
passes this: in FP32 the boundary at 20 cannot itself move a bit, so a
fixture that only straddles 20 passes this arm VACUOUSLY. The distinguishing
range is delta in about [8, 14]."""

comptime SAB_S13_BIAS_LAST = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_S13_BIAS_LAST"
]()
"""S13: sum the four taps from `+0.0` and add the bias AFTER, which is
`Mamba.step`'s spelling (mamba_simple.py:218-220) and NOT the profile's.
DEVIATION 721 is the clause this falsifies, and contract section 5's gate D
(decode == prefill) is what it would break."""

comptime SAB_S13_TAPS_REVERSED = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_S13_TAPS_REVERSED"
]()
"""S13: walk the taps k = 3..0 (newest first) instead of ascending oldest
first. The window and the weight index move together, so the answer stays a
convolution of the same four numbers -- only the fold order changes."""

comptime SAB_S1_FOLD_DESCENDING = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_S1_FOLD_DESCENDING"
]()
"""S1: fold the sum of squares descending instead of ascending. `mean(-1)`
has no documented fold order, so the order is a PROFILE decision and this is
the arm that falsifies it."""

comptime SAB_S12_MUL_SIGMOID = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_S12_MUL_SIGMOID"
]()
"""S12: spell silu as `z * sigmoid(z)` (two roundings) instead of the
reference's single quotient `z / (1 + exp(-z))` -- ATen's spelling, also
`selective_scan_fwd_kernel.cuh:298`, DEVIATION 744."""

comptime SAB_S17_OP_NUMBERING = is_defined[
    "MOJOLEARN_MAMBA_SABOTAGE_S17_OP_NUMBERING"
]()
"""S17: pass `bench/gemm_shapes.mojo`'s `OP_NT = 0` to `identical_gemm`,
which reads `gemm_oracle`'s numbering and sees `OP_NN`. Every buffer is still
exactly the right size, so nothing raises and every product is wrong. THE
TRAP, PLANTED."""

comptime SAB_BATCHINV_NORM_CHUNK_FROM_M = is_defined[
    "MOJOLEARN_BATCHINV_SABOTAGE_NORM_CHUNK_FROM_M"
]()
"""S1, BUT AIMED AT THE BATCH AXIS: split the sum of squares into chunks
whose SIZE IS DERIVED FROM `m = B * L` and fold the chunk partials.

**THIS IS THE ONE SABOTAGE THE LANE'S OWN CLAUSE (c) CANNOT SEE**, and that
is why it exists. It belongs to `checks/batch_invariance_check.mojo`, not to
this lane's contract section 8, and it is deliberately NOT one of the eleven
names that file's clause (f) knows.

WHAT IT DOES. The clean S1 is one serial ascending chain per row, so the
row's fold never leaves a thread's registers and no launch geometry can
reorder it. Under this arm the chain becomes `ceil(dm / chunk)` sub-chains
summed left to right, with

    chunk = batchinv_norm_chunk(dm, m) = max(1, dm // (1 + m // 64))

which is the exact defect `gemm/IDENTICAL_FP32_CONTRACT.md` section 6.1
forbids one layer down (`L = f(k, m)`), moved one layer up: a reduction
whose SPLIT is a function of the batch dimension. The row's arithmetic is
then a function of how many other tokens shared the launch.

WHY THE THRESHOLD IS 64 AND WHY THAT IS THE POINT. At `m < 64` the divisor
is 1, `chunk == dm`, there is ONE chunk, and the fold is the clean ascending
chain -- so this arm is BITWISE INERT at every shape this lane's gates run
by default (`mamba_check` at B=1, L=4 is m=4; its clause (c) tops out at
B=3, L=16, m=48). **A gate that only ever composes three sequences is blind
to it.** It bites at `m >= 64`, which is B=17 at L=4 and B=64 at L=8, and
those are the compositions `checks/batch_invariance_check.mojo` runs.

CONSEQUENCE FOR THE OTHER GATES, stated so nobody debugs it twice: this arm
IS in `BLOCK_ANY_SABOTAGE`, so `mamba/checks/mamba_check.mojo` armed with it
at its default shape will raise "IS ARMED AND MOVED NO BIT". That message is
correct -- the arm is inert at m=4 by construction -- and the answer is to
run the batch-invariance driver, or that gate at MOJOLEARN_MAMBA_CHECK_B=64.
`transformer/checks/transformer_check.mojo` will raise from
`arm_expectation` by name, because this arm is not one of that contract's
thirteen. Both refusals are correct: a gate that does not own an arm should
refuse rather than score it.

THE ONE PLACE IT IS NOT INERT AT m < 64: an all-zero row, where the clean
chain gives `+0.0` and the chunked one gives `ftz(+0.0 + (-0.0))` if a
partial reached `-0.0`. No hashed fixture has an all-zero row, and the
signed-zero corpus cases do (case 11), which is a reason not to arm this on
them rather than a second effect to rely on."""


def batchinv_norm_chunk(dm: Int, m: Int) -> Int:
    """The batch-derived chunk width of `SAB_BATCHINV_NORM_CHUNK_FROM_M`.

    A HOST-SIDE `def` so that both this file's RMSNorm kernel and
    `modeling_llama.mojo`'s read ONE spelling of the sabotage rather than two
    that can drift, and so a reader can compute the predicted chunk for a
    shape without reading a kernel. Pure integer arithmetic, no seam.
    """
    var divisor = 1 + m // 64
    var chunk = dm // divisor
    if chunk < 1:
        chunk = 1
    return chunk


def mamba_batchinv_sabotage_armed() -> Bool:
    """Whether THIS FILE compiled with the batch-invariance sabotage.

    `modeling_llama.mojo` declares its own `is_defined` for the same `-D`
    name, so there are two spellings of one string literal and a typo in
    either would silently arm only half the run.
    `checks/batch_invariance_check.mojo` compares this against the llama
    accessor and REFUSES a disagreement -- `[[verify-reach-not-output]]`
    applied to the sabotage's own wiring."""
    comptime if SAB_BATCHINV_NORM_CHUNK_FROM_M:
        return True
    return False


comptime BLOCK_ANY_SABOTAGE = (
    SAB_S14_THRESHOLD_10
    or SAB_S13_BIAS_LAST
    or SAB_S13_TAPS_REVERSED
    or SAB_S1_FOLD_DESCENDING
    or SAB_S12_MUL_SIGMOID
    or SAB_S17_OP_NUMBERING
    or SAB_BATCHINV_NORM_CHUNK_FROM_M
)


# TOMBSTONE: MOJOLEARN_IDN_MAMBA1_ELEMENTWISE_FUSED (DELETE-slower: grid g50ebe26a5 mamba1-forward gaussian NV L40S 5.563 ->
# 12.860 ms, AMD MI325X 9.934 -> 9.922 ms, avg 1.52x) deleted 2026-10-11 by lane/grid-act-16; code recoverable at b056f35e0.
# Only the IDENTICAL arm (NI46) is gone: the fused kernels stay for the Apple FAST AFN_MAMBA1_FUSE_IN route.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA1_ELEMENTWISE_FUSED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_AFN_MAMBA1_FUSE_IN (neural MERGED-UNMEASURED FAST+Apple arm: the fused conv/split launches) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 3ae6bf9245.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA1_FUSE_IN.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA1_FUSE_IN (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural with mamba/impl/modeling/afn_mamba1_fused.mojo and MAMBA1_ELEMENTWISE_FUSED; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch


def mamba_block_sabotage_name() -> String:
    """The armed sabotage, for a driver that must refuse to certify a
    sabotaged build -- and, more importantly, must refuse to report a
    sabotaged build as CLEAN when the `-D` was misspelled and silently
    ignored (`tools/gemm_ladder.sh:71`'s scar)."""
    comptime if SAB_S14_THRESHOLD_10:
        return String("S14_THRESHOLD_10")
    comptime if SAB_S13_BIAS_LAST:
        return String("S13_BIAS_LAST")
    comptime if SAB_S13_TAPS_REVERSED:
        return String("S13_TAPS_REVERSED")
    comptime if SAB_S1_FOLD_DESCENDING:
        return String("S1_FOLD_DESCENDING")
    comptime if SAB_S12_MUL_SIGMOID:
        return String("S12_MUL_SIGMOID")
    comptime if SAB_S17_OP_NUMBERING:
        return String("S17_OP_NUMBERING")
    comptime if SAB_BATCHINV_NORM_CHUNK_FROM_M:
        return String("BATCHINV_NORM_CHUNK_FROM_M")
    return String("none")


# ===========================================================================
# LAUNCH GEOMETRY. An EXECUTION plan quantity (DEVIATION 725): it decides
# which thread owns a cell and nothing else. No kernel below reads
# `block_dim` or `block_idx` in any expression that reaches a fold boundary,
# a tap index or an accumulator seed.
# ===========================================================================

comptime MAMBA_TPB = 128


def _grid(n: Int) -> Int:
    var g = (n + MAMBA_TPB - 1) // MAMBA_TPB
    if g < 1:
        return 1
    return g


# ===========================================================================
# DEVICE-SIDE PARAMETERS, STATE AND STAGES
# ===========================================================================


def mamba_upload(
    ctx: DeviceContext, values: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    """One host list onto the device, contiguous, in index order."""
    var n = len(values)
    var n_buf = n
    if n_buf < 1:
        n_buf = 1
    var dev = mamba_device_alloc(ctx, n_buf)
    if n > 0:
        # Borrowed list storage stays live until this synchronous call returns.
        # DeviceContext supports ordinary host pointers; pinned staging adds
        # an allocation, a host copy and a second wait to every tiny transfer.
        mamba_copy_in(ctx, dev, values.unsafe_ptr(), n)
        ctx.synchronize()
        return dev^
    var host = ctx.enqueue_create_host_buffer[DType.float32](n_buf)
    ctx.synchronize()
    for i in range(n):
        host.unsafe_ptr().unsafe_store(i, values[i])
    for i in range(n, n_buf):
        host.unsafe_ptr().unsafe_store(i, Float32(0.0))
    mamba_copy_in(ctx, dev, host.unsafe_ptr(), n_buf)
    ctx.synchronize()
    _ = host^
    return dev^


def mamba_download(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    """The first `n` elements of a device buffer, as a host list. The gates
    read stages with this, and DEVIATION 729's refusal reads inputs with it."""
    var out = List[Float32](length=n, fill=Float32(0.0))
    if n == 0:
        return out^
    if n == len(buf):
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=buf)
        ctx.synchronize()
    else:
        var view = buf.create_sub_buffer[DType.float32](0, n)
        ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=view)
        ctx.synchronize()
        _ = view^
    # Keep the output owner alive through completion of the asynchronous copy.
    return out^


def mamba_zeros[wait: Bool = True](
    ctx: DeviceContext, n: Int
) raises -> DeviceBuffer[DType.float32]:
    var n_buf = n
    if n_buf < 1:
        n_buf = 1
    var dev = mamba_device_alloc(ctx, n_buf)
    comptime if MAMBA_GUARD > 0:
        var body = dev.create_sub_buffer[DType.float32](0, n_buf)
        body.enqueue_fill(Float32(0.0))
    else:
        dev.enqueue_fill(Float32(0.0))
    # The guarded sub-buffer is local; keep its existing completion fence.
    comptime if (wait and not IDN_MAMBA_ALLOC_NOWAIT) or MAMBA_GUARD > 0:
        step_count_sync()
        ctx.synchronize()
    return dev^


# DEVIATION 2712 (2026-09-14). The Mamba-2 backward allocated sixty device
# buffers with `enqueue_create_buffer` and no fill. CUDA and HIP handed those
# back holding zeros in every run so far; Metal, in a warm process whose
# allocation history had touched the same pages, handed back a quiet NaN,
# and the identity lane's step and every backward gradient read NaN in one
# Apple M4 column of the 120-lane record while three other vendors and every
# other record carried the canonical hash. A buffer a kernel reads before
# any kernel wrote it is a wrong answer that depends on the box; the fix is
# that no Mamba device buffer is ever handed out unfilled.
#
# Two fills, one meaning each:
#   mamba_zeros    the ZERO is the value: accumulators, partial writes that
#                  a later kernel sums in full. Zero always.
#   mamba_scratch  every element is WRITTEN before it is read, by contract.
#                  Zero in production. Under `-D MOJOLEARN_MAMBA_POISON=1`
#                  it is filled with the canonical quiet NaN 0x7fc00000, so
#                  a kernel that reads an element nobody wrote turns the
#                  lane's hash into a NaN hash instead of a box-dependent
#                  one: `pixi run check-mamba-poison` runs the Mamba lanes
#                  cold on the poison build and requires their canonical
#                  hashes. That gate is how the remaining reads are found.
# (d_c_yoff and d_dacs_yoff, whose constructor comment said the launcher
# writes only real T rows while the merge kernel sums the chunk extent, were
# given a zero fill first; the poison run with that fill removed carried the
# canonical hashes, so no unwritten row of theirs is read and they are
# scratch like the rest. The gate's sabotage 1 is the fix itself removed,
# `-D MOJOLEARN_MAMBA_2712_UNBOUNDED=1`, the unbounded X_d read.)
#
# THE GUARD BAND. A fill inside a buffer cannot see a read PAST it, and the
# step's read (the l = 1 resumption, whose every input is zeroed or
# uploaded) and DEVIATION 2713 (the MI325X faulting at the first forward
# launch) are reads past a buffer's end into adjacent memory. So under the
# poison define every Mamba allocation, zeros, scratch, partial and upload,
# carries MAMBA_GUARD extra elements holding the NaN after its logical
# length; the logical length is what every kernel and download is given,
# and a read past it turns the lane's hash into a NaN hash cold. The band's
# own sabotage is a planted read of the first band element in
# m2_assemble_xbc_kernel (-D MOJOLEARN_MAMBA_POISON_OVERREAD=1) that stores
# NaN only when it reads NaN: with the band the gate must fail, and with
# -D MOJOLEARN_MAMBA_POISON_NOBAND=1 it must pass, which is the proof that
# the band, not the fill, is what catches a read past the end.
comptime MAMBA_POISON = is_defined["MOJOLEARN_MAMBA_POISON"]()
comptime MAMBA_POISON_OVERREAD = is_defined["MOJOLEARN_MAMBA_POISON_OVERREAD"]()
comptime MAMBA_POISON_BITS = UInt32(0x7FC00000)
comptime MAMBA_GUARD = (
    0 if is_defined["MOJOLEARN_MAMBA_POISON_NOBAND"]() else 4096
) if MAMBA_POISON else 0


def mamba_device_alloc(
    ctx: DeviceContext, n_buf: Int
) raises -> DeviceBuffer[DType.float32]:
    """Every Mamba device allocation: `n_buf` (at least 1) logical elements
    plus the guard band. Under poison the whole buffer, band included, is
    filled with the canonical NaN before the caller writes its part."""
    var dev = ctx.enqueue_create_buffer[DType.float32](n_buf + MAMBA_GUARD)
    comptime if MAMBA_POISON:
        dev.enqueue_fill(bitcast[DType.float32](MAMBA_POISON_BITS))
    return dev^


def mamba_copy_in[
    origin: Origin
](
    ctx: DeviceContext,
    mut dev: DeviceBuffer[DType.float32],
    src: UnsafePointer[Float32, origin],
    n_buf: Int,
) raises:
    """`n_buf` host elements into the logical part of a banded buffer. A
    whole-buffer copy would read `MAMBA_GUARD` host elements past `src`."""
    comptime if MAMBA_GUARD > 0:
        var body = dev.create_sub_buffer[DType.float32](0, n_buf)
        ctx.enqueue_copy(dst_buf=body, src_ptr=src)
    else:
        ctx.enqueue_copy(dst_buf=dev, src_ptr=src)


def mamba_scratch(
    ctx: DeviceContext, n: Int
) raises -> DeviceBuffer[DType.float32]:
    var n_buf = n
    if n_buf < 1:
        n_buf = 1
    var dev = mamba_device_alloc(ctx, n_buf)
    comptime if not MAMBA_POISON:
        dev.enqueue_fill(Float32(0.0))
    comptime if not IDN_MAMBA_ALLOC_NOWAIT:
        ctx.synchronize()
    return dev^


struct MambaDeviceWeights(Movable):
    """One block's parameters on the device, in the reference shapes
    (`MambaWeights`'s table, which is `tools/oracle/mamba_gen_corpus.py`'s
    `shapes_for`, which is theirs). Row-major, contiguous, no padding.

    `use_bias` is False and `use_conv_bias` is True (the `MambaConfig`
    defaults), so `in_proj`, `x_proj` and `out_proj` carry NO bias and only
    `conv1d` and `dt_proj` do.
    """

    var dims: MambaDims
    #: DEVIATION 1886. Have the ten weight names been refused yet?
    var weights_checked: Bool
    var norm_w: DeviceBuffer[DType.float32]  # [d_model]
    var w_in: DeviceBuffer[DType.float32]  # [2*d_inner, d_model]
    var conv_w: DeviceBuffer[DType.float32]  # [d_inner, D_CONV]
    var conv_b: DeviceBuffer[DType.float32]  # [d_inner]
    var w_x: DeviceBuffer[DType.float32]  # [dt_rank+2*D_STATE, d_inner]
    var w_dt: DeviceBuffer[DType.float32]  # [d_inner, dt_rank]
    var b_dt: DeviceBuffer[DType.float32]  # [d_inner]
    var a_log: DeviceBuffer[DType.float32]  # [d_inner, D_STATE]
    var d_skip: DeviceBuffer[DType.float32]  # [d_inner]
    var w_out: DeviceBuffer[DType.float32]  # [d_model, d_inner]

    def __init__(out self, ctx: DeviceContext, w: MambaWeights) raises:
        # DEVIATION 1886. False until the first block call has walked the ten
        # WEIGHT names; see `mamba_refuse_bad_inputs`. It is NOT set here,
        # and that is deliberate -- see the long comment there.
        self.weights_checked = False
        self.dims = w.dims.copy()
        self.norm_w = mamba_upload(ctx, w.norm_w)
        self.w_in = mamba_upload(ctx, w.w_in)
        self.conv_w = mamba_upload(ctx, w.conv_w)
        self.conv_b = mamba_upload(ctx, w.conv_b)
        self.w_x = mamba_upload(ctx, w.w_x)
        self.w_dt = mamba_upload(ctx, w.w_dt)
        self.b_dt = mamba_upload(ctx, w.b_dt)
        self.a_log = mamba_upload(ctx, w.a_log)
        self.d_skip = mamba_upload(ctx, w.d_skip)
        self.w_out = mamba_upload(ctx, w.w_out)

    def __init__(
        out self, ctx: DeviceContext, dims: MambaDims, mut arena: MambaArena
    ) raises:
        """lane afn-mamba (the arena, IDN_MAMBA_ARENA): the ten weights as views
        of the caller's arena, in `_m1_weight_sizes` order; the caller copies
        the values in (no upload wait per weight)."""
        self.weights_checked = False
        self.dims = dims.copy()
        var s = _m1_weight_sizes(dims)
        self.norm_w = arena.take(ctx, s[0])
        self.w_in = arena.take(ctx, s[1])
        self.conv_w = arena.take(ctx, s[2])
        self.conv_b = arena.take(ctx, s[3])
        self.w_x = arena.take(ctx, s[4])
        self.w_dt = arena.take(ctx, s[5])
        self.b_dt = arena.take(ctx, s[6])
        self.a_log = arena.take(ctx, s[7])
        self.d_skip = arena.take(ctx, s[8])
        self.w_out = arena.take(ctx, s[9])


def _m1_weight_sizes(dims: MambaDims) -> List[Int]:
    """Logical lengths of `MambaDeviceWeights`' fields, in field order."""
    var dm = dims.d_model
    var di = dims.d_inner
    var r = dims.dt_rank
    var xr = dims.x_proj_rows()
    var s: List[Int] = [
        dm, 2 * di * dm, di * D_CONV, di, xr * di, di * r, di, di * D_STATE, di, dm * di,
    ]
    return s^


def _m1_state_sizes(b: Int, dims: MambaDims) -> List[Int]:
    """Logical lengths of `MambaDeviceState`'s fields, in field order."""
    var di = dims.d_inner
    var s: List[Int] = [b * di * D_CONV, b * di * D_STATE]
    return s^


def _m1_stage_sizes(b: Int, l: Int, dims: MambaDims) -> List[Int]:
    """Logical lengths of `MambaDeviceStages`' fields, in field order."""
    var m = b * l
    var dm = dims.d_model
    var di = dims.d_inner
    var r = dims.dt_rank
    var xr = dims.x_proj_rows()
    var s: List[Int] = [
        m, m * dm, m * 2 * di, di * D_STATE, m * di, m * di, b * di * D_CONV,
        m * xr, m * di, m * di, m * di, b * di * D_STATE, m * di, m * di,
        m * dm, m * dm, m * r, m * D_STATE, m * D_STATE,
    ]
    return s^


def mamba1_arena_floats(b: Int, l: Int, dims: MambaDims) -> Int:
    """The arena one Mamba-1 block call needs: weights, state, stages and
    the input x (lane afn-mamba, MOJOLEARN_AFN_MAMBA_ARENA)."""
    var t = MambaArena.total(_m1_weight_sizes(dims), MAMBA_GUARD)
    t += MambaArena.total(_m1_state_sizes(b, dims), MAMBA_GUARD)
    t += MambaArena.total(_m1_stage_sizes(b, l, dims), MAMBA_GUARD)
    t += MambaArena.slot(b * l * dims.d_model, MAMBA_GUARD)
    return t


def _m1_stage_sync(ctx: DeviceContext, trace: IdentityTrace) raises:
    """Main's per-stage wait; under IDN_MAMBA_ARENA only a traced
    run keeps it: production launches share one in-order
    queue and the binding waits once at its end."""
    comptime if IDN_MAMBA_ARENA:
        if trace.enabled:
            ctx.synchronize()
    else:
        ctx.synchronize()


def _m1_final_sync(ctx: DeviceContext, trace: IdentityTrace) raises:
    """The block forward's LAST stage wait. lane fam-lm: under
    IDN_MAMBA_ARENA (IDENTICAL) the per-stage waits above are traced-only,
    but this one stays unconditional, so every caller that is not the arena
    binding (sessions, gates) still gets a forward that has completed when
    it returns, as main's did."""
    comptime if IDN_MAMBA_ARENA:
        ctx.synchronize()
    else:
        _m1_stage_sync(ctx, trace)


struct MambaDeviceState(Movable):
    """The recurrent state between calls (contract section 5): the conv
    WINDOW `[B, d_inner, D_CONV]` (the last `d_conv` conv INPUTS, oldest
    first -- `mamba_simple.py:216-217`'s `conv_state` after the roll) and the
    SSM state `h` `[B, d_inner, D_STATE]` (`selective_scan_ref:160`'s `x`).

    Zeros before the first token, which is `allocate_inference_cache`
    (`mamba_simple.py:258-266`). On prefill the zero window IS the
    `padding = d_conv - 1` of `F.conv1d`, which is why ONE spelling serves
    both paths and gate D (decode == prefill) is structural.
    """

    var b: Int
    var d_inner: Int
    var conv_win: DeviceBuffer[DType.float32]
    var h: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, b: Int, dims: MambaDims) raises:
        self.b = b
        self.d_inner = dims.d_inner
        self.conv_win = mamba_zeros(ctx, b * dims.d_inner * D_CONV)
        self.h = mamba_zeros(ctx, b * dims.d_inner * D_STATE)

    def __init__(
        out self, ctx: DeviceContext, b: Int, dims: MambaDims, mut arena: MambaArena
    ) raises:
        """lane afn-mamba (the arena, IDN_MAMBA_ARENA): zero views of the
        caller's arena (its one fill is the zeros)."""
        self.b = b
        self.d_inner = dims.d_inner
        var s = _m1_state_sizes(b, dims)
        self.conv_win = arena.take(ctx, s[0])
        self.h = arena.take(ctx, s[1])


struct MambaDeviceStages(Movable):
    """Every recorded stage of one block call, contract section 7, in card
    order and in TOKEN-MAJOR layouts (`M = B * L` rows). The corpus's
    channel-major `[B, d_inner, L]` view of the same values is the corpus
    gate's reindexing, not a second computation.

    Three fields carry no tag of their own: `dt_low`, `b_mat` and `c_mat` are
    `torch.split`'s three views MATERIALIZED (DEVIATION 728). `scan_h` is a
    post-call snapshot of the state; the STAGE `scan.h` is recorded by
    `selective_scan_fn` off `MambaDeviceState.h`, and this copy exists only so
    a gate can read the card after the state moves on to the next token.
    """

    var b: Int
    var l: Int
    var dims: MambaDims
    var norm_sumsq: DeviceBuffer[DType.float32]  # [M]
    var norm_out: DeviceBuffer[DType.float32]  # [M, d_model]
    var in_proj: DeviceBuffer[DType.float32]  # [M, 2*d_inner]
    var a_out: DeviceBuffer[DType.float32]  # [d_inner, D_STATE]
    var conv_out: DeviceBuffer[DType.float32]  # [M, d_inner]
    var silu_out: DeviceBuffer[DType.float32]  # [M, d_inner]
    var conv_win: DeviceBuffer[DType.float32]  # [B, d_inner, D_CONV]
    var x_proj: DeviceBuffer[DType.float32]  # [M, dt_rank+2*D_STATE]
    var dt_proj: DeviceBuffer[DType.float32]  # [M, d_inner] (bias NOT added)
    var softplus_out: DeviceBuffer[DType.float32]  # [M, d_inner]
    var scan_y: DeviceBuffer[DType.float32]  # [M, d_inner] BEFORE D
    var scan_h: DeviceBuffer[DType.float32]  # [B, d_inner, D_STATE] snapshot
    var skip_out: DeviceBuffer[DType.float32]  # [M, d_inner]
    var gate_out: DeviceBuffer[DType.float32]  # [M, d_inner]
    var out_proj: DeviceBuffer[DType.float32]  # [M, d_model]
    var residual_out: DeviceBuffer[DType.float32]  # [M, d_model]
    var dt_low: DeviceBuffer[DType.float32]  # [M, dt_rank]   (split, no tag)
    var b_mat: DeviceBuffer[DType.float32]  # [M, D_STATE]    (split, no tag)
    var c_mat: DeviceBuffer[DType.float32]  # [M, D_STATE]    (split, no tag)

    def __init__(
        out self, ctx: DeviceContext, b: Int, l: Int, dims: MambaDims
    ) raises:
        self.b = b
        self.l = l
        self.dims = dims.copy()
        var m = b * l
        var dm = dims.d_model
        var di = dims.d_inner
        var r = dims.dt_rank
        var xr = dims.x_proj_rows()
        self.norm_sumsq = mamba_zeros[False](ctx, m)
        self.norm_out = mamba_zeros[False](ctx, m * dm)
        self.in_proj = mamba_zeros[False](ctx, m * 2 * di)
        self.a_out = mamba_zeros[False](ctx, di * D_STATE)
        self.conv_out = mamba_zeros[False](ctx, m * di)
        self.silu_out = mamba_zeros[False](ctx, m * di)
        self.conv_win = mamba_zeros[False](ctx, b * di * D_CONV)
        self.x_proj = mamba_zeros[False](ctx, m * xr)
        self.dt_proj = mamba_zeros[False](ctx, m * di)
        self.softplus_out = mamba_zeros[False](ctx, m * di)
        self.scan_y = mamba_zeros[False](ctx, m * di)
        self.scan_h = mamba_zeros[False](ctx, b * di * D_STATE)
        self.skip_out = mamba_zeros[False](ctx, m * di)
        self.gate_out = mamba_zeros[False](ctx, m * di)
        self.out_proj = mamba_zeros[False](ctx, m * dm)
        self.residual_out = mamba_zeros[False](ctx, m * dm)
        self.dt_low = mamba_zeros[False](ctx, m * r)
        self.b_mat = mamba_zeros[False](ctx, m * D_STATE)
        self.c_mat = mamba_zeros[False](ctx, m * D_STATE)

        # Owned fields remain live until all fills finish. One production
        # fence replaces 19 waits; guard-band builds keep their local fences.
        step_count_sync()
        ctx.synchronize()

    # TOMBSTONE: MambaDeviceStages.rezero (no fill left: its one refill, out_proj, existed only for the
    # MOJOLEARN_AFN_MAMBA_PROJ_ROUTE out_proj+residual launch, deleted 2026-12-03 by lane/purge-neural; every route
    # writes every stage whole, so a held set is reused as it stands; code recoverable at c5085ac112).

    def __init__(
        out self,
        ctx: DeviceContext,
        b: Int,
        l: Int,
        dims: MambaDims,
        mut arena: MambaArena,
    ) raises:
        """lane afn-mamba (the arena, IDN_MAMBA_ARENA): the nineteen stages as
        zero views of the caller's arena, `_m1_stage_sizes` order, no
        allocation and no wait per stage."""
        self.b = b
        self.l = l
        self.dims = dims.copy()
        var s = _m1_stage_sizes(b, l, dims)
        self.norm_sumsq = arena.take(ctx, s[0])
        self.norm_out = arena.take(ctx, s[1])
        self.in_proj = arena.take(ctx, s[2])
        self.a_out = arena.take(ctx, s[3])
        self.conv_out = arena.take(ctx, s[4])
        self.silu_out = arena.take(ctx, s[5])
        self.conv_win = arena.take(ctx, s[6])
        self.x_proj = arena.take(ctx, s[7])
        self.dt_proj = arena.take(ctx, s[8])
        self.softplus_out = arena.take(ctx, s[9])
        self.scan_y = arena.take(ctx, s[10])
        self.scan_h = arena.take(ctx, s[11])
        self.skip_out = arena.take(ctx, s[12])
        self.gate_out = arena.take(ctx, s[13])
        self.out_proj = arena.take(ctx, s[14])
        self.residual_out = arena.take(ctx, s[15])
        self.dt_low = arena.take(ctx, s[16])
        self.b_mat = arena.take(ctx, s[17])
        self.c_mat = arena.take(ctx, s[18])


# ===========================================================================
# `MambaRMSNorm.forward` (:495-499). Seams S1-S4.
#
#     variance = hidden_states.pow(2).mean(-1, keepdim=True)          :497
#     hidden_states = hidden_states * torch.rsqrt(variance + eps)     :498
#     return self.weight * hidden_states                              :499
#
# eps is `config.layer_norm_epsilon`, 1e-5, bits 0x3727C5AC -- contract
# section 3.
# ===========================================================================


def mamba_rms_norm_kernel(
    sumsq: MutPointer[Float32, MutAnyOrigin],
    out_buf: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    dm_in: Int32,
):
    mamba_rms_norm_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), sumsq, out_buf, x, weight, m_in, dm_in)


@always_inline
def mamba_rms_norm_kernel_cell(gid_: Int,
    sumsq: MutPointer[Float32, MutAnyOrigin],
    out_buf: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    dm_in: Int32,
):
    """One thread per TOKEN ROW. Contract S1: "serial ascending j from +0.0,
    one fold per row, no block fold" -- so the row's fold never leaves this
    thread's registers and no launch geometry can reorder it."""
    var m = Int(m_in)
    var dm = Int(dm_in)
    var t = gid_
    if t >= m:
        return

    # S1, FUSED: `acc = ftz(fma(x_j, x_j, acc))`, ascending from +0.0. The
    # +0.0 seed is contract section 6's clause -- an all-zero row sums to
    # +0.0 on every vendor because IEEE says (+0) + (-0) = +0.
    var acc = Float32(0.0)
    comptime if SAB_S1_FOLD_DESCENDING:
        for jj in range(dm):
            var jd = dm - 1 - jj
            acc = rms_sq_step(ftz(x.unsafe_load(t * dm + jd)), acc)
    else:
        for j in range(dm):
            acc = rms_sq_step(ftz(x.unsafe_load(t * dm + j)), acc)

    comptime if SAB_BATCHINV_NORM_CHUNK_FROM_M:
        # SABOTAGE, and it is ADDITIVE rather than a third branch of the
        # `if` above on purpose: it overwrites `acc` and leaves the two
        # profile spellings above untouched, so reading this file for what
        # S1 IS still means reading one if/else.
        #
        # `m` is `B * L`. A chunk width derived from it makes the row's
        # summation order a function of how many other tokens were in the
        # launch, which is gemm contract 6.1's forbidden `L = f(k, m)` one
        # layer up. Inert at m < 64 (chunk == dm, one chunk, the clean
        # ascending chain) -- see the arm's docstring for why that is the
        # point and not a weakness.
        var chunk = batchinv_norm_chunk(dm, m)
        var acc_b = Float32(0.0)
        var j0 = 0
        while j0 < dm:
            var j1 = j0 + chunk
            if j1 > dm:
                j1 = dm
            var part = Float32(0.0)
            for j in range(j0, j1):
                var xb = ftz(x.unsafe_load(t * dm + j))
                part = ftz(identical_mul_add(xb, xb, part))
            acc_b = ftz(acc_b + part)
            j0 = j1
        acc = acc_b

    sumsq.unsafe_store(t, acc)

    # S2: the mean through `identical_div` (row 49) and the reciprocal square
    # root through `identical_rsqrt`, which is the reference's `1 / sqrt`
    # (DEVIATION 741) and NEVER the hardware rsqrt intrinsic (DEVIATION 746
    # RECORDED Metal's intrinsic as correctly rounded where the reference's
    # spelling is not -- being righter than the reference is not the goal).
    var rstd = rms_rstd(acc, dm, RMS_EPS)  # RMSNorm's one body (core/rms_norm_body.mojo)

    # S3 and S4, both PRODUCT: `hidden * rstd` then `weight * hidden`, each
    # its own rounding, neither contractible into a neighboring add.
    for j in range(dm):
        out_buf.unsafe_store(t * dm + j, rms_scale(x.unsafe_load(t * dm + j), rstd, weight.unsafe_load(j)))


def mamba_rms_lane_kernel(
    part: MutPointer[Float32, MutAnyOrigin],  # [M, MAMBA_RMS_LANES]
    x: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    dm_in: Int32,
):
    mamba_rms_lane_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), part, x, m_in, dm_in)


@always_inline
def mamba_rms_lane_kernel_cell(gid_: Int,
    part: MutPointer[Float32, MutAnyOrigin],  # [M, MAMBA_RMS_LANES]
    x: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    dm_in: Int32,
):
    """IDN_MAMBA_RMS_TREE (roadmap B11), S1 part 1: one thread per (row,
    lane), lane k's chain over j = k, k + 32, ... ascending from +0.0
    (mamba/checks/mamba_rms_fold.mojo states the fold)."""
    var m = Int(m_in)
    var dm = Int(dm_in)
    var cell = gid_
    if cell >= m * MAMBA_RMS_LANES:
        return
    var t = cell // MAMBA_RMS_LANES
    var lane = cell - t * MAMBA_RMS_LANES
    var acc = Float32(0.0)
    var j = lane
    while j < dm:
        acc = rms_sq_step(ftz(x.unsafe_load(t * dm + j)), acc)
        j += MAMBA_RMS_LANES
    part.unsafe_store(cell, acc)


def mamba_rms_tree_kernel(
    sumsq: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],  # [M, MAMBA_RMS_LANES]
    m_in: Int32,
):
    mamba_rms_tree_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), sumsq, part, m_in)


@always_inline
def mamba_rms_tree_kernel_cell(gid_: Int,
    sumsq: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],  # [M, MAMBA_RMS_LANES]
    m_in: Int32,
):
    """S1 part 2: one thread per row, the fixed pairwise tree over its lane
    partials in lane order."""
    var m = Int(m_in)
    var t = gid_
    if t >= m:
        return
    var v = SIMD[DType.float32, MAMBA_RMS_LANES](0.0)
    comptime for lane in range(MAMBA_RMS_LANES):
        v[lane] = part.unsafe_load(t * MAMBA_RMS_LANES + lane)
    sumsq.unsafe_store(t, mamba_rms_tree(v))


def mamba_rms_out_kernel(
    out_buf: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    sumsq: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    dm_in: Int32,
):
    mamba_rms_out_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), out_buf, x, weight, sumsq, m_in, dm_in)


@always_inline
def mamba_rms_out_kernel_cell(gid_: Int,
    out_buf: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    weight: MutPointer[Float32, MutAnyOrigin],
    sumsq: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    dm_in: Int32,
):
    """S2-S4 per element (`mamba_rms_norm_kernel`'s output loop, same
    arithmetic per cell): rstd from the row's recorded sumsq."""
    var m = Int(m_in)
    var dm = Int(dm_in)
    var cell = gid_
    if cell >= m * dm:
        return
    var t = cell // dm
    var j = cell - t * dm
    var rstd = rms_rstd(sumsq.unsafe_load(t), dm, RMS_EPS)
    out_buf.unsafe_store(cell, rms_scale(x.unsafe_load(cell), rstd, weight.unsafe_load(j)))


def mamba_rms_norm(
    ctx: DeviceContext,
    mut sumsq: DeviceBuffer[DType.float32],
    mut out_buf: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    m: Int,
    d_model: Int,
) raises:
    """`MambaRMSNorm.forward(hidden_states)` (:495-499) over `M = B * L`
    token rows. ASYNCHRONOUS: the caller synchronizes."""
    comptime if IDN_MAMBA_RMS_TREE:
        # B11: lanes, tree, then the per-element output. The lane partials
        # sit in `out_buf` (M * d_model >= M * 32 cells) until S2-S4
        # overwrites it; a narrower row takes its own scratch.
        if d_model >= MAMBA_RMS_LANES:
            var pp = out_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            _mamba_rms_tree_launches(ctx, sumsq, pp, out_buf, x, weight, m, d_model)
        else:
            var part = mamba_scratch(ctx, m * MAMBA_RMS_LANES)
            var pp = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            _mamba_rms_tree_launches(ctx, sumsq, pp, out_buf, x, weight, m, d_model)
            # the scratch must outlive its two readers (a d_model below 32
            # never occurs in a shipped config; the wait is this arm's only).
            ctx.synchronize()
            _ = part^
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l1_a0 = sumsq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l1_a1 = out_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l1_a2 = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l1_a3 = weight.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l1_a4 = Int32(m)
            var _l1_a5 = Int32(d_model)
            def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5}:
                mamba_rms_norm_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5)
            host_launch(_launch_1, launch_count((_grid(m), 1, 1), (MAMBA_TPB, 1, 1)), 12 * d_model)  # (lane w944a: these launches stated 0; one index's scalar operations from its cell's loops)
        else:
            ctx.enqueue_function[mamba_rms_norm_kernel](
                sumsq.unsafe_ptr(),
                out_buf.unsafe_ptr(),
                x.unsafe_ptr(),
                weight.unsafe_ptr(),
                Int32(m),
                Int32(d_model),
                grid_dim=(_grid(m), 1, 1),
                block_dim=(MAMBA_TPB, 1, 1),
            )


def _mamba_rms_tree_launches(
    ctx: DeviceContext,
    mut sumsq: DeviceBuffer[DType.float32],
    part: MutPointer[Float32, MutAnyOrigin],
    mut out_buf: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut weight: DeviceBuffer[DType.float32],
    m: Int,
    d_model: Int,
) raises:
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l2_a0 = part
        var _l2_a1 = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l2_a2 = Int32(m)
        var _l2_a3 = Int32(d_model)
        def _launch_2(gid_: Int) {imm _l2_a0, imm _l2_a1, imm _l2_a2, imm _l2_a3}:
            mamba_rms_lane_kernel_cell(gid_, _l2_a0, _l2_a1, _l2_a2, _l2_a3)
        host_launch(_launch_2, launch_count((_grid(m * MAMBA_RMS_LANES), 1, 1), (MAMBA_TPB, 1, 1)), 4 * (d_model // MAMBA_RMS_LANES + 1))
    else:
        ctx.enqueue_function[mamba_rms_lane_kernel](
            part,
            x.unsafe_ptr(),
            Int32(m),
            Int32(d_model),
            grid_dim=(_grid(m * MAMBA_RMS_LANES), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l3_a0 = sumsq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l3_a1 = part
        var _l3_a2 = Int32(m)
        def _launch_3(gid_: Int) {imm _l3_a0, imm _l3_a1, imm _l3_a2}:
            mamba_rms_tree_kernel_cell(gid_, _l3_a0, _l3_a1, _l3_a2)
        host_launch(_launch_3, launch_count((_grid(m), 1, 1), (MAMBA_TPB, 1, 1)), 4 * MAMBA_RMS_LANES + 16)
    else:
        ctx.enqueue_function[mamba_rms_tree_kernel](
            sumsq.unsafe_ptr(),
            part,
            Int32(m),
            grid_dim=(_grid(m), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l4_a0 = out_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a1 = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a2 = weight.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a3 = sumsq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l4_a4 = Int32(m)
        var _l4_a5 = Int32(d_model)
        def _launch_4(gid_: Int) {imm _l4_a0, imm _l4_a1, imm _l4_a2, imm _l4_a3, imm _l4_a4, imm _l4_a5}:
            mamba_rms_out_kernel_cell(gid_, _l4_a0, _l4_a1, _l4_a2, _l4_a3, _l4_a4, _l4_a5)
        host_launch(_launch_4, launch_count((_grid(m * d_model), 1, 1), (MAMBA_TPB, 1, 1)), 16)
    else:
        ctx.enqueue_function[mamba_rms_out_kernel](
            out_buf.unsafe_ptr(),
            x.unsafe_ptr(),
            weight.unsafe_ptr(),
            sumsq.unsafe_ptr(),
            Int32(m),
            Int32(d_model),
            grid_dim=(_grid(m * d_model), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )


# ===========================================================================
# `A = -torch.exp(self.A_log.float())` (MM:373). Seam S15.
# ===========================================================================


def mamba_a_from_a_log_kernel(
    a_out: MutPointer[Float32, MutAnyOrigin],
    a_log: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    mamba_a_from_a_log_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), a_out, a_log, n_in)


@always_inline
def mamba_a_from_a_log_kernel_cell(gid_: Int,
    a_out: MutPointer[Float32, MutAnyOrigin],
    a_log: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """S15: `-ftz(identical_exp(ftz(A_log)))`. The negation is EXACT (it
    flips one bit), so it is not a seam and needs no flush of its own."""
    var n = Int(n_in)
    var i = gid_
    if i >= n:
        return
    # S15 is the scan's one body (m1_a_from_a_log), shared with the generic op
    a_out.unsafe_store(i, m1_a_from_a_log(a_log.unsafe_load(i)))


# ===========================================================================
# `causal_conv1d_fn` (:81-100), the torch fallback, with `activation="silu"`.
#
#     padding = weight.shape[-1] - 1                                  :89
#     out = F.conv1d(x, weight.unsqueeze(1), bias, padding, groups)[:, :, :L]
#     out = ACT2FN[activation](out)                                   :98
#
# Seam S13, then `identical_silu`. ONE kernel, because the reference applies the
# activation INSIDE this function and its output is the scan's `u`.
#
# The spelling is the bias-SEEDED accumulator with taps k = 0..3 ascending
# (oldest first), which is MAX `causal_conv1d.mojo:190-205` and the CUDA
# `causal_conv1d` kernel; DEVIATION 721 records that `Mamba.step`'s
# "sum then + bias" order (mamba_simple.py:218-220) is NOT followed, because
# two spellings would make gate D false by construction.
# ===========================================================================


def causal_conv1d_fn_kernel(
    conv_out: MutPointer[Float32, MutAnyOrigin],
    silu_out: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    conv_w: MutPointer[Float32, MutAnyOrigin],
    conv_b: MutPointer[Float32, MutAnyOrigin],
    win: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
):
    causal_conv1d_fn_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), conv_out, silu_out, in_proj, conv_w, conv_b, win, b_in, l_in, di_in)


@always_inline
def causal_conv1d_fn_kernel_cell(gid_: Int,
    conv_out: MutPointer[Float32, MutAnyOrigin],
    silu_out: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    conv_w: MutPointer[Float32, MutAnyOrigin],
    conv_b: MutPointer[Float32, MutAnyOrigin],
    win: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
):
    """One thread per (batch, channel), walking `l` ascending. MAX's shape
    (`causal_conv1d.mojo:188`) and the CUDA kernel's.

    The conv's input is column `d` of the HIDDEN half of `in_proj.out`
    (`chunk(2, dim=1)`, MM:396 -- DEVIATION 730 reads it at column offset 0
    rather than copying it out). A position before the sequence reads the
    state WINDOW, which on prefill is zeros and IS `F.conv1d`'s `padding = 3`.
    """
    var b = Int(b_in)
    var l = Int(l_in)
    var di = Int(di_in)
    var cell = gid_
    if cell >= b * di:
        return
    var bb = cell // di
    var d = cell - bb * di

    for li in range(l):
        # S13, FUSED, BIAS-SEEDED.
        var acc = ftz(conv_b.unsafe_load(d))
        comptime if SAB_S13_BIAS_LAST:
            acc = Float32(0.0)
        for kk in range(D_CONV):
            var k = kk
            comptime if SAB_S13_TAPS_REVERSED:
                k = D_CONV - 1 - kk
            var p = li - (D_CONV - 1) + k
            var xv: Float32
            if p >= 0:
                xv = in_proj.unsafe_load((bb * l + p) * 2 * di + d)
            else:
                xv = win.unsafe_load((bb * di + d) * D_CONV + (D_CONV + p))
            acc = ftz(
                identical_mul_add(
                    ftz(conv_w.unsafe_load(d * D_CONV + k)), ftz(xv), acc
                )
            )
        comptime if SAB_S13_BIAS_LAST:
            acc = ftz(acc + ftz(conv_b.unsafe_load(d)))
        # `conv.out` and `silu.out` are token-major `[M, d_inner]`; this loop
        # runs (bb, d, li), so both stores are by index.
        conv_out.unsafe_store((bb * l + li) * di + d, acc)
        silu_out.unsafe_store((bb * l + li) * di + d, ftz(identical_silu(acc)))


# TOMBSTONE: MOJOLEARN_NN35_CONV_PAIR (unmeasured opt-in arm: two tokens per conv thread) deleted 2026-11-15 by lane/expdel2-27-neural (non-owner); code recoverable at d54d3d8b00.
# Restore: git apply experiments/removed/MOJOLEARN_NN35_CONV_PAIR.expdel2-27-neural.patch


def causal_conv1d_cell_kernel(
    conv_out: MutPointer[Float32, MutAnyOrigin],
    silu_out: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    conv_w: MutPointer[Float32, MutAnyOrigin],
    conv_b: MutPointer[Float32, MutAnyOrigin],
    win: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
):
    causal_conv1d_cell_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), conv_out, silu_out, in_proj, conv_w, conv_b, win, b_in, l_in, di_in)


@always_inline
def causal_conv1d_cell_kernel_cell(gid_: Int,
    conv_out: MutPointer[Float32, MutAnyOrigin],
    silu_out: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    conv_w: MutPointer[Float32, MutAnyOrigin],
    conv_b: MutPointer[Float32, MutAnyOrigin],
    win: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
):
    """IDN_MAMBA_CONV_CELL (roadmap B2): `causal_conv1d_fn_kernel`'s
    per-position body, one thread per (batch, position, channel) cell of the
    token-major [M, d_inner] output. The same bias-seeded taps, so the same
    bits."""
    var b = Int(b_in)
    var l = Int(l_in)
    var di = Int(di_in)
    var cell = gid_
    if cell >= b * l * di:
        return
    var row = cell // di
    var d = cell - row * di
    var bb = row // l
    var li = row - bb * l
    var acc = ftz(conv_b.unsafe_load(d))
    comptime if SAB_S13_BIAS_LAST:
        acc = Float32(0.0)
    for kk in range(D_CONV):
        var k = kk
        comptime if SAB_S13_TAPS_REVERSED:
            k = D_CONV - 1 - kk
        var p = li - (D_CONV - 1) + k
        var xv: Float32
        if p >= 0:
            xv = in_proj.unsafe_load((bb * l + p) * 2 * di + d)
        else:
            xv = win.unsafe_load((bb * di + d) * D_CONV + (D_CONV + p))
        acc = ftz(
            identical_mul_add(
                ftz(conv_w.unsafe_load(d * D_CONV + k)), ftz(xv), acc
            )
        )
    comptime if SAB_S13_BIAS_LAST:
        acc = ftz(acc + ftz(conv_b.unsafe_load(d)))
    conv_out.unsafe_store(cell, acc)
    silu_out.unsafe_store(cell, ftz(identical_silu(acc)))


def causal_conv1d_window_kernel(
    new_win: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    old_win: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
):
    causal_conv1d_window_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), new_win, in_proj, old_win, b_in, l_in, di_in)


@always_inline
def causal_conv1d_window_kernel_cell(gid_: Int,
    new_win: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    old_win: MutPointer[Float32, MutAnyOrigin],
    b_in: Int32,
    l_in: Int32,
    di_in: Int32,
):
    """The window AFTER the call: the last `D_CONV` conv INPUTS, oldest first
    (`mamba_simple.py:216-217`'s roll; `causal_conv1d.py`'s
    `conv_state.copy_(cat(conv_state, x)[:, :, -state_len:])`).

    COPIES, NOT A SEAM (contract section 4's last sentence). Written into a
    SECOND buffer -- DEVIATION 726: at `L < D_CONV` the slots a thread writes
    overlap the slots it still has to read.
    """
    var b = Int(b_in)
    var l = Int(l_in)
    var di = Int(di_in)
    var cell = gid_
    if cell >= b * di:
        return
    var bb = cell // di
    var d = cell - bb * di
    for j in range(D_CONV):
        var p = l - D_CONV + j
        var v: Float32
        if p >= 0:
            v = in_proj.unsafe_load((bb * l + p) * 2 * di + d)
        else:
            v = old_win.unsafe_load((bb * di + d) * D_CONV + (D_CONV + p))
        new_win.unsafe_store((bb * di + d) * D_CONV + j, v)


def causal_conv1d_fn(
    ctx: DeviceContext,
    mut conv_out: DeviceBuffer[DType.float32],
    mut silu_out: DeviceBuffer[DType.float32],
    mut new_win: DeviceBuffer[DType.float32],
    mut in_proj: DeviceBuffer[DType.float32],
    mut conv_w: DeviceBuffer[DType.float32],
    mut conv_b: DeviceBuffer[DType.float32],
    mut old_win: DeviceBuffer[DType.float32],
    b: Int,
    l: Int,
    d_inner: Int,
) raises:
    """`causal_conv1d_fn(hidden_states, weight, bias, activation="silu")`
    (:81-100) plus the cache's window update (`update_conv_state`, MM:415).
    ASYNCHRONOUS."""
    comptime if IDN_MAMBA_CONV_CELL:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l5_a0 = conv_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a1 = silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a2 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a3 = conv_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a4 = conv_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a5 = old_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l5_a6 = Int32(b)
            var _l5_a7 = Int32(l)
            var _l5_a8 = Int32(d_inner)
            def _launch_5(gid_: Int) {imm _l5_a0, imm _l5_a1, imm _l5_a2, imm _l5_a3, imm _l5_a4, imm _l5_a5, imm _l5_a6, imm _l5_a7, imm _l5_a8}:
                causal_conv1d_cell_kernel_cell(gid_, _l5_a0, _l5_a1, _l5_a2, _l5_a3, _l5_a4, _l5_a5, _l5_a6, _l5_a7, _l5_a8)
            host_launch(_launch_5, launch_count((_grid(b * l * d_inner), 1, 1), (MAMBA_TPB, 1, 1)), 4 * D_CONV + 48)
        else:
            ctx.enqueue_function[causal_conv1d_cell_kernel](
                conv_out.unsafe_ptr(),
                silu_out.unsafe_ptr(),
                in_proj.unsafe_ptr(),
                conv_w.unsafe_ptr(),
                conv_b.unsafe_ptr(),
                old_win.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(d_inner),
                grid_dim=(_grid(b * l * d_inner), 1, 1),
                block_dim=(MAMBA_TPB, 1, 1),
            )
    else:
        comptime if HOST_COLUMN:
            ctx.synchronize()
            var _l6_a0 = conv_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a1 = silu_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a2 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a3 = conv_w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a4 = conv_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a5 = old_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var _l6_a6 = Int32(b)
            var _l6_a7 = Int32(l)
            var _l6_a8 = Int32(d_inner)
            def _launch_6(gid_: Int) {imm _l6_a0, imm _l6_a1, imm _l6_a2, imm _l6_a3, imm _l6_a4, imm _l6_a5, imm _l6_a6, imm _l6_a7, imm _l6_a8}:
                causal_conv1d_fn_kernel_cell(gid_, _l6_a0, _l6_a1, _l6_a2, _l6_a3, _l6_a4, _l6_a5, _l6_a6, _l6_a7, _l6_a8)
            host_launch(_launch_6, launch_count((_grid(b * d_inner), 1, 1), (MAMBA_TPB, 1, 1)), l * (4 * D_CONV + 48))
        else:
            ctx.enqueue_function[causal_conv1d_fn_kernel](
                conv_out.unsafe_ptr(),
                silu_out.unsafe_ptr(),
                in_proj.unsafe_ptr(),
                conv_w.unsafe_ptr(),
                conv_b.unsafe_ptr(),
                old_win.unsafe_ptr(),
                Int32(b),
                Int32(l),
                Int32(d_inner),
                grid_dim=(_grid(b * d_inner), 1, 1),
                block_dim=(MAMBA_TPB, 1, 1),
            )
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l7_a0 = new_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a1 = in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a2 = old_win.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l7_a3 = Int32(b)
        var _l7_a4 = Int32(l)
        var _l7_a5 = Int32(d_inner)
        def _launch_7(gid_: Int) {imm _l7_a0, imm _l7_a1, imm _l7_a2, imm _l7_a3, imm _l7_a4, imm _l7_a5}:
            causal_conv1d_window_kernel_cell(gid_, _l7_a0, _l7_a1, _l7_a2, _l7_a3, _l7_a4, _l7_a5)
        host_launch(_launch_7, launch_count((_grid(b * d_inner), 1, 1), (MAMBA_TPB, 1, 1)), 4 * D_CONV)
    else:
        ctx.enqueue_function[causal_conv1d_window_kernel](
            new_win.unsafe_ptr(),
            in_proj.unsafe_ptr(),
            old_win.unsafe_ptr(),
            Int32(b),
            Int32(l),
            Int32(d_inner),
            grid_dim=(_grid(b * d_inner), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )


# ===========================================================================
# `torch.split(self.x_proj(hidden), [dt_rank, d_state, d_state], dim=-1)`
# (MM:437-441). DEVIATION 728: materialized, because gemm v1 takes only
# contiguous row-major operands. Copies, not seams.
# ===========================================================================


def split_x_proj_kernel(
    dt_low: MutPointer[Float32, MutAnyOrigin],
    b_mat: MutPointer[Float32, MutAnyOrigin],
    c_mat: MutPointer[Float32, MutAnyOrigin],
    x_proj: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    r_in: Int32,
    xr_in: Int32,
):
    split_x_proj_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), dt_low, b_mat, c_mat, x_proj, m_in, r_in, xr_in)


@always_inline
def split_x_proj_kernel_cell(gid_: Int,
    dt_low: MutPointer[Float32, MutAnyOrigin],
    b_mat: MutPointer[Float32, MutAnyOrigin],
    c_mat: MutPointer[Float32, MutAnyOrigin],
    x_proj: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    r_in: Int32,
    xr_in: Int32,
):
    var m = Int(m_in)
    var r = Int(r_in)
    var xr = Int(xr_in)
    var t = gid_
    if t >= m:
        return
    for j in range(r):
        dt_low.unsafe_store(t * r + j, x_proj.unsafe_load(t * xr + j))
    for n in range(D_STATE):
        b_mat.unsafe_store(t * D_STATE + n, x_proj.unsafe_load(t * xr + r + n))
        c_mat.unsafe_store(
            t * D_STATE + n, x_proj.unsafe_load(t * xr + r + D_STATE + n)
        )


# ===========================================================================
# `mamba_selective_scan`'s two steps that this file owns (:202-205 and :271),
# each a kernel -- DEVIATION 727.
# ===========================================================================


def softplus_delta_kernel(
    softplus_out: MutPointer[Float32, MutAnyOrigin],
    dt_proj: MutPointer[Float32, MutAnyOrigin],
    b_dt: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    di_in: Int32,
):
    softplus_delta_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), softplus_out, dt_proj, b_dt, m_in, di_in)


@always_inline
def softplus_delta_kernel_cell(gid_: Int,
    softplus_out: MutPointer[Float32, MutAnyOrigin],
    dt_proj: MutPointer[Float32, MutAnyOrigin],
    b_dt: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    di_in: Int32,
):
    """S14: `dt = dt + delta_bias` (:203) then `dt = F.softplus(dt)` (:205),
    which is `selective_scan_ref:145-148`.

    `dt_proj`'s bias is NOT in the matmul (MM:429 is
    `self.dt_proj.weight @ time_step`, the weight alone); it enters HERE.
    `identical_softplus` is `x <= 20 ? log1p(exp(x)) : x`, the guard verbatim
    from `selective_scan_fwd_kernel.cuh:160` and `F.softplus`'s threshold
    (DEVIATION 745).
    """
    var m = Int(m_in)
    var di = Int(di_in)
    var i = gid_
    if i >= m * di:
        return
    var d = i % di
    var biased = ftz(ftz(dt_proj.unsafe_load(i)) + ftz(b_dt.unsafe_load(d)))
    comptime if SAB_S14_THRESHOLD_10:
        # SABOTAGE: the guard at 10 instead of 20, otherwise the same two
        # portable transcendentals `identical_softplus` calls.
        if biased <= Float32(10.0):
            softplus_out.unsafe_store(
                i, ftz(identical_log1p(identical_exp(biased)))
            )
        else:
            softplus_out.unsafe_store(i, biased)
    else:
        softplus_out.unsafe_store(i, ftz(identical_softplus(biased)))


def z_gate_kernel(
    gate_out: MutPointer[Float32, MutAnyOrigin],
    skip_out: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    di_in: Int32,
):
    z_gate_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), gate_out, skip_out, in_proj, m_in, di_in)


@always_inline
def z_gate_kernel_cell(gid_: Int,
    gate_out: MutPointer[Float32, MutAnyOrigin],
    skip_out: MutPointer[Float32, MutAnyOrigin],
    in_proj: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32,
    di_in: Int32,
):
    """S12: `scan_output = scan_output * F.silu(z)` (:271), which is
    `selective_scan_ref:190-191`. `z` is the SECOND half of `in_proj.out`
    (`chunk(2, dim=1)`, MM:396), read at column offset `d_inner`
    (DEVIATION 730).

    PRODUCT. `identical_silu` is the SINGLE-QUOTIENT spelling
    `z / (1 + exp(-z))` -- ATen's `F.silu` and
    `selective_scan_fwd_kernel.cuh:298` -- and NOT `z * sigmoid(z)`, which
    rounds twice (DEVIATION 744).
    """
    var m = Int(m_in)
    var di = Int(di_in)
    var i = gid_
    if i >= m * di:
        return
    var t = i // di
    var d = i - t * di
    var z = ftz(in_proj.unsafe_load(t * 2 * di + di + d))
    var g: Float32
    comptime if SAB_S12_MUL_SIGMOID:
        var s = ftz(
            identical_div(
                Float32(1.0), ftz(Float32(1.0) + ftz(identical_exp(-z)))
            )
        )
        g = ftz(identical_mul(z, s))
    else:
        g = ftz(identical_silu(z))
    gate_out.unsafe_store(i, ftz(identical_mul(ftz(skip_out.unsafe_load(i)), g)))


def mamba_selective_scan(
    ctx: DeviceContext,
    mut stages: MambaDeviceStages,
    mut state: MambaDeviceState,
    mut w: MambaDeviceWeights,
    b: Int,
    l: Int,
    mut trace: IdentityTrace,
    prefix: String,
) raises:
    """`mamba_selective_scan(hidden_states, dt, A, B, C, D, z, delta_bias,
    delta_softplus, return_last_state)` (:175-280), the torch fallback, in the
    recurrent-iteration arm (`use_mambapy` False, `use_associative_scan`
    False -- contract section 9 claims no chunked or tree scan).

    THE BUNDLE IS SPLIT, DEVIATION 727. In the reference this one function applies
    `delta_bias` and the softplus (:202-205), runs the recurrence (:246-258),
    then `D` (:268) and `z` (:271), and returns one tensor. Contract section 7
    needs four recorded stages out of that, so:

      * S14 (`softplus.out`) is `softplus_delta_kernel`, here;
      * S5-S10 (`scan.y`) and S11 (`skip.out`) are `selective_scan_fn`, which
        also carries `D` -- that seam is the scan file's (its DEVIATION 723);
      * S12 (`gate.out`) is `z_gate_kernel`, here.

    So the scan is called with `z` and `delta_bias` NOT PRESENT and
    `delta_softplus` False, all three of which it REFUSES if passed True, and
    with `return_last_state` True, which it requires. The arithmetic and its
    order are unchanged.

    STAGE ORDER. `softplus.out` is recorded before the call and `gate.out`
    after it, so the trace reads `softplus.out, scan.y, skip.out, scan.h,
    gate.out`. Contract section 7 lists `scan.h` before `skip.out`; the scan
    file emits those two the other way round. The differ aligns tag
    SEQUENCES, so what matters is that the order is the same on every vendor,
    which it is -- but the card's listed order and the emitted order differ by
    that one transposition and the contract, being frozen, is the thing that
    would have to change.
    """
    var di = stages.dims.d_inner
    var m = b * l

    # dt = dt + delta_bias  (:203);  dt = F.softplus(dt)  (:205).  S14.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l8_a0 = stages.softplus_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l8_a1 = stages.dt_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l8_a2 = w.b_dt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l8_a3 = Int32(m)
        var _l8_a4 = Int32(di)
        def _launch_8(gid_: Int) {imm _l8_a0, imm _l8_a1, imm _l8_a2, imm _l8_a3, imm _l8_a4}:
            softplus_delta_kernel_cell(gid_, _l8_a0, _l8_a1, _l8_a2, _l8_a3, _l8_a4)
        host_launch(_launch_8, launch_count((_grid(m * di), 1, 1), (MAMBA_TPB, 1, 1)), 48)
    else:
        ctx.enqueue_function[softplus_delta_kernel](
            stages.softplus_out.unsafe_ptr(),
            stages.dt_proj.unsafe_ptr(),
            w.b_dt.unsafe_ptr(),
            Int32(m),
            Int32(di),
            grid_dim=(_grid(m * di), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    _m1_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".softplus.out", stages.softplus_out, m * di
    )

    # The recurrence (:246-258) == `selective_scan_ref:160-189`, seams S5-S11.
    # ARGUMENT ORDER AND NAMES ARE THE REFERENCE'S, over the oracle's buffer
    # conventions; the file's own header carries the signature verbatim.
    # `z`, `delta_bias` False = the reference's `None`; `delta_softplus` False
    # because `delta` arrives post-softplus; `return_last_state` True because
    # `h_state` is in-and-out on every call (contract section 5).
    # It emits `scan.y`, `skip.out` and `scan.h` itself.
    selective_scan_fn(
        ctx,
        stages.skip_out,
        stages.scan_y,
        state.h,
        stages.silu_out,
        stages.softplus_out,
        stages.a_out,
        stages.b_mat,
        stages.c_mat,
        w.d_skip,
        b,
        l,
        di,
        False,
        False,
        False,
        True,
        trace,
        prefix,
    )
    _m1_stage_sync(ctx, trace)

    # `scan_output = scan_output * F.silu(z)` (:271). S12.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l9_a0 = stages.gate_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a1 = stages.skip_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a2 = stages.in_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l9_a3 = Int32(m)
        var _l9_a4 = Int32(di)
        def _launch_9(gid_: Int) {imm _l9_a0, imm _l9_a1, imm _l9_a2, imm _l9_a3, imm _l9_a4}:
            z_gate_kernel_cell(gid_, _l9_a0, _l9_a1, _l9_a2, _l9_a3, _l9_a4)
        host_launch(_launch_9, launch_count((_grid(m * di), 1, 1), (MAMBA_TPB, 1, 1)), 91)
    else:
        ctx.enqueue_function[z_gate_kernel](
            stages.gate_out.unsafe_ptr(),
            stages.skip_out.unsafe_ptr(),
            stages.in_proj.unsafe_ptr(),
            Int32(m),
            Int32(di),
            grid_dim=(_grid(m * di), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    _m1_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".gate.out", stages.gate_out, m * di
    )


# ===========================================================================
# `MambaBlock.forward`'s residual (:521-527). Seam S16.
# ===========================================================================


def residual_add_kernel(
    residual_out: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    mixer_out: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    residual_add_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), residual_out, x, mixer_out, n_in)


@always_inline
def residual_add_kernel_cell(gid_: Int,
    residual_out: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    mixer_out: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """S16: `hidden_states = residual + hidden_states` (:527), one add.
    `residual` is the block INPUT as given (:521 `residual = hidden_states`,
    taken before the norm), and `residual_in_fp32` is moot in an FP32
    profile."""
    var n = Int(n_in)
    var i = gid_
    if i >= n:
        return
    residual_out.unsafe_store(
        i, ftz(ftz(x.unsafe_load(i)) + ftz(mixer_out.unsafe_load(i)))
    )


# ===========================================================================
# `MambaMixer.forward` (:359-483) and `MambaBlock.forward` (:505-530)
# ===========================================================================


def _gemm_op_nt() -> Int:
    """`OP_NT` in `gemm_oracle`'s numbering (`OP_NN = 0, OP_NT = 1,
    OP_TN = 2`), which is the numbering `identical_gemm` reads. NOT
    `bench/gemm_shapes.mojo`'s `OP_NT = 0`. See the header's trap note."""
    comptime if SAB_S17_OP_NUMBERING:
        # SABOTAGE: the bench table's `OP_NT = 0`, which `identical_gemm`
        # reads as `OP_NN`. Every operand is still exactly the right SIZE --
        # `[2*d_inner, d_model]` read as `[d_model, 2*d_inner]` has the same
        # element count -- so nothing raises, no bound is exceeded, and every
        # product is wrong.
        return OP_NN
    return OP_NT


def _refuse_nonfinite_named_host(name: String, values: List[Float32]) raises:
    """Contract section 6 / row 39, the device path's copy of the oracle's
    `refuse_nonfinite`. Tested BY BITS, not by compares: Metal flushes COMPARE
    operands (row 49), so a bit test is the only spelling with one meaning on
    every column. DEVIATION 729 explains why this is not the oracle's function
    imported."""
    for i in range(len(values)):
        var au = bitcast[DType.uint32](values[i]) & UInt32(0x7FFFFFFF)
        if au > UInt32(0x7F800000):
            raise Error(
                String("mamba: NaN in ")
                + name
                + " at flat index "
                + String(i)
                + " REFUSED (row 39: NaN payloads are vendor-shaped; no"
                + " stage may record one)"
            )
        if au == UInt32(0x7F800000):
            raise Error(
                String("mamba: infinity in ")
                + name
                + " at flat index "
                + String(i)
                + " REFUSED (row 39)"
            )


def mamba_refuse_bad_inputs(
    ctx: DeviceContext,
    mut w: MambaDeviceWeights,
    mut x: DeviceBuffer[DType.float32],
    mut state: MambaDeviceState,
    b: Int,
    l: Int,
) raises:
    """Every named input and parameter of one block call, refused if it holds
    a NaN or an infinity. The names are the oracle's `refuse_bad_inputs`
    names, in its order, so the two sides fail identically.

    DEVIATION 1886 -- THE TEN WEIGHT NAMES ARE WALKED ONCE, NOT EVERY CALL.

    This walk DOWNLOADS every operand from the device. For mamba-130m that
    is `in_proj.weight` at 2 x 1536 x 768 and `out_proj.weight` at 768 x
    1536 among eight others -- roughly fifteen megabytes off the device,
    per block call, in the direction hardware is slowest at. It is the same
    defect DEVIATION 1875 removed from the Llama block, and the measurement
    says so plainly: after 1875 the Llama block went 92x to 536x faster on
    an H100 while MAMBA, WHICH NEVER GOT THE FIX, IMPROVED 1.15x and stayed
    25x behind a pure-PyTorch reference scan at t1.

    WHY THIS IS A CACHE AND NOT A HOIST INTO `MambaDeviceWeights.__init__`,
    which is what 1875 did on the Llama side. `mamba_check`'s clause (e) is
    a PLANTED REFUSAL AUDIT, and it does something a weaker gate would not:
    for each of the thirteen names it plants one non-finite cell in the HOST
    weights, CONSTRUCTS the device weights, DOWNLOADS the buffer back and
    proves the plant actually ARRIVED (`reached != 1` is a VACUOUS-clause
    error), and only then calls the block and requires the refusal. Refusing
    inside the constructor would make that construction raise, so the reach
    proof could never run, and clause (e) would have to be rewritten to
    stop proving the thing it exists to prove. Trading a proof for
    milliseconds is the wrong trade.

    A per-instance flag keeps both. The FIRST call still walks all ten names
    IN ORDER -- so a plant in `out_proj.weight`, the last of them, still
    only raises if the walk got past the nine before it, which is exactly
    what clause (e)'s ordering requirement tests. Later calls skip the
    download, because a weight buffer is written once at upload and nothing
    in the block writes to it.

    `x` and the two STATE buffers stay on every call and must: the block
    WRITES the state, so a second call's input is the first call's output,
    and two of the audit's plants land there specifically to exercise a
    refusal on a SECOND call.
    """
    var dims = w.dims.copy()
    var dm = dims.d_model
    var di = dims.d_inner
    var r = dims.dt_rank
    var xr = dims.x_proj_rows()
    comptime if MAMBA_DEVICE_REFUSAL:
        # lane afn-mamba: the same names in the same order, reduced on the
        # device, ONE readback (afn_refusal.mojo).
        var batch = AfnRefusalBatch(ctx, 13)
        batch.add(ctx, String("x"), x, b * l * dm)
        if not w.weights_checked:
            batch.add(ctx, String("norm.weight"), w.norm_w, dm)
            batch.add(ctx, String("in_proj.weight"), w.w_in, 2 * di * dm)
            batch.add(ctx, String("conv1d.weight"), w.conv_w, di * D_CONV)
            batch.add(ctx, String("conv1d.bias"), w.conv_b, di)
            batch.add(ctx, String("x_proj.weight"), w.w_x, xr * di)
            batch.add(ctx, String("dt_proj.weight"), w.w_dt, di * r)
            batch.add(ctx, String("dt_proj.bias"), w.b_dt, di)
            batch.add(ctx, String("A_log"), w.a_log, di * D_STATE)
            batch.add(ctx, String("D"), w.d_skip, di)
            batch.add(ctx, String("out_proj.weight"), w.w_out, dm * di)
            w.weights_checked = True
        batch.add(ctx, String("state.conv_win"), state.conv_win, b * di * D_CONV)
        batch.add(ctx, String("state.h"), state.h, b * di * D_STATE)
        batch.finish(ctx)
        return
    # `x` CHANGES ON EVERY CALL and is always walked.
    _refuse_nonfinite_named_host("x", mamba_download(ctx, x, b * l * dm))
    if not w.weights_checked:
        _refuse_nonfinite_named_host(
            "norm.weight", mamba_download(ctx, w.norm_w, dm)
        )
        _refuse_nonfinite_named_host(
            "in_proj.weight", mamba_download(ctx, w.w_in, 2 * di * dm)
        )
        _refuse_nonfinite_named_host(
            "conv1d.weight", mamba_download(ctx, w.conv_w, di * D_CONV)
        )
        _refuse_nonfinite_named_host("conv1d.bias", mamba_download(ctx, w.conv_b, di))
        _refuse_nonfinite_named_host(
            "x_proj.weight", mamba_download(ctx, w.w_x, xr * di)
        )
        _refuse_nonfinite_named_host(
            "dt_proj.weight", mamba_download(ctx, w.w_dt, di * r)
        )
        _refuse_nonfinite_named_host("dt_proj.bias", mamba_download(ctx, w.b_dt, di))
        _refuse_nonfinite_named_host(
            "A_log", mamba_download(ctx, w.a_log, di * D_STATE)
        )
        _refuse_nonfinite_named_host("D", mamba_download(ctx, w.d_skip, di))
        _refuse_nonfinite_named_host(
            "out_proj.weight", mamba_download(ctx, w.w_out, dm * di)
        )
        w.weights_checked = True
    # The STATE changes on every call: the block WRITES it, so a second
    # call's input is the first call's output.
    _refuse_nonfinite_named_host(
        "state.conv_win",
        mamba_download(ctx, state.conv_win, b * di * D_CONV),
    )
    _refuse_nonfinite_named_host(
        "state.h", mamba_download(ctx, state.h, b * di * D_STATE)
    )



def mamba_mixer_forward(
    ctx: DeviceContext,
    mut stages: MambaDeviceStages,
    mut state: MambaDeviceState,
    mut w: MambaDeviceWeights,
    b: Int,
    l: Int,
    mut trace: IdentityTrace,
    prefix: String,
) raises:
    """`MambaMixer.forward(hidden_states, cache_params)` (:359-483), the torch
    fallback path, inference only.

    Their order, and this function's:

        projected_states = self.in_proj(hidden_states).transpose(1, 2)  :371
        A = -torch.exp(self.A_log.float())                              :373
        hidden_states_B_C, gate = projected_states.chunk(2, dim=1)      :396
        hidden_states_B_C = causal_conv1d_fn(..., activation="silu")    :410
        time_step, B, C = torch.split(self.x_proj(...), [...])          :437
        time_step = self.dt_proj.weight @ time_step.transpose(1, 2)     :443
        scan_output = mamba_selective_scan(...)                         :461
        contextualized_states = self.out_proj(scan_output...)           :481

    `norm.out` arrives as this function's input: `MambaBlock.forward`
    normalizes first (:522) and calls the mixer with the normalized rows, so
    the mixer reads `stages.norm_out` rather than taking a tensor argument.

    Every stage of contract section 7 that this function computes is recorded
    here, in the section's order, under `prefix`. Tags must be UNIQUE within a
    trace (`core/identity_trace.mojo`'s tag invariant), so the DRIVER supplies
    the prefix -- one per block call -- and it carries no machine property
    (that file's rule 2).
    """
    var dims = stages.dims.copy()
    var dm = dims.d_model
    var di = dims.d_inner
    var r = dims.dt_rank
    var xr = dims.x_proj_rows()
    var m = b * l

    # ---- in_proj (:371). `nn.Linear(d_model, 2*d_inner, bias=use_bias)` with
    #      `use_bias` False, so weight only.
    #      GEMM v1 OP_NT: C[M, 2di] = norm_out[M, dm] . w_in[2di, dm]^T.
    #      `k = d_model <= 128` so `P == 1` -- gemm contract 7.1's serial
    #      ascending chain with nothing to fold.
    mamba_proj_gemm(
        ctx,
        stages.in_proj,
        stages.norm_out,
        w.w_in,
        m,
        2 * di,
        dm,
        _gemm_op_nt(),
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".in_proj.out", stages.in_proj, m * 2 * di
    )

    # ---- A = -exp(A_log) (:373). S15.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l10_a0 = stages.a_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l10_a1 = w.a_log.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l10_a2 = Int32(di * D_STATE)
        def _launch_10(gid_: Int) {imm _l10_a0, imm _l10_a1, imm _l10_a2}:
            mamba_a_from_a_log_kernel_cell(gid_, _l10_a0, _l10_a1, _l10_a2)
        host_launch(_launch_10, launch_count((_grid(di * D_STATE), 1, 1), (MAMBA_TPB, 1, 1)), 40)
    else:
        ctx.enqueue_function[mamba_a_from_a_log_kernel](
            stages.a_out.unsafe_ptr(),
            w.a_log.unsafe_ptr(),
            Int32(di * D_STATE),
            grid_dim=(_grid(di * D_STATE), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    _m1_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".A.out", stages.a_out, di * D_STATE
    )

    # ---- chunk(2, dim=1) (:396): DEVIATION 730, a column offset, no copy.
    # ---- causal_conv1d_fn (:410-416) + the window update (:415). S13.
    causal_conv1d_fn(
        ctx,
        stages.conv_out,
        stages.silu_out,
        stages.conv_win,
        stages.in_proj,
        w.conv_w,
        w.conv_b,
        state.conv_win,
        b,
        l,
        di,
    )
    _m1_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".conv.out", stages.conv_out, m * di
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".silu.out", stages.silu_out, m * di
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".conv.window", stages.conv_win, b * di * D_CONV
    )
    # The state carries the NEW window into the next call. A copy, and it
    # happens after `conv.window` is recorded so the stage is the window as
    # computed. DEVIATION 726 is why the two buffers are distinct.
    ctx.enqueue_copy(dst_buf=state.conv_win, src_buf=stages.conv_win)
    _m1_stage_sync(ctx, trace)

    # ---- x_proj (:437). `nn.Linear(d_inner, dt_rank + 2*d_state,
    #      bias=False)`. C[M, xr] = silu_out[M, di] . w_x[xr, di]^T.
    mamba_proj_gemm(
        ctx, stages.x_proj, stages.silu_out, w.w_x, m, xr, di, _gemm_op_nt()
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".x_proj.out", stages.x_proj, m * xr
    )

    # ---- torch.split (:437-441). DEVIATION 728: materialized. Copies.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l11_a0 = stages.dt_low.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l11_a1 = stages.b_mat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l11_a2 = stages.c_mat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l11_a3 = stages.x_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l11_a4 = Int32(m)
        var _l11_a5 = Int32(r)
        var _l11_a6 = Int32(xr)
        def _launch_11(gid_: Int) {imm _l11_a0, imm _l11_a1, imm _l11_a2, imm _l11_a3, imm _l11_a4, imm _l11_a5, imm _l11_a6}:
            split_x_proj_kernel_cell(gid_, _l11_a0, _l11_a1, _l11_a2, _l11_a3, _l11_a4, _l11_a5, _l11_a6)
        host_launch(_launch_11, launch_count((_grid(m), 1, 1), (MAMBA_TPB, 1, 1)), 4 * (r + 2 * D_STATE))
    else:
        ctx.enqueue_function[split_x_proj_kernel](
            stages.dt_low.unsafe_ptr(),
            stages.b_mat.unsafe_ptr(),
            stages.c_mat.unsafe_ptr(),
            stages.x_proj.unsafe_ptr(),
            Int32(m),
            Int32(r),
            Int32(xr),
            grid_dim=(_grid(m), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    _m1_stage_sync(ctx, trace)

    # ---- dt_proj (:443), WITHOUT the bias: their line is
    #      `self.dt_proj.weight @ time_step.transpose(1, 2)`, the weight
    #      alone; the bias is handed to the scan as `delta_bias` (:445, :457)
    #      and enters at S14.
    #      C[M, di] = dt_low[M, r] . w_dt[di, r]^T, `k = dt_rank`.
    #      INHERITED CLAUSE (contract section 4, gemm 9.2(a)): at
    #      `k = dt_rank = 1` the gemm leaf is `ftz(fma(a, b, +0.0))`, so a
    #      `-0.0`-valued product reaches this stage as `+0.0`. That is v1
    #      gemm behavior and this profile inherits it UNCHANGED.
    mamba_proj_gemm(
        ctx, stages.dt_proj, stages.dt_low, w.w_dt, m, di, r, _gemm_op_nt()
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".dt_proj.out", stages.dt_proj, m * di
    )

    # ---- the scan and the two steps around it that this file owns
    #      (:461-471). S14, then S5-S11 in the scan file, then S12.
    mamba_selective_scan(ctx, stages, state, w, b, l, trace, prefix)
    # A readable snapshot of `scan.h` for the gates. The STAGE was recorded
    # by `selective_scan_fn` off `state.h`; this copy carries no tag.
    ctx.enqueue_copy(dst_buf=stages.scan_h, src_buf=state.h)
    _m1_stage_sync(ctx, trace)

    # ---- out_proj (:481). `nn.Linear(d_inner, d_model, bias=use_bias)` with
    #      `use_bias` False. C[M, dm] = gate_out[M, di] . w_out[dm, di]^T.
    mamba_proj_gemm(
        ctx,
        stages.out_proj,
        stages.gate_out,
        w.w_out,
        m,
        dm,
        di,
        _gemm_op_nt(),
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".out_proj.out", stages.out_proj, m * dm
    )


def mamba_block_forward(
    ctx: DeviceContext,
    mut stages: MambaDeviceStages,
    mut state: MambaDeviceState,
    mut w: MambaDeviceWeights,
    mut x: DeviceBuffer[DType.float32],
    b: Int,
    l: Int,
    mut trace: IdentityTrace,
    prefix: String,
) raises:
    """`MambaBlock.forward(hidden_states, cache_params)` (:505-530).

        residual = hidden_states                                       :521
        hidden_states = self.norm(hidden_states)                       :522
        hidden_states = self.mixer(hidden_states, ...)                 :526
        hidden_states = residual + hidden_states                       :527

    THE ENTRY POINT of profile `mojolearn.identical.mamba1.fp32.v1`.

    Prefill is a fresh zero `MambaDeviceState`; the decode step is this same
    function at `l == 1` carrying the state. ONE spelling for both paths --
    which is what makes contract section 8's clause (d) (decode == prefill,
    bitwise, at every position) a theorem the gate then verifies, rather than
    a coincidence the gate hopes for.

    Emits every stage of contract section 7 under `prefix`; three of them
    (`scan.y`, `skip.out`, `scan.h`) come out of `selective_scan_fn`, which is
    why nothing here records them.
    """
    if b <= 0 or l <= 0:
        raise Error(
            "mamba_block_forward: B and L must be positive, got B="
            + String(b)
            + " L="
            + String(l)
        )
    if stages.b != b or stages.l != l:
        raise Error(
            "mamba_block_forward: stages were built for B="
            + String(stages.b)
            + " L="
            + String(stages.l)
            + " but the call is B="
            + String(b)
            + " L="
            + String(l)
        )
    if state.b != b or state.d_inner != stages.dims.d_inner:
        raise Error(
            "mamba_block_forward: the state's shape is not the call's (state"
            " B="
            + String(state.b)
            + " d_inner="
            + String(state.d_inner)
            + ")"
        )
    if w.dims.d_model != stages.dims.d_model:
        raise Error(
            "mamba_block_forward: the weights' d_model is not the stages'"
        )

    # Contract section 6, before ANY recorded stage.
    mamba_refuse_bad_inputs(ctx, w, x, state, b, l)

    var dims = stages.dims.copy()
    var dm = dims.d_model
    var m = b * l

    trace.record_device[DType.float32](ctx, prefix + ".input.x", x, m * dm)

    # ---- residual = hidden_states (:521): a NAME, not a copy. `x` is read
    #      again at S16 and nothing writes it.
    # ---- self.norm(...) (:522) == MambaRMSNorm.forward (:495-499). S1-S4.
    mamba_rms_norm(ctx, stages.norm_sumsq, stages.norm_out, x, w.norm_w, m, dm)
    _m1_stage_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".norm.sumsq", stages.norm_sumsq, m
    )
    trace.record_device[DType.float32](
        ctx, prefix + ".norm.out", stages.norm_out, m * dm
    )

    # ---- self.mixer(...) (:526).
    mamba_mixer_forward(ctx, stages, state, w, b, l, trace, prefix)

    # ---- residual + hidden_states (:527). S16.
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l12_a0 = stages.residual_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l12_a1 = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l12_a2 = stages.out_proj.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l12_a3 = Int32(m * dm)
        def _launch_12(gid_: Int) {imm _l12_a0, imm _l12_a1, imm _l12_a2, imm _l12_a3}:
            residual_add_kernel_cell(gid_, _l12_a0, _l12_a1, _l12_a2, _l12_a3)
        host_launch(_launch_12, launch_count((_grid(m * dm), 1, 1), (MAMBA_TPB, 1, 1)), 13)
    else:
        ctx.enqueue_function[residual_add_kernel](
            stages.residual_out.unsafe_ptr(),
            x.unsafe_ptr(),
            stages.out_proj.unsafe_ptr(),
            Int32(m * dm),
            grid_dim=(_grid(m * dm), 1, 1),
            block_dim=(MAMBA_TPB, 1, 1),
        )
    _m1_final_sync(ctx, trace)
    trace.record_device[DType.float32](
        ctx, prefix + ".residual.out", stages.residual_out, m * dm
    )
