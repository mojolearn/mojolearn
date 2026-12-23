# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host-pointer surface for the two training profiles,
`mojolearn.identical.optimizer.fp32.v1` and
`mojolearn.identical.loss.ce.fp32.v1`.

DEVIATION 1590. Written 2026-09-01 so the optimizer step, the global-norm
clip and the cross-entropy loss are reachable from Python. Nothing numeric
lands here.

WHY THIS FILE EXISTS, AND WHY IT IS NOT UNDER `checks/`
-------------------------------------------------------
This lane is shaped unlike every other family in the tree. It has no
`impl/` directory and, until this file, no `estimator.mojo`; its
implementations sit under `training/checks/`, which everywhere else in this
repository means gates and oracles rather than shipped code. `loss.mojo`,
`optimizer.mojo` and `train_loop.mojo` are real device implementations
living in the gate directory.

**THE IMPLEMENTATIONS WERE NOT MOVED, DELIBERATELY.** Relocating them to
`training/impl/` would change the import path of every file that gates
them -- `loss_check.mojo`, `optimizer_check.mojo`, `train_step_check.mojo`,
`loss_fixture.mojo`, `optimizer_fixture.mojo` and the two oracles -- and
those gates carry the only measurements this lane has, namely the loss card
md5 `a87615d9` and the optimizer card md5 `97d160b0`, each byte-identical on
an Apple M4 and an AMD MI325X, and the training-loop checkpoint
`h_all = 463245ce6c97e68d` on both boxes. A rename is a cheap edit with an
expensive failure mode, and putting a gated result at risk to tidy a
directory is the wrong trade. So this file is POINTER-SHAPED WRAPPERS THAT
CALL THE FUNCTIONS WHERE THEY ARE. The move is owed and is a separate
change with its own re-run of both gates.

WHAT IS AND IS NOT HERE
-----------------------
**There is no arithmetic in this file, and there must never be any.** It
allocates device buffers, uploads, calls the certified entry points, copies
back and waits. A multiply or an add appearing below would be a second
implementation of a bit-exact contract. That is `gemm/host_entry.mojo`'s
rule verbatim and it is the rule this file is written under; the bits come
from `training/checks/optimizer.mojo` and `training/checks/loss.mojo` and
from nowhere else. Even the ones vector is `ce_ones`, the oracle's own
producer, because a wrong ones vector is a wrong answer with no symptom.

WHERE THE MEASUREMENT STOPS, AND IT IS UNEVEN
---------------------------------------------
Two things are true at once and a caller cannot see either from here.

  * The loss contract card (17 records, md5 `a87615d9`) and the optimizer
    contract card (18 records, md5 `97d160b0`) are BYTE-IDENTICAL on an
    Apple M4 and an AMD MI325X, at the 2026-08-28 legs. Loss clause (a)
    passed 24 cases and all 61,925 compared cells; optimizer clause (a)
    passed 33 cases and all 382,822 compared cells.
  * **NO NVIDIA LEG HAS RUN** for either card, and none for the training
    loop's checkpoint comparison. This is a TWO-VENDOR result. Apple and
    AMD agreeing closes nothing on its own: they agreed through 302 GBDT
    stages while NVIDIA diverged at `tree001.winners.scores`.

Both sentences are repeated on `python/mojolearn/_training_impl.py`'s
classes, because that is the docstring a user actually reads.

THE REFUSAL SPLIT, STATED RATHER THAN LEFT TO BE DISCOVERED
-----------------------------------------------------------
Refusals divide in two here and the division is deliberate.

  * **SHAPE AND CONFIGURATION are refused in this file, before any device
    work.** Buffer counts, the offsets vector, `kind`, `t`, and the
    finiteness of every hyperparameter. The certified entry points have no
    opinion about any of these -- `optimizer_step_oracle` refuses no shape
    at all -- so nothing is restated by checking them here.
  * **BUFFER CONTENTS are refused by the certified entry points
    themselves**, as their first statement, and this file does not repeat
    that scan. `identical_optimizer_step` calls `opt_refuse_device_inputs`
    (DEVIATION 1496) and `identical_ce_forward_into` calls
    `ce_refuse_device_inputs` (DEVIATION 1495); both delegate to the
    oracle's own predicate so that the two sides fail with the same name.
    A second copy here would be a second thing to keep in step, which is
    the mistake both of those deviations exist to undo.

The one exception is the loss, and it is named on
`identical_ce_loss_host` below: `ce_refuse_inputs` is ONE function covering
shape, configuration and contents together and cannot be split, so calling
it before the upload costs a host copy of `logits`. That copy is stated,
not hidden.

`[[mojo-buffer-freed-at-last-use]]`: a `DeviceBuffer` is dead at its last
use, so every entry below ends in explicit `_ =` keep-alives past the final
`ctx.synchronize()`. The hazard is invisible at review time and free at run
time.

`[[mojo-string-float-roundtrip]]`: nothing here prints.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from training.maximize import maximize_negate
from std.sys.compile import is_defined
from checks.kernel_matrix import COLUMN_AMD, COLUMN_APPLE, COLUMN_NVIDIA, TARGET_COLUMN
from std.time import perf_counter_ns

from core.device_nan_words import device_nan_words
from core.device_write import publish_device_f32
from core.nan_canon import NAN_CANON_ON
from core.staged_download import download_f32_into, staged_copy_f32
from core.device_pool import pool_give, pool_take
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
# lane afn-optim (2026-10-03): the Apple FAST candidates (False aliases on
# every other build, so IDENTICAL compiles this file's code unchanged).
from training.afn_optim import (
    AFN_APPLE_FAST,
    AFN_SF_DENOM,
    AFN_SF_NORMS,
    AFN_SF_OUT2,
    AFN_SF_Q,
    AFN_SF_SAB,
    AFN_SF_SUMSQ,
    AFN_SF_TOTAL,
    AFN_SF_WS,
    afn_scratch_view,
)
from training.checks.loss import (
    identical_ce_forward_into,
    identical_ce_ones_floats,
    identical_ce_workspace_max_floats,
)
from autograd.kernels.lm import identical_ce_backward_into
from training.checks.loss_contract import (
    REDUCTION_MEAN,
    REDUCTION_NONE,
    REDUCTION_SUM,
    CeConfig,
    ce_count,
    ce_refuse_inputs,
    ce_refuse_shape,
)
from training.checks.loss_contract import ce_ones
from training.checks.optimizer import (
    OPT_RECORD_INTERMEDIATES,
    SAB_CHUNKS,
    identical_clip_grad_norm,
    identical_clip_grad_norm_batched,
    identical_optimizer_step,
    identical_optimizer_workspace_floats,
    _step_timing_on,
    _step_timing_tick,
)
from training.checks.optimizer_contract import (
    OPT_ADAM,
    OPT_ADAMW,
    OPT_SGD,
    OptimizerConfig,
    refuse_nonfinite_scalar,
)
from core.shared_slot import SharedSlot


# ===========================================================================
# THE SHARED SHAPE REFUSALS
# ===========================================================================


def _offsets_from_ptr(
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin], n_tensors: Int
) raises -> List[Int]:
    """`offsets[0 .. J]` as host `Int`s, with every structural refusal this
    surface owes, BEFORE any device work.

    `offsets` has `J + 1` entries; `offsets[j] .. offsets[j+1]` is tensor
    `j`'s slice of the flat parameter buffer and **`j` IS the `param_id`**
    (optimizer contract 3.3). Its ascending order is the cross-tensor
    summation order of the clip, so it is a REGISTRY the caller owns and not
    something this file may reorder for convenience.

    `offsets[0]` must be 0. `identical_clip_grad_norm` reads
    `offsets[j] .. offsets[j+1]` as ABSOLUTE indices into `grad` and reads
    `offsets[J]` as the total element count, so a nonzero first entry is a
    buffer that is partly unread and partly out of bounds rather than an
    offset into a larger array.

    An EMPTY tensor is refused rather than skipped. The clip would enqueue a
    GEMM at `k = 0`, which is `gemm` contract section 8's degenerate case,
    and no gate in this tree has run the clip through it.
    """
    if n_tensors < 1:
        raise Error(
            String("mojolearn training: n_tensors must be at least 1, got ")
            + String(n_tensors)
        )
    var offsets = List[Int]()
    for j in range(n_tensors + 1):
        offsets.append(Int(offsets_ptr.unsafe_load(j)))
    if offsets[0] != 0:
        raise Error(
            String("mojolearn training: offsets[0] is ")
            + String(offsets[0])
            + String(", must be 0 (offsets index the flat buffer from its")
            + String(" first element)")
        )
    for j in range(n_tensors):
        var count = offsets[j + 1] - offsets[j]
        if count < 1:
            raise Error(
                String("mojolearn training: tensor ")
                + String(j)
                + String(" spans ")
                + String(count)
                + String(" elements (offsets ")
                + String(offsets[j])
                + String(" .. ")
                + String(offsets[j + 1])
                + String("); offsets must be strictly ascending and an empty")
                + String(" tensor is REFUSED, not skipped")
            )
    return offsets^


def _refuse_hyperparameters(cfg: OptimizerConfig) raises:
    """Every scalar the step reads, through the ORACLE'S OWN
    `refuse_nonfinite_scalar`, before any device work.

    **This is not a restatement of contract 8a.** 8a is about the four
    BUFFERS and the certified entry point refuses those itself, as its first
    statement (DEVIATION 1496). Nothing anywhere refuses a NaN `lr`, and a
    NaN `lr` poisons every parameter on the first step with no name attached
    to the failure.

    The bounds below are the profile's own reachability conditions and not
    taste. `step_scalars` computes `identical_div(lr, bc1)` where
    `bc1 = 1 - beta1^t`, so `beta1 = 1.0` divides by zero; `eps` sits under
    a square root's sum; `weight_decay`, `momentum` and `dampening` are
    read as coefficients.
    """
    refuse_nonfinite_scalar(String("lr"), cfg.lr)
    refuse_nonfinite_scalar(String("beta1"), cfg.beta1)
    refuse_nonfinite_scalar(String("beta2"), cfg.beta2)
    refuse_nonfinite_scalar(String("eps"), cfg.eps)
    refuse_nonfinite_scalar(String("weight_decay"), cfg.weight_decay)
    refuse_nonfinite_scalar(String("momentum"), cfg.momentum)
    refuse_nonfinite_scalar(String("dampening"), cfg.dampening)
    refuse_nonfinite_scalar(String("max_norm"), cfg.max_norm)
    if cfg.kind != OPT_SGD:
        if cfg.beta1 < Float32(0.0) or cfg.beta1 >= Float32(1.0):
            raise Error(
                String("mojolearn training: beta1 must be in [0, 1), got ")
                + String(cfg.beta1)
                + String(" (at beta1 = 1 the bias correction 1 - beta1^t is")
                + String(" exactly 0 and step_scalars divides by it)")
            )
        if cfg.beta2 < Float32(0.0) or cfg.beta2 >= Float32(1.0):
            raise Error(
                String("mojolearn training: beta2 must be in [0, 1), got ")
                + String(cfg.beta2)
            )
        if cfg.eps < Float32(0.0):
            raise Error(
                String("mojolearn training: eps must be >= 0, got ")
                + String(cfg.eps)
            )


# ===========================================================================
# THE OPTIMIZER STEP
# ===========================================================================


def identical_optimizer_step_host(
    ctx: DeviceContext,
    param_ptr: MutPointer[Float32, MutUntrackedOrigin],
    grad_ptr: MutPointer[Float32, MutUntrackedOrigin],
    m_ptr: MutPointer[Float32, MutUntrackedOrigin],
    v_ptr: MutPointer[Float32, MutUntrackedOrigin],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    init_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int,
    kind: Int,
    t: Int,
    nesterov: Int,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    momentum: Float32,
    dampening: Float32,
    max_norm: Float32,
    negate: Bool = False,
) raises -> Int:
    """One step of `mojolearn.identical.optimizer.fp32.v1` from host memory.
    Returns the total element count, `offsets[J]`.

    THE BUFFERS, AND EVERY SIZE IS COMPUTABLE BY THE CALLER BEFORE THE CALL.
    Let `N = offsets[J]` and `J = n_tensors`.

        `param_ptr`    N float32, READ AND WRITTEN in place
        `grad_ptr`     N float32, READ, and WRITTEN in place when the clip
                       runs (`max_norm > 0`); untouched otherwise
        `m_ptr`        N float32, READ AND WRITTEN. Adam's `exp_avg`;
                       SGD's `momentum_buffer`. One state pair serves both
                       algorithms so a checkpoint has one shape.
        `v_ptr`        N float32, READ AND WRITTEN by Adam and AdamW.
                       **SGD DOES NOT READ OR WRITE IT and it must still be
                       N floats long**, because the certified entry takes
                       one signature for both algorithms.
        `offsets_ptr`  J + 1 int32, ascending, `offsets[0] == 0`
        `init_ptr`     J int32, READ AND WRITTEN. SGD's per-tensor
                       `buf_initialized` flag, contract 7.3b: 0 means this
                       tensor's momentum buffer has never been written, so
                       the first step COPIES the gradient into it rather
                       than running the recurrence. It is CARRIED STATE and
                       belongs in a checkpoint beside `m`. Adam ignores it
                       and this file leaves it unchanged there.
        `info_ptr`     3 float32, WRITTEN on every call:

                           0  clip_ran     1.0 when the clip ran, +0.0 when
                                           `max_norm <= 0`
                           1  total_norm   the pre-clip global norm, or
                                           +0.0 when the clip did not run
                           2  coef         the clamped coefficient, or +0.0
                                           when the clip did not run

                       **+0.0 AND NOT 1.0 IN THE OFF CASE.** A coefficient
                       of 1.0 is a claim that the clip ran and found nothing
                       to do, which is a different fact from the clip not
                       running, and `optimizer_step_oracle` makes the same
                       distinction by leaving the `clip.*` stages EMPTY
                       rather than filling them. Slot 0 is what a caller
                       branches on.

    `kind` is 0 SGD, 1 Adam, 2 AdamW; `t` is ONE-BASED and the first step of
    a run is `t = 1`. `max_norm <= 0` turns the clip OFF, which is the
    configuration the profile's parameter-count-invariance clause 11(c) runs
    under -- with clipping ON one parameter's update depends on every other
    gradient in the model, by the reference's own semantics and not by a
    defect (contract 3.5).

    WHAT THIS FILE ALLOCATES, so that the memory is not a surprise. Four
    buffers of `N` floats for the state and two more of `N` for the recorded
    intermediates only when the binary was built with
    `-D MOJOLEARN_OPT_RECORD` (one float each otherwise, which is what the
    kernel's own docstring says a non-recording caller may pass). Then `J`
    for `sumsq`, `J` for `norms`, one cell for the total, two for the
    finish, `identical_optimizer_workspace_floats(offsets)` for the GEMM
    workspace and `SAB_CHUNKS` for the sabotage partials, which are unread
    in a clean build.

    **THE WORKSPACE COMES FROM THE CERTIFIED SIZER, NEVER FROM A GUESS.**
    Sizing it for one shape and letting the dispatcher pick another plan is
    an out-of-bounds write that a small shape will not show you; that cost
    the GEMM lane a run, where a one-float workspace still produced right
    answers at 64 x 4 and whole regions of `+0.0` at 64 x 64.

    THE CLIP RUNS TWICE OVER THE GRADIENT AND ONLY ONCE ARITHMETICALLY.
    `identical_optimizer_step` performs the clip internally and discards its
    return value, so this wrapper reads `total_norm` and `coef` back out of
    the `out2` buffer it owns AFTER the step returns. It does not call the
    clip a second time to learn the number.
    """
    if kind != OPT_SGD and kind != OPT_ADAM and kind != OPT_ADAMW:
        raise Error(
            String("mojolearn training: kind must be 0 (SGD), 1 (Adam) or 2")
            + String(" (AdamW), got ")
            + String(kind)
        )
    if t < 1:
        raise Error(
            String("mojolearn training: t is ONE-BASED and the first step of")
            + String(" a run is t = 1, got ")
            + String(t)
            + String(" (at t = 0 the bias correction 1 - beta^0 is exactly 0")
            + String(" and step_scalars divides by it)")
        )
    var offsets = _offsets_from_ptr(offsets_ptr, n_tensors)
    var n_total = offsets[n_tensors]

    # ---- The moments' transport, the one thing this wrapper does that the
    # resident form does not: up before the step, down after it.
    var m_state = ctx.enqueue_create_buffer[DType.float32](n_total)
    var v_state = ctx.enqueue_create_buffer[DType.float32](n_total)
    ctx.enqueue_copy(dst_buf=m_state, src_ptr=m_ptr)
    ctx.enqueue_copy(dst_buf=v_state, src_ptr=v_ptr)
    # this non-resident form keeps its per-call parameter and gradient
    # buffers (lane neural-pass26: the resident form's are the handle's)
    var p_buf = ctx.enqueue_create_buffer[DType.float32](n_total)
    var g_buf = ctx.enqueue_create_buffer[DType.float32](n_total)
    var p_stage = ctx.enqueue_create_host_buffer[DType.float32](n_total)
    var g_stage = ctx.enqueue_create_host_buffer[DType.float32](n_total)
    var n_done = identical_optimizer_step_resident_host(
        ctx, param_ptr, grad_ptr, m_state, v_state, p_buf, g_buf, p_stage, g_stage, offsets_ptr, init_ptr,
        info_ptr, n_tensors, kind, t, nesterov, lr, beta1, beta2, eps,
        weight_decay, momentum, dampening, max_norm, negate,
    )
    ctx.enqueue_copy(dst_ptr=m_ptr, src_buf=m_state)
    ctx.enqueue_copy(dst_ptr=v_ptr, src_buf=v_state)
    ctx.synchronize()
    _ = m_state
    _ = v_state
    _ = p_buf
    _ = g_buf
    _ = p_stage
    _ = g_stage
    return n_done




#: lane idn-opt-resident (2026-10-04): IDENTICAL's resident step and the two
#: clip entries take their small per-call scratch (sumsq, norms, the cells,
#: the workspace, the partials) as views of the process-wide pool
#: (`training/afn_optim.mojo`, created once per shape) on every vendor,
#: instead of six to eight device allocations a call. Every launch writes a
#: scratch cell before it reads it, as with a fresh (uninitialized) buffer:
#: no bit moves. FAST has no pooled scratch.
# TOMBSTONE: MOJOLEARN_IDN_OPT_SCRATCH_POOL_OFF (old path, no A/B recorded) and the MOJOLEARN_IDN_ALL_OFF term (old path; owner elsewhere)
# deleted 2026-11-15 by lane/expdel2-31-neural; code recoverable at 51b81017d7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OPT_SCRATCH_POOL_OFF.patch
from autograd.neural_fast_nvamd import NF_OPT_SCRATCH_POOL  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime IDN_OPT_SCRATCH_POOL = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_OPT_SCRATCH_POOL)
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
)
# TOMBSTONE: MOJOLEARN_AFN_OPT_RESIDENT_STATE (DROPPED-noise, M3 rab19 adam within +-2%) deleted 2026-10-09 on
# lane/owed-deletions-D2: FAST's share of this switch; code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_OPT_RESIDENT_STATE.patch
comptime OPT_SCRATCH_POOL = IDN_OPT_SCRATCH_POOL


def _scratch(ctx: DeviceContext, slot: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """A scratch buffer of n floats: a view of pool slot `slot` under
    IDN_OPT_SCRATCH_POOL, a fresh buffer otherwise."""
    comptime if IDN_OPT_SCRATCH_POOL:
        return afn_scratch_view(ctx, slot, n)
    else:
        return ctx.enqueue_create_buffer[DType.float32](n)


# Optimizer transport switches (lane envgate-train-seq-mamba, 2026-11-15).
# Before, each was an environment read + string compare per optimizer step (and clip):
# MOJOLEARN_OPT_POOL / MOJOLEARN_OPT_STAGE / MOJOLEARN_OPT_PIPE forced either
# side at run time, MOJOLEARN_OPT_PIPE_FLOATS set the chunk. Now each is a
# build constant holding the same per-column default (ROUTE-OK,
# plan ENV_GATES_2026-11-15 (git history)); the other side is a -D arm:
#   -D MOJOLEARN_OPT_POOL_OFF    pooled buffers off (Apple)
#   -D MOJOLEARN_OPT_STAGE_OFF   staged download off (Apple)
#   -D MOJOLEARN_OPT_PIPE_OFF    pipelined transport off (NVIDIA, AMD)
# Transport choices only: no bit moves on either side.

#: pooled per-handle parameter/gradient device buffers (lane neural-pass34):
#: the Apple column by default, a fresh pair per step elsewhere. On the L40S
#: the pooled pair read Adam's step 21 -> 25-31 ms (sgd/adamw even) while the
#: M3 Ultra's gain came from the pool and the staged download together.
# TOMBSTONE: MOJOLEARN_OPT_POOL, MOJOLEARN_OPT_STAGE (NVIDIA/AMD opt-in arms, recorded slower on the L40S: pool 21 -> 25-31 ms,
# staged read 20-25% slower; MI325X even), MOJOLEARN_OPT_PIPE (opt-in for Apple and the host column, never measured) and the
# MOJOLEARN_OPT_PIPE_FLOATS chunk knob (never measured) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_OPT_POOL.purge-neural.patch
comptime OPT_POOL_BUFFERS = TARGET_COLUMN == COLUMN_APPLE and not is_defined["MOJOLEARN_OPT_POOL_OFF"]()

#: staged (pinned) download of the resident step (lane neural-pass26): the
#: Apple column by default, the raw copy elsewhere. On the M3 Ultra the staged
#: download is the lever (sgd/adam/adamw 348-363 ms raw -> 111-112 ms staged),
#: on the L40S the raw path is faster (staged read 20-25% slower), on the
#: MI325X they are even.
comptime OPT_DOWNLOAD_STAGED = TARGET_COLUMN == COLUMN_APPLE and not is_defined["MOJOLEARN_OPT_STAGE_OFF"]()


@always_inline
def opt_pool_buffers() -> Bool:
    """Whether the resident step keeps per-handle parameter/gradient device
    buffers: the build constant OPT_POOL_BUFFERS."""
    return OPT_POOL_BUFFERS


@always_inline
def opt_download_staged() -> Bool:
    """Whether the resident step downloads through its pinned stage: the
    build constant OPT_DOWNLOAD_STAGED."""
    return OPT_DOWNLOAD_STAGED


def _parallel_copy_out(dst: MutPointer[Float32, MutUntrackedOrigin], src: MutPointer[Float32, MutUntrackedOrigin], n: Int):
    """`memcpy(dst, src, n)`: the transport copy between a pinned stage and the
    caller's host buffer, over contiguous spans across the host's cores
    (core/staged_download.mojo `staged_copy_f32`). fx-leftovers-product
    (2026-11-19): it was one copy on the calling thread since 2026-10-02
    (cpu-gpu-cleanup n-train-mamba, for a source hook that is retired),
    which is the per-megabyte host pass of the cross-entropy logits going
    up and of every optimizer and MLP staging chunk. The pipelined transport
    below still overlaps this copy with the DMA of the other stage half. A
    transport choice: no bit moves."""
    # parallel: float32 copy over contiguous spans across the host's cores
    staged_copy_f32(dst, src, n)


# ===========================================================================
# PIPELINED TRANSPORT (lane gap-train-utils, 2026-10-02)
# ===========================================================================
# Pipelined host <-> device transport for the optimizer step and the
# global-norm clip (lane gap-train-utils, 2026-10-02).
#
# The training surface takes the caller's HOST float32 buffers (parameters,
# gradients) and must write the parameters (and a clipped gradient) back into
# them, so a step moves its registry up and down the bus. At the board's
# 16.8M parameters that transport was most of the step: the raw host-pointer
# copies of pageable memory ran at about a third of the link, one after the
# other. Here every transfer goes in chunks of `opt_pipe_floats()` through
# TWO pinned stage halves: on the way up the host copies chunk i into one
# half while the DMA of chunk i - 1 runs out of the other;
# on the way down the DMA of chunk i runs into one half while the host copies
# chunk i - 1 out of the other. One in-order context, so every ordering below
# is a `ctx.synchronize()`; nothing computes here and no bit moves.
#
# `-D MOJOLEARN_OPT_PIPE_OFF` turns the route off (default on for the NVIDIA
# and AMD columns, off elsewhere); the chunk is 2^21 floats (8 MB). Both were
# run-time environment reads per step until 2026-11-15.
#
# A stage half is free when the transfer that used it last has been waited
# for: every entry here begins with a wait (a previous call's last upload DMA
# may still be reading a half) and the uploads leave their last DMA in
# flight, ordered before the caller's next work on the one queue.
#
# The host copies are `_parallel_copy_out` above, the transport copy this
# file already ran for the staged download.

comptime _FP = MutPointer[Float32, MutUntrackedOrigin]

#: the chunk, floats (default 8 MB: eight chunks for a 64 MB tensor); a size
#: choice for any tensor, not keyed on a board shape
comptime OPT_PIPE_FLOATS = 1 << 21

#: the pipelined transport: on for the NVIDIA and AMD columns, off elsewhere
comptime OPT_PIPE_ON = (
    TARGET_COLUMN == COLUMN_NVIDIA or TARGET_COLUMN == COLUMN_AMD
) and not is_defined["MOJOLEARN_OPT_PIPE_OFF"]()


@always_inline
def opt_pipe_on() -> Bool:
    """Whether the optimizer step and the clip move their buffers through
    the pipelined stage: the build constant OPT_PIPE_ON."""
    return OPT_PIPE_ON


@always_inline
def opt_pipe_floats() -> Int:
    """The pipeline chunk in floats: the build constant OPT_PIPE_FLOATS."""
    return OPT_PIPE_FLOATS


struct _OptStage(Defaultable, Movable):
    var bufs: List[HostBuffer[DType.float32]]
    var ch: Int

    def __init__(out self):
        self.bufs = List[HostBuffer[DType.float32]]()
        self.ch = 0


comptime _STAGE_NAME = "MojolearnTrainingOptPipeStageIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnTrainingOptPipeStageFastV1"
comptime _STAGE = SharedSlot[_OptStage, _STAGE_NAME]


def _stage_half(ctx: DeviceContext, ch: Int, half: Int) raises -> _FP:
    """Stage half `half` (0 or 1) of `ch` floats, created (pinned) on first
    use and again when the chunk changes; the caller has waited."""
    var s = _STAGE.get_or_create_ptr()
    if s[].ch != ch or len(s[].bufs) != 2:
        s[].bufs.clear()
        s[].bufs.append(ctx.enqueue_create_host_buffer[DType.float32](ch))
        s[].bufs.append(ctx.enqueue_create_host_buffer[DType.float32](ch))
        ctx.synchronize()
        s[].ch = ch
    return _FP(unsafe_from_address=Int(s[].bufs[half].unsafe_ptr()))


struct PipeSegs(Movable):
    """Transfer segments, in order: segment s moves `n[s]` floats between
    host address `host[s]` and device buffer `which[s]` (0 or 1, the two
    buffers the entry is handed) at float offset `off[s]`."""
    var which: List[Int]
    var off: List[Int]
    var host: List[Int]
    var n: List[Int]

    def __init__(out self):
        self.which = List[Int]()
        self.off = List[Int]()
        self.host = List[Int]()
        self.n = List[Int]()

    def add(mut self, which: Int, off: Int, host: Int, n: Int):
        if n > 0:
            self.which.append(which)
            self.off.append(off)
            self.host.append(host)
            self.n.append(n)


def opt_pipe_upload(
    ctx: DeviceContext,
    mut d0: DeviceBuffer[DType.float32],
    mut d1: DeviceBuffer[DType.float32],
    segs: PipeSegs,
) raises:
    """Every segment host -> device through the stage, in order. Returns
    with the last chunk's DMA possibly in flight (ordered before the
    caller's next enqueue)."""
    var ch = opt_pipe_floats()
    ctx.synchronize()
    var half = 0
    for s in range(len(segs.n)):
        var src = _FP(unsafe_from_address=segs.host[s])
        var n = segs.n[s]
        var done = 0
        while done < n:
            var cnt = min(ch, n - done)
            var sp = _stage_half(ctx, ch, half)
            # overlaps the DMA of the previous chunk, out of the other half
            _parallel_copy_out(sp, src + done, cnt)
            # the previous DMA done: this half's last user finished before
            # the copy above (the wait one chunk earlier), the other half is
            # free for the next copy
            ctx.synchronize()
            if segs.which[s] == 0:
                ctx.enqueue_copy(
                    dst_buf=d0.create_sub_buffer[DType.float32](segs.off[s] + done, cnt), src_ptr=sp
                )
            else:
                ctx.enqueue_copy(
                    dst_buf=d1.create_sub_buffer[DType.float32](segs.off[s] + done, cnt), src_ptr=sp
                )
            done += cnt
            half = 1 - half


def opt_pipe_download(
    ctx: DeviceContext,
    mut d0: DeviceBuffer[DType.float32],
    mut d1: DeviceBuffer[DType.float32],
    segs: PipeSegs,
) raises:
    """Every segment device -> host through the stage, in order, after all
    work already on the queue. Returns with every byte in host memory."""
    var ch = opt_pipe_floats()
    var half = 0
    var have_prev = False
    var prev_dst = 0
    var prev_cnt = 0
    var prev_half = 0
    for s in range(len(segs.n)):
        var n = segs.n[s]
        var done = 0
        while done < n:
            var cnt = min(ch, n - done)
            var sp = _stage_half(ctx, ch, half)
            if segs.which[s] == 0:
                ctx.enqueue_copy(
                    dst_ptr=sp, src_buf=d0.create_sub_buffer[DType.float32](segs.off[s] + done, cnt)
                )
            else:
                ctx.enqueue_copy(
                    dst_ptr=sp, src_buf=d1.create_sub_buffer[DType.float32](segs.off[s] + done, cnt)
                )
            if have_prev:
                # overlaps the DMA just queued, into the other half
                _parallel_copy_out(
                    _FP(unsafe_from_address=prev_dst),
                    _stage_half(ctx, ch, prev_half),
                    prev_cnt,
                )
            ctx.synchronize()
            have_prev = True
            prev_dst = segs.host[s] + done * 4
            prev_cnt = cnt
            prev_half = half
            done += cnt
            half = 1 - half
    if have_prev:
        _parallel_copy_out(_FP(unsafe_from_address=prev_dst), _stage_half(ctx, ch, prev_half), prev_cnt)


#: lane fam2-neural (2026-10-04): PARAMETERS AND GRADIENTS RESIDENT ACROSS
#: STEPS. The resident step moved three registry-sized buffers a step
#: (parameters up, gradient up, parameters down; 64 MB each at the board's
#: 16.8M parameters). `identical_optimizer_step_resident_io` takes a mask of
#: the transfers to make, so a caller whose parameters (and gradient) already
#: live in its handle's device buffers moves only what changed on the host,
#: or nothing. The step itself is the same call on the same buffers: no bit
#: moves. The bits of `io`:
comptime OPT_IO_UP_P = 1
comptime OPT_IO_UP_G = 2
comptime OPT_IO_DOWN_P = 4
comptime OPT_IO_DOWN_G = 8
comptime OPT_IO_ALL = 15
#: Whether the binding offers the device-handle entries
#: (`optimizer_resident_step_io` and the put/get pair). IDENTICAL, GPU
#: columns; the CPU column hides them, and the Python optimizers then refuse
#: `params_to_device`.
#: lane fam2-neural: `maximize=True` ON THE DEVICE. The bindings negated the
#: gradient on the host before the upload (a one-thread loop over N floats,
#: `maximize_negated_copy`) and negated the clipped gradient again after the
#: download. `identical_optimizer_step_resident_io(negate=True)` flips the
#: sign bit in the device gradient buffer instead (`maximize_negate`, the
#: same exact XOR, one thread per element) before the step and again after
#: it, so the buffer and any download hold the caller's sign: the same bits.
# TOMBSTONE: MOJOLEARN_IDN_MAXIMIZE_DEV_OFF (old path, no A/B recorded) and the MOJOLEARN_IDN_ALL_OFF term (old path; owner elsewhere)
# deleted 2026-11-15 by lane/expdel2-31-neural; code recoverable at 51b81017d7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAXIMIZE_DEV_OFF.patch
comptime IDN_MAXIMIZE_DEV = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
)
comptime MAXIMIZE_TPB = 256


def maximize_negate_kernel(g: MutPointer[Float32, MutAnyOrigin], n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        g.unsafe_store(i, maximize_negate(g.unsafe_load(i)))


def maximize_negate_device(ctx: DeviceContext, mut g: DeviceBuffer[DType.float32], n: Int) raises:
    """g[0:n] negated in place by the sign bit. Enqueues only."""
    if n <= 0:
        return
    ctx.enqueue_function[maximize_negate_kernel](
        g.unsafe_ptr(),
        Int32(n),
        grid_dim=((n + MAXIMIZE_TPB - 1) // MAXIMIZE_TPB, 1, 1),
        block_dim=(MAXIMIZE_TPB, 1, 1),
    )


# TOMBSTONE: MOJOLEARN_IDN_OPT_PARAMS_RESIDENT_OFF (old path, no A/B recorded) and the MOJOLEARN_IDN_ALL_OFF term (old path; owner elsewhere)
# deleted 2026-11-15 by lane/expdel2-31-neural; code recoverable at 51b81017d7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OPT_PARAMS_RESIDENT_OFF.patch
comptime IDN_OPT_PARAMS_RESIDENT = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
)
#: fast-kernels (2026-12-07): the device-resident parameter ENTRIES (`step_device` with parameters in the slot,
#: `params_resident_available` / `params_to_device` / `params_to_host` / `grads_to_device` / `grads_to_host` /
#: `param_device`) on every GPU build. A `fast` build keeps its moments in a device slot already and the entries run
#: the slot's own step kernels (`resident_step_io`), so they open a refused option. IDN_OPT_PARAMS_RESIDENT itself
#: stays identical-only: it also picks the device accumulate and maximize routes of plain `step` /
#: `step_accumulated`, which in `fast` would REPLACE a default (an experiment owing an A/B), not open an option.
comptime OPT_DEVICE_PARAM_ENTRIES = not is_defined["MOJOLEARN_COLUMN_CPU"]()


#: MOJOLEARN_TRAIN_OPT_FAST_PIPE_DOWN (lane apple-fast-rec-optim, 2026-10-04),
#: default OFF, FAST + Apple only (AFN_APPLE_FAST): the training optimizers'
#: resident step (mojolearn.SGD / Adam / AdamW; board lanes sgd, adam, adamw)
#: reads the parameter (and a clipped gradient) back through `opt_pipe_download`
#: (OPT_PIPE_FLOATS chunks, the DMA of chunk i overlapping the host read of chunk
#: i - 1 out of the other pinned half) instead of one whole-registry DMA followed
#: by one whole single-thread read of write-combined memory, and drops the two
#: mid-step waits (after the raw uploads, after the scratch buffers; the queue is
#: in order and the step waits inside `identical_optimizer_step`). Uploads stay
#: raw host-pointer copies (the fast Apple upload, memory
#: metal-transfer-costs-on-apple). Why: on the M3 board sgd/adam/adamw run
#: 33.5-34.3 ms a step while the sequence optimizers, which already pipeline the
#: download (OPT_PIPE_DOWN, default since lane/apple-fast-optspeed: adagrad 318
#: -> 191 ms), run ~20 ms a step on the same three 64 MB transfers. Copies only:
#: the same bytes, no bit moves. Prior: none on this path (MOJOLEARN_OPT_PIPE=1
#: pipelines both directions with STAGED uploads, never measured on Apple).
#: Source: this branch.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04, lane/
#: apple-fast-rec-ab2 @ 40027eb8e): sgd 330.3 -> 208.7 ms, adam 337.5 -> 209.6,
#: adamw 332.1 -> 209.8; output digests identical A == B (the quality evidence:
#: the lane has no quality metric). KEEP: the FAST + Apple default since then;
#: the _OFF rollback is deleted (below).
# TOMBSTONE: MOJOLEARN_TRAIN_OPT_FAST_PIPE_DOWN_OFF (old path beside the measured FAST Apple default) deleted
# 2026-11-15 by lane/expdel2-31-neural; code recoverable at 51b81017d7.
# Restore: git apply experiments/removed/MOJOLEARN_TRAIN_OPT_FAST_PIPE_DOWN_OFF.patch
comptime TRAIN_OPT_PIPE_DOWN = AFN_APPLE_FAST


def identical_optimizer_step_resident_io(
    ctx: DeviceContext,
    param_ptr: MutPointer[Float32, MutUntrackedOrigin],
    grad_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut m_state: DeviceBuffer[DType.float32],
    mut v_state: DeviceBuffer[DType.float32],
    mut p_buf: DeviceBuffer[DType.float32],
    mut g_buf: DeviceBuffer[DType.float32],
    mut p_stage: HostBuffer[DType.float32],
    mut g_stage: HostBuffer[DType.float32],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    init_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int,
    kind: Int,
    t: Int,
    nesterov: Int,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    momentum: Float32,
    dampening: Float32,
    max_norm: Float32,
    io: Int,
    negate: Bool = False,
    isolated: Bool = False,
) raises -> Int:
    """lane fam2-neural: `io` names the transfers this call makes (OPT_IO_*:
    parameters up, gradient up, parameters down, clipped gradient down); a
    transfer left out means that buffer is RESIDENT in `p_buf` / `g_buf`
    (the caller's handle) and its host pointer is not touched. io =
    OPT_IO_ALL is the entry below, word for word.

    `identical_optimizer_step_host` with the moments ALREADY ON THE
    DEVICE (lane/neural-pass4, 2026-09-30): `m_state` and `v_state` are the
    caller's buffers of `offsets[J]` floats, read and written in place and
    left there. Everything else is that wrapper's, in its order: the
    refusals, the parameter and gradient uploads, the workspace, the ONE
    call, the parameter (and clipped gradient) download, the flags and the
    info. Same call on the same buffers, so the same bits; what a caller
    that keeps its moments resident saves is four of the seven `N`-float
    transfers a step (`m` and `v` up, `m` and `v` down), which at a few
    million parameters over PCIe is most of a step's optimizer time.
    Returns `offsets[J]`."""
    if kind != OPT_SGD and kind != OPT_ADAM and kind != OPT_ADAMW:
        raise Error(
            String("mojolearn training: kind must be 0 (SGD), 1 (Adam) or 2")
            + String(" (AdamW), got ")
            + String(kind)
        )
    if t < 1:
        raise Error(
            String("mojolearn training: t is ONE-BASED and the first step of")
            + String(" a run is t = 1, got ")
            + String(t)
            + String(" (at t = 0 the bias correction 1 - beta^0 is exactly 0")
            + String(" and step_scalars divides by it)")
        )
    var offsets = _offsets_from_ptr(offsets_ptr, n_tensors)
    var n_total = offsets[n_tensors]
    if len(m_state) < n_total or len(v_state) < n_total:
        raise Error(
            String("mojolearn training: the resident moments hold ")
            + String(len(m_state)) + String(" and ") + String(len(v_state))
            + String(" floats, the registry is ") + String(n_total)
        )

    var cfg = OptimizerConfig(
        kind,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        momentum,
        dampening,
        nesterov != 0,
        max_norm,
    )
    _refuse_hyperparameters(cfg)

    # ---- Transport in. Nothing above this line touched the device.
    # Lane neural-pass26: the handle's resident parameter and gradient
    # buffers (`p_buf`, `g_buf`, n_total floats each, created once at
    # optimizer_resident_open) take the uploads; no buffer is created here.
    var rton = _step_timing_on()
    var rtk = Int(perf_counter_ns())
    # the uploads are raw host-pointer copies: measured on the M4, a fresh
    # 64 MB array uploads in 1.6-2.4 ms this way (only the process's first
    # upload pays ~9-20 ms), and the memcpy-plus-DMA stage took 4.3 ms
    # `isolated`: this call shares no process-wide state with a concurrent
    # call on another device (training/optimizer_multi_gpu.mojo runs one
    # rank thread per GPU through here at the same time). The pinned
    # transport stage (`_STAGE`) and the scratch pool (`AFN_SCRATCH`) are
    # one per process: two rank threads staging through the same pinned
    # halves upload each other's parameters, and a pool slot recreated by
    # one rank (the ranks' registries differ in length) frees the buffer the
    # other rank's kernels still read, on the wrong device's context (the
    # par-mlp two-GPU cell, 0.8.55 on 2x L40S; both arrived after 0.8.10,
    # whose two-GPU par-mlp read IDENTICAL). An isolated call takes the
    # plain copies and fresh scratch: transport and allocation only, the
    # same kernels on the same operands, so no bit moves.
    var piped = opt_pipe_on() and not isolated
    var up_p = (io & OPT_IO_UP_P) != 0
    var up_g = (io & OPT_IO_UP_G) != 0
    var down_p = (io & OPT_IO_DOWN_P) != 0
    var down_g = (io & OPT_IO_DOWN_G) != 0 and max_norm > Float32(0.0)
    if io != OPT_IO_ALL and (len(p_buf) < n_total or len(g_buf) < n_total):
        raise Error(
            String("mojolearn training: the parameter and gradient device buffers hold ")
            + String(len(p_buf)) + String(" and ") + String(len(g_buf))
            + String(" floats, the registry is ") + String(n_total)
        )
    if piped:
        # lane gap-train-utils: the two uploads through the pipelined
        # pinned stage (the PIPELINED TRANSPORT section above); a transport choice,
        # no bit moves. The in-order queue orders them before the step.
        if up_p or up_g:
            var up = PipeSegs()
            if up_p:
                up.add(0, 0, Int(param_ptr), n_total)
            if up_g:
                up.add(1, 0, Int(grad_ptr), n_total)
            opt_pipe_upload(ctx, p_buf, g_buf, up)
    else:
        if up_p:
            ctx.enqueue_copy(dst_buf=p_buf, src_ptr=param_ptr)
        if up_g:
            ctx.enqueue_copy(dst_buf=g_buf, src_ptr=grad_ptr)
        comptime if not TRAIN_OPT_PIPE_DOWN:
            ctx.synchronize()
    if negate:
        # maximize: the step reads -g (the sign bit, on the device)
        maximize_negate_device(ctx, g_buf, n_total)
    _step_timing_tick(ctx, rton, rtk, "resident.upload")

    # `denom_out` and `q_out` are written only under `MOJOLEARN_OPT_RECORD`.
    # The pointers are in the kernel signature either way, so the recording
    # and non-recording builds are ONE kernel with ONE signature; the SIZE
    # is what changes, and it is read off the same comptime flag the kernel
    # reads rather than guessed at here.
    var record_n = 1
    comptime if OPT_RECORD_INTERMEDIATES:
        record_n = n_total
    var ws_floats = identical_optimizer_workspace_floats(offsets)
    var denom_out: DeviceBuffer[DType.float32]
    var q_out: DeviceBuffer[DType.float32]
    var sumsq: DeviceBuffer[DType.float32]
    var norms: DeviceBuffer[DType.float32]
    var total_cell: DeviceBuffer[DType.float32]
    var out2: DeviceBuffer[DType.float32]
    var ws: DeviceBuffer[DType.float32]
    var sab_partials: DeviceBuffer[DType.float32]
    var pooled_scratch = not isolated
    comptime if not OPT_SCRATCH_POOL:
        pooled_scratch = False
    if pooled_scratch:
        # lane afn-optim: views of pooled buffers, created once per shape;
        # the step allocates nothing here.
        denom_out = afn_scratch_view(ctx, AFN_SF_DENOM, record_n)
        q_out = afn_scratch_view(ctx, AFN_SF_Q, record_n)
        sumsq = afn_scratch_view(ctx, AFN_SF_SUMSQ, n_tensors)
        norms = afn_scratch_view(ctx, AFN_SF_NORMS, n_tensors)
        total_cell = afn_scratch_view(ctx, AFN_SF_TOTAL, 1)
        out2 = afn_scratch_view(ctx, AFN_SF_OUT2, 2)
        ws = afn_scratch_view(ctx, AFN_SF_WS, ws_floats)
        sab_partials = afn_scratch_view(ctx, AFN_SF_SAB, SAB_CHUNKS)
    else:
        denom_out = ctx.enqueue_create_buffer[DType.float32](record_n)
        q_out = ctx.enqueue_create_buffer[DType.float32](record_n)
        sumsq = ctx.enqueue_create_buffer[DType.float32](n_tensors)
        norms = ctx.enqueue_create_buffer[DType.float32](n_tensors)
        total_cell = ctx.enqueue_create_buffer[DType.float32](1)
        out2 = ctx.enqueue_create_buffer[DType.float32](2)
        ws = ctx.enqueue_create_buffer[DType.float32](ws_floats)
        sab_partials = ctx.enqueue_create_buffer[DType.float32](SAB_CHUNKS)
    comptime if not TRAIN_OPT_PIPE_DOWN:
        if not piped:
            ctx.synchronize()

    _step_timing_tick(ctx, rton, rtk, "resident.small_buffers")
    var buf_initialized = List[Bool]()
    for j in range(n_tensors):
        buf_initialized.append(init_ptr.unsafe_load(j) != Int32(0))

    # ---- THE ONE CALL THAT COMPUTES ANYTHING. Everything above is
    # transport and everything below is transport.
    identical_optimizer_step(
        ctx,
        p_buf,
        g_buf,
        m_state,
        v_state,
        denom_out,
        q_out,
        sumsq,
        norms,
        total_cell,
        out2,
        ws,
        sab_partials,
        buf_initialized,
        offsets,
        cfg,
        t,
    )

    # ---- Transport out (the moments stay where the caller keeps them).
    # the downloads through the pinned stages too (a device-to-host-pointer
    # copy ran at about 3 GB/s here; the DMA into pinned memory and the
    # memcpy out together take a fifth of that)
    if negate:
        # back to the caller's sign (the clip scaled -g; -(-g c) = g c exactly)
        maximize_negate_device(ctx, g_buf, n_total)
    if down_p:
        # lane w703c: the parameters leave for the caller's host arrays: a computed NaN goes as the one NaN word on every
        # vendor (one launch over them, before their download; a step that keeps them in the slot launches none)
        publish_device_f32(ctx, Int(p_buf.unsafe_ptr()), n_total)
    _step_timing_tick(ctx, rton, rtk, "resident.device_step")
    if not down_p and not down_g:
        # everything stays on the device: the wait ends the entry (the
        # flags below are host words; the step's kernels are in order)
        ctx.synchronize()
        _step_timing_tick(ctx, rton, rtk, "resident.download")
    elif piped or (TRAIN_OPT_PIPE_DOWN and not isolated):
        var down = PipeSegs()
        if down_p:
            down.add(0, 0, Int(param_ptr), n_total)
        if down_g:
            down.add(1, 0, Int(grad_ptr), n_total)
        opt_pipe_download(ctx, p_buf, g_buf, down)
        _step_timing_tick(ctx, rton, rtk, "resident.download")
    elif opt_download_staged():
        if down_p:
            ctx.enqueue_copy(dst_buf=p_stage, src_buf=p_buf)
        if down_g:
            ctx.enqueue_copy(dst_buf=g_stage, src_buf=g_buf)
        ctx.synchronize()
        _step_timing_tick(ctx, rton, rtk, "resident.dma_down")
        # one copy out of the pinned stage on the calling thread (no host task
        # pool on a GPU install); a copy, no bit moves
        if down_p:
            _parallel_copy_out(param_ptr, p_stage.unsafe_ptr(), n_total)
        if down_g:
            _parallel_copy_out(grad_ptr, g_stage.unsafe_ptr(), n_total)
        _step_timing_tick(ctx, rton, rtk, "resident.memcpy_out")
    else:
        if down_p:
            ctx.enqueue_copy(dst_ptr=param_ptr, src_buf=p_buf)
        if down_g:
            ctx.enqueue_copy(dst_ptr=grad_ptr, src_buf=g_buf)
        ctx.synchronize()
        _step_timing_tick(ctx, rton, rtk, "resident.download")

    for j in range(n_tensors):
        var flag = Int32(0)
        if buf_initialized[j]:
            flag = Int32(1)
        init_ptr.unsafe_store(j, flag)

    info_ptr.unsafe_store(0, Float32(0.0))
    info_ptr.unsafe_store(1, Float32(0.0))
    info_ptr.unsafe_store(2, Float32(0.0))
    if max_norm > Float32(0.0):
        var h = ctx.enqueue_create_host_buffer[DType.float32](2)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=out2)
        ctx.synchronize()
        info_ptr.unsafe_store(0, Float32(1.0))
        info_ptr.unsafe_store(1, h.unsafe_ptr().unsafe_load(0))
        info_ptr.unsafe_store(2, h.unsafe_ptr().unsafe_load(1))
        _ = h^

    _ = denom_out
    _ = q_out
    _ = sumsq
    _ = norms
    _ = total_cell
    _ = out2
    _ = ws
    _ = sab_partials
    return n_total


def identical_optimizer_step_resident_host(
    ctx: DeviceContext,
    param_ptr: MutPointer[Float32, MutUntrackedOrigin],
    grad_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut m_state: DeviceBuffer[DType.float32],
    mut v_state: DeviceBuffer[DType.float32],
    mut p_buf: DeviceBuffer[DType.float32],
    mut g_buf: DeviceBuffer[DType.float32],
    mut p_stage: HostBuffer[DType.float32],
    mut g_stage: HostBuffer[DType.float32],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    init_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int,
    kind: Int,
    t: Int,
    nesterov: Int,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    momentum: Float32,
    dampening: Float32,
    max_norm: Float32,
    negate: Bool = False,
    isolated: Bool = False,
) raises -> Int:
    """The resident step with all four transfers (parameters and gradient
    up, parameters and the clipped gradient down): the entry every caller
    before lane fam2-neural used, unchanged in what it does. `negate` is
    `maximize=True`: the sign flip runs on the device gradient buffer inside
    the step (lane migrate-neural-2; the same exact XOR the host round trip
    `negate_through_device` ran, so the same bits)."""
    return identical_optimizer_step_resident_io(
        ctx, param_ptr, grad_ptr, m_state, v_state, p_buf, g_buf, p_stage, g_stage, offsets_ptr, init_ptr, info_ptr, n_tensors, kind, t, nesterov, lr, beta1, beta2, eps, weight_decay, momentum, dampening, max_norm, OPT_IO_ALL, negate, isolated,
    )


# ===========================================================================
# THE GLOBAL-NORM CLIP, ON ITS OWN
# ===========================================================================


def identical_clip_grad_norm_host(
    ctx: DeviceContext,
    grad_ptr: MutPointer[Float32, MutUntrackedOrigin],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int,
    max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Int:
    """`torch.nn.utils.clip_grad_norm_` at `norm_type = 2`, section 3 of the
    optimizer contract, from host memory. Returns `offsets[J]`.
    (`refuse_nonfinite` False: error_if_nonfinite=False, lane w642.)

    THE BUFFERS. Let `N = offsets[J]` and `J = n_tensors`.

        `grad_ptr`     N float32, READ AND WRITTEN IN PLACE
        `offsets_ptr`  J + 1 int32, ascending, `offsets[0] == 0`
        `info_ptr`     2 float32: `0` the pre-clip global norm, `1` the
                       clamped coefficient

    There is no `clip_ran` slot here, unlike the step's `info`, because
    reaching this function IS the clip running. `max_norm <= 0` is refused
    rather than treated as OFF, for the same reason: a caller who wanted no
    clipping would not call this.

    WHY THE ANSWER IS NOT `sqrt(sum of every square)`. The reference folds
    TWICE -- a per-tensor norm, then a norm over those (contract 3.1) -- and
    the flat spelling is a DIFFERENT number in float32. Both folds are
    delegated to `identical_gemm_into` at `m = n = 1`, `OP_NT`, so they
    inherit the v1 leaf partition, the balanced tree, the odd-tail carry and
    the GEMM's own three-vendor measurement at leg 11 (`144aa5b`). The
    per-tensor ORDER is the caller's `offsets` order and nothing else, which
    is why a registry stable across runs is what makes the number
    reproducible.

    **THE REFUSAL HERE IS PARTIAL AND THAT IS THE CERTIFIED ENTRY'S OWN
    STATEMENT, not something this wrapper introduces.**
    `identical_clip_grad_norm` refuses only the SCALAR `clip.total_norm`; a
    non-finite gradient element does reach that scalar through the sum of
    squares, so the case that matters for clipping is caught, but there is
    no whole-buffer device scan and a non-finite parameter is not this
    function's business at all. A device-side refusal pass is owed.

    **ONE SYNCHRONIZE PER TENSOR.** The certified entry waits after each
    tensor's GEMM to keep its sub-buffer views alive, so a model with many
    small tensors pays `J` round trips per clip. That is a real cost this
    lane has not priced and a batched launcher is owed; it is stated here
    because a caller choosing a parameter registry is the one who decides
    `J`.
    """
    if max_norm <= Float32(0.0):
        raise Error(
            String("mojolearn training: max_norm must be > 0, got ")
            + String(max_norm)
            + String("; this entry point IS the clip, and 'no clipping' is")
            + String(" spelled by not calling it (the optimizer step takes")
            + String(" max_norm <= 0 as OFF because it has another job)")
        )
    refuse_nonfinite_scalar(String("max_norm"), max_norm)
    var offsets = _offsets_from_ptr(offsets_ptr, n_tensors)
    var n_total = offsets[n_tensors]

    var grad = ctx.enqueue_create_buffer[DType.float32](n_total)
    ctx.enqueue_copy(dst_buf=grad, src_ptr=grad_ptr)
    ctx.synchronize()

    var sumsq = _scratch(ctx, AFN_SF_SUMSQ, n_tensors)
    var norms = _scratch(ctx, AFN_SF_NORMS, n_tensors)
    var total_cell = _scratch(ctx, AFN_SF_TOTAL, 1)
    var out2 = _scratch(ctx, AFN_SF_OUT2, 2)
    var ws = _scratch(ctx, AFN_SF_WS, identical_optimizer_workspace_floats(offsets))
    var sab_partials = _scratch(ctx, AFN_SF_SAB, SAB_CHUNKS)
    ctx.synchronize()

    # THE ONE CALL THAT COMPUTES ANYTHING.
    _ = identical_clip_grad_norm(
        ctx,
        grad,
        sumsq,
        norms,
        total_cell,
        out2,
        ws,
        sab_partials,
        offsets,
        max_norm,
        refuse_nonfinite,
    )

    ctx.enqueue_copy(dst_ptr=grad_ptr, src_buf=grad)
    var h = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=out2)
    ctx.synchronize()
    info_ptr.unsafe_store(0, h.unsafe_ptr().unsafe_load(0))
    info_ptr.unsafe_store(1, h.unsafe_ptr().unsafe_load(1))
    _ = h^
    _ = grad
    _ = sumsq
    _ = norms
    _ = total_cell
    _ = out2
    _ = ws
    _ = sab_partials
    return n_total


def identical_clip_grad_norm_addrs_host(
    ctx: DeviceContext,
    addrs: List[Int],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int,
    max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Int:
    """`identical_clip_grad_norm_host` from the caller's J tensors IN PLACE
    (lane/neural-net-experiment, 2026-09-30): `addrs[j]` is tensor j's
    float32 buffer, `offsets` its slice of the one device buffer as
    before. The J tensors are copied straight from their own memory into
    that buffer's sub-buffers and back, so the Python surface no longer
    packs them into one flat host array and unpacks it after (two host
    copies of every gradient per clip: the bench board's clip-grad-norm
    lane, 8 tensors of 2,097,152 values, spent most of its 25.7 ms on an
    MI325X outside the device). THE ONE CALL THAT COMPUTES ANYTHING is
    the same `identical_clip_grad_norm` over the same buffer with the
    same offsets, so the norm, the coefficient and every scaled value are
    the same bits."""
    if max_norm <= Float32(0.0):
        raise Error(
            String("mojolearn training: max_norm must be > 0, got ")
            + String(max_norm)
            + String("; this entry point IS the clip, and 'no clipping' is")
            + String(" spelled by not calling it (the optimizer step takes")
            + String(" max_norm <= 0 as OFF because it has another job)")
        )
    refuse_nonfinite_scalar(String("max_norm"), max_norm)
    var offsets = _offsets_from_ptr(offsets_ptr, n_tensors)
    if len(addrs) != n_tensors:
        raise Error(
            String("mojolearn training: clip_grad_norm_multi needs one address per tensor, got ")
            + String(len(addrs)) + String(" for ") + String(n_tensors)
        )
    var n_total = offsets[n_tensors]

    var grad = ctx.enqueue_create_buffer[DType.float32](n_total)
    # lane gap-train-utils: the J tensors through the pipelined pinned stage
    # (the PIPELINED TRANSPORT section above) and the batched clip (no per-tensor
    # waits); the same device buffer, offsets and launches, the same bits
    var piped = opt_pipe_on()
    var segs = PipeSegs()
    var spare = ctx.enqueue_create_buffer[DType.float32](1)
    if piped:
        for j in range(n_tensors):
            segs.add(0, offsets[j], addrs[j], offsets[j + 1] - offsets[j])
        opt_pipe_upload(ctx, grad, spare, segs)
    else:
        for j in range(n_tensors):
            var n_j = offsets[j + 1] - offsets[j]
            var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addrs[j])
            var view = grad.create_sub_buffer[DType.float32](offsets[j], n_j)
            ctx.enqueue_copy(dst_buf=view, src_ptr=src)
            _ = view^
        ctx.synchronize()

    var sumsq = _scratch(ctx, AFN_SF_SUMSQ, n_tensors)
    var norms = _scratch(ctx, AFN_SF_NORMS, n_tensors)
    var total_cell = _scratch(ctx, AFN_SF_TOTAL, 1)
    var out2 = _scratch(ctx, AFN_SF_OUT2, 2)
    var ws = _scratch(ctx, AFN_SF_WS, identical_optimizer_workspace_floats(offsets))
    var sab_partials = _scratch(ctx, AFN_SF_SAB, SAB_CHUNKS)

    # THE ONE CALL THAT COMPUTES ANYTHING.
    if piped:
        _ = identical_clip_grad_norm_batched(
            ctx, grad, sumsq, norms, total_cell, out2, ws, sab_partials, offsets, max_norm, refuse_nonfinite,
        )
        opt_pipe_download(ctx, grad, spare, segs)
    else:
        ctx.synchronize()
        _ = identical_clip_grad_norm(
            ctx,
            grad,
            sumsq,
            norms,
            total_cell,
            out2,
            ws,
            sab_partials,
            offsets,
            max_norm,
            refuse_nonfinite,
        )
        for j in range(n_tensors):
            var n_j = offsets[j + 1] - offsets[j]
            var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addrs[j])
            var view = grad.create_sub_buffer[DType.float32](offsets[j], n_j)
            ctx.enqueue_copy(dst_ptr=dst, src_buf=view)
            _ = view^
    _ = spare
    var h = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=out2)
    ctx.synchronize()
    info_ptr.unsafe_store(0, h.unsafe_ptr().unsafe_load(0))
    info_ptr.unsafe_store(1, h.unsafe_ptr().unsafe_load(1))
    _ = h^

    _ = grad
    _ = sumsq
    _ = norms
    _ = total_cell
    _ = out2
    _ = ws
    _ = sab_partials
    return n_total


def identical_clip_grad_norm_device(
    ctx: DeviceContext,
    mut tensors: List[DeviceBuffer[DType.float32]],
    offsets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_tensors: Int,
    max_norm: Float32,
    refuse_nonfinite: Bool = True,
) raises -> Int:
    """`identical_clip_grad_norm_addrs_host` on J tensors that already live on
    the device (lane vdf-linalg3, 2026-11-24: `clip_grad_norm_` given
    TrainDeviceArrays; training/dev_tensors_layers.mojo `train_clip_dev`):
    each tensor copied device-to-device into its slice of the one buffer, the
    SAME batched clip over the same buffer and offsets, each slice copied
    back device-to-device. Only the two info words come down. The same bits
    as the host-address entry. `refuse_nonfinite` False (lane w701b: a caller's
    CUDA / ROCm gradients with error_if_nonfinite=False): a non-finite norm
    scales them, and the publishing pass (core/device_nan_words.mojo) then runs
    over the one buffer before the copies back, as the host entry's runs over
    the host tensors; a finite clip can leave no NaN and launches none."""
    if max_norm <= Float32(0.0):
        raise Error(
            String("mojolearn training: max_norm must be > 0, got ")
            + String(max_norm)
            + String("; this entry point IS the clip, and 'no clipping' is")
            + String(" spelled by not calling it (the optimizer step takes")
            + String(" max_norm <= 0 as OFF because it has another job)")
        )
    refuse_nonfinite_scalar(String("max_norm"), max_norm)
    var offsets = _offsets_from_ptr(offsets_ptr, n_tensors)
    if len(tensors) != n_tensors:
        raise Error(
            String("mojolearn training: clip_grad_norm_multi needs one address per tensor, got ")
            + String(len(tensors)) + String(" for ") + String(n_tensors)
        )
    var n_total = offsets[n_tensors]
    var grad = ctx.enqueue_create_buffer[DType.float32](n_total)
    for j in range(n_tensors):  # driver-loop: over gradient tensors (device-to-device copies)
        var n_j = offsets[j + 1] - offsets[j]
        ctx.enqueue_copy(dst_buf=grad.create_sub_buffer[DType.float32](offsets[j], n_j),
                         src_buf=tensors[j].create_sub_buffer[DType.float32](0, n_j))
    var sumsq = _scratch(ctx, AFN_SF_SUMSQ, n_tensors)
    var norms = _scratch(ctx, AFN_SF_NORMS, n_tensors)
    var total_cell = _scratch(ctx, AFN_SF_TOTAL, 1)
    var out2 = _scratch(ctx, AFN_SF_OUT2, 2)
    var ws = _scratch(ctx, AFN_SF_WS, identical_optimizer_workspace_floats(offsets))
    var sab_partials = _scratch(ctx, AFN_SF_SAB, SAB_CHUNKS)
    # THE ONE CALL THAT COMPUTES ANYTHING (the host-address entry's batched form).
    var coef = identical_clip_grad_norm_batched(
        ctx, grad, sumsq, norms, total_cell, out2, ws, sab_partials, offsets, max_norm, refuse_nonfinite,
    )
    comptime if NAN_CANON_ON:
        # (an infinite norm's coefficient is 0 and a NaN one's NaN: `clip_finish_kernel`)
        if not refuse_nonfinite and not (coef > Float32(0.0)):
            device_nan_words(ctx, Int(grad.unsafe_ptr()), n_total)
    for j in range(n_tensors):  # driver-loop: over gradient tensors (device-to-device copies)
        var n_j = offsets[j + 1] - offsets[j]
        ctx.enqueue_copy(dst_buf=tensors[j].create_sub_buffer[DType.float32](0, n_j),
                         src_buf=grad.create_sub_buffer[DType.float32](offsets[j], n_j))
    var h = ctx.enqueue_create_host_buffer[DType.float32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=out2)
    ctx.synchronize()
    info_ptr.unsafe_store(0, h.unsafe_ptr().unsafe_load(0))
    info_ptr.unsafe_store(1, h.unsafe_ptr().unsafe_load(1))
    _ = h^
    _ = grad
    _ = sumsq
    _ = norms
    _ = total_cell
    _ = out2
    _ = ws
    _ = sab_partials
    return n_total


# ===========================================================================
# THE CROSS-ENTROPY LOSS
# ===========================================================================


def identical_ce_admit_call(reduction: Int, want_grad: Int, n_rows: Int) raises:
    """The call-shape refusals `identical_ce_loss_host` runs first, in its
    words; shared with `samba_head_loss_host` so there is one copy."""
    if reduction != REDUCTION_NONE:
        if reduction != REDUCTION_SUM and reduction != REDUCTION_MEAN:
            raise Error(
                String("mojolearn training: reduction must be 0 (none), 1")
                + String(" (sum) or 2 (mean), got ")
                + String(reduction)
            )
    if want_grad != 0 and reduction == REDUCTION_NONE:
        raise Error(
            String("mojolearn training: REDUCTION_NONE has no backward")
            + String("; ask for a gradient with")
            + String(" reduction 'sum' or 'mean'")
        )
    if n_rows < 1:
        raise Error(
            String("mojolearn training: n_rows must be at least 1, got ")
            + String(n_rows)
        )


# ---- per-call overhead of the CE host entry (lane neural-pass138, 2026-10-02)
# The board's cross-entropy cell (logits 8,192 x 8,192, mean, the gradient)
# read 516 ms on the L40S against torch eager's 7.5 ms. Besides the PCIe
# copies the host contract needs (256 MB of logits up, 256 MB of dlogits
# down), this entry built a host `List` mirror of ALL the logits by
# appending them ONE AT A TIME (67,108,864 appends, with the List's
# regrowth copies) only to hand it to `ce_refuse_inputs`, whose non-finite
# scan and targets walk `identical_ce_forward_into` then ran AGAIN on the
# device as its first statement (`ce_refuse_device_inputs`, DEVIATION 2514
# step 2, which also retired the same mirror from the LM step). The mirror
# is gone: the shape refusal runs here, the scan and the targets walk run
# once, on the device, with the oracle's messages (loss_check clause (f)
# asserts the device message EQUALS the host one), and dlogits come down
# through `core/staged_download.mojo::download_f32_into` (pooled pinned
# stages; MOJOLEARN_DOWNLOAD_STAGE=0 is the raw copy). A NaN or a bad target
# is now refused after the upload instead of before it, still before any
# recorded stage; nothing is written to the caller's outputs on a refusal.
# The A/B switch back to the mirror is removed (lane gap-neural-overhead2).
# No bit moves: the same kernels read the same uploaded bytes.
comptime _CE_STAGE_POOL = "MojolearnDownloadStagesTrainingIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnDownloadStagesTrainingFastV1"
# The N * V device buffers of the host entry (logits, dlogits, shift, expo,
# weights, the smoothing logp) and the GEMM workspace are kept between calls
# in this pool (core/device_pool.mojo, lane gap-neural-overhead2) instead of
# allocated and freed per call. Every kernel writes each cell of its output
# before any read (ce_shift_exp, ce_logp, ce_weights, ce_dlogits store every
# cell, ignored rows included), the logits are uploaded whole, and the
# workspace is gated dirty-safe (`identical_ce_workspace_max_floats`): a
# buffer's previous words never reach a result. Storage only: no bit moves.
comptime _CE_DEV_POOL = "MojolearnDevPoolCeIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnDevPoolCeFastV3"


#: lane fam-neural (2026-10-04): THE LOGITS GO UP THROUGH THE PIPELINED
#: PINNED STAGE. The host entry copied N * V logits (256 MB at the board's
#: 8,192 x 8,192 cell) from the caller's pageable memory in one raw copy;
#: the gradient already comes down through pooled pinned stages. IDENTICAL
#: now sends the logits through the optimizer's two-half pinned stage
#: (`opt_pipe_upload`: the copy into one half overlaps the DMA out of the
#: other) wherever that pipeline is on (`opt_pipe_on`: NVIDIA and AMD by
#: default, MOJOLEARN_OPT_PIPE forces either) and the tensor is at least one
#: chunk. The same bytes into the same device buffer: no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_CE_PIPE_UP_OFF (old path, no A/B recorded) and the MOJOLEARN_IDN_ALL_OFF term (old path; owner elsewhere)
# deleted 2026-11-15 by lane/expdel2-31-neural; code recoverable at 51b81017d7.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CE_PIPE_UP_OFF.patch
from autograd.neural_fast_nvamd import NF_CE_PIPE_UP  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime IDN_CE_PIPE_UP = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_CE_PIPE_UP)


def identical_ce_loss_host(
    ctx: DeviceContext,
    loss_ptr: MutPointer[Float32, MutUntrackedOrigin],
    # None under SUM/MEAN when the caller has no row buffer (row N118, as in
    # `identical_ce_loss_dev` and `ce_loss_host_into`): the rows are then not
    # written; `identical_ce_loss_resident` takes the Optional as it is.
    row_ptr: Optional[MutPointer[Float32, MutUntrackedOrigin]],
    dlogits_ptr: MutPointer[Float32, MutUntrackedOrigin],
    logits_ptr: MutPointer[Float32, MutUntrackedOrigin],
    targets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_rows: Int,
    vocab: Int,
    ignore_index: Int,
    reduction: Int,
    num_items: Int,
    want_grad: Int,
    label_smoothing: Float32,
) raises -> Int:
    """`mojolearn.identical.loss.ce.fp32.v1` from host memory. Returns
    `count`, the number of rows whose target is not `ignore_index`.

    THE BUFFERS. Let `N = n_rows` and `V = vocab`.

        `loss_ptr`     1 float32, WRITTEN when `reduction != 0`. Left
                       `+0.0` under `REDUCTION_NONE`, where the certified
                       forward returns before seam L13 and there is no
                       scalar to write.
        `row_ptr`      N float32, WRITTEN on every call when present: the
                       per-row loss before any reduction. This is the only
                       output under `REDUCTION_NONE`; None (SUM or MEAN only)
                       skips the rows.
        `dlogits_ptr`  N * V float32, WRITTEN only when `want_grad != 0`.
                       May be any one-element buffer otherwise.
        `logits_ptr`   N * V float32, READ, row-major
        `targets_ptr`  N int32, READ

    `reduction` is 0 NONE, 1 SUM, 2 MEAN. `num_items` below 1 means "not
    supplied", which is the MEAN arm's own default. `label_smoothing` is the
    contract's `eps` and **`eps == 0` selects a DIFFERENT KERNEL rather than
    a bit-inert branch** (contract 6.2(c), DEVIATION 1155); it is not a knob
    that quietly does nothing at its default.

    **THE FORWARD AND THE BACKWARD ARE ONE CALL, AND THAT IS NOT PACKAGING.**
    `identical_ce_backward_into` reads `expo` and `denom`, the buffers the
    forward wrote, and RECOMPUTES NOTHING: a second spelling of the softmax
    is a second thing that can be wrong. Two separate host entries would
    have to either recompute the forward or hand its intermediates back to
    Python, and this surface does neither. So `want_grad` is a flag on one
    call.

    **`REDUCTION_NONE` HAS NO BACKWARD** and `want_grad` is refused with it
    (contract section 11): a per-row upstream vector adds a product per cell
    whose placement, before or after seam L16's division, is a real decision
    with two different answers, and this lane has no caller for it.

    `count` IS A HOST INTEGER AND IT IS `ce_count`'s (contract 5.5).
    Counting the unignored rows on device would be exact and order-free and
    perfectly legal, and v1 keeps it on the host so that `ce_divisor` -- the
    ONE producer of the quantity the forward and the backward must agree
    about -- stays testable with no GPU present. This wrapper calls
    `ce_count`, it does not re-derive the number, and it returns it so a
    caller can see the divisor it got.

    WHAT THIS FILE ALLOCATES, and at the shipped Llama-3 vocabulary it is
    the dominant cost of the call. `shift` and `expo` are `N * V` floats
    each; `weights` and `dlogits` add two more when `want_grad` is set; the
    smoothing path adds a third `N * V` for `logp`. At `V = 128256` each of
    those is 513 KB per row. The forward is ROW INDEPENDENT through seam L11
    -- only L12 folds over `N`, and it folds `[N]` floats and not `[N, V]`
    -- so a caller who cannot afford the residency splits the ROWS, calls
    per chunk and concatenates, and under `REDUCTION_NONE` the answer is
    bit-identical to the unsplit call.

    THE REFUSALS RUN ON THE DEVICE (lane neural-pass138). The host `List`
    mirror of `logits` this entry built for `ce_refuse_inputs` is gone (the
    block comment above this function); the shape third runs here and the
    non-finite scan and the targets walk are `identical_ce_forward_into`'s
    first statement, with the oracle's messages.
    """
    identical_ce_admit_call(reduction, want_grad, n_rows)

    var cfg = CeConfig(vocab, ignore_index, reduction, label_smoothing, num_items)

    # The targets as a host List (N int32: one memcpy), for `ce_count`.
    var h_targets = List[Int32](unsafe_uninit_length=n_rows)
    unsafe_memcpy(dest=h_targets.unsafe_ptr(), src=targets_ptr, count=n_rows)
    # The shape third of `ce_refuse_inputs` here, before any buffer is
    # sized from N * V; the non-finite scan and the targets walk are the
    # first statement of `identical_ce_forward_into`
    # (`ce_refuse_device_inputs`: the oracle's shape check, scan order,
    # first index and message, gated equal by loss_check clause (f)), and
    # they run before any recorded stage.
    ce_refuse_shape(n_rows, n_rows * vocab, cfg)
    var count = ce_count(h_targets, ignore_index)
    _ = h_targets^

    var cells = n_rows * vocab

    # ---- Transport in.
    var logits = pool_take[_CE_DEV_POOL](ctx, cells)
    var targets = ctx.enqueue_create_buffer[DType.int32](n_rows)
    var ce_piped = False
    comptime if IDN_CE_PIPE_UP:
        ce_piped = opt_pipe_on() and cells >= opt_pipe_floats()
    if ce_piped:
        var ce_segs = PipeSegs()
        var ce_spare = ctx.enqueue_create_buffer[DType.float32](1)
        ce_segs.add(0, 0, Int(logits_ptr), cells)
        opt_pipe_upload(ctx, logits, ce_spare, ce_segs)
        _ = ce_spare^
    else:
        ctx.enqueue_copy(dst_buf=logits, src_ptr=logits_ptr)
    ctx.enqueue_copy(dst_buf=targets, src_ptr=targets_ptr)
    ctx.synchronize()

    var grad_cells = 1
    if want_grad != 0:
        grad_cells = cells
    var dlogits = pool_take[_CE_DEV_POOL](ctx, grad_cells)
    identical_ce_loss_resident[_CE_DEV_POOL](
        ctx, loss_ptr, row_ptr, dlogits, logits, targets, n_rows, count,
        reduction, want_grad, cfg,
    )
    if want_grad != 0:
        download_f32_into[_CE_STAGE_POOL](ctx, dlogits, cells, dlogits_ptr)
    # every use of both is behind the download's (or the resident body's
    # final) synchronize
    pool_give[_CE_DEV_POOL](logits^)
    pool_give[_CE_DEV_POOL](dlogits^)
    _ = targets^
    return count


def identical_ce_loss_dev(
    ctx: DeviceContext,
    loss_ptr: MutPointer[Float32, MutUntrackedOrigin],
    row_ptr: Optional[MutPointer[Float32, MutUntrackedOrigin]],
    mut dlogits: DeviceBuffer[DType.float32],
    mut logits: DeviceBuffer[DType.float32],
    targets_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_rows: Int,
    vocab: Int,
    ignore_index: Int,
    reduction: Int,
    num_items: Int,
    want_grad: Int,
    label_smoothing: Float32,
) raises -> Int:
    """lane fam2-neural: `identical_ce_loss_host` with the logits ALREADY ON
    THE DEVICE and the gradient LEFT THERE (`logits` N * V floats; `dlogits`
    N * V floats when `want_grad != 0`, else any buffer of at least one):
    that entry's refusals, `ce_count` and resident call, in its order, minus
    the N * V upload and the N * V download (256 MB each way at the board's
    8,192 x 8,192). The targets (N int32), the row losses and the loss
    scalar cross as before. The same device calls on the same values: no
    bit moves. Returns `count`."""
    identical_ce_admit_call(reduction, want_grad, n_rows)
    var cfg = CeConfig(vocab, ignore_index, reduction, label_smoothing, num_items)
    var h_targets = List[Int32](unsafe_uninit_length=n_rows)
    unsafe_memcpy(dest=h_targets.unsafe_ptr(), src=targets_ptr, count=n_rows)
    ce_refuse_shape(n_rows, n_rows * vocab, cfg)
    var count = ce_count(h_targets, ignore_index)
    _ = h_targets^
    var cells = n_rows * vocab
    if len(logits) < cells or (want_grad != 0 and len(dlogits) < cells):
        raise Error("mojolearn training: the device logits or gradient buffer is smaller than N * V")
    var targets = ctx.enqueue_create_buffer[DType.int32](n_rows)
    ctx.enqueue_copy(dst_buf=targets, src_ptr=targets_ptr)
    ctx.synchronize()
    identical_ce_loss_resident[_CE_DEV_POOL](
        ctx, loss_ptr, row_ptr, dlogits, logits, targets, n_rows, count,
        reduction, want_grad, cfg,
    )
    _ = targets^
    return count


def _ce_buf[pool: StaticString](ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.float32]:
    """A pooled buffer when `pool` names one, else a fresh allocation (the
    resident callers `samba_head_loss_host` and the MLP head keep theirs)."""
    comptime if pool == "":
        return ctx.enqueue_create_buffer[DType.float32](n)
    return pool_take[pool](ctx, n)


def _ce_ret[pool: StaticString](var b: DeviceBuffer[DType.float32]) raises:
    comptime if pool == "":
        _ = b^
        return
    pool_give[pool](b^)


def identical_ce_loss_resident[pool: StaticString = ""](
    ctx: DeviceContext,
    loss_ptr: MutPointer[Float32, MutUntrackedOrigin],
    row_ptr: Optional[MutPointer[Float32, MutUntrackedOrigin]],
    mut dlogits: DeviceBuffer[DType.float32],
    mut logits: DeviceBuffer[DType.float32],
    mut targets: DeviceBuffer[DType.int32],
    n_rows: Int,
    count: Int,
    reduction: Int,
    want_grad: Int,
    cfg: CeConfig,
) raises:
    """The device half of `identical_ce_loss_host` (lane/py-lm, 2026-09-28),
    moved here unchanged so that a caller whose `logits` are already on the
    device (`samba_head_loss_host`) runs the SAME calls in the SAME order
    without a download and an upload in between. `logits` and `targets` are
    the uploaded inputs; `dlogits` (N * V floats when `want_grad != 0`, else
    one) is written ON THE DEVICE and left there for the caller. `row_ptr`
    and `loss_ptr` are written on the host exactly as before. The caller has
    already run the refusals and `ce_count`."""
    var vocab = cfg.vocab
    var cells = n_rows * vocab
    var smoothing = cfg.smoothing_is_spelled()
    var smooth_cells = 1
    var smooth_rows = 1
    if smoothing:
        smooth_cells = cells
        smooth_rows = n_rows

    var max_v = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var shift = _ce_buf[pool](ctx, cells)
    var expo = _ce_buf[pool](ctx, cells)
    var denom = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var logdenom = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var logp_target = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var nll = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var logp = _ce_buf[pool](ctx, smooth_cells)
    var logp_sum = ctx.enqueue_create_buffer[DType.float32](smooth_rows)
    var smooth = ctx.enqueue_create_buffer[DType.float32](smooth_rows)
    var row = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var total = ctx.enqueue_create_buffer[DType.float32](1)
    var loss = ctx.enqueue_create_buffer[DType.float32](1)

    # THE ONES VECTOR IS THE ORACLE'S OWN, NOT A LOOP WRITTEN HERE. A wrong
    # value is a wrong answer with no symptom, because any vector produces a
    # plausible weighted sum.
    var ones_n = identical_ce_ones_floats(n_rows, vocab)
    var h_ones = ce_ones(ones_n)
    var ones = ctx.enqueue_create_buffer[DType.float32](ones_n)
    ctx.enqueue_copy(dst_buf=ones, src_ptr=h_ones.unsafe_ptr())

    # THE WORKSPACE COMES FROM THE CERTIFIED SIZER, NEVER FROM A GUESS.
    var ws = _ce_buf[pool](
        ctx, identical_ce_workspace_max_floats(n_rows, vocab, reduction)
    )
    ctx.synchronize()

    # ---- THE CALLS THAT COMPUTE ANYTHING.
    identical_ce_forward_into(
        ctx,
        max_v,
        shift,
        expo,
        denom,
        logdenom,
        logp_target,
        nll,
        logp,
        logp_sum,
        smooth,
        row,
        total,
        loss,
        logits,
        targets,
        ones,
        ws,
        n_rows,
        count,
        cfg,
    )

    var grad_cells = 1
    if want_grad != 0:
        grad_cells = cells
    var weights = _ce_buf[pool](ctx, grad_cells)
    if want_grad != 0:
        # Enqueued behind the forward on the SAME context, which MAX runs in
        # order, so `expo` and `denom` are the forward's own values by the
        # time the weights kernel reads them. A second context or a second
        # stream would break that, and would be a change to the certified
        # entry's contract rather than to this file.
        identical_ce_backward_into(
            ctx,
            weights,
            dlogits,
            expo,
            denom,
            logp,
            targets,
            n_rows,
            count,
            cfg,
        )
    ctx.synchronize()

    # ---- Transport out.
    # Lane ne3-c-blocks-embedding (row N118): no `row_ptr` (None: SUM or
    # MEAN, admitted by the binding) skips the per-row download; the rows are
    # still computed, so no stage and no bit changes. Optional, because a
    # `Pointer` is never null.
    if row_ptr:
        ctx.enqueue_copy(dst_ptr=row_ptr.value(), src_buf=row)
    if reduction != REDUCTION_NONE:
        ctx.enqueue_copy(dst_ptr=loss_ptr, src_buf=loss)
    ctx.synchronize()
    if reduction == REDUCTION_NONE:
        loss_ptr.unsafe_store(0, Float32(0.0))

    _ = h_ones^
    _ = max_v
    _ = denom
    _ = logdenom
    _ = logp_target
    _ = nll
    _ = logp_sum
    _ = smooth
    _ = row
    _ = total
    _ = loss
    _ = ones
    # every use is behind the synchronize above
    _ce_ret[pool](shift^)
    _ce_ret[pool](expo^)
    _ce_ret[pool](logp^)
    _ce_ret[pool](ws^)
    _ce_ret[pool](weights^)
