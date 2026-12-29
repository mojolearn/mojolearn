# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device cross-entropy of profile `mojolearn.identical.loss.ce.fp32.v1`.

**THIS BANNER WAS FALSE AND IS CORRECTED. COMPILED, RUN AND GATED ON ONE
DEVICE.** Until 2026-08-31 this header read "THIS FILE HAS NEVER BEEN COMPILED
AND HAS NEVER BEEN EXECUTED", and added that no GPU had run a kernel from it,
no gate had ever failed against it, and no sabotage arm had ever been built.
**Commit `ecd1a436` is the first execution of this file together with
`loss_check.mojo`, `loss_fixture.mojo` and `loss_oracle.mojo`**, and it
falsified every clause: six clauses passed, 24 cases and 61,925 cells matched
the oracle BITWISE, and clause (f) MEASURED a real defect here, that this file
never called `ce_refuse_inputs` so a planted NaN reached 40 recorded cells. The
refusal was added at `b90f52ab` (DEVIATION 1495) and calls the oracle's own
function. Written by the training lane, DEVIATIONS 1150-1169. The contract is
`training/IDENTICAL_LOSS_CONTRACT.md`; the answer is
`training/checks/loss_oracle.mojo`, bit for bit.

**WHAT IS STILL UNPAID: THE OTHER TWO VENDORS.** Everything above was measured
on one device.

WHAT IS OWED
------------
  - ~~`training/checks/loss_check.mojo` and
    `training/checks/loss_fixture.mojo` DO NOT EXIST, so every sabotage
    switch below has never been compiled, let alone shown to fail a gate.~~
    **Both exist and both ran, `ecd1a436`.** The sabotage arms were compiled
    and fired there, and firing them is what corrected DEVIATION 1490, where
    the assertion about `L_MAX_SEED_ZERO`'s inert case had the claim inverted.
    A switch that has never fired is still a comment; these have fired on one
    device and on no other.
  - `pinned_block_fmax` below is a LOCAL fold (DEVIATION 1165). The clean fix
    is to give `core/pinned_reduce.mojo::pinned_block_max` `identical_fmax`
    as its combine step, which is `portable_fmaxf`'s own suggestion and that
    file's owner's call. The transformer lane's S14 wants the identical edit,
    so two lanes now want it once. Contract OWED item 3.
  - `neg_by_bits` and `refuse_nonfinite` are imported from
    `loss_oracle.mojo` rather than copied, but both belong in
    `checks/numerics.mojo`. Contract OWED items 1 and 2.
  - No card is emitted from here. `core/identity_trace.mojo` recording is the
    check file's job and the check file does not exist.
  - No performance number exists and contract section 11 forbids quoting one.

ONE SOURCE, THREE VENDORS, AND NO `if apple` ANYWHERE
------------------------------------------------------
`[[always-gpu-agnostic]]`. There is not one branch on a vendor in this file
and there is not one place where there could be. The only place a column is
consulted at all is `_ce_max_tpb`, which resolves a BLOCK SIZE, and the block
size is a SCHEDULING row here for a reason that is structural rather than
promised:

  1. **The row maximum's fold shape is FREE.** `identical_fmax` is
     commutative and associative over all of Float32 including both zeros and
     NaN (`portable_fmaxf`'s docstring, DEVIATION 825), so a halving fold of
     any width returns the same bits. Contract 5.1.
  2. **Every other reduction in this profile is ROUTED to gemm v1**, whose
     `(L, P)` come from the contraction length and the two profile constants
     and from nothing else (`contract_leaf_size`, gemm contract section 6).
     No block size, no grid shape, no occupancy and no lane width can reach
     them. Contract 5.3 and 7.2.
  3. **Everything else is elementwise.** One thread owns one cell, reads it,
     and writes it. There is no cross-thread float anywhere outside (1).

So `checks/kernel_matrix.mojo` is consulted for the one thing it is for --
`column_max_block_size`, the vendor's dispatch cap, which the portable
baseline column exposed as a real limit on 2026-08-21 -- and for
`IDENTITY_FLOOR_BLOCK`, so that a `NUMERIC_IDENTICAL` build launches ONE
geometry on every vendor the way `block_size_for` does. DEVIATION 1168. A
vendor divergence in this lane would be a kernel-matrix ROW, never an inline
branch, and today there is no such row because there is no such divergence.

WHAT `NUMERIC_FAST` DOES HERE
------------------------------
Everything, with the pins compiled away. `ftz` becomes the identity,
`identical_exp` / `identical_log` / `identical_div` / `identical_fmax` become
the stdlib's device paths, and `identical_mul` becomes a plain product. The
kernels, the launches, the routing and the geometry are UNCHANGED -- so FAST
is a correct cross-entropy, it is the same code on the same path (not dead
code and not a separate kernel), and it makes no identity claim at all.

`[[mojo-buffer-freed-at-last-use]]`: every launcher here is the `_into` form.
It enqueues and returns. The CALLER owns every buffer -- including the ones
vector and the workspace -- and must keep every one of them alive past its
own `ctx.synchronize()`. A buffer created in a caller's frame is dead at its
`.unsafe_ptr()`, so a training step that allocates a workspace, calls one of
these, and returns without waiting has freed the workspace before the kernel
ran. There is deliberately no synchronizing form, because a training step
chains many of these and one wait per stage is the wrong shape.
"""

from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast, stack_allocation
from std.os import getenv
from std.sys.compile import is_defined
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer, DeviceContext
# DEVIATION 2630: the step phase timers and counters (core/step_phase.mojo;
# compiled only under -D MOJOLEARN_STEP_PHASE_TIMERS=1).
from core.step_phase import (
    step_count_d2h,
    step_count_host_alloc,
    step_count_launch,
    step_count_sync,
)
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_exp,
    identical_fmax,
    identical_log,
    identical_mul,
    identical_mul_add,
)
from checks.kernel_matrix import (
    IDENTITY_FLOOR_BLOCK,
    TARGET_COLUMN,
    column_max_block_size,
)
from gemm.neural_dispatch import (
    identical_gemm_into,
    identical_gemm_workspace_max_floats,
)
from gemm.contract import OP_NN, contract_leaf_size, contract_leaf_count
# R6: the tuned kernel's per-step seam (ftz(fma_rn(a, b, acc)) in the column's
# own spelling) and the neural-profile flag the row fold refuses.
from gemm.checks.gemm_identical import _tuned_step
from gemm.experiments.neural_profile import NEURAL_PROFILE_CHANGED
from core.device_scan import (
    device_classify_nonfinite,
    device_first_nonfinite,
)
from training.checks.loss_contract import (
    CE_NEG_INF_BITS,
    CeConfig,
    REDUCTION_NONE,
    ce_divisor,
    ce_nonfinite_message,
    ce_one_minus_eps,
    ce_refuse_shape,
    ce_refuse_targets,
    ce_smoothing_targets,
    neg_by_bits,
)


# ===========================================================================
# THE FAULT ARMS (contract 10.1)
# ===========================================================================
# Each one is a specific way to get a clause wrong that a plausible
# implementation could reach by accident, and each exists so a gate can be
# SHOWN to fail. They are source patches, `training/checks/sabotage/loss_*.patch`,
# listed with `training/checks/loss_check.mojo` in
# tools/identity_lanes/neural.checks; nothing of them is compiled here. The
# inputs each one cannot move are in loss_check.mojo's `arm_expectation`.
#
# The folds this file routes to the GEMM (L4, L9, L12) are faulted by the
# GEMM's own patches.

# TOMBSTONE: MOJOLEARN_LOSS_SABOTAGE_REDUCE_SERIAL (sabotage arm, contract
# 5.4) retired 2026-10-21 by lane debt-block-per-n: it folded the n_rows
# per-row losses in ONE thread of one block, the forbidden serial shape on a
# GPU path. The batch fold's other witnesses (the gemm switches through this
# lane's entry points) remain. Code recoverable at 28b8ed11b.
# Restore: git apply experiments/removed/MOJOLEARN_LOSS_SABOTAGE_REDUCE_SERIAL.patch; record in docs/TOMBSTONES.md.

# NN52: default OFF. Reuse each probability in its gradient consumer while
# retaining both output stores and the L14/L16 rounding seams. This is a
# memory/launch experiment for every row/vocabulary size, never a board route.
# Compilation, four-column identity, task quality and full-model A/B are pending.
# L11 (2026-10-07): NN52's define is retired; NI33's
# MOJOLEARN_IDN_CE_GRAD_FUSED selects the same fused kernel below.


# ===========================================================================
# THE ONE SCHEDULING ROW (DEVIATION 1168)
# ===========================================================================

#: SCHEDULING. What this lane would like a block to be, before the column's
#: cap and the identity floor are applied. 256 is `FLAT_TPB`'s value in
#: `gemm_identical.mojo` and is chosen for the same non-reason: it is what
#: fits, it has never been measured here, and **do not read it as evidence
#: that it is optimal anywhere.** `lib_block_size`'s docstring makes exactly
#: this disclaimer about its own uniform rows.
comptime CE_TPB_WANT = 256


def _ce_max_tpb[column: Int]() -> Int:
    """Threads per block, resolved the way
    `checks/kernel_matrix.mojo::block_size_for` resolves its own.

    SCHEDULING, and the module docstring's three structural facts are why: it
    changes which thread does which work and never what is added to what.

    Two bounds, both from the kernel matrix and neither from a vendor branch:

      - **the identity floor.** Under `NUMERIC_IDENTICAL` the block is capped
        at `IDENTITY_FLOOR_BLOCK` so every column launches ONE geometry, the
        gate `block_size_for` grew on 2026-08-22 after an audit found
        IDENTITY_PATHS row 3 closed at the runtime REPORT and open at the
        comptime accessor the kernels actually compile against. This lane
        does not strictly need it -- the max fold is associative and
        everything else is elementwise -- and it is applied anyway, because
        "this particular fold does not care" is exactly the reasoning that
        put the hole in `block_size_for` in the first place.
      - **the vendor's dispatch cap**, `column_max_block_size`. Slack on all
        three founding columns (their caps are 1024), and NOT slack on the
        portable-baseline column, which guarantees only 128 invocations per
        workgroup and exposed the omission on its first run.

    `[[mojotrees-code-not-source-of-truth]]`: none of this has been measured.
    """
    comptime want = CE_TPB_WANT
    comptime identical = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    comptime floored = (
        IDENTITY_FLOOR_BLOCK if identical
        and IDENTITY_FLOOR_BLOCK < want else want
    )
    comptime hard = column_max_block_size(column)
    return floored if floored < hard else hard


#: The resolved block. Every kernel below is launched at exactly this width
#: and `pinned_block_fmax` is instantiated at it.
comptime CE_TPB = _ce_max_tpb[TARGET_COLUMN]()


# ===========================================================================
# THE ONE CROSS-THREAD FLOAT OPERATION IN THIS FILE (DEVIATION 1165)
# ===========================================================================


@always_inline
def pinned_block_fmax[block_size: Int](value: Float32) -> Float32:
    """A block-wide maximum whose combine step is `identical_fmax`.

    Contract 5.1. **DEVIATION 1165, and it is a DEBT rather than a design.**
    `core/pinned_reduce.mojo::pinned_block_max` already has this shape and
    the wrong combine -- a plain `other > red[tid]` compare (:159-190), which
    is precisely the spelling IDENTITY_PATHS row 13 closed everywhere else --
    and its own block comment (:145-155) says a caller whose inputs can carry
    `+-0.0` or NaN must state why before using it. **An attention or
    cross-entropy row cannot say why**, which is `portable_fmaxf`'s docstring
    verbatim. That docstring also names the fix: *"The clean fix is to give
    that fold this function as its combine step, which is the block's owner's
    call and not this file's."* The transformer lane's S14 wants the same
    edit. Contract OWED item 3.

    THE CONTRACT, and it is `pinned_block_sum`'s own:
      - EVERY thread of the block must call this. Threads with no data pass
        `-inf` (`_ce_neg_inf()`), which is the true identity of
        `identical_fmax` on a NaN-free row -- `_total_order_key(-inf)` is
        `0x007FFFFF`, strictly below the key of every finite value, and
        contract section 8 refuses a NaN input.
      - Only thread 0's return value is meaningful.
      - `block_size` must be a power of two.
      - The trailing `barrier()` protects the slab so back-to-back calls in
        one kernel are safe.

    **NO MODE GATE, and that is a real difference from `pinned_block_sum`.**
    `identical_fmax` is itself mode-gated, so this fold inherits both arms
    from it. Under FAST the combine is the stdlib `max`, whose signed-zero
    answer is the vendor's own (row 39 measured `-0.0` on Apple against
    `+0.0` on NVIDIA and AMD), and the FAST arm therefore makes no claim.

    **THE FOLD SHAPE IS FREE AND THE HALVING TREE HERE IS NOT PART OF THE
    CONTRACT.** A two-pass launch, an atomic, a warp shuffle or a different
    width would all be legal and would all return the same bits, because the
    combine is exactly commutative and associative. Contract clause (d)'s
    gate is what turns that from a claim into a measurement, and it is not
    written.
    """
    var tid = Int(thread_idx.x)
    var red = stack_allocation[
        block_size,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    red[unsafe_offset=tid] = value
    barrier()
    var step = block_size // 2
    while step > 0:
        if tid < step:
            var other = red[unsafe_offset=tid + step]
            red[unsafe_offset=tid] = identical_fmax(red[unsafe_offset=tid], other)
        barrier()
        step //= 2
    var total = red[unsafe_offset=0]
    barrier()
    return total


@always_inline
def _ce_neg_inf() -> Float32:
    """`-inf` by bits. Contract 5.1's seed, and `pinned_block_fmax`'s
    identity element."""
    return bitcast[DType.float32](CE_NEG_INF_BITS)


@always_inline
def _ce_neg(x: Float32) -> Float32:
    """Seams L7 and L10's negation.

    It is `loss_oracle.mojo::neg_by_bits`, IMPORTED rather than
    copied so the host and the device cannot come to two opinions about what
    negation is. DEVIATION 1154, contract 4.3.
    """
    return neg_by_bits(x)


# ===========================================================================
# K1: THE ROW MAXIMUM (seam L1, contract 5.1)
# ===========================================================================


def ce_row_max_kernel[
    BLOCK: Int
](
    max_out: MutPointer[Float32, MutAnyOrigin],
    logits: MutPointer[Float32, MutAnyOrigin],
    vocab_in: Int32,
):
    """`max_out[row]` for one row, one block per row.

    `block_idx.x` IS the row. The block strides over the vocabulary, folds
    with `identical_fmax`, and thread 0 stores. Threads with no element pass
    `-inf`.

    **THE LOOP ORDER AND THE STRIDE ARE SCHEDULING.** `identical_fmax` is
    commutative and associative over all of Float32 including both zeros and
    NaN, so this kernel's answer is a pure function of the row's multiset and
    of nothing else -- not the block width, not the stride, not the vendor.
    That is the one place in this profile where an execution plan may choose
    its own tree and it may because the operation is exactly associative
    rather than because the difference is thought to be small. Contract 5.1.

    THE SEED IS `-inf`, contract 5.1 and DEVIATION 1151. `+0.0` would clamp
    an all-negative row and be wrong on every vendor identically, which
    bit-identity cannot see -- only the oracle can. `-FLT_MAX` would be
    correct only because section 8 refuses an infinite logit somewhere else.
    """
    var vocab = Int(vocab_in)
    var row = Int(block_idx.x)
    var base = row * vocab
    var tid = Int(thread_idx.x)
    var nth = Int(block_dim.x)

    var limit = vocab

    var acc = _ce_neg_inf()

    var v = tid
    while v < limit:
        acc = identical_fmax(acc, logits.unsafe_load(base + v))
        v += nth
    var m = pinned_block_fmax[BLOCK](acc)
    if tid == 0:
        max_out.unsafe_store(row, m)


# ===========================================================================
# K2: THE SHIFT AND THE EXPONENTIAL (seams L2 and L3)
# ===========================================================================


def ce_shift_exp_kernel(
    shift: MutPointer[Float32, MutAnyOrigin],
    expo: MutPointer[Float32, MutAnyOrigin],
    logits: MutPointer[Float32, MutAnyOrigin],
    max_in: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    vocab_in: Int32,
):
    """`shift[i, v] = ftz(ftz(x) - ftz(m))` and `expo = identical_exp(shift)`.

    One thread owns one cell. No cross-thread anything, so the launch decides
    only which linear index this thread holds and batch composition is a
    property of the kernel's SHAPE rather than of a check that happens to
    pass. Contract 7.1.

    THE FLUSHES ARE ROW 10's CHECKLIST UNIT -- every operand flushed as
    loaded, every result flushed as written. `ftz` on `identical_exp`'s
    output is bitwise redundant (`portable_expf` never returns a subnormal
    and bakes the policy in unconditionally), and it is spelled anyway
    because "the seam a kernel writes for another kernel to read" is the unit
    the checklist is written in and a reader should not have to derive which
    seams are no-ops. That is the gemm contract's own argument for its 5d and
    5e.

    BY CONTRACT 8.2(a) the shift is provably non-positive, so
    `identical_exp` never takes its `x > 88.722835` overflow branch and
    `expo` is always in `[+0.0, 1.0]`.
    """
    var n_rows = Int(n_rows_in)
    var vocab = Int(vocab_in)
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell >= n_rows * vocab:
        return
    var row = cell // vocab
    var s = ftz(ftz(logits.unsafe_load(cell)) - ftz(max_in.unsafe_load(row)))
    shift.unsafe_store(cell, s)
    expo.unsafe_store(cell, ftz(identical_exp(s)))


# ===========================================================================
# K3: log(denom) (seam L5)
# ===========================================================================


def ce_logdenom_kernel(
    logdenom: MutPointer[Float32, MutAnyOrigin],
    denom: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
):
    """`logdenom[i] = ftz(identical_log(ftz(denom[i])))`, one thread per row.

    BY CONTRACT 8.2(b) the argument is provably in `[1.0, Float32(V)]` -- the
    argmax contributes `identical_exp(+0.0)`, which is exactly `1.0`, every
    other term is non-negative, and the `+0.0`-seeded leaf chain cannot lose
    it -- so `portable_logf`'s zero, negative, subnormal and infinite
    branches are all unreachable from this profile and the result is in
    `[+0.0, 11.7621]` at the shipped vocabulary. That is worth knowing and it
    is NOT an argument for deleting those branches.

    `[[mojo-log-breaks-ties]]`: `std.math.log` carries about `5e-8` absolute
    error, which is enough to re-decide a plateau tie. `identical_log` routes
    through row 12's Cephes polynomial under IDENTICAL. Fault patch
    loss_log_stdlib.patch.
    """
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_rows_in):
        return
    var d = ftz(denom.unsafe_load(row))
    logdenom.unsafe_store(row, ftz(identical_log(d)))


# ===========================================================================
# K4: THE TARGET LOG-PROBABILITY AND THE NLL (seams L6 and L7)
# ===========================================================================


def ce_nll_kernel(
    logp_target: MutPointer[Float32, MutAnyOrigin],
    nll: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    logdenom: MutPointer[Float32, MutAnyOrigin],
    max_in: MutPointer[Float32, MutAnyOrigin],
    logits: MutPointer[Float32, MutAnyOrigin],
    expo: MutPointer[Float32, MutAnyOrigin],
    denom: MutPointer[Float32, MutAnyOrigin],
    targets: MutPointer[Int32, MutAnyOrigin],
    n_rows_in: Int32,
    vocab_in: Int32,
    ignore_index_in: Int32,
):
    """`lp_y = ftz(ftz(shift[y]) - ftz(logdenom))` and `nll = -lp_y`.

    Contract 4.2. **The pinned spelling never forms a quantity larger than
    `max(|shift[y]|, logdenom)`**, which is the whole point of having
    subtracted the maximum, and the two refused alternatives both undo it.

    AN IGNORED ROW still records a log-probability and an nll, computed at
    class 0 as a placeholder, and only `ce.row` is forced to `+0.0`. They are
    real numbers, they are on the card, and recording them is what keeps
    a wrong ignored row localizable to exactly one stage. Contract 7.3.

    `max_in`, `logits`, `expo` and `denom` are read ONLY by the fault patches
    loss_nll_via_addback.patch and loss_nll_via_log_w.patch.
    """
    var vocab = Int(vocab_in)
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_rows_in):
        return
    var y = Int(targets.unsafe_load(row))
    if y == Int(ignore_index_in):
        y = 0
    var ld = ftz(logdenom.unsafe_load(row))

    var lp = ftz(ftz(shift.unsafe_load(row * vocab + y)) - ld)
    logp_target.unsafe_store(row, lp)
    nll.unsafe_store(row, _ce_neg(lp))


# ===========================================================================
# K5: EVERY LOG-PROBABILITY (seam L8, smoothing only)
# ===========================================================================


def ce_logp_kernel(
    logp: MutPointer[Float32, MutAnyOrigin],
    shift: MutPointer[Float32, MutAnyOrigin],
    logdenom: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    vocab_in: Int32,
):
    """`logp[i, v] = ftz(ftz(shift[i, v]) - ftz(logdenom[i]))`.

    THE SAME EXPRESSION AS SEAM L6 AT EVERY `v`, deliberately, so that a
    divergence at `ce.logp` and NOT at `ce.logp_target` is a vocabulary
    indexing defect and nothing else. Splitting one arithmetic into two
    spellings is how a lane comes to have two answers, which is
    `[[read-their-source-against-ours]]`'s standing class of finding.
    """
    var vocab = Int(vocab_in)
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell >= Int(n_rows_in) * vocab:
        return
    var row = cell // vocab
    logp.unsafe_store(
        cell,
        ftz(ftz(shift.unsafe_load(cell)) - ftz(logdenom.unsafe_load(row))),
    )


# ===========================================================================
# K6: THE SMOOTHING AVERAGE (seam L10, smoothing only)
# ===========================================================================


def ce_smooth_kernel(
    smooth: MutPointer[Float32, MutAnyOrigin],
    logp_sum: MutPointer[Float32, MutAnyOrigin],
    vocab_f: Float32,
    eps_over_vocab: Float32,
    n_rows_in: Int32,
):
    """`smooth[i] = -(logp_sum[i] / V)`, ONE division by `V` FIRST.

    Contract 6.2(a). The alternative is a host-precomputed `eps / V` folded
    into L11's product, which saves a division per row and **is a different
    answer** -- it rounds `eps/V` once on the host and then rounds one
    product, where the pinned spelling rounds one quotient and then one
    product, and the two quotients are not the same number.

    `vocab_f` is `Float32(V)`, exact for every `V` under the section-3
    ceiling. `eps_over_vocab` is read ONLY by the fault patch
    loss_smooth_folded_constant.patch.
    """
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_rows_in):
        return
    smooth.unsafe_store(
        row,
        _ce_neg(ftz(identical_div(ftz(logp_sum.unsafe_load(row)), vocab_f))),
    )


# ===========================================================================
# K7a AND K7b: THE ROW LOSS (seam L11) -- TWO KERNELS, ONE HOST BRANCH
# ===========================================================================
# Contract 6.2(c), DEVIATION 1155. `eps == 0` selects a DIFFERENT KERNEL
# rather than a bit-inert arm inside one kernel, and the branch is taken on
# the HOST from a configuration constant. Two kernels rather than a flag,
# because a flag is a data-dependent branch and this decision is not data.


def ce_row_nll_kernel(
    row_out: MutPointer[Float32, MutAnyOrigin],
    nll: MutPointer[Float32, MutAnyOrigin],
    targets: MutPointer[Int32, MutAnyOrigin],
    n_rows_in: Int32,
    ignore_index_in: Int32,
):
    """`row[i] = nll[i]`, or `+0.0` for an ignored row. The `eps == 0` path.

    THE IGNORED ROW IS `+0.0` AND NOT `-0.0`, contract 7.3, and it is
    STORED. L12's leaf accumulator is seeded `+0.0` and
    `acc + (+0.0) == acc` for every `acc` a `+0.0`-seeded chain can hold, so
    an ignored row is BITWISE INERT in the batch fold -- the transformer
    contract's 7.1 theorem with a row where it had a masked key. It is NOT
    inert in `P` (the fold still has `N` terms) and it is NOT inert on the
    card.
    """
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_rows_in):
        return
    if Int(targets.unsafe_load(row)) == Int(ignore_index_in):
        row_out.unsafe_store(row, Float32(0.0))
        return
    row_out.unsafe_store(row, nll.unsafe_load(row))


def ce_row_smooth_kernel(
    row_out: MutPointer[Float32, MutAnyOrigin],
    nll: MutPointer[Float32, MutAnyOrigin],
    smooth: MutPointer[Float32, MutAnyOrigin],
    targets: MutPointer[Int32, MutAnyOrigin],
    one_minus_eps: Float32,
    eps: Float32,
    n_rows_in: Int32,
    ignore_index_in: Int32,
):
    """Seam L11 with smoothing, contract 6.2(b).

        ftz( ftz(identical_mul(ONE_MINUS_EPS, nll))
           + ftz(identical_mul(EPS, smooth)) )

    **UNFUSED.** Two rounded products, then one add of two already-rounded
    values. An `identical_mul_add(eps, smooth, first)` is one rounding where
    this is three, and it is the natural thing for a kernel to write. That is
    the transformer contract's S10 clause at a different seam.

    **`identical_mul` and not `*`.** DEVIATION 826. It presents no syntactic
    multiply for a codegen to contract into the following add -- the gemm
    README's F3 scar records `var p = a * b; p + c` being contracted ACROSS
    STATEMENTS on this host, so a separate statement is not a barrier -- and
    its `-0.0` addend preserves a negative-zero product where a `+0.0`
    addend would launder it (the gemm lane's F6a lesson).

    This is the ONLY `+` between two Float32 values in this file on a
    normative path. If a second appears, a fold has grown by hand.
    """
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_rows_in):
        return
    if Int(targets.unsafe_load(row)) == Int(ignore_index_in):
        row_out.unsafe_store(row, Float32(0.0))
        return
    var a = ftz(identical_mul(one_minus_eps, nll.unsafe_load(row)))
    var b = ftz(identical_mul(eps, smooth.unsafe_load(row)))
    row_out.unsafe_store(row, ftz(ftz(a) + ftz(b)))


# ===========================================================================
# K8: THE REDUCTION DIVIDE (seam L13)
# ===========================================================================


def ce_divide_kernel(
    loss_out: MutPointer[Float32, MutAnyOrigin],
    total: MutPointer[Float32, MutAnyOrigin],
    divisor: Float32,
):
    """`loss = ftz(identical_div(ftz(total), divisor))`, one thread.

    ONE DIVISION, never a reciprocal multiplied in. `e * (1/d)` rounds twice
    where `e / d` rounds once and they differ in the last bit on ordinary
    inputs. Contract 5.5, which is
    `transformer/IDENTICAL_TRANSFORMER_CONTRACT.md` 5.4's paragraph at a
    second site, and it is UNVERIFIED AGAINST THE REFERENCE for the same
    reason -- there is no PyTorch checkout.

    `divisor` comes from `loss_oracle.mojo::ce_divisor` and from nowhere
    else. At `REDUCTION_SUM` with no `num_items_in_batch` it is exactly
    `+1.0` and the division is bitwise inert at every value `total` can hold;
    it is spelled anyway so there is ONE code path and no branch whose two
    arms have to be shown to agree.
    """
    if Int(thread_idx.x) != 0 or Int(block_idx.x) != 0:
        return
    var t = ftz(total.unsafe_load(0))
    loss_out.unsafe_store(0, ftz(identical_div(t, divisor)))


# ===========================================================================
# K9 AND K10: THE BACKWARD (seams L14, L15, L16)
# ===========================================================================


# TOMBSTONE: MOJOLEARN_IDN_CE_TOKEN_FOLD=2 (noise) deleted 2026-10-10 by 3034789a2; code recoverable at ca25d9321.
# (NI35 256-token tree v2; bytes lm-forward NV/AMD 0.99x/1.01x, lm-train-step 1.01x/1.00x, nv2 v1229/v1231/v1232, amd a1555/a1556/a1557): ce_token_tree_v2_leaves_kernel, ce_token_tree_v2_level_kernel, ce_token_tree_v2_into.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CE_TOKEN_FOLD-arm2.patch


# TOMBSTONE: MOJOLEARN_IDN_CE_DENOM_ROWFOLD (L4 / L9 by row: ce_denom_rowfold_kernel and _ce_denom_rowfold_into,
# opt-in arm, no A/B recorded; owner elsewhere) folded to False 2026-11-15 by lane/expdel2-31-neural; the routed
# ones-GEMV is the only L4 / L9 route; code recoverable at ddb49ec46d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CE_DENOM_ROWFOLD.expdel2-31-neural.patch


# ===========================================================================
# SIZING (contract 5.3, and `identical_gemm_into`'s own hazard)
# ===========================================================================


def identical_ce_ones_floats(n_rows: Int, vocab: Int) -> Int:
    """How long the ones vector is: `max(vocab, n_rows)`.

    ONE vector serves all three folds. The vocabulary folds put it on the
    RIGHT (`OP_NN` at `(n_rows, 1, vocab)`, so it is the `k x n` operand) and
    the batch fold puts it on the LEFT (`OP_NN` at `(1, 1, n_rows)`, the
    `m x k` operand). **Operand side is part of the routing and not a
    convention that can be assumed** -- that is `gemm_backward.mojo`'s
    `BWD_DC_LEFT` / `BWD_DC_RIGHT` lesson, and `SAB_BWD_OPERAND_ORDER` is
    what it grew from.

    The caller allocates it, fills it with EXACTLY `Float32(1.0)` in every
    entry, and keeps it alive past its own synchronize. It is a constant of
    the shape, not per step.

    **A WRONG VALUE HERE IS A WRONG ANSWER WITH NO SYMPTOM**, because any
    vector produces a plausible weighted sum. That is
    `identical_gemm_backward_bias_ones_floats`'s warning verbatim. The gate
    for it is not "the buffer was allocated"; it is contract 12's
    EXACT-ANALYTIC arm, which fails if the ones are anything else.
    """
    var w = vocab
    if n_rows > w:
        w = n_rows
    if w < 1:
        return 1
    return w


def identical_ce_workspace_max_floats(
    n_rows: Int, vocab: Int, reduction: Int
) -> Int:
    """Floats of scratch the routed GEMMs may need, at this shape.

    **SIZING A WORKSPACE FROM THE WRONG SHAPE IS AN OUT-OF-BOUNDS WRITE.**
    `identical_gemm_into`'s docstring records what that mistake cost the GEMM
    lane: a 1-float workspace passed to a SPLITK dispatch at `64 x 4` still
    returned the right answer because the allocation had slack, and only at
    `64 x 64` did whole regions of the output come back `+0.0`. Use this
    helper; do not guess.

    Three calls share one workspace and the maximum of the three is what is
    returned. Sharing is safe because they are enqueued on ONE
    `DeviceContext` and MAX runs them in order, so the second call's leaf
    kernel cannot start before the first call's fold kernel has finished
    reading -- `identical_gemm_backward_workspace_max_floats`'s own argument,
    and the forward gate already asserts the stronger form of it
    (`check_device_is_batch_invariant` runs four GEMMs through one DIRTY
    shared workspace and requires the same bits). **It is not safe across two
    contexts or two streams.**

    The vocabulary folds land at `(n_rows, 1, vocab)`. `m * n` there is
    `n_rows`, so `choose_gemm_plan`'s SPLITK condition (`m * n <= 4096` with
    `P >= 4`) is met at every `n_rows <= 4096` with `vocab > 384`, which is
    most real shapes -- and the workspace is `n_rows * P(vocab)`, up to
    `n_rows * 1024` floats. At `n_rows = 4096` that is 16 MB. Not large, and
    not zero either, so it must be allocated.
    """
    var w = identical_gemm_workspace_max_floats(n_rows, 1, vocab)
    if reduction != REDUCTION_NONE:
        var wb = identical_gemm_workspace_max_floats(1, 1, n_rows)
        if wb > w:
            w = wb
    # TOMBSTONE: MOJOLEARN_IDN_CE_TOKEN_FOLD=2 (noise) deleted 2026-10-10 by 3034789a2; code recoverable at ca25d9321.
    if w < 1:
        return 1
    return w


def _grid_for(count: Int) -> Int:
    """Blocks needed to cover `count` items at `CE_TPB` threads each.
    SCHEDULING, and the only arithmetic in this file that reads a block
    size."""
    if count < 1:
        return 1
    return (count + CE_TPB - 1) // CE_TPB


# ===========================================================================
# THE LAUNCHERS
# ===========================================================================
# Both are the `_into` form: caller-owned buffers, caller-owned workspace,
# ASYNCHRONOUS, nothing waits. A training step enqueues the forward, the
# backward and the `lm_head` backward back to back and synchronizes once,
# which is the shape the whole file exists for.


def _step_timing_on() -> Bool:
    """DEVIATION 2499: the trainer's step-phase timers, behind the SAME
    switch as the transformer block timers (`MOJOLEARN_TRANSFORMER_TIMING=1`,
    `modeling_llama.timing_on`). Spelled here rather than imported so the
    loss lane does not depend on the transformer lane. Off, one getenv."""
    return String(getenv("MOJOLEARN_TRANSFORMER_TIMING")) != ""


def _step_timing_tick(
    ctx: DeviceContext, on: Bool, mut t: Int, name: String
) raises:
    """Same line shape as `modeling_llama.timing_tick`: wait, print the
    milliseconds since `t`, advance `t`. The wait exists ONLY under the
    switch; a timed step is not a sample."""
    if not on:
        return
    ctx.synchronize()
    var now = Int(perf_counter_ns())
    print(
        "timing " + name + " " + String(Float64(now - t) / 1000000.0) + " ms"
    )
    t = now


def ce_refuse_device_inputs(
    ctx: DeviceContext,
    mut logits: DeviceBuffer[DType.float32],
    mut targets: DeviceBuffer[DType.int32],
    n_rows: Int,
    cfg: CeConfig,
    targets_prerefused: Bool = False,
) raises:
    """Contract section 8 ON THE DEVICE ENTRY POINT, which is where it was
    missing. DEVIATION 1495; the scan moved to the device at DEVIATION 2514
    step 2.

    **THE GAP THIS CLOSES WAS MEASURED, NOT SUSPECTED.** `loss_check.mojo`
    clause (f), first execution 2026-08-25, planted a quiet NaN in `logits`
    and it reached **40 recorded cells, first at `ce.max`**. Contract section
    8 says non-finite inputs are "REFUSED BY NAME before any recorded stage";
    that was true of `ce_refuse_inputs` in `loss_oracle.mojo` and FALSE of
    `identical_ce_forward_into`, which never called it. A caller reaching the
    device entry directly put a **vendor-shaped NaN payload into a certified
    stage** -- IDENTITY_PATHS row 39 measured three different payloads for one
    IEEE answer (`0x7fc00000` Apple, `0x7fffffff` NVIDIA, `0xffc00000` AMD),
    so a stage hash containing one cannot match across vendors and the
    profile's whole claim fails on that input.

    **IT IS THE ORACLE'S WALK IN THE ORACLE'S ORDER, AND IT DOES NOT RESTATE
    IT.** `ce_refuse_inputs` is shape, then the non-finite scan of `logits`,
    then the targets; this function is the oracle's own `ce_refuse_shape`,
    then `device_first_nonfinite` over `logits` with the refusal spelled by
    the oracle's own `ce_nonfinite_message`, then the oracle's own
    `ce_refuse_targets`. The property that matters is that the two sides
    fail IDENTICALLY -- same order, same name, same first index, same
    message -- and loss_check clause (f) asserts the device message EQUALS
    the host message on the same planted List, so "same message" is a gate
    and not a promise (design section 7, G4).

    **WHAT CROSSES THE BUS.** `logits` (`n_rows * vocab` floats) is read
    ONCE on the device by the scan and never downloaded; on a hit, the one
    offending element (4 B) comes back to say NaN or infinity. The targets
    are downloaded: `n_rows` int32 (8 KB at the LM target shape), because
    the range walk is an integer refusal that names the ROW and the offending
    VALUE, its cost is a handful of microseconds, and the one spelling of
    that walk is the oracle's List loop, which is kept rather than restated
    as a kernel plus a second message builder. The `(n_rows * vocab)`-float
    host mirror and its List copy that DEVIATION 1495 paid (0.41 GB at the
    LM target, 264 ms per step measured 2026-09-10) are gone.

    **THE REFUSAL COVERS INPUTS AND NOT INTERMEDIATES**, the same stated gap
    the transformer lane carries at its DEVIATION 815. A computed non-finite
    is caught by the card, since a stage hash holding a vendor-shaped payload
    cannot match.
    """
    var nv = n_rows * cfg.vocab
    ce_refuse_shape(n_rows, nv, cfg)
    var idx = device_first_nonfinite(ctx, logits, nv)
    if idx >= 0:
        var is_nan = device_classify_nonfinite(ctx, logits, idx)
        raise Error(ce_nonfinite_message("logits", idx, is_nan))
    if targets_prerefused:
        return
    step_count_host_alloc()
    var ht = ctx.enqueue_create_host_buffer[DType.int32](n_rows)
    step_count_sync()
    ctx.synchronize()
    step_count_d2h()
    ctx.enqueue_copy(dst_ptr=ht.unsafe_ptr(), src_buf=targets)
    step_count_sync()
    ctx.synchronize()
    var ht_l = List[Int32]()
    for i in range(n_rows):
        ht_l.append(ht.unsafe_ptr().unsafe_load(i))
    _ = ht^
    ce_refuse_targets(ht_l, cfg)


def ce_refuse_scan_bytes(n_rows: Int, cfg: CeConfig) -> Int:
    """The bytes `ce_refuse_device_inputs` READS ON THE DEVICE per call
    (the logits scan), for the `step.ce_refuse_scan_bytes` timing line.
    The targets download is `n_rows * 4` bytes and is reported as
    `step.ce_refuse_scan_download_bytes` beside it."""
    return n_rows * cfg.vocab * 4


def identical_ce_forward_into(
    ctx: DeviceContext,
    mut max_v: DeviceBuffer[DType.float32],
    mut shift: DeviceBuffer[DType.float32],
    mut expo: DeviceBuffer[DType.float32],
    mut denom: DeviceBuffer[DType.float32],
    mut logdenom: DeviceBuffer[DType.float32],
    mut logp_target: DeviceBuffer[DType.float32],
    mut nll: DeviceBuffer[DType.float32],
    mut logp: DeviceBuffer[DType.float32],
    mut logp_sum: DeviceBuffer[DType.float32],
    mut smooth: DeviceBuffer[DType.float32],
    mut row: DeviceBuffer[DType.float32],
    mut total: DeviceBuffer[DType.float32],
    mut loss: DeviceBuffer[DType.float32],
    mut logits: DeviceBuffer[DType.float32],
    mut targets: DeviceBuffer[DType.int32],
    mut ones: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    n_rows: Int,
    count: Int,
    cfg: CeConfig,
    targets_prerefused: Bool = False,
) raises:
    """Seams L1 through L13, enqueued. Nothing waits.

    EVERY BUFFER IS THE CALLER'S. `[[mojo-buffer-freed-at-last-use]]`: a
    `DeviceBuffer` is dead at its `.unsafe_ptr()`, so every one of these --
    including `ones` and `ws` -- must outlive the caller's
    `ctx.synchronize()`. `logp`, `logp_sum` and `smooth` may be
    single-element placeholders when `cfg.smoothing_is_spelled()` is false;
    they are not touched then.

    **`count` IS A HOST INTEGER AND IS THE CALLER'S**, contract 5.5. Counting
    the unignored rows on device would be an integer reduction -- exact,
    order-free and perfectly legal as an execution plan -- and v1 takes it
    from the host so that `ce_divisor`, the ONE producer of the quantity the
    forward and the backward must agree about, stays host-side and testable
    with no GPU present. That is `gemm_backward_a_call`'s "pure, host-side
    and testable with no device" discipline applied to a scalar.

    THE ORDER OF THE ENQUEUES IS THE ORDER OF THE SEAMS. Each kernel reads
    only buffers an earlier one wrote, and MAX runs one context in order, so
    no barrier is spelled here. A second stream would break that and would be
    a change to this function's contract rather than to its arithmetic.

    ROW INDEPENDENCE, contract 7.1. Nothing between L1 and L11 reads
    `n_rows` except as a bound, so a caller may split the rows into chunks of
    any size, call this per chunk, and concatenate -- which is the escape
    from contract 5.3's memory cost, since `[N, V]` at the shipped Llama-3
    head is 2.1 GB per buffer at `N = 4096`. **Only L12 folds over `n_rows`**,
    and it folds `[N]` floats rather than `[N, V]`.
    """
    comptime assert not is_defined["MOJOLEARN_LOSS_SABOTAGE_REDUCE_SERIAL"](), "removed (lane debt-block-per-n, 2026-10-21): the REDUCE_SERIAL sabotage folded the batch losses in one thread of one block, the forbidden serial shape"
    # DEVIATION 1495: contract section 8, on the DEVICE path. Measured
    # missing by loss_check clause (f) -- a planted NaN reached 40
    # recorded cells, first at `ce.max`. This is the FIRST statement in
    # the body because "before any recorded stage" is the clause.
    # DEVIATION 2499: timed as `step.ce_refuse_scan` (was
    # `step.ce_refuse_download` until DEVIATION 2514 step 2 moved the scan
    # onto the device; the phase still ends on the host, after the targets
    # walk, with nothing queued on the device when the tick reads the
    # clock). The bytes line is what the scan READ ON THE DEVICE, and the
    # downloaded bytes beside it are the targets only. The seams below are
    # `step.ce_forward`, whose wait exists only under the switch.
    var ton = _step_timing_on()
    var tk = Int(perf_counter_ns())
    ce_refuse_device_inputs(ctx, logits, targets, n_rows, cfg, targets_prerefused)
    _step_timing_tick(ctx, ton, tk, "step.ce_refuse_scan")
    if ton:
        # Two four-token lines (`timing <name> <value> bytes`, the shape
        # `tools/lm_step_memory_probe.py::parse_timing_lines` sums): the
        # bytes the scan READ ON THE DEVICE, and the bytes DOWNLOADED
        # (the targets only).
        print(
            "timing step.ce_refuse_scan_bytes "
            + String(ce_refuse_scan_bytes(n_rows, cfg))
            + " bytes"
        )
        print(
            "timing step.ce_refuse_scan_download_bytes "
            + String(n_rows * 4)
            + " bytes"
        )

    if n_rows < 1 or cfg.vocab < 1:
        return
    var vocab = cfg.vocab
    var cells = n_rows * vocab
    var smoothing = cfg.smoothing_is_spelled()

    # ---- L1, one block per row. The fold shape is FREE (contract 5.1).
    # `[[mojo-syntax]]`: the parametric kernel is bound to a `comptime` local
    # first, which is `_launch_tiled`'s spelling in `gemm_identical.mojo` and
    # the only one this tree has compiled.
    comptime max_kern = ce_row_max_kernel[CE_TPB]
    step_count_launch()
    ctx.enqueue_function[max_kern](
        max_v.unsafe_ptr(),
        logits.unsafe_ptr(),
        Int32(vocab),
        grid_dim=(n_rows, 1, 1),
        block_dim=(CE_TPB, 1, 1),
    )

    # ---- L2 and L3, elementwise.
    step_count_launch()
    ctx.enqueue_function[ce_shift_exp_kernel](
        shift.unsafe_ptr(),
        expo.unsafe_ptr(),
        logits.unsafe_ptr(),
        max_v.unsafe_ptr(),
        Int32(n_rows),
        Int32(vocab),
        grid_dim=(_grid_for(cells), 1, 1),
        block_dim=(CE_TPB, 1, 1),
    )

    # ---- L4. ROUTED. The ones vector is the RIGHT operand here.
    identical_gemm_into(
        ctx, denom, expo, ones, ws, n_rows, 1, vocab, OP_NN
    )

    # ---- L5.
    step_count_launch()
    ctx.enqueue_function[ce_logdenom_kernel](
        logdenom.unsafe_ptr(),
        denom.unsafe_ptr(),
        Int32(n_rows),
        grid_dim=(_grid_for(n_rows), 1, 1),
        block_dim=(CE_TPB, 1, 1),
    )

    # ---- L6 and L7.
    step_count_launch()
    ctx.enqueue_function[ce_nll_kernel](
        logp_target.unsafe_ptr(),
        nll.unsafe_ptr(),
        shift.unsafe_ptr(),
        logdenom.unsafe_ptr(),
        max_v.unsafe_ptr(),
        logits.unsafe_ptr(),
        expo.unsafe_ptr(),
        denom.unsafe_ptr(),
        targets.unsafe_ptr(),
        Int32(n_rows),
        Int32(vocab),
        Int32(cfg.ignore_index),
        grid_dim=(_grid_for(n_rows), 1, 1),
        block_dim=(CE_TPB, 1, 1),
    )

    var one_minus = ce_one_minus_eps(cfg.eps)
    var tv = ce_smoothing_targets(cfg.eps, vocab)

    if smoothing:
        # ---- L8.
        step_count_launch()
        ctx.enqueue_function[ce_logp_kernel](
            logp.unsafe_ptr(),
            shift.unsafe_ptr(),
            logdenom.unsafe_ptr(),
            Int32(n_rows),
            Int32(vocab),
            grid_dim=(_grid_for(cells), 1, 1),
            block_dim=(CE_TPB, 1, 1),
        )
        # ---- L9. ROUTED, the same call at the same shape as L4.
        identical_gemm_into(
            ctx, logp_sum, logp, ones, ws, n_rows, 1, vocab, OP_NN
        )
        # ---- L10. `tv[1]` is `T_OTHER`, which is `eps / V`, read only by
        # loss_smooth_folded_constant.patch.
        step_count_launch()
        ctx.enqueue_function[ce_smooth_kernel](
            smooth.unsafe_ptr(),
            logp_sum.unsafe_ptr(),
            Float32(vocab),
            tv[1],
            Int32(n_rows),
            grid_dim=(_grid_for(n_rows), 1, 1),
            block_dim=(CE_TPB, 1, 1),
        )
        # ---- L11, the smoothing kernel.
        var eps_here = ftz(cfg.eps)
        step_count_launch()
        ctx.enqueue_function[ce_row_smooth_kernel](
            row.unsafe_ptr(),
            nll.unsafe_ptr(),
            smooth.unsafe_ptr(),
            targets.unsafe_ptr(),
            one_minus,
            eps_here,
            Int32(n_rows),
            Int32(cfg.ignore_index),
            grid_dim=(_grid_for(n_rows), 1, 1),
            block_dim=(CE_TPB, 1, 1),
        )
    else:
        # ---- L11, the `eps == 0` path. A DIFFERENT KERNEL and not a
        # bit-inert arm inside one kernel. Contract 6.2(c), DEVIATION 1155.
        step_count_launch()
        ctx.enqueue_function[ce_row_nll_kernel](
            row.unsafe_ptr(),
            nll.unsafe_ptr(),
            targets.unsafe_ptr(),
            Int32(n_rows),
            Int32(cfg.ignore_index),
            grid_dim=(_grid_for(n_rows), 1, 1),
            block_dim=(CE_TPB, 1, 1),
        )

    if cfg.reduction == REDUCTION_NONE:
        _step_timing_tick(ctx, ton, tk, "step.ce_forward")
        return

    # ---- L12. ROUTED. The ones vector is the LEFT operand here, which is
    # `identical_gemm_backward_bias_into`'s own shape at `n == 1`.
    # TOMBSTONE: MOJOLEARN_IDN_CE_TOKEN_FOLD=2 (noise) deleted 2026-10-10 by 3034789a2; code recoverable at ca25d9321.
    identical_gemm_into(ctx, total, ones, row, ws, 1, 1, n_rows, OP_NN)

    # ---- L13. The divisor's ONE producer.
    var divisor = ce_divisor(cfg.reduction, count, cfg.num_items)
    step_count_launch()
    ctx.enqueue_function[ce_divide_kernel](
        loss.unsafe_ptr(),
        total.unsafe_ptr(),
        divisor,
        grid_dim=(1, 1, 1),
        block_dim=(1, 1, 1),
    )
    # DEVIATION 2499: L1-L13 complete on the device at this tick's wait,
    # which exists only under the switch ("enqueued, nothing waits" holds
    # for every untimed caller).
    _step_timing_tick(ctx, ton, tk, "step.ce_forward")

