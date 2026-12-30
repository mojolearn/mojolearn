# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-pointer surface for the Cholesky lane: what three lanes will call.

Wired: `bindings/_mojolearn_gp.mojo` (built by `bindings/build_gp.sh`)
calls this file, and `python/mojolearn/_cholesky_impl.py` exposes it as
`mojolearn.Cholesky`; the Gaussian process, kernel ridge and Gaussian
mixture lanes reach it too. This file is the entry they reach, shaped like `kde/estimator.mojo::kde_score_samples_host` and
`glm/estimator.mojo::ols_fit_host`.

THE SURFACE IS DESIGNED FOR THREE CALLERS THAT DO NOT EXIST YET, so its shape
is an argument rather than a convenience:

1. **`CholeskyFactor` carries the log-determinant.** A GP needs
   `log|K|` for its marginal likelihood, a GMM needs it per component, and
   kernel ridge needs it for its evidence. If each computes it from
   `factor.l` itself, there are three fold orders and three `log`s in the
   tree (IDENTITY_PATHS rows 21 and 12) and the identity claim splits three
   ways. So it is computed once, here, on the device, and handed over
   already done. DEVIATION 1639.
2. **`CholeskyFactor` carries `info`, `nb` and `jitter`.** Not for
   diagnostics: `info` is DATA-DEPENDENT (DEVIATION 1634), and a caller that
   drops it will happily solve against a partial factor and return numbers.
   `nb` and `jitter` are the two numeric parameters of the profile
   (DEVIATIONS 1630 and 1637), and a factor that does not carry them cannot
   be compared with another factor.
3. **Nothing here takes a block size.** `cholesky_factor_host` has no `nb`
   argument at all, so the ordinary caller cannot express the question
   DEVIATION 1630 refuses. The device-level `potrf_lower` does take a hint,
   because the check has to drive both sides of the pin and because
   NUMERIC_FAST is a real mode.

A caller that keeps its matrix ON THE DEVICE across many operations -- which
a GP fitting hyperparameters will -- should call
`cholesky/checks/potrf.mojo::potrf_lower` and `trsm.mojo::cho_solve`
directly and keep its own `DeviceBuffer`s, exactly as cuML's `fit` keeps `X`
on the device and `score_samples` reuses it. This entry is the one-shot form,
which is what the gates and the card use.
"""

# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.classical_fast_nvamd import CF_CHOL_FAST_DEVIO
from core.hostptr import copy_f32
from core.transfer import transfer_download_f32_list, transfer_upload_list
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu import block_dim, block_idx, thread_idx
from checks.numerics import NUMERIC_FAST
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_lent import LENT_NAN, lent_marks  # lane w1132b: a right-hand side in a slot
from core.device_pool import pool_give, pool_take
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_store_into
from core.neural_context import neural_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE as _CTX_MODE, NUMERIC_IDENTICAL as _CTX_IDENTICAL

#: ONE process-lifetime DeviceContext for every device entry of this binding
#: (`core/neural_context.mojo`). A context per call ran the M2 Pro out of Metal
#: command queues: later calls in a process REFUSED or returned output the
#: device never wrote (x-neighbors-svc-multiclass BATCH_MOVED, gp-optimize,
#: steward 1790601762837). Same kernels, same order, each entry still
#: synchronizes before it returns, so no bit moves.
comptime _CTX_NAME = "MojolearnCholeskyContextIdenticalV3" if _CTX_MODE == _CTX_IDENTICAL else "MojolearnCholeskyContextFastV3"
#: The pinned download stages of this module and tier (core/transfer.mojo).
comptime _XFER_POOL = "MojolearnCholeskyTransferStagesIdenticalV1" if _CTX_MODE == _CTX_IDENTICAL else "MojolearnCholeskyTransferStagesFastV1"


def _binding_ctx() raises -> DeviceContext:
    return neural_ctx[_CTX_NAME]()

from core.identity_trace import IdentityTrace
from cholesky.checks.potrf import (
    chol_default_nb_hint,
    CHOL_ELEM_TPB,
    CHOL_NB_PINNED,
    CHOL_PANEL_TPB,
    add_jitter,
    chol_jitter_pinned,
    chol_logdet,
    chol_nb_for,
    CHOL_FAST_NOSYNC,
    chol_sym_rel_tol,
    chol_validate_jitter,
    chol_validate_matrix,
    chol_workspace_floats,
    potrf_lower,
)
from cholesky.checks.trsm import CHOL_SOLVE_TPB, cho_solve, trsm_lower, trsm_upper
# TOMBSTONE: MOJOLEARN_IDN_CHOL_NB128 (loser: NV 0.92x, AMD 2.29x, avg 1.6x) deleted 2026-10-11 by dd9a3d31b; code recoverable at dd9a3d31b^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_NB128.patch
from cholesky.impl.linalg.cholesky_r1_update import (
    chol_rank1_update,
    chol_rank1_update_workspace_floats,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock


@fieldwise_init
struct CholeskyFactor(Movable):
    """`A = L L^T`, plus everything a caller must not recompute for itself."""

    var l: List[Float32]
    """`n x n` row-major; lower triangle is `L`, strict upper is `+0.0`."""

    var n: Int

    var info: Int
    """LAPACK's `info`. **CHECK IT.** 0 means `l` is a factor; `k > 0` means
    the leading minor of order `k` was not positive definite and `l` holds a
    partial result. DEVIATION 1634."""

    var logdet: Float32
    """`log |A|` (of the JITTERED `A`), computed on the device by the one
    pinned fold. Meaningless when `info != 0`, and set to `+0.0` there."""

    var nb: Int
    """The panel width that ran. Part of the profile, not a tuning record."""

    var jitter: Float32
    """The ridge that was added, by value. Part of the profile."""


def cholesky_profile_jitter() -> Float32:
    """The profile's ridge, re-exported so a downstream lane never has to
    reach into `cholesky/checks/` for it -- and so that when it appears in
    a Gaussian process's source it appears as a NAME rather than as a
    literal somebody will later change. DEVIATION 1637."""
    return chol_jitter_pinned()


@always_inline
def _upload(
    ctx: DeviceContext, values: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): read in place
    # from the caller's list; the pinned staging buffer and its host copy per
    # call are gone. One wait, as before.
    return transfer_upload_list[DType.float32](ctx, values, len(values), len(values))


def _download(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int
) raises -> List[Float32]:
    # core/transfer.mojo (lane fx-transfer-helpers, 2026-11-18): the copy
    # engine writes the list's own words (the pooled pinned stages from
    # DOWNLOAD_STAGE_MIN floats). Gone: a pinned buffer per call, the zero
    # fill of the list and the host copy between them. History: the
    # element-by-element append before lane/neural-pass113 cost 0.43 s of a
    # 1.1 s 8192 factorization on the M4.
    return transfer_download_f32_list[_XFER_POOL](ctx, buf, n)


def cholesky_factor_host(
    a: List[Float32],
    n: Int,
    jitter: Float32,
    panel_tpb: Int = CHOL_PANEL_TPB,
    elem_tpb: Int = CHOL_ELEM_TPB,
    check_finite: Bool = True,
) raises -> CholeskyFactor:
    """`A = L L^T`, host in and host out, one shot.

    Validates on the host and refuses by name -- non-finite, non-symmetric,
    a bad dimension (DEVIATION 1638) and an unpinned jitter (DEVIATION 1637)
    -- BEFORE any upload. Then jitters, factors, and computes the
    log-determinant if the factorization succeeded.

    `jitter` is not defaulted, on purpose. Every caller of this in the three
    downstream lanes needs a ridge and every one of them needs to have
    decided about it; a default would let the decision be made by not making
    it. Pass `chol_jitter_pinned()` for the profile's ridge or
    `Float32(0.0)` for none.

    NO `nb` ARGUMENT. See this file's header, point 3.
    """
    chol_validate_matrix(a, n, "the matrix", check_finite)
    chol_validate_jitter(jitter)
    var nb = chol_nb_for(n, CHOL_NB_PINNED)

    var ctx = _binding_ctx()
    var da = _upload(ctx, a)
    var ws = ctx.enqueue_create_buffer[DType.float32](
        chol_workspace_floats(n, nb)
    )
    var dwork = ctx.enqueue_create_buffer[DType.float32](n + 1)
    ctx.synchronize()

    var trace = IdentityTrace()
    trace.header(
        "cholesky: n="
        + String(n)
        + " nb="
        + String(nb)
        + " jitter_bits=see CHOL_JITTER_BITS"
    )
    add_jitter(ctx, da, n, jitter, elem_tpb)
    trace.record_device(ctx, "chol.jittered", da, n * n)
    var run = potrf_lower(
        ctx, da, ws, n, trace, chol_default_nb_hint(), panel_tpb, elem_tpb
    )
    var logdet = Float32(0.0)
    if run.info == 0:
        logdet = chol_logdet(ctx, da, dwork, n, trace, elem_tpb)
    var l = _download(ctx, da, n * n)
    _ = da^
    _ = ws^
    _ = dwork^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return CholeskyFactor(l^, n, run.info, logdet, run.nb, jitter)


# ---- lane/apple-fast-gap-linalg2 (2026-10-03): CHOL_FAST_DEVIO (default; _OFF reverts) ----
#: FAST + Apple: `cholesky_factor_binding` without the host Lists and the
#: host scans. Main's one-shot form copies the caller's n x n matrix into a
#: List (read_f32), scans it twice on ONE host thread (finite, then the
#: tiled symmetry test), copies the List into a staging buffer, and on the
#: way out copies the device result into another staging buffer, then a
#: List, then the caller's array: at n = 8192 that is five 256 MB host
#: copies and two serial 64 M-cell scans around a ~200 ms factorization.
#: Here the caller's matrix is copied once into the staging buffer, the
#: finite and symmetry predicates run on the device (one thread per cell,
#: the same predicate as `chol_validate_matrix`; a hit re-runs the host
#: validator on the caller's matrix for the by-name error), and the factor
#: comes back through one staging buffer straight into the caller's array.
#: The factorization itself is `potrf_lower` unchanged: the same words.
#: The FAST + Apple default since 2026-10-03 (M3 A/B, one run per arm:
#: cholesky synthetic 435 -> 290 ms, residual the same 1.659e-07; tag
#: gl2-chol-devio-synthetic).
#: lane/idn-gates (2026-10-04): also the IDENTICAL default on every vendor
#: (the same predicate on the device, `potrf_lower` unchanged, so the same
#: words; `defer_ok` is honoured under CHOL_FAST_NOSYNC only, which stays
#: FAST + Apple).
# TOMBSTONE: MOJOLEARN_IDN_GATES_OFF (old path, EXP:2479 DELETED old path; the IDENTICAL gates are the default) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d224fbc6f5.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GATES_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CHOL_FAST_DEVIO_OFF (unmeasured old path beside the FAST Apple default, EXP:1395 READY-AB) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 70d6bad292.
# Restore: git apply experiments/removed/MOJOLEARN_CHOL_FAST_DEVIO_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at af37fc8403.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-16-decomposition.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_CHOL_FAST_DEVIO` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime CHOL_FAST_DEVIO = (
    (_CTX_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU)
    or _CTX_MODE == _CTX_IDENTICAL
) or CF_CHOL_FAST_DEVIO


def chol_devio_check_kernel(a: MutPointer[Float32, MutAnyOrigin], bad: MutPointer[Int32, MutAnyOrigin], n: Int32, tol: Float32):
    """Cell (i, j): non-finite, or (j < i) the relative symmetry test failed
    -> bad[0] = 1."""
    var nn = Int(n)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= nn * nn:
        return
    var i = t // nn
    var j = t - i * nn
    var v = a[unsafe_offset=t]
    var fail = (v != v) or v > Float32(3.4028234663852886e38) or v < Float32(-3.4028234663852886e38)
    if j < i and not fail:
        var up = a[unsafe_offset=j * nn + i]
        var d = abs(v - up)
        var m = max(abs(v), abs(up))
        fail = d > tol * m
    if fail:
        bad[unsafe_offset=0] = Int32(1)


# ---- lane/apple-fast-s-linalg (2026-10-04): CHOL_FAST_POOLIO ----
#: On wherever CHOL_FAST_DEVIO is (FAST + Apple and IDENTICAL), on top of
#: CHOL_FAST_DEVIO. What: DEVIO still makes, every fit at n = 8192, a FRESH
#: 256 MB pinned host buffer (page faults), copies the caller's matrix into
#: it on one host thread (`copy_f32`) and DMAs it up, and allocates the
#: 256 MB device matrix and the ~256 MB potrf workspace fresh (GPU first-touch
#: page faults). Here the caller's matrix goes up by the raw host-pointer
#: copy (measured 1.6-2.4 ms per 64 MB on the M4, faster than the staged
#: upload; x_decomp/device.mojo `_up_into`), the device matrix and workspace
#: come from a named device pool (core/device_pool.mojo) and the download
#: stage is one pinned host buffer kept between fits (grown when n grows).
#: The NOSYNC redo re-uploads from the caller's matrix. `potrf_lower`
#: unchanged: the same words. Expect: cholesky synthetic 261 -> ~200-235 ms.
#: CHOL_FAST_POOLIO OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab15-cholpoolio): cholesky 262.4 -> 228.1 ms, residual
#: identical, digest same. KEEP: the FAST + Apple default (the _OFF rollback
#: was deleted 2026-11-18, lane fx-env-dead; see the TOMBSTONE below).
comptime _CHOL_POOL = "MojolearnCholFastPoolIOV3"


# THE STAGE'S LEASE (lane linalg-owner, 2026-11-22). The stage is one buffer
# for the process and the binding releases the GIL around the factor, so two
# fits at once copied their L into the same stage (each could return the
# other's factor) and a larger fit replaced the buffer while a smaller one was
# still copying out of it (use after free). Now the lock word is held from the
# stage's growth through the DMA, the wait and the host copy, as
# X_DECOMP_STAGE's lease does (x_decomp/device.mojo `_down`); the pooled
# device buffers and the measured pinned download stay.
struct _CholStage(Defaultable, Movable):
    var buf: Optional[HostBuffer[DType.float32]]
    var n: Int
    var lock: List[Int64]

    def __init__(out self):
        self.buf = Optional[HostBuffer[DType.float32]]()
        self.n = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime CHOL_STAGE = SharedSlot[_CholStage, "MojolearnCholFastPoolIOStageV2", 2]


def _chol_download(ctx: DeviceContext, da: DeviceBuffer[DType.float32], lp: MutPointer[Float32, MutUntrackedOrigin],
                   cells: Int) raises:
    """L (`cells` floats of `da`) into the caller's `lp` through the kept
    pinned stage, the stage's lock held through growth, DMA, wait and copy."""
    var slot = CHOL_STAGE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    # lane concurrency: the stage is held across a DMA wait, so a second caller (another device's lock holder) yields
    # the CPU while it waits instead of spinning through the copy (one uncontended compare-exchange either way)
    shared_slot_wait_lock(lock)
    try:
        var stage = _chol_stage_ptr(ctx, cells)
        ctx.enqueue_copy(dst_ptr=stage, src_buf=da)
        ctx.synchronize()
        copy_f32(stage, lp, cells)
    finally:
        shared_slot_unlock(lock)


def _chol_stage_ptr(ctx: DeviceContext, cells: Int) raises -> MutPointer[Float32, MutAnyOrigin]:
    """The kept pinned download stage, at least `cells` floats; the caller
    holds the stage's lock (`_chol_download`)."""
    var slot = CHOL_STAGE.get_or_create_ptr()
    if not slot[].buf or slot[].n < cells:
        slot[].buf = Optional[HostBuffer[DType.float32]]()
        slot[].buf = ctx.enqueue_create_host_buffer[DType.float32](cells)
        slot[].n = cells
        ctx.synchronize()
    return MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(slot[].buf.value().unsafe_ptr()))


def cholesky_factor_poolio(
    ap: MutPointer[Float32, MutUntrackedOrigin],
    lp: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float64, MutUntrackedOrigin],
    n: Int,
    jitter: Float32,
) raises -> Int:
    """`cholesky_factor_devio` with CHOL_FAST_POOLIO's IO (see above)."""
    if n <= 0:
        raise Error("cholesky: the matrix must have a positive dimension, got n=" + String(n))
    chol_validate_jitter(jitter)
    var nb = chol_nb_for(n, CHOL_NB_PINNED)
    var cells = n * n
    var ctx = _binding_ctx()
    var da = pool_take[_CHOL_POOL](ctx, cells)
    var ws = pool_take[_CHOL_POOL](ctx, chol_workspace_floats(n, nb))
    var dbad = ctx.enqueue_create_buffer[DType.int32](1)
    var hbad = ctx.enqueue_create_host_buffer[DType.int32](1)
    var dwork = ctx.enqueue_create_buffer[DType.float32](n + 1)
    ctx.synchronize()
    hbad.unsafe_ptr()[unsafe_offset=0] = Int32(0)
    ctx.enqueue_copy(dst_buf=dbad, src_ptr=hbad.unsafe_ptr())
    fold_x_fill(ctx, da, Int(ap), cells)  # the host matrix, or (lane w1132b) the slot a negative word names
    ctx.enqueue_function[chol_devio_check_kernel](
        da.unsafe_ptr(), dbad.unsafe_ptr(), Int32(n), chol_sym_rel_tol(),
        grid_dim=((cells + 255) // 256, 1, 1), block_dim=(256, 1, 1),
    )
    ctx.enqueue_copy(dst_ptr=hbad.unsafe_ptr(), src_buf=dbad)
    ctx.synchronize()
    if hbad.unsafe_ptr()[unsafe_offset=0] != Int32(0):
        # the by-name refusal: the host validator on the caller's matrix
        # (as DEVIO: a pass falls through to the factor)
        var a = List[Float32](unsafe_uninit_length=cells)
        if Int(ap) < 0:  # a slot's: the copy checked above, unchanged yet
            a = _download(ctx, da, cells)
        else:
            copy_f32(ap, a.unsafe_ptr(), cells)
        chol_validate_matrix(a, n, "the matrix")
    var trace = IdentityTrace()
    add_jitter(ctx, da, n, jitter, CHOL_ELEM_TPB)
    var run = potrf_lower(
        ctx, da, ws, n, trace, chol_default_nb_hint(), CHOL_PANEL_TPB, CHOL_ELEM_TPB, defer_ok=True
    )
    comptime if CHOL_FAST_NOSYNC:
        if run.info != 0:
            # the deferred route left a full (not partial) sweep: redo it
            # with the per-panel reads for LAPACK's partial factor
            fold_x_fill(ctx, da, Int(ap), cells)
            add_jitter(ctx, da, n, jitter, CHOL_ELEM_TPB)
            run = potrf_lower(ctx, da, ws, n, trace, chol_default_nb_hint(), CHOL_PANEL_TPB, CHOL_ELEM_TPB)
    var logdet = Float32(0.0)
    if run.info == 0:
        logdet = chol_logdet(ctx, da, dwork, n, trace, CHOL_ELEM_TPB)
    # TOMBSTONE: MOJOLEARN_IDN_CHOL_NB128 (loser: NV 0.92x, AMD 2.29x, avg 1.6x) deleted 2026-10-11 by dd9a3d31b; code recoverable at dd9a3d31b^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_NB128.patch
    if Int(lp) < 0:  # (lane w1144) the state's own hand-off slot, which every later solve copies from
        fold_x_store_into(ctx, Int(lp), da, cells)  # (waits)
    else:
        _chol_download(ctx, da, lp, cells)
    sp.unsafe_store(0, Float64(run.info))
    sp.unsafe_store(1, Float64(run.nb))
    sp.unsafe_store(2, Float64(logdet))
    sp.unsafe_store(3, Float64(jitter))
    pool_give[_CHOL_POOL](da^)
    pool_give[_CHOL_POOL](ws^)
    _ = dbad^
    _ = hbad^
    _ = dwork^
    _ = ctx^
    return run.info


def cholesky_factor_devio(
    ap: MutPointer[Float32, MutUntrackedOrigin],
    lp: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float64, MutUntrackedOrigin],
    n: Int,
    jitter: Float32,
) raises -> Int:
    """`cholesky_factor_host` + the binding's copies, FAST IO (see above):
    writes L into lp (a host address, or the word of a hand-off slot of n x n words) and info, nb, logdet, jitter into sp;
    returns info."""
    # TOMBSTONE: MOJOLEARN_CHOL_FAST_POOLIO_OFF (old path beside the default: DEVIO's fresh pinned host buffer, device
    # matrix and workspace every fit; no IDENTICAL A/B recorded within four weeks, the FAST record EXP:1414 kept POOLIO)
    # deleted 2026-11-18 by lane/fx-env-dead; code recoverable at 0c65d61fed.
    # Restore: git apply experiments/removed/MOJOLEARN_CHOL_FAST_POOLIO_OFF.patch; record in docs/TOMBSTONES.md.
    return cholesky_factor_poolio(ap, lp, sp, n, jitter)


def cholesky_solve_host(
    factor: CholeskyFactor,
    b: List[Float32],
    nrhs: Int,
    solve_tpb: Int = CHOL_SOLVE_TPB,
    check_finite: Bool = True,
) raises -> List[Float32]:
    """`A X = B` given the factor. `b` is `n x nrhs` row-major; the return is
    `X` in the same shape. cuSOLVER's `potrs`.

    **REFUSES A FAILED FACTOR BY NAME.** A factor with `info != 0` has
    unfinished columns whose diagonal is whatever the trailing update last
    wrote, and dividing by those returns infinities and NaNs that look like
    numbers. cuSOLVER's `potrs` would run; this does not. The device-level
    `cho_solve` still trusts its caller, because that is the form a lane
    keeping buffers on the device calls in a loop.
    """
    if factor.info != 0:
        raise Error(
            "cholesky_solve_host: refusing to solve against a failed"
            " factorization (info="
            + String(factor.info)
            + "). The leading minor of order "
            + String(factor.info)
            + " was not positive definite, so the factor is unfinished."
            " Add a ridge (jitter) or fix the matrix"
        )
    var n = factor.n
    if nrhs <= 0:
        raise Error(
            "cholesky_solve_host: nrhs must be positive, got " + String(nrhs)
        )
    if len(b) != n * nrhs:
        raise Error(
            "cholesky_solve_host: the right-hand side holds "
            + String(len(b))
            + " floats, "
            + String(n)
            + " x "
            + String(nrhs)
            + " needs "
            + String(n * nrhs)
        )
    # check_finite False (scipy.linalg.cho_solve, audit w530-t6a): no scan, a NaN propagates as LAPACK potrs lets it
    for i in range(len(b) if check_finite else 0):
        var v = b[i]
        if v != v:
            raise Error(
                "cholesky_solve_host: the right-hand side contains NaN at"
                " flat index "
                + String(i)
                + "; every value must be finite"
            )

    var ctx = _binding_ctx()
    var dl = _upload(ctx, factor.l)
    var db = _upload(ctx, b)
    ctx.synchronize()
    var trace = IdentityTrace()
    trace.header(
        "cholesky solve: n=" + String(n) + " nrhs=" + String(nrhs)
    )
    cho_solve(ctx, dl, db, n, nrhs, trace, solve_tpb)
    ctx.synchronize()
    var x = _download(ctx, db, n * nrhs)
    _ = dl^
    _ = db^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return x^


# ---- THE DEVICE COLUMN'S ONE-SHOT ENTRIES (lane w530-t6, 2026-12-20) ----
# `cholesky_factor_run` / `cholesky_solve_run` were the GP binding's `_cholesky_factor_run` / `_cholesky_solve_run`
# (gaussian_process/gp_binding_entries.mojo), moved word for word so that the Cholesky estimator's device route (the
# GP table's GP_CHOL_FACTOR / GP_CHOL_SOLVE, gaussian_process/gp_native_device.mojo) and the public `linalg.cholesky`,
# `cho_factor` and `cho_solve` (the device linalg table's LIN_OP_CHOL_FACTOR / LIN_OP_CHOL_SOLVE, gemm/linalg_dispatch.mojo)
# call ONE body. `solve_triangular_device` is `linalg.solve_triangular` on a GPU column (LIN_OP_TRSM) over the
# estimator solve's own kernels.


def cholesky_factor_run(
    a: List[Float32],
    n: Int,
    jitter: Float32,
    lp: MutPointer[Float32, MutUntrackedOrigin],
    sp: MutPointer[Float64, MutUntrackedOrigin],
    check_finite: Bool = True,
) raises -> Int:
    """`cholesky_factor_host`, its factor copied to `lp` and info, nb, logdet, jitter (in that order, each widened
    to float64 exactly) to `sp`; returns info. Once per factor call."""
    var f = cholesky_factor_host(a, n, jitter, check_finite=check_finite)
    copy_f32(f.l.unsafe_ptr(), lp, n * n)
    sp.unsafe_store(0, Float64(f.info))
    sp.unsafe_store(1, Float64(f.nb))
    sp.unsafe_store(2, Float64(f.logdet))
    sp.unsafe_store(3, Float64(f.jitter))
    return f.info


def cholesky_solve_run(
    factor: CholeskyFactor,
    b: List[Float32],
    nrhs: Int,
    xp: MutPointer[Float32, MutUntrackedOrigin],
    check_finite: Bool = True,
) raises:
    """`cholesky_solve_host`, X copied to `xp` (n x nrhs). Once per solve call."""
    var x = cholesky_solve_host(factor, b, nrhs, check_finite=check_finite)
    copy_f32(x.unsafe_ptr(), xp, factor.n * nrhs)


def cholesky_solve_given(l_at: Int, n: Int, info: Int, source: Int, nrhs: Int, dst: Int) raises:
    """`cholesky_solve_run` where B, X or both lie in a hand-off slot (`source` and `dst`: a host address, or the
    negative word of a slot, core/fold_x_word.mojo; lane w1132b): the factor's host words go up, or (lane w1144) are copied
    from the slot its fit left them in, B is copied from its slot, and X stays in its own. The same refusals in the same
    order and the same substitutions."""
    if info != 0 or nrhs <= 0:
        # `cholesky_solve_host`'s own words for both, raised before it reads the factor's or B's words
        _ = cholesky_solve_host(CholeskyFactor(List[Float32](), n, info, Float32(0.0), 0, Float32(0.0)), List[Float32](), nrhs)
        return
    var cells = n * nrhs
    var ctx = _binding_ctx()
    var dl = ctx.enqueue_create_buffer[DType.float32](n * n)
    var db = ctx.enqueue_create_buffer[DType.float32](cells)
    fold_x_fill(ctx, dl, l_at, n * n)
    fold_x_fill(ctx, db, source, cells)
    if (lent_marks(ctx, Int(db.unsafe_ptr()), cells) & LENT_NAN) != 0:  # (waits)
        var b = _download(ctx, db, cells)
        for i in range(cells):  # refusal(the first NaN's index, for the words; the call ends here)
            if b[i] != b[i]:
                raise Error("cholesky_solve_host: the right-hand side contains NaN at flat index " + String(i)
                            + "; every value must be finite")
    var trace = IdentityTrace()
    cho_solve(ctx, dl, db, n, nrhs, trace, CHOL_SOLVE_TPB)
    fold_x_emit(ctx, db, dst, cells)  # (waits)
    _ = dl^
    _ = db^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^


def trsm_operand_kernel[flip: Bool, unit: Bool](
    src: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin], n: Int32,
):
    """Cell (i, j) of the lower-storage operand the substitution kernels read: src[j, i] (`flip`: the caller's matrix
    holds its triangle in the UPPER half, whose transpose is the lower factor `trsm_lower` / `trsm_upper` read), and
    1.0 on the diagonal (`unit`: the diagonal is never read from the caller; the kernels' division by an exact 1.0
    returns its dividend, the host's skipped division). Data movement only: no arithmetic on any value."""
    var nn = Int(n)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= nn * nn:
        return
    var i = t // nn
    var j = t - i * nn
    var v: Float32
    comptime if flip:
        v = src[unsafe_offset=j * nn + i]
    else:
        v = src[unsafe_offset=t]
    comptime if unit:
        if i == j:
            v = Float32(1.0)
    dst[unsafe_offset=t] = v


def triangular_solve_on(
    ctx: DeviceContext, mut da: DeviceBuffer[DType.float32], mut db: DeviceBuffer[DType.float32], n: Int, nrhs: Int,
    lower: Bool, trans: Bool, unit: Bool,
) raises -> DeviceBuffer[DType.float32]:
    """`solve_triangular_device`'s launches on device words: `db` (n x nrhs) := T^-1 db, enqueued. The answer is the operand
    the kernels read when it is not `da` itself: named by the caller past its next wait."""
    var cells = n * n
    var flip = not lower
    var dl = ctx.enqueue_create_buffer[DType.float32](cells if (flip or unit) else 1)
    var grid = ((cells + 255) // 256, 1, 1)
    if flip and unit:
        ctx.enqueue_function[trsm_operand_kernel[True, True]](da.unsafe_ptr(), dl.unsafe_ptr(), Int32(n),
                                                              grid_dim=grid, block_dim=(256, 1, 1))
    elif flip:
        ctx.enqueue_function[trsm_operand_kernel[True, False]](da.unsafe_ptr(), dl.unsafe_ptr(), Int32(n),
                                                               grid_dim=grid, block_dim=(256, 1, 1))
    elif unit:
        ctx.enqueue_function[trsm_operand_kernel[False, True]](da.unsafe_ptr(), dl.unsafe_ptr(), Int32(n),
                                                               grid_dim=grid, block_dim=(256, 1, 1))
    # T is lower (the forward substitution) when exactly one of lower / trans holds
    var forward = lower != trans
    var trace = IdentityTrace.disabled()
    if flip or unit:
        if forward:
            trsm_lower(ctx, dl, db, n, nrhs, trace, "linalg.solve_triangular")
        else:
            trsm_upper(ctx, dl, db, n, nrhs, trace, "linalg.solve_triangular")
    else:
        if forward:
            trsm_lower(ctx, da, db, n, nrhs, trace, "linalg.solve_triangular")
        else:
            trsm_upper(ctx, da, db, n, nrhs, trace, "linalg.solve_triangular")
    return dl^


def solve_triangular_device(
    a_address: Int, b_address: Int, x_address: Int, n: Int, nrhs: Int, lower: Bool, trans: Bool, unit: Bool,
) raises:
    """`linalg.solve_triangular` on a GPU column: X (the caller's host n x nrhs float32 output) := T^-1 B, T = a
    (trans False) or a^T (trans True), read from a's `lower` triangle (else its upper). A and B go up once, the
    substitution runs in the estimator solve's own kernels (`trsm_lower`: T lower, forward; `trsm_upper`: T upper,
    back; cholesky/trsm_cell.mojo's cell, the host column's words), X comes down once. The kernels read a LOWER
    factor L: a itself when `lower` (T = L, or T = L^T read in place), else a^T, made on the device by one
    data-movement launch (paid only by an upper-triangle or unit-diagonal call; nothing is computed on the host)."""
    var ctx = _binding_ctx()
    var cells = n * n
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    var db = ctx.enqueue_create_buffer[DType.float32](n * nrhs)
    ctx.enqueue_copy(dst_buf=da, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a_address))
    ctx.enqueue_copy(dst_buf=db, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=b_address))
    var dl = triangular_solve_on(ctx, da, db, n, nrhs, lower, trans, unit)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_address), src_buf=db)
    ctx.synchronize()
    _ = da^
    _ = db^
    _ = dl^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^


def cholesky_logdet_host(factor: CholeskyFactor) raises -> Float32:
    """`log |A|` of the jittered matrix, from the factor that already holds
    it. A function rather than a bare field read so that a caller who reaches
    for `logdet` on a failed factor is refused rather than handed `+0.0`."""
    if factor.info != 0:
        raise Error(
            "cholesky_logdet_host: the factorization failed (info="
            + String(factor.info)
            + "), so there is no determinant to report"
        )
    return factor.logdet


def cholesky_rank1_update_host(
    l: List[Float32], n: Int, ld: Int, eps: Float32
) raises -> List[Float32]:
    """`raft::linalg::choleskyRank1Update`, host in and host out.

    On entry `l` is `ld x ld` row-major holding the factor of the leading
    `(n-1) x (n-1)` block, with the new row of `A` in row `n-1`. On exit row
    `n-1` holds the new row of `L`. Pass a negative `eps` for RAFT's default
    "refuse rather than clamp"; DEVIATION 1633 governs the rest.
    """
    if n <= 0 or ld < n:
        raise Error(
            "cholesky_rank1_update_host: need 0 < n <= ld, got n="
            + String(n)
            + " ld="
            + String(ld)
        )
    if len(l) < ld * ld:
        raise Error(
            "cholesky_rank1_update_host: the factor holds "
            + String(len(l))
            + " floats, ld = "
            + String(ld)
            + " needs "
            + String(ld * ld)
        )
    var ctx = _binding_ctx()
    var dl = _upload(ctx, l)
    var dws = ctx.enqueue_create_buffer[DType.float32](
        chol_rank1_update_workspace_floats(n)
    )
    ctx.synchronize()
    var trace = IdentityTrace()
    trace.header(
        "cholesky rank1: n=" + String(n) + " ld=" + String(ld)
    )
    chol_rank1_update(ctx, dl, dws, n, ld, eps, trace)
    ctx.synchronize()
    var out = _download(ctx, dl, ld * ld)
    _ = dl^
    _ = dws^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return out^
