# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-resident KernelRidge fit (lane migrate-classical-b2).

`KernelRidge.predict` used to upload `X_fit_` (n x d) and `dual_coef_`
(n x t) on every call. The first predict after a fit (or a load) now
uploads them ONCE through `kernel_ridge_resident_prepare`; the handle lives
in the model's `_resident_holder` with the binding that minted it
(bindings/kernel_methods_native.mojo), and every later predict reads the
device copies (`kernel_ridge_predict_resident`). Released by a refit, a
change of either fitted array, or the native finalizer
(bindings/host_archive_lifetime.mojo "entry" plans).

The registry is `neighbors/resident_index.mojo`'s (DEVIATION 2921): one
process-wide `_Global` keyed by an increasing handle; an entry owns its
context and buffers, the buffers destroyed first (DEVIATION 1946).

THREADS (lane p3-svm-gp-kernel, hazard class B). Prepare and predict run
with the GIL released (bindings/_mojolearn_kernel_methods.mojo and the
descriptor route), so a first predict of another model can insert (a
rehash moves entries) or a refit can release a handle while a predict
reads its entry. Every registry read and write now takes the registry's
lock word for one dictionary step only (the pattern of
cluster/resident_centers.mojo): prepare uploads outside the lock and then
inserts, release pops under the lock and destroys outside it, and predict
copies the entry's context and buffer HANDLES (reference counted, the
memory is shared) under the lock, so a release while a predict runs drops
only the registry's references.

WHAT DOES NOT CHANGE. The upload is `_upload_ptr`, the pointer route's
(KRR_IDN_PTR_IN), and the predict is `kernel_ridge_predict_dev`, whichever
way the fitted rows came to the device.

THE HELD QUERY (lane fix-svc-query-resident, 2026-11-14). A handle also
holds its predict query buffers (`QueryXBuffers`, core/query_x_held.mojo):
taken by one predict under the lock, given back after its synchronisation
(kept while the handle is live and the bytes fit an eighth of the device
memory, read once), freed with the handle at release.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.identity_trace import IdentityTrace
from model_selection.device_query_x import DeviceQueryX
from core.query_x_held import QueryXBuffers
from svm.impl.svm_parameter import KernelParams
from kernel_methods.estimator import (
    _family_ctx,
    _upload_checked,
    _upload_ptr,
    kernel_ridge_predict_dev,
    kernel_ridge_predict_members_dev,
    krr_chi2_fold_check,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock


struct ResidentKernelRidge(Movable):
    """One fit's `X_fit_` (n x d) and `dual_coef_` (n x t) on the device."""

    var ctx: DeviceContext
    var x_fit: DeviceBuffer[DType.float32]
    var dual: DeviceBuffer[DType.float32]
    var n: Int
    var d: Int
    var t: Int

    def __init__(out self, xfit_addr: Int, dual_addr: Int, n: Int, d: Int, t: Int) raises:
        if xfit_addr == 0 or dual_addr == 0:
            raise Error("kernel_ridge_resident_prepare: null X_fit or dual address")
        if n <= 0 or d <= 0 or t <= 0:
            raise Error(
                "kernel_ridge_predict: the model needs positive n, d and n_targets, got "
                + String(n) + ", " + String(d) + ", " + String(t)
            )
        var ctx = _family_ctx()
        var x_fit = _upload_ptr(ctx, xfit_addr, n * d)
        var dual = _upload_ptr(ctx, dual_addr, n * t)
        self.n = n
        self.d = d
        self.t = t
        self.x_fit = x_fit^
        self.dual = dual^
        self.ctx = ctx^

    def __deinit__(deinit self):
        # The buffers before the context they were created on (DEVIATION 1946).
        _ = self.dual^
        _ = self.x_fit^
        _ = self.ctx^


struct KernelRidgeResidentRegistry(Defaultable, Movable):
    var entries: Dict[Int, ResidentKernelRidge]
    # The held predict query of each live handle (see the module note) and
    # the byte bound one may keep (an eighth of the device memory, read at
    # the first give-back; 0 until then).
    var queries: Dict[Int, QueryXBuffers]
    var query_cap: Int
    var next_id: Int
    # One lock word: prepare and predict run with the GIL released (see the module note).
    var lock: List[Int64]

    def __init__(out self):
        self.entries = Dict[Int, ResidentKernelRidge]()
        self.queries = Dict[Int, QueryXBuffers]()
        self.query_cap = 0
        self.next_id = 1
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime KRR_RESIDENT_REGISTRY = SharedSlot[KernelRidgeResidentRegistry, ( "MojolearnKernelRidgeResidentIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnKernelRidgeResidentFastV1" )]


def _krr_registry() raises -> Pointer[KernelRidgeResidentRegistry, MutAnyOrigin]:
    return KRR_RESIDENT_REGISTRY.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _krr_lock(state: Pointer[KernelRidgeResidentRegistry, MutAnyOrigin]) raises:
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)  # (held for one dictionary step only)


def _krr_unlock(state: Pointer[KernelRidgeResidentRegistry, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_unlock(word)


struct _KrrResidentView(Movable):
    """A predict's own copies of one entry's context and buffer HANDLES
    (reference counted, the memory is shared) and its shape words."""

    var ctx: DeviceContext
    var x_fit: DeviceBuffer[DType.float32]
    var dual: DeviceBuffer[DType.float32]
    var n: Int
    var d: Int
    var t: Int

    def __init__(out self, var ctx: DeviceContext, var x_fit: DeviceBuffer[DType.float32],
                 var dual: DeviceBuffer[DType.float32], n: Int, d: Int, t: Int):
        self.ctx = ctx^
        self.x_fit = x_fit^
        self.dual = dual^
        self.n = n
        self.d = d
        self.t = t

    def __deinit__(deinit self):
        # The buffers before the context they were created on (DEVIATION 1946).
        _ = self.dual^
        _ = self.x_fit^
        _ = self.ctx^


def kernel_ridge_resident_prepare(xfit_addr: Int, dual_addr: Int, n: Int, d: Int, t: Int) raises -> Int:
    """Upload the fitted arrays once; the handle every later predict names. `xfit_addr` may be THE FOLD X WORD of a slot
    (negative, core/fold_x_device.mojo; lane w1090f): the rows are then copied device to device into the handle's own
    buffer, and nothing of the slot is read after this returns."""
    var state = _krr_registry()
    # The upload runs outside the lock; only the dictionary step is locked.
    var entry = ResidentKernelRidge(xfit_addr, dual_addr, n, d, t)
    _krr_lock(state)
    try:
        if state[].next_id == 9223372036854775807:
            raise Error("resident KernelRidge handle space exhausted")
        var handle = state[].next_id
        state[].next_id += 1
        state[].entries[handle] = entry^
        _krr_unlock(state)
        return handle
    except error:
        _krr_unlock(state)
        raise error^


def kernel_ridge_resident_rows(handle: Int, dst: Int) raises:
    """The handle's `X_fit_`, n x d float32 words, into the host words at `dst` (lane w1090f): what a state that was fitted
    on rows in a device slot answers `X_fit_` with, the first time it is asked."""
    var view = _krr_locked_view(_krr_registry(), handle)
    view.ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst), src_buf=view.x_fit)
    view.ctx.synchronize()
    _ = view^


def _krr_locked_pop(state: Pointer[KernelRidgeResidentRegistry, MutAnyOrigin],
                    handle: Int) raises -> ResidentKernelRidge:
    _krr_lock(state)
    try:
        if handle not in state[].entries:
            raise Error("unknown or released resident KernelRidge handle")
        var popped = state[].entries.pop(handle)
        _krr_unlock(state)
        return popped^
    except error:
        _krr_unlock(state)
        raise error^


def _krr_query_take(state: Pointer[KernelRidgeResidentRegistry, MutAnyOrigin],
                    handle: Int) raises -> Optional[QueryXBuffers]:
    """The handle's held query buffers for one predict (empty when it holds
    none or another predict has them)."""
    var taken = Optional[QueryXBuffers]()
    _krr_lock(state)
    if handle in state[].queries:
        try:
            taken = Optional[QueryXBuffers](state[].queries.pop(handle))
        except:
            pass
    _krr_unlock(state)
    return taken^


def _krr_query_put(state: Pointer[KernelRidgeResidentRegistry, MutAnyOrigin], ctx: DeviceContext,
                   handle: Int, var qx: DeviceQueryX) raises:
    """Give a predict's held query buffers back to the handle (kept while
    the handle is live, its slot empty and the bytes fit `query_cap`);
    per-call buffers and refused ones are freed outside the lock."""
    if not qx.bufs.held():
        _ = qx^
        return
    if state[].query_cap == 0:
        # Read once per process (the fitted store's rule: an eighth of the
        # device memory), outside the lock; a racing second read writes the
        # same value.
        var mem = ctx.get_memory_info()
        var cap = Int(mem[1]) // 8
        state[].query_cap = cap if cap > 0 else 1
    var bufs = qx^.release()
    var dropped = Optional[QueryXBuffers]()
    _krr_lock(state)
    var keep = (
        handle in state[].entries
        and handle not in state[].queries
        and bufs.capacity * 4 <= state[].query_cap
    )
    if keep:
        state[].queries[handle] = bufs^
    else:
        dropped = Optional[QueryXBuffers](bufs^)
    _krr_unlock(state)
    _ = dropped^


def kernel_ridge_resident_release(handle: Int) raises:
    """Drop the device copies and the held query; a released handle is
    refused by every later call."""
    var state = _krr_registry()
    var released = _krr_locked_pop(state, handle)
    var query = _krr_query_take(state, handle)
    # Destroyed outside the lock: a predict still running holds its own
    # handle copies of the context and the buffers.
    _ = query^
    _ = released^


def _krr_locked_view(state: Pointer[KernelRidgeResidentRegistry, MutAnyOrigin],
                     handle: Int) raises -> _KrrResidentView:
    _krr_lock(state)
    try:
        if handle not in state[].entries:
            raise Error("unknown or released resident KernelRidge handle")
        ref entry = state[].entries[handle]
        var view = _KrrResidentView(entry.ctx.copy(), entry.x_fit.copy(), entry.dual.copy(),
                                    entry.n, entry.d, entry.t)
        _krr_unlock(state)
        return view^
    except error:
        _krr_unlock(state)
        raise error^


def kernel_ridge_predict_members(handle: Int, xnew_addr: Int, n: Int, d: Int, t: Int, kp: KernelParams, n_query: Int,
                                 duals: List[Int], outs: List[Int]) raises -> Tuple[Int32, Int32]:
    """`kernel_ridge_predict_resident` for several fits over the rows of ONE handle (KM_OP_KRR_PREDICT_MEMBERS; lane w1448):
    its X_fit_ and its held query buffers, and each fit's own duals (`kernel_ridge_predict_members_dev`)."""
    if xnew_addr == 0 or n_query < 1:
        raise Error("kernel_ridge_predict_members: null or empty X")
    var state = _krr_registry()
    var view = _krr_locked_view(state, handle)
    if view.n != n or view.d != d or view.t != t:
        raise Error("kernel_ridge_predict_members: the handle holds a fit of another shape")
    var qx = DeviceQueryX.held(view.ctx, xnew_addr, n_query, d, _krr_query_take(state, handle))
    kernel_ridge_predict_members_dev(view.ctx, qx.x, view.x_fit, n, d, t, kp, n_query, duals, outs)
    var words = (qx.finite_word(), qx.range_word())
    var failure = String("")
    if words[0] == 0 and words[1] == 0:
        try:
            krr_chi2_fold_check(view.ctx, qx.x, xnew_addr, n_query * d, kp)  # (a fold slot's x >= 0)
        except problem:
            failure = String(problem)
    _krr_query_put(state, view.ctx, handle, qx^)
    _ = view^
    if failure.byte_length() > 0:
        raise Error(failure)
    return words


def kernel_ridge_predict_resident[out_origin: MutOrigin, //](
    handle: Int,
    xnew_addr: Int,
    n: Int,
    d: Int,
    t: Int,
    kp: KernelParams,
    n_query: Int,
    output: MutPointer[Float32, out_origin],
    mut trace: IdentityTrace,
) raises -> Tuple[Int32, Int32]:
    """KernelRidge's predict over the handle's fitted arrays: the query read
    with its finite status (core/device_query_x.mojo, lane a7a; host words,
    or the slot's a negative word names), then `kernel_ridge_predict_dev`.
    Returns the query's (finite word, range word); the caller refuses a
    flagged query."""
    if xnew_addr == 0:
        raise Error("kernel_ridge_predict: null X_fit, dual or X address")
    if n <= 0 or d <= 0 or t <= 0:
        raise Error(
            "kernel_ridge_predict: the model needs positive n, d and n_targets, got "
            + String(n) + ", " + String(d) + ", " + String(t)
        )
    var state = _krr_registry()
    var view = _krr_locked_view(state, handle)
    if view.n != n or view.d != d or view.t != t:
        raise Error(
            "kernel_ridge_predict_resident: the handle holds a " + String(view.n) + " x " + String(view.d)
            + " fit with " + String(view.t) + " targets, the call names " + String(n) + " x "
            + String(d) + " with " + String(t)
        )
    # TOMBSTONE: _upload_checked on the predict query (synchronising scan, DEVIATION 1686 text) removed 2026-11-09 by lane a7a-device-x-svm-gp-krr; recoverable at 5b5490960d (docs/TOMBSTONES.md).
    # fix-svc-query-resident: the handle's held query buffers (no device or
    # pinned allocation, no fill launch per call; core/query_x_held.mojo).
    # TOMBSTONE: MOJOLEARN_IDN_QUERY_X_HELD_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    var qx = DeviceQueryX.held(view.ctx, xnew_addr, n_query, d, _krr_query_take(state, handle))
    # kernel_ridge_predict_dev synchronises before its read-back: the status
    # words copied after the query are valid below.
    kernel_ridge_predict_dev(view.ctx, qx.x, view.x_fit, view.dual, n, d, t, kp, n_query, output, trace)
    var words = (qx.finite_word(), qx.range_word())
    var failure = String("")
    if words[0] == 0 and words[1] == 0:
        try:
            krr_chi2_fold_check(view.ctx, qx.x, xnew_addr, n_query * d, kp)  # a fold slot's x >= 0 (lane vdf-scope-linear3)
        except problem:
            failure = String(problem)
    _krr_query_put(state, view.ctx, handle, qx^)
    if failure.byte_length() > 0:
        _ = view^
        raise Error(failure)
    _ = view^
    return words
