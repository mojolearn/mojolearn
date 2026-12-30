# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Device-resident fitted state of the kernel SVMs (lane ne1-a-gp-svm,
workstream A; row N376).

`svc_predict_binding` and `svr_predict_binding` copied the query, the dual
coefficients and the whole support matrix into host lists under the GIL on
every call, `svc_predict` uploaded all three again, and the result came back
as a list the binding copied into the output. Here, for a lease the public
door holds (bindings/svc_kernel_native.mojo through
bindings/fitted_resident_door.mojo), each fitted machine's support rows and
dual coefficients are uploaded once into the SVM binding's store
(`core/fitted_resident_store.mojo`), slot = the machine's index (the
one-vs-one pairs of a multiclass SVC are slots 0 .. P-1); the query crosses
from the caller's memory straight to the device and the decisions are
copied straight into the caller's output. Lease 0 uploads the model for the
call only, from the caller's memory (no host list either way).

Not resident: a model with no support vectors (its decision is the bias; no
upload exists) and kernel='precomputed' over host words (its query is the
cross-kernel the caller gathered, flushed on the host as before): both keep
the host-list route `svc_predict_host`. A cross-kernel gathered into a
hand-off slot is read there (`_svm_resident_decide`, lease 0).

WHAT DOES NOT CHANGE. The decisions are `svc_predict_dev_into`
(svm/impl/svc_impl.mojo), the launches `svc_predict` runs after its own
uploads, over the same bytes. The bits are the same.

THE QUERY (lane a7a-device-x-svm-gp-krr, 2026-11-09). The query is a
`DeviceQueryX` (model_selection/device_query_x.mojo): host words copied
once, or a device slot's rows (a hand-off X, a search's fold) read where they
lie, with the status words read back with the decisions. The entries return
the two words and the member refuses in scikit-learn's wording; the
synchronising `check_finite_device` scan and its DEVIATION 636 text are gone
from this route.
"""
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from core.device_plan import device_plan_current
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_emit
from core.identity_trace import IdentityTrace
from core.hostptr import read_f32
from core.fitted_resident_store import (
    FittedResidentStore,
    fitted_lease_open,
    fitted_lease_close,
    fitted_resident_view,
)
# TOMBSTONE: check_finite_device on the resident query (the synchronising first-non-finite scan, DEVIATION 636 text) removed 2026-11-09 by lane a7a-device-x-svm-gp-krr: the query's finite word rides back with the decisions (core/device_query_x.mojo). Never reached main: recoverable at 5b5490960d.
from model_selection.device_query_x import DeviceQueryX, resident_query_x, resident_query_x_done
from svm.estimator import _family_ctx, _kernel_params, svc_predict_host, svr_predict_host
from svm.impl.svc_impl import svc_nan_decision_error, svc_predict_batch_rows, svc_predict_dev_into
from core.query_x_held import QUERY_X_DECISION_SLOT
from svm.impl.svm_parameter import KERNEL_PRECOMPUTED, SvmModel
from core.shared_slot import SharedSlot


# One store per numeric tier, next to that tier's SVM context.
comptime SVM_RESIDENT_STORE = SharedSlot[FittedResidentStore, ( "MojolearnSvmResidentFittedIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSvmResidentFittedFastV1" )]


def svm_resident_store() raises -> Pointer[FittedResidentStore, MutAnyOrigin]:
    return SVM_RESIDENT_STORE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


# THE TIER IS PART OF THE TYPE (lane fast-tier-coexist, 2026-11-29). Mojo's
# Python type registry is one per process and keys a type by its id, the
# struct's path plus its parameters. The identical and fast builds of
# `_mojolearn_svm` both register this owner, and a process loads both
# (`_native_family_bridge.connect_bindings`, a per-call `numeric_mode=`): with
# one id the second `add_type` aborted the import ("multiple Python type
# objects bound to Mojo type", L40S smoke 88995a9c04). MODE keeps the two
# apart, as SessionLifetime's (autograd/session_lifetime.mojo), so each tier's
# owner closes its lease in its own tier's store with its own tier's code.
# MODE is never read: it only names the type.
comptime SvmResidentLease = SvmResidentLeaseTier[GLOBAL_NUMERIC_MODE]


struct SvmResidentLeaseTier[MODE: Int](Movable, Writable):
    """The native owner of one fitted state's lease: dropping it frees the
    device copies of every machine (a refit, a replaced fitted array, the
    model's death)."""

    var lease: Int

    def __init__(out self, lease: Int):
        self.lease = lease

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SvmResidentLease(open=", self.lease != 0, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def __deinit__(deinit self):
        if self.lease != 0:
            try:
                fitted_lease_close(svm_resident_store(), self.lease)
            except:
                pass


def svm_resident_lease_open() raises -> Int:
    return fitted_lease_open(svm_resident_store())


def given_kernel_flush(src: MutPointer[Float32, MutAnyOrigin], dst: MutPointer[Float32, MutAnyOrigin], words: Int64):
    """Each word flushed (checks/numerics.mojo `ftz`), a stride a thread."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(words):
        dst[unsafe_offset=t] = ftz(src[unsafe_offset=t])
        t += Int(grid_dim.x) * Int(block_dim.x)


def _svm_resident_decide(
    lease: Int,
    slot: Int,
    x_addr: Int,
    n_rows: Int,
    n_cols: Int,
    sv_addr: Int,
    dual_addr: Int,
    n_support: Int,
    model: SvmModel,
    kernel: Int,
    gamma: Float64,
    predict_class: Bool,
    buffer_size_mib: Float64,
    degree: Int,
    coef0: Float64,
    out_addr: Int,
    header: String,
) raises -> Tuple[Int32, Int32]:
    """The resident decision of one machine, written as n_rows float32 at
    `out_addr`. `model` carries the scalars only (n_support, n_cols, b, the
    label pair). The query is host words at `x_addr`, or the slot a negative
    word names. Returns the query's two status words: both 0 for a
    finite query; otherwise the caller refuses and discards
    `out_addr`'s rows."""
    var kp = _kernel_params(kernel, gamma, degree, coef0)
    var ctx = _family_ctx()
    var card = IdentityTrace()
    card.header(header)
    var plan = device_plan_current("MOJOLEARN_SVM_DEVICE_COUNT")
    # fix-svc-query-resident: the lease's held query buffers (no device or
    # pinned allocation, no fill launch per call); per-call for
    # lease 0 (core/query_x_held.mojo).
    var store = svm_resident_store()
    var qx = resident_query_x(store, ctx, lease, x_addr, n_rows, n_cols)
    var n_batch = svc_predict_batch_rows(n_rows, n_support, buffer_size_mib)
    # (kernel='precomputed', a query in a slot: the decision reads the duals alone, which stand in the support rows' place)
    var given_kernel = kernel == KERNEL_PRECOMPUTED
    var held = fitted_resident_view(store, ctx, lease, slot, [dual_addr if given_kernel else sv_addr, dual_addr],
                                    [n_support if given_kernel else n_support * n_cols, n_support])
    var sv = held.bufs[0].copy()
    var dual = held.bufs[1].copy()
    # flag-svc-infer (2026-11-15): the decisions go straight to `out_addr`
    # and their NaN test (DEVIATION 637) runs on the device into the query's
    # third status word, all behind svc_predict_dev_into's one
    # synchronisation (no pinned download, host List or host row scan, no
    # second host copy into the output). A flagged query's rows in
    # `out_addr` are discarded by the door's refusal, as before.
    var qx_x = qx.x.copy()  # a handle copy: the same device words
    if given_kernel:
        # a given kernel's subnormal cells are zeros in the decision, as `svc_predict` flushes them on the host (a computed
        # kernel's cell already is); into a buffer of this call, for the query's words may be the slot itself
        var words_n = n_rows * n_cols
        qx_x = ctx.enqueue_create_buffer[DType.float32](words_n)
        ctx.enqueue_function[given_kernel_flush](qx.x.unsafe_ptr(), qx_x.unsafe_ptr(), Int64(words_n),
                                                 grid_dim=max(1, min((words_n + 255) // 256, 65535)), block_dim=256)
    var status = qx.status_buffer()
    var nan = False
    try:
        nan = svc_predict_dev_into(
            ctx, model, qx_x, sv, dual, n_rows, n_cols, n_batch, kp, predict_class, card, plan,
            out_addr, status, qx.words_addr(), QUERY_X_DECISION_SLOT, qx.flag_value(),
        )
    except error:
        if qx.flagged(ctx):
            var flagged = (qx.finite_word(), qx.range_word())
            resident_query_x_done(store, lease, qx^)
            return flagged
        raise error^
    var words = (qx.finite_word(), qx.range_word())
    if nan and words[0] == 0 and words[1] == 0:
        # A finite query whose decisions overflowed: DEVIATION 637's refusal
        # (a non-finite query is the input's fault: the door refuses it).
        # (decisions left in a slot, a negative address: the refusal names no row, lane w1041)
        var refusal = svc_nan_decision_error(out_addr, n_rows if out_addr > 0 else 0)
        resident_query_x_done(store, lease, qx^)
        raise refusal^
    # Back to the lease after the call's synchronisation (words read).
    resident_query_x_done(store, lease, qx^)
    _ = qx_x^
    _ = status^
    _ = sv^
    _ = dual^
    _ = held^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^
    return words


def _svm_predict_checks(who: String, n_rows: Int, n_cols: Int, n_support: Int, kernel: Int,
                        buffer_size_mib: Float64, x_addr: Int, out_addr: Int) raises:
    """The `svc_predict_host` / `svr_predict_host` refusals that do not read
    the arrays, in their order, plus the null addresses."""
    if n_rows <= 0:
        raise Error(who + ": n_rows must be at least one")
    if n_cols <= 0:
        raise Error(who + ": n_cols must be at least one")
    if n_support < 0:
        raise Error(who + ": n_support cannot be negative")
    if not (buffer_size_mib > 0.0):
        raise Error(
            who + ": the predict buffer (cache_size) must be a"
            " positive number of MiB, got " + String(buffer_size_mib)
        )
    if x_addr == 0 or out_addr == 0:
        raise Error(who + ": a query or output address is null")


def _svm_bias_decide(x_addr: Int, n_rows: Int, n_cols: Int, b: Float32, label0: Float32, label1: Float32,
                     predict_class: Bool, out_addr: Int) raises -> Tuple[Int32, Int32]:
    """A machine with no support row whose query or answer is a hand-off slot (a negative word; audit w1041a): the
    decision is the bias, `svc_predict`'s own rule for host words, filled on the device and left where the caller asks;
    the query's words are tested on the device. (Before: the host-list route read the slot's word as an address.)"""
    if n_rows <= 0 or n_cols <= 0 or x_addr == 0 or out_addr == 0:
        raise Error("svm predict: a query needs rows, columns and an output")
    var ctx = _family_ctx()
    var qx = DeviceQueryX(ctx, x_addr, n_rows, n_cols)
    var v = ftz(Float32(0.0) + b)
    if predict_class:
        v = label0 if v < Float32(0.0) else label1
    var filled = ctx.enqueue_create_buffer[DType.float32](n_rows)
    enqueue_fill[DType.float32](ctx, filled, v)
    fold_x_emit(ctx, filled, out_addr, n_rows)  # waits: the query's status words are home too
    var words = (qx.finite_word(), qx.range_word())
    _ = filled^
    _ = qx^
    _ = ctx^
    return words


def svc_predict_resident_host(
    lease: Int,
    slot: Int,
    x_addr: Int,
    n_rows: Int,
    n_cols: Int,
    sv_addr: Int,
    dual_addr: Int,
    n_support: Int,
    b: Float32,
    label0: Float32,
    label1: Float32,
    kernel: Int,
    gamma: Float64,
    predict_class: Bool,
    buffer_size_mib: Float64,
    degree: Int,
    coef0: Float64,
    out_addr: Int,
) raises -> Tuple[Int32, Int32]:
    """`svc_predict_host` over the caller's memory (or a device slot), the
    machine's support rows and duals read from slot `slot` of `lease`;
    writes n_rows float32 at `out_addr`. Returns the query's two status
    words."""
    if n_support == 0 or (kernel == KERNEL_PRECOMPUTED and x_addr > 0):
        # The host-list route (see the module note): the query in host words, the answer there or, for a negative
        # `out_addr`, left in the hand-off slot it names (audit w1041a).
        if n_support == 0 and (x_addr < 0 or out_addr < 0):
            return _svm_bias_decide(x_addr, n_rows, n_cols, b, label0, label1, predict_class, out_addr)
        var xl = read_f32(x_addr, n_rows * n_cols if n_rows > 0 and n_cols > 0 else 0)
        var dl = List[Float32]()
        if n_support > 0:
            dl = read_f32(dual_addr, n_support)
        var decided = svc_predict_host(
            xl, n_rows, n_cols, List[Float32](), dl, n_support, b, label0, label1,
            kernel, gamma, predict_class, buffer_size_mib, degree, coef0, min(out_addr, 0),
        )
        if out_addr > 0:
            unsafe_memcpy(
                dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr),
                src=decided.unsafe_ptr(),
                count=len(decided),
            )
        return (Int32(0), Int32(0))
    _svm_predict_checks(String("svc_predict_host"), n_rows, n_cols, n_support, kernel, buffer_size_mib,
                        x_addr, out_addr)
    if (sv_addr == 0 and kernel != KERNEL_PRECOMPUTED) or dual_addr == 0:
        raise Error("svc_predict_host: a support or dual address is null")
    var model = SvmModel()
    model.n_support = n_support
    model.n_cols = n_cols
    model.b = b
    model.support_idx = List[Int32]()
    model.n_classes = 2
    model.unique_labels = List[Float32]()
    model.unique_labels.append(label0)
    model.unique_labels.append(label1)
    model.n_iter = 0
    var words = _svm_resident_decide(
        lease, slot, x_addr, n_rows, n_cols, sv_addr, dual_addr, n_support, model,
        kernel, gamma, predict_class, buffer_size_mib, degree, coef0, out_addr,
        "svc_predict_host: n_rows=" + String(n_rows) + " n_cols=" + String(n_cols)
        + " n_support=" + String(n_support) + " kernel=" + String(kernel)
        + " gamma=" + String(gamma)
        + " predict_class=" + String(predict_class)
        + " buffer_mib=" + String(buffer_size_mib),
    )
    _ = model^
    return words


def svr_predict_resident_host(
    lease: Int,
    slot: Int,
    x_addr: Int,
    n_rows: Int,
    n_cols: Int,
    sv_addr: Int,
    dual_addr: Int,
    n_support: Int,
    b: Float32,
    kernel: Int,
    gamma: Float64,
    buffer_size_mib: Float64,
    degree: Int,
    coef0: Float64,
    out_addr: Int,
) raises -> Tuple[Int32, Int32]:
    """`svr_predict_host` over the caller's memory (or a device slot), the
    support rows and duals read from slot `slot` of `lease`; writes n_rows
    float32 at `out_addr`. Returns the query's two status words."""
    if n_support == 0 or (kernel == KERNEL_PRECOMPUTED and x_addr > 0):
        if n_support == 0 and (x_addr < 0 or out_addr < 0):
            return _svm_bias_decide(x_addr, n_rows, n_cols, b, Float32(0), Float32(0), False, out_addr)
        var xl = read_f32(x_addr, n_rows * n_cols if n_rows > 0 and n_cols > 0 else 0)
        var dl = List[Float32]()
        if n_support > 0:
            dl = read_f32(dual_addr, n_support)
        var decided = svr_predict_host(
            xl, n_rows, n_cols, List[Float32](), dl, n_support, b, kernel, gamma,
            buffer_size_mib, degree, coef0, min(out_addr, 0),
        )
        if out_addr > 0:
            unsafe_memcpy(
                dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=out_addr),
                src=decided.unsafe_ptr(),
                count=len(decided),
            )
        return (Int32(0), Int32(0))
    _svm_predict_checks(String("svr_predict_host"), n_rows, n_cols, n_support, kernel, buffer_size_mib,
                        x_addr, out_addr)
    if (sv_addr == 0 and kernel != KERNEL_PRECOMPUTED) or dual_addr == 0:
        raise Error("svr_predict_host: a support or dual address is null")
    var model = SvmModel()
    model.n_support = n_support
    model.n_cols = n_cols
    model.b = b
    model.support_idx = List[Int32]()
    model.n_classes = 0
    var dummy_labels: List[Float32] = [Float32(-1.0), Float32(1.0)]
    model.unique_labels = dummy_labels^
    model.n_iter = 0
    var words = _svm_resident_decide(
        lease, slot, x_addr, n_rows, n_cols, sv_addr, dual_addr, n_support, model,
        kernel, gamma, False, buffer_size_mib, degree, coef0, out_addr,
        "svr_predict_host: n_rows=" + String(n_rows) + " n_cols=" + String(n_cols)
        + " n_support=" + String(n_support) + " kernel=" + String(kernel)
        + " gamma=" + String(gamma)
        + " buffer_mib=" + String(buffer_size_mib),
    )
    _ = model^
    return words
