# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The SVC device table: the device-X solve and the resident query as typed
entries over the existing owners (`svc_fit_host_borrowed`,
`svc_predict_resident_host`). The bodies are those of the by-name bindings
`svc_fit` (its 15-value form) and `svc_predict_resident`
(bindings/_mojolearn_svm.mojo), with the Python argument unpacking removed:
same checks, same owner calls, same info and status words."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from model_selection.device_query_x import QueryFold
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from svm.svc_native_api import (
    SVC_DEVICE_ABI, SVC_DEVICE_FIT, SVC_DEVICE_RESIDENT, SVC_DEVICE_FIT_ADDRESSES, SVC_DEVICE_FIT_INTS,
    SVC_DEVICE_FIT_FLOATS, SVC_DEVICE_RESIDENT_ADDRESSES, SVC_DEVICE_RESIDENT_INTS, SVC_DEVICE_RESIDENT_FLOATS,
    SVC_DEVICE_COUNT,
)
from svm.estimator import svc_fit_host_borrowed
from svm.svm_resident_state import svc_predict_resident_host
from svm.svm_binding_run import svm_c_rows_run, svc_fit_store_run
from svm.svm_there_device import svm_there_run  # lane w1090f: a fit whose y and bounds lie in slots


def _svc_device_fit(a: Pointer[Int, ImmUntrackedOrigin], p: Pointer[Int, ImmUntrackedOrigin],
                    f: Pointer[Float64, ImmUntrackedOrigin]) raises -> Int:
    # a: x, labels, dual, support, vectors, info (8 float64), bounds (0: unweighted)
    # p: n_rows, n_features, kernel, max_iter, nochange_steps, degree, fold base id, fold base rows,
    #    fold index id, scale_gamma;  f: gamma, C, tol, coef0, nu (0: C-SVC)
    var fold = QueryFold(p[unsafe_offset=6], p[unsafe_offset=7], p[unsafe_offset=8])
    var scale_gamma = p[unsafe_offset=9] != 0
    var x_word = 0 if fold.active() else a[unsafe_offset=0]
    var yp = f32_ptr(a[unsafe_offset=1])
    var dp = f32_ptr(a[unsafe_offset=2])
    var sip = i32_ptr(a[unsafe_offset=3])
    var smp = f32_ptr(a[unsafe_offset=4])
    var ip = f64_ptr(a[unsafe_offset=5])
    var n_rows = p[unsafe_offset=0]
    var n_cols = p[unsafe_offset=1]
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_fit: n_rows and n_features must both be positive")
    var y = read_f32(Int(yp), max(0, n_rows))
    var c_rows = svm_c_rows_run(a[unsafe_offset=6], n_rows)
    # DEVIATION 2665: X is not copied into a host List; the fit stages the
    # caller's buffer (or gathers the fold) on the device once.
    var res = svc_fit_host_borrowed(x_word, fold, y, n_rows, n_cols, p[unsafe_offset=2], f[unsafe_offset=0], f[unsafe_offset=1], f[unsafe_offset=2], p[unsafe_offset=3],
                                    p[unsafe_offset=4], p[unsafe_offset=5], f[unsafe_offset=3], c_rows, scale_gamma, f[unsafe_offset=4])
    return svc_fit_store_run(res, dp, sip, smp, ip, n_cols, True)


def _svc_device_resident(a: Pointer[Int, ImmUntrackedOrigin], p: Pointer[Int, ImmUntrackedOrigin],
                         f: Pointer[Float64, ImmUntrackedOrigin]) raises -> Int:
    # a: x (0 with a fold), dual, vectors, dst, status (two int32: finite word, range word)
    # p: n_rows, n_features, n_support, kernel, predict_class, degree, lease, slot, fold base id,
    #    fold base rows, fold index id;  f: b, label0, label1, gamma, cache_size_mib, coef0
    var n_rows = p[unsafe_offset=0]
    var n_cols = p[unsafe_offset=1]
    var n_support = p[unsafe_offset=2]
    var kernel = p[unsafe_offset=3]
    if n_rows <= 0 or n_cols <= 0:
        raise Error("svc_predict: n_rows and n_features must both be positive")
    if n_support < 0:
        raise Error("svc_predict: n_support cannot be negative")
    var dual = a[unsafe_offset=1] if n_support > 0 else 0
    var support = a[unsafe_offset=2] if n_support > 0 and kernel != 4 else 0
    var words = svc_predict_resident_host(p[unsafe_offset=6], p[unsafe_offset=7], a[unsafe_offset=0], n_rows, n_cols, support, dual, n_support,
        Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), kernel, f[unsafe_offset=3], p[unsafe_offset=4] != 0, f[unsafe_offset=4], p[unsafe_offset=5], f[unsafe_offset=5], a[unsafe_offset=3],
        QueryFold(p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10]))
    if a[unsafe_offset=4] != 0:
        var status = i32_ptr(a[unsafe_offset=4])
        status[unsafe_offset=0] = words[0]
        status[unsafe_offset=1] = words[1]
    return n_rows


from core.device_work_lock import DeviceWorkHold, device_work_entry


def svc_device_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _svc_device_native_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _svc_device_native_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if not result or (operation != SVC_DEVICE_FIT and operation != SVC_DEVICE_RESIDENT):
            if result and operation > SVC_DEVICE_RESIDENT and operation < SVC_DEVICE_COUNT:
                # a fit whose y and bounds lie in slots (lane w1090f; svm/svm_there_api.mojo SVM_THERE_*)
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = svm_there_run(operation, aa, na, pp,
                                                                                                  np, ff, nf)
                return 0
            raise Error("SVC device ABI: invalid operation/result")
        var addresses = SVC_DEVICE_FIT_ADDRESSES if operation == SVC_DEVICE_FIT else SVC_DEVICE_RESIDENT_ADDRESSES
        var integers = SVC_DEVICE_FIT_INTS if operation == SVC_DEVICE_FIT else SVC_DEVICE_RESIDENT_INTS
        var floats = SVC_DEVICE_FIT_FLOATS if operation == SVC_DEVICE_FIT else SVC_DEVICE_RESIDENT_FLOATS
        if na != addresses or np != integers or nf != floats:
            raise Error("SVC device ABI: invalid request spans")
        if not aa or not pp or not ff:
            raise Error("SVC device ABI: null request spans")
        var a = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=aa)
        var p = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=pp)
        var f = Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=ff)
        var value = 0
        if operation == SVC_DEVICE_FIT:
            value = _svc_device_fit(a, p, f)
        else:
            value = _svc_device_resident(a, p, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct SvcDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(SVC_DEVICE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(svc_device_native_v1)


comptime _SLOT = "MojolearnSvcDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnSvcDeviceFastV1"
comptime SVC_DEVICE_API = SharedSlot[SvcDeviceAPI, _SLOT]
