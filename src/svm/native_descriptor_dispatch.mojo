# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Common private descriptor ABI over existing SVC solver/predict owners.
# No estimator-specific provider, Python dependency or new numerical route.
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32, copy_f32
from svm.operation_metadata import SVC_ABI_NAME
from svm.native_descriptor_schema import svc_binary_spans
from svm.native_epilogue_dispatch import svc_native_epilogue, svc_native_platt, svc_native_splitmix
from checks.numerics import GLOBAL_NUMERIC_MODE
from svm.native_auxiliary_dispatch import svc_native_auxiliary
from svm.native_svr_dispatch import native_svr_fit, native_svr_predict
from svm.estimator import svc_fit_host_borrowed, svc_predict_host
from svm.svm_binding_run import svm_c_rows_run, svm_host_rows_run, svm_slot_word
from core.shared_slot import SharedSlot
from model_selection.device_query_x import QueryFold


def svc_binary_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op >= 8:
        return svc_native_auxiliary(op, a, p)
    if op == 2:
        return svc_native_epilogue(a[0], a[1], a[2], a[3], p, f)
    if op == 3:
        return svc_native_platt(a[0], a[1], a[2], p[0])
    if op == 4:
        return svc_native_splitmix(a[0], p[0], p[1], p[2])
    if op == 5:
        return GLOBAL_NUMERIC_MODE
    if op == 6:
        return native_svr_fit(a, p, f)
    if op == 7:
        return native_svr_predict(a, p, f)
    var n = p[0]
    var d = p[1]
    if op == 0:
        # Same pointer admission/refusal order as the existing Python door.
        var xp = f32_ptr(a[0])
        var yp = f32_ptr(a[1])
        var dp = f32_ptr(a[2])
        var sip = i32_ptr(a[3])
        var smp = f32_ptr(a[4])
        var ip = f64_ptr(a[5])
        if n <= 0 or d <= 0:
            raise Error("svc_fit: n_rows and n_features must both be positive")
        # (lane w1090f) a pair's labels and bounds may each lie in a slot (a negative word), read there
        var y = svm_host_rows_run(Int(yp), n)
        var bounds = svm_c_rows_run(a[6], n)
        # The descriptor door tests X on the host before this call
        # (bindings/svc_kernel_native.mojo, lane a8a); no fold reaches it.
        var result = svc_fit_host_borrowed(Int(xp), QueryFold.none(), y, n, d,
            p[2], f[0], f[1], f[2], p[3], p[4], p[5], f[3], bounds, False, f[4],
            svm_slot_word(a[1]), svm_slot_word(a[6]))
        if result.finite_word != 0:
            raise Error("Input X contains NaN or infinity (SVC).")
        copy_f32(result.dual_coefs.unsafe_ptr(), dp, result.n_support)
        unsafe_memcpy(dest=sip, src=result.support_idx.unsafe_ptr(), count=result.n_support)
        copy_f32(result.support_matrix.unsafe_ptr(), smp, result.n_support * d)
        var info = ip
        info[unsafe_offset=0] = Float64(result.b)
        info[unsafe_offset=1] = Float64(result.n_support)
        info[unsafe_offset=2] = Float64(result.n_iter)
        info[unsafe_offset=3] = Float64(result.label0)
        info[unsafe_offset=4] = Float64(result.label1)
        return result.n_support
    var xp = f32_ptr(a[0])
    var optr = f32_ptr(a[3])
    if n <= 0 or d <= 0:
        raise Error("svc_predict: n_rows and n_features must both be positive")
    var count = p[2]
    if count < 0:
        raise Error("svc_predict: n_support cannot be negative")
    var x = read_f32(Int(xp), n * d)
    var dual = List[Float32]()
    var support = List[Float32]()
    if count > 0:
        var dp = f32_ptr(a[1])
        var smp = f32_ptr(a[2])
        dual = read_f32(Int(dp), count)
        if p[3] != 4:
            support = read_f32(Int(smp), count * d)
    var output = svc_predict_host(x, n, d, support, dual, count,
        Float32(f[0]), Float32(f[1]), Float32(f[2]), p[3], f[3], p[4] != 0,
        f[4], p[5], f[5])
    copy_f32(output.unsafe_ptr(), optr, n)
    return n


def svc_binary_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        svc_binary_spans(op, na, np, nf)
        if result == 0 or (nf > 0 and ff == 0):
            raise Error("SVC native ABI: null result or scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var f = List[Float64]()
        for i in range(nf):  # small-loop(named operation's five or six scalar words)
            f.append(fp[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = svc_binary_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct SvcNativeAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(SVC_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(svc_binary_v1)


comptime SVC_NATIVE_API = SharedSlot[SvcNativeAPI, ("MojolearnSvcNativeAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnSvcNativeAPIFastV3")]
