# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Operations 2 to 4 of the SVC device table (lane w1090f; svm/svm_there_api.mojo): a kernel SVM's solves on labels (or
targets) and bounds that lie in device slots, by the fit owners' own bodies (svm/estimator.mojo, SLOTS), and the row work
around them (svm/impl/svc_glue_there.mojo). Entered from svm/svc_native_device.mojo under its device-work lock."""
from std.memory import bitcast

from core.hostptr import f32_ptr, f64_ptr, i32_ptr
from model_selection.device_query_x import QueryFold
from svm.estimator import svc_fit_host_borrowed, svr_fit_host_borrowed
from svm.impl.svc_glue_there import (
    there_bounds, there_fold, there_order, there_pick, there_place, there_platt, there_select, there_take,
)
from svm.svm_binding_run import svc_fit_store_run, svr_fit_store_run
from svm.svm_there_api import (
    SVM_GLUE_BOUNDS, SVM_GLUE_FOLD, SVM_GLUE_ORDER, SVM_GLUE_PICK, SVM_GLUE_PLACE, SVM_GLUE_PLATT, SVM_GLUE_SELECT,
    SVM_GLUE_TAKE, SVM_THERE_FIT, SVM_THERE_FIT_ADDRESSES, SVM_THERE_FIT_FLOATS, SVM_THERE_FIT_INTS, SVM_THERE_GLUE,
    SVM_THERE_GLUE_ADDRESSES, SVM_THERE_GLUE_FLOATS, SVM_THERE_GLUE_INTS,
)

comptime _IntP = Pointer[Int, ImmUntrackedOrigin]
comptime _F64P = Pointer[Float64, ImmUntrackedOrigin]


def _there_fit(operation: Int, a: _IntP, p: _IntP, f: _F64P) raises -> Int:
    var y = a[unsafe_offset=1]
    var bounds = a[unsafe_offset=6]
    if a[unsafe_offset=0] >= 0 or y >= 0 or bounds > 0:
        raise Error("svm: a fit in device slots was given a host address")
    var dp = f32_ptr(a[unsafe_offset=2])
    var sip = i32_ptr(a[unsafe_offset=3])
    var smp = f32_ptr(a[unsafe_offset=4])
    var ip = f64_ptr(a[unsafe_offset=5])
    var n_rows = p[unsafe_offset=0]
    var n_cols = p[unsafe_offset=1]
    var none = List[Float32]()  # no host labels, targets or bounds
    if operation == SVM_THERE_FIT:
        var res = svc_fit_host_borrowed[True](
            a[unsafe_offset=0], QueryFold.none(), none, n_rows, n_cols, p[unsafe_offset=2], f[unsafe_offset=0],
            f[unsafe_offset=1], f[unsafe_offset=3], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5],
            f[unsafe_offset=4], none, p[unsafe_offset=6] != 0, f[unsafe_offset=5], y, bounds)
        return svc_fit_store_run(res, dp, sip, smp, ip, n_cols, True)
    var res = svr_fit_host_borrowed[True](
        a[unsafe_offset=0], QueryFold.none(), none, n_rows, n_cols, p[unsafe_offset=2], f[unsafe_offset=0],
        f[unsafe_offset=1], f[unsafe_offset=2], f[unsafe_offset=3], p[unsafe_offset=3], p[unsafe_offset=4], none,
        p[unsafe_offset=5], f[unsafe_offset=4], p[unsafe_offset=6] != 0, f[unsafe_offset=5], y, bounds)
    return svr_fit_store_run(res, dp, sip, smp, ip, n_cols, True)


def _there_glue(a: _IntP, p: _IntP, c: Float64) raises -> Int:
    var what = p[unsafe_offset=0]
    var p1 = p[unsafe_offset=1]
    var p2 = p[unsafe_offset=2]
    var p3 = p[unsafe_offset=3]
    var p4 = p[unsafe_offset=4]
    if p1 < 0 or p2 < 0 or p3 < 0 or p4 < 0:
        raise Error("svc epilogue: negative size")
    if what == SVM_GLUE_SELECT:
        return there_select(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                            a[unsafe_offset=4], p1, p2, p3)
    if what == SVM_GLUE_TAKE:
        there_take(a[unsafe_offset=0], p4, p3, a[unsafe_offset=1], p1, p2, a[unsafe_offset=2])
    elif what == SVM_GLUE_FOLD:
        return there_fold(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                          a[unsafe_offset=4], p1, p2, p3)
    elif what == SVM_GLUE_PLACE:
        there_place(a[unsafe_offset=0], a[unsafe_offset=1], p1, p2)
    elif what == SVM_GLUE_PICK:
        there_pick(a[unsafe_offset=0], p1, a[unsafe_offset=1], p2, a[unsafe_offset=2])
    elif what == SVM_GLUE_ORDER:
        there_order(a[unsafe_offset=0], a[unsafe_offset=1], p1, p2, p3)
    elif what == SVM_GLUE_PLATT:
        there_platt(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p1,
                    a[unsafe_offset=4])
    elif what == SVM_GLUE_BOUNDS:
        there_bounds(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], p1, p2,
                     bitcast[DType.uint64](c))
    else:
        raise Error("SVC device ABI: unknown row work in slots")
    return 0


def svm_there_run(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises -> Int:
    var glue = operation == SVM_THERE_GLUE
    if na != (SVM_THERE_GLUE_ADDRESSES if glue else SVM_THERE_FIT_ADDRESSES) or np != (
            SVM_THERE_GLUE_INTS if glue else SVM_THERE_FIT_INTS) or nf != (
            SVM_THERE_GLUE_FLOATS if glue else SVM_THERE_FIT_FLOATS):
        raise Error("SVC device ABI: invalid request spans")
    if not aa or not pp or not ff:
        raise Error("SVC device ABI: null request spans")
    var a = _IntP(unsafe_from_address=aa)
    var p = _IntP(unsafe_from_address=pp)
    var f = _F64P(unsafe_from_address=ff)
    if glue:
        return _there_glue(a, p, f[unsafe_offset=0])
    return _there_fit(operation, a, p, f)
