# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Existing QN device operations behind typed requests; no Python execution."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.hostptr import f32_ptr, f64_ptr
from glm.logistic_native_api import (
    QN_NATIVE_DECISION, QN_NATIVE_BINARY,
    QN_NATIVE_MULTICLASS, QN_NATIVE_PROBA,
    QnFitRequest, QnQueryRequest, QnNativeKernels, qn_native_dispatch,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.neural_context import process_ctx
from glm.impl.qn.qn_members import QN_MEMBERS_SERVED, qn_fit_members_device  # lane w1431
from glm.qn_members_types import qn_members_at
from glm.qn_codes_members import qn_codes_members_device  # lane w1445
from glm.qn_members_types import qn_codes_members_at
from glm.estimators_impl import qn_link_from_device
from glm.py2mojo_rows import ROWS_LOG, rows_call, rows_device
from glm.estimator import (
    qn_fit_host,
    qn_decision_function_device,
    qn_decision_function_host,
    qn_predict_binary_host,
    qn_predict_multiclass_host,
    qn_predict_sparse_host,
)

comptime _CONTEXT = "MojolearnEstimatorsContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnEstimatorsContextFastV3"


struct QnDeviceKernels(QnNativeKernels):
    @staticmethod
    def mode() -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def host() -> Bool:
        return False

    @staticmethod
    def multiclass() -> Bool:
        return True

    @staticmethod
    def members() -> Bool:
        # (lane w1431) QN_NATIVE_FIT_MEMBERS is served (glm/impl/qn/qn_members.mojo: an identical build)
        return QN_MEMBERS_SERVED

    @staticmethod
    def fit_members(address: Int) raises -> Int:
        """QN_NATIVE_FIT_MEMBERS: the fits of several members in rounds (glm/impl/qn/qn_members.mojo). 0: every
        member's status is written; 1: not served."""
        var ctx = process_ctx[_CONTEXT]()
        var served = qn_fit_members_device(ctx, qn_members_at(address))
        ctx.synchronize()
        return served

    @staticmethod
    def codes_members(address: Int) raises -> Int:
        """QN_NATIVE_CODES_MEMBERS (lane w1445; glm/qn_codes_members.mojo)."""
        var ctx = process_ctx[_CONTEXT]()
        return qn_codes_members_device(ctx, qn_codes_members_at(address))

    @staticmethod
    def fit(r: QnFitRequest) raises -> Int:
        var xp = f32_ptr(r.x)
        var yp = f32_ptr(r.y)
        var wp = f32_ptr(r.coefficients)
        var ip = f32_ptr(r.info)
        var sw = f32_ptr(r.weights) if r.weights != 0 else yp
        var ctx = process_ctx[_CONTEXT]()
        var iterations = qn_fit_host(ctx, xp, yp, wp, ip, r.rows, r.features,
            r.classes, r.l1, r.l2, r.gradient_tolerance, r.change_tolerance,
            r.max_iter, r.linesearch_max_iter, r.memory, r.intercept,
            r.normalized, r.weights != 0, sw, r.loss, r.svr_epsilon, r.status, r.warm, r.history,
            r.intercept_scaling, r.csr, r.solver)
        ctx.synchronize()
        return iterations

    @staticmethod
    def query(operation: Int, r: QnQueryRequest) raises:
        var xp = f32_ptr(r.x)
        var wp = f32_ptr(r.coefficients)
        var ctx = process_ctx[_CONTEXT]()
        if operation == QN_NATIVE_PROBA:
            var dst = f64_ptr(r.dst)
            var targets = r.targets if r.targets > 2 else 1
            # Preserve the measured fused path: scores stay on the device.
            var scores = ctx.enqueue_create_buffer[DType.float32](max(r.rows * targets, 1))
            qn_decision_function_device(ctx, xp, wp, scores, r.rows,
                r.features, r.intercept, targets, r.status, r.csr)
            qn_link_from_device(ctx, scores, dst, r.rows, targets, r.logarithm)
            _ = scores^
            _ = ctx^
            return
        if operation == QN_NATIVE_DECISION:
            qn_decision_function_host(ctx, xp, wp, f32_ptr(r.dst), r.rows,
                r.features, r.intercept, r.targets, r.status, r.csr)
        elif operation == QN_NATIVE_BINARY or operation == QN_NATIVE_MULTICLASS:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=r.dst)
            if r.csr:
                qn_predict_sparse_host(ctx, r.x, wp, dst, r.rows, r.features, r.intercept,
                    r.targets if operation == QN_NATIVE_MULTICLASS else 1, r.status)
            elif operation == QN_NATIVE_BINARY:
                qn_predict_binary_host(ctx, xp, wp, dst, r.rows, r.features, r.intercept, r.status)
            else:
                qn_predict_multiclass_host(ctx, xp, wp, dst, r.rows,
                    r.features, r.intercept, r.targets, r.status)
        else:
            raise Error("logistic native ABI: invalid query operation")
        ctx.synchronize()

    # Lane sab-missed-5 (2026-11-23): the stand-alone link (descriptor operations
    # 5 and 6) was retired; device predict_proba is one QN_NATIVE_PROBA query
    # (`qn_link_from_device`). Code recoverable at af2d8329e6.

    @staticmethod
    def logarithm(source: Int, dst: Int, count: Int) raises:
        var call = rows_call(ROWS_LOG, count, 1, source, dst, 0, 0.0)
        var ctx = process_ctx[_CONTEXT]()
        rows_device(ctx, call)


from core.device_work_lock import DeviceWorkHold, device_work_entry


def qn_device_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _qn_device_native_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _qn_device_native_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return qn_native_dispatch[QnDeviceKernels](operation, aa, na, pp, np, ff, nf, result, context, sink)
