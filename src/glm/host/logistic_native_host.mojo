# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Existing CPU QN operations behind the same typed requests as the GPU."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from core.request_words import request_int
from glm.host.qn_sparse_host import host_sparse_scores
from core.host_finite_scan import host_finite_status
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_parallel import host_parallelize
from core.host_helpers_impl import argmax_rows_f32
from glm.estimators_host_positive import _positive  # lane binding-split-2: the leaf it moved to
from glm.estimators_host_impl import qn_fit_host_run
from core.classical_host_predict import (
    host_qn_decision_into, host_qn_decision_multi_into, host_qn_predict_binary_into,
    host_qn_sigmoid_into, host_qn_softmax_into,
)
from core.log_words import log_words64
from glm.logistic_native_api import (
    LOGISTIC_NATIVE_ABI, QN_NATIVE_COUNT, QN_NATIVE_DECISION, QN_NATIVE_BINARY,
    QN_NATIVE_MULTICLASS, QN_NATIVE_PROBA, QN_NATIVE_SIGMOID, QN_NATIVE_SOFTMAX,
    QnFitRequest, QnQueryRequest, QnLinkRequest, QnNativeKernels, qn_native_dispatch,
)
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from glm.py2mojo_rows import ROWS_LOG, rows_call, rows_host
from core.shared_slot import SharedSlot


struct QnHostKernels(QnNativeKernels):
    @staticmethod
    def mode() -> Int:
        return Int(GLOBAL_NUMERIC_MODE)

    @staticmethod
    def host() -> Bool:
        return True

    @staticmethod
    def multiclass() -> Bool:
        # Lane mf-img3: the host image answers the class-code query too
        # (QN_NATIVE_MULTICLASS below: the decision body, then the first-max
        # argmax body the host label scan runs), so every image publishes it.
        return True

    @staticmethod
    def fit(r: QnFitRequest) raises -> Int:
        var wp = f32_ptr(r.coefficients)
        var ip = f32_ptr(r.info)
        if r.status != 0:
            var word = _x_status(r.x, r.rows * r.features, r.csr)
            i32_ptr(r.status)[unsafe_offset=0] = word
            if word != 0:
                return 0
        return qn_fit_host_run(r.x, r.y, wp, ip, r.rows, r.features, r.classes,
            r.l1, r.l2, r.gradient_tolerance, r.change_tolerance, r.max_iter,
            r.linesearch_max_iter, r.memory, r.intercept, r.normalized,
            r.weights != 0, r.loss, r.weights, r.svr_epsilon, r.warm, r.history, r.intercept_scaling,
            r.csr)

    @staticmethod
    def query(operation: Int, r: QnQueryRequest) raises:
        _positive(r.rows, "n_rows")
        _positive(r.features, "n_features")
        if r.status != 0:
            i32_ptr(r.status)[unsafe_offset=0] = _x_status(r.x, r.rows * r.features, r.csr)
        if r.csr:
            _query_sparse(operation, r)
            return
        var xp = f32_ptr(r.x)
        var wp = f32_ptr(r.coefficients)
        var tasks = host_predict_task_count_work(r.rows, r.rows * max(r.targets, 1) * (2 * r.features + 32))
        if operation == QN_NATIVE_BINARY:
            var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=r.dst)
            host_qn_predict_binary_into(xp, wp, dst, r.rows, r.features, r.intercept, tasks)
            return
        if operation == QN_NATIVE_DECISION:
            var dst = f32_ptr(r.dst)
            if r.targets > 2:
                host_qn_decision_multi_into(xp, wp, dst, r.rows, r.features, r.targets, r.intercept, tasks)
            else:
                host_qn_decision_into(xp, wp, dst, r.rows, r.features, r.intercept, tasks)
            return
        if operation == QN_NATIVE_MULTICLASS:
            # The int64 class code of each row: the host decision body
            # (`host_qn_decision_multi_into`, the scores the decision query
            # writes) and the first-max argmax body (core/host_helpers_impl.mojo
            # `argmax_rows_f32`, the host label scan's `labels_argmax_rows`),
            # rows split across the host's workers. The same words the former
            # route (the decision query, then the door's host argmax) wrote.
            var scores = List[Float32](length=max(r.rows * r.targets, 1), fill=0)
            var sp = f32_ptr(Int(scores.unsafe_ptr()))
            host_qn_decision_multi_into(xp, wp, sp, r.rows, r.features, r.targets, r.intercept, tasks)
            _host_argmax_rows(Int(scores.unsafe_ptr()), r.rows, r.targets, r.dst)
            _ = scores^
            return
        if operation != QN_NATIVE_PROBA:
            raise Error("logistic native ABI: invalid host query operation")
        var targets = r.targets if r.targets > 2 else 1
        var scores = List[Float32](length=max(r.rows * targets, 1), fill=0)
        var sp = f32_ptr(Int(scores.unsafe_ptr()))
        var dst = f64_ptr(r.dst)
        if targets > 2:
            host_qn_decision_multi_into(xp, wp, sp, r.rows, r.features, targets, r.intercept, tasks)
            host_qn_softmax_into(sp, dst, r.rows, targets, tasks)
        else:
            host_qn_decision_into(xp, wp, sp, r.rows, r.features, r.intercept, tasks)
            host_qn_sigmoid_into(sp, dst, r.rows, tasks)
        if r.logarithm:
            var count = r.rows * (targets if targets > 2 else 2)
            log_words64(r.dst, count)  # (native binary64, the device kernel's words: core/log_words.mojo)
        _ = scores^

    @staticmethod
    def link(operation: Int, r: QnLinkRequest) raises:
        # Not a descriptor operation since lane sab-missed-5 (2026-11-23): its one
        # caller is the CPU binding's qn_sigmoid / qn_softmax exports
        # (bindings/_mojolearn_estimators_host.mojo), which call it directly.
        var dst = f64_ptr(r.dst)
        if operation == QN_NATIVE_SOFTMAX and r.classes < 3:
            raise Error("qn_softmax: n_classes must be at least 3; the binary link is qn_sigmoid")
        _positive(r.rows, "n_rows")
        var tasks = host_predict_task_count_work(r.rows, 64 * r.rows * max(r.classes, 1))
        if operation == QN_NATIVE_SIGMOID:
            host_qn_sigmoid_into(f32_ptr(r.scores), dst, r.rows, tasks)
        elif operation == QN_NATIVE_SOFTMAX:
            host_qn_softmax_into(f32_ptr(r.scores), dst, r.rows, r.classes, tasks)
        else:
            raise Error("logistic native ABI: invalid host link operation")

    @staticmethod
    def logarithm(source: Int, dst: Int, count: Int) raises:
        var call = rows_call(ROWS_LOG, count, 1, source, dst, 0, 0.0)
        if call.n > 0:
            rows_host(call)


def _x_status(x: Int, words: Int, csr: Bool) -> Int32:
    """The finite word of X: its `words` dense words, or a CSR block's stored values."""
    if not csr:
        return host_finite_status(x, words)
    return host_finite_status(request_int(x, 2), request_int(x, 3))


def _query_sparse(operation: Int, r: QnQueryRequest) raises:
    """`QnHostKernels.query` of a CSR block: the sparse scores (glm/host/qn_sparse_host.mojo), then the dense query's
    own threshold, argmax and links."""
    var targets = r.targets if r.targets > 2 and operation != QN_NATIVE_BINARY else 1
    var w = read_f32(r.coefficients, (r.features + Int(r.intercept)) * targets)
    var scores = host_sparse_scores(r.x, w, r.rows, r.features, targets, r.intercept)
    var sp = f32_ptr(Int(scores.unsafe_ptr()))
    var count = r.rows * targets
    var tasks = host_predict_task_count_work(r.rows, 32 * count)
    if operation == QN_NATIVE_DECISION:
        unsafe_memcpy(dest=f32_ptr(r.dst), src=sp, count=count)
    elif operation == QN_NATIVE_BINARY:
        var codes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=r.dst)

        def sign(row: Int) {imm sp, imm codes}:
            codes[unsafe_offset=row] = Int64(1) if sp[unsafe_offset=row] > Float32(0.0) else Int64(0)

        host_parallelize(sign, r.rows, r.rows)
    elif operation == QN_NATIVE_MULTICLASS:
        _host_argmax_rows(Int(scores.unsafe_ptr()), r.rows, targets, r.dst)
    elif operation == QN_NATIVE_PROBA:
        if targets > 2:
            host_qn_softmax_into(sp, f64_ptr(r.dst), r.rows, targets, tasks)
        else:
            host_qn_sigmoid_into(sp, f64_ptr(r.dst), r.rows, tasks)
        if r.logarithm:
            log_words64(r.dst, r.rows * (targets if targets > 2 else 2))
    else:
        raise Error("logistic native ABI: invalid host query operation")
    _ = len(scores)  # read through `sp` above


def _host_argmax_rows(scores: Int, rows: Int, cols: Int, dst: Int):
    """First-max row argmax of float32 scores into int64 codes, rows split
    across the host's workers; each row is scanned whole by one worker
    (the body is `argmax_rows_f32`)."""
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def task(worker: Int) {imm scores, imm rows, imm cols, imm dst, imm chunk}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        if end > begin:
            argmax_rows_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=scores + begin * cols * 4),
                end - begin, cols, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst + begin * 8))

    host_parallelize(task, tasks)


def qn_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return qn_native_dispatch[QnHostKernels](operation, aa, na, pp, np, ff, nf, result, context, sink)


struct QnHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(LOGISTIC_NATIVE_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(qn_host_native_v1)


comptime _API_SLOT = "MojolearnLogisticHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnLogisticHostFastV1"
comptime LOGISTIC_HOST_API = SharedSlot[QnHostAPI, _API_SLOT]
