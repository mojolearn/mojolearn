# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The explicit host SVC's and SVR's RUN decisions (lane typed-core-L4, 2026-12-04; docs/plans/TYPED_CORE.md): the
operation, the kernel code, the native index bounds, the class and pair checks, the epilogue mode of each operation and
the epilogue's output layout. Typed words in, typed words out; the doors (bindings/host_svc_native_door.mojo,
bindings/host_svr_native_door.mojo) read the fitted words and wrap the outputs. Every function is the expression the
door wrote inline before (no value changes).
"""

comptime HOST_SVC_OP_OTHER = 0
comptime HOST_SVC_OP_PREDICT = 1
comptime HOST_SVC_OP_DECISION = 2
comptime HOST_SVC_OP_PROBA = 3
comptime HOST_SVC_OP_LOG_PROBA = 4

#: The kernel code `svc_predict` reads (params word 6).
comptime HOST_SVC_KERNEL_PRECOMPUTED = 4

#: Epilogue output element types (`svc_pair_epilogue` writes int64 codes, float32 pair margins or float64 scores).
comptime HOST_SVC_I8 = 0
comptime HOST_SVC_F4 = 1
comptime HOST_SVC_F8 = 2

#: The 32-bit index bound of the native kernels.
comptime _INDEX_BOUND = 2147483647


def host_svc_op(operation: String) -> Int:
    """The operation code of the door's operation word. Any word but the four is OTHER, which takes the predict
    branch without the binary classify flag, as the door's `else` and `== "host_infer_predict"` tests did."""
    if operation == "host_infer_predict_proba":
        return HOST_SVC_OP_PROBA
    if operation == "host_infer_predict_log_proba":
        return HOST_SVC_OP_LOG_PROBA
    if operation == "host_infer_decision_function":
        return HOST_SVC_OP_DECISION
    if operation == "host_infer_predict":
        return HOST_SVC_OP_PREDICT
    return HOST_SVC_OP_OTHER


@always_inline
def host_svc_probability(op: Int) -> Bool:
    return op == HOST_SVC_OP_PROBA or op == HOST_SVC_OP_LOG_PROBA


@always_inline
def _kernel_code(kernel: String) -> Int:
    """`svc_predict`'s kernel code, -1 for another name: the SVC and SVR doors' one nested conditional."""
    return 0 if kernel == "linear" else (1 if kernel == "poly" else (2 if kernel == "rbf" else (
        3 if kernel == "sigmoid" else (4 if kernel == "precomputed" else -1))))


def host_svc_kernel_code(kernel: String) raises -> Int:
    """Was: door `_svc_machine`."""
    var code = _kernel_code(kernel)
    if code < 0:
        raise Error("SVC kernel name is not recognized")
    return code


def host_svr_kernel_code(kernel: String) raises -> Int:
    """Was: door `host_svr_predict`."""
    var code = _kernel_code(kernel)
    if code < 0:
        raise Error("SVR kernel name is not recognized")
    return code


def host_svr_check_machine(features: Int, count: Int, rows: Int) raises:
    """Was: door `host_svr_predict` (it tests no `features < 1`: the width check before it compares X's width)."""
    if count < 0 or count > _INDEX_BOUND // features or rows > _INDEX_BOUND // max(count, 1):
        raise Error("SVR support dimensions exceed native indexing")


def host_svr_check_coefficients(features: Int, count: Int) raises:
    """Was: door `_svr_coefficients`."""
    if features < 1 or count < 0 or count > _INDEX_BOUND // features:
        raise Error("SVR support dimensions exceed native indexing")


def host_svc_check_coefficients(features: Int, rows: Int) raises:
    """coef_: (machines, features) fits the native indexing. Was: door `_svc_coefficients`."""
    if features < 1 or rows < 1 or rows > _INDEX_BOUND // features:
        raise Error("SVC coefficient dimensions exceed native indexing")


def host_svc_check_support(features: Int, count: Int) raises:
    """coef_: one machine's support block. Was: door `_svc_coefficients`'s per-machine test."""
    if count < 0 or count > _INDEX_BOUND // features:
        raise Error("SVC support dimensions exceed native indexing")


def host_svc_check_machine(features: Int, count: Int, rows: Int) raises:
    """One machine's support block and decision rows fit the native 32-bit indexing. Was: door `_svc_machine`."""
    if features < 1 or count < 0 or count > _INDEX_BOUND // features or rows > _INDEX_BOUND // max(count, 1):
        raise Error("SVC support dimensions exceed native indexing")


def host_svc_check_classes(classes: Int) raises:
    if classes < 2:
        raise Error("SVC requires at least two fitted classes")


def host_svc_check_decisions(count: Int, rows: Int, classes: Int) raises:
    """The (machines, rows) decision block and the (rows, classes) scores fit the native indexing."""
    if count < 1 or rows > _INDEX_BOUND // count or rows > _INDEX_BOUND // classes:
        raise Error("SVC decision dimensions exceed native indexing")


def host_svc_check_pair(low: Int, high: Int, classes: Int) raises:
    if low < 0 or high < 0 or low >= classes or high >= classes:
        raise Error("SVC pair class index exceeds fitted classes")


@always_inline
def host_svc_proba_mode(op: Int) -> Int:
    """predict_log_proba 4, predict_proba 3."""
    return 4 if op == HOST_SVC_OP_LOG_PROBA else 3


@always_inline
def host_svc_decision_mode(ovo: Bool) -> Int:
    """decision_function over pairs: the (rows, pairs) margins for 'ovo' (0), the (rows, classes) votes else (1)."""
    return 0 if ovo else 1


@always_inline
def host_svc_predict_mode(binary: Bool) -> Int:
    """predict without break_ties: the binary label code (5) or the one-vs-one vote (2)."""
    return 5 if binary else 2


@fieldwise_init
struct HostSvcEpiloguePlan(ImplicitlyCopyable, Movable):
    """The epilogue output: rank 1 (rows) or 2 (rows, cols), and its element type."""
    var rank: Int
    var rows: Int
    var cols: Int
    var dtype: Int


def host_svc_epilogue_plan(mode: Int, rows: Int, pairs: Int, classes: Int) -> HostSvcEpiloguePlan:
    """Was: door `_svc_epilogue`'s shape and dtype expressions."""
    if mode == 2 or mode == 5:
        return HostSvcEpiloguePlan(1, rows, 0, HOST_SVC_I8)
    return HostSvcEpiloguePlan(2, rows, pairs if mode == 0 else classes, HOST_SVC_F4 if mode == 0 else HOST_SVC_F8)
