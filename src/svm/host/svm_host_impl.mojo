# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host entries of `bindings/_mojolearn_svm_host.mojo`: the SVC and SVR
fits and predictions over the SMO oracle, with no Python import. The binding
unpacks its Python object arguments, calls one function here and converts the
result back (lane thin-core, 2026-10-21: the bodies moved word for word, no bit
change). The isolation forest run moved whole to
`isolation_forest/iforest_host_impl.mojo` (lane binding-split-1, 2026-11-28)."""
from std.math import isnan

from core.hostptr import f32_ptr, f64_ptr, i32_ptr, read_f32
from core.host_predict_threads import host_predict_task_count_work
from svm.host.smo_oracle import (
    OracleResult,
    smo_oracle_decision_into,
    smo_oracle_fit,
)
from svm.impl.svc_impl import unique_labels_sorted, ovr_label
from svm.impl.svm_parameter import (
    C_SVC,
    EPSILON_SVR,
    KERNEL_LINEAR,
    KERNEL_POLYNOMIAL,
    KERNEL_PRECOMPUTED,
    KERNEL_RBF,
    KERNEL_TANH,
    NU_SVC,
    NU_SVR,
    KernelParams,
    SVM_NAN_FIT_REFUSAL,
    SvmParameter,
    check_finite_list,
    check_kernel_shape,
    check_rung1_scope,
)
from svm.host.finite_scan import check_finite_ptr

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def _kernel_params(
    kernel: Int, gamma: Float64, degree: Int = 3, coef0: Float64 = 0.0
) raises -> KernelParams:
    """`svm/estimator.mojo::_kernel_params`, the same refusal and the same
    constructor defaults (degree 3, coef0 0, read by no implemented
    kernel)."""
    if kernel != KERNEL_LINEAR and kernel != KERNEL_RBF and kernel != KERNEL_POLYNOMIAL and kernel != KERNEL_TANH and kernel != KERNEL_PRECOMPUTED:
        raise Error(
            "svm: kernel=" + String(kernel) + " is not a kernel this solver knows; pass LINEAR ("
            + String(KERNEL_LINEAR) + "), POLYNOMIAL (" + String(KERNEL_POLYNOMIAL) + "), RBF ("
            + String(KERNEL_RBF) + "), TANH (" + String(KERNEL_TANH) + ") or PRECOMPUTED ("
            + String(KERNEL_PRECOMPUTED) + ")"
        )
    return KernelParams(kernel, degree, gamma, coef0)


def svc_fit_host(
    xp: _F32P, labels: List[Float32], c_rows: List[Float32],
    dp: _F32P, sip: _I32P, smp: _F32P, ip: _F64P,
    n_rows: Int, n_cols: Int, kernel: Int, gamma: Float64, c: Float64,
    tol: Float64, max_iter: Int, nochange_steps: Int, degree: Int, coef0: Float64,
    nu: Float64 = 0.0,
) raises -> Int:
    """`SVC.fit` on the host by `smo_oracle_fit` (the binding `svc_fit`'s
    contract): writes the support, dual coefficients and five info words.
    Returns `n_support`. `nu` above 0: NU_SVC, as `svc_fit_host_borrowed`."""
    var n_support = 0
    # `svc_fit_host_borrowed`'s guards and parameter pins, in its order.
    if n_rows <= 0:
        raise Error("Parameter n_rows: number of rows cannot be less than one")
    if n_cols <= 0:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if len(labels) != n_rows:
        raise Error(
            "svc_fit_host: y has " + String(len(labels)) + " values, n_rows is "
            + String(n_rows)
        )
    var kp = _kernel_params(kernel, gamma, degree, coef0)
    var param = SvmParameter.default()
    param.C = c
    param.tol = tol
    param.max_iter = max_iter
    param.max_outer_iter = -1
    param.nochange_steps = nochange_steps
    param.cache_size = 0.0
    param.epsilon = 0.0
    param.svmType = C_SVC if nu == 0.0 else NU_SVC
    param.nu = nu
    param.verbosity = 0
    check_rung1_scope(param, kp, False)
    # `svc_fit_borrowed`'s, then `_svc_label_model`'s.
    check_rung1_scope(param, kp, False)
    check_kernel_shape(kp, n_rows, n_cols)
    check_finite_ptr(xp, n_rows * n_cols, "X")
    check_finite_list(labels, "labels")
    var unique = unique_labels_sorted(labels)
    if len(unique) != 2:
        raise Error(
            "Only binary classification is implemented at the moment (got "
            + String(len(unique)) + " classes)"
        )
    var label0 = unique[0]
    var label1 = unique[1]
    # +1 where the label equals the LARGER one (`ovr_label`, the device kernel's body).
    var y = List[Float32]()
    y.reserve(n_rows)
    for i in range(n_rows):
        y.append(ovr_label(labels[i], label1))
    var x = read_f32(Int(xp), n_rows * n_cols)
    # THE ONE CALL THAT COMPUTES ANYTHING.
    var res: OracleResult[DType.float32]
    if param.svmType == NU_SVC:
        res = smo_oracle_fit[DType.float32, True](x, y, n_rows, n_cols, param, kp, c_rows=c_rows)
    else:
        res = smo_oracle_fit[DType.float32](x, y, n_rows, n_cols, param, kp, c_rows=c_rows)
    if isnan(res.b):
        # DEVIATION 637, the device's refusal in its words.
        raise Error(SVM_NAN_FIT_REFUSAL)
    n_support = len(res.dual_coefs)
    if len(res.support_idx) != n_support or n_support > n_rows:
        raise Error("svc_fit: the host oracle returned support of an unexpected length; nothing written")
    for j in range(n_support):
        dp[unsafe_offset=j] = res.dual_coefs[j]
        sip[unsafe_offset=j] = res.support_idx[j]
        # `CollectSupportVectorMatrix`: row `support_idx[j]` of X.
        var r = Int(res.support_idx[j])
        if r < 0 or r >= n_rows:
            raise Error("svc_fit: the host oracle returned a support index out of range; nothing written")
        for col in range(n_cols):
            smp[unsafe_offset=j * n_cols + col] = x[r * n_cols + col]
    ip[unsafe_offset=0] = Float64(res.b)
    ip[unsafe_offset=1] = Float64(n_support)
    ip[unsafe_offset=2] = Float64(res.n_iter)
    ip[unsafe_offset=3] = Float64(label0)
    ip[unsafe_offset=4] = Float64(label1)
    return n_support


def svc_predict_host(
    x_address: Int, op: _F32P, n_rows: Int, n_cols: Int, n_support: Int,
    b: Float32, label0: Float32, label1: Float32, kernel: Int, gamma: Float64,
    predict_class: Bool, buffer_mib: Float64, degree: Int, coef0: Float64,
    dual_address: Int, support_address: Int,
) raises:
    """`SVC.decision_function` / `SVC.predict` on the host (the binding
    `svc_predict`'s contract): writes `n_rows` float32 to `op`."""
    # `svc_predict_host`'s guards, in its order and words.
    if n_rows <= 0:
        raise Error("svc_predict_host: n_rows must be at least one")
    if n_cols <= 0:
        raise Error("svc_predict_host: n_cols must be at least one")
    if kernel == KERNEL_PRECOMPUTED:
        # X IS the n_rows x n_support cross-kernel (the caller gathered
        # the support columns); no support rows are read.
        if n_support > 0 and n_cols != n_support:
            raise Error(
                "svc_predict_host: kernel='precomputed' needs X with one"
                " column per support vector"
            )
    if not (buffer_mib > 0.0):
        raise Error(
            "svc_predict_host: the predict buffer (cache_size) must be a"
            " positive number of MiB, got " + String(buffer_mib)
        )
    var kp = _kernel_params(kernel, gamma, degree, coef0)
    var xp = f32_ptr(x_address)
    if n_support == 0:
        for i in range(n_rows):
            op[unsafe_offset=i] = label0 if predict_class and b < Float32(0.0) else (
                label1 if predict_class else b
            )
    else:
        # Borrow all three arrays and write decisions directly into the
        # caller's output. Class prediction safely maps those completed
        # rows in place; no model/query/output List is materialized.
        smo_oracle_decision_into(
            f32_ptr(dual_address), f32_ptr(support_address), n_support,
            xp, n_rows, n_cols, kp, b, op,
            host_predict_task_count_work(n_rows, n_rows * n_support * (2 * n_cols + 32)),
        )
        if predict_class:
            for i in range(n_rows):
                op[unsafe_offset=i] = label0 if op[unsafe_offset=i] < Float32(0.0) else label1


def svr_fit_host(
    xp: _F32P, targets: List[Float32], c_rows: List[Float32],
    dp: _F32P, sip: _I32P, smp: _F32P, ip: _F64P,
    n_rows: Int, n_cols: Int, kernel: Int, gamma: Float64, c: Float64,
    epsilon: Float64, tol: Float64, max_iter: Int, nochange_steps: Int,
    degree: Int, coef0: Float64, nu: Float64 = 0.0,
) raises -> Int:
    """`SVR.fit` on the host by `smo_oracle_fit` under EPSILON_SVR, or NU_SVR
    with `nu` above 0 (the binding `svr_fit`'s contract). Returns
    `n_support`."""
    var n_support = 0
    # `svr_fit_host`'s guards and parameter pins, in its order.
    if n_rows <= 0:
        raise Error("Parameter n_rows: number of rows cannot be less than one")
    if n_cols <= 0:
        raise Error("Parameter n_cols: number of columns cannot be less than one")
    if len(targets) != n_rows:
        raise Error(
            "svr_fit_host: y has " + String(len(targets)) + " values, n_rows is "
            + String(n_rows)
        )
    var kp = _kernel_params(kernel, gamma, degree, coef0)
    var param = SvmParameter.default()
    param.C = c
    param.tol = tol
    param.max_iter = max_iter
    param.max_outer_iter = -1
    param.nochange_steps = nochange_steps
    param.cache_size = 0.0
    param.epsilon = epsilon
    param.svmType = EPSILON_SVR if nu == 0.0 else NU_SVR
    param.nu = nu
    param.verbosity = 0
    check_rung1_scope(param, kp, False)
    # `svr_fit`'s: the scope again, then DEVIATION 636's finite scans.
    check_rung1_scope(param, kp, False)
    check_kernel_shape(kp, n_rows, n_cols)
    check_finite_ptr(xp, n_rows * n_cols, "X")
    check_finite_list(targets, "labels")
    var x = read_f32(Int(xp), n_rows * n_cols)
    # THE ONE CALL THAT COMPUTES ANYTHING. `y` is the regression
    # targets; the oracle builds the +-1 label vector and the gradient
    # as `SvrInit` does.
    var res: OracleResult[DType.float32]
    if param.svmType == NU_SVR:
        res = smo_oracle_fit[DType.float32, True](x, targets, n_rows, n_cols, param, kp, c_rows=c_rows)
    else:
        res = smo_oracle_fit[DType.float32](x, targets, n_rows, n_cols, param, kp, c_rows=c_rows)
    if isnan(res.b):
        # DEVIATION 637, the device's refusal in its words.
        raise Error(SVM_NAN_FIT_REFUSAL)
    n_support = len(res.dual_coefs)
    if len(res.support_idx) != n_support or n_support > n_rows:
        raise Error("svr_fit: the host oracle returned support of an unexpected length; nothing written")
    for j in range(n_support):
        var r = Int(res.support_idx[j])
        if r < 0 or r >= n_rows:
            raise Error("svr_fit: the host oracle returned a support index out of range; nothing written")
    for j in range(n_support):
        dp[unsafe_offset=j] = res.dual_coefs[j]
        sip[unsafe_offset=j] = res.support_idx[j]
        # `CollectSupportVectorMatrix`: row `support_idx[j]` of X.
        var r = Int(res.support_idx[j])
        for col in range(n_cols):
            smp[unsafe_offset=j * n_cols + col] = x[r * n_cols + col]
    ip[unsafe_offset=0] = Float64(res.b)
    ip[unsafe_offset=1] = Float64(n_support)
    ip[unsafe_offset=2] = Float64(res.n_iter)
    return n_support


def svr_predict_host(
    x_address: Int, op: _F32P, n_rows: Int, n_cols: Int, n_support: Int,
    b: Float32, kernel: Int, gamma: Float64, buffer_mib: Float64,
    degree: Int, coef0: Float64, dual_address: Int, support_address: Int,
) raises:
    """`SVR.predict` on the host (the binding `svr_predict`'s contract):
    writes `n_rows` float32 to `op`."""
    # `svr_predict_host`'s guards, in its order and words.
    if n_rows <= 0:
        raise Error("svr_predict_host: n_rows must be at least one")
    if n_cols <= 0:
        raise Error("svr_predict_host: n_cols must be at least one")
    if kernel == KERNEL_PRECOMPUTED:
        # X IS the n_rows x n_support cross-kernel (the caller gathered
        # the support columns); no support rows are read.
        if n_support > 0 and n_cols != n_support:
            raise Error(
                "svr_predict_host: kernel='precomputed' needs X with one"
                " column per support vector"
            )
    if not (buffer_mib > 0.0):
        raise Error(
            "svr_predict_host: the predict buffer (cache_size) must be a"
            " positive number of MiB, got " + String(buffer_mib)
        )
    var kp = _kernel_params(kernel, gamma, degree, coef0)
    if n_support == 0:
        for i in range(n_rows):
            op[unsafe_offset=i] = b
    else:
        smo_oracle_decision_into(
            f32_ptr(dual_address), f32_ptr(support_address), n_support,
            f32_ptr(x_address), n_rows, n_cols, kp, b, op,
            host_predict_task_count_work(n_rows, n_rows * n_support * (2 * n_cols + 32)),
        )


