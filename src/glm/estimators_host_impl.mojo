# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed host work of the `_mojolearn_estimators_host` binding (the CPU
column).

The Python door stays in `bindings/_mojolearn_estimators_host.mojo`: it
unpacks Python object arguments, releases the GIL, calls one function here
and converts the result back. The validation, the oracle calls and every
copy of a result into the caller's buffers live here with no Python import,
word for word as they were in the binding (lane thin-core, 2026-10-21: a
pure move, no bit change).

Lane binding-split-2 (2026-11-28): the PCA and TruncatedSVD bodies moved whole
to `decomposition/decomp_host_impl.mojo` and `_positive` to
`core/estimators_host_positive.mojo` (the decomposition binding left this
family's); the imports only they read went with them.
"""
from std.memory import ArcPointer
from core.hostptr import f32_ptr, i32_ptr, read_f32
from glm.estimators_host_positive import _positive
# Lane binding-split-2: the KernelDensity, DBSCAN and labeled-reference bodies moved
# whole to dbscan/density_host_impl.mojo with their imports; the saved-model copies'
# bodies (_pp_minmax_finite, _pp_standard_finite, standard_transform_host_run,
# minmax_transform_host_run, cd_predict_host_run, kernel_ridge_predict_host_run,
# nystroem_transform_host_run, rbf_sampler_transform_host_run) are deleted with the
# estimators host binding's saved-model entries (their families' host bindings serve
# those); code recoverable at 73409886c4.
from glm.host.glm_oracle import host_ols_fit, host_ridge_fit
from glm.linear_fit_types import LinearFactor  # audit w1107a
from glm.host.qn_oracle import host_qn_fit
from glm.host.qn_sparse_host import HostQnX
from glm.impl.linear_model.qn import QN_LOSS_SOFTMAX

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def ols_fit_host_run(x_address: Int, y_address: Int, wp: _F32P, nr: Int, nf: Int, mut factor: LinearFactor) raises:
    """`ols_fit` on the host: `n_features` coefficients written; `factor`
    takes what they were solved by (`host_ols_fit`)."""
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    var x = read_f32(x_address, nr * nf)
    var y = read_f32(y_address, nr)
    var w = host_ols_fit(x, y, nr, nf, factor)
    for i in range(nf):
        wp[unsafe_offset=i] = w[i]


def ridge_fit_host_run(
    x_address: Int, y_address: Int, wp: _F32P, nr: Int, nf: Int, alpha: Float32,
) raises:
    """`ridge_fit` on the host: `n_features` coefficients written."""
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    var x = read_f32(x_address, nr * nf)
    var y = read_f32(y_address, nr)
    var w = host_ridge_fit(x, y, nr, nf, alpha)
    for i in range(nf):
        wp[unsafe_offset=i] = w[i]


def qn_fit_host_run(
    x_address: Int, y_address: Int, wp: _F32P, ip: _F32P,
    nr: Int, nf: Int, nc: Int, l1: Float64, l2: Float64,
    grad_tol: Float64, change_tol: Float64, max_iter: Int, ls_max: Int,
    mem: Int, fit_intercept: Bool, normalized: Bool, has_sw: Bool,
    loss: Int, sw_address: Int, svr_eps: Float64, warm: Bool = False, history: Int = 0,
    intercept_scaling: Float64 = 0.0, csr: Bool = False, solver: Int = 0,
) raises -> Int:
    """`qn_fit` on the host: coefficients and `info` written; returns
    num_iters. `csr`: `x_address` is a CSR block's (QnFitRequest.csr). `warm` (lane w520-s1, THE WARM START): the solver starts from
    the words already at `wp` (its own layout) instead of zeros. `history`
    (lane w530-t11, store_history): the state's core FitHistory address for
    the solver loop, as the device column's; 0 keeps none.
    `intercept_scaling`: QNParams.intercept_scaling; 0 penalizes no intercept.
    `solver`: QNParams.solver."""
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    var x = ArcPointer[HostQnX](HostQnX(x_address, nr, nf, csr))
    var y = read_f32(y_address, nr)
    var sw = read_f32(sw_address, nr) if has_sw else List[Float32]()
    var coef = List[Float32]()
    if warm:
        var n_targets = nc if loss == QN_LOSS_SOFTMAX else 1  # host_qn_fit's n_param
        coef = read_f32(Int(wp), (nf + (1 if fit_intercept else 0)) * n_targets)
    var r = host_qn_fit(
        x, y^, nr, nf, nc, l1, l2, grad_tol, change_tol, max_iter, ls_max,
        mem, fit_intercept, normalized, has_sw, loss, sw^, coef, svr_eps, warm, history, intercept_scaling,
        solver,
    )
    for i in range(len(coef)):
        wp[unsafe_offset=i] = coef[i]
    ip[unsafe_offset=0] = r.fx
    ip[unsafe_offset=1] = Float32(r.retcode)
    return r.n_iter

