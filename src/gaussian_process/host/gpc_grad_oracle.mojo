# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into the CPU host binding; product, not only a check.
"""`gaussian_process/gpc_likelihood.mojo` on the HOST (lane w708): GaussianProcessClassifier's likelihood of a kernel by
the host fit's Newton search (gpc_oracle.mojo `_gpc_host_mode`) and its gradient by the same statements
(gaussian_process/gpc_grad_items.mojo) in the device's order; the factor, the solves, the products and the gradient
fold are the host column's own."""
from cholesky.host.chol_oracle import CholHostFactor, chol_host_solve, chol_host_trsm_lower
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gaussian_process.gp_grad_items import gp_free_count
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr
from gaussian_process.gpc_common import (
    GPCBinaryFit, gpc_newton_cap, gpc_newton_warm, gpc_validate_labels, gpc_validate_max_iter,
)
from gaussian_process.gpc_grad_items import GPCLikelihood, gpc_middle_item, gpc_third_item
from gaussian_process.host.gp_theta import gp_lml_gradient_fold
from gaussian_process.host.gpc_oracle import _gpc_host_mode
from gaussian_process.host.gpc_steps import gpc_latent_var, gpc_latent_var_rows, gpc_residual, gpc_scale_rows
from gaussian_process.host.gpr_grad_oracle import gpr_host_kernel_matrix_grad
from gaussian_process.host.gpr_oracle import (
    GPHostKernelSpec, gpr_host_kernel_diag, gpr_host_kernel_diag_varies, gpr_host_kernel_matrix, gpr_host_validate_data,
    gpr_host_validate_kernel,
)
from gemm.host.identical_gemm import OP_TN
from gemm.host_gemm_simd import host_gemm_identical
from checks.numerics import ftz, identical_mul


@always_inline
def _p(words: List[Float32]) -> MutPointer[Float32, MutAnyOrigin]:
    return MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(words.unsafe_ptr()))


def gpc_host_likelihood(
    x: List[Float32],
    n: Int,
    d: Int,
    y: List[Float32],
    members: Int,
    spec: GPHostKernelSpec,
    free: List[Int32],
    max_iter_predict: Int,
    want_gradient: Bool,
    modes: Int = 0,
    resume: Bool = False,
) raises -> GPCLikelihood:
    """`gpc_likelihood.mojo::gpc_likelihood_device` on the host."""
    if members < 1 or (want_gradient and members != 1):
        raise Error("gpc_likelihood: a gradient is taken of one binary problem, got " + String(members))
    gpr_host_validate_data(x, n, d, String("X"))
    gpr_host_validate_kernel(spec, d)
    gpc_validate_max_iter(max_iter_predict)
    if resume and modes == 0:
        raise Error("gpc_likelihood: a search that resumes needs the modes of the last one")
    var cap = gpc_newton_cap(max_iter_predict)
    var n_free = gp_free_count(spec.kinds, spec.ls_len, free) if want_gradient else 0
    var dk = List[Float32]()
    var k: List[Float32]
    if n_free > 0:
        k = gpr_host_kernel_matrix_grad(x, n, d, spec, free, dk)
    else:
        k = gpr_host_kernel_matrix(x, n, x, n, d, spec, True)
    var lml = List[Float32](capacity=members)
    var grad = List[Float32]()
    for m in range(members):  # driver-loop: over the binary problems (model structure; each step inside is parallel)
        var target = List[Float32](capacity=n)
        for i in range(n):  # small-loop(one row of targets)
            target.append(y[m * n + i])
        gpc_validate_labels(target, n)
        var f = List[Float32](length=n, fill=Float32(0.0))
        if resume:
            unsafe_memcpy(dest=f.unsafe_ptr(), src=f32_ptr(modes).unsafe_offset(m * n), count=n)
        var a = List[Float32]()
        var fit = _gpc_host_mode(k, f, a, target, n, cap)
        if gpc_newton_warm(max_iter_predict):
            _ = _gpc_host_mode(k, f, a, target, n, cap)
        if modes != 0:
            unsafe_memcpy(dest=f32_ptr(modes).unsafe_offset(m * n), src=f.unsafe_ptr(), count=n)
        lml.append(fit.lml)
        if n_free > 0:
            grad = gpc_host_gradient(k, dk, target, fit, a, n, n_free, gpr_host_kernel_diag(spec),
                                     gpr_host_kernel_diag_varies(spec))
    return GPCLikelihood(lml^, grad^)


def gpc_host_gradient(
    k: List[Float32], dk: List[Float32], y: List[Float32], fit: GPCBinaryFit, a: List[Float32], n: Int, n_free: Int,
    kss: Float32, varies: Bool,
) raises -> List[Float32]:
    """`gpc_likelihood.mojo::gpc_gradient_launch`."""
    var cells = n * n
    var c = gpc_scale_rows(k, fit.wsr, n, n)
    chol_host_trsm_lower(fit.l, c, n, n)
    var variance: List[Float32]
    if varies:
        var diag = List[Float32](capacity=n)
        for i in range(n):  # small-loop(K's own diagonal)
            diag.append(k[i * n + i])
        variance = gpc_latent_var_rows(c, n, n, diag)
    else:
        variance = gpc_latent_var(c, n, n, kss)
    var w = List[Float32](length=n, fill=Float32(0.0))
    var s2 = List[Float32](length=n, fill=Float32(0.0))
    for j in range(n):  # small-loop(n rows of a few flops, beside the n^3 solves)
        # W = pi (1 - pi), gpc_items.mojo `gpc_weight_item`'s statement (the device reads the loop's own W)
        var p = ftz(fit.pi[j])
        w[j] = ftz(identical_mul(p, ftz(Float32(1.0) - p)))
        gpc_third_item(j, _p(variance), _p(w), _p(fit.pi), _p(s2))
    var weights = List[Float32](length=cells, fill=Float32(0.0))
    for i in range(n):  # small-loop(the diagonal)
        weights[i * n + i] = fit.wsr[i]
    var factor = CholHostFactor(fit.l.copy(), n, 0, Float32(0.0), fit.nb, Float32(0.0))
    var solved = chol_host_solve(factor, weights, n)
    var r_matrix = gpc_scale_rows(solved, fit.wsr, n, n)
    var ks = host_gemm_identical(k, s2, OP_TN, n, 1, n)
    var rks = host_gemm_identical(r_matrix, ks, OP_TN, n, 1, n)
    var v = gpc_residual(s2, rks)
    var residual = gpc_residual(y, fit.pi)
    var middle = List[Float32](length=cells, fill=Float32(0.0))
    var rp = _p(r_matrix)
    var vp = _p(v)
    var ep = _p(residual)
    var mp = _p(middle)
    var tasks = host_predict_task_count_work(n, 6 * n * n)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(task: Int) {imm n, imm chunk, imm rp, imm vp, imm ep, imm mp}:
        for e in range(task * chunk * n, min(task * chunk + chunk, n) * n):
            gpc_middle_item(e, n, rp, vp, ep, mp)

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    var grad = gp_lml_gradient_fold(a, middle, dk, n, n_free)
    # keep-alive: read through their addresses above
    _ = len(variance)
    _ = len(w)
    _ = len(s2)
    _ = len(r_matrix)
    _ = len(v)
    _ = len(residual)
    _ = len(middle)
    _ = factor^
    return grad^
