# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The gradient of the classifier's Laplace log marginal likelihood in the kernel's log hyperparameters (lane w708):
the statements the device (gaussian_process/gpc_likelihood.mojo) and the host column
(gaussian_process/host/gpc_grad_oracle.mojo) share, ONE definition.

scikit-learn 1.9.1 _gpc.py `log_marginal_likelihood(theta, eval_gradient=True)` (GPML Algorithm 5.1), with L, pi, W_sr
and a of the last Newton iteration, C_p = dK / dtheta_p and r = y - pi:

    R     = W_sr[:, None] * cho_solve(L, diag(W_sr))
    s_2   = -0.5 (diag(K) - sum_i C_ij^2) (pi (1 - pi) (1 - 2 pi)),   C = solve(L, W_sr[:, None] * K)
    s_1   = 0.5 a^T C_p a - 0.5 trace(R C_p)
    s_3   = C_p r - K R C_p r
    d_p   = s_1 + s_2 . s_3

s_2 . s_3 = (s_2 - R^T K s_2) . C_p r, so with v = s_2 - R^T (K s_2), made once, every parameter's derivative is one
double sum over C_p:

    d_p   = 0.5 sum_ij (a_i a_j - M_ij) C_p[j, i],     M = R - 2 v r^T

which is the regressor's own gradient fold (gp_grad_items.mojo `gp_grad_part_item`: alpha_ and K^-1 in the places of a
and M). No second fold, and no matrix product per parameter."""
from checks.numerics import ftz, identical_mul
from core.hostptr import f64_ptr

comptime _P = MutPointer[Float32, MutAnyOrigin]


@fieldwise_init
struct GPCLikelihood(Movable):
    """One log marginal likelihood per binary problem and, when asked, the gradient of the only one."""
    var lml: List[Float32]
    var grad: List[Float32]


@always_inline
def gpc_third_item(j: Int, variance: _P, w: _P, pi: _P, dst: _P):
    """s_2: `variance` = diag(K) - sum_i C_ij^2, `w` = pi (1 - pi)."""
    var slope = ftz(Float32(1.0) - ftz(identical_mul(Float32(2.0), ftz(pi.unsafe_load(j)))))
    var third = ftz(identical_mul(ftz(w.unsafe_load(j)), slope))
    dst.unsafe_store(j, ftz(identical_mul(ftz(identical_mul(Float32(-0.5), ftz(variance.unsafe_load(j)))), third)))


@always_inline
def gpc_middle_item(e: Int, n: Int, r_matrix: _P, v: _P, residual: _P, dst: _P):
    """M[i, j] = R[i, j] - 2 v_i r_j, cell e = i n + j."""
    var i = e // n
    var j = e - i * n
    var outer = ftz(identical_mul(ftz(identical_mul(Float32(2.0), ftz(v.unsafe_load(i)))), ftz(residual.unsafe_load(j))))
    dst.unsafe_store(e, ftz(ftz(r_matrix.unsafe_load(e)) - outer))


def gpc_optimize_admit(free: Int, bounds: Int, restarts: Int) raises:
    """What an optimization of a kernel with `free` free hyperparameters needs, on either column: once per fit."""
    if free < 1:
        raise Error("gpc_optimize: the kernel has no free hyperparameter")
    if bounds != 2 * free:
        raise Error("gpc_optimize: bounds holds " + String(bounds) + " values, the kernel's " + String(free)
                    + " free hyperparameters need " + String(2 * free))
    if restarts < 0:
        raise Error("gpc_optimize: n_restarts cannot be negative")


def gpc_optimize_out(values: List[Float32], address: Int) raises:
    """The optimizer's answer widened into the caller's float64 words."""
    var dst = f64_ptr(address)
    for i in range(len(values)):  # small-loop(one word a hyperparameter and problem)
        dst.unsafe_store(i, Float64(values[i]))


def gpc_likelihood_out(answer: GPCLikelihood, likelihoods: Int, gradient: Int) raises:
    """The answer widened into the caller's float64 words: one per binary problem, then one per free hyperparameter."""
    var values = f64_ptr(likelihoods)
    for m in range(len(answer.lml)):  # small-loop(one likelihood per binary problem)
        values.unsafe_store(m, Float64(answer.lml[m]))
    if len(answer.grad) > 0:
        var derivatives = f64_ptr(gradient)
        for p in range(len(answer.grad)):  # small-loop(one derivative per free hyperparameter)
            derivatives.unsafe_store(p, Float64(answer.grad[p]))
