# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into the CPU host library; product, not only a check.
"""`gaussian_process/gpc_optim.mojo` on the host (lane w737): GaussianProcessClassifier's optimizer over the host
column's kernel gradients, Newton search and likelihood gradient, in the device's order, driven by the regressor's host
driver (gp_optim_host.mojo). Serial over the binary problems, the restarts and the evaluations, as the device; each
step inside an evaluation runs on every core."""
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.gpc_common import gpc_newton_cap, gpc_newton_warm, gpc_validate_labels, gpc_validate_max_iter
from gaussian_process.gpc_grad_items import gpc_optimize_admit
from gaussian_process.host.gp_optim_host import GPHostOptimizer
from gaussian_process.host.gpc_grad_oracle import gpc_host_gradient
from gaussian_process.host.gpc_oracle import _gpc_host_mode
from gaussian_process.host.gpr_grad_oracle import gpr_host_kernel_matrix_grad
from gaussian_process.host.gpr_oracle import GPHostKernelSpec, gpr_host_validate_data, gpr_host_validate_kernel
from gaussian_process.unnorm import gpc_ovr_targets


def gpc_host_optimize(
    x: List[Float32],
    n: Int,
    d: Int,
    codes: List[Int32],
    columns: List[Int],
    spec: GPHostKernelSpec,
    free: List[Int32],
    bounds: List[Float32],
    max_iter_predict: Int,
    n_restarts: Int,
    seed_lo: UInt32,
    seed_hi: UInt32,
) raises -> List[Float32]:
    """`gpc_optimize_device` on the host."""
    gpr_host_validate_data(x, n, d, String("X"))
    gpr_host_validate_kernel(spec, d)
    gpc_validate_max_iter(max_iter_predict)
    var nt = gp_free_count(spec.kinds, spec.ls_len, free)
    gpc_optimize_admit(nt, len(bounds), n_restarts)
    var cap = gpc_newton_cap(max_iter_predict)
    var warm = gpc_newton_warm(max_iter_predict)
    var none = List[Float32](length=nt, fill=Float32(0.0))  # the gradient of a kernel no search could factor
    var values = List[Float32](capacity=len(columns) * nt)
    for c in range(len(columns)):  # driver-loop: over the binary problems (model structure)
        var target = gpc_ovr_targets(codes, n, columns[c])
        gpc_validate_labels(target, n)
        var optimizer = GPHostOptimizer(spec, free, bounds, nt, n_restarts)
        var f = List[Float32]()
        var a = List[Float32]()
        var found = False  # `f` is a mode the next search may start from
        for run in range(1 + n_restarts):  # driver-loop: over optimizer restarts (model structure)
            optimizer.start(run, seed_lo, seed_hi)
            while True:  # driver-loop: over optimizer evaluations, bounded by the driver's cap
                var dk = List[Float32]()
                var k = gpr_host_kernel_matrix_grad(x, n, d, optimizer.kernel(), free, dk)
                if not (warm and found):
                    f = List[Float32](length=n, fill=Float32(0.0))
                var fit = _gpc_host_mode(k, f, a, target, n, cap, True)
                found = fit.lml - fit.lml == Float32(0.0)
                var stopped: Bool
                if found:
                    stopped = optimizer.step(
                        fit.lml, gpc_host_gradient(k, dk, target, fit, a, n, nt, Float32(0.0), True), 0)
                else:
                    stopped = optimizer.step(fit.lml, none, 1)
                if stopped:
                    break
            optimizer.end(run)
        optimizer.finish()
        for i in range(nt):  # small-loop(one word a free hyperparameter)
            values.append(optimizer.res[nt + i])
    return values^
