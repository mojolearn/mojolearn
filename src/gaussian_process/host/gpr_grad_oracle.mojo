# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""`gaussian_process/estimator.mojo::gpr_lml_grad_host` on the HOST (the
CPU verifier of kernel hyperparameter optimization, 2026-09-15).

    K, dK      `gaussian_process/checks/kernel_gradient.mojo`'s walk restated:
               each leaf's value is `gpr_oracle.mojo::gpr_host_kernel_matrix`
               over that leaf alone (the device's value launch), each
               gradient cell the table in that file's header, the product
               rule's order (left gradients by the right value, right
               gradients by the left value, then the value product)
    L, alpha_  `chol_host_potrf`, `chol_host_solve`
    lml        the factor's logdet, `y^T alpha_` in GPC_FOLD blocks, `gpr_host_lml`
    K^-1       `chol_host_solve` against the identity, n right-hand sides
    grad       `gp_theta.mojo::gp_lml_gradient_fold`, the one shared spelling

The distance under a length-scale gradient is `gpr_oracle.mojo`'s
`_scaled_rows_sqdist`, so the host sabotage define reaches it with the kernel.
"""

from gaussian_process.gpc_items import gpr_ydot_host
from gaussian_process.host.gpr_targets_host import gpr_host_targets_ydots
from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)
from cholesky.host.chol_oracle import chol_host_potrf, chol_host_solve
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from gaussian_process.host.gp_theta import gp_free_count, gp_lml_gradient_fold
from gaussian_process.host.gpr_oracle import (
    GPR_K_CONST,
    GPR_K_MATERN,
    GPR_K_PROD,
    GPR_K_RBF,
    GPR_K_SUM,
    GPR_K_WHITE,
    GPR_SQRT3_BITS,
    GPR_SQRT5_BITS,
    GPHostKernelSpec,
    _any_ptr,
    _gpr_scaled,
    _matern_selector,
    _scaled_rows_sqdist,
    gpr_host_kernel_matrix,
    gpr_host_lml,
    gpr_host_validate_alpha,
    gpr_host_validate_data,
    gpr_host_validate_kernel,
    gpr_host_validate_targets,
)
from gaussian_process.gp_leaf_cells import GP_K_POW, gp_leaf_is_table
from gaussian_process.host.gp_leaf_rows import (
    gp_host_leaf_grad, gp_host_matern_nu_grad, gp_host_pow, gp_host_pow_grad,
)
from std.memory import bitcast, unsafe_memcpy


@fieldwise_init
struct GPHostLmlGrad(Movable):
    """`estimator.mojo::GPLmlGrad`."""

    var lml: Float32
    var grad: List[Float32]
    var info: Int


def _grad_cell(
    form: Int, dd: Float32, d2: Float32, k: Float32, sqrt3: Float32, sqrt5: Float32
) -> Float32:
    """`kernel_gradient.mojo::gp_ls_gradient_value`: 0 RBF, 1 Matern 0.5,
    2 Matern 1.5, 3 Matern 2.5."""
    if form == 0:
        return ftz(identical_mul(dd, k))
    var dist = ftz(identical_sqrt(d2))
    if form == 1:
        if not (dist > Float32(0.0)):
            return Float32(0.0)
        return ftz(identical_mul(k, ftz(identical_div(dd, dist))))
    if form == 2:
        var s = ftz(identical_mul(dist, sqrt3))
        var e = ftz(identical_exp(-s))
        return ftz(identical_mul(ftz(identical_mul(Float32(3.0), dd)), e))
    var s5 = ftz(identical_mul(dist, sqrt5))
    var a = ftz(identical_div(ftz(identical_mul(Float32(5.0), dd)), Float32(3.0)))
    var b = ftz(identical_mul(a, ftz(Float32(1.0) + s5)))
    return ftz(identical_mul(b, ftz(identical_exp(-s5))))


def _leaf_spec(spec: GPHostKernelSpec, t: Int) -> GPHostKernelSpec:
    var kinds = List[Int32]()
    kinds.append(spec.kinds[t])
    var params = List[Float32]()
    params.append(spec.params[t])
    var off = List[Int32]()
    off.append(Int32(0))
    var ln = List[Int32]()
    ln.append(spec.ls_len[t])
    var ls = List[Float32]()
    var o = Int(spec.ls_off[t])
    for q in range(Int(spec.ls_len[t])):
        ls.append(spec.length_scales[o + q])
    return GPHostKernelSpec(kinds^, params^, off^, ln^, ls^)


# ---- the walk's passes over n x n cells, whole rows a core (audit w761: they ran on one core, and the length-scale
# gradients divided both coordinates of every feature again at every cell). A cell reads and writes its own words, so the
# split moves no bit.


def _times_rows(mut dst: List[Float32], first: Int, count: Int, by: List[Float32], n: Int):
    """Matrices `first` .. `first + count` of `dst`, n x n each, times the matrix `by`, cell by cell."""
    if count == 0:
        return
    var cells = n * n
    var tasks = max(host_predict_task_count_work(n, count * cells), 1)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {mut dst, imm by, imm first, imm count, imm n, imm cells, imm chunk}:
        for q in range(first, first + count):
            for c in range(task * chunk * n, min(task * chunk + chunk, n) * n):
                dst[q * cells + c] = ftz(identical_mul(ftz(dst[q * cells + c]), ftz(by[c])))

    host_parallelize(rows, tasks)


def _plus_rows(mut dst: List[Float32], by: List[Float32], n: Int):
    """`dst` plus `by`, n x n each."""
    var tasks = max(host_predict_task_count_work(n, n * n), 1)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {mut dst, imm by, imm n, imm chunk}:
        for c in range(task * chunk * n, min(task * chunk + chunk, n) * n):
            dst[c] = ftz(ftz(dst[c]) + ftz(by[c]))

    host_parallelize(rows, tasks)


def _length_grad_rows(
    mut grad: List[Float32], first: Int, value: List[Float32], xs: List[Float32], n: Int, d: Int, ln: Int, form: Int,
    sqrt3: Float32, sqrt5: Float32,
):
    """The length-scale gradients of an RBF or a closed-form Matern leaf, matrices `first` .. `first + ln` of `grad`:
    `value` the leaf's cells, `xs` its scaled rows (`_gpr_scaled`)."""
    var cells = n * n
    # a cell costs its distance and, a length scale, a root and an exponential: about 32 operations
    var tasks = max(host_predict_task_count_work(n, cells * (2 * d + 32 * ln)), 1)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {mut grad, imm value, imm xs, imm first, imm n, imm d, imm ln, imm form, imm sqrt3, imm sqrt5,
                         imm cells, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            for j in range(n):
                var c = i * n + j
                var k = ftz(value[c])
                var d2 = _scaled_rows_sqdist(xs, i, j, d)
                if ln == 1:
                    grad[first * cells + c] = _grad_cell(form, d2, d2, k, sqrt3, sqrt5)
                    continue
                for f in range(d):
                    var diff = ftz(xs[i * d + f] - xs[j * d + f])
                    grad[(first + f) * cells + c] = _grad_cell(form, ftz(identical_mul(diff, diff)), d2, k, sqrt3,
                                                               sqrt5)

    host_parallelize(rows, tasks)


def gpr_host_kernel_matrix_grad(
    x: List[Float32],
    n: Int,
    d: Int,
    spec: GPHostKernelSpec,
    free: List[Int32],
    mut grad: List[Float32],
) raises -> List[Float32]:
    """K (returned) and the `n_free` gradient matrices (into `grad`, which is
    resized), `kernel_gradient.mojo::gp_kernel_matrix_grad` on the host."""
    gpr_host_validate_kernel(spec, d)
    var n_free = gp_free_count(spec.kinds, spec.ls_len, free)
    var cells = n * n
    grad = List[Float32](length=max(n_free * cells, 1), fill=Float32(0.0))
    var sqrt3 = bitcast[DType.float32](GPR_SQRT3_BITS)
    var sqrt5 = bitcast[DType.float32](GPR_SQRT5_BITS)
    var stack = List[List[Float32]]()
    var first = List[Int]()
    var count = List[Int]()
    var gi = 0
    for t in range(len(spec.kinds)):
        var kind = Int(spec.kinds[t])
        if kind == GPR_K_SUM or kind == GPR_K_PROD:
            var rhs = stack.pop()
            var lhs = stack.pop()
            var fb = first.pop()
            var cb = count.pop()
            var fa = first.pop()
            var ca = count.pop()
            if kind == GPR_K_PROD:
                _times_rows(grad, fa, ca, rhs, n)
                _times_rows(grad, fb, cb, lhs, n)
                _times_rows(lhs, 0, 1, rhs, n)
            else:
                _plus_rows(lhs, rhs, n)
            stack.append(lhs^)
            _ = rhs^
            first.append(fa)
            count.append(ca + cb)
            continue
        if kind == GP_K_POW:
            # the operand's gradients first: they read its value before it is raised
            var top = stack.pop()
            var last = len(count) - 1
            if count[last] > 0:
                gp_host_pow_grad(_any_ptr(grad).unsafe_offset(first[last] * cells), _any_ptr(top), n, count[last], spec.params[t])
            gp_host_pow(_any_ptr(top), n, n, spec.params[t])
            stack.append(top^)
            continue
        var leaf = _leaf_spec(spec, t)
        var value = gpr_host_kernel_matrix(x, n, x, n, d, leaf, True)
        first.append(gi)
        if Int(free[t]) == 0:
            count.append(0)
        elif kind == GPR_K_CONST:
            var v = ftz(spec.params[t])
            for c in range(cells):
                grad[gi * cells + c] = v
            gi += 1
            count.append(1)
        elif kind == GPR_K_WHITE:
            for i in range(n):
                grad[gi * cells + i * n + i] = ftz(spec.params[t])
            gi += 1
            count.append(1)
        elif gp_leaf_is_table(kind):
            var made = gp_host_leaf_grad(
                _any_ptr(grad).unsafe_offset(gi * cells), _any_ptr(value), _any_ptr(x), n, d, kind, spec.params[t],
                _any_ptr(spec.length_scales).unsafe_offset(Int(spec.ls_off[t])), Int(spec.ls_len[t]), Int(free[t]),
            )
            gi += made
            count.append(made)
        elif kind == GPR_K_MATERN and _matern_selector(spec.params[t]) == 3:
            var ln = Int(spec.ls_len[t])
            var xs = _gpr_scaled(x, n, d, spec.length_scales, Int(spec.ls_off[t]), ln)
            gp_host_matern_nu_grad(_any_ptr(grad).unsafe_offset(gi * cells), _any_ptr(xs), n, d, ln, spec.params[t])
            _ = len(xs)  # read through its address above
            gi += ln
            count.append(ln)
        elif kind < GPR_K_SUM:
            var ln = Int(spec.ls_len[t])
            var form = 0
            if kind == GPR_K_MATERN:
                form = 1 + _matern_selector(spec.params[t])
            var xs = _gpr_scaled(x, n, d, leaf.length_scales, 0, ln)
            _length_grad_rows(grad, gi, value, xs, n, d, ln, form, sqrt3, sqrt5)
            gi += ln
            count.append(ln)
        else:
            # lane chem-graph-4: TANIMOTO / MINMAX, d K / d log(variance) = K
            unsafe_memcpy(dest=grad.unsafe_ptr().unsafe_offset(gi * cells), src=value.unsafe_ptr(), count=cells)
            gi += 1
            count.append(1)
        stack.append(value^)
    return stack.pop()


def gpr_host_lml_grad(
    x: List[Float32],
    n_train: Int,
    n_features: Int,
    y: List[Float32],
    spec: GPHostKernelSpec,
    free: List[Int32],
    alpha: Float32,
    targets: Int = 1,
) raises -> GPHostLmlGrad:
    """`estimator.mojo::gpr_lml_grad_host` on the host."""
    gpr_host_validate_data(x, n_train, n_features, String("X"))
    gpr_host_validate_targets(y, n_train * targets)
    gpr_host_validate_kernel(spec, n_features)
    gpr_host_validate_alpha(alpha)
    var n = n_train
    var cells = n * n
    var g = List[Float32]()
    var k = gpr_host_kernel_matrix_grad(x, n, n_features, spec, free, g)
    var n_free = gp_free_count(spec.kinds, spec.ls_len, free)
    var factor = chol_host_potrf(k, n, alpha)
    _ = k^
    if factor.info != 0:
        return GPHostLmlGrad(
            Float32(0.0), List[Float32](length=n_free, fill=Float32(0.0)), factor.info
        )
    var dual = chol_host_solve(factor, y, targets)
    var lml = Float32(0.0)
    if targets == 1:
        var ydot = gpr_ydot_host(
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(y.unsafe_ptr())),
            MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(dual.unsafe_ptr())),
            n,
        )
        lml = gpr_host_lml(ydot, factor.logdet, n)
    else:
        var ydots = gpr_host_targets_ydots(y, dual, n, targets)
        lml = gpr_host_lml(ydots[0], factor.logdet, n)
        for t in range(1, targets):  # small-loop(one scalar a target, ascending as the device's)
            lml = ftz(lml + gpr_host_lml(ydots[t], factor.logdet, n))
    var eye = List[Float32](length=cells, fill=Float32(0.0))
    for i in range(n):
        eye[i * n + i] = Float32(1.0)
    var kinv = chol_host_solve(factor, eye, n)
    var grad = gp_lml_gradient_fold(dual, kinv, g, n, n_free, targets)
    return GPHostLmlGrad(lml, grad^, 0)
