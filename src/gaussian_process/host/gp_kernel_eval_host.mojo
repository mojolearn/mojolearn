# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""gaussian_process/gp_kernel_eval.mojo on the host (lane w737): `kernel(X, Y=None, eval_gradient=False)` and
`kernel.diag(X)` through the host column's own matrix, gradient and diagonal."""
from std.memory import bitcast, unsafe_memcpy

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.gp_hessian_cells import gp_hess_cell, gp_hess_cell_words, gp_hess_plan
from kernel_methods.kernel_cells import PK_KIND_COUNT  # lane w1121: the cell's mixed-metric word
from gaussian_process.host.gpr_grad_oracle import gpr_host_kernel_matrix_grad
from gaussian_process.host.gpr_oracle import (
    GPR_SQRT3_BITS, GPR_SQRT5_BITS, GPHostKernelSpec, _any_ptr, gpr_host_kernel_diag, gpr_host_kernel_diag_rows,
    gpr_host_kernel_diag_varies, gpr_host_kernel_matrix, gpr_host_validate_data, gpr_host_validate_kernel,
)

comptime _OutP = MutPointer[Float32, MutUntrackedOrigin]


def gp_kernel_call_host(
    spec: GPHostKernelSpec, x: List[Float32], m: Int, y: List[Float32], n: Int, d: Int, free: List[Int32],
    want_gradient: Bool, dst: _OutP, gradient: _OutP,
) raises:
    """`gp_kernel_call_device`."""
    gpr_host_validate_data(x, m, d, String("X"))
    if not want_gradient:
        var k: List[Float32]
        if len(y) == 0:
            k = gpr_host_kernel_matrix(x, m, x, n, d, spec, True)
        else:
            gpr_host_validate_data(y, n, d, String("Y"))
            k = gpr_host_kernel_matrix(x, m, y, n, d, spec, False)
        unsafe_memcpy(dest=dst, src=k.unsafe_ptr(), count=m * n)
        _ = len(k)
        return
    var dk = List[Float32]()
    var k = gpr_host_kernel_matrix_grad(x, m, d, spec, free, dk)
    unsafe_memcpy(dest=dst, src=k.unsafe_ptr(), count=m * m)
    _ = len(k)
    var count = gp_free_count(spec.kinds, spec.ls_len, free)
    if count == 0:
        return
    # the hyperparameters from the first axis to the last, whole rows a core
    var cells = m * m
    var src = host_list_ptr(dk)
    var tasks = host_predict_task_count_work(m, cells * count)
    var chunk = host_predict_chunk(m, tasks)

    def rows(task: Int) {imm src, imm gradient, imm m, imm cells, imm count, imm chunk}:
        for c in range(task * chunk * m, min(task * chunk + chunk, m) * m):
            for p in range(count):
                gradient.unsafe_store(c * count + p, src.unsafe_load(p * cells + c))

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)
    _ = len(dk)  # read through `src` above


def gp_kernel_hessian_host(
    spec: GPHostKernelSpec, x: List[Float32], m: Int, d: Int, free: List[Int32], dst: _OutP,
) raises:
    """`gp_kernel_hessian_device`: the second derivatives of k(x, x) in theta, m x m x F x F into `dst`, by
    gaussian_process/gp_hessian_cells.mojo's one cell body, whole rows a core (a cell reads and writes its own words;
    a task keeps one cell's working words)."""
    gpr_host_validate_data(x, m, d, String("X"))
    gpr_host_validate_kernel(spec, d)
    var plan = gp_hess_plan(spec.kinds, spec.params, spec.ls_off, spec.ls_len, spec.length_scales, free)
    var count = plan.free
    var nodes = plan.nodes
    var par = plan.par
    var each = gp_hess_cell_words(count)
    # a cell costs its distance, a few exponentials and its F x F stores
    var tasks = max(host_predict_task_count_work(m, m * m * (2 * d + 32 + count * count)), 1)
    var chunk = host_predict_chunk(m, tasks)
    var work = List[Float32](length=tasks * each, fill=Float32(0.0))
    var words = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(plan.words.unsafe_ptr()))
    var floats = _any_ptr(plan.floats)
    var source = _any_ptr(x)
    var kept = _any_ptr(work)
    var answer = dst.unsafe_origin_cast[MutAnyOrigin]()
    var sqrt3 = bitcast[DType.float32](GPR_SQRT3_BITS)
    var sqrt5 = bitcast[DType.float32](GPR_SQRT5_BITS)

    def rows(task: Int) {imm source, imm words, imm floats, imm kept, imm answer, imm m, imm d, imm nodes, imm par,
                         imm count, imm each, imm chunk, imm sqrt3, imm sqrt5}:
        for i in range(task * chunk, min(task * chunk + chunk, m)):
            for j in range(m):
                # (lane w1121) the host column keeps ONE instantiation: the general Matern and the PairwiseKernel's
                # metric by the node's own code (PAIR = PK_KIND_COUNT, `_hess_pairwise`'s mixed form). The host has no
                # shader compiler to loop and no kernel-size budget; the device column instantiates per metric.
                gp_hess_cell[True, PK_KIND_COUNT](source, i, j, d, words, nodes, floats, par, kept, task * each, answer,
                                         (i * m + j) * count * count, count, sqrt3, sqrt5)

    if tasks == 1:
        rows(0)
    else:
        host_parallelize(rows, tasks)
    _ = len(work)  # read and written through `kept` above
    _ = len(plan.words)
    _ = len(plan.floats)
    _ = len(x)


def gp_kernel_diag_host(spec: GPHostKernelSpec, x: List[Float32], rows: Int, d: Int, dst: _OutP) raises:
    """`gp_kernel_diag_device`."""
    gpr_host_validate_data(x, rows, d, String("X"))
    gpr_host_validate_kernel(spec, d)
    if gpr_host_kernel_diag_varies(spec):
        var each = gpr_host_kernel_diag_rows(x, rows, d, spec)
        unsafe_memcpy(dest=dst, src=each.unsafe_ptr(), count=rows)
        _ = len(each)
        return
    var value = gpr_host_kernel_diag(spec)
    for i in range(rows):  # small-loop(one constant: a store per row, no arithmetic)
        dst.unsafe_store(i, value)
