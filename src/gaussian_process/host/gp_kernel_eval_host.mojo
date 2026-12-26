# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""gaussian_process/gp_kernel_eval.mojo on the host (lane w737): `kernel(X, Y=None, eval_gradient=False)` and
`kernel.diag(X)` through the host column's own matrix, gradient and diagonal."""
from std.memory import unsafe_memcpy

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.host.gpr_grad_oracle import gpr_host_kernel_matrix_grad
from gaussian_process.host.gpr_oracle import (
    GPHostKernelSpec, gpr_host_kernel_diag, gpr_host_kernel_diag_rows, gpr_host_kernel_diag_varies,
    gpr_host_kernel_matrix, gpr_host_validate_data, gpr_host_validate_kernel,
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
