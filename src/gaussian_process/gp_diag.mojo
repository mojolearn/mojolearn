# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`kernel.diag(X)` where it differs from row to row, on the device (lane w737): a DotProduct or a PairwiseKernel in the
expression (gaussian_process/checks/kernels.mojo `gp_kernel_diag_varies`). Every other kernel keeps the one value
`gp_kernel_diag` gives and the variance launches it had; nothing here runs for it.

THE VARIANCES. The launches take k(x, x) as one float and store ftz(ftz(k(x, x)) - fold). With 0 for it they store
-fold, exactly; the rows' own diagonal is then added with one rounding, ftz(diag + (-fold)), which is the word the one
rounding of diag - fold gives. So the fold kernels are the ones every kernel runs, and the host column
(host/gpr_oracle.mojo `gpr_host_predict`, host/gpc_steps.mojo `gpc_latent_var_rows`) agrees."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast

from checks.numerics import ftz, identical_sqrt
from core.identity_trace import IdentityTrace
from gaussian_process.checks.kernels import (
    GP_ELEM_TPB, GP_K_PROD, GP_K_SUM, GP_MAX_STACK, GPKernelSpec, gp_any, gp_combine_kernel, gp_const_kernel,
    gp_copy_kernel, gp_kernel_diag_varies, gp_leaf_diag_constant, gp_leaf_launch, gp_pow_launch, gp_validate_kernel,
)
from gaussian_process.gp_leaf_cells import GP_K_DOT, GP_K_PAIRWISE, GP_K_POW
from gaussian_process.gpc_device_var import gpc_latent_var_launch

comptime _P = MutPointer[Float32, MutAnyOrigin]


def gp_kernel_diag_rows(
    ctx: DeviceContext, x_input: DeviceBuffer[DType.float32], mut dls: DeviceBuffer[DType.float32], rows: Int, d: Int,
    spec: GPKernelSpec,
) raises -> DeviceBuffer[DType.float32]:
    """k(x_i, x_i) of the `rows` rows of `x_input`: `gp_kernel_matrix`'s postfix walk over vectors, the same cells.
    `dls` the expression's length-scale table. Synchronized: its operand stack may go."""
    gp_validate_kernel(spec, d)
    var x = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    var y = x_input.create_sub_buffer[DType.float32](0, len(x_input))
    var stack = ctx.enqueue_create_buffer[DType.float32](GP_MAX_STACK * rows)
    var grid = (rows + GP_ELEM_TPB - 1) // GP_ELEM_TPB
    var sp = 0
    for t in range(len(spec.kinds)):  # driver-loop: over the kernel's postfix nodes (model structure)
        var kind = Int(spec.kinds[t])
        if kind == GP_K_SUM or kind == GP_K_PROD:
            var lhs = stack.create_sub_buffer[DType.float32]((sp - 2) * rows, rows)
            var rhs = stack.create_sub_buffer[DType.float32]((sp - 1) * rows, rows)
            ctx.enqueue_function[gp_combine_kernel](
                gp_any(lhs), gp_any(rhs), Int32(rows), Int32(1) if kind == GP_K_PROD else Int32(0),
                grid_dim=(grid, 1, 1), block_dim=(GP_ELEM_TPB, 1, 1),
            )
            _ = lhs^
            _ = rhs^
            sp -= 1
            continue
        if kind == GP_K_POW:
            var top = stack.create_sub_buffer[DType.float32]((sp - 1) * rows, rows)
            gp_pow_launch(ctx, gp_any(top), rows, spec.params[t], GP_ELEM_TPB)
            _ = top^
            continue
        var slot = stack.create_sub_buffer[DType.float32](sp * rows, rows)
        if kind == GP_K_DOT or kind == GP_K_PAIRWISE:
            var table = dls.create_sub_buffer[DType.float32](Int(spec.ls_off[t]), Int(spec.ls_len[t]))
            gp_leaf_launch[True](ctx, gp_any(slot), gp_any(x), gp_any(y), gp_any(table), rows, rows, d, spec, t,
                                 GP_ELEM_TPB)
            _ = table^
        else:
            ctx.enqueue_function[gp_const_kernel](
                gp_any(slot), Int32(rows), gp_leaf_diag_constant(kind, spec.params[t]),
                grid_dim=(grid, 1, 1), block_dim=(GP_ELEM_TPB, 1, 1),
            )
        _ = slot^
        sp += 1
    var diag = ctx.enqueue_create_buffer[DType.float32](rows)
    var root = stack.create_sub_buffer[DType.float32](0, rows)
    ctx.enqueue_function[gp_copy_kernel](
        gp_any(diag), gp_any(root), Int32(rows), grid_dim=(grid, 1, 1), block_dim=(GP_ELEM_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = root^
    _ = stack^
    _ = x^
    _ = y^
    return diag^


def gp_diag_add(
    ctx: DeviceContext, mut dvar: DeviceBuffer[DType.float32], mut diag: DeviceBuffer[DType.float32], rows: Int
) raises:
    """`dvar`, a latent variance made with k(x, x) = 0, plus the rows' own diagonal (module note). ASYNCHRONOUS."""
    ctx.enqueue_function[gp_combine_kernel](
        gp_any(dvar), gp_any(diag), Int32(rows), Int32(0),
        grid_dim=((rows + GP_ELEM_TPB - 1) // GP_ELEM_TPB, 1, 1), block_dim=(GP_ELEM_TPB, 1, 1),
    )


def gp_diag_add_rows(
    ctx: DeviceContext, mut dvar: DeviceBuffer[DType.float32], x: DeviceBuffer[DType.float32],
    mut dls: DeviceBuffer[DType.float32], rows: Int, d: Int, spec: GPKernelSpec,
) raises:
    """`gp_diag_add` for a kernel whose diagonal varies; nothing for every other. One test per query."""
    if not gp_kernel_diag_varies(spec):
        return
    var diag = gp_kernel_diag_rows(ctx, x, dls, rows, d, spec)
    gp_diag_add(ctx, dvar, diag, rows)
    ctx.synchronize()
    _ = diag^


def gp_variance_finish_kernel(var_out: _P, std_out: _P, clamped: MutPointer[Int32, MutAnyOrigin], diag: _P, n: Int32):
    """The end of `gp_variance_kernel` from a stored -fold: the variance, its clamp and flag, its root."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n):
        return
    var raw = ftz(ftz(diag.unsafe_load(t)) + var_out.unsafe_load(t))
    var kept = raw
    if not (raw > Float32(0.0)):
        kept = Float32(0.0)
    var moved = bitcast[DType.uint32](kept) != bitcast[DType.uint32](raw)
    var_out.unsafe_store(t, kept)
    clamped.unsafe_store(t, Int32(1) if moved else Int32(0))
    std_out.unsafe_store(t, ftz(identical_sqrt(kept)))


def gp_predictive_variance_rows(
    ctx: DeviceContext,
    mut var_out: DeviceBuffer[DType.float32],
    mut std_out: DeviceBuffer[DType.float32],
    mut clamped: DeviceBuffer[DType.int32],
    mut v: DeviceBuffer[DType.float32],
    x_star: DeviceBuffer[DType.float32],
    mut dls: DeviceBuffer[DType.float32],
    n_train: Int,
    n_star: Int,
    d: Int,
    spec: GPKernelSpec,
    mut trace: IdentityTrace,
) raises:
    """`gp_predictive_variance` with the diagonal of the rows of `x_star`; its three records, in its order."""
    var diag = gp_kernel_diag_rows(ctx, x_star, dls, n_star, d, spec)
    gpc_latent_var_launch(ctx, var_out, v, n_train, n_star, Float32(0.0))
    ctx.enqueue_function[gp_variance_finish_kernel](
        gp_any(var_out), gp_any(std_out), clamped.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), gp_any(diag),
        Int32(n_star), grid_dim=((n_star + GP_ELEM_TPB - 1) // GP_ELEM_TPB, 1, 1), block_dim=(GP_ELEM_TPB, 1, 1),
    )
    trace.record_device(ctx, "gp.var", var_out, n_star)
    trace.record_device(ctx, "gp.clamped", clamped, n_star)
    trace.record_device(ctx, "gp.std", std_out, n_star)
    ctx.synchronize()
    _ = diag^
