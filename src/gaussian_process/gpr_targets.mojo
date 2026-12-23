# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The launches of a GaussianProcessRegressor of T >= 2 targets (lane w708a) beside the one-target ones: every target in
one launch, one thread a value (items: gaussian_process/gpr_target_items.mojo). The kernel matrix, its factor, the solves
and the gemm of the means are the one-target bodies' own calls with T right-hand sides (gpr_resident.mojo, estimator.mojo,
gp_optim.mojo). `dscales`: 2 T words, the targets' standard deviations, then their means (1 and 0 without normalize_y)."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from gaussian_process.gpr_target_items import (
    gpr_targets_draw_item, gpr_targets_grad_part_item, gpr_targets_shift_item, gpr_targets_spread_item,
    gpr_targets_ydot_fin, gpr_targets_ydot_part_item,
)

comptime _TPB = 256
comptime _P = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _p(buf: DeviceBuffer[DType.float32]) -> _P:
    return _P(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB


def gpr_targets_ydot_part_kernel(y: _P, dual: _P, n: Int32, nb: Int32, targets: Int32, part: _P):
    var k = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if k < Int(nb) * Int(targets):
        gpr_targets_ydot_part_item(k, y, dual, Int(n), Int(nb), Int(targets), part)


def gpr_targets_ydot_fin_kernel(part: _P, nb: Int32, targets: Int32, dst: _P):
    var t = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if t < Int(targets):
        dst.unsafe_store(t, gpr_targets_ydot_fin(t, part, Int(nb)))


def gpr_targets_grad_part_kernel(
    dual: _P, kinv: _P, dk: _P, n: Int32, nb: Int32, free: Int32, targets: Int32, part: _P
):
    var k = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if k < Int(nb) * Int(free):
        gpr_targets_grad_part_item(k, dual, kinv, dk, Int(n), Int(nb), Int(targets), part)


def gpr_targets_shift_kernel(dst: _P, scales: _P, rows: Int32, targets: Int32):
    var c = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if c < Int(rows) * Int(targets):
        gpr_targets_shift_item(c, dst, scales, Int(targets))


def gpr_targets_spread_kernel(src: _P, dst: _P, scales: _P, cells: Int32, targets: Int32, mode: Int32):
    var c = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if c < Int(cells) * Int(targets):
        gpr_targets_spread_item(c, src, dst, scales, Int(targets), Int(mode))


def gpr_targets_draw_kernel(mean: _P, lz: _P, dst: _P, scales: _P, rows: Int32, targets: Int32, samples: Int32):
    var c = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if c < Int(rows) * Int(targets) * Int(samples):
        gpr_targets_draw_item(c, mean, lz, dst, scales, Int(targets), Int(samples))


def gpr_targets_scales(ctx: DeviceContext, address: Int, targets: Int) raises -> DeviceBuffer[DType.float32]:
    """The 2 T scale words uploaded; the caller's memory lives through the request (gp_native_api.mojo `scales`)."""
    if address == 0:
        raise Error("gpr: a model of several targets needs its scales")
    var dscales = ctx.enqueue_create_buffer[DType.float32](2 * targets)
    ctx.enqueue_copy(dst_buf=dscales, src_ptr=_P(unsafe_from_address=address))
    return dscales^


def gpr_targets_ydot(
    ctx: DeviceContext, dy: DeviceBuffer[DType.float32], ddual: DeviceBuffer[DType.float32],
    dpart: DeviceBuffer[DType.float32], dyd: DeviceBuffer[DType.float32], n: Int, nb: Int, targets: Int,
) raises:
    """y_t . alpha_t of every target into `dyd` (T words); `dpart` is nb x T words of scratch."""
    ctx.enqueue_function[gpr_targets_ydot_part_kernel](
        _p(dy), _p(ddual), Int32(n), Int32(nb), Int32(targets), _p(dpart),
        grid_dim=_blocks(nb * targets), block_dim=_TPB,
    )
    ctx.enqueue_function[gpr_targets_ydot_fin_kernel](
        _p(dpart), Int32(nb), Int32(targets), _p(dyd), grid_dim=_blocks(targets), block_dim=_TPB,
    )


def gpr_targets_grad_part(
    ctx: DeviceContext, ddual: DeviceBuffer[DType.float32], dkinv: DeviceBuffer[DType.float32],
    dgrad: DeviceBuffer[DType.float32], dpart: DeviceBuffer[DType.float32], n: Int, nb: Int, free: Int, targets: Int,
) raises:
    """The gradient's row partials over every target, `free` x nb words of `dpart`."""
    ctx.enqueue_function[gpr_targets_grad_part_kernel](
        _p(ddual), _p(dkinv), _p(dgrad), Int32(n), Int32(nb), Int32(free), Int32(targets), _p(dpart),
        grid_dim=_blocks(nb * free), block_dim=_TPB,
    )


def gpr_targets_shift(
    ctx: DeviceContext, dst: DeviceBuffer[DType.float32], dscales: DeviceBuffer[DType.float32], rows: Int, targets: Int
) raises:
    """The rows x T means at their targets' scales, in place."""
    ctx.enqueue_function[gpr_targets_shift_kernel](
        _p(dst), _p(dscales), Int32(rows), Int32(targets), grid_dim=_blocks(rows * targets), block_dim=_TPB,
    )


def gpr_targets_spread(
    ctx: DeviceContext, src: DeviceBuffer[DType.float32], dst: DeviceBuffer[DType.float32],
    dscales: DeviceBuffer[DType.float32], cells: Int, targets: Int, mode: Int,
) raises:
    """`cells` normalized variances (mode GP_UNNORM_STD) or covariances (GP_UNNORM_COV) -> cells x T words."""
    ctx.enqueue_function[gpr_targets_spread_kernel](
        _p(src), _p(dst), _p(dscales), Int32(cells), Int32(targets), Int32(mode),
        grid_dim=_blocks(cells * targets), block_dim=_TPB,
    )


def gpr_targets_draws(
    ctx: DeviceContext, dmean: DeviceBuffer[DType.float32], dlz: DeviceBuffer[DType.float32],
    dst: DeviceBuffer[DType.float32], dscales: DeviceBuffer[DType.float32], rows: Int, targets: Int, samples: Int,
) raises:
    """rows x T x samples draws from the normalized means (rows x T) and L_C Z (rows x (T samples))."""
    ctx.enqueue_function[gpr_targets_draw_kernel](
        _p(dmean), _p(dlz), _p(dst), _p(dscales), Int32(rows), Int32(targets), Int32(samples),
        grid_dim=_blocks(rows * targets * samples), block_dim=_TPB,
    )
