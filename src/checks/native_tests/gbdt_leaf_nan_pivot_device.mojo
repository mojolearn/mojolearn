# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A leaf's Newton system whose pivot is no number is not positive definite (lane w886a, 2026-12-25): LAPACK's dpotrf stops at a
pivot that is not above 0, a NaN included, and the leaf's direction is then its gradient, as the host column's
(gbdt/lapack/linear_system.mojo). Until lane w886 the two device kernels went on past a NaN and the leaf's values were NaN.

Two leaves of three classes, both kernels (threadgroup memory and one thread a leaf). Worked by hand:
  leaf 0  Hessian diag(4, NaN, 1), gradient (1, 2, 3): the second pivot is NaN: direction (1, 2, 3), one fallback counted
  leaf 1  Hessian diag(4, 16, 1), gradient (1, 2, 3): direction (1/4, 1/8, 3), none counted
A public fit reaches a NaN pivot only through an infinite sum of Hessians, whose leaf has no value to work by hand, so the
kernels are launched here. Device only: the host's test is the body itself (cholesky/chol_cell.mojo)."""
from std.memory import bitcast
from std.testing import TestSuite
from max.gpu.host import DeviceContext
from checks.native_tests.testsuite_cases import require
from core.transfer import transfer_download_list, transfer_upload_list
from gbdt.methods.leaves_estimation.device_walker import (
    WALK_SOLVE_BLOCK, multi_walker_block_solve_kernel, multi_walker_thread_solve_kernel,
)

comptime _K = 3
comptime _LEAVES = 2
comptime _TRI = 6


def _case(ctx: DeviceContext, blocked: Bool) raises:
    var gone = bitcast[DType.float32](UInt32(0x7FC00000))
    var gradient: List[Float32] = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    # the lower triangle by rows, one leaf after another (layout 1)
    var hessian: List[Float32] = [4.0, 0.0, gone, 0.0, 0.0, 1.0, 4.0, 0.0, 16.0, 0.0, 0.0, 1.0]
    var none = List[UInt32](length=_LEAVES, fill=UInt32(0))
    var d_der = transfer_upload_list[DType.float32](ctx, gradient, _LEAVES * _K, _LEAVES * _K)
    var d_hess = transfer_upload_list[DType.float32](ctx, hessian, _LEAVES * _TRI, _LEAVES * _TRI)
    var d_count = transfer_upload_list[DType.uint32](ctx, none, _LEAVES, _LEAVES)
    var d_dir = ctx.enqueue_create_buffer[DType.float32](_LEAVES * _K)
    var d_sigma = ctx.enqueue_create_buffer[DType.uint64](_LEAVES * _K * _K)
    var d_sol = ctx.enqueue_create_buffer[DType.uint64](_LEAVES * _K)
    if blocked:
        ctx.enqueue_function[multi_walker_block_solve_kernel](
            d_der.unsafe_ptr(), d_hess.unsafe_ptr(), Int32(1), Int32(_TRI), UInt64(0), Int32(_LEAVES), Int32(_K),
            Int32(_K), Int32(0), d_count.unsafe_ptr(), d_dir.unsafe_ptr(),
            grid_dim=(_LEAVES, 1, 1),
            block_dim=(WALK_SOLVE_BLOCK, 1, 1),
        )
    else:
        ctx.enqueue_function[multi_walker_thread_solve_kernel](
            d_der.unsafe_ptr(), d_hess.unsafe_ptr(), Int32(1), Int32(_TRI), UInt64(0), Int32(_LEAVES), Int32(_K),
            Int32(_K), Int32(0), d_sigma.unsafe_ptr(), d_sol.unsafe_ptr(), d_count.unsafe_ptr(), d_dir.unsafe_ptr(),
            grid_dim=(1, 1, 1),
            block_dim=(64, 1, 1),
        )
    var direction = transfer_download_list[DType.float32](ctx, d_dir, _LEAVES * _K)  # waits inside
    var counts = transfer_download_list[DType.uint32](ctx, d_count, _LEAVES)
    _ = d_der
    _ = d_hess
    _ = d_sigma
    _ = d_sol
    var which = String("the block kernel") if blocked else String("the thread kernel")
    var wanted: List[Float32] = [1.0, 2.0, 3.0, 0.25, 0.125, 3.0]
    for i in range(_LEAVES * _K):  # small-loop(two leaves of three numbers)
        require(direction[i] == wanted[i],
                which + ": number " + String(i) + " is " + String(direction[i]) + ", not " + String(wanted[i]))
    require(counts[0] == 1 and counts[1] == 0, which + ": the fallbacks are " + String(counts[0]) + ", "
            + String(counts[1]) + ", not 1, 0")


def test_nan_pivot() raises:
    var ctx = DeviceContext()
    _case(ctx, True)
    _case(ctx, False)
    _ = ctx


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
