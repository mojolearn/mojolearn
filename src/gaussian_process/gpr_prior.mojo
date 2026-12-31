# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianProcessRegressor BEFORE a fit (lane w708): the zero-mean prior of the kernel at the query rows, for
`n_targets` targets, on the device. scikit-learn 1.9.1 _gpr.py `predict` ("Unfitted; predict based on GP prior") and
`sample_y`:

    y_mean   zeros((n, n_targets))                         the member's own (no kernel is read)
    y_std    sqrt(kernel.diag(X)), once per target         `gpr_prior_std_device`
    y_cov    kernel(X), once per target on a last axis     `gpr_prior_cov_device`
    samples  draws of N(0, kernel(X)), one set a target    `gpr_prior_sample_device`

kernel(X) is the posterior's own `kernel_(X)` launch (`gp_kernel_matrix`, is_self True: a WhiteKernel's noise on the
diagonal) and the draws are the posterior's (`estimator.mojo` `_gp_draws`: DEVIATION 2793's jittered Cholesky and
position-mapped normals). The host column: gaussian_process/host/sample_y_oracle.mojo `gpr_host_prior_*`."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import ftz, identical_sqrt
from core.device_zero import enqueue_fill
from core.identity_trace import IdentityTrace
from gaussian_process.checks.kernels import (
    GPKernelSpec, gp_kernel_diag, gp_kernel_diag_varies, gp_kernel_matrix, gp_kernel_stack_floats, gp_validate_kernel,
)
from gaussian_process.gp_diag import gp_kernel_diag_rows
from gaussian_process.checks.sample_y import gp_sample_y_validate
from gaussian_process.estimator import (
    GP_FOLD_TEST_ROWS, _family_ctx, _gp, _gp_draws, _left_or_down, _length_scale_table, _upload, _x_device,
    gp_validate_data,
)  # (`to` below 0 in the three functions, lane w1180: the hand-off slot the answer is left in, the list then empty)

comptime _TPB = 256
comptime _P = MutPointer[Float32, MutAnyOrigin]


def gp_prior_repeat_kernel(dst: _P, kss: _P, cells: Int32, targets: Int32):
    """dst[cell, target] = K[cell], one thread per word of dst."""
    var t = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    var k = Int(targets)
    if t < Int(cells) * k:
        dst.unsafe_store(t, kss.unsafe_load(t // k))


def gp_prior_std_kernel(dst: _P, diag: _P, rows: Int32, targets: Int32):
    """dst[row, target] = sqrt(diag[row]), one thread per word of dst."""
    var t = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    var k = Int(targets)
    if t < Int(rows) * k:
        dst.unsafe_store(t, ftz(identical_sqrt(diag.unsafe_load(t // k))))


def gpr_prior_std_value(kernel: GPKernelSpec, n_features: Int) raises -> Float32:
    """sqrt(k(x, x)) of a kernel whose diagonal is one value (DEVIATION 1770, `gp_kernel_diag`)."""
    gp_validate_kernel(kernel, n_features)
    return ftz(identical_sqrt(gp_kernel_diag(kernel)))


def gpr_prior_std_device(
    kernel: GPKernelSpec, x_star: List[Float32], xs_word: Int, n_star: Int, n_features: Int, targets: Int, to: Int = 0
) raises -> List[Float32]:
    """The prior's standard deviation, n_star x targets words: one value and one download, or where the kernel's
    diagonal varies with the row (lane w737) each row's own. X is read in that case alone."""
    var count = n_star * targets
    var value = gpr_prior_std_value(kernel, n_features)
    var ctx = _family_ctx()
    if gp_kernel_diag_varies(kernel):
        if xs_word >= 0:
            gp_validate_data(x_star, n_star, n_features, String("X_star"))
        var dxs = _x_device(ctx, x_star, xs_word, n_star, n_features, String("X_star"), GP_FOLD_TEST_ROWS,
                            String("GaussianProcessRegressor"))
        var dls = _upload(ctx, _length_scale_table(kernel))
        var diag = gp_kernel_diag_rows(ctx, dxs, dls, n_star, n_features, kernel)
        var dout = ctx.enqueue_create_buffer[DType.float32](count)
        ctx.enqueue_function[gp_prior_std_kernel](
            _gp(dout), _gp(diag), Int32(n_star), Int32(targets), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB
        )
        var each = _left_or_down(ctx, dout, count, to)
        _ = dxs^
        _ = dls^
        _ = diag^
        _ = dout^
        _ = ctx^
        return each^
    var dstd = ctx.enqueue_create_buffer[DType.float32](count)
    enqueue_fill(ctx, dstd, value)
    var std = _left_or_down(ctx, dstd, count, to)
    _ = dstd^
    _ = ctx^
    return std^


def _prior_k(
    ctx: DeviceContext, x_star: List[Float32], xs_word: Int, n_star: Int, n_features: Int, kernel: GPKernelSpec,
) raises -> DeviceBuffer[DType.float32]:
    """kernel(X, X), n_star x n_star, left on the device; synchronized, so its scratch may go."""
    if xs_word >= 0:
        gp_validate_data(x_star, n_star, n_features, String("X_star"))
    var dxs = _x_device(ctx, x_star, xs_word, n_star, n_features, String("X_star"), GP_FOLD_TEST_ROWS,
                        String("GaussianProcessRegressor"))
    var dls = _upload(ctx, _length_scale_table(kernel))
    var dkss = ctx.enqueue_create_buffer[DType.float32](n_star * n_star)
    var dstack = ctx.enqueue_create_buffer[DType.float32](gp_kernel_stack_floats(n_star, n_star))
    var trace = IdentityTrace()
    ctx.synchronize()
    gp_kernel_matrix(ctx, dkss, dxs, dxs, dls, dstack, n_star, n_star, n_features, kernel, True, trace, "gp.prior.kss")
    ctx.synchronize()
    _ = dxs^
    _ = dls^
    _ = dstack^
    return dkss^


def gpr_prior_cov_device(
    kernel: GPKernelSpec, x_star: List[Float32], xs_word: Int, n_star: Int, n_features: Int, targets: Int, to: Int = 0
) raises -> List[Float32]:
    """The prior covariance, n_star x n_star x targets row-major, each target's the same."""
    if n_star <= 0:
        raise Error("gpr_predict_cov_host: n_star must be positive, got " + String(n_star))
    var ctx = _family_ctx()
    var dkss = _prior_k(ctx, x_star, xs_word, n_star, n_features, kernel)
    var cells = n_star * n_star
    if targets == 1:
        var cov = _left_or_down(ctx, dkss, cells, to)
        _ = dkss^
        _ = ctx^
        return cov^
    var total = cells * targets
    var dcov = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_function[gp_prior_repeat_kernel](
        _gp(dcov), _gp(dkss), Int32(cells), Int32(targets), grid_dim=(total + _TPB - 1) // _TPB, block_dim=_TPB
    )
    var cov = _left_or_down(ctx, dcov, total, to)
    _ = dkss^
    _ = dcov^
    _ = ctx^
    return cov^


def gpr_prior_sample_device(
    kernel: GPKernelSpec, x_star: List[Float32], xs_word: Int, n_star: Int, n_features: Int, targets: Int,
    n_samples: Int, seed: UInt64, to: Int = 0,
) raises -> List[Float32]:
    """n_star x targets x n_samples draws of N(0, kernel(X)) row-major. Every target has the same covariance, so the
    factor is made once and target t's draw s is column t * n_samples + s of the one stream: independent targets."""
    gp_sample_y_validate(0, n_star, n_samples)
    var ctx = _family_ctx()
    var dkss = _prior_k(ctx, x_star, xs_word, n_star, n_features, kernel)
    var dmean = ctx.enqueue_create_buffer[DType.float32](n_star)
    enqueue_fill(ctx, dmean, Float32(0.0))
    var trace = IdentityTrace()
    var draws = _gp_draws(ctx, dkss, dmean, n_star, targets * n_samples, seed, trace, False, Float32(1.0), Float32(0.0),
                          to=to)
    _ = dkss^
    _ = dmean^
    _ = ctx^
    return draws^
