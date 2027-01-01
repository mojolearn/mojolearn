# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The affinity K(x_i, x_j) of every pair of rows by a pairwise kernel, on the metrics image's device: 'rbf'
(lane vdf-misc3, 2026-11-24) and scikit-learn's other kernel names (lane w1289).

One thread per cell runs the one pairwise kernel body's `pair_kernel` (kernel_methods/kernel_cells.mojo), its kind a
compile-time code, chosen once a launch. The host column (spectral/spectral_affinity_plan.mojo
`spectral_kernel_rows_host`) runs the same cell across the host's cores with the same once-flushed numbers, so the two
columns are one body. The same kernel answers a predict's cells, new rows by training rows
(spectral/impl/spectral_predict.mojo). The n x n result stays on the device.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from x_decomp.cells import F32Ptr
from kernel_methods.kernel_cells import (
    pair_kernel, PK_LINEAR, PK_POLYNOMIAL, PK_POLYNOMIAL_REAL, PK_RBF, PK_SIGMOID, PK_LAPLACIAN, PK_COSINE, PK_CHI2,
    PK_ADDITIVE_CHI2,
)
from metrics.metrics_store import metrics_store_buffer
from core.fold_x_word import fold_x_slot
from core.zero_row_device import device_first_negative_word
from spectral.impl.spectral_predict_common import SpectralKernel, spectral_kernel_negative_rows

comptime KERNEL_TPB = 128


def kernel_affinity_kernel[KIND: Int](
    queries: F32Ptr, rows: F32Ptr, dst: F32Ptr, q_in: Int32, n_in: Int32, d_in: Int32, gamma: Float32, coef0: Float32,
    degree: Int32, degree_f: Float32, whole: Int32, odd: Int32,
):
    """dst[i * n + j] = K(queries_i, rows_j), one thread per cell; the numbers are flushed once by the launch's caller
    (never per cell)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if t < Int(q_in) * n:
        var d = Int(d_in)
        dst.unsafe_store(t, pair_kernel[KIND](queries, (t // n) * d, rows, (t % n) * d, d, gamma, coef0, Int(degree),
                                              degree_f, whole != 0, odd != 0))


def _launch[KIND: Int](
    ctx: DeviceContext, mut queries: DeviceBuffer[DType.float32], mut rows: DeviceBuffer[DType.float32],
    mut dst: DeviceBuffer[DType.float32], q: Int, n: Int, d: Int, kernel: SpectralKernel,
) raises:
    ctx.enqueue_function[kernel_affinity_kernel[KIND]](
        queries.unsafe_ptr(), rows.unsafe_ptr(), dst.unsafe_ptr(), Int32(q), Int32(n), Int32(d), kernel.gamma,
        kernel.coef0, Int32(kernel.degree), kernel.degree_f, Int32(1 if kernel.whole else 0),
        Int32(1 if kernel.odd else 0),
        grid_dim=(max((q * n + KERNEL_TPB - 1) // KERNEL_TPB, 1), 1, 1), block_dim=(KERNEL_TPB, 1, 1),
    )


def kernel_cells_device(
    ctx: DeviceContext, mut queries: DeviceBuffer[DType.float32], mut rows: DeviceBuffer[DType.float32],
    mut dst: DeviceBuffer[DType.float32], q: Int, n: Int, d: Int, kernel: SpectralKernel, alike: Bool = False,
) raises:
    """The q x n kernel values of two sets of rows on `ctx` into `dst`: one launch, of the kernel of this kind. Enqueued:
    the caller waits before it frees a buffer. `queries` and `rows` may be two handles of one buffer (read only; `alike`
    says that they are). The chi-squared kernels refuse a negative row value, as scikit-learn's do (one launch and one word
    read a set of rows, theirs alone)."""
    if q * n > 2147483647:
        raise Error("spectral embedding: the kernel affinity exceeds the Int32 index bound")
    if kernel.kind == PK_CHI2 or kernel.kind == PK_ADDITIVE_CHI2:
        if (device_first_negative_word(ctx, queries, q * d) >= 0
                or (not alike and device_first_negative_word(ctx, rows, n * d) >= 0)):
            raise Error(spectral_kernel_negative_rows())
    if kernel.kind == PK_RBF:
        _launch[PK_RBF](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_LINEAR:
        _launch[PK_LINEAR](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_POLYNOMIAL:
        _launch[PK_POLYNOMIAL](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_POLYNOMIAL_REAL:
        _launch[PK_POLYNOMIAL_REAL](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_SIGMOID:
        _launch[PK_SIGMOID](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_LAPLACIAN:
        _launch[PK_LAPLACIAN](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_COSINE:
        _launch[PK_COSINE](ctx, queries, rows, dst, q, n, d, kernel)
    elif kernel.kind == PK_CHI2:
        _launch[PK_CHI2](ctx, queries, rows, dst, q, n, d, kernel)
    else:
        _launch[PK_ADDITIVE_CHI2](ctx, queries, rows, dst, q, n, d, kernel)


def kernel_affinity_device(
    ctx: DeviceContext, x_addr: Int, n: Int, d: Int, kernel: SpectralKernel, mut dst: DeviceBuffer[DType.float32],
) raises:
    """X (n x d float32 at the host address `x_addr`) uploaded once, the n x n
    affinity written into `dst` (at least max(n * n, 1) words) on the device.

    A NEGATIVE `x_addr` (lane vdf-scope-cluster8, core/fold_x_word.mojo) names
    a slot of the metrics image's resident store holding X (a model-selection
    fold taken on the device, the same context): the kernel reads that slot in
    place, no upload; the same cells on the same words."""
    var dx: DeviceBuffer[DType.float32]
    if x_addr < 0:
        dx = metrics_store_buffer(fold_x_slot(x_addr), max(n * d, 1))
    else:
        dx = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
        if n * d > 0:
            ctx.enqueue_copy(dst_buf=dx, src_ptr=F32Ptr(unsafe_from_address=x_addr))
    var again = dx.copy()  # (a second handle of the same words: a launch takes each buffer once)
    kernel_cells_device(ctx, again, dx, dst, n, n, d, kernel, True)
    # The upload is read by the kernel: keep it alive until the stream has run it.
    ctx.synchronize()
    _ = again^
    _ = dx^
