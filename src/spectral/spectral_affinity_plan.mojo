# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Spectral kernel affinities: on the host the one pairwise kernel body's cells across the host's cores; 'rbf' with a
resident x_decomp entry by its device cell sequence with native scratch/handles."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.host_parallel import host_parallelize
from kernel_methods.kernel_cells import (  # audit w530-t4a: the host column from the device's body
    pair_kernel, PK_LINEAR, PK_POLYNOMIAL, PK_POLYNOMIAL_REAL, PK_RBF, PK_SIGMOID, PK_LAPLACIAN, PK_COSINE, PK_CHI2,
    PK_ADDITIVE_CHI2,
)
from spectral.impl.spectral_predict_common import (
    SPECTRAL_AFFINITY_RBF, SpectralKernel, spectral_kernel_numbers, spectral_kernel_of,
)
from x_decomp.descriptor_schema import (
    XD_DEV_ALLOC, XD_DEV_FREE, XD_DEV_UPLOAD,
    XD_DEV_DOWNLOAD, XD_DEV_EW, XD_DEV_SQDIST,
)


@fieldwise_init
struct SpectralRBFRequest(ImplicitlyCopyable, Movable):
    var source: Int
    var destination: Int
    var rows: Int
    var features: Int
    var gamma: Float64
    var resident: Bool


struct SpectralRBFCells(Movable):
    var entry: NativeDescriptorCall
    var handles: List[Int]

    def __init__(out self, entry: NativeDescriptorCall):
        self.entry = entry
        self.handles = List[Int]()

    def allocate(mut self, count: Int) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 1] = [count]
        var f: Array[Float64, 0] = []
        var handle = native_descriptor_call_fixed(self.entry, XD_DEV_ALLOC, a, p, f)
        self.handles.append(handle)
        return handle

    def __deinit__(deinit self):
        # Preserve the former ascending allocation-order quiet pool return.
        for i in range(len(self.handles)):  # driver-loop: at most five RBF operation buffers
            try:
                var a: Array[Int, 0] = []
                var p: Array[Int, 1] = [self.handles[i]]
                var f: Array[Float64, 0] = []
                _ = native_descriptor_call_fixed(self.entry, XD_DEV_FREE, a, p, f)
            except:
                pass


def spectral_rbf_affinity(entry: NativeDescriptorCall, request: SpectralRBFRequest) raises:
    var n = request.rows
    var d = request.features
    var nn = n * n
    var scale: Array[Float64, 1] = [-request.gamma]
    var scalar_zero: Array[Float64, 1] = [0.0]
    var distance: Array[Float64, 1] = [2.0]
    var no_floats: Array[Float64, 0] = []
    var no_addresses: Array[Int, 0] = []
    if request.resident:
        var cells = SpectralRBFCells(entry)
        var dsq = cells.allocate(max(nn, 1))
        var dx = cells.allocate(max(n * d, 1))
        var source: Array[Int, 1] = [request.source]
        var input_shape: Array[Int, 2] = [dx, n * d]
        _ = native_descriptor_call_fixed(entry, XD_DEV_UPLOAD, source, input_shape, no_floats)
        var sq: Array[Int, 7] = [dx, dx, dsq, n, n, d, 0]
        _ = native_descriptor_call_fixed(entry, XD_DEV_SQDIST, no_addresses, sq, distance)
        # One unused broadcast word, uploaded at the same stage as before.
        var zero = List[Float32](length=1, fill=0)
        var done = cells.allocate(1)
        var zero_address: Array[Int, 1] = [Int(zero.unsafe_ptr())]
        var zero_shape: Array[Int, 2] = [done, 1]
        _ = native_descriptor_call_fixed(entry, XD_DEV_UPLOAD, zero_address, zero_shape, no_floats)
        _ = zero
        var dscaled = cells.allocate(max(nn, 1))
        var scaling: Array[Int, 11] = [dsq, done, done, dscaled, 14, nn, n, 1, 3, 1, 3]
        _ = native_descriptor_call_fixed(entry, XD_DEV_EW, no_addresses, scaling, scale)
        var dexp = cells.allocate(max(nn, 1))
        var exponential: Array[Int, 11] = [dscaled, done, done, dexp, 9, nn, n, 1, 3, 1, 3]
        _ = native_descriptor_call_fixed(entry, XD_DEV_EW, no_addresses, exponential, scalar_zero)
        var destination: Array[Int, 1] = [request.destination]
        var output_shape: Array[Int, 2] = [dexp, nn]
        _ = native_descriptor_call_fixed(entry, XD_DEV_DOWNLOAD, destination, output_shape, no_floats)
        _ = cells^
        return
    # THE HOST COLUMN (audit w530-t4a; AGENTS.md "One body per operation": the host column from the same body): the
    # device's cell, kernel_methods/kernel_cells.mojo `rbf_rows_cell` (distance_cells.mojo `sqeuclidean_rows`, then
    # `exp_kernel_cell`), rows across the host's cores, with gamma flushed once as spectral/impl/
    # kernel_affinity_device.mojo takes it. It was the x_decomp image's generic sqdist -> scale -> exp operations (two
    # n x n intermediates, three passes), a second spelling of the same words; those buffers are gone.
    spectral_kernel_rows_host(request.source, n, request.source, n, d, spectral_kernel_of(
        SPECTRAL_AFFINITY_RBF, spectral_kernel_numbers(request.gamma, 0.0)), request.destination)


def spectral_kernel_rows_host(queries: Int, q: Int, rows: Int, n: Int, d: Int, kernel: SpectralKernel, destination: Int):
    """The kernel's values of `q` rows by `n`, both of `d` float32 features (host addresses), into the q x n words at
    `destination`: the fit's affinity (its rows by themselves) and a predict's (the new rows by the training rows; lane
    w1087). The device's cell (spectral/impl/kernel_affinity_device.mojo). Rows across the host's cores."""
    if kernel.kind == PK_RBF:
        _kernel_rows[PK_RBF](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_LINEAR:
        _kernel_rows[PK_LINEAR](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_POLYNOMIAL:
        _kernel_rows[PK_POLYNOMIAL](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_POLYNOMIAL_REAL:
        _kernel_rows[PK_POLYNOMIAL_REAL](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_SIGMOID:
        _kernel_rows[PK_SIGMOID](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_LAPLACIAN:
        _kernel_rows[PK_LAPLACIAN](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_COSINE:
        _kernel_rows[PK_COSINE](queries, q, rows, n, d, kernel, destination)
    elif kernel.kind == PK_CHI2:
        _kernel_rows[PK_CHI2](queries, q, rows, n, d, kernel, destination)
    else:
        _kernel_rows[PK_ADDITIVE_CHI2](queries, q, rows, n, d, kernel, destination)


def _kernel_rows[KIND: Int](queries: Int, q: Int, rows: Int, n: Int, d: Int, kernel: SpectralKernel, destination: Int):
    var px = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=queries)
    var py = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=rows)
    var po = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=destination)

    def row(i: Int) {imm px, imm py, imm po, imm n, imm d, imm kernel}:
        for j in range(n):  # one row's cells
            po.unsafe_store(i * n + j, pair_kernel[KIND](px, i * d, py, j * d, d, kernel.gamma, kernel.coef0,
                                                        kernel.degree, kernel.degree_f, kernel.whole, kernel.odd))

    host_parallelize(row, q, q * n * (d if d > 0 else 1))
