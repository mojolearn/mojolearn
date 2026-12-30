# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Vector passes over admitted float32 words for the neighbor and cluster
public doors (p3-neighbors-cluster, 2026-11-06).

The public begins scanned every X word for NaN/infinity, and widened float32
results to float64, one scalar at a time. These do the same eight lanes at a
time (the `core/staged_download.mojo::_first_nonfinite` and
`core/host_helpers_impl.mojo::cast_f64_to_f32` forms), with the scalar tail.
The finite test reads only exponent bits and the widening is exact, so no
result or refusal changes. The finiteness scan is the shared
`core/host_finite_scan.mojo` one (SIMD, split across the host's cores; lane
fix-c1-c2-parallel-finite, 0.8.66 regression C2): it runs on the host before
the upload, so its threads are host threads and touch no device state.
"""
from core.host_finite_scan import host_all_finite_f32

comptime _P3NC_F32P = MutPointer[Float32, MutUntrackedOrigin]


# TOMBSTONE: p3nc_all_finite_f32 (a second name for the one finiteness scan) deleted 2026-11-08 by lane consol-a0-admission; code recoverable at ef4bce3a7e.
# Restore: experiments/removed/A0_ADMISSION_HELPERS.patch. Callers read core/host_finite_scan.mojo `host_all_finite_f32`.


comptime _P3NC_I32P = MutPointer[Int32, MutUntrackedOrigin]


def p3nc_dense_nnz_f32(p: _P3NC_F32P, n: Int) -> Int:
    """The count of words of `p[0:n]` that compare unequal to 0 (NaN counts,
    -0.0 does not): the entries SciPy's dense-to-CSR conversion keeps."""
    var count = 0
    for i in range(n):  # native output marshaling: one pass over a finished dense result
        if p.unsafe_load(i) != Float32(0):
            count += 1
    return count


def p3nc_dense_to_csr_f32(p: _P3NC_F32P, rows: Int, cols: Int, data: _P3NC_F32P,
                          indices: _P3NC_I32P, indptr: _P3NC_I32P):
    """`scipy.sparse.csr_matrix(dense)` of a C-order rows x cols float32
    block into preallocated buffers (data and indices hold
    `p3nc_dense_nnz_f32` entries, indptr rows + 1): row-major order, columns
    ascending, the same entries and values SciPy keeps."""
    var at = 0
    indptr.unsafe_store(0, Int32(0))
    for r in range(rows):  # native output marshaling: one pass over a finished dense result
        for c in range(cols):
            var v = p.unsafe_load(r * cols + c)
            if v != Float32(0):
                data.unsafe_store(at, v)
                indices.unsafe_store(at, Int32(c))
                at += 1
        indptr.unsafe_store(r + 1, Int32(at))
