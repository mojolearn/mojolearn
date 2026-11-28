# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse (CSR) fit and projection of PCA and TruncatedSVD as one RUN
call each (lane sc-sparse-pca-1, 2026-11-28): the decomposition image's
TruncatedSVD ABI routes TSVD_CSR_FIT and TSVD_CSR_PROJECT
(x_decomp/csr_pca.mojo), with the GIL released (`tsvd_run_fit`).

Reached only for a SciPy CSR X (the doors decide once, at admission, where
they already read the input's format): no dense caller reaches this file.
The values are tested finite by the entry over its own upload and refused
here in admit_x's words."""
from std.python import PythonObject
from bindings.decomp_csr_unpack import DecompCsr
from bindings.decomp_device_route_door import (
    decomp_cpu_table, decomp_route_expected_vendor, decomp_route_on_cpu_image,
)
from bindings.py_balanced import py_get, py_type
from bindings.tsvd_descriptor_boundary_door import tsvd_connect, tsvd_factory, tsvd_run_fit
from core.pca_native_api import PCAFoldStore
from core.tsvd_native_api import TSVDFitRequest
from core.tsvd_csr_api import TSVD_CAP_CSR, TSVD_CSR_COV, TSVD_CSR_FIT, TSVD_CSR_PROJECT
from x_decomp.tsvd_descriptor_boundary_run import tsvd_capabilities


def decomp_csr_capable(connection: Int) raises -> Bool:
    """Whether a connected decomposition image exports the CSR routes."""
    return connection >= 0 and (tsvd_capabilities(connection) & TSVD_CAP_CSR) != 0


def decomp_csr_connection(device: Int, tier: Int, table: String, cpu_table: String,
                          context: PythonObject) raises -> Int:
    """The decomposition image's TruncatedSVD-ABI connection for an
    estimator's route (`device`, `tier` 1 identical / 0 fast), read from the
    context table `table` (the device image) or `cpu_table` (the CPU image
    of a `device="cpu"` route): -1 when that image is not built or does not
    export the CSR routes (the door then keeps its densifying route, which
    serves every input it served before). A vendor or mode that differs
    from the route is refused (`tsvd_connect`)."""
    var name = String("identical") if tier == 1 else String("fast")
    var key = table
    if decomp_route_on_cpu_image(device, context):
        if decomp_cpu_table(context, PythonObject(cpu_table)) is None:
            return -1
        key = cpu_table
    if py_get(context, PythonObject(key)) is None:
        return -1
    var factory = tsvd_factory(context, key, name)
    if factory is None or py_type(factory) is py_type(PythonObject("")):
        return -1
    var connection = tsvd_connect(factory, tier, decomp_route_expected_vendor(device, context))
    return connection if decomp_csr_capable(connection) else -1


def decomp_csr_fit(connection: Int, mut x: DecompCsr, center: Bool, exact: Bool, count: Int, oversamples: Int,
                   iterations: Int, auto_iterations: Bool, seed: Int, components: Int, mean: Int, variance: Int,
                   ratio: Int, singular: Int, projection: Int, est: String) raises -> Float64:
    """The fit of the admitted CSR into the given float32 outputs (`mean` 0
    for TruncatedSVD, `projection` 0 for a fit without one): `exact`, PCA's
    covariance solver (TSVD_CSR_COV); else the randomized solver
    (`center`: PCA, else TruncatedSVD). Returns the noise variance."""
    var noise = List[Float64](length=1, fill=0.0)
    var block = x.request_block(center, mean, projection, Int(noise.unsafe_ptr()))
    var request = TSVDFitRequest(block, components, singular, variance, ratio, x.rows, x.cols, count,
        oversamples, iterations, auto_iterations, seed, True, TSVD_CSR_COV if exact else TSVD_CSR_FIT,
        PCAFoldStore())
    var result = tsvd_run_fit(connection, request)
    x.keep_alive()
    # audit-9: the densified fit this route replaces (decomp_admit's sparse branch, admit_x(dense, 2, "X", ...))
    # refused a non-finite sparse X in admit_x's plain words, without the estimator suffix; an existing sparse
    # caller gets the same refusal text from the CSR route
    if result.finite != 0:
        raise Error("Input X contains NaN or infinity")
    _ = est
    return noise[0]


def decomp_csr_project(connection: Int, mut x: DecompCsr, components: Int, mean: Int, dst: Int, count: Int,
                       est: String) raises:
    """dst (rows x count) = X components^T, minus the fitted mean's
    projection when `mean` is nonzero (PCA), for the admitted CSR. The
    stored values are tested finite by the route over its own upload and a
    non-finite X is refused in admit_x's plain words (audit-9): the
    densified transform these doors replaced (decomp_admit's sparse branch,
    admit_x(dense, 2, "X") with its finite test) refused it. The host
    inference classes, whose densified projection carries a NaN through
    (python/mojolearn/tests/test_host_projection_native.py
    `test_sparse_nonfinite_values_keep_existing_kernel_contract`), never
    reach this route."""
    var block = x.request_block(False, mean, dst, 0)
    var request = TSVDFitRequest(block, components, 0, 0, 0, x.rows, x.cols, count, 0, 0, False, 0, True,
        TSVD_CSR_PROJECT, PCAFoldStore())
    var result = tsvd_run_fit(connection, request)
    x.keep_alive()
    if result.finite != 0:
        raise Error("Input X contains NaN or infinity")
    _ = est
