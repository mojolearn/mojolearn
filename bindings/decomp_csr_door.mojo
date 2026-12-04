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


# `decomp_csr_fit` / `decomp_csr_project` (the CSR fit and projection of PCA and TruncatedSVD) moved into the
# decomposition member (core/decomposition_member.mojo `_fit_pca_csr`, `_query_pca_csr`, `_fit_tsvd_csr`,
# `_query_tsvd_csr`) by lane typed-core-L5 waves 4d-4f; recoverable at a622721c6f.
