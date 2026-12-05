# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PCA's sparse (CSR) fit, fit_transform and transform (lane sc-sparse-pca-1,
2026-11-28): the solvers of x_decomp/csr_pca.mojo on the caller's CSR,
never densified, through bindings/decomp_csr_door.mojo: the EXACT covariance
solver (the centred covariance accumulated from the CSR, then the dense
covariance arm's eigen-solve) and the implicitly centred randomized solver.

THE RULE (decided once, at admission, where bindings/pca_fit_native_door.mojo
and bindings/pca_query_native_unpack.mojo already read the input's kind; a
dense X never reaches this file). A SciPy CSR X with whiten=False and
n_components None or an int is fitted here:
  * svd_solver 'covariance_eigh' or 'jacobi' (the dense exact solver's
    names): the exact covariance solver, n_components None keeping
    min(n_samples, n_features) as the dense arm does;
  * svd_solver 'randomized': the randomized solver (n_components below
    min(n_samples, n_features), the dense randomized refusal otherwise);
  * svd_solver 'auto' (the dense 'auto' IS the covariance solver, always):
    the covariance solver while its d x d covariance fits the bound
    `PCA_CSR_COV_AUTO_WORDS` (the covariance and its row-block partials are
    a workspace of at most that many words, and the eigen-solve is the dense
    'auto' one at that width); past it (very wide X, where d^2 words would
    outgrow device memory long before the sparse X does) the randomized
    solver, n_components None keeping min(n_samples, n_features) - 1
    (scikit-learn's rule for its sparse 'auto'), an int at or above
    min(n_samples, n_features) densified as before;
  * every other sparse X (svd_solver 'full', whiten=True, a float or 'mle'
    n_components, another sparse layout, a CSR whose row stores a column
    twice or out of order (audit-9), or a build whose decomposition
    image does not export the CSR routes) is densified and fitted as before
    ('arpack' stays refused by name before any input is read);
  * `transform` of a CSR X by a model fitted without whitening is the
    sparse projection X W^T - 1 (mean W^T), whatever solver fitted it.
The fitted attributes are the dense fit's names, shapes and types.

Lane typed-core-L5 wave 4e: the CSR fit, fit_transform and transform run in the decomposition member
(core/decomposition_member.mojo `_fit_pca_csr` / `_query_pca_csr`, the rule as RUN `pca_csr_exact` / `pca_csr_plan`)
from the public door (providers/python/member_decomposition_boundary_door.mojo `pca_public_*`); this file keeps the
eligibility test and the CSR connection. `pca_csr_fit`, `_pca_csr_publish`, `PCACsrFitted` and `_f32_output`
deleted, recoverable at 73fa5f3076."""
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.decomp_csr_door import decomp_csr_connection
from bindings.py_balanced import py_type
from core.device_route import DEVICE_CPU, DEVICE_GPU

#: The context tables of the decomposition image's TruncatedSVD ABI factories PCA's sparse route connects
#: (bindings/mojolearn/_native_pca_bridge.py): the device image's per mode, the CPU image's of `device="cpu"`.
comptime PCA_CSR_TABLE = "pca_csr_decomp"
comptime PCA_CSR_CPU_TABLE = "pca_csr_cpu_decomp"


def pca_csr_eligible(solver: String, whiten: Bool, requested: PythonObject) raises -> Bool:
    """The module docstring's rule, before the CSR is read: the solver, the
    whitening and the n_components type (the path and the count bound are
    decided once the shape is known, core/decomposition_member.mojo `pca_csr_plan`)."""
    if whiten:
        return False
    if solver != "randomized" and solver != "auto" and solver != "covariance_eigh" and solver != "jacobi":
        return False
    var bt = builtin_types()
    return requested is None or py_type(requested) is bt[].t_int


def pca_csr_connection(device: Int, tier: Int, context: PythonObject) raises -> Int:
    """The CSR route's connection for a PCA route, or -1 (densify)."""
    return decomp_csr_connection(device, tier, String(PCA_CSR_TABLE), String(PCA_CSR_CPU_TABLE), context)


def pca_csr_query_connection(vendor: String, tier: Int, context: PythonObject) raises -> Int:
    """The CSR route's connection for a fitted model's transform, from its
    connection's vendor word (`cpu`: the CPU image) and mode, or -1."""
    var device = DEVICE_CPU if vendor == "cpu" else DEVICE_GPU
    return pca_csr_connection(device, tier, context)
