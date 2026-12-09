# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN pieces of `bindings/_mojolearn_decomp_host.mojo` (PCA and TruncatedSVD on
the CPU column, release family decomp): the typed bodies of the host
TruncatedSVD transform and inverse transform, and the decomposition member
publication at module init. Typed Mojo only, no Python import
(tools/python_free_dirs.sh).

Lane binding-split-2 (2026-11-28): `tsvd_transform_host_words` and
`inverse_transform_host_words` moved whole out of
`glm/mojolearn_estimators_host_run.mojo` with the entries that call them,
character for character; the door releases the GIL around each exactly where
the estimators host binding did."""
from glm.estimators_host_positive import _positive
from core.classical_host_predict import host_inverse_transform_into, host_tsvd_transform_into
from core.host_finite_scan import host_finite_status
from core.host_predict_threads import host_predict_task_count
from core.hostptr import f32_ptr, read_f32
from decomposition.decomposition_member import decomposition_member_publish
from decomposition.pca_native_host import PCA_HOST_API
from checks.numerics import GLOBAL_NUMERIC_MODE


def tsvd_transform_host_words(
    x_address: Int, c_address: Int, op: MutPointer[Float32, MutUntrackedOrigin],
    nr: Int, nf: Int, nc: Int, test: Bool,
) raises -> Int:
    # Called with the GIL released by the door (tsvd_transform_binding).
    var status = 0
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    _positive(nc, "n_components")
    if test:
        # parallel: the deferred finite test of X (SIMD scan across the host's cores)
        status = Int(host_finite_status(x_address, nr * nf))
    if status == 0:
        host_tsvd_transform_into(
            f32_ptr(x_address), f32_ptr(c_address), op, nr, nf, nc,
            host_predict_task_count(nr),
        )
    return status


def inverse_transform_host_words(
    z_address: Int, c_address: Int, m_address: Int, op: MutPointer[Float32, MutUntrackedOrigin],
    nr: Int, nf: Int, nc: Int, add_mean: Bool,
) raises:
    # Called with the GIL released by the door (inverse_transform_binding).
    _positive(nr, "n_rows")
    _positive(nf, "n_features")
    _positive(nc, "n_components")
    var components = read_f32(c_address, nc * nf)
    var mu = read_f32(m_address, nf) if add_mean else List[Float32]()
    host_inverse_transform_into(
        f32_ptr(z_address), components, mu, op, nr, nf, nc, add_mean,
        host_predict_task_count(nr),
    )



def _publish_decomposition_member() raises:
    # PCA and TruncatedSVD members (core/decomposition_member.mojo): they call the
    # PCA / TruncatedSVD entries their route carries, never a table.
    # Lane binding-split-2: published by this image at its init, as the estimators
    # host binding did beside the linear member (glm/mojolearn_estimators_host_run.mojo
    # `_publish_linear_entry_table`, the same mode and vendor words); the publisher
    # address is this image's PCA descriptor table (any stable nonzero address of
    # the image, core/member_abi.mojo `member_publish`).
    var api = PCA_HOST_API.get_or_create_ptr()
    decomposition_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(api[].entries.unsafe_ptr()))
