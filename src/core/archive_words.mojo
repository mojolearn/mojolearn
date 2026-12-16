# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL FILE WORDS SHARED BY THE FRONT AND THE FAMILY UNITS (lane split-seams-b, 2026-12-08): the refusals
core/archive_member_entry.mojo and every family's load body give (`archive_pending`, `_owner`, `_not_held`, moved
here unchanged), and which member family reads a model file format (`archive_tag_family`), so that the front sends a
load to the unit of that family (core/seam_archive.mojo) without compiling any family's reader. Words and compares only,
no family import; once per save or load."""
from core.member_families import (
    MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_CD, MEMBER_FAMILY_LOGISTIC,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_KERNEL_APPROX,
    MEMBER_FAMILY_FOREST, MEMBER_FAMILY_ISOLATION_FOREST, MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_MIXTURE,
    MEMBER_FAMILY_HIERARCHY, MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_KERNEL_SVM,
    MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_GP, MEMBER_FAMILY_FORECAST_X,
    MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_NN_LAYER,
)


#: The refusal of a format whose member state is served through C but whose file is not yet: the exact owed work.
def archive_pending(tag: String) -> String:
    if tag == "mojolearn-gp-1" or tag == "mojolearn.gpc.v1":
        return ("NotImplementedError: mojolearn core C API: " + tag + " files are not read or written through the C "
            + "library yet: a saved Gaussian process carries its fitted kernel as a postfix node table (kinds, params, "
            + "ls_len, ls) that a construction by name cannot take until kernel objects are values of the C library "
            + "(core/schema/gp.json `kernel`: the GP pass, SCHEMA_READER_SPEC 4.2)")
    return ("NotImplementedError: mojolearn core C API: the model file is " + tag + ", whose estimator has no C "
        + "state yet (docs/plans/C_LIBRARY_PASS3_SPEC.md section 7: " + _owner(tag) + " serves the class and its "
        + "file through core/archive_member_entry.mojo)")


def _owner(tag: String) -> String:
    """The pass-3 lane (spec 7.1 / 7.2) whose class a not-yet-served format belongs to."""
    # (lane lack-a3) arima-1 / -2, gbdt-1 (lane lack-a2), holtwinters-1 and hdbscan-2 are served by `_load_of`: their
    # branches here, unreachable since, are removed (merge, wire-gen2: radius-1 / ivf-flat-1 are lane lack-b2's,
    # served too)
    if (tag == "mojolearn-cagra-2"
            or tag == "mojolearn-ivf-pq-1" or tag == "mojolearn-ivf-rabitq-1" or tag == "mojolearn-ivf-sq-1"):
        return String("lane M-NBR (RadiusNeighbors*, IVFIndex and the four ANN index kinds)")
    # (lane nn-graph2) embedding-1 is served by `_load_of` / `_save_members` (core/archive_member_embedding.mojo)
    return String("the lane that serves its class")


def _not_held(saved: String, tag: String) -> Error:
    return Error("ValueError: mojolearn: the model bytes were saved by " + saved + ", which " + tag + " does not hold")


def archive_tag_family(tag: String) -> Int:
    """The member family whose unit reads model file format `tag` (the tests of core/archive_member_entry.mojo
    `_load_of`, in its order), -1 when no family serves it (the caller refuses it with `archive_pending`). One
    compare chain, once per load."""
    if tag == "mojolearn-kmeans-1":
        return MEMBER_FAMILY_KMEANS
    if tag == "mojolearn-scaler-1":
        return MEMBER_FAMILY_SCALER
    if tag == "mojolearn-linear-2" or tag == "mojolearn-linear-1":
        return MEMBER_FAMILY_LINEAR
    if tag == "mojolearn-cd-1":
        return MEMBER_FAMILY_CD
    if tag == "mojolearn-logistic-1":
        return MEMBER_FAMILY_LOGISTIC
    if tag == "mojolearn-cholesky-1":
        return MEMBER_FAMILY_CHOLESKY
    if tag == "mojolearn-pca-1" or tag == "mojolearn-tsvd-1":
        return MEMBER_FAMILY_DECOMPOSITION
    if tag == "mojolearn-kernel-ridge-1":
        return MEMBER_FAMILY_KERNEL_RIDGE
    if tag == "mojolearn-nystroem-1" or tag == "mojolearn-rbf-sampler-1":
        return MEMBER_FAMILY_KERNEL_APPROX
    if tag.startswith("mojolearn-randomforest-1") or tag.startswith("mojolearn-extratrees-1"):
        return MEMBER_FAMILY_FOREST
    if tag == "mojolearn-iforest-2" or tag == "mojolearn-iforest-1":
        return MEMBER_FAMILY_ISOLATION_FOREST
    if tag == "mojolearn-dbscan-1" or tag == "mojolearn-kde-1":
        return MEMBER_FAMILY_DENSITY
    if tag == "mojolearn-gmm-1":
        return MEMBER_FAMILY_MIXTURE
    if tag == "mojolearn-agglomerative-1":
        return MEMBER_FAMILY_HIERARCHY
    if tag == "mojolearn-spectral-1":
        return MEMBER_FAMILY_SPECTRAL
    if (tag == "mojolearn-knn-1" or tag == "mojolearn-radius-1" or tag == "mojolearn-ivf-flat-1"
            or tag == "mojolearn-ivf-pq-1" or tag == "mojolearn-cagra-2" or tag == "mojolearn-ivf-sq-1"
            or tag == "mojolearn-ivf-rabitq-1"):
        return MEMBER_FAMILY_NEIGHBORS
    if tag == "mojolearn-svc-1" or tag == "mojolearn-svr-1":
        return MEMBER_FAMILY_KERNEL_SVM
    if tag == "mojolearn-umap-1":
        return MEMBER_FAMILY_MANIFOLD
    if tag == "mojolearn-gbdt-1":
        return MEMBER_FAMILY_GBDT
    if tag == "mojolearn-arima-1" or tag == "mojolearn-arima-2":
        return MEMBER_FAMILY_FORECAST
    if tag == "mojolearn-gp-1" or tag == "mojolearn.gpc.v1":
        return MEMBER_FAMILY_GP
    if tag == "mojolearn-holtwinters-1":
        return MEMBER_FAMILY_FORECAST_X
    if tag == "mojolearn-hdbscan-2":
        return MEMBER_FAMILY_HDBSCAN
    if tag == "mojolearn-embedding-1":
        return MEMBER_FAMILY_NN_LAYER
    return -1
