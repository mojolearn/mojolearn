# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_neighbors member's fit admission in the core (lane fam1-d, 2026-12-06): the data checks OneClassSVM's public
fit makes that lived only in the Python adapter (bindings/svc_ocsvm_boundary_unpack.mojo `oc_fit_unpack`), here byte
for byte, so the C, R and Mojo callers of core/xneighbors_member.mojo kind 2 are refused in the same words and order.
Typed Mojo only: no Python, no adapter import. The other x_neighbors classes' data checks already live in the core
(neighbors/neighbors_local_run.mojo: NearestCentroid, LocalOutlierFactor, KNNImputer; neighbors/neighbors_semi_run.mojo
and neighbors/neighbors_graph_run.mojo: LabelPropagation / LabelSpreading, SVGP's rows).

Order (the Python door's): X admitted, then `ocsvm_check_precomputed` (kernel='precomputed' needs a square X), then the
weights: `ocsvm_check_weights` (one per row, none negative). Each runs once per fit; the weights' minimum is ONE
host pass (core/family_cast_impl.mojo `family_min_f32`), the same pass the door's `family_min` makes.

THE PYTHON ADAPTER KEEPS ITS COPY FOR NOW (fam1-common.md: nothing under bindings/ changes in this pass): the Python
pass makes `oc_fit_unpack` call these and deletes its own lines (one body)."""
from core.family_cast_impl import family_min_f32


def ocsvm_check_precomputed(precomputed: Bool, rows: Int, cols: Int) raises:
    """kernel='precomputed': X is the square Gram matrix."""
    if precomputed and rows != cols:
        raise Error("Precomputed matrix must be a square matrix.")


def ocsvm_check_weights(weights: Int, count: Int, rows: Int) raises:
    """The sample weights (a host float32 vector at address `weights`, `count` values; 0 / 0: none given): one per
    row of X, none negative. Once per fit."""
    if weights == 0:
        return
    if count != rows:
        raise Error("sample_weight and X have different numbers of samples")
    if rows > 0 and Float64(family_min_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=weights),
                                           count)) < 0.0:
        raise Error("negative sample_weight is not supported")
