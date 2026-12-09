# SPDX-License-Identifier: Apache-2.0
"""THE SHARED HOST SURFACE'S CALLS INTO THE FAMILIES' ADMISSION (lane split-seams-b, 2026-12-08):
core/member_host_surface.mojo asks a family for the admission rows only that family's code makes (its X shape words,
its value part, its settings rows, its rows after FIT_XY, its weights, the GPU column's deferred X test read from its
entry, its fitted shape). In the single library these are the direct calls below, by family, to the per-unit modules
core/member_admit_<unit>.mojo (the old branches, moved unchanged); a split build stages
capi/split/front/core/seam_admit.mojo over this file: the same names, each call made through the entry of the unit that
holds the family (SEAM_ADMIT_* / SEAM_X_DEFERRED / SEAM_HOST_SHAPE), so the shared surface compiles no family code.

COST (Care): the surface calls these only for the families whose old branch called family code (its own compare,
unchanged), once per public call or shape read, never per row; here one more compare chain picks the unit."""
# DECIDED (orchestrator, 2026-12-09, audit of lane untangle2-meta item 4; do not reopen without a new reason): the
# admission seams (SEAM_ADMIT_SHAPE / _VALUE / _SETTINGS / _AFTER_XY / _WEIGHTS 62-66, SEAM_HOST_SHAPE 68,
# SEAM_KSVM_FP_SHAPE / _FIT 71-72) stay separate crossings and are NOT folded into the unit's work entry. Folding would
# make the split build refuse a multi-fault input in a different order from the single library (the door interleaves
# these admissions with its own raising stage checks, label encoding and flag merges: core/member_host_door.mojo
# `_fit_steps`, `_apply`), and the cost today is one unit call per admission per public call (or per fitted-shape
# read), never per row, per fold row or per iteration: every call site was read (core/member_host_surface.mojo's
# member_host_admit* / member_host_shape, core/member_host_door.mojo's fit / apply / transform paths and the shape
# readers in member_names*, member_schema_run, member_host_params, archive_member_common, parallel_fn_entry,
# mojolearn_core_capi): none sits in a loop over rows, folds' rows, iterations or trees.
from core.member_abi import MemberMatrix, MemberPlan
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD,
    MEMBER_FAMILY_LINEAR_SVM, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT, MEMBER_FAMILY_KERNEL_SVM,
    MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_FOREST,
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_DART, MEMBER_FAMILY_ISOLATION_FOREST,
    MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS,
    MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_PLS, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP,
    MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE, MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE,
    MEMBER_FAMILY_CNN, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_GRAPH,
)
from glm.member_admit_linear import linear_admit_shape, linear_admit_value, linear_admit_weights
from x_prep.member_admit_prepsel import prepsel_admit_shape, prepsel_admit_value, prepsel_admit_after_xy
from kernel_methods.member_admit_kernel import kernel_admit_shape, kernel_admit_value, kernel_admit_weights
from kernel_methods.kernel_family_admit import kernel_svm_fp_admit_shape, kernel_svm_fp_admit_fit
from xtrees.member_admit_trees import trees_x_deferred, trees_admit_value, trees_admit_after_xy, trees_admit_weights
from cluster.member_admit_cluster import (
    cluster_admit_value, cluster_admit_settings, cluster_admit_after_xy, cluster_admit_weights,
)
from decomposition.member_admit_decomposition import (
    decomposition_admit_shape, decomposition_admit_value, decomposition_admit_settings, decomposition_admit_after_xy,
    decomposition_host_shape,
)
from sequence.member_admit_nnmodels import nnmodels_admit_shape, nnmodels_host_shape
from x_neighbors.member_admit_stats import stats_admit_shape

comptime _NONE = 0
comptime _LINEAR = 1
comptime _PREPSEL = 2
comptime _KERNEL = 3
comptime _TREES = 4
comptime _CLUSTER = 5
comptime _DECOMPOSITION = 6
comptime _NNMODELS = 7
comptime _STATS = 8


@always_inline
def _unit(family: Int) -> Int:
    """The module of `family`'s admission (the unit tools/ops/capi_units.json gives the family)."""
    if (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR
            or family == MEMBER_FAMILY_SGD or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        return _LINEAR
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        return _PREPSEL
    if (family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE
            or family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT):
        return _KERNEL
    if (family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_ISOLATION_FOREST):
        return _TREES
    if (family == MEMBER_FAMILY_HDBSCAN or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_NEIGHBORS
            or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_SPECTRAL):
        return _CLUSTER
    if (family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_XDECOMP
            or family == MEMBER_FAMILY_MANIFOLD or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_TSNE):
        return _DECOMPOSITION
    if (family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN
            or family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ):
        return _NNMODELS
    if family == MEMBER_FAMILY_GRAPH:
        return _STATS
    return _NONE


@always_inline
def seam_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """The family's own X-shape rule; True when it ran (False: the caller's generic empty-X test)."""
    var unit = _unit(family)
    if unit == _LINEAR:
        return linear_admit_shape(family, kind, operation, x, est)
    if unit == _PREPSEL:
        return prepsel_admit_shape(family, kind, operation, x, est)
    if unit == _KERNEL:
        return kernel_admit_shape(family, kind, operation, x, est)
    if unit == _DECOMPOSITION:
        return decomposition_admit_shape(family, kind, operation, x, est)
    if unit == _NNMODELS:
        return nnmodels_admit_shape(family, kind, operation, x, est)
    if unit == _STATS:
        return stats_admit_shape(family, kind, operation, x, est)
    return False


@always_inline
def seam_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                     weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """The family's value part of the admission (`member_host_admit`)."""
    var unit = _unit(family)
    if unit == _LINEAR:
        linear_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == _PREPSEL:
        prepsel_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == _KERNEL:
        kernel_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == _TREES:
        trees_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == _CLUSTER:
        cluster_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == _DECOMPOSITION:
        decomposition_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)


@always_inline
def seam_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                        settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """The family's rows that read a setting of the state (`member_host_admit_settings`)."""
    var unit = _unit(family)
    if unit == _CLUSTER:
        cluster_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)
    elif unit == _DECOMPOSITION:
        decomposition_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)


@always_inline
def seam_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        est: String, settings: List[Float64]) raises:
    """The family's rows after FIT_XY (`member_host_admit_after_xy`)."""
    var unit = _unit(family)
    if unit == _PREPSEL:
        prepsel_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
    elif unit == _TREES:
        trees_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
    elif unit == _CLUSTER:
        cluster_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
    elif unit == _DECOMPOSITION:
        decomposition_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)


@always_inline
def seam_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """The family's sample weights' rows (`member_host_admit_weights`)."""
    var unit = _unit(family)
    if unit == _LINEAR:
        linear_admit_weights(family, kind, weights, rows)
    elif unit == _KERNEL:
        kernel_admit_weights(family, kind, weights, rows)
    elif unit == _TREES:
        trees_admit_weights(family, kind, weights, rows)
    elif unit == _CLUSTER:
        cluster_admit_weights(family, kind, weights, rows)


@always_inline
def seam_ksvm_fp_admit_shape(x: MemberMatrix, est: String) raises:
    """A fingerprint KernelSvm's X shape in the Python door's words (core/kernel_family_admit.mojo
    `kernel_svm_fp_admit_shape`; the door asks only for a state `kernel_svm_fingerprint` names)."""
    kernel_svm_fp_admit_shape(x, est)


@always_inline
def seam_ksvm_fp_admit_fit(plan: MemberPlan, settings: List[Float64], x: MemberMatrix, est: String) raises -> Int:
    """A fingerprint KernelSvm fit's admission (core/kernel_family_admit.mojo `kernel_svm_fp_admit_fit`): the FIT
    flags."""
    return kernel_svm_fp_admit_fit(plan, settings, x, est)


@always_inline
def seam_x_deferred(plan: MemberPlan, operation: Int) raises -> Bool:
    """The GPU column's deferred X test of a trees-unit family, from its entry's capability word."""
    if _unit(plan.family) == _TREES:
        return trees_x_deferred(plan, operation)
    return False


@always_inline
def seam_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    """The family's own fitted-shape reading: the decomposition families' three entries, fam2g's four."""
    var unit = _unit(plan.family)
    if unit == _DECOMPOSITION:
        return decomposition_host_shape(plan, state, kind)
    if unit == _NNMODELS:
        return nnmodels_host_shape(plan, state, kind)
    return List[Int]()
