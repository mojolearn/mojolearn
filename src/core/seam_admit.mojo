# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARED HOST SURFACE'S CALLS INTO THE FAMILIES' ADMISSION (lane split-seams-b, 2026-12-08):
core/member_host_surface.mojo asks a family for the admission rows only that family's code makes (its X shape words,
its value part, its settings rows, its rows after FIT_XY, its weights, the GPU column's deferred X test read from its
entry, its fitted shape). In the single library these are the direct calls below, by family, to the per-unit modules
core/member_admit_<unit>.mojo (the old branches, moved unchanged); a split build stages
capi/split/front/core/seam_admit.mojo over this file: the same names, each call made through the entry of the unit that
holds the family (SEAM_ADMIT_* / SEAM_X_DEFERRED / SEAM_HOST_SHAPE), so the shared surface compiles no family code.

The family -> module map is core/seam_family_map.mojo `seam_admit_module` (lane split-wiring, 2026-12-09: moved there
unchanged so the split form reads the same map; NaiveBayes / Discriminant now name the prob unit's module,
naive_bayes/member_admit_prob.mojo, the unit that holds them since round 3).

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
from core.abi.abi_core import MemberMatrix, MemberPlan
from core.seam_family_map import (
    seam_admit_module, ADMIT_AT_LINEAR, ADMIT_AT_PREPSEL, ADMIT_AT_KERNEL, ADMIT_AT_TREES, ADMIT_AT_CLUSTER,
    ADMIT_AT_DECOMPOSITION, ADMIT_AT_NNMODELS, ADMIT_AT_STATS, ADMIT_AT_PROB, ADMIT_AT_NEIGHBORS, ADMIT_AT_DENSITY,
    ADMIT_AT_SPECTRAL,
)
from glm.member_admit_linear import linear_admit_shape, linear_admit_value, linear_admit_weights
from metricsfn.member_admit_prepsel import prepsel_admit_shape, prepsel_admit_value, prepsel_admit_after_xy
from kernel_methods.member_admit_kernel import kernel_admit_value, kernel_admit_weights
from kernel_methods.kernel_family_admit import kernel_svm_fp_admit_shape, kernel_svm_fp_admit_fit
from naive_bayes.member_admit_prob import prob_admit_shape, prob_admit_value, prob_admit_weights
from xtrees.member_admit_trees import trees_x_deferred, trees_admit_value, trees_admit_after_xy, trees_admit_weights
from cluster.member_admit_cluster import cluster_admit_value
from cluster.member_admit_neighbors import neighbors_admit_value, neighbors_admit_settings, neighbors_admit_weights
from hdbscan.member_admit_density import density_admit_value, density_admit_after_xy
from spectral.member_admit_spectral import spectral_admit_settings
from decomposition.member_admit_decomposition import (
    decomposition_admit_shape, decomposition_admit_value, decomposition_admit_settings, decomposition_admit_after_xy,
    decomposition_host_shape,
)
from sequence.member_admit_nnmodels import nnmodels_admit_shape, nnmodels_host_shape
from cluster.member_admit_stats import stats_admit_shape


@always_inline
def seam_admit_shape(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String) raises -> Bool:
    """The family's own X-shape rule; True when it ran (False: the caller's generic empty-X test)."""
    var unit = seam_admit_module(family)
    if unit == ADMIT_AT_LINEAR:
        return linear_admit_shape(family, kind, operation, x, est)
    if unit == ADMIT_AT_PREPSEL:
        return prepsel_admit_shape(family, kind, operation, x, est)
    if unit == ADMIT_AT_PROB:
        return prob_admit_shape(family, kind, operation, x, est)
    if unit == ADMIT_AT_DECOMPOSITION:
        return decomposition_admit_shape(family, kind, operation, x, est)
    if unit == ADMIT_AT_NNMODELS:
        return nnmodels_admit_shape(family, kind, operation, x, est)
    if unit == ADMIT_AT_STATS:
        return stats_admit_shape(family, kind, operation, x, est)
    return False


@always_inline
def seam_admit_value(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                     weights: MemberMatrix, classes: Int, est: String, x_deferred: Bool) raises:
    """The family's value part of the admission (`member_host_admit`)."""
    var unit = seam_admit_module(family)
    if unit == ADMIT_AT_LINEAR:
        linear_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_PREPSEL:
        prepsel_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_KERNEL:
        kernel_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_PROB:
        prob_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_TREES:
        trees_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_CLUSTER:
        cluster_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_NEIGHBORS:
        neighbors_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_DENSITY:
        density_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)
    elif unit == ADMIT_AT_DECOMPOSITION:
        decomposition_admit_value(family, kind, kind_mask, operation, x, y, weights, classes, est, x_deferred)


@always_inline
def seam_admit_settings(family: Int, kind: Int, operation: Int, x: MemberMatrix, est: String,
                        settings: List[Float64], precomputed: Bool, mode: Int, fitted_n: Int) raises:
    """The family's rows that read a setting of the state (`member_host_admit_settings`)."""
    var unit = seam_admit_module(family)
    if unit == ADMIT_AT_NEIGHBORS:
        neighbors_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)
    elif unit == ADMIT_AT_SPECTRAL:
        spectral_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)
    elif unit == ADMIT_AT_DECOMPOSITION:
        decomposition_admit_settings(family, kind, operation, x, est, settings, precomputed, mode, fitted_n)


@always_inline
def seam_admit_after_xy(family: Int, kind: Int, kind_mask: Int, operation: Int, x: MemberMatrix, y: MemberMatrix,
                        est: String, settings: List[Float64]) raises:
    """The family's rows after FIT_XY (`member_host_admit_after_xy`)."""
    var unit = seam_admit_module(family)
    if unit == ADMIT_AT_PREPSEL:
        prepsel_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
    elif unit == ADMIT_AT_TREES:
        trees_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
    elif unit == ADMIT_AT_DENSITY:
        density_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)
    elif unit == ADMIT_AT_DECOMPOSITION:
        decomposition_admit_after_xy(family, kind, kind_mask, operation, x, y, est, settings)


@always_inline
def seam_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """The family's sample weights' rows (`member_host_admit_weights`)."""
    var unit = seam_admit_module(family)
    if unit == ADMIT_AT_LINEAR:
        linear_admit_weights(family, kind, weights, rows)
    elif unit == ADMIT_AT_KERNEL:
        kernel_admit_weights(family, kind, weights, rows)
    elif unit == ADMIT_AT_PROB:
        prob_admit_weights(family, kind, weights, rows)
    elif unit == ADMIT_AT_TREES:
        trees_admit_weights(family, kind, weights, rows)
    elif unit == ADMIT_AT_NEIGHBORS:
        neighbors_admit_weights(family, kind, weights, rows)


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
    if seam_admit_module(plan.family) == ADMIT_AT_TREES:
        return trees_x_deferred(plan, operation)
    return False


@always_inline
def seam_host_shape(plan: MemberPlan, state: Int, kind: Int) raises -> List[Int]:
    """The family's own fitted-shape reading: the decomposition families' three entries, fam2g's four."""
    var unit = seam_admit_module(plan.family)
    if unit == ADMIT_AT_DECOMPOSITION:
        return decomposition_host_shape(plan, state, kind)
    if unit == ADMIT_AT_NNMODELS:
        return nnmodels_host_shape(plan, state, kind)
    return List[Int]()
