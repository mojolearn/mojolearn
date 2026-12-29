# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH FAMILY CODE ANSWERS A FAMILY-DISPATCHED SEAM (lane split-wiring, 2026-12-09): the two family maps of the
front's seams that pick their callee by the state's family, kept here so the single form and the split form read ONE
map. Words only: imports core/member_families.mojo and nothing else.

  seam_admit_module(family)   core/seam_admit.mojo: the module whose admission rows the family's old branch called
                              (`<dir>/member_admit_<unit>.mojo`); ADMIT_AT_NONE: the shared surface does the rest
  seam_archive_body(family)   core/seam_archive.mojo: the module whose model file body the family's old branch called
                              (`<dir>/archive_unit_<unit>.mojo`); ARCHIVE_AT_NONE: no model file (refused in the save's
                              words, `archive_no_save`)

THE SINGLE FORM (core/seam_admit.mojo, core/seam_archive.mojo) calls the module the map names, directly. THE SPLIT FORM
(capi/split/front/core/seam_admit.mojo, capi/split/front/core/seam_archive.mojo) asks the unit that holds the family
(core/split_unit_map.mojo `split_unit_of_family`) only when the map names a module, and answers ADMIT_AT_NONE /
ARCHIVE_AT_NONE itself exactly as the single form does (no call, the save's refusal): so a split library calls a unit
for exactly the families whose single library calls family code, and no unit is asked a seam its families' code does
not answer (2026-12-09 smoke of the first split build: the stats, prepsel and meta units were asked SEAM_ARCHIVE_SAVE
for families with no model file, "the stats unit has no seam 60", 182 parts). Each module is the unit's of its
families: tools/ops/check_split_seams.py checks that the root of the unit holding every family a module serves calls
that module's `*_answer` for every seam the module answers.

The map moved here unchanged from the two single forms (`_unit`, `_body`); NaiveBayes / Discriminant (admission) and
Gp (model files) now name the prob unit's modules, the unit that holds them since round 3 (capi/split/unit_prob.mojo).

COST (Care): one compare chain per public call (admission) or per save / load (model files), as the single form's
was; never per row."""
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD,
    MEMBER_FAMILY_LINEAR_SVM, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT, MEMBER_FAMILY_KERNEL_SVM,
    MEMBER_FAMILY_KERNEL_RIDGE, MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_DISCRIMINANT, MEMBER_FAMILY_FOREST,
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_DART, MEMBER_FAMILY_ISOLATION_FOREST,
    MEMBER_FAMILY_HDBSCAN, MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS,
    MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_PLS, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_XDECOMP,
    MEMBER_FAMILY_MANIFOLD, MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_TSNE, MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE,
    MEMBER_FAMILY_CNN, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_GRAPH,
    MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_KERNEL_APPROX, MEMBER_FAMILY_GP, MEMBER_FAMILY_GBDT,
    MEMBER_FAMILY_DENSITY, MEMBER_FAMILY_MIXTURE, MEMBER_FAMILY_HIERARCHY, MEMBER_FAMILY_FORECAST_X,
    MEMBER_FAMILY_NN_LAYER,
)

# ---- core/seam_admit.mojo: the admission module of a family (named for the unit tools/ops/capi_units.json gives it)
comptime ADMIT_AT_NONE = 0
comptime ADMIT_AT_LINEAR = 1  # glm/member_admit_linear.mojo
comptime ADMIT_AT_PREPSEL = 2  # metricsfn/member_admit_prepsel.mojo
comptime ADMIT_AT_KERNEL = 3  # kernel_methods/member_admit_kernel.mojo
comptime ADMIT_AT_TREES = 4  # xtrees/member_admit_trees.mojo
comptime ADMIT_AT_CLUSTER = 5  # cluster/member_admit_cluster.mojo
comptime ADMIT_AT_DECOMPOSITION = 6  # decomposition/member_admit_decomposition.mojo
comptime ADMIT_AT_NNMODELS = 7  # sequence/member_admit_nnmodels.mojo
comptime ADMIT_AT_STATS = 8  # cluster/member_admit_stats.mojo
comptime ADMIT_AT_PROB = 9  # naive_bayes/member_admit_prob.mojo
# lane w1083: ONE MODULE A UNIT. A module two units compile makes an edit of one unit's family rebuild the other
# (tools/ops/check_split_seams.py refuses a word whose families two units hold)
comptime ADMIT_AT_NEIGHBORS = 10  # cluster/member_admit_neighbors.mojo
comptime ADMIT_AT_DENSITY = 11  # hdbscan/member_admit_density.mojo
comptime ADMIT_AT_SPECTRAL = 12  # spectral/member_admit_spectral.mojo


@always_inline
def seam_admit_module(family: Int) -> Int:
    """The module of `family`'s admission (the unit tools/ops/capi_units.json gives the family)."""
    if (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR
            or family == MEMBER_FAMILY_SGD or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        return ADMIT_AT_LINEAR
    if family == MEMBER_FAMILY_PREP or family == MEMBER_FAMILY_SELECT:
        return ADMIT_AT_PREPSEL
    if (family == MEMBER_FAMILY_KERNEL_SVM or family == MEMBER_FAMILY_KERNEL_RIDGE
            or family == MEMBER_FAMILY_KERNEL_APPROX):  # lane w6-core: KernelApprox's ignored y (its unit: kernel)
        return ADMIT_AT_KERNEL
    if family == MEMBER_FAMILY_NAIVE_BAYES or family == MEMBER_FAMILY_DISCRIMINANT:
        return ADMIT_AT_PROB
    if (family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_ISOLATION_FOREST):
        return ADMIT_AT_TREES
    if family == MEMBER_FAMILY_XCLUSTER:
        return ADMIT_AT_CLUSTER
    if family == MEMBER_FAMILY_NEIGHBORS or family == MEMBER_FAMILY_XNEIGHBORS:
        return ADMIT_AT_NEIGHBORS
    if family == MEMBER_FAMILY_HDBSCAN:
        return ADMIT_AT_DENSITY
    if family == MEMBER_FAMILY_SPECTRAL:
        return ADMIT_AT_SPECTRAL
    if (family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_XDECOMP
            or family == MEMBER_FAMILY_MANIFOLD or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_TSNE):
        return ADMIT_AT_DECOMPOSITION
    if (family == MEMBER_FAMILY_MLP or family == MEMBER_FAMILY_SEQUENCE or family == MEMBER_FAMILY_CNN
            or family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ):
        return ADMIT_AT_NNMODELS
    if family == MEMBER_FAMILY_GRAPH:
        return ADMIT_AT_STATS
    return ADMIT_AT_NONE


# ---- core/seam_archive.mojo: the model file body of a family (linear, decomposition, kernel, prob, trees, gbdt, cluster,
# neighbors, density, spectral, nnmodels (ARIMA), series, nnlayer)
comptime ARCHIVE_AT_NONE = 0
comptime ARCHIVE_AT_LINEAR = 1  # glm/archive_unit_linear.mojo
comptime ARCHIVE_AT_DECOMPOSITION = 2  # decomposition/archive_unit_decomposition.mojo
comptime ARCHIVE_AT_KERNEL = 3  # kernel_methods/archive_unit_kernel.mojo
comptime ARCHIVE_AT_TREES = 4  # xtrees/archive_unit_trees.mojo
comptime ARCHIVE_AT_CLUSTER = 5  # cluster/archive_unit_cluster.mojo
comptime ARCHIVE_AT_ARIMA = 6  # tsa/archive_unit_arima.mojo `archive_*_unit_arima`
comptime ARCHIVE_AT_SERIES = 7  # tsa/archive_unit_series.mojo `archive_*_unit_series`
comptime ARCHIVE_AT_NNLAYER = 8  # sequence/archive_unit_nnlayer.mojo
comptime ARCHIVE_AT_PROB = 9  # gaussian_process/archive_unit_prob.mojo
comptime ARCHIVE_AT_NEIGHBORS = 10  # cluster/archive_unit_neighbors.mojo (lane w1083, with the three below)
comptime ARCHIVE_AT_DENSITY = 11  # dbscan/archive_unit_density.mojo
comptime ARCHIVE_AT_SPECTRAL = 12  # spectral/archive_unit_spectral.mojo
comptime ARCHIVE_AT_GBDT = 13  # gbdt/archive_unit_gbdt.mojo


@always_inline
def seam_archive_body(family: Int) -> Int:
    """The model file body of `family` (the unit tools/ops/capi_units.json gives the family)."""
    if (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_CD
            or family == MEMBER_FAMILY_LOGISTIC):
        return ARCHIVE_AT_LINEAR
    if family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_MANIFOLD:
        return ARCHIVE_AT_DECOMPOSITION
    if (family == MEMBER_FAMILY_KERNEL_RIDGE or family == MEMBER_FAMILY_KERNEL_APPROX
            or family == MEMBER_FAMILY_KERNEL_SVM):
        return ARCHIVE_AT_KERNEL
    if family == MEMBER_FAMILY_GP:
        return ARCHIVE_AT_PROB
    if (family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_TREE or family == MEMBER_FAMILY_EXTRA_TREES
            or family == MEMBER_FAMILY_ISOLATION_FOREST):
        return ARCHIVE_AT_TREES
    if family == MEMBER_FAMILY_GBDT:
        return ARCHIVE_AT_GBDT
    if family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_MIXTURE:
        return ARCHIVE_AT_CLUSTER
    if family == MEMBER_FAMILY_DENSITY or family == MEMBER_FAMILY_HDBSCAN or family == MEMBER_FAMILY_HIERARCHY:
        return ARCHIVE_AT_DENSITY
    if family == MEMBER_FAMILY_NEIGHBORS:
        return ARCHIVE_AT_NEIGHBORS
    if family == MEMBER_FAMILY_SPECTRAL:
        return ARCHIVE_AT_SPECTRAL
    if family == MEMBER_FAMILY_FORECAST:
        return ARCHIVE_AT_ARIMA
    if family == MEMBER_FAMILY_FORECAST_X:
        return ARCHIVE_AT_SERIES
    if family == MEMBER_FAMILY_NN_LAYER:
        return ARCHIVE_AT_NNLAYER
    return ARCHIVE_AT_NONE


def archive_no_save(name: String) -> Error:
    """The save's refusal of a class with no model file (the single form's words, kept in one place)."""
    return Error("AttributeError: '" + name + "' object has no attribute 'save'")
