# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The public words of the spatial statistics (lane spatial-2, 2026-11-29): the mode, alternative, correction,
window and refusal codes and the result layouts that the RUN (neighbors/spatial_stats_run.mojo), the door
(bindings/neighbors_spatial_native_door.mojo) and the native check share with the image's modules
(x_neighbors/spatial_autocorr.mojo, spatial_ripley.mojo, spatial_nhood.mojo). Constants and one rule over them, no import:
the door's binary compiles none of the statistics' code."""

# ------------------------------------------------------------------ spatial_autocorr
comptime SA_MORAN = 0
comptime SA_GEARY = 1

#: `alternative` words: Squidpy's rule (-1), then resample/checks/intervals.mojo's ALT_* (0 two-sided, 1 less,
#: 2 greater).
comptime SA_ALT_SQUIDPY = -1
comptime SA_ALT_TWO_SIDED = 0
comptime SA_ALT_LESS = 1
comptime SA_ALT_GREATER = 2

comptime SA_CORR_NONE = -1
comptime SA_CORR_BH = 0
comptime SA_CORR_BONFERRONI = 1

#: the result columns, column-major (`col * m + feature`), the order the door publishes them in
comptime SA_R_STAT = 0
comptime SA_R_PNORM = 1
comptime SA_R_VNORM = 2
comptime SA_R_PRAND = 3
comptime SA_R_VRAND = 4
comptime SA_R_PZSIM = 5
comptime SA_R_PSIM = 6
comptime SA_R_VSIM = 7
comptime SA_R_ADJ = 8       # the four adjusted columns: pnorm, prand, pzsim, psim
comptime SA_R_COLS = 12

#: info words: [0] the first row whose columns are not strictly ascending or out of range (n: none), [1] the
#: first row whose indptr span is not within [0, nnz] or decreasing (n: none), [2] the first feature whose column
#: is outside [0, mf) (m: none)
comptime SA_INFO_WORDS = 3

# ------------------------------------------------------------------ ripley
comptime RP_MODE_F = 0
comptime RP_MODE_G = 1
comptime RP_MODE_L = 2
comptime RP_MODE_K = 3

comptime RP_CORR_SQUIDPY = -1
comptime RP_CORR_NONE = 0
comptime RP_CORR_BORDER = 1
comptime RP_CORR_ISOTROPIC = 2
comptime RP_CORR_TRANSLATION = 3
#: the distance body's codes of 'sqeuclidean', 'cityblock' and 'chebyshev' (neighbors/impl/distance/detail/distance_cells.mojo
#: PD_*; x_neighbors/spatial_ripley.mojo `_rm_codes_checked` holds them to it): the metrics that are a function of the two
#: points' difference and whose balls are bounded
comptime RP_NORM_FIRST = 1
comptime RP_NORM_LAST = 3


def ripley_correction_serves(metric: Int, corr: Int) -> Bool:
    """Whether edge correction `corr` is defined under the distance code `metric` (0 the euclidean one): 'none', every pair
    weighing 1, under any; 'border' and 'translation' under RP_NORM_FIRST .. RP_NORM_LAST too (the reduced sample needs the
    ball about a point to stay in the window; the translation weight is the share of the window that a difference keeps);
    'isotropic', the arc of the euclidean circle, under the euclidean distance only."""
    if metric == 0 or corr == RP_CORR_SQUIDPY or corr == RP_CORR_NONE:
        return True
    return corr != RP_CORR_ISOTROPIC and metric >= RP_NORM_FIRST and metric <= RP_NORM_LAST


comptime RP_WINDOW_HULL = 0
comptime RP_WINDOW_BBOX = 1
comptime RP_WINDOW_GIVEN = 2

#: info words: [0] the refusal code, [1] its value
comptime RP_INFO_WORDS = 2
comptime RP_REFUSE_NONE = 0
comptime RP_REFUSE_AREA = 1        # the window has no area (fewer than three points off one line)
comptime RP_REFUSE_NEIGH = 2       # a cluster holds fewer points than n_neigh (value: the cluster)
comptime RP_REFUSE_ISO = 3         # isotropic radii beyond half the window's shorter side
comptime RP_REFUSE_SUPPORT = 4     # a given support value negative, not finite or below the one before

#: META words (float32): the window's area, the intensity's area, max_dist, the window rectangle
comptime M_AREA_W = 0
comptime M_AREA = 1
comptime M_MAXD = 2
comptime M_X0 = 3
comptime M_X1 = 4
comptime M_Y0 = 5
comptime M_Y1 = 6
comptime M_WORDS = 8

# ------------------------------------------------------------------ nhood_enrichment
comptime NH_INFO_WORDS = 2
"""info words: [0] the first row whose indptr span is outside [0, nnz] or decreasing (n: none), [1] the first
row with a column outside [0, n) (n: none)."""
