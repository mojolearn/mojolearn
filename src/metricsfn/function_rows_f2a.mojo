# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F2a FN-STATS (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the
statistics functions' typed entry `mojolearn.stats.functions.v1` (x_prep/stats_entry.mojo) and the statistics' later
tables (the fits': metricsfn/function_rows_stats_fit.mojo; the preprocessing functions':
metricsfn/function_rows_prep_fn.mojo). Each is ONE core entry for both columns: its programs run on this library's x_prep
route (x_prep/fn_prog_run.mojo `fn_select_plan`, compiled for this column), and the statistics entry's corrections run on
the column's scorecard operations entry, which the row names by address (slot 6), as the Python door reads it from the
image it selected (`x_prep_scorecard_native_key`: x_prep/host/scorecard_host.mojo on the CPU column, x_prep/scorecard_device.mojo on a
GPU column). The wiring lane adds the two dispatch lines to core/function_route.mojo `_rows_route`
(~/mojolearn-evidence/briefs-20261206/p3-f2a-RESULT.md WIRING LINES). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_prep.stats_entry import (
    stats_fn_entry_v1, STATS_FN_ABI, STATS_FN_OPERATION_COUNT, stats_t_ci_entry_v1, STATS_TCI_ABI,
    STATS_TCI_OPERATION_COUNT,
)
# lane w530-t14: scipy.stats' measures (pearsonr, spearmanr, kendalltau, f_oneway, chi2_contingency, describe, sem, iqr,
# zscore), one core entry for both columns on the same x_prep route as the statistics tests
from x_prep.stats_measures_entry import stats_measures_fn_v1, SM_FN_ABI, SM_FN_OPERATION_COUNT
# lane w731: scipy.stats' k-sample, goodness-of-fit, normality and exact tests, one core entry for both columns on that route
from x_prep.stats_ktests_entry import stats_ktests_fn_v1, SK_FN_ABI, SK_FN_OPERATION_COUNT, SK_FN_TABLE_SLOT
# lane w765: scipy.stats' summary statistics (means, moments, spreads, trims, circular), one core entry for both columns
from x_prep.stats_summary_entry import stats_summary_fn_v1, SU_FN_ABI, SU_FN_OPERATION_COUNT
# lane w765: scipy.stats' location, scale and slope tests, one core entry for both columns
from x_prep.stats_pairs_entry import stats_pairs_fn_v1, SV_FN_ABI, SV_FN_OPERATION_COUNT
# lane w765: scipy.stats' frequency, p-value, entropy and distance functions, one core entry for both columns
from x_prep.stats_shares_entry import stats_shares_fn_v1, SW_FN_ABI, SW_FN_OPERATION_COUNT
# lane w765b: scipy.stats' rank associations and the cross table, one core entry for both columns
from x_prep.stats_ranks_entry import stats_ranks_fn_v1, SR_FN_ABI, SR_FN_OPERATION_COUNT
# lane w765b: scipy.stats' goodness-of-fit tests, one core entry for both columns
from x_prep.stats_goodness_entry import stats_goodness_fn_v1, SG_FN_ABI, SG_FN_OPERATION_COUNT
# lane w765b: scipy.stats' multiple comparisons, one core entry for both columns
from x_prep.stats_multiple_entry import stats_multiple_fn_v1, SQ_FN_ABI, SQ_FN_OPERATION_COUNT
# lane w765b: scipy.stats' binned and empirical statistics, one core entry for both columns
from x_prep.stats_bins_entry import stats_bins_fn_v1, SB_FN_ABI, SB_FN_OPERATION_COUNT
# lane w765b: scipy.stats' distributions of vectors, one core entry for both columns
from x_prep.stats_vectors_entry import stats_vectors_fn_v1, SH_FN_ABI, SH_FN_OPERATION_COUNT
# lane w805: scipy.stats.Covariance, one core entry for both columns
from x_prep.stats_covariance_entry import stats_covariance_fn_v1, CV_FN_ABI, CV_FN_OPERATION_COUNT
# lane w765b: scipy.stats' distributions of matrices, one core entry for both columns
from x_prep.stats_matrices_entry import stats_matrices_fn_v1, SZ_FN_ABI, SZ_FN_OPERATION_COUNT
# lane w765b: scipy.stats.qmc's measures of a sample's spread, one core entry for both columns
from x_prep.stats_space_entry import stats_space_fn_v1, SJ_FN_ABI, SJ_FN_OPERATION_COUNT
# lane w803: scipy.stats' power transforms, probability plots and estimates from order statistics, one core entry for both
from x_prep.stats_transforms_entry import stats_transforms_fn_v1, SY_FN_ABI, SY_FN_OPERATION_COUNT
# lane w810: scipy.stats' sample quantiles and simulated tests, one core entry for both columns
from x_prep.stats_nulls_entry import stats_nulls_fn_v1, SX_FN_ABI, SX_FN_OPERATION_COUNT
# lane w810: scipy.stats' normal_inverse_gamma and random_table, one core entry for both columns
from x_prep.stats_joint_entry import stats_joint_fn_v1, SX2_FN_ABI, SX2_FN_OPERATION_COUNT
# lane w1241: scipy.stats.mstats, one core entry for both columns
from x_prep.stats_masked_entry import stats_masked_fn_v1, MA_FN_ABI, MA_FN_OPERATION_COUNT, MA_FN_TABLE_SLOT
from x_prep.stats_kde_entry import stats_kde_fn_v1, KE_FN_ABI, KE_FN_OPERATION_COUNT, KE_LAW_SLOT
# lane w816: the distribution objects' compute entry of each column (metricsfn/function_rows_dist_law.mojo's own), for the
# quantiles of sobol_indices' variables; core/seam_law_objects.mojo: inlined in the single library, the laws unit's in a split one
from core.seam_law_objects import seam_law_objects_device, seam_law_objects_host
# the scorecard operations (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build)
from x_prep.seam_prep import seam_scorecard_ops_host, seam_scorecard_ops_device

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F2A_ROUTE_TABLES = "mojolearn.stats.functions.v1, mojolearn.stats.t_ci.v1, mojolearn.stats.measures.v1, mojolearn.stats.ktests.v1, mojolearn.stats.summary.v1, mojolearn.stats.pairs.v1, mojolearn.stats.shares.v1, mojolearn.stats.ranks.v1, mojolearn.stats.goodness.v1, mojolearn.stats.multiple.v1, mojolearn.stats.bins.v1, mojolearn.stats.vectors.v1, mojolearn.stats.covariance.v1, mojolearn.stats.matrices.v1, mojolearn.stats.qmc.functions.v1, mojolearn.stats.transforms.v1, mojolearn.stats.nulls.v1, mojolearn.stats.joint.v1, mojolearn.stats.kde.v1, mojolearn.stats.mstats.v1"

#: The corrections entry's address slot of the statistics request (x_prep/stats_entry.mojo THE REQUEST).
comptime _CORRECTIONS_SLOT = 6


def fn_f2a_route_serves(table: String) -> Bool:
    """At most twenty compares per table; no state. (Lane w815, the merge of lanes w805 and w810: both lanes' tables, and
    gaussian_kde's, which had its route below and was not named here.)"""
    return (table == KE_FN_ABI or table == CV_FN_ABI or table == SX2_FN_ABI or table == SX_FN_ABI or table == SY_FN_ABI or table == SJ_FN_ABI or table == SZ_FN_ABI or table == SH_FN_ABI or table == SB_FN_ABI or table == SQ_FN_ABI or table == SG_FN_ABI or table == SR_FN_ABI or table == SW_FN_ABI or table == STATS_FN_ABI or table == STATS_TCI_ABI or table == SM_FN_ABI or table == SK_FN_ABI
            or table == SU_FN_ABI or table == SV_FN_ABI or table == MA_FN_ABI)


def fn_f2a_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == STATS_FN_ABI:
        var route = FunctionRoute(EntryRef(stats_fn_entry_v1, entry_ref_word(m, v, STATS_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_CORRECTIONS_SLOT, seam_scorecard_ops_host())
        else:
            route.companion(_CORRECTIONS_SLOT, seam_scorecard_ops_device())
        return route^
    if table == STATS_TCI_ABI:
        # lane old-python-core r2 F4: TtestResult.confidence_interval over the fields as arrays (host tasks, both
        # columns; no companion)
        return FunctionRoute(EntryRef(stats_t_ci_entry_v1, entry_ref_word(m, v, STATS_TCI_OPERATION_COUNT)))
    if table == SM_FN_ABI:
        # lane w530-t14: the statistics measures (x_prep/stats_measures_entry.mojo); their programs run on this
        # column's x_prep route (fn_select_plan), their p-values on the host; no companion
        return FunctionRoute(EntryRef(stats_measures_fn_v1, entry_ref_word(m, v, SM_FN_OPERATION_COUNT)))
    if table == SK_FN_ABI:
        # lane w731: the programs run on this column's x_prep route; the companion is this column's scorecard operations
        # entry, whose two-sample Kolmogorov-Smirnov operation (ks_2samp's) kstest calls for a second sample
        var route = FunctionRoute(EntryRef(stats_ktests_fn_v1, entry_ref_word(m, v, SK_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(SK_FN_TABLE_SLOT, seam_scorecard_ops_host())
        else:
            route.companion(SK_FN_TABLE_SLOT, seam_scorecard_ops_device())
        return route^
    if table == MA_FN_ABI:
        # lane w1241: the masked arrays' programs run on this column's x_prep route, and the functions of the other tables of this
        # file over the arrays they fill; the companion is ktests' own, for ks_2samp
        var route = FunctionRoute(EntryRef(stats_masked_fn_v1, entry_ref_word(m, v, MA_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(MA_FN_TABLE_SLOT, seam_scorecard_ops_host())
        else:
            route.companion(MA_FN_TABLE_SLOT, seam_scorecard_ops_device())
        return route^
    if table == SU_FN_ABI:
        # lane w765: the summary statistics' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_summary_fn_v1, entry_ref_word(m, v, SU_FN_OPERATION_COUNT)))
    if table == SV_FN_ABI:
        # lane w765: the location, scale and slope tests' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_pairs_fn_v1, entry_ref_word(m, v, SV_FN_OPERATION_COUNT)))
    if table == SW_FN_ABI:
        # lane w765: the frequency, p-value, entropy and distance programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_shares_fn_v1, entry_ref_word(m, v, SW_FN_OPERATION_COUNT)))
    if table == SR_FN_ABI:
        # lane w765b: the rank associations' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_ranks_fn_v1, entry_ref_word(m, v, SR_FN_OPERATION_COUNT)))
    if table == SG_FN_ABI:
        # lane w765b: the goodness-of-fit tests' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_goodness_fn_v1, entry_ref_word(m, v, SG_FN_OPERATION_COUNT)))
    if table == SQ_FN_ABI:
        # lane w765b: the multiple comparisons' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_multiple_fn_v1, entry_ref_word(m, v, SQ_FN_OPERATION_COUNT)))
    if table == SB_FN_ABI:
        # lane w765b: the binned statistics' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_bins_fn_v1, entry_ref_word(m, v, SB_FN_OPERATION_COUNT)))
    if table == SH_FN_ABI:
        # lane w765b: the distributions of vectors' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_vectors_fn_v1, entry_ref_word(m, v, SH_FN_OPERATION_COUNT)))
    if table == CV_FN_ABI:
        # lane w805: the covariances' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_covariance_fn_v1, entry_ref_word(m, v, CV_FN_OPERATION_COUNT)))
    if table == SZ_FN_ABI:
        # lane w765b: the distributions of matrices' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_matrices_fn_v1, entry_ref_word(m, v, SZ_FN_OPERATION_COUNT)))
    if table == SJ_FN_ABI:
        # lane w765b: the measures of spread's programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_space_fn_v1, entry_ref_word(m, v, SJ_FN_OPERATION_COUNT)))
    if table == SY_FN_ABI:
        # lane w803: the transforms' and estimates' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_transforms_fn_v1, entry_ref_word(m, v, SY_FN_OPERATION_COUNT)))
    if table == SX_FN_ABI:
        # lane w810: the quantiles' and simulated tests' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_nulls_fn_v1, entry_ref_word(m, v, SX_FN_OPERATION_COUNT)))
    if table == SX2_FN_ABI:
        # lane w810: the two joint distributions' programs run on this column's x_prep route; no companion
        return FunctionRoute(EntryRef(stats_joint_fn_v1, entry_ref_word(m, v, SX2_FN_OPERATION_COUNT)))
    if table == KE_FN_ABI:
        # lane w810: the kernel densities' and sensitivity indices' programs run on this column's x_prep route; lane w816: the
        # companion is this column's compute entry of the distribution objects (sobol_indices' dists)
        var route = FunctionRoute(EntryRef(stats_kde_fn_v1, entry_ref_word(m, v, KE_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(KE_LAW_SLOT, seam_law_objects_host())
        else:
            route.companion(KE_LAW_SLOT, seam_law_objects_device())
        return route^
    raise Error("RuntimeError: mojolearn core: no F2a function row for table '" + table + "'")
