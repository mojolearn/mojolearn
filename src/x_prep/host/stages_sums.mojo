# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE LATER SUMMARY STATISTICS (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same units in the
same ranges): the op words of x_prep/stats_units_sums.mojo: vectors, matrices, spread, transforms, and the simulated nulls with what
they dispatch. Unit stagesums of a split library compiles this file. No law's table is in it."""
from core.prep_stage_words import FI_BASE, SH_FIRST, SJ_BASE, SN_BASE, SX_PLACE, SY_BASE, SZ_BASE
from x_prep.common import FP, IP, p
from x_prep.host.stage_run import (
    HostStageUnits, W_BISECT, W_D64, W_ELEM, W_FN32, W_FN64, W_LAW, W_QUANTILE, host_stage_put, host_stage_run, host_stage_table_at,
    log2_up,
)
from x_prep.stats_covariance import CV_FORMS, CVU_GRAM, CVU_PRODUCT, CVU_SOLVE, CVU_SQUARE
from x_prep.stats_finish import FI_CHUNK, FI_MARGINS, FI_SHARES, FI_T, FI_T_INTERVAL
from x_prep.stats_fit_bounds import FB_JUDGE, FB_MEAN, FB_MOVE, FB_PLACE, FB_SUM, FB_TAKE
from x_prep.stats_graphcorr import (
    GC_CENTRE, GC_CHECK, GC_CHUNK, GC_COLUMN, GC_DISTANCE, GC_FOLD, GC_MARGIN, GC_NAMED, GC_RANK, GC_ROW, GC_SCALE,
)
from x_prep.stats_kde import (
    KD_BLOCK, KD_BOX, KD_DENSITY, KD_FOLD, KD_INDEX, KD_INDEX_SUM, KD_INVERSE, KD_PAIRS, KD_PLACE, KD_SPREAD, KD_SUM, KD_WEIGHT,
    KD_WHITEN,
)
from x_prep.stats_logrank import LR_SUM
from x_prep.stats_masked import (
    MA_COUNT, MA_CUT, MA_FILL, MA_FOURTHS, MA_HISTOGRAM, MA_HOLE, MA_JARRETT_FIN, MA_LEAVE, MA_LEAVE_FIN, MA_MEDIAN_CI,
    MA_MEDIAN_ERROR, MA_MEDIANS, MA_POSITION, MA_RANK, MA_RUN_TAKE, MA_SEASON, MA_SEASON_ALL, MA_SEASON_COV, MA_SEASON_FIN,
    MA_SEASON_PAIR, MA_SLOPE, MA_SPREAD, MA_TALLY, MA_TIES, MA_TILE, MA_WEIGHT, MA_WORDS, MA_KENDALL, MA_NO_NUMBER, MA_TRIM_ENDS,
)
from x_prep.stats_matrices import (
    SZ_BARTLETT, SZ_ELIMINATE, SZ_MOMENT, SZ_NORMAL_LOG, SZ_NORMALIZE, SZ_PIVOT, SZ_PRODUCT, SZ_PROJECT, SZ_RIGHT_SOLVE,
    SZ_STUDENT_LOG, SZ_WISHART_LOG,
)
from x_prep.stats_nulls import (
    SN_AD, SN_ARRANGE, SN_BELOW, SN_BOUNDED, SN_CELLS, SN_CENTRE, SN_CHUNK, SN_CORR_P, SN_COUNT, SN_CUM, SN_DAVIS, SN_DAVIS_FIN,
    SN_ECDF, SN_FOLD, SN_GIVEN, SN_JARRETT, SN_KDE, SN_LOGRANK, SN_MARGIN, SN_MASKED, SN_MERGE, SN_MGC, SN_NIG, SN_NULL, SN_PVALUE, SN_QUANTILE, SN_RANK, SN_ROW,
    SN_SENSITIVITY, SN_SUM, SN_TABLE_DRAW, SN_TABLE_MASS, SN_TABLE_MEAN, SN_TEST, SN_UNIFORM, SN_VALID, SN_VECTORS,
)
from x_prep.stats_sensitivity import (
    SI_BLOCK, SI_BOOT_INDEX, SI_BOOT_SUM, SI_ERROR, SI_GAPS, SI_ISHIGAMI, SI_LEAVE, SI_LEVELS, SI_SOBOL_G,
)
from x_prep.stats_space import (
    SJ_BLOCK, SJ_CROSS, SJ_FOLD, SJ_LEAST, SJ_LINE, SJ_NEAREST, SJ_RELAX, SJ_ROW, SJ_SCALE, SJ_STRETCH, SJ_TAKE, SJ_TRANSPORT_COST,
    SJ_UPDATE_ROW,
)
from x_prep.stats_summary import SU_BLOCK
from x_prep.stats_transforms import (
    SY_CANDS, SY_CLIP_STEP, SY_CLIP_SUM, SY_CORRELATION, SY_ETEST, SY_EXPECTILE_STEP, SY_EXPECTILE_SUM, SY_LMOMENT, SY_LMOMENT_SUM,
    SY_LOGRANK_SUM, SY_LOGS, SY_MEAN, SY_MEDIANS, SY_MERGE, SY_OBRIEN, SY_ODDS, SY_POISSON, SY_POWER, SY_POWER_FIN, SY_POWER_SUM,
    SY_RANGE, SY_RANGE_SUM, SY_SPREAD_SUM,
)
from x_prep.stats_units_sums import run_sums_unit
from x_prep.stats_vectors import (
    SH_CHECK, SH_COLUMN, SH_COUNT_DRAW, SH_COUNTS, SH_COVARIANCE, SH_CUBE, SH_CUBE_ADD, SH_CUBE_MEAN, SH_CUBE_SINGULAR, SH_ELLIPTIC,
    SH_ELLIPTIC_DRAW, SH_ENTROPY_TERM, SH_FISHER, SH_FISHER_DRAW, SH_FISHER_HEIGHT, SH_FISHER_SUM, SH_FISHER_UNIT, SH_GAMMA_DRAW,
    SH_MASS, SH_MOMENT, SH_NORMAL, SH_OWN, SH_ROOTS, SH_ROWS, SH_SHARE, SH_SQUARE, SH_SQUARE_SINGULAR,
)
from x_prep.stats_vectors_many import (
    VM_CHECK, VM_COUNT_DRAW, VM_ENTROPY, VM_ENTROPY_TERM, VM_MASS, VM_MOMENT,
)


@always_inline
def _block(n: Int) -> Int:
    """The values of one block of n (the families here cut a line into blocks of SU_BLOCK, 1024)."""
    return min(n, SU_BLOCK)


@always_inline
def _vectors_work[OP: Int](q: IP) -> Int:
    """The scalar operations of one unit of x_prep/stats_vectors.mojo (x_prep/host/stage_run.mojo THE WORK), by the lengths of its
    words; its stages of one unit take the last line, on the calling thread whatever it says."""
    comptime if OP == SH_COLUMN:
        return 2 * W_D64 * p(q, 2) + W_FN64
    elif OP == SH_SQUARE:
        return p(q, 3) * (W_D64 * p(q, 3) + W_FN64)
    elif OP == SH_SQUARE_SINGULAR:
        return p(q, 3) * (2 * W_D64 * p(q, 3) + W_FN64)
    elif OP == SH_ELLIPTIC:
        return 2 * W_FN64
    elif OP == SH_ELLIPTIC_DRAW:
        return 2 * W_D64 * p(q, 2) + W_FN64
    elif OP == SH_ROOTS:
        return 16 * W_FN64  # the next primes by trial division, and one root
    elif OP == SH_CUBE or OP == SH_CUBE_SINGULAR:
        # a run's points: n variables each, two normal tails and a quantile, and the products with those before
        return p(q, 9) * p(q, 3) * (3 * W_LAW + W_D64 * p(q, 3))
    elif OP == SH_CUBE_ADD or OP == SH_CUBE_MEAN:
        return 32 * W_D64
    elif OP == SH_CHECK:
        return 2 * W_D64 * p(q, 4)
    elif OP >= SH_MASS and OP < SH_MOMENT:
        return 4 * W_FN64 * p(q, 1)  # a log-gamma and a logarithm a component
    elif OP >= SH_MOMENT and OP < SH_ENTROPY_TERM:
        return 2 * W_D64 * p(q, 1) + W_FN64
    elif OP == SH_ENTROPY_TERM:
        return 4 * W_FN64 * SH_COUNTS
    elif OP == SH_GAMMA_DRAW:
        return W_QUANTILE
    elif OP == SH_COUNT_DRAW:
        return W_QUANTILE * p(q, 1)
    elif OP == SH_SHARE:
        return 2 * W_FN64 * p(q, 1)
    elif OP == SH_OWN:
        return 2 * W_D64 * p(q, 1)
    elif OP == SH_NORMAL:
        return W_LAW  # a uniform's normal quantile; the sample's divisor is a gamma quantile
    elif OP == SH_FISHER_UNIT:
        return 6 * W_D64 * p(q, 1)
    elif OP == SH_FISHER:
        return 2 * W_D64 * p(q, 2) + W_FN64
    elif OP == SH_FISHER_HEIGHT:
        return W_LAW
    elif OP == SH_FISHER_DRAW:
        return 6 * W_D64 * p(q, 1) + 3 * W_FN64
    elif OP == SH_FISHER_SUM:
        return 2 * W_D64 * min(p(q, 1), SH_ROWS)
    elif OP >= SH_COVARIANCE:
        return _covariance_work[OP - SH_COVARIANCE](q)
    else:  # a matrix's element, and the stages of one unit
        return W_FN32


@always_inline
def _covariance_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_covariance.mojo."""
    comptime if KIND < CV_FORMS:
        return W_FN64
    elif KIND == CVU_PRODUCT:
        return 2 * W_D64 * p(q, 4)
    elif KIND == CVU_SOLVE:
        return p(q, 4) * (W_D64 * p(q, 4) + W_FN64)
    elif KIND == CVU_SQUARE or KIND == CVU_GRAM:
        return 2 * W_D64 * p(q, 2)
    else:
        return W_D64


@always_inline
def _matrices_work[OP: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_matrices.mojo."""
    comptime if OP == SZ_NORMAL_LOG:
        # the m x n matrix solved against both factors
        return p(q, 2) * p(q, 3) * (W_D64 * (p(q, 2) + p(q, 3)) + 2 * W_FN64)
    elif OP == SZ_STUDENT_LOG:
        return p(q, 2) * p(q, 3) * (3 * W_D64 * (p(q, 2) + p(q, 3)) + 2 * W_FN64)
    elif OP == SZ_WISHART_LOG:
        return p(q, 2) * p(q, 2) * (2 * W_D64 * p(q, 2) + W_FN64)
    elif OP == SZ_PRODUCT:
        return 2 * W_D64 * (1 + p(q, 8))
    elif OP == SZ_BARTLETT:
        return W_LAW
    elif OP == SZ_RIGHT_SOLVE:
        return p(q, 2) * (W_D64 * p(q, 2) + W_FN64)
    elif OP == SZ_NORMALIZE:
        return p(q, 2) * p(q, 3) * (2 * W_D64 + W_FN64)
    elif OP == SZ_PROJECT:
        return 8 * W_D64 * p(q, 2) * p(q, 3)
    elif OP == SZ_PIVOT or OP == SZ_ELIMINATE:
        return 2 * W_D64 * p(q, 1) + W_FN64
    elif OP == SZ_MOMENT:
        return W_FN64
    else:
        return W_D64


@always_inline
def _space_work[OP: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_space.mojo."""
    comptime if OP >= SJ_ROW and OP < SJ_FOLD:
        return 2 * W_D64 * p(q, 1) * p(q, 2)  # half the points, d coordinates each, four operations a coordinate
    elif OP >= SJ_NEAREST and OP < SJ_LEAST:
        return 2 * W_D64 * p(q, 1) * p(q, 2)
    elif OP == SJ_FOLD:
        return W_D64 * SJ_BLOCK * p(q, 2)
    elif OP == SJ_LEAST:
        return W_D64 * min(p(q, 1), SJ_BLOCK)
    elif OP >= SJ_RELAX and OP < SJ_TAKE:
        return min(p(q, 1), SJ_BLOCK) * (3 * W_D64 * p(q, 2) + W_FN64)
    elif OP == SJ_UPDATE_ROW:
        return 4 * W_D64 * p(q, 1)
    elif OP == SJ_TRANSPORT_COST:
        return 3 * W_D64 * p(q, 4) + W_FN64
    elif OP == SJ_LINE:
        return p(q, 1) * (4 * W_D64 + W_FN64)
    elif OP == SJ_CROSS:
        return 3 * W_D64 * min(p(q, 1), p(q, 5))
    elif OP == SJ_SCALE or OP == SJ_STRETCH:
        return W_FN64
    else:
        return W_ELEM


@always_inline
def _transforms_work[OP: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_transforms.mojo; its steps are stages of one or two units."""
    comptime if OP == SY_MERGE:
        return 2 * W_ELEM + 4 * log2_up(p(q, 2))
    elif OP == SY_MEDIANS or OP == SY_POWER or OP == SY_OBRIEN:
        return 3 * W_FN64
    elif OP >= SY_RANGE_SUM and OP < SY_RANGE:
        return 2 * W_D64 * _block(p(q, 1))
    elif OP == SY_RANGE:
        return 4 * W_D64 * p(q, 1)
    elif OP == SY_LOGS or OP == SY_MEAN:
        return W_FN64
    elif OP == SY_POWER_SUM:
        return 2 * W_FN64 * _block(p(q, 1))
    elif OP == SY_POWER_FIN or OP == SY_CORRELATION:
        return 4 * W_D64 * p(q, 1) + 3 * W_FN64
    elif OP == SY_LMOMENT_SUM:
        return 3 * W_D64 * _block(p(q, 1)) * (1 + p(q, 3))
    elif OP == SY_LMOMENT:
        return W_D64 * p(q, 1) * p(q, 2) + W_FN64
    elif OP == SY_SPREAD_SUM:
        return 3 * W_D64 * _block(p(q, 1))
    elif OP == SY_CLIP_SUM:
        return 5 * W_D64 * _block(p(q, 1))
    elif OP == SY_EXPECTILE_SUM:
        return 5 * W_D64 * _block(p(q, 2))
    elif OP == SY_EXPECTILE_STEP or OP == SY_CLIP_STEP:
        return 4 * W_D64 * p(q, 1) + 2 * W_FN64
    elif OP == SY_ODDS:
        return W_QUANTILE
    elif OP == SY_POISSON:
        return W_LAW
    elif OP == SY_ETEST:
        return p(q, 3) * (3 * W_FN64 + W_BISECT)
    elif OP == SY_LOGRANK_SUM:
        return _block(p(q, 1) + p(q, 3)) * (W_FN64 + 4 * W_BISECT)
    elif OP == SY_CANDS:
        return W_FN64
    else:  # keys, flags, kept values, states
        return 2 * W_ELEM


@always_inline
def _graph_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_graphcorr.mojo: a unit a column of an n x n matrix, or a replicate's map."""
    comptime if KIND == GC_CHECK:
        return W_ELEM * min(p(q, 1), GC_CHUNK)
    elif KIND == GC_DISTANCE or KIND == GC_NAMED:
        return 3 * W_D64 * p(q, 2) + W_FN64
    elif KIND == GC_RANK:
        return 2 * W_D64 * p(q, 2)
    elif KIND == GC_CENTRE:
        return 2 * W_D64 * p(q, 1)
    elif KIND == GC_MARGIN or KIND == GC_FOLD:
        return 3 * W_D64 * p(q, 2)
    elif KIND == GC_ROW:
        return 3 * W_D64 * p(q, 6)
    elif KIND == GC_COLUMN:
        return 2 * W_FN64 * p(q, 4)
    elif KIND == GC_SCALE:
        return 2 * W_D64 * p(q, 1) * p(q, 1)
    else:
        return 2 * W_ELEM


@always_inline
def _density_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_kde.mojo."""
    comptime if KIND == KD_SUM:
        return 3 * W_D64 * min(p(q, 4), KD_BLOCK)
    elif KIND == KD_FOLD:
        return W_D64 * p(q, 1)
    elif KIND == KD_INVERSE:
        return p(q, 1) * (2 * W_D64 * p(q, 1) + 2 * W_FN64)
    elif KIND == KD_WHITEN:
        return p(q, 2) * (W_D64 * p(q, 2) + W_FN64)
    elif KIND == KD_PAIRS:
        return min(p(q, 3), KD_BLOCK) * (3 * W_D64 * p(q, 4) + W_FN64)
    elif KIND == KD_DENSITY:
        return W_D64 * p(q, 1) + 2 * W_FN64
    elif KIND == KD_BOX:
        return W_LAW * min(p(q, 2), KD_BLOCK)
    elif KIND == KD_INDEX_SUM:
        return 4 * W_D64 * min(p(q, 5), KD_BLOCK)
    elif KIND == KD_PLACE or KIND == KD_INDEX:
        return 2 * W_FN64
    elif KIND == KD_WEIGHT or KIND == KD_SPREAD:
        return W_FN64
    else:
        return 2 * W_ELEM


@always_inline
def _sensitivity_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_sensitivity.mojo."""
    comptime if KIND == SI_BOOT_SUM:
        return 5 * W_D64 * min(p(q, 6), SI_BLOCK)
    elif KIND == SI_SOBOL_G:
        return W_FN64 * p(q, 3)
    elif KIND == SI_ISHIGAMI:
        return 3 * W_FN64
    elif KIND == SI_LEVELS:
        return W_LAW
    elif KIND == SI_BOOT_INDEX or KIND == SI_LEAVE or KIND == SI_ERROR or KIND == SI_GAPS:
        return W_FN64
    else:
        return W_ELEM


@always_inline
def _bounded_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_fit_bounds.mojo: a member's trial, row or judgement over the parameters of a law (at
    most a handful), one chunk of a population's folds."""
    comptime if KIND == FB_MOVE:
        return W_ELEM
    elif KIND == FB_PLACE or KIND == FB_MEAN or KIND == FB_JUDGE:
        return W_FN64  # (the last two: one unit)
    elif KIND == FB_TAKE:
        return 4 * W_D64 * p(q, 4) + 4 * W_FN64
    elif KIND == FB_SUM:
        return 4 * W_D64 * p(q, 1) + W_FN64
    else:  # FB_TRIAL, FB_ROW, FB_FOLD, FB_SPREAD
        return 16 * W_FN64


@always_inline
def _vector_sets_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_vectors_many.mojo."""
    comptime if KIND == VM_CHECK:
        return 2 * W_D64 * p(q, 1)
    elif KIND >= VM_MASS and KIND < VM_MOMENT:
        return 4 * W_FN64 * p(q, 1)
    elif KIND >= VM_MOMENT and KIND < VM_ENTROPY_TERM:
        return 2 * W_D64 * p(q, 1) + W_FN64
    elif KIND == VM_ENTROPY_TERM:
        return 4 * W_FN64 * SH_COUNTS
    elif KIND == VM_COUNT_DRAW:
        return W_QUANTILE * p(q, 1)
    elif KIND == VM_ENTROPY:
        return W_D64 * p(q, 1) + W_FN64
    else:
        return W_ELEM


@always_inline
def _masked_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_masked.mojo."""
    comptime if KIND == MA_TALLY:
        return 2 * W_ELEM * _block(p(q, 3))
    elif KIND == MA_COUNT or KIND == MA_RANK or KIND == MA_TIES or KIND == MA_CUT or KIND == MA_RUN_TAKE:
        return W_FN64 + 2 * W_BISECT
    elif KIND == MA_SPREAD or KIND == MA_POSITION or KIND == MA_SLOPE or KIND == MA_FOURTHS or KIND == MA_MEDIAN_ERROR:
        return 3 * W_FN64
    elif KIND == MA_MEDIANS or KIND == MA_LEAVE or KIND == MA_SEASON_FIN or KIND == MA_SEASON_ALL or KIND == MA_TRIM_ENDS:
        return W_LAW
    elif KIND == MA_KENDALL:
        return W_LAW + 2 * W_D64 * p(q, 4) * p(q, 7)  # (as SM_KT_FIN's: the exact null's counts for each of the values)
    elif KIND == MA_MEDIAN_CI:
        return W_LAW * (7 + log2_up(p(q, 1)))
    elif KIND == MA_HISTOGRAM:
        return 4 * W_FN64 + 2 * W_BISECT
    elif KIND == MA_JARRETT_FIN:
        return 2 * W_D64 * p(q, 2) + W_FN64
    elif KIND == MA_LEAVE_FIN or KIND == MA_SEASON_COV:
        return 2 * W_FN64
    elif KIND == MA_SEASON:
        return 2 * W_D64 * p(q, 2)
    elif KIND == MA_SEASON_PAIR:
        return 4 * W_D64 * p(q, 3)
    elif KIND == MA_FILL or KIND == MA_WORDS or KIND == MA_HOLE or KIND == MA_TILE or KIND == MA_WEIGHT or KIND == MA_NO_NUMBER:
        return W_ELEM
    else:  # a sum, a product or a comparison of binary64 words a value
        return 3 * W_D64


@always_inline
def _finish_work[KIND: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_finish.mojo."""
    comptime if KIND == FI_SHARES:
        return W_D64 * min(p(q, 1), FI_CHUNK)
    elif KIND == FI_T_INTERVAL:
        return 2 * W_QUANTILE
    elif KIND == FI_T:
        return W_LAW
    elif KIND == FI_MARGINS:
        return W_D64 * max(p(q, 1), p(q, 2))
    else:
        return W_FN64


@always_inline
def _nulls_work[OP: Int](q: IP) -> Int:
    """`_vectors_work`'s twin for x_prep/stats_nulls.mojo, its own kinds and the five families behind them."""
    comptime if OP == SN_MERGE:
        return 2 * W_ELEM + 4 * log2_up(p(q, 3))
    elif OP == SN_RANK or OP == SN_CENTRE or OP == SN_UNIFORM or OP == SN_TABLE_MEAN or OP == SN_VALID:
        return W_FN64
    elif OP == SN_CELLS or OP == SN_MARGIN:
        return W_BISECT
    elif OP == SN_ARRANGE:
        return 4 * W_D64 * p(q, 1)  # a keyed draw a place, and its exchange
    elif OP == SN_SUM:
        return 2 * W_D64 * _block(p(q, 1))
    elif OP == SN_FOLD or OP == SN_DAVIS_FIN:
        return W_D64 * p(q, 1) + W_FN64
    elif OP == SN_CORR_P:
        return W_LAW
    elif OP == SN_COUNT:
        return 2 * W_ELEM * min(p(q, 1), SN_CHUNK)
    elif OP == SN_PVALUE:
        return W_ELEM * p(q, 1) + W_FN64
    elif OP == SN_CUM:
        return W_D64 * (p(q, 1) // SU_BLOCK + _block(p(q, 1)))
    elif OP == SN_QUANTILE or OP == SN_ECDF or OP == SN_GIVEN:
        return 2 * W_FN64
    elif OP == SN_DAVIS:
        return W_LAW * _block(p(q, 1))  # the beta law's mass beside each value
    elif OP == SN_BELOW:
        return W_D64 * p(q, 1)
    elif OP >= SN_NULL and OP < SN_ROW:
        return 5 * W_D64 * p(q, 2) + W_FN64 * (1 + max(p(q, 8), 0))
    elif OP >= SN_ROW and OP < SN_TEST:
        return 5 * W_D64 * (p(q, 1) + max(p(q, 3), 0)) + 2 * W_FN64  # (and the second sample's values, where there is one)
    elif OP >= SN_TEST and OP < SN_AD:
        return 5 * W_D64 * (p(q, 1) + max(p(q, 3), 0)) + W_LAW
    elif OP >= SN_AD and OP < SN_NIG:
        return 2 * W_LAW * p(q, 1)  # the family's fit by some ten passes, then two logarithms of a tail a value
    elif OP == SN_NIG:
        return W_LAW
    elif OP == SN_TABLE_MASS:
        return 4 * W_FN64 * p(q, 3) * p(q, 4)
    elif OP == SN_TABLE_DRAW:
        if p(q, 0) == -1:
            return W_QUANTILE * p(q, 4) * p(q, 5)
        return 2 * W_ELEM * p(q, 3) + W_ELEM * p(q, 4) * p(q, 5)
    elif OP >= SN_MGC and OP < SN_KDE:
        return _graph_work[OP - SN_MGC](q)
    elif OP >= SN_KDE and OP < SN_BOUNDED:
        return _density_work[OP - SN_KDE](q)
    elif OP >= SN_BOUNDED and OP < SN_SENSITIVITY:
        return _bounded_work[OP - SN_BOUNDED](q)
    elif OP >= SN_SENSITIVITY and OP < SN_LOGRANK:
        return _sensitivity_work[OP - SN_SENSITIVITY](q)
    elif OP >= SN_LOGRANK and OP < SN_VECTORS:
        comptime if OP - SN_LOGRANK == LR_SUM:
            return _block(p(q, 1) + p(q, 3)) * (W_FN64 + 4 * W_BISECT)
        else:
            return W_D64
    elif OP >= SN_VECTORS and OP < SN_MASKED:
        return _vector_sets_work[OP - SN_VECTORS](q)
    elif OP >= SN_MASKED and OP < SN_JARRETT:
        return _masked_work[OP - SN_MASKED](q)
    elif OP == SN_JARRETT:
        return W_LAW * _block(p(q, 1))
    elif OP >= FI_BASE:
        return _finish_work[OP - FI_BASE](q)
    else:  # a word pair moved, tested, placed or scaled; and the table's constant, one unit
        return W_ELEM


struct _SumUnits[OP: Int](HostStageUnits):
    """Op word OP's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        run_sums_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        comptime if Self.OP < SZ_BASE:
            return _vectors_work[Self.OP](q)
        elif Self.OP < SJ_BASE:
            return _matrices_work[Self.OP](q)
        elif Self.OP < SY_BASE:
            return _space_work[Self.OP](q)
        elif Self.OP < SN_BASE:
            return _transforms_work[Self.OP](q)
        else:
            return _nulls_work[Self.OP](q)


def sums_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_SumUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def sums_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of these families into its place of the `words` Int64 words at `table` (unit stagesums, once
    per process: core/split_host_stages.mojo)."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(SH_FIRST, SX_PLACE):
        host_stage_put(at, op, sums_host_stage[op])
