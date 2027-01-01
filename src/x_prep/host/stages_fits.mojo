# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE FITS AND OF THE FIRST SUMMARY STATISTICS (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same
units in the same ranges): the op words of x_prep/stats_units_fits.mojo. Unit stagefits of a split library compiles this file. No
law's table is in it."""
from core.prep_stage_words import SB_BASE, SE_BASE, SF_BASE, SG_BASE, SH_FIRST, SQ_BASE, SR_BASE, SU_BASE, SV_BASE, SW_BASE
from x_prep.common import FP, IP, ldi, p
from x_prep.host.stage_run import (
    HostStageUnits, W_BISECT, W_D64, W_ELEM, W_FN64, W_LAW, W_QUANTILE, chunks_search_work, host_stage_put, host_stage_run,
    host_stage_table_at, log2_up,
)
from x_prep.sc_prep import sp_rank_chunk_len, sp_rank_chunks
from x_prep.stats_bins import (
    SB_CELL, SB_CELL_SUM, SB_CODE, SB_DIGIT, SB_ECDF, SB_EDGES, SB_EVALUATE, SB_FREQ, SB_FREQ_FIN, SB_HAZARD, SB_REACH, SB_ROUND,
    SB_RUN_SQUARE, SB_RUN_SUM, SB_SCORE, SB_STEP, SB_WIDTH,
)
from x_prep.stats_fit import SF_CAUCHY, SF_EDGE, SF_FOLD, SF_GUMBEL, SF_INVERSE, SF_LINEAR, SF_LOGISTIC, SF_MAP, SFM_COUNT
from x_prep.stats_goodness import (
    SG_AK_FIN, SG_AK_G, SG_AK_HARM, SG_AK_SUM, SG_CVM2_FIN, SG_CVM2_SUM, SG_CVM_FIN, SG_ES_CROSS, SG_ES_FIN, SG_ES_FOLD,
    SG_ES_MEAN, SG_FIT, SG_FIT_FIN, SG_LINE_ROW, SG_LINE_STAT, SG_LINE_STEP, SG_MEDIAN, SG_PATH_TAIL,
)
from x_prep.stats_multiple import SQ_AGAINST, SQ_NODE, SQ_NODES, SQ_PAIRS, SQ_STEP, SQ_TAIL
from x_prep.stats_pairs import (
    SV_ANSARI, SV_ANSARI_EXACT, SV_ANSARI_SUM, SV_BRUNNER, SV_LINREGRESS, SV_MOOD, SV_MOOD_SUM, SV_PAIR_CROSS, SV_PAIR_MEAN,
    SV_PAIR_SUM, SV_PLACEMENTS, SV_POINTBISERIAL, SV_QUANTILE, SV_SIDES, SV_T_STATS, SV_TABLE, SV_THEIL, SV_TIE_SUM,
)
from x_prep.stats_ranks import (
    SR_CELL, SR_CODE, SR_COLUMN_RUN, SR_CONVOLVE, SR_HEAD, SR_LEVEL, SR_MARGIN, SR_MERGE, SR_MERGE_START, SR_NUMBER, SR_PAGE_SUM,
    SR_PAGE_TAIL, SR_PERM_STEP, SR_QUANTILE_CI, SR_ROW_RUN, SR_SCAN, SR_SCAN_SUM, SR_SOMERS_ROW, SR_TAU_FIN, SR_TAU_SUMS,
    SR_TAU_TAIL, SR_XI_FIN, SR_XI_PLACE, SR_XI_RUN, SR_XI_SPREAD, SR_XI_SUM,
)
from x_prep.stats_shares import (
    SW_CUM, SW_CUM_SUM, SW_DISTANCE, SW_FORM, SW_GAPS, SW_GAPS_SQUARED, SW_PERCENTILE, SW_SPACING, SW_SPACING_FIN, SW_SUM, SW_TERM,
    SW_TOTAL,
)
from x_prep.stats_summary import (
    SU_BLOCK, SU_DIR_FIN, SU_DIR_NORM, SU_DIR_SUM, SU_FORM, SU_LOGSCORE, SU_MODE, SU_RUNS, SU_SCORE, SU_TRIM_TAKE,
)
from x_prep.stats_units_fits import run_fits_unit


@always_inline
def _block(n: Int) -> Int:
    """The values of one block of n (every family here cuts a line into blocks of SU_BLOCK)."""
    return min(n, SU_BLOCK)


@always_inline
def _search(n: Int) -> Int:
    """A value searched for in a line of n sorted chunk by chunk (x_prep/sc_prep.mojo)."""
    return chunks_search_work(sp_rank_chunks(n), sp_rank_chunk_len(n))


@always_inline
def _summary_work[OP: Int](q: IP) -> Int:
    """The scalar operations of one unit of x_prep/stats_summary.mojo (x_prep/host/stage_run.mojo THE WORK), by the lengths of its
    words."""
    comptime if OP < SU_FORM:
        return W_FN64 * _block(p(q, 1))  # a term of each value: a power, a logarithm or a product, summed with its carry
    elif OP < SU_SCORE:
        return 4 * W_D64 * p(q, 1) + 4 * W_FN64
    elif OP == SU_SCORE or OP == SU_LOGSCORE:
        return W_FN64 * (2 if OP == SU_LOGSCORE else 1)
    elif OP == SU_RUNS:
        return 2 * W_ELEM * _block(p(q, 1))
    elif OP == SU_MODE:
        return 2 * W_ELEM * p(q, 1)
    elif OP == SU_DIR_NORM:
        return 4 * W_D64 * p(q, 1) + W_FN64
    elif OP == SU_DIR_SUM:
        return W_FN64 * _block(p(q, 1))
    elif OP == SU_DIR_FIN:
        return p(q, 2) * (2 * W_D64 * p(q, 3) + W_FN64)
    elif OP == SU_TRIM_TAKE:
        return W_BISECT
    else:
        return W_D64


@always_inline
def _pairs_work[OP: Int](total: Int, f: FP, q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_pairs.mojo."""
    comptime if OP == SV_QUANTILE:
        return W_QUANTILE  # (the binomial's two tails and its quantile)
    elif OP == SV_T_STATS or OP == SV_LINREGRESS or OP == SV_POINTBISERIAL:
        return 2 * W_LAW + (0 if OP == SV_T_STATS else 4 * W_D64 * p(q, 1))
    elif OP == SV_SIDES:
        # a segment's values against the median: the segments (three words each, the program's input) end with the pool
        var segments = max(total, 1)  # (a stage of no units reads its first segment's words, never the word before them)
        return W_ELEM * (1 + ldi(f, p(q, 1) + 3 * segments - 1) // segments)
    elif OP == SV_TABLE:
        return W_D64 * (1 + p(q, 2))
    elif OP == SV_PLACEMENTS:
        return _block(p(q, 1)) * 2 * _search(p(q, 1) + p(q, 4))
    elif OP == SV_BRUNNER:
        return 4 * W_D64 * (p(q, 1) + p(q, 3)) + W_LAW
    elif OP == SV_MOOD_SUM or OP == SV_ANSARI_SUM:
        return _block(p(q, 1)) * (2 * W_D64 + _search(p(q, 1)))
    elif OP == SV_MOOD or OP == SV_ANSARI:
        return 4 * W_D64 * p(q, 1) + W_LAW
    elif OP == SV_ANSARI_EXACT:
        return 2 * W_D64 * p(q, 3) + W_LAW  # the exact null's S sums
    elif OP == SV_PAIR_SUM or OP == SV_PAIR_CROSS:
        return 6 * W_D64 * _block(p(q, 2))
    elif OP == SV_TIE_SUM:
        return 4 * W_D64 * _block(p(q, 1))
    elif OP == SV_PAIR_MEAN:
        return 4 * W_D64 * p(q, 1) + W_FN64
    elif OP == SV_THEIL:
        return W_LAW + 4 * W_D64 * p(q, 7)
    else:  # the exact table's cells, the masks, the slopes, the residuals and the closing words: a division at most
        return W_FN64


@always_inline
def _shares_work[OP: Int](q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_shares.mojo."""
    comptime if OP == SW_SUM:
        return 4 * W_D64 * _block(p(q, 1))
    elif OP == SW_TOTAL:
        return 4 * W_D64 * p(q, 1)
    elif OP < SW_FORM:
        return 2 * W_FN64 * _block(p(q, 1))  # a power or a logarithm of a pair's share
    elif OP < SW_SPACING:
        return 4 * W_D64 * p(q, 1) + W_LAW
    elif OP < SW_SPACING_FIN:
        return 2 * W_FN64 * _block(p(q, 1))
    elif OP < SW_CUM_SUM:
        return 4 * W_D64 * p(q, 1) + 4 * W_FN64
    elif OP == SW_CUM_SUM:
        return W_D64 * _block(p(q, 1))
    elif OP == SW_CUM:
        return W_D64 * (p(q, 1) // SU_BLOCK + _block(p(q, 1)))
    elif OP == SW_GAPS or OP == SW_GAPS_SQUARED:
        return _block(p(q, 1)) * (4 * W_D64 + _search(p(q, 3)) + _search(p(q, 7)))
    elif OP == SW_DISTANCE:
        return W_D64 * p(q, 1) + W_FN64
    elif OP == SW_PERCENTILE:
        return 2 * _search(p(q, 1)) + W_FN64
    else:  # SW_TIECORRECT, one unit
        return W_FN64 * p(q, 1)


@always_inline
def _ranks_work[OP: Int](total: Int, f: FP, q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_ranks.mojo."""
    comptime if OP == SR_PAGE_SUM:
        return SU_BLOCK * _search(p(q, 1))  # a block of the table's cells, each ranked in its row
    elif OP == SR_PERM_STEP:
        return W_D64 * p(q, 3)
    elif OP == SR_CONVOLVE:
        return 2 * W_D64 * p(q, 3)
    elif OP == SR_PAGE_TAIL:
        return W_D64 * _block(p(q, 1))
    elif OP == SR_NUMBER or OP == SR_XI_PLACE:
        return 2 * _search(p(q, 1))
    elif OP == SR_SCAN_SUM:
        return W_D64 * _block(p(q, 1))
    elif OP == SR_SCAN:
        return W_D64 * (p(q, 3) + _block(p(q, 1)))
    elif OP >= SR_TAU_SUMS and OP < SR_MERGE:
        return 6 * W_D64 * _block(p(q, 4))
    elif OP >= SR_MERGE and OP < SR_TAU_TAIL:
        return 2 * W_D64 + W_ELEM * log2_up(p(q, 2))  # a place in the merge of two runs, and the weights it passes
    elif OP >= SR_TAU_TAIL and OP < SR_MERGE_START:
        return 4 * W_D64 * _block(p(q, 1))
    elif OP == SR_TAU_FIN:
        return 4 * W_D64 * p(q, 2) + W_FN64
    elif OP == SR_XI_SUM:
        return 2 * W_ELEM * _block(p(q, 1))
    elif OP == SR_XI_RUN:
        return 4 * W_ELEM * _block(p(q, 1))
    elif OP == SR_XI_SPREAD:
        return W_D64 * (p(q, 3) + 6 * _block(p(q, 1)))
    elif OP == SR_XI_FIN:
        return 4 * W_D64 * p(q, 2) + W_LAW
    elif OP == SR_CODE:
        return W_ELEM + 4 * log2_up(p(q, 4))
    elif OP == SR_LEVEL:
        return W_ELEM + 4 * p(q, 2)
    elif OP == SR_CELL:
        return 2 * W_ELEM * p(q, 1) * log2_up(p(q, 2))
    elif OP == SR_MARGIN:
        # each of the r axes' margins sums the table once (its extents are the program's input)
        var cells = 1
        for a in range(p(q, 1)):  # small-loop(the table's axes)
            cells *= max(ldi(f, p(q, 2) + a), 1)
        return W_D64 * (1 + p(q, 1) * cells // max(total, 1))
    elif OP == SR_ROW_RUN:
        return W_D64 * p(q, 1)
    elif OP == SR_COLUMN_RUN:
        return W_D64 * p(q, 1)
    elif OP == SR_SOMERS_ROW:
        return 6 * W_D64 * p(q, 3)
    elif OP == SR_QUANTILE_CI:
        return W_QUANTILE
    elif OP == SR_HEAD:
        return W_ELEM
    else:  # words placed, composed, weighed or narrowed; the closing words of one unit
        return W_D64


@always_inline
def _goodness_work[OP: Int](q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_goodness.mojo."""
    comptime if OP == SG_CVM_FIN:
        return W_D64 * p(q, 1) + W_QUANTILE  # a series of Bessel functions
    elif OP == SG_CVM2_SUM:
        return _block(p(q, 1)) * (2 * W_D64 + _search(p(q, 5)))
    elif OP == SG_CVM2_FIN:
        return W_D64 * (p(q, 1) + p(q, 3)) + W_QUANTILE
    elif OP == SG_PATH_TAIL:
        return W_D64 * p(q, 1) + W_FN64
    elif OP >= SG_AK_SUM and OP < SG_AK_HARM:
        return _block(p(q, 1)) * (2 * W_FN64 + _search(p(q, 1)))
    elif OP == SG_AK_HARM:
        return W_FN64 * _block(p(q, 0))
    elif OP == SG_AK_G:
        return 2 * W_FN64 * _block(p(q, 0))
    elif OP == SG_AK_FIN:
        return W_FN64 * p(q, 1) * p(q, 2)  # (one unit)
    elif OP == SG_ES_MEAN:
        return 2 * W_FN64 * _block(p(q, 1))
    elif OP == SG_ES_CROSS:
        return 4 * W_FN64 * _block(p(q, 1))
    elif OP == SG_ES_FOLD:
        return W_D64 * p(q, 1) + W_FN64
    elif OP == SG_ES_FIN:
        # w = 2 count: a w x w matrix taken apart by some eight sweeps
        return 8 * 8 * W_D64 * 8 * p(q, 4) * p(q, 4) * p(q, 4) + W_LAW
    elif OP == SG_MEDIAN:
        return W_QUANTILE
    elif OP >= SG_FIT and OP < SG_FIT_FIN:
        return 4 * W_LAW * p(q, 1)  # a fit of the line's n values, then a tail or a quantile each
    elif OP == SG_FIT_FIN:
        return W_D64 * p(q, 1)  # (one unit)
    elif OP == SG_LINE_STEP:
        return 8 * W_FN64 + 8 * W_D64 * p(q, 1)  # two points' records and a simplex' words
    elif OP == SG_LINE_ROW:
        return 16 * W_ELEM
    elif OP >= SG_LINE_STAT:
        return W_FN64 * p(q, 1)
    else:  # one path's count, one scale, one draw, one probability, one word of a state
        return W_FN64


@always_inline
def _bins_work[OP: Int](q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_bins.mojo."""
    comptime if OP == SB_SCORE or OP == SB_EDGES:
        return 2 * W_FN64
    elif OP == SB_FREQ or OP == SB_DIGIT or OP == SB_EVALUATE:
        return 2 * W_BISECT
    elif OP == SB_FREQ_FIN:
        return W_D64 * p(q, 3)  # (one unit)
    elif OP == SB_ECDF or OP == SB_REACH:
        return 2 * W_FN64
    elif OP == SB_HAZARD:
        return W_LAW
    elif OP == SB_CODE:
        return W_ELEM * (1 + p(q, 1)) * (1 + p(q, 7))
    elif OP == SB_RUN_SUM or OP == SB_WIDTH:
        return W_D64 * _block(p(q, 1))
    elif OP == SB_RUN_SQUARE:
        return 2 * W_D64 * _block(p(q, 1))
    elif OP == SB_CELL_SUM:
        # a cell holds n / cells values: its whole blocks' sums, and the values at its two ends one by one
        return W_D64 * (1 + min(p(q, 1) // max(p(q, 3), 1), 2 * SU_BLOCK) + p(q, 4))
    elif OP >= SB_CELL and OP < SB_STEP:
        return W_D64 * (4 + min(p(q, 1) // max(p(q, 3), 1), 2 * SU_BLOCK)) + 2 * W_FN64
    elif OP == SB_ROUND:
        return W_D64 * p(q, 1)  # (one unit)
    else:  # SB_LIMIT, SB_STEP, SB_COPY
        return W_ELEM


@always_inline
def _multiple_work[OP: Int](q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_multiple.mojo."""
    comptime if OP == SQ_PAIRS or OP == SQ_AGAINST:
        # (the samples' sum is one unit of its own: EQUAL 2)
        return 2 * W_D64 * (p(q, 3) if OP == SQ_PAIRS and p(q, 4) == 2 else 8) + 2 * W_FN64
    elif OP >= SQ_NODE and OP < SQ_TAIL:
        return 2 * W_FN64 * p(q, 4) * (1 + p(q, 2))  # the nz places of z, each a product over the k samples
    elif OP == SQ_TAIL or OP == SQ_STEP:
        return W_D64 * SQ_NODES
    else:
        return W_FN64


@always_inline
def _fit_work[OP: Int](q: IP) -> Int:
    """`_summary_work`'s twin for x_prep/stats_fit.mojo; its steps are stages of one unit, on the calling thread."""
    comptime if OP == SF_LINEAR:
        return 8 * W_D64 * _block(p(q, 1))
    elif OP == SF_INVERSE or (OP >= SF_MAP and OP < SF_MAP + SFM_COUNT):
        return W_FN64 * _block(p(q, 1))
    elif OP == SF_GUMBEL or OP == SF_LOGISTIC or OP == SF_CAUCHY:
        return 2 * W_FN64 * _block(p(q, 1))
    elif OP == SF_EDGE:
        return 3 * W_FN64 * _block(p(q, 1))
    elif OP == SF_FOLD:
        return 5 * W_D64 * p(q, 2)
    else:
        return W_ELEM


struct _FitUnits[OP: Int](HostStageUnits):
    """Op word OP's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        run_fits_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        comptime if Self.OP < SE_BASE:
            return _fit_work[Self.OP](q)
        elif Self.OP < SV_BASE:
            return _summary_work[Self.OP](q)
        elif Self.OP < SW_BASE:
            return _pairs_work[Self.OP](total, f, q)
        elif Self.OP < SR_BASE:
            return _shares_work[Self.OP](q)
        elif Self.OP < SG_BASE:
            return _ranks_work[Self.OP](total, f, q)
        elif Self.OP < SQ_BASE:
            return _goodness_work[Self.OP](q)
        elif Self.OP < SB_BASE:
            return _multiple_work[Self.OP](q)
        else:
            return _bins_work[Self.OP](q)


def fits_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_FitUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def fits_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of these families into its place of the `words` Int64 words at `table` (unit stagefits, once
    per process: core/split_host_stages.mojo): the fits', and the summary statistics' behind the special functions' words, which
    unit stagefunctions holds."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(SF_BASE, SE_BASE):
        host_stage_put(at, op, fits_host_stage[op])
    comptime for op in range(SU_BASE, SH_FIRST):
        host_stage_put(at, op, fits_host_stage[op])
