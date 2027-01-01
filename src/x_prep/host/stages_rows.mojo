# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE K-SAMPLE TESTS AND OF THE LAWS' ONE-SAMPLE ROWS (out of x_prep/host/stages.mojo by lane w962, 2026-12-27;
the same units in the same ranges): the op words of x_prep/stats_ktests.mojo `run_sk_unit` and, over every law's table, of
x_prep/units_rows.mojo. Unit stagetests of a split library compiles this file: an edit of a law's file rebuilds it, and of the other
host stage units those alone that call the law."""
from core.law_all import AllLaws
from core.prep_stage_words import LAW_CODE_LAST, SF_BASE, SK_FIRST, SK_ROWS
from x_prep.common import FP, IP, p
from x_prep.host.stage_run import (
    HostStageUnits, W_D64, W_ELEM, W_FN32, W_FN64, W_LAW, W_QUANTILE, chunks_search_work, host_stage_put, host_stage_run,
    host_stage_table_at,
)
from x_prep.sc_prep import sp_rank_chunk_len, sp_rank_chunks
from x_prep.stats_ktests import (
    AD_GUMBEL, SK_AD_GUMBEL, SK_AD_LOGISTIC, SK_AD_MOMENTS, SK_AD_SUM, SK_ALEXGOV, SK_BARNARD, SK_BARTLETT, SK_BINOM_CI,
    SK_BINOMTEST, SK_BLOCK, SK_BOSCHLOO, SK_DIST_NLL, SK_DIST_PPCC, SK_DIST_PPF, SK_DIST_SPACING, SK_FISHER, SK_FLIGNER, SK_FOLD,
    SK_FRIEDMAN, SK_JARQUE, SK_KRUSKAL, SK_KS_FIN, SK_NORMALTEST, SK_NUISANCE, SK_RANKS, SK_RANKS_ROW, SK_RXC, SK_RXC_COUNT,
    SK_SCORES, SK_SHAPIRO, SK_SHAPIRO_FIN, SK_TRIM, SK_TRIM_FIN, SK_WB_AD_SUM, SK_WB_STEP, SK_WB_SUMS, run_sk_unit,
)
from x_prep.units_rows import row_is_continuous, row_stage_served, run_rows_unit


@always_inline
def _row_work[OP: Int](q: IP) -> Int:
    """The scalar operations of one unit of a law's row, by its formula (the stage's word 6): a block of a sample, a tail or a
    density a value; the quantile's one value, and a quantile a value of a probability plot. A law whose tails are an integral
    forms some thirty-two nodes for each."""
    comptime HEAVY = 32 if row_is_continuous(OP) and OP - SK_ROWS >= LAW_CODE_LAST else 1
    var form = p(q, 6)
    if form == SK_DIST_PPF:
        return HEAVY * W_QUANTILE
    var values = min(p(q, 1), SK_BLOCK)
    if form == SK_DIST_PPCC:
        return HEAVY * W_QUANTILE * (values + 1)
    if form == SK_DIST_SPACING:
        return 2 * HEAVY * W_LAW * values
    if form == SK_DIST_NLL:
        return (W_LAW if HEAVY > 1 else W_LAW // 2) * values
    return HEAVY * W_LAW * values


@always_inline
def _ktest_work[OP: Int](total: Int, q: IP) -> Int:
    """The scalar operations of one unit of a test's stage (x_prep/host/stage_run.mojo THE WORK), by the lengths of its words."""
    comptime if OP == SK_RANKS or OP == SK_RANKS_ROW:
        # a segment's values, each searched for in the pool's sorted chunks
        return (p(q, 6) // max(p(q, 4), 1) + 1) * chunks_search_work(sp_rank_chunks(p(q, 1)), sp_rank_chunk_len(p(q, 1)))
    elif OP == SK_SCORES:
        return (p(q, 1) // max(p(q, 4), 1) + 1) * (
            W_LAW + chunks_search_work(sp_rank_chunks(p(q, 1)), sp_rank_chunk_len(p(q, 1))))
    elif OP == SK_KRUSKAL or OP == SK_FLIGNER:
        return 4 * W_D64 * p(q, 2) + W_FN64 * p(q, 5) + W_LAW
    elif OP == SK_FRIEDMAN:
        return 4 * W_D64 * p(q, 2) + W_FN64 * p(q, 4) + W_LAW
    elif OP == SK_BARTLETT:
        return 4 * W_FN64 * p(q, 1) + W_LAW
    elif OP == SK_ALEXGOV:
        return 2 * W_LAW * (1 + p(q, 1))
    elif OP == SK_TRIM:
        return 2 * W_D64 * min(p(q, 1), SK_BLOCK)
    elif OP == SK_AD_MOMENTS:
        return 4 * W_D64 * min(p(q, 1), SK_BLOCK)
    elif OP == SK_AD_GUMBEL or OP == SK_AD_LOGISTIC:
        return 2 * W_FN64 * min(p(q, 1), SK_BLOCK)
    elif OP == SK_WB_SUMS:
        return 3 * W_FN64 * min(p(q, 1), SK_BLOCK)
    elif OP == SK_SHAPIRO or OP == SK_WB_AD_SUM or (OP >= SK_AD_SUM and OP <= SK_AD_SUM + AD_GUMBEL):
        return W_LAW * min(p(q, 1), SK_BLOCK)
    elif OP == SK_TRIM_FIN or OP == SK_WB_STEP:
        return 4 * W_D64 * p(q, 1) + W_FN64
    elif OP == SK_SHAPIRO_FIN:
        return 4 * W_D64 * p(q, 3) + W_LAW
    elif OP == SK_NORMALTEST or OP == SK_JARQUE:
        return 2 * W_LAW
    elif OP == SK_KS_FIN:
        return 2 * W_D64 * p(q, 1) + W_QUANTILE  # (the exact one-sample tail)
    elif OP == SK_BINOMTEST or OP == SK_BINOM_CI or OP == SK_FISHER:
        return W_QUANTILE  # a bisection over the counts, each a mass, and two tails
    elif OP == SK_RXC:
        return W_QUANTILE * p(q, 3) * p(q, 4)  # a cell a quantile of the hypergeometric law
    elif OP == SK_RXC_COUNT:
        return W_D64 * p(q, 3)
    elif OP == SK_BARNARD or OP == SK_BOSCHLOO:
        return W_LAW * (1 + total // 2)  # the tables of one row sum, at most the row sums
    elif OP == SK_NUISANCE:
        return 4 * W_FN64 * p(q, 1)
    elif OP == SK_FOLD:
        return W_D64 * p(q, 3)
    else:
        # one value placed; and the steps of one unit (the searches' states and the closing words), on the calling thread
        # whatever is said here
        return W_FN32


struct _RowUnits[OP: Int](HostStageUnits):
    """Op word OP's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        comptime if Self.OP >= SK_ROWS:
            run_rows_unit[AllLaws, Self.OP](t, f, q)
        else:
            run_sk_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        comptime if Self.OP >= SK_ROWS:
            return _row_work[Self.OP](q)
        else:
            return _ktest_work[Self.OP](total, q)


def rows_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_RowUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def rows_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of these families into its place of the `words` Int64 words at `table` (unit stagetests,
    once per process: core/split_host_stages.mojo)."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(SK_FIRST, SF_BASE):
        comptime if op < SK_ROWS or (op - SK_ROWS < AllLaws.END and row_stage_served(op)):
            host_stage_put(at, op, rows_host_stage[op])
