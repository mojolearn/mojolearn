# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE STATISTICS' TESTS AND MEASURES (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same units in
the same ranges): the op words [ST_BASE, SK_FIRST) of core/prep_stage_words.mojo (x_prep/stats_tests.mojo `run_tests_unit`, then
x_prep/stats_measures.mojo). Unit stagecells of a split library compiles this file. No law's table is in it."""
from core.prep_stage_words import SK_FIRST, SM_FIRST, ST_BASE
from x_prep.common import FP, IP, ldi, p
from x_prep.host.stage_run import (
    HostStageUnits, W_D64, W_ELEM, W_FN32, W_FN64, W_LAW, block_rows, chunks_search_work, host_stage_put, host_stage_run,
    host_stage_table_at, log2_up, sort_work,
)
from x_prep.sc_prep import sp_rank_chunk_len, sp_rank_chunks
from x_prep.stats_measures import (
    KT_C, SM_ANOVA, SM_ANOVA_WELCH, SM_CT_LOG, SM_CT_MARGIN, SM_CT_MODLOG, SM_CT_PEARSON, SM_CT_POW, SM_FIN_CHI2, SM_FIN_CI,
    SM_FIN_DESCRIBE, SM_FIN_F, SM_FIN_PEARSON, SM_FIN_SEM, SM_FIN_SPEAR, SM_FSUM, SM_I64_FOLD, SM_KT_BASE1, SM_KT_BASE2, SM_KT_FIN,
    SM_KT_JOINT, SM_KT_KEYS, SM_KT_MERGE1, SM_KT_MERGE2, SM_M34, SM_M34_FIN, SM_PEARSON, SM_PEARSON_FIN, SM_RANK2, SM_SPEAR,
    SM_SPEAR_FIN, SM_SPEAR_MATRIX, SM_ZSCALE,
)
from x_prep.stats_tests import (
    ST_ANY, ST_GATHER1, ST_GATHER2, ST_P_COPY, ST_P_FOLD, ST_P_RANK, ST_P_RS_FIN, ST_P_SR_FIN, ST_P_SRANK, ST_P_T_FIN, ST_P_TRIM1,
    ST_P_TRIM2, ST_P_TRIM_FIN, ST_P_TSS, ST_P_TSUM, ST_R_FIN, ST_R_FLIP, ST_R_IND, ST_R_SW, ST_R_T, ST_R_W2, ST_RANKSUM,
    ST_RP_NX, ST_RP_NY, ST_RP_RCH, ST_RS_SCORE, ST_SEG_SORT, ST_SIGNED_RANK, ST_SR_EXACT_MAX, ST_SR_SCORE, ST_STATS, ST_T_SCORE,
    ST_TRIM_STATS, run_tests_unit,
)


@always_inline
def _tests_work[OP: Int](total: Int, f: FP, q: IP) -> Int:
    """The scalar operations of one unit of a test's stage (x_prep/host/stage_run.mojo THE WORK), by the lengths of its words. The
    first eleven are the per-feature route's (a unit a feature, all its samples), then the sample route's (a chunk of CH pooled
    positions), then the resampling nulls'."""
    comptime if OP == ST_GATHER2:
        return W_ELEM * (p(q, 1) + p(q, 5))
    elif OP == ST_GATHER1:
        return 2 * W_ELEM * p(q, 1)
    elif OP == ST_SIGNED_RANK:
        return 2 * W_ELEM * p(q, 2)
    elif OP == ST_SEG_SORT:
        return sort_work(p(q, 1) * p(q, 2) // max(total, 1) + 1)  # a feature's K segments hold its n values together
    elif OP == ST_STATS:
        return 2 * W_ELEM * p(q, 1) + W_FN32
    elif OP == ST_RANKSUM:
        return p(q, 1) * (W_ELEM + 4 * p(q, 2))
    elif OP == ST_ANY:
        return 4 * min(p(q, 1), p(q, 5))
    elif OP == ST_RS_SCORE:
        # with room for the exact counts (SCR), a sum over them for each value of the smaller sample
        var exact = W_ELEM * p(q, 8) * max(min(p(q, 9), p(q, 10)), 1) if p(q, 7) >= 0 else 0
        return 2 * W_FN64 + exact
    elif OP == ST_SR_SCORE:
        var exact = W_ELEM * p(q, 8) * min(p(q, 9), ST_SR_EXACT_MAX) if p(q, 7) >= 0 else 0
        return 2 * W_FN64 + exact
    elif OP == ST_TRIM_STATS:
        return 3 * W_ELEM * p(q, 1)
    elif OP == ST_T_SCORE or OP == ST_P_RS_FIN or OP == ST_P_SR_FIN or OP == ST_P_T_FIN or OP == ST_P_TRIM_FIN:
        return W_FN64
    elif OP == ST_P_RANK:
        return p(q, 5) * (W_ELEM + 8 * log2_up(p(q, 1) + p(q, 3)))
    elif OP == ST_P_SRANK:
        return p(q, 4) * (W_ELEM + 8 * log2_up(p(q, 2)))
    elif OP == ST_P_FOLD:
        return 2 * W_FN32 * p(q, 3)  # a record of sixteen words
    elif OP == ST_P_TSUM or OP == ST_P_TSS:
        return 2 * W_ELEM * p(q, 9)
    elif OP == ST_P_TRIM1 or OP == ST_P_TRIM2:
        return 2 * W_ELEM * p(q, 6)
    elif OP == ST_R_W2:
        return W_ELEM + 8 * log2_up(p(q, 1) + p(q, 3))
    elif OP == ST_R_SW:
        return W_ELEM + 8 * log2_up(p(q, 2))
    elif OP == ST_R_IND or OP == ST_R_T:
        # RCH replicates, each a walk over the pooled values with a draw a value (the parameter block is the program's input)
        var values = ldi(f, p(q, 0) + ST_RP_NX) + ldi(f, p(q, 0) + ST_RP_NY)
        comptime if OP == ST_R_T:
            return 3 * W_FN32 * ldi(f, p(q, 0) + ST_RP_RCH) * values
        else:
            return W_FN32 * ldi(f, p(q, 0) + ST_RP_RCH) * values
    elif OP == ST_R_FLIP:
        return W_FN32 * ldi(f, p(q, 0) + ST_RP_RCH) * p(q, 4)
    elif OP == ST_R_FIN:
        return W_ELEM * p(q, 1) + W_FN64
    elif OP == ST_P_COPY:
        return W_ELEM
    else:  # ST_P_DIFF: one difference, its magnitude and its flags
        return 2 * W_ELEM


@always_inline
def _measures_work[OP: Int](total: Int, f: FP, q: IP) -> Int:
    """`_tests_work`'s twin for x_prep/stats_measures.mojo."""
    comptime if OP == SM_PEARSON:
        return 3 * W_ELEM * block_rows(p(q, 2), p(q, 7))
    elif OP == SM_SPEAR or OP == SM_M34:
        return 3 * W_ELEM * block_rows(p(q, 1), p(q, 5))
    elif OP == SM_PEARSON_FIN:
        return 3 * W_ELEM * p(q, 1) + W_FN64
    elif OP == SM_SPEAR_FIN:
        return 6 * W_ELEM * p(q, 1) + 2 * W_FN64
    elif OP == SM_M34_FIN:
        return 2 * W_ELEM * p(q, 1)
    elif OP == SM_RANK2:
        return 2 * chunks_search_work(sp_rank_chunks(p(q, 1)), sp_rank_chunk_len(p(q, 1)))
    elif OP == SM_ANOVA or OP == SM_ANOVA_WELCH:
        # the k samples' statistics and their row blocks' (eight a sample are taken), then the ratio
        return 8 * W_FN32 * p(q, 1) + W_FN64
    elif OP == SM_CT_MARGIN:
        # each of the r axes' margins sums the table once
        var cells = 1
        for a in range(p(q, 1)):  # small-loop(the table's axes: at most 8)
            cells *= max(ldi(f, p(q, 2) + a), 1)
        return W_ELEM * (1 + p(q, 1) * cells // max(total, 1))
    elif OP == SM_CT_PEARSON or OP == SM_CT_LOG or OP == SM_CT_MODLOG or OP == SM_CT_POW:
        return 2 * W_ELEM * p(q, 1) + 4 * W_FN32
    elif OP == SM_FSUM:
        return W_ELEM * p(q, 3)
    elif OP == SM_I64_FOLD:
        return 2 * W_ELEM * p(q, 3) * p(q, 5)
    elif OP == SM_KT_KEYS or OP == SM_KT_MERGE1 or OP == SM_KT_MERGE2:
        return W_FN32 * KT_C
    elif OP == SM_KT_JOINT:
        return KT_C * (W_ELEM + 4 * log2_up(p(q, 1)))
    elif OP == SM_KT_BASE1 or OP == SM_KT_BASE2:
        return 2 * KT_C * KT_C  # an insertion sort of KT_C items, four operations a move, half of them made
    elif OP == SM_KT_FIN:
        # with room for the exact null (W), its counts for each of the n values, in binary64
        var exact = 2 * W_D64 * p(q, 7) * p(q, 4) if p(q, 6) >= 0 else 0
        return W_LAW + exact
    elif OP == SM_FIN_PEARSON or OP == SM_FIN_SPEAR or OP == SM_FIN_F or OP == SM_FIN_CHI2:
        return W_LAW
    elif OP == SM_FIN_CI or OP == SM_FIN_DESCRIBE:
        return 6 * W_FN64
    elif OP == SM_FIN_SEM or OP == SM_ZSCALE:
        return W_FN64
    elif OP == SM_SPEAR_MATRIX:
        return 2 * W_FN32
    else:  # the z score, the masks, the widened words, the quantile range and the flags
        return 2 * W_ELEM


struct _TestUnits[OP: Int](HostStageUnits):
    """Op word OP's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        run_tests_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        comptime if Self.OP < SM_FIRST:
            return _tests_work[Self.OP](total, f, q)
        else:
            return _measures_work[Self.OP](total, f, q)


def tests_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_TestUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def tests_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of these families into its place of the `words` Int64 words at `table` (unit stagecells,
    once per process: core/split_host_stages.mojo)."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(ST_BASE, SK_FIRST):
        host_stage_put(at, op, tests_host_stage[op])
