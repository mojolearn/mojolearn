# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE MARKER STATISTICS, THE COUNT-DATA PREPARATION AND THE NUMERICAL UTILITIES (out of x_prep/host/stages.mojo
by lane w962, 2026-12-27; the same units in the same ranges): the op words SC_BASE .. (x_prep/markers.mojo) and SP_BASE ..
(x_prep/sc_prep.mojo, its last run x_prep/utils_units.mojo's). Unit stagecells of a split library compiles this file, beside
x_prep/host/stages_tests.mojo, whose units read both families' files."""
from core.host_stage_ranges import HOST_STAGE_CUT_CELLS
from core.prep_stage_words import ST_BASE
from x_prep.common import FP, IP, ldi, p
from x_prep.host.stage_run import (
    HostStageUnits, W_BISECT, W_ELEM, W_FN32, W_FN64, block_rows, chunks_search_work, host_stage_put, host_stage_run,
    host_stage_table_at, sort_work,
)
from x_prep.markers import (
    RG_BH_BLOCK, SC_ADJUST, SC_BASE, SC_BH_PART, SC_BH_SCAN, SC_N, SC_PTS, SC_RANK_GATHER, SC_RANK_SORT, SC_RANKSUM, SC_SCORE,
    SC_SCORE_OV, SC_SEG_SORT, SC_STATS, run_sc_unit,
)
from x_prep.sc_prep import (
    SP_ASINH, SP_BASE, SP_BIN_CR, SP_BIN_PART, SP_BIN_SEURAT, SP_BIN_STATS, SP_COMBINE, SP_CR_EDGES, SP_CSR, SP_CSR_SELECT,
    SP_DENSIFY, SP_DISP, SP_EXCL_RULE, SP_FUNC_BASE, SP_FUNC_CODES, SP_FUNC_NN, SP_GATHER_CSR, SP_GATHER_DENSE, SP_GROUP_START,
    SP_HV_BATCH, SP_HV_CUT, SP_LOESS, SP_LOG1P, SP_MEDIAN_POS, SP_MINMAX, SP_MINMAX_PART, SP_N, SP_NORM_DISP, SP_ORDER,
    SP_ORDER_COUNT, SP_ORDER_FOLD, SP_ORDER_GATHER, SP_ORDER_QUANTILE, SP_PERCENTILES, SP_PINV, SP_RANK, SP_RANK_SORT, SP_RANKDATA,
    SP_RESID, SP_ROW_SUM, SP_SCALE_ROWS, SP_SCAN_BLOCK, SP_SCAN_FILL, SP_SCAN_PART, SP_SCAN_TOP, SP_SEG_CLIP, SP_SEG_MEDIAN,
    SP_SEG_STATS, SP_SINH, SP_UT_BASE, SP_V3_CLIPVAL, SP_V3_HV, SP_V3_KEY, SP_V3_NORMVAR, SP_V3_SELECT, run_sp_unit, sp_gene_blocks,
    sp_order_block_len, sp_rank_chunk_len, sp_rank_chunks,
)
from x_prep.utils_units import (
    UT_CARTESIAN, UT_FOLD, UT_MERGE, UT_MINMAX, UT_MINMAX_FOLD, UT_MODE, UT_MODE_FOLD, UT_N, UT_RDIST, UT_ROW_OF, UT_SIGN,
    UT_SIGN_FOLD, UT_SS, UT_SUM, UT_VAR,
)


@always_inline
def _share(words: Int, units: Int) -> Int:
    """The mean length of `units` segments that hold `words` words together."""
    return words // max(units, 1) + 1


@always_inline
def _row_entries(f: FP, indptr: Int, rows: Int) -> Int:
    """The mean stored entries of a CSR matrix's row: its INDPTR, an input of the program, stands in the arena."""
    return _share(ldi(f, indptr + rows) - ldi(f, indptr), rows)


@always_inline
def _marker_work[OP: Int](total: Int, q: IP) -> Int:
    """The scalar operations of one unit of a marker statistic (x_prep/host/stage_run.mojo THE WORK), by the lengths of its words. A
    gene's K segments hold its n cells together."""
    comptime if OP == SC_SEG_SORT:
        return sort_work(_share(p(q, 1) * p(q, 2), total))
    elif OP == SC_STATS:
        return 2 * W_ELEM * _share(p(q, 1) * p(q, 3), total) + W_FN32
    elif OP == SC_RANKSUM:
        # the merge of a gene's K segments compares their heads for every cell; against a reference, two heads
        return p(q, 1) * (W_ELEM + 4 * p(q, 2)) if p(q, 5) < 0 else 2 * W_ELEM * p(q, 1)
    elif OP == SC_SCORE or OP == SC_SCORE_OV:
        return 2 * W_FN64  # the statistic, its p-value and the fold change
    elif OP == SC_BH_PART or OP == SC_BH_SCAN:
        return 2 * W_ELEM * min(p(q, 1), RG_BH_BLOCK)
    elif OP == SC_ADJUST:
        return W_BISECT
    elif OP == SC_RANK_SORT:
        return 2 * sort_work(min(p(q, 1), sp_rank_chunk_len(p(q, 1))))
    elif OP == SC_RANK_GATHER:
        return chunks_search_work(sp_rank_chunks(p(q, 1)), sp_rank_chunk_len(p(q, 1)))
    elif OP == SC_PTS:
        return W_ELEM * p(q, 1)
    else:  # the rank keys: one word made
        return W_ELEM


@always_inline
def _utility_work[KIND: Int](total: Int, f: FP, q: IP) -> Int:
    """`_marker_work`'s twin for x_prep/utils_units.mojo: a block of a line, or a line's nb partials."""
    comptime if KIND == UT_SUM or KIND == UT_SS:
        return 2 * W_ELEM * block_rows(p(q, 3), p(q, 8))
    elif KIND == UT_MINMAX:
        return W_ELEM * block_rows(p(q, 3), p(q, 6))
    elif KIND == UT_SIGN:
        return W_ELEM * block_rows(p(q, 3), total // max(p(q, 4), 1))
    elif KIND == UT_MODE:
        return 2 * W_ELEM * block_rows(p(q, 2), p(q, 6))
    elif KIND == UT_FOLD or KIND == UT_VAR or KIND == UT_MINMAX_FOLD or KIND == UT_SIGN_FOLD:
        return W_ELEM * p(q, 1) + W_FN32
    elif KIND == UT_MODE_FOLD:
        return 3 * W_ELEM * p(q, 5) + W_FN32
    elif KIND == UT_ROW_OF:
        return W_ELEM * _row_entries(f, p(q, 0), total)
    elif KIND == UT_MERGE or KIND == UT_RDIST or KIND == UT_CARTESIAN:
        return 2 * W_FN32
    else:  # UT_SHIFT, UT_SCALE, UT_SWAP: a word or two
        return 2 * W_ELEM


@always_inline
def _count_work[OP: Int](total: Int, f: FP, q: IP) -> Int:
    """`_marker_work`'s twin for x_prep/sc_prep.mojo."""
    comptime if OP >= SP_UT_BASE and OP < SP_UT_BASE + UT_N:
        return _utility_work[OP - SP_UT_BASE](total, f, q)
    elif OP >= SP_FUNC_BASE and OP < SP_FUNC_BASE + SP_FUNC_CODES:
        return 2 * W_FN32
    elif OP == SP_FUNC_NN or OP == SP_ORDER_GATHER or OP == SP_DISP or OP == SP_NORM_DISP or OP == SP_PERCENTILES:
        return 2 * W_FN32
    elif OP == SP_LOG1P or OP == SP_ASINH or OP == SP_SINH or OP == SP_GATHER_DENSE or OP == SP_SEG_MEDIAN or OP == SP_V3_NORMVAR:
        return W_FN32
    elif OP == SP_V3_KEY or OP == SP_V3_CLIPVAL:
        return 3 * W_FN32
    elif OP == SP_ORDER_QUANTILE:
        return 2 * W_FN64  # the position in binary64, then two words of the line
    # ---- a row of X: d values, or its stored entries
    elif OP == SP_ROW_SUM or OP == SP_EXCL_RULE:
        return W_ELEM * (_row_entries(f, p(q, 2), total) if p(q, 0) == SP_CSR else p(q, 5))
    elif OP == SP_SCALE_ROWS:
        return W_ELEM * (_row_entries(f, p(q, 2), total) if p(q, 0) == SP_CSR else p(q, 4))
    elif OP == SP_CSR_SELECT:
        return 2 * W_ELEM * _row_entries(f, p(q, 0), total)
    elif OP == SP_DENSIFY:
        return W_ELEM * (p(q, 3) + _row_entries(f, p(q, 0), total))
    elif OP == SP_GATHER_CSR:
        return 2 * W_ELEM * p(q, 5) + W_ELEM * 16  # (the entries of a row inside the columns asked for are at most dc)
    # ---- a segment of a gene's cells: the batches hold its n cells together, the whole gene stands behind them when asked
    elif OP == SP_SEG_STATS:
        return 3 * W_ELEM * _share((1 + p(q, 5)) * p(q, 1) * p(q, 2), total)
    elif OP == SP_SEG_CLIP:
        return 2 * W_ELEM * _share(p(q, 1) * p(q, 2), total)
    # ---- a block of rows, genes or counts
    elif OP == SP_ORDER:
        return 2 * W_ELEM * min(p(q, 1), sp_order_block_len(p(q, 2)))
    elif OP == SP_ORDER_COUNT:
        return W_ELEM * min(p(q, 1), sp_order_block_len(p(q, 2))) + 2 * p(q, 2)
    elif OP == SP_MINMAX_PART:
        return W_ELEM * block_rows(p(q, 1), sp_gene_blocks(p(q, 1)))
    elif OP == SP_BIN_PART:
        return 2 * W_ELEM * block_rows(p(q, 2), sp_gene_blocks(p(q, 2))) + 4 * p(q, 3)
    elif OP == SP_SCAN_PART or OP == SP_SCAN_FILL:
        return W_ELEM * min(p(q, 1), SP_SCAN_BLOCK)
    elif OP == SP_MINMAX or OP == SP_ORDER_FOLD or OP == SP_SCAN_TOP:
        return W_ELEM * p(q, 1)
    elif OP == SP_BIN_STATS:
        return 2 * W_ELEM * sp_gene_blocks(p(q, 1)) + 2 * W_FN32
    # ---- a gene against the bins, the batches or the sorted chunks
    elif OP == SP_BIN_SEURAT:
        return W_ELEM * (2 + p(q, 3))
    elif OP == SP_BIN_CR:
        return W_ELEM * SP_CR_EDGES
    elif OP == SP_COMBINE:
        return 2 * W_ELEM * p(q, 5) + W_FN32
    elif OP == SP_V3_SELECT:
        return W_ELEM * p(q, 3) * (2 + p(q, 3))
    elif OP == SP_RANK_SORT:
        return 2 * sort_work(min(p(q, 2), sp_rank_chunk_len(p(q, 2))))
    elif OP == SP_RANK or OP == SP_GROUP_START or OP == SP_HV_CUT or OP == SP_V3_HV:
        return chunks_search_work(sp_rank_chunks(p(q, 2)), sp_rank_chunk_len(p(q, 2)))
    elif OP == SP_HV_BATCH:
        return chunks_search_work(sp_rank_chunks(p(q, 3)), sp_rank_chunk_len(p(q, 3)))
    elif OP == SP_RANKDATA:
        return 2 * chunks_search_work(sp_rank_chunks(p(q, 1)), sp_rank_chunk_len(p(q, 1)))
    elif OP == SP_LOESS:
        # the window's share of the genes is a float word, three tenths by default: a weight and six moments a gene in it
        return 24 * p(q, 3) + W_FN64
    elif OP == SP_PINV:
        return 2 * W_ELEM * p(q, 2)
    elif OP == SP_RESID:
        return W_ELEM + 4 * p(q, 3)
    elif OP == SP_MEDIAN_POS:
        return W_BISECT  # (one unit)
    else:
        # one element op: the zero and include words, the scatter, the deviation, the order words, the counts, the compaction,
        # the column selection, the scales, the dense rank, the strided rows and the closeness flag
        return 2 * W_ELEM


struct _CellUnits[OP: Int](HostStageUnits):
    """Op word OP's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        comptime if Self.OP < SP_BASE:
            run_sc_unit[Self.OP](t, f, q)
        else:
            run_sp_unit[Self.OP](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        comptime if Self.OP < SP_BASE:
            return _marker_work[Self.OP](total, q)
        else:
            return _count_work[Self.OP](total, f, q)


def cells_host_stage[OP: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op word OP's units [0, total) (x_prep/host/stages_base.mojo `base_host_stage`: the same words)."""
    host_stage_run[_CellUnits[OP]](total, total, FP(unsafe_from_address=arena), IP(unsafe_from_address=words))
    return None


def cells_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` is a kind of these families."""
    return (op >= SC_BASE and op < SC_BASE + SC_N) or (op >= SP_BASE and op < SP_BASE + SP_N)


def cells_stages_put(table: Int, words: Int) raises:
    """The code address of every stage of these families into its place of the `words` Int64 words at `table` (unit stagecells,
    once per process: core/split_host_stages.mojo)."""
    comptime assert SC_BASE == HOST_STAGE_CUT_CELLS and SC_BASE + SC_N <= SP_BASE and SP_BASE + SP_N <= ST_BASE, (
        "x_prep: the marker and count-data kinds left the range of unit stagecells: set HOST_STAGE_CUT_CELLS of"
        " core/host_stage_ranges.mojo to x_prep/markers.mojo SC_BASE")
    var at = host_stage_table_at(table, words)
    comptime for op in range(SC_BASE, SP_BASE + SP_N):
        comptime if cells_stage_served(op):
            host_stage_put(at, op, cells_host_stage[op])
