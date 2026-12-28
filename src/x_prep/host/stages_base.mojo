# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST STAGES OF THE BASE FAMILY (out of x_prep/host/stages.mojo by lane w962, 2026-12-27; the same units in the same ranges):
the op words below N_OPS of x_prep/units.mojo. A split library compiles them in two units, stagebase and stagemap
(core/host_stage_ranges.mojo HOST_STAGE_CUT_MAP). What a unit costs is `_unit_work` and `_group_work`
(x_prep/host/stage_run.mojo THE WORK)."""
from core.host_predict_threads import host_predict_task_count_work
from covariance.words import COV_OP_GLASSO, COV_ROWS_FOURTH
from x_prep.blocked import OP_DENSE_CSR
from x_prep.common import FP, IP, p
from x_prep.host.dense import (
    matmul_host_groups, matmul_host_row, class_stats_host_groups, class_stats_host_col,
    qda_cov_host_groups, qda_cov_host_row, qda_dec_host_unit,
)
from x_prep.host.mutual_info import mi_cc_host_stage, mi_cd_host_stage, mi_dc_host_stage
from x_prep.host.power import pt_fit_host_unit
from x_prep.host.rr_eigh_host import IDN_RR_EIGH, eigh_rr_host_unit
from x_prep.host.sort import sort_cols_host_unit, sort_cols_host_column
from x_prep.host.stage_run import (
    HostStageUnits, W_BISECT, W_ELEM, W_FN32, W_LAW, host_stage_put, host_stage_run, host_stage_table_at, log2_up, sort_work,
    block_rows as _part,
)
from x_prep.host.target import te_enc_host_groups, te_enc_host_group
from x_prep.kbins import kbins_edges
from x_prep.transform import PT_ITERS
from x_prep.units import N_OPS, run_unit

#: Ops of x_prep/units.mojo the host runs through its own spelling of the
#: SAME words (each file says why): 0 `sort_cols` (x_prep/host/sort.mojo),
#: 44 `pt_fit` (x_prep/host/power.mojo), 42 `qda_dec` (x_prep/host/dense.mojo),
#: 25 `kbins_edges` (its kmeans update, x_prep/kbins.mojo `kbins_edges[True]`);
#: ops whose units the host runs GROUPED, one task item per group of units:
#: 21 `te_enc` (x_prep/host/target.mojo, one group per fold, feature and
#: target column), 13 `matmul` (per output row), 16 `class_stats` (per
#: column), 40 `qda_cov` (per covariance row) (x_prep/host/dense.mojo); a
#: stage whose shape does not group (0 groups) runs its units;
#: and ops the host runs as a WHOLE STAGE (an index per column, then the
#: points across the pool): 68 `mi_cc`, 69 `mi_cd`, 94 `mi_dc`
#: (x_prep/host/mutual_info.mojo).
comptime OP_SORT_COLS = 0
comptime OP_MATMUL = 13
comptime OP_CLASS_STATS = 16
comptime OP_TE_ENC = 21
comptime OP_EIGH = 18
comptime OP_KBINS_EDGES = 25
comptime OP_QDA_COV = 40
comptime OP_QDA_DEC = 42
comptime OP_PT_FIT = 44
comptime OP_MI_CC = 68
comptime OP_MI_CD = 69
comptime OP_MI_DC = 94


@always_inline
def _host_unit[K: Int](t: Int, f: FP, q: IP):
    comptime if K == OP_SORT_COLS:
        sort_cols_host_unit(t, f, q)
    elif K == OP_PT_FIT:
        pt_fit_host_unit(t, f, q)
    elif K == OP_QDA_DEC:
        qda_dec_host_unit(t, f, q)
    elif K == OP_KBINS_EDGES:
        kbins_edges[True](t, f, q)
    elif K == OP_EIGH and IDN_RR_EIGH:
        # lane fam-prep-metrics: the round-robin eigh's words (x_prep/host/rr_eigh_host.mojo)
        eigh_rr_host_unit(t, f, q)
    else:
        run_unit[K](t, f, q)


def _groups[K: Int](total: Int, q: IP) -> Int:
    """The groups of a grouped op's stage (0: run its units), else 0."""
    comptime if K == OP_TE_ENC:
        return te_enc_host_groups(total, q)
    elif K == OP_MATMUL:
        return matmul_host_groups(total, q)
    elif K == OP_CLASS_STATS:
        return class_stats_host_groups(total, q)
    elif K == OP_QDA_COV:
        return qda_cov_host_groups(total, q)
    else:
        return 0


@always_inline
def _host_group[K: Int](g: Int, total: Int, f: FP, q: IP):
    comptime if K == OP_TE_ENC:
        te_enc_host_group(g, f, q)
    elif K == OP_MATMUL:
        matmul_host_row(g, f, q)
    elif K == OP_CLASS_STATS:
        class_stats_host_col(g, f, q)
    elif K == OP_QDA_COV:
        qda_cov_host_row(g, total, f, q)


# ---------------------------------------------------------------- the work


@always_inline
def _group_work[K: Int](q: IP) -> Int:
    """The scalar operations of one group of a grouped op, counted from its loops."""
    comptime if K == OP_TE_ENC:
        # two passes over the rows (the category's sum, then its squares), then a value a category
        return 2 * W_ELEM * p(q, 1) + 2 * W_FN32 * p(q, 6)
    elif K == OP_MATMUL:
        # a row of ncols chains of K multiply-adds, taken in vectors: one operation a term
        return W_ELEM * p(q, 7) + p(q, 7) * p(q, 8)
    elif K == OP_CLASS_STATS:
        return 2 * W_ELEM * p(q, 1) + 2 * W_FN32 * p(q, 4)
    else:
        # OP_QDA_COV: a row's d products into its class's sums, for every row of X
        return p(q, 1) * (W_ELEM + 2 * p(q, 2))


@always_inline
def _unit_work[K: Int](q: IP) -> Int:
    """The scalar operations of ONE unit of op K (x_prep/host/stage_run.mojo THE WORK), counted from the loops of its body with the
    lengths of its own words, whose list `q = [...]` stands at each unit. The bodies by op: x_prep/prims.mojo 0 .. 19, 23, 24,
    51, 52, 61, 62, 71, 76 .. 79, 86 .. 92, 101 .. 103, 140, 141, 177; x_prep/target.mojo 20 .. 22, 114 .. 118;
    x_prep/kbins.mojo 25, 26, 80, 96 .. 98; naive_bayes/nb.mojo 27 .. 35, 72, 91, 93; naive_bayes/da.mojo 36 .. 42, 81 .. 85,
    108; x_prep/transform.mojo 43 .. 48, 73 .. 75, 104 .. 106, 109 .. 113; x_prep/spline.mojo 49, 50; x_prep/iterative.mojo
    53 .. 60, 99, 100, 107, 136 .. 139; x_prep/stats.mojo 63 .. 65; x_prep/mutual_info.mojo 66 .. 70, 94, 95;
    x_prep/labels.mojo 119 .. 123, 135; x_prep/blocked.mojo 124 .. 134, 151, 162 .. 165; covariance/ 142 .. 150;
    x_prep/cat_cls2.mojo 157 .. 161; x_prep/select_blocked.mojo 166 .. 171; x_prep/pt_blocked.mojo 172 .. 176. A stage of one
    unit (36, 38, 39, 55, 56, 59, 85, 117, 121, 146, 147) runs on the calling thread whatever is said here."""
    # ---- a column of n rows: one, two or three passes, each an element op a row
    comptime if K == 5 or K == 6 or K == 8 or K == 53 or K == 66 or K == 70 or K == 71 or K == 88 or K == 96:
        return W_ELEM * p(q, 1)
    elif K == 1 or K == 16 or K == 20 or K == 40 or K == 54:
        return 2 * W_ELEM * p(q, 1)
    elif K == 86 or K == 101 or K == 106 or K == 112:
        return 3 * W_ELEM * p(q, 1)
    elif K == 63:
        return 2 * W_ELEM * p(q, 1) + W_LAW  # (the F tail of the column's ratio)
    elif K == 64:
        return 3 * W_ELEM * p(q, 1) + W_LAW
    elif K == OP_SORT_COLS:
        return sort_work(p(q, 1))
    elif K == 177:
        return p(q, 1) * (W_ELEM + 4 * log2_up(p(q, 1)))
    elif K == 21:
        return 2 * W_ELEM * p(q, 1)
    elif K == 97:
        return p(q, 1) * W_ELEM * (1 + p(q, 5))
    elif K == OP_KBINS_EDGES or K == 98:
        # the k-means strategy (3): some twenty Lloyd steps, each a distance a row and centre; the others read a quantile an edge
        comptime if K == OP_KBINS_EDGES:
            if p(q, 5) != 3:
                return W_BISECT * (1 + p(q, 4))
            return 20 * W_ELEM * p(q, 1) * (1 + p(q, 4))
        else:
            return 20 * W_ELEM * p(q, 1) * (1 + p(q, 5))
    elif K == OP_PT_FIT:
        return PT_ITERS * 2 * W_FN32 * p(q, 1)  # (a step's likelihood: two passes of a power a row)
    elif K == 95:
        return 2 * W_ELEM * p(q, 1) + W_FN32 * p(q, 4) * W_FN32  # (the table's cells: the other side's levels taken as 32)
    # ---- a row of d or K values
    elif K == 47:
        return 2 * W_ELEM * p(q, 2)
    elif K == 29 or K == 34 or K == 35 or K == 57 or K == 107 or K == 108:
        return W_ELEM * p(q, 2)
    elif K == 14:
        return 2 * W_FN32 * p(q, 2)
    elif K == 15:
        return W_ELEM * p(q, 2)
    elif K == 100:
        return 3 * W_ELEM * p(q, 2) + 4 * p(q, 2) * p(q, 2)
    elif K == OP_DENSE_CSR:
        return W_ELEM * p(q, 1)
    elif K == 164:
        return 2 * W_ELEM * p(q, 3)  # (a row's stored entries are at most its columns)
    elif K == 135:
        return W_ELEM * (1 + p(q, 2))
    elif K == 142:
        return W_ELEM * p(q, 2) if p(q, 5) == COV_ROWS_FOURTH else p(q, 2) * (W_ELEM + 4 * p(q, 2))
    elif K == OP_QDA_DEC:
        return p(q, 2) * (W_ELEM + 2 * p(q, 2))
    elif K == 26:
        return W_ELEM + 4 * p(q, 4)
    elif K == 76:
        return W_ELEM * (1 + p(q, 2) // max(p(q, 3), 1))
    elif K == 50:
        return 4 * p(q, 4) + 3 * W_ELEM * (p(q, 5) + 1) * (p(q, 5) + 1)
    elif K == 7:
        return W_ELEM + 4 * log2_up(p(q, 4))
    elif K == OP_MATMUL:
        return W_ELEM + 4 * p(q, 8)
    elif K == 114:
        return W_ELEM * (2 + p(q, 4))
    # ---- a class over d features
    elif K == 28:
        return W_FN32 * p(q, 3)
    elif K == 31:
        return (W_FN32 + W_ELEM) * p(q, 2)
    elif K == 32:
        return 2 * (W_FN32 + W_ELEM) * p(q, 3)
    elif K == 33:
        return p(q, 2) * (W_FN32 + 2 * W_ELEM + 4 * p(q, 1))
    elif K == 41:
        return p(q, 3) * (W_FN32 + 4 * p(q, 3))
    elif K == 84:
        return W_ELEM * p(q, 3)
    elif K == 81:
        return 4 * p(q, 1) * p(q, 2) * p(q, 2) + W_FN32 * p(q, 2) * p(q, 2)  # (Ledoit and Wolf's: every row's d^2 products)
    # ---- a cell or a line folded over K classes, nb blocks or CH chunks
    elif K == 27 or K == 82 or K == 116 or K == 127 or K == 128 or K == 134 or K == 163:
        return W_ELEM * (1 + p(q, 1))
    elif K == 30 or K == 65:
        comptime if K == 65:
            return W_FN32 * p(q, 1) + W_LAW
        else:
            return W_ELEM * p(q, 1) + 2 * W_FN32
    elif K == 125:
        return 2 * W_ELEM * (1 + p(q, 1))
    elif K == 130:
        return 2 * W_ELEM * (1 + p(q, 2))
    elif K == 132:
        return W_ELEM * p(q, 1) + W_FN32
    elif K == 150:
        return W_ELEM * p(q, 1)
    elif K == 83 or K == 99:
        return 3 * W_ELEM * p(q, 2) // 2
    # ---- a block's rows: ceil(n / nb)
    elif K == 124:
        return W_ELEM * _part(p(q, 1), p(q, 4))
    elif K == 126:
        return W_ELEM * _part(p(q, 1), p(q, 5))
    elif K == 129:
        return W_ELEM * _part(p(q, 1), p(q, 7))
    elif K == 131:
        return W_ELEM * _part(p(q, 1), p(q, 8))
    elif K == 162:
        return 2 * W_ELEM * _part(p(q, 1), p(q, 7)) + W_ELEM * p(q, 4)
    elif K == 165:
        return 2 * W_ELEM * _part(p(q, 1), p(q, 8)) + W_ELEM * p(q, 4)
    elif K == 133:
        return 2 * W_ELEM * p(q, 9) + 2 * p(q, 4) * p(q, 6)
    elif K == 143:
        return W_ELEM * p(q, 2)
    elif K == 166:
        return W_ELEM * _part(p(q, 1), p(q, 6))
    elif K == 168:
        return 2 * W_ELEM * _part(p(q, 1), p(q, 6))
    elif K == 170:
        return 3 * W_ELEM * _part(p(q, 1), p(q, 9))
    elif K == 172:
        return (W_FN32 + 2 * W_ELEM) * _part(p(q, 1), p(q, 10))
    elif K == 174:
        return W_ELEM * _part(p(q, 1), p(q, 8))
    elif K == 167:
        return 2 * W_ELEM * (p(q, 3) + p(q, 4)) + W_LAW
    elif K == 169:
        return 2 * W_ELEM * p(q, 2)
    elif K == 171:
        return 3 * W_ELEM * p(q, 3) + W_LAW
    elif K == 173:
        return 2 * W_ELEM * p(q, 3)
    elif K == 175:
        return W_ELEM * p(q, 1) + 2 * W_FN32
    elif K == 176:
        return W_ELEM * p(q, 10) + 4 * W_FN32
    # ---- a chunk: its rows stated (CH), or the number of the chunks
    elif K == 115:
        return W_ELEM * _part(p(q, 1), p(q, 4)) + 2 * p(q, 3)
    elif K == 118:
        return W_ELEM * _part(p(q, 1), p(q, 4))
    elif K == 120 or K == 122 or K == 123 or K == 159 or K == 160:
        return W_ELEM * p(q, 2)
    elif K == 136 or K == 137:
        return W_ELEM * p(q, 5)
    # ---- a matrix
    elif K == OP_EIGH:
        # some ten sweeps, each m^2 / 2 rotations of three lines of m
        return 128 * p(q, 1) * p(q, 1) * p(q, 1)
    elif K == COV_OP_GLASSO:
        # some ten sweeps, each a Lasso of d - 1 coordinates a column
        return 128 * p(q, 7) * p(q, 7) * p(q, 7)
    elif K == 144:
        return W_ELEM * (p(q, 1) + p(q, 1) + p(q, 4))
    elif K == 38 or K == 39:
        return 4 * p(q, 7) * p(q, 7) * (p(q, 7) + 4 * p(q, 6))
    elif K == 36:
        return 4 * p(q, 2) * (W_ELEM + p(q, 3))
    # ---- a column's few statistics, a transcendental function or two of one value
    elif K == 49:
        return 2 * W_ELEM * (p(q, 1) + p(q, 3))
    elif K == 67 or K == 73:
        return 8 * W_FN32
    elif K == 91 or K == 104:
        return 3 * W_FN32
    elif K == 110:
        return 2 * W_ELEM * p(q, 3)
    elif K == 113:
        return W_FN32 * (2 + p(q, 5))
    elif K == 93 or K == 2 or K == 43 or K == 74:
        return W_BISECT
    elif (
        K == 4 or K == 37 or K == 45 or K == 46 or K == 48 or K == 72 or K == 75 or K == 105 or K == 109 or K == 111
        or K == 119
    ):
        return W_FN32
    elif K == 161:
        return W_ELEM + 4 * p(q, 2)
    elif K == 22 or K == 139 or K == 148 or K == 158:
        return 2 * W_ELEM
    else:
        # ONE element op: 3 affine, 9 onehot, 10 i2f, 11 f2i, 12 binarize, 17 center_rows, 19 where_neg, 23 mark_missing, 24 fill,
        # 51 label_binarize, 52 scatter_ones, 58 snapshot, 60 nan_mask, 61 gather_cols, 62 var_ptp, 77 ord_inverse,
        # 78 cat_gather, 79 where_code, 80 kbins_inverse, 87 indicator, 89 remap_codes, 90 add_arrays, 92 affine_clip,
        # 102 std_scale, 103 nan_keep, 138 ii_gather, 140 hcat, 141 colblock, 145 cov_shrink_apply, 157 cat_zero; the
        # stages of one unit named above that no line prices; and the empty ids 152 .. 156
        return W_ELEM


struct _BaseUnits[K: Int](HostStageUnits):
    """Op K's units."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        _host_unit[Self.K](t, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        return _unit_work[Self.K](q)


struct _BaseGroups[K: Int](HostStageUnits):
    """Op K's groups of units (OP_TE_ENC, OP_MATMUL, OP_CLASS_STATS, OP_QDA_COV)."""

    @staticmethod
    @always_inline
    def unit(t: Int, total: Int, f: FP, q: IP):
        _host_group[Self.K](t, total, f, q)

    @staticmethod
    @always_inline
    def work(total: Int, f: FP, q: IP) -> Int:
        return _group_work[Self.K](q)


# ---------------------------------------------------------------- the stage


def base_host_stage[K: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Op K's units [0, total). `arena`, `words`: the addresses of the program's arena and of the stage's own words (a C entry, so
    that a split library's runner calls it by its address)."""
    var f = FP(unsafe_from_address=arena)
    var q = IP(unsafe_from_address=words)
    comptime if K == OP_MI_CC:
        mi_cc_host_stage(total, f, q)
    elif K == OP_MI_CD:
        mi_cd_host_stage(total, f, q)
    elif K == OP_MI_DC:
        mi_dc_host_stage(total, f, q)
    elif K == OP_SORT_COLS:
        if host_predict_task_count_work(total, total * _unit_work[K](q)) <= 1:
            # lane sc-leftovers-2: a sort stage the pool cannot split by columns (one column) splits each
            # column's sort instead (x_prep/host/sort.mojo `sort_cols_host_column`: the same words, the proof
            # there; a column under its size floor runs `sort_cols_host_unit` as before)
            for t in range(total):
                sort_cols_host_column(t, f, q)
        else:
            host_stage_run[_BaseUnits[K]](total, total, f, q)
    elif K == OP_TE_ENC or K == OP_MATMUL or K == OP_CLASS_STATS or K == OP_QDA_COV:
        var groups = _groups[K](total, q)
        if groups > 0:
            host_stage_run[_BaseGroups[K]](groups, total, f, q)
        else:
            host_stage_run[_BaseUnits[K]](total, total, f, q)
    else:
        host_stage_run[_BaseUnits[K]](total, total, f, q)
    return None


def base_stages_put[LO: Int, HI: Int](table: Int, words: Int) raises:
    """The code address of every stage of this family with an op word in [LO, HI) into its place of the `words` Int64 words at
    `table` (a split library's unit, once per process: core/split_host_stages.mojo; release stores)."""
    var at = host_stage_table_at(table, words)
    comptime for op in range(LO, HI):
        comptime if op < N_OPS:
            host_stage_put(at, op, base_host_stage[op])
