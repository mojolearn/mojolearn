# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PLANNER (lane/metrics phase C): a caller's program of units in, the
program both runners execute out. Every stage whose unit is one thread
walking all n rows (group_sort, group_sum, col_sort, wpercentile, bin_curve,
permute, col_max) is replaced by the wide stages of x_metrics/par.mojo, which return
the same bits (par.mojo's header says why for each); every other stage is
passed through. The replacement stages address SCRATCH slots past the
caller's arena (`arena_len` onward); the runners allocate arena + scratch,
and copy only the caller's arena back.

The plan is a pure function of the caller's program (never of a device, a
core count or the data), so the host and the device run the same stages.
A stage the planner cannot size (a group_sum whose OFF no earlier
group_sort wrote) runs its sequential unit unchanged.
"""
from x_metrics.common import IP, STAGE_INTS, PARAMS, LEAF
from x_metrics.par import RUN, KEY_COL, KEY_CURVE, KEY_PERM, CURVE_REC
from x_metrics.cls_epi import OP_CLS_EPI
from x_metrics.curve_out import (
    OP_CURVE_OUT, OP_CO_KEEP, OP_CO_EMIT, OP_CO_DET, CO_DET, OP_AUC_XY, OP_AX_CHUNK, OP_AX_FINAL, AX_REC,
)
from x_metrics.thresholds import OP_THRESHOLDS_FIRST, OP_THRESHOLDS_LAST  # lane w550-a6: ops 90 .. 107, passed through
from x_metrics.contingency import (
    OP_CONT_STATS, OP_CT_CELL, OP_CT_ROW, OP_CT_COL, OP_CT_ISUM, OP_CT_PAIRS, OP_CT_ENT, OP_FF_CHUNK, OP_FF_FIN,
    OP_MI_CELL, OP_EMI_CELL, CT_CH, CT_IREC, FF_REC, FF_ENT, FF_MI, FF_SUM,
)
from x_metrics.pair_list import (
    OP_PAIR_STATS, OP_SIZE_EMI, OP_PL_PLACE, OP_PL_SIZE, OP_PL_COUNT, OP_PL_SQUARE, OP_PL_CONFUSION, OP_PL_MI, OP_PL_FILL,
    OP_SE_HEAD, OP_SE_FILL, OP_SE_CELL, PL_CH,
)
from core.metrics_program_plan import PAIR_P, PAIR_E, PAIR_MI, PAIR_COUNT

# TOMBSTONE: MOJOLEARN_AFCL_P09 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 74cbc6951a.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_P09.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_AFCL_P09: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

comptime OP_GROUP_SORT = 0
comptime OP_GROUP_SUM = 1  # `group_sum64` (x_metrics/sum64.mojo); 15 .. 17 its schedule
comptime OP_COL_SORT = 4
comptime OP_WPERCENTILE = 5
comptime OP_BIN_CURVE = 7
comptime OP_PERMUTE = 10
#: ops a caller may name (bindings/mojolearn/_expansion_metrics.py `_OPS`)
comptime N_USER_OPS = 11
comptime OP_CS_HIST = 11
comptime OP_CS_SCAN_ROWS = 12
comptime OP_CS_SCAN_GROUPS = 13
comptime OP_CS_PLACE = 14
comptime OP_FOLD_LEAF = 15
comptime OP_FOLD_LEVEL = 16
comptime OP_FOLD_FINAL = 17
comptime OP_SORT_KEY = 18
comptime OP_SORT_RUNS = 19
comptime OP_SORT_MERGE = 20
comptime OP_SORT_EMIT = 21
comptime OP_CURVE_GATHER = 22
#: 23 (the curve's sequential prefix) is retired: the weighted curve runs
#: OP_CURVE_CNT/OFF/FILL as a blocked scan (lane cgr2-metrics-shap)
comptime OP_WPCT_GATHER = 24
#: 25 (wpercentile's sequential CDF) is retired: OP_WPCT_CSUM/COFF/CFILL
comptime OP_WPCT_SELECT = 26
comptime OP_CURVE_EMIT = 27
#: 28 (a word copy) is retired: the percentile's CDF is written where the caller reads it
comptime OP_CM_CHUNK = 29
comptime OP_CM_FINAL = 30
comptime OP_COL_MAX = 6
#: rows per chunk of the column maximum
comptime CM_CHUNK = 512
comptime OP_WPCT_IOTA = 31
comptime OP_CURVE_CNT = 32
comptime OP_CURVE_OFF = 33
comptime OP_CURVE_FILL = 34
comptime OP_CURVE_KEEP = 35
#: lane metrics-apple2: a caller's K-fold rows (x_metrics/split.mojo
#: fold_rows_unit) and its wide schedule (x_metrics/par.mojo fr_*)
comptime OP_FOLD_ROWS = 36
comptime OP_FR_SCATTER = 37
comptime OP_FR_CNT = 38
comptime OP_FR_OFF = 39
comptime OP_FR_FILL = 40
#: a caller's Int32 -> Int64 row words (x_metrics/split.mojo rows64_unit)
comptime OP_ROWS64 = 41
#: lane metrics-apple2: the kept points of an unweighted curve, compacted
#: (x_metrics/par.mojo ck_*; bin_curve params 12 = CF, 13 = CM)
comptime OP_CK_CNT = 42
comptime OP_CK_OFF = 43
comptime OP_CK_FILL = 44
#: slots per chunk of the curve compaction
comptime CK_CHUNK = 1024
#: a caller's StratifiedKFold row -> fold (x_metrics/split.mojo strat_codes_unit)
comptime OP_STRAT_CODES = 45
#: lane cgr2-metrics-shap: a caller's curve fold (the ROC AUC, the partial
#: AUC and the average precision sums; x_metrics/par.mojo curve_fold_unit)
#: and its wide schedule (cf_*); wpercentile's blocked weighted CDF
comptime OP_CURVE_FOLD = 46
comptime OP_CF_CHUNK = 47
comptime OP_CF_FINAL = 48
#: the label layout units (x_metrics/onehot.mojo; lane apple-fast-py2mojo-core)
comptime OP_ONEHOT = 52
comptime OP_REP_ROWS = 53
comptime OP_PAIR_COLS = 54
comptime OP_WPCT_CSUM = 49
comptime OP_WPCT_COFF = 50
comptime OP_WPCT_CFILL = 51
#: points per chunk of the curve folds
comptime CF_CHUNK = 1024
#: rows per chunk of the K-fold row partition
comptime FR_CHUNK = 1024
#: rows per chunk of the unweighted curve counts
comptime CURVE_CHUNK = 1024
#: ops 55 (cls_epi) .. 62 (cl_epi): the metric tails and scans (x_metrics/cls_epi.mojo,
#: tail.mojo, cm_epi.mojo, reg_epi.mojo, rank_epi.mojo; lane cpu2-l7-metrics), caller-named
comptime OP_LAST_TAIL = 62
#: StratifiedShuffleSplit's per-class draw counts (x_metrics/split.mojo approx_mode_unit; lane py-runtime-b)
comptime OP_APPROX_MODE = 81
#: permutation_test_score's within-group permutation (x_metrics/split.mojo group_take_unit,
#: take_rows64_unit; lane ne2-b-search-workers)
comptime OP_GROUP_TAKE = 85
comptime OP_TAKE_ROWS64 = 86
#: one StratifiedShuffleSplit split as one program (x_metrics/split.mojo permute_drawn_unit,
#: strat_take_unit; lane ne2-b-search-workers)
comptime OP_PERMUTE_DRAWN = 87
comptime OP_STRAT_TAKE = 88
#: StratifiedKFold's first-seen codes inside the fold program (x_metrics/split.mojo
#: gather_i32_unit; lane vdf-scope-split)
comptime OP_GATHER_I32 = 89
#: a side's labels coded inside the program that reads them (x_metrics/split.mojo value_code_unit, as_float_unit,
#: column_code_unit), chosen columns of a block of answers (column_take_unit) and numbers coded by a curve stage's distinct
#: ones (rank_code_unit), the class each row of scores names (largest_code_unit) and a probability's logarithm
#: (log_word_unit): 108 .. 114
comptime OP_VALUE_CODE = 108
comptime OP_LOG_WORD = 114


@always_inline
def is_user_op(op: Int) -> Bool:
    """An op a caller may name: 0..N_USER_OPS-1, fold_rows, rows64, strat_codes, curve_fold and the
    label layout units onehot, rep_rows and pair_cols."""
    return ((op >= 0 and op < N_USER_OPS) or op == OP_FOLD_ROWS or op == OP_ROWS64 or op == OP_STRAT_CODES
            or op == OP_CURVE_FOLD or op == OP_ONEHOT or op == OP_REP_ROWS or op == OP_PAIR_COLS
            or (op >= OP_CLS_EPI and op <= OP_LAST_TAIL) or op == OP_CURVE_OUT or op == OP_AUC_XY or op == OP_CONT_STATS or op == OP_APPROX_MODE
            or op == OP_GROUP_TAKE or op == OP_TAKE_ROWS64 or op == OP_PERMUTE_DRAWN or op == OP_STRAT_TAKE
            or op == OP_PAIR_STATS or op == OP_SIZE_EMI
            or op == OP_GATHER_I32 or (op >= OP_VALUE_CODE and op <= OP_LOG_WORD) or (op >= OP_THRESHOLDS_FIRST and op <= OP_THRESHOLDS_LAST))
#: the chunk length the counting sort aims for, and the bound on its
#: (groups x chunks) count table
comptime CS_CHUNK = 256
comptime CS_TABLE = 1 << 22
comptime ARENA_BOUND = 2147483647


struct Plan(Movable):
    var rows: List[Int32]
    var stages: Int
    var size: Int
    #: OFF offset -> rows n, for each group_sort planned so far
    var off_at: List[Int]
    var off_n: List[Int]

    def __init__(out self, arena_len: Int):
        self.rows = List[Int32]()
        self.stages = 0
        self.size = arena_len
        self.off_at = List[Int]()
        self.off_n = List[Int]()

    def alloc(mut self, k: Int) -> Int:
        var off = self.size
        self.size += k if k > 0 else 0
        return off

    def emit(mut self, op: Int, total: Int, params: List[Int]):
        self.rows.append(Int32(op))
        self.rows.append(Int32(total))
        for i in range(PARAMS):
            self.rows.append(Int32(params[i]) if i < len(params) else Int32(0))
        self.stages += 1

    def copy_stage(mut self, q: IP, s: Int):
        for k in range(STAGE_INTS):
            self.rows.append(q.unsafe_load(s * STAGE_INTS + k))
        self.stages += 1

    def fits(self, extra: Int) -> Bool:
        return self.size + extra <= ARENA_BOUND

    def rows_of(self, off: Int) -> Int:
        var i = len(self.off_at) - 1
        while i >= 0:
            if self.off_at[i] == off:
                return self.off_n[i]
            i -= 1
        return -1

    def sort(mut self, mode: Int, n: Int, P: Int, a0: Int, a1: Int, a2: Int) -> Int:
        """Key, run and merge stages sorting P problems of n rows; returns
        the buffer (KH, KL, IX at B, B+N, B+2N) holding the sorted result."""
        var N = P * n
        var b0 = self.alloc(3 * N)
        var b1 = self.alloc(3 * N)
        self.emit(OP_SORT_KEY, N, [mode, n, b0, N, a0, a1, a2])
        self.emit(OP_SORT_RUNS, P * ((n + RUN - 1) // RUN), [n, b0, N])
        var src = b0
        var dst = b1
        var w = RUN
        while w < n:
            self.emit(OP_SORT_MERGE, N, [n, w, src, dst, N])
            var tmp = src
            src = dst
            dst = tmp
            w *= 2
        return src


@always_inline
def _a(r: IP, k: Int) -> Int:
    return Int(r.unsafe_load(2 + k))


def _plan_keep(mut pl: Plan, r: IP, n: Int, total: Int):
    """bin_curve params 10 and 11 (lane metrics-apple): with KEEP (10) and
    the flag (11) == 1, the collinear-drop flags of every slot follow the
    curve (x_metrics/par.mojo curve_keep_unit; weighted curves too, lane
    cgr2-metrics-shap)."""
    if _a(r, 11) == 1 and n > 0:
        pl.emit(OP_CURVE_KEEP, n * total, [n, _a(r, 6), _a(r, 7), _a(r, 9), _a(r, 10)])
        # params 12, 13 (lane metrics-apple2): CF > 0 = the kept slots'
        # fps and tps (binary64) and threshold words, in order, at CF + 2 p n,
        # CF + 2N + 2 p n and CF + 4N + p n, and their count at CM + p
        var CF = _a(r, 12)
        var C = (n + CK_CHUNK - 1) // CK_CHUNK
        if CF > 0 and pl.fits(C * total):
            var S = pl.alloc(C * total)
            pl.emit(OP_CK_CNT, C * total, [n, _a(r, 10), _a(r, 9), S, C, CK_CHUNK])
            pl.emit(OP_CK_OFF, total, [S, C, _a(r, 13)])
            pl.emit(OP_CK_FILL, C * total, [n, _a(r, 10), _a(r, 9), S, C, CK_CHUNK,
                                            _a(r, 6), _a(r, 7), _a(r, 8), CF, n * total])


def _plan_curve_out(mut pl: Plan, r: IP, total: Int) raises:
    """curve_out (lane cpu4-python, x_metrics/curve_out.mojo): q = [kind, n,
    FPS, TPS, THR, CNT, DROP, OUT, LEN], one problem. DROP (precision-recall
    and DET): the drop rule's flags (co_keep), then the curve compaction
    (ck_cnt, ck_off, ck_fill) into scratch; DET: its slice (co_det); then
    one co_emit unit per output index."""
    var kind = _a(r, 0)
    var n = _a(r, 1)
    if total != 1 or n <= 0:
        raise Error("x_metrics: curve_out takes one problem of at least one point")
    var fps = _a(r, 2)
    var tps = _a(r, 3)
    var thr = _a(r, 4)
    var cnt = _a(r, 5)
    var C = (n + CK_CHUNK - 1) // CK_CHUNK
    if not pl.fits(n + C + 5 * n + 2):
        raise Error("x_metrics: curve_out exceeds the arena bound")
    if _a(r, 6) != 0:
        var KEEP = pl.alloc(n)
        var S = pl.alloc(C)
        var CF = pl.alloc(5 * n)
        var CM = pl.alloc(1)
        pl.emit(OP_CO_KEEP, n, [n, tps, cnt, KEEP])
        pl.emit(OP_CK_CNT, C, [n, KEEP, cnt, S, C, CK_CHUNK])
        pl.emit(OP_CK_OFF, 1, [S, C, CM])
        pl.emit(OP_CK_FILL, C, [n, KEEP, cnt, S, C, CK_CHUNK, fps, tps, thr, CF, n])
        fps = CF
        tps = CF + 2 * n
        thr = CF + 4 * n
        cnt = CM
    var B = pl.alloc(1)
    if kind == CO_DET:
        pl.emit(OP_CO_DET, 1, [fps, tps, cnt, _a(r, 8), B])
    pl.emit(OP_CO_EMIT, n + 1, [kind, n, fps, tps, thr, cnt, _a(r, 7), _a(r, 8), B])


def _plan_ff(mut pl: Plan, src: Int, m: Int, dst: Int, mode: Int, x: Int):
    """The float-float fold of m records at src (x_metrics/contingency.mojo
    ff_chunk, ff_fin) into the binary64 at dst."""
    var NC = (m + CT_CH - 1) // CT_CH
    var S = pl.alloc(FF_REC * NC)
    if NC > 0:
        pl.emit(OP_FF_CHUNK, NC, [src, m, S, CT_CH, NC])
    pl.emit(OP_FF_FIN, 1, [S, NC, dst, mode, x])


def _plan_cont_stats(mut pl: Plan, r: IP, total: Int) raises:
    """cont_stats (lane cpu4-python, x_metrics/contingency.mojo): q = [OFF,
    ka, kb, kk, EPS, C, F, R, K, P, E, MI, EMI, n], one problem."""
    var ka = _a(r, 1)
    var kb = _a(r, 2)
    var n = _a(r, 13)
    if total != 1 or ka < 0 or kb < 0 or _a(r, 3) < ka or _a(r, 3) < kb:
        raise Error("x_metrics: cont_stats sizes")
    var m = ka * kb
    var NI = (max(max(ka, kb), 1) + CT_CH - 1) // CT_CH
    if not pl.fits(2 * ka + CT_IREC * NI + FF_REC * (ka + kb + 2 * m) + 4 * FF_REC * (NI + m // CT_CH + 4)):
        raise Error("x_metrics: cont_stats exceeds the arena bound")
    var C = _a(r, 5)
    var R = _a(r, 7)
    var K = _a(r, 8)
    var SQ = pl.alloc(2 * ka)
    pl.emit(OP_CT_CELL, m, [_a(r, 0), kb, _a(r, 3), _a(r, 4), C, _a(r, 6), ka])
    pl.emit(OP_CT_ROW, ka, [C, ka, kb, R, SQ])
    pl.emit(OP_CT_COL, kb, [C, ka, kb, K])
    var S = pl.alloc(CT_IREC * NI)
    pl.emit(OP_CT_ISUM, NI, [R, K, SQ, ka, kb, S, CT_CH, NI])
    pl.emit(OP_CT_PAIRS, 1, [S, NI, n, _a(r, 9)])
    var T = pl.alloc(FF_REC * (ka + kb))
    pl.emit(OP_CT_ENT, ka + kb, [R, K, ka, kb, n, T])
    var E = _a(r, 10)
    _plan_ff(pl, T, ka, E, FF_ENT, n)
    _plan_ff(pl, T + FF_REC * ka, kb, E + 2, FF_ENT, n)
    if _a(r, 11) >= 0:
        var TM = pl.alloc(FF_REC * m)
        pl.emit(OP_MI_CELL, m, [C, R, K, ka, kb, n, TM])
        _plan_ff(pl, TM, m, _a(r, 11), FF_MI, 1 if (ka == 1 or kb == 1) else 0)
    if _a(r, 12) >= 0:
        var TE = pl.alloc(FF_REC * m)
        pl.emit(OP_EMI_CELL, m, [R, K, ka, kb, n, TE])
        _plan_ff(pl, TE, m, _a(r, 12), FF_SUM, 0)


def _plan_pair_stats(mut pl: Plan, r: IP, total: Int) raises:
    """pair_stats (x_metrics/pair_list.mojo): q = [A, B, OFFA, OFFB, ORDA, ORDB, n, ka, kb, OUT, MI, LIST], one problem."""
    var n = _a(r, 6)
    var ka = _a(r, 7)
    var kb = _a(r, 8)
    if total != 1 or n <= 0 or ka <= 0 or kb <= 0:
        raise Error("x_metrics: pair_stats sizes")
    var OUT = _a(r, 9)
    var NI = (max(ka, kb) + CT_CH - 1) // CT_CH
    var NC = (n + PL_CH - 1) // PL_CH
    var m = n if _a(r, 10) != 0 else 0
    if not pl.fits(3 * n + 1 + 2 * (ka + kb) + CT_IREC * NI + 3 * NC + FF_REC * (ka + kb + m)
                   + 2 * FF_REC * (NI + NC + 2)):
        raise Error("mojolearn metrics: the problem exceeds the Int32 arena bound")
    var AA = pl.alloc(n)
    var BB = pl.alloc(n)
    var V = pl.alloc(n)
    var NW = pl.alloc(1)
    pl.emit(OP_PL_PLACE, n, [_a(r, 0), _a(r, 1), _a(r, 4), _a(r, 5), AA, BB, NW, n])
    pl.emit(OP_PL_COUNT, n, [AA, BB, _a(r, 2), V])
    var R = pl.alloc(2 * ka)
    var K = pl.alloc(2 * kb)
    pl.emit(OP_PL_SIZE, ka, [_a(r, 2), R])
    pl.emit(OP_PL_SIZE, kb, [_a(r, 3), K])
    var S = pl.alloc(CT_IREC * NI)
    var SV = pl.alloc(2 * NC)
    pl.emit(OP_CT_ISUM, NI, [R, K, R, ka, kb, S, CT_CH, NI])  # (its third sum, of R's words, is not read)
    pl.emit(OP_PL_SQUARE, NC, [V, n, SV, PL_CH])
    pl.emit(OP_PL_CONFUSION, 1, [S, NI, SV, NC, n, OUT + PAIR_P])
    var T = pl.alloc(FF_REC * (ka + kb))
    pl.emit(OP_CT_ENT, ka + kb, [R, K, ka, kb, n, T])
    _plan_ff(pl, T, ka, OUT + PAIR_E, FF_ENT, n)
    _plan_ff(pl, T + FF_REC * ka, kb, OUT + PAIR_E + 2, FF_ENT, n)
    if m > 0:
        var TM = pl.alloc(FF_REC * n)
        pl.emit(OP_PL_MI, n, [V, AA, BB, R, K, n, TM])
        _plan_ff(pl, TM, n, OUT + PAIR_MI, FF_MI, 1 if (ka == 1 or kb == 1) else 0)
    if _a(r, 11) >= 0:
        var SL = pl.alloc(NC)
        pl.emit(OP_CK_CNT, NC, [n, V, NW, SL, NC, PL_CH])
        pl.emit(OP_CK_OFF, 1, [SL, NC, OUT + PAIR_COUNT])
        pl.emit(OP_PL_FILL, NC, [V, AA, BB, SL, PL_CH, n, _a(r, 11)])


def _plan_size_emi(mut pl: Plan, r: IP, total: Int) raises:
    """size_emi (x_metrics/pair_list.mojo): q = [SZA, ORDA, OFFA, ka, SZB, ORDB, OFFB, kb, n, OUT, W], one problem."""
    var W = _a(r, 10)
    if total != 1 or W <= 0 or W * W > ARENA_BOUND // FF_REC:
        raise Error("mojolearn metrics: the problem exceeds the Int32 arena bound")
    var D: Array[Int, 2] = [0, 0]
    var M: Array[Int, 2] = [0, 0]
    for side in range(2):  # small-loop(the two sides)
        var k = _a(r, 4 * side + 3)
        var NC = (k + PL_CH - 1) // PL_CH
        if k <= 0 or not pl.fits(k + NC + 2 * W + 2):
            raise Error("mojolearn metrics: the problem exceeds the Int32 arena bound")
        var KEEP = pl.alloc(k)
        var S = pl.alloc(NC)
        var NW = pl.alloc(1)
        M[side] = pl.alloc(1)
        D[side] = pl.alloc(2 * W)
        pl.emit(OP_SE_HEAD, k, [_a(r, 4 * side), _a(r, 4 * side + 1), _a(r, 4 * side + 2), KEEP, k, NW])
        pl.emit(OP_CK_CNT, NC, [k, KEEP, NW, S, NC, PL_CH])
        pl.emit(OP_CK_OFF, 1, [S, NC, M[side]])
        pl.emit(OP_SE_FILL, NC, [_a(r, 4 * side), _a(r, 4 * side + 1), KEEP, S, PL_CH, k, D[side], W])
    if not pl.fits(FF_REC * (W * W + W * W // CT_CH + 1)):
        raise Error("mojolearn metrics: the problem exceeds the Int32 arena bound")
    var T = pl.alloc(FF_REC * W * W)
    pl.emit(OP_SE_CELL, W * W, [D[0], M[0], D[1], M[1], W, _a(r, 8), T])
    _plan_ff(pl, T, W * W, _a(r, 9), FF_SUM, 0)


def plan_program(q: IP, stages: Int, arena_len: Int) raises -> Plan:
    var pl = Plan(arena_len)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C05_PHASE_SCRATCH (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 890e449c3d.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C05_PHASE_SCRATCH.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
    for s in range(stages):
        var r = q.unsafe_offset(s * STAGE_INTS)
        var op = Int(r.unsafe_load(0))
        var total = Int(r.unsafe_load(1))
        if not is_user_op(op):
            raise Error(String("x_metrics: unknown op ", op))
        if total <= 0:
            pl.copy_stage(q, s)
            continue
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C09_REG_BUNDLE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 0e0c18d8e0.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C09_REG_BUNDLE.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
        if op == OP_GROUP_SORT:
            var K = _a(r, 0)
            var n = _a(r, 1)
            var m = _a(r, 2)
            var OFF = _a(r, 3)
            var ORD = _a(r, 4)
            var C = (n + CS_CHUNK - 1) // CS_CHUNK
            var cap = CS_TABLE // (m + 1)
            if cap < 1:
                cap = 1
            if C > cap:
                C = cap
            # TOMBSTONE: MOJOLEARN_CLASSICAL_C12_SPARSE_COUNTS (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 767961776e.
            # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C12_SPARSE_COUNTS.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
            if n <= 0 or m <= 0 or C < 1 or not pl.fits(m * C + m):
                pl.copy_stage(q, s)
                continue
            var CH = (n + C - 1) // C
            C = (n + CH - 1) // CH
            var H = pl.alloc(m * C)
            var GT = pl.alloc(m)
            pl.emit(OP_CS_HIST, C, [K, n, m, H, C, CH])
            pl.emit(OP_CS_SCAN_ROWS, m, [H, C, GT])
            pl.emit(OP_CS_SCAN_GROUPS, 1, [GT, m, OFF])
            pl.emit(OP_CS_PLACE, C, [K, n, m, H, C, CH, OFF, ORD])
            pl.off_at.append(OFF)
            pl.off_n.append(n)
        elif op == OP_GROUP_SUM:
            var OFF = _a(r, 0)
            var V = _a(r, 2)
            var W = _a(r, 4)
            var D = _a(r, 6)
            var n = pl.rows_of(OFF)
            if n < 0 or D <= 0 or (V < 0 and W < 0):
                pl.copy_stage(q, s)
                continue
            var m = total // D
            var NS = (n // LEAF + m + 1) * D
            if not pl.fits(2 * NS):
                pl.copy_stage(q, s)
                continue
            var S = pl.alloc(2 * NS)  # (a binary64 a slot)
            pl.emit(OP_FOLD_LEAF, NS, [OFF, _a(r, 1), V, _a(r, 3), W, S, D, m])
            var full = n // LEAF
            var j = 0
            while (2 << j) <= full:
                pl.emit(OP_FOLD_LEVEL, NS, [OFF, S, D, m, j])
                j += 1
            pl.emit(OP_FOLD_FINAL, total, [OFF, S, D, _a(r, 5)])
        elif op == OP_COL_SORT:
            var V = _a(r, 0)
            var n = _a(r, 1)
            var D = _a(r, 2)
            if n <= 1 or not pl.fits(6 * n * total):
                pl.copy_stage(q, s)
                continue
            var B = pl.sort(KEY_COL, n, total, V, D, 0)
            pl.emit(OP_SORT_EMIT, n * total, [B, n * total, _a(r, 3)])
        elif op == OP_WPERCENTILE:
            var n = _a(r, 1)
            var WC = (n + CURVE_CHUNK - 1) // CURVE_CHUNK
            var N = n * total
            if n <= 0 or not pl.fits(N + 2 * WC * total):
                pl.copy_stage(q, s)
                continue
            # the CDF, a binary64 a row, straight into the caller's CDF words
            if _a(r, 4) < 0:
                pl.emit(OP_WPCT_IOTA, N, [n, _a(r, 8)])
            else:
                # the blocked weighted CDF (x_metrics/par.mojo wpct_c*)
                var G = pl.alloc(N)
                pl.emit(OP_WPCT_GATHER, N, [n, _a(r, 3), _a(r, 4), G])
                var S = pl.alloc(2 * WC * total)
                pl.emit(OP_WPCT_CSUM, WC * total, [n, G, S, WC, CURVE_CHUNK])
                pl.emit(OP_WPCT_COFF, total, [S, WC])
                pl.emit(OP_WPCT_CFILL, WC * total, [n, G, _a(r, 8), S, WC, CURVE_CHUNK])
            var sel = List[Int]()
            for k in range(9):
                sel.append(_a(r, k))
            pl.emit(OP_WPCT_SELECT, total, sel)
        elif op == OP_BIN_CURVE:
            var n = _a(r, 4)
            if n <= 1 or not pl.fits(14 * n * total + total + 5 * total * ((n + CURVE_CHUNK - 1) // CURVE_CHUNK)):
                pl.copy_stage(q, s)
                _plan_keep(pl, r, n, total)
                continue
            var N = n * total
            var B = pl.sort(KEY_CURVE, n, total, _a(r, 0), _a(r, 1), _a(r, 3))
            # N words each: flag, weight, score, slot; 2N each: TP, FP (binary64); then a slot count a problem
            var G = pl.alloc(8 * N + total)
            pl.emit(OP_CURVE_GATHER, N, [n, B, N, _a(r, 0), _a(r, 1), _a(r, 2), _a(r, 3), G, _a(r, 5)])
            var C = (n + CURVE_CHUNK - 1) // CURVE_CHUNK
            var S = pl.alloc(CURVE_REC * C * total)
            # integer counts unweighted, the blocked binary64 scan weighted (W = param 6)
            pl.emit(OP_CURVE_CNT, C * total, [n, G, N, S, C, CURVE_CHUNK, _a(r, 3)])
            pl.emit(OP_CURVE_OFF, total, [G, N, S, C, _a(r, 3)])
            pl.emit(OP_CURVE_FILL, C * total, [n, G, N, S, C, CURVE_CHUNK, _a(r, 3)])
            pl.emit(OP_CURVE_EMIT, N, [n, G, N, _a(r, 6), _a(r, 7), _a(r, 8), _a(r, 9)])
            _plan_keep(pl, r, n, total)
            # TOMBSTONE: MOJOLEARN_CLASSICAL_C10_RANK_REUSE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 33145e49d6.
            # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C10_RANK_REUSE.expdel2-09-base.patch; record in docs/TOMBSTONES.md.
        elif op == OP_PERMUTE:
            var n = _a(r, 0)
            if n <= 1 or not pl.fits(6 * n):
                pl.copy_stage(q, s)
                continue
            var B = pl.sort(KEY_PERM, n, 1, _a(r, 2), _a(r, 3), 0)
            pl.emit(OP_SORT_EMIT, n, [B, n, _a(r, 1)])
        elif op == OP_COL_MAX:
            var V = _a(r, 0)
            var n = _a(r, 1)
            var D = _a(r, 2)
            var C = (n + CM_CHUNK - 1) // CM_CHUNK
            if n <= 1 or D != total or not pl.fits(2 * C * total):
                pl.copy_stage(q, s)
                continue
            var S = pl.alloc(2 * C * total)
            pl.emit(OP_CM_CHUNK, C * total, [V, n, D, S, C, CM_CHUNK])
            pl.emit(OP_CM_FINAL, total, [V, D, S, C, _a(r, 3)])
        elif op == OP_CURVE_FOLD:
            # q = [n, FPS, TPS, CNT, OUT, mode, MLO, MHI, CH]; total = problems
            var n = _a(r, 0)
            var CH = _a(r, 8)
            if n <= 0 or CH < 1:
                pl.copy_stage(q, s)
                continue
            var C = (n + CH - 1) // CH
            if not pl.fits(3 * C * total):
                pl.copy_stage(q, s)
                continue
            var S = pl.alloc(3 * C * total)
            pl.emit(OP_CF_CHUNK, C * total, [n, _a(r, 1), _a(r, 2), _a(r, 3), S, C, CH, _a(r, 5), _a(r, 6), _a(r, 7)])
            pl.emit(OP_CF_FINAL, total, [n, _a(r, 1), _a(r, 2), _a(r, 3), S, C, _a(r, 4), _a(r, 5)])
        elif op == OP_FOLD_ROWS:
            var n = _a(r, 0)
            var K = _a(r, 1)
            var C = (n + FR_CHUNK - 1) // FR_CHUNK
            if n <= 1 or K < 1 or total != 1 or not pl.fits(K * C):
                pl.copy_stage(q, s)
                continue
            var S = pl.alloc(K * C)
            if _a(r, 3) >= 0:
                pl.emit(OP_FR_SCATTER, n, [n, K, _a(r, 2), _a(r, 3)])
            pl.emit(OP_FR_CNT, K * C, [n, K, _a(r, 2), S, C, FR_CHUNK])
            pl.emit(OP_FR_OFF, K, [S, C, _a(r, 5)])
            pl.emit(OP_FR_FILL, K * C, [n, K, _a(r, 2), S, C, FR_CHUNK, _a(r, 4), _a(r, 5)])
        elif op == OP_CURVE_OUT:
            _plan_curve_out(pl, r, total)
        elif op == OP_CONT_STATS:
            _plan_cont_stats(pl, r, total)
        elif op == OP_PAIR_STATS:
            _plan_pair_stats(pl, r, total)
        elif op == OP_SIZE_EMI:
            _plan_size_emi(pl, r, total)
        elif op == OP_AUC_XY:
            # q = [n, X, Y, OUT, CH] (lane cpu4-python, x_metrics/curve_out.mojo)
            var n = _a(r, 0)
            var CH = _a(r, 4)
            if total != 1 or n < 2 or CH < 1:
                raise Error("x_metrics: auc_xy takes one problem of at least 2 points")
            var C = (n + CH - 1) // CH
            if not pl.fits(AX_REC * C):
                raise Error("x_metrics: auc_xy exceeds the arena bound")
            var S = pl.alloc(AX_REC * C)
            pl.emit(OP_AX_CHUNK, C, [n, _a(r, 1), _a(r, 2), S, C, CH])
            pl.emit(OP_AX_FINAL, 1, [S, C, _a(r, 3)])
        else:
            pl.copy_stage(q, s)
    return pl^
