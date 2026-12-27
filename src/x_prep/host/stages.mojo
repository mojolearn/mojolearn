# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE OP WORD'S STAGE ON THE HOST (out of x_prep/host/program.mojo unchanged, lane w860, 2026-12-25): `host_stage[K]` runs the
units of kind K, on the calling thread or as contiguous ranges across the pool (x_prep/host/program.mojo THE THREAD SPLIT).

WHAT IT COSTS TO COMPILE. An instance unrolls its family's whole dispatch (`_host_unit` below, then x_prep/units.mojo `run_unit` or
x_prep/stats_units.mojo `run_st_unit`: hundreds of `comptime if` an instance) twice, for the calling thread's loop and the
tasks'. 1,212 instances in one module peaked at 56 GiB of compiler memory, so a split library compiles them by ranges of op
words in its own stack units (`host_stages_put`, core/host_stage_ranges.mojo); the single library's dispatch
(x_prep/host/seam_stages.mojo) names them all."""
from std.atomic import Atomic, Ordering
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_stage_ranges import HOST_STAGE_WORDS, HostStageCall
from core.special_tails_eval import dist_discrete, ST_DISC_LAST
from x_prep.common import FP, IP, p
from x_prep.units import N_OPS, run_unit
from x_prep.py2mojo import P2M_BASE, P2M_N, run_p2m_unit
from x_prep.fam2 import F2_BASE, F2_N, run_f2_unit
from x_prep.func_special import se_served
from x_prep.markers import SC_BASE, SC_N, run_sc_unit
from x_prep.sc_prep import SP_BASE, SP_N, run_sp_unit
from core.prep_stage_words import ST_BASE, ST_N
from x_prep.stats_units import run_st_unit
from x_prep.stats_ktests import SK_BLOCK, SK_DIST_PPF
from x_prep.stats_nulls import (
    SN_BOUNDED, SN_CENTRE, SN_MASK, SN_NEAR_END, SN_PLACE, SN_RANK, SN_TAKE, SN_UNIFORM, SN_WEIGHTS,
)
from x_prep.stats_fit_bounds import FB_FOLD, FB_MOVE, FB_PLACE, FB_ROW, FB_SPREAD, FB_TAKE, FB_TRIAL
from x_prep.stage_split import (
    STAGE_CENSORED, STAGE_FUNCTION_COUNT, STAGE_FUNCTIONS, STAGE_ROW_COUNT, STAGE_ROWS, STAGE_WORDS, check_stage_kinds,
)
from x_prep.host.sort import sort_cols_host_unit, sort_cols_host_column
from x_prep.host.power import pt_fit_host_unit
from x_prep.host.rr_eigh_host import IDN_RR_EIGH, eigh_rr_host_unit
from x_prep.kbins import kbins_edges
from x_prep.host.target import te_enc_host_groups, te_enc_host_group
from x_prep.host.mutual_info import mi_cc_host_stage, mi_cd_host_stage, mi_dc_host_stage
from x_prep.host.dense import (
    matmul_host_groups, matmul_host_row, class_stats_host_groups, class_stats_host_col,
    qda_cov_host_groups, qda_cov_host_row, qda_dec_host_unit,
)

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
    elif K >= ST_BASE:
        # lane stats-kit-1 (x_prep/stats_tests.mojo); above every other range
        run_st_unit[K](t, f, q)
    elif K >= SP_BASE:
        # lane sc-prep-1 (x_prep/sc_prep.mojo); above every other range
        run_sp_unit[K](t, f, q)
    elif K >= SC_BASE:
        # lane sc-stats-1 (x_prep/markers.mojo)
        run_sc_unit[K](t, f, q)
    elif K >= F2_BASE:
        # lane fam2-prep-metrics (x_prep/fam2.mojo)
        run_f2_unit[K](t, f, q)
    elif K >= P2M_BASE:
        run_p2m_unit[K](t, f, q)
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


@always_inline
def _host_item[K: Int](t: Int, grouped: Bool, total: Int, f: FP, q: IP):
    if grouped:
        _host_group[K](t, total, f, q)
    else:
        _host_unit[K](t, f, q)


#: Lane perf-small-fixes (2026-11-06): the per-op work table of the host
#: split. `_unit_work[K]()` is the scalar element operations ONE unit of op K
#: costs (a load, an arithmetic step and a store each count one), or 0 when
#: the unit carries an inner loop whose length lives in its stage words (a
#: column reduction, a sort, a row softmax, a grouped stage): 0 means
#: unknown, and `host_grain_cap` then leaves the task count as it was.
#: Listed are only the ops whose unit is ONE output element with no loop
#: inside it (each body read in x_prep/prims.mojo, transform.mojo,
#: iterative.mojo, kbins.mojo, naive_bayes/nb.mojo): an element op is about
#: eight scalar steps (index arithmetic, two to four loads, a compare or
#: two, one store); a transcendental per element (log, the Yeo-Johnson /
#: Box-Cox power and its inverse) about 32; the quantile maps search their
#: column's quantiles twice by bisection, 2 * log2(nq) steps of about four
#: operations, which stays under 64 for every nq up to 256 and is taken as
#: 64. The weights are cost estimates, never a shape: with
#: HOST_MIN_TASK_WORK = 2^19 (lane host-par, the measured dispatch) an
#: element op of weight 8 runs inline below about 128k elements and gets one
#: task per 64k elements above it, on every shape.
#: Every op here is a stage of independent units (each unit writes only its
#: own outputs, the device contract above), so the task count moves no bit
#: and no fold partition depends on it.
comptime _ELEM_WORK = 8
comptime _TRANSCENDENTAL_WORK = 32
comptime _QUANTILE_WORK = 64
comptime _SPECIAL_WORK = 256
#: One log density, distribution function or spacing of a distribution at one value, in binary64 words: a logarithm or a
#: tail of some twenty double operations, each of tens of integer steps (lane w944).
comptime _LAW_WORK = 2048


@always_inline
def _unit_work[K: Int]() -> Int:
    # element ops: 3 affine, 92 affine_clip, 10 i2f, 11 f2i, 12 binarize, 19 where_neg,
    # 23 mark_missing, 24 fill, 51 label_binarize, 60 nan_mask,
    # 61 gather_cols, 77 ord_inverse, 78 cat_gather, 79 where_code,
    # 80 kbins_inverse, 87 indicator, 89 remap_codes, 90 add_arrays,
    # 102 std_scale, 103 nan_keep, 140 hcat, 141 colblock.
    comptime if (
        K == 3 or K == 92 or K == 10 or K == 11 or K == 12 or K == 19 or K == 23
        or K == 24 or K == 51 or K == 60 or K == 61 or K == 77 or K == 78
        or K == 79 or K == 80 or K == 87 or K == 89 or K == 90 or K == 102
        or K == 103 or K == 140 or K == 141
    ):
        return _ELEM_WORK
    # per-element transcendental: 45 pt_apply, 72 log, 75 pt_inverse.
    elif K == 45 or K == 72 or K == 75:
        return _TRANSCENDENTAL_WORK
    # per-element bisection: 43 qt_apply, 74 qt_inverse.
    elif K == 43 or K == 74:
        return _QUANTILE_WORK
    # one elementwise special function of one value (audit w760; core/special_elem_entry.mojo's own weight)
    elif K >= STAGE_FUNCTIONS and K < STAGE_FUNCTIONS + STAGE_FUNCTION_COUNT:
        return _SPECIAL_WORK
    # lane w944: a word pair moved, tested or scaled (x_prep/stats_nulls.mojo), one place of a population (FB_MOVE)
    elif (
        K == SN_MASK or K == SN_PLACE or K == SN_TAKE or K == SN_WEIGHTS or K == SN_NEAR_END
        or K == SN_BOUNDED + FB_MOVE
    ):
        return _ELEM_WORK
    # a few binary64 operations, a drawn number, or two bisections over a sorted line
    elif K == SN_CENTRE or K == SN_UNIFORM or K == SN_RANK or K == SN_BOUNDED + FB_PLACE:
        return _SPECIAL_WORK
    # one member's trial, row or judgement over the parameters of a distribution (at most a handful), one chunk of a
    # population's folds
    elif (
        K == SN_BOUNDED + FB_TRIAL or K == SN_BOUNDED + FB_ROW or K == SN_BOUNDED + FB_TAKE
        or K == SN_BOUNDED + FB_FOLD or K == SN_BOUNDED + FB_SPREAD
    ):
        return 2 * _LAW_WORK
    else:
        return 0


@always_inline
def _block_work[K: Int](q: IP) -> Int:
    """The scalar operations of one unit whose length is a word of its stage, read once a stage (0: not known): a
    distribution over a block of a sample (`run_sk_unit`'s op words SK_DIST + d, q = [.., n, .., kind])."""
    comptime if K >= STAGE_ROWS and K < STAGE_ROWS + STAGE_ROW_COUNT:
        if p(q, 6) == SK_DIST_PPF:  # one quantile, an iteration over the distribution function
            return 64 * _LAW_WORK
        return min(p(q, 1), SK_BLOCK) * _LAW_WORK
    else:
        return 0


def host_stage[K: Int](total: Int, arena: Int, words: Int) abi("C") -> NoneType:
    """Items [0, items) of one stage: serially on the calling thread when one
    task covers them, else contiguous ranges across the pool. `arena`, `words`: the addresses of the program's arena and of
    the stage's own words (a C entry, so that a split library's runner calls it by its address)."""
    var f = FP(unsafe_from_address=arena)
    var q = IP(unsafe_from_address=words)
    comptime if K == OP_MI_CC:
        mi_cc_host_stage(total, f, q)
        return None
    elif K == OP_MI_CD:
        mi_cd_host_stage(total, f, q)
        return None
    elif K == OP_MI_DC:
        mi_dc_host_stage(total, f, q)
        return None
    var groups = _groups[K](total, q)
    var grouped = groups > 0
    var items = groups if grouped else total
    # Row-independent stage: a small one runs on the calling thread (the per-op work table above; a grouped stage and a
    # unit whose loop is not known give 0, no floor).
    var each = 0
    if not grouped:
        each = _unit_work[K]()
        if each == 0:
            each = _block_work[K](q)
    var tasks = host_predict_task_count_work(items, items * each)
    if tasks <= 1:
        comptime if K == OP_SORT_COLS:
            # lane sc-leftovers-2: a sort stage the pool cannot split by columns (one column) splits each
            # column's sort instead (x_prep/host/sort.mojo `sort_cols_host_column`: the same words, the proof
            # there; a column under its size floor runs `sort_cols_host_unit` as before)
            for t in range(items):
                sort_cols_host_column(t, f, q)
            return None
        for t in range(items):
            _host_item[K](t, grouped, total, f, q)
        return None
    var chunk = host_predict_chunk(items, tasks)

    def body(c: Int) {imm f, imm q, imm chunk, imm items, imm grouped, imm total}:
        var lo = c * chunk
        var hi = lo + chunk
        if hi > items:
            hi = items
        for t in range(lo, hi):
            _host_item[K](t, grouped, total, f, q)

    host_parallelize(body, tasks)
    return None


def host_stage_served(op: Int) -> Bool:
    """(compile time) Op word `op` has a stage: the words x_prep/host/seam_stages.mojo's dispatch reaches."""
    if op >= STAGE_ROWS and op < STAGE_ROWS + STAGE_ROW_COUNT:
        return not dist_discrete(op - STAGE_ROWS) or op - STAGE_ROWS < ST_DISC_LAST
    if op >= STAGE_CENSORED and op < STAGE_CENSORED + STAGE_ROW_COUNT:
        return not dist_discrete(op - STAGE_CENSORED)
    if op >= STAGE_FUNCTIONS and op < STAGE_FUNCTIONS + STAGE_FUNCTION_COUNT:
        return se_served(op - STAGE_FUNCTIONS)
    return ((op >= 0 and op < N_OPS) or (op >= P2M_BASE and op < P2M_BASE + P2M_N)
            or (op >= F2_BASE and op < F2_BASE + F2_N) or (op >= SC_BASE and op < SC_BASE + SC_N)
            or (op >= SP_BASE and op < SP_BASE + SP_N) or (op >= ST_BASE and op < ST_BASE + ST_N))


def _code_of(stage: HostStageCall) -> Int64:
    """The code address of a stage (core/split_unit.mojo `split_code_of`'s form)."""
    var held = stage
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return Int64(code)


def host_stages_put[LO: Int, HI: Int](table: Int, words: Int) raises:
    """The code address of every stage with an op word in [LO, HI) into its place of the `words` Int64 words at `table` (a split
    library's unit, once per process: core/split_host_stages.mojo; release stores)."""
    comptime assert STAGE_WORDS <= HOST_STAGE_WORDS, (
        "x_prep: the stage table passed HOST_STAGE_WORDS of core/host_stage_ranges.mojo: raise it, and the slot's version with it"
        " (core/split_host_stages.mojo)")
    check_stage_kinds()
    if words != HOST_STAGE_WORDS:
        raise Error("RuntimeError: mojolearn core: the host stage table has " + String(words) + " words, not "
                    + String(HOST_STAGE_WORDS))
    var at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table)
    comptime for op in range(LO, HI if HI < STAGE_WORDS else STAGE_WORDS):
        comptime if host_stage_served(op):
            Atomic.store[ordering=Ordering.RELEASE](at + op, _code_of(host_stage[op]))
