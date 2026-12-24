# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The prep lane's host runner: the same program as x_prep/device.mojo, on
the caller's arena, in place. No accelerator import, so the CPU-only host
binding compiles it.

THE THREAD SPLIT (lane prep-cpu, 2026-09-28). The device launches one thread
per unit of a stage, all at once, and joins before the next stage; a unit
therefore reads only what earlier stages wrote and writes only its own
outputs (x_prep/common.mojo: every loop INSIDE a unit is its reduction
order). The host runs the same contract: each stage's units are cut into
contiguous ranges of `t`, one task per range, run by `host_parallelize` in
the calling thread's floating-point environment (DEVIATION 5900), joined
before the next stage. Which thread runs a unit never changes what the unit
computes, so the bits are the serial walk's at every task count
(MOJOLEARN_CPU_THREADS = 1, 3 or the default; `core/host_predict_threads.mojo`
holds the one count policy). THIS IS NOT A NUMERIC ROW."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_grain_cap, host_predict_chunk, host_predict_task_count
from x_prep.common import FP, IP, STAGE_INTS
from x_prep.units import N_OPS, run_unit
from x_prep.py2mojo import P2M_BASE, P2M_N, is_p2m_op, run_p2m_unit
from x_prep.fam2 import F2_BASE, F2_N, is_f2_op, run_f2_unit
from x_prep.markers import SC_BASE, SC_N, is_sc_op, run_sc_unit
from x_prep.sc_prep import SP_BASE, SP_N, is_sp_op, run_sp_unit
from x_prep.stats_tests import ST_BASE, ST_N, is_st_op, run_st_unit
from x_prep.stage_split import (
    STAGE_CENSORED, STAGE_FUNCTION_COUNT, STAGE_FUNCTIONS, STAGE_ROW_COUNT, STAGE_ROWS, STAGE_SUMMARIES, STAGE_SUMMARY_COUNT, STAGE_WORDS,
    STAGE_EMPTY, STAGE_EMPTY_COUNT, STAGE_UTILITIES, STAGE_UTILITY_COUNT,
    check_stage_kinds, stage_first_kind, stage_kinds_in, stage_middle,
)
from x_prep.func_special import se_served
from core.special_tails_eval import dist_discrete, ST_DISC_LAST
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


def run_program_host(arena_addr: Int, arena_len: Int, prog_addr: Int, stages: Int) raises:
    run_program_host_ptr(FP(unsafe_from_address=arena_addr), arena_len, IP(unsafe_from_address=prog_addr), stages)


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
    else:
        return 0


def _run_stage[K: Int](total: Int, f: FP, q: IP):
    """Items [0, items) of one stage: serially on the calling thread when one
    task covers them, else contiguous ranges across the pool."""
    comptime if K == OP_MI_CC:
        mi_cc_host_stage(total, f, q)
        return
    elif K == OP_MI_CD:
        mi_cd_host_stage(total, f, q)
        return
    elif K == OP_MI_DC:
        mi_dc_host_stage(total, f, q)
        return
    var groups = _groups[K](total, q)
    var grouped = groups > 0
    var items = groups if grouped else total
    var tasks = host_predict_task_count(items)
    comptime if _unit_work[K]() > 0:
        # Row-independent element stage: small calls run on the calling
        # thread (the per-op work table above).
        if not grouped:
            tasks = host_grain_cap(tasks, items * _unit_work[K]())
    if tasks <= 1:
        comptime if K == OP_SORT_COLS:
            # lane sc-leftovers-2: a sort stage the pool cannot split by columns (one column) splits each
            # column's sort instead (x_prep/host/sort.mojo `sort_cols_host_column`: the same words, the proof
            # there; a column under its size floor runs `sort_cols_host_unit` as before)
            for t in range(items):
                sort_cols_host_column(t, f, q)
            return
        for t in range(items):
            _host_item[K](t, grouped, total, f, q)
        return
    var chunk = host_predict_chunk(items, tasks)

    def body(c: Int) {imm f, imm q, imm chunk, imm items, imm grouped, imm total}:
        var lo = c * chunk
        var hi = lo + chunk
        if hi > items:
            hi = items
        for t in range(lo, hi):
            _host_item[K](t, grouped, total, f, q)

    host_parallelize(body, tasks)


# THE STAGE DISPATCH (lanes stats-kit-2 and perf-leftovers-1, 2026-11-29), the host twin of x_prep/device.mojo's:
# before, a stage paid up to five range tests and its family's unrolled `if op == k` chain (no early exit: one
# compare per kind of the family); stats-kit-2 then built a table of HOST_STAGE_KINDS stage functions and kind
# flags on every run (2 allocations, 834 stores). Now a stage is a compile-time binary dispatch over the op word
# (`_host_split`: 9 compares, then one call; the split halves the kinds, x_prep/stage_split.mojo) and nothing is built
# per run. A span (lane w821: the base family's empty ids, the numerical utilities' kinds) takes one leaf and halves its own
# words below it (`_host_span`). The validity test is the families' range tests.


@always_inline
def _host_kind_valid(k: Int) -> Bool:
    return k < N_OPS or is_p2m_op(k) or is_f2_op(k) or is_sc_op(k) or is_sp_op(k) or is_st_op(k)


def _host_kind[K: Int](total: Int, f: FP, q: IP) raises:
    """Kind K's stage (`_run_stage[K]`); a hole between the families refuses."""
    # final-tab: the families' ranges spelled on the parameter (the device twin's form, x_prep/device.mojo
    # `_launch_kind`), not a `def` call evaluated in a `comptime if` (no compiled precedent in the tree)
    comptime if (K < N_OPS or (K >= P2M_BASE and K < P2M_BASE + P2M_N) or (K >= F2_BASE and K < F2_BASE + F2_N)
                 or (K >= SC_BASE and K < SC_BASE + SC_N) or (K >= SP_BASE and K < SP_BASE + SP_N)
                 or (K >= ST_BASE and K < ST_BASE + ST_N)):
        _run_stage[K](total, f, q)
        return
    raise Error(String("x_prep: unknown op ", K))


def _host_distribution[ROWS: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """A kind of many words (x_prep/stage_split.mojo): the stage of op's distribution (x_prep/device.mojo
    `_launch_distribution`'s twin)."""
    comptime for d in range(STAGE_ROW_COUNT):
        comptime if not dist_discrete(d):
            if op == ROWS + d:
                _run_stage[ROWS + d](total, f, q)
                return
    # (lane w815) the laws on whole numbers that stats.fit stages (lane w810), after every continuous law's compare
    comptime if ROWS == STAGE_ROWS:
        comptime for d in range(STAGE_ROW_COUNT):
            comptime if dist_discrete(d) and d < ST_DISC_LAST:
                if op == ROWS + d:
                    _run_stage[ROWS + d](total, f, q)
                    return
    raise Error(String("x_prep: unknown op ", op))


def _host_function(op: Int, total: Int, f: FP, q: IP) raises:
    """The other kind of many words (x_prep/stage_split.mojo): the stage of op's elementwise special function
    (x_prep/device.mojo `_launch_function`'s twin)."""
    comptime for c in range(STAGE_FUNCTION_COUNT):
        comptime if se_served(c):
            if op == STAGE_FUNCTIONS + c:
                _run_stage[STAGE_FUNCTIONS + c](total, f, q)
                return
    raise Error(String("x_prep: unknown op ", op))


def _host_summary[LO: Int, HI: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """The third kind of many words (x_prep/stage_split.mojo): the stage of op's row of the summary statistics' table
    (x_prep/device.mojo `_launch_summary`'s twin)."""
    comptime if HI - LO <= 1:
        _run_stage[LO](total, f, q)
    else:
        comptime MID = (LO + HI) // 2
        if op < MID:
            _host_summary[LO, MID](op, total, f, q)
        else:
            _host_summary[MID, HI](op, total, f, q)


@always_inline
def _host_span[LO: Int, HI: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """A span (lane w821, x_prep/stage_split.mojo): a run of adjacent words [LO, HI) that takes one leaf of the split;
    the leaf halves the run, one compare a level, and then makes the call an ordinary leaf makes, the word's own stage
    (`_host_kind`). x_prep/device.mojo `_launch_span`'s twin: paid by the span's stages alone, once a stage."""
    comptime if HI - LO <= 1:
        _host_kind[LO](total, f, q)
    else:
        comptime MID = (LO + HI) // 2
        if op < MID:
            _host_span[LO, MID](op, total, f, q)
        else:
            _host_span[MID, HI](op, total, f, q)


@always_inline
def _host_split[LO: Int, HI: Int](op: Int, total: Int, f: FP, q: IP) raises:
    """Binary dispatch of op, a valid kind, over the kinds with op words in [LO, HI): one compare a level, then kind
    op's stage (not inlined)."""
    comptime KINDS = stage_kinds_in[LO, HI]()
    comptime if KINDS <= 1:
        comptime K = stage_first_kind[LO, HI]()
        comptime if K == STAGE_ROWS or K == STAGE_CENSORED:
            _host_distribution[K](op, total, f, q)
        elif K == STAGE_FUNCTIONS:
            _host_function(op, total, f, q)
        elif K == STAGE_SUMMARIES:
            _host_summary[STAGE_SUMMARIES, STAGE_SUMMARIES + STAGE_SUMMARY_COUNT](op, total, f, q)
        elif K == STAGE_UTILITIES:
            _host_span[STAGE_UTILITIES, STAGE_UTILITIES + STAGE_UTILITY_COUNT](op, total, f, q)
        elif K == STAGE_EMPTY and STAGE_EMPTY_COUNT > 1:
            _host_span[STAGE_EMPTY, STAGE_EMPTY + STAGE_EMPTY_COUNT](op, total, f, q)
        else:
            _host_kind[K](total, f, q)
    else:
        comptime MID = stage_middle[LO, HI]()
        if op < MID:
            _host_split[LO, MID](op, total, f, q)
        else:
            _host_split[MID, HI](op, total, f, q)


def run_program_host_ptr(f: FP, arena_len: Int, qbase: IP, stages: Int) raises:
    comptime assert N_OPS <= P2M_BASE, "x_prep: the base kinds must end below P2M_BASE"
    comptime assert P2M_BASE + P2M_N <= F2_BASE, "x_prep: the P2M kinds must end below F2_BASE"
    comptime assert F2_BASE + F2_N <= SC_BASE, "x_prep: the F2 kinds must end below SC_BASE"
    comptime assert SC_BASE + SC_N <= SP_BASE, "x_prep: the SC kinds must end below SP_BASE"
    comptime assert SP_BASE + SP_N <= ST_BASE, "x_prep: the SP kinds must end below ST_BASE"
    check_stage_kinds()
    # THE STAGE DISPATCH (above): nothing is built per run
    for s in range(stages):
        var op = Int(qbase.unsafe_load(s * STAGE_INTS))
        if op < 0 or not _host_kind_valid(op):
            raise Error(String("x_prep: unknown op ", op))
    for s in range(stages):
        var op = Int(qbase.unsafe_load(s * STAGE_INTS))
        var total = Int(qbase.unsafe_load(s * STAGE_INTS + 1))
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C08_GROUPED_OUTPUT (no A/B recorded for the opt-in arm) deleted 2026-11-15 by lane/expdel2-22-linear; code recoverable at 5b9c50922b.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_GROUPED_OUTPUT.expdel2-22-linear.patch
        var q = qbase + (s * STAGE_INTS + 2)
        _host_split[0, STAGE_WORDS](op, total, f, q)
