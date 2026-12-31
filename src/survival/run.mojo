# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the Cox model and the survival metrics, as typed requests (lane survival-3, 2026-11-29).

ONE REQUEST, TWO COLUMNS. The doors (bindings/survival_cox_door.mojo, bindings/survival_metrics_door.mojo) admit the
inputs and write one request: Int64 words holding the sizes, the options and the addresses of the admitted input
words and of the output buffers the door owns for the call. The host column runs it here (`run_host`); the device
column is the GPU binding's typed table `x_survival_native_api_v1` (survival/native_entry.mojo), which reads the same
words with the same functions and runs survival/survival_device.mojo. Both write the same outputs, word for word:
every n-sized step is a body of survival/cox.mojo, survival/metrics.mojo or survival/scan.mojo, run per row block on
the host cores or one unit per device thread. What runs on the host in either column is p-sized or time-grid-sized
and stated where it is: the Newton driver loop and its p x p solve, the variance assembly, the curve-grid finish.

The words of a request: [0] the operation (RUN_*), then the fields in the order its `write` puts them. Floats are
their binary64 bits. No Python object, no module state.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from cholesky.chol_cell import chol_inverse64
from survival.common import F64P, I32P, WP, mul, tasks_for, sort_ids, segments
from survival.scan import I8P, seg_scan_words, fixed_column_sums, flag_starts32
from survival.w64 import WP64, IP32, BP8, W_ZERO, wp, ip, bp
from survival.cox import (
    CoxData, CoxOptions, CoxNewton, CoxRisk, CoxStep, HostCoxSteps, column_moments, cox_prepare, cox_newton,
    cox_risk, cox_score_residuals, cholesky, tri_count, tri_index, stable_by_code, identity_ids,
    narrow_ids,
    cox_cluster_gather_body, cox_cluster_take_body, cox_outer_body, cox_cells_body, cox_exp_neg_body,
    cox_eta_back_body, cox_predict_body, cox_predict_at_body, cox_lifelines_order, cox_martingale_body,
    cox_row_times_body, cox_sch_scatter_body, cox_lflag_body, cox_resid_take_body, cox_scaled_variance,
    COX_RESID_MARTINGALE,
    COX_RESID_DEVIANCE, COX_RESID_SCORE, COX_RESID_SCHOENFELD, COX_RESID_SCALED_SCHOENFELD, COX_RESID_DELTA_BETA,
    COX_RESID_TABLE_COLUMNS,
)
from survival.cox_tv_diag import cox_schoenfeld_on
from survival.door_run import surv_join, surv_group_codes
from survival.logrank import logrank_zv_host
from survival.km import km_fit_z, km_at, km_sorted, km_table_rows, km_entry_exhausted, KM_TABLE_COLUMNS
from std.memory import unsafe_memcpy
from std.math import isfinite  # lane w1132c: `check_slot_means`
from survival.metrics import (
    PairCounts, pair_counts, Censoring, censoring_estimate, step_curve, ipcw_weights, dynamic_auc, brier_terms,
    trapezoid, mean_auc, curve_values_at, PC_WORDS,
)

comptime RUN_COX_FIT = 1
comptime RUN_COX_PREDICT = 2
comptime RUN_PAIRS = 3
comptime RUN_AUC = 4
comptime RUN_BRIER = 5
#: the log-rank test of k groups (lane cov-audit-all, 2026-12-01: its device column)
comptime RUN_LOGRANK = 6
#: the Kaplan-Meier fit and a fitted curve's read (lane gpu-owed, 2026-12-02: their device column)
comptime RUN_KM_FIT = 7
comptime RUN_KM_AT = 8
#: lane design-choices (decision 2): several Cox fits of ONE table that differ only in their events (the causes of a
#: CauseSpecificCoxFitter): [op, count, count CoxFitRequest field lists]. The device column uploads the shared inputs
#: (x, t, w, the codes, the entry times) once and only each fit's events per fit
comptime RUN_COX_FIT_MANY = 9
#: task T17: CoxPHFitter.compute_residuals (lifelines' six kinds, survival/cox.mojo COX_RESID_*): `CoxResidRequest`.
#: The device column's body is survival/cox_resid_device.mojo (the GPU image's entry dispatches it before `run_device`)
comptime RUN_COX_RESID = 10
#: lane w911: what the refusals read of words lent on the device (`ScanRequest`; the device column's only)
comptime RUN_SCAN = 11
#: a RUN_SCAN answer: [the flags, the smallest value, the largest]
comptime SCAN_WORDS = 3
comptime SCAN_NOT_FINITE = 1
#: a word neither 0 nor 1 (`any_not_binary`)
comptime SCAN_NOT_BINARY = 2
#: a word not > 0 (`any_not_positive`)
comptime SCAN_NOT_POSITIVE = 4
#: a word equal to `at` whose event flag is 0 (`censored_at`)
comptime SCAN_CENSORED_AT = 8
#: a word not above the one before it: asked by `events` = SCAN_RISING
comptime SCAN_NOT_RISING = 16
comptime SCAN_RISING = -1
#: a finite word that is no whole number: asked by `events` = SCAN_WHOLE
comptime SCAN_NOT_WHOLE = 32
comptime SCAN_WHOLE = -2
#: the codes of labels lent on the device (`CodesRequest`; the device column's only; 12 and on: survival/cox_baseline.mojo)
comptime RUN_CODES = 40

#: `MetricRequest.there`'s bits (lane w911): the test times and events, the scores, the training times and events, the
#: evaluation times
comptime MR_THERE_T = 1
comptime MR_THERE_E = 2
comptime MR_THERE_RISK = 4
comptime MR_THERE_TRAIN_T = 8
comptime MR_THERE_TRAIN_E = 16
comptime MR_THERE_TIMES = 32

#: KmFitRequest's scalar outputs
comptime KM_OUT_ROWS = 0
comptime KM_OUT_POINTS = 1
comptime KM_OUT_MEDIAN = 2
comptime KM_OUT_MEDIAN_LOWER = 3
comptime KM_OUT_MEDIAN_UPPER = 4
comptime KM_OUT_EXHAUSTED = 5
comptime KM_OUT_WORDS = 6

#: the scalar outputs of a Cox fit
comptime COX_OUT_LOGLIK = 0
comptime COX_OUT_LL_NULL = 1
comptime COX_OUT_CINDEX = 2
comptime COX_OUT_EVENTS = 3
comptime COX_OUT_ITERATIONS = 4
comptime COX_OUT_CONVERGED = 5
comptime COX_OUT_TIMES = 6
#: lane design-choices (decision 2): 1.0 on the fit of a RUN_COX_FIT_MANY request that raised (the fits after it did
#: not run), so the caller names the refused fit (a cause) as the one-fit-per-request path did
comptime COX_OUT_FAILED = 7
#: lane design-choices (decision 2): the start-stop concordance of a CoxTimeVaryingFitter fit, computed at the end of
#: the DEVICE fit on the buffers the fit uploaded (`tv_concordance`); the host column computes it after the fit
comptime COX_OUT_TV_CINDEX = 8
comptime COX_OUT_WORDS = 9


struct Words(Movable):
    """A request being written."""
    var w: List[Int64]

    def __init__(out self, op: Int):
        self.w = List[Int64]()
        self.w.append(Int64(op))

    def put(mut self, v: Int):
        self.w.append(Int64(v))

    def putf(mut self, v: Float64):
        self.w.append(bitcast[DType.int64](v))

    def putb(mut self, v: Bool):
        self.w.append(Int64(1) if v else Int64(0))

    def address(self) -> Int:
        return Int(self.w.unsafe_ptr())

    def count(self) -> Int:
        return len(self.w)


struct WordReader(Movable):
    """A request being read (at the address the door passed; it stays alive for the call)."""
    var p: MutPointer[Int64, MutUntrackedOrigin]
    var count: Int
    var at: Int

    def __init__(out self, address: Int, count: Int):
        self.p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        self.count = count
        self.at = 1

    def op(self) -> Int:
        return Int(self.p[unsafe_offset=0])

    def int(mut self) raises -> Int:
        if self.at >= self.count:
            raise Error("RuntimeError: survival request: " + String(self.count) + " words are too few")
        var v = Int(self.p[unsafe_offset=self.at])
        self.at += 1
        return v

    def f64(mut self) raises -> Float64:
        return bitcast[DType.float64](Int64(self.int()))

    def flag(mut self) raises -> Bool:
        return self.int() != 0


# ================================================================ the requests


struct CoxFitRequest(Copyable, Movable):
    """A Cox fit: the inputs (caller row order) and the outputs the door owns (module docstring)."""
    var n: Int
    var p: Int
    var k: Int
    var has_strata: Bool
    var ties: Int
    var x: Int
    var t: Int
    var e: Int
    var w: Int
    var codes: Int
    var has_cluster: Bool
    var cluster: Int
    var n_clusters: Int
    var robust: Bool
    var has_entry: Bool
    var entry: Int
    var beta0: Int
    var pen: Int
    var l1_ratio: Float64
    var step_size: Float64
    var precision: Float64
    var r_precision: Float64
    var max_steps: Int
    var soft_base: Float64          # survival/cox.mojo `CoxOptions` (CoxPHFitter 1.3; CoxTimeVaryingFitter 1.5)
    var min_step: Float64           # survival/cox.mojo `CoxOptions` (CoxPHFitter 1e-5; CoxTimeVaryingFitter 1e-4)
    var out_mean: Int
    var out_std: Int
    var out_beta: Int
    var out_grad: Int
    var out_hess: Int
    var out_variance: Int
    var out_times: Int
    var out_hazard: Int
    var out_cumulative: Int
    var out_survival: Int
    var out_scalars: Int
    # lane design-choices (decision 2): a CoxTimeVaryingFitter fit (t the stop times, entry the start times): the
    # device fit also writes the start-stop concordance of its fitted model (COX_OUT_TV_CINDEX) from the buffers it
    # uploaded, so the table is not uploaded a second time for it. The host column ignores it
    var tv_concordance: Bool
    # a formula's covariates that the device column makes itself (survival/cox_tv_formula.mojo, THE COVARIATES): the
    # row-major float32 table, its columns, the factors' words and their count; x is then not read. 0: x is given
    var table: Int
    var table_cols: Int
    var factors: Int
    var factor_count: Int

    def __init__(out self):
        self.n = 0
        self.p = 0
        self.k = 1
        self.has_strata = False
        self.ties = 0
        self.x = 0
        self.t = 0
        self.e = 0
        self.w = 0
        self.codes = 0
        self.has_cluster = False
        self.cluster = 0
        self.n_clusters = 0
        self.robust = False
        self.has_entry = False
        self.entry = 0
        self.beta0 = 0
        self.pen = 0
        self.l1_ratio = 0.0
        self.step_size = 0.95
        self.precision = 1.0e-7
        self.r_precision = 1.0e-9
        self.max_steps = 500
        self.soft_base = 1.3
        self.min_step = 0.00001
        self.out_mean = 0
        self.out_std = 0
        self.out_beta = 0
        self.out_grad = 0
        self.out_hess = 0
        self.out_variance = 0
        self.out_times = 0
        self.out_hazard = 0
        self.out_cumulative = 0
        self.out_survival = 0
        self.out_scalars = 0
        self.tv_concordance = False
        self.table = 0
        self.table_cols = 0
        self.factors = 0
        self.factor_count = 0

    def write(self) -> Words:
        var w = Words(RUN_COX_FIT)
        self.put_fields(w)
        return w^

    def put_fields(self, mut w: Words):
        """The request's field words (after the op word; RUN_COX_FIT_MANY lists several)."""
        w.put(self.n)
        w.put(self.p)
        w.put(self.k)
        w.putb(self.has_strata)
        w.put(self.ties)
        w.put(self.x)
        w.put(self.t)
        w.put(self.e)
        w.put(self.w)
        w.put(self.codes)
        w.putb(self.has_cluster)
        w.put(self.cluster)
        w.put(self.n_clusters)
        w.putb(self.robust)
        w.putb(self.has_entry)
        w.put(self.entry)
        w.put(self.beta0)
        w.put(self.pen)
        w.putf(self.l1_ratio)
        w.putf(self.step_size)
        w.putf(self.precision)
        w.putf(self.r_precision)
        w.put(self.max_steps)
        w.putf(self.soft_base)
        w.putf(self.min_step)
        w.put(self.out_mean)
        w.put(self.out_std)
        w.put(self.out_beta)
        w.put(self.out_grad)
        w.put(self.out_hess)
        w.put(self.out_variance)
        w.put(self.out_times)
        w.put(self.out_hazard)
        w.put(self.out_cumulative)
        w.put(self.out_survival)
        w.put(self.out_scalars)
        w.putb(self.tv_concordance)
        w.put(self.table)
        w.put(self.table_cols)
        w.put(self.factors)
        w.put(self.factor_count)

    @staticmethod
    def read(mut r: WordReader) raises -> CoxFitRequest:
        var q = CoxFitRequest()
        q.n = r.int()
        q.p = r.int()
        q.k = r.int()
        q.has_strata = r.flag()
        q.ties = r.int()
        q.x = r.int()
        q.t = r.int()
        q.e = r.int()
        q.w = r.int()
        q.codes = r.int()
        q.has_cluster = r.flag()
        q.cluster = r.int()
        q.n_clusters = r.int()
        q.robust = r.flag()
        q.has_entry = r.flag()
        q.entry = r.int()
        q.beta0 = r.int()
        q.pen = r.int()
        q.l1_ratio = r.f64()
        q.step_size = r.f64()
        q.precision = r.f64()
        q.r_precision = r.f64()
        q.max_steps = r.int()
        q.soft_base = r.f64()
        q.min_step = r.f64()
        q.out_mean = r.int()
        q.out_std = r.int()
        q.out_beta = r.int()
        q.out_grad = r.int()
        q.out_hess = r.int()
        q.out_variance = r.int()
        q.out_times = r.int()
        q.out_hazard = r.int()
        q.out_cumulative = r.int()
        q.out_survival = r.int()
        q.out_scalars = r.int()
        q.tv_concordance = r.flag()
        q.table = r.int()
        q.table_cols = r.int()
        q.factors = r.int()
        q.factor_count = r.int()
        return q^

    @staticmethod
    def read_many(mut r: WordReader) raises -> List[CoxFitRequest]:
        """The fits of a RUN_COX_FIT_MANY request; refused unless every fit shares the first one's table (n, p, k,
        x, t, w, the codes, the entry times): the device column uploads those once."""
        var count = r.int()
        var fits = List[CoxFitRequest]()
        for i in range(count):  # small-loop(the fits: a handful of causes)
            var q = CoxFitRequest.read(r)
            if i > 0 and (q.n != fits[0].n or q.p != fits[0].p or q.k != fits[0].k or q.x != fits[0].x
                    or q.t != fits[0].t or q.w != fits[0].w or q.codes != fits[0].codes
                    or q.has_strata != fits[0].has_strata or q.has_entry != fits[0].has_entry
                    or (q.has_entry and q.entry != fits[0].entry)):
                raise Error("RuntimeError: survival request: the fits of one RUN_COX_FIT_MANY request share one table")
            fits.append(q^)
        return fits^

    def options(self) -> CoxOptions:
        return CoxOptions(self.ties, self.l1_ratio, self.step_size, self.precision, self.r_precision, self.max_steps,
                          self.soft_base, self.min_step)


struct CoxPredictRequest(Copyable, Movable):
    """A prediction of a fitted Cox model (survival/cox.mojo `cox_predict_body`)."""
    var m: Int
    var p: Int
    var kind: Int
    var q: Float64
    var x: Int
    var params: Int
    var mean: Int
    var times: Int
    var nt: Int
    var base_t: Int
    var nb: Int
    var strata: Int
    var k: Int
    var cumulative: Int
    var out: Int
    var width: Int
    var table: Int  # as `CoxFitRequest`'s four words of a formula
    var table_cols: Int
    var factors: Int
    var factor_count: Int

    def __init__(out self):
        self.table = 0
        self.table_cols = 0
        self.factors = 0
        self.factor_count = 0
        self.m = 0
        self.p = 0
        self.kind = 0
        self.q = 0.5
        self.x = 0
        self.params = 0
        self.mean = 0
        self.times = 0
        self.nt = 0
        self.base_t = 0
        self.nb = 0
        self.strata = 0
        self.k = 1
        self.cumulative = 0
        self.out = 0
        self.width = 1

    def write(self) -> Words:
        var w = Words(RUN_COX_PREDICT)
        w.put(self.m)
        w.put(self.p)
        w.put(self.kind)
        w.putf(self.q)
        w.put(self.x)
        w.put(self.params)
        w.put(self.mean)
        w.put(self.times)
        w.put(self.nt)
        w.put(self.base_t)
        w.put(self.nb)
        w.put(self.strata)
        w.put(self.k)
        w.put(self.cumulative)
        w.put(self.out)
        w.put(self.width)
        w.put(self.table)
        w.put(self.table_cols)
        w.put(self.factors)
        w.put(self.factor_count)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> CoxPredictRequest:
        var q = CoxPredictRequest()
        q.m = r.int()
        q.p = r.int()
        q.kind = r.int()
        q.q = r.f64()
        q.x = r.int()
        q.params = r.int()
        q.mean = r.int()
        q.times = r.int()
        q.nt = r.int()
        q.base_t = r.int()
        q.nb = r.int()
        q.strata = r.int()
        q.k = r.int()
        q.cumulative = r.int()
        q.out = r.int()
        q.width = r.int()
        q.table = r.int()
        q.table_cols = r.int()
        q.factors = r.int()
        q.factor_count = r.int()
        return q^


struct CoxResidRequest(Copyable, Movable):
    """CoxPHFitter.compute_residuals (task T17): the data (caller row order, the fit's admission: x n x p, durations,
    events 0 / 1, weights, the fitted strata codes, entry times), the kind (survival/cox.mojo COX_RESID_*), the fitted
    model's words (norm_mean_, norm_std_, params_, variance_matrix_ p x p, n_events_ for the scaled Schoenfeld
    residuals, the baseline times and cumulative hazard nb x k) and the outputs the member owns: `out` (n x cols words,
    cols = COX_RESID_TABLE_COLUMNS for martingale / deviance, else p), `out_index` (n words: each output row's caller
    row), `out_rows` (one word: the number of output rows, the events for a Schoenfeld kind)."""
    var n: Int
    var p: Int
    var k: Int
    var has_strata: Bool
    var ties: Int
    var kind: Int
    var x: Int
    var t: Int
    var e: Int
    var w: Int
    var codes: Int
    var has_entry: Bool
    var entry: Int
    var mean: Int
    var std: Int
    var params: Int
    var variance: Int
    var scale_events: Int
    var base_t: Int
    var nb: Int
    var cumulative: Int
    var out: Int
    var out_index: Int
    var out_rows: Int

    def __init__(out self):
        self.n = 0
        self.p = 0
        self.k = 1
        self.has_strata = False
        self.ties = 0
        self.kind = 0
        self.x = 0
        self.t = 0
        self.e = 0
        self.w = 0
        self.codes = 0
        self.has_entry = False
        self.entry = 0
        self.mean = 0
        self.std = 0
        self.params = 0
        self.variance = 0
        self.scale_events = 0
        self.base_t = 0
        self.nb = 0
        self.cumulative = 0
        self.out = 0
        self.out_index = 0
        self.out_rows = 0

    def write(self) -> Words:
        var w = Words(RUN_COX_RESID)
        w.put(self.n)
        w.put(self.p)
        w.put(self.k)
        w.putb(self.has_strata)
        w.put(self.ties)
        w.put(self.kind)
        w.put(self.x)
        w.put(self.t)
        w.put(self.e)
        w.put(self.w)
        w.put(self.codes)
        w.putb(self.has_entry)
        w.put(self.entry)
        w.put(self.mean)
        w.put(self.std)
        w.put(self.params)
        w.put(self.variance)
        w.put(self.scale_events)
        w.put(self.base_t)
        w.put(self.nb)
        w.put(self.cumulative)
        w.put(self.out)
        w.put(self.out_index)
        w.put(self.out_rows)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> CoxResidRequest:
        var q = CoxResidRequest()
        q.n = r.int()
        q.p = r.int()
        q.k = r.int()
        q.has_strata = r.flag()
        q.ties = r.int()
        q.kind = r.int()
        q.x = r.int()
        q.t = r.int()
        q.e = r.int()
        q.w = r.int()
        q.codes = r.int()
        q.has_entry = r.flag()
        q.entry = r.int()
        q.mean = r.int()
        q.std = r.int()
        q.params = r.int()
        q.variance = r.int()
        q.scale_events = r.int()
        q.base_t = r.int()
        q.nb = r.int()
        q.cumulative = r.int()
        q.out = r.int()
        q.out_index = r.int()
        q.out_rows = r.int()
        if q.kind < COX_RESID_MARTINGALE or q.kind > COX_RESID_DELTA_BETA:
            raise Error("RuntimeError: survival request: unknown residual kind " + String(q.kind))
        return q^

    def cols(self) -> Int:
        """The output table's width: lifelines' three columns for martingale / deviance, else one per covariate."""
        return COX_RESID_TABLE_COLUMNS if self.kind <= COX_RESID_DEVIANCE else self.p


struct MetricRequest(Copyable, Movable):
    """A survival metric. RUN_PAIRS: Harrell's C of (t, e, risk) (risk negated when `negate`: lifelines' survival
    score), weighted by 1 / G^2 of the training data (Uno's C) when `weighted`. RUN_AUC: the cumulative/dynamic AUC
    at the times (risk n x cols) and its mean. RUN_BRIER: the Brier scores at the times (est n x nt) and their
    integral over the time range."""
    var op: Int
    var n: Int
    var t: Int
    var e: Int
    var risk: Int
    var cols: Int
    var negate: Bool
    var tol: Float64
    var weighted: Bool
    var ntr: Int
    var train_t: Int
    var train_e: Int
    var has_tau: Bool
    var tau: Float64
    var nt: Int
    var times: Int
    var out: Int
    var out_scalar: Int
    #: lane w911: MR_THERE_* of the inputs that lie in device memory (a function's arrays lent there): the device column
    #: reads them in place
    var there: Int

    def __init__(out self, op: Int):
        self.op = op
        self.there = 0
        self.n = 0
        self.t = 0
        self.e = 0
        self.risk = 0
        self.cols = 1
        self.negate = False
        self.tol = 0.0
        self.weighted = False
        self.ntr = 0
        self.train_t = 0
        self.train_e = 0
        self.has_tau = False
        self.tau = 0.0
        self.nt = 0
        self.times = 0
        self.out = 0
        self.out_scalar = 0

    def write(self) -> Words:
        var w = Words(self.op)
        w.put(self.n)
        w.put(self.t)
        w.put(self.e)
        w.put(self.risk)
        w.put(self.cols)
        w.putb(self.negate)
        w.putf(self.tol)
        w.putb(self.weighted)
        w.put(self.ntr)
        w.put(self.train_t)
        w.put(self.train_e)
        w.putb(self.has_tau)
        w.putf(self.tau)
        w.put(self.nt)
        w.put(self.times)
        w.put(self.out)
        w.put(self.out_scalar)
        w.put(self.there)
        return w^

    @staticmethod
    def read(op: Int, mut r: WordReader) raises -> MetricRequest:
        var q = MetricRequest(op)
        q.n = r.int()
        q.t = r.int()
        q.e = r.int()
        q.risk = r.int()
        q.cols = r.int()
        q.negate = r.flag()
        q.tol = r.f64()
        q.weighted = r.flag()
        q.ntr = r.int()
        q.train_t = r.int()
        q.train_e = r.int()
        q.has_tau = r.flag()
        q.tau = r.f64()
        q.nt = r.int()
        q.times = r.int()
        q.out = r.int()
        q.out_scalar = r.int()
        q.there = r.int()
        return q^


struct LogrankRequest(Copyable, Movable):
    """The log-rank test's Z and V (survival/logrank.mojo `logrank_zv_host`, survival/survival_device.mojo
    `logrank_zv_device`): the admitted inputs in the caller's row order and the two outputs the door owns."""
    var n: Int
    var k: Int
    var dur: Int
    var ev: Int
    var wt: Int
    var codes: Int
    var t0: Float64
    var weighting: Int
    var p: Float64
    var q: Float64
    var out_z: Int
    var out_v: Int
    #: the two-group test (lane w911: the RUN joins the groups on its own column): the rows of group B, the last of the n;
    #: `dur`, `ev`, `wt` hold group A's n - nb words and the `_b` addresses B's (0: ones), and `codes` is not read. 0: one
    #: array of n words per input, its groups in `codes`
    var nb: Int
    var dur_b: Int
    var ev_b: Int
    var wt_b: Int
    #: lane w911: LR_THERE_* of the inputs that lie in device memory (a function's arrays lent there; device column only)
    var there: Int

    def __init__(out self):
        self.nb = 0
        self.dur_b = 0
        self.ev_b = 0
        self.wt_b = 0
        self.there = 0
        self.n = 0
        self.k = 2
        self.dur = 0
        self.ev = 0
        self.wt = 0
        self.codes = 0
        self.t0 = -1.0
        self.weighting = 0
        self.p = 0.0
        self.q = 0.0
        self.out_z = 0
        self.out_v = 0

    def write(self) -> Words:
        var w = Words(RUN_LOGRANK)
        w.put(self.n)
        w.put(self.k)
        w.put(self.dur)
        w.put(self.ev)
        w.put(self.wt)
        w.put(self.codes)
        w.putf(self.t0)
        w.put(self.weighting)
        w.putf(self.p)
        w.putf(self.q)
        w.put(self.out_z)
        w.put(self.out_v)
        w.put(self.nb)
        w.put(self.dur_b)
        w.put(self.ev_b)
        w.put(self.wt_b)
        w.put(self.there)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> LogrankRequest:
        var q = LogrankRequest()
        q.n = r.int()
        q.k = r.int()
        q.dur = r.int()
        q.ev = r.int()
        q.wt = r.int()
        q.codes = r.int()
        q.t0 = r.f64()
        q.weighting = r.int()
        q.p = r.f64()
        q.q = r.f64()
        q.out_z = r.int()
        q.out_v = r.int()
        q.nb = r.int()
        q.dur_b = r.int()
        q.ev_b = r.int()
        q.wt_b = r.int()
        q.there = r.int()
        return q^


#: `LogrankRequest.there`'s bits: group A's (or the only) durations, events and weights, then group B's
comptime LR_THERE_DUR = 1
comptime LR_THERE_EV = 2
comptime LR_THERE_WT = 4
comptime LR_THERE_DUR_B = 8
comptime LR_THERE_EV_B = 16
comptime LR_THERE_WT_B = 32
#: the group codes, made on the device by RUN_CODES
comptime LR_THERE_CODES = 64


struct CodesRequest(Copyable, Movable):
    """RUN_CODES (device column only): the codes 0 .. k-1, in ascending label order, of the `n` >= 1 float64 labels lent at
    device `labels`, into the n int32 words at device `codes`; `out` takes k, one float64 word."""
    var labels: Int
    var n: Int
    var codes: Int
    var out: Int

    def __init__(out self, labels: Int, n: Int, codes: Int, result: Int):
        self.labels = labels
        self.n = n
        self.codes = codes
        self.out = result

    def write(self) -> Words:
        var w = Words(RUN_CODES)
        w.put(self.labels)
        w.put(self.n)
        w.put(self.codes)
        w.put(self.out)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> CodesRequest:
        var labels = r.int()
        var n = r.int()
        var codes = r.int()
        return CodesRequest(labels, n, codes, r.int())


struct ScanRequest(Copyable, Movable):
    """RUN_SCAN (lane w911; device column only): what the refusals of a function read of `n` float64 words lent on the
    device, so that the words stay there: `out` takes SCAN_WORDS words, the SCAN_* flags (an integer), the smallest and the
    largest value (float64 bits; read them only when SCAN_NOT_FINITE is clear). `events` (0: none) are n event flags beside
    x for SCAN_CENSORED_AT, or SCAN_RISING for SCAN_NOT_RISING, or SCAN_WHOLE for SCAN_NOT_WHOLE."""
    var x: Int
    var n: Int
    var events: Int
    var at: Float64
    var out: Int

    def __init__(out self, x: Int, n: Int, result: Int):
        self.x = x
        self.n = n
        self.events = 0
        self.at = 0.0
        self.out = result

    def write(self) -> Words:
        var w = Words(RUN_SCAN)
        w.put(self.x)
        w.put(self.n)
        w.put(self.events)
        w.putf(self.at)
        w.put(self.out)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> ScanRequest:
        var x = r.int()
        var n = r.int()
        var events = r.int()
        var at = r.f64()
        var q = ScanRequest(x, n, r.int())
        q.events = events
        q.at = at
        return q^


def logrank_host(r: LogrankRequest) raises:
    """RUN of a log-rank request on the host column."""
    if r.nb > 0:
        # the two groups joined and their codes (survival/door_run.mojo), as the entry did before its RUN
        var na = r.n - r.nb
        var dur = surv_join(r.dur, r.dur_b, na, r.nb)
        var ev = surv_join(r.ev, r.ev_b, na, r.nb)
        var wt = surv_join(r.wt, r.wt_b, na, r.nb)
        var codes = surv_group_codes(na, r.nb)
        logrank_zv_host(fp(Int(dur.unsafe_ptr())), fp(Int(ev.unsafe_ptr())), fp(Int(wt.unsafe_ptr())),
                        I32P(unsafe_from_address=Int(codes.unsafe_ptr())), r.n, r.k, r.t0, r.weighting, r.p, r.q,
                        fp(r.out_z), fp(r.out_v))
        _ = len(dur)
        _ = len(ev)
        _ = len(wt)
        _ = len(codes)
        return
    logrank_zv_host(fp(r.dur), fp(r.ev), fp(r.wt), I32P(unsafe_from_address=r.codes), r.n, r.k, r.t0, r.weighting,
                    r.p, r.q, fp(r.out_z), fp(r.out_v))


struct KmFitRequest(Copyable, Movable):
    """KaplanMeierFitter.fit (survival/km.mojo `km_fit` on the host, survival/km_device.mojo `km_fit_device`): the
    admitted inputs, the caller's timeline as given (RUN sorts it), and the outputs the door owns, sized for the
    most rows (n + the entry keys) and points: the event table (KM_TABLE_COLUMNS words per row), the timeline, S, V,
    the band (2 per point), 1 - S and its band (2 per point), and KM_OUT_WORDS scalars (float64 bits; the counts as
    integers)."""
    var n: Int
    var has_entry: Bool
    var n_timeline: Int
    var ci: Int
    var z: Float64
    var dur: Int
    var ev: Int
    var wt: Int
    var entry: Int
    var timeline: Int
    var out_table: Int
    var out_t: Int
    var out_s: Int
    var out_v: Int
    var out_band: Int
    var out_cdf: Int
    var out_cdf_band: Int
    var out_scalars: Int

    def __init__(out self):
        self.n = 0
        self.has_entry = False
        self.n_timeline = 0
        self.ci = 0
        self.z = 0.0
        self.dur = 0
        self.ev = 0
        self.wt = 0
        self.entry = 0
        self.timeline = 0
        self.out_table = 0
        self.out_t = 0
        self.out_s = 0
        self.out_v = 0
        self.out_band = 0
        self.out_cdf = 0
        self.out_cdf_band = 0
        self.out_scalars = 0

    def write(self) -> Words:
        var w = Words(RUN_KM_FIT)
        w.put(self.n)
        w.putb(self.has_entry)
        w.put(self.n_timeline)
        w.put(self.ci)
        w.putf(self.z)
        w.put(self.dur)
        w.put(self.ev)
        w.put(self.wt)
        w.put(self.entry)
        w.put(self.timeline)
        w.put(self.out_table)
        w.put(self.out_t)
        w.put(self.out_s)
        w.put(self.out_v)
        w.put(self.out_band)
        w.put(self.out_cdf)
        w.put(self.out_cdf_band)
        w.put(self.out_scalars)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> KmFitRequest:
        var q = KmFitRequest()
        q.n = r.int()
        q.has_entry = r.flag()
        q.n_timeline = r.int()
        q.ci = r.int()
        q.z = r.f64()
        q.dur = r.int()
        q.ev = r.int()
        q.wt = r.int()
        q.entry = r.int()
        q.timeline = r.int()
        q.out_table = r.int()
        q.out_t = r.int()
        q.out_s = r.int()
        q.out_v = r.int()
        q.out_band = r.int()
        q.out_cdf = r.int()
        q.out_cdf_band = r.int()
        q.out_scalars = r.int()
        return q^


struct KmAtRequest(Copyable, Movable):
    """A fitted Kaplan-Meier curve read at points (survival/km.mojo `km_at`, survival/km_device.mojo `km_at_device`)."""
    var kind: Int
    var count: Int
    var interpolate: Bool
    var n_x: Int
    var table_count: Int
    var times: Int
    var curve: Int
    var xs: Int
    var table: Int
    var dst: Int

    def __init__(out self):
        self.kind = 0
        self.count = 0
        self.interpolate = False
        self.n_x = 0
        self.table_count = 0
        self.times = 0
        self.curve = 0
        self.xs = 0
        self.table = 0
        self.dst = 0

    def write(self) -> Words:
        var w = Words(RUN_KM_AT)
        w.put(self.kind)
        w.put(self.count)
        w.putb(self.interpolate)
        w.put(self.n_x)
        w.put(self.table_count)
        w.put(self.times)
        w.put(self.curve)
        w.put(self.xs)
        w.put(self.table)
        w.put(self.dst)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> KmAtRequest:
        var q = KmAtRequest()
        q.kind = r.int()
        q.count = r.int()
        q.interpolate = r.flag()
        q.n_x = r.int()
        q.table_count = r.int()
        q.times = r.int()
        q.curve = r.int()
        q.xs = r.int()
        q.table = r.int()
        q.dst = r.int()
        return q^


def _copy64(dst: Int, src: List[Float64], count: Int):
    if count > 0:
        unsafe_memcpy(dest=F64P(unsafe_from_address=dst), src=F64P(unsafe_from_address=Int(src.unsafe_ptr())),
                      count=count)


def km_fit_host(r: KmFitRequest) raises:
    """RUN of a Kaplan-Meier fit on the host column: the timeline sorted (survival/km.mojo `km_sorted`), `km_fit`
    (survival/km_words.mojo's units across the cores), its outputs into the door's buffers."""
    var tl = List[Float64](length=1, fill=0.0)
    if r.n_timeline > 0:
        tl = km_sorted(fp(r.timeline), r.n_timeline)
    var fit = km_fit_z(fp(r.dur), fp(r.ev), fp(r.wt), fp(r.entry if r.has_entry else r.dur), r.n, r.has_entry,
                       F64P(unsafe_from_address=Int(tl.unsafe_ptr())), r.n_timeline, r.z, r.ci)
    var rows = fit.table.count()
    var m = len(fit.timeline)
    _copy64(r.out_table, km_table_rows(fit.table), rows * KM_TABLE_COLUMNS)
    _copy64(r.out_t, fit.timeline, m)
    _copy64(r.out_s, fit.survival, m)
    _copy64(r.out_v, fit.variance, m)
    _copy64(r.out_band, fit.band, 2 * m)
    _copy64(r.out_cdf, fit.cdf, m)
    _copy64(r.out_cdf_band, fit.cdf_band, 2 * m)
    var sc = fp(r.out_scalars)
    sc[unsafe_offset=KM_OUT_ROWS] = Float64(rows)
    sc[unsafe_offset=KM_OUT_POINTS] = Float64(m)
    sc[unsafe_offset=KM_OUT_MEDIAN] = fit.median
    sc[unsafe_offset=KM_OUT_MEDIAN_LOWER] = fit.median_lower
    sc[unsafe_offset=KM_OUT_MEDIAN_UPPER] = fit.median_upper
    sc[unsafe_offset=KM_OUT_EXHAUSTED] = Float64(km_entry_exhausted(fit.table) if r.has_entry else -1)
    _ = len(tl)


def km_at_host(r: KmAtRequest):
    km_at(r.kind, fp(r.times), fp(r.curve), r.count, r.interpolate, fp(r.xs), r.n_x, fp(r.dst), fp(r.table),
          r.table_count)


# ================================================================ the p x p host steps shared by both columns


@always_inline
def fp(addr: Int) -> F64P:
    return F64P(unsafe_from_address=addr)


def check_slot_means(mean: F64P, p: Int) raises:
    """An X in a device slot (lane w1132c) whose rows hold a NaN or an infinity: a column's float64 sum of float32 words is
    finite when they are, so the means the fit computes say it, in the words of the host's test. p words, once per fit."""
    for j in range(p):  # small-loop(p: covariates)
        if not isfinite(mean[unsafe_offset=j]):
            raise Error("ValueError: CoxPHFitter: X must be finite (NaN or infinity found)")


def check_moments(std: F64P, p: Int) raises:
    """A constant covariate is refused (it has no effect on the partial likelihood and its standardization divides by
    zero): read once per fit, p words."""
    for j in range(p):  # small-loop(p: covariates)
        if not (std[unsafe_offset=j] > 0.0):
            raise Error("ValueError: CoxPHFitter: column " + String(j) + " of X is constant; remove it (a constant "
                        + "covariate has no effect on the partial likelihood)")


def naive_variance(hess: List[Float64], p: Int) raises -> List[Float64]:
    """-H^-1 in standardized units (H penalized, of the last step): the p x p final step."""
    var neg = List[Float64](length=p * p, fill=0.0)
    for q in range(p * p):  # small-loop(p x p)
        neg[q] = -hess[q]
    return chol_inverse64(cholesky(neg, p), p) if p > 0 else List[Float64]()


def unpack_triangle(sums: List[Float64], p: Int) -> List[Float64]:
    var full = List[Float64](length=p * p, fill=0.0)
    for k in range(p):  # small-loop(p x p: the full matrix from its triangle)
        for l in range(k, p):
            full[k * p + l] = sums[tri_index(p, k, l)]
            full[l * p + k] = sums[tri_index(p, k, l)]
    return full^


def publish_fit(r: CoxFitRequest, newton: CoxNewton, scaled: List[Float64], std: F64P):
    """The fitted beta, last step and the variance in the covariates' units, into the door's buffers (p x p)."""
    var p = r.p
    var bo = fp(r.out_beta)
    var go = fp(r.out_grad)
    var ho = fp(r.out_hess)
    var vo = fp(r.out_variance)
    for j in range(p):  # small-loop(p: coefficients)
        bo[unsafe_offset=j] = newton.beta[j]
        go[unsafe_offset=j] = newton.step.grad[j]
    for q in range(p * p):  # small-loop(p x p)
        ho[unsafe_offset=q] = newton.step.hess[q]
    for a in range(p):  # small-loop(p x p: back to the covariates' units)
        for c in range(p):
            vo[unsafe_offset=a * p + c] = scaled[a * p + c] / mul(std[unsafe_offset=a], std[unsafe_offset=c])
    var so = fp(r.out_scalars)
    so[unsafe_offset=COX_OUT_LOGLIK] = newton.step.loglik
    so[unsafe_offset=COX_OUT_ITERATIONS] = Float64(newton.iterations)
    so[unsafe_offset=COX_OUT_CONVERGED] = 1.0 if newton.converged else 0.0


# ================================================================ the host column


def _host_sandwich(res: List[Float64], n: Int, p: Int, cluster: I32P, has_cluster: Bool, n_clusters: Int,
                   vn: List[Float64]) -> List[Float64]:
    """(R V)^T (R V) in standardized units: R the weighted score residuals (summed per cluster when given: the rows
    in (cluster, row) order, one segmented scan, each cluster's last row), V the naive variance. Fixed-order folds."""
    var rows = n
    var rr = res.copy()
    if has_cluster:
        rows = n_clusters
        var corder = narrow_ids(stable_by_code(identity_ids(n), cluster, n_clusters))
        var cres = List[Float64](length=n * p, fill=0.0)
        var cflags = List[Int8](length=n, fill=Int8(0))
        var cop = ip(Int(corder.unsafe_ptr()))
        var clp = ip(Int(cluster))
        var rsp = wp(Int(res.unsafe_ptr()))
        var crp = wp(Int(cres.unsafe_ptr()))
        var cfp = bp(Int(cflags.unsafe_ptr()))
        var units = tasks_for(n, n * p)
        var chunk = host_predict_chunk(n, units)

        def gather(unit: Int) {imm cop, imm clp, imm rsp, imm p, imm crp, imm cfp, imm n, imm chunk}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's cluster-order positions
                cox_cluster_gather_body(q, cop, clp, rsp, p, crp, cfp)

        host_parallelize(gather, units)
        seg_scan_words[False](crp, n, p, 0, p, cfp)
        # the cluster bounds: every code is present (the labels were encoded from these rows), so n_clusters + 1
        var cb = flag_starts32(I8P(unsafe_from_address=Int(cflags.unsafe_ptr())), n)
        rr = List[Float64](length=n_clusters * p, fill=0.0)
        var rrp = wp(Int(rr.unsafe_ptr()))
        var cbp = ip(Int(cb.unsafe_ptr()))
        var c_units = tasks_for(n_clusters, n_clusters * p)
        var c_chunk = host_predict_chunk(n_clusters, c_units)

        def take(unit: Int) {imm cbp, imm crp, imm p, imm rrp, imm n_clusters, imm c_chunk}:
            for c in range(unit * c_chunk, min((unit + 1) * c_chunk, n_clusters)):  # this task's clusters
                cox_cluster_take_body(c, cbp, crp, p, rrp)

        host_parallelize(take, c_units)
        _ = len(cres)
        _ = len(cflags)
        _ = len(cb)
        _ = len(corder)
    var tc = tri_count(p)
    var outer = List[Float64](length=rows * tc, fill=0.0)
    var dv = List[Float64](length=rows * p, fill=0.0)
    var op = wp(Int(outer.unsafe_ptr()))
    var dvp = wp(Int(dv.unsafe_ptr()))
    var rp = wp(Int(rr.unsafe_ptr()))
    var vp = wp(Int(vn.unsafe_ptr()))
    var units = tasks_for(rows, rows * p * p)
    var chunk = host_predict_chunk(rows, units)

    def outers(unit: Int) {imm rows, imm p, imm rp, imm vp, imm dvp, imm op, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # this task's rows
            cox_outer_body(i, rp, vp, dvp, op, p)

    host_parallelize(outers, units)
    var sums = List[Float64](length=tc, fill=0.0)
    fixed_column_sums(F64P(unsafe_from_address=Int(outer.unsafe_ptr())), rows, tc,
                      F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
    _ = len(outer)
    _ = len(dv)
    _ = len(rr)
    return unpack_triangle(sums, p)


def _host_baseline(r: CoxFitRequest, risk: CoxRisk) -> Int:
    """The unique durations ascending, Breslow's hazard per (time, stratum) cell, its cumulative sum over the times
    and the survival, into the door's buffers; returns the number of unique durations."""
    var n = r.n
    var k = r.k
    var t = fp(r.t)
    var ids = sort_ids(t, n)
    var starts = segments(t, ids)
    var u_count = len(starts) - 1
    var otp = fp(r.out_times)
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var stp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var u_units = tasks_for(u_count, u_count)
    var u_chunk = host_predict_chunk(u_count, u_units)

    def uniq(unit: Int) {imm u_count, imm u_chunk, imm otp, imm idp, imm stp, imm t}:
        for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
            otp[unsafe_offset=s] = t[unsafe_offset=idp[unsafe_offset=stp[unsafe_offset=s]]]

    host_parallelize(uniq, u_units)
    var cells_n = u_count * k
    var hp = fp(r.out_hazard)
    var cup = fp(r.out_cumulative)
    var svp = fp(r.out_survival)
    var c_units = tasks_for(cells_n, cells_n)
    var c_chunk = host_predict_chunk(cells_n, c_units)

    def zero(unit: Int) {imm cells_n, imm c_chunk, imm hp}:
        for c in range(unit * c_chunk, min((unit + 1) * c_chunk, cells_n)):  # this task's cells
            hp[unsafe_offset=c] = 0.0

    host_parallelize(zero, c_units)
    var g_count = risk.count
    var gs = ip(Int(risk.stratum.unsafe_ptr()))
    var gt = wp(Int(risk.time.unsafe_ptr()))
    var gd = wp(Int(risk.dw.unsafe_ptr()))
    var g0 = wp(Int(risk.r0.unsafe_ptr()))
    var tw = wp(r.out_times)
    var hw = wp(r.out_hazard)
    var g_units = tasks_for(g_count, g_count * 16)
    var g_chunk = host_predict_chunk(g_count, g_units)

    def cells(unit: Int) {imm g_count, imm g_chunk, imm gs, imm gt, imm gd, imm g0, imm tw, imm u_count, imm k,
                          imm hw}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, g_count)):  # this task's groups
            cox_cells_body(g, gs, gt, gd, g0, tw, u_count, k, hw)

    host_parallelize(cells, g_units)

    def copy(unit: Int) {imm cells_n, imm c_chunk, imm hp, imm cup}:
        for c in range(unit * c_chunk, min((unit + 1) * c_chunk, cells_n)):  # this task's cells
            cup[unsafe_offset=c] = hp[unsafe_offset=c]

    host_parallelize(copy, c_units)
    var first = List[Int8](length=max(u_count, 1), fill=Int8(0))
    first[0] = Int8(1)
    seg_scan_words[False](wp(r.out_cumulative), u_count, k, 0, k, bp(Int(first.unsafe_ptr())))
    var cw = wp(r.out_cumulative)
    var sw = wp(r.out_survival)

    def surv(unit: Int) {imm cells_n, imm c_chunk, imm cw, imm sw}:
        for c in range(unit * c_chunk, min((unit + 1) * c_chunk, cells_n)):  # this task's baseline cells
            cox_exp_neg_body(c, cw, sw)

    host_parallelize(surv, c_units)
    _ = len(first)
    _ = len(ids)
    _ = len(starts)
    return u_count


def cox_fit_host(r: CoxFitRequest) raises:
    """RUN of a Cox fit on the host column (the same steps as survival/survival_device.mojo `cox_fit_device`)."""
    var n = r.n
    var p = r.p
    var moments = column_moments(fp(r.x), n, p)
    var mean = moments[0].copy()
    var std = moments[1].copy()
    var mo = fp(r.out_mean)
    var so = fp(r.out_std)
    for j in range(p):  # small-loop(p: covariates)
        mo[unsafe_offset=j] = mean[j]
        so[unsafe_offset=j] = std[j]
    check_moments(so, p)
    var d = cox_prepare(fp(r.x), fp(r.t), fp(r.e), fp(r.w), I32P(unsafe_from_address=r.codes), r.has_strata,
                        fp(r.entry), r.has_entry, n, p, r.k, mean^, std^)
    var steps = HostCoxSteps(d^)
    var beta0 = List[Float64](length=p, fill=0.0)
    var pen = List[Float64](length=p, fill=0.0)
    var b0 = fp(r.beta0)
    var pp = fp(r.pen)
    for j in range(p):  # small-loop(p: coefficients)
        beta0[j] = b0[unsafe_offset=j]
        pen[j] = pp[unsafe_offset=j]
    var newton = cox_newton(steps, p, n, beta0^, pen, r.options())
    var vn = naive_variance(newton.step.hess, p)
    var risk = cox_risk(steps.d, newton.beta)
    var scaled = vn.copy()
    if r.robust or r.has_cluster:
        var res = cox_score_residuals(steps.d, risk)
        scaled = _host_sandwich(res, n, p, I32P(unsafe_from_address=r.cluster), r.has_cluster, r.n_clusters, vn)
    publish_fit(r, newton, scaled, so)
    var out = fp(r.out_scalars)
    out[unsafe_offset=COX_OUT_TIMES] = Float64(_host_baseline(r, risk))
    var ev_sum = List[Float64](length=1, fill=0.0)
    fixed_column_sums(fp(r.e), n, 1, F64P(unsafe_from_address=Int(ev_sum.unsafe_ptr())))
    out[unsafe_offset=COX_OUT_EVENTS] = ev_sum[0]
    # the concordance of the partial hazards (lifelines: concordance_index(T, -partial hazard, E))
    var eta = List[Float64](length=n, fill=0.0)
    var ep = wp(Int(eta.unsafe_ptr()))
    var sorted_eta = wp(Int(risk.eta.unsafe_ptr()))
    var order = ip(Int(steps.d.order.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def back(unit: Int) {imm n, imm chunk, imm ep, imm sorted_eta, imm order}:
        for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_eta_back_body(q, order, sorted_eta, ep)

    host_parallelize(back, units)
    var etp = F64P(unsafe_from_address=Int(eta.unsafe_ptr()))
    if r.has_strata and r.k > 1:
        # lane SFIX2: lifelines' concordance_index_ of a stratified fit counts the pairs WITHIN each stratum (its
        # property groups _predicted_partial_hazards_ by the strata, skips a one-row stratum, sums the concordant,
        # tied and comparable counts, then takes one ratio); every pair was counted before (CoxPHFitter.oracle case
        # strata: 0.598476 for lifelines' 0.599203). A stratum is a contiguous range of the fit's sorted rows
        # (its starts: the fit's stratum-start flags, steps.d.sstart; steps.d.sb is built only with entry times), where
        # risk.eta is that row's eta; the counts do not depend on the row order.
        var total = PairCounts()
        var bounds = flag_starts32(I8P(unsafe_from_address=Int(steps.d.sstart.unsafe_ptr())), n)
        var stp = Int(steps.d.t.unsafe_ptr())
        var sep = Int(steps.d.e.unsafe_ptr())
        var srp = Int(risk.eta.unsafe_ptr())
        for s in range(len(bounds) - 1):  # driver-loop: over the strata (one concordance count each)
            var lo = Int(bounds[s])
            var m = Int(bounds[s + 1]) - lo
            if m < 2:
                continue
            var rk = F64P(unsafe_from_address=srp + 8 * lo)
            var pc = pair_counts(F64P(unsafe_from_address=stp + 8 * lo), F64P(unsafe_from_address=sep + 8 * lo), rk,
                                 rk, False, m, 0.0)
            for c in range(PC_WORDS):  # small-loop(the six count words, in stratum order)
                total.values[c] += pc.values[c]
        out[unsafe_offset=COX_OUT_CINDEX] = total.cindex()
    else:
        out[unsafe_offset=COX_OUT_CINDEX] = pair_counts(fp(r.t), fp(r.e), etp, etp, False, n, 0.0).cindex()
    out[unsafe_offset=COX_OUT_LL_NULL] = steps.evaluate(List[Float64](length=p, fill=0.0), r.ties).loglik
    _ = len(eta)
    _ = risk^


def cox_predict_host(r: CoxPredictRequest):
    """RUN of a prediction on the host column: one row per unit (`cox_predict_body`)."""
    var m = r.m
    var units = tasks_for(m, m * (3 * r.p + 48 * (r.nt + 1)))  # a time: an exponential and an interpolation
    var chunk = host_predict_chunk(m, units)
    var kind = r.kind
    var qw = bitcast[DType.uint64](r.q)
    var xw = wp(r.x)
    var pw = wp(r.params)
    var mw = wp(r.mean)
    var tw = wp(r.times)
    var nt = r.nt
    var bw = wp(r.base_t)
    var nb = r.nb
    var sp = ip(r.strata)
    var k = r.k
    var cw = wp(r.cumulative)
    var ow = wp(r.out)
    var p = r.p
    # Each evaluation time's baseline row, once per call (not once per row and time).
    var at_list = List[Int32](length=max(nt, 1), fill=Int32(-1))
    var aw = ip(Int(at_list.unsafe_ptr()))
    var t_units = tasks_for(nt, nt)
    var t_chunk = host_predict_chunk(nt, t_units)

    def at_times(unit: Int) {imm nt, imm t_chunk, imm tw, imm bw, imm nb, imm aw}:
        for c in range(unit * t_chunk, min((unit + 1) * t_chunk, nt)):  # this task's evaluation times
            cox_predict_at_body(c, tw, bw, nb, aw)

    if nt > 0:
        host_parallelize(at_times, t_units)

    def rows(unit: Int) {imm m, imm chunk, imm kind, imm qw, imm xw, imm pw, imm mw, imm tw, imm nt, imm aw,
                         imm bw, imm nb, imm sp, imm k, imm cw, imm ow, imm p}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            cox_predict_body(i, kind, qw, xw, pw, mw, tw, nt, aw, bw, nb, sp, k, cw, ow, m, p)

    host_parallelize(rows, units)
    _ = at_list^


def _copy_words(src: F64P, count: Int) -> List[Float64]:
    """A p- or p x p-sized copy of a fitted model's words (the state's own list)."""
    var out = List[Float64](length=max(count, 1), fill=0.0)
    for i in range(count):  # small-loop(p or p x p words of the fitted model)
        out[i] = src[unsafe_offset=i]
    return out^


def _resid_take(r: CoxResidRequest, lpos: List[Int32], picked: List[Int32], has_pick: Bool, order: List[Int32],
                full: List[Float64], cols: Int) -> Int:
    """The output table in lifelines' order L (`cox_resid_take_body`, the device column's body) over row tasks: every
    row of L, or the picked positions (the event rows of a Schoenfeld kind). Writes the row count; returns it."""
    var rows = (len(picked) - 1) if has_pick else r.n
    var lp = ip(Int(lpos.unsafe_ptr()))
    var pk = ip(Int(picked.unsafe_ptr()))
    var op = ip(Int(order.unsafe_ptr()))
    var fw = wp(Int(full.unsafe_ptr()))
    var dst = wp(r.out)
    var idx = wp(r.out_index)
    var units = tasks_for(rows, rows * cols)
    var chunk = host_predict_chunk(rows, units)

    def take(unit: Int) {imm rows, imm chunk, imm pk, imm has_pick, imm lp, imm op, imm fw, imm cols, imm dst,
                         imm idx}:
        for o in range(unit * chunk, min((unit + 1) * chunk, rows)):  # this task's output rows
            cox_resid_take_body(o, pk, has_pick, lp, op, fw, cols, dst, idx)

    if rows > 0:
        host_parallelize(take, units)
    fp(r.out_rows)[unsafe_offset=0] = Float64(rows)
    _ = len(lpos)
    _ = len(picked)
    _ = len(order)
    _ = len(full)
    return rows


def cox_resid_host(r: CoxResidRequest) raises:
    """RUN of CoxPHFitter.compute_residuals on the host column (survival/cox_resid_device.mojo `cox_resid_device`
    step for step). The fit's rows are prepared once (`cox_prepare` with the fitted norm_mean_ / norm_std_, the
    request's strata codes and entry times); beta = params * std. Martingale / deviance: one body per sorted row
    (`cox_martingale_body`) over the fitted baseline. Score: `cox_score_residuals` at beta (the robust variance's
    residuals: lifelines' row form, weighted, standardized units). delta_beta: those times diag(std) V
    (`cox_row_times_body`, lifelines' scaled variance). Schoenfeld kinds: `cox_schoenfeld_on` (the fit's step words at
    beta; the scaled ones n_events_ V r, no shift: lifelines'), placed by caller row. Then every kind's table in
    lifelines' order L (`cox_lifelines_order`), the event rows only for the Schoenfeld kinds. PARALLEL: rows (or events,
    or output rows) over the host workers; the p-sized scaled variance is the one host loop."""
    var n = r.n
    var p = r.p
    var kind = r.kind
    var cols = r.cols()
    var mean = _copy_words(fp(r.mean), p)
    var std = _copy_words(fp(r.std), p)
    var params = _copy_words(fp(r.params), p)
    var variance = _copy_words(fp(r.variance), p * p)
    var beta = List[Float64](length=max(p, 1), fill=0.0)
    for j in range(p):  # small-loop(p: the standardized coefficients)
        beta[j] = mul(params[j], std[j])
    var d = cox_prepare(fp(r.x), fp(r.t), fp(r.e), fp(r.w), I32P(unsafe_from_address=r.codes), r.has_strata,
                        fp(r.entry), r.has_entry, n, p, r.k, mean.copy(), std.copy())
    var full = List[Float64](length=max(n * cols, 1), fill=0.0)
    var fw = wp(Int(full.unsafe_ptr()))
    var none = List[Int32](length=1, fill=Int32(0))
    var units = tasks_for(n, n * (2 * max(cols, p) + 96))  # a row: a baseline search, an exponential, a logarithm
    var chunk = host_predict_chunk(n, units)
    if kind == COX_RESID_MARTINGALE or kind == COX_RESID_DEVIANCE:
        var op = ip(Int(d.order.unsafe_ptr()))
        var xs = wp(Int(d.x.unsafe_ptr()))
        var bw = wp(Int(beta.unsafe_ptr()))
        var ts = wp(Int(d.t.unsafe_ptr()))
        var es = wp(Int(d.e.unsafe_ptr()))
        var st = ip(Int(d.stratum.unsafe_ptr()))
        var ens = wp(Int(d.en.unsafe_ptr()))
        var bt = wp(r.base_t)
        var cum = wp(r.cumulative)
        var nb = r.nb
        var k = r.k
        var deviance = kind == COX_RESID_DEVIANCE
        var entry = r.has_entry

        def mart(unit: Int) {imm n, imm chunk, imm op, imm xs, imm bw, imm p, imm ts, imm es, imm st, imm ens, imm bt,
                             imm nb, imm cum, imm k, imm fw, imm deviance, imm entry}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
                if deviance:
                    if entry:
                        cox_martingale_body[True, True](q, op, xs, bw, p, ts, es, st, ens, bt, nb, cum, k, fw)
                    else:
                        cox_martingale_body[True, False](q, op, xs, bw, p, ts, es, st, ens, bt, nb, cum, k, fw)
                elif entry:
                    cox_martingale_body[False, True](q, op, xs, bw, p, ts, es, st, ens, bt, nb, cum, k, fw)
                else:
                    cox_martingale_body[False, False](q, op, xs, bw, p, ts, es, st, ens, bt, nb, cum, k, fw)

        host_parallelize(mart, units)
        var lpos = cox_lifelines_order(d)
        _ = _resid_take(r, lpos, none, False, d.order, full, cols)
    elif kind == COX_RESID_SCORE or kind == COX_RESID_DELTA_BETA:
        var risk = cox_risk(d, beta)
        var res = cox_score_residuals(d, risk)
        if kind == COX_RESID_SCORE:
            swap(full, res)
        else:
            var sv = cox_scaled_variance(fp(r.variance), fp(r.std), p)
            var rsp = wp(Int(res.unsafe_ptr()))
            var svp = wp(Int(sv.unsafe_ptr()))
            fw = wp(Int(full.unsafe_ptr()))

            def times(unit: Int) {imm n, imm chunk, imm rsp, imm svp, imm fw, imm p}:
                for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                    cox_row_times_body(i, rsp, svp, fw, p)

            host_parallelize(times, units)
            _ = len(sv)
        var lpos = cox_lifelines_order(d)
        _ = _resid_take(r, lpos, none, False, d.order, full, cols)
        _ = len(res)
        _ = risk^
    else:
        var steps = HostCoxSteps(d^)
        var zeros = List[Float64](length=max(p, 1), fill=0.0)
        var sch = cox_schoenfeld_on(steps, n, p, std, params, zeros, variance, r.ties, r.scale_events)
        var e_count = sch.count
        var src = wp(Int(sch.residuals.unsafe_ptr())) if kind == COX_RESID_SCHOENFELD else wp(
            Int(sch.scaled.unsafe_ptr()))
        var pk = ip(Int(sch.picked.unsafe_ptr()))
        var op = ip(Int(steps.d.order.unsafe_ptr()))
        var e_units = tasks_for(e_count, e_count * p)
        var e_chunk = host_predict_chunk(e_count, e_units)

        def scatter(unit: Int) {imm e_count, imm e_chunk, imm n, imm p, imm pk, imm op, imm src, imm fw}:
            for q in range(unit * e_chunk, min((unit + 1) * e_chunk, e_count)):  # this task's events
                cox_sch_scatter_body(q, n, p, pk, op, src, fw)

        if e_count > 0:
            host_parallelize(scatter, e_units)
        var lpos = cox_lifelines_order(steps.d)
        var flags = List[Int8](length=max(n, 1), fill=Int8(0))
        var flp = bp(Int(flags.unsafe_ptr()))
        var lp = ip(Int(lpos.unsafe_ptr()))
        var es = wp(Int(steps.d.e.unsafe_ptr()))

        def mark(unit: Int) {imm n, imm chunk, imm lp, imm es, imm flp}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions of L
                cox_lflag_body(q, lp, es, flp)

        host_parallelize(mark, units)
        var picked = flag_starts32(I8P(unsafe_from_address=Int(flags.unsafe_ptr())), n)
        _ = _resid_take(r, lpos, picked, True, steps.d.order, full, cols)
        _ = len(zeros)
        _ = len(flags)
        _ = sch^
        _ = steps^
    _ = len(none)
    _ = len(beta)
    _ = len(full)


def _negated(src: F64P, n: Int) -> List[Float64]:
    var out = List[Float64](length=n, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def neg(unit: Int) {imm src, imm op, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            op[unsafe_offset=i] = -src[unsafe_offset=i]

    host_parallelize(neg, units)
    return out^


def metric_host(r: MetricRequest) raises:
    """RUN of a survival metric on the host column."""
    var n = r.n
    var t = fp(r.t)
    var e = fp(r.e)
    if r.op == RUN_PAIRS:
        var risk = _negated(fp(r.risk), n) if r.negate else List[Float64]()
        var rp = F64P(unsafe_from_address=Int(risk.unsafe_ptr())) if r.negate else fp(r.risk)
        var weights = List[Float64](length=n if r.weighted else 1, fill=0.0)
        var wptr = F64P(unsafe_from_address=Int(weights.unsafe_ptr()))
        if r.weighted:
            var g = censoring_estimate(fp(r.train_t), fp(r.train_e), r.ntr)
            ipcw_weights(g, t, e, n, True, r.tau, r.has_tau, wptr)
        var counts = pair_counts(t, e, rp, wptr if r.weighted else rp, r.weighted, n, r.tol)
        var o = fp(r.out)
        for c in range(PC_WORDS):  # small-loop(the six count words)
            o[unsafe_offset=c] = counts.values[c]
        _ = len(risk)
        _ = len(weights)
        return
    var g = censoring_estimate(fp(r.train_t), fp(r.train_e), r.ntr)
    if r.op == RUN_AUC:
        var weights = List[Float64](length=n, fill=0.0)
        var wptr = F64P(unsafe_from_address=Int(weights.unsafe_ptr()))
        ipcw_weights(g, t, e, n, False, 0.0, False, wptr)
        dynamic_auc(t, e, fp(r.risk), r.cols, wptr, n, fp(r.times), r.nt, r.tol, fp(r.out))
        var auc = List[Float64](length=r.nt, fill=0.0)
        var ao = fp(r.out)
        for c in range(r.nt):  # small-loop(evaluation times)
            auc[c] = ao[unsafe_offset=c]
        var km = step_curve(t, e, n, False)
        var surv = curve_values_at(km, fp(r.times), r.nt)
        var mo = fp(r.out_scalar)
        mo[unsafe_offset=0] = mean_auc(auc, surv)
        _ = len(weights)
        return
    brier_terms(t, e, fp(r.risk), n, fp(r.times), r.nt, g, fp(r.out))
    if r.nt >= 2:
        var tp = fp(r.times)
        var io = fp(r.out_scalar)
        io[unsafe_offset=0] = trapezoid(fp(r.out), tp, r.nt) / (tp[unsafe_offset=r.nt - 1] - tp[unsafe_offset=0])


def run_host(address: Int, count: Int) raises:
    """RUN of a request on the host column."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op == RUN_COX_FIT:
        cox_fit_host(CoxFitRequest.read(reader))
    elif op == RUN_COX_FIT_MANY:
        # lane design-choices (decision 2): the host column reads the caller's arrays in place, so the fits run one
        # after another as before; a refused fit is marked (COX_OUT_FAILED) for the caller to name it
        var fits = CoxFitRequest.read_many(reader)
        for i in range(len(fits)):  # driver-loop: over the fits (the causes: a handful), each parallel inside
            try:
                cox_fit_host(fits[i])
            except error:
                fp(fits[i].out_scalars)[unsafe_offset=COX_OUT_FAILED] = 1.0
                raise error^
    elif op == RUN_COX_PREDICT:
        cox_predict_host(CoxPredictRequest.read(reader))
    elif op == RUN_COX_RESID:
        cox_resid_host(CoxResidRequest.read(reader))
    elif op == RUN_PAIRS or op == RUN_AUC or op == RUN_BRIER:
        metric_host(MetricRequest.read(op, reader))
    elif op == RUN_LOGRANK:
        logrank_host(LogrankRequest.read(reader))
    elif op == RUN_KM_FIT:
        km_fit_host(KmFitRequest.read(reader))
    elif op == RUN_KM_AT:
        km_at_host(KmAtRequest.read(reader))
    else:
        raise Error("RuntimeError: unknown survival request " + String(op))
