# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TIME-VARYING COX REGRESSION ON START-STOP INTERVALS (lane NEW-BIOMED, 2026-12-06): lifelines'
`CoxTimeVaryingFitter` and R's `coxph(Surv(start, stop, event) ~ ...)`, on the Cox kernels of survival/cox.mojo.

ONE BODY: THE COUNTING-PROCESS RISK SET IS LEFT TRUNCATION. A subject contributes one row per observation interval
(start, stop], with the covariates that held on it and the event flag of its end. At an event time t the risk set is
every interval with start < t <= stop: exactly the risk set the Cox fit already forms with left truncation, a row at
risk on (entry, duration] (survival/cox.mojo module note, LEFT TRUNCATION: the rows scanned at time >= t, less the
rows of the stratum whose entry is >= t). So a start-stop fit IS the existing fit with entry = start and duration =
stop, one row per interval: the same request (survival/run.mojo `CoxFitRequest`, operation RUN_COX_FIT), the same
host column (`run_host`) and the same device column (survival/native_entry.mojo `survival_native_v1`), the same
Efron and Breslow tie terms, strata, weights, elastic-net penalty and Newton loop. Nothing of the kernel is copied
here. Boundary cases follow from the half-open interval: an event exactly at another interval's start does NOT
count that interval at risk (start < t is strict); an event exactly at another interval's stop DOES (t <= stop);
a subject changing exposure at time s has an interval ending at s and the next starting at s, so it is at risk at
every t exactly once.

WHAT THIS FILE ADDS around the shared fit:
  - THE TABLE (`CoxTvTable`): the long table as the caller holds it (lifelines takes a DataFrame and names the
    columns; the C form takes the table as one row-major float32 matrix and names the columns by position), split
    into the covariates (every column that has no role, in table order), start, stop, event, weight, stratum and
    subject id, with lifelines' refusals (`_check_values`): non-finite values, a stop before its start, an event on
    a zero-length interval, a non-positive weight. One parallel pass over the rows; the per-task flags and the
    covariates' minimum and maximum (the constant-column refusal) combine in task order (exact: booleans, min, max).
  - THE CODES: strata and subject ids (any numeric labels) as 0 .. k-1 in ascending label order, through the one
    parallel stable sort (survival/common.mojo `sort_ids`, `segments`): part of admitting the table (WHERE THE LABELS
    ARE READ, below).
  - THE REQUEST (`CoxTvPlan`): the `CoxFitRequest` words with entry = start, its float64 buffers, owned by the plan
    until the fit is finished. robust=True: the sandwich variance with the score residuals summed per subject when
    an id column is given (R's cluster(id)), per interval otherwise (survival/run.mojo `_host_sandwich`).
  - THE FINISH (`cox_tv_finish`): lifelines' published form (survival/cox_door_run.mojo `cox_fit_summary`, the one
    summary body of CoxPHFitter): params_ = beta / std, the naive variance -H^-1 / (std std^T) (kept as
    variance_matrix_ also for robust fits, as lifelines), the intervals, z, p, -log2 p; the baseline cumulative
    hazard at the EVENT times only (lifelines' CoxTimeVaryingFitter indexes it by the unique stop times of events;
    the shared fit reports every unique stop time, whose rows without events add zero hazard, so they are dropped:
    `cox_tv_event_rows`), per stratum as R's basehaz (lifelines pools the strata in its baseline; with no strata
    the two agree).
  - THE CONCORDANCE OF START-STOP DATA (`tv_concordance_row_body`): Harrell's C over risk sets, R's form for
    counting-process data: each event interval is compared with every other interval of its stratum at risk at
    its time (start < t <= stop), an interval with an event at the same time excluded (a tied time); concordant
    when the event's linear predictor is the larger, a tie in the predictor counts one half. Integer counts (twice
    the concordant pairs plus the tied ones, and the comparable pairs) per event row, so the sum is exact in any
    order. Cost: O(events x rows), one event row per host task or device thread; asked only by a fit, once.

THE PREDICTIONS reuse the fitted model's `cox_predict_body` (survival/cox.mojo) through `CoxPredictRequest`: the
partial hazard exp((x - norm_mean) . params) and its log, as lifelines' `predict_partial_hazard` /
`predict_log_partial_hazard` (lifelines centres by the training means, multiplies by params_).

STATE: none at module level; a plan owns its buffers for one fit.
"""
from std.math import inf, nan, sqrt
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, mul, logd, expd, tasks_for, sort_ids, segments
from survival.scan import I8P, flag_starts32
from survival.run import (
    CoxFitRequest, CoxPredictRequest, Words, COX_OUT_LOGLIK, COX_OUT_LL_NULL, COX_OUT_EVENTS, COX_OUT_ITERATIONS,
    COX_OUT_CONVERGED, COX_OUT_TIMES, COX_OUT_WORDS,
)
from survival.cox import COX_EFRON, COX_BRESLOW, COX_PARTIAL_HAZARD, COX_LOG_PARTIAL_HAZARD
from survival.cox_door_run import CoxSummary, cox_fit_summary, cox_naive_variance_units, cox_aic_partial, cox_lr_test
from survival.w64 import WP64, IP32, W_ZERO, wadd, wsub, wmul, wlt, wle, weq, wp, ip, floats_of, places_of
from survival.cox_tv_formula import (
    tv_formula_categories, tv_formula_covariates, tv_formula_columns, tv_formula_width,
    TV_FACTOR_COLUMN, TV_FACTOR_WORDS,
)

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The estimator's name in its refusal texts.
comptime COX_TV_NAME = "CoxTimeVaryingFitter"
#: lifelines CoxTimeVaryingFitter's Newton defaults AS ITS CODE RUNS THEM (audit-new-biomed, 2026-12-06, from
#: lifelines/fitters/cox_time_varying_fitter.py `_newton_raphson_for_efron_model(step_size=0.95, precision=1e-8,
#: r_precision=1e-9, max_steps=50)`; its `fit` docstring's 1e-07 / 500 are not what runs). Its relative
#: log-likelihood rule never fires (`previous_ll` stays 0 and the rule needs previous_ll > 0), so the C form's
#: r_precision default is 0, which turns the shared loop's rule off. The softabs sharpness of its L1 term is
#: 1.5^i (`penalizer(beta, 1.5**i)`), and it stops unconverged at a step size <= 1e-4. The penalty is CoxPHFitter's
#: scale with n the table's ROWS (intervals): n * penalizer * (l1_ratio softabs(beta) + (1 - l1_ratio) beta^2 / 2).
#: checks/native_tests/oracle_biomed_suite.mojo compares these words with the ones the fixture generator reads from
#: the installed lifelines and fails loudly when they differ.
comptime COX_TV_STEP_SIZE = 0.95
comptime COX_TV_PRECISION = 1.0e-8
comptime COX_TV_R_PRECISION = 0.0
comptime COX_TV_MAX_STEPS = 50
comptime COX_TV_SOFT_BASE = 1.5
comptime COX_TV_MIN_STEP = 0.0001
#: A role column given as "none".
comptime COX_TV_NO_COLUMN = -1

# The refusal texts (lifelines 0.30 fitters/cox_time_varying_fitter.py `fit` and utils `_check_values`: the words a
# lifelines user knows; a column index outside the table is the C form's own words, lifelines names a missing key)
comptime _NAN_TEXT = "TypeError: NaNs were detected in the dataset. Try using pd.isnull to find the problematic values."
comptime _INF_TEXT = "TypeError: Infs were detected in the dataset."
comptime _STOP_TEXT = "ValueError: There exist values in the `stop_col` column that are less than `start_col`."
comptime _DEATH_TEXT = "ValueError: The dataset provided has subjects that die on the day of entry. (start == stop). This is not allowed."
comptime _WEIGHT_TEXT = "ValueError: values in weights_col must be positive."
comptime _EMPTY_TEXT = "ValueError: CoxTimeVaryingFitter: the table has no rows"
comptime _NO_COVARIATE_TEXT = "ValueError: CoxTimeVaryingFitter: the table has no covariate column (every column has a role: start, stop, event, id, weights or strata)"


# ================================================================ the bodies (host tasks and device threads)


@always_inline
def tv_eta_body(i: Int, x: WP64, mean: WP64, params: WP64, p: Int, eta: WP64):
    """Row i's linear predictor (x - mean) . params, covariates ascending (lifelines' predict_log_partial_hazard;
    the same fold as `cox_predict_body`)."""
    var s = W_ZERO
    for j in range(p):  # covariates, ascending
        s = wadd(s, wmul(wsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j]), params[unsafe_offset=j]))
    eta[unsafe_offset=i] = s


@always_inline
def tv_concordance_row_body(i: Int, start: WP64, stop: WP64, event: WP64, eta: WP64, strata: IP32,
                            has_strata: Bool, n: Int, counts: MutPointer[Int64, MutAnyOrigin]):
    """Event row i's comparable pairs (module note, THE CONCORDANCE OF START-STOP DATA): counts[2 i] = twice the
    concordant pairs plus the tied ones, counts[2 i + 1] = the comparable pairs. A censored row writes zeros."""
    var twice = Int64(0)
    var pairs = Int64(0)
    if not weq(event[unsafe_offset=i], W_ZERO):
        var t = stop[unsafe_offset=i]
        var s = strata[unsafe_offset=i] if has_strata else Int32(0)
        var ei = eta[unsafe_offset=i]
        for j in range(n):  # every interval: is it at risk at t, in i's stratum, not an event at t?
            if j == i:
                continue
            if has_strata and strata[unsafe_offset=j] != s:
                continue
            if not (wlt(start[unsafe_offset=j], t) and wle(t, stop[unsafe_offset=j])):
                continue
            if weq(stop[unsafe_offset=j], t) and not weq(event[unsafe_offset=j], W_ZERO):
                continue
            pairs += 1
            if wlt(eta[unsafe_offset=j], ei):
                twice += 2
            elif weq(eta[unsafe_offset=j], ei):
                twice += 1
    counts[unsafe_offset=2 * i] = twice
    counts[unsafe_offset=2 * i + 1] = pairs


def par_copy64(dst: F64P, src: F64P, count: Int):
    """`count` float64 words from `src` to `dst`, chunked across the host cores (an entry's copy into a caller's
    buffer: never a serial loop over rows)."""
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def copy(unit: Int) {imm count, imm chunk, imm dst, imm src}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            dst[unsafe_offset=i] = src[unsafe_offset=i]

    if count > 0:
        host_parallelize(copy, units)


# ================================================================ the table


#: `CoxTvTable.slots`: the word of each column of a table that lies on the device
comptime TV_SLOT_X = 0
comptime TV_SLOT_START = 1
comptime TV_SLOT_STOP = 2
comptime TV_SLOT_EVENT = 3
comptime TV_SLOT_WEIGHT = 4
comptime TV_SLOT_STRATA = 5
comptime TV_SLOT_IDS = 6
comptime TV_SLOTS = 7


struct CoxTvTable(Movable):
    """The long table split by role (module note, THE TABLE). Float64 columns; codes 0 .. k-1. Of a table that lies in a
    slot of the device (survival/cox_tv_there.mojo) `slots` holds the address word of each column's own slot (0: none),
    which the split's caller keeps past the fit, and the lists here are empty; empty for a host table."""
    var slots: List[Int]
    var n: Int
    var p: Int
    var covariates: List[Int]      # the table columns that are covariates, in table order
    var x: List[Float64]           # n x p, row-major
    var start: List[Float64]
    var stop: List[Float64]
    var event: List[Float64]       # 0 / 1 (lifelines reads any nonzero value as True)
    var weight: List[Float64]
    var has_strata: Bool
    var strata: List[Int32]
    var k: Int
    var strata_labels: List[Float64]
    var has_id: Bool
    var ids: List[Int32]
    var n_subjects: Int
    var factors: List[Float64]     # a formula's covariates (survival/cox_tv_formula.mojo, THE COVARIATES), else empty
    var source: Int                # the float32 table a device fit makes a formula's covariates from (x is then empty)
    var source_cols: Int

    def __init__(out self):
        self.slots = List[Int]()
        self.source = 0
        self.source_cols = 0
        self.factors = List[Float64]()
        self.n = 0
        self.p = 0
        self.covariates = List[Int]()
        self.x = List[Float64]()
        self.start = List[Float64]()
        self.stop = List[Float64]()
        self.event = List[Float64]()
        self.weight = List[Float64]()
        self.has_strata = False
        self.strata = List[Int32](length=1, fill=Int32(0))
        self.k = 1
        self.strata_labels = List[Float64]()
        self.has_id = False
        self.ids = List[Int32](length=1, fill=Int32(0))
        self.n_subjects = 0


struct CoxTvRoles(Copyable, Movable):
    """The columns of the long table by position (lifelines names them; COX_TV_NO_COLUMN: not given)."""
    var start_col: Int
    var stop_col: Int
    var event_col: Int
    var id_col: Int
    var weights_col: Int
    var strata_col: Int

    def __init__(out self, start_col: Int, stop_col: Int, event_col: Int, id_col: Int, weights_col: Int,
                 strata_col: Int):
        self.start_col = start_col
        self.stop_col = stop_col
        self.event_col = event_col
        self.id_col = id_col
        self.weights_col = weights_col
        self.strata_col = strata_col


def _role_check(col: Int, c: Int, name: String, required: Bool) raises:
    if col == COX_TV_NO_COLUMN and not required:
        return
    if col < 0 or col >= c:
        raise Error("KeyError: CoxTimeVaryingFitter: " + name + " " + String(col) + " is not a column of the table ("
            + String(c) + " columns, numbered from 0)")


def cox_tv_roles_check(roles: CoxTvRoles, c: Int) raises -> List[Int]:
    """The roles' refusals (each in range, no column given two roles) and the covariate columns (the rest, in table
    order). Once per fit."""
    _role_check(roles.start_col, c, "start_col", True)
    _role_check(roles.stop_col, c, "stop_col", True)
    _role_check(roles.event_col, c, "event_col", True)
    _role_check(roles.id_col, c, "id_col", False)
    _role_check(roles.weights_col, c, "weights_col", False)
    _role_check(roles.strata_col, c, "strata", False)
    var role = List[Int](length=max(c, 1), fill=0)
    var given: List[Int] = [roles.start_col, roles.stop_col, roles.event_col, roles.id_col, roles.weights_col,
                            roles.strata_col]
    for r in range(len(given)):  # small-loop(the six roles)
        var col = given[r]
        if col == COX_TV_NO_COLUMN:
            continue
        if role[col] != 0:
            raise Error("ValueError: CoxTimeVaryingFitter: column " + String(col)
                + " is given two roles (start_col, stop_col, event_col, id_col, weights_col and strata name distinct"
                + " columns)")
        role[col] = r + 1
    var covariates = List[Int]()
    for col in range(c):  # small-loop(the table's columns)
        if role[col] == 0:
            covariates.append(col)
    if len(covariates) == 0:
        raise Error(_NO_COVARIATE_TEXT)
    return covariates^


#: The per-task flag words of the table pass.
comptime _FLAG_NAN = 0
comptime _FLAG_INF = 1
comptime _FLAG_STOP = 2
comptime _FLAG_DEATH = 3
comptime _FLAG_WEIGHT = 4
comptime _FLAGS = 5


# WHERE THE LABELS ARE READ, AND WHY THERE (strata, ids and the values of a formula's C() columns; lane w1005). They are
# encoded on the host for a fit on either column: this is UNPACK of a host table at the public boundary, beside the role
# split and the refusals of `cox_tv_table`, not a step of the fit. A label is a name. It is compared and numbered, never
# added or multiplied, and the fit reads the codes (or, for C(), one compare a row, which `tv_factor_cell_body` makes on
# the column that runs). Their number has to be known before the fit's buffers are made: the strata give the tables' rows
# (`CoxTvPlan`), C() the number of covariates p, and both are published (strata_, formula_factors_). A call whose labels
# already lie on the device has them coded there (survival/cox_tv_diag_device.mojo `strata_codes_on`): nothing is
# brought home to be coded. mixedmodels/common.mojo `mm_layout` draws the same line for the groups.


def distinct_labels(keys: F64P, n: Int) -> List[Float64]:
    """The distinct values of n numeric labels, ascending: `encode_codes`' labels, for a caller that wants no codes (a
    C() column, whose rows the fit's own column compares with them)."""
    var ids = sort_ids(keys, n)
    var starts = segments(keys, ids)
    var labels = List[Float64](length=max(len(starts) - 1, 1), fill=0.0)
    for s in range(len(starts) - 1):  # small-loop(the distinct values: a covariate each)
        labels[s] = keys[unsafe_offset=ids[starts[s]]]
    return labels^


def encode_codes(keys: F64P, n: Int) -> Tuple[List[Int32], List[Float64]]:
    """Numeric labels as codes 0 .. k-1 in ascending label order (the stable parallel sort, then one task per unique
    label writes its rows' code), and the k labels."""
    var ids = sort_ids(keys, n)
    var starts = segments(keys, ids)
    var k = len(starts) - 1
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var labels = List[Float64](length=max(k, 1), fill=0.0)
    var idp = places_of(ids)
    var stp = places_of(starts)
    var cp = I32P(unsafe_from_address=Int(codes.unsafe_ptr()))
    var lp = floats_of(labels)
    var units = tasks_for(k, n)
    var chunk = host_predict_chunk(k, units)

    def place(unit: Int) {imm k, imm chunk, imm idp, imm stp, imm cp, imm lp, imm keys}:
        for s in range(unit * chunk, min((unit + 1) * chunk, k)):  # this task's unique labels
            lp[unsafe_offset=s] = keys[unsafe_offset=idp[unsafe_offset=stp[unsafe_offset=s]]]
            for q in range(stp[unsafe_offset=s], stp[unsafe_offset=s + 1]):  # the label's rows
                cp[unsafe_offset=idp[unsafe_offset=q]] = Int32(s)

    if k > 0:
        host_parallelize(place, units)
    _ = len(ids)
    _ = len(starts)
    return (codes^, labels^)


def cox_tv_formula_table(address: Int, n: Int, c: Int, roles: CoxTvRoles, var formula: List[UInt8],
                         on_host: Bool) raises -> CoxTvTable:
    """`cox_tv_table` with the covariates of `formula` (UTF-8 bytes; survival/cox_tv_formula.mojo) for the columns
    without a role: the same split and refusals, then the formula's columns over the same rows, made here for the host
    column and by the fit itself on a device (`source`: the caller's table, which outlives the fit). A column the
    formula leaves out may be constant. The distinct values of a C() column are read here for either column (WHERE THE
    LABELS ARE READ, above). Once per fit given a formula."""
    var made = cox_tv_table(address, n, c, roles, False)
    var role = cox_tv_formula_roles(made, c)
    var levels = List[List[Float64]]()
    for _ in range(c):  # small-loop(the table's columns)
        levels.append(List[Float64]())
    var categories = tv_formula_categories(formula, role)
    var tp = F32P(unsafe_from_address=address)
    for g in range(len(categories)):  # small-loop(the formula's C() columns)
        var col = categories[g]
        var keys = List[Float64](length=n, fill=0.0)
        var kp = floats_of(keys)
        var units = tasks_for(n, n)
        var chunk = host_predict_chunk(n, units)

        def column(unit: Int) {imm n, imm c, imm col, imm chunk, imm tp, imm kp}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                kp[unsafe_offset=i] = Float64(tp[unsafe_offset=i * c + col])

        host_parallelize(column, units)
        levels[col] = distinct_labels(kp, n)
        _ = len(keys)
    cox_tv_formula_covariates(made, formula^, role, levels)
    if on_host:
        made.x = tv_formula_columns(address, n, c, made.factors, True)
    else:
        made.x = List[Float64](length=1, fill=0.0)
        made.source = address
        made.source_cols = c
    return made^


def cox_tv_formula_roles(made: CoxTvTable, c: Int) -> List[Int]:
    """0 for each of the c columns of a table a formula may name (those without a role), 1 for the others."""
    var role = List[Int](length=c, fill=1)
    for j in range(len(made.covariates)):  # small-loop(the table's columns)
        role[made.covariates[j]] = 0
    return role^


def cox_tv_formula_covariates(mut made: CoxTvTable, var formula: List[UInt8], role: List[Int],
                              levels: List[List[Float64]]) raises:
    """The covariates of `formula` for the columns without a role, in `made`: their factors, their number, and
    covariate_columns_. `levels`: the distinct values of each C() column."""
    made.factors = tv_formula_covariates(formula^, role, levels)
    made.p = tv_formula_width(made.factors)
    # covariate_columns_: the table's column of a covariate that is one, -1 of a product, a power or a value of C()
    var columns = List[Int](length=made.p, fill=COX_TV_NO_COLUMN)
    var count = List[Int](length=made.p, fill=0)
    for f in range(len(made.factors) // TV_FACTOR_WORDS):  # small-loop(the covariates' factors)
        var j = Int(made.factors[TV_FACTOR_WORDS * f])
        count[j] += 1
        if count[j] == 1 and Int(made.factors[TV_FACTOR_WORDS * f + 1]) == TV_FACTOR_COLUMN:
            columns[j] = Int(made.factors[TV_FACTOR_WORDS * f + 2])
        else:
            columns[j] = COX_TV_NO_COLUMN
    made.covariates = columns^


def cox_tv_table(table: Int, n: Int, c: Int, roles: CoxTvRoles, refuse_constant: Bool = True) raises -> CoxTvTable:
    """The long table (row-major float32 n x c at `table`) split by role with lifelines' refusals (module note).
    `refuse_constant` False: the covariates are a formula's, which has its own test (`cox_tv_formula_table`)."""
    if n < 1:
        raise Error(_EMPTY_TEXT)
    var covariates = cox_tv_roles_check(roles, c)
    var p = len(covariates)
    var out = CoxTvTable()
    out.n = n
    out.p = p
    out.x = List[Float64](length=n * p, fill=0.0)
    out.start = List[Float64](length=n, fill=0.0)
    out.stop = List[Float64](length=n, fill=0.0)
    out.event = List[Float64](length=n, fill=0.0)
    out.weight = List[Float64](length=n, fill=1.0)
    var strata_keys = List[Float64](length=n if roles.strata_col >= 0 else 1, fill=0.0)
    var id_keys = List[Float64](length=n if roles.id_col >= 0 else 1, fill=0.0)
    var tp = F32P(unsafe_from_address=table)
    var cov = places_of(covariates)
    var xp = floats_of(out.x)
    var sp = floats_of(out.start)
    var op = floats_of(out.stop)
    var ep = floats_of(out.event)
    var wq = floats_of(out.weight)
    var skp = floats_of(strata_keys)
    var ikp = floats_of(id_keys)
    var units = tasks_for(n, n * c)
    var chunk = host_predict_chunk(n, units)
    # per task: the five flags, then each covariate's (min, max)
    var task_words = _FLAGS + 2 * p
    var flags = List[Float64](length=units * task_words, fill=0.0)
    var fp_ = floats_of(flags)
    var sc = roles.start_col
    var oc = roles.stop_col
    var ec = roles.event_col
    var wc = roles.weights_col
    var stc = roles.strata_col
    var idc = roles.id_col

    def gather(unit: Int) {imm n, imm c, imm p, imm chunk, imm tp, imm cov, imm xp, imm sp, imm op, imm ep, imm wq,
                           imm skp, imm ikp, imm fp_, imm task_words, imm sc, imm oc, imm ec, imm wc, imm stc,
                           imm idc}:
        var f = fp_.unsafe_offset(unit * task_words)
        var first = True
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var row = tp.unsafe_offset(i * c)
            for col in range(c):  # the row's cells: NaN and infinity anywhere in the table
                var v = Float64(row[unsafe_offset=col])
                if v != v:
                    f[unsafe_offset=_FLAG_NAN] = 1.0
                elif v == inf[DType.float64]() or v == -inf[DType.float64]():
                    f[unsafe_offset=_FLAG_INF] = 1.0
            for j in range(p):  # covariates, in table order
                var v = Float64(row[unsafe_offset=cov[unsafe_offset=j]])
                xp[unsafe_offset=i * p + j] = v
                if first or v < f[unsafe_offset=_FLAGS + 2 * j]:
                    f[unsafe_offset=_FLAGS + 2 * j] = v
                if first or v > f[unsafe_offset=_FLAGS + 2 * j + 1]:
                    f[unsafe_offset=_FLAGS + 2 * j + 1] = v
            first = False
            var a = Float64(row[unsafe_offset=sc])
            var b = Float64(row[unsafe_offset=oc])
            var e = 1.0 if Float64(row[unsafe_offset=ec]) != 0.0 else 0.0
            sp[unsafe_offset=i] = a
            op[unsafe_offset=i] = b
            ep[unsafe_offset=i] = e
            if b < a:
                f[unsafe_offset=_FLAG_STOP] = 1.0
            elif b == a and e != 0.0:
                f[unsafe_offset=_FLAG_DEATH] = 1.0
            if wc >= 0:
                var w = Float64(row[unsafe_offset=wc])
                wq[unsafe_offset=i] = w
                if not (w > 0.0):
                    f[unsafe_offset=_FLAG_WEIGHT] = 1.0
            if stc >= 0:
                skp[unsafe_offset=i] = Float64(row[unsafe_offset=stc])
            if idc >= 0:
                ikp[unsafe_offset=i] = Float64(row[unsafe_offset=idc])

    host_parallelize(gather, units)
    # combine the tasks in task order (booleans, min and max: exact in any order)
    var any_flag = List[Bool](length=_FLAGS, fill=False)
    var lo = List[Float64](length=p, fill=0.0)
    var hi = List[Float64](length=p, fill=0.0)
    var seen = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        var at = u * task_words
        if u * chunk >= n:
            continue
        for q in range(_FLAGS):  # small-loop(the five flags)
            if flags[at + q] != 0.0:
                any_flag[q] = True
        for j in range(p):  # small-loop(p: covariates)
            var a = flags[at + _FLAGS + 2 * j]
            var b = flags[at + _FLAGS + 2 * j + 1]
            if not seen or a < lo[j]:
                lo[j] = a
            if not seen or b > hi[j]:
                hi[j] = b
        seen = True
    if any_flag[_FLAG_NAN]:
        raise Error(_NAN_TEXT)
    if any_flag[_FLAG_INF]:
        raise Error(_INF_TEXT)
    if any_flag[_FLAG_STOP]:
        raise Error(_STOP_TEXT)
    if any_flag[_FLAG_DEATH]:
        raise Error(_DEATH_TEXT)
    if any_flag[_FLAG_WEIGHT]:
        raise Error(_WEIGHT_TEXT)
    for j in range(p):  # small-loop(p: covariates)
        if lo[j] == hi[j] and n > 1 and refuse_constant:
            raise Error("ValueError: CoxTimeVaryingFitter: covariate column " + String(covariates[j])
                + " of the table is constant; remove it (a constant covariate has no effect on the partial"
                + " likelihood)")
    if stc >= 0:
        var coded = encode_codes(skp, n)
        out.strata = coded[0].copy()
        out.strata_labels = coded[1].copy()
        out.k = len(out.strata_labels)
        out.has_strata = out.k > 1
        if not out.has_strata:
            out.strata = List[Int32](length=n, fill=Int32(0))
    if idc >= 0:
        var coded = encode_codes(ikp, n)
        out.ids = coded[0].copy()
        out.n_subjects = len(coded[1])
        out.has_id = True
    else:
        out.n_subjects = n
    out.covariates = covariates^
    _ = len(flags)
    _ = len(strata_keys)
    _ = len(id_keys)
    return out^


# ================================================================ the request and its finish


struct CoxTvOptions(Copyable, Movable):
    """The fit's settings, resolved once by the caller (the schema's words)."""
    var ties: Int
    var penalizer: Float64
    var l1_ratio: Float64
    var robust: Bool
    var alpha: Float64
    var step_size: Float64
    var precision: Float64
    var r_precision: Float64
    var max_steps: Int

    def __init__(out self):
        self.ties = COX_EFRON
        self.penalizer = 0.0
        self.l1_ratio = 0.0
        self.robust = False
        self.alpha = 0.05
        self.step_size = COX_TV_STEP_SIZE
        self.precision = COX_TV_PRECISION
        self.r_precision = COX_TV_R_PRECISION
        self.max_steps = COX_TV_MAX_STEPS


struct CoxTvPlan(Movable):
    """One fit's request words and the float64 buffers its outputs land in (module note, THE REQUEST)."""
    var table: CoxTvTable
    var options: CoxTvOptions
    var beta0: List[Float64]
    var pen: List[Float64]
    var mean: List[Float64]
    var std: List[Float64]
    var beta: List[Float64]
    var grad: List[Float64]
    var hess: List[Float64]
    var variance: List[Float64]
    var times: List[Float64]
    var hazard: List[Float64]
    var cumulative: List[Float64]
    var survival: List[Float64]
    var scalars: List[Float64]
    var words: Words

    def __init__(out self, var table: CoxTvTable, options: CoxTvOptions, initial: List[Float64]) raises:
        var n = table.n
        var p = table.p
        var k = table.k
        self.options = options.copy()
        self.beta0 = List[Float64](length=max(p, 1), fill=0.0)
        if len(initial) > 0:
            if len(initial) != p:
                raise Error("ValueError: CoxTimeVaryingFitter: initial_point has " + String(len(initial))
                    + " values; the table has " + String(p) + " covariates")
            for j in range(p):  # small-loop(p: coefficients)
                self.beta0[j] = initial[j]
        self.pen = List[Float64](length=max(p, 1), fill=options.penalizer)
        self.mean = List[Float64](length=max(p, 1), fill=0.0)
        self.std = List[Float64](length=max(p, 1), fill=0.0)
        self.beta = List[Float64](length=max(p, 1), fill=0.0)
        self.grad = List[Float64](length=max(p, 1), fill=0.0)
        self.hess = List[Float64](length=max(p * p, 1), fill=0.0)
        self.variance = List[Float64](length=max(p * p, 1), fill=0.0)
        self.times = List[Float64](length=n, fill=0.0)
        self.hazard = List[Float64](length=n * k, fill=0.0)
        self.cumulative = List[Float64](length=n * k, fill=0.0)
        self.survival = List[Float64](length=n * k, fill=0.0)
        self.scalars = List[Float64](length=COX_OUT_WORDS, fill=0.0)
        var r = CoxFitRequest()
        r.n = n
        r.p = p
        r.k = k
        r.has_strata = table.has_strata
        r.ties = options.ties
        r.x = Int(table.x.unsafe_ptr())
        if table.source != 0:
            r.table = table.source
            r.table_cols = table.source_cols
            r.factors = Int(table.factors.unsafe_ptr())
            r.factor_count = len(table.factors) // TV_FACTOR_WORDS
        r.t = Int(table.stop.unsafe_ptr())
        r.e = Int(table.event.unsafe_ptr())
        r.w = Int(table.weight.unsafe_ptr())
        r.codes = Int(table.strata.unsafe_ptr())
        # robust: the score residuals summed per subject when the id column is given (R's cluster(id))
        r.has_cluster = options.robust and table.has_id
        r.cluster = Int(table.ids.unsafe_ptr())
        r.n_clusters = table.n_subjects if table.has_id else 0
        r.robust = options.robust
        r.has_entry = True
        r.entry = Int(table.start.unsafe_ptr())
        if len(table.slots) == TV_SLOTS:  # (a table in a slot: its columns' words, which the device fit reads there)
            r.x = table.slots[TV_SLOT_X]
            r.t = table.slots[TV_SLOT_STOP]
            r.e = table.slots[TV_SLOT_EVENT]
            r.w = table.slots[TV_SLOT_WEIGHT]
            r.entry = table.slots[TV_SLOT_START]
            if table.has_strata:
                r.codes = table.slots[TV_SLOT_STRATA]
            if table.has_id:
                r.cluster = table.slots[TV_SLOT_IDS]
        r.beta0 = Int(self.beta0.unsafe_ptr())
        r.pen = Int(self.pen.unsafe_ptr())
        r.l1_ratio = options.l1_ratio
        r.step_size = options.step_size
        r.precision = options.precision
        r.r_precision = options.r_precision
        r.max_steps = options.max_steps
        r.soft_base = COX_TV_SOFT_BASE
        r.min_step = COX_TV_MIN_STEP
        r.out_mean = Int(self.mean.unsafe_ptr())
        r.out_std = Int(self.std.unsafe_ptr())
        r.out_beta = Int(self.beta.unsafe_ptr())
        r.out_grad = Int(self.grad.unsafe_ptr())
        r.out_hess = Int(self.hess.unsafe_ptr())
        r.out_variance = Int(self.variance.unsafe_ptr())
        r.out_times = Int(self.times.unsafe_ptr())
        r.out_hazard = Int(self.hazard.unsafe_ptr())
        r.out_cumulative = Int(self.cumulative.unsafe_ptr())
        r.out_survival = Int(self.survival.unsafe_ptr())
        r.out_scalars = Int(self.scalars.unsafe_ptr())
        # lane design-choices (decision 2): the device fit also writes the start-stop concordance (COX_OUT_TV_CINDEX)
        # from the table it uploaded; the host column computes it after the fit (biomed `_tv_fit`)
        r.tv_concordance = True
        # the request reads the table's buffers by address: the plan owns the table (moved in last, so its Lists
        # keep the addresses written above; a List's storage does not move with its owner)
        self.words = r.write()
        self.table = table^

    def address(self) -> Int:
        """The request words' address (the RUN's first word: survival/run.mojo `run_host`, the device entry)."""
        return self.words.address()

    def count(self) -> Int:
        return self.words.count()


struct CoxTvFit(Movable):
    """A fitted time-varying Cox model in lifelines' published form (module note, THE FINISH)."""
    var p: Int
    var k: Int
    var n_rows: Int
    var n_subjects: Int
    var covariates: List[Int]
    var strata_labels: List[Float64]
    var mean: List[Float64]
    var std: List[Float64]
    var beta: List[Float64]          # standardized
    var summary: CoxSummary
    var variance: List[Float64]      # the naive -H^-1 in the covariates' units (lifelines' variance_matrix_)
    var score: List[Float64]         # the penalized gradient at the fit, standardized
    var n_times: Int                 # the baseline's event times (the lists below hold at least one word)
    var times: List[Float64]         # the unique event times, ascending
    var hazard: List[Float64]        # times x k
    var cumulative: List[Float64]    # times x k
    var survival: List[Float64]      # times x k
    var loglik: Float64
    var ll_null: Float64
    var n_events: Float64
    var iterations: Int
    var converged: Bool
    var concordance: Float64
    var aic_partial: Float64
    var lr_stat: Float64
    var lr_p: Float64

    def __init__(out self, p: Int):
        self.p = p
        self.k = 1
        self.n_rows = 0
        self.n_subjects = 0
        self.covariates = List[Int]()
        self.strata_labels = List[Float64]()
        self.mean = List[Float64]()
        self.std = List[Float64]()
        self.beta = List[Float64]()
        self.summary = CoxSummary(p)
        self.variance = List[Float64]()
        self.score = List[Float64]()
        self.n_times = 0
        self.times = List[Float64]()
        self.hazard = List[Float64]()
        self.cumulative = List[Float64]()
        self.survival = List[Float64]()
        self.loglik = 0.0
        self.ll_null = 0.0
        self.n_events = 0.0
        self.iterations = 0
        self.converged = False
        self.concordance = nan[DType.float64]()
        self.aic_partial = 0.0
        self.lr_stat = 0.0
        self.lr_p = 0.0


def cox_tv_event_rows(hazard: List[Float64], u_count: Int, k: Int) -> List[Int32]:
    """The rows of the shared fit's baseline (unique stop times) with an event in some stratum: a positive hazard
    cell (weights are positive, so a time with an event has a positive hazard). One flag per time across the host
    cores, then the compaction (`flag_starts32`): the kept rows ascending, then `u_count`."""
    var flags = List[Int8](length=max(u_count, 1), fill=Int8(0))
    var fl = I8P(unsafe_from_address=Int(flags.unsafe_ptr()))
    var hp = F64P(unsafe_from_address=Int(hazard.unsafe_ptr()))
    var units = tasks_for(u_count, u_count * k)
    var chunk = host_predict_chunk(u_count, units)

    def flag(unit: Int) {imm u_count, imm chunk, imm k, imm fl, imm hp}:
        for u in range(unit * chunk, min((unit + 1) * chunk, u_count)):  # this task's times
            for s in range(k):  # the strata of the time
                if hp[unsafe_offset=u * k + s] > 0.0:
                    fl[unsafe_offset=u] = Int8(1)

    if u_count > 0:
        host_parallelize(flag, units)
    var rows = flag_starts32(fl, u_count)
    _ = len(flags)
    return rows^


def _take_rows(src: List[Float64], rows: List[Int32], k: Int) -> List[Float64]:
    """The kept baseline rows (k cells each), in parallel."""
    var count = len(rows) - 1
    var dst = List[Float64](length=max(count * k, 1), fill=0.0)
    var sp = F64P(unsafe_from_address=Int(src.unsafe_ptr()))
    var dp = F64P(unsafe_from_address=Int(dst.unsafe_ptr()))
    var rp = I32P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var units = tasks_for(count, count * k)
    var chunk = host_predict_chunk(count, units)

    def take(unit: Int) {imm count, imm chunk, imm k, imm sp, imm dp, imm rp}:
        for q in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's kept rows
            for s in range(k):  # the row's strata
                dp[unsafe_offset=q * k + s] = sp[unsafe_offset=Int(rp[unsafe_offset=q]) * k + s]

    if count > 0:
        host_parallelize(take, units)
    _ = len(rows)
    return dst^


def cox_tv_concordance_host(table: CoxTvTable, eta: List[Float64]) -> Float64:
    """The start-stop concordance (module note) on the host cores: one event row per task item, integer counts, the
    sum exact in any order. NaN when no pair is comparable (R reports none)."""
    var n = table.n
    var counts = List[Int64](length=2 * n, fill=Int64(0))
    var cp = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var sp = wp(Int(table.start.unsafe_ptr()))
    var op = wp(Int(table.stop.unsafe_ptr()))
    var ep = wp(Int(table.event.unsafe_ptr()))
    var hp = wp(Int(eta.unsafe_ptr()))
    var stp = ip(Int(table.strata.unsafe_ptr()))
    var has_strata = table.has_strata
    var units = tasks_for(n, n * n)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm n, imm chunk, imm sp, imm op, imm ep, imm hp, imm stp, imm has_strata, imm cp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows (events count, the rest zero)
            tv_concordance_row_body(i, sp, op, ep, hp, stp, has_strata, n, cp)

    host_parallelize(rows, units)
    var twice = Int64(0)
    var pairs = Int64(0)
    for i in range(n):  # small-loop(n integer words: an exact sum; the per-row work above is the cost)
        twice += counts[2 * i]
        pairs += counts[2 * i + 1]
    _ = len(counts)
    if pairs == 0:
        return nan[DType.float64]()
    return Float64(twice) / (2.0 * Float64(pairs))


def cox_tv_eta_host(table: CoxTvTable, mean: List[Float64], params: List[Float64]) -> List[Float64]:
    """Every row's linear predictor (x - mean) . params, in the caller's row order, across the host cores."""
    var n = table.n
    var p = table.p
    var eta = List[Float64](length=n, fill=0.0)
    var xp = wp(Int(table.x.unsafe_ptr()))
    var mp = wp(Int(mean.unsafe_ptr()))
    var pp = wp(Int(params.unsafe_ptr()))
    var hp = wp(Int(eta.unsafe_ptr()))
    var units = tasks_for(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm n, imm p, imm chunk, imm xp, imm mp, imm pp, imm hp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            tv_eta_body(i, xp, mp, pp, p, hp)

    host_parallelize(rows, units)
    return eta^


def cox_tv_finish(plan: CoxTvPlan, concordance: Float64) raises -> CoxTvFit:
    """The fitted model from the plan's output buffers after the RUN (module note, THE FINISH). p-sized and
    baseline-sized work only; `concordance` comes from the column that ran the fit."""
    var p = plan.table.p
    var k = plan.table.k
    var fit = CoxTvFit(p)
    fit.k = k
    fit.n_rows = plan.table.n
    fit.n_subjects = plan.table.n_subjects
    fit.covariates = plan.table.covariates.copy()
    fit.strata_labels = plan.table.strata_labels.copy()
    fit.mean = plan.mean.copy()
    fit.std = plan.std.copy()
    fit.beta = plan.beta.copy()
    fit.score = plan.grad.copy()
    # the published variance: robust fits publish the sandwich for the errors only (lifelines keeps
    # variance_matrix_ naive: survival/cox_door_run.mojo `cox_naive_variance_units`)
    fit.summary = cox_fit_summary(plan.beta, plan.std, plan.variance, p, plan.options.alpha)
    if plan.options.robust:
        fit.variance = cox_naive_variance_units(plan.hess, plan.std, p)
    else:
        fit.variance = plan.variance.copy()
    var u_count = Int(plan.scalars[COX_OUT_TIMES])
    var rows = cox_tv_event_rows(plan.hazard, u_count, k)
    var kept = len(rows) - 1
    fit.n_times = kept
    fit.times = _take_rows(plan.times, rows, 1)
    fit.hazard = _take_rows(plan.hazard, rows, k)
    fit.cumulative = _take_rows(plan.cumulative, rows, k)
    fit.survival = _take_rows(plan.survival, rows, k)
    fit.loglik = plan.scalars[COX_OUT_LOGLIK]
    fit.ll_null = plan.scalars[COX_OUT_LL_NULL]
    fit.n_events = plan.scalars[COX_OUT_EVENTS]
    fit.iterations = Int(plan.scalars[COX_OUT_ITERATIONS])
    fit.converged = plan.scalars[COX_OUT_CONVERGED] != 0.0
    fit.concordance = concordance
    fit.aic_partial = cox_aic_partial(fit.loglik, p)
    var lr = cox_lr_test(fit.loglik, fit.ll_null, p)
    fit.lr_stat = lr[0]
    fit.lr_p = lr[1]
    return fit^


# ================================================================ predictions


def cox_tv_predict_request(fit: CoxTvFit, x: Int, m: Int, kind: Int, dst: Int) -> CoxPredictRequest:
    """The prediction request of `m` float64 covariate rows at `x` (p columns, the fit's covariate order) into `dst`
    (m float64 words): `kind` COX_PARTIAL_HAZARD or COX_LOG_PARTIAL_HAZARD (survival/cox.mojo `cox_predict_body`,
    no baseline read). The caller runs it on its column."""
    var r = CoxPredictRequest()
    r.m = m
    r.p = fit.p
    r.kind = kind
    r.x = x
    r.params = Int(fit.summary.params.unsafe_ptr())
    r.mean = Int(fit.mean.unsafe_ptr())
    r.times = 0
    r.nt = 0
    r.base_t = Int(fit.times.unsafe_ptr())
    r.nb = 0
    r.strata = 0
    r.k = fit.k
    r.cumulative = Int(fit.cumulative.unsafe_ptr())
    r.out = dst
    r.width = 1
    return r^
