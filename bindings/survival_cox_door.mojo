# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `CoxPHFitter` (lane survival-2, 2026-11-29), reached from the survival family's entry
(bindings/survival_family_door.mojo) for SURV_OP_COX_FIT and SURV_OP_COX_PREDICT.

UNPACK: the estimator's constructor fields and the call's arguments, read ONCE per call before any work (every
refusal comes first); X as float64 rows (n x p), the durations, events (0 or 1, bool accepted), weights (positive),
strata and cluster labels as int32 codes. RUN, with the GIL released: survival/cox.mojo (the moments, the order and
tie groups once per fit, then the Newton loop, the risk sums, the baseline, the variance) and survival/metrics.mojo
(the concordance). PACK: the fitted attributes as float64 Arrays on the estimator; a prediction as an Array.

DEVICE: the Cox model runs on the host cores (float64) of every installation; `device="gpu"` is refused by name.
No module state.
"""
from std.math import inf, sqrt
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_contains, py_setitem
from bindings.py_attr import py_attr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from bindings.classical_labels_door import classical_encode_labels
from core.host_finite_scan import host_all_finite_f64
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _alpha, _events, _weights, surv_device
from survival.common import F64P, I32P, WP, mul, expd, logd, tasks_for, sort_ids, segments, last_at_or_before
from survival.common import normal_quantile, normal_two_sided, chi2_sf, any_not_binary
from survival.km import km_sorted
from survival.scan import I8P, seg_scan, fixed_column_sums
from survival.cox import (
    CoxData, CoxOptions, CoxNewton, CoxRisk, CoxStep, COX_EFRON, COX_BRESLOW, column_moments, cox_prepare, cox_newton,
    cox_loglik_at, cox_risk, cox_score_residuals, cholesky, chol_inverse, tri_count, tri_index,
)
from survival.metrics import pair_counts
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk

#: the Cox model has a host implementation only (float64)
comptime _COX_HAS_GPU = False

#: the read kinds of SURV_OP_COX_PREDICT (python/mojolearn/_survival_cox.py spells the same words)
comptime COX_PARTIAL_HAZARD = 0
comptime COX_LOG_PARTIAL_HAZARD = 1
comptime COX_CUMULATIVE_HAZARD = 2
comptime COX_SURVIVAL_FUNCTION = 3
comptime COX_MEDIAN = 4
comptime COX_PERCENTILE = 5
comptime COX_EXPECTATION = 6
comptime COX_LR_TEST = 7


struct _Mat(Movable):
    """An admitted float64 matrix: its array (kept alive), address, rows and columns."""
    var array: PythonObject
    var address: Int
    var rows: Int
    var cols: Int

    def __init__(out self, array: PythonObject, address: Int, rows: Int, cols: Int):
        self.array = array
        self.address = address
        self.rows = rows
        self.cols = cols

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def _mat(source: PythonObject, who: String, name: String, context: PythonObject) raises -> _Mat:
    """`source` as float64 rows: a 2-D input, or a 1-D input as one column; refused when not finite."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    if nd == 0:
        raise Error("ValueError: " + who + ": " + name + " must be one- or two-dimensional")
    var rows = Int(py=arr.shape[0])
    var cols = Int(py=arr.shape[1]) if nd == 2 else 1
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows * cols):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return _Mat(arr, address, rows, cols)


def _text(value: PythonObject, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        return String("")
    return String(value)


def _flags01(v: _Vec, who: String, name: String) raises:
    if any_not_binary(v.ptr(), v.n):
        raise Error("ValueError: " + who + ": " + name + " must hold 0 and 1 (or False and True)")


def _penalties(word: PythonObject, p: Int, b: PythonObject, context: PythonObject) raises -> List[Float64]:
    """`penalizer`: one non-negative float for every coefficient, or one per coefficient."""
    var out = List[Float64](length=p, fill=0.0)
    if py_type(word) is b.float or py_type(word) is b.int:
        var c = Float64(py=py_call(b.float, word))
        if not (c >= 0.0):
            raise Error("ValueError: CoxPHFitter: penalizer must be non-negative")
        for k in range(p):  # small-loop(p: coefficients)
            out[k] = c
        return out^
    var v = _vec(word, "CoxPHFitter", "penalizer", context)
    if v.n != p:
        raise Error("ValueError: CoxPHFitter: penalizer has " + String(v.n) + " values for " + String(p)
                    + " covariates")
    var vp = v.ptr()
    for k in range(p):  # small-loop(p: coefficients)
        if not (vp[k] >= 0.0):
            raise Error("ValueError: CoxPHFitter: penalizer must be non-negative")
        out[k] = vp[k]
    return out^


def _option(options: PythonObject, key: String, default: Float64, b: PythonObject) raises -> Float64:
    var got = py_get(options, PythonObject(key), PythonObject(None))
    if got is None:
        return default
    return Float64(py=py_call(b.float, got))


def _percent(alpha: Float64) -> String:
    var pct = 100.0 * (1.0 - alpha)
    var whole = Int(pct + 0.5)
    if abs(pct - Float64(whole)) < 1.0e-9:
        return String(whole) + "%"
    return String(pct) + "%"


def _sandwich(res: List[Float64], n: Int, p: Int, cluster: I32P, has_cluster: Bool, n_clusters: Int,
              vn: List[Float64]) -> List[Float64]:
    """(R V)^T (R V) in standardized units: R the weighted score residuals (summed per cluster when given, in
    ascending row order within each cluster), V the naive variance -H^-1. Every sum a fixed-order fold."""
    var rows = n
    var r = res.copy()
    if has_cluster:
        rows = n_clusters
        r = List[Float64](length=n_clusters * p, fill=0.0)
        var rp0 = F64P(unsafe_from_address=Int(r.unsafe_ptr()))
        var src = F64P(unsafe_from_address=Int(res.unsafe_ptr()))
        # one unit per column: each walks the rows in ascending order and adds to its cluster's word
        var units = tasks_for(p, n * p)
        var chunk = host_predict_chunk(p, units)

        def per(unit: Int) {imm p, imm n, imm cluster, imm rp0, imm src, imm chunk}:
            for k in range(unit * chunk, min((unit + 1) * chunk, p)):  # this task's columns
                for i in range(n):  # ascending rows
                    rp0[Int(cluster[i]) * p + k] += src[i * p + k]

        host_parallelize(per, units)
    var tc = tri_count(p)
    var outer = List[Float64](length=rows * tc, fill=0.0)
    var op = F64P(unsafe_from_address=Int(outer.unsafe_ptr()))
    var rp = F64P(unsafe_from_address=Int(r.unsafe_ptr()))
    var vp = F64P(unsafe_from_address=Int(vn.unsafe_ptr()))
    var units = tasks_for(rows, rows * p * p)
    var chunk = host_predict_chunk(rows, units)

    def outers(unit: Int) {imm rows, imm p, imm tc, imm rp, imm vp, imm op, imm chunk}:
        var dv = List[Float64](length=p, fill=0.0)
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # this task's rows
            for k in range(p):  # (R V) row i, ascending
                var s = 0.0
                for q in range(p):
                    s += mul(rp[i * p + q], vp[q * p + k])
                dv[k] = s
            var at = 0
            for k in range(p):  # the packed upper triangle of the outer product
                for l in range(k, p):
                    op[i * tc + at] = mul(dv[k], dv[l])
                    at += 1

    host_parallelize(outers, units)
    var sums = List[Float64](length=tc, fill=0.0)
    fixed_column_sums(op, rows, tc, F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
    var full = List[Float64](length=p * p, fill=0.0)
    for k in range(p):  # small-loop(p x p: the full matrix from its triangle)
        for l in range(k, p):
            full[k * p + l] = sums[tri_index(p, k, l)]
            full[l * p + k] = sums[tri_index(p, k, l)]
    _ = len(outer)
    return full^


struct _CoxRun(Movable):
    """Everything RUN computes, for PACK."""
    var error: String
    var newton: CoxNewton
    var vn: List[Float64]
    var variance: List[Float64]
    var times: List[Float64]
    var hazard: List[Float64]
    var cumulative: List[Float64]
    var survival: List[Float64]
    var events: Float64
    var cindex: Float64
    var ll_null: Float64

    def __init__(out self, p: Int):
        self.error = String("")
        self.newton = CoxNewton(List[Float64](), CoxStep(p), 0, False)
        self.vn = List[Float64]()
        self.variance = List[Float64]()
        self.times = List[Float64]()
        self.hazard = List[Float64]()
        self.cumulative = List[Float64]()
        self.survival = List[Float64]()
        self.events = 0.0
        self.cindex = 0.0
        self.ll_null = 0.0


def _cox_run(x: F64P, t: F64P, e: F64P, w: F64P, codes: I32P, has_strata: Bool, k: Int, cluster: I32P,
             has_cluster: Bool, n_clusters: Int, robust: Bool, n: Int, p: Int, var mean: List[Float64],
             var std: List[Float64], var beta0: List[Float64], pen: List[Float64], opts: CoxOptions) -> _CoxRun:
    """RUN (no Python object): the fit, its variance, its Breslow baseline on the unique durations, its concordance
    and the null log-likelihood. A failure is returned as text (the caller raises it with the GIL held)."""
    var out = _CoxRun(p)
    try:
        var std_copy = std.copy()
        var d = cox_prepare(x, t, e, w, codes, has_strata, n, p, k, mean^, std^)
        out.newton = cox_newton(d, beta0^, pen, opts)
        var beta = out.newton.beta.copy()
        # the naive variance in standardized units, -H^-1 (H penalized, of the last step)
        var neg = List[Float64](length=p * p, fill=0.0)
        for q in range(p * p):  # small-loop(p x p)
            neg[q] = -out.newton.step.hess[q]
        out.vn = chol_inverse(cholesky(neg, p), p) if p > 0 else List[Float64]()
        var risk = cox_risk(d, beta)
        var scaled = out.vn.copy()
        if robust or has_cluster:
            var res = cox_score_residuals(d, risk)
            scaled = _sandwich(res, n, p, cluster, has_cluster, n_clusters, out.vn)
        out.variance = List[Float64](length=p * p, fill=0.0)
        for a in range(p):  # small-loop(p x p: back to the covariates' units)
            for c in range(p):
                out.variance[a * p + c] = scaled[a * p + c] / mul(std_copy[a], std_copy[c])
        # the unique durations, ascending (the baseline's index)
        var ids = sort_ids(t, n)
        var starts = segments(t, ids)
        var u_count = len(starts) - 1
        out.times = List[Float64](length=u_count, fill=0.0)
        var otp = F64P(unsafe_from_address=Int(out.times.unsafe_ptr()))
        var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
        var stp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
        var u_units = tasks_for(u_count, u_count)
        var u_chunk = host_predict_chunk(u_count, u_units)

        def uniq(unit: Int) {imm u_count, imm u_chunk, imm otp, imm idp, imm stp, imm t}:
            for s in range(unit * u_chunk, min((unit + 1) * u_chunk, u_count)):  # this task's unique durations
                otp[s] = t[idp[stp[s]]]

        host_parallelize(uniq, u_units)
        # the Breslow hazard Dw / R0 of each tie group at its (time, stratum) cell; one cell per group
        out.hazard = List[Float64](length=u_count * k, fill=0.0)
        var hp = F64P(unsafe_from_address=Int(out.hazard.unsafe_ptr()))
        var up = F64P(unsafe_from_address=Int(out.times.unsafe_ptr()))
        var g_count = risk.count
        var gs = WP(unsafe_from_address=Int(risk.stratum.unsafe_ptr()))
        var gt = F64P(unsafe_from_address=Int(risk.time.unsafe_ptr()))
        var gd = F64P(unsafe_from_address=Int(risk.dw.unsafe_ptr()))
        var g0 = F64P(unsafe_from_address=Int(risk.r0.unsafe_ptr()))
        var g_units = tasks_for(g_count, g_count * 16)
        var g_chunk = host_predict_chunk(g_count, g_units)

        def cells(unit: Int) {imm g_count, imm g_chunk, imm gs, imm gt, imm gd, imm g0, imm hp, imm up, imm u_count,
                              imm k}:
            for g in range(unit * g_chunk, min((unit + 1) * g_chunk, g_count)):  # this task's groups
                var u = last_at_or_before(up, u_count, gt[g])
                hp[u * k + gs[g]] = gd[g] / g0[g]

        host_parallelize(cells, g_units)
        out.cumulative = out.hazard.copy()
        var first = List[Int8](length=u_count, fill=Int8(0))
        if u_count > 0:
            first[0] = Int8(1)
        seg_scan(F64P(unsafe_from_address=Int(out.cumulative.unsafe_ptr())), u_count, k, 0, k,
                 I8P(unsafe_from_address=Int(first.unsafe_ptr())))
        out.survival = List[Float64](length=u_count * k, fill=0.0)
        var cup = F64P(unsafe_from_address=Int(out.cumulative.unsafe_ptr()))
        var svp = F64P(unsafe_from_address=Int(out.survival.unsafe_ptr()))
        var cells_n = u_count * k
        var s_units = tasks_for(cells_n, cells_n * 16)
        var s_chunk = host_predict_chunk(cells_n, s_units)

        def surv(unit: Int) {imm cells_n, imm s_chunk, imm cup, imm svp}:
            for c in range(unit * s_chunk, min((unit + 1) * s_chunk, cells_n)):  # this task's baseline cells
                svp[c] = expd(-cup[c])

        host_parallelize(surv, s_units)
        var ev_sum = List[Float64](length=1, fill=0.0)
        fixed_column_sums(e, n, 1, F64P(unsafe_from_address=Int(ev_sum.unsafe_ptr())))
        out.events = ev_sum[0]
        # the concordance of the partial hazards (lifelines: concordance_index(T, -partial hazard, E))
        var eta = List[Float64](length=n, fill=0.0)
        var ep = F64P(unsafe_from_address=Int(eta.unsafe_ptr()))
        var sorted_eta = F64P(unsafe_from_address=Int(risk.eta.unsafe_ptr()))
        var order = WP(unsafe_from_address=Int(d.order.unsafe_ptr()))
        var units = tasks_for(n, n)
        var chunk = host_predict_chunk(n, units)

        def back(unit: Int) {imm n, imm chunk, imm ep, imm sorted_eta, imm order}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
                ep[order[r]] = sorted_eta[r]

        host_parallelize(back, units)
        out.cindex = pair_counts(t, e, ep, ep, False, n, 0.0).cindex()
        out.ll_null = cox_loglik_at(d, List[Float64](length=p, fill=0.0), opts.ties)
        _ = len(first)
        _ = len(eta)
        _ = len(ids)
    except error:
        out.error = String(error)
    return out^


def survival_cox_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CoxPHFitter.fit: args = (model, X, durations, event_observed, strata, weights, cluster, robust,
    initial_point, timeline, entry, fit_options, show_progress, batch_mode)."""
    # UNPACK: every constructor field and argument, once, before any work
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("CoxPHFitter")
    var model = args[0]
    _ = surv_device(family_raw_get(model, "device"), "mojolearn.CoxPHFitter", _COX_HAS_GPU, context, b)
    var alpha = _alpha(family_raw_get(model, "alpha"), who, b)
    var ties_word = _text(family_raw_get(model, "ties"), b)
    var ties = COX_EFRON
    if ties_word == "breslow":
        ties = COX_BRESLOW
    elif ties_word != "efron":
        raise Error("ValueError: CoxPHFitter: ties must be 'efron' or 'breslow'")
    var method = _text(family_raw_get(model, "baseline_estimation_method"), b)
    if method != "breslow":
        raise Error("ValueError: CoxPHFitter: baseline_estimation_method must be 'breslow' (the spline and piecewise "
                    + "baselines are not available)")
    if (family_raw_get(model, "n_baseline_knots") is not None or family_raw_get(model, "knots") is not None
            or family_raw_get(model, "breakpoints") is not None):
        raise Error("ValueError: CoxPHFitter: n_baseline_knots, knots and breakpoints belong to the spline and "
                    + "piecewise baselines, which are not available; leave them None")
    if family_raw_get(model, "strata") is not None:
        raise Error("ValueError: CoxPHFitter: pass the stratum of every subject to fit(strata=...) (an array of "
                    + "labels); the constructor's strata names DataFrame columns, which this estimator does not read")
    var l1 = Float64(py=py_call(b.float, family_raw_get(model, "l1_ratio")))
    if not (l1 >= 0.0 and l1 <= 1.0):
        raise Error("ValueError: CoxPHFitter: l1_ratio must be in [0, 1]")
    var xm = _mat(args[1], who, "X", context)
    var n = xm.rows
    var p = xm.cols
    if p < 1:
        raise Error("ValueError: CoxPHFitter: X must hold at least one covariate (column)")
    if n < 2:
        raise Error("ValueError: CoxPHFitter: X must hold at least two subjects")
    var dur = _vec(args[2], who, "durations", context)
    if dur.n != n:
        raise Error("ValueError: CoxPHFitter: durations has " + String(dur.n) + " values for " + String(n) + " rows")
    var ev = _events(args[3], n, who, "event_observed", context)
    if ev.address != 0:
        _flags01(ev, who, "event_observed")
    var wt = _weights(args[5], n, who, "weights", context)
    var has_strata = args[4] is not None
    var strata_classes = PythonObject(None)
    var codes_array = PythonObject(None)
    var k = 1
    var dummy_codes = List[Int32](length=1, fill=Int32(0))
    var codes = I32P(unsafe_from_address=Int(dummy_codes.unsafe_ptr()))
    if has_strata:
        var labels = classical_encode_labels(args[4], context)
        if labels.n != n:
            raise Error("ValueError: CoxPHFitter: strata has " + String(labels.n) + " labels for " + String(n)
                        + " rows")
        strata_classes = labels.classes
        codes_array = labels.codes
        k = Int(py=py_call(b.len, strata_classes))
        codes = I32P(unsafe_from_address=Int(py=classical_address(codes_array)))
    var has_cluster = args[6] is not None
    var cluster_array = PythonObject(None)
    var n_clusters = 0
    var cluster = I32P(unsafe_from_address=Int(dummy_codes.unsafe_ptr()))
    if has_cluster:
        var labels = classical_encode_labels(args[6], context)
        if labels.n != n:
            raise Error("ValueError: CoxPHFitter: cluster has " + String(labels.n) + " labels for " + String(n)
                        + " rows")
        cluster_array = labels.codes
        n_clusters = Int(py=py_call(b.len, labels.classes))
        cluster = I32P(unsafe_from_address=Int(py=classical_address(cluster_array)))
    var robust = Bool(py=py_call(b.bool, args[7]))
    var beta0 = List[Float64](length=p, fill=0.0)
    if args[8] is not None:
        var start = _vec(args[8], who, "initial_point", context)
        if start.n != p:
            raise Error("ValueError: CoxPHFitter: initial_point has " + String(start.n) + " values for " + String(p)
                        + " covariates")
        for j in range(p):  # small-loop(p: coefficients)
            beta0[j] = start.ptr()[j]
    var timeline = PythonObject(None)
    if args[9] is not None:
        var given = _vec(args[9], who, "timeline", context)
        if given.n < 1:
            raise Error("ValueError: CoxPHFitter: timeline must hold at least one time")
        var tl = km_sorted(given.ptr(), given.n)
        timeline = _f64_out(tl, Python.tuple(given.n), mods.module("array"), context)
    if args[10] is not None:
        raise Error("ValueError: CoxPHFitter: entry (left truncation) is not available; leave it None")
    var options = args[11]
    var step_size = 0.95
    var precision = 1.0e-7
    var r_precision = 1.0e-9
    var max_steps = 500
    if options is not None:
        if py_type(options) is not b.dict:
            raise Error("TypeError: CoxPHFitter: fit_options must be a dict")
        var keys = py_call(b.list, options)
        for q in range(Int(py=py_call(b.len, keys))):  # small-loop(the caller's fit_options keys)
            var key = _text(keys[q], b)
            if key != "step_size" and key != "precision" and key != "r_precision" and key != "max_steps":
                raise Error("ValueError: CoxPHFitter: fit_options accepts step_size, precision, r_precision and "
                            + "max_steps")
        step_size = _option(options, "step_size", 0.95, b)
        precision = _option(options, "precision", 1.0e-7, b)
        r_precision = _option(options, "r_precision", 1.0e-9, b)
        max_steps = Int(_option(options, "max_steps", 500.0, b))
        if not (step_size > 0.0 and precision > 0.0 and r_precision > 0.0 and max_steps >= 1):
            raise Error("ValueError: CoxPHFitter: fit_options values must be positive")
    if Bool(py=py_call(b.bool, args[12])):
        raise Error("ValueError: CoxPHFitter: show_progress=True is not available (the native fit prints nothing); "
                    + "read iterations_ and converged_ after the fit")
    # batch_mode (args[13]) selects lifelines' vectorized or row loop; one native method serves both: no effect
    var pen = _penalties(family_raw_get(model, "penalizer"), p, b, context)
    var ones = _ones(n if (ev.address == 0 or wt.address == 0) else 0)
    var ev_ptr = ev.ptr() if ev.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var wt_ptr = wt.ptr() if wt.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var xp = xm.ptr()
    var moments = column_moments(xp, n, p)
    var mean = moments[0].copy()
    var std = moments[1].copy()
    for j in range(p):  # small-loop(p: covariates)
        if not (std[j] > 0.0):
            raise Error("ValueError: CoxPHFitter: column " + String(j) + " of X is constant; remove it (a constant "
                        + "covariate has no effect on the partial likelihood)")
    var opts = CoxOptions(ties, l1, step_size, precision, r_precision, max_steps)
    var dur_ptr = dur.ptr()
    # RUN
    var ran = _CoxRun(0)
    var mean_keep = mean.copy()
    var std_keep = std.copy()
    with GILReleased(Python()):
        ran = _cox_run(xp, dur_ptr, ev_ptr, wt_ptr, codes, has_strata, k, cluster, has_cluster, n_clusters, robust,
                       n, p, mean^, std^, beta0^, pen, opts)
    _ = xm^
    _ = ev^
    _ = wt^
    _ = len(ones)
    _ = len(dummy_codes)
    _ = codes_array
    _ = cluster_array
    mods.released()
    if ran.error != "":
        raise Error(ran.error)
    # PACK
    var am = mods.module("array")
    var params = List[Float64](length=p, fill=0.0)
    var hr = List[Float64](length=p, fill=0.0)
    var se = List[Float64](length=p, fill=0.0)
    var z = List[Float64](length=p, fill=0.0)
    var pv = List[Float64](length=p, fill=0.0)
    var ci = List[Float64](length=2 * p, fill=0.0)
    var q = normal_quantile(1.0 - alpha / 2.0)
    var lo = List[Float64](length=p, fill=0.0)
    var hi = List[Float64](length=p, fill=0.0)
    var elo = List[Float64](length=p, fill=0.0)
    var ehi = List[Float64](length=p, fill=0.0)
    var nlp = List[Float64](length=p, fill=0.0)
    var zero = List[Float64](length=p, fill=0.0)
    var score = List[Float64](length=p, fill=0.0)
    for j in range(p):  # small-loop(p: coefficients)
        params[j] = ran.newton.beta[j] / std_keep[j]
        hr[j] = expd(params[j])
        se[j] = sqrt(ran.variance[j * p + j])
        z[j] = params[j] / se[j]
        pv[j] = normal_two_sided(z[j])
        lo[j] = params[j] - mul(q, se[j])
        hi[j] = params[j] + mul(q, se[j])
        ci[2 * j] = lo[j]
        ci[2 * j + 1] = hi[j]
        elo[j] = expd(lo[j])
        ehi[j] = expd(hi[j])
        nlp[j] = -logd(pv[j]) / logd(2.0) if pv[j] > 0.0 else inf[DType.float64]()
        score[j] = ran.newton.step.grad[j]
    var shape_p = Python.tuple(p)
    py_setattr(model, "params_", _f64_out(params, shape_p, am, context))
    py_setattr(model, "hazard_ratios_", _f64_out(hr, shape_p, am, context))
    py_setattr(model, "standard_errors_", _f64_out(se, shape_p, am, context))
    py_setattr(model, "variance_matrix_", _f64_out(ran.variance, Python.tuple(p, p), am, context))
    py_setattr(model, "confidence_intervals_", _f64_out(ci, Python.tuple(p, 2), am, context))
    var summary = Python.dict()
    var pct = _percent(alpha)
    py_setitem(summary, PythonObject("coef"), _f64_out(params, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef)"), _f64_out(hr, shape_p, am, context))
    py_setitem(summary, PythonObject("se(coef)"), _f64_out(se, shape_p, am, context))
    py_setitem(summary, PythonObject("coef lower " + pct), _f64_out(lo, shape_p, am, context))
    py_setitem(summary, PythonObject("coef upper " + pct), _f64_out(hi, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef) lower " + pct), _f64_out(elo, shape_p, am, context))
    py_setitem(summary, PythonObject("exp(coef) upper " + pct), _f64_out(ehi, shape_p, am, context))
    py_setitem(summary, PythonObject("cmp to"), _f64_out(zero, shape_p, am, context))
    py_setitem(summary, PythonObject("z"), _f64_out(z, shape_p, am, context))
    py_setitem(summary, PythonObject("p"), _f64_out(pv, shape_p, am, context))
    py_setitem(summary, PythonObject("-log2(p)"), _f64_out(nlp, shape_p, am, context))
    py_setattr(model, "summary", summary)
    var u_count = len(ran.times)
    var shape_b = Python.tuple(u_count, k) if has_strata else Python.tuple(u_count)
    py_setattr(model, "baseline_timeline_", _f64_out(ran.times, Python.tuple(u_count), am, context))
    py_setattr(model, "baseline_hazard_", _f64_out(ran.hazard, shape_b, am, context))
    py_setattr(model, "baseline_cumulative_hazard_", _f64_out(ran.cumulative, shape_b, am, context))
    py_setattr(model, "baseline_survival_", _f64_out(ran.survival, shape_b, am, context))
    if timeline is None:
        timeline = _f64_out(ran.times, Python.tuple(u_count), am, context)
    py_setattr(model, "timeline_", timeline)
    py_setattr(model, "strata_", strata_classes)
    py_setattr(model, "norm_mean_", _f64_out(mean_keep, shape_p, am, context))
    py_setattr(model, "norm_std_", _f64_out(std_keep, shape_p, am, context))
    py_setattr(model, "score_", _f64_out(score, shape_p, am, context))
    var ll = ran.newton.step.loglik
    py_setattr(model, "log_likelihood_", PythonObject(ll))
    py_setattr(model, "log_likelihood_null_", PythonObject(ran.ll_null))
    py_setattr(model, "AIC_partial_", PythonObject(-2.0 * ll + 2.0 * Float64(p)))
    py_setattr(model, "concordance_index_", PythonObject(ran.cindex))
    py_setattr(model, "iterations_", PythonObject(ran.newton.iterations))
    py_setattr(model, "converged_", PythonObject(ran.newton.converged))
    py_setattr(model, "alpha_", PythonObject(alpha))
    py_setattr(model, "robust_", PythonObject(robust or has_cluster))
    py_setattr(model, "n_samples_", PythonObject(n))
    py_setattr(model, "n_features_in_", PythonObject(p))
    py_setattr(model, "n_events_", PythonObject(Int(ran.events + 0.5)))
    _ = dur^
    _ = len(ones)
    return model


def _strata_codes(model: PythonObject, word: PythonObject, m: Int, context: PythonObject,
                  b: PythonObject) raises -> List[Int]:
    """The fitted stratum of every row to predict: 0 without strata; the given labels mapped to `strata_`."""
    var out = List[Int](length=m, fill=0)
    var fitted = family_raw_get(model, "strata_")
    if fitted is None:
        if word is not None:
            raise Error("ValueError: CoxPHFitter: the model was fitted without strata; leave strata None")
        return out^
    if word is None:
        raise Error("ValueError: CoxPHFitter: the model was fitted with strata; pass the stratum of every row")
    var labels = classical_encode_labels(word, context)
    if labels.n != m:
        raise Error("ValueError: CoxPHFitter: strata has " + String(labels.n) + " labels for " + String(m) + " rows")
    var classes = labels.classes
    var kk = Int(py=py_call(b.len, classes))
    var mapped = List[Int](length=kk, fill=0)
    for c in range(kk):  # small-loop(the given stratum labels: one lookup each among the fitted ones)
        if not py_contains(fitted, classes[c]):
            raise Error("ValueError: CoxPHFitter: stratum " + String(py_call(b.repr, classes[c]))
                        + " was not seen in fit")
        mapped[c] = Int(py=py_call(py_attr(fitted, "index"), classes[c]))
    var cp = I32P(unsafe_from_address=Int(py=classical_address(labels.codes)))
    var mp = WP(unsafe_from_address=Int(mapped.unsafe_ptr()))
    var dst = WP(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def remap(unit: Int) {imm m, imm chunk, imm cp, imm mp, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            dst[i] = mp[Int(cp[i])]

    host_parallelize(remap, units)
    _ = len(mapped)
    _ = labels^
    return out^


def survival_cox_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A fitted CoxPHFitter read: args = (model, X, kind, times_or_p, strata, result). The kinds are COX_*; X is
    unused by COX_LR_TEST, which fills `result` (a StatisticalResult)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("CoxPHFitter")
    var model = args[0]
    var params_word = family_raw_get_or(model, "params_", PythonObject(None))
    if params_word is None:
        raise Error("ValueError: This CoxPHFitter instance is not fitted yet. Call 'fit' first.")
    var kind = Int(py=py_call(b.int, args[2]))
    if kind == COX_LR_TEST:
        var result = args[5]
        var ll = Float64(py=family_raw_get(model, "log_likelihood_"))
        var ll0 = Float64(py=family_raw_get(model, "log_likelihood_null_"))
        var dof = Int(py=family_raw_get(model, "n_features_in_"))
        var stat = 2.0 * (ll - ll0)
        py_setattr(result, "test_statistic", PythonObject(stat))
        py_setattr(result, "p_value", PythonObject(chi2_sf(stat, dof)))
        py_setattr(result, "degrees_of_freedom", PythonObject(dof))
        py_setattr(result, "test_name", PythonObject("log-likelihood ratio test"))
        py_setattr(result, "null_distribution", PythonObject("chi squared"))
        return result
    if kind < COX_PARTIAL_HAZARD or kind > COX_EXPECTATION:
        raise Error("RuntimeError: unknown CoxPHFitter read " + String(kind))
    var params = _vec(params_word, who, "params_", context)
    var mean = _vec(family_raw_get(model, "norm_mean_"), who, "norm_mean_", context)
    var p = params.n
    var xm = _mat(args[1], who, "X", context)
    var m = xm.rows
    if xm.cols != p:
        raise Error("ValueError: CoxPHFitter: X has " + String(xm.cols) + " columns; the model was fitted with "
                    + String(p))
    var strata = _strata_codes(model, args[4], m, context, b)
    var has_strata = family_raw_get(model, "strata_") is not None
    var cum = classical_input(family_raw_get(model, "baseline_cumulative_hazard_"), context, "baseline")
    var cum64 = admit_family_f64(cum, "baseline", context)
    var cum_ptr = F64P(unsafe_from_address=Int(py=classical_address(cum64)))
    var k = Int(py=cum64.shape[1]) if has_strata else 1
    var base_t = _vec(family_raw_get(model, "baseline_timeline_"), who, "baseline_timeline_", context)
    var times = _Vec(PythonObject(None), 0, 0, False)
    var q = 0.5
    if kind == COX_PERCENTILE:
        q = Float64(py=py_call(b.float, args[3]))
        if not (q >= 0.0 and q <= 1.0):
            raise Error("ValueError: CoxPHFitter: p must be in [0, 1]")
    if (kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION) and args[3] is not None:
        times = _vec(args[3], who, "times", context, True)
    else:
        times = _vec(family_raw_get(model, "timeline_"), who, "timeline_", context)
    var nt = times.n
    var width = nt if (kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION) else 1
    var out_values = List[Float64](length=m * width, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out_values.unsafe_ptr()))
    var xp = xm.ptr()
    var pp = params.ptr()
    var mp = mean.ptr()
    var tp = times.ptr()
    var bp = base_t.ptr()
    var nb = base_t.n
    var sp = WP(unsafe_from_address=Int(strata.unsafe_ptr()))
    with GILReleased(Python()):
        var units = tasks_for(m, m * (p + nt))
        var chunk = host_predict_chunk(m, units)

        def rows(unit: Int) {imm m, imm p, imm nt, imm width, imm kind, imm q, imm xp, imm pp, imm mp, imm tp, imm bp,
                             imm nb, imm sp, imm k, imm cum_ptr, imm op, imm chunk}:
            for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
                var eta = 0.0
                for j in range(p):  # covariates, ascending
                    eta += mul(xp[i * p + j] - mp[j], pp[j])
                if kind == COX_LOG_PARTIAL_HAZARD:
                    op[i] = eta
                    continue
                var ph = expd(eta)
                if kind == COX_PARTIAL_HAZARD:
                    op[i] = ph
                    continue
                var s = sp[i]
                var found = inf[DType.float64]()
                var area = 0.0
                var prev_t = 0.0
                var prev_s = 1.0
                for c in range(nt):  # the evaluation times, ascending for the timeline reads
                    var at = last_at_or_before(bp, nb, tp[c])
                    var h = 0.0 if at < 0 else mul(cum_ptr[at * k + s], ph)
                    var surv = expd(-h)
                    if kind == COX_CUMULATIVE_HAZARD:
                        op[c * m + i] = h  # lifelines' layout: one row per time, one column per subject
                    elif kind == COX_SURVIVAL_FUNCTION:
                        op[c * m + i] = surv
                    elif kind == COX_MEDIAN or kind == COX_PERCENTILE:
                        if surv <= q and found == inf[DType.float64]():
                            found = tp[c]
                    else:
                        if c > 0:
                            area += mul(tp[c] - prev_t, 0.5 * (surv + prev_s))
                    prev_t = tp[c]
                    prev_s = surv
                if kind == COX_MEDIAN or kind == COX_PERCENTILE:
                    op[i] = found
                elif kind == COX_EXPECTATION:
                    op[i] = area

        host_parallelize(rows, units)
    _ = xm^
    _ = params^
    _ = mean^
    _ = base_t^
    _ = cum64
    _ = len(strata)
    mods.released()
    var am = mods.module("array")
    if kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION:
        _ = times^
        return _f64_out(out_values, Python.tuple(width, m), am, context)
    _ = times^
    return _f64_out(out_values, Python.tuple(m), am, context)


def survival_cox_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SURV_OP_COX_FIT (4) or SURV_OP_COX_PREDICT (5)."""
    if op == 4:
        return survival_cox_fit(args, context)
    return survival_cox_predict(args, context)
