# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the Kaplan-Meier estimator and the log-rank tests (lane survival-1, 2026-11-29), reached from the survival
family's entry (bindings/survival_family_door.mojo `x_survival_c`, lane survival-2) for the operation words
SURV_OP_KM_FIT, SURV_OP_KM_AT, SURV_OP_LOGRANK and SURV_OP_LOGRANK_TWO.

UNPACK: the estimator's fields and the call's arguments; each numeric input as float64 words (`classical_input`,
then `admit_family_f64`: one parallel cast unless it is already C-order float64), refused when not one-dimensional
or not finite; group labels as int32 codes (`classical_encode_labels`). RUN: survival/km.mojo and
survival/logrank.mojo on the host cores with the GIL released. PACK: the fitted attributes (float64 Arrays) on the
estimator, or the test's attributes on the result object the public function passed in.

Kaplan-Meier and the log-rank tests run on the host cores or the GPU image (`surv_device`, `surv_image`; Kaplan-Meier
since lane gpu-owed, 2026-12-02: survival/km_device.mojo, survival/km_words.mojo's units on both columns). No module
state.
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from bindings.classical_labels_door import classical_encode_labels
from bindings.survival_unpack import (
    _Vec, _vec, _ones, _f64_out, _f64_out_n, _alpha, _events, _weights, surv_device, surv_image, surv_run,
)
from survival.run import (
    LogrankRequest, KmFitRequest, KmAtRequest, KM_OUT_ROWS, KM_OUT_POINTS, KM_OUT_MEDIAN, KM_OUT_MEDIAN_LOWER,
    KM_OUT_EXHAUSTED, KM_OUT_WORDS,
)
from survival.common import normal_quantile
from survival.common import F64P, I32P, any_not_positive, any_after
from survival.km import (
    KM_TABLE_COLUMNS,
    KM_CI_LOGLOG, KM_CI_LOG, KM_CI_PLAIN, KM_AT_SURVIVAL, KM_AT_CDF, KM_AT_PERCENTILE, KM_AT_RISK_COUNTS,
)
from survival.logrank import (
    LogrankResult, logrank_finish, LR_LOGRANK, LR_WILCOXON, LR_TARONE_WARE, LR_PETO, LR_FLEMING_HARRINGTON,
)


def _logrank_run(image: PythonObject, dur: F64P, ev: F64P, wt: F64P, codes: I32P, n: Int, k: Int, t0: Float64,
                 weighting: Int, pq: Tuple[Float64, Float64]) raises -> LogrankResult:
    """RUN of the test on the admitted column (lane cov-audit-all, 2026-12-01): Z and V from the host cores or the
    GPU image (`surv_run`, one request: survival/run.mojo `LogrankRequest`), then the k-sized finish on the host."""
    if n < 1 or k < 2:
        raise Error("ValueError: the log-rank test needs at least two groups and one subject")
    var z = List[Float64](length=k, fill=0.0)
    var v = List[Float64](length=(k - 1) * (k - 1), fill=0.0)
    var req = LogrankRequest()
    req.n = n
    req.k = k
    req.dur = Int(dur)
    req.ev = Int(ev)
    req.wt = Int(wt)
    req.codes = Int(codes)
    req.t0 = t0
    req.weighting = weighting
    req.p = pq[0]
    req.q = pq[1]
    req.out_z = Int(z.unsafe_ptr())
    req.out_v = Int(v.unsafe_ptr())
    surv_run(image, req.write())
    return logrank_finish(z, v, k)


def _ci_code(value: PythonObject, b: PythonObject) raises -> Int:
    if py_type(value) is b.str:
        var text = String(value)
        if text == "log-log":
            return KM_CI_LOGLOG
        if text == "log":
            return KM_CI_LOG
        if text == "plain":
            return KM_CI_PLAIN
    raise Error("ValueError: KaplanMeierFitter: ci_transform must be 'log-log', 'log' or 'plain'")



# ---------------------------------------------------------------- Kaplan-Meier


def survival_km_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """KaplanMeierFitter.fit(durations, event_observed, timeline, entry, label, alpha, ci_labels, weights): args =
    (model, durations, event_observed, timeline, entry, label, alpha, ci_labels, weights). lane gpu-owed
    (2026-12-02): RUN is one request (survival/run.mojo KmFitRequest) on the host cores or the GPU image
    (survival/km_device.mojo; survival/km_words.mojo's units in both); before, the host only, 'gpu' refused."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("KaplanMeierFitter")
    var model = args[0]
    var device = surv_device(family_raw_get(model, "device"), "mojolearn.KaplanMeierFitter", True, context, b)
    var image = surv_image(device, context, "mojolearn.KaplanMeierFitter", b)
    var dur = _vec(args[1], who, "durations", context)
    var n = dur.n
    if n < 1:
        raise Error("ValueError: KaplanMeierFitter: durations must hold at least one subject")
    var ev = _events(args[2], n, who, "event_observed", context)
    var wt = _weights(args[8], n, who, "weights", context)
    var ones = _ones(n if (ev.address == 0 or wt.address == 0) else 0)
    var has_entry = args[4] is not None
    var entry = _Vec(PythonObject(None), 0, 0, False)
    if has_entry:
        entry = _vec(args[4], who, "entry", context)
        if entry.n != n:
            raise Error("ValueError: KaplanMeierFitter: entry has " + String(entry.n) + " values for " + String(n)
                        + " durations")
        if any_after(entry.ptr(), dur.ptr(), n):
            raise Error("ValueError: KaplanMeierFitter: an entry time is after its duration")
    var given = _Vec(PythonObject(None), 0, 0, False)
    var n_timeline = 0
    if args[3] is not None:
        given = _vec(args[3], who, "timeline", context)
        if given.n < 1:
            raise Error("ValueError: KaplanMeierFitter: timeline must hold at least one time")
        n_timeline = given.n
    var alpha_word = args[6]
    if alpha_word is None:
        alpha_word = family_raw_get(model, "alpha")
    var alpha = _alpha(alpha_word, who, b)
    var ci = _ci_code(family_raw_get(model, "ci_transform"), b)
    var label = args[5]
    if label is None:
        label = family_raw_get(model, "label")
    if label is None:
        label = PythonObject("KM_estimate")
    # the request: outputs sized for the most rows (n + the entry keys) and points
    var rows_cap = n + (n if has_entry else 1)
    var pts_cap = n_timeline if n_timeline > 0 else rows_cap
    var out = List[Float64](length=rows_cap * KM_TABLE_COLUMNS + 8 * pts_cap + KM_OUT_WORDS, fill=0.0)
    var base = Int(out.unsafe_ptr())
    var req = KmFitRequest()
    req.n = n
    req.has_entry = has_entry
    req.n_timeline = n_timeline
    req.ci = ci
    req.z = normal_quantile(1.0 - 0.5 * alpha)
    req.dur = dur.address
    req.ev = ev.address if ev.address != 0 else Int(ones.unsafe_ptr())
    req.wt = wt.address if wt.address != 0 else Int(ones.unsafe_ptr())
    req.entry = entry.address
    req.timeline = given.address
    req.out_table = base
    req.out_t = base + 8 * rows_cap * KM_TABLE_COLUMNS
    req.out_s = req.out_t + 8 * pts_cap
    req.out_v = req.out_s + 8 * pts_cap
    req.out_band = req.out_v + 8 * pts_cap
    req.out_cdf = req.out_band + 16 * pts_cap
    req.out_cdf_band = req.out_cdf + 8 * pts_cap
    req.out_scalars = req.out_cdf_band + 16 * pts_cap
    # RUN
    surv_run(image, req.write())
    _ = dur^  # the admitted inputs stay alive through the run above
    _ = ev^
    _ = wt^
    _ = entry^
    _ = given^
    _ = len(ones)
    var sc = F64P(unsafe_from_address=req.out_scalars)
    var s_count = Int(sc[KM_OUT_ROWS])
    var m = Int(sc[KM_OUT_POINTS])
    var gone = Int(sc[KM_OUT_EXHAUSTED])
    if gone >= 0:
        # lifelines kaplan_meier_fitter.py:368-379 (its StatError; raised here as ValueError)
        raise Error("ValueError: KaplanMeierFitter: There are too few early truncation times and too many events."
                    " S(t)==0 for all t>" + String(F64P(unsafe_from_address=req.out_table)[gone * KM_TABLE_COLUMNS])
                    + ". Recommend BreslowFlemingHarringtonFitter.")
    # PACK
    mods.released()  # the GIL window above ended: the next request re-checks
    var array_module = mods.module("array")
    var timeline_out = _f64_out_n(req.out_t, m, Python.tuple(m), array_module, context)
    py_setattr(model, "timeline_", timeline_out)
    py_setattr(model, "timeline", timeline_out)  # lifelines' name (kaplan_meier_fitter.py via _preprocess_inputs)
    py_setattr(model, "survival_function_", _f64_out_n(req.out_s, m, Python.tuple(m), array_module, context))
    py_setattr(model, "cumulative_density_", _f64_out_n(req.out_cdf, m, Python.tuple(m), array_module, context))
    py_setattr(model, "variance_", _f64_out_n(req.out_v, m, Python.tuple(m), array_module, context))
    var band_out = _f64_out_n(req.out_band, 2 * m, Python.tuple(m, 2), array_module, context)
    py_setattr(model, "confidence_interval_", band_out)
    # lifelines kaplan_meier_fitter.py:392-394: the survival band under its second name, and the CDF band
    py_setattr(model, "confidence_interval_survival_function_", band_out)
    py_setattr(model, "confidence_interval_cumulative_density_",
               _f64_out_n(req.out_cdf_band, 2 * m, Python.tuple(m, 2), array_module, context))
    var table_out = _f64_out_n(req.out_table, s_count * KM_TABLE_COLUMNS, Python.tuple(s_count, KM_TABLE_COLUMNS),
                               array_module, context)
    py_setattr(model, "event_table_", table_out)
    py_setattr(model, "event_table", table_out)  # lifelines' name (an Array of the same six columns)
    py_setattr(model, "median_survival_time_", PythonObject(sc[KM_OUT_MEDIAN]))
    py_setattr(model, "median_confidence_interval_",
               _f64_out_n(req.out_scalars + 8 * KM_OUT_MEDIAN_LOWER, 2, Python.tuple(2), array_module, context))
    py_setattr(model, "alpha_", PythonObject(alpha))
    py_setattr(model, "label_", label)
    py_setattr(model, "ci_labels_", args[7])
    py_setattr(model, "n_samples_", PythonObject(n))
    _ = len(out)
    return model


def survival_km_at(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A fitted KaplanMeierFitter read at times (or probabilities): args = (model, values, kind, interpolate), kind
    0 survival, 1 cumulative density, 2 percentile, 3 at-risk counts. A scalar `values` answers a float (kinds 0 to
    2); otherwise an Array of the values' length (n x 3 for the at-risk counts)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("KaplanMeierFitter")
    var model = args[0]
    var fitted_timeline = family_raw_get_or(model, "timeline_", PythonObject(None))
    if fitted_timeline is None:
        raise Error("ValueError: This KaplanMeierFitter instance is not fitted yet. Call 'fit' first.")
    var kind = Int(py=py_call(b.int, args[2]))
    if kind < KM_AT_SURVIVAL or kind > KM_AT_RISK_COUNTS:
        raise Error("RuntimeError: unknown Kaplan-Meier read " + String(kind))
    var interpolate = Bool(py=py_call(b.bool, args[3]))
    var times = _vec(fitted_timeline, who, "timeline_", context)
    var curve = _vec(family_raw_get(model, "survival_function_"), who, "survival_function_", context)
    var table_view = classical_input(family_raw_get(model, "event_table_"), context, "event_table_")
    var table = admit_family_f64(table_view, "event_table_", context)
    var table_count = Int(py=table.shape[0])
    var table_ptr = F64P(unsafe_from_address=Int(py=classical_address(table)))
    var xs = _vec(args[1], who, "times" if kind != KM_AT_PERCENTILE else "p", context, True)
    if kind == KM_AT_PERCENTILE:
        var check = xs.ptr()
        for j in range(xs.n):  # small-loop(the caller's probabilities: an admission check)
            if not (check[j] >= 0.0 and check[j] <= 1.0):
                raise Error("ValueError: KaplanMeierFitter: p must be in [0, 1]")
    var width = 3 if kind == KM_AT_RISK_COUNTS else 1
    var out_values = List[Float64](length=xs.n * width, fill=0.0)
    var dst = F64P(unsafe_from_address=Int(out_values.unsafe_ptr()))
    var times_ptr = times.ptr()
    var curve_ptr = curve.ptr()
    var xs_ptr = xs.ptr()
    var count = times.n
    var n_x = xs.n
    # lane gpu-owed (2026-12-02): RUN is one request (survival/run.mojo KmAtRequest) on the fitted estimator's device
    var device = surv_device(family_raw_get(model, "device"), "mojolearn.KaplanMeierFitter", True, context, b)
    var image = surv_image(device, context, "mojolearn.KaplanMeierFitter", b)
    var req = KmAtRequest()
    req.kind = kind
    req.count = count
    req.interpolate = interpolate
    req.n_x = n_x
    req.table_count = table_count
    req.times = Int(times_ptr)
    req.curve = Int(curve_ptr)
    req.xs = Int(xs_ptr)
    req.table = Int(table_ptr)
    req.dst = Int(dst)
    surv_run(image, req.write())
    _ = table^
    _ = times^
    _ = curve^
    mods.released()
    if xs.scalar and width == 1:
        return PythonObject(out_values[0])
    var array_module = mods.module("array")
    var shape = Python.tuple(n_x, 3) if width == 3 else Python.tuple(n_x)
    _ = xs^
    return _f64_out(out_values, shape, array_module, context)


# ---------------------------------------------------------------- log-rank


def _weighting(value: PythonObject, b: PythonObject) raises -> Int:
    if value is None:
        return LR_LOGRANK
    if py_type(value) is b.str:
        var text = String(value)
        if text == "wilcoxon":
            return LR_WILCOXON
        if text == "tarone-ware":
            return LR_TARONE_WARE
        if text == "peto":
            return LR_PETO
        if text == "fleming-harrington":
            return LR_FLEMING_HARRINGTON
    raise Error("ValueError: weightings must be None, 'wilcoxon', 'tarone-ware', 'peto' or 'fleming-harrington'")


def _fh(weighting: Int, p_word: PythonObject, q_word: PythonObject, b: PythonObject) raises -> Tuple[Float64, Float64]:
    if weighting != LR_FLEMING_HARRINGTON:
        return (0.0, 0.0)
    if p_word is None or q_word is None:
        raise Error("ValueError: weightings='fleming-harrington' needs p and q")
    var p = Float64(py=py_call(b.float, p_word))
    var q = Float64(py=py_call(b.float, q_word))
    if not (p >= 0.0 and q >= 0.0):
        raise Error("ValueError: fleming-harrington p and q must be non-negative")
    return (p, q)


def _t0(word: PythonObject, b: PythonObject) raises -> Float64:
    var t0 = Float64(py=py_call(b.float, word))
    if t0 < 0.0 and t0 != -1.0:
        raise Error("ValueError: t_0 must be -1 (no truncation) or a non-negative time")
    return t0


def _publish_test(result: PythonObject, test: LogrankResult, name: String, t0_word: PythonObject,
                  weighting: PythonObject, code: Int, pq: Tuple[Float64, Float64], n_groups: Int) raises:
    py_setattr(result, "test_statistic", PythonObject(test.statistic))
    py_setattr(result, "p_value", PythonObject(test.p_value))
    py_setattr(result, "degrees_of_freedom", PythonObject(test.dof))
    # lifelines 0.30.3 statistics.py:796-820: the weighting's name replaces "logrank" in test_name (its spelling
    # "Flemington-Harrington" kept), and p, q ride on the result as keyword attributes
    var title = String("logrank")
    if code == LR_WILCOXON:
        title = "Wilcoxon"
    elif code == LR_TARONE_WARE:
        title = "Tarone-Ware"
    elif code == LR_PETO:
        title = "Peto"
    elif code == LR_FLEMING_HARRINGTON:
        title = "Flemington-Harrington"
        py_setattr(result, "p", PythonObject(pq[0]))
        py_setattr(result, "q", PythonObject(pq[1]))
    py_setattr(result, "test_name", PythonObject(name.replace("logrank", title)))
    py_setattr(result, "null_distribution", PythonObject("chi squared"))
    py_setattr(result, "t_0", t0_word)  # as given (lifelines keeps the caller's value, default -1)
    py_setattr(result, "weightings", weighting)
    py_setattr(result, "n_groups", PythonObject(n_groups))


def survival_logrank(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """multivariate_logrank_test: args = (result, event_durations, groups, event_observed, weights, t_0, weightings,
    p, q, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("multivariate_logrank_test")
    # lane cov-audit-all (2026-12-01): the test runs on the host cores and on the device (logrank_zv_device)
    var device = surv_device(args[9], "mojolearn.multivariate_logrank_test", True, context, b)
    var image = surv_image(device, context, "mojolearn.multivariate_logrank_test", b)
    var dur = _vec(args[1], who, "event_durations", context)
    var n = dur.n
    var labels = classical_encode_labels(args[2], context)
    if labels.n != n:
        raise Error("ValueError: multivariate_logrank_test: groups has " + String(labels.n) + " labels for "
                    + String(n) + " durations")
    var k = Int(py=py_call(b.len, labels.classes))
    if k < 2:
        raise Error("ValueError: multivariate_logrank_test: groups must hold at least two different labels")
    var ev = _events(args[3], n, who, "event_observed", context)
    var wt = _weights(args[4], n, who, "weights", context)
    var t0 = _t0(args[5], b)
    var weighting = _weighting(args[6], b)
    var pq = _fh(weighting, args[7], args[8], b)
    var ones = _ones(n if (ev.address == 0 or wt.address == 0) else 0)
    var ev_ptr = ev.ptr() if ev.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var wt_ptr = wt.ptr() if wt.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var codes = I32P(unsafe_from_address=Int(py=classical_address(labels.codes)))
    var dur_ptr = dur.ptr()
    var out = _logrank_run(image, dur_ptr, ev_ptr, wt_ptr, codes, n, k, t0, weighting, pq)
    _ = dur^
    _ = ev^
    _ = wt^
    _ = len(ones)
    _ = labels^
    mods.released()
    var result = args[0]  # a local, never a returned subscript (AGENTS.md part 6)
    _publish_test(result, out, "multivariate_logrank_test", args[5], args[6], weighting, pq, k)
    return result


def _join(a: _Vec, b_vec: _Vec, na: Int, nb: Int) -> List[Float64]:
    """The two groups' words end to end (a missing input is ones)."""
    var joined = List[Float64](length=na + nb, fill=1.0)
    if a.address != 0:
        unsafe_memcpy(dest=joined.unsafe_ptr(), src=a.ptr(), count=na)
    if b_vec.address != 0:
        unsafe_memcpy(dest=joined.unsafe_ptr() + na, src=b_vec.ptr(), count=nb)
    return joined^


def survival_logrank_two(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """logrank_test: args = (result, durations_A, durations_B, event_observed_A, event_observed_B, t_0, weights_A,
    weights_B, weightings, p, q, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("logrank_test")
    var device = surv_device(args[11], "mojolearn.logrank_test", True, context, b)
    var image = surv_image(device, context, "mojolearn.logrank_test", b)
    var da = _vec(args[1], who, "durations_A", context)
    var db = _vec(args[2], who, "durations_B", context)
    var na = da.n
    var nb = db.n
    if na < 1 or nb < 1:
        raise Error("ValueError: logrank_test: each group needs at least one subject")
    var ea = _events(args[3], na, who, "event_observed_A", context)
    var eb = _events(args[4], nb, who, "event_observed_B", context)
    var t0 = _t0(args[5], b)
    var wa = _weights(args[6], na, who, "weights_A", context)
    var wb = _weights(args[7], nb, who, "weights_B", context)
    var weighting = _weighting(args[8], b)
    var pq = _fh(weighting, args[9], args[10], b)
    var n = na + nb
    var dur = _join(da, db, na, nb)
    var ev = _join(ea, eb, na, nb)
    var wt = _join(wa, wb, na, nb)
    # group codes: A is 0, B is 1 (a fill and one zeroing of A's words)
    var codes = List[Int32](length=n, fill=Int32(1))
    unsafe_memset_zero(codes.unsafe_ptr(), na)
    var dur_ptr = F64P(unsafe_from_address=Int(dur.unsafe_ptr()))
    var ev_ptr = F64P(unsafe_from_address=Int(ev.unsafe_ptr()))
    var wt_ptr = F64P(unsafe_from_address=Int(wt.unsafe_ptr()))
    var code_ptr = I32P(unsafe_from_address=Int(codes.unsafe_ptr()))
    var out = _logrank_run(image, dur_ptr, ev_ptr, wt_ptr, code_ptr, n, 2, t0, weighting, pq)
    _ = len(dur)
    _ = len(ev)
    _ = len(wt)
    _ = len(codes)
    _ = da^
    _ = db^
    _ = ea^
    _ = eb^
    _ = wa^
    _ = wb^
    mods.released()
    var result = args[0]  # a local, never a returned subscript (AGENTS.md part 6)
    _publish_test(result, out, "logrank_test", args[5], args[8], weighting, pq, 2)
    return result

