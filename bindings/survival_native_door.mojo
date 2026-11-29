# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the survival functions (lane survival-1, 2026-11-29), reached from bindings/prep_owner_native_door.mojo
for the module-level operation codes PREP_OPN_SURVIVAL_KM_FIT, PREP_OPN_SURVIVAL_KM_AT, PREP_OPN_SURVIVAL_LOGRANK and
PREP_OPN_SURVIVAL_LOGRANK_TWO (tested after every older code of that door, so no older call pays a compare).

UNPACK: the estimator's fields and the call's arguments; each numeric input as float64 words (`classical_input`,
then `admit_family_f64`: one parallel cast unless it is already C-order float64), refused when not one-dimensional
or not finite; group labels as int32 codes (`classical_encode_labels`). RUN: survival/km.mojo and
survival/logrank.mojo on the host cores with the GIL released. PACK: the fitted attributes (float64 Arrays) on the
estimator, or the test's attributes on the result object the public function passed in.

The survival functions are a CPU implementation only (the door's device rule: `device="gpu"` is refused by name,
None and "cpu" run on the host cores of any installation). No module state.
"""
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.classical_arrays_door import classical_address, classical_input
from bindings.admitted_family_door import admit_family_f64
from bindings.classical_labels_door import classical_encode_labels
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from providers.python.function_device_boundary_door import function_device_admit
from core.host_finite_scan import host_all_finite_f64
from bindings.prep_keys_unpack import (
    PREP_OPN_SURVIVAL_KM_FIT, PREP_OPN_SURVIVAL_KM_AT, PREP_OPN_SURVIVAL_LOGRANK,
)
from survival.common import F64P, I32P, any_not_positive, any_after
from survival.km import (
    KmFit, km_fit, km_at, km_table_rows, km_band_rows, km_cdf, km_sorted, KM_TABLE_COLUMNS,
    KM_CI_LOGLOG, KM_CI_LOG, KM_CI_PLAIN, KM_AT_SURVIVAL, KM_AT_CDF, KM_AT_PERCENTILE, KM_AT_RISK_COUNTS,
)
from survival.logrank import (
    LogrankResult, logrank, LR_LOGRANK, LR_WILCOXON, LR_TARONE_WARE, LR_PETO, LR_FLEMING_HARRINGTON,
)

#: the survival functions have a CPU implementation only (bindings/prep_owner_native_door.mojo's device rule)
comptime _SURV_HAS_GPU = False
comptime _SURV_HAS_CPU = True


struct _Vec(Movable):
    """One admitted float64 input: the array whose words are read (kept alive by the caller through the run), its
    address, its length and whether it was a scalar."""
    var array: PythonObject
    var address: Int
    var n: Int
    var scalar: Bool

    def __init__(out self, array: PythonObject, address: Int, n: Int, scalar: Bool):
        self.array = array
        self.address = address
        self.n = n
        self.scalar = scalar

    def ptr(self) -> F64P:
        return F64P(unsafe_from_address=self.address)


def _vec(source: PythonObject, who: String, name: String, context: PythonObject, scalar_ok: Bool = False) raises -> _Vec:
    """`source` as float64 words: a one-dimensional input (or an (n, 1) column; a scalar where `scalar_ok`),
    refused when any word is NaN or infinite."""
    var view = classical_input(source, context, name)
    var arr = admit_family_f64(view, name, context)
    var nd = Int(py=arr.ndim)
    var rows = 1
    var cols = 1
    if nd >= 1:
        rows = Int(py=arr.shape[0])
    if nd == 2:
        cols = Int(py=arr.shape[1])
    if (nd == 0 and not scalar_ok) or nd > 2 or cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(F64P(unsafe_from_address=address), rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return _Vec(arr, address, rows, nd == 0)


def _ones(n: Int) -> List[Float64]:
    return List[Float64](length=n, fill=1.0)


def _f64_out(values: List[Float64], shape: PythonObject, module: PythonObject, context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding `values` (one memcpy into an `array.array`, which becomes its store)."""
    var flat = _py_array(module, "d", values.unsafe_ptr().bitcast[UInt8](), len(values) * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def _device(word: PythonObject, who: String, context: PythonObject, b: PythonObject) raises:
    """The `device` rule: None and "cpu" run on the host cores; "gpu" is refused (no device implementation)."""
    _ = function_device_admit(word, who, _SURV_HAS_GPU, _SURV_HAS_CPU, context, b)


def _alpha(value: PythonObject, who: String, b: PythonObject) raises -> Float64:
    var alpha = Float64(py=py_call(b.float, value))
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: " + who + ": alpha must be in (0, 1)")
    return alpha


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


def _events(source: PythonObject, n: Int, who: String, name: String, context: PythonObject) raises -> _Vec:
    """The event flags: None is every subject observed (a fresh vector of ones, held by the returned array)."""
    if source is None:
        return _Vec(PythonObject(None), 0, n, False)
    var ev = _vec(source, who, name, context)
    if ev.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(ev.n) + " values for " + String(n)
                    + " durations")
    return ev^


def _weights(source: PythonObject, n: Int, who: String, name: String, context: PythonObject) raises -> _Vec:
    if source is None:
        return _Vec(PythonObject(None), 0, n, False)
    var wt = _vec(source, who, name, context)
    if wt.n != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(wt.n) + " values for " + String(n)
                    + " durations")
    if any_not_positive(wt.ptr(), n):
        raise Error("ValueError: " + who + ": " + name + " must be positive")
    return wt^


# ---------------------------------------------------------------- Kaplan-Meier


def survival_km_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """KaplanMeierFitter.fit(durations, event_observed, timeline, entry, label, alpha, ci_labels, weights): args =
    (model, durations, event_observed, timeline, entry, label, alpha, ci_labels, weights)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("KaplanMeierFitter")
    var model = args[0]
    _device(family_raw_get(model, "device"), "mojolearn.KaplanMeierFitter", context, b)
    var dur = _vec(args[1], who, "durations", context)
    var n = dur.n
    if n < 1:
        raise Error("ValueError: KaplanMeierFitter: durations must hold at least one subject")
    var ev = _events(args[2], n, who, "event_observed", context)
    var wt = _weights(args[8], n, who, "weights", context)
    var ones = _ones(n if (ev.address == 0 or wt.address == 0) else 0)
    var ev_ptr = ev.ptr() if ev.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var wt_ptr = wt.ptr() if wt.address != 0 else F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var has_entry = args[4] is not None
    var entry = _Vec(PythonObject(None), 0, 0, False)
    if has_entry:
        entry = _vec(args[4], who, "entry", context)
        if entry.n != n:
            raise Error("ValueError: KaplanMeierFitter: entry has " + String(entry.n) + " values for " + String(n)
                        + " durations")
        if any_after(entry.ptr(), dur.ptr(), n):
            raise Error("ValueError: KaplanMeierFitter: an entry time is after its duration")
    var timeline = List[Float64]()
    var n_timeline = 0
    if args[3] is not None:
        var given = _vec(args[3], who, "timeline", context)
        if given.n < 1:
            raise Error("ValueError: KaplanMeierFitter: timeline must hold at least one time")
        n_timeline = given.n
        timeline = km_sorted(given.ptr(), n_timeline)
        _ = given^
    var dummy = List[Float64](length=1, fill=0.0)
    var tl_ptr = F64P(unsafe_from_address=Int(timeline.unsafe_ptr())) if n_timeline > 0 else F64P(
        unsafe_from_address=Int(dummy.unsafe_ptr()))
    var en_ptr = entry.ptr() if has_entry else F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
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
    var dur_ptr = dur.ptr()
    # RUN
    var fit = KmFit()
    with GILReleased(Python()):
        fit = km_fit(dur_ptr, ev_ptr, wt_ptr, en_ptr, n, has_entry, tl_ptr, n_timeline, alpha, ci)
    _ = dur^  # the admitted inputs stay alive through the run above
    _ = ev^
    _ = wt^
    _ = entry^
    _ = len(ones)
    _ = len(timeline)
    _ = len(dummy)
    # PACK
    mods.released()  # the GIL window above ended: the next request re-checks
    var array_module = mods.module("array")
    var m = len(fit.timeline)
    var s_count = fit.table.count()
    py_setattr(model, "timeline_", _f64_out(fit.timeline, Python.tuple(m), array_module, context))
    py_setattr(model, "survival_function_", _f64_out(fit.survival, Python.tuple(m), array_module, context))
    py_setattr(model, "cumulative_density_", _f64_out(km_cdf(fit), Python.tuple(m), array_module, context))
    py_setattr(model, "variance_", _f64_out(fit.variance, Python.tuple(m), array_module, context))
    py_setattr(model, "confidence_interval_", _f64_out(km_band_rows(fit), Python.tuple(m, 2), array_module, context))
    py_setattr(model, "event_table_", _f64_out(km_table_rows(fit.table), Python.tuple(s_count, KM_TABLE_COLUMNS),
                                               array_module, context))
    py_setattr(model, "median_survival_time_", PythonObject(fit.median))
    var med_band = List[Float64](length=2, fill=0.0)
    med_band[0] = fit.median_lower
    med_band[1] = fit.median_upper
    py_setattr(model, "median_confidence_interval_", _f64_out(med_band, Python.tuple(2), array_module, context))
    py_setattr(model, "alpha_", PythonObject(alpha))
    py_setattr(model, "label_", label)
    py_setattr(model, "ci_labels_", args[7])
    py_setattr(model, "n_samples_", PythonObject(n))
    _ = fit^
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
    with GILReleased(Python()):
        km_at(kind, times_ptr, curve_ptr, count, interpolate, xs_ptr, n_x, dst, table_ptr, table_count)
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


def _publish_test(result: PythonObject, out: LogrankResult, name: String, t0: Float64, weighting: PythonObject,
                  n_groups: Int) raises:
    py_setattr(result, "test_statistic", PythonObject(out.statistic))
    py_setattr(result, "p_value", PythonObject(out.p_value))
    py_setattr(result, "degrees_of_freedom", PythonObject(out.dof))
    py_setattr(result, "test_name", PythonObject(name))
    py_setattr(result, "null_distribution", PythonObject("chi squared"))
    py_setattr(result, "t_0", PythonObject(t0))
    py_setattr(result, "weightings", weighting)
    py_setattr(result, "n_groups", PythonObject(n_groups))


def survival_logrank(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """multivariate_logrank_test: args = (result, event_durations, groups, event_observed, weights, t_0, weightings,
    p, q, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("multivariate_logrank_test")
    _device(args[9], "mojolearn.multivariate_logrank_test", context, b)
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
    var out = LogrankResult(0.0, 1.0, k - 1)
    with GILReleased(Python()):
        out = logrank(dur_ptr, ev_ptr, wt_ptr, codes, n, k, t0, weighting, pq[0], pq[1])
    _ = dur^
    _ = ev^
    _ = wt^
    _ = len(ones)
    _ = labels^
    mods.released()
    var result = args[0]  # a local, never a returned subscript (AGENTS.md part 6)
    _publish_test(result, out, "multivariate_logrank_test", t0, args[6], k)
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
    _device(args[11], "mojolearn.logrank_test", context, b)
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
    var out = LogrankResult(0.0, 1.0, 1)
    with GILReleased(Python()):
        out = logrank(dur_ptr, ev_ptr, wt_ptr, code_ptr, n, 2, t0, weighting, pq[0], pq[1])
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
    _publish_test(result, out, "logrank_test", t0, args[8], 2)
    return result


def survival_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The door's dispatch by the operation codes of bindings/prep_keys_unpack.mojo (fit, read, k groups, two)."""
    if op == PREP_OPN_SURVIVAL_KM_FIT:
        return survival_km_fit(args, context)
    if op == PREP_OPN_SURVIVAL_KM_AT:
        return survival_km_at(args, context)
    if op == PREP_OPN_SURVIVAL_LOGRANK:
        return survival_logrank(args, context)
    return survival_logrank_two(args, context)
