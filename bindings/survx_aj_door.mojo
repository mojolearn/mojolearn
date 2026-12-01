# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `AalenJohansenFitter` (lane nf-survx, 2026-12-01), reached from the survx family's entry
(bindings/survx_family_door.mojo) for SURVX_OP_AJ_FIT and SURVX_OP_AJ_AT.

UNPACK: the estimator's fields and the call's arguments, once, before any work: the durations, the event codes
(whole numbers >= 0: 0 censored, k the cause), the cause of interest (present among the codes), the weights
(positive), the entry times (each at most its duration), the caller's timeline (sorted here) and the band level;
the `device` rule (bindings/survx_run_door.mojo: the host cores, or the survx GPU image for a GPU call; lane
cov-nf-b, GPU-gap round, 2026-12-01). RUN: survx/aj.mojo `aj_fit` with the GIL released, or its bodies on the
device (survx/survx_device.mojo `aj_fit_device`). PACK: the fitted attributes as float64 Arrays on the estimator. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.survival_unpack import _Vec, _vec, _ones, _f64_out, _device, _alpha, _weights
from survival.common import F64P, any_after
from survival.km import km_sorted
from survx.common import codes_admissible, distinct_causes
from std.memory import bitcast
from survx.aj import (
    AjFit, aj_fit, aj_table_rows, aj_band_rows, aj_read_back, AJ_TABLE_COLUMNS, RUN_AJ_FIT, AJW_LEN, AJW_OP, AJW_N,
    AJW_HAS_ENTRY, AJW_DUR, AJW_CODES, AJW_WT, AJW_ENTRY, AJW_CAUSE, AJW_TIMELINE, AJW_NT, AJW_ALPHA, AJW_TIMES,
    AJW_OSCALARS,
)
from bindings.survx_run_door import survx_device, survx_image, survx_read_run, survx_image_run
from survx.reads import ReadWords, READ_AJ, R_M, R_NB, R_BASE, R_CURVE, R_TIMES, R_DST, R_NDST


def survx_codes(source: PythonObject, n: Int, who: String, context: PythonObject) raises -> _Vec:
    """The event codes: one float64 word per subject, each a whole number >= 0 (0 censored, k > 0 the cause)."""
    if source is None:
        raise Error("ValueError: " + who + ": event_observed is required (0 for censored, k > 0 for an event of "
                    + "cause k)")
    var ev = _vec(source, who, "event_observed", context)
    if ev.n != n:
        raise Error("ValueError: " + who + ": event_observed has " + String(ev.n) + " values for " + String(n)
                    + " durations")
    if not codes_admissible(ev.ptr(), n):
        raise Error("ValueError: " + who + ": event_observed must hold whole numbers >= 0 (0 for censored, k > 0 "
                    + "for an event of cause k)")
    return ev^


def survx_cause(word: PythonObject, causes: List[Float64], who: String, b: PythonObject) raises -> Float64:
    """The cause of interest: a whole number > 0 among the event codes."""
    if word is None:
        raise Error("ValueError: " + who + ": event_of_interest is required")
    var cause = Float64(py=py_call(b.float, word))
    var found = False
    for c in range(len(causes)):  # small-loop(the distinct causes: a handful)
        if causes[c] == cause:
            found = True
    if not found:
        raise Error("ValueError: " + who + ": event_of_interest " + String(cause) + " is not among the event codes")
    return cause


def survx_aj_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """AalenJohansenFitter.fit: args = (model, durations, event_observed, event_of_interest, timeline, entry, label,
    alpha, ci_labels, weights)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("AalenJohansenFitter")
    var model = args[0]
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.AalenJohansenFitter", context, b)
    var image = survx_image(device, context, who, b)
    # jitter_level and seed: accepted and fixed (ties are handled exactly, nothing is drawn: survx/aj.mojo)
    var jitter = Float64(py=py_call(b.float, family_raw_get(model, "jitter_level")))
    if not (jitter >= 0.0):
        raise Error("ValueError: AalenJohansenFitter: jitter_level must be non-negative")
    var calc_var = Bool(py=py_call(b.bool, family_raw_get(model, "calculate_variance")))
    var dur = _vec(args[1], who, "durations", context)
    var n = dur.n
    if n < 1:
        raise Error("ValueError: AalenJohansenFitter: durations must hold at least one subject")
    var ev = survx_codes(args[2], n, who, context)
    var causes = distinct_causes(ev.ptr(), n)
    var cause = survx_cause(args[3], causes, who, b)
    var wt = _weights(args[9], n, who, "weights", context)
    var ones = _ones(n if wt.address == 0 else 0)
    var wt_ptr = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))  # if statements, never a pointer ternary (part 6)
    if wt.address != 0:
        wt_ptr = wt.ptr()
    var has_entry = args[5] is not None
    var entry = _Vec(PythonObject(None), 0, 0, False)
    if has_entry:
        entry = _vec(args[5], who, "entry", context)
        if entry.n != n:
            raise Error("ValueError: AalenJohansenFitter: entry has " + String(entry.n) + " values for " + String(n)
                        + " durations")
        if any_after(entry.ptr(), dur.ptr(), n):
            raise Error("ValueError: AalenJohansenFitter: an entry time is after its duration")
    var timeline = List[Float64]()
    var n_timeline = 0
    if args[4] is not None:
        var given = _vec(args[4], who, "timeline", context)
        if given.n < 1:
            raise Error("ValueError: AalenJohansenFitter: timeline must hold at least one time")
        n_timeline = given.n
        timeline = km_sorted(given.ptr(), n_timeline)
        _ = given^
    var dummy = List[Float64](length=1, fill=0.0)
    var tl_ptr = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    if n_timeline > 0:
        tl_ptr = F64P(unsafe_from_address=Int(timeline.unsafe_ptr()))
    var en_ptr = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    if has_entry:
        en_ptr = entry.ptr()
    var alpha_word = args[7]
    if alpha_word is None:
        alpha_word = family_raw_get(model, "alpha")
    var alpha = _alpha(alpha_word, who, b)
    var label = args[6]
    if label is None:
        label = PythonObject("AJ_estimate")
    var dur_ptr = dur.ptr()
    var ev_ptr = ev.ptr()
    # RUN: on the host cores, or the survx GPU image (survx/aj.mojo's bodies on both columns)
    var fit = AjFit()
    if image is None:
        with GILReleased(Python()):
            fit = aj_fit(dur_ptr, ev_ptr, wt_ptr, en_ptr, n, has_entry, cause, tl_ptr, n_timeline, alpha)
    else:
        # the most table rows there can be (every duration and entry key distinct), and the output timeline's
        var cap = n + (n if has_entry else 1)
        var m_cap = n_timeline if n_timeline > 0 else cap
        var cols = List[List[Float64]]()
        for c in range(12):  # driver-loop: the seven table columns, then the five output columns
            cols.append(List[Float64](length=max(cap if c < 7 else m_cap, 1), fill=0.0))
        var t_word = List[Int](length=1, fill=0)
        var words = List[Int](length=AJW_LEN, fill=0)
        words[AJW_OP] = RUN_AJ_FIT
        words[AJW_N] = n
        words[AJW_HAS_ENTRY] = 1 if has_entry else 0
        words[AJW_DUR] = Int(dur_ptr)
        words[AJW_CODES] = Int(ev_ptr)
        words[AJW_WT] = Int(wt_ptr)
        words[AJW_ENTRY] = Int(en_ptr)
        words[AJW_CAUSE] = Int(bitcast[DType.int64](cause))
        words[AJW_TIMELINE] = Int(tl_ptr)
        words[AJW_NT] = n_timeline
        words[AJW_ALPHA] = Int(bitcast[DType.int64](alpha))
        for c in range(12):  # driver-loop: the twelve output columns' addresses
            words[AJW_TIMES + c] = Int(cols[c].unsafe_ptr())
        words[AJW_OSCALARS] = Int(t_word.unsafe_ptr())
        survx_image_run(image, Int(words.unsafe_ptr()), AJW_LEN)
        _ = len(words)
        var t_count = t_word[0]
        fit = aj_read_back(cols, t_count, t_count if n_timeline == 0 else n_timeline)
    _ = dur^  # the admitted inputs stay alive through the run above
    _ = ev^
    _ = wt^
    _ = entry^
    _ = len(ones)
    _ = len(timeline)
    _ = len(dummy)
    # PACK
    mods.released()  # the GIL window above ended: the next request re-checks
    var am = mods.module("array")
    var m = fit.table.count() if n_timeline == 0 else n_timeline
    var t_count = fit.table.count()
    # every fitted list holds exactly m (or t_count) words: n >= 1 gives at least one table row
    var timeline_out = _f64_out(fit.timeline, Python.tuple(m), am, context)
    py_setattr(model, "timeline_", timeline_out)
    py_setattr(model, "timeline", timeline_out)  # lifelines' name
    py_setattr(model, "cumulative_density_", _f64_out(fit.cif, Python.tuple(m), am, context))
    if calc_var:
        py_setattr(model, "variance_", _f64_out(fit.variance, Python.tuple(m), am, context))
        py_setattr(model, "confidence_interval_", _f64_out(aj_band_rows(fit), Python.tuple(m, 2), am, context))
    var table_out = _f64_out(aj_table_rows(fit), Python.tuple(t_count, AJ_TABLE_COLUMNS), am, context)
    py_setattr(model, "event_table_", table_out)
    py_setattr(model, "event_table", table_out)  # lifelines' name
    py_setattr(model, "event_of_interest_", PythonObject(Int(cause)))
    py_setattr(model, "alpha_", PythonObject(alpha))
    py_setattr(model, "label_", label)
    py_setattr(model, "ci_labels_", args[8])
    py_setattr(model, "n_samples_", PythonObject(n))
    _ = fit^
    return model


def survx_aj_at(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """AalenJohansenFitter.cumulative_density_at_times: args = (model, times). A scalar answers a float; otherwise an
    Array of the times' length (the right-continuous step, 0 before the first time)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("AalenJohansenFitter")
    var model = args[0]
    var fitted = family_raw_get_or(model, "timeline_", PythonObject(None))
    if fitted is None:
        raise Error("ValueError: This AalenJohansenFitter instance is not fitted yet. Call 'fit' first.")
    var times = _vec(fitted, who, "timeline_", context)
    var curve = _vec(family_raw_get(model, "cumulative_density_"), who, "cumulative_density_", context)
    var xs = _vec(args[1], who, "times", context, True)
    if xs.n < 1 and not xs.scalar:
        return _f64_out(List[Float64](), Python.tuple(0), mods.module("array"), context)
    var out_values = List[Float64](length=max(xs.n, 1), fill=0.0)
    var n_x = xs.n
    var device = survx_device(family_raw_get(model, "device"), "mojolearn.AalenJohansenFitter", context, b)
    var image = survx_image(device, context, who, b)
    # RUN: survx/reads.mojo `aj_read_body` on the host or the survx GPU image
    var words = ReadWords(READ_AJ)
    words.set(R_M, n_x)
    words.set(R_NB, times.n)
    words.set(R_BASE, times.address)
    words.set(R_CURVE, curve.address)
    words.set(R_TIMES, xs.address)
    words.set(R_DST, Int(out_values.unsafe_ptr()))
    words.set(R_NDST, n_x)
    survx_read_run(image, words)
    _ = words^
    _ = times^
    _ = curve^
    mods.released()
    if xs.scalar:
        return PythonObject(out_values[0])
    var am = mods.module("array")
    _ = xs^
    return _f64_out(out_values, Python.tuple(n_x), am, context)
