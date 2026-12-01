# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the conformal estimator wrappers (lane nf-conformal, 2026-12-01): SplitConformalRegressor and
SplitConformalClassifier (MAPIE's names and methods), reached from the family's entry for their operation words.

THE WRAPPED ESTIMATOR IS CALLED NATIVELY. A mojolearn estimator is cloned, fitted and asked for predictions through
the model-selection owner's compiled entry and its connected plan table (`family_msel_estimator_clone`,
`family_msel_estimator_call`; the same ABI the prep owners and cross-validation use,
bindings/prep_native_estimator_door.mojo): the estimator's Python `fit`, `predict` or `__init__` is never called.
The entry and the plan table are connected into the family's context once, when the wrapper module is imported
(python/mojolearn/_conformal_estimators.py), with the default estimators MAPIE uses (a prototype of each, cloned
natively, never fitted itself). An estimator without a connected plan (a user class, a scikit-learn estimator) is
refused by the plan table in its own words.

UNPACK: the wrapper's fields (object.__getattribute__), the call's arrays. RUN: conformal/ on the host cores with the
GIL released (the scores, ranks and bounds); the estimator's own fit and predict run where its own `device` says.
PACK: fitted attributes on the wrapper; (y_pred, intervals) or (y_pred, sets). No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_type, py_get, py_setattr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.prep_native_estimator_door import prep_entry_call
from bindings.conformal_unpack import (
    ConfVec, conf_none, conf_vec, conf_mat, conf_same, conf_levels, conf_float, conf_int, conf_flag, conf_choice,
    conf_seed, conf_device, conf_codes, conf_f64_out, conf_u8_out, conf_shape3,
)
from bindings.conformal_array_door import regression_score_names, class_score_names, last_label_code, class_args
from conformal.common import F64P, U8P, codes_from_labels
from conformal.split import SplitCalibration, split_calibrate, split_intervals, level_quantiles, level_ranks
from conformal.classify import ClassCalibration, class_calibrate, class_sets, CLASS_LAC, LAST_TRUE, LAST_RANDOMIZED


# ---------------------------------------------------------------- the native estimator ABI


def conf_entry(context: PythonObject) raises -> PythonObject:
    var entry = py_get(context, PythonObject("native_estimator_entry"))
    if entry is None:
        raise Error("ImportError: mojolearn: the conformal estimator wrappers need the native estimator entry"
                    + " (connected by mojolearn.conformal's wrapper module at its import)")
    return entry


def conf_hub(context: PythonObject) raises -> PythonObject:
    var hub = py_get(context, PythonObject("native_estimator_context"))
    if hub is None:
        raise Error("ImportError: mojolearn: the native estimator plans are not connected")
    return hub


def est_clone(est: PythonObject, context: PythonObject) raises -> PythonObject:
    """`type(est)(**est.get_params(deep=False))`, built natively from the constructor schema."""
    return prep_entry_call(conf_entry(context),
                           Python.tuple(est, "family_msel_estimator_clone", Python.tuple(), conf_hub(context)))


def est_call(est: PythonObject, method: String, args: PythonObject, keywords: PythonObject,
             context: PythonObject) raises -> PythonObject:
    """`est.<method>(*args, **keywords)` as the compiled operation est's plan names."""
    return prep_entry_call(conf_entry(context),
                           Python.tuple(est, "family_msel_estimator_call", Python.tuple(method, args, keywords),
                                        conf_hub(context)))


def est_set_params(est: PythonObject, params: PythonObject, context: PythonObject) raises:
    """`est.set_params(**params)` through the plan's set_params recipe (the dict positional, as model selection
    calls it)."""
    _ = est_call(est, "set_params", Python.tuple(params), PythonObject(None), context)


def wrapper_estimator(model: PythonObject, default_key: String, context: PythonObject) raises -> PythonObject:
    """The wrapper's `estimator`, or the family's default prototype for None (MAPIE's defaults)."""
    var est = family_raw_get(model, "estimator")
    if est is not None:
        return est
    var proto = py_get(context, PythonObject(default_key))
    if proto is None:
        raise Error("ImportError: mojolearn: the default estimator of this wrapper is not connected")
    return proto


def keywords_of(value: PythonObject, who: String, name: String) raises -> PythonObject:
    """`fit_params` / `predict_params`: None or a dict, handed on as keywords."""
    if value is None:
        return value
    var b = native_loaded_module("builtins")
    if py_type(value) is not b.dict:
        raise Error("TypeError: " + who + ": " + name + " must be None or a dict")
    return value


def fit_clone(model: PythonObject, default_key: String, x: PythonObject, y: PythonObject, fit_params: PythonObject,
              who: String, context: PythonObject) raises:
    """`fit` of a wrapper built with prefit=False: a native clone of the estimator, fitted on (X, y), kept as
    `estimator_`."""
    if conf_flag(family_raw_get(model, "prefit"), who, "prefit"):
        raise Error("ValueError: " + who + ": the estimator is prefit (prefit=True); call conformalize directly, or"
                    + " construct the wrapper with prefit=False to fit here")
    var clone = est_clone(wrapper_estimator(model, default_key, context), context)
    _ = est_call(clone, "fit", Python.tuple(x, y), keywords_of(fit_params, who, "fit_params"), context)
    py_setattr(model, "estimator_", clone)


def fitted_estimator(model: PythonObject, who: String) raises -> PythonObject:
    """The estimator conformalize and predict use: `estimator_` (set by fit, or by conformalize for a prefit
    estimator)."""
    var est = family_raw_get_or(model, "estimator_", PythonObject(None))
    if est is None:
        raise Error("ValueError: " + who + ": the estimator is not fitted; call fit first (prefit=False), or pass a"
                    + " fitted estimator with prefit=True")
    return est


def conformalize_estimator(model: PythonObject, default_key: String, who: String,
                           context: PythonObject) raises -> PythonObject:
    """For prefit=True the given estimator becomes `estimator_` here; otherwise fit must have run."""
    if conf_flag(family_raw_get(model, "prefit"), who, "prefit"):
        var est = family_raw_get(model, "estimator")
        if est is None:
            raise Error("ValueError: " + who + ": prefit=True needs a fitted estimator")
        py_setattr(model, "estimator_", est)
        return est
    return fitted_estimator(model, who)


def predict_vec(est: PythonObject, x: PythonObject, keywords: PythonObject, who: String,
                context: PythonObject) raises -> ConfVec:
    """The estimator's predictions on X as float64 words (one cast of its output)."""
    var pred = est_call(est, "predict", Python.tuple(x), keywords, context)
    return conf_vec(pred, who, "the estimator's predictions", context)


def same_levels(model: PythonObject, levels: ConfVec, who: String, context: PythonObject) raises:
    """The confidence levels at predict must be the ones conformalize used (their ranks are kept)."""
    var kept = conf_vec(family_raw_get(model, "_conformal_levels"), who, "_conformal_levels", context, True)
    var changed = kept.n != levels.n
    if not changed:
        for l in range(levels.n):  # small-loop(confidence levels)
            if kept.ptr()[l] != levels.ptr()[l]:
                changed = True
    if changed:
        raise Error("ValueError: " + who + ": confidence_level changed after conformalize; call conformalize again")


# ---------------------------------------------------------------- SplitConformalRegressor


def scr_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalRegressor.fit(X_train, y_train, fit_params): args = (model, X_train, y_train, fit_params)."""
    var who = String("SplitConformalRegressor.fit")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    fit_clone(model, "conformal_default_regressor", args[1], args[2], args[3], who, context)
    return model


def scr_score_kind(model: PythonObject, who: String) raises -> Int:
    var kind = conf_choice(family_raw_get(model, "conformity_score"), who, "conformity_score", regression_score_names())
    if kind != 0:
        raise Error("ValueError: " + who + ": conformity_score='residual_normalized' needs a scale per row; the"
                    + " wrapper takes 'absolute'. Use mojolearn.conformal.split_conformal_interval with sigma and"
                    + " sigma_conformalize for the normalized score")
    return kind


def scr_conformalize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalRegressor.conformalize(X_conformalize, y_conformalize, predict_params): args = (model, X, y,
    predict_params). Keeps `conformity_scores_` (as given) and their ascending order."""
    var who = String("SplitConformalRegressor.conformalize")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    _ = scr_score_kind(model, who)
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    var est = conformalize_estimator(model, "conformal_default_regressor", who, context)
    var y = conf_vec(args[2], who, "y_conformalize", context)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var yhat = predict_vec(est, args[1], keywords_of(args[3], who, "predict_params"), who, context)
    conf_same(yhat, y.n, who, "the estimator's predictions", "y_conformalize")
    var m = y.n
    var yp = y.ptr()
    var hp = yhat.ptr()
    var lp = levels.ptr()
    var n_levels = levels.n
    var cal = SplitCalibration()
    with GILReleased(Python()):
        cal = split_calibrate(yp, hp, hp, m, False, lp, n_levels)
    _ = y^
    _ = yhat^
    py_setattr(model, "conformity_scores_", conf_f64_out(cal.scores, Python.tuple(m), context))
    py_setattr(model, "_conformal_sorted", conf_f64_out(cal.sorted, Python.tuple(m), context))
    py_setattr(model, "_conformal_levels", levels.array)
    return model


def scr_predict_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalRegressor.predict_interval(X, minimize_interval_width, allow_infinite_bounds): args = (model, X,
    minimize_interval_width, allow_infinite_bounds). Returns (y_pred, y_pred_intervals (n, 2, L))."""
    var who = String("SplitConformalRegressor.predict_interval")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    # The absolute score's interval is symmetric about the prediction and already the narrowest at its level, so
    # minimize_interval_width has nothing to choose; it is admitted as a flag and documented as such.
    _ = conf_flag(args[2], who, "minimize_interval_width")
    var clip = not conf_flag(args[3], who, "allow_infinite_bounds")
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    same_levels(model, levels, who, context)
    var sorted = conf_vec(family_raw_get(model, "_conformal_sorted"), who, "_conformal_sorted", context)
    var est = fitted_estimator(model, who)
    var pred_obj = est_call(est, "predict", Python.tuple(args[1]), PythonObject(None), context)
    var yhat = conf_vec(pred_obj, who, "the estimator's predictions", context)
    var n = yhat.n
    var m = sorted.n
    var n_levels = levels.n
    var hp = yhat.ptr()
    var lp = levels.ptr()
    var sp = sorted.ptr()
    var out = List[Float64](length=n * 2 * n_levels, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    with GILReleased(Python()):
        var ranks = level_ranks(m, lp, n_levels)
        var q = level_quantiles(sp, m, ranks, clip)
        split_intervals(hp, hp, n, False, q, op)
    _ = yhat^
    _ = sorted^
    _ = levels^
    return Python.tuple(pred_obj, conf_f64_out(out, conf_shape3(n, 2, n_levels), context))


def scr_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalRegressor.predict(X): the fitted estimator's prediction."""
    var who = String("SplitConformalRegressor.predict")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    return est_call(fitted_estimator(model, who), "predict", Python.tuple(args[1]), PythonObject(None), context)


# ---------------------------------------------------------------- SplitConformalClassifier


def class_codes_of(est: PythonObject, y: ConfVec, who: String, context: PythonObject) raises -> List[Float64]:
    """y's labels as column indices of the estimator's `classes_` (numeric, ascending, distinct)."""
    var classes = conf_vec(family_raw_get(est, "classes_"), who, "the estimator's classes_", context)
    var cp = classes.ptr()
    var k_classes = classes.n
    for k in range(1, k_classes):  # small-loop(classes: a fitted classifier's few labels)
        if not (cp[k - 1] < cp[k]):
            raise Error("ValueError: " + who + ": the estimator's classes_ must be ascending and distinct")
    var codes = List[Float64](length=y.n, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(codes.unsafe_ptr()))
    var yp = y.ptr()
    var n = y.n
    var bad = -1
    with GILReleased(Python()):
        bad = codes_from_labels(yp, n, cp, k_classes, dp)
    _ = classes^
    if bad >= 0:
        raise Error("ValueError: " + who + ": y_conformalize row " + String(bad) + " holds " + String(yp[bad])
                    + ", which is not one of the estimator's classes_")
    return codes^


def scc_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalClassifier.fit(X_train, y_train, fit_params): args = (model, X_train, y_train, fit_params)."""
    var who = String("SplitConformalClassifier.fit")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    fit_clone(model, "conformal_default_classifier", args[1], args[2], args[3], who, context)
    return model


def scc_conformalize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalClassifier.conformalize(X_conformalize, y_conformalize, predict_params): args = (model, X, y,
    predict_params). Keeps the quantile of every level for the deterministic and (APS / RAPS) the randomized
    last-label rule, so predict_set takes either without a second pass."""
    var who = String("SplitConformalClassifier.conformalize")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    var est = conformalize_estimator(model, "conformal_default_classifier", who, context)
    var y = conf_vec(args[2], who, "y_conformalize", context)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var proba = conf_mat(est_call(est, "predict_proba", Python.tuple(args[1]),
                                  keywords_of(args[3], who, "predict_params"), context),
                         who, "the estimator's probabilities", context)
    conf_same(proba, y.n, who, "the estimator's probabilities", "y_conformalize")
    var codes = class_codes_of(est, y, who, context)
    var k_classes = proba.cols
    var opts = class_args(family_raw_get(model, "conformity_score"), PythonObject(True), family_raw_get(model, "k_reg"),
                          family_raw_get(model, "lambda_reg"), PythonObject(None), k_classes, who)
    var kind = opts.kind
    var seed = conf_seed(family_raw_get(model, "random_state"), who) if kind != CLASS_LAC else UInt64(0)
    var m = y.n
    var pp = proba.ptr()
    var yp = F64P(unsafe_from_address=Int(codes.unsafe_ptr()))
    var lp = levels.ptr()
    var n_levels = levels.n
    var k_reg = opts.k_reg
    var lam = opts.lam
    var fixed = ClassCalibration()
    var drawn = ClassCalibration()
    with GILReleased(Python()):
        fixed = class_calibrate(pp, yp, m, k_classes, kind, k_reg, lam, LAST_TRUE, seed, lp, n_levels)
        if kind != CLASS_LAC:
            drawn = class_calibrate(pp, yp, m, k_classes, kind, k_reg, lam, LAST_RANDOMIZED, seed, lp, n_levels)
    _ = proba^
    _ = y^
    _ = len(codes)
    var passes = len(fixed.scores) // m
    var ks = List[Float64](length=n_levels, fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels)
        ks[l] = Float64(fixed.k_reg[l])
    var scores_shape = Python.tuple(m) if passes == 1 else Python.tuple(passes, m)
    py_setattr(model, "conformity_scores_", conf_f64_out(fixed.scores, scores_shape, context))
    py_setattr(model, "_conformal_q", conf_f64_out(fixed.q, Python.tuple(n_levels), context))
    py_setattr(model, "_conformal_q_randomized",
               conf_f64_out(drawn.q if kind != CLASS_LAC else fixed.q, Python.tuple(n_levels), context))
    py_setattr(model, "_conformal_k_reg", conf_f64_out(ks, Python.tuple(n_levels), context))
    py_setattr(model, "_conformal_seed", PythonObject(Int(seed)))
    py_setattr(model, "_conformal_levels", levels.array)
    return model


def scc_predict_set(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalClassifier.predict_set(X, conformity_score_params): args = (model, X, conformity_score_params).
    Returns (y_pred, y_pred_set (n, K, L) of 0 / 1)."""
    var who = String("SplitConformalClassifier.predict_set")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    same_levels(model, levels, who, context)
    var last = LAST_TRUE
    var params = args[2]
    if params is not None:
        var b = native_loaded_module("builtins")
        if py_type(params) is not b.dict:
            raise Error("TypeError: " + who + ": conformity_score_params must be None or a dict")
        var names = py_call(b.list, params)
        for i in range(len(names)):  # driver-loop: over the caller's few option names
            if py_type(names[i]) is not b.str or String(names[i]) != "include_last_label":
                raise Error("ValueError: " + who + ": conformity_score_params takes only 'include_last_label', got "
                            + String(py_call(b.repr, names[i])))
        last = last_label_code(py_get(params, PythonObject("include_last_label"), PythonObject(True)), who)
    var opts = class_args(family_raw_get(model, "conformity_score"), PythonObject(True), family_raw_get(model, "k_reg"),
                          family_raw_get(model, "lambda_reg"), PythonObject(None), 1, who)
    var kind = opts.kind
    var lam = opts.lam
    var q_name = String("_conformal_q_randomized") if last == LAST_RANDOMIZED else String("_conformal_q")
    var q = conf_vec(family_raw_get(model, q_name), who, q_name, context, True)
    var ks = conf_vec(family_raw_get(model, "_conformal_k_reg"), who, "_conformal_k_reg", context, True)
    var seed = UInt64(Int(py=family_raw_get(model, "_conformal_seed")))
    var est = fitted_estimator(model, who)
    var proba = conf_mat(est_call(est, "predict_proba", Python.tuple(args[1]), PythonObject(None), context),
                         who, "the estimator's probabilities", context)
    var y_pred = est_call(est, "predict", Python.tuple(args[1]), PythonObject(None), context)
    var n = proba.n
    var k_classes = proba.cols
    var n_levels = levels.n
    var cal = ClassCalibration()
    cal.q = List[Float64](length=n_levels, fill=0.0)
    cal.k_reg = List[Int](length=n_levels, fill=0)
    for l in range(n_levels):  # small-loop(confidence levels)
        cal.q[l] = q.ptr()[l]
        cal.k_reg[l] = Int(ks.ptr()[l])
    var out = List[UInt8](length=n * k_classes * n_levels, fill=0)
    var op = U8P(unsafe_from_address=Int(out.unsafe_ptr()))
    var pp = proba.ptr()
    with GILReleased(Python()):
        class_sets(pp, n, k_classes, kind, last, lam, seed, cal, op)
    _ = proba^
    _ = q^
    _ = ks^
    return Python.tuple(y_pred, conf_u8_out(out, conf_shape3(n, k_classes, n_levels), context))


def scc_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalClassifier.predict(X): the fitted estimator's prediction."""
    var who = String("SplitConformalClassifier.predict")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    return est_call(fitted_estimator(model, who), "predict", Python.tuple(args[1]), PythonObject(None), context)
