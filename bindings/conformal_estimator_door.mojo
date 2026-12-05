# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the conformal estimator wrappers (lane nf-conformal, 2026-12-01): SplitConformalRegressor,
SplitConformalClassifier, CrossConformalRegressor and ConformalizedQuantileRegressor (MAPIE's names and methods),
reached from the family's entry for their operation words.

THE WRAPPED ESTIMATOR IS CALLED NATIVELY. A mojolearn estimator is cloned, fitted and asked for predictions through
the model-selection owner's compiled entry and its connected plan table (`family_msel_estimator_clone`,
`family_msel_estimator_call`; the same ABI the prep owners and cross-validation use,
bindings/prep_native_estimator_door.mojo): the estimator's Python `fit`, `predict` or `__init__` is never called.
The entry and the plan table are connected into the family's context once, when the wrapper module is imported
(python/mojolearn/_conformal_estimators.py), with the default estimators MAPIE uses (a prototype of each, cloned
natively, never fitted itself). An estimator without a connected plan (a user class, a scikit-learn estimator) is
refused by the plan table in its own words.

UNPACK: the wrapper's fields (object.__getattribute__), the call's arrays, the wrapper's `device` admitted to a column
(bindings/conformal_column_door.mojo `conf_image`). RUN: the conformal step (the folds, scores, sorts, ranks, bounds,
sets and the fold aggregate) is one request (conformal/request.mojo) on that column: the host cores or the GPU
binding `_mojolearn_x_conformal`, the same bodies; the estimator's own fit and predict run where its own `device`
says. What stays on the host by design: the label lookup of y against the estimator's classes_ (admission), and the
row bookkeeping that feeds the fold models' fits (the fold buckets, each fold's training rows, the gathers and the
scatter of their predictions): integer index plumbing around the member estimators, no conformal arithmetic.
PACK: fitted attributes on the wrapper; (y_pred, intervals) or (y_pred, sets). No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_type, py_get, py_setattr, py_setitem
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_raw_attr_pack import family_raw_get, family_raw_get_or
from bindings.prep_native_estimator_door import prep_entry_call
from bindings.label_admission_native_pack import classifier_label_list
from bindings.conformal_unpack import (
    ConfVec, conf_none, conf_vec, conf_mat, conf_same, conf_levels, conf_level_one, conf_float, conf_int, conf_flag,
    conf_choice,
    conf_seed, conf_device, conf_codes, conf_f64_out, conf_u8_out, conf_i32_out, conf_shape3,
)
from bindings.conformal_array_door import (
    regression_score_names, class_score_names, last_label_code, class_args, cross_method_names,
)
from core.d64_words import dw
from conformal.common import F64P, U8P, I32P, codes_from_labels, take_rows
from conformal.cross import (
    FoldRows, group_by_fold, complement_rows, fold_rows, fold_words, scatter_words, copy_words, METHOD_BASE,
)
from conformal.cqr import cqr_quantile_levels
from conformal.door_run import conf_levels_changed, conf_classes_ascending
from conformal.classify import CLASS_LAC, CLASS_RAPS, LAST_TRUE, LAST_RANDOMIZED
from conformal.request import (
    ConfReq, CR_SPLIT, CR_SORTED_IV, CR_CLASS, CR_CLASS_SETS, CR_FOLDS, CR_CROSS_IV, CR_AGGREGATE, CR_CQR, CR_CQR_IV,
)
from bindings.conformal_column_door import conf_image, conf_run
from bindings.py_scalars import builtin_types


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
    var b = builtin_types()
    if py_type(value) is not b[].t_dict:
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


def same_levels(model: PythonObject, levels: ConfVec, who: String, step: String, context: PythonObject) raises:
    """The confidence levels at predict must be the ones conformalize used (their ranks are kept); `step` names the
    method that keeps them."""
    var held = family_raw_get_or(model, "_conformal_levels", PythonObject(None))
    if held is None:
        raise Error("ValueError: " + who + ": call " + step + " first")
    var kept = conf_vec(held, who, "_conformal_levels", context, True)
    # RUN: conformal/door_run.mojo `conf_levels_changed` (this comparison, moved there unchanged, lane L9m wave 6)
    var changed = conf_levels_changed(kept.ptr(), kept.n, levels.ptr(), levels.n)
    _ = kept^
    if changed:
        raise Error("ValueError: " + who + ": confidence_level changed after " + step + "; call " + step + " again")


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
    var image = conf_image(family_raw_get(model, "device"), who, context)
    _ = scr_score_kind(model, who)
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    var est = conformalize_estimator(model, "conformal_default_regressor", who, context)
    var y = conf_vec(args[2], who, "y_conformalize", context)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var yhat = predict_vec(est, args[1], keywords_of(args[3], who, "predict_params"), who, context)
    conf_same(yhat, y.n, who, "the estimator's predictions", "y_conformalize")
    var m = y.n
    var scores = List[Float64](length=m, fill=0.0)
    var sorted = List[Float64](length=m, fill=0.0)
    var req = ConfReq(CR_SPLIT)
    req.in0 = y.address
    req.in1 = yhat.address
    req.m = m
    req.out1 = Int(scores.unsafe_ptr())
    req.out2 = Int(sorted.unsafe_ptr())
    conf_run(image, req)
    _ = y^
    _ = yhat^
    py_setattr(model, "conformity_scores_", conf_f64_out(scores, Python.tuple(m), context))
    py_setattr(model, "_conformal_sorted", conf_f64_out(sorted, Python.tuple(m), context))
    py_setattr(model, "_conformal_levels", levels.array)
    return model


def scr_predict_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalRegressor.predict_interval(X, minimize_interval_width, allow_infinite_bounds): args = (model, X,
    minimize_interval_width, allow_infinite_bounds). Returns (y_pred, y_pred_intervals (n, 2, L))."""
    var who = String("SplitConformalRegressor.predict_interval")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    # The absolute score's interval is symmetric about the prediction and already the narrowest at its level, so
    # minimize_interval_width has nothing to choose; it is admitted as a flag and documented as such.
    _ = conf_flag(args[2], who, "minimize_interval_width")
    var clip = not conf_flag(args[3], who, "allow_infinite_bounds")
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    same_levels(model, levels, who, "conformalize", context)
    var sorted = conf_vec(family_raw_get(model, "_conformal_sorted"), who, "_conformal_sorted", context)
    var est = fitted_estimator(model, who)
    var pred_obj = est_call(est, "predict", Python.tuple(args[1]), PythonObject(None), context)
    var yhat = conf_vec(pred_obj, who, "the estimator's predictions", context)
    var n = yhat.n
    var n_levels = levels.n
    var out = List[Float64](length=n * 2 * n_levels, fill=0.0)
    var req = ConfReq(CR_SORTED_IV)
    req.in0 = sorted.address
    req.in3 = yhat.address
    req.levels = levels.address
    req.m = sorted.n
    req.n = n
    req.nl = n_levels
    req.clip = 1 if clip else 0
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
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
    # a classifier's classes_ is a ClassLabels (bindings/mojolearn/_labels.py: a slots-only list subclass), which the
    # sequence admission refuses as an unknown container ("inputs must contain numeric scalars"); it is read as the
    # plain list its items are, copied once by list's own copy (lane verify-fix, 2026-12-04: every
    # SplitConformalClassifier.conformalize refused; lane fn-conformal-split-estimators, test_conformal_estimators)
    var classes = conf_vec(classifier_label_list(family_raw_get(est, "classes_"), context), who,
                           "the estimator's classes_", context)
    var cp = classes.ptr()
    var k_classes = classes.n
    # RUN: conformal/door_run.mojo `conf_classes_ascending` (this check, moved there unchanged, lane L9m wave 6)
    if not conf_classes_ascending(cp, k_classes):
        raise Error("ValueError: " + who + ": the estimator's classes_ must be ascending and distinct")
    var codes = List[Float64](length=y.n, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(codes.unsafe_ptr()))
    var yp = y.ptr()
    var n = y.n
    var bad = -1
    try:
        with GILReleased(Python()):
            bad = codes_from_labels(yp, n, cp, k_classes, dp)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = classes
        raise released_error^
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
    var image = conf_image(family_raw_get(model, "device"), who, context)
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
    var n_levels = levels.n
    var passes = n_levels if (kind == CLASS_RAPS and opts.k_reg < 0) else 1
    var scores = List[Float64](length=passes * m, fill=0.0)
    var q_fixed = List[Float64](length=n_levels, fill=0.0)
    var q_drawn = List[Float64](length=n_levels, fill=0.0)
    var ks = List[Float64](length=n_levels, fill=0.0)
    var req = ConfReq(CR_CLASS)
    req.in0 = proba.address
    req.in1 = Int(codes.unsafe_ptr())
    req.levels = levels.address
    req.m = m
    req.nl = n_levels
    req.k = k_classes
    req.kind = kind
    req.last = LAST_TRUE
    req.kreg = opts.k_reg
    req.w0 = dw(opts.lam)
    req.seed = seed
    req.out1 = Int(q_fixed.unsafe_ptr())
    req.out2 = Int(ks.unsafe_ptr())
    req.out3 = Int(scores.unsafe_ptr())
    conf_run(image, req)
    if kind != CLASS_LAC:
        # the randomized last-label rule's quantiles: the same request with the drawn scores (kept: q only)
        req.last = LAST_RANDOMIZED
        req.out1 = Int(q_drawn.unsafe_ptr())
        req.out2 = 0
        req.out3 = 0
        conf_run(image, req)
    _ = proba^
    _ = y^
    _ = len(codes)
    var scores_shape = Python.tuple(m) if passes == 1 else Python.tuple(passes, m)
    py_setattr(model, "conformity_scores_", conf_f64_out(scores, scores_shape, context))
    py_setattr(model, "_conformal_q", conf_f64_out(q_fixed, Python.tuple(n_levels), context))
    py_setattr(model, "_conformal_q_randomized",
               conf_f64_out(q_drawn if kind != CLASS_LAC else q_fixed, Python.tuple(n_levels), context))
    py_setattr(model, "_conformal_k_reg", conf_f64_out(ks, Python.tuple(n_levels), context))
    py_setattr(model, "_conformal_seed", PythonObject(Int(seed)))
    py_setattr(model, "_conformal_levels", levels.array)
    return model


def scc_predict_set(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """SplitConformalClassifier.predict_set(X, conformity_score_params): args = (model, X, conformity_score_params).
    Returns (y_pred, y_pred_set (n, K, L) of 0 / 1)."""
    var who = String("SplitConformalClassifier.predict_set")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    same_levels(model, levels, who, "conformalize", context)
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
    var out = List[UInt8](length=n * k_classes * n_levels, fill=0)
    var req = ConfReq(CR_CLASS_SETS)
    req.in0 = q.address
    req.in1 = ks.address
    req.in3 = proba.address
    req.n = n
    req.k = k_classes
    req.nl = n_levels
    req.kind = kind
    req.last = last
    req.w0 = dw(lam)
    req.seed = seed
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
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


# ---------------------------------------------------------------- CrossConformalRegressor


def aggregate_code(value: PythonObject, who: String) raises -> Int:
    """`aggregate_predictions`: "mean" or "median" over the fold models, or None (the model fitted on every row)."""
    if value is None:
        return -1
    var names: List[String] = ["mean", "median"]
    return conf_choice(value, who, "aggregate_predictions", names)


def ccr_n_splits(model: PythonObject, n: Int, who: String) raises -> Int:
    """`cv`: an int >= 2 (shuffled folds of the counter-based stream) or -1 (leave-one-out: jackknife+)."""
    var cv = family_raw_get(model, "cv")
    var b = native_loaded_module("builtins")
    if py_type(cv) is b.bool or not Bool(py=py_call(b.isinstance, cv, b.int)):
        raise Error("TypeError: " + who + ": cv must be an int (>= 2, or -1 for leave-one-out); for another"
                    + " splitter, fit the fold models yourself and use mojolearn.conformal.cross_conformal_interval")
    var k = Int(py=cv)
    if k == -1:
        return n
    if k < 2 or k > n:
        raise Error("ValueError: " + who + ": cv must be -1 or between 2 and the number of rows (" + String(n)
                    + "), got " + String(k))
    return k


def taken_rows(src: ConfVec, rows: List[Int], context: PythonObject) raises -> PythonObject:
    """The rows `rows` of an admitted matrix (or vector) as a new C-order float64 Array, gathered across the
    cores."""
    var cols = src.cols
    var words = List[Float64](length=len(rows) * cols, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(words.unsafe_ptr()))
    var sp = src.ptr()
    with GILReleased(Python()):
        take_rows(sp, cols, rows, dp)
    if src.cols == 1 and not src.matrix:
        return conf_f64_out(words, Python.tuple(len(rows)), context)
    return conf_f64_out(words, Python.tuple(len(rows), cols), context)


def ccr_fit_conformalize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CrossConformalRegressor.fit_conformalize(X, y, groups, fit_params, predict_params): args = (model, X, y,
    groups, fit_params, predict_params). One native clone per fold fitted on the other folds' rows (each fit runs
    across the cores inside the estimator), its predictions of its own fold's rows, then one clone fitted on every
    row (`estimator_`, MAPIE's single estimator)."""
    var who = String("CrossConformalRegressor.fit_conformalize")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    if args[3] is not None:
        raise Error("ValueError: " + who + ": groups is not supported (the folds are shuffled K-fold or"
                    + " leave-one-out); for group folds, fit the fold models yourself and use"
                    + " mojolearn.conformal.cross_conformal_interval")
    _ = scr_score_kind(model, who)
    _ = conf_choice(family_raw_get(model, "method"), who, "method", cross_method_names())
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    var fit_kw = keywords_of(args[4], who, "fit_params")
    var predict_kw = keywords_of(args[5], who, "predict_params")
    var x = conf_mat(args[1], who, "X", context)
    var y = conf_vec(args[2], who, "y", context)
    conf_same(y, x.n, who, "y", "X")
    var n = x.n
    var k = ccr_n_splits(model, n, who)
    var seed = conf_seed(family_raw_get(model, "random_state"), who) if k != n else UInt64(0)
    var folds = List[Int32](length=n, fill=0)
    var fold_f64 = List[Float64](length=n, fill=0.0)
    var ip = I32P(unsafe_from_address=Int(folds.unsafe_ptr()))
    var wp = F64P(unsafe_from_address=Int(fold_f64.unsafe_ptr()))
    var table = FoldRows()
    var fold_req = ConfReq(CR_FOLDS)
    fold_req.n = n
    fold_req.k = k
    fold_req.seed = seed
    fold_req.out0 = Int(folds.unsafe_ptr())
    conf_run(image, fold_req)
    # the row bookkeeping of the fold models' fits (integer index plumbing around the member estimators)
    try:
        with GILReleased(Python()):
            fold_words(ip, n, wp)
            table = group_by_fold(wp, n, k)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = predict_kw
        _ = x
        _ = y
        _ = model
        _ = image
        _ = levels
        _ = fit_kw
        raise released_error^
    var est = wrapper_estimator(model, "conformal_default_regressor", context)
    var b = builtin_types()
    var fitted = py_call(b[].t_list)
    var oof = List[Float64](length=n, fill=0.0)
    var op = F64P(unsafe_from_address=Int(oof.unsafe_ptr()))
    for f in range(k):  # driver-loop: over the folds (each fold model's fit runs across the cores inside it)
        var test = fold_rows(table, f)
        var train = complement_rows(wp, n, f, len(test))
        var clone = est_clone(est, context)
        _ = est_call(clone, "fit", Python.tuple(taken_rows(x, train, context), taken_rows(y, train, context)),
                     fit_kw, context)
        _ = py_call(fitted.append, clone)
        var pred = predict_vec(clone, taken_rows(x, test, context), predict_kw, who, context)
        conf_same(pred, len(test), who, "the estimator's predictions", "the fold's rows")
        var pp = pred.ptr()
        try:
            with GILReleased(Python()):
                scatter_words(pp, test, op)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fitted
            _ = x
            _ = y
            _ = pred
            _ = model
            _ = image
            _ = levels
            _ = est
            _ = fit_kw
            raise released_error^
        _ = pred^
    var single = est_clone(est, context)
    _ = est_call(single, "fit", Python.tuple(args[1], args[2]), fit_kw, context)
    var resid = List[Float64](length=n, fill=0.0)
    var sorted = List[Float64](length=n, fill=0.0)
    var req = ConfReq(CR_SPLIT)
    req.in0 = y.address
    req.in1 = Int(oof.unsafe_ptr())
    req.m = n
    req.out1 = Int(resid.unsafe_ptr())
    req.out2 = Int(sorted.unsafe_ptr())
    conf_run(image, req)
    _ = len(oof)  # the request reads oof through the run above
    _ = x^
    _ = y^
    _ = len(fold_f64)
    py_setattr(model, "estimators_", fitted)
    py_setattr(model, "estimator_", single)
    py_setattr(model, "folds_", conf_i32_out(folds, Python.tuple(n), context))
    py_setattr(model, "conformity_scores_", conf_f64_out(resid, Python.tuple(n), context))
    py_setattr(model, "_conformal_sorted", conf_f64_out(sorted, Python.tuple(n), context))
    py_setattr(model, "_conformal_levels", levels.array)
    return model


struct FoldPredictions(Movable):
    """The fold models' predictions of the test rows, fold-major (mu[f * n_test + j])."""
    var mu: List[Float64]
    var n_test: Int
    var n_folds: Int

    def __init__(out self):
        self.mu = List[Float64]()
        self.n_test = 0
        self.n_folds = 0


def fold_predictions(model: PythonObject, x: PythonObject, who: String, context: PythonObject) raises -> FoldPredictions:
    var fitted = family_raw_get_or(model, "estimators_", PythonObject(None))
    if fitted is None:
        raise Error("ValueError: " + who + ": call fit_conformalize first")
    var out = FoldPredictions()
    out.n_folds = len(fitted)
    for f in range(out.n_folds):  # driver-loop: over the fold models (each predict runs across the cores inside it)
        var pred = predict_vec(fitted[f], x, PythonObject(None), who, context)
        if f == 0:
            out.n_test = pred.n
            out.mu = List[Float64](length=out.n_folds * pred.n, fill=0.0)
        conf_same(pred, out.n_test, who, "a fold model's predictions", "the first fold model's")
        var pp = pred.ptr()
        var dst = F64P(unsafe_from_address=Int(out.mu.unsafe_ptr())) + f * out.n_test
        var count = pred.n
        try:
            with GILReleased(Python()):
                copy_words(pp, count, dst)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = pred
            raise released_error^
        _ = pred^
    return out^


def ccr_point(model: PythonObject, x: PythonObject, how: Int, preds: FoldPredictions, image: PythonObject, who: String,
              context: PythonObject) raises -> PythonObject:
    """The point prediction: the fold models' mean or median, or (None) the single estimator's prediction."""
    if how < 0:
        return est_call(fitted_estimator(model, who), "predict", Python.tuple(x), PythonObject(None), context)
    var out = List[Float64](length=preds.n_test, fill=0.0)
    var req = ConfReq(CR_AGGREGATE)
    req.in3 = Int(preds.mu.unsafe_ptr())
    req.m = preds.n_test
    req.k = preds.n_folds
    req.kind = how
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = len(preds.mu)
    return conf_f64_out(out, Python.tuple(preds.n_test), context)


def ccr_predict_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CrossConformalRegressor.predict_interval(X, aggregate_predictions, minimize_interval_width,
    allow_infinite_bounds): args = (model, X, aggregate_predictions, minimize_interval_width, allow_infinite_bounds).
    Returns (y_pred, y_pred_intervals (n, 2, L))."""
    var who = String("CrossConformalRegressor.predict_interval")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    var how = aggregate_code(args[2], who)
    _ = conf_flag(args[3], who, "minimize_interval_width")
    var clip = not conf_flag(args[4], who, "allow_infinite_bounds")
    var method = conf_choice(family_raw_get(model, "method"), who, "method", cross_method_names())
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    same_levels(model, levels, who, "fit_conformalize", context)
    var resid = conf_vec(family_raw_get(model, "conformity_scores_"), who, "conformity_scores_", context)
    var sorted = conf_vec(family_raw_get(model, "_conformal_sorted"), who, "_conformal_sorted", context)
    var folds = conf_vec(family_raw_get(model, "folds_"), who, "folds_", context)
    var preds = fold_predictions(model, args[1], who, context)
    var point = ccr_point(model, args[1], how, preds, image, who, context)
    var yhat = conf_none()
    if method == METHOD_BASE:
        yhat = conf_vec(est_call(fitted_estimator(model, who), "predict", Python.tuple(args[1]), PythonObject(None),
                                 context), who, "the estimator's predictions", context)
    var n_test = preds.n_test
    var n_levels = levels.n
    var out = List[Float64](length=n_test * 2 * n_levels, fill=0.0)
    var req = ConfReq(CR_CROSS_IV)
    req.in0 = resid.address
    req.in5 = sorted.address
    req.in2 = folds.address
    req.in3 = Int(preds.mu.unsafe_ptr())
    req.in4 = yhat.address
    req.levels = levels.address
    req.n = resid.n
    req.k = preds.n_folds
    req.m = n_test
    req.nl = n_levels
    req.kind = method
    req.clip = 1 if clip else 0
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = resid^
    _ = sorted^
    _ = folds^
    _ = yhat^
    _ = levels^
    _ = len(preds.mu)
    return Python.tuple(point, conf_f64_out(out, conf_shape3(n_test, 2, n_levels), context))


def ccr_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """CrossConformalRegressor.predict(X, aggregate_predictions): args = (model, X, aggregate_predictions)."""
    var who = String("CrossConformalRegressor.predict")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    var how = aggregate_code(args[2], who)
    if how < 0:
        return est_call(fitted_estimator(model, who), "predict", Python.tuple(args[1]), PythonObject(None), context)
    var preds = fold_predictions(model, args[1], who, context)
    return ccr_point(model, args[1], how, preds, image, who, context)


# ---------------------------------------------------------------- ConformalizedQuantileRegressor


def quantile_parameter(est: PythonObject, who: String) raises -> String:
    """The constructor parameter that sets a quantile model's level (MAPIE's table, for the classes the package
    has): QuantileRegressor's `quantile`."""
    var name = String(py_type(est).__name__)
    if name == "QuantileRegressor":
        return String("quantile")
    raise Error("TypeError: " + who + ": with prefit=False the estimator must be a quantile regressor whose level"
                + " the wrapper can set (mojolearn.QuantileRegressor), got " + name + "; or pass a list of three"
                + " estimators [lower, upper, median]")


def three_estimators(value: PythonObject, who: String) raises -> PythonObject:
    """A list or tuple of exactly three estimators [lower, upper, median], else None."""
    var b = builtin_types()
    if py_type(value) is not b[].t_list and py_type(value) is not b[].t_tuple:
        return PythonObject(None)
    if len(value) != 3:
        raise Error("ValueError: " + who + ": a list of estimators must hold three: [lower, upper, median]")
    return py_call(b[].t_list, value)


def cqr_fit(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ConformalizedQuantileRegressor.fit(X_train, y_train, fit_params): args = (model, X_train, y_train,
    fit_params). Three native clones, at the levels (1 - c) / 2, (1 + c) / 2 and 0.5 (MAPIE's order: lower, upper,
    median), each fitted on the training rows."""
    var who = String("ConformalizedQuantileRegressor.fit")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    if conf_flag(family_raw_get(model, "prefit"), who, "prefit"):
        raise Error("ValueError: " + who + ": the estimators are prefit (prefit=True); call conformalize directly, or"
                    + " construct the wrapper with prefit=False to fit here")
    var c = conf_level_one(family_raw_get(model, "confidence_level"), who, context)
    var fit_kw = keywords_of(args[3], who, "fit_params")
    var given = family_raw_get(model, "estimator")
    var b = builtin_types()
    var fitted = py_call(b[].t_list)
    var listed = three_estimators(given, who)
    if listed is not None:
        for j in range(3):  # driver-loop: over the three quantile models (each fit runs across the cores inside it)
            var clone = est_clone(listed[j], context)
            _ = est_call(clone, "fit", Python.tuple(args[1], args[2]), fit_kw, context)
            _ = py_call(fitted.append, clone)
    else:
        var est = wrapper_estimator(model, "conformal_default_quantile", context)
        var parameter = quantile_parameter(est, who)
        var levels = cqr_quantile_levels(c)
        for j in range(3):  # driver-loop: over the three quantile models (each fit runs across the cores inside it)
            var clone = est_clone(est, context)
            var params = Python.dict()
            var level = levels[0] if j == 0 else (levels[1] if j == 1 else 0.5)
            py_setitem(params, PythonObject(parameter), PythonObject(level))
            est_set_params(clone, params, context)
            _ = est_call(clone, "fit", Python.tuple(args[1], args[2]), fit_kw, context)
            _ = py_call(fitted.append, clone)
    py_setattr(model, "estimators_", fitted)
    return model


def cqr_models(model: PythonObject, who: String) raises -> PythonObject:
    var fitted = family_raw_get_or(model, "estimators_", PythonObject(None))
    if fitted is None:
        raise Error("ValueError: " + who + ": the quantile models are not fitted; call fit first (prefit=False), or"
                    + " pass three fitted estimators [lower, upper, median] with prefit=True")
    return fitted


def cqr_conformalize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ConformalizedQuantileRegressor.conformalize(X_conformalize, y_conformalize, predict_params): args = (model, X,
    y, predict_params). Keeps the two tails' scores and the three ascending copies."""
    var who = String("ConformalizedQuantileRegressor.conformalize")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    _ = conf_level_one(family_raw_get(model, "confidence_level"), who, context)
    if conf_flag(family_raw_get(model, "prefit"), who, "prefit"):
        var listed = three_estimators(family_raw_get(model, "estimator"), who)
        if listed is None:
            raise Error("ValueError: " + who + ": prefit=True needs a list of three fitted estimators [lower, upper,"
                        + " median]")
        py_setattr(model, "estimators_", listed)
    var fitted = cqr_models(model, who)
    var predict_kw = keywords_of(args[3], who, "predict_params")
    var y = conf_vec(args[2], who, "y_conformalize", context)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var lo = predict_vec(fitted[0], args[1], predict_kw, who, context)
    var hi = predict_vec(fitted[1], args[1], predict_kw, who, context)
    conf_same(lo, y.n, who, "the lower model's predictions", "y_conformalize")
    conf_same(hi, y.n, who, "the upper model's predictions", "y_conformalize")
    var m = y.n
    var scores = List[Float64](length=2 * m, fill=0.0)
    var s_low = List[Float64](length=m, fill=0.0)
    var s_high = List[Float64](length=m, fill=0.0)
    var s_sym = List[Float64](length=m, fill=0.0)
    var req = ConfReq(CR_CQR)
    req.in0 = y.address
    req.in1 = lo.address
    req.in2 = hi.address
    req.m = m
    req.out1 = Int(scores.unsafe_ptr())
    req.out2 = Int(s_low.unsafe_ptr())
    req.out3 = Int(s_high.unsafe_ptr())
    req.out4 = Int(s_sym.unsafe_ptr())
    conf_run(image, req)
    _ = y^
    _ = lo^
    _ = hi^
    py_setattr(model, "conformity_scores_", conf_f64_out(scores, Python.tuple(m, 2), context))
    py_setattr(model, "_conformal_sorted_low", conf_f64_out(s_low, Python.tuple(m), context))
    py_setattr(model, "_conformal_sorted_high", conf_f64_out(s_high, Python.tuple(m), context))
    py_setattr(model, "_conformal_sorted", conf_f64_out(s_sym, Python.tuple(m), context))
    py_setattr(model, "_conformal_levels", levels.array)
    return model


def cqr_predict_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ConformalizedQuantileRegressor.predict_interval(X, minimize_interval_width, allow_infinite_bounds,
    symmetric_correction): args = (model, X, minimize_interval_width, allow_infinite_bounds, symmetric_correction).
    Returns (y_pred: the median model's prediction, y_pred_intervals (n, 2, 1))."""
    var who = String("ConformalizedQuantileRegressor.predict_interval")
    var model = args[0]
    var image = conf_image(family_raw_get(model, "device"), who, context)
    _ = conf_flag(args[2], who, "minimize_interval_width")
    var clip = not conf_flag(args[3], who, "allow_infinite_bounds")
    var symmetric = conf_flag(args[4], who, "symmetric_correction")
    var levels = conf_levels(family_raw_get(model, "confidence_level"), who, context)
    same_levels(model, levels, who, "conformalize", context)
    var c = levels.ptr()[0]
    var fitted = cqr_models(model, who)
    var s_low = conf_vec(family_raw_get(model, "_conformal_sorted_low"), who, "_conformal_sorted_low", context)
    var s_high = conf_vec(family_raw_get(model, "_conformal_sorted_high"), who, "_conformal_sorted_high", context)
    var s_sym = conf_vec(family_raw_get(model, "_conformal_sorted"), who, "_conformal_sorted", context)
    var lo = predict_vec(fitted[0], args[1], PythonObject(None), who, context)
    var hi = predict_vec(fitted[1], args[1], PythonObject(None), who, context)
    conf_same(hi, lo.n, who, "the upper model's predictions", "the lower model's")
    var y_pred = est_call(fitted[2], "predict", Python.tuple(args[1]), PythonObject(None), context)
    var n = lo.n
    var out = List[Float64](length=2 * n, fill=0.0)
    var req = ConfReq(CR_CQR_IV)
    req.in0 = s_low.address
    req.in1 = s_high.address
    req.in2 = s_sym.address
    req.in3 = lo.address
    req.in4 = hi.address
    req.m = s_sym.n
    req.n = n
    req.w0 = dw(c)
    req.flag = 1 if symmetric else 0
    req.clip = 1 if clip else 0
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = lo^
    _ = hi^
    _ = s_low^
    _ = s_high^
    _ = s_sym^
    _ = levels^
    return Python.tuple(y_pred, conf_f64_out(out, conf_shape3(n, 2, 1), context))


def cqr_predict(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ConformalizedQuantileRegressor.predict(X): the median model's prediction."""
    var who = String("ConformalizedQuantileRegressor.predict")
    var model = args[0]
    conf_device(family_raw_get(model, "device"), who, context)
    return est_call(cqr_models(model, who)[2], "predict", Python.tuple(args[1]), PythonObject(None), context)
