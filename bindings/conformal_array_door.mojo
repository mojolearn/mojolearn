# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the conformal family's array-level functions (lane nf-conformal, 2026-12-01), reached from the
family's entry (bindings/conformal_family_door.mojo `x_conformal_c`). Each takes predictions and targets as arrays,
so it works with the output of any estimator.

UNPACK: every numeric input as float64 words (`conf_vec` / `conf_mat`: one parallel cast unless already C-order
float64), refused when not finite or of the wrong length; option words by name. RUN: conformal/ on the host cores
with the GIL released. PACK: float64, uint8 or int32 Arrays. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.conformal_unpack import (
    ConfVec, ConfBlock, conf_none, conf_vec, conf_mat, conf_same, conf_levels, conf_level_one, conf_float, conf_int,
    conf_flag,
    conf_choice, conf_seed, conf_device, conf_codes, conf_positive, conf_f64_out, conf_u8_out, conf_i32_out,
    conf_shape3, conf_block,
)
from conformal.common import F64P, U8P, I32P, CONFORMAL_MAX_ROWS, assign_folds, first_bad_code, sorted_words
from conformal.split import (
    SplitCalibration, split_calibrate, split_intervals, split_scores, level_quantiles, level_ranks,
)
from conformal.cross import cross_run, METHOD_PLUS, METHOD_MINMAX, METHOD_BASE
from conformal.cqr import CqrCalibration, cqr_calibrate, cqr_intervals
from conformal.aci import aci_run
from conformal.classify import (
    ClassCalibration, class_calibrate, class_sets, CLASS_LAC, CLASS_APS, CLASS_RAPS, LAST_FALSE, LAST_TRUE,
    LAST_RANDOMIZED,
)
from conformal.metrics import regression_coverage, regression_width, class_coverage, class_width


def regression_score_names() -> List[String]:
    var names: List[String] = ["absolute", "residual_normalized"]
    return names^


def class_score_names() -> List[String]:
    var names: List[String] = ["lac", "aps", "raps"]
    return names^


def last_label_code(value: PythonObject, who: String) raises -> Int:
    """`include_last_label`: True, False or "randomized" (MAPIE's three)."""
    if py_is_bool(value):
        return LAST_TRUE if value is PythonObject(True) else LAST_FALSE
    var options: List[String] = ["randomized"]
    _ = conf_choice(value, who, "include_last_label", options)
    return LAST_RANDOMIZED


def py_is_bool(value: PythonObject) raises -> Bool:
    return value is PythonObject(True) or value is PythonObject(False)


# ---------------------------------------------------------------- split conformal regression


def conformal_split_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """split_conformal_interval(y_pred, y_conformalize, y_pred_conformalize, confidence_level, conformity_score,
    sigma, sigma_conformalize, allow_infinite_bounds, device)."""
    # UNPACK
    var who = String("split_conformal_interval")
    conf_device(args[8], who, context)
    var yhat = conf_vec(args[0], who, "y_pred", context)
    var y = conf_vec(args[1], who, "y_conformalize", context)
    var yhat_c = conf_vec(args[2], who, "y_pred_conformalize", context)
    conf_same(yhat_c, y.n, who, "y_pred_conformalize", "y_conformalize")
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    var levels = conf_levels(args[3], who, context)
    var kind = conf_choice(args[4], who, "conformity_score", regression_score_names())
    var normalized = kind == 1
    var sigma = conf_none()
    var sigma_c = conf_none()
    if normalized:
        if args[5] is None or args[6] is None:
            raise Error("ValueError: " + who + ": conformity_score='residual_normalized' needs sigma and"
                        + " sigma_conformalize (a positive scale per row)")
        sigma = conf_vec(args[5], who, "sigma", context)
        sigma_c = conf_vec(args[6], who, "sigma_conformalize", context)
        conf_same(sigma, yhat.n, who, "sigma", "y_pred")
        conf_same(sigma_c, y.n, who, "sigma_conformalize", "y_conformalize")
        conf_positive(sigma, who, "sigma")
        conf_positive(sigma_c, who, "sigma_conformalize")
    elif args[5] is not None or args[6] is not None:
        raise Error("ValueError: " + who + ": sigma is read only with conformity_score='residual_normalized'")
    var clip = not conf_flag(args[7], who, "allow_infinite_bounds")
    var n = yhat.n
    var m = y.n
    var n_levels = levels.n
    var dummy = List[Float64](length=1, fill=1.0)
    var dp = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    var yp = y.ptr()
    var ycp = yhat_c.ptr()
    var yhp = yhat.ptr()
    var lp = levels.ptr()
    var out = List[Float64](length=n * 2 * n_levels, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    # RUN: one call per sigma choice, never a pointer ternary (AGENTS.md part 6 trap)
    with GILReleased(Python()):
        if normalized:
            var cal = split_calibrate(yp, ycp, sigma_c.ptr(), m, normalized, lp, n_levels)
            var q = level_quantiles(F64P(unsafe_from_address=Int(cal.sorted.unsafe_ptr())), len(cal.sorted),
                                    cal.ranks, clip)
            split_intervals(yhp, sigma.ptr(), n, normalized, q, op)
            _ = len(cal.sorted)
        else:
            var cal = split_calibrate(yp, ycp, dp, m, normalized, lp, n_levels)
            var q = level_quantiles(F64P(unsafe_from_address=Int(cal.sorted.unsafe_ptr())), len(cal.sorted),
                                    cal.ranks, clip)
            split_intervals(yhp, dp, n, normalized, q, op)
            _ = len(cal.sorted)
    _ = yhat^  # the admitted inputs stay alive through the run above
    _ = y^
    _ = yhat_c^
    _ = sigma^
    _ = sigma_c^
    _ = levels^
    _ = len(dummy)
    # PACK
    return conf_f64_out(out, conf_shape3(n, 2, n_levels), context)


# ---------------------------------------------------------------- split conformal classification


struct ClassArgs(Movable):
    """The admitted option words of a classification call."""
    var kind: Int
    var last: Int
    var k_reg: Int
    var lam: Float64
    var seed: UInt64

    def __init__(out self, kind: Int, last: Int, k_reg: Int, lam: Float64, seed: UInt64):
        self.kind = kind
        self.last = last
        self.k_reg = k_reg
        self.lam = lam
        self.seed = seed


def class_args(score: PythonObject, last: PythonObject, k_reg: PythonObject, lam: PythonObject,
               random_state: PythonObject, k_classes: Int, who: String) raises -> ClassArgs:
    """conformity_score, include_last_label, k_reg, lambda_reg and random_state, admitted once."""
    var kind = conf_choice(score, who, "conformity_score", class_score_names())
    var last_code = last_label_code(last, who)
    var k = -1
    if k_reg is not None:
        k = conf_int(k_reg, who, "k_reg")
        if k < 0:
            raise Error("ValueError: " + who + ": k_reg must be None or a non-negative int")
    var lam_value = conf_float(lam, who, "lambda_reg")
    if lam_value < 0.0:
        raise Error("ValueError: " + who + ": lambda_reg must be non-negative")
    var seed = UInt64(0)
    if kind != CLASS_LAC and last_code == LAST_RANDOMIZED:
        seed = conf_seed(random_state, who)
    return ClassArgs(kind, last_code, k, lam_value, seed)


def conformal_split_set(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """split_conformal_set(y_pred_proba, y_conformalize, y_pred_proba_conformalize, confidence_level,
    conformity_score, include_last_label, k_reg, lambda_reg, random_state, device)."""
    # UNPACK
    var who = String("split_conformal_set")
    conf_device(args[9], who, context)
    var proba = conf_mat(args[0], who, "y_pred_proba", context)
    var y = conf_vec(args[1], who, "y_conformalize", context)
    var proba_c = conf_mat(args[2], who, "y_pred_proba_conformalize", context)
    var k_classes = proba.cols
    if proba_c.cols != k_classes:
        raise Error("ValueError: " + who + ": y_pred_proba_conformalize has " + String(proba_c.cols)
                    + " columns for " + String(k_classes) + " in y_pred_proba")
    conf_same(proba_c, y.n, who, "y_pred_proba_conformalize", "y_conformalize")
    conf_codes(y, k_classes, who, "y_conformalize")
    var levels = conf_levels(args[3], who, context)
    var opts = class_args(args[4], args[5], args[6], args[7], args[8], k_classes, who)
    var n = proba.n
    var m = y.n
    var n_levels = levels.n
    var pp = proba.ptr()
    var pcp = proba_c.ptr()
    var yp = y.ptr()
    var lp = levels.ptr()
    var out = List[UInt8](length=n * k_classes * n_levels, fill=0)
    var op = U8P(unsafe_from_address=Int(out.unsafe_ptr()))
    var kind = opts.kind
    var last = opts.last
    var k_reg = opts.k_reg
    var lam = opts.lam
    var seed = opts.seed
    # RUN
    with GILReleased(Python()):
        var cal = class_calibrate(pcp, yp, m, k_classes, kind, k_reg, lam, last, seed, lp, n_levels)
        class_sets(pp, n, k_classes, kind, last, lam, seed, cal, op)
    _ = proba^
    _ = y^
    _ = proba_c^
    _ = levels^
    # PACK
    return conf_u8_out(out, conf_shape3(n, k_classes, n_levels), context)


# ---------------------------------------------------------------- metrics


def conformal_regression_coverage(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """regression_coverage_score(y_true, y_intervals): the coverage per level."""
    var who = String("regression_coverage_score")
    conf_device(args[2], who, context)
    var y = conf_vec(args[0], who, "y_true", context)
    var block = conf_block(args[1], who, "y_intervals", "<f8", context)
    conf_same(y, block.n, who, "y_true", "y_intervals")
    var yp = y.ptr()
    var bp = F64P(unsafe_from_address=block.address)
    var n = block.n
    var n_levels = block.levels
    var out = List[Float64]()
    with GILReleased(Python()):
        out = regression_coverage(yp, n, bp, n_levels)
    _ = y^
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


def conformal_regression_width(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """regression_mean_width_score(y_intervals): the mean width per level."""
    var who = String("regression_mean_width_score")
    conf_device(args[1], who, context)
    var block = conf_block(args[0], who, "y_intervals", "<f8", context)
    var bp = F64P(unsafe_from_address=block.address)
    var n = block.n
    var n_levels = block.levels
    var out = List[Float64]()
    with GILReleased(Python()):
        out = regression_width(bp, n, n_levels)
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


def conformal_class_coverage(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """classification_coverage_score(y_true, y_pred_set): the coverage per level; y_true holds class indices (the
    columns of the sets)."""
    var who = String("classification_coverage_score")
    conf_device(args[2], who, context)
    var y = conf_vec(args[0], who, "y_true", context)
    var block = conf_block(args[1], who, "y_pred_set", "<u1", context)
    conf_same(y, block.n, who, "y_true", "y_pred_set")
    conf_codes(y, block.mid, who, "y_true")
    var yp = y.ptr()
    var bp = U8P(unsafe_from_address=block.address)
    var n = block.n
    var k_classes = block.mid
    var n_levels = block.levels
    var out = List[Float64]()
    with GILReleased(Python()):
        out = class_coverage(yp, n, bp, k_classes, n_levels)
    _ = y^
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


def conformal_class_width(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """classification_mean_width_score(y_pred_set): the mean set size per level."""
    var who = String("classification_mean_width_score")
    conf_device(args[1], who, context)
    var block = conf_block(args[0], who, "y_pred_set", "<u1", context)
    var bp = U8P(unsafe_from_address=block.address)
    var n = block.n
    var k_classes = block.mid
    var n_levels = block.levels
    var out = List[Float64]()
    with GILReleased(Python()):
        out = class_width(bp, n, k_classes, n_levels)
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


# ---------------------------------------------------------------- folds and cross-conformal regression


def cross_method_names() -> List[String]:
    var names: List[String] = ["plus", "minmax", "base"]
    return names^


def conformal_folds(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """conformal_folds(n_samples, n_splits, random_state, device): every row's fold (hazard row 4)."""
    var who = String("conformal_folds")
    conf_device(args[3], who, context)
    var n = conf_int(args[0], who, "n_samples")
    if n < 1 or n >= CONFORMAL_MAX_ROWS:
        raise Error("ValueError: " + who + ": n_samples must be between 1 and 2**31 - 1")
    var k = conf_int(args[1], who, "n_splits")
    if k == -1:
        k = n
    if k < 2 or k > n:
        raise Error("ValueError: " + who + ": n_splits must be -1 (leave-one-out) or between 2 and n_samples="
                    + String(n) + ", got " + String(k))
    var seed = conf_seed(args[2], who) if k != n else UInt64(0)
    var out = List[Int32](length=n, fill=0)
    var op = I32P(unsafe_from_address=Int(out.unsafe_ptr()))
    with GILReleased(Python()):
        assign_folds(n, k, seed, op)
    return conf_i32_out(out, Python.tuple(n), context)


def conformal_cross_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """cross_conformal_interval(y_true, y_pred_oof, folds, y_pred_folds, y_pred, confidence_level, method,
    allow_infinite_bounds, device)."""
    # UNPACK
    var who = String("cross_conformal_interval")
    conf_device(args[8], who, context)
    var y = conf_vec(args[0], who, "y_true", context)
    var oof = conf_vec(args[1], who, "y_pred_oof", context)
    var folds = conf_vec(args[2], who, "folds", context)
    var mu = conf_mat(args[3], who, "y_pred_folds", context)
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_true must hold at least one row")
    conf_same(oof, y.n, who, "y_pred_oof", "y_true")
    conf_same(folds, y.n, who, "folds", "y_true")
    var n_folds = mu.n
    var bad = first_bad_code(folds.ptr(), folds.n, n_folds)
    if bad >= 0:
        raise Error("ValueError: " + who + ": folds must hold fold indices 0 .. " + String(n_folds - 1)
                    + " (the rows of y_pred_folds); row " + String(bad) + " holds " + String(folds.ptr()[bad]))
    var levels = conf_levels(args[5], who, context)
    var method = conf_choice(args[6], who, "method", cross_method_names())
    var clip = not conf_flag(args[7], who, "allow_infinite_bounds")
    var n_test = mu.cols
    var yhat = conf_none()
    if method == METHOD_BASE:
        if args[4] is None:
            raise Error("ValueError: " + who + ": method='base' needs y_pred (the prediction of a model fitted on"
                        + " every row)")
        yhat = conf_vec(args[4], who, "y_pred", context)
        conf_same(yhat, n_test, who, "y_pred", "the columns of y_pred_folds")
    var n = y.n
    var n_levels = levels.n
    var yp = y.ptr()
    var op_ = oof.ptr()
    var fp = folds.ptr()
    var mp = mu.ptr()
    var lp = levels.ptr()
    var out = List[Float64](length=n_test * 2 * n_levels, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    # RUN: one call per method, never a pointer ternary (AGENTS.md part 6 trap)
    with GILReleased(Python()):
        if method == METHOD_BASE:
            cross_run(yp, op_, fp, n, mp, n_folds, n_test, yhat.ptr(), method, lp, n_levels, clip, dp)
        else:
            cross_run(yp, op_, fp, n, mp, n_folds, n_test, mp, method, lp, n_levels, clip, dp)
    _ = y^
    _ = oof^
    _ = folds^
    _ = mu^
    _ = yhat^
    _ = levels^
    # PACK
    return conf_f64_out(out, conf_shape3(n_test, 2, n_levels), context)



# ---------------------------------------------------------------- conformalized quantile regression


def conformal_cqr_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """conformalized_quantile_interval(y_pred_low, y_pred_high, y_conformalize, y_pred_low_conformalize,
    y_pred_high_conformalize, confidence_level, symmetric_correction, allow_infinite_bounds, device)."""
    # UNPACK
    var who = String("conformalized_quantile_interval")
    conf_device(args[8], who, context)
    var lo = conf_vec(args[0], who, "y_pred_low", context)
    var hi = conf_vec(args[1], who, "y_pred_high", context)
    var y = conf_vec(args[2], who, "y_conformalize", context)
    var lo_c = conf_vec(args[3], who, "y_pred_low_conformalize", context)
    var hi_c = conf_vec(args[4], who, "y_pred_high_conformalize", context)
    conf_same(hi, lo.n, who, "y_pred_high", "y_pred_low")
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_conformalize must hold at least one row")
    conf_same(lo_c, y.n, who, "y_pred_low_conformalize", "y_conformalize")
    conf_same(hi_c, y.n, who, "y_pred_high_conformalize", "y_conformalize")
    var c = conf_level_one(args[5], who, context)
    var symmetric = conf_flag(args[6], who, "symmetric_correction")
    var clip = not conf_flag(args[7], who, "allow_infinite_bounds")
    var n = lo.n
    var m = y.n
    var lp = lo.ptr()
    var hp = hi.ptr()
    var yp = y.ptr()
    var lcp = lo_c.ptr()
    var hcp = hi_c.ptr()
    var out = List[Float64](length=2 * n, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    # RUN
    with GILReleased(Python()):
        var cal = cqr_calibrate(yp, lcp, hcp, m)
        cqr_intervals(lp, hp, n, F64P(unsafe_from_address=Int(cal.sorted_low.unsafe_ptr())),
                      F64P(unsafe_from_address=Int(cal.sorted_high.unsafe_ptr())),
                      F64P(unsafe_from_address=Int(cal.sorted_sym.unsafe_ptr())), m, c, symmetric, clip, dp)
    _ = lo^
    _ = hi^
    _ = y^
    _ = lo_c^
    _ = hi_c^
    # PACK
    return conf_f64_out(out, conf_shape3(n, 2, 1), context)


# ---------------------------------------------------------------- adaptive conformal inference


def conformal_aci_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """adaptive_conformal_interval(y_true, y_pred, confidence_level, gamma, window, device): (intervals (n, 2, 1),
    alpha (n,))."""
    # UNPACK
    var who = String("adaptive_conformal_interval")
    conf_device(args[5], who, context)
    var y = conf_vec(args[0], who, "y_true", context)
    var yhat = conf_vec(args[1], who, "y_pred", context)
    conf_same(yhat, y.n, who, "y_pred", "y_true")
    if y.n < 1:
        raise Error("ValueError: " + who + ": y_true must hold at least one step")
    var c = conf_level_one(args[2], who, context)
    var gamma = conf_float(args[3], who, "gamma")
    if gamma < 0.0:
        raise Error("ValueError: " + who + ": gamma must be non-negative")
    var window = 0
    if args[4] is not None:
        window = conf_int(args[4], who, "window")
        if window < 1:
            raise Error("ValueError: " + who + ": window must be None or a positive int")
    var n = y.n
    var yp = y.ptr()
    var hp = yhat.ptr()
    var out = List[Float64](length=2 * n, fill=0.0)
    var alphas = List[Float64](length=n, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var ap = F64P(unsafe_from_address=Int(alphas.unsafe_ptr()))
    # RUN
    with GILReleased(Python()):
        aci_run(yp, hp, n, c, gamma, window, dp, ap)
    _ = y^
    _ = yhat^
    # PACK
    return Python.tuple(conf_f64_out(out, conf_shape3(n, 2, 1), context), conf_f64_out(alphas, Python.tuple(n), context))
