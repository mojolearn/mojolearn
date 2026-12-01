# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of the conformal family's array-level functions (lane nf-conformal, 2026-12-01), reached from the
family's entry (bindings/conformal_family_door.mojo `x_conformal_c`). Each takes predictions and targets as arrays,
so it works with the output of any estimator.

UNPACK: every numeric input as float64 words (`conf_vec` / `conf_mat`: one parallel cast unless already C-order
float64), refused when not finite or of the wrong length; option words by name; the `device` word admitted to a
column (bindings/conformal_column_door.mojo `conf_image`). RUN: one request (conformal/request.mojo) on that column: the
host cores (conformal/run.mojo) or the GPU binding `_mojolearn_x_conformal` (conformal/device.mojo), the same
bodies. PACK: float64, uint8 or int32 Arrays. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.conformal_unpack import (
    ConfVec, ConfBlock, conf_none, conf_vec, conf_mat, conf_same, conf_levels, conf_level_one, conf_float, conf_int,
    conf_flag,
    conf_choice, conf_seed, conf_device, conf_codes, conf_positive, conf_f64_out, conf_u8_out, conf_i32_out,
    conf_shape3, conf_block,
)
from core.d64_words import dw
from conformal.common import F64P, U8P, I32P, CONFORMAL_MAX_ROWS, first_bad_code
from conformal.cross import METHOD_PLUS, METHOD_MINMAX, METHOD_BASE
from conformal.classify import CLASS_LAC, CLASS_APS, CLASS_RAPS, LAST_FALSE, LAST_TRUE, LAST_RANDOMIZED
from conformal.request import (
    ConfReq, CR_SPLIT, CR_CLASS, CR_REG_COVERAGE, CR_REG_WIDTH, CR_CLASS_COVERAGE, CR_CLASS_WIDTH, CR_FOLDS,
    CR_CROSS, CR_CQR, CR_ACI,
)
from bindings.conformal_column_door import conf_image, conf_run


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
    var image = conf_image(args[8], who, context)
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
    var n_levels = levels.n
    var out = List[Float64](length=n * 2 * n_levels, fill=0.0)
    var req = ConfReq(CR_SPLIT)
    req.in0 = y.address
    req.in1 = yhat_c.address
    req.in2 = sigma_c.address
    req.in3 = yhat.address
    req.in4 = sigma.address
    req.levels = levels.address
    req.m = y.n
    req.n = n
    req.nl = n_levels
    req.flag = 1 if normalized else 0
    req.clip = 1 if clip else 0
    req.out0 = Int(out.unsafe_ptr())
    # RUN
    conf_run(image, req)
    _ = yhat^  # the admitted inputs stay alive through the run above
    _ = y^
    _ = yhat_c^
    _ = sigma^
    _ = sigma_c^
    _ = levels^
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
    var image = conf_image(args[9], who, context)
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
    var out = List[UInt8](length=n * k_classes * n_levels, fill=0)
    var q_words = List[Float64](length=n_levels, fill=0.0)
    var k_words = List[Float64](length=n_levels, fill=0.0)
    var req = ConfReq(CR_CLASS)
    req.in0 = proba_c.address
    req.in1 = y.address
    req.in3 = proba.address
    req.levels = levels.address
    req.m = m
    req.n = n
    req.nl = n_levels
    req.k = k_classes
    req.kind = opts.kind
    req.last = opts.last
    req.kreg = opts.k_reg
    req.w0 = dw(opts.lam)
    req.seed = opts.seed
    req.out0 = Int(out.unsafe_ptr())
    req.out1 = Int(q_words.unsafe_ptr())
    req.out2 = Int(k_words.unsafe_ptr())
    # RUN
    conf_run(image, req)
    _ = proba^
    _ = y^
    _ = proba_c^
    _ = levels^
    _ = len(q_words)
    _ = len(k_words)
    # PACK
    return conf_u8_out(out, conf_shape3(n, k_classes, n_levels), context)


# ---------------------------------------------------------------- metrics


def conformal_regression_coverage(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """regression_coverage_score(y_true, y_intervals): the coverage per level."""
    var who = String("regression_coverage_score")
    var image = conf_image(args[2], who, context)
    var y = conf_vec(args[0], who, "y_true", context)
    var block = conf_block(args[1], who, "y_intervals", "<f8", context)
    conf_same(y, block.n, who, "y_true", "y_intervals")
    var n_levels = block.levels
    var out = List[Float64](length=n_levels, fill=0.0)
    var req = ConfReq(CR_REG_COVERAGE)
    req.in0 = y.address
    req.in1 = block.address
    req.n = block.n
    req.nl = n_levels
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = y^
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


def conformal_regression_width(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """regression_mean_width_score(y_intervals): the mean width per level."""
    var who = String("regression_mean_width_score")
    var image = conf_image(args[1], who, context)
    var block = conf_block(args[0], who, "y_intervals", "<f8", context)
    var n_levels = block.levels
    var out = List[Float64](length=n_levels, fill=0.0)
    var req = ConfReq(CR_REG_WIDTH)
    req.in1 = block.address
    req.n = block.n
    req.nl = n_levels
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


def conformal_class_coverage(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """classification_coverage_score(y_true, y_pred_set): the coverage per level; y_true holds class indices (the
    columns of the sets)."""
    var who = String("classification_coverage_score")
    var image = conf_image(args[2], who, context)
    var y = conf_vec(args[0], who, "y_true", context)
    var block = conf_block(args[1], who, "y_pred_set", "<u1", context)
    conf_same(y, block.n, who, "y_true", "y_pred_set")
    conf_codes(y, block.mid, who, "y_true")
    var n_levels = block.levels
    var out = List[Float64](length=n_levels, fill=0.0)
    var req = ConfReq(CR_CLASS_COVERAGE)
    req.in0 = y.address
    req.in2 = block.address
    req.n = block.n
    req.k = block.mid
    req.nl = n_levels
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = y^
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


def conformal_class_width(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """classification_mean_width_score(y_pred_set): the mean set size per level."""
    var who = String("classification_mean_width_score")
    var image = conf_image(args[1], who, context)
    var block = conf_block(args[0], who, "y_pred_set", "<u1", context)
    var n_levels = block.levels
    var out = List[Float64](length=n_levels, fill=0.0)
    var req = ConfReq(CR_CLASS_WIDTH)
    req.in2 = block.address
    req.n = block.n
    req.k = block.mid
    req.nl = n_levels
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    _ = block^
    return conf_f64_out(out, Python.tuple(n_levels), context)


# ---------------------------------------------------------------- folds and cross-conformal regression


def cross_method_names() -> List[String]:
    var names: List[String] = ["plus", "minmax", "base"]
    return names^


def conformal_folds(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """conformal_folds(n_samples, n_splits, random_state, device): every row's fold (hazard row 4)."""
    var who = String("conformal_folds")
    var image = conf_image(args[3], who, context)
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
    var req = ConfReq(CR_FOLDS)
    req.n = n
    req.k = k
    req.seed = seed
    req.out0 = Int(out.unsafe_ptr())
    conf_run(image, req)
    return conf_i32_out(out, Python.tuple(n), context)


def conformal_cross_interval(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """cross_conformal_interval(y_true, y_pred_oof, folds, y_pred_folds, y_pred, confidence_level, method,
    allow_infinite_bounds, device)."""
    # UNPACK
    var who = String("cross_conformal_interval")
    var image = conf_image(args[8], who, context)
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
    var n_levels = levels.n
    var out = List[Float64](length=n_test * 2 * n_levels, fill=0.0)
    var req = ConfReq(CR_CROSS)
    req.in0 = y.address
    req.in1 = oof.address
    req.in2 = folds.address
    req.in3 = mu.address
    req.in4 = yhat.address
    req.levels = levels.address
    req.n = y.n
    req.k = n_folds
    req.m = n_test
    req.nl = n_levels
    req.kind = method
    req.clip = 1 if clip else 0
    req.out0 = Int(out.unsafe_ptr())
    # RUN
    conf_run(image, req)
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
    var image = conf_image(args[8], who, context)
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
    var out = List[Float64](length=2 * n, fill=0.0)
    var req = ConfReq(CR_CQR)
    req.in0 = y.address
    req.in1 = lo_c.address
    req.in2 = hi_c.address
    req.in3 = lo.address
    req.in4 = hi.address
    req.m = y.n
    req.n = n
    req.w0 = dw(c)
    req.flag = 1 if symmetric else 0
    req.clip = 1 if clip else 0
    req.out0 = Int(out.unsafe_ptr())
    # RUN
    conf_run(image, req)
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
    var image = conf_image(args[5], who, context)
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
    var out = List[Float64](length=2 * n, fill=0.0)
    var alphas = List[Float64](length=n, fill=0.0)
    var req = ConfReq(CR_ACI)
    req.in0 = y.address
    req.in1 = yhat.address
    req.n = n
    req.w0 = dw(c)
    req.w1 = dw(gamma)
    req.kreg = window
    req.out0 = Int(out.unsafe_ptr())
    req.out1 = Int(alphas.unsafe_ptr())
    # RUN (sequential in time by definition: one thread on either column)
    conf_run(image, req)
    _ = y^
    _ = yhat^
    # PACK
    return Python.tuple(conf_f64_out(out, conf_shape3(n, 2, 1), context), conf_f64_out(alphas, Python.tuple(n), context))
