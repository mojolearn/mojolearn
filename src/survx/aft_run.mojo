# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the accelerated failure time fitters' words (lane typed-core-L2, 2026-12-04; docs/plans/TYPED_CORE.md):
the decisions the door (bindings/survx_aft_door.mojo) made on the model kind, on typed values only.

    aft_kind_check       the kind code UNPACK read, refused outside AFT_WEIBULL .. AFT_LOGLOGISTIC
    aft_who              the fitter's name in refusals
    aft_location_name    lifelines' name of the location parameter group
    aft_ancillary_name   lifelines' name of the ancillary parameter group

Wave 2 (2026-12-04): every other decision of the door, on typed values only, the same expression at the same
point with the same words:

    aft_check_penalizer / _l1            penalizer >= 0, l1_ratio 0
    aft_check_ancillary / _shape         a model with an ancillary parameter; the matrix's rows and columns
    aft_check_durations  at least two subjects, positive durations
    aft_check_rows       X's rows against the durations
    aft_check_events     event_observed 0 or 1
    aft_check_option_key / aft_check_options / aft_max_steps   the fit_options names, values and step count
    aft_fit_words        the GPU fit request (survx/aft.mojo FW_*)
    aft_summary          the summary columns from the fitted coefficients and variance (lifelines' columns)
    aft_aic / aft_bic    the information criteria
    aft_log_scale        the log scale of a fitted parameter vector
    aft_read_own         a read request of a fit whose parameters are not the plain form
    aft_check_read / aft_check_quantile / aft_read_width / aft_curve_read   the read word, p, the read's width
    aft_read_words       the read request (survx/reads.mojo READ_AFT), for the door and the native checks

No Python object.
"""
from std.math import inf, sqrt
from std.memory import bitcast
from survival.common import F64P, mul, expd, logd, any_not_positive, any_not_binary, normal_quantile
from core.tails64 import normal_sf2  # the one tail body (survival/common.mojo's alias removed)
from survx.aft import (
    AFT_WEIBULL, AFT_EXPONENTIAL, AFT_LOGNORMAL, AFT_LOGLOGISTIC, AftFit, aft_has_scale, aft_ancillary_sign,
    aft_quantile_eps, RUN_AFT_FIT, FW_LEN, FW_OP, FW_KIND, FW_N, FW_P, FW_X, FW_T, FW_D, FW_WT, FW_PEN, FW_PREC,
    FW_RPREC, FW_MAXSTEPS, FW_PARAMS, FW_VAR, FW_GRAD, FW_MEAN, FW_STD, FW_TIMELINE, FW_SCALARS, FW_INIT, FW_XA, FW_Q, FW_IC,
    AFT_SURVIVAL, AFT_CUMULATIVE_HAZARD, AFT_PERCENTILE, AFT_EXPECTATION,
)
from survx.reads import (
    ReadWords, READ_AFT, R_M, R_P, R_NT, R_KIND, R_READ, R_EPS, R_LOGS, R_X, R_PARAMS, R_TIMES, R_DST, R_NPARAMS,
    R_NDST, R_OWN, R_XA, R_IC, R_Q, R_SC,
)
from survx.aft_body import AftLayout

#: fit_options' defaults (lifelines')
comptime AFT_PRECISION: Float64 = 1.0e-7
comptime AFT_R_PRECISION: Float64 = 1.0e-9
comptime AFT_MAX_STEPS: Int = 500


def aft_kind_check(kind: Int) raises -> Int:
    if kind < AFT_WEIBULL or kind > AFT_LOGLOGISTIC:
        raise Error("RuntimeError: unknown accelerated failure time model " + String(kind))
    return kind


def aft_who(kind: Int) -> String:
    if kind == AFT_WEIBULL:
        return "WeibullAFTFitter"
    if kind == AFT_EXPONENTIAL:
        return "ExponentialAFTFitter"
    if kind == AFT_LOGNORMAL:
        return "LogNormalAFTFitter"
    return "LogLogisticAFTFitter"


def aft_location_name(kind: Int) -> String:
    """lifelines' name of the location parameter group."""
    if kind == AFT_LOGNORMAL:
        return "mu_"
    if kind == AFT_LOGLOGISTIC:
        return "alpha_"
    return "lambda_"


def aft_ancillary_name(kind: Int) -> String:
    if kind == AFT_LOGNORMAL:
        return "sigma_"
    if kind == AFT_LOGLOGISTIC:
        return "beta_"
    return "rho_"


# ---------------------------------------------------------------- fit (wave 2)


def aft_check_penalizer(penalizer: Float64, who: String) raises:
    if not (penalizer >= 0.0):
        raise Error("ValueError: " + who + ": penalizer must be non-negative")


def aft_check_l1(l1: Float64, who: String) raises:
    if l1 != 0.0:
        raise Error("ValueError: " + who + ": l1_ratio other than 0 is not available for the parametric models; "
                    + "use penalizer (an L2 penalty on the standardized coefficients)")


def aft_check_ancillary(kind: Int, given: Bool, who: String) raises:
    """Ancillary covariates go with a model that has an ancillary parameter."""
    if given and not aft_has_scale(kind):
        raise Error("ValueError: " + who + ": the exponential model has no ancillary parameter (its shape is 1): "
                    + "ancillary and model_ancillary belong to the Weibull, log-normal and log-logistic models")


def aft_check_ancillary_shape(count: Int, cols: Int, n: Int, q: Int, who: String) raises:
    """The ancillary covariates of n rows: a matrix, of q columns where q >= 0 (a prediction's: the fit's)."""
    if cols < 1:
        raise Error("ValueError: " + who + ": ancillary must be two-dimensional, one row per row of X")
    if count != n * cols:
        raise Error("ValueError: " + who + ": ancillary has " + String(count // cols) + " rows for " + String(n))
    if q >= 0 and cols != q:
        raise Error("ValueError: " + who + ": ancillary has " + String(cols) + " columns; the model was fitted with "
                    + String(q))


def aft_check_durations(dur: F64P, n: Int, who: String) raises:
    if n < 2:
        raise Error("ValueError: " + who + ": durations must hold at least two subjects")
    if any_not_positive(dur, n):
        raise Error("ValueError: " + who + ": durations must be positive (the model is on the log time)")


def aft_check_rows(rows: Int, n: Int, who: String) raises:
    if rows != n:
        raise Error("ValueError: " + who + ": X has " + String(rows) + " rows for " + String(n) + " durations")


def aft_check_events(ev: F64P, given: Bool, n: Int, who: String) raises:
    if given and any_not_binary(ev, n):
        raise Error("ValueError: " + who + ": event_observed must hold 0 and 1 (or False and True)")


def aft_check_option_key(key: String, who: String) raises:
    if key != "precision" and key != "r_precision" and key != "max_steps":
        raise Error("ValueError: " + who + ": fit_options accepts precision, r_precision and max_steps")


@always_inline
def aft_max_steps(value: Float64) -> Int:
    return Int(value)


def aft_check_options(precision: Float64, r_precision: Float64, max_steps: Int, who: String) raises:
    if not (precision > 0.0 and r_precision > 0.0 and max_steps >= 1):
        raise Error("ValueError: " + who + ": fit_options values must be positive")


def aft_fit_words(kind: Int, n: Int, p: Int, x: F64P, dur: F64P, ev: F64P, wt: F64P, penalizer: Float64,
                  precision: Float64, r_precision: Float64, max_steps: Int, o_params: Int, o_var: Int, o_grad: Int,
                  o_mean: Int, o_std: Int, o_timeline: Int, o_scalars: Int, init_addr: Int = 0, xa_addr: Int = 0,
                  q: Int = 0, intercept: Bool = True) -> List[Int]:
    """The AFT fit request on the GPU image (survx/aft.mojo FW_*). `init_addr`: initial_point's words, 0 for the
    pinned start; `xa_addr`, `q` and `intercept` as `aft_fit`'s."""
    var words = List[Int](length=FW_LEN, fill=0)
    words[FW_OP] = RUN_AFT_FIT
    words[FW_KIND] = kind
    words[FW_N] = n
    words[FW_P] = p
    words[FW_X] = Int(x)
    words[FW_T] = Int(dur)
    words[FW_D] = Int(ev)
    words[FW_WT] = Int(wt)
    words[FW_PEN] = Int(bitcast[DType.int64](penalizer))
    words[FW_PREC] = Int(bitcast[DType.int64](precision))
    words[FW_RPREC] = Int(bitcast[DType.int64](r_precision))
    words[FW_MAXSTEPS] = max_steps
    words[FW_PARAMS] = o_params
    words[FW_VAR] = o_var
    words[FW_GRAD] = o_grad
    words[FW_MEAN] = o_mean
    words[FW_STD] = o_std
    words[FW_TIMELINE] = o_timeline
    words[FW_SCALARS] = o_scalars
    words[FW_INIT] = init_addr
    words[FW_XA] = xa_addr
    words[FW_Q] = q
    words[FW_IC] = 1 if intercept else 0
    return words^


def aft_summary(fit: AftFit, big_p: Int, alpha: Float64, mut se: List[Float64], mut hr: List[Float64],
                mut z: List[Float64], mut pv: List[Float64], mut lo: List[Float64], mut hi: List[Float64],
                mut elo: List[Float64], mut ehi: List[Float64], mut nlp: List[Float64], mut ci: List[Float64]):
    """lifelines' summary columns of the big_p fitted coefficients (each list holds big_p words, ci 2 big_p)."""
    var q = normal_quantile(1.0 - alpha / 2.0)
    for j in range(big_p):  # small-loop(P: parameters)
        var c = fit.params[j]
        se[j] = sqrt(fit.variance[j * big_p + j])
        hr[j] = expd(c)
        z[j] = c / se[j]
        pv[j] = normal_sf2(z[j])
        lo[j] = c - mul(q, se[j])
        hi[j] = c + mul(q, se[j])
        ci[2 * j] = lo[j]
        ci[2 * j + 1] = hi[j]
        elo[j] = expd(lo[j])
        ehi[j] = expd(hi[j])
        nlp[j] = -logd(pv[j]) / logd(2.0) if pv[j] > 0.0 else inf[DType.float64]()


@always_inline
def aft_aic(ll: Float64, big_p: Int) -> Float64:
    # w95-census-c (2026-12-14): the products pinned (census site _aft_fit 1/0)
    return mul(-2.0, ll) + mul(2.0, Float64(big_p))


@always_inline
def aft_bic(ll: Float64, big_p: Int, n: Int) -> Float64:
    return mul(-2.0, ll) + mul(Float64(big_p), logd(Float64(n)))


# ---------------------------------------------------------------- predict (wave 2)


def aft_log_scale(kind: Int, params: F64P, big_p: Int) -> Float64:
    """The one log scale of a plain fit (`AftLayout.plain`)."""
    return mul(aft_ancillary_sign(kind), params[unsafe_offset=big_p - 1]) if aft_has_scale(kind) else 0.0


@always_inline
def aft_curve_read(read_kind: Int) -> Bool:
    """A read over times (survival, cumulative hazard): one row per time."""
    return read_kind == AFT_SURVIVAL or read_kind == AFT_CUMULATIVE_HAZARD


def aft_check_read(read_kind: Int) raises:
    if read_kind != AFT_PERCENTILE and not aft_curve_read(read_kind) and read_kind != AFT_EXPECTATION:
        raise Error("RuntimeError: unknown accelerated failure time read " + String(read_kind))


def aft_check_quantile(q: Float64, who: String) raises:
    if not (q > 0.0 and q < 1.0):
        raise Error("ValueError: " + who + ": p must be in (0, 1)")


@always_inline
def aft_read_width(read_kind: Int, nt: Int) -> Int:
    return nt if aft_curve_read(read_kind) else 1


def aft_read_own(mut words: ReadWords, lay: AftLayout, xa: Int):
    """The read of a fit with ancillary covariates (`xa`, m x q) or without an intercept: each row has its own log
    scale, from the published parameters (survx/reads.mojo R_OWN)."""
    words.set(R_OWN, 1)
    words.set(R_XA, xa)
    words.set(R_IC, lay.ic)
    words.set(R_Q, lay.q)
    words.set(R_SC, lay.sc)


def aft_read_words(kind: Int, read_kind: Int, q: Float64, m: Int, p: Int, nt: Int, log_scale: Float64, x: Int,
                   params: Int, n_params: Int, times: Int, dst: Int) -> ReadWords:
    """The AFT read request (survx/reads.mojo READ_AFT): width x m words; the percentile's eps is one scalar of the
    call's q, computed once here and handed to both columns as the same word."""
    var words = ReadWords(READ_AFT)
    words.set(R_M, m)
    words.set(R_P, p)
    words.set(R_NT, nt)
    words.set(R_KIND, kind)
    words.set(R_READ, read_kind)
    words.set_word(R_EPS, aft_quantile_eps(kind, q) if read_kind == AFT_PERCENTILE else 0.0)
    words.set_word(R_LOGS, log_scale)
    words.set(R_X, x)
    words.set(R_PARAMS, params)
    words.set(R_NPARAMS, n_params)
    words.set(R_TIMES, times)
    words.set(R_DST, dst)
    words.set(R_NDST, aft_read_width(read_kind, nt) * m)
    return words^
