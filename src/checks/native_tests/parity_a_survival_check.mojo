# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""CoxPHFitter's returned quantities and their relations (audit parity-tests E, chunk 7).

Ported from the old package's bindings/mojolearn/tests/test_survival_cox.py (last at e8b04101e1^), whose
`test_fit_attributes` and `test_predictions` checked, with NumPy at test time, relations between the fitted
attributes and the predictions. The same relations are asserted here on the core's own bodies, with the old
tolerances; no value a kernel computed is stored as a reference:

    unit 0  the fit summary (survival/cox_door_run.mojo `cox_fit_summary`, what hazard_ratios_ and params_ are):
            hazard ratio == exp(param) (rtol 1e-14), the interval params -+ q se brackets the param; AIC_partial_ is
            -2 ll + 2 p (`cox_aic_partial`); the likelihood-ratio statistic is 2 (ll - ll0) (`cox_lr_test`)
    unit 1  baseline_survival_ == exp(-baseline_cumulative_hazard_) (survival/cox.mojo `cox_exp_neg_body`, rtol 1e-14)
            and the cumulative hazard input is non-decreasing (the fixture's own invariant, as the old test asserted
            on the fitted one)
    unit 2  partial hazard == exp(log partial hazard) (rtol 1e-12, atol 1e-14) through `cox_predict_host`
    unit 3  survival function == exp(-cumulative hazard) at every time (rtol 1e-14); a time before the first baseline
            time reads the first baseline value (0.5 equals 1.0, word for word: lifelines' np.interp clamp); a time
            between two baseline times (4.5) reads the linear interpolation of the two (rtol 1e-12)

Data: three rows of two covariates, params (0.5, -0.25), means (0.25, 0.125); baseline times 1..5 with cumulative
hazard 0.1, 0.25, 0.5, 0.8, 1.2, one stratum. PARALLEL PLAN: the four units are independent (each owns its buffers),
run across the host cores with `check_cases`. Host column only: these bodies are the host column's, and the device
route's equality to it is the core verify's.
"""
from std.ffi import external_call
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from survival.cox import (
    COX_PARTIAL_HAZARD, COX_LOG_PARTIAL_HAZARD, COX_CUMULATIVE_HAZARD, COX_SURVIVAL_FUNCTION, cox_exp_neg_body,
)
from survival.run import CoxPredictRequest, cox_predict_host
from survival.cox_door_run import cox_fit_summary, cox_aic_partial, cox_lr_test
from survival.w64 import wp

comptime PARITY_SURVIVAL_UNITS = 4
comptime _M = 3
comptime _P = 2
comptime _NB = 5


def exp(x: Float64) -> Float64:
    """The reference exp: the C library's correctly rounded-in-practice float64 exp, as the old test's NumPy exp
    (std.math's float64 exp is off by more than the 1e-14 the relations are held to: box run 0083 read exp(0.5) of
    the summary, 1.6487212707001282, the correctly rounded word, as not within 1e-14 of std's value)."""
    return external_call["exp", Float64](x)


def _close(got: Float64, want: Float64, rtol: Float64, atol: Float64) -> Bool:
    return abs(got - want) <= atol + rtol * abs(want)


def _x() -> List[Float64]:
    var x: List[Float64] = [1.0, 0.5, 0.0, -1.0, 2.0, 0.25]
    return x^


def _params() -> List[Float64]:
    var p: List[Float64] = [0.5, -0.25]
    return p^


def _means() -> List[Float64]:
    var m: List[Float64] = [0.25, 0.125]
    return m^


def _base_t() -> List[Float64]:
    var t: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0]
    return t^


def _cum() -> List[Float64]:
    var c: List[Float64] = [0.1, 0.25, 0.5, 0.8, 1.2]
    return c^


def _predict(kind: Int, times: List[Float64]) -> List[Float64]:
    """One `cox_predict_host` call of `kind` on the fixture: m values, or nt x m (one row a time) for the curves."""
    var x = _x()
    var params = _params()
    var means = _means()
    var base_t = _base_t()
    var cum = _cum()
    var strata = List[Int32](length=_M, fill=Int32(0))
    var nt = len(times)
    var width = nt if (kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION) else 1
    var dst = List[Float64](length=_M * width, fill=0.0)
    var r = CoxPredictRequest()
    r.m = _M
    r.p = _P
    r.kind = kind
    r.x = Int(x.unsafe_ptr())
    r.params = Int(params.unsafe_ptr())
    r.mean = Int(means.unsafe_ptr())
    r.times = Int(times.unsafe_ptr())
    r.nt = nt
    r.base_t = Int(base_t.unsafe_ptr())
    r.nb = _NB
    r.strata = Int(strata.unsafe_ptr())
    r.k = 1
    r.cumulative = Int(cum.unsafe_ptr())
    r.out = Int(dst.unsafe_ptr())
    cox_predict_host(r)
    # every buffer the request names stays alive through the call (Mojo frees a local at its last named use)
    _ = len(x)
    _ = len(params)
    _ = len(means)
    _ = len(base_t)
    _ = len(cum)
    _ = len(strata)
    _ = len(times)
    return dst^


def summary_unit() raises:
    var beta: List[Float64] = [0.75, -0.5]
    var scale: List[Float64] = [1.5, 2.0]
    var variance: List[Float64] = [0.04, 0.001, 0.001, 0.09]
    var s = cox_fit_summary(beta, scale, variance, _P, 0.05)
    for j in range(_P):  # small-loop(p: coefficients)
        require(_close(s.hr[j], exp(s.params[j]), 1e-14, 0.0),
                "hazard ratio " + String(j) + " is exp(param): " + String(s.hr[j]) + " vs exp(" + String(s.params[j])
                + ")")
        require(s.lo[j] < s.params[j] and s.params[j] < s.hi[j], "the 95% interval brackets param " + String(j))
    var ll = Float64(-7.25)
    var ll0 = Float64(-9.5)
    require(cox_aic_partial(ll, _P) == -2.0 * ll + 4.0, "AIC_partial_ is -2 ll + 2 p")
    var lr = cox_lr_test(ll, ll0, _P)
    require(_close(lr[0], 2.0 * (ll - ll0), 1e-15, 0.0), "the likelihood-ratio statistic is 2 (ll - ll0)")
    require(lr[1] >= 0.0 and lr[1] <= 1.0, "the likelihood-ratio p-value is in [0, 1]")


def baseline_unit() raises:
    var cum = _cum()
    var surv = List[Float64](length=_NB, fill=0.0)
    var cw = wp(Int(cum.unsafe_ptr()))
    var sw = wp(Int(surv.unsafe_ptr()))
    for c in range(_NB):  # small-loop(nb: baseline times)
        cox_exp_neg_body(c, cw, sw)
    for c in range(_NB):  # small-loop(nb: check)
        require(_close(surv[c], exp(-cum[c]), 1e-14, 0.0),
                "baseline survival " + String(c) + " is exp(-cumulative hazard)")
        if c > 0:
            require(cum[c] >= cum[c - 1], "the cumulative hazard does not decrease")
    _ = len(cum)
    _ = len(surv)


def hazard_unit() raises:
    var none = List[Float64](length=1, fill=0.0)
    var log_ph = _predict(COX_LOG_PARTIAL_HAZARD, none)
    var ph = _predict(COX_PARTIAL_HAZARD, none)
    for i in range(_M):  # small-loop(m: rows)
        require(_close(ph[i], exp(log_ph[i]), 1e-12, 1e-14),
                "partial hazard " + String(i) + " is exp(log partial hazard): " + String(ph[i]))


def curve_unit() raises:
    var times: List[Float64] = [0.5, 1.0, 4.0, 4.5, 5.0]
    var ch = _predict(COX_CUMULATIVE_HAZARD, times)
    var sf = _predict(COX_SURVIVAL_FUNCTION, times)
    for c in range(len(times)):  # small-loop(times)
        for i in range(_M):  # small-loop(m: rows)
            require(_close(sf[c * _M + i], exp(-ch[c * _M + i]), 1e-14, 0.0),
                    "survival at time " + String(c) + " row " + String(i) + " is exp(-cumulative hazard)")
    for i in range(_M):  # small-loop(m: rows)
        require(sf[i] == sf[_M + i], "a time before the first baseline time reads the first (row " + String(i) + ")")
        var mid = ch[2 * _M + i] + 0.5 * (ch[4 * _M + i] - ch[2 * _M + i])
        require(_close(sf[3 * _M + i], exp(-mid), 1e-12, 0.0),
                "survival at 4.5 interpolates the cumulative hazard linearly between 4 and 5 (row " + String(i) + ")")


def _unit(unit: Int) raises:
    if unit == 0:
        summary_unit()
    elif unit == 1:
        baseline_unit()
    elif unit == 2:
        hazard_unit()
    else:
        curve_unit()


def test_parity_survival_cox_relations() raises:
    check_cases("parity survival cox", PARITY_SURVIVAL_UNITS, _unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
