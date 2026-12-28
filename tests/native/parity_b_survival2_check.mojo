# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_survival2_suite.mojo and its wrapper
# parity_b_survival2_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""COX, COMPETING RISKS, AFT AND THE RANDOM SURVIVAL FOREST AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old
test_survival_cox.py (ids 737-739, 741-743), test_survx_boundary.py (744-749, 751, 752) and test_survx_rsf_boundary.py
(754-759) rows with no successor check, driven by name: X the covariates, y the durations, the fit's keywords
(event_observed, event_of_interest, strata, weights, ...) as named values. The kernels' values are
checks/native_tests/survival_check.mojo, survx/checks/survx_checks.mojo and rsf_suite.mojo; these are the attributes,
relations, options and refusals. Fixtures are the old tests' hand values:

  Cox:  X 8 x 2 = [[1, .3], [0, -.2], [2, .5], [.5, .1], [1.5, -.4], [.2, 0], [1.1, .8], [.7, -.6]],
        T = [5, 3, 6, 2, 4, 8, 7, 1], E = [1, 1, 0, 1, 1, 0, 1, 1]
  AJ:   DUR [1, 2, 3, 4], codes [1, 2, 1, 0]
  FG / CS / AFT: X6 = [.1, .7, .3, .9, .5, .2], DUR6 [2 .. 7], codes [1, 2, 1, 0, 1, 2]; CS zero-score XCS =
        [1, -1] x 6 with durations 1 .. 6 twice and codes (1, 2, 0, 1, 2, 0) twice

  check_cox_attributes        [739] params_, hazard_ratios_, standard_errors_, norm_mean_, norm_std_, score_ 2 each;
                              hazard_ratios_ = exp(params_) (1e-14 relative); variance_matrix_ and confidence_intervals_
                              2 x 2; baseline_timeline_ = the sorted distinct T; baseline_cumulative_hazard_
                              non-decreasing; baseline_survival_ = exp(-cumulative) (1e-14); concordance in [0, 1];
                              converged_, iterations_ >= 1; log_likelihood_ >= the null one; n_samples_ 8,
                              n_features_in_ 2, n_events_ 6; AIC_partial_ = -2 ll + 4
  check_cox_predictions       [742] log(partial hazard) = log partial hazard; survival = exp(-cumulative hazard) (7 x 8
                              on the distinct times); at times (0.5, 4.5): the first equals the first time's, the second
                              exp(-(H3 + 0.5 (H4 - H3))); median / percentile(0.9) / expectation 8 each; the LR test's
                              degrees of freedom 2, p in [0, 1], statistic 2 (ll - ll_null)
  check_cox_options           [741] penalizer 0.1, l1_ratio 0.5, ties 'breslow' with strata (a, b) x 4, weights,
                              robust, fit_options max_steps 50: strata_ (a, b), baseline_hazard_ 7 x 2, a stratified
                              survival 8 wide; an unknown stratum refused; a fit with cluster ids runs
  check_cox_refusals          [743] baseline 'spline' without knots ("n_baseline_knots"), ties 'exact', entry = T ("before its duration"),
                              seven entries ("entry has"), strata twice ("constructor and to fit"), batch_mode 'yes',
                              show_progress True (ACCEPTED since lane w643: the fit must not refuse), a constant
                              column ("constant"), events 2 ("0 and 1"), fit_options
                              tolerance ("fit_options"), predict before fit ("not fitted")
  check_cox_entry_strata      [738] entry all 0 == no entry (params bits, ll); late entries change ll; strata by the
                              constructor == by the fit; batch_mode True == plain bits
  check_cox_devices           [737] on a GPU column, device 'gpu' and 'cpu' fits give the same params_,
                              variance_matrix_, baseline_cumulative_hazard_, score_ bits (stratified, robust)
  check_aj_attributes         [746] timeline_ [0, 1, 2, 3, 4]; cumulative_density_ [0, .25, .25, .5, .5]; variance_
                              5 with 3/64 and 1/16; confidence_interval_ 5 x 2 around 0.25; event_table_ 5 x 7 with
                              at risk [4, 4, 3, 2, 1] and cause-1 events [0, 1, 0, 1, 0]; event_of_interest_ 1;
                              label_ AJ_estimate; n_samples_ 4; reads at 2.5 -> .25, at (0.5, 10) -> (0, .5)
  check_aj_no_variance        [747] calculate_variance False, timeline (4, 0, 2.5): timeline_ [0, 2.5, 4]; variance_
                              and confidence_interval_ unset
  check_aj_refusals           [748] event_of_interest 3; a half code and a negative code ("whole numbers"); three
                              codes for four durations; a zero weight; a read before fit ("not fitted")
  check_cause_specific        [749] XCS: causes_ (1, 2); params_ and standard_errors_ 2 x 1; |params_| < 1e-9 (the
                              zero score); the CIFs at 1 .. 6 equal the hand values and CIF1 + CIF2 + S = 1 (1e-12);
                              X6 fit: |params_| > 0.1, far covariates give finite CIFs in [0, 1], summing to <= 1,
                              non-decreasing; event_of_interest 7 refused; no events refused ("no event")
  check_finegray_fit_predict  [751] params_ 1, variance_matrix_ 1 x 1, n_samples_ 6, n_rows_ >= 6,
                              event_of_interest_ 1; predict at (1, 7, 3) for two rows: 3 x 2 in [0, 1],
                              non-decreasing in sorted time
  check_finegray_refusals     [752] a zero duration ("positive"), event_of_interest 5, a constant covariate
                              ("FineGrayFitter"), predict before fit ("not fitted")
  check_aft_attributes        [744] Weibull 3, Exponential 2, LogNormal 3, LogLogistic 3 parameters: params_,
                              variance_matrix_, confidence_intervals_ shapes; converged_; n_samples_ 6, n_features_in_
                              1; AIC_ = -2 ll + 2 k; survival at (1, 3) in (0, 1]; cumulative hazard >= 0 and
                              non-decreasing; median and expectation 2 each
  check_aft_refusals          [745] zero duration ("positive"), l1_ratio, the exponential model's ancillary and
                              model_ancillary, ancillary 2.0, an initial_point of 2 for 3 values, events 2 ("0 and 1"), fit_options step ("fit_options"),
                              a 2-column query ("columns"), percentile p 1 ("(0, 1)"), predict before fit
  check_rsf_shapes            [754] unique_times_ ascending = the distinct event times; CHF and survival 7 x len;
                              survival in [0, 1], non-increasing; risk = the CHF row sums (1e-4)
  check_rsf_params            [755] get_params n_estimators 3, min_samples_leaf 4, max_features 'sqrt'; set_params
                              max_depth 3; an unknown parameter refused
  check_rsf_refit_device      [756] a refit the same bytes; device 'cpu' the default column's bytes
  check_rsf_refused_data      [757] a NaN time, all censored, predict before fit, a 2-column query, return_array False
                              (the unstructured y is a Python form: none here)
  check_rsf_refused_settings  [758] eight settings refused
  check_rsf_refit_and_clone   [759] a repeated call the same; set_params(random_state 5) and a refit == a fresh fit;
                              a clone's fit and the original freed: the clone predicts the fresh fit's bytes

Moderate: at most 80 rows; serial.
"""
from std.math import isfinite, nan
# The reference exp and log of the 1e-14 relations (the old tests' NumPy exp) are the C library's
# (checks/libm_ref.mojo): std.math's float64 exp is not that close (hazard_ratios_ and the survival function both
# failed 1e-14 against it on box run cpc1-0083), and the product's own portable exp would compare hazard_ratios_ with
# itself.
from checks.libm_ref import exp, log
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_new_refusal, pb_free, pb_fit_kw, pb_fit_kw_refusal, pb_fit_y2, pb_call,
    pb_call_kw, pb_call_refusal, pb_attr, pb_attr_texts, pb_attr_refusal, pb_param, pb_set_params,
    pb_set_params_refusal, pb_clone, pb_used, pb_field, f64s, det, fl, same_values, all_close, has_words, shown,
    same_texts, shown_texts,
)


# ---- Cox [737]-[739] [741]-[743]

def _cx() -> List[Float32]:
    var x: List[Float32] = [1.0, 0.3, 0.0, -0.2, 2.0, 0.5, 0.5, 0.1, 1.5, -0.4, 0.2, 0.0, 1.1, 0.8, 0.7, -0.6]
    return x^


def _ct() -> List[Float32]:
    var t: List[Float32] = [5.0, 3.0, 6.0, 2.0, 4.0, 8.0, 7.0, 1.0]
    return t^


def _ce() -> Kw:
    var kw = Kw()
    kw.put_array(String("event_observed"), fl(1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0), 0)
    return kw^


def _ab() -> List[String]:
    var g: List[String] = ["a", "b", "a", "b", "a", "b", "a", "b"]
    return g^


def _cox(kw_new: Kw, kw_fit: Kw) raises -> Int:
    var h = pb_new(String("CoxPHFitter"), kw_new)
    try:
        pb_fit_kw(h, _cx(), 8, 2, _ct(), kw_fit)
    except error:
        pb_free(h)
        raise error^
    return h


def check_cox_attributes() raises:
    var h = _cox(Kw(), _ce())
    try:
        var names: List[String] = ["params_", "hazard_ratios_", "standard_errors_", "norm_mean_", "norm_std_", "score_"]
        for k in range(6):  # small-loop(six arrays)
            require(len(pb_attr(h, names[k])) == 2, names[k] + " is not 2 long")
        var p = pb_attr(h, String("params_"))
        var hr = pb_attr(h, String("hazard_ratios_"))
        for i in range(2):  # small-loop(two covariates)
            require(abs(hr[i] - exp(p[i])) <= 1e-14 * exp(p[i]), "hazard_ratios_ is not exp(params_)")
        require(len(pb_attr(h, String("variance_matrix_"))) == 4, "variance_matrix_ is not 2 x 2")
        require(len(pb_attr(h, String("confidence_intervals_"))) == 4, "confidence_intervals_ is not 2 x 2")
        var u = pb_attr(h, String("baseline_timeline_"))
        require(same_values(u, fl(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)), "baseline_timeline_ " + shown(u))
        require(len(pb_attr(h, String("baseline_hazard_"))) == len(u), "baseline_hazard_ is not the timeline's length")
        var cum = pb_attr(h, String("baseline_cumulative_hazard_"))
        var surv = pb_attr(h, String("baseline_survival_"))
        for i in range(len(cum)):  # small-loop(eight times)
            if i > 0:
                require(cum[i] >= cum[i - 1], "baseline_cumulative_hazard_ decreases")
            require(abs(surv[i] - exp(-cum[i])) <= 1e-14 * max(exp(-cum[i]), 1e-300), "baseline_survival_ != exp(-H)")
        var c = pb_attr(h, String("concordance_index_"))[0]
        require(c >= 0.0 and c <= 1.0, "concordance_index_ " + String(c))
        require(pb_attr(h, String("converged_"))[0] != 0.0, "converged_ is not True")
        require(pb_attr(h, String("iterations_"))[0] >= 1.0, "iterations_ < 1")
        var ll = pb_attr(h, String("log_likelihood_"))[0]
        require(ll >= pb_attr(h, String("log_likelihood_null_"))[0], "log_likelihood_ below the null one")
        require(pb_attr(h, String("n_samples_"))[0] == 8.0, "n_samples_ is not 8")
        require(pb_attr(h, String("n_features_in_"))[0] == 2.0, "n_features_in_ is not 2")
        require(pb_attr(h, String("n_events_"))[0] == 6.0, "n_events_ is not 6")
        require(abs(pb_attr(h, String("AIC_partial_"))[0] - (-2.0 * ll + 4.0)) <= 1e-9, "AIC_partial_ != -2 ll + 4")
    finally:
        pb_free(h)


def _times(values: List[Float64]) -> Kw:
    var kw = Kw()
    kw.put_array(String("times"), values.copy(), 0)
    return kw^


def check_cox_predictions() raises:
    var h = _cox(Kw(), _ce())
    try:
        var x = _cx()
        var ph = f64s(pb_call(h, String("predict_partial_hazard"), x, 8, 2)[0])
        var lph = f64s(pb_call(h, String("predict_log_partial_hazard"), x, 8, 2)[0])
        for i in range(8):  # small-loop(eight rows)
            require(abs(log(ph[i]) - lph[i]) <= 1e-12 * abs(lph[i]) + 1e-14, "log(partial hazard) differs at " + String(i))
        var s = f64s(pb_call(h, String("predict_survival_function"), x, 8, 2)[0])
        var ch = f64s(pb_call(h, String("predict_cumulative_hazard"), x, 8, 2)[0])
        require(len(s) == 64 and len(ch) == 64, "survival / cumulative hazard are not 8 times x 8 rows")
        for i in range(64):  # small-loop(64 values)
            require(abs(s[i] - exp(-ch[i])) <= 1e-14 * max(exp(-ch[i]), 1e-300), "survival != exp(-H)")
        var s2 = f64s(pb_call_kw(h, String("predict_survival_function"), x, 8, 2, _times(fl(0.5, 4.5)))[0])
        require(len(s2) == 16, "survival at two times is not 2 x 8")
        for j in range(8):  # small-loop(eight rows)
            require(abs(s2[j] - s[j]) <= 1e-14 * s[j], "survival at 0.5 is not the first time's")
            var want = exp(-(ch[3 * 8 + j] + 0.5 * (ch[4 * 8 + j] - ch[3 * 8 + j])))
            require(abs(s2[8 + j] - want) <= 1e-12 * want, "survival at 4.5 is not the interpolated hazard's")
        require(len(f64s(pb_call(h, String("predict_median"), x, 8, 2)[0])) == 8, "median is not 8 long")
        var pkw = Kw()
        pkw.put_float(String("p"), 0.9)
        require(len(f64s(pb_call_kw(h, String("predict_percentile"), x, 8, 2, pkw)[0])) == 8, "percentile")
        require(len(f64s(pb_call(h, String("predict_expectation"), x, 8, 2)[0])) == 8, "expectation")
        var r = pb_call(h, String("log_likelihood_ratio_test"), List[Float32](), 0, 0)
        require(pb_field(r, String("degrees_of_freedom"))[0] == 2.0, "LR degrees of freedom is not 2")
        var pv = pb_field(r, String("p_value"))[0]
        require(pv >= 0.0 and pv <= 1.0, "LR p-value " + String(pv))
        var stat = 2.0 * (pb_attr(h, String("log_likelihood_"))[0] - pb_attr(h, String("log_likelihood_null_"))[0])
        require(abs(pb_field(r, String("test_statistic"))[0] - stat) <= 1e-9 * max(abs(stat), 1.0),
                "LR statistic is not 2 (ll - ll_null)")
    finally:
        pb_free(h)


def check_cox_options() raises:
    var kw_new = Kw()
    kw_new.put_float(String("penalizer"), 0.1)
    kw_new.put_float(String("l1_ratio"), 0.5)
    kw_new.put_text(String("ties"), String("breslow"))
    var kw_fit = _ce()
    kw_fit.put_texts(String("strata"), _ab())
    kw_fit.put_array(String("weights"), fl(1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0), 0)
    kw_fit.put_bool(String("robust"), True)
    var opts: List[String] = ["max_steps"]
    kw_fit.put_dict(String("fit_options"), opts, fl(50.0))
    var h = _cox(kw_new, kw_fit)
    try:
        var strata = pb_attr_texts(h, String("strata_"))
        var ab: List[String] = ["a", "b"]
        require(same_texts(strata, ab), "strata_ " + shown_texts(strata))
        require(len(pb_attr(h, String("baseline_hazard_"))) == 16, "baseline_hazard_ is not 8 times x 2 strata")
        var sk = Kw()
        sk.put_texts(String("strata"), _ab())
        var s = pb_call_kw(h, String("predict_survival_function"), _cx(), 8, 2, sk)
        require(len(f64s(s[0])) % 8 == 0, "a stratified survival is not 8 rows wide")
        var zk = Kw()
        var zs = List[String](length=8, fill=String("z"))
        zk.put_texts(String("strata"), zs)
        var said = String("")
        try:
            _ = pb_call_kw(h, String("predict_partial_hazard"), _cx(), 8, 2, zk)
        except error:
            said = String(error)
        require(said.byte_length() > 0, "an unknown stratum answered")
    finally:
        pb_free(h)
    var ckw = _ce()
    ckw.put_array(String("cluster"), fl(0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0), 0)
    var c = _cox(Kw(), ckw)
    pb_free(c)


def _cox_refusal(kw_new: Kw, x: List[Float32], kw_fit: Kw) raises -> String:
    var h = 0
    try:
        h = pb_new(String("CoxPHFitter"), kw_new)
    except error:
        return String(error)
    var said = pb_fit_kw_refusal(h, x, 8, 2, _ct(), kw_fit)
    pb_free(h)
    return said^


def check_cox_refusals() raises:
    var failures = Failures()
    failures.ran = 11
    for which in range(10):  # small-loop(ten fit refusals)
        var kw_new = Kw()
        var kw_fit = _ce()
        var x = _cx()
        var word = String("")
        if which == 0:
            kw_new.put_text(String("baseline_estimation_method"), String("spline"))
            word = "n_baseline_knots"
        elif which == 1:
            kw_new.put_text(String("ties"), String("exact"))
            word = "ties"
        elif which == 2:
            kw_fit.put_array(String("entry"), fl(5.0, 3.0, 6.0, 2.0, 4.0, 8.0, 7.0, 1.0), 0)
            word = "before its duration"
        elif which == 3:
            kw_fit.put_array(String("entry"), List[Float64](length=7, fill=0.0), 0)
            word = "entry has"
        elif which == 4:
            var g: List[String] = ["0", "1", "0", "1", "0", "1", "0", "1"]
            kw_new.put_texts(String("strata"), g)
            kw_fit.put_texts(String("strata"), g)
            word = "constructor and to fit"
        elif which == 5:
            kw_fit.put_text(String("batch_mode"), String("yes"))
            word = "batch_mode"
        elif which == 6:
            # lane w643 (2026-12-23, class C of docs/plans/refused_params_2026-12-23.tsv): show_progress=True is
            # accepted (it prints nothing and changes nothing): the fit must NOT refuse (word stays empty)
            kw_fit.put_bool(String("show_progress"), True)
        elif which == 7:
            for i in range(8):  # small-loop(eight rows)
                x[i * 2] = 1.0
                x[i * 2 + 1] = 0.0
            word = "constant"
        elif which == 8:
            kw_fit = Kw()
            kw_fit.put_array(String("event_observed"), List[Float64](length=8, fill=2.0), 0)
            word = "0 and 1"
        else:
            var opts: List[String] = ["tolerance"]
            kw_fit.put_dict(String("fit_options"), opts, fl(1.0))
            word = "fit_options"
        try:
            var said = _cox_refusal(kw_new, x, kw_fit)
            if word.byte_length() == 0:
                require(said.byte_length() == 0, "show_progress=True refused: '" + said + "'")
            else:
                require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word if word.byte_length() > 0 else String("show_progress"), error)
    try:
        var h = pb_new0(String("CoxPHFitter"))
        try:
            var said = pb_call_refusal(h, String("predict_partial_hazard"), _cx(), 8, 2)
            require(has_words(said, "not fitted"), "'" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("not fitted"), error)
    failures.raise_if_any(String("CoxPHFitter refusals"))


def check_cox_entry_strata() raises:
    var plain = _cox(Kw(), _ce())
    try:
        var zero_kw = _ce()
        zero_kw.put_array(String("entry"), List[Float64](length=8, fill=0.0), 0)
        var zero = _cox(Kw(), zero_kw)
        try:
            require(same_values(pb_attr(zero, String("params_")), pb_attr(plain, String("params_"))),
                    "entry 0 changed params_")
            require(pb_attr(zero, String("log_likelihood_"))[0] == pb_attr(plain, String("log_likelihood_"))[0],
                    "entry 0 changed log_likelihood_")
        finally:
            pb_free(zero)
        var late_kw = _ce()
        late_kw.put_array(String("entry"), fl(0.0, 0.0, 3.0, 0.0, 2.0, 0.0, 0.0, 0.0), 0)
        var late = _cox(Kw(), late_kw)
        try:
            require(pb_attr(late, String("log_likelihood_"))[0] != pb_attr(plain, String("log_likelihood_"))[0],
                    "late entries left log_likelihood_ unchanged")
        finally:
            pb_free(late)
        var fit_kw = _ce()
        fit_kw.put_texts(String("strata"), _ab())
        var by_fit = _cox(Kw(), fit_kw)
        var ctor_kw = Kw()
        ctor_kw.put_texts(String("strata"), _ab())
        var by_ctor = _cox(ctor_kw, _ce())
        try:
            require(same_values(pb_attr(by_ctor, String("params_")), pb_attr(by_fit, String("params_"))),
                    "strata by the constructor differ from strata by the fit")
            require(same_texts(pb_attr_texts(by_ctor, String("strata_")), pb_attr_texts(by_fit, String("strata_"))),
                    "strata_ differ")
        finally:
            pb_free(by_fit)
            pb_free(by_ctor)
        var batch_kw = _ce()
        batch_kw.put_bool(String("batch_mode"), True)
        var fixed = _cox(Kw(), batch_kw)
        try:
            require(same_values(pb_attr(fixed, String("params_")), pb_attr(plain, String("params_"))),
                    "batch_mode True changed params_")
        finally:
            pb_free(fixed)
    finally:
        pb_free(plain)


def check_cox_devices() raises:
    var probe = pb_new0(String("CoxPHFitter"))
    var gpu_column = pb_used(probe)[1] != 0
    pb_free(probe)
    if not gpu_column:
        return  # a CPU column: device='cpu' is the column itself (no second side to compare)
    var kw_fit = _ce()
    kw_fit.put_texts(String("strata"), _ab())
    kw_fit.put_bool(String("robust"), True)
    var ck = Kw()
    ck.put_text(String("device"), String("cpu"))
    var gk = Kw()
    gk.put_text(String("device"), String("gpu"))
    var cpu = _cox(ck, kw_fit)
    var gpu = _cox(gk, kw_fit)
    try:
        var names: List[String] = ["params_", "variance_matrix_", "baseline_cumulative_hazard_", "score_"]
        for k in range(4):  # small-loop(four attributes)
            require(same_values(pb_attr(gpu, names[k]), pb_attr(cpu, names[k])), names[k] + ": gpu and cpu differ")
    finally:
        pb_free(cpu)
        pb_free(gpu)


# ---- Aalen-Johansen [746]-[748]

def _dur() -> List[Float32]:
    var d: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    return d^


def _aj_kw(codes: List[Float64], eoi: Int) -> Kw:
    var kw = Kw()
    kw.put_array(String("event_observed"), codes.copy(), 0)
    kw.put_int(String("event_of_interest"), eoi)
    return kw^


def _aj(kw_new: Kw, kw_fit: Kw) raises -> Int:
    var h = pb_new(String("AalenJohansenFitter"), kw_new)
    try:
        pb_fit_kw(h, List[Float32](), 0, 0, _dur(), kw_fit)
    except error:
        pb_free(h)
        raise error^
    return h


def check_aj_attributes() raises:
    var h = _aj(Kw(), _aj_kw(fl(1.0, 2.0, 1.0, 0.0), 1))
    try:
        require(same_values(pb_attr(h, String("timeline_")), fl(0.0, 1.0, 2.0, 3.0, 4.0)), "timeline_")
        require(all_close(pb_attr(h, String("cumulative_density_")), fl(0.0, 0.25, 0.25, 0.5, 0.5), 1e-15),
                "cumulative_density_ " + shown(pb_attr(h, String("cumulative_density_"))))
        var v = pb_attr(h, String("variance_"))
        require(len(v) == 5, "variance_ is not 5 long")
        require(abs(v[1] - 3.0 / 64.0) <= 1e-12 * 3.0 / 64.0 and abs(v[3] - 1.0 / 16.0) <= 1e-12 / 16.0,
                "variance_ " + shown(v))
        var ci = pb_attr(h, String("confidence_interval_"))
        require(len(ci) == 10 and ci[2] < 0.25 and 0.25 < ci[3], "confidence_interval_ " + shown(ci))
        var table = pb_attr(h, String("event_table_"))
        require(len(table) == 35, "event_table_ is not 5 x 7")
        var at_risk = List[Float64]()
        var events = List[Float64]()
        for r in range(5):  # small-loop(five rows)
            at_risk.append(table[r * 7 + 6])
            events.append(table[r * 7 + 3])
        require(same_values(at_risk, fl(4.0, 4.0, 3.0, 2.0, 1.0)), "at risk " + shown(at_risk))
        require(same_values(events, fl(0.0, 1.0, 0.0, 1.0, 0.0)), "cause-1 events " + shown(events))
        require(pb_attr(h, String("event_of_interest_"))[0] == 1.0, "event_of_interest_ is not 1")
        var label = pb_attr_texts(h, String("label_"))
        require(len(label) > 0 and label[0] == "AJ_estimate", "label_ " + shown_texts(label))
        require(pb_attr(h, String("n_samples_"))[0] == 4.0, "n_samples_ is not 4")
        var at: List[Float32] = [2.5]
        require(abs(f64s(pb_call(h, String("cumulative_density_at_times"), at, 1, 1)[0])[0] - 0.25) <= 1e-14,
                "the read at 2.5 is not 0.25")
        var two: List[Float32] = [0.5, 10.0]
        require(all_close(f64s(pb_call(h, String("cumulative_density_at_times"), two, 2, 1)[0]), fl(0.0, 0.5), 1e-15),
                "the reads at 0.5 and 10")
    finally:
        pb_free(h)


def _unset(h: Int, name: String) raises -> Bool:
    var said = pb_attr_refusal(h, name)
    if said.byte_length() > 0:
        return True
    return len(pb_attr(h, name)) == 0


def check_aj_no_variance() raises:
    var kw_new = Kw()
    kw_new.put_bool(String("calculate_variance"), False)
    var kw_fit = _aj_kw(fl(1.0, 2.0, 1.0, 0.0), 2)
    kw_fit.put_array(String("timeline"), fl(4.0, 0.0, 2.5), 0)
    var h = _aj(kw_new, kw_fit)
    try:
        require(same_values(pb_attr(h, String("timeline_")), fl(0.0, 2.5, 4.0)), "timeline_")
        require(_unset(h, String("variance_")), "variance_ set with calculate_variance False")
        require(_unset(h, String("confidence_interval_")), "confidence_interval_ set with calculate_variance False")
    finally:
        pb_free(h)


def check_aj_refusals() raises:
    var failures = Failures()
    failures.ran = 6
    for which in range(5):  # small-loop(five fit refusals)
        var kw = Kw()
        var word = String("")
        if which == 0:
            kw = _aj_kw(fl(1.0, 2.0, 1.0, 0.0), 3)
            word = "event_of_interest"
        elif which == 1:
            kw = _aj_kw(fl(1.0, 0.5, 1.0, 0.0), 1)
            word = "whole numbers"
        elif which == 2:
            kw = _aj_kw(fl(1.0, -1.0, 1.0, 0.0), 1)
            word = "whole numbers"
        elif which == 3:
            kw = _aj_kw(fl(1.0, 2.0, 1.0), 1)
            word = ""
        else:
            kw = _aj_kw(fl(1.0, 2.0, 1.0, 0.0), 1)
            kw.put_array(String("weights"), fl(1.0, 0.0, 1.0, 1.0), 0)
            word = ""
        try:
            var h = pb_new0(String("AalenJohansenFitter"))
            var said = pb_fit_kw_refusal(h, List[Float32](), 0, 0, _dur(), kw)
            pb_free(h)
            require(said.byte_length() > 0 and has_words(said, word), "'" + said + "'")
        except error:
            failures.note(String(which), error)
    try:
        var h = pb_new0(String("AalenJohansenFitter"))
        try:
            var one: List[Float32] = [1.0]
            var said = pb_call_refusal(h, String("cumulative_density_at_times"), one, 1, 1)
            require(has_words(said, "not fitted"), "'" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("not fitted"), error)
    failures.raise_if_any(String("AalenJohansenFitter refusals"))


# ---- cause-specific Cox, Fine-Gray [749] [751] [752]

def _x6() -> List[Float32]:
    var x: List[Float32] = [0.1, 0.7, 0.3, 0.9, 0.5, 0.2]
    return x^


def _dur6() -> List[Float32]:
    var d: List[Float32] = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    return d^


def _codes6() -> List[Float64]:
    return fl(1.0, 2.0, 1.0, 0.0, 1.0, 2.0)


def _events(codes: List[Float64]) -> Kw:
    var kw = Kw()
    kw.put_array(String("event_observed"), codes.copy(), 0)
    return kw^


def check_cause_specific() raises:
    var xcs = List[Float32](capacity=12)
    var durcs = List[Float32](capacity=12)
    var codescs = List[Float64](capacity=12)
    var cyc = fl(1.0, 2.0, 0.0, 1.0, 2.0, 0.0)
    for i in range(12):  # small-loop(12 rows)
        xcs.append(Float32(1.0) if i % 2 == 0 else Float32(-1.0))
        durcs.append(Float32(1 + i // 2))
        codescs.append(cyc[i // 2])
    var cs = pb_new0(String("CauseSpecificCoxFitter"))
    var wide = pb_new0(String("CauseSpecificCoxFitter"))
    try:
        pb_fit_kw(cs, xcs, 12, 1, durcs, _events(codescs))
        require(same_values(pb_attr(cs, String("causes_")), fl(1.0, 2.0)), "causes_")
        var p = pb_attr(cs, String("params_"))
        require(len(p) == 2 and len(pb_attr(cs, String("standard_errors_"))) == 2, "params_ is not 2 x 1")
        require(abs(p[0]) < 1e-9 and abs(p[1]) < 1e-9, "params_ " + shown(p) + " at the zero score")
        var cif1_want = fl(0.15351827510938587, 0.15351827510938587, 0.15351827510938587, 0.34997359140441786,
                           0.34997359140441786, 0.34997359140441786)
        var cif2_want = fl(0.0, 0.1534411048041726, 0.1534411048041726, 0.1534411048041726, 0.34883219668338,
                           0.34883219668338)
        var surv = fl(0.8464817248906141, 0.6930406200864415, 0.6930406200864415, 0.4965853037914095,
                      0.30119421191220214, 0.30119421191220214)
        var head = List[Float32](capacity=2)
        head.append(xcs[0])
        head.append(xcs[1])
        var cifs = List[List[Float64]]()
        for e in range(1, 3):  # small-loop(two causes)
            var kw = _times(fl(1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
            kw.put_int(String("event_of_interest"), e)
            cifs.append(f64s(pb_call_kw(cs, String("predict_cumulative_incidence"), head, 2, 1, kw)[0]))
        for t in range(6):  # small-loop(six times)
            for j in range(2):  # small-loop(two subjects)
                var c1 = cifs[0][t * 2 + j]
                var c2 = cifs[1][t * 2 + j]
                require(abs(c1 - cif1_want[t]) <= 1e-9 * cif1_want[t] + 1e-12, "CIF1 at " + String(t + 1))
                require(abs(c2 - cif2_want[t]) <= 1e-9 * cif2_want[t] + 1e-12, "CIF2 at " + String(t + 1))
                require(abs(c1 + c2 + surv[t] - 1.0) <= 1e-12, "CIF1 + CIF2 + S != 1 at " + String(t + 1))
        var bad = _times(fl(1.0, 2.0))
        bad.put_int(String("event_of_interest"), 7)
        var said = String("")
        try:
            _ = pb_call_kw(cs, String("predict_cumulative_incidence"), head, 2, 1, bad)
        except error:
            said = String(error)
        require(has_words(said, "event_of_interest"), "event_of_interest 7: '" + said + "'")
        pb_fit_kw(wide, _x6(), 6, 1, _dur6(), _events(_codes6()))
        var wp = pb_attr(wide, String("params_"))
        require(abs(wp[0]) > 0.1 and abs(wp[1]) > 0.1, "the X6 params_ " + shown(wp))
        var far: List[Float32] = [-6.0, -2.0, 0.5, 3.0, 8.0]
        var w = List[List[Float64]]()
        for e in range(1, 3):  # small-loop(two causes)
            var kw = _times(fl(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0))
            kw.put_int(String("event_of_interest"), e)
            w.append(f64s(pb_call_kw(wide, String("predict_cumulative_incidence"), far, 5, 1, kw)[0]))
        for i in range(40):  # small-loop(8 times x 5 rows)
            require(isfinite(w[0][i]) and isfinite(w[1][i]), "a non-finite CIF")
            require(w[0][i] >= 0.0 and w[1][i] >= 0.0 and w[0][i] + w[1][i] <= 1.0, "a CIF outside [0, 1]")
            if i >= 5:
                require(w[0][i] >= w[0][i - 5] and w[1][i] >= w[1][i - 5], "a CIF decreases in time")
    finally:
        pb_free(cs)
        pb_free(wide)
    var none = pb_new0(String("CauseSpecificCoxFitter"))
    try:
        var said = pb_fit_kw_refusal(none, _x6(), 6, 1, _dur6(), _events(List[Float64](length=6, fill=0.0)))
        require(has_words(said, "no event"), "no events: '" + said + "'")
    finally:
        pb_free(none)


def _fg_kw(eoi: Int) -> Kw:
    var kw = _events(_codes6())
    kw.put_int(String("event_of_interest"), eoi)
    return kw^


def check_finegray_fit_predict() raises:
    var h = pb_new0(String("FineGrayFitter"))
    try:
        pb_fit_kw(h, _x6(), 6, 1, _dur6(), _fg_kw(1))
        require(len(pb_attr(h, String("params_"))) == 1, "params_ is not 1 long")
        require(len(pb_attr(h, String("variance_matrix_"))) == 1, "variance_matrix_ is not 1 x 1")
        require(pb_attr(h, String("n_samples_"))[0] == 6.0, "n_samples_ is not 6")
        require(pb_attr(h, String("n_rows_"))[0] >= 6.0, "n_rows_ < 6")
        require(pb_attr(h, String("event_of_interest_"))[0] == 1.0, "event_of_interest_ is not 1")
        var two: List[Float32] = [0.1, 0.7]
        var cif = f64s(pb_call_kw(h, String("predict_cumulative_incidence"), two, 2, 1, _times(fl(1.0, 7.0, 3.0)))[0])
        require(len(cif) == 6, "the CIF is not 3 x 2")
        for i in range(6):  # small-loop(six values)
            require(cif[i] >= 0.0 and cif[i] <= 1.0, "a CIF outside [0, 1]")
        for j in range(2):  # small-loop(two rows)
            require(cif[j] <= cif[2 + j] and cif[2 + j] <= cif[4 + j], "the CIF is not non-decreasing in sorted time")
    finally:
        pb_free(h)


def check_finegray_refusals() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        var d: List[Float32] = [0.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        var h = pb_new0(String("FineGrayFitter"))
        var said = pb_fit_kw_refusal(h, _x6(), 6, 1, d, _fg_kw(1))
        pb_free(h)
        require(has_words(said, "positive"), "'" + said + "'")
    except error:
        failures.note(String("zero duration"), error)
    try:
        var h = pb_new0(String("FineGrayFitter"))
        var said = pb_fit_kw_refusal(h, _x6(), 6, 1, _dur6(), _fg_kw(5))
        pb_free(h)
        require(has_words(said, "event_of_interest"), "'" + said + "'")
    except error:
        failures.note(String("event_of_interest 5"), error)
    try:
        var ones = List[Float32](length=6, fill=Float32(1.0))
        var h = pb_new0(String("FineGrayFitter"))
        var said = pb_fit_kw_refusal(h, ones, 6, 1, _dur6(), _fg_kw(1))
        pb_free(h)
        require(has_words(said, "FineGrayFitter"), "'" + said + "'")
    except error:
        failures.note(String("constant covariate"), error)
    try:
        var h = pb_new0(String("FineGrayFitter"))
        var said = String("")
        try:
            _ = pb_call(h, String("predict_cumulative_incidence"), _x6(), 6, 1)
        except error:
            said = String(error)
        pb_free(h)
        require(has_words(said, "not fitted"), "'" + said + "'")
    except error:
        failures.note(String("not fitted"), error)
    failures.raise_if_any(String("FineGrayFitter refusals"))


# ---- AFT [744] [745]

def check_aft_attributes() raises:
    var names: List[String] = ["WeibullAFTFitter", "ExponentialAFTFitter", "LogNormalAFTFitter", "LogLogisticAFTFitter"]
    var counts: List[Int] = [3, 2, 3, 3]
    var failures = Failures()
    failures.ran = 4
    for k in range(4):  # small-loop(four families)
        try:
            var h = pb_new0(names[k])
            try:
                var n = counts[k]
                pb_fit_kw(h, _x6(), 6, 1, _dur6(), _events(fl(1.0, 1.0, 0.0, 1.0, 1.0, 0.0)))
                require(len(pb_attr(h, String("params_"))) == n, "params_ is not " + String(n) + " long")
                require(len(pb_attr(h, String("variance_matrix_"))) == n * n, "variance_matrix_ shape")
                require(len(pb_attr(h, String("confidence_intervals_"))) == n * 2, "confidence_intervals_ shape")
                require(pb_attr(h, String("converged_"))[0] != 0.0, "converged_ is not True")
                require(pb_attr(h, String("n_samples_"))[0] == 6.0, "n_samples_ is not 6")
                require(pb_attr(h, String("n_features_in_"))[0] == 1.0, "n_features_in_ is not 1")
                var ll = pb_attr(h, String("log_likelihood_"))[0]
                require(abs(pb_attr(h, String("AIC_"))[0] - (-2.0 * ll + 2.0 * Float64(n))) <= 1e-9, "AIC_")
                var two: List[Float32] = [0.1, 0.7]
                var s = f64s(pb_call_kw(h, String("predict_survival_function"), two, 2, 1, _times(fl(1.0, 3.0)))[0])
                require(len(s) == 4, "survival is not 2 x 2")
                for i in range(4):  # small-loop(four values)
                    require(s[i] > 0.0 and s[i] <= 1.0, "survival outside (0, 1]")
                var c = f64s(pb_call_kw(h, String("predict_cumulative_hazard"), two, 2, 1, _times(fl(1.0, 3.0)))[0])
                require(len(c) == 4, "cumulative hazard is not 2 x 2")
                for j in range(2):  # small-loop(two rows)
                    require(c[j] >= 0.0 and c[j] <= c[2 + j], "cumulative hazard negative or decreasing")
                require(len(f64s(pb_call(h, String("predict_median"), two, 2, 1)[0])) == 2, "median")
                require(len(f64s(pb_call(h, String("predict_expectation"), two, 2, 1)[0])) == 2, "expectation")
            finally:
                pb_free(h)
        except error:
            failures.note(names[k], error)
    failures.raise_if_any(String("AFT attributes"))


def check_aft_refusals() raises:
    var failures = Failures()
    failures.ran = 10
    for which in range(8):  # small-loop(eight fit refusals)
        var name = String("WeibullAFTFitter")
        var kw_new = Kw()
        var kw_fit = Kw()
        var d = _dur6()
        var word = String("")
        if which == 0:
            d[0] = 0.0
            word = "positive"
        elif which == 1:
            kw_new.put_float(String("l1_ratio"), 0.5)
            word = "l1_ratio"
        elif which == 2:
            name = "ExponentialAFTFitter"
            kw_fit.put_bool(String("ancillary"), True)
            word = "no ancillary parameter"
        elif which == 3:
            name = "ExponentialAFTFitter"
            kw_new.put_bool(String("model_ancillary"), True)
            word = "no ancillary parameter"
        elif which == 4:
            kw_fit.put_float(String("ancillary"), 2.0)
            word = "ancillary must be"
        elif which == 5:
            kw_fit.put_numbers(String("initial_point"), fl(0.0, 0.0))
            word = "initial_point must hold 3 values"
        elif which == 6:
            kw_fit.put_array(String("event_observed"), fl(2.0, 1.0, 1.0, 1.0, 1.0, 1.0), 0)
            word = "0 and 1"
        else:
            var opts: List[String] = ["step"]
            kw_fit.put_dict(String("fit_options"), opts, fl(1.0))
            word = "fit_options"
        try:
            var h = 0
            var said = String("")
            try:
                h = pb_new(name, kw_new)
            except error:
                said = String(error)
            if h != 0:
                said = pb_fit_kw_refusal(h, _x6(), 6, 1, d, kw_fit)
                pb_free(h)
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word, error)
    try:
        var h = pb_new0(String("WeibullAFTFitter"))
        try:
            pb_fit_kw(h, _x6(), 6, 1, _dur6(), Kw())
            var wide: List[Float32] = [0.1, 0.2]
            require(has_words(pb_call_refusal(h, String("predict_median"), wide, 1, 2), "columns"), "a 2-column query")
            var p = Kw()
            p.put_float(String("p"), 1.0)
            var said = String("")
            try:
                _ = pb_call_kw(h, String("predict_percentile"), _x6(), 6, 1, p)
            except error:
                said = String(error)
            require(has_words(said, "(0, 1)"), "percentile p 1: '" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("fitted refusals"), error)
    try:
        var h = pb_new0(String("WeibullAFTFitter"))
        try:
            require(has_words(pb_call_refusal(h, String("predict_median"), _x6(), 6, 1), "not fitted"), "before fit")
        finally:
            pb_free(h)
    except error:
        failures.note(String("not fitted"), error)
    failures.raise_if_any(String("AFT refusals"))


# ---- random survival forest [754]-[759]

def _rsf_x(n: Int) -> List[Float32]:
    var x = List[Float32](capacity=n * 3)
    for i in range(n * 3):  # small-loop(fixture cells)
        x.append(Float32(det(i, 0)))
    return x^


def _rsf_y(n: Int) -> List[Float32]:
    """(event, time) per row: time = round(1 + 9 u / (1.5 + x0), 1) >= 0.1, event when another spread value < 0.4."""
    var x = _rsf_x(n)
    var y = List[Float32](capacity=n * 2)
    for i in range(n):  # small-loop(fixture rows)
        var u = (det(i, 5) + 1.0) / 2.0
        var t = 1.0 + 9.0 * u / (1.5 + Float64(x[i * 3]))
        t = Float64(Int(t * 10.0 + 0.5)) / 10.0
        y.append(Float32(1.0) if det(i, 6) < 0.4 else Float32(0.0))
        y.append(Float32(max(t, 0.1)))
    return y^


def _rsf(kw: Kw, n: Int) raises -> Int:
    var h = pb_new(String("RandomSurvivalForest"), kw)
    try:
        pb_fit_y2(h, _rsf_x(n), n, 3, _rsf_y(n), 2)
    except error:
        pb_free(h)
        raise error^
    return h


def _rsf_kw(n_estimators: Int, seed: Int) -> Kw:
    var kw = Kw()
    kw.put_int(String("n_estimators"), n_estimators)
    kw.put_int(String("n_bins"), 16)
    kw.put_int(String("random_state"), seed)
    return kw^


def check_rsf_shapes() raises:
    var kw = _rsf_kw(5, 1)
    kw.put_int(String("max_depth"), 4)
    var h = _rsf(kw, 80)
    try:
        require(pb_attr(h, String("n_features_in_"))[0] == 3.0, "n_features_in_ is not 3")
        var times = pb_attr(h, String("unique_times_"))
        var y = _rsf_y(80)
        var want = List[Float64]()
        for i in range(80):  # small-loop(80 rows)
            if y[i * 2] == 1.0:
                var t = Float64(y[i * 2 + 1])
                var seen = False
                for k in range(len(want)):  # small-loop(distinct times)
                    if want[k] == t:
                        seen = True
                if not seen:
                    want.append(t)
        for i in range(len(want)):  # small-loop(insertion sort)
            var j = i
            while j > 0 and want[j - 1] > want[j]:
                var tmp = want[j]
                want[j] = want[j - 1]
                want[j - 1] = tmp
                j -= 1
        require(same_values(times, want), "unique_times_ is not the sorted distinct event times")
        var head = List[Float32](capacity=21)
        var x = _rsf_x(80)
        for i in range(21):  # small-loop(seven rows)
            head.append(x[i])
        var m = len(times)
        var chf = f64s(pb_call(h, String("predict_cumulative_hazard_function"), head, 7, 3)[0])
        var surv = f64s(pb_call(h, String("predict_survival_function"), head, 7, 3)[0])
        var risk = f64s(pb_call(h, String("predict"), head, 7, 3)[0])
        require(len(chf) == 7 * m and len(surv) == 7 * m and len(risk) == 7, "prediction shapes")
        for r in range(7):  # small-loop(seven rows)
            var total = 0.0
            for k in range(m):
                var s = surv[r * m + k]
                require(s >= 0.0 and s <= 1.0, "survival outside [0, 1]")
                if k > 0:
                    require(s <= surv[r * m + k - 1], "survival increases")
                total += chf[r * m + k]
            require(abs(risk[r] - total) <= 1e-4 * max(abs(total), 1.0), "risk is not the CHF row sum")
    finally:
        pb_free(h)


def check_rsf_params() raises:
    var kw = Kw()
    kw.put_int(String("n_estimators"), 3)
    kw.put_int(String("min_samples_leaf"), 4)
    var h = pb_new(String("RandomSurvivalForest"), kw)
    try:
        require(pb_param(h, String("n_estimators")).number == 3.0, "n_estimators")
        require(pb_param(h, String("min_samples_leaf")).number == 4.0, "min_samples_leaf")
        require(pb_param(h, String("max_features")).text == "sqrt", "max_features is not 'sqrt'")
        var md = Kw()
        md.put_int(String("max_depth"), 3)
        pb_set_params(h, md)
        require(pb_param(h, String("max_depth")).number == 3.0, "set_params max_depth not read back")
        var bad = Kw()
        bad.put_int(String("nonsense"), 1)
        require(pb_set_params_refusal(h, bad).byte_length() > 0, "an unknown parameter was set")
    finally:
        pb_free(h)


def check_rsf_refit_device() raises:
    var a = _rsf(_rsf_kw(4, 3), 80)
    var b = _rsf(_rsf_kw(4, 3), 80)
    var ckw = _rsf_kw(4, 3)
    ckw.put_text(String("device"), String("cpu"))
    var c = _rsf(ckw, 80)
    try:
        var x = _rsf_x(80)
        var pa = f64s(pb_call(a, String("predict"), x, 80, 3)[0])
        require(same_values(f64s(pb_call(b, String("predict"), x, 80, 3)[0]), pa), "a refit differs")
        require(same_values(f64s(pb_call(c, String("predict"), x, 80, 3)[0]), pa), "device 'cpu' differs")
    finally:
        pb_free(a)
        pb_free(b)
        pb_free(c)


def check_rsf_refused_data() raises:
    var failures = Failures()
    failures.ran = 4
    var x = _rsf_x(40)
    try:
        var y = _rsf_y(40)
        y[1] = nan[DType.float32]()
        var h = pb_new0(String("RandomSurvivalForest"))
        var said = String("")
        try:
            pb_fit_y2(h, x, 40, 3, y, 2)
        except error:
            said = String(error)
        pb_free(h)
        require(said.byte_length() > 0, "a NaN time fitted")
    except error:
        failures.note(String("NaN time"), error)
    try:
        var y = _rsf_y(40)
        for i in range(40):  # small-loop(40 rows)
            y[i * 2] = 0.0
        var h = pb_new0(String("RandomSurvivalForest"))
        var said = String("")
        try:
            pb_fit_y2(h, x, 40, 3, y, 2)
        except error:
            said = String(error)
        pb_free(h)
        require(said.byte_length() > 0, "all censored fitted")
    except error:
        failures.note(String("all censored"), error)
    try:
        var h = pb_new0(String("RandomSurvivalForest"))
        try:
            require(pb_call_refusal(h, String("predict"), x, 40, 3).byte_length() > 0, "predict before fit answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("not fitted"), error)
    try:
        var kw = Kw()
        kw.put_int(String("n_estimators"), 2)
        kw.put_int(String("n_bins"), 8)
        var h = _rsf(kw, 40)
        try:
            var narrow = List[Float32](capacity=80)
            for i in range(40):  # small-loop(40 rows)
                narrow.append(x[i * 3])
                narrow.append(x[i * 3 + 1])
            require(pb_call_refusal(h, String("predict"), narrow, 40, 2).byte_length() > 0, "a 2-column query")
            var ra = Kw()
            ra.put_bool(String("return_array"), False)
            var said = String("")
            try:
                _ = pb_call_kw(h, String("predict_survival_function"), x, 40, 3, ra)
            except error:
                said = String(error)
            require(said.byte_length() > 0, "return_array False answered")
        finally:
            pb_free(h)
    except error:
        failures.note(String("fitted refusals"), error)
    failures.raise_if_any(String("RSF refused data"))


def check_rsf_refused_settings() raises:
    var failures = Failures()
    failures.ran = 8
    for which in range(8):  # small-loop(eight settings)
        var kw = Kw()
        if which == 0:
            kw.put_int(String("n_estimators"), 0)
        elif which == 1:
            kw.put_int(String("min_samples_split"), 1)
        elif which == 2:
            kw.put_int(String("min_samples_leaf"), 0)
        elif which == 3:
            kw.put_int(String("n_bins"), 1)
        elif which == 4:
            kw.put_text(String("max_features"), String("cube"))
        elif which == 5:
            kw.put_float(String("max_features"), 1.5)
        elif which == 6:
            kw.put_float(String("max_samples"), 0.0)
        else:
            kw.put_int(String("random_state"), -1)
        try:
            var said = String("")
            var h = 0
            try:
                h = pb_new(String("RandomSurvivalForest"), kw)
                pb_fit_y2(h, _rsf_x(40), 40, 3, _rsf_y(40), 2)
            except error:
                said = String(error)
            if h != 0:
                pb_free(h)
            require(has_words(said, "ValueError"), "'" + said + "'")
        except error:
            failures.note(kw.keys[0], error)
    failures.raise_if_any(String("RSF refused settings"))


def check_rsf_refit_and_clone() raises:
    var x = _rsf_x(80)
    var a = _rsf(_rsf_kw(4, 3), 80)
    var fresh = _rsf(_rsf_kw(4, 5), 80)
    var b = 0
    try:
        var first = f64s(pb_call(a, String("predict_survival_function"), x, 80, 3)[0])
        require(same_values(f64s(pb_call(a, String("predict_survival_function"), x, 80, 3)[0]), first),
                "a repeated call differs")
        var rs = Kw()
        rs.put_int(String("random_state"), 5)
        pb_set_params(a, rs)
        pb_fit_y2(a, x, 80, 3, _rsf_y(80), 2)
        var want = f64s(pb_call(fresh, String("predict"), x, 80, 3)[0])
        require(same_values(f64s(pb_call(a, String("predict"), x, 80, 3)[0]), want),
                "set_params(random_state=5) and a refit is not a fresh fit")
        b = pb_clone(a)
        pb_fit_y2(b, x, 80, 3, _rsf_y(80), 2)
        pb_free(a)
        a = 0
        require(same_values(f64s(pb_call(b, String("predict"), x, 80, 3)[0]), want),
                "the clone, its original freed, predicts other bytes")
    finally:
        if a != 0:
            pb_free(a)
        if b != 0:
            pb_free(b)
        pb_free(fresh)


def run_checks() raises:
    var failures = Failures()
    failures.ran = 20
    try:
        check_cox_attributes()
    except error:
        failures.note(String("cox_attributes"), error)
    try:
        check_cox_predictions()
    except error:
        failures.note(String("cox_predictions"), error)
    try:
        check_cox_options()
    except error:
        failures.note(String("cox_options"), error)
    try:
        check_cox_refusals()
    except error:
        failures.note(String("cox_refusals"), error)
    try:
        check_cox_entry_strata()
    except error:
        failures.note(String("cox_entry_strata"), error)
    try:
        check_cox_devices()
    except error:
        failures.note(String("cox_devices"), error)
    try:
        check_aj_attributes()
    except error:
        failures.note(String("aj_attributes"), error)
    try:
        check_aj_no_variance()
    except error:
        failures.note(String("aj_no_variance"), error)
    try:
        check_aj_refusals()
    except error:
        failures.note(String("aj_refusals"), error)
    try:
        check_cause_specific()
    except error:
        failures.note(String("cause_specific"), error)
    try:
        check_finegray_fit_predict()
    except error:
        failures.note(String("finegray_fit_predict"), error)
    try:
        check_finegray_refusals()
    except error:
        failures.note(String("finegray_refusals"), error)
    try:
        check_aft_attributes()
    except error:
        failures.note(String("aft_attributes"), error)
    try:
        check_aft_refusals()
    except error:
        failures.note(String("aft_refusals"), error)
    try:
        check_rsf_shapes()
    except error:
        failures.note(String("rsf_shapes"), error)
    try:
        check_rsf_params()
    except error:
        failures.note(String("rsf_params"), error)
    try:
        check_rsf_refit_device()
    except error:
        failures.note(String("rsf_refit_device"), error)
    try:
        check_rsf_refused_data()
    except error:
        failures.note(String("rsf_refused_data"), error)
    try:
        check_rsf_refused_settings()
    except error:
        failures.note(String("rsf_refused_settings"), error)
    try:
        check_rsf_refit_and_clone()
    except error:
        failures.note(String("rsf_refit_and_clone"), error)
    failures.raise_if_any(String("parity_b survival2"))


def test_cox_attributes() raises:
    check_cox_attributes()


def test_cox_predictions() raises:
    check_cox_predictions()


def test_cox_options() raises:
    check_cox_options()


def test_cox_refusals() raises:
    check_cox_refusals()


def test_cox_entry_strata() raises:
    check_cox_entry_strata()


def test_cox_devices() raises:
    check_cox_devices()


def test_aj_attributes() raises:
    check_aj_attributes()


def test_aj_no_variance() raises:
    check_aj_no_variance()


def test_aj_refusals() raises:
    check_aj_refusals()


def test_cause_specific() raises:
    check_cause_specific()


def test_finegray_fit_predict() raises:
    check_finegray_fit_predict()


def test_finegray_refusals() raises:
    check_finegray_refusals()


def test_aft_attributes() raises:
    check_aft_attributes()


def test_aft_refusals() raises:
    check_aft_refusals()


def test_rsf_shapes() raises:
    check_rsf_shapes()


def test_rsf_params() raises:
    check_rsf_params()


def test_rsf_refit_device() raises:
    check_rsf_refit_device()


def test_rsf_refused_data() raises:
    check_rsf_refused_data()


def test_rsf_refused_settings() raises:
    check_rsf_refused_settings()


def test_rsf_refit_and_clone() raises:
    check_rsf_refit_and_clone()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
