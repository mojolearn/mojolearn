# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_nlme_suite.mojo and its wrapper
# parity_b_nlme_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""NONLINEAR MIXED EFFECTS AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_nlme_boundary.py (ids
136-144), test_nlme_gaps2_boundary.py (145-150) and test_nlme_saem_boundary.py (151-156) rows with no successor check,
driven by name: X holds the records' ID and TIME, y the DV, the record arrays (AMT, CMT, RATE, COV) are the fit's /
call's ARRAY keywords (core/schema/nlme.json). The numerical cases are checks/native_tests/nlme_check.mojo,
nlme_gaps2_check.mojo and nlme_saem_check.mojo; these are the estimator's attributes, identities, forms and refusals.

The old design: n subjects of five records at times 0, 1, 2, 4, 8, a 100 bolus at time 0; theta (2, 20), omega
(0.09, 0.04), sigma (0.01), max_iter 5 (8 for the gaps2 rows); data simulated by the model with a seed.

  check_fit_attributes        [136] simulate: NaN at the dose records, finite elsewhere; theta_ 2, omega_ 2 x 2, sigma_
                              1, eta_ 5 x 2, subject_ids_ 1..5, pred_ / ipred_ / iwres_ / cwres_ one per record, cwres_
                              NaN at the doses, n_subjects_ 5, n_observations_ 20; with m2ll = ofv_ + 20 log(2 pi):
                              loglik_ = -m2ll / 2, aic_ = m2ll + 2 * 5, bic_ = m2ll + 5 log 20 (1e-9); covariance_
                              5 x 5; predict one per record
  check_covariance_forms      [137] laplace fits (finite ofv_); 'sandwich', 'R', 'S', 'r,s': correlation_ p x p,
                              covariance_eigenvalues_ p; when covariance_ok_ the message is empty, the correlation's
                              diagonal 1 and the eigenvalues ascending, else "COVARIANCE STEP ABORTED" and theta_se_
                              NaN; covariance=False: empty message, NaN correlation_; 'sandwich' == 'r,s' bytes
  check_input_order           [138] float64-valued records and the reversed record order give the same theta_ bytes
                              and ipred_ in the caller's order (NaN equal)
  check_save_load_predicts    [139] the old pickle round trip in the core's form: a saved and loaded fit predicts the
                              same bytes
  check_predict_rules         [140] predict before fit refused ("fit"); kind='cwres' refused "kind"; an unseen
                              subject's ipred equals its pred
  check_record_refusals       [141] DV all NaN ("DV"), a TIME one record short ("TIME"), COV of 1 column for column
                              index 1 ("COV"); RATE -1 in a model without R1 names R1 and
                              record 0 (served with 'R1' in dose_parameters)
  check_refusals_by_name      [142] theta absent / of one value / negative, model, method 'imp', covariance_matrix
                              'RS', device 'tpu', error 'exponential', eta KA, omega not positive definite, two sigmas
                              for an additive error, covariate kind 'logistic'
  check_simulate_seed         [143] seed 4 twice the same, 5 different
  check_three_compartment     [144] three_compartment fits theta_ 6, eta_ 5 x 2; oral with laplace theta_ 7; refusals
                              "theta must have 6 values", "not a parameter of this model", "three_compartment_oral"
  check_combined_error_forms  [145] 'combined2' is 'combined' (same ofv_ and theta_); 'combined1' sigma_ 2, finite,
                              another ofv_
  check_gaps2_defaults        [146] the six fixed / bounds values default to None; parameterization 'clearance'
  check_fixed_theta_counts    [147] theta_fixed (0, 1): aic_ counts the four free parameters; gradient_ 5 long with 0
                              at the fixed entry
  check_omega_sigma_fixed     [148] sigma_fixed True holds 0.01 with NaN SE; a full OMEGA fixed whole is held
  check_parameterization      [149] parameterization 'rate' with eta (K, V) fits; rate_clearance oral simulates one
                              value per record
  check_gaps2_refusals        [150] error 'combined3' ("'combined1'"), dose_parameters TLAG / F1 twice / F1 with two
                              thetas, parameterization 'trans3', rate_clearance on two compartments, rate with eta CL,
                              theta_fixed of one value ("2 booleans"), sigma_fixed of two ("1 booleans")
  check_focei_ignores_saem    [151] a FOCEI fit with n_chains=0 runs and leaves history_ unset
  check_saem_attributes       [152] ofv_, ofv_lin_, loglik_is_, loglik_lin_ one value; loglik_ == loglik_is_; aic_ =
                              -2 loglik_ + 2 * 5; history_ 17 x 5; covariance_ and covariance_lin_ 5 x 5; se_lin_ 5;
                              cond_mean_eta_ and cond_var_eta_ 6 x 2, variances >= 0; n_iter_ 17; converged_
  check_saem_one_eta          [153] one eta, combined error, two chains, covariance=False: cond_mean_eta_ 6 x 1;
                              theta_se_ and se_lin_ all NaN
  check_saem_refusals         [154] fourteen settings refused naming them (n_chains 0 / True, n_exploratory 2.5,
                              no iterations, n_kernel_iter of two / zeros, target_acceptance, smoothing_alpha,
                              annealing_factor, rw_init, is_df, n_is_samples, n_fim_iter, seed -1)
  check_saem_defaults         [155] the nineteen SAEM parameters' defaults (get_params; keyword-only is a Python
                              signature property: no Mojo form)
  check_unknown_method        [156] method 'imp' refused naming 'saem'

Moderate: 25 to 40 records, a few iterations; serial.
"""
from std.math import isfinite, isnan, nan
from checks.libm_ref import log

comptime _TWO_PI = 6.283185307179586
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_NONE
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_fit_kw, pb_fit_kw_refusal, pb_call_kw, pb_attr, pb_attr_texts, pb_attr_refusal,
    pb_param, pb_state_save, pb_state_load, f64s, fl, same_values, has_words, shown,
)


def _x(n_sub: Int, id_shift: Float32 = 0.0) -> List[Float32]:
    """ID and TIME per record: subjects 1..n_sub, times 0, 1, 2, 4, 8."""
    var times: List[Float32] = [0.0, 1.0, 2.0, 4.0, 8.0]
    var x = List[Float32](capacity=n_sub * 10)
    for s in range(n_sub):  # small-loop(subjects)
        for k in range(5):  # small-loop(five records)
            x.append(Float32(s + 1) + id_shift)
            x.append(times[k])
    return x^


def _amt(n_sub: Int) -> List[Float64]:
    var a = List[Float64](capacity=n_sub * 5)
    for _ in range(n_sub):  # small-loop(subjects)
        for k in range(5):  # small-loop(five records)
            a.append(100.0 if k == 0 else 0.0)
    return a^


def _base(skip: String, max_iter: Int) -> Kw:
    """theta (2, 20), omega (0.09, 0.04), sigma (0.01), max_iter, each left out when named in `skip`."""
    var kw = Kw()
    if not has_words(skip, "theta"):
        kw.put_numbers(String("theta"), fl(2.0, 20.0))
    if not has_words(skip, "omega"):
        kw.put_numbers(String("omega"), fl(0.09, 0.04))
    if not has_words(skip, "sigma"):
        kw.put_numbers(String("sigma"), fl(0.01))
    if not has_words(skip, "max_iter"):
        kw.put_int(String("max_iter"), max_iter)
    return kw^


def _records(n_sub: Int) -> Kw:
    var kw = Kw()
    kw.put_array(String("AMT"), _amt(n_sub), 0)
    return kw^


def _simulate(h: Int, n_sub: Int, seed: Int) raises -> List[Float32]:
    var kw = _records(n_sub)
    kw.put_int(String("seed"), seed)
    var got = f64s(pb_call_kw(h, String("simulate"), _x(n_sub), n_sub * 5, 2, kw)[0])
    var dv = List[Float32](capacity=len(got))
    for i in range(len(got)):  # small-loop(records)
        dv.append(Float32(got[i]))
    return dv^


def _fit(h: Int, n_sub: Int, dv: List[Float32]) raises:
    pb_fit_kw(h, _x(n_sub), n_sub * 5, 2, dv, _records(n_sub))


def _predict(h: Int, n_sub: Int, kind: String) raises -> List[Float64]:
    var kw = _records(n_sub)
    if kind.byte_length() > 0:
        kw.put_text(String("kind"), kind)
    return f64s(pb_call_kw(h, String("predict"), _x(n_sub), n_sub * 5, 2, kw)[0])


def _made(kw: Kw) raises -> Int:
    return pb_new(String("NonlinearMixedEffects"), kw)


def _dose_rows_dv(n_sub: Int) -> List[Float32]:
    """DV 1 at observations, NaN at the doses (the old refusal tests' DV)."""
    var dv = List[Float32](capacity=n_sub * 5)
    for _ in range(n_sub):  # small-loop(subjects)
        for k in range(5):  # small-loop(five records)
            dv.append(Float32(1.0) if k > 0 else nan[DType.float32]())
    return dv^


def _fitted(n_sub: Int, extra: Kw, max_iter: Int, seed: Int) raises -> Int:
    """A model of the base values plus `extra`, fitted on its own simulation (seed)."""
    var kw = _base(String(""), max_iter)
    for i in range(len(extra.keys)):  # small-loop(a few values)
        kw.keys.append(extra.keys[i])
        kw.values.append(extra.values[i].copy())
    var h = _made(kw)
    try:
        _fit(h, n_sub, _simulate(h, n_sub, seed))
    except error:
        pb_free(h)
        raise error^
    return h


def check_fit_attributes() raises:
    var h = _made(_base(String(""), 5))
    try:
        var dv = _simulate(h, 5, 1)
        require(len(dv) == 25, "simulate holds " + String(len(dv)) + " values")
        for i in range(25):  # small-loop(25 records)
            if i % 5 == 0:
                require(isnan(dv[i]), "simulate is not NaN at dose record " + String(i))
            else:
                require(isfinite(dv[i]), "simulate is not finite at record " + String(i))
        _fit(h, 5, dv)
        require(len(pb_attr(h, String("theta_"))) == 2, "theta_ is not 2 long")
        require(len(pb_attr(h, String("omega_"))) == 4, "omega_ is not 2 x 2")
        require(len(pb_attr(h, String("sigma_"))) == 1, "sigma_ is not 1 long")
        require(len(pb_attr(h, String("eta_"))) == 10, "eta_ is not 5 x 2")
        require(same_values(pb_attr(h, String("subject_ids_")), fl(1.0, 2.0, 3.0, 4.0, 5.0)), "subject_ids_")
        var names: List[String] = ["pred_", "ipred_", "iwres_", "cwres_"]
        for k in range(4):  # small-loop(four arrays)
            require(len(pb_attr(h, names[k])) == 25, names[k] + " is not one per record")
        var cwres = pb_attr(h, String("cwres_"))
        for i in range(0, 25, 5):  # small-loop(five doses)
            require(isnan(cwres[i]), "cwres_ is not NaN at dose record " + String(i))
        require(pb_attr(h, String("n_subjects_"))[0] == 5.0, "n_subjects_ is not 5")
        require(pb_attr(h, String("n_observations_"))[0] == 20.0, "n_observations_ is not 20")
        var m2ll = pb_attr(h, String("ofv_"))[0] + 20.0 * log(_TWO_PI)
        require(abs(pb_attr(h, String("loglik_"))[0] + 0.5 * m2ll) <= 1e-9, "loglik_ != -m2ll / 2")
        require(abs(pb_attr(h, String("aic_"))[0] - (m2ll + 10.0)) <= 1e-9, "aic_ != m2ll + 2 * 5")
        require(abs(pb_attr(h, String("bic_"))[0] - (m2ll + 5.0 * log(20.0))) <= 1e-9, "bic_ != m2ll + 5 log 20")
        require(len(pb_attr(h, String("covariance_"))) == 25, "covariance_ is not 5 x 5")
        _ = pb_attr(h, String("converged_"))
        require(len(_predict(h, 5, String(""))) == 25, "predict is not one per record")
    finally:
        pb_free(h)


def check_covariance_forms() raises:
    var sim = _made(_base(String(""), 5))
    var dv = List[Float32]()
    try:
        dv = _simulate(sim, 8, 3)
    finally:
        pb_free(sim)
    var lap_kw = _base(String("max_iter"), 0)
    lap_kw.put_text(String("method"), String("laplace"))
    lap_kw.put_int(String("max_iter"), 20)
    var lap = _made(lap_kw)
    try:
        _fit(lap, 8, dv)
        require(isfinite(pb_attr(lap, String("ofv_"))[0]), "laplace ofv_ is not finite")
    finally:
        pb_free(lap)
    var forms: List[String] = ["sandwich", "R", "S", "r,s"]
    var sandwich = List[Float64]()
    for f in range(4):  # small-loop(four forms)
        var kw = _base(String("max_iter"), 0)
        kw.put_int(String("max_iter"), 20)
        kw.put_text(String("covariance_matrix"), forms[f])
        var h = _made(kw)
        try:
            _fit(h, 8, dv)
            var p = 5
            var corr = pb_attr(h, String("correlation_"))
            require(len(corr) == p * p, forms[f] + " correlation_ holds " + String(len(corr)))
            var eig = pb_attr(h, String("covariance_eigenvalues_"))
            require(len(eig) == p, forms[f] + " covariance_eigenvalues_ holds " + String(len(eig)))
            _ = pb_attr(h, String("condition_number_"))
            var message = pb_attr_texts(h, String("covariance_message_"))
            var text = String("")
            if len(message) > 0:
                text = message[0].copy()
            if pb_attr(h, String("covariance_ok_"))[0] != 0.0:
                require(text.byte_length() == 0, forms[f] + " message '" + text + "' with covariance_ok_")
                for i in range(p):  # small-loop(p diagonal entries)
                    require(abs(corr[i * (p + 1)] - 1.0) <= 1e-9, forms[f] + " correlation diagonal is not 1")
                for i in range(p - 1):  # small-loop(p eigenvalues)
                    require(eig[i + 1] >= eig[i], forms[f] + " eigenvalues are not ascending")
            else:
                require(has_words(text, "COVARIANCE STEP ABORTED"), forms[f] + " message '" + text + "'")
                var se = pb_attr(h, String("theta_se_"))
                for i in range(len(se)):  # small-loop(theta)
                    require(isnan(se[i]), forms[f] + " theta_se_ is not NaN after an aborted step")
            if f == 0:
                sandwich = pb_attr(h, String("covariance_"))
            elif f == 3:
                require(same_values(pb_attr(h, String("covariance_")), sandwich), "'r,s' is not 'sandwich' bytes")
        finally:
            pb_free(h)
    var off_kw = _base(String(""), 5)
    off_kw.put_bool(String("covariance"), False)
    var off = _made(off_kw)
    try:
        _fit(off, 8, dv)
        var message = pb_attr_texts(off, String("covariance_message_"))
        require(len(message) == 0 or message[0].byte_length() == 0, "covariance=False left a message")
        var corr = pb_attr(off, String("correlation_"))
        for i in range(len(corr)):  # small-loop(p x p)
            require(isnan(corr[i]), "covariance=False correlation_ is not NaN")
    finally:
        pb_free(off)


def check_input_order() raises:
    var sim = _made(_base(String(""), 5))
    var dv = List[Float32]()
    try:
        dv = _simulate(sim, 5, 2)
    finally:
        pb_free(sim)
    var a = _made(_base(String(""), 5))
    var b = _made(_base(String(""), 5))
    try:
        _fit(a, 5, dv)
        var x = _x(5)
        var amt = _amt(5)
        var rx = List[Float32](capacity=50)
        var rdv = List[Float32](capacity=25)
        var ramt = List[Float64](capacity=25)
        for i in range(24, -1, -1):  # small-loop(25 records, reversed)
            rx.append(x[i * 2])
            rx.append(x[i * 2 + 1])
            rdv.append(dv[i])
            ramt.append(amt[i])
        var kw = Kw()
        kw.put_array(String("AMT"), ramt^, 0)
        pb_fit_kw(b, rx, 25, 2, rdv, kw)
        require(same_values(pb_attr(a, String("theta_")), pb_attr(b, String("theta_"))),
                "the reversed records give other theta_ bytes")
        var ia = pb_attr(a, String("ipred_"))
        var ib = pb_attr(b, String("ipred_"))
        for i in range(25):  # small-loop(25 records)
            var u = ia[24 - i]
            var v = ib[i]
            require((isnan(u) and isnan(v)) or u == v, "ipred_ is not in the caller's order at " + String(i))
    finally:
        pb_free(a)
        pb_free(b)


def check_save_load_predicts() raises:
    var h = _fitted(5, Kw(), 5, 1)
    var loaded = 0
    try:
        loaded = pb_state_load(pb_state_save(h))  # the old test's pickle: the state blob
        require(same_values(_predict(loaded, 5, String("")), _predict(h, 5, String(""))),
                "the loaded fit predicts other bytes")
    finally:
        pb_free(h)
        if loaded != 0:
            pb_free(loaded)


def check_predict_rules() raises:
    var u = _made(_base(String(""), 5))
    try:
        var said = String("")
        try:
            _ = _predict(u, 5, String(""))
        except error:
            said = String(error)
        require(has_words(said, "fit"), "predict before fit: '" + said + "'")
    finally:
        pb_free(u)
    var h = _fitted(5, Kw(), 5, 1)
    try:
        var said = String("")
        try:
            _ = _predict(h, 5, String("cwres"))
        except error:
            said = String(error)
        require(has_words(said, "kind"), "kind='cwres': '" + said + "'")
        var x = _x(5, 98.0)  # every ID 99 and above: subjects the fit never saw
        var kw = _records(5)
        var ipred = f64s(pb_call_kw(h, String("predict"), x, 25, 2, kw)[0])
        kw.put_text(String("kind"), String("pred"))
        var pred = f64s(pb_call_kw(h, String("predict"), x, 25, 2, kw)[0])
        require(same_values(ipred, pred), "an unseen subject's ipred is not its pred")
    finally:
        pb_free(h)


def check_record_refusals() raises:
    var failures = Failures()
    failures.ran = 4
    var dv = _dose_rows_dv(5)
    try:
        var h = _made(_base(String(""), 5))
        try:
            var kw = _records(5)
            var rate = List[Float64](capacity=25)
            for i in range(25):  # small-loop(25 records)
                rate.append(-1.0 if i % 5 == 0 else 0.0)
            kw.put_array(String("RATE"), rate^, 0)
            var said = pb_fit_kw_refusal(h, _x(5), 25, 2, dv, kw)
            # RATE -1 is served since 98109530fb (NONMEM: the model's R1); a model without R1 is refused by name
            require(has_words(said, "infusion rate R1, which this model does not have (record 0)"), "'" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("RATE -1"), error)
    try:
        var h = _made(_base(String(""), 5))
        try:
            var nan_dv = List[Float32](length=25, fill=nan[DType.float32]())
            var said = pb_fit_kw_refusal(h, _x(5), 25, 2, nan_dv, _records(5))
            require(has_words(said, "DV"), "'" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("DV all NaN"), error)
    try:
        var h = _made(_base(String(""), 5))
        try:
            # TIME one record short: X keeps the IDs of 25 records but its TIME column is cut (24 rows of X, 25 of
            # DV and AMT: the record arrays' lengths disagree)
            var said = pb_fit_kw_refusal(h, _x(5), 24, 2, dv, _records(5))
            require(has_words(said, "TIME") or has_words(said, "DV") or has_words(said, "AMT"), "'" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("TIME length"), error)
    try:
        var kw = _base(String(""), 5)
        kw.put_text(String("covariates"), String("CL") + chr(31) + "1" + chr(31) + "power" + chr(31) + "70.0"
                    + chr(31) + "0.75")
        var h = _made(kw)
        try:
            var rec = _records(5)
            rec.put_array(String("COV"), List[Float64](length=25, fill=1.0), 1)
            var said = pb_fit_kw_refusal(h, _x(5), 25, 2, dv, rec)
            require(has_words(said, "COV"), "'" + said + "'")
        finally:
            pb_free(h)
    except error:
        failures.note(String("COV columns"), error)
    failures.raise_if_any(String("record refusals"))


def _refused(kw: Kw, n_sub: Int, dv: List[Float32], cov: Bool) raises -> String:
    var h = 0
    try:
        h = _made(kw)
    except error:
        return String(error)
    var rec = _records(n_sub)
    if cov:
        rec.put_array(String("COV"), List[Float64](length=n_sub * 5, fill=1.0), 1)
    var said = pb_fit_kw_refusal(h, _x(n_sub), n_sub * 5, 2, dv, rec)
    pb_free(h)
    return said^


def check_refusals_by_name() raises:
    var dv = _dose_rows_dv(5)
    var failures = Failures()
    failures.ran = 12
    for which in range(12):  # small-loop(twelve refusals)
        var kw = _base(String("theta") if which < 3 else String(""), 5)
        var word = String("")
        if which == 0:
            word = "theta"
        elif which == 1:
            kw.put_numbers(String("theta"), fl(2.0))
            word = "theta"
        elif which == 2:
            kw.put_numbers(String("theta"), fl(-1.0, 20.0))
            word = "positive"
        elif which == 3:
            kw.put_text(String("model"), String("three_compartment"))
            word = "model"
        elif which == 4:
            kw.put_text(String("method"), String("imp"))
            word = "method"
        elif which == 5:
            kw.put_text(String("covariance_matrix"), String("RS"))
            word = "covariance_matrix"
        elif which == 6:
            kw.put_text(String("device"), String("tpu"))
            word = "device"
        elif which == 7:
            kw.put_text(String("error"), String("exponential"))
            word = "error"
        elif which == 8:
            var ka: List[String] = ["KA"]
            kw.put_texts(String("eta"), ka)
            word = "KA"
        elif which == 9:
            kw = _base(String("omega"), 5)
            kw.put_array(String("omega"), fl(0.1, 0.2, 0.2, 0.1), 2)
            word = "positive definite"
        elif which == 10:
            kw = _base(String("sigma"), 5)
            kw.put_numbers(String("sigma"), fl(0.01, 0.01))
            word = "sigma"
        else:
            kw.put_text(String("covariates"), String("CL") + chr(31) + "0" + chr(31) + "logistic" + chr(31) + "70.0"
                        + chr(31) + "0.75")
            word = "kind"
        try:
            var said = _refused(kw, 5, dv, True)
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(String(which) + " (" + word + ")", error)
    failures.raise_if_any(String("NLME refusals by name"))


def check_simulate_seed() raises:
    var h = _made(_base(String(""), 5))
    try:
        var a = _simulate(h, 5, 4)
        var b = _simulate(h, 5, 4)
        var c = _simulate(h, 5, 5)
        var same = True
        var other = False
        for i in range(25):  # small-loop(25 records)
            if not (isnan(a[i]) and isnan(b[i])) and a[i] != b[i]:
                same = False
            if not (isnan(a[i]) and isnan(c[i])) and a[i] != c[i]:
                other = True
        require(same, "seed 4 twice differs")
        require(other, "seed 5 gives seed 4's draws")
    finally:
        pb_free(h)


def _th3() -> List[Float64]:
    return fl(2.0, 10.0, 3.0, 30.0, 0.5, 50.0)


def check_three_compartment() raises:
    var kw = _base(String("theta"), 5)
    kw.put_text(String("model"), String("three_compartment"))
    kw.put_numbers(String("theta"), _th3())
    var eta: List[String] = ["CL", "V1"]
    kw.put_texts(String("eta"), eta)
    var h = _made(kw)
    try:
        _fit(h, 5, _simulate(h, 5, 3))
        require(len(pb_attr(h, String("theta_"))) == 6, "three_compartment theta_ is not 6 long")
        require(len(pb_attr(h, String("eta_"))) == 10, "three_compartment eta_ is not 5 x 2")
    finally:
        pb_free(h)
    var okw = _base(String("theta"), 5)
    okw.put_text(String("model"), String("three_compartment_oral"))
    var th7 = fl(1.5)
    th7.extend(_th3())
    okw.put_numbers(String("theta"), th7^)
    var eta_o: List[String] = ["KA", "Q3"]
    okw.put_texts(String("eta"), eta_o)
    okw.put_text(String("method"), String("laplace"))
    okw.put_bool(String("covariance"), False)
    var o = _made(okw)
    try:
        var cmt = List[Float64](capacity=25)
        for i in range(25):  # small-loop(25 records)
            cmt.append(1.0 if i % 5 == 0 else 0.0)
        var rec = _records(5)
        rec.put_array(String("CMT"), cmt^, 0)
        var sim = rec.copy()
        sim.put_int(String("seed"), 4)
        var got = f64s(pb_call_kw(o, String("simulate"), _x(5), 25, 2, sim)[0])
        var dvo = List[Float32](capacity=25)
        for i in range(25):  # small-loop(25 records)
            dvo.append(Float32(got[i]))
        pb_fit_kw(o, _x(5), 25, 2, dvo, rec)
        require(len(pb_attr(o, String("theta_"))) == 7, "three_compartment_oral theta_ is not 7 long")
    finally:
        pb_free(o)
    var dv = _dose_rows_dv(5)
    var failures = Failures()
    failures.ran = 3
    for which in range(3):  # small-loop(three refusals)
        var r = _base(String("theta"), 5)
        var word = String("")
        if which == 0:
            r.put_text(String("model"), String("three_compartment"))
            r.put_numbers(String("theta"), fl(2.0, 20.0))
            word = "theta must have 6 values"
        elif which == 1:
            r.put_text(String("model"), String("three_compartment"))
            r.put_numbers(String("theta"), _th3())
            var q: List[String] = ["Q"]
            r.put_texts(String("eta"), q)
            word = "not a parameter of this model"
        else:
            r.put_text(String("model"), String("four_compartment"))
            r.put_numbers(String("theta"), fl(2.0, 20.0))
            word = "three_compartment_oral"
        try:
            var said = _refused(r, 5, dv, False)
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word, error)
    failures.raise_if_any(String("three compartment refusals"))


def check_combined_error_forms() raises:
    var sim = _made(_base(String(""), 8))
    var dv = List[Float32]()
    try:
        dv = _simulate(sim, 6, 3)
    finally:
        pb_free(sim)
    var forms: List[String] = ["combined", "combined2", "combined1"]
    var ofv = List[Float64]()
    var theta = List[List[Float64]]()
    for f in range(3):  # small-loop(three forms)
        var kw = _base(String("sigma"), 8)
        kw.put_text(String("error"), forms[f])
        kw.put_numbers(String("sigma"), fl(0.04, 0.01))
        var h = _made(kw)
        try:
            _fit(h, 6, dv)
            ofv.append(pb_attr(h, String("ofv_"))[0])
            theta.append(pb_attr(h, String("theta_")))
            if f == 2:
                require(len(pb_attr(h, String("sigma_"))) == 2, "combined1 sigma_ is not 2 long")
        finally:
            pb_free(h)
    require(ofv[0] == ofv[1] and same_values(theta[0], theta[1]), "'combined2' is not 'combined'")
    require(isfinite(ofv[2]) and ofv[2] != ofv[0], "'combined1' gives combined's ofv_ " + String(ofv[2]))


def check_gaps2_defaults() raises:
    var h = _made(_base(String(""), 8))
    try:
        var names: List[String] = [
            "theta_bounds", "theta_fixed", "covariate_bounds", "covariate_fixed", "omega_fixed", "sigma_fixed",
        ]
        for k in range(6):  # small-loop(six values)
            require(pb_param(h, names[k]).kind == SCHEMA_VALUE_NONE, names[k] + " is not None")
        require(pb_param(h, String("parameterization")).text == "clearance", "parameterization is not 'clearance'")
    finally:
        pb_free(h)


def check_fixed_theta_counts() raises:
    var extra = Kw()
    extra.put_numbers(String("theta_fixed"), fl(0.0, 1.0))
    var h = _fitted(6, extra, 8, 3)
    try:
        var n_obs = pb_attr(h, String("n_observations_"))[0]
        var m2ll = pb_attr(h, String("ofv_"))[0] + n_obs * log(_TWO_PI)
        require(abs(pb_attr(h, String("aic_"))[0] - (m2ll + 8.0)) <= 1e-9, "aic_ does not count 4 free parameters")
        var g = pb_attr(h, String("gradient_"))
        require(len(g) == 5 and g[1] == 0.0, "gradient_ " + shown(g))
    finally:
        pb_free(h)


def check_omega_sigma_fixed() raises:
    var extra = Kw()
    extra.put_bool(String("sigma_fixed"), True)
    var h = _fitted(6, extra, 8, 3)
    try:
        require(abs(pb_attr(h, String("sigma_"))[0] - 0.01) <= 1e-14, "sigma_ moved from 0.01")
        require(isnan(pb_attr(h, String("sigma_se_"))[0]), "a fixed sigma's SE is not NaN")
    finally:
        pb_free(h)
    var sim = _made(_base(String(""), 8))
    var dv = List[Float32]()
    try:
        dv = _simulate(sim, 6, 3)
    finally:
        pb_free(sim)
    var kw = _base(String("omega"), 8)
    kw.put_array(String("omega"), fl(0.09, 0.01, 0.01, 0.04), 2)
    kw.put_bool(String("omega_fixed"), True)
    var full = _made(kw)
    try:
        _fit(full, 6, dv)
        var o = pb_attr(full, String("omega_"))
        var want = fl(0.09, 0.01, 0.01, 0.04)
        for i in range(4):  # small-loop(2 x 2)
            require(abs(o[i] - want[i]) <= 1e-12 * want[i], "a whole fixed OMEGA moved: " + shown(o))
    finally:
        pb_free(full)


def check_parameterization() raises:
    var sim = _made(_base(String(""), 8))
    var dv = List[Float32]()
    try:
        dv = _simulate(sim, 6, 3)
    finally:
        pb_free(sim)
    var kw = _base(String("theta"), 8)
    kw.put_text(String("parameterization"), String("rate"))
    kw.put_numbers(String("theta"), fl(0.1, 20.0))
    var kv: List[String] = ["K", "V"]
    kw.put_texts(String("eta"), kv)
    var h = _made(kw)
    try:
        _fit(h, 6, dv)
        require(len(pb_attr(h, String("theta_"))) == 2, "rate theta_ is not 2 long")
        require(isfinite(pb_attr(h, String("ofv_"))[0]), "rate ofv_ is not finite")
    finally:
        pb_free(h)
    var okw = _base(String("theta,omega"), 8)
    okw.put_text(String("model"), String("one_compartment_oral"))
    okw.put_text(String("parameterization"), String("rate_clearance"))
    okw.put_numbers(String("theta"), fl(1.2, 0.1, 2.0))
    okw.put_numbers(String("omega"), fl(0.1, 0.1, 0.1))
    var k = _made(okw)
    try:
        require(len(_simulate(k, 6, 1)) == 30, "rate_clearance simulate is not one per record")
    finally:
        pb_free(k)


def check_gaps2_refusals() raises:
    var sim = _made(_base(String(""), 8))
    var dv = List[Float32]()
    try:
        dv = _simulate(sim, 6, 3)
    finally:
        pb_free(sim)
    var failures = Failures()
    failures.ran = 9
    for which in range(9):  # small-loop(nine refusals)
        var kw = _base(String(""), 8)
        var word = String("")
        if which == 0:
            kw.put_text(String("error"), String("combined3"))
            word = "'combined1'"
        elif which == 1:
            var t: List[String] = ["TLAG"]
            kw.put_texts(String("dose_parameters"), t)
            word = "'ALAG1', 'F1', 'R1' and 'D1'"  # R1 and D1 since ff23910521
        elif which == 2:
            var t: List[String] = ["F1", "f1"]
            kw.put_texts(String("dose_parameters"), t)
            word = "F1 twice"
        elif which == 3:
            var t: List[String] = ["F1"]
            kw.put_texts(String("dose_parameters"), t)
            word = "theta must have 3 values"
        elif which == 4:
            kw.put_text(String("parameterization"), String("trans3"))
            word = "parameterization must be"
        elif which == 5:
            kw = _base(String("theta,omega"), 8)
            kw.put_text(String("model"), String("two_compartment"))
            kw.put_numbers(String("theta"), fl(2.0, 10.0, 3.0, 30.0))
            kw.put_numbers(String("omega"), fl(0.1, 0.1))
            kw.put_text(String("parameterization"), String("rate_clearance"))
            word = "one-compartment"
        elif which == 6:
            kw.put_text(String("parameterization"), String("rate"))
            var cv: List[String] = ["CL", "V"]
            kw.put_texts(String("eta"), cv)
            word = "not a parameter of this model (K, V)"
        elif which == 7:
            kw.put_numbers(String("theta_fixed"), fl(1.0))
            word = "2 booleans"
        else:
            kw.put_numbers(String("sigma_fixed"), fl(1.0, 1.0))
            word = "1 booleans"
        try:
            var said = _refused(kw, 6, dv, False)
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(word, error)
    failures.raise_if_any(String("gaps2 refusals"))


# ---- SAEM [151]-[156]

def _saem_kw(skip: String) -> Kw:
    var kw = _base(String("max_iter"), 0)
    kw.put_text(String("method"), String("saem"))
    if not has_words(skip, "n_burn"):
        kw.put_int(String("n_burn"), 2)
    if not has_words(skip, "n_exploratory"):
        kw.put_int(String("n_exploratory"), 10)
    if not has_words(skip, "n_smoothing"):
        kw.put_int(String("n_smoothing"), 5)
    if not has_words(skip, "n_fim_iter"):
        kw.put_int(String("n_fim_iter"), 3)
    if not has_words(skip, "n_is_samples"):
        kw.put_int(String("n_is_samples"), 100)
    kw.put_int(String("optimization_iter"), 3)
    return kw^


def check_focei_ignores_saem() raises:
    var kw = _base(String("max_iter"), 0)
    kw.put_int(String("max_iter"), 3)
    kw.put_int(String("n_chains"), 0)
    var h = _made(kw)
    try:
        _fit(h, 6, _simulate(h, 6, 1))
        var unset = False
        try:
            unset = len(pb_attr(h, String("history_"))) == 0
        except:
            unset = True
        require(unset, "a FOCEI fit published history_")
    finally:
        pb_free(h)


def check_saem_attributes() raises:
    var h = _made(_saem_kw(String("")))
    try:
        _fit(h, 6, _simulate(h, 6, 1))
        var names: List[String] = ["ofv_", "ofv_lin_", "loglik_is_", "loglik_lin_"]
        for k in range(4):  # small-loop(four values)
            require(len(pb_attr(h, names[k])) == 1, names[k] + " is not one value")
        require(isfinite(pb_attr(h, String("ofv_"))[0]) and isfinite(pb_attr(h, String("loglik_is_"))[0]),
                "ofv_ or loglik_is_ is not finite")
        var ll = pb_attr(h, String("loglik_"))[0]
        require(ll == pb_attr(h, String("loglik_is_"))[0], "loglik_ != loglik_is_")
        require(abs(pb_attr(h, String("aic_"))[0] - (-2.0 * ll + 10.0)) <= 1e-9, "aic_ != -2 loglik_ + 2 * 5")
        require(len(pb_attr(h, String("history_"))) == 17 * 5, "history_ is not 17 x 5")
        require(len(pb_attr(h, String("covariance_"))) == 25, "covariance_ is not 5 x 5")
        require(len(pb_attr(h, String("covariance_lin_"))) == 25, "covariance_lin_ is not 5 x 5")
        require(len(pb_attr(h, String("se_lin_"))) == 5, "se_lin_ is not 5 long")
        _ = pb_attr(h, String("covariance_lin_ok_"))
        require(len(pb_attr(h, String("cond_mean_eta_"))) == 12, "cond_mean_eta_ is not 6 x 2")
        var var_eta = pb_attr(h, String("cond_var_eta_"))
        require(len(var_eta) == 12, "cond_var_eta_ is not 6 x 2")
        for i in range(12):  # small-loop(12 values)
            require(var_eta[i] >= 0.0, "a negative conditional variance")
        require(len(pb_attr(h, String("eta_"))) == 12, "eta_ is not 6 x 2")
        require(pb_attr(h, String("n_iter_"))[0] == 17.0, "n_iter_ is not 17")
        require(pb_attr(h, String("converged_"))[0] != 0.0, "converged_ is not True")
        require(len(_predict(h, 6, String(""))) == 30, "predict after SAEM is not one per record")
    finally:
        pb_free(h)


def check_saem_one_eta() raises:
    var kw = _base(String("omega,sigma,max_iter"), 0)
    kw.put_text(String("method"), String("saem"))
    kw.put_int(String("n_burn"), 2)
    kw.put_int(String("n_exploratory"), 10)
    kw.put_int(String("n_smoothing"), 5)
    kw.put_int(String("n_fim_iter"), 3)
    kw.put_int(String("n_is_samples"), 100)
    kw.put_int(String("optimization_iter"), 3)
    var cl: List[String] = ["CL"]
    kw.put_texts(String("eta"), cl)
    kw.put_numbers(String("omega"), fl(0.09))
    kw.put_numbers(String("sigma"), fl(0.01, 0.01))
    kw.put_text(String("error"), String("combined"))
    kw.put_int(String("n_chains"), 2)
    kw.put_bool(String("covariance"), False)
    var h = _made(kw)
    try:
        _fit(h, 6, _simulate(h, 6, 1))
        require(len(pb_attr(h, String("cond_mean_eta_"))) == 6, "cond_mean_eta_ is not 6 x 1")
        var se = pb_attr(h, String("theta_se_"))
        var lin = pb_attr(h, String("se_lin_"))
        for i in range(len(se)):  # small-loop(theta)
            require(isnan(se[i]), "theta_se_ is not NaN with covariance=False")
        for i in range(len(lin)):  # small-loop(parameters)
            require(isnan(lin[i]), "se_lin_ is not NaN with covariance=False")
    finally:
        pb_free(h)


def check_saem_refusals() raises:
    var dv = _dose_rows_dv(6)
    var failures = Failures()
    failures.ran = 14
    for which in range(14):  # small-loop(fourteen refusals)
        var kw = _saem_kw(String("n_exploratory,n_smoothing,n_fim_iter,n_is_samples"))
        var word = String("")
        if which != 2 and which != 3:
            kw.put_int(String("n_exploratory"), 10)
        if which != 3:
            kw.put_int(String("n_smoothing"), 5)
        if which != 12:
            kw.put_int(String("n_fim_iter"), 3)
        if which != 11:
            kw.put_int(String("n_is_samples"), 100)
        if which == 0:
            kw.put_int(String("n_chains"), 0)
            word = "n_chains"
        elif which == 1:
            kw.put_bool(String("n_chains"), True)
            word = "n_chains"
        elif which == 2:
            kw.put_float(String("n_exploratory"), 2.5)
            word = "n_exploratory"
        elif which == 3:
            kw.put_int(String("n_exploratory"), 0)
            kw.put_int(String("n_smoothing"), 0)
            word = "iteration"
        elif which == 4:
            kw.put_numbers(String("n_kernel_iter"), fl(1.0, 2.0))
            word = "n_kernel_iter"
        elif which == 5:
            kw.put_numbers(String("n_kernel_iter"), fl(0.0, 0.0, 0.0))
            word = "n_kernel_iter"
        elif which == 6:
            kw.put_float(String("target_acceptance"), 1.5)
            word = "target_acceptance"
        elif which == 7:
            kw.put_float(String("smoothing_alpha"), 0.0)
            word = "smoothing_alpha"
        elif which == 8:
            kw.put_float(String("annealing_factor"), 1.5)
            word = "annealing_factor"
        elif which == 9:
            kw.put_float(String("rw_init"), 0.0)
            word = "rw_init"
        elif which == 10:
            kw.put_int(String("is_df"), 0)
            word = "is_df"
        elif which == 11:
            kw.put_int(String("n_is_samples"), 0)
            word = "n_is_samples"
        elif which == 12:
            kw.put_int(String("n_fim_iter"), 0)
            word = "n_fim_iter"
        else:
            kw.put_int(String("seed"), -1)
            word = "seed"
        try:
            var said = _refused(kw, 6, dv, False)
            require(has_words(said, word), "'" + said + "'")
        except error:
            failures.note(String(which) + " (" + word + ")", error)
    failures.raise_if_any(String("SAEM refusals"))


def check_saem_defaults() raises:
    var h = _made(_base(String(""), 5))
    try:
        var ints: List[String] = [
            "n_burn", "n_exploratory", "n_smoothing", "n_chains", "optimization_iter", "n_fim_iter", "n_is_samples",
            "is_df", "seed",
        ]
        var int_values = fl(5.0, 300.0, 100.0, 1.0, 20.0, 200.0, 5000.0, 4.0, 23456.0)
        for k in range(len(ints)):  # small-loop(nine values)
            require(pb_param(h, ints[k]).number == int_values[k], ints[k] + " default " + String(pb_param(h, ints[k]).number))
        var floats: List[String] = [
            "exploratory_alpha", "smoothing_alpha", "annealing_factor", "target_acceptance", "rw_step", "rw_init",
            "optimization_tol",
        ]
        var float_values = fl(0.0, 1.0, 0.97, 0.4, 0.4, 0.5, 1e-4)
        for k in range(len(floats)):  # small-loop(seven values)
            require(pb_param(h, floats[k]).number == float_values[k], floats[k] + " default "
                    + String(pb_param(h, floats[k]).number))
        require(pb_param(h, String("simulated_annealing")).number == 1.0, "simulated_annealing is not True")
        require(pb_param(h, String("n_annealing")).kind == SCHEMA_VALUE_NONE, "n_annealing is not None")
        require(same_values(pb_param(h, String("n_kernel_iter")).numbers, fl(2.0, 2.0, 2.0)), "n_kernel_iter")
    finally:
        pb_free(h)


def check_unknown_method() raises:
    var kw = _base(String("max_iter"), 0)
    kw.put_text(String("method"), String("imp"))
    var said = _refused(kw, 6, _dose_rows_dv(6), False)
    require(has_words(said, "saem"), "method='imp': '" + said + "'")


def run_checks() raises:
    var failures = Failures()
    failures.ran = 21
    try:
        check_fit_attributes()
    except error:
        failures.note(String("fit_attributes"), error)
    try:
        check_covariance_forms()
    except error:
        failures.note(String("covariance_forms"), error)
    try:
        check_input_order()
    except error:
        failures.note(String("input_order"), error)
    try:
        check_save_load_predicts()
    except error:
        failures.note(String("save_load_predicts"), error)
    try:
        check_predict_rules()
    except error:
        failures.note(String("predict_rules"), error)
    try:
        check_record_refusals()
    except error:
        failures.note(String("record_refusals"), error)
    try:
        check_refusals_by_name()
    except error:
        failures.note(String("refusals_by_name"), error)
    try:
        check_simulate_seed()
    except error:
        failures.note(String("simulate_seed"), error)
    try:
        check_three_compartment()
    except error:
        failures.note(String("three_compartment"), error)
    try:
        check_combined_error_forms()
    except error:
        failures.note(String("combined_error_forms"), error)
    try:
        check_gaps2_defaults()
    except error:
        failures.note(String("gaps2_defaults"), error)
    try:
        check_fixed_theta_counts()
    except error:
        failures.note(String("fixed_theta_counts"), error)
    try:
        check_omega_sigma_fixed()
    except error:
        failures.note(String("omega_sigma_fixed"), error)
    try:
        check_parameterization()
    except error:
        failures.note(String("parameterization"), error)
    try:
        check_gaps2_refusals()
    except error:
        failures.note(String("gaps2_refusals"), error)
    try:
        check_focei_ignores_saem()
    except error:
        failures.note(String("focei_ignores_saem"), error)
    try:
        check_saem_attributes()
    except error:
        failures.note(String("saem_attributes"), error)
    try:
        check_saem_one_eta()
    except error:
        failures.note(String("saem_one_eta"), error)
    try:
        check_saem_refusals()
    except error:
        failures.note(String("saem_refusals"), error)
    try:
        check_saem_defaults()
    except error:
        failures.note(String("saem_defaults"), error)
    try:
        check_unknown_method()
    except error:
        failures.note(String("unknown_method"), error)
    failures.raise_if_any(String("parity_b nlme"))


def test_fit_attributes() raises:
    check_fit_attributes()


def test_covariance_forms() raises:
    check_covariance_forms()


def test_input_order() raises:
    check_input_order()


def test_save_load_predicts() raises:
    check_save_load_predicts()


def test_predict_rules() raises:
    check_predict_rules()


def test_record_refusals() raises:
    check_record_refusals()


def test_refusals_by_name() raises:
    check_refusals_by_name()


def test_simulate_seed() raises:
    check_simulate_seed()


def test_three_compartment() raises:
    check_three_compartment()


def test_combined_error_forms() raises:
    check_combined_error_forms()


def test_gaps2_defaults() raises:
    check_gaps2_defaults()


def test_fixed_theta_counts() raises:
    check_fixed_theta_counts()


def test_omega_sigma_fixed() raises:
    check_omega_sigma_fixed()


def test_parameterization() raises:
    check_parameterization()


def test_gaps2_refusals() raises:
    check_gaps2_refusals()


def test_focei_ignores_saem() raises:
    check_focei_ignores_saem()


def test_saem_attributes() raises:
    check_saem_attributes()


def test_saem_one_eta() raises:
    check_saem_one_eta()


def test_saem_refusals() raises:
    check_saem_refusals()


def test_saem_defaults() raises:
    check_saem_defaults()


def test_unknown_method() raises:
    check_unknown_method()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
