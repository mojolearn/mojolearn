# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_survival_suite.mojo and its wrapper
# parity_b_survival_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""KAPLAN-MEIER AT THE CORE'S BOUNDARY (lane checks-b, 2026-12-09): the old test_survival.py rows with no successor
check (parity-audit-E chunk 5: test_fit_attributes' public attributes, test_reads, test_timeline_entry_weights_alpha,
test_refusals' KaplanMeierFitter rows), driven by name (checks/native_tests/parity_b_common.mojo). The kernels' values
are checks/native_tests/survival_check.mojo; these are the estimator's attributes, reads and refusals on the old test's
hand-computed fixture DUR = [1, 2, 2, 3, 5], EV = [1, 1, 0, 1, 0]:

  check_km_attributes   timeline_ [0, 1, 2, 3, 5]; survival_function_ [1, 0.8, 0.6, 0.3, 0.3]; cumulative_density_
                        [0, 0.2, 0.4, 0.7, 0.7]; event_table_ (5, 6) with at risk [5, 5, 4, 2, 1] and censored
                        [0, 0, 1, 0, 1]; median_survival_time_ 3; alpha_ 0.05; n_samples_ 5
  check_km_reads        survival_function_at_times [0.5, 2.5, 10] -> [1, 0.6, 0.3]; at 1.5 with interpolate=True 0.7;
                        cumulative_density_at_times 2.5 -> 0.4
  check_km_weights_timeline  weights [2, 1, 1] on [1, 2, 3] / [1, 1, 0] == the unweighted fit of [1, 1, 2, 3] /
                        [1, 1, 1, 0] (1e-14); timeline=[4, 0, 2.5] gives timeline_ [0, 2.5, 4] and survival [1, 0.6, 0.3]
  check_km_refusals     a NaN duration ("finite"), event_observed of another length ("event_observed"), a negative
                        weight ("positive"), an entry after its duration ("entry"), ci_transform='logit'
                        ("ci_transform"), alpha=1.5 ("alpha")

Light: five durations; serial.
"""
from std.math import nan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_new0, pb_free, pb_fit_kw, pb_fit_kw_refusal, pb_call, pb_call_kw, pb_attr, f64s,
    all_close, same_values, has_words, shown, fl,
)


def _dur() -> List[Float32]:
    var d: List[Float32] = [1.0, 2.0, 2.0, 3.0, 5.0]
    return d^


def _events() -> Kw:
    var kw = Kw()
    kw.put_array(String("event_observed"), fl(1.0, 1.0, 0.0, 1.0, 0.0), 0)
    return kw^


def check_km_attributes() raises:
    var h = pb_new0(String("KaplanMeierFitter"))
    try:
        pb_fit_kw(h, List[Float32](), 0, 0, _dur(), _events())
        var timeline = pb_attr(h, String("timeline_"))
        require(same_values(timeline, fl(0.0, 1.0, 2.0, 3.0, 5.0)), "timeline_ " + shown(timeline))
        var s = pb_attr(h, String("survival_function_"))
        require(all_close(s, fl(1.0, 0.8, 0.6, 0.3, 0.3), 1e-12), "survival_function_ " + shown(s))
        var c = pb_attr(h, String("cumulative_density_"))
        require(all_close(c, fl(0.0, 0.2, 0.4, 0.7, 0.7), 1e-12), "cumulative_density_ " + shown(c))
        var table = pb_attr(h, String("event_table_"))
        require(len(table) == 30, "event_table_ holds " + String(len(table)) + " values, want 5 x 6")
        var at_risk = List[Float64]()
        var censored = List[Float64]()
        for r in range(5):  # small-loop(five rows)
            at_risk.append(table[r * 6 + 5])
            censored.append(table[r * 6 + 3])
        require(same_values(at_risk, fl(5.0, 5.0, 4.0, 2.0, 1.0)), "at risk " + shown(at_risk))
        require(same_values(censored, fl(0.0, 0.0, 1.0, 0.0, 1.0)), "censored " + shown(censored))
        require(pb_attr(h, String("median_survival_time_"))[0] == 3.0, "median_survival_time_ is not 3")
        require(pb_attr(h, String("alpha_"))[0] == 0.05, "alpha_ is not 0.05")
        require(pb_attr(h, String("n_samples_"))[0] == 5.0, "n_samples_ is not 5")
    finally:
        pb_free(h)


def check_km_reads() raises:
    var h = pb_new0(String("KaplanMeierFitter"))
    try:
        pb_fit_kw(h, List[Float32](), 0, 0, _dur(), _events())
        var t: List[Float32] = [0.5, 2.5, 10.0]
        var s = f64s(pb_call(h, String("survival_function_at_times"), t, 3, 1)[0])
        require(all_close(s, fl(1.0, 0.6, 0.3), 1e-12), "survival_function_at_times " + shown(s))
        var mid: List[Float32] = [1.5]
        var interp = Kw()
        interp.put_bool(String("interpolate"), True)
        var si = f64s(pb_call_kw(h, String("survival_function_at_times"), mid, 1, 1, interp)[0])
        require(all_close(si, fl(0.7), 1e-12), "survival_function_at_times(1.5, interpolate=True) " + shown(si))
        var two: List[Float32] = [2.5]
        var cd = f64s(pb_call(h, String("cumulative_density_at_times"), two, 1, 1)[0])
        require(all_close(cd, fl(0.4), 1e-12), "cumulative_density_at_times(2.5) " + shown(cd))
    finally:
        pb_free(h)


def check_km_weights_timeline() raises:
    var w = pb_new0(String("KaplanMeierFitter"))
    var u = pb_new0(String("KaplanMeierFitter"))
    try:
        var wkw = Kw()
        wkw.put_array(String("event_observed"), fl(1.0, 1.0, 0.0), 0)
        wkw.put_array(String("weights"), fl(2.0, 1.0, 1.0), 0)
        var d3: List[Float32] = [1.0, 2.0, 3.0]
        pb_fit_kw(w, List[Float32](), 0, 0, d3, wkw)
        var ukw = Kw()
        ukw.put_array(String("event_observed"), fl(1.0, 1.0, 1.0, 0.0), 0)
        var d4: List[Float32] = [1.0, 1.0, 2.0, 3.0]
        pb_fit_kw(u, List[Float32](), 0, 0, d4, ukw)
        var sw = pb_attr(w, String("survival_function_"))
        var su = pb_attr(u, String("survival_function_"))
        require(all_close(sw, su, 1e-14), "weight 2 " + shown(sw) + " is not two copies " + shown(su))
    finally:
        pb_free(w)
        pb_free(u)
    var h = pb_new0(String("KaplanMeierFitter"))
    try:
        var kw = _events()
        kw.put_array(String("timeline"), fl(4.0, 0.0, 2.5), 0)
        pb_fit_kw(h, List[Float32](), 0, 0, _dur(), kw)
        var timeline = pb_attr(h, String("timeline_"))
        require(same_values(timeline, fl(0.0, 2.5, 4.0)), "timeline_ " + shown(timeline))
        var s = pb_attr(h, String("survival_function_"))
        require(all_close(s, fl(1.0, 0.6, 0.3), 1e-12), "survival_function_ on the given timeline " + shown(s))
    finally:
        pb_free(h)


def _km_refusal(kw_new: Kw, d: List[Float32], kw_fit: Kw) raises -> String:
    var h = 0
    try:
        h = pb_new(String("KaplanMeierFitter"), kw_new)
    except error:
        return String(error)
    var said = pb_fit_kw_refusal(h, List[Float32](), 0, 0, d, kw_fit)
    pb_free(h)
    return said^


def check_km_refusals() raises:
    var failures = Failures()
    var d2: List[Float32] = [1.0, 2.0]
    failures.ran = 6
    try:
        var dn: List[Float32] = [1.0, nan[DType.float32]()]
        var said = _km_refusal(Kw(), dn, Kw())
        require(has_words(said, "finite"), "'" + said + "'")
    except error:
        failures.note(String("a NaN duration"), error)
    try:
        var kw = Kw()
        kw.put_array(String("event_observed"), fl(1.0), 0)
        var said = _km_refusal(Kw(), d2, kw)
        require(has_words(said, "event_observed"), "'" + said + "'")
    except error:
        failures.note(String("event_observed of another length"), error)
    try:
        var kw = Kw()
        kw.put_array(String("weights"), fl(1.0, -1.0), 0)
        var said = _km_refusal(Kw(), d2, kw)
        require(has_words(said, "positive"), "'" + said + "'")
    except error:
        failures.note(String("a negative weight"), error)
    try:
        var kw = Kw()
        kw.put_array(String("entry"), fl(0.0, 3.0), 0)
        var said = _km_refusal(Kw(), d2, kw)
        require(has_words(said, "entry"), "'" + said + "'")
    except error:
        failures.note(String("an entry after its duration"), error)
    try:
        var kw = Kw()
        kw.put_text(String("ci_transform"), String("logit"))
        var said = _km_refusal(kw, d2, Kw())
        require(has_words(said, "ci_transform"), "'" + said + "'")
    except error:
        failures.note(String("ci_transform='logit'"), error)
    try:
        var kw = Kw()
        kw.put_float(String("alpha"), 1.5)
        var said = _km_refusal(kw, d2, Kw())
        require(has_words(said, "alpha"), "'" + said + "'")
    except error:
        failures.note(String("alpha=1.5"), error)
    failures.raise_if_any(String("KaplanMeierFitter refusals"))


def run_checks() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        check_km_attributes()
    except error:
        failures.note(String("km_attributes"), error)
    try:
        check_km_reads()
    except error:
        failures.note(String("km_reads"), error)
    try:
        check_km_weights_timeline()
    except error:
        failures.note(String("km_weights_timeline"), error)
    try:
        check_km_refusals()
    except error:
        failures.note(String("km_refusals"), error)
    failures.raise_if_any(String("parity_b survival"))


def test_km_attributes() raises:
    check_km_attributes()


def test_km_reads() raises:
    check_km_reads()


def test_km_weights_timeline() raises:
    check_km_weights_timeline()


def test_km_refusals() raises:
    check_km_refusals()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
