# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w11-checks-capi, 2026-12-12): was checks/native_tests/parity_b_defaults_suite.mojo and its wrapper
# parity_b_defaults_check.mojo, which compiled the core in; the steps are native.parity_b_common's over the built C
# library (tests/native/parity_b_common.mojo), same cases, same assertions and words.
"""CONSTRUCTOR DEFAULTS AS get_params ANSWERS THEM (lane checks-b, 2026-12-09): the old tests' default-value rows with
no successor check (parity-audit-E chunks 5-8: test_survival.py test_defaults, test_survival_cox
test_defaults_and_parameters, test_survx_boundary.py test_defaults, test_radius_estimators
test_parameters_match_scikit_learn, test_scrublet test_params_round_trip), read through the core's get_params
(core/member_host_params.mojo `member_host_param_value`) of a state made by name with no values. The reference is the
old test's literal (the reference library's documented default):

  KaplanMeierFitter        alpha 0.05, label None, ci_transform 'log-log', device None
  CoxPHFitter              alpha 0.05, baseline_estimation_method 'breslow', penalizer 0.0, strata None, l1_ratio 0.0,
                           n_baseline_knots None, knots None, breakpoints None, ties 'efron', device None
  AalenJohansenFitter      alpha 0.05, jitter_level 0.0001, seed None, calculate_variance True, device None
  FineGrayFitter           penalizer 0.0, l1_ratio 0.0, ties 'breslow', alpha 0.05
  CauseSpecificCoxFitter   ties 'efron'
  the four AFT fitters     alpha 0.05, penalizer 0.0, l1_ratio 0.0, fit_intercept True, model_ancillary False, device
                           None
  RadiusNeighborsClassifier  radius 1.0, weights 'uniform', algorithm 'auto', leaf_size 30, p 2, metric 'minkowski',
                           outlier_label None, metric_params None, n_jobs None; RadiusNeighborsRegressor has no
                           outlier_label (KeyError); NearestNeighbors radius 1.0
  Scrublet                 sim_doublet_ratio 2.0; n_prin_comps=12 and threshold=0.3 kept as given; set_params
                           n_prin_comps=9 read back

Light: one construction per class; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_new0, pb_free, pb_param, pb_set_params
from mojo_api.capi_extern import SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL


struct _Expect(Movable):
    """The failing keys of one estimator's defaults."""
    var wrong: List[String]

    def __init__(out self):
        self.wrong = List[String]()

    def number(mut self, handle: Int, key: String, want: Float64) raises:
        var v = pb_param(handle, key)
        if v.kind == SCHEMA_VALUE_NONE or v.kind == SCHEMA_VALUE_TEXT or v.number != want:
            self.wrong.append(key + " is " + _shown(v.kind, v.number, v.text) + ", want " + String(want))

    def text(mut self, handle: Int, key: String, want: String) raises:
        var v = pb_param(handle, key)
        if v.kind != SCHEMA_VALUE_TEXT or v.text != want:
            self.wrong.append(key + " is " + _shown(v.kind, v.number, v.text) + ", want '" + want + "'")

    def none(mut self, handle: Int, key: String) raises:
        var v = pb_param(handle, key)
        if v.kind != SCHEMA_VALUE_NONE:
            self.wrong.append(key + " is " + _shown(v.kind, v.number, v.text) + ", want None")

    def boolean(mut self, handle: Int, key: String, want: Bool) raises:
        var v = pb_param(handle, key)
        if v.kind != SCHEMA_VALUE_BOOL or (v.number != 0.0) != want:
            self.wrong.append(key + " is " + _shown(v.kind, v.number, v.text) + ", want " + String(want))

    def raise_if_any(self, name: String) raises:
        if len(self.wrong) == 0:
            return
        var text = name + ":"
        for i in range(len(self.wrong)):  # small-loop(the failing keys)
            text += " " + self.wrong[i] + ";"
        raise Error(text)


def _shown(kind: Int, number: Float64, text: String) -> String:
    if kind == SCHEMA_VALUE_NONE:
        return String("None")
    if kind == SCHEMA_VALUE_TEXT:
        return "'" + text + "'"
    return String(number) + " (kind " + String(kind) + ")"


def check_survival_defaults() raises:
    var failures = Failures()
    failures.ran += 1
    try:
        var h = pb_new0(String("KaplanMeierFitter"))
        var e = _Expect()
        try:
            e.number(h, String("alpha"), 0.05)
            e.none(h, String("label"))
            e.text(h, String("ci_transform"), String("log-log"))
            e.none(h, String("device"))
        finally:
            pb_free(h)
        e.raise_if_any(String("KaplanMeierFitter"))
    except error:
        failures.note(String("KaplanMeierFitter"), error)
    failures.ran += 1
    try:
        var h = pb_new0(String("CoxPHFitter"))
        var e = _Expect()
        try:
            e.number(h, String("alpha"), 0.05)
            e.text(h, String("baseline_estimation_method"), String("breslow"))
            e.number(h, String("penalizer"), 0.0)
            e.none(h, String("strata"))
            e.number(h, String("l1_ratio"), 0.0)
            e.none(h, String("n_baseline_knots"))
            e.none(h, String("knots"))
            e.none(h, String("breakpoints"))
            e.text(h, String("ties"), String("efron"))
            e.none(h, String("device"))
        finally:
            pb_free(h)
        e.raise_if_any(String("CoxPHFitter"))
    except error:
        failures.note(String("CoxPHFitter"), error)
    failures.raise_if_any(String("survival defaults"))


def check_survx_defaults() raises:
    var failures = Failures()
    failures.ran += 1
    try:
        var h = pb_new0(String("AalenJohansenFitter"))
        var e = _Expect()
        try:
            e.number(h, String("alpha"), 0.05)
            e.number(h, String("jitter_level"), 0.0001)
            e.none(h, String("seed"))
            e.boolean(h, String("calculate_variance"), True)
            e.none(h, String("device"))
        finally:
            pb_free(h)
        e.raise_if_any(String("AalenJohansenFitter"))
    except error:
        failures.note(String("AalenJohansenFitter"), error)
    failures.ran += 1
    try:
        var h = pb_new0(String("FineGrayFitter"))
        var e = _Expect()
        try:
            e.number(h, String("penalizer"), 0.0)
            e.number(h, String("l1_ratio"), 0.0)
            e.text(h, String("ties"), String("breslow"))
            e.number(h, String("alpha"), 0.05)
        finally:
            pb_free(h)
        e.raise_if_any(String("FineGrayFitter"))
    except error:
        failures.note(String("FineGrayFitter"), error)
    failures.ran += 1
    try:
        var h = pb_new0(String("CauseSpecificCoxFitter"))
        var e = _Expect()
        try:
            e.text(h, String("ties"), String("efron"))
        finally:
            pb_free(h)
        e.raise_if_any(String("CauseSpecificCoxFitter"))
    except error:
        failures.note(String("CauseSpecificCoxFitter"), error)
    var aft: List[String] = [String("WeibullAFTFitter"), String("ExponentialAFTFitter"), String("LogNormalAFTFitter"),
                             String("LogLogisticAFTFitter")]
    for k in range(len(aft)):  # small-loop(four AFT fitters)
        failures.ran += 1
        try:
            var h = pb_new0(aft[k])
            var e = _Expect()
            try:
                e.number(h, String("alpha"), 0.05)
                e.number(h, String("penalizer"), 0.0)
                e.number(h, String("l1_ratio"), 0.0)
                e.boolean(h, String("fit_intercept"), True)
                e.boolean(h, String("model_ancillary"), False)
                e.none(h, String("device"))
            finally:
                pb_free(h)
            e.raise_if_any(aft[k])
        except error:
            failures.note(aft[k], error)
    failures.raise_if_any(String("survx defaults"))


def check_radius_defaults() raises:
    var h = pb_new0(String("RadiusNeighborsClassifier"))
    var e = _Expect()
    try:
        e.number(h, String("radius"), 1.0)
        e.text(h, String("weights"), String("uniform"))
        e.text(h, String("algorithm"), String("auto"))
        e.number(h, String("leaf_size"), 30.0)
        e.number(h, String("p"), 2.0)
        e.text(h, String("metric"), String("minkowski"))
        e.none(h, String("outlier_label"))
        e.none(h, String("metric_params"))
        e.none(h, String("n_jobs"))
    finally:
        pb_free(h)
    e.raise_if_any(String("RadiusNeighborsClassifier"))
    var r = pb_new0(String("RadiusNeighborsRegressor"))
    var said = String("")
    try:
        _ = pb_param(r, String("outlier_label"))
    except error:
        said = String(error)
    finally:
        pb_free(r)
    require(said.startswith("KeyError"), "RadiusNeighborsRegressor's get_params answered outlier_label ('" + said
            + "')")
    var nn = pb_new0(String("NearestNeighbors"))
    var e2 = _Expect()
    try:
        e2.number(nn, String("radius"), 1.0)
    finally:
        pb_free(nn)
    e2.raise_if_any(String("NearestNeighbors"))


def check_scrublet_params() raises:
    var kw = Kw()
    kw.put_int(String("n_prin_comps"), 12)
    kw.put_float(String("threshold"), 0.3)
    var h = pb_new(String("Scrublet"), kw)
    var e = _Expect()
    try:
        e.number(h, String("n_prin_comps"), 12.0)
        e.number(h, String("threshold"), 0.3)
        e.number(h, String("sim_doublet_ratio"), 2.0)
        var change = Kw()
        change.put_int(String("n_prin_comps"), 9)
        pb_set_params(h, change)
        e.number(h, String("n_prin_comps"), 9.0)
    finally:
        pb_free(h)
    e.raise_if_any(String("Scrublet"))


def run_checks() raises:
    var failures = Failures()
    failures.ran = 4
    try:
        check_survival_defaults()
    except error:
        failures.note(String("survival_defaults"), error)
    try:
        check_survx_defaults()
    except error:
        failures.note(String("survx_defaults"), error)
    try:
        check_radius_defaults()
    except error:
        failures.note(String("radius_defaults"), error)
    try:
        check_scrublet_params()
    except error:
        failures.note(String("scrublet_params"), error)
    failures.raise_if_any(String("parity_b defaults"))


def test_survival_defaults() raises:
    check_survival_defaults()


def test_survx_defaults() raises:
    check_survx_defaults()


def test_radius_defaults() raises:
    check_radius_defaults()


def test_scrublet_params() raises:
    check_scrublet_params()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
