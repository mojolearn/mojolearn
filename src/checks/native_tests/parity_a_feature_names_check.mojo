# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The feature-name notices of a later call (core/admission_feature_names.mojo `feature_names_call_notice`), natively.

Ported (audit parity-tests E, chunk 4) from the old package's
bindings/mojolearn/tests/test_native_caller_frame.py
`test_host_feature_warning_preserves_attribution_without_frame_callbacks` (last at e8b04101e1^): a model fitted with
feature names and called with an X that has none warns "X does not have valid feature names, but <Class> was fitted
with feature names". Its Python half (the warning's class and the user's line it is attributed to) is the Python
adapter's and has no check here (no new Python tests, 2026-12-09).

Cases (independent, across the host cores):
  0 fitted with names, called without: the "was fitted with feature names" words, for Lasso, ElasticNet and KMeans
  1 fitted without names, called with: the "was fitted without feature names" words
  2 an unfitted state: no notice
  3 a positional method (inverse_transform, solve): no notice
  4 names on both sides, or on neither: no notice
  5 a fit kept by name (FEATURE_NAMES_BY_NAME, R's convention): no notice either way
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.admission_feature_names import feature_names_call_notice, FEATURE_NAMES_EXACT, FEATURE_NAMES_BY_NAME


def _notice_case(which: Int) raises:
    var names: List[String] = ["0", "1", "2"]
    var none = List[String]()
    var exact = FEATURE_NAMES_EXACT
    if which == 0:
        var estimators: List[String] = ["Lasso", "ElasticNet", "KMeans"]
        for i in range(len(estimators)):  # small-loop(three estimator names of one case)
            var got = feature_names_call_notice(names, exact, 0, exact, True, estimators[i], "predict")
            var want = "X does not have valid feature names, but " + estimators[i] + " was fitted with feature names"
            require(got == want, "fitted with names, called without: " + got)
    elif which == 1:
        var got = feature_names_call_notice(none, exact, 3, exact, True, "Lasso", "predict")
        require(got == "X has feature names, but Lasso was fitted without feature names",
                "fitted without names, called with: " + got)
    elif which == 2:
        require(feature_names_call_notice(names, exact, 0, exact, False, "Lasso", "predict") == "",
                "an unfitted state gave a notice")
        require(feature_names_call_notice(none, exact, 3, exact, False, "Lasso", "predict") == "",
                "an unfitted state gave a notice (names on the call)")
    elif which == 3:
        var methods: List[String] = ["inverse_transform", "solve"]
        for i in range(len(methods)):  # small-loop(two positional methods)
            require(feature_names_call_notice(names, exact, 0, exact, True, "PCA", methods[i]) == "",
                    "a positional method gave a notice: " + methods[i])
            require(feature_names_call_notice(none, exact, 3, exact, True, "PCA", methods[i]) == "",
                    "a positional method gave a notice (names on the call): " + methods[i])
    elif which == 4:
        require(feature_names_call_notice(names, exact, 3, exact, True, "Lasso", "predict") == "",
                "names on both sides gave a notice")
        require(feature_names_call_notice(none, exact, 0, exact, True, "Lasso", "predict") == "",
                "names on neither side gave a notice")
    else:
        var by_name = FEATURE_NAMES_BY_NAME
        require(feature_names_call_notice(names, by_name, 0, exact, True, "Lasso", "predict") == "",
                "a fit kept by name warned on a call without names")
        require(feature_names_call_notice(none, exact, 3, by_name, True, "Lasso", "predict") == "",
                "a call named by name warned on a fit without names")


def test_feature_name_notices() raises:
    check_cases("feature_name_notices", 6, _notice_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
