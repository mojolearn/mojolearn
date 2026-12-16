# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.model_selection.get_scorer_names
"""`get_scorer_names()` (core/msel_scorer_spec.mojo `msel_scorer_names`, the body core/msel_fn_entry.mojo answers it
with) against scikit-learn 1.9.1's sorted `sklearn.metrics.get_scorer_names()`, pinned offline, less its four
multilabel 'samples' averages (f1_samples, jaccard_samples, precision_samples, recall_samples), which the docstring
excludes: every name, in order; each listed name is known to `get_scorer` (`msel_scorer_known`) and the four samples
averages are not.

Moved from the old package's test (bindings/mojolearn/tests/test_public_model_selection_verifier_gaps.py
`SKLEARN_191_SCORER_NAMES`, lane oracle-G7b, last held at 838ad63a2e) by old-python-core r4 F (2026-12-08): the same
stored list. Host code, no device, a few dozen strings: one test, nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from model_selection.msel_scorer_spec import msel_scorer_names, msel_scorer_known


def _pinned() -> List[String]:
    var names: List[String] = [
        "accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy",
        "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance",
        "f1", "f1_macro", "f1_micro", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard",
        "jaccard_macro", "jaccard_micro", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score",
        "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error",
        "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance",
        "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error",
        "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error",
        "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro",
        "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_weighted", "roc_auc",
        "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy",
        "v_measure_score",
    ]
    return names^


def test_scorer_names_are_scikit_learns_without_the_samples_averages() raises:
    var got = msel_scorer_names()
    var want = _pinned()
    require(len(got) == len(want), "get_scorer_names has " + String(len(got)) + " names, scikit-learn 1.9.1 less the "
            + "samples averages " + String(len(want)))
    for i in range(len(want)):
        require(got[i] == want[i], "name " + String(i) + ": " + got[i] + " != " + want[i])
        require(msel_scorer_known(want[i]), want[i] + " is listed but get_scorer does not know it")
    var samples: List[String] = ["f1_samples", "jaccard_samples", "precision_samples", "recall_samples"]
    for i in range(len(samples)):
        require(not msel_scorer_known(samples[i]), samples[i] + " is a samples average: it must not be known")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
