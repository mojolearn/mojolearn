# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 4): the public metrics boundary the old tests checked and no current file checks, through the
package under test (`mojolearn_capi`, the installed `mojolearn` when MOJOLEARN_LIB_DIR is unset).

Ported from bindings/mojolearn/tests at e8b04101e1^:
- test_fowlkes_mallows_score.py: two empty labelings score 0.0; the refusals of a length mismatch, a float label and
  a label beyond int32 (the core's words: src/core/schema/functions/metrics.json fowlkes_mallows_score
  `mismatch_text`, src/metrics/metrics_fn_labels.mojo `fn_i32_labels`; the 0.0 is src/metrics/metrics_fn_cluster.mojo
  `_cluster_pair`).
- test_metrics_boundary.py: `score` of Ridge / LinearRegression is a Python float in (0, 1], and a target of another
  length is refused in the core's words (src/glm/linear_score_run.mojo "different shapes").
- test_metrics_public_coverage_p1.py: every public metric refuses inputs whose lengths disagree (a ValueError, as
  scikit-learn's check_consistent_length), and a float32 score argument given as float64 is converted once: the
  result is the float32 call's, bit for bit.

Expected values are the literals the old tests asserted or invariants between two calls of the package; nothing is
computed with NumPy or scikit-learn. The inputs are small literal arrays.

PARALLEL PLAN: every test is independent (own inputs, no shared state, no file written), so `pytest -n <cores>`
splits the cases over every core."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import _runtime as rt  # noqa: E402

M = ml.metrics


def refused(call, words, kind=Exception):
    with pytest.raises(kind) as info:
        call()
    text = rt.core_text(info.value)
    assert words in text, text
    return info.value


# ---- fowlkes_mallows_score (old test_fowlkes_mallows_score.py)


def test_fowlkes_mallows_empty_is_zero_like_sklearn():
    got = M.fowlkes_mallows_score(np.zeros(0, np.int32), np.zeros(0, np.int32))
    assert float(got) == 0.0


def test_fowlkes_mallows_refusals():
    refused(lambda: M.fowlkes_mallows_score(np.asarray([0, 1, 1], np.int32), np.asarray([0, 1], np.int32)),
            "same length", ValueError)
    refused(lambda: M.fowlkes_mallows_score(np.asarray([0.5, 1.0]), np.asarray([0, 1], np.int32)),
            "integer label")
    refused(lambda: M.fowlkes_mallows_score(np.asarray([0, 1 << 40], np.int64), np.asarray([0, 1], np.int64)),
            "int32")


# ---- score of Ridge / LinearRegression (old test_metrics_boundary.py)

_X = np.asarray([[0.1, 0.9, 0.3], [0.4, 0.2, 0.8], [0.7, 0.5, 0.1], [0.2, 0.3, 0.6], [0.9, 0.8, 0.4],
                 [0.5, 0.1, 0.9], [0.3, 0.6, 0.2], [0.8, 0.4, 0.7], [0.6, 0.7, 0.5], [0.15, 0.25, 0.35]],
                dtype=np.float32)
# y = 1 * x0 + 2 * x1 + 3 * x2 plus a small literal noise
_Y = np.asarray([2.85, 3.26, 2.02, 2.63, 3.71, 3.48, 2.12, 3.72, 3.51, 1.73], dtype=np.float32)


@pytest.mark.parametrize("name", ["Ridge", "LinearRegression"])
def test_score_on_the_default_device_is_a_float(name):
    value = getattr(ml, name)().fit(_X, _Y).score(_X, _Y)
    assert type(value) is float and 0.0 < value <= 1.0


@pytest.mark.parametrize("name", ["Ridge", "LinearRegression"])
def test_score_refuses_a_target_of_another_length(name):
    model = getattr(ml, name)().fit(_X, _Y)
    refused(lambda: model.score(_X, _Y[:-1]), "different shapes")


# ---- every public metric (old test_metrics_public_coverage_p1.py)

_YT = np.asarray([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int32)
_YP = np.asarray([0, 1, 1, 0, 2, 2, 0, 1], dtype=np.int32)
_BT = np.asarray([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int32)
_BP = np.asarray([0, 1, 1, 1, 0, 0, 1, 0], dtype=np.int32)
_S = np.asarray([-0.5, 1.25, 0.25, 0.75, 1.5, -0.25, 0.5, 0.125], dtype=np.float32)
_PR = np.asarray([0.2, 0.8, 0.45, 0.7, 0.9, 0.3, 0.6, 0.5], dtype=np.float32)
_RT = np.asarray([1.0, 2.5, 0.75, 3.0, 1.5, 2.0, 0.625, 2.25], dtype=np.float32)
_RP = np.asarray([1.25, 2.0, 0.875, 2.75, 1.625, 2.375, 0.5, 2.0], dtype=np.float32)
_P = np.asarray([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5], [0.5, 0.25, 0.25],
                 [0.25, 0.5, 0.25], [0.25, 0.25, 0.5], [0.5, 0.25, 0.25], [0.25, 0.5, 0.25]], dtype=np.float32)
_XC = np.asarray([[0.0, 0.1, 0.2], [3.1, 3.0, 2.9], [6.0, 6.2, 5.9], [0.2, 0.0, 0.1],
                  [3.0, 3.2, 3.1], [6.1, 5.8, 6.0], [0.1, 0.2, 0.0], [2.9, 3.1, 3.0]], dtype=np.float32)
_ML = np.asarray([[1, 0, 1, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0],
                  [0, 0, 0, 1], [1, 0, 0, 1]], dtype=np.int32)
_MS = np.asarray([[0.9, 0.1, 0.6, 0.2], [0.3, 0.8, 0.1, 0.4], [0.7, 0.6, 0.2, 0.1], [0.2, 0.3, 0.9, 0.5],
                  [0.8, 0.2, 0.3, 0.1], [0.1, 0.7, 0.5, 0.3], [0.4, 0.2, 0.1, 0.6], [0.6, 0.3, 0.2, 0.7]],
                 dtype=np.float32)
_REL = np.asarray([[3, 2, 0, 1, 0, 2], [0, 1, 2, 3, 1, 0], [1, 0, 0, 2, 3, 1], [2, 2, 1, 0, 0, 3],
                   [0, 3, 1, 1, 2, 0]], dtype=np.float32)
_RS = np.asarray([[0.9, 0.5, 0.1, 0.4, 0.2, 0.6], [0.1, 0.3, 0.6, 0.9, 0.4, 0.2], [0.5, 0.2, 0.1, 0.7, 0.8, 0.3],
                  [0.6, 0.7, 0.4, 0.1, 0.2, 0.9], [0.2, 0.8, 0.3, 0.4, 0.6, 0.1]], dtype=np.float32)

LABELS = (_YT, _YP)
BINARY = (_BT, _BP)
SCORES = (_BT, _S)
PROBA = (_BT, _PR)
REGRESSION = (_RT, _RP)
CLUSTERS = (_XC, _YT)
RANKING = (_ML, _MS)
GAINS = (_REL, _RS)

CASES = {
    "adjusted_mutual_info_score": LABELS,
    "average_precision_score": SCORES,
    "balanced_accuracy_score": LABELS,
    "brier_score_loss": PROBA,
    "calinski_harabasz_score": CLUSTERS,
    "class_likelihood_ratios": BINARY,
    "classification_report": LABELS,
    "cohen_kappa_score": LABELS,
    "contingency_matrix": LABELS,
    "coverage_error": RANKING,
    "d2_absolute_error_score": REGRESSION,
    "d2_brier_score": PROBA,
    "d2_log_loss_score": (_YT, _P),
    "d2_pinball_score": REGRESSION,
    "d2_tweedie_score": REGRESSION,
    "davies_bouldin_score": CLUSTERS,
    "dcg_score": GAINS,
    "det_curve": SCORES,
    "explained_variance_score": REGRESSION,
    "fbeta_score": BINARY,
    "hamming_loss": LABELS,
    "hinge_loss": SCORES,
    "jaccard_score": BINARY,
    "label_ranking_average_precision_score": RANKING,
    "label_ranking_loss": RANKING,
    "matthews_corrcoef": LABELS,
    "max_error": REGRESSION,
    "mean_absolute_percentage_error": REGRESSION,
    "mean_gamma_deviance": REGRESSION,
    "mean_pinball_loss": REGRESSION,
    "mean_poisson_deviance": REGRESSION,
    "mean_squared_log_error": REGRESSION,
    "mean_tweedie_deviance": REGRESSION,
    "median_absolute_error": REGRESSION,
    "multilabel_confusion_matrix": LABELS,
    "ndcg_score": GAINS,
    "normalized_mutual_info_score": LABELS,
    "pair_confusion_matrix": LABELS,
    "precision_recall_fscore_support": LABELS,
    "roc_curve": SCORES,
    "root_mean_squared_log_error": REGRESSION,
    "top_k_accuracy_score": (_YT, _P),
    "zero_one_loss": LABELS,
}
KWARGS = {"fbeta_score": {"beta": 0.5}, "precision_recall_fscore_support": {"average": "macro"}}
# the metrics whose score or target argument is float32
FLOAT_SCORE = sorted(n for n, a in CASES.items() if a[1].dtype == np.float32)


@pytest.mark.parametrize("name", sorted(CASES))
def test_metric_refuses_length_mismatch(name):
    # the old test: pytest.raises(ValueError) for every metric (scikit-learn's check_consistent_length class)
    fn = getattr(M, name)
    first, second = CASES[name]
    with pytest.raises(ValueError):
        fn(first, second[:-1], **KWARGS.get(name, {}))


def _bytes(value):
    if isinstance(value, dict):
        return [(k, _bytes(value[k])) for k in sorted(value)]
    if isinstance(value, (tuple, list)):
        return [_bytes(v) for v in value]
    if isinstance(value, str):
        return value
    return np.asarray(value).tobytes()


@pytest.mark.parametrize("name", FLOAT_SCORE)
def test_metric_converts_float64_scores(name):
    # float64 scores are converted to float32 once at the boundary: the result is the float32 call's, bit for bit
    fn = getattr(M, name)
    first, second = CASES[name]
    wide_first = first.astype(np.float64) if first.dtype == np.float32 else first
    kw = KWARGS.get(name, {})
    assert _bytes(fn(wide_first, second.astype(np.float64), **kw)) == _bytes(fn(first, second, **kw))
