# Thresholds, calibration and scorers

`mojolearn.metrics` and `mojolearn.calibration` have scikit-learn's functions for choosing a decision threshold,
checking how well probabilities are calibrated, comparing two biclusterings and resolving a scoring argument, with
the references' names and arguments. The threshold functions use the same code as `roc_curve`, so the counts behind
every threshold are the ones the ROC curve is drawn from, on the CPU and on every GPU, with the same bits on each.

| Use | Names |
|---|---|
| The confusion matrix at every threshold | `metrics.confusion_matrix_at_thresholds` |
| A metric at every threshold | `metrics.metric_at_thresholds` |
| A reliability diagram's points | `calibration.calibration_curve` |
| The similarity of two sets of biclusters | `metrics.consensus_score` |
| The best one-to-one matching of a cost matrix | `optimize.linear_sum_assignment` |
| The scorer for an estimator and a scoring argument | `metrics.check_scoring` |

## The confusion matrix and a metric at every threshold

```python
import numpy as np
from mojolearn import metrics

y_true = np.array([0, 0, 1, 1])
y_score = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float32)
tns, fps, fns, tps, thresholds = metrics.confusion_matrix_at_thresholds(y_true, y_score)
print(tns, fps, fns, tps)      # [2. 1. 1. 0.] [0. 1. 1. 2.] [1. 1. 0. 0.] [1. 1. 2. 2.]

values, thresholds = metrics.metric_at_thresholds(y_true, y_score, "accuracy_score")
print(values)                  # [0.75 0.5  0.75 0.5 ]
values, _ = metrics.metric_at_thresholds(y_true, y_score, metrics.fbeta_score, metric_params={"beta": 2.0})
```

The thresholds are the distinct scores, largest first; a sample counts as predicted positive at a threshold when its
score is at or above it. `sample_weight` weights the counts. `pos_label` names the positive class of
`confusion_matrix_at_thresholds` (with more than two classes it must be given).

scikit-learn's `metric_at_thresholds` calls the function you pass. Here `metric_func` is the name of one of this
library's binary metrics, or that metric function itself: `accuracy_score`, `balanced_accuracy_score`,
`cohen_kappa_score`, `f1_score`, `fbeta_score`, `hamming_loss`, `jaccard_score`, `matthews_corrcoef`,
`precision_score`, `recall_score` or `zero_one_loss`. Every value is computed from the confusion counts at its
threshold. The module's other metrics, and any other function, are refused before anything is called.
`metric_params` gives the metric's numeric arguments: `normalize` (accuracy and zero-one loss), `adjusted` (balanced
accuracy), `beta` (F-beta, required), and for precision, recall, F1, F-beta and Jaccard `zero_division` (0, 1 or NaN)
and `pos_label` (0 or 1, the class scored). `y_true` holds 0 and 1, the predictions' own classes.

## Calibration curves

```python
from mojolearn.calibration import calibration_curve

y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1]
y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.65, 0.7, 0.8, 0.9, 1.0], dtype=np.float32)
prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=3)
print(prob_true, prob_pred)    # [0.  0.5 1. ] [0.2   0.525 0.85 ]
```

`strategy="uniform"` cuts [0, 1] into bins of equal width; `strategy="quantile"` puts the bin edges at the
percentiles of `y_prob`, so each bin holds about the same number of samples. Bins without a sample are left out.
The probabilities are read as float32, and each one falls in the bin scikit-learn puts it in, also when it lies on
or next to an edge: it is compared exactly with the edges, `j / n_bins` in float64 for `"uniform"` and the float32
percentiles for `"quantile"`, as numpy's `searchsorted` compares them. A bin's probabilities are summed in float32,
in one fixed order on every device (scikit-learn sums in float64).

## Consensus of two biclusterings

```python
a = ([[True, False], [False, True]], [[False, True], [True, False]])
b = ([[False, True], [True, False]], [[True, False], [False, True]])
print(metrics.consensus_score(a, b))   # 1.0
```

Each set is a tuple of its row and column indicators, `(n_biclusters, n_rows)` and `(n_biclusters, n_columns)`.
The Jaccard coefficient of every pair of biclusters is computed on the device, the two sets are matched one to one
by the linear sum assignment scikit-learn uses (`optimize.linear_sum_assignment` below, run on the CPU over the
small matrix of biclusters), and the matched similarities are summed and divided by the size of the larger set.
`similarity` is `"jaccard"`.

## Linear sum assignment

```python
from mojolearn.optimize import linear_sum_assignment

cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
row_ind, col_ind = linear_sum_assignment(cost)
print(row_ind, col_ind)        # [0 1 2] [1 0 2]
print(cost[row_ind, col_ind].sum())   # 5
```

`linear_sum_assignment(cost_matrix, maximize=False)` is SciPy's: each row is matched to at most one column and each
column to at most one row so that the total cost is the smallest (the largest with `maximize=True`); a rectangular
matrix matches `min(n_rows, n_cols)` pairs and `row_ind` is ascending. It follows SciPy's algorithm step by step, so
ties are broken as SciPy breaks them. The costs are read as float64 and only added, subtracted and compared, so the
answer is the same on every machine. The algorithm is sequential (each row's step depends on the one before), so it
runs on the CPU whatever device is chosen. A matrix with NaN or `-inf`, or one with no assignment of finite cost, is
refused with SciPy's message.

## Scorers

```python
from mojolearn.metrics import check_scoring
scorer = check_scoring(scoring="accuracy")      # get_scorer("accuracy")
```

`check_scoring` answers what `get_scorer` answers for a scorer name or a `make_scorer` specification. With no
`scoring` it answers `None`, the estimator's own `score` method, when the estimator has one; `allow_none=True`
answers `None` for an estimator without one, otherwise it raises a `TypeError`. A list of scorer names is given to
`cross_validate` or a search's `scoring` directly.
