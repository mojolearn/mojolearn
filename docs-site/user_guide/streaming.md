# Learning from a stream

`mojolearn.streaming` learns from rows that keep coming, sees each of them once, and notices when they change. The names are
River's.

## Trees and forests

```python
import numpy as np
from mojolearn.streaming import ARFClassifier

model = ARFClassifier(n_features=20, n_classes=2, n_models=10, seed=0)
for X, y in batches:                       # (n, 20) and (n,), labels 0 and 1
    model.learn_many(X, y)
labels = model.predict_many(X_new)
shares = model.predict_proba_many(X_new)   # (n, 2)
```

Every row counts as if it came alone: a batch of a thousand rows leaves the same model, to the last bit, as a thousand calls of
`learn_one`. Give batches, which are far faster.

| Class | What it is |
|---|---|
| `HoeffdingTreeClassifier` | a tree that splits once it is sure, by Hoeffding's bound, which feature is best |
| `HoeffdingTreeRegressor` | the same for a target that is a number |
| `HoeffdingAdaptiveTreeClassifier`, `HoeffdingAdaptiveTreeRegressor` | grow a new branch beside one whose errors increase, and keep the better |
| `ARFClassifier`, `ARFRegressor` | adaptive random forests: a tree whose errors increase is replaced |
| `OzaBaggingClassifier`, `OzaBoostingClassifier` | online bagging and boosting of Hoeffding trees |
| `ALMAClassifier` | a linear classifier of two classes with a large margin; scale the rows to a length of at most 1 |

A model's memory is laid out when it is made, so the number of features and classes is given then, and `max_leaves` is the
room each tree has. `nominal_attributes=[3, 4]` says that features 3 and 4 hold categories, `0` to `max_categories - 1`.
`nodes()` shows the trees.

## Scoring on a stream

Ask first, then learn:

```python
from mojolearn.metrics import accuracy_score

y_pred = model.test_then_learn(X, y)       # each row's answer before it was learned
print(accuracy_score(y, y_pred))
```

`progressive_val_score` does it for any estimator with a `partial_fit`, a batch at a time:

```python
from mojolearn.linear_model import SGDClassifier
from mojolearn.streaming import progressive_val_score

result = progressive_val_score(SGDClassifier(), X, y, scoring="accuracy", batch_size=100)
print(result.score, result.scores)         # the mean, and one a batch: how it changed along the stream
```

## Has the stream changed?

```python
from mojolearn.streaming import ADWIN

detector = ADWIN(delta=0.002)
changes = detector.update(values)          # 1 at each value that was a change
print(detector.n_detections, detector.estimation, detector.width)
```

| Detector | What it watches |
|---|---|
| `ADWIN` | the mean of numbers in a window that grows until its older part differs |
| `PageHinkley` | the mean of numbers, up or down, by a running sum |
| `KSWIN` | the whole distribution of numbers |
| `DDM`, `EDDM` | a classifier's errors, 1 for a wrong answer; `EDDM` is made for slow changes |

`n_streams=64` watches 64 streams side by side, a column each. `Quantile(0.9)` keeps a running quantile in five numbers.

## Clusters of a stream

`CluStream` and `DenStream` sum a stream up in micro-clusters, at most `max_micro_clusters` of them. Ask for the clusters when you
need them; they are made of the micro-clusters:

```python
from mojolearn.streaming import CluStream

summary = CluStream(n_features=2, n_macro_clusters=5, max_micro_clusters=50)
for X in batches:
    summary.learn_many(X)
held = summary.micro_clusters()            # centers, weights, radii and kinds
clusters = summary.macro_clusters(X_new)   # centers, weights, and the label of each new row
```

`CluStream` groups them by k-means. The weights of a `DenStream`'s micro-clusters fade with time, and it groups them by density: how
many clusters there are follows from `epsilon` and `mu`, and the label of a row that belongs to none is -1. A row is compared with what the rows before it left, so these two go through a batch in its order.

## Keeping a model

A model and a detector each hold one array of a fixed size, so they can be saved, sent and continued. Every draw comes from
`seed` and the row's place in the stream, so a run that is continued gives the same model as one that was never stopped.

## Gradients

Inside a recording `ops` session the probabilities of a tree that answers by its naive Bayes, and a regressor's linear leaves, carry
gradients in the rows; `adwin_update`'s `estimation`, `total` and `variance` and `quantile_update`'s `value` carry them in the values;
`hoeffding_bound` in `n`. What a regressor, one tree or a forest, answers in `test_then_learn_values` carries gradients in the rows, the
targets and the weights it learned from, with the draws, the splits and the trees that were replaced held: put the rows you want answered behind them with a weight of 0, and the model is asked without learning
them.
