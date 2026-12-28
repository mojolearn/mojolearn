# Meta-estimators: multiclass, multi-output, self-training and decision thresholds

A meta-estimator takes another estimator and fits copies of it. Each copy is fitted and asked through the core like
the estimator on its own, on the CPU or on the GPU, and the meta-estimator's own step between them (a vote, a code,
a threshold) runs in a fixed order. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD
GPUs.

## Several classes from binary classifiers

`OneVsOneClassifier` fits one copy of a binary classifier per pair of classes, on the rows of those two classes, and
predicts the class with the most votes (the summed confidences break a tie). `OutputCodeClassifier` gives each class
a random binary code of `int(n_classes * code_size)` bits, fits one copy per bit and predicts the class whose code is
nearest to the copies' answers.

```python
from mojolearn import LogisticRegression, OneVsOneClassifier, OutputCodeClassifier

ovo = OneVsOneClassifier(LogisticRegression()).fit(X, y)
scores = ovo.decision_function(X)     # (n_samples, n_classes)
ecoc = OutputCodeClassifier(LogisticRegression(), code_size=2.0, random_state=0).fit(X, y)
ecoc.code_book_                        # one code per class
```

`OneVsOneClassifier.partial_fit` trains on batches: each pair's copy takes its own `partial_fit` on the batch's rows
of its two classes.

## Several outputs along a chain

`ClassifierChain` and `RegressorChain` fit one copy per output; the copy at position j of `order` reads X and the
outputs before it. With `cv=None` those are the true values; with a `cv` they are cross-validated answers, so the
chain does not learn from targets it will not have at predict time.

```python
from mojolearn import ClassifierChain, RegressorChain, Ridge

chain = ClassifierChain(LogisticRegression(), cv=3, chain_method="predict_proba").fit(X, Y)
chain.predict(X)                       # each output's label, (n_samples, n_outputs)
RegressorChain(Ridge(), order="random", random_state=0).fit(X, Y).order_
```

## Unlabelled rows

`SelfTrainingClassifier` takes a y where `-1` marks an unlabelled row. Each round fits the estimator on the labelled
rows and labels the unlabelled rows it is confident about (`criterion='threshold'` or `'k_best'`), until every row
is labelled, `max_iter` rounds ran or a round labels nothing.

```python
from mojolearn import SelfTrainingClassifier

st = SelfTrainingClassifier(LogisticRegression(), threshold=0.8).fit(X, y_with_minus_one)
st.transduction_, st.labeled_iter_, st.termination_condition_
```

Inside a `Pipeline`, a search, a `MultiOutputClassifier` or a `ClassifierChain` it reads `-1` the same way, and so do
`LabelPropagation` and `LabelSpreading`: `classes_` are the other labels. As in scikit-learn, a search's folds and scores
count a row of `-1` as one the estimator gets wrong, a `CalibratedClassifierCV` lists `-1` among its classes, and a
`VotingClassifier`, `BaggingClassifier`, `StackingClassifier` or `OneVsRestClassifier` around it makes `-1` a class like
any other.

## Decision thresholds

`FixedThresholdClassifier` turns a binary classifier's probability (or decision value) into a class at the threshold
you give. `TunedThresholdClassifierCV` chooses the threshold by cross-validation: it scores the labels each candidate
threshold gives on held-out rows with a scorer of labels (`'balanced_accuracy'`, `'f1'`, `'recall'`, ...) and keeps
the best.

```python
from mojolearn import FixedThresholdClassifier, TunedThresholdClassifierCV

FixedThresholdClassifier(LogisticRegression(), threshold=0.3).fit(X, y).predict(X)
tuned = TunedThresholdClassifierCV(LogisticRegression(), scoring="f1", cv=5).fit(X, y)
tuned.best_threshold_, tuned.best_score_
```

## A fitted estimator that stays fitted

`FrozenEstimator` wraps a fitted estimator: its `fit` does nothing, so a meta-estimator or a search that fits it
leaves it as it is, and every other method is the estimator's.

```python
from mojolearn import FrozenEstimator

frozen = FrozenEstimator(LogisticRegression().fit(X_train, y_train))
frozen.predict_proba(X)
```

A frozen classifier answers the classes it was fitted on, whatever `y` the meta-estimator around it is given. As in
scikit-learn:

- `VotingClassifier`, `BaggingClassifier` and `StackingClassifier` hand their estimators `y` as the codes 0, 1, 2, ... of
  its sorted classes. A frozen classifier fitted on the same labels as `y`, or on those codes, is read class for class.
  With other labels, a hard vote and a bag read the labels it predicts as codes, a soft vote and a stack read its columns
  in their order, and a stack with `stack_method='predict'` takes the labels themselves as the feature. A label that is
  none of the codes is refused by the `predict` in which it wins a hard vote or is a stack's final answer.
- `SelfTrainingClassifier`, `FixedThresholdClassifier`, `TunedThresholdClassifierCV`, `MultiOutputClassifier` and
  `ClassifierChain` predict the frozen classifier's own labels.
- `SelfTrainingClassifier.transduction_` holds `y`'s labels and the predicted ones, in `y`'s type.
- `OneVsRestClassifier`, `OneVsOneClassifier` and `OutputCodeClassifier` read a frozen classifier by its decision value, or
  by the probability of its second class, whatever its classes are.
- `CalibratedClassifierCV` needs every class of the frozen classifier in `y`. A class of `y` it was not fitted on has the
  probability 0; pass `ensemble=True` when `y`'s labels are not 0, 1, 2, ...

Where the answers cannot be read so, `fit` raises a `ValueError` that names the meta-estimator and the reason.

The random draws (`OutputCodeClassifier`'s code book, a chain's `order='random'`) come from Mojolearn's own random
stream, so they are the same on every device and differ from scikit-learn's for the same `random_state`.
