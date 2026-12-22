# Iteration histories

An iterative estimator computes a value at every iteration to decide when to stop: a loss, an inertia, a
divergence. Make the estimator with `store_history=True` and it keeps those values, one row per iteration, in the
fitted attribute `history_`. With the default, `store_history=False`, nothing is kept and the fit runs exactly as it
would without the parameter.

```python
import mojolearn as ml

model = ml.LogisticRegression(store_history=True).fit(X, y)
model.history_          # array of shape (n_iter_, 4)
model.history_[:, 0]    # the objective after each iteration
```

## The layout

Every `history_` has the same form: a float64 array with one row per iteration, in the order the iterations ran,
and a few columns. The first column is always the value the estimator's own stopping test compares (for example
the loss); the other columns are that estimator's diagnostics, listed below and in each estimator's reference page.
The values are the ones the fit computed, not recomputed afterwards, so they are the same bits on the CPU and on
every GPU. `history_` is saved with the model and comes back when it is loaded. It is `None` when the model was
made with `store_history=False`, and when the fit's loop computed no per-iteration value to keep (see "What is not
recorded" below).

| Estimator | One row per | Columns |
|---|---|---|
| `LogisticRegression`, `QNRegressor`, `LinearSVR` | solver iteration | objective, gradient norm the convergence test compares with `tol`, accepted line-search step, objective evaluations of the line search |
| `LinearSVC` | solver iteration of each one-vs-rest machine | the four above, then the index in `classes_` of the class the machine separates |
| `SGDRegressor`, `PassiveAggressiveRegressor`, `SGDOneClassSVM` | epoch | the epoch's mean objective, or with `early_stopping=True` its validation score (kept when `tol` is not None) |
| `SGDClassifier`, `Perceptron`, `PassiveAggressiveClassifier` | epoch of each one-vs-rest problem | the epoch's mean objective, or with `early_stopping=True` its validation score; the index in `classes_` of the problem's class |
| `KMeans` | Lloyd iteration of each `n_init` restart | the centre shift the stopping test compares with `tol`, the restart's index, the restart's final inertia |
| `MiniBatchKMeans` | mini-batch step after the first | the averaged batch inertia `max_no_improvement` compares, the step's batch inertia per sample, the squared centre shift compared with `tol` (0 when `tol` is 0) |
| `BisectingKMeans` | bisection | the chosen split's inertia, the score of the bisected cluster, its row count |
| `TSNE` | 50 optimization steps | the Kullback-Leibler divergence, the steps run |
| `NMF` (solver 'cd') | sweep | the sweep's violation (the test divides it by the first sweep's) |
| `NMF` (solver 'mu') | error test, every 10 iterations | the error the test compared, the iteration |
| `FastICA` (algorithm 'parallel') | fixed-point iteration | the change compared with `tol` |
| `FastICA` (algorithm 'deflation') | fixed-point iteration of each component | the change compared with `tol`, the component's index |
| `LatentDirichletAllocation` | perplexity evaluation (every `evaluate_every` passes) | the perplexity whose change is compared with `perp_tol`, the pass |
| `MDS` | SMACOF iteration of each start | the stress the test compares, the start's index |
| `SelfOrganizingMap` (training 'batch') | epoch of each run | the mean distance of the rows to their nearest code at the epoch's start, the run's index |
| `PageRank` | power iteration | the summed change of the scores, compared with `n * tol` |
| `Louvain` | level | the modularity the level's local moving reached, the level's index |
| `Leiden` | iteration | the quality the iteration reached, the iteration's number |

The gradient norm of the quasi-Newton solvers is the loss's own: half the squared Euclidean norm of the gradient for
the squared losses, its 1-norm for the absolute-value losses, its largest absolute value otherwise, and that of the
pseudo-gradient when an l1 penalty is fitted.

## What is not recorded

A history never adds a pause in a GPU loop to read a value back. Where a loop keeps its value on the device, the
values are kept there and read once at the end of the fit or restart (the SGD family, `KMeans`, `NMF`, `MDS`, the
batch `SelfOrganizingMap`). Where the loop computes no per-iteration value at all, nothing is invented:

- `KMeans` computes no inertia inside its Lloyd loop (as scikit-learn's does not), so its inertia column is the
  restart's final inertia, the same on every row of that restart.
- `TSNE` runs a fixed number of steps and checks no error, so with `store_history=True` it forms the divergence
  every 50 steps, the cadence scikit-learn's optimizer uses; only a fit that asks pays for it.
- The SGD family computes no per-epoch objective when `tol` is None, and then keeps no rows.
- `NMF` with solver 'mu' tests its error only every 10 iterations and not at all with `tol` 0; a fit that tests
  none keeps no rows (its final error and iteration count are `reconstruction_err_` and `n_iter_`).
- `LatentDirichletAllocation` evaluates its perplexity only when `evaluate_every` is positive; with the default it
  keeps no rows (its final bound and iteration count are `bound_` and `n_iter_`).
- `BisectingKMeans` runs a fixed number of bisections and tests no convergence, so each row holds the values its
  split chose by.
- `SelfOrganizingMap` with online training updates the codes one drawn row at a time and has no epoch value; it
  keeps one row, the mean distance after training.
- `partial_fit` of `MiniBatchKMeans` and `LatentDirichletAllocation` changes the model, so it clears the history of
  the last `fit`.

## Convergence attributes that are always there

Where the reference library always exposes a convergence value, so does Mojolearn, with no keyword:
`GaussianMixture.lower_bounds_` and `BayesianGaussianMixture.lower_bounds_` (the lower bound of each EM iteration,
saved with the model),
`FactorAnalysis.loglike_` (the log-likelihood of each iteration), `Lasso.dual_gap_` and `ElasticNet.dual_gap_`,
`SVC.fit_status_`, `SVR.fit_status_` and `OneClassSVM.fit_status_` (1 when the solver stopped at `max_iter`), and the
`nit`, `nfev` and `njev` fields of `optimize.minimize`'s result.
