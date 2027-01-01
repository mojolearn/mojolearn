# Bayesian optimization

`mojolearn.bayesopt` finds the best value of a function that is costly to evaluate, in a few dozen evaluations: a model
trained with given hyperparameters, a simulation, an experiment. A Gaussian process is fitted to what was tried, and an
acquisition function says which point to try next. The names are BoTorch's.

## An experiment of your own

`BayesOptimizer` asks and is told. The function is evaluated by you, anywhere.

```python
import numpy as np
from mojolearn.bayesopt import BayesOptimizer

opt = BayesOptimizer([[0.0, 0.0], [1.0, 1.0]], seed=0)       # lower bounds, upper bounds
for _ in range(20):
    X = opt.suggest(1)
    y = [[(x[0] - 0.3) ** 2 + (x[1] - 0.7) ** 2] for x in np.asarray(X)]
    opt.observe(X, y)
best = opt.best()
print(best.x, best.fun)
```

The least value is sought; `maximize=True` seeks the largest. `suggest(4)` answers four points to evaluate side by side, and
`X_pending` tells it of points that are still running. The same observations give the same suggestions on every device.

With `outcome_constraints` an evaluation has more outcomes than the objective, each with a lower and an upper bound:

```python
opt = BayesOptimizer(bounds, outcome_constraints=[[-np.inf, 100.0]])   # a second outcome, at most 100
opt.observe(X, [[loss, memory]])
```

## A function written as a program

`bayes_opt` runs the whole loop on a saved program of one point:

```python
from mojolearn import bayesopt, ops, optimize

with ops.Session(record=False) as s:
    x = s.full([1], 0.0)
    away = s.sub(x, s.tensor(np.array([0.3], np.float32)))
    s.capture(inputs=[x], outputs=[s.mul(away, away)]).save("bowl.program")

result = bayesopt.bayes_opt(optimize.UserObjective("bowl.program"), [[0.0], [1.0]], n_calls=15)
print(result.x, result.fun)
```

## The parts

```python
from mojolearn.bayesopt import SingleTaskGP, LogExpectedImprovement, optimize_acqf

model = SingleTaskGP(train_X, train_Y)                       # (n, d) and (n, m); fitted when it is made
mean, variance = model.posterior(test_X)
acqf = LogExpectedImprovement(model, best_f=train_Y.max())   # a larger outcome is better here
candidates, value = optimize_acqf(acqf, bounds, q=1, num_restarts=10, raw_samples=512)
```

| Function | What it is |
|---|---|
| `ExpectedImprovement`, `LogExpectedImprovement` | the mean improvement over `best_f`; its logarithm is the one to optimize |
| `ProbabilityOfImprovement` | how likely an improvement is |
| `UpperConfidenceBound` | the mean and `sqrt(beta)` deviations |
| `PosteriorMean` | the mean alone |
| `ConstrainedExpectedImprovement`, `LogConstrainedExpectedImprovement` | with bounds on other outcomes |
| `KnowledgeGradient` | how much one observation raises the largest mean over a list of points |
| `qExpectedImprovement`, `qLogExpectedImprovement`, `qUpperConfidenceBound` | the same for `q` points evaluated together |
| `qNoisyExpectedImprovement` | over the best true outcome of the points observed, for noisy ones |
| `ExpectedHypervolumeImprovement`, `qExpectedHypervolumeImprovement` | several outcomes: how much the points add to a front's hypervolume |
| `qNoisyExpectedHypervolumeImprovement` | over the front of the true outcomes of the points observed |
| `qNParEGO` | the improvement of a random scalarization of several outcomes; the cheapest for many |

With several outcomes, each one larger the better, a front takes the place of `best_f`:

```python
from mojolearn import moo
from mojolearn.bayesopt import qNoisyExpectedHypervolumeImprovement

front = train_X[np.asarray(moo.is_non_dominated(train_Y)) == 1]
acqf = qNoisyExpectedHypervolumeImprovement(model, ref_point=[0.0, 0.0], X_baseline=front)
candidates, value = optimize_acqf(acqf, bounds, q=4, num_restarts=10, raw_samples=512, sequential=True)
```

The q-batch functions are means over fixed samples (`num_samples`, `seed`), so they are smooth and repeat. `optimize_acqf`
with `sequential=True` finds many points one after another. `optimize_acqf_discrete` chooses from a list of points.

A model's posterior and an acquisition function's values carry gradients in the points inside a recording `ops` session, so
a saved program of `acqf_value` can be given to `optimize.minimize` with constraints of your own. The gradients go on through
the fit to `train_X`, `train_Y` and `train_Yvar`, and through the one point `optimize_acqf` finds of a function in closed form.

The fit and every search run in one place, on the GPU or the CPU, in float64 for the process.
