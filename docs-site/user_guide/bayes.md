# Bayesian inference

Mojolearn samples posterior distributions by Markov chain Monte Carlo. A run has three parts, named as in
NumPyro: a model (the target density), a sampler, and `MCMC`, which runs the sampler's chains. The
convergence diagnostics follow ArviZ.

| Part | Names |
|---|---|
| Models | `MultivariateNormalModel`, `LinearRegressionModel`, `LogisticRegressionModel`, `HierarchicalNormalModel`, `UserModel` (a density you write as an `ops` program) |
| Samplers | `NUTS`, `HMC`, `MALA`, `RandomWalkMetropolis`, `SliceSampler`, `EllipticalSliceSampler`, `Gibbs`, `SGLD`, `SGHMC`, `ParallelTempering` |
| The run | `MCMC`: `run`, `get_samples`, `get_extra_fields`, `summary` |
| Diagnostics | `bayes.rhat`, `bayes.ess`, `bayes.mcse`, `bayes.summary` |

## Run a sampler

```python
import numpy as np
import mojolearn

model = mojolearn.MultivariateNormalModel(loc=np.zeros(2), covariance_matrix=np.eye(2))
mcmc = mojolearn.MCMC(mojolearn.NUTS(model), num_warmup=500, num_samples=1000, num_chains=4)
mcmc.run(rng_key=0)

samples = mcmc.get_samples(group_by_chain=True)
print(mcmc.summary())
```

`rng_key` is an integer seed. Each chain reads its own stream of that seed, so the draws do not depend on
how many chains run or on the device. `NUTS`, `HMC` and `MALA` adapt their step size and mass matrix during
warmup; `RandomWalkMetropolis(model, scale=...)` proposes with a fixed standard deviation, or tunes it with
`adapt_scale=True`.

## Choose a sampler

| Sampler | When |
|---|---|
| `NUTS` | The first choice for a smooth density |
| `HMC`, `MALA` | A smooth density with a fixed number of gradients an iteration; `MALA` takes one |
| `SliceSampler` | No gradient and no step to tune: the width is found by the sampler |
| `EllipticalSliceSampler` | A normal prior, given by `mean` and `cov` over the unconstrained parameters, and a likelihood of any form |
| `Gibbs` | Sites whose full conditionals are normal, with another kernel for the rest |
| `SGLD`, `SGHMC` | A regression with many rows: each gradient reads `batch_size` of them. The draws are approximate |
| `ParallelTempering` | Several separate modes |
| `RandomWalkMetropolis` | A simple baseline |

`Gibbs` moves each site by its own kernel. Here the coefficients and the intercept are drawn from their normal
full conditionals and the noise by a slice update:

```python
X = np.array([[0.0], [1.0], [2.0], [3.0]])
y = np.array([0.1, 1.2, 1.9, 3.2])
regression = mojolearn.LinearRegressionModel(X, y)
gibbs = mojolearn.Gibbs(regression, site_kernels=["conjugate", "conjugate", "slice"])
run = mojolearn.MCMC(gibbs, num_warmup=100, num_samples=1000)
run.run(rng_key=0)
```

## Check convergence

The diagnostics take draws shaped `(chains, draws, ...)`.

```python
from mojolearn import bayes

# two chains of four draws of one parameter
data = np.array([[0.0, 1.0, 0.0, 1.0],
                 [0.0, 1.0, 0.0, 1.0]]).reshape(2, 4, 1)

print(bayes.rhat(data, method="identity"))   # [0.8660254]
```

`method="rank"` (the default of ArviZ) is the rank-normalized split R-hat. `bayes.ess` gives the effective
sample size, `bayes.mcse` the Monte Carlo standard error, and `bayes.summary` a table of all of them per
parameter.
