# State-space models and sequential Monte Carlo

A state-space model describes a hidden state that moves in time and the noisy observations made of it.
Mojolearn filters, smooths and fits such models. The Kalman filter follows `pykalman`, the structural
time-series model `statsmodels`, the hidden Markov models `hmmlearn` and the particle filters the
`particles` library.

| Model | Use |
|---|---|
| Linear, Gaussian noise | `KalmanFilter`: `filter`, `smooth`, `loglikelihood` |
| Nonlinear tracking models | `ExtendedKalmanFilter`, `UnscentedKalmanFilter` |
| Level, trend and seasonal components of a series | `UnobservedComponents` |
| A hidden state that takes a few discrete values | `GaussianHMM`, `CategoricalHMM` |
| Any model you can simulate | `ParticleFilter` on `LinearGauss`, `MVLinearGauss`, `StochVol`, `BearingsOnly` or your own `UserStateSpace` |

The classes are top-level names, and also in the `mojolearn.statespace` and `mojolearn.seqmc` modules.

## Kalman filter

A target moves in the plane at a nearly constant velocity and its position is observed at each step. The
state is `(x, y, velocity_x, velocity_y)`.

```python
import numpy as np
import mojolearn

F = np.array([[1, 0, 1, 0],      # position moves by the velocity
              [0, 1, 0, 1],
              [0, 0, 1, 0],
              [0, 0, 0, 1]], dtype=np.float64)
H = np.array([[1, 0, 0, 0],      # the position is observed
              [0, 1, 0, 0]], dtype=np.float64)

kf = mojolearn.KalmanFilter(
    transition_matrices=F,
    observation_matrices=H,
    transition_covariance=0.1 * np.eye(4),
    observation_covariance=0.5 * np.eye(2),
    initial_state_mean=np.array([0.0, 0.0, 1.0, 0.5]),
    initial_state_covariance=np.eye(4),
)

observations = np.array([[0.0, 0.0], [1.1, 0.4], [1.9, 1.1],
                         [3.2, 1.4], [4.0, 2.1], [5.1, 2.4]], dtype=np.float32)

means, covariances = kf.filter(observations)   # means has shape (6, 4)
print(kf.loglikelihood(observations))
```

`filter` gives the state at each step from the observations so far; `smooth` uses the whole series.
`ExtendedKalmanFilter` and `UnscentedKalmanFilter` take the name of a built-in transition and observation
model (`transition_model="constant_velocity"`, `observation_model="position"`) in place of the matrices.

## Hidden Markov models and particle filters

`GaussianHMM(n_components=3).fit(X)` learns the states, their means and the transition matrix by
expectation-maximization; `predict(X)` returns the most likely state of each row and `score(X)` the log
likelihood. Several sequences go in one array with `lengths=`.

`ParticleFilter(model, N=1000).filter(data)` runs a bootstrap or auxiliary particle filter on a model
object; `random_state=` seeds its draws.
