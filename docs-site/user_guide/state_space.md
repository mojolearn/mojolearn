# State-space models and sequential Monte Carlo

A state-space model describes a hidden state that moves in time and the noisy observations made of it.
Mojolearn filters, smooths and fits such models. The Kalman filter follows `pykalman`, the structural
time-series model `statsmodels`, the hidden Markov models `hmmlearn` and the particle filters the
`particles` library.

| Model | Use |
|---|---|
| Linear, Gaussian noise | `KalmanFilter`: `filter`, `smooth`, `loglikelihood` |
| Nonlinear models, built in for tracking or your own programs | `ExtendedKalmanFilter`, `UnscentedKalmanFilter` |
| Nonlinear models with a large state, or a model to calibrate | `statespace.ensemble_kalman_filter`, `ensemble_kalman_smoother`, `ensemble_kalman_inversion` |
| The state that a guess and a window of observations agree on, by the model's adjoint | `statespace.three_d_var`, `four_d_var` |
| Level, trend, seasonal, cycle, autoregressive and regression components of a series | `UnobservedComponents` |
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

The filter's intermediate results come back after the means and covariances when you ask for them, under
the names `statsmodels` gives them, with the same bits on every device:

```python
result = kf.filter(observations, return_innovations=True, return_gain=True,
                   return_loglik_terms=True, return_predicted=True)
# filtered means and covariances, then forecasts_error (6, 2), forecasts_error_cov (6, 2, 2),
# kalman_gain (6, 4, 2), predicted_state (7, 4), predicted_state_cov (7, 4, 4), llf_obs (6,)
```

`forecasts_error` is each observation minus its prediction from the steps before, `kalman_gain` the gain
that carries it into the next predicted state, and `predicted_state` runs from the initial state to the
prediction one step past the data. `llf_obs` adds up to `loglikelihood`. `UnobservedComponents.fit` takes
the same keywords and `return_smoothed_disturbance`; the fitted model then has `forecasts_error`, `resid`,
`forecasts_error_cov`, `kalman_gain`, `predicted_state`, `predicted_state_cov`, `llf_obs` and
`smoothed_state_disturbance` in `statsmodels`' layout. A call that asks for none of them does no extra work.
`ExtendedKalmanFilter` and `UnscentedKalmanFilter` take the name of a built-in transition and observation
model (`transition_model="constant_velocity"`, `observation_model="position"`) in place of the matrices, or two
programs of your own.

## Your own nonlinear model

Write the next state and what is observed of a state as programs, and give their paths. The derivatives that the
extended filter needs are taken from the programs.

```python
import mojolearn as ml

with ml.ops.Session(record=False) as s:
    x = s.full([1], 1.0)                                                   # the state
    s.capture(inputs=[x], outputs=[s.sin(x)]).save("transition.program")
    s.capture(inputs=[x], outputs=[s.mul(x, x)]).save("observation.program")

ekf = ml.ExtendedKalmanFilter(
    transition_functions="transition.program", observation_functions="observation.program",
    transition_covariance=[[0.1]], observation_covariance=[[0.5]], initial_state_mean=[1.0],
)
means, covariances = ekf.filter(np.array([[1.1], [0.8], [0.6]], dtype=np.float32))
```

`UnscentedKalmanFilter` takes the same two arguments. In a recording `ml.ops.Session` the answers of both carry gradients in the observations.

## Large states: an ensemble in place of a covariance

`statespace.ensemble_kalman_filter` carries a few dozen members in place of a mean and a covariance, so the state
may hold very many numbers, and it takes no derivative of the model. The programs are the ones above, as
`UserObjective`s, and may call functions of the library:

```python
move = ml.optimize.UserObjective("transition.program")
see = ml.optimize.UserObjective("observation.program")
members = ml.stats.multivariate_normal.rvs([1.0], [[1.0]], size=40, random_state=0).reshape(40, 1)

means, ensembles = ml.statespace.ensemble_kalman_filter(
    [[1.1], [0.8], [0.6]], members, see, [0.5], move, [0.1], method="etkf")
```

`method="enkf"` gives each member the observation with a draw of its noise, `"etkf"` moves them all by a symmetric
transform without draws. `inflation=` widens the members before each observation, and `localization_distances=` with
`localization_radius=` lets an observation move only the numbers of the state near it. `ensemble_kalman_smoother` takes the same
arguments and answers every step given all the observations, and `EnsembleKalmanFilter` holds them for `filter(X)` and `smooth(X)`.

`statespace.ensemble_kalman_inversion(forward, members, y, observation_covariance)` finds the parameters of a model from
what it should answer, `forward` any program from parameters to answers. Every member is evaluated at once and no derivative is taken. The
last ensemble shows how well the data fix the parameters.

In a recording `ml.ops.Session` these functions carry gradients in the observations, the first members, the covariances and the
programs' extra numbers `args`; those of an inversion go through the step lengths that the misfits choose.

## Variational assimilation: 3D-Var and 4D-Var

`statespace.three_d_var` finds the state that what was known before, the background, and the observations agree on best, each weighed by its
errors, and `statespace.four_d_var` the first state of a model's trajectory through a window of observations. Gradients come from runs of the
adjoint model, which is taken from your program, so a state may hold very many numbers.

```python
found = ml.statespace.four_d_var(
    [[1.1], [0.8], [0.6]],        # the observations, one a step; a row with a NaN is missing
    [1.0], see, [0.5], [[1.0]],   # the background, what is observed, the two covariances
    move)
found.x, found.states, found.cost
```

- Each step linearizes the model and solves a quadratic cost by conjugate gradients (`max_iter`, `tol`, `inner_max_iter`, `inner_tol`);
  `method="newton"` uses the cost's own second derivative. For a linear model one step gives the Kalman smoother's answer.
- `transition_covariance=` lets the trajectory leave the model, the weak constraint, at every step or where each of `n_segments` begins.
- The background's covariance may be a matrix, variances, an operator (`background_root=`, a program for a square root of it), or the
  covariance of an ensemble (`initial_ensemble=`, with `localization_distances=` and `localization_radius=`), alone or mixed with the others by
  `ensemble_weight=`.
- `window=` cuts a long record into windows that cycle, each from the forecast of the one before; a first axis of the observations holds
  windows that do not depend on one another and are solved together.
- `covariance_directions=` answers products with the covariance of the analysis.

In a recording `ml.ops.Session` the analysis carries gradients in the observations, the background, the covariances, the ensemble and `args`.
`statespace.four_d_var_cost` is the cost itself with its gradient: a program that holds it can be given to `optimize.minimize`.

## Structural time series

`UnobservedComponents` splits a series into a level, a trend, seasons, a cycle, an autoregression and the effect of
regressors, and fits their variances by maximum likelihood:

```python
t = np.arange(96)
x = (t % 7 == 0).astype(np.float32)
y = (20 + 0.1 * t + 3 * np.sin(2 * np.pi * t / 12) + 2 * x).astype(np.float32)

model = mojolearn.UnobservedComponents(
    y, level="local linear trend", freq_seasonal=[{"period": 12, "harmonics": 2}], exog=x
).fit()
print(model.param_names)
print(model.forecast(steps=3, exog=np.array([0.0, 0.0, 1.0], dtype=np.float32)))
```

`cycle=True` adds a cycle whose period is estimated, `autoregressive=1` an autoregression. A name such as
`"random walk"` or `"fixed intercept"` leaves the irregular component out.

## Hidden Markov models and particle filters

`GaussianHMM(n_components=3).fit(X)` learns the states, their means and the transition matrix by
expectation-maximization; `predict(X)` returns the most likely state of each row and `score(X)` the log
likelihood. Several sequences go in one array with `lengths=`.

`ParticleFilter(model, N=1000).filter(data)` runs a bootstrap or auxiliary particle filter on a model
object; `random_state=` seeds its draws. With `store_history=True` it also keeps the ancestry of every step, as
`particles`' `ParticleHistory` does: `A_` holds each step's ancestor indices ((n_filters * T) x N: particle `j` of
step `t` was propagated from particle `A_[t, j]` of step `t - 1`) and `B_` the genealogy of the final particles
(`B_[t, j]` is the particle of step `t` that final particle `j` descends from). The filter's other results are the
same with and without the history.
