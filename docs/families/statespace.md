# The state-space family (`mojolearn.statespace`)

Lane nf-kalman, 2026-12-01. Release family `statespace`; bindings `_mojolearn_x_statespace` (GPU) and
`_mojolearn_x_statespace_host` (CPU column); sources in `src/statespace/`; door `bindings/statespace_door.mojo`.
(2026-12-08, lane old-python-core: the bindings and the door are deleted with the old Python package; the family is
reached through the C library, `src/capi/`.)

## Methods

| Public name | What it computes | Where it runs |
|---|---|---|
| `KalmanFilter.filter` | linear-Gaussian Kalman filter (covariance form) | GPU: one thread per filter, thousands at once; CPU: one task per block of filters |
| `KalmanFilter.smooth` | Rauch-Tung-Striebel smoother (in the same thread, after the filter) | same |
| `KalmanFilter.loglikelihood` | sum of the Gaussian innovation terms (missing steps add 0) | same, plus a per-filter tree-sum launch |
| `KalmanFilter.filter_information` | information filter, valid from a zero (diffuse) prior | same |
| `KalmanFilter.filter_update` | one step of the filter from a filtered state (pykalman's online form): the filter body over two rows, the first missing | same |
| `ExtendedKalmanFilter.filter` / `.loglikelihood` | EKF, covariance and square-root (array) forms | same |
| `UnscentedKalmanFilter.filter` / `.loglikelihood` | UKF (Merwe's scaled points), covariance and square-root forms | same |
| `UnobservedComponents.fit` | every component of statsmodels' class (level, trend, dummy and frequency seasonals, cycle, autoregression, regressors, with or without an irregular part): maximum likelihood by one exact diffuse filter (seven optimizers) and its smoother | same (one thread per series) |

The nonlinear models are built in, transition `constant_velocity` (px, py, vx, vy) or `constant_turn` (px, py, vx, vy, omega) and
observation `position` or `range_bearing` from a sensor, or the caller's own: pykalman's `transition_functions` /
`observation_functions` take the paths of two saved `mojolearn.ops` programs of the state (no callable of the caller's language is ever
called). The extended filter's Jacobians are forward sweeps of the programs. The ensemble methods of the module are in
[assimilation.md](assimilation.md).

Batching: observations `(n_timesteps, n_dim_obs)` are one filter, `(n_filters, n_timesteps, n_dim_obs)` many; every
model array is shared or carries a leading `n_filters` axis. State and observation dimensions are at most 16 (the
workspace bucket is 4, 8 or 16, chosen once per call from n and m). Float32 throughout.

## Pinned decisions (rows for the paper's hazards table)

| Decision | Pin |
|---|---|
| Every product | `identical_mul` (no fused multiply-add on any vendor); every operand and result flushed (`ftz`) |
| Every inner sum (matrix products, solves, sigma-point sums) | `tdot[W]`: the products in lanes of a W-wide vector (W the bucket, 4 W for sigma points and triangularizations), zero padded, folded as a fixed binary tree |
| Sum over time (log-likelihood) | stride-doubling tree over the per-step terms (`tree_sum`) |
| Missing observation | a step with ANY NaN word is not updated and adds 0 (pykalman's masked-row rule) |
| Cholesky pivot | accepted when d_k > 0 strictly; otherwise refused by name (filter, step) |
| Gauss-Jordan pivot | largest abs value over rows >= k, scanned ascending, strict > (ties to the lower row); 0 refused by name |
| Symmetric results | lower triangle computed, upper mirrored word for word |
| Householder reflector (square-root forms) | alpha = -sqrt(norm2) when a_jj >= 0 (+0 included), else +sqrt; zero column skipped; negative R_jj flips its row |
| Rank-one update / downdate | new pivot must be > 0 and L_kk > 0, else refused by name; Wc_0 < 0 (on the word) makes the zeroth point a downdate |
| Bearing | innovations and sigma deviations wrapped into [-pi, pi) (subtract 2 pi while >= pi, add while < -pi); mean bearing = atan2 of weighted sin and cos sums; `s_atan2` sign rules: x < 0 and y >= +0 gives +pi side |
| Constant-turn small rate | abs(omega dt) < 1e-3 takes the two-term series (omega = 0 is exactly constant velocity) |
| Diffuse start (structural) | the filter of Koopman and Durbin with P = k P_inf + P_star, k without bound: a step whose F_inf is above a pinned part of the observation row's own size takes one diffuse direction; the phase ends when the model's diffuse rank is taken. The first one-a-state steps are left out of the likelihood; `use_exact_diffuse=True` counts them, the diffuse ones by log F_inf |
| Regressors (structural) | centred on their mean (with a level) and scaled by a power of two; their coefficients solve the normal equations of the filter's innovations, so they are not searched; `mle_regression=False` makes them diffuse states |
| Autoregression (structural) | searched over partial autocorrelations inside (-1, 1); started from the stationary covariance |
| Smoother (structural) | covariances and means from the next step's, V = (I - J T) P (I - J T)' + J (Q + V next) J'; a pivot of the predicted covariance at most 4e-6 of its own diagonal word is 0; inside the diffuse phase through T^-1 where none of its entries is above 4, else P - P N P |
| Optimizer (structural) | Nelder-Mead on log variances / scale; stable insertion sort by objective word (ties keep index order); failed likelihood is the word 3e38; stop when f_worst - f_best <= 1e-6 (abs f_best + 1) and every coordinate within 1e-5; theta clamped to [-30, 30] |
| Refusal | the lowest filter index with a nonzero status is reported, after every filter ran |

## Random streams

None: every method is deterministic given its inputs.

## The comparison to measure later (not run)

- pykalman 0.9.x `KalmanFilter` (float64): `filter`, `smooth`, `loglikelihood` on the same arrays, NaN steps passed as a
  masked array; pin the same matrices, offsets, initial mean and covariance. Expect agreement to float32 rounding
  (relative 1e-5 on means, 1e-4 on covariances of moderate condition).
- filterpy 1.4.x `InformationFilter` for `filter_information` (inverse of pykalman's covariance outputs is the same
  check), `ExtendedKalmanFilter` with the analytic Jacobians written out, and `UnscentedKalmanFilter` with
  `MerweScaledSigmaPoints(n, alpha=1.0, beta=2.0, kappa=0.0)` and additive noise; for the square-root forms compare to
  the covariance form of the same library.
- statsmodels 0.15.0 `UnobservedComponents(endog, level=..., seasonal=...)`, with and without `use_exact_diffuse=True`: compare
  `llf` at statsmodels' fitted params (`loglike(params)`) to ours at the same variances, then the fitted params and
  `smoothed_state` (optimizer tolerance; ours are the limit of an unbounded diffuse prior, where statsmodels' default prior is
  1e6: they agree up to one part in it).
- Cost: batches of 1, 1,000 and 100,000 filters of 200 steps (n = 4, 8, 16) against pykalman looped in Python and
  against a vectorized NumPy batch implementation, same box.
