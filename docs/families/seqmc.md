# Sequential models: hidden Markov models and particle filters (`seqmc`)

Lane nf-particle-hmm, 2026-12-01 (plan group 1, `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`).

## Methods

| Public name | Reference | Where it runs | What it does |
|---|---|---|---|
| `CategoricalHMM` | hmmlearn `CategoricalHMM` | GPU (one thread per sequence; one per (sequence, 64 times) for the counts) and CPU, same bodies | Baum-Welch with Dirichlet priors, `score`, `score_samples`, `predict_proba`, `predict`, `decode` (Viterbi, MAP) |
| `GaussianHMM` | hmmlearn `GaussianHMM` (`diag`, `spherical`) | same | the same with hmmlearn's normal / inverse-gamma priors; `covars_` reads back in the full (K, D, D) form |
| `ParticleFilter` | `particles` `SMC` with a bootstrap or auxiliary Feynman-Kac model | GPU (one thread per particle across every filter of a batch) and CPU, same bodies | log-likelihood path, ESS, resampling flags, filtering means and variances, final particles and log-weights |
| `LinearGauss`, `MVLinearGauss`, `StochVol` | `particles.state_space_models` | (parameter sets) | the univariate and multivariate linear Gaussian models, stochastic volatility |
| `BearingsOnly` | Gordon, Salmond and Smith (1993) | (parameter set) | constant-velocity target, bearings from a fixed sensor |

The data path is float32. Every product is the pinned product, every `exp`, `log`, `sqrt`, `cos`, `sin` the
portable Cephes form of `src/checks/numerics.mojo`, and `atan2` is the family's own Cephes `atanf` in the same
arithmetic (`src/seqmc/arith.mojo`). Every sum is the pairwise tree in one stated order (`src/seqmc/arith.mojo` `tree_sum`,
`src/seqmc/reduce.mojo` `level_body`), the same in a device thread, across the device's level launches and on the host
cores, independent of the thread or task count. The one scan (the resampling's prefix sums) is a blocked scan with a
constant chunk of 256.

Random numbers come from the Philox-4x32-10 block of `src/core/philox.mojo` (the forests' stream) through one adapter,
`src/seqmc/streams.mojo`: draw `i` of stream `s` is a pure function of (seed, s, i). It moves to lane nf-randstreams'
public interface when that lands (only that file changes).

## Pinned decisions (rows for the paper's hazards table)

| Decision | Growth of a one-bit difference | Pinned rule |
|---|---|---|
| Viterbi predecessor and final state | flips a decision on ties | scan ascending with a strict `>`: equal scores keep the lowest state index (numpy.argmax's rule) |
| MAP state | flips a decision on ties | the largest posterior, ties to the lowest index |
| zero-probability sequence | NaN payloads differ by vendor | log-likelihood `-inf`, posteriors the canonical NaN word 0x7FC00000, counts zero |
| M-step of an empty Gaussian state | 0 / 0 | the state keeps its mean and variance |
| Baum-Welch stop | flips the iteration count | float32 gain `L_t - L_{t-1} < tol`, strict (hmmlearn's ConvergenceMonitor) |
| resampling index | diverges: different particles survive | the smallest `i` with `cdf_i > u_j cdf_{N-1}` (strict `>`, binary search), clamped to `N - 1`; `cdf` is the blocked scan, the target is scaled by its last word, never by a separately rounded total |
| resample or not | diverges | `ESS < ESSrmin N`, strict, on float32 words; never at `t = 0` |
| systematic / stratified uniforms | diverges | `u_j = (j + U) / N`; `U` = draw `t` of the filter's resampling stream (systematic) or draw `t N + j` (stratified) |
| transition and initial noise | diverges | draw `(t N + j) dx + d` of the filter's move stream; draw `j dx + d` of its initial stream |
| bearing residual | flips the likelihood by 2 pi | `d > pi` subtracts `2 pi`, `d <= -pi` adds `2 pi`, once |
| model covariance factor | stays small | float32 Cholesky with tree-ordered inner sums; a zero pivot of a semi-definite `covX` / `cov0` is a zero column |

## Differences from the references (stated in the docstrings)

- GaussianHMM initializes the means at the K observations at evenly spaced rows of X (hmmlearn runs k-means);
  CategoricalHMM's random emission start is the counter-based stream, not NumPy's draw. `random_state` is an
  integer (None is 0); a NumPy generator is refused.
- `covariance_type` 'full' and 'tied' are refused; priors are scalars; `implementation` 'log' and 'scaling' give
  the same result (scaled recursions with log-shifted emissions).
- `decode(algorithm="map")` returns hmmlearn's score for MAP, the sum of every observation's largest posterior.
- ParticleFilter takes `particles`' `N`, `resampling`, `ESSrmin`, `store_history`, `verbose`, `qmc`, `collect`;
  systematic and stratified resampling exist, and `collect` must be None. `qmc=True` is Gerber and Chopin's
  sequential quasi-Monte Carlo (`src/seqmc/pf_qmc.mojo`): scrambled Sobol points, the particles in the order of a
  Hilbert curve, a resampling at every step after the first, `resampling` and `ESSrmin` not read. A Python model class or a `mojolearn.ops` Program as a model is refused.
- The auxiliary filter's look-ahead is `log p(y_t | c + F x_{t-1})` (Pitt and Shephard's point estimate).

## The comparison owed (correctness, not bits; not run here)

- hmmlearn 0.3.x `CategoricalHMM` / `GaussianHMM(covariance_type="diag")` with `n_iter`, `tol`, `params`,
  `init_params=""` and the same `startprob_`, `transmat_`, emission parameters set by hand (so the start does not
  depend on k-means or NumPy's draw), `implementation="scaling"`: compare `score`, `predict_proba`, Viterbi paths and
  the fitted parameters after a fixed number of iterations (tol=0) at float32 tolerance; time `fit` on a batch of
  1,000 sequences of length 200, K = 8.
- `particles` 0.3+ `SMC(fk=Bootstrap(ssm=StochVol(...), data=y), N=..., resampling="systematic", ESSrmin=0.5)` and
  the auxiliary variant: compare the log-likelihood estimates and filtering means in distribution over 200 seeds
  (not bits: different streams); for `LinearGauss` compare against the Kalman filter (`particles.kalman`). Time one
  filter of N = 100,000 particles and a batch of 1,000 filters of 1,000 particles over T = 500 steps.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
