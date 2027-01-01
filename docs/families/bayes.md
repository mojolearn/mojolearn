# The Bayesian sampling family (`mojolearn.bayes`)

Lane nf-mcmc, 2026-12-01. Plan group 4 of `FUTURE_FAMILIES_PLAN.md` ("Bayesian computation"): Hamiltonian Monte
Carlo and NUTS, random-walk Metropolis, and the convergence diagnostics. Release family `bayes`; bindings
`_mojolearn_x_bayes` (GPU) and `_mojolearn_x_bayes_host` (host: the door, the CPU column, the diagnostics).

## Why this family

The plan's row says it: accept/reject and tree building decide on floating-point values, so a one-bit difference
**diverges** (the chains become unrelated after the first flipped decision). Regulated Bayesian work (drug
submissions, Bayesian pharmacometrics built on these samplers) has to reproduce a posterior exactly. In `identical`
mode every chain takes the same decisions on Apple, NVIDIA and AMD GPUs and on the CPU column, so the draws
themselves are identical, not only their distribution.

## Methods

| Public name | What | Device |
|---|---|---|
| `RandomWalkMetropolis(model, scale=1.0, adapt_scale=False, target_accept_prob=0.234)` | Gaussian random-walk proposal in the unconstrained space, Metropolis accept; the scale tuned by HMC's dual averaging on request | GPU (one thread per chain) and CPU |
| `MALA(model, step_size, adapt_step_size, adapt_mass_matrix, dense_mass, target_accept_prob)` | HMC's transition with one leapfrog step of sqrt(2 step_size) | GPU and CPU |
| `SliceSampler(model, step_size, max_steps_out)` | Neal 2003: stepping out and shrinkage along a random direction | GPU and CPU |
| `EllipticalSliceSampler(model, mean, cov)` | Murray, Adams and MacKay 2010; the likelihood is the model over N(mean, cov), so the target is exact for any normal | GPU and CPU |
| `Gibbs(model, step_size, max_steps_out, scale, site_kernels)` | a sweep over the coordinates, each site by a normal full conditional, a slice update or a random walk; a linear regression is read from X'X, X'y and the residuals at a reference point, made once a run (`src/bayes/gram.mojo`), so a sweep costs p^2 | GPU and CPU |
| `SGLD(model, step_size, batch_size, step_size_decay, step_size_offset, temperature)` | Welling and Teh 2011, no accept test | GPU and CPU |
| `SGHMC(..., num_integration_steps, alpha, beta)` | Chen, Fox and Guestrin 2014, Algorithm 2 as printed: the position by the momentum, then the momentum by the gradient there; no accept test; num_integration_steps - 1 gradients an iteration | GPU and CPU |
| `ParallelTempering(model, scale, inverse_temperatures)` | random-walk replicas in one chain's workspace, neighbours exchanged, even and odd pairs in turn | GPU and CPU |
| `HMC(model, step_size, adapt_step_size, adapt_mass_matrix, dense_mass=False, target_accept_prob, trajectory_length, num_steps)` | leapfrog trajectory of fixed length, Metropolis accept | GPU and CPU |
| `NUTS(model, step_size, adapt_step_size, adapt_mass_matrix, dense_mass=False, target_accept_prob, max_tree_depth)` | No-U-Turn sampler, multinomial selection, Stan's generalized U-turn criterion | GPU and CPU |
| `MCMC(sampler, num_warmup, num_samples, num_chains, thinning, ..., device)` with `run`, `get_samples`, `get_extra_fields`, `summary`, `last_state` | NumPyro's driver; Stan's windowed warmup (dual averaging, diagonal mass matrix) | GPU and CPU |
| `MultivariateNormalModel(loc, covariance_matrix)` | Gaussian target (the test oracle: known moments) | |
| `LinearRegressionModel(X, y, fit_intercept, prior_scale, intercept_scale, sigma_scale)` | normal likelihood, normal priors, half-normal noise prior | |
| `LogisticRegressionModel(X, y, fit_intercept, prior_scale, intercept_scale)` | Bernoulli-logit likelihood, normal priors | |
| `HierarchicalNormalModel(y, sigma, mu_scale, tau_scale)` | eight-schools, non-centred, half-Cauchy on tau | |
| `rhat(data, var_names, method)` | rank, split, folded, z_scale, identity (ArviZ) | GPU and CPU (float64) |
| `ess(data, var_names, method, relative, prob)` | bulk, tail, quantile, local, mean, sd, median, mad, z_scale, folded, identity; `prob` as ArviZ 1.3 (tail default 0.89) | GPU and CPU |
| `mcse(data, var_names, method, prob)` | mean, sd, median, quantile (at `prob`), as ArviZ 1.3 | GPU and CPU |
| `summary(data, var_names)` | mean, sd, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat (ArviZ's columns without the HDI) | GPU and CPU |

Where it runs: the samplers on the GPU for many chains at once (one chain per thread, the plan's "GPU for thousands
at once") and on the host cores (one task per chain), from the same bodies (`src/bayes/samplers.mojo`,
`src/bayes/models.mojo`). The diagnostics run on the GPU (one parameter per thread: the batch is the parameters) and
on the host cores (one task per block of parameters) from one body over float64 words (`src/bayes/diagnostics.mojo`
`diag_series`; `src/core/d64_words.mojo`: native doubles on the host, soft binary64 in the kernel, the same IEEE words);
`MCMC.summary` runs on the MCMC object's device.

Where the draws lie: on a GPU library an MCMC state keeps its draws, and the accept_prob and potential_energy fields, in slots
of the session's store. A Session reads them there, `summary` tests, widens and reads them there, and a host caller's first
read brings an array home, once a run. The integer fields and the last state come to the host in every run.

`dense_mass=True` estimates one full matrix over every parameter (Stan's `dense_e`); a list of site tuples, NumPyro's
block form, is refused.

Not available, refused by name: `postprocess_fn`, model arguments to `run` (the built-in models
hold their data), a JAX PRNG key (an integer seed is taken). A Python log-density callable is never run (AGENTS.md "No Python in the runtime").

## The hazard rows (pinned decisions)

Every decision a floating value makes is taken on a pinned float32 word with a stated tie rule
(`src/bayes/samplers.mojo` module docstring):

| Row | Decision | Pinned rule | Tie |
|---|---|---|---|
| H1 | accept / reject (RWM, HMC, MALA, a tempered replica, an exchange of two) | accept when u < min(1, exp(log ratio)), u = unit(seed, chain, iteration, ACCEPT, 0) in [0, 1) (tempering: a uniform behind the transition's normals); NaN ratio is 0 | u == a rejects |
| H2 | NUTS direction | forward when unit(DIRECTION, depth) < 0.5 | 0.5 goes backward |
| H3 | NUTS divergence | dH = H - H0, NaN H read as +inf; divergent when dH > 1000; the subtree is discarded | dH == 1000 is not divergent |
| H4 | NUTS U-turn | persists only when (M^-1 r_left) . rho > 0 and (M^-1 r_right) . rho > 0; every completed sub-subtree at each leaf (NumPyro's checkpoints), the whole trajectory after each doubling | a zero or NaN dot is a U-turn |
| H5 | NUTS selection inside a subtree | leaf k replaces the proposal when unit(SUBTREE, leapfrog count) < exp(w_k - lse(W_{k-1}, w_k)) | equality keeps the old |
| H6 | NUTS selection between trees | the new subtree's proposal when its log weight > the old tree's, else when unit(TOP, depth) < exp(w_new - w_old) | equality keeps the old |
| H7 | tree depth | at most `max_tree_depth` doublings: an iteration bound | none |
| H8 | step-size search | Stan's init_stepsize: direction from H0 - H > log(0.8) on the first trial, double or halve until it flips, 50 trials at most | the strict > and < as Stan |
| H9 | HMC step count with num_steps None | L = ceil(trajectory_length / step_size) from the float32 quotient, in [1, 1024] | an exact integer quotient is its own ceiling |
| H10 | diagnostics: rank normalization and quantiles | each draw's order-preserving 64-bit key, heap-sorted per parameter; a rank is the count of keys below plus at or below, halved | -0 and +0 are one value; tied draws share one average rank |
| H11 | diagnostics: Geyer's sequences and min / max of two answers | word compares (false for NaN); NaN in either answer gives NaN | min / max keep the left answer on a tie |
| H12 | a point of a slice (slice and elliptical slice sampling) | inside when its log density is > the height; NaN is outside; at most `max_steps_out` widenings and 100 shrinkages, then the chain stays and the draw reads diverging | equality is outside |
| H13 | SGLD and SGHMC moves | no accept test; a move that is not finite is not taken and reads diverging | none |

Random numbers: `src/bayes/stream.mojo`, the one adapter. A draw is a pure function of (seed, chain, iteration,
purpose, index) through the tree's Philox4x32-10 (counter = (iteration, block, chain, purpose), key = seed), mapped
to float32 exactly (`neural_unit`) and to a normal by the tree's one Box-Muller body (`neural_normal_words`). So a
chain's draws do not depend on how many chains run, on the launch geometry, or on the device: chain 0 of a 4-chain
run equals chain 0 of a 2-chain run (a Python boundary test states it).

Fold orders: every sum over parameters or rows folds term i into partial i mod 4 ascending, combined
(p0 + p1) + (p2 + p3); a coefficient's gradient accumulates over the rows ascending (`src/bayes/common.mojo`,
`src/bayes/models.mojo`). Products are pinned (`identical_mul`), transcendental functions are the portable ones
(`identical_exp`, `identical_log`, `identical_log1p`, `identical_sqrt`, `identical_sigmoid`, `identical_softplus`),
and every result is flushed with `ftz`.

## Verification lanes

The core verify's `identity.bayes-*` lanes (`src/core/schema/verify_lanes.d/G7.json`; the old
`tools/identity_lanes/bayes.py` is deleted): `bayes-nuts` and `bayes-hmc-rwm` (both sides: the GPU column must equal the CPU
column word for word) and `bayes-diagnostics` (one-sided, CPU). Light fixtures: 2 to 4 chains, 40 warmup iterations
(one Stan window), 16 to 40 kept draws. Sabotage arms: `src/bayes/sabotage/*.patch` (rows in
`tools/identity_lanes/coverage_sabotage.tsv`).

## The comparison to make when it is measured (not run here)

Correctness against the field's references, at pinned settings (not bit equality):

- **NumPyro 0.15** `MCMC(NUTS(model, target_accept_prob=0.8, max_tree_depth=10, dense_mass=False), num_warmup=1000,
  num_samples=1000, num_chains=4, chain_method="vectorized")` on the same four models written as NumPyro models
  (MultivariateNormal; the linear and logistic regressions with the same priors; eight schools non-centred with
  HalfCauchy(5)), float32 (`jax_enable_x64` off). Compare posterior means and standard deviations within Monte Carlo
  error (MCSE), and ArviZ's ess_bulk and r_hat; compare the mean tree depth and divergence counts.
- **Stan (CmdStan 2.35)**, `adapt delta=0.8`, `max_depth=10`, `metric=diag_e`, the same models in Stan, 4 chains,
  1000 + 1000: the same comparisons; the warmup schedule matches Stan's windows exactly
  (`src/bayes/schedule.mojo`), so the tuned step sizes should be of the same size.
- **ArviZ 0.12** `rhat`, `ess` (bulk, tail, mean, sd, median), `mcse` (mean, sd) on stored draws: agreement to about
  1e-6 relative (ArviZ forms the autocovariance by FFT; ours lag by lag; the rank normalization uses AS241 in
  float64).
- Cost: draws per second and ESS per second against NumPyro on the same GPU (L40S) at 1, 64 and 4096 chains, and
  against CmdStan on the same CPU, at the settings above.

## Left

User models through a `mojolearn.ops` Program with the tree's autograd: the per-thread chain body cannot call the
Program executor (a Program is a host-driven sequence of launches over Session tensors). It needs a batched-chain
driver: positions of all chains as one (chains, d) tensor, each leapfrog step a forward and backward of the Program
over it, the accept and tree decisions in small kernels between them. That is its own design; it can reuse `src/bayes/schedule.mojo`, the dual averaging and Welford
bodies and the stream adapter `src/bayes/stream.mojo` unchanged.
