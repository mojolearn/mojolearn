# mcrisk: option pricing, Monte Carlo and risk (lane nf-montecarlo, 2026-12-01)

Plan group 2 of `FUTURE_FAMILIES_PLAN.md` (simulation, risk and optimization). Public module `mojolearn.mcrisk`;
bindings `_mojolearn_mcrisk` (GPU image) and `_mojolearn_mcrisk_host` (CPU column, also the family entry
`x_mcrisk_call`). Every method is written once as unit bodies (`src/mcrisk/*.mojo`) that the device kernels
(`src/mcrisk/kernels.mojo`, one thread per unit) and the host column (`src/mcrisk/host_run.mojo`, unit ranges across the
cores) both run; the per-call setup (SDE constants, the discount table, Cholesky factors, the copula's prepared
words) is computed once on the host by a shared function and handed to both columns as the same words.

Random numbers: `src/mcrisk/streams.mojo`, the one adapter to the counter-based streams (Philox4x32-10 of
`src/core/philox.mojo`, the word-to-float maps of `src/core/philox_neural.mojo`). A draw is a pure function of
(random_state, purpose, unit, index), so a path or a sample does not depend on the path count, the launch shape or the
core count. The stream words are the randstreams family's (`src/randstreams/stream.mojo`).

## Methods

| area | public names (`mojolearn.mcrisk`) | where it runs |
|---|---|---|
| closed form | `black_scholes`, `black_scholes_merton`, `delta`, `gamma`, `vega`, `theta`, `rho`, `implied_volatility` | GPU (one thread per option) and CPU |
| SDE paths | `simulate_gbm` (euler, milstein, exact), `simulate_ou` (euler, milstein = euler, exact), `simulate_heston` (full-truncation euler, milstein) | GPU (one thread per path) and CPU |
| Monte Carlo pricing | `mc_european`, `mc_asian` (arithmetic, geometric), `mc_barrier` (up/down, in/out, rebate), `mc_american` (least-squares Monte Carlo) | GPU (paths, tree sums, the per-date regression in one thread) and CPU |
| risk | `var_es`, `value_at_risk`, `expected_shortfall` (historical), `monte_carlo_var` (normal or Student t factors), `stress_test` | GPU (radix selection, tree sums, one thread per scenario) and CPU |
| copulas | `GaussianCopula`, `StudentTCopula`, `ClaytonCopula`, `GumbelCopula`, `FrankCopula`: `rvs`, `pdf`, `logpdf`, `cdf` (Archimedean), `fit_corr_param` | GPU (one thread per sample, observation or (pair, row)) and CPU |

Names, argument orders and units follow py_vollib (closed form: vega and rho per percentage point, theta per calendar
day) and statsmodels (`statsmodels.distributions.copula.api`: class names, `rvs(nobs, args, random_state)`,
`fit_corr_param`). The SDE, pricing and risk functions have no single reference API; their parameters use the field's
symbols (S0, mu, sigma, kappa, theta, xi, rho, T).

## Pinned decisions (hazard rows)

| method | decision | pinned rule |
|---|---|---|
| all | arithmetic | float32; every product `identical_mul` (never fused into an add), every quotient `identical_div`; exp, log, sqrt, pow, sin, N, N^-1, lgamma, the incomplete beta through the portable seams; every word flushed (`ftz`) |
| all | random draws | Philox4x32-10, counter (block lo, block hi, unit, purpose), key = random_state; normals by cos-only Box-Muller of word pairs; uniforms the exact 24-bit grid |
| implied_volatility | root finder steps and stop | safeguarded Newton in [1e-6, 10]; Brenner-Subrahmanyam start (midpoint if outside); f > 0 moves the upper end, f <= 0 the lower (f == 0 stops); Newton step only when vega > 1e-12 and strictly inside the bracket, else the midpoint; stop when abs(next - sigma) <= tol; NaN after maxiter |
| implied_volatility | no solution | price < intrinsic, or >= the upper bound (S e^{-qt} call, K e^{-rt} put): NaN, never iterated |
| Heston | negative variance | full truncation: v+ = max(v, 0), v == 0 (either sign) gives +0 |
| every Monte Carlo mean | payoff sum | fixed pairwise tree over the units (an odd last row carried unchanged), the same levels on every column; standard error from the tree's square sum, a negative variance from rounding reads 0 |
| mc_asian | average | over t_1 .. t_n (not t_0); geometric = S0 exp(mean of the cumulative log increments) |
| mc_barrier | monitoring | t_0 .. t_n inclusive; S == B is a hit |
| mc_american | regression | in-the-money paths only (a zero payoff is out); basis 1, S/K, (S/K)^2; tree-summed normal equations solved in one unit without pivoting; fewer than 3 in-the-money paths or a pivot <= 1e-6 of its diagonal: no regression, nobody exercises at that date |
| mc_american | exercise | strictly above the fitted continuation (equal continues); the price is the immediate payoff when that is strictly above the estimate |
| VaR / ES | quantile index | k = max(1, floor(n (1 - c) + 1e-9)), in float64 on the host; VaR = -x_(k) |
| VaR / ES | order statistic | exact integer radix selection on the order-preserving key of the float32 word (-0 below +0) |
| VaR / ES | ties | the tail is the k smallest words: the words strictly below x_(k) summed by the tree, x_(k) counted k - less times |
| monte_carlo_var | setup | Cholesky of the covariance and a = L^T w, w . mu once per call on the host; not positive definite: refused |
| gamma sampler (t scenarios, t and Clayton copulas) | accept / reject | Marsaglia-Tsang, 16 attempts on fixed stream indices, accept when log u < x^2/2 + d - d v + d log v (equal rejects), none accepted: d |
| t copula density | t quantile | bracket [-1, 1] doubled at most 64 times, then 48 bisection steps (F(mid) < p moves the lower end) |
| Frank copula | logarithmic mixing draw | Kemp's LK algorithm with its strict comparisons |
| Gumbel copula | stable mixing draw | U = pi (k + 1/2) 2^-24 strictly inside (0, pi); theta == 1 gives V = 1 |
| fit_corr_param | Kendall's tau | exact integer counts (sign tests on the words) per (pair, row), Int64 chunk sums; tau-b; Frank theta by 200 bisection steps on [1e-6, 1e4] with the Debye function by Simpson on 2000 intervals (float64, host) |

## Verification lanes (the core verify, src/core/schema/verify_lanes.d/G7.json and G10.json; the old tools/identity_lanes/mcrisk.py is deleted)

`fn-mcrisk-bs`, `fn-mcrisk-iv`, `fn-mcrisk-sde`, `fn-mcrisk-price`, `fn-mcrisk-american`, `fn-mcrisk-var`,
`fn-mcrisk-mcvar`, `fn-mcrisk-copula`: light dedicated fixtures (48 options, 64 to 512 paths of 6 to 8 steps, 9000 x 3
P&L words, 4096 scenarios, 256 samples), both sides. Fault arms: `src/mcrisk/sabotage/*.patch` (rows in
`tools/identity_lanes/coverage_sabotage.tsv`).

## Comparison against the field's reference (to measure later; not run)

| ours | reference | settings to pin |
|---|---|---|
| black_scholes(_merton), Greeks | py_vollib 1.0 (`black_scholes(_merton)`, `greeks.analytical`); QuantLib `AnalyticEuropeanEngine` | the same S, K, t, r, sigma, q; float64 reference; max abs error |
| implied_volatility | py_vollib (Let's Be Rational) | prices from known sigma; abs error in sigma, NaN count |
| simulate_gbm / ou / heston | QuantLib path generators (`GaussianPathGenerator`, `HestonProcess` with `QuadraticExponentialMartingale` off, full truncation); NumPy reference loops | the same dt, n_steps, scheme; compare moments of X_T and the strong error against the exact GBM / OU paths on the same normals |
| mc_european / mc_asian / mc_barrier | QuantLib `MCEuropeanEngine`, `MCDiscreteArithmeticAPEngine`, `MCDiscreteGeometricAPEngine`, `MCBarrierEngine` (pseudo-random, antithetic on/off); closed forms (Black-Scholes, Kemma-Vorst geometric) | the same paths count, steps, monitoring dates; price and standard error; time per million paths on the L40S |
| mc_american | QuantLib `MCAmericanEngine` (Longstaff-Schwartz, polynomial order 2, monomial basis); Longstaff-Schwartz (2001) table 1 | S 36..44, K 40, r 0.06, sigma 0.2/0.4, T 1/2, 50 dates, 100000 paths |
| var_es, monte_carlo_var | NumPy sort quantile (`np.sort`, index k - 1) and the Acerbi-Tasche mean; closed-form normal VaR and ES | the same P&L words; exact equality of VaR, relative error of ES |
| copulas | statsmodels 0.14 `GaussianCopula`, `StudentTCopula`, `ClaytonCopula`, `GumbelCopula`, `FrankCopula` (pdf, logpdf, cdf, `fit_corr_param`); scipy.stats.kendalltau (tau-b) for the counts | the same u points and data; max abs error of logpdf; fitted parameter difference |
