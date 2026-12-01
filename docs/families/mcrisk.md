# mcrisk: option pricing, Monte Carlo and risk (lane nf-montecarlo, 2026-12-01)

Plan group 2 of `FUTURE_FAMILIES_PLAN.md` (simulation, risk and optimization). Public module `mojolearn.mcrisk`;
bindings `_mojolearn_mcrisk` (GPU image) and `_mojolearn_mcrisk_host` (CPU column, also the family entry
`x_mcrisk_call`). Every method is written once as unit bodies (`mcrisk/*.mojo`) that the device kernels (one thread
per unit) and the host column (unit ranges across the cores) both run.

## Methods

### Closed form (mcrisk/bs.mojo)

`black_scholes`, `black_scholes_merton`, `delta`, `gamma`, `vega`, `theta`, `rho`, `implied_volatility`. Names,
argument order and Greek units follow py_vollib (vega and rho per percentage point, theta per calendar day).

## Pinned decisions (hazard rows)

| method | decision | pinned rule |
|---|---|---|
| implied_volatility | root finder steps and stop | safeguarded Newton in [1e-6, 10]; Brenner-Subrahmanyam start (midpoint if outside); f > 0 moves the upper end, f <= 0 the lower (f == 0 stops); Newton step only when vega > 1e-12 and strictly inside the bracket, else midpoint lo + (hi - lo) / 2; stop when abs(next - sigma) <= tol; NaN after maxiter |
| implied_volatility | no solution | price < intrinsic, or >= the upper bound (S e^{-qt} call, K e^{-rt} put): NaN, never iterated |
| all | arithmetic | float32; every product `identical_mul` (no fused multiply-add), quotient `identical_div`, exp / log / sqrt / N / N^-1 through the portable seams; every word flushed (`ftz`) |

## Comparison against the field's reference (to measure later; not run)

| ours | reference | settings to pin |
|---|---|---|
| black_scholes(_merton), Greeks | py_vollib 1.0 (`py_vollib.black_scholes(_merton)`, `greeks.analytical`) and QuantLib `AnalyticEuropeanEngine` | the same S, K, t, r, sigma, q; float64 reference, report max abs error |
| implied_volatility | py_vollib (`Let's Be Rational`) | prices generated from known sigma; report abs error in sigma and the count of NaN answers |
