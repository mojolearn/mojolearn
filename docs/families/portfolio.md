# The portfolio family (lane nf-portfolio-rsf, 2026-12-01)

Plan row "Portfolio construction" of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md` (group: finance; "Inherits
from the QP solver"). A NEW family `portfolio` (not a part of `mcrisk`: the Monte Carlo family has no use for the QP
solver, and its own binding keeps an edit of either family out of the other's image). Public module
`mojolearn.portfolio`; bindings `_mojolearn_x_portfolio` (GPU) and `_mojolearn_x_portfolio_host` (CPU column); one
table "mojolearn.portfolio.v1" (`portfolio/words.mojo`). Registration: `portfolio/REGISTRATION.md`.

## Methods

| public name | reference | method | columns |
|---|---|---|---|
| `min_variance(cov, mu=None, weight_bounds, budget, ...)` | PyPortfolioOpt `EfficientFrontier(mu, cov, weight_bounds).min_volatility()` | the QP `min 1/2 w'Cov w`, rows `1'w = budget`, `lo <= w <= hi`, solved by optimize's ADMM body | GPU: one thread per portfolio of a batch; CPU: one task per chunk; same body (`portfolio/qp_form.mojo`) |
| `mean_variance(mu, cov, risk_aversion, target_return=None, ...)` | `max_quadratic_utility(risk_aversion)` / `efficient_return(target_return)` | `min 1/2 delta w'Cov w - mu'w` (or `min 1/2 w'Cov w` with `mu'w >= target`), the same rows | GPU and CPU, same body |
| `max_sharpe(mu, cov, risk_free_rate, ...)` | `max_sharpe(risk_free_rate)` | the homogenized QP over (y, kappa): `(mu - rf)'y = 1`, `1'y = budget kappa`, `lo kappa <= y <= hi kappa`, `kappa >= 0`; `w = y / kappa` | GPU and CPU, same body |
| `risk_parity(cov, risk_budget=None, mu=None, ...)` | riskParityPortfolio (R) vanilla risk budgeting, `method_init = "cyclical-spinu"` | Spinu's convex form by cyclical coordinate descent, closed-form coordinate roots | GPU and CPU, same body (`portfolio/rp_body.mojo`) |

Every array argument may carry a leading batch axis (scenarios of expected returns, resampled covariances, target
returns of a frontier, risk budgets); an argument without it is shared by the batch (stride 0). Every result is
float32: `weights`, `risk_contributions` (each asset's share of the variance), `expected_return`, `variance`,
`volatility`, `sharpe_ratio`, `status`, `status_val`, `iterations` (`portfolio/stats_body.mojo` writes the summary
for every method). The QP methods default to `eps_abs = eps_rel = 1e-5`, `max_iter = 10000`, and OSQP's defaults for
every other setting (rho 0.1, sigma 1e-6, alpha 1.6, scaling 10, adaptive rho every 25 iterations).

The QP methods do not carry a second solver: `pf_qp_problem` FORMS the program of one portfolio in its own scratch
(P, q, A, l, u) and calls `optimize/qp_body.mojo` `opt_qp_problem` (the one ADMM body of the tree, as
`mojolearn.optimize.solve_qp` runs it) with the plan words of one formed program (`pf_qp_plan`, every stride 0).
Risk parity is not a QP (the log barrier); its coordinate update is a closed-form root.

## The pinned decisions (the family's rows for the paper's hazards table)

| row | decision | what is pinned |
|---|---|---|
| P1 | bounds admission | a portfolio with `not (lo_i <= hi_i)` (a NaN bound fails it) is not solved: status -9, NaN weights |
| P2 | infinite bound in the Sharpe program | `|b| >= 1e26` makes the row free (zero coefficients, -+infinity bounds), never `infinity * kappa` |
| P3 | Sharpe scale | `w = y / kappa` only when `kappa > 0` (strict); otherwise status -8, NaN weights |
| P4 | the QP's own decisions | optimize's Q1 to Q6 (`docs/families/optimize.md`): schedule, strict stopping test, verdict order, rho update, Cholesky pivot, projection |
| R1 | risk parity sweep | i ascending, Gauss-Seidel (each update reads the updated x_j); `c_i` folded over j ascending, j != i |
| R2 | the coordinate root | `c_i >= 0`: `2 b_i / (c_i + sqrt(c_i^2 + 4 Cov_ii b_i))`; else `(sqrt(...) - c_i) / (2 Cov_ii)`; the branch on the word c_i |
| R3 | risk parity stop | after each sweep, `max_i |x_i (Cov x)_i - b_i| <= tol` (a NaN never passes); status -2 at `max_iter` |
| R4 | risk parity start | `x_i = b_i / sqrt(Cov_ii)` |
| R5 | risk parity admission | a diagonal or a budget not `> 0` (NaN fails): status -9 |
| S1 | the summary | Cov w from the upper triangle, every fold ascending; `variance = w'(Cov w)`; shares `w_i (Cov w)_i / variance`; volatility the certified sqrt seam (no clamp of a negative rounding) |

Every product is the pinned `_nd_mul` (never fused), every sum an ascending fold from +0.0, square roots the certified
seam of `checks/numerics.mojo`. Bits change: none against older code (the family is new); the device and host columns
write the same words by construction (one body, the same folds, the same Float64-to-Float32 conversion of the
settings in `pf_floats32`).

Growth of a one-bit difference (the plan's column, "inherits from the QP solver"): every QP row flips a decision
(an ADMM stopping test or a rho update one iteration earlier changes every later word); R2 and R3 flip a decision in
risk parity. The weights' error after a flip is bounded by the solver's tolerance, but the bits differ, which is why
the folds and the branches are pinned.

## Digest

The functions return arrays and plain numbers; a user compares two devices by hashing `weights` and the info fields
(the lanes do exactly that through `_functions_d`). There is no fitted object, so no `digest_`; when the tree gains a
public digest of a function result, these results need no change (every field is an array or a number).

## Comparisons owed (not run)

- `min_variance`, `mean_variance`, `max_sharpe` against PyPortfolioOpt 1.5 (`EfficientFrontier(mu, cov,
  weight_bounds=(lo, hi), solver="OSQP")` with `min_volatility()`, `max_quadratic_utility(risk_aversion)`,
  `efficient_return(target_return)`, `max_sharpe(risk_free_rate)`; cvxpy's OSQP with `eps_abs=eps_rel=1e-5`): weights
  to 1e-3, the objective to 1e-4. Expected differences: float32, the budget fixed by PyPortfolioOpt at 1 (here a
  parameter), and PyPortfolioOpt's `efficient_return` with `market_neutral`. Time: a batch of 10^4 scenarios against
  a loop of PyPortfolioOpt calls and against cvxpylayers / qpth batched on the GPU.
- `risk_parity` against riskParityPortfolio (R, `riskParityPortfolio(Sigma, b, formulation="diag")`, its
  `cyclical-spinu` initial method) and Python's `riskparityportfolio` (`RiskParityPortfolio(covariance=Sigma,
  budget=b).design()`): the risk shares to 1e-5. Time: batches of covariances against a loop.
- The comparison settings to pin: the same covariance (float32 values passed to both), the same bounds and budget,
  the reference's own solver tolerances set to the values above.

## Left (not in this lane)

- Black-Litterman (closed form; one small Cholesky solve per portfolio, `optimize/linalg_body.mojo`) and covariance
  shrinkage (Ledoit-Wolf; scikit-learn's `ledoit_wolf` names), and `fit(returns)` estimators over them; risk
  parity with bounds (a QP sequence); efficient risk (a target volatility: a second-order cone, not a QP).
