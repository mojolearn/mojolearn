# Quantitative finance

Two modules cover pricing, risk and allocation. `mojolearn.mcrisk` prices options in closed form and by
Monte Carlo and measures the risk of a portfolio; its closed-form names and units follow `py_vollib`.
`mojolearn.portfolio` chooses portfolio weights, with the meanings of PyPortfolioOpt. The copulas follow
`statsmodels`.

| Task | Use |
|---|---|
| Price a European option | `mcrisk.black_scholes`, `mcrisk.black_scholes_merton` (a dividend yield) |
| Greeks and implied volatility | `mcrisk.delta`, `gamma`, `vega`, `theta`, `rho`, `mcrisk.implied_volatility` |
| Simulate paths | `mcrisk.simulate_gbm`, `simulate_ou`, `simulate_heston` |
| Price by Monte Carlo | `mcrisk.mc_european`, `mc_asian`, `mc_barrier`, `mc_american` (Longstaff-Schwartz) |
| Risk of a P&L sample or a portfolio | `mcrisk.var_es`, `value_at_risk`, `expected_shortfall`, `monte_carlo_var`, `stress_test` |
| Dependence between risk factors | `GaussianCopula`, `StudentTCopula`, `ClaytonCopula`, `FrankCopula`, `GumbelCopula` |
| Portfolio weights | `portfolio.min_variance`, `mean_variance`, `max_sharpe`, `risk_parity`, `min_cvar` |

## Price an option

```python
from mojolearn import mcrisk

# a one-year call struck at the money: spot 100, rate 5 %, volatility 20 %
price = mcrisk.black_scholes("c", 100.0, 100.0, 1.0, 0.05, 0.2)
print(round(price, 4))   # 10.4506
```

The arguments are the flag (`"c"` or `"p"`), spot, strike, time to expiry in years, rate and volatility.
Each may be an array; the result then has the broadcast shape. `mcrisk.implied_volatility(price, S, K, t,
r, flag)` inverts the formula, and returns NaN where no volatility gives the price.

The Monte Carlo pricers take `n_paths=` and `random_state=`, the seed of the paths.

## Choose portfolio weights

```python
import numpy as np
from mojolearn import portfolio

cov = np.array([[1.0, 0.0],
                [0.0, 4.0]])          # two uncorrelated assets, variances 1 and 4

result = portfolio.min_variance(cov)
print(result.weights)   # about [0.8 0.2]
print(result.status)    # solved
```

The result also carries `variance`, `volatility`, `risk_contributions` and, when you pass expected
returns `mu`, `expected_return` and `sharpe_ratio`. `weight_bounds=(0.0, 0.7)` bounds every weight, and a
pair of arrays bounds each asset separately.
