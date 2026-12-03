# mcrisk: the edits to shared files the integrator makes (lane nf-montecarlo, 2026-12-01)

This lane created files only under `mcrisk/`, `bindings/mcrisk_*`, `bindings/_mojolearn_mcrisk*.mojo`,
`bindings/build_mcrisk*.sh`, `bindings/lane_tests/mcrisk.json`, `python/mojolearn/mcrisk.py`,
`python/mojolearn/tests/test_mcrisk_*.py`, `tools/identity_lanes/mcrisk.py` and `docs/families/mcrisk.md`. It edited
no existing file. Every line below is an edit of a shared file, written out exactly; the pattern followed is the pkpd
family (lane pk-ode-1), whose rows sit beside each insertion point.

## Depends on nf-randstreams

`mcrisk/streams.mojo` is the ONE adapter to the random streams. Since nf-integrate-1 (2026-12-01) it codes against
`randstreams/INTERFACE.md` (`randstreams/stream.mojo`: `rs_stream_words`, `rs_block`, `rs_word`, `rs_unit`,
`rs_unit_open`, `rs_normal_words`), each (purpose, unit) its own stream `(purpose << 32) | unit`. That counter is the
one the adapter used before (block_lo, block_hi, unit, purpose) and the word maps are the same bodies, so the words
did not change. The mcrisk build therefore depends on `randstreams/stream.mojo`.

## New files to move into place (they are written out in mcrisk/registration/)

| from | to |
|---|---|
| `mcrisk/registration/_surface_mcrisk.py` | `python/mojolearn/_surface_mcrisk.py` |
| `mcrisk/registration/_expansion_mcrisk.py` | `python/mojolearn/_expansion_mcrisk.py` |
| `mcrisk/checks/*_main.mojo` (optional) | `checks/native_tests/mcrisk_*.mojo` if the native-check runner only scans that directory |

## Generated files

- `build/entry/entry__mojolearn_mcrisk.mojo` and `build/entry/entry__mojolearn_mcrisk_host.mojo`: run
  the per-binding build (`tools/merged_bindings.py entry`) after the merged_groups rows below (the entries import
  `build__mojolearn_mcrisk` / `build__mojolearn_mcrisk_host` from `bindings/_mojolearn_mcrisk(_host).mojo`).
- `bindings/release_families.json` `lanes` / `lane_shared`: `python3 tools/release_families.py derive --write` after
  the family entry and python rules below.

## python/mojolearn/__init__.py

In `_LAZY_NAMES`, after the `"pharmacometrics": None,` entry:

```python
    # lane nf-montecarlo (2026-12-01): option pricing and risk (mojolearn.mcrisk), loaded on first touch
    "mcrisk": None,
```

In `__all__`, after `"pharmacometrics",`:

```python
    "mcrisk",
```

## python/mojolearn/host_surface.py

`EXPANSION_LANES`: append `"mcrisk"` (comment: `# lane nf-montecarlo (2026-12-01): mojolearn.mcrisk, _surface_mcrisk.py`).
The fragment carries GPU_BINDINGS, FAMILIES, TRAINING_LANE_NAMES and PUBLIC_PENDING_LANES (RECORD OWED: "no
reference" for every lane).

## python/mojolearn/_backend.py

The tier tuple that holds `"_mojolearn_pkpd",  # lane pk-ode-1 (2026-11-29) ...` (line ~316) and the classical-fast
set that holds `"_mojolearn_pkpd",  # lane pk-ode-1` (line ~399): add after each

```python
    # lane nf-montecarlo (2026-12-01): option pricing and risk (mojolearn.mcrisk), both tiers.
    "_mojolearn_mcrisk",
```

## python/mojolearn/_host_routes.py

Both route tables, after `'_mojolearn_pkpd': '_mojolearn_pkpd_host',`:

```python
 '_mojolearn_mcrisk': '_mojolearn_mcrisk_host',
```

## bindings/merged_groups.json

Doc line (after the pk-ode-1 line):
`"2026-12-01 (lane nf-montecarlo): _mojolearn_native_mcrisk and _mojolearn_native_mcrisk_host hold the option pricing and risk bindings (_mojolearn_mcrisk, _mojolearn_mcrisk_host; release family mcrisk), one member each: new sources, no peak recorded yet."`

In both device sets (beside `"_mojolearn_native_pkpd": ["_mojolearn_pkpd"],`):

```json
    "_mojolearn_native_mcrisk": [
     "_mojolearn_mcrisk"
    ],
```

In the host set (beside `"_mojolearn_native_pkpd_host": ["_mojolearn_pkpd_host"],`):

```json
    "_mojolearn_native_mcrisk_host": [
     "_mojolearn_mcrisk_host"
    ],
```

`darwin_metal1`: NOT a member (bindings/build_mcrisk.sh passes no `--target-accelerator` on macOS, as build_pkpd.sh).

## bindings/development_groups.json

Device groups (beside `"pkpd": ["_mojolearn_pkpd"],`): `"mcrisk": ["_mojolearn_mcrisk"],`
Host groups (beside `"pkpd": ["_mojolearn_pkpd_host"],`): `"mcrisk": ["_mojolearn_mcrisk_host"],`

## bindings/release_families.json

`families` (after `"pkpd": [...]`):

```json
  "mcrisk": [
   "_mojolearn_mcrisk",
   "_mojolearn_mcrisk_host"
  ],
```

`python.rules` (beside `["_pmx_numerics.py", "pkpd"]`; the family's python is the one module plus the fragment and the
door):

```json
   ["mcrisk.py", "mcrisk"],
   ["_surface_mcrisk.py", "mcrisk"],
   ["_expansion_mcrisk.py", "mcrisk"],
```

## Packaging

- `packaging/linux/smoke.py`: both lists that hold `"_mojolearn_pkpd",  # lane pk-ode-1`: add
  `"_mojolearn_mcrisk",  # lane nf-montecarlo (2026-12-01)`.
- `packaging/linux/pack_wheel.py`: the list that holds `"_mojolearn_pkpd",  # lane pk-ode-1 (2026-11-29)`: add
  `"_mojolearn_mcrisk",  # lane nf-montecarlo (2026-12-01)`.
- `packaging/linux/build_sets.sh`: append ` build_mcrisk.sh` to `FAST_CLASSICAL_SCRIPTS` and ` _mojolearn_mcrisk` to
  `FAST_CLASSICAL_NAMES`.
- `packaging/macos/build_release_wheel.sh`: the same two appends (the macOS lists end at `build_embedding.sh` /
  `_mojolearn_pkpd`; append after them).
- `packaging/macos/smoke.py`: a smoke function and its row after `("_mojolearn_pkpd", _pkpd),  # lane pk-ode-1`:

```python
def _mcrisk():                                           # _mojolearn_mcrisk
    c = mojolearn.mcrisk.black_scholes("c", 100.0, 100.0, 1.0, 0.05, 0.2)
    assert abs(c - 10.4506) < 2e-3, c
```

```python
    ("_mojolearn_mcrisk", _mcrisk),  # lane nf-montecarlo
```

- The host image ships through the host-family lists that already carry `_mojolearn_pkpd_host` (the wheel's host
  directory): add `_mojolearn_mcrisk_host` beside it wherever `_mojolearn_pkpd_host` is listed
  (`rg -n _mojolearn_pkpd_host packaging tools .github`).
- `tools/bench_board_families.py`: no row (the family has no board rows).
- `SUPPORT_MATRIX.md` (generated from host_surface; regenerate it, or add the row):
  `| mcrisk | `_mojolearn_mcrisk_host.so` | `_mojolearn_mcrisk` | fn-mcrisk-bs, fn-mcrisk-iv, fn-mcrisk-sde, fn-mcrisk-price, fn-mcrisk-american, fn-mcrisk-var, fn-mcrisk-mcvar, fn-mcrisk-copula | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`

## Lanes (tools/identity_lanes/mcrisk.py; declared in bindings/lane_tests/mcrisk.json)

New lanes: no `LANE_REVISIONS` entry (they have no reference yet: RECORD OWED at the next release record) and so no
floor is required by tools/fixture_floors.py. Every lane is two-sided (GPU and CPU).

| lane | what it reaches |
|---|---|
| fn-mcrisk-bs | black_scholes, black_scholes_merton, delta, gamma, vega, theta, rho |
| fn-mcrisk-iv | implied_volatility: Newton and bisection steps, NaN bounds, non-convergence |
| fn-mcrisk-sde | simulate_gbm (euler, milstein, exact), simulate_ou (euler, exact), simulate_heston (euler, milstein) |
| fn-mcrisk-price | mc_european (plain, antithetic), mc_asian (both averages), mc_barrier (four kinds, rebate) |
| fn-mcrisk-american | mc_american: the regression, the exercise test, the t_0 rule |
| fn-mcrisk-var | var_es, value_at_risk, expected_shortfall (three portfolios, ties), stress_test |
| fn-mcrisk-mcvar | monte_carlo_var: normal and Student t scenarios, the simulated P&L |
| fn-mcrisk-copula | the five copulas: rvs, logpdf / pdf, cdf, fit_corr_param |

`python/mojolearn/host_surface.py` needs nothing else: the lanes' names and pending rows are in the fragment
(`_surface_mcrisk.py`). `bindings/lane_tests/mcrisk.json` declares all eight as testing `mcrisk` only.

## Sabotage rows (tools/identity_lanes/coverage_sabotage.tsv, TAB separated)

The patches live in `mcrisk/sabotage/`; each was generated with `git diff` against this branch's file, so
`git apply --check` holds at this branch's head.

```
coverage-mcrisk-bs-halfvar	mcrisk/sabotage/bs_halfvar.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-bs,fn-mcrisk-iv	mcrisk/bs.mojo bs_core (the body both columns run) uses sigma^2 / 4 for sigma^2 / 2 in d1 (lane nf-montecarlo): every price, Greek and implied volatility moves on both sides. Not yet measured.
coverage-mcrisk-sde-drift	mcrisk/sabotage/sde_drift.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-sde	mcrisk/paths.mojo sde_step_1d drops dt from the GBM euler / milstein drift (lane nf-montecarlo): those paths move on both sides. Not yet measured.
coverage-mcrisk-tree-gpu	mcrisk/sabotage/tree_device_gpu.patch	build_mcrisk	gpu	fn-mcrisk-price,fn-mcrisk-american,fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/kernels.mojo mc_tree_kernel's first level drops the block's last row (the device column only; lane nf-montecarlo): every Monte Carlo mean and expected shortfall moves on the GPU, the host is untouched. Not yet measured.
coverage-mcrisk-tree-cpu	mcrisk/sabotage/tree_host_cpu.patch	build_mcrisk_host	cpu	fn-mcrisk-price,fn-mcrisk-american,fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/host_run.mojo mc_tree_host's first level drops the block's last row (the host column only; lane nf-montecarlo). Not yet measured.
coverage-mcrisk-lsm-continuation	mcrisk/sabotage/lsm_continuation.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-american	mcrisk/pricing.mojo lsm_decide_unit drops the (S/K)^2 term of the fitted continuation (lane nf-montecarlo): exercise decisions and the American prices move on both sides. Not yet measured.
coverage-mcrisk-var-tie	mcrisk/sabotage/var_tie.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/risk.mojo risk_finish_unit counts the quantile word k - less + 1 times (lane nf-montecarlo): every expected shortfall moves on both sides. Not yet measured.
coverage-mcrisk-select-pick	mcrisk/sabotage/select_pick.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/reduce.mojo select_pick_unit takes the first bin whose running count exceeds (not reaches) the rank (lane nf-montecarlo): the selected quantile moves on both sides. Not yet measured.
coverage-mcrisk-gamma-shape	mcrisk/sabotage/gamma_shape.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-mcvar,fn-mcrisk-copula	mcrisk/sampling.mojo _gamma_ge1 uses d = alpha - 1/4 (lane nf-montecarlo): the Student t scenarios and the t and Clayton copula samples move on both sides. Not yet measured.
coverage-mcrisk-kendall	mcrisk/sabotage/kendall_concordant.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo kt_count_unit counts a concordant pair twice (lane nf-montecarlo): every fit_corr_param moves on both sides. Not yet measured.
coverage-mcrisk-stream	mcrisk/sabotage/stream_purpose.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-sde,fn-mcrisk-price,fn-mcrisk-american,fn-mcrisk-mcvar,fn-mcrisk-copula	mcrisk/streams.mojo mc_block offsets the purpose word by one (lane nf-montecarlo): every random draw moves on both sides. Not yet measured.
```

## Native checks

`mcrisk/checks/<name>_check.mojo` (suites with `run_checks()`) and `mcrisk/checks/<name>_main.mojo` (TestSuite
wrappers, `# native-check: cpu gpu`): `bs`, `paths`, `risk`, `copula`. Each compares the host table's words with the
device table's on a GPU build (`comptime if not CPU_COLUMN_BUILD`) and with closed forms in float64. Run:
`tools/with_identical_mode.sh pixi run mojo run -I . mcrisk/checks/<name>_main.mojo` (and the CPU column with
`-D MOJOLEARN_COLUMN_CPU`). If the native-check runner reads only `checks/native_tests/`, copy the four `_main` files
there as `checks/native_tests/mcrisk_<name>.mojo`.

## Python boundary tests

`python/mojolearn/tests/test_mcrisk_bs.py`, `test_mcrisk_paths.py`, `test_mcrisk_risk.py`, `test_mcrisk_copula.py`.

## docs-site and README

- docs-site: a page for `mojolearn.mcrisk` (the module docstring and every function in `__all__`), in the API
  section beside `mojolearn.pharmacometrics`.
- README family table row: `| Option pricing and risk | mojolearn.mcrisk | Black-Scholes prices, Greeks, implied volatility; GBM, OU and Heston paths; Monte Carlo European, Asian, barrier and American (LSM) prices; VaR, ES, Monte Carlo VaR, stress tests; Gaussian, t, Clayton, Gumbel and Frank copulas | identical, fast | GPU, CPU |`
- `docs-site/api_exclude.txt`: nothing (every public name is documented) until the first record; the orchestrator
  decides whether unrecorded names stay out of docs-site until the release record.

## Shared code this family compiles in (no edits; listed for tools/release_reuse.py)

`core/philox.mojo`, `core/philox_neural.mojo` (the stream, through mcrisk/streams.mojo), `checks/numerics.mojo`,
`core/special_scalar.mojo` (lgamma), `x_prep/stats.mojo` (the incomplete beta of the Student t, with
`x_prep/common.mojo` and `x_prep/prims.mojo`), `core/host_parallel.mojo`, `core/host_finite_scan.mojo` (door),
`core/shared_slot.mojo`, the descriptor ABI files. A change to `x_prep/stats.mojo` therefore rebuilds mcrisk; if the
orchestrator prefers, `betainc` can move to `core/` (one body, both families calling it).

## Coverage round (2026-12-01)

Lane cov-nf-b (the four properties: fault arms, verifier, CPU and GPU path, digest). Edits owed to shared files:

### tools/identity_lanes/coverage_sabotage.tsv: append after the `coverage-mcrisk-stream` row (TAB separated)

Every arm sits in a body both columns compile (or in host words both columns publish), so its side is cpu+gpu and
both bindings are rebuilt. Each patch was checked with `git apply --check` on the tree at this branch.

```
coverage-mcrisk-bs-theta	mcrisk/sabotage/bs_theta.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-bs	mcrisk/bs.mojo bs_value adds the rate carry of theta instead of subtracting it (the one body both columns run, lane cov-nf-b): part theta of fn-mcrisk-bs moves on both sides.
coverage-mcrisk-iv-stop	mcrisk/sabotage/iv_stop.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-iv	mcrisk/bs.mojo bs_implied_vol answers the iterate before the last step at the stopping test (lane cov-nf-b): parts round_trip and tight of fn-mcrisk-iv move on both sides.
coverage-mcrisk-sde-params-drift	mcrisk/sabotage/sde_params_drift.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-sde	mcrisk/paths.mojo sde_params adds the Ito correction to the exact GBM log drift (lane cov-nf-b): part gbm_exact of fn-mcrisk-sde moves on both sides.
coverage-mcrisk-sde-ou-exact	mcrisk/sabotage/sde_ou_exact.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-sde	mcrisk/paths.mojo sde_step_1d decays x + theta for x - theta in the exact OU step (lane cov-nf-b): part ou_exact of fn-mcrisk-sde moves on both sides.
coverage-mcrisk-sde-heston-corr	mcrisk/sabotage/sde_heston_corr.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-sde	mcrisk/paths.mojo sde_path_unit drops the correlated part rho z1 of the Heston variance shock (lane cov-nf-b): parts heston_euler and heston_milstein of fn-mcrisk-sde move on both sides.
coverage-mcrisk-price-params-drift	mcrisk/sabotage/price_params_drift.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-price,fn-mcrisk-american	mcrisk/pricing.mojo price_params adds the dividend yield to the rate in the log drift (lane cov-nf-b): parts euro_anti of fn-mcrisk-price and call of fn-mcrisk-american (q > 0) move on both sides.
coverage-mcrisk-price-hit	mcrisk/sabotage/price_hit.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-price	mcrisk/pricing.mojo _hit puts a down barrier 2 percent higher (lane cov-nf-b): parts down_out and down_in of fn-mcrisk-price move on both sides.
coverage-mcrisk-price-asian	mcrisk/sabotage/price_asian.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-price	mcrisk/pricing.mojo price_path_payoff divides the arithmetic average by n_steps + 1 (lane cov-nf-b): part asian of fn-mcrisk-price moves on both sides.
coverage-mcrisk-price-antithetic	mcrisk/sabotage/price_antithetic.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-price	mcrisk/pricing.mojo price_unit halves the antithetic pair's mean (lane cov-nf-b): part euro_anti of fn-mcrisk-price moves on both sides.
coverage-mcrisk-price-stderr	mcrisk/sabotage/price_stderr.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-price,fn-mcrisk-american	mcrisk/pricing.mojo price_finish divides the sample variance by n for n - 1 (host words both columns publish, lane cov-nf-b): every stderr of fn-mcrisk-price and fn-mcrisk-american moves on both sides.
coverage-mcrisk-lsm-path	mcrisk/sabotage/lsm_path.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-american	mcrisk/pricing.mojo lsm_path_unit pays the expiry cash flow at a strike 1 percent higher (lane cov-nf-b): parts put and call of fn-mcrisk-american move on both sides.
coverage-mcrisk-lsm-basis	mcrisk/sabotage/lsm_basis.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-american	mcrisk/pricing.mojo lsm_basis_unit writes x y for x^2 y in the regression row (lane cov-nf-b): the fitted continuation, the exercise decisions and parts put and call of fn-mcrisk-american move on both sides.
coverage-mcrisk-lsm-solve	mcrisk/sabotage/lsm_solve.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-american	mcrisk/pricing.mojo lsm_solve_unit halves the quadratic coefficient of the continuation (lane cov-nf-b): the exercise decisions and parts put and call of fn-mcrisk-american move on both sides.
coverage-mcrisk-lsm-final	mcrisk/sabotage/lsm_final.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-american	mcrisk/pricing.mojo lsm_final_unit discounts a plain path's cash flow over half its dates (lane cov-nf-b): parts call and deep of fn-mcrisk-american move on both sides.
coverage-mcrisk-american-now	mcrisk/sabotage/american_now.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-american	mcrisk/publish.mojo american_publish raises the pinned exercise-at-t_0 price 1 percent (host words both columns publish, lane cov-nf-b): part deep of fn-mcrisk-american moves on both sides.
coverage-mcrisk-mcvar-cholesky	mcrisk/sabotage/mcvar_cholesky.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-mcvar	mcrisk/risk.mojo mcvar_prepare halves every below-diagonal Cholesky entry (host words both columns read, lane cov-nf-b): both parts of fn-mcrisk-mcvar move on both sides.
coverage-mcrisk-mcvar-scenario	mcrisk/sabotage/mcvar_scenario.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-mcvar	mcrisk/risk.mojo scenario_unit subtracts the random part from the mean P&L (lane cov-nf-b): every scenario and both parts of fn-mcrisk-mcvar move on both sides.
coverage-mcrisk-stress	mcrisk/sabotage/stress.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var	mcrisk/risk.mojo stress_unit scales each scenario's P&L by 1.01 (lane cov-nf-b): part stress of fn-mcrisk-var moves on both sides.
coverage-mcrisk-select-init	mcrisk/sabotage/select_init.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/reduce.mojo select_init_unit starts the rank one higher (lane cov-nf-b): every VaR and ES of fn-mcrisk-var and fn-mcrisk-mcvar moves on both sides.
coverage-mcrisk-select-hist	mcrisk/sabotage/select_hist.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/reduce.mojo select_hist_unit counts every key twice (lane cov-nf-b): the selected quantile, every VaR and ES of fn-mcrisk-var and fn-mcrisk-mcvar move on both sides.
coverage-mcrisk-select-merge	mcrisk/sabotage/select_merge.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/reduce.mojo select_merge_unit leaves out each column's first chunk (lane cov-nf-b): the merged histograms, every VaR and ES of fn-mcrisk-var and fn-mcrisk-mcvar move on both sides.
coverage-mcrisk-select-tail	mcrisk/sabotage/select_tail.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-var,fn-mcrisk-mcvar	mcrisk/reduce.mojo select_tail_unit keeps the selected key in the tail block (counted twice with the finish's count_at, lane cov-nf-b): every ES of fn-mcrisk-var and fn-mcrisk-mcvar moves on both sides.
coverage-mcrisk-exponential	mcrisk/sabotage/exponential.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/sampling.mojo mc_exponential scales every Exp(1) draw by 1.01 (lane cov-nf-b): the Archimedean rvs (Clayton, Gumbel, Frank margins and the Gumbel stable draw) and their fits in fn-mcrisk-copula move on both sides.
coverage-mcrisk-gamma-boost	mcrisk/sabotage/gamma_boost.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/sampling.mojo mc_gamma's alpha < 1 boost uses u^(2/alpha) (lane cov-nf-b): the Clayton frailty (alpha 1/theta = 0.5), part clayton of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-cop-cholesky	mcrisk/sabotage/cop_cholesky.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_prepare halves every below-diagonal Cholesky entry of the correlation (host words both columns read, lane cov-nf-b): parts gauss and t of fn-mcrisk-copula move on both sides.
coverage-mcrisk-cop-t-ppf	mcrisk/sabotage/cop_t_ppf.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo t_ppf answers the bracket's low end for its midpoint (lane cov-nf-b): the Student t logpdf, part t of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-cop-frank-series	mcrisk/sabotage/cop_frank_series.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo _frank_log_series draws q with half the exponent (lane cov-nf-b): the Frank frailty, its rvs and fit in part frank of fn-mcrisk-copula move on both sides.
coverage-mcrisk-cop-gumbel-stable	mcrisk/sabotage/cop_gumbel_stable.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo _gumbel_stable uses the reciprocal exponent alpha / (1 - alpha) in Kanter's form (lane cov-nf-b): the Gumbel rvs and fit in part gumbel of fn-mcrisk-copula move on both sides.
coverage-mcrisk-cop-rvs-margin	mcrisk/sabotage/cop_rvs_margin.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_rvs_unit takes the Clayton margin's power -2/theta (lane cov-nf-b): the Clayton rvs and fit in part clayton of fn-mcrisk-copula move on both sides.
coverage-mcrisk-cop-gauss-density	mcrisk/sabotage/cop_gauss_density.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_density_unit halves the Gaussian log density's quadratic term (lane cov-nf-b): the Gaussian logpdf in part gauss of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-cop-archimedean-cdf	mcrisk/sabotage/cop_archimedean_cdf.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_density_unit takes the Clayton cdf's power -2/theta (lane cov-nf-b): the Clayton cdf in part clayton of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-cop-frank-density	mcrisk/sabotage/cop_frank_density.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_density_unit triples the Frank log density's denominator term (lane cov-nf-b): the Frank logpdf in part frank of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-cop-gumbel-cdf	mcrisk/sabotage/cop_gumbel_cdf.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_density_unit halves the Gumbel cdf's exponent (lane cov-nf-b): the Gumbel cdf in part gumbel of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-kt-chunk	mcrisk/sabotage/kt_chunk.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo kt_chunk_unit skips each chunk's first row (lane cov-nf-b): Kendall's counts and every fit_corr_param of fn-mcrisk-copula move on both sides.
coverage-mcrisk-kt-total	mcrisk/sabotage/kt_total.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo kt_total_unit adds one per chunk to every count (lane cov-nf-b): every fit_corr_param of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-tau-param	mcrisk/sabotage/tau_param.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo copula_param_from_tau uses sin(pi tau / 3) for the elliptical correlation (host words both columns publish, lane cov-nf-b): the fits of parts gauss and t of fn-mcrisk-copula move on both sides.
coverage-mcrisk-tau-b	mcrisk/sabotage/tau_b.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo kendall_tau_b counts half the discordant pairs (host words both columns publish, lane cov-nf-b): every fit_corr_param of fn-mcrisk-copula moves on both sides.
coverage-mcrisk-debye	mcrisk/sabotage/debye.patch	build_mcrisk,build_mcrisk_host	cpu+gpu	fn-mcrisk-copula	mcrisk/copula.mojo _debye1 weights the odd Simpson nodes 3 for 4 (host words both columns publish, lane cov-nf-b): the Frank root and the fit in part frank of fn-mcrisk-copula move on both sides.
```

### python/mojolearn/_digest_fields.py (owner: lane cov-audit-all)

Nothing. The copulas' rows live in the family's own `python/mojolearn/_digest_rows_mcrisk.py` (EXTRA_BY_NAME
`_Copula`: `k_dim`, `corr`, `theta`, `df`), entered by `_digest_fields.rows` at the import of `mcrisk`.

### bindings/release_families.json python rules

Nothing: `_digest_rows_*.py` is already `shared`.

### docs-site

Nothing (every mcrisk name is still in `docs-site/api_exclude.txt`). When the names are published, the five copula
classes list `digest_` and `training_digest_` from CheckMixin.
