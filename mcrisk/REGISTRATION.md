# mcrisk: the edits to shared files the integrator makes (lane nf-montecarlo, 2026-12-01)

This lane created files only under `mcrisk/`, `bindings/mcrisk_*`, `bindings/_mojolearn_mcrisk*.mojo`,
`bindings/build_mcrisk*.sh`, `bindings/lane_tests/mcrisk.json`, `python/mojolearn/mcrisk.py`,
`python/mojolearn/tests/test_mcrisk_*.py`, `tools/identity_lanes/mcrisk.py` and `docs/families/mcrisk.md`. It edited
no existing file. Every line below is an edit of a shared file, written out exactly; the pattern followed is the pkpd
family (lane pk-ode-1), whose rows sit beside each insertion point.

## Depends on nf-randstreams

`mcrisk/streams.mojo` is the ONE adapter to the random streams. `randstreams/INTERFACE.md` was not on
`origin/lane/nf-randstreams` when this lane ran, so the adapter codes against the tree's counter-based generator
(core/philox.mojo `philox4x32_10`, core/philox_neural.mojo `neural_unit`, `neural_unit_open`,
`neural_normal_words`). When the interface lands, rewrite `mcrisk/streams.mojo` only (its five functions:
`mc_block`, `mc_normal_pair`, `mc_normal_at`, `mc_uniform_open_at`, `mc_uniform_at`; the layout in its docstring is
the contract the callers rely on: a draw is a pure function of (seed, purpose, unit, index)). Bits change on every
mcrisk lane, every column together; no other file changes.

## New files to move into place (they are written out in mcrisk/registration/)

| from | to |
|---|---|
| `mcrisk/registration/_surface_mcrisk.py` | `python/mojolearn/_surface_mcrisk.py` |
| `mcrisk/registration/_expansion_mcrisk.py` | `python/mojolearn/_expansion_mcrisk.py` |
| `mcrisk/checks/*_main.mojo` (optional) | `checks/native_tests/mcrisk_*.mojo` if the native-check runner only scans that directory |

## Generated files

- `bindings/entry/entry__mojolearn_mcrisk.mojo` and `bindings/entry/entry__mojolearn_mcrisk_host.mojo`: run
  `python3 tools/merged_bindings.py entries` after the merged_groups rows below (the entries import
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
