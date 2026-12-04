# portfolio: what the integrator registers (lane nf-portfolio-rsf, 2026-12-01)

The lane created files only under its own paths. Every edit below is to a shared file or a rename the lane could not
make; each is exact. Release family name: `portfolio`. Bindings: `_mojolearn_x_portfolio` (GPU) and
`_mojolearn_x_portfolio_host` (CPU column). Public module: `mojolearn.portfolio` (min_variance, mean_variance,
max_sharpe, risk_parity, PortfolioResult). Nothing here is compiled or run yet.

## 1. Renames (git mv)

| lane file | registered name | why |
|---|---|---|
| `bindings/portfolio_binding_door.mojo` | `bindings/_mojolearn_x_portfolio.mojo` | per-binding build reads `bindings/_mojolearn_<name>.mojo` |
| `bindings/portfolio_binding_host_door.mojo` | `bindings/_mojolearn_x_portfolio_host.mojo` | `bindings/build_host_family.sh x_portfolio` |
| `bindings/portfolio_build_x.sh` | `bindings/build_x_portfolio.sh` | its lock re-exec names that path |
| `bindings/portfolio_build_x_host.sh` | `bindings/build_x_portfolio_host.sh` | the host shim convention |
| `python/mojolearn/_portfolio_surface.py` | `python/mojolearn/_surface_portfolio.py` | host_surface reads `_surface_<lane>.py` |
| `python/mojolearn/_portfolio_expansion.py` | `python/mojolearn/_expansion_portfolio.py` | the expansion-door convention |

After the renames: the per-binding build (`tools/merged_bindings.py entry`) writes `build/entry/entry__mojolearn_x_portfolio.mojo`
and `entry__mojolearn_x_portfolio_host.mojo`.

## 2. bindings/merged_groups.json

- `dirs.fast.groups`: `"_mojolearn_native_portfolio": ["_mojolearn_x_portfolio"]`
- `dirs.identical.groups`: `"_mojolearn_native_portfolio": ["_mojolearn_x_portfolio"]`
- `dirs.host.groups`: `"_mojolearn_native_portfolio_host": ["_mojolearn_x_portfolio_host"]`
- `darwin_metal1`: append `"_mojolearn_x_portfolio"`
- a `_doc` line: `"2026-12-01 (lane nf-portfolio-rsf): _mojolearn_native_portfolio / _host hold the portfolio family (minimum variance, mean-variance, maximum Sharpe, risk parity); they compile optimize/qp_body.mojo, optimize/linalg_body.mojo, optimize/words.mojo and pmx/words.mojo in (the one ADMM body) and import helpers from bindings/optimize_door.mojo; new sources, no build has recorded a peak."`

## 3. bindings/development_groups.json

- `groups.identical`: `"x_portfolio": ["_mojolearn_x_portfolio"]`
- `groups.host`: `"x_portfolio": ["_mojolearn_x_portfolio_host"]`

## 4. bindings/release_families.json

- `families`: `"portfolio": ["_mojolearn_x_portfolio", "_mojolearn_x_portfolio_host"]`
- `python` rules: `["portfolio.py", "portfolio"]`, `["_surface_portfolio.py", "portfolio"]`,
  `["_expansion_portfolio.py", "portfolio"]`
- `lanes` / `lane_shared`: derived (`python3 tools/release_families.py derive --write`); the declaration
  `bindings/lane_tests/portfolio.json` (created) sets both lanes to `portfolio`.
- The change rule: a change to `optimize/qp_body.mojo`, `optimize/linalg_body.mojo`, `optimize/words.mojo`,
  `pmx/words.mojo` or `bindings/optimize_door.mojo` changes the portfolio bindings too (they are compiled in); the
  binding's source closure must show them so the release rebuilds and re-records portfolio with optimize.

## 5. Python registries

- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: append
  `# lane nf-portfolio-rsf (2026-12-01): mojolearn.portfolio (_surface_portfolio.py)` / `"portfolio",`
- `python/mojolearn/__init__.py` `_LAZY_NAMES`: `"portfolio": None,` (with the comment
  `# lane nf-portfolio-rsf (2026-12-01): portfolio construction (mojolearn.portfolio)`), and `"portfolio"` in
  `__all__` beside `"optimize"`.
- `python/mojolearn/_host_routes.py`: regenerate (it gains `_mojolearn_x_portfolio` in `EXPANSION_GPU_BINDINGS`
  'all' and 'classical', and `'_mojolearn_x_portfolio': '_mojolearn_x_portfolio_host'` in `ROUTED_MODULES` and
  `INFERENCE_ROUTES`), by the tool that writes it from the surface fragments.
- `SUPPORT_MATRIX.md` row (regenerated from the fragment):
  `| x_portfolio | \`_mojolearn_x_portfolio_host.so\` | \`_mojolearn_x_portfolio\` | fn-portfolio-qp, fn-portfolio-risk-parity | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`
- `tools/release_github_build.py` job table: `("host", "_mojolearn_native_portfolio_host", "cuda"): 10`,
  `("host", "_mojolearn_native_portfolio_host", "hip"): 10` beside the optimize host rows (the optimize host's
  starting peak; no RECORDED_UNIT_PEAK_GIB row until a build records one), and any packaging list that enumerates
  host bindings by name (grep for `_mojolearn_x_optimize_host` and add `_mojolearn_x_portfolio_host` beside each).
- `tools/bench_board_families.py`: no row (nothing measured yet).

## 6. Verification

- Lanes (fragment `tools/identity_lanes/portfolio.py`, created): `fn-portfolio-qp`, `fn-portfolio-risk-parity`.
  `tools/identity_break.py` `LANE_REVISIONS` (new lanes, RECORD OWED):
  ```
      "fn-portfolio-qp": "nf-portfolio-rsf-20261201-1",
      "fn-portfolio-risk-parity": "nf-portfolio-rsf-20261201-1",
  ```
  No fixture floor (no revision names a size).
- `tools/identity_lanes/coverage_endpoints_declared.tsv` rows (TAB separated: endpoint, lane, why):
  - `mojolearn.portfolio.min_variance.call	fn-portfolio-qp	the portfolio lane calls it through ml.portfolio (lane nf-portfolio-rsf, 2026-12-01)`
  - `mojolearn.portfolio.mean_variance.call	fn-portfolio-qp	the portfolio lane calls it through ml.portfolio (utility and target-return forms)`
  - `mojolearn.portfolio.max_sharpe.call	fn-portfolio-qp	the portfolio lane calls it through ml.portfolio (lane nf-portfolio-rsf, 2026-12-01)`
  - `mojolearn.portfolio.risk_parity.call	fn-portfolio-risk-parity	the portfolio lane calls it through ml.portfolio (lane nf-portfolio-rsf, 2026-12-01)`
- `tools/identity_lanes/coverage_sabotage.tsv` rows (TAB separated: arm, patch, bindings, side, lanes, why); every
  patch passed `git apply --check` against the lane's head:

| arm | patch | bindings | side | lanes | why |
|---|---|---|---|---|---|
| coverage-portfolio-qp-p00-gpu | portfolio/sabotage/qp_p00_gpu.patch | build_x_portfolio | gpu | fn-portfolio-qp | portfolio/qp_form.mojo `pf_qp_problem` raises the formed P's entry (0, 0) by 1e-3 on the GPU bindings only: every solved part's weights move on the device side. Lane nf-portfolio-rsf, 2026-12-01. Not yet measured. |
| coverage-portfolio-qp-budget-cpu | portfolio/sabotage/qp_budget_cpu.patch | build_x_portfolio_host | cpu | fn-portfolio-qp | portfolio/qp_form.mojo `_form_rows_box` raises the budget row's upper bound by 1e-3 on the CPU bindings only: the minimum variance and mean-variance parts move on the host side. Not yet measured. |
| coverage-portfolio-rp-start-cpu | portfolio/sabotage/rp_start_cpu.patch | build_x_portfolio_host | cpu | fn-portfolio-risk-parity | portfolio/rp_body.mojo starts at x_i = b_i (hazard row R4 without the volatility) on the CPU bindings only: every solved part's iterations and weights move. Not yet measured. |
| coverage-portfolio-rp-tol-gpu | portfolio/sabotage/rp_tol_gpu.patch | build_x_portfolio | gpu | fn-portfolio-risk-parity | portfolio/rp_body.mojo scales R3's residual by 0.1 (a test ten times looser) on the GPU bindings only: the sweep counts and weights move. Not yet measured. |

  The optimize QP arms (`coverage-optimize-qp-projection-gpu`, `coverage-optimize-qp-backsolve-cpu`) also move
  `fn-portfolio-qp` (the same body is compiled into the portfolio images): add `fn-portfolio-qp` to their lanes
  column, with `build_x_portfolio` / `build_x_portfolio_host` in their bindings column, when the sabotage runner
  can rebuild two bindings for one arm; otherwise leave them as they are.
- Native checks: `portfolio/checks/portfolio_suite.mojo` (`run_checks()`), standalone wrapper
  `portfolio/checks/portfolio_check.mojo`. For the native-checks runner create `checks/native_tests/portfolio_check.mojo` (not `portfolio.mojo`: a check named like its package cannot import it):

```
# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The portfolio family's native checks (portfolio/checks/portfolio_suite.mojo, lane nf-portfolio-rsf)."""
from portfolio.checks.portfolio_suite import run_checks


def main() raises:
    run_checks()
```

- Python boundary tests: `python/mojolearn/tests/test_portfolio_boundary.py` (created; needs the built bindings).

## 7. Docs

- `docs-site/user_guide/portfolio.md` (new page, from docs/families/portfolio.md's "Methods" section, user voice)
  and `portfolio` in `docs-site/user_guide/index.md`'s toctree after `optimization`. Until the lanes are recorded and
  the comparison of docs/families/portfolio.md is run, list `mojolearn.portfolio.min_variance`, `mean_variance`,
  `max_sharpe`, `risk_parity` in `docs-site/api_exclude.txt` with reason "new family portfolio, not yet verified".
- README table row, after "optimization", when verified:
  `| portfolios | minimum variance, mean-variance, maximum Sharpe ratio (on the QP solver) and risk parity, batched on the GPU |`

## 8. Builds the orchestrator runs (after the renames and registrations)

- `bindings/build_x_portfolio.sh` (NVIDIA, AMD, Apple: the GPU image) and `bindings/build_x_portfolio_host.sh`.
- The laptop `-O0` check: both units, plus `portfolio/checks/portfolio_check.mojo` with and without
  `-D MOJOLEARN_COLUMN_CPU`.

## 9. Depends on

- The optimize family (lane nf-lpqp, already on `lane/post090-next`): `optimize/qp_body.mojo` (`opt_qp_problem`,
  `opt_qp_scratch`), `optimize/linalg_body.mojo` (`PF`, `PI`, `opt_abs`, `opt_is_nan`, `opt_sqrt`, `opt_dot`),
  `optimize/words.mojo` (`QW_*`, `QI_*`, `QP_SOLVED`, `QP_MAX_ITER`), and in the door `bindings/optimize_door.mojo`
  (`_opt_int`, `_opt_real`, `_opt_admit`, `OptBatch`, `_batched`, `_tail`, `_check_dim`, `_out_shape`, `_f32_at`,
  `_inf32`, `_is_pair_seq`, `_python_error`, `_positive`), imported, not copied. A signature change to any of these
  updates portfolio in the same change.
- No other nf lane.
