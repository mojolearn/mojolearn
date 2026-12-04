# optimize: what the integrator registers (lane nf-lpqp, 2026-12-01)

The lane created files only under its own paths. Every edit below is to a shared file or a rename the lane could not
make; each is exact. Release family name: `optimize`. Bindings: `_mojolearn_x_optimize` (GPU) and
`_mojolearn_x_optimize_host` (CPU column). Public module: `mojolearn.optimize` (solve_qp, linprog, minimize).

## 1. Renames (git mv)

| lane file | registered name | why |
|---|---|---|
| `bindings/optimize_binding_door.mojo` | `bindings/_mojolearn_x_optimize.mojo` | per-binding build reads `bindings/_mojolearn_<name>.mojo` |
| `bindings/optimize_binding_host_door.mojo` | `bindings/_mojolearn_x_optimize_host.mojo` | `bindings/build_host_family.sh x_optimize` |
| `bindings/optimize_build_x.sh` | `bindings/build_x_optimize.sh` | its lock re-exec names that path |
| `bindings/optimize_build_x_host.sh` | `bindings/build_x_optimize_host.sh` | the host shim convention |
| `python/mojolearn/_optimize_surface.py` | `python/mojolearn/_surface_optimize.py` | host_surface reads `_surface_<lane>.py` |
| `python/mojolearn/_optimize_expansion.py` | `python/mojolearn/_expansion_optimize.py` | the expansion-door convention |

(The binding files carry `_door` names in the lane only because the push hook `tools/python_free_dirs.sh` refuses a
non-boundary file under `bindings/` that imports Python.) After the renames:
the per-binding build (`tools/merged_bindings.py entry`) writes `build/entry/entry__mojolearn_x_optimize.mojo` and
`entry__mojolearn_x_optimize_host.mojo`.

## 2. bindings/merged_groups.json

- `dirs.fast.groups`: `"_mojolearn_native_optimize": ["_mojolearn_x_optimize"]`
- `dirs.identical.groups`: `"_mojolearn_native_optimize": ["_mojolearn_x_optimize"]`
- `dirs.host.groups`: `"_mojolearn_native_optimize_host": ["_mojolearn_x_optimize_host"]`
- `darwin_metal1`: append `"_mojolearn_x_optimize"` (the GPU build passes `--target-accelerator metal:1` on macOS)

## 3. bindings/development_groups.json

- `groups.identical`: `"x_optimize": ["_mojolearn_x_optimize"]`
- `groups.host`: `"x_optimize": ["_mojolearn_x_optimize_host"]`

## 4. bindings/release_families.json

- `families`: `"optimize": ["_mojolearn_x_optimize", "_mojolearn_x_optimize_host"]`
- `python` rules: `["optimize.py", "optimize"]`, `["_surface_optimize.py", "optimize"]`,
  `["_expansion_optimize.py", "optimize"]`
- `lanes` / `lane_shared`: derived (`python3 tools/release_families.py derive`); the declaration
  `bindings/lane_tests/optimize.json` (created by the lane) sets the four lanes to `optimize`.

## 5. Python registries

- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: append
  `# lane nf-lpqp (2026-12-01): mojolearn.optimize (_surface_optimize.py)` / `"optimize",`
- `python/mojolearn/__init__.py` `_LAZY_NAMES`: `"optimize": None,` (with the comment
  `# lane nf-lpqp (2026-12-01): quadratic and linear programs and the minimizers (mojolearn.optimize)`), and
  `"optimize"` in `__all__` beside `"image"`.
- `python/mojolearn/_host_routes.py`: regenerate (it gains `_mojolearn_x_optimize` in `EXPANSION_GPU_BINDINGS`
  'all' and 'classical', and `'_mojolearn_x_optimize': '_mojolearn_x_optimize_host'` in `ROUTED_MODULES` and
  `INFERENCE_ROUTES`), by the tool that writes it from the surface fragments.
- `SUPPORT_MATRIX.md` row (regenerated from the fragment):
  `| x_optimize | \`_mojolearn_x_optimize_host.so\` | \`_mojolearn_x_optimize\` | fn-optimize-qp, fn-optimize-lp-pdlp, fn-optimize-lp-simplex, fn-optimize-minimize | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`
- `tools/bench_board_families.py`: no row (nothing measured yet).

## 6. Verification

- Lanes (fragment `tools/identity_lanes/optimize.py`, created): `fn-optimize-qp`, `fn-optimize-lp-pdlp`,
  `fn-optimize-lp-simplex`, `fn-optimize-minimize`. New lanes: no `LANE_REVISIONS` entry (their reference is recorded
  once, at the release's one verification; RECORD OWED); no fixture floor (no revision names a size).
- `tools/identity_lanes/coverage_endpoints_declared.tsv` rows (TAB separated: endpoint, lane, why):
  - `mojolearn.optimize.solve_qp.call	fn-optimize-qp	the optimize lane calls it through ml.optimize (lane nf-lpqp, 2026-12-01)`
  - `mojolearn.optimize.linprog.call	fn-optimize-lp-pdlp	method='pdlp' (lane nf-lpqp); method='simplex' is fn-optimize-lp-simplex`
  - `mojolearn.optimize.minimize.call	fn-optimize-minimize	the optimize lane calls it through ml.optimize (lane nf-lpqp, 2026-12-01)`
- `tools/identity_lanes/coverage_sabotage.tsv` rows (TAB separated: arm, patch, bindings, side, lanes, why):

| arm | patch | bindings | side | lanes | why |
|---|---|---|---|---|---|
| coverage-optimize-qp-projection-gpu | optimize/sabotage/qp_projection_gpu.patch | build_x_optimize | gpu | fn-optimize-qp | optimize/qp_body.mojo `opt_qp_problem` scales the projected z by 0.999 on the GPU bindings only (comptime not MOJOLEARN_COLUMN_CPU): every part with constraints moves on the device side. Lane nf-lpqp, 2026-12-01. |
| coverage-optimize-qp-backsolve-cpu | optimize/sabotage/qp_backsolve_cpu.patch | build_x_optimize_host | cpu | fn-optimize-qp | optimize/linalg_body.mojo `opt_backward_solve` skips row 0's division on the CPU bindings only: every solved part moves on the host side. |
| coverage-optimize-pdlp-dual-gpu | optimize/sabotage/pdlp_dual_gpu.patch | build_x_optimize | gpu | fn-optimize-lp-pdlp | optimize/lp_body.mojo skips the inequality multipliers' projection y >= 0 on the GPU bindings only. |
| coverage-optimize-pdlp-restart-cpu | optimize/sabotage/pdlp_restart_cpu.patch | build_x_optimize_host | cpu | fn-optimize-lp-pdlp | optimize/lp_body.mojo takes the average as the restart candidate always (hazard row L3), CPU bindings only. |
| coverage-optimize-simplex-bland-cpu | optimize/sabotage/simplex_bland_cpu.patch | build_x_optimize_host | cpu+gpu | fn-optimize-lp-simplex | optimize/host/simplex_host.mojo `_leaving` gives an equal ratio to the LARGER basic column (hazard row S2): part beale moves. The simplex method runs on the host image on both sides, so the arm moves both (cpu+gpu: the side whose code carries it is the host image either way). |
| coverage-optimize-min-armijo-cpu | optimize/sabotage/min_armijo_cpu.patch | build_x_optimize_host | cpu | fn-optimize-minimize | optimize/min_body.mojo: the Armijo constant 0.5 (hazard row M1) on the CPU bindings only: every L-BFGS part moves on the host side. |
| coverage-optimize-min-centroid-gpu | optimize/sabotage/min_centroid_gpu.patch | build_x_optimize | gpu | fn-optimize-minimize | optimize/min_body.mojo: the Nelder-Mead centroid scaled by 0.999 (hazard row M5) on the GPU bindings only: rosen_nm and logistic_nm move on the device side. |

- Native checks: `optimize/checks/optimize_suite.mojo` (`run_checks()`), standalone wrapper
  `optimize/checks/optimize_check.mojo`. For the native-checks runner (`tools/ops/native_testsuite.sh`, which reads
  `checks/native_tests/*.mojo` with a `# native-check:` second line), create `checks/native_tests/optimize_check.mojo` (not `optimize.mojo`: a check named like its package cannot import it):

```
# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The optimize family's native checks (optimize/checks/optimize_suite.mojo, lane nf-lpqp)."""
from optimize.checks.optimize_suite import run_checks


def main() raises:
    run_checks()
```

- Python boundary tests: `python/mojolearn/tests/test_optimize_boundary.py` (created).

## 7. Docs

- `docs-site/user_guide/optimization.md` (new page, from docs/families/optimize.md's "Methods" section, user voice)
  and `optimization` in `docs-site/user_guide/index.md`'s toctree after `fft`.
- `docs-site/api_exclude.txt`: nothing (every public name is documented).
- README table row, after "signals and images":
  `| optimization | quadratic programs (OSQP's ADMM), linear programs (simplex, PDLP), L-BFGS and Nelder-Mead, batched on the GPU |`

## 8. Builds the orchestrator runs (after the renames and registrations)

- `bindings/build_x_optimize.sh` (NVIDIA, AMD, Apple: the GPU image) and `bindings/build_x_optimize_host.sh`.
- The laptop `-O0` check: both units, plus `optimize/checks/optimize_check.mojo` with and without
  `-D MOJOLEARN_COLUMN_CPU`.

## 9. Depends on

- `pmx/words.mojo` (`pmx_cholesky`, `pmx_forward_solve`): the tree's small-matrix Cholesky bodies, imported, not
  copied (AGENTS.md "One body per operation"). A pmx edit therefore changes this family's source closure; the
  release-family derivation must see `pmx/words.mojo` in both optimize units' closures.
- No other nf lane. Portfolio construction (scope item 4) is NOT in this lane (see docs/families/optimize.md
  "Left"); it is written on top of `OPT_OP_QP` and needs no other lane.

## Coverage round (2026-12-01)

Lane cov-nf-b (optimize part). Nothing compiled or run; every patch passes `git apply --check` on the tree as left.

### tools/identity_lanes/coverage_sabotage.tsv: append (TAB separated: arm, patch, bindings, side, lanes, why)

```
coverage-optimize-qp-scale-mean	optimize/sabotage/qp_scale_mean.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-qp	optimize/qp_body.mojo _qp_scale (the one body both columns run) divides the cost scaling's mean by n + 1 for n: every scaled part of fn-optimize-qp moves on both sides. Lane cov-nf-b, 2026-12-01.
coverage-optimize-qp-rho-equality	optimize/sabotage/qp_rho_equality.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-qp	optimize/qp_body.mojo _qp_rho_vec gives an equality row the inequality rho (not 1e3 rho): the parts with an equality row (doc, batch, plain) move on both sides.
coverage-optimize-qp-primal-infeasible	optimize/sabotage/qp_primal_infeasible.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-qp	optimize/qp_body.mojo _qp_primal_infeasible compares the certificate with 0 (never passes): part primal_infeasible runs to max_iter on both sides.
coverage-optimize-qp-dual-infeasible	optimize/sabotage/qp_dual_infeasible.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-qp	optimize/qp_body.mojo _qp_dual_infeasible returns False at its end (never passes): part dual_infeasible runs to max_iter on both sides.
coverage-optimize-qp-objective	optimize/sabotage/qp_objective.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-qp	optimize/qp_body.mojo _qp_original_objective takes a quarter of x'Px: info.obj_val of every solved part moves on both sides.
coverage-optimize-pdlp-scale-rows	optimize/sabotage/pdlp_scale_rows.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-lp-pdlp	optimize/lp_body.mojo _lp_scale halves every Ruiz row factor: every scaled part (all but unscaled) moves on both sides.
coverage-optimize-pdlp-norm-bound	optimize/sabotage/pdlp_norm_bound.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-lp-pdlp	optimize/lp_body.mojo _lp_norm_bound returns the larger of its two bounds, so the PDHG step is smaller: every part moves on both sides.
coverage-optimize-simplex-pivot	optimize/sabotage/simplex_pivot.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-lp-simplex	optimize/simplex_body.mojo _pivot puts the pivot row's basic value 1e-7 off (the one body both columns run): every part with a pivot moves on both sides (lane cov-nf-b; re-cut in the GPU-gap round). Not yet measured.
coverage-optimize-simplex-phase1	optimize/sabotage/simplex_phase1.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-lp-simplex	optimize/simplex_body.mojo opt_simplex_problem's phase 1 verdict (S3) never declares infeasible (the one body): part infeasible moves on both sides (lane cov-nf-b; re-cut in the GPU-gap round). Not yet measured.
coverage-optimize-min-lbfgs-gamma	optimize/sabotage/min_lbfgs_gamma.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-minimize	optimize/min_body.mojo _opt_lbfgs halves the two-loop recursion's initial Hessian scale: every L-BFGS part moves on both sides (the existing L-BFGS arm is host only).
coverage-optimize-min-nm-expansion	optimize/sabotage/min_nm_expansion.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-minimize	optimize/min_body.mojo _opt_nelder_mead expands with chi 1.5 for 2: rosen_nm and logistic_nm move on both sides (the existing Nelder-Mead arm is device only).
coverage-optimize-obj-rosenbrock	optimize/sabotage/obj_rosenbrock.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-minimize	optimize/objective_body.mojo opt_objective's Rosenbrock value takes 101 for 100: rosen_lbfgs, rosen_nm and line_search move on both sides.
coverage-optimize-obj-quadratic	optimize/sabotage/obj_quadratic.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-minimize	optimize/objective_body.mojo opt_objective's quadratic gradient reads 0.999 b: part quadratic moves on both sides.
coverage-optimize-obj-least-squares	optimize/sabotage/obj_least_squares.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-minimize	optimize/objective_body.mojo opt_objective's least-squares residual reads 0.999 b: part least_squares moves on both sides.
coverage-optimize-obj-logistic	optimize/sabotage/obj_logistic.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-minimize	optimize/objective_body.mojo opt_objective's logistic gradient reads 0.999 y: part logistic moves on both sides.
```

### python/mojolearn/_digest_rows_optimize.py (created)

`QPResult` and `QPInfo` derive from `_mode.CheckMixin` and so have `digest_` / `training_digest_`; their rows are in
the new `_digest_rows_optimize.py`, imported by `optimize.py`. The release python rule `_digest_rows_*.py -> shared`
already covers the file: no `release_families.json` edit. `optimize.py` now imports `_mode` (shared) at its import:
RUN OWED the smoke's `lane-loads` check for the four fn-optimize lanes (they must load only optimize and shared).
`OptimizeResult` (scipy's dict type) has no `digest_`: its items are not instance fields the compiled walk reads.
If the owner of `_digest_fields.py` / `_mode.py` adds a public digest call for function results, it should take a
dict (subclass) of Arrays and numbers, so `linprog` / `minimize` results are digestible by it.


## GPU-gap round (2026-12-01)

Lane cov-nf-b: `linprog(method='simplex')` runs on the GPU, batched (one LP per thread, `opt_simplex_kernel` in
optimize/device.mojo), from the one body optimize/simplex_body.mojo that the host driver also calls. Numbers are
binary64 words (core/d64_words.mojo, from lane cov-nf-c, cherry-picked into lane/cov-nf-b as 4c3643ad53: native double
on the host, core/soft_f64.mojo in the kernel, the same IEEE words). optimize/host/simplex_host.mojo is removed; the
door's CPU-only route for the simplex method is removed (`_provider` lost its `cpu_only_method` argument).

`tools/identity_lanes/coverage_sabotage.tsv`: REPLACE the row `coverage-optimize-simplex-bland-cpu` (its patch now
faults the shared body, and the host-only binding list no longer covers the device side) with:

```
coverage-optimize-simplex-bland-cpu	optimize/sabotage/simplex_bland_cpu.patch	build_x_optimize,build_x_optimize_host	cpu+gpu	fn-optimize-lp-simplex	optimize/simplex_body.mojo _leaving gives an equal ratio to the LARGER basic column (hazard row S2) in the one body both columns run: part beale moves on both sides (lane nf-lpqp; re-cut by cov-nf-b in the GPU-gap round). Not yet measured.
```

and APPEND:

```
coverage-optimize-simplex-device-gpu	optimize/sabotage/simplex_device_gpu.patch	build_x_optimize	gpu	fn-optimize-lp-simplex	optimize/device.mojo opt_simplex_kernel flips the last bit of every problem's x[0] after the body (GPU binding only): every part moves on the device side (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-optimize-simplex-host-cpu	optimize/sabotage/simplex_host_cpu.patch	build_x_optimize_host	cpu	fn-optimize-lp-simplex	optimize/host/host.mojo optimize_simplex_host flips the last bit of every problem's x[0] after the host tasks (host binding only): every part moves on the host side (lane cov-nf-b, GPU-gap round). Not yet measured.
```

The two rows `coverage-optimize-simplex-pivot` and `coverage-optimize-simplex-phase1` of the coverage round above
were re-cut onto optimize/simplex_body.mojo (both bindings, cpu+gpu).

`python/mojolearn/_surface_optimize.py` `host_modules` now names optimize/simplex_body.mojo, core/d64_words.mojo and
core/soft_f64.mojo in place of optimize/host/simplex_host.mojo: rerun the generated host-surface and family-closure
files (`tools/release_families.py derive --write`, the host-surface generator) so the x_optimize family closure
includes core/d64_words.mojo and core/soft_f64.mojo.

Bits: the host column's words are those of the removed float64 host body (the same operations in the same order;
`dmul` is `identical_mul64` on the host), except that a NaN output is now the one canonical quiet word. The device
column is new and equals the host column.
