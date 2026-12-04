# statespace: what the integrator registers (lane nf-kalman, 2026-12-01)

Every edit below is to a SHARED file this lane did not touch. The pattern is the `fft` family's (commits d08f145863,
f9cefdb1bd) and `survival`'s. Names: lane / release family `statespace`, host family `x_statespace`, GPU binding
`_mojolearn_x_statespace`, host binding `_mojolearn_x_statespace_host`, Python module `mojolearn.statespace`.

## Files this lane created outside the brief's patterns (new, family-named; nobody else writes them)

- `bindings/_mojolearn_x_statespace.mojo`, `bindings/_mojolearn_x_statespace_host.mojo`: the module bodies
  (`bindings/build_host_family.sh` requires `bindings/_mojolearn_<family>_host.mojo`).
- `bindings/build_x_statespace.sh` (copy of `build_x_survival.sh`), `bindings/build_x_statespace_host.sh` (the
  two-line shim to `build_host_family.sh x_statespace`).
- `python/mojolearn/_surface_statespace.py`, `python/mojolearn/_expansion_statespace.py`: host_surface.py reads
  `_surface_<lane>.py` and the smoke imports `_expansion_<lane>` by these names.
- The native-check wrappers live in `statespace/checks/native/`; the runner reads only `checks/native_tests/`:
  `git mv statespace/checks/native/statespace_kalman.mojo checks/native_tests/statespace_kalman.mojo` and
  `git mv statespace/checks/native/statespace_device.mojo checks/native_tests/statespace_device.mojo`
  (`# native-check: cpu` and `# native-check: gpu`; the suites stay in `statespace/checks/`).

## Generated files

- the per-binding build (`tools/merged_bindings.py entry`) (after the merged_groups edit) writes
  `build/entry/entry__mojolearn_x_statespace.mojo` and `build/entry/entry__mojolearn_x_statespace_host.mojo`.
- `tools/release_families.py derive` fills `lanes` / `lane_shared` for fn-statespace-kf, fn-statespace-nl,
  fn-statespace-uc (declared `statespace` in `bindings/lane_tests/statespace.json`).

## bindings/merged_groups.json

- `dirs.identical.groups`: `"_mojolearn_native_statespace": ["_mojolearn_x_statespace"]` (after
  `_mojolearn_native_fft`).
- `dirs.fast.groups`: `"_mojolearn_native_statespace": ["_mojolearn_x_statespace"]` (after `_mojolearn_native_fft`).
- `dirs.host.groups`: `"_mojolearn_native_x_statespace_host": ["_mojolearn_x_statespace_host"]` (after
  `_mojolearn_native_x_fft_host`).
- `darwin_metal1`: append `"_mojolearn_x_statespace"` (its build script passes `--target-accelerator metal:1`).
- `_doc`: one line, "2026-12-01 (lane nf-kalman): _mojolearn_native_statespace and _mojolearn_native_x_statespace_host
  hold the state-space bindings (release family statespace), one member each; new sources, no peak recorded yet."

## bindings/development_groups.json

- `groups.identical`: `"x_statespace": ["_mojolearn_x_statespace"]` (after `x_fft`).
- `groups.host`: `"x_statespace": ["_mojolearn_x_statespace_host"]` (after `x_fft`).

## bindings/release_families.json

- `families`: `"statespace": ["_mojolearn_x_statespace", "_mojolearn_x_statespace_host"]` (after `fft`).
- `python.rules`: `["statespace.py", "statespace"]`, `["_surface_statespace.py", "statespace"]`,
  `["_expansion_statespace.py", "statespace"]`.
- then `tools/release_families.py derive` (above).

## python/mojolearn/__init__.py

- the lazy table (beside `"fft": None,`):
  `# lane nf-kalman (2026-12-01): Kalman filters, smoothers and structural models, loaded on first touch` /
  `"statespace": None,`
- `__all__` (beside `"fft",`): `"statespace",`

## python/mojolearn/_families.py

- beside `"fft",`: `# lane nf-kalman (2026-12-01): mojolearn.statespace is lazy; load_all() (verify) loads it` /
  `"statespace",`

## python/mojolearn/host_surface.py

- `EXPANSION_LANES`: append `# lane nf-kalman (2026-12-01): mojolearn.statespace, _surface_statespace.py` /
  `"statespace",`

## python/mojolearn/_host_routes.py

- both binding-name tuples (beside `'_mojolearn_x_fft',`): `'_mojolearn_x_statespace',`
- both GPU -> host maps (beside `'_mojolearn_x_fft': '_mojolearn_x_fft_host',`):
  `'_mojolearn_x_statespace': '_mojolearn_x_statespace_host',`

## Packaging, wheel and smoke lists, Linux qualification set, build peaks, GitHub build rows

The same rows `_mojolearn_x_fft` / `_mojolearn_x_fft_host` have in each list (the integrator's
`rg -l '_mojolearn_x_fft'` over `packaging/`, `tools/`, `.github/` gives them), with `x_fft` -> `x_statespace`.
`SUPPORT_MATRIX.md` row: `| x_statespace | \`_mojolearn_x_statespace_host.so\` | \`_mojolearn_x_statespace\` |
fn-statespace-kf, fn-statespace-nl, fn-statespace-uc | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`.
`tools/bench_board_families.py`: no row until a board recipe exists.

## tools/identity_lanes/coverage_sabotage.tsv (patches are in statespace/sabotage/)

```
coverage-statespace-kf-update	statespace/sabotage/kf_update.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-nl,fn-statespace-uc	statespace/kalman.mojo kf_update_v (the covariance-form update of the extended filter's covariance form and of the structural likelihood after its exact diffuse burn, both columns; the linear filter runs the square-root form since lane fix-statespace-sqrt, 2026-12-04) subtracts K R K' in the Joseph posterior (lane nf-kalman, 2026-12-01). Not yet measured.
coverage-statespace-ll-cpu	statespace/sabotage/ll_host.patch	build_x_statespace_host	cpu	fn-statespace-kf,fn-statespace-nl	statespace/host.mojo _host_run sums each filter's log-likelihood terms from the wrong offset on the host column (lane nf-kalman, 2026-12-01); the device is untouched. Not yet measured.
coverage-statespace-ll-gpu	statespace/sabotage/ll_device.patch	build_x_statespace	gpu	fn-statespace-kf,fn-statespace-nl	statespace/device.mojo ss_ll_kernel sums each filter's terms from the wrong offset on the device (lane nf-kalman, 2026-12-01); the host column is untouched. Not yet measured.
coverage-statespace-info	statespace/sabotage/info_update.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-kf	statespace/kalman.mojo kf_info_one subtracts H' R^-1 H in the information update (lane nf-kalman, 2026-12-01): the lane's info part moves or refuses on both sides. Not yet measured.
coverage-statespace-sigma	statespace/sabotage/ukf_sigma.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-nl	statespace/nonlinear.mojo _sigma makes the negative sigma points equal the positive ones (lane nf-kalman, 2026-12-01): every unscented part moves on both sides. Not yet measured.
coverage-statespace-rank1	statespace/sabotage/rank1_downdate.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-nl	statespace/mat.mojo chol_rank1 updates where it should downdate (lane nf-kalman, 2026-12-01): the square-root unscented parts move or refuse on both sides. Not yet measured.
coverage-statespace-ekf-sqrt	statespace/sabotage/ekf_sqrt_update.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-kf,fn-statespace-nl,fn-statespace-uc	statespace/kalman.mojo sqrt_update (the square-root measurement update of the linear filter, the structural smoother's filter and the square-root extended filter, both columns; moved there from nonlinear.mojo by lane fix-statespace-sqrt, 2026-12-04) subtracts the correction Kb L^-1 v (lane nf-kalman, 2026-12-01). Not yet measured.
coverage-statespace-uc-diffuse	statespace/sabotage/uc_diffuse.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-uc	statespace/structural.mojo uc_loglik removes information in the diffuse phase (lane nf-kalman, 2026-12-01): every structural part moves or refuses on both sides. Not yet measured.
```

## tools/identity_lanes/coverage_endpoints_declared.tsv

```
mojolearn.statespace.KalmanFilter.filter	fn-statespace-kf	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.KalmanFilter.smooth	fn-statespace-kf	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.KalmanFilter.loglikelihood	fn-statespace-kf	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.KalmanFilter.filter_information	fn-statespace-kf	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.ExtendedKalmanFilter.filter	fn-statespace-nl	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.ExtendedKalmanFilter.loglikelihood	fn-statespace-nl	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.UnscentedKalmanFilter.filter	fn-statespace-nl	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.UnscentedKalmanFilter.loglikelihood	fn-statespace-nl	called by the lane (nf-kalman, 2026-12-01)
mojolearn.statespace.UnobservedComponents.fit	fn-statespace-uc	called by the lane (nf-kalman, 2026-12-01)
```

## tools/identity_break.py

Nothing: the three lanes are new (no LANE_REVISIONS entry, no floor). Their references are RECORD OWED at the
release.

## Docs site and README

- `docs-site`: a page for `mojolearn.statespace` listing `KalmanFilter`, `ExtendedKalmanFilter`,
  `UnscentedKalmanFilter`, `UnobservedComponents` (and `UnobservedComponentsResults`), from their docstrings; only
  after the release's verification records the three lanes (until then list the module in `docs-site/api_exclude.txt`:
  `statespace	new family, not yet verified`).
- README table row: `| State space | KalmanFilter (filter, RTS smoother, information filter), ExtendedKalmanFilter,
  UnscentedKalmanFilter (covariance and square-root forms), UnobservedComponents | pykalman, filterpy, statsmodels |`.

## Depends on other nf lanes

None. The Kalman bodies are this lane's own; a later `nf-*` family that needs a Kalman filter (an ensemble Kalman
filter, a dynamic factor model) should call `statespace/kalman.mojo` (`kf_filter_one`, the square-root
`sqrt_predict` / `sqrt_update`, `kf_smooth_one`; `kf_update_v` is the covariance form) rather than copy them. Cholesky / Gauss-Jordan here are small per-thread bodies, not the `cholesky/`
family's batched GPU factorization (different shape: one tiny matrix per thread).

## What to build and run (orchestrator)

1. `-O0` check: the two bindings (`build_x_statespace_host.sh`, then `build_x_statespace.sh` on the GPU targets).
2. Native checks: `checks/native_tests/statespace_kalman.mojo` (cpu) and `statespace_device.mojo` (gpu).
3. `pytest python/mojolearn/tests/test_statespace_kalman.py`.
4. GPU smoke: the three lanes once on each side. Sabotage patches: `git apply --check` each (static).


## Coverage round (2026-12-01)

Lane cov-nf-a (code only, nothing run). Four arms on bodies that had none (the time update, the smoother, the extended filter's turn Jacobian, the structural fit's simplex). Digest: `UnobservedComponentsResults` gains `digest_` and `training_digest_` (python/mojolearn/_digest_rows_statespace.py; the door sets the fitted flag, bindings/statespace_door.mojo `_uc_finish`); KalmanFilter, ExtendedKalmanFilter and UnscentedKalmanFilter refuse `digest_` in words (no fitted state). The lane `fn-statespace-uc` gains both digests in its parts.

### tools/identity_lanes/coverage_sabotage.tsv

Append after the family's block (TAB separated: arm, patch, bindings, side, lanes, why). Until these rows are in, the
new patches read `SABPATCH ORPHAN` in `tools/sabotage_patches_apply_check.py`; every patch applies to
`lane/cov-nf-a` with `git apply --check`. Release only (built and run with the release's sabotage arms).

```
coverage-statespace-kf-predict	statespace/sabotage/kf_predict_order.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-kf,fn-statespace-nl,fn-statespace-uc	statespace/kalman.mojo sqrt_predict (the square-root time update of every linear filter, the structural smoother's filter and the square-root extended filter, both columns) forms F' S_f in place of F S_f: every filtered, smoothed and scored part moves (lane cov-nf-a, 2026-12-01; re-anchored by lane fix-statespace-sqrt, 2026-12-04). Not yet measured.
coverage-statespace-rts	statespace/sabotage/rts_gain_sign.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-kf,fn-statespace-uc	statespace/kalman.mojo kf_smooth_one (the square-root Rauch-Tung-Striebel pass, both columns) adds the predicted mean to the next smoothed one: the smooth, per, b8 and b16 parts and the structural smoothed states move (lane cov-nf-a, 2026-12-01; re-anchored by lane fix-statespace-sqrt, 2026-12-04). Not yet measured.
coverage-statespace-ekf-jacobian	statespace/sabotage/ekf_turn_jacobian.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-nl	statespace/nonlinear.mojo nl_fjac (the constant-turn Jacobian of the extended filters, both columns) loses the sign of one entry: the ekf and ekf_sqrt parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-statespace-uc-nm	statespace/sabotage/uc_nm_expand.patch	build_x_statespace,build_x_statespace_host	cpu+gpu	fn-statespace-uc	statespace/structural.mojo uc_fit_one (the Nelder-Mead search of every structural fit, both columns) expands by 3 in place of 2: the fitted variances and every part after them move (lane cov-nf-a, 2026-12-01). Not yet measured.
```

### tools/identity_break.py

Nothing: the family's lanes have never been recorded (RECORD OWED), so the parts this lane added need no
`LANE_REVISIONS` entry. Bits change for those lanes' digests (new parts); the kernels' bits do not change.

### docs/api/DIGEST_FIELDS.md

Regenerate (`python tools/gen_digest_fields.py`): the family's digest rows module is new or changed. The module
matches the `_digest_rows_*.py` rule of bindings/release_families.json (shared): no family-map edit.
