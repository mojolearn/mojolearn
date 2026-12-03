# geostat: the shared-file edits the integrator makes (lane nf-kriging, 2026-12-01)

The lane created only its own files. Every edit below goes into a shared file at integration.

## 1. File moves (the names the build tools expect)

```
git mv bindings/geostat_build_gpu.sh  bindings/build_geostat.sh
git mv bindings/geostat_build_host.sh bindings/build_geostat_host.sh
git mv python/mojolearn/_geostat_surface.py python/mojolearn/_surface_geostat.py
```

Create the two module files the per-binding entries and merged roots import (one re-export each):

```
# bindings/_mojolearn_geostat_host.mojo
from bindings.geostat_host_door import build__mojolearn_geostat_host

# bindings/_mojolearn_geostat.mojo
from bindings.geostat_gpu_door import build__mojolearn_geostat
```

(If a re-export is refused by the merged-root generator, move the body instead:
`git mv bindings/geostat_host_door.mojo bindings/_mojolearn_geostat_host.mojo`, the same for the GPU body.)
Then the per-binding build (`tools/merged_bindings.py entry`) writes `build/entry/entry__mojolearn_geostat.mojo` and
`entry__mojolearn_geostat_host.mojo`.

## 2. Bindings and groups

- `bindings/release_families.json` "families": `"geostat": ["_mojolearn_geostat", "_mojolearn_geostat_host"]`.
- `bindings/release_families.json` "python" rules (beside the survival rows):
  `["geostat.py", "geostat"]`, `["_geostat*.py", "geostat"]`, `["_surface_geostat.py", "geostat"]`.
- `bindings/release_families.json` "lanes": run `python3 tools/release_families.py derive --write` (the four lanes
  below); the declaration `bindings/lane_tests/geostat.json` says each tests `geostat` only.
- `bindings/merged_groups.json`: a GPU group `"_mojolearn_native_geostat": ["_mojolearn_geostat"]` in both the
  identical and fast sets (as `_mojolearn_native_survival`), a host group
  `"_mojolearn_native_geostat_host": ["_mojolearn_geostat_host"]` (as `_mojolearn_native_x_survival_host`), and
  `"_mojolearn_geostat"` in the darwin_metal1 list (it is a GPU binding; the build script passes
  `--target-accelerator metal:1` on macOS). A `_doc` line: "2026-12-01 (lane nf-kriging): the geostat family's GPU
  binding _mojolearn_geostat and host binding _mojolearn_geostat_host; no build has recorded their peaks."
- `bindings/development_groups.json`: GPU `"geostat": ["_mojolearn_geostat"]`, host
  `"geostat": ["_mojolearn_geostat_host"]` (beside `x_survival`).
- `tools/release_github_build.py`: peak rows as the survival ones
  `("host", "_mojolearn_native_geostat_host", "cuda"): 14, ("host", "_mojolearn_native_geostat_host", "hip"): 13,`
  `("identical", "_mojolearn_native_geostat", "cuda"): 13, ("identical", "_mojolearn_native_geostat", "hip"): 13,`
  `("fast", "_mojolearn_native_geostat", "cuda"): 11, ("fast", "_mojolearn_native_geostat", "hip"): 11,`
  and MERGED_JOBS_PER_SET + 3 (one host, one identical, one fast compile).
- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: add `"geostat"` (comment: lane nf-kriging 2026-12-01, the
  geostat family, python/mojolearn/_surface_geostat.py); then `python3 tools/host_routes_table.py --write`
  regenerates `python/mojolearn/_host_routes.py` (it adds `'_mojolearn_geostat'` to EXPANSION_GPU_BINDINGS and the
  route `'_mojolearn_geostat': '_mojolearn_geostat_host'`).

## 3. Public names (`python/mojolearn/__init__.py`, the lazy-name table, beside the survival block)

```
# geostat (lane nf-kriging: variograms and kriging)
"vario_estimate": ".geostat", "standard_bins": ".geostat", "VariogramModel": ".geostat",
"SimpleKriging": ".geostat", "OrdinaryKriging": ".geostat", "UniversalKriging": ".geostat",
"OrdinaryKriging3D": ".geostat",
```

## 4. Verification lanes (`tools/identity_break.py`)

`LANE_REVISIONS` (all new, RECORD OWED; fixture floors: the defaults, no row in tools/fixture_floors.py needed):

```
"fn-geostat-variogram": "nf-kriging-20261201-1",
"fn-geostat-fit": "nf-kriging-20261201-1",
"fn-geostat-kriging": "nf-kriging-20261201-1",
"fn-geostat-local": "nf-kriging-20261201-1",
```

and the revision notes: `"2026-12-01 (lane nf-kriging): new lane; fixture 240 points (variogram, fit) / 200 points
and 64-300 targets (kriging)"`. The fragment is `tools/identity_lanes/geostat.py` (it loads after `functions*.py`).
Endpoint rows for `tools/identity_lanes/coverage_endpoints_declared.tsv` (name, lane, why = "called by the lane
(nf-kriging, 2026-12-01)"): `mojolearn.vario_estimate`, `mojolearn.standard_bins` -> fn-geostat-variogram;
`mojolearn.VariogramModel.__init__`, `.fit`, `.variogram`, `.covariance` -> fn-geostat-fit;
`mojolearn.OrdinaryKriging.__init__`, `.execute`, `mojolearn.SimpleKriging.__init__`, `.execute`,
`mojolearn.UniversalKriging.__init__`, `.execute`, `mojolearn.OrdinaryKriging3D.__init__`, `.execute`
-> fn-geostat-kriging (the `n_closest_points` form also fn-geostat-local).

## 5. Sabotage arms (`tools/identity_lanes/coverage_sabotage.tsv`, TAB separated)

```
coverage-geostat-vario-leaf	geostat/sabotage/vario_leaf.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-variogram,fn-geostat-fit	geostat/items.mojo vario_row_item takes 0.25 dz^2 for 0.5 dz^2 (the body both columns run): every Matheron semivariance halves on both sides (lane nf-kriging). Not yet measured.
coverage-geostat-device-cov	geostat/sabotage/device_cov_nugget.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo factor_device launches k_cov with nugget + 0.125: the device's data covariance, factor and every global estimate and variance move; the host column is untouched (lane nf-kriging). Not yet measured.
coverage-geostat-device-vario	geostat/sabotage/device_vario_fin.patch	build_geostat	gpu	fn-geostat-variogram	geostat/device.mojo vario_device launches k_vario_fin with the estimator flipped: every device semivariance moves; the host column is untouched (lane nf-kriging). Not yet measured.
coverage-geostat-host-local	geostat/sabotage/host_local_offset.patch	build_geostat_host	cpu	fn-geostat-local	geostat/run.mojo local_host adds 0.125 to the offset of every local estimate on the host column; the device is untouched (lane nf-kriging). Not yet measured.
coverage-geostat-fit-step	geostat/sabotage/fit_step.patch	build_geostat_host	cpu+gpu	fn-geostat-fit,fn-geostat-kriging	geostat/fit.mojo doubles the forward-difference step of the variogram fit, which runs in the door (host binding) on both sides: the fitted parameters move (lane nf-kriging). Not yet measured.
```

## 6. Native check

`geostat/checks/geostat_check.mojo` (`# native-check: cpu`, TestSuite) is discovered by
`tools/ops/native_checks_report.py`; no list edit is needed unless the steps script keeps an explicit list, in which
case add it there.

## 7. Docs and README (when Andrew asks for the publish)

- `docs-site/`: an API page for the seven names (module `mojolearn.geostat`), from their docstrings.
- README family table: `| Geostatistics | vario_estimate, VariogramModel, SimpleKriging, OrdinaryKriging, UniversalKriging | GSTools, PyKrige |`.
- Until the lanes are recorded, list the seven names in `docs-site/api_exclude.txt` ("geostat: lanes RECORD OWED").

## 8. Depends on

No other nf lane. Shared code read (never edited): `cholesky/host/chol_oracle.mojo` (`chol_host_factor_lower`,
`chol_host_trsm_lower`), `cholesky/checks/potrf.mojo` (`add_jitter`, `potrf_lower`), `cholesky/checks/trsm.mojo`
(`trsm_lower`), `x_neighbors/items.mojo` (`knn_sq_item`), `checks/numerics.mojo`. A change to any of them changes
the geostat family's source closure (tools/release_reuse.py).

## Coverage round (2026-12-01)

Lane cov-nf-d. Shared-file lines the integrator adds; nothing else of a shared file changed.

### Sabotage arms (append to `tools/identity_lanes/coverage_sabotage.tsv`, TAB separated)

```
coverage-geostat-range-max	geostat/sabotage/range_max.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging	geostat/items.mojo range_row_item stores 1.25 x the row's largest pair distance (the body both columns run): PyKrige's nlags bins, the experimental variogram and the fitted model of a kriging object built without variogram_parameters move on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-vario-cressie	geostat/sabotage/vario_cressie_den.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-variogram	geostat/items.mojo vario_fin_item: the Cressie-Hawkins denominator's 0.457 becomes 0.5 (both columns): every Cressie semivariance moves (lane cov-nf-d). Not yet measured.
coverage-geostat-model-spherical	geostat/sabotage/model_spherical.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-fit,fn-geostat-kriging,fn-geostat-local	geostat/items.mojo model_rho: the spherical 1.5 s becomes 1.25 s; model_gamma, model_cov, the covariance and cross-covariance kernels and host loops, the fit and VariogramModel.variogram / covariance all read it (lane cov-nf-d). Not yet measured.
coverage-geostat-cross-cov	geostat/sabotage/cross_cov.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging,fn-geostat-local	geostat/items.mojo cross_value evaluates the cross-covariance at 1.0625 h (global k_cross / predict_host and every local system): every estimate and variance moves on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-gram-dot	geostat/sabotage/gram_dot.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging,fn-geostat-local	geostat/items.mojo gram_item drops the last row from each Gram dot: the generalised least-squares drift of ordinary and universal kriging moves on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-chol-pivot	geostat/sabotage/chol_pivot.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging,fn-geostat-local	geostat/items.mojo small_chol scales each pivot by 1.0625: the local k x k factors and the drift system's factor move, so the drift coefficients and the local estimates move on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-resid-sign	geostat/sabotage/resid_sign.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging,fn-geostat-local	geostat/items.mojo resid_item adds G beta instead of subtracting it: every ordinary and universal estimate moves on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-finish-var	geostat/sabotage/finish_var.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging,fn-geostat-local	geostat/items.mojo krige_finish doubles the drift term of the kriging variance: the ordinary and universal variances move on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-local-sill	geostat/sabotage/local_sill.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-local	geostat/items.mojo local_item doubles the nugget in the local system's sill: every local estimate and variance moves on both sides (lane cov-nf-d). Not yet measured.
coverage-geostat-device-cross	geostat/sabotage/device_cross_range.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo predict_device launches k_cross with range + 0.125: the device's global estimates move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-device-local	geostat/sabotage/device_local_range.patch	build_geostat	gpu	fn-geostat-local	geostat/device.mojo local_device launches k_local with range + 0.125: the device's local estimates move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-device-range	geostat/sabotage/device_range_axes.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo range_device launches k_range_row with d - 1 axes: the device's pair-distance range, PyKrige's bins and the fitted model of the kriging object move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-device-vario-row	geostat/sabotage/device_vario_row_bw.patch	build_geostat	gpu	fn-geostat-variogram	geostat/device.mojo vario_device launches k_vario_row with a quarter of the squared bandwidth: the device's directional semivariances with a bandwidth move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-device-gram	geostat/sabotage/device_gram_rows.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo factor_device launches k_gram over n - 1 rows: the device's drift coefficients and global ordinary / universal estimates move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-device-resid	geostat/sabotage/device_resid_beta.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo factor_device launches k_resid over n - 1 rows: the last datum's residual is not reduced on the device, so its global estimates move; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-device-finish	geostat/sabotage/device_finish_sill.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo predict_device launches k_finish with sill + 0.125: every device kriging variance moves; the host column is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-cross	geostat/sabotage/host_cross_range.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo predict_host builds the cross-covariance with range + 0.125: the host's global estimates move; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-cov	geostat/sabotage/host_cov_nugget.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo factor_host builds the data covariance with nugget + 0.125: the host's factor and global estimates move; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-vario-fin	geostat/sabotage/host_vario_fin.patch	build_geostat_host	cpu	fn-geostat-variogram	geostat/run.mojo vario_host finishes the cells with the estimator flipped: every host semivariance moves; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-vario-row	geostat/sabotage/host_vario_row_bw.patch	build_geostat_host	cpu	fn-geostat-variogram	geostat/run.mojo vario_host runs the rows with a quarter of the squared bandwidth: the host's directional semivariances with a bandwidth move; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-range	geostat/sabotage/host_range_axes.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo range_host runs the rows with d - 1 axes: the host's pair-distance range, bins and fitted model move; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-gram	geostat/sabotage/host_gram_rows.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo factor_host's Gram cells drop the last row: the host's drift coefficients and global estimates move; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-host-finish	geostat/sabotage/host_finish_sill.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo predict_host finishes with sill + 0.125: every host kriging variance moves; the device is untouched (lane cov-nf-d). Not yet measured.
coverage-geostat-door-aniso	geostat/sabotage/door_aniso_rotate.patch	build_geostat_host	cpu+gpu	fn-geostat-kriging	bindings/geostat_door.mojo _anisotropy adds sin a dx for subtracting it: the anisotropic data and targets move (door code: both sides) (lane cov-nf-d). Not yet measured.
coverage-geostat-door-drift	geostat/sabotage/door_drift_linear.patch	build_geostat_host	cpu+gpu	fn-geostat-kriging	bindings/geostat_door.mojo _drift_rows doubles the regional-linear drift columns: universal kriging's estimates move (door code: both sides) (lane cov-nf-d). Not yet measured.
```

### Digest

- `python/mojolearn/_digest_rows_geostat.py` (new; `_digest_rows_*.py` is already `shared` in
  `bindings/release_families.json` python rules, so no rule line): imported by `geostat.py`.
- `VariogramModel` and `_Kriging` now derive from `mojolearn._mode.CheckMixin` (`digest_`, `training_digest_`,
  `check`). `docs/api/DIGEST_FIELDS.md` is regenerated by `tools/gen_digest_fields.py` (owner: the orchestrator or
  cov-audit-all).
- The digest parts in fn-geostat-fit and fn-geostat-kriging read the shared host owner (`_mojolearn_tokenizer_host`,
  family `shared`) through `_native_archive_context`: the declarations stay `geostat`. RECORD OWED (never recorded).

### GPU-gap round (2026-12-01): rows replacing the three door rows (door-bins, door-eval, door-edges: their code
moved into geostat/items.mojo bodies run by kernels and the host column), appended to the tsv

```
coverage-geostat-bins-step	geostat/sabotage/bins_step.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-variogram	geostat/items.mojo bins_finish_item divides max_dist by bin_no + 1: standard_bins and the default bins of vario_estimate move on both sides (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-bins-box	geostat/sabotage/bins_box.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-variogram	geostat/items.mojo bins_chunk_item stores twice each chunk's largest coordinate: the bounding box, the default max_dist and the bins move on both sides (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-eval-sill	geostat/sabotage/eval_sill.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-fit	geostat/items.mojo eval_item: covariance(0) returns psill for the total sill on both sides (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-pykrige-edges	geostat/sabotage/pykrige_edges.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging	geostat/items.mojo pykrige_edges_item: PyKrige's last bin edge goes 0.5 past the largest distance for 0.001: the experimental variogram and fitted model move on both sides (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-compact	geostat/sabotage/compact_order.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging	geostat/items.mojo compact_lags_item stores the mean distance as the semivariance: the kriging object's semivariance and fitted model move on both sides (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-drift-beta	geostat/sabotage/drift_beta.patch	build_geostat,build_geostat_host	cpu+gpu	fn-geostat-kriging	geostat/items.mojo drift_finish doubles the right-hand side of the drift system (k_drift on the device, factor_host and local_item on the host): ordinary and universal estimates move on both sides (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-device-fit	geostat/sabotage/device_fit_loss.patch	build_geostat	gpu	fn-geostat-fit	geostat/device.mojo fit_device launches k_fit with the loss flipped: the device's fitted parameters move; the host column is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-device-expfit	geostat/sabotage/device_expfit_loss.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo expfit_device launches k_expfit_fit with the loss flipped: the device's kriging fit moves; the host column is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-device-eval	geostat/sabotage/device_eval_psill.patch	build_geostat	gpu	fn-geostat-fit	geostat/device.mojo eval_device launches k_eval with psill + 0.125: the device's variogram / covariance values move; the host column is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-device-bins	geostat/sabotage/device_bins_dist.patch	build_geostat	gpu	fn-geostat-variogram	geostat/device.mojo bins_device launches k_bins_fin with max_dist doubled: the device's standard_bins with a given max_dist move; the host column is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-device-drift	geostat/sabotage/device_drift_m.patch	build_geostat	gpu	fn-geostat-kriging	geostat/device.mojo factor_device launches k_drift one word into the Gram matrix: the device's drift coefficients and global ordinary / universal estimates move; the host column is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-host-fit	geostat/sabotage/host_fit_loss.patch	build_geostat_host	cpu	fn-geostat-fit	geostat/run.mojo fit_host runs fit_item with the loss flipped: the host's fitted parameters move; the device is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-host-expfit	geostat/sabotage/host_expfit_loss.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo expfit_host fits with the loss flipped: the host's kriging fit moves; the device is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-host-eval	geostat/sabotage/host_eval_psill.patch	build_geostat_host	cpu	fn-geostat-fit	geostat/run.mojo eval_host evaluates with psill + 0.125: the host's values move; the device is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-host-bins	geostat/sabotage/host_bins_dist.patch	build_geostat_host	cpu	fn-geostat-variogram	geostat/run.mojo bins_host finishes with max_dist doubled: the host's standard_bins with a given max_dist move; the device is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
coverage-geostat-host-drift	geostat/sabotage/host_drift_beta.patch	build_geostat_host	cpu	fn-geostat-kriging	geostat/run.mojo factor_host solves the drift system one word into the Gram matrix: the host's global estimates move; the device is untouched (lane cov-nf-d, GPU-gap round). Not yet measured.
```
