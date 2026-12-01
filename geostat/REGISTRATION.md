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
Then `python3 tools/merged_bindings.py entries` writes `bindings/entry/entry__mojolearn_geostat.mojo` and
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
