# seqmc: what the integrator registers (lane nf-particle-hmm, 2026-12-01)

The family is code only and uncompiled. Every edit below is to a SHARED file this lane did not touch. Names follow
the survival family's rows (lanes survival-2 and survival-3), which this family copies structurally.

## Files this lane created outside the allowed prefixes, and why

`tools/merged_bindings.py` requires a binding's module body at `bindings/<name>.mojo` with `build_<name>()`, the
host family builder takes `bindings/build_<family>_host.sh`, and host_surface reads `_surface_<lane>.py` and the
lazy names `_expansion_<lane>.py`. So these are new family-owned files (no existing file changed):
`bindings/_mojolearn_x_seqmc.mojo`, `bindings/_mojolearn_x_seqmc_host.mojo`, `bindings/build_x_seqmc.sh`,
`bindings/build_x_seqmc_host.sh`, `python/mojolearn/_surface_seqmc.py`, `python/mojolearn/_expansion_seqmc.py`.

## 1. Bindings and groups

- Generate the entries: the per-binding build (`tools/merged_bindings.py entry`) writes
  `build/entry/entry__mojolearn_x_seqmc.mojo` and `build/entry/entry__mojolearn_x_seqmc_host.mojo`.
- `bindings/merged_groups.json`, in BOTH GPU-tier sections (beside `"_mojolearn_native_survival"`):
  `"_mojolearn_native_seqmc": ["_mojolearn_x_seqmc"],`
- `bindings/merged_groups.json`, host section (beside `"_mojolearn_native_x_survival_host"`):
  `"_mojolearn_native_x_seqmc_host": ["_mojolearn_x_seqmc_host"],`
- `bindings/merged_groups.json`, `darwin_metal1` list: `"_mojolearn_x_seqmc",` (bindings/build_x_seqmc.sh passes
  `--target-accelerator metal:1` on macOS). Add a `_doc` line: "2026-12-01 (lane nf-particle-hmm):
  _mojolearn_native_seqmc / _mojolearn_native_x_seqmc_host hold the sequential-models family's GPU and host
  bindings (release family seqmc); new sources, no peak recorded yet."
- `bindings/development_groups.json`: GPU section `"x_seqmc": ["_mojolearn_x_seqmc"]`; host section
  `"x_seqmc": ["_mojolearn_x_seqmc_host"]`.
- `bindings/release_families.json`: `"seqmc": ["_mojolearn_x_seqmc", "_mojolearn_x_seqmc_host"]`.
- `tools/release_github_build.py` peak rows (start at the survival rows, no recorded peak yet):
  `("host", "_mojolearn_native_x_seqmc_host", "cuda"): 14, ("host", "_mojolearn_native_x_seqmc_host", "hip"): 13,`
  `("identical", "_mojolearn_native_seqmc", "cuda"): 13, ("identical", "_mojolearn_native_seqmc", "hip"): 13,`
  `("fast", "_mojolearn_native_seqmc", "cuda"): 11, ("fast", "_mojolearn_native_seqmc", "hip"): 11,`
- `tools/bench_board_families.py`: `_SEQMC = "_mojolearn_x_seqmc"` if the board lists families by binding.
- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: add `"seqmc"` (fragment `_surface_seqmc.py`), then
  regenerate `python/mojolearn/_host_routes.py` with `python3 tools/host_routes_table.py --write` (it adds
  `_mojolearn_x_seqmc` to the routed GPU lists and `'_mojolearn_x_seqmc': '_mojolearn_x_seqmc_host'` to both route
  maps) and `SUPPORT_MATRIX.md`'s row if it is generated:
  `| x_seqmc | _mojolearn_x_seqmc_host.so | _mojolearn_x_seqmc | fn-seqmc-hmm-categorical, fn-seqmc-hmm-gaussian, fn-seqmc-pf-bootstrap, fn-seqmc-pf-auxiliary | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`

## 2. Public names (`python/mojolearn/__init__.py`)

- `_LAZY_NAMES`: `"CategoricalHMM": "._expansion_seqmc", "GaussianHMM": "._expansion_seqmc",
  "ParticleFilter": "._expansion_seqmc", "LinearGauss": "._expansion_seqmc", "MVLinearGauss": "._expansion_seqmc",
  "StochVol": "._expansion_seqmc", "BearingsOnly": "._expansion_seqmc",` and the submodule
  `"seqmc": None,` (as `"fft": None`), and `"seqmc"` in the module list beside `"fft"`.
- The verify lanes use the top-level names (`ml.CategoricalHMM`, `ml.ParticleFilter`, `ml.StochVol`, ...).

## 3. Verification

- Lanes: `tools/identity_lanes/seqmc.py` (fragment id `seqmc`, loads after `functions`): `fn-seqmc-hmm-categorical`,
  `fn-seqmc-hmm-gaussian`, `fn-seqmc-pf-bootstrap`, `fn-seqmc-pf-auxiliary`; both sides each; RECORD OWED. New lanes
  carry no `LANE_REVISIONS` entry (no committed column) and no floor (no size-named revision); if the integrator
  wants a revision string: `"seqmc-1"` for each. Declaration: `bindings/lane_tests/seqmc.json`.
- `tools/identity_lanes/coverage_sabotage.tsv` rows (arm, patch, bindings, side, lanes, what moves):
  ```
  coverage-seqmc-hmm-ties	seqmc/sabotage/hmm_viterbi_ties.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical	seqmc/hmm.mojo viterbi_body takes the highest index on equal scores (>=): part ties of fn-seqmc-hmm-categorical (every choice a tie) moves on both columns. Lane nf-particle-hmm, 2026-12-01 (RECORD OWED).
  coverage-seqmc-hmm-shift	seqmc/sabotage/hmm_forward_shift.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm.mojo forward_body drops the emission shift m_t from the log-likelihood: every score and the fit histories move on both columns. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-hmm-gpu	seqmc/sabotage/hmm_device_tree.patch	build_x_seqmc	gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm_device.mojo dev_tree skips the first level: the device's counts and totals move; the host column is untouched. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-hmm-cpu	seqmc/sabotage/hmm_host_tree.patch	build_x_seqmc_host	cpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm_run.mojo host_tree skips the first level: the host column's counts and totals move; the device is untouched. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-pf-index	seqmc/sabotage/pf_resample_index.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf.mojo PF_OP_RESAMPLE takes the next particle after the pinned index: every resampling part moves on both columns. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-pf-scan	seqmc/sabotage/pf_scan_offsets.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/reduce.mojo scan_offsets_body doubles every chunk offset: the 300-particle parts (two chunks) move on both columns. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-pf-wrap	seqmc/sabotage/pf_bearing_wrap.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap	seqmc/arith.mojo wrap_angle leaves residuals in (pi, 2 pi] unwrapped: part bearings (bearings near +-pi) moves on both columns. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-pf-gpu	seqmc/sabotage/pf_device_tree.patch	build_x_seqmc	gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf_device.mojo PfDevice.tree skips the first level: every device sum moves; the host column is untouched. Lane nf-particle-hmm (RECORD OWED).
  coverage-seqmc-pf-cpu	seqmc/sabotage/pf_host_tree.patch	build_x_seqmc_host	cpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf_run.mojo PfHost.tree skips the first level: every host sum moves; the device is untouched. Lane nf-particle-hmm (RECORD OWED).
  ```
- Native checks: the runner discovers `checks/native_tests/*.mojo` only. Copy the two wrappers
  `seqmc/checks/hmm_check.mojo` and `seqmc/checks/pf_check.mojo` to `checks/native_tests/seqmc_hmm_check.mojo` and
  `checks/native_tests/seqmc_pf_check.mojo` (header `# native-check: cpu`; they import
  `seqmc.checks.hmm_suite` / `seqmc.checks.pf_suite`), or point the runner at `seqmc/checks/`.
- The Metal float64 lint: no kernel in `seqmc/` uses Float64 (the door's float64 is admission only); the door's
  `_check_sum` sums float64 words on the host.
- `python -m mojolearn verify`: nothing it imports was touched; the family adds four lanes to it.

## 4. Docs and README

- `docs-site/`: an API page for `mojolearn.seqmc` (CategoricalHMM, GaussianHMM, ConvergenceMonitor, ParticleFilter,
  LinearGauss, MVLinearGauss, StochVol, BearingsOnly), from the docstrings; until the lanes are recorded, list them
  in `docs-site/api_exclude.txt` ("seqmc: uncompiled, lanes not recorded").
- README family table row: `| Sequential models | CategoricalHMM, GaussianHMM, ParticleFilter (bootstrap, auxiliary) | hmmlearn, particles | GPU and CPU |`.
- Paper hazards table rows: `docs/families/seqmc.md`, "Pinned decisions".

## Depends on nf-randstreams

`seqmc/streams.mojo` is the ONE adapter. Since lane nf-integrate-1 (2026-12-01) it calls the randstreams interface
(`randstreams/INTERFACE.md`): `seq_uniform` = `rs_uniform_at(rs_stream(seed, stream), index, 0, 1)` (in [0, 1)),
`seq_normal` = `rs_normal_at(rs_stream(seed, stream), index, 0, 1)`. Bits changed from the first form (core/philox.mojo
read with the adapter's own layout), every column together. The seqmc bindings' source closure now includes
`randstreams/stream.mojo` (and its imports `core/philox_neural.mojo`, `checks/numerics.mojo`).

## Left (not in this lane)

- A `mojolearn.ops` Program as the particle filter's model: refused by name today (`TypeError` naming the built-in
  models). It needs a native call from `seqmc/pf.mojo`'s move and weight bodies into the ops program executor.
- Rao-Blackwellized filters (the plan's row; needs nf-kalman's filter), hmmlearn's `sample`, `GaussianHMM`
  'full' and 'tied' covariances, multinomial / residual / SSP resampling, array-valued Dirichlet priors.


## Coverage round (2026-12-01)

Lane cov-nf-a (code only, nothing run). Eleven arms on bodies that had none (k_bwd, k_stats, k_map, the Gaussian emission, the Dirichlet M-step, k_centered, and in k_pf the move, the two observation densities, the resampling decision and the variance). Digest: CategoricalHMM, GaussianHMM (python/mojolearn/_digest_rows_seqmc.py) and ParticleFilter gain `digest_` and `training_digest_` (the two shared properties of `_mode.CheckMixin`, without its `check`: neither declares a device twin). The three are top-level names of the walked group "other": generic-digest-other now digests them (RECORD OWED on that lane; bits change). The four seqmc lanes gain the digest in their parts (read before and after the answer calls; a moved digest fails the cell).

### tools/identity_lanes/coverage_sabotage.tsv

Append after the family's block (TAB separated: arm, patch, bindings, side, lanes, why). Until these rows are in, the
new patches read `SABPATCH ORPHAN` in `tools/sabotage_patches_apply_check.py`; every patch applies to
`lane/cov-nf-a` with `git apply --check`. Release only (built and run with the release's sabotage arms).

```
coverage-seqmc-hmm-backward	seqmc/sabotage/hmm_backward_emission.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm.mojo backward_body (k_bwd and the host column) drops the next emission: every posterior, count and fitted part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-hmm-stats	seqmc/sabotage/hmm_start_count.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm.mojo stats_body (k_stats and the host column) counts the start state at the second time: the fitted startprob_ and every part after it move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-hmm-map	seqmc/sabotage/hmm_map_ties.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical	seqmc/hmm.mojo map_body (k_map and the host column) sends MAP ties to the highest state: part ties (every MAP choice a tie) moves (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-hmm-emission	seqmc/sabotage/hmm_gauss_half.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-gaussian	seqmc/hmm.mojo emit_log_body (every Gaussian emission, both columns) halves the quadratic term: every Gaussian part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-hmm-mstep	seqmc/sabotage/hmm_dirichlet_shift.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm_run.mojo _dirichlet_row (the M-step of start, transition and categorical emission rows, both columns) adds half a count: every fitted part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-hmm-centered	seqmc/sabotage/hmm_centered_square.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-gaussian	seqmc/hmm_run.mojo centered_row_body (k_centered and the host column: the starting variances) sums deviations, not squares: the diag and priors parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-pf-move	seqmc/sabotage/pf_move_noise.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf.mojo move_body (PF_OP_PROPAGATE of k_pf and the host column) subtracts the transition noise: every part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-pf-sv	seqmc/sabotage/pf_sv_density.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf.mojo obs_logp_body (the stochastic-volatility density, both columns) uses exp(h) for exp(-h): the sv parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-pf-linear	seqmc/sabotage/pf_linear_quad.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf.mojo obs_logp_body (the linear Gaussian density, both columns) sums residuals, not squares: the linear and mv parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-pf-decide	seqmc/sabotage/pf_decide_first.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf.mojo PF_OP_DECIDE (the resampling decision, both columns) never resamples at step 1: lg_strat and the auxiliary mv part (ESSrmin 1, resampling at every step) move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-seqmc-pf-var	seqmc/sabotage/pf_var_square.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-pf-bootstrap,fn-seqmc-pf-auxiliary	seqmc/pf.mojo PF_OP_VAR (the filtering variances, both columns) sums deviations, not squares: every vars_ part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
```

### tools/identity_break.py

Nothing: the family's lanes have never been recorded (RECORD OWED), so the parts this lane added need no
`LANE_REVISIONS` entry. Bits change for those lanes' digests (new parts); the kernels' bits do not change.

### docs/api/DIGEST_FIELDS.md

Regenerate (`python tools/gen_digest_fields.py`): the family's digest rows module is new or changed. The module
matches the `_digest_rows_*.py` rule of bindings/release_families.json (shared): no family-map edit.


### GPU-gap round (2026-12-01): the HMM's M-step, tables, start and control on the device

`seqmc/hmm_em.mojo` (new) holds the per-state bodies; `hmm_run.mojo` (host) and `hmm_device.mojo` (k_tables, k_init,
k_mstep, k_control, k_guard, k_div) run them; the device fit keeps parameters, tables, counts and control resident
(one stop word read every 16 iterations, the results once at the end). `hmm_dirichlet_shift.patch` was re-cut onto
`seqmc/hmm_em.mojo` (the Dirichlet row moved there). Bits change for every HMM fit on both columns? No: the bodies are
the old host arithmetic word for word, in the same order; the device now computes them, so both columns keep their
words. Append these rows too:

```
coverage-seqmc-hmm-tables	seqmc/sabotage/hmm_tables_logdet.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-gaussian	seqmc/hmm_em.mojo hmm_tables_body (k_tables and the host column: the Gaussian constants) subtracts the log-determinant: every Gaussian part moves (lane cov-nf-a, GPU-gap round 2026-12-01). Not yet measured.
coverage-seqmc-hmm-means	seqmc/sabotage/hmm_gauss_mean_prior.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-gaussian	seqmc/hmm_em.mojo hmm_mstep_body (k_mstep and the host column: the Gaussian means) adds one to the denominator: every fitted Gaussian part moves (lane cov-nf-a). Not yet measured.
coverage-seqmc-hmm-control	seqmc/sabotage/hmm_control_strict.patch	build_x_seqmc,build_x_seqmc_host	cpu+gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm_em.mojo hmm_control_body (k_control and the host column) stops one iteration early: every fit of n_iter 5 at tol 0 moves (lane cov-nf-a). Not yet measured.
coverage-seqmc-hmm-mstep-gpu	seqmc/sabotage/hmm_device_mstep_skip.patch	build_x_seqmc	gpu	fn-seqmc-hmm-categorical,fn-seqmc-hmm-gaussian	seqmc/hmm_device.mojo k_mstep skips state 0 on the device; the host column is untouched (lane cov-nf-a). Not yet measured.
```
