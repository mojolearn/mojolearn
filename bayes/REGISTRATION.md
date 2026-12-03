# bayes: what the integrator registers in shared files (lane nf-mcmc, 2026-12-01)

The lane created only family files. Every line below goes into a SHARED file at integration; each mirrors the
survival family's entry in the same file (search `x_survival` / `survival` there) unless the text says otherwise.

## 1. Files the lane could not create (outside its paths): create them with this content

### `python/mojolearn/_surface_bayes.py` (the expansion lane's host surface fragment)

```python
"""THE BAYES LANE'S HOST SURFACE FRAGMENT (lane nf-mcmc, 2026-12-01).

Owned by the `bayes` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data only:
no imports, no calls but dict(...). The Bayesian sampling family (release family `bayes`): random-walk Metropolis,
HMC and NUTS with Stan's windowed warmup, four built-in targets, and ArviZ's convergence diagnostics; one host
binding `_mojolearn_x_bayes_host` loaded by the glue itself (python/mojolearn/_bayes_door.py). The GPU binding
`_mojolearn_x_bayes` (bindings/build_x_bayes.sh) runs the samplers on the device from the same bodies (one thread per
chain); the host binding exports the same RUN entry (the host column) so it routes the GPU name on a CPU-only
installation. The diagnostics stay on the host.
"""
GPU_BINDINGS = ("_mojolearn_x_bayes",)
FAMILIES = (
    dict(
        family="x_bayes",
        binding="_mojolearn_x_bayes_host",
        routes="_mojolearn_x_bayes",
        loaded_by="python/mojolearn/_bayes_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-mcmc (2026-12-01); RECORD OWED
            "bayes-nuts",
            "bayes-hmc-rwm",
            "bayes-diagnostics",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "bayes.MCMC", "bayes.NUTS", "bayes.HMC", "bayes.RandomWalkMetropolis", "bayes.MultivariateNormalModel",
            "bayes.LinearRegressionModel", "bayes.LogisticRegressionModel", "bayes.HierarchicalNormalModel",
            "bayes.rhat", "bayes.ess", "bayes.mcse", "bayes.summary",
        ),
        display="Bayesian sampling (random-walk Metropolis, HMC, NUTS) and convergence diagnostics (R-hat, ESS, MCSE)",
        host_modules=(
            "bayes/common.mojo", "bayes/stream.mojo", "bayes/models.mojo", "bayes/samplers.mojo",
            "bayes/schedule.mojo", "bayes/run.mojo", "bayes/diagnostics.mojo",
            "bindings/bayes_family_door.mojo", "bindings/bayes_mcmc_door.mojo", "bindings/bayes_diag_door.mojo",
        ),
        exports=(
            "x_bayes_call",
            "x_bayes_host_numeric_mode", "x_bayes_host_vendor", "x_bayes_host_column", "x_bayes_host_sabotage",
            # the RUN entry and read-backs of the GPU binding, the host column behind them
            "x_bayes_run", "x_bayes_numeric_mode", "x_bayes_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the Bayesian sampling family (host cores, every installation; the CPU route of the "
                   "samplers beside the GPU binding, and the diagnostics).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "bayes-nuts": "NUTS through MCMC: a correlated 3-D Gaussian with one adaptation window, and eight schools with "
                  "thinning; draws, extra fields and last state",
    "bayes-hmc-rwm": "HMC with num_steps and with trajectory_length on the linear and logistic regressions, and "
                     "random-walk Metropolis with caller initial points",
    "bayes-diagnostics": "rhat (rank, split, folded, z_scale, identity), ess (bulk, tail, mean, sd, median, "
                         "identity), mcse (mean, sd) and summary",
}
PUBLIC_PENDING_LANES = {
    "bayes-nuts": "no reference",
    "bayes-hmc-rwm": "no reference",
    "bayes-diagnostics": "no reference",
}
```

### `python/mojolearn/_expansion_bayes.py` (every expansion lane has a door; the names live in `mojolearn.bayes`)

```python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BAYES LANE'S DOOR (lane nf-mcmc, 2026-12-01).

Owned by the `bayes` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_bayes.py`). The lane's public
names are in `mojolearn.bayes`, so `__all__` is empty; it carries no saved-model formats.
"""
__all__ = ()
```

### Generated entries (run, do not hand-write)

the per-binding build (`tools/merged_bindings.py entry`) writes `build/entry/entry__mojolearn_x_bayes.mojo` and
`build/entry/entry__mojolearn_x_bayes_host.mojo` (the per-binding PyInit; the module bodies are
`build__mojolearn_x_bayes` / `build__mojolearn_x_bayes_host`).

### The native check entry

`bayes/checks/bayes_check.mojo` is a TestSuite file (`# native-check: cpu gpu`, `main()` that discovers
`test_bayes_samplers`, `test_bayes_diagnostics`). Register it where the native-check runner discovers suites (the
other families' entries are under `checks/native_tests/`): either move it to
`checks/native_tests/bayes_check.mojo` unchanged, or add `bayes/checks/` to the runner's search. The suite bodies
(`bayes/checks/sampler_checks.mojo`, `bayes/checks/diagnostics_checks.mojo`) stay where they are.

## 2. Edits to shared files (exact lines)

- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: append after `"stats"`:
  `# lane nf-mcmc (2026-12-01): mojolearn.bayes (python/mojolearn/_surface_bayes.py)` then `"bayes"`.
- `python/mojolearn/__init__.py` `_LAZY_NAMES`: `# lane nf-mcmc (2026-12-01): Bayesian sampling and diagnostics
  (NumPyro / ArviZ names), loaded on first touch` then `"bayes": None,` (beside `"fft": None,`); and `"bayes",` in
  the module-name list after `"pharmacometrics",`.
- `python/mojolearn/_host_routes.py`: regenerate (`python3 tools/host_routes_table.py --write`): it adds
  `'_mojolearn_x_bayes'` to the GPU-binding tuples and `'_mojolearn_x_bayes': '_mojolearn_x_bayes_host'` to the
  route maps.
- `python/mojolearn/_verify_device.py` `NON_COMPUTING`: the sampler and model specs carry no side (the `MCMC` that
  reads them does, as the Gaussian-process kernel specs): add
  `"NUTS", "HMC", "RandomWalkMetropolis", "MultivariateNormalModel", "LinearRegressionModel",
  "LogisticRegressionModel", "HierarchicalNormalModel",` with the comment
  `# Bayesian sampler and target specifications (nf-mcmc, 2026-12-01): bayes.MCMC carries the side`.
- `bindings/merged_groups.json`:
  - GPU groups (both directory sets where `_mojolearn_native_survival` appears, identical and fast):
    `"_mojolearn_native_bayes": ["_mojolearn_x_bayes"]`;
  - host groups: `"_mojolearn_native_x_bayes_host": ["_mojolearn_x_bayes_host"]`;
  - `darwin_metal1` list: `"_mojolearn_x_bayes"` (bindings/build_x_bayes.sh passes `--target-accelerator metal:1`
    on macOS);
  - `_doc`: `"2026-12-01 (lane nf-mcmc): _mojolearn_native_bayes holds the Bayesian sampling family's GPU binding
    _mojolearn_x_bayes; _mojolearn_native_x_bayes_host its host binding (release family bayes)."`
- `bindings/development_groups.json`: GPU `"x_bayes": ["_mojolearn_x_bayes"]`; host `"x_bayes":
  ["_mojolearn_x_bayes_host"]`.
- `bindings/release_families.json`:
  - `families`: `"bayes": ["_mojolearn_x_bayes", "_mojolearn_x_bayes_host"]`;
  - python rules: `["bayes.py", "bayes"]`, `["_bayes*.py", "bayes"]`, `["_surface_bayes.py", "bayes"]`,
    `["_expansion_bayes.py", "bayes"]`;
  - lanes: run `python3 tools/release_families.py derive --write` (the three lanes are declared in
    `bindings/lane_tests/bayes.json`, so their set is `bayes`); recorder slot: as the survival lanes'.
- `tools/release_github_build.py` build peaks (no recorded peak yet; start at the survival rows):
  `("host", "_mojolearn_native_x_bayes_host", "cuda"): 14, ("host", "_mojolearn_native_x_bayes_host", "hip"): 13,`
  `("identical", "_mojolearn_native_bayes", "cuda"): 13, ("identical", "_mojolearn_native_bayes", "hip"): 13,`
  `("fast", "_mojolearn_native_bayes", "cuda"): 11, ("fast", "_mojolearn_native_bayes", "hip"): 11,`
  with the comment `# lane nf-mcmc (2026-12-01): the bayes family's host and GPU groups start at the survival rows;
  no RECORDED_UNIT_PEAK_GIB row yet.`
- `tools/bench_board_families.py`: no row (no board recipe; measurement is ad hoc).
- Packaging / smoke lists and `_backend` module lists: every list that names `_mojolearn_x_survival` or
  `_mojolearn_x_survival_host` (packaging/linux, packaging/macos, the smoke lists, `_backend._MODULES` and the
  classical FAST set if survival is in it) gets `_mojolearn_x_bayes` / `_mojolearn_x_bayes_host` beside it. The
  binding builds IDENTICAL and FAST like survival (bindings/build_x_bayes.sh reads MOJOLEARN_NUMERIC_MODE).
- `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated: arm, patch, bindings, side, lanes, why):

```
coverage-bayes-nuts-uturn	bayes/sabotage/nuts_uturn.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-nuts	bayes/samplers.mojo nuts_transition (the body both columns run) tests the whole trajectory's U-turn with the left momentum twice (lane nf-mcmc): trees stop at other depths, every NUTS draw and extra field moves on both sides. Not yet measured.
coverage-bayes-accept	bayes/sabotage/hmc_accept.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-hmc-rwm,bayes-nuts	bayes/samplers.mojo accept_of squares the acceptance probability below 1 (lane nf-mcmc): HMC and random-walk accept decisions and every accept_prob move on both sides. Not yet measured.
coverage-bayes-models	bayes/sabotage/linreg_grad.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-hmc-rwm	bayes/models.mojo _regression adds 0.125 to each residual in the coefficient gradient (lane nf-mcmc): every HMC trajectory of the two regressions moves on both sides. Not yet measured.
coverage-bayes-gpu	bayes/sabotage/device_segment.patch	build_x_bayes	gpu	bayes-nuts,bayes-hmc-rwm	bayes/device.mojo k_segment runs chain c on chain c + 1's stream (lane nf-mcmc): the device draws move; the host column is untouched. Not yet measured.
coverage-bayes-cpu	bayes/sabotage/host_segment.patch	build_x_bayes_host	cpu	bayes-nuts,bayes-hmc-rwm	bayes/run.mojo run_host's segment task runs chain c on chain c + 1's stream (lane nf-mcmc): the host draws move; the device is untouched. Not yet measured.
coverage-bayes-diagnostics	bayes/sabotage/diag_ess.patch	build_x_bayes_host	cpu	bayes-diagnostics	bayes/diagnostics.mojo ess_of drops the -1 of the autocorrelation time (lane nf-mcmc): every ESS and MCSE and the summary move; CPU only (one-sided lane). Not yet measured.
```

- `tools/identity_break.py` `LANE_REVISIONS`: none needed for new lanes (no recorded reference exists; RECORD OWED
  at the release). If the integrator's convention stamps new lanes, use `"nf-mcmc-20261201-1"`.
- `tools/fixture_floors.py`: the floors of the three lanes, if the file lists per-lane floors: bayes-nuts 4 chains,
  40 warmup, 24 draws; bayes-hmc-rwm 48 rows, 40 warmup, 16 draws; bayes-diagnostics 4 x 50 x 3 and 3 x 21.
- `docs-site/user_guide/bayes.md` (new page; and `bayes` in `docs-site/user_guide/index.md` after `pharmacometrics`):
  the module docstring of python/mojolearn/bayes.py is its text (what it does, the sampler and model tables of
  docs/families/bayes.md without the hazard rows and lane notes, the example). Nothing to add to
  `docs-site/api_exclude.txt` unless the first compile or run finds a defect.
- `README.md` table, after the pharmacometrics row:
  `| Bayesian sampling | NUTS, HMC and random-walk Metropolis with Stan's warmup, many chains at once on the GPU; R-hat, bulk and tail ESS, MCSE |`
- `SUPPORT_MATRIX.md`: a row as survival's, family bayes, GPU and CPU for the samplers, CPU for the diagnostics.

## 3. Depends on other nf lanes

- **nf-randstreams** (public random streams): the ONE adapter `bayes/stream.mojo` (`bayes_block`, `bayes_unit`,
  `bayes_normal`) reads randstreams' interface (`rs_stream_words`, `rs_block`, `rs_word`, `rs_unit`,
  `rs_normal_words`): stream `chain | purpose << 32`, block `iteration | b << 32`, so the Philox counter is the
  adapter's earlier (iteration, b, chain, purpose) and the draws are the same words. The build needs `randstreams/`
  on the include path (`-I .`).

## 4. What the integrator builds and runs

- Builds: `bindings/build_x_bayes.sh` (GPU: identical and fast; NVIDIA, AMD, Metal) and
  `bindings/build_x_bayes_host.sh` (host family `x_bayes`), after the registry lines above.
- Native check: `bayes/checks/bayes_check.mojo` on the CPU build and on a GPU build (the GPU build compares the device
  column with the host column word for word for every sampler and model).
- Python: `python/mojolearn/tests/test_bayes_mcmc.py`, `python/mojolearn/tests/test_bayes_diagnostics.py`.
- Sabotage patch check (static): `git apply --check bayes/sabotage/*.patch`.
- Verify lanes `bayes-nuts`, `bayes-hmc-rwm`, `bayes-diagnostics`: RECORD OWED at the release.

## 5. Left (with the reason)

- User models through a `mojolearn.ops` Program with the tree's autograd: the per-thread chain body cannot call the
  Program executor (a Program is a host-driven sequence of launches over Session tensors). It needs a batched-chain
  driver: all chains' positions as one (chains, d) tensor, each leapfrog step one forward and backward of the
  Program over it, the accept, U-turn and selection decisions in small kernels between steps (the same H1-H9 bodies
  on vectors). A design of its own; its lane can reuse bayes/schedule.mojo, the dual averaging and Welford bodies and
  the stream adapter unchanged.

## Coverage round (2026-12-01)

Lane cov-nf-c. The four properties for every public name of `mojolearn.bayes`. Nothing compiled or run.

### Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`, append after the nf-mcmc block; TAB separated)

```
# lane cov-nf-c (2026-12-01): the bayes family's coverage-round arms, RECORD OWED (release only)
coverage-bayes-mvn	bayes/sabotage/mvn_grad.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-nuts	bayes/models.mojo _mvn (the body both columns run) offsets every gradient word by 1/16 (lane cov-nf-c): every leapfrog trajectory of MultivariateNormalModel moves (the correlated Gaussian NUTS part; random-walk Metropolis reads the log density only, so bayes-hmc-rwm is not named). Not yet measured.
coverage-bayes-hier	bayes/sabotage/hier_grad.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-nuts	bayes/models.mojo _hier (the body both columns run) offsets each group's gradient by 1/16 (lane cov-nf-c): the eight-schools NUTS draws of HierarchicalNormalModel move. Not yet measured.
coverage-bayes-rhat	bayes/sabotage/rhat_between.patch	build_x_bayes_host	cpu	bayes-diagnostics	bayes/diagnostics.mojo rhat_of drops the -1 of (n - 1) / n (lane cov-nf-c): every R-hat method and the summary's r_hat move; CPU only (one-sided lane). Not yet measured.
```

### Other shared files

- `docs/api/DIGEST_FIELDS.md`: regenerate with `python3 tools/gen_digest_fields.py` (it reads the rows this family's module now enters through `_digest_fields.rows`); no hand edit.
- No `LANE_REVISIONS` entry: bayes-nuts and bayes-hmc-rwm were never recorded; their parts grew (MCMC.summary, the
  run's digest_ and training_digest_).
- `tools/sabotage_patches_apply_check.py` prints the three new patches as ORPHAN until the rows above are in the table.

### Bindings to build

`_mojolearn_x_bayes` and `_mojolearn_x_bayes_host` (bindings/bayes_mcmc_door.mojo: a finished run is marked fitted,
one attribute per run).

## GPU-gap round (2026-12-01)

Lane cov-nf-c-gpu-bayesbe. `rhat`, `ess`, `mcse`, `summary` and `MCMC.summary` get the GPU path: one body over
float64 words (bayes/diagnostics.mojo `diag_series`) for the host loop and the kernel bayes/diag_device.mojo `k_diag`
(one thread per parameter), entry `x_bayes_diag` of `_mojolearn_x_bayes`. Nothing compiled or run.

### Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`; TAB separated)

REPLACE the two rows `coverage-bayes-diagnostics` (nf-mcmc block) and `coverage-bayes-rhat` (coverage-round block)
with these (the patches were rewritten against the word body, which both columns now run), and ADD the third:

```
coverage-bayes-diagnostics	bayes/sabotage/diag_ess.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-diagnostics,bayes-nuts,bayes-hmc-rwm	bayes/diagnostics.mojo ess_of (the word body both columns run) drops the -1 of the autocorrelation time (lane nf-mcmc; rewritten lane cov-nf-c-gpu-bayesbe): every ESS and MCSE and every summary (MCMC.summary included) move on both sides. Not yet measured.
coverage-bayes-rhat	bayes/sabotage/rhat_between.patch	build_x_bayes,build_x_bayes_host	cpu+gpu	bayes-diagnostics,bayes-nuts,bayes-hmc-rwm	bayes/diagnostics.mojo rhat_of (the word body both columns run) drops the -1 of (n - 1) / n (lane cov-nf-c; rewritten lane cov-nf-c-gpu-bayesbe): every R-hat method and every summary's r_hat move on both sides. Not yet measured.
coverage-bayes-diag-gpu	bayes/sabotage/diag_device.patch	build_x_bayes	gpu	bayes-diagnostics	bayes/diag_device.mojo k_diag runs the neighbouring method (method + 1 mod 2) (lane cov-nf-c-gpu-bayesbe): the device rhat, ess and mcse answers move; the host column is untouched. Not yet measured.
```

### Other shared files

- `tools/metal_float64_lint_allow.txt` (if the lint flags them; the Float64 is only in the `else:` of
  `comptime if is_gpu()`, which a kernel never compiles):
  `core/d64_words.mojo:dw  # SAFE-HOST: the host spelling of a word; a kernel compiles the soft_f64 branch of every d64 op`
  `core/d64_words.mojo:dv  # SAFE-HOST: as dw`
  and the same SAFE-HOST line for `dadd`, `dsub`, `dmul`, `ddiv`, `dsqrt`, `dexp`, `dlog`, and for any
  checks/numerics.mojo function the lint reaches only through those `else:` branches (identical_mul64,
  identical_exp64, identical_log64 and their portable callees). Owner of core/d64_words.mojo: lane cov-nf-c.
- `docs/api/...` / docs-site: the diagnostics' `device` parameter now reads {None, 'gpu', 'cpu'} (the module's
  docstrings); `SUPPORT_MATRIX.md`: the bayes row is GPU and CPU for the diagnostics too.
- No `LANE_REVISIONS` entry: bayes-diagnostics was never recorded (RECORD OWED); its parts are unchanged, now on
  both sides.

### Bindings to build

`_mojolearn_x_bayes` (GPU: new entry `x_bayes_diag`, new sources bayes/diag_device.mojo, bayes/diagnostics.mojo,
bayes/d64_normal.mojo, core/d64_words.mojo, core/soft_f64.mojo) and `_mojolearn_x_bayes_host` (bindings/bayes_diag_door.mojo
routes by device; bayes/diagnostics.mojo rewritten over words). Native check: checks/native_tests/bayes_check.mojo
`test_bayes_diagnostics` (on a GPU build it compares every diagnostic's device words with the host words).

### Bits

Host column changes (no older bits are kept): MCSE sd (the power is exp((E - 1) log(1 - 1/E)) over words instead of
the portable pow), a NaN answer (now the canonical quiet word), a -0 draw (ranked and sorted as +0). Every other host
word is the old one: the same operations in the same order. The device column equals the host column by IEEE.
Removed: the float32 (`wide` False) gather of `diag_run`, which no caller used (the door always passes float64).
