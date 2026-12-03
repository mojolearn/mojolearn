# pharmadev: the edits to shared files the integrator makes (lane nf-pharmadev, 2026-12-01)

The lane created only new files. Everything below is an edit to a SHARED file that the integrator makes when the
branch merges into the post-release integration branch. Each item names the file and the exact lines. Model every
entry on the pkpd family's (the neighbour this family imports) unless the line says otherwise.

## 0. New files of this lane outside the brief's prefixes (created, not edited; say so at merge)

- `bindings/_mojolearn_pharmadev.mojo`, `bindings/_mojolearn_pharmadev_host.mojo`: the two module bodies (the build
  scripts and `tools/merged_bindings.py` need the `_mojolearn_<name>` spelling).
- `bindings/build_pharmadev.sh` (GPU, copied from `bindings/build_pkpd.sh`), `bindings/build_pharmadev_host.sh` (the
  two-line shim of `bindings/build_host_family.sh pharmadev`).

## 1. Generated entries

    the per-binding build (tools/merged_bindings.py entry)

writes `build/entry/entry__mojolearn_pharmadev.mojo` and `build/entry/entry__mojolearn_pharmadev_host.mojo`
(the `@export PyInit_*` of `build__mojolearn_pharmadev` / `build__mojolearn_pharmadev_host`).

## 2. Native check

Move `pharmadev/checks/pharmadev_check.mojo` to `checks/native_tests/pharmadev_check.mojo` (its second line is
`# native-check: cpu`; tools/ops/native_testsuite.sh finds checks only there). The suites it imports stay in
`pharmadev/checks/`.

## 3. Python package (`python/mojolearn/__init__.py`)

- `_LAZY_NAMES`, after `"pharmacometrics": None,`:

      # lane nf-pharmadev (2026-12-01): non-compartmental analysis, bioequivalence, dose-response, PBPK
      "pharmadev": None,

- `__all__`, after `"pharmacometrics",`: `"pharmadev",`
- Optional, recommended (users look for these under pharmacometrics): in `python/mojolearn/pharmacometrics.py`
  `_LAZY` add `"nca": ".pharmadev", "bioequivalence": ".pharmadev", "drm": ".pharmadev", "pbpk_simulate":
  ".pharmadev",` and the four names to its `__all__`.

## 4. Backend and routes

- `python/mojolearn/_backend.py`: append `"_mojolearn_pharmadev",  # lane nf-pharmadev` to the binding tuple beside
  `"_mojolearn_pkpd"` (line ~316) and to the classical FAST set beside it (line ~399). Both tiers build.
- `python/mojolearn/host_surface.py`: a manifest entry after the pkpd one (line ~4739), the pkpd entry with:

      family="pharmadev",
      binding="_mojolearn_pharmadev_host",
      routes="_mojolearn_pharmadev",
      loaded_by="_backend._HOST_MODULES",
      sabotage_define="MOJOLEARN_HOST_SABOTAGE",
      training_lanes=("fn-pharmadev-nca", "fn-pharmadev-bioequivalence", "fn-pharmadev-drm", "fn-pharmadev-pbpk"),
      inference_lanes=(),
      forest_kinds=(),
      classes=("pharmadev.nca", "pharmadev.bioequivalence", "pharmadev.drm", "pharmadev.pbpk_simulate"),
      display="non-compartmental analysis, bioequivalence, dose-response fits and PBPK",
      host_modules=("pharmadev/pharmadev_host.mojo", "pharmadev/pharmadev_host_run.mojo",
                    "bindings/pharmadev_family_door.mojo", "bindings/pharmadev_native_door.mojo"),
      exports=("pharmadev_host_numeric_mode", "pharmadev_host_vendor", "pharmadev_host_column",
               "pharmadev_host_sabotage", "pharmadev_vendor", "pharmadev_numeric_mode", "pharmadev_native_api_v1",
               "x_pharmadev_call"),
      gate="tools/identity_break.py (cpu-identity-gate.yml)",
      wheel_note="Ships: the drug-development family's CPU route.",
      ships_in_wheel=True,

  then regenerate `python/mojolearn/_host_routes.py` with `python3 tools/host_routes_table.py --write` (it gains
  `'_mojolearn_pharmadev': '_mojolearn_pharmadev_host'` in both tables).

## 5. Build groups

- `bindings/merged_groups.json`: in each of the two GPU device sets (beside `"_mojolearn_native_pkpd"`, lines ~137 and
  ~234) a group `"_mojolearn_native_pharmadev": ["_mojolearn_pharmadev"]`; in the host set (beside
  `"_mojolearn_native_pkpd_host"`, line ~366) `"_mojolearn_native_pharmadev_host": ["_mojolearn_pharmadev_host"]`;
  add `_mojolearn_pharmadev` to the `darwin_metal1` list (the build script passes `--target-accelerator metal:1` on
  macOS, as build_pkpd.sh); the `_doc` note: "(_mojolearn_pharmadev, _mojolearn_pharmadev_host; release family
  pharmadev), one member each: new sources, no peak recorded yet."
- `bindings/development_groups.json`: `"pharmadev": ["_mojolearn_pharmadev"]` in the device groups (beside `"pkpd"`,
  line ~114) and `"pharmadev": ["_mojolearn_pharmadev_host"]` in the host groups (line ~275).
- `bindings/release_families.json`: a family after `"pkpd"` (line ~233):

      "pharmadev": [
       "_mojolearn_pharmadev",
       "_mojolearn_pharmadev_host"
      ],

  with its python rule `python/mojolearn/pharmadev.py -> pharmadev` and lanes `fn-pharmadev-*` (the lane
  declaration file `bindings/lane_tests/pharmadev.json` is this lane's).
- `tools/release_github_build.py` `MERGED_JOBS_PER_SET`: +2 identical, +2 fast, +1 host compiles (the comment
  pattern above it): 88 -> 93.

## 6. Packaging and smoke lists

- `packaging/linux/pack_wheel.py` (line ~227) and `packaging/linux/smoke.py` (lines ~158, ~192):
  `"_mojolearn_pharmadev",  # lane nf-pharmadev (2026-12-01)`.
- `packaging/linux/build_sets.sh` and `packaging/macos/build_release_wheel.sh` `FAST_CLASSICAL_NAMES`: append
  ` _mojolearn_pharmadev`.
- `packaging/macos/smoke.py`: a smoke function and its row `("_mojolearn_pharmadev", _pharmadev),`:

      def _pharmadev():                                       # _mojolearn_pharmadev
          r = mojolearn.pharmadev.nca(np.array([0.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32),
                                      np.array([0.0, 1.0, 2.0, 4.0, 8.0], dtype=np.float32))
          assert abs(float(np.asarray(r["cmax"])[0]) - 4.0) < 1e-6, r["cmax"]

- `tools/verify_linux_surface_qualification.py` `BINDINGS` suffixes: add `'_pharmadev'` (both lists, as `'_pkpd'`).

## 7. Identity lanes (the fragment `tools/identity_lanes/pharmadev.py` is this lane's)

- Lanes: `fn-pharmadev-nca`, `fn-pharmadev-bioequivalence`, `fn-pharmadev-drm`, `fn-pharmadev-pbpk` (RECORD OWED:
  the next release record). No
  `LANE_REVISIONS` entry (new lanes have no record). Floors: the function-lane floor of `tools/fixture_floors.py`
  (the pkpd lanes' row), if that file lists function lanes by name.

## 8. Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`, append; TAB separated)

    coverage-pharmadev-nca-auc-gpu	pharmadev/checks/sabotage/nca_auc_gpu.patch	build_pharmadev	gpu	fn-pharmadev-nca	pharmadev/nca_bodies.mojo pd_nca_subject: every log-trapezoid interval's AUC 0.1 % high (the lin up/log down and lin-log parts of the lane), the GPU binding only (lane nf-pharmadev)
    coverage-pharmadev-nca-auc-cpu	pharmadev/checks/sabotage/nca_auc_cpu.patch	build_pharmadev_host	cpu	fn-pharmadev-nca	pharmadev/nca_bodies.mojo pd_nca_subject: every log-trapezoid interval's AUC 0.1 % high, the host column only (lane nf-pharmadev)
    coverage-pharmadev-drc-se-gpu	pharmadev/checks/sabotage/drc_se_gpu.patch	build_pharmadev	gpu	fn-pharmadev-drm	pharmadev/drc_bodies.mojo pd_drc_curve: every standard error 0.1 % high (every part of the lane), the GPU binding only (lane nf-pharmadev)
    coverage-pharmadev-drc-se-cpu	pharmadev/checks/sabotage/drc_se_cpu.patch	build_pharmadev_host	cpu	fn-pharmadev-drm	pharmadev/drc_bodies.mojo pd_drc_curve: every standard error 0.1 % high, the host column only (lane nf-pharmadev)
    coverage-pharmadev-pbpk-lung-gpu	pharmadev/checks/sabotage/pbpk_lung_gpu.patch	build_pharmadev	gpu	fn-pharmadev-pbpk	pharmadev/pbpk_bodies.mojo pb_rate_matrix: the lung outflow rate 0.1 % high (every part: BDF, expm, RK45), the GPU binding only (lane nf-pharmadev)
    coverage-pharmadev-pbpk-lung-cpu	pharmadev/checks/sabotage/pbpk_lung_cpu.patch	build_pharmadev_host	cpu	fn-pharmadev-pbpk	pharmadev/pbpk_bodies.mojo pb_rate_matrix: the lung outflow rate 0.1 % high, the host column only (lane nf-pharmadev)
    coverage-pharmadev-be-se-cpu	pharmadev/checks/sabotage/be_se_cpu.patch	build_pharmadev_host	cpu	fn-pharmadev-bioequivalence	pharmadev/be_bodies.mojo pd_be_metric: the standard error 1e-6 relative high (every interval and p-value moves); bioequivalence runs on the host for both sides (lane nf-pharmadev)

## 9. Docs site and README

- `docs-site/`: a page for `mojolearn.pharmadev` from `docs/families/pharmadev.md` (the public docstrings carry the
  API); README family table row: "Drug development | `mojolearn.pharmadev`: nca, bioequivalence, drm,
  pbpk_simulate | identical, fast".

## Coverage round (2026-12-01)

Lane cov-nf-c. The four properties for every public name of `mojolearn.pharmadev`: nothing to change.
Every function had its arm (nca, drm, pbpk on both columns; bioequivalence host only), its lane, its bodies (nca, drm,
pbpk: one body for the kernel and the host; bioequivalence host only, `pharmadev/be_bodies.mojo` says why). The four
functions return dicts of arrays and hold no fitted state: their results are digested by the public function-result
digest call the shared-file owner (lane cov-audit-all) adds; no row here.

## GPU-gap round (2026-12-01)

Lane cov-nf-c-gpu-bayesbe. `bioequivalence` gets the GPU path: `pd_be_metric` (pharmadev/be_bodies.mojo) rewritten
over float64 words with a per-metric workspace span, one body for the host task (`pd_be_run`) and the kernel
`pd_be_kernel` (pharmadev/kernels.mojo, one thread per metric); Student's t quantile and tail ported to words in the
family (pharmadev/be_tails.mojo, core/tails64.mojo statement for statement); a new descriptor operation `PD_BE` (4;
`PD_COUNT` 5) on both tables (`pharmadev_device_v1` -> `pd_be_device`, `pharmadev_host_v1` -> `pd_be_host`); the door
connects the binding like nca (device None / 'gpu' / 'cpu'). Nothing compiled or run.

### Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`; TAB separated)

REPLACE the row `coverage-pharmadev-be-se-cpu` (§8) with the first line (the patch was rewritten against the word
body, which both columns now run), and ADD the second:

```
coverage-pharmadev-be-se-cpu	pharmadev/checks/sabotage/be_se_cpu.patch	build_pharmadev,build_pharmadev_host	cpu+gpu	fn-pharmadev-bioequivalence	pharmadev/be_bodies.mojo pd_be_metric (the word body both columns run): the standard error 1e-6 relative high (every interval and p-value moves on both sides) (lane nf-pharmadev; rewritten lane cov-nf-c-gpu-bayesbe). Not yet measured.
coverage-pharmadev-be-gpu	pharmadev/checks/sabotage/be_alpha_gpu.patch	build_pharmadev	gpu	fn-pharmadev-bioequivalence	pharmadev/kernels.mojo pd_be_kernel reads alpha as theta1's word (lane cov-nf-c-gpu-bayesbe): every device interval and bioequivalent flag moves; the host column is untouched. Not yet measured.
```

### Other shared files

- `python/mojolearn/host_surface.py` line 1478: `"fn-pharmadev-bioequivalence": "pharmadev.bioequivalence: TOST on log
  metrics, 2x2 crossover, paired and parallel designs (float64 words, GPU and CPU)"`.
- `SUPPORT_MATRIX.md` / docs-site: `bioequivalence`'s `device` is {None, 'gpu', 'cpu'} (its docstring).
- `tools/metal_float64_lint_allow.txt`: the d64 SAFE-HOST lines of bayes/REGISTRATION.md "GPU-gap round" cover this
  kernel too (the Float64 of core/d64_words.mojo is only in the `else:` of `comptime if is_gpu()`); the door's and
  pd_be_device's `pk_real` / `dw` run on the host before the launch.
- No `LANE_REVISIONS` entry: fn-pharmadev-bioequivalence was never recorded (RECORD OWED); the lane already ran both
  sides (its host route served both); it now has a real device side.

### Bindings to build

`_mojolearn_pharmadev` (GPU: the PD_BE entry, pd_be_kernel, pharmadev/be_bodies.mojo, pharmadev/be_tails.mojo,
core/d64_words.mojo, core/soft_f64.mojo), its CPU image and `_mojolearn_pharmadev_host` (the door). Native check:
checks/native_tests/pharmadev_check.mojo is now `native-check: cpu gpu` with `test_bioequivalence_columns`
(pharmadev/checks/be_suite.mojo: device words equal host words on a GPU build).

### Bits

Host column changes (no older bits are kept): Student's quantile (its starting value's power is exp(p log x) over
words, not the portable pow), so ci_lower, ci_upper and bioequivalent may move in the last bits; NaN p-values are the
canonical word. Every other host word is the old one (the same operations in the same order; products through
`identical_mul64` where the old body wrote `*`, the same IEEE product). The device equals the host by IEEE.
