# What we are waiting on (2026-12-09)

Everything open as of the afternoon of December 9, so none of it is forgotten. The running record is
`~/mojolearn-evidence/HANDOFF_2026-12-08_NIGHT_UNTANGLE.md` (addenda 14 to 16); briefs, results and audits are in
`~/mojolearn-evidence/briefs-20261209/`. Integration branch: `lane/everything` (the `src/` layout; the same commit as
`lane/src-move`). main is still the old layout at 6a304107b2.

Order (Andrew, 2026-12-09): every lane and its audit merged first, then ONE compile round, fix what it shows, then
the GPU boxes. No builds while lanes are working. This is not a release.

## 1. Lanes running (12)

Audit-and-fix lanes (each works in its lane's worktree; merged when it reports):

| Lane audited | Also doing |
|---|---|
| parity-tests | the smoke's `tests` step, the 397 successors matched by file name only |
| parity-api | every runtime's handling of the zero-width value and the new union kind |
| extras-into-core | NumPy column stacking out of the runtime; the medical-image alias; the R single-cell adapter; ONE container-neutral single-cell plan with a slot table per container (anndata, sce) |
| deleted-api-audit | `verify --check MODEL`; `model_sha256` on every host model |
| deleted-doors-audit | checks for the restored behaviours; re-reading the "equivalent" verdicts |
| fault-arms | numeric-profile lane, the catalog lane's command, the guessed call keys |

Implementation lanes (each gets an audit-and-fix lane when it reports):

| Lane | What |
|---|---|
| doors-device | the caller-held `resident()` device scope restored; `Session.upload`; Array reductions into the core; IsolationForest multi-device |
| doors-meta | make_scorer options; nested estimators in meta-estimators; the `cv` forms of the four CV estimators; radius `predict(X=None)`; refusal words |
| doors-data | label dtypes kept; out-of-range integer ids refused; output squeezes; fingerprint inputs; resample of any dtype; AutoARIMA save / load; scaler `copy=False` |
| src-no-python | the 29 Python files under `src/` moved out or rewritten in Mojo; a check that none returns |
| runtime-decisions | every decision in the Python runtime (`_runtime.py`) moved into the core; the same hand-made decisions deleted from the other eight runtimes |
| trees-multi2 | multi-output GPU predict argmax on the device; ExtraTrees, `splitter='random'` and the regressors; `class_weight` and `oob_score` |

## 2. Merges owed into the integration branch

Merged: trees-multioutput (audited), parity-tests (before its audit, because it fixes `import mojolearn`; its audit is
merged again), pipefail-scripts (audited).
Owed, each after its audit: parity-api, extras-into-core, deleted-api-audit, deleted-doors-audit, fault-arms,
doors-device, doors-meta, doors-data, src-no-python, runtime-decisions, trees-multi2.
At each merge: all generators (now also `tools/ops/embed_framework_tables.py`), all checks, the sabotage patch check,
the tool tests; conflicts expected in `python_capi/mojolearn_capi/_runtime.py`, `src/core/member_host_door.mojo`,
`src/core/verify_run.mojo`, `.github/workflows/light-checks.yml`.

## 3. The one compile round (after section 2 is empty)

1. Local `-O0` compile check on the laptop (Apple and CPU code).
2. Box (CPU, 32 cores): split build (26 units), single-library build with the owned-host-math stage on (first build
   of that stage; the box needs the `pkg` environment), both smokes, the native checks (701 of 707 at 5e5d7acaac;
   fixes merged since, not rerun), the Python adapter's tests with the `[anndata,torch]` extras.
3. The nine adapters' conformance tests against the built library: none has been run since the refactor (Julia
   and R were repaired by reading; Lean has never been run against a library).
4. Fix wave for everything that round shows; rebuild.
5. Fast-forward main to the integration branch once it builds and smokes.

Nothing written by any lane today has been compiled or run.

## 4. GPU round (after section 3)

- Rent the L40S and the MI300X: GPU builds of the C library; the PTX rounding-pin stage (never yet built on a GPU
  target since the refactor); GPU smoke.
- Record the references: 2,818 lanes owed, 143 that differ from stale references, plus every lane added today.
- Fault arms: every recut arm must print CAUGHT (`core_fault_runner.py` on host and a GPU target,
  `native_fault_runner.py`); no arm has been shown caught yet.
- Bundled-model rows 36 / 38 need a GPU run to produce the model files (job text in the fault-arms audit).
- Nothing has been timed; measurement only when Andrew asks.

## 5. Only a build or a run settles these

- broadcast_relu value lanes; Pan-Tompkins; meta-clone; the sequential_plan crash.
- CSP oracle: `patterns_` cell 12 (float32 precision against the tolerance); the rank-None and Xdawn causes.
- Multi-output trees: the device code that turns the stored codes address into a pointer; the required trait
  member; the stump's split with the device's quantile bins; the multi-output round trip with class codes.
- `RFE.fit_transform` fit keywords; the ONNX reader check's three format details; the fault-arm lanes built on
  guessed call keys (mesh weight count, UNet fit values).
- The reordered `extend` in the AMD box scripts (the Mac dead-man's deadline now moves first).

## 6. Small owed items (mine, after the lanes that touch the same files merge)

- Generate the Python adapter's C declaration table from the header (today it is hand-written and checked by
  `tools/ops/check_python_signatures.py`).
- README, SUPPORT_MATRIX, CHANGELOG and docs-site counts (433 estimators / 540 functions are stale; the manifest
  has 435 / 551 and will move again). Add Lean to the README once it has run.
- The copyright line `SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors` in every source file and
  generator template, as one scripted commit after the compile round (conditions in FOLLOWUPS.md).
- AGENTS.md: the path edits for `src/`, the two build-stage sentences (PTX pin, owned host math), the
  `~/mojolearn-ops/box_job.sh` lines.
- Layering: 138 rule-b edges left (the metricsfn 16 and the META / model_selection cluster first).
- `tools/identity_math_lint.py` fails (33 raw math sites in identical code not on the numerics seam or the allow
  list: 23 sqrt, 3 tanh, 3 exp, 2 log1p, 1 log, 1 atanh; 3 stale allow lines) and no workflow or merge check runs
  it: a lane to put each site on the seam or allow it with a reason, and wire the lint into the light checks
  (queued behind the five-subagent limit).
- A cleanup audit of `tools/` (182k lines) for dead scripts and old Python-only paths: not started.
- The CPU box lease ends about 18:00 UTC: pull its results first; rent again for the compile round.

## 6b. Product gaps reported by the parity-tests audit's readers (unverified; each needs a fix or a reason)

- Core refusals that lost their "ValueError:" class word, so Python raises MojolearnError: gbdt_schema.mojo:927-984,
  x_decomp/fn_entry.mojo:114, the prep / select / iterative-imputer admissions, admitted_f32_plan.mojo:142, eigh.
- `UnsupportedModel` has no `.source`. `linalg.qr` returns 4 fields, not R.
- `CausalLM.load` checks the path before the profile; `CausalLM.vendor_used()` / `check()` are missing.
- The Python adapter calls `__array__` / `__bool__` / `__fspath__` hooks instead of refusing them (_runtime.py:1121).
- The parity-tests audit's helpers left about 135 uncommitted Python test files (Andrew stopped that: no new Python
  test files) and 28 Mojo checks in the parity-tests worktree; four tracked Python test files were overwritten there
  (neighbors, cholesky, spectral, causal_lm_device) and must be restored from git before that branch is merged.
- 1,336 old test functions were read as having no successor check (chunk reports in briefs-20261209/parity-audit-E/):
  the missing behaviour checks belong in Mojo native checks, not Python.

## 7. Decisions that are Andrew's

- When to release (nothing here starts one).
- Any "decided design" behaviour difference from the old doors that the doors audit finds has no decision record
  (list arrives with that audit).
- Whether the process lock moves into the core (open from the lost-mechanisms audit).
- `device='cpu'` beside a GPU column is now refused (the old package allowed it): keep or restore.
- The four old R single-cell helpers (`sce_normalize`, `sce_variable_genes`, `sce_reduce`, `sce_cluster`): kept for now.
