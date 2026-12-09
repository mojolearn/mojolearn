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

## 1b. State at about 20:30 UTC (supersedes the two tables above where they differ)

Merged into the integration branch (head 80bf692367): trees-multioutput, parity-tests and its audit, pipefail-scripts,
parity-api, fault-arms, extras-into-core, deleted-doors-audit and its audit, deleted-api-audit and its audit.
Running (8, cap 10; rules now in AGENTS.md: subagents call no subagents, calls are structured to avoid conflict and
overlap, no new Python tests):
- audits that also finish their lane's leftovers: doors-device (metric functions' resident slots), doors-meta (nested
  estimators in meta-estimators, lazy LeavePOut), doors-data (resample ranks, owed lanes), src-no-python,
  runtime-decisions (core side only for now: see below);
- trees-multi2 (implementation; audit owed);
- adapters-dedup planning lane (READ-ONLY): inventory of the eight non-Python runtimes, the plan for the three
  layers of adapter duplication, and which work groups can start without file overlap.

WAITING ON OTHER LANES (Andrew: conflicting changes wait):
- THE WIDE ADAPTER LANE: every decision out of all nine hand-written runtimes into the core (list-of-arrays results,
  absent marker, one digest encoder, exog layout, whatever the inventory finds), then compact generated wrappers
  (layer 2) and one shared conformance case file (layer 3). Starts after doors-device, doors-meta, doors-data and the
  runtime-decisions core side have merged. This lane ALONE may call three helpers (Andrew), split by language:
  C++ / Rust / Go; Julia / R / MATLAB; Lean / Mojo; the parent owns the core, schema, generators and Python.
- THE REFUSAL CLASS WORDS: 13,149 core refusals carry no exception class word (Python raises RuntimeError where the
  old package raised ValueError / TypeError). Wide and mechanical across src/: after the lanes above merge.
- MORE OUT OF src/ (Andrew: keep moving things out): after the src-no-python audit merges, a lane inventories what
  under src/ is not core source or the data it reads (benchmark and experiment Mojo programs, old bench drivers,
  anything a product build never compiles) and moves it to bench/ or tools/. Directory moves conflict with every
  lane in flight, so it runs when the tree is quiet.
- The 28 unreviewed Mojo checks on branch archive/python-tests-disaster-20261209 (reviewed and taken one by one;
  its 157 Python test files are never merged).
- The identity math lint lane (33 raw math sites).

## 1c. Adapter duplication: what is done, what is owed (state on 2026-12-10, early)

Raised by Andrew as five items; each with its true state and its owner.

| Item | State | Owed |
|---|---|---|
| The digest() encoder written again per runtime | The wide lane moved the GRAMMAR into the core: every language now packs the value as one TREE and the core writes the digest text (checked case by case against the old Python encoder: no digest bits change). The second wave makes every packer send a text leaf's length. | The audit of the second wave reads all eight non-Python runtimes and confirms no copy of the grammar is left (only the generic value packer, which is the same packing a call's values use), and deletes any that is. "It would change every digest" is never a reason to keep one. |
| Decisions still in the Python runtime (`_runtime.py`) | Re-audited row by row (lane thin3-core, 2026-12-09; `thin3-core-RESULT.md` D3): of the 108 rows, MOVED 25 (this pass: the ragged X joined by the core, every splitter's split answered as (train, test) pairs so `_folds_of` is gone, digest's second tree walker gone), GLUE 53 (each with its one-line reason), STILL A DECISION 30. Dead functions: all five gone. `_nest_flat` is glue (the one reader of the core's declared nesting). | The 30: the rank forms (10: the answer's shape back to X's needs a sizing entry that takes X's descriptor), `_chains` / `_unchain` / `_per_key` (function any-rank folding, dict-of-arrays loop), `_answer_form`'s scalar / tuple_of_tuples branches, `_split_by` / `_SplitFields` and `_ragged_out` (the core's list form on attributes), the `_contain` / `_Contained` containers incl. `labels_dict`, `_scalar_dict`, Generator.dropout's `_shaped`, `_ordered_answer`'s kind / device, `_grid_candidates` / `_shape_result`, `_function_call`'s list cuts, `Array.astype` (needs a core array_astype). Each row names its core mechanism in the RESULT; one core lane per group. |
| Generated wrappers (one setter per parameter) | Compact form done with the same public API: Rust (one macro row per setter), Lean (two macros), Julia (one table), MATLAB (one schema data file for 557), Mojo. | Go and C++: the audit found nothing to shrink without changing the public API (already one line per item). Python, Go and MATLAB have an API-changing compact form (dynamic classes, generic options, one class): Andrew's decision 6. If he says yes, one lane per language. |
| Generated conformance tests per language | One shared case file (`src/capi/tests/conformance.cases`) read by Go, Julia, R, MATLAB, Lean, Mojo, Python; C++ and Rust in lane thin2-g1 (finished, merging); C in lane thin2-core (running). | After the merge: confirm no per-language generated case file or emitter is left in any template (`rg conformance_generated`), and delete the C headers `conformance.h` / `function_conformance.h`. |
| Behaviour that differs by language (found by the inventory) | exog fixed in the core. | KMeans label base, the "none" position form, R / MATLAB int-or-float, MATLAB not lending arrays, flat row reads in Julia / R: Andrew's decisions 1-5 in section 7. |

Order from here: merge the second wave (four lanes) -> one audit-and-fix lane per group -> the third pass per language
(the "AFTER thin2-core" edits each language lane wrote down: lazy splits as pairs, caller-buffer list call, typed
container items, result-container rows, the cross-language digest case) with the `_runtime.py` re-audit in the Python
group -> its audits -> then the wide lanes that need a quiet tree (refusal class words, more out of src/) -> the ONE
compile round.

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
