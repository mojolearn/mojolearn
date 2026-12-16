# What we are waiting on (2026-12-09)

Everything open as of the afternoon of December 9, so none of it is forgotten. The running record is
`~/mojolearn-evidence/HANDOFF_2026-12-08_NIGHT_UNTANGLE.md` (addenda 14 to 16); briefs, results and audits are in
`~/mojolearn-evidence/briefs-20261209/`. Integration branch: `lane/everything` (the `src/` layout; the same commit as
`lane/src-move`). main is still the old layout at 6a304107b2.

Order (Andrew, 2026-12-09): every lane and its audit merged first, then ONE compile round, fix what it shows, then
the GPU boxes. No builds while lanes are working. This is not a release.

## 0. STATE ON 2026-12-09, EVENING (read this first; sections 1, 1b and 2 below are history)

### 0g. STATE AT ABOUT 00:15 UTC ON 2026-12-11 (read this first)

- Integration head c1ebf4b776 (`lane/src-move` = `lane/everything`): wave 3 merged after audits: owed-core, owed-py,
  iterimp-save, seams (check_layering b=0), go-api, rust-offered, matlab-mojo, dead-mojo, cicd-eval, dedup-core,
  store-rollout (63 families on `core/member_store.mojo`), schema-compact (member table 168,239 -> 104,365 lines,
  function table 85,753 -> 57,003), verify-compact (98,308 -> 75,174), mojo-compact (56,771 -> 49,714). Local -O0
  front-end check clean on e26932e3f7. No Claude attribution on commits (Andrew, 2026-12-10): a `commit-msg` hook in
  the main checkout's `.git/hooks` strips it; `~/.claude/settings.json` `attribution` is empty.
- ROUND 8 ON THE BOX (c1ebf4b776): split library built, 26 units, 1,133 s. C smoke: 1,205 member cases, 4 fail
  (`briefs-20261210/round8/smoke-remaining.txt`); function smoke clean; verify lanes 419 matched / 218 differ (stale
  references) / 0 refused. Adapters (`round8/adapters/*.log`): Python 233 failed / 5,928 passed; Julia 438 / 8;
  R 934 / 14; Go 167 failing subtests; Rust threaded file 15 of 15 (THE DEADLOCK FIX HOLDS; measured in round 7 too)
  and its conformance file stops at a reader defect (dtype BOOL); C++ builds, 97 of 97 ctest tests fail (generated
  method words differ from the core's by an INPUTS flag; rank -1 outputs; refusal texts); Lean refuses a stale shim
  (the box reused a tree; lakefile dependency); Octave: wrong test entry. Native checks: two runs timed out at 3 h
  while compiling groups: not yet run. Box disk filled once (150 GB): one tree, one toolchain environment now
  (`/root/next7`).
- LANES RUNNING (briefs `briefs-20261210/`): r8-cpp-rust, r8-go-py, r8-jrlo, r8-core (`_r8_common.md`); behind-c-a
  (Rust, Go, C++, core entries) and behind-c-b (Julia, R, MATLAB, Lean, Mojo API): all adapter LOGIC moves behind the
  C ABI (`behind-c.md`, shared file `behind-c-CORE-ENTRIES.md`); interchange (DLPack and the Arrow C structs in and
  out; the per-library input code refactored onto them; same array type out as in; AnnData / MuData / R frames);
  onnx-port (ONNX-ML classical import and ONNX export in the core); triton audit (`triton/` backend written, not
  built). Each gets an audit lane (`_w3_audit.md`, `_fix_audit.md`) before merge with `ops/merge_lane.sh`; merges run
  one at a time through `~/mojolearn-evidence/compile-20261210/merge_queue.sh <lanes...>` (it ends with the
  front-end check).
- QUEUED: a Python lane for behind-c after interchange merges; the changed-only release lane (entry points and
  seven invariants in `cicd-eval-AUDIT.md`); the other 10 member stores (`store-rollout-RESULT.md`); gofmt alignment
  of `functions_generated.go`; verify re-record (218 lanes; `fix-verify-explained.txt` covers 201: the rest need
  their cause first); native checks with the group count from the cores; single-library smoke; the Triton container
  test; MATLAB proper; GPU round.

### 0f. STATE AT ABOUT 21:00 UTC ON 2026-12-10 (read this first)

- Integration head f53987b0d1: every lane of the second fix round and of the adapters' first run is merged after its
  audit (fix-round2, fix-round2b, fix-cpp-args, fix-go-lean, fix-julia-r, fix-py-conf, fix-locks, fix-py; reports
  `fix-*-RESULT.md` / `-AUDIT.md` in `briefs-20261210/`). No lane is running. All generators and checks pass, 1,483
  tool tests, check_layering b=17. Local checks on the merged tree: Lean library and tests compile, go vet, cargo
  check with conformance, C++ with -Wall -Wextra -Werror, C runners, Python compileall, Julia loads to the library
  load, R parses.
- THE DEADLOCK IS MEASURED: `sync_parallelize` entered from several outside threads at once hangs (Rust abi10's
  four-thread KMeans / StandardScaler test: default hangs 3 of 3; `MOJOLEARN_CPU_THREADS=1` passes 3 of 3). Fix merged,
  NOT YET RUN: one gate at the host split (`src/core/device_work_lock.mojo` `device_work_split_claim`): a second
  outside caller runs its items in its own thread, never waits. The ask for Modular is a local file,
  `briefs-20261210/modular-ask-sync_parallelize.md`, not sent.
- BOX cpc1: round 6 (bcd631197a: everything but fix-locks and fix-py) building, then its smoke and seven adapters'
  tests; round 7 (f53987b0d1, with both) is queued on the box to start when round 6 ends (`run.sh` in
  `/root/mojolearn/box-out/round7-f53987b0d1/`); Rust runs with default threads in round 7 (the deadlock test).
  Progress: `~/mojolearn-evidence/compile-20261210/box/round6-progress.txt`. Native checks `cpc1-0002` still compiling
  its 14 group programs (raise NC_TS_GROUPS to the cores next time).
- OWED, next round: IterativeImputer save / import in the core (pickling); svd / butter answer the one array as the
  old package did; `__dlpack_device__` called on a user object and an object posing as pandas trusted by its module
  (Python boundary); Go and Rust read of a non-estimator `result` attribute; accuracy_score's words for non-integral
  float labels; a multi-output fit on codes answers one class list; MATLAB shifts a missing required array; the Mojo
  API takes no fit_params for fit_conformalize; a CPU request for a neural family on a GPU wheel takes no lock; the
  14 layering seams; MATLAB / Octave and the Mojo API runner have not been run; single-library smoke; verify
  re-record (205 lanes; `fix-verify-explained.txt` covers 201).

### 0e. STATE AT ABOUT 19:10 UTC ON 2026-12-10 (read this first)

- SECOND SMOKE (split library at 4ae9bdc9ee, all six fix lanes): member cases 8 of 1,191 fail (215 before); function
  smoke 5 (48); verify lanes 432 matched, 205 differ (stale references), 3 refused. Remaining lines:
  `~/mojolearn-evidence/briefs-20261210/round5/round5-remaining.txt`.
- COMPILER CRASH: `mojo build` segfaulted (rc=139) on different units in two builds that ran beside other builds; a
  build alone on the box (1,239 s) did not. Run ONE build at a time on the box. Unconfirmed cause; if it recurs alone,
  write the reproducer for Modular.
- ADAPTERS, FIRST RUN (logs `round5/adapters/`): C++ does not build under -Werror (16 parameters taken and not sent:
  the caller's X_train / y_train dropped); Python 1,034 failed / 5,158 passed (405 conformance, 357 unknown device not
  refused, hooks executed at the boundary); Go's case reader overflows on a big integer; Rust: 17 unit tests pass,
  then `tests/abi10.rs` DEADLOCKS (five tests asleep on a futex: the first multi-threaded use of the library);
  Julia does not precompile (a method defined twice); R stops at `eval` applied to `{`; Lean's tests have an
  unterminated comment. MATLAB / Octave and the Mojo API runner not yet run.
- LANES RUNNING (briefs in `briefs-20261210/`; each gets an audit lane from `_fix_audit.md`): fix-round2,
  fix-round2b, fix-cpp-args, fix-locks, fix-py, fix-py-conf, fix-go-lean, fix-julia-r.
- Native checks job `cpc1-0002` at 4ae9bdc9ee queued on the box (the first, `cpc1-0001`, timed out on its build
  while three other builds ran).

### 0d. STATE AT ABOUT 16:45 UTC ON 2026-12-10 (read this first)

- Integration head 4ae9bdc9ee: ALL SIX fix lanes merged, each after its audit lane (reports `fix-*-RESULT.md`,
  `fix-*-AUDIT.md` in `~/mojolearn-evidence/briefs-20261210/`); cases-one and verify-cover2 merged too (the two
  conformance JSON files are out of git; `check_verify_coverage.py` runs at every merge). All generators and checks
  pass, 1,460 tool tests pass, check_layering b=17. No lane is running.
- Box cpc1: the single library built at 3dea21538d (rc=0, 5,503 s, owned host math stage ran). Builds with a smoke
  after each: round3 (34d2df7a3a, three fix lanes), round4 (859083abf3, five), round5 (4ae9bdc9ee, all six); progress
  in `~/mojolearn-evidence/compile-20261210/box/round5-progress.txt`, results on the box under
  `/root/mojolearn/box-out/round<N>-<sha>/`. Native checks job `cpc1-0001` (at 3dea21538d) was still on its build.
- OWED for the next fix round: `fit_forest` str class labels (schema form `[m] or [m,t]`); PCA fit_transform keeping
  its own projection (now fit then transform for n_components None / fraction / 'mle'); the spherical transforms'
  sizing with a caller's buffer and `pairs=True`; `trees-multi.rf-cw-dicts` (five prints in `fix-verify-AUDIT.md`);
  `accuracy_score` float labels (scikit-learn serves them); Cholesky solve with an n x 0 B refusal words; the 14
  layering seams of `layer-ens-AUDIT.md` and the store-leaf choice of `layer-rest-AUDIT.md`.
- After a green smoke: re-record verify references on the box (`gen_verify_table.py --record <file> --new-version
  --explained ~/mojolearn-evidence/briefs-20261210/fix-verify-explained.txt`; procedure in `fix-verify-AUDIT.md`);
  smoke the single library; native checks; the other eight adapters' runners and the Python tests; then GPU.
- Queued lanes, briefs written, not launched: `go-typed.md`; Rust / Go NOT OFFERED lists (table in
  `left-rust-AUDIT.md`); dead Mojo files (reachability list first); the generated schema tables' size.

### 0c. FIRST BUILD AND FIRST RUN (2026-12-10, about 15:20 UTC); the fix wave (read this first)

- Box cpc1 built the SPLIT C library at 3dea21538d: 26 units, rc=0, 1,928 s. The single-library build (owned host
  math) was still compiling with no error at 16:00. Native checks job `cpc1-0001` queued on the same box.
- C smoke against the split library (after one loader fix: a fixture whose targets are not one per row):
  1,191 member cases replayed, 215 distinct cases FAIL; function smoke 48 failures; twenty hand refusal-text tests
  (the class word now leads the text); verify lanes in the smoke: 436 matched, 203 differ, 20 refused, 2,897 owed
  (no reference yet). Every failure with its got / want lines: `~/mojolearn-evidence/briefs-20261210/round1/`.
- FIX WAVE, six lanes (briefs `_fix_common.md`, `fix-*.md`; worktrees `~/mojolearn-wt/fix-*`, cut from e3ab361a14):
  fix-metrics, fix-convc, fix-csmoke, fix-conv-ab, fix-hand, fix-verify. Each gets an audit lane
  (`_audit_common.md`), then merge with `ops/merge_lane.sh`, then rebuild on the box.
- Split build of the merged head e3ab361a14 started on the box (`/root/next2`, results
  `/root/mojolearn-evidence`-> `/root/mojolearn/box-out/round2-e3ab361a14/`).
- Merged since the build (all audited): left-cpp, left-rust (C++ / Rust / Go leave no method out; runtime helpers
  renamed so generated methods keep the core's names), layer-seq, layer-rest, layer-ens (check_layering b=17),
  json-compact, legacy-py (schema `python` key gone). Audits still running: cases-one, verify-cover2.
- Queued lanes, briefs written, not launched: `go-typed.md` (after cases-one merges); the Rust / Go NOT OFFERED lists
  (table in `left-rust-AUDIT.md`); the 14 owed seams of `layer-ens-AUDIT.md`; dead Mojo files (reachability list
  first); the generated schema tables' size (after reading their build cost).

### 0b. Wave 7, launched 2026-12-10 about 15:00 UTC on Andrew's word (briefs `~/mojolearn-evidence/briefs-20261210/`)

Seven Opus lanes, each `~/mojolearn-wt/<lane>` on `lane/<lane>`, cut from 3dea21538d; none is merged. They run nothing;
the orchestrator merges each with `ops/merge_lane.sh` between rebuilds of the compile round.

| Lane | Work |
|---|---|
| layer-seq, layer-ens, layer-rest | the 138 layering edges (sequence / autograd; ensemble / model_selection / x_prep / metrics; the rest) |
| left-cpp, left-rust | the methods the generated wrappers leave out: C++ 72, Rust 61, Go 3 |
| legacy-py | inventory of the Python outside the adapter, dead files deleted, fixture `generate.py` out of `src/`, stale `python` schema keys |
| verify-cover2 | per-name verify coverage from the core's table, a check that fails on an uncovered name, a lane for every real hole |

CPU box cpc1 (RunPod, 32 vCPU, 256 GB) is up for the compile round: `tools/cpu_central.sh status`; results under
`/root/mojolearn/box-out/round1-<sha>/` on the box; progress in `~/mojolearn-evidence/compile-20261210/box/`.

### 0a. Compile round, laptop part (2026-12-10, running record; logs in `~/mojolearn-evidence/compile-20261210/`)

Nothing here is a build of the library: these are the checks the laptop can make without it.

| What | How | Result |
|---|---|---|
| Mojo front end of the C library | `fe.sh` (guarded `capi_build.sh --compile-check`, one worker) | eleven errors fixed over seven runs. The ninth run (head 0669f796b8) reported no error in 30 minutes: 100% of one core for 17 minutes, then code generation, which swapped (35 GB of swap at 2 GB resident, CPU near 10%) and was stopped by hand. This is as far as the laptop goes; errors the compiler reports only while generating code are still unseen. The guard now stops on swap in use |
| C smoke runners | `cc -fsyntax-only` | pass (two helpers restored in `smoke_p3nn2a.h`) |
| Go | `go build`, `go test -c` | package compiles, tests compile to the link step. Three name collisions fixed; `Bools` type against `Bools(...)` predates this wave, so the Go package had not compiled for some time |
| Rust | `cargo check --all-targets`, also `--features conformance` | pass (one generated macro row, one test match) |
| C++ | `clang++ -std=c++17 -fsyntax-only` on the three test files | pass. An input's Python alias left seven methods out (PLSRegression had no `fit`): LEFT 79 -> 72 |
| Julia | parse of every file, then `include` of the module | loads to the library load (one splat) |
| R | `parse` of 25 files, `cc -fsyntax-only` of the two C files | pass |
| MATLAB | Octave's parser over 1,026 files, MEX C file against Octave's header | pass after one fix: `Model` had two static methods named `tree_value`, which refuses the class and every estimator under it |
| Lean | `lake build` | pass |
| Python adapter | `compileall` | pass |

Not checked on the laptop: the Mojo API adapter and the 1,158 native checks (they need the compiler past the front
end), every runner and test (they need the library).

Found and owed after the first build: the generated C++ still leaves 72 methods out and Rust 61 (Go 3); each needs
its form or its reason.

Andrew, 2026-12-09 evening: "we must do EVERYTHING in the plan ... then compile and debug and fix"; "MOVE WHATEVER WE
CAN INTO THE CORE and make the adapters THIN"; no release without CPU and GPU working (AGENTS.md part 4). Spend limit
is fine. Briefs: `~/mojolearn-evidence/briefs-20261209/wave6_common.md` and one `<lane>.md` per lane; results
`<lane>-RESULT.md` beside them.

Merged and pushed (integration head bdcbf79818 = `lane/src-move` = `lane/everything`): every lane of sections 1, 1b
and 2, mathlint, nested-meta, the five adapter passes (thin .. thin5). Tool tests pass; every generator and check
passes (identity math lint included). Nothing has been compiled.

Decided by Andrew (wave6_common "DECIDED" 1-8): the core's container everywhere; cluster labels are the core's values
in every language (no adapter +1); "no position" is -1 from the core everywhere; the process lock moves into the core;
the four R single-cell helpers are deleted; generated wrappers emit parameter data once (Go table; Rust / C++ typed
setters, docs once; Python and MATLAB public form unchanged); `device='cpu'` on a GPU library is served by the core.

WAVE 6 IS MERGED. STATE AT 05:30 ON 2026-12-10 (integration head ef36acde04 + this note, pushed, = `lane/everything`;
1,060 commits since bdcbf79818; generators and checks pass, check_layering a=0 b=138, tool tests 1,408 pass; NOTHING
COMPILED OR RUN: every Mojo line, every adapter line and every case written since the afternoon of 2026-12-09 is
unbuilt). No lane is running. Briefs `<lane>.md`, results `<lane>-RESULT.md` in
`~/mojolearn-evidence/briefs-20261209/`; `ops/merge_lane.sh` there merges, regenerates, checks and tests.

MERGED since the 03:30 note: meta-rest, pin-rest, src-out, driver-ctx, driver-ctx2, dead-run, caps-behind-c,
caps2-core, caps2-adapt, arrow-y; the native check runner's marker rule (line 2, or 3 after a copyright line: four
checks had been silently skipped; the copyright commit would have hidden all of them).
What that added: the nested meta-estimator made by the other library is served for Pipeline / ensemble / search,
with clone, pickle, save and load (the last device request the old package served that the core refused); device-0
pinned families take the caller's lock then device 0's; each multi-GPU driver has its own context per (caller
device, target device); 14 benchmark / probe files moved out of `src/`; 71 + 23 dead binding-era modules deleted;
four lost capabilities wired behind C (Arrow columns as y / sample_weight / arrays, IDNA host names, the resident
scope's label-code cache, categoricals of numbers), `resample` with datetime and text arrays.
Numbers: 1,218 member cases; C smoke 22,624 lines in 77 headers (37,522 in 87 at the start); 1,193 native check
files (the runner finds 1,158 marked checks); `_runtime.py` 7,199 lines; generated estimators Rust 27,671, Go 35,244,
C++ 18,231, Python 36,057.

NEXT: THE ONE COMPILE ROUND (section 3), in this order:
1. Local front end only (the laptop cannot code-generate the whole C library: memory note
   laptop-cannot-codegen-full-capi-dec6): `bash tools/compile_slot.sh bash tools/ops/capi_build.sh --compile-check`
   with memory and disk watched; stop it when the log goes quiet with no error; fix every front-end error it names;
   repeat until the front end is clean.
2. CPU box (32 cores; `~/mojolearn-evidence/build-20261206/boxround-b2.sh` is the last round's script): the split
   build, the single-library build with owned host math, both smokes, the native checks (all 1,158), the nine
   adapters' conformance runners over the 1,218 member cases and the function cases, the Python adapter's tests.
   Also there: the Mojo trait-default trial (`src/mojo_api/tests/trait_default_trial.mojo`); the two-thread lock
   checks (`lock_device_*`, `core10_lock_check`, `lock_device_block_busy_check`, `lock_device_root0_check`,
   `lock_device_driver_ctx_check`); `tools/ops/wheel_verify_smoke.sh`; the values the conversion lanes left to be
   printed once by a program (RUN OWED in conv-a / conv-b / conv-c / cases-fix RESULT files).
3. One fix wave for everything the round shows; rebuild; then the GPU round (section 4): also two libraries in one
   directory (device='cpu' on a GPU install; the nested meta from the other library; RUN OWED in meta-cross /
   meta-rest / final-core), and a two-GPU box for the context and lock checks (lock-fix2 / pin-rest / driver-ctx).
4. After it builds and smokes: fast-forward main; the copyright-line commit; the decision on committing generated
   output.

NOT DONE BEFORE THE COMPILE, WITH THE REASON:
- The 138 rule-b layering edges. The orchestrator triaged them (2026-12-10): 83 distinct imported modules; only 3 of
  them (5 edges) could be declared leaves as they stand; the other 133 edges need code moved or groups redrawn
  (autograd's model / ops_api / model_execution imported by the sequence family: 43 edges; the ensemble /
  model_selection / x_prep / metrics cluster: about 60; capi split units importing family modules: 17). No
  behaviour depends on it and the build tolerates the edges today; it is a design task to do with a compiler.

AFTER THE FIRST BUILD (each with its exact design; two lanes declined to write these unseen): core10-RESULT.md K1-K5
(five mechanisms that change a result layout every language reads) and F1-F10 (ten answer forms, to be built beside
the old form behind a per-state opt-in); the five neural families on the process lock; the C smoke checks and old-test
rows listed as FORM NEEDED in conv-a / conv-b / conv-c / cases-fix RESULT files.

FOR ANDREW, not blocking: AGENTS.md names five tools that no longer exist (tools-clean-RESULT.md; his rule text:
flagged, not edited); the search classes' `get_params` default is `deep=True` (scikit-learn's; the old package had
`deep=False`); on 2026-12-09 the orchestrator removed 94 clean, pushed, merged worktrees to free disk (branches all
kept); `gpu_plugins` install help was restored.

Section 7's items "device='cpu' beside a GPU column", "process lock" and "R single-cell helpers" are DECIDED above.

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
| Decisions still in the Python runtime (`_runtime.py`) | Lane thin4-core (2026-12-09; `thin4-core-RESULT.md` D1): of the 108 rows, MOVED 44, GLUE 59, STILL A DECISION 5. Moved this pass: the ten rank forms (SchemaMethod x forms 3 / 4, `_strided_in` by form, the new ABI 15 entry `mojolearn_member_output_form_x` sizing a dst in X's shape, a RESULT laid out in X's terms), `_answer_form`'s scalar / tuple_of_tuples, `_split_by` / `_SplitFields` and `_ragged_out` (`member_result_cut_by`), the records / named / ragged / rows_tuple containers (`_python_forms`), `_scalar_dict` (rank-0 outputs), `_shaped` (shape_block + `answer_pair`), `_ordered_answer` (outputs "given"), `Array.astype` (core `array_astype`). GLUE now too: `labels_dict` (a map of two reads keyed by label values), `_grid_candidates`, `_shape_result`, `_function_call`'s field reads. `_runtime.py` 7,499 -> 7,361 lines. Lane thin5-core (2026-12-09, D3; `thin5-core-RESULT.md`): MOVED 47, GLUE 59, STILL A DECISION 2. `_chains` / `_unchain` / `_per_key` moved (function arrays "fold_tail", outputs "tail_of", FunctionLayout.per_key looped by the core's `_per_key_call`), and a METHOD output's container (SchemaMethod.container_output, `member_result_container`: Session.shape's tuple, learning_rates' list, for every adapter). `_runtime.py` 7,361 -> 7,369 lines (the per-key and nested reads are glue); `for` statement lines 158 -> 158; `_np.` uses 48 -> 47 (rg counts). | The 2 left: `_contain` / `.one` now serve only a FUNCTION output's container (causal's band tuple, model_selection's fold_sizes rows: the language lanes' tests pin those as the adapter's wrap this wave, and the rows form is Andrew's open decision 5). The core writer is ready (`member_result_container`); applying it in `function_call.mojo` `_call_body` is one call per such output once decision 5 is taken. |
| Generated wrappers (one setter per parameter) | Compact form done with the same public API: Rust (one macro row per setter), Lean (two macros), Julia (one table), MATLAB (one schema data file for 557), Mojo. | Go and C++: the audit found nothing to shrink without changing the public API (already one line per item). Python, Go and MATLAB have an API-changing compact form (dynamic classes, generic options, one class): Andrew's decision 6. If he says yes, one lane per language. |
| Generated conformance tests per language | One shared case file (`src/capi/tests/conformance.cases`) read by Go, Julia, R, MATLAB, Lean, Mojo, Python; C++ and Rust in lane thin2-g1 (finished, merging); C in lane thin2-core (running). | After the merge: confirm no per-language generated case file or emitter is left in any template (`rg conformance_generated`), and delete the C headers `conformance.h` / `function_conformance.h`. |
| Behaviour that differs by language (found by the inventory) | exog fixed in the core. | KMeans label base, the "none" position form, R / MATLAB int-or-float, MATLAB not lending arrays, flat row reads in Julia / R: Andrew's decisions 1-5 in section 7. |

**Sixth item (Andrew, 2026-12-10): the hand-written C smoke block.** `src/capi/tests/` holds about 42,400 lines of
hand-written C: `capi_smoke.c` (2,349), `function_smoke.c` (1,022) and 87 `smoke_*.h` files of 500 to 1,000 lines each
(one per family or lane: `smoke_p3surv.h`, `smoke_p3nncnn.h`, `smoke_fam2f.h`, ...). It is the largest single
hand-written block in the adapters and tests. It likely overlaps the shared conformance cases
(`src/capi/tests/conformance.cases`, which the C runner now reads) and the core verify lanes; how much has not been
measured. Owed, as one lane after the third adapter pass merges (it edits only `src/capi/tests/**` and the case
generator, so it conflicts with nothing else then):
1. Inventory: every check in every `smoke_*.h`, one row each: what it calls, what it asserts, and whether the same
   call and assertion already exist as a conformance case or a verify lane (name it) or not.
2. Delete every check that a conformance case or verify lane already makes (list each deletion with its twin).
3. Move every remaining check that is plain "construct, call, compare" into the shared case file as DATA (extending
   the case format where a form is missing), so all nine languages run it, not only C.
4. Keep in hand-written C only what is about the C interface itself and cannot be a case: NULL rules, the two-call
   sizing protocol, buffer-too-small refusals, lent-array lifetime, thread rules, error text retrieval.
5. Report lines before and after, and the checks that could not move with the reason for each.
Nothing is deleted on the guess that it is covered: a check goes only when its twin is named.
Andrew's words for this item: "The 34k lines of C smoke tests should be checked against the conformance cases and
folded into the shared case file where they repeat." (The 87 `smoke_*.h` headers are the bulk of the block; the two
runners and the case loaders make up the rest of the 42,400.)

**Seventh item (Andrew, 2026-12-10): wasteful generated output.** His words: "Wasteful output in places. Rust's
estimators.rs is 54k lines for the same estimators that Python's generated file covers in 18k, because every parameter
gets its own builder method with its full doc block." And the fix: "Keep typed wrappers, but emit the parameter data
(names, types, defaults, docs) as a compact table that one generic setter reads. Rust, Go and C++ should drop to about
a third of their size. A tool can still give typed hints. The trade-off is that some languages lose a compile-time
check per parameter, so do it per language: probably keep typed setters in Rust and C++, and use the table in Go."
State on 2026-12-10 (after the second adapter wave; line counts of the generated estimator files on the integration
branch, `wc -l`, comments and blank lines included): Rust `estimators.rs` 98,022 (27,724 of them `///` doc lines), Go
`estimators_generated.go` 91,105, C++ `estimators.hpp` 48,829, Python `_generated_estimators.py` 67,968. (The 54k and
18k quoted above were an earlier count of code lines; the order holds for Rust and Go, and Python's file is not small
either: it is in scope for the doc-once form too, with no API change.) Rust's setters became one macro row each in the first wave, but each row still carries its full doc
block, which is where the lines are. Owed, one lane per language after the third adapter pass merges (each edits only
its own template and generated files):
- GO: the table form. One generated table of parameters (name, type, default, doc) per estimator and one generic
  setter that reads it; the typed constructor and methods stay. This changes how a Go user sets a parameter (it was
  listed as decision 6; Andrew's direction above settles it for Go: use the table). The lane writes the before /
  after API in its result, keeps a typed-hints path (generated doc or a small `go generate`-able helper), and the
  conformance runner proves every parameter still reaches the core.
- RUST and C++: keep the typed setter per parameter (the compile-time check stays), and stop repeating the doc
  block per setter: the parameter docs are emitted once (the estimator's doc table; in Rust `#[doc = include_str!]`
  or one doc per parameter table row read by the macro; in C++ one table plus a one-line setter with a short
  reference), so the files drop toward a third of their size with the same public API. If a typed setter still
  costs more than a line or two, say why.
- Every language: report generated lines before -> after, what a user of that language sees differently (nothing,
  for Rust and C++), and compile time for a user where it can be stated.
- PYTHON and MATLAB keep their current form unless Andrew says otherwise (their API-changing compact forms remain
  part of decision 6).

**Eighth item (2026-12-10): the Mojo API's generated wrappers, compact form.** Not done in the fourth adapter pass. The
compact form puts what every generated estimator struct repeats (save, load, digest, get_params, set_params, free, the
common fit / predict shells) into ONE trait whose methods have bodies ("trait default methods": a trait normally only
lists the methods a struct must write itself; a default method is one the trait writes once and every struct that
adopts the trait gets without repeating it). Estimate from the template: about 57,200 -> 49,500 generated lines. Why
it waits: no trait in this repository has a method with a body, the toolchain's standard library is not available here
as source to check against, and lanes do not compile; code in a form the compiler may refuse would break every
generated Mojo estimator at once. Owed, in the compile round: (1) a ten-line trial (one trait with a default method,
two structs adopting it, one of them overriding it) compiled on the box with the pinned toolchain; (2) if it compiles
and runs, the template change in one lane (`tools/ops/adapter_templates/mojo_template.py` only), same public names and
signatures; (3) if it does not, record the ask for Modular and keep the generated form (AGENTS.md "Wait for Mojo and
Modular").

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
- The copyright line `SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors`: in every hand-written Mojo file
  under src/ since 2026-12-16. Generated files and their templates carry the license line and "GENERATED" only.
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
