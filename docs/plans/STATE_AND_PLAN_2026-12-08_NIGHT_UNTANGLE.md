# Handoff, 2026-12-08 night: everything behind the C interface; the untangle; what is left

READ FIRST. The long running record (every UPDATE of today) is
`~/mojolearn-evidence/HANDOFF_2026-12-08_BEFORE_FIRST_COMPILE.md`; briefs and lane RESULT files are in
`~/mojolearn-evidence/briefs-20261208/`. Andrew's last word (23:xx): START NO NEW LANES; let the lanes in flight
finish; the only thing to start is a local run if warranted; write this plan; commit and push everything.

## Where the code is

- Integration branch `lane/everything` (worktree `~/mojolearn-wt/everything`), pushed. main is still f68e5650ce
  (Dec 4): nothing is on main until everything is right (Andrew, Dec 7-8).
- Push with `MOJOLEARN_WIDE_REBUILD_OK=1 git push -q origin HEAD:lane/everything`. Never `--no-verify`.
- At the head: every generator and header check rc=0 (gen_member_schema, gen_function_schema, gen_import_formats,
  gen_verify_table, gen_adapters + --check, check_capi_header, check_hand_numbers, check_extern_signatures), C syntax
  of the smokes rc=0, Lean tests build. Tool tests: 907 pass, 31 fail, 6 do not load (all assigned, below).
- `bindings/` (the old Python package and every Python door) is DELETED (2,931 files; last commit holding it
  216b2387dc). The last capability comparison before deletion (tools/ops/python_adapter_parity.py at e79fa05732^):
  938 public names, 938 served by the generated adapter with nothing lacking. That is a comparison by READING the
  sources (parameters, methods, attributes, defaults); it is not a run. The run that proves it is the core verify
  plus the adapter tests on the box (not yet done at this head).
- The core verify table: 3,322 lanes, 2,685 references OWED (recorded by the first run on the box).

## Merged today (all in lane/everything)

forms-c (table form in eight adapters, caller-owned device arrays for Torch / MAX), verify-in-core rounds 1-2 (one
timed core verify; the old Python verify deleted), old-python-tools / -core / -release (all rounds through core r3),
native-fix and native-fix2 (three kernels corrected: multitaper TFR weights, centred SCM and Xdawn covariances: bits
change; four oracle fixtures regenerated), rt3 and rt4 round 1 (crash fixes, 52 of 56 refused verify lanes, search
best_estimator_, float16 digest word), host-par (whowhen's threading: confirmed on the box), MAX matmul / conv default
on in fast, split-build rounds 1-2 (front + 12 units, loader core/split_unit.mojo, `capi_build.sh --split`).

## Lanes IN FLIGHT (let them finish; start none)

Resume a stopped lane with SendMessage to its id; each keeps its RESULT file current in briefs-20261208/.
- split-build round 3, THE UNTANGLE (a9f7c53a49db2db8b; worktree split-build; sub-lane worktrees split-coremove,
  split-layering, split-seams-a, split-seams-b, split-stack-linalg, split-stack-nbr, split-stack-nn,
  split-stack-prep, split-verify). Andrew: "untangle untangle untangle ... risking the compile is FINE". Target:
  shared code imports no family code (211 seams); the ~450 family modules leave core/; the verifier's lanes run in
  each family's unit (front keeps table, runner, record); a layering check in the light checks; the single-unit
  build is deleted only after the split build's smoke and verify digests are equal.
- verify-in-core round 3 (a94fc07b41a0b817e): the 43 old checks without a core form, 2 unserved functions, the
  release tests (stage_libs, fast_smoke, bindings/pyproject readers), test_tree_commit, measurement rows for four new
  names, coverage_sabotage.tsv arms moved or deleted by the deletion, device-array refusal lane and fault arm.
- old-python-core round 4 (a5f6bfa6508c0df72): tools/ops/native_testsuite_cache.py still imports the deleted
  development_build (25 test failures; the box's native checks NEED this tool), leftovers, one last reference sweep.
- rt4 round 2 (aa0f60d2fc7e0e3fb): tree arrays into the forest-family digests (a verify lane must be able to fail on
  the trees; bits change), SCVI reconstruction_loss negative (kernel or replay: not found yet), two lm_corpus lanes
  with a placeholder hash, float16 + Adam at default eps refused in the core.
When each reports: merge into lane/everything, run the local check set (below), fix what the generators refuse,
push. Lanes cannot run generators, so expect refusals after each merge.

## The box (RunPod CPU pod cpc1, eqmhnrkfe1r32j, `ssh -p 25062 root@213.173.105.86`, 32 vCPU, 238 GiB)

- Dead-man: extended to 720 min at about 21:35 Dec 8 (`bash tools/runpod_guard.sh check|extend ...` from
  ~/mojolearn-wt/pass3). It deletes the pod when it runs out: copy results off first.
- Built and copied to ~/mojolearn-evidence/libs/: 3347bc5613 host + sm_89 + gfx942 (all rc=0), and earlier heads.
- Running at 2afcec3334 when this was written: host build (/root/wt2, results /root/mojolearn/box-out/ev-2afcec3334/)
  with the traced smoke behind it (/root/smoke-2afcec3334.sh -> box-out/smoke-2afcec3334/); split build of all 12
  units (/root/wt4, box-out/split3/: peaks.tsv, logs); fan-out check (/root/wt3; it runs on ONE worker because the
  orchestrator passed --reserve-gib 200: slow, harmless; next time --reserve-gib is what to LEAVE free).
  /root/memguard.sh pauses (SIGSTOP, never kills) split compiles above 205 GiB.
- MEASURED so far: single library peaks about 93 GiB and takes about 100 min on one thread. Split units (host):
  cluster 2.7 GiB, series 2.6, decomposition 6.6, kernel 12.0, language 14.5, tools 14.9, neural 16.4 (all rc=0);
  classical >= 14.3; front / meta / trees not yet measured. The lane's module-count estimate (27 MiB a module) was
  3x to 12x too high.
- First core verify run (953 lanes, library 3347bc5613): smoke 543 of 548 parts clean, 0 crashes; 59 lanes differ
  from stale references (expected), 56 refused (rt4), evidence ~/mojolearn-evidence/smoke-3347bc5613/.
- Native checks at 7ac34d9032 (cpc1-0003): 705 checks, 21 failed in nine programs (native-fix2 fixed all by
  reading; fixtures regenerated): NEEDS A RERUN at the head:
  `cd ~/mojolearn-wt/pass3 && MOJOLEARN_ORCHESTRATOR=1 bash tools/cpu_central.sh check <sha> native`
  (only after old-python-core round 4 repairs native_testsuite_cache.py).

## Next steps, in order

1. Read the box: host build + smoke of 2afcec3334, split3 peaks and errors. Copy libraries and logs off the box.
2. Merge the four lanes as they report; regenerate; local checks; push.
3. Box, at the merged head: fan-out check first (all errors at once), host / sm_89 / gfx942 builds (stagger:
   about 93 GiB each), traced smoke, native checks, then the core verify recording the 2,685 owed references
   (tools/ops/core_verify_column.sh), adapter tests in ten languages (`tools/ops/xlang_identity.py run --device
   cpu`), `pixi run check-host-parallel`, the fault arms (tools/ops/core_fault_runner.py).
4. Split build: measure every unit at the untangled head; smoke and verify digests split vs single must be equal;
   then delete the single-unit build.
5. APPLE (Metal) library: on the LAPTOP only, one unit at a time through tools/compile_slot.sh, only units that
   measured small on the box (`capi_build.sh --target metal --mode identical --split --split-args "--workers 1
   --slot ..."`). ANDREW: NO M3 ULTRA, NO OTHER APPLE MACHINE, do not ask again.
6. GPU session (L40S, Andrew's word needed to rent): smoke of the sm_89 library, verify, fault arms, the MAX
   fast-mode end-to-end measurement, MAX conv runtime check.
7. `src/` restructure as ONE lane alone, after a green build (Andrew asked; agreed "soon").
8. Release path: tools/release_capi.py wheel, ONE identity check per vendor, merge to main when everything is right.

## Open with Andrew

- The 1,023 inline TOMBSTONE markers that lived in deleted bindings/ files were copied word for word into
  experiments/tombstones/bindings_markers.py (the rule says markers are never deleted): his call if that is enough.
- With no GPU library installed, the adapter quietly loads the CPU library (documented): recommend a refusal in
  words unless the user asks for CPU.
- Old evidence folders that may go (NOT deleted): release/0.9.0 14 G, release/0.8.66 4.7 G, v0855-paper 3.4 G,
  kernel-attribution / nlme-fable-1 / imaging-e2e 8 G. Caches are never touched. 124 GB free.
- whowhen: the threading fix is confirmed on the box (four fits in a row 10.9 s -> 4.1 s); the stall inside another
  Mojo pool was not reproduced; numbers to relay through Andrew.

## Standing constraints (see AGENTS.md of lane/everything for the rules themselves)

No lane compiles, runs tools or touches the laptop (git, rg, Read, Edit, Write only); only the orchestrator
compiles, on the box; laptop: one job at a time, tests at 4 workers; no Apple machine; cancel no box job; stop no
lane without Andrew's word; send nothing upstream; keep caches; measurement only on Andrew's word.

## Local check set (orchestrator, in ~/mojolearn-wt/everything, through `bash -c`)

`C=$(git log -1 --format=%h); pixi run python3 tools/ops/check_hand_numbers.py --record-slots $C`; then
gen_member_schema.py, gen_function_schema.py, gen_import_formats.py, gen_verify_table.py, gen_adapters.py (then
--check), check_capi_header.py, check_hand_numbers.py, check_extern_signatures.py, capi_split.py check; C syntax:
`cc -std=c11 -O1 -fsyntax-only -w -I capi -I capi/tests capi/tests/function_smoke.c capi/tests/capi_smoke.c`;
`(cd lean && lake build tests)`; tool tests:
`~/mojolearn-wt/pass3/.pixi/envs/test/bin/python -m pytest tools/tests tools/test_measure_lists.py
tools/test_measurement_coverage.py tools/test_bench_board_algos.py -q -n 4`.
Oracle fixtures: `~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_<family>.py --write` (biomed:
oracle-venv-np1, which now holds wfdb 6.1.0 beside NumPy 1.23).

## Addendum, 23:55: the push fence, and what is not on GitHub

- The orchestrator reinstalled the push hook (the installed one was stale), which turned the fault-patch fence back
  on: it refused every push because patches still targeted deleted `bindings/` doors. Fixed on lane/everything
  f16d778ab1: seven patches recut, 14 moved arms' rows re-pointed, 31 door-only arms retired with dated lines and
  listed as owed a recut against the core in docs/plans/FAULT_ARMS_OWED_2026-12-08.md (owner: verify-in-core).
  The fence passes: 2,323 of 2,323 patches apply.
- Pushed: lane/everything (this file), docs/handoff-update-20261111 (the stray AGENTS.md edits of the main
  checkout), lane/b2-run, lane/split-build (by the lane, f9e5fc46b5 or later).
- NOT pushed when this was written (committed locally; each lane was told to merge lane/everything, then push):
  lane/old-python-core (worktree old-python-core), lane/rt4, lane/verify-in-core, lane/split-coremove,
  lane/split-stack-nn; and lane/old-toolchains (an old finished lane: four Rust template files committed as found,
  44b-era tree, refused by the fence; not reviewed, not merged).
- Uncommitted edits exist only in worktrees of lanes still running (their work in progress).
- The handoff folder docs/handoffs/ and files named HANDOFF_* are ignored by .gitignore: this file is the tracked copy.

## Addendum 2, 22:30 EST Dec 8: ALL FOUR LANES FINISHED AND MERGED; lane/everything ae9bb18f63

(The clock labels above this line ran ahead: "23:xx" and "23:55" were about 21:45 and 22:00 EST.)
- No lane is running. Merged since the first addendum: split-build round 3 (THE UNTANGLE), old-python-core round 4,
  rt4 round 2, verify-in-core round 3. Every lane branch is pushed; nothing is waiting in a lane worktree.
- THE UNTANGLE as merged: the front's closure 219 modules (was 1,016); core/ 870 -> 396 modules (558 moved to their
  families with git mv); per-unit verify tables (3,454 lanes in 19 unit tables, 2,817 references OWED); the layering
  check tools/ops/check_layering.py is in the light checks and is RED: 1,522 violations (a=38 shared -> family,
  b=1,465 family -> another family's non-leaf, d=13, leaf=1, map=5). The untangle is NOT finished: left are the 30
  family modules the front still reaches (each needs a seam), the b violations (OpsSession / NnBlock split into
  leaves; nnrt 919, meta 898, nnsession 833 modules are the largest unit closures), and what the three later lanes
  added under core/ after the move (core/archive_member_module.mojo, the activity-record run in the front).
  Lane RESULT: ~/mojolearn-evidence/briefs-20261208/split-build-RESULT.md (proposed AGENTS.md Layering section
  inside: NOT yet added to AGENTS.md).
- What the orchestrator did by hand in these merges (each a place to look first if the box build fails): rt4's and
  verify-in-core's edits to core/core_verify.mojo carried to core/verify_run.mojo, core/split_verify.mojo and the
  front; rt4's session edits to autograd/session_store.mojo (+ an import of ProgramExport there); the module model
  file branches placed in core/archive_member_entry.mojo before the family dispatch; `_outcomes_recorded` rewritten
  to ask the lane's unit; 648 + 293 schema references and 7 imports re-pointed to moved modules;
  gen_member_schema.py reads save / load branches from */archive_unit_*.mojo (without it the manifest silently lost
  model_file for about 95 estimators); stores bumped: SplitUnits V2, SessionMemberStore V3, LmCausalStore V4.
  The index base step now exists twice (core/index_base.mojo, used; core/member_state_table.mojo
  `member_state_add_index_base` from old-python-core r4, unused with its test): delete the unused one.
- Local checks at ae9bb18f63: all generators rc=0, adapters --check clean, header / hand numbers / extern
  signatures rc=0, split map holds, C syntax rc=0, Lean builds, push fence passes (0 failing patches). Tool tests:
  925 pass, 25 fail: 14 x `bincache` has no `_merged_bindings` (old-python-core r4 removed the old build modes;
  the tests go with them or are converted), 2 tests read core/ paths that moved (scorecard_fn_entry, scaler_member),
  1 measurement row owed for mojolearn.model_selection.scorer_call, 1 layering map entry
  (core/transport_abi.mojo listed as a leaf of x_prep), a few equality diffs: none assigned (no lanes).
- NOTHING OF THE UNTANGLE OR OF TODAY'S LATER FIXES HAS BEEN COMPILED. The box is still building the older head
  2afcec3334 (host build at 82 min, 0 errors so far; split build: tools 14.9 GiB, neural 16.4, language 14.5,
  stats 14.1, kernel 12.0, decomposition 6.6, trees 2.0, all rc=0; front, classical, cluster, series, meta still
  running). FIRST STEP NEXT SESSION: fan-out check of ae9bb18f63 on the box (correct flag: `--reserve-gib` is the
  memory to LEAVE free, e.g. 40), fix what it shows, then host build + traced smoke + native checks + split build.
- Verify-in-core left owed (its RESULT): 42 old checks without a core lane, the 31 retired fault arms
  (docs/plans/FAULT_ARMS_OWED_2026-12-08.md; old-python-core's recuts of 22 of them are at a89937d7f9: start
  there), the dead old-wheel build chain (release_reuse.py, release_host_build.py, release_ptx_assembly.py,
  release_linux_build.sh), the fast smoke over the C library. Old-python-core left: AGENTS.md lines naming deleted
  files (223, 265, 853, 862-863, 988, 1027, 1031), docs/TOMBSTONES.md indexing 23 inline markers in files deleted
  whole, ~/mojolearn-ops/box_job.sh line 72 (RACE arms through tools/ops/capi_arms.sh: exact lines in
  old-python-core-work/r4/B.md), three uncovered invariant rows.
- Decisions for Andrew added by the lanes: whether every release build adds the Mamba poison library build (a
  second full compile); a rule for GPU-only verify lanes (they never get a CPU reference, so they hold that column);
  SequenceDeviceTensor is the Session tensor in the C library (no separate class): confirm.

## Addendum 3: `cite` (Andrew, 2026-12-08 late)

The citation text is built in the core (core/citation_text.mojo; words generated from capi/citation.json into
core/citation_words.mojo by `gen_adapters.py --lang citation`): the paper's BibTeX entry, then a software entry with
the library's own version and where to find that release's Version DOI. Two ways out of the core: the C entry
`mojolearn_core_citation(buf, cap, &length)` (added under the unreleased ABI 15; C smoke part w1c tests it) and the
runtime function `cite` (op 18 of mojolearn.runtime.v1), which the generator gives every adapter (`mojolearn.cite()`
in Python, and the nine other languages). Python's command line: `python -m mojolearn --cite`, a `--help` line for
it, and a footer after a green `verify` ("To cite this run: ..."); README has the one-liner under the citation block.
NOT COMPILED: first compiled by the next box build (compile risk: `String.replace` in citation_text.mojo, modelled on
core/function_call.mojo `_fill`).
