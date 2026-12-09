# Ops tools (copies; git is the source of truth)
lq and compile_slot.sh were lost when ~/mojolearn-evidence top-level files were wiped (2026-10-05 ~23:46) and restored from the T9 backup.
Live copies: ~/mojolearn-evidence/lq/lq and ~/mojolearn-ops/. compile_slot.sh now lives at tools/compile_slot.sh (2026-10-28); tools/ops/compile_slot.sh and ~/mojolearn-evidence/compile_slot.sh forward to it. Never keep the only copy of a script in a logs or evidence folder.

`lq` is retired for releases (plan POST_0863_RELEASE_TOOLING (git history) item 4): the release runs the core
verify's columns (`tools/release_core_columns.py`'s column job, admitted by `tools/ops/core_verify_admit.py`); the
old NVIDIA/AMD gate job that replaced `lq` is deleted (lane verify-in-core round 3, 2026-12-08). Measurement inputs
are staged by `tools/ops/box_stage.py`. The `lq` copy here is historical. Nothing after publication uses a box: the one post-publication check (`published`) is a CPU job
on a GitHub runner (`.github/workflows/published-check.yml`; Andrew 2026-11-27).

## Incremental development builds

Internal engineering path: `tools/development_build.py` builds independent
logical binding owners from `bindings/development_groups.json`: 33 configured
`identical` units (including optional byte-LM) and 46 host units. Each native type
keeps one owner; classical, model selection, manifold and Sequential
orchestration have independent runtime entries. Target/platform
selection can omit an optional unit.
Release scripts keep `bindings/merged_groups.json` and its compact merged files.
The development layout's native compilation, public runtime behavior and
Apple/NVIDIA/AMD identity still require qualification. Controller tests do not
establish numerical equivalence or a compile-time speedup.

The compact release host group includes all four runtime builders as logical
modules, so release imports use the same native entries. Classical, model-selection, manifold and
Sequential implementation edits invalidate their own development units; shared array/admission/error
helpers still invalidate every owner that imports them. Cold development builds
duplicate common code across units, so their time, peak memory and total binary
size must be measured separately from the compact release build.

The classical owner registers `TreesResident` once and contains its allocation,
use and destruction. Import setup aliases its original native entries and type
onto the legacy tokenizer module; no Python operation router is installed.
Tokenizers built before this ownership split are refused before the second type
owner loads. Use a complete matching host layout and a fresh process. If the new
owner is absent, legacy operation names retain native missing-owner refusals;
the small stateless attribute-descriptor helper remains available for metadata
and optimizer import setup. Adding a missing binary requires a fresh process.

Run from an isolated development worktree. Install its pinned default Pixi
environment first. Planning performs no compilation or activation:

```sh
python3 tools/development_build.py plan --sets host --json /path/to/host-plan.json
python3 tools/development_build.py plan --sets identical,host --json /path/to/plan.json
```

Linux GPU planning/builds additionally need one explicit target, for example
`MOJOLEARN_GPU_ARCHS=sm_89` or `MOJOLEARN_GPU_ARCHS=gfx942`. The host plan removes
that GPU target and selects the CPU column. Apple uses the existing compiler
flag classes; it needs no target override. There is no development `fast` lane.

Compiler workers are ONE per group on every platform and vendor (AGENTS.md
"Compiles", 2026-12-06: a build at the compiler's default thread count came out
with wrong constants); the cores are used by compiling that many groups at once.
`MOJOLEARN_COMPILE_JOBS` overrides the thread count (`auto`: the scheduler splits
the free cores among the groups it starts, the policy before 2026-12-06);
`MOJOLEARN_AMD_COMPILE_JOBS` overrides the AMD identical groups alone. The
effective count is part of each cache key. `--jobs` instead caps concurrent
library compilations; its CPU reservation uses the largest compiler worker
count among the selected pending groups.

The orchestrator builds on the Mac through the existing semaphore:

```sh
bash ~/mojolearn-evidence/compile_slot.sh \
  python3 tools/development_build.py build --sets identical,host \
  --evidence ~/mojolearn-evidence/development-builds/my-run
```

Repeat that command after editing; unchanged groups reuse their retained
binaries. Since key schema v2 (2026-11-26) the key holds no worktree or cache
path. The one
path that reaches a binding is the toolchain's library directory, which `mojo
build` writes as its RUNPATH, so that resolved path is in the key: a worktree
reuses another's binaries when both use the same toolchain location (a shared
cache with `--cache`, a pixi environment outside the tree), and rebuilds when
its toolchain lives elsewhere (a worktree's own `.pixi`). Keys also
include transitive sources, generators, actual compiler/stdlib package bytes,
locked dependencies, flags and target. The release layout's key still holds the
worktree path. An unresolved import records
`tree-fallback`, widening invalidation rather than guessing it is unrelated.
`--cache` defaults to `~/.cache/mojolearn-development` and must be outside the
source tree. Full logs, plan and per-group receipts remain under `--evidence`.

`--group trees` or `--group host:runtime_model_selection` limits which missing groups compile.
If another required group is stale or absent, the selected artifacts are kept
in cache but activation returns **3** and preserves the existing loader indexes.
Omit `--group` to build all missing groups. Successful activation stages
immutable files under each set's `.development/<key>/` directory and replaces
its complete loader index atomically. Start a fresh Python process afterward;
already loaded native modules are not hot-reloaded. Remove or relocate explicit
per-binding `.so` overrides first: the controller refuses them because they
would shadow the development index. Use one build controller for the worktree;
do not run a release build there concurrently.

`--jobs N --memory-per-job-gib G` allows parallel groups once `G` is a measured
peak for this source and target. The pool respects available memory and CPU
allocation, including Linux cgroups. `MOJOLEARN_COMPILE_JOBS` controls workers
inside each compiler and defaults to one. Keep the existing Mac semaphore.

To return this worktree to release layout, rebuild the selected complete sets
using the original builder (and the same Linux target when applicable):

```sh
MOJOLEARN_NUMERIC_MODE=identical MOJOLEARN_PACKAGE_BYTE_LM=1 \
  bash ~/mojolearn-evidence/compile_slot.sh sh bindings/merged_build.sh gpu
MOJOLEARN_NUMERIC_MODE=identical MOJOLEARN_PACKAGE_BYTE_LM=1 \
  bash ~/mojolearn-evidence/compile_slot.sh \
  env -u MOJOLEARN_GPU_ARCHS MOJOLEARN_TARGET_COLUMN=cpu sh bindings/merged_build.sh host
```

The complete rebuild replaces all development member mappings. Do not merely
point the index at an old release binary: its sources may have changed. Hidden
development artifacts can remain for reuse; existing release package-data globs
do not include them, and release layout checks refuse a development index.
Final releases still go through the existing release builder and qualification
gates. Plan/build exit **0** means controller success, **1** means failure, and
**3** means an incomplete selected build with no activation; it is not a release
qualification result.

## Native-check programs are reused when their inputs did not change (2026-11-26)

`tools/ops/native_testsuite.sh build` keys each group program and single check by every source file it imports, its
generated driver, the flags, the toolchain bytes and the build environment (`tools/ops/native_testsuite_cache.py`; no
path and no commit in the key). With `NC_TS_CACHE=<dir>` a program whose key is in the directory is copied instead of
compiled, and a successful compile is stored. The CPU box job keeps the directory at `$CPU_CHECKS_HOME/ts-cache` and
the L40S job at `${PC_CACHE_ROOT:-/root/pc-cache}/ts-cache`; `NC_TS_CACHE=` (empty) compiles everything. A build
whose flags or environment name a fault (SABOTAGE, FAULT_INJECT) never reads or fills it. Every check still runs; the
build's last line counts the reused units. Over main's last 45 commits 98 percent (CPU column) and 99 percent (GPU
column) of the 14 group programs had unchanged inputs from one commit to the next.

Between boxes the programs are shared through R2, with the binding cache's machinery in its `ts` namespace
(`tscache/v1/<column>/linux/<key>.tar.gz`). `tools/nvidia_central.sh` submit (and so `tools/cpu_central.sh check`)
mints a URL map with this Mac's credentials for `cpu_box_checks_job.sh` and `native_checks_gpu_job.sh` and stages it
beside the job as a 0600 file (`NC_TS_URLS`); the credentials never reach a box. On a local miss the box fetches the
archive and places it only when its manifest's key and fields are the ones the box computed; a program it compiles is
uploaded into the job's inbox and recorded in the results (`ts-uploads/`). `tools/box_persist.py fetch` promotes
those uploads when it extracts the final results (`bincache.py promote --namespace ts`, which re-derives each key and
refuses a fault build); `sh tools/bincache_leg.sh promote --namespace ts <dir>` does it by hand. `NC_TS_R2=0` at
submit turns the R2 level off for that job.

The build's last line is the cache in one line: `testsuite cache: column=gpu units=U keyed=K hits=H local=L r2=R
misses=M compiles=C uploads=P`; the GPU job prints it. THE PROOF THAT A SECOND BOX HITS (two jobs on the L40S, the
orchestrator's; `NC_TS_FRESH=1` gives each job an empty box level of its own, so a hit can only come through R2):

    tools/nvidia_central.sh submit <lane> --results box-out/tsproof-a --env NC_TS_FRESH=1 tools/ops/native_checks_gpu_job.sh
    # A: compiles=U uploads=U. When it ends, fetch it: the fetch promotes A's uploads to their content addresses.
    python3 tools/box_persist.py fetch --tag <A's tag> --extract
    tools/nvidia_central.sh submit <lane> --results box-out/tsproof-b --env NC_TS_FRESH=1 tools/ops/native_checks_gpu_job.sh
    # B (its submit mints a map that lists A's programs) must print: hits=U local=0 r2=U misses=0 compiles=0 uploads=0

## Scripts adopted from ~/mojolearn-evidence (2026-10-28)

Scripts that current rules, tools or docs still reference were copied into the repo so they are versioned.
The originals stay in place; edit the repo copy first.

| Repo path | Origin | Purpose |
|---|---|---|
| `tools/compile_slot.sh` | `~/mojolearn-evidence/compile_slot.sh` | Mac compile semaphore: 4 machine-wide slots (mkdir locks under `~/mojolearn-evidence/compile-slots`), `nice -n 19`; refuses dedicated Apple `fast` builds unless `MOJOLEARN_INTEG_BUILD=1`. The origin path is now a shim that execs the main checkout's copy (falling back to `~/mojolearn-evidence/compile_slot.legacy-20261028.sh` until this lands on main). `tools/ops/compile_slot.sh` forwards to it. |
| `tools/ops/archive_all_boxes.sh` | `~/mojolearn-evidence/archive_all_boxes.sh` | Archives every live rented box (from `devpods/*/state.env` and `do-amd-steward/state.env`) through `tools/box_archive.sh`, then prunes R2-confirmed local copies to 3 per box. Named in `tools/box_archive.sh`. Its launchd job is not installed at present. |
| `tools/ops/lq` | `~/mojolearn-ops/lq` (refreshed 2026-10-28 from the 2026-10-24 live copy) | Box job queue CLI named in AGENTS.md. `~/mojolearn-ops/lq` stays the live copy. |
| `tools/apple_fast_ops/apple_watch.sh`, `tools/apple_fast_ops/m2_bq.sh` | `~/mojolearn-evidence/` | Already versioned, byte-identical; nothing copied. |

### Not adopted (one-off)

Not named by CLAUDE.md, AGENTS.md, current tools or the current briefs, or superseded by a repo tool:

- `archive_box.sh`: hard-coded addresses of released boxes; superseded by `tools/box_archive.sh`.
- `box-watch.sh`, `m2compile.sh`: named only in Oct 3-4 state notes.
- One-off release chains, watchers, wave and build helpers: `algos-trees-push.sh`, `anc2-build.sh`, `anc2-record.sh`, `build-trees-io-all.sh`, `cloudmac-newmac-bootstrap.sh`, `cloudmac-release-2116.sh`, `err1.sh`, `errs.sh`, `gfs_syms.sh`, `hosts_readonly_check.sh`, `hotaisle_stock_watch.sh`, `lanes.sh`, `lean_worktree-identical-experiments.sh`, `lease_steward.sh`, `mac_release.sh`, `ni_at.sh`, `night_chain.sh`, `nmu-compile.sh`, `nomatrix_filter.sh`, `ols-admit-run.sh`, `pull.sh`, `r2ls.sh`, `ref-all-host.sh`, `release-0837-chain.sh`, `release-0837-chain10.sh`, `release-0837-chain2.sh`, `release-0837-chain3.sh`, `release-0837-chain4.sh`, `release-0837-chain5.sh`, `release-0837-chain6.sh`, `release-0837-chain7.sh`, `release-0837-chain8.sh`, `release-0837-chain9.sh`, `release-three-2116.sh`, `release-ultra-0900.sh`, `release-ultra-when-idle.sh`, `release_0839.sh`, `release_nv_when_idle.sh`, `repo_audit.sh`, `rerun_failed_20261010.sh`, `sm_fix_test.sh`, `sm_pin_experiment.sh`, `stage_softmax_mcd.sh`, `stop_compiles.sh`, `symhist_builds.sh`, `symiter_builds.sh`, `thin-neural-count.sh`, `watch_release_0839.sh`, `wave-v2-identity-summary.sh`, `wave-v2-stage-harness.sh`, `wave-v2-timing.sh`, `wave-v2-wait-all.sh`, `wave-v2-wait-identity.sh`, `wave-v2-xv.sh`, `wip_snapshot_loop.sh`, `wt-reclaim.sh`, `wt_idle_pixi_scan.sh`.
