# Ops tools (copies; git is the source of truth)
lq and compile_slot.sh were lost when ~/mojolearn-evidence top-level files were wiped (2026-10-05 ~23:46) and restored from the T9 backup.
lq runs from the checkout only: `tools/ops/lq` is the one copy, and every tool in the repository calls that path
(C13 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md). Copies outside the repository (`~/mojolearn-evidence/lq/lq`,
`~/mojolearn-ops/lq`) are not kept in step and are not read by any tool here. compile_slot.sh lives at
tools/compile_slot.sh (2026-10-28); `~/mojolearn-evidence/compile_slot.sh` forwards to it. Never keep the only copy of a
script in a logs or evidence folder.

`lq` is retired for releases (plan POST_0863_RELEASE_TOOLING (git history) item 4): the release runs the core
verify's columns (`tools/release_core_columns.py`'s column job, admitted by `tools/ops/core_verify_admit.py`); the
old NVIDIA/AMD gate job that replaced `lq` is deleted (lane verify-in-core round 3, 2026-12-08). Measurement inputs
are staged by `tools/ops/box_stage.py`. The `lq` copy here is historical. Nothing after publication uses a box: the one post-publication check (`published`) is a CPU job
on a GitHub runner (`.github/workflows/published-check.yml`; Andrew 2026-11-27).

## Incremental development builds

GONE (old-python-core r3, 2026-12-08): the incremental development builds
(`tools/development_build.py`, `bindings/development_groups.json`,
`bindings/merged_groups.json`, `bindings/merged_build.sh`) built the old Python
package's bindings and went with them; their instructions, which were here, are
recoverable at 59f6732427 (removed in old-python-core r4 C1 so nobody runs them).
The product is one C library built by `tools/ops/capi_build.sh` (`--target`,
`--mode`, `--define`, `--out-dir`; through `tools/compile_slot.sh` on the Mac).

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
| `tools/compile_slot.sh` | `~/mojolearn-evidence/compile_slot.sh` | Mac compile semaphore: 4 machine-wide slots (mkdir locks under `~/mojolearn-evidence/compile-slots`), `nice -n 19`; refuses dedicated Apple `fast` builds unless `MOJOLEARN_INTEG_BUILD=1`. The origin path is now a shim that execs the main checkout's copy (falling back to `~/mojolearn-evidence/compile_slot.legacy-20261028.sh` until this lands on main). |
| `tools/ops/archive_all_boxes.sh` | `~/mojolearn-evidence/archive_all_boxes.sh` | Archives every live rented box (from `devpods/*/state.env` and `do-amd-steward/state.env`) through `tools/box_archive.sh`, then prunes R2-confirmed local copies to 3 per box. Named in `tools/box_archive.sh`. Its launchd job is not installed at present. |
| `tools/ops/lq` | `~/mojolearn-ops/lq` (refreshed 2026-10-28 from the 2026-10-24 live copy) | Box job queue CLI named in AGENTS.md. This repo copy is the one copy; run it from the checkout. |
| `tools/apple_fast_ops/apple_watch.sh`, `tools/apple_fast_ops/m2_bq.sh` | `~/mojolearn-evidence/` | Already versioned, byte-identical; nothing copied. |

### Not adopted (one-off)

Not named by CLAUDE.md, AGENTS.md, current tools or the current briefs, or superseded by a repo tool:

- `archive_box.sh`: hard-coded addresses of released boxes; superseded by `tools/box_archive.sh`.
- `box-watch.sh`, `m2compile.sh`: named only in Oct 3-4 state notes.
- One-off release chains, watchers, wave and build helpers: `algos-trees-push.sh`, `anc2-build.sh`, `anc2-record.sh`, `build-trees-io-all.sh`, `cloudmac-newmac-bootstrap.sh`, `cloudmac-release-2116.sh`, `err1.sh`, `errs.sh`, `gfs_syms.sh`, `hosts_readonly_check.sh`, `hotaisle_stock_watch.sh`, `lanes.sh`, `lean_worktree-identical-experiments.sh`, `lease_steward.sh`, `mac_release.sh`, `ni_at.sh`, `night_chain.sh`, `nmu-compile.sh`, `nomatrix_filter.sh`, `ols-admit-run.sh`, `pull.sh`, `r2ls.sh`, `ref-all-host.sh`, `release-0837-chain.sh`, `release-0837-chain10.sh`, `release-0837-chain2.sh`, `release-0837-chain3.sh`, `release-0837-chain4.sh`, `release-0837-chain5.sh`, `release-0837-chain6.sh`, `release-0837-chain7.sh`, `release-0837-chain8.sh`, `release-0837-chain9.sh`, `release-three-2116.sh`, `release-ultra-0900.sh`, `release-ultra-when-idle.sh`, `release_0839.sh`, `release_nv_when_idle.sh`, `repo_audit.sh`, `rerun_failed_20261010.sh`, `sm_fix_test.sh`, `sm_pin_experiment.sh`, `stage_softmax_mcd.sh`, `stop_compiles.sh`, `symhist_builds.sh`, `symiter_builds.sh`, `thin-neural-count.sh`, `watch_release_0839.sh`, `wave-v2-identity-summary.sh`, `wave-v2-stage-harness.sh`, `wave-v2-timing.sh`, `wave-v2-wait-all.sh`, `wave-v2-wait-identity.sh`, `wave-v2-xv.sh`, `wip_snapshot_loop.sh`, `wt-reclaim.sh`, `wt_idle_pixi_scan.sh`.

## Finding the kernel on which Apple's Metal tools fail

`python3 tools/ops/metal_isolate.py --unit <unit> --out-dir <directory outside the checkout>` compiles one library unit
for Metal with the product's own command, for diagnosis only: it records every command Apple's `metal` runs, keeps each
kernel's AIR file, names the failing kernel and writes `replay.sh`, its link alone. Exit code 3: no kernel was compiled,
so the run proves nothing. `--list` prints the unit's parts; `--parts a,b` and `--without a,b` compile some of them;
`--cells 0-69,72` compiles those kernels of `src/interpolate/run.mojo`; `--sdk-minimum` compiles the kernels for the installed SDK's macOS;
`--unit prep --prep-op "SK_DIST + ST_MORE + CONT_SKEWNORM"` compiles one stage kernel of unit prep by its op word, and
`--prep-unit-fn "module:function[values]"` a kernel of one prep unit function alone. One compile, through
`tools/compile_slot.sh` and its memory watcher (`tools/ops/compile_memory_guard.sh`): when the watcher ends the compile, the
result line says `grew=1`, the kernel file that was in the linker's hands is kept and named with the functions only it
holds, and `replay.sh` links it alone, again inside the slot. Never run a kept command outside the slot. No library key
holds the tool, and nothing it writes ships.
