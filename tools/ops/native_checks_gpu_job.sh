#!/bin/bash
# GPU native checks on the rented L40S pod: the device column's TestSuite check files built as group programs
# (tools/ops/native_testsuite.sh build, lane ts-build 2026-11-22; the registry and its one run_gpu program are gone),
# then each check file matching NC_FILTER (default every check) as its own process, with a per-check timeout. The CPU
# column runs on the CPU box (tools/ops/cpu_box_checks_job.sh); both write the same results/<check>.txt through tools/ops/native_checks_report.py result, read by its summary and report.
#
# Launch (results persist to R2 from the pod through tools/box_persist_run.sh):
#   tools/nvidia_central.sh submit measure --note native-checks-gpu tools/ops/native_checks_gpu_job.sh
#   [--env NC_FILTER=spectral_%]   (`%` reads as `*`: submit --env refuses `*`; comma list of globs over names)
#   [--env NC_TIMEOUT=900] [--env NC_JOBS=K] [--env NC_EXPECT_COMMIT=<sha>]  (refuse a tree synced from another commit)
#   [--env NC_CARRY=0]  (carry nothing: every planned check runs)   [--env NC_KEYS_ONLY=1]  (the keys, then stop)
# Read:  tools/box_persist.py fetch --tag <tag>; python3 tools/ops/native_checks_report.py report <dir>
# Evidence:  tools/nvidia_central.sh evidence <id>  (docs/tests/latest/verdicts-<column>.tsv, only all green)
# AMD (the steward's droplet) and Apple (the laptop, orchestrator only) run the same script:
#   NC_TREE=<the tree> [NC_LIB_TARGET=gfx942] [NC_TABLE_HOME=<dir>] MOJOLEARN_RESULTS_DIR=<dir> bash tools/ops/native_checks_gpu_job.sh
#
# THE FAST COLUMN (2026-12-16; tools/ops/check_tiers.py THE FAST CHECKS, tools/ops/verdict_table.py THE FAST COLUMNS):
# NC_MODE=fast runs this whole job for the column <target>_fast: the cover of the code only a `fast` build compiles
# (check_tiers.py fast: tiers/fast-run.txt; NC_FAST_ALL=1: every check that reaches such code and can run), built as a
# fast library is built, beside the target's fast library (MOJOLEARN_LIB_DIR, or built here as the identical one is).
# The GPU gate of a release runs it over the candidate's own library with programs the CPU box compiled
# (tools/ops/capi_gpu_gate_job.sh CAPI_FAST_CHECKS):
#   NC_PROGRAMS=<dir>     a directory of built programs (its ts/ and tsg/): nothing is compiled here, the programs are
#                         placed beside this machine's library (native_testsuite.sh place)
#   NC_FAST_LIST=<file>   the cover those programs were built for, in place of one computed here
# Each check asserts its own values; nothing is compared with another vendor. On a Mac it builds for Metal.
# THE PRE-FREEZE GPU PASS (lane w503, 2026-12-18; tools/ops/fast_pass.sh, orchestrator only) runs exactly this part with
# the programs a CPU check job compiled for a commit (its fast-checks/fast-checks-<target>.tar.gz, staged on this box)
# beside that job's library directory (fast-checks/fast-lib-<target>.tar.gz: the CPU box's bytes of the target's fast
# library and the CPU library, staged as MOJOLEARN_LIB_DIR with NC_LINK_BUILD_LIB=0 and NC_TS_LIB_COMMIT, as the gate
# stages the wheel's; nothing is assembled or built here, audit w503a). Same runner limits (THE DEVICE'S SHARE OF
# K) and rerun-alone rule, same REPORT.txt; no identical verify, no smoke, no linked languages; no verify column and no
# admit row is written. Its rows land in the fast column's table on this machine and, through `tools/nvidia_central.sh
# evidence` (fast_pass.sh read), in the Mac's copy and docs/tests/latest/verdicts-<target>_fast.tsv: the release gate's
# fast part (tools/ops/capi_gpu_gate_job.sh) then CARRIES every row whose key is unchanged (the check's program inputs,
# the fast and CPU libraries' build keys, the GPU model and driver: verdict_table.py keys) instead of running it again,
# and its SUMMARY says "reused: N" (native_checks_report.py summary: the results written `reused:` by the plan).
#
# THE EVIDENCE TABLE OF THE DEVICE COLUMN (lane w100-gpu-evidence, 2026-12-14; tools/ops/verdict_table.py THE DEVICE
# COLUMNS; Andrew: a GPU run must not redo checks whose inputs did not change). The column is the library target
# (native_testsuite.sh lib gpu: sm_89 on the L40S, gfx942 with NC_LIB_TARGET=gfx942, metal on macOS). Before any build
# the job keys every planned check (`verdict_table.py keys --column`: the check's program inputs, the device and CPU
# libraries' build keys, the GPU model) and PLANS from the column's table: a check that PASSED at its key on the same
# GPU model is CARRIED (its stored result written, marked `reused:`), the rest really runs. The plan is printed first
# (EVIDENCE PLAN: rows really run, carried, the estimated wall time). Only the rows to run are built
# (native_testsuite.sh build IN_FILTER_FILE), so the libraries are built only when a row to run needs them, and when no
# row is stale the job ends without building anything. After the runs, `update` records exactly the rows that ran (a
# filtered job: only its rows; a carried row is never marked run). The table lives on the machine
# ($NC_TABLE_HOME/<column>/table, default $HOME/gpu-checks/tables) and starts each job from the merge of the
# committed repository copy (docs/tests/latest/verdicts-<column>.tsv) and of the Mac's copy tools/nvidia_central.sh
# submit stages with the job (NC_TABLE_SEED); its copy goes into the results (verdict-table/: keys.tsv, the plan,
# table/), which tools/box_persist_run.sh takes to R2. NC_KEYS_ONLY=1 stops after the keys (THE SEED: the keys
# `verdict_table.py import` takes a finished job's results with). A row's key holds the GPU model AND the driver
# (`nvidia-smi` / `rocm-smi` / macOS version): a probe that names neither keys nothing (every check runs, no update).
# THE SEED'S TREE (audit w100a-gpu-evidence): a commit older than this tooling has no NC_KEYS_ONLY (its own job would
# build and run every check: a full paid run), so the tree is that commit with this tooling's evidence files checked
# out over it (tools/ops/verdict_table.py SEED_OVERLAY), e.g. for the seed job nvc1c-0001 at fe8703e00d:
#   git worktree add ~/mojolearn-wt/seed-keys fe8703e00d && cd ~/mojolearn-wt/seed-keys \
#     && git checkout <this tooling's commit> -- tools/ops/verdict_table.py tools/ops/check_tiers.py tools/ops/native_checks_gpu_job.sh \
#        tools/ops/gpu_probe.sh
#   tools/dev_pod.sh sync ... (that worktree, dirty), then submit with --env NC_KEYS_ONLY=1 --env BOX_EXPECT_DIRTY_SYNC=1
#   --env NC_EXPECT_COMMIT=fe8703e00d, on a pod whose driver is the run's (595.112.07)
# The job records the tree as synced (verdict-table/tree-blobs.tsv) before anything writes; `import` refuses keys whose
# tree differs from that commit in any other file, or whose compiler line, GPU model or driver is not the run's.
#
# Parallel plan (AGENTS.md hard rules on parallelism): the build is G group compiles at once (G = min(cgroup cores,
# memory / one group's peak), native_testsuite.sh build), timed with its peak RSS as the row build-gpu. The checks are
# independent processes, run K at once with xargs -P; each check splits its own host work across the cores, and the
# device parts share the one GPU. K = min(cgroup cores, memory available x 0.8 / the largest check's peak RSS
# (NC_CHECK_PEAK_MB, default 2048: the largest of 269 checks was 1.64 GB on 2026-11-18), device memory x 0.8 / one
# check's device memory, NVIDIA's limit on processes at once), unless NC_JOBS (THE DEVICE'S SHARE OF K, below: on
# AMD each check gets the product's 1 GiB memory manager bound; a device out-of-memory while others ran is rerun alone). Each check
# runs under /usr/bin/time -v; SUMMARY.md states the peak RSS of the largest check, the memory available, the K memory
# alone would allow, and the busy cores of total of the build and of the checks (cgroup CPU time, else /proc/stat).
#
# THE LINKED CHECKS (lane parity-link, 2026-12-11; tools/ops/native_testsuite.sh header): the check files that import
# mojo_api are built after the group programs, each against the GPU column's C library and compiling no core:
# MOJOLEARN_LIB_DIR (default the tree's build/capi) and MOJOLEARN_LIB_NAME (default
# mojolearn_core_<NC_LIB_TARGET, default sm_89: the L40S>_identical), MOJOLEARN_RUNTIME_LIB_DIR (default the pixi
# env's lib); NC_LINK_BUILD_LIB (default 1 since lane w71-devcrash; =0 turns it off) builds that library, before the checks run, when it
# is missing (else each linked check is a red row naming it, and every core program falls back to whole-core). They
# compile side by side up to the cores and memory and run in the same xargs as every check. The library is built after
# the check programs' compiles, its units side by side across the pod's cores (tools/ops/capi_split.py build: workers
# from the allocation, each unit admitted by memory; MOJOLEARN_COMPILE_JOBS=1 is each unit's `-j`, not a unit count).
# THE UNIT FRONT FOR CHECKS (lane w44-unit-checks, 2026-12-13; tools/ops/native_testsuite.sh unit_form): the core checks
# compile against the check tree, one program per library unit, and a program that reaches the split runtime runs
# beside that same library's units, so it is needed by those checks too (built by the same NC_LINK_BUILD_LIB=1); the
# readers of the resident upload counters stay whole-core (the units are built without that define).
#
# Exit status: 0 when every check passed, 1 when any failed or timed out (rc 124) or the build failed, 2 on a setup
# failure.
set -u

PY=python3
python3 -c 'import sys' 2>/dev/null || PY="pixi run python3"

if [ "${1:-}" = "--one" ]; then
    # One check (run by xargs): its TestSuite binary, rc, seconds and the first error lines into results/<check>.txt
    # (tools/ops/native_testsuite.sh run, which also localises a crash to the test).
    name=$2; RES=$3; BIN_DIR=${4:?--one needs the build directory}
    IN_TIMEOUT="${NC_TIMEOUT:-900}" bash tools/ops/native_testsuite.sh run gpu "$BIN_DIR" "$RES" "$name"
    echo "[$(date +%H:%M:%S)] $name done"
    exit 0
fi

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
RES=${MOJOLEARN_RESULTS_DIR:?native_checks_gpu_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
mkdir -p "$RES" && RES="$(cd "$RES" && pwd)"
mkdir -p "$RES/results" "$RES/logs" "$RES/time"
# THE TREE IS THIS SCRIPT'S OWN (lane w507, 2026-12-19: the 0.9.1 device job defaulted to /root/mojolearn-measure and
# ran another lane's tree): NC_TREE names another one only on purpose
TREE=${NC_TREE:-$(cd "$(dirname "$SELF")/../.." && pwd)}
cd "$TREE" || { echo "no tree $TREE"; exit 2; }
# fixture cases are tracked as one archive each (tools/fixture_packs.py): recreate their directories
[ -f tools/fixture_packs.py ] && python3 tools/fixture_packs.py unpack > /dev/null
export PATH="/root/.pixi/bin:$PATH"
say() { echo "[$(date +%H:%M:%S) native-checks-gpu] $*"; }
# THE DEVICE COLUMN BUILDS ITS LIBRARY WHEN IT IS MISSING (lane w71-devcrash, 2026-12-14): NC_LINK_BUILD_LIB defaults to
# 1. Without the sm_89 library, tools/ops/native_testsuite.sh build falls back to NC_TS_FORM=core (every program
# whole-core), and a check that makes or fits a state by name (core/member_state_ops.mojo `member_state_new_named` ->
# core/member_route_resolve.mojo `member_route`, the all-families resolver) then compiles the WHOLE product, every
# family's device code, into one sm_89 image: job nvc1-0001 (d6931102a8) ran so, and lock_device_root0_check,
# parity_b_device_check and w25_pipeline crashed the compiler there (rc 139 after ~1,500 s; with an unlimited stack it
# grew past 22 GB), the only device-column checks that reach the resolver by name. In the unit front they compile
# against the front's resolver and seams, as the CPU column (cpc1-0011, green) compiles them. NC_LINK_BUILD_LIB=0
# keeps the old fallback.
export NC_LINK_BUILD_LIB=${NC_LINK_BUILD_LIB:-1}
[ -x /usr/local/cuda/bin/ptxas ] && export MODULAR_NVPTX_COMPILER_PATH=${MODULAR_NVPTX_COMPILER_PATH:-/usr/local/cuda/bin/ptxas}
if [ ! -x /usr/bin/time ]; then
    (apt-get install -y -q time > "$RES/apt-time.log" 2>&1) || say "/usr/bin/time unavailable: peak RSS not recorded"
fi

# The commit under test. tools/dev_pod.sh sync leaves the tree's git HEAD at the worktree's merge base with main and
# applies the worktree's diff on top, so `git rev-parse HEAD` names main, not the code that is built (nvc1-0004,
# 2026-11-22, printed main's 49f2b12e24). The synced commit is in .git/devpod_synced (commit=, worktree_dirty=,
# patch_sha256=); a tree without that record (a plain checkout) is its HEAD. NC_EXPECT_COMMIT, when given, must be it.
. "$(dirname "$SELF")/tree_commit.sh"
SYNC_REC="$(git rev-parse --absolute-git-dir 2>/dev/null)/devpod_synced"
SOURCE=$(tree_commit .)
if [ -f "$SYNC_REC" ] && [ "$SOURCE" != "$(git rev-parse HEAD 2>/dev/null)" ]; then
    SOURCE_NOTE="synced commit (box HEAD $(git rev-parse --short=10 HEAD 2>/dev/null) is its merge base; worktree_dirty=$(sed -n 's/^worktree_dirty=//p' "$SYNC_REC"), patch sha256 $(sed -n 's/^patch_sha256=//p' "$SYNC_REC" | cut -c1-16))"
else
    SOURCE=${SOURCE:-unknown}
    SOURCE_NOTE="tree HEAD (no current sync record)"
fi
# a dirty sync, or an older dev_pod.sh full sync that recorded nothing, is named, and refused unless the job states
# it expects one (BOX_EXPECT_DIRTY_SYNC=1; rel-fix-1, review of 3423ae229e..8f0d9a9642 item 4)
sync_line=$(sync_state_ok .); sync_rc=$?
[ -n "$sync_line" ] && say "$sync_line"
[ "$sync_rc" = 0 ] || exit 2
if [ -n "${NC_EXPECT_COMMIT:-}" ] && [ "${SOURCE#"$NC_EXPECT_COMMIT"}" = "$SOURCE" ]; then
    say "the tree holds $SOURCE, not NC_EXPECT_COMMIT=$NC_EXPECT_COMMIT: sync the commit to test first"; exit 2
fi
say "source $SOURCE in $TREE: $SOURCE_NOTE"
echo "$SOURCE" > "$RES/source-commit.txt"
if [ "${NC_KEYS_ONLY:-0}" = 1 ]; then
    # THE SEED (header; audit w100a-gpu-evidence): the tree as synced, before any generator writes, as git blob ids
    # (verdict_table.py blobs: verdict-table/tree-blobs.tsv), so `verdict_table.py import` can prove the keys are of
    # that commit's files, only the evidence tooling (verdict_table.py SEED_OVERLAY) checked out over it
    mkdir -p "$RES/verdict-table"
    $PY tools/ops/verdict_table.py blobs --out "$RES/verdict-table/tree-blobs.tsv" > "$RES/logs/tree-blobs.log" 2>&1 \
        || say "the tree's record failed (logs/tree-blobs.log): \`verdict_table.py import\` will refuse these keys"
fi
pixi install > "$RES/pixi-install.log" 2>&1 || { say "pixi install failed: $RES/pixi-install.log"; tail -n 20 "$RES/pixi-install.log"; exit 2; }
pixi run mojo --version > "$RES/compiler-version.log" 2>&1

FILTER=${NC_FILTER:-*}
only=()
if [ "${NC_MODE:-identical}" = fast ]; then   # THE FAST COLUMN (header)
    mkdir -p "$RES/tiers"
    if [ -n "${NC_FAST_LIST:-}" ]; then
        cp "$NC_FAST_LIST" "$RES/tiers/fast-run.txt" || { say "no list of fast checks at $NC_FAST_LIST"; exit 2; }
    else
        $PY tools/ops/check_tiers.py fast --out "$RES/tiers" $([ "${NC_FAST_ALL:-0}" = 1 ] && echo --all) \
            > "$RES/logs/fast-select.log" 2>&1 \
            || { say "the fast checks could not be selected: $(tail -n 1 "$RES/logs/fast-select.log")"; exit 2; }
        say "$(grep -m 1 '^FAST CHECKS: ' "$RES/logs/fast-select.log")"
    fi
    only=(--filter-file "$RES/tiers/fast-run.txt")
fi
$PY tools/ops/native_checks_report.py list --column gpu --filter "$FILTER" ${only[@]+"${only[@]}"} > "$RES/planned.txt" \
    || { say "check listing failed"; exit 2; }
n=$(grep -c . "$RES/planned.txt")
[ "$n" -gt 0 ] || { say "no check matches $FILTER"; exit 2; }
# the checks no runner plans (marked `apple` only): named here and as NOT RUN ON THIS COLUMN rows in SUMMARY.md
other=$($PY tools/ops/native_checks_report.py elsewhere --column gpu); [ -z "$other" ] || say "$other"

# The gitignored generated modules the checks import (archive Unicode table, tokenizer table), as the binding
# builds write them (bindings/merged_build.sh).
$PY tools/generated_sources.py prepare --repo "$PWD" < /dev/null > "$RES/logs/generated-sources.log" 2>&1 \
    || { say "generated sources failed (logs/generated-sources.log)"; exit 2; }
# the AnnData / MuData tables the planner embeds (gitignored; lane extras-into-core, audit 2026-12-09)
$PY tools/ops/embed_framework_tables.py < /dev/null >> "$RES/logs/generated-sources.log" 2>&1 \
    || { say "tools/ops/embed_framework_tables.py failed (logs/generated-sources.log)"; exit 2; }

# Busy cores of total, sampled every 15 s while the build and the tasks run (part of this job, not a watcher), and
# the allocation's cores and memory: tools/ops/box_cores_lib.sh (busy_sampler, busy_of, alloc_cores, alloc_mem_kb).
. "$(dirname "$SELF")/box_cores_lib.sh"

# ---- THE EVIDENCE TABLE OF THE DEVICE COLUMN (header): the keys, the plan; RUN_LIST is what this job builds and runs ----
# the column (the library target), the library the front programs and linked checks open (its directory and front)
read -r COLUMN LIBDIR LIBFRONT < <(bash tools/ops/native_testsuite.sh lib gpu)
[ -n "${COLUMN:-}" ] || { say "no device column (tools/ops/native_testsuite.sh lib gpu)"; exit 2; }
# A GIVEN LIBRARY IS THERE BEFORE ANYTHING IS KEYED OR BUILT (lane w507, 2026-12-19: the 0.9.1 device job's linked
# checks found no library in the tree's build/capi and each became a red row): a job that names the candidate's library
# (NC_TS_LIB_COMMIT) must name its directory, and a job that builds none (NC_LINK_BUILD_LIB=0) must find it there
if [ -n "${NC_TS_LIB_COMMIT:-}" ] && [ -z "${MOJOLEARN_LIB_DIR:-}" ]; then
    say "NC_TS_LIB_COMMIT=${NC_TS_LIB_COMMIT:0:12} names the candidate's library but MOJOLEARN_LIB_DIR names no directory (the tree's build/capi is not the candidate's)"
    exit 2
fi
if [ "$NC_LINK_BUILD_LIB" = 0 ] && [ ! -f "${LIBDIR:-}/${LIBFRONT:-}" ]; then
    say "no ${LIBFRONT:-library} in ${LIBDIR:-?} (MOJOLEARN_LIB_DIR) and NC_LINK_BUILD_LIB=0 builds none: every linked check would be red"
    exit 2
fi
# THE LIBRARIES ARE FETCHED, NEVER COMPILED, ON A RENTED NVIDIA POD (NC_LIB_FETCH_ONLY, default 1 there; 0 builds as
# before): the CPU box built them (tools/cpu_central.sh build <sha> --targets host,sm_89 --modes identical --no-pack) and R2
# carries them by key. Before the keys and the programs, so a missing unit costs seconds
case "${COLUMN}" in sm_*) fetch_only=${NC_LIB_FETCH_ONLY:-1} ;; *) fetch_only=${NC_LIB_FETCH_ONLY:-0} ;; esac
if [ "$NC_LINK_BUILD_LIB" = 1 ] && [ "$fetch_only" = 1 ] && [ ! -f "$LIBDIR/$LIBFRONT" ]; then
    for t in "$COLUMN" host; do
        m=identical; [ "$t" = host ] || m=${NC_MODE:-identical}
        MOJOLEARN_UNIT_STORE_FETCH_ONLY=1 $PY tools/ops/unit_store.py build --target "$t" --mode "$m" --out-dir "$LIBDIR" \
            > "$RES/logs/fetch-library-$t.log" 2>&1 \
            || { say "the $t $m library is not whole in the unit store: $(grep -a '^unit_store: .*REFUSING' "$RES/logs/fetch-library-$t.log" | tail -n 1 | cut -c1-400) (logs/fetch-library-$t.log)"; exit 2; }
        say "$(grep -a "^unit_store: $t $m: libraries" "$RES/logs/fetch-library-$t.log" | tail -n 1 | cut -c1-240)"
    done
fi
[ "${NC_MODE:-identical}" != fast ] || COLUMN=${COLUMN}_fast
# (tools/ops/gpu_probe.sh, the one probe: tools/release_changed.py asks it for a verify column too)
probe=$(bash tools/ops/gpu_probe.sh); probe=${probe:-unknown|unknown}; GPU_MODEL=${probe%%|*}; GPU_DRIVER=${probe#*|}
say "device column $COLUMN: $GPU_MODEL, driver $GPU_DRIVER (the GPU model is in every row's key)"
# THE FORM OF THE CHECK PROGRAMS, DECIDED ONCE, BEFORE THE KEYS (as tools/ops/cpu_box_checks_job.sh: the keys and the
# build both read NC_TS_FORM): the unit front when the column's library is there or this job builds it
# (NC_LINK_BUILD_LIB=1, the default), else whole-core, the build's own fallback
if [ -z "${NC_TS_FORM:-}" ]; then
    if [ "$NC_LINK_BUILD_LIB" = 1 ] || [ -f "${LIBDIR:-}/${LIBFRONT:-}" ]; then NC_TS_FORM=front; else NC_TS_FORM=core; fi
fi
case "$NC_TS_FORM" in front|core) ;; *) say "NC_TS_FORM=$NC_TS_FORM is neither front nor core"; exit 2 ;; esac
export NC_TS_FORM
TABLE_HOME=${NC_TABLE_HOME:-$HOME/gpu-checks/tables}
TABLE=$TABLE_HOME/$COLUMN/table; TLOCK=$TABLE_HOME/$COLUMN/table.lock
EV=$RES/verdict-table; RUN_LIST="$RES/planned.txt"; KEYED=0; TAG=$(basename "$RES")
mkdir -p "$EV" "$TABLE_HOME/$COLUMN"
if [ "${NC_MODE:-identical}" = fast ]; then
    # (a list of its own name, so the build below filters by it also when there is no plan: the planned checks are
    # some of the column's, and an unfiltered build makes every check of the column)
    RUN_LIST="$RES/tiers/fast-planned.txt"; cp "$RES/planned.txt" "$RUN_LIST"
fi
cores=$(alloc_cores)
# one job at a time writes the machine's table: flock on fd 9 (util-linux; macOS has none: the laptop runs one job at a
# time, so there the lock is skipped, never a `flock: command not found` taken for the lock: audit w100a-gpu-evidence)
tlock() { if command -v flock > /dev/null 2>&1; then flock 9; fi; }
# the table starts from the committed repository copy and the Mac's copy staged with the job, row by row the later run
# (verdict_table.py merge; a copy of another column is refused)
# NC_FROM_REPO=0 (lane w506; the release gate's fast part, tools/ops/capi_gpu_gate_job.sh): the repository copy is not
# taken, so the only rows this job can carry are those of the seed staged with it
( tlock
  if [ "${NC_FROM_REPO:-1}" = 1 ]; then
      $PY tools/ops/verdict_table.py merge --table "$TABLE" --from-repo --column "$COLUMN"
  fi
  if [ -n "${NC_TABLE_SEED:-}" ] && [ -f "$NC_TABLE_SEED/verdicts.tsv" ]; then
      $PY tools/ops/verdict_table.py merge --table "$TABLE" --from "$NC_TABLE_SEED" --column "$COLUMN"
  fi
  # THE PRE-FREEZE GPU PASS's rows for the release gate's fast part (lane w503): tools/nvidia_central.sh submit stages
  # the Mac's copy of the fast column's table with a gate job (CAPI_FAST_CHECKS) as NC_FAST_TABLE_SEED, which this job
  # inherits from the gate (tools/ops/capi_gpu_gate_job.sh): a row the pass proved at the same key is carried, "reused"
  if [ "${NC_MODE:-identical}" = fast ] && [ -n "${NC_FAST_TABLE_SEED:-}" ] && [ -f "$NC_FAST_TABLE_SEED/verdicts.tsv" ]; then
      $PY tools/ops/verdict_table.py merge --table "$TABLE" --from "$NC_FAST_TABLE_SEED" --column "$COLUMN"
  fi ) 9> "$TLOCK" > "$RES/logs/evidence-seed.log" 2>&1
grep '^verdict_table merge' "$RES/logs/evidence-seed.log" | while IFS= read -r l; do say "$l"; done
# the sources a build writes exist before the keys stage the closure (as the CPU job: tools/ops/write_build_sources.sh)
if [ -f tools/ops/write_build_sources.sh ]; then
    bash tools/ops/write_build_sources.sh native_checks_gpu_job > "$RES/logs/build-sources.log" 2>&1 \
        || say "the build-written sources failed (logs/build-sources.log)"
fi
# the flags exactly as the build passes them; none (the column's flags could not be read) keys nothing: a key over no
# flags would match another run's that also read none, whatever flags its build then used (audit w100a-gpu-evidence)
ts_flags=$(bash tools/ops/native_testsuite.sh flags gpu 2> "$RES/logs/keys-flags.log") || ts_flags=""
[ -n "$ts_flags" ] || echo "verdict_table keys: no flags of the gpu column (logs/keys-flags.log): no key" > "$RES/logs/keys.log"
if [ -n "$ts_flags" ] && $PY tools/ops/verdict_table.py keys --sha "$SOURCE" --tier main --column "$COLUMN" \
        --gpu "$GPU_MODEL" --driver "$GPU_DRIVER" --filter "$FILTER" --names "$RES/planned.txt" --flags "$ts_flags" \
        --timeout "${NC_TIMEOUT:-900}" --out "$EV/keys.tsv" > "$RES/logs/keys.log" 2>&1; then
    KEYED=1
    say "$(grep -m 1 '^verdict_table keys' "$RES/logs/keys.log")"
else
    rm -f "$EV/keys.tsv"
    say "the evidence keys failed (logs/keys.log: $(tail -n 1 "$RES/logs/keys.log")): every planned check runs and the table is not updated"
fi
printf '%s\n' 'verdict-table/*' >> "$RES/persist-keep.txt"
if [ "${NC_KEYS_ONLY:-0}" = 1 ]; then
    # THE SEED (header): the keys of this tree's commit, for `verdict_table.py import` of a finished job of it
    {
        echo "# Device column keys ${SOURCE:0:10} ($COLUMN)"
        echo
        if [ "$KEYED" = 1 ]; then echo "keys: $(grep -vc '^#' "$EV/keys.tsv") rows in verdict-table/keys.tsv"
        else echo "keys: FAILED (logs/keys.log)"; fi
        echo "- host: $(hostname) $GPU_MODEL, $GPU_DRIVER"
        echo "- source: $SOURCE ($SOURCE_NOTE)"
        echo "- NC_KEYS_ONLY=1: the keys only, no build and no check run"
    } > "$RES/SUMMARY.md"
    cat "$RES/SUMMARY.md"
    [ "$KEYED" = 1 ]
    exit $?
fi
if [ "$KEYED" = 1 ]; then
    # a passed row of the same key on the same GPU model is carried, its stored result written marked `reused:`;
    # NC_CARRY=0 carries nothing (every planned check runs; the table is still updated with what ran)
    if ( tlock; $PY tools/ops/verdict_table.py plan --keys "$EV/keys.tsv" --table "$TABLE" --out "$EV" \
             --native "$RES/planned.txt" --adapters "" --cores "$cores" --results "$RES/results" \
             $([ "${NC_CARRY:-1}" = 0 ] && echo --all) ) 9> "$TLOCK" > "$RES/logs/evidence-plan.log" 2>&1; then
        RUN_LIST="$EV/run-native.txt"
    else
        say "the evidence plan failed (logs/evidence-plan.log): every planned check runs"
    fi
    grep '^EVIDENCE' "$RES/logs/evidence-plan.log" 2> /dev/null | while IFS= read -r l; do say "$l"; done
fi
nrun=$(grep -c . "$RUN_LIST")

# The build: the device column's TestSuite files as group programs. The binaries are built OUTSIDE the results dir
# (2026-11-21: the nvc-measure job persisted a 144 MB bin/run_gpu to R2 and the Mac; a job with only our own arms keeps
# no binaries, AGENTS.md "What a measurement keeps"): tools/box_persist_run.sh tars only $RES.
BIN_DIR=${NC_BIN_DIR:-$RES.work/bin}
mkdir -p "$BIN_DIR"
say "building the device column: $nrun checks to run of $n planned ($(( n - nrun )) carried at their key)"
bsampler=$(busy_sampler "$RES/busy_cores_build.txt")
bstart=$(date +%s)
# NC_TS_CACHE: a group program whose inputs did not change since an earlier job on this pod is copied, not compiled
# (tools/ops/native_testsuite_cache.py; outside the results dir, so nothing of it is persisted). NC_TS_CACHE= (empty)
# compiles everything.
export NC_TS_CACHE="${NC_TS_CACHE-${PC_CACHE_ROOT:-/root/pc-cache}/ts-cache}"
# NC_TS_FRESH=1 (rel-fix-1, the R2 proof): an empty directory of this job's own as the box level, removed at the end,
# so every hit of this job came through R2 (`testsuite cache: ... r2=N compiles=0`); the pod's directory is untouched.
if [ "${NC_TS_FRESH:-0}" = 1 ]; then
    NC_TS_CACHE=$(mktemp -d "${TMPDIR:-/root}/ts-fresh-XXXXXX"); export NC_TS_CACHE
    trap 'rm -rf "$NC_TS_CACHE"' EXIT
fi
# NC_TS_URLS (staged by tools/nvidia_central.sh central_submit): also reuse programs any box built, through R2; this
# job's own new programs are recorded in its results (ts-uploads/) for the Mac's promote.
export NC_TS_UPLOADS="$RES/ts-uploads"
# THE PROGRAMS (tools/ops/native_testsuite_groups.py GROUPS BY PRODUCT UNIT and PROGRAMS SIZED FOR WALL TIME, lane
# w30-groups, 2026-12-12): each library unit's selected checks split into programs of at most 5 minutes' estimated
# compile, at least as many programs as the pod's cores while there are that many checks, compiled side by side, each
# admitted by its measured peak (the pod's record of compiles beside NC_TS_CACHE); one program per unit left the box
# at one busy core. A pod of another size plans other programs, so its R2 programs hit only for equal member sets.
brc=0; brss=""
if [ "$nrun" -gt 0 ]; then
    say "device column: each library unit's checks in one program against the check tree (the unit front; NC_TS_FORM=core: programs sized for wall time, whole-core) on $(alloc_cores 2> /dev/null || echo '?') cores"
    # only the checks to run are planned and built (IN_FILTER_FILE: the evidence plan's run-native.txt), so the
    # libraries are built only when one of them needs them (native_testsuite.sh link_prepare)
    if [ -n "${NC_PROGRAMS:-}" ]; then   # (header) compiled on the CPU box: a check with no program there reads red
        BIN_DIR=$NC_PROGRAMS
        bash tools/ops/native_testsuite.sh place gpu "$BIN_DIR" > "$RES/logs/build-gpu.log" 2>&1
        brc=$?
        say "$(tail -n 1 "$RES/logs/build-gpu.log")"
    else
        IN_FILTER="$FILTER" IN_FILTER_FILE="$([ "$RUN_LIST" = "$RES/planned.txt" ] || echo "$RUN_LIST")" \
            bash tools/ops/native_testsuite.sh build gpu "$BIN_DIR" "$RES" > "$RES/logs/build-gpu.log" 2>&1
        brc=$?
    fi
    say "$(grep -m 1 '^testsuite: .* files built' "$RES/logs/build-gpu.log")"
    say "$(grep -m 1 '^testsuite link: .*linked checks built\|^testsuite link: no lib\|^testsuite link: no linked' "$RES/logs/build-gpu.log" || echo 'testsuite link: no line (see logs/build-gpu.log)')"
    say "$(grep -m 1 '^testsuite cache:' "$RES/logs/build-gpu.log" || echo 'testsuite cache: no reuse (no NC_TS_CACHE or no keys)')"
    # a miss names the nearest stored key and the first key field that differs (tools/ops/native_testsuite_cache.py nearest)
    grep -m 3 ' R2 miss report: ' "$RES/logs/build-gpu.log" | while IFS= read -r line; do say "$line"; done
    # the largest single compile's peak RSS (a group program's), from the build's /usr/bin/time records
    brss=$(cat "$RES"/logs/build-ts-*.log.time 2>/dev/null | awk -F': *' '/Maximum resident set size/ {if ($2>m) m=$2} END {if (m) print m}')
    $PY tools/ops/native_checks_report.py result build-gpu --log "$RES/logs/build-gpu.log" --rc "$brc" \
        --seconds "$(( $(date +%s) - bstart ))" ${brss:+--maxrss-kb "$brss"} --out-dir "$RES/results"
    say "build rc=$brc in $(( $(date +%s) - bstart ))s"
else
    say "every planned check is carried at its key (verdict-table/carried.txt): nothing is built, no library and no program"
fi
kill "$bsampler" 2>/dev/null

# Cores of the allocation (cgroup quota, affinity), not the host's visible CPUs.
cores=$(alloc_cores)
mem_kb=$(alloc_mem_kb)
# K = min(cores, MemAvailable x 0.8 / the largest check's peak RSS): every core of the allocation, unless memory
# measured per check says fewer (the build's RSS is not a check's and is not in this figure)
check_kb=$(( ${NC_CHECK_PEAK_MB:-2048} * 1024 ))
bymem=$(( mem_kb * 8 / 10 / check_kb ))

# ---- THE DEVICE'S SHARE OF K (lane w492, 2026-12-18) ----
# Every check of this job opens a device context on the ONE GPU of the machine, so host memory and cores alone do not
# bound K. Release gate 0.9.1 on AMD (70f9a2d20f23 gate-amd/final/fast-checks, notes.txt "K=20 ... K = min(cores,
# memory / 2048 MB)"): arima_state aborted with HSA_STATUS_ERROR_OUT_OF_RESOURCES and forest_fit_loop_gpu /
# gbdt_ordered_ctr_host_check got hipErrorOutOfMemory on 8-16 MB requests, on a 192 GB MI300X; arima_state passed
# alone. The cause: MAX's device memory manager reserves 90 % of the FREE device memory in every process unless
# MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE bounds it (docs/MODULAR_ASKS.md "DeviceContext memory manager reserves 90%
# of free VRAM per process on AMD"), and the check programs open their device context directly, never through the
# library's process_setup (src/core/process_setup.mojo), which sets that bound in every product process on AMD. So:
#  1. AMD: the check processes get the PRODUCT's bound, the same number (src/core/process_setup.mojo
#     AMD_MEMORY_MANAGER_BYTES, 1 GiB; adapters/select/mojolearn_select.c SEL_AMD_MEMORY_MANAGER_BYTES), set before
#     any check starts, unless the caller set it (the caller's value wins, as in the product). NVIDIA keeps MAX's
#     defaults, as the product does (process_setup.mojo: pool-only overrides refused small CUDA allocations there).
#  2. K is also at most the device's memory x 0.8 / one check's device memory (NC_CHECK_DEVICE_MB). THE MEASURE: the
#     largest device peak of the checks to run recorded by earlier jobs on this machine ($DEV_PEAK_FILE, written by
#     the sampler below: per check, the most device memory its process held, read every 2 s from
#     `nvidia-smi --query-compute-apps` or the AMD kernel driver's /sys/class/kfd/kfd/proc/<pid>/vram_*), when every
#     check to run has one; else 2048 MB: on AMD the measured 1521 MiB a linked program held under the 1 GiB bound
#     (gate-amd/final/install-linked/detail/bound-hip of the 0.9.1 gate), rounded up; on NVIDIA no per-check figure
#     existed before this job's sampler, and 14 checks at once ran on the 48 GB L40S with no device out-of-memory
#     (gate-nvidia/final/fast-checks), so the same 2048 MB stands until the machine's file holds the measure.
#  3. On NVIDIA, K is also at most the compute mode's limit on processes on the device at once (nvidia-smi
#     compute_mode: Exclusive_Process allows one process; Prohibited none, a setup failure). On AMD no such limit is
#     read (audit w492a, 2026-12-18): the earlier text read /sys/module/amdgpu/parameters/hws_max_conc_proc and took
#     its default -1 as 8 processes, but nothing in this tree or in a vendor note it cites gives that number, and
#     processes past that scheduler setting are time-sliced on the device, not refused; so AMD's K comes from device
#     memory (point 2) with host cores and memory, and the rerun alone (point 4) is the backstop. NC_DEVICE_PROCS, when
#     given, is the limit on either vendor.
#  4. A check that still fails with a device out-of-memory or out-of-resources while other checks ran is run again
#     ALONE after the parallel pass, before it is judged; its first attempt is kept (logs/<check>.parallel.log and
#     logs/<check>.parallel-result.txt) and notes.txt, SUMMARY.md and REPORT.txt name every such rerun and its outcome.
# Still parallel: the device bounds only lower K where the device says so; never serial by default.
dev_total_mb=""; dev_procs=""; dev_vendor=""
if command -v nvidia-smi > /dev/null 2>&1; then
    dev_vendor=nvidia
    IFS=, read -r dev_total_mb nv_mode < <(nvidia-smi --query-gpu=memory.total,compute_mode --format=csv,noheader,nounits \
        2> /dev/null | head -n 1)
    dev_total_mb=$(printf '%s' "${dev_total_mb:-}" | tr -dc 0-9)
    case "$(printf '%s' "${nv_mode:-}" | tr -d ' ')" in
        Exclusive_Process|E.Process) dev_procs=1 ;;
        Prohibited) say "the GPU's compute mode is Prohibited: no process may use it"; exit 2 ;;
    esac
elif ls /sys/class/drm/card*/device/mem_info_vram_total > /dev/null 2>&1; then
    dev_vendor=amd
    for f in /sys/class/drm/card*/device/mem_info_vram_total; do   # the first GPU: the device the checks open
        read -r v < "$f" 2> /dev/null || continue
        case "$v" in ''|*[!0-9]*|0) continue ;; esac
        dev_total_mb=$(( v / 1048576 )); break
    done
    # (no process limit on AMD: point 3)
    if [ -z "${MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE:-}" ]; then
        export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824   # = process_setup.mojo AMD_MEMORY_MANAGER_BYTES
    fi
    say "AMD: each check's device memory manager is bounded to $MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE bytes (the product's bound)"
fi
[ -n "${NC_DEVICE_PROCS:-}" ] && dev_procs=$NC_DEVICE_PROCS
DEV_PEAK_FILE=${NC_DEVICE_PEAK_FILE:-$TABLE_HOME/$COLUMN/device-peak-mb.tsv}
dev_check_mb=${NC_CHECK_DEVICE_MB:-}; dev_check_from="NC_CHECK_DEVICE_MB"
if [ -z "$dev_check_mb" ]; then
    dev_check_mb=2048; dev_check_from="the default 2048 MB (no device peak recorded on this machine for every check to run)"
    if [ -s "$DEV_PEAK_FILE" ]; then
        # "<check> <MiB>" per line; the largest over the checks to run, only when every one of them has a figure
        known=$(awk 'NR == FNR { p[$1] = $2; next } NF { n++; if ($1 in p) { k++; if (p[$1] > m) m = p[$1] } }
                     END { if (n && k == n) print m + 0 }' "$DEV_PEAK_FILE" "$RUN_LIST")
        if [ -n "$known" ]; then
            # a 2 s sample can miss a short peak: a quarter more, and never under 256 MB (the runtime's own share)
            dev_check_mb=$(( known * 5 / 4 )); [ "$dev_check_mb" -lt 256 ] && dev_check_mb=256
            dev_check_from="the largest measured device peak of the checks to run, ${known} MiB ($DEV_PEAK_FILE), plus a quarter"
        fi
    fi
fi
# (audit w492a: an override that is not a positive whole number is said and ignored, never a division by zero or a
# test on a word)
case "$dev_check_mb" in ''|*[!0-9]*|0) say "NC_CHECK_DEVICE_MB=$dev_check_mb is not a positive number of MB: 2048 used"
    dev_check_mb=2048; dev_check_from="the default 2048 MB (NC_CHECK_DEVICE_MB unusable)" ;; esac
case "$dev_procs" in ''|*[!0-9]*|0) [ -n "$dev_procs" ] && say "NC_DEVICE_PROCS=$dev_procs is not a positive number: no process limit"
    dev_procs="" ;; esac
bydev=$cores; [ -n "$dev_total_mb" ] && [ "$dev_total_mb" -gt 0 ] && bydev=$(( dev_total_mb * 8 / 10 / dev_check_mb ))
byprocs=${dev_procs:-$cores}
K=$(( bymem < cores ? bymem : cores ))
[ "$bydev" -lt "$K" ] && K=$bydev
[ "$byprocs" -lt "$K" ] && K=$byprocs
K=${NC_JOBS:-$K}
[ "$K" -lt 1 ] && K=1
say "$n checks, filter $FILTER, cores $cores, K=$K (memory alone allows $bymem at ${NC_CHECK_PEAK_MB:-2048} MB a check; device memory ${dev_total_mb:-unknown} MB allows $bydev at $dev_check_mb MB a check, from $dev_check_from; the device runs ${dev_procs:-any number of} processes at once), memory available $(( mem_kb / 1048576 )) GB, timeout ${NC_TIMEOUT:-900}s"
sampler=$(busy_sampler "$RES/busy_cores.txt")
# THE DEVICE MEMORY OF EACH CHECK (point 2 above): every 2 s, the device memory each running check process holds, the
# process named by the NC_CHECK_KEEP its runner exports (tools/ops/native_testsuite.sh run: logs/<check>.kept), into
# device_mem.txt ("<check> <MiB>" per reading). Part of this job, ended with it: not a watcher.
dev_sampler=""
if [ -n "$dev_vendor" ]; then
    # (audit w492a) the loop also ends when this job's shell is gone ($$ is the job's pid in the subshell): a job killed
    # from outside never leaves the sampler reading the device
    ( while kill -0 $$ 2> /dev/null && sleep 2; do
          if [ "$dev_vendor" = nvidia ]; then
              nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2> /dev/null | tr -d ' ' \
                  | awk -F, '{print $1, $2}'
          else
              for d in /sys/class/kfd/kfd/proc/*; do
                  [ -d "$d" ] || continue
                  b=0; for f in "$d"/vram_*; do [ -r "$f" ] && read -r v < "$f" && b=$(( b + ${v:-0} )); done
                  echo "${d##*/} $(( b / 1048576 ))"
              done
          fi | while read -r pid mib; do
              k=$(tr '\0' '\n' < "/proc/$pid/environ" 2> /dev/null | sed -n 's/^NC_CHECK_KEEP=//p' | head -n 1)
              [ -n "$k" ] && [ -n "$mib" ] && echo "$(basename "$k" .kept) $mib"
          done
      done ) >> "$RES/device_mem.txt" 2> /dev/null &
    dev_sampler=$!
fi


started=$(date +%s)
reruns=""
if [ "$nrun" -eq 0 ]; then
    say "no check to run: every planned check's result is its carried run's (marked reused)"
elif [ "$brc" -eq 0 ]; then
    xargs -a "$RUN_LIST" -P "$K" -I{} bash "$SELF" --one {} "$RES" "$BIN_DIR" > "$RES/progress.log" 2>&1
    # point 4 above: a device out-of-memory or out-of-resources while other checks ran is not judged on that run
    if [ "$K" -gt 1 ]; then
        dev_err='hipErrorOutOfMemory|HSA_STATUS_ERROR_OUT_OF_RESOURCES|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|hipErrorMemoryAllocation'
        # (audit w492a, 2026-12-18) only a failure whose CAUSE is the device's memory is rerun: the device error must be
        # in the result's first error lines or in the last 30 lines of the log (where an abort lands: arima_state's
        # HSA abort is only there), never anywhere in a long log where a passing test may print a refusal it expects;
        # a TIMEOUT (rc 124, tools/ops/native_checks_report.py TIMEOUT_RC) is never rerun, whatever its log says
        while read -r c; do
            [ -n "$c" ] && [ -f "$RES/results/$c.txt" ] || continue
            crc=$(sed -n 's/^rc: *//p' "$RES/results/$c.txt" | head -n 1)
            [ "$crc" = 0 ] || [ "$crc" = 124 ] && continue
            { grep -qE "$dev_err" "$RES/results/$c.txt" 2> /dev/null \
                || tail -n 30 "$RES/logs/$c.log" 2> /dev/null | grep -qE "$dev_err"; } || continue
            mv "$RES/results/$c.txt" "$RES/logs/$c.parallel-result.txt"
            mv "$RES/logs/$c.log" "$RES/logs/$c.parallel.log" 2> /dev/null
            # the first attempt's scratch files too: the rerun's runner empties logs/<check>.kept before it starts
            [ -e "$RES/logs/$c.kept" ] && rm -rf "$RES/logs/$c.parallel.kept" && mv "$RES/logs/$c.kept" "$RES/logs/$c.parallel.kept"
            say "$c: a device out-of-memory or out-of-resources while $K checks ran at once: run again alone"
            # serial by nature: alone on the device is the point of this run
            bash "$SELF" --one "$c" "$RES" "$BIN_DIR" < /dev/null >> "$RES/progress.log" 2>&1   # (stdin is the list)
            rrc=$(sed -n 's/^rc: *//p' "$RES/results/$c.txt" 2> /dev/null | head -n 1)
            reruns="$reruns $c=rc${rrc:-(no result: MISSING)}"
        done < "$RUN_LIST"
    fi
else
    say "build could not start: no check runs (every planned check reads MISSING); $RES/results/build-gpu.txt, full log $RES/logs/build-gpu.log"
fi
kill "$sampler" 2>/dev/null
# (audit w492a) ended and waited for, so no reading lands in device_mem.txt after it is read below
[ -n "$dev_sampler" ] && { kill "$dev_sampler" 2> /dev/null; wait "$dev_sampler" 2> /dev/null; }
wall=$(( $(date +%s) - started ))
# the device peak of each check: this job's file, and the machine's (the largest per check of every job: the measure
# point 2 reads next time)
dev_peak_line="device memory per check: not sampled (no nvidia-smi and no AMD kernel driver count)"
if [ -s "$RES/device_mem.txt" ]; then
    awk '{ if ($2 + 0 > p[$1]) p[$1] = $2 + 0 } END { for (c in p) print c, p[c] }' "$RES/device_mem.txt" | sort \
        > "$RES/device_peak_mb.tsv"
    big=$(sort -k2,2n "$RES/device_peak_mb.tsv" | tail -n 1)
    dev_peak_line="device memory per check (most held, read every 2 s; device_peak_mb.tsv): largest ${big#* } MiB (${big%% *}), $(grep -c . "$RES/device_peak_mb.tsv") checks read"
    mkdir -p "$(dirname "$DEV_PEAK_FILE")"
    cat "$RES/device_peak_mb.tsv" "$DEV_PEAK_FILE" 2> /dev/null \
        | awk '{ if (!($1 in p) || $2 + 0 > p[$1]) p[$1] = $2 + 0 } END { for (c in p) print c, p[c] }' | sort \
        > "$DEV_PEAK_FILE.new" && mv "$DEV_PEAK_FILE.new" "$DEV_PEAK_FILE"
elif [ -n "$dev_vendor" ]; then
    dev_peak_line="device memory per check: no reading (no check process held device memory at a 2 s reading)"
fi
rerun_line="rerun alone after a device out-of-memory or out-of-resources while $K ran: ${reruns:- none}"

# the checks only: results/build-gpu.txt holds the build's RSS, not a check's
checkfiles=(); for f in "$RES"/results/*.txt; do [ "$(basename "$f")" = build-gpu.txt ] || checkfiles+=("$f"); done
peak_kb=0
[ "${#checkfiles[@]}" -gt 0 ] && peak_kb=$(awk -F': *' '/^maxrss_kb/ {if ($2>m) m=$2} END {print m+0}' "${checkfiles[@]}")
busy=$(busy_of "$RES/busy_cores.txt")
bbusy=$(busy_of "$RES/busy_cores_build.txt")
say "BUSY build: $bbusy of $cores cores; checks: $busy of $cores cores"
{
    echo "host: $(hostname) $GPU_MODEL, $GPU_DRIVER"
    # the compiler's version line (the log's first line can be an allocator warning: job nvc1c-0001)
    echo "source: $SOURCE ($SOURCE_NOTE) compiler: $(grep -m 1 '^Mojo ' "$RES/compiler-version.log" || head -n 1 "$RES/compiler-version.log")"
    echo "filter: $FILTER; checks: $n; build rc $brc; wall: ${wall}s; timeout per check: ${NC_TIMEOUT:-900}s"
    echo "evidence: column $COLUMN; $nrun checks really run, $(( n - nrun )) carried at their key ($([ "$KEYED" = 1 ] && echo 'verdict-table/plan.txt' || echo 'no keys: logs/keys.log'))"
    echo "parallel: K=$K concurrent checks on $cores cores (K = min(cores, memory / ${NC_CHECK_PEAK_MB:-2048} MB, device memory ${dev_total_mb:-unknown} MB x 0.8 / $dev_check_mb MB, the device's ${dev_procs:-unlimited} processes at once) unless NC_JOBS); busy cores of $cores: checks $busy, build $bbusy"
    echo "device: one check's device memory $dev_check_mb MB from $dev_check_from"
    echo "$dev_peak_line"
    echo "$rerun_line"
    if [ -n "${brss:-}" ]; then echo "build: largest compile's peak RSS $(( brss / 1024 )) MB (a group program; not a check's)"
    else echo "build: peak RSS not recorded"; fi
    if [ "$peak_kb" -gt 0 ]; then
        echo "peak RSS of the largest check: $(( peak_kb / 1024 )) MB; memory available $(( mem_kb / 1024 )) MB;" \
             "K memory alone allows: $(( mem_kb * 8 / 10 / peak_kb ))"
    else
        echo "peak RSS: not recorded (/usr/bin/time missing)"
    fi
} > "$RES/notes.txt"
$PY tools/ops/native_checks_report.py summary "$RES/results" --planned "$RES/planned.txt" --notes "$RES/notes.txt" \
    --column gpu --out "$RES/SUMMARY.md"
rc=$?
# THE EVIDENCE TABLE's update: the rows this job really ran, nothing else (a carried or unrun check keeps its row); the
# job's copy (verdict-table/table/) goes to R2 with the results. Only an update that succeeded leaves a copy (audit
# w100a-gpu-evidence: a failed update left the table of before, whose passed rows `write` would have read as this job's;
# with no copy there is no verdict-table/table/ and `tools/nvidia_central.sh evidence` writes nothing)
if [ "$KEYED" = 1 ]; then
    rm -rf "$EV/table"
    ( tlock; $PY tools/ops/verdict_table.py update --table "$TABLE" --keys "$EV/keys.tsv" --run "$RES" --native-dir "$RES" \
          --sha "$SOURCE" --job "$TAG" --column "$COLUMN" --gpu "$GPU_MODEL" --driver "$GPU_DRIVER" \
          && cp -R "$TABLE" "$EV/table" ) 9> "$TLOCK" > "$RES/logs/evidence-update.log" 2>&1
    say "$(grep -m 1 '^verdict_table update' "$RES/logs/evidence-update.log" || echo 'the evidence table was not updated (logs/evidence-update.log)')"
    echo "- $(grep -m 1 '^verdict_table update' "$RES/logs/evidence-update.log" || echo 'the evidence table was not updated')" >> "$RES/SUMMARY.md"
fi
$PY tools/ops/native_checks_report.py report "$RES/results" > "$RES/REPORT.txt"
# the reruns alone (THE DEVICE'S SHARE OF K, point 4) are named in the report too, not only in the notes
echo "$rerun_line" >> "$RES/REPORT.txt"
cat "$RES/notes.txt"; head -n 40 "$RES/REPORT.txt"
exit "$rc"
