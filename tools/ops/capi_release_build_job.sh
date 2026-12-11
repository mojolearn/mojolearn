#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_release_build_job.sh <sha> -- THE LINUX RELEASE BUILD of the core's C library and the Python adapter over
# it, on the rented CPU box (tools/cpu_central.sh build; lane old-python-release, 2026-12-08: the release builds and ships
# the C library, never the old Python package or a Python door).
#
#   env CAPI_SHA      the 40-hex source commit (tools/cpu_central.sh build seeds it into $BASE/src)
#       CAPI_TARGETS  comma list of host, sm_80, sm_89, gfx942 (default all four)
#       CAPI_MODES    comma list of identical, fast (default both; the host column is identical only)
#       CAPI_VERSION  the release version the wheels must carry (default: the adapter's, checked against it)
#       CAPI_PACK     1 (default) packs, audits and smokes the wheels once every library is built; 0 builds only
#       CAPI_VERIFY   quick (default: a measurement build) or full (the release: every lane of the CPU column, must pass;
#                     lanes OWED, with no recorded reference yet, pass: this run is the one they are recorded from). The
#                     column is tools/ops/core_verify_column.sh over the shipped bytes, CHANGED ONLY (lane changed-only):
#                     units unchanged against this box's record or the last recorded release's are taken
#       CAPI_RECORD_ALL  1: the CPU column takes no unit from a prior record (tools/release_capi.py --record-all)
#       CAPI_FORM     split (default) or single: the library form built and shipped. THE LINUX RELEASE SHIPS THE SPLIT
#                     LIBRARY (lane reuse-probe, 2026-12-11; Andrew decided 2026-12-11; changed-only AUDIT D2): a front
#                     libmojolearn_core<suffix> and its family units libmojolearn_unit_<unit><suffix> beside it, as the
#                     Apple build does (.github/workflows/apple-release-build.yml), so a release re-records only the
#                     units whose bytes changed (tools/release_changed.py: a single library's one compile holds every
#                     family and the version, so any change re-ran every lane). single builds the one-compile library
#                     of before, FOR COMPARISON ONLY (its wheels carry no units.json; a release never ships it: with
#                     CAPI_VERIFY=full, the release's build, this job refuses CAPI_FORM=single before building)
#
# 1. one worktree of the sha, `pixi install`, the generated sources written ONCE (tools/ops/capi_build.sh then runs
#    with --no-generate);
# 2. every column x mode (host identical; sm_80, sm_89, gfx942 in each mode) built by tools/ops/capi_build.sh --split
#    (CAPI_FORM=split, the default): each library's front and family units are separate compiles of one thread each
#    (AGENTS.md "Compiles", -j 1), side by side up to the box's memory inside tools/ops/capi_split.py (its MemoryGate);
#    the LIBRARIES run one after another (each reserves the whole budget in tools/ops/box_mem_sched.sh's ledger), because
#    two split builds side by side each admit their units against the same free memory with no account of the other's
#    growth (cicd-eval AUDIT section 3: the crashes seen beside other jobs). CAPI_FORM=single: one unit per library, one
#    compiler thread each, several at once as MEMORY admits them (the form of before);
# 3. each library copied into the results at once (it leaves the box with them: tools/box_persist_run.sh uploads the
#    results dir to R2);
# 4. tools/ops/capi_wheel.py pack --platform linux (mojolearn-core, mojolearn-nvidia, mojolearn-amd, the file-free
#    mojolearn) with the pixi environment's runtime libraries and patchelf, then `audit`, then `smoke` (the installed
#    wheels in a fresh venv: import mojolearn, python -m mojolearn verify --quick on the CPU column; the GPU columns are
#    smoked on the GPU boxes by tools/release_capi.py gate-nvidia / gate-amd).
#
# PARALLEL PLAN (AGENTS.md hard rules). CAPI_FORM=split (the default): the units are each library's front and family
# units (26 for the CPU column at round 8, peaks up to 14.5 GiB), separate compiles of one thread each, run side by side
# by tools/ops/capi_split.py as many as the box's memory admits (its MemoryGate re-reads the free memory at every
# admission; the CPU column's 26 units built in 1,928 s on 32 cores where the single library took 5,503 s on one); the
# libraries one after another (step 2 says why), so the busy cores fall only in each library's tail. CAPI_FORM=single:
# the units are the libraries (up to 7: one host, three GPU targets x two modes),
# independent compiles of one root each. A unit is serial inside by the 2026-12-06 rule (-j 1: the default thread count
# produced wrong constants), so the cores are filled by running units side by side, as many as the memory admits: a
# full library peaked at 93 GiB (2026-12-08, handoff BEFORE_FIRST_COMPILE: host 93, gfx942 90+ when killed) against a
# 238 GiB cgroup limit, so two run at once on that pod and the busy cores are memory-bound (stated in SUMMARY.md with
# the measured peaks: each unit runs under /usr/bin/time -v and its peak goes to $BASE/peaks.tsv for the next job).
# Pack, audit and smoke are one short unit after the builds (seconds to minutes; serial by nature: one directory of
# wheels), parallel inside (tools/ops/capi_wheel.py).
# THE MOJO ADAPTER SMOKE (lane cxa-checks, 2026-12-11): one whole-core `mojo build`, serial by nature (one root, one
# compiler thread, about 90 minutes and 56 GB), compiled by THIS job inside its build lock: beside the split libraries
# under one budget when the memory holds it (its peak reserved in the ledger and in each library's --reserve-gib), else
# right after them; the lock then passes to it alone while pack, audit, the CPU column and the adapters' tests (which run
# its binary: AT_MOJO_SMOKE_BIN) go on beside it. Before, tools/ops/adapter_tests_job.sh compiled it after this job had
# released the lock and took the lock again for the whole compile, so the next build job on the box waited 90 minutes
# behind one busy core (job 0077: 1 of 32 cores busy for over 25 minutes). SUMMARY.md states which form ran.
#
# Results ($MOJOLEARN_RESULTS_DIR): SUMMARY.md (line 3: libraries: N built: N failed: N not run: N; line 4: result: green
# | red: ...), libs/ (the libraries), dist/ (the wheels and SHA256SUMS), audit.json, smoke/ (smoke.json, logs),
# logs/<unit>.log, time/<unit>.txt, busy_cores.txt. Exit 0 green, 1 red, 2 setup failure.
set -u
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
TOOLS="$(cd "$(dirname "$SELF")/../.." && pwd)"
BASE=${CPU_CHECKS_HOME:-/root/cpu-checks}
SRC=$BASE/src
SHA=${1:-${CAPI_SHA:-}}
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "usage: capi_release_build_job.sh <40-hex sha> (or CAPI_SHA)" >&2; exit 2; }
TARGETS=${CAPI_TARGETS:-host,sm_80,sm_89,gfx942}
MODES=${CAPI_MODES:-identical,fast}
PACK=${CAPI_PACK:-1}
FORM=${CAPI_FORM:-split}
case "$FORM" in split|single) ;; *) echo "CAPI_FORM is split or single, got '$FORM'" >&2; exit 2 ;; esac
[ "$FORM" = single ] && [ "${CAPI_VERIFY:-quick}" = full ] \
    && { echo "REFUSING: CAPI_FORM=single with CAPI_VERIFY=full: the release ships the split library (header, CAPI_FORM)" >&2; exit 2; }
export PATH="/root/.pixi/bin:$PATH"

. "$TOOLS/tools/ops/box_cores_lib.sh"
RES=${MOJOLEARN_RESULTS_DIR:?capi_release_build_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
mkdir -p "$RES" && RES="$(cd "$RES" && pwd)"
mkdir -p "$RES/logs" "$RES/time" "$RES/rc" "$RES/libs" "$RES/dist" "$BASE/ledger" "$BASE/wt"
TAG=$(basename "$RES")
# the release reads the libraries and the wheels back (tools/release_capi.py build-linux): pinned into the persisted
# bundle whole (tools/box_persist.py: the bundle's allow-list otherwise drops binaries and wheels)
printf '%s\n' 'libs/*' 'dist/*' 'audit.json' 'smoke/*.json' > "$RES/persist-keep.txt"
say() { echo "[$(date -u +%H:%M:%S) capi-release-build] $*"; }
CORES=$(alloc_cores)
TOTAL_KB=$(alloc_mem_total_kb)
BUDGET_KB=$(( TOTAL_KB * 85 / 100 ))
START=$(date +%s)
GIB=1048576
say "sha $SHA targets $TARGETS modes $MODES on $(hostname): $CORES cores, $(( TOTAL_KB / GIB )) GiB, budget $(( BUDGET_KB / GIB )) GiB (85%)"
[ -x /usr/bin/time ] || apt-get install -y -q time > "$RES/logs/apt-time.log" 2>&1 || say "/usr/bin/time unavailable: peaks not measured"
# THE BUILD GATES' TOOLS (audit of lane lost-mechanisms, 2026-12-09): tools/ops/capi_build.sh and capi_split.py refuse
# to build without them: objdump (binutils: the x86-64-v3 host baseline of every library, and the cubin pass's lea
# cross-check) and an llvm-objdump that knows amdgcn (Ubuntu's llvm package: the AMD identical audit,
# tools/ops/hip_contract.py find-disassembler). The pinned CUDA 12.5.82 ptxas + fatbinary of the native sm_89 pass are
# fetched by tools/ops/cubin_contract.py itself (sha256-checked, kept in ~/.cache/mojolearn).
if ! command -v objdump > /dev/null 2>&1 || ! python3 "$TOOLS/tools/ops/hip_contract.py" find-disassembler > /dev/null 2>&1; then
    { DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq binutils llvm; } \
        > "$RES/logs/apt-build-gates.log" 2>&1 || say "apt-get install binutils llvm failed (read logs/apt-build-gates.log)"
fi
command -v objdump > /dev/null 2>&1 || { say "REFUSING: no objdump (binutils) for the build gates"; exit 2; }

WT=$BASE/wt/$TAG
( flock 9; git -C "$SRC" worktree prune; git -C "$SRC" worktree add -q --detach --force "$WT" "$SHA" ) 9> "$BASE/src.lock" \
    > "$RES/logs/worktree.log" 2>&1 || { say "worktree of $SHA failed: $(tail -n 3 "$RES/logs/worktree.log")"; exit 2; }
cd "$WT" || exit 2
pixi install --locked -e default > "$RES/logs/pixi-install.log" 2>&1 \
    || { say "pixi install failed: $(tail -n 5 "$RES/logs/pixi-install.log")"; exit 2; }
ENV_DIR="$WT/.pixi/envs/default"
[ -x "$ENV_DIR/bin/python3" ] && export PATH="$ENV_DIR/bin:$PATH"
# THE OWNED HOST MATH stage's build tool (lane host-math, 2026-12-09; tools/ops/host_math.py): LIEF, from the pixi
# `pkg` environment (pixi.toml [feature.pkg.pypi-dependencies] lief = "==1.0.0"), installed once for every unit here
# (capi_build.sh would otherwise install it from inside each unit, side by side) and named to every unit and to pack.
# A release build never ships without it: the stage switched off (MOJOLEARN_HOST_MATH_OWNED=0) is refused here.
[ "${MOJOLEARN_HOST_MATH_OWNED:-1}" != 0 ] \
    || { say "REFUSING: MOJOLEARN_HOST_MATH_OWNED=0: a release build never ships without the owned host math (tools/ops/host_math.py)"; exit 2; }
pixi install --locked -e pkg > "$RES/logs/pixi-install-pkg.log" 2>&1 \
    || { say "pixi install -e pkg failed (LIEF for the OWNED HOST MATH stage): $(tail -n 5 "$RES/logs/pixi-install-pkg.log")"; exit 2; }
export MOJOLEARN_HOST_MATH_PYTHON="$WT/.pixi/envs/pkg/bin/python3"
"$MOJOLEARN_HOST_MATH_PYTHON" -c 'import lief' > /dev/null 2>&1 \
    || { say "REFUSING: $MOJOLEARN_HOST_MATH_PYTHON has no lief (the OWNED HOST MATH stage)"; exit 2; }
# the generated sources, once for every unit of this tree
{ sh tools/tokenizer/gen_unicode_table.sh && python3 tools/ops/embed_model_catalog.py && python3 tools/ops/embed_framework_tables.py && python3 tools/gen_archive_unicode.py; } > "$RES/logs/generate.log" 2>&1 \
    || { say "generated sources failed: $(tail -n 5 "$RES/logs/generate.log")"; exit 2; }

# ---- the Mojo adapter smoke's compile (tools/ops/mojo_smoke_lib.sh; lane cxa-checks, 2026-12-11) ----
# The adapters' tests below run the Mojo adapter's smoke, one whole-core `mojo build` (about 90 minutes, one compiler
# thread, about 56 GB). It ran AFTER this job released the build lock, taking the lock again for the whole compile, so
# every later build job on the box waited behind one busy core (job 0077, 2026-12-11). It is now a compile OF THIS JOB,
# inside its locked phase: BESIDE the libraries when the budget holds its measured peak plus two of the largest split
# units (the libraries' ledger estimate and capi_split.py's --reserve-gib keep its peak out of their admission, the one
# budget of compile_round_job.sh's COMPILE_ROUND_BESIDE), else right AFTER the libraries; either way the lock passes to
# it when the libraries are done (its process keeps the lock's descriptor; the kernel drops the lock when it ends), and
# pack, audit, the CPU column and the other adapters' tests run beside its tail. CAPI_MOJO_SMOKE_BESIDE (default 1, the
# same switch and default as compile_round_job.sh's smoke, beside its COMPILE_ROUND_BESIDE=1): =0 forces AFTER. Both
# defaults are on and unproven: the first box run decides (a `mojo build` crash beside this job's own compiles turns the
# default off, with the reproducer to Modular).
. "$TOOLS/tools/ops/mojo_smoke_lib.sh"
SMOKE=0; SMOKE_BESIDE=0; SMOKE_PID=""; SMOKE_NOTE="not compiled (no adapter tests, no host library or no mojo adapter)"
SMOKE_BIN="$WT/build/mojo-smoke/mojo_api_smoke"
SMOKE_KB=$(mojo_smoke_peak_kb)
if [ "${CAPI_ADAPTER_TESTS:-1}" = 1 ] && [[ ",$TARGETS," == *,host,* ]] && [[ ",$MODES," == *,identical,* ]] \
        && [[ ",${AT_ADAPTERS:-mojo}," == *,mojo,* ]]; then
    SMOKE=1
    # the largest split unit measured on this box (peaks.tsv column 3, GiB), else 16 GiB (14.5 at round 8)
    unit_kb=$(awk -F'\t' 'FNR > 1 && $3 ~ /^[0-9.]+$/ && $3 > m {m = $3} END {printf "%d", (m > 0 ? m : 16) * 1048576}' \
              "$BASE"/split-peaks/*.tsv 2> /dev/null)
    [[ "$unit_kb" =~ ^[0-9]+$ ]] && [ "$unit_kb" -gt 0 ] || unit_kb=$(( 16 * GIB ))
    # (and its peak under half the budget: each library's ledger estimate is then budget - smoke, more than half, so
    # two libraries can never be admitted side by side once the smoke's entry is gone; step 2 says why they must not)
    if [ "${CAPI_MOJO_SMOKE_BESIDE:-1}" = 1 ] && [ "$FORM" = split ] && [ $(( SMOKE_KB + 2 * unit_kb )) -le "$BUDGET_KB" ] \
            && [ $(( 2 * SMOKE_KB )) -lt "$BUDGET_KB" ]; then
        SMOKE_BESIDE=1
        SMOKE_NOTE="beside the libraries (peak estimate $(( SMOKE_KB / GIB )) GiB + 2 x $(( unit_kb / GIB )) GiB units within $(( BUDGET_KB / GIB )) GiB)"
    else
        SMOKE_NOTE="after the libraries ($([ "${CAPI_MOJO_SMOKE_BESIDE:-1}" = 1 ] || echo 'CAPI_MOJO_SMOKE_BESIDE=0; ')peak estimate $(( SMOKE_KB / GIB )) GiB + 2 x $(( unit_kb / GIB )) GiB units against $(( BUDGET_KB / GIB )) GiB, form $FORM)"
    fi
fi
smoke_start() {  # the compile in its own session (setsid), holding the build lock's descriptor 7 (header above)
    mkdir -p "$(dirname "$SMOKE_BIN")"
    rm -f "$SMOKE_BIN" "$SMOKE_BIN.done" "$SMOKE_BIN.time"   # nothing of an earlier compile reads as this one's
    # $5, this job's pid: the compile stops itself when this job is gone (a cancel reaches only this job's process
    # group, not the compile's session: tools/ops/mojo_smoke_lib.sh)
    setsid -w bash -c 'cd "$2" && . "$1" && mojo_smoke_build "$3" "$5"; rc=$?; mojo_smoke_record_peak "$3"; rm -f "$4"; exit $rc' \
        _ "$TOOLS/tools/ops/mojo_smoke_lib.sh" "$WT" "$SMOKE_BIN" "$BASE/ledger/$TAG-mojo-smoke" "$$" \
        > "$RES/logs/mojo-smoke.log" 2>&1 < /dev/null 8>&- 9>&- &
    SMOKE_PID=$!
    # in the box's memory ledger (tools/ops/box_mem_sched.sh) while it runs: other jobs' units count its peak
    echo "$SMOKE_PID $SMOKE_KB" > "$BASE/ledger/$TAG-mojo-smoke"
    say "Mojo smoke compile started (pid $SMOKE_PID): $SMOKE_NOTE"
}
smoke_running() { [ -n "$SMOKE_PID" ] && [ ! -f "$SMOKE_BIN.done" ] && kill -0 "$SMOKE_PID" 2> /dev/null; }

# ---- the units: capi-<target>-<mode>, estimate measured on this box (else 100 GiB: the 2026-12-08 peak was 93) ----
peak_of() {
    local v; v=$(awk -F'\t' -v c="$1" '$1 == c && $2 ~ /^[0-9]+$/ {a = b; b = d; d = $2} END {m = a; if (b > m) m = b; if (d > m) m = d; if (m > 0) print m}' "$BASE/peaks.tsv" 2> /dev/null)
    [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt 0 ] && echo "$v" || echo "$2"
}
QUEUE=()
UNITS=()
IFS=, read -ra TS <<< "$TARGETS"
IFS=, read -ra MS <<< "$MODES"
for t in "${TS[@]}"; do
    case "$t" in host|sm_80|sm_89|gfx942) ;; *) say "unknown target $t (host, sm_80, sm_89, gfx942)"; exit 2 ;; esac
    for m in "${MS[@]}"; do
        case "$m" in identical|fast) ;; *) say "unknown mode $m"; exit 2 ;; esac
        [ "$t" = host ] && [ "$m" != identical ] && continue
        u="capi-$t-$m"
        UNITS+=("$u")
        if [ "$FORM" = split ]; then
            # one split library at a time (header, step 2): its estimate is the whole budget, so the ledger admits it
            # alone and its own units fill the box under capi_split.py's MemoryGate (the whole budget less the Mojo
            # smoke's peak when that compile runs beside the libraries: its own ledger entry holds the rest)
            QUEUE+=("$u	capi-split-$t	$(( BUDGET_KB - (SMOKE_BESIDE == 1 ? SMOKE_KB : 0) ))")
        else
            QUEUE+=("$u	capi-$t	$(peak_of "capi-$t" $(( 100 * GIB )))")
        fi
    done
done
libname() {  # <target> <mode>
    [ "$1" = host ] && echo "libmojolearn_core.so" || echo "libmojolearn_core_$1_$2.so"
}
#: each split library's measured unit peaks, kept on the box per target and mode for the next job's plan (a GPU column's
#: units are planned from their own last build, never from the CPU column's that happened to be built before them)
SPLIT_PEAKS="$BASE/split-peaks"
mkdir -p "$SPLIT_PEAKS"
split_flags() {  # <target> <mode>: capi_build.sh's split arguments for that library
    [ "$FORM" = split ] || return 0
    local sargs=""
    printf '%s\n' --split
    [ -s "$SPLIT_PEAKS/$1_$2.tsv" ] && sargs="--peaks $SPLIT_PEAKS/$1_$2.tsv"
    # the Mojo smoke compiling beside: its measured peak (+2 GiB, capi_split.py's own default reserve) is kept out of
    # the MemoryGate's admission, so the units never take the memory it will still grow into
    smoke_running && sargs="$sargs --reserve-gib $(( SMOKE_KB / GIB + 2 ))"
    [ -z "$sargs" ] || printf '%s\n' --split-args "${sargs# }"
}
unit_files() {  # <target> <mode>: the family units of that column's front in build/capi (CAPI_FORM=split)
    # libmojolearn_unit_<unit><suffix>, <suffix> the front's name after libmojolearn_core (".so" for the CPU column,
    # "_<target>_<mode>.so" for a GPU one); a unit's own name has no '_' (tools/ops/capi_split.py refuses one)
    local suffix f b
    [ "$1" = host ] && suffix=".so" || suffix="_$1_$2.so"
    for f in build/capi/libmojolearn_unit_*"$suffix"; do
        [ -f "$f" ] || continue
        b=$(basename "$f")
        [[ "$b" =~ ^libmojolearn_unit_[a-z]+${suffix//./\\.}$ ]] && echo "$f"
    done
}
run_unit() {
    local name=$1 rest t m
    rest=${name#capi-}; t=${rest%-*}; m=${rest##*-}
    rm -f "$RES/rc/$name"
    (
        ulimit -s unlimited 2> /dev/null   # the GPU targets' compile needs it (2026-12-08 handoff)
        sflags=(); mapfile -t sflags < <(split_flags "$t" "$m")
        # (the previous library's peaks in the shared directory plan no unit of this one, and are never filed as its)
        [ "$FORM" = split ] && rm -f build/capi/peaks.tsv
        if [ -x /usr/bin/time ]; then
            /usr/bin/time -v -o "$RES/time/$name.txt" env MOJOLEARN_COMPILE_JOBS=1 bash tools/ops/capi_build.sh --target "$t" --mode "$m" --no-generate ${sflags[@]+"${sflags[@]}"}
        else
            env MOJOLEARN_COMPILE_JOBS=1 bash tools/ops/capi_build.sh --target "$t" --mode "$m" --no-generate ${sflags[@]+"${sflags[@]}"}
        fi
        rc=$?
        # a split library's measured unit peaks: kept per target and mode for the next job, and with the results
        if [ "$FORM" = split ] && [ -s build/capi/peaks.tsv ]; then
            cp -p build/capi/peaks.tsv "$RES/logs/split-peaks-${t}_$m.tsv"
            [ "$rc" = 0 ] && cp -p build/capi/peaks.tsv "$SPLIT_PEAKS/${t}_$m.tsv"
        fi
        # the library leaves the box with the results, at once: the front and (split) its units
        [ "$rc" = 0 ] && { cp -p "build/capi/$(libname "$t" "$m")" "$RES/libs/" || rc=3; }
        if [ "$rc" = 0 ] && [ "$FORM" = split ]; then
            n=0
            while IFS= read -r f; do cp -p "$f" "$RES/libs/" || rc=3; n=$(( n + 1 )); done < <(unit_files "$t" "$m")
            [ "$n" -gt 0 ] || { echo "capi_release_build_job: no family unit of $(libname "$t" "$m") in build/capi"; rc=3; }
        fi
        # its verify reuse keys travel with it (audit cicd-eval: capi_build.sh writes them; core_verify_column.sh
        # --reuse-unchanged takes a verdict only through them); a missing file only makes the library not reusable
        [ "$rc" = 0 ] && [ -f "build/capi/$(libname "$t" "$m" | sed 's/\.so$//').unit-keys.json" ] \
            && cp -p "build/capi/$(libname "$t" "$m" | sed 's/\.so$//').unit-keys.json" "$RES/libs/"
        echo $rc > "$RES/rc/$name"
    ) > "$RES/logs/$name.log" 2>&1 < /dev/null 7>&- 8>&- 9>&- &
    UNIT_PID=$!
}
. "$TOOLS/tools/ops/box_mem_sched.sh"
SCHED_HOME=$BASE; SCHED_TAG=$TAG; BUSY_FILE="$RES/busy_cores.txt"
SAMPLER=$(busy_sampler "$BUSY_FILE" 60)
if [ "$FORM" = split ]; then
    say "PARALLEL PLAN: ${#QUEUE[@]} split libraries one after another, each one's front and units side by side on the" \
        "$CORES cores as memory admits (tools/ops/capi_split.py MemoryGate), one compiler thread each; then pack, audit, smoke"
else
    say "PARALLEL PLAN: ${#QUEUE[@]} libraries, one compiler thread each, side by side as memory admits (estimates per unit" \
        "from this box's peaks.tsv, else 100 GiB) within $(( BUDGET_KB / GIB )) GiB; $CORES cores; then pack, audit, smoke"
fi
# ONE BUILD JOB AT A TIME ON THE BOX (lane cicd-eval, 2026-12-10): `mojo build` segfaulted (rc=139) on different units
# in two builds that ran beside other build jobs on cpc1 and not in a build alone (WAITING_ON 0e). Every job that
# compiles the library or its checks takes $BASE/build.lock for its compile stage (this job, cpu_box_checks_job.sh's
# build-cpu, compile_round_job.sh); a second job waits here, its wait in the log. Inside this job the libraries still
# run side by side as memory admits. (Audit cicd-eval: tools/ops/build_lock_lib.sh: a dead holder cannot leave the
# lock behind, flock(2); a live holder that never ends is logged every minute and given up on after BUILD_LOCK_WAIT,
# so this job ends red naming it instead of waiting forever.)
. "$TOOLS/tools/ops/build_lock_lib.sh"
BUILD_LOCK="$BASE/build.lock"; BUILD_LOCK_WHO="capi_release_build_job $TAG"
LOCK_T=$(date +%s)
if ! build_lock_take 7 2>> "$RES/logs/build-lock.log"; then
    say "no build lock after $(( $(date +%s) - LOCK_T ))s: $(tail -n 1 "$RES/logs/build-lock.log")"
    kill "$SAMPLER" 2> /dev/null
    { echo "# CPU box checks $SHA suite capi-release-build"; echo
      echo "libraries: ${#UNITS[@]} built: 0 failed: 0 not run: ${#UNITS[@]}"
      echo "result: red: no build lock ($(tail -n 1 "$RES/logs/build-lock.log" | cut -c1-200))"; } > "$RES/SUMMARY.md"
    printf '%s\n' 'logs/build-lock.log' >> "$RES/persist-keep.txt"
    exit 75
fi
say "build lock taken after $(( $(date +%s) - LOCK_T ))s"
[ "$SMOKE_BESIDE" = 1 ] && smoke_start
sched_loop
if [ "$SMOKE" = 1 ]; then
    if [ "$(cat "$RES/rc/capi-host-identical" 2> /dev/null)" != 0 ]; then
        # no CPU library, so no adapter tests to run the smoke: its compile is not worth the lock
        # (by its session: setsid made one, and GNU timeout inside it leads a process group of its own)
        # (and waited for, so the lock released below is not released under a compile that is still going)
        if smoke_running; then
            pkill -TERM -s "$SMOKE_PID" 2> /dev/null; wait "$SMOKE_PID" 2> /dev/null
            say "Mojo smoke compile stopped: capi-host-identical did not build"
        fi
        SMOKE_NOTE="not run: stopped or not started, capi-host-identical did not build"
    elif [ -z "$SMOKE_PID" ]; then
        smoke_start
    fi
fi
if smoke_running; then
    # the lock passes to the Mojo smoke's compile: its process group keeps descriptor 7, so the kernel drops the lock
    # when it ends (an `flock -u` here would unlock it for the compile too); this job closes its own copy and goes on
    echo "pid $SMOKE_PID the Mojo smoke compile of capi_release_build_job $TAG since $(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        > "$BUILD_LOCK.holder"
    exec 7>&-
    say "build lock handed to the Mojo smoke compile (pid $SMOKE_PID); pack, audit and the adapters' tests run beside it"
else
    build_lock_release 7
fi
kill "$SAMPLER" 2> /dev/null

for t in "$RES"/time/*.txt; do
    [ -f "$t" ] || continue
    name=$(basename "$t" .txt); kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$t")
    [[ "$kb" =~ ^[0-9]+$ ]] || continue
    # (a split library's peak is its largest compile's, not the build's sum: kept apart from the single library's
    # estimates under capi-split-<target>, never read back as one)
    rest=${name#capi-}; printf 'capi-%s%s\t%s\n' "$([ "$FORM" = split ] && echo split-)" "${rest%-*}" "$kb"
done > "$RES/peaks.tsv"
( flock 9; cat "$RES/peaks.tsv" >> "$BASE/peaks.tsv" ) 9> "$BASE/peaks.lock"

BUILT=0; FAILED=0; NOTRUN=0; LINES=()
for u in "${UNITS[@]}"; do
    rc=$(cat "$RES/rc/$u" 2> /dev/null || echo none)
    case "$rc" in
        0) BUILT=$(( BUILT + 1 )); LINES+=("- $u: built ($(awk -F': *' '/Maximum resident set size/ {printf "%.0f GiB peak", $2 / 1048576}' "$RES/time/$u.txt" 2> /dev/null))") ;;
        none) NOTRUN=$(( NOTRUN + 1 )); LINES+=("- $u: not run ($(cat "$RES/notrun/$u" 2> /dev/null || echo 'the job ended first'))") ;;
        *) FAILED=$(( FAILED + 1 )); LINES+=("- $u (rc $rc): $(grep -m 1 -a ' error: ' "$RES/logs/$u.log" | cut -c1-220)") ;;
    esac
done

# the library choice, built once here into the results (each capi_build.sh also builds it into build/capi; the units
# ran side by side, so the copy the wheels take is this one, made after all of them)
cc -O2 -shared -fPIC -o "$RES/libs/libmojolearn_select.so" adapters/select/mojolearn_select.c -ldl \
    > "$RES/logs/select.log" 2>&1 || { FAILED=$(( FAILED + 1 )); LINES+=("- libmojolearn_select: $(head -n 3 "$RES/logs/select.log" | tr '\n' ' ')"); }
# the owned host math the identical libraries were staged against (each capi_build.sh built it into build/capi, written
# by an atomic rename, so the copy made after all units is whole): it ships beside them (tools/ops/capi_wheel.py pack)
if [ -f build/capi/libMojolearnMath.so ]; then
    cp -p build/capi/libMojolearnMath.so "$RES/libs/" 2> "$RES/logs/host-math-helper.log" \
        || { FAILED=$(( FAILED + 1 )); LINES+=("- libMojolearnMath.so: copy failed (logs/host-math-helper.log)"); }
elif [ "$PACK" = 1 ]; then
    FAILED=$(( FAILED + 1 )); LINES+=("- libMojolearnMath.so: not in build/capi (no identical library staged it; tools/ops/host_math.py)")
fi
# THE SPLIT BUILD's units.json (CAPI_FORM=split): every front's unit rows (tools/ops/capi_split.py keeps the other
# fronts' rows of build/capi, and the libraries were built one after another), copied after all of them; pack keeps
# its rows' fields and writes the shipped bytes' digests (tools/ops/capi_wheel.py pack)
if [ "$FORM" = split ] && [ "$FAILED" = 0 ] && [ "$NOTRUN" = 0 ]; then
    cp -p build/capi/units.json "$RES/libs/" 2> "$RES/logs/units-json.log" \
        || { FAILED=$(( FAILED + 1 )); LINES+=("- units.json: not in build/capi after the split builds (logs/units-json.log)"); }
fi
PACK_RESULT="not run (CAPI_PACK=0)"
if [ "$PACK" = 1 ]; then
    if [ "$FAILED" -gt 0 ] || [ "$NOTRUN" -gt 0 ]; then
        PACK_RESULT="not run: $FAILED libraries failed and $NOTRUN were not run"
    else
        python3 -m venv "$BASE/patchelf-venv" > "$RES/logs/patchelf.log" 2>&1 && "$BASE/patchelf-venv/bin/pip" install -q patchelf >> "$RES/logs/patchelf.log" 2>&1
        PATCHELF="$BASE/patchelf-venv/bin/patchelf"
        if python3 tools/ops/capi_wheel.py pack --platform linux --libs "$RES/libs" --out "$RES/dist" --modes "$MODES" \
                --runtime-dir "$ENV_DIR/lib" --patchelf "$PATCHELF" ${CAPI_VERSION:+--version "$CAPI_VERSION"} > "$RES/logs/pack.log" 2>&1; then
            if python3 tools/ops/capi_wheel.py audit "$RES"/dist/*.whl --json "$RES/audit.json" ${CAPI_VERSION:+--version "$CAPI_VERSION"} > "$RES/logs/audit.log" 2>&1; then
                # THE CPU COLUMN (CAPI_VERIFY=full, the release's one verification; lane changed-only, 2026-12-10: was
                # the installed smoke's `verify --full`, one process over every lane, every release). Now the column
                # tool every other column uses, tools/ops/core_verify_column.sh, over the SHIPPED bytes (the core
                # wheel's mojolearn/lib/ unpacked, as the GPU gates do) with the SHIPPED keys capi_wheel.py pack wrote
                # into dist/unit-keys/ (audit changed-only, D3: the built keys in libs/ name bytes pack rewrote with
                # patchelf, so they never bound the unpacked libraries and nothing was ever reused): a unit UNCHANGED
                # against this box's record of the column or the last recorded
                # release's (tools/release_changed.py: keys bound to these bytes, the same bytes as the prior, a passed
                # whole record) is taken, every other unit runs; CAPI_RECORD_ALL=1 runs every unit. --allow-owed: lanes
                # with no recorded reference yet (exit 5) pass, this run is the one tools/release_capi.py records them
                # from; a DIFFERS, an UNSTABLE or REFUSED lane, a crash, the tamper test or the catalog failing is red
                # (a lane over the time budget is recorded and printed, never red: slow is not broken). Its record
                # stays on the box for the next run and leaves with the results.
                CRC=-
                # the shipped keys leave with the wheels (tools/release_capi.py keys_bundle reads them from the fetch)
                printf '%s\n' 'dist/unit-keys/*' >> "$RES/persist-keep.txt"
                if [ "${CAPI_VERIFY:-quick}" = full ]; then
                    CV="$RES/core-verify"; rm -rf "$CV/lib" "$CV/cpu"; mkdir -p "$CV"
                    printf '%s\n' 'core-verify/cpu/core-verify.json' 'core-verify/cpu/column.record.json.gz' \
                        'core-verify/cpu/reuse-plan.json' 'core-verify/cpu/SUMMARY.txt' \
                        'core-verify/cpu/version-probe.json' 'core-verify/cpu/probe.log' >> "$RES/persist-keep.txt"
                    reuse=()
                    if [ "${CAPI_RECORD_ALL:-0}" != 1 ]; then
                        while IFS= read -r p; do [ -n "$p" ] && reuse+=(--reuse-unchanged "$p"); done \
                            < <(python3 tools/release_changed.py priors --column cpu 2> /dev/null)
                    fi
                    if python3 tools/release_core_columns.py unpack --wheels "$RES/dist" --match 'mojolearn_core-*.whl' \
                            --out "$CV/lib" --keys-from "$RES/dist/unit-keys" > "$RES/logs/cpu-column-unpack.log" 2>&1; then
                        # --version-probe (lane reuse-probe): the units that ran run once more with only the version
                        # word changed; the fact (which lanes' digests cover the version) goes into the column's
                        # record, kept with the release's records, and lets the next release take version-free units
                        PYTHON="$ENV_DIR/bin/python3" bash tools/ops/core_verify_column.sh --target host --mode identical \
                            --allow-owed --version-probe --lib-dir "$CV/lib" ${reuse[@]+"${reuse[@]}"} "$CV/cpu" > "$RES/logs/cpu-column.log" 2>&1
                        CRC=$?
                        python3 tools/release_changed.py store "$CV/cpu" --column cpu >> "$RES/logs/cpu-column.log" 2>&1
                    else
                        CRC=2
                    fi
                    rm -rf "$CV/lib"   # the shipped libraries are in the wheels; the evidence stays
                fi
                # the installed smoke: a fresh venv of the pixi environment's python (the box image's may lack venv),
                # run from outside the worktree with no PYTHONPATH or library variables (capi_wheel.py clean_env):
                # imports, the library choice and `verify --quick`; with the CPU column above (a release) the quick
                # verify must pass (capi_wheel.py verify_passed: 0, or 5 with lanes OWED), otherwise (a measurement
                # build) its exit is recorded and a stale reference is never red
                vflags=(); [ "${CAPI_VERIFY:-quick}" = full ] && vflags=(--verify-must-pass)
                if [ "$CRC" != - ] && [ "$CRC" != 0 ]; then
                    PACK_RESULT="red: the CPU column (tools/ops/core_verify_column.sh, rc $CRC): $(tail -n 2 "$RES/core-verify/cpu/SUMMARY.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-200)"
                elif python3 "$WT/tools/ops/capi_wheel.py" smoke --python "$ENV_DIR/bin/python3" --wheels "$RES/dist" --out "$RES/smoke" --expect-auto mojolearn_core ${vflags[@]+"${vflags[@]}"} > "$RES/logs/smoke.log" 2>&1; then
                    VRC=$(grep -m 1 -o 'mojolearn_core import rc=0 verify rc=[0-9-]*' "$RES/logs/smoke.log" | sed 's/.*verify rc=//')
                    COLUMN=""
                    [ "$CRC" = 0 ] && COLUMN="; CPU column $(grep -m 1 '^verify rc=' "$RES/core-verify/cpu/SUMMARY.txt" 2> /dev/null | cut -d' ' -f2), $(grep -m 1 '^reuse:' "$RES/core-verify/cpu/SUMMARY.txt" 2> /dev/null | cut -c1-120) (core-verify/cpu)"
                    case "$VRC" in
                        5) PACK_RESULT="green: packed, audited, smoked (quick verify: lanes OWED, no reference recorded yet$COLUMN)" ;;
                        *) PACK_RESULT="green: packed, audited, smoked (quick verify rc ${VRC:-?}$COLUMN)" ;;
                    esac
                else PACK_RESULT="red: smoke: $(tail -n 3 "$RES/logs/smoke.log" | tr '\n' ' ' | cut -c1-200)"; fi
            else PACK_RESULT="red: audit: $(grep -m 3 'capi_wheel audit:' "$RES/logs/audit.log" | tr '\n' ' ' | cut -c1-200)"; fi
        else PACK_RESULT="red: pack: $(tail -n 3 "$RES/logs/pack.log" | tr '\n' ' ' | cut -c1-200)"; fi
    fi
fi
# THE ADAPTERS' OWN TESTS over the CPU library this job built (lane cicd-eval, 2026-12-10: no gate ran them; seven of
# nine failed on first contact): tools/ops/adapter_tests_job.sh, every adapter at once, results under adapters/.
# CAPI_ADAPTER_TESTS=0 skips them. They REPORT: their verdict is its own SUMMARY line and does not change this job's
# result until CAPI_ADAPTER_BLOCKING=1 (passed as AT_BLOCKING; the script's header says when that flips).
ADAPTER_RESULT="not run (CAPI_ADAPTER_TESTS=0)"
if [ "${CAPI_ADAPTER_TESTS:-1}" = 1 ]; then
    if [ "$(cat "$RES/rc/capi-host-identical" 2> /dev/null)" = 0 ]; then
        # the Mojo adapter's unit runs the smoke this job compiled (or is still compiling: it waits for its .done) and
        # takes no lock (tools/ops/mojo_smoke_lib.sh); the other adapters start at once
        smoke_env=(); [ -n "$SMOKE_PID" ] && smoke_env=(AT_MOJO_SMOKE_BIN="$SMOKE_BIN" AT_MOJO_SMOKE_LOG="$RES/logs/mojo-smoke.log"
                                                        AT_MOJO_SMOKE_PID="$SMOKE_PID")
        env ${smoke_env[@]+"${smoke_env[@]}"} MOJOLEARN_RESULTS_DIR="$RES/adapters" AT_LIB_DIR="$PWD/build/capi" \
            AT_RUNTIME_LIB_DIR="$ENV_DIR/lib" AT_BLOCKING="${CAPI_ADAPTER_BLOCKING:-0}" \
            bash tools/ops/adapter_tests_job.sh > "$RES/logs/adapter-tests.log" 2>&1
        arc=$?
        ADAPTER_RESULT="$(sed -n 3p "$RES/adapters/SUMMARY.md" 2> /dev/null); $(sed -n 4p "$RES/adapters/SUMMARY.md" 2> /dev/null) (rc $arc; adapters/SUMMARY.md)"
        [ "${CAPI_ADAPTER_BLOCKING:-0}" = 1 ] && [ "$arc" != 0 ] && { FAILED=$(( FAILED + 1 )); LINES+=("- adapter tests: $ADAPTER_RESULT"); }
    else
        ADAPTER_RESULT="not run: the CPU library (capi-host-identical) was not built"
    fi
fi
printf '%s\n' 'adapters/SUMMARY.md' 'adapters/logs/*' >> "$RES/persist-keep.txt"
# the Mojo smoke's compile ends before this job does (it holds the build lock until then)
if [ -n "$SMOKE_PID" ]; then
    wait "$SMOKE_PID" 2> /dev/null
    # its verdict leads the line: a failed, stopped or timed-out compile is red here, never read as passed or skipped
    # (with CAPI_ADAPTER_BLOCKING=1 the mojo adapter's red unit, which reads the same .done, fails the job above)
    sdone=$(cat "$SMOKE_BIN.done" 2> /dev/null)
    case "$sdone" in
        "rc=0 "*) SMOKE_NOTE="green: compiled; $SMOKE_NOTE; $sdone" ;;
        "rc=124 "*|"rc=137 "*) SMOKE_NOTE="red: stopped at its ${MOJO_SMOKE_TIMEOUT:-10800}s deadline (MOJO_SMOKE_TIMEOUT); $SMOKE_NOTE; $sdone" ;;
        rc=*) SMOKE_NOTE="red: did not compile; $SMOKE_NOTE; $sdone" ;;
        *) case "$SMOKE_NOTE" in "not run:"*) ;; *) SMOKE_NOTE="red: ended without a result (stopped or killed); $SMOKE_NOTE" ;; esac ;;
    esac
    SMOKE_NOTE="$SMOKE_NOTE (logs/mojo-smoke.log)"
    printf '%s\n' 'logs/mojo-smoke.log' >> "$RES/persist-keep.txt"
fi
WALL=$(( $(date +%s) - START ))
BUSY=$(busy_of "$RES/busy_cores.txt")
RESULT=green
{ [ "$FAILED" -gt 0 ] || [ "$NOTRUN" -gt 0 ]; } && RESULT="red: $FAILED failed, $NOTRUN not run"
case "$PACK_RESULT" in red:*) RESULT="red: $PACK_RESULT" ;; esac
{
    # the first line in the form tools/cpu_central.sh summary reads (`# CPU box checks <sha> suite <suite>`)
    echo "# CPU box checks $SHA suite capi-release-build"
    echo
    echo "libraries: ${#UNITS[@]} built: $BUILT failed: $FAILED not run: $NOTRUN"
    echo "result: $RESULT"
    if [ "$FAILED" = 0 ] && [ "$NOTRUN" = 0 ]; then echo "verdict compile: green ($BUILT)"
    else echo "verdict compile: red: $FAILED failed, $NOTRUN not run of ${#UNITS[@]}"; fi
    echo "wheels: $PACK_RESULT"
    echo "adapter tests: $ADAPTER_RESULT"
    echo
    printf '%s\n' "${LINES[@]}"
    echo
    [ -f "$RES/dist/SHA256SUMS" ] && { echo "## SHA256SUMS"; cat "$RES/dist/SHA256SUMS"; echo; }
    echo "- library form: $FORM$([ "$FORM" = single ] && echo ' (CAPI_FORM=single: for comparison only, never released)')"
    echo "- Mojo adapter smoke compile: $SMOKE_NOTE"
    if [ "$FORM" = split ]; then
        echo "- box $(hostname): $CORES cores, $(( TOTAL_KB / GIB )) GiB; busy cores of $CORES: $BUSY (split: each library's units side by side, the libraries one after another)"
    else
        echo "- box $(hostname): $CORES cores, $(( TOTAL_KB / GIB )) GiB; busy cores of $CORES: $BUSY (memory-bound: one library per ~100 GiB)"
    fi
    echo "- wall ${WALL}s; tools tree $(git -C "$TOOLS" rev-parse --short=10 HEAD 2> /dev/null)"
} > "$RES/SUMMARY.md"
cat "$RES/SUMMARY.md"
# the worktree (and its pixi environment) stays: caches are kept (AGENTS.md "Keep caches")
[ "$RESULT" = green ] && exit 0 || exit 1
