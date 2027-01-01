#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_release_build_job.sh <sha> -- THE LINUX RELEASE BUILD of the core's C library and the Python adapter over
# it, on the rented CPU box (tools/cpu_central.sh build; lane old-python-release, 2026-12-08: the release builds and ships
# the C library, never the old Python package or a Python door).
#
#   env CAPI_SHA      the 40-hex source commit (tools/cpu_central.sh build seeds it into $BASE/src)
#       CAPI_TARGETS  comma list of host and the Linux GPU targets of tools/ops/release_targets.py (default: all of
#                     them: host, sm_75, sm_80, sm_89, gfx942)
#       CAPI_MODES    comma list of identical, fast (default both; the host column is identical only)
#       CAPI_VERSION  the release version the wheels must carry (default: the adapter's, checked against it)
#       CAPI_PACK     1 (default) packs, audits and smokes the wheels once every library is built; 0 builds only
#       CAPI_VERIFY   quick (default: a measurement build) or full (the release: every lane of the CPU column, must pass;
#                     lanes OWED, with no recorded reference yet, pass: this run is the one they are recorded from). The
#                     column is tools/ops/core_verify_column.sh over the shipped bytes, CHANGED ONLY (lane changed-only):
#                     units unchanged against this box's record or the last recorded release's are taken
#       CAPI_RECORD_ALL  1: the CPU column takes no unit from a prior record (tools/release_capi.py --record-all)
#       CAPI_NATIVE   1 (the default with CAPI_VERIFY=full, the release's build) repackages the green wheels' library files
#                     into the native archives (tools/ops/native_archive.py archive; results native/); 0 (a measurement
#                     build's default) does not
#       CAPI_INSTALL_CHECKS  1 (the default with CAPI_VERIFY=full, the release's build) runs tools/ops/install_checks.sh
#                     once over the packed wheels and the native archives (results install-checks/); 0 (a measurement
#                     build's default) does not
#       CAPI_FAST_CHECKS  1 (the default with CAPI_VERIFY=full, the release's build) compiles THE FAST CHECKS' programs for
#                     the GPU gates (tools/ops/check_tiers.py THE FAST CHECKS: the cover of the code only a `fast` build
#                     compiles) beside the libraries, one unit per fast GPU target of this job (sm_80, gfx942), so a
#                     rented GPU compiles nothing: results fast-checks/fast-checks-<target>.tar.gz and FAST-SHA256SUMS,
#                     which tools/release_capi.py puts into the candidate and tools/ops/capi_gpu_gate_job.sh fetches. A
#                     check of the cover that does not compile makes this job red (its own SUMMARY line), after the
#                     wheels are made; 0 (a measurement build's default) compiles none. The compile and the pack are
#                     tools/ops/fast_checks_build.sh, the CPU check tiers' own (lane w503): the `release` tier compiled and
#                     stored the set of the same program inputs already, before the freeze, so here it is taken by its key
#                     (tools/ops/fast_check_sets.py) and nothing is compiled (SUMMARY: "reused for: <targets>")
#       CAPI_VERIFY_STRICT  1: the release's strict verify word (MOJOLEARN_VERIFY_STRICT=1: a lane that differs from its
#                     reference fails); unset (the default) a lenient build, where such a lane is record owed
#       CAPI_FORM     split (default) or single: the library form built and shipped. THE LINUX RELEASE SHIPS THE SPLIT
#                     LIBRARY (lane reuse-probe, 2026-12-11; Andrew decided 2026-12-11; changed-only AUDIT D2): a front
#                     libmojolearn_core<suffix> and its family units libmojolearn_unit_<unit><suffix> beside it, as the
#                     Apple build does (.github/workflows/apple-release-build.yml), so a release re-records only the
#                     units whose bytes changed (tools/release_changed.py: a single library's one compile holds every
#                     family and the version, so any change re-ran every lane). single builds the one-compile library
#                     of before, FOR COMPARISON ONLY (its wheels carry no units.json; a release never ships it: with
#                     CAPI_VERIFY=full, the release's build, this job refuses CAPI_FORM=single before building)
#       CAPI_RUNTIME_AS_SUPPLIED  1: AN EXPERIMENT BUILD, never released (tools/ops/runtime_supplied.py; default 0): pack
#                     and audit run with its switch, so the wheels hold the runtime libraries byte for byte as supplied.
#                     The libraries are the same ones (same store keys: nothing is compiled for it). With
#                     CAPI_VERIFY=full its CPU column takes no unit from a prior record and stores none.
#                     release: the same files in a release's wheels (runtime_supplied.py, `release`); everything else is
#                     as in any release, prior records by key included
#
# 1. one worktree of the sha, `pixi install`, the generated sources written ONCE (tools/ops/capi_build.sh then runs
#    with --no-generate);
# 2. every column x mode of the release (tools/ops/release_targets.py TARGETS: host and sm_89 identical; sm_75, sm_80
#    and gfx942 in each mode: eight libraries, NVIDIA's `fast` ones being PTX for every card) built as the split library
#    (CAPI_FORM=split, the default): each library's front and family units are separate compiles of one thread each
#    (AGENTS.md "Compiles", -j 1), side by side up to the box's memory inside tools/ops/capi_split.py (its MemoryGate).
#    THE LIBRARIES SIDE BY SIDE (2026-12-16; release build cpc1-0019 built its seven libraries one after another: mean
#    9.5 busy cores of 32, 9,902 s, each library peaking at 11-12 GiB of 238). They ran one after another because they
#    shared one directory, build/capi: its units.json (read, changed and written whole by each build), its peaks.tsv
#    and its per-unit logs (the same names in every column). Each library now has its OWN directory
#    (build/capi-<target>-<mode>: `lib_dir`), all are queued at once, and what the wheels' pack reads as one
#    (units.json) is merged after the builds (tools/ops/built_bytes.py merge-units). Each has a ledger entry of its
#    largest compile that its MemoryGate grows to what it runs, within the box's budget less every other entry (the
#    other libraries' and every other job's: split_est below; until lane w8-boxlock each reserved the whole budget,
#    which shut every other job out and deadlocked cpc1 on 2026-12-12), and the compiles of all the libraries together
#    stay under the box's cores (capi_split.py BoxLedger THE CORES ACROSS LIBRARY BUILDS).
#    BUILT LIBRARIES REUSED ACROSS JOBS (2026-12-16): each library is assembled by tools/ops/unit_store.py build from
#    the box's unit store ($CPU_CHECKS_HOME/unit-store unless MOJOLEARN_UNIT_STORE names another, or is set empty for
#    none; and R2 through MOJOLEARN_UNIT_STORE_URLS): a front or unit whose store key (its staged source closure, its
#    seam, the compiler pin, the flags, the target and mode, the build steps and environment, the box's linker and C
#    library) is the key of one an earlier job built is COPIED, not compiled; only the rest is compiled, and put. A
#    copied library passes the build's audits again on the copied bytes before it may ship (--audit-fetched: the PTX,
#    native-cubin, AMD and owned-host-math audits, the architecture read-back and the x86-64-v3 baseline; an audit
#    verdict is reused only by the same bytes, and a copy's runtime directory is repointed). SUMMARY.md states per
#    library how many units were reused and how many compiled.
#    CAPI_FORM=single: one unit per library, one compiler thread each, several at once as MEMORY admits them (the form
#    of before, into build/capi, no store);
# 3. each library copied into the results at once (it leaves the box with them: tools/box_persist_run.sh uploads the
#    results dir to R2);
# 4. tools/ops/capi_wheel.py pack --platform linux (mojolearn-core, mojolearn-nvidia, mojolearn-amd, the file-free
#    mojolearn) with the pixi environment's runtime libraries and patchelf, then `audit`, then `smoke` (the installed
#    wheels in a fresh venv: import mojolearn, python -m mojolearn verify --quick on the CPU column; the GPU columns are
#    smoked on the GPU boxes by tools/release_capi.py gate-nvidia / gate-amd).
#
# PARALLEL PLAN (AGENTS.md hard rules). CAPI_FORM=split (the default): the units are each library's front and family
# units (26 for the CPU column at round 8, peaks up to 14.5 GiB), separate compiles of one thread each, run side by side
# by tools/ops/capi_split.py as many as the box's memory and the shared ledger admit (its MemoryGate re-reads both at
# every admission; the CPU column's 26 units built in 1,928 s on 32 cores where the single library took 5,503 s on one); the
# libraries side by side too (step 2: up to 7 x 27 one-thread compiles wait on one ledger and one count of running
# compiles, so the workers are the box's cores while the memory admits them: at 11-12 GiB a compile's peak, 202 GiB
# of budget holds about 17 of the largest at once, more of the smaller ones, never more than the cores). A unit an
# earlier job built is copied, not compiled (step 2), so a build after a narrow change compiles few units.
# CAPI_FORM=single: the units are the libraries (up to 7: one host, three GPU targets x two modes),
# independent compiles of one root each. A unit is serial inside by the 2026-12-06 rule (-j 1: the default thread count
# produced wrong constants), so the cores are filled by running units side by side, as many as the memory admits: a
# full library peaked at 93 GiB (2026-12-08, handoff BEFORE_FIRST_COMPILE: host 93, gfx942 90+ when killed) against a
# 238 GiB cgroup limit, so two run at once on that pod and the busy cores are memory-bound (stated in SUMMARY.md with
# the measured peaks: each unit runs under /usr/bin/time -v and its peak goes to $BASE/peaks.tsv for the next job).
# Pack, audit and smoke are one short unit after the builds (seconds to minutes; serial by nature: one directory of
# wheels), parallel inside (tools/ops/capi_wheel.py).
# The Mojo adapter's smoke is no compile of this job: it links the CPU library built here (src/mojo_api/LINKING.md) and
# is built and run by the adapters' tests below, beside the other adapters, after this job has released the build lock.
#
# Results ($MOJOLEARN_RESULTS_DIR): SUMMARY.md (line 3: libraries: N built: N failed: N not run: N; line 4: result: green
# | red: ...), libs/ (the libraries), dist/ (the wheels and SHA256SUMS), audit.json, smoke/ (smoke.json, logs),
# install-checks/ (the release's build: tools/ops/install_checks.sh's results, its own SUMMARY line `install checks:`),
# native/ (the release's build: the native archives and NATIVE-SHA256SUMS; its SUMMARY line `native archives:`),
# logs/<unit>.log, time/<unit>.txt, busy_cores.txt. Exit 0 green, 1 red, 2 setup failure.
set -u
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
TOOLS="$(cd "$(dirname "$SELF")/../.." && pwd)"
BASE=${CPU_CHECKS_HOME:-/root/cpu-checks}
SRC=$BASE/src
SHA=${1:-${CAPI_SHA:-}}
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo "usage: capi_release_build_job.sh <40-hex sha> (or CAPI_SHA)" >&2; exit 2; }
# THE TARGETS ARE THE ONE LIST'S (tools/ops/release_targets.py TARGETS; lane w521, 2026-12-20): the CPU column and every
# Linux GPU target of it. A new architecture is a row there; nothing here names one.
TARGETS=${CAPI_TARGETS:-$(python3 "$TOOLS/tools/ops/release_targets.py" list --platform linux --host)}
[ -n "$TARGETS" ] || { echo "capi_release_build_job: no targets (tools/ops/release_targets.py list --platform linux --host failed)" >&2; exit 2; }
MODES=${CAPI_MODES:-identical,fast}
PACK=${CAPI_PACK:-1}
FORM=${CAPI_FORM:-split}
case "$FORM" in split|single) ;; *) echo "CAPI_FORM is split or single, got '$FORM'" >&2; exit 2 ;; esac
[ "$FORM" = single ] && [ "${CAPI_VERIFY:-quick}" = full ] \
    && { echo "REFUSING: CAPI_FORM=single with CAPI_VERIFY=full: the release ships the split library (header, CAPI_FORM)" >&2; exit 2; }
export PATH="/root/.pixi/bin:$PATH"
# lane w6-core: THE STRICT WORD (src/capi/tests/smoke_verify.h `verify_strict`, lean/Tests/Main.lean testVerify): every
# smoke or test this release run starts fails on a lane that DIFFERS from its reference (core_verify_column.sh fails on
# a MISMATCH in every mode); a development round counts such a lane as record owed.
# lane w19-core: the RELEASE's word only. CAPI_VERIFY_STRICT=1 (tools/cpu_central.sh build --strict, which
# tools/release_capi.py's release build passes) sets it; every other build (a measurement build, a light development
# build) is lenient: a stale verify reference is RECORD OWED there, never a failure (AGENTS.md RELEASE-ONLY WORK). It was
# exported for every build, so the light build reported the stale references as failures
if [ "${CAPI_VERIFY_STRICT:-0}" = 1 ]; then
    export MOJOLEARN_VERIFY_STRICT=1
else
    unset MOJOLEARN_VERIFY_STRICT
fi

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
# Ubuntu 22.04's llvm is 14, which cannot read a gfx942 code object (hip_contract.py MIN_LLVM): take LLVM 18's
# llvm-objdump from apt.llvm.org when the distribution's is too old (release build cpc1-0019 failed on it)
if ! python3 "$TOOLS/tools/ops/hip_contract.py" find-disassembler > /dev/null 2>&1; then
    { . /etc/os-release && codename=${VERSION_CODENAME:-jammy} \
        && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ca-certificates curl gnupg \
        && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor --yes -o /usr/share/keyrings/apt-llvm-org.gpg \
        && echo "deb [signed-by=/usr/share/keyrings/apt-llvm-org.gpg] http://apt.llvm.org/$codename/ llvm-toolchain-$codename-18 main" \
            > /etc/apt/sources.list.d/apt-llvm-org-18.list \
        && DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq llvm-18; } \
        >> "$RES/logs/apt-build-gates.log" 2>&1 || say "apt-get install llvm-18 from apt.llvm.org failed (read logs/apt-build-gates.log)"
fi
case "$TARGETS" in *gfx*)
    python3 "$TOOLS/tools/ops/hip_contract.py" find-disassembler > /dev/null 2>&1 \
        || { say "REFUSING: no llvm-objdump of LLVM 17 or newer with the amdgcn target for the AMD identical audit"; exit 2; } ;;
esac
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
# the runtime libraries as supplied (header, CAPI_RUNTIME_AS_SUPPLIED): the switch, by its one name, for pack and audit only
AS_SUPPLIED=${CAPI_RUNTIME_AS_SUPPLIED:-0}
supplied_env=()
case "$AS_SUPPLIED" in
    0) ;;
    1|release)
        word=$(python3 tools/ops/runtime_supplied.py switch) && [ -n "$word" ] \
            || { say "REFUSING: CAPI_RUNTIME_AS_SUPPLIED=$AS_SUPPLIED, but $SHA has no tools/ops/runtime_supplied.py"; exit 2; }
        supplied_env=(env "$word=$AS_SUPPLIED") ;;
    *) say "REFUSING: CAPI_RUNTIME_AS_SUPPLIED is 0, 1 or release, got '$AS_SUPPLIED'"; exit 2 ;;
esac
# the generated sources, once for every unit of this tree
{ sh tools/tokenizer/gen_unicode_table.sh && python3 tools/ops/embed_model_catalog.py && python3 tools/ops/embed_framework_tables.py && python3 tools/gen_archive_unicode.py; } > "$RES/logs/generate.log" 2>&1 \
    || { say "generated sources failed: $(tail -n 5 "$RES/logs/generate.log")"; exit 2; }

# ---- the units: capi-<target>-<mode>, estimate measured on this box (else 100 GiB: the 2026-12-08 peak was 93) ----
peak_of() {
    local v; v=$(awk -F'\t' -v c="$1" '$1 == c && $2 ~ /^[0-9]+$/ {a = b; b = d; d = $2} END {m = a; if (b > m) m = b; if (d > m) m = d; if (m > 0) print m}' "$BASE/peaks.tsv" 2> /dev/null)
    [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt 0 ] && echo "$v" || echo "$2"
}
#: each split library's measured unit peaks, kept on the box per target and mode for the next job's plan (a GPU column's
#: units are planned from their own last build, never from the CPU column's that happened to be built before them)
SPLIT_PEAKS="$BASE/split-peaks"
mkdir -p "$SPLIT_PEAKS"
# THE CARRIED MEASUREMENTS (lane w873, 2026-12-25; tools/ops/compile_sched.py THE CARRIED MEASUREMENT AND THE UNIT'S
# SHAPE): the box's one compile history, the check jobs' own, so each unit is reserved by its last measured compile at
# its present shape on whichever job measured it; a unit without one by the stated default (tools/ops/unit_store.py)
export MOJOLEARN_COMPILE_HISTORY="$BASE/compile_history.tsv"
# A SPLIT LIBRARY'S LEDGER ESTIMATE (lane w8-boxlock, 2026-12-12). It was the whole budget ($BUDGET_KB): on cpc1 one sm_89
# library asked 212.5 GB as ONE unit, which no other job's 37.5 GiB could stand beside (the deadlock of that day), while
# its compiles peak at about 12.6 GB each (peaks.tsv capi-split-host). Now the estimate is what the library needs to
# start: its largest unit compile, measured for that target and mode ($SPLIT_PEAKS/<t>_<m>.tsv, the largest peak_gib of
# its last build), else the largest compile of the target's last split builds on this box (peaks.tsv capi-split-<t>,
# /usr/bin/time's peak of the build: its largest compile), else 10 GiB, and never above that (split_est).
# Its compiles beyond the first are admitted by capi_split.py's MemoryGate within the box's budget less every other
# ledger entry and reservation, and it rewrites its entry to what it runs (tools/ops/box_mem_sched.sh UNIT MEMORY THAT
# GROWS), so the other jobs see the memory it really holds.
split_est() {  # <target> <mode>: kB
    local v
    v=$(awk -F'\t' 'NR > 1 && $3 + 0 > m {m = $3 + 0} END {if (m > 0) printf "%d", m * 1048576}' "$SPLIT_PEAKS/$1_$2.tsv" 2> /dev/null)
    [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt 0 ] || v=$(peak_of "capi-split-$1" $(( 10 * GIB )))
    # A START RESERVATION, NEVER A STALE LARGE ONE (lane w873; tools/ops/cpu_box_checks_job.sh start_est): the entry
    # grows to what the build's compiles reserve and never falls below this, so a figure of an older cut of a unit
    # (58 GiB for one that now peaks at 9.5) would be held for the library's whole build
    [ "$v" -le $(( 10 * GIB )) ] || v=$(( 10 * GIB ))
    echo "$v"
}
QUEUE=()
UNITS=()
# BUILT LIBRARIES REUSED ACROSS JOBS (header, step 2): the box's unit store, unless the caller named one (or none)
[ "$FORM" != split ] || export MOJOLEARN_UNIT_STORE="${MOJOLEARN_UNIT_STORE-$BASE/unit-store}"
lib_dir() {  # <target> <mode>: that library's own build directory (THE LIBRARIES SIDE BY SIDE; single: the one of before)
    [ "$FORM" = split ] && echo "build/capi-$1-$2" || echo "build/capi"
}
IFS=, read -ra TS <<< "$TARGETS"
IFS=, read -ra MS <<< "$MODES"
for t in "${TS[@]}"; do
    # THE MODES OF EACH TARGET (tools/ops/release_targets.py TARGETS, the one list the wheels' audit also holds; a
    # target that is not in it is refused here): the CPU column and sm_89 are identical only (NVIDIA's `fast` libraries
    # are the PTX ones: sm_80's PTX is the sm_89 fast set's module for module, and the driver compiles it for the card
    # it is on)
    T_MODES=$(python3 "$TOOLS/tools/ops/release_targets.py" modes "$t") \
        || { say "unknown target $t ($(python3 "$TOOLS/tools/ops/release_targets.py" list --platform linux --host))"; exit 2; }
    for m in "${MS[@]}"; do
        case "$m" in identical|fast) ;; *) say "unknown mode $m"; exit 2 ;; esac
        case ",$T_MODES," in *",$m,"*) ;; *) continue ;; esac
        u="capi-$t-$m"
        UNITS+=("$u")
        # every library compiles the core: a `lock` unit (tools/ops/box_mem_sched.sh THE BUILD LOCK)
        # (split: every library queued at once, THE LIBRARIES SIDE BY SIDE; each with the estimate of its largest compile)
        if [ "$FORM" = split ]; then
            QUEUE+=("$u	capi-split-$t	$(split_est "$t" "$m")	lock")
        else
            QUEUE+=("$u	capi-$t	$(peak_of "capi-$t" $(( 100 * GIB )))	lock")
        fi
    done
done
# THE FAST CHECKS' PROGRAMS (header, CAPI_FAST_CHECKS): one unit per fast GPU target, queued with the libraries (they
# compile the core: `lock` units; their compiles side by side within the same ledger). They need no library to compile
FAST_CHECKS=(); FAST_WHY=""
FAST_TARGETS=$(python3 "$TOOLS/tools/ops/release_targets.py" fast-gate) || { say "release_targets.py fast-gate failed"; exit 2; }
if [ "${CAPI_FAST_CHECKS:-$([ "${CAPI_VERIFY:-quick}" = full ] && echo 1 || echo 0)}" = 1 ]; then
    for t in "${TS[@]}"; do
        # (tools/ops/check_tiers.py FAST_TARGETS = release_targets.py GATE: each rented vendor's ONE fast library, the
        # one its gate machine runs the fast checks beside; NVIDIA's is sm_80's, run by the L40S's gate. Another fast
        # target of a vendor, sm_75's, gets no programs: more targets add no checks)
        case ",$FAST_TARGETS," in *",$t,"*) case "$MODES" in *fast*) FAST_CHECKS+=("$t") ;; esac ;; esac
    done
    if [ ${#FAST_CHECKS[@]} -gt 0 ] \
            && ! python3 tools/ops/check_tiers.py fast --out "$RES/fast-checks" > "$RES/logs/fast-select.log" 2>&1; then
        FAST_WHY="the fast checks could not be selected: $(tail -n 1 "$RES/logs/fast-select.log" | cut -c1-200)"; FAST_CHECKS=()
    fi
    say "$(grep -m 1 '^FAST CHECKS: ' "$RES/logs/fast-select.log" 2> /dev/null || echo "${FAST_WHY:-no fast GPU target in this job: no fast check is built}")"
    for t in ${FAST_CHECKS[@]+"${FAST_CHECKS[@]}"}; do QUEUE+=("fastchecks-$t	fastchecks	$(peak_of fastchecks $(( 24 * GIB )))	lock"); done
fi
libname() {  # <target> <mode>
    [ "$1" = host ] && echo "libmojolearn_core.so" || echo "libmojolearn_core_$1_$2.so"
}
unit_files() {  # <target> <mode>: the family units of that column's front in its build directory (CAPI_FORM=split)
    # libmojolearn_unit_<unit><suffix>, <suffix> the front's name after libmojolearn_core (".so" for the CPU column,
    # "_<target>_<mode>.so" for a GPU one); a unit's own name has no '_' (tools/ops/capi_split.py refuses one)
    local suffix f b d
    [ "$1" = host ] && suffix=".so" || suffix="_$1_$2.so"
    d=$(lib_dir "$1" "$2")
    for f in "$d"/libmojolearn_unit_*"$suffix"; do
        [ -f "$f" ] || continue
        b=$(basename "$f")
        [[ "$b" =~ ^libmojolearn_unit_[a-z]+${suffix//./\\.}$ ]] && echo "$f"
    done
}
run_fast_checks() {  # <target>: the cover's programs for it (THE FAST CHECKS' PROGRAMS above), packed for the gate
    # ONE IMPLEMENTATION (lane w503, 2026-12-18; tools/ops/fast_checks_build.sh): the compile and the pack the CPU check
    # tiers run before the freeze. A set a CPU tier packed from the same program inputs (the box's store,
    # $BASE/fast-check-sets, keyed by every cover check's program inputs, the machinery that compiles them, the target,
    # the cover, the flags and the compiler, never the commit: tools/ops/fast_check_sets.py; its `commit` member stamped
    # with this commit) is taken and nothing is compiled ("FAST CHECKS <target>: reused"); otherwise the
    # programs compile here as before, each still reused across commits from the program cache (NC_TS_CACHE). Removed
    # here: the inline copy of that compile and pack
    local t=$1
    rm -f "$RES/rc/fastchecks-$t"
    (
        build=(env FC_SHA="$SHA" FC_LIST="$RES/fast-checks/fast-run.txt" FC_OUT="$RES/fast-checks" FC_BIN="$WT/bin-fast-$t"
               FC_LIB_DIR="$WT/$(lib_dir "$t" fast)" FC_SETS="${FC_SETS-$BASE/fast-check-sets}" FC_JOB="$TAG"
               NC_TS_CACHE="${NC_TS_CACHE-$BASE/ts-cache}" NC_TS_UPLOADS="$RES/ts-uploads" bash tools/ops/fast_checks_build.sh "$t")
        # (audit w679a: EACH PROGRAM BY ITS KEY FROM R2 TOO. tools/nvidia_central.sh stages this job the program cache's R2
        # map, NC_TS_URLS, as it does the CPU tiers', and fast_checks_build.sh passes it through: a program no set and no
        # box cache holds is taken from R2 by its key, and each one compiled here is put into this job's inbox and
        # recorded under ts-uploads/ for the Mac's promote, tools/box_persist.py)
        if [ -x /usr/bin/time ]; then /usr/bin/time -v -o "$RES/time/fastchecks-$t.txt" "${build[@]}"; else "${build[@]}"; fi
        echo $? > "$RES/rc/fastchecks-$t"
    ) > "$RES/logs/fastchecks-$t.log" 2>&1 < /dev/null 7>&- 8>&- 9>&- &
    UNIT_PID=$!
}
run_unit() {
    local name=$1 rest t m
    case "$name" in fastchecks-*) run_fast_checks "${name#fastchecks-}"; return ;; esac
    rest=${name#capi-}; t=${rest%-*}; m=${rest##*-}
    rm -f "$RES/rc/$name"
    (
        ulimit -s unlimited 2> /dev/null   # the GPU targets' compile needs it (2026-12-08 handoff)
        d=$(lib_dir "$t" "$m")
        if [ "$FORM" = split ]; then
            mkdir -p "$d"
            # this library's own measured unit peaks of its last build on the box plan this build (capi_split.py reads
            # its out directory's peaks.tsv first; a build of chosen units keeps the other units' rows of it)
            [ -s "$SPLIT_PEAKS/${t}_$m.tsv" ] && [ ! -s "$d/peaks.tsv" ] && cp -p "$SPLIT_PEAKS/${t}_$m.tsv" "$d/peaks.tsv"
            # BUILT LIBRARIES REUSED ACROSS JOBS (header): fetched by store key, the rest compiled (capi_build.sh
            # --split --out-dir, chosen units) and put; the fetched ones audited again on the placed bytes
            build=(python3 tools/ops/unit_store.py build --target "$t" --mode "$m" --out-dir "$d" --no-generate --audit-fetched)
        else
            build=(bash tools/ops/capi_build.sh --target "$t" --mode "$m" --no-generate)
        fi
        if [ -x /usr/bin/time ]; then
            /usr/bin/time -v -o "$RES/time/$name.txt" env MOJOLEARN_COMPILE_JOBS=1 "${build[@]}"
        else
            env MOJOLEARN_COMPILE_JOBS=1 "${build[@]}"
        fi
        rc=$?
        # a split library's measured unit peaks: kept per target and mode for the next job, and with the results
        if [ "$FORM" = split ] && [ -s "$d/peaks.tsv" ]; then
            cp -p "$d/peaks.tsv" "$RES/logs/split-peaks-${t}_$m.tsv"
            [ "$rc" = 0 ] && cp -p "$d/peaks.tsv" "$SPLIT_PEAKS/${t}_$m.tsv"
        fi
        # the library leaves the box with the results, at once: the front and (split) its units
        [ "$rc" = 0 ] && { cp -p "$d/$(libname "$t" "$m")" "$RES/libs/" || rc=3; }
        if [ "$rc" = 0 ] && [ "$FORM" = split ]; then
            n=0
            while IFS= read -r f; do cp -p "$f" "$RES/libs/" || rc=3; n=$(( n + 1 )); done < <(unit_files "$t" "$m")
            [ "$n" -gt 0 ] || { echo "capi_release_build_job: no family unit of $(libname "$t" "$m") in $d"; rc=3; }
        fi
        # its verify reuse keys travel with it (audit cicd-eval: capi_build.sh writes them, unit_store.py for a library
        # assembled from the store; core_verify_column.sh --reuse-unchanged takes a verdict only through them); a
        # missing file only makes the library not reusable
        [ "$rc" = 0 ] && [ -f "$d/$(libname "$t" "$m" | sed 's/\.so$//').unit-keys.json" ] \
            && cp -p "$d/$(libname "$t" "$m" | sed 's/\.so$//').unit-keys.json" "$RES/libs/"
        echo $rc > "$RES/rc/$name"
    ) > "$RES/logs/$name.log" 2>&1 < /dev/null 7>&- 8>&- 9>&- &
    UNIT_PID=$!
}
. "$TOOLS/tools/ops/box_mem_sched.sh"
SCHED_HOME=$BASE; SCHED_TAG=$TAG; BUSY_FILE="$RES/busy_cores.txt"
SAMPLER=$(busy_sampler "$BUSY_FILE" 60)
if [ "$FORM" = split ]; then
    say "PARALLEL PLAN: ${#QUEUE[@]} split libraries side by side, each in its own directory; every front and unit a" \
        "one-thread compile, as many at once over all the libraries as the $CORES cores and the memory admit (one ledger," \
        "budget $(( BUDGET_KB / GIB )) GiB; tools/ops/capi_split.py MemoryGate, BoxLedger); units an earlier job built are" \
        "copied from ${MOJOLEARN_UNIT_STORE:-no directory store}$([ -n "${MOJOLEARN_UNIT_STORE_URLS:-}" ] && echo ' and R2'), not compiled; then pack, audit, smoke"
else
    say "PARALLEL PLAN: ${#QUEUE[@]} libraries, one compiler thread each, side by side as memory admits (estimates per unit" \
        "from this box's peaks.tsv, else 100 GiB) within $(( BUDGET_KB / GIB )) GiB; $CORES cores; then pack, audit, smoke"
fi
# ONE BUILD JOB AT A TIME ON THE BOX (lane cicd-eval, 2026-12-10): `mojo build` segfaulted (rc=139) on different units
# in two builds that ran beside other build jobs on cpc1 and not in a build alone (WAITING_ON 0e). Every library is a
# `lock` unit: the scheduler starts it only while this job holds $BASE/build.lock, taken in the same decision as its
# memory, and releases the lock when this job's last library ends (the libraries side by side under the one lock, as
# memory admits). This job no longer takes the lock before the scheduler: it held it while its library waited
# for memory another job's waiting compiles had reserved, and those waited for the lock (cpc1, 2026-12-12, 1 h 40 min
# idle; lane w8-boxlock, tools/ops/build_lock_lib.sh THE ORDER). A library that waited BUILD_LOCK_WAIT seconds for the
# lock, or that the scheduler ended on a DEADLOCK, is red with the reason (rc 75 / 76).
BUILD_LOCK_WHO="capi_release_build_job $TAG"
# A COMPILER CRASH BESIDE THE OTHER LIBRARIES (audit of 2026-12-16). What is known (docs/plans/WAITING_ON_2026-12-09.md
# 0e): the crashes of 2026-12-10 were in two builds that ran beside OTHER build jobs (other worktrees, other
# toolchain environments); one build alone, its units side by side, had none; the cause was never found. The build
# lock above keeps other jobs out. This job's own libraries side by side (one worktree, one toolchain, seven columns)
# have never been run, so whether they can crash each other is not known. No count of libraries is fixed on that
# doubt (the cores are paid for: AGENTS.md hard rules). Instead the job is made safe against it: a library whose
# build failed with a front or unit compile ended by signal 11 (its line `capi_split: <unit> rc=139`, or rc=-11) is
# built ONCE more, after every other library of this job has ended, with no other library running. The units of it
# that built and passed the first time are in the unit store (unit_store.py A RED BUILD KEEPS WHAT BUILT) and are
# copied; the crashed ones are compiled. The first log is kept (logs/<library>.crashed.log) and SUMMARY.md names the
# library and its crashed units whatever the second build does, so the crash is reported, never hidden. A library
# that fails without such a line, or fails again, is red as before.
declare -A CRASH_RETRIED=()
CRASH_RETRY=()
crashed_units() {  # <library unit>: the fronts and units of its build whose compile ended by signal 11, on one line
    grep -a -E '^capi_split: +[a-z]+ +rc=(139|-11) ' "$RES/logs/$1.log" 2> /dev/null | awk '{printf "%s ", $2}'
}
crash_note() {  # <library unit>: its SUMMARY words when it was built once more after a crash, else nothing
    [ -n "${CRASH_RETRIED[$1]:-}" ] || return 0
    echo "; COMPILER CRASH (signal 11) in ${CRASH_RETRIED[$1]% } while other libraries were building: built once more with no other library running (logs/$1.crashed.log)"
}
sched_on_done() {  # <name> <rc>: a split library that failed on a compiler crash waits for its one build alone
    local name=$1 rc=$2 who
    [ "$FORM" = split ] && [ "$rc" != 0 ] && [ "$rc" != none ] && [ -z "${CRASH_RETRIED[$name]:-}" ] || return 0
    who=$(crashed_units "$name")
    [ -n "$who" ] || return 0
    CRASH_RETRIED[$name]=$who
    cp -p "$RES/logs/$name.log" "$RES/logs/$name.crashed.log" 2> /dev/null
    CRASH_RETRY+=("$name")
    say "COMPILER CRASH in $name (signal 11: ${who% }; rc $rc): it is built once more when no other library of this job runs"
}
sched_on_tick() {  # one crashed library at a time, only when nothing of this job runs or waits
    [ ${#CRASH_RETRY[@]} -gt 0 ] && [ ${#SCHED_PID[@]} -eq 0 ] && [ ${#QUEUE[@]} -eq 0 ] || return 0
    local name=${CRASH_RETRY[0]} rest t m
    CRASH_RETRY=("${CRASH_RETRY[@]:1}")
    rest=${name#capi-}; t=${rest%-*}; m=${rest##*-}
    unset "SCHED_SINCE[$name]"
    rm -f "$RES/rc/$name"
    sched_front "$name	capi-split-$t	$(split_est "$t" "$m")	lock"
    say "building $name once more, alone (its first log: logs/$name.crashed.log)"
}
sched_loop
kill "$SAMPLER" 2> /dev/null

# THE UNIT STORE (tools/ops/unit_store.py; lane w101-unit-store, 2026-12-14): each library's own build step (run_unit,
# unit_store.py build) fetched what the stores held and PUT what it compiled, by store key: into the box's directory
# store, and into R2 through MOJOLEARN_UNIT_STORE_URLS (the map tools/ops/unit_store_mint.sh mints at submit for this
# job), so a GPU pod submitted after this job's results are fetched (tools/box_persist.py fetch promotes the uploads)
# fetches its units instead of compiling them. A red library's units that built and passed are put too (unit_store.py
# A RED BUILD KEEPS WHAT BUILT). One line per library here; each library's reuse is in SUMMARY.md.
# (Removed 2026-12-16: the separate `unit_store.py put` of every green library after the builds; the build step puts.)
reuse_of() {  # <unit>: "R reused from the store, C compiled of N" of that library's build, from its log
    local line
    line=$(grep -a '^unit_store: .*: libraries [0-9]*: fetched ' "$RES/logs/$1.log" 2> /dev/null | tail -n 1)
    if [ -n "$line" ]; then
        sed -E 's/^unit_store: [^:]*: libraries ([0-9]+): fetched ([0-9]+) .*, built ([0-9]+) .*/\2 reused from the store, \3 compiled of \1/' <<< "$line"
        return
    fi
    line=$(grep -a '^unit_store: .*: fetched [0-9]*, the build of ' "$RES/logs/$1.log" 2> /dev/null | tail -n 1)
    if [ -n "$line" ]; then sed -E 's/^unit_store: [^:]*: fetched ([0-9]+), (the build of .* failed) .*/\1 reused from the store, \2/' <<< "$line" | cut -c1-200
    else echo "no store used: every unit compiled here"; fi
}
if [ "$FORM" = split ]; then
    for u in "${UNITS[@]}"; do
        [ -s "$RES/logs/$u.log" ] && say "unit store: $u: $(reuse_of "$u")"
    done
fi

# THE COMPILATION BOARD of this job's split libraries (tools/ops/compile_board.py, lane w57-board): one build per
# column, read from each library's own log (its unit lines carry each library's bytes; no --build directory: each
# library has its own); stored with the results (compile-board/compile_board.tsv and .md). A record of the builds,
# never a gate: it fails soft. Under a second, nothing compiled
if [ "$FORM" = split ]; then
    board_logs=()
    for f in "$RES"/logs/capi-*.log; do [ -s "$f" ] && board_logs+=(--log "$f"); done
    [ ${#board_logs[@]} -eq 0 ] || python3 "$TOOLS/tools/ops/compile_board.py" board "${board_logs[@]}" \
        --reach tools/ops/core_reach_budget.tsv --sha "$SHA" --host "$(hostname), $CORES cores, $(( TOTAL_KB / GIB )) GiB" --out "$RES/compile-board" \
        > "$RES/logs/compile-board.log" 2>&1 || say "the compilation board was not written (logs/compile-board.log)"
fi

for t in "$RES"/time/*.txt; do
    [ -f "$t" ] || continue
    name=$(basename "$t" .txt); kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$t")
    [[ "$kb" =~ ^[0-9]+$ ]] || continue
    # (a split library's peak is its largest compile's, not the build's sum: kept apart from the single library's
    # estimates under capi-split-<target>, never read back as one)
    case "$name" in fastchecks-*) printf 'fastchecks\t%s\n' "$kb"; continue ;; esac
    rest=${name#capi-}; printf 'capi-%s%s\t%s\n' "$([ "$FORM" = split ] && echo split-)" "${rest%-*}" "$kb"
done > "$RES/peaks.tsv"
( flock 9; cat "$RES/peaks.tsv" >> "$BASE/peaks.tsv" ) 9> "$BASE/peaks.lock"
# (the history leaves the box with the results, so `up` of the next box restores it: tools/cpu_central.sh restore_pick)
[ ! -s "$MOJOLEARN_COMPILE_HISTORY" ] || { cp "$MOJOLEARN_COMPILE_HISTORY" "$RES/compile_history.tsv" && echo 'compile_history.tsv' >> "$RES/persist-keep.txt"; }

BUILT=0; FAILED=0; NOTRUN=0; LINES=()
for u in "${UNITS[@]}"; do
    rc=$(cat "$RES/rc/$u" 2> /dev/null || echo none)
    case "$rc" in
        # (split: how many of its front and units an earlier job had built, and how many were compiled here; reuse_of)
        0) BUILT=$(( BUILT + 1 )); LINES+=("- $u: built ($(awk -F': *' '/Maximum resident set size/ {printf "%.0f GiB peak", $2 / 1048576}' "$RES/time/$u.txt" 2> /dev/null)$([ "$FORM" = split ] && echo "; units: $(reuse_of "$u")")$(crash_note "$u"))") ;;
        none)NOTRUN=$(( NOTRUN + 1 )); LINES+=("- $u: not run ($(cat "$RES/notrun/$u" 2> /dev/null || echo 'the job ended first'))") ;;
        # (rc 75 / 76: the scheduler ended it unstarted, no build lock or a DEADLOCK; its reason is in notrun/)
        # (rc 6: a library placed from the unit store did not pass the build's audits, unit_store.py --audit-fetched)
        *) FAILED=$(( FAILED + 1 )); LINES+=("- $u (rc $rc): $({ [ -s "$RES/notrun/$u" ] && head -c 400 "$RES/notrun/$u"; } || grep -m 1 -a -E ' error: |REFUSING: ' "$RES/logs/$u.log" | cut -c1-220)$([ "$FORM" = split ] && echo "; units: $(reuse_of "$u")")$(crash_note "$u")") ;;
    esac
done
# (the crash is said on its own line too, green or red: it is a finding for Modular and for the next job's plan)
[ ${#CRASH_RETRIED[@]} -eq 0 ] || LINES+=("- COMPILER CRASHES: ${#CRASH_RETRIED[@]} of ${#UNITS[@]} libraries had a compile ended by signal 11 while the libraries were building side by side, and were built once more alone (A COMPILER CRASH BESIDE THE OTHER LIBRARIES in tools/ops/capi_release_build_job.sh; logs/*.crashed.log)")

# the library choice, built once here into the results (each library's build also builds it into its own directory; the
# units ran side by side, so the copy the wheels take is this one, made after all of them)
cc -O2 -shared -fPIC -o "$RES/libs/libmojolearn_select.so" adapters/select/mojolearn_select.c -ldl \
    > "$RES/logs/select.log" 2>&1 || { FAILED=$(( FAILED + 1 )); LINES+=("- libmojolearn_select: $(head -n 3 "$RES/logs/select.log" | tr '\n' ' ')"); }
# and its program form from the same file (tools/ops/capi_wheel.py SELECT_PROGRAM: the core wheel and the native archive
# carry it for the adapters that link the core when they are built, which run it to choose the library)
cc -O2 -DMOJOLEARN_SELECT_MAIN -o "$RES/libs/mojolearn_select" adapters/select/mojolearn_select.c -ldl \
    >> "$RES/logs/select.log" 2>&1 || { FAILED=$(( FAILED + 1 )); LINES+=("- mojolearn_select: $(tail -n 3 "$RES/logs/select.log" | tr '\n' ' ')"); }
# THE NATIVE COMMAND LINE (tools/ops/cli_program.py: src/cli/, one small Mojo program, a minute or two, serial by
# nature), which the core wheel and the native archive carry beside the libraries: made here, in the package step, and
# only when this job packs, into a directory of its own (libs/ stays the libraries); no library's build or key reads it.
# The pack is given it (--part command-line) and the audit told to find it (--require)
[ "$PACK" != 1 ] || python3 tools/ops/cli_program.py build --out "$RES/command-line" > "$RES/logs/command-line.log" 2>&1 \
    || { FAILED=$(( FAILED + 1 )); LINES+=("- mojolearn (the native command line): $(grep -m 1 -a -E ' error: |REFUSING: |cli_program: ' "$RES/logs/command-line.log" | cut -c1-220) (logs/command-line.log)"); }
# the owned host math the identical libraries were staged against (each identical library's build built it into its own
# directory from the one source, tools/ops/portable_math/, written by an atomic rename): it ships beside them
# (tools/ops/capi_wheel.py pack). Taken from the first library's directory that holds it, the CPU column's first (before,
# the copy the last build to finish left in the one directory). Another directory's copy of other bytes is named in
# SUMMARY.md (one C source, one compiler, one box: they are expected equal; pack audits the one that ships)
MATH_FROM=""; MATH_DIFFER=""
for u in "${UNITS[@]}"; do
    rest=${u#capi-}; d=$(lib_dir "${rest%-*}" "${rest##*-}")
    [ -f "$d/libMojolearnMath.so" ] || continue
    if [ -z "$MATH_FROM" ]; then MATH_FROM="$d/libMojolearnMath.so"
    elif ! cmp -s "$MATH_FROM" "$d/libMojolearnMath.so"; then MATH_DIFFER="$MATH_DIFFER $d"; fi
done
[ -z "$MATH_DIFFER" ] || LINES+=("- libMojolearnMath.so: NOTE: the copies in$MATH_DIFFER are not the bytes of $MATH_FROM, which ships (one source, one compiler: tools/ops/host_math.py helper)")
if [ -n "$MATH_FROM" ]; then
    cp -p "$MATH_FROM" "$RES/libs/" 2> "$RES/logs/host-math-helper.log" \
        || { FAILED=$(( FAILED + 1 )); LINES+=("- libMojolearnMath.so: copy failed (logs/host-math-helper.log)"); }
elif [ "$PACK" = 1 ]; then
    FAILED=$(( FAILED + 1 )); LINES+=("- libMojolearnMath.so: in no library's build directory (no identical library staged it; tools/ops/host_math.py)")
fi
# THE SPLIT BUILD's units.json (CAPI_FORM=split): every front's unit rows and record, MERGED from the libraries' own
# directories after all of them (tools/ops/built_bytes.py merge-units; before, the one build/capi/units.json every
# build read and wrote whole, which is why the libraries ran one after another); pack keeps its rows' fields and
# writes the shipped bytes' digests (tools/ops/capi_wheel.py pack)
if [ "$FORM" = split ] && [ "$FAILED" = 0 ] && [ "$NOTRUN" = 0 ]; then
    unit_dirs=()
    for u in "${UNITS[@]}"; do rest=${u#capi-}; unit_dirs+=("$(lib_dir "${rest%-*}" "${rest##*-}")"); done
    python3 tools/ops/built_bytes.py merge-units --out "$RES/libs/units.json" "${unit_dirs[@]}" > "$RES/logs/units-json.log" 2>&1 \
        && ! grep -q 'left out' "$RES/logs/units-json.log" \
        || { FAILED=$(( FAILED + 1 )); LINES+=("- units.json: not merged from every library's directory (logs/units-json.log: $(tail -n 1 "$RES/logs/units-json.log" | cut -c1-160))"); }
fi
PACK_RESULT="not run (CAPI_PACK=0)"
if [ "$PACK" = 1 ]; then
    if [ "$FAILED" -gt 0 ] || [ "$NOTRUN" -gt 0 ]; then
        PACK_RESULT="not run: $FAILED libraries failed and $NOTRUN were not run"
    else
        python3 -m venv "$BASE/patchelf-venv" > "$RES/logs/patchelf.log" 2>&1 && "$BASE/patchelf-venv/bin/pip" install -q patchelf >> "$RES/logs/patchelf.log" 2>&1
        PATCHELF="$BASE/patchelf-venv/bin/patchelf"
        if ${supplied_env[@]+"${supplied_env[@]}"} python3 tools/ops/capi_wheel.py pack --platform linux --libs "$RES/libs" --out "$RES/dist" --modes "$MODES" \
                --part "command-line=$RES/command-line/mojolearn" \
                --runtime-dir "$ENV_DIR/lib" --patchelf "$PATCHELF" ${CAPI_VERSION:+--version "$CAPI_VERSION"} > "$RES/logs/pack.log" 2>&1; then
            # THE WHEEL SIZES (tools/ops/wheel_sizes.py: a listing of the packed wheels, seconds), compared with this box's last
            # build and kept for its next; a report: no limit is given, and a listing that fails is a SUMMARY line, never red
            echo 'wheel-sizes/*' >> "$RES/persist-keep.txt"
            if python3 tools/ops/wheel_sizes.py "$RES"/dist/*.whl --out "$RES/wheel-sizes" --previous "$BASE/wheel-sizes" > "$RES/logs/wheel-sizes.log" 2>&1; then
                cat "$RES/logs/wheel-sizes.log"; mkdir -p "$BASE/wheel-sizes" && cp "$RES"/wheel-sizes/* "$BASE/wheel-sizes/"
            else LINES+=("- wheel sizes: not listed: $(tail -n 1 "$RES/logs/wheel-sizes.log" | cut -c1-200) (logs/wheel-sizes.log)"); fi
            if ${supplied_env[@]+"${supplied_env[@]}"} python3 tools/ops/capi_wheel.py audit "$RES"/dist/*.whl --json "$RES/audit.json" --require command-line ${CAPI_VERSION:+--version "$CAPI_VERSION"} > "$RES/logs/audit.log" 2>&1; then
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
                    if [ "${CAPI_RECORD_ALL:-0}" != 1 ] && [ "$AS_SUPPLIED" != 1 ]; then
                        while IFS= read -r p; do [ -n "$p" ] && reuse+=(--reuse-unchanged "$p"); done \
                            < <(python3 tools/column_records.py priors --column cpu 2>> "$RES/logs/cpu-column.priors.log")
                    fi
                    # THE PACKAGED VERIFY MODELS OF THE SHIPPED CORE WHEEL (audit w525a): its mojolearn/models/ files,
                    # unpacked beside the libraries ($CV/models, as the package lays them out), handed to the column
                    # (--models-dir) so the three pretrained-network tests run on the shipped files; none there fails
                    # the column (core_verify_column.sh refuses a models directory without every file a test names)
                    rm -rf "$CV/models"; mkdir -p "$CV/models"
                    if python3 tools/release_core_columns.py unpack --wheels "$RES/dist" --match 'mojolearn_core-*.whl' \
                            --out "$CV/lib" --keys-from "$RES/dist/unit-keys" > "$RES/logs/cpu-column-unpack.log" 2>&1 \
                        && python3 -c 'import glob, os, sys, zipfile
wheels = sorted(glob.glob(os.path.join(sys.argv[1], "mojolearn_core-*.whl")))
if len(wheels) != 1:
    sys.exit("the core wheel: %d files mojolearn_core-*.whl in %s" % (len(wheels), sys.argv[1]))
n = 0
with zipfile.ZipFile(wheels[0]) as z:
    for i in z.infolist():
        if i.filename.startswith("mojolearn/models/") and not i.is_dir():
            with open(os.path.join(sys.argv[2], os.path.basename(i.filename)), "wb") as f:
                f.write(z.read(i))
            n += 1
print("the packaged verify models: %d files of %s -> %s" % (n, os.path.basename(wheels[0]), sys.argv[2]))' \
                            "$RES/dist" "$CV/models" >> "$RES/logs/cpu-column-unpack.log" 2>&1; then
                        # --version-probe (lane reuse-probe): the units that ran run once more with only the version
                        # word changed; the fact (which lanes' digests cover the version) goes into the column's
                        # record, kept with the release's records, and lets the next release take version-free units
                        PYTHON="$ENV_DIR/bin/python3" bash tools/ops/core_verify_column.sh --target host --mode identical \
                            --allow-owed --version-probe --lib-dir "$CV/lib" --models-dir "$CV/models" \
                            ${reuse[@]+"${reuse[@]}"} "$CV/cpu" > "$RES/logs/cpu-column.log" 2>&1
                        CRC=$?
                        # this box's record of the column and, when the job holds the R2 map (CORE_RECORDS_R2 names its
                        # 0600 file: tools/cpu_central.sh build --records-r2) and the column is green, the record put in
                        # R2 for the next box of the version (tools/column_records.py: never over other bytes)
                        # (never an experiment build's: its record is no prior of anything)
                        [ "$AS_SUPPLIED" = 1 ] \
                            || python3 tools/column_records.py store "$CV/cpu" --column cpu --rc "$CRC" >> "$RES/logs/cpu-column.log" 2>&1
                    else
                        CRC=2
                    fi
                    rm -rf "$CV/lib" "$CV/models"   # the shipped libraries and models are in the wheels; the evidence stays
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
        # (the Mojo adapter's unit links this library and runs its smoke, beside the other adapters)
        # (over the CPU library's own build directory: the front, its units, the helper, the library choice and
        # columns.json of that one column, which is the one a CPU box chooses)
        MOJOLEARN_RESULTS_DIR="$RES/adapters" AT_LIB_DIR="$PWD/$(lib_dir host identical)" AT_RUNTIME_LIB_DIR="$ENV_DIR/lib" \
            AT_BLOCKING="${CAPI_ADAPTER_BLOCKING:-0}" bash tools/ops/adapter_tests_job.sh > "$RES/logs/adapter-tests.log" 2>&1
        arc=$?
        ADAPTER_RESULT="$(sed -n 3p "$RES/adapters/SUMMARY.md" 2> /dev/null); $(sed -n 4p "$RES/adapters/SUMMARY.md" 2> /dev/null) (rc $arc; adapters/SUMMARY.md)"
        [ "${CAPI_ADAPTER_BLOCKING:-0}" = 1 ] && [ "$arc" != 0 ] && { FAILED=$(( FAILED + 1 )); LINES+=("- adapter tests: $ADAPTER_RESULT"); }
    else
        ADAPTER_RESULT="not run: the CPU library (capi-host-identical) was not built"
    fi
fi
printf '%s\n' 'adapters/SUMMARY.md' 'adapters/logs/*' >> "$RES/persist-keep.txt"
# THE NATIVE ARCHIVES (docs/release/HOMEBREW.md; tools/ops/native_archive.py archive): by the release's build (CAPI_VERIFY=full;
# CAPI_NATIVE=0 or 1 overrides), once the wheels are packed, audited and smoked green, each wheel that carries libraries
# REPACKAGED, never rebuilt: native/mojolearn-<version>-<tag>.tar.gz (the core wheel's library files byte for byte, the
# headers of this commit, the licence, VERSION, SHA256SUMS) and one archive per vendor wheel, with
# native/NATIVE-SHA256SUMS; they leave the box with the results (tools/release_capi.py build-linux takes them to the
# candidate). Serial by nature at this level (one call); the archives are written side by side inside it. A release
# build whose archives fail is red: the release ships them.
NATIVE_RESULT="not made (a measurement build: CAPI_NATIVE=0)"
if [ "${CAPI_NATIVE:-$([ "${CAPI_VERIFY:-quick}" = full ] && echo 1 || echo 0)}" = 1 ]; then
    case "$PACK_RESULT" in
        green:*)
            rm -rf "$RES/native" "$RES/mojo-package"
            # the Mojo API's package first (native_archive.py mojo: src/mojo_api precompiled by the pinned toolchain,
            # one compile), carried by the core archive at lib/mojo/ for Mojo programs built without a checkout
            if python3 tools/ops/native_archive.py mojo --out "$RES/mojo-package" > "$RES/logs/native.log" 2>&1 \
                && python3 tools/ops/native_archive.py archive --wheels "$RES/dist" --out "$RES/native" \
                    --mojo-package "$RES/mojo-package/mojo_api.mojoc" >> "$RES/logs/native.log" 2>&1; then
                NATIVE_RESULT="green: $(grep -c . "$RES/native/NATIVE-SHA256SUMS") archives (native/NATIVE-SHA256SUMS)"
            else
                NATIVE_RESULT="red: $(tail -n 2 "$RES/logs/native.log" | tr '\n' ' ' | cut -c1-200) (logs/native.log)"
            fi ;;
        *) NATIVE_RESULT="not made: the wheels are not green ($PACK_RESULT)" ;;
    esac
fi
printf '%s\n' 'native/*' >> "$RES/persist-keep.txt"
# THE INSTALL CHECKS (AGENTS.md part 2 "One install check per language at the release"; tools/ops/install_checks.sh):
# once, by the release's build (CAPI_VERIFY=full; CAPI_INSTALL_CHECKS=0 or 1 overrides), after the wheels are packed,
# audited and smoked green: every language installed from these wheels into a fresh directory and its small program run
# over the real library, the nine side by side. They REPORT here (their own SUMMARY line; the job's result is the
# build's): tools/release_capi.py build-linux turns install-checks/ into the install rows and stops on a red language
# by name.
INSTALL_RESULT="not run (a measurement build: CAPI_INSTALL_CHECKS=0)"
if [ "${CAPI_INSTALL_CHECKS:-$([ "${CAPI_VERIFY:-quick}" = full ] && echo 1 || echo 0)}" = 1 ]; then
    case "$PACK_RESULT" in
        green:*)
            MOJOLEARN_RESULTS_DIR="$RES/install-checks" INSTALL_DIST="$RES/dist" INSTALL_NATIVE="$RES/native" \
                INSTALL_PYTHON="$ENV_DIR/bin/python3" bash tools/ops/install_checks.sh > "$RES/logs/install-checks.log" 2>&1
            irc=$?
            INSTALL_RESULT="$(sed -n 3p "$RES/install-checks/SUMMARY.md" 2> /dev/null); $(sed -n 4p "$RES/install-checks/SUMMARY.md" 2> /dev/null) (rc $irc; install-checks/SUMMARY.md)" ;;
        *) INSTALL_RESULT="not run: the wheels are not green ($PACK_RESULT)" ;;
    esac
fi
printf '%s\n' 'install-checks/SUMMARY.md' 'install-checks/artifacts.sha256' 'install-checks/commit' \
    'install-checks/toolchains.log' 'install-checks/busy_cores.txt' 'install-checks/logs/*' 'install-checks/rc/*' \
    'install-checks/seconds/*' 'install-checks/detail/*' >> "$RES/persist-keep.txt"
# THE FAST CHECKS' PROGRAMS (header, CAPI_FAST_CHECKS): what the gates fetch, with their digests; red when a target's
# programs are not all there
FAST_RESULT="not built (a measurement build: CAPI_FAST_CHECKS=0)"
if [ -n "$FAST_WHY" ]; then FAST_RESULT="red: $FAST_WHY"
elif [ ${#FAST_CHECKS[@]} -gt 0 ]; then
    bad=""; reused=""
    for t in "${FAST_CHECKS[@]}"; do
        rc=$(cat "$RES/rc/fastchecks-$t" 2> /dev/null || echo none)
        if [ "$rc" != 0 ]; then
            # (the scheduler's reason, else tools/ops/fast_checks_build.sh's missing programs' line or its refusal, else
            # the log's last line)
            why=$(head -c 300 "$RES/notrun/fastchecks-$t" 2> /dev/null)
            [ -n "$why" ] || why=$(grep -m 1 -e '^fast checks with no program' -e 'REFUSED' "$RES/logs/fastchecks-$t.log" 2> /dev/null | cut -c1-300)
            [ -n "$why" ] || why=$(tail -n 1 "$RES/logs/fastchecks-$t.log" 2> /dev/null | cut -c1-300)
            bad="$bad$t (rc $rc): $why; "
        fi
        ! grep -q "FAST CHECKS $t: reused" "$RES/logs/fastchecks-$t.log" 2> /dev/null || reused="$reused $t"
    done
    # (the library store keys written beside the programs went with lane w506: tools/release_capi.py no longer lets a
    # gate carry a row of the pre-freeze pass, so nothing compared them; unit_store.py keys still prints them)
    if [ -n "$bad" ]; then FAST_RESULT="red: $bad"
    elif ( cd "$RES/fast-checks" && sha256sum fast-checks-*.tar.gz > FAST-SHA256SUMS ); then
        FAST_RESULT="green: $(grep -c . "$RES/fast-checks/fast-run.txt") checks for ${FAST_CHECKS[*]}, $(du -ch "$RES"/fast-checks/*.tar.gz | tail -n 1 | cut -f1) packed (fast-checks/FAST-SHA256SUMS); a stored set of the same program inputs reused for:${reused:- none (compiled here)}"
    else FAST_RESULT="red: FAST-SHA256SUMS was not written"; fi
fi
printf '%s\n' 'fast-checks/*.tar.gz' 'fast-checks/FAST-SHA256SUMS' 'fast-checks/fast-*.t*' 'fast-checks/*/results/*' \
    'fast-checks/*/logs/*' >> "$RES/persist-keep.txt"
WALL=$(( $(date +%s) - START ))
BUSY=$(busy_of "$RES/busy_cores.txt")
RESULT=green
{ [ "$FAILED" -gt 0 ] || [ "$NOTRUN" -gt 0 ]; } && RESULT="red: $FAILED failed, $NOTRUN not run"
case "$PACK_RESULT" in red:*) RESULT="red: $PACK_RESULT" ;; esac
case "$NATIVE_RESULT" in red:*) [ "$RESULT" = green ] && RESULT="red: native archives: ${NATIVE_RESULT#red: }" ;; esac
case "$FAST_RESULT" in red:*) [ "$RESULT" = green ] && RESULT="red: the fast checks' programs: ${FAST_RESULT#red: }" ;; esac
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
    echo "native archives: $NATIVE_RESULT"
    echo "install checks: $INSTALL_RESULT"
    echo "fast check programs: $FAST_RESULT"
    echo
    printf '%s\n' "${LINES[@]}"
    echo
    [ -f "$RES/dist/SHA256SUMS" ] && { echo "## SHA256SUMS"; cat "$RES/dist/SHA256SUMS"; echo; }
    echo "- library form: $FORM$([ "$FORM" = single ] && echo ' (CAPI_FORM=single: for comparison only, never released)')"
    [ "$AS_SUPPLIED" != release ] || echo "- the runtime libraries ship as supplied (dist/runtime_supplied.json; what the audit did not require of them: logs/audit.log)"
    [ "$AS_SUPPLIED" != 1 ] || echo "- AN EXPERIMENT BUILD, never released: the runtime libraries as supplied ($(grep -c '"supplier_sha256"' "$RES/dist/runtime_supplied.json" 2> /dev/null || true) files, dist/runtime_supplied.json; what the audit did not require of them: logs/audit.log, 'as supplied: not required')"
    if [ "$FORM" = split ]; then
        echo "- box $(hostname): $CORES cores, $(( TOTAL_KB / GIB )) GiB; busy cores of $CORES: $BUSY (split: the libraries side by side, each one's units side by side, one ledger and one count of running compiles; units an earlier job built are copied from the unit store, ${MOJOLEARN_UNIT_STORE:-no directory store}$([ -d "${MOJOLEARN_UNIT_STORE:-}" ] && du -sk "$MOJOLEARN_UNIT_STORE" 2> /dev/null | awk 'NR == 1 {printf ", which holds %d GiB (a cache: never pruned)", $1 / 1048576}'))"
    else
        echo "- box $(hostname): $CORES cores, $(( TOTAL_KB / GIB )) GiB; busy cores of $CORES: $BUSY (memory-bound: one library per ~100 GiB)"
    fi
    echo "- wall ${WALL}s; tools tree $(git -C "$TOOLS" rev-parse --short=10 HEAD 2> /dev/null)"
} > "$RES/SUMMARY.md"
cat "$RES/SUMMARY.md"
# the worktree (and its pixi environment) stays: caches are kept (AGENTS.md "Keep caches")
[ "$RESULT" = green ] && exit 0 || exit 1
