#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_arms.sh -- THE ARMS OF AN A/B AS C LIBRARIES (lane old-python-core r3 S, 2026-12-08). The one helper
# every A/B harness calls to build its arms (the IDENTICAL six-lane grid, tools/six_lane_ab.py compile and
# tools/six_lane_grid_bb.py; the experiments/ harnesses; tools/runpod_cpu_leg.sh --build / --sabotage-build): an arm
# is the core library of one column and mode built with the arm's -D defines (AGENTS.md "Experiments") into its own
# directory, by CALLING tools/ops/capi_build.sh (never a copy of its flags), and run through the shipped adapter in a
# process of its own with the arm's arm.env exported (MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME).
#
#   tools/ops/capi_arms.sh --target host|metal|sm_80|sm_89|gfx942 [--mode identical|fast] --out-root DIR
#                          [--no-generate] [--tree ARM=DIR]... ARM[=DEFINES] ...
#
#   --tree   ARM is built from the sources of DIR, another tree of this repository with its build sources already written
#            (a patched one: tools/ops/patched_tree.sh), by DIR's own tools/ops/capi_build.sh; the others from this tree
#   ARM      the arm's name ([A-Za-z0-9_.-]+): its directory DIR/ARM
#   DEFINES  comma list of NAME[=VALUE] (the form of an lq line's MOJOLEARN_BUILD_DEFINES); empty or absent = the
#            shipped default (arm B). MOJOLEARN_NUMERIC_IDENTICAL is dropped: --mode carries it (capi_build.sh adds it).
#
# Writes, per arm: DIR/ARM/lib<name>.<so|dylib> (capi_build.sh --out-dir), DIR/ARM/build.log, and DIR/ARM/arm.env
# (KEY=VALUE lines, only when the arm built):
#     MOJOLEARN_LIB_DIR=DIR/ARM   MOJOLEARN_LIB_NAME=<mojolearn_core | mojolearn_core_<target>_<mode>>
#     MOJOLEARN_RUNTIME_LIB_DIR=<the tree's .pixi/envs/default/lib, when it holds the Mojo runtime libraries>
# and DIR/arms.tsv: arm, rc, seconds, peak_kb, sha256, library, defines (one row per arm). Exit 0 when every arm
# built, 1 when one failed or never started, 2 on usage.
#
# PARALLEL PLAN (AGENTS.md hard rules). The units are the arms: independent compiles of one root each, serial inside
# (capi_build.sh: one compiler thread, -j 1, the 2026-12-06 wrong-constants rule), so the cores are filled by running
# arms side by side, as many as the MEMORY admits: on Linux through tools/ops/box_mem_sched.sh (the box's one ledger,
# shared with every job on the box), each unit's estimate the box's measured peak of the column (peaks.tsv, class
# capi-<target>, the same rows tools/ops/capi_release_build_job.sh writes) else 100 GiB (a full library peaked at
# 93 GiB, 2026-12-08). The measured peaks go back to peaks.tsv for the next job. On macOS the arms build one at a time:
# the laptop's one-heavy-job rule, and no Mac holds two such compiles. The generated sources are written ONCE before
# the arms (--no-generate to every capi_build.sh call), so two arms never stage a half-written file.
# capi_build.sh also rewrites build/capi's selector and columns.json after each build (not the arm's directory); the
# arms never read them (MOJOLEARN_LIB_NAME names the library), as in the release build job, which runs it the same way.
set -u
cd "$(dirname "$0")/../.." || exit 2
ROOT=$PWD
target=''
mode=identical
out_root=''
generate=1
ARMS=()
TREES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --target) target=${2:?--target needs host, metal, sm_80, sm_89 or gfx942}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        --out-root) out_root=${2:?--out-root needs a directory}; shift 2 ;;
        --no-generate) generate=0; shift ;;
        --tree) TREES+=("${2:?--tree needs ARM=DIR}"); shift 2 ;;
        -h|--help) sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "capi_arms: unknown option '$1'" >&2; exit 2 ;;
        *) ARMS+=("$1"); shift ;;
    esac
done
case "$target" in host|metal|sm_80|sm_89|gfx942) ;; *) echo "capi_arms: --target is host, metal, sm_80, sm_89 or gfx942" >&2; exit 2 ;; esac
case "$mode" in identical|fast) ;; *) echo "capi_arms: --mode is identical or fast" >&2; exit 2 ;; esac
[ -n "$out_root" ] || { echo "capi_arms: --out-root DIR is required" >&2; exit 2; }
[ ${#ARMS[@]} -gt 0 ] || { echo "capi_arms: name at least one ARM[=DEFINES]" >&2; exit 2; }
mkdir -p "$out_root" && out_root=$(cd "$out_root" && pwd) || exit 2
case "$(uname -s)" in Darwin) ext=dylib; plat=darwin ;; *) ext=so; plat=linux ;; esac
if [ "$target" = host ]; then libname=mojolearn_core; else libname=mojolearn_core_${target}_$mode; fi
RES=$out_root/.run
mkdir -p "$RES/rc" "$RES/notrun" "$RES/time" "$RES/args" "$RES/tree"
say() { echo "[$(date -u +%H:%M:%S) capi-arms] $*"; }

# ---- the arms: name -> capi_build.sh --define arguments (one per line in $RES/args/<name>) ----
# (no associative arrays here: macOS's /bin/bash 3.2 has none; box_mem_sched.sh, Linux only, needs bash 4)
NAMES=()
for spec in "${ARMS[@]}"; do
    name=${spec%%=*}; csv=''
    [ "$name" = "$spec" ] || csv=${spec#*=}
    [[ "$name" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "capi_arms: arm name '$name' is not [A-Za-z0-9_.-]+" >&2; exit 2; }
    case " ${NAMES[*]-} " in *" $name "*) echo "capi_arms: arm '$name' named twice" >&2; exit 2 ;; esac
    : > "$RES/args/$name"
    for d in $(printf '%s' "$csv" | tr ',' ' '); do
        case "${d%%=*}" in MOJOLEARN_NUMERIC_IDENTICAL) continue ;; esac
        printf '%s\n' "$d" >> "$RES/args/$name"
    done
    NAMES+=("$name")
    printf '%s\n' "$ROOT" > "$RES/tree/$name"
    rm -f "$RES/rc/arm-$name" "$RES/notrun/arm-$name"
done
for spec in ${TREES[@]+"${TREES[@]}"}; do
    name=${spec%%=*}; tree=${spec#*=}
    case " ${NAMES[*]} " in *" $name "*) ;; *) echo "capi_arms: --tree names no arm '$name'" >&2; exit 2 ;; esac
    [ -f "$tree/tools/ops/capi_build.sh" ] && tree=$(cd "$tree" && pwd) || { echo "capi_arms: --tree $spec: no tools/ops/capi_build.sh there" >&2; exit 2; }
    printf '%s\n' "$tree" > "$RES/tree/$name"
done

if [ "$generate" = 1 ]; then
    # the generated sources capi_build.sh would write per call, written once for every arm of this tree (the one copy of
    # the list: this line named three of the four, so a fresh tree's arms stopped at the native archive's names)
    bash tools/ops/write_build_sources.sh capi_arms > "$RES/generate.log" 2>&1 \
        || { say "generated sources failed: $(tail -n 3 "$RES/generate.log")"; exit 1; }
fi
RTDIR=''
for d in "$ROOT/.pixi/envs/default/lib" "${CONDA_PREFIX:+$CONDA_PREFIX/lib}"; do
    [ -n "$d" ] && [ -f "$d/libKGENCompilerRTShared.$ext" ] && { RTDIR=$d; break; }
done

sha256_of() { if command -v sha256sum > /dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

# one arm, in the foreground of the calling (sub)shell: build, then arm.env, then its rc file
build_arm() {
    local name=$1 dir=$out_root/$1 rc t0 lib argv=() d tree
    tree=$(cat "$RES/tree/$name")
    # (build/capi: capi_build.sh leaves the selector there whatever its --out-dir, and a fresh tree has no such directory)
    mkdir -p "$dir" "$tree/build/capi"; rm -f "$dir/arm.env"
    while IFS= read -r d; do [ -n "$d" ] && argv+=(--define "$d"); done < "$RES/args/$name"
    t0=$(date +%s)
    if [ "$plat" = linux ] && [ -x /usr/bin/time ]; then
        ( ulimit -s unlimited 2> /dev/null   # the GPU targets' compile needs it (2026-12-08 handoff)
          /usr/bin/time -v -o "$RES/time/arm-$name.txt" env MOJOLEARN_COMPILE_JOBS=1 bash "$tree/tools/ops/capi_build.sh" \
              --target "$target" --mode "$mode" --no-generate --out-dir "$dir" ${argv[@]+"${argv[@]}"} )
    else
        env MOJOLEARN_COMPILE_JOBS=1 bash "$tree/tools/ops/capi_build.sh" --target "$target" --mode "$mode" --no-generate \
            --out-dir "$dir" ${argv[@]+"${argv[@]}"}
    fi > "$dir/build.log" 2>&1
    rc=$?
    lib=$dir/lib$libname.$ext
    if [ "$rc" = 0 ] && [ -f "$lib" ]; then
        { echo "MOJOLEARN_LIB_DIR=$dir"; echo "MOJOLEARN_LIB_NAME=$libname"
          [ -z "$RTDIR" ] || echo "MOJOLEARN_RUNTIME_LIB_DIR=$RTDIR"; } > "$dir/arm.env"
    elif [ "$rc" = 0 ]; then
        rc=3   # capi_build.sh passed and wrote no library where it was asked to
    fi
    echo "$(( $(date +%s) - t0 ))" > "$RES/time/arm-$name.seconds"
    echo "$rc" > "$RES/rc/arm-$name"
}

if [ "$plat" = linux ]; then
    . "$ROOT/tools/ops/box_cores_lib.sh"
    . "$ROOT/tools/ops/box_mem_sched.sh"
    SCHED_HOME=${MOJOLEARN_SCHED_HOME:-${CPU_CHECKS_HOME:-/root/cpu-checks}}
    mkdir -p "$SCHED_HOME" 2> /dev/null && [ -w "$SCHED_HOME" ] || SCHED_HOME=$out_root/.sched
    mkdir -p "$SCHED_HOME"
    SCHED_TAG=arms-$$-$(date +%s)
    CORES=$(alloc_cores)
    TOTAL_KB=$(alloc_mem_total_kb)
    BUDGET_KB=$(( TOTAL_KB * 85 / 100 ))
    GIB=1048576
    peak=$(awk -F'\t' -v c="capi-$target" '$1 == c && $2 ~ /^[0-9]+$/ {a = b; b = d; d = $2} END {m = a; if (b > m) m = b; if (d > m) m = d; if (m > 0) print m}' "$SCHED_HOME/peaks.tsv" 2> /dev/null)
    [[ "$peak" =~ ^[0-9]+$ ]] && [ "$peak" -gt 0 ] || peak=$(( 100 * GIB ))
    QUEUE=()
    # each arm compiles the core: a `lock` unit (tools/ops/box_mem_sched.sh THE BUILD LOCK), so it runs only while this
    # job holds the box's build lock, its memory and the lock taken in one decision (lane w8-boxlock: the arms took no
    # lock, so they compiled beside another job's build, the case the lock exists for)
    for name in "${NAMES[@]}"; do QUEUE+=("arm-$name	capi-$target	$peak	lock"); done
    run_unit() {
        ( build_arm "${1#arm-}" ) < /dev/null 7>&- 8>&- 9>&- &
        UNIT_PID=$!
    }
    BUSY_FILE=$RES/busy_cores.txt
    SAMPLER=$(busy_sampler "$BUSY_FILE" 60)
    say "PARALLEL PLAN: ${#NAMES[@]} arm(s) of $target $mode, one compiler thread each, side by side as memory admits" \
        "(estimate $(( peak / GIB )) GiB per arm from $SCHED_HOME/peaks.tsv, else 100) within $(( BUDGET_KB / GIB )) GiB; $CORES cores"
    sched_loop
    kill "$SAMPLER" 2> /dev/null
    say "busy cores of $CORES: $(busy_of "$BUSY_FILE")"
    for name in "${NAMES[@]}"; do
        kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$RES/time/arm-$name.txt" 2> /dev/null)
        [[ "$kb" =~ ^[0-9]+$ ]] && printf 'capi-%s\t%s\n' "$target" "$kb"
    done > "$RES/peaks.tsv"
    ( flock 9; cat "$RES/peaks.tsv" >> "$SCHED_HOME/peaks.tsv" ) 9> "$SCHED_HOME/peaks.lock"
else
    # macOS: one arm at a time (the laptop's one-heavy-job rule; a full library needs ~90 GiB to compile)
    say "PLAN: ${#NAMES[@]} arm(s) of $target $mode, one at a time on macOS (one compile holds the machine's memory)"
    for name in "${NAMES[@]}"; do say "start arm-$name"; build_arm "$name"; say "done arm-$name rc=$(cat "$RES/rc/arm-$name")"; done
fi

status=0
printf 'arm\trc\tseconds\tpeak_kb\tsha256\tlibrary\tdefines\n' > "$out_root/arms.tsv"
for name in "${NAMES[@]}"; do
    rc=$(cat "$RES/rc/arm-$name" 2> /dev/null || echo none)
    [ "$rc" = 0 ] || status=1
    lib=$out_root/$name/lib$libname.$ext; sha=-
    [ "$rc" = 0 ] && sha=$(sha256_of "$lib")
    kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$RES/time/arm-$name.txt" 2> /dev/null)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "$(cat "$RES/time/arm-$name.seconds" 2> /dev/null || echo -)" \
        "${kb:--}" "$sha" "$lib" "$(paste -sd, "$RES/args/$name" | grep . || echo -)" >> "$out_root/arms.tsv"
    [ "$rc" = 0 ] || say "arm $name: rc=$rc$( [ -f "$RES/notrun/arm-$name" ] && echo " ($(cat "$RES/notrun/arm-$name"))"); log $out_root/$name/build.log"
done
say "$( [ $status = 0 ] && echo PASS || echo FAIL ): ${#NAMES[@]} arm(s); $out_root/arms.tsv"
exit $status
