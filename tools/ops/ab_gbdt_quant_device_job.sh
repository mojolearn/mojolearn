#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/ab_gbdt_quant_device_job.sh -- THE OWED NVIDIA L40S A/B OF -D MOJOLEARN_GBDT_QUANT_DEVICE (lane w100-gbdt-ab,
# 2026-12-14; Andrew: "run the A/B NOW on NVIDIA and do what is best"). docs/apple-fast/EXPERIMENTS.md row
# MOJOLEARN_GBDT_QUANT_DEVICE (pending since df186b87a8 made the device quantizer opt-in again). The driver and every
# case, dataset, parameter and verdict rule: tools/ops/ab_gbdt_quant_device.py (its docstring).
# DECIDED 2026-12-15: PROMOTED (jobs nvc1-0001..0003, one L40S host 32cf01adaae2, source bfe054a002; geometric mean
# ratio 0.8751 over 14 cases, mean noise floor 0.1529 on a noisy host; slower covtype2 gbc_plain 1.098 and taxicat
# gb_cat 1.010; same bits). The record: docs/apple-fast/EXPERIMENTS.md row MOJOLEARN_GBDT_QUANT_DEVICE. Kept as the
# record of how the measurement was made; on a tree after the promotion -D MOJOLEARN_GBDT_QUANT_DEVICE is refused, so
# this job's arm A build fails there until its arms are swapped (A = default, B = -D MOJOLEARN_GBDT_QUANT_DEVICE_OFF).
# job-preflight: the GPU is an L40S, pixi is on the box, the datasets are staged, the disk holds the arms
#
#   tools/nvidia_central.sh sync   w100-gbdt-ab ~/mojolearn-wt/w100-gbdt-ab
#   sh tools/dataset_store.sh stage "$(tools/nvidia_central.sh ssh-target w100-gbdt-ab)" \
#       gbm-bench/taxi/taxi_speed.npz gbm-bench/istella/istella_speed.npz gbm-bench/covtype/covtype_speed.npz
#       (from a checkout that holds bench/results/dataset_store/manifest.tsv: the lean lane worktree has none)
#   tools/nvidia_central.sh submit w100-gbdt-ab --cap 240 --note gbdt-quant-ab \
#       [--env GBDT_AB_STEPS=build|time|build,time] [--env GBDT_AB_DATASETS=taxi,taxireg,...] \
#       [--env GBDT_AB_GRID=lean|full] [--env GBDT_AB_B_LIB=/root/mojolearn-measure/build/capi] \
#       [--env GBDT_AB_ALLOW_HW_DIFF=1] \
#       tools/ops/ab_gbdt_quant_device_job.sh
#   read: tools/box_persist.py fetch --tag <tag>; <results>/SUMMARY.md, ab_table.tsv, ab_verdict.json
#
# THE TWO ARMS, one commit, one box, one job family (AGENTS.md part 3 "Times are compared only on the same box"):
#   B  the default sm_89 identical SPLIT library (tools/ops/capi_build.sh --split): the staged path. Reused from
#      GBDT_AB_B_LIB (default /root/mojolearn-measure/build/capi, the device checks' library) ONLY when
#      tools/ops/check_overlay.py libkeys says its recorded unit keys are this checkout's; else built here.
#   A  a copy of B in which ONLY the libraries whose staged closure holds gbdt/gpu_data/sym_feat_switches.mojo (the
#      one file that reads the define; tools/ops/check_overlay.py holders over the check tree: the trees unit, and
#      the front if it holds it) are rebuilt with -D MOJOLEARN_GBDT_QUANT_DEVICE (capi_build.sh --split --define
#      --split-args "--units ..."). No other difference: same tree, flags, toolchain, box. A build of chosen units
#      writes no unit-keys file (capi_build.sh), so A's keys are computed apart (capi_split.py keys with A's flags,
#      A/arm-keys.json) beside its units.json; B keeps its own <front>.unit-keys.json. Both go to <results>/arms/.
#   The arms live in GBDT_AB_WORK (default /root/gbdt-ab)/arms-<src key>, the key over this tree's src/ and pixi
#   pins, so a later submit (GBDT_AB_STEPS=time) times the same bytes without a rebuild; arms.tsv names each library's
#   sha256 and an A unit whose bytes equal B's is a FINDING printed in words (the define changed nothing there); when
#   NO rebuilt library differs from B's the build step fails (nothing to time). Each run process records the holders'
#   bytes in its own directory and every mojolearn library it mapped, and stops when it mapped one from another
#   directory (the driver's note WHICH BYTES EACH ARM RAN); the summary exits 3 (SAME-LIBRARY) when A's holders carry
#   B's bytes, and the job then exits 1 with no decision.
#   WHY ONLY THE HOLDERS (audit w100a-gbdt-ab, read): every reader of the define (gbdt/train.mojo, estimator.mojo,
#   gbdt_gpu_native_entry.mojo, grid_creator/gls_borders_device.mojo) imports GBDT_QUANT_DEVICE from the switch file,
#   so each library compiling a reader holds the file; the capability arm A must answer (XG_CAP_FIT_SLOT_X,
#   gbdt/gbdt_entry.mojo XG_CAPS: row_major() and resident() of the GPU image) is read at run time from that image, so
#   cross_validate / GridSearchCV (in whichever unit holds them) hand the fold X word to arm A's gbdt member
#   (gbdt/gbdt_member.mojo `_fold_op`) without a rebuild of their own.
#
# THE TIMED RUNS, per dataset in GBDT_AB_DATASETS: B1, A, B2, each `ab_gbdt_quant_device.py run` in a process of its
# own with only that arm's library (its arm.env), SERIAL on the one GPU; B is timed twice so the job measures its own
# noise floor. Each process loads the FULL dataset once outside every clock. The rows (one JSON line per case and
# run) go to <results>/rows/ and to the work dir's rows-<src key>/, and the summary reads the work dir, so the last
# submit's SUMMARY.md covers every dataset timed on this commit (a dataset timed again supersedes its earlier rows).
# Recorded: per case and run the fit clock, the predict clock, the quality, the model and prediction hashes, the
# resident stats (the resident cases), the library loaded; per run the busy cores (tools/ops/box_cores_lib.sh) and
# nvidia-smi utilisation samples every second (gpu/<dataset>-<run>.csv, mean and max in samplers.tsv); job/box.txt and
# job/host-probe.json (tools/ops/host_probe.py: host id, CPU, NUMA, cgroup cores, memcpy and host-to-device GB/s,
# PCIe under load, GPU and driver); arms/ (arms.tsv, the unit keys, units.json, the holders list).
#
# PARALLEL PLAN (AGENTS.md hard rules). The build is the parallel stage: B's split units side by side across the
# allocation's cores, each admitted by memory (tools/ops/capi_split.py build: workers from the cores, MemoryGate),
# then A's rebuilt units side by side (one per holder: usually one unit, a single compile serial by nature; the timed
# runs cannot overlap it, since no compile may run beside a measurement). The timed cases are serial by nature (one
# GPU; measurement arms never run concurrently; their host work, arm B's fold gathers, runs across the cores inside
# the product). Busy cores of total are printed for the build and for every run.
# THE SCHEDULE (audit w100a-gbdt-ab): GBDT_AB_GRID=lean, the default, times each affected estimator, each form and
# each dataset at least once (the driver's LEAN: 14 cases, against 22 in `full`, the whole estimator x form x dataset
# grid, kept as an option); OrderedRMSE is not timed at all (the define does not reach its fit: the driver's note).
# EXPECTED WALL TIME (the L40S pod, 14 cgroup cores; estimates, the first submit's samplers.tsv gives the real
# seconds): B reused: minutes; B built: the split sm_89 build of the device checks (one to two hours on this pod); A's
# trees unit: 15 to 40 minutes. The timed runs, three runs per dataset, one warm-up and one scored call per case
# (lean): taxi about 45-70 min, taxireg + taxicat about 40-65, istella about 45-90, covtype2 + the three synthetic sets
# about 10-20. The submit cap is 240 minutes, so the plan is three submits (2 and 3 as one when submit 1's per-run
# seconds put them under the cap):
#   1. GBDT_AB_STEPS=build,time GBDT_AB_DATASETS=taxi
#   2. GBDT_AB_STEPS=time GBDT_AB_DATASETS=taxireg,taxicat,covtype2,synth-2500000x20,synth-600000x200,synth-1000000x48
#   3. GBDT_AB_STEPS=time GBDT_AB_DATASETS=istella
# A cap cutting a submit loses only the dataset in progress (its rows so far are kept and superseded on a rerun); the
# summary holds the decision while any timed dataset's cell lacks a run (INCOMPLETE).
#
# Exit: 0 when the arms exist and every run process ran (a refused case is a recorded row, not a job failure);
# 1 when a build failed or a run crashed; 2 on setup; 3 on another GPU than the L40S (GBDT_AB_ALLOW_HW_DIFF=1 runs it,
# every row then on that hardware, said in SUMMARY.md).
set -u
cd "$(dirname "$0")/../.." || exit 2
TREE=$PWD
export PATH="/root/.pixi/bin:$PATH"
WORK=${GBDT_AB_WORK:-/root/gbdt-ab}
STEPS=${GBDT_AB_STEPS:-build,time}
DATASETS=${GBDT_AB_DATASETS:-taxi,taxireg,taxicat,istella,covtype2,synth-2500000x20,synth-600000x200,synth-1000000x48}
GRID=${GBDT_AB_GRID:-lean}   # the driver's schedule: lean (each estimator, form and dataset once) or full
case "$GRID" in lean|full) ;; *) echo "GBDT_AB_GRID is lean or full, got '$GRID'"; exit 2 ;; esac
B_LIB=${GBDT_AB_B_LIB:-/root/mojolearn-measure/build/capi}
DATA_ROOT=${GBM_BENCH_DATA:-$HOME/datasets/gbm-bench}
TARGET=sm_89
MODE=identical
LIBNAME=mojolearn_core_${TARGET}_${MODE}
FRONT=lib${LIBNAME}.so
KEYS_FILE=lib${LIBNAME}.unit-keys.json   # capi_build.sh write_unit_keys: $out_dir/$name.unit-keys.json, name = lib...
DEFINE=MOJOLEARN_GBDT_QUANT_DEVICE
SWITCH=gbdt/gpu_data/sym_feat_switches.mojo   # src-relative: the one file that reads the define
PIXI_PY="pixi run --manifest-path $TREE/pixi.toml python3"
RUN_PY="pixi run --manifest-path $TREE/pixi.toml -e gbmbench python"
say() { echo "[$(date -u +%H:%M:%S) gbdt-quant-ab] $*"; }
has_step() { case ",$STEPS," in *",$1,"*) return 0 ;; esac; return 1; }

# the dataset file each dataset reads (none: generated by the driver)
data_file() {
    case "$1" in
        taxi|taxireg|taxicat) echo "$DATA_ROOT/taxi/taxi_speed.npz" ;;
        istella) echo "$DATA_ROOT/istella/istella_speed.npz" ;;
        covtype2) echo "$DATA_ROOT/covtype/covtype_speed.npz" ;;
        synth-*) echo "" ;;
        *) echo "?" ;;
    esac
}

# the key of the source the arms are built from: src/ and the toolchain pins (tools/ changes no library byte)
src_key() {
    { git rev-parse HEAD:src 2> /dev/null; git diff HEAD -- src pixi.toml pixi.lock 2> /dev/null; cat pixi.lock 2> /dev/null; } \
        | sha256sum | cut -c1-12
}

if [ "${1:-}" = "--preflight" ]; then
    rc=0
    if command -v nvidia-smi > /dev/null 2>&1; then
        gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -n 1)
        case "$gpu" in
            *L40S*) echo "PREFLIGHT ok GPU: $gpu" ;;
            *) if [ "${GBDT_AB_ALLOW_HW_DIFF:-0}" = 1 ]; then echo "PREFLIGHT ok GPU: $gpu (GBDT_AB_ALLOW_HW_DIFF=1)"
               else echo "PREFLIGHT FAIL GPU '$gpu' is not an L40S (the NVIDIA measurement device)"; rc=4; fi ;;
        esac
    else
        echo "PREFLIGHT FAIL no nvidia-smi on this box"; rc=4
    fi
    command -v pixi > /dev/null 2>&1 && echo "PREFLIGHT ok pixi" || { echo "PREFLIGHT FAIL no pixi on the box"; rc=4; }
    if has_step time; then
        for ds in $(printf '%s' "$DATASETS" | tr ',' ' '); do
            f=$(data_file "$ds")
            if [ "$f" = "?" ]; then echo "PREFLIGHT FAIL unknown dataset $ds"; rc=4
            elif [ -z "$f" ]; then echo "PREFLIGHT ok $ds: generated by the driver"
            elif [ -s "$f" ]; then echo "PREFLIGHT ok $ds: $f"
            else echo "PREFLIGHT FAIL $ds: $f is not staged (tools/dataset_store.sh stage)"; rc=4; fi
        done
    fi
    if has_step build; then
        free=$(df -P -BG /root 2> /dev/null | awk 'NR==2 {gsub("G","",$4); print $4}')
        if [ -n "$free" ] && [ "$free" -ge 40 ]; then echo "PREFLIGHT ok disk: ${free} GB free on /root"
        else echo "PREFLIGHT FAIL disk: ${free:-?} GB free on /root, the two arms need 40"; rc=4; fi
    else
        k=$(src_key)
        if [ -f "$WORK/arms-$k/arms.ok" ]; then echo "PREFLIGHT ok arms of src key $k in $WORK/arms-$k"
        else echo "PREFLIGHT FAIL GBDT_AB_STEPS has no build and $WORK/arms-$k holds no built arms"; rc=4; fi
    fi
    exit $rc
fi

RES=${MOJOLEARN_RESULTS_DIR:?ab_gbdt_quant_device_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
mkdir -p "$RES" && RES=$(cd "$RES" && pwd)
mkdir -p "$RES/logs" "$RES/rows" "$RES/gpu" "$RES/busy" "$RES/arms" "$RES/job"
. "$TREE/tools/ops/box_cores_lib.sh"
CORES=$(alloc_cores)
KEY=$(src_key)
ARMS=$WORK/arms-$KEY
ROWS=$WORK/rows-$KEY
mkdir -p "$ARMS" "$ROWS"
STATUS=0
say "A/B of -D $DEFINE at $(git rev-parse HEAD 2> /dev/null) (src key $KEY), steps $STEPS, datasets $DATASETS, $CORES cores," \
    "$(awk '/MemAvailable/ {printf "%d GiB available", $2/1048576}' /proc/meminfo 2> /dev/null)"

# ---- the box, before anything uses the GPU ---------------------------------------------------------------------------
gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2> /dev/null | head -n 1)
case "$gpu" in
    *L40S*) ;;
    *) if [ "${GBDT_AB_ALLOW_HW_DIFF:-0}" = 1 ]; then say "HW-DIFF: $gpu (GBDT_AB_ALLOW_HW_DIFF=1; every row is on it)"
       else say "refused: NVIDIA is measured on an L40S only; this box: $gpu"; exit 3; fi ;;
esac
# the driver's environment (numpy; tools/speed_gbdt_arm.py's), installed once before the probe, which uses it too
pixi install --manifest-path "$TREE/pixi.toml" -e gbmbench > "$RES/logs/pixi-gbmbench.log" 2>&1 \
    || { say "pixi install -e gbmbench failed (logs/pixi-gbmbench.log)"; exit 2; }
$RUN_PY tools/ops/host_probe.py --vendor nvidia --out "$RES/job/host-probe.json" > "$RES/logs/host-probe.log" 2>&1 \
    || say "host probe failed (logs/host-probe.log); the verdict then lacks the probe"
HOST_ID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("host_id") or "")' "$RES/job/host-probe.json" 2> /dev/null)
{ echo "host_id ${HOST_ID:-unknown}"; uname -a; echo "nproc $(nproc), allocation $CORES cores ($(alloc_reason))"
  free -g 2> /dev/null; df -h /root 2> /dev/null; echo "gpu $gpu"; echo "host probe:"; cat "$RES/job/host-probe.json" 2> /dev/null
} > "$RES/job/box.txt" 2>&1
say "host ${HOST_ID:-unknown}; $gpu"

# ---- the arms ----------------------------------------------------------------------------------------------------------
build_arms() {
    local t0 s0 sampler rc holders units sha_b sha_a f aflags rb changed
    rm -rf "$ARMS/B" "$ARMS/A" "$ARMS/arms.ok"
    t0=$(date +%s)
    sampler=$(busy_sampler "$RES/busy/build.txt" 60)
    # the generated sources (never committed) FIRST, once: the reuse test's unit keys stage the closure that imports
    # them (tools/ops/write_build_sources.sh's own note: a fresh tree's key walk stopped at an unresolved import), and
    # both builds below then take --no-generate (audit w100a-gbdt-ab: they were written after the key test)
    bash tools/ops/write_build_sources.sh gbdt-quant-ab > "$RES/logs/generate.log" 2>&1 \
        || { say "the generated sources failed (logs/generate.log)"; kill "$sampler" 2> /dev/null; return 1; }
    if [ -f "$B_LIB/$FRONT" ] && $PIXI_PY tools/ops/check_overlay.py libkeys --lib-dir "$B_LIB" --front "$FRONT" \
           --target "$TARGET" --mode "$MODE" --cache "$ARMS/libkeys-answer.json" > "$RES/logs/b-libkeys.log" 2>&1; then
        say "arm B: reusing $B_LIB (its unit keys are this checkout's: logs/b-libkeys.log)"
        cp -a "$B_LIB" "$ARMS/B" || { say "arm B: the copy of $B_LIB failed"; kill "$sampler" 2> /dev/null; return 1; }
        echo "reused $B_LIB" > "$ARMS/B.origin"
    else
        say "arm B: building the split $TARGET $MODE library ($B_LIB not reusable: $(tail -n 1 "$RES/logs/b-libkeys.log" 2> /dev/null | cut -c1-200))"
        s0=$(date +%s)
        ( ulimit -s unlimited 2> /dev/null; bash tools/ops/capi_build.sh --target "$TARGET" --mode "$MODE" --split \
              --no-generate --out-dir "$ARMS/B" ) > "$RES/logs/build-B.log" 2>&1
        rc=$?
        say "arm B: build rc=$rc $(( $(date +%s) - s0 )) s (logs/build-B.log)"
        [ "$rc" = 0 ] && [ -f "$ARMS/B/$FRONT" ] || { grep -m 5 -B 2 -A 8 -i 'error' "$RES/logs/build-B.log" | head -n 40; kill "$sampler" 2> /dev/null; return 1; }
        echo "built here" > "$ARMS/B.origin"
    fi
    # the libraries whose staged closure holds the switch file: the only ones the define can change
    $PIXI_PY tools/ops/check_overlay.py stage --dest "$ARMS/tsstage" > "$RES/logs/holders.log" 2>&1 \
        && holders=$($PIXI_PY tools/ops/check_overlay.py holders --tree "$ARMS/tsstage" --files "$SWITCH" 2>> "$RES/logs/holders.log")
    rm -rf "$ARMS/tsstage"
    [ -n "${holders:-}" ] || { say "the libraries holding $SWITCH could not be read (logs/holders.log)"; kill "$sampler" 2> /dev/null; return 1; }
    echo "$holders" > "$ARMS/holders.txt"
    units=$(printf '%s' "$holders" | tr ' ' ',')
    say "arm A: the libraries holding $SWITCH: $holders; rebuilt with -D $DEFINE, every other library arm B's bytes"
    cp -a "$ARMS/B" "$ARMS/A" || { say "arm A: the copy of arm B failed"; kill "$sampler" 2> /dev/null; return 1; }
    for u in $holders; do
        if [ "$u" = front ]; then rm -f "$ARMS/A/$FRONT"; else rm -f "$ARMS/A/libmojolearn_unit_${u}_${TARGET}_${MODE}.so"; fi
    done
    # arm B's key records describe B's units, not A's (check_overlay.py LIB_KEY_RECORDS: build-keys.json and
    # lib<name>.unit-keys.json); a copy left in A would let a key test take A for B (audit w100a-gbdt-ab: the name
    # lacked its lib prefix, so B's record stayed in A)
    rm -f "$ARMS/A/$KEYS_FILE" "$ARMS/A/build-keys.json"
    s0=$(date +%s)
    ( ulimit -s unlimited 2> /dev/null; bash tools/ops/capi_build.sh --target "$TARGET" --mode "$MODE" --split --no-generate \
          --define "$DEFINE" --out-dir "$ARMS/A" --split-args "--units $units --workers $(printf '%s\n' $holders | grep -c .)" ) \
        > "$RES/logs/build-A.log" 2>&1
    rc=$?
    say "arm A: build rc=$rc $(( $(date +%s) - s0 )) s (logs/build-A.log)"
    [ "$rc" = 0 ] && [ -f "$ARMS/A/$FRONT" ] || { grep -m 5 -B 2 -A 8 -i 'error' "$RES/logs/build-A.log" | head -n 40; kill "$sampler" 2> /dev/null; return 1; }
    aflags=$(bash tools/ops/capi_build.sh --target "$TARGET" --mode "$MODE" --print-flags --define "$DEFINE")
    $PIXI_PY tools/ops/capi_split.py keys --target "$TARGET" --mode "$MODE" --flags="$aflags" --library "$ARMS/A/$FRONT" \
        --library "$ARMS/A/units.json" --json "$ARMS/A/arm-keys.json" > "$RES/logs/a-keys.log" 2>&1 \
        || say "arm A: its keys could not be computed (logs/a-keys.log)"
    for arm in B A; do
        { echo "MOJOLEARN_LIB_DIR=$ARMS/$arm"; echo "MOJOLEARN_LIB_NAME=$LIBNAME"
          [ -d "$TREE/.pixi/envs/default/lib" ] && echo "MOJOLEARN_RUNTIME_LIB_DIR=$TREE/.pixi/envs/default/lib"; } > "$ARMS/$arm/arm.env"
    done
    printf 'library\tB_sha256\tA_sha256\trebuilt_in_A\n' > "$ARMS/arms.tsv"
    changed=0
    for f in "$ARMS/B"/*.so; do
        f=${f##*/}
        sha_b=$(sha256sum "$ARMS/B/$f" | cut -c1-64); sha_a=$(sha256sum "$ARMS/A/$f" 2> /dev/null | cut -c1-64)
        rb=no
        for u in $holders; do
            { [ "$u" = front ] && [ "$f" = "$FRONT" ]; } || [ "$f" = "libmojolearn_unit_${u}_${TARGET}_${MODE}.so" ] && rb=yes
        done
        printf '%s\t%s\t%s\t%s\n' "$f" "$sha_b" "${sha_a:--}" "$rb" >> "$ARMS/arms.tsv"
        if [ "$rb" = yes ] && [ "$sha_a" = "$sha_b" ]; then
            say "FINDING: $f rebuilt with -D $DEFINE has arm B's bytes (the define changed nothing in it)"
        elif [ "$rb" = yes ]; then
            changed=$((changed + 1))
        fi
    done
    kill "$sampler" 2> /dev/null
    # audit w100a-gbdt-ab: when NO rebuilt library differs from B's, the two arms are the same bytes and every timed
    # row would measure nothing (paid hours for a noise table): refused here, before any timing
    if [ "$changed" = 0 ]; then
        say "REFUSED: no library rebuilt with -D $DEFINE differs from arm B's ($holders): arm A would run arm B's bytes"
        return 1
    fi
    say "arms built in $(( $(date +%s) - t0 )) s; busy cores of $CORES: $(busy_of "$RES/busy/build.txt")"
    touch "$ARMS/arms.ok"
}

if has_step build; then
    if [ -f "$ARMS/arms.ok" ] && [ "${GBDT_AB_REBUILD:-0}" != 1 ]; then
        say "arms of src key $KEY already built in $ARMS (GBDT_AB_REBUILD=1 rebuilds)"
    else
        build_arms || { say "the arms did not build"; STATUS=1; }
    fi
fi
for f in arms.tsv holders.txt B.origin; do [ -f "$ARMS/$f" ] && cp -p "$ARMS/$f" "$RES/arms/"; done
[ -f "$ARMS/B/$KEYS_FILE" ] && cp -p "$ARMS/B/$KEYS_FILE" "$RES/arms/B.unit-keys.json"
[ -f "$ARMS/A/arm-keys.json" ] && cp -p "$ARMS/A/arm-keys.json" "$RES/arms/A.arm-keys.json"
for arm in B A; do [ -f "$ARMS/$arm/units.json" ] && cp -p "$ARMS/$arm/units.json" "$RES/arms/$arm.units.json"; done

# ---- the timed runs: per dataset B1, A, B2, serial on the one GPU --------------------------------------------------
if has_step time; then
    [ -f "$ARMS/arms.ok" ] || { say "no built arms in $ARMS: nothing to time"; exit 1; }
    [ -f "$RES/samplers.tsv" ] || printf 'dataset\trun\trc\tseconds\tbusy_cores\tgpu_util_mean\tgpu_util_max\tgpu_mem_max_mib\n' > "$RES/samplers.tsv"
    for ds in $(printf '%s' "$DATASETS" | tr ',' ' '); do
        rm -f "$ROWS"/rows-"$ds"-*.jsonl   # this dataset is timed again: its earlier rows on this commit are superseded
        for run in B1 A B2; do
            arm=${run%%[0-9]*}
            s0=$(date +%s)
            sampler=$(busy_sampler "$RES/busy/$ds-$run.txt" 15)
            nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used --format=csv,noheader,nounits \
                -lms 1000 > "$RES/gpu/$ds-$run.csv" 2> /dev/null &
            smi=$!
            # GBDT_AB_HOLDERS: the libraries the define changes, so the driver records their bytes in this arm's
            # directory beside every row and proves which ones its process mapped (audit w100a-gbdt-ab)
            ( set -a; . "$ARMS/$arm/arm.env"; set +a
              unset MOJOLEARN_VENDOR MOJOLEARN_NUMERIC_MODE MOJOLEARN_TARGET_COLUMN MOJOLEARN_BENCH_INSTALLED
              export PYTHONPATH="$TREE/python_capi" GBDT_AB_HOST_ID="$HOST_ID" GBM_BENCH_DATA="$DATA_ROOT" \
                  GBDT_AB_HOLDERS="$(cat "$ARMS/holders.txt" 2> /dev/null)"
              exec $RUN_PY tools/ops/ab_gbdt_quant_device.py run --run "$run" --dataset "$ds" --out "$RES/rows" \
                  --grid "$GRID" ${GBDT_AB_CASES:+--cases "$GBDT_AB_CASES"}
            ) > "$RES/logs/run-$ds-$run.log" 2>&1
            rc=$?
            kill "$sampler" "$smi" 2> /dev/null; wait "$smi" 2> /dev/null
            util=$(awk -F', *' 'NF >= 4 {s += $2; n++; if ($2 > m) m = $2; if ($4 > mm) mm = $4} END {if (n) printf "%.1f\t%d\t%d", s/n, m, mm; else printf "-\t-\t-"}' "$RES/gpu/$ds-$run.csv")
            printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$ds" "$run" "$rc" "$(( $(date +%s) - s0 ))" "$(busy_of "$RES/busy/$ds-$run.txt")" "$util" >> "$RES/samplers.tsv"
            grep -E '^GBDT-AB' "$RES/logs/run-$ds-$run.log" | cut -c1-300 | head -n 20
            say "$ds $run rc=$rc $(( $(date +%s) - s0 )) s; busy cores of $CORES: $(busy_of "$RES/busy/$ds-$run.txt"); gpu util mean/max, mem MiB: $(printf '%s' "$util" | tr '\t' ' ')"
            [ -f "$RES/rows/rows-$ds-$run.jsonl" ] && cp -p "$RES/rows/rows-$ds-$run.jsonl" "$ROWS/"
            if [ "$rc" != 0 ] || [ ! -s "$RES/rows/rows-$ds-$run.jsonl" ]; then
                say "$ds $run: the run process failed (rc $rc): $(tail -n 3 "$RES/logs/run-$ds-$run.log" | tr '\n' ' ' | cut -c1-300)"
                STATUS=1
            fi
        done
    done
    cp -p "$RES/samplers.tsv" "$ROWS/samplers-$(date -u +%Y%m%dT%H%M%SZ).tsv"
    cat "$ROWS"/samplers-*.tsv 2> /dev/null | awk 'NR == 1 || $1 != "dataset"' > "$RES/samplers-all.tsv"
    $RUN_PY tools/ops/ab_gbdt_quant_device.py summary --rows "$ROWS" --out "$RES" --arms "$ARMS/arms.tsv" \
        --samplers "$RES/samplers-all.tsv" --probe "$RES/job/host-probe.json" > "$RES/logs/summary.log" 2>&1
    rc=$?
    grep -E '^GBDT-AB SUMMARY' "$RES/logs/summary.log" | cut -c1-400
    case "$rc" in
        0) ;;
        3) say "SAME-LIBRARY: the arms are not shown to have run different bytes (SUMMARY.md); no decision"; STATUS=1 ;;
        *) say "the summary failed rc=$rc (logs/summary.log)"; STATUS=1 ;;
    esac
fi
say "exit $STATUS; $RES"
exit $STATUS
