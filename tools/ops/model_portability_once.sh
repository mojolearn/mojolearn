#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE SAVED-MODEL PORTABILITY TEST (a model trained and saved on one vendor's GPU, loaded on another vendor's).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/model-portability.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier.
# ============================================================================================================
# tools/ops/model_portability_once.sh -- THE SAVED-MODEL PORTABILITY TEST, the command (lane w901, 2026-12-25; the
# paper's claim: a model trained and saved on an NVIDIA GPU is carried to an Apple Mac, loaded there, and its inference
# results are bitwise identical). ResNet-18, a logistic regression and a causal transformer are trained for a few fixed
# steps and saved on the source machine; the target machine checks each carried file's sha256, loads it, runs the same
# inference, and also trains each model from scratch; the compare requires three equal digests per output. The pretrained
# ResNet-18 of the 2026-10-20 run is a further row, imported in place of trained. Every stage
# runs on ONE machine and the machines exchange only files. This script prepares the package a stage runs; the stages,
# the rules and the record are tools/ops/model_portability_once.py. The devices are parameters (cpu, nvidia, amd,
# apple): the required pair for the claim is nvidia -> apple. Procedure: docs/verification/MODEL_PORTABILITY_ONCE.md.
#
# IT RENTS NOTHING AND STARTS NO OTHER MACHINE. The NVIDIA stage is a job of the shared pod, submitted as
# docs/verification/MODEL_PORTABILITY_ONCE.md says. No Apple machine is used or created but the orchestrator's own Mac.
#
#   model_portability_once.sh plan                              what each step does, nothing run
#   model_portability_once.sh rehearse [--source D] [--target D] [PACKAGE]
#       THIS machine, rents nothing: save on --source, load and load --tamper on --target (both cpu by default; on the
#       Mac --target apple loads on its GPU what its CPU saved), every stage in processes of its own, then the compare
#       and the two compares that must FAIL (the tampered files; one digest moved). Every document says rehearsal and
#       none can be recorded as the claim. Results: $MOJOLEARN_RESULTS_DIR or
#       ~/mojolearn-evidence/model-portability/rehearsal-<commit>/
#   model_portability_once.sh save --device D --commit C --out DIR [PACKAGE]
#       on the SOURCE machine: DIR/save.json, DIR/files/ (the saved models: what is carried)
#   model_portability_once.sh load --device D --commit C --from SAVE_DIR --out DIR [--tamper] [PACKAGE]
#       on the TARGET machine: DIR/load.json. --tamper, THE FAULT ARM: one byte of a weight of a copy of each carried file
#       flipped before the load: DIR/tamper.json, over which the compare MUST FAIL
#   model_portability_once.sh compare --commit C --source D --target D --save DIR --load DIR --tampered DIR --out FILE
#       the rules, on either machine: exit 0 PASS, 1 FAIL with every difference in words
#   model_portability_once.sh record --commit C --verdict FILE
#       a PASSING nvidia -> apple verdict of the installed wheels, judged again, to docs/verification/model-portability.json of this
#       checkout (refused otherwise); the orchestrator commits it
#   PACKAGE, the Python package a stage runs, one of
#       --dist DIR      the commit's wheels here (dist/ with SHA256SUMS), installed in a fresh environment
#       --url U         the same, downloaded from the GitHub release that holds the commit's packages
#       --python P      a Python that has the package installed (never recorded as the claim)
#       MOJOLEARN_LIB_DIR set, none of these: this checkout's adapter over that library (never recorded as the claim)
#   --imported ONNX, for save, load and rehearse: the pretrained ResNet-18's ONNX file (its sha256 is pinned). Default
#       ~/.cache/mojolearn-evidence/custom_models/resnet18.onnx, where tools/dataset_store.sh puts it here and on a box
#   A BOX JOB takes no arguments: MP_STAGE (save, load or tamper), MP_DEVICE, MP_COMMIT, MP_URL and, for load and
#   tamper, MP_FROM (the carried save directory on the box); MP_IMPORTED (the ONNX file on the box, when it is not at
#   the default place); its results go to $MOJOLEARN_RESULTS_DIR
#
# PARALLEL PLAN: a stage runs its models as processes side by side over the cores and memory this process may use
# (model_portability_once.py's PARALLEL PLAN); the stages follow one another because each reads the one before.
set -u
CALLER=$PWD   # (a relative path on the command line is the caller's, not the checkout's)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
. tools/ops/tree_commit.sh
. tools/ops/once_packages.sh
RUN=tools/ops/model_portability_once.py
EV="${MOJOLEARN_EVIDENCE:-$HOME/mojolearn-evidence}/model-portability"
die() { echo "model_portability_once: $*" >&2; exit 2; }
say() { echo "[$(date -u +%H:%M:%S) model-portability] $*"; }
command -v sha256sum > /dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }
abs() { case "$1" in /*) echo "$1" ;; *) echo "$CALLER/$1" ;; esac; }
job=0
if [ $# = 0 ] && [ -n "${MP_STAGE:-}" ]; then
    # a box job (tools/nvidia_central.sh submit and tools/do_amd_steward.sh run start a script with no arguments)
    job=1
    [ -n "${MOJOLEARN_RESULTS_DIR:-}" ] || die "a box job needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)"
    case "$MP_STAGE" in
        save) set -- save ;;
        load) set -- load --from "${MP_FROM:?MP_FROM (the carried save directory on this box)}" ;;
        tamper) set -- load --tamper --from "${MP_FROM:?MP_FROM (the carried save directory on this box)}" ;;
        *) die "MP_STAGE is save, load or tamper, not $MP_STAGE" ;;
    esac
    set -- "$@" --device "${MP_DEVICE:?MP_DEVICE (cpu, nvidia, amd or apple)}" --commit "${MP_COMMIT:?MP_COMMIT}" \
        --url "${MP_URL:?MP_URL (the GitHub release of the packages of the commit)}" --out "$MOJOLEARN_RESULTS_DIR"
    [ -z "${MP_IMPORTED:-}" ] || set -- "$@" --imported "$MP_IMPORTED"
    say "job start on $(hostname): $MP_STAGE"
fi
cmd=${1:-plan}; shift || true
device=""; source_=""; target=""; commit=""; from=""; out=""; dist=""; url=""; python=""
save=""; load=""; tampered=""; verdict=""; tamper=0; rehearsal=0; extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --device) device=${2:?--device D}; shift 2 ;;
        --source) source_=${2:?--source D}; shift 2 ;;
        --target) target=${2:?--target D}; shift 2 ;;
        --commit) commit=${2:?--commit C}; shift 2 ;;
        --from) from=$(abs "${2:?--from SAVE_DIR}"); shift 2 ;;
        --out) out=$(abs "${2:?--out DIR}"); shift 2 ;;
        --dist) dist=$(abs "${2:?--dist DIR}"); shift 2 ;;
        --url) url=${2:?--url U}; shift 2 ;;
        --python) python=${2:?--python P}; shift 2 ;;
        --save) save=$(abs "${2:?--save DIR}"); shift 2 ;;
        --load) load=$(abs "${2:?--load DIR}"); shift 2 ;;
        --tampered) tampered=$(abs "${2:?--tampered DIR}"); shift 2 ;;
        --verdict) verdict=$(abs "${2:?--verdict FILE}"); shift 2 ;;
        --workers) extra+=(--workers "${2:?--workers N}"); shift 2 ;;
        --timeout) extra+=(--timeout "${2:?--timeout S}"); shift 2 ;;
        --imported) extra+=(--imported "$(abs "${2:?--imported ONNX}")"); shift 2 ;;
        --tamper) tamper=1; shift ;;
        *) die "unknown option $1" ;;
    esac
done
for d in "$device" "$source_" "$target"; do
    case "$d" in ''|cpu|nvidia|amd|apple) ;; *) die "a device is cpu, nvidia, amd or apple, not $d" ;; esac
done
case "$url" in ''|https://*) ;; *) die "--url is the https download base of a GitHub release" ;; esac
full() { git rev-parse "$1^{commit}" 2> /dev/null || die "no commit $1 here"; }
here() {  # <commit>: this tree holds it, every tracked file
    local got
    got=$(tree_commit .)
    [ "$got" = "$1" ] || die "this tree holds ${got:-no commit}, not $1"
    sync_state_ok . || die "this tree is not exactly $1"
    # (a pod's tree is a patch over its merge base, which sync_state_ok judges; a plain checkout is judged by git)
    [ "$(git rev-parse HEAD)" != "$1" ] || [ -z "$(git status --porcelain --untracked-files=no)" ] \
        || die "this checkout has changed tracked files: it is not exactly $1"
}
package() {  # <commit>: sets PY, the stage's Python, and PKG, what the stage's document says of the package
    local c12=${1:0:12} base="${MP_PYTHON:-python3}" tag work given=0 _sum name got
    [ -z "$dist" ] || given=$(( given + 1 )); [ -z "$url" ] || given=$(( given + 1 )); [ -z "$python" ] || given=$(( given + 1 ))
    [ $given -le 1 ] || die "give one of --dist, --url and --python"
    if [ $given = 0 ]; then
        [ -n "${MOJOLEARN_LIB_DIR:-}" ] || die "give the package: --dist DIR, --url U or --python P (or MOJOLEARN_LIB_DIR, this checkout's adapter over that library)"
        # (the Mojo runtime beside the library, or the checkout's environment's)
        if [ -z "${MOJOLEARN_RUNTIME_LIB_DIR:-}" ] && ! ls "$MOJOLEARN_LIB_DIR"/libKGENCompilerRTShared.* > /dev/null 2>&1; then
            export MOJOLEARN_RUNTIME_LIB_DIR="$ROOT/.pixi/envs/default/lib"
        fi
        PY=$base; PKG=(--package checkout)
        "$PY" -c 'import numpy' > /dev/null 2>&1 || die "$PY has no numpy (MP_PYTHON names another)"
        return 0
    fi
    if [ -n "$python" ]; then PY=$python; PKG=(--package installed); return 0; fi
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64) tag=manylinux ;;
        Darwin-arm64) tag=macosx ;;
        *) die "no wheels are built for $(uname -s) $(uname -m)" ;;
    esac
    if [ "$(uname -s)" = Linux ] && [ "$(id -u)" = 0 ] && ! "$base" -c 'import ensurepip' > /dev/null 2>&1; then
        { DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 update -qq \
            && DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq python3-venv; } \
            > /dev/null 2>&1 || die "$base has no ensurepip and apt-get could not install python3-venv"
    fi
    work="$ROOT/build/model-portability/$c12"
    mkdir -p "$work" || die "cannot make $work"
    if [ -n "$url" ]; then
        once_url_of_commit "$url" "$1" || die "$url is not the download base of $c12's packages"
        once_download "$url" SHA256SUMS "$tag" "$work/dist" || die "the wheels of $url did not arrive"
        dist="$work/dist"
    fi
    [ -f "$dist/SHA256SUMS" ] || die "$dist has no SHA256SUMS"
    grep "$tag" "$dist/SHA256SUMS" > "$work/wheels.txt" || die "$dist/SHA256SUMS names no $tag wheel"
    ( cd "$dist" && sha256sum -c "$work/wheels.txt" ) > "$work/wheels.log" 2>&1 \
        || die "the wheels of $dist are not those of its SHA256SUMS ($work/wheels.log)"
    # a wheel that names its commit (its local version, or the commit it recorded) must be this commit's
    while read -r _sum name; do
        got=$(wheel_commit "$dist/${name#\*}")
        [ -z "$got" ] || [ "${1:0:${#got}}" = "$got" ] || die "${name#\*} is of commit $got, not $c12"
    done < "$work/wheels.txt"
    # the environment of these very wheels, made once for the stages of one machine
    PY="$work/venv/bin/python"; PKG=(--package wheels --package-files "$work/wheels.txt")
    if ! cmp -s "$work/wheels.txt" "$work/venv/wheels.txt"; then
        rm -rf "$work/venv"
        { "$base" -m venv "$work/venv" && "$PY" -m pip install -q --no-index --find-links "$dist" mojolearn \
            && "$PY" -m pip install -q numpy; } > "$work/install.log" 2>&1 \
            || die "the package did not install ($work/install.log: $(tail -n 1 "$work/install.log"))"
        cp "$work/wheels.txt" "$work/venv/wheels.txt"
    fi
}
stage() {  # <save|load|tamper> <device> <commit> <out> [<save directory>]
    local words=(stage --stage "$1" --device "$2" --commit "$3" --out "$4" "${PKG[@]}")
    [ -z "${5:-}" ] || words+=(--from "$5")
    [ $rehearsal = 0 ] || words+=(--rehearsal)
    # (the checkout's adapter is imported from its tree, the installed package from its own environment)
    if [ "${PKG[1]}" = checkout ]; then "$PY" "$RUN" "${words[@]}" ${extra[@]+"${extra[@]}"}
    else "$PY" -I "$RUN" "${words[@]}" ${extra[@]+"${extra[@]}"}
    fi
}
case "$cmd" in
plan)
    sed -n '/^#   model_portability_once.sh plan/,/^# PARALLEL PLAN/p' "$0" | sed 's/^# \{0,1\}//'
    exit 0 ;;
rehearse)
    source_=${source_:-cpu}; target=${target:-cpu}; rehearsal=1
    [ -z "$device$from$out$commit" ] && [ $tamper = 0 ] || die "rehearse takes --source, --target and the package only"
    C=$(tree_commit .)
    [ -n "$C" ] || die "rehearse runs in a git tree (its commit is the verdict's)"
    package "$C"
    R="${MOJOLEARN_RESULTS_DIR:-$EV/rehearsal-${C:0:12}}"
    rm -rf "$R/save" "$R/load" "$R/tamper"; rm -f "$R"/verdict*.json "$R"/*.out
    mkdir -p "$R" || die "cannot make $R"
    say "rehearsal of ${C:0:12} on $(hostname): saved on $source_, loaded on $target; results $R"
    stage save "$source_" "$C" "$R/save" > "$R/save.out" 2>&1 \
        || die "the save stage failed ($R/save.out: $(tail -n 1 "$R/save.out"))"
    stage load "$target" "$C" "$R/load" "$R/save" > "$R/load.out" 2>&1 \
        || die "the load stage failed ($R/load.out: $(tail -n 1 "$R/load.out"))"
    stage tamper "$target" "$C" "$R/tamper" "$R/save" > "$R/tamper.out" 2>&1 \
        || die "the tampered load could not be tried ($R/tamper.out: $(tail -n 1 "$R/tamper.out"))"
    compare() {  # <name> <words...>: one compare; its exit status
        local name=$1; shift
        "$PY" "$RUN" compare --commit "$C" --source "$source_" --target "$target" --save "$R/save" --rehearsal \
            --out "$R/$name.json" "$@" > "$R/$name.out" 2>&1
    }
    compare verdict --load "$R/load" --tampered "$R/tamper"
    rc=$?
    grep -v '^    finding' "$R/verdict.out"
    [ $rc = 0 ] || die "the rehearsal's compare does not pass (rc $rc): $R/verdict.out names why"
    # the two that must fail: status 1 and the compare's own FAIL line (a compare that crashed proves nothing)
    must_fail() {  # <name> <what> <words...>
        local name=$1 what=$2 status; shift 2
        compare "$name" "$@"; status=$?
        [ $status = 1 ] && grep -q "^model portability $source_ -> $target: FAIL" "$R/$name.out" \
            || die "the compare over $what ended with status $status and no FAIL: $R/$name.out"
    }
    must_fail verdict-tampered-files "the tampered files" --load "$R/tamper"
    must_fail verdict-tampered-digest "a moved digest" --load "$R/load" --tamper-digest
    say "rehearsal PASS ($source_ -> $target): every model's three digests are equal; the tampered files and the moved digest FAIL; no repository record is written"
    exit 0 ;;
save|load)
    [ -n "$device" ] && [ -n "$commit" ] && [ -n "$out" ] || die "$cmd --device D --commit C --out DIR"
    [ $cmd = save ] || [ -n "$from" ] || die "load --from SAVE_DIR (the save stage's directory, carried here)"
    what=$cmd; [ $tamper = 0 ] || what=tamper
    [ "$cmd $tamper" != "save 1" ] || die "--tamper is the load stage's: the flip is made on the target"
    # (a box's tree may lack the commit object: there --commit is the full sha the driver gave)
    if [ $job = 1 ]; then C=$commit; else C=$(full "$commit") || exit 2; fi
    here "$C"
    package "$C"
    mkdir -p "$out" || die "cannot make $out"
    # the carried files leave the box with the results (tools/box_persist_run.sh drops a model file nothing names)
    [ $job = 0 ] || [ $cmd != save ] || printf 'files/*\n' > "$out/persist-keep.txt"
    say "$what on $device at ${C:0:12}, package ${PKG[1]}; results $out"
    stage "$what" "$device" "$C" "$out" "$from"
    exit $? ;;
compare)
    [ -n "$commit" ] && [ -n "$source_" ] && [ -n "$target" ] && [ -n "$save" ] && [ -n "$load" ] && [ -n "$out" ] \
        || die "compare --commit C --source D --target D --save DIR --load DIR --tampered DIR --out FILE"
    C=$(full "$commit") || exit 2
    "${MP_PYTHON:-python3}" "$RUN" compare --commit "$C" --source "$source_" --target "$target" --save "$save" --load "$load" \
        ${tampered:+--tampered "$tampered"} --out "$out"
    exit $? ;;
record)
    [ -n "$commit" ] && [ -n "$verdict" ] || die "record --commit C --verdict FILE"
    C=$(full "$commit") || exit 2
    "${MP_PYTHON:-python3}" "$RUN" record --commit "$C" --verdict "$verdict"
    exit $? ;;
*) die "plan | rehearse | save | load | compare | record" ;;
esac
