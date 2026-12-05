#!/bin/bash
# tools/identity_box_job_cpu_ptx.sh -- the Linux CPU column and (when a PTX set is supplied) the PTX
# column of the reference table, recorded in an ALREADY BUILT NVIDIA tree, as a PERSISTED box job:
#   tools/nvidia_central.sh sync identity <worktree holding this script>   (after the identity job ends)
#   tools/nvidia_central.sh submit identity --cap 240 tools/identity_box_job_cpu_ptx.sh
# The tree is the one `tools/identity_box_job.sh nvidia` (tools/box_merged_verify.sh nvidia) leaves
# behind: bindings/mojolearn/identical (the native merged set), bindings/mojolearn/host (the host set) and
# bindings/mojolearn/.libs/libMojolearnMath.so, activated at the tree's HEAD. This job compiles nothing.
#
#   cpu  CPU_THREADS=3 REPEATS=1 REBUILD_ALL=1 tools/record_identity_column.sh cpu <out>/cpu: every lane
#        (REBUILD_ALL=1: the recorder's default is the release families that record since 2026-11-28,
#        AGENTS.md part 4; this job records every lane, as it always did).
#   ptx  only with PTX_SET_TGZ: a cuda-sm_80 PTX set tarball (entries cuda/sm_80/..., the release
#        leg's set, as ~/mojolearn-evidence/rel0864/sets/cuda-sm_80.tar.gz), placed on the box first,
#        with PTX_SET_SHA256 (its sha256) and PTX_SET_COMMIT (the commit the set was built from; it
#        must be HEAD or code-equal to HEAD by tools/identity_code_equal.py). The box_merged_verify
#        tree carries no PTX set: it builds only the native set for the box's own architecture. The
#        set is unpacked into bindings/mojolearn/cuda/sm_80 AFTER the cpu record (a cuda/ directory
#        with binaries switches the loader to the wheel layout), the column is recorded as
#        nvidia-ptx-<gpu>-sm80, and the set is moved out of the tree again on exit.
#
# Environment: ID_SCOPE (SCOPE for both records, default routine, as box_merged_verify records),
# EXPECT_COMMIT (refuse unless HEAD is this commit), MOJOLEARN_IDENTITY_REUSE_RECORDS (passed through).
# Results: a NEW /root/results-cpu-ptx-* directory outside the tree, mirrored into
# $MOJOLEARN_RESULTS_DIR/cpu-ptx every two minutes and at the end. Summary lines:
#   identity_box_job cpu rc=<rc> ...
#   identity_box_job ptx rc=<rc>|SKIPPED ...
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$ROOT" || exit 2
RES=${MOJOLEARN_RESULTS_DIR:-$ROOT/box-out/identity-cpu-ptx}
O=/root/results-cpu-ptx-$(date -u +%Y%m%dT%H%M%SZ)-$$
mkdir -p "$RES" && mkdir "$O" || { echo "identity_box_job_cpu_ptx: cannot create $RES or $O" >&2; exit 2; }
export PATH="${BOX_TOOL_PATH:-$HOME/.pixi/bin}:$PATH"
mirror() { mkdir -p "$RES/cpu-ptx"; rsync -a "$O/" "$RES/cpu-ptx/" 2>/dev/null || cp -r "$O/." "$RES/cpu-ptx/"; }
summary() { echo "$*" | tee -a "$O/job-summary.txt" "$RES/job-summary.txt"; }
st() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$O/status.txt"; }
PTX_ASIDE=''
cleanup() {
    # put the tree back as box_merged_verify left it: no cuda/ directory
    if [ -n "$PTX_ASIDE" ] && [ -d bindings/mojolearn/cuda ]; then
        mv bindings/mojolearn/cuda "$PTX_ASIDE" && st "PTX set moved out of the tree to $PTX_ASIDE"
    fi
    kill "${MIRROR:-}" 2>/dev/null
    mirror
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
( while true; do sleep 120; mirror; done ) &
MIRROR=$!

HEAD=$(git rev-parse HEAD) || { st "REFUSED not a git checkout"; exit 3; }
echo "$HEAD" > "$O/commit.txt"; cp "$O/commit.txt" "$RES/commit.txt"
st "START cpu+ptx at $HEAD in $ROOT; outputs $O"
[ -z "${EXPECT_COMMIT:-}" ] || [ "$HEAD" = "$(git rev-parse "$EXPECT_COMMIT^{commit}" 2>/dev/null)" ] \
    || { st "REFUSED HEAD $HEAD is not EXPECT_COMMIT $EXPECT_COMMIT"; exit 3; }
# never beside a running qualification of this checkout (box_merged_verify holds this lock)
exec 9> "$(git rev-parse --git-path box-merged-verify.lock)" || { st "REFUSED cannot open the checkout lock"; exit 3; }
flock -n 9 || { st "REFUSED another qualification runner holds this checkout"; exit 3; }
has_so() { [ -d "$1" ] && [ -n "$(find "$1" -name '*.so' -print -quit)" ]; }
for d in bindings/mojolearn/identical bindings/mojolearn/host; do
    has_so "$d" || { st "REFUSED $d has no binaries: run tools/identity_box_job.sh nvidia in this tree first"; exit 3; }
done
[ -f bindings/mojolearn/.libs/libMojolearnMath.so ] || { st "REFUSED no host math helper (bindings/mojolearn/.libs/libMojolearnMath.so)"; exit 3; }
! has_so bindings/mojolearn/cuda || { st "REFUSED bindings/mojolearn/cuda already holds binaries; a native or PTX set there would shadow the built tree"; exit 3; }
command -v pixi > /dev/null || { st "REFUSED pixi missing"; exit 3; }
SCOPE=${ID_SCOPE:-routine}; export SCOPE
unset FULL

# --- the cpu column ------------------------------------------------------------------------
st "CPU record (scope $SCOPE, CPU_THREADS=3, REPEATS=1, incremental)"
CPU_THREADS=3 REPEATS=1 REBUILD_ALL=1 bash tools/record_identity_column.sh cpu "$O/cpu" > "$O/cpu-record.log" 2>&1
crc=$?
mirror
summary "identity_box_job cpu rc=$crc $(grep -m 1 -E '^(REUSED|NOTHING-CHANGED)' "$O/cpu-record.log" | cut -c1-120) | $(tail -n 1 "$O/cpu-record.log" | cut -c1-200)"

# --- the PTX column ------------------------------------------------------------------------
prc=SKIPPED
if [ -z "${PTX_SET_TGZ:-}" ]; then
    summary "identity_box_job ptx rc=SKIPPED no PTX_SET_TGZ (this tree carries no sm_80 PTX set)"
else
    prc=3
    if [ ! -f "$PTX_SET_TGZ" ] || [ -z "${PTX_SET_SHA256:-}" ] || [ -z "${PTX_SET_COMMIT:-}" ]; then
        st "REFUSED ptx: PTX_SET_TGZ must exist and PTX_SET_SHA256 and PTX_SET_COMMIT must be set"
    elif [ "$(sha256sum "$PTX_SET_TGZ" | cut -d' ' -f1)" != "$PTX_SET_SHA256" ]; then
        st "REFUSED ptx: $PTX_SET_TGZ sha256 differs from PTX_SET_SHA256"
    elif ! SETC=$(git rev-parse --verify -q "$PTX_SET_COMMIT^{commit}"); then
        st "REFUSED ptx: PTX_SET_COMMIT $PTX_SET_COMMIT is not in this tree's history (fetch it first)"
    elif [ "$SETC" != "$HEAD" ] && ! python3 tools/identity_code_equal.py "$SETC" "$HEAD" > "$O/ptx-code-equal.txt" 2>&1; then
        st "REFUSED ptx: the set's commit ${SETC:0:12} is not code-equal to HEAD (see ptx-code-equal.txt)"
    elif [ -n "$(tar -tzf "$PTX_SET_TGZ" | grep -v -E '^cuda/sm_80(/|$)' | head -n 1)" ]; then
        st "REFUSED ptx: the tarball holds entries outside cuda/sm_80/"
    else
        PTX_ASIDE=$O/ptx-set
        if tar -xzf "$PTX_SET_TGZ" -C bindings/mojolearn; then
            CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
            GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed -E 's/^NVIDIA //; s/^(GeForce|RTX|Tesla) //g' | awk '{print tolower($1)}')
            LABEL=nvidia-ptx-${GPU:-gpu}-sm80
            printf 'set=%s\nsha256=%s\nset_commit=%s\nhead=%s\nnative_cc=%s\nlabel=%s\n' "$PTX_SET_TGZ" "$PTX_SET_SHA256" \
                "$SETC" "$HEAD" "$CC" "$LABEL" > "$O/ptx-set.txt"
            st "PTX record $LABEL (set ${PTX_SET_SHA256:0:12} from ${SETC:0:12}; scope $SCOPE, REPEATS=1, incremental)"
            REPEATS=1 REBUILD_ALL=1 bash tools/record_identity_column.sh "$LABEL" "$O/ptx" > "$O/ptx-record.log" 2>&1
            prc=$?
        else
            st "REFUSED ptx: cannot unpack $PTX_SET_TGZ"
        fi
    fi
    mirror
    summary "identity_box_job ptx rc=$prc $(grep -m 1 -E '^(REUSED|NOTHING-CHANGED)' "$O/ptx-record.log" 2>/dev/null | cut -c1-120) | $(tail -n 1 "$O/ptx-record.log" 2>/dev/null | cut -c1-200)"
fi
st "DONE cpu=$crc ptx=$prc"
[ "$crc" = 0 ] && { [ "$prc" = 0 ] || [ "$prc" = SKIPPED ]; }
