#!/bin/bash
# tools/runpod_cpu_leg.sh -- ONE RunPod CPU pod (no GPU) per lane, for heavy
# CPU work that should not run on the shared Mac: host binding builds, the
# core verify's CPU column (was the identity_break column; deleted, at 838ad63a2e), sabotage builds, pytest
# modules. 2026-09-15.
#
#   bash tools/runpod_cpu_leg.sh --lane NAME --cmd 'COMMAND' [options]   # DRY RUN
#   bash tools/runpod_cpu_leg.sh --lane NAME --cmd 'COMMAND' ... --rent  # creates
#   bash tools/runpod_cpu_leg.sh list          mojolearn-cpu-* pods on the account
#   bash tools/runpod_cpu_leg.sh reap POD_ID   DELETE one mojolearn-cpu pod, verify
#
# Options:
#   --lane NAME          lane tag, [a-z0-9-]; the pod is mojolearn-cpu-NAME-<stamp>.
#                        REFUSES if a pod with this tag is already live.
#   --cmd 'COMMAND'      run with bash inside the unpacked repo on the pod;
#   --cmd-file FILE      or the command read from a file. $LEG_OUT is the
#                        results directory that comes back to the Mac.
#   --worktree DIR       whose TRACKED files ship (default: this checkout).
#                        Uncommitted edits to tracked files ship too; the
#                        commit and the dirty count are recorded.
#   --include PATH       also ship this tracked path (repeatable). bench/results,
#                        checks/native_tests/fixtures/mamba and bench/oracle_* are left out by default.
#   --build host         the CPU column's core C library built BEFORE the command
#                        (tools/ops/capi_arms.sh -> tools/ops/capi_build.sh --target host)
#                        into build/capi-arms/host; the command gets MOJOLEARN_LIB_DIR /
#                        MOJOLEARN_LIB_NAME of it. (The old per-family host bindings,
#                        bindings/build_<family>_host.sh, went with the old package.)
#   --sabotage-build host THE NEGATIVE CONTROL (with --build host): the same library
#                        built from a scratch copy of the tree with the host fault
#                        patches of --sabotage-arms applied (tools/ops/patched_tree.sh)
#                        into build/capi-arms/sabotage. Before the command, the
#                        arms' verify tests run on both libraries and every one must
#                        differ (tools/ops/native_fault_runner.py --faulted-lib-dir;
#                        $LEG_OUT/faulted.log, faulted.exit); one that does not FAILS
#                        the leg. The command gets the library's directory as
#                        MOJOLEARN_SABOTAGE_LIB_DIR. Both build side by side when the
#                        pod's memory admits.
#   --sabotage-arms A,B  CPU arms of tools/identity_lanes/coverage_sabotage.tsv, no two
#                        changing one file (default: one or more a family, below)
#   --envs a,b           pixi environments installed (default: default)
#   --vcpu N             vCPUs (default 8)       --flavors cpu3c,cpu5c
#   --lease MIN          on-pod self-delete after MIN minutes (default 60)
#   --jobs N|auto        units compiled at once for --build, and MOJOLEARN_BUILD_JOBS for the command
#                        (default auto: tools/build_sizing.py on the pod, every usable core at one
#                        compiler thread per unit, bounded by memory; Andrew 2026-12-06)
#   --image IMG          default runpod/base:1.3.1-ubuntu2204 (keyed)
#   --disk GB            container disk (default 40)
#   --out DIR            results (default <worktree>/bench/results/runpod_cpu/<stamp>-<lane>)
#   --envcache           restore and upload .pixi/envs from R2 (default OFF: measured
#                        slower than a locked install on RunPod, 37 s against 12 s)
#   --max-pods N         refuse when N mojolearn-cpu pods are live (default 8, MOJOLEARN_RUNPOD_CPU_MAX_PODS)
#   --stage 'KEYS'       R2 dataset keys staged onto the box after the source
#                        (tools/stage_from_r2.sh, MOJOLEARN_STAGE_STRICT=1: a
#                        staging failure stops the leg before anything runs), e.g.
#                        'corpus/enwik8/input.txt corpus/pile_github/input.txt',
#                        which land at training/corpus/<name>/input.txt.
#                        Log: $OUT/stage_r2.log. Default: nothing staged.
#   --rent               actually create the pod. Without it: a dry run that
#                        creates nothing and costs nothing.
#
# WHAT A RENTED RUN DOES, IN ORDER. A Mac dead-man is armed BEFORE the create
# (it deletes the pod by id, or by name, after lease + ready timeout + 10 min).
# Create, printing the cost per hour. Wait for ssh. Arm the ON-POD watchdog
# (tools/runpod_guard.sh arm: the pod DELETEs itself through the API at the
# lease) and read it back: its pid is alive and its token answers a GET with
# 200. Ship the tracked source as a tarball (sha256 checked on both ends).
# Hand the box presigned R2 URLs over ssh stdin (never argv, never the
# credential). On the box: restore or install the pixi binary and envs, build
# the core C library (tools/ops/capi_arms.sh), run the command, then upload
# whatever was a cache miss. Fetch $LEG_OUT, DELETE
# the pod and ask the API until it is gone. The dead-man is cancelled only
# after that verified delete. timings.tsv splits create, arm, stage, env,
# build, run, fetch and teardown.
#
# CACHES (docs/RUNPOD_CPU_LEG.md): the pixi binary and each pixi env
# (tools/runpod_cpu_cache.py). The Mac never uses them: nothing on the Mac
# stages a URL map.
#
# Keys: ~/.mojolearn_runpod_key (or MOJOLEARN_RUNPOD_KEY_FILE), ~/.mojolearn_r2.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
RP=https://rest.runpod.io/v1
RP_V2=https://api.runpod.io/v2
BOX_REPO=/root/mojolearn
PIXI_VERSION=0.77.0
READY_TIMEOUT=600
# Slow provider SSH handshakes may need a longer bounded connection attempt.
SSH_CONNECT_TIMEOUT="${MOJOLEARN_RUNPOD_SSH_CONNECT_TIMEOUT:-20}"
case "$SSH_CONNECT_TIMEOUT" in ''|*[!0-9]*) echo "SSH connect timeout must be an integer from 1 to 300" >&2; exit 2;; esac
[ "$SSH_CONNECT_TIMEOUT" -ge 1 ] && [ "$SSH_CONNECT_TIMEOUT" -le 300 ] || { echo "SSH connect timeout must be an integer from 1 to 300" >&2; exit 2; }
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=$SSH_CONNECT_TIMEOUT -o ServerAliveInterval=30 -o BatchMode=yes"

LANE=""; CMD=""; CMD_FILE=""; WORKTREE=""; INCLUDES=""; BUILD=""; SAB_BUILD=""
# one or more host arms a family, each in a file of its own family: a patch of a shared kernel (gemm, cholesky, the
# common numerics) would move every family's tests and hide a family patch that did not reach the library
SAB_ARMS="w1084e-smo-oracle-host,w1084e-kmeans-accumulate-host,w1084e-dbscan-host-label,\
w1084e-hdbscan-core-slot-early-host,w1084e-kl-host-first-term,w1084e-knn-host-tie-high,\
w1084e-spectral-predict-host,w1084e-xn-host-first-value,w1084e-ivf-host-extend,w1084e-rf-oracle-draws-host,\
w1084e-qn-host-dot,w1032-subnormal-weight-kept,coverage-c-umap-graph-knn-sigmas-are-rhos,coverage-csgraph-mst-order,\
w643-cd-positive-floor-host,w1084b-host-leaf-lambda-cpu,w520-leaf-moments-et-cpu,w1084b-iforest-fraction-one-step-late,\
w1084c-regression-rows-host,w1084c-pca-host-folds,w1084-kde-host-extra-unit,w1084-laplacian-host-descending,\
w1084-scaler-fit-host,w1084-fft-first-word-negated-cpu,w1084d-arima-exog-bit-host,w1084d-hw-predict-bit-host,\
w1084d-statespace-first-word-host,w1084d-signal-first-word-host,w1084d-byte-host-fold-descending,\
w1084d-accumulate-first-zero-host"
ENVS="default"; VCPU=8; FLAVORS="cpu3c,cpu5c"
LEASE=60; JOBS=auto; IMAGE="runpod/base:1.3.1-ubuntu2204"; DISK=40; OUT=""; ENVCACHE=0
STAGE_KEYS=""
MAX_PODS=${MOJOLEARN_RUNPOD_CPU_MAX_PODS:-8}; RENT=0

say() { printf '[%s cpu-leg] %s\n' "$(date +%T)" "$*"; }
die() { printf '\nREFUSED: %s\n' "$*" >&2; exit 1; }
now() { date +%s; }

TMPD=$(mktemp -d "${TMPDIR:-/tmp}/mojolearn-cpu-leg.XXXXXX")
CURLRC="$TMPD/rp.curlrc"
CREATE_ATTEMPTED=0
POD_ID=""; POD_TERMINATED=0; DEADMAN_PID=""; DEADMAN_DIR=""; SSH_TARGET=""; COST_HR=""
ARCHIVE_STATE=""; RESULTS_RETAINED=0
T_POST=""; T_SSH=""; T_ARMED=""; T_STAGED=""; T_DONE=""; T_FETCHED=""; T_DEL0=""; T_DEL1=""

# ---------------------------------------------------------------------------
# the API, with the key kept out of every argv (tools/gemm_remote_leg.sh's rule)
# ---------------------------------------------------------------------------
# Shared bounded API calls, verified deletion and retrying local dead-man.
# Keep the CPU runner on the same cleanup contract as GPU runners.
. "$ROOT/tools/runpod_pod_lib.sh"
. "$ROOT/tools/deadman_lib.sh"   # the one dead-man of every rented box: the Mac timer and the list of live rentals

bssh() {  # shellcheck disable=SC2086
    ssh $SSH_OPTS $SSH_TARGET "$@"
}

r2py() {  # run a tools/*.py with ~/.mojolearn_r2 as an env prefix, never exported here
    _creds="${MOJOLEARN_R2_CREDS:-$HOME/.mojolearn_r2}"
    [ -f "$_creds" ] || { echo "no $_creds" >&2; return 1; }
    (
        # shellcheck disable=SC1090
        . "$_creds"
        R2_ACCOUNT_ID="${R2_ACCOUNT_ID:-}" R2_ACCESS_KEY_ID="${R2_ACCESS_KEY_ID:-}" \
        R2_SECRET_ACCESS_KEY="${R2_SECRET_ACCESS_KEY:-}" R2_BUCKET="${R2_BUCKET:-}" \
            python3 "$@"
    )
}

# ---------------------------------------------------------------------------
# list / reap
# ---------------------------------------------------------------------------
case "${1:-}" in
    list)
        load_key || die "no RunPod key"
        rp_call GET "$RP/pods"
        [ "${RP_CODE#2}" != "$RP_CODE" ] || die "pod listing HTTP $RP_CODE"
        rp_py names | awk -F'\t' '$2 ~ /^mojolearn-cpu-/' ; exit 0 ;;
    reap)
        [ -n "${2:-}" ] || die "usage: reap POD_ID"
        load_key || die "no RunPod key"
        rp_call GET "$RP/pods/$2"
        _n=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("name",""))' "$TMPD/rp.body" 2>/dev/null)
        case "$_n" in mojolearn-cpu-*) ;; *) die "$2 is named '$_n', not mojolearn-cpu-*; not this runner's pod" ;; esac
        delete_pod "$2"; verify_gone "$2"; exit $? ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --lane) shift; LANE="${1:-}" ;;
        --cmd) shift; CMD="${1:-}" ;;
        --cmd-file) shift; CMD_FILE="${1:-}" ;;
        --worktree) shift; WORKTREE="${1:-}" ;;
        --include) shift; INCLUDES="$INCLUDES
${1:-}" ;;
        --build) shift; BUILD="${1:-}" ;;
        --sabotage-build) shift; SAB_BUILD="${1:-}" ;;
        --sabotage-arms) shift; SAB_ARMS="${1:-}" ;;
        --envs) shift; ENVS="${1:-}" ;;
        --vcpu) shift; VCPU="${1:-}" ;;
        --flavors) shift; FLAVORS="${1:-}" ;;
        --lease) shift; LEASE="${1:-}" ;;
        --jobs) shift; JOBS="${1:-}" ;;
        --image) shift; IMAGE="${1:-}" ;;
        --disk) shift; DISK="${1:-}" ;;
        --out) shift; OUT="${1:-}" ;;
        --envcache) ENVCACHE=1 ;;
        --no-envcache) ENVCACHE=0 ;;
        --max-pods) shift; MAX_PODS="${1:-}" ;;
        --stage) shift; STAGE_KEYS="${1:-}" ;;
        --rent) RENT=1 ;;
        -h|--help) sed -n '2,71p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument '$1' (see --help)" ;;
    esac
    shift
done

# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
printf '%s' "$LANE" | grep -Eq '^[a-z0-9][a-z0-9-]{0,30}$' || die "--lane must match [a-z0-9][a-z0-9-]{0,30}"
if [ -n "$CMD_FILE" ]; then
    [ -f "$CMD_FILE" ] || die "--cmd-file $CMD_FILE does not exist"
    CMD=$(cat "$CMD_FILE")
fi
[ -n "$CMD" ] || die "--cmd or --cmd-file is required"
for _n in "$VCPU" "$LEASE" "$DISK" "$MAX_PODS"; do
    printf '%s' "$_n" | grep -Eq '^[0-9]+$' || die "numeric option '$_n' is not a number"
done
[ "$JOBS" = auto ] || { printf '%s' "$JOBS" | grep -Eq '^[1-9][0-9]{0,2}$' && [ "$JOBS" -le 128 ]; } \
    || die "--jobs must be auto or 1..128"
[ "$VCPU" -ge 2 ] && [ "$VCPU" -le 32 ] || die "--vcpu must be 2..32"
[ "$LEASE" -ge 10 ] && [ "$LEASE" -le 180 ] || die "--lease must be 10..180 minutes"
[ "$MAX_PODS" -ge 1 ] && [ "$MAX_PODS" -le 12 ] || die "--max-pods must be 1..12"
printf '%s' "$FLAVORS" | grep -Eq '^cpu[35][cgm](,cpu[35][cgm])*$' || die "--flavors must be cpu3c/cpu3g/cpu3m/cpu5c/cpu5g/cpu5m, comma separated"
printf '%s' "$ENVS" | grep -Eq '^[a-z0-9_-]+(,[a-z0-9_-]+)*$' || die "--envs is a comma separated list of pixi env names"
case ",$ENVS," in *,default,*) ;; *) die "--envs must include default (the build and the command use its python and mojo)" ;; esac
[ -n "$WORKTREE" ] || WORKTREE=$(git rev-parse --show-toplevel 2>/dev/null) || die "not in a git checkout; pass --worktree"
WORKTREE=$(cd "$WORKTREE" && pwd) || die "--worktree $WORKTREE is not a directory"
for _f in $(printf '%s' "$BUILD,$SAB_BUILD" | tr , ' '); do
    # the old per-family host bindings went with the old package: the CPU column is one core C library
    [ "$_f" = host ] || die "--build / --sabotage-build take 'host' (the CPU column's core C library), not '$_f': the per-family host bindings are gone"
done
[ -z "$SAB_BUILD" ] || [ -n "$BUILD" ] || die "--sabotage-build host needs --build host: the check holds the faulted library to the clean one"
if [ -n "$SAB_BUILD" ]; then   # a name that is no arm of the table is refused here, before anything is rented
    python3 "$WORKTREE/tools/ops/native_fault_runner.py" --arms "$SAB_ARMS" --print-patches > /dev/null \
        || die "--sabotage-arms '$SAB_ARMS' is not a comma list of CPU arms of tools/identity_lanes/coverage_sabotage.tsv"
fi
[ -z "$BUILD$SAB_BUILD" ] || [ -f "$WORKTREE/tools/ops/capi_arms.sh" ] || die "no tools/ops/capi_arms.sh in $WORKTREE"
COMMIT=$(git -C "$WORKTREE" rev-parse HEAD) || die "cannot read HEAD of $WORKTREE"
DIRTY=$(git -C "$WORKTREE" status --porcelain --untracked-files=no | wc -l | tr -d ' ')
STAMP=$(date -u +%Y%m%d-%H%M%S)
POD_NAME="mojolearn-cpu-$LANE-$STAMP"
[ -n "$OUT" ] || OUT="$WORKTREE/bench/results/runpod_cpu/$(date -u +%Y-%m-%d_%H%M%S)-$LANE"

# ---------------------------------------------------------------------------
# composed artifacts (dry run and rent alike)
# ---------------------------------------------------------------------------
make_source() {
    ( cd "$WORKTREE" && git ls-files -z -- . ':!bench/results' ':!verification/records' ':!src/checks/native_tests/fixtures/mamba' ':!bench/oracle_*' ':!bench/minentropy_oracle.txt' ':!experiments/six_lane_integration' ':!experiments/performance_ideas/measurements' ) > "$TMPD/files0"
    # The corpus tensors stay home, but its small manifests ship: the old selector's
    # data-file rule (tools/lane_select.py, deleted) read them by path (tools/test_lane_select_harness.py's
    # checks/native_tests/fixtures/mamba/mamba2/*/manifest.json case raised StopIteration on the pod
    # tree, 2026-11-05) and the box's fresh `git add -A` index is all it lists.
    ( cd "$WORKTREE" && git ls-files -z -- ':(glob)src/checks/native_tests/fixtures/mamba/**/manifest.json' ) >> "$TMPD/files0"
    if [ -n "$INCLUDES" ]; then
        printf '%s\n' "$INCLUDES" | while IFS= read -r _inc; do
            [ -n "$_inc" ] || continue
            ( cd "$WORKTREE" && git ls-files -z -- "$_inc" ) >> "$TMPD/files0"
        done
    fi
    python3 - "$WORKTREE" "$TMPD/files0" "$TMPD/src.tgz" <<'PYEOF'
import gzip, hashlib, os, sys, tarfile
root, lst, dest = sys.argv[1:]
names = sorted(set(n for n in open(lst, "rb").read().decode().split("\0") if n))
n = 0
with gzip.GzipFile(dest, "wb", compresslevel=6, mtime=0) as gz, tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
    for name in names:
        p = os.path.join(root, name)
        if not os.path.lexists(p):
            continue                     # tracked but deleted in the working tree
        tf.add(p, arcname=name, recursive=False)
        n += 1
h = hashlib.sha256(open(dest, "rb").read()).hexdigest()
print("%d\t%d\t%s" % (n, os.path.getsize(dest), h))
PYEOF
}

write_create_request() {
    python3 - "$1" "$POD_NAME" "$IMAGE" "$FLAVORS" "$VCPU" "$DISK" "$ROOT/tools/runpod_ssh_bootstrap.sh" <<'PYEOF'
import json, sys
out, name, image, flavors, vcpu, disk, bootstrap = sys.argv[1:]
req = {"name": name, "imageName": image, "computeType": "CPU",
       "cpuFlavorIds": flavors.split(","), "vcpuCount": int(vcpu),
       "containerDiskInGb": int(disk), "volumeInGb": 0, "ports": ["22/tcp"],
       "supportPublicIp": True, "cloudType": "SECURE"}
# A PLAIN IMAGE HAS NO RUNPOD START SCRIPT, so it gets the same ssh bootstrap
# the AMD GPU legs use for rocm/dev images (tools/gemm_remote_leg.sh), after
# curl, which the watchdog and the cache transfers need. The release CPU build
# route (tools/release_linux_build.sh) runs on the pinned rocm/dev-ubuntu-22.04
# image for its GCC 11.4 / ld 2.38 toolchain; nothing it installs is part of
# that toolchain, and the route asserts the compiler and linker versions.
if image.startswith(("rocm/dev-", "ubuntu:", "ubuntu@")):
    pre = ("export DEBIAN_FRONTEND=noninteractive\n"
           "if ! command -v curl >/dev/null || [ ! -x /usr/sbin/sshd ]; then\n"
           "  apt-get -o Acquire::Retries=2 update && apt-get -o Acquire::Retries=2 install -y --no-install-recommends curl ca-certificates openssh-server\n"
           "fi\n")
    req["dockerEntrypoint"] = ["/bin/bash", "-lc"]
    req["dockerStartCmd"] = [pre + open(bootstrap).read()]
open(out, "w").write(json.dumps(req, indent=2) + "\n")
PYEOF
}

write_box_script() {
    cat > "$TMPD/box.sh.in" <<'BOX_EOF'
#!/bin/bash
# Written by tools/runpod_cpu_leg.sh; runs DETACHED on the pod.
set -u
R=@BOXREPO@
OUT=/root/leg_out
mkdir -p /root/results-cpu-leg
ln -s /root/results-cpu-leg "$OUT"
MAP=/root/.mojolearn_cache/urls.tsv
C=/root/.mojolearn_cache/work
PIXIVER=@PIXIVER@
mkdir -p "$OUT" "$C"
ph() { printf '%s\t%s\n' "$1" "$(date +%s)" >> "$OUT/phases.tsv"; }
note() { printf '%s\n' "$*" >> "$OUT/cache.tsv"; }
url() { [ -f "$MAP" ] || return 0; awk -F'\t' -v k="$1" -v n="$2" -v v="$3" '$1==k && $2==n && $3==v {print $4; exit}' "$MAP"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
fetch_verified() {   # kind name dest: GET the sidecar and the object; the bytes must hash to the sidecar
    _g=$(url "$1" "$2.tar" get); _s=$(url "$1" "$2.sha" get)
    [ -n "$_g" ] && [ -n "$_s" ] || return 1
    curl -fsS --retry 3 -o "$C/$2.sha" "$_s" || return 1
    curl -fsS --retry 3 -o "$3" "$_g" || return 1
    if [ "$(sha "$3")" != "$(cut -c1-64 "$C/$2.sha")" ]; then
        note "$1:$2	REJECTED	sha256 mismatch"; rm -f "$3"; return 1
    fi
}
upload_verified() {  # kind name file: the object first, the sidecar LAST
    _p=$(url "$1" "$2.tar" put); _ps=$(url "$1" "$2.sha" put)
    [ -n "$_p" ] && [ -n "$_ps" ] || return 1
    sha "$3" > "$C/$2.sha.up"
    curl -fsS --retry 3 -T "$3" -o /dev/null "$_p" || return 1
    curl -fsS --retry 3 -T "$C/$2.sha.up" -o /dev/null "$_ps" || return 1
}
cd "$R" || { echo 9 > "$OUT/cmd.exit"; touch "$OUT/DONE"; exit 9; }
{ uname -a; nproc; grep -m1 'model name' /proc/cpuinfo; grep -o -m1 -w avx2 /proc/cpuinfo; head -4 /etc/os-release; free -g | head -2; df -h /root | tail -1; } > "$OUT/box.txt" 2>&1

ph env_start
export PIXI_HOME=/root/.pixi PIXI_NO_PATH_UPDATE=1
mkdir -p /root/.pixi/bin
PIXI=/root/.pixi/bin/pixi
pixi_state=miss
if fetch_verified pixi pixi "$C/pixi.bin"; then
    install -m 755 "$C/pixi.bin" "$PIXI" && pixi_state=restored
fi
if [ ! -x "$PIXI" ]; then
    for _try in 1 2 3; do
        curl -fsSL --max-time 300 https://pixi.sh/install.sh | PIXI_VERSION="$PIXIVER" bash >> "$OUT/pixi_install.log" 2>&1
        [ -x "$PIXI" ] && break
        sleep 10
    done
fi
export PATH="$R/.pixi/envs/default/bin:/root/.pixi/bin:$PATH"
pv=$("$PIXI" --version 2>/dev/null | awk '{print $2}')
note "pixi	$pixi_state	version=$pv"
: > "$C/envs_to_upload"
for E in $(echo "@ENVS@" | tr , ' '); do
    t0=$(date +%s); st=miss
    if [ "@ENVCACHE@" = 1 ] && fetch_verified env "$E" "$C/$E.tar.gz"; then
        mkdir -p "$R/.pixi/envs" && rm -rf "$R/.pixi/envs/$E" && tar -C "$R/.pixi/envs" -xzf "$C/$E.tar.gz" && st=restored
        rm -f "$C/$E.tar.gz"
    fi
    t1=$(date +%s)
    # ALWAYS run the locked install: on a restored env it must be a no-op, and
    # its seconds say whether pixi accepted the restored prefix.
    "$PIXI" install --locked -e "$E" > "$OUT/pixi_env_$E.log" 2>&1
    rc=$?
    t2=$(date +%s)
    note "env:$E	$st	install_rc=$rc	restore_s=$((t1 - t0))	pixi_install_s=$((t2 - t1))"
    if [ "@ENVCACHE@" = 1 ] && [ "$st" = miss ] && [ "$rc" = 0 ] && [ "$pv" = "$PIXIVER" ]; then echo "$E" >> "$C/envs_to_upload"; fi
done
"$R/.pixi/envs/default/bin/python3" -c 'import numpy, sys; print(sys.version.split()[0], numpy.__version__)' >> "$OUT/box.txt" 2>&1
# AN ENV THAT INSTALLS IS NOT AN ENV THAT RUNS. On 2026-09-15 `pixi install
# --locked` succeeded on a glibc 2.31 image whose mojo then could not load
# (GLIBC_2.35 not found), and both envs were uploaded. Nothing uploads unless
# the toolchain answers here.
if "$R/.pixi/envs/default/bin/mojo" --version >> "$OUT/box.txt" 2>&1; then
    note "toolchain	ok	$("$R/.pixi/envs/default/bin/mojo" --version 2>&1 | grep -m1 Mojo)"
else
    note "toolchain	BROKEN	mojo --version failed; no env is uploaded"
    : > "$C/envs_to_upload"
fi
ph env_end

ph build_start
PY="$R/.pixi/envs/default/bin/python3"
export MOJOLEARN_NUMERIC_MODE=identical MOJOLEARN_BUILD_JOBS=@JOBS@ MOJOLEARN_LINUX_CPU=x86-64-v3
# ONE COMPILER THREAD PER UNIT, UNITS SIDE BY SIDE (Andrew 2026-12-06): each build below compiles with one
# thread, so the builds run UNITS at a time: --jobs, else tools/build_sizing.py on this
# pod (every usable core, cgroup quota respected, bounded by memory per unit).
UNITS=@JOBS@
if [ "$UNITS" = auto ]; then
    BUILD_JOBS=
    eval "$("$PY" tools/build_sizing.py --jobs auto --shell)"
    UNITS=${BUILD_JOBS:-1}
fi
echo "build units at once: $UNITS, compiler threads per unit: ${MOJOLEARN_COMPILE_JOBS:-1}" | tee -a "$OUT/build_units.txt"
# THE CPU COLUMN'S CORE C LIBRARY (lane old-python-core r3 S, 2026-12-08; the per-family host bindings and their R2
# binding cache went with the old package): --build host and --sabotage-build host are two arms of ONE
# tools/ops/capi_arms.sh call (tools/ops/capi_build.sh --target host, its --out-dir per arm), side by
# side when the pod's memory admits them (tools/ops/box_mem_sched.sh; a full library peaked at 93 GiB), else one after
# the other. The sabotage arm's sources are a copy of this tree with the fault patches applied (the product holds no
# fault define). The command gets the production arm as MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME and the sabotage arm's
# directory as MOJOLEARN_SABOTAGE_LIB_DIR.
ARMS=()
[ -z "@BUILD@" ] || ARMS+=(host)
if [ -n "@SABBUILD@" ]; then
    . tools/ops/patched_tree.sh
    # the patch paths hold no blank: split into words on purpose
    # shellcheck disable=SC2086
    { patches=$("$PY" tools/ops/native_fault_runner.py --arms "@SABARMS@" --print-patches) \
        && patched_tree_make "$R" "$R/build/faulted-tree" $patches; } > "$OUT/faulted_tree.log" 2>&1
    rc=$?
    printf 'build\tfaulted-tree\t%s\t-\n' "$rc" >> "$OUT/status.tsv"
    [ "$rc" != 0 ] || ARMS+=(--tree "sabotage=$R/build/faulted-tree" sabotage)
fi
if [ ${#ARMS[@]} -gt 0 ]; then
    t=$(date +%s)
    env MOJOLEARN_SCHED_HOME="$R/build/.sched" bash tools/ops/capi_arms.sh --target host --mode identical \
        --out-root "$R/build/capi-arms" "${ARMS[@]}" > "$OUT/build_capi_arms.log" 2>&1
    rc=$?
    printf 'build\tcapi-arms:%s\t%s\t%s\n' "${ARMS[*]}" "$rc" "$(( $(date +%s) - t ))" >> "$OUT/status.tsv"
    cp "$R/build/capi-arms/arms.tsv" "$OUT/capi_arms.tsv" 2> /dev/null
    for a in host sabotage; do cp "$R/build/capi-arms/$a/build.log" "$OUT/build_capi_$a.log" 2> /dev/null; done
fi
[ -f "$R/build/capi-arms/host/arm.env" ] && while IFS= read -r kv; do export "$kv"; done < "$R/build/capi-arms/host/arm.env"
[ -f "$R/build/capi-arms/sabotage/arm.env" ] && export MOJOLEARN_SABOTAGE_LIB_DIR="$R/build/capi-arms/sabotage"
sha256sum "$R"/build/capi-arms/*/libmojolearn_core.so > "$OUT/so_sha256.txt" 2>/dev/null
ph build_end

# THE NEGATIVE CONTROL'S VERDICT (--sabotage-build): the arms' verify tests on both libraries, every one must differ. A
# library that did not build, or the same library twice, is a failure, never a pass.
if [ -n "@SABBUILD@" ]; then
    ph fault_start
    if [ -f "$R/build/capi-arms/host/arm.env" ] && [ -f "$R/build/capi-arms/sabotage/arm.env" ]; then
        "$PY" tools/ops/native_fault_runner.py --arms "@SABARMS@" --lib-dir "$R/build/capi-arms/host" \
            --faulted-lib-dir "$R/build/capi-arms/sabotage" --out "$OUT/faulted" > "$OUT/faulted.log" 2>&1
        echo $? > "$OUT/faulted.exit"
    else
        echo "the clean or the faulted library did not build: faulted_tree.log, build_capi_arms.log" > "$OUT/faulted.log"
        echo 2 > "$OUT/faulted.exit"
    fi
    ph fault_end
fi

# (The host math library step, libMojolearnMath.so built by bindings/portable_math/stage.py for the old package's
# import, went with the old package, lane old-python-core r3 DEL 2026-12-08: the command loads the core C library
# through the Python adapter python_capi/.)

ph run_start
export MOJOLEARN_COMMIT=@COMMIT@ PYTHONPATH="$R/python_capi" LEG_OUT="$OUT"
# busy cores of total while the command runs (Andrew's rule: every report on a rented host states it): one sample per
# minute, "<epoch>\t<busy cores x10>\t<cores>" lines in $OUT/busy.tsv. rel-fix-3: busy is the pod's own CPU time per
# wall second and the total its allocation (tools/ops/allocation.py `usage` and `cores`: the cgroup v2/v1
# counter and quota); it was the host's /proc/stat share times nproc, the host's visible CPUs.
( exec > /dev/null 2>&1 < /dev/null; AP="$R/tools/ops/allocation.py"; n=$(python3 -I "$AP" cores || nproc)
  a=$(python3 -I "$AP" usage)
  while [ ! -f "$OUT/cmd.exit" ]; do
      sleep 60; b=$(python3 -I "$AP" usage)
      echo "$a $b" | awk -v t="$(date +%s)" -v n="$n" 'NF == 6 && $4 > $1 && $5 >= $2 {
          printf "%s\t%d\t%s\n", t, 10 * ($5 - $2) / ($4 - $1), n }' >> "$OUT/busy.tsv"
      a=$b
  done ) &
bash /root/leg_user_cmd.sh > "$OUT/cmd.log" 2>&1
echo $? > "$OUT/cmd.exit"
ph run_end

ph upload_start
while IFS= read -r E; do
    [ -n "$E" ] || continue
    t=$(date +%s)
    if command -v pigz > /dev/null 2>&1; then Z="pigz -1"; else Z="gzip -1"; fi
    tar -C "$R/.pixi/envs" -cf - "$E" | $Z > "$C/$E.tar.gz"
    sz=$(stat -c %s "$C/$E.tar.gz")
    if [ "$sz" -ge 5000000000 ]; then
        note "env:$E	not-uploaded	bytes=$sz exceeds one R2 PUT"
    elif upload_verified env "$E" "$C/$E.tar.gz"; then
        note "env:$E	uploaded	bytes=$sz	seconds=$(( $(date +%s) - t ))"
    else
        note "env:$E	upload-failed	bytes=$sz"
    fi
    rm -f "$C/$E.tar.gz"
done < "$C/envs_to_upload"
if [ "$pixi_state" = miss ] && [ "$pv" = "$PIXIVER" ]; then
    if upload_verified pixi pixi "$PIXI"; then note "pixi	uploaded	bytes=$(stat -c %s "$PIXI")"; else note "pixi	upload-failed"; fi
fi
ph upload_end
touch "$OUT/DONE"
BOX_EOF
    # A '|' or '&' in a substituted value would break sed; refuse rather than mangle.
    for _v in "$SAB_ARMS" "$ENVS" "$BUILD" "$SAB_BUILD"; do
        case "$_v" in *'|'*|*'&'*|*'\'*) die "a value contains | & or backslash: $_v" ;; esac
    done
    sed -e "s|@BOXREPO@|$BOX_REPO|g" -e "s|@PIXIVER@|$PIXI_VERSION|g" -e "s|@ENVCACHE@|$ENVCACHE|g" \
        -e "s|@ENVS@|$ENVS|g" -e "s|@JOBS@|$JOBS|g" -e "s|@BUILD@|$BUILD|g" \
        -e "s|@SABBUILD@|$SAB_BUILD|g" -e "s|@SABARMS@|$SAB_ARMS|g" -e "s|@COMMIT@|$COMMIT|g" \
        "$TMPD/box.sh.in" > "$TMPD/box.sh"
    if grep -n '@[A-Z]*@' "$TMPD/box.sh"; then die "unsubstituted placeholder in the box script"; fi
    [ "$(grep -c "$COMMIT" "$TMPD/box.sh")" -ge 1 ] || die "the commit did not land in the box script"
    bash -n "$TMPD/box.sh" || die "the box script is not valid bash"
    printf '%s\n' "$CMD" > "$TMPD/user_cmd.sh"
    bash -n "$TMPD/user_cmd.sh" || die "--cmd is not valid bash"
}

# ---------------------------------------------------------------------------
# teardown: runs on EVERY exit once a pod id exists
# ---------------------------------------------------------------------------
write_timings() {
    [ -n "$T_POST" ] || return 0
    python3 - "$OUT" "$T_POST" "${T_SSH:-}" "${T_ARMED:-}" "${T_STAGED:-}" "${T_DONE:-}" "${T_FETCHED:-}" \
        "${T_DEL0:-}" "${T_DEL1:-}" "${COST_HR:-}" "${BOX_SKEW:-0}" <<'PYEOF'
import os, sys
out, post, ssh, armed, staged, done, fetched, del0, del1, cost, skew = sys.argv[1:]
f = lambda s: float(s) if s else None
post, ssh, armed, staged, done, fetched, del0, del1 = map(f, (post, ssh, armed, staged, done, fetched, del0, del1))
skew = float(skew or 0)
ph = {}
p = os.path.join(out, "remote", "leg_out", "phases.tsv")
if os.path.exists(p):
    for line in open(p):
        k, v = line.split("\t")
        ph[k] = float(v) - skew          # box clock to Mac clock
rows = []
def span(name, a, b):
    rows.append((name, "%.0f" % (b - a) if a is not None and b is not None else "n/a"))
span("create (POST to ssh up)", post, ssh)
span("arm (on-pod watchdog)", ssh, armed)
span("stage (source + R2 URL maps)", armed, staged)
span("env (pixi binary + envs)", ph.get("env_start"), ph.get("env_end"))
span("build (core C library)", ph.get("build_start"), ph.get("build_end"))
span("negative control (--sabotage-build)", ph.get("fault_start"), ph.get("fault_end"))
span("run (command)", ph.get("run_start"), ph.get("run_end"))
span("create to first result (POST to command end)", post, ph.get("run_end"))
span("cache upload (misses only)", ph.get("upload_start"), ph.get("upload_end"))
span("fetch", done, fetched)
span("teardown (DELETE to verified gone)", del0, del1)
span("billed (POST to verified gone)", post, del1)
b = os.path.join(out, "remote", "leg_out", "busy.tsv")
samples = [line.split("\t") for line in open(b)] if os.path.exists(b) else []
if samples:
    busy = [int(x[1]) / 10.0 for x in samples]
    rows.append(("busy cores of total (command, 1 sample/min)", "mean %.1f max %.1f of %s over %d sample(s)" % (
        sum(busy) / len(busy), max(busy), samples[-1][2].strip(), len(busy))))
else:
    rows.append(("busy cores of total (command, 1 sample/min)", "no sample (command under 60 s)"))
with open(os.path.join(out, "timings.tsv"), "w") as fh:
    for k, v in rows:
        fh.write("%s\t%s\n" % (k, v))
        print("  %-48s %s s" % (k, v))
if cost and post and del1:
    usd = float(cost) * (del1 - post) / 3600.0
    line = "spend\t$%.4f at $%s/hr" % (usd, cost)
    open(os.path.join(out, "timings.tsv"), "a").write(line + "\n")
    print("  " + line.replace("\t", " "))
PYEOF
}

# Retain the leg's RESULTS BUNDLE before deletion (AGENTS.md "What a run keeps", Andrew 2026-12-04): results JSON/TSV,
# cmd.exit, the phase and busy-cores records, log tails with their first error block; never
# native libraries, source copies, compiler caches or full logs (tools/box_persist_run.sh --bundle-tar, streamed to the
# box on ssh stdin). Symbolic links are
# not followed, so a fault-arm checkout's .pixi link to the shared compiler cache is never walked.
retain_results() {
    [ "${RESULTS_RETAINED:-0}" = 1 ] && return 0
    [ -n "${SSH_TARGET:-}" ] || return 0  # no work was staged before SSH
    mkdir -p "$OUT/remote/leg_out"
    bssh 'set -o pipefail; if [ -d /root/leg_out ]; then cp /root/leg_box.log /root/leg_out/ 2>/dev/null || true; fi; mkdir -p /root/leg_out; { date -u; uname -a; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null; } > /root/leg_out/retention-hardware.txt; r=$(cd /root/leg_out && pwd -P) && bash -s -- --bundle-tar "$r" . | gzip -c > /root/results-cpu-leg-retained.tgz && sha256sum /root/results-cpu-leg-retained.tgz' \
        < "$ROOT/tools/box_persist_run.sh" > "$OUT/retention-remote.sha256" 2> "$OUT/retention.log" || return 1
    bssh 'cat /root/results-cpu-leg-retained.tgz' > "$OUT/results-complete.tgz" 2>> "$OUT/retention.log" || return 1
    local expected actual
    expected=$(awk 'NR==1 {print $1}' "$OUT/retention-remote.sha256")
    actual=$(shasum -a 256 "$OUT/results-complete.tgz" | awk '{print $1}')
    [ -n "$expected" ] && [ "$expected" = "$actual" ] || return 1
    gzip -t "$OUT/results-complete.tgz" 2>> "$OUT/retention.log" || return 1
    tar xzf "$OUT/results-complete.tgz" -C "$OUT/remote/leg_out" 2>> "$OUT/retention.log" || return 1
    local key="measurements/runpod-cpu/$POD_NAME/results-complete.tgz"
    sh "$ROOT/tools/dataset_store.sh" put-file "$OUT/results-complete.tgz" "$key" >> "$OUT/retention.log" 2>&1 || return 1
    printf '%s\n' "$key" > "$OUT/R2_OK"
    RESULTS_RETAINED=1
}

teardown() {
    _rc=$?
    trap - EXIT INT TERM
    if [ -n "$POD_ID" ]; then
        echo
        echo "== teardown (exit $_rc) =="
        bssh 'rm -f /root/.mojolearn_cache/urls.tsv' > /dev/null 2>&1 || true
        if retain_results; then
            T_DEL0=$(now)
            delete_pod "$POD_ID"
            if verify_gone "$POD_ID"; then
                POD_TERMINATED=1
                if [ -n "${ARCHIVE_STATE:-}" ] && [ -d "$ARCHIVE_STATE" ]; then
                    mv "$ARCHIVE_STATE" "$ARCHIVE_STATE.down-$(date -u +%Y%m%dT%H%M%SZ)"
                fi
            fi
            T_DEL1=$(now)
        else
            echo "RESULT RETENTION FAILED; refusing deletion. Box lease remains armed; retry retention before expiry."
            _rc=1
        fi
        { echo "pod=$POD_ID"; echo "name=$POD_NAME"; echo "terminated_verified=$POD_TERMINATED"; echo "exit=$_rc"; echo "at=$(date -u +%FT%TZ)"; } >> "$OUT/teardown.txt"
        write_timings
    fi
    if [ -n "$DEADMAN_PID" ]; then
        if [ "$CREATE_ATTEMPTED" = 0 ] || [ "$POD_TERMINATED" = 1 ]; then
            pkill -P "$DEADMAN_PID" 2>/dev/null || true
            kill "$DEADMAN_PID" 2>/dev/null && echo "  dead-man cancelled (pid $DEADMAN_PID)"
            rm -rf "$DEADMAN_DIR"
        else
            echo "  ##########################################################"
            echo "  # ${POD_ID:-$POD_NAME (create outcome unresolved)} WAS NOT CONFIRMED GONE. The dead-man stays armed"
            echo "  # (pid $DEADMAN_PID), including its credential and name lookup."
            echo "  # Inspect with: bash tools/runpod_cpu_leg.sh list; reap the matching pod ID."
            echo "  ##########################################################"
        fi
    fi
    if [ "$CREATE_ATTEMPTED" = 1 ] && [ "$POD_TERMINATED" != 1 ]; then
        [ "$_rc" != 0 ] || _rc=1
        { echo "pod=${POD_ID:-unknown}"; echo "name=$POD_NAME";
          echo "create_attempted=1"; echo "terminated_verified=0";
          echo "deadman_retained=$DEADMAN_DIR"; echo "exit=$_rc"; } >> "$OUT/teardown.txt"
    fi
    rm -rf "$TMPD"
    exit "$_rc"
}

# ---------------------------------------------------------------------------
# plan (both modes)
# ---------------------------------------------------------------------------
echo "== runpod_cpu_leg: lane $LANE, $([ "$RENT" = 1 ] && echo RENT || echo 'DRY RUN') =="
echo "  worktree $WORKTREE  commit $(printf '%s' "$COMMIT" | cut -c1-12)  dirty tracked files: $DIRTY"
echo "  pod $POD_NAME  image $IMAGE  flavors $FLAVORS  vCPU $VCPU  disk ${DISK}GB  lease ${LEASE}m"
echo "  envs $ENVS  build [$BUILD]  sabotage-build [$SAB_BUILD]  jobs $JOBS  envcache=$ENVCACHE"
SRC=$(make_source) || die "the source tarball did not build"
echo "  source: $(echo "$SRC" | cut -f1) files, $(echo "$SRC" | cut -f2) bytes gz, sha256 $(echo "$SRC" | cut -f3 | cut -c1-16)"
[ "$(echo "$SRC" | cut -f2)" -le 100000000 ] || die "the source tarball is over 100 MB (2026-12-03: 50 -> 100, the tree ships 59 MB); the uplink is the rental's bottleneck (leg-archive-uplink-limit)"
write_box_script
write_create_request "$TMPD/create.json"
echo "  box script OK (bash -n, no placeholder, commit baked in); create request: $(tr -d ' \n' < "$TMPD/create.json")"
python3 "$ROOT/tools/runpod_cpu_cache.py" keys --repo "$WORKTREE" --envs "$ENVS" --prefix "$BOX_REPO" \
    --image "$IMAGE" --pixi-version "$PIXI_VERSION" | grep -v '^#' | sed 's/^/  cache key: /'
write_deadman "$TMPD/dm-check" 60 || die "the dead-man script did not compose"
rm -rf "$TMPD/dm-check"
echo "  dead-man composes (sh -n)"

if [ "$RENT" != 1 ]; then
    if load_key; then
        rp_call GET "$RP/pods"
        echo "  pod listing HTTP $RP_CODE; mojolearn-cpu pods live:"
        rp_py names | awk -F'\t' '$2 ~ /^mojolearn-cpu-/ {print "    " $0}'
        _lane_live=$(rp_py names | awk -F'\t' -v p="mojolearn-cpu-$LANE-" 'index($2, p) == 1' | wc -l | tr -d ' ')
        [ "$_lane_live" = 0 ] || echo "  A RENT NOW WOULD REFUSE: $_lane_live pod(s) with lane tag $LANE are live"
    else
        echo "  no RunPod key here; a rent would refuse"
    fi
    if r2py "$ROOT/tools/runpod_cpu_cache.py" status --repo "$WORKTREE" --envs "$ENVS" --prefix "$BOX_REPO" \
            --image "$IMAGE" --pixi-version "$PIXI_VERSION" > "$TMPD/status" 2>&1; then
        sed 's/^/  R2 /' "$TMPD/status"
    else
        echo "  R2 status unavailable: $(tail -1 "$TMPD/status")"
    fi
    echo
    echo "DRY RUN: nothing was created and nothing was billed. Add --rent to create the pod."
    rm -rf "$TMPD"
    exit 0
fi

# ---------------------------------------------------------------------------
# RENT
# ---------------------------------------------------------------------------
load_key || die "no RunPod key (MOJOLEARN_RUNPOD_KEY_FILE or ~/.mojolearn_runpod_key)"
[ -f "${MOJOLEARN_R2_CREDS:-$HOME/.mojolearn_r2}" ] || die "no R2 credentials; the caches are the point of this runner"
mkdir -p "$OUT" || die "cannot create $OUT"
trap teardown EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cp "$TMPD/create.json" "$OUT/create_request.json"
cp "$TMPD/box.sh" "$OUT/box_script.sh"
cp "$TMPD/user_cmd.sh" "$OUT/user_cmd.sh"
{ echo "lane=$LANE"; echo "commit=$COMMIT"; echo "dirty_tracked=$DIRTY"; echo "worktree=$WORKTREE"; echo "source=$SRC"; } > "$OUT/leg.txt"

say "pre-flight: pods on this account"
rp_call GET "$RP/pods"
case "$RP_CODE" in 2*) ;; *) die "pod listing HTTP $RP_CODE; a runner that cannot list cannot verify a delete" ;; esac
rp_py names | awk -F'\t' '$2 ~ /^mojolearn-cpu-/ {print "    " $0}'
_lane_live=$(rp_py names | awk -F'\t' -v p="mojolearn-cpu-$LANE-" 'index($2, p) == 1' | wc -l | tr -d ' ')
[ "$_lane_live" = 0 ] || die "a pod with lane tag $LANE is already live; one pod per lane (bash tools/runpod_cpu_leg.sh list)"
_all_live=$(rp_py names | awk -F'\t' '$2 ~ /^mojolearn-cpu-/' | wc -l | tr -d ' ')
[ "$_all_live" -lt "$MAX_PODS" ] || die "$_all_live mojolearn-cpu pods are live, the cap is $MAX_PODS"

DEADMAN_DIR="${TMPDIR:-/tmp}/mojolearn-cpu-deadman-$$"
_dm_secs=$(( READY_TIMEOUT + LEASE * 60 + 600 ))
# THE ONE DEAD-MAN (tools/deadman_lib.sh): the pod's kill script (write_deadman, composed with no wait of its own) is
# run by the shared timer at the deadline, and the pod is in the list tools/deadman.sh shows. This leg's deadline is
# fixed at launch (--lease): the registry names no command that moves it.
write_deadman "$DEADMAN_DIR" 0 || die "the dead-man did not compose; nothing created"
deadman_arm "$POD_NAME" runpod "$DEADMAN_DIR" "$DEADMAN_DIR/deadman.sh" $(( $(now) + _dm_secs )) \
    "the watchdog tools/runpod_guard.sh puts on the pod deletes it at its lease end (fixed at launch: --lease)" "" \
    || die "the dead-man did not start; nothing created"
DEADMAN_PID=$(cat "$DEADMAN_DIR/deadman.pid")
say "dead-man ARMED before the create: pid $DEADMAN_PID, fires in ${_dm_secs}s, keyed by $POD_NAME"

say "creating $POD_NAME. THE BILL STARTS HERE."
T_POST=$(now)
# A timeout or malformed response does not establish that no pod was created.
CREATE_ATTEMPTED=1
rp_call POST "$RP/pods" "$TMPD/create.json"
CREATE_HTTP=$RP_CODE
cp "$TMPD/rp.body" "$OUT/create_response.json"
POD_ID=$(rp_py id)
if [ -z "$POD_ID" ]; then
    rp_call GET "$RP/pods"
    POD_ID=$(rp_py byname "$POD_NAME" | awk '{print $1}')
    [ -n "$POD_ID" ] && { printf '%s\n' "$POD_ID" > "$DEADMAN_DIR/pod_id.txt"; die "create response unparsed but $POD_ID exists by name; tearing it down"; }
    die "create outcome unresolved (POST HTTP $CREATE_HTTP); local dead-man remains armed by name $POD_NAME"
fi
printf '%s\n' "$POD_ID" > "$DEADMAN_DIR/pod_id.txt"
printf '%s\n' "$POD_ID" > "$OUT/pod_id.txt"
cp "$OUT/create_response.json" "$TMPD/rp.body"
COST_HR=$(rp_py cost)
say "pod $POD_ID created. COST \$${COST_HR:-?}/hr"

# CPU creation still uses the supported v1 CPU schema, but its legacy status
# endpoint returned 403 for a live pod on 2026-10-29. The v2 status response
# supplies ssh.direct and the shared parser already validates that shape.
# Switch before readiness, guard readback and later lifecycle operations;
# never interpret a deprecated-endpoint failure as a dead or unready pod.
rp_select_api 2
_deadline=$(( $(now) + READY_TIMEOUT ))
while [ "$(now)" -lt "$_deadline" ]; do
    rp_call GET "$RP/pods/$POD_ID"
    [ -n "$COST_HR" ] || COST_HR=$(rp_py cost)
    SSH_TARGET=$(rp_py ssh)
    if [ -n "$SSH_TARGET" ] && bssh 'echo SSH-OK' 2>/dev/null | grep -q SSH-OK; then break; fi
    SSH_TARGET=""
    sleep 10
done
[ -n "$SSH_TARGET" ] || die "READY TIMEOUT: no ssh after ${READY_TIMEOUT}s"
T_SSH=$(now)
cp "$TMPD/rp.body" "$OUT/pod_ready.json"
say "ssh up ($SSH_TARGET) after $((T_SSH - T_POST))s; cost \$${COST_HR:-?}/hr"
ARCHIVE_STATE="${MOJOLEARN_DEVPOD_STATE:-$HOME/mojolearn-evidence/devpods}/cpu-$LANE-$POD_ID"
mkdir -p "$ARCHIVE_STATE"
{ printf 'PROVIDER=runpod\nPOD_ID=%q\nSSH_TARGET=%q\nOWNER=%q\nRUNPOD_API_VERSION=2\n' "$POD_ID" "$SSH_TARGET" "cpu-leg:$LANE"; } > "$ARCHIVE_STATE/state.env"


say "arming the ON-POD watchdog ($LEASE minutes)"
_hp=$(printf '%s' "$SSH_TARGET" | awk '{print "[" substr($3, index($3, "@") + 1) "]:" $2}')
ssh-keygen -R "$_hp" > /dev/null 2>&1 || true     # runpod_guard.sh uses accept-new; a reused ip:port must not refuse it
if ! MOJOLEARN_LEASE_DIR="$OUT/lease" sh "$ROOT/tools/runpod_guard.sh" arm "$POD_ID" "$SSH_TARGET" "$LEASE" > "$OUT/arm.log" 2>&1; then
    sed 's/^/    /' "$OUT/arm.log"; die "ARM REFUSED; the pod is not used"
fi
bssh "p=\$(cat /tmp/mojolearn-lease.pid 2>/dev/null); kill -0 \"\$p\" 2>/dev/null && echo WATCHDOG_ALIVE pid=\$p; grep -o 'sleep [0-9]*' /tmp/mojolearn-lease.sh; grep -c $POD_ID /tmp/mojolearn-lease.sh; $(pod_token_check_cmd "$POD_ID")" > "$OUT/watchdog_check.txt" 2>&1
sed 's/^/    /' "$OUT/watchdog_check.txt"
grep -q WATCHDOG_ALIVE "$OUT/watchdog_check.txt" && grep -q TOKEN_GET_200 "$OUT/watchdog_check.txt" \
    || die "the on-pod watchdog is not alive or its token does not answer 200"
T_ARMED=$(now)

say "staging the source ($(echo "$SRC" | cut -f2) bytes)"
bssh "rm -rf $BOX_REPO /root/leg_out /root/.mojolearn_cache && mkdir -p $BOX_REPO && cat > /root/src.tgz" < "$TMPD/src.tgz" || die "source upload failed"
_rsha=$(bssh "sha256sum /root/src.tgz | cut -c1-64; tar -xzf /root/src.tgz -C $BOX_REPO && rm -f /root/src.tgz && echo UNPACKED" 2>&1)
[ "$(echo "$_rsha" | head -1)" = "$(echo "$SRC" | cut -f3)" ] && echo "$_rsha" | grep -q UNPACKED \
    || die "source sha256 differs on the box or did not unpack: $_rsha"
BOX_SKEW=$(( $(bssh 'date +%s') - $(now) ))
echo "box_clock_minus_mac=$BOX_SKEW" >> "$OUT/leg.txt"
_exp=$(( LEASE * 60 + 1800 ))
if ! r2py "$ROOT/tools/runpod_cpu_cache.py" plan --repo "$WORKTREE" --envs "$ENVS" --prefix "$BOX_REPO" \
        --image "$IMAGE" --pixi-version "$PIXI_VERSION" --expires "$_exp" > "$TMPD/cachemap" 2> "$OUT/cache_plan.log"; then
    echo "  cache plan failed: $(tail -1 "$OUT/cache_plan.log"); the box installs from scratch"
    : > "$TMPD/cachemap"
fi
chmod 600 "$TMPD/cachemap"
grep '^#key' "$TMPD/cachemap" > "$OUT/cache_keys.tsv" || true
say "$(tail -1 "$OUT/cache_plan.log")"
{ printf 'umask 077\nmkdir -p /root/.mojolearn_cache\ncat > /root/.mojolearn_cache/urls.tsv <<'"'"'CACHE_MAP_EOF'"'"'\n'
  cat "$TMPD/cachemap"
  printf 'CACHE_MAP_EOF\necho CACHE_MAP_OK\n'
} | bssh 'sh -s' | grep -q CACHE_MAP_OK || die "the cache URL map did not land"
rm -f "$TMPD/cachemap"
# (The binding cache map, tools/bincache_leg.sh stage / promote for the old per-family host bindings and the
# --release-bincache / --no-bincache flags, went with the old package, lane old-python-core r3 DEL 2026-12-08: the
# core C library is built by tools/ops/capi_arms.sh.)
if [ -n "$STAGE_KEYS" ]; then
    say "staging R2 keys: $STAGE_KEYS"
    # shellcheck disable=SC2086
    MOJOLEARN_STAGE_STRICT=1 MOJOLEARN_STAGE_BOX_REPO="$BOX_REPO" sh "$ROOT/tools/stage_from_r2.sh" "$SSH_TARGET" $STAGE_KEYS \
        > "$OUT/stage_r2.log" 2>&1 || die "R2 STAGING FAILED (strict): $(tail -1 "$OUT/stage_r2.log")"
    say "$(tail -1 "$OUT/stage_r2.log")"
fi
bssh 'umask 022; cat > /root/leg_box.sh' < "$TMPD/box.sh" || die "box script upload failed"
bssh 'umask 022; cat > /root/leg_user_cmd.sh' < "$TMPD/user_cmd.sh" || die "command upload failed"
T_STAGED=$(now)

say "starting the box pipeline (env, build, command, cache upload)"
bssh 'nohup bash /root/leg_box.sh > /root/leg_box.log 2>&1 < /dev/null & echo STARTED' | grep -q STARTED || die "the box pipeline did not start"
_poll_end=$(( T_ARMED + LEASE * 60 - 300 ))
_seen=0; _fails=0
while :; do
    sleep 20
    # ONLY AN SSH FAILURE COUNTS. The remote command ends in `true`: on
    # 2026-09-15 it ended in `[ -f DONE ] && echo`, which exits 1 on every
    # poll before DONE, so 15 ordinary polls read as 15 failures and the
    # runner tore the pod down in the middle of the cache upload.
    _o=$(bssh 'cat /root/leg_out/phases.tsv 2>/dev/null; if [ -f /root/leg_out/DONE ]; then echo __DONE__; fi; true' 2>/dev/null)
    if [ $? = 0 ]; then _fails=0; else _fails=$((_fails + 1)); fi
    _n=$(printf '%s\n' "$_o" | grep -c "	")
    if [ "$_n" -gt "$_seen" ]; then
        printf '%s\n' "$_o" | grep "	" | tail -n $((_n - _seen)) | while IFS="	" read -r _k _t; do say "  box: $_k"; done
        _seen=$_n
    fi
    printf '%s\n' "$_o" | grep -q __DONE__ && break
    [ "$_fails" -lt 15 ] || { say "15 polls failed in a row; fetching what exists"; break; }
    [ "$(now)" -lt "$_poll_end" ] || { say "the lease is nearly spent; fetching what exists"; break; }
done
T_DONE=$(now)

say "fetching \$LEG_OUT"
mkdir -p "$OUT/remote"
retain_results || die "result retention failed; teardown will retry and refuses deletion on failure"
T_FETCHED=$(now)
[ -f "$OUT/remote/leg_out/cache.tsv" ] && sed 's/^/    cache: /' "$OUT/remote/leg_out/cache.tsv"
_cmd_exit=$(cat "$OUT/remote/leg_out/cmd.exit" 2>/dev/null || echo missing)
_fault_exit=-
[ -z "$SAB_BUILD" ] || _fault_exit=$(cat "$OUT/remote/leg_out/faulted.exit" 2>/dev/null || echo missing)
say "command exit: $_cmd_exit   negative control exit: $_fault_exit   results: $OUT"
[ "$_cmd_exit" = 0 ] && case "$_fault_exit" in -|0) true ;; *) false ;; esac
