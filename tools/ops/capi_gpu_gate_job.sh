#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_gpu_gate_job.sh -- THE GPU GATE of a release candidate (lane old-python-release, 2026-12-08): the exact
# candidate wheels (the C library's columns and the Python adapter over them) installed on a GPU box, every column of
# that vendor run through the core verify. Launched by tools/release_capi.py gate-nvidia (tools/nvidia_central.sh submit)
# or gate-amd (tools/do_amd_steward.sh run); results persist to R2 from the box (tools/box_persist_run.sh).
#
#   env CAPI_CANDIDATE_TAG  the GitHub release holding the Linux wheels and SHA256SUMS (tools/release_capi.py
#                           stage-linux's gate-linux-<version>-<commit12>, staged before the Mac build: lane w501); every
#                           file is checked against SHA256SUMS before it is installed
#       CAPI_COLUMNS        comma list of core library names to verify (mojolearn_core_sm_89_identical, ...); its one
#                           *_fast name is the library the fast checks run beside (NVIDIA: mojolearn_core_sm_80_fast)
#       CAPI_VERIFY         full (default: every lane, the release's one verification) or quick
#       CAPI_REPO           owner/name (default mojolearn/mojolearn)
#       CAPI_EXPECT_AUTO    the library the installed package must choose with no MOJOLEARN_LIB_NAME on this box
#       CAPI_INSTALL_LINKED 1 (tools/release_capi.py gate sets it): after a green smoke, the install checks of the
#                           languages that link the core when a program is built, on this GPU
#                           (INSTALL_EXPECT_AUTO=$CAPI_EXPECT_AUTO bash tools/ops/install_checks.sh: go, rust, cpp and
#                           mojo over the candidate's Linux wheels and native archives, each required to take this
#                           box's GPU library with no library named; on AMD also the row bound-hip, the device memory
#                           a linked program holds with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE unset). Their rows
#                           are named <language>-<vendor>; a red one makes this job red
#       CAPI_FAST_CHECKS    the candidate's commit (tools/release_capi.py gate sets it): after the linked languages, THE
#                           FAST CHECKS of this GPU (tools/ops/native_checks_gpu_job.sh with NC_MODE=fast: the native
#                           checks that cover the code only a `fast` build compiles, tools/ops/check_tiers.py THE FAST
#                           CHECKS) run beside the candidate's own fast library, unpacked from the wheels checked above.
#                           Their programs were compiled by the release's CPU build (fast-checks-<target>.tar.gz of the
#                           candidate, FAST-SHA256SUMS): nothing is compiled here. The tree must be that commit. Their
#                           table (<target>_fast) is written by the gate step; a red check makes this job red
#       CAPI_DEVICE_CHECKS  the candidate's commit (tools/release_capi.py gate sets it when this GPU's device table of
#                           the commit is owed; lane w507): last, THE DEVICE COLUMN'S CHECKS of this GPU
#                           (tools/ops/native_checks_gpu_job.sh, every check marked gpu, carried by key from the frozen
#                           tree's table) beside the candidate's identical library of CAPI_EXPECT_AUTO's target and the
#                           CPU library, unpacked from the wheels checked above; their programs compile here (only the
#                           rows whose key moved). The tree must be that commit. Their table (sm_89, gfx942) is written
#                           by the gate step; a red check makes this job red
#       CAPI_SMOKE          run (default) or carried (lane w501: tools/release_capi.py gate sets it when the installed
#                           smoke of these very wheels, the sha256 of their SHA256SUMS, was green in an earlier freeze of
#                           the version): the smoke is not run again; the downloads are still checked, and the linked
#                           languages and the fast checks go on as after a green smoke
#       CAPI_SUMS_SHA256, CAPI_NATIVE_SUMS_SHA256, CAPI_FAST_SUMS_SHA256 (audit w501a; tools/release_capi.py gate sets
#                           them): the sha256 stage-linux staged SHA256SUMS, NATIVE-SHA256SUMS and FAST-SHA256SUMS with.
#                           A downloaded sums file of other bytes makes its part red. The summary's `inputs: <sha256>`
#                           line names the SHA256SUMS this job ran; the gate step keeps nothing of a job whose inputs
#                           are not the staged ones
#
# THE PARTS' VERDICTS (lane w501, 2026-12-18): SUMMARY.md has one line per part, `verdict <part>: green | red: ... |
# carried: ... | not run: ...` for downloads, smoke, linked, fast and devices, so tools/release_capi.py keeps each green part
# under its own key and a later freeze reruns only the parts whose inputs changed (THE CARRY).
#
# Results ($MOJOLEARN_RESULTS_DIR): SUMMARY.md (line 4 "result: green | red: <the part>: ..."; its readers search
# ^result:), downloads.txt, smoke/smoke.json and smoke/verify-<column>.json (the core verify's report per column: per-lane digest and ns), box.txt (GPU, driver),
# install-linked/ (CAPI_INSTALL_LINKED: the install checks' own results, its SUMMARY.md, rc/, seconds/, detail/, logs/).
# What becomes the column's record is lane verify-in-core's (tools/release_capi.py admit reads these reports).
#
# PARALLEL PLAN: the columns of one GPU run one after another (tools/ops/capi_wheel.py smoke: they share the device);
# the downloads run at once. Serial by nature otherwise (one venv): the box is the vendor's held GPU box, not rented for
# this job's cores.
set -u
RES=${MOJOLEARN_RESULTS_DIR:?capi_gpu_gate_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
TAG=${CAPI_CANDIDATE_TAG:?CAPI_CANDIDATE_TAG (the candidate GitHub release)}
COLUMNS=${CAPI_COLUMNS:?CAPI_COLUMNS (comma list of core library names)}
VERIFY=${CAPI_VERIFY:-full}
REPO=${CAPI_REPO:-mojolearn/mojolearn}
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$RES/dist" "$RES/smoke"
say() { echo "[$(date -u +%H:%M:%S) capi-gpu-gate] $*"; }
# (audit w505a) the GPU MODEL AND ITS DRIVER: tools/release_capi.py keeps these words with every part it carries and
# carries a whole gate with no job only when every part ran on one model and driver (carried_gpus), so the driver must
# be in them on both vendors (rocm-smi --showproductname names no driver: the driver line is added on AMD)
{ nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null \
    || { rocm-smi --showproductname 2> /dev/null | head -n 5; rocm-smi --showdriverversion 2> /dev/null | grep -i -m 1 'driver'; }
  echo "host $(hostname)"; } > "$RES/box.txt"
URL="https://github.com/$REPO/releases/download/$TAG"
curl -fsSL -o "$RES/dist/SHA256SUMS" "$URL/SHA256SUMS" || { say "no SHA256SUMS in $TAG"; exit 2; }
fail=0
# THE STAGED SUMS, PINNED (audit w501a): CAPI_SUMS_SHA256 is the sha256 of the SHA256SUMS tools/release_capi.py
# stage-linux staged; a SHA256SUMS of other bytes makes the downloads red, and the summary names the one this job ran
# (`inputs: <sha256>`), which the gate step and admit compare with the staged one
INPUTS=$(sha256sum "$RES/dist/SHA256SUMS" | cut -d' ' -f1)
if [ -n "${CAPI_SUMS_SHA256:-}" ] && [ "$INPUTS" != "$CAPI_SUMS_SHA256" ]; then
    say "SHA256SUMS of $TAG is $INPUTS, not the staged $CAPI_SUMS_SHA256"
    echo "FAILED SHA256SUMS is ${INPUTS:0:12}, not the staged ${CAPI_SUMS_SHA256:0:12}" >> "$RES/downloads.txt"
    touch "$RES/download-failed"
fi
while read -r sum name; do
    [ -n "$name" ] || continue
    case "$name" in *manylinux*) ;; *) continue ;; esac   # the Linux wheels only
    ( curl -fsSL -o "$RES/dist/$name" "$URL/$name" && echo "$sum  $RES/dist/$name" | sha256sum -c --quiet ) \
        >> "$RES/downloads.txt" 2>&1 || { echo "FAILED $name" >> "$RES/downloads.txt"; touch "$RES/download-failed"; } &
done < "$RES/dist/SHA256SUMS"
wait
[ -f "$RES/download-failed" ] && { say "a download failed or did not match SHA256SUMS ($RES/downloads.txt)"; fail=1; }
DL_VERDICT=green
[ -f "$RES/download-failed" ] && DL_VERDICT="red: $(grep -m 3 '^FAILED ' "$RES/downloads.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-200)(downloads.txt)"
SMOKE=${CAPI_SMOKE:-run}
case "$SMOKE" in run|carried) ;; *) say "CAPI_SMOKE=$SMOKE: run or carried"; exit 2 ;; esac
SMOKE_VERDICT="not run: the downloads are not green"
cols=()
IFS=, read -ra CS <<< "$COLUMNS"
# an identical column is verified; a fast column is imported only (fast is never compared against references)
for c in "${CS[@]}"; do case "$c" in *_fast) cols+=(--import-column "$c") ;; *) cols+=(--column "$c") ;; esac; done
PY=$(command -v python3)
[ -x "$TREE/.pixi/envs/default/bin/python3" ] && PY="$TREE/.pixi/envs/default/bin/python3"
# the smoke's venv (tools/ops/capi_wheel.py venv: `$PY -m venv`) needs the venv module, which Ubuntu ships apart
# (python3-venv): the 0.9.1 AMD gate's smoke failed on `python3 -m venv` with a traceback. Said in one line here; the
# droplet installs it (tools/do_amd_steward.sh box_packages, at `up` and every `update`)
if [ "$fail" = 0 ] && [ "$SMOKE" = carried ]; then
    # (lane w501) the installed smoke of these very wheels was green in an earlier freeze: not run again
    SMOKE_VERDICT="carried: the installed smoke of these wheels was green in an earlier freeze (tools/release_capi.py)"
    echo "result: carried (CAPI_SMOKE=carried)" > "$RES/smoke.log"
elif [ "$fail" = 0 ] && ! "$PY" -c 'import ensurepip, venv' > /dev/null 2>&1; then
    say "$PY has no venv module (ensurepip): install python3-venv on this box (tools/do_amd_steward.sh update does on the AMD droplet)"
    echo "result: red: $PY has no venv module: install python3-venv" > "$RES/smoke.log"
    SMOKE_VERDICT="red: $PY has no venv module: install python3-venv"
    fail=1
elif [ "$fail" = 0 ]; then
    extra=(--verify-must-pass); [ "$VERIFY" = full ] && extra+=(--full)
    # the library choice with no MOJOLEARN_LIB_NAME (adapters/select/mojolearn_select.c): this box's GPU library
    [ -n "${CAPI_EXPECT_AUTO:-}" ] && extra+=(--expect-auto "$CAPI_EXPECT_AUTO")
    if "$PY" "$TREE/tools/ops/capi_wheel.py" smoke --python "$PY" --wheels "$RES/dist" --out "$RES/smoke" "${cols[@]}" \
        "${extra[@]}" > "$RES/smoke.log" 2>&1; then
        SMOKE_VERDICT=green
    else
        SMOKE_VERDICT="red: $(tail -n 3 "$RES/smoke.log" 2> /dev/null | sed 's/^result: red: //' | tr '\n' ' ' | cut -c1-200)(smoke.log)"
        fail=1
    fi
fi
# THE LINKED LANGUAGES ON THIS GPU (CAPI_INSTALL_LINKED=1, the header): tools/ops/install_checks.sh with
# INSTALL_EXPECT_AUTO over the candidate's own bytes: the Linux wheels downloaded and checked above (with the lines of
# SHA256SUMS that name them) and the Linux native archives of the same GitHub release (NATIVE-SHA256SUMS's Linux
# lines; the install checks check every archive against them before anything is unpacked). The downloads run at once;
# the install checks run their languages side by side on the box's cores and the bound row alone after them (their
# own PARALLEL PLAN). After the smoke, never beside it: both use the device.
LINKED_RESULT="not run (CAPI_INSTALL_LINKED is not 1)"
LINKED_RED=""
if [ "${CAPI_INSTALL_LINKED:-0}" = 1 ] && [ -n "${CAPI_EXPECT_AUTO:-}" ]; then
    if [ "$fail" != 0 ]; then
        LINKED_RESULT="not run: the downloads or the smoke are not green"
    else
        mkdir -p "$RES/linked/dist" "$RES/linked/native"
        grep manylinux "$RES/dist/SHA256SUMS" > "$RES/linked/dist/SHA256SUMS"
        cp "$RES"/dist/*.whl "$RES/linked/dist/"
        if curl -fsSL -o "$RES/linked/NATIVE-SHA256SUMS" "$URL/NATIVE-SHA256SUMS" \
                && { [ -z "${CAPI_NATIVE_SUMS_SHA256:-}" ] \
                     || [ "$(sha256sum "$RES/linked/NATIVE-SHA256SUMS" | cut -d' ' -f1)" = "$CAPI_NATIVE_SUMS_SHA256" ]; }; then
            # (audit w501a: NATIVE-SHA256SUMS pinned to the staged bytes, CAPI_NATIVE_SUMS_SHA256)
            grep manylinux "$RES/linked/NATIVE-SHA256SUMS" > "$RES/linked/native/NATIVE-SHA256SUMS"
            while read -r sum name; do
                [ -n "$name" ] || continue
                curl -fsSL -o "$RES/linked/native/$name" "$URL/$name" \
                    || { echo "FAILED $name" >> "$RES/downloads.txt"; touch "$RES/linked/download-failed"; } &
            done < "$RES/linked/native/NATIVE-SHA256SUMS"
            wait
        else
            touch "$RES/linked/download-failed"
        fi
        if [ -f "$RES/linked/download-failed" ]; then
            LINKED_RED="the candidate's native archives (NATIVE-SHA256SUMS and its Linux archives in $TAG) did not download, or NATIVE-SHA256SUMS is not the staged one ($RES/downloads.txt)"
        else
            ( cd "$TREE" && INSTALL_EXPECT_AUTO="$CAPI_EXPECT_AUTO" INSTALL_DIST="$RES/linked/dist" \
                INSTALL_NATIVE="$RES/linked/native" MOJOLEARN_RESULTS_DIR="$RES/install-linked" INSTALL_PYTHON="$PY" \
                bash tools/ops/install_checks.sh ) > "$RES/install-linked.log" 2>&1
            lrc=$?
            LINKED_RESULT="$(sed -n 3p "$RES/install-linked/SUMMARY.md" 2> /dev/null); $(sed -n 4p "$RES/install-linked/SUMMARY.md" 2> /dev/null) (rc $lrc; install-linked/SUMMARY.md)"
            [ "$lrc" = 0 ] || LINKED_RED="$(grep -m 4 ': red: ' "$RES/install-linked/SUMMARY.md" 2> /dev/null | tr '\n' ' ' | cut -c1-600)"
            [ "$lrc" = 0 ] || [ -n "$LINKED_RED" ] || LINKED_RED="tools/ops/install_checks.sh exited $lrc (install-linked.log)"
        fi
        [ -z "$LINKED_RED" ] || { LINKED_RESULT="red: $LINKED_RED"; fail=1; }
        rm -rf "$RES/linked"   # the candidate's wheels and archives stay in its GitHub release; the results persist
    fi
fi
# (commit and artifacts.sha256: the linked rows' writer refuses a run that names neither, verdict_table.py _install_run)
printf '%s\n' 'install-linked.log' 'install-linked/SUMMARY.md' 'install-linked/commit' \
    'install-linked/artifacts.sha256' 'install-linked/native.sha256' 'install-linked/toolchains.log' \
    'install-linked/busy_cores.txt' 'install-linked/logs/*' 'install-linked/rc/*' 'install-linked/seconds/*' \
    'install-linked/detail/*' >> "$RES/persist-keep.txt"
# THE FAST CHECKS ON THIS GPU (CAPI_FAST_CHECKS, the header). Last: they use the device, side by side over the cores (the
# job's own PARALLEL PLAN). The library and the checks' programs are the candidate's, so this rented GPU compiles
# nothing. Programs and library stay out of $RES
FAST_RESULT="not run (CAPI_FAST_CHECKS names no commit)"
FAST_RED=""
fast_programs() {  # <target> <dir>: the candidate's programs for the target, checked and unpacked; its words on a failure
    local name="fast-checks-$1.tar.gz" want
    curl -fsSL -o "$RES.work/FAST-SHA256SUMS" "$URL/FAST-SHA256SUMS" && curl -fsSL -o "$RES.work/$name" "$URL/$name" \
        || { echo "the candidate's $name or FAST-SHA256SUMS did not download"; return 1; }
    # (audit w501a) FAST-SHA256SUMS pinned to the staged bytes (CAPI_FAST_SUMS_SHA256)
    [ -z "${CAPI_FAST_SUMS_SHA256:-}" ] \
        || [ "$(sha256sum "$RES.work/FAST-SHA256SUMS" | cut -d' ' -f1)" = "$CAPI_FAST_SUMS_SHA256" ] \
        || { echo "FAST-SHA256SUMS is not the staged one (CAPI_FAST_SUMS_SHA256)"; return 1; }
    want=$(awk -v n="$name" '$2 == n {print $1}' "$RES.work/FAST-SHA256SUMS")
    [ -n "$want" ] && echo "$want  $RES.work/$name" | sha256sum -c --quiet > /dev/null 2>&1 \
        || { echo "$name does not match FAST-SHA256SUMS"; return 1; }
    mkdir -p "$2" && tar -xzf "$RES.work/$name" -C "$2" || { echo "$name did not unpack"; return 1; }
    [ "$(cat "$2/commit" 2> /dev/null)" = "$CAPI_FAST_CHECKS" ] \
        || { echo "$name holds programs of $(cut -c1-12 "$2/commit" 2> /dev/null), not of ${CAPI_FAST_CHECKS:0:12}"; return 1; }
}
if [ -n "${CAPI_FAST_CHECKS:-}" ]; then
    # the target of this vendor's ONE fast library among the columns (CAPI_COLUMNS' *_fast name): on NVIDIA the sm_80
    # one on every card (an L40S included: the release ships no sm_89 fast library, tools/ops/capi_wheel.py MODES_OF),
    # so never the target of CAPI_EXPECT_AUTO's identical library
    ftarget=$(printf '%s\n' "${CS[@]}" | sed -n 's/^mojolearn_core_\(.*\)_fast$/\1/p')
    mkdir -p "$RES.work"
    if [ "$fail" != 0 ]; then
        FAST_RESULT="not run: the downloads, the smoke or the linked languages are not green"
    elif [ "$(printf '%s\n' "$ftarget" | grep -c .)" != 1 ]; then
        FAST_RED="CAPI_COLUMNS ($COLUMNS) names $(printf '%s\n' "$ftarget" | grep -c .) fast libraries, not one: the fast checks run beside this vendor's one fast library"
    elif ! "$PY" "$TREE/tools/release_core_columns.py" unpack --wheels "$RES/dist" --out "$RES.work/fast-lib" \
            > "$RES/fast-unpack.log" 2>&1 || [ ! -f "$RES.work/fast-lib/libmojolearn_core_${ftarget}_fast.so" ]; then
        FAST_RED="the candidate's wheels hold no libmojolearn_core_${ftarget}_fast.so (fast-unpack.log)"
    elif ! FAST_RED=$(fast_programs "$ftarget" "$RES.work/fast-bin"); then
        :   # (its words are the reason)
    else
        # THE ROWS A GATE MAY CARRY (lane w506, 2026-12-18; tools/release_tool/fast_rows.py). The gate runs beside the
        # bytes that ship: a row counts here only when it ran beside these very bytes: the one table this run starts from
        # is the seed tools/release_capi.py staged (NC_FAST_TABLE_SEED: the rows of an earlier gate of this version
        # over byte-identical libraries, on this GPU model). Never the box's own table (NC_TABLE_HOME is this job's
        # own empty directory: a pre-freeze pass on this box ran beside other bytes at the same row keys) and never
        # the repository's copy (NC_FROM_REPO=0). CAPI_FAST_CARRY=0 (no seed): every planned fast check runs
        env NC_MODE=fast NC_LIB_TARGET="$ftarget" NC_TREE="$TREE" NC_EXPECT_COMMIT="$CAPI_FAST_CHECKS" \
            NC_CARRY="${CAPI_FAST_CARRY:-0}" NC_TABLE_HOME="$RES.work/fast-tables" NC_FROM_REPO=0 \
            NC_TS_LIB_COMMIT="$CAPI_FAST_CHECKS" NC_LINK_BUILD_LIB=0 MOJOLEARN_LIB_DIR="$RES.work/fast-lib" \
            NC_PROGRAMS="$RES.work/fast-bin" NC_FAST_LIST="$RES.work/fast-bin/fast-run.txt" \
            NC_BIN_DIR="$RES.work/fast-none" MOJOLEARN_RESULTS_DIR="$RES/fast-checks" \
            bash "$TREE/tools/ops/native_checks_gpu_job.sh" > "$RES/fast-checks.log" 2>&1
        frc=$?
        FAST_RESULT="$(sed -n 3p "$RES/fast-checks/SUMMARY.md" 2> /dev/null) (rc $frc; fast-checks/SUMMARY.md)"
        [ "$frc" = 0 ] || FAST_RED="$(sed -n 3p "$RES/fast-checks/SUMMARY.md" 2> /dev/null) $(grep -m 4 '^## ' "$RES/fast-checks/REPORT.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-400) (rc $frc; fast-checks.log)"
    fi
    [ -z "$FAST_RED" ] || { FAST_RESULT="red: $FAST_RED"; fail=1; }
    rm -rf "$RES.work/fast-lib" "$RES.work/fast-bin" "$RES.work/fast-none" "$RES.work/fast-tables" "$RES.work/fast-checks-$ftarget.tar.gz"
fi
printf '%s\n' 'fast-checks.log' 'fast-unpack.log' 'fast-checks/SUMMARY.md' 'fast-checks/REPORT.txt' \
    'fast-checks/planned.txt' 'fast-checks/source-commit.txt' 'fast-checks/tiers/*' 'fast-checks/verdict-table/*' \
    'fast-checks/results/*' 'fast-checks/logs/*' >> "$RES/persist-keep.txt"
# THE DEVICE COLUMN'S CHECKS ON THIS GPU (CAPI_DEVICE_CHECKS, the header; lane w507, 2026-12-19). Last: they use the
# device. The publish gate needs the device table of this GPU written for exactly the frozen commit
# (tools/ops/verdict_table.py release_device_gate), and on 0.9.1 no step ran the job that writes it: the publish was the
# first place anyone learned it was missing. The gate runs it here, in its own box job, so no second rental is needed:
# the release checks marked gpu (tools/ops/native_checks_gpu_job.sh, NC_FILTER release_*: the note at the run below)
# beside the candidate's own identical library and the CPU library, unpacked from the wheels checked above
# (MOJOLEARN_LIB_DIR, NC_TS_LIB_COMMIT, NC_LINK_BUILD_LIB=0: nothing of the library is built here), in this tree
# (NC_TREE: never another lane's), the commit checked (NC_EXPECT_COMMIT). A row whose key did not change is carried from
# the table the frozen tree commits (docs/tests/latest/verdicts-<column>.tsv; the job's own empty table home otherwise,
# never the box's: rows of the box's table ran beside other bytes), so only the checks whose inputs moved compile and
# run. The release checks' files were staged by the submit (tools/dataset_store.sh release-job names this job).
DEVICE_RESULT="not run (CAPI_DEVICE_CHECKS names no commit)"
DEVICE_RED=""
if [ -n "${CAPI_DEVICE_CHECKS:-}" ]; then
    # the target of this GPU's identical library: CAPI_EXPECT_AUTO's (sm_89 on the L40S, gfx942 on the MI300X)
    dtarget=$(printf '%s' "${CAPI_EXPECT_AUTO:-}" | sed -n 's/^mojolearn_core_\(.*\)_identical$/\1/p')
    mkdir -p "$RES.work"
    if [ "$fail" != 0 ]; then
        DEVICE_RESULT="not run: the downloads, the smoke, the linked languages or the fast checks are not green"
    elif [ -z "$dtarget" ]; then
        DEVICE_RED="CAPI_EXPECT_AUTO (${CAPI_EXPECT_AUTO:-unset}) names no identical library: the device checks run beside this GPU's identical library"
    elif ! "$PY" "$TREE/tools/release_core_columns.py" unpack --wheels "$RES/dist" --out "$RES.work/device-lib" \
            > "$RES/device-unpack.log" 2>&1 || [ ! -f "$RES.work/device-lib/libmojolearn_core_${dtarget}_identical.so" ] \
            || [ ! -f "$RES.work/device-lib/libmojolearn_core.so" ]; then
        DEVICE_RED="the candidate's wheels hold no libmojolearn_core_${dtarget}_identical.so and libmojolearn_core.so (device-unpack.log)"
    else
        # THE RELEASE CHECKS, AND ONLY THEY (lane w506; Andrew, 2026-12-19: "ship on verify"): the publish gate's
        # device part is the release checks on this GPU (verdict_table.py THE PUBLISH GATE'S DEVICE PART; a table of
        # a job filtered to release_ globs is one it writes). The other native checks of the column are development
        # checks: a red one of those is fixed in its own lane and never holds a release whose verification is green.
        env NC_FILTER='release_*' \
            NC_MODE=identical NC_LIB_TARGET="$dtarget" NC_TREE="$TREE" NC_EXPECT_COMMIT="$CAPI_DEVICE_CHECKS" \
            NC_TABLE_HOME="$RES.work/device-tables" NC_TS_LIB_COMMIT="$CAPI_DEVICE_CHECKS" NC_LINK_BUILD_LIB=0 \
            MOJOLEARN_LIB_DIR="$RES.work/device-lib" NC_BIN_DIR="$RES.work/device-bin" \
            MOJOLEARN_RESULTS_DIR="$RES/device-checks" \
            bash "$TREE/tools/ops/native_checks_gpu_job.sh" > "$RES/device-checks.log" 2>&1
        drc=$?
        DEVICE_RESULT="$(sed -n 3p "$RES/device-checks/SUMMARY.md" 2> /dev/null) (rc $drc; device-checks/SUMMARY.md)"
        [ "$drc" = 0 ] || DEVICE_RED="$(sed -n 3p "$RES/device-checks/SUMMARY.md" 2> /dev/null) $(grep -m 4 '^## ' "$RES/device-checks/REPORT.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-400) (rc $drc; device-checks.log)"
    fi
    [ -z "$DEVICE_RED" ] || { DEVICE_RESULT="red: $DEVICE_RED"; fail=1; }
    rm -rf "$RES.work/device-lib" "$RES.work/device-bin" "$RES.work/device-tables"
fi
printf '%s\n' 'device-checks.log' 'device-unpack.log' 'device-checks/SUMMARY.md' 'device-checks/REPORT.txt' \
    'device-checks/planned.txt' 'device-checks/source-commit.txt' 'device-checks/verdict-table/*' \
    'device-checks/results/*' 'device-checks/logs/*' >> "$RES/persist-keep.txt"
# the wheels themselves stay on the box (they are the candidate's, held in its GitHub release); the reports persist
rm -f "$RES"/dist/*.whl
rm -rf "$RES/smoke/venv"
{
    echo "# CPU box checks $TAG suite capi-gpu-gate"
    echo
    echo "columns: $COLUMNS verify: $VERIFY"
    if [ "$fail" = 0 ]; then echo "result: green"
    elif [ -n "$LINKED_RED" ]; then echo "result: red: the linked languages on this GPU: $(printf '%s' "$LINKED_RED" | cut -c1-300)"
    elif [ -n "$FAST_RED" ]; then echo "result: red: the fast checks on this GPU: $(printf '%s' "$FAST_RED" | cut -c1-300)"
    elif [ -n "$DEVICE_RED" ]; then echo "result: red: the device column's checks on this GPU: $(printf '%s' "$DEVICE_RED" | cut -c1-300)"
    # the part that is red is named first (tools/release_core_columns.py gate_result repeats this line's words)
    elif [ -f "$RES/download-failed" ]; then echo "result: red: the downloads: $(grep -m 3 '^FAILED ' "$RES/downloads.txt" 2> /dev/null | tr '\n' ' ' | cut -c1-200)(downloads.txt)"
    else echo "result: red: the installed smoke: $(tail -n 3 "$RES/smoke.log" 2> /dev/null | sed 's/^result: red: //' | tr '\n' ' ' | cut -c1-200)(smoke.log)"
    fi
    echo
    echo "linked languages: $LINKED_RESULT"
    echo "fast checks: $FAST_RESULT"
    echo "device checks: $DEVICE_RESULT"
    echo
    # THE PARTS' VERDICTS (the header): one line a part, read by tools/release_capi.py gate_parts
    echo "verdict downloads: $DL_VERDICT"
    echo "verdict smoke: $SMOKE_VERDICT"
    if [ -n "$LINKED_RED" ]; then echo "verdict linked: red: $(printf '%s' "$LINKED_RED" | cut -c1-300)"
    elif [ "${lrc:-x}" = 0 ]; then echo "verdict linked: green"
    else echo "verdict linked: not run: $LINKED_RESULT"; fi
    if [ -n "$FAST_RED" ]; then echo "verdict fast: red: $(printf '%s' "$FAST_RED" | cut -c1-300)"
    elif [ "${frc:-x}" = 0 ]; then echo "verdict fast: green"
    else echo "verdict fast: not run: $FAST_RESULT"; fi
    if [ -n "$DEVICE_RED" ]; then echo "verdict devices: red: $(printf '%s' "$DEVICE_RED" | cut -c1-300)"
    elif [ "${drc:-x}" = 0 ]; then echo "verdict devices: green"
    else echo "verdict devices: not run: $DEVICE_RESULT"; fi
    # the inputs this job ran: the sha256 of the SHA256SUMS every wheel was checked against (audit w501a)
    echo "inputs: $INPUTS"
    echo
    cat "$RES/box.txt"
} > "$RES/SUMMARY.md"
cat "$RES/SUMMARY.md"
exit $fail
