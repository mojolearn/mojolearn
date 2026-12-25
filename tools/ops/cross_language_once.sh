#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
# tools/ops/cross_language_once.sh -- THE CROSS-LANGUAGE IDENTITY TEST, the orchestrator's command (lane w620,
# 2026-12-21; the paper's row "Bitwise identical results across programming languages and GPU and CPU vendors"). The
# same cases (tools/ops/cross_language_cases.txt) from the INSTALLED package of every one of the ten languages (C, C++,
# Go, Rust, Julia, Python, R, MATLAB, Lean, Mojo) on every device column (the CPU, an NVIDIA GPU, an AMD GPU, and
# Apple's GPU on the orchestrator's Mac), each printing the CORE's digest of every case's answers; the verdict
# (tools/ops/cross_language_verdict.py) requires every digest of a case equal across all languages and all devices.
# Each machine's part is tools/ops/cross_language_once_job.sh. Procedure and the record:
# docs/verification/CROSS_LANGUAGE_ONCE.md.
#
# IT RENTS NOTHING. The machines are the ones the box tools already hold: the shared NVIDIA pod
# (tools/nvidia_central.sh; `up` is the orchestrator's, MOJOLEARN_ORCHESTRATOR=1) and the AMD droplet
# (tools/do_amd_steward.sh up). A missing one is said with the command that brings it up, and this script stops. No
# Apple machine is used or created: the Apple column is the orchestrator's own Mac.
#
#   cross_language_once.sh plan                                  what each step does, nothing run
#   cross_language_once.sh rehearse [--column cpu|apple] [--dist D --native N | --url U] [--langs L]
#       THIS machine, rents nothing: the job's one column (cpu on Linux, apple on the Mac by default) over the
#       commit's packages given here, every language this machine has, then the verdict with form rehearsal and once
#       more with --tamper, which must FAIL. Exit 0 when all ten languages ran and agree, 3 when every language that
#       ran agrees and some could not run here (the verdict names them and why), 2 otherwise. Writes no repository
#       record; its results are in $MOJOLEARN_RESULTS_DIR or ~/mojolearn-evidence/cross-language/rehearsal-<commit>/.
#       On the laptop it is the orchestrator's one job (the languages run side by side over its cores)
#   cross_language_once.sh prepare <commit> <worktree> [--lane L]
#       the NVIDIA pod's lane tree synced to <worktree> (a clean checkout of <commit>), the droplet updated to <commit>
#       (pushed); nothing is built: the packages are the commit's release build's (a GitHub release: `run --url`)
#   cross_language_once.sh run <commit> --url <the GitHub release download base of the commit's packages> [--lane L]
#           [--only nvidia|amd]
#       the pod's job (the CPU and NVIDIA columns, one after the other) and the droplet's (the AMD column) at once;
#       prints both results tags and returns when the droplet's job runs (its log: $EV/<commit>/amd-run.log); --only
#       starts one machine's job again after its cause was fixed. A candidate's download base must name <commit>
#   cross_language_once.sh apple <commit> --dist <dist/macos> --native <native/macos>
#       the Apple column on THIS Mac (the orchestrator's; the Apple build's packages of <commit>), into
#       ~/mojolearn-evidence/cross-language/<commit>/apple/
#   cross_language_once.sh record <commit> --nv-tag T --amd-tag T [--apple DIR] [--columns cpu,nvidia,amd,apple]
#       the two jobs' results fetched (tools/box_persist.py), the verdict over every column (form cross-language), the
#       tampered verdict (must FAIL), and the record written to docs/verification/cross-language-identity.json of this
#       checkout ONLY when the verdict PASSES (cross_language_verdict.py record: of <commit>, of this case list); the
#       orchestrator commits it
#
# PARALLEL PLAN: the pod and the droplet run at the same time; each machine's job runs its languages side by side on
# its cores (tools/ops/cross_language_once_job.sh's PARALLEL PLAN). This script waits on nothing long: `run` returns
# once both are started, `record` reads what they left.
set -u
CALLER=$PWD   # (a relative path on the command line is the caller's, not the checkout's)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 2
. tools/ops/once_packages.sh
. tools/ops/once_driver.sh
LANE=xlang
JOB=tools/ops/cross_language_once_job.sh
VERDICT=tools/ops/cross_language_verdict.py
EV="${MOJOLEARN_EVIDENCE:-$HOME/mojolearn-evidence}/cross-language"
RECORD=docs/verification/cross-language-identity.json
ALL_COLUMNS=cpu,nvidia,amd,apple
die() { echo "cross_language_once: $*" >&2; exit 2; }
say() { echo "[$(date -u +%H:%M:%S) cross-language] $*"; }
abs() { case "$1" in /*) echo "$1" ;; *) echo "$CALLER/$1" ;; esac; }
cmd=${1:-plan}; shift || true
column=""; dist=""; native=""; url=""; langs=""; nvtag=""; amdtag=""; apple=""; columns=$ALL_COLUMNS; only=""
pos=()
while [ $# -gt 0 ]; do
    case "$1" in
        --lane) LANE=${2:?--lane L}; shift 2 ;;
        --column) column=${2:?--column cpu|apple}; shift 2 ;;
        --dist) dist=$(abs "${2:?--dist D}"); shift 2 ;;
        --native) native=$(abs "${2:?--native N}"); shift 2 ;;
        --url) url=${2:?--url U}; shift 2 ;;
        --langs) langs=${2:?--langs L}; shift 2 ;;
        --nv-tag) nvtag=${2:?--nv-tag T}; shift 2 ;;
        --amd-tag) amdtag=${2:?--amd-tag T}; shift 2 ;;
        --apple) apple=$(abs "${2:?--apple DIR}"); shift 2 ;;
        --columns) columns=${2:?--columns C}; shift 2 ;;
        --only) only=${2:?--only nvidia|amd}; shift 2 ;;
        -*) die "unknown option $1" ;;
        *) pos+=("$1"); shift ;;
    esac
done
commit=${pos[0]:-}; worktree=${pos[1]:-}; [ -z "$worktree" ] || worktree=$(abs "$worktree")
case "$column" in ''|cpu|apple) ;; *) die "--column is cpu or apple (a rehearsal is one machine's own column)" ;; esac
case "$only" in ''|nvidia|amd) ;; *) die "--only is nvidia or amd (one machine's job started again)" ;; esac
case "$url" in ''|https://*) ;; *) die "--url is the https download base of a GitHub release" ;; esac
full() { git rev-parse "$1^{commit}" 2> /dev/null || die "no commit $1 here"; }
packages() {  # sets `words`, the job's package words: --dist and --native, or --url
    if [ -n "$url" ]; then words=(XL_URL="$url")
    elif [ -n "$dist" ] && [ -n "$native" ]; then words=(XL_DIST="$dist" XL_NATIVE="$native")
    else die "give the commit's packages: --dist D --native N, or --url U"
    fi
}
status_of() {  # <verdict.json>: its status, or "none"
    local s
    s=$(grep -o '"status": "[A-Z]*"' "$1" 2> /dev/null | head -n 1 | sed 's/.*: "//; s/"//')
    echo "${s:-none}"
}
case "$cmd" in
plan)
    sed -n '/^#   cross_language_once.sh plan/,/^# PARALLEL PLAN/p' "$0" | sed 's/^# \{0,1\}//'
    exit 0 ;;
rehearse)
    [ -n "$column" ] || { [ "$(uname -s)" = Darwin ] && column=apple || column=cpu; }
    packages
    case "$column:$(uname -s)" in cpu:Linux|apple:Darwin) ;; *) die "the $column column does not run on this machine ($(uname -s)): cpu on Linux, apple on a Mac" ;; esac
    . tools/ops/tree_commit.sh
    C=$(tree_commit .)
    [ -n "$C" ] || die "rehearse runs in a git tree (its commit is the verdict's)"
    C12=${C:0:12}
    R="${MOJOLEARN_RESULTS_DIR:-$EV/rehearsal-$C12}"
    rm -rf "$R/run" "$R/verdict.json" "$R/tampered.json"
    mkdir -p "$R/run" || die "cannot make $R"
    say "rehearsal of $C12 on $(hostname), column $column, languages ${langs:-every one}; results $R"
    env "${words[@]}" MOJOLEARN_RESULTS_DIR="$R/run" XL_COMMIT="$C" XL_COLUMNS="$column" ${langs:+XL_LANGS="$langs"} \
        bash "$JOB" > "$R/run.out" 2>&1
    say "the job: rc $? ($(tail -n 1 "$R/run.out"))"
    [ -f "$R/run/$column/column.json" ] || die "the job left no column ($R/run.out)"
    python3 "$VERDICT" verdict --column "$R/run/$column/column.json" --columns "$column" --commit "$C" \
        --form rehearsal --out "$R/verdict.json" > "$R/verdict.out" 2>&1
    python3 "$VERDICT" verdict --column "$R/run/$column/column.json" --columns "$column" --commit "$C" \
        --form rehearsal --tamper --out "$R/tampered.json" > "$R/tampered.out" 2>&1
    plain=$(status_of "$R/verdict.json"); tampered=$(status_of "$R/tampered.json")
    say "verdict: $plain ($(head -n 1 "$R/verdict.out")); tampered: $tampered"
    [ "$tampered" = FAIL ] || die "the tampered verdict says $tampered, not FAIL: the verdict cannot see a changed digest ($R/tampered.json; it needs two languages that ran)"
    case "$plain" in
        PASS) say "rehearsal PASS: all ten languages ran every case on this machine's $column library and agree; no repository record is written"; exit 0 ;;
        INCOMPLETE) say "rehearsal: every language that ran agrees; not run here ($R/verdict.out):"; grep '^  missing ' "$R/verdict.out"; exit 3 ;;
        *) die "the rehearsal's verdict says $plain: its findings name why ($R/verdict.out)" ;;
    esac ;;
prepare)
    [ -n "$commit" ] && [ -n "$worktree" ] || die "prepare <commit> <worktree>"
    C=$(full "$commit") || exit 2
    C12=${C:0:12}; mkdir -p "$EV/$C12"
    [ "$(git -C "$worktree" rev-parse HEAD 2> /dev/null)" = "$C" ] && [ -z "$(git -C "$worktree" status --porcelain --untracked-files=no)" ] \
        || die "$worktree is not a clean checkout of $C12"
    git branch -r --contains "$C" 2> /dev/null | grep -q . || die "$C12 is on no pushed branch (the droplet updates to a pushed commit)"
    bash tools/do_amd_steward.sh ssh-target > /dev/null 2>&1 || die "no AMD droplet: the orchestrator brings it up (tools/do_amd_steward.sh up)"
    # (the sync is what gives the lane its pod, so no question about the lane's pod comes before it)
    bash tools/nvidia_central.sh sync "$LANE" "$worktree" > "$EV/$C12/sync.log" 2>&1 \
        || die "the pod's sync failed ($EV/$C12/sync.log: $(tail -n 1 "$EV/$C12/sync.log")); with no pod up the orchestrator brings one up (MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up)"
    bash tools/do_amd_steward.sh update "$C" > "$EV/$C12/update.log" 2>&1 || die "the droplet's update failed ($EV/$C12/update.log)"
    say "the pod's lane $LANE and the droplet hold $C12; next: run $C12 --url <its packages' GitHub release>"
    exit 0 ;;
run)
    [ -n "$commit" ] && [ -n "$url" ] || die "run <commit> --url <the GitHub release download base of its packages>"
    C=$(full "$commit") || exit 2
    C12=${C:0:12}; mkdir -p "$EV/$C12"
    once_url_of_commit "$url" "$C" || die "$url is not the download base of $C12's packages"
    bash tools/nvidia_central.sh ssh-target "$LANE" > /dev/null 2>&1 \
        || die "no NVIDIA pod for lane $LANE: the orchestrator brings one up (MOJOLEARN_ORCHESTRATOR=1 tools/nvidia_central.sh up), then prepare"
    bash tools/do_amd_steward.sh ssh-target > /dev/null 2>&1 || die "no AMD droplet: the orchestrator brings it up (tools/do_amd_steward.sh up), then prepare"
    nvtag="<the pod job's tag>"
    if [ "$only" != amd ]; then
        # (the id is the submit's last line; its progress lines before it name other things)
        bash tools/nvidia_central.sh submit "$LANE" --note "cross-language once" --results "box-out/xl-$C12" \
            --env "XL_COMMIT=$C" --env "XL_COLUMNS=cpu,nvidia" --env "XL_URL=$url" "$JOB" > "$EV/$C12/submit.log" 2>&1 \
            || die "the pod's job was not queued ($EV/$C12/submit.log: $(tail -n 1 "$EV/$C12/submit.log"))"
        nvid=$(grep -E '^nvc[0-9]+-[0-9]+$' "$EV/$C12/submit.log" | tail -n 1)
        [ -n "$nvid" ] || die "the submit named no job ($EV/$C12/submit.log)"
        nvtag=$(once_tag_of_job "$nvid")
        say "NVIDIA job $nvid queued (the CPU and NVIDIA columns), results tag ${nvtag:-not found (in $EV/$C12/submit.log)}"
        [ "$only" != nvidia ] || exit 0
    fi
    # (nohup, and the wait for the job's own first words: a droplet job runs on by itself once it has started, but
    # until then this Mac is still staging it)
    nohup bash tools/do_amd_steward.sh run "xl-$C12" "box-out/xl-$C12" \
        "XL_COMMIT=$C XL_COLUMNS=amd XL_URL=$url bash $JOB" > "$EV/$C12/amd-run.log" 2>&1 < /dev/null &
    once_started "$EV/$C12/amd-run.log" $! "job start on" \
        || die "the AMD job did not start ($EV/$C12/amd-run.log: $(tail -n 1 "$EV/$C12/amd-run.log")); its cause fixed, start it alone: the same command with --only amd"
    amdtag=$(once_newest_tag "xl-$C12")
    say "AMD job runs, results tag $amdtag ($EV/$C12/amd-run.log); when both have ended: tools/ops/cross_language_once.sh record $C12 --nv-tag $nvtag --amd-tag $amdtag --apple $EV/$C12/apple"
    exit 0 ;;
apple)
    [ -n "$commit" ] && [ -n "$dist" ] && [ -n "$native" ] || die "apple <commit> --dist <dist/macos> --native <native/macos>"
    [ "$(uname -s)" = Darwin ] || die "the Apple column runs on the orchestrator's Mac"
    C=$(full "$commit") || exit 2
    C12=${C:0:12}
    . tools/ops/tree_commit.sh
    [ "$(tree_commit .)" = "$C" ] || die "this checkout is not $C12 (the runners and the install steps are read from it)"
    mkdir -p "$EV/$C12/apple" || exit 2
    env XL_DIST="$dist" XL_NATIVE="$native" MOJOLEARN_RESULTS_DIR="$EV/$C12/apple" XL_COMMIT="$C" XL_COLUMNS=apple \
        bash "$JOB" > "$EV/$C12/apple.out" 2>&1
    rc=$?
    say "the Apple column: rc $rc ($(tail -n 1 "$EV/$C12/apple.out")); its column: $EV/$C12/apple/apple/column.json"
    exit $rc ;;
record)
    [ -n "$commit" ] && [ -n "$nvtag" ] && [ -n "$amdtag" ] || die "record <commit> --nv-tag T --amd-tag T [--apple DIR]"
    C=$(full "$commit") || exit 2
    C12=${C:0:12}; mkdir -p "$EV/$C12"
    files=()
    for t in "$nvtag" "$amdtag"; do
        rm -rf "$EV/$C12/fetch-$t"
        python3 tools/box_persist.py fetch --tag "$t" --dest "$EV/$C12/fetch-$t" --extract > "$EV/$C12/fetch-$t.log" 2>&1 \
            || die "the results of $t did not fetch ($EV/$C12/fetch-$t.log)"
        while IFS= read -r f; do files+=(--column "$f"); done < <(find "$EV/$C12/fetch-$t" -name column.json | sort)
    done
    if [ -n "$apple" ]; then
        while IFS= read -r f; do files+=(--column "$f"); done < <(find "$apple" -name column.json | sort)
    fi
    [ ${#files[@]} -gt 0 ] || die "no column.json in the fetched results"
    rm -f "$EV/$C12/verdict.json" "$EV/$C12/tampered.json"   # (an earlier verdict is never read as this one's)
    python3 "$VERDICT" verdict "${files[@]}" --columns "$columns" --commit "$C" --form cross-language \
        --date "$(date -u +%Y-%m-%d)" --out "$EV/$C12/verdict.json" > "$EV/$C12/verdict.out" 2>&1
    python3 "$VERDICT" verdict "${files[@]}" --columns "$columns" --commit "$C" --form cross-language --tamper \
        --out "$EV/$C12/tampered.json" > "$EV/$C12/tampered.out" 2>&1
    plain=$(status_of "$EV/$C12/verdict.json"); tampered=$(status_of "$EV/$C12/tampered.json")
    say "verdict: $plain ($(head -n 1 "$EV/$C12/verdict.out")); tampered: $tampered"
    [ "$tampered" = FAIL ] || die "the tampered verdict says $tampered, not FAIL ($EV/$C12/tampered.json)"
    [ "$plain" = PASS ] || die "the verdict says $plain: its findings and missing languages name why ($EV/$C12/verdict.out); the repository holds passing evidence only"
    python3 "$VERDICT" record --verdict "$EV/$C12/verdict.json" --commit "$C" || die "the record was refused"
    say "$RECORD written (the verdict, unchanged); commit it"
    exit 0 ;;
*) die "plan | rehearse | prepare <commit> <worktree> | run <commit> --url U | apple <commit> --dist D --native N | record <commit> --nv-tag T --amd-tag T" ;;
esac
