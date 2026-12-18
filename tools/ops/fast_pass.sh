#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/fast_pass.sh -- THE PRE-FREEZE GPU FAST PASS (lane w503, 2026-12-18). ORCHESTRATOR ONLY (MOJOLEARN_ORCHESTRATOR=1).
#
# WHY (0.9.1): the `fast` check programs were first RUN on a GPU at the release gate: three gate rounds, one per bug
# (mcrisk_copula, umap_device_checks, gbdt_ordered_ctr_host_check), each after a freeze. This pass runs exactly the gate's
# fast-check part BEFORE a freeze, once, on the NVIDIA pod and the AMD droplet that are already up (it rents nothing and
# brings nothing up), and the gate then reuses what passed.
#
#   tools/ops/fast_pass.sh submit nvidia|amd <commit> --cpu-job <id> | --cpu-tag <tag>
#       <id>: a CPU check job of <commit> that compiled the fast programs (tools/cpu_central.sh check <commit> <tier>
#       --fast-pass, or any `release` run; tools/ops/cpu_box_checks_job.sh THE FAST CHECKS' PROGRAMS). Its results are
#       fetched (tools/box_persist.py fetch: this also promotes the library units it stored into R2), its
#       fast-checks/fast-checks-<target>.tar.gz is checked against its FAST-SHA256SUMS and its recorded commit, a clean
#       worktree of <commit> is synced to the box (NVIDIA: tools/nvidia_central.sh sync, lane fast-pass; AMD:
#       tools/do_amd_steward.sh update <commit>), the programs are staged there, and tools/ops/native_checks_gpu_job.sh
#       runs with NC_MODE=fast, NC_PROGRAMS (nothing is compiled on the GPU) and MOJOLEARN_LIB_DIR at the CPU job's
#       fast-checks/fast-lib-<target>.tar.gz, unpacked (the CPU box's bytes of the target's fast library with the CPU
#       library beside it, checked against FAST-SHA256SUMS; NC_LINK_BUILD_LIB=0: no library is assembled or built on the
#       GPU box, audit w503a). NVIDIA: submitted (prints the job id); AMD: tools/do_amd_steward.sh run holds the ssh to
#       the job's end (prints the tag).
#   tools/ops/fast_pass.sh read nvidia|amd <id or tag>
#       fetches the pass's results, prints its SUMMARY line 3 (`checks: N passed: N failed: N missing: N reused: N`) and
#       REPORT.txt's head (the first assertion line of each failing test: tools/ops/native_checks_report.py first_error),
#       then `tools/nvidia_central.sh evidence --run <results>`: the rows go into the Mac's copy of the fast column's table
#       (staged with the next gate submit: NVIDIA by nvidia_central.sh, AMD by tools/release_capi.py
#       stage_amd_fast_seed) and, only when every row is green, into docs/tests/latest/verdicts-<target>_fast.tsv of this
#       checkout. (lane w505) That table is never the gate's own: tools/release_capi.py counts only the table its gate
#       wrote or carried (fast_owed), so the gate's fast part runs, carrying the pass's rows by key ("reused: N") when
#       the release build's library store keys are the pass's (fast_carry_ok)
#
# THE RELEASE runs this itself (lane w505): `pixi run release <v> --fast-pass` (its fast-pass step, before freeze-commit)
# submits both vendors with the release run's own CPU job (--cpu-tag) and reads them; by hand only outside a release.
#
# WHAT IT IS NOT: not the release's verification. No identical verify, no installed-wheel smoke, no linked languages; it
# writes no verify column and no admit row (native_checks_gpu_job.sh writes only the fast column's evidence rows). The
# gate's fast part still runs at the release, over the candidate's own library: it CARRIES every row this pass proved at
# an unchanged key (verdict_table.py keys: the check's program inputs, the fast and CPU libraries' build keys, the GPU
# model and driver) and says "reused: N" in its SUMMARY; a row whose key moved runs there again. The key holds the
# libraries' BUILD keys, not their bytes: that carry is sound only because this pass runs beside the CPU box's bytes of
# those build keys, the bytes the release build also takes from the same unit store (tools/ops/unit_store.py THE KEY:
# equal store keys, equal bytes; a key that stored other bytes is refused), never beside a GPU box's own link.
#
# PARALLEL PLAN: the checks run on the GPU box as the gate's do (native_checks_gpu_job.sh: K at once from the box's cores,
# memory and device memory; a device out-of-memory while others ran is rerun alone). This script is serial by nature:
# one fetch, one sync, one copy of one tarball and one submit per vendor (seconds to minutes); the two vendors are two
# commands the orchestrator starts side by side.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
die() { echo "fast_pass: $*" >&2; exit 1; }
say() { echo "fast_pass: $*"; }
usage() { sed -n 10,34p "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
PERSIST_HOME=${MOJOLEARN_PERSIST_HOME:-$HOME/mojolearn-evidence/box-persist}
PASS_HOME=${MOJOLEARN_FAST_PASS_HOME:-$HOME/mojolearn-evidence/fast-pass}
NVC_HOME=${MOJOLEARN_NVC_HOME:-$HOME/mojolearn-evidence/nvidia_central}
LANE=${FAST_PASS_LANE:-fast-pass}

[ "${MOJOLEARN_ORCHESTRATOR:-0}" = 1 ] || die "the pre-freeze GPU pass is the orchestrator's: MOJOLEARN_ORCHESTRATOR=1"
cmd=${1:-}; vendor=${2:-}
[ $# -ge 2 ] || usage
shift 2
case "$vendor" in
    nvidia) target=sm_80 ;;    # NVIDIA's one fast library, on every card (tools/ops/check_tiers.py FAST_TARGETS)
    amd) target=gfx942 ;;
    *) usage ;;
esac

tag_of_job() {  # <id>: the R2 tag of the newest persisted job whose record names it (tools/box_persist_lib.sh bp_note_job)
    local hits
    hits=$(grep -l "^$1"$'\t' "$PERSIST_HOME"/*/job.txt 2> /dev/null || true)
    [ -n "$hits" ] || return 1
    # shellcheck disable=SC2086
    basename "$(dirname "$(ls -t $hits | head -n 1)")"
}

case "$cmd" in
submit)
    commit_in=${1:-}; [ -n "$commit_in" ] || usage
    shift
    cpu_tag=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --cpu-job) [ -n "${2:-}" ] || usage
                       cpu_tag=$(tag_of_job "$2") || die "no persisted job record names $2 (its R2 tag is unknown)"; shift 2 ;;
            --cpu-tag) [ -n "${2:-}" ] || usage; cpu_tag=$2; shift 2 ;;
            *) usage ;;
        esac
    done
    [ -n "$cpu_tag" ] || die "name the CPU check job that compiled the fast programs of the commit: --cpu-job <id> or --cpu-tag <tag>"
    commit=$(git -C "$ROOT" rev-parse --verify -q "$commit_in^{commit}") || die "no commit $commit_in in this checkout (fetch it first)"
    work="$PASS_HOME/${commit:0:12}"
    mkdir -p "$work" || die "cannot write $work"

    # 1. the CPU job's results: the packed programs, checked against their digests and their commit
    python3 "$ROOT/tools/box_persist.py" fetch --tag "$cpu_tag" --dest "$work/cpu-$cpu_tag" --extract \
        > "$work/cpu-fetch.log" 2>&1 || die "could not fetch the CPU job $cpu_tag ($work/cpu-fetch.log)"
    sums=$(find "$work/cpu-$cpu_tag" -path '*/fast-checks/FAST-SHA256SUMS' 2> /dev/null | head -n 1)
    [ -n "$sums" ] || die "the CPU job $cpu_tag left no fast-checks/FAST-SHA256SUMS: run tools/cpu_central.sh check ${commit:0:10} <tier> --fast-pass first"
    pack="$(dirname "$sums")/fast-checks-$target.tar.gz"
    want=$(awk -v n="fast-checks-$target.tar.gz" '$2 == n || $2 == "*" n {print $1}' "$sums")
    [ -n "$want" ] && [ -f "$pack" ] || die "the CPU job $cpu_tag packed no programs for $target ($sums)"
    have=$(shasum -a 256 "$pack" | cut -d' ' -f1)
    [ "$have" = "$want" ] || die "$pack is not the bytes FAST-SHA256SUMS names ($have, want $want)"
    got=$(tar -xzOf "$pack" commit 2> /dev/null | head -n 1)
    [ "$got" = "$commit" ] || die "the programs of $cpu_tag are of ${got:-no commit}, not $commit"
    say "programs of $target from the CPU job $cpu_tag: $(tar -xzOf "$pack" fast-run.txt | grep -c .) checks, sha256 ${have:0:12}"
    # THE LIBRARY BYTES (audit w503a): the CPU box's own directory of the target's fast library and the CPU library
    # beside it (tools/ops/cpu_box_checks_job.sh THE PRE-FREEZE GPU PASS's LIBRARIES), the bytes the release build ships,
    # never a library the GPU box assembles or links itself (the AMD droplet's OS is not the CPU box's: its unit-store
    # keys miss and it would link its own, while the gate's verdict keys, library BUILD keys, would carry the pass onto
    # the wheel's different bytes)
    libpack="$(dirname "$sums")/fast-lib-$target.tar.gz"
    lwant=$(awk -v n="fast-lib-$target.tar.gz" '$2 == n || $2 == "*" n {print $1}' "$sums")
    [ -n "$lwant" ] && [ -f "$libpack" ] \
        || die "the CPU job $cpu_tag packed no library directory for $target ($sums): it must be a --fast-pass job (tools/cpu_central.sh check ${commit:0:10} <tier> --fast-pass)"
    lhave=$(shasum -a 256 "$libpack" | cut -d' ' -f1)
    [ "$lhave" = "$lwant" ] || die "$libpack is not the bytes FAST-SHA256SUMS names ($lhave, want $lwant)"
    tar -tzf "$libpack" 2> /dev/null | grep -qx "\./libmojolearn_core_${target}_fast\.so" \
        || die "$libpack holds no libmojolearn_core_${target}_fast.so"
    say "library directory of $target from the CPU job $cpu_tag: sha256 ${lhave:0:12}"

    stage="/root/fast-pass/${commit:0:12}-$target"
    if [ "$vendor" = nvidia ]; then
        # 2. EXACTLY THE COMMIT on the pod (as tools/release_capi.py gate-nvidia: a clean worktree, synced, removed)
        tree="$work/tree"
        git -C "$ROOT" worktree remove --force "$tree" > /dev/null 2>&1 || true
        rm -rf "$tree"; git -C "$ROOT" worktree prune
        git -C "$ROOT" worktree add -q --detach "$tree" "$commit" > "$work/worktree.log" 2>&1 \
            || die "no clean worktree of $commit ($work/worktree.log)"
        bash "$ROOT/tools/nvidia_central.sh" sync "$LANE" "$tree" > "$work/sync-nvidia.log" 2>&1; src=$?
        git -C "$ROOT" worktree remove --force "$tree" > /dev/null 2>&1 || true
        [ "$src" = 0 ] || die "the sync of $commit to the NVIDIA pod failed ($work/sync-nvidia.log)"
        read -r -a box < <(bash "$ROOT/tools/nvidia_central.sh" ssh-target "$LANE") || die "no ssh target of lane $LANE"
        tree_box=/root/mojolearn-$LANE
    else
        bash "$ROOT/tools/do_amd_steward.sh" update "$commit" > "$work/update-amd.log" 2>&1 \
            || die "the droplet's tree did not move to $commit ($work/update-amd.log)"
        read -r -a box < <(bash "$ROOT/tools/do_amd_steward.sh" ssh-target) || die "no ssh target of the AMD droplet"
        tree_box=/root/mojolearn
    fi
    [ ${#box[@]} -gt 0 ] || die "no ssh target for $vendor"
    # 3. the programs on the box (outside every results dir: they are not persisted again)
    ssh "${box[@]}" "rm -rf '$stage' && mkdir -p '$stage/bin' && tar -C '$stage/bin' -xzf -" < "$pack" \
        || die "the programs could not be staged at $stage on the $vendor box"
    ssh "${box[@]}" "mkdir -p '$stage/lib' && tar -C '$stage/lib' -xzf -" < "$libpack" \
        || die "the library directory could not be staged at $stage/lib on the $vendor box"
    # the release gate's fast part's own words (header): the staged library, never built here
    # (NC_LINK_BUILD_LIB=0), judged as the candidate's of this commit (NC_TS_LIB_COMMIT: the tree is that commit, clean)
    run_env=(NC_MODE=fast "NC_LIB_TARGET=$target" "NC_TREE=$tree_box" "NC_EXPECT_COMMIT=$commit" "NC_PROGRAMS=$stage/bin"
             "NC_FAST_LIST=$stage/bin/fast-run.txt" NC_LINK_BUILD_LIB=0 "MOJOLEARN_LIB_DIR=$stage/lib"
             "NC_TS_LIB_COMMIT=$commit")
    if [ "$vendor" = nvidia ]; then
        # 4. submitted to the pod's queue; the Mac's copy of the sm_80_fast table goes with it (nvidia_central.sh submit)
        args=()
        for kv in "${run_env[@]}"; do args+=(--env "$kv"); done
        id=$(bash "$ROOT/tools/nvidia_central.sh" submit "$LANE" --note "fast pass ${commit:0:10}" "${args[@]}" \
                tools/ops/native_checks_gpu_job.sh 2> "$work/submit-nvidia.log" | tail -n 1)
        [ -n "$id" ] || die "the NVIDIA submit failed ($work/submit-nvidia.log)"
        echo "$id" > "$work/nvidia-job.txt"
        say "submitted $id on NVIDIA (lane $LANE). Read it when it is done: MOJOLEARN_ORCHESTRATOR=1 tools/ops/fast_pass.sh read nvidia $id"
        echo "$id"
    else
        # 4. the Mac's copy of the gfx942_fast table, staged beside the programs (nvidia_central.sh submit does this for
        # NVIDIA), then the job, which tools/do_amd_steward.sh run holds to its end
        seed=""
        if [ -f "$NVC_HOME/tables/${target}_fast/table/verdicts.tsv" ]; then
            if COPYFILE_DISABLE=1 tar -C "$NVC_HOME/tables/${target}_fast" -czf - table \
                    | ssh "${box[@]}" "mkdir -p '$stage/seed' && tar -C '$stage/seed' -xzf -"; then
                seed="NC_TABLE_SEED=$stage/seed/table"
            else
                say "the Mac's copy of the ${target}_fast table could not be staged: the job starts from the droplet's table and the repository's copy"
            fi
        fi
        prefix="fast-pass-amd-${commit:0:12}"
        bash "$ROOT/tools/do_amd_steward.sh" run "$prefix" "box-out/$prefix" \
            "${run_env[*]}${seed:+ $seed} bash tools/ops/native_checks_gpu_job.sh" > "$work/run-amd.log" 2>&1
        arc=$?
        tag=$(ls -td "$PERSIST_HOME/$prefix"* 2> /dev/null | head -n 1)
        tag=${tag##*/}
        [ -n "$tag" ] || die "the AMD job's R2 tag was not found under $PERSIST_HOME/$prefix* (rc $arc; $work/run-amd.log)"
        echo "$tag" > "$work/amd-tag.txt"
        say "the AMD pass ended rc $arc (tag $tag). Read it: MOJOLEARN_ORCHESTRATOR=1 tools/ops/fast_pass.sh read amd $tag"
        echo "$tag"
    fi
    ;;
read)
    what=${1:-}; [ -n "$what" ] || usage
    # a job id as submit printed it (nvc1-0003), else a tag (nvc-fast-pass-<utc>-..., fast-pass-amd-<commit>-...)
    if [[ "$what" =~ ^nvc[0-9a-z]*-[0-9]+$ ]]; then
        tag=$(tag_of_job "$what") || die "no persisted job record names $what (its R2 tag is unknown)"
    else
        tag=$what
    fi
    mkdir -p "$PASS_HOME" || die "cannot write $PASS_HOME"
    dest="$PASS_HOME/read-$vendor-$tag"
    python3 "$ROOT/tools/box_persist.py" fetch --tag "$tag" --dest "$dest" --extract > "$dest.fetch.log" 2>&1 \
        || die "could not fetch $tag ($dest.fetch.log)"
    keys=$(find "$dest" -path '*/verdict-table/keys.tsv' 2> /dev/null | head -n 1)
    [ -n "$keys" ] || die "$tag holds no verdict-table/keys.tsv: the pass could not key its checks (its logs/keys.log)"
    run=$(dirname "$(dirname "$keys")")
    [ -f "$run/SUMMARY.md" ] || die "$tag has no SUMMARY.md yet (still running, or cut short)"
    say "$vendor ${target}_fast: $(sed -n 3p "$run/SUMMARY.md")"
    head -n 30 "$run/REPORT.txt" 2> /dev/null
    # the rows into the Mac's copy of the column's table and, all green, into docs/tests/latest/ of this checkout
    bash "$ROOT/tools/nvidia_central.sh" evidence --run "$run"
    ;;
*) usage ;;
esac
