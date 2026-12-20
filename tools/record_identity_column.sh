#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# record_identity_column.sh <device-label> <outdir>
#
# ONE DEVICE COLUMN OF THE RELEASE'S ONE VERIFICATION, BY THE CORE VERIFY ONLY (lane verify-in-core, 2026-12-08;
# Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old
# Python-only code is not used", "Verify once, before the release", "The CPU column is required"). Until d644b934fd
# this script recorded the old Python harness's column (tools/identity_break.py, bindings/mojolearn/_verify_reference.py);
# that path is gone: nothing here imports the old package.
#
# The label names the column (TARGET overrides): cpu* -> host (libmojolearn_core), apple* / metal* -> metal,
# nvidia* and amd* -> the vendor's ONE verified target (tools/ops/release_targets.py VERIFY: sm_80, gfx942; the GPU
# libraries libmojolearn_core_<target>_identical). The
# library is LIB_DIR/lib<name>.<so|dylib> (default build/capi, tools/ops/capi_build.sh's output), built from the
# frozen source of this checkout.
#
#   cpu label   THE CPU COLUMN, FIRST: the core verify runs every lane (lanes with no reference yet are allowed: they
#               are what it records), then `tools/ops/gen_verify_table.py --record` takes the references from that
#               run's evidence document into core/verify_references.json and rewrites core/verify_table.mojo
#               (NEW_VERSION=1: a version whose bits changed on purpose, every column together: --new-version, with
#               EXPLAINED=<file> naming every differing lane whose change is explained: any other refuses). Commit
#               the two files; every GPU library is then built from that commit.
#   GPU label   the core verify runs every lane on that column against the recorded references: every lane MATCHED
#               (or NOT_ON_COLUMN where the lane declares it) is the vendor's pass; a lane that DIFFERS is a bug to fix
#               in code, never a reference to regenerate (AGENTS.md "Identity and bits").
#
# Output under <outdir>/<label>/: tools/ops/core_verify_column.sh's files (core-verify.json THE COLUMN: per-lane
# outcome, digest, reference and wall time ns; core-verify.log, tamper.log, slow.log, SUMMARY.txt). Two columns are
# compared cell by cell by the core: `python -m mojolearn_capi verify --compare A/core-verify.json B/core-verify.json`.
# The last line of stdout: RECORDED <outdir>/<label>/core-verify.json rc=<n> admissible=<yes|NO>
#
# Environment: TARGET, LIB_DIR, PYTHON (the interpreter that runs the adapter; default python3), SLOW_MS (the per-lane
# budget, default 2000 ms), NEW_VERSION, EXPLAINED (with NEW_VERSION=1), COMMIT (the source commit the library was built from; default HEAD).
# Parallel plan: the core verify spreads its lanes over the host's cores itself (core/core_verify.mojo PARALLEL PLAN).
#
# CHANGED ONLY (lane changed-only, 2026-12-10; AGENTS.md part 4: reuse is the default of this script, a full record the
# flag): the column runs with this machine's records of it and the last recorded release's as priors
# (tools/release_changed.py priors / decide: a unit is taken only when the keys beside the library are bound to its
# bytes, its key and bytes are a passed prior's, same harness and form); the column's record is then stored on this
# machine for its next run. --record-all (or --rebuild-all, AGENTS.md's word) passes no prior: every unit runs.
set -uo pipefail
die() { echo "record_identity_column: $*" >&2; exit 2; }
RECORD_ALL=0
ARGS=()
for a in "$@"; do
    case "$a" in
        --record-all|--rebuild-all) RECORD_ALL=1 ;;
        -*) die "unknown flag $a (--record-all)" ;;
        *) ARGS+=("$a") ;;
    esac
done
[ ${#ARGS[@]} -eq 2 ] || die "usage: record_identity_column.sh [--record-all] <device-label> <outdir> (the old --models mode went with the old verifier)"
LABEL=${ARGS[0]}
OUT=${ARGS[1]}
if [ "${NEW_VERSION:-0}" = 1 ] && [ ! -s "${EXPLAINED:-}" ]; then
    die "NEW_VERSION=1 needs EXPLAINED=<file>: the differing lanes whose change is explained, one name a line"
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ -n "${TARGET:-}" ]; then
    target=$TARGET
else
    case "$LABEL" in
        cpu*) target=host ;;
        apple*|metal*) target=metal ;;
        # ONE VERIFICATION PER VENDOR (AGENTS.md, Andrew 2026-12-20): a vendor's label names the ONE target
        # tools/ops/release_targets.py VERIFY gives it (NVIDIA: sm_80's PTX library; AMD: gfx942)
        nvidia*) target=$("${PYTHON:-python3}" "$ROOT/tools/ops/release_targets.py" verify-target cuda) \
            || die "tools/ops/release_targets.py verify-target cuda failed" ;;
        amd*) target=$("${PYTHON:-python3}" "$ROOT/tools/ops/release_targets.py" verify-target hip) \
            || die "tools/ops/release_targets.py verify-target hip failed" ;;
        *) die "label $LABEL names no column (cpu*, apple*, metal*, nvidia*, amd*); or set TARGET" ;;
    esac
fi
col="$OUT/$LABEL"
mkdir -p "$col" || die "cannot make $col"
args=(--target "$target" --mode identical --lib-dir "${LIB_DIR:-$ROOT/build/capi}" --slow "${SLOW_MS:-2000}")
[ "$target" = host ] && args+=(--allow-owed)
# the column word of tools/release_core_columns.py COLUMNS (the record store and the tree's records are by it)
# (one word per vendor: every NVIDIA target is `cuda`, every AMD target `hip`)
case "$target" in host) column=cpu ;; metal) column=metal ;; sm_*) column=cuda ;; gfx*) column=hip ;; *) column=$target ;; esac
if [ "$RECORD_ALL" != 1 ]; then
    while IFS= read -r p; do [ -n "$p" ] && args+=(--reuse-unchanged "$p"); done \
        < <("${PYTHON:-python3}" "$ROOT/tools/release_changed.py" priors --column "$column" 2> /dev/null)
fi
bash "$ROOT/tools/ops/core_verify_column.sh" "${args[@]}" "$col"
rc=$?
"${PYTHON:-python3}" "$ROOT/tools/release_changed.py" store "$col" --column "$column" > /dev/null 2>&1 || true
if [ "$target" = host ] && [ "$rc" -eq 0 ]; then
    # the TREE's commit (a box tree synced by tools/dev_pod.sh has its HEAD at the merge base and the synced commit in
    # its sync record; a detached build tree's HEAD is not the source commit): tools/ops/tree_commit.sh, as before
    if [ -z "${COMMIT:-}" ]; then
        . "$ROOT/tools/ops/tree_commit.sh"
        COMMIT=$(tree_commit "$ROOT")
    fi
    export MOJOLEARN_COMMIT=$COMMIT
    rec=(--record "$col/core-verify.json" --commit "$COMMIT")
    # audit fix-verify: --new-version records a differing lane only when EXPLAINED (a file of the lanes whose change
    # is traced to a commit) names it (tools/ops/gen_verify_table.py RECORDING RULES)
    [ "${NEW_VERSION:-0}" = 1 ] && rec+=(--new-version --explained "$EXPLAINED")
    "${PYTHON:-python3}" "$ROOT/tools/ops/gen_verify_table.py" "${rec[@]}" > "$col/record.log" 2>&1
    rc=$?
    echo "record rc=$rc record.log" >> "$col/SUMMARY.txt"
    tail -n 3 "$col/record.log"
fi
echo "RECORDED $col/core-verify.json rc=$rc admissible=$([ "$rc" -eq 0 ] && echo yes || echo NO)"
exit $rc
