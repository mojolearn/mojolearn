#!/usr/bin/env bash
# Run inside an activated IDENTICAL toolchain, or set MOJO to its mojo binary.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:?usage: check_embedding_plan_sort.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
out=$(cd "$out" && pwd)
mojo_bin=${MOJO:-mojo}
"$mojo_bin" build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I "$repo/src" -I "$repo" "$repo/src/embedding/checks/embedding_check.mojo" -o "$out/embedding-check"
MOJOLEARN_EMB_CHECK_CLAUSE_D=1 "$out/embedding-check" > "$out/fixture.log" 2>&1
"$mojo_bin" build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I "$repo/src" -I "$repo" "$repo/src/embedding/checks/embedding_sort_check.mojo" -o "$out/embedding-sort-check"
"$out/embedding-sort-check" > "$out/edges.log" 2>&1
# The reversed-tie negative control is a listed patch arm (tools/identity_lanes/autograd.checks, emb_sort_negative_control).
printf '%s\n' 'PASS: production plan/geometry and edge cases' > "$out/verdict.txt"
