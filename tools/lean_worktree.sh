#!/usr/bin/env bash
# Create a worktree without the run evidence under bench/results/, except the
# canonical board directory, for lanes that don't read old evidence.
#
#   tools/lean_worktree.sh <path> <branch>
#
# <branch> is checked out if it exists locally or on origin; otherwise it is
# created from origin/main. Widen later with `git sparse-checkout add <dir>`,
# or drop the filter with `git sparse-checkout disable`.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 <path> <branch>" >&2
  exit 2
fi
path=$1
branch=$2
canonical=bench/results/bench_board/m3ultra-0834
# the dataset pins (manifest.tsv, groups/, repo-data/; small and tracked): tools/dataset_store.sh stage-release
# reads them when a release gate is submitted from a lean worktree (tools/release_capi.py; tools/nvidia_central.sh
# submit, tools/do_amd_steward.sh run). Without them both 0.9.1 gate submits failed (w496, 2026-12-18).
store=bench/results/dataset_store

if git show-ref --verify --quiet "refs/heads/${branch}"; then
  git worktree add --no-checkout "${path}" "${branch}"
elif git show-ref --verify --quiet "refs/remotes/origin/${branch}"; then
  git worktree add --no-checkout -b "${branch}" "${path}" "refs/remotes/origin/${branch}"
else
  # refs/remotes/ spelled out: a local branch named `origin/main` makes the short name ambiguous and the add fails
  git worktree add --no-checkout -b "${branch}" "${path}" refs/remotes/origin/main
fi

# Non-cone patterns: everything, minus bench/results/ and verification/records/, plus the board dir and the
# dataset pins.
git -C "${path}" sparse-checkout set --no-cone \
  '/*' \
  '!/bench/results/' \
  '!/verification/records/' \
  "/${canonical}/" \
  "/${store}/"
git -C "${path}" checkout -q "${branch}"
echo "lean worktree: ${path} on ${branch} (bench/results/ left out except ${canonical}/ and ${store}/)"
