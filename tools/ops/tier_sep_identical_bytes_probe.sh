#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# DOES A DISPATCH-ONLY EDIT MOVE AN IDENTICAL BINARY? (lane tier-sep-classical, 2026-12-02; orchestrator only:
# it compiles.) A fast route opened in a shared file adds an import, an `or CF_<NAME>` term and comment lines; the
# identical value of every gate is unchanged, but the lines below shift. If the compiler embeds source positions
# (debug info, assertion locations) the identical bytes move and the wheels' content key (the old
# tools/release_content_key.py, deleted; at 838ad63a2e) owes those lanes once even on NVIDIA and the host. This builds one development group at OLD and NEW in two
# detached worktrees and compares the bytes.
#
#   bash tools/compile_slot.sh bash tools/ops/tier_sep_identical_bytes_probe.sh OLD NEW [group] [set]
#   e.g. OLD=203de885c9^ NEW=203de885c9 group=spectral set=host   (fast-3-classical's lanczos dispatch edit)
#
# Result line: PROBE group=<g> set=<s> same_bytes=<yes|no> old=<sha256> new=<sha256>; logs in the out dir.
set -euo pipefail
old=${1:?OLD commit}; new=${2:?NEW commit}; group=${3:-spectral}; set_=${4:-host}
repo=$(git rev-parse --show-toplevel)
out=${MOJOLEARN_PROBE_OUT:-$HOME/mojolearn-evidence/tier-sep-bytes-probe/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out"
for side in old new; do
  rev=${!side}
  wt="$out/wt-$side"
  git -C "$repo" worktree add --detach "$wt" "$rev" > "$out/$side-worktree.log" 2>&1
  (cd "$wt" && python3 tools/development_build.py build --sets "$set_" --group "$group" \
      --cache "$out/cache-$side" --evidence "$out/evidence-$side" --json "$out/$side.json") \
      > "$out/$side-build.log" 2>&1 || { echo "PROBE build failed on $side: $out/$side-build.log"; exit 1; }
done
digest() { find "$out/cache-$1" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 | sort -z \
             | xargs -0 shasum -a 256 | awk '{print $1}' | shasum -a 256 | awk '{print $1}'; }
a=$(digest old); b=$(digest new)
echo "PROBE group=$group set=$set_ same_bytes=$([ "$a" = "$b" ] && echo yes || echo no) old=$a new=$b out=$out"
for side in old new; do git -C "$repo" worktree remove --force "$out/wt-$side" > /dev/null 2>&1 || true; done
