#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/core_only_build.sh [--stage-only] [ROOT.mojo ...] -- THE CORE, BUILT WITH NO PYTHON ADAPTER PRESENT
# (lane SPLIT, 2026-12-05).
#
# The core's dependencies: the Mojo toolchain and its standard library (std, max: pixi.toml), NOTHING of Python:
# no `python` / `std.python` import, no module of the Python adapter (bindings/), no Python package. The core is
# every library directory of the repository outside bindings/ (the adapter), tests/, bench/, experiments/, tools/,
# python/, packaging/ and docs/; checks/ is the core's own test tree.
#
# What this does, for each ROOT (relative to the import root src/; default core/tests/core_member_smoke.mojo, the
# Mojo-only member test):
#   1. stages the ROOT's import closure, and nothing else, into a fresh directory with the same paths
#      (tools/ops/stage.py `sources`: the core's closure reader; it REFUSES a closure file
#      that imports Python (`python`, `std.python`) or a module of the adapter (`bindings.*`)), so the staged tree
#      physically holds no bindings/, no python/ and no Python import;
#   2. compiles the ROOT there with that directory as the only include root and the CPU column's defines
#      (tools/ops/native_testsuite.sh `column_flags cpu`), to build/core-only/<stem>;
#   3. runs it with an empty environment, and lists the binary's linked libraries (otool -L / ldd): a libpython there
#      fails the run.
# So a core file that imported the adapter or Python fails at step 1 (by the closure reader) and, were the reader
# wrong, at step 2 (the compiler finds no bindings/ in the staged tree). Generated sources (tokenizer's Unicode table)
# are not produced here: a ROOT whose closure needs one fails at step 1 as unresolved.
#
# --stage-only: step 1 alone (no compile; the source checks may run it).
set -euo pipefail
cd "$(dirname "$0")/../.."
stage_only=0
if [ "${1:-}" = "--stage-only" ]; then stage_only=1; shift; fi
roots=("$@")
[ ${#roots[@]} -gt 0 ] || roots=(core/tests/core_member_smoke.mojo)
stage_dir=$(mktemp -d)
trap 'rm -rf "$stage_dir"' EXIT
python3 - "$stage_dir" "${roots[@]}" <<'PY'
import shutil
import sys
from pathlib import Path
sys.path.insert(0, "tools/ops")
import stage  # noqa: E402

root = Path("src").resolve()  # the Mojo import root (2026-12-09): each ROOT is import-root-relative, as the stage is
dest = Path(sys.argv[1])
repo = root.parent  # bench/ (imported by a few checks) stays at the repository root: a second import root
paths = stage.sources(root, sys.argv[2:], also=(repo,))
for p in paths:
    rel = stage.rel_of(p, (root, repo))
    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest / rel)
tops = sorted({stage.rel_of(p, (root, repo)).parts[0] for p in paths})
print("core_only_build: staged %d files (%s); no adapter and no Python import in the closure" % (len(paths), ", ".join(tops)))
PY
[ $stage_only = 1 ] && exit 0
mkdir -p build/core-only
status=0
for r in "${roots[@]}"; do
    stem=$(basename "$r" .mojo)
    out="$PWD/build/core-only/$stem"
    # The compile runs INSIDE the staged directory (the `cd` is in the command pixi runs), so neither the include
    # root nor the working directory holds the checkout's bindings/.
    # ONE COMPILER THREAD PER UNIT (AGENTS.md "Compiles", Andrew 2026-12-06; bindings/compile_jobs.sh): -j 1 unless
    # MOJOLEARN_COMPILE_JOBS overrides (mojo's default is every thread).
    echo "core_only_build: $r, ${MOJOLEARN_COMPILE_JOBS:-1} compiler thread(s)"
    # (an earlier run's program is removed first: the one run below is this compile's, or there is none and it is red)
    rm -f "$out"
    pixi run bash -c 'cd "$1" && mojo build -j "$4" -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . -o "$2" "$3"' \
        _ "$stage_dir" "$out" "$r" "${MOJOLEARN_COMPILE_JOBS:-1}" || { echo "core_only_build: $r did not compile (exit $?)"; status=1; continue; }
    [ -s "$out" ] || { echo "core_only_build: $r did not compile: exit 0 and no program at $out"; status=1; continue; }
    if command -v otool > /dev/null; then libs=$(otool -L "$out"); else libs=$(ldd "$out" 2> /dev/null || true); fi
    # a here-string, not `printf | grep -q`: under pipefail grep -q's early exit can SIGPIPE printf, the pipeline
    # reads as "no match" and a binary that links Python passes (tools/ops/check_pipefail_pipes.py)
    if grep -qi python <<< "$libs"; then
        echo "core_only_build: $out links Python:"; printf '%s\n' "$libs" | grep -i python; status=1; continue
    fi
    env -i PATH=/usr/bin:/bin "$out" || { echo "core_only_build: $out failed"; status=1; }
done
exit $status
