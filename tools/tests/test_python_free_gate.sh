#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The gate refuses, before any compile, a tree whose kernel directory or RUN
# module imports Python (tools/python_free_dirs.sh, an import grep).
#
# Builds a scratch copy of the gate (the script and its doors list), plants
# `from python import PythonObject` in a scratch kernel file, and checks that
# tools/python_free_dirs.sh refuses. Nothing is compiled: `mojo` and `pixi`
# on PATH are stubs that leave a marker, and the test fails if the compiler stub
# ran. Runs in a second or two. (The old package's builders, bindings/merged_build.sh
# and tools/development_build.py, were checked here too; they went with the old package.)
#
# Usage: bash tools/tests/test_python_free_gate.sh
set -u -o pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/python-free-gate.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
fails=0
pass() { echo "ok   $1"; }
fail() { echo "FAIL $1" >&2; fails=$((fails + 1)); }

stubs=$scratch/stubs
mkdir -p "$stubs"
for tool in mojo pixi; do
    printf '#!/bin/sh\necho %s >> "%s/compiler.marker"\nexit 99\n' "$tool" "$scratch" > "$stubs/$tool"
done
chmod +x "$stubs"/*
export PATH="$stubs:$PATH"

tree=$scratch/tree
mkdir -p "$tree/tools" "$tree/tests" "$tree/src/core"
cp "$repo/tools/python_free_dirs.sh" "$repo/tools/python_free_doors.txt" "$tree/tools/"
# A clean kernel, a listed entry table, a clean RUN module under tests/ (a tree the
# kernel check skips, so only the RUN-module rule judges it), and a test file that
# imports Python (allowed: tests/ is never built into the library). The old
# package's tree bindings/ played that part until it was deleted (2026-12-08).
printf 'def kernel(x: Int) -> Int:\n    return x + 1\n' > "$tree/src/core/clean_kernel.mojo"
printf 'def entry(x: Int) -> Int:\n    return x\n' > "$tree/src/core/demo_entry_table.mojo"
printf 'def run(x: Int) -> Int:\n    return x\n' > "$tree/tests/demo_run.mojo"
printf 'from python import PythonObject\n\ndef unpack(o: PythonObject):\n    pass\n' > "$tree/tests/demo_boundary.mojo"
git -C "$tree" init -q
git -C "$tree" add -A
git -C "$tree" -c user.name=test -c user.email=test@localhost commit -q -m clean

plant='from python import PythonObject'

# 1. The clean tree passes.
bash "$tree/tools/python_free_dirs.sh" > "$scratch/clean.log" 2>&1 \
    && pass "clean tree passes" || { fail "clean tree passes"; tail -n 5 "$scratch/clean.log" >&2; }

# 2. A scratch kernel file that imports Python (untracked: the compiler reads it).
printf '%s\n\ndef k(o: PythonObject):\n    pass\n' "$plant" > "$tree/src/core/scratch_kernel.mojo"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/dirty.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'core/scratch_kernel.mojo' "$scratch/dirty.log" \
    && pass "python_free_dirs.sh refuses the planted kernel (rc 1)" \
    || { fail "python_free_dirs.sh refuses the planted kernel (rc $rc)"; tail -n 5 "$scratch/dirty.log" >&2; }

# 3. The committed plant, judged as the pre-push hook does (a commit argument).
git -C "$tree" add -A
git -C "$tree" -c user.name=test -c user.email=test@localhost commit -q -m plant
(cd "$tree" && bash tools/python_free_dirs.sh HEAD) > "$scratch/commit.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'core/scratch_kernel.mojo' "$scratch/commit.log" \
    && pass "a commit with the plant is refused (rc 1)" || fail "a commit with the plant is refused (rc $rc)"
git -C "$tree" rm -q src/core/scratch_kernel.mojo
git -C "$tree" -c user.name=test -c user.email=test@localhost commit -q -m unplant

# 4. A RUN module under tests/ that imports Python (the *_run.mojo pattern).
printf '%s\n' "$plant" >> "$tree/tests/demo_run.mojo"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/run.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'tests/demo_run.mojo' "$scratch/run.log" \
    && pass "a *_run.mojo under tests/ that imports Python is refused" || fail "*_run.mojo refused (rc $rc)"
git -C "$tree" checkout -q -- tests/demo_run.mojo

# 5. A listed door that imports Python, and a listed door that does not exist.
printf 'core/demo_door.mojo\ncore/gone.mojo\n' >> "$tree/tools/python_free_doors.txt"
printf '%s\n' "$plant" > "$tree/src/core/demo_door.mojo"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/door.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'core/demo_door.mojo' "$scratch/door.log" && grep -q 'core/gone.mojo' "$scratch/door.log" \
    && pass "a listed door that imports Python, and a missing listed door, are refused" || fail "listed doors (rc $rc)"
rm -f "$tree/src/core/demo_door.mojo"
git -C "$tree" checkout -q -- tools/python_free_doors.txt

# 5b. A core file that imports a module of the deleted old package.
printf 'from bindings.demo_door import unpack\n' > "$tree/src/core/imports_old.mojo"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/import.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'core/imports_old.mojo imports bindings.demo_door' "$scratch/import.log" \
    && pass "a core file importing bindings.<x> is refused" || fail "bindings import refused (rc $rc)"
rm -f "$tree/src/core/imports_old.mojo"

# 6. Outside git (a `git archive` source tree on a box): the plain-grep fallback.
rm -rf "$tree/.git"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/nogit-clean.log" 2>&1 \
    && pass "no git: clean tree passes" || { fail "no git: clean tree passes"; tail -n 5 "$scratch/nogit-clean.log" >&2; }
printf '%s\n' "$plant" > "$tree/src/core/scratch_kernel.mojo"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/nogit-kernel.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'core/scratch_kernel.mojo' "$scratch/nogit-kernel.log" \
    && pass "no git: the planted kernel is refused" || fail "no git: planted kernel refused (rc $rc)"
rm -f "$tree/src/core/scratch_kernel.mojo"
printf '%s\n' "$plant" >> "$tree/tests/demo_run.mojo"
bash "$tree/tools/python_free_dirs.sh" > "$scratch/nogit-run.log" 2>&1
rc=$?
[ $rc = 1 ] && grep -q 'tests/demo_run.mojo' "$scratch/nogit-run.log" \
    && pass "no git: a *_run.mojo that imports Python is refused" || fail "no git: *_run.mojo refused (rc $rc)"

if [ -e "$scratch/compiler.marker" ]; then
    fail "a compiler stub ran: $(tr '\n' ' ' < "$scratch/compiler.marker")"
else
    pass "no compiler ran"
fi
[ $fails = 0 ] && echo "test_python_free_gate: all passed" || { echo "test_python_free_gate: $fails failed" >&2; exit 1; }
