#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# Write src/tokenizer/impl/unicode_table_generated.mojo before anything compiles
# tokenizer/ (tools/ops/capi_build.sh and the other C library builds, pixi run
# check-tokenizer). The table comes from Python's standard unicodedata at the
# version src/tokenizer/impl/unicode_class.mojo pins; see
# tools/tokenizer/gen_unicode_categories.py.
# (Moved with its three generators from src/tokenizer/tools/ by lane src-no-python, 2026-12-09: no Python under src/.
# It runs from the repository root, so every source path below carries src/.)
#
# `--check` (lane src-no-python) is passed to each generator: nothing is written; the class table's text must hash to
# the pin in src/tokenizer/impl/unicode_class.mojo, and each generated file that exists must be exactly what its
# generator writes (tools/ops/merge_checks.sh `unicode`, .github/workflows/light-checks.yml). All three generators
# are checked and the worst exit is returned. The comparison needs a Python whose unicodedata IS the pinned version:
# when neither python3 on PATH nor `pixi exec` gives one, `--check` prints one `SKIP gen_unicode_table --check: ...`
# line (and a GitHub Actions warning) and exits 0, because nothing was compared; it never reads a skip as a pass.
#
# Which Python: python3 on PATH when its unicodedata is the pinned version,
# else a pinned CPython fetched by `pixi exec` (Unicode 16.0.0 is CPython
# 3.14's). A pin change must move PINNED_PYTHON with it.
set -eu
cd "$(dirname -- "$0")/../.."
PINNED_PYTHON="python=3.14"
want=$(sed -n 's/^comptime UNICODE_VERSION_PINNED = "\([^"]*\)"$/\1/p' src/tokenizer/impl/unicode_class.mojo)
[ -n "$want" ] || { echo "gen_unicode_table: no UNICODE_VERSION_PINNED in src/tokenizer/impl/unicode_class.mojo" >&2; exit 2; }
check=0
for arg in "$@"; do
    if [ "$arg" = "--check" ]; then check=1; fi
done

# run_all PYTHON...: the class table, then the NFC tables of models.Tokenizer (lane lm3b:
# tools/tokenizer/gen_unicode_nfc.py), then repr(str)'s non-printable ranges (lane lm1b:
# tools/tokenizer/gen_unicode_printable.py, read by core/py_str_repr.mojo). Writing stops at the first failure; --check
# runs all three and returns the worst exit.
run_all() {
    worst=0
    # then the tokenizer.json steps' character properties (tools/tokenizer/gen_unicode_props.py, read by
    # src/tokenizer/impl/unicode_props.mojo)
    for gen in gen_unicode_categories.py gen_unicode_nfc.py gen_unicode_printable.py gen_unicode_props.py; do
        rc=0
        # $args is word-split on purpose (POSIX sh has no arrays; the generators take only flags: --check, --print-sha)
        # shellcheck disable=SC2086
        "$@" "tools/tokenizer/$gen" $args || rc=$?
        if [ "$rc" -ne 0 ]; then
            if [ "$check" != 1 ]; then exit "$rc"; fi
            if [ "$rc" -gt "$worst" ]; then worst=$rc; fi
        fi
    done
    exit "$worst"
}
args="$*"

if command -v python3 >/dev/null 2>&1 \
    && python3 -c "import sys, unicodedata; sys.exit(unicodedata.unidata_version != '$want')" 2>/dev/null; then
    run_all python3
fi
have=$(python3 -c "import unicodedata; print(unicodedata.unidata_version)" 2>/dev/null || echo "none")
if ! command -v pixi >/dev/null 2>&1; then
    if [ "$check" = 1 ]; then
        echo "SKIP gen_unicode_table --check: python3 on PATH has unicodedata $have, the tables pin $want, and pixi is not installed to fetch $PINNED_PYTHON; nothing was compared"
        if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::warning::gen_unicode_table --check SKIPPED: unicodedata $have is not the pinned $want; nothing was compared"; fi
        exit 0
    fi
    echo "gen_unicode_table: python3 on PATH does not have unicodedata $want and pixi is not installed to fetch $PINNED_PYTHON" >&2
    exit 2
fi
echo "gen_unicode_table: python3 on PATH is not unicodedata $want (it has $have); using pixi exec --spec $PINNED_PYTHON" >&2
run_all pixi exec --spec "$PINNED_PYTHON" -- python3
