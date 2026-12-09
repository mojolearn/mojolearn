#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# Write src/tokenizer/impl/unicode_table_generated.mojo before anything compiles
# tokenizer/ (bindings/build_host_family.sh tokenizer, pixi run
# check-tokenizer). The table comes from Python's standard unicodedata at the
# version src/tokenizer/impl/unicode_class.mojo pins; see
# tools/tokenizer/gen_unicode_categories.py.
# (Moved with its three generators from src/tokenizer/tools/ by lane src-no-python, 2026-12-09: no Python under src/.
# It runs from the repository root, so every source path below carries src/.)
#
# `--check` (lane src-no-python) is passed to each generator: nothing is written; the class table's text must hash to
# the pin in src/tokenizer/impl/unicode_class.mojo, and each generated file that exists must be exactly what its
# generator writes (tools/ops/merge_checks.sh `unicode`, .github/workflows/light-checks.yml).
#
# Which Python: python3 on PATH when its unicodedata is the pinned version,
# else a pinned CPython fetched by `pixi exec` (Unicode 16.0.0 is CPython
# 3.14's). A pin change must move PINNED_PYTHON with it.
set -eu
cd "$(dirname -- "$0")/../.."
PINNED_PYTHON="python=3.14"
want=$(sed -n 's/^comptime UNICODE_VERSION_PINNED = "\([^"]*\)"$/\1/p' src/tokenizer/impl/unicode_class.mojo)
[ -n "$want" ] || { echo "gen_unicode_table: no UNICODE_VERSION_PINNED in src/tokenizer/impl/unicode_class.mojo" >&2; exit 2; }
if command -v python3 >/dev/null 2>&1 \
    && python3 -c "import sys, unicodedata; sys.exit(unicodedata.unidata_version != '$want')" 2>/dev/null; then
    # the class table, then the NFC tables of models.Tokenizer (lane lm3b: tools/tokenizer/gen_unicode_nfc.py), then
    # repr(str)'s non-printable ranges (lane lm1b: tools/tokenizer/gen_unicode_printable.py, read by core/py_str_repr.mojo)
    python3 tools/tokenizer/gen_unicode_categories.py "$@"
    python3 tools/tokenizer/gen_unicode_nfc.py "$@"
    exec python3 tools/tokenizer/gen_unicode_printable.py "$@"
fi
if ! command -v pixi >/dev/null 2>&1; then
    echo "gen_unicode_table: python3 on PATH does not have unicodedata $want and pixi is not installed to fetch $PINNED_PYTHON" >&2
    exit 2
fi
echo "gen_unicode_table: python3 on PATH is not unicodedata $want; using pixi exec --spec $PINNED_PYTHON" >&2
pixi exec --spec "$PINNED_PYTHON" -- python3 tools/tokenizer/gen_unicode_categories.py "$@"
pixi exec --spec "$PINNED_PYTHON" -- python3 tools/tokenizer/gen_unicode_nfc.py "$@"
exec pixi exec --spec "$PINNED_PYTHON" -- python3 tools/tokenizer/gen_unicode_printable.py "$@"
