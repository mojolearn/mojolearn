#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_build.sh -- THE CORE AS A PLAIN C LIBRARY (lane CAPI, 2026-12-05; modelled on
# tools/ops/core_only_build.sh).
#
#   1. stages capi/mojolearn_core_capi.mojo's import closure, and nothing else, into a fresh directory
#      (packaging/native/stage.py `sources`, which REFUSES a closure file importing Python or bindings/), so the
#      compile physically sees no bindings/ and no python/;
#   2. builds it there: mojo build --emit shared-lib with the CPU column's defines, identical mode, to
#      build/capi/libmojolearn_core.dylib (macOS) or .so (Linux);
#   3. lists the exported mojolearn_* symbols (nm -gU / nm -D --defined-only) and fails when one function
#      capi/mojolearn_core.h declares is not exported; lists the linked libraries (otool -L / ldd) and fails on a
#      libpython.
# One compile, serial by nature (one root, one link): the compiler parallelizes inside.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=capi/mojolearn_core_capi.mojo
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
out="$PWD/build/capi/libmojolearn_core.$ext"
stage_dir=$(mktemp -d)
trap 'rm -rf "$stage_dir"' EXIT
python3 - "$stage_dir" "$root" <<'PY'
import shutil
import sys
from pathlib import Path
sys.path.insert(0, "packaging/native")
import stage  # noqa: E402

root = Path(".").resolve()
dest = Path(sys.argv[1])
paths = stage.sources(root, sys.argv[2:], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"})
for p in paths:
    rel = p.relative_to(root)
    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest / rel)
print("capi_build: staged %d files; no adapter and no Python import in the closure" % len(paths))
PY
mkdir -p build/capi
pixi run bash -c 'cd "$1" && mojo build --emit shared-lib -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . -o "$2" "$3"' \
    _ "$stage_dir" "$out" "$root" || { echo "capi_build: $root did not compile"; exit 1; }
if [ "$ext" = dylib ]; then
    syms=$(nm -gU "$out" | awk '{print $NF}' | sed 's/^_//' | grep '^mojolearn_' | sort -u)
    libs=$(otool -L "$out")
else
    syms=$(nm -D --defined-only "$out" | awk '{print $NF}' | grep '^mojolearn_' | sort -u)
    libs=$(ldd "$out" 2> /dev/null || true)
fi
echo "capi_build: $out exports:"
printf '  %s\n' $syms
echo "capi_build: linked libraries:"
printf '%s\n' "$libs"
status=0
for f in $(sed -n 's/^int64_t[ \t]*\(mojolearn_[a-z_]*\)[ \t]*(.*/\1/p' capi/mojolearn_core.h); do
    printf '%s\n' "$syms" | grep -qx "$f" || { echo "capi_build: $f (capi/mojolearn_core.h) is not exported"; status=1; }
done
if printf '%s\n' "$libs" | grep -qi python; then
    echo "capi_build: $out links Python:"; printf '%s\n' "$libs" | grep -i python; status=1
fi
[ $status = 0 ] && echo "capi_build: PASS ($out)"
exit $status
