#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/capi_smoke.sh -- the plain C test of the core's C library (lane CAPI, 2026-12-05): compiles
# capi/tests/capi_smoke.c with the system C compiler against build/capi/libmojolearn_core (tools/ops/capi_build.sh
# first; no Python, no Mojo in the test) and runs it with an empty environment. It prints `capi_smoke: PASS`.
# One small test program, serial by nature (its cases share one library load).
set -euo pipefail
cd "$(dirname "$0")/../.."
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
lib="$PWD/build/capi/libmojolearn_core.$ext"
[ -f "$lib" ] || { echo "capi_smoke: $lib is missing: run tools/ops/capi_build.sh first"; exit 1; }
cc -std=c11 -O1 -Wall -Wextra -I capi -o build/capi/capi_smoke capi/tests/capi_smoke.c \
    -L build/capi -lmojolearn_core -Wl,-rpath,"$PWD/build/capi" -lm
env -i PATH=/usr/bin:/bin build/capi/capi_smoke
