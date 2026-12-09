#!/bin/sh
# One program per bisect variant (src/sequence/checks/af_kb/vN.mojo (each self-contained)).
# (Moved from src/sequence/checks/af_kb/run_all.sh by lane src-no-python, 2026-12-09: no program under src/. It runs
# in src/, the Mojo import root, wherever it is called from.)
cd "$(dirname "$0")/../../src" || exit 2
for v in 0 1 2 3 4 5 6 7 8 9 10 11; do
    out=$(pixi run -e default mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . sequence/checks/af_kb/v$v.mojo 2>&1)
    echo "$out" | grep -E "^V[0-9]" || echo "V$v: NO RESULT: $(echo "$out" | grep -E "error:" | head -2 | tr '\n' ' ')"
done
