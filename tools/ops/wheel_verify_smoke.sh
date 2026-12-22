#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/wheel_verify_smoke.sh WHEEL_DIR OUT
#
# DOES VERIFY STILL RUN, AND DO THE PYTHON BOUNDARIES STILL WORK, from a BUILT Linux CPU wheel. Runs on the release's
# built wheel on GitHub's free CPU runners (.github/workflows/verify-smoke.yml, release-only since 2026-12-12: the
# release tool's build-linux dispatches it on the frozen sha), and wherever else it is called. It is NOT the identity
# verification: it compares nothing across vendors, records nothing, writes no reference and never replaces the
# release's one verification (AGENTS.md "Verify once, before the release"). The verify command is protected
# (AGENTS.md): this is how a wave learns it broke verify before the release does.
#
# WHEEL_DIR holds the packed wheels of one measurement build (~/mojolearn-evidence/measurement-builds/<commit12>/<commit12>/dist/linux/ of
# `pixi run release candidate --commit SHA`): the core wheel (mojolearn_core-*.whl) is installed, exactly as built, into a fresh
# venv with NumPy (the `verify` extra; the release columns install it beside the wheel the same way). Every step
# runs from an empty directory with `python -I`, so no source tree is on sys.path. Steps, each logged under OUT
# with its exit code on one line of OUT/SUMMARY.txt; a failed step never stops the later ones:
#   install    fresh venv, the core wheel + numpy
#   imports    (a) `import mojolearn` and every public module tools/public_api_surface.py lists in the installed
#              package, one process per module
#   core-verify (b, c) THE CORE VERIFY on the INSTALLED wheel's C library (tools/ops/core_verify_column.sh over the
#              venv's mojolearn/lib/, the split library's front and units as installed; CORE_TARGET): every lane, the
#              core's tamper test, every lane timed against the one budget (lane verify-in-core, 2026-12-08: the old package's
#              `verify --tamper-test` and its harness lanes are gone; lane reuse-probe, 2026-12-11: the installed
#              library, was CORE_LIB_DIR); run through THE PUBLIC COMMAND (--installed, lane w520-c1): every unit is
#              `python -I -m mojolearn verify --units <unit>` of the INSTALLED package with no library directory from
#              the environment, and the tamper test is its `verify --tamper-test`
#   verify     the lane-list comparison (lane w520-c1; it ran every lane and the tamper test a second time until then):
#              `python -m mojolearn verify --report --json` of the INSTALLED package (runs nothing) must name exactly
#              the lanes of the core-verify step's document
#   units-load every family unit of the installed split wheel is installed beside every front and opens
#              (tools/ops/wheel_units_load.py; a unit with no lanes is opened by no verify step)
#   test-deps  pytest (pinned like autograd_smoke.PYTEST_PIN), scipy, scikit-learn, and the boundary/adapter test
#              dependencies SMOKE_EXTRAS (pinned: CPU torch, the `mojolearn-core[torch]` extra, with onnx and
#              onnxscript, torch.onnx.export's packages the tests that export a module need (no longer in the extra:
#              lane onnx-port); pandas), added AFTER (a)-(c) so those still run on the core wheel + numpy alone. The
#              extras are DOWNLOADED in the background from the start of `install` (extras-download.log, its own
#              SUMMARY line, not a verdict step), in parallel with the install, imports and core-verify steps, so
#              test-deps only installs local files. anndata and
#              medimage are not added to THIS venv: each extra gets its own venv in the `adapters` step (f).
#              (The `frames` step, the Python frames census tools/ops/python_frames_census.py over the old harness's
#              lanes, is deleted with the old verify; at 838ad63a2e.)
#   tests     (d) the pytest files of SOURCE_ROOT/python_capi/tests against the installed runtime
#              (tools/python_test_inventory.py INSTALLED_BOOTSTRAP; MOJOLEARN_LIB_DIR and MOJOLEARN_LIB_NAME unset, so
#              python_capi/tests/conftest.py serves `mojolearn_capi` from the installed `mojolearn` and the wheel's
#              own library is loaded; audit parity-tests: the old package's bindings/mojolearn/tests went with it),
#              one process per file (one per test for a file longer than an even share of the pool); GPU and
#              optional-dependency tests skip with their reason and a file of skips only is listed as `env`
#              (tests/ENV.txt), never as passed
#   adapters   (f) every adapter and front-end WITH ITS OWN EXTRA (lane adapter-smoke-1, 2026-11-30): per extra of
#              mojolearn-core (torch, anndata, medimage) a fresh venv `pip install '<core wheel>[<extra>]'
#              [<plugin>]` exactly as a user installs it (a wrong pin or a dependency missing from the extra fails;
#              an extra that cannot install on this platform is a failure, never environment), built in the
#              background from the start (adapters-install, its own SUMMARY line, not a verdict step); then the
#              adapter modules imported before any test package is added, the adapter's own test files and checkers
#              on every side (GPU mode: the GPU set and MOJOLEARN_VENDOR=cpu), with the run_torch round trip of the
#              release gate on every side (tools/check_native_adapters.py; the MAX round trip went with the MAX
#              operations, 2026-11-30).
#              wheel_verify_smoke.py ADAPTERS. Not under SMOKE_NUMERIC_MODE=fast (the adapters are judged in
#              identical: bit for bit the Python API)
# Parallel plan: tools/ops/wheel_verify_smoke.py (one worker per core; units longest first by the measured seconds
# of tools/ops/wheel_verify_smoke_plan/<pool>.tsv, <pool>.gpu.tsv in GPU mode, or MEMORY_FROM; each unit starts when
# its measured peak RSS fits and, in GPU mode, its measured peak device memory fits in the GPU's free memory; module
# docstring GPU MEMORY). Each pool's results.tsv records peak_rss_mb and peak_gpu_mb per unit for the next plan.
# Crashes: a unit or step that dies by a signal is rerun under `python -X faulthandler` and gdb (when on PATH);
# traces in OUT/crashes/<unit>.txt, the top frame per crash in SUMMARY.txt.
# Environment: PYTHON (default python3), SOURCE_ROOT (the checkout whose tests run; default this script's tree),
# SOURCE_COMMIT (the wheel's commit, for the harness's provenance), VENV (default a fresh mktemp dir),
# MEMORY_FROM (an earlier OUT: plan each pool from its results.tsv instead of the committed plan), STEPS (default all),
# SMOKE_NUMERIC_MODE (identical, the default, or fast: every unit's MOJOLEARN_NUMERIC_MODE; wheel_verify_smoke.py
# NUMERIC MODE). Under fast (GPU mode, a wheel built with MOJOLEARN_RELEASE_MODES="identical fast") the default STEPS
# are install,imports,fast,test-deps,tests: the `fast`
# step (tools/ops/fast_smoke.py) asks what fast promises (per family with fast kernels one small GPU fit in fast and in
# identical judged on finite results, shapes and quality within a stated band, never bits; per family without them
# the by-name refusal; the documented refusals once), the core-verify step is not run, and the tests step runs
# only the files that ask the fast tier (wheel_verify_smoke.py FAST SMOKE). Under identical nothing changes.
# GPU MODE (SMOKE_SIDE=gpu; Andrew 2026-11-25: the smoke runs on the GPU side too, cheap and fast, after every build;
# tools/ops/gpu_smoke_job.sh runs it on the L40S): WHEEL_DIR holds the core wheel and exactly one GPU plugin wheel
# (mojolearn_nvidia-*.whl or mojolearn_amd-*.whl); `install` installs both and fails unless mojolearn.vendor() is a
# GPU vendor; `core-verify` runs the core verify on the GPU column's library (CORE_TARGET); every pool's
# workers are the core allocation, and the GPU's memory is planned PER UNIT (wheel_verify_smoke.py GPU MEMORY): each
# unit's peak device memory is sampled from the driver (nvidia-smi per process; AMD KFD or rocm-smi; Apple not
# sampled) into results.tsv, a unit starts when its measured peak (x1.2) fits in the device's free memory beside the
# running units, an unmeasured unit reserves the upper tail of the measured peaks (SMOKE_GPU_MB_PER_WORKER, default
# wheel_verify_smoke.py GPU_MEM_PER_WORKER_MB, until enough are measured), and a unit that fails with the device's
# out-of-memory error is rerun once alone at the end of its pool (<pool>/RETRIED.tsv: `retried-alone ok` or failed).
# The header adds the GPU name, driver and memory and the parallel plan.
# Same SUMMARY.txt format.
# Exit 0 only when every step passed.
set -u
# lane w6-core: THE STRICT WORD (src/capi/tests/smoke_verify.h `verify_strict`, lean/Tests/Main.lean testVerify): the
# verify smoke fails on any lane that DIFFERS from its reference; a development round's smokes count it as record owed
export MOJOLEARN_VERIFY_STRICT=1
[ $# -eq 2 ] || { echo "usage: $0 WHEEL_DIR OUT" >&2; exit 2; }
WHEEL_DIR=$(cd "$1" && pwd) || exit 2
mkdir -p "$2" && OUT=$(cd "$2" && pwd) || exit 2
HERE=$(cd "$(dirname "$0")" && pwd)
SOURCE_ROOT=${SOURCE_ROOT:-$(cd "$HERE/../.." && pwd)}
PY=${PYTHON:-python3}
VENV=${VENV:-$(mktemp -d)/venv}
SIDE=${SMOKE_SIDE:-cpu}
case "$SIDE" in cpu|gpu) ;; *) echo "SMOKE_SIDE is cpu or gpu, not $SIDE" >&2; exit 2 ;; esac
if [ "$SIDE" = gpu ] && [ "${SMOKE_NUMERIC_MODE:-identical}" = fast ]; then
  # THE FAST SMOKE (lane fast-tier-fix-1): the `fast` cases in place of the identical-mode core-verify step, which the
  # identical smoke runs; the tests step runs the files that ask the fast tier (wheel_verify_smoke.py FAST SMOKE)
  STEPS=${STEPS:-install,imports,units-load,fast,check-model,test-deps,tests}
  GPU_FLAG=--gpu
elif [ "$SIDE" = gpu ]; then
  STEPS=${STEPS:-install,imports,core-verify,verify,units-load,check-model,tables-tampered,test-deps,tests,adapters}
  GPU_FLAG=--gpu
else
  STEPS=${STEPS:-install,imports,core-verify,verify,units-load,check-model,tables-tampered,test-deps,tests,adapters}
  GPU_FLAG=
fi
#: the pandas and torch boundary tests and the torch adapter tests of python_capi/tests (the old package's
#: bindings/mojolearn/tests counted 20 files importorskip pandas, 14 torch, 2 onnx); torch is the CPU build of the
#: pin packaging/adapters/pins.json names (2.13)
SMOKE_EXTRAS=${SMOKE_EXTRAS:-"torch==2.13.0+cpu onnx==1.18.0 onnxscript==0.5.6 pandas==2.2.3"}
TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
EXTRAS_DIR="$(dirname "$VENV")/extras-wheels"
HELPER="$PY $HERE/wheel_verify_smoke.py"
: > "$OUT/SUMMARY.txt"

wheels=("$WHEEL_DIR"/mojolearn_core-*.whl)
[ -e "${wheels[0]}" ] || wheels=("$WHEEL_DIR"/mojolearn-*.whl)
plugins=()
APPLE_WHEEL=0; case "${wheels[0]}" in *macosx*) APPLE_WHEEL=1 ;; esac
if [ "$SIDE" = gpu ]; then
  for w in "$WHEEL_DIR"/mojolearn_nvidia-*.whl "$WHEEL_DIR"/mojolearn_amd-*.whl; do [ -e "$w" ] && plugins+=("$w"); done
fi
{
  echo "# wheel verify smoke: does verify run and do the Python boundaries work (compares and records nothing)"
  echo "# started $(date -u +%FT%TZ) host=$(uname -srm) cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu) python=$($PY --version 2>&1)"
  echo "# source_root=$SOURCE_ROOT source_commit=${SOURCE_COMMIT:-unset} side=$SIDE"
  for w in "${wheels[@]}" ${plugins[@]+"${plugins[@]}"}; do [ -e "$w" ] && echo "# wheel $(basename "$w") sha256=$(sha256sum "$w" 2>/dev/null | cut -c1-64 || shasum -a 256 "$w" | cut -c1-64)"; done
  # shellcheck disable=SC2086
  $HELPER plan $GPU_FLAG
} >> "$OUT/SUMMARY.txt"
# The tests step runs SOURCE_ROOT's pytest files against the wheel, so the tree must be the wheel's commit
# (lane gs-fix: the L40S smoke of 3cd641b37e ran a tree holding five test files and changed tests of the fixed15
# lanes, which failed against that wheel as product reds). A git tree whose HEAD or tests differ is refused.
# A box tree synced by tools/dev_pod.sh has its git HEAD at the merge base with main and the synced commit in
# .git/devpod_synced (tools/ops/tree_commit.sh): its commit is the record's, and its tests are exactly that commit's
# when the record says no tracked file was modified (nvc1-0002, 2026-11-29: the HEAD check refused a clean full sync).
src_record=$(git -C "$SOURCE_ROOT" rev-parse --absolute-git-dir 2>/dev/null)/devpod_synced
if [ -n "${SOURCE_COMMIT:-}" ] && [ -f "$src_record" ]; then
  . "$(dirname "${BASH_SOURCE[0]}")/tree_commit.sh"
  src_head=$(tree_commit "$SOURCE_ROOT")
  case "$src_head" in
    "$SOURCE_COMMIT"*) ;;
    *) echo "source rc=1 SOURCE_ROOT $SOURCE_ROOT holds $src_head (sync record), not the wheel's commit $SOURCE_COMMIT" >> "$OUT/SUMMARY.txt"; exit 1 ;;
  esac
  if ! src_state=$(sync_state_ok "$SOURCE_ROOT" 2>&1); then
    echo "source rc=1 SOURCE_ROOT $SOURCE_ROOT sync state refused: $(echo "$src_state" | tr '\n' ' ')" >> "$OUT/SUMMARY.txt"
    exit 1
  fi
elif [ -n "${SOURCE_COMMIT:-}" ] && git -C "$SOURCE_ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  src_head=$(git -C "$SOURCE_ROOT" rev-parse HEAD 2>/dev/null)
  case "$src_head" in
    "$SOURCE_COMMIT"*) ;;
    *) echo "source rc=1 SOURCE_ROOT $SOURCE_ROOT is at $src_head, not the wheel's commit $SOURCE_COMMIT" >> "$OUT/SUMMARY.txt"; exit 1 ;;
  esac
  src_dirty=$(git -C "$SOURCE_ROOT" status --porcelain -- python_capi/tests tools/oracle tools/identity_lanes 2>/dev/null | head -n 5)
  if [ -n "$src_dirty" ]; then
    echo "source rc=1 SOURCE_ROOT $SOURCE_ROOT has test files that differ from $SOURCE_COMMIT: $(echo "$src_dirty" | tr '\n' ' ')" >> "$OUT/SUMMARY.txt"
    exit 1
  fi
fi
if [ ! -e "${wheels[0]}" ] || [ "${#wheels[@]}" -ne 1 ]; then
  echo "install rc=1 expected exactly one mojolearn_core-*.whl (or one mojolearn-*.whl) in $WHEEL_DIR, found ${#wheels[@]}" >> "$OUT/SUMMARY.txt"
elif [ "$SIDE" = gpu ] && [ "$APPLE_WHEEL" = 0 ] && [ "${#plugins[@]}" -ne 1 ]; then
  echo "install rc=1 GPU mode expects exactly one GPU plugin wheel (mojolearn_nvidia-*.whl or mojolearn_amd-*.whl) in $WHEEL_DIR, found ${#plugins[@]}" >> "$OUT/SUMMARY.txt"
fi
WHEEL=${wheels[0]}
INSTALL_SET="'$WHEEL'"
GPU_CHECK=true
if [ "$SIDE" = gpu ]; then
  # THE APPLE WHEEL (2026-11-30) is one file with its Metal kernels inside: no plugin wheel; vendor() must be metal
  if [ "$APPLE_WHEEL" = 1 ]; then :; elif [ "${#plugins[@]}" -eq 1 ]; then INSTALL_SET="'$WHEEL' '${plugins[0]}'"; else WHEEL=/nonexistent; fi
  # the GPU plugin must have loaded: a GPU smoke on a CPU-only answer would run every lane's CPU side only
  GPU_CHECK="'$VENV/bin/python' -I -c \"import mojolearn as ml; v = ml.vendor(); print('vendor', v); raise SystemExit(0 if v in ('cuda', 'hip', 'metal') else 3)\""
fi
VPY="$VENV/bin/python"

want() { case ",$STEPS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
mem() { [ -n "${MEMORY_FROM:-}" ] && [ -f "$MEMORY_FROM/$1/results.tsv" ] && echo "--memory-from $MEMORY_FROM/$1/results.tsv"; }

extras_pid=""
if want test-deps && [ -n "$SMOKE_EXTRAS" ]; then
  # network-bound and one process: it overlaps the core steps, which keep every core busy
  # shellcheck disable=SC2086
  $HELPER step --out "$OUT" --name extras-download -- "$PY" -m pip download --disable-pip-version-check --no-input \
    -q --dest "$EXTRAS_DIR" --extra-index-url "$TORCH_CPU_INDEX" $SMOKE_EXTRAS > /dev/null &
  extras_pid=$!
fi
# THE ADAPTERS STEP's venvs, one per extra (`pip install '<core wheel>[<extra>]' [<plugin>]`, exactly as a user):
# network-bound, all extras at once, started now so the downloads overlap the core steps as extras-download does
ADAPTER_VENVS="$(dirname "$VENV")/adapter-venvs"
ADAPTER_ARGS=(--python "$PY" --out "$OUT" --core-wheel "$WHEEL" --venv-root "$ADAPTER_VENVS")
[ "$SIDE" = gpu ] && [ "${#plugins[@]}" -eq 1 ] && ADAPTER_ARGS+=(--plugin-wheel "${plugins[0]}")
adapters_pid=""
if want adapters && [ -e "$WHEEL" ]; then
  # shellcheck disable=SC2086
  $HELPER adapters-install "${ADAPTER_ARGS[@]}" $GPU_FLAG > "$OUT/adapters-install.log" 2>&1 &
  adapters_pid=$!
fi
if want install && [ -e "$WHEEL" ]; then
  $HELPER step --out "$OUT" --name install -- bash -c \
    "'$PY' -m venv --clear '$VENV' && '$VPY' -m pip install --disable-pip-version-check --no-input -q --no-cache-dir $INSTALL_SET numpy && '$VPY' -m pip list --disable-pip-version-check --format=freeze && $GPU_CHECK"
fi
# shellcheck disable=SC2046,SC2086
want imports && $HELPER imports --python "$VPY" --out "$OUT" $GPU_FLAG $(mem imports)
# THE VERIFY STEP IS THE CORE VERIFY (lane verify-in-core, 2026-12-08; AGENTS.md "The old Python-only code is not
# used"): the steps `selftest` (the old package's `verify --tamper-test`) and `lanes` (the old harness's lanes,
# mojolearn._identity_break) are gone (last at d644b934fd). `core-verify` runs tools/ops/core_verify_column.sh on the
# installed wheel's C library (below; a missing library is a failed step, never a skipped one), CORE_TARGET (host on
# the CPU side, the GPU column's target on the GPU side: metal, sm_80, sm_89, gfx942). Lanes with no reference yet are
# allowed (between releases references are recorded only at the release); a lane that DIFFERS or a failed tamper fails
# the step (a lane over the budget is counted and printed, never a failure: core_verify_column.sh). The budget is the
# one copy (core/verify_documents.mojo VERIFY_TEST_BUDGET_NS, 10 s a test; audit w644a: was SLOW_MS's default 2000 here,
# a second copy); SLOW_MS, when set, overrides it for this run only.
# Identical libraries only: the fast smoke has no core-verify step.
# THE INSTALLED SPLIT WHEEL (lane reuse-probe, 2026-12-11; AGENTS.md "The verify command is protected": verify must load
# and run from the installed wheel). The column's library directory is the INSTALLED package's mojolearn/lib/ (the core
# wheel and, on the GPU side, the plugin wheel install into it): the front, its family units beside it (the split
# library: the front opens each unit from its own directory at first use), the Mojo runtime and libMojolearnMath as the
# wheel shipped them, with no runtime directory from the environment. Every unit with lanes is opened and run there.
# (Was CORE_LIB_DIR, the build's directory or an archive of it: the bytes, but not the installed layout; no longer read.)
installed_lib=""
[ -x "$VPY" ] && installed_lib=$("$VPY" -I -c 'import importlib.util, os; s = importlib.util.find_spec("mojolearn"); print(os.path.join(os.path.dirname(s.origin), "lib") if s and s.origin else "")' 2>/dev/null)
# THE PACKED SETS (audit w521a, 2026-12-20; tools/ops/packed_sets.py): every GPU library now travels in its vendor's
# archive and is a file of the installed lib/ only once it is unpacked. The two steps below read that directory itself
# (the column script wants lib<name> there; the units' load opens every front and unit it finds there), so each first
# unpacks what it reads through the ONE mechanism a user has, `mojolearn unpack` of the installed package (into its own
# lib/: the smoke's venv is writable), every unpacked file re-read against its sha256. Before this, core-verify of a GPU
# column found its library only when an earlier step had happened to load that very library, and units-load opened
# only the units of the sets something had unpacked. A CPU-only install has nothing packed: the command says so.
unpack_installed() {  # [--library NAME]...: 0 when the packed libraries asked for (default: all) are files of lib/
  env -u MOJOLEARN_LIB_DIR -u MOJOLEARN_LIB_NAME -u MOJOLEARN_RUNTIME_LIB_DIR -u MOJOLEARN_UNPACK_DIR -u PYTHONPATH \
    "$VPY" -I -m mojolearn_diagnostics unpack --check "$@" >> "$OUT/unpack.log" 2>&1
}
if want core-verify; then
  CORE_TARGET=${CORE_TARGET:-host}
  if [ "$SIDE" = gpu ] && [ "$CORE_TARGET" = host ]; then
    echo "core-verify rc=1 the GPU side needs CORE_TARGET (metal, sm_80, sm_89 or gfx942)" >> "$OUT/SUMMARY.txt"
  elif [ -z "$installed_lib" ] || [ ! -d "$installed_lib" ]; then
    echo "core-verify rc=1 no installed mojolearn/lib in $VENV (the install step did not leave the wheel's library)" >> "$OUT/SUMMARY.txt"
  elif [ "$CORE_TARGET" != host ] && ! unpack_installed --library "mojolearn_core_${CORE_TARGET}_identical"; then
    echo "core-verify rc=1 the installed package's $CORE_TARGET identical library did not unpack (mojolearn unpack --library mojolearn_core_${CORE_TARGET}_identical; log=unpack.log)" >> "$OUT/SUMMARY.txt"
  else
    { echo "core-verify library: $installed_lib (installed)"; ls -1 "$installed_lib" | grep -c '^libmojolearn_unit_' \
        | sed 's/^/core-verify units installed: /'; } >> "$OUT/core-verify-library.txt"
    # PYTHON is the smoke venv's interpreter (lane w483): the column's catalog step (tools/ops/core_verify_catalog.py)
    # builds the catalog's check input with numpy's default_rng, and the venv is where the install step put numpy;
    # the runner's python3 has none, so the catalog answered "No module named 'numpy'" and catalog_rc=1 while verify
    # was VERIFIED. (The core refuses to generate the input itself: autograd/hf_catalog_verify.mojo:214.)
    $HELPER step --out "$OUT" --name core-verify --timeout 1800 -- env -u MOJOLEARN_RUNTIME_LIB_DIR PYTHON="$VPY" \
      bash "$SOURCE_ROOT/tools/ops/core_verify_column.sh" --target "$CORE_TARGET" --mode identical \
      --lib-dir "$installed_lib" --installed ${SLOW_MS:+--slow "$SLOW_MS"} --allow-owed "$OUT/core-verify"
  fi
fi
# THE PUBLIC VERIFY COMMAND, ONCE (lane w520-c1, 2026-12-20: C1 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md;
# AGENTS.md "The verify command is protected"). The core-verify step above IS the public command: every unit is
# `python -I -m mojolearn verify --units <unit>` of the INSTALLED package, in the venv's interpreter, with no
# MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME / MOJOLEARN_RUNTIME_LIB_DIR / PYTHONPATH (core_verify_column.sh --installed),
# side by side over the cores, and its tamper test is the installed `verify --tamper-test`. Until this lane this step ran
# every lane and the tamper test a second time, as one process, over the same library. What it keeps is the lane-list
# comparison: `python -m mojolearn verify --report --json` of the installed package (it runs nothing: the lanes the
# installed library's table holds, backed and owed) must name exactly the lanes of the core-verify step's merged
# document, so the per-unit run covered every lane the user's whole command would run, and ran no lane the library lacks.
if want verify; then
  $HELPER step --out "$OUT" --name verify --timeout 600 -- env -u MOJOLEARN_LIB_DIR -u MOJOLEARN_LIB_NAME \
    -u MOJOLEARN_RUNTIME_LIB_DIR -u PYTHONPATH VPY="$VPY" DIR="$OUT/verify" \
    COLUMN_DOC="$OUT/core-verify/core-verify.json" bash -c '
    mkdir -p "$DIR/cwd" && cd "$DIR/cwd" || exit 1
    "$VPY" -I -m mojolearn verify --report --json > "$DIR/report.json" 2> "$DIR/report.log"
    rrc=$?
    [ "$rrc" -eq 0 ] || { echo "python -m mojolearn verify --report --json: rc=$rrc"; tail -n 3 "$DIR/report.log"; exit 1; }
    lanes() { grep -oE "\"lane\"[[:space:]]*:[[:space:]]*\"[^\"]*\"" "$1" | sed -E "s/^.*\"([^\"]*)\"$/\1/" | sort -u; }
    lanes "$DIR/report.json" > "$DIR/lanes.public"
    [ -s "$DIR/lanes.public" ] || { echo "verify --report names no lane"; exit 1; }
    [ -s "$COLUMN_DOC" ] || { echo "the core-verify step wrote no document ($COLUMN_DOC): nothing to compare"; exit 1; }
    lanes "$COLUMN_DOC" > "$DIR/lanes.column"
    comm -23 "$DIR/lanes.public" "$DIR/lanes.column" > "$DIR/lanes.missing"
    comm -13 "$DIR/lanes.public" "$DIR/lanes.column" > "$DIR/lanes.extra"
    if [ -s "$DIR/lanes.missing" ] || [ -s "$DIR/lanes.extra" ]; then
      echo "the per-unit run left out $(wc -l < "$DIR/lanes.missing") lanes of the installed library (lanes.missing) and ran $(wc -l < "$DIR/lanes.extra") it lacks (lanes.extra)"
      exit 1
    fi
    echo "python -m mojolearn verify: the per-unit run covered all $(wc -l < "$DIR/lanes.public") lanes of the installed library"'
fi
# EVERY UNIT OF THE INSTALLED SPLIT WHEEL OPENS (audit reuse-probe, 2026-12-11): the front opens a unit only at its
# first use and the verify steps open only the units that carry lanes, so a unit with no lanes that is missing or does
# not load would pass every other step. tools/ops/wheel_units_load.py: every unit units.json names is installed beside
# every installed front, and every installed unit opens (front first, then the unit RTLD_NOW | RTLD_LOCAL, its entry
# resolved), one process per unit, as many at once as the cores.
if want units-load; then
  if [ -z "$installed_lib" ] || [ ! -d "$installed_lib" ]; then
    echo "units-load rc=1 no installed mojolearn/lib in $VENV (the install step did not leave the wheel's library)" >> "$OUT/SUMMARY.txt"
  elif ! unpack_installed; then
    # (THE PACKED SETS, above: every set unpacked first, so every front and unit the wheels carry is opened)
    echo "units-load rc=1 the installed package's packed libraries did not unpack (mojolearn unpack --check; log=unpack.log)" >> "$OUT/SUMMARY.txt"
  else
    $HELPER step --out "$OUT" --name units-load -- env -u MOJOLEARN_LIB_DIR -u MOJOLEARN_LIB_NAME \
      -u MOJOLEARN_RUNTIME_LIB_DIR -u PYTHONPATH "$VPY" -I "$HERE/wheel_units_load.py" "$installed_lib"
  fi
fi
# THE CHECK-MODEL STEP (audit deleted-api-audit P1): `verify --check MODEL --sha256 HEX` (the core's
# verification.check_model) from the installed wheel can fail and can pass: a file given another file's digest is reported
# TAMPERED with exit 1, the same file given its own digest passes the integrity step and stops only at the missing
# --inputs. Any file is a model file's stand-in for the integrity step: the wheel itself, hashed by the shell.
if want check-model && [ -e "$WHEEL" ]; then
  $HELPER step --out "$OUT" --name check-model -- env VPY="$VPY" WHEEL="$WHEEL" DIR="$OUT" bash -c '
    sum=$( (sha256sum "$WHEEL" 2>/dev/null || shasum -a 256 "$WHEEL") | cut -d" " -f1 )
    zeros=0000000000000000000000000000000000000000000000000000000000000000
    "$VPY" -m mojolearn verify --check "$WHEEL" --sha256 "$zeros" > "$DIR/check-model-tampered.log" 2>&1
    rc=$?
    [ "$rc" -eq 1 ] && grep -q TAMPERED "$DIR/check-model-tampered.log" || { echo "tampered: rc=$rc"; exit 1; }
    "$VPY" -m mojolearn verify --check "$WHEEL" --sha256 "$sum" > "$DIR/check-model-intact.log" 2>&1
    grep -q "needs --inputs" "$DIR/check-model-intact.log" && ! grep -q TAMPERED "$DIR/check-model-intact.log" \
      || { echo "intact: the integrity step did not pass"; exit 1; }'
fi
# THE TABLES-TAMPERED STEP (audit w591a, 2026-12-21): the verify's tables are data files beside the installed models
# (core/verify_data.mojo), so the installed verify must refuse altered ones in words. A copy of the installed models
# directory with one byte of one table's body flipped (its header's checksum left) is named by MOJOLEARN_MODELS_DIR
# (the one finder's override, core/verify_scratch.mojo verify_models_path): `mojolearn env` must exit non-zero and say
# "was altered or cut short", naming the table; the same copy with that table removed must say "could not be read".
# The untampered tables are what every other verify step reads.
if want tables-tampered && { [ -z "$installed_lib" ] || [ ! -d "$installed_lib/../models" ]; }; then
  echo "tables-tampered rc=1 no installed mojolearn/models beside $installed_lib (the verify's tables ship there)" >> "$OUT/SUMMARY.txt"
elif want tables-tampered; then
  $HELPER step --out "$OUT" --name tables-tampered -- env VPY="$VPY" MODELS="$installed_lib/../models" DIR="$OUT" bash -c '
    copy="$DIR/tampered-models"; rm -rf "$copy"; mkdir -p "$copy"
    cp "$MODELS"/verify_index.rows "$MODELS"/verify_table_*.rows "$copy"/ || { echo "no verify tables installed"; exit 1; }
    table=$(ls "$copy"/verify_table_*.rows | head -n 1); name=$(basename "$table")
    size=$(wc -c < "$table"); at=$((size - 2))
    byte=$(dd if="$table" bs=1 skip="$at" count=1 2>/dev/null)
    flip=x; [ "$byte" = x ] && flip=y
    printf "%s" "$flip" | dd of="$table" bs=1 seek="$at" count=1 conv=notrunc 2>/dev/null
    MOJOLEARN_MODELS_DIR="$copy" "$VPY" -m mojolearn env > "$DIR/tables-tampered.log" 2>&1
    rc=$?
    [ "$rc" -ne 0 ] && grep -q "was altered or cut short" "$DIR/tables-tampered.log" && grep -q "$name" "$DIR/tables-tampered.log" \
      || { echo "altered table $name: rc=$rc, not refused in words"; exit 1; }
    rm -f "$table"
    MOJOLEARN_MODELS_DIR="$copy" "$VPY" -m mojolearn env > "$DIR/tables-missing.log" 2>&1
    rc=$?
    [ "$rc" -ne 0 ] && grep -q "could not be read" "$DIR/tables-missing.log" && grep -q "$name" "$DIR/tables-missing.log" \
      || { echo "missing table $name: rc=$rc, not refused in words"; exit 1; }'
fi
# shellcheck disable=SC2046,SC2086
want fast && $HELPER fast --python "$VPY" --out "$OUT" $GPU_FLAG $(mem fast)
[ -n "$extras_pid" ] && wait "$extras_pid"
# shellcheck disable=SC2086
want test-deps && $HELPER step --out "$OUT" --name test-deps -- "$VPY" -m pip install --disable-pip-version-check \
  --no-input -q --no-cache-dir --find-links "$EXTRAS_DIR" --extra-index-url "$TORCH_CPU_INDEX" \
  pytest==8.3.5 scipy scikit-learn $SMOKE_EXTRAS
# shellcheck disable=SC2046,SC2086
want tests && $HELPER tests --python "$VPY" --out "$OUT" --tests-root "$SOURCE_ROOT/python_capi/tests" $GPU_FLAG $(mem tests)
[ -n "$adapters_pid" ] && wait "$adapters_pid"
# shellcheck disable=SC2086
# the adapters' own test files are python_capi/tests/framework/ (ADAPTER_EXTRAS names them under the tests root, which
# stays python_capi/tests: the installed-runtime check refuses a runtime under its parent, python_capi/), run with
# `python -I` against the extra's venv's INSTALLED package; the tests step above reads the root's own files only
want adapters && [ -e "$WHEEL" ] && $HELPER adapters "${ADAPTER_ARGS[@]}" \
  --tests-root "$SOURCE_ROOT/python_capi/tests" ${MEMORY_FROM:+--memory-dir "$MEMORY_FROM"} $GPU_FLAG

# the verdict: every step named in STEPS must have a line, and every line rc=0
failed=""
IFS=, read -ra named <<< "$STEPS"
for s in "${named[@]}"; do
  line=$(grep -m1 -E "^$s rc=" "$OUT/SUMMARY.txt")
  [ -n "$line" ] || { echo "$s rc=1 did not run (an earlier step left nothing to run it with)" >> "$OUT/SUMMARY.txt"; failed="$failed $s"; continue; }
  case "$line" in "$s rc=0 "*) ;; *) failed="$failed $s" ;; esac
done
if [ -z "$failed" ]; then
  echo "overall rc=0 every step passed" >> "$OUT/SUMMARY.txt"; exit 0
fi
echo "overall rc=1 failed:$failed" >> "$OUT/SUMMARY.txt"
exit 1
