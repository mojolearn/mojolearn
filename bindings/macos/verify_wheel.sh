#!/bin/sh
# Install the built wheel into a CLEAN venv under every python3.N on this
# machine. Run native compatibility checks on 3.10-3.13 and the existing
# numerical suites once on the latest supported minor, 3.14.
#
# THE VENV MUST BE CLEAN AND MUST NOT BE THE BUILD ENVIRONMENT. On the build
# machine the extension's original @rpath still resolves to the pixi
# environment, so a wheel with NO staged dylibs imports perfectly here and
# fails on every other Mac. Testing in the environment that built it proves
# nothing. That is what this script exists to avoid.
#
# It also decides the `py3` interpreter tag in setup.py. That tag claims one
# artifact serves several CPython minors, which is true only because the
# extension links no libpython -- and "true in principle" is not the standard.
# Every interpreter this passes on is a version the tag may claim; the
# classifiers in pyproject.toml list exactly those and no others.
set -eu
# All interpreter/mode jobs remain serial; bound CPU math inside each job.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# --no-gpu: verify build, install and API on every interpreter, but do not
# attempt a fit. For environments with no usable GPU, which on this project
# means GitHub's virtualized runners. See bindings/macos/smoke.py.
SMOKE_ARGS=""
MODE="compatibility on 3.10-3.13; full suites on 3.14 (device fits)"
if [ "${1:-}" = "--no-gpu" ]; then
    SMOKE_ARGS="--no-gpu"
    MODE="--no-gpu (import and API only, DEVICE NOT TESTED)"
    shift
fi
[ "$#" -eq 0 ] || { echo "usage: $0 [--no-gpu]" >&2; exit 2; }

here=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
set -- "$here"/bindings/dist/mojolearn-*.whl
[ -f "$1" ] || { echo "no wheel in bindings/dist; run build_release_wheel.sh" >&2; exit 1; }
[ "$#" -eq 1 ] || { echo "multiple wheels in bindings/dist; qualification requires exactly one candidate" >&2; exit 1; }
WHEEL=$1
echo "wheel: $(basename "$WHEEL")"
echo "mode:  $MODE"

MODES="${MOJOLEARN_RELEASE_MODES:-fast identical}"
set -f
set -- $MODES
[ "$#" -gt 0 ] || { echo "no numeric modes requested" >&2; exit 2; }
for mode do
    case "$mode" in
        fast|identical) ;;
        *) echo "unsupported numeric mode: $mode" >&2; exit 2 ;;
    esac
done

fails=0
skips=0
passed=0
# Every interpreter at or above the declared floor. Ones that are not
# installed are reported as SKIP, and incomplete coverage fails this gate.
for py in python3.10 python3.11 python3.12 python3.13 python3.14; do
    command -v "$py" >/dev/null 2>&1 || { echo "SKIP $py (not installed)"; skips=$((skips+1)); continue; }
    tmp=$(mktemp -d)
    if ! "$py" -m venv "$tmp/venv" >/dev/null 2>&1; then
        echo "SKIP $py (venv creation failed)"; skips=$((skips+1)); rm -rf "$tmp"; continue
    fi
    # --no-cache-dir so a previously built wheel cannot be silently reused.
    if ! "$tmp/venv/bin/pip" install --quiet --no-cache-dir "$WHEEL" >/dev/null 2>&1; then
        echo "FAIL $py: pip install refused the wheel"; fails=$((fails+1)); rm -rf "$tmp"; continue
    fi
    # cd to /tmp so the repository's ./bindings/mojolearn cannot shadow the
    # installed package. Without this the test can pass on source that is not
    # in the wheel at all.
    # EVERY SHIPPED NUMERIC MODE, from the same installed wheel. This said
    # BOTH NUMERIC MODES while there were two; there are three as of
    # 2026-08-29 and the word is wrong rather than merely dated. Each upper
    # tier is selected by the env var at import (bindings/mojolearn/_backend.py)
    # and smoke.py asserts that the mode it reads BACK OUT OF THE BINARY is
    # the one that was asked for, so a wheel that silently shipped only the
    # fast set fails here rather than on a user's machine.
    okmode=1
    # Keep the advertised Python range covered without repeating numerical
    # suites on every interpreter. The latest supported minor owns those
    # suites; earlier minors check installed native compatibility only.
    runtime_args="$SMOKE_ARGS"
    if [ "$py" != python3.14 ]; then runtime_args="--no-gpu"; fi
    # Verify the installed runtime before adding reference-test dependencies.
    if (cd "$tmp" && unset PYTHONPATH PYTHONHOME &&
            "$tmp/venv/bin/python" "$here/tools/check_numpy_free_runtime.py" --installed $runtime_args); then :; else
        echo "FAIL $py: dependency-free installed runtime"; okmode=0
    fi
    if [ "$py" != python3.14 ]; then
        for mode in $MODES; do
            if out=$(cd "$tmp" && env -u PYTHONPATH -u PYTHONHOME MOJOLEARN_NUMERIC_MODE=$mode \
                    "$tmp/venv/bin/python" "$here/bindings/macos/compatibility_smoke.py" $SMOKE_ARGS 2>&1); then
                printf 'PASS %s [%s] compatibility  %s\n' "$py" "$mode" "$out"
            else
                printf 'FAIL %s [%s] compatibility\n%s\n' "$py" "$mode" "$out"; okmode=0
            fi
        done
        if [ "$okmode" -eq 1 ]; then passed=$((passed+1)); else fails=$((fails+1)); fi
        rm -rf "$tmp"
        continue
    fi
    # NumPy belongs to the test harness, not the wheel's runtime metadata.
    if ! "$tmp/venv/bin/pip" install --quiet 'numpy>=1.24'; then
        echo "FAIL $py: reference-test dependency installation"; okmode=0
    fi
    # Release profile by default, like build_release_wheel.sh (2026-09-22).
    if [ "${MOJOLEARN_PACKAGE_BYTE_LM:-1}" = 1 ]; then
        # FAST is an Apple release-profile binding; verify its installed route
        # separately so an IDENTICAL import cannot mask a missing FAST binary.
        case " $MODES " in *' fast '*)
            if (cd "$tmp" && env -u PYTHONPATH -u PYTHONHOME MOJOLEARN_NUMERIC_MODE=fast \
                    MOJOLEARN_BYTE_LM_PROFILE_PY="$here/bindings/byte_lm_profile.py" \
                    "$tmp/venv/bin/python" - <<'PYBYTEFAST'
import os, pathlib, sys
import mojolearn
from mojolearn import _merged
from mojolearn import _mojolearn_byte_lm as native
package = pathlib.Path(mojolearn.__file__).resolve().parent
assert package.is_relative_to(pathlib.Path(sys.prefix).resolve())
# Its own file (per-binding layout) or the merged file serving it.
_want = pathlib.Path(_merged.binding_path(str(package), '_mojolearn_byte_lm')).resolve()
assert pathlib.Path(native.__file__).resolve() == _want, (native.__file__, _want)
if os.environ.get('MOJOLEARN_MERGED_BINDINGS', '1') == '1':
    assert _merged.is_merged_file(str(_want)), f'{_want} is not a merged file; the wheel is not in the merged layout'
assert native.byte_lm_numeric_mode() == 0 and native.byte_lm_vendor() == 'metal'
# Base profile plus this binary's arithmetic tags (bindings/byte_lm_profile.py; an arm define adds one).
import importlib.util
_ps = importlib.util.spec_from_file_location('_byte_lm_profile', os.environ['MOJOLEARN_BYTE_LM_PROFILE_PY'])
_pm = importlib.util.module_from_spec(_ps); _ps.loader.exec_module(_pm)
_pm.check(native.byte_lm_profile())
print('Byte LM FAST native available; numerical training qualification separate')
PYBYTEFAST
            ); then :; else
                echo "FAIL $py: installed FAST byte LM native availability"; okmode=0
            fi ;;
        esac
        # Availability plus bounded generalized/resident native execution.
        if (cd "$tmp" && env -u PYTHONPATH -u PYTHONHOME MOJOLEARN_NUMERIC_MODE=identical \
                MOJOLEARN_BYTE_LM_PROFILE_PY="$here/bindings/byte_lm_profile.py" \
                "$tmp/venv/bin/python" - <<'PYBYTE'
import os, pathlib, sys
import mojolearn
from mojolearn import _merged
from mojolearn import _mojolearn_byte_lm as native
package = pathlib.Path(mojolearn.__file__).resolve().parent
assert package.is_relative_to(pathlib.Path(sys.prefix).resolve())
_merged_layout = os.environ.get('MOJOLEARN_MERGED_BINDINGS', '1') == '1'
# Its own file (per-binding layout) or the merged file serving it.
_want = pathlib.Path(_merged.binding_path(str(package / 'identical'), '_mojolearn_byte_lm')).resolve()
assert pathlib.Path(native.__file__).resolve() == _want, (native.__file__, _want)
if _merged_layout:
    assert _merged.is_merged_file(str(_want)), f'{_want} is not a merged file; the wheel is not in the merged layout'
assert native.byte_lm_numeric_mode() == 1 and native.byte_lm_vendor() == 'metal'
# Base profile plus this binary's arithmetic tags (bindings/byte_lm_profile.py; an arm define adds one).
import importlib.util
_ps = importlib.util.spec_from_file_location('_byte_lm_profile', os.environ['MOJOLEARN_BYTE_LM_PROFILE_PY'])
_pm = importlib.util.module_from_spec(_ps); _ps.loader.exec_module(_pm)
_pm.check(native.byte_lm_profile())
# THE CPU TRAINING BINDING, FROM THE INSTALLED WHEEL. It is reached through its
# own path helper rather than _backend.binding(), so nothing above would notice
# its absence, and a CPU trainer that raises at construction is
# exactly what shipping the export without the binary produces.
from mojolearn import _byte_lm_host
host_so = pathlib.Path(_merged.binding_path(str(package / 'host'), '_mojolearn_byte_lm_host')).resolve()
assert host_so.exists(), f'installed wheel has no CPU training binding at {host_so}'
assert pathlib.Path(_byte_lm_host.binary_path()).resolve() == host_so
host = _byte_lm_host._load()
assert host.byte_lm_host_numeric_mode() == 1
assert host.byte_lm_host_vendor() == 'cpu'
from mojolearn import LanguageModelTrainer, ByteLanguageModelConfig
_shape = ByteLanguageModelConfig()
LanguageModelTrainer([0.0] * _shape.n_total, data_schedule={'check': 'verify_wheel'}, lr=1e-3, device='cpu').close()
print('PASS installed CPU training binding')
# EVERY HOST BINDING THE MANIFEST SHIPS (the packaging lane, 2026-09-14),
# from the installed wheel, through the package's own host loader, which
# refuses a binding that does not read back vendor cpu, IDENTICAL and the
# CPU kernel-matrix column. The list is the manifest's, never a copy here.
from mojolearn import _backend, host_surface
_host_exports = {family['binding']: family['exports'] for family in host_surface.FAMILIES}
for _name in host_surface.wheel_bindings():
    _so = pathlib.Path(_merged.binding_path(str(package / 'host'), _name)).resolve()
    assert _so.exists(), f'installed wheel has no host binding at {_so}'
    assert not _merged_layout or _merged.is_merged_file(str(_so)), f'{_name} is not served by a merged host file'
    assert pathlib.Path(_backend.host_module_path(_name)).resolve() == _so
    _m = _backend.load_host_module(_name)
    _missing = [name for name in _host_exports[_name] if not callable(getattr(_m, name, None))]
    assert not _missing, f'{_name} missing callable host exports: {_missing}'
    _p = _name[len('_mojolearn_'):]
    assert getattr(_m, _p + '_vendor')() == 'cpu' and getattr(_m, _p + '_numeric_mode')() == 1
    assert str(getattr(_m, _p + '_column')()) == 'cpu', f'{_name} did not compile as the CPU column'
print(f'PASS installed host bindings: {len(host_surface.wheel_bindings())} ({", ".join(host_surface.wheel_families())})')
# THE IDENTITY PAYLOAD from the installed wheel: the comparator and the
# reference card directory `verify` reads, and the harness, the three
# columns and the commit witness `identity` reads. `identity --check` runs
# no fit; it resolves every file and exits 0 or says which is missing.
import os, subprocess
# env=dict(os.environ), never the inherited C environment: loading the Mojo
# runtime above setenv()s PYTHONEXECUTABLE, PYTHONPATH and MOJO_PYTHON_LIBRARY
# at the C level (os.environ does not see them), and a child that inherits
# PYTHONEXECUTABLE leaves this venv on Python 3.11 and later.
subprocess.run([sys.executable, '-m', 'mojolearn', 'identity', '--check'], check=True, env=dict(os.environ))
from mojolearn import _verify
_verify.load_differ()
assert pathlib.Path(_verify.reference_dir()).is_dir(), 'installed wheel has no reference_cards/'
print('PASS installed identity payload')
print('Byte LM IDENTICAL native available; numerical training qualification separate')
PYBYTE
        ); then :; else
            echo "FAIL $py: installed byte LM native availability"; okmode=0
        fi
        if (cd "$tmp" && env -u PYTHONPATH -u PYTHONHOME MOJOLEARN_NUMERIC_MODE=identical \
                "$tmp/venv/bin/python" "$here/bindings/language_model_smoke.py"); then :; else
            echo "FAIL $py: installed generalized/resident language model"; okmode=0
        fi
    fi
    # The same tier list the wheel was built with, so a deliberately two-tier
    # wheel is not failed for lacking a third. MOJOLEARN_RELEASE_MODES is what
    # build_release_wheel.sh reads; keep them set the same for one release.
    for mode in $MODES; do
        if out=$(cd "$tmp" && MOJOLEARN_NUMERIC_MODE=$mode "$tmp/venv/bin/python" "$here/bindings/macos/smoke.py" $SMOKE_ARGS 2>&1); then
            printf 'PASS %s [%s]  %s\n' "$py" "$mode" "$out"
        else
            printf 'FAIL %s [%s]\n%s\n' "$py" "$mode" "$out"; okmode=0
        fi
    done
    if [ "$okmode" -eq 1 ]; then
        passed=$((passed+1))
    else
        fails=$((fails+1))
    fi
    rm -rf "$tmp"
done

[ "$fails" -eq 0 ] && [ "$skips" -eq 0 ] && [ "$passed" -eq 5 ] || {
    echo "incomplete qualification: $passed interpreter(s) passed, $fails failed, $skips skipped"
    exit 1
}
echo "all 5 interpreters passed ($MODE)"
