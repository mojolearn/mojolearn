"""Test-only capture support. Product arithmetic remains in compiled Mojo.

Fixtures may use NumPy for input construction and independent quality oracles;
none of these functions is imported by mojolearn's public runtime.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
CALLERS = Path(__file__).resolve().parent / 'callers'
# An arm is ONE core library (tools/capi_ab_arm.py): the Metal column in the fast mode, loaded by the shipped
# adapter through MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME. The old per-family bindings, their
# `<family>_numeric_mode()` / `<family>_vendor()` probes and their reach counters are gone with the old package.
LIBRARY_TARGET, LIBRARY_MODE = 'metal', 'fast'
# The Mojo sources live under src/ (the import root); a card names a native check either repository-relative
# (experiments/...) or import-root-relative (arima/checks/...). This gives the repository-relative path.
SRC_DIRNAME = 'src'


def source_path(source, root=ROOT):
    """A card's native-check source as a path relative to the repository `root`."""
    return source if (Path(root) / source).exists() else f'{SRC_DIRNAME}/{source}'


def card(idea):
    """The F-card manifest from this directory's cards.json (its former file is the address)."""
    import apple_fast_cards
    return apple_fast_cards.document(f'experiments/performance_ideas/{idea}/manifest.json', ROOT)


def caller(idea, name='caller.py'):
    """An F card's caller script: callers/<idea>_<name> (formerly experiments/performance_ideas/<idea>/<name>)."""
    return CALLERS / f'{idea}_{name}'


def apple_fast(load_product=True):
    if not __debug__:raise RuntimeError('quality qualification requires Python assertions enabled')
    import capi_ab_arm
    if load_product and os.environ.get('MOJOLEARN_LIB_NAME') != capi_ab_arm.library_name(LIBRARY_TARGET, LIBRARY_MODE):
        raise RuntimeError('requires the arm\'s Apple fast library (MOJOLEARN_LIB_NAME, set by pair.py)')
    chip = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    correctness_only=os.environ.get('MOJOLEARN_EXPERIMENT_CORRECTNESS_ONLY')=='1'
    if 'Apple M3 Ultra' not in chip and not ('Apple M4' in chip and correctness_only):
        raise RuntimeError('requires retained M3 Ultra, or explicit untimed M4 correctness verification')
    if load_product:
        import mojolearn_capi as mojolearn
        binding_check()
        return mojolearn
    return None


def binding_check():
    """The arm's library as loaded (path, sha256, column), refusing any but the Metal column in the fast mode.
    The packet keeps its `binding` field: pair.py checks its sha256 against the arm's built library."""
    import capi_ab_arm
    return capi_ab_arm.loaded_library(vendor='metal', mode=LIBRARY_MODE)


def consumed(call):
    """Time actual public work through first read of every requested output."""
    import numpy as np
    correctness_only=os.environ.get("MOJOLEARN_EXPERIMENT_CORRECTNESS_ONLY")=="1"
    start = None if correctness_only else time.perf_counter_ns()
    result = call()
    values = result if isinstance(result, tuple) else (result,)
    for value in values:
        array = np.asarray(value)
        if not np.isfinite(array).all():
            raise AssertionError('nonfinite public output')
        array.tobytes()  # includes mandatory first read, never just launch timing
    return result, None if start is None else (time.perf_counter_ns() - start) / 1e6


def capture_main(exercise):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--variant', default='default')
    args = parser.parse_args()
    apple_fast()
    packet = exercise(args)
    correctness_only=os.environ.get('MOJOLEARN_EXPERIMENT_CORRECTNESS_ONLY')=='1'
    if correctness_only:
        # Fixtures may have private diagnostic timers. They cannot become a
        # timing/performance record in the user's local verification mode.
        def discard_times(value):
            if isinstance(value,dict):
                return {key:None if key.endswith('_ms') else discard_times(item) for key,item in value.items()}
            if isinstance(value,list):return [discard_times(item) for item in value]
            return value
        packet=discard_times(packet)
    packet.update(schema=1, arm=args.arm, variant=args.variant,
                  source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  mode=LIBRARY_MODE, vendor='apple', timing_contract='public caller through first read',
                  digest_equality_required=False, promotion_authorized=False,
                  correctness_only=correctness_only,performance='pending',
                  verification_host=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(packet, stream, indent=2, allow_nan=False)
    print('APPLE_FAST_CAPTURE status=PASS cases=' + str(len(packet['cases'])) + ' output=' + str(args.output))
