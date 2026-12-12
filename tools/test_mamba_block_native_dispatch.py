"""Native ownership/closure source contracts; not runtime qualification.

The checks of the old package's neural doors went with those doors; the native dispatch stays checked here.
"""
from pathlib import Path
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build

ROOT = Path(__file__).resolve().parents[1]
NATIVE = (ROOT / 'src/mamba/native_block_dispatch.mojo').read_text()


def test_native_dependencies_resolve():
    _, failures = missing_sources(('mamba.native_block_dispatch',))
    assert not failures, failures
    assert 'PythonObject' not in NATIVE


def test_existing_numerical_owners_and_recoverable_failure_are_retained():
    for owner in ('_mamba1_backward_run', '_mamba2_backward_run', '_mamba3_backward_run',
                  'mamba_block_call_abi(3, expanded', '_m3_prefill_run', '_m3_prefill_backward_run'):
        assert owner in NATIVE
    assert 'if String(problem).startswith(_M3_BWD_NONFINITE_DY):' in NATIVE
    assert 'owner[].usable = False' in NATIVE
    assert 'owner[].release()' in NATIVE
    assert 'IDN_MAMBA3_REPORTS_ON_REQUEST' in NATIVE


def test_session_ownership_is_a_registry_handle():
    # Lane mamba3-prefill-handle (2026-11-12): the prefill session lives in the
    # image's state registry; callers hold the handle owner and its word.
    assert 'PREFILL_SESSIONS.insert(Mamba3PrefillSession())' in NATIVE
    assert 'PREFILL_SESSIONS.acquire(mamba3_prefill_session_of(words[0]))' in NATIVE


def test_owned_snapshot_mechanism_is_gone():
    # NN40 owned weights deleted with their leftovers (lane owned-weights-deletion,
    # 2026-11-25): no owned op, capability bit or restore path remains.
    for name in ('_m3_export_weights_run', '_mamba3_run_owned', '_m3_install_weights_run', 'owned_weights',
                 'weight_generation'):
        assert name not in NATIVE, name
    table = (ROOT/'src/transformer/neural_entry_table.mojo').read_text()  # out of core/ since ec9c184508
    for name in ('comptime NEURAL_MAMBA3_OWNED_', 'comptime MAMBA3_CAP_OWNED_WEIGHTS'):
        assert name not in table, name
    host = (ROOT/'src/mamba/host/native_block_dispatch.mojo').read_text()
    assert 'StateRegistry' not in host


def test_resident_decode_families_use_existing_native_owners():
    _, failures = missing_sources(('mamba.native_decode_dispatch',))
    assert not failures, failures
    native=(ROOT/'src/mamba/native_decode_dispatch.mojo').read_text()
    for family in (1,2,3):
        assert f'Mamba{family}DecodeSession' in native
        for stage in ('open','step','export'):
            assert f'_m{family}_session_{stage}_run(owner[]' in native
    assert '_m1_session_load_run(owner[]' in native
    assert '_m2_session_load_run(owner[]' in native
    assert '_m3_session_copy_in(owner[]' in native
    assert 'owner[].usable = False' in native
    assert 'owner[].release()' in native
