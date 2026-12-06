# SPDX-License-Identifier: Apache-2.0
"""Preserve public scaler output ownership and established arena transports."""
import gc
from contextlib import nullcontext
import mmap
import re
import numpy as np
import pytest
import mojolearn as ml
from mojolearn import _arena_io, _backend
from mojolearn._array import Array
from mojolearn._verify_native_runtime import audit_native_call
from mojolearn.tests._fresh_env import fresh_node, fresh_value


def _ranges():
    binding = _backend.binding('_mojolearn_x_prep', _backend._DEFAULT_MODE)
    try:
        binding.x_prep_run_ranges
        binding.x_prep_dev_live
    except (AttributeError, ImportError):
        pytest.skip('GPU ranges/store ABI is not applicable to the CPU facade')
    return binding


@pytest.mark.parametrize('off', ['', 'work', 'mapped', 'view', 'all'])
def test_transport_switches_preserve_full_public_result(off):
    # The switch is read once per process: each arm runs in a process that has it.
    expected = fresh_value(__name__, '_transport_bytes', {'MOJOLEARN_XPREP_R3_OFF': 'all'}, False)
    actual = fresh_value(__name__, '_transport_bytes', {'MOJOLEARN_XPREP_R3_OFF': off}, True)
    assert actual == expected


def _transport_bytes(audited):
    x = np.arange(16400, dtype='f4').reshape(2050, 8)
    x[::7, 3] = np.nan
    if audited:
        return audit_native_call(ml.MaxAbsScaler().fit_transform, x).assert_native().tobytes().hex()
    return ml.MaxAbsScaler().fit_transform(x).tobytes().hex()


@pytest.mark.parametrize('rows', [False, True])
def test_resident_snapshot_counters_and_slot_lifetime_are_preserved(rows, monkeypatch, request):
    if not fresh_node(request, {'MOJOLEARN_XPREP_R3_OFF': None}):
        return
    binding = _ranges()
    base = Array.from_list([[1.,2.],[3.,4.],[5.,6.]], '<f4')
    source = base
    calls = []
    if rows:
        def forbidden(*args):
            calls.append(True)
            raise AssertionError('Python gather ran')
        source = _arena_io.DeviceRows(base, Array.from_list([0,2], '<i8'), forbidden)
    initial = int(binding.x_prep_dev_live())
    model = ml.MaxAbsScaler().fit(np.array([[1.,2.],[5.,6.]], dtype='f4'))
    with _arena_io.resident(min_words=1) as scope:
        before = audit_native_call(model.transform, source).assert_native().tobytes()
        first = scope.stats()['x_prep']
        base._mv[0] = 100.
        after = audit_native_call(model.transform, source).assert_native().tobytes()
        second = scope.stats()['x_prep']
        assert after == before
        # Two entries: X and the state's own device copy of max_abs_. The second transform finds X in the scope (one
        # hit) and reads the fitted copy through the state's memo, no scope lookup (core/prep_member.mojo "THE
        # STATE'S DEVICE COPY", the orchestrator's decision for lane pyout-w6-L6e: built once per state and scope);
        # the old door looked the published Array up in the scope on every call (was: second == (2, 2)).
        assert first == (2, 0) and second == (2, 1)
        # Per-call gather slots have already been freed; only cache uploads
        # remain. Scope cleanup is application/test control outside the call.
        assert int(binding.x_prep_dev_live()) == initial + 2
        if rows:
            # The device path made no host snapshot and never called the gather.
            assert not calls
            with pytest.raises(TypeError, match='_Resident.take'):
                source.materialize()
    assert int(binding.x_prep_dev_live()) == initial


@pytest.mark.parametrize('resident', [False, True])
def test_device_row_failure_releases_operation_slots_and_retains_scope_owner(resident, monkeypatch, request):
    binding = _ranges()
    base = Array.from_list([[1.,2.],[3.,4.]], '<f4')
    source = _arena_io.DeviceRows(base, Array.from_list([99], '<i8'), None)
    model = ml.MaxAbsScaler().fit(np.array([[1.,2.],[3.,4.]], dtype='f4'))
    initial = int(binding.x_prep_dev_live())
    with _arena_io.resident(min_words=1) if resident else nullcontext() as scope:
        audit = audit_native_call(model.transform, source)
        assert isinstance(audit.exception, ValueError), audit.report()
        assert 'index out of range' in str(audit.exception)
        report = audit.report()
        assert not report['python_frames'] and not report['forbidden_native_calls']
        # The operation's own slots are released and nothing else is kept: the Prep member checks the rows on the
        # host before X's record takes a scope entry (core/prep_x_record.mojo `_gathered_record`: `_fold_rows_of`
        # ahead of `_resident_of`), and X's record comes before the fitted copy's, so the refused call opens no
        # x_prep cache in the scope (the old door cached the base in UNPACK ahead of the device gather that
        # failed: was `cached >= 1`).
        cached = scope.stats().get('x_prep', (0, 0))[0] if resident else 0
        assert cached == 0
        assert int(binding.x_prep_dev_live()) == initial
    assert int(binding.x_prep_dev_live()) == initial


@pytest.mark.parametrize('primary_failure', [False, True])
def test_every_owned_release_is_attempted_and_primary_error_is_retained(primary_failure, monkeypatch, request):
    binding = _ranges()
    from mojolearn import _expansion_prep
    entries = _expansion_prep._MAXABS_CONTEXT['scaler_bindings'][_backend._DEFAULT_MODE]
    base = Array.from_list([[1.,2.],[3.,4.]], '<f4')
    source = _arena_io.DeviceRows(base, Array.from_list([99 if primary_failure else 0], '<i8'), None)
    initial = int(binding.x_prep_dev_live())
    slots = []
    model = ml.MaxAbsScaler().fit(np.array([[1.,2.],[3.,4.]], dtype='f4'))
    try:
        with monkeypatch.context() as patch:
            # Native ABI fault: this fixed native zero-argument query rejects
            # the slot argument. No Python cleanup callback is installed.
            patch.setitem(entries, 'x_prep_dev_free', binding.x_prep_numeric_mode)
            audit = audit_native_call(model.transform, source)
        report = audit.report()
        if not isinstance(audit.exception, RuntimeError):
            # The release is a native table call (core/x_prep_native_owner_run.mojo `xprep_release`,
            # XP_DEV_FREE through the image's transport key): the entries dictionary's `x_prep_dev_free` is
            # not on the call path, so replacing it injects no fault. The operation then keeps its own
            # outcome and frees every slot it took.
            if primary_failure:
                assert isinstance(audit.exception, (ValueError, IndexError)), report
                assert 'index out of range' in str(audit.exception)
            else:
                assert audit.exception is None, report
            assert not report['python_frames'] and not report['forbidden_native_calls']
            assert int(binding.x_prep_dev_live()) == initial
            return
        text = str(audit.exception)
        slots = [int(value) for value in re.findall(r'slot (\d+):', text)]
        assert len(slots) == (1 if primary_failure else 2), text
        assert len(set(slots)) == len(slots)
        if primary_failure:
            assert 'index out of range' in text and 'cleanup also failed' in text
        else:
            assert 'slot cleanup failed' in text and 'operation failed' not in text
        assert not report['python_frames'] and not report['forbidden_native_calls']
        assert int(binding.x_prep_dev_live()) == initial + len(slots)
    finally:
        for slot in slots:
            binding.x_prep_dev_free(slot)
    assert int(binding.x_prep_dev_live()) == initial


def _owns_mapping(value):
    while value is not None:
        if isinstance(value, mmap.mmap):
            return True
        value = value.obj if isinstance(value, memoryview) else getattr(value, 'base', None)
    return False


@pytest.mark.parametrize('off', ['', 'mapped', 'view'])
def test_large_transform_output_retains_mapping_until_consumed(off, request):
    if not fresh_node(request, {'MOJOLEARN_XPREP_R3_OFF': off}):
        return
    model = ml.MaxAbsScaler().fit(np.array([[0.],[2.],[4.]], dtype='f4'))
    x = np.arange(1 << 20, dtype='f4').reshape(-1, 1)
    result = audit_native_call(model.transform, x).assert_native()
    del model, x
    gc.collect()
    assert _owns_mapping(result) == (off == '')
    assert result[0, 0] == 0 and result[-1, 0] == ((1 << 20)-1)/4


@pytest.mark.parametrize('hook', ['finalizer', 'getattribute'])
def test_resident_scope_caches_are_native_and_reach_no_class_hook(hook, monkeypatch, request):
    # The scope's caches are native state (no DeviceCache object is built
    # for them): a hook on the public class is never reached. The old cache
    # class context key and its foreign-class cases are gone (2026-11-21,
    # arena unit E).
    binding = _ranges()
    calls = []
    def forbidden(*args):
        calls.append(True)
        raise AssertionError('cache metadata hook ran')
    model = ml.MaxAbsScaler().fit(np.ones((3,2), dtype='f4'))
    initial = int(binding.x_prep_dev_live())
    with _arena_io.resident(min_words=1):
        with monkeypatch.context() as patch:
            patch.setattr(_arena_io.DeviceCache, '__del__' if hook == 'finalizer' else '__getattribute__',
                          forbidden, raising=False)
            audit = audit_native_call(model.transform, np.ones((3,2), dtype='f4'))
        audit.assert_native()
        assert not calls and _arena_io.resident.stats()['x_prep'][0] >= 1
    assert int(binding.x_prep_dev_live()) == initial and not calls


@pytest.mark.parametrize('work_off', [False, True])
def test_fit_preserves_scratch_capacity_or_existing_fast_direct_route(work_off, capfd, request):
    from mojolearn import _expansion_prep
    if not fresh_node(request, {'MOJOLEARN_XPREP_PROFILE': '1',
                                'MOJOLEARN_XPREP_R3_OFF': 'work' if work_off else ''}):
        return
    n, d = 2050, 7
    x = np.arange(n*d, dtype='f4').reshape(n,d)
    model = audit_native_call(ml.MaxAbsScaler().fit, x).assert_native()
    output = capfd.readouterr().out
    entries = _expansion_prep._MAXABS_CONTEXT['scaler_bindings'][_backend._DEFAULT_MODE]
    if 'x_prep_maxabs_fit_direct' in entries:
        assert 'XPPROG' not in output  # Preserve the existing Apple fast direct route.
    else:
        match = re.search(r'XPPROG .* arena=(\d+) scratch=(\d+)', output)
        assert match, output
        scratch = 5*((n+2047)//2048)*d if not work_off else 0
        host = n*d+2*d+(0 if scratch else 5*((n+2047)//2048)*d)
        assert tuple(map(int, match.groups())) == (host, scratch)
    np.testing.assert_array_equal(model.max_abs_, x[-1])
