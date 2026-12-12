"""Architectural/source regressions; no ABI or numerical-runtime qualification."""
import json
from check_generation_native_boundary import ROOT, missing_sources


def read(name):
    return (ROOT / "src" / name).read_text()  # import-root-relative, under src/ (2026-12-09)


def test_native_dependencies_resolve_and_include_shared_numerical_owners():
    seen, failures = missing_sources()  # a module a build writes before it compiles is not a missing source
    # The Mamba state ops run on the cached block program (lane x5-mamba-on-executor), not the shell.
    assert {'training.samba_ops', 'mamba.impl.mamba_block_program', 'core.native_descriptor_call'} <= seen
    assert not failures, failures


def test_native_dispatch_keeps_numerical_functions_and_original_float_casts():
    # (The checks of the old package's descriptor door and its bindings went with them.)
    native = read('training/native_primitive_dispatch.mojo')
    for family in ('embedding', 'rms_norm', 'linear'):
        for direction in ('forward', 'backward'):
            assert f'return samba_{family}_{direction}_host(' in native
    for op in (2, 3):
        branch = native.split(f'    if op == {op}:')[1].split('    if op ==')[0]
        assert branch.count('Float32(f[0])') == 1
    assert 'MojolearnNeuralTrainingContextIdenticalV3' in native
    mamba = read('mamba/native_state_dispatch.mojo')
    # lane x5-mamba-on-executor: every family runs the block step op on the
    # cached block program (mamba/impl/mamba_block_program.mojo).
    # Families 1 and 2 also pass the trailing (False, not step) route words.
    assert 'mamba_block_call_abi(1, a, b, l, dm, 0, 0, Float32(0), Float32(0), False, not step)' in mamba
    assert 'mamba_block_call_abi(2, a, b, l, dm, p[tail], 0, Float32(f[0]), Float32(f[1]), False, not step)' in mamba
    assert 'mamba_block_call_abi(3, a, b, l, dm, p[tail], p[tail + 1], Float32(0), Float32(0))' in mamba


def test_native_descriptors_are_checked_named_private_operations():
    abi = read('core/native_descriptor_abi.mojo')
    assert 'mojolearn.training.primitives.v1' in abi and 'mojolearn.mamba.state.v1' in abi
    for file, count in (('training/native_primitive_dispatch.mojo', 29), ('mamba/native_state_dispatch.mojo', 6)):
        body = read(file)
        assert f'if op < 0 or op >= {count}:' in body
        assert 'if result == 0:' in body
        assert 'native_descriptor_report(problem, context, sink)' in body
    body = read('core/native_descriptor_call.mojo')
    for forbidden in ('PyCFunction_GetFunction', 'PyObject_Vectorcall', 'PyObject_Call'):
        assert forbidden not in body


def test_coverage_record_keeps_its_twenty_nine_rows_and_pending_runtime():
    # The record (repository-root experiments/, not src/) is the 2026-10-27 plan's coverage and stays history: the
    # neural plan has moved since (the Samba rows went with Samba, bfa2349717; the decode rows became decode-n), so
    # it is no longer compared with today's plan_races.
    report = json.loads((ROOT / 'experiments/neural_native_dispatch_20261027/coverage.json').read_text())
    assert len(report['recipes']) == 29 == len({r['id'] for r in report['recipes']})
    assert all(r['runtime_validation'] == 'pending_local_mac' for r in report['recipes'])
    assert all(r['whole_recipe_python_free'] is False for r in report['recipes'])
    assert report['candidate_default'] == 'off'


def test_result_and_error_share_stable_caller_owned_storage():
    caller = read('core/native_descriptor_call.mojo')
    # The output words live on the caller's frame (lane entry-table-zero-alloc; the heap List
    # arm ENTRY_TABLE_HEAP_OUTPUT was folded off by 18a80bdd0b) and are handed to the span call,
    # which writes result and error through that one value.
    assert 'var output = NativeCallOutput()' in caller and 'List[NativeCallOutput]' not in caller
    assert 'Int(floats.unsafe_ptr()), len(floats), output)' in caller
    assert 'mut output: NativeCallOutput' in caller
    assert 'Int(MutPointer(to=output.result))' in caller
    assert 'Int(MutPointer(to=output.error))' in caller
    assert 'return output.result' in caller
    assert 'Array[Int, 1]' not in caller
