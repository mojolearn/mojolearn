import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('host_quality', Path(__file__).with_name('bench_board_host_quality.py'))
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


def test_float_error_is_reported_not_claimed_identical():
    assert quality.compare({'y': np.array([2., 4.])}, {'y': np.array([1., 2.])}) == {'relative_error_vs_own_host': 1.}
    assert quality.compare({'y': np.array([1., 2.])}, {'y': np.array([1., 2.])}) == {'relative_error_vs_own_host': 0.}


def test_host_reference_is_the_adapter_on_the_cpu_core_library(tmp_path, monkeypatch):
    # the own-host reference is the same adapter (mojolearn_capi) on the CPU core library, identical; the child gets
    # the adapter's package root back on PYTHONPATH and inherits the library directory as it is
    from types import SimpleNamespace
    package = tmp_path / 'mojolearn_capi'
    package.mkdir()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: SimpleNamespace(origin=str(package / '__init__.py')))
    monkeypatch.setenv('PYTHONPATH', '/elsewhere')
    monkeypatch.setenv('MOJOLEARN_GPU_ARCH', 'sm_89')
    monkeypatch.setenv('LD_LIBRARY_PATH', '/existing/runtime')
    env = quality._child_env()
    assert env['MOJOLEARN_LIB_NAME'] == quality.HOST_LIBRARY == 'mojolearn_core'
    assert env['MOJOLEARN_NUMERIC_MODE'] == 'identical'
    assert env['PYTHONPATH'] == str(tmp_path.resolve())
    assert 'MOJOLEARN_GPU_ARCH' not in env
    assert env['LD_LIBRARY_PATH'] == '/existing/runtime'


@pytest.mark.parametrize('actual,reference', [
    ({}, {}), ({'x': np.array([1])}, {'y': np.array([1])}),
    ({'x': np.array([1])}, {'x': np.array([2])}),
    ({'x': np.array([np.nan])}, {'x': np.array([1.])}),
    ({'x': np.array([1.])}, {'x': np.array([np.inf])}),
    ({'x': np.ones(2)}, {'x': np.ones(3)}),
])
def test_invalid_outputs_fail(actual, reference):
    with pytest.raises(ValueError):
        quality.compare(actual, reference)


def test_existing_quality_errors_are_not_replaced(tmp_path):
    q = {'ours-fast': {'error': 'real failure'}}
    assert quality.enrich('adam', {}, {'ours-fast': {}}, q, 'not-a-python', tmp_path, 1) is None
    assert q == {'ours-fast': {'error': 'real failure'}}


# (host_binding_artifacts, which hashed the old package's loaded *_host binding files, went with those doors in
# 1ca8f93945; its three tests went with it: the host reference is the adapter on `mojolearn_core`, tested above.)


def test_stateful_reference_matches_warmup_and_sample_history():
    class ClippingRunner:
        norm = 4096.
        calls = []
        def fit(self):
            self.calls.append('fit'); self.last = self.norm; self.norm = 1.
        def infer(self): self.calls.append('infer')
        def outputs(self): return {'norm': np.array([self.last])}
    runner = ClippingRunner()
    result = quality.run_reference(runner, 2)
    assert result['norm'].tolist() == [1.]
    assert runner.calls == ['fit', 'infer', 'fit', 'infer']


@pytest.mark.parametrize('count', [0, -1, True, 1.5])
def test_invalid_reference_history_refused(count):
    with pytest.raises(ValueError, match='positive integer'):
        quality.run_reference(None, count)


def test_failure_line_names_a_fatal_native_error(tmp_path):
    log = tmp_path / 'host.log'
    log.write_text('Fatal Python error: get_modules_dict: interpreter has no modules dictionary\n'
                   'Python runtime state: finalizing\n\nCurrent thread 0x1 (most recent call first):\n'
                   '  <no Python frame>\n')
    assert quality.failure_line(log).startswith('Fatal Python error: get_modules_dict')
    log.write_text('Traceback (most recent call last):\nValueError: bad\n')
    assert quality.failure_line(log) == 'ValueError: bad'
