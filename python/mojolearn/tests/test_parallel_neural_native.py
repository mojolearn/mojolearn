"""Whole native parallel training, independent calculus and child audits."""
import json
import os
import sys

import numpy as np
import pytest

import mojolearn
from mojolearn import ParallelNeuralTrainer, _backend
from mojolearn._parallel_neural import _native_parallel_neural as native

try:
    ExceptionGroup
except NameError:  # Python 3.10: the builtin is 3.11+; keep every cleanup failure
    class ExceptionGroup(Exception):
        def __init__(self, message, exceptions):
            super().__init__(message, list(exceptions))
            self.exceptions = list(exceptions)
from mojolearn._verify_native_runtime import audit_native_call
from mojolearn._native_process import _native_process


def pool_mirror(pool):
    # The pool handle is a native owner; its published mirror (devices,
    # cooperative, workers, closed, timing) is read through the process door.
    return _native_process("mirror", (pool,))


# SmallMLPTrainer's parallel tests (the float64 gradient oracle, the complete MLP training, checkpoint replay
# and child audit, the worker-failure rollback) left with SmallMLPTrainer on 2026-12-01 (docs/TOMBSTONES.md
# SMALL_MLP_TRAINER); the Samba tests below keep the owner, its workers and its checkpoint replay covered.


def checked(operation, *args):
    return audit_native_call(native, operation, args).assert_native()


@pytest.fixture(autouse=True)
def identical_mode():
    if _backend.default_mode() != 'identical':
        pytest.skip('existing parallel neural interface requires identical mode')


def audited_child_module(tmp_path, monkeypatch):
    (tmp_path / 'native_neural_audit_child.py').write_text('''
import json, os, sys
from pathlib import Path
directory = Path(os.environ['NATIVE_NEURAL_AUDIT_DIRECTORY'])
sys.stdout = (directory / (str(os.getpid()) + '.stdout.log')).open('w', buffering=1)
sys.stderr = (directory / (str(os.getpid()) + '.stderr.log')).open('w', buffering=1)
from mojolearn import _backend
# Through the public module: importing the private _parallel_neural first
# re-enters it half-initialized (parallel_training -> it).
from mojolearn.parallel_training import _native_parallel_neural
from mojolearn._verify_native_runtime import audit_native_call
from mojolearn._gpu_witness import visible_gpu_inventory, worker_process_inventory
vendor = _backend.vendor()
# This independent inventory is test work, outside the complete native loop.
inventory = visible_gpu_inventory(vendor) if vendor in ('cuda', 'hip') else worker_process_inventory()
audit = audit_native_call(_native_parallel_neural, 'worker', sys.argv)
report = audit.report()
report['exception'] = None if audit.exception is None else repr(audit.exception)
report['inventory'] = inventory
Path(os.environ['NATIVE_NEURAL_AUDIT_DIRECTORY'], str(os.getpid()) + '.json').write_text(json.dumps(report, indent=2))
audit.assert_native()
''')
    monkeypatch.setenv('NATIVE_NEURAL_AUDIT_DIRECTORY', str(tmp_path))
    package_parent = str(__import__('pathlib').Path(mojolearn.__file__).resolve().parent.parent)
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join((str(tmp_path), package_parent, os.environ.get('PYTHONPATH', ''))))
    return 'native_neural_audit_child'


def test_samba_parallel_dropout_clipping_schedule_and_checkpoint_replay(tmp_path, monkeypatch):
    from mojolearn import _training_impl as training
    from mojolearn.tests.test_samba_gradients_native import _model, _reference
    from mojolearn.tests.test_samba_state_native import _assert_state_equal

    model = _model(['attention', 'mamba3'], True)
    model.generator.counter = 9
    model.max_norm = .01
    model.optimizer.lr_schedule = training.WarmupCosineLR(.003, 3, 17)
    initial = model.state_dict()
    shards = [(np.array([[1, 2, 3]], np.int64), np.array([[2, -100, 4]], np.int64)),
              (np.array([[4, 5, 6]], np.int16), np.array([[5, 6, 7]], np.int16))]
    reference = []
    offset = 0
    for inputs, targets in shards:
        reference.append(_reference(model, inputs.astype(np.int32), targets.astype(np.int32),
                                    None, 9, offset))
        offset += inputs.size
    # Independent per-shard model chain plus explicit left-associated float32
    # addition. The coordinator/worker/fold implementation is not the oracle.
    expected = [np.frombuffer(a, np.float32) + np.frombuffer(b, np.float32)
                for a, b in zip(reference[0][1], reference[1][1])]
    gradient = np.concatenate(expected).astype(np.float64)
    norm = np.linalg.norm(gradient)
    assert norm > model.max_norm
    clipped = gradient * (model.max_norm / (norm + 1e-6))
    config = initial['optimizer']
    rate = float(np.float32(np.float32(.003) / np.float32(3)))
    parameters = np.asarray(initial['parameters'], dtype=np.float64)
    parameters = parameters * (1 - rate * config['weight_decay']) - rate * clipped / (
        np.abs(clipped) + config['eps'])

    owner = object.__new__(ParallelNeuralTrainer)
    child = audited_child_module(tmp_path, monkeypatch)
    checked('init_with_worker', owner, model, (0,), 2, child)
    replay = None
    pids = []
    try:
        result = audit_native_call(owner.train_step, shards).assert_native()
        np.testing.assert_array_equal(np.asarray(result['losses'], np.float32).view(np.uint32),
                                      np.asarray([part[0] for part in reference], np.float32).view(np.uint32))
        actual_gradients = audit_native_call(owner.export_gradients).assert_native()
        for actual, want in zip(actual_gradients, expected):
            np.testing.assert_array_equal(np.asarray(actual).reshape(-1).view(np.uint32), want.view(np.uint32))
        checkpoint = audit_native_call(owner.checkpoint).assert_native()
        state = checkpoint['state']
        assert state['rng']['counter'] == initial['rng']['counter'] + 1
        assert state['rng']['seed'] == initial['rng']['seed']
        assert state['schedule'] == initial['schedule']
        assert state['t'] == 1
        np.testing.assert_allclose(np.asarray(state['parameters']), parameters, rtol=3e-5, atol=2e-7)
        np.testing.assert_allclose(np.asarray(state['exp_avg']), (1-config['beta1']) * clipped,
                                   rtol=2e-5, atol=2e-9)
        np.testing.assert_allclose(np.asarray(state['exp_avg_sq']), (1-config['beta2']) * clipped**2,
                                   rtol=3e-5, atol=2e-12)
        replay = audit_native_call(ParallelNeuralTrainer.from_checkpoint, checkpoint, devices=(0,)).assert_native()
        audit_native_call(owner.train_step, shards).assert_native()
        audit_native_call(replay.train_step, shards).assert_native()
        _assert_state_equal(audit_native_call(owner.checkpoint).assert_native()['state'],
                            audit_native_call(replay.checkpoint).assert_native()['state'])
        # one device: the update runs on the gradient worker (one shared
        # pool, one process; bindings/parallel_neural_native_door.mojo)
        assert owner._update_pool is owner._pool
        pids = sorted({row['pid'] for row in pool_mirror(owner._pool)['workers'] + pool_mirror(owner._update_pool)['workers']})
    finally:
        primary = sys.exc_info()[1]
        cleanup_errors = []
        for active in (owner, replay):
            if active is not None:
                try:
                    audit_native_call(active.close).assert_native()
                except BaseException as error:
                    cleanup_errors.append(error)
        if primary is not None:
            primary.add_note('Full Samba worker diagnostics and audit reports: ' + str(tmp_path))
            for path in sorted(tmp_path.glob('*.stderr.log')):
                primary.add_note(str(path) + '\n' + '\n'.join(path.read_text().splitlines()[-12:]))
            for error in cleanup_errors:
                primary.add_note('Child cleanup also failed: ' + repr(error))
        elif cleanup_errors:
            raise ExceptionGroup('Samba child cleanup failures; evidence: ' + str(tmp_path), cleanup_errors)
    assert len(pids) == 1
    for pid in pids:
        path = tmp_path / (str(pid) + '.json')
        assert path.exists(), str(path)
        report = json.loads(path.read_text())
        assert report['exception'] is None, report
        for key in ('python_frames', 'forbidden_native_calls', 'wrapper_work', 'unobserved_existing_threads'):
            assert not report[key], report


def test_samba_last_dropout_stream_commits_and_restores_exhausted_checkpoint():
    from mojolearn.tests.test_samba_gradients_native import _model
    from mojolearn.tests.test_samba_state_native import _assert_state_equal

    model = _model(['attention'], True)
    model.generator.counter = 0xffffffff
    owner = object.__new__(ParallelNeuralTrainer)
    audit_native_call(owner.__init__, model, devices=(0,), logical_shards=1).assert_native()
    shards = [(np.array([[1, 2, 3]], np.int32), np.array([[2, 3, 4]], np.int32))]
    replay = None
    try:
        assert audit_native_call(owner.train_step, shards).assert_native()['completed_steps'] == 1
        checkpoint = audit_native_call(owner.checkpoint).assert_native()
        assert checkpoint['state']['rng']['counter'] == 2**32
        replay = audit_native_call(ParallelNeuralTrainer.from_checkpoint, checkpoint, devices=(0,)).assert_native()
        for active in (owner, replay):
            before = audit_native_call(active.checkpoint).assert_native()
            failed = audit_native_call(active.train_step, shards)
            assert isinstance(failed.exception, RuntimeError), failed.report()
            assert 'counter exhausted' in str(failed.exception)
            for key in ('python_frames', 'forbidden_native_calls', 'wrapper_work', 'unobserved_existing_threads'):
                assert not failed.report()[key], failed.report()
            _assert_state_equal(audit_native_call(active.checkpoint).assert_native()['state'], before['state'])
    finally:
        primary = sys.exc_info()[1]
        failures = []
        for active in (owner, replay):
            if active is not None:
                try:
                    audit_native_call(active.close).assert_native()
                except BaseException as error:
                    failures.append(error)
        if primary is not None:
            for error in failures:
                primary.add_note('Child cleanup also failed: ' + repr(error))
        elif failures:
            raise ExceptionGroup('final-stream child cleanup failures', failures)
