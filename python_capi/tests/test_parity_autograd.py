# SPDX-License-Identifier: Apache-2.0
"""The composed-model surface (Sequential, ops.Session and its distributed programs) at the Python boundary (audit
parity-tests E, chunk 2, 2026-12-09): the refusals of damaged, foreign and state-less files and of bad distribution
arguments, as the old package's test held them (bindings/mojolearn/tests/test_autograd_boundary.py at e8b04101e1^).
The native checks that replaced the rest of that file say these stay at the boundary
(src/checks/native_tests/training_autograd_save_resume.mojo:35, training_distributed_program.mojo "the refusals and
the damaged checkpoint stay in the Python test").

Names used, all in python_capi/mojolearn_capi/_generated_estimators.py: Sequential (linear, relu, tanh, compile, fit,
export, save_checkpoint, from_checkpoint, classes_), ops.Session (tensor, matmul, capture, optimizer,
load_distributed), Program.distribute, DistributedProgram (fit, state, save). The old `Sequential.load` of an exported
file is `Sequential.from_checkpoint` ("Load a model saved with save_checkpoint or export").

PARALLEL PLAN: every test is independent (its own estimators, its own tmp_path): `pytest -n <cores>`.
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml


def _resume_data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 5)).astype(np.float32)
    yr = (X[:, 0] * 2 - X[:, 1] + 0.5 * X[:, 2]).astype(np.float32)   # input construction, not an expected value
    y3 = (X[:, 0] > 0).astype(np.int64) + (X[:, 1] > 0.5)
    return X, yr, y3


def test_export_refuses_training_state(tmp_path):
    X, _, y3 = _resume_data()
    c = (ml.Sequential().linear(8).relu().linear(3)
         .compile(loss="cross_entropy", optimizer="momentum", lr=0.05, nesterov=True))
    c.fit(X, y3, epochs=3, seed=0, batch_size=25)
    path = tmp_path / "clf.ckpt"
    c.export(str(path))
    served = ml.Sequential.from_checkpoint(str(path))
    assert np.asarray(served.classes_).dtype == np.asarray(c.classes_).dtype
    with pytest.raises(ValueError):
        served.fit(X, y3, epochs=1, resume=True)
    with pytest.raises(ValueError):
        served.save_checkpoint(str(tmp_path / "no_state.ckpt"))
    # a fresh fit of an exported model is allowed
    served.fit(X, y3, epochs=1, seed=0)


def test_refuses_damaged_and_foreign_files(tmp_path):
    X, yr, _ = _resume_data()
    m = (ml.Sequential().linear(8).tanh().linear(1)
         .compile(loss="mse", optimizer="adam", lr=0.02, schedule="step", step_size=1, gamma=0.7))
    m.fit(X, yr, epochs=1, seed=0, batch_size=32)
    good = tmp_path / "good.ckpt"
    m.save_checkpoint(str(good))
    raw = bytearray(good.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bad = tmp_path / "bad.ckpt"
    bad.write_bytes(bytes(raw))
    with pytest.raises(Exception, match="CKPT_REFUSE"):
        ml.Sequential.from_checkpoint(str(bad))
    short = tmp_path / "short.ckpt"
    short.write_bytes(good.read_bytes()[:-5])
    with pytest.raises(Exception, match="CKPT_REFUSE"):
        ml.Sequential.from_checkpoint(str(short))
    # a resume under another optimizer is refused
    other = ml.Sequential.from_checkpoint(str(good)).compile(loss="mse", optimizer="sgd", lr=0.01)
    with pytest.raises(Exception, match="resume"):
        other.fit(X, yr, epochs=1, resume=True)


def test_distributed_refusals_and_damaged_checkpoint(tmp_path):
    with ml.ops.Session(numeric_mode="identical") as s:
        x = s.tensor(np.zeros((3, 1), np.float32))
        w = s.tensor(np.zeros((1, 1), np.float32))
        p = s.capture([x], [s.matmul(x, w)])
        o = s.optimizer("sgd", lr=0.1)
        with pytest.raises(Exception, match="duplicate"):
            p.distribute((0, 0), optimizer=o)
        with pytest.raises(Exception, match="logical_shards"):
            p.distribute((0,), logical_shards=0, optimizer=o)
        with p.distribute((0,), optimizer=o) as d:
            with pytest.raises(Exception, match="sample count"):
                # DistributedProgram.fit(targets, *arrays): 2 target rows for 3 input rows
                d.fit(np.ones((2, 1), np.float32), np.ones((3, 1), np.float32))
            # admission errors happen before mutation and do not poison state
            assert d.state()["step"] == 0
            path = tmp_path / "damaged.ckpt"
            d.save(str(path))
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(bytes(data))
        with pytest.raises(Exception):
            s.load_distributed(str(path))
