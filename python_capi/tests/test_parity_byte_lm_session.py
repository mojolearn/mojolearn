# SPDX-License-Identifier: Apache-2.0
"""`device` on `ops.Session` and on `importers.import_model` at the Python boundary: what the old package's
bindings/mojolearn/tests/test_session_device_boundary.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 2).

Today one library is one column (ml.column()): `device=None` runs on it, the column's own device word runs, the other
column's word is refused in words, any other value is refused in words (the rule test_parity_xcnn_device.py checks for
the CNN layers). The old package's two compiled sets in one process (a CPU session beside a GPU one, the binding entry
identities `_b` / `_run_native`) are gone with it (audit report chunk2-REPORT.part2.tsv). Expected values are the
run's own outputs (a repeated run equals the first), never recomputed. PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
HERE = COLUMN["device"]
OTHER = "gpu" if HERE == "cpu" else "cpu"
OTHER_WORDS = ("device='gpu' needs a GPU build of mojolearn.*Use device='cpu'" if HERE == "cpu"
               else "device='cpu' runs on the CPU column")
UNKNOWN_WORDS = "device must be 'gpu', 'cpu' or None, got"


def _step(session, seed=5):
    """A small recorded composition: forward, loss, gradient, one Adam step."""
    rng = np.random.default_rng(seed)
    x = session.tensor(rng.standard_normal((32, 4), dtype=np.float32))
    y = session.tensor(rng.standard_normal((32, 2), dtype=np.float32))
    w = session.tensor(rng.standard_normal((4, 2), dtype=np.float32), requires_grad=True)
    out = session.linear(x, w, activation="tanh")
    loss = session.mse(out, y)
    session.backward(loss)
    grad = np.array(session.grad(w), copy=True)
    forward = np.array(session.numpy(out), copy=True)
    opt = session.optimizer("adam", lr=0.01)
    session.step(opt, [w])
    stepped = np.array(session.numpy(w), copy=True)
    return forward, grad, stepped, float(session.scalar(loss))


def test_device_is_a_constructor_parameter_with_default_none():
    with ml.ops.Session() as s:
        assert s.device is None
    with ml.ops.Session(False, None, None) as s:
        assert s.device is None
    with ml.ops.Session(device=HERE) as s:
        assert s.device == HERE


@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", "None", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_before_a_session_exists(bad):
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        ml.ops.Session(device=bad)


def test_the_other_columns_device_is_refused_in_words():
    with pytest.raises(ValueError, match=OTHER_WORDS):
        ml.ops.Session(device=OTHER)


def test_a_session_on_this_columns_device_computes_and_trains():
    with ml.ops.Session(record=True, numeric_mode=COLUMN["numeric_mode"], device=HERE) as s:
        forward, grad, stepped, loss = _step(s)
    assert forward.shape == (32, 2) and grad.shape == (4, 2) and stepped.shape == (4, 2)
    assert np.isfinite(loss) and np.all(np.isfinite(stepped))


def test_a_program_captured_from_a_session_runs_the_same_bits_twice():
    rng = np.random.default_rng(2)
    w1 = rng.standard_normal((4, 8), dtype=np.float32)
    batch = rng.standard_normal((32, 4), dtype=np.float32)
    with ml.ops.Session(device=HERE) as s:
        x = s.tensor(np.zeros((32, 4), np.float32))
        y = s.linear(x, s.tensor(w1), activation="relu")
        model = s.capture(inputs=[x], outputs=[y])
        s.reset()
        first = np.array(model.run(batch), copy=True)
        second = np.array(model.run(batch), copy=True)
    assert first.shape == (32, 8)
    assert first.tobytes() == second.tobytes()


def test_a_closed_session_refuses_like_any_closed_session():
    s = ml.ops.Session(device=HERE)
    s.close()
    with pytest.raises(Exception):
        s.tensor(np.ones((2, 2), dtype=np.float32))


# ---------------------------------------------------------------- import_model(device=)
# An imported program owns a private session; `device=` is that session's, by the same rule and words. The model is
# the old test's fixture, written by the old tests' own protobuf writer (tools/oracle/onnx_fixture.py).

def _fixture(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "oracle"))
    fx = pytest.importorskip("onnx_fixture")
    return fx.write_fixture("linear_layernorm_linear", tmp_path)


@pytest.mark.parametrize("bad", ["tpu", "GPU", "", 0])
def test_import_model_refuses_an_unknown_device_in_the_shared_words(tmp_path, bad):
    f = _fixture(tmp_path)
    with pytest.raises(ValueError, match=UNKNOWN_WORDS):
        ml.importers.import_model(f.path, shapes={"x": (4, 6)}, device=bad)


def test_import_model_refuses_the_other_columns_device(tmp_path):
    f = _fixture(tmp_path)
    with pytest.raises(ValueError, match=OTHER_WORDS):
        ml.importers.import_model(f.path, shapes={"x": (4, 6)}, device=OTHER)


def test_import_model_default_and_this_columns_device_give_the_same_bits(tmp_path):
    f = _fixture(tmp_path)
    x = np.random.default_rng(11).standard_normal((4, 6), dtype=np.float32)
    default = np.array(ml.importers.import_model(f.path, shapes={"x": (4, 6)}).run(x), copy=True)
    none = np.array(ml.importers.import_model(f.path, shapes={"x": (4, 6)}, device=None).run(x), copy=True)
    here = np.array(ml.importers.import_model(f.path, shapes={"x": (4, 6)}, device=HERE).run(x), copy=True)
    assert default.shape == (4, 3)
    assert default.tobytes() == none.tobytes() == here.tobytes()
