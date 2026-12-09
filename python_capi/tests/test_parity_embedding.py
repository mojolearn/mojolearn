# SPDX-License-Identifier: Apache-2.0
"""The Embedding layer's `device=` rows at the Python boundary (audit parity-tests E, chunk 1, 2026-12-09; from
e8b04101e1^ bindings/mojolearn/tests/test_embedding_device_boundary.py).

`device=None | "gpu" | "cpu"` is the last constructor parameter (`forward(ids, device=...)` is another thing: where
the output lives). The old package ran a `device="cpu"` layer beside the GPU binary in one process; the C path runs a
device on its own column's library, so the rows run with this column's device, and the CPU library's refusal of
device I/O runs on the CPU column. Expected values are the table's own rows (indexing, not arithmetic) and equal bytes.

PARALLEL PLAN: every test is independent (its own layers and files); pytest -n <cores> spreads them.
"""
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
HERE = COLUMN["device"]
CPU_COLUMN = HERE == "cpu"


def table(rows=50, width=6, seed=2):
    return np.random.default_rng(seed).random((rows, width), dtype=np.float32)


def ids():
    return np.array([[1, 7, 7, 3], [49, 0, 3, 1]], dtype=np.int64)


def test_device_is_the_last_constructor_parameter_with_default_none():
    layer = ml.Embedding.from_pretrained(table())
    assert layer.get_params()["device"] is None
    assert ml.Embedding.from_pretrained(table(), device=HERE).get_params()["device"] == HERE
    assert ml.Embedding(50, 6, weight=table(), device=HERE).get_params()["device"] == HERE
    assert ml.Embedding._PARAMS[-1] == "device"


@pytest.mark.parametrize("bad", ["tpu", "GPU", " cpu", "", 0, False, b"cpu"])
def test_unknown_device_is_refused_in_words_at_construction_and_set_params(bad):
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        ml.Embedding.from_pretrained(table(), device=bad)
    layer = ml.Embedding.from_pretrained(table())
    before = np.asarray(layer.forward(ids())).copy()
    with pytest.raises(ValueError, match="device must be 'gpu', 'cpu' or None, got"):
        layer.set_params(device=bad)
    assert layer.get_params()["device"] is None
    np.testing.assert_array_equal(np.asarray(layer.forward(ids())), before)


def test_this_columns_device_gathers_the_rows():
    layer = ml.Embedding.from_pretrained(table(), device=HERE)
    out = np.asarray(layer.forward(ids()))
    assert out.shape == (2, 4, 6)
    np.testing.assert_array_equal(out, table()[ids()])
    assert layer.vendor_used() == COLUMN["vendor"]
    grad = np.asarray(layer.backward(ids(), np.ones((2, 4, 6), dtype=np.float32)))
    assert grad.shape == (50, 6)


@pytest.mark.skipif(not CPU_COLUMN, reason="the refusal of device I/O is the CPU library's")
def test_the_cpu_library_has_no_device_io():
    layer = ml.Embedding.from_pretrained(table(), device="cpu")
    with pytest.raises(RuntimeError, match="no device I/O entries"):
        layer.forward(ids(), device=True)
    with pytest.raises(RuntimeError, match="no device I/O entries"):
        layer.to_device(np.ones((2, 4, 6), dtype=np.float32))


def test_fast_is_refused_in_words_or_answers_the_identical_rows():
    fast = ml.Embedding.from_pretrained(table(), device=HERE, numeric_mode="fast")
    try:
        answered = np.asarray(fast.forward(ids()))
    except ValueError as refusal:
        assert "identical" in str(refusal)
    else:
        plain = np.asarray(ml.Embedding.from_pretrained(table(), device=HERE).forward(ids()))
        assert answered.tobytes() == plain.tobytes()


def test_set_params_keeps_the_layer_and_its_rows():
    layer = ml.Embedding.from_pretrained(table())
    expected = np.asarray(layer.forward(ids())).copy()
    assert layer.set_params(device=HERE) is layer
    assert layer.get_params()["device"] == HERE and layer.vendor_used() == COLUMN["vendor"]
    np.testing.assert_array_equal(np.asarray(layer.forward(ids())), expected)
    layer.set_params(device=None)
    assert layer.get_params()["device"] is None and layer.vendor_used() == COLUMN["vendor"]
    np.testing.assert_array_equal(np.asarray(layer.forward(ids())), expected)


@pytest.mark.parametrize("device", [None, "here"])
def test_pickle_and_saved_layers(device, tmp_path):
    device = HERE if device == "here" else None
    layer = ml.Embedding.from_pretrained(table(), device=device)
    expected = np.asarray(layer.forward(ids())).copy()
    restored = pickle.loads(pickle.dumps(layer))
    assert restored.get_params()["device"] == device
    np.testing.assert_array_equal(np.asarray(restored.forward(ids())), expected)
    path = tmp_path / "layer.mojolearn"
    layer.save(path)
    loaded = ml.Embedding.load(path)
    assert loaded.get_params()["device"] is None  # a constructor parameter, not saved state
    np.testing.assert_array_equal(np.asarray(loaded.forward(ids())), expected)
