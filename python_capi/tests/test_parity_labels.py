# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): label encoding and label scoring at the Python boundary, as the old test_labels_native.py,
test_labels_native_entry.py and test_label_score_key_boundary.py checked them (bindings/mojolearn/tests/ at
e8b04101e1^) through the old package's private helpers (`_labels.encode_labels`, `labels_entry`). Here through the
public LabelEncoder, confusion_matrix and a classifier's score: every admitted label form gives ascending distinct
classes whose codes select y back (the ORDER RULE, checked as that relation, no NumPy reference); refusals of NaN,
an empty y, mixed kinds and None; a string union in confusion_matrix with mixed-kind and length refusals; a
classifier's score equal to the accuracy of its own prediction, bit for bit, weighted and not. Key order, Unicode,
big integers and the accuracy program are native (src/checks/native_tests/labels_score_keys.mojo,
label_score_keys_stress.mojo, labels_accuracy.mojo, labels_encode_columns.mojo).

PARALLEL PLAN: independent tests (own inputs): `pytest -n <cores>`."""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

_RNG = np.random.default_rng(1)
CASES = {
    "f32 two classes": _RNG.integers(0, 2, 1000).astype(np.float32),
    "f32 minus zero first": np.array([-0.0, 0.0, 1.0, -0.0], np.float32),
    "f64 halves": _RNG.integers(-50, 50, 5000).astype(np.float64) * 0.5,
    "i32 signed": _RNG.integers(-3, 3, 777).astype(np.int32),
    "i64 beyond float precision": np.array([2**60 + 1, 2**60, 5, -7, 2**60 + 1], np.int64),
    "u8": _RNG.integers(0, 255, 3000).astype(np.uint8),
    "u32": _RNG.integers(0, 2**32 - 1, 3000, dtype=np.uint32),
    "bool": _RNG.integers(0, 2, 100).astype(bool),
    "bool one class": np.ones(10, bool),
    "one class": np.full(10, 3.5, np.float32),
    "int16 widened": _RNG.integers(-9, 9, 100).astype(np.int16),
    "descending": np.arange(100, 0, -1).astype(np.int64),
    "strided view": _RNG.integers(0, 3, 200).astype(np.int32)[::2],
    "cap exactly": np.arange(4096, dtype=np.int32)[::-1],
    "over the cap": np.arange(4097, dtype=np.int32),
    "list": [3, 1, 2, 1, 3],
    "signed zeros list": [2.5, -0.0, 0.0, 2.5],
    "strings": ["b", "a", "c", "a"],
    "tuple": ("x", "y", "x"),
    "bools list": [True, False, True],
    "numpy text": np.array(["q", "p", "q"]),
    "object text": np.array(["u", "t", "u"], dtype=object),
}


def _values(a):
    return list(a.tolist()) if hasattr(a, "tolist") else list(a)


@pytest.mark.parametrize("name", sorted(CASES))
def test_label_encoder_follows_the_order_rule(name):
    y = CASES[name]
    enc = ml.LabelEncoder().fit(y)
    classes = _values(np.asarray(enc.classes_))
    codes = _values(np.asarray(enc.transform(y)))
    assert len(set(classes)) == len(classes)
    assert all(a < b for a, b in zip(classes, classes[1:]))  # ascending, distinct
    assert [classes[c] for c in codes] == _values(np.asarray(y))
    if name == "f32 minus zero first":
        assert len(classes) == 2 and math.copysign(1.0, classes[0]) == -1.0  # the first zero seen is the class


def test_label_encoder_admits_an_array_buffer():
    y = _RNG.integers(0, 4, 300).astype(np.float32)
    enc = ml.LabelEncoder().fit(ml.Array.from_buffer(y))
    assert _values(np.asarray(enc.classes_)) == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("y", [[1, "a"], [float("nan"), 1.0], [None, 1], [], np.zeros(0, np.float32),
                               np.array([1.0, float("nan")], np.float32)])
def test_encode_refusals(y):
    with pytest.raises(ValueError):
        ml.LabelEncoder().fit(y)


def test_confusion_matrix_string_union_and_refusals():
    cm = np.asarray(ml.metrics.confusion_matrix(["b", "a", "b"], ["c", "a", "a"]))
    assert cm.shape == (3, 3)  # the union a, b, c
    assert cm.tolist() == [[1, 0, 0], [1, 0, 1], [0, 0, 0]]
    with pytest.raises(TypeError):
        ml.metrics.confusion_matrix([1, 2], ["a", "b"])
    with pytest.raises(ValueError):
        ml.metrics.confusion_matrix([1, 2], [1])


@pytest.mark.parametrize("labels", ["text", "int"])
@pytest.mark.parametrize("weighted", [False, True])
def test_score_is_the_accuracy_of_the_prediction(labels, weighted):
    rng = np.random.default_rng(3)
    x = rng.random((60, 4), dtype=np.float32)
    codes = (np.arange(60) % 3)
    y = np.array(["cat", "dog", "bird"])[codes] if labels == "text" else np.array([2, 5, 9])[codes]
    w = np.linspace(0.5, 2.0, 60).astype(np.float32) if weighted else None
    model = ml.LogisticRegression(max_iter=30).fit(x, y)
    got = model.score(x, y, sample_weight=w) if weighted else model.score(x, y)
    want = ml.metrics.accuracy_score(y, model.predict(x), sample_weight=w)
    assert np.float64(got).tobytes() == np.float64(want).tobytes()
