# SPDX-License-Identifier: Apache-2.0
"""AffinityPropagation's `preference` at the Python boundary of the generated adapter: the Python, pandas and Arrow
forms a preference vector is given in, the refusals of a missing or non-finite value before the length check, and
the refusal of objects that are not buffers or plain sequences.

Moved from the old package's test (audit parity-tests E, 2026-12-09):
bindings/mojolearn/tests/test_affinity_preference_native_boundary.py at e8b04101e1^, with its inputs and expected
values as they were. The preference's conversion arithmetic (promotion, Float32 rounding, shape and NaN refusals) is
the native check src/checks/native_tests/affinity_preference_plan.mojo.

Expected values: with damping 0.5 and one iteration the first responsibility diagonal is (preference - best
off-diagonal) / 2 and availability is zero, so for the similarities below (best off-diagonals -4, -4, -16) and
preference p the stored diagonal message_diag_[3:] is (p + [4, 4, 16]) / 2: literals below, atol 1e-4 as the old test.

PARALLEL PLAN: every test fits its own 3x3 model; nothing is shared, so `pytest -n <cores>` splits them.
"""
from array import array
from collections import OrderedDict, defaultdict

import pytest

import mojolearn_capi as ml
from mojolearn_capi import core_text

np = pytest.importorskip("numpy")

_SIMILARITIES = [[0.0, -4.0, -36.0], [-4.0, 0.0, -16.0], [-36.0, -16.0, 0.0]]
_DIAG_012 = [2.0, 2.5, 9.0]  # preference [0, 1, 2]
_DIAG_FTF = [2.0, 2.5, 8.0]  # preference [False, True, False]


def _model(preference):
    return ml.AffinityPropagation(affinity="precomputed", preference=preference, damping=0.5, max_iter=1,
                                  convergence_iter=1, random_state=13, numeric_mode="identical")


def _fit(preference):
    return _model(preference).fit(np.asarray(_SIMILARITIES, dtype=np.float32))


def _assert_diag(preference, expected):
    model = _fit(preference)
    got = [float(v) for v in list(np.asarray(model.message_diag_).ravel())[3:]]
    assert len(got) == 3, got
    for g, w in zip(got, expected):
        assert abs(g - w) <= 1e-4, "message_diag_[3:] %r, expected %r" % (got, expected)


def _sources(kind):
    values = [0, 1, 2]
    return {
        "list": lambda: values, "tuple": lambda: tuple(values), "range": lambda: range(3),
        "bytes": lambda: bytes(values), "bytearray": lambda: bytearray(values),
        "array": lambda: array("q", values), "memoryview": lambda: memoryview(array("h", values)),
        "ndarray": lambda: np.asarray(values, dtype=np.uint64),
        "dict": lambda: dict.fromkeys(values), "ordered": lambda: OrderedDict.fromkeys(values),
        "default": lambda: defaultdict(None, dict.fromkeys(values)),
        "list_iterator": lambda: iter(values), "tuple_iterator": lambda: iter(tuple(values)),
        "range_iterator": lambda: iter(range(3)), "reverse_iterator": lambda: reversed([2, 1, 0]),
    }[kind]()


@pytest.mark.parametrize("kind", [
    "list", "tuple", "range", "bytes", "bytearray", "array", "memoryview", "ndarray", "dict", "ordered", "default",
    "list_iterator", "tuple_iterator", "range_iterator", "reverse_iterator",
])
def test_preference_python_sequence_kinds(kind):
    _assert_diag(_sources(kind), _DIAG_012)


def test_preference_package_array():
    _assert_diag(ml.Array.from_buffer(array("f", [0, 1, 2])), _DIAG_012)


@pytest.mark.parametrize("kind", ["ordinary", "nullable_int", "nullable_float", "nullable_bool", "categorical",
                                  "sparse", "frame"])
def test_preference_pandas_forms(kind):
    pd = pytest.importorskip("pandas")
    expected = _DIAG_012
    if kind == "ordinary":
        source = pd.Series([0, 1, 2], dtype="uint64")
    elif kind == "nullable_int":
        source = pd.Series([0, 1, 2], dtype="Int64")
    elif kind == "nullable_float":
        source = pd.Series([0, 1, 2], dtype="Float32")
    elif kind == "nullable_bool":
        expected = _DIAG_FTF
        source = pd.Series([False, True, False], dtype="boolean")
    elif kind == "categorical":
        source = pd.Series(pd.Categorical([0, 1, 2], categories=[2, 0, 1]))
    elif kind == "sparse":
        source = pd.Series(pd.arrays.SparseArray([0, 1, 2], fill_value=0))
    else:
        # a frame's preference is its column labels (the old door read them so)
        source = pd.DataFrame([["ignored", "cells", "here"]], columns=[0, 1, 2])
    _assert_diag(source, expected)


@pytest.mark.parametrize("encoding", ["primitive", "dictionary", "run_end", "union"])
def test_preference_arrow_numeric_encodings(encoding):
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    if encoding == "primitive":
        data = pa.array([0, 1, 2], type=pa.float32())
    elif encoding == "dictionary":
        data = pa.DictionaryArray.from_arrays(pa.array([1, 2, 0]), pa.array([2, 0, 1]))
    elif encoding == "run_end":
        data = pa.RunEndEncodedArray.from_arrays(pa.array([1, 2, 3], type=pa.int16()), pa.array([0, 1, 2]))
    else:
        data = pa.UnionArray.from_dense(pa.array([0, 1, 0], type=pa.int8()), pa.array([0, 0, 1], type=pa.int32()),
                                        [pa.array([0, 2]), pa.array([1.0])])
    _assert_diag(pd.Series(pd.arrays.ArrowExtensionArray(data)), _DIAG_012)


@pytest.mark.parametrize("kind", ["none", "nullable", "nan"])
def test_preference_missing_or_nonfinite_refused_before_length(kind):
    if kind == "nullable":
        pd = pytest.importorskip("pandas")
        preference = pd.Series([pd.NA], dtype="Float64")
    elif kind == "none":
        preference = [None]
    else:
        preference = [float("nan")]
    with pytest.raises((TypeError, ValueError)) as caught:
        _model(preference).fit(np.eye(3, dtype=np.float32))
    assert "one value per sample" not in core_text(caught.value)


def test_preference_custom_iterable_refused_without_calling_it():
    called = []

    class Custom:
        def __iter__(self):
            called.append("iter")
            return iter([0, 1, 2])

        def __len__(self):
            called.append("len")
            return 3

    with pytest.raises(TypeError):
        _fit(Custom())
    assert called == []


@pytest.mark.parametrize("make", [lambda: np.float32(1), lambda: np.int64(1), lambda: np.array(1, dtype=np.float32)])
def test_preference_numpy_scalar_refused(make):
    # the old package refused a numpy scalar or 0-d array preference with TypeError (the scalar form is a Python
    # float or int)
    with pytest.raises(TypeError):
        _fit(make())
