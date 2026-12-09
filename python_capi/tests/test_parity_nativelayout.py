# SPDX-License-Identifier: Apache-2.0
"""Buffer admission, returned arrays and callback refusal at the Python boundary (audit parity-tests E, chunk 4).

Ported from the old package's tests (bindings/mojolearn/tests/, last at e8b04101e1^): what each old test asserted of
the PUBLIC behaviour, through the package under test. The old tests' Python mechanisms (the Array address context,
the storage-descriptor registry, frame inspection, the native owner registry) no longer exist and are not ported.

- test_native_array_packing_boundary.py: `Array.from_buffer` is a zero-copy view that keeps its storage alive and
  keeps a subclass; a fitted array (NMF.components_) keeps its values after the model is dropped.
- test_native_label_code_packing.py: a classifier's predictions are its labels, of the label kind it was fitted with,
  and outlive the model.
- test_native_prep_finite_connection.py: RFE over Ridge admits float32/float64, contiguous and strided targets,
  refuses a non-finite X or y in "NaN or infinity" words, and refuses a byte-swapped target exactly as Ridge's own fit.
- test_native_parallel_public_boundary.py and test_native_prep_composition_lifecycle.py: an object's Python hooks
  (`__array__`, `__iter__`, `__bool__`, `__float__`) are never executed by admission; the call is refused.

PARALLEL PLAN: every test is independent (its own estimators and inputs, no shared state, no file written), so
`pytest -n <cores>` splits them over every core."""
import gc
from array import array

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


# ---- test_native_array_packing_boundary.py::test_array_passive_subclass_keeps_borrowed_storage_and_metadata


def test_array_from_buffer_is_a_view_that_keeps_its_storage_and_subclass():
    class Passive(ml.Array):
        pass

    storage = array("i", [3, -7, 12])
    result = Passive.from_buffer(storage)
    assert type(result) is Passive
    assert result.shape == (3,)
    assert result.dtype is not None and result.ndim == 1 and result.size == 3
    assert result.tolist() == [3, -7, 12]
    storage[1] = 23  # a view: a write to the storage is seen through the Array
    assert result.tolist() == [3, 23, 12]
    expected = array("i", [3, 23, 12]).tobytes()
    del storage
    gc.collect()
    assert result.tobytes() == expected  # the Array keeps its storage alive


# ---- test_native_array_packing_boundary.py::test_nmf_output_array_keeps_native_owner_and_layout


def test_nmf_components_keep_their_values_after_the_model_is_dropped():
    x = np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1]], dtype=np.float32)
    model = ml.NMF(n_components=2, init="random", solver="cd", max_iter=2, random_state=7,
                   numeric_mode="identical").fit(x)
    result = model.components_
    view = np.asarray(result)
    assert view.shape == (2, 3)
    assert view.dtype == np.float32
    assert view.flags["C_CONTIGUOUS"]
    expected = view.tobytes()
    del model, view
    gc.collect()
    assert np.asarray(result).tobytes() == expected


# ---- test_native_label_code_packing.py::test_nearest_centroid_native_codes_pack_rebound_class_order


_CENTROID_X = np.array([[-3, -1], [-3, 1], [-1, -1], [-1, 1], [1, -1], [1, 1], [3, -1], [3, 1]], dtype=np.float32)
_QUERY = np.array([[-2, 0], [0, 0], [2, 0]], dtype=np.float32)


@pytest.mark.parametrize("classes, kind", [
    ([-(2 ** 63), 2 ** 63 - 1], "i"),
    ([False, True], "b"),
    ([-3.0, 7.0], "f"),
    (["\U0001F98A", "é"], "U"),
])
def test_nearest_centroid_predicts_its_labels_of_every_kind(classes, kind):
    # the old test rebound `classes_` by hand; the public behaviour it pinned is that predict answers the classes'
    # own values and kind (int64 extremes, bool, float, non-ASCII text), and that the answer outlives the model.
    # The query's middle row is equidistant: the first class wins, as scikit-learn's argmin does.
    labels = np.array([classes[0]] * 4 + [classes[1]] * 4)
    model = ml.NearestCentroid(priors="uniform").fit(_CENTROID_X, labels)
    result = model.predict(_QUERY)
    actual = np.asarray(result)
    assert actual.tolist() == [classes[0], classes[0], classes[1]]
    assert actual.dtype.kind == kind
    del model
    gc.collect()
    assert np.asarray(result).tolist() == [classes[0], classes[0], classes[1]]


# ---- test_native_prep_finite_connection.py


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_rfe_accepts_finite_target_storage(dtype, layout):
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / 10
    y = np.arange(8, dtype=dtype)
    if layout == "strided":
        backing = np.zeros(16, dtype=dtype)
        backing[::2] = y
        y = backing[::2]
    model = ml.RFE(ml.Ridge(), n_features_to_select=2)
    assert model.fit(x, y) is model
    assert model.n_features_in_ == 3
    assert int(np.asarray(model.get_support()).sum()) == 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("argument", ["X", "y"])
def test_rfe_preserves_nonfinite_input_refusal(dtype, argument):
    x = np.arange(24, dtype=dtype).reshape(8, 3) / 10
    y = np.arange(8, dtype=dtype)
    if argument == "X":
        x[3, 1] = np.inf
    else:
        y[3] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        ml.RFE(ml.Ridge(), n_features_to_select=2).fit(x, y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rfe_refuses_a_byte_swapped_target_as_its_estimators_fit_does(dtype):
    # RFE's target is admitted by its estimator's fit (scikit-learn's RFE leaves y to the estimator): over Ridge, RFE
    # raises exactly what Ridge.fit raises on the same byte-swapped, non-finite y.
    x = np.arange(24, dtype=np.float32).reshape(8, 3) / 10
    y = np.arange(8, dtype=dtype)
    y[3] = np.inf
    y = y.astype(y.dtype.newbyteorder(">"))
    with pytest.raises(Exception) as own:
        ml.Ridge().fit(x, y)
    with pytest.raises(Exception) as through_rfe:
        ml.RFE(ml.Ridge(), n_features_to_select=2).fit(x, y)
    assert type(through_rfe.value) is type(own.value)
    assert str(through_rfe.value) == str(own.value)


# ---- hooks are never executed (test_native_parallel_public_boundary.py, test_native_prep_composition_lifecycle.py)


class _Poison:
    def __init__(self):
        self.calls = []

    def __iter__(self):
        self.calls.append("iter")
        raise AssertionError("Python iteration hook executed")

    def __array__(self, *args, **kwargs):
        self.calls.append("array")
        raise AssertionError("Python input protocol executed")

    def __bool__(self):
        self.calls.append("bool")
        raise AssertionError("Python truth hook executed")

    def __float__(self):
        self.calls.append("float")
        raise AssertionError("Python scalar hook executed")


@pytest.mark.parametrize("argument", ["devices", "X", "sample_weight"])
def test_parallel_fit_kmeans_refuses_protocol_objects_without_executing_them(argument):
    estimator = ml.KMeans(n_clusters=2, numeric_mode="identical")
    x = np.zeros((4, 2), dtype=np.float32)
    kwargs = {"devices": (0,), "sample_weight": None}
    poison = _Poison()
    if argument == "X":
        x = poison
    else:
        kwargs[argument] = poison
    with pytest.raises((TypeError, ValueError)):
        ml.parallel_classical.fit_kmeans(estimator, x, **kwargs)
    assert poison.calls == []


@pytest.mark.parametrize("owner", ["rfe", "imputer"])
def test_composition_refuses_an_array_protocol_input_without_calling_it(owner):
    calls = []

    class Input:
        def __array__(self, *args, **kwargs):
            calls.append("array")
            return np.ones((4, 3), np.float32)

    model = ml.RFE(ml.Ridge()) if owner == "rfe" else ml.IterativeImputer(max_iter=1)
    with pytest.raises(TypeError):
        model.fit(Input(), np.arange(4, dtype=np.float32))
    assert calls == []


def test_get_support_refuses_an_object_flag_without_its_truth_hook():
    calls = []

    class Flag:
        def __bool__(self):
            calls.append("bool")
            return True

    x = np.arange(32, dtype=np.float32).reshape(8, 4) / 32
    model = ml.RFE(ml.Ridge(alpha=1), n_features_to_select=2).fit(x, x[:, 0])
    flag = np.empty(1, dtype=object)
    flag[0] = Flag()
    with pytest.raises(TypeError):
        model.get_support(indices=flag)
    assert calls == []
