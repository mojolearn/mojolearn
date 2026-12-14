# SPDX-License-Identifier: Apache-2.0
"""The Python forms of a value the adapter admits, and the ones it refuses (lane mrun-py, 2026-12-09; AGENTS.md part 5:
buffer admission and dtype refusals are Python's): Python sequences, iterators, bytes, array.array, memoryview, the
package's Array, pandas Series and nullable / categorical / sparse / Arrow-backed columns, NumPy scalars and 0-d
arrays (numeric and text), NumPy integers where an int is taken, a raw parameter object kept as given by get_params,
lists of labels, strided / Fortran / 3-D / text arrays and datetime arrays; each admitted form answers as its plain
form does, and a form the core cannot take is refused.

Successor rows: checks-a 42, 43, 97, 98, 101, 123, 132-134, 140, 146, 149-151, 160, 201, 202, 203, 205, 237, 238,
248 and checks-a run-2 C rows (affinity_preference Python iterables / Arrow / ml.Array forms, class_weight_boundary
bool / str weights and OrderedDict / defaultdict, kpca false containers); checks-fn 43 (a strided complex view).
Every compared answer is the library's own for the plain form; a literal is the old test's.

PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import math
from array import array
from collections import OrderedDict, defaultdict

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402
from mojolearn_capi import core_text  # noqa: E402

from _boundary_models import as_bytes  # noqa: E402

# ---- AffinityPropagation's preference (checks-a 202, 203, 205; run-2 C affinity_preference x3)

_SIMILARITIES = [[0.0, -4.0, -36.0], [-4.0, 0.0, -16.0], [-36.0, -16.0, 0.0]]
_DIAG_012 = [2.0, 2.5, 9.0]  # preference [0, 1, 2]
_DIAG_FTF = [2.0, 2.5, 8.0]  # preference [False, True, False]


def _ap(preference):
    return ml.AffinityPropagation(affinity="precomputed", preference=preference, damping=0.5, max_iter=1,
                                  convergence_iter=1, random_state=13, numeric_mode="identical")


def _ap_fit(preference):
    return _ap(preference).fit(np.asarray(_SIMILARITIES, dtype=np.float32))


def _assert_diag(preference, expected):
    got = [float(v) for v in list(np.asarray(_ap_fit(preference).message_diag_).ravel())[3:]]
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
        _ap(preference).fit(np.eye(3, dtype=np.float32))
    assert "one value per sample" not in core_text(caught.value)


# fix-py audit (2026-12-10): a NumPy scalar or a 0-d array is a PLAIN VALUE (the exact-type admission admits NumPy's
# own scalar types, whose conversion runs no caller's code; a 0-d array is the container of one value), so it is
# served as the Python number it holds, never refused: this test asked for a TypeError (round5: DID NOT RAISE x3)
@pytest.mark.parametrize("make,plain", [(lambda: np.float32(1), 1.0), (lambda: np.int64(1), 1),
                                        (lambda: np.array(1, dtype=np.float32), 1.0)])
def test_preference_numpy_scalar_is_its_plain_value(make, plain):
    got = np.asarray(_ap_fit(make()).message_diag_)
    want = np.asarray(_ap_fit(plain).message_diag_)
    assert np.array_equal(got, want), (got, want)


# ---- NumPy scalars, 0-d arrays and text scalars as parameters (checks-a 42, 43, 123, 140, 146)

_KM_DATA = np.array([[-1, 0], [0, 0], [1, 0], [9, 0], [10, 0], [11, 0]], dtype=np.float32)


def _kmeans(**over):
    kw = dict(n_clusters=2, init="array", init_centroids=np.array([[0, 0], [10, 0]], dtype=np.float32), n_init=1,
              max_iter=10, random_state=7, numeric_mode="identical")
    kw.update(over)
    return ml.KMeans(**kw)


@pytest.mark.parametrize("variant", ["numeric", "text", "bytes", "extended_real", "zero_dimensional", "init_code",
                                     "init_code_numpy", "oversampling_float32", "centers"])
def test_kmeans_scalar_forms_and_explicit_centers_answer_as_the_plain_values(variant):
    over = {}
    if variant == "numeric":
        over = dict(n_clusters=np.int64(2), max_iter=np.int32(10), n_init=np.int64(1), tol=np.float32(0.0001),
                    random_state=np.uint32(7), oversampling_factor=np.float64(2))
    elif variant == "text":
        over = dict(init=np.str_("array"), metric=np.str_("euclidean"), tol=np.str_("0.0001"),
                    random_state=np.str_("7"))
    elif variant == "bytes":
        over = dict(tol=np.bytes_("0.0001"), random_state=np.bytes_("7"))
    elif variant == "extended_real":
        over = dict(tol=np.longdouble(0.0001), random_state=np.longlong(7))
    elif variant == "zero_dimensional":
        over = dict(tol=np.array(0.0001), random_state=np.array(7))
    elif variant == "init_code":
        over = dict(init=2)
    elif variant == "init_code_numpy":
        # lane adopt-py: a NumPy integer is the plain value it holds (the fix-py audit's rule above), so init=np.int64(2)
        # is the code 2 as init=2 is: the starting centers of init_centroids (core schema kmeans.json read_when codes
        # [2]; both were refused 'explicit KMeans starting centers need their given, rows and columns words')
        over = dict(init=np.int64(2))
    elif variant == "oversampling_float32":
        over = dict(oversampling_factor=np.float32(2))  # (audit adopt-py: a NumPy float is the plain float it holds)
    elif variant == "centers":
        over = dict(init=np.array([[0, 0], [10, 0]], dtype=np.float32), init_centroids=None)
    model = _kmeans(**over).fit(_KM_DATA)
    assert np.asarray(model.predict(_KM_DATA)).tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("field,value,message", [
    # (lane adopt-py: init=np.int64(2) is the code 2, served: `init_code_numpy` above; it is no array to refuse as
    # "2-D" under the plain-value rule for NumPy scalars. Audit adopt-py (round 8: DID NOT RAISE): by the same rule
    # oversampling_factor=np.float32(2) is the float 2.0 it holds, served: `oversampling_float32` above. A bool is no
    # float: still refused)
    ("oversampling_factor", True, "oversampling_factor must be a float"),
])
def test_kmeans_scalar_admission_does_not_widen_a_parameters_route(field, value, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _kmeans(**{field: value}).fit(_KM_DATA)


_KDE_X = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)


@pytest.mark.parametrize("bandwidth,kernel,metric", [(np.float32(0.75), np.str_("gaussian"), np.str_("euclidean")),
                                                     (np.array(0.75), "gaussian", "euclidean")])
def test_kde_numpy_scalar_forms_answer_as_the_plain_values(bandwidth, kernel, metric):
    plain = ml.KernelDensity(bandwidth=0.75, numeric_mode="identical").fit(_KDE_X).score_samples(_KDE_X)
    model = ml.KernelDensity(bandwidth=bandwidth, kernel=kernel, metric=metric, numeric_mode="identical").fit(_KDE_X)
    assert as_bytes(model.score_samples(_KDE_X)) == as_bytes(plain)


_KPCA_DATA = np.array([[1, 2, 1], [3, 1, 2], [1, 1, 4], [2, 3, 1], [1, 2, 2], [4, 1, 1]], dtype=np.float32)


def _kpca(**options):
    settings = dict(n_components=2, kernel="linear", numeric_mode="identical")
    settings.update(options)
    return ml.KernelPCA(**settings)


@pytest.mark.parametrize("dtype", ["U", "S"])
def test_kpca_zero_dimensional_text_scalars_convert(dtype):
    model = _kpca(n_components=np.array("2", dtype=dtype), gamma=np.array("0.5", dtype=dtype),
                  degree=np.array("3", dtype=dtype), coef0=np.array("1.0", dtype=dtype),
                  kernel=np.str_("linear"), eigen_solver=np.array("auto"))
    plain = _kpca(n_components=2, gamma=0.5, degree=3, coef0=1.0).fit_transform(_KPCA_DATA)
    assert as_bytes(model.fit_transform(_KPCA_DATA)) == as_bytes(plain)


@pytest.mark.parametrize("value", [False, None, 0, "", [], (), {}, set(), np.array([0]), np.array([""])])
def test_kpca_false_containers_keep_their_truth(value):
    assert _kpca(fit_inverse_transform=value, kernel_params=value, remove_zero_eig=value).fit(_KPCA_DATA) is not None


_IF_X = np.array([[float((3 * i + 5 * j) % 2) for j in range(2)] for i in range(40)], dtype=np.float32)


@pytest.mark.parametrize("field,value,plain", [("max_samples", np.int64(16), 16), ("max_samples", np.float32(0.75), 0.75),
                                               ("n_estimators", np.int32(4), 4), ("contamination", np.float64(0.1), 0.1)])
def test_iforest_numpy_scalar_parameters_fit_as_python_scalars(field, value, plain):
    def forest(**kw):
        settings = dict(n_estimators=4, max_samples=16, random_state=5)
        settings.update(kw)
        return ml.IsolationForest(**settings).fit(_IF_X)
    assert as_bytes(forest(**{field: value}).score_samples(_IF_X)) == as_bytes(forest(**{field: plain}).score_samples(
        _IF_X))


# ---- a raw parameter object is kept as given (checks-a 98, 101, 201)


def test_get_params_keeps_a_raw_numpy_integer():
    count = np.int64(3)
    model = ml.RandomForestClassifier(n_estimators=count, max_depth=None)
    assert model.get_params()["n_estimators"] is count
    assert model.max_depth is None


@pytest.mark.parametrize("cls", ["GradientBoostingClassifier", "GradientBoostingRegressor"])
def test_feature_fraction_keeps_the_raw_float_and_refuses_false(cls):
    fraction = np.float64(.5000000000001)
    model = getattr(ml, cls)(feature_fraction=fraction)
    assert model.get_params()["feature_fraction"] is fraction
    with pytest.raises(ValueError, match="feature_fraction"):
        model.set_params(feature_fraction=False)
        model.fit([[0.0], [1.0]], [0.0, 1.0])
    model.set_params(feature_fraction=fraction)
    assert model.feature_fraction is fraction
    model.set_params(feature_fraction=.25)
    assert model.get_params()["feature_fraction"] == .25


@pytest.mark.parametrize("value", [0, np.int64(1), np.float32(0.5), np.float64(1.00000001),
                                   float(np.nextafter(0.0, 1.0)), float(np.finfo(np.float32).max)])
def test_min_child_hessian_is_read_back_as_given(value):
    model = ml.GradientBoosting(grow_policy="Lossguide", score_function="NewtonL2", min_child_hessian=value)
    assert model.min_child_hessian == float(value)
    assert model.get_params()["min_child_hessian"] == float(value)


# ---- class weights as Python mappings (checks-a run-2 C class_weight_boundary x2)

_CW_X = np.array([[-2, 1], [-1, 2], [0, 0], [1, 0], [2, 1], [3, 0], [4, 2], [5, 1]], dtype="f4")
_CW_Y = np.array([1, 1, 7, 7, 7, 7, 7, 7], dtype="i8")


def _cw_model(family, weight):
    if family == "svc":
        return ml.LinearSVC(class_weight=weight, max_iter=100, tol=1e-5)
    cls = ml.RandomForestClassifier if family == "rf" else ml.ExtraTreesClassifier
    return cls(class_weight=weight, n_estimators=3, max_depth=2, bootstrap=False, random_state=7)


@pytest.mark.parametrize("family", ["svc", "rf", "et"])
@pytest.mark.parametrize("value", [True, np.bool_(True), "2", np.str_("2")])
def test_a_class_weight_that_is_not_a_real_number_is_refused(family, value):
    with pytest.raises(ValueError, match="finite nonnegative real"):
        _cw_model(family, {7: value}).fit(_CW_X, _CW_Y)


# lane w80-r-adapter (FOLLOWUPS w64a-keys-runner): a str key is a str, as scikit-learn's `class_weight[c]` lookup reads
# it: '7' names no int class 7, so {'7': 0.25} on labels 1 / 7 leaves both unweighted while a key names none, its
# absent-key refusal. Only an R named list's names (the core's SCHEMA_DICT_NAMES mark) are read as the numbers they
# spell. Fail-proof: read every text key as the number it spells (lane w64-r-classweight's rule): this fit then runs.
@pytest.mark.parametrize("family", ["svc", "rf", "et"])
@pytest.mark.parametrize("key", ["7", "7.0"])
def test_a_str_key_names_no_int_class(family, key):
    with pytest.raises(ValueError, match=r"The classes, \[1, 7\], are not in class_weight"):
        _cw_model(family, {key: 0.25}).fit(_CW_X, _CW_Y)


@pytest.mark.parametrize("family", ["rf", "et"])
@pytest.mark.parametrize("mapping", [OrderedDict, defaultdict])
def test_mapping_types_keep_the_missing_class_default(family, mapping):
    weight = mapping(float, {7: 0.25}) if mapping is defaultdict else mapping([(7, 0.25)])
    actual = _cw_model(family, weight).fit(_CW_X, _CW_Y)
    rows = np.array([1, 1, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype="f4")
    expected = _cw_model(family, None).fit(_CW_X, _CW_Y, sample_weight=rows)
    assert as_bytes(actual.predict_proba(_CW_X)) == as_bytes(expected.predict_proba(_CW_X))
    assert list(weight.items()) == [(7, 0.25)]  # the caller's mapping is not changed


# ---- NumPy integers where an int is taken (checks-a 237, 238, 248)

_GS_X = np.array([[((5 * i + 3 * j) % 13) / 13.0 for j in range(3)] for i in range(30)], dtype=np.float32)
_GS_Y = np.array([float((i * 7) % 11) / 11.0 for i in range(30)], dtype=np.float32)


def _grid(cv):
    return ml.GridSearchCV(ml.Ridge(), {"alpha": [0.5, 1.0]}, cv=cv, scoring="r2")


def test_a_numpy_integer_cv_scores_as_its_int():
    want = _grid(2).fit(_GS_X, _GS_Y).cv_results_["mean_test_score"]
    got = _grid(np.int64(2)).fit(_GS_X, _GS_Y).cv_results_["mean_test_score"]
    assert as_bytes(got) == as_bytes(want)


def test_a_numpy_integer_cv_below_two_is_the_kfold_refusal():
    with pytest.raises(ValueError, match="got n_splits=1."):
        _grid(np.int64(1)).fit(_GS_X, _GS_Y)


@pytest.mark.parametrize("state", [np.int64(7), 2 ** 60 + 3])
def test_randomized_search_takes_its_seed_as_given(state):
    X = _GS_X[:16]
    y = np.arange(16) % 2
    draws = {"n_neighbors": [1, 2, 3, 4, 5]}

    def search():
        return ml.RandomizedSearchCV(ml.KNeighborsClassifier(), draws, n_iter=3, random_state=state, cv=2).fit(X, y)

    first, again = search(), search()
    assert list(first.cv_results_["params"]) == list(again.cv_results_["params"])
    assert len(first.cv_results_["params"]) == 3


# ---- the numeric profile's name is a str (checks-a 160)


@pytest.mark.parametrize("bad", [1, 1.0, b"fp32_v1", ("fp32_v1",)])
def test_a_profile_name_that_is_not_a_str_is_a_type_error_and_changes_nothing(bad):
    before = ml.numeric_profile()
    with pytest.raises(TypeError):
        ml.set_numeric_profile(bad)
    assert ml.numeric_profile() == before


# ---- labels in every Python form (checks-a 97, 149, 150, 151)

_LABEL_CASES = {
    "f32 two classes": np.array([float((7 * i) % 2) for i in range(1000)], np.float32),
    "f32 minus zero first": np.array([-0.0, 0.0, 1.0, -0.0], np.float32),
    "f64 halves": np.array([((13 * i) % 100 - 50) * 0.5 for i in range(5000)], np.float64),
    "i32 signed": np.array([(5 * i) % 6 - 3 for i in range(777)], np.int32),
    "i64 beyond float precision": np.array([2**60 + 1, 2**60, 5, -7, 2**60 + 1], np.int64),
    "u8": np.array([(11 * i) % 255 for i in range(3000)], np.uint8),
    "u32": np.array([(2654435761 * i) % (2**32 - 1) for i in range(3000)], np.uint32),
    "bool": np.array([(3 * i) % 2 == 0 for i in range(100)], bool),
    "bool one class": np.ones(10, bool),
    "one class": np.full(10, 3.5, np.float32),
    "int16 widened": np.array([(7 * i) % 18 - 9 for i in range(100)], np.int16),
    "descending": np.arange(100, 0, -1).astype(np.int64),
    "strided view": np.array([(5 * i) % 3 for i in range(200)], np.int32)[::2],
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


@pytest.mark.parametrize("name", sorted(_LABEL_CASES))
def test_label_encoder_follows_the_order_rule_in_every_form(name):
    y = _LABEL_CASES[name]
    enc = ml.LabelEncoder().fit(y)
    classes = _values(np.asarray(enc.classes_))
    codes = _values(np.asarray(enc.transform(y)))
    assert len(set(classes)) == len(classes)
    assert all(a < b for a, b in zip(classes, classes[1:]))  # ascending, distinct
    assert [classes[c] for c in codes] == _values(np.asarray(y))
    if name == "f32 minus zero first":
        assert len(classes) == 2 and math.copysign(1.0, classes[0]) == -1.0  # the first zero seen is the class


@pytest.mark.parametrize("y", [[float("nan"), 1.0], [], np.zeros(0, np.float32),
                               np.array([1.0, float("nan")], np.float32)])
def test_label_encoder_refuses_mixed_missing_and_empty_forms(y):
    with pytest.raises(ValueError):
        ml.LabelEncoder().fit(y)


# adapters-a-owed (decided): a LIST of mixed types is the text labels numpy lays it out as, as scikit-learn reads it;
# an OBJECT array of mixed types, or None among labels, is refused by the core in np.unique's words
# (capi/mojolearn_core.h MOJOLEARN_TEXT_MIXED / MOJOLEARN_TEXT_NA), never by the adapter
@pytest.mark.parametrize("y, want", [([1, "a"], ["1", "a"]), (["b", 2, "b"], ["2", "b"]), ((True, "x"), ["True", "x"])])
def test_label_encoder_reads_a_mixed_list_as_numpys_text(y, want):
    enc = ml.LabelEncoder().fit(y)
    assert _values(np.asarray(enc.classes_)) == want


# (w5-python: [None, 1] holds no str, so no comparison with a str is made: the core names the kinds it holds, as
# scikit-learn's encoders do ("uniformly strings or numbers. Got ['NoneType', 'int']"); was expected to name a str)
@pytest.mark.parametrize("y, words", [
    (np.array([1, "a"], dtype=object), "'<' not supported between instances of 'int' and 'str'"),
    (np.array(["a", 2.5], dtype=object), "'<' not supported between instances of 'float' and 'str'"),
    ([None, 1], "text labels hold no str: every value is 'NoneType', 'int'"),
    (["a", None], "'<' not supported between instances of 'NoneType' and 'str'")])
def test_label_encoder_refuses_mixed_objects_in_the_cores_words(y, words):
    with pytest.raises(TypeError, match=words):
        ml.LabelEncoder().fit(y)


def test_confusion_matrix_over_a_string_union_and_mixed_kinds():
    cm = np.asarray(ml.metrics.confusion_matrix(["b", "a", "b"], ["c", "a", "a"]))
    assert cm.tolist() == [[1, 0, 0], [1, 0, 1], [0, 0, 0]]  # the union a, b, c
    with pytest.raises(TypeError):
        ml.metrics.confusion_matrix([1, 2], ["a", "b"])
    with pytest.raises(ValueError):
        ml.metrics.confusion_matrix([1, 2], [1])


def test_a_list_of_labels_fits_as_the_array_of_them():
    X = np.array([[((7 * i + 3 * j) % 19) / 19.0 - 0.5 for j in range(16)] for i in range(400)], dtype=np.float32)
    y = (X[:, 3] > 0).astype(np.int64)
    array_model = ml.RandomForestClassifier(n_estimators=2, max_depth=4, random_state=7).fit(X, y)
    list_model = ml.RandomForestClassifier(n_estimators=2, max_depth=4, random_state=7).fit(X, y.tolist())
    assert as_bytes(list_model.predict_proba(X)) == as_bytes(array_model.predict_proba(X))


# ---- array layouts and kinds (checks-a 132, 133, 134; checks-fn 43)


@pytest.mark.parametrize("make", [
    lambda: np.arange(600, dtype=np.int64).reshape(200, 3),
    lambda: np.arange(2400, dtype=np.float64).reshape(200, 3, 4),
    lambda: np.arange(1200, dtype=np.int16).reshape(400, 3)[::2],
    lambda: np.asfortranarray(np.arange(600, dtype=np.int32).reshape(200, 3)),
    lambda: np.array(["a%d" % i for i in range(200)]),
], ids=["int64", "3-D float64", "strided int16", "Fortran int32", "text"])
@pytest.mark.parametrize("replace", [True, False])
def test_resample_keeps_the_rows_and_dtype_of_every_layout(make, replace):
    x = make()
    out, idx = ml.resample.resample(x, np.arange(len(x), dtype=np.int64), replace=replace, n_samples=150,
                                    random_state=11)
    rows = np.asarray(idx).astype(np.int64)
    assert np.asarray(out).dtype == x.dtype
    assert np.array_equal(np.asarray(out), x[rows])


def test_resample_of_a_python_list_is_a_list_of_the_same_objects():
    seq = [("item", i) for i in range(50)]
    out, idx = ml.resample.resample(seq, np.arange(50, dtype=np.int64), n_samples=40, random_state=2)
    assert type(out) is list
    rows = np.asarray(idx).astype(np.int64)
    assert all(out[i] is seq[int(r)] for i, r in enumerate(rows))


def test_resample_of_a_mixed_dtype_frame_is_its_rows():
    pd = pytest.importorskip("pandas")
    n = 120
    df = pd.DataFrame({"i8": np.arange(n, dtype=np.int8), "i32": np.arange(n, dtype=np.int32) * 3,
                       "u16": np.arange(n, dtype=np.uint16), "f32": np.linspace(-1, 1, n, dtype=np.float32),
                       "f64": np.linspace(0, 5, n), "b": (np.arange(n) % 3 == 0)})
    out, idx = ml.resample.resample(df, np.arange(n, dtype=np.int64), n_samples=90, random_state=4)
    expect = df.iloc[np.asarray(idx).astype(np.int64)].to_numpy()
    got = np.asarray(out)
    assert got.dtype == expect.dtype and got.shape == expect.shape
    for g, e in zip(got.ravel(), expect.ravel()):
        assert type(g) is type(e) and g == e


def test_resample_of_one_array_is_that_array_and_of_none_is_none():
    # scikit-learn's resample(*arrays): one array answers its resampled rows themselves, not a list of one (lane
    # core11 "one_item_itself", answered by the core); two arrays a list in their order (the same rows)
    x = np.arange(40, dtype=np.float64).reshape(20, 2)
    one = ml.resample.resample(x, n_samples=7, random_state=3)
    assert isinstance(one, np.ndarray) and one.shape == (7, 2) and one.dtype == x.dtype
    pair = ml.resample.resample(x, x[:, 0].copy(), n_samples=7, random_state=3)
    assert type(pair) is list and len(pair) == 2
    assert np.array_equal(np.asarray(pair[0]), one) and np.array_equal(np.asarray(pair[1]), one[:, 0])
    assert type(ml.resample.resample([1, 2, 3], n_samples=2, random_state=0)) is list  # a list given: a list back
    assert ml.resample.resample(n_samples=2) is None


@pytest.mark.parametrize("dtype", ["datetime64[s]", "timedelta64[ns]"])
def test_resample_keeps_datetime_and_timedelta_arrays(dtype):
    n = 12
    x = np.arange(n).astype(dtype)
    out, idx = ml.resample.resample(x, np.arange(n, dtype=np.int64), n_samples=n, random_state=8, replace=False)
    assert np.asarray(out).dtype == x.dtype
    assert np.asarray(out).tobytes() == x[np.asarray(idx).astype(np.int64)].tobytes()


@pytest.mark.parametrize("layout", ["contiguous", "strided", "fortran"])
def test_a_strided_or_fortran_input_answers_as_its_contiguous_copy(layout):
    base = np.array([[((3 * i + j) % 11) / 10.0 for j in range(4)] for i in range(24)], dtype=np.float32)
    y = np.array([float(i % 3) for i in range(24)], dtype=np.float32)
    if layout == "strided":
        wide = np.zeros((24, 8), dtype=np.float32)
        wide[:, ::2] = base
        x = wide[:, ::2]
    elif layout == "fortran":
        x = np.asfortranarray(base)
    else:
        x = base
    want = ml.Ridge(alpha=1.0).fit(base, y).predict(base)
    assert as_bytes(ml.Ridge(alpha=1.0).fit(x, y).predict(x)) == as_bytes(want)


# ---- pyarrow and Polars containers (lane caps2-adapt, item 1; the old package's test_dataframe_boundary.py at
# 216b2387dc): a table or column given as X, y, sample_weight or a function's array is handed to the core as its Arrow
# pieces by pointer, and answers as the NumPy array of the same values does.

def _arrow_x(rows=40, cols=4):
    return np.array([[((7 * i + 3 * j) % 13) / 4.0 - 1.5 for j in range(cols)] for i in range(rows)], dtype=np.float32)


def _arrow_y(rows=40):
    return np.array([((5 * i) % 11) / 3.0 for i in range(rows)], dtype=np.float32)


def _arrow_table(kind, x):
    names = ["f%d" % j for j in range(x.shape[1])]
    cols = np.ascontiguousarray(x.T)
    if kind == "pa_table":
        pa = pytest.importorskip("pyarrow")
        return pa.table({n: cols[j] for j, n in enumerate(names)})
    if kind == "pa_batch":
        pa = pytest.importorskip("pyarrow")
        return pa.record_batch([pa.array(cols[j]) for j in range(x.shape[1])], names=names)
    pl = pytest.importorskip("polars")
    return pl.DataFrame({n: cols[j] for j, n in enumerate(names)})


def _arrow_column(kind, v):
    if kind == "pa_chunked":
        pa = pytest.importorskip("pyarrow")
        return pa.chunked_array([v[:15], v[15:]])
    if kind == "pa_array":
        pa = pytest.importorskip("pyarrow")
        return pa.array(v)
    pl = pytest.importorskip("polars")
    return pl.Series("v", v)


@pytest.mark.parametrize("kind", ["pa_table", "pa_batch", "pl_frame"])
def test_an_arrow_or_polars_table_x_answers_as_its_array(kind):
    x, y = _arrow_x(), _arrow_y()
    frame = _arrow_table(kind, x)
    want = ml.Ridge(alpha=1.0).fit(x, y)
    got = ml.Ridge(alpha=1.0).fit(frame, y)
    assert as_bytes(got.coef_) == as_bytes(want.coef_)
    assert as_bytes(got.predict(frame)) == as_bytes(want.predict(x))


@pytest.mark.parametrize("kind", ["pa_chunked", "pa_array", "pl_series"])
def test_an_arrow_or_polars_target_and_weight_answer_as_their_arrays(kind):
    x, y = _arrow_x(), _arrow_y()
    w = np.array([0.5 + (i % 4) / 2.0 for i in range(x.shape[0])], dtype=np.float32)
    want = ml.Ridge(alpha=1.0).fit(x, y, sample_weight=w)
    got = ml.Ridge(alpha=1.0).fit(x, _arrow_column(kind, y), sample_weight=_arrow_column(kind, w))
    assert as_bytes(got.coef_) == as_bytes(want.coef_)


@pytest.mark.parametrize("kind", ["pa_chunked", "pl_series"])
def test_an_arrow_or_polars_column_of_class_labels_fits_a_classifier(kind):
    x = _arrow_x()
    labels = (np.arange(x.shape[0]) % 3).astype(np.int64)
    model = ml.LogisticRegression(max_iter=50).fit(x, _arrow_column(kind, labels))
    want = ml.LogisticRegression(max_iter=50).fit(x, labels)
    assert list(model.classes_) == list(want.classes_)
    assert as_bytes(model.predict_proba(x)) == as_bytes(want.predict_proba(x))


@pytest.mark.parametrize("kind", ["pa_chunked", "pa_array", "pl_series"])
def test_a_functions_arrow_or_polars_arrays_answer_as_their_arrays(kind):
    y_true = np.array([0, 1, 1, 0, 1, 2] * 5, dtype=np.int64)
    y_pred = np.array([0, 1, 0, 0, 1, 2] * 5, dtype=np.int64)
    want = ml.metrics.accuracy_score(y_true, y_pred)
    assert ml.metrics.accuracy_score(_arrow_column(kind, y_true), _arrow_column(kind, y_pred)) == want


@pytest.mark.parametrize("kind", ["pa_chunked", "pa_array", "pl_series"])
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_a_fit_output_given_an_arrow_or_polars_y_answers_as_given_its_array(kind, dtype):
    # lane arrow-y: a fit that answers an output (fit_transform) sizes it from y's dtype word before the fit; a table y's
    # word is the one mojolearn_member_y_word answers (the raw table word is refused by the sizing entries)
    rng = np.random.default_rng(3)
    x = rng.integers(0, 6, (40, 3)).astype(np.float32)
    y = (np.arange(40) % 2).astype(dtype)
    want = ml.TargetEncoder().fit_transform(x, y)
    got = ml.TargetEncoder().fit_transform(x, _arrow_column(kind, y))
    assert got.dtype == want.dtype and got.shape == want.shape
    assert as_bytes(got) == as_bytes(want)


def test_an_arrow_integer_null_in_y_is_refused_and_a_float_null_is_a_nan():
    pa = pytest.importorskip("pyarrow")
    x = _arrow_x(rows=4, cols=2)
    with pytest.raises((ValueError, TypeError)):
        ml.Ridge().fit(x, pa.array([1, None, 3, 4], type=pa.int64()))
    with pytest.raises(ValueError):
        ml.Ridge().fit(x, pa.array([1.0, None, 3.0, 4.0], type=pa.float64()))  # NaN in y: the finiteness refusal


def test_an_arrow_text_or_dictionary_y_is_refused_in_words():
    pa = pytest.importorskip("pyarrow")
    x = _arrow_x(rows=4, cols=2)
    with pytest.raises(TypeError, match="Arrow"):
        ml.Ridge().fit(x, pa.array([1, 2, 1, 2]).dictionary_encode())


@pytest.mark.parametrize("form", ["category", "object"])
def test_a_pandas_column_of_numbers_as_category_or_object_answers_as_its_numbers(form):
    # lane caps2-adapt (item 2): such a column goes to the core as the table column it is (CODES / CELLS) and is read as
    # its numbers by every family; the frame answers as its float32 array does
    pd = pytest.importorskip("pandas")
    x, y = _arrow_x(), _arrow_y()
    codes = np.array([i % 4 for i in range(x.shape[0])], dtype=np.int64)
    plain = x.copy()
    plain[:, 0] = codes
    frame = pd.DataFrame({"c": pd.Series(codes).astype(form), "f1": x[:, 1], "f2": x[:, 2], "f3": x[:, 3]})
    want = ml.Ridge(alpha=1.0).fit(plain, y)
    got = ml.Ridge(alpha=1.0).fit(frame, y)
    assert as_bytes(got.coef_) == as_bytes(want.coef_)
