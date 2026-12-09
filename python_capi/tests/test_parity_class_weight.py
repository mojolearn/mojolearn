# SPDX-License-Identifier: Apache-2.0
"""`class_weight` at the Python boundary of LinearSVC, RandomForestClassifier and ExtraTreesClassifier: what the old
package's bindings/mojolearn/tests/test_class_weight_boundary.py, test_class_weight_native_plan_boundary.py and
test_rf_class_weight.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 2).

The row words a class-weighted fit receives (balanced, partial and unit, the Float32 publication, the value-range
refusals and their order) are the native check src/checks/native_tests/class_weight_plan.mojo; here what Python adds:
the dictionary's key and value admission and its refusals in scikit-learn's words, mapping types, a key whose
equality is never run, and the public fit equalities the old tests compared (unit weights take the unweighted fit;
other weights are the fit with the same per-row sample_weight). The old tests' provider table, labels bridge and
legacy entry seams were mechanisms of the old package (gone with it). Expected values are literals or the other fit's
own output. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
from collections import OrderedDict, defaultdict
from pathlib import PurePosixPath

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _model(family, weight):
    if family == "svc":
        return ml.LinearSVC(class_weight=weight, max_iter=100, tol=1e-5)
    cls = ml.RandomForestClassifier if family == "rf" else ml.ExtraTreesClassifier
    return cls(class_weight=weight, n_estimators=3, max_depth=2, bootstrap=False, random_state=7)


def _data():
    return (np.array([[-2, 1], [-1, 2], [0, 0], [1, 0], [2, 1], [3, 0], [4, 2], [5, 1]], dtype="f4"),
            np.array([1, 1, 7, 7, 7, 7, 7, 7], dtype="i8"))


@pytest.mark.parametrize("family", ["svc", "rf", "et"])
def test_unknown_key_precedes_weight_range(family):
    x, y = _data()
    # scikit-learn's words (sklearn/utils/class_weight.py), naming y's unweighted classes
    with pytest.raises(ValueError, match=r"^The classes, \[1, 7\], are not in class_weight$"):
        _model(family, {9: -1}).fit(x, y)


@pytest.mark.parametrize("family", ["svc", "rf", "et"])
@pytest.mark.parametrize("value", [True, np.bool_(True), "2", np.str_("2")])
def test_a_weight_that_is_not_a_real_number_is_refused(family, value):
    x, y = _data()
    with pytest.raises(ValueError, match="finite nonnegative real"):
        _model(family, {7: value}).fit(x, y)


@pytest.mark.parametrize("family", ["rf", "et"])
@pytest.mark.parametrize("mapping", [OrderedDict, defaultdict])
def test_mapping_types_keep_the_missing_class_default(family, mapping):
    weight = mapping(float, {7: 0.25}) if mapping is defaultdict else mapping([(7, 0.25)])
    x, y = _data()
    actual = _model(family, weight).fit(x, y)
    rows = np.array([1, 1, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype="f4")
    expected = _model(family, None).fit(x, y, sample_weight=rows)
    np.testing.assert_array_equal(np.asarray(actual.predict_proba(x)), np.asarray(expected.predict_proba(x)))
    assert list(weight.items()) == [(7, 0.25)]


@pytest.mark.parametrize("family", ["rf", "et"])
def test_a_path_key_is_refused_without_running_its_equality(family, monkeypatch):
    # Force a hash collision with an integer label so that a membership test would run the key's __eq__.
    key = PurePosixPath("class-weight-key")
    original_hash = PurePosixPath.__hash__
    original_equal = PurePosixPath.__eq__
    calls = []

    def path_hash(self):
        return hash(1) if self is key else original_hash(self)

    def path_equal(self, other):
        if self is key:
            calls.append("eq")
            raise AssertionError("path equality executed")
        return original_equal(self, other)

    monkeypatch.setattr(PurePosixPath, "__hash__", path_hash)
    weight = {key: 0.5}
    monkeypatch.setattr(PurePosixPath, "__eq__", path_equal)
    x, y = _data()
    with pytest.raises(TypeError):
        _model(family, weight).fit(x, y)
    assert calls == []


def test_one_class_unknown_key_and_value_refusals():
    x = np.array([[0.0], [1.0]], dtype="f4")
    y = np.array([1, 1], dtype="i8")
    with pytest.raises(ValueError, match=r"^The classes, \[1\], are not in class_weight$"):
        _model("rf", {2: -1}).fit(x, y)
    with pytest.raises(TypeError):
        _model("rf", {2: object()}).fit(x, y)
    with pytest.raises(ValueError, match="finite nonnegative real"):
        _model("rf", {1: True}).fit(x, y)


def test_a_float_key_names_the_integer_class():
    # {7: 0.5, 1.0: 2}: the float key 1.0 is the class 1
    x, y = _data()
    actual = _model("rf", {7: 0.5, 1.0: 2}).fit(x, y)
    rows = np.array([2, 2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype="f4")
    expected = _model("rf", None).fit(x, y, sample_weight=rows)
    np.testing.assert_array_equal(np.asarray(actual.predict_proba(x)), np.asarray(expected.predict_proba(x)))


def test_an_integer_key_beyond_float64_names_its_class():
    # the old labels bridge admitted any Python int as a label and a key (1 << 16000 as a class)
    huge = 1 << 16000
    x = np.array([[0.0], [1.0], [2.0]], dtype="f4")
    y = np.array([huge, 1, huge], dtype=object)
    actual = _model("rf", {huge: 0.5, 1: 2}).fit(x, y)
    expected = _model("rf", None).fit(x, y, sample_weight=np.array([0.5, 2.0, 0.5], dtype="f4"))
    np.testing.assert_array_equal(np.asarray(actual.predict_proba(x)), np.asarray(expected.predict_proba(x)))


# ---------------------------------------------------------------- the public fit equalities (test_rf_class_weight.py)


def _rf_data(balanced):
    rng = np.random.default_rng(0)
    x = rng.random((40, 4), dtype=np.float32)
    y = np.where(np.arange(40) % 2 == 0, "a", "b") if balanced else np.where(x[:, 0] > 0.3, "a", "b")
    return x, y


def _proba(x, y, **kw):
    weights = kw.pop("sample_weight", None)
    model = ml.RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0, **kw)
    return np.asarray(model.fit(x, y, sample_weight=weights).predict_proba(x)).view(np.uint32)


@pytest.mark.parametrize("value", [None, {}, {"a": 1, "b": 1}, "balanced"])
def test_unit_weights_take_the_unweighted_fit(value):
    x, y = _rf_data(balanced=True)
    np.testing.assert_array_equal(_proba(x, y, class_weight=value), _proba(x, y))


def test_fit_dispatch():
    """Unit class weights take the unweighted fit; other class weights are the per-row weights a `sample_weight` of
    the same values gives."""
    x, y = _rf_data(balanced=False)
    plain = _proba(x, y)
    for value in [None, {"a": 1}]:
        np.testing.assert_array_equal(_proba(x, y, class_weight=value), plain)
    rows = np.where(y == "a", 2.0, 1.0).astype(np.float32)
    np.testing.assert_array_equal(_proba(x, y, class_weight={"a": 2}), _proba(x, y, sample_weight=rows))
