# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the preprocessing boundary rows of the old test_prep_boundary.py
(bindings/mojolearn/tests/ at e8b04101e1^): LabelBinarizer's binary inverse refusing three columns; StandardScaler's
NaN-free fit equal to its partial_fit, with an int n_samples_seen_; copy=False writing in place (a float64 input
converted, not written); inf refused and NaN allowed; save / load keeping the per-feature counts; RFE over a
GradientBoosting member refusing fit parameters in the member's own words. The statistics against scikit-learn are
native (src/checks/native_tests/prep_scaler_options.mojo, prep_label_binarizer_inverse_window.mojo). Relations only:
every expected value is another call of the library (no NumPy reference).

PARALLEL PLAN: independent tests (own estimators; the save test writes only under its own tmp_path):
`pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _data(seed=3, n=257, d=5, nan_every=7):
    rng = np.random.default_rng(seed)
    X = (rng.normal(size=(n, d)) * [1, 10, 0.1, 3, 100] + [0, 5, -2, 0, 1000]).astype(np.float32)[:, :d]
    X[:, 3] = 2.5
    Xn = X.copy()
    Xn[::nan_every, 0] = np.nan
    Xn[1::nan_every + 4, 2] = np.nan
    return X, Xn


def _b(a):
    return np.asarray(a, dtype=np.float32).tobytes()


def test_binary_label_binarizer_inverse_rejects_three_columns():
    model = ml.LabelBinarizer().fit([3, 7])
    with pytest.raises(ValueError):
        model.inverse_transform(np.zeros((2, 3), dtype=np.float32))


def test_standard_nan_free_fit_is_its_partial_fit():
    X, _ = _data()
    a = ml.StandardScaler().fit(X)
    assert isinstance(a.n_samples_seen_, int) and a.n_samples_seen_ == X.shape[0]
    b = ml.StandardScaler().partial_fit(X)
    for name in ("mean_", "var_", "scale_"):
        assert _b(getattr(a, name)) == _b(getattr(b, name)), name
    assert b.n_samples_seen_ == a.n_samples_seen_


def test_copy_false_writes_in_place():
    X, Xn = _data()
    for cls in ("StandardScaler", "MinMaxScaler"):
        est = getattr(ml, cls)(copy=False).fit(X)
        expect = np.asarray(getattr(ml, cls)().fit(X).transform(X))
        buf = X.copy()
        out = est.transform(buf)
        assert out is buf and _b(buf) == _b(expect)
        bufn = Xn.copy()
        outn = est.transform(bufn)
        assert outn is bufn and np.array_equal(np.isnan(bufn), np.isnan(Xn))
    X64 = X.astype(np.float64)
    before = X64.copy()
    s = ml.StandardScaler(copy=False).fit(X)
    out64 = s.transform(X64)
    assert out64 is not X64 and np.array_equal(X64, before)
    assert _b(out64) == _b(ml.StandardScaler().fit(X).transform(X))
    buf = X.copy()
    s.transform(buf, copy=True)
    assert _b(buf) == _b(X)


def test_inf_refused_nan_allowed():
    X, Xn = _data()
    Xi = X.copy()
    Xi[3, 1] = np.inf
    for cls in ("StandardScaler", "MinMaxScaler"):
        with pytest.raises(ValueError):
            getattr(ml, cls)().fit(Xi)
        assert getattr(ml, cls)().fit(Xn) is not None
    with pytest.raises(ValueError):
        ml.StandardScaler().fit(X).transform(Xi)
    with pytest.raises(ValueError):
        ml.StandardScaler().fit(X, sample_weight=np.full(X.shape[0], np.nan, np.float32))


def test_save_load_vector_counts(tmp_path):
    _, Xn = _data()
    w = np.random.default_rng(1).uniform(0.5, 2, size=Xn.shape[0]).astype(np.float32)
    for i, est in enumerate((ml.StandardScaler().fit(Xn), ml.StandardScaler().fit(Xn, sample_weight=w),
                             ml.StandardScaler().fit(np.nan_to_num(Xn), sample_weight=w))):
        path = tmp_path / ("s%d" % i)
        est.save(path)
        back = ml.StandardScaler.load(path)
        assert np.array_equal(np.asarray(back.n_samples_seen_), np.asarray(est.n_samples_seen_))
        assert type(back.n_samples_seen_) is type(est.n_samples_seen_)
        assert _b(back.transform(Xn)) == _b(est.transform(Xn))


def _rfe_data(seed=3, n=160, d=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    return X, (np.arange(n) % 7).astype(np.float32)


def _words(fit):
    with pytest.raises(Exception) as caught:
        fit()
    return "%s: %s" % (type(caught.value).__name__, ml.core_text(caught.value))


@pytest.mark.parametrize("params", [
    {"eval_set": [(np.zeros((4, 5), np.float32), np.zeros(4, np.float32))] * 2},
    {"eval_set": (np.zeros((4, 4), np.float32), np.zeros(4, np.float32))},
    {"eval_set": (np.zeros((4, 5), np.float32), np.zeros(3, np.float32))},
    {"pairs_weight": [1.0]},
    {"subgroup_id": np.zeros(160)},
    {"pairs": [[0, 1]], "group_id": np.zeros(160)},
    {"bogus": 1},
])
def test_rfe_booster_fit_parameter_refusals_are_the_members_words(params):
    X, y = _rfe_data()
    ours = _words(lambda: ml.RFE(ml.GradientBoosting(n_estimators=4), n_features_to_select=5).fit(X, y, **params))
    own = _words(lambda: ml.GradientBoosting(n_estimators=4).fit(X, y, **params))
    assert ours == own
