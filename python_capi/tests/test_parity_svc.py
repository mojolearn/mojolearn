# SPDX-License-Identifier: Apache-2.0
"""SVC (one-vs-one multiclass, the polynomial and sigmoid kernels, Platt probabilities) and SVR's kernel words at the
Python boundary: what the old package's bindings/mojolearn/tests/test_svc_multiclass.py, test_svc_poly.py and
test_svc_probability.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 7):
the refusals by name with their classes, each pair machine equal to the binary solver on its rows, gamma='scale'
resolved on the whole X, scikit-learn's layout, decisions, votes, coefficients and probabilities (stored in
src/checks/native_tests/fixtures/parity_svc/sklearn.json by tools/oracle/gen_parity_svc.py), string labels and
weights, repeat calls, save and load, kernel='precomputed' equal to the linear kernel bit for bit, and
predict_proba's absence without probability=True.

The binary solver's numerics are src/svm/checks/svc_check.mojo; the probability shuffle, calibration and coupling are
src/checks/native_tests/svc_probability.mojo; exp(predict_log_proba) == predict_proba and rows summing to one are
src/checks/native_tests/parity_svc.mojo. No expected value is computed with NumPy: NumPy only lays out inputs (and the
exact integer Gram of an integer X); expected values are literals, stored fixtures or equalities of two fits.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import json
import os

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

SVC = ml.SVC
SVR = ml.SVR

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_svc", "sklearn.json")


def _case(name):
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_svc.py --write first")
    with open(_FIXTURE) as f:
        c = json.load(f)[name]
    return c, np.asarray(c["x"], np.float32), np.asarray(c["y"])


def _data(n=240, k=4, seed=5):
    """Four blobs in five dimensions (input layout only)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.5, size=(k, 5))
    y = np.arange(n) % k
    x = (centers[y] + rng.normal(size=(n, 5))).astype(np.float32)
    return x, y.astype(np.int64)


def _int_data(n=120, k=3, seed=9):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % k
    a = (rng.integers(-3, 4, size=(n, 4)) + 2 * y[:, None]).astype(np.float32)
    return a, y.astype(np.int64)


def _gram(a, b):
    """The exact linear Gram of two integer-valued matrices (input layout: integer products are exact)."""
    return (a.astype(np.int64) @ b.astype(np.int64).T).astype(np.float32)


def _b(a):
    return np.asarray(a).tobytes()


def _within(got, want, atol):
    g = np.asarray(got, np.float64).reshape(-1).tolist()
    w = np.asarray(want, np.float64).reshape(-1).tolist()
    return len(g) == len(w) and all(abs(a - b) <= atol for a, b in zip(g, w))


def _agreement(got, want):
    g = np.asarray(got).reshape(-1).tolist()
    w = np.asarray(want).reshape(-1).tolist()
    return sum(1 for a, b in zip(g, w) if a == b) / len(w)


# ---------------------------------------------------------------- multiclass

def test_break_ties_with_ovo_is_refused():
    with pytest.raises(ValueError, match="break_ties"):
        SVC(break_ties=True, decision_function_shape="ovo").fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="decision_function_shape"):
        SVC(decision_function_shape="ovx").fit([[0.0], [1.0]], [0, 1])


def test_one_class_is_refused():
    x, _ = _data(n=20)
    with pytest.raises(ValueError, match="at least two"):
        SVC().fit(x, np.zeros(20, dtype=np.int64))


def test_each_pair_is_the_binary_solver_on_its_rows():
    x, y = _data()
    m = SVC(kernel="rbf", gamma=0.1, decision_function_shape="ovo").fit(x, y)
    q = x[:50]
    ovo = np.asarray(m.decision_function(q))
    assert ovo.shape == (50, 6) and ovo.dtype == np.float32
    col = 0
    for i in range(4):  # driver-loop: over the class pairs
        for j in range(i + 1, 4):
            rows = (y == i) | (y == j)
            b = SVC(kernel="rbf", gamma=0.1).fit(x[rows], (y[rows] == j).astype(np.int64))
            ref = -np.asarray(b.decision_function(q))  # scikit-learn's orientation: a sign flip, exact
            assert _b(ref) == _b(np.ascontiguousarray(ovo[:, col])), (i, j)
            col += 1


def test_gamma_scale_is_resolved_on_the_whole_x():
    # every column has mean 0; the 24 values' squares sum to 120, so X.var() = 5 and gamma = 1 / (2 * 5) = 0.1. The
    # rows of classes 0 and 2 alone have variance 3: a pair's own rows would give another gamma
    x = np.asarray([[1, 1], [-1, -1], [1, -1], [-1, 1],
                    [3, 3], [-3, -3], [3, -3], [-3, 3],
                    [1, 3], [-1, -3], [3, -1], [-3, 1]], np.float32)
    y = np.asarray([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], np.int64)
    m = SVC(gamma="scale").fit(x, y)
    assert m._gamma == 0.1
    fixed = SVC(gamma=0.1).fit(x, y)
    assert _b(m.decision_function(x)) == _b(fixed.decision_function(x))


def test_matches_scikit_learn_layout_and_votes():
    c, x, y = _case("multiclass")
    m = SVC(kernel="rbf", gamma=0.1, tol=1e-4, decision_function_shape="ovo").fit(x, y)
    assert np.asarray(m.n_support_).tolist() == c["n_support"]
    assert list(np.asarray(m.dual_coef_).shape) == c["dual_coef_shape"]
    assert _within(m.intercept_, c["intercept"], 5e-2)
    assert _within(m.decision_function(x), c["decision_ovo"], 5e-2)
    assert _agreement(m.predict(x), c["predict"]) >= 0.99
    m.decision_function_shape = "ovr"
    assert _within(m.decision_function(x), c["decision_ovr"], 5e-2)
    t = SVC(kernel="rbf", gamma=0.1, tol=1e-4, decision_function_shape="ovr", break_ties=True).fit(x, y)
    assert _agreement(t.predict(x), c["predict_break_ties"]) >= 0.99


def test_linear_coef_matches_scikit_learn():
    c, x, y = _case("linear")
    m = SVC(kernel="linear", C=0.5, tol=1e-4).fit(x, y)
    assert _within(m.coef_, c["coef"], 5e-2)


def test_string_labels_and_weights():
    x, y = _data()
    names = np.array(["a", "b", "c", "d"])[y]
    w = 0.5 + 0.5 * (np.arange(len(y)) % 3)
    m = SVC(class_weight="balanced").fit(x, list(names))
    assert list(np.asarray(m.classes_).tolist()) == ["a", "b", "c", "d"]
    n = SVC(class_weight={0: 2.0}).fit(x, y)
    s = SVC().fit(x, y)
    s2 = SVC().fit(x, y, sample_weight=w)
    assert _b(n.dual_coef_) != _b(s.dual_coef_)
    assert _b(s2.dual_coef_) != _b(s.dual_coef_)


def test_repeat_calls_and_save_load_round_trip(tmp_path):
    x, y = _data()
    m = SVC(decision_function_shape="ovr", break_ties=True).fit(x, y)
    a = (_b(m.decision_function(x)), _b(m.predict(x)))
    assert (_b(m.decision_function(x)), _b(m.predict(x))) == a
    m2 = SVC(decision_function_shape="ovr", break_ties=True).fit(x, y)
    assert _b(m2.dual_coef_) == _b(m.dual_coef_)
    path = str(tmp_path / "svc.model")
    m.save(path)
    back = SVC.load(path)
    for name in ("dual_coef_", "support_", "support_vectors_", "intercept_", "n_support_"):  # driver-loop: fields
        assert _b(getattr(back, name)) == _b(getattr(m, name)), name
    assert _b(back.decision_function(x)) == a[0]
    assert _b(back.predict(x)) == a[1]


def test_precomputed_is_the_linear_kernel_bit_for_bit():
    a, y = _int_data()
    k = _gram(a, a)
    q = a[:30]
    kq = _gram(q, a)
    for yy in ((y > 0).astype(np.int64), y):  # driver-loop: binary and multiclass
        lin = SVC(kernel="linear", C=0.01).fit(a, yy)
        pre = SVC(kernel="precomputed", C=0.01).fit(k, yy)
        for name in ("dual_coef_", "support_", "intercept_"):  # driver-loop: fields
            assert _b(getattr(pre, name)) == _b(getattr(lin, name)), name
        assert _b(pre.decision_function(kq)) == _b(lin.decision_function(q))
        assert _b(pre.predict(kq)) == _b(lin.predict(q))
    t = (a[:, 0] - a[:, 1]).astype(np.float32)
    lin = SVR(kernel="linear", C=0.01).fit(a, t)
    pre = SVR(kernel="precomputed", C=0.01).fit(k, t)
    assert _b(pre.dual_coef_) == _b(lin.dual_coef_)
    assert _b(pre.predict(kq)) == _b(lin.predict(q))


def test_precomputed_needs_a_square_matrix():
    a, y = _int_data()
    with pytest.raises(ValueError, match="square"):
        SVC(kernel="precomputed").fit(a, y)


def test_precomputed_save_load_round_trip(tmp_path):
    a, y = _int_data()
    k = _gram(a, a)
    for at, yy in enumerate(((y > 0).astype(np.int64), y)):  # driver-loop: binary and multiclass
        m = SVC(kernel="precomputed", C=0.01).fit(k, yy)
        path = str(tmp_path / ("svc%d.model" % at))
        m.save(path)
        back = SVC.load(path)
        assert _b(back.decision_function(k)) == _b(m.decision_function(k))


# ---------------------------------------------------------------- poly and sigmoid

@pytest.mark.parametrize("kw, error, match", [
    (dict(kernel="poly", degree=2.5), TypeError, "integer"),
    (dict(kernel="poly", degree=True), TypeError, "integer"),
    (dict(kernel="poly", degree=-1), ValueError, r"\[0, 32\]"),
    (dict(kernel="poly", degree=33), ValueError, r"\[0, 32\]"),
    (dict(kernel="poly", coef0=float("inf")), ValueError, "finite"),
    (dict(kernel="polynomial"), NotImplementedError, "poly"),
    (dict(kernel="rbf", degree=2), NotImplementedError, "read only by kernel='poly'"),
    (dict(kernel="linear", coef0=1.0), NotImplementedError, "read only by kernel='poly'"),
    (dict(kernel="tanh"), NotImplementedError, "sigmoid"),
    (dict(kernel="sigmoid", coef0=float("nan")), ValueError, "finite"),
])
def test_poly_refusals_by_name(kw, error, match):
    with pytest.raises(error, match=match):
        SVC(**kw).fit([[0.0], [1.0]], [0, 1])


def test_svr_carries_poly_and_sigmoid():
    assert SVR(kernel="poly", degree=2).degree == 2
    assert SVR(kernel="sigmoid", coef0=-0.5).coef0 == -0.5
    with pytest.raises(NotImplementedError, match="poly"):
        SVR(kernel="polynomial").fit([[0.0], [1.0]], [0.0, 1.0])


def test_poly_fit_repeats_bitwise_and_tracks_sklearn():
    c, x, y = _case("poly")
    kw = dict(C=1.0, kernel="poly", degree=3, gamma=0.25, coef0=1.0, max_iter=-1)
    m = SVC(**kw).fit(x, y)
    m2 = SVC(**kw).fit(x, y)
    assert _b(m.decision_function(x)) == _b(m2.decision_function(x))
    assert _agreement(m.predict(x), c["predict"]) >= 0.97


def test_poly_save_load_keeps_coef0_and_degree(tmp_path):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(300, 4)).astype(np.float32)
    y = ((x[:, 0] * x[:, 1] + 0.5 * x[:, 2]) > 0).astype(np.float32)
    m = SVC(C=1.0, kernel="poly", degree=2, gamma=0.5, coef0=-0.75).fit(x, y)
    path = str(tmp_path / "svc_poly.model")
    m.save(path)
    back = SVC.load(path)
    assert back.kernel == "poly" and back.degree == 2 and back.coef0 == -0.75
    assert _b(back.decision_function(x)) == _b(m.decision_function(x))


# ---------------------------------------------------------------- probabilities

def test_random_state_needs_probability():
    assert SVC(random_state=1).get_params()["random_state"] == 1
    with pytest.raises(ValueError, match="random_state"):
        SVC(probability=True, random_state=-1).fit([[0.0], [1.0]], [0, 1])


def test_predict_proba_needs_probability():
    x, y = _data(n=60, k=2)
    m = SVC(kernel="rbf", gamma=0.1).fit(x, y)
    with pytest.raises(AttributeError, match=r"^This 'SVC' has no attribute 'predict_proba'$"):
        m.predict_proba(x)
    assert not hasattr(m, "predict_proba")


@pytest.mark.parametrize("k", [2, 3])
def test_probabilities_agree_with_sklearn_and_repeat(k):
    c, x, y = _case("proba%d" % k)
    m = SVC(kernel="rbf", gamma=0.1, probability=True, random_state=3).fit(x, y)
    p = np.asarray(m.predict_proba(x))
    assert p.shape == (len(x), k)
    assert np.asarray(m.predict_log_proba(x)).shape == (len(x), k)
    ref = c["proba"]
    mine = p.tolist()
    agree = sum(1 for a, b in zip(mine, ref) if a.index(max(a)) == b.index(max(b))) / len(ref)
    assert agree > 0.95
    assert _within(p, ref, 0.25)
    again = SVC(kernel="rbf", gamma=0.1, probability=True, random_state=3).fit(x, y)
    assert _b(again.predict_proba(x)) == _b(p)
    assert len(np.asarray(m.probA_).reshape(-1)) == k * (k - 1) // 2


def test_save_load_keeps_probability_bits(tmp_path):
    x, y = _data(n=180, k=3)
    m = SVC(kernel="rbf", gamma=0.1, probability=True).fit(x, y)
    path = str(tmp_path / "svc")
    m.save(path)
    back = SVC.load(path)
    assert _b(back.predict_proba(x)) == _b(m.predict_proba(x))
