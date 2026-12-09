# SPDX-License-Identifier: Apache-2.0
"""The scorecard and inference functions (woe_binning, woe_transform, select_features_by_iv, scorecard_points,
scorecard_score, population_stability_index, characteristic_stability_index, ks_2samp, scorecard_ks,
logistic_inference) at the Python boundary: what the old package's bindings/mojolearn/tests/test_scorecard.py (last at
e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 8): the input forms, each unsupported
reference parameter refused in words with its exception class, the returned objects (keys, status words, shapes,
dtypes, the KS tuple form, the logit results' methods) and the stored hand values the old test asserted. The bodies'
exact checks are the native check src/checks/native_tests/x_prep_scorecard_check.mojo. No reference answer is
computed: NumPy lays out inputs only. PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

mojolearn = ml


def _twelve():
    x = np.arange(1, 13, dtype=np.float32).reshape(-1, 1)
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0])
    return x, y


def _fixture(n=400, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.int64)
    return X, y


def test_woe_binning_by_hand():
    x, y = _twelve()
    bn = mojolearn.woe_binning(x, y, prebinning_method="quantile", max_n_prebins=3, monotonic_trend="ascending",
                               min_prebin_size=0.05)
    assert int(bn["n_bins"][0]) == 3
    assert bn["status"] == ["OPTIMAL"] and bn["monotonic_trend"] == ["ascending"]
    np.testing.assert_allclose(np.asarray(bn["splits"][0]), [14 / 3, 25 / 3], rtol=1e-6)
    assert np.asarray(bn["count"])[0, :3].tolist() == [4, 4, 4]
    assert np.asarray(bn["event"])[0, :3].tolist() == [1, 2, 3]
    assert math.isclose(float(np.asarray(bn["total_iv"])[0]), 2 * math.log(3) / 3, rel_tol=1e-5)
    rows = bn["max_n_bins"] + 3
    assert np.asarray(bn["woe"]).shape == (1, rows)


def test_woe_binning_infeasible_and_trend():
    x, y = _twelve()
    one = mojolearn.woe_binning(x, y, prebinning_method="quantile", max_n_prebins=3, monotonic_trend="descending")
    assert int(one["n_bins"][0]) == 1 and one["status"] == ["OPTIMAL"]
    bad = mojolearn.woe_binning(x, y, prebinning_method="quantile", max_n_prebins=3, monotonic_trend="descending",
                                min_n_bins=2)
    assert bad["status"] == ["INFEASIBLE"]


def test_woe_binning_missing_special_categorical():
    X, y = _fixture()
    X[::17, 1] = np.nan
    X[::29, 2] = -9.0
    X[:, 0] = np.floor((np.tanh(X[:, 0]) + 1) * 3)
    bn = mojolearn.woe_binning(X, y, dtype=["categorical", "numerical", "numerical"], special_codes=[-9.0],
                               cat_cutoff=0.02)
    B = bn["max_n_bins"]
    count = np.asarray(bn["count"])
    assert count[1, B + 1] == len(range(0, 400, 17))
    assert count[2, B] == len(range(0, 400, 29))
    assert bn["dtype"] == ["categorical", "numerical", "numerical"]
    assert len(np.asarray(bn["categories"][0])) == len(np.asarray(bn["category_bins"][0])) > 0
    assert len(np.asarray(bn["splits"][0])) == 0
    for j in range(3):
        assert count[j].sum() == 400


def test_woe_transform_forms():
    X, y = _fixture()
    bn = mojolearn.woe_binning(X, y)
    woe = mojolearn.woe_transform(X, bn)
    idx = mojolearn.woe_transform(X, bn, metric="indices")
    er = mojolearn.woe_transform(X, bn, metric="event_rate")
    assert np.asarray(woe).shape == (400, 3) and np.asarray(woe).dtype == np.float32
    assert np.asarray(idx).dtype == np.int32 and np.asarray(er).shape == (400, 3)
    table = np.asarray(bn["woe"])
    i = np.asarray(idx)
    assert np.array_equal(np.asarray(woe)[:, 1], table[1, i[:, 1]])
    with pytest.raises(NotImplementedError, match="bins"):
        mojolearn.woe_transform(X, bn, metric="bins")
    with pytest.raises(ValueError, match="features"):
        mojolearn.woe_transform(X[:, :2], bn)
    with pytest.raises(TypeError, match="woe_binning"):
        mojolearn.woe_transform(X, {"n_bins": 1})


@pytest.mark.parametrize("kwargs,error,words", [
    (dict(solver="ls"), NotImplementedError, "solver"),
    (dict(outlier_params={"k": 1}), NotImplementedError, "outlier_params"),
    (dict(divergence="js"), NotImplementedError, "divergence"),
    (dict(prebinning_method="mdlp"), NotImplementedError, "mdlp"),
    (dict(monotonic_trend="concave"), NotImplementedError, "concave"),
    (dict(max_pvalue=0.05), NotImplementedError, "max_pvalue"),
    (dict(user_splits=[0.0]), NotImplementedError, "user_splits"),
    (dict(class_weight="balanced"), NotImplementedError, "class_weight"),
    (dict(gamma=0.1), NotImplementedError, "gamma"),
    (dict(max_n_prebins=1), ValueError, "max_n_prebins"),
    (dict(min_n_bins=4, max_n_bins=2), ValueError, "min_n_bins"),
    (dict(dtype=["numerical"]), ValueError, "dtype"),
])
def test_woe_binning_refusals(kwargs, error, words):
    X, y = _fixture()
    with pytest.raises(error, match=words):
        mojolearn.woe_binning(X, y, **kwargs)


def test_woe_binning_needs_a_binary_target():
    X, _ = _fixture()
    with pytest.raises(ValueError, match="two classes"):
        mojolearn.woe_binning(X, np.arange(400) % 3)


def test_select_features_by_iv():
    X, y = _fixture(d=4)
    bn = mojolearn.woe_binning(X, y)
    sel = np.asarray(mojolearn.select_features_by_iv(bn, min_iv=0.0))
    assert sel.dtype == np.int32 and sel[0] == 0 and sorted(sel.tolist()) == [0, 1, 2, 3]
    assert len(mojolearn.select_features_by_iv(bn, min_iv=0.0, top=2)) == 2


def test_select_features_by_iv_device_cpu_matches_default():
    """The selection runs on the call's image (the GPU set too, lane gpu-owed): device='cpu' returns the default
    call's selection."""
    X, y = _fixture(d=4)
    bn = mojolearn.woe_binning(X, y)
    cpu = np.asarray(mojolearn.select_features_by_iv(bn, min_iv=0.0, device="cpu"))
    assert cpu.tolist() == np.asarray(mojolearn.select_features_by_iv(bn, min_iv=0.0)).tolist()


def test_scorecard_points_and_score():
    X, y = _fixture()
    bn = mojolearn.woe_binning(X, y)
    card = mojolearn.scorecard_points(bn, [-1.0, -0.5, -0.25], 0.1, scaling_method="pdo_odds",
                                      scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600})
    assert math.isclose(card["factor"], 20 / math.log(2), rel_tol=1e-5)
    assert math.isclose(card["offset"], 600 - 20 / math.log(2) * math.log(50), rel_tol=1e-5)
    assert np.asarray(card["points"]).shape == (3, bn["max_n_bins"] + 3)
    score = mojolearn.scorecard_score(X, bn, card)
    assert np.asarray(score).shape == (400,) and np.asarray(score).dtype == np.float32
    mm = mojolearn.scorecard_points(bn, np.array([[-1.0, -0.5, -0.25]], np.float32), np.array([0.1], np.float32),
                                    scaling_method="min_max", scaling_method_params={"min": 300, "max": 850},
                                    rounding=True)
    pts = np.asarray(mm["points"])
    assert np.array_equal(pts, np.round(pts))
    with pytest.raises(ValueError, match="min_max"):
        mojolearn.scorecard_points(bn, [-1.0, -0.5, -0.25], 0.0, scaling_method="min_max")
    with pytest.raises(ValueError, match="coef"):
        mojolearn.scorecard_points(bn, [-1.0], 0.0)
    with pytest.raises(TypeError, match="scorecard_points"):
        mojolearn.scorecard_score(X, bn, {"points": pts})


def test_psi_by_hand_and_csi():
    e = np.arange(1, 11, dtype=np.float32)
    a = np.array([1] * 8 + [9, 10], dtype=np.float32)
    r = mojolearn.population_stability_index(e, a, bins=np.array([5.5], np.float32))
    assert math.isclose(r["psi"], 0.3 * math.log(1.6) + 0.3 * math.log(2.5), rel_tol=1e-5)
    assert np.asarray(r["expected_count"]).tolist() == [5, 5, 0]
    assert np.asarray(r["actual_count"]).tolist() == [8, 2, 0]
    X, _ = _fixture()
    c = mojolearn.characteristic_stability_index(X[:200], X[200:], bins=5)
    assert np.asarray(c["csi"]).shape == (3,) and len(c["edges"]) == 3
    with pytest.raises(ValueError, match="1-D"):
        mojolearn.population_stability_index(X, X)
    with pytest.raises(ValueError, match="increasing"):
        mojolearn.population_stability_index(e, a, bins=np.array([3.0, 2.0], np.float32))


def test_ks_2samp_by_hand():
    r = mojolearn.ks_2samp([3.0, 1.0, 4.0, 2.0], [8.0, 5.0, 7.0, 6.0])
    assert r.statistic == 1.0 and r.statistic_location == 4.0 and r.statistic_sign == 1
    assert math.isclose(r.pvalue, 2 / 70, rel_tol=1e-5)
    statistic, pvalue = r
    assert statistic == r.statistic and pvalue == r.pvalue and len(r) == 2
    g = mojolearn.ks_2samp([3.0, 1.0, 4.0, 2.0], [8.0, 5.0, 7.0, 6.0], alternative="greater")
    assert math.isclose(g.pvalue, 1 / 70, rel_tol=1e-5)
    n = mojolearn.ks_2samp([1.0, float("nan")], [2.0, 3.0])
    assert math.isnan(n.statistic) and math.isnan(n.pvalue)
    with pytest.raises(ValueError, match="NaN"):
        mojolearn.ks_2samp([1.0, float("nan")], [2.0, 3.0], nan_policy="raise")
    with pytest.raises(NotImplementedError, match="omit"):
        mojolearn.ks_2samp([1.0], [2.0], nan_policy="omit")
    cols = mojolearn.ks_2samp(np.ones((5, 2), np.float32), np.zeros((4, 2), np.float32))
    assert np.asarray(cols.statistic).tolist() == [1.0, 1.0]


def test_scorecard_ks():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], np.float32)
    r = mojolearn.scorecard_ks(y, s)
    assert r["statistic"] == 1.0 and r["n_event"] == 3 and r["n_non_event"] == 3


def test_logistic_inference():
    X, y = _fixture()
    clf = mojolearn.LogisticRegression(penalty=None).fit(X, y)
    r = mojolearn.logistic_inference(clf, X, y)
    assert r.exog_names == ["const", "x1", "x2", "x3"]
    assert np.asarray(r.params).shape == (4,) and np.asarray(r.conf_int()).shape == (4, 2)
    assert np.asarray(r.cov_params()).shape == (4, 4)
    assert r.df_model == 3 and r.df_resid == 396 and r.nobs == 400 and not r.penalized
    assert r.llf > r.llnull and 0 < r.prsquared < 1
    # lane audit-python: another level is computed natively (it was refused in Python); a level outside (0, 1) is
    # refused
    assert np.asarray(r.conf_int(alpha=0.1)).shape == (4, 2)
    assert r.conf_int(alpha=0.05) is r.conf_int()
    with pytest.raises(ValueError, match="alpha"):
        r.conf_int(alpha=1.5)
    hc = mojolearn.logistic_inference(clf, X, y, cov_type="HC1")
    assert hc.cov_type == "HC1"
    pen = mojolearn.logistic_inference(mojolearn.LogisticRegression(C=0.5).fit(X, y), X, y)
    assert pen.penalized
    with pytest.raises(NotImplementedError, match="l1"):
        mojolearn.logistic_inference(mojolearn.LogisticRegression(penalty="l1").fit(X, y), X, y)
    with pytest.raises(NotImplementedError, match="HC3"):
        mojolearn.logistic_inference(clf, X, y, cov_type="HC3")
    with pytest.raises(TypeError, match="LogisticRegression"):
        mojolearn.logistic_inference(object(), X, y)
    with pytest.raises(RuntimeError, match="not fitted"):
        mojolearn.logistic_inference(mojolearn.LogisticRegression(), X, y)
