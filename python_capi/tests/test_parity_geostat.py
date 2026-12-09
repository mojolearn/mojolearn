# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): the geostat family's Python boundary the old test_geostat_boundary.py checked and no
current file checks: returned dtypes and shapes, parameter defaults, fitted attribute kinds, refusals raised as
ValueError in the core's words, digests. Expected values are the old test's hand-worked literals
(bindings/mojolearn/tests/test_geostat_boundary.py at e8b04101e1^); the kernels themselves are checked exactly by
src/geostat/checks/geostat_suite.mojo, oracle_geostat.mojo and the function conformance replay.

PARALLEL PLAN: independent tests (own objects, no shared state, no file written): `pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

X = [0.0, 1.0, 0.0, 1.0]
Y = [0.0, 0.0, 1.0, 1.0]
Z = [1.0, 2.0, 3.0, 4.0]


def test_vario_estimate_line_hand_values_and_dtypes():
    centers, gamma, counts = ml.vario_estimate([[0.0, 1.0, 2.0, 3.0]], [0.0, 1.0, 2.0, 3.0], [0.5, 1.5, 2.5, 3.5],
                                               return_counts=True)
    assert np.asarray(centers).dtype == np.float32
    assert list(np.asarray(centers)) == [1.0, 2.0, 3.0]
    assert list(np.asarray(gamma)) == [0.5, 2.0, 4.5]
    assert np.asarray(counts).dtype == np.int64 and list(np.asarray(counts)) == [3, 2, 1]


def test_vario_estimate_directional_shape():
    pos = [[0.0, 1.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    _, gamma = ml.vario_estimate(pos, [0.0, 1.0, 2.0, 5.0], [0.5, 1.5], direction=[[1.0, 0.0], [0.0, 2.0]])
    assert np.asarray(gamma).shape == (2, 1)


@pytest.mark.parametrize("kwargs, words", [
    (dict(latlon=True), "latlon"),
    (dict(mesh_type="structured"), "mesh_type"),
    (dict(trend=1.0), "trend"),
    (dict(direction=[[1.0]], angles=[0.0]), "not both"),
    (dict(device="tpu"), "device"),
])
def test_vario_estimate_refusals(kwargs, words):
    with pytest.raises(ValueError, match=words):
        ml.vario_estimate([[0.0, 1.0, 2.0]], [0.0, 1.0, 2.0], [0.5, 1.5], **kwargs)


def test_vario_estimate_refuses_nan_and_lengths():
    with pytest.raises(ValueError):
        ml.vario_estimate([[0.0, 1.0, 2.0]], [0.0, float("nan"), 2.0])
    with pytest.raises(ValueError, match="field has"):
        ml.vario_estimate([[0.0, 1.0, 2.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="increasing"):
        ml.vario_estimate([[0.0, 1.0, 2.0]], [0.0, 1.0, 2.0], [1.0, 0.5])


def test_standard_bins_sturges_rule():
    # 8 points: ceil(2 log2 8 + 1) = 7 bins; a third of the 3 x 4 box's diagonal is 5 / 3
    pos = [[0.0, 3.0, 0.0, 3.0, 1.0, 1.0, 2.0, 2.0], [0.0, 4.0, 4.0, 0.0, 1.0, 2.0, 1.0, 2.0]]
    edges = np.asarray(ml.standard_bins(pos))
    assert edges.shape == (8,) and edges[-1] == np.float32(5.0 / 3.0)


def test_variogram_model_defaults_and_eval():
    m = ml.VariogramModel()
    p = m.get_params()
    assert (p["model"], p["psill"], p["range"], p["nugget"], p["nu"], p["weight"], p["loss"]) == (
        "spherical", 1.0, 1.0, 0.0, 1.5, False, "soft_l1")
    m = ml.VariogramModel("spherical", psill=2.0, range=3.0, nugget=0.5)
    assert list(np.asarray(m.variogram([3.0, 7.0]))) == [2.5, 2.5]
    assert list(np.asarray(m.covariance([0.0, 7.0]))) == [2.5, 0.0]


def test_variogram_model_fit_attributes():
    m = ml.VariogramModel("exponential").fit([1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 0.9, 0.95])
    for name in ("psill_", "range_", "nugget_", "sill_"):
        assert isinstance(getattr(m, name), float)
    assert np.asarray(m.variogram_model_parameters_).shape == (3,)
    assert isinstance(m.n_iter_, int) and isinstance(m.converged_, bool)


@pytest.mark.parametrize("model, words", [("linear", "unbounded"), ("custom", "Python function"), ("foo", "unknown")])
def test_variogram_model_refusals(model, words):
    with pytest.raises(ValueError, match=words):
        ml.VariogramModel(model).fit([1.0, 2.0], [0.5, 0.6])


def test_matern_nu_refused():
    with pytest.raises(ValueError, match="nu must be"):
        ml.VariogramModel("matern", nu=1.0).variogram([1.0])


def test_ordinary_kriging_hand_value_and_attributes():
    ok = ml.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.0])
    assert np.asarray(ok.variogram_model_parameters).shape == (3,)
    assert np.asarray(ok.lags).dtype == np.float32
    z, ss = ok.execute("points", [0.5], [0.5])
    assert abs(float(z[0]) - 2.5) < 1e-5 and float(ss[0]) >= 0.0
    zg, ssg = ok.execute("grid", [0.0, 0.5, 1.0], [0.0, 1.0])
    assert np.asarray(zg).shape == (2, 3) and np.asarray(ssg).shape == (2, 3)
    z0, _ = ok.execute("points", [1.0], [0.0])
    assert abs(float(z0[0]) - 2.0) < 1e-4


def test_local_kriging_and_refusals():
    ok = ml.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1])
    z, _ = ok.execute("points", [0.5, 0.2], [0.5, 0.9], n_closest_points=3)
    assert np.asarray(z).shape == (2,)
    with pytest.raises(ValueError, match="n_closest_points"):
        ok.execute("points", [0.5], [0.5], n_closest_points=9)
    with pytest.raises(ValueError, match="masked"):
        ok.execute("masked", [0.5], [0.5])
    with pytest.raises(ValueError, match="backend"):
        ok.execute("points", [0.5], [0.5], backend="gpu")


@pytest.mark.parametrize("kwargs, words", [
    (dict(variogram_model="linear"), "unbounded"),
    (dict(variogram_function=abs), "Python function"),
    (dict(pseudo_inv=True), "pseudo_inv"),
    (dict(enable_plotting=True), "enable_plotting"),
    (dict(coordinates_type="geographic"), "euclidean"),
])
def test_ordinary_kriging_refusals(kwargs, words):
    with pytest.raises(ValueError, match=words):
        ml.OrdinaryKriging(X, Y, Z, **kwargs)


def test_universal_kriging_drift_refusals():
    with pytest.raises(ValueError, match="functional"):
        ml.UniversalKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1], drift_terms=["functional"])
    with pytest.raises(ValueError, match="point_drift"):
        ml.UniversalKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1], point_drift=[[0.0, 0.0, 1.0]])
    uk = ml.UniversalKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1], drift_terms=["specified"],
                             specified_drift=[[0.0, 1.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="specified_drift_arrays"):
        uk.execute("points", [0.5], [0.5])


def test_singular_system_refused():
    ok = ml.OrdinaryKriging([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0], variogram_parameters=[1.0, 2.0, 0.0])
    with pytest.raises(ValueError, match="positive definite"):
        ok.execute("points", [0.5], [0.5])


def test_digests_returned_and_kept():
    lags, sv = [1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 0.9, 0.95]
    with pytest.raises(AttributeError):
        ml.VariogramModel("exponential").digest_
    a = ml.VariogramModel("exponential").fit(lags, sv)
    b = ml.VariogramModel("exponential").fit(lags, sv)
    assert len(a.digest_) == 64 and a.digest_ == b.digest_
    assert a.training_digest_ == b.training_digest_ and a.training_digest_ != a.digest_
    before = a.digest_
    a.variogram([1.0, 2.0])
    a.covariance([0.0, 1.0])
    assert a.digest_ == before
    assert ml.VariogramModel("gaussian").fit(lags, sv).digest_ != before
    ok = ml.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.0])
    same = ml.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.0])
    other = ml.OrdinaryKriging(X, Y, [1.0, 2.0, 3.0, 5.0], variogram_parameters=[1.0, 2.0, 0.0])
    kept = ok.digest_
    assert len(kept) == 64 and kept == same.digest_ and kept != other.digest_
    ok.execute("points", [0.5], [0.5])
    assert ok.digest_ == kept
    assert ml.SimpleKriging(X, Y, Z, mean=2.0, variogram_parameters=[1.0, 2.0, 0.0]).digest_ != kept
