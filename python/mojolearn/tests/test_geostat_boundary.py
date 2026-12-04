# SPDX-License-Identifier: Apache-2.0
"""mojolearn's geostat family at the Python API boundary (lane nf-kriging, 2026-12-01): parameters and defaults,
admission and refusals, the objects and attributes returned. Expected values are hand-computed (the kernels are
checked exactly by geostat/checks/geostat_check.mojo); no reference is computed here."""
import numpy as np
import pytest

import mojolearn

X = [0.0, 1.0, 0.0, 1.0]
Y = [0.0, 0.0, 1.0, 1.0]
Z = [1.0, 2.0, 3.0, 4.0]


def test_vario_estimate_line_hand_values():
    centers, gamma, counts = mojolearn.vario_estimate([[0.0, 1.0, 2.0, 3.0]], [0.0, 1.0, 2.0, 3.0],
                                                      [0.5, 1.5, 2.5, 3.5], return_counts=True)
    assert np.asarray(centers).dtype == np.float32
    assert list(np.asarray(centers)) == [1.0, 2.0, 3.0]
    assert list(np.asarray(gamma)) == [0.5, 2.0, 4.5]
    assert np.asarray(counts).dtype == np.int64 and list(np.asarray(counts)) == [3, 2, 1]


def test_vario_estimate_directional_shape():
    pos = [[0.0, 1.0, 2.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    _, gamma = mojolearn.vario_estimate(pos, [0.0, 1.0, 2.0, 5.0], [0.5, 1.5], direction=[[1.0, 0.0], [0.0, 2.0]])
    assert np.asarray(gamma).shape == (2, 1)


@pytest.mark.parametrize("kwargs, words", [
    (dict(sampling_size=10), "sampling_size"),
    (dict(latlon=True), "latlon"),
    (dict(estimator="median"), "estimator"),
    (dict(mesh_type="structured"), "mesh_type"),
    (dict(trend=1.0), "trend"),
    (dict(direction=[[1.0]], angles=[0.0]), "not both"),
])
def test_vario_estimate_refusals(kwargs, words):
    with pytest.raises(ValueError, match=words):
        mojolearn.vario_estimate([[0.0, 1.0, 2.0]], [0.0, 1.0, 2.0], [0.5, 1.5], **kwargs)


def test_vario_estimate_refuses_nan_and_lengths():
    with pytest.raises(ValueError):
        mojolearn.vario_estimate([[0.0, 1.0, 2.0]], [0.0, float("nan"), 2.0])
    with pytest.raises(ValueError, match="field has"):
        mojolearn.vario_estimate([[0.0, 1.0, 2.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="increasing"):
        mojolearn.vario_estimate([[0.0, 1.0, 2.0]], [0.0, 1.0, 2.0], [1.0, 0.5])


def test_standard_bins_hand_values():
    assert list(np.asarray(mojolearn.standard_bins(max_dist=2.0, bin_no=2))) == [0.0, 1.0, 2.0]
    # 8 points: GSTools' Sturges rule ceil(2 log2 8 + 1) = 7 bins; a third of the 3 x 4 box's diagonal is 5 / 3
    pos = [[0.0, 3.0, 0.0, 3.0, 1.0, 1.0, 2.0, 2.0], [0.0, 4.0, 4.0, 0.0, 1.0, 2.0, 1.0, 2.0]]
    edges = np.asarray(mojolearn.standard_bins(pos))
    assert edges.shape == (8,) and edges[-1] == np.float32(5.0 / 3.0)


def test_variogram_model_defaults_and_eval():
    m = mojolearn.VariogramModel()
    assert (m.model, m.psill, m.range, m.nugget, m.nu, m.weight, m.loss) == ("spherical", 1.0, 1.0, 0.0, 1.5, False,
                                                                                "soft_l1")
    m = mojolearn.VariogramModel("spherical", psill=2.0, range=3.0, nugget=0.5)
    assert list(np.asarray(m.variogram([3.0, 7.0]))) == [2.5, 2.5]
    assert list(np.asarray(m.covariance([0.0, 7.0]))) == [2.5, 0.0]


def test_variogram_model_fit_attributes():
    m = mojolearn.VariogramModel("exponential").fit([1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 0.9, 0.95])
    for name in ("psill_", "range_", "nugget_", "sill_"):
        assert isinstance(getattr(m, name), float)
    assert np.asarray(m.variogram_model_parameters_).shape == (3,)
    assert isinstance(m.n_iter_, int) and isinstance(m.converged_, bool)


@pytest.mark.parametrize("model, words", [("linear", "unbounded"), ("custom", "Python function"), ("foo", "unknown")])
def test_variogram_model_refusals(model, words):
    with pytest.raises(ValueError, match=words):
        mojolearn.VariogramModel(model).fit([1.0, 2.0], [0.5, 0.6])


def test_matern_nu_refused():
    with pytest.raises(ValueError, match="nu must be"):
        mojolearn.VariogramModel("matern", nu=1.0).variogram([1.0])


def test_ordinary_kriging_hand_value_and_attributes():
    ok = mojolearn.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.0])
    assert np.asarray(ok.variogram_model_parameters).shape == (3,)
    assert np.asarray(ok.lags).dtype == np.float32
    z, ss = ok.execute("points", [0.5], [0.5])
    assert abs(float(z[0]) - 2.5) < 1e-5 and float(ss[0]) >= 0.0
    zg, ssg = ok.execute("grid", [0.0, 0.5, 1.0], [0.0, 1.0])
    assert np.asarray(zg).shape == (2, 3) and np.asarray(ssg).shape == (2, 3)
    # exact values: the estimate honours a datum
    z0, _ = ok.execute("points", [1.0], [0.0])
    assert abs(float(z0[0]) - 2.0) < 1e-4


def test_simple_kriging_far_point_is_the_mean():
    sk = mojolearn.SimpleKriging([0.0, 1.0], [0.0, 0.0], [1.0, 1.0], mean=1.0, variogram_parameters=[1.0, 2.0, 0.0])
    z, ss = sk.execute("points", [0.5], [3.0])
    assert float(z[0]) == 1.0 and float(ss[0]) == 1.0


def test_local_kriging_and_refusals():
    ok = mojolearn.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1])
    z, ss = ok.execute("points", [0.5, 0.2], [0.5, 0.9], n_closest_points=3)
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
        mojolearn.OrdinaryKriging(X, Y, Z, **kwargs)


def test_universal_kriging_drift_refusals():
    with pytest.raises(ValueError, match="functional"):
        mojolearn.UniversalKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1], drift_terms=["functional"])
    with pytest.raises(ValueError, match="point_drift"):
        mojolearn.UniversalKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1], point_drift=[[0.0, 0.0, 1.0]])
    uk = mojolearn.UniversalKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.1], drift_terms=["specified"],
                                    specified_drift=[[0.0, 1.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="specified_drift_arrays"):
        uk.execute("points", [0.5], [0.5])


def test_singular_system_refused():
    # coincident data points without a nugget: the covariance is singular
    ok = mojolearn.OrdinaryKriging([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0],
                                   variogram_parameters=[1.0, 2.0, 0.0])
    with pytest.raises(ValueError, match="positive definite"):
        ok.execute("points", [0.5], [0.5])


def test_device_word_refused():
    with pytest.raises(ValueError):
        mojolearn.vario_estimate([[0.0, 1.0]], [0.0, 1.0], [0.5, 1.5], device="tpu")


def test_digests_returned_and_kept():
    # digest_ (lane cov-nf-d, 2026-12-01): a 64-digit hex string; equal for two identical fits, different when the
    # fitted state differs, not moved by read-only calls, refused before a fit
    lags, sv = [1.0, 2.0, 3.0, 4.0], [0.5, 0.8, 0.9, 0.95]
    with pytest.raises(AttributeError):
        mojolearn.VariogramModel("exponential").digest_
    a = mojolearn.VariogramModel("exponential").fit(lags, sv)
    b = mojolearn.VariogramModel("exponential").fit(lags, sv)
    assert len(a.digest_) == 64 and a.digest_ == b.digest_
    assert a.training_digest_ == b.training_digest_ and a.training_digest_ != a.digest_
    before = a.digest_
    a.variogram([1.0, 2.0])
    a.covariance([0.0, 1.0])
    assert a.digest_ == before
    assert mojolearn.VariogramModel("gaussian").fit(lags, sv).digest_ != before
    ok = mojolearn.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.0])
    same = mojolearn.OrdinaryKriging(X, Y, Z, variogram_parameters=[1.0, 2.0, 0.0])
    other = mojolearn.OrdinaryKriging(X, Y, [1.0, 2.0, 3.0, 5.0], variogram_parameters=[1.0, 2.0, 0.0])
    kept = ok.digest_
    assert len(kept) == 64 and kept == same.digest_ and kept != other.digest_
    ok.execute("points", [0.5], [0.5])
    assert ok.digest_ == kept
    sk = mojolearn.SimpleKriging(X, Y, Z, mean=2.0, variogram_parameters=[1.0, 2.0, 0.0])
    assert sk.digest_ != kept
