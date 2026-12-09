# SPDX-License-Identifier: Apache-2.0
"""mojolearn.pharmadev at the Python boundary, through the shipped adapter over the C library (audit parity-tests E,
chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_pharmadev_boundary.py (last held at e8b04101e1^): what nca,
bioequivalence, drm and pbpk_simulate return (keys, shapes, dtypes, the values that are stored words of the inputs)
and the refusals the old test listed, with their exception classes and words. The bodies' numerics are native
(pharmadev/checks/, src/checks/native_tests/pharmadev_check.mojo); src/capi/tests/function_conformance_pharmadev.json
holds the documented examples and six refusal texts. No reference is computed with NumPy math: expected values are
literals the old test wrote out. Independent tests (pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

pharmadev = ml.pharmadev

_NCA_KEYS = (
    "cmax", "tmax", "tlast", "clast_obs", "auclast", "aumclast", "lambda_z", "r_squared", "adj_r_squared",
    "lambda_z_intercept", "lambda_z_time_first", "span_ratio", "half_life", "clast_pred", "aucinf_obs",
    "aucinf_pred", "aucpext_obs", "aucpext_pred", "aumcinf_obs", "aumcinf_pred", "mrt_obs", "cl_obs", "vz_obs",
    "vss_obs",
)


def _profiles():
    t = np.array([0, 1, 2, 4, 8, 12, 0, 1, 2, 4, 8, 12], dtype=np.float32)
    c = np.array([0, 5, 4, 2.5, 1, 0.4, 0, 3, 3.5, 2, 0.8, 0.3], dtype=np.float32)
    ids = np.repeat(np.array([7, 9], dtype=np.int64), 6)
    return t, c, ids


def test_nca_returns_every_column_per_subject():
    t, c, ids = _profiles()
    r = pharmadev.nca(c, t, subject=ids, dose=np.array([100.0, 50.0], dtype=np.float32))
    assert set(_NCA_KEYS) | {"lambda_z_n_points", "subject"} == set(r)
    for k in _NCA_KEYS:
        a = np.asarray(r[k])
        assert a.shape == (2,) and a.dtype == np.float32, k
    assert np.asarray(r["lambda_z_n_points"]).dtype == np.int32
    assert np.asarray(r["subject"]).tolist() == [7, 9]
    assert np.asarray(r["cmax"]).tolist() == [5.0, 3.5]
    assert np.asarray(r["tmax"]).tolist() == [1.0, 2.0]
    # no dose: clearance and volume are NaN; the extravascular route leaves vss NaN
    r2 = pharmadev.nca(c, t, subject=ids)
    assert np.all(np.isnan(np.asarray(r2["cl_obs"]))) and np.all(np.isnan(np.asarray(r2["vss_obs"])))


def test_nca_explicit_device_matches_default():
    # one library is one column: the explicit device is this column's (device='cpu' on a GPU column is refused)
    t, c, ids = _profiles()
    a = pharmadev.nca(c, t, subject=ids, dose=10.0)
    b = pharmadev.nca(c, t, subject=ids, dose=10.0, device=ml.column()["device"])
    for k in _NCA_KEYS:
        assert np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes(), k


def test_nca_refusals():
    t, c, ids = _profiles()
    with pytest.raises(ValueError, match="time"):
        pharmadev.nca(c, t[:-1])
    bad = t.copy()
    bad[2] = 0.5
    with pytest.raises(ValueError, match="increase strictly"):
        pharmadev.nca(c, bad, subject=ids)
    neg = c.copy()
    neg[3] = -1.0
    with pytest.raises(ValueError, match="negative"):
        pharmadev.nca(neg, t, subject=ids)
    with pytest.raises(ValueError, match="auc_method"):
        pharmadev.nca(c, t, auc_method="log")
    with pytest.raises(ValueError, match="route"):
        pharmadev.nca(c, t, route="oral")
    with pytest.raises(ValueError, match="min_hl_points"):
        pharmadev.nca(c, t, min_hl_points=2)
    with pytest.raises(ValueError, match="dose"):
        pharmadev.nca(c, t, subject=ids, dose=np.ones(3, dtype=np.float32))
    with pytest.raises(TypeError, match="route"):
        pharmadev.nca(c, t, route=1)


def test_bioequivalence_returns_and_refusals():
    test = np.array([[95.0, 10.0], [110, 12], [102, 11], [88, 9.5], [120, 13], [99, 10.5]])
    ref = np.array([[100.0, 10.5], [105, 11.5], [98, 10.8], [92, 9.9], [115, 12.4], [104, 10.9]])
    seq = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    r = pharmadev.bioequivalence(test, ref, seq)
    for k in ("point_estimate", "ci_lower", "ci_upper", "p_lower", "p_upper", "p_value", "log_difference", "se",
              "df", "mse", "cv"):
        a = np.asarray(r[k])
        assert a.shape == (2,) and a.dtype == np.float64, k
    assert np.asarray(r["bioequivalent"]).dtype == np.uint8
    assert np.asarray(r["df"]).tolist() == [4.0, 4.0]
    with pytest.raises(ValueError, match="sequence"):
        pharmadev.bioequivalence(test, ref)
    with pytest.raises(ValueError, match="0 \\(TR\\) or 1 \\(RT\\)"):
        pharmadev.bioequivalence(test, ref, np.array([0, 0, 2, 1, 1, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="positive and finite"):
        pharmadev.bioequivalence(-test, ref, seq)
    with pytest.raises(ValueError, match="design"):
        pharmadev.bioequivalence(test, ref, seq, design="3x3")
    with pytest.raises(ValueError, match="sequence belongs"):
        pharmadev.bioequivalence(test, ref, seq, design="paired")
    with pytest.raises(ValueError, match="alpha"):
        pharmadev.bioequivalence(test, ref, seq, alpha=0.6)
    # parallel groups may differ in size
    p = pharmadev.bioequivalence(test, ref[:4], design="parallel")
    assert np.asarray(p["df"]).tolist() == [8.0, 8.0]


def test_drm_returns_and_refusals():
    x = np.array([0, 0.1, 0.3, 1, 3, 10, 30, 100, 0.3, 1, 3, 10, 30, 100, 300], dtype=np.float32)
    y = np.array([100.8, 97.92, 94.66, 79.35, 52.9, 22.93, 11.14, 6.09,
                  5.14, 8.32, 15.41, 25.7, 36.12, 43.33, 47.29], dtype=np.float32)
    ids = np.array([3] * 8 + [5] * 7, dtype=np.int64)
    r = pharmadev.drm(x, y, curveid=ids)
    assert np.asarray(r["coefficients"]).shape == (2, 4) and np.asarray(r["coefficients"]).dtype == np.float32
    assert np.asarray(r["standard_errors"]).shape == (2, 4)
    for k, dt in (("rss", np.float32), ("sigma", np.float32), ("status", np.int32), ("n_iter", np.int32),
                  ("df", np.int32), ("converged", np.uint8), ("curveid", np.int64)):
        a = np.asarray(r[k])
        assert a.shape == (2,) and a.dtype == dt, k
    assert np.asarray(r["df"]).tolist() == [4, 3]
    assert np.asarray(r["curveid"]).tolist() == [3, 5]
    assert np.asarray(pharmadev.drm(x[:8], y[:8], fct="LL.5")["coefficients"]).shape == (1, 5)
    assert np.asarray(pharmadev.drm(x[:8], y[:8], fct="emax")["coefficients"]).shape == (1, 3)
    with pytest.raises(ValueError, match="fct"):
        pharmadev.drm(x, y, fct="LL.3")
    with pytest.raises(ValueError, match="response"):
        pharmadev.drm(x, y[:-1])
    neg = x.copy()
    neg[4] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        pharmadev.drm(neg, y, curveid=ids)
    with pytest.raises(ValueError, match="positive"):
        pharmadev.drm(x, y, weights=np.zeros(15, dtype=np.float32))
    with pytest.raises(ValueError, match="start"):
        pharmadev.drm(x, y, start=np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="max_it"):
        pharmadev.drm(x, y, max_it=0)


def test_pbpk_simulate_returns_and_refusals():
    t = np.array([0, 0.5, 2, 8, 0, 1, 4, 12], dtype=np.float32)
    amt = np.array([100, 0, 0, 0, 200, 0, 0, 0], dtype=np.float32)
    cmt = np.array([2, 2, 2, 2, 1, 1, 1, 1], dtype=np.int32)
    ids = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    r = pharmadev.pbpk_simulate(t, amt, id=ids, cmt=cmt, hepatic_clint=20.0, fraction_unbound=0.3)
    assert np.asarray(r["amounts"]).shape == (8, 15) and np.asarray(r["amounts"]).dtype == np.float32
    assert np.asarray(r["concentrations"]).shape == (8, 16)
    for k in ("nfev", "njev", "nlu", "nsteps"):
        a = np.asarray(r[k])
        assert a.shape == (2,) and a.dtype == np.int32, k
    assert np.asarray(r["subject"]).tolist() == [1, 2]
    # the dose record sees the state before its own dose: zero amounts
    assert np.asarray(r["amounts"])[0].tolist() == [0.0] * 15
    e = pharmadev.pbpk_simulate(t, amt, id=ids, cmt=cmt, method="expm", device=ml.column()["device"])
    assert np.asarray(e["amounts"]).shape == (8, 15)
    with pytest.raises(ValueError, match="method"):
        pharmadev.pbpk_simulate(t, amt, method="LSODA")
    with pytest.raises(ValueError, match="vmax and km"):
        pharmadev.pbpk_simulate(t, amt, vmax=10.0)
    with pytest.raises(ValueError, match="saturable"):
        pharmadev.pbpk_simulate(t, amt, vmax=10.0, km=1.0, method="expm")
    with pytest.raises(ValueError, match="volumes"):
        pharmadev.pbpk_simulate(t, amt, volumes=np.ones(13, dtype=np.float32))
    with pytest.raises(ValueError, match="invalid parameter"):
        pharmadev.pbpk_simulate(t, amt, id=ids, cmt=cmt, fraction_unbound=1.5)
    with pytest.raises(ValueError, match="cmt"):
        pharmadev.pbpk_simulate(t, amt, cmt=cmt[:3])


def test_public_names():
    assert set(pharmadev.__all__) == {"nca", "bioequivalence", "drm", "pbpk_simulate"}
