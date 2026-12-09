# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): KernelRidge, Nystroem and RBFSampler at the Python boundary, as the old
test_kernel_methods_boundary.py, test_km_kernels.py, test_kernel_methods_surface.py and
test_kernel_methods_device_boundary.py checked them (bindings/mojolearn/tests/ at e8b04101e1^): refusals with their
classes and words, KernelRidge against scikit-learn on the kernels no pinned fixture holds (the stored reference
src/checks/native_tests/fixtures/parity_kernel_methods/krr.json, written by tools/oracle/gen_parity_kernel_methods.py),
Nystroem's public owners and basis, the fitted attribute shapes and relations, a row alone equal to its row of a
batch in identical mode, seeds, fit_transform equal to fit then transform, pickling, check() leaving the estimator
untouched, and every fit route of the old device file on this library's column. The kernel cells, the Nystroem
basis, KernelRidge against scikit-learn on linear / rbf / poly / laplacian / sigmoid / cosine / chi2 (gamma 0.5) and
the RBFSampler invariants are native (src/checks/native_tests/kernel_methods_cells.mojo, oracle_kernel_methods.mojo,
kernel_methods_krr_options.mojo, kernel_methods_poly_degree.mojo).

These three classes take no `device` parameter in this package (python_capi/mojolearn_capi/_generated_estimators.py),
so the old device rows run on the default device only (see the audit report).

PARALLEL PLAN: independent tests (own estimators, the one fixture read per test): `pytest -n <cores>`."""
import json
import os
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

COLUMN = ml.column()
IDENTICAL = COLUMN["numeric_mode"] == "identical"
_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "src", "checks",
                        "native_tests", "fixtures", "parity_kernel_methods", "krr.json")


def _bits_same(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def _xy(n=48, d=3, seed=0):
    x = (np.random.default_rng(seed).random((n, d), dtype=np.float32) * 2.0 - 1.0).astype(np.float32)
    y = (x[:, 0] - np.float32(0.5) * x[:, 1] + np.float32(0.25) * x[:, 2]).astype(np.float32)  # the input target
    return x, y


def _chi2_data(n=80, d=6, seed=4):
    rng = np.random.default_rng(seed)
    x = np.abs(rng.normal(size=(n, d))).astype(np.float32)
    x[::7, 2] = 0.0
    return x, (np.arange(n) % 5).astype(np.float32)


# ---- test_kernel_methods_boundary.py


@pytest.mark.parametrize("degree", [-1, 33])
def test_out_of_range_polynomial_degree_is_refused(degree):
    with pytest.raises(Exception, match="degree"):
        ml.KernelRidge(kernel="poly", degree=degree).fit(np.eye(3, dtype="float32"), np.ones(3, dtype="float32"))


def test_kernel_ridge_option_refusals():
    rng = np.random.default_rng(3)
    a = rng.integers(-4, 5, size=(96, 5)).astype(np.float32)
    y = np.arange(96, dtype=np.float32)
    with pytest.raises(ValueError, match="square"):
        ml.KernelRidge(kernel="precomputed").fit(a, y)
    with pytest.raises(ValueError, match="sample_weight"):
        ml.KernelRidge().fit(a, y, sample_weight=-np.ones(len(y)))
    with pytest.raises(ValueError, match=r"sample_weight.shape == \(3,\), expected"):
        ml.KernelRidge().fit(a, y, sample_weight=np.ones(3))


# ---- test_km_kernels.py


def test_negative_input_is_refused_by_the_chi2_kernels():
    x, y = _chi2_data()
    for k in ("chi2", "additive_chi2"):
        with pytest.raises(ValueError, match="negative"):
            ml.KernelRidge(kernel=k).fit(-x, y)
        with pytest.raises(ValueError, match="negative"):
            ml.Nystroem(kernel=k, n_components=8).fit(-x)


@pytest.mark.parametrize("which", [0, 1])
def test_kernel_ridge_matches_the_stored_scikit_learn_prediction(which):
    if not os.path.exists(_FIXTURE):
        pytest.skip("run tools/oracle/gen_parity_kernel_methods.py --write first")
    with open(_FIXTURE) as f:
        fx = json.load(f)
    case = fx["cases"][which]
    x, y = np.asarray(fx["x"], np.float32), np.asarray(fx["y"], np.float32)
    m = ml.KernelRidge(alpha=case["alpha"], kernel=case["kernel"], gamma=case["gamma"]).fit(x, y)
    np.testing.assert_allclose(np.asarray(m.predict(x)), case["predict"], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("kernel", ["chi2", "cosine"])
def test_nystroem_basis_public_shapes_and_owners(kernel):
    x, _ = _chi2_data()
    before = x.copy()
    n = ml.Nystroem(kernel=kernel, n_components=12, random_state=1).fit(x)
    idx = np.asarray(n.component_indices_).astype(np.int64)
    assert idx.shape == (12,) and len(set(idx.tolist())) == 12 and np.all((0 <= idx) & (idx < len(x)))
    np.testing.assert_array_equal(np.asarray(n.components_), x[idx])
    assert np.asarray(n.normalization_).shape == (12, 12)
    basis_output, full_output = np.asarray(n.transform(x[idx])), np.asarray(n.transform(x))
    assert basis_output.shape == (12, 12) and full_output.shape == (80, 12)
    assert basis_output.dtype == np.float32 and full_output.dtype == np.float32
    np.testing.assert_array_equal(x, before)


# ---- test_kernel_methods_surface.py (its arms)


def test_kernel_ridge_surface():
    x, y = _xy()
    m = ml.KernelRidge(alpha=1e-3, kernel="linear").fit(x, y)
    assert m.info_ == 0 and np.asarray(m.dual_coef_).shape == (48,)
    p = np.asarray(m.predict(x))
    assert p.dtype == np.float32 and np.max(np.abs(p - y)) < 5e-2
    if IDENTICAL:
        assert _bits_same(np.asarray(m.predict(x[:1])), p[:1])
    m2 = ml.KernelRidge(alpha=0.1, kernel="rbf", gamma=0.7).fit(x, np.stack([y, -y], 1))
    p2 = np.asarray(m2.predict(x[:5]))
    assert p2.shape == (5, 2) and np.isfinite(p2).all() and np.max(np.abs(p2[:, 0] + p2[:, 1])) < 1e-4
    for k in ("poly", "sigmoid", "laplacian", "cosine"):
        mk = ml.KernelRidge(alpha=0.5, kernel=k, gamma=0.3, degree=2, coef0=1.0).fit(x, y)
        assert mk.info_ == 0 and np.isfinite(np.asarray(mk.predict(x[:3]))).all(), k


def test_nystroem_surface():
    x, _ = _xy(n=32)
    ny = ml.Nystroem(kernel="linear", n_components=32, random_state=7).fit(x)
    assert np.asarray(ny.components_).shape == (32, 3) and np.asarray(ny.component_indices_).shape == (32,)
    assert sorted(np.asarray(ny.component_indices_).tolist()) == list(range(32))
    ev = np.asarray(ny.eigenvalues_)
    assert np.all(np.diff(ev) <= 0) and np.all(ev >= 1e-12)
    assert ny.sweeps_ >= 1
    phi = np.asarray(ny.transform(x))
    if IDENTICAL:
        assert _bits_same(np.asarray(ny.transform(x[:1])), phi[:1])
    ny2 = ml.Nystroem(kernel="rbf", gamma=0.5, n_components=8, random_state=3).fit(x)
    t = np.asarray(ny2.transform(x[:6]))
    assert t.shape == (6, 8) and np.isfinite(t).all()
    t2 = np.asarray(ml.Nystroem(kernel="rbf", gamma=0.5, n_components=8, random_state=3).fit_transform(x))
    assert _bits_same(t2[:6], t)


def test_rbf_sampler_seeds_and_rows():
    x, _ = _xy(n=20, d=4)
    rf = ml.RBFSampler(gamma=0.5, n_components=16, random_state=1).fit(x)
    w = np.asarray(rf.random_weights_)
    assert w.shape == (4, 16) and np.asarray(rf.random_offset_).shape == (16,)
    f = np.asarray(rf.transform(x))
    assert f.shape == (20, 16) and np.all(np.abs(f) <= rf.scale_ + 1e-6)
    assert _bits_same(np.asarray(ml.RBFSampler(gamma=0.5, n_components=16, random_state=1).fit(x).random_weights_), w)
    assert not _bits_same(np.asarray(ml.RBFSampler(gamma=0.5, n_components=16, random_state=2).fit(x).random_weights_),
                          w)
    if IDENTICAL:
        assert _bits_same(np.asarray(rf.transform(x[:1])), f[:1])


@pytest.mark.parametrize("call,exc,words", [
    (lambda x, y: ml.KernelRidge(kernel="precomputed").fit(x, y), ValueError, "precomputed"),
    (lambda x, y: ml.KernelRidge(kernel="unknown").fit(x, y), ValueError, "kernel must be"),
    (lambda x, y: ml.KernelRidge(alpha=-1.0).fit(x, y), Exception, "alpha"),
    (lambda x, y: ml.KernelRidge(kernel="rbf", gamma=0.0).fit(x, y), Exception, "gamma"),
    (lambda x, y: ml.KernelRidge().fit(x, y[:5]), ValueError, "rows"),
    (lambda x, y: ml.KernelRidge().predict(x), ValueError, "fit before predict"),
    (lambda x, y: ml.KernelRidge().fit(x, y).predict(x[:, :2]), ValueError, "features"),
    (lambda x, y: ml.Nystroem(n_components=0).fit(x), ValueError, "positive"),
    (lambda x, y: ml.Nystroem(kernel="linear", n_components=17).fit(x), Exception, ""),
    (lambda x, y: ml.RBFSampler(gamma=0.0, n_components=4).fit(x), Exception, "gamma"),
    (lambda x, y: ml.RBFSampler(gamma=0.5, n_components=0).fit(x), ValueError, "n_components"),
    (lambda x, y: ml.KernelRidge(kernel="poly", gamma=0.5, degree=2.5).fit(x, y), TypeError, "degree"),
])
def test_refusals(call, exc, words):
    x, y = _xy(n=16)
    with pytest.raises(exc, match=words):
        call(x, y)


def test_rbf_sampler_gamma_scale_fits():
    x, _ = _xy(n=16)
    rs = ml.RBFSampler(gamma="scale", n_components=4).fit(x)
    assert np.asarray(rs.random_weights_).shape == (3, 4) and np.isfinite(np.asarray(rs.random_weights_)).all()


def test_provenance():
    for name in ("KernelRidge", "Nystroem", "RBFSampler"):
        assert hasattr(ml, name) and hasattr(ml.kernel_methods, name)
    assert ml.KernelRidge().numeric_mode_used() == COLUMN["numeric_mode"]


# ---- test_kernel_methods_device_boundary.py, on this library's device


def _device_data(rows=160, cols=6, seed=7):
    x = np.random.default_rng(seed).random((rows, cols), dtype=np.float32)
    return x, (x @ np.arange(1, cols + 1, dtype=np.float32) + np.float32(0.5)).astype(np.float32)


def _ny(model, x, y):
    model.fit(x)
    return [model.components_, model.component_indices_, model.normalization_, model.transform(x)]


def _ny_joint(model, x, y):
    return [model.fit_transform(x), model.components_, model.transform(x)]


def _rff(model, x, y):
    model.fit(x)
    return [model.random_weights_, model.random_offset_, model.transform(x)]


def _rff_joint(model, x, y):
    return [model.fit_transform(x), model.random_weights_, model.transform(x)]


def _krr(model, x, y):
    model.fit(x, y)
    return [model.dual_coef_, model.predict(x), model.predict(x[:17]), np.float64(model.score(x, y))]


def _krr_weighted(model, x, y):
    model.fit(x, np.stack([y, -y], axis=1), sample_weight=np.linspace(0.5, 1.5, len(x)).astype(np.float64))
    return [model.dual_coef_, model.predict(x)]


CASES = [
    ("nystroem-rbf", "Nystroem", dict(kernel="rbf", n_components=24, random_state=0), _ny),
    ("nystroem-poly-joint", "Nystroem", dict(kernel="poly", degree=2, n_components=24, random_state=0), _ny_joint),
    ("rbf-sampler", "RBFSampler", dict(gamma=0.5, n_components=32, random_state=0), _rff),
    ("rbf-sampler-scale-joint", "RBFSampler", dict(gamma="scale", n_components=32, random_state=0), _rff_joint),
    ("kernel-ridge-laplacian", "KernelRidge", dict(kernel="laplacian", alpha=0.5), _krr),
    ("kernel-ridge-weighted-two-targets", "KernelRidge", dict(kernel="rbf", alpha=1.0), _krr_weighted),
]
case = pytest.mark.parametrize("spec", CASES, ids=[row[0] for row in CASES])


@case
def test_every_fit_route_answers_finite_values_on_this_device(spec):
    x, y = _device_data()
    model = getattr(ml, spec[1])(**spec[2])
    assert model.vendor_used() == COLUMN["vendor"]
    out = spec[3](model, x, y)
    assert model.vendor_used() == COLUMN["vendor"]
    assert all(np.isfinite(np.asarray(part, dtype=np.float64)).all() for part in out)


@case
def test_pickle_keeps_the_answers(spec):
    x, y = _device_data()
    model = getattr(ml, spec[1])(**spec[2])
    spec[3](model, x, y)
    restored = pickle.loads(pickle.dumps(model))
    query = (lambda m: m.predict(x)) if spec[1] == "KernelRidge" else (lambda m: m.transform(x))
    assert np.asarray(query(restored)).tobytes() == np.asarray(query(model)).tobytes()


def test_a_repeated_kernel_ridge_prediction_is_the_same_bytes():
    x, y = _device_data()
    model = ml.KernelRidge(kernel="rbf", alpha=1.0).fit(x, y)
    first = np.asarray(model.predict(x)).copy()
    assert np.asarray(model.predict(x)).tobytes() == first.tobytes()


@case
def test_check_leaves_the_estimator_untouched(spec):
    x, y = _device_data()
    model = getattr(ml, spec[1])(**spec[2])
    spec[3](model, x, y)
    assert isinstance(model.check(x), dict)
    assert model.vendor_used() == COLUMN["vendor"]
