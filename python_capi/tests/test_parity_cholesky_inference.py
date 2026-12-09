# SPDX-License-Identifier: Apache-2.0
"""Cholesky's model file and solve at the Python boundary: what the old package's
bindings/mojolearn/tests/test_cholesky_cpu_inference.py (last at e8b04101e1^) checked there and no current file did
(audit parity-tests E, chunk 8): save and load keep every fitted field and the parameters, a loaded factor (and
host_model's) solves bit for bit, a vector right-hand side is the matrix solve's column, a failed factor refuses
logdet_ and solve in words (core src/cholesky/estimator.mojo `refusing to solve against a FAILED factorization
(info=`), and load refuses a file of another model. The factor's numerics are the native check
src/cholesky/checks/cholesky_check.mojo. No reference is computed: NumPy lays out the SPD input only.
PARALLEL PLAN: every test is independent (each writes its own tmp_path file; `pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _spd(n, seed=0):
    m = np.random.default_rng(seed).standard_normal((n, n))
    return np.ascontiguousarray((m @ m.T + n * np.eye(n)).astype(np.float32))


def test_save_load_round_trips_every_field(tmp_path):
    c = ml.Cholesky(jitter=0.0).fit(_spd(16, seed=1))
    path = tmp_path / "c.mojolearn"
    c.save(path)
    d = ml.Cholesky.load(path)
    assert (d.n_, d.info_, d.nb_, d.jitter_, d.logdet_) == (c.n_, c.info_, c.nb_, c.jitter_, c.logdet_)
    assert d.get_params()["jitter"] == 0.0
    assert d.get_params()["numeric_mode"] == c.get_params()["numeric_mode"]
    assert np.asarray(d.L_).tobytes() == np.asarray(c.L_).tobytes()
    e = ml.Cholesky().fit(_spd(16, seed=1))
    e.save(path)
    assert ml.Cholesky.load(path).get_params()["jitter"] is None


def test_a_loaded_factor_solves_bit_for_bit(tmp_path):
    a = _spd(64, seed=3)
    b = np.random.default_rng(4).standard_normal((64, 3)).astype(np.float32)
    c = ml.Cholesky().fit(a)
    assert c.info_ == 0
    x = np.asarray(c.solve(b))
    path = tmp_path / "c.mojolearn"
    c.save(path)
    for loaded in (ml.Cholesky.load(path), ml.host_model(str(path))):
        assert np.asarray(loaded.solve(b)).tobytes() == x.tobytes()
        assert loaded.logdet_ == c.logdet_
    col = np.asarray(c.solve(np.ascontiguousarray(b[:, 1])))
    assert col.tobytes() == np.ascontiguousarray(x[:, 1]).tobytes()


def test_a_failed_factor_refuses_logdet_and_solve(tmp_path):
    c = ml.Cholesky(jitter=0.0).fit(-np.eye(8, dtype=np.float32))
    assert c.info_ != 0
    with pytest.raises(Exception, match="FAILED|info"):
        c.solve(np.ones((8,), np.float32))
    with pytest.raises(ValueError, match="info="):
        c.logdet_
    path = tmp_path / "failed.mojolearn"
    c.save(path)
    d = ml.Cholesky.load(path)
    assert d.info_ == c.info_
    with pytest.raises(ValueError, match="info="):
        d.logdet_


def test_load_refuses_a_file_of_another_model(tmp_path):
    x = np.random.default_rng(5).standard_normal((12, 3)).astype(np.float32)
    other = ml.StandardScaler().fit(x)
    path = tmp_path / "scaler.mojolearn"
    other.save(path)
    with pytest.raises(ValueError):
        ml.Cholesky.load(path)
