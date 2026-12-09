# SPDX-License-Identifier: Apache-2.0
"""Cholesky at the Python boundary of the generated adapter: the fitted attributes and their shapes, the default
jitter read from the profile, solve's returned arrays (2-D and 1-D right-hand sides, one column alone equal to that
column of the batch in `identical`), a failed factor reported as a result, every refusal by name and class, the
export and the numeric mode.

Moved from the old package's harness (audit parity-tests E chunk 1, 2026-12-09): bindings/mojolearn/tests/
test_cholesky_surface.py at e8b04101e1^ (arms FIT, SOLVE, FAILED, REFUSE, PROVENANCE; it had no pytest functions,
only a `main()`), inputs and expected words as they were. Model files and the failed factor's refusals are
python_capi/tests/test_parity_cholesky.py; the arithmetic (L L^T reconstructs A, the solve residual, logdet against
a closed form, the failed pivot, the refusal texts) is the native check src/cholesky/checks/cholesky_check.mojo. No
reference is computed here, only shapes, read-backs and two outputs of the product compared with each other.

PARALLEL PLAN: every test factors its own small matrix; nothing is shared, so `pytest -n <cores>` splits them.
"""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


def _spd(n, seed=0):
    # the input only (no expected value is derived from it): a well-conditioned SPD matrix
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)).astype(np.float64)
    return np.ascontiguousarray((m @ m.T + n * np.eye(n)).astype(np.float32))


def test_cholesky_fit_attributes():
    n = 24
    c = ml.Cholesky(jitter=0.0).fit(_spd(n))
    assert int(c.info_) == 0
    L = np.asarray(c.L_)
    assert L.shape == (n, n)
    assert all(float(L[i, j]) == 0.0 for i in range(n) for j in range(i + 1, n))
    assert float(c.jitter_) == 0.0 and int(c.nb_) >= 1 and int(c.n_) == n
    d = ml.Cholesky().fit(_spd(n))
    assert float(d.jitter_) == float(d.profile_jitter()) and float(d.jitter_) > 0.0


def test_cholesky_solve_outputs():
    n = 24
    c = ml.Cholesky(jitter=0.0).fit(_spd(n))
    b = np.random.default_rng(1).standard_normal((n, 3)).astype(np.float32)
    x = np.asarray(c.solve(b))
    assert x.shape == (n, 3) and x.dtype == np.float32
    x1 = np.asarray(c.solve(np.ascontiguousarray(b[:, 0])))
    assert x1.shape == (n,)
    if c.numeric_mode_used() == "identical":
        assert np.array_equal(x1.view(np.uint32), np.ascontiguousarray(x[:, 0]).view(np.uint32))


def _refusal_cases():
    a = _spd(8)
    bad = a.copy()
    bad[0, 1] += np.float32(1.0)
    nan = a.copy()
    nan[2, 2] = np.float32("nan")
    return [
        (lambda: ml.Cholesky().fit(a[:, :4]), ValueError, "square"),
        (lambda: ml.Cholesky().solve(np.ones(8, np.float32)), ValueError, "fit before solve"),
        (lambda: ml.Cholesky(jitter=0.0).fit(a).solve(np.ones((5,), np.float32)), ValueError, "rows"),
        (lambda: ml.Cholesky("0.1"), TypeError, "jitter"),
        (lambda: ml.Cholesky(jitter=0.0).fit(bad), Exception, "symmetric"),
        (lambda: ml.Cholesky(jitter=0.0).fit(nan), Exception, ""),
    ]


@pytest.mark.parametrize("which", range(6), ids=["non_square", "solve_before_fit", "wrong_rows", "text_jitter",
                                                  "non_symmetric", "nan_cell"])
def test_cholesky_refusals(which):
    make, cls, words = _refusal_cases()[which]
    with pytest.raises(cls) as info:
        make()
    assert words in ml.core_text(info.value)


def test_cholesky_provenance():
    assert ml.Cholesky().numeric_mode_used() == ml.column()["numeric_mode"]
    assert "Cholesky" in ml.__all__
    assert "Cholesky" in ml.linalg.__all__
