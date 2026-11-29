# SPDX-License-Identifier: Apache-2.0
"""mojolearn.pharmacometrics.simulate / expm and mojolearn.linalg.expm_multiply (lane pk-ode-1, 2026-11-29; lane
pkpd-unify-1: was test_pkpd.py over `mojolearn.pkpd`) at the Python API boundary: expm, expm_multiply and simulate, their
admission (shapes, names, ranges), refusals by name, the returned objects, and oracle values computed here in float64
with NumPy (a Taylor series with scaling and squaring; the three-compartment closed form through numpy.linalg.eig).
No SciPy. The kernels' exact checks are native (checks/native_tests/pkpd_check.mojo)."""
import numpy as np
import pytest

from mojolearn import linalg
from mojolearn import pharmacometrics as pmx


def test_one_home_and_linalg_reach_the_same_functions():
    # lane pkpd-unify-1: one public home; the matrix exponentials are also linear algebra
    import mojolearn
    assert pmx.expm is linalg.expm and pmx.expm_multiply is linalg.expm_multiply
    assert {"NonlinearMixedEffects", "simulate", "vpc", "npde", "expm", "expm_multiply"} <= set(pmx.__all__)
    assert mojolearn.NonlinearMixedEffects is pmx.NonlinearMixedEffects
    for gone in ("nlme", "pkpd"):
        with pytest.raises(AttributeError):
            getattr(mojolearn, gone)


def _expm64(a):
    """exp(a) in float64: scale by 2^-12, 30 Taylor terms, 12 squarings."""
    m = np.asarray(a, dtype=np.float64) / 4096.0
    acc = np.eye(m.shape[0])
    term = np.eye(m.shape[0])
    for k in range(1, 31):
        term = term @ m / k
        acc = acc + term
    for _ in range(12):
        acc = acc @ acc
    return acc


def _three_cmt(cl, v1, q2, v2, q3, v3):
    k10, k12, k21, k13, k31 = cl / v1, q2 / v1, q2 / v2, q3 / v1, q3 / v3
    return np.array([[-(k10 + k12 + k13), k21, k31], [k12, -k21, 0.0], [k13, 0.0, -k31]])


# ---------------------------------------------------------------- expm
def test_expm_rotation():
    e = np.asarray(pmx.expm(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)))
    assert e.shape == (2, 2) and e.dtype == np.float32
    np.testing.assert_allclose(e, [[np.cos(1), np.sin(1)], [-np.sin(1), np.cos(1)]], atol=1e-6)


@pytest.mark.parametrize("scale", [0.001, 0.05, 0.4, 1.5, 6.0, 40.0])
def test_expm_against_taylor(scale):
    a = np.random.default_rng(3).uniform(-1, 1, (5, 5)) * scale
    got = np.asarray(pmx.expm(a.astype(np.float32)), dtype=np.float64)
    want = _expm64(a.astype(np.float32))
    np.testing.assert_allclose(got, want, rtol=0, atol=5e-5 * np.abs(want).max())


def test_expm_stack_and_limits():
    a = np.random.default_rng(1).uniform(-0.5, 0.5, (3, 4, 4)).astype(np.float32)
    e = np.asarray(pmx.expm(a))
    assert e.shape == (3, 4, 4)
    for i in range(3):
        np.testing.assert_allclose(e[i], np.asarray(pmx.expm(a[i])), rtol=0, atol=0)
    np.asarray(pmx.expm(np.zeros((17, 17), dtype=np.float32)))
    with pytest.raises(ValueError, match="up to 17"):
        pmx.expm(np.zeros((18, 18), dtype=np.float32))
    with pytest.raises(ValueError, match="square"):
        pmx.expm(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        pmx.expm(np.array([[np.nan, 0.0], [0.0, 1.0]], dtype=np.float32))


# ---------------------------------------------------------------- expm_multiply
def test_expm_multiply_grid_and_input():
    k = np.array([[-1.0, 0.0], [1.0, -0.2]], dtype=np.float32)
    x0 = np.array([100.0, 0.0], dtype=np.float32)
    x = np.asarray(linalg.expm_multiply(k, x0, 0.0, 12.0, 5))
    assert x.shape == (5, 2)
    for i, t in enumerate(np.linspace(0.0, 12.0, 5)):
        np.testing.assert_allclose(x[i], _expm64(k * t) @ x0, rtol=2e-5, atol=1e-4)
    u = np.array([3.0, 0.0], dtype=np.float32)
    xi = np.asarray(linalg.expm_multiply(k, x0, t=2.0, u=u))
    aug = np.zeros((3, 3))
    aug[:2, :2] = k * 2.0
    aug[:2, 2] = u * 2.0
    want = (_expm64(aug) @ np.array([100.0, 0.0, 1.0]))[:2]
    assert xi.shape == (2,)
    np.testing.assert_allclose(xi, want, rtol=2e-5, atol=1e-4)
    assert np.asarray(linalg.expm_multiply(k, x0, t=[0.5, 1.0])).shape == (2, 2)
    assert np.asarray(linalg.expm_multiply(k, x0)).shape == (2,)


def test_expm_multiply_refusals():
    k = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="not both"):
        linalg.expm_multiply(k, np.ones(2, np.float32), 0.0, 1.0, 3, t=1.0)
    with pytest.raises(ValueError, match="all required"):
        linalg.expm_multiply(k, np.ones(2, np.float32), 0.0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        linalg.expm_multiply(k, np.ones(3, np.float32))


# ---------------------------------------------------------------- simulate
_P3 = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]


def test_estimator_model_names():
    # lane pmx-gaps-1: simulate takes NonlinearMixedEffects' model names and theta order (one model set)
    t = np.array([0.0, 0.5, 2.0, 8.0], dtype=np.float32)
    amt = [100.0, 0, 0, 0]
    one = np.asarray(pmx.simulate(t, amt=amt, model="one_compartment", params=[2.0, 20.0]).amounts)
    assert one.shape == (4, 1)
    np.testing.assert_allclose(one[1:, 0], 100.0 * np.exp(-0.1 * t[1:]), rtol=1e-5)
    # two_compartment_oral is the linear model of its rate matrix (depot, central, peripheral)
    ka, cl, v1, q, v2 = 1.2, 2.0, 10.0, 3.0, 30.0
    k = np.array([[-ka, 0, 0], [ka, -(cl / v1 + q / v1), q / v2], [0, q / v1, -q / v2]], np.float32)
    named = np.asarray(pmx.simulate(t, amt=amt, model="two_compartment_oral", params=[ka, cl, v1, q, v2]).amounts)
    lin = np.asarray(pmx.simulate(t, amt=amt, rate_matrix=k).amounts)
    assert named.shape == (4, 3)
    np.testing.assert_allclose(named, lin, rtol=1e-5, atol=1e-6)  # the rates are rounded once each way
    # three_compartment_oral (KA first) == three_compartment, route='oral' (KA last); six IV values accepted
    p7 = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 1.1]
    a = np.asarray(pmx.simulate(t, amt=amt, model="three_compartment_oral", params=[p7[6]] + p7[:6]).amounts)
    b = np.asarray(pmx.simulate(t, amt=amt, model="three_compartment", route="oral", params=p7).amounts)
    assert a.tobytes() == b.tobytes()
    c = np.asarray(pmx.simulate(t, amt=amt, model="three_compartment", params=p7[:6]).amounts)
    d = np.asarray(pmx.simulate(t, amt=amt, model="three_compartment", params=p7[:6] + [0.0]).amounts)
    assert c.tobytes() == d.tobytes()
    with pytest.raises(ValueError, match="takes params"):
        pmx.simulate(t, amt=amt, model="one_compartment", rate_matrix=np.eye(1, dtype=np.float32))
    with pytest.raises(ValueError, match="finite and positive"):
        pmx.simulate(t, amt=amt, model="two_compartment", params=[2.0, 10.0, 0.0, 30.0])
    with pytest.raises(ValueError, match="two_compartment_oral"):
        pmx.simulate(t, amt=amt, model="four_compartment", params=[1.0])


def test_three_compartment_bolus_oracle():
    t = np.array([0.0, 0.5, 2.0, 8.0, 24.0], dtype=np.float32)
    r = pmx.simulate(t, amt=[100.0, 0, 0, 0, 0], model="three_compartment", params=_P3)
    amounts = np.asarray(r.amounts)
    assert amounts.shape == (5, 3) and amounts.dtype == np.float32
    np.testing.assert_array_equal(amounts[0], 0.0)  # each record's state is before its own dose
    a = _three_cmt(*_P3[:6])
    for i in range(1, 5):
        np.testing.assert_allclose(amounts[i], _expm64(a * t[i])[:, 0] * 100.0, rtol=0, atol=2e-3)
    assert np.asarray(r.subject_starts).tolist() == [0]
    for name in ("nfev", "njev", "nlu", "nsteps"):
        assert np.asarray(getattr(r, name)).tolist() == [0]


def test_subjects_follow_id_changes():
    t = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    ids = np.array([7, 7, 3, 3, 7, 7])
    amt = np.array([100.0, 0, 50.0, 0, 100.0, 0], dtype=np.float32)
    r = pmx.simulate(t, amt=amt, id=ids, model="three_compartment", params=_P3)
    assert np.asarray(r.subject_starts).tolist() == [0, 2, 4]  # a new subject wherever ID changes (NONMEM)
    amounts = np.asarray(r.amounts)
    np.testing.assert_allclose(amounts[3], amounts[1] / 2.0, rtol=1e-6)
    np.testing.assert_array_equal(amounts[5], amounts[1])


def test_linear_methods_agree():
    k = np.array([[-1.0, 0.0, 0.0], [1.0, -0.45, 0.05], [0.0, 0.25, -0.05]], dtype=np.float32)
    t = np.array([0.0, 0.5, 3.0, 14.0, 16.0, 30.0], dtype=np.float32)
    kw = dict(amt=[100.0, 0, 0, 50.0, 0, 0], rate=[0.0, 0, 0, 10.0, 0, 0], cmt=[1, 1, 1, 2, 1, 1],
              ii=[12.0, 0, 0, 0, 0, 0], addl=[2, 0, 0, 0, 0, 0], rate_matrix=k)
    exact = np.asarray(pmx.simulate(t, **kw).amounts)
    rk = pmx.simulate(t, method="RK45", rtol=1e-6, atol=1e-7, **kw)
    bdf = pmx.simulate(t, method="BDF", rtol=1e-5, atol=1e-7, **kw)
    np.testing.assert_allclose(np.asarray(rk.amounts), exact, rtol=2e-3, atol=1e-3)
    np.testing.assert_allclose(np.asarray(bdf.amounts), exact, rtol=2e-3, atol=1e-3)
    assert np.asarray(rk.nfev)[0] > 0 and np.asarray(rk.nsteps)[0] > 0
    assert np.asarray(bdf.njev)[0] > 0 and np.asarray(bdf.nlu)[0] > 0


def test_steady_state_closed_form_and_iterated():
    t = np.array([0.0, 6.0], dtype=np.float32)
    kw = dict(amt=[100.0, 0.0], ii=[12.0, 0.0], ss=[1, 0])
    closed = np.asarray(pmx.simulate(t, model="three_compartment", params=_P3, **kw).amounts)
    iterated = np.asarray(pmx.simulate(t, rate_matrix=_three_cmt(*_P3[:6]).astype(np.float32), **kw).amounts)
    np.testing.assert_allclose(closed, iterated, rtol=1e-3, atol=1e-3)


def test_terms_and_dense_output():
    k = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    t = np.array([0.0, 1.0, 4.0, 10.0], dtype=np.float32)
    terms = [("michaelis_menten", (1,), (5.0, 2.0, 10.0))]
    a = pmx.simulate(t, amt=[200.0, 0, 0, 0], rate_matrix=k, terms=terms, rtol=1e-6, atol=1e-7)
    b = pmx.simulate(t, amt=[200.0, 0, 0, 0], rate_matrix=k, terms=terms, rtol=1e-6, atol=1e-7,
                      dense_output=False)
    np.testing.assert_allclose(np.asarray(a.amounts), np.asarray(b.amounts), rtol=2e-3, atol=1e-3)
    # the amount eliminated is below the linear bound Vmax * t
    assert np.asarray(a.amounts)[3].sum() > 200.0 - 5.0 * 10.0 - 1e-3


def test_simulate_refusals():
    t = np.array([0.0, 1.0], dtype=np.float32)
    with pytest.raises(ValueError, match="model must be"):
        pmx.simulate(t, model="two")
    with pytest.raises(ValueError, match="requires rate_matrix"):
        pmx.simulate(t)
    with pytest.raises(ValueError, match="requires params"):
        pmx.simulate(t, model="three_compartment")
    with pytest.raises(ValueError, match="need method='RK45'"):
        pmx.simulate(t, rate_matrix=np.eye(2, dtype=np.float32), method="expm",
                      terms=[("zero_order", (0,), (1.0,))])
    with pytest.raises(ValueError, match="unknown term"):
        pmx.simulate(t, rate_matrix=np.eye(2, dtype=np.float32), terms=[("hill", (0,), (1.0,))])
    with pytest.raises(ValueError, match="subject 0 \\(ID 1\\), record 1: a malformed record"):
        pmx.simulate(np.array([1.0, 0.0], dtype=np.float32), model="three_compartment", params=_P3)
    with pytest.raises(ValueError, match="malformed record"):
        pmx.simulate(t, amt=[10.0, 0.0], cmt=[5, 1], model="three_compartment", params=_P3)
    with pytest.raises(ValueError, match="malformed record"):
        pmx.simulate(t, amt=[10.0, 0.0], ss=[1, 0], model="three_compartment", params=_P3)
    with pytest.raises(ValueError, match="lag time"):
        pmx.simulate(t, amt=[10.0, 0.0], ii=[12.0, 0.0], ss=[2, 0], model="three_compartment", params=_P3,
                      lag=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="invalid parameter"):
        pmx.simulate(t, amt=[10.0, 0.0], model="three_compartment", params=[0.0] + _P3[1:])
    with pytest.raises(ValueError, match="one value per record"):
        pmx.simulate(t, amt=[10.0], model="three_compartment", params=_P3)
    with pytest.raises(ValueError, match="rtol"):
        pmx.simulate(t, rate_matrix=np.eye(2, dtype=np.float32), rtol=0.0)
