# SPDX-License-Identifier: Apache-2.0
"""mojolearn.pharmacometrics simulate / expm and mojolearn.linalg.expm_multiply at the Python boundary, through the
shipped adapter over the C library (audit parity-tests E, chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_pmx_numerics.py (last held at e8b04101e1^). The numerics
are native (src/checks/native_tests/pkpd_check.mojo: the rotation, the 3-compartment bolus, steady states, lag, the ODE
solvers; parity_pmx_expm.mojo: expm at six scales); these keep the public surface: the two homes of the matrix
exponentials, the returned shapes, dtypes and objects, the route equalities (a model name against its rate matrix, the
oral alias, six against seven values, a grid row against its single time, dense output on and off), the literal
one-compartment amounts and every refusal the old test listed. src/capi/tests/function_conformance_pharmacometrics.json
holds a further five. No reference is computed with NumPy math: the literals are written out. Independent tests
(pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

pmx = ml.pharmacometrics
linalg = ml.linalg

_P3 = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]


def test_one_home_and_linalg_reach_the_same_functions():
    a = np.array([[0.0, 1.0], [-0.5, 0.2]], dtype=np.float32)
    assert np.asarray(pmx.expm(a)).tobytes() == np.asarray(linalg.expm(a)).tobytes()
    x0 = np.array([1.0, 2.0], dtype=np.float32)
    assert np.asarray(pmx.expm_multiply(a, x0, t=0.5)).tobytes() == \
        np.asarray(linalg.expm_multiply(a, x0, t=0.5)).tobytes()
    assert {"NonlinearMixedEffects", "simulate", "vpc", "npde", "expm", "expm_multiply"} <= set(pmx.__all__)
    assert ml.NonlinearMixedEffects is pmx.NonlinearMixedEffects
    for gone in ("nlme", "pkpd"):
        with pytest.raises(AttributeError):
            getattr(ml, gone)


# ---------------------------------------------------------------- expm

def test_expm_returns_the_input_shape_and_float32():
    e = np.asarray(pmx.expm(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)))
    assert e.shape == (2, 2) and e.dtype == np.float32


def test_expm_stack_and_limits():
    a = np.random.default_rng(1).uniform(-0.5, 0.5, (3, 4, 4)).astype(np.float32)
    e = np.asarray(pmx.expm(a))
    assert e.shape == (3, 4, 4)
    for i in range(3):  # driver-loop: over the stack's three matrices
        assert e[i].tobytes() == np.asarray(pmx.expm(np.ascontiguousarray(a[i]))).tobytes(), i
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
    assert x[0].tolist() == [100.0, 0.0]  # exp(0) x0 = x0
    for i, t in enumerate((0.0, 3.0, 6.0, 9.0, 12.0)):  # driver-loop: the grid's five times
        one = np.asarray(linalg.expm_multiply(k, x0, t=t))
        assert np.allclose(x[i], one, rtol=2e-5, atol=1e-4), (i, x[i], one)
    u = np.array([3.0, 0.0], dtype=np.float32)
    assert np.asarray(linalg.expm_multiply(k, x0, t=2.0, u=u)).shape == (2,)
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

def test_estimator_model_names():
    t = np.array([0.0, 0.5, 2.0, 8.0], dtype=np.float32)
    amt = [100.0, 0, 0, 0]
    one = np.asarray(pmx.simulate(t, amt=amt, model="one_compartment", params=[2.0, 20.0]).amounts)
    assert one.shape == (4, 1)
    # 100 exp(-(CL / V) t), CL / V = 0.1, at t = 0.5, 2, 8 (written out)
    assert np.allclose(one[1:, 0], [95.1229424500714, 81.8730753077982, 44.9328964117222], rtol=1e-5, atol=0)
    ka, cl, v1, q, v2 = 1.2, 2.0, 10.0, 3.0, 30.0
    k = np.array([[-ka, 0, 0], [ka, -(cl / v1 + q / v1), q / v2], [0, q / v1, -q / v2]], np.float32)
    named = np.asarray(pmx.simulate(t, amt=amt, model="two_compartment_oral", params=[ka, cl, v1, q, v2]).amounts)
    lin = np.asarray(pmx.simulate(t, amt=amt, rate_matrix=k).amounts)
    assert named.shape == (4, 3)
    assert np.allclose(named, lin, rtol=1e-5, atol=1e-6)  # the rates are rounded once each way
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


def test_three_compartment_bolus_result_object():
    t = np.array([0.0, 0.5, 2.0, 8.0, 24.0], dtype=np.float32)
    r = pmx.simulate(t, amt=[100.0, 0, 0, 0, 0], model="three_compartment", params=_P3)
    amounts = np.asarray(r.amounts)
    assert amounts.shape == (5, 3) and amounts.dtype == np.float32
    assert amounts[0].tolist() == [0.0, 0.0, 0.0]  # each record's state is before its own dose
    assert np.asarray(r.subject_starts).tolist() == [0]
    for name in ("nfev", "njev", "nlu", "nsteps"):
        assert np.asarray(getattr(r, name)).tolist() == [0], name


def test_subjects_follow_id_changes():
    t = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    ids = np.array([7, 7, 3, 3, 7, 7])
    amt = np.array([100.0, 0, 50.0, 0, 100.0, 0], dtype=np.float32)
    r = pmx.simulate(t, amt=amt, id=ids, model="three_compartment", params=_P3)
    assert np.asarray(r.subject_starts).tolist() == [0, 2, 4]  # a new subject wherever ID changes (NONMEM)
    amounts = np.asarray(r.amounts)
    assert np.allclose(amounts[3] * 2.0, amounts[1], rtol=1e-6, atol=0)  # half the dose, half the amounts (linear)
    assert amounts[5].tobytes() == amounts[1].tobytes()


def test_linear_methods_report_their_work():
    k = np.array([[-1.0, 0.0, 0.0], [1.0, -0.45, 0.05], [0.0, 0.25, -0.05]], dtype=np.float32)
    t = np.array([0.0, 0.5, 3.0, 14.0, 16.0, 30.0], dtype=np.float32)
    kw = dict(amt=[100.0, 0, 0, 50.0, 0, 0], rate=[0.0, 0, 0, 10.0, 0, 0], cmt=[1, 1, 1, 2, 1, 1],
              ii=[12.0, 0, 0, 0, 0, 0], addl=[2, 0, 0, 0, 0, 0], rate_matrix=k)
    exact = np.asarray(pmx.simulate(t, **kw).amounts)
    rk = pmx.simulate(t, method="RK45", rtol=1e-6, atol=1e-7, **kw)
    bdf = pmx.simulate(t, method="BDF", rtol=1e-5, atol=1e-7, **kw)
    assert np.allclose(np.asarray(rk.amounts), exact, rtol=2e-3, atol=1e-3)
    assert np.allclose(np.asarray(bdf.amounts), exact, rtol=2e-3, atol=1e-3)
    assert np.asarray(rk.nfev)[0] > 0 and np.asarray(rk.nsteps)[0] > 0
    assert np.asarray(bdf.njev)[0] > 0 and np.asarray(bdf.nlu)[0] > 0


def test_terms_and_dense_output():
    k = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    t = np.array([0.0, 1.0, 4.0, 10.0], dtype=np.float32)
    terms = [("michaelis_menten", (1,), (5.0, 2.0, 10.0))]
    a = pmx.simulate(t, amt=[200.0, 0, 0, 0], rate_matrix=k, terms=terms, rtol=1e-6, atol=1e-7)
    b = pmx.simulate(t, amt=[200.0, 0, 0, 0], rate_matrix=k, terms=terms, rtol=1e-6, atol=1e-7,
                     dense_output=False)
    assert np.allclose(np.asarray(a.amounts), np.asarray(b.amounts), rtol=2e-3, atol=1e-3)
    # the amount eliminated is below the linear bound Vmax * t = 50
    assert float(np.asarray(a.amounts)[3].sum()) > 150.0 - 1e-3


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
