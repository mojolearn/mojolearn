# SPDX-License-Identifier: Apache-2.0
"""mojolearn.optimize at the Python API boundary (lane nf-lpqp, 2026-12-01): what solve_qp and linprog admit, refuse
and return. The expected values are the references' documented answers, stored here as literals (osqp's
documentation problem, scipy.optimize.linprog's documentation problem); the numerical checks of the solvers are
native (optimize/checks/optimize_suite.mojo). The comparison with osqp and scipy themselves is run outside the
package (no such dependency here)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import optimize

P0 = np.array([[4.0, 1.0], [1.0, 2.0]])
Q0 = np.array([1.0, 1.0])
A0 = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
L0 = np.array([1.0, 0.0, 0.0])
U0 = np.array([1.0, 0.7, 0.7])


def _a(x):
    return np.asarray(x)


# ---------------------------------------------------------------- solve_qp


def test_qp_doc_problem_and_result_object():
    res = optimize.solve_qp(P0, Q0, A0, L0, U0)
    assert isinstance(res, optimize.QPResult)
    assert isinstance(res.x, mojolearn.Array) and res.x.shape == (2,) and _a(res.x).dtype == np.float32
    assert res.y.shape == (3,)
    assert res.info.status == "solved" and res.info.status_val == 1
    assert isinstance(res.info.iter, int) and res.info.iter > 0
    np.testing.assert_allclose(_a(res.x), [0.3, 0.7], atol=5e-3)
    assert abs(res.info.obj_val - 1.88) < 1e-2
    for name in ("pri_res", "dua_res", "rho_estimate"):
        assert isinstance(getattr(res.info, name), float)


def test_qp_batch_shapes_and_sharing():
    qs = np.array([[1.0, 1.0], [-2.0, 0.5], [0.25, -1.0]])
    res = optimize.solve_qp(P0, qs, A0, L0, U0)
    assert res.x.shape == (3, 2) and res.y.shape == (3, 3)
    assert list(res.info.status) == ["solved"] * 3
    assert res.info.status_val.shape == (3,) and _a(res.info.status_val).dtype == np.int32
    # a problem solved in a batch is the problem solved alone, bit for bit
    one = optimize.solve_qp(P0, qs[1], A0, L0, U0)
    assert _a(res.x)[1].tobytes() == _a(one.x).tobytes()


def test_qp_bounds_default_and_no_constraints():
    res = optimize.solve_qp(np.diag([2.0, 4.0]), [-2.0, -8.0])
    assert res.y.shape == (0,)
    np.testing.assert_allclose(_a(res.x), [1.0, 2.0], atol=1e-3)
    # l None is -inf, u None is +inf
    res = optimize.solve_qp(np.eye(2), [-3.0, 1.0], np.eye(2), u=[1.0, 1.0])
    np.testing.assert_allclose(_a(res.x), [1.0, -1.0], atol=2e-3)


def test_qp_status_words():
    assert optimize.solve_qp(-np.eye(2), Q0).info.status_val == -7
    inf = np.inf
    pinf = optimize.solve_qp(np.eye(2), Q0, [[1.0, 1.0], [1.0, 1.0]], [2.0, -inf], [inf, 1.0])
    assert pinf.info.status == "primal infeasible" and np.isnan(_a(pinf.x)).all()
    dinf = optimize.solve_qp(np.zeros((2, 2)), [-1.0, 0.0], np.eye(2), [0.0, 0.0], [inf, inf])
    assert dinf.info.status == "dual infeasible"
    cap = optimize.solve_qp(P0, Q0, A0, L0, U0, max_iter=7, check_termination=0)
    assert cap.info.status_val == -2 and cap.info.iter == 7


def test_qp_input_not_modified():
    P = P0.copy()
    q = Q0.copy()
    optimize.solve_qp(P, q, A0, L0, U0)
    assert (P == P0).all() and (q == Q0).all()


@pytest.mark.parametrize("kw, exc, words", [
    (dict(rho=0.0), ValueError, "rho must be positive"),
    (dict(sigma=-1.0), ValueError, "sigma must be positive"),
    (dict(alpha=2.0), ValueError, "alpha must be in (0, 2)"),
    (dict(eps_abs=0.0, eps_rel=0.0), ValueError, "cannot both be zero"),
    (dict(max_iter=0), ValueError, "max_iter"),
    (dict(adaptive_rho_interval=0), ValueError, "never reads a clock"),
    (dict(adaptive_rho_tolerance=0.5), ValueError, "at least 1"),
    (dict(polish=True), NotImplementedError, "polish=True"),
    (dict(verbose=True), NotImplementedError, "verbose=True"),
    (dict(max_iter=10.0), TypeError, "max_iter must be an int"),
    (dict(adaptive_rho="yes"), TypeError, "adaptive_rho must be True or False"),
])
def test_qp_setting_refusals(kw, exc, words):
    with pytest.raises(exc, match=words.replace("(", r"\(").replace(")", r"\)")):
        optimize.solve_qp(P0, Q0, A0, L0, U0, **kw)


def test_qp_data_refusals():
    with pytest.raises(ValueError, match="lower bound must be lower"):
        optimize.solve_qp(P0, Q0, A0, U0, L0)
    with pytest.raises(ValueError, match="l and u need A"):
        optimize.solve_qp(P0, Q0, None, L0, U0)
    with pytest.raises(ValueError, match="P's rows"):
        optimize.solve_qp(np.eye(3), Q0)
    with pytest.raises(ValueError, match="A's columns"):
        optimize.solve_qp(P0, Q0, np.ones((3, 3)), L0, U0)
    with pytest.raises(ValueError, match="batch of"):
        optimize.solve_qp(P0, np.ones((3, 2)), np.ones((2, 3, 2)), L0, U0)
    with pytest.raises((TypeError, ValueError)):
        optimize.solve_qp(P0, ["a", "b"])


def test_qp_device_words():
    with pytest.raises((TypeError, ValueError)):
        optimize.solve_qp(P0, Q0, device="tpu")


# ---------------------------------------------------------------- linprog

DOC = dict(c=[-1.0, 4.0], A_ub=[[-3.0, 1.0], [1.0, 2.0]], b_ub=[6.0, 4.0], bounds=[(None, None), (-3.0, None)])


def test_linprog_simplex_doc_problem_and_result_object():
    res = optimize.linprog(**DOC)
    assert isinstance(res, optimize.OptimizeResult) and isinstance(res, dict)
    assert res.status == 0 and res.success is True and res["fun"] == res.fun
    assert res.message == "Optimization terminated successfully."
    assert res.fun == -22.0 and list(_a(res.x)) == [10.0, -3.0]
    assert _a(res.x).dtype == np.float64
    assert res.slack.shape == (2,) and res.con.shape == (0,)
    assert res.ineqlin.residual.shape == (2,) and res.ineqlin.marginals.shape == (2,)
    assert res.eqlin.marginals.shape == (0,)
    assert isinstance(res.nit, int)


def test_linprog_method_spellings_and_pdlp():
    assert optimize.linprog(**DOC, method="revised simplex").fun == -22.0
    res = optimize.linprog(**DOC, method="pdlp")
    assert res.status == 0 and _a(res.x).dtype == np.float32
    np.testing.assert_allclose(_a(res.x), [10.0, -3.0], atol=1e-2)


def test_linprog_status_words():
    assert optimize.linprog([1.0, 1.0], A_ub=[[1.0, 1.0]], b_ub=[-1.0]).status == 2
    assert optimize.linprog([-1.0, 0.0], A_ub=[[1.0, -1.0]], b_ub=[1.0]).status == 3
    assert optimize.linprog(**DOC, options={"maxiter": 0}).status == 1


def test_linprog_batch():
    cs = np.array([[-1.0, 4.0], [-1.0, 3.0], [0.0, 1.0]])
    res = optimize.linprog(cs, A_ub=DOC["A_ub"], b_ub=DOC["b_ub"], bounds=DOC["bounds"])
    assert res.x.shape == (3, 2) and res.fun.shape == (3,) and len(res.message) == 3
    assert res.status.shape == (3,) and res.slack.shape == (3, 2)


@pytest.mark.parametrize("kw, exc, words", [
    (dict(method="highs"), ValueError, "not available"),
    (dict(method="interior-point"), ValueError, "not available"),
    (dict(callback=print), TypeError, "callback must be None"),
    (dict(x0=[0.0, 0.0]), NotImplementedError, "x0"),
    (dict(integrality=[1, 0]), NotImplementedError, "integrality"),
    (dict(options={"bogus": 1}), ValueError, "unknown key"),
    (dict(options={"bland": False}), NotImplementedError, "Bland"),
    (dict(options={"presolve": True}), NotImplementedError, "presolve"),
    (dict(options={"disp": True}), NotImplementedError, "disp"),
    (dict(options=[1]), TypeError, "options must be a dict"),
    (dict(method="pdlp", options={"step_size_factor": 1.5}), ValueError, "step_size_factor"),
    (dict(method="pdlp", options={"tol": 1e-3}), ValueError, "unknown key"),
])
def test_linprog_refusals(kw, exc, words):
    args = dict(DOC)
    args.update(kw)
    with pytest.raises(exc, match=words):
        optimize.linprog(**args)


def test_linprog_device_gpu():
    # The simplex method runs on the GPU since 81e39c1084 (cov-nf-b GPU-gap: one body, batched); the row of
    # test_linprog_refusals that refused device="gpu" ('no GPU implementation') predates it (lane tfix2-misc).
    # Refused only on a CPU-only installation; elsewhere the GPU column answers the host column's words.
    if str(mojolearn.vendor()) == "cpu":
        with pytest.raises(ValueError, match="gpu|GPU"):
            optimize.linprog(**DOC, device="gpu")
    else:
        gpu = optimize.linprog(**DOC, device="gpu")
        cpu = optimize.linprog(**DOC, device="cpu")
        assert np.asarray(gpu.x).tobytes() == np.asarray(cpu.x).tobytes()


def test_linprog_bounds_and_pairs():
    with pytest.raises(ValueError, match="A_ub and b_ub"):
        optimize.linprog([1.0, 1.0], A_ub=[[1.0, 1.0]])
    with pytest.raises(ValueError, match="invalid bounds"):
        optimize.linprog([1.0, 1.0], bounds=(2.0, 1.0))
    with pytest.raises(ValueError, match="pairs for"):
        optimize.linprog([1.0, 1.0, 1.0], bounds=[(0, 1), (0, 1)])
    # None is (0, None) for every variable
    assert optimize.linprog([1.0, 1.0], bounds=None).fun == 0.0


# ---------------------------------------------------------------- minimize


def test_minimize_rosenbrock_and_result_object():
    res = optimize.minimize("rosenbrock", [-1.2, 1.0])
    assert isinstance(res, optimize.OptimizeResult)
    assert res.x.shape == (2,) and _a(res.x).dtype == np.float32 and res.jac.shape == (2,)
    assert res.status == 0 and res.success is True
    assert isinstance(res.nit, int) and isinstance(res.nfev, int) and isinstance(res.fun, float)
    np.testing.assert_allclose(_a(res.x), [1.0, 1.0], atol=2e-2)
    nm = optimize.minimize("rosenbrock", [-1.2, 1.0], method="Nelder-Mead")
    assert "jac" not in nm
    np.testing.assert_allclose(_a(nm.x), [1.0, 1.0], atol=2e-2)


def test_minimize_data_objectives_and_batch():
    res = optimize.minimize("quadratic", [0.0, 0.0], args=(np.diag([2.0, 4.0]), [2.0, 8.0]))
    np.testing.assert_allclose(_a(res.x), [1.0, 2.0], atol=1e-3)
    starts = np.array([[0.0, 0.0], [3.0, -1.0], [-2.0, 5.0]])
    many = optimize.minimize("least_squares", starts, args=(np.eye(2), [1.0, 2.0]))
    assert many.x.shape == (3, 2) and many.fun.shape == (3,) and len(many.message) == 3
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([1.0, 0.0, 1.0])
    assert optimize.minimize("logistic", [0.0, 0.0], args=(X, y, 0.5)).x.shape == (2,)


@pytest.mark.parametrize("kw, exc, words", [
    (dict(fun=lambda x: 0.0), TypeError, "never called"),
    (dict(fun="sphere"), ValueError, "unknown objective"),
    (dict(method="BFGS"), ValueError, "not available"),
    (dict(jac=lambda x: x), TypeError, "jac must be None or True"),
    (dict(method="Nelder-Mead", jac=True), TypeError, "jac must be None or True"),
    (dict(bounds=[(0, 1), (0, 1)]), NotImplementedError, "bounds"),
    (dict(options={"maxfun": 10}), ValueError, "unknown key"),
    (dict(options={"disp": True}), NotImplementedError, "disp"),
    (dict(method="Nelder-Mead", options={"adaptive": True}), NotImplementedError, "adaptive"),
    (dict(args=(np.eye(2),)), ValueError, "data arrays"),
])
def test_minimize_refusals(kw, exc, words):
    call = dict(fun="rosenbrock", x0=[-1.2, 1.0])
    call.update(kw)
    with pytest.raises(exc, match=words):
        optimize.minimize(**call)
