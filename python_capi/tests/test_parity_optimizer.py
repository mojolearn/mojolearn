# SPDX-License-Identifier: Apache-2.0
"""ops.Session's optimizers and mojolearn.optimize (solve_qp, linprog, minimize, UserObjective) at the Python
boundary: what the old package's bindings/mojolearn/tests/test_ops_optimizer.py, test_optimize_boundary.py and
test_optimize_usermodel.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E,
chunk 5): the Python types of the results (handles, scalars, dicts, arrays and their dtypes), the result objects and
their fields, the refusals with their exception classes, batches, and arrays that outlive their Session.

The numerics are native: src/checks/native_tests/ops_optimizer.mojo, ops_optimizer_requests.mojo and
core_ops_session_blocks.mojo (the optimizers), src/optimize/checks/optimize_suite.mojo through optimize_check.mojo
(the solvers on the documentation problems), src/optimize/checks/usermodel_checks.mojo (the user bowl), and
src/checks/native_tests/parity_optimizer.mojo (the settings the Session refuses). Expected values here are the
literals the old tests asserted (the references' documented answers); nothing is computed with NumPy.
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ops = ml.ops
optimize = ml.optimize


def _a(x):
    return np.asarray(x)


# ---------------------------------------------------------------- Session optimizers


def _tensors(s, weights=None):
    if weights is None:
        weights = np.array([[0.25, -0.125], [0.5, 0.25]], dtype=np.float32)
    w = s.tensor(weights, requires_grad=True)
    x = s.tensor(np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float32))
    y = s.tensor(np.zeros((2, 2), dtype=np.float32))
    return w, x, y


def _backward(s, w, x, y, *, accumulate=False):
    s.backward(s.mse(s.matmul(x, w), y), accumulate=accumulate)


CASES = {
    "sgd_step_schedule": ("sgd", dict(lr=0.05, schedule="step", step_size=2, gamma=0.5)),
    "sgd_nesterov": ("sgd", dict(lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.01)),
    "adam": ("adam", dict(lr=0.01)),
    "adam_exponential": ("adam", dict(lr=0.02, schedule="exponential", gamma=0.9, weight_decay=0.001)),
    "adamw": ("adamw", dict(lr=0.01, weight_decay=0.05, beta1=0.8, beta2=0.99)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_session_optimizer_options_and_output_publication(case):
    kind, options = CASES[case]
    with ops.Session(record=True) as s:
        w, x, y = _tensors(s)
        opt = s.optimizer(kind, **options)
        assert type(opt) is int
        _backward(s, w, x, y)
        s.step(opt, [w])
        result = s.numpy(w)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32 and result.shape == (2, 2)
        state = s.optimizer_state(opt, w)
        assert type(state) is dict and type(state["step"]) is int
        assert state["step"] == 1


def test_session_learning_rate_is_a_python_float():
    with ops.Session(record=True) as s:
        opt = s.optimizer("sgd", lr=0.1, schedule="step", step_size=2, gamma=0.5)
        assert type(s.learning_rate(opt)) is float
        s.scheduler_step(opt)
        assert type(s.learning_rate(opt)) is float


@pytest.mark.parametrize("kind,opts", [("adam", dict(lr=0.01)), ("sgd", dict(lr=0.05, momentum=0.9))])
def test_session_optimizer_checkpoint_dict_and_owner_boundary(kind, opts):
    buffer_keys = {"exp_avg", "exp_avg_sq"} if kind == "adam" else {"momentum_buffer"}
    scalar_keys = {"step", "beta1_power", "beta2_power"} if kind == "adam" else {"step"}
    with ops.Session(record=True) as s:
        w, x, y = _tensors(s)
        opt = s.optimizer(kind, **opts)
        _backward(s, w, x, y)
        s.step(opt, w)
        state = s.optimizer_state(opt, w)
        assert type(state) is dict and set(state) == buffer_keys | scalar_keys
        assert type(state["step"]) is int and state["step"] == 1
        for key in scalar_keys - {"step"}:
            assert type(state[key]) is float
        weights = s.numpy(w)
        saved = {key: s.numpy(value) if key in buffer_keys else value for key, value in state.items()}
        for key in buffer_keys:
            assert type(state[key]) is int
            assert isinstance(saved[key], np.ndarray)
            assert saved[key].shape == (2, 2) and saved[key].dtype == np.float32
        snapshot_bytes = {key: saved[key].tobytes() for key in buffer_keys}
    # these arrays must remain owned after the exporting Session closes
    with ops.Session(record=True) as s:
        w, x, y = _tensors(s, weights)
        opt = s.optimizer(kind, **opts)
        restored = {key: s.tensor(value) if key in buffer_keys else value for key, value in saved.items()}
        s.load_optimizer_state(opt, w, restored)
        assert s.optimizer_state(opt, w)["step"] == 1
        _backward(s, w, x, y)
        s.step(opt, [w])
        assert s.optimizer_state(opt, w)["step"] == 2
    assert {key: saved[key].tobytes() for key in buffer_keys} == snapshot_bytes


def test_session_step_refusal_classes():
    with ops.Session(record=True) as s:
        w = s.tensor(np.ones((2, 2), dtype=np.float32), requires_grad=True)
        c = s.tensor(np.ones((2, 2), dtype=np.float32))
        opt = s.optimizer("adam")
        s.backward(s.sum(s.matmul(c, w)))
        with pytest.raises(ValueError):
            s.step(opt + 1, [w])               # not an optimizer of this session
        with pytest.raises(Exception, match="Nesterov"):
            s.optimizer("sgd", nesterov=True)   # Nesterov without momentum
        with pytest.raises(Exception, match="learning rate"):
            s.optimizer("adam", lr=0.0)
        for kind in ("lion", "adamax", "nadam"):
            assert type(s.optimizer(kind)) is int
        with pytest.raises(ValueError):
            s.optimizer("not_an_optimizer")
        s.step(opt, w)
        assert s.optimizer_state(opt, w)["step"] == 1


# ---------------------------------------------------------------- solve_qp

P0 = np.array([[4.0, 1.0], [1.0, 2.0]])
Q0 = np.array([1.0, 1.0])
A0 = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
L0 = np.array([1.0, 0.0, 0.0])
U0 = np.array([1.0, 0.7, 0.7])


def test_qp_doc_problem_and_result_object():
    res = optimize.solve_qp(P0, Q0, A0, L0, U0)
    assert isinstance(res, optimize.QPResult)
    assert isinstance(res.x, ml.Array) and res.x.shape == (2,) and _a(res.x).dtype == np.float32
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
    (dict(adaptive_rho_interval=0), ValueError, "never reads"),
    (dict(adaptive_rho_tolerance=0.5), ValueError, "at least 1"),
    (dict(polish=True), NotImplementedError, "polish=True"),
    (dict(verbose=True), NotImplementedError, "verbose=True"),
    (dict(max_iter=10.0), TypeError, "max_iter must be an int"),
    (dict(adaptive_rho="yes"), TypeError, "adaptive_rho"),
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
    (dict(options={"bland": False}), NotImplementedError, "bland"),
    (dict(options={"presolve": True}), NotImplementedError, "presolve"),
    (dict(options={"disp": True}), NotImplementedError, "disp"),
    (dict(options=[1]), TypeError, "options"),
    (dict(method="pdlp", options={"step_size_factor": 1.5}), ValueError, "step_size_factor"),
    (dict(method="pdlp", options={"tol": 1e-3}), ValueError, "unknown key"),
])
def test_linprog_refusals(kw, exc, words):
    args = dict(DOC)
    args.update(kw)
    with pytest.raises(exc, match=words):
        optimize.linprog(**args)


def test_linprog_device_gpu():
    if str(ml.vendor()) == "cpu":
        with pytest.raises(ValueError, match="gpu|GPU"):
            optimize.linprog(**DOC, device="gpu")
    else:
        gpu = optimize.linprog(**DOC, device="gpu")
        cpu = optimize.linprog(**DOC, device="cpu")
        assert _a(gpu.x).tobytes() == _a(cpu.x).tobytes()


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


# ---------------------------------------------------------------- UserObjective

# 1/2 sum((x - c)^2), x (2,), c (2,) a parameter (the record words of mojolearn.ops Program.save)
BOWL_INTS = [1, 1, 1, 2, 1, 1, 2, 4,
             3, 2, 0, -1, 0, 0,
             4, 2, 1, 1, 0, 0,
             15, 1, 2, 1, -1, 0,
             12, 1, 3, 0, 1,
             1, 4, 2, 1, 1]


def _bowl():
    return optimize.UserObjective((np.array(BOWL_INTS, np.int64), np.array([0.5], np.float32),
                                   np.array([1.0, -2.0], np.float32)))


def test_user_objective_result_object():
    r = optimize.minimize(_bowl(), np.zeros(2, np.float32))
    assert r.success and r.x.shape == (2,) and r.jac.shape == (2,)
    np.testing.assert_allclose(_a(r.x), [1.0, -2.0], atol=1e-3)
    s = optimize.minimize(_bowl(), np.zeros(2, np.float32), method="Nelder-Mead")
    np.testing.assert_allclose(_a(s.x), [1.0, -2.0], atol=1e-2)


def test_user_objective_batch_of_starts():
    r = optimize.minimize(_bowl(), np.array([[0.0, 0.0], [3.0, 3.0], [-1.0, 2.0]], np.float32))
    assert r.x.shape == (3, 2) and r.fun.shape == (3,)


def test_user_objective_refusals():
    with pytest.raises(TypeError, match="never called"):
        optimize.minimize(lambda x: float((x * x).sum()), np.zeros(2, np.float32))
    with pytest.raises(ValueError, match="variables"):
        optimize.minimize(_bowl(), np.zeros(3, np.float32))
    with pytest.raises(ValueError, match="data arrays"):
        optimize.minimize(_bowl(), np.zeros(2, np.float32), args=(np.zeros(2, np.float32),))
    with pytest.raises(TypeError, match="never run|program"):
        optimize.minimize(optimize.UserObjective(lambda x: x), np.zeros(2, np.float32))
