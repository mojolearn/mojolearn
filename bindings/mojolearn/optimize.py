# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-lpqp, 2026-12-01): the Python door of the optimize family. Each public function is ONE
# native call, `_DOOR(op, args, _CONTEXT)`: the compiled door `x_optimize_call` (bindings/optimize_door.mojo, in both
# optimize bindings) admits the arguments, makes every refusal, selects the image that runs the call
# (`_mojolearn_x_optimize`, or its CPU column `_mojolearn_x_optimize_host` for device="cpu") and runs its table "mojolearn.optimize.v1" (optimize/words.mojo) with the GIL released. Python here only
# forwards the arguments and holds the result classes; the operation codes are the door's `OPT_DOOR_*`.
"""Quadratic and linear programming and general minimization: OSQP's ADMM for quadratic programs, the simplex method
and PDLP for linear programs, and L-BFGS and Nelder-Mead over built-in objectives, each on one problem or on a batch
of problems of the same shape at once.

The functions follow the libraries their users know:

* :func:`solve_qp` is ``osqp.OSQP().setup(P, q, A, l, u, **settings).solve()``: the same settings, defaults and
  results (``x``, ``y`` and ``info``).
* :func:`linprog` is ``scipy.optimize.linprog``: the same arguments and the same :class:`OptimizeResult`, with
  ``method='simplex'`` (the revised simplex method with Bland's rule) or ``method='pdlp'`` (the restarted
  primal-dual hybrid gradient of Google's PDLP).
* :func:`minimize` is ``scipy.optimize.minimize`` with ``method='L-BFGS-B'`` or ``'Nelder-Mead'`` over a built-in
  objective family named by ``fun`` (a Python function is never called during a solve).

Arrays are dense. Every array argument may carry a leading batch axis: the problems of a batch are solved together
(on the GPU, one problem per thread), and an argument without the axis is shared by every problem. The quadratic
programs and PDLP compute in float32 and return float32 ``mojolearn.Array`` results; the simplex method computes in
float64. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> P = np.array([[4.0, 1.0], [1.0, 2.0]])
>>> q = np.array([1.0, 1.0])
>>> A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
>>> res = mojolearn.optimize.solve_qp(P, q, A, l=[1.0, 0.0, 0.0], u=[1.0, 0.7, 0.7])
>>> res.info.status
'solved'
>>> lp = mojolearn.optimize.linprog([-1.0, 4.0], A_ub=[[-3.0, 1.0], [1.0, 2.0]], b_ub=[6.0, 4.0],
...                                 bounds=[(None, None), (-3.0, None)])
>>> lp.status
0
"""
from . import _backend as _optimize_backend
from . import _native_family_bridge as _optimize_bridge
from ._mode import CheckMixin as _CheckMixin
from . import _digest_rows_optimize  # noqa: F401 - this family's digest rows, at its import (lane cov-nf-b)

from ._optimize_usermodel import UserObjective  # lane nf-usermodels (2026-12-01): an objective stated as a program

__all__ = ["solve_qp", "linprog", "minimize", "OptimizeResult", "QPResult", "QPInfo", "UserObjective"]

# The optimize bindings (the GPU image and its CPU identical image), connected once, at this module's import, never
# on a call.
_optimize_bridge.connect_bindings("_mojolearn_x_optimize")
_CONTEXT = _optimize_bridge.shared_context()


def _connect():
    # glue: the door of the default tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_optimize"][_optimize_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.optimize needs the compiled _mojolearn_x_optimize binding: " + reason)
        return unavailable
    return record[0].x_optimize_call


_DOOR = _connect()


class OptimizeResult(dict, _CheckMixin):
    """The result of :func:`linprog`, as ``scipy.optimize.OptimizeResult``: a dict whose keys are also attributes.

    Attributes
    ----------
    x : mojolearn.Array
        The solution, shape ``(n,)`` (``(B, n)`` for a batch).
    fun : float
        The objective ``c @ x`` (an array of B values for a batch).
    slack : mojolearn.Array
        ``b_ub - A_ub @ x``.
    con : mojolearn.Array
        ``b_eq - A_eq @ x``.
    success : bool
        True when the method found an optimal solution (a list for a batch).
    status : int
        0 optimal, 1 iteration limit, 2 infeasible, 3 unbounded, 4 numerical difficulties (scipy's codes).
    message : str
        The status in words.
    nit : int
        The iterations (simplex pivots, or PDLP iterations).
    ineqlin, eqlin : OptimizeResult
        ``residual`` (the slack, or con) and ``marginals``: the sensitivity of ``fun`` to each right-hand side.
    digest_ : str
        The hash of what the solve answered (``x``, ``fun``, ``slack``, ``con``, ``status``, ``success``, ``jac`` and
        the ``ineqlin`` / ``eqlin`` arrays), the same on every device for the same problem. ``training_digest_``
        hashes how it ran (``nit``, ``nfev``, ``message``).
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __dir__(self):
        return list(self.keys())


class QPInfo(_CheckMixin):
    """Solver information of :func:`solve_qp`, as osqp's ``results.info``.

    Attributes
    ----------
    status : str
        ``'solved'``, ``'maximum iterations reached'``, ``'primal infeasible'``, ``'dual infeasible'`` or
        ``'problem non convex'`` (a list for a batch).
    status_val : int
        osqp's status code: 1, -2, -3, -4 or -7.
    iter : int
        ADMM iterations performed.
    obj_val : float
        The objective ``1/2 x'Px + q'x`` at ``x``.
    pri_res, dua_res : float
        The primal and dual residuals (max-norms) at the last termination check.
    rho_estimate : float
        The step size rho at the end.
    """

    def __init__(self):
        # glue: once per solve, where solve_qp builds its result: the answers are osqp's fields without the fitted
        # "_" suffix, so the flag tells `digest_` the object holds a result (_digest_rows_optimize.py).
        self._mojolearn_fitted = True


class QPResult(_CheckMixin):
    """The result of :func:`solve_qp`, as osqp's results object.

    Attributes
    ----------
    x : mojolearn.Array
        The primal solution, shape ``(n,)`` (``(B, n)`` for a batch); NaN for an infeasible or non-convex problem.
    y : mojolearn.Array
        The multipliers of ``l <= Ax <= u``, shape ``(m,)`` (``(B, m)``).
    info : QPInfo
        Solver information.
    digest_ : str
        The hash of the answer: ``x``, ``y``, the status code and the objective. The same problem solved on any
        device gives the same `digest_` in ``'identical'`` mode, so two solves can be compared by one string.
    training_digest_ : str
        The hash of how the solve ran: the iterations, the last residuals and the final rho.
    """

    def __init__(self):
        self.info = QPInfo()
        # glue: see QPInfo.__init__ (the digest flag of a result object)
        self._mojolearn_fitted = True


def solve_qp(P, q, A=None, l=None, u=None, *, rho=0.1, sigma=1e-6, alpha=1.6, eps_abs=1e-3, eps_rel=1e-3,
             eps_prim_inf=1e-4, eps_dual_inf=1e-4, max_iter=4000, scaling=10, adaptive_rho=True,
             adaptive_rho_interval=25, adaptive_rho_tolerance=5.0, check_termination=25, polish=False,
             verbose=False, numeric_mode=None, device=None):
    """Solve the quadratic program ``minimize 1/2 x'Px + q'x subject to l <= Ax <= u`` by OSQP's ADMM.

    The settings are osqp's, with its defaults. The reduced KKT matrix is factored by a dense Cholesky
    decomposition once (and again when rho changes), and every iteration is one pair of triangular solves.

    Parameters
    ----------
    P : array_like of shape (n, n) or (B, n, n)
        The cost matrix, positive semidefinite. Only its upper triangle is read, as osqp does.
    q : array_like of shape (n,) or (B, n)
        The linear cost.
    A : array_like of shape (m, n) or (B, m, n), optional
        The constraint matrix. None: no constraints.
    l, u : array_like of shape (m,) or (B, m), optional
        The bounds of ``Ax``; None is -inf (l) or +inf (u). Use ``l == u`` for an equality row.
    rho : float, default 0.1
        The ADMM step size (its starting value with ``adaptive_rho``).
    sigma : float, default 1e-6
        The regularization of the x-update.
    alpha : float, default 1.6
        The relaxation, in (0, 2).
    eps_abs, eps_rel : float, default 1e-3
        The absolute and relative tolerances of the termination test.
    eps_prim_inf, eps_dual_inf : float, default 1e-4
        The tolerances of the primal and dual infeasibility tests.
    max_iter : int, default 4000
        The most ADMM iterations.
    scaling : int, default 10
        Ruiz equilibration passes over the problem data (0: none).
    adaptive_rho : bool, default True
        Update rho from the ratio of the residuals.
    adaptive_rho_interval : int, default 25
        Iterations between two rho updates. osqp's default 0 picks it from the time of the setup; here it is a
        fixed count, so the iterations of a solve never depend on a clock.
    adaptive_rho_tolerance : float, default 5.0
        A new rho is taken only when it differs from the current one by more than this factor.
    check_termination : int, default 25
        Iterations between two termination tests (0: only at ``max_iter``).
    polish : bool, default False
        Must be False: solution polishing is not available.
    verbose : bool, default False
        Must be False: nothing is printed; ``info`` holds the solver's report.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    QPResult
        ``x``, ``y`` and ``info``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> P = np.array([[4.0, 1.0], [1.0, 2.0]])
    >>> q = np.array([1.0, 1.0])
    >>> A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    >>> res = mojolearn.optimize.solve_qp(P, q, A, [1.0, 0.0, 0.0], [1.0, 0.7, 0.7])
    >>> np.round(np.asarray(res.x), 2)
    array([0.3, 0.7], dtype=float32)
    >>> # 1000 problems sharing P and A, one q each
    >>> qs = np.random.default_rng(0).standard_normal((1000, 2))
    >>> batch = mojolearn.optimize.solve_qp(P, qs, A, [1.0, 0.0, 0.0], [1.0, 0.7, 0.7])
    >>> batch.x.shape
    (1000, 2)
    """
    return _DOOR(1, (QPResult(), P, q, A, l, u, rho, sigma, alpha, eps_abs, eps_rel, eps_prim_inf, eps_dual_inf,
                     max_iter, scaling, adaptive_rho, adaptive_rho_interval, adaptive_rho_tolerance,
                     check_termination, polish, verbose, numeric_mode, device), _CONTEXT)


def linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(0, None), method="simplex", callback=None,
            options=None, x0=None, integrality=None, *, numeric_mode=None, device=None):
    """Solve the linear program ``minimize c @ x subject to A_ub @ x <= b_ub, A_eq @ x == b_eq, lb <= x <= ub``.

    Follows ``scipy.optimize.linprog``. scipy's default method, HiGHS, is not available: the default here is the
    revised simplex method.

    Parameters
    ----------
    c : array_like of shape (n,) or (B, n)
        The cost vector.
    A_ub : array_like of shape (m_ub, n) or (B, m_ub, n), optional
        The inequality matrix.
    b_ub : array_like of shape (m_ub,) or (B, m_ub), optional
        The inequality right-hand side.
    A_eq : array_like of shape (m_eq, n) or (B, m_eq, n), optional
        The equality matrix.
    b_eq : array_like of shape (m_eq,) or (B, m_eq), optional
        The equality right-hand side.
    bounds : sequence, default (0, None)
        One ``(min, max)`` pair for every variable, or a sequence of n pairs; None in a pair is no bound. None means
        ``(0, None)`` for every variable. The bounds are shared by every problem of a batch.
    method : {'simplex', 'pdlp'}, default 'simplex'
        ``'simplex'`` (also spelled ``'revised simplex'``): the two-phase revised simplex method with Bland's rule,
        in float64, on the GPU or the CPU; it returns an optimal vertex. ``'pdlp'``: the restarted primal-dual hybrid gradient
        of PDLP in float32, on the GPU or the CPU; it returns a solution within its tolerances and does not certify
        infeasibility or unboundedness (status 1 when it does not converge).
    callback : None
        Must be None: no Python function is called during the solve.
    options : dict, optional
        ``'simplex'``: ``maxiter`` (5000), ``tol`` (1e-9); ``disp``, ``presolve`` must be False and ``bland`` True.
        ``'pdlp'`` (the names of Google's PDLP): ``maxiter`` (20000), ``eps_optimal_absolute`` (1e-4),
        ``eps_optimal_relative`` (1e-4), ``l_inf_ruiz_iterations`` (10), ``major_iteration_frequency`` (64:
        iterations between two termination and restart tests), ``step_size_factor`` (0.9),
        ``sufficient_reduction_for_restart`` (0.2), ``necessary_reduction_for_restart`` (0.8),
        ``artificial_restart_threshold`` (0.36), ``primal_weight_update_smoothing`` (0.5). An unknown key raises.
    x0 : None
        Must be None.
    integrality : None or 0
        Integer variables are not available.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    OptimizeResult
        ``x``, ``fun``, ``slack``, ``con``, ``success``, ``status``, ``message``, ``nit``, ``ineqlin`` and
        ``eqlin``.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.optimize.linprog([-1.0, 4.0], A_ub=[[-3.0, 1.0], [1.0, 2.0]], b_ub=[6.0, 4.0],
    ...                                  bounds=[(None, None), (-3.0, None)])
    >>> res.fun, list(res.x)
    (-22.0, [10.0, -3.0])
    """
    return _DOOR(2, (OptimizeResult(), c, A_ub, b_ub, A_eq, b_eq, bounds, method, callback, options, x0,
                     integrality, numeric_mode, device), _CONTEXT)


def minimize(fun, x0, args=(), method="L-BFGS-B", jac=None, bounds=None, tol=None, options=None, *,
             constraints=(), numeric_mode=None, device=None):
    """Minimize a built-in objective from ``x0``, as ``scipy.optimize.minimize``.

    ``fun`` names the objective; its data are ``args``:

    * ``'rosenbrock'``: ``sum 100 (x[i+1] - x[i]**2)**2 + (1 - x[i])**2`` (``scipy.optimize.rosen``); ``args=()``.
    * ``'quadratic'``: ``1/2 x'Ax - b'x`` with A symmetric (n, n); ``args=(A, b)``.
    * ``'least_squares'``: ``1/2 |Ax - b|**2`` with A (m, n); ``args=(A, b)``.
    * ``'logistic'``: ``sum softplus(Xx) - y'(Xx) + alpha/2 |x|**2`` with labels y in [0, 1];
      ``args=(X, y)`` or ``(X, y, alpha)``.

    Parameters
    ----------
    fun : {'rosenbrock', 'quadratic', 'least_squares', 'logistic'}
        The objective. A Python function is not accepted: no Python is called during the solve.
    x0 : array_like of shape (n,) or (B, n)
        The starting point; a batch of starting points (or of problems) solves them together.
    args : tuple
        The objective's data, as above; each array may carry the leading batch axis.
    method : {'L-BFGS-B', 'Nelder-Mead', 'SLSQP'}, default 'L-BFGS-B'
        ``'L-BFGS-B'`` without bounds: L-BFGS with the analytic gradient and a backtracking line search (step halved
        until the Armijo condition holds; scipy's More-Thuente search is not used). ``'Nelder-Mead'``: scipy's
        simplex method (``adaptive=False``). ``'SLSQP'``: sequential quadratic programming under linear
        ``constraints`` and ``bounds`` (a BFGS model of the Hessian, each step's quadratic program solved in its
        dual, a backtracking search on an L1 merit function).
    jac : None or True
        The analytic gradient is always used (``True`` is accepted for L-BFGS-B and SLSQP).
    bounds : None or sequence of (min, max) pairs
        SLSQP only: one pair per variable, None in a pair is no bound.
    tol : float, optional
        L-BFGS-B: ``ftol`` and ``gtol``; Nelder-Mead: ``xatol`` and ``fatol``.
    options : dict, optional
        L-BFGS-B: ``maxcor`` (10), ``ftol`` (2.2e-9), ``gtol`` (1e-5), ``maxiter`` (15000), ``maxls`` (20).
        SLSQP: ``ftol`` (1e-6, the stop on the change of the objective and on the constraint violation),
        ``maxiter`` (100), ``maxls`` (20).
        Nelder-Mead: ``maxiter`` and ``maxfev`` (200 n each), ``xatol`` and ``fatol`` (1e-4). ``disp`` must be False.
        An unknown key raises.
    constraints : dict or sequence of dict, default ()
        SLSQP only: linear constraints in scipy's dict form with ``fun(x) = A x - b``: ``{"type": "eq", "A": A,
        "b": b}`` for ``A x - b = 0`` and ``{"type": "ineq", "A": A, "b": b}`` for ``A x - b >= 0``, ``A`` of
        shape ``(k, n)`` or ``(n,)``. They are shared by every problem of a batch.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    OptimizeResult
        ``x``, ``fun``, ``jac`` (L-BFGS-B, SLSQP), ``nit``, ``nfev``, ``status``, ``success`` and ``message``. The
        computation is float32.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> res = mojolearn.optimize.minimize("rosenbrock", [-1.2, 1.0])
    >>> np.round(np.asarray(res.x), 2)
    array([1., 1.], dtype=float32)
    >>> starts = np.random.default_rng(0).uniform(-2, 2, (256, 2))
    >>> many = mojolearn.optimize.minimize("rosenbrock", starts, method="Nelder-Mead")
    >>> many.x.shape
    (256, 2)
    """
    return _DOOR(3, (OptimizeResult(), fun, x0, args, method, jac, bounds, tol, options, constraints, numeric_mode,
                     device),
                 _CONTEXT)
