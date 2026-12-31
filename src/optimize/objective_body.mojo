# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The built-in objective families of `mojolearn.optimize.minimize` (lane nf-lpqp, 2026-12-01), written ONCE: their
value and analytic gradient, called by the minimizer bodies (optimize/min_body.mojo) in the device kernel and the
host task alike. A minimized function is NEVER a Python callable (AGENTS.md "No calls back into Python"): it is one of
these families over the caller's data.

    rosenbrock      f = sum_{i < n-1} 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2              (scipy.optimize.rosen)
    quadratic       f = 1/2 x'Ax - b'x, A (n x n) symmetric (read whole), grad A x - b
    least_squares   f = 1/2 |A x - b|^2, A (m x n), grad A'(A x - b)
    logistic        f = sum_i softplus(z_i) - b_i z_i + alpha/2 |x|^2, z = A x, b in [0, 1],
                    grad A'(sigmoid(z) - b) + alpha x                    (the logistic loss of scikit-learn's
                                                                          LogisticRegression, unnormalized)

Every sum is an ascending fold of pinned products (`_nd_mul`, never fused), softplus and sigmoid the certified seams
`identical_softplus` / `identical_sigmoid` of checks/numerics.mojo. Float32.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, identical_softplus, identical_sigmoid
from optimize.linalg_body import PF, opt_dot, opt_dot_strided
from optimize.words import OBJ_ROSENBROCK, OBJ_QUADRATIC, OBJ_LEAST_SQUARES, OBJ_LOGISTIC
# lane nf-usermodels (2026-12-01): OBJ_USER, an objective stated as a program (optimize/usermodel_objective.mojo)
from optimize.usermodel_objective import OBJ_USER, user_objective, user_hessian_product
from optimize.usermodel_objective import asked_objective  # lane w1245: the asking instance (`opt_objective[True]`)


@always_inline
def opt_hessian_product(kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, v: PF, hv: PF,
                        work: PF):
    """hv = (the objective's Hessian at x) v, analytic (lane w730a: the trust-region methods). `state` holds the m words
    `opt_objective` left in its `tmp` when it formed the gradient at x (only read: a program's values and adjoints,
    logistic's sigmoid(z) - b); `work` m words of the caller's.

        rosenbrock      the derivative of the gradient's two terms along v, pair by pair
        quadratic       A v
        least_squares   A'(A v)
        logistic        A'(s (1 - s) (A v)) + alpha v, s = sigmoid(z)
        a program       usermodel/eval.mojo `um_hessian_product`"""
    if kind == OBJ_USER:
        user_hessian_product(A, state, v, hv, work)
        return
    if kind == OBJ_ROSENBROCK:
        for j in range(n):  # small-loop(over the variables)
            hv[unsafe_offset=j] = Float32(0)
        for i in range(n - 1):  # small-loop(over the consecutive pairs, ascending)
            var xi = x[unsafe_offset=i]
            var d = _nd_sub(x[unsafe_offset=i + 1], _nd_mul(xi, xi))
            var dd = _nd_sub(v[unsafe_offset=i + 1], _nd_mul(Float32(2), _nd_mul(xi, v[unsafe_offset=i])))  # d's change along v
            var turn = _nd_mul(Float32(400), _nd_add(_nd_mul(v[unsafe_offset=i], d), _nd_mul(xi, dd)))
            hv[unsafe_offset=i] = _nd_add(hv[unsafe_offset=i], _nd_sub(_nd_mul(Float32(2), v[unsafe_offset=i]), turn))
            hv[unsafe_offset=i + 1] = _nd_add(hv[unsafe_offset=i + 1], _nd_mul(Float32(200), dd))
        return
    if kind == OBJ_QUADRATIC:
        for j in range(n):  # small-loop(over the rows of A)
            hv[unsafe_offset=j] = opt_dot(A.unsafe_offset(j * n), v, n)
        return
    if kind == OBJ_LEAST_SQUARES:
        for i in range(m):  # small-loop(over the rows)
            work[unsafe_offset=i] = opt_dot(A.unsafe_offset(i * n), v, n)
        for j in range(n):  # small-loop(over the columns)
            hv[unsafe_offset=j] = opt_dot_strided(A.unsafe_offset(j), n, work, m)
        return
    # OBJ_LOGISTIC
    for i in range(m):  # small-loop(over the rows)
        var s = _nd_add(state[unsafe_offset=i], b[unsafe_offset=i])
        work[unsafe_offset=i] = _nd_mul(_nd_mul(s, _nd_sub(Float32(1), s)), opt_dot(A.unsafe_offset(i * n), v, n))
    for j in range(n):  # small-loop(over the columns)
        hv[unsafe_offset=j] = _nd_add(opt_dot_strided(A.unsafe_offset(j), n, work, m), _nd_mul(alpha, v[unsafe_offset=j]))


@always_inline
def opt_objective[ASKS: Bool = False](kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF,
                                      want_grad: Bool, tmp: PF) -> Float32:
    """The objective at x; with `want_grad`, its gradient into g (n words). `tmp` holds m words.

    ASKS (lane w1245; usermodel/asked.mojo THE ASKING EVALUATOR): the instance of a body that is run again with the
    answers it was given, for an objective whose program calls the library: A is the problem's tape, b its ask state,
    and no kind is read. A compile-time parameter, False by default: every caller that names none compiles the
    statements below and nothing else, as before."""
    comptime if ASKS:
        return asked_objective(A, b, x, g, want_grad)
    else:
        return _objective(kind, x, n, A, b, m, alpha, g, want_grad, tmp)


@always_inline
def _objective(kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, want_grad: Bool,
               tmp: PF) -> Float32:
    """`opt_objective` of a built-in family or of a program the point evaluator runs (its statements, unchanged)."""
    if kind == OBJ_USER:  # lane nf-usermodels: A is the plan, tmp its m = 2 S scratch words
        return user_objective(A, x, g, want_grad, tmp)
    if kind == OBJ_ROSENBROCK:
        var f = Float32(0)
        if want_grad:
            for j in range(n):  # small-loop(over the variables)
                g[unsafe_offset=j] = Float32(0)
        for i in range(n - 1):  # small-loop(over the consecutive pairs, ascending)
            var xi = x[unsafe_offset=i]
            var d = _nd_sub(x[unsafe_offset=i + 1], _nd_mul(xi, xi))
            var e = _nd_sub(Float32(1), xi)
            f = _nd_add(f, _nd_add(_nd_mul(Float32(100), _nd_mul(d, d)), _nd_mul(e, e)))
            if want_grad:
                # d/dx_i: -400 x_i d - 2 e ; d/dx_{i+1}: 200 d
                g[unsafe_offset=i] = _nd_sub(g[unsafe_offset=i], _nd_add(_nd_mul(Float32(400), _nd_mul(xi, d)), _nd_mul(Float32(2), e)))
                g[unsafe_offset=i + 1] = _nd_add(g[unsafe_offset=i + 1], _nd_mul(Float32(200), d))
        return f
    if kind == OBJ_QUADRATIC:
        # tmp is not used: the row j of A x is folded once and serves the value and the gradient
        var quad = Float32(0)
        for j in range(n):  # small-loop(over the rows of A)
            var axj = opt_dot(A.unsafe_offset(j * n), x, n)
            quad = _nd_add(quad, _nd_mul(x[unsafe_offset=j], axj))
            if want_grad:
                g[unsafe_offset=j] = _nd_sub(axj, b[unsafe_offset=j])
        return _nd_sub(_nd_mul(Float32(0.5), quad), opt_dot(b, x, n))
    if kind == OBJ_LEAST_SQUARES:
        var f = Float32(0)
        for i in range(m):  # small-loop(over the rows)
            var r = _nd_sub(opt_dot(A.unsafe_offset(i * n), x, n), b[unsafe_offset=i])
            tmp[unsafe_offset=i] = r
            f = _nd_add(f, _nd_mul(r, r))
        if want_grad:
            for j in range(n):  # small-loop(over the columns): column j against r, ascending over the rows
                g[unsafe_offset=j] = opt_dot_strided(A.unsafe_offset(j), n, tmp, m)
        return _nd_mul(Float32(0.5), f)
    # OBJ_LOGISTIC
    var f = Float32(0)
    for i in range(m):  # small-loop(over the rows)
        var z = opt_dot(A.unsafe_offset(i * n), x, n)
        f = _nd_add(f, _nd_sub(identical_softplus(z), _nd_mul(b[unsafe_offset=i], z)))
        if want_grad:  # the value alone reads no slope: Nelder-Mead and Powell form no sigmoid
            tmp[unsafe_offset=i] = _nd_sub(identical_sigmoid(z), b[unsafe_offset=i])
    var reg = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        reg = _nd_add(reg, _nd_mul(x[unsafe_offset=j], x[unsafe_offset=j]))
    f = _nd_add(f, _nd_mul(_nd_mul(Float32(0.5), alpha), reg))
    if want_grad:
        for j in range(n):  # small-loop(over the columns)
            g[unsafe_offset=j] = _nd_add(opt_dot_strided(A.unsafe_offset(j), n, tmp, m), _nd_mul(alpha, x[unsafe_offset=j]))
    return f
