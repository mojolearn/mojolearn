# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE USER-MODEL LANES (lane nf-usermodels, 2026-12-01; RECORD OWED).
#
# tools/identity_break.py executes this file in the harness's namespace (fragments load in name order; the lane
# bodies call `_functions_d` and `_fit` when they run). A user model is a captured mojolearn.ops program; these
# lanes pass it as its RECORD TUPLE (int_words, float_words, parameters), written out below word by word, so a lane
# loads only the binding of the family that runs it (bayes: `_mojolearn_x_bayes_host`, and `_mojolearn_x_bayes` on a
# GPU; optimize: its bindings) and never the autograd session. Both sides are recorded: the user model runs in the
# same bodies as the built-in models on the host column and on the device (one chain, one problem per thread), and
# the GPU column must equal the CPU column word for word. Fixtures are LIGHT (AGENTS.md "Verification has light
# fixtures"): each path of the evaluator once (elementwise with broadcasting, a reduction, a matrix product, a
# transcendental, two inputs), a handful of chains and draws.

_um_BATCH_NA = ("n/a:function (a sampling run or a minimization over the whole model it is given; there is no "
                "row-wise batch proposition)")

# -1/2 sum((x - m)^2) over x (2,), with m (2,) its parameter (usermodel/checks/usermodel_suite.mojo gauss_record)
_UM_GAUSS_INTS = [1, 1, 1, 2, 1, 1, 2, 4,
                  3, 2, 0, -1, 0, 0,          # node 0 (ref 1): sub(x, m)
                  4, 2, 1, 1, 0, 0,           # node 1 (ref 2): mul
                  15, 1, 2, 1, -1, 0,         # node 2 (ref 3): sum of every element
                  12, 1, 3, 0, 1,             # node 3 (ref 4): scale by the float word
                  1, 4, 2, 1, 1]
_UM_GAUSS_FLOATS = [-0.5]


def _um_logistic_ints(n):
    """Bayesian logistic regression with an intercept as a second input: inputs w (2,), c (1,); parameters X (n, 2),
    y (n, 1); log p = sum(y z - softplus(z)) - |w|^2 / 8, z = X w + c."""
    return [1, 2, 1, 2, 1, 1, 2, 2, n, 2, 2, n, 1, 11,
            14, 1, 0, 2, 2, 1, 0,           # node 0 (ref 2): reshape(w, (2, 1))
            1, 2, -1, 2, 0, 0,              # node 1 (ref 3): X w
            2, 2, 3, 1, 0, 0,               # node 2 (ref 4): z = X w + c (c broadcast down the rows)
            4, 2, -2, 4, 0, 0,              # node 3 (ref 5): y z
            50, 1, 4, 0, 0,                 # node 4 (ref 6): softplus(z)
            3, 2, 5, 6, 0, 0,               # node 5 (ref 7): y z - softplus(z)
            15, 1, 7, 1, -1, 0,             # node 6 (ref 8): the log likelihood
            4, 2, 0, 0, 0, 0,               # node 7 (ref 9): w w
            15, 1, 9, 1, -1, 0,             # node 8 (ref 10): |w|^2
            12, 1, 10, 0, 1,                # node 9 (ref 11): -|w|^2 / 8 (Normal(0, 2) prior)
            2, 2, 8, 11, 0, 0,              # node 10 (ref 12): log p
            1, 12, 2, 1, 1]


def _um_record(ints, floats, params):
    return (np.array(ints, dtype=np.int64), np.array(floats, dtype=np.float32),
            np.ascontiguousarray(np.asarray(params, dtype=np.float32).ravel()))


def _um_parts(m):
    """A run's answer: the kept draws by name, every extra field, and the last state."""
    return _functions_d(m.get_samples(group_by_chain=True), m.get_extra_fields(group_by_chain=True), m.last_state)


@lane("usermodel-bayes")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.bayes.UserModel through MCMC (RECORD OWED): NUTS on the user Gaussian (4 chains, 40 warmup with one
    adaptation window, 24 draws, max_tree_depth 6), and HMC (num_steps 5) on the user logistic regression with two
    inputs (32 rows from the hashed stream; 3 chains, 40 warmup, 16 draws); each part digests the draws by name,
    the extra fields and the last state."""
    b = ml.bayes
    fields = ("accept_prob", "potential_energy", "num_steps", "tree_depth")
    gauss = _um_record(_UM_GAUSS_INTS, _UM_GAUSS_FLOATS, [0.5, -1.0])
    g = b.MCMC(b.NUTS(b.UserModel(gauss, param_names=["x"]), max_tree_depth=6), num_warmup=40, num_samples=24,
               num_chains=4)
    g.run(20261201, extra_fields=fields)
    n = 32
    Xl = np.ascontiguousarray(_hw((n, 2), "usermodel-bayes:x", -1.0, 1.0))
    yl = np.ascontiguousarray(((Xl[:, 0] - Xl[:, 1]) > np.float32(0.0)).astype(np.float32).reshape(n, 1))
    logit = _um_record(_um_logistic_ints(n), [-0.125], np.concatenate([Xl.ravel(), yl.ravel()]))
    h = b.MCMC(b.HMC(b.UserModel(logit, param_names=["w", "c"]), num_steps=5), num_warmup=40, num_samples=16,
               num_chains=3)
    h.run(11, extra_fields=fields[:3])
    return _fit(dict(gauss=_um_parts(g), logit=_um_parts(h)))


# sum((x - c)^2) + 0.1 sum(sin(x)) over x (2,), with c (2,) its parameter
_UM_BOWL_INTS = [1, 1, 1, 2, 1, 1, 2, 7,
                 3, 2, 0, -1, 0, 0,           # node 0 (ref 1): x - c
                 4, 2, 1, 1, 0, 0,            # node 1 (ref 2): squared
                 15, 1, 2, 1, -1, 0,          # node 2 (ref 3): their sum
                 61, 1, 0, 0, 0,              # node 3 (ref 4): sin(x)
                 15, 1, 4, 1, -1, 0,          # node 4 (ref 5): its sum
                 12, 1, 5, 0, 1,              # node 5 (ref 6): times 0.1
                 2, 2, 3, 6, 0, 0,            # node 6 (ref 7): the objective
                 1, 7, 2, 1, 1]


def _um_opt_parts(ml):
    op = ml.optimize
    d = _functions_d
    bowl = op.UserObjective(_um_record(_UM_BOWL_INTS, [0.1], [1.0, -2.0]))
    starts = _hw((3, 2), "usermodel-optimize:x0", -1.5, 1.5)
    return dict(
        lbfgs=d(*_optimize_min_info(op.minimize(bowl, starts, options={"maxiter": 100}), True)),
        nelder_mead=d(*_optimize_min_info(op.minimize(bowl, starts[0], method="Nelder-Mead",
                                                      options={"maxiter": 120}), False)),
    )


@lane("usermodel-optimize")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.optimize.minimize over a UserObjective (RECORD OWED): the user bowl sum((x - c)^2) + 0.1 sum(sin x)
    with L-BFGS-B from three starts at once (the gradient from the program's reverse sweep) and with Nelder-Mead
    from one start; each part digests x, fun, status, nit, nfev (and jac for L-BFGS-B)."""
    return _functions_resident(ml, "minimize", lambda put: _um_opt_parts(ml), form="scalar")


_batch_decl(_um_BATCH_NA, "usermodel-bayes", "usermodel-optimize")
