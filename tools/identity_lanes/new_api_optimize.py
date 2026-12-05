# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEW-API DIGEST LANE OF THE OPTIMIZE RESULTS (lane verify-new-api, 2026-12-02; RECORD OWED: the release's one
# verification records it).
#
# Andrew, 2026-12-02: every exposed API endpoint new since 0.8.66 is verified on its CPU, GPU and digest paths, each
# with a fault-injection arm that verify catches. mojolearn.optimize's result objects (OptimizeResult, QPResult and
# its QPInfo) carry `digest_` (bindings/mojolearn/_digest_rows_optimize.py), but no lane read it: fn-optimize-minimize
# and fn-optimize-qp digest their fields. This lane reads the digests: of a minimize result (L-BFGS-B on the built-in
# Rosenbrock, three starts at once, and Nelder-Mead from one start), of a solve_qp result (osqp's documentation
# problem) and of its info, each read twice and through `mojolearn.digest` (which must agree), and checks the type.
#
# It loads only the optimize bindings (`_mojolearn_x_optimize_host`, and `_mojolearn_x_optimize` on a GPU;
# bindings/lane_tests/new_api_optimize.json). Both sides. Fixtures are light: three variables, a few hundred
# iterations at most.
#
# tools/identity_break.py executes this file in the harness's namespace (`_load_lane_fragments`): every lane name is
# literal, nothing existing is rebound, every helper is prefixed `_new_api_optimize_`.

_NEW_API_OPTIMIZE_BATCH_NA = ("n/a:verification-endpoint (the lane reads a result's digest; a row subset is another "
                              "problem, so there is no row-wise batch proposition)")


def _new_api_optimize_digest(ml, label, kind, res):
    """`res.digest_` as words, after a type check: read twice and through mojolearn.digest (they must agree)."""
    if not isinstance(res, kind):
        raise TypeError(f"{label} is {type(res).__name__}, not {kind.__name__}")
    first = res.digest_
    if res.digest_ != first or ml.digest(res) != first:
        raise AssertionError(f"{label}.digest_ read twice, or through mojolearn.digest, gives two values")
    return np.frombuffer(first.encode("ascii"), dtype=np.uint8)


@lane("fn-optimize-results-digest")
def _(ml, X, yc, yr, Xh=None):
    """digest_ of mojolearn.optimize.OptimizeResult, QPResult and QPInfo (lane verify-new-api, 2026-12-02; RECORD
    OWED): minimize('rosenbrock') by L-BFGS-B from three starts and by Nelder-Mead from one; solve_qp on osqp's
    documentation problem, the result and its info. Each digest_ is read twice and through mojolearn.digest. Both
    sides. Arms: vna-optimize-digest-lbfgs-gamma and vna-optimize-digest-qp-objective (cpu+gpu, one body),
    vna-optimize-digest-centroid-gpu / -qp-projection-gpu (gpu) and -armijo-cpu / -qp-backsolve-cpu (cpu), and
    vna-core-digest-chunk-tail (the digest walk)."""
    op = ml.optimize
    d = _new_api_optimize_digest
    starts = _hw((3, 2), "fn-optimize-results-digest:x0", -1.5, 1.5)
    P0 = np.array([[4.0, 1.0], [1.0, 2.0]], np.float32)
    q0 = np.array([1.0, 1.0], np.float32)
    A0 = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], np.float32)
    l0 = np.array([1.0, 0.0, 0.0], np.float32)
    u0 = np.array([1.0, 0.7, 0.7], np.float32)
    lbfgs = op.minimize("rosenbrock", starts, options={"maxiter": 200})
    nm = op.minimize("rosenbrock", starts[0], method="Nelder-Mead", options={"maxiter": 300})
    qp = op.solve_qp(P0, q0, A0, l0, u0)
    return _fit(dict(
        lbfgs=_h(d(ml, "minimize(L-BFGS-B)", op.OptimizeResult, lbfgs)),
        nelder_mead=_h(d(ml, "minimize(Nelder-Mead)", op.OptimizeResult, nm)),
        qp=_h(d(ml, "solve_qp", op.QPResult, qp), d(ml, "solve_qp.info", op.QPInfo, qp.info))))


_batch_decl(_NEW_API_OPTIMIZE_BATCH_NA, "fn-optimize-results-digest")
