#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the kernel methods (lane oracle-G5b, 2026-12-04): `KernelRidge` and `Nystroem`.

    python3 -I tools/oracle/gen_kernel_methods.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/kernel_methods/ differ from what it would write
(exit 1 when any does); with --write it rewrites them. Run it with the oracle environment's interpreter
(~/mojolearn-evidence/oracle-venv/bin/python: scikit-learn 1.9.1); the reference is called here, offline, ONCE per
regeneration; nothing here is imported by a test or by the product. The format is tools/oracle/oracle_fixture.py's;
the check is checks/native_tests/oracle_kernel_methods.mojo.

Every input is rounded to float32 first and the reference is computed in float64 from those words. Tolerances scale
with the condition number of the matrix the float32 Cholesky (KernelRidge) or Jacobi (Nystroem) factors, which
the generator computes and states in each case's reason.

The family's words (kernel codes are kernel_methods/host/km_host_oracle.mojo KMH_KERNEL_*: 0 linear,
1 polynomial, 2 rbf, 3 sigmoid, 5 laplacian, 6 cosine, 7 chi2):
- KM_OP_KRR: N, D, T (targets), M (held-out rows), KERNEL, DEGREE, WEIGHTED, the floats GAMMA (the value the
  boundary resolves: gamma=None is 1 / n_features, 1.0 for chi2), COEF0, ALPHA; slots X (N x D), y (N x T), the
  held-out rows (M x D), the sample weights (in64; one word when not WEIGHTED). Outputs dual_coef_ (N x T) and
  predict(held-out rows) (M x T).
- KM_OP_NYSTROEM_GRAM: N, D, M, KERNEL, DEGREE, the floats GAMMA, COEF0; n_components = N (every row is a basis
  row, whichever order the seeded draw takes); slots X (N x D), the held-out rows (M x D). Output
  transform(held) @ transform(X).T (M x N), which the Nystroem map reproduces exactly as K(held, X) when the basis
  is every row (scikit-learn's pairwise_kernels is the reference).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import pairwise_kernels

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "kernel_methods"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_kernel_methods.py --write"
SKLEARN = f"scikit-learn {sklearn.__version__}"
KERNELS = {"linear": 0, "poly": 1, "rbf": 2, "sigmoid": 3, "laplacian": 5, "cosine": 6, "chi2": 7}


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def kernel_kw(kernel, gamma, degree, coef0):
    if kernel in ("rbf", "laplacian", "chi2"):
        return dict(gamma=gamma)
    if kernel == "poly":
        return dict(gamma=gamma, degree=degree, coef0=coef0)
    if kernel == "sigmoid":
        return dict(gamma=gamma, coef0=coef0)
    return {}


# ---------------------------------------------------------------------------------------------------- KernelRidge


def krr_case(fix, name, x, y, xh, kernel="linear", gamma=None, degree=3, coef0=1.0, alpha=1.0, w=None):
    n, d = x.shape
    y2 = y.reshape(n, -1)
    t = y2.shape[1]
    g = (1.0 if kernel == "chi2" else 1.0 / d) if gamma is None else gamma
    m = KernelRidge(alpha=alpha, kernel=kernel, gamma=gamma, degree=degree, coef0=coef0).fit(x, y, sample_weight=w)
    k = pairwise_kernels(x, x, metric=kernel, **kernel_kw(kernel, g, degree, coef0))
    sw = np.ones(n) if w is None else np.sqrt(w)
    cond = np.linalg.cond(k * np.outer(sw, sw) + alpha * np.eye(n))
    assert cond < 2e4, f"{name}: K + alpha I is too ill-conditioned for a float32 pin ({cond:.0f})"
    dual = np.asarray(m.dual_coef_).reshape(n, t)
    pred = np.asarray(m.predict(xh)).reshape(len(xh), t)
    c = fix.case(name).op("KM_OP_KRR").items(d).word("N", n).word("D", d).word("T", t).word("M", len(xh))
    c.word("KERNEL", KERNELS[kernel]).word("DEGREE", degree).word("WEIGHTED", int(w is not None))
    c.float("GAMMA", g).float("COEF0", coef0).float("ALPHA", alpha)
    c.input(x, 0).input(y2, 0).input(xh, 0).input64(w if w is not None else [0.0], 0)
    da = max(1e-4, 4e-7 * cond) * np.abs(dual).max()
    pa = max(1e-4, 4e-7 * cond) * np.abs(pred).max()
    c.output(dual, t, 1e-3, da).output(pred, t, 1e-3, pa)
    return c.why(f"a float32 kernel matrix and Cholesky solve of K + alpha I (condition {cond:.0f}): dual_coef_"
                 " and the predictions within rtol 1e-3 plus max(1e-4, 4e-7 x condition) of their largest"
                 " magnitude")


def gen_krr():
    fix = fx("KernelRidge", f"{SKLEARN} sklearn.kernel_ridge.KernelRidge(alpha, kernel, gamma, degree, coef0)"
             ".fit(X, y, sample_weight).dual_coef_ / .predict", "mojolearn.KernelRidge(...).fit(X, y).predict(Xh)")
    r = rng("krr")
    x = f32(r.normal(0, 1, (40, 4)))
    xh = f32(rng("krr-held").normal(0, 1, (12, 4)))
    y = f32(x @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.1 * r.normal(0, 1, 40))
    y2 = f32(np.stack([y, np.sin(x[:, 0]) + x[:, 1] ** 2], axis=1))
    krr_case(fix, "linear", x, y, xh, alpha=1.0)
    krr_case(fix, "rbf_gamma_none_two_targets", x, y2, xh, kernel="rbf")
    krr_case(fix, "rbf_small_alpha", x, y, xh, kernel="rbf", gamma=0.5, alpha=0.05)
    krr_case(fix, "poly_degree_two", x, y, xh, kernel="poly", gamma=0.3, degree=2, coef0=0.5, alpha=2.0)
    krr_case(fix, "laplacian", x, y2, xh, kernel="laplacian", gamma=0.2)
    krr_case(fix, "sigmoid", x, y, xh, kernel="sigmoid", gamma=0.05, coef0=0.0, alpha=5.0)
    krr_case(fix, "cosine", x, y, xh, kernel="cosine", alpha=0.5)
    xp = f32(np.abs(x))
    krr_case(fix, "chi2_nonnegative", xp, y, f32(np.abs(xh)), kernel="chi2", gamma=0.5, alpha=0.5)
    krr_case(fix, "rbf_weighted", x, y2, xh, kernel="rbf", gamma=0.25, w=r.uniform(0.2, 3.0, 40))
    krr_case(fix, "linear_one_row", x[:1], y[:1], xh, alpha=1.0)
    return fix


# ---------------------------------------------------------------------------------------------------- Nystroem


def nys_case(fix, name, x, xh, kernel="rbf", gamma=None, degree=3, coef0=1.0):
    n, d = x.shape
    g = (1.0 if kernel == "chi2" else 1.0 / d) if gamma is None else gamma
    kw = kernel_kw(kernel, g, degree, coef0)
    k = pairwise_kernels(x, x, metric=kernel, **kw)
    cond = np.linalg.cond(k)
    assert cond < 1e3, f"{name}: K is too ill-conditioned for a float32 pin ({cond:.0f})"
    want = pairwise_kernels(xh, x, metric=kernel, **kw)
    c = fix.case(name).op("KM_OP_NYSTROEM_GRAM").items(d).word("N", n).word("D", d).word("M", len(xh))
    c.word("KERNEL", KERNELS[kernel]).word("DEGREE", degree).float("GAMMA", g).float("COEF0", coef0)
    c.input(x, 0).input(xh, 0)
    c.output(want, n, 0.0, 1e-4 + 2e-6 * cond)
    return c.why(f"with every row a basis row the Nystroem map's Gram transform(Xh) transform(X)^T is K(Xh, X)"
                 f" exactly; float32 Jacobi of K (condition {cond:.0f}): atol 1e-4 + 2e-6 x condition (kernel"
                 " values are at most 1)")


def gen_nystroem():
    fix = fx("Nystroem", f"{SKLEARN} sklearn.metrics.pairwise.pairwise_kernels(Xh, X, metric, gamma, degree,"
             " coef0) (the kernel Nystroem(n_components=n_samples) reproduces)",
             "mojolearn.Nystroem(kernel, gamma, n_components=len(X)).fit(X).transform(Xh) @ transform(X).T")
    r = rng("nystroem")
    x = f32(r.normal(0, 1.5, (14, 5)))
    xh = f32(rng("nys-held").normal(0, 1.5, (6, 5)))
    nys_case(fix, "rbf_gamma_none", x, xh)
    nys_case(fix, "rbf_gamma_half", x, xh, gamma=0.5)
    nys_case(fix, "laplacian", x, xh, kernel="laplacian", gamma=0.3)
    nys_case(fix, "chi2", f32(np.abs(x)), f32(np.abs(xh)), kernel="chi2", gamma=0.5)
    return fix


BUILDERS = [gen_krr, gen_nystroem]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
