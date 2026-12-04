#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the Bayesian convergence diagnostics (`mojolearn.bayes.rhat`, `ess`, `mcse`, `summary`; lane
oracle-G1, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_bayes.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/bayes/ differ from what it would write (exit 1 when
any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

Reference. ArviZ is not in the oracle environment: the expectations are the float64 numpy transcription of ArviZ 0.12
arviz/stats/diagnostics.py (`_split_chains`, `_z_scale` with scipy.stats.rankdata(method='average') and
scipy.special.ndtri, `_rhat`, `_rhat_rank`, `_ess`, `_ess_bulk`, `_ess_tail`, `_ess_mean`, `_ess_sd`, `_ess_median`,
`_mcse_mean`, `_mcse_sd`) and of `arviz.summary`'s seven diagnostic columns (Vehtari et al. 2021, Rank-normalization,
folding, and localization: an improved R-hat).

The fixture's words (the check checks/native_tests/oracle_bayes.mojo hands them to bayes/diagnostics.mojo `diag_run`,
the host column the door hands an admitted CPU call to): `op` DIAG_RHAT / DIAG_ESS / DIAG_MCSE / DIAG_SUMMARY; words
METHOD (the RHAT_* / ESS_* / MCSE_* index, the door's order of the method names), RELATIVE, M chains, N draws, K
parameters; one in64 slot, the C-order (M, N, K) draws; one output slot, K values (7 K for the summary, parameter-major
in ArviZ's column order mean, sd, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
from scipy.special import ndtri
from scipy.stats import rankdata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "bayes"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_bayes.py --write"
REF = (f"numpy {np.__version__} / scipy {scipy.__version__} float64 transcription of ArviZ 0.12 "
       "arviz/stats/diagnostics.py (ArviZ is not in the oracle environment)")
RHAT_METHODS = ["rank", "split", "folded", "z_scale", "identity"]
ESS_METHODS = ["bulk", "tail", "mean", "sd", "median", "identity"]
MCSE_METHODS = ["mean", "sd"]
WHY = ("float64 throughout; the sums run in index order natively and pairwise in numpy, the normal quantile is AS241 "
       "natively and ndtri here (both within a few ulps): 1e-10 relative")


def fx(name, call):
    return Fixture(FAMILY, "mojolearn.bayes." + name, REF, call, REGEN)


def split(x):
    half = x.shape[1] // 2
    return np.vstack((x[:, :half], x[:, -half:]))


def z_scale(x):
    return ndtri((rankdata(x, method="average").reshape(x.shape) - 0.375) / (x.size + 0.25))


def rhat_(x):
    n = x.shape[1]
    b = n * np.var(np.mean(x, axis=1), ddof=1)
    w = np.mean(np.var(x, axis=1, ddof=1))
    return np.sqrt((b / w + n - 1) / n)


def autocov(x):
    """(1/n) sum_{i < n - t} (x_i - mean)(x_{i+t} - mean) per chain and lag (ArviZ's FFT form, computed directly)."""
    m, n = x.shape
    c = x - x.mean(axis=1, keepdims=True)
    out = np.zeros((m, n))
    for t in range(n):
        out[:, t] = np.sum(c[:, :n - t] * c[:, t:], axis=1) / n
    return out


def ess_(x, relative=False):
    m, n = x.shape
    acov = autocov(x)
    chain_mean = x.mean(axis=1)
    mean_var = np.mean(acov[:, 0]) * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += np.var(chain_mean, ddof=1)
    rho = np.zeros(n)
    even = 1.0
    rho[0] = even
    odd = 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho[1] = odd
    t = 1
    while t < (n - 3) and (even + odd) > 0.0:
        even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if (even + odd) >= 0:
            rho[t + 1] = even
            rho[t + 2] = odd
        t += 2
    max_t = t - 2
    if even > 0:
        rho[max_t + 1] = even
    t = 1
    while t <= max_t - 2:
        if (rho[t + 1] + rho[t + 2]) > (rho[t - 1] + rho[t]):
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * np.sum(rho[:max_t + 1]) + np.sum(rho[max_t + 1:max_t + 2])
    tau = max(tau, 1 / np.log10(total))
    out = (1 if relative else total) / tau
    return np.nan if np.isnan(rho).any() else out


def rhat_method(x, method):
    if method == "identity":
        return rhat_(x)
    s = split(x)
    if method == "split":
        return rhat_(s)
    bulk = rhat_(z_scale(s))
    if method == "z_scale":
        return bulk
    folded = rhat_(z_scale(np.abs(s - np.median(s))))
    return folded if method == "folded" else max(bulk, folded)


def ess_method(x, method, relative=False):
    if method == "identity":
        return ess_(x, relative)
    if method == "tail":
        q05, q95 = np.quantile(x, 0.05), np.quantile(x, 0.95)
        return min(ess_(split(x <= q05), relative), ess_(split(x <= q95), relative))
    if method == "median":
        return ess_(split(x <= np.median(x)), relative)
    s = split(x)
    if method == "bulk":
        return ess_(z_scale(s), relative)
    if method == "mean":
        return ess_(s, relative)
    return min(ess_(s, relative), ess_(s ** 2, relative))


def mcse_method(x, method):
    sd = np.std(x, ddof=1)
    if method == "mean":
        return sd / np.sqrt(ess_method(x, "mean"))
    e = ess_method(x, "sd")
    return sd * np.sqrt(np.e * (1 - 1 / e) ** (e - 1) - 1)


def draws(tag, m, n, k):
    """An AR(1) chain per (chain, parameter) with a chain offset (so R-hat departs from 1) and a heavy tail."""
    r = np.random.default_rng([SEED, sum(map(ord, tag))])
    x = np.zeros((m, n, k))
    for j in range(k):
        phi = 0.2 + 0.7 * j / max(k - 1, 1)
        for c in range(m):
            e = r.standard_t(5, size=n)
            v = 0.0
            for i in range(n):
                v = phi * v + e[i]
                x[c, i, j] = v + 0.3 * c * (j % 2)
    return x


SHAPES = [("m4_n100_k3", 4, 100, 3), ("m2_odd_n57_k2", 2, 57, 2), ("m1_n80_k2", 1, 80, 2), ("m3_n8_k1", 3, 8, 1)]


def build_one(which):
    name, methods, op, fn = {
        "rhat": ("rhat", RHAT_METHODS, "DIAG_RHAT", rhat_method),
        "ess": ("ess", ESS_METHODS, "DIAG_ESS", ess_method),
        "mcse": ("mcse", MCSE_METHODS, "DIAG_MCSE", mcse_method)}[which]
    f = fx(name, f"bayes.{name}(draws, method=...)")
    for tag, m, n, k in SHAPES:
        x = draws(tag, m, n, k)
        for mi, meth in enumerate(methods):
            for rel in ((0, 1) if which == "ess" and meth in ("bulk", "identity") else (0,)):
                want = [fn(x[:, :, j], meth, bool(rel)) if which == "ess" else fn(x[:, :, j], meth)
                        for j in range(k)]
                c = f.case(f"{tag}_{meth}" + ("_relative" if rel else "")).items(k).op(op)
                c.word("METHOD", mi).word("RELATIVE", rel).word("M", m).word("N", n).word("K", k)
                c.input64(x.ravel(), 1)
                c.output(want, 1, 1e-10, 1e-12).why(WHY)
    return f


def build_summary():
    f = fx("summary", "bayes.summary(draws)")
    for tag, m, n, k in SHAPES:
        x = draws(tag, m, n, k)
        want = []
        for j in range(k):
            p = x[:, :, j]
            want += [np.mean(p), np.std(p, ddof=1), mcse_method(p, "mean"), mcse_method(p, "sd"),
                     ess_method(p, "bulk"), ess_method(p, "tail"), rhat_method(p, "rank")]
        c = f.case(tag).items(k).op("DIAG_SUMMARY")
        c.word("METHOD", 0).word("RELATIVE", 0).word("M", m).word("N", n).word("K", k)
        c.input64(x.ravel(), 1)
        c.output(want, 7, 1e-10, 1e-12).why(WHY + "; ArviZ's column order")
    return f


BUILDERS = ["rhat", "ess", "mcse", "summary"]


def build(name):
    return build_summary() if name == "summary" else build_one(name)


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
