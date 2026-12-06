#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the Bayesian convergence diagnostics (`mojolearn.bayes.rhat`, `ess`, `mcse`, `summary`; lane
oracle-G1, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_bayes.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/bayes/ differ from what it would write (exit 1 when
any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

Reference. ArviZ 1.3.0 itself (arviz_stats 1.3.3, its latest release at 2026-12-05):
`arviz_stats.base.array_stats.rhat / ess / mcse` for a given `prob`, and `arviz_stats.ess({"x": draws}, ...)` (the
dict path, which resolves prob None to rcParams stats.ci_prob 0.89: tail quantiles 1 - 0.89 and 0.89, quantile 0.89)
for the cases without one (lane numfix, 2026-12-05: `prob` is a parameter of `mojolearn.bayes.ess`; its default is
that dict path's); `arviz_stats.summary` calls ess(method="tail") with none, so its ess_tail column takes the same
0.89 pair) and `arviz_stats.summary(...,
round_to='none')` for the seven summary columns (lane oracle-G1b, 2026-12-04; G1 had a transcription of ArviZ 0.12,
whose ESS sd and MCSE sd forms ArviZ has since replaced: the product now follows ArviZ 1.x).

Documented difference (recorded in the cases): a relative ESS of a constant series is 1 natively; ArviZ's `_ess`
returns the series' size for it whether or not `relative` is set.

The fixture's words (the check checks/native_tests/oracle_bayes.mojo hands them to bayes/diagnostics.mojo `diag_run`,
the host column the door hands an admitted CPU call to): `op` DIAG_RHAT / DIAG_ESS / DIAG_MCSE / DIAG_SUMMARY; words
METHOD (the RHAT_* / ESS_* / MCSE_* index, the door's order of the method names), RELATIVE, M chains, N draws, K
parameters, and for an ESS case given a prob, PROB_KIND (bayes/diagnostics.mojo ESS_PROB_ONE 1 / ESS_PROB_PAIR 2) with
the floats PROB_A (and PROB_B), which the check hands to `ess_prob_words`; one in64 slot, the C-order (M, N, K) draws; one output slot, K values (7 K for the summary, parameter-major
in the summary's column order mean, sd, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import arviz_stats
from arviz_stats.base import array_stats as AZ

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "bayes"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_bayes.py --write"
REF = f"ArviZ (arviz_stats {arviz_stats.__version__}) arviz_stats.base.array_stats rhat / ess / mcse, arviz_stats.summary"
RHAT_METHODS = ["rank", "split", "folded", "z_scale", "identity"]
# the ESS_* index order of bayes/diagnostics.mojo
ESS_METHODS = ["bulk", "tail", "mean", "sd", "median", "identity", "quantile", "local", "z_scale", "folded", "mad"]
# the prob cases of each method that reads one: (case suffix, None or a number or a pair); the suffix "" keeps the
# 0.05 tail cases' names
ESS_PROBS = {
    "tail": [("", 0.05), ("_default", None), ("_pair", (0.1, 0.8))],
    "quantile": [("", None), ("_p30", 0.3)],
    "local": [("", (0.25, 0.75))],
}
MCSE_METHODS = ["mean", "sd"]
WHY = ("float64 throughout; the sums run in index order natively and pairwise in numpy, the normal quantile is AS241 "
       "natively and scipy.stats.norm.ppf in ArviZ (both within a few ulps): 1e-10 relative")


def fx(name, call):
    return Fixture(FAMILY, "mojolearn.bayes." + name, REF, call, REGEN)


def rhat_method(x, method):
    return float(AZ.rhat(x, method=method))


def ess_method(x, method, relative=False, prob=None):
    """ArviZ's ESS of one (chain, draw) series. With no prob for a method that reads one, the dict path
    (`arviz_stats.ess`), whose default it is; else the array interface with the prob given."""
    if prob is None and method in ESS_PROBS:
        return float(arviz_stats.ess({"x": x}, method=method, relative=relative)["x"])
    kw = {} if prob is None else {"prob": prob}
    return float(AZ.ess(x, method=method, relative=relative, **kw))


def mcse_method(x, method):
    return float(AZ.mcse(x, method=method))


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


SHAPES = [("m4_n100_k3", 4, 100, 3), ("m2_odd_n57_k2", 2, 57, 2), ("m1_n80_k2", 1, 80, 2), ("m3_n8_k1", 3, 8, 1),
          ("const_m2_n10_k1", 2, 10, 1)]


def draws_of(tag, m, n, k):
    """The constant shape is every draw 1.5 (ArviZ's constant-series ESS; R-hat 0 / 0 = NaN)."""
    return np.full((m, n, k), 1.5) if tag.startswith("const") else draws(tag, m, n, k)


def build_one(which):
    name, methods, op, fn = {
        "rhat": ("rhat", RHAT_METHODS, "DIAG_RHAT", rhat_method),
        "ess": ("ess", ESS_METHODS, "DIAG_ESS", ess_method),
        "mcse": ("mcse", MCSE_METHODS, "DIAG_MCSE", mcse_method)}[which]
    f = fx(name, f"bayes.{name}(draws, method=...)")
    for tag, m, n, k in SHAPES:
        x = draws_of(tag, m, n, k)
        for mi, meth in enumerate(methods):
            variants = ESS_PROBS.get(meth, [("", None)]) if which == "ess" else [("", None)]
            for (suffix, prob), rel in [(v, r) for v in variants
                                        for r in ((0, 1) if which == "ess" and meth in ("bulk", "identity") else (0,))]:
                want = [fn(x[:, :, j], meth, bool(rel), prob) if which == "ess" else fn(x[:, :, j], meth)
                        for j in range(k)]
                why = WHY
                if rel and tag.startswith("const"):
                    # DOCUMENTED DIFFERENCE: ArviZ's `_ess` returns ary.size for a constant series even when
                    # relative=True; Mojolearn answers the relative ESS 1 (size / size)
                    assert all(w == x.shape[0] * 2 * (x.shape[1] // 2) or w == x.size for w in want), want
                    want = [1.0] * k
                    why = WHY + "; DOCUMENTED DIFFERENCE: ArviZ returns the size for a constant series with relative=True, Mojolearn 1"
                c = f.case(f"{tag}_{meth}{suffix}" + ("_relative" if rel else "")).items(k).op(op)
                c.word("METHOD", mi).word("RELATIVE", rel).word("M", m).word("N", n).word("K", k)
                if isinstance(prob, tuple):
                    c.word("PROB_KIND", 2).float("PROB_A", prob[0]).float("PROB_B", prob[1])
                elif prob is not None:
                    c.word("PROB_KIND", 1).float("PROB_A", prob)
                c.input64(x.ravel(), 1)
                c.output(want, 1, 1e-10, 1e-12).why(why)
    return f


def build_summary():
    f = fx("summary", "bayes.summary(draws)")
    cols = ["mean", "sd", "mcse_mean", "mcse_sd", "ess_bulk", "ess_tail", "r_hat"]
    for tag, m, n, k in SHAPES:
        x = draws_of(tag, m, n, k)
        table = arviz_stats.summary({"x": x}, fmt="wide", round_to="none")
        want = []
        for j in range(k):
            row = table.loc[f"x[{j}]"] if k > 1 or f"x[{j}]" in table.index else table.loc["x"]
            want += [float(row[c]) for c in cols]
        c = f.case(tag).items(k).op("DIAG_SUMMARY")
        c.word("METHOD", 0).word("RELATIVE", 0).word("M", m).word("N", n).word("K", k)
        c.input64(x.ravel(), 1)
        c.output(want, 7, 1e-10, 1e-12).why(WHY + "; Mojolearn's column order of arviz_stats.summary's columns")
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
