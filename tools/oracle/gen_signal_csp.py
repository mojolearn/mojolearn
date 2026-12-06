#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The oracle fixtures of CSP and SPoC (lane new-csp, 2026-12-06): checks/oracle_fixtures/signal_csp/, one file per
estimator, written ONCE, offline, from MNE; the Mojo check checks/native_tests/oracle_signal_csp.mojo compares the
host column's fit and transform (signal/host/csp_host.mojo) to them. A TESTING TOOL: never product code, never run by
a test or the product.

Reference: mne.decoding.CSP and mne.decoding.SPoC (MNE >= 1.8; each file's `reference` line carries the version).

SIGNS: a generalized eigenvector's sign is the eigensolver's (LAPACK's is arbitrary, Mojolearn's Jacobi flips each
eigenvector's largest-magnitude entry positive before the back-substitution). Both sides are put in ONE canonical
form before the comparison: every filter row is multiplied by the sign of its largest-magnitude entry (the first on
a tie), and its pattern row by the same sign (pinv(V)'s row j changes sign with V's column j). The Mojo check applies
the same rule (`_canonical`).

The words (the check maps them onto signal/csp.mojo's CspRequest):
  N, C, T (input 0: X, float32 words N x C x T), K (classes; 0 for SPoC: input 1 the target), NCOMP, REG (0 None,
  1 a float, 2 ledoit_wolf, 3 oas, 4 shrunk), LOG (-1 None, 0 False, 1 True), COV_EST (0 concat, 1 epoch), INTO (0
  average_power, 1 csp_space), NORM_TRACE, RANK (-1 None, -2 full, or the rank), ORDER (0 mutual_info,
  1 alternate); float REGV; input 1 the class codes 0 .. K-1 as float32 words (or SPoC's target);
  outputs slot 0 filters_ (canonical), slot 1 patterns_ (canonical), slot 2 mean_, slot 3 std_, slot 4
  transform(X) (flattened: N x k, or N x k x T for csp_space).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_csp.py --write
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import mne
from mne.decoding import CSP, SPoC

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "signal_csp"
SEED = 20261206
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_signal_csp.py --write"
MNE = f"mne {mne.__version__}"
REG = {None: 0, "ledoit_wolf": 2, "oas": 3, "shrunk": 4}


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def canonical(filters, patterns):
    """Every filter row times the sign of its largest-magnitude entry (the first on a tie), its pattern row too."""
    f = np.array(filters, dtype=np.float64)
    p = np.array(patterns, dtype=np.float64)
    for j in range(f.shape[0]):
        k = int(np.argmax(np.abs(f[j])))
        if f[j, k] < 0:
            f[j] = -f[j]
            p[j] = -p[j]
    return f, p


def epochs(tag, n_per_class, c, t, gains):
    """Epochs of `c` channels mixing `c` sources by a fixed random matrix; class k scales source k by gains[k]."""
    r = rng(tag)
    mixing = r.normal(size=(c, c)) + 2.0 * np.eye(c)
    xs, ys = [], []
    for k, g in enumerate(gains):
        for _ in range(n_per_class):
            s = r.normal(size=(c, t))
            s[k % c] *= g
            xs.append(mixing @ s)
            ys.append(k)
    return f32(np.array(xs)), np.array(ys)


def case(fix, name, x, y, est, kind, words, regv=0.0, why=""):
    est.fit(x, y)
    feats = est.transform(x)
    f, p = canonical(est.filters_, est.patterns_)
    n, c, t = x.shape
    cs = fix.case(name).op("SPOC" if kind == "spoc" else "CSP")
    cs.word("N", n).word("C", c).word("T", t).word("K", 0 if kind == "spoc" else len(np.unique(y)))
    for key, value in words.items():
        cs.word(key, value)
    cs.float("REGV", regv)
    cs.input(x, 1).input(np.asarray(y, dtype=np.float32), 1)
    cs.output(f, 1, 2e-3, 2e-4).output(p, 1, 2e-3, 2e-4)
    cs.output(est.mean_, 1, 2e-3, 1e-6).output(est.std_, 1, 2e-3, 1e-6)
    cs.output(np.asarray(feats).ravel(), 1, 2e-3, 2e-4)
    cs.why(why or "MNE in float64, Mojolearn in float32: the covariances, the generalized eigenvectors (Cholesky + "
           "Jacobi against LAPACK's sygvd) and the band powers agree to float32's accumulated rounding")


def base_words(**kw):
    w = {"NCOMP": 4, "REG": 0, "LOG": -1, "COV_EST": 0, "INTO": 0, "NORM_TRACE": 0, "RANK": -1, "ORDER": 0}
    w.update(kw)
    return w


def gen_csp():
    fix = Fixture(FAMILY, "mojolearn.signal.CSP", f"{MNE} mne.decoding.CSP(n_components, reg, log, cov_est, "
                  "transform_into, norm_trace, rank, component_order).fit(X, y); filters_, patterns_, mean_, std_, "
                  "transform(X)", "mojolearn.signal.CSP(...).fit(X, y)", REGEN)
    x2, y2 = epochs("two", 12, 6, 128, [4.0, 0.25])
    case(fix, "two_default", x2, y2, CSP(n_components=4), "csp", base_words())
    case(fix, "two_alternate_log_false", x2, y2, CSP(n_components=3, log=False, component_order="alternate"), "csp",
         base_words(NCOMP=3, LOG=0, ORDER=1))
    case(fix, "two_epoch_norm_trace", x2, y2, CSP(n_components=4, cov_est="epoch", norm_trace=True), "csp",
         base_words(COV_EST=1, NORM_TRACE=1))
    case(fix, "two_csp_space", x2, y2, CSP(n_components=2, transform_into="csp_space"), "csp",
         base_words(NCOMP=2, INTO=1))
    for reg in ("ledoit_wolf", "oas", "shrunk"):
        for cov_est in ("concat", "epoch"):
            case(fix, f"two_{reg}_{cov_est}", x2, y2, CSP(n_components=4, reg=reg, cov_est=cov_est), "csp",
                 base_words(REG=REG[reg], COV_EST=int(cov_est == "epoch")))
    case(fix, "two_float_reg", x2, y2, CSP(n_components=4, reg=0.3), "csp", base_words(REG=1), regv=0.3)
    case(fix, "two_rank_full", x2, y2, CSP(n_components=4, rank="full"), "csp", base_words(RANK=-2))
    # a rank-deficient X (the average reference: one null direction) with its rank given
    xr = x2 - x2.mean(axis=1, keepdims=True)
    xr = f32(xr)
    case(fix, "two_avg_ref_rank", xr, y2, CSP(n_components=4, rank={"mag": 5}), "csp", base_words(RANK=5),
         why="the decomposition in the top-5 eigenspace of the classes' mean covariance; float32 against float64")
    x3, y3 = epochs("three", 10, 5, 96, [4.0, 0.25, 2.5])
    case(fix, "three_mutual_info", x3, y3, CSP(n_components=5), "csp", base_words(NCOMP=5),
         why="Pham's joint diagonalization (15 sweeps, eps 1e-6) in float32 against float64: the diagonalizer "
             "converges to the same filters to float32's rounding of the sweeps")
    case(fix, "three_ledoit_wolf_epoch", x3, y3, CSP(n_components=5, reg="ledoit_wolf", cov_est="epoch"), "csp",
         base_words(NCOMP=5, REG=2, COV_EST=1))
    return fix


def gen_spoc():
    fix = Fixture(FAMILY, "mojolearn.signal.SPoC", f"{MNE} mne.decoding.SPoC(n_components, reg, log, "
                  "transform_into, rank).fit(X, y); filters_, patterns_, mean_, std_, transform(X)",
                  "mojolearn.signal.SPoC(...).fit(X, y)", REGEN)
    r = rng("spoc")
    c, t, n = 6, 128, 30
    mixing = r.normal(size=(c, c)) + 2.0 * np.eye(c)
    y = r.uniform(0.5, 3.0, n)
    xs = []
    for e in range(n):
        s = r.normal(size=(c, t))
        s[0] *= np.sqrt(y[e])
        xs.append(mixing @ s)
    x = f32(np.array(xs))
    y32 = f32(y)
    case(fix, "default", x, y32, SPoC(n_components=4), "spoc", base_words(COV_EST=1))
    case(fix, "ledoit_wolf_log_false", x, y32, SPoC(n_components=3, reg="ledoit_wolf", log=False), "spoc",
         base_words(NCOMP=3, REG=2, LOG=0, COV_EST=1))
    case(fix, "csp_space", x, y32, SPoC(n_components=2, transform_into="csp_space"), "spoc",
         base_words(NCOMP=2, INTO=1, COV_EST=1))
    return fix


BUILDERS = [gen_csp, gen_spoc]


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
    # each estimator's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
