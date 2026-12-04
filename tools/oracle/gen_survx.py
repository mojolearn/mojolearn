#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the survx family (lane oracle-G5c, 2026-12-04): `AalenJohansenFitter` against lifelines 0.30.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_survx.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/survx/ differ from what it would write (exit 1
when any does); with --write it rewrites them. lifelines is called here, offline, ONCE per regeneration; nothing here
is imported by a test or by the product. The format is tools/oracle/oracle_fixture.py's; the check is
checks/native_tests/oracle_survx.mojo. The family computes in float64 and admits float64, so every input is `in64`.

The family's words:
- SURVX_OP_AJ: N, HAS_ENTRY, N_TIMELINE, the floats CAUSE and ALPHA; slots durations, event codes (0 censored, k the
  cause), weights, entry times (zeros without), the timeline (one word without). Outputs: the timeline, the
  cumulative incidence, the variance, the band ((lower, upper) per point), then (TABLE 1) the event table (time,
  removed, observed of any cause, observed of the cause, censored, entrance, at risk per row).

lifelines moves event times that two causes share by a random jitter; Mojolearn counts them at their time (its
documented choice), so every case keeps the causes' event times apart. Two documented differences are pinned with
their reason: (1) where the last row's subjects all have an event, lifelines' variance divides 0 by 0 (NaN) in the
term (F(t) - F(t_v))^2 d_v / (n_v (n_v - d_v)) with v = t; that term's factor is 0 and Mojolearn writes it as 0, so
the expectation there is lifelines' stated formula with the term 0, in float64 here (`aj_variance`), and the band from
it; (2) lifelines 0.30 with a given timeline returns NaN after the first point (its reindex of the incidence), so
that case's expectation is lifelines' own curve on its table times read as a right-continuous step at the timeline;
(3) where F is 0 lifelines' band is NaN and Mojolearn's is [0, 0].
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import lifelines
import numpy as np
from lifelines import AalenJohansenFitter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "survx"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_survx.py --write"
LIFELINES = f"lifelines {lifelines.__version__}"

AJ_WHY = ("float64: F is a prefix sum of S k / n terms and S a product of (1 - d / n) factors over at most a few"
          " hundred rows: rtol 1e-12 plus 1e-15; the variance a prefix sum of the delta-method terms (Mojolearn"
          " expands the squares into six prefix sums, lifelines sums the double sum directly: the expansion loses"
          " to cancellation up to F^2 times the rounding of the largest term): rtol 1e-9 plus 1e-13; the band a power"
          " of F through exp and log of those: rtol 1e-8 plus 1e-12; the timeline and the counts of the table exact")


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def aj_variance(table_pop, d, k, surv_prev, cif):
    """lifelines' stated delta-method variance (aalen_johansen_fitter.py `_bootstrap_variance`... the Marubini and
    Valsecchi form) in float64, with the 0 / 0 term of a row whose population all has an event written as 0."""
    out = np.zeros(len(cif))
    for u in range(len(cif)):
        v = 0.0
        for w in range(u + 1):
            nv, dv, kv = table_pop[w], d[w], k[w]
            if nv <= 0:
                continue
            if nv > dv:
                v += (cif[u] - cif[w]) ** 2 * dv / (nv * (nv - dv))
            v += surv_prev[w] ** 2 * kv * (nv - kv) / nv ** 3
            v -= 2 * (cif[u] - cif[w]) * surv_prev[w] * kv / nv ** 2
        out[u] = max(v, 0.0)
    return out


def loglog_band(f, var, alpha):
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2)
    se = np.sqrt(var)
    with np.errstate(all="ignore"):
        lo = f ** np.exp(-z * se / (f * np.log(f)))
        hi = f ** np.exp(z * se / (f * np.log(f)))
    flat = (f <= 0) | (f >= 1) | (se == 0)
    return np.where(flat, f, lo), np.where(flat, f, hi)


def aj_case(fix, name, d, c, cause=1, wt=None, entry=None, alpha=0.05, timeline=None, table=True, why=AJ_WHY):
    n = len(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aj = AalenJohansenFitter(alpha=alpha).fit(d, c, event_of_interest=cause, entry=entry, weights=wt)
    if aj.cumulative_density_.index.size != np.unique(aj.cumulative_density_.index.values).size:
        raise AssertionError(f"{name}: lifelines jittered the times (two causes share a time)")
    tt = aj.cumulative_density_.index.values.astype(float)
    f = aj.cumulative_density_.values.ravel()
    var = aj.variance_.values.ravel()
    band = aj.confidence_interval_.values.copy()
    et = aj.event_table
    if not np.all(np.isfinite(var)):
        # documented difference (1): the 0 / 0 term is 0
        pop = et["at_risk"].values - et["entrance"].values
        pop[0] = et["at_risk"].values[0]
        surv = np.cumprod(np.where(pop > 0, 1 - et["observed"].values / np.where(pop > 0, pop, 1), 1.0))
        mine = aj_variance(pop, et["observed"].values, et[f"observed_{cause}"].values, np.r_[1.0, surv[:-1]], f)
        bad = ~np.isfinite(var)
        if np.max(np.abs(mine[~bad] - var[~bad])) > 1e-12 * max(1.0, np.max(np.abs(var[~bad]))):
            raise AssertionError(f"{name}: the float64 transcription of the variance disagrees with lifelines")
        var = np.where(bad, mine, var)
        lo, hi = loglog_band(f, var, alpha)
        band[bad, 0], band[bad, 1] = lo[bad], hi[bad]
        why = why + ("; DOCUMENTED DIFFERENCE: lifelines' variance is NaN (0 / 0) on the last row(s), where every"
                     " subject at risk has an event; the term's factor F(t) - F(t_v) is 0, Mojolearn writes 0, the"
                     " expectation there is lifelines' formula with that term 0 (and the band from it)")
    zero = (f == 0.0) & np.isnan(band[:, 0])
    if zero.any():
        # documented difference (3): no incidence yet, the band is the point
        band[zero] = 0.0
        why = why + ("; DOCUMENTED DIFFERENCE: where F is 0 lifelines' log(-log) band is NaN (0 log 0); Mojolearn"
                     " writes the band [F, F] = [0, 0] there (survx/aj.mojo: F 0 or 1, or se 0, gives [F, F])")
    if timeline is not None:
        # documented difference (2): lifelines' curve read as a step at the given times
        idx = np.searchsorted(tt, timeline, side="right") - 1
        f = np.where(idx >= 0, f[np.maximum(idx, 0)], 0.0)
        var = np.where(idx >= 0, var[np.maximum(idx, 0)], 0.0)
        band = np.where((idx >= 0)[:, None], band[np.maximum(idx, 0)], 0.0)
        tt = np.asarray(timeline, dtype=float)
        why = why + ("; DOCUMENTED DIFFERENCE: lifelines 0.30 returns NaN after the first point of a given timeline;"
                     " the expectation is its own curve on the table times read as a right-continuous step there")
    c_ = fix.case(name).op("SURVX_OP_AJ").items(n).word("N", n).word("HAS_ENTRY", int(entry is not None))
    c_.word("N_TIMELINE", 0 if timeline is None else len(timeline)).word("TABLE", int(table))
    c_.float("CAUSE", float(cause)).float("ALPHA", alpha)
    c_.input64(d, 1).input64(c, 1).input64(np.ones(n) if wt is None else wt, 1)
    c_.input64(np.zeros(n) if entry is None else entry, 1).input64([0.0] if timeline is None else timeline, 1)
    c_.output(tt, 1, 0.0, 0.0).output(f, 1, 1e-12, 1e-15).output(var, 1, 1e-9, 1e-13)
    c_.output(np.asarray(band).ravel(), 2, 1e-8, 1e-12)
    if table:
        rows = np.column_stack([et.index.values.astype(float),
                                et[["removed", "observed", f"observed_{cause}", "censored", "entrance",
                                    "at_risk"]].values.astype(float)])
        c_.output(rows.ravel(), 7, 1e-12, 1e-12)
    return c_.why(why)


def distinct_times(r, n):
    return np.round(r.exponential(5.0, n), 3) + 0.0001 * np.arange(n)


def gen_aj():
    fix = fx("AalenJohansenFitter", f"{LIFELINES} lifelines.AalenJohansenFitter(alpha).fit(durations,"
             " event_observed, event_of_interest, entry, weights): cumulative_density_, variance_,"
             " confidence_interval_, event_table",
             "mojolearn.AalenJohansenFitter(alpha=a).fit(durations, event_observed, event_of_interest=k, entry=e,"
             " weights=w)")
    r = rng("aj")
    d = distinct_times(r, 80)
    c = r.integers(0, 3, 80).astype(float)
    aj_case(fix, "three_codes_cause_1", d, c)
    aj_case(fix, "three_codes_cause_2_alpha_10", d, c, cause=2, alpha=0.10)
    d = np.ceil(r.exponential(5.0, 90))
    c = np.where(r.uniform(size=90) < 0.3, 0.0, 1.0)
    c[(d % 2 == 0) & (c > 0)] = 2.0      # cause 2 only at even times: ties within a cause, none across causes
    aj_case(fix, "ties_within_a_cause", d, c)
    d = distinct_times(r, 60)
    c = r.integers(0, 3, 60).astype(float)
    c[np.argmax(d)] = 0.0                 # the last subject censored: the variance is finite everywhere
    aj_case(fix, "last_censored", d, c)
    entry = np.floor(r.uniform(0, 0.5, 60) * d * 100.0) / 100.0
    aj_case(fix, "left_truncation", d, c, entry=entry)
    aj_case(fix, "integer_weights", d, c, wt=r.integers(1, 4, 60).astype(float))
    aj_case(fix, "given_timeline", d, c, timeline=np.array([0.5, 1.0, 2.5, 4.0, 7.5, 12.0]), table=False)
    aj_case(fix, "hand_four", np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 1.0, 0.0]))
    return fix


BUILDERS = [gen_aj]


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
