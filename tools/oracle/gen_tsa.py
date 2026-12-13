#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the time-series functions with a deterministic statsmodels reference (`mojolearn.STL`,
`kpss_test`, `select_d`; lane oracle-G6, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_tsa.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/tsa/ differ from what it would write (exit 1 when
any does); with --write it rewrites them. statsmodels is called here, offline, on the float32-rounded series.

Words. STL (op STL): the twelve words of sequence/ops_impl.mojo `stl_impl` in its order, IP_B IP_N IP_PERIOD
IP_SEASONAL IP_TREND IP_LOW_PASS IP_DEGS (seasonal + 2 trend + 4 low_pass degree) IP_SJ IP_TJ IP_LJ IP_INNER IP_OUTER;
input the series (B, n) series-major; outputs seasonal, trend, weights, resid. KPSS (op KPSS): B N D DD S, float PVAL;
input the series (B, n) series-major (the door's layout after it reads the caller's columns); outputs the flags (1
stationary) and the statistics. SELECT_D (op SELECT_D): B N DD S DMAX, float PVAL; output the chosen d per series.
"""
import math
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import statsmodels
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import kpss

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "tsa"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_tsa.py --write"
SM = f"statsmodels {statsmodels.__version__}"


def fx(name, function, call):
    return Fixture(FAMILY, "mojolearn." + name, f"{SM} {function}", call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def next_odd(v):
    v = int(math.ceil(v))
    return v + 1 if v % 2 == 0 else v


def gen_stl():
    f = fx("STL", "statsmodels.tsa.seasonal.STL(...).fit(inner_iter, outer_iter)",
           "mojolearn.STL(period, ...).fit(y)")
    r = rng("stl")
    why = ("LOESS smoothers of the same windows, degrees and jumps in float32 against float64: the components are "
           "sums of weighted window means, 2e-4 relative to the series' scale; the robustness weights to 1e-3")

    def case(name, ys, period, seasonal=7, trend=None, low_pass=None, robust=False, degs=(1, 1, 1),
             jumps=(1, 1, 1)):
        ys = np.atleast_2d(f32(ys))
        b, n = ys.shape
        trend = trend or next_odd(1.5 * period / (1 - 1.5 / seasonal))
        low_pass = low_pass or next_odd(period + 1)
        inner, outer = (2, 15) if robust else (5, 0)
        c = f.case(name)
        c.items(b).op("STL")
        for k, v in (("B", b), ("N", n), ("PERIOD", period), ("SEASONAL", seasonal), ("TREND", trend),
                     ("LOW_PASS", low_pass), ("DEGS", degs[0] + 2 * degs[1] + 4 * degs[2]), ("SJ", jumps[0]),
                     ("TJ", jumps[1]), ("LJ", jumps[2]), ("INNER", inner), ("OUTER", outer)):
            c.word("IP_" + k, v)
        c.input(ys, 0)
        parts = {"seasonal": [], "trend": [], "weights": [], "resid": []}
        for y in ys:
            res = STL(y, period=period, seasonal=seasonal, trend=trend, low_pass=low_pass, seasonal_deg=degs[0],
                      trend_deg=degs[1], low_pass_deg=degs[2], robust=robust, seasonal_jump=jumps[0],
                      trend_jump=jumps[1], low_pass_jump=jumps[2]).fit(inner_iter=inner, outer_iter=outer)
            for k in parts:
                parts[k].append(np.asarray(getattr(res, k)))
        scale = float(np.max(np.abs(ys)))
        c.output(np.concatenate(parts["seasonal"]), 0, 2e-4, 2e-4 * scale)
        c.output(np.concatenate(parts["trend"]), 0, 2e-4, 2e-4 * scale)
        c.output(np.concatenate(parts["weights"]), 0, 1e-3, 1e-3)
        c.output(np.concatenate(parts["resid"]), 0, 2e-4, 2e-4 * scale)
        c.why(why)

    t = np.arange(96.0)
    base = 3 * np.sin(2 * np.pi * t / 12) + 0.05 * t
    case("monthly", base + 0.3 * r.normal(size=96), 12)
    case("robust_outliers", base + 0.3 * r.normal(size=96) + np.where(t % 17 == 3, 6.0, 0.0), 12, robust=True)
    case("batch_of_two", np.stack([base + 0.3 * r.normal(size=96), 2 * base + r.normal(size=96)]), 12)
    t7 = np.arange(70.0)
    case("weekly_degree0", np.cos(2 * np.pi * t7 / 7) + 0.02 * t7 + 0.2 * r.normal(size=70), 7, seasonal=9,
         degs=(0, 1, 1))
    case("jumps", base + 0.3 * r.normal(size=96), 12, seasonal=13, jumps=(2, 3, 2))
    return f


def kpss_ref(y, d, D, s, pval):
    x = np.asarray(y, dtype=np.float64)
    for _ in range(D):
        x = x[s:] - x[:-s]
    for _ in range(d):
        x = np.diff(x)
    n = len(x)
    lags = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
    if np.all(x == x[0]):
        return 0.0, 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, _, _ = kpss(x, regression="c", nlags=lags)
    return stat, 1 if p > pval else 0


def series_bank(r, n):
    t = np.arange(n, dtype=np.float64)
    return [r.normal(size=n), np.cumsum(r.normal(size=n)), 0.05 * t + r.normal(size=n),
            np.sin(2 * np.pi * t / 12) * 2 + np.cumsum(r.normal(size=n)) * 0.3]


def gen_kpss():
    f = fx("kpss_test", "statsmodels.tsa.stattools.kpss(regression='c', nlags=ceil(12 (n / 100)^(1/4))) (cuML's "
           "kpss_test: the same statistic, Bartlett weights and p-value table) after d simple and D seasonal "
           "differences", "mojolearn.kpss_test(y, d, D, s, pval_threshold, return_statistic=True)")
    r = rng("kpss")
    why = ("float32 partial sums of n residuals against float64: 1e-4 relative on the statistic; the flag is the "
           "p-value table's decision (no series sits within the band of a critical value)")

    def case(name, series, d=0, D=0, s=0, pval=0.05):
        ys = f32(np.stack(series))
        b, n = ys.shape
        c = f.case(name)
        c.items(b).op("KPSS")
        for k, v in (("B", b), ("N", n), ("D", d), ("DD", D), ("S", s)):
            c.word(k, v)
        c.float("PVAL", pval)
        c.input(ys, 0)
        res = [kpss_ref(y, d, D, s, pval) for y in ys]
        c.output([float(fl) for _, fl in res], 0, 0.0, 0.0)
        c.output([st for st, _ in res], 0, 1e-4, 1e-6)
        c.why(why)

    case("levels_n200", series_bank(r, 200))
    case("first_difference", series_bank(r, 150), d=1)
    case("seasonal_difference", series_bank(r, 144), D=1, s=12)
    case("both_differences", series_bank(r, 160), d=1, D=1, s=12)
    case("short_n30", series_bank(r, 30))
    case("threshold_0_1", series_bank(r, 120), pval=0.1)
    case("constant_series", [np.full(50, 2.5), r.normal(size=50)])
    return f


def gen_select_d():
    f = fx("select_d", "statsmodels.tsa.stattools.kpss for d = 0 .. d_max - 1, the first stationary order "
           "(cuML auto_arima's choice of d), d_max when none is", "mojolearn.select_d(y, D, s, d_max, pval_threshold)")
    r = rng("select_d")
    why = "an integer decision per series; exact"

    def case(name, series, D=0, s=0, d_max=None, pval=0.05):
        ys = f32(np.stack(series))
        b, n = ys.shape
        d_max = 2 - D if d_max is None else d_max
        c = f.case(name)
        c.items(b).op("SELECT_D")
        for k, v in (("B", b), ("N", n), ("DD", D), ("S", s), ("DMAX", d_max)):
            c.word(k, v)
        c.float("PVAL", pval)
        c.input(ys, 0)
        chosen = []
        for y in ys:
            pick = d_max
            for order in range(d_max):
                if kpss_ref(y, order, D, s, pval)[1]:
                    pick = order
                    break
            chosen.append(pick)
        c.output(chosen, 0, 0.0, 0.0)
        c.why(why)

    bank = series_bank(r, 200) + [np.cumsum(np.cumsum(r.normal(size=200)))]
    case("defaults", bank)
    case("seasonal", series_bank(r, 144), D=1, s=12)
    case("d_max_1", bank, d_max=1)
    return f


BUILDERS = [gen_stl, gen_kpss, gen_select_d]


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
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
