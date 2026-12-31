#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_copula_t.py -- the A/B of the Student t copula's margins on one NVIDIA L40S: the float32 continued
fraction and bisection (the default) beside the one binary64 tail body (-D MOJOLEARN_MCRISK_FAST_T_ONE_BODY). A STUDY
TOOL, never product execution: it writes its own measurements and no file of the product, and SciPy, which it imports, is
only what the answers are compared with (tools/ops/check_no_scipy.py lists it). Measured when Andrew asks for it.

    python3 tools/ops/ab_copula_t.py run --arm base|arm --out FILE
    python3 tools/ops/ab_copula_t.py summary FILE [FILE ...]

One process is one arm: it times the library its environment names (MOJOLEARN_LIB_DIR, MOJOLEARN_LIB_NAME,
MOJOLEARN_RUNTIME_LIB_DIR), and the two arms are two libraries of one commit and one column.
CASES: StudentTCopula(corr 0.5, df 4 and 30) rvs and logpdf at 2 and 5 dimensions, 100,000 and 1,000,000 samples. One
excluded warm-up call, then one scored call, or the median of 20 when the first scored call takes under 10 ms.
QUALITY, beside logpdf's times: its largest and mean absolute error against the density written out in float64 with
scipy.stats.t.ppf at the same points (rvs's own normal and chi-square draws are not visible from outside).
THE VERDICT (summary): per case arm / base and both arms' errors; FASTER or SLOWER past 2 percent.

Parallel plan: the timed calls are serial on the one GPU by nature (two at once would time each other); NumPy and SciPy
use the host's cores."""
import argparse
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_capi"))

SHAPES = tuple((dims, df, count) for dims in (2, 5) for df in (4.0, 30.0) for count in (100000, 1000000))
CORR = 0.5
SMALL_MS = 10.0
SMALL_N = 20
NOISE = 0.02
SEED = 7


def scored(call):
    """(the last answer, ms, calls): one excluded warm-up, then the rule of the module note."""
    call()
    t0 = time.perf_counter()
    answer = call()
    times = [(time.perf_counter() - t0) * 1000.0]
    if times[0] < SMALL_MS:
        for _ in range(SMALL_N - 1):
            t0 = time.perf_counter()
            answer = call()
            times.append((time.perf_counter() - t0) * 1000.0)
    return answer, statistics.median(times), len(times)


def reference_logpdf(u, dims, df):
    """The t copula's log density in float64."""
    import numpy as np
    from scipy.special import gammaln
    from scipy.stats import t
    x = t.ppf(np.asarray(u, dtype=np.float64), df)
    corr = np.full((dims, dims), CORR)
    np.fill_diagonal(corr, 1.0)
    q = np.einsum("ij,jk,ik->i", x, np.linalg.inv(corr), x)
    joint = (gammaln((df + dims) / 2) - gammaln(df / 2) - dims / 2 * np.log(df * np.pi)
             - np.linalg.slogdet(corr)[1] / 2 - (df + dims) / 2 * np.log1p(q / df))
    return joint - t.logpdf(x, df).sum(axis=1)


def cmd_run(args):
    import numpy as np
    import mojolearn_capi as ml
    with open(args.out, "a", encoding="utf-8") as sink:
        for dims, df, count in SHAPES:
            copula = ml.StudentTCopula(corr=CORR, df=df, k_dim=dims)
            u = np.random.default_rng(SEED).uniform(1e-3, 1.0 - 1e-3, (count, dims)).astype(np.float32)
            calls = (("rvs", lambda: copula.rvs(nobs=count, random_state=SEED)), ("logpdf", lambda: copula.logpdf(u)))
            for name, call in calls:
                answer, ms, times = scored(call)
                worst = mean = None
                if name == "logpdf":
                    error = np.abs(np.asarray(answer, dtype=np.float64).ravel() - reference_logpdf(u, dims, df))
                    worst, mean = float(error.max()), float(error.mean())
                row = {"arm": args.arm, "case": "%s d=%d df=%g n=%d" % (name, dims, df, count), "ms": ms, "calls": times,
                       "worst": worst, "mean": mean, "host": socket.gethostname(),
                       "library": os.environ.get("MOJOLEARN_LIB_DIR", "")}
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                print("%s %s: %.3f ms (%d), error %s / %s" % (args.arm, row["case"], ms, times, worst, mean))
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cells.setdefault(row["case"], {})[row["arm"]] = row
    red = 0
    print("case\tbase_ms\tarm_ms\tarm/base\tbase_worst\tarm_worst\tbase_mean\tarm_mean\tverdict")
    for case, arms in sorted(cells.items()):
        if set(arms) != {"base", "arm"}:
            print("%s\tINCOMPLETE: only %s" % (case, ", ".join(sorted(arms))))
            red = 1
            continue
        b, a = arms["base"], arms["arm"]
        ratio = a["ms"] / b["ms"]
        verdict = "FASTER" if ratio < 1.0 - NOISE else "SLOWER" if ratio > 1.0 + NOISE else "NOISE"
        if a["host"] != b["host"] or a["library"] == b["library"]:
            verdict, red = "REFUSED: the arms are not two libraries on one host", 1
        print("%s\t%.3f\t%.3f\t%.3f\t%s\t%s\t%s\t%s\t%s"
              % (case, b["ms"], a["ms"], ratio, b["worst"], a["worst"], b["mean"], a["mean"], verdict))
    return red


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=("base", "arm"), required=True)
    run.add_argument("--out", required=True)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
