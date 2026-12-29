#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_msel_units.py -- the A/B of the member sets that fit their GPU members side by side
(-D MOJOLEARN_MSEL_UNITS_GPU_PARALLEL, core/member_set_run.mojo) on one NVIDIA L40S. Test tooling only, never product
execution; measured when Andrew asks for it.

    python3 tools/ops/ab_msel_units.py run --arm base|arm --out FILE
    python3 tools/ops/ab_msel_units.py summary FILE [FILE ...]

One process is one arm: it times the library its environment names (MOJOLEARN_LIB_DIR, MOJOLEARN_LIB_NAME,
MOJOLEARN_RUNTIME_LIB_DIR), and the arms are two `identical` libraries of one commit and one GPU column.
  base  the default: the units (the folds and candidates of a search or a cross-validation, a calibration's folds) whose
        members run on the GPU are fitted one at a time.
  arm   the library built with the define: they are fitted on the host's workers side by side, on the one device.
THE CASES are drawn here from fixed seeds, at two sizes each, neither of them a board dataset's. One excluded warm-up call,
then one scored call, or the median of 20 when it takes under 10 ms.
THE VERDICT (summary): per case arm / base, FASTER or SLOWER past 2 percent. The units are independent, so both arms must
give the same numbers to the last bit: a case that differs is refused, and so is a run that ends in an error (written as a
row, so that a crash of the arm is its verdict). Both arms must come from one host and one job.

Parallel plan: the timed calls are serial on the one GPU by nature (two at once would time each other); NumPy draws on the
host's cores."""
import argparse
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python_capi") not in sys.path:
    sys.path.insert(0, str(ROOT / "python_capi"))

SIZES = (30000, 700000)
SMALL_MS = 10.0
SMALL_N = 20
NOISE = 0.02


def cases(ml, rows):
    """(name, call) of every case at `rows` rows; a call answers the numbers that decide whether the arms agree."""
    import numpy as np
    from mojolearn_capi import model_selection
    rng = np.random.default_rng(11)
    x = rng.standard_normal((rows, 14), dtype=np.float32)
    line = x @ np.arange(1, 15, dtype=np.float32) + rng.standard_normal(rows, dtype=np.float32)
    side = (line > 0).astype(np.int64)

    def scores(estimator, target):
        return lambda: np.asarray(model_selection.cross_val_score(estimator, x, target, cv=5)).tolist()

    def search(estimator, grid, target):
        return lambda: np.asarray(ml.GridSearchCV(estimator, grid, cv=3).fit(x, target).cv_results_["mean_test_score"]).tolist()

    def calibrated():
        model = ml.CalibratedClassifierCV(ml.LogisticRegression(max_iter=20), cv=3).fit(x, side)
        return np.asarray(model.predict_proba(x[:64])).ravel().tolist()

    forest = ml.RandomForestRegressor(n_estimators=10, max_depth=6, random_state=0)
    yield "cv-ridge", scores(ml.Ridge(alpha=1.0), line)
    yield "cv-logistic", scores(ml.LogisticRegression(max_iter=20), side)
    yield "cv-forest", scores(forest, line)
    yield "search-ridge", search(ml.Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0]}, line)
    yield "search-forest", search(forest, {"max_depth": [4, 6]}, line)
    yield "calibrated-logistic", calibrated


def scored(call):
    """(the last answer, ms, calls): one excluded warm-up, then the rule of the module note."""
    call()
    t0 = time.perf_counter()
    value = call()
    times = [(time.perf_counter() - t0) * 1000.0]
    if times[0] < SMALL_MS:
        for _ in range(SMALL_N - 1):
            t0 = time.perf_counter()
            value = call()
            times.append((time.perf_counter() - t0) * 1000.0)
    return value, statistics.median(times), len(times)


def cmd_run(args):
    import mojolearn_capi as ml
    with open(args.out, "a", encoding="utf-8") as sink:
        for rows in SIZES:
            for case, call in cases(ml, rows):
                row = {"arm": args.arm, "case": case, "rows": rows, "ms": 0.0, "calls": 0, "values": [], "error": "started",
                       "host": socket.gethostname(), "library": os.environ.get("MOJOLEARN_LIB_DIR", "")}
                sink.write(json.dumps(row) + "\n")  # (the row that stands when the process dies in the case)
                sink.flush()
                try:
                    row["values"], row["ms"], row["calls"] = scored(call)
                    row["error"] = ""
                except Exception as error:  # the arm's refusal is its verdict; the other cases still run
                    row["error"] = "%s: %s" % (type(error).__name__, error)
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                print("%s %s %d: %.3f ms (%d) %s" % (args.arm, case, rows, row["ms"], row["calls"], row["error"]))
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cells.setdefault((row["case"], row["rows"]), {})[row["arm"]] = row
    red = 0
    print("case\trows\tbase_ms\tarm_ms\tarm/base\tverdict")
    for (case, rows), arms in sorted(cells.items()):
        if set(arms) != {"base", "arm"}:
            print("%s\t%d\tINCOMPLETE: only %s" % (case, rows, ", ".join(sorted(arms))))
            red = 1
            continue
        b, a = arms["base"], arms["arm"]
        if a["error"] or b["error"]:
            print("%s\t%d\tREFUSED: base '%s', arm '%s'" % (case, rows, b["error"], a["error"]))
            red = 1
            continue
        ratio = a["ms"] / b["ms"]
        verdict = "FASTER" if ratio < 1.0 - NOISE else "SLOWER" if ratio > 1.0 + NOISE else "NOISE"
        if a["host"] != b["host"] or a["library"] == b["library"]:
            verdict, red = "REFUSED: the arms are not two libraries on one host", 1
        elif a["values"] != b["values"]:
            verdict, red = "REFUSED: the arms' numbers differ", 1
        print("%s\t%d\t%.3f\t%.3f\t%.3f\t%s" % (case, rows, b["ms"], a["ms"], ratio, verdict))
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
