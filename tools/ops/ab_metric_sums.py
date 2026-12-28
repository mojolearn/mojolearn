#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_metric_sums.py -- the A/B of the metrics' binary64 sums and of the scorers that read a side on the device,
against the library before them, on one NVIDIA L40S. Test tooling only, never product execution; measured when Andrew asks
for it.

    python3 tools/ops/ab_metric_sums.py run --arm base|arm --tree TREE --lib-dir DIR --lib-name NAME --runtime-dir DIR --out FILE
    python3 tools/ops/ab_metric_sums.py summary FILE [FILE ...]

THE ARMS are two `identical` libraries of one GPU column. Each is reached through the Python package of ITS OWN tree
(TREE/python_capi), since the two trees' schemas differ. Tree, library directory, library name and runtime directory are
stated for every run and read back from the process: an installed mojolearn, or a variable of the caller's shell, is never
what is timed (the run is refused).
  base  the tree at 56c372a2b9: float32 sums, a search that brings every candidate's answers home. Or, for the cases kl and
        silhouette alone, this tree built with -D MOJOLEARN_METRIC_SUMS_FLOAT32.
  arm   this tree.
THE CASES are drawn here from fixed seeds, at two sizes each, neither of them a board dataset's: the default regression
errors, the curve metrics, the grouped sums, kl_divergence, silhouette_score, and cross_val_score by scorers of
probabilities, of decision values, of a regressor's numbers and of its numbers as clusters. One excluded warm-up call, then
one scored call, or the median of 20 when it takes under 10 ms.
THE VERDICT (summary): per case arm / base, both values and their difference (the quality: the arm's sums are the exact
ones); FASTER or SLOWER past 2 percent. Both arms must come from one host and one job.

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

SIZES = (700000, 3000000)
SMALL_MS = 10.0
SMALL_N = 20
NOISE = 0.02


def cases(ml, rows):
    """(name, call) of every case at `rows` rows."""
    import numpy as np
    from mojolearn_capi import metrics, model_selection
    rng = np.random.default_rng(7)
    y = rng.standard_normal(rows, dtype=np.float32)
    p = y + np.float32(0.5) * rng.standard_normal(rows, dtype=np.float32)
    w = rng.random(rows, dtype=np.float32)
    codes = (y > 0).astype(np.int64)
    called = (p > 0).astype(np.int64)
    share = 1.0 / (1.0 + np.exp(-p))
    mass = np.maximum(w, np.float32(1e-6))
    other = np.maximum(rng.random(rows, dtype=np.float32), np.float32(1e-6))
    yield "mse", lambda: metrics.mean_squared_error(y, p)
    yield "mae", lambda: metrics.mean_absolute_error(y, p)
    yield "r2", lambda: metrics.r2_score(y, p)
    yield "mse-weighted", lambda: metrics.mean_squared_error(y, p, sample_weight=w)
    yield "roc-auc", lambda: metrics.roc_auc_score(codes, p)
    yield "roc-auc-weighted", lambda: metrics.roc_auc_score(codes, p, sample_weight=w)
    yield "average-precision", lambda: metrics.average_precision_score(codes, p)
    yield "log-loss", lambda: metrics.log_loss(codes, share.astype(np.float32))
    yield "f1-weighted", lambda: metrics.f1_score(codes, called, sample_weight=w)
    yield "kl", lambda: metrics.kl_divergence(mass, other)
    few = rows // 100
    x = rng.standard_normal((few, 12), dtype=np.float32)
    groups = rng.integers(0, 5, few)
    x += groups[:, None].astype(np.float32)
    yield "silhouette", lambda: metrics.silhouette_score(x, groups)
    yield "calinski-harabasz", lambda: metrics.calinski_harabasz_score(x, groups)
    wide = rng.standard_normal((rows // 10, 12), dtype=np.float32)
    line = wide @ np.arange(1, 13, dtype=np.float32) + rng.standard_normal(rows // 10, dtype=np.float32)
    side = (line > 0).astype(np.int64)

    def search(estimator, target, scoring):
        return lambda: float(np.mean(model_selection.cross_val_score(estimator, wide, target, cv=5, scoring=scoring)))

    logistic = ml.LogisticRegression(max_iter=20)
    ridge = ml.Ridge(alpha=1.0)
    yield "search-log-loss", search(logistic, side, "neg_log_loss")
    yield "search-roc-auc", search(logistic, side, "roc_auc")
    yield "search-f1", search(logistic, side, "f1")
    yield "search-accuracy", search(logistic, side, "accuracy")
    yield "search-own-r2", search(ml.RandomForestRegressor(n_estimators=10, max_depth=6, random_state=0), line, None)
    yield "search-mae", search(ridge, line, "neg_mean_absolute_error")
    yield "search-rand", search(ridge, line, "rand_score")


def scored(call):
    """(the last value, ms, calls): one excluded warm-up, then the rule of the module note."""
    call()
    t0 = time.perf_counter()
    value = call()
    times = [(time.perf_counter() - t0) * 1000.0]
    if times[0] < SMALL_MS:
        for _ in range(SMALL_N - 1):
            t0 = time.perf_counter()
            value = call()
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(value), statistics.median(times), len(times)


def loaded(args):
    """The package of the run's own tree over the run's own library, or a refusal: (the module, the library's path)."""
    package = (Path(args.tree).expanduser() / "python_capi").resolve(strict=True)
    lib_dir = Path(args.lib_dir).expanduser().resolve(strict=True)
    runtime = Path(args.runtime_dir).expanduser().resolve(strict=True)
    wanted = [p for p in lib_dir.glob("lib%s.*" % args.lib_name) if p.suffix in (".so", ".dylib")]
    if len(wanted) != 1:
        raise SystemExit("REFUSED: %s holds %d libraries named %s" % (lib_dir, len(wanted), args.lib_name))
    if any(name == "mojolearn_capi" or name.startswith("mojolearn_capi.") for name in sys.modules):
        raise SystemExit("REFUSED: mojolearn_capi was imported before the run named its tree")
    os.environ.update(MOJOLEARN_LIB_DIR=str(lib_dir), MOJOLEARN_LIB_NAME=args.lib_name,
                      MOJOLEARN_RUNTIME_LIB_DIR=str(runtime))
    sys.path.insert(0, str(package))
    import mojolearn_capi as ml
    if package not in Path(ml.__file__).resolve().parents:
        raise SystemExit("REFUSED: mojolearn_capi is %s, not %s's" % (ml.__file__, package))
    maps = Path("/proc/self/maps")  # (the measurement box is Linux: the libraries this process holds)
    if maps.exists():
        held = {line.split(None, 5)[5].strip() for line in maps.read_text().splitlines() if "libmojolearn_core" in line}
        strays = sorted(path for path in held if Path(path).resolve().parent != lib_dir)
        if not held or strays:
            raise SystemExit("REFUSED: the process holds %s, not the library of %s" % (strays or "no library", lib_dir))
    return ml, str(wanted[0])


def cmd_run(args):
    ml, library = loaded(args)
    wanted = set(args.cases.split(",")) if args.cases else None
    with open(args.out, "a", encoding="utf-8") as sink:
        for rows in SIZES:
            for case, call in cases(ml, rows):
                if wanted is not None and case not in wanted:
                    continue
                value, ms, calls = scored(call)
                row = {"arm": args.arm, "case": case, "rows": rows, "ms": ms, "calls": calls, "value": value,
                       "host": socket.gethostname(), "library": library, "package": ml.__file__}
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                print("%s %s %d: %.3f ms (%d), %.17g" % (args.arm, case, rows, ms, calls, value))
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cells.setdefault((row["case"], row["rows"]), {})[row["arm"]] = row
    red = 0
    print("case\trows\tbase_ms\tarm_ms\tarm/base\tbase_value\tarm_value\tdifference\tverdict")
    for (case, rows), arms in sorted(cells.items()):
        if set(arms) != {"base", "arm"}:
            print("%s\t%d\tINCOMPLETE: only %s" % (case, rows, ", ".join(sorted(arms))))
            red = 1
            continue
        b, a = arms["base"], arms["arm"]
        ratio = a["ms"] / b["ms"]
        verdict = "FASTER" if ratio < 1.0 - NOISE else "SLOWER" if ratio > 1.0 + NOISE else "NOISE"
        if a["host"] != b["host"] or a["library"] == b["library"]:
            verdict, red = "REFUSED: the arms are not two libraries on one host", 1
        print("%s\t%d\t%.3f\t%.3f\t%.3f\t%.10g\t%.10g\t%.3g\t%s"
              % (case, rows, b["ms"], a["ms"], ratio, b["value"], a["value"], a["value"] - b["value"], verdict))
    return red


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=("base", "arm"), required=True)
    run.add_argument("--tree", required=True, help="the arm's source tree, whose python_capi package is used")
    run.add_argument("--lib-dir", required=True, help="the directory of the arm's libmojolearn_core")
    run.add_argument("--lib-name", required=True, help="its name: mojolearn_core_<target>_identical")
    run.add_argument("--runtime-dir", required=True, help="the directory of the Mojo runtime libraries it was built with")
    run.add_argument("--cases", default="", help="the cases to time, separated by commas (default: every one)")
    run.add_argument("--out", required=True)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
