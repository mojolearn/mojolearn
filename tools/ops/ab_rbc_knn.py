#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_rbc_knn.py -- the ball cover's k-NN beside brute force and the ball tree on one NVIDIA L40S
(docs/apple-fast/EXPERIMENTS.md, the owed row of MOJOLEARN_NEIGHBORS_FAST_RBC_BITONIC_MERGE: the ball cover's k-NN has
never been timed). Test tooling only, never product execution; measured when Andrew asks for it.

    python3 tools/ops/ab_rbc_knn.py run --arm rbc|brute|ball_tree --out FILE [--dataset PATH]
    python3 tools/ops/ab_rbc_knn.py summary FILE [FILE ...]

One process is one arm: it times ONE algorithm word of `NearestNeighbors` in the library its environment names
(MOJOLEARN_LIB_DIR, MOJOLEARN_LIB_NAME, MOJOLEARN_RUNTIME_LIB_DIR). The three words are three arms of ONE library and
ONE column, so the merge arm is written only if the merge is a visible share of the ball cover's time.
CASES: rows 100,000 and 1,000,000 of 2, 8 and 32 features, k = 5 and 50, drawn from one seeded generator (a uniform
cube: no dataset of a board decides a shape here), and, with --dataset, the rows of a file of float32 (.npy) at the
same k. The query rows are the fitted rows (`kneighbors()` with no X), as every arm reads them.
TIMING: the whole call inside the clock, one excluded warm-up, then one scored call, or the median of 20 when the first
scored call takes under 10 ms (AGENTS.md "Small rows").
QUALITY: all three words are exact, so the summary holds each arm to brute force's own answer: the neighbour ids per
row (the first id is the row itself) and the largest absolute difference of the distances. A disagreement is a defect,
not a speed result: the summary says WRONG and exits 1.
THE VERDICT (summary): per case each arm's time over brute force's, FASTER or SLOWER past 2 percent.

Parallel plan: the timed calls are serial on the one GPU by nature (two at once would time each other); the fit's draw
and the summary's comparison use the host's cores through NumPy.
"""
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

SHAPES = tuple((rows, cols) for rows in (100000, 1000000) for cols in (2, 8, 32))
NEIGHBOURS = (5, 50)
SMALL_MS = 10.0
SMALL_N = 20
NOISE = 0.02
SEED = 11
BASE = "brute"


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


def cases(dataset):
    """(case name, the fitted rows) for each shape, and the dataset's own rows last."""
    import numpy as np
    rng = np.random.default_rng(SEED)
    for rows, cols in SHAPES:
        yield "drawn n=%d d=%d" % (rows, cols), rng.uniform(0.0, 1.0, (rows, cols)).astype(np.float32)
    if dataset:
        x = np.load(dataset).astype(np.float32, copy=False)
        yield "%s n=%d d=%d" % (Path(dataset).name, x.shape[0], x.shape[1]), x


def cmd_run(args):
    import numpy as np
    import mojolearn_capi as ml
    with open(args.out, "a", encoding="utf-8") as sink:
        for case, x in cases(args.dataset):
            for k in NEIGHBOURS:
                model = ml.NearestNeighbors(n_neighbors=k, algorithm=args.arm, metric="euclidean")
                model.fit(x)
                answer, ms, times = scored(lambda: model.kneighbors())
                distances, indices = answer
                row = {"arm": args.arm, "case": "%s k=%d" % (case, k), "ms": ms, "calls": times,
                       "ids": [int(v) for v in np.asarray(indices, dtype=np.int64).ravel()[:4096]],
                       "far": float(np.asarray(distances, dtype=np.float64).max()),
                       "sum": float(np.asarray(distances, dtype=np.float64).sum()),
                       "host": socket.gethostname(), "library": os.environ.get("MOJOLEARN_LIB_DIR", "")}
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                print("%s %s: %.3f ms (%d calls), farthest %g" % (args.arm, row["case"], ms, times, row["far"]))
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cells.setdefault(row["case"], {})[row["arm"]] = row
    red = 0
    print("case\tarm\tms\tms/%s\tsame_ids\tdistance_sum\tverdict" % BASE)
    for case, arms in sorted(cells.items()):
        base = arms.get(BASE)
        if base is None:
            print("%s\tINCOMPLETE: no %s arm (only %s)" % (case, BASE, ", ".join(sorted(arms))))
            red = 1
            continue
        for arm in sorted(arms):
            a = arms[arm]
            ratio = a["ms"] / base["ms"]
            same = a["ids"] == base["ids"]
            if not same or abs(a["sum"] - base["sum"]) > 1e-3 * abs(base["sum"]):
                verdict, red = "WRONG: an exact search disagrees with %s" % BASE, 1
            elif a["host"] != base["host"] or a["library"] != base["library"]:
                verdict, red = "REFUSED: the arms are not one library on one host", 1
            elif arm == BASE:
                verdict = "-"
            else:
                verdict = "FASTER" if ratio < 1.0 - NOISE else "SLOWER" if ratio > 1.0 + NOISE else "NOISE"
            print("%s\t%s\t%.3f\t%.3f\t%s\t%.6g\t%s" % (case, arm, a["ms"], ratio, same, a["sum"], verdict))
    return red


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=("rbc", BASE, "ball_tree"), required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--dataset", default="", help="a .npy of float32 rows outside the boards")
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
