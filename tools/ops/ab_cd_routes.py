#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of Mojolearn
"""tools/ops/ab_cd_routes.py -- the two A/Bs of the coordinate descent's opt-in routes on one NVIDIA L40S. Test tooling
only, never product execution; measured when Andrew asks for it.

    python3 tools/ops/ab_cd_routes.py run --pair gram|random --arm base|arm --dataset DS --out FILE
    python3 tools/ops/ab_cd_routes.py summary FILE [FILE ...]

THE PAIRS. One process is one arm: it times the library its environment names (MOJOLEARN_LIB_DIR, MOJOLEARN_LIB_NAME,
MOJOLEARN_RUNTIME_LIB_DIR), and the two arms are two libraries of one commit, one column and one mode.
  gram    the `fast` library (sm_80 fast), the arm built with -D MOJOLEARN_CD_FAST_GRAM_SWEEPS: the covariance form on one
          device in place of the row sweeps. Cases: Lasso and ElasticNet with precompute='auto' (the default), Lasso with
          precompute=True. The whole fit is timed to convergence: the Gram matrix is paid once and the sweeps earn it
          back, so an iteration cap would decide the arm by the cap.
  random  the `identical` library (sm_89 identical), the arm built with -D MOJOLEARN_CD_RANDOM_FUSED: the fused coordinate
          of selection='random' in place of six launches. Cases: Lasso and ElasticNet, selection='random',
          precompute=False (the row sweeps), 20 epochs with tol=0, so both arms run the same 20 sweeps; the coefficients
          must be the same bits (the summary refuses the pair otherwise).
THE DATASETS. taxireg (narrow) and istella (wide) at full size, and synth-1000000x48 (no board dataset), a shape between them.
Inputs are standardized once, outside every clock. One excluded warm-up fit, then one scored fit, or the median of 20 when
the warm-up's follower takes under 10 ms.
THE VERDICT (summary): per case arm / base, both arms' held-out R2 and iterations, the largest coefficient difference;
FASTER or SLOWER past 2 percent. Both arms of a pair must come from one host and one job.

Parallel plan: the timed fits are serial on the one GPU by nature (two at once would time each other); the loaders and
NumPy use the host's cores."""
import argparse
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "python_capi", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DATASETS = {"taxireg": None, "istella": None, "synth-1000000x48": (1000000, 48)}
MODES = {"gram": "fast", "random": "identical"}
SMALL_MS = 10.0
SMALL_N = 20
NOISE = 0.02

#: pair -> ((case, estimator, parameters), ...); every work-changing parameter is stated
_WHOLE = {"alpha": 0.01, "fit_intercept": True, "max_iter": 1000, "tol": 1e-4, "selection": "cyclic", "positive": False}
_DRAWN = {"alpha": 0.01, "fit_intercept": True, "max_iter": 20, "tol": 0.0, "selection": "random", "random_state": 0,
          "precompute": False, "positive": False}
CASES = {
    "gram": (("lasso-auto", "Lasso", dict(_WHOLE, precompute="auto")),
             ("enet-auto", "ElasticNet", dict(_WHOLE, precompute="auto", l1_ratio=0.5)),
             ("lasso-true", "Lasso", dict(_WHOLE, precompute=True))),
    "random": (("lasso-random", "Lasso", _DRAWN), ("enet-random", "ElasticNet", dict(_DRAWN, l1_ratio=0.5))),
}


def load(dataset):
    """(X, y, X_test, y_test), float32 and C order, standardized by the training rows (a constant column divides by 1)."""
    import numpy as np
    import speed_gbdt_arm as spec
    shape = DATASETS[dataset]
    if shape is None:
        data = spec.load_with_fallback(dataset, "shipped")
    else:
        x, y = spec._synth_regression(shape[0], shape[1], 7)
        data = spec._split_tail(x, y, "regression", dataset)
    big = np.finfo(np.float32).max

    def clean(a):
        a = np.asarray(a, dtype=np.float32)
        return np.where(np.isfinite(a) & (np.abs(a) < big), a, np.float32(0.0))  # istella's missing sentinel is 0

    x, xt = clean(data.X_train), clean(data.X_test)
    y, yt = clean(data.y_train).ravel(), clean(data.y_test).ravel()
    mean, std = x.mean(axis=0, dtype=np.float64), x.std(axis=0, dtype=np.float64)
    std[std == 0.0] = 1.0
    ym, ys = float(y.mean(dtype=np.float64)), float(y.std(dtype=np.float64)) or 1.0

    def scaled(a):
        return np.ascontiguousarray(((a - mean) / std).astype(np.float32))

    return scaled(x), ((y - ym) / ys).astype(np.float32), scaled(xt), ((yt - ym) / ys).astype(np.float32)


def scored(fit):
    """(the last model, ms, calls): one excluded warm-up, then the rule of the module note."""
    fit()
    t0 = time.perf_counter()
    model = fit()
    times = [(time.perf_counter() - t0) * 1000.0]
    if times[0] < SMALL_MS:
        for _ in range(SMALL_N - 1):
            t0 = time.perf_counter()
            model = fit()
            times.append((time.perf_counter() - t0) * 1000.0)
    return model, statistics.median(times), len(times)


def cmd_run(args):
    import numpy as np
    import mojolearn_capi as ml
    x, y, xt, yt = load(args.dataset)
    with open(args.out, "a", encoding="utf-8") as sink:
        for case, name, params in CASES[args.pair]:
            cls = getattr(ml, name)

            def fit():
                return cls(numeric_mode=MODES[args.pair], **params).fit(x, y)

            model, ms, calls = scored(fit)
            left = yt - np.asarray(model.predict(xt), dtype=np.float64).ravel()
            r2 = 1.0 - float(left @ left) / float(((yt - yt.mean(dtype=np.float64)) ** 2).sum())
            row = {"pair": args.pair, "arm": args.arm, "dataset": args.dataset, "case": case, "ms": ms, "calls": calls,
                   "rows": int(x.shape[0]), "features": int(x.shape[1]), "n_iter": int(model.n_iter_), "r2": r2,
                   "coef": [float(v) for v in np.asarray(model.coef_).ravel()], "params": params,
                   "host": socket.gethostname(), "library": os.environ.get("MOJOLEARN_LIB_DIR", ""),
                   "library_name": os.environ.get("MOJOLEARN_LIB_NAME", "")}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print("%s %s %s %s: %.3f ms (%d), %d iterations, r2 %.6f"
                  % (args.pair, args.arm, args.dataset, case, ms, calls, row["n_iter"], r2))
    return 0


def cmd_summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cells.setdefault((row["pair"], row["dataset"], row["case"]), {})[row["arm"]] = row
    red = 0
    print("pair\tdataset\tcase\tbase_ms\tarm_ms\tarm/base\tbase_iter\tarm_iter\tbase_r2\tarm_r2\tmax_coef_diff\tverdict")
    for (pair, dataset, case), arms in sorted(cells.items()):
        if set(arms) != {"base", "arm"}:
            print("%s\t%s\t%s\tINCOMPLETE: only %s" % (pair, dataset, case, ", ".join(sorted(arms))))
            red = 1
            continue
        b, a = arms["base"], arms["arm"]
        ratio = a["ms"] / b["ms"]
        diff = max(abs(p - q) for p, q in zip(a["coef"], b["coef"]))
        verdict = "FASTER" if ratio < 1.0 - NOISE else "SLOWER" if ratio > 1.0 + NOISE else "NOISE"
        if a["host"] != b["host"] or a["library"] == b["library"]:
            verdict, red = "REFUSED: the arms are not two libraries on one host", 1
        elif pair == "random" and (diff != 0.0 or a["n_iter"] != b["n_iter"]):
            verdict, red = "REFUSED: the arms' coefficients or sweeps differ", 1
        print("%s\t%s\t%s\t%.3f\t%.3f\t%.3f\t%d\t%d\t%.6f\t%.6f\t%.3g\t%s"
              % (pair, dataset, case, b["ms"], a["ms"], ratio, b["n_iter"], a["n_iter"], b["r2"], a["r2"], diff, verdict))
    return red


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--pair", choices=sorted(CASES), required=True)
    run.add_argument("--arm", choices=("base", "arm"), required=True)
    run.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    run.add_argument("--out", required=True)
    summary = sub.add_parser("summary")
    summary.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
