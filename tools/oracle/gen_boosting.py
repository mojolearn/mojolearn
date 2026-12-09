#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the boosting family (lane oracle-G6, 2026-12-04): `mojolearn.AdaBoostClassifier` against
scikit-learn; `GradientBoosting` (and its scikit-learn-named adapters) against CatBoost's documented boosting step in
float64; `ensemble.catboost_auto_learning_rate` against its documented closed form.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_boosting.py [--write] [--jobs N]

GradientBoosting's reference. CatBoost is not in the oracle environment, so the reference is its documented algorithm
for the cases where it is a closed form, written here in float64 (a FLOAT64 RESTATEMENT, not the library): one
numeric feature with two values (so every symmetric depth-1 tree splits it at its one border), no bootstrap, random
strength 0, `leaf_estimation_iterations=1`; each iteration adds `learning_rate * sum(der1) / (sum(-der2) + l2)` to
each leaf (CatBoost's CalcAverage / Newton step with scaled L2 = l2 for unit weights), starting from the target mean
(boost_from_average) or 0. RMSE: der1 = y - F, der2 = -1; Logloss: der1 = y - sigmoid(F), der2 = -p (1 - p). The
output is the raw prediction.

Words. GBDT: N, LOSS (0 RMSE, 1 Logloss), ITERS, BFA, NEWTON (leaf method Newton 1 / Gradient 0), floats LR, L2;
input slot 0 the one feature column, slot 1 y. ADA: N D K N_EST; slot 0 X (C order), slot 1 the class codes;
outputs estimator_weights_, estimator_errors_, the training predictions (codes). AUTO_LR: floats A B C D N_ROWS ITERS;
output the rate.
"""
import ast
import math
import os
import pathlib
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sklearn
from sklearn.ensemble import AdaBoostClassifier

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "boosting"
SEED = 20261204
ROOT = pathlib.Path(__file__).resolve().parents[2]
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_boosting.py --write"


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def gbdt_closed_form(x, y, loss, iters, lr, l2, bfa):
    F = np.full(len(y), float(np.mean(y)) if bfa else 0.0)
    for _ in range(iters):
        if loss == 0:
            g, h = y - F, np.ones(len(y))
        else:
            p = 1.0 / (1.0 + np.exp(-F))
            g, h = y - p, p * (1.0 - p)
        for v in (0.0, 1.0):
            m = x == v
            F[m] += lr * g[m].sum() / (h[m].sum() + l2)
    return F


def gbdt_fixture(name, endpoint):
    f = Fixture(FAMILY, endpoint, "CatBoost's documented boosting step (CalcAverage / one Newton step per leaf, scaled "
                "L2) as a float64 restatement (catboost is not in the oracle environment)",
                f"{endpoint}(loss, n_estimators, max_depth=1, learning_rate, l2_leaf_reg, bootstrap_type='No', "
                "random_strength=0, leaf_estimation_iterations=1).fit(x, y)", REGEN)
    r = rng(name)
    why = ("float32 sums of n derivatives per leaf against float64: 1e-5 relative plus 1e-6 absolute per iteration "
           "(the leaf values are rounded to float32 in the model)")

    def case(cname, n, loss, iters, lr, l2, bfa, newton):
        x = (r.random(n) < 0.4).astype(np.float64)
        if loss == 0:
            y = f32(2.0 * x - 0.5 + 0.3 * r.normal(size=n))
        else:
            y = (r.random(n) < np.where(x > 0, 0.8, 0.3)).astype(np.float64)
        c = f.case(cname)
        c.items(n).op("GBDT")
        for k, v in (("N", n), ("LOSS", loss), ("ITERS", iters), ("BFA", 1 if bfa else 0),
                     ("NEWTON", 1 if newton else 0)):
            c.word(k, v)
        c.float("LR", lr).float("L2", l2)
        c.input(x, 1).input(y, 1)
        c.output(gbdt_closed_form(x, y, loss, iters, lr, l2, bfa), 1, 1e-5, 1e-6 * iters)
        c.why(why)

    if endpoint.endswith("Classifier"):
        case("logloss_one_step", 200, 1, 1, 1.0, 3.0, False, True)
        case("logloss_three_steps", 150, 1, 3, 0.5, 1.0, False, True)
    elif endpoint.endswith("Regressor"):
        case("rmse_one_step", 200, 0, 1, 1.0, 3.0, True, False)
        case("rmse_five_steps", 120, 0, 5, 0.3, 0.5, True, True)
    else:
        case("rmse_l2_0", 100, 0, 1, 1.0, 0.0, True, False)
        case("rmse_l2_3", 200, 0, 1, 1.0, 3.0, True, False)
        case("rmse_lr_iters", 150, 0, 4, 0.25, 2.0, True, True)
        case("rmse_no_average", 150, 0, 2, 0.5, 1.0, False, True)
        case("logloss_newton", 200, 1, 2, 0.7, 2.0, False, True)
    return f


def gen_gbdt():
    return gbdt_fixture("gbdt", "mojolearn.GradientBoosting")


def gen_gbdt_regressor():
    return gbdt_fixture("gbdt_reg", "mojolearn.GradientBoostingRegressor")


def gen_gbdt_classifier():
    return gbdt_fixture("gbdt_clf", "mojolearn.GradientBoostingClassifier")


def gen_ada():
    f = Fixture(FAMILY, "mojolearn.AdaBoostClassifier", f"scikit-learn {sklearn.__version__} "
                "sklearn.ensemble.AdaBoostClassifier (SAMME, DecisionTreeClassifier(max_depth=1))",
                "mojolearn.AdaBoostClassifier(n_estimators, random_state=0).fit(X, y)", REGEN)
    r = rng("ada")
    why = ("SAMME's weights and errors are float64 functions of the same stumps' weighted errors; the stumps split "
           "continuous features with fewer distinct values than the tree's bins, so both libraries see every "
           "threshold: 1e-5 relative; the predictions exact")

    def case(name, n, d, k, n_est):
        X = f32(r.random((n, d)))
        if k == 2:
            y = ((X[:, 0] + 0.6 * X[:, 1] + 0.3 * r.normal(size=n)) > 0.8).astype(int)
        else:
            y = np.digitize(X[:, 0] + 0.5 * X[:, 2] + 0.2 * r.normal(size=n), [0.5, 0.95])
        c = f.case(name)
        c.items(n).op("ADA")
        for kk, v in (("N", n), ("D", d), ("K", k), ("N_EST", n_est)):
            c.word(kk, v)
        c.input(X, d).input(y.astype(np.float64), 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = AdaBoostClassifier(n_estimators=n_est, random_state=0).fit(X, y)
        c.output(ref.estimator_weights_[:len(ref.estimators_)], 1, 1e-5, 1e-7)
        c.output(ref.estimator_errors_[:len(ref.estimators_)], 1, 1e-5, 1e-7)
        c.output(ref.predict(X).astype(np.float64), 1, 0.0, 0.0)
        c.why(why)

    case("binary", 60, 3, 2, 6)
    case("three_classes", 80, 3, 3, 5)
    return f


def gpu_table():
    # The GPU rows live in the core, gbdt/gbdt_auto_rate_table.mojo `_gpu_row` (lane PYW, wave 6, moved them there
    # unchanged from ensemble._GPU_AUTO_LEARNING_RATE): read as the same {(target, use_best, bfa): (A, B, C, D)}.
    text = (ROOT / "src" / "gbdt" / "gbdt_auto_rate_table.mojo").read_text()
    body = text.split("\ndef _gpu_row(", 1)[1].split("\ndef ", 1)[0]
    rows = re.findall(r'_key\("(\w+)", (True|False), (True|False)\):\s+return _row\(([^)]*)\)', body)
    if not rows:
        raise SystemExit("gbdt/gbdt_auto_rate_table.mojo: _gpu_row rows not found")
    return {(target, use_best == "True", bfa == "True"): tuple(ast.literal_eval(v) for v in values.split(", "))
            for target, use_best, bfa, values in rows}


def gen_auto_lr():
    f = Fixture(FAMILY, "mojolearn.ensemble.catboost_auto_learning_rate", "CatBoost's automatic learning rate as "
                "documented (exp(A log n + B) times exp(C log it + D) / exp(C log 1000 + D), capped at 0.5, rounded "
                "to six decimals) in float64 over the package's GPU coefficient rows",
                "mojolearn.ensemble.catboost_auto_learning_rate(loss, n_rows, iterations, use_best_model, "
                "boost_from_average)", REGEN)
    why = "a float64 closed form rounded to six decimals; exact unless a value sits on a rounding tie (none here)"
    table = gpu_table()
    k = 0
    for (loss, ub, bfa), (a, b, cc, d) in sorted(table.items()):
        for n_rows, iters in ((10000, 1000), (500, 100), (2_000_000, 5000), (20, 10)):
            rate = math.exp(a * math.log(n_rows) + b) * math.exp(cc * math.log(iters) + d) / math.exp(
                cc * math.log(1000.0) + d)
            want = round(min(rate, 0.5), 6)
            c = f.case(f"{loss}_{int(ub)}{int(bfa)}_{n_rows}_{iters}")
            c.items(1).op("AUTO_LR")
            for kk, v in (("A", a), ("B", b), ("C", cc), ("D", d), ("N_ROWS", n_rows), ("ITERS", iters)):
                c.float(kk, v)
            c.output([want], 1, 0.0, 5e-7)
            c.why(why)
            k += 1
    return f


BUILDERS = [gen_gbdt, gen_gbdt_regressor, gen_gbdt_classifier, gen_ada, gen_auto_lr]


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
