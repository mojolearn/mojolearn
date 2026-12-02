#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EDGE SHAPES, trees share: every public tree estimator of an INSTALLED wheel x the degenerate input shapes, fit then
predict / transform / score, one line per case (lane edge-hunt-trees, 2026-12-02).

    python -I tools/ops/edge_shapes_trees.py [--devices cpu,default] [--jobs N] [--only NAME[,NAME]] [--list]

Runs ONCE PER RELEASE only (Andrew, 2026-12-02): the release's CPU gate on the free GitHub runner and the release
gate's box smoke. Never on measurement builds, development builds or per-lane checks.

What it asks. The estimators are generated, not hand-listed: every `mojolearn.<Name>` the verify endpoint census
(`mojolearn._verification_endpoint_data`, shipped in the wheel) lists with a `fit` (or `shap_values`) endpoint and
whose class lives in a tree module (RandomForest, ExtraTrees, DecisionTree, GradientBoosting and its adapters,
DART, AdaBoost, Bagging, IsolationForest, RandomTreesEmbedding, the tree meta-estimators, the explainers). A new
tree estimator is covered without editing this file; one the recipes cannot build prints SKIP with the reason.
GradientBoosting runs once per loss in `mojolearn.ensemble.LOSSES`, plus cat_features, one_hot_features and eval_set.
Each (estimator, device) is one unit, run in its own process (a native crash fails the one case and the unit
resumes at the next), the units spread over every core (`--jobs`, default the CPU count). Inputs are tiny (at most
40 x 8, 3 estimators or iterations): the shape and the path are under test, never model quality.

Per case: PASS (answered, the output has the rows asked for, and where the same data arrives in another form, C vs
F order, a strided view, a list, one row of many, the answer equals the reference fit's), REFUSED (a clear refusal:
ValueError / TypeError / NotImplementedError / a RuntimeError naming mojolearn), FAIL (a crash, a wrong-entry or
internal error, a shape change, a value that differs between forms of the same data, or an answer where a refusal is
due: 0 rows, 1-D X, the wrong width). Summary `EDGE-SHAPES share=trees pass=.. refused=.. skip=.. fail=..`; exit 1
on any FAIL. Deterministic (fixed seeds), no network, no files. A testing tool: NumPy builds inputs and compares
outputs; it computes no product value."""
import argparse
import concurrent.futures
import inspect
import json
import os
import re
import subprocess
import sys
import traceback

SHARE = "trees"
TREE_MODULES = re.compile(r"(^|\.)(_trees_\w+|randomforest|extratrees|ensemble|_iforest_impl|_gbdt_adapters|"
                          r"_expansion_trees|_forest_protocol)$")
#: an error text that is a defect, never a refusal: a missing entry on this image, an internal fault
WRONG_ENTRY = re.compile(r"binding has no|has no gbdt_|is not connected|kernelId|requires the compiled entr|"
                         r"rebuild the|internal error|Segmentation|NULL|wrote \d+ of|wrote width|native forest export|"
                         r"unexpected|object has no attribute", re.I)
REFUSAL_TYPES = (ValueError, TypeError, NotImplementedError)
TOL = dict(rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------ inputs

def _np():
    import numpy as np
    return np


def data(n=40, d=4, seed=0):
    np = _np()
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def labels(X, kind):
    np = _np()
    s = X[:, 0] + (0.5 * X[:, 1] if X.shape[1] > 1 else 0)
    if kind == "binary":
        y = (s > np.median(s)).astype(np.int64)
        if y.min() == y.max() and len(y) > 1:
            y[0] = 1 - y[0]
        return y
    if kind == "multi":
        return np.digitize(s, np.quantile(s, [1 / 3, 2 / 3])).astype(np.int64) if len(s) > 2 else np.arange(len(s)) % 3
    if kind == "multi_reg":
        return np.stack([s, -s], axis=1).astype(np.float32)
    if kind == "rank":
        return np.clip(np.round(s - s.min()), 0, 3).astype(np.float32)
    return s.astype(np.float32)


# ------------------------------------------------------------------ estimators

def census_names():
    """Public tree estimators from the verify endpoint census in the installed wheel."""
    from mojolearn import _verification_endpoint_data as census
    ops = {}
    for row in census.DATA["endpoints"]:
        public = row.get("public") or ""
        if public.count(".") == 1 and public.startswith("mojolearn."):
            ops.setdefault(public.split(".", 1)[1], set()).add(row.get("op"))
    import mojolearn
    names = []
    for name, have in sorted(ops.items()):
        if not ({"fit", "shap_values"} & have):
            continue
        try:
            cls = getattr(mojolearn, name)
        except Exception:
            continue
        if inspect.isclass(cls) and TREE_MODULES.search(cls.__module__ or ""):
            names.append(name)
    return names


def _kw(cls, device, **extra):
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    kw = {}
    for key, value in (("n_estimators", 3), ("max_depth", 3), ("random_state", 0), ("num_leaves", 4)):
        if key in params:
            kw[key] = value
    if device != "default" and "device" in params:
        kw["device"] = device
    kw.update(extra)
    return {k: v for k, v in kw.items() if k in params or k in extra}


def _tree(classifier, device):
    import mojolearn as ml
    cls = ml.DecisionTreeClassifier if classifier else ml.DecisionTreeRegressor
    return cls(**_kw(cls, device, max_depth=2))


def build(name, device, loss=None, extra=None):
    """(estimator, target kind, fit keyword maker) for `name`; target kind None: unsupervised."""
    import mojolearn as ml
    cls = getattr(ml, name)
    params = inspect.signature(cls.__init__).parameters
    classifier = "Classifier" in name
    extra = dict(extra or {})
    if name == "GradientBoosting":
        kind = {"Logloss": "binary", "CrossEntropy": "binary", "MultiClass": "multi", "MultiClassOneVsAll": "multi",
                "MultiRMSE": "multi_reg", "PairLogit": "rank", "YetiRank": "rank", "lambdarank": "rank",
                "rank_xendcg": "rank", "QueryRMSE": "rank", "QuerySoftMax": "binary"}.get(loss, "reg")
        if loss in ("Poisson", "Tweedie", "LogLinQuantile"):
            kind = "positive"
        # the losses that take a parameter get a valid one, so their cases reach the fit
        for key, value in {"Lq": ("loss_q", 2.0), "Huber": ("loss_delta", 1.0), "Tweedie": ("loss_variance_power", 1.5),
                           "Quantile": ("loss_alpha", 0.5), "Expectile": ("loss_alpha", 0.5)}.items():
            if loss == key:
                extra.setdefault(*value)
        return cls(**_kw(cls, device, loss=loss, **extra)), kind
    if name == "ExperimentalTwoLevelFeatureFreq":
        return cls(**_kw(cls, device, sources=[0, 1])), "reg"
    if "estimator" in params and params["estimator"].default is inspect.Parameter.empty or name in (
            "BaggingClassifier", "BaggingRegressor", "AdaBoostClassifier", "AdaBoostRegressor",
            "CalibratedClassifierCV"):
        extra["estimator"] = _tree(classifier or name == "CalibratedClassifierCV", device)
    if "estimators" in params:
        extra["estimators"] = [("a", _tree(classifier, device)), ("b", _tree(classifier, device))]
    if name == "CalibratedClassifierCV":
        extra["cv"] = 2
        classifier = True
    if name in ("IsolationForest", "RandomTreesEmbedding"):
        return cls(**_kw(cls, device, **extra)), None
    if name == "MultiOutputRegressor":
        return cls(**_kw(cls, device, **extra)), "multi_reg"
    if name == "MultiOutputClassifier":
        return cls(**_kw(cls, device, **extra)), "multi_clf"
    return cls(**_kw(cls, device, **extra)), ("binary" if classifier else "reg")


def target(kind, X):
    np = _np()
    if kind == "positive":
        return np.abs(labels(X, "reg")) + 0.1
    if kind == "multi_clf":
        return np.stack([labels(X, "binary"), labels(X, "binary")[::-1]], axis=1)
    return labels(X, kind)


# ------------------------------------------------------------------ queries

def query(model, X):
    """Every answer the fitted model gives on X, by method name."""
    out = {}
    for method in ("predict", "predict_proba", "decision_function", "score_samples", "transform", "apply"):
        fn = getattr(model, method, None)
        if fn is None or not callable(fn):
            continue
        try:
            value = fn(X)
        except NotImplementedError:
            continue
        except (AttributeError,) as error:
            if "has no attribute" in str(error) and method in str(error):
                continue
            raise
        except ValueError as error:
            if "is defined for" in str(error) or "needs a classification loss" in str(error):
                continue
            raise
        out[method] = _np().asarray(value)
    return out


def check_rows(answers, rows):
    for method, value in answers.items():
        if value.ndim == 0 or value.shape[0] != rows:
            return "%s returned shape %s for %d rows" % (method, value.shape, rows)
    return None


def same(a, b):
    np = _np()
    for method in a:
        if method not in b:
            return "%s answered on one form only" % method
        x, y = a[method], b[method]
        if x.shape != y.shape:
            return "%s shape %s vs %s" % (method, x.shape, y.shape)
        if x.dtype.kind in "fc" and not np.allclose(x, y, equal_nan=True, **TOL):
            return "%s differs (max |d| %.3g)" % (method, float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))))
        if x.dtype.kind not in "fc" and not np.array_equal(x, y):
            return "%s differs" % method
    return None


# ------------------------------------------------------------------ cases

def fit(model, kind, X, y=None, **kw):
    if kind is None:
        return model.fit(X, **kw) or model
    if type(model).__name__ == "OrderedRMSE":
        kw.setdefault("permutation", _np().arange(len(X), dtype=_np().int64))
    return model.fit(X, y, **kw) or model


def cases_for(name, loss):
    """[(case id, function(make) -> (status, detail))] for one estimator (and GBDT loss)."""
    np = _np()
    ranking = loss in ("PairLogit", "YetiRank", "lambdarank", "rank_xendcg", "QueryRMSE", "QuerySoftMax")

    def fit_kw(X):
        return {"group_id": (np.arange(len(X)) // 5).astype(np.int64)} if ranking else {}

    def reference(make, X):
        model, kind = make()
        y = target(kind, X)
        fit(model, kind, X, y, **fit_kw(X))
        return model, kind, query(model, X)

    def plain(n, d, must_refuse=False):
        def run(make):
            X = data(max(n, 0), d) if n > 0 else np.zeros((0, d), np.float32)
            model, kind = make()
            y = target(kind, X) if n > 0 else np.zeros((0,), np.float32)
            fit(model, kind, X, y, **fit_kw(X))
            if must_refuse:
                return "FAIL", "fit answered on %s" % (X.shape,)
            got = query(model, X)
            return ("FAIL", check_rows(got, n)) if check_rows(got, n) else ("PASS", "")
        return run

    def form(transform, n=40, d=4):
        def run(make):
            X = data(n, d)
            _, _, ref = reference(make, X)
            model, kind = make()
            Xt = transform(X)
            fit(model, kind, Xt, target(kind, X), **fit_kw(X))
            got = query(model, transform(X))
            bad = check_rows(got, n) or same(got, ref)
            return ("FAIL", bad) if bad else ("PASS", "")
        return run

    def strided(X):
        wide = np.zeros((X.shape[0], 2 * X.shape[1]), X.dtype)
        wide[:, ::2] = X
        return wide[:, ::2]

    def one_row_predict(make):
        X = data(40, 4)
        model, _, ref = reference(make, X)
        got = query(model, X[:1])
        bad = check_rows(got, 1) or same(got, {k: v[:1] for k, v in ref.items()})
        return ("FAIL", bad) if bad else ("PASS", "")

    def bad_query(Xq_fn):
        def run(make):
            X = data(40, 4)
            model, _, _ = reference(make, X)
            answers = query(model, Xq_fn(X))
            return ("FAIL", "answered %s" % sorted(answers)) if answers else ("PASS", "no method answered")
        return run

    def target_case(y_fn, must_refuse=False):
        def run(make):
            X = data(40, 4)
            model, kind = make()
            if kind is None:
                return "SKIP", "unsupervised"
            fit(model, kind, X, y_fn(target(kind, X)), **fit_kw(X))
            if must_refuse:
                return "FAIL", "fit answered"
            got = query(model, X)
            return ("FAIL", check_rows(got, 40)) if check_rows(got, 40) else ("PASS", "")
        return run

    def weights(w_fn):
        def run(make):
            X = data(40, 4)
            model, kind = make()
            if "sample_weight" not in inspect.signature(model.fit).parameters:
                return "SKIP", "fit takes no sample_weight"
            fit(model, kind, X, target(kind, X), sample_weight=w_fn(40), **fit_kw(X))
            got = query(model, X)
            return ("FAIL", check_rows(got, 40)) if check_rows(got, 40) else ("PASS", "")
        return run

    def nan_x(make):
        X = data(40, 4)
        X[3, 1] = np.nan
        model, kind = make()
        fit(model, kind, X, target(kind, np.nan_to_num(X)), **fit_kw(X))
        got = query(model, X)
        return ("FAIL", check_rows(got, 40)) if check_rows(got, 40) else ("PASS", "")

    def one_one(v):
        w = np.zeros(v)
        w[0] = 1.0
        return w

    cases = [
        ("base_40x4", plain(40, 4)),
        ("one_col_C", plain(40, 1)),
        ("one_col_F", form(np.asfortranarray, 40, 1)),
        ("F_order", form(np.asfortranarray)),
        ("strided_view", form(strided)),
        ("list_input", form(lambda X: X.tolist())),
        ("float64_X", form(lambda X: X.astype(np.float64))),
        ("one_row", plain(1, 4)),
        ("one_row_one_col", plain(1, 1)),
        ("two_rows", plain(2, 3)),
        ("zero_rows", plain(0, 3, must_refuse=True)),
        ("predict_one_row", one_row_predict),
        ("predict_1d_X", bad_query(lambda X: X[:, 0])),
        ("predict_wrong_width", bad_query(lambda X: X[:5, :3])),
        ("nan_X", nan_x),
        ("int_X", lambda make: _int_x(make, fit_kw)),
        ("y_column_n1", target_case(lambda y: y.reshape(-1, 1) if y.ndim == 1 else y)),
        ("y_one_value", target_case(lambda y: np.zeros_like(y))),
        ("weight_none", weights(lambda n: None)),
        ("weight_all_zero", weights(lambda n: np.zeros(n))),
        ("weight_one_nonzero", weights(one_one)),
    ]
    return cases


def _int_x(make, fit_kw):
    np = _np()
    X = np.round(data(40, 4) * 3).astype(np.int64)
    model, kind = make()
    fit(model, kind, X, target(kind, X.astype(np.float32)), **fit_kw(X))
    got = query(model, X)
    bad = check_rows(got, 40)
    return ("FAIL", bad) if bad else ("PASS", "")


def special_cases(name):
    """Cases with their own recipe: the explainers and GradientBoosting's input options."""
    np = _np()
    import mojolearn as ml
    out = []
    if name == "TreeExplainer":
        for shape in ((40, 4), (40, 1), (1, 4)):
            def run(make, shape=shape):
                X = data(*shape) if shape[0] > 1 else data(40, shape[1])
                model = ml.GradientBoosting(**_kw(ml.GradientBoosting, make.device, loss="RMSE"))
                model.fit(X, labels(X, "reg"))
                Q = X[:1] if shape[0] == 1 else X
                values = np.asarray(ml.TreeExplainer(model, **_kw(ml.TreeExplainer, make.device)).shap_values(Q))
                return ("PASS", "") if values.shape[0] == len(Q) else ("FAIL", "shape %s" % (values.shape,))
            out.append(("gbdt_%dx%d" % shape, run))
    if name in ("KernelExplainer", "PermutationExplainer"):
        for shape in ((10, 3), (10, 1)):
            def run(make, shape=shape):
                X = data(*shape)
                model = ml.RandomForestRegressor(**_kw(ml.RandomForestRegressor, make.device))
                model.fit(X, labels(X, "reg"))
                cls = getattr(ml, name)
                values = np.asarray(cls(model, X[:4], **_kw(cls, make.device)).shap_values(X[:2]))
                return ("PASS", "") if values.shape[0] == 2 else ("FAIL", "shape %s" % (values.shape,))
            out.append(("rf_%dx%d" % shape, run))
    return out


def gbdt_option_cases():
    np = _np()

    def cat(option, columns):
        def run(make):
            X = data(40, 4)
            X[:, 0] = np.arange(40) % 3
            for order in ("C", "F"):
                model, kind = make(extra={option: columns})
                Xo = np.asfortranarray(X) if order == "F" else X
                fit(model, kind, Xo, target(kind, X))
                bad = check_rows(query(model, Xo), 40) or check_rows(query(model, X[:1]), 1)
                if bad:
                    return "FAIL", order + ": " + bad
            return "PASS", ""
        return run

    def eval_set(n_eval, d=4):
        def run(make):
            X = data(40, d)
            model, kind = make()
            Xe = data(n_eval, d, seed=1)
            fit(model, kind, X, target(kind, X), eval_set=(Xe, target(kind, Xe)))
            bad = check_rows(query(model, X), 40)
            return ("FAIL", bad) if bad else ("PASS", "")
        return run

    return [("cat_features", cat("cat_features", [0])), ("one_hot_features", cat("one_hot_features", [0])),
            ("eval_set", eval_set(10)), ("eval_set_one_row", eval_set(1)), ("eval_set_one_col", eval_set(10, 1))]


# ------------------------------------------------------------------ units

def units(devices, only):
    import mojolearn as ml
    names = census_names()
    if only:
        names = [n for n in names if n in only]
    out = []
    for device in devices:
        for name in names:
            if name == "GradientBoosting":
                from mojolearn.ensemble import LOSSES
                for loss in LOSSES:
                    out.append({"name": name, "loss": loss, "device": device})
            else:
                out.append({"name": name, "loss": None, "device": device})
    _ = ml
    return out


def unit_cases(unit):
    name, loss = unit["name"], unit["loss"]
    special = special_cases(name)
    if special:
        return special
    cases = cases_for(name, loss)
    if name == "GradientBoosting" and loss == "RMSE":
        cases += gbdt_option_cases()
    return cases


class Maker:
    def __init__(self, unit):
        self.unit = unit
        self.device = unit["device"]

    def __call__(self, extra=None):
        return build(self.unit["name"], self.device, self.unit["loss"], extra)


def classify(error):
    text = "%s: %s" % (type(error).__name__, error)
    if WRONG_ENTRY.search(text):
        return "FAIL", text
    if isinstance(error, REFUSAL_TYPES):
        return "REFUSED", text
    if isinstance(error, RuntimeError) and "mojolearn" in str(error).lower():
        return "REFUSED", text
    return "FAIL", text + " | " + traceback.format_exc(limit=3).replace("\n", " / ")


def run_unit(unit, start):
    """Child: run the unit's cases from `start`, one JSON line each, flushed before the next case begins."""
    import warnings
    warnings.simplefilter("ignore")
    make = Maker(unit)
    for index, (case, fn) in enumerate(unit_cases(unit)):
        if index < start:
            continue
        print(json.dumps({"index": index, "case": case, "begin": True}), flush=True)
        try:
            status, detail = fn(make)
        except Exception as error:  # every failure is classified, none is hidden
            status, detail = classify(error)
        print(json.dumps({"index": index, "case": case, "status": status, "detail": (detail or "")[:400]}), flush=True)


def label(unit):
    return "%s%s[%s]" % (unit["name"], "(" + unit["loss"] + ")" if unit["loss"] else "", unit["device"])


def drive(unit):
    """Parent: run one unit in a child process; a crash fails the case in progress and resumes after it."""
    lines, start = [], 0
    while True:
        try:
            proc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--unit", json.dumps(unit),
                                   "--start", str(start)], capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            lines.append({"index": start, "case": "unit", "status": "FAIL", "detail": "unit timed out after 600 s"})
            return lines
        current = None
        for raw in proc.stdout.splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if row.get("begin"):
                current = row
            else:
                lines.append(row)
                current = None
        if proc.returncode == 0 and current is None:
            return lines
        if current is None:
            lines.append({"index": start, "case": "unit", "status": "FAIL",
                          "detail": "exit %d before any case: %s" % (proc.returncode, proc.stderr[-300:])})
            return lines
        lines.append({"index": current["index"], "case": current["case"], "status": "FAIL",
                      "detail": "process died (exit %d): %s" % (proc.returncode, proc.stderr[-300:].replace("\n", " / "))})
        start = current["index"] + 1


def default_devices():
    import mojolearn as ml
    try:
        return ["cpu", "default"] if str(ml.vendor()) != "cpu" else ["cpu"]
    except Exception:
        return ["cpu"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--devices", default=None, help="comma list of cpu and default (default: cpu, plus default "
                                                         "when the installation has a GPU)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--only", default="")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--unit", default=None)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if args.unit:
        run_unit(json.loads(args.unit), args.start)
        return 0
    devices = args.devices.split(",") if args.devices else default_devices()
    work = units(devices, set(filter(None, args.only.split(","))))
    if args.list:
        for unit in work:
            print(label(unit))
        return 0
    counts = {"PASS": 0, "REFUSED": 0, "SKIP": 0, "FAIL": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for unit, rows in zip(work, pool.map(drive, work)):
            for row in sorted(rows, key=lambda r: r["index"]):
                status = row["status"]
                counts[status] = counts.get(status, 0) + 1
                tail = (" " + row["detail"]) if row.get("detail") and status != "PASS" else ""
                print("%-8s %s %s%s" % (status, label(unit), row["case"], tail), flush=True)
    print("EDGE-SHAPES share=%s pass=%d refused=%d skip=%d fail=%d units=%d jobs=%d" % (
        SHARE, counts["PASS"], counts["REFUSED"], counts["SKIP"], counts["FAIL"], len(work), args.jobs))
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
