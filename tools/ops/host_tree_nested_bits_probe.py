#!/usr/bin/env python3
"""RUN OWED probe (wave 5 audit A3): do a saved model's two CPU predict routes give the same bits?

A saved HostGBDT / HostForest predicts on two different kernel sets, a split that predates the member refactor:

* PUBLIC (`HostGBDT.predict`, `HostForest.predict`): the member with `route.fourth` set by the class's own plan
  (providers/python/member_gbdt_boundary_door.mojo `gbdt_host_public_plan`,
  providers/python/member_forest_boundary_door.mojo `forest_host_public_plan`) -> gbdt/gbdt_member.mojo
  `_apply_host_ctr` (FH_GBDT_EXPAND_CTR + FH_GBDT_PREDICT on the forest host image) and
  core/forest_member_run.mojo `_host_vote` (fh_vote, or the grove engine).
* NESTED (the same saved model used as another estimator's member, through the model-selection member-only plan,
  bindings/model_selection_native_door.mojo `_member_only_response`): the member WITHOUT `route.fourth`
  (`_host_admit` / `forest_member_host_admit`) -> gbdt/gbdt_member.mojo `_apply_text` (the gbdt image's XG predict)
  and core/forest_member_run.mojo `_vote` (the RF / ET image's xf_predict, strict or resident snapshot).

The nested route is reached here through SplitConformalRegressor(prefit=True), whose `predict` asks the wrapped
estimator natively (bindings/conformal_estimator_door.mojo, `family_msel_estimator_call`).

Usage (an installed CPU wheel; no GPU, a few seconds):
    python3 tools/ops/host_tree_nested_bits_probe.py --out ~/mojolearn-evidence/host-tree-nested-probe.json
Prints one line per case (SAME / DIFF with the first differing row / ERROR) and exits 1 on any DIFF or ERROR.
The cases are independent and run serially: a handful of tiny models, seconds in all (serial by size, not by
nature; nothing here is worth a worker pool).
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np


def _data(seed, rows=200, cols=4, categorical=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, cols)).astype(np.float32)
    if categorical:
        X[:, 0] = rng.integers(0, 12, size=rows).astype(np.float32)
    y = (X[:, 1] * 2.0 + np.sin(X[:, 2]) + 0.1 * rng.normal(size=rows)).astype(np.float32)
    return X, y


def _nested_predict(host, X_cal, y_cal, X):
    from mojolearn.conformal import SplitConformalRegressor
    scr = SplitConformalRegressor(host, confidence_level=0.8, prefit=True)
    scr.conformalize(X_cal, y_cal)
    return np.asarray(scr.predict(X), dtype=np.float32)


def _compare(name, public, nested):
    a = np.ascontiguousarray(np.asarray(public, dtype=np.float32)).reshape(len(public), -1)
    b = np.ascontiguousarray(np.asarray(nested, dtype=np.float32)).reshape(len(nested), -1)
    if a.shape != b.shape:
        return {"case": name, "verdict": "DIFF", "detail": f"shapes {a.shape} vs {b.shape}"}
    same = a.view(np.uint32) == b.view(np.uint32)
    if same.all():
        return {"case": name, "verdict": "SAME", "rows": int(a.shape[0])}
    row = int(np.argwhere(~same.all(axis=1))[0][0])
    return {"case": name, "verdict": "DIFF", "rows": int(a.shape[0]), "differing_rows": int((~same.all(axis=1)).sum()),
            "first_row": row, "public": a[row].tolist(), "nested": b[row].tolist()}


def _gbdt_cases(tmp):
    import mojolearn
    out = []
    for name, categorical in (("gbdt_rmse_plain", False), ("gbdt_rmse_cat", True)):
        X, y = _data(1, categorical=categorical)
        kwargs = dict(loss="RMSE", n_estimators=20, max_depth=3, device="cpu")
        if categorical:
            kwargs["cat_features"] = [0]
        model = mojolearn.GradientBoosting(**kwargs).fit(X[:150], y[:150])
        path = os.path.join(tmp, name + ".cbm")
        model.save(path)
        host = mojolearn.HostGBDT.from_file(path)
        ctr = any(k in model.model_ for k in ("ctr_columns", "ctr_table", "tensor_ctr_registry"))
        result = _compare(name, host.predict(X[150:]), _nested_predict(host, X[100:150], y[100:150], X[150:]))
        result["ctr_records"] = ctr
        out.append(result)
    return out


def _forest_cases(tmp):
    import mojolearn
    out = []
    for name, cls, engine in (("rf_regressor_sequential", "RandomForestRegressor", "sequential"),
                              ("rf_regressor_groves", "RandomForestRegressor", "parallel_groves"),
                              ("et_regressor_sequential", "ExtraTreesRegressor", "sequential"),
                              ("et_regressor_groves", "ExtraTreesRegressor", "parallel_groves")):
        X, y = _data(2)
        model = getattr(mojolearn, cls)(n_estimators=8, random_state=0, inference_engine=engine,
                                        device="cpu").fit(X[:150], y[:150])
        path = os.path.join(tmp, name + ".mlf")
        model.save(path)
        host = mojolearn.HostForest.from_file(path)
        out.append(_compare(name, host.predict(X[150:]), _nested_predict(host, X[100:150], y[100:150], X[150:])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="JSON file for the per-case verdicts")
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for cases in (_gbdt_cases, _forest_cases):
            try:
                results.extend(cases(tmp))
            except Exception as error:  # a case family that cannot run is reported, never hidden
                results.append({"case": cases.__name__, "verdict": "ERROR", "detail": f"{type(error).__name__}: {error}"})
    with open(os.path.expanduser(args.out), "w") as handle:
        json.dump(results, handle, indent=1)
    for r in results:
        print(f"{r['case']}: {r['verdict']}" + (f" ({r.get('detail') or r.get('first_row')})" if r["verdict"] != "SAME" else ""))
    return 0 if all(r["verdict"] == "SAME" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
