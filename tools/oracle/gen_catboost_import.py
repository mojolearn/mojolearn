#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export small CatBoost models and their native CatBoost margins and leaf indexes.

Run with a Python environment containing catboost and numpy:
    python -I tools/oracle/gen_catboost_import.py
"""
import json
from pathlib import Path
import sys
import tempfile

import catboost
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_fixture import Fixture


ROOT = Path(__file__).resolve().parents[2] / "src/checks/oracle_fixtures/catboost_import"
REGEN = "python -I tools/oracle/gen_catboost_import.py"
COMMON = dict(thread_count=1, random_seed=7, random_strength=0, bootstrap_type="No",
              allow_writing_files=False, verbose=False, learning_rate=0.5)


def build(name, estimator, train_x, labels, cats, probes):
    pool = catboost.Pool(train_x, label=labels, cat_features=cats)
    estimator.fit(pool)
    estimator.set_scale_and_bias(1.75, -0.375)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        estimator.save_model(str(path), format="json", pool=pool)
        model = json.loads(path.read_text())
    # GUIDs and training timestamps vary per invocation. Keep all scoring metadata.
    for key in ("model_guid", "train_finish_time"):
        model["model_info"].pop(key, None)
    if name == "number":
        borders = model["features_info"]["float_features"][0]["borders"]
        border = np.float32(next(value for value in borders if abs(value) < 100))
        probes.extend([[np.nextafter(border, np.float32(-np.inf))],
                       [border], [np.nextafter(border, np.float32(np.inf))]])
    splits = [split for tree in model["oblivious_trees"] for split in tree["splits"] or []]
    if name == "onehot" and not any(split["split_type"] == "OneHotFeature" for split in splits):
        raise ValueError("one-hot fixture has no one-hot split")
    if name == "combination":
        ctrs = model["features_info"]["ctrs"]
        if not any(len(ctr["elements"]) > 1 for ctr in ctrs) or not model.get("ctr_data"):
            raise ValueError("combination fixture has no saved combination CTR")
    saved = ROOT / (name + ".json")
    saved.write_text(json.dumps(model, separators=(",", ":"), ensure_ascii=False) + "\n")
    # Read the very bytes used by the Mojo check back into CatBoost.
    reference = catboost.CatBoost()
    reference.load_model(str(saved), format="json")
    probe_pool = catboost.Pool(probes, cat_features=cats)
    margins = reference.predict(probe_pool, prediction_type="RawFormulaVal", thread_count=1)
    leaves = reference.calc_leaf_indexes(probe_pool, thread_count=1)
    fixture = Fixture("catboost_import", "ImportedTreeModel." + name,
                      "CatBoost " + catboost.__version__ + " on CPU, reloaded JSON export",
                      "predict(prediction_type='RawFormulaVal'), calc_leaf_indexes", REGEN)
    case = fixture.case(name).op("PREDICT").items(len(probes))
    case.word("columns", len(probes[0])).word("trees", len(model["oblivious_trees"]))
    case.word("categories", len(cats))
    case.input([[0.0 if col in cats else val for col, val in enumerate(row)] for row in probes], len(probes[0]))
    case.output(margins, 1, 2e-6, 2e-7).output(leaves, leaves.shape[1], 0, 0)
    case.why("The raw score is returned as float32; discrete leaf IDs must match exactly.")
    (ROOT / (name + ".oracle")).write_text(fixture.text())
    if cats:
        lines = ["\t".join([str(col)] + [str(row[col]) for row in probes]) for col in cats]
        (ROOT / (name + ".categories")).write_text("\n".join(lines) + "\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    x = [[np.nan], [-3], [-1], [0], [1], [2], [4], [5]] * 8
    build("number", catboost.CatBoostRegressor(iterations=2, depth=2, nan_mode="Max", **COMMON),
          x, [8, -2, -1, 0, 1, 2, 3, 4] * 8, [], [[np.nan], [-2], [4]])
    x = [["rouge"], ["blå"], ["緑"]] * 20
    build("onehot", catboost.CatBoostClassifier(iterations=3, depth=2, one_hot_max_size=4, **COMMON),
          x, [1, 0, 0] * 20, [0], [["rouge"], ["blå"], ["緑"], ["new"]])
    pairs = [(a, b) for a in range(5) for b in range(7)]
    x = [[f"a{a}", f"b{b}"] for a, b in pairs] * 16
    y = [int(a % 2 == b % 2) + 0.2 * a + 0.05 * b for a, b in pairs] * 16
    estimator = catboost.CatBoostRegressor(iterations=12, depth=4, one_hot_max_size=1,
                                          max_ctr_complexity=2, simple_ctr=["Borders"],
                                          combinations_ctr=["Borders"], **COMMON)
    build("combination", estimator, x, y, [0, 1],
          [["a0", "b0"], ["a1", "b0"], ["a1", "b1"], ["unseen", "b1"],
           ["a1", "unseen"], ["unseen", "unseen"]])


if __name__ == "__main__":
    main()
