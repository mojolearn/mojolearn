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
    bias = [-0.375, 0.5, 1.25] if name == "multiclass" else -0.375
    estimator.set_scale_and_bias(1.75, bias)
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
    splits = [split for tree in model.get("oblivious_trees", []) for split in tree["splits"] or []]
    if name == "asymmetric" and "trees" not in model:
        raise ValueError("expected a nonsymmetric CatBoost export")
    if name == "onehot" and not any(split["split_type"] == "OneHotFeature" for split in splits):
        raise ValueError("one-hot fixture has no one-hot split")
    if name == "combination":
        ctrs = model["features_info"]["ctrs"]
        if not any(len(ctr["elements"]) > 1 for ctr in ctrs) or not model.get("ctr_data"):
            raise ValueError("combination fixture has no saved combination CTR")
    exported_case(name, model, cats, probes)


def exported_case(name, model, cats, probes):
    saved = ROOT / (name + ".json")
    saved.write_text(json.dumps(model, separators=(",", ":"), ensure_ascii=False) + "\n")
    # Read the very bytes used by the Mojo check back into CatBoost.
    reference = catboost.CatBoost()
    reference.load_model(str(saved), format="json")
    probe_pool = catboost.Pool(probes, cat_features=cats)
    margins = reference.predict(probe_pool, prediction_type="RawFormulaVal", thread_count=1)
    leaves = reference.calc_leaf_indexes(probe_pool, thread_count=1)
    groups = margins.shape[1] if margins.ndim == 2 else 1
    if name == "mixed_projection":
        np.testing.assert_array_equal(leaves[:, 0], [1, 0, 0, 0])
    elif name.startswith("ctr_"):
        np.testing.assert_array_equal(leaves[:, 0], [1, 0, 0])
    fixture = Fixture("catboost_import", "ImportedTreeModel." + name,
                      "CatBoost " + catboost.__version__ + " on CPU, scoring the saved JSON model",
                      "predict(prediction_type='RawFormulaVal'), calc_leaf_indexes", REGEN)
    case = fixture.case(name).op("PREDICT").items(len(probes))
    case.word("columns", len(probes[0])).word("trees", leaves.shape[1]).word("groups", groups)
    case.word("categories", len(cats))
    case.input([[0.0 if col in cats else val for col, val in enumerate(row)] for row in probes], len(probes[0]))
    case.output(margins, groups, 2e-6, 2e-7).output(leaves, leaves.shape[1], 0, 0)
    outputs = 2
    if name in {"onehot", "multiclass"}:
        proba = reference.predict(probe_pool, prediction_type="Probability", thread_count=1)
        # ImportedTreeModel exposes the positive-class probability for a binary objective.
        case.output(proba[:, 1] if groups == 1 else proba, groups, 2e-6, 2e-7)
        outputs += 1
    # CatBoost's own TreeSHAP (ShapValues, the leaf weights as covers, one-hot and CTR splits credited through its
    # combination classes): n x (d + 1), or n x k x (d + 1), the expected value last in each block, the layout of
    # ImportedTreeModel.predict(pred_contribs=True). Its index is recorded so the check finds it after the optional
    # probabilities.
    shap = np.asarray(reference.get_feature_importance(data=probe_pool, type="ShapValues", thread_count=1))
    case.word("shap_out", outputs)
    case.output(shap.reshape(len(probes), -1), shap.reshape(len(probes), -1).shape[1], 2e-5, 2e-6)
    case.why("The raw score is returned as float32; discrete leaf IDs must match exactly; the SHAP values are "
             "float32 TreeSHAP sums against CatBoost's double ones.")
    (ROOT / (name + ".oracle")).write_text(fixture.text())
    if cats:
        lines = ["\t".join([str(col)] + [str(row[col]) for row in probes]) for col in cats]
        (ROOT / (name + ".categories")).write_text("\n".join(lines) + "\n")


def projection_hash(values):
    mask = (1 << 64) - 1
    multiplier = 0x4906BA494954CB65
    bucket = 0
    for value in values:
        bucket = (multiplier * (bucket + multiplier * value)) & mask
    return str(bucket)


def ctr_model(ctr_type, elements, values, counts, denominator, split_index=0):
    identifier = json.dumps({"identifier": elements, "type": ctr_type}, separators=(",", ":"), sort_keys=True)
    target = 1 if ctr_type in {"Borders", "Buckets"} else 0
    return {
        "model_info": {"params": {"loss_function": {"type": "RMSE", "params": {}}}},
        "features_info": {
            "categorical_features": [{"feature_id": name, "feature_index": idx, "flat_feature_index": idx}
                                     for idx, name in enumerate(["a", "b"])],
            "ctrs": [{"identifier": identifier, "elements": elements, "ctr_type": ctr_type,
                      "prior_numerator": 0.25, "prior_denomerator": 2, "shift": 0.125, "scale": 2,
                      "target_border_idx": target, "borders": [1.0]}],
        },
        "ctr_data": {identifier: {"hash_map": [projection_hash(values), *counts], "hash_stride": 1 + len(counts),
                                  "counter_denominator": denominator}},
        "oblivious_trees": [{"leaf_values": [-1, 1], "leaf_weights": [1, 1],
                             "splits": [{"border": 1.0, "ctr_target_border_idx": target,
                                         "split_index": split_index, "split_type": "OnlineCtr"}]}],
        "scale_and_bias": [1, [0]],
    }


def ctr_type_cases():
    """Construct one tiny legal JSON model for each statistical table layout and ask CatBoost itself to score it."""
    elements = [{"cat_feature_index": 0, "combination_element": "cat_feature_value"},
                {"cat_feature_index": 1, "combination_element": "cat_feature_value"}]
    # Signed low 32 bits of CatBoost CityHash64("0"), checked by bench/cityhash_oracle.txt.
    zero_hash = -1438285038
    for ctr_type, counts, denominator in [
        ("Borders", [1, 2, 6], 0), ("Buckets", [1, 6, 2], 0),
        ("BinarizedTargetMeanValue", [6, 8], 0), ("FloatTargetMeanValue", [6, 8], 0),
        ("Counter", [6], 10), ("FeatureFreq", [6], 10),
    ]:
        # Known: the histogram, numerator/count, or counter/denominator scores exceed the split border;
        # unseen: the prior falls below it. Non-default prior denominator, shift and scale
        # exercise normalization before the predicate.
        model = ctr_model(ctr_type, elements, [zero_hash, zero_hash], counts, denominator)
        exported_case("ctr_" + ctr_type, model, [0, 1], [["0", "0"], ["0", "blå"], ["new", "0"]])

    # A projection may also contain binarized numeric and one-hot predicates. The
    # order in the CatBoost hash chain is raw categories, numeric predicates, one-hot predicates.
    elements = [elements[0], {"combination_element": "float_feature", "float_feature_index": 0, "border": 0.5},
                {"combination_element": "cat_feature_exact_value", "cat_feature_index": 1, "value": zero_hash}]
    model = ctr_model("Counter", elements, [zero_hash, 1, 1], [6], 10, split_index=2)
    info = model["features_info"]
    info["categorical_features"][1].update(flat_feature_index=2, values=[zero_hash], string_values=["0"])
    info["float_features"] = [{"feature_id": "num", "feature_index": 0, "flat_feature_index": 1,
                               "has_nans": False, "borders": [0.5], "nan_value_treatment": "AsFalse"}]
    exported_case("mixed_projection", model, [0, 2],
                  [["0", 1, "0"], ["0", 0.5, "0"], ["0", 1, "new"], ["new", 1, "0"]])


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    x = [[np.nan], [-3], [-1], [0], [1], [2], [4], [5]] * 8
    build("number", catboost.CatBoostRegressor(iterations=2, depth=2, nan_mode="Max", **COMMON),
          x, [8, -2, -1, 0, 1, 2, 3, 4] * 8, [], [[np.nan], [-2], [4]])
    build("asymmetric", catboost.CatBoostRegressor(iterations=2, depth=3, grow_policy="Depthwise",
                                                   min_data_in_leaf=1, **COMMON),
          x, [8, -2, -1, 0, 1, 2, 3, 4] * 8, [], [[np.nan], [-2], [0], [1.5], [4]])
    build("multiclass", catboost.CatBoostClassifier(iterations=2, depth=2, loss_function="MultiClass", **COMMON),
          x, [2, 0, 0, 1, 1, 1, 2, 2] * 8, [], [[np.nan], [-2], [0], [1.5], [4]])
    x = [[i, s] for s in ["rouge", "blå", "緑"] for i in [0, 1]] * 20
    build("onehot", catboost.CatBoostClassifier(iterations=3, depth=2, one_hot_max_size=4, **COMMON),
          x, [1, 1, 0, 1, 0, 1] * 20, [1], [[0, "rouge"], [0, "blå"], [1, "緑"], [0, "new"]])
    pairs = [(a, b) for a in range(5) for b in range(7)]
    x = [[f"a{a}", f"b{b}"] for a, b in pairs] * 16
    y = [int(a % 2 == b % 2) + 0.2 * a + 0.05 * b for a, b in pairs] * 16
    estimator = catboost.CatBoostRegressor(iterations=12, depth=4, one_hot_max_size=1,
                                          max_ctr_complexity=2, simple_ctr=["Borders"],
                                          combinations_ctr=["Borders"], **COMMON)
    build("combination", estimator, x, y, [0, 1],
          [["a0", "b0"], ["a1", "b0"], ["a1", "b1"], ["unseen", "b1"],
           ["a1", "unseen"], ["unseen", "unseen"]])
    ctr_type_cases()


if __name__ == "__main__":
    main()
