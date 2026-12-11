"""Regenerate the three upstream model files and raw-margin oracles together, outside a Mojolearn run."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def export(name):
    x = np.array([-4, -3, -2, -1, 1, 2, 3, 4, np.nan] * 4, dtype="f4")[:, None]
    y = np.where(x[:, 0] > 0, 3, -2)
    if name == "xgboost":
        import xgboost as lib
        model = lib.train(dict(max_depth=1, eta=1, nthread=1, seed=0), lib.DMatrix(x, label=y), 1)
        path = ROOT / "xgboost.json"
        model.save_model(path)
        model = lib.Booster(model_file=path)
        threshold = json.loads(model.get_dump(dump_format="json")[0])["split_condition"]
        predict = lambda a: model.predict(lib.DMatrix(a), output_margin=True)
    elif name == "lightgbm":
        import lightgbm as lib
        model = lib.train(dict(objective="regression", num_leaves=2, min_data_in_leaf=1,
                               min_data_in_bin=1, num_threads=1, verbosity=-1),
                          lib.Dataset(x, label=y), 1)
        path = ROOT / "lightgbm.txt"
        model.save_model(str(path))
        model = lib.Booster(model_file=str(path))
        threshold = model.dump_model()["tree_info"][0]["tree_structure"]["threshold"]
        predict = lambda a: model.predict(a, raw_score=True)
    else:
        import catboost as lib
        model = lib.CatBoostRegressor(iterations=1, depth=1, thread_count=1, random_seed=0,
                                      verbose=False, allow_writing_files=False)
        model.fit(x, y)
        path = ROOT / "catboost.json"
        model.save_model(str(path), format="json")
        model.load_model(str(path), format="json")
        threshold = json.loads(path.read_text())["oblivious_trees"][0]["splits"][0]["border"]
        predict = lambda a: model.predict(a, prediction_type="RawFormulaVal")
    split = np.float32(threshold)
    inputs = [-4., float(np.nextafter(split, np.float32(-np.inf))), float(split),
              float(np.nextafter(split, np.float32(np.inf))), 4., None]
    pred = predict(np.asarray(inputs, dtype="f4")[:, None])
    if np.unique(pred).size < 2:
        raise ValueError(f"{name}: fixture did not exercise both leaves")
    return name, dict(model=path.name, producer=lib.__version__, inputs=inputs,
                      threshold=threshold, raw_margin=pred.tolist())


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        cases = dict(pool.map(export, ("xgboost", "lightgbm", "catboost")))
    (ROOT / "cases.json").write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
