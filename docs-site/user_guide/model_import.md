# Import trained models

Models trained in other libraries can be served by Mojolearn, with the same predictions on every
device.

| Model | How |
|---|---|
| CatBoost JSON, XGBoost JSON (gbtree, dart and gblinear), and LightGBM text ensembles | `ImportedTreeModel` |
| Neural networks exported to ONNX | `mojolearn.import_model` ([Build your own model](autograd.md#import-a-model)) |
| PyTorch and MAX models | [Framework adapters](framework_adapters.md) |

[What Mojolearn imports](import_formats.md) lists the ONNX operations, Hugging Face architectures, weight
formats and tokenizers the importers accept.

## XGBoost and LightGBM models

`ImportedTreeModel` reads an XGBoost JSON model (`Booster.save_model("model.json")`) or a LightGBM text
model (`Booster.save_model("model.txt")` or `model_to_string()`) without importing either library, and
predicts it on the GPU of a GPU installation, or on the CPU.

```python
import numpy as np
import mojolearn

model = mojolearn.ImportedTreeModel(model_file="model.json")      # or model_str=..., format="lightgbm"
X = np.random.default_rng(0).random((1000, model.n_features_in_), dtype=np.float32)

pred = model.predict(X)                           # after the objective's transform, as the source library
margin = model.predict(X, output_margin=True)     # raw margins
leaves = model.predict(X, pred_leaf=True)         # the leaf of every tree
```

`predict` takes XGBoost's `Booster.predict` keywords (`output_margin`, `pred_leaf`, `iteration_range`,
`pred_contribs`, `pred_interactions`) and LightGBM's (`raw_score`, `start_iteration`, `num_iteration`,
`pred_contrib`) with their meanings. Missing values are NaN.

The splits follow the source library exactly on float32 inputs: XGBoost's `x < threshold` and
LightGBM's `x <= threshold`, with their default directions for missing values and their categorical
splits. Every threshold and leaf value is read from the model text with correct rounding. XGBoost
margins are the same float32 sum XGBoost's CPU predictor computes, tree by tree in model order.
LightGBM sums its leaves in double precision; the imported model carries each leaf to about 48 bits and
returns the float32 nearest to LightGBM's margin in all but near-tie cases. LightGBM linear trees are
supported.

`mojolearn.TreeExplainer(model)` explains supported imported XGBoost, LightGBM and CatBoost models with SHAP
values; `predict(X, pred_contribs=True)` returns the same values in the source library's layout, one column per
input feature followed by the expected value.

## CatBoost models

Export the trained ensemble as JSON. For models that use categorical features, pass the training
pool when exporting so CatBoost includes the information needed for inference.

```python
trained_model.save_model("ensemble.json", format="json", pool=train_pool)
```

In the serving application, load the file once. Mojolearn detects CatBoost and XGBoost from fields
inside the JSON document. You can also select `format="catboost"` explicitly.

```python
import mojolearn as ml

model = ml.ImportedTreeModel(model_file="ensemble.json")
scores = model.predict(rows)
raw_scores = model.predict(rows, output_margin=True)
leaf_ids = model.predict(rows, pred_leaf=True)
```

Pass the original numerical and categorical columns in the model's feature order. A mixed table
can carry category strings directly. Mojolearn evaluates one-hot splits and looks up the saved
category statistics, including combinations and the saved model's rule for previously unseen
values. Symmetric and nonsymmetric trees both return one leaf ID per tree. Binary classifiers
return the positive-class probability, and multiclass classifiers return one score per class.
`classes_` gives the class labels the model stores (integers, real numbers or text), in score order, or
`0 .. n - 1` when it stores none.

```python
contribs = model.predict(rows, pred_contribs=True)   # SHAP values, the expected value last
```

SHAP contributions take the same branch at every split as the prediction. A split on a one-hot
feature or on saved category statistics is credited to the categorical columns it reads, shared
equally among them, as CatBoost's `get_feature_importance(type="ShapValues")` does, so each row's
contributions add up to its raw score. Interaction values share a split among its columns the same way.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs: an imported model's
predictions are the same on every device. See [Numeric modes](numeric_modes.md).
