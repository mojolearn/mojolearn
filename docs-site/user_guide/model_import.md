# Import trained models

Models trained in other libraries can be served by Mojolearn, with the same predictions on every
device.

| Model | How |
|---|---|
| XGBoost (gbtree and dart) or LightGBM tree ensembles | `ImportedTreeModel` |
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

`mojolearn.TreeExplainer(model)` explains an imported model with SHAP values.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs: an imported model's
predictions are the same on every device. See [Numeric modes](numeric_modes.md).
