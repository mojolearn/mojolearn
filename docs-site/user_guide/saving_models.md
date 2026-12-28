# Saving and loading models

A fitted Mojolearn model can be written to a file, loaded back on any supported device, and used to
predict on a machine with no GPU. Under `identical`, the loaded model predicts the same bits as the
model that was saved.

## Save and load an estimator

Estimators that support saving have a `save(path)` method and a `load(path)` class method. Files are
NumPy `.npz` archives.

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((100_000, 20), dtype=np.float32)
y = (X[:, 0] + X[:, 1] > 1.0).astype(np.float32)

model = mojolearn.GradientBoosting(iterations=200, depth=6, loss_function="Logloss").fit(X, y)
model.save("gbdt.npz")

loaded = mojolearn.GradientBoosting.load("gbdt.npz")
print(loaded.predict_proba(X[:5]))
```

A loaded model predicts or transforms; it does not refit. Loading a file written by a different
estimator class raises instead of reinterpreting it.

Estimators with `save` and `load` in {{release}}:

| Family | Estimators |
|---|---|
| Trees and boosting | `GradientBoosting`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `ExtraTreeClassifier`, `ExtraTreeRegressor`, `IsolationForest` |
| Linear and kernel | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `KernelRidge`, `Nystroem`, `RBFSampler`, `SVC`, `SVR`, `NuSVC`, `NuSVR` |
| Neighbors and search | `NearestNeighbors`, `KDTree`, `BallTree`, `NeighborhoodComponentsAnalysis`, `KNeighborsTransformer`, `RadiusNeighborsTransformer`, `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighbors`, `IVFIndex`, `IVFPQIndex`, `IVFSQIndex`, `IVFRaBitQIndex`, `CagraIndex` |
| Clustering and density | `KMeans`, `DBSCAN`, `HDBSCAN`, `AgglomerativeClustering`, `SpectralClustering`, `SpectralCoclustering`, `SpectralBiclustering`, `GaussianMixture`, `KernelDensity` |
| Decomposition and preprocessing | `PCA`, `TruncatedSVD`, `UMAP`, `StandardScaler`, `MinMaxScaler` |
| Gaussian processes | `GaussianProcessRegressor`, `GaussianProcessClassifier` |
| Time series | `ARIMA`, `ExponentialSmoothing` |
| Other | `Embedding`, `Cholesky`, `BernoulliRBM`, `DummyClassifier`, `DummyRegressor` |

## What a saved file contains

- The arrays prediction reads, at their exact dtypes. Floats are never written as decimal text.
  Gradient boosting stores its model text with every float's hex bit pattern beside the decimal, and
  the loader reads the bits.
- For gradient boosting and `parallel_groves` forest files, the numeric mode the model was trained
  under, so a later process default does not change how it predicts.
- Only what prediction needs. For example, a loaded `GradientBoosting` does not carry the training
  configuration or loss curves (`loss_curve_` is `None`).

For forests and k-means, the file's bytes are a pure function of the model, so the same model saved
on two machines gives the same file hash.

## Load on the CPU or a GPU

`load_model` opens any supported saved file as the class that saved it. `device=` chooses where the loaded
model runs; the class and the answers are the same on both:

```python
import mojolearn

model = mojolearn.load_model("gbdt.npz", device="cpu")   # a GradientBoosting, predicting on the CPU
print(model.predict_proba(X[:5]))

forest = mojolearn.load_model("forest.npz", device="gpu")
labels = forest.predict(X)
```

A model can also be made from its parts, with the same `device=`:

| Constructor | Makes |
|---|---|
| `GradientBoosting.from_text(loss_function=..., text=..., n_features_in=..., approx_dim=..., device=...)` | A fitted `GradientBoosting` from a saved model's text (its `model_`) |
| `RandomForestClassifier.from_arrays(offsets=..., colid=..., quesval=..., left_child=..., leaves=..., ..., device=...)` | A fitted forest from its model arrays; also `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor` |

Forests and `GradientBoosting` have `n_trees` and `model_sha256`, a SHA-256 over the model's arrays or
text that you can record to name the model a prediction came from. A format `load_model` does not serve
is refused with the format tag the file carries. Under `identical`, a model loaded on the CPU returns the
same bits and dtypes as the same model on a GPU.

## Forest inference engines

Random forests and Extra Trees have two prediction algorithms, chosen with `inference_engine`:

| `inference_engine` | Behavior |
|---|---|
| `auto` (default) | `parallel_groves` with fast kernels, `sequential` with identical kernels |
| `sequential` | Each row adds trees in increasing tree order, then divides by the tree count |
| `parallel_groves` | 32 fixed tree groups in parallel, combined by a fixed 16/8/4/2/1 reduction |

Under `identical`, each engine gives the same bits across vendors, but the two add in different orders, so they do not give each
other's bits. Probabilities can differ slightly, and near ties a class label can differ. You can switch
the engine on a fitted forest:

```python
clf = mojolearn.RandomForestClassifier(inference_engine="parallel_groves").fit(X, y)
p_groves = clf.predict_proba(X[:5])
clf.inference_engine = "sequential"
p_seq = clf.predict_proba(X[:5])
```

A saved forest keeps its engine, on the CPU and on a GPU.

## Language-model checkpoints

The byte-level language model saves and resumes through its own checkpoint methods:
`LanguageModelTrainer.save(path)` and `LanguageModelTrainer.load(path)` for
training, and `LanguageModelTrainer.for_inference_from_checkpoint(path)` for a model that only runs. See
[Language models](language_models.md).

## See also

- [Devices and the CPU](devices.md): when the CPU path is used.
- [Verify on your hardware](verify.md): the verifier also checks bundled saved models.
