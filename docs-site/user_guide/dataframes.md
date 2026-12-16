# pandas, Polars and Arrow tables

Tables are part of Mojolearn's interface: every estimator takes one as input, and transformers can return
one with `set_output`.

## Tables as input

Mojolearn estimators take a table wherever they take an array: a pandas `DataFrame` or `Series`, a Polars
`DataFrame` or `Series`, and a pyarrow `Table`, `RecordBatch`, `ChunkedArray` or numeric `Array`. Pass it to
`fit`, `predict`, `transform` or `score` as you would pass a NumPy array, for `X`, `y` and `sample_weight`.
Nothing extra is installed: Mojolearn reads the table you already have.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

```python
import polars as pl
import mojolearn as ml

X = pl.DataFrame({"area": [50.0, 72.0, 95.0, 120.0], "rooms": [2, 3, 4, 5]})
y = pl.Series("price", [210.0, 290.0, 360.0, 455.0])

model = ml.Ridge().fit(X, y)
model.predict(X)
```

### How a table is read

- A table is read in its column order. Its columns are copied once into one matrix of the common type of
  its columns, the same type an array of those columns would have: integer and floating columns together
  give floating point, boolean columns count as integers. The table itself is never changed.
- Boolean, integer and floating columns are read. A categorical (dictionary-encoded) column whose
  categories are numbers is read as the numbers it encodes. A categorical column of text, a text column or
  a date column is refused with the column's name; encode it as numbers first.
- A missing value in a floating column is read as NaN, as pandas reads it: an estimator that refuses NaN
  refuses it with the same message, and one that accepts NaN (such as the imputers) treats it as missing.
  A missing value in an integer or boolean column is refused.
- A table split into several chunks or record batches, or a slice of a table, is read as the rows it holds.
- A Polars `LazyFrame` is a query that has not run: pass the `DataFrame` that `collect()` returns.
- A pandas column of an Arrow type (`float64[pyarrow]`, `int64[pyarrow]`, `bool[pyarrow]`) is read as its
  values.

## Tables as output: `set_output`

Estimators return arrays. A transformer that names its output columns (`get_feature_names_out`) also has
`set_output`, with scikit-learn's meaning: after `set_output(transform=...)`, its `transform` and
`fit_transform` return a table.

```python
import pandas as pd
import mojolearn as ml

X = pd.DataFrame({"a": [1.0, None, 3.0, 4.0], "b": [2.0, 2.5, None, 4.5]}, index=[10, 11, 12, 13])

imputer = ml.KNNImputer(n_neighbors=2).set_output(transform="pandas")
imputer.fit_transform(X)        # a pandas DataFrame with the columns of get_feature_names_out(), index 10 to 13
```

| `transform=` | `transform` and `fit_transform` return |
| --- | --- |
| `"pandas"` | a `pandas.DataFrame`; the rows keep the index of a pandas input |
| `"polars"` | a `polars.DataFrame` |
| `"arrow"` | a `pyarrow.Table` |
| `"default"` | arrays again |
| `None` | (the setting is left as it is) |

- The columns are named by `get_feature_names_out()`, and the values are the array output's, bit for bit.
- The library is imported when you call `set_output`; if it is not installed, `set_output` raises
  `ImportError` naming it. Importing `mojolearn` never imports pandas, Polars or pyarrow.
- scikit-learn's `Pipeline` and `ColumnTransformer` pass their own `set_output` setting on to Mojolearn
  transformers.
- The setting belongs to the estimator: it is kept by `pickle` and `copy.deepcopy`. `set_params` rebuilds the
  estimator from its parameters, and `sklearn.base.clone` builds a new one from them; call `set_output` on the
  result to get tables from it.
- Every transformer of `X` has `get_feature_names_out` and `set_output`: the scalers, encoders, imputers,
  discretizers, feature selectors, decompositions, embeddings, kernel approximations, clusterers with
  `transform` and the voting and stacking ensembles. The target transformers (`LabelEncoder`,
  `LabelBinarizer`, `MultiLabelBinarizer`) transform `y` and have neither, as in scikit-learn.
- A result that is not a two-dimensional array stays as it is: a sparse matrix (for sparse input to a
  transformer that keeps it sparse) and the one-dimensional output of `IsotonicRegression.transform`.

## Output column names: `get_feature_names_out`

`get_feature_names_out(input_features=None)` returns the names of the output columns, the same names
scikit-learn gives for the same class:

| Transformers | Names |
| --- | --- |
| scalers, `Normalizer`, `Binarizer`, `QuantileTransformer`, `PowerTransformer`, `OrdinalEncoder` | the input names |
| `PCA`, `TruncatedSVD`, `NMF`, `KMeans`, `Isomap`, `Nystroem`, `UMAP` and the other projections and embeddings | the class name in lower case and the column number: `pca0`, `pca1`, ... |
| `VarianceThreshold`, `SelectKBest`, `RFE`, `HighlyVariableGenes` | the selected input names |
| `OneHotEncoder` | `<feature>_<category>`, such as `x0_1.0`; `<feature>_infrequent_sklearn` for grouped infrequent categories |
| `PolynomialFeatures` | the products: `1`, `x0`, `x0^2`, `x0 x1`, ... |
| `SplineTransformer` | `<feature>_sp_<j>` |
| `KBinsDiscretizer` | the input names with `encode="ordinal"`, else `<feature>_<bin>`, such as `x0_0.0` |
| `SimpleImputer`, `IterativeImputer`, `KNNImputer` | the kept input names, then `missingindicator_<feature>` for each indicator column |
| `TargetEncoder` | the input names, or `<feature>_<class>` for a multiclass target |
| `VotingClassifier`, `VotingRegressor`, `StackingClassifier`, `StackingRegressor` | `<class name>_<estimator name>`, numbered when an estimator gives several columns |
| `RandomTreesEmbedding` | `randomtreesembedding_<tree>_<leaf>` |

The input names are the fitted `feature_names_in_` when the estimator has it, otherwise `x0`, `x1`, ....
Passing `input_features` uses those names instead; it must have one name per input column, and must equal
`feature_names_in_` when the estimator has it (`ValueError` otherwise). Calling it before `fit` raises
`NotFittedError`.

```python
import numpy as np
import mojolearn as ml

X = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]], dtype=np.float32)
ml.OneHotEncoder(drop="first").fit(X).get_feature_names_out(["color", "size"])
# array(['color_1.0', 'color_2.0', 'size_1.0'], dtype=object)
```
