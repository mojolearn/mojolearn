# DataFrames: pandas, Polars and pyarrow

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

## How a table is read

- A table is read in its column order. Its columns are copied once into one matrix of the common type of
  its columns, the same type an array of those columns would have: integer and floating columns together
  give floating point, boolean columns count as integers. The table itself is never changed.
- Boolean, integer and floating columns are read. A categorical (dictionary) column, a text column or a
  date column is refused with the column's name; encode it as numbers first.
- A missing value in a floating column is read as NaN, as pandas reads it: an estimator that refuses NaN
  refuses it with the same message, and one that accepts NaN (such as the imputers) treats it as missing.
  A missing value in an integer or boolean column is refused.
- A table split into several chunks or record batches, or a slice of a table, is read as the rows it holds.
- A Polars `LazyFrame` is a query that has not run: pass the `DataFrame` that `collect()` returns.
- A pandas column of an Arrow type (`float64[pyarrow]`, `int64[pyarrow]`, `bool[pyarrow]`) is read as its
  values.

## Results as tables

Estimators return arrays. To get the result back as the same kind of table as the input, with column names,
use `mojolearn.adapters.dataframe`:

```python
from mojolearn.adapters import dataframe

scaled = dataframe.fit_transform(ml.StandardScaler(), X)        # a Polars DataFrame: area, rooms
reduced = dataframe.fit_transform(ml.PCA(n_components=1), X)     # a Polars DataFrame: pca0
prices = dataframe.predict(model, X, name="price")               # a Polars Series named price
```

| Function | Returns |
| --- | --- |
| `transform(estimator, X, columns=None)` | `estimator.transform(X)` as a table |
| `fit_transform(estimator, X, y=None, columns=None, **fit_params)` | `estimator.fit_transform(X, y)` as a table |
| `predict(estimator, X, name=None, columns=None)` | a pandas or Polars `Series`, or a pyarrow `Array` |
| `predict_proba(estimator, X)` | a table with one column per class |
| `as_frame(values, like, columns=None, name=None, estimator=None)` | any result, as the kind of `like` |

A pandas result keeps the input's index. Output columns are named, in order of preference, by the `columns`
you pass, by the estimator's `get_feature_names_out()`, by the input's own names for an estimator that maps
each input column to one output column (the scalers, `Normalizer`, `Binarizer`, `PowerTransformer`,
`QuantileTransformer`, `OrdinalEncoder` and the imputers) when the widths agree, and otherwise as
`<estimator>0`, `<estimator>1`, and so on.

Importing `mojolearn` never imports this module, pandas, Polars or pyarrow.
