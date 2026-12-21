# Preprocessing

Preprocessing turns raw columns into the inputs a model expects: features on a common scale, categories
as numbers, missing values filled, and only the useful columns kept. Fit a transformer on the training
rows, then apply the same fitted transformer to new rows.

| Use | Estimators |
|---|---|
| Scaling | `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `Normalizer` |
| Reshaping distributions | `PowerTransformer`, `QuantileTransformer` |
| Categorical features | `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder` |
| Labels | `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer` |
| Missing values | `SimpleImputer`, `IterativeImputer`, `KNNImputer`, `MissingIndicator` |
| Binning and new features | `KBinsDiscretizer`, `Binarizer`, `PolynomialFeatures`, `SplineTransformer` |
| A function of every value | `FunctionTransformer` |
| Kernel matrices | `KernelCenterer` |
| Feature selection | `SelectKBest`, `VarianceThreshold`, `RFE` |
| Feature scores | `f_classif()`, `f_regression()`, `chi2()`, `mutual_info_classif()`, `r_regression()` |
| Count data | `TotalCountNormalizer`, `Log1pTransformer`, `ClippedStandardScaler`, `RegressOut` |

## Scaling

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((10_000, 8), dtype=np.float32)
X_train, X_test = X[:8_000], X[8_000:]

scaler = mojolearn.StandardScaler().fit(X_train)
Z_train = scaler.transform(X_train)
Z_test = scaler.transform(X_test)
```

`StandardScaler` and `MinMaxScaler` also take data in batches with `partial_fit`, and save to a file with
`save` and `load`.

## Categories and missing values

`OneHotEncoder` encodes numeric category codes as one-hot columns and returns a dense float32 array.
`SimpleImputer` fills missing values with a per-column statistic.

```python
codes = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]], dtype=np.float32)
onehot = mojolearn.OneHotEncoder(drop="first").fit_transform(codes)

gaps = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]], dtype=np.float32)
filled = mojolearn.SimpleImputer(strategy="median").fit_transform(gaps)
```

`MissingIndicator` marks where the values were missing, as a dense float32 array (scikit-learn's is bool): 1.0
for a missing entry and 0.0 elsewhere, for each
column that had a missing value in fit (`features="missing-only"`, the default) or for every column
(`features="all"`). A column with no missing value in fit that has one later is refused, unless
`error_on_new=False`. It is the indicator `SimpleImputer(add_indicator=True)` appends to its output.

```python
indicator = mojolearn.MissingIndicator().fit(gaps)
print(indicator.features_)        # [0 1]: both columns had a missing value
mask = indicator.transform(gaps)  # [[0, 1], [0, 0], [1, 0]]
```

## A function of every value

`FunctionTransformer` applies one of Mojolearn's element functions to every value, named by a string:

- the one-argument functions of `mojolearn.special`: `"log1p"`, `"expm1"`, `"expit"`, `"logit"`, `"log_expit"`,
  `"softplus"`, `"erf"`, `"erfc"`, `"ndtr"`, `"ndtri"`, `"log_ndtr"`, `"gammaln"`, `"digamma"` (or `"psi"`),
  `"entr"` and `"i0"`;
- the Session's one-argument element operations: `"relu"`, `"sigmoid"`, `"tanh"`, `"exp"`, `"log"`, `"sqrt"`,
  `"gelu"`, `"silu"`, `"leaky_relu"`, `"elu"`, `"hard_sigmoid"`, `"hard_swish"`, `"clip"`, `"abs"`, `"floor"`,
  `"ceil"`, `"round"`, `"sin"`, `"cos"`, `"sign"`, `"reciprocal"`, `"logical_not"` and `"pow_scalar"`;
- NumPy's `"square"`, `"absolute"` and `"rint"`.

`kw_args` passes the function's numeric parameters by name: `{"alpha": a}` for `"leaky_relu"` and `"elu"`,
`{"alpha": a, "beta": b}` for `"hard_sigmoid"`, `{"min": lo, "max": hi}` for `"clip"` and `{"exponent": p}` for
`"pow_scalar"`; `inv_kw_args` does the same for `inverse_func`. `inverse_func` names the function
`inverse_transform` applies; with both given, `fit` warns when one does not undo the other
(`check_inverse=False` turns the check off). `func=None` is the identity. The result is the result of the
function of that name on the same float32 array. X must be dense.

```python
counts = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
log_counts = mojolearn.FunctionTransformer(func="log1p", inverse_func="expm1")
Z = log_counts.fit_transform(counts)  # [[0, 0.6931], [1.0986, 1.3863]]
back = log_counts.inverse_transform(Z)
```

scikit-learn's `FunctionTransformer` takes a Python function; Mojolearn takes the function's name, and a
callable is refused with a message saying so.

## Kernel matrices

`KernelCenterer` centers a kernel matrix as if its rows had been centered in the kernel's feature space, the
centering `KernelPCA` applies to its kernel. Fit it on the n x n kernel of the training rows; `transform`
centers a kernel between new rows and the training rows (one column per training row).

```python
K = np.array([[9.0, 2.0, -2.0], [2.0, 14.0, -13.0], [-2.0, -13.0, 21.0]], dtype=np.float32)
centerer = mojolearn.KernelCenterer().fit(K)
print(centerer.transform(K))  # [[5, 0, -5], [0, 14, -14], [-5, -14, 19]]
```

## Feature selection

```python
X = rng.random((1_000, 20), dtype=np.float32)
y = (X[:, 3] > 0.5).astype(np.int64)
selector = mojolearn.SelectKBest(mojolearn.feature_selection.f_classif, k=5).fit(X, y)
X_small = selector.transform(X)
print(selector.get_support())
```

## Count data

Counts such as words per document, reads per sample (bulk RNA, microbiome) or clicks per user differ mostly in
their totals and are heavily skewed. Four transformers prepare them, and each takes a dense array or a sparse
matrix in CSR form; the first three return a sparse result for a sparse input.

- `TotalCountNormalizer` scales each row to a common total (`target_sum`, or the median row total when it is
  None). `columns=` takes the total over a subset of the columns, for example leaving out a few very frequent
  words or genes; every column is still divided by that total. `exclude_highly_expressed=True` finds that subset
  for you: it leaves out every column holding more than `max_fraction` of some row's total.
- `Log1pTransformer` applies `log(1 + x)`, in base `base` when given.
- `ArcsinhTransformer` applies `asinh(x / cofactor)`, the transform of cytometry intensities, and undoes it with
  `inverse_transform`; it accepts negative values ([single-cell preprocessing](single_cell_preprocessing.md#cytometry)).
- `ClippedStandardScaler` centers and scales each column by its sample standard deviation and clips the result at
  `max_value`; with `zero_center=False` it only scales, which keeps a sparse input sparse.
- `RegressOut` removes the part of every column explained by covariates you pass as `y`, such as each row's total.

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
counts = rng.poisson(rng.gamma(1.0, 2.0, 500), (2_000, 500)).astype(np.float32)

X = mojolearn.TotalCountNormalizer(target_sum=1e4, exclude_highly_expressed=True).fit_transform(counts)
X = mojolearn.Log1pTransformer().fit_transform(X)
X = mojolearn.ClippedStandardScaler(max_value=10).fit_transform(X)
```

To keep only the most variable columns of general data, use `VarianceThreshold` or `SelectKBest`; the
single-cell recipes are `HighlyVariableGenes` ([single-cell preprocessing](single_cell_preprocessing.md)).

## Devices and numeric modes

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `identical` is the
default. On Apple GPUs you can choose `fast` instead, which is tuned for speed and does not promise
identical bits: call `mojolearn.set_numeric_mode()` with `"fast"`. See [Numeric modes](numeric_modes.md).

## See also

- [Choosing an estimator](choosing_an_estimator.md)
- [Linear models](linear.md), which work best on scaled features
- API reference: [Preprocessing](../api/preprocessing.rst)
