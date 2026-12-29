# Sparse input

Many single-cell, text and graph datasets are mostly zeros. Some estimators read a sparse matrix as it is, others
make one dense copy of it, and the rest refuse it with an error that names the estimator. The lists are below.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Forms

A sparse matrix is passed where the dense X goes, in one of three forms:

| Form | Stored arrays |
|---|---|
| CSR (compressed sparse row) | `data`, the column index of each value, `rows + 1` row offsets |
| CSC (compressed sparse column) | `data`, the row index of each value, `cols + 1` column offsets |
| COO (coordinate) | `data`, the column index and the row index of each value |

Values may be float32, float64, int32 or int64, and indices int32 or int64. A matrix without values is a pattern
matrix: every stored entry is 1, as in an unweighted graph. Indices may count from 0 or from 1. Each matrix is
checked once (indices in range, offsets increasing) and converted where the method needs another form; nothing is
copied when the form already fits.

## In each language

| Language | Sparse matrix |
|---|---|
| Python | any object with `format` (`"csr"`, `"csc"` or `"coo"`), `shape`, `nnz`, `data` and its index arrays, such as a SciPy sparse matrix |
| R | the Matrix package's `dgCMatrix`, `dgRMatrix` and `dgTMatrix` and their pattern forms, read in place |
| Julia | `SparseMatrixCSC` from SparseArrays (and its transpose, as CSR) |
| C++ | `mojolearn::SparseMatrix` over your own arrays |
| Rust | `SparseMatrix` (CSR, CSC or COO over your slices) |
| Go | `mojolearn.CSR` over its three slices |
| MATLAB and Octave | a MATLAB sparse matrix, passed in place |
| C | a `mojolearn_sparse` descriptor with `MOJOLEARN_LAYOUT_SPARSE` in the dtype word |

## What takes sparse data

- **Kept sparse:** `LogisticRegression`, `LinearSVC` and `LinearSVR`, whose fits and predictions read the stored
  entries alone; `PCA` and `TruncatedSVD`; `MultinomialNB` and `ComplementNB`; the single-cell steps
  `Log1p`, `Arcsinh`, `TotalCountNormalizer`, `ClippedStandardScaler`, `RegressOut`, `HighlyVariableGenes` and
  `Scrublet`; `SpectralClustering` and `DiffusionMap` on a precomputed affinity; `UMAP` on precomputed neighbor
  distances or a precomputed graph (`graph=`); PageRank, Louvain, Leiden, PAGA and PhenoGraph on a graph;
  `AgglomerativeClustering` with a sparse `connectivity`; and every function whose array argument is a sparse
  matrix.
- **Same-structure output:** `Log1p`, `Arcsinh`, `TotalCountNormalizer` and `ClippedStandardScaler` return a
  sparse matrix with the input's structure; `HighlyVariableGenes.transform` returns a CSR matrix of the kept
  genes.
- **In a composition:** a search (`GridSearchCV` and the others) over `LogisticRegression`, `LinearSVC` or `LinearSVR`,
  and `cross_val_score`, `cross_validate`, `cross_val_predict`, `validation_curve`, `learning_curve` and
  `permutation_test_score` of them, take a sparse X and draw its folds' rows sparse. A `Pipeline` takes one where its
  first step is one of the three or `TfidfTransformer`, and hands the three a sparse block from `CountVectorizer`,
  `TfidfVectorizer`, `HashingVectorizer`, `TfidfTransformer`, `OneHotEncoder(sparse_output=True)`,
  `SplineTransformer(sparse_output=True)` and `MissingIndicator(sparse=True)`.
- **Made dense once:** the other linear models (`LinearRegression`, `Ridge`, `RidgeClassifier`, `Lasso`, `ElasticNet` and their multi-task and cross-validated forms, the `SGD`
  estimators, `Perceptron`, the passive-aggressive models, `PoissonRegressor`, `GammaRegressor`,
  `TweedieRegressor`, `HuberRegressor`, `QuantileRegressor`, `RANSACRegressor`); `SVC`, `SVR`,
  `OneClassSVM`, `KernelRidge`, `KernelPCA`, `KernelDensity`, `NMF` and the nearest-neighbor estimators; the clusterers
  `KMeans`, `MiniBatchKMeans`, `BisectingKMeans`, `AffinityPropagation`, `DBSCAN`, `HDBSCAN` and `OPTICS`; and the functions `lasso_path`, `enet_path`, `ridge_regression` and `svm.l1_min_c`. The answer is that of the same matrix
  given dense. The dense copy takes 4 bytes for each of rows x columns, and a matrix of more than 2^31 - 1 places is
  refused.
- **A sparse matrix of distances:** `DBSCAN`, `HDBSCAN` and `OPTICS` with `metric="precomputed"` read it as a graph of
  neighbors, as scikit-learn does: two rows whose distance is not stored have none, and a stored 0 is a distance of 0.
  `OPTICS` and `HDBSCAN` refuse a row with fewer than `min_samples` neighbors, and `HDBSCAN` a graph in several pieces.
- **Made dense once, in `predict` and `score` only:** `Lars`, `LassoLars` and their cross-validated and `IC` forms,
  `BayesianRidge`, `ARDRegression`, `TheilSenRegressor`, `OrthogonalMatchingPursuit` and
  `OrthogonalMatchingPursuitCV`, whose `fit` takes a dense X, as in scikit-learn.

The error for an estimator that takes no sparse data says so and names the estimator, so a dense copy is always
your own choice.

## Text

A `Pipeline` whose first step is `CountVectorizer`, `TfidfVectorizer` or `HashingVectorizer` is fitted on a list of
texts, and the classifier after it reads the stored counts alone:

```python
from mojolearn import LogisticRegression
from mojolearn.feature_extraction.text import TfidfVectorizer
from mojolearn.pipeline import Pipeline

model = Pipeline([("words", TfidfVectorizer()), ("clf", LogisticRegression())])
model.fit(["good film", "bad film", "good plot", "bad plot"], [1, 0, 1, 0])
model.predict(["a good plot"])
```

A search over such a `Pipeline` takes the same list. From another language the texts are a table of one text column.

## Example

In Julia, with SparseArrays loaded, a `SparseMatrixCSC` goes to the core as it is:

```julia
using Mojolearn, SparseArrays
X = sprand(Float32, 2_000, 500, 0.05)        # cells x genes, mostly zeros
model = PCA(n_components = 20)
fit!(model, X)                               # the matrix is passed as it is
model.explained_variance_ratio_
```
