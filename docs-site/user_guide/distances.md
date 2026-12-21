# Pairwise distances and kernels

`mojolearn.spatial.distance` has SciPy's `cdist`, `pdist` and `squareform`, and `mojolearn.metrics` has
scikit-learn's `pairwise_distances` family, its pairwise kernels and its paired distances, with the references'
names, metrics and arguments, so code written for them needs a new import and little else. Every distance is
computed with the same code as the neighbors searches, the clustering and the manifold estimators, and every
kernel with the same code as the support vector machines, kernel ridge, Nystroem, kernel PCA and the Gaussian
processes, on the CPU and on every GPU, with the same bits on each.

| Use | Names |
|---|---|
| Distances between two sets of rows | `spatial.distance.cdist`, `metrics.pairwise_distances` |
| Distances within one set | `spatial.distance.pdist` (condensed), `metrics.pairwise_distances(X)` (square) |
| Condensed and square forms | `spatial.distance.squareform` |
| One metric by name | `metrics.euclidean_distances`, `metrics.nan_euclidean_distances`, `metrics.pairwise.manhattan_distances`, `metrics.pairwise.cosine_distances`, `metrics.pairwise.haversine_distances` |
| Nearest rows | `metrics.pairwise_distances_argmin`, `metrics.pairwise_distances_argmin_min` |
| Row blocks of a large matrix | `metrics.pairwise_distances_chunked` |
| Kernel matrices | `metrics.pairwise_kernels`, `metrics.pairwise.linear_kernel`, `polynomial_kernel`, `sigmoid_kernel`, `rbf_kernel`, `laplacian_kernel`, `cosine_similarity`, `chi2_kernel`, `additive_chi2_kernel` |
| Distances of matching rows | `metrics.pairwise.paired_distances`, `paired_euclidean_distances`, `paired_manhattan_distances`, `paired_cosine_distances` |

## SciPy's functions

```python
import numpy as np
from mojolearn.spatial import distance

XA = np.array([[0, 0], [0, 1]], dtype=np.float32)
XB = np.array([[1, 1]], dtype=np.float32)
print(distance.cdist(XA, XB))                      # [[1.4142135], [1.]]
print(distance.cdist(XA, XB, "minkowski", p=3))
y = distance.pdist(np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32))
print(y)                                           # [1.        1.4142135 1.       ]
print(distance.squareform(y))                      # the 3 x 3 symmetric matrix
```

The metrics are SciPy's: `braycurtis`, `canberra`, `chebyshev`, `cityblock`, `correlation`, `cosine`,
`dice`, `euclidean`, `hamming`, `jaccard`, `jensenshannon`, `mahalanobis`, `minkowski`,
`rogerstanimoto`, `russellrao`, `seuclidean`, `sokalsneath`, `sqeuclidean` and `yule`, with SciPy's
aliases in any case. `w` weights the features, `V` gives `seuclidean` its variances and `VI` gives
`mahalanobis` its inverse covariance; without them, both are computed from the rows given, as SciPy does.
`out=` takes a float64 array the distances are written into.

## scikit-learn's functions

```python
from mojolearn import metrics

X = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)
Y = np.array([[1, 0, 0], [1, 1, 0]], dtype=np.float32)
print(metrics.pairwise_distances(X, Y))            # [[1., 1.4142135], [1.4142135, 1.]]
print(metrics.pairwise.cosine_distances(X, Y))
idx, dist = metrics.pairwise_distances_argmin_min(X, Y)
```

`pairwise_distances(X)` with no `Y` is the symmetric matrix with a zero diagonal. `metric` takes
scikit-learn's names (`l1`, `l2`, `manhattan`, `nan_euclidean`, `haversine`, the SciPy metrics and
`precomputed`), and `ensure_all_finite` refuses NaN and infinity as scikit-learn does. A metric given as a
Python function is not taken, because it would run inside the computation: use one of the names.
`pairwise_distances_chunked` returns the rows of the distance matrix in blocks sized by `working_memory` (MiB),
all at once: a matrix larger than `working_memory` is refused, so pass a larger value or call
`pairwise_distances` on row slices of `X`. `pairwise_distances_argmin` and `pairwise_distances_argmin_min`
take the metric's numbers in `metric_kwargs` (`{"p": 3}`) and its arrays as keyword arguments
(`metric="seuclidean", V=v`).

## Kernels

```python
K = metrics.pairwise.rbf_kernel(X, Y)                       # [[0.7165313, 0.5134171], [0.5134171, 0.7165313]]
K = metrics.pairwise_kernels(X, Y, metric="poly", degree=2)
S = metrics.pairwise.cosine_similarity(X)                   # X with itself: symmetric
```

The kernels are scikit-learn's, with its defaults: `gamma=None` is `1 / n_features` (1 for `chi2_kernel`),
`degree=3` and `coef0=1`. `pairwise_kernels` takes the kernel by name (`linear`, `poly` or `polynomial`,
`sigmoid`, `rbf`, `laplacian`, `cosine`, `chi2`, `additive_chi2`, or `precomputed` for a kernel matrix you
already have) and passes `gamma`, `degree` and `coef0` to it; a keyword the kernel does not take is refused
unless `filter_params=True`. The polynomial degree is any real number of at least 1, as in scikit-learn: a
whole degree up to 32 is a repeated product, any other the power function (a negative base then gives NaN,
as NumPy's power does, unless the degree is whole). `chi2_kernel` and `additive_chi2_kernel` need
non-negative inputs. `rbf_kernel` subtracts before squaring, so the kernel of a row with itself is exactly 1.

## Paired distances

```python
print(metrics.pairwise.paired_distances(X, Y))              # [1., 1.]: X[i] against Y[i]
print(metrics.pairwise.paired_cosine_distances(X, Y))       # [0.5, 0.18350342]
```

`paired_distances` takes `euclidean` (or `l2`), `manhattan` (or `l1`, `cityblock`) and `cosine`; X and Y
have the same shape. The paired cosine distance is scikit-learn's `0.5 * ||x / ||x|| - y / ||y|| ||^2`,
so a row of zeros gives 0.5 against any other row (not the 1 of `cosine_distances`).

## Results

Inputs are read as float32 and the distances and kernels are float32 (SciPy and scikit-learn answer in float64), and
every distance adds its features in one fixed order with each operation rounded once. That is why the same
call gives the same bits on Apple, NVIDIA and AMD GPUs and on the CPU, and why the last bits can differ from
SciPy's or scikit-learn's own: scikit-learn's `euclidean_distances`, for one, uses the expanded form
`||x||^2 - 2 x.y + ||y||^2`, where these functions subtract first. Where the references disagree, each
function keeps its reference's answer: a row of zeros has cosine distance NaN in `cdist` and 1 in
`cosine_distances`.
