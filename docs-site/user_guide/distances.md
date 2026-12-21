# Pairwise distances

`mojolearn.spatial.distance` has SciPy's `cdist`, `pdist` and `squareform`, and `mojolearn.metrics` has
scikit-learn's `pairwise_distances` family, with the references' names, metrics and arguments, so code
written for them needs a new import and little else. Both compute every distance with the same code as the
neighbors searches, the clustering and the manifold estimators, on the CPU and on every GPU, with the same bits
on each.

| Use | Names |
|---|---|
| Distances between two sets of rows | `spatial.distance.cdist`, `metrics.pairwise_distances` |
| Distances within one set | `spatial.distance.pdist` (condensed), `metrics.pairwise_distances(X)` (square) |
| Condensed and square forms | `spatial.distance.squareform` |
| One metric by name | `metrics.euclidean_distances`, `metrics.nan_euclidean_distances`, `metrics.pairwise.manhattan_distances`, `metrics.pairwise.cosine_distances`, `metrics.pairwise.haversine_distances` |
| Nearest rows | `metrics.pairwise_distances_argmin`, `metrics.pairwise_distances_argmin_min` |
| Row blocks of a large matrix | `metrics.pairwise_distances_chunked` |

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

## Results

Inputs are read as float32 and the distances are float32 (SciPy and scikit-learn answer in float64), and
every distance adds its features in one fixed order with each operation rounded once. That is why the same
call gives the same bits on Apple, NVIDIA and AMD GPUs and on the CPU, and why the last bits can differ from
SciPy's or scikit-learn's own: scikit-learn's `euclidean_distances`, for one, uses the expanded form
`||x||^2 - 2 x.y + ||y||^2`, where these functions subtract first. Where the references disagree, each
function keeps its reference's answer: a row of zeros has cosine distance NaN in `cdist` and 1 in
`cosine_distances`.
