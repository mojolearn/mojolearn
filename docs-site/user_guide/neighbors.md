# Neighbors and vector search

Neighbor methods answer "which stored rows are closest to this one?". Exact search compares a query with
every stored row. Approximate indexes answer large searches much faster by looking at a part of the data.

| Use | Estimators |
|---|---|
| Exact nearest neighbors | `NearestNeighbors`, `RadiusNeighbors` |
| Classification and regression by neighbors | `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor`, `NearestCentroid` |
| Approximate vector search | `IVFIndex`, `IVFPQIndex`, `IVFSQIndex`, `IVFRaBitQIndex`, `CagraIndex` |
| The neighbor graph of every row | `knn_graph` |
| The neighbor graph as a step of a pipeline | `KNeighborsTransformer`, `RadiusNeighborsTransformer` |
| Outlier scores from neighbors | `LocalOutlierFactor` |
| Labels spread over a neighbor graph | `LabelPropagation`, `LabelSpreading` |

## Exact neighbors

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.random((10_000, 8), dtype=np.float32)

nn = mojolearn.NearestNeighbors(n_neighbors=5).fit(X)
distances, indices = nn.kneighbors(X[:10])
```

Neighbors come back nearest first; ties in distance go to the lower index.

## Classification by neighbors

```python
y = (X[:, 0] > 0.5).astype(np.int32)
clf = mojolearn.KNeighborsClassifier(n_neighbors=5).fit(X, y)
labels = clf.predict(X[:10])
```

`RadiusNeighborsClassifier` and `RadiusNeighborsRegressor` use every training row within `radius` of the
query instead of a fixed number, as scikit-learn's:

```python
radius_clf = mojolearn.RadiusNeighborsClassifier(radius=0.5).fit(X, y)
labels = radius_clf.predict(X[:10])
```

## Approximate search

`IVFIndex` splits the stored rows into `n_lists` groups and searches the `n_probes` groups closest to
each query. `CagraIndex` searches a graph of neighbors. Raising `n_probes` or `itopk_size` finds more of
the true neighbors at the cost of time.

```python
index = mojolearn.IVFIndex(n_lists=16, n_probes=4, n_neighbors=5).fit(X)
distances, indices = index.search(X[:10])

graph = mojolearn.CagraIndex(n_neighbors=5).fit(X)
distances, indices = graph.search(X[:10])
```

`IVFIndex.extend` adds rows to a fitted index without refitting it.

## The neighbor graph of every row

`knn_graph` returns each row's nearest other rows, for every row of `X` at once: the graph that UMAP,
t-SNE, clustering and community detection start from. `method="exact"` compares every pair of rows.
`method="ivf"` groups the rows into `n_lists` lists with k-means and compares each row only with the rows
of its own list and of the `n_probes - 1` nearest lists, which is much faster on large data; this is the
approximate graph single-cell pipelines such as Scanpy use. More probes find more of the true neighbors;
`n_probes == n_lists` gives the exact graph.

```python
distances, indices = mojolearn.knn_graph(X, n_neighbors=15, method="ivf")
```

By default `n_lists` is `n_samples // 384` (at most 16,384) and `n_probes` is 16; inputs under 12,288 rows
use the exact graph. In `identical` mode both methods return the same bits on every device.

`KNeighborsTransformer` and `RadiusNeighborsTransformer` give the graph of any rows against the fitted ones, in
compressed rows, with the exact search of `NearestNeighbors`:

```python
graph = mojolearn.KNeighborsTransformer(mode="distance", n_neighbors=5).fit(X).transform(X[:10])
graph.indptr, graph.indices, graph.data
```

With `mode="distance"` each row holds `n_neighbors + 1` entries: a fitted row is its own first neighbor.

## Saving an index

`NearestNeighbors`, `RadiusNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor` and every index
save to a file and load back:

```python
index.save("ivf.npz")
loaded = mojolearn.IVFIndex.load("ivf.npz")
```

## Devices and numeric modes

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `identical` is the
default. On Apple GPUs you can choose `fast` instead, which is tuned for speed and does not promise
identical bits: call `mojolearn.set_numeric_mode()` with `"fast"`. See [Numeric modes](numeric_modes.md).

## See also

- [Choosing an estimator](choosing_an_estimator.md)
- API reference: [Neighbors and vector search](../api/neighbors.rst)
