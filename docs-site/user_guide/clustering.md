# Clustering

Clustering groups rows that are close to each other without using labels. Pick the method by the shape of
the groups you expect.

| Use | Estimators |
|---|---|
| Round groups of similar size, with a known count | `KMeans`, `MiniBatchKMeans`, `BisectingKMeans` |
| Groups of any shape, with noise points left out | `DBSCAN`, `HDBSCAN`, `OPTICS` |
| Soft assignments and a density model | `GaussianMixture`, `BayesianGaussianMixture` |
| A tree of merges | `AgglomerativeClustering` |
| Many rows arriving in batches, summarised as they come | `Birch` |
| Groups of columns instead of rows | `FeatureAgglomeration` |
| Groups found from a similarity graph | `SpectralClustering`, `AffinityPropagation`, `MeanShift` |
| Communities in a graph you already have | `Leiden`, `Louvain` |
| Rows and columns clustered together | `SpectralCoclustering`, `SpectralBiclustering` |

## K-means

```python
import numpy as np
import mojolearn

X = np.random.default_rng(0).random((10_000, 8), dtype=np.float32)

km = mojolearn.KMeans(n_clusters=4, n_init=3).fit(X)
labels = km.predict(X)
print(km.cluster_centers_.shape, km.inertia_)
```

`KMeans` follows cuVS's defaults, so `n_init` is 1 unless you set it. Set the same `n_init` when you
compare with scikit-learn.

`km.score(X)` is the opposite of the inertia of `X` on the fitted centers, as in scikit-learn. On the
training rows it equals `-km.inertia_`, and it is the score a search with `scoring=None` ranks by.

## Density-based clustering

`DBSCAN` and `HDBSCAN` find groups of any shape and label points in no group `-1`.

```python
db = mojolearn.DBSCAN(eps=0.5, min_samples=5).fit(X)
hdb = mojolearn.HDBSCAN(min_cluster_size=10).fit(X)
print(set(db.labels_), hdb.n_clusters_)
```

## Gaussian mixtures

A mixture gives each row a probability for each component and can draw new samples.

```python
gmm = mojolearn.GaussianMixture(n_components=3).fit(X)
proba = gmm.predict_proba(X[:5])
print(gmm.bic(X))
```

## A tree of merges

`AgglomerativeClustering` merges the two closest clusters until the count you ask for is left.
`mojolearn.cluster.hierarchy` has SciPy's functions for the whole tree: `linkage` builds the linkage matrix `Z`
from observations or from a condensed distance matrix, and `fcluster`, `cophenet`, `leaves_list` and `inconsistent`
read it. Both run the same merge loop, and every merge breaks a tie the same way on the CPU and every GPU: the
closest pair, the lowest row then the lowest column.

```python
from mojolearn.cluster import hierarchy

Z = hierarchy.linkage(X[:500], method="ward")
labels = hierarchy.fcluster(Z, t=4, criterion="maxclust")
order = hierarchy.leaves_list(Z)

agg = mojolearn.AgglomerativeClustering(n_clusters=4, compute_distances=True).fit(X[:500])
print(agg.linkage_matrix_.shape)  # (499, 4), ready for a dendrogram
```

The methods are `single`, `complete`, `average`, `weighted`, `centroid`, `median` and `ward`. The distances are
float32, so a merge height can differ from SciPy's float64 one in its last digits.

`FeatureAgglomeration` builds the same tree over the columns of `X`. `transform` then gives one column per group,
the mean, median, max or min of the group's columns, and `inverse_transform` gives every column its group's value
back. `pooling_func` is the name of the statistic (`"mean"`, `"median"`, `"max"`, `"min"`); scikit-learn takes a
function there.

```python
groups = mojolearn.FeatureAgglomeration(n_clusters=3, pooling_func="median").fit(X)
print(groups.labels_)                # the group of each column
reduced = groups.transform(X)        # (n_rows, 3)
restored = groups.inverse_transform(reduced)
```

When the columns are the pixels of an image, `grid_to_graph` gives the matrix that lets only neighbouring pixels
merge, so each group is one region of the image:

```python
from mojolearn.feature_extraction.image import grid_to_graph

images = X.reshape(-1, 8, 8)          # one 8 x 8 image a row
regions = mojolearn.FeatureAgglomeration(n_clusters=5, connectivity=grid_to_graph(8, 8))
regions.fit(images.reshape(-1, 64))
print(regions.labels_.reshape(8, 8))  # the region of each pixel
```

## Birch

`Birch` reads the rows once and keeps a tree of small subclusters: a row joins its closest subcluster while the
subcluster's radius stays within `threshold`, else it starts a new one. The subclusters are then grouped into
`n_clusters` clusters by `AgglomerativeClustering`. `partial_fit` adds rows to the tree of an earlier fit.

```python
brc = mojolearn.Birch(threshold=0.3, n_clusters=4)
for batch in np.array_split(X, 10):
    brc.partial_fit(batch)
labels = brc.predict(X)
print(brc.subcluster_centers_.shape)
```

`n_clusters=None` leaves each subcluster a cluster, and a clusterer given there (`AgglomerativeClustering` with its own
linkage, `KMeans`, `DBSCAN`) groups them with its `fit_predict`. The tree is built on the CPU, one row after another, because where a row goes depends on every
row before it; the grouping, the labels, `predict` and `transform` run on the chosen device. The tree's sums are
float64 and `subcluster_centers_` is float32.

## Communities in a graph

`Leiden` and `Louvain` take a symmetric weighted adjacency matrix (dense, scipy.sparse, or an
`(indptr, indices, n)` tuple) and return a community for every node. `Leiden` is the method single-cell
pipelines use (Scanpy's `tl.leiden`): it refines each community before merging, so every community it
returns is connected.

```python
import numpy as np
import mojolearn

M = np.random.default_rng(0).random((2_000, 2_000)) < 0.005
A = (M | M.T).astype(np.float32)

leiden = mojolearn.Leiden(resolution=1.0).fit(A)
print(leiden.n_communities_, leiden.quality_)

cpm = mojolearn.Leiden(resolution=0.05, objective_function="CPM").fit_predict(A)
```

`resolution` sets the community size: larger values give more, smaller communities. With
`objective_function="CPM"` it is the edge density a community must exceed. `n_iterations=-1` (the
default) repeats the algorithm until the partition stops improving, and `random_state` fixes the order
in which nodes move. The moves run in parallel in a fixed order, so the partition is reproducible but
can differ from leidenalg's.

## Single-cell workflows

The steps of the Scanpy and Seurat tutorials after normalization and PCA are graph steps, and each has a
Mojolearn counterpart. They all start from the k nearest neighbors of every cell, computed on the PCA
coordinates (`pcs` below, one row per cell).

```python
import numpy as np
import mojolearn

pcs = np.random.default_rng(0).normal(size=(5_000, 30)).astype(np.float32)
knn = mojolearn.NearestNeighbors(n_neighbors=20).fit(pcs).kneighbors(pcs, return_distance=False)
```

**Seurat** (`FindNeighbors`, then `FindClusters`): `shared_neighbors_graph` joins two cells when their
neighbor lists overlap, weighted by the Jaccard index of the two lists, and drops weights below
`prune_snn` (Seurat's `prune.SNN`, 1/15 by default). Each cell counts among its own neighbors, as
`kneighbors` on the training data returns it, so the result matches Seurat's `snn` graph. Cluster it with
`Louvain`, Seurat's default algorithm, or with `Leiden`:

```python
snn = mojolearn.shared_neighbors_graph(knn, prune_snn=1 / 15)   # CSR: snn.indptr, snn.indices, snn.data
clusters = mojolearn.Louvain(resolution=0.8).fit_predict(snn)
```

**Scanpy** (`pp.neighbors`, `tl.leiden`, `tl.diffmap`, `tl.paga`, `tl.umap`): cluster the neighbor graph
with `Leiden`, then summarize it. `DiffusionMap` returns Scanpy's `X_diffmap` (`embedding_`) and
`diffmap_evals` (`eigenvalues_`) from a symmetric weighted graph; the first component is the stationary
one, as in Scanpy. `PAGA` compares the edges between every two clusters with the number expected if
edges were random (Scanpy's `paga` model `'v1.2'`) and keeps the spanning tree of the strongest links:

```python
graph = snn   # or any symmetric connectivity matrix, such as UMAP's fuzzy graph
groups = mojolearn.Leiden(resolution=1.0).fit_predict(graph)

dm = mojolearn.manifold.DiffusionMap(n_comps=15).fit(graph)
print(dm.eigenvalues_[:5])

paga = mojolearn.PAGA().fit(graph, groups)
print(paga.connectivities_.shape, paga.connectivities_tree_.shape)
```

`paga.connectivities_` and `paga.connectivities_tree_` are sparse like Scanpy's, in the same CSR form as
`snn`. Scanpy counts PAGA's edges on the directed neighbor lists; pass those (each row's neighbors as an
`(indptr, indices, n)` tuple) to count them the same way.

The clusters are usually drawn on a UMAP map. Scanpy's `tl.umap` uses `min_dist=0.5`, while the `UMAP`
default is 0.1, so pass it to get the same spacing:

```python
embedding = mojolearn.UMAP(n_neighbors=15, min_dist=0.5).fit_transform(pcs)
```

**Spatial data** (Squidpy's `gr.spatial_neighbors`): `spatial_neighbors` builds the graph of the spots or
cells from their coordinates, either the Delaunay graph, the `n_neighs` nearest neighbors (6 by default) or
every point within a `radius`, and returns the connectivities and the distances in the same CSR form. A
pair `radius=(low, high)` keeps the edges whose length is between the two, `percentile` drops the longest
edges, and `transform="spectral"` normalizes the connectivities. The graph goes straight into `Leiden` or
`Louvain` for spatial domains:

```python
xy = np.random.default_rng(0).random((5_000, 2), dtype=np.float32) * 1000
conn, dist = mojolearn.spatial_neighbors(xy, delaunay=True)
domains = mojolearn.Leiden(resolution=0.5).fit_predict(conn)
```

On a square grid, four spots lie on one circle in every cell; the Delaunay graph then joins each spot to
its four grid neighbors and never across a cell, so the graph does not depend on the order of the spots.

Every step runs on the GPU and gives the same result on every device in `identical` mode. Partitions,
diffusion components and PAGA trees can differ from Scanpy's and Seurat's in tie-breaks and in the last
digits: the clustering moves nodes in a fixed parallel order, and the eigenvectors come from a seeded
solver in single precision.

## Saving a model

`KMeans`, `DBSCAN`, `HDBSCAN`, `AgglomerativeClustering` (fitted with `linkage='single'` and
`prediction_data=True`), `SpectralClustering` and `GaussianMixture` save to a file and load back:

```python
km.save("kmeans.npz")
loaded = mojolearn.KMeans.load("kmeans.npz")
```

## Devices and numeric modes

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. `identical` is the
default. On Apple GPUs you can choose `fast` instead, which is tuned for speed and does not promise
identical bits: call `mojolearn.set_numeric_mode()` with `"fast"`. See [Numeric modes](numeric_modes.md).

## See also

- [Choosing an estimator](choosing_an_estimator.md)
- [Decomposition and embeddings](decomposition.md), to reduce dimensions before clustering
- API reference: [Clustering and mixture models](../api/clustering.rst)
