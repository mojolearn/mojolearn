# Single-cell analysis

Mojolearn covers the steps of a single-cell workflow: doublet detection, the embedding, batch integration,
clustering, trajectories, marker genes, and the analysis of cytometry and spatial data. The functions follow
Scanpy, Scrublet, harmonypy, scvi-tools, PhenoGraph, FlowSOM, Squidpy and Seurat, so a tutorial written for
those tools maps onto them step by step. Normalization and gene selection are on
[Single-cell preprocessing](single_cell_preprocessing.md).

| Step | Mojolearn |
|---|---|
| Doublet detection | `Scrublet` |
| Embedding | `PCA`, `SCVI` |
| Batch integration | `Harmony`, `SCVI` |
| Neighbor graph | `knn_graph`, `shared_neighbors_graph` |
| Clustering | `Leiden`, `Louvain`, `PhenoGraph` |
| Trajectories | `PAGA`, `manifold.DiffusionMap`, `manifold.diffusion_pseudotime` |
| Marker genes per cluster | `rank_genes_groups` |
| Cytometry | `ArcsinhTransformer`, `FlowSOM`, `SelfOrganizingMap` |
| Spatial data | `spatial_neighbors`, `spatial_autocorr`, `ripley`, `nhood_enrichment`, `co_occurrence` |

## Batch integration with Harmony

`Harmony` removes batch effects from a cell embedding, usually the leading principal components. It clusters the
cells softly while favoring clusters that mix every batch, then corrects each cluster's batch offsets by a ridge
regression, and repeats until the objective stops falling. Build the neighbor graph, the clusters and the UMAP
from the corrected embedding.

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = np.log1p(rng.poisson(1.0, (3000, 2000))).astype(np.float32)
batch = rng.integers(0, 3, 3000)

pcs = mojolearn.PCA(n_components=50).fit_transform(X)
harmony = mojolearn.Harmony(random_state=0)
Z = harmony.fit_transform(pcs, batch)
print(Z.shape, harmony.n_iter_, harmony.converged_)
```

The parameters are harmonypy's: `theta` (the diversity penalty), `sigma` (the softness of the clusters), `lamb`
(the ridge penalty), `n_clusters` (by default `min(round(n_cells / 30), 100)`), `tau`, `block_size`,
`max_iter_harmony` and `max_iter_kmeans`. To correct several covariates at once, such as the sample and the
technology, pass one label array per covariate, with one `theta` and `lamb` each if you want them to differ:

```python
tech = rng.integers(0, 2, 3000)
Z = mojolearn.Harmony(theta=[2.0, 1.0]).fit_transform(pcs, [batch, tech])
```

The soft cluster assignments are in `R_` and the objective of each round in `objective_`.

## Doublets

`Scrublet` finds droplets that held two cells, as the Scrublet package does: it simulates doublets by adding
the counts of random pairs of cells, embeds the observed and simulated cells together, and scores each cell by
the share of simulated doublets among its neighbors. Run it on the raw counts.

```python
counts = rng.poisson(1.0, (3000, 2000)).astype(np.float32)
scrublet = mojolearn.Scrublet(n_prin_comps=30).fit(counts)
print(scrublet.threshold_, scrublet.detected_doublet_rate_)
keep = ~np.asarray(scrublet.predicted_doublets_)
```

## A latent space with scVI

`SCVI` is the variational autoencoder of scvi-tools' `scvi.model.SCVI`. It models the raw counts with a
zero-inflated negative binomial (or negative binomial, or Poisson) distribution and learns a latent space in
which the batch is removed when you pass it.

```python
model = mojolearn.SCVI(n_latent=10, max_epochs=50).fit(counts, batch=batch)
latent = model.get_latent_representation(counts, batch=batch)
expression = model.get_normalized_expression(counts, batch=batch)
```

Training runs on the GPU (or the CPU) and gives the same model on every supported GPU.

## Clustering

`Leiden` and `Louvain` cluster a neighbor graph; see
[Communities in a graph](clustering.md#communities-in-a-graph) and
[Single-cell workflows](clustering.md#single-cell-workflows) for the Scanpy and Seurat recipes.
`PhenoGraph` does the whole PhenoGraph recipe in one call: the k nearest neighbors, the Jaccard graph of
shared neighbors and Louvain clustering (`clustering_algo="leiden"` for Leiden).

```python
labels = mojolearn.PhenoGraph(k=30).fit_predict(Z)
```

## Trajectories

`PAGA` summarizes how strongly clusters connect in the neighbor graph, and `manifold.diffusion_pseudotime`
orders cells along a trajectory from a root cell, as Scanpy's `tl.paga` and `tl.dpt`.

```python
knn = mojolearn.NearestNeighbors(n_neighbors=15).fit(Z).kneighbors(Z, return_distance=False)
graph = mojolearn.shared_neighbors_graph(knn)
groups = mojolearn.Leiden().fit_predict(graph)
paga = mojolearn.PAGA().fit(graph, groups)
print(paga.connectivities_)

dm = mojolearn.manifold.DiffusionMap(n_comps=10).fit(graph)
pseudotime = mojolearn.manifold.diffusion_pseudotime(dm, 0, n_dcs=5)      # root: cell 0
```

With `n_branchings` above 0 the cells are also split where the trajectory branches, as in Scanpy:

```python
pseudotime, branches, order, order_indices = mojolearn.manifold.diffusion_pseudotime(
    dm, 0, n_branchings=1)
```

`branches` numbers each cell's group, `order` is each cell's place when the cells are sorted by group and then
pseudotime, and `order_indices` lists the cells in that order.

## Cytometry

Flow and mass cytometry intensities are transformed with `ArcsinhTransformer` (see
[Single-cell preprocessing](single_cell_preprocessing.md)) and clustered with `FlowSOM`, the FlowSOM R
package's self-organizing map followed by consensus hierarchical clustering of its nodes.
`SelfOrganizingMap` is the map on its own.

```python
markers = rng.normal(size=(20_000, 12)).astype(np.float32)
X = mojolearn.ArcsinhTransformer(cofactor=5.0).fit_transform(markers)
labels = mojolearn.FlowSOM(n_clusters=10, xdim=10, ydim=10, seed=1).fit_predict(X)
```

## Spatial data

`spatial_neighbors` builds the graph of spots or cells from their coordinates, as Squidpy's
`gr.spatial_neighbors` (see [Single-cell workflows](clustering.md#single-cell-workflows)). The spatial
statistics follow Squidpy's `gr` functions: `spatial_autocorr` (Moran's I and Geary's C of each gene, with
permutation p-values), `ripley` (Ripley's F, G, K and L), `nhood_enrichment` (how often cell types neighbor each
other, against permutations) and `co_occurrence` (co-occurrence of cell types by distance).

```python
xy = rng.random((3000, 2), dtype=np.float32)
conn, dist = mojolearn.spatial_neighbors(xy, n_neighs=6)
expr = rng.random((3000, 5), dtype=np.float32)          # five genes
moran = mojolearn.spatial_autocorr(expr, conn, n_perms=100, seed=1)
```

## Marker genes

`rank_genes_groups` tests every gene for each group against the rest of the cells (or against one reference
group), as Scanpy's `tl.rank_genes_groups` and Seurat's `FindMarkers`. `method="wilcoxon"` is the Wilcoxon
rank-sum test and `method="t-test"` Welch's t-test. The input is cells x genes, dense or a sparse matrix in CSR
form (`indptr`, `indices`, `data`, `shape`), with log1p-transformed values.

```python
labels = mojolearn.KMeans(n_clusters=6, n_init=3).fit_predict(Z)
res = mojolearn.rank_genes_groups(X, labels, method="wilcoxon")

names = np.asarray(res["names"])
pvals_adj = np.asarray(res["pvals_adj"])
for i, group in enumerate(res["groups"]):
    print(group, names[i, :5], pvals_adj[i, :5])
```

The result is laid out as Scanpy's: one row per group, the genes sorted by score from the highest (a tie goes
to the lower gene index). `names` holds the gene (column) indices in that order and `scores`, `pvals`,
`pvals_adj` (Benjamini-Hochberg per group by default, `corr_method="bonferroni"` for Bonferroni) and
`logfoldchanges` the values beside them. With
`reference=<label>` each group is compared with that group's cells, and the reference itself has no row.
`tie_correct=True` applies the tie correction to the Wilcoxon variance. Every group needs at least two cells.

For a UMAP of single-cell data, pass `min_dist=0.5` to match Scanpy's `tl.umap`.
