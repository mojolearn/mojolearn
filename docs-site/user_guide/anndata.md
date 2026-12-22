# Using AnnData

[AnnData](https://anndata.readthedocs.io) is the standard container of single-cell data in Python: a cells x
genes matrix `X` (often sparse), per-cell annotations in `obs`, per-gene annotations in `var`, cell
coordinates such as PCA and UMAP in `obsm`, and cell-to-cell graphs in `obsp`, saved together in one `.h5ad`
file. `mojolearn.adapters.anndata` runs Mojolearn estimators on an AnnData object with the function names,
parameter names and result slots of [Scanpy](https://scanpy.readthedocs.io), so a Scanpy workflow keeps its
shape and its downstream code finds every result where it expects it.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Install

```bash
pip install "mojolearn[anndata]"
```

The extra installs anndata (with NumPy and pandas), and mudata for [Using MuData](mudata.md). Scanpy is not
needed. `import mojolearn` never imports
anndata; `mojolearn.adapters.anndata` raises an `ImportError` naming the extra when it is missing.

## Read, compute, write

Reading and writing `.h5ad` files is anndata's own job:

```python
import anndata
from mojolearn.adapters.anndata import pp, tl

adata = anndata.read_h5ad("pbmc3k.h5ad")
pp.normalize_total(adata, target_sum=1e4)
pp.log1p(adata)
pp.highly_variable_genes(adata, n_top_genes=2000)
adata = adata[:, adata.var["highly_variable"]].copy()
pp.pca(adata, n_comps=50)
pp.neighbors(adata, n_neighbors=15)
tl.leiden(adata)
tl.umap(adata)
tl.rank_genes_groups(adata, "leiden")
adata.write_h5ad("pbmc3k_mojolearn.h5ad")
```

## The functions

| Function | Mojolearn estimator | Reads | Writes |
| --- | --- | --- | --- |
| `pp.normalize_total(adata)` | `TotalCountNormalizer` | `X` or `layer` | `X` or `layer` |
| `pp.log1p(adata)` | `Log1pTransformer` | `X` or `layer` | `X` or `layer`, `uns['log1p']` |
| `pp.highly_variable_genes(adata)` | `HighlyVariableGenes` | `X` or `layer`, `obs[batch_key]` | `var['highly_variable']` and the flavor's statistics, `uns['hvg']` |
| `pp.regress_out(adata, keys)` | `RegressOut` | `X` or `layer`, `obs[keys]` | `X` or `layer` |
| `pp.scale(adata)` | `ClippedStandardScaler` | `X` or `layer` | `X` or `layer`, `var['mean']`, `var['std']` |
| `pp.pca(adata, n_comps=50)` | `PCA` | `X` or `layer` | `obsm['X_pca']`, `varm['PCs']`, `uns['pca']` |
| `pp.neighbors(adata)` | `neighbors_graph` | `obsm['X_pca']`, or `use_rep` | `obsp['distances']`, `obsp['connectivities']`, `uns['neighbors']` |
| `pp.shared_neighbors(adata)` | `shared_neighbors_graph` | `obsp['distances']` | `obsp['snn']` |
| `pp.harmony_integrate(adata, key)` | `Harmony` | `obsm['X_pca']` (`basis`), `obs[key]` | `obsm['X_pca_harmony']` (`adjusted_basis`) |
| `tl.umap(adata)` | `UMAP` | `obsp['connectivities']`; without it `obsm['X_pca']`, or `use_rep` | `obsm['X_umap']`, `uns['umap']` |
| `tl.tsne(adata)` | `TSNE` | `obsm['X_pca']`, or `use_rep` | `obsm['X_tsne']`, `uns['tsne']` |
| `tl.leiden(adata)` | `Leiden` | `obsp['connectivities']`, or `adjacency` | `obs['leiden']`, `uns['leiden']` |
| `tl.louvain(adata)` | `Louvain` | `obsp['connectivities']`, or `adjacency` | `obs['louvain']`, `uns['louvain']` |
| `tl.rank_genes_groups(adata, groupby)` | `rank_genes_groups` | `X` or `layer`, `obs[groupby]` | `uns['rank_genes_groups']` |
| `tl.diffmap(adata)` | `DiffusionMap` | `obsp['connectivities']` | `obsm['X_diffmap']`, `uns['diffmap_evals']` |
| `tl.paga(adata)` | `PAGA` | `obsp['distances']`, `obs[groups]` | `uns['paga']`, `uns[groups + '_sizes']` |
| `tl.phenograph(adata)` | `PhenoGraph` | `obsm['X_pca']`, or `use_rep` | `obs['pheno_louvain']` (or `'pheno_leiden'`), `obsp['pheno_jaccard_ig']`, `uns['pheno_jaccard_q']` |
| `gr.spatial_neighbors(adata)` | `spatial_neighbors` | `obsm['spatial']`; a grid when `uns['spatial']` exists | `obsp['spatial_connectivities']`, `obsp['spatial_distances']`, `uns['spatial_neighbors']` |
| `gr.spatial_autocorr(adata)` | `spatial_autocorr` | `X` or `layer`, `obsp['spatial_connectivities']` | `uns['moranI']` or `uns['gearyC']` |
| `gr.nhood_enrichment(adata, cluster_key)` | `nhood_enrichment` | `obs[cluster_key]`, `obsp['spatial_connectivities']` | `uns[cluster_key + '_nhood_enrichment']` |
| `gr.co_occurrence(adata, cluster_key)` | `co_occurrence` | `obsm['spatial']`, `obs[cluster_key]` | `uns[cluster_key + '_co_occurrence']` |
| `gr.ripley(adata, cluster_key)` | `ripley` | `obsm['spatial']`, `obs[cluster_key]` | `uns[cluster_key + '_ripley_' + mode]` |

Each function reads its input from the AnnData object, runs the estimator once, and writes the results; the
estimator's own page describes the algorithm and every parameter. The Scanpy parameters these functions take
keep their Scanpy names (`n_comps`, `use_rep`, `n_pcs`, `layer`, `key_added`, `neighbors_key`, `adjacency`,
`use_weights`, `groupby`, `batch_key`, `copy`) and their Scanpy defaults. A Scanpy parameter a function does
not take raises a `TypeError` that names it.

- `key_added` writes the results under that key instead of the default one: `pp.pca(adata, key_added="raw_pca")`
  fills `obsm['raw_pca']`, `varm['raw_pca']` and `uns['raw_pca']`; `pp.neighbors(adata, key_added="knn")` fills
  `obsp['knn_distances']`, `obsp['knn_connectivities']` and `uns['knn']`, which the graph functions read with
  `neighbors_key="knn"`.
- `layer` reads `adata.layers[layer]` instead of `adata.X`, and the functions that transform the matrix write it
  back to the same layer.
- Columns of `obs` that hold groups or batches (`groupby`, `batch_key`, `key`, `groups`) must be categorical.
- `pp.harmony_integrate` takes one batch column as `key`, or a list of them, each one covariate in the order
  named: `pp.harmony_integrate(adata, ["batch", "donor"], theta=[2.0, 1.0])` gives `theta` (and `lamb`) one
  value per column.
- `pp.neighbors` stores `obsp['distances']` (the euclidean distances from each cell to its `n_neighbors - 1`
  nearest other cells) and `obsp['connectivities']` (UMAP's fuzzy graph of them). Its `method` is `"exact"`, or
  `"ivf"` for the faster approximate search on large data. The graphs are SciPy CSR matrices, as in Scanpy,
  whether `X` is dense or sparse.
- `tl.umap` lays out the graph `pp.neighbors` stored in `obsp['connectivities']` (the `connectivities_key` of
  `uns[neighbors_key]`), as Scanpy does, without searching the neighbors again. When no graph is stored, UMAP
  builds its own from the representation, taking `n_neighbors`, `metric`, `use_rep` and `n_pcs` from
  `uns['neighbors']['params']` when you leave them out. `init_pos` may name an `obsm` embedding to start from.
  Its `min_dist` defaults to 0.5, Scanpy's choice for `tl.umap`; `mojolearn.UMAP` itself defaults to
  umap-learn's 0.1.
- `tl.leiden` and `tl.louvain` cluster the graph in `obsp['connectivities']` (or the `connectivities_key` that
  `uns[neighbors_key]` names, or the symmetric sparse matrix you pass as `adjacency`, such as
  `obsp['snn']`). `tl.leiden` uses the edge weights; `tl.louvain` with its default `use_weights=False` counts
  every edge as weight 1, as in Scanpy. The clusters are a categorical column with categories `'0'`, `'1'`, ...,
  numbered from the largest cluster down, as in Scanpy. The partitions are reproducible and can differ from
  leidenalg's and louvain-igraph's.
- `tl.rank_genes_groups` defaults to Welch's t-test, as Scanpy; `method="wilcoxon"` is the rank-sum test. Its
  result has Scanpy's layout: `names`, `scores`, `pvals`, `pvals_adj` and `logfoldchanges`, each with one field
  per group holding that group's genes by decreasing score, so `adata.uns["rank_genes_groups"]["names"]["0"][:5]`
  are the top five markers of group `'0'`.
- `pp.highly_variable_genes` marks the genes in `var['highly_variable']` and leaves the matrix unchanged; subset
  it with `adata[:, adata.var["highly_variable"]].copy()`.
- `pp.scale` divides by the sample standard deviation and clips at `max_value`, as Scanpy. Centering a sparse
  matrix is refused (the result would be dense); pass `zero_center=False` or a dense matrix.
- `pp.pca` always centers the data. To use only the highly variable genes, pass that subset:
  `pp.pca(adata[:, adata.var["highly_variable"]].copy())`.
- `pp.shared_neighbors` joins two cells whose neighbor sets in `obsp['distances']` overlap, weighted by the
  Jaccard index of the two sets, as Seurat's `FindNeighbors`; cluster it with
  `tl.leiden(adata, adjacency=adata.obsp["snn"])`.
- `tl.paga` counts every edge of `obsp['distances']` once, as Scanpy, and stores each edge of
  `connectivities_tree` in both directions.

## Data types

Mojolearn computes in float32. A float64 matrix is converted once when it is read; results are float32. `X`
may be a dense array or a SciPy CSR matrix; `pp.normalize_total` and `pp.log1p` keep a CSR matrix sparse with
the same structure.

## Copies, views and backed files

The functions modify `adata` in place and return None. With `copy=True` they leave `adata` unchanged and
return a modified copy.

A view such as `adata[adata.obs["group"] == "B"]` is accepted with `copy=True`. To modify it in place, make it
an object of its own first: `subset = adata[mask].copy()`.

An object opened in backed mode (`anndata.read_h5ad(path, backed="r")`) is refused; load it with
`adata.to_memory()` first.

## Reading .h5ad files and the native container

`mojolearn.adapters.anndata.read_h5ad(filename)` reads an .h5ad file with Mojolearn's own reader (no h5py) and
returns an `anndata.AnnData`. The same file can be read in every language Mojolearn offers, without Python:
`mojolearn.adapters.h5ad.read_h5ad(path)` returns a `SingleCellData`, an AnnData-shaped container held by Mojolearn
itself, whose elements you read with `get(slot, key)` and list with `keys(slot)`:

```python
from mojolearn.adapters import h5ad, anndata as mla

data = h5ad.read_h5ad("pbmc3k.h5ad")
pca = data.get("obsm", "X_pca")["data"]     # a NumPy array
x = data.get("X")                           # kind, data, indices, indptr, shape
adata = mla.as_anndata(data)                # an anndata.AnnData
back = mla.as_single_cell_data(adata)       # X and the other arrays lent, not copied
```

A container built from your own arrays (`SingleCellData()`, then `set(slot, key, data, ...)`) stores a copy of them.
With `copy=False` it borrows them instead and keeps no copy: keep the arrays unchanged while it holds them (Python
keeps them alive for you). `as_single_cell_data` borrows the AnnData's arrays this way.
