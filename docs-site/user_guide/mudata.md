# Using MuData

[MuData](https://mudata.readthedocs.io) holds multimodal single-cell data: several AnnData objects, one per
modality (`mdata.mod["rna"]`, `mdata.mod["prot"]`, `mdata.mod["atac"]`), over shared cells, with joint
annotations, embeddings and graphs of its own, saved together in one `.h5mu` file. `mojolearn.adapters.mudata`
runs the functions of [Using AnnData](anndata.md) on one modality of a MuData object, or on its joint slots,
with the names that [muon](https://muon.readthedocs.io) and Scanpy users know.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Install

```bash
pip install "mojolearn[mudata]"
```

The extra installs mudata, which brings anndata (with NumPy and pandas). muon and Scanpy are not needed.
`pip install "mojolearn[anndata]"` alone does not install mudata. `import mojolearn` never imports mudata;
`mojolearn.adapters.mudata` raises an `ImportError` naming the extra when it is missing.

## Read, compute, write

Reading and writing `.h5mu` files is mudata's own job:

```python
import mudata
from mojolearn.adapters.mudata import pp, tl

mdata = mudata.read_h5mu("pbmc_citeseq.h5mu")
pp.intersect_obs(mdata)

pp.normalize_total(mdata, mod="rna", target_sum=1e4)
pp.log1p(mdata, mod="rna")
pp.highly_variable_genes(mdata, mod="rna", n_top_genes=2000)
pp.pca(mdata, mod="rna", n_comps=30)
pp.neighbors(mdata, mod="rna")
tl.leiden(mdata, mod="rna")

pp.pca(mdata, mod="prot", n_comps=15)
tl.umap(mdata, mod="prot", n_neighbors=15)

mdata.write_h5mu("pbmc_citeseq_mojolearn.h5mu")
```

## One modality: `mod=`

Every function of [Using AnnData](anndata.md) is here under the same name, with the same parameters and
defaults, and one more keyword, `mod`. `pp.pca(mdata, mod="rna", n_comps=30)` runs exactly what
`mojolearn.adapters.anndata.pp.pca(mdata.mod["rna"], n_comps=30)` runs: it reads that modality's `X`, layers,
`obsm`, `obsp` and `obs`, and writes its results into that modality's slots (`mdata.mod["rna"].obsm["X_pca"]`,
`mdata.mod["rna"].obs["leiden"]`, ...). After a function that writes `obs` or `var` columns, the MuData object's
joint annotations are updated (`mdata.update_obs()`, `mdata.update_var()`). An unknown modality is refused with
the list of the object's modalities. A function that stores a graph (`pp.neighbors`, `pp.shared_neighbors`,
`tl.paga`) on a modality stores it with the class of a CSR matrix that modality holds, as on an AnnData object.

## The joint slots: no `mod`

The functions that read a representation, a graph or `obs` columns also run on the MuData object's own
`obsm`, `obsp`, `obs` and `uns`, as Scanpy does on a MuData object:

| Function | Mojolearn estimator | Reads | Writes |
| --- | --- | --- | --- |
| `pp.neighbors(mdata, use_rep=...)` | `neighbors_graph` | `mdata.obsm[use_rep]` | `mdata.obsp['distances']`, `mdata.obsp['connectivities']`, `mdata.uns['neighbors']` |
| `pp.shared_neighbors(mdata)` | `shared_neighbors_graph` | `mdata.obsp['distances']` | `mdata.obsp['snn']` |
| `pp.harmony_integrate(mdata, key, basis=...)` | `Harmony` | `mdata.obsm[basis]`, `mdata.obs[key]` | `mdata.obsm[adjusted_basis]` |
| `tl.umap(mdata)` | `UMAP` | `mdata.obsm[use_rep]` | `mdata.obsm['X_umap']`, `mdata.uns['umap']` |
| `tl.tsne(mdata, use_rep=...)` | `TSNE` | `mdata.obsm[use_rep]` | `mdata.obsm['X_tsne']`, `mdata.uns['tsne']` |
| `tl.leiden(mdata)` | `Leiden` | `mdata.obsp['connectivities']`, or `adjacency` | `mdata.obs['leiden']`, `mdata.uns['leiden']` |
| `tl.louvain(mdata)` | `Louvain` | `mdata.obsp['connectivities']`, or `adjacency` | `mdata.obs['louvain']`, `mdata.uns['louvain']` |
| `tl.diffmap(mdata)` | `DiffusionMap` | `mdata.obsp['connectivities']` | `mdata.obsm['X_diffmap']`, `mdata.uns['diffmap_evals']` |
| `tl.paga(mdata, groups)` | `PAGA` | `mdata.obsp['distances']`, `mdata.obs[groups]` | `mdata.uns['paga']`, `mdata.uns[groups + '_sizes']` |

- A MuData object has no matrix of its own, so `pp.neighbors`, `tl.umap` and `tl.tsne` read a joint
  representation that you name with `use_rep`, such as a joint embedding in `mdata.obsm["X_joint"]`.
  `tl.umap` takes `use_rep`, `n_neighbors`, `metric` and `n_pcs` from `mdata.uns['neighbors']['params']`
  when you leave them out, so `pp.neighbors(mdata, use_rep="X_joint")` followed by `tl.umap(mdata)` embeds
  the same representation.
- `tl.leiden`, `tl.louvain` and `tl.diffmap` cluster or embed the joint graph in `mdata.obsp`; build it with
  `pp.neighbors(mdata, use_rep=...)`, or pass a symmetric sparse matrix as `adjacency`.
- The functions that read a matrix (`pp.normalize_total`, `pp.log1p`, `pp.highly_variable_genes`,
  `pp.regress_out`, `pp.scale`, `pp.pca`, `tl.rank_genes_groups`) need `mod`.
- The graphs are CSR matrices of the same class as a CSR matrix the object already holds (in `mdata.obsp` or
  in a modality).

## Keeping the common cells

`pp.intersect_obs(mdata)` keeps, in every modality, only the cells present in all modalities, each modality
in its own order, and updates `mdata`, as muon's function of that name. It modifies `mdata` in place; its
modalities must be AnnData objects.

## Copies, views and backed files

The functions modify `mdata` in place and return None. With `copy=True` they leave `mdata` unchanged and
return a modified copy of the whole MuData object.

A view such as `mdata[:500]` is accepted with `copy=True`. To modify it in place, make it an object of its own
first: `subset = mdata[:500].copy()`.

An object opened in backed mode (`mudata.read_h5mu(path, backed=True)`) is refused; read it with
`mudata.read_h5mu(path)`.
