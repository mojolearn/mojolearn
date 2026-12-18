# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The AnnData and MuData objects of the adapter tests (the old bindings/mojolearn/tests/test_anndata_adapter.py and
test_mudata_adapter.py builders, unchanged; lane parity-tests). Imported only after the tests' importorskip of anndata,
NumPy, pandas and SciPy. SciPy here builds the sparse inputs a Scanpy user holds (test inputs), never a reference
value: every value check of the tests compares the adapter's output with the bytes of the same estimator called
directly."""
import anndata
import numpy as np
import pandas as pd
import scipy.sparse as sp


def adata(n=180, g=24, seed=0, dtype=np.float32, sparse=False):
    """Three groups of cells over `g` genes, categorical obs columns `group` and `batch`, two float covariates and a
    symmetric weighted graph in obsp['connectivities']."""
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(3), n // 3)
    centers = rng.normal(0, 4, (3, g))
    x = (centers[group] + rng.normal(0, 1, (n, g))).astype(dtype)
    if sparse:
        x = sp.csr_matrix(np.where(x > 0, x, 0).astype(dtype))
    obs = pd.DataFrame({"group": pd.Categorical(group.astype(str)), "batch": pd.Categorical((np.arange(n) % 2).astype(str)),
                        "depth": rng.random(n), "mito": rng.random(n)},
                       index=[f"c{i}" for i in range(n)])
    var = pd.DataFrame(index=[f"g{j}" for j in range(g)])
    out = anndata.AnnData(X=x, obs=obs, var=var)
    a = np.triu((group[:, None] == group[None, :]) & (rng.random((n, n)) < 0.2), 1)
    graph = sp.csr_matrix(((a | a.T) * (1 + rng.integers(0, 3, (n, n)))).astype(np.float32))
    graph = sp.csr_matrix(np.maximum(graph.toarray(), graph.toarray().T))
    graph.sort_indices()
    out.obsp["connectivities"] = graph
    return out


def counts(n=200, g=40, seed=0):
    """Non-negative counts in a CSR X, the usual input of normalize_total / log1p / highly_variable_genes."""
    rng = np.random.default_rng(seed)
    x = sp.csr_matrix(rng.poisson(1.0, (n, g)).astype(np.float32))
    obs = pd.DataFrame({"batch": pd.Categorical((np.arange(n) % 2).astype(str))}, index=[f"c{i}" for i in range(n)])
    return anndata.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))


def spatial(n=120, seed=0):
    """`adata` with the cells on a square lattice in obsm['spatial'], where Squidpy reads the coordinates."""
    out = adata(n=n, seed=seed)
    side = int(np.ceil(np.sqrt(n)))
    yy, xx = np.divmod(np.arange(n), side)
    out.obsm["spatial"] = np.stack([xx, yy], axis=1).astype(np.float32)
    return out


def mdata(n=120, seed=0):
    """Two modalities over the same cells: RNA counts in a CSR X (three groups of cells) and dense protein counts,
    with a categorical obs column on each and a joint embedding in mdata.obsm."""
    import mudata
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(3), n // 3)
    names = [f"c{i}" for i in range(n)]
    centers = rng.normal(0, 3, (3, 30))
    rna_x = np.where(centers[group] + rng.normal(0, 1, (n, 30)) > 0, rng.poisson(3.0, (n, 30)), 0)
    rna = anndata.AnnData(X=sp.csr_matrix(rna_x.astype(np.float32)),
                          obs=pd.DataFrame({"group": pd.Categorical(group.astype(str))}, index=names),
                          var=pd.DataFrame(index=[f"g{j}" for j in range(30)]))
    prot = anndata.AnnData(X=(rng.normal(0, 4, (3, 8))[group] + rng.normal(0, 1, (n, 8))).astype(np.float32),
                           obs=pd.DataFrame({"group": pd.Categorical(group.astype(str))}, index=names),
                           var=pd.DataFrame(index=[f"p{j}" for j in range(8)]))
    out = mudata.MuData({"rna": rna, "prot": prot})
    out.obsm["X_joint"] = (rng.normal(0, 4, (3, 6))[group] + rng.normal(0, 1, (n, 6))).astype(np.float32)
    out.obs["group"] = pd.Categorical(group.astype(str))
    return out
