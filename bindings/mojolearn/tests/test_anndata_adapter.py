# SPDX-License-Identifier: Apache-2.0
"""mojolearn.adapters.anndata at the Python boundary (lanes sc-anndata-1 and sc-anndata-2, 2026-11-28): the AnnData
front-end reads its input from the slots Scanpy reads, makes one call of the public estimator, and writes the slots
Scanpy writes.

The front-end computes nothing, so every value check here compares its output with the bytes of the same estimator
called directly on the same buffer; the estimators' own numerical and identity checks live with their lanes. Needs
the `mojolearn[anndata]` extra (anndata, which brings NumPy, pandas, SciPy and h5py); skipped without it. SciPy
appears here only to build the sparse inputs a Scanpy user holds (test fixtures), never in the front-end."""
import inspect
import os
import string
import subprocess
import sys
from pathlib import Path

import pytest

# optional framework interoperability (the opt-in AnnData adapter's inputs and returned objects), not numeric oracles
anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

import mojolearn  # noqa: E402
from mojolearn.adapters import anndata as mla  # noqa: E402

PACKAGE_PARENT = str(Path(mojolearn.__file__).resolve().parents[1])
REPO = Path(__file__).resolve().parents[3]
ADAPTER = Path(mla.__file__)


def _adata(n=180, g=24, seed=0, dtype=np.float32, sparse=False):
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
    adata = anndata.AnnData(X=x, obs=obs, var=var)
    a = np.triu((group[:, None] == group[None, :]) & (rng.random((n, n)) < 0.2), 1)
    graph = sp.csr_matrix(((a | a.T) * (1 + rng.integers(0, 3, (n, n)))).astype(np.float32))
    graph = sp.csr_matrix(np.maximum(graph.toarray(), graph.toarray().T))
    graph.sort_indices()
    adata.obsp["connectivities"] = graph
    return adata


def _counts(n=200, g=40, seed=0):
    # Non-negative counts in a CSR X, the usual input of normalize_total / log1p / highly_variable_genes.
    rng = np.random.default_rng(seed)
    x = sp.csr_matrix(rng.poisson(1.0, (n, g)).astype(np.float32))
    obs = pd.DataFrame({"batch": pd.Categorical((np.arange(n) % 2).astype(str))}, index=[f"c{i}" for i in range(n)])
    return anndata.AnnData(X=x, obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _same_csr(a, b):
    return (a.shape == tuple(b.shape) and _same(a.indptr.astype(np.int64), np.asarray(b.indptr).astype(np.int64))
            and _same(a.indices.astype(np.int64), np.asarray(b.indices).astype(np.int64)) and _same(a.data, b.data))


def _child(code):
    env = dict(os.environ, PYTHONPATH=PACKAGE_PARENT)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)


def _function(name):
    return getattr(getattr(mla, name.split(".")[0]), name.split(".")[1])


# ------------------------------------------------------------------------------------------------- the module

def test_import_mojolearn_never_imports_anndata():
    r = _child("import sys, mojolearn; print('anndata' in sys.modules)")
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False"


def test_a_missing_anndata_is_refused_naming_the_extra():
    r = _child("import sys; sys.modules['anndata'] = None\nimport mojolearn.adapters.anndata")
    assert r.returncode != 0
    assert "mojolearn.adapters.anndata needs anndata." in r.stderr
    assert 'pip install "mojolearn[anndata]"' in r.stderr


def test_the_front_end_uses_scipy_for_containers_only():
    # Andrew, 2026-11-28: the adapter may depend on SciPy (it comes with anndata), the core package never. The one
    # import is `scipy.sparse` inside `_import_anndata`, and its one use is the CSR container of `_csr`.
    text = ADAPTER.read_text()
    assert text.count("import scipy") == 1 and "from scipy" not in text
    assert text.count("_sparse.") == 1 and "_sparse.csr_matrix(" in text
    r = _child("import sys, mojolearn; print('scipy' in sys.modules)")
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "False"


def test_the_table_is_well_formed():
    names = [row.name for row in mla.FUNCTIONS]
    assert len(names) == len(set(names))
    packers = {"result", "attr", "attr?", "attr_T", "mask", "labels", "csr_item", "csr_result", "csr_attr", "args",
               "params", "attrs", "args1", "const", "key", "rank_genes",
               # lane audit-api (dbefe62411): phenograph and the Squidpy gr namespace
               "label_values", "csr_result_item", "result_item", "dict_result", "ripley_frames", "spatial_meta",
               "autocorr_frame"}
    for row in mla.FUNCTIONS:
        # gr: Squidpy's namespace (dbefe62411)
        assert row.name.split(".")[0] in ("pp", "tl", "gr"), row.name
        # _KEYWORD_SOURCES: sources that also pass keywords (tl.umap's, 6594047f9c; the gr rows')
        assert row.source in mla._SOURCES or row.source in mla._KEYWORD_SOURCES, row.name
        assert row.lane and row.doc.strip(), row.name
        params = [p.name for p in row.params]
        assert len(params) == len(set(params)) and "copy" in params, row.name
        # the parameters Scanpy also takes by position lead the list
        flags = [p.pos for p in row.params]
        assert flags == sorted(flags, reverse=True), row.name
        for output in row.outputs:
            assert output.slot in ("obsm", "varm", "obsp", "obs", "var", "uns", "X"), row.name
            assert output.value[0] in packers, (row.name, output.value)
            for template in (output.key, output.added or ""):
                # every field a key names is a parameter of the row, or a derived
                # `_` field its source sets (gr.spatial_autocorr's `_uns_key`, anndata.py `_autocorr_inputs`)
                fields = {f for _, f, _, _ in string.Formatter().parse(template) if f and not f.startswith("_")}
                assert fields <= set(params), (row.name, template)


def test_only_live_rows_are_exposed():
    live = sorted(row.name for row in mla.FUNCTIONS if row.lane == "main")
    exposed = sorted([f"pp.{n}" for n in vars(mla.pp)] + [f"tl.{n}" for n in vars(mla.tl)]
                     + [f"gr.{n}" for n in vars(mla.gr)])
    assert exposed == live
    assert {"pp.normalize_total", "pp.log1p", "pp.highly_variable_genes", "pp.regress_out", "pp.scale", "pp.pca",
            "pp.neighbors", "pp.shared_neighbors", "pp.harmony_integrate", "tl.umap", "tl.tsne", "tl.leiden",
            "tl.louvain", "tl.rank_genes_groups", "tl.diffmap", "tl.paga", "tl.phenograph",
            "gr.spatial_neighbors", "gr.spatial_autocorr", "gr.nhood_enrichment", "gr.co_occurrence",
            "gr.ripley"} == set(live)


@pytest.mark.parametrize("row", [r for r in mla.FUNCTIONS if r.lane == "main"], ids=lambda r: r.name)
def test_live_rows_resolve(row):
    # A row goes live (lane "main") only when every keyword it passes is a parameter of the public API it calls.
    api = getattr(mojolearn, row.api)
    accepted = inspect.signature(api).parameters
    for p in row.params:
        if p.target is not None:
            assert p.target in accepted, (row.name, p.target)
    for keyword in row.fixed or {}:
        assert keyword in accepted, (row.name, keyword)
    if row.method is not None:
        assert callable(getattr(api, row.method)), row.name
    function = _function(row.name)
    assert list(inspect.signature(function).parameters) == ["adata"] + [p.name for p in row.params]
    assert function.__doc__ and "Parameters" in function.__doc__


def test_an_unknown_keyword_is_a_type_error():
    with pytest.raises(TypeError):
        mla.pp.pca(_adata(), zero_center=False)


def test_scanpys_positional_parameters_are_positional():
    assert list(inspect.signature(mla.pp.pca).parameters)[:2] == ["adata", "n_comps"]
    kinds = {n: p.kind for n, p in inspect.signature(mla.pp.neighbors).parameters.items()}
    assert kinds["n_pcs"] == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert kinds["use_rep"] == inspect.Parameter.KEYWORD_ONLY
    adata = _adata()
    mla.pp.pca(adata, 4)
    assert adata.obsm["X_pca"].shape == (adata.n_obs, 4)


def test_not_an_anndata_is_refused():
    with pytest.raises(TypeError, match="anndata.AnnData"):
        mla.pp.pca(np.zeros((10, 4), np.float32))


# ------------------------------------------------------------------------------------------------- counts

def test_normalize_total_keeps_a_csr_x_and_the_estimators_bytes():
    adata = _counts()
    x = adata.X.copy()
    mla.pp.normalize_total(adata, target_sum=1e4)
    direct = mojolearn.TotalCountNormalizer(target_sum=1e4).fit_transform(x)
    assert sp.issparse(adata.X) and adata.X.format == "csr"
    assert _same_csr(adata.X, direct)


def test_log1p_writes_x_and_uns():
    adata = _counts()
    x = adata.X.copy()
    mla.pp.log1p(adata)
    assert _same_csr(adata.X, mojolearn.Log1pTransformer().fit_transform(x))
    assert adata.uns["log1p"] == {"base": None}
    mla.pp.log1p(adata, base=2)
    assert adata.uns["log1p"] == {"base": 2}


def test_highly_variable_genes_writes_a_bool_column_and_the_statistics():
    adata = _counts()
    mla.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=10)
    direct = mojolearn.HighlyVariableGenes(flavor="seurat_v3", n_top_genes=10).fit(adata.X)
    column = adata.var["highly_variable"]
    assert column.dtype == bool
    assert _same(column.to_numpy().astype(np.int32), direct.highly_variable_)
    assert _same(adata.var["variances_norm"].to_numpy(), direct.variances_norm_)
    assert adata.uns["hvg"] == {"flavor": "seurat_v3"}
    assert adata.X.shape == (200, 40)


def test_highly_variable_genes_per_batch():
    adata = _counts()
    mla.pp.log1p(adata)
    mla.pp.highly_variable_genes(adata, n_top_genes=10, batch_key="batch")
    direct = mojolearn.HighlyVariableGenes(n_top_genes=10).fit(adata.X, adata.obs["batch"].cat.codes.to_numpy())
    assert _same(adata.var["highly_variable"].to_numpy().astype(np.int32), direct.highly_variable_)
    assert "highly_variable_nbatches" in adata.var


def test_regress_out_uses_the_obs_columns_as_covariates():
    adata = _adata()
    x = adata.X.copy()
    mla.pp.regress_out(adata, ["depth", "mito"])
    direct = mojolearn.RegressOut().fit_transform(x, adata.obs[["depth", "mito"]].to_numpy())
    assert _same(adata.X, direct)
    with pytest.raises(ValueError, match="keys"):
        mla.pp.regress_out(_adata())


# ------------------------------------------------------------------------------------------------- pp.scale

def test_scale_replaces_x_and_writes_mean_and_std():
    adata = _adata()
    x = adata.X.copy()
    mla.pp.scale(adata, max_value=10)
    direct = mojolearn.ClippedStandardScaler(max_value=10)
    assert _same(adata.X, direct.fit_transform(x))
    assert _same(adata.var["mean"].to_numpy(), direct.mean_) and _same(adata.var["std"].to_numpy(), direct.std_)


def test_scale_without_centering_on_a_layer():
    adata = _adata()
    adata.layers["counts"] = adata.X.copy()
    x = adata.X.copy()
    mla.pp.scale(adata, zero_center=False, layer="counts")
    assert _same(adata.X, x)
    assert _same(adata.layers["counts"], mojolearn.ClippedStandardScaler(zero_center=False).fit_transform(x))


# ------------------------------------------------------------------------------------------------- pp.pca

def test_pca_writes_scanpys_slots_with_the_estimators_bytes():
    adata = _adata()
    assert mla.pp.pca(adata, n_comps=5) is None
    direct = mojolearn.PCA(n_components=5, random_state=0)
    z = direct.fit_transform(adata.X)
    assert _same(adata.obsm["X_pca"], z) and adata.obsm["X_pca"].dtype == np.float32
    assert adata.varm["PCs"].shape == (adata.n_vars, 5)
    assert _same(np.ascontiguousarray(adata.varm["PCs"].T), direct.components_)
    assert _same(adata.uns["pca"]["variance"], direct.explained_variance_)
    assert _same(adata.uns["pca"]["variance_ratio"], direct.explained_variance_ratio_)
    assert adata.uns["pca"]["params"] == {"zero_center": True, "use_highly_variable": False}


def test_pca_sparse_x():
    adata = _adata(sparse=True)
    mla.pp.pca(adata, n_comps=4)
    assert _same(adata.obsm["X_pca"], mojolearn.PCA(n_components=4, random_state=0).fit_transform(adata.X))


def test_pca_float64_x_gives_float32():
    adata = _adata(dtype=np.float64)
    mla.pp.pca(adata, n_comps=3)
    assert adata.obsm["X_pca"].dtype == np.float32
    assert _same(adata.obsm["X_pca"], mojolearn.PCA(n_components=3, random_state=0).fit_transform(adata.X))


def test_pca_layer_and_key_added():
    adata = _adata()
    adata.layers["raw"] = adata.X * 2
    mla.pp.pca(adata, n_comps=3, layer="raw", key_added="raw_pca")
    assert "X_pca" not in adata.obsm and "pca" not in adata.uns
    assert _same(adata.obsm["raw_pca"], mojolearn.PCA(n_components=3, random_state=0).fit_transform(adata.layers["raw"]))
    assert adata.varm["raw_pca"].shape == (adata.n_vars, 3) and "variance" in adata.uns["raw_pca"]


def test_pca_results_survive_an_h5ad_round_trip(tmp_path):
    adata = _adata()
    mla.pp.pca(adata, n_comps=4)
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    back = anndata.read_h5ad(path)
    assert _same(back.obsm["X_pca"], adata.obsm["X_pca"])
    assert np.array_equal(back.varm["PCs"], adata.varm["PCs"])
    assert _same(back.uns["pca"]["variance"], adata.uns["pca"]["variance"])


# ------------------------------------------------------------------------------------------------- pp.neighbors

def test_neighbors_writes_both_graphs_as_csr_and_the_params():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    distances, connectivities = mojolearn.neighbors_graph(adata.obsm["X_pca"], 10)
    for key, direct in (("distances", distances), ("connectivities", connectivities)):
        graph = adata.obsp[key]
        assert sp.isspmatrix_csr(graph)
        assert graph.shape == (adata.n_obs, adata.n_obs)
        assert _same_csr(graph, mla._Namespace(indptr=direct[0], indices=direct[1], data=direct[2],
                                               shape=(adata.n_obs, adata.n_obs)))
    assert adata.uns["neighbors"]["distances_key"] == "distances"
    assert adata.uns["neighbors"]["connectivities_key"] == "connectivities"
    assert adata.uns["neighbors"]["params"] == {"n_neighbors": 10, "method": "exact", "random_state": 0,
                                                "metric": "euclidean"}


def test_neighbors_key_added_and_its_readers():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=8, key_added="knn")
    assert {"knn_distances", "knn_connectivities"} <= set(adata.obsp)
    assert adata.uns["knn"]["connectivities_key"] == "knn_connectivities"
    mla.tl.leiden(adata, neighbors_key="knn")
    labels = mojolearn.Leiden(label_order="size").fit(adata.obsp["knn_connectivities"]).labels_
    assert _same(adata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)


def test_dense_x_neighbors_leiden_umap():
    # A dense X and no sparse matrix anywhere in the object: the graphs are stored as SciPy CSR matrices.
    adata = _adata()
    del adata.obsp["connectivities"]
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    assert sp.isspmatrix_csr(adata.obsp["connectivities"]) and sp.isspmatrix_csr(adata.obsp["distances"])
    mla.tl.leiden(adata)
    labels = mojolearn.Leiden(label_order="size").fit(adata.obsp["connectivities"]).labels_
    assert _same(adata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)
    mla.tl.umap(adata, maxiter=20)
    # tl.umap lays out the graph pp.neighbors stored, as Scanpy does (no second neighbor search)
    z = mojolearn.UMAP(n_neighbors=10, n_epochs=20, min_dist=0.5).fit_transform(
        None, graph=adata.obsp["connectivities"])
    assert _same(adata.obsm["X_umap"], z)


def test_neighbors_graphs_survive_an_h5ad_round_trip(tmp_path):
    adata = _adata(sparse=True)
    mla.pp.neighbors(adata, n_neighbors=8)
    path = tmp_path / "n.h5ad"
    adata.write_h5ad(path)
    back = anndata.read_h5ad(path)
    assert (back.obsp["connectivities"] != adata.obsp["connectivities"]).nnz == 0


def test_shared_neighbors_of_the_distances_graph():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    mla.pp.shared_neighbors(adata)
    direct = mojolearn.shared_neighbors_graph(adata.obsp["distances"])
    assert _same_csr(adata.obsp["snn"], direct)
    mla.tl.louvain(adata, adjacency=adata.obsp["snn"], use_weights=True, key_added="snn_louvain")
    assert "snn_louvain" in adata.obs


# ------------------------------------------------------------------------------------------------- pp.harmony_integrate

def test_harmony_corrects_x_pca_by_the_batch_column():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.harmony_integrate(adata, "batch")
    direct = mojolearn.Harmony(random_state=0).fit_transform(adata.obsm["X_pca"], adata.obs["batch"].cat.codes.to_numpy())
    assert _same(adata.obsm["X_pca_harmony"], direct)
    mla.pp.harmony_integrate(adata, ["batch", "group"], theta=[2.0, 1.0], lamb=[1.0, 1.0],
                             adjusted_basis="X_two")
    assert adata.obsm["X_two"].shape == adata.obsm["X_pca"].shape


# ------------------------------------------------------------------------------------------------- tl.umap / tl.tsne

def test_umap_lays_out_the_stored_graph():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=8, key_added="knn")
    mla.tl.umap(adata, neighbors_key="knn", maxiter=30, random_state=3)
    direct = mojolearn.UMAP(n_neighbors=8, n_epochs=30, min_dist=0.5, random_state=3)
    z = direct.fit_transform(None, graph=adata.obsp["knn_connectivities"])
    assert _same(adata.obsm["X_umap"], z)
    assert adata.uns["umap"]["params"] == {"a": direct.a_, "b": direct.b_}


def test_umap_init_pos_names_an_obsm_embedding():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=8)
    adata.obsm["start"] = np.ascontiguousarray(adata.obsm["X_pca"][:, :2])
    mla.tl.umap(adata, init_pos="start", maxiter=20)
    z = mojolearn.UMAP(n_neighbors=8, n_epochs=20, min_dist=0.5, init=adata.obsm["start"]).fit_transform(
        None, graph=adata.obsp["connectivities"])
    assert _same(adata.obsm["X_umap"], z)


def test_umap_takes_the_neighbor_settings_pp_neighbors_recorded():
    # no stored graph: UMAP builds its own from the representation, with the recorded settings
    adata = _adata()
    del adata.obsp["connectivities"]
    mla.pp.pca(adata, n_comps=6)
    adata.uns["neighbors"] = {"params": {"n_neighbors": 8, "metric": "cosine", "use_rep": "X_pca"}}
    mla.tl.umap(adata, maxiter=30)
    direct = mojolearn.UMAP(n_neighbors=8, metric="cosine", n_epochs=30, min_dist=0.5)
    z = direct.fit_transform(adata.obsm["X_pca"])
    assert _same(adata.obsm["X_umap"], z) and adata.obsm["X_umap"].shape == (adata.n_obs, 2)
    assert adata.uns["umap"]["params"] == {"a": direct.a_, "b": direct.b_}


def test_umap_explicit_arguments_win_and_n_pcs_slices():
    adata = _adata()
    del adata.obsp["connectivities"]
    mla.pp.pca(adata, n_comps=6)
    adata.uns["neighbors"] = {"params": {"n_neighbors": 8}}
    mla.tl.umap(adata, n_neighbors=12, n_pcs=4, maxiter=30, min_dist=0.3, key_added="umap4")
    z = mojolearn.UMAP(n_neighbors=12, n_epochs=30, min_dist=0.3).fit_transform(
        np.ascontiguousarray(adata.obsm["X_pca"][:, :4]))
    assert _same(adata.obsm["umap4"], z) and "X_umap" not in adata.obsm


def test_umap_without_pca_uses_x():
    adata = _adata()
    del adata.obsp["connectivities"]
    mla.tl.umap(adata, n_neighbors=10, maxiter=20)
    assert _same(adata.obsm["X_umap"], mojolearn.UMAP(n_neighbors=10, n_epochs=20, min_dist=0.5).fit_transform(adata.X))


def test_tsne():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.tl.tsne(adata, perplexity=15.0)
    z = mojolearn.TSNE(perplexity=15.0, learning_rate=1000.0).fit_transform(adata.obsm["X_pca"])
    assert _same(adata.obsm["X_tsne"], z)
    assert adata.uns["tsne"]["params"] == {"perplexity": 15.0, "early_exaggeration": 12.0, "learning_rate": 1000.0}


# ------------------------------------------------------------------------------------------------- tl.leiden / louvain

def test_louvain_unweighted_by_default_as_scanpy_numbered_by_size():
    adata = _adata()
    mla.tl.louvain(adata)
    g = adata.obsp["connectivities"]
    labels = mojolearn.Louvain(label_order="size").fit((g.indptr, g.indices, g.shape[0])).labels_
    column = adata.obs["louvain"]
    assert isinstance(column.dtype, pd.CategoricalDtype)
    assert _same(column.cat.codes.to_numpy().astype(np.int32), labels)
    assert list(column.cat.categories) == [str(i) for i in range(len(column.cat.categories))]
    assert adata.uns["louvain"]["params"] == {"resolution": 1.0, "random_state": 0}


def test_louvain_weighted_adjacency_and_key_added():
    adata = _adata()
    g = adata.obsp["connectivities"]
    mla.tl.louvain(adata, use_weights=True, resolution=0.7, adjacency=g, key_added="clusters")
    labels = mojolearn.Louvain(resolution=0.7, label_order="size").fit(g).labels_
    assert _same(adata.obs["clusters"].cat.codes.to_numpy().astype(np.int32), labels)
    assert "louvain" not in adata.obs and adata.uns["clusters"]["params"]["resolution"] == 0.7


def test_louvain_reads_the_connectivities_key_pp_neighbors_recorded():
    adata = _adata()
    adata.obsp["knn_connectivities"] = adata.obsp.pop("connectivities")
    adata.uns["knn"] = {"connectivities_key": "knn_connectivities"}
    mla.tl.louvain(adata, neighbors_key="knn")
    assert "louvain" in adata.obs


def test_louvain_without_a_graph_says_what_to_run():
    adata = _adata()
    del adata.obsp["connectivities"]
    with pytest.raises(ValueError, match="pp.neighbors"):
        mla.tl.louvain(adata)


def test_leiden_weighted_by_default_numbered_by_size():
    adata = _adata()
    mla.tl.leiden(adata, resolution=0.5)
    labels = mojolearn.Leiden(resolution=0.5, label_order="size").fit(adata.obsp["connectivities"]).labels_
    column = adata.obs["leiden"]
    assert isinstance(column.dtype, pd.CategoricalDtype)
    assert _same(column.cat.codes.to_numpy().astype(np.int32), labels)
    assert adata.uns["leiden"]["params"] == {"resolution": 0.5, "random_state": 0, "n_iterations": -1}
    # api-gaps-sc: Scanpy's flavor and restrict_to (scanpy tools/_leiden.py:218-228)
    mla.tl.leiden(adata, resolution=0.5, flavor="igraph", key_added="leiden_ig")
    assert _same(adata.obs["leiden_ig"].cat.codes.to_numpy().astype(np.int32), labels)
    with pytest.raises(ValueError, match="partition_type"):
        mla.tl.leiden(adata, flavor="igraph", partition_type="CPMVertexPartition")
    with pytest.raises(ValueError, match="restrict_to"):
        mla.tl.leiden(adata, restrict_to=("leiden", ["0"]))


# ------------------------------------------------------------------------------------------------- tl.rank_genes_groups

def test_rank_genes_groups_in_scanpys_layout():
    adata = _adata()
    mla.tl.rank_genes_groups(adata, "group", method="wilcoxon")
    codes = adata.obs["group"].cat.codes.to_numpy()
    direct = mojolearn.rank_genes_groups(adata.X, codes, method="wilcoxon")
    result = adata.uns["rank_genes_groups"]
    groups = list(adata.obs["group"].cat.categories)
    assert list(result["names"].dtype.names) == groups
    for i, group in enumerate(groups):
        assert list(result["names"][group]) == list(adata.var_names.to_numpy()[np.asarray(direct["names"])[i]])
        for stat in ("scores", "pvals", "pvals_adj", "logfoldchanges"):
            assert _same(np.ascontiguousarray(result[stat][group]), np.asarray(direct[stat])[i])
    assert result["params"] == {"groupby": "group", "reference": "rest", "method": "wilcoxon",
                                "corr_method": "benjamini-hochberg", "layer": None, "use_raw": False}


def test_rank_genes_groups_against_a_reference_category():
    adata = _adata()
    mla.tl.rank_genes_groups(adata, "group", reference="0")
    result = adata.uns["rank_genes_groups"]
    assert list(result["scores"].dtype.names) == ["1", "2"] and result["params"]["reference"] == "0"
    with pytest.raises(ValueError, match="not a category"):
        mla.tl.rank_genes_groups(adata, "group", reference="nope")


def test_rank_genes_groups_scanpys_groups_n_genes_and_pts():
    # audit-api: Scanpy's groups (category names), n_genes and pts, as the function's own keywords
    adata = _adata()
    mla.tl.rank_genes_groups(adata, "group", groups=["2", "0"], n_genes=5, pts=True)
    result = adata.uns["rank_genes_groups"]
    # api-gaps-sc: the groups in the order given, as Scanpy's select_groups
    assert list(result["names"].dtype.names) == ["2", "0"] and len(result["names"]) == 5
    codes = adata.obs["group"].cat.codes.to_numpy()
    direct = mojolearn.rank_genes_groups(adata.X, codes, method="t-test", groups=[2, 0], n_genes=5, pts=True)
    assert list(result["pts"].columns) == ["2", "0"] and list(result["pts"].index) == list(adata.var_names)
    assert _same(result["pts"].to_numpy().T.copy(), np.asarray(direct["pts"]))
    with pytest.raises(ValueError, match="not a category"):
        mla.tl.rank_genes_groups(adata, "group", groups=["9"])


def test_a_label_column_must_be_categorical():
    adata = _adata()
    adata.obs["plain"] = adata.obs["group"].astype(str)
    with pytest.raises(ValueError, match="categorical"):
        mla.tl.rank_genes_groups(adata, "plain")


# ------------------------------------------------------------------------------------------------- tl.diffmap / tl.paga

def test_diffmap_of_the_connectivities():
    adata = _adata()
    mla.tl.diffmap(adata, n_comps=5)
    direct = mojolearn.DiffusionMap(n_comps=5).fit(adata.obsp["connectivities"])
    assert _same(adata.obsm["X_diffmap"], direct.embedding_)
    assert _same(adata.uns["diffmap_evals"], direct.eigenvalues_)


def test_paga_of_the_distances_and_the_clusters():
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    mla.tl.leiden(adata)
    mla.tl.paga(adata)
    direct = mojolearn.PAGA().fit(adata.obsp["distances"], adata.obs["leiden"].cat.codes.to_numpy())
    paga = adata.uns["paga"]
    assert paga["groups"] == "leiden"
    assert _same_csr(paga["connectivities"], direct.connectivities_)
    assert _same_csr(paga["connectivities_tree"], direct.connectivities_tree_)
    assert _same(adata.uns["leiden_sizes"], direct.group_sizes_)


# ------------------------------------------------------------------------------------------------- copy, views, backed

def test_copy_returns_a_modified_copy_and_leaves_the_object():
    adata = _adata()
    out = mla.pp.pca(adata, n_comps=3, copy=True)
    assert isinstance(out, anndata.AnnData) and out is not adata
    assert "X_pca" in out.obsm and "X_pca" not in adata.obsm


def test_a_view_is_refused_in_place_and_accepted_with_copy():
    adata = _adata()
    view = adata[:90]
    with pytest.raises(ValueError, match="view"):
        mla.pp.pca(view, n_comps=3)
    out = mla.pp.pca(view, n_comps=3, copy=True)
    assert out.n_obs == 90 and not out.is_view and "X_pca" in out.obsm
    assert _same(out.obsm["X_pca"], mojolearn.PCA(n_components=3, random_state=0).fit_transform(adata.X[:90]))


def test_backed_mode_is_refused(tmp_path):
    path = tmp_path / "b.h5ad"
    _adata().write_h5ad(path)
    backed = anndata.read_h5ad(path, backed="r")
    try:
        with pytest.raises(ValueError, match="to_memory"):
            mla.pp.pca(backed, n_comps=3)
        with pytest.raises(ValueError, match="to_memory"):
            mla.pp.pca(backed, n_comps=3, copy=True)
    finally:
        backed.file.close()


# ------------------------------------------------------------------------------------------------- gr (Squidpy)

def _spatial(n=120, seed=0):
    # audit-api: cells on a square lattice with two clusters, the coordinates where Squidpy reads them
    adata = _adata(n=n, seed=seed)
    side = int(np.ceil(np.sqrt(n)))
    yy, xx = np.divmod(np.arange(n), side)
    adata.obsm["spatial"] = np.stack([xx, yy], axis=1).astype(np.float32)
    return adata


def test_gr_spatial_neighbors_writes_squidpys_slots():
    adata = _spatial()
    mla.gr.spatial_neighbors(adata, n_neighs=6)
    conn, dist = mojolearn.spatial_neighbors(adata.obsm["spatial"], coord_type="generic", n_neighs=6)
    assert _same(adata.obsp["spatial_connectivities"].indices, np.asarray(conn.indices))
    assert _same(adata.obsp["spatial_distances"].data, np.asarray(dist.data))
    meta = adata.uns["spatial_neighbors"]
    assert meta["connectivities_key"] == "spatial_connectivities" and meta["distances_key"] == "spatial_distances"
    # api-gaps-sc: the params of the builder that ran (squidpy gr/neighbors.py:195-200, 253-258, 373-380)
    assert meta["params"] == {"coord_type": "generic", "n_neighbors": 6, "transform": None}
    mla.gr.spatial_neighbors(adata, radius=(0.5, 1.5))
    assert adata.uns["spatial_neighbors"]["params"] == {"coord_type": "generic", "radius": [0.5, 1.5],
                                                        "transform": None}
    with pytest.raises(ValueError, match="library_key"):
        mla.gr.spatial_neighbors(adata, library_key="batch")


def test_gr_spatial_neighbors_reads_a_visium_grid_from_uns_spatial():
    adata = _spatial()
    adata.uns["spatial"] = {"library": {}}
    mla.gr.spatial_neighbors(adata, n_neighs=4)
    assert adata.uns["spatial_neighbors"]["params"] == {"coord_type": "grid", "n_neighbors": 4, "n_rings": 1,
                                                        "delaunay": False, "transform": None}


def test_gr_nhood_enrichment_and_co_occurrence_are_the_functions():
    adata = _spatial()
    mla.gr.spatial_neighbors(adata, n_neighs=6)
    mla.gr.nhood_enrichment(adata, "group", n_perms=20, seed=0)
    codes = adata.obs["group"].cat.codes.to_numpy()
    z, count = mojolearn.nhood_enrichment(codes, adata.obsp["spatial_connectivities"], n_perms=20, seed=0)
    assert _same(adata.uns["group_nhood_enrichment"]["zscore"], np.asarray(z))
    assert _same(adata.uns["group_nhood_enrichment"]["count"], np.asarray(count))
    mla.gr.co_occurrence(adata, "group", interval=5)
    occ, interval = mojolearn.co_occurrence(adata.obsm["spatial"], codes, interval=5)
    assert _same(adata.uns["group_co_occurrence"]["occ"], np.asarray(occ))
    assert _same(adata.uns["group_co_occurrence"]["interval"], np.asarray(interval))


def test_tl_phenograph_writes_scanpys_external_keys():
    # api-gaps-sc: scanpy external/tl/_phenograph.py:252-255, 283-287
    adata = _adata()
    mla.pp.pca(adata, n_comps=6)
    mla.tl.phenograph(adata, k=10, min_cluster_size=5)
    direct = mojolearn.PhenoGraph(k=10, min_cluster_size=5).fit(adata.obsm["X_pca"])
    column = adata.obs["pheno_louvain"]
    assert isinstance(column.dtype, pd.CategoricalDtype)
    assert _same(column.to_numpy().astype(np.int32), np.asarray(direct.labels_))
    assert "pheno_jaccard_ig" in adata.obsp and "pheno_jaccard_q" in adata.uns


def test_gr_ripley_writes_squidpys_long_frames():
    # api-gaps-sc: Squidpy's uns layout (squidpy gr/_ripley.py:195, 204-210)
    adata = _spatial()
    mla.gr.ripley(adata, "group", mode="L", n_simulations=3, n_steps=5, seed=0)
    res = adata.uns["group_ripley_L"]
    assert sorted(res) == ["L_stat", "bins", "pvalues", "sims_stat"]
    codes = adata.obs["group"].cat.codes.to_numpy()
    direct = mojolearn.ripley(adata.obsm["spatial"], codes, mode="L", n_simulations=3, n_steps=5, seed=0)
    frame = res["L_stat"]
    assert list(frame.columns) == ["bins", "group", "stats"] and len(frame) == 5 * len(direct["clusters"])
    assert _same(frame["stats"].to_numpy(), np.asarray(direct["L_stat"]).reshape(-1))
    assert list(res["sims_stat"].columns) == ["bins", "simulations", "stats"] and len(res["sims_stat"]) == 15


def test_gr_spatial_autocorr_frame_by_gene():
    adata = _spatial()
    mla.gr.spatial_neighbors(adata, n_neighs=6)
    mla.gr.spatial_autocorr(adata, genes=["g3", "g1"])
    frame = adata.uns["moranI"]
    assert set(frame.index) == {"g1", "g3"} and "I" in frame.columns and "pval_norm" in frame.columns
    # api-gaps-sc: Squidpy's columns only, in its order
    assert list(frame.columns) == ["I", "pval_norm", "var_norm", "pval_norm_fdr_bh"]
    with pytest.raises(ValueError, match="var_names"):
        mla.gr.spatial_autocorr(adata, genes=["nope"])
    with pytest.raises(ValueError, match="attr"):
        mla.gr.spatial_autocorr(adata, attr="obs")


# ------------------------------------------------------------------------------------------------- docs

def test_the_user_guide_names_live_functions_only():
    guide = REPO / "docs-site/user_guide/anndata.md"
    if not guide.exists():
        pytest.skip("source tree only: docs-site is not installed with the wheel")
    text = guide.read_text()
    for row in mla.FUNCTIONS:
        named = f"{row.name}(" in text
        assert named == (row.lane == "main"), row.name
    assert "In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs." in text
