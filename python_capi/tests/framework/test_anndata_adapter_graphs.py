# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.adapters.anndata at the Python boundary, part 2: the neighbor graphs and the functions that read them
(pp.neighbors, pp.shared_neighbors, pp.harmony_integrate, tl.umap, tl.tsne, tl.louvain, tl.leiden,
tl.rank_genes_groups, tl.diffmap, tl.paga).

Ported by lane parity-tests (2026-12-09) from the old package's bindings/mojolearn/tests/test_anndata_adapter.py
(last at e8b04101e1^) onto the generated package over the C library; part 1 (the module, the table, counts, pp.pca,
copy and views) is test_anndata_adapter.py. Every value check compares the front-end's slots with the bytes of the
same estimator or function called directly on the same buffers. Needs the `mojolearn[anndata]` extra."""
import pytest

anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

import _anndata_data as D  # noqa: E402
from _adapter_support import adapter, ml as mojolearn, same, same_csr  # noqa: E402

mla = adapter("anndata")


def _neighbors(rep, n_neighbors):
    """(distances, connectivities) of the public function pp.neighbors calls."""
    result = mojolearn.neighbors_graph(rep, n_neighbors)
    return result[0], result[1]


# ------------------------------------------------------------------------------------------------- pp.neighbors

def test_neighbors_writes_both_graphs_as_csr_and_the_params():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    distances, connectivities = _neighbors(adata.obsm["X_pca"], 10)
    for key, direct in (("distances", distances), ("connectivities", connectivities)):
        graph = adata.obsp[key]
        assert sp.isspmatrix_csr(graph)
        assert graph.shape == (adata.n_obs, adata.n_obs)
        assert same_csr(graph, direct)
    assert adata.uns["neighbors"]["distances_key"] == "distances"
    assert adata.uns["neighbors"]["connectivities_key"] == "connectivities"
    assert adata.uns["neighbors"]["params"] == {"n_neighbors": 10, "method": "exact", "random_state": 0,
                                                "metric": "euclidean"}


def test_neighbors_key_added_and_its_readers():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=8, key_added="knn")
    assert {"knn_distances", "knn_connectivities"} <= set(adata.obsp)
    assert adata.uns["knn"]["connectivities_key"] == "knn_connectivities"
    mla.tl.leiden(adata, neighbors_key="knn")
    labels = mojolearn.Leiden(label_order="size").fit(adata.obsp["knn_connectivities"]).labels_
    assert same(adata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)


def test_dense_x_neighbors_leiden_umap():
    # A dense X and no sparse matrix anywhere in the object: the graphs are stored as SciPy CSR matrices.
    adata = D.adata()
    del adata.obsp["connectivities"]
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    assert sp.isspmatrix_csr(adata.obsp["connectivities"]) and sp.isspmatrix_csr(adata.obsp["distances"])
    mla.tl.leiden(adata)
    labels = mojolearn.Leiden(label_order="size").fit(adata.obsp["connectivities"]).labels_
    assert same(adata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)
    mla.tl.umap(adata, maxiter=20)
    # tl.umap lays out the graph pp.neighbors stored, as Scanpy does (no second neighbor search)
    z = mojolearn.UMAP(n_neighbors=10, n_epochs=20, min_dist=0.5).fit_transform(
        None, graph=adata.obsp["connectivities"])
    assert same(adata.obsm["X_umap"], z)


def test_neighbors_graphs_survive_an_h5ad_round_trip(tmp_path):
    adata = D.adata(sparse=True)
    mla.pp.neighbors(adata, n_neighbors=8)
    path = tmp_path / "n.h5ad"
    adata.write_h5ad(path)
    back = anndata.read_h5ad(path)
    assert (back.obsp["connectivities"] != adata.obsp["connectivities"]).nnz == 0


def test_shared_neighbors_of_the_distances_graph():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    mla.pp.shared_neighbors(adata)
    direct = mojolearn.shared_neighbors_graph(adata.obsp["distances"])
    assert same_csr(adata.obsp["snn"], direct)
    mla.tl.louvain(adata, adjacency=adata.obsp["snn"], use_weights=True, key_added="snn_louvain")
    assert "snn_louvain" in adata.obs


# ------------------------------------------------------------------------------------------------- pp.harmony_integrate

def test_harmony_corrects_x_pca_by_the_batch_column():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.harmony_integrate(adata, "batch")
    direct = mojolearn.Harmony(random_state=0).fit_transform(adata.obsm["X_pca"], adata.obs["batch"].cat.codes.to_numpy())
    assert same(adata.obsm["X_pca_harmony"], direct)
    mla.pp.harmony_integrate(adata, ["batch", "group"], theta=[2.0, 1.0], lamb=[1.0, 1.0],
                             adjusted_basis="X_two")
    assert adata.obsm["X_two"].shape == adata.obsm["X_pca"].shape
    # the keys' codes are Harmony's covariates in the order named, one column each (the n x 2 matrix the estimator
    # takes; float64 holds the codes exactly)
    covariates = np.column_stack([adata.obs["batch"].cat.codes.to_numpy(),
                                  adata.obs["group"].cat.codes.to_numpy()]).astype(np.float64)
    direct = mojolearn.Harmony(theta=[2.0, 1.0], lamb=[1.0, 1.0], random_state=0).fit_transform(
        adata.obsm["X_pca"], covariates)
    assert same(adata.obsm["X_two"], direct)


# ------------------------------------------------------------------------------------------------- tl.umap / tl.tsne

def test_umap_lays_out_the_stored_graph():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=8, key_added="knn")
    mla.tl.umap(adata, neighbors_key="knn", maxiter=30, random_state=3)
    direct = mojolearn.UMAP(n_neighbors=8, n_epochs=30, min_dist=0.5, random_state=3)
    z = direct.fit_transform(None, graph=adata.obsp["knn_connectivities"])
    assert same(adata.obsm["X_umap"], z)
    assert adata.uns["umap"]["params"] == {"a": direct.a_, "b": direct.b_}


def test_umap_init_pos_names_an_obsm_embedding():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=8)
    adata.obsm["start"] = np.ascontiguousarray(adata.obsm["X_pca"][:, :2])
    mla.tl.umap(adata, init_pos="start", maxiter=20)
    z = mojolearn.UMAP(n_neighbors=8, n_epochs=20, min_dist=0.5, init=adata.obsm["start"]).fit_transform(
        None, graph=adata.obsp["connectivities"])
    assert same(adata.obsm["X_umap"], z)


def test_umap_takes_the_neighbor_settings_pp_neighbors_recorded():
    # no stored graph: UMAP builds its own from the representation, with the recorded settings
    adata = D.adata()
    del adata.obsp["connectivities"]
    mla.pp.pca(adata, n_comps=6)
    adata.uns["neighbors"] = {"params": {"n_neighbors": 8, "metric": "cosine", "use_rep": "X_pca"}}
    mla.tl.umap(adata, maxiter=30)
    direct = mojolearn.UMAP(n_neighbors=8, metric="cosine", n_epochs=30, min_dist=0.5)
    z = direct.fit_transform(adata.obsm["X_pca"])
    assert same(adata.obsm["X_umap"], z) and adata.obsm["X_umap"].shape == (adata.n_obs, 2)
    assert adata.uns["umap"]["params"] == {"a": direct.a_, "b": direct.b_}


def test_umap_explicit_arguments_win_and_n_pcs_slices():
    adata = D.adata()
    del adata.obsp["connectivities"]
    mla.pp.pca(adata, n_comps=6)
    adata.uns["neighbors"] = {"params": {"n_neighbors": 8}}
    mla.tl.umap(adata, n_neighbors=12, n_pcs=4, maxiter=30, min_dist=0.3, key_added="umap4")
    z = mojolearn.UMAP(n_neighbors=12, n_epochs=30, min_dist=0.3).fit_transform(
        np.ascontiguousarray(adata.obsm["X_pca"][:, :4]))
    assert same(adata.obsm["umap4"], z) and "X_umap" not in adata.obsm


def test_umap_without_pca_uses_x():
    adata = D.adata()
    del adata.obsp["connectivities"]
    mla.tl.umap(adata, n_neighbors=10, maxiter=20)
    assert same(adata.obsm["X_umap"], mojolearn.UMAP(n_neighbors=10, n_epochs=20, min_dist=0.5).fit_transform(adata.X))


def test_tsne():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.tl.tsne(adata, perplexity=15.0)
    z = mojolearn.TSNE(perplexity=15.0, learning_rate=1000.0).fit_transform(adata.obsm["X_pca"])
    assert same(adata.obsm["X_tsne"], z)
    assert adata.uns["tsne"]["params"] == {"perplexity": 15.0, "early_exaggeration": 12.0, "learning_rate": 1000.0}


# ------------------------------------------------------------------------------------------------- tl.leiden / louvain

def test_louvain_unweighted_by_default_as_scanpy_numbered_by_size():
    adata = D.adata()
    mla.tl.louvain(adata)
    g = adata.obsp["connectivities"]
    labels = mojolearn.Louvain(label_order="size").fit((g.indptr, g.indices, g.shape[0])).labels_
    column = adata.obs["louvain"]
    assert isinstance(column.dtype, pd.CategoricalDtype)
    assert same(column.cat.codes.to_numpy().astype(np.int32), labels)
    assert list(column.cat.categories) == [str(i) for i in range(len(column.cat.categories))]
    assert adata.uns["louvain"]["params"] == {"resolution": 1.0, "random_state": 0}


def test_louvain_weighted_adjacency_and_key_added():
    adata = D.adata()
    g = adata.obsp["connectivities"]
    mla.tl.louvain(adata, use_weights=True, resolution=0.7, adjacency=g, key_added="clusters")
    labels = mojolearn.Louvain(resolution=0.7, label_order="size").fit(g).labels_
    assert same(adata.obs["clusters"].cat.codes.to_numpy().astype(np.int32), labels)
    assert "louvain" not in adata.obs and adata.uns["clusters"]["params"]["resolution"] == 0.7


def test_louvain_reads_the_connectivities_key_pp_neighbors_recorded():
    adata = D.adata()
    adata.obsp["knn_connectivities"] = adata.obsp.pop("connectivities")
    adata.uns["knn"] = {"connectivities_key": "knn_connectivities"}
    mla.tl.louvain(adata, neighbors_key="knn")
    assert "louvain" in adata.obs


def test_louvain_without_a_graph_says_what_to_run():
    adata = D.adata()
    del adata.obsp["connectivities"]
    with pytest.raises(ValueError, match="pp.neighbors"):
        mla.tl.louvain(adata)


def test_leiden_weighted_by_default_numbered_by_size():
    adata = D.adata()
    mla.tl.leiden(adata, resolution=0.5)
    labels = mojolearn.Leiden(resolution=0.5, label_order="size").fit(adata.obsp["connectivities"]).labels_
    column = adata.obs["leiden"]
    assert isinstance(column.dtype, pd.CategoricalDtype)
    assert same(column.cat.codes.to_numpy().astype(np.int32), labels)
    assert adata.uns["leiden"]["params"] == {"resolution": 0.5, "random_state": 0, "n_iterations": -1}
    # api-gaps-sc: Scanpy's flavor and restrict_to (scanpy tools/_leiden.py:218-228)
    mla.tl.leiden(adata, resolution=0.5, flavor="igraph", key_added="leiden_ig")
    assert same(adata.obs["leiden_ig"].cat.codes.to_numpy().astype(np.int32), labels)
    with pytest.raises(ValueError, match="partition_type"):
        mla.tl.leiden(adata, flavor="igraph", partition_type="CPMVertexPartition")
    with pytest.raises(ValueError, match="restrict_to"):
        mla.tl.leiden(adata, restrict_to=("leiden", ["0"]))


# ------------------------------------------------------------------------------------------------- tl.rank_genes_groups

def test_rank_genes_groups_in_scanpys_layout():
    adata = D.adata()
    mla.tl.rank_genes_groups(adata, "group", method="wilcoxon")
    codes = adata.obs["group"].cat.codes.to_numpy()
    direct = mojolearn.rank_genes_groups(adata.X, codes, method="wilcoxon")
    result = adata.uns["rank_genes_groups"]
    groups = list(adata.obs["group"].cat.categories)
    assert list(result["names"].dtype.names) == groups
    for i, group in enumerate(groups):
        assert list(result["names"][group]) == list(adata.var_names.to_numpy()[np.asarray(direct["names"])[i]])
        for stat in ("scores", "pvals", "pvals_adj", "logfoldchanges"):
            assert same(np.ascontiguousarray(result[stat][group]), np.asarray(direct[stat])[i])
    assert result["params"] == {"groupby": "group", "reference": "rest", "method": "wilcoxon",
                                "corr_method": "benjamini-hochberg", "layer": None, "use_raw": False}


def test_rank_genes_groups_against_a_reference_category():
    adata = D.adata()
    mla.tl.rank_genes_groups(adata, "group", reference="0")
    result = adata.uns["rank_genes_groups"]
    assert list(result["scores"].dtype.names) == ["1", "2"] and result["params"]["reference"] == "0"
    with pytest.raises(ValueError, match="not a category"):
        mla.tl.rank_genes_groups(adata, "group", reference="nope")


def test_rank_genes_groups_scanpys_groups_n_genes_and_pts():
    # audit-api: Scanpy's groups (category names), n_genes and pts, as the function's own keywords
    adata = D.adata()
    mla.tl.rank_genes_groups(adata, "group", groups=["2", "0"], n_genes=5, pts=True)
    result = adata.uns["rank_genes_groups"]
    # api-gaps-sc: the groups in the order given, as Scanpy's select_groups
    assert list(result["names"].dtype.names) == ["2", "0"] and len(result["names"]) == 5
    codes = adata.obs["group"].cat.codes.to_numpy()
    direct = mojolearn.rank_genes_groups(adata.X, codes, method="t-test", groups=[2, 0], n_genes=5, pts=True)
    assert list(result["pts"].columns) == ["2", "0"] and list(result["pts"].index) == list(adata.var_names)
    assert same(result["pts"].to_numpy().T.copy(), np.asarray(direct["pts"]))
    with pytest.raises(ValueError, match="not a category"):
        mla.tl.rank_genes_groups(adata, "group", groups=["9"])


def test_a_label_column_must_be_categorical():
    adata = D.adata()
    adata.obs["plain"] = adata.obs["group"].astype(str)
    with pytest.raises(ValueError, match="categorical"):
        mla.tl.rank_genes_groups(adata, "plain")


# ------------------------------------------------------------------------------------------------- tl.diffmap / tl.paga

def test_diffmap_of_the_connectivities():
    adata = D.adata()
    mla.tl.diffmap(adata, n_comps=5)
    direct = mojolearn.DiffusionMap(n_comps=5).fit(adata.obsp["connectivities"])
    assert same(adata.obsm["X_diffmap"], direct.embedding_)
    assert same(adata.uns["diffmap_evals"], direct.eigenvalues_)


def test_paga_of_the_distances_and_the_clusters():
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.pp.neighbors(adata, n_neighbors=10)
    mla.tl.leiden(adata)
    mla.tl.paga(adata)
    direct = mojolearn.PAGA().fit(adata.obsp["distances"], adata.obs["leiden"].cat.codes.to_numpy())
    paga = adata.uns["paga"]
    assert paga["groups"] == "leiden"
    assert same_csr(paga["connectivities"], direct.connectivities_)
    assert same_csr(paga["connectivities_tree"], direct.connectivities_tree_)
    assert same(adata.uns["leiden_sizes"], direct.group_sizes_)
