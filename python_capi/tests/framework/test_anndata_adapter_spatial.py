# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.adapters.anndata at the Python boundary, part 3: Squidpy's `gr` namespace (spatial graphs and
statistics) and Scanpy's external tl.phenograph.

Ported by lane parity-tests (2026-12-09) from the old package's bindings/mojolearn/tests/test_anndata_adapter.py
(lane audit-api's and api-gaps-sc's cases; last at e8b04101e1^) onto the generated package over the C library. Every
value check compares the front-end's slots with the bytes of the same public function called directly on the same
buffers. Needs the `mojolearn[anndata]` extra."""
import pytest

anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

import _anndata_data as D  # noqa: E402
from _adapter_support import adapter, csr_parts, ml as mojolearn, same  # noqa: E402

mla = adapter("anndata")


def test_gr_spatial_neighbors_writes_squidpys_slots():
    adata = D.spatial()
    mla.gr.spatial_neighbors(adata, n_neighs=6)
    result = mojolearn.spatial_neighbors(adata.obsm["spatial"], coord_type="generic", n_neighs=6)
    conn, dist = result[0], result[1]
    assert same(adata.obsp["spatial_connectivities"].indices, np.asarray(csr_parts(conn)[1]))
    assert same(adata.obsp["spatial_distances"].data, np.asarray(csr_parts(dist)[2]))
    meta = adata.uns["spatial_neighbors"]
    assert meta["connectivities_key"] == "spatial_connectivities" and meta["distances_key"] == "spatial_distances"
    # api-gaps-sc: the params of the builder that ran (squidpy gr/neighbors.py:195-200, 253-258, 373-380)
    assert meta["params"] == {"coord_type": "generic", "n_neighbors": 6, "transform": None}
    mla.gr.spatial_neighbors(adata, radius=(0.5, 1.5))
    # (lane w657: the core writes the step's uns into the container: a list is a NumPy array; docs/MIGRATION_0.9.2.md)
    params = adata.uns["spatial_neighbors"]["params"]
    assert sorted(params) == ["coord_type", "radius", "transform"] and params["coord_type"] == "generic"
    assert params["transform"] is None and np.array_equal(params["radius"], [0.5, 1.5])
    with pytest.raises(ValueError, match="library_key"):
        mla.gr.spatial_neighbors(adata, library_key="batch")


def test_gr_spatial_neighbors_reads_a_visium_grid_from_uns_spatial():
    adata = D.spatial()
    adata.uns["spatial"] = {"library": {}}
    mla.gr.spatial_neighbors(adata, n_neighs=4)
    assert adata.uns["spatial_neighbors"]["params"] == {"coord_type": "grid", "n_neighbors": 4, "n_rings": 1,
                                                        "delaunay": False, "transform": None}


def test_gr_nhood_enrichment_and_co_occurrence_are_the_functions():
    adata = D.spatial()
    mla.gr.spatial_neighbors(adata, n_neighs=6)
    mla.gr.nhood_enrichment(adata, "group", n_perms=20, seed=0)
    codes = adata.obs["group"].cat.codes.to_numpy()
    enrichment = mojolearn.nhood_enrichment(codes, adata.obsp["spatial_connectivities"], n_perms=20, seed=0)
    assert same(adata.uns["group_nhood_enrichment"]["zscore"], np.asarray(enrichment[0]))
    assert same(adata.uns["group_nhood_enrichment"]["count"], np.asarray(enrichment[1]))
    assert sorted(adata.uns["group_nhood_enrichment"]) == ["count", "zscore"]
    mla.gr.nhood_enrichment(adata, "group", n_perms=20, seed=0, normalization="conditional")
    conditional = mojolearn.nhood_enrichment(codes, adata.obsp["spatial_connectivities"], n_perms=20, seed=0,
                                             normalization="conditional")
    assert same(adata.uns["group_nhood_enrichment"]["conditional_ratio"], np.asarray(conditional[2]))
    mla.gr.co_occurrence(adata, "group", interval=5)
    occurrence = mojolearn.co_occurrence(adata.obsm["spatial"], codes, interval=5)
    assert same(adata.uns["group_co_occurrence"]["occ"], np.asarray(occurrence[0]))
    assert same(adata.uns["group_co_occurrence"]["interval"], np.asarray(occurrence[1]))


def test_tl_phenograph_writes_scanpys_external_keys():
    # api-gaps-sc: scanpy external/tl/_phenograph.py:252-255, 283-287
    adata = D.adata()
    mla.pp.pca(adata, n_comps=6)
    mla.tl.phenograph(adata, k=10, min_cluster_size=5)
    direct = mojolearn.PhenoGraph(k=10, min_cluster_size=5).fit(adata.obsm["X_pca"])
    column = adata.obs["pheno_louvain"]
    assert isinstance(column.dtype, pd.CategoricalDtype)
    assert same(column.to_numpy().astype(np.int32), np.asarray(direct.labels_))
    assert "pheno_jaccard_ig" in adata.obsp and "pheno_jaccard_q" in adata.uns


def test_gr_ripley_writes_squidpys_long_frames():
    # api-gaps-sc: Squidpy's uns layout (squidpy gr/_ripley.py:195, 204-210)
    adata = D.spatial()
    mla.gr.ripley(adata, "group", mode="L", n_simulations=3, n_steps=5, seed=0)
    res = adata.uns["group_ripley_L"]
    assert sorted(res) == ["L_stat", "bins", "pvalues", "sims_stat"]
    codes = adata.obs["group"].cat.codes.to_numpy()
    direct = mojolearn.ripley(adata.obsm["spatial"], codes, mode="L", n_simulations=3, n_steps=5, seed=0)
    frame = res["L_stat"]
    assert list(frame.columns) == ["bins", "group", "stats"] and len(frame) == 5 * len(direct["clusters"])
    assert same(frame["stats"].to_numpy(), np.asarray(direct["L_stat"]).reshape(-1))
    assert list(res["sims_stat"].columns) == ["bins", "simulations", "stats"] and len(res["sims_stat"]) == 15


def test_gr_spatial_autocorr_frame_by_gene():
    adata = D.spatial()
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
