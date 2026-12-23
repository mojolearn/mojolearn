# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The AnnData adapter's packaging onto the core's SingleCellData (lane w630, task L7): an AnnData lent onto the
container comes back as the same AnnData (values, dtypes, kinds, column order), X is lent without a copy (the
container's get reads the caller's memory), the borrowed arrays stay alive through the container object, and
mojolearn.adapters.anndata.read_h5ad gives back what the file holds. What is tested is the Python packaging; the
container's own answers are judged at the C interface (capi/tests/member_cases_w630.json, verify_lanes.d/
single_cell_data.json)."""
import gc

import pytest

anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

from mojolearn.adapters import anndata as mla  # noqa: E402


def _adata():
    x = sp.csr_matrix(np.array([[1, 0, 2], [0, 0, 3], [4, 5, 0], [0, 6, 0]], dtype=np.float32))
    obs = pd.DataFrame({"cell_type": pd.Categorical(["B", "T", "B", "NK"], categories=["B", "NK", "T"]),
                        "n_counts": np.array([3, 3, 9, 6], dtype=np.int64),
                        "is_doublet": np.array([False, True, False, False])},
                       index=pd.Index(["c0", "c1", "c2", "c3"]))
    var = pd.DataFrame({"gene_ids": ["ENSG1", "ENSG2", "ENSG3"]}, index=pd.Index(["g0", "g1", "g2"]))
    adata = anndata.AnnData(X=x, obs=obs, var=var)
    adata.obsm["X_pca"] = np.array([[0.5, -1.0], [1.5, 2.0], [-0.5, 0.0], [2.5, 1.0]], dtype=np.float32)
    adata.layers["dense"] = np.arange(12, dtype=np.float64).reshape(4, 3)
    adata.uns["neighbors"] = {"params": {"n_neighbors": 15, "method": "umap"}}
    return adata


def test_round_trip_keeps_every_slot():
    adata = _adata()
    back = mla.as_anndata(mla.as_single_cell_data(adata))
    assert (back.X != adata.X).nnz == 0 and back.X.dtype == np.float32
    assert list(back.obs_names) == ["c0", "c1", "c2", "c3"] and list(back.var_names) == ["g0", "g1", "g2"]
    assert list(back.obs.columns) == ["cell_type", "n_counts", "is_doublet"]
    assert list(back.obs["cell_type"]) == ["B", "T", "B", "NK"]
    assert list(back.obs["cell_type"].cat.categories) == ["B", "NK", "T"]
    assert back.obs["is_doublet"].dtype == bool and back.obs["n_counts"].dtype == np.int64
    assert list(back.var["gene_ids"]) == ["ENSG1", "ENSG2", "ENSG3"]
    assert np.array_equal(back.obsm["X_pca"], adata.obsm["X_pca"])
    assert np.array_equal(back.layers["dense"], adata.layers["dense"])
    assert back.uns["neighbors"]["params"] == {"n_neighbors": 15, "method": "umap"}


def test_text_is_handed_over_as_it_is_held():
    # lane w711: str objects go as one NUL-ended block with the count stated (no offsets made in Python); an Arrow-backed
    # column lends its own buffers; a column that holds other values says so, and nothing is made its str()
    parts = mla._text_parts(pd.Index(["x", "", "\u00e9"], dtype=object))
    assert parts["shape"] == (3,) and parts["data"].tobytes() == b"x\0\0\xc3\xa9\0" and set(parts) == {"data", "shape"}
    assert mla._text_parts(pd.Index([], dtype=object))["shape"] == (0,)
    assert mla._text_parts(pd.Series(["x", None], dtype=object)) is None
    arrow = pd.Series(["x", "", "\u00e9"], dtype="string[pyarrow]")
    lent = mla._text_parts(arrow)
    assert set(lent) == {"data", "offsets"} and lent["offsets"].tolist() == [0, 1, 1, 3]


def test_missing_texts_and_object_columns_keep_their_meaning():
    # (they became the texts 'nan', 'None' and '1')
    adata = _adata()
    adata.obs["name"] = pd.Series(["a", None, "", "b"], index=adata.obs_names, dtype=object)
    adata.obs["score"] = pd.Series([1, 2, 3, 4], index=adata.obs_names, dtype=object)
    data = mla.as_single_cell_data(adata)
    held = data.get("obs", "name")
    assert held["kind"] == "nullable-string-array" and list(held["data"]) == ["a", "", "", "b"]
    assert np.asarray(held["mask"]).dtype == bool and np.asarray(held["mask"]).tolist() == [False, True, False, False]
    assert np.asarray(data.get("obs", "score")["data"]).tolist() == [1, 2, 3, 4]
    back = mla.as_anndata(data)
    assert back.obs["name"].isna().tolist() == [False, True, False, False] and back.obs["name"].iloc[3] == "b"
    adata.obs["mixed"] = pd.Series(["a", 1, "b", 2], index=adata.obs_names, dtype=object)
    with pytest.raises((TypeError, ValueError), match="no str"):
        mla.as_single_cell_data(adata)


def test_a_uns_frame_keeps_its_numeric_index():
    adata = _adata()
    adata.uns["table"] = pd.DataFrame({"n": [5, 6]}, index=pd.Index([10, 20]))
    data = mla.as_single_cell_data(adata)
    assert np.asarray(data.get("uns", "table")["data"]).tolist() == [10, 20]
    assert list(data.get("uns", "table")["categories"]) == ["n"]


def test_x_is_lent_not_copied_and_kept_alive():
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    data = mla.as_single_cell_data(anndata.AnnData(X=x))
    x[0, 0] = 42.0  # the container reads the caller's memory: a change in place is seen
    del x
    gc.collect()  # the container object holds the lent array: reading it afterwards is safe
    assert data.get("X")["data"][0][0] == 42.0


def test_describe_is_the_planners_contents():
    contents = mla.as_single_cell_data(_adata()).describe()
    assert contents["obs"] == {"cell_type": True, "n_counts": False, "is_doublet": False}
    assert contents["obsm"] == ["X_pca"] and contents["layers"] == ["dense"]
    assert contents["uns"] == {"neighbors": {"params": {"n_neighbors": 15, "method": "umap"}}}


def test_read_h5ad_reads_what_anndata_wrote(tmp_path):
    path = tmp_path / "a.h5ad"
    _adata().write_h5ad(path)
    back = mla.read_h5ad(path)
    assert isinstance(back, anndata.AnnData) and back.shape == (4, 3)
    assert list(back.obs["cell_type"]) == ["B", "T", "B", "NK"]
    assert np.array_equal(back.obsm["X_pca"], _adata().obsm["X_pca"])
    with pytest.raises(NotImplementedError, match="backed"):
        mla.read_h5ad(path, backed="r")
