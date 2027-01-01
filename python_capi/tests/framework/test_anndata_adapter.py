# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.adapters.anndata at the Python boundary, part 1: the module, its table, the count and matrix
preprocessing functions, pp.pca, copy, views and backed objects.

Ported by lane parity-tests (2026-12-09) from the old package's bindings/mojolearn/tests/test_anndata_adapter.py
(lanes sc-anndata-1 and sc-anndata-2, 2026-11-28; last at e8b04101e1^), onto the generated package over the C
library: the front-end reads its input from the slots Scanpy reads, makes one call of the public estimator, and
writes the slots Scanpy writes. Its table (names, parameters, sources, outputs, refusal texts) is the core's
(core/schema/adapters/anndata.json through the manifest), so the table checks read `TABLE`, the dicts the adapter
drives, where the old file read the old module's row objects. The graph functions are in
test_anndata_adapter_graphs.py, Squidpy's `gr` in test_anndata_adapter_spatial.py (three files: three parallel units
of the smoke's pool; `pytest -n` splits every test of each).

The front-end computes nothing, so every value check compares its output with the bytes of the same estimator called
directly on the same buffer; the estimators' own numerical checks live with their lanes. Needs the
`mojolearn[anndata]` extra (anndata, which brings NumPy, pandas, SciPy and h5py); skipped without it. The old file's
check of the user guide's wording is not ported: a test of a doc is deleted with it (AGENTS.md part 4, "No tests of
docs")."""
import inspect
import string
from pathlib import Path

import pytest

# optional framework interoperability (the opt-in AnnData adapter's inputs and returned objects), not numeric oracles
anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

import _anndata_data as D  # noqa: E402
from _adapter_support import adapter, child, ml as mojolearn, same, same_csr  # noqa: E402

mla = adapter("anndata")
ROWS = mla.TABLE["functions"]


def test_the_function_table_keeps_its_old_name():
    # lane api-fix (api-parity2-a row 43): the old adapters.anndata.FUNCTIONS, now the same table as TABLE
    assert mla.FUNCTIONS is mla.TABLE and "FUNCTIONS" in mla.__all__
LIVE = [row for row in ROWS if row.get("lane") == "main"]


def _function(name):
    namespace, short = name.split(".", 1)
    return getattr(getattr(mla, namespace), short)


# ------------------------------------------------------------------------------------------------- the module

def test_import_mojolearn_never_imports_anndata(tmp_path):
    r = child("import sys, mojolearn; print('anndata' in sys.modules)", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False"


def test_a_missing_anndata_is_refused_naming_the_extra(tmp_path):
    r = child("import sys; sys.modules['anndata'] = None\nimport mojolearn.adapters.anndata", tmp_path)
    assert r.returncode != 0
    assert "mojolearn.adapters.anndata needs anndata." in r.stderr
    assert 'pip install "mojolearn[anndata]"' in r.stderr


def test_the_front_end_uses_scipy_for_containers_only(tmp_path):
    # Andrew, 2026-11-28: the adapter may depend on SciPy (it comes with anndata), the core package never. The one
    # import is `scipy.sparse` inside `_import_anndata`, and its one use is the CSR container of `_csr`.
    text = Path(mla.__file__).read_text()
    assert text.count("import scipy") == 1 and "from scipy" not in text
    assert text.count("_sparse.") == 1 and "_sparse.csr_matrix(" in text
    r = child("import sys, mojolearn; print('scipy' in sys.modules)", tmp_path)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "False"


def test_the_table_is_well_formed():
    names = [row["name"] for row in ROWS]
    assert len(names) == len(set(names))
    packers = {"result", "attr", "attr?", "attr_T", "mask", "labels", "csr_item", "csr_result", "csr_attr", "args",
               "params", "attrs", "args1", "const", "key", "rank_genes",
               # lane audit-api (dbefe62411): phenograph and the Squidpy gr namespace
               "label_values", "csr_result_item", "result_item", "result_item?", "dict_result", "ripley_frames", "spatial_meta",
               "autocorr_frame"}
    # every packer the table describes is one this front-end packs, and the other way round
    assert set(mla.TABLE["packers"]) == packers
    for row in ROWS:
        name = row["name"]
        assert name.split(".")[0] in ("pp", "tl", "gr"), name
        # every source a row names is one the table describes (the core's plan reads it; the old module's private
        # _SOURCES / _KEYWORD_SOURCES went with the plan's move into core: the table's "sources" holds both)
        assert row["source"] in mla.TABLE["sources"], name
        assert row.get("lane") and row.get("doc", "").strip(), name
        params = [p["name"] for p in row["params"]]
        assert len(params) == len(set(params)) and "copy" in params, name
        # the parameters Scanpy also takes by position lead the list
        flags = [bool(p.get("pos")) for p in row["params"]]
        assert flags == sorted(flags, reverse=True), name
        for p in row["params"]:
            assert p.get("rule") is None or p["rule"] in mla.TABLE["rules"], (name, p["name"])
        for output in row["outputs"]:
            assert output["slot"] in ("obsm", "varm", "obsp", "obs", "var", "uns", "X"), name
            assert output["value"][0] in packers, (name, output["value"])
            for template in (output["key"], output.get("added") or ""):
                # every field a key names is a parameter of the row, or a derived
                # `_` field its source sets (gr.spatial_autocorr's `_uns_key`, anndata.py `_autocorr_inputs`)
                fields = {f for _, f, _, _ in string.Formatter().parse(template) if f and not f.startswith("_")}
                assert fields <= set(params), (name, template)
    # and the other way round, as for the packers: every source and rule the table describes is one a row uses (the
    # old test's sets were the front-end's own functions, none unused; the table's sections are their successors)
    assert {row["source"] for row in ROWS} == set(mla.TABLE["sources"])
    assert {p["rule"] for row in ROWS for p in row["params"] if p.get("rule")} == set(mla.TABLE["rules"])


def test_only_live_rows_are_exposed():
    live = sorted(row["name"] for row in LIVE)
    exposed = sorted([f"pp.{n}" for n in vars(mla.pp)] + [f"tl.{n}" for n in vars(mla.tl)]
                     + [f"gr.{n}" for n in vars(mla.gr)])
    assert exposed == live
    assert {"pp.normalize_total", "pp.log1p", "pp.highly_variable_genes", "pp.regress_out", "pp.scale", "pp.pca",
            "pp.neighbors", "pp.shared_neighbors", "pp.harmony_integrate", "tl.umap", "tl.tsne", "tl.leiden",
            "tl.louvain", "tl.rank_genes_groups", "tl.diffmap", "tl.paga", "tl.phenograph",
            "gr.spatial_neighbors", "gr.spatial_autocorr", "gr.nhood_enrichment", "gr.co_occurrence",
            "gr.ripley"} == set(live)


@pytest.mark.parametrize("row", LIVE, ids=lambda r: r["name"])
def test_live_rows_resolve(row):
    # A row goes live (lane "main") only when every keyword it passes is a parameter of the public API it calls.
    api = getattr(mojolearn, row["api"])
    accepted = inspect.signature(api).parameters
    for p in row["params"]:
        if p.get("target") is not None:
            assert p["target"] in accepted, (row["name"], p["target"])
    for keyword in row.get("fixed") or {}:
        assert keyword in accepted, (row["name"], keyword)
    if row.get("method") is not None:
        assert callable(getattr(api, row["method"])), row["name"]
    function = _function(row["name"])
    assert list(inspect.signature(function).parameters) == ["adata"] + [p["name"] for p in row["params"]]
    assert function.__doc__ and "Parameters" in function.__doc__
    assert function.__qualname__ == row["name"] and function.__module__ == mla.__name__


def test_an_unknown_keyword_is_a_type_error():
    with pytest.raises(TypeError):
        mla.pp.pca(D.adata(), zero_center=False)


def test_scanpys_positional_parameters_are_positional():
    assert list(inspect.signature(mla.pp.pca).parameters)[:2] == ["adata", "n_comps"]
    kinds = {n: p.kind for n, p in inspect.signature(mla.pp.neighbors).parameters.items()}
    assert kinds["n_pcs"] == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert kinds["use_rep"] == inspect.Parameter.KEYWORD_ONLY
    adata = D.adata()
    mla.pp.pca(adata, 4)
    assert adata.obsm["X_pca"].shape == (adata.n_obs, 4)


def test_not_an_anndata_is_refused():
    with pytest.raises(TypeError, match="anndata.AnnData"):
        mla.pp.pca(np.zeros((10, 4), np.float32))


# ------------------------------------------------------------------------------------------------- counts

def test_normalize_total_keeps_a_csr_x_and_the_estimators_bytes():
    adata = D.counts()
    x = adata.X.copy()
    mla.pp.normalize_total(adata, target_sum=1e4)
    direct = mojolearn.TotalCountNormalizer(target_sum=1e4).fit_transform(x)
    assert sp.issparse(adata.X) and adata.X.format == "csr"
    assert same_csr(adata.X, direct)


def test_log1p_writes_x_and_uns():
    adata = D.counts()
    x = adata.X.copy()
    mla.pp.log1p(adata)
    assert same_csr(adata.X, mojolearn.Log1pTransformer().fit_transform(x))
    assert adata.uns["log1p"] == {"base": None}
    mla.pp.log1p(adata, base=2)
    assert adata.uns["log1p"] == {"base": 2}


def test_highly_variable_genes_writes_a_bool_column_and_the_statistics():
    adata = D.counts()
    mla.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=10)
    direct = mojolearn.HighlyVariableGenes(flavor="seurat_v3", n_top_genes=10).fit(adata.X)
    column = adata.var["highly_variable"]
    assert column.dtype == bool
    assert same(column.to_numpy().astype(np.int32), direct.highly_variable_)
    assert same(adata.var["variances_norm"].to_numpy(), direct.variances_norm_)
    assert adata.uns["hvg"] == {"flavor": "seurat_v3"}
    assert adata.X.shape == (200, 40)


def test_highly_variable_genes_default_flavor_writes_only_its_statistics():
    # 'seurat' without batches: the statistics it makes, and no column for the ones it does not (answered empty)
    adata = D.counts()
    mla.pp.log1p(adata)
    mla.pp.highly_variable_genes(adata, n_top_genes=10)
    direct = mojolearn.HighlyVariableGenes(n_top_genes=10).fit(adata.X)
    assert same(adata.var["highly_variable"].to_numpy().astype(np.int32), direct.highly_variable_)
    assert same(adata.var["dispersions_norm"].to_numpy(), direct.dispersions_norm_)
    assert "highly_variable_nbatches" not in adata.var


def test_highly_variable_genes_per_batch():
    adata = D.counts()
    mla.pp.log1p(adata)
    mla.pp.highly_variable_genes(adata, n_top_genes=10, batch_key="batch")
    direct = mojolearn.HighlyVariableGenes(n_top_genes=10).fit(adata.X, adata.obs["batch"].cat.codes.to_numpy())
    assert same(adata.var["highly_variable"].to_numpy().astype(np.int32), direct.highly_variable_)
    assert "highly_variable_nbatches" in adata.var


def test_regress_out_uses_the_obs_columns_as_covariates():
    adata = D.adata()
    x = adata.X.copy()
    mla.pp.regress_out(adata, ["depth", "mito"])
    direct = mojolearn.RegressOut().fit_transform(x, adata.obs[["depth", "mito"]].to_numpy())
    assert same(adata.X, direct)
    with pytest.raises(ValueError, match="keys"):
        mla.pp.regress_out(D.adata())


# ------------------------------------------------------------------------------------------------- pp.scale

def test_scale_replaces_x_and_writes_mean_and_std():
    adata = D.adata()
    x = adata.X.copy()
    mla.pp.scale(adata, max_value=10)
    direct = mojolearn.ClippedStandardScaler(max_value=10)
    assert same(adata.X, direct.fit_transform(x))
    assert same(adata.var["mean"].to_numpy(), direct.mean_) and same(adata.var["std"].to_numpy(), direct.std_)


def test_scale_without_centering_on_a_layer():
    adata = D.adata()
    adata.layers["counts"] = adata.X.copy()
    x = adata.X.copy()
    mla.pp.scale(adata, zero_center=False, layer="counts")
    assert same(adata.X, x)
    assert same(adata.layers["counts"], mojolearn.ClippedStandardScaler(zero_center=False).fit_transform(x))


# ------------------------------------------------------------------------------------------------- pp.pca

def test_pca_writes_scanpys_slots_with_the_estimators_bytes():
    adata = D.adata()
    assert mla.pp.pca(adata, n_comps=5) is None
    direct = mojolearn.PCA(n_components=5, random_state=0)
    z = direct.fit_transform(adata.X)
    assert same(adata.obsm["X_pca"], z) and adata.obsm["X_pca"].dtype == np.float32
    assert adata.varm["PCs"].shape == (adata.n_vars, 5)
    assert same(np.ascontiguousarray(adata.varm["PCs"].T), direct.components_)
    assert same(adata.uns["pca"]["variance"], direct.explained_variance_)
    assert same(adata.uns["pca"]["variance_ratio"], direct.explained_variance_ratio_)
    assert adata.uns["pca"]["params"] == {"zero_center": True, "use_highly_variable": False}


def test_pca_sparse_x():
    adata = D.adata(sparse=True)
    mla.pp.pca(adata, n_comps=4)
    assert same(adata.obsm["X_pca"], mojolearn.PCA(n_components=4, random_state=0).fit_transform(adata.X))


def test_pca_float64_x_gives_float32():
    adata = D.adata(dtype=np.float64)
    mla.pp.pca(adata, n_comps=3)
    assert adata.obsm["X_pca"].dtype == np.float32
    assert same(adata.obsm["X_pca"], mojolearn.PCA(n_components=3, random_state=0).fit_transform(adata.X))


def test_pca_layer_and_key_added():
    adata = D.adata()
    adata.layers["raw"] = adata.X * 2
    mla.pp.pca(adata, n_comps=3, layer="raw", key_added="raw_pca")
    assert "X_pca" not in adata.obsm and "pca" not in adata.uns
    assert same(adata.obsm["raw_pca"], mojolearn.PCA(n_components=3, random_state=0).fit_transform(adata.layers["raw"]))
    assert adata.varm["raw_pca"].shape == (adata.n_vars, 3) and "variance" in adata.uns["raw_pca"]


def test_pca_results_survive_an_h5ad_round_trip(tmp_path):
    adata = D.adata()
    mla.pp.pca(adata, n_comps=4)
    path = tmp_path / "a.h5ad"
    adata.write_h5ad(path)
    back = anndata.read_h5ad(path)
    assert same(back.obsm["X_pca"], adata.obsm["X_pca"])
    assert np.array_equal(back.varm["PCs"], adata.varm["PCs"])
    assert same(back.uns["pca"]["variance"], adata.uns["pca"]["variance"])


# ------------------------------------------------------------------------------------------------- copy, views, backed

def test_copy_returns_a_modified_copy_and_leaves_the_object():
    adata = D.adata()
    out = mla.pp.pca(adata, n_comps=3, copy=True)
    assert isinstance(out, anndata.AnnData) and out is not adata
    assert "X_pca" in out.obsm and "X_pca" not in adata.obsm


def test_a_view_is_refused_in_place_and_accepted_with_copy():
    adata = D.adata()
    view = adata[:90]
    with pytest.raises(ValueError, match="view"):
        mla.pp.pca(view, n_comps=3)
    out = mla.pp.pca(view, n_comps=3, copy=True)
    assert out.n_obs == 90 and not out.is_view and "X_pca" in out.obsm
    assert same(out.obsm["X_pca"], mojolearn.PCA(n_components=3, random_state=0).fit_transform(adata.X[:90]))


def test_backed_mode_is_refused(tmp_path):
    path = tmp_path / "b.h5ad"
    D.adata().write_h5ad(path)
    backed = anndata.read_h5ad(path, backed="r")
    try:
        with pytest.raises(ValueError, match="to_memory"):
            mla.pp.pca(backed, n_comps=3)
        with pytest.raises(ValueError, match="to_memory"):
            mla.pp.pca(backed, n_comps=3, copy=True)
    finally:
        backed.file.close()
