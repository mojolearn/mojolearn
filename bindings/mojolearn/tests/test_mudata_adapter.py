# SPDX-License-Identifier: Apache-2.0
"""mojolearn.adapters.mudata at the Python boundary (lane mudata-1, 2026-11-28): the MuData front-end runs the AnnData
front-end's functions on one modality (mod=) or, for the representation and graph functions, on the MuData object's
own slots, and keeps the cells present in every modality (pp.intersect_obs).

The front-end computes nothing, so every value check compares its output with the bytes of the AnnData front-end (or
the estimator) called directly on the same buffers. Needs the `mojolearn[anndata]` extra (anndata and mudata, with
NumPy, pandas, SciPy and h5py); skipped without it. SciPy appears here only to build the sparse inputs a user holds
(test fixtures), never in the MuData front-end."""
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

mudata = pytest.importorskip("mudata")
anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

import mojolearn  # noqa: E402
from mojolearn.adapters import anndata as mla  # noqa: E402
from mojolearn.adapters import mudata as mlm  # noqa: E402

PACKAGE_PARENT = str(Path(mojolearn.__file__).resolve().parents[1])
REPO = Path(__file__).resolve().parents[3]
ADAPTER = Path(mlm.__file__)


def _mdata(n=120, seed=0):
    # Two modalities over the same cells: RNA counts in a CSR X (three groups of cells) and dense protein counts,
    # with a categorical obs column on each and a joint embedding in mdata.obsm.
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
    mdata = mudata.MuData({"rna": rna, "prot": prot})
    mdata.obsm["X_joint"] = (rng.normal(0, 4, (3, 6))[group] + rng.normal(0, 1, (n, 6))).astype(np.float32)
    mdata.obs["group"] = pd.Categorical(group.astype(str))
    return mdata


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _same_csr(a, b):
    return (tuple(a.shape) == tuple(b.shape) and _same(a.indptr.astype(np.int64), b.indptr.astype(np.int64))
            and _same(a.indices.astype(np.int64), b.indices.astype(np.int64)) and _same(a.data, b.data))


def _child(code):
    env = dict(os.environ, PYTHONPATH=PACKAGE_PARENT)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)


# ------------------------------------------------------------------------------------------------- the module

def test_import_mojolearn_never_imports_mudata():
    r = _child("import sys, mojolearn; import mojolearn.adapters.anndata; print('mudata' in sys.modules)")
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False"


def test_a_missing_mudata_is_refused_naming_the_extra():
    r = _child("import sys; sys.modules['mudata'] = None\nimport mojolearn.adapters.mudata")
    assert r.returncode != 0
    assert "mojolearn.adapters.mudata needs mudata." in r.stderr
    assert 'pip install "mojolearn[anndata]"' in r.stderr


def test_the_anndata_front_end_works_without_mudata():
    # a user may install anndata by hand: adapters.anndata never imports mudata
    r = _child("import sys; sys.modules['mudata'] = None\nimport numpy as np, anndata\n"
               "from mojolearn.adapters import anndata as mla\n"
               "a = anndata.AnnData(X=np.random.default_rng(0).normal(size=(40, 6)).astype(np.float32))\n"
               "mla.pp.pca(a, 3); print(a.obsm['X_pca'].shape)")
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "(40, 3)"


def test_the_front_end_never_imports_scipy():
    text = ADAPTER.read_text()
    assert "import scipy" not in text and "from scipy" not in text


def test_one_extra_installs_both_front_ends():
    tomllib = pytest.importorskip("tomllib")
    extras = tomllib.loads((REPO / "bindings/pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert extras["anndata"] == ["anndata>=0.10", "mudata>=0.2"]
    assert "mudata" not in extras


def test_every_anndata_function_is_here_with_mod():
    assert sorted(vars(mlm.pp)) == sorted(list(vars(mla.pp)) + ["intersect_obs"])
    assert sorted(vars(mlm.tl)) == sorted(vars(mla.tl))
    for prefix in ("pp", "tl"):
        for name, theirs in vars(getattr(mla, prefix)).items():
            ours = getattr(getattr(mlm, prefix), name)
            params = list(inspect.signature(theirs).parameters.values())[1:]
            first = next(i for i, p in enumerate(params) if p.kind is p.KEYWORD_ONLY)
            expected = ["mdata"] + [p.name for p in params[:first]] + ["mod"] + [p.name for p in params[first:]]
            assert list(inspect.signature(ours).parameters) == expected, name
            assert inspect.signature(ours).parameters["mod"].kind is inspect.Parameter.KEYWORD_ONLY
            assert ours.__qualname__ == f"{prefix}.{name}" and ours.__module__ == mlm.__name__
            assert "mdata : MuData" in ours.__doc__ and "\nmod : str" in ours.__doc__, name
            assert "adata : AnnData" not in ours.__doc__, name


def test_not_a_mudata_is_refused():
    with pytest.raises(TypeError, match="mudata.MuData"):
        mlm.pp.pca(_mdata().mod["rna"], mod="rna")
    with pytest.raises(TypeError, match="mudata.MuData"):
        mlm.tl.leiden(np.zeros((4, 4), np.float32))


def test_an_unknown_modality_names_the_modalities():
    with pytest.raises(ValueError, match="'rna', 'prot'"):
        mlm.pp.pca(_mdata(), mod="atac")


def test_a_matrix_function_needs_mod():
    with pytest.raises(ValueError, match="mod="):
        mlm.pp.pca(_mdata(), n_comps=4)
    with pytest.raises(ValueError, match="mod="):
        mlm.tl.rank_genes_groups(_mdata(), "group")


# ------------------------------------------------------------------------------------------------- one modality

def test_pca_on_a_modality_is_the_anndata_front_end_on_it():
    mdata = _mdata()
    reference = mdata.mod["rna"].copy()
    assert mlm.pp.pca(mdata, 4, mod="rna") is None
    mla.pp.pca(reference, 4)
    rna = mdata.mod["rna"]
    assert _same(rna.obsm["X_pca"], reference.obsm["X_pca"])
    assert _same(rna.varm["PCs"], reference.varm["PCs"])
    assert _same(rna.uns["pca"]["variance"], reference.uns["pca"]["variance"])
    assert "X_pca" not in mdata.mod["prot"].obsm


def test_counts_hvg_and_scale_on_a_modality():
    mdata = _mdata()
    reference = mdata.mod["rna"].copy()
    mlm.pp.normalize_total(mdata, mod="rna", target_sum=1e4)
    mlm.pp.log1p(mdata, mod="rna")
    mlm.pp.highly_variable_genes(mdata, mod="rna", n_top_genes=10)
    mla.pp.normalize_total(reference, target_sum=1e4)
    mla.pp.log1p(reference)
    mla.pp.highly_variable_genes(reference, n_top_genes=10)
    rna = mdata.mod["rna"]
    assert rna.X.format == "csr" and _same_csr(rna.X, reference.X)
    assert rna.var["highly_variable"].dtype == bool
    assert _same(rna.var["highly_variable"].to_numpy(), reference.var["highly_variable"].to_numpy())
    mlm.pp.scale(mdata, mod="prot", max_value=10)
    prot = _mdata().mod["prot"]
    mla.pp.scale(prot, max_value=10)
    assert _same(mdata.mod["prot"].X, prot.X)


def test_neighbors_and_leiden_on_a_modality():
    mdata = _mdata()
    reference = mdata.mod["rna"].copy()
    mlm.pp.pca(mdata, 5, mod="rna")
    mlm.pp.neighbors(mdata, 10, mod="rna")
    mlm.tl.leiden(mdata, mod="rna")
    mla.pp.pca(reference, 5)
    mla.pp.neighbors(reference, 10)
    mla.tl.leiden(reference)
    rna = mdata.mod["rna"]
    assert _same_csr(rna.obsp["connectivities"], reference.obsp["connectivities"])
    assert _same(rna.obs["leiden"].cat.codes.to_numpy(), reference.obs["leiden"].cat.codes.to_numpy())
    assert list(rna.obs["leiden"].cat.categories) == list(reference.obs["leiden"].cat.categories)
    assert "connectivities" not in mdata.obsp


def test_neighbors_on_a_dense_modality():
    mdata = _mdata()
    reference = mdata.mod["prot"].copy()
    mlm.pp.neighbors(mdata, 10, mod="prot", use_rep="X")
    mla.pp.neighbors(reference, 10, use_rep="X")
    assert _same_csr(mdata.mod["prot"].obsp["connectivities"], reference.obsp["connectivities"])


def test_rank_genes_groups_on_a_modality():
    mdata = _mdata()
    reference = mdata.mod["prot"].copy()
    mlm.tl.rank_genes_groups(mdata, "group", mod="prot")
    mla.tl.rank_genes_groups(reference, "group")
    ours, theirs = mdata.mod["prot"].uns["rank_genes_groups"], reference.uns["rank_genes_groups"]
    assert ours["scores"].dtype.names == theirs["scores"].dtype.names
    assert _same(ours["scores"]["0"], theirs["scores"]["0"])


def test_copy_returns_a_modified_copy_and_leaves_mdata():
    mdata = _mdata()
    out = mlm.pp.pca(mdata, 3, mod="rna", copy=True)
    assert isinstance(out, mudata.MuData) and out is not mdata
    assert "X_pca" in out.mod["rna"].obsm and "X_pca" not in mdata.mod["rna"].obsm


def test_a_view_is_refused_in_place_and_accepted_with_copy():
    view = _mdata()[:90]
    with pytest.raises(ValueError, match="view"):
        mlm.pp.pca(view, 3, mod="prot")
    out = mlm.pp.pca(view, 3, mod="prot", copy=True)
    assert out.mod["prot"].obsm["X_pca"].shape == (90, 3)


# ------------------------------------------------------------------------------------------------- the joint slots

def test_joint_neighbors_need_a_named_representation():
    with pytest.raises(ValueError, match="weighted nearest neighbours"):
        mlm.pp.neighbors(_mdata())


def test_joint_neighbors_of_a_joint_embedding_and_leiden_of_the_joint_graph():
    mdata = _mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    distances, connectivities = mojolearn.neighbors_graph(mdata.obsm["X_joint"], 10)
    graph = mdata.obsp["connectivities"]
    assert sp.issparse(graph) and graph.format == "csr"
    assert graph.shape == (mdata.n_obs, mdata.n_obs)
    assert _same(graph.data, connectivities[2]) and _same(mdata.obsp["distances"].data, distances[2])
    assert mdata.uns["neighbors"]["params"]["use_rep"] == "X_joint"
    mlm.tl.leiden(mdata)
    labels = mojolearn.Leiden(label_order="size").fit(graph).labels_
    assert _same(mdata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)
    assert "leiden" not in mdata.mod["rna"].obs and "leiden" not in mdata.mod["prot"].obs


def test_joint_clustering_without_a_joint_graph_names_the_multiplex_gap():
    with pytest.raises(ValueError, match="multiplex"):
        mlm.tl.leiden(_mdata())
    with pytest.raises(ValueError, match="multiplex"):
        mlm.tl.louvain(_mdata())


def test_joint_umap_lays_out_the_joint_graph():
    mdata = _mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.tl.umap(mdata, maxiter=30)
    z = mojolearn.UMAP(n_neighbors=10, metric="euclidean", n_epochs=30, min_dist=0.5).fit_transform(
        None, graph=mdata.obsp["connectivities"])
    assert _same(mdata.obsm["X_umap"], z)


def test_joint_umap_takes_the_representation_pp_neighbors_recorded():
    # no joint graph stored: UMAP builds its own from the recorded representation
    mdata = _mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    del mdata.obsp["connectivities"]
    mlm.tl.umap(mdata, maxiter=30)
    z = mojolearn.UMAP(n_neighbors=10, metric="euclidean", n_epochs=30, min_dist=0.5).fit_transform(
        mdata.obsm["X_joint"])
    assert _same(mdata.obsm["X_umap"], z)


def test_joint_umap_without_a_graph_or_a_representation_names_the_gap():
    mdata = _mdata()
    mdata.uns["neighbors"] = {"params": {"n_neighbors": 10, "metric": "euclidean"}}  # as a joint graph records it
    with pytest.raises(ValueError, match="joint graph in mdata.obsp"):
        mlm.tl.umap(mdata)


def test_joint_tsne_harmony_and_paga():
    mdata = _mdata()
    mlm.tl.tsne(mdata, use_rep="X_joint", perplexity=15.0)
    z = mojolearn.TSNE(perplexity=15.0, learning_rate=1000.0).fit_transform(mdata.obsm["X_joint"])
    assert _same(mdata.obsm["X_tsne"], z)
    mlm.pp.harmony_integrate(mdata, "group", basis="X_joint", adjusted_basis="X_joint_harmony")
    direct = mojolearn.Harmony(random_state=0).fit_transform(mdata.obsm["X_joint"],
                                                             mdata.obs["group"].cat.codes.to_numpy())
    assert _same(mdata.obsm["X_joint_harmony"], direct)
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.tl.paga(mdata, "group")
    assert mdata.uns["paga"]["connectivities"].format == "csr" and "group_sizes" in mdata.uns


# ------------------------------------------------------------------------------------------------- intersect_obs

def test_intersect_obs_keeps_the_common_cells_in_each_modality_order():
    rna = _mdata().mod["rna"][10:].copy()             # c10 ... c119
    prot = _mdata().mod["prot"][:100].copy()          # c0 ... c99
    prot = prot[prot.obs_names[::-1]].copy()          # in reverse order
    mdata = mudata.MuData({"rna": rna, "prot": prot})
    held = mdata.mod["rna"]
    assert mlm.pp.intersect_obs(mdata) is None
    assert list(mdata.mod["rna"].obs_names) == [f"c{i}" for i in range(10, 100)]
    assert list(mdata.mod["prot"].obs_names) == [f"c{i}" for i in range(99, 9, -1)]
    assert mdata.mod["rna"] is held and mdata.n_obs == 90
    assert mdata.mod["rna"].X.shape == (90, 30)


def test_intersect_obs_refuses_a_view():
    with pytest.raises(ValueError, match="view"):
        mlm.pp.intersect_obs(_mdata()[:50])
