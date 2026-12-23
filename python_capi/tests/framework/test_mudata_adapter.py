# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.adapters.mudata at the Python boundary: the MuData front-end runs the AnnData front-end's functions on
one modality (mod=) or, for the representation and graph functions, on the MuData object's own slots, and keeps the
cells present in every modality (pp.intersect_obs).

Ported by lane parity-tests (2026-12-09) from the old package's bindings/mojolearn/tests/test_mudata_adapter.py (lane
mudata-1, 2026-11-28; last at e8b04101e1^) onto the generated package over the C library. Its words (joint sources,
refusals, doc assembly) are the core's table (core/schema/adapters/mudata.json). The old PACKAGE_PARENT children run
the INSTALLED package here (_adapter_support.child); the extras check reads python_capi/pyproject.toml, which the
released wheels' metadata is written from (tools/ops/capi_wheel.py), where the old one read bindings/pyproject.toml.

The front-end computes nothing, so every value check compares its output with the bytes of the AnnData front-end (or
the estimator) called directly on the same buffers. Needs the `mojolearn[anndata]` extra (anndata and mudata, with
NumPy, pandas, SciPy and h5py); skipped without it. SciPy builds the sparse inputs a user holds (test inputs), never
appears in the MuData front-end."""
import inspect
from pathlib import Path

import pytest

mudata = pytest.importorskip("mudata")
anndata = pytest.importorskip("anndata")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

import _anndata_data as D  # noqa: E402
from _adapter_support import adapter, child, ml as mojolearn, same, same_csr  # noqa: E402

mla = adapter("anndata")
mlm = adapter("mudata")
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"  # python_capi/pyproject.toml


# ------------------------------------------------------------------------------------------------- the module

def test_import_mojolearn_never_imports_mudata(tmp_path):
    r = child("import sys, mojolearn; import mojolearn.adapters.anndata; print('mudata' in sys.modules)", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False"


def test_a_missing_mudata_is_refused_naming_the_extra(tmp_path):
    r = child("import sys; sys.modules['mudata'] = None\nimport mojolearn.adapters.mudata", tmp_path)
    assert r.returncode != 0
    assert "mojolearn.adapters.mudata needs mudata." in r.stderr
    assert 'pip install "mojolearn[anndata]"' in r.stderr


def test_the_anndata_front_end_works_without_mudata(tmp_path):
    # a user may install anndata by hand: adapters.anndata never imports mudata
    r = child("import sys; sys.modules['mudata'] = None\nimport numpy as np, anndata\n"
              "from mojolearn.adapters import anndata as mla\n"
              "a = anndata.AnnData(X=np.random.default_rng(0).normal(size=(40, 6)).astype(np.float32))\n"
              "mla.pp.pca(a, 3); print(a.obsm['X_pca'].shape)", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "(40, 3)"


def test_the_front_end_never_imports_scipy():
    text = Path(mlm.__file__).read_text()
    assert "import scipy" not in text and "from scipy" not in text


def test_one_extra_installs_both_front_ends():
    tomllib = pytest.importorskip("tomllib")
    if not PYPROJECT.is_file():
        pytest.skip("source tree only: python_capi/pyproject.toml is not installed with the wheel")
    extras = tomllib.loads(PYPROJECT.read_text())["project"]["optional-dependencies"]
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
        mlm.pp.pca(D.mdata().mod["rna"], mod="rna")
    with pytest.raises(TypeError, match="mudata.MuData"):
        mlm.tl.leiden(np.zeros((4, 4), np.float32))


def test_an_unknown_modality_names_the_modalities():
    with pytest.raises(ValueError, match="'rna', 'prot'"):
        mlm.pp.pca(D.mdata(), mod="atac")


def test_a_matrix_function_needs_mod():
    with pytest.raises(ValueError, match="mod="):
        mlm.pp.pca(D.mdata(), n_comps=4)
    with pytest.raises(ValueError, match="mod="):
        mlm.tl.rank_genes_groups(D.mdata(), "group")


# ------------------------------------------------------------------------------------------------- one modality

def test_pca_on_a_modality_is_the_anndata_front_end_on_it():
    mdata = D.mdata()
    reference = mdata.mod["rna"].copy()
    assert mlm.pp.pca(mdata, 4, mod="rna") is None
    mla.pp.pca(reference, 4)
    rna = mdata.mod["rna"]
    assert same(rna.obsm["X_pca"], reference.obsm["X_pca"])
    assert same(rna.varm["PCs"], reference.varm["PCs"])
    assert same(rna.uns["pca"]["variance"], reference.uns["pca"]["variance"])
    assert "X_pca" not in mdata.mod["prot"].obsm


def test_counts_hvg_and_scale_on_a_modality():
    mdata = D.mdata()
    reference = mdata.mod["rna"].copy()
    mlm.pp.normalize_total(mdata, mod="rna", target_sum=1e4)
    mlm.pp.log1p(mdata, mod="rna")
    mlm.pp.highly_variable_genes(mdata, mod="rna", n_top_genes=10)
    mla.pp.normalize_total(reference, target_sum=1e4)
    mla.pp.log1p(reference)
    mla.pp.highly_variable_genes(reference, n_top_genes=10)
    rna = mdata.mod["rna"]
    assert rna.X.format == "csr" and same_csr(rna.X, reference.X)
    assert rna.var["highly_variable"].dtype == bool
    assert same(rna.var["highly_variable"].to_numpy(), reference.var["highly_variable"].to_numpy())
    mlm.pp.scale(mdata, mod="prot", max_value=10)
    prot = D.mdata().mod["prot"]
    mla.pp.scale(prot, max_value=10)
    assert same(mdata.mod["prot"].X, prot.X)


def test_neighbors_and_leiden_on_a_modality():
    mdata = D.mdata()
    reference = mdata.mod["rna"].copy()
    mlm.pp.pca(mdata, 5, mod="rna")
    mlm.pp.neighbors(mdata, 10, mod="rna")
    mlm.tl.leiden(mdata, mod="rna")
    mla.pp.pca(reference, 5)
    mla.pp.neighbors(reference, 10)
    mla.tl.leiden(reference)
    rna = mdata.mod["rna"]
    assert same_csr(rna.obsp["connectivities"], reference.obsp["connectivities"])
    assert same(rna.obs["leiden"].cat.codes.to_numpy(), reference.obs["leiden"].cat.codes.to_numpy())
    assert list(rna.obs["leiden"].cat.categories) == list(reference.obs["leiden"].cat.categories)
    assert "connectivities" not in mdata.obsp


def test_neighbors_on_a_dense_modality():
    mdata = D.mdata()
    reference = mdata.mod["prot"].copy()
    mlm.pp.neighbors(mdata, 10, mod="prot", use_rep="X")
    mla.pp.neighbors(reference, 10, use_rep="X")
    assert same_csr(mdata.mod["prot"].obsp["connectivities"], reference.obsp["connectivities"])


def test_rank_genes_groups_on_a_modality():
    mdata = D.mdata()
    reference = mdata.mod["prot"].copy()
    mlm.tl.rank_genes_groups(mdata, "group", mod="prot")
    mla.tl.rank_genes_groups(reference, "group")
    ours, theirs = mdata.mod["prot"].uns["rank_genes_groups"], reference.uns["rank_genes_groups"]
    assert ours["scores"].dtype.names == theirs["scores"].dtype.names
    assert same(ours["scores"]["0"], theirs["scores"]["0"])


def test_copy_returns_a_modified_copy_and_leaves_mdata():
    mdata = D.mdata()
    out = mlm.pp.pca(mdata, 3, mod="rna", copy=True)
    assert isinstance(out, mudata.MuData) and out is not mdata
    assert "X_pca" in out.mod["rna"].obsm and "X_pca" not in mdata.mod["rna"].obsm


def test_a_view_is_refused_in_place_and_accepted_with_copy():
    view = D.mdata()[:90]
    with pytest.raises(ValueError, match="view"):
        mlm.pp.pca(view, 3, mod="prot")
    out = mlm.pp.pca(view, 3, mod="prot", copy=True)
    assert out.mod["prot"].obsm["X_pca"].shape == (90, 3)


# ------------------------------------------------------------------------------------------------- the joint slots

def test_joint_neighbors_need_a_named_representation():
    with pytest.raises(ValueError, match="weighted nearest neighbours"):
        mlm.pp.neighbors(D.mdata())


def test_joint_neighbors_of_a_joint_embedding_and_leiden_of_the_joint_graph():
    mdata = D.mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    result = mojolearn.neighbors_graph(mdata.obsm["X_joint"], 10)
    distances, connectivities = result[0], result[1]
    graph = mdata.obsp["connectivities"]
    assert sp.issparse(graph) and graph.format == "csr"
    assert graph.shape == (mdata.n_obs, mdata.n_obs)
    assert same_csr(graph, connectivities) and same_csr(mdata.obsp["distances"], distances)
    assert mdata.uns["neighbors"]["params"]["use_rep"] == "X_joint"
    mlm.tl.leiden(mdata)
    labels = mojolearn.Leiden(label_order="size").fit(graph).labels_
    assert same(mdata.obs["leiden"].cat.codes.to_numpy().astype(np.int32), labels)
    assert "leiden" not in mdata.mod["rna"].obs and "leiden" not in mdata.mod["prot"].obs


def test_joint_clustering_without_a_joint_graph_names_the_multiplex_gap():
    with pytest.raises(ValueError, match="multiplex"):
        mlm.tl.leiden(D.mdata())
    with pytest.raises(ValueError, match="multiplex"):
        mlm.tl.louvain(D.mdata())


def test_joint_umap_lays_out_the_joint_graph():
    mdata = D.mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.tl.umap(mdata, maxiter=30)
    z = mojolearn.UMAP(n_neighbors=10, metric="euclidean", n_epochs=30, min_dist=0.5).fit_transform(
        None, graph=mdata.obsp["connectivities"])
    assert same(mdata.obsm["X_umap"], z)


def test_joint_umap_takes_the_representation_pp_neighbors_recorded():
    # no joint graph stored: UMAP builds its own from the recorded representation
    mdata = D.mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    del mdata.obsp["connectivities"]
    mlm.tl.umap(mdata, maxiter=30)
    z = mojolearn.UMAP(n_neighbors=10, metric="euclidean", n_epochs=30, min_dist=0.5).fit_transform(
        mdata.obsm["X_joint"])
    assert same(mdata.obsm["X_umap"], z)


def test_joint_umap_without_a_graph_or_a_representation_names_the_gap():
    mdata = D.mdata()
    mdata.uns["neighbors"] = {"params": {"n_neighbors": 10, "metric": "euclidean"}}  # as a joint graph records it
    with pytest.raises(ValueError, match="joint graph in mdata.obsp"):
        mlm.tl.umap(mdata)


def test_joint_tsne_harmony_and_paga():
    mdata = D.mdata()
    mlm.tl.tsne(mdata, use_rep="X_joint", perplexity=15.0)
    z = mojolearn.TSNE(perplexity=15.0, learning_rate=1000.0).fit_transform(mdata.obsm["X_joint"])
    assert same(mdata.obsm["X_tsne"], z)
    mlm.pp.harmony_integrate(mdata, "group", basis="X_joint", adjusted_basis="X_joint_harmony")
    direct = mojolearn.Harmony(random_state=0).fit_transform(mdata.obsm["X_joint"],
                                                             mdata.obs["group"].cat.codes.to_numpy())
    assert same(mdata.obsm["X_joint_harmony"], direct)
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.tl.paga(mdata, "group")
    assert mdata.uns["paga"]["connectivities"].format == "csr" and "group_sizes" in mdata.uns


def test_joint_shared_neighbors_of_the_joint_distances_graph():
    # the joint `knn` read and a CSR result written into mdata.obsp
    mdata = D.mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.pp.shared_neighbors(mdata)
    graph = mdata.obsp["snn"]
    assert sp.issparse(graph) and graph.format == "csr"
    assert same_csr(graph, mojolearn.shared_neighbors_graph(mdata.obsp["distances"]))


def test_joint_diffmap_of_the_joint_graph():
    mdata = D.mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.tl.diffmap(mdata, n_comps=5)
    direct = mojolearn.DiffusionMap(n_comps=5).fit(mdata.obsp["connectivities"])
    assert same(mdata.obsm["X_diffmap"], direct.embedding_)
    assert same(mdata.uns["diffmap_evals"], direct.eigenvalues_)


def test_joint_louvain_of_the_joint_graph_unweighted():
    # the joint `graph` read and its unweighted `structure` (every edge weight 1, Scanpy's default for louvain)
    mdata = D.mdata()
    mlm.pp.neighbors(mdata, 10, use_rep="X_joint")
    mlm.tl.louvain(mdata)
    g = mdata.obsp["connectivities"]
    labels = mojolearn.Louvain(label_order="size").fit((g.indptr, g.indices, g.shape[0])).labels_
    assert same(mdata.obs["louvain"].cat.codes.to_numpy().astype(np.int32), labels)
    assert "louvain" not in mdata.mod["rna"].obs and "louvain" not in mdata.mod["prot"].obs


def test_joint_harmony_of_two_obs_keys():
    # a list of keys on the joint obs: one covariate column per key, in the order named
    mdata = D.mdata()
    mdata.obs["half"] = pd.Categorical((np.arange(mdata.n_obs) % 2).astype(str))
    mlm.pp.harmony_integrate(mdata, ["group", "half"], basis="X_joint", adjusted_basis="X_two",
                             theta=[2.0, 1.0], lamb=[1.0, 1.0])
    covariates = np.column_stack([mdata.obs["group"].cat.codes.to_numpy(),
                                  mdata.obs["half"].cat.codes.to_numpy()]).astype(np.float64)
    direct = mojolearn.Harmony(theta=[2.0, 1.0], lamb=[1.0, 1.0], random_state=0).fit_transform(
        mdata.obsm["X_joint"], covariates)
    assert same(mdata.obsm["X_two"], direct)


def test_joint_phenograph_of_a_joint_embedding():
    # the joint `rep` read and a CSR attribute written into mdata.obsp
    mdata = D.mdata()
    mlm.tl.phenograph(mdata, k=10, min_cluster_size=5, use_rep="X_joint")
    direct = mojolearn.PhenoGraph(k=10, min_cluster_size=5).fit(mdata.obsm["X_joint"])
    assert same(mdata.obs["pheno_louvain"].to_numpy().astype(np.int32), np.asarray(direct.labels_))
    assert mdata.obsp["pheno_jaccard_ig"].format == "csr" and "pheno_jaccard_q" in mdata.uns


# ------------------------------------------------------------------------------------------------- intersect_obs

def test_intersect_obs_keeps_the_common_cells_in_each_modality_order():
    rna = D.mdata().mod["rna"][10:].copy()             # c10 ... c119
    prot = D.mdata().mod["prot"][:100].copy()          # c0 ... c99
    prot = prot[prot.obs_names[::-1]].copy()           # in reverse order
    mdata = mudata.MuData({"rna": rna, "prot": prot})
    held = mdata.mod["rna"]
    assert mlm.pp.intersect_obs(mdata) is None
    assert list(mdata.mod["rna"].obs_names) == [f"c{i}" for i in range(10, 100)]
    assert list(mdata.mod["prot"].obs_names) == [f"c{i}" for i in range(99, 9, -1)]
    assert mdata.mod["rna"] is held and mdata.n_obs == 90
    assert mdata.mod["rna"].X.shape == (90, 30)


def test_intersect_obs_reads_an_index_of_numbers_as_its_texts(monkeypatch):
    # (lane w711a) cells 3, 1, 2 as numbers beside '1', '3', '4' as texts: 3 and 1 are in both, as NumPy's intersect1d,
    # which muon uses, reads them; an index mixing texts and numbers is refused, as it is there
    held = {"rna": anndata.AnnData(np.zeros((3, 1), np.float32)), "prot": anndata.AnnData(np.zeros((3, 1), np.float32))}
    held["rna"].obs_names = pd.Index([3, 1, 2])
    held["prot"].obs_names = pd.Index(["1", "3", "4"])

    class Joint:
        mod = held

        def update_obs(self):
            pass

    monkeypatch.setattr(mlm, "_admit", lambda mdata, copy: mdata)
    mlm.pp.intersect_obs(Joint())
    assert [str(n) for n in held["rna"].obs_names] == ["3", "1"] and list(held["prot"].obs_names) == ["1", "3"]
    held["rna"].obs_names = pd.Index([3, "1"], dtype=object)
    with pytest.raises((TypeError, ValueError)):
        mlm.pp.intersect_obs(Joint())


def test_intersect_obs_refuses_a_view():
    with pytest.raises(ValueError, match="view"):
        mlm.pp.intersect_obs(D.mdata()[:50])
