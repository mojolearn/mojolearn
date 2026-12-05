# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# Engineering notes (lanes sc-anndata-1 and sc-anndata-2, 2026-11-28; Andrew: "a Scanpy user should be able to pass
# their AnnData and get results where Scanpy puts them", and "ok please include the anndata wrapper").
#
# WHAT THIS IS. A front-end in the sense of AGENTS.md "Framework adapters are the same API in another format": it
# computes nothing. Each function UNPACKS buffers from the AnnData object (X or a layer, an obsm array, an obsp
# graph, obs category codes or columns), makes ONE call of a public Mojolearn estimator or function, and PACKS the
# returned arrays into the slots Scanpy writes. No arithmetic on data, no loop or comprehension over values, no
# NumPy math. NumPy is used only for zero-copy views (`numpy.asarray` of a returned `Array`, a transpose view, a
# column slice of an obsm array), for the record arrays of `rank_genes_groups` (a layout of the kernel's finished
# rows, gene names gathered by the kernel's indices) and for one dtype conversion (the 0/1 int32 vector of
# HighlyVariableGenes as the bool column Scanpy stores, `_pack` "mask"); pandas only to wrap returned codes as a
# categorical. The loops below run over the table's rows, parameters, output slots, the AnnData object's slots and
# the four statistics of `rank_genes_groups` (model structure), never over data.
#
# SPARSE RESULTS AND SCIPY (Andrew, 2026-11-28: "i don't care about adapter having dependencies only the main
# mojolearn package should not"). This module, and only this module, imports `scipy.sparse` (installed with anndata)
# to build containers; it calls no SciPy computation (no products, sums, format conversions, stats, linalg or
# csgraph). A sparse input (X, a layer, an obsp graph) is handed to the estimator as it is; the estimators' own doors
# read its `indptr`, `indices`, `data` and `shape` natively. A graph RESULT (pp.neighbors, pp.shared_neighbors,
# tl.paga) is stored in the container AnnData accepts: `_csr` wraps the three finished buffers in a
# `scipy.sparse.csr_matrix`. No core module imports this one, so the base package stays free of SciPy.
#
# ONE TABLE. `FUNCTIONS` maps each Scanpy-named function to its estimator, its input slots, its parameters (Scanpy
# names, mapped onto the estimator's keywords), constant keywords (`fixed`) and its output slots; `pp` and `tl` are
# generated from it. A new estimator is one row. A row whose `lane` is not "main" names the lane that owns its API
# and is not exposed until its lane is "main" (the boundary test `test_anndata_adapter.py::test_live_rows_resolve`
# checks every keyword against the estimator's signature).
#
# QUALIFICATION. Like the Torch and MAX adapters: no identity lanes, verifier rows or sabotage arms of its own (the
# estimators' lanes are the identity evidence). Its tests are Python boundary tests
# (bindings/mojolearn/tests/test_anndata_adapter.py) and the installed-wheel smoke phase `anndata` of
# tools/adapter_wheel_smoke.py (tools/check_anndata_adapter.py). Nothing in the package imports this module except
# the MuData front-end (adapters/mudata.py, itself opt-in), and `python -m mojolearn verify` (`_families.load_all`)
# does not load either.
"""Run Mojolearn on AnnData objects, with Scanpy's function and slot names.

``mojolearn.adapters.anndata`` gives an :class:`anndata.AnnData` the same
Mojolearn estimators the rest of the library offers, called the way Scanpy
calls its own functions: ``pp.normalize_total(adata)``, ``pp.pca(adata)``,
``pp.neighbors(adata)``, ``tl.leiden(adata)``, ``tl.umap(adata)``, and
the spatial functions the way Squidpy calls them:
``gr.spatial_neighbors(adata)``, ``gr.nhood_enrichment(adata, "cluster")``. Each
function reads its input from the AnnData object (``X``, a ``layer``, an
``obsm`` representation, an ``obsp`` graph or ``obs`` columns), runs one
Mojolearn estimator, and writes the results where Scanpy writes them
(``obsm['X_pca']``, ``obsp['connectivities']``, ``obs['leiden']``,
``uns['rank_genes_groups']`` and so on).

Reading and writing ``.h5ad`` files is anndata's own job::

    import anndata
    from mojolearn.adapters.anndata import pp, tl

    adata = anndata.read_h5ad("pbmc3k.h5ad")
    pp.pca(adata, n_comps=50)
    tl.umap(adata, n_neighbors=15)
    adata.write_h5ad("pbmc3k_mojolearn.h5ad")

The functions modify ``adata`` in place and return None; with ``copy=True``
they work on a copy and return it. A view (``adata[mask]``) is accepted with
``copy=True``; to modify it in place, make it an object of its own first
(``adata = adata[mask].copy()``). An object opened in backed mode is refused:
load it with ``adata.to_memory()``.

Computation is float32, as everywhere in Mojolearn: a float64 matrix is
converted once by the estimator, and results are float32.

Importing ``mojolearn`` never imports anndata. This module needs it, and
refuses with an install hint when it is missing
(``pip install "mojolearn[anndata]"``). Scanpy is not needed.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
"""
import inspect as _inspect
from collections import namedtuple as _namedtuple
from types import SimpleNamespace as _Namespace

from .._optional_numpy import require_numpy as _require_numpy

__all__ = ["pp", "tl", "gr", "FUNCTIONS"]


def _import_anndata():
    try:
        import anndata
    except ImportError as exc:
        from .._optional import refuse_missing as _refuse_missing
        _refuse_missing(exc, "anndata", feature="mojolearn.adapters.anndata", package="anndata", extra="anndata")
    import pandas  # an anndata dependency: present whenever anndata imports
    import scipy.sparse  # an anndata dependency: the CSR container of graph results only (`_csr`)
    return anndata, pandas, scipy.sparse


_anndata, _pandas, _sparse = _import_anndata()
_np = _require_numpy("mojolearn.adapters.anndata")

import mojolearn as _ml  # noqa: E402  (after the refusal above, so a missing anndata is named first)

#: One parameter of a function: its Scanpy name and default, the keyword of the estimator (or function) it is
#: passed to (None: the front-end itself reads it, such as `layer`, `use_rep`, `key_added`, `copy`), `inherit`:
#: True for a parameter that, when None, takes the value `pp.neighbors` recorded in `uns[neighbors_key]['params']`
#: (as Scanpy's `tl.umap` reads its neighbor settings), and is left out of the estimator call when neither gives one
#: (the estimator's own default applies), and `admit`: a function (adata, args, value) -> the value the estimator
#: takes, for a value named by the AnnData object (an obs category name given as its code), or None; `pos`: True for
#: a parameter Scanpy also takes by position after `adata` (`pp.regress_out(adata, keys)`); such parameters lead the
#: row's list.
P = _namedtuple("P", "name default target inherit admit pos", defaults=(None, False, None, False))

#: One output: the AnnData slot ('obsm', 'varm', 'obsp', 'obs', 'var', 'uns', or 'X' for the matrix the input was
#: read from: X or `layer`), its key (a format string over the call's arguments; 'uns' keys are paths 'a/b'), the
#: key used when `key_added` is given (None: the same key), and the value: a pair (packer, argument) of `_pack`.
O = _namedtuple("O", "slot key added value")

#: One function: `name` 'pp.<f>' or 'tl.<f>'; `api` the public Mojolearn name; `method` the estimator method to
#: call (None: `api` is a function); `source` the input form (_SOURCES); `params`, `outputs`; `lane` "main" when
#: the API is in this package (the row is exposed), otherwise the lane that owns it (not exposed); `doc` the
#: function's docstring; `fixed` constant keywords of the estimator (Scanpy's behaviour where it is an option of
#: ours, such as numbering clusters by size).
Row = _namedtuple("Row", "name api method source params outputs lane doc fixed", defaults=(None,))

_COPY = P("copy", False)
_LAYER = P("layer", None)
_KEY_ADDED = P("key_added", None)
_NEIGHBORS_KEY = P("neighbors_key", None)
_ADJACENCY = P("adjacency", None)
#: Scanpy numbers clusters from the largest (label 0) down: the community estimators' `label_order="size"`.
_BY_SIZE = {"label_order": "size"}


def _reference_code(adata, args, value):
    """`reference` of rank_genes_groups: 'rest', or a category of obs[groupby] given as its code (the groups are
    passed as codes)."""
    if value == "rest":
        return value
    categories = adata.obs[args["groupby"]].cat.categories
    if value not in categories:
        raise ValueError(f"reference {value!r} is not a category of adata.obs[{args['groupby']!r}]")
    return int(categories.get_loc(value))


def _groups_codes(adata, args, value):
    """`groups` of rank_genes_groups: 'all', or categories of obs[groupby] given as their codes (as `reference`)."""
    if isinstance(value, str) and value == "all":
        return value
    if isinstance(value, str):
        value = [value]
    return [_reference_code(adata, args, v) for v in value]  # over the named groups (admission)


def _library_codes(adata, args, value):
    """`library_key` of gr.nhood_enrichment: the codes of that categorical obs column."""
    return _codes(adata, value)


def _objective_function(adata, args, value):
    """`objective_function` of tl.leiden, or Scanpy's `partition_type` (Leiden takes the leidenalg names too).
    api-gaps-sc: Scanpy's `flavor` ('leidenalg' or None, the default, or 'igraph', which refuses a partition_type
    and a directed graph as Scanpy does: scanpy tools/_leiden.py:218-228) and `restrict_to` (refused by name)."""
    flavor = args.get("flavor")
    if flavor not in (None, "leidenalg", "igraph"):
        raise ValueError(f"flavor must be None, 'leidenalg' or 'igraph', got {flavor!r}")
    if flavor == "igraph" and args.get("partition_type") is not None:
        raise ValueError("Do not pass in partition_type argument when using igraph.")
    if flavor == "igraph" and args.get("directed"):
        raise ValueError("Cannot use igraph's leiden implementation with a directed graph.")
    if args.get("restrict_to") is not None:
        raise ValueError("restrict_to (clustering a subset of the categories) is not offered; subset the cells "
                         "and run tl.leiden on them")
    given = args.get("partition_type")
    if given is None:
        return value
    if value != "modularity":
        raise ValueError("give partition_type or objective_function, not both")
    return given


def _init_pos(adata, args, value):
    """`init_pos` of tl.umap: an `obsm` key names that embedding as the start (Scanpy's form); any other value
    is UMAP's `init`."""
    if isinstance(value, str) and value in adata.obsm:
        return adata.obsm[value]
    return value


FUNCTIONS = (
    Row("pp.normalize_total", "TotalCountNormalizer", "fit_transform", "X",
        (P("target_sum", None, "target_sum"), P("exclude_highly_expressed", False, "exclude_highly_expressed"),
         P("max_fraction", 0.05, "max_fraction"), _LAYER, _COPY),
        (O("X", "", None, ("result", None)),),
        "main",
        """Scale each cell to the same total count, as Scanpy's ``pp.normalize_total``.

        Runs :class:`mojolearn.TotalCountNormalizer` on ``adata.X`` (or ``layer``) and replaces it with the
        normalized matrix. A CSR matrix stays a CSR matrix with the same structure. A cell whose total is
        zero is left unchanged.

        Parameters
        ----------
        adata : AnnData
        target_sum : float or None, default None
            The total every cell is scaled to; None takes the median of the cells' positive totals.
        exclude_highly_expressed : bool, default False
            Leave out of the totals every gene that holds more than ``max_fraction`` of some cell's total.
        max_fraction : float, default 0.05
            The fraction used by ``exclude_highly_expressed``.
        layer : str or None, default None
            Normalize ``adata.layers[layer]`` instead of ``adata.X``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.log1p", "Log1pTransformer", "fit_transform", "X",
        (P("base", None, "base"), _LAYER, _COPY),
        (O("X", "", None, ("result", None)),
         O("uns", "log1p", None, ("args", ("base",)))),
        "main",
        """``log(1 + x)`` of every entry, as Scanpy's ``pp.log1p``.

        Runs :class:`mojolearn.Log1pTransformer` on ``adata.X`` (or ``layer``), replaces it with the result
        and writes ``uns['log1p']``. Zeros stay zeros, so a CSR matrix stays a CSR matrix with the same
        structure.

        Parameters
        ----------
        adata : AnnData
        base : float or None, default None
            The logarithm's base; None is the natural logarithm.
        layer : str or None, default None
            Transform ``adata.layers[layer]`` instead of ``adata.X``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.highly_variable_genes", "HighlyVariableGenes", "fit", "X+batch",
        (P("flavor", "seurat", "flavor"), P("n_top_genes", None, "n_top_genes"), P("min_mean", 0.0125, "min_mean"),
         P("max_mean", 3.0, "max_mean"), P("min_disp", 0.5, "min_disp"), P("max_disp", float("inf"), "max_disp"),
         P("span", 0.3, "span"), P("n_bins", 20, "n_bins"), P("batch_key", None), _LAYER, _COPY),
        (O("var", "highly_variable", None, ("mask", "highly_variable_")),
         O("var", "means", None, ("attr?", "means_")),
         O("var", "dispersions", None, ("attr?", "dispersions_")),
         O("var", "dispersions_norm", None, ("attr?", "dispersions_norm_")),
         O("var", "variances", None, ("attr?", "variances_")),
         O("var", "variances_norm", None, ("attr?", "variances_norm_")),
         O("var", "highly_variable_rank", None, ("attr?", "highly_variable_rank_")),
         O("var", "highly_variable_nbatches", None, ("attr?", "highly_variable_nbatches_")),
         O("uns", "hvg", None, ("args", ("flavor",)))),
        "main",
        """Mark the highly variable genes, as Scanpy's ``pp.highly_variable_genes``.

        Runs :class:`mojolearn.HighlyVariableGenes` on ``adata.X`` (or ``layer``) and writes
        ``var['highly_variable']`` (bool) with the statistics of the flavor: ``var['means']``,
        ``var['dispersions']`` and ``var['dispersions_norm']`` for ``'seurat'`` and ``'cell_ranger'``;
        ``var['means']``, ``var['variances']``, ``var['variances_norm']`` and ``var['highly_variable_rank']``
        for ``'seurat_v3'``; ``var['highly_variable_nbatches']`` when the genes are scored per batch. Also
        writes ``uns['hvg']``. The matrix itself is not changed; to keep only the selected genes, use
        ``adata[:, adata.var['highly_variable']].copy()``.

        Parameters
        ----------
        adata : AnnData
        flavor : {"seurat", "cell_ranger", "seurat_v3"}, default "seurat"
            ``'seurat'`` and ``'cell_ranger'`` expect log-transformed data, ``'seurat_v3'`` raw counts.
        n_top_genes : int or None, default None
            Select this many genes; for ``'seurat_v3'`` None selects 2000. Otherwise None selects by the
            cutoffs.
        min_mean, max_mean, min_disp, max_disp : float, default 0.0125, 3, 0.5, inf
            The cutoffs on the mean and the normalized dispersion when ``n_top_genes`` is None.
        span : float, default 0.3
            The fraction of genes in each local fit of ``'seurat_v3'``.
        n_bins : int, default 20
            The number of mean bins of ``'seurat'``.
        batch_key : str or None, default None
            A categorical ``obs`` column: score each batch on its own and combine them.
        layer : str or None, default None
            Read ``adata.layers[layer]`` instead of ``adata.X``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.regress_out", "RegressOut", "fit_transform", "X+covariates",
        (P("keys", None, pos=True), _LAYER, _COPY),
        (O("X", "", None, ("result", None)),),
        "main",
        """Replace each gene by its residuals on ``obs`` covariates, as Scanpy's ``pp.regress_out``.

        Runs :class:`mojolearn.RegressOut` on ``adata.X`` (or ``layer``) with the numeric ``obs`` columns
        ``keys`` as covariates (an ordinary least-squares fit with an intercept per gene) and replaces the
        matrix with the residuals, which are dense.

        Parameters
        ----------
        adata : AnnData
        keys : str or list of str
            The numeric ``obs`` columns to regress out, such as ``'total_counts'`` and ``'pct_counts_mt'``.
        layer : str or None, default None
            Read and replace ``adata.layers[layer]`` instead of ``adata.X``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.scale", "ClippedStandardScaler", "fit_transform", "X",
        (P("zero_center", True, "zero_center"), P("max_value", None, "max_value"), _LAYER, _COPY),
        (O("X", "", None, ("result", None)),
         O("var", "mean", None, ("attr?", "mean_")),
         O("var", "std", None, ("attr?", "std_"))),
        "main",
        """Scale each gene to unit variance, as Scanpy's ``pp.scale``.

        Runs :class:`mojolearn.ClippedStandardScaler` on ``adata.X`` (or ``layer``): each value becomes
        ``(x - mean) / std`` with the sample standard deviation, clipped at ``max_value``. Replaces the
        matrix and writes ``var['mean']`` and ``var['std']``. With ``zero_center=False`` a CSR matrix stays
        sparse; centering a CSR matrix is refused, because the result would be dense.

        Parameters
        ----------
        adata : AnnData
        zero_center : bool, default True
            Subtract each gene's mean before scaling.
        max_value : float or None, default None
            Clip the scaled values at this bound; None does not clip.
        layer : str or None, default None
            Scale ``adata.layers[layer]`` instead of ``adata.X``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.pca", "PCA", "fit_transform", "X",
        (P("n_comps", 50, "n_components", pos=True), P("svd_solver", "auto", "svd_solver"),
         P("random_state", 0, "random_state"), _LAYER, _KEY_ADDED, _COPY),
        (O("obsm", "X_pca", "{key_added}", ("result", None)),
         O("varm", "PCs", "{key_added}", ("attr_T", "components_")),
         O("uns", "pca/variance", "{key_added}/variance", ("attr", "explained_variance_")),
         O("uns", "pca/variance_ratio", "{key_added}/variance_ratio", ("attr", "explained_variance_ratio_")),
         O("uns", "pca/params", "{key_added}/params", ("const", {"zero_center": True, "use_highly_variable": False}))),
        "main",
        """Principal component analysis of ``adata.X`` (or ``layer``), as Scanpy's ``pp.pca``.

        Runs :class:`mojolearn.PCA` and writes ``obsm['X_pca']`` (cells x ``n_comps``), ``varm['PCs']``
        (genes x ``n_comps``) and ``uns['pca']`` (``variance``, ``variance_ratio``, ``params``). With
        ``key_added`` the three are written under that key instead. The data are always centered; to use
        only the highly variable genes, pass ``adata[:, adata.var['highly_variable']].copy()``. A
        matrix with ``n_comps`` or fewer genes or cells needs a smaller ``n_comps``.

        Parameters
        ----------
        adata : AnnData
        n_comps : int, default 50
            Number of principal components.
        svd_solver : str, default "auto"
            The :class:`mojolearn.PCA` solver.
        random_state : int, default 0
            Seed of the ``"randomized"`` solver.
        layer : str or None, default None
            Read ``adata.layers[layer]`` instead of ``adata.X``.
        key_added : str or None, default None
            Write ``obsm[key_added]``, ``varm[key_added]`` and ``uns[key_added]``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.neighbors", "neighbors_graph", None, "rep",
        (P("n_neighbors", 15, "n_neighbors", pos=True), P("n_pcs", None, pos=True), P("use_rep", None),
         P("method", "exact", "method"), P("random_state", 0, "random_state"), _KEY_ADDED, _COPY),
        (O("obsp", "distances", "{key_added}_distances", ("csr_item", 0)),
         O("obsp", "connectivities", "{key_added}_connectivities", ("csr_item", 1)),
         O("uns", "neighbors/distances_key", "{key_added}/distances_key",
           ("key", ("distances", "{key_added}_distances"))),
         O("uns", "neighbors/connectivities_key", "{key_added}/connectivities_key",
           ("key", ("connectivities", "{key_added}_connectivities"))),
         O("uns", "neighbors/params", "{key_added}/params",
           ("params", (("n_neighbors", "method", "random_state", "use_rep", "n_pcs"), {"metric": "euclidean"})))),
        "main",
        """The cells' neighbor graph, as Scanpy's ``pp.neighbors``.

        Runs :func:`mojolearn.neighbors_graph` on ``use_rep`` (``obsm['X_pca']`` when present, else ``X``)
        and writes ``obsp['distances']`` (the euclidean distances from each cell to its ``n_neighbors - 1``
        nearest other cells), ``obsp['connectivities']`` (UMAP's fuzzy graph of them, the weighted graph
        ``tl.leiden``, ``tl.louvain`` and ``tl.diffmap`` read) and ``uns['neighbors']``. The graphs are
        SciPy CSR matrices, as in Scanpy.

        Parameters
        ----------
        adata : AnnData
        n_neighbors : int, default 15
            Neighborhood size, counting the cell itself.
        n_pcs : int or None, default None
            Use only the first ``n_pcs`` columns of the representation.
        use_rep : str or None, default None
            ``'X'`` or an ``obsm`` key.
        method : {"exact", "ivf"}, default "exact"
            Exact search, or the faster approximate IVF search of :func:`mojolearn.knn_graph` for large
            data.
        random_state : int, default 0
            Seed of the ``"ivf"`` search's k-means sample.
        key_added : str or None, default None
            Write ``uns[key_added]``, ``obsp[key_added + '_distances']`` and
            ``obsp[key_added + '_connectivities']``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.shared_neighbors", "shared_neighbors_graph", None, "knn",
        (P("prune_snn", 1 / 15, "prune_snn"), _NEIGHBORS_KEY, P("key_added", "snn"), _COPY),
        (O("obsp", "{key_added}", None, ("csr_result", None)),),
        "main",
        """Shared-nearest-neighbor graph of the neighbor graph, as Seurat's ``FindNeighbors``.

        Runs :func:`mojolearn.shared_neighbors_graph` on ``obsp['distances']`` (the graph ``pp.neighbors``
        wrote): two cells are joined when their neighbor sets overlap, weighted by the Jaccard index of the
        two sets, and weights below ``prune_snn`` are dropped. Writes ``obsp['snn']``, which ``tl.leiden``
        and ``tl.louvain`` cluster with ``adjacency=adata.obsp['snn']``.

        Parameters
        ----------
        adata : AnnData
        prune_snn : float, default 1/15
            Smallest Jaccard index kept.
        neighbors_key : str or None, default None
            The ``uns`` key ``pp.neighbors`` wrote (``'neighbors'``).
        key_added : str, default "snn"
            The ``obsp`` key written.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("pp.harmony_integrate", "Harmony", "fit_transform", "rep+batch",
        (P("key", None, pos=True), P("basis", "X_pca"), P("adjusted_basis", "X_pca_harmony"), P("theta", 2.0, "theta"),
         P("sigma", 0.1, "sigma"), P("nclust", None, "n_clusters"), P("max_iter_harmony", 10, "max_iter_harmony"),
         P("lamb", None, "lamb"), P("random_state", 0, "random_state"),
         P("reference_values", None, "reference_values"), _COPY),
        (O("obsm", "{adjusted_basis}", None, ("result", None)),),
        "main",
        """Harmony batch correction of an embedding, as Scanpy's ``external.pp.harmony_integrate``.

        Runs :class:`mojolearn.Harmony` on ``obsm[basis]`` with the batches of the categorical ``obs``
        column ``key`` (or of several columns, given as a list) and writes the corrected embedding to
        ``obsm[adjusted_basis]``.

        Parameters
        ----------
        adata : AnnData
        key : str or list of str
            The categorical ``obs`` column (or columns) holding each cell's batch.
        basis : str, default "X_pca"
            The ``obsm`` embedding to correct.
        adjusted_basis : str, default "X_pca_harmony"
            The ``obsm`` key written.
        theta, sigma, lamb, max_iter_harmony, random_state : optional
            As in :class:`mojolearn.Harmony`; ``theta`` and ``lamb`` take one value per key.
        reference_values : label, list of labels or None, default None
            Batch labels whose cells are not moved (harmonypy's and R harmony's ``reference_values``).
        nclust : int or None, default None
            Number of soft clusters (``n_clusters``).
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("tl.umap", "UMAP", "fit_transform", "umap",
        (P("n_neighbors", None, "n_neighbors", True), P("metric", None, "metric", True),
         P("use_rep", None, None, True), P("n_pcs", None, None, True),
         P("min_dist", 0.5, "min_dist"), P("spread", 1.0, "spread"), P("n_components", 2, "n_components"),
         P("maxiter", None, "n_epochs"), P("alpha", 1.0, "learning_rate"), P("gamma", 1.0, "repulsion_strength"),
         P("negative_sample_rate", 5, "negative_sample_rate"), P("init_pos", "spectral", "init", admit=_init_pos),
         P("random_state", 0, "random_state"), P("a", None, "a"), P("b", None, "b"),
         P("neighbors", "exact", "neighbors"), _NEIGHBORS_KEY, _KEY_ADDED, _COPY),
        (O("obsm", "X_umap", "{key_added}", ("result", None)),
         O("uns", "umap/params", "{key_added}/params", ("attrs", (("a", "a_"), ("b", "b_"))))),
        "main",
        """UMAP embedding of the cells, as Scanpy's ``tl.umap``.

        Lays out the neighbor graph ``pp.neighbors`` stored, as Scanpy does: :class:`mojolearn.UMAP`
        optimizes the embedding on ``obsp['connectivities']`` (the key ``uns[neighbors_key]`` names)
        without searching the neighbors again, and writes ``obsm['X_umap']`` and ``uns['umap']`` (the
        curve parameters ``a`` and ``b`` the layout used). When no graph is stored, UMAP builds its own
        from the representation ``use_rep`` (``obsm['X_pca']`` when present, else ``X``), with
        ``n_neighbors``, ``metric``, ``use_rep`` and ``n_pcs`` left as None taking the values recorded in
        ``uns['neighbors']['params']``. ``min_dist`` defaults to 0.5, Scanpy's choice (``mojolearn.UMAP``
        itself defaults to umap-learn's 0.1).

        Parameters
        ----------
        adata : AnnData
        n_neighbors, metric : optional
            Neighborhood size and distance (see :class:`mojolearn.UMAP`).
        use_rep : str or None, default None
            ``'X'`` or an ``obsm`` key.
        n_pcs : int or None, default None
            Use only the first ``n_pcs`` columns of the representation.
        min_dist, spread, n_components, negative_sample_rate, random_state, a, b : optional
            As in :class:`mojolearn.UMAP`.
        maxiter : int or None, default None
            Number of epochs (``n_epochs``).
        alpha : float, default 1.0
            Initial learning rate (``learning_rate``).
        gamma : float, default 1.0
            Weight of the negative samples (``repulsion_strength``).
        init_pos : {"spectral", "multi_component", "random", "pca"}, an ``obsm`` key or array, default "spectral"
            Initial layout (``init``); an ``obsm`` key starts from that embedding.
        neighbors : {"exact", "ivf"}, default "exact"
            The neighbor search when no graph is stored; ``"ivf"`` is faster on large data.
        neighbors_key : str or None, default None
            The ``uns`` key ``pp.neighbors`` wrote (``'neighbors'``).
        key_added : str or None, default None
            Write ``obsm[key_added]`` and ``uns[key_added]``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("tl.tsne", "TSNE", "fit_transform", "rep",
        (P("n_pcs", None, pos=True), P("use_rep", None), P("perplexity", 30.0, "perplexity"),
         P("early_exaggeration", 12.0, "early_exaggeration"), P("learning_rate", 1000.0, "learning_rate"),
         P("random_state", 0, "random_state"), _KEY_ADDED, _COPY),
        (O("obsm", "X_tsne", "{key_added}", ("result", None)),
         O("uns", "tsne/params", "{key_added}/params",
           ("args", ("perplexity", "early_exaggeration", "learning_rate")))),
        "main",
        """t-SNE embedding of the cells, as Scanpy's ``tl.tsne``.

        Runs :class:`mojolearn.TSNE` on ``use_rep`` (``obsm['X_pca']`` when present, else ``X``) and writes
        ``obsm['X_tsne']`` and ``uns['tsne']``.

        Parameters
        ----------
        adata : AnnData
        use_rep : str or None, default None
            ``'X'`` or an ``obsm`` key.
        n_pcs : int or None, default None
            Use only the first ``n_pcs`` columns of the representation.
        perplexity, early_exaggeration, learning_rate, random_state : optional
            As in :class:`mojolearn.TSNE`; ``learning_rate`` defaults to Scanpy's 1000.
        key_added : str or None, default None
            Write ``obsm[key_added]`` and ``uns[key_added]``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("tl.leiden", "Leiden", "fit", "graph",
        (P("resolution", 1.0, "resolution", pos=True), P("random_state", 0, "random_state"),
         P("n_iterations", -1, "n_iterations"),
         P("flavor", None), P("restrict_to", None), P("partition_type", None),
         P("objective_function", "modularity", "objective_function", False, _objective_function),
         P("directed", None, "directed"),
         P("use_weights", True), _ADJACENCY, P("obsp", None), _NEIGHBORS_KEY, P("key_added", "leiden"), _COPY),
        (O("obs", "{key_added}", None, ("labels", None)),
         O("uns", "{key_added}/params", None, ("args", ("resolution", "random_state", "n_iterations")))),
        "main",
        """Leiden clustering of the neighbor graph, as Scanpy's ``tl.leiden``.

        Runs :class:`mojolearn.Leiden` on ``obsp['connectivities']`` (the graph ``pp.neighbors`` wrote, or
        ``adjacency``) and writes the clusters to ``obs['leiden']`` as a categorical with categories
        ``'0'``, ``'1'``, ... numbered from the largest cluster down, and ``uns['leiden']``. The partition is
        reproducible for a given ``random_state`` and can differ from leidenalg's.

        Parameters
        ----------
        adata : AnnData
        resolution : float, default 1.0
            Larger values give more, smaller clusters.
        random_state : int, default 0
            Seed of the order of the moves.
        n_iterations : int, default -1
            Number of iterations; a negative value runs until the partition stops improving.
        objective_function : {"modularity", "CPM", "RBER", "Significance", "Surprise"}, default "modularity"
            The quality optimized (the ``objective_function`` of Scanpy's ``flavor='igraph'``, and the
            names :class:`mojolearn.Leiden` takes). Significance and Surprise take ``resolution`` None or 1,
            and Significance needs ``use_weights=False``.
        partition_type : str or None, default None
            Scanpy's leidenalg partition type: ``'RBConfigurationVertexPartition'`` or
            ``'ModularityVertexPartition'`` (modularity), ``'CPMVertexPartition'``,
            ``'RBERVertexPartition'``, ``'SignificanceVertexPartition'`` or
            ``'SurpriseVertexPartition'``; give it or ``objective_function``, not both.
        flavor : {None, "leidenalg", "igraph"}, default None
            Scanpy's backend name; both run this package's Leiden on the same graph. ``'igraph'``
            refuses a ``partition_type`` and ``directed=True``, as Scanpy's.
        restrict_to : None
            Only None; Scanpy's clustering of a subset of the categories raises ValueError.
        directed : bool or None, default None
            As Scanpy's; on the symmetric graph every value gives the same partition.
        use_weights : bool, default True
            Use the edge weights of the graph; False treats every edge as weight 1.
        adjacency : sparse matrix or None, default None
            A symmetric graph to cluster instead of ``obsp['connectivities']``.
        obsp : str or None, default None
            The ``obsp`` key of the graph to cluster, instead of the one ``pp.neighbors`` wrote.
        neighbors_key : str or None, default None
            The ``uns`` key ``pp.neighbors`` wrote (``'neighbors'``).
        key_added : str, default "leiden"
            The ``obs`` column and ``uns`` key written.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """, _BY_SIZE),
    Row("tl.louvain", "Louvain", "fit", "graph",
        (P("resolution", 1.0, "resolution", pos=True), P("random_state", 0, "seed"), P("use_weights", False),
         _ADJACENCY, _NEIGHBORS_KEY, P("key_added", "louvain"), _COPY),
        (O("obs", "{key_added}", None, ("labels", None)),
         O("uns", "{key_added}/params", None, ("args", ("resolution", "random_state")))),
        "main",
        """Louvain clustering of the neighbor graph, as Scanpy's ``tl.louvain``.

        Runs :class:`mojolearn.Louvain` on ``obsp['connectivities']`` (the graph ``pp.neighbors`` wrote, or
        ``adjacency``) and writes the clusters to ``obs['louvain']`` as a categorical with categories
        ``'0'``, ``'1'``, ... numbered from the largest cluster down, and ``uns['louvain']``.

        Parameters
        ----------
        adata : AnnData
        resolution : float, default 1.0
            Larger values give more, smaller clusters.
        random_state : int, default 0
            Accepted for Scanpy compatibility; the result does not depend on it.
        use_weights : bool, default False
            Use the edge weights of the graph; False treats every edge as weight 1, as Scanpy does.
        adjacency : sparse matrix or None, default None
            A symmetric graph to cluster instead of ``obsp['connectivities']``.
        neighbors_key : str or None, default None
            The ``uns`` key ``pp.neighbors`` wrote (``'neighbors'``).
        key_added : str, default "louvain"
            The ``obs`` column and ``uns`` key written.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """, _BY_SIZE),
    Row("tl.rank_genes_groups", "rank_genes_groups", None, "X+groups",
        (P("groupby", None, pos=True), P("groups", "all", "groups", False, _groups_codes),
         P("reference", "rest", "reference", False, _reference_code),
         P("n_genes", None, "n_genes"), P("rankby_abs", False, "rankby_abs"), P("pts", False, "pts"),
         P("method", "t-test", "method"),
         P("tie_correct", False, "tie_correct"), P("corr_method", "benjamini-hochberg", "corr_method"),
         _LAYER, P("key_added", "rank_genes_groups"), _COPY),
        (O("uns", "{key_added}", None, ("rank_genes", ("groupby", "reference", "method", "corr_method", "layer"))),),
        "main",
        """Marker genes of each group of cells, as Scanpy's ``tl.rank_genes_groups``.

        Runs :func:`mojolearn.rank_genes_groups` on ``adata.X`` (or ``layer``) with the groups of the
        categorical ``obs`` column ``groupby``, and writes ``uns['rank_genes_groups']`` in Scanpy's layout:
        ``names``, ``scores``, ``pvals``, ``pvals_adj`` and ``logfoldchanges``, each a record array with one
        field per group holding that group's genes by decreasing score (a tie to the gene that comes first),
        ``params``, and with ``pts=True`` the data frames ``pts`` and ``pts_rest`` (genes x groups). The log
        fold change assumes log1p-transformed expression.

        Parameters
        ----------
        adata : AnnData
        groupby : str
            The categorical ``obs`` column holding each cell's group.
        groups : "all" or list of str, default "all"
            The categories to test; the rest of each is still every other cell.
        reference : str, default "rest"
            Compare each group with the rest of the cells, or with the cells of this category.
        n_genes : int or None, default None
            The number of top genes kept per group; None keeps every gene.
        rankby_abs : bool, default False
            Rank the genes by the absolute value of the score.
        pts : bool, default False
            Also store the fraction of cells expressing each gene, per group (and in the rest).
        method : {"t-test", "wilcoxon", "t-test_overestim_var", "logreg"}, default "t-test"
            Welch's t-test, the Wilcoxon rank-sum test, Welch's t-test with the group's variance
            taken over the rest's cell count, or Scanpy's logistic regression (``names`` and ``scores``
            only, with LogisticRegression's own defaults).
        tie_correct : bool, default False
            Apply the tie correction to the Wilcoxon variance.
        corr_method : {"benjamini-hochberg", "bonferroni"}, default "benjamini-hochberg"
            Multiple-testing correction of the p-values.
        layer : str or None, default None
            Read ``adata.layers[layer]`` instead of ``adata.X``.
        key_added : str, default "rank_genes_groups"
            The ``uns`` key written.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("tl.diffmap", "DiffusionMap", "fit", "graph",
        (P("n_comps", 15, "n_comps", pos=True), P("random_state", 0, "random_state"), _NEIGHBORS_KEY, _COPY),
        (O("obsm", "X_diffmap", None, ("attr", "embedding_")),
         O("uns", "diffmap_evals", None, ("attr", "eigenvalues_"))),
        "main",
        """Diffusion map of the neighbor graph, as Scanpy's ``tl.diffmap``.

        Runs :class:`mojolearn.DiffusionMap` on ``obsp['connectivities']`` and writes ``obsm['X_diffmap']``
        (the ``n_comps`` diffusion components, the first one the stationary one) and ``uns['diffmap_evals']``
        (their eigenvalues, decreasing).

        Parameters
        ----------
        adata : AnnData
        n_comps : int, default 15
            Number of diffusion components.
        random_state : int, default 0
            Seed of the eigen solver's start vector, which fixes each component's sign.
        neighbors_key : str or None, default None
            The ``uns`` key ``pp.neighbors`` wrote (``'neighbors'``).
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("tl.paga", "PAGA", "fit", "knn+groups",
        (P("groups", None, pos=True), P("use_rna_velocity", False), P("model", "v1.2", "model"), _NEIGHBORS_KEY,
         _COPY),
        (O("uns", "paga/connectivities", None, ("csr_attr", "connectivities_")),
         O("uns", "paga/connectivities_tree", None, ("csr_attr", "connectivities_tree_")),
         O("uns", "paga/groups", None, ("args1", "groups")),
         O("uns", "{groups}_sizes", None, ("attr", "group_sizes_"))),
        "main",
        """Partition-based graph abstraction of the cell groups, as Scanpy's ``tl.paga``.

        Runs :class:`mojolearn.PAGA` on ``obsp['distances']`` (the neighbor graph ``pp.neighbors`` wrote;
        every stored edge counts once, as in Scanpy) and the categorical ``obs`` column ``groups``, and writes
        ``uns['paga']`` (``connectivities`` and ``connectivities_tree``, sparse matrices over the groups, and
        ``groups``) and ``uns[groups + '_sizes']``. The tree stores each of its edges in both directions.

        Parameters
        ----------
        adata : AnnData
        groups : str or None, default None
            The categorical ``obs`` column of the groups; None uses ``'leiden'`` when present, else
            ``'louvain'``.
        use_rna_velocity : bool, default False
            Only False; Scanpy's PAGA on an RNA velocity graph raises ValueError.
        model : {"v1.2"}, default "v1.2"
            The PAGA connectivity model.
        neighbors_key : str or None, default None
            The ``uns`` key ``pp.neighbors`` wrote (``'neighbors'``).
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    # lane scvi-2 (2026-11-29): scvi-tools' `SCVI.setup_anndata(adata, layer, batch_key)`, `SCVI(adata).train()`
    # and `obsm["X_scVI"] = model.get_latent_representation()` as one call of SCVI.fit_transform (one binding
    # call); not exposed while SCVI is in docs-site/api_exclude.txt (until the release's verification): set the
    # lane to "main" when SCVI leaves that list. Lane scvi-3: `labels_key` (setup_anndata's, read by dispersion='gene-label'), the model's
    # latent_distribution and the train() split and stopping keywords; a sparse X or layer goes to the
    # estimator as it is (its door admits CSR natively).
    Row("tl.scvi", "SCVI", "fit_transform", "X+batch+labels",
        (P("n_latent", 10, "n_latent"), P("n_hidden", 128, "n_hidden"), P("n_layers", 1, "n_layers"),
         P("dropout_rate", 0.1, "dropout_rate"), P("dispersion", "gene", "dispersion"),
         P("gene_likelihood", "zinb", "gene_likelihood"), P("latent_distribution", "normal", "latent_distribution"),
         P("max_epochs", None, "max_epochs"), P("batch_size", 128, "batch_size"),
         P("train_size", None, "train_size"), P("validation_size", None, "validation_size"),
         P("shuffle_set_split", True, "shuffle_set_split"), P("early_stopping", False, "early_stopping"),
         P("early_stopping_patience", 45, "early_stopping_patience"), P("lr", 1e-3, "lr"),
         P("random_state", 0, "random_state"), P("batch_key", None), P("labels_key", None), _LAYER, _KEY_ADDED,
         _COPY),
        (O("obsm", "X_scVI", "{key_added}", ("result", None)),),
        "scvi-3",
        """Train scVI on the raw counts and store each cell's latent representation, as scvi-tools'
        ``SCVI.setup_anndata`` / ``SCVI.train`` / ``get_latent_representation``.

        Runs :class:`mojolearn.SCVI` on ``adata.X`` (or ``layer``, which must hold counts; dense or CSR) with
        the batches of the categorical ``obs`` column ``batch_key`` and the labels of ``labels_key``, and writes
        each cell's posterior mean to ``obsm['X_scVI']``.

        Parameters
        ----------
        adata : AnnData
        n_latent, n_hidden, n_layers, dropout_rate, dispersion, gene_likelihood, latent_distribution,
        max_epochs, batch_size, train_size, validation_size, shuffle_set_split, early_stopping,
        early_stopping_patience, lr, random_state
            As :class:`mojolearn.SCVI`.
        batch_key : str or None, default None
            The categorical ``obs`` column of the batches.
        labels_key : str or None, default None
            The categorical ``obs`` column of the labels (read by ``dispersion='gene-label'``).
        layer : str or None, default None
            Train on ``adata.layers[layer]`` instead of ``adata.X``.
        key_added : str or None, default None
            Write ``obsm[key_added]`` instead of ``obsm['X_scVI']``.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    # audit-api (2026-11-29): the wave's single-cell and spatial functions where Scanpy's external API and Squidpy
    # write them (sce.tl.phenograph; sq.gr.*), each one call of the public function or estimator.
    Row("tl.phenograph", "PhenoGraph", "fit", "rep",
        (P("clustering_algo", "louvain", "clustering_algo"), P("k", 30, "k"), P("directed", False, "directed"),
         P("prune", False, "prune"), P("min_cluster_size", 10, "min_cluster_size"), P("jaccard", True, "jaccard"),
         P("primary_metric", "euclidean", "primary_metric"), P("n_jobs", -1, "n_jobs"), P("q_tol", 1e-3, "q_tol"),
         P("louvain_time_limit", 2000, "louvain_time_limit"), P("nn_method", "kdtree", "nn_method"),
         P("partition_type", None, "partition_type"), P("resolution_parameter", 1, "resolution_parameter"),
         P("n_iterations", -1, "n_iterations"), P("use_weights", True, "use_weights"), P("seed", None, "seed"),
         P("use_rep", None), _COPY),
        (O("obs", "pheno_{clustering_algo}", None, ("label_values", None)),
         O("obsp", "pheno_jaccard_ig", None, ("csr_attr", "graph_")),
         O("uns", "pheno_jaccard_q", None, ("attr", "Q_"))),
        "main",
        """PhenoGraph clustering, as Scanpy's ``external.tl.phenograph``.

        Runs :class:`mojolearn.PhenoGraph` on ``obsm['X_pca']`` (or ``obsm[use_rep]``; ``X`` when there is
        no PCA) and writes the clusters to ``obs['pheno_louvain']`` (or ``obs['pheno_leiden']``) as
        Scanpy's categorical of the integer labels (-1, a community of ``min_cluster_size`` cells or fewer,
        is a category), the Jaccard graph to ``obsp['pheno_jaccard_ig']`` (both triangles; Scanpy stores
        phenograph's lower triangle) and the partition's quality to ``uns['pheno_jaccard_q']``.

        Parameters
        ----------
        adata : AnnData
        clustering_algo, k, directed, prune, min_cluster_size, jaccard, primary_metric, n_jobs, q_tol,
        louvain_time_limit, nn_method, partition_type, resolution_parameter, n_iterations, use_weights, seed
            As :class:`mojolearn.PhenoGraph` (phenograph's ``cluster``).
        use_rep : str or None, default None
            The ``obsm`` representation to cluster.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("gr.spatial_neighbors", "spatial_neighbors", None, "spatial_nb",
        (P("spatial_key", "spatial"), P("library_key", None), P("coord_type", None), P("n_neighs", 6, "n_neighs"),
         P("radius", None, "radius"), P("delaunay", False, "delaunay"), P("n_rings", 1, "n_rings"),
         P("percentile", None, "percentile"), P("transform", None, "transform"), P("set_diag", False, "set_diag"),
         P("key_added", "spatial"), _COPY),
        (O("obsp", "{key_added}_connectivities", None, ("csr_result_item", 0)),
         O("obsp", "{key_added}_distances", None, ("csr_result_item", 1)),
         O("uns", "{key_added}_neighbors", None, ("spatial_meta", None))),
        "main",
        """Spatial neighbor graph of the cells, as Squidpy's ``gr.spatial_neighbors``.

        Runs :func:`mojolearn.spatial_neighbors` on ``obsm[spatial_key]`` and writes
        ``obsp[key_added + '_connectivities']``, ``obsp[key_added + '_distances']`` and
        ``uns[key_added + '_neighbors']`` (the two keys and the parameters). With ``coord_type=None`` the
        coordinates are a Visium grid when ``uns['spatial']`` exists, as in Squidpy, else generic.

        Parameters
        ----------
        adata : AnnData
        spatial_key : str, default "spatial"
            The ``obsm`` key of the coordinates.
        library_key : None
            Must be None: one graph over every library; run per library for separate graphs.
        coord_type : {"grid", "generic"} or None, default None
            The coordinate type; None decides from ``uns['spatial']``.
        n_neighs, radius, delaunay, n_rings, percentile, transform, set_diag
            As :func:`mojolearn.spatial_neighbors`.
        key_added : str, default "spatial"
            The prefix of the keys written.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("gr.spatial_autocorr", "spatial_autocorr", None, "autocorr",
        (P("connectivity_key", "spatial_connectivities"), P("genes", None), P("mode", "moran", "mode"),
         P("transformation", True, "transformation"), P("n_perms", None, "n_perms"),
         P("two_tailed", False, "two_tailed"), P("corr_method", "fdr_bh", "corr_method"), P("attr", "X"),
         _LAYER, P("seed", None, "seed"), P("use_raw", False), _COPY, P("n_jobs", None, "n_jobs"),
         P("backend", "loky", "backend"), P("show_progress_bar", True, "show_progress_bar")),
        (O("uns", "{_uns_key}", None, ("autocorr_frame", None)),),
        "main",
        """Global spatial autocorrelation of the genes, as Squidpy's ``gr.spatial_autocorr``.

        Runs :func:`mojolearn.spatial_autocorr` on ``adata.X`` (or ``layer``) over the graph
        ``obsp[connectivity_key]`` and writes ``uns['moranI']`` (or ``uns['gearyC']``) as a data frame
        indexed by gene, sorted by the statistic. ``genes=None`` tests the highly variable genes when
        ``var['highly_variable']`` exists, else every gene, as Squidpy.

        Parameters
        ----------
        adata : AnnData
        connectivity_key : str, default "spatial_connectivities"
            The ``obsp`` graph.
        genes : str, list of str or None, default None
            The genes (``var_names``) to test.
        mode, transformation, n_perms, two_tailed, corr_method, seed, n_jobs, backend, show_progress_bar
            As :func:`mojolearn.spatial_autocorr`.
        attr : {"X"}, default "X"
            Only ``'X'``: Squidpy's ``'obs'`` and ``'obsm'`` raise ValueError.
        layer : str or None, default None
            Read ``adata.layers[layer]`` instead of ``adata.X``.
        use_raw : bool, default False
            Must be False (``adata.raw`` is not read).
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("gr.nhood_enrichment", "nhood_enrichment", None, "clusters+spatial_graph",
        (P("cluster_key", None, pos=True), P("library_key", None, "libraries", False, _library_codes),
         P("connectivity_key", None), P("n_perms", 1000, "n_perms"), P("numba_parallel", False, "numba_parallel"),
         P("seed", None, "seed"), _COPY, P("n_jobs", None, "n_jobs"), P("backend", "loky", "backend"),
         P("show_progress_bar", True, "show_progress_bar"), P("normalization", "none", "normalization"),
         P("min_cell_count", 0, "min_cell_count"), P("handle_nan", "keep", "handle_nan")),
        (O("uns", "{cluster_key}_nhood_enrichment/zscore", None, ("result_item", 0)),
         O("uns", "{cluster_key}_nhood_enrichment/count", None, ("result_item", 1))),
        "main",
        """Neighborhood enrichment of the cluster pairs, as Squidpy's ``gr.nhood_enrichment``.

        Runs :func:`mojolearn.nhood_enrichment` on the categorical ``obs[cluster_key]`` over
        ``obsp[connectivity_key]`` (default ``'spatial_connectivities'``) and writes
        ``uns[cluster_key + '_nhood_enrichment']`` with ``zscore`` and ``count``.

        Parameters
        ----------
        adata : AnnData
        cluster_key : str
            The categorical ``obs`` column of the clusters.
        library_key : str or None, default None
            The categorical ``obs`` column of the libraries; permutations stay within a library.
        connectivity_key : str or None, default None
            The ``obsp`` graph; None is ``'spatial_connectivities'``.
        n_perms, numba_parallel, seed, n_jobs, backend, show_progress_bar, normalization, min_cell_count, handle_nan
            As :func:`mojolearn.nhood_enrichment`.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("gr.co_occurrence", "co_occurrence", None, "spatial+clusters",
        (P("cluster_key", None, pos=True), P("spatial_key", "spatial"), P("interval", 50, "interval"), _COPY,
         P("n_splits", None, "n_splits"), P("n_jobs", None, "n_jobs"), P("backend", "loky", "backend"),
         P("show_progress_bar", True, "show_progress_bar")),
        (O("uns", "{cluster_key}_co_occurrence/occ", None, ("result_item", 0)),
         O("uns", "{cluster_key}_co_occurrence/interval", None, ("result_item", 1))),
        "main",
        """Co-occurrence of the clusters by distance, as Squidpy's ``gr.co_occurrence``.

        Runs :func:`mojolearn.co_occurrence` on ``obsm[spatial_key]`` and the categorical
        ``obs[cluster_key]`` and writes ``uns[cluster_key + '_co_occurrence']`` with ``occ`` and
        ``interval``.

        Parameters
        ----------
        adata : AnnData
        cluster_key : str
            The categorical ``obs`` column of the clusters.
        spatial_key : str, default "spatial"
            The ``obsm`` key of the coordinates.
        interval, n_splits, n_jobs, backend, show_progress_bar
            As :func:`mojolearn.co_occurrence`.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
    Row("gr.ripley", "ripley", None, "spatial+clusters",
        (P("cluster_key", None, pos=True), P("mode", "F", "mode"), P("spatial_key", "spatial"),
         P("metric", "euclidean", "metric"), P("n_neigh", 2, "n_neigh"), P("n_simulations", 100, "n_simulations"),
         P("n_observations", 1000, "n_observations"), P("max_dist", None, "max_dist"), P("n_steps", 50, "n_steps"),
         P("seed", None, "seed"), _COPY),
        (O("uns", "{cluster_key}_ripley_{mode}", None, ("ripley_frames", None)),),
        "main",
        """Ripley's statistics of the clusters, as Squidpy's ``gr.ripley``.

        Runs :func:`mojolearn.ripley` on ``obsm[spatial_key]`` and the categorical ``obs[cluster_key]``
        and writes ``uns[cluster_key + '_ripley_' + mode]`` in Squidpy's layout: ``'<mode>_stat'``, a long
        data frame with the columns ``bins``, ``cluster_key`` and ``stats`` (every radius of each cluster,
        the clusters in category order), ``'sims_stat'``, the same with a ``simulations`` column,
        ``'bins'`` and ``'pvalues'``.

        Parameters
        ----------
        adata : AnnData
        cluster_key : str
            The categorical ``obs`` column of the clusters.
        mode, metric, n_neigh, n_simulations, n_observations, max_dist, n_steps, seed
            As :func:`mojolearn.ripley`.
        spatial_key : str, default "spatial"
            The ``obsm`` key of the coordinates.
        copy : bool, default False
            Return a modified copy instead of modifying ``adata``.
        """),
)


# ---------------------------------------------------------------------------------------------------- the driver

def _admit(adata, copy):
    """The AnnData object the call works on (UNPACK: type, backed mode, views)."""
    if not isinstance(adata, _anndata.AnnData):
        raise TypeError(f"expected an anndata.AnnData, got {type(adata).__name__}")
    if adata.isbacked:
        raise ValueError("adata is opened in backed mode; load it into memory first with adata.to_memory()")
    if copy:
        return adata.copy()
    if adata.is_view:
        raise ValueError("adata is a view of another AnnData object; pass copy=True, or make it an object of its "
                         "own first: adata = adata[...].copy()")
    return adata


def _matrix(adata, args):
    layer = args.get("layer")
    return adata.X if layer is None else adata.layers[layer]


def _neighbors_meta(adata, args):
    key = args.get("neighbors_key") or "neighbors"
    return adata.uns[key] if key in adata.uns else {}


def _representation(adata, args):
    use_rep, n_pcs = args.get("use_rep"), args.get("n_pcs")
    if use_rep is None:
        use_rep = "X_pca" if "X_pca" in adata.obsm else "X"
    rep = adata.X if use_rep == "X" else adata.obsm[use_rep]
    # A column slice is a view of the same buffer; the estimator admits its strides natively.
    return rep if n_pcs is None else rep[:, :n_pcs]


def _graph(adata, args):
    graph = args.get("adjacency")
    if graph is None and args.get("obsp") is not None:  # Scanpy's obsp= of tl.leiden
        graph = adata.obsp[args["obsp"]]
    if graph is None:
        key = _neighbors_meta(adata, args).get("connectivities_key", "connectivities")
        if key not in adata.obsp:
            raise ValueError(f"adata.obsp has no {key!r} graph; build it with pp.neighbors or pass adjacency=")
        graph = adata.obsp[key]
    if args.get("use_weights", True):
        return graph
    if not hasattr(graph, "indptr"):
        raise ValueError("use_weights=False needs a sparse graph")
    # Every edge weighs 1: the estimators' (indptr, indices, n) form. For the symmetric graphs these
    # estimators take, CSR and CSC store the same index arrays.
    return (graph.indptr, graph.indices, graph.shape[0])


def _knn(adata, args):
    key = _neighbors_meta(adata, args).get("distances_key", "distances")
    if key not in adata.obsp:
        raise ValueError(f"adata.obsp has no {key!r} graph; build it with pp.neighbors")
    return adata.obsp[key]


def _umap_inputs(adata, args):
    """tl.umap's call: the stored graph, as Scanpy's tl.umap lays out `obsp[connectivities_key]` of
    `uns[neighbors_key]` (UMAP's layout stage on it, `fit_transform(X, graph=...)`); X is the representation only
    when `init_pos='pca'` needs its rows, else None. With no stored graph (pp.neighbors not run, or its graph
    removed) the representation itself, as before: UMAP builds its own graph from it."""
    key = _neighbors_meta(adata, args).get("connectivities_key", "connectivities")
    if key not in adata.obsp:
        return (_representation(adata, args),), {}
    init = args.get("init_pos")
    rows = _representation(adata, args) if isinstance(init, str) and init == "pca" else None
    return (rows,), {"graph": adata.obsp[key]}


def _codes(adata, key):
    """The int codes of the categorical obs column KEY (its categories in order are the labels 0, 1, ...)."""
    if key is None:
        raise ValueError("name the categorical adata.obs column to use (groupby=, key=, batch_key= or groups=)")
    if key not in adata.obs:
        raise ValueError(f"adata.obs has no column {key!r}")
    column = adata.obs[key]
    if not isinstance(column.dtype, _pandas.CategoricalDtype):
        raise ValueError(f"adata.obs[{key!r}] must be categorical (adata.obs[{key!r}] = "
                         f"adata.obs[{key!r}].astype('category'))")
    return column.cat.codes.to_numpy()


def _batches(adata, key):
    # One key gives one label array; several keys (Harmony's covariates) one array per key.
    if key is None or isinstance(key, str):
        return _codes(adata, key)
    return [_codes(adata, k) for k in key]  # over obs keys


def _covariates(adata, keys):
    # The numeric obs columns as one (n_obs, n_keys) array, the estimator's covariate layout (pandas builds it).
    if keys is None:
        raise ValueError("pp.regress_out needs keys: the numeric adata.obs column or columns to regress out")
    return adata.obs[[keys] if isinstance(keys, str) else list(keys)].to_numpy()


def _paga_groups(adata, args):
    # api-gaps-sc: Scanpy's use_rna_velocity (scanpy tools/_paga.py:27), accepted and refused by name
    if args.get("use_rna_velocity"):
        raise ValueError("use_rna_velocity=True (PAGA on an RNA velocity graph) is not offered; the connectivity "
                         "model of the neighbor graph is computed")
    if args.get("groups") is None:
        args["groups"] = "leiden" if "leiden" in adata.obs else "louvain"
    return _codes(adata, args["groups"])


def _spatial_nb_inputs(adata, args):
    """gr.spatial_neighbors' call: the coordinates, and `coord_type` resolved as Squidpy does (a Visium grid when
    `uns['spatial']` exists, else generic)."""
    if args.get("library_key") is not None:
        raise ValueError("library_key (one graph per library) is not offered; run gr.spatial_neighbors on each "
                         "library's cells")
    coord_type = args.get("coord_type")
    if coord_type is None:
        coord_type = args["coord_type"] = "grid" if "spatial" in adata.uns else "generic"
    return (adata.obsm[args["spatial_key"]],), {"coord_type": coord_type}


def _autocorr_inputs(adata, args):
    """gr.spatial_autocorr's call: X (or the layer), the obsp graph, and `genes` as column indices (Squidpy's
    gene names; None: the highly variable genes when var holds them, as Squidpy, else every gene)."""
    if args.get("attr", "X") != "X":
        raise ValueError(f"attr={args['attr']!r} is not offered; the genes of X (or layer) are tested")
    if args.get("use_raw"):
        raise ValueError("use_raw=True is not offered; pass layer= for another matrix")
    genes = args.get("genes")
    if genes is None and "highly_variable" in adata.var:
        genes = adata.var_names[adata.var["highly_variable"].to_numpy(dtype=bool)]
    columns = None
    if genes is not None:
        names = [genes] if isinstance(genes, str) else list(genes)
        columns = adata.var_names.get_indexer(names)
        unknown = [name for name, at in zip(names, columns) if at < 0]  # over the named genes (admission)
        if unknown:
            raise ValueError(f"genes not in adata.var_names: {unknown[:5]!r}")
        columns = [int(at) for at in columns]  # over the named genes
    args["_uns_key"] = "moranI" if args.get("mode") == "moran" else "gearyC"
    return (_matrix(adata, args), adata.obsp[args["connectivity_key"]]), {"genes": columns}


def _spatial_graph(adata, args):
    return adata.obsp[args.get("connectivity_key") or "spatial_connectivities"]


#: Input form -> the positional arguments of the one call.
_SOURCES = {
    "clusters+spatial_graph": lambda adata, args: (_codes(adata, args["cluster_key"]), _spatial_graph(adata, args)),
    "spatial+clusters": lambda adata, args: (adata.obsm[args["spatial_key"]], _codes(adata, args["cluster_key"])),
    "X": lambda adata, args: (_matrix(adata, args),),
    "rep": lambda adata, args: (_representation(adata, args),),
    "graph": lambda adata, args: (_graph(adata, args),),
    "knn": lambda adata, args: (_knn(adata, args),),
    "knn+groups": lambda adata, args: (_knn(adata, args), _paga_groups(adata, args)),
    "X+groups": lambda adata, args: (_matrix(adata, args), _codes(adata, args["groupby"])),
    "X+batch": lambda adata, args: ((_matrix(adata, args),) if args.get("batch_key") is None
                                    else (_matrix(adata, args), _codes(adata, args["batch_key"]))),
    "X+covariates": lambda adata, args: (_matrix(adata, args), _covariates(adata, args["keys"])),
    # lane scvi-3: SCVI's (X, batch, labels), each code array None when its obs key is not given
    "X+batch+labels": lambda adata, args: (
        _matrix(adata, args),
        None if args.get("batch_key") is None else _codes(adata, args["batch_key"]),
        None if args.get("labels_key") is None else _codes(adata, args["labels_key"])),
    "rep+batch": lambda adata, args: (adata.obsm[args["basis"]], _batches(adata, args["key"])),
}

#: Input forms that also give keywords of the one call: form -> (adata, args) -> (positional, keywords).
_KEYWORD_SOURCES = {
    "umap": _umap_inputs,
    "spatial_nb": _spatial_nb_inputs,
    "autocorr": _autocorr_inputs,
}


def _key(output, args):
    template = output.key if output.added is None or args.get("key_added") is None else output.added
    return template.format(**args)


def _args(args, names):
    """{name: value} of the call's arguments NAMES, None included (as Scanpy records them)."""
    return {n: args.get(n) for n in names}  # over parameter names


def _given(args, names):
    """{name: value} of the call's arguments NAMES that are not None (as Scanpy records its parameters)."""
    return {n: args[n] for n in names if args.get(n) is not None}  # over parameter names


def _csr(buffers, shape):
    """A graph result (indptr, indices, data) as the SciPy CSR container AnnData stores, built on the three finished
    buffers as zero-copy views (a container only; see the module notes). SciPy keeps int32 index arrays as given;
    an int64 `indptr` beside int32 `indices` (neighbors_graph) is cast by SciPy's constructor to one index dtype."""
    indptr, indices, data = buffers
    return _sparse.csr_matrix((_np.asarray(data), _np.asarray(indices), _np.asarray(indptr)), shape=tuple(shape))


def _rank_genes(adata, args, result, names):
    # PACK of rank_genes_groups into Scanpy's layout: one record array per statistic, one field per group, each
    # field that group's genes in order of decreasing score. The kernel returns every row already in that order,
    # the gene indices of each row (`names`) and the group of each row (`groups`, the obs codes): this only names
    # the fields (the categories of the codes) and the genes (a gather of var_names by the kernel's indices).
    categories = adata.obs[args["groupby"]].cat.categories
    groups = list(_pandas.Categorical.from_codes(_np.asarray(result["groups"]), categories=categories).astype(str))
    value = {"params": dict(_args(args, names), use_raw=False)}
    value["names"] = _np.rec.fromarrays(adata.var_names.to_numpy().take(_np.asarray(result["names"])), names=groups)
    for stat in ("scores", "pvals", "pvals_adj", "logfoldchanges"):  # over the four statistics
        if stat in result:  # method='logreg' returns scores only, as Scanpy's (lane ref-gaps-1)
            value[stat] = _np.rec.fromarrays(_np.asarray(result[stat]), names=groups)
    if "pts" in result:  # pts=True: Scanpy's genes x groups data frames (a transposed view), its groups_order
        pts_groups = list(_pandas.Categorical.from_codes(_np.asarray(result["pts_groups"]),
                                                         categories=categories).astype(str))
        for stat in ("pts", "pts_rest"):  # over the two frames
            if stat in result:
                value[stat] = _pandas.DataFrame(_np.asarray(result[stat]).T, index=adata.var_names,
                                                columns=pts_groups)
    return value


def _pack(adata, args, model, result, value):
    kind, what = value
    if kind == "result":
        # A CSR result (the count transformers on a CSR X) is already the caller's own sparse class; an array
        # result is a zero-copy view.
        return result if hasattr(result, "indptr") else _np.asarray(result)
    if kind in ("attr", "attr?"):
        item = getattr(model, what, None) if kind == "attr?" else getattr(model, what)
        return None if item is None else _np.asarray(item)
    if kind == "attr_T":
        return _np.asarray(getattr(model, what)).T  # a transposed view, no copy
    if kind == "mask":
        # The estimator's 0/1 int32 vector as the bool column Scanpy stores (a dtype conversion; an int column
        # would index positions, not select).
        return _np.asarray(getattr(model, what)).astype(bool)
    if kind == "label_values":  # Scanpy's external phenograph: `pd.Categorical(communities)` of the int labels
        return _pandas.Categorical(_np.asarray(model.labels_))  # (scanpy external/tl/_phenograph.py:283-287)
    if kind == "labels":
        return _pandas.Categorical.from_codes(_np.asarray(model.labels_),
                                              categories=_pandas.RangeIndex(model.n_communities_).astype(str))
    if kind == "csr_item":  # a (indptr, indices, data) graph of the cells, item WHAT of the returned tuple
        return _csr(result[what], (adata.n_obs, adata.n_obs))
    if kind == "csr_result":  # a returned CSR graph record (indptr, indices, data, shape)
        return _csr((result.indptr, result.indices, result.data), result.shape)
    if kind == "csr_attr":  # a fitted CSR graph record
        record = getattr(model, what)
        return _csr((record.indptr, record.indices, record.data), record.shape)
    if kind == "args":
        return _args(args, what)
    if kind == "params":  # as Scanpy's pp.neighbors records them: the settings given, and constants
        names, constants = what
        return dict(_given(args, names), **constants)
    if kind == "attrs":
        return {name: getattr(model, attr) for name, attr in what}  # over the named attributes
    if kind == "args1":
        return args.get(what)
    if kind == "const":
        return dict(what)
    if kind == "key":
        return _key(O(None, what[0], what[1], None), args)
    if kind == "rank_genes":
        return _rank_genes(adata, args, result, what)
    if kind == "csr_result_item":  # item WHAT of a returned tuple of CSR graph records
        record = result[what]
        return _csr((record.indptr, record.indices, record.data), record.shape)
    if kind == "result_item":  # item WHAT of a returned tuple, as an array view
        return _np.asarray(result[what])
    if kind == "dict_result":  # a returned dict of arrays, each as an array view
        return {name: _np.asarray(item) for name, item in result.items()}  # over the result's keys
    if kind == "ripley_frames":
        # Squidpy's uns layout of gr.ripley (squidpy gr/_ripley.py:194-198, `_reshape_res` :203-210): each table
        # as a long frame (bins, label, stats), one block of every radius per label. A layout of the kernel's
        # arrays (the bins repeated, the labels named), no value computed here.
        bins = _np.asarray(result["bins"])
        names = adata.obs[args["cluster_key"]].cat.categories.take(_np.asarray(result["clusters"]))

        def long(values, labels, var_name):
            return _pandas.DataFrame({"bins": _np.tile(bins, len(labels)),
                                      var_name: _pandas.Categorical(_np.repeat(_np.asarray(labels), len(bins))),
                                      "stats": _np.asarray(values).reshape(-1)})

        stat = _np.asarray(result[f"{args['mode']}_stat"])
        sims = _np.asarray(result["sims_stat"])
        return {f"{args['mode']}_stat": long(stat, names, args["cluster_key"]),
                "sims_stat": long(sims, _np.arange(sims.shape[0]), "simulations"),
                "bins": bins, "pvalues": _np.asarray(result["pvalues"])}
    if kind == "spatial_meta":  # Squidpy's uns[key_added + '_neighbors']
        # the params of the builder that ran (api-gaps-sc; squidpy gr/neighbors.py:195-200 kNN, :253-258 radius,
        # :323-328 Delaunay, :373-380 grid): an interval radius as a list, a lone radius with Delaunay as None
        radius = args["radius"]
        if isinstance(radius, (tuple, list)):
            radius = list(radius)
        if args["coord_type"] == "grid":
            params = {"coord_type": "grid", "n_neighbors": args["n_neighs"], "n_rings": args["n_rings"],
                      "delaunay": args["delaunay"], "transform": args["transform"]}
        elif args["delaunay"]:
            params = {"coord_type": "generic", "radius": radius if isinstance(radius, list) else None,
                      "transform": args["transform"]}
        elif radius is not None:
            params = {"coord_type": "generic", "radius": radius, "transform": args["transform"]}
        else:
            params = {"coord_type": "generic", "n_neighbors": args["n_neighs"], "transform": args["transform"]}
        return {"connectivities_key": args["key_added"] + "_connectivities",
                "distances_key": args["key_added"] + "_distances", "params": params}
    if kind == "autocorr_frame":  # Squidpy's data frame: one row per tested gene, named by var_names
        # Squidpy's columns only (squidpy gr/_ppatterns.py:496,519-521,264-266): the function's extra esda
        # randomisation columns (pval_rand, var_rand and their corrections) are left out of the frame
        index = adata.var_names.take(_np.asarray(result["genes"]))
        return _pandas.DataFrame({name: _np.asarray(item) for name, item in result.items()  # over the columns
                                  if name != "genes" and not name.startswith(("pval_rand", "var_rand"))},
                                 index=index)
    raise AssertionError(kind)


def _write(adata, args, output, item, fresh):
    if item is None:
        return
    slot = output.slot
    if slot == "X":
        if args.get("layer") is None:
            adata.X = item
        else:
            adata.layers[args["layer"]] = item
        return
    key = _key(output, args)
    if slot != "uns":
        getattr(adata, slot)[key] = item
        return
    path = key.split("/")
    if path[0] not in fresh:  # each call replaces the uns entries it writes, as Scanpy does
        if len(path) > 1:
            adata.uns[path[0]] = {}
        fresh.add(path[0])
    node = adata.uns
    for part in path[:-1]:  # over the path's parts
        node = node[part]
    node[path[-1]] = item


#: Public Mojolearn name -> the class or function, resolved on the first call of a row and kept.
_RESOLVED = {}


def _api(name):
    found = _RESOLVED.get(name)
    if found is None:
        found = _RESOLVED[name] = getattr(_ml, name)
    return found


def _run(row, args, admit=_admit):
    # `admit`: mojolearn.adapters.mudata passes its own, to run a graph or representation row on a MuData object.
    adata = admit(args["adata"], args.get("copy", False))
    args["adata"] = adata
    meta = _neighbors_meta(adata, args).get("params", {}) if any(p.inherit for p in row.params) else {}
    keywords = dict(row.fixed or {})
    for p in row.params:  # over the row's parameters
        value = args[p.name]
        if value is None and p.inherit:
            value = args[p.name] = meta.get(p.name)
        if p.target is not None and not (value is None and p.inherit):
            keywords[p.target] = value if p.admit is None or value is None else p.admit(adata, args, value)
    extra = {}
    if row.source in _KEYWORD_SOURCES:
        inputs, extra = _KEYWORD_SOURCES[row.source](adata, args)
    else:
        inputs = _SOURCES[row.source](adata, args)
    api = _api(row.api)
    if row.method is None:
        model, result = None, api(*inputs, **keywords, **extra)
    else:
        model = api(**keywords)
        result = getattr(model, row.method)(*inputs, **extra)
    fresh = set()
    for output in row.outputs:  # over the row's output slots
        _write(adata, args, output, _pack(adata, args, model, result, output.value), fresh)
    return adata if args.get("copy", False) else None


def _function(row):
    parameters = [_inspect.Parameter("adata", _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    parameters += [_inspect.Parameter(p.name, _inspect.Parameter.POSITIONAL_OR_KEYWORD if p.pos
                                      else _inspect.Parameter.KEYWORD_ONLY, default=p.default)
                   for p in row.params]  # over the row's parameters
    signature = _inspect.Signature(parameters)

    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return _run(row, dict(bound.arguments))

    call.__name__ = row.name.split(".", 1)[1]
    call.__qualname__ = row.name
    call.__module__ = __name__
    call.__signature__ = signature
    call.__doc__ = _inspect.cleandoc(row.doc)
    return call


def _namespace(prefix):
    return _Namespace(**{row.name.split(".", 1)[1]: _function(row) for row in FUNCTIONS  # over the table's rows
                         if row.lane == "main" and row.name.startswith(prefix + ".")})


#: Preprocessing, as Scanpy's ``sc.pp``: ``pp.normalize_total``, ``pp.log1p``, ``pp.highly_variable_genes``,
#: ``pp.regress_out``, ``pp.scale``, ``pp.pca``, ``pp.neighbors``, ``pp.shared_neighbors``,
#: ``pp.harmony_integrate``.
pp = _namespace("pp")
#: Tools, as Scanpy's ``sc.tl``: ``tl.umap``, ``tl.tsne``, ``tl.leiden``, ``tl.louvain``,
#: ``tl.rank_genes_groups``, ``tl.diffmap``, ``tl.paga``, ``tl.phenograph``.
tl = _namespace("tl")
#: Spatial graphs and statistics, as Squidpy's ``sq.gr``: ``gr.spatial_neighbors``, ``gr.spatial_autocorr``,
#: ``gr.nhood_enrichment``, ``gr.co_occurrence``, ``gr.ripley``.
gr = _namespace("gr")
