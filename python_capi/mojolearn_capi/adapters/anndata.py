# SPDX-License-Identifier: Apache-2.0
#
# Engineering notes (lane old-python-core, 2026-12-08: the old package's mojolearn.adapters.anndata,
# bindings/mojolearn/adapters/anndata.py, last held at 78147d0095, moved onto the generated package).
#
# WHAT THIS IS. A front-end ("Framework adapters are the same API in another format"): it computes nothing. Each
# function UNPACKS arrays from the AnnData object (X or a layer, an obsm array, an obsp graph, obs category codes or
# columns), makes ONE call of a public Mojolearn estimator or function, and PACKS the returned arrays into the slots
# Scanpy writes. NumPy only for zero-copy views, the record arrays of rank_genes_groups (a layout of the kernel's
# rows), and the 0/1 -> bool column of HighlyVariableGenes; pandas only to wrap codes as categoricals; scipy.sparse
# only as the CSR container of graph results. Loops run over the table's rows, parameters and output slots, never
# over data.
#
# ONE TABLE, IN THE CORE. Every row (Scanpy name -> estimator, its input form, its parameters with Scanpy's names and
# defaults, constant keywords, output slots), every refusal text and every slot rule is the core's table
# (core/schema/adapters/anndata.json, through the manifest into _generated_adapters.FRAMEWORK_ADAPTERS). This file
# implements the NAMED forms the table refers to ("sources", "reads", "rules", "packers"); it holds no default, no
# rename and no refusal wording of its own. A row whose `lane` is not "main" is not exposed.
"""Run Mojolearn on AnnData objects, with Scanpy's function and slot names.

``mojolearn.adapters.anndata`` gives an :class:`anndata.AnnData` the same Mojolearn estimators the rest of the
library offers, called the way Scanpy calls its own functions: ``pp.normalize_total(adata)``, ``pp.pca(adata)``,
``pp.neighbors(adata)``, ``tl.leiden(adata)``, ``tl.umap(adata)``, and the spatial functions the way Squidpy calls
them: ``gr.spatial_neighbors(adata)``, ``gr.nhood_enrichment(adata, "cluster")``. Each function reads its input from
the AnnData object, runs one Mojolearn estimator, and writes the results where Scanpy writes them.

The functions modify ``adata`` in place and return None; with ``copy=True`` they work on a copy and return it.
Computation is float32, as everywhere in Mojolearn. Importing ``mojolearn`` never imports anndata; this module needs
it (``pip install "mojolearn[anndata]"``). Scanpy is not needed.
"""
import inspect as _inspect
from types import SimpleNamespace as _Namespace

from ._optional import refuse_missing as _refuse_missing


def _import_anndata():
    try:
        import anndata
    except ImportError as exc:
        # the import name, as the old adapter said it ("... needs anndata.", e8b04101e1^ adapters/anndata.py:91;
        # lane parity-tests restored it from the ported test_anndata_adapter.py)
        _refuse_missing(exc, "anndata", feature=__name__, package="anndata", extra="anndata")
    import numpy
    import pandas  # an anndata dependency: present whenever anndata imports
    import scipy.sparse  # an anndata dependency: the CSR container of graph results only (`_csr`)
    return anndata, numpy, pandas, scipy.sparse


_anndata, _np, _pandas, _sparse = _import_anndata()

from .. import _runtime  # noqa: E402  (after the refusal above, so a missing anndata is named first)
from .._generated_adapters import FRAMEWORK_ADAPTERS as _TABLES  # noqa: E402

TABLE = _TABLES["anndata"]
__doc__ = TABLE.get("doc", __doc__)
__all__ = ["pp", "tl", "gr", "TABLE"]

_READS = TABLE["reads"]
_SOURCE_WORDS = TABLE["sources"]
_RULES = TABLE["rules"]
_ADMISSION = TABLE["admission"]


def _refuse(text, **names):
    """Raise the table's refusal `text` (its class word first, "ValueError: ...") with `names` filled in."""
    raise _runtime._exception(text.format(**names))


def _value(v):
    """A JSON default of the table as Python's ({"float": "inf"} for infinity; a list as a tuple stays a list)."""
    if isinstance(v, dict) and set(v) == {"float"}:
        return float(v["float"])
    return v


# ---------------------------------------------------------------------------------------------------- admission

def _admit(adata, copy):
    """The AnnData object the call works on (type, backed mode, views): the table's `admission`."""
    if not isinstance(adata, _anndata.AnnData):
        _refuse(_ADMISSION["type_text"], type=type(adata).__name__)
    if adata.isbacked:
        _refuse(_ADMISSION["backed_text"])
    if copy:
        return adata.copy()
    if adata.is_view:
        _refuse(_ADMISSION["view_text"])
    return adata


# ---------------------------------------------------------------------------------------------------- reads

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
    return rep if n_pcs is None else rep[:, :n_pcs]  # a column view, never a copy


def _graph(adata, args):
    graph = args.get("adjacency")
    if graph is None and args.get("obsp") is not None:
        graph = adata.obsp[args["obsp"]]
    if graph is None:
        key = _neighbors_meta(adata, args).get("connectivities_key", "connectivities")
        if key not in adata.obsp:
            _refuse(_READS["graph"]["missing_text"], key=key)
        graph = adata.obsp[key]
    if args.get("use_weights", True):
        return graph
    if not hasattr(graph, "indptr"):
        _refuse(_READS["graph"]["dense_unweighted_text"])
    return (graph.indptr, graph.indices, graph.shape[0])  # every edge weighs 1: the (indptr, indices, n) form


def _knn(adata, args):
    key = _neighbors_meta(adata, args).get("distances_key", "distances")
    if key not in adata.obsp:
        _refuse(_READS["knn"]["missing_text"], key=key)
    return adata.obsp[key]


def _codes(adata, key):
    words = _READS["codes"]
    if key is None:
        _refuse(words["none_text"])
    if key not in adata.obs:
        _refuse(words["missing_text"], key=key)
    column = adata.obs[key]
    if not isinstance(column.dtype, _pandas.CategoricalDtype):
        _refuse(words["not_categorical_text"], key=key)
    return column.cat.codes.to_numpy()


def _batches(adata, key):
    if key is None or isinstance(key, str):
        return _codes(adata, key)
    return [_codes(adata, k) for k in key]  # over obs keys (Harmony's covariates)


def _covariates(adata, keys):
    if keys is None:
        _refuse(_READS["covariates"]["none_text"])
    # audit runtime-decisions (extras-into-core leftover 1): each obs column as the frame holds it, a covariate column of
    # the call's y (`_runtime._Columns`); the core stacks them once (core/member_call_forms.mojo
    # `member_call_columns`). Was `obs[keys].to_numpy()`, pandas' stacking of the columns here
    return _runtime._Columns(adata.obs[key].to_numpy()
                             for key in ([keys] if isinstance(keys, str) else list(keys)))  # over obs keys


def _spatial_graph(adata, args):
    return adata.obsp[args.get("connectivity_key") or "spatial_connectivities"]


def _paga_groups(adata, args):
    if args.get("use_rna_velocity"):
        _refuse(_SOURCE_WORDS["knn+groups"]["paga_groups"]["refusals"][0]["text"])
    if args.get("groups") is None:
        args["groups"] = "leiden" if "leiden" in adata.obs else "louvain"
    return _codes(adata, args["groups"])


def _umap_inputs(adata, args):
    key = _neighbors_meta(adata, args).get("connectivities_key", "connectivities")
    if key not in adata.obsp:
        return (_representation(adata, args),), {}
    init = args.get("init_pos")
    rows = _representation(adata, args) if isinstance(init, str) and init == "pca" else None
    return (rows,), {"graph": adata.obsp[key]}


def _spatial_nb_inputs(adata, args):
    if args.get("library_key") is not None:
        _refuse(_SOURCE_WORDS["spatial_nb"]["refusals"][0]["text"])
    coord_type = args.get("coord_type")
    if coord_type is None:
        coord_type = args["coord_type"] = "grid" if "spatial" in adata.uns else "generic"
    return (adata.obsm[args["spatial_key"]],), {"coord_type": coord_type}


def _autocorr_inputs(adata, args):
    refusals = _SOURCE_WORDS["autocorr"]["refusals"]
    if args.get("attr", "X") != "X":
        _refuse(refusals[0]["text"], attr=args["attr"])
    if args.get("use_raw"):
        _refuse(refusals[1]["text"])
    genes = args.get("genes")
    if genes is None and "highly_variable" in adata.var:
        genes = adata.var_names[adata.var["highly_variable"].to_numpy(dtype=bool)]
    columns = None
    if genes is not None:
        names = [genes] if isinstance(genes, str) else list(genes)
        columns = adata.var_names.get_indexer(names)
        unknown = [name for name, at in zip(names, columns) if at < 0]  # over the named genes (admission)
        if unknown:
            _refuse(refusals[2]["text"], unknown=unknown[:5])
        columns = [int(at) for at in columns]  # over the named genes
    args["_uns_key"] = "moranI" if args.get("mode") == "moran" else "gearyC"
    return (_matrix(adata, args), adata.obsp[args["connectivity_key"]]), {"genes": columns}


#: The table's input forms ("sources") -> the positional arguments of the one call.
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
    "X+batch+labels": lambda adata, args: (
        _matrix(adata, args),
        None if args.get("batch_key") is None else _codes(adata, args["batch_key"]),
        None if args.get("labels_key") is None else _codes(adata, args["labels_key"])),
    "rep+batch": lambda adata, args: (adata.obsm[args["basis"]], _batches(adata, args["key"])),
}
#: The input forms that also give keywords: form -> (adata, args) -> (positional, keywords).
_KEYWORD_SOURCES = {"umap": _umap_inputs, "spatial_nb": _spatial_nb_inputs, "autocorr": _autocorr_inputs}


# ---------------------------------------------------------------------------------------------------- rules

def _reference_code(adata, args, value):
    if value == "rest":
        return value
    categories = adata.obs[args["groupby"]].cat.categories
    if value not in categories:
        _refuse(_RULES["reference_code"]["text"], value=value, groupby=args["groupby"])
    return int(categories.get_loc(value))


def _groups_codes(adata, args, value):
    if isinstance(value, str) and value == "all":
        return value
    if isinstance(value, str):
        value = [value]
    return [_reference_code(adata, args, v) for v in value]  # over the named groups (admission)


def _library_codes(adata, args, value):
    return _codes(adata, value)


def _objective_function(adata, args, value):
    refusals = _RULES["objective_function"]["refusals"]
    flavor = args.get("flavor")
    if flavor not in (None, "leidenalg", "igraph"):
        _refuse(refusals[0]["text"], flavor=flavor)
    if flavor == "igraph" and args.get("partition_type") is not None:
        _refuse(refusals[1]["text"])
    if flavor == "igraph" and args.get("directed"):
        _refuse(refusals[2]["text"])
    if args.get("restrict_to") is not None:
        _refuse(refusals[3]["text"])
    given = args.get("partition_type")
    if given is None:
        return value
    if value != "modularity":
        _refuse(refusals[4]["text"])
    return given


def _init_pos(adata, args, value):
    if isinstance(value, str) and value in adata.obsm:
        return adata.obsm[value]
    return value


_RULE_FUNCTIONS = {"reference_code": _reference_code, "groups_codes": _groups_codes,
                   "library_codes": _library_codes, "objective_function": _objective_function,
                   "init_pos": _init_pos}


# ---------------------------------------------------------------------------------------------------- packers

def _key(output, args):
    template = output["key"] if output.get("added") is None or args.get("key_added") is None else output["added"]
    return template.format(**args)


def _args(args, names):
    return {n: args.get(n) for n in names}  # over parameter names


def _given(args, names):
    return {n: args[n] for n in names if args.get(n) is not None}  # over parameter names


def _csr(buffers, shape):
    """A graph result (indptr, indices, data) as the SciPy CSR container AnnData stores (zero-copy views)."""
    indptr, indices, data = buffers
    return _sparse.csr_matrix((_np.asarray(data), _np.asarray(indices), _np.asarray(indptr)), shape=tuple(shape))


def _record(record):
    """A CSR record answered by the core (a result object with indptr / indices / data / shape, or a mapping)."""
    if isinstance(record, dict):
        return (record["indptr"], record["indices"], record["data"]), record["shape"]
    return (record.indptr, record.indices, record.data), record.shape


def _rank_genes(adata, args, result, names):
    categories = adata.obs[args["groupby"]].cat.categories
    groups = list(_pandas.Categorical.from_codes(_np.asarray(result["groups"]), categories=categories).astype(str))
    value = {"params": dict(_args(args, names), use_raw=False)}
    value["names"] = _np.rec.fromarrays(adata.var_names.to_numpy().take(_np.asarray(result["names"])), names=groups)
    for stat in ("scores", "pvals", "pvals_adj", "logfoldchanges"):  # over the four statistics
        if stat in result:
            value[stat] = _np.rec.fromarrays(_np.asarray(result[stat]), names=groups)
    if "pts" in result:
        pts_groups = list(_pandas.Categorical.from_codes(_np.asarray(result["pts_groups"]),
                                                         categories=categories).astype(str))
        for stat in ("pts", "pts_rest"):  # over the two frames
            if stat in result:
                value[stat] = _pandas.DataFrame(_np.asarray(result[stat]).T, index=adata.var_names,
                                                columns=pts_groups)
    return value


def _ripley_frames(adata, args, result):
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


def _spatial_meta(args):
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


def _pack(adata, args, model, result, value):
    kind, what = value
    if kind == "result":
        return result if hasattr(result, "indptr") else _np.asarray(result)
    if kind in ("attr", "attr?"):
        item = getattr(model, what, None) if kind == "attr?" else getattr(model, what)
        return None if item is None else _np.asarray(item)
    if kind == "attr_T":
        return _np.asarray(getattr(model, what)).T
    if kind == "mask":
        return _np.asarray(getattr(model, what)).astype(bool)
    if kind == "label_values":
        return _pandas.Categorical(_np.asarray(model.labels_))
    if kind == "labels":
        return _pandas.Categorical.from_codes(_np.asarray(model.labels_),
                                              categories=_pandas.RangeIndex(model.n_communities_).astype(str))
    if kind == "csr_item":
        return _csr(result[what], (adata.n_obs, adata.n_obs))
    if kind == "csr_result":
        return _csr(*_record(result))
    if kind == "csr_attr":
        return _csr(*_record(getattr(model, what)))
    if kind == "args":
        return _args(args, what)
    if kind == "params":
        names, constants = what
        return dict(_given(args, names), **constants)
    if kind == "attrs":
        return {name: getattr(model, attr) for name, attr in what}  # over the named attributes
    if kind == "args1":
        return args.get(what)
    if kind == "const":
        return dict(what)
    if kind == "key":
        return _key({"key": what[0], "added": what[1]}, args)
    if kind == "rank_genes":
        return _rank_genes(adata, args, result, what)
    if kind == "csr_result_item":
        return _csr(*_record(result[what]))
    if kind == "result_item":
        return _np.asarray(result[what])
    if kind == "dict_result":
        return {name: _np.asarray(item) for name, item in result.items()}  # over the result's keys
    if kind == "ripley_frames":
        return _ripley_frames(adata, args, result)
    if kind == "spatial_meta":
        return _spatial_meta(args)
    if kind == "autocorr_frame":
        index = adata.var_names.take(_np.asarray(result["genes"]))
        return _pandas.DataFrame({name: _np.asarray(item) for name, item in result.items()  # over the columns
                                  if name != "genes" and not name.startswith(("pval_rand", "var_rand"))},
                                 index=index)
    raise AssertionError("the AnnData table names a packer this front-end does not know: %r" % (kind,))


def _write(adata, args, output, item, fresh):
    if item is None:
        return
    slot = output["slot"]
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


# ---------------------------------------------------------------------------------------------------- the driver

_RESOLVED = {}


def _api(name):
    """The public class or function of the generated package, resolved on the first call of a row and kept."""
    found = _RESOLVED.get(name)
    if found is None:
        import importlib
        found = _RESOLVED[name] = getattr(importlib.import_module(__package__.rsplit(".", 1)[0]), name)
    return found


def _run(row, args, admit=_admit):
    """One call of a row: admit, read the inputs, ONE estimator or function call, write the outputs. `admit`: the
    MuData front-end passes its own."""
    adata = admit(args["adata"], args.get("copy", False))
    args["adata"] = adata
    params = row["params"]
    meta = _neighbors_meta(adata, args).get("params", {}) if any(p.get("inherit") for p in params) else {}
    keywords = dict(row.get("fixed") or {})
    for p in params:  # over the row's parameters
        value = args[p["name"]]
        if value is None and p.get("inherit"):
            value = args[p["name"]] = meta.get(p["name"])
        target = p.get("target")
        if target is not None and not (value is None and p.get("inherit")):
            rule = p.get("rule")
            keywords[target] = value if rule is None or value is None else _RULE_FUNCTIONS[rule](adata, args, value)
    extra = {}
    if row["source"] in _KEYWORD_SOURCES:
        inputs, extra = _KEYWORD_SOURCES[row["source"]](adata, args)
    else:
        inputs = _SOURCES[row["source"]](adata, args)
    api = _api(row["api"])
    if row.get("method") is None:
        model, result = None, api(*inputs, **keywords, **extra)
    else:
        model = api(**keywords)
        result = getattr(model, row["method"])(*inputs, **extra)
    fresh = set()
    for output in row["outputs"]:  # over the row's output slots
        _write(adata, args, output, _pack(adata, args, model, result, output["value"]), fresh)
    return adata if args.get("copy", False) else None


def _signature(row):
    parameters = [_inspect.Parameter("adata", _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    parameters += [_inspect.Parameter(p["name"], _inspect.Parameter.POSITIONAL_OR_KEYWORD if p.get("pos")
                                      else _inspect.Parameter.KEYWORD_ONLY, default=_value(p.get("default")))
                   for p in row["params"]]  # over the row's parameters
    return _inspect.Signature(parameters)


def _function(row):
    signature = _signature(row)

    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return _run(row, dict(bound.arguments))

    call.__name__ = row["name"].split(".", 1)[1]
    call.__qualname__ = row["name"]
    call.__module__ = __name__
    call.__signature__ = signature
    call.__doc__ = row.get("doc", "")
    return call


#: The table's rows that are exposed (lane "main"), by name.
ROWS = {row["name"]: row for row in TABLE["functions"] if row.get("lane") == "main"}


def _namespace(prefix):
    return _Namespace(**{name.split(".", 1)[1]: _function(row) for name, row in ROWS.items()  # over the rows
                         if name.startswith(prefix + ".")})


#: Preprocessing, as Scanpy's ``sc.pp``.
pp = _namespace("pp")
#: Tools, as Scanpy's ``sc.tl``.
tl = _namespace("tl")
#: Spatial graphs and statistics, as Squidpy's ``sq.gr``.
gr = _namespace("gr")
