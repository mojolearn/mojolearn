# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# Engineering notes (lane extras-into-core, 2026-12-09; Andrew: "The [torch] and [anndata] extras: these need to be put
# into core"; before it lane old-python-core moved the old package's mojolearn.adapters.anndata onto the generated
# package, and lane core-formats its table into core/schema/adapters/anndata.json).
#
# WHAT THIS IS. A front-end ("Framework adapters are the same API in another format") that decides nothing. Each call
# (1) admits the AnnData object (type, backed mode, view, copy: the table's words), (2) DESCRIBES it (the keys of its
# slots, which obs columns are categorical, which graphs are sparse, the scalar metadata in uns) and writes the call's
# arguments as JSON (an argument that is no JSON value travels as {"@object": i}), (3) asks the core for the PLAN
# (adapters.single_cell.single_cell_plan with the container word "anndata" / "mudata": every default, inherited
# neighbors parameter, rule, input choice, refusal, key and uns reset, decided in core/formats/single_cell_plan.mojo,
# ONE plan for every container, from the core's tables), (4) makes the READS the plan names
#
# CONTAINER ACCESS that is true only of AnnData and stays here (the R front-end does its own for a
# SingleCellExperiment): the admission (anndata's type, backed mode and views), describing pandas columns as
# categorical or not, reading a categorical column as its codes and categories, a backed or sparse X as AnnData holds
# it, writing pandas Categoricals, SciPy CSR graphs, NumPy record arrays and pandas frames into the slots.
# (a matrix, an embedding's columns, a graph or its structure, a categorical column's codes, obs columns, and names'
# positions through the core's name_positions), (5) makes the ONE estimator or function call the plan names, and (6)
# writes each result where the plan says, wrapped in the container AnnData stores (a CSR matrix, a categorical, a
# record array, a data frame; Ripley's long frames laid out by the core's long_frame).
#
# Loops here run over the call's arguments, the container's keys, the plan's reads and outputs and a result's named
# fields, never over data. NumPy only for zero-copy views and the record arrays of rank_genes_groups (a layout of the
# kernel's rows); pandas only to wrap codes as categoricals and results as frames; scipy.sparse only as the CSR
# container of graph results.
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
import importlib as _importlib
import inspect as _inspect
import json as _json
import numbers as _numbers
from collections.abc import Mapping as _Mapping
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
# lane api-fix (api-parity2-a row 43): the old public name of the adapter's function table (old adapters/anndata.py
# :188, a tuple of Row records); the same table under both names, its form the core manifest's
FUNCTIONS = TABLE
__doc__ = TABLE.get("doc", __doc__)
__all__ = ["pp", "tl", "gr", "TABLE", "FUNCTIONS"]

_ADMISSION = TABLE["admission"]


def _refuse(text, **names):
    """Raise the table's refusal `text` (its class word first, "ValueError: ...") with `names` filled in."""
    raise _runtime._exception(text.format(**names))


def _value(v):
    """A JSON default of the table as Python's value ({"float": "inf"} for infinity): the signatures' defaults."""
    if isinstance(v, dict) and set(v) == {"float"}:
        return float(v["float"])
    return v


_CORE = {}


def _core(name):
    """A function of the core's adapters.single_cell module (the generated package's), resolved once and kept."""
    found = _CORE.get(name)
    if found is None:
        module = _importlib.import_module(__package__ + ".single_cell")
        found = _CORE[name] = getattr(module, name)
    return found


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


# ---------------------------------------------------------------------------------------------------- the description

def _scalar(value):
    """(True, the JSON scalar) of a metadata value (None, bool, str, a Python or NumPy number), else (False, None)."""
    if value is None or isinstance(value, (bool, str)):
        return True, value
    if isinstance(value, (_np.bool_, _np.number)):
        return True, value.item()
    if isinstance(value, _numbers.Integral):
        return True, int(value)
    if isinstance(value, _numbers.Real):
        return True, float(value)
    return False, None


def _uns_entry(entry):
    """An uns dict as the plan reads it: its scalar members, and the scalar members of its dict members."""
    out = {}
    for key, member in entry.items():  # over the entry's members (metadata, not data)
        ok, value = _scalar(member)
        if ok:
            out[str(key)] = value
        elif isinstance(member, _Mapping):
            inner = {}
            for k, m in member.items():  # over a dict member's members (metadata)
                ok, value = _scalar(m)
                if ok:
                    inner[str(k)] = value
            out[str(key)] = inner
    return out


def _describe(adata, modalities=None):
    """What `adata` holds, as single_cell_plan reads it (its `contents`, under the anndata table's slot names): the
    keys of obsm, obsp (each graph's sparseness),
    layers, the obs columns (each one's categoricalness), the var columns, uns (its dicts' scalar metadata), and a
    MuData object's modality names. Keys and flags only: no element of the data is read."""
    obs = adata.obs
    # a MuData object has a `layers` attribute that is None (its layers are its modalities'): no layers, as an object
    # without the attribute (was `hasattr(adata, "layers")`, then None.keys() on every joint call)
    layers = getattr(adata, "layers", None)
    box = {"obsm": [str(k) for k in adata.obsm.keys()],
           "obsp": {str(k): hasattr(g, "indptr") for k, g in adata.obsp.items()},
           "obs": {str(c): isinstance(obs[c].dtype, _pandas.CategoricalDtype) for c in obs.columns},
           "var": [str(c) for c in adata.var.columns],
           "layers": [] if layers is None else [str(k) for k in layers.keys()],
           "uns": {str(k): _uns_entry(v) if isinstance(v, _Mapping) else True for k, v in adata.uns.items()}}
    if modalities is not None:
        box["modalities"] = [str(m) for m in modalities]
    return box


def _encode(value, objects):
    """An argument as JSON: a scalar or a list of scalars as it is; anything else as {"@object": i, "sparse": ...}, the
    object kept in `objects` and handed back where the plan names it."""
    ok, scalar = _scalar(value)
    if ok:
        return scalar
    if isinstance(value, (list, tuple)):
        items = [_scalar(v) for v in value]  # over the argument's items
        if all(ok for ok, _ in items):
            return [v for _, v in items]
    objects.append(value)
    return {"@object": len(objects) - 1, "sparse": hasattr(value, "indptr")}


# ---------------------------------------------------------------------------------------------------- the reads

def _slot_get(adata, slot, key):
    """The container's slot (the plan's word: X, layers, obsm, obsp, obs, var, uns), or its member `key`."""
    held = getattr(adata, slot)
    return held if key is None else held[key]


def _read(adata, op, objects):
    """One READ the plan names (core/formats/single_cell_plan.mojo, THE PLAN): the container's slot, as it is. The
    slot names are the plan's (the anndata / mudata table of core/schema/adapters/single_cell_containers.json)."""
    kind = op["@read"]
    if kind in ("matrix", "embedding", "graph"):
        return _slot_get(adata, op["slot"], op["key"])
    if kind == "rep":
        rep = _slot_get(adata, op["slot"], op["key"])
        return rep if op["columns"] is None else rep[:, :op["columns"]]  # a column view, never a copy
    if kind == "structure":
        graph = _resolve(adata, op["graph"], objects)
        return (graph.indptr, graph.indices, graph.shape[0])  # every edge weighs 1
    if kind == "codes":
        # AnnData only: a categorical obs column's codes (pandas' own; their categories are the labels)
        return _slot_get(adata, op["slot"], op["key"]).cat.codes.to_numpy()
    if kind == "columns":
        # each column as the frame holds it; the core stacks them once (`_runtime._Columns`,
        # core/member_call_forms.mojo `member_call_columns`). Was `frame[keys].to_numpy()`, pandas' stacking here
        frame = getattr(adata, op["slot"])
        return _runtime._Columns(frame[key].to_numpy() for key in op["keys"])  # over the read's keys
    if kind == "positions":
        where = op["in"]
        index = (adata.var_names if where == "features"
                 else _slot_get(adata, where["slot"], where["categories"]).cat.categories)
        mask = None
        if op["mask"] is not None:
            # the column as NumPy's bool array (the frame's own host array); the core takes a boolean mask as it is
            # (lane w603: was viewed as uint8 here, a conversion the core now owns for every language)
            mask = _slot_get(adata, op["mask"]["slot"], op["mask"]["key"]).to_numpy(dtype=bool)
        names = op["names"]
        names = None if names is None else [str(n) for n in names]  # as texts
        if where == "features":
            # feature names answer positions (name_positions)
            positions = _core("name_positions")(index.astype(str).tolist(), names=names, mask=mask,
                                                missing_text=op["text"])
        else:
            # a column's categories answer their codes (category_codes: values; the plan gives them no mask)
            positions = _core("category_codes")(index.astype(str).tolist(), names=names, missing_text=op["text"])
        positions = _np.asarray(positions)
        return int(positions[0]) if op["one"] else positions.tolist()
    raise AssertionError("the core's AnnData plan names a read this front-end does not know: %r" % (kind,))


def _resolve(adata, value, objects):
    """A plan value as the call's value: a READ made, an @object marker as the caller's object, a JSON value as it is."""
    if isinstance(value, dict):
        if "@object" in value:
            return objects[value["@object"]]
        if "@read" in value:
            return _read(adata, value, objects)
        return {k: _resolve(adata, v, objects) for k, v in value.items()}  # over a JSON object's members
    if isinstance(value, list):
        return [_resolve(adata, v, objects) for v in value]  # over a JSON list's items
    return value


def _input(adata, value, objects):
    """One positional input of the plan. A LIST OF READS (the plan's `batches`: one codes read per obs key, Harmony's
    several batch covariates) is one input given as its columns (`_runtime._Columns`): each code vector goes as it is
    held and the core stacks them once into the (n_obs, n_keys) matrix Harmony takes (core/member_call_forms.mojo
    `member_call_columns`). It was a Python list of the vectors, which the runtime laid out as ONE (n_keys, n_obs)
    array: "Harmony: batch has 2 labels for 180 rows". Any other value as `_resolve` makes it."""
    if isinstance(value, list) and value and all(isinstance(v, dict) and "@read" in v for v in value):
        return _runtime._Columns(_read(adata, v, objects) for v in value)  # over the named obs keys
    return _resolve(adata, value, objects)


# ---------------------------------------------------------------------------------------------------- the containers

def _csr(record, shape=None):
    """A CSR graph the core answered as the SciPy CSR container AnnData stores (zero-copy views of its arrays). The
    record is read by its field names, whatever it is: the runtime's SparseOutput (data, indices, indptr, shape), its
    CSR result record (indptr, indices, data, shape) or a mapping of them. `shape`: the plan's, else the record's own.
    (Was `_csr(buffers, shape)` unpacking a 3-tuple (indptr, indices, data) plus `_record`: neighbors_graph's items are
    SparseOutput records of four fields, so the unpack failed; one reader by name serves every csr pack.)"""
    if isinstance(record, _Mapping):
        data, indices, indptr, own = record["data"], record["indices"], record["indptr"], record.get("shape")
    else:
        data, indices, indptr, own = record.data, record.indices, record.indptr, getattr(record, "shape", None)
    shape = own if shape is None else shape
    return _sparse.csr_matrix((_np.asarray(data), _np.asarray(indices), _np.asarray(indptr)), shape=tuple(shape))


def _rank_genes(adata, pack, result):
    """Scanpy's uns layout of rank_genes_groups: the record arrays named by the groups (the categories of obs[groupby]
    at the result's codes), the pts frames; the params the core's plan gave. The column is read from the slot the plan
    names (its cell_columns slot), as every read is."""
    categories = getattr(adata, pack["slot"])[pack["groupby"]].cat.categories
    groups = list(categories.take(_np.asarray(result["groups"])).astype(str))
    value = {"params": dict(pack["params"])}
    value["names"] = _np.rec.fromarrays(adata.var_names.to_numpy().take(_np.asarray(result["names"])), names=groups)
    for stat in ("scores", "pvals", "pvals_adj", "logfoldchanges"):  # over the four statistics
        if stat in result:
            value[stat] = _np.rec.fromarrays(_np.asarray(result[stat]), names=groups)
    if "pts" in result:
        pts_groups = list(categories.take(_np.asarray(result["pts_groups"])).astype(str))
        for stat in ("pts", "pts_rest"):  # over the two frames
            if stat in result:
                value[stat] = _pandas.DataFrame(_np.asarray(result[stat]).T, index=adata.var_names,
                                                columns=pts_groups)
    return value


def _ripley_frames(adata, pack, result):
    """Squidpy's uns layout of gr.ripley: the long frames laid out by the core's long_frame (bins repeated per row, the
    row index repeated per bin, the values in row order), the rows named by the clusters' categories."""
    mode, cluster_key = pack["mode"], pack["cluster_key"]
    bins = _np.asarray(result["bins"])
    names = getattr(adata, pack["slot"])[cluster_key].cat.categories.take(_np.asarray(result["clusters"]))
    long_frame = _core("long_frame")

    def frame(values, var_name, labels):
        tiled, rows, flat = long_frame(_np.asarray(values), bins)
        rows = _np.asarray(rows)
        return _pandas.DataFrame({"bins": _np.asarray(tiled),
                                  var_name: _pandas.Categorical(rows if labels is None else labels.take(rows)),
                                  "stats": _np.asarray(flat)})

    return {mode + "_stat": frame(result[mode + "_stat"], cluster_key, names),
            "sims_stat": frame(result["sims_stat"], "simulations", None),
            "bins": bins, "pvalues": _np.asarray(result["pvalues"])}


def _pack(adata, pack, model, result, objects):
    """One output's value: the plan's JSON answer, or the result wrapped in the container AnnData stores."""
    kind = pack["kind"]
    what = pack.get("what")
    if kind == "json":
        return _resolve(adata, pack["value"], objects)
    if kind == "result":
        if hasattr(result, "indptr"):
            # a sparse answer: the matrix class X came in (SciPy's, as the runtime answers a SciPy X), kept as it is; a
            # CSR record (the runtime's SparseOutput, a named tuple, when it cannot rebuild X's class) wrapped as CSR,
            # never written into the slot as a bare record. One type test per call, no SciPy call
            return _csr(result) if isinstance(result, tuple) else result
        return _np.asarray(result)
    if kind in ("attr", "attr?"):
        item = getattr(model, what, None) if kind == "attr?" else getattr(model, what)
        if item is None:
            return None
        item = _np.asarray(item)
        # an optional statistic the fit did not make is answered EMPTY by the core ("empty when there is none":
        # HighlyVariableGenes' highly_variable_nbatches_ without batches, highly_variable_rank_ outside seurat_v3):
        # nothing is written, as for None (was: the empty array went to var, "Length of values (0) does not match
        # length of index"). One length test per optional output
        return None if kind == "attr?" and item.size == 0 else item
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
        return _csr(result)
    if kind == "csr_attr":
        return _csr(getattr(model, what))
    if kind == "csr_result_item":
        return _csr(result[what])
    if kind == "result_item":
        return _np.asarray(result[what])
    if kind == "dict_result":
        return {name: _np.asarray(item) for name, item in result.items()}  # over the result's keys
    if kind == "attrs":
        return {name: getattr(model, attr) for name, attr in what}  # over the named attributes
    if kind == "rank_genes":
        return _rank_genes(adata, pack, result)
    if kind == "ripley_frames":
        return _ripley_frames(adata, pack, result)
    if kind == "autocorr_frame":
        drop, prefixes = set(pack["drop"]), tuple(pack["drop_prefixes"])
        index = adata.var_names.take(_np.asarray(result["genes"]))
        return _pandas.DataFrame({name: _np.asarray(item) for name, item in result.items()  # over the columns
                                  if name not in drop and not name.startswith(prefixes)}, index=index)
    raise AssertionError("the core's AnnData plan names a pack this front-end does not know: %r" % (kind,))


def _write(adata, output, item):
    """One output written where the plan says (an uns path's first part reset when the plan says so)."""
    if item is None:
        return
    slot = output["slot"]
    if output["key"] is None:
        setattr(adata, slot, item)  # the slot itself (X)
        return
    path = output.get("path")
    if path is None:
        getattr(adata, slot)[output["key"]] = item
        return
    node = getattr(adata, slot)  # the metadata role's slot (uns): a nested path
    if output["reset"]:
        node[path[0]] = {}
    for part in path[:-1]:  # over the path's parts
        node = node[part]
    node[path[-1]] = item


# ---------------------------------------------------------------------------------------------------- the driver

_RESOLVED = {}


def _api(name):
    """The public class or function of the generated package, resolved on the first call of a row and kept."""
    found = _RESOLVED.get(name)
    if found is None:
        found = _RESOLVED[name] = getattr(_importlib.import_module(__package__.rsplit(".", 1)[0]), name)
    return found


def _run(row, args, adata=None, joint=False):
    """One call of a row: admit, describe, the core's plan, its reads, ONE estimator or function call, its writes. The
    MuData front-end passes its admitted object and `joint` (the plan then applies mudata.json's refusals and reads the
    MuData object's own slots)."""
    copy = args.get("copy", False)
    if adata is None:
        adata = _admit(args["adata"], copy)
    objects = []
    arguments = {name: _encode(value, objects) for name, value in args.items()  # over the call's arguments
                 if name not in ("adata", "mdata")}
    contents = _describe(adata, list(adata.mod) if joint else None)
    plan = _core("single_cell_plan")(row["name"], _json.dumps(arguments), _json.dumps(contents),
                                     container="mudata" if joint else "anndata")
    if isinstance(plan, (str, bytes, bytearray)):
        plan = _json.loads(plan)
    # the reads in the old driver's order: the rules' (keywords), then the method keywords' (gr.spatial_autocorr's
    # gene positions, refused before X or the graph is read), then the positional inputs
    keywords = _resolve(adata, plan["keywords"], objects)
    extra = _resolve(adata, plan["extra"], objects)
    inputs = [_input(adata, value, objects) for value in plan["inputs"]]  # over the plan's positional inputs (a few)
    api = _api(plan["api"])
    if plan["method"] is None:
        model, result = None, api(*inputs, **keywords, **extra)
    else:
        model = api(**keywords)
        result = getattr(model, plan["method"])(*inputs, **extra)
    for output in plan["outputs"]:  # over the plan's output slots
        _write(adata, output, _pack(adata, output["pack"], model, result, objects))
    return adata if copy else None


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
