# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# Engineering notes (lane extras-into-core, 2026-12-09; Andrew: "The [torch] and [anndata] extras: these need to be put
# into core"; before it lane old-python-core moved the old package's mojolearn.adapters.anndata onto the generated
# package, and lane core-formats its table into core/schema/adapters/anndata.json).
#
# WHAT THIS IS (lane w657, 2026-12-23, task L9 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; Andrew:
# "every integration is implemented once in Mojo ... Only the handling of language-specific objects should remain
# language-specific"). OBJECT PACKAGING ONLY. Each call (1) admits the AnnData object (type, backed mode, view, copy:
# the table's words), (2) writes the call's arguments as JSON (a value that is no JSON value is set in the container
# under uns '@object/<i>' and named {"@object": i}) and describes the object (`_describe`: keys and flags, no data),
# (3) asks the core's plan which elements the step reads (adapters.single_cell.single_cell_plan's `reads`: one C call)
# and lends EXACTLY those onto a SingleCellData (`_lend_read`: every array borrowed, never copied; the gene names
# joined once per var index, `_feature_names`, and only for a step that reads them), (4) makes the ONE core call
# adapters.single_cell.run with that description, which plans the same plan, reads in place, runs the estimator or
# function and writes every result into the container (core/formats/single_cell_exec.mojo), and (5) packages back
# exactly what the core says it wrote (`_package`: CSR matrices as SciPy's, codes as pandas Categoricals, uns entries
# as nested dicts, record arrays as NumPy's). The plan interpreter that was here (`_read`, `_resolve`, `_input`,
# `_csr`, `_rank_genes`, `_ripley_frames`, `_pack`, `_write`, `_api`) is deleted: the core holds the one interpreter
# every language calls.
#
# CARE (lane w657a, the audit of w657, whose first form lent every array, column and uns entry and joined every gene
# name on every step): per step the calls are the plan's (one) and the run's (one), one `set` per element the step
# reads (one to four), one `get(take=True)` per element it wrote; no array is copied; the only pass over values is
# the gene names' join, once per var index. Loops here run over the object's keys, the elements read and the entries
# written, never over values.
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
import sys as _sys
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
    import scipy.sparse  # an anndata dependency: the CSR container of graph results only (`_matrix`)
    return anndata, numpy, pandas, scipy.sparse


_anndata, _np, _pandas, _sparse = _import_anndata()

from .. import _runtime  # noqa: E402  (after the refusal above, so a missing anndata is named first)
from .._generated_adapters import FRAMEWORK_ADAPTERS as _TABLES  # noqa: E402

TABLE = _TABLES["anndata"]
# lane api-fix (api-parity2-a row 43): the old public name of the adapter's function table (old adapters/anndata.py
# :188, a tuple of Row records); the same table under both names, its form the core manifest's
FUNCTIONS = TABLE
__doc__ = TABLE.get("doc", __doc__)
__all__ = ["pp", "tl", "gr", "TABLE", "FUNCTIONS", "read_h5ad", "as_single_cell_data", "as_anndata"]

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


# ---------------------------------------------------------------------------------------------------- the arguments

def _scalar(value):
    """(True, the JSON scalar) of a value (None, bool, str, a Python or NumPy number), else (False, None)."""
    if value is None or isinstance(value, (bool, str)):
        return True, value
    if isinstance(value, (_np.bool_, _np.number)):
        return True, value.item()
    if isinstance(value, _numbers.Integral):
        return True, int(value)
    if isinstance(value, _numbers.Real):
        return True, float(value)
    return False, None


def _encode(value, objects):
    """An argument as JSON: a scalar or a list of scalars as it is; anything else as {"@object": i, "sparse": ...}, the
    object kept in `objects` and set in the container under uns '@object/<i>' (`_run`)."""
    ok, scalar = _scalar(value)
    if ok:
        return scalar
    if isinstance(value, (list, tuple)):
        items = [_scalar(v) for v in value]  # over the argument's items
        if all(ok for ok, _ in items):
            return [v for _, v in items]
    objects.append(value)
    return {"@object": len(objects) - 1, "sparse": _sparse.issparse(value)}


# ---------------------------------------------------------------------------------------------------- the driver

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
    """What `adata` holds, as single_cell_plan reads it (its `contents`, the anndata table's slot names): the keys of
    obsm, obsp (each graph's sparseness), layers, the obs columns (each one's categoricalness), the var columns, uns
    (its dicts' scalar metadata), and a MuData object's modality names. Keys and flags only: no element of the data is
    read. (Lane w657a: restored from the interpreter's driver, c40cf23e52 adapters/anndata.py:150-167. The core's
    scd_describe describes a CONTAINER; this describes the AnnData object, so the step learns what it reads
    before anything is lent: object access, the language's part.)"""
    obs = adata.obs
    # a MuData object has a `layers` attribute that is None (its layers are its modalities'): no layers
    layers = getattr(adata, "layers", None)
    box = {"obsm": [str(k) for k in adata.obsm.keys()],
           "obsp": {str(k): _sparse.issparse(g) for k, g in adata.obsp.items()},
           "obs": {str(c): isinstance(obs[c].dtype, _pandas.CategoricalDtype) for c in obs.columns},
           "var": [str(c) for c in adata.var.columns],
           "layers": [] if layers is None else [str(k) for k in layers.keys()],
           "uns": {str(k): _uns_entry(v) if isinstance(v, _Mapping) else True for k, v in adata.uns.items()}}
    if modalities is not None:
        box["modalities"] = list(modalities)
    return box


#: The feature names last lent, as (the pandas Index, its `_text_parts`): a pipeline of steps on one AnnData joins
#: its gene names once, not once per step (lane w657a). An Index is immutable: a new var_names is a new object, which
#: the identity test sees. One tuple, rebound whole (never two globals out of step).
_FEATURE_NAMES = (None, None)


def _feature_names(index):
    """The parts a var index is lent by (`_text_parts`), made once per Index object."""
    global _FEATURE_NAMES
    held, parts = _FEATURE_NAMES
    if held is not index:
        parts = _text_parts(index)
        _FEATURE_NAMES = (index, parts)
    return parts


def _lend_read(data, obj, slot, key):
    """One element a step reads (single_cell_plan's `reads`) lent to the container, as AnnData holds it: X or a matrix
    of layers / obsm / obsp / varm / varp, an obs or var column, the feature names (var, key ''). Indexing the object
    raises AnnData's own KeyError for a key it does not hold, as the interpreter's reads did."""
    if slot == "X":
        _set_matrix(data, "X", "", obj.X)
    elif slot in ("layers", "obsm", "obsp", "varm", "varp"):
        _set_matrix(data, slot, key, getattr(obj, slot)[key])
    elif slot == "var" and key == "":
        _set_text(data, "var", "", obj.var_names, _feature_names(obj.var_names))
    elif slot in ("obs", "var"):
        _set_column(data, slot, key, getattr(obj, slot)[key])
    else:
        raise AssertionError("the core's plan names a read this front-end does not lend: %r[%r]" % (slot, key))


def _run(row, args, adata=None, joint=False):
    """One call of a row: admit; describe the object (keys and flags) and ask the core's plan which elements the step
    reads (single_cell_plan's `reads`: one C call); lend exactly those onto a SingleCellData (every array borrowed,
    none copied); the ONE core call adapters.single_cell.run with that description (the core plans the same plan,
    reads in place, runs and writes into the container); package back what it wrote. The MuData front-end passes its
    admitted object and `joint` (the core then names it as a MuData object's own slots and applies mudata.json's
    refusals). Lane w657a: the lane's first form lent EVERY array, column and uns entry of the object and joined its
    gene names on every step, where the interpreter before it read only what the step read."""
    copy = args.get("copy", False)
    if adata is None:
        adata = _admit(args["adata"], copy)
    objects = []
    arguments = _json.dumps({name: _encode(value, objects) for name, value in args.items()  # over the call's arguments
                             if name not in ("adata", "mdata")})
    modalities = [str(m) for m in adata.mod] if joint else None
    container = "mudata" if joint else "anndata"
    contents = _json.dumps(_describe(adata, modalities))
    plan = _core("single_cell_plan")(row["name"], arguments, contents, container=container)
    if isinstance(plan, (str, bytes, bytearray)):
        plan = _json.loads(plan)
    data = _h5ad("SingleCellData")()
    for slot, key in plan["reads"]:  # over the elements the step reads (one to four)
        _lend_read(data, adata, slot, key)
    for i, value in enumerate(objects):  # over the call's non-JSON values (a few)
        _set_matrix(data, "uns", "@object/%d" % i, value)
    slots, keys, forms = _core("run")(row["name"], arguments, data, container_type=container, modalities=modalities,
                                      contents=contents)
    _package(adata, data, list(slots), list(keys), list(forms))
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


# ------------------------------------------------------------------ the native container (lane w630, task L7)
#
# OBJECT PACKAGING ONLY (docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 3): a real anndata.AnnData
# wrapped onto the core's SingleCellData (core/schema/single_cell_data.json, formats/single_cell_data.mojo), and back.
# Every array is LENT (the container borrows it: no copy of X; the generated SingleCellData.set keeps a reference on
# the container object, the Python lifetime rule); a text column crosses as Arrow's own buffers, or as its bytes with
# each value NUL-ended, read out of its str objects by one join; categoricals as their codes (a view) and categories.
# Where a value starts, what is missing, the shape rules, the element kinds, the description and the file reading are
# the core's. Loops here run over the object's
# slots, keys and columns, never over values.

def _h5ad(name):
    """A name of the core's adapters.h5ad module (read_h5ad, SingleCellData), resolved once and kept."""
    found = _CORE.get("h5ad." + name)
    if found is None:
        module = _importlib.import_module(__package__ + ".h5ad")
        found = _CORE["h5ad." + name] = getattr(module, name)
    return found


def _arrow_chunk(values):
    """The one null-free pyarrow string / large_string chunk behind an Arrow-backed pandas Index or column (pandas'
    StringDtype("pyarrow") / ArrowDtype(string), pandas 3's default str), or None. Read through pandas' own
    `__arrow_array__` (no copy for one chunk); pyarrow is never imported here."""
    array = getattr(values, "array", None)
    to_arrow = getattr(array, "__arrow_array__", None)
    if to_arrow is None or "pyarrow" not in _sys.modules:
        return None
    found = to_arrow()
    if getattr(found, "num_chunks", 1) != 1:
        return None
    chunk = found.chunk(0) if hasattr(found, "num_chunks") else found
    if chunk.null_count or str(chunk.type) not in ("string", "large_string"):
        return None
    return chunk


def _arrow_parts(chunk):
    """An Arrow string chunk's own two buffers, viewed: {"data": its bytes, "offsets": the offsets of its slice}."""
    buffers = chunk.buffers()
    if len(chunk) == 0 or buffers[1] is None:  # (an empty chunk may have no buffers at all)
        return {"data": _np.zeros(1, dtype=_np.uint8), "offsets": _np.zeros(1, dtype=_np.int64)}
    offsets = _np.frombuffer(buffers[1], dtype=_np.int64 if str(chunk.type) == "large_string" else _np.int32)
    return {"data": _np.frombuffer(buffers[2], dtype=_np.uint8) if buffers[2] is not None else _np.zeros(1, _np.uint8),
            "offsets": offsets[chunk.offset:chunk.offset + len(chunk) + 1]}


def _text_parts(values):
    """A column of str as the parts SingleCellData.set borrows it by (core/schema/single_cell_data.json), {part: value}
    with its bytes under "data"; None for a column that holds a value that is no str (`_set_text`). An Arrow-backed
    pandas Index or column LENDS ITS OWN BUFFERS (no copy, no str made: the int32 / int64 offsets of its slice and its
    bytes). Any other is Python's own str objects read out by ONE join, each value followed by a NUL, and one encode;
    the core finds the values and holds them to the stated count (a value holding a NUL is refused there). Lane w711:
    the offsets NumPy computed here (a compare, a gather, a subtract, or a running sum) are the core's."""
    chunk = _arrow_chunk(values)
    if chunk is not None:
        return _arrow_parts(chunk)
    count = len(values)
    if count == 0:
        return {"data": _np.zeros(0, dtype=_np.uint8), "shape": (0,)}
    try:
        joined = "\0".join([*values, ""])  # (the last, empty item ends the last value with its NUL)
    except TypeError:
        return None
    return {"data": _np.frombuffer(joined.encode("utf-8"), dtype=_np.uint8), "shape": (count,)}


def _set_text(data, slot, key, values, parts=None):
    """A text column put into the container: borrowed by its `parts` (`_text_parts`, or those the caller kept). A column
    that also holds values that are no str: pandas says which are missing (None, NaN, NA) and whether the column is
    really one of numbers, which is then lent as the numbers it holds; else its values go as they are, and the core
    keeps the missing ones as missing (a nullable-string-array) and refuses any other in its words. (Was: str()
    of every value, so a missing one became the text 'nan' or 'None' and a number its digits.)"""
    if parts is None:
        parts = _text_parts(values)
    if parts is not None:
        _lend(data, slot, key, kind="string-array", **parts)
        return
    if getattr(values, "dtype", None) is not None and values.dtype.kind == "S":
        data.set(slot, key, values)  # (NumPy's bytes texts: the runtime's own text array)
        return
    column = _pandas.Series(values, dtype=object)
    plain = column.infer_objects()
    if plain.dtype.kind in "biuf":
        _lend(data, slot, key, _np.asarray(plain))
        return
    held = column.to_numpy(dtype=object, copy=True)
    held[column.isna().to_numpy()] = None  # (the runtime's one word for a missing text)
    data.set(slot, key, held)


def _lend(target, slot, key, data, **parts):
    """One element LENT to the container (copy=False: borrowed, no copy; the generated SingleCellData.set keeps the
    arrays on the container object while it holds them). Audit lane w630a: the set copies by default now, so the
    AnnData packaging asks for the borrow it promises. Lane w651: set(slot, key, data, ...) with the key required (the
    schema's order, AnnData's slot-then-key indexing): Python's generated set exists now (it was not offered, its
    required data after an optional key), and this call is that signature unchanged."""
    target.set(slot, key, data, copy=False, **parts)


def _set_matrix(data, slot, key, value):
    """A matrix (X, a layer, an obsm / varm / obsp / varp entry) lent to the container: a SciPy sparse matrix as its
    CSR / CSC arrays, anything else as the NumPy array it is."""
    if _sparse.issparse(value) and value.format in ("csr", "csc"):
        _lend(data, slot, key, value.data, indices=value.indices, indptr=value.indptr,
              kind="csc_matrix" if value.format == "csc" else "csr_matrix", shape=tuple(int(n) for n in value.shape))
    elif _sparse.issparse(value):
        _refuse("TypeError: SingleCellData: %s[%r] is a SciPy %s matrix; give it as CSR or CSC" % (slot, key,
                                                                                                value.format))
    else:
        _lend(data, slot, key, _np.asarray(value))


def _is_text(dtype):
    return dtype is not None and (dtype.kind in "OSU" or isinstance(dtype, _pandas.StringDtype))


def _set_column(data, slot, key, column):
    """A data-frame column (or a frame's index, key '') lent to the container: categorical as its codes and categories,
    pandas' nullable arrays as values and mask, text as its bytes, numbers and bools as the array they are."""
    dtype = getattr(column, "dtype", None)
    if isinstance(dtype, _pandas.CategoricalDtype):
        cats = column.cat.categories
        codes = _np.asarray(column.cat.codes)
        named = {"categories": _np.asarray(cats)}
        if _is_text(cats.dtype):
            chunk = _arrow_chunk(cats)
            if chunk is not None:
                parts = _arrow_parts(chunk)
                named = {"categories": parts["data"], "category_offsets": parts["offsets"]}
            else:
                named = {"categories": cats.tolist()}  # (a list of str: the runtime's text array)
        _lend(data, slot, key, codes, ordered=bool(column.cat.ordered), **named)
    elif isinstance(dtype, (_pandas.Int8Dtype, _pandas.Int16Dtype, _pandas.Int32Dtype, _pandas.Int64Dtype,
                            _pandas.UInt8Dtype, _pandas.UInt16Dtype, _pandas.UInt32Dtype, _pandas.BooleanDtype)):
        array = _pandas.array(column)
        _lend(data, slot, key, array._data, mask=array._mask,
              kind="nullable-boolean" if isinstance(dtype, _pandas.BooleanDtype) else "nullable-integer")
    elif _is_text(dtype):
        _set_text(data, slot, key, column)
    else:
        _lend(data, slot, key, _np.asarray(column))


def _set_frame(data, slot, frame):
    """A data frame (obs, var, raw.var): its index under key '', then each column in order."""
    _set_column(data, slot, "", frame.index)
    for name in frame.columns:  # over the frame's columns
        _set_column(data, slot, str(name), frame[name])


def _set_uns(data, path, value):
    """One uns entry by its path: a dict's members each by their own path, a scalar, a string, an array, a list of
    strings, a data frame (its index and column order, its columns below its path)."""
    if isinstance(value, _Mapping):
        if not value:
            # an empty dict (Squidpy's uns['spatial'] = {'library': {}})
            _lend(data, "uns", path, _np.zeros(0, dtype=_np.uint8), kind="dict")
        for k, member in value.items():  # over a dict's members (metadata)
            _set_uns(data, path + "/" + str(k), member)
    elif isinstance(value, str):
        data.set("uns", path, [value], kind="string")
    elif isinstance(value, _pandas.DataFrame):
        # (its index as the values it holds, numbers as numbers; its column order as the names their columns are set by)
        index = value.index
        parts = _text_parts(index) if _is_text(index.dtype) else None
        if parts is None:
            # (uint8 data of a frame is its text's bytes: a uint8 index goes as its ints)
            parts = {"data": index.tolist() if index.dtype == _np.uint8 else _np.asarray(index)}
        _lend(data, "uns", path, categories=[str(name) for name in value.columns], kind="dataframe", **parts)
        for name in value.columns:  # over the frame's columns
            _set_column(data, "uns", path + "/" + str(name), value[name])
    elif _sparse.issparse(value):
        _set_matrix(data, "uns", path, value)
    else:
        array = _np.asarray(value)
        if array.dtype.kind in "OSU":
            _set_text(data, "uns", path, array.ravel())
        else:
            _lend(data, "uns", path, array)


def _lend_object(data, obj):
    """The object's slots lent to `data` (as_single_cell_data). (Lane w657a: the `texts` switch of a step's whole-object
    view is gone with that view: a step lends only what it reads, `_lend_read`.)"""
    x = getattr(obj, "X", None)
    if x is not None:
        _set_matrix(data, "X", "", x)
    _set_frame(data, "obs", obj.obs)
    _set_frame(data, "var", obj.var)
    for slot in ("obsm", "varm", "obsp", "varp", "layers"):  # over AnnData's mapping slots
        held = getattr(obj, slot, None)
        for key, value in (held.items() if held is not None else ()):  # over the slot's entries
            _set_matrix(data, slot, str(key), value)
    for key, value in obj.uns.items():  # over uns's entries (metadata)
        _set_uns(data, str(key), value)
    raw = getattr(obj, "raw", None)
    if raw is not None:
        _set_matrix(data, "raw.X", "", raw.X)
        _set_frame(data, "raw.var", raw.var)
        for key, value in raw.varm.items():  # over raw.varm's entries
            _set_matrix(data, "raw.varm", str(key), value)


def as_single_cell_data(adata):
    """Wrap an :class:`anndata.AnnData` onto a Mojolearn ``SingleCellData`` without copying its arrays.

    X, the layers, obsm, varm, obsp, varp, the numeric and categorical columns of obs and var, uns and raw are lent to
    the container as the arrays AnnData holds (SciPy CSR / CSC matrices as their three arrays); text (the obs and var
    names, string columns, categories) is passed as its UTF-8 bytes. The container keeps the AnnData's arrays alive
    while it holds them; change them in place only if the container should see the change.

    Parameters
    ----------
    adata : anndata.AnnData
        The object to wrap (in memory: a backed object is refused).

    Returns
    -------
    SingleCellData
    """
    if not isinstance(adata, _anndata.AnnData):
        _refuse(_ADMISSION["type_text"], type=type(adata).__name__)
    if adata.isbacked:
        _refuse(_ADMISSION["backed_text"])
    data = _h5ad("SingleCellData")()
    _lend_object(data, adata)
    return data


def _get(data, slot, key, take):
    return data.get(slot, key, take=take)


def _matrix(parts):
    """An element's parts as the object AnnData holds: a SciPy CSR / CSC matrix, else the NumPy array."""
    if parts["kind"] in ("csr_matrix", "csc_matrix"):
        make = _sparse.csr_matrix if parts["kind"] == "csr_matrix" else _sparse.csc_matrix
        return make((parts["data"], parts["indices"], parts["indptr"]), shape=tuple(int(n) for n in parts["shape"]))
    return parts["data"]


def _column(parts):
    """An element's parts as a pandas column: Categorical from its codes, a nullable array from values and mask, text
    as its strings, numbers as they are."""
    kind = parts["kind"]
    if kind == "categorical":
        return _pandas.Categorical.from_codes(parts["data"], categories=list(parts["categories"]),
                                              ordered=bool(int(parts["ordered"])))
    # (a mask and a nullable-boolean's values are bool arrays: the core answers them so whatever they were stored as)
    if kind == "nullable-integer":
        return _pandas.arrays.IntegerArray(_np.asarray(parts["data"]), _np.asarray(parts["mask"]))
    if kind == "nullable-boolean":
        return _pandas.arrays.BooleanArray(_np.asarray(parts["data"]), _np.asarray(parts["mask"]))
    if kind == "nullable-string-array":
        # (pandas' own string array with its NA where the mask says so; the mask was dropped here)
        return _pandas.Series(list(parts["data"]), dtype="string").mask(_np.asarray(parts["mask"])).array
    return parts["data"]


def _frame(data, slot, take):
    """A data-frame slot as a pandas DataFrame: its index (key '') and its columns in order."""
    keys = list(data.keys(slot))
    index = _get(data, slot, "", take)["data"] if "" in keys else None
    columns = {k: _column(_get(data, slot, k, take)) for k in keys if k != ""}  # over the frame's columns
    # (lane w669: the index straight from get's array of str, which the core's TEXT answer made in one split; was a
    # list() of it first, a second pass making a Python list)
    return _pandas.DataFrame(columns, index=None if index is None else _pandas.Index(index))


def _uns(data, take, root=None):
    """uns as AnnData holds it: nested dicts by path; a data frame stored in uns rebuilt from its columns. `root`: only
    the entries under that top-level key (a step's answer, `_package`)."""
    out = {}
    frames = []
    for path in data.keys("uns"):  # over uns's paths, in order
        if root is not None and path != root and not path.startswith(root + "/"):
            continue
        parts = _get(data, "uns", path, take)
        names = path.split("/")
        holder = out
        for name in names[:-1]:  # over the path's parents (the nesting depth)
            holder = holder.setdefault(name, {})
        kind = parts["kind"]
        if kind == "dict":
            holder.setdefault(names[-1], {})
        elif kind == "dataframe":
            holder.setdefault(names[-1], {})
            frames.append((path, list(parts["data"]), list(parts["categories"])))
        elif kind == "string":
            holder[names[-1]] = parts["data"][0] if len(parts["data"]) else ""
        elif kind == "numeric-scalar":
            holder[names[-1]] = _np.asarray(parts["data"]).item()
        elif kind == "string-array":
            holder[names[-1]] = _np.asarray(list(parts["data"]), dtype=object)
        elif kind == "categorical" or kind.startswith("nullable"):
            holder[names[-1]] = _column(parts)
        else:
            holder[names[-1]] = _matrix(parts) if kind in ("csr_matrix", "csc_matrix") else parts["data"]
    for path, index, order in reversed(frames):  # over uns's data frames, innermost first
        names = path.split("/")
        holder = out
        for name in names[:-1]:  # over the path's parents
            holder = holder[name]
        members = holder[names[-1]]
        holder[names[-1]] = _pandas.DataFrame({c: members[c] for c in order},  # over the frame's columns
                                              index=_pandas.Index(index) if len(index) else None)
    return out


def _package(obj, data, slots, keys, forms):
    """The entries the core wrote (adapters.single_cell.run's answer) put into the object where Scanpy keeps them,
    each taken out of the container without a copy: an element as SciPy's CSR matrix, a pandas Categorical or the
    NumPy array; an uns entry as its nested dicts (the whole top-level key replaced, as Scanpy writes it); an uns table
    Scanpy stores as a record array as NumPy's. Loops over the entries written."""
    for slot, key, form in zip(slots, keys, forms):  # over the entries the step wrote (a few)
        if form == "uns":
            obj.uns[key] = _uns(data, True, root=key)[key]
        elif form == "element":
            parts = _get(data, slot, key, True)
            if slot == "X":
                obj.X = _matrix(parts)
            elif slot in ("obs", "var"):
                getattr(obj, slot)[key] = _column(parts)
            else:
                getattr(obj, slot)[key] = _matrix(parts)
    for slot, key, form in zip(slots, keys, forms):  # over the entries the step wrote: its record arrays
        if form == "recarray":
            names = key.split("/")
            holder = obj.uns
            for name in names[:-1]:  # over the path's parents
                holder = holder[name]
            frame = holder[names[-1]]
            holder[names[-1]] = _np.rec.fromarrays([_np.asarray(frame[c]) for c in frame.columns],  # over its groups
                                                   names=[str(c) for c in frame.columns])


def as_anndata(data, *, take=False):
    """The :class:`anndata.AnnData` of a Mojolearn ``SingleCellData``.

    Parameters
    ----------
    data : SingleCellData
        The container (from ``read_h5ad`` or ``as_single_cell_data``).
    take : bool, default False
        Hand the container's own arrays to the AnnData without a copy, emptying the container; False copies them.

    Returns
    -------
    anndata.AnnData
    """
    obs = _frame(data, "obs", take)
    var = _frame(data, "var", take)
    x = _matrix(_get(data, "X", "", take)) if "" in data.keys("X") else None
    mapped = {slot: {k: _matrix(_get(data, slot, k, take)) for k in data.keys(slot)}  # over the slot's keys
              for slot in ("obsm", "varm", "obsp", "varp", "layers")}  # over AnnData's mapping slots
    adata = _anndata.AnnData(X=x, obs=obs, var=var, uns=_uns(data, take), **mapped)
    if "" in data.keys("raw.X"):
        raw_var = _frame(data, "raw.var", take)
        raw_varm = {k: _matrix(_get(data, "raw.varm", k, take)) for k in data.keys("raw.varm")}  # over raw.varm
        adata.raw = _anndata.AnnData(X=_matrix(_get(data, "raw.X", "", take)), obs=obs[[]], var=raw_var,
                                     varm=raw_varm)
    return adata


def read_h5ad(filename, backed=None, *, as_sparse=(), as_sparse_fmt=None, chunk_size=None):
    """Read an .h5ad file into an :class:`anndata.AnnData`, with Mojolearn's own reader (no h5py).

    The file is read by the core (``mojolearn.adapters.h5ad.read_h5ad``, the same reader every language uses) and its
    arrays handed to the AnnData without a copy. Only an in-memory object is made: ``backed`` must be None.

    Parameters
    ----------
    filename : str or os.PathLike
        The .h5ad file.
    backed : None
        anndata's backed mode, which this reader does not offer (use ``anndata.read_h5ad`` for a backed object).
    as_sparse, as_sparse_fmt, chunk_size
        anndata's conversion options, which this reader does not offer; leave them at their defaults.

    Returns
    -------
    anndata.AnnData
    """
    if backed is not None:
        _refuse("NotImplementedError: mojolearn.adapters.anndata.read_h5ad reads the whole file into memory (backed=None);"
                " for a backed object use anndata.read_h5ad(filename, backed=%r)" % (backed,))
    if tuple(as_sparse) or as_sparse_fmt is not None or chunk_size is not None:
        _refuse("NotImplementedError: mojolearn.adapters.anndata.read_h5ad keeps each element as the file stores it; "
                "as_sparse, as_sparse_fmt and chunk_size are not offered")
    return as_anndata(_h5ad("read_h5ad")(str(filename)), take=True)
