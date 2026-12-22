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
# the table's words), (2) wraps it onto a SingleCellData ONCE (`_wrap`: its arrays LENT, never copied), (3) writes the
# call's arguments as JSON (a value that is no JSON value is set in the container under uns '@object/<i>' and named
# {"@object": i}), (4) makes the ONE core call adapters.single_cell.run, which plans, reads, runs the estimator or
# function and writes every result into the container (core/formats/single_cell_exec.mojo), and (5) packages back
# exactly what the core says it wrote (`_package`: CSR matrices as SciPy's, codes as pandas Categoricals, uns entries
# as nested dicts, record arrays as NumPy's). The plan interpreter that was here (`_describe`, `_uns_entry`, `_read`,
# `_resolve`, `_input`, `_csr`, `_rank_genes`, `_ripley_frames`, `_pack`, `_write`, `_api`) is deleted: the core holds
# the one interpreter every language calls.
#
# THE STEP'S VIEW OF THE OBJECT (`_wrap`): what a step can read, lent as it is: X, layers, obsm, varm, obsp, varp, the
# var names, the numeric, boolean, nullable and categorical columns of obs and var (codes as the view pandas holds,
# categories as their bytes), and uns's dicts, scalars, strings and numeric arrays. Text columns, the obs names, raw
# and uns tables are not lent: no step reads them, and joining millions of names on every call is work the call did
# not have (AGENTS.md "Care"). Loops here run over the object's slots, keys and columns and the entries the core wrote,
# never over values.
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

def _run(row, args, adata=None, joint=False):
    """One call of a row: admit, wrap the object onto a SingleCellData once, the ONE core call (the core plans, reads,
    runs and writes into the container), package back what it wrote. The MuData front-end passes its admitted object
    and `joint` (the core then names it as a MuData object's own slots and applies mudata.json's refusals)."""
    copy = args.get("copy", False)
    if adata is None:
        adata = _admit(args["adata"], copy)
    objects = []
    arguments = {name: _encode(value, objects) for name, value in args.items()  # over the call's arguments
                 if name not in ("adata", "mdata")}
    data = _wrap(adata)
    for i, value in enumerate(objects):  # over the call's non-JSON values (a few)
        _set_matrix(data, "uns", "@object/%d" % i, value)
    slots, keys, forms = _core("run")(row["name"], _json.dumps(arguments), data,
                                      container_type="mudata" if joint else "anndata",
                                      modalities=[str(m) for m in adata.mod] if joint else None)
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
# the container object, the Python lifetime rule); a text column crosses as its bytes, each value NUL-ended, made by
# one join (never one object per value made here); categoricals as their codes (a view) and categories. The shape
# rules, the element kinds, the description and the file reading are the core's. Loops here run over the object's
# slots, keys and columns, never over values.

def _h5ad(name):
    """A name of the core's adapters.h5ad module (read_h5ad, SingleCellData), resolved once and kept."""
    found = _CORE.get("h5ad." + name)
    if found is None:
        module = _importlib.import_module(__package__ + ".h5ad")
        found = _CORE["h5ad." + name] = getattr(module, name)
    return found


def _text_bytes(values):
    """A text column as the container takes it: each value followed by one NUL byte, back to back (one join over
    `map(str, ...)`, no Python frame per value; audit lane w630a: was a generator expression, one Python-level step per
    value), a view of its bytes."""
    joined = ("\0".join(map(str, values)) + "\0").encode("utf-8") if len(values) else b""
    return _np.frombuffer(joined, dtype=_np.uint8)


def _lend(data, slot, key, values, **parts):
    """One element LENT to the container (copy=False: borrowed, no copy; the generated SingleCellData.set keeps the
    arrays on the container object while it holds them). Audit lane w630a: the set copies by default now, so the
    AnnData packaging asks for the borrow it promises. Lane w651: set(slot, key, data, ...) with the key required (the
    schema's order, AnnData's slot-then-key indexing): Python's generated set exists now (it was not offered, its
    required data after an optional key), and this call is that signature unchanged."""
    data.set(slot, key, values, copy=False, **parts)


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
        if _is_text(cats.dtype):
            _lend(data, slot, key, codes, categories=_text_bytes(cats), ordered=bool(column.cat.ordered))
        else:
            _lend(data, slot, key, codes, categories=_np.asarray(cats), ordered=bool(column.cat.ordered))
    elif isinstance(dtype, (_pandas.Int8Dtype, _pandas.Int16Dtype, _pandas.Int32Dtype, _pandas.Int64Dtype,
                            _pandas.UInt8Dtype, _pandas.UInt16Dtype, _pandas.UInt32Dtype, _pandas.BooleanDtype)):
        array = _pandas.array(column)
        _lend(data, slot, key, array._data, mask=array._mask,
              kind="nullable-boolean" if isinstance(dtype, _pandas.BooleanDtype) else "nullable-integer")
    elif _is_text(dtype):
        _lend(data, slot, key, _text_bytes(column), kind="string-array")
    else:
        _lend(data, slot, key, _np.asarray(column))


def _set_frame(data, slot, frame, texts=True):
    """A data frame (obs, var, raw.var): its index under key '', then each column in order; `texts` False (a step's
    view, `_wrap`): its text columns are not lent."""
    if texts:
        _set_column(data, slot, "", frame.index)
    for name in frame.columns:  # over the frame's columns
        column = frame[name]
        if texts or not _is_text(getattr(column, "dtype", None)):
            _set_column(data, slot, str(name), column)


def _set_uns(data, path, value, tables=True):
    """One uns entry by its path: a dict's members each by their own path, a scalar, a string, an array, a list of
    strings, a data frame (its index and column order, its columns below its path). `tables` False (a step's view,
    `_wrap`): data frames, record arrays and other objects are not lent."""
    if isinstance(value, _Mapping):
        if not value:
            # an empty dict (Squidpy's uns['spatial'] = {'library': {}}: a step reads its presence)
            _lend(data, "uns", path, _np.zeros(0, dtype=_np.uint8), kind="dict")
        for k, member in value.items():  # over a dict's members (metadata)
            _set_uns(data, path + "/" + str(k), member, tables)
    elif isinstance(value, str):
        _lend(data, "uns", path, _text_bytes([value]), kind="string")
    elif isinstance(value, _pandas.DataFrame):
        if tables:
            _lend(data, "uns", path, _text_bytes(value.index), categories=_text_bytes(value.columns), kind="dataframe")
            for name in value.columns:  # over the frame's columns
                _set_column(data, "uns", path + "/" + str(name), value[name])
    else:
        if not tables:
            ok, _ = _scalar(value)
            if not ok and not isinstance(value, (list, tuple, _np.ndarray)) and not _sparse.issparse(value):
                return  # an object no step reads: not in a step's view
        if _sparse.issparse(value):
            _set_matrix(data, "uns", path, value)
            return
        array = _np.asarray(value)
        if not tables and (array.dtype.names is not None or array.dtype.kind in "OSU"):
            return  # a record array or a text array: no step reads it (not in a step's view)
        if array.dtype.kind in "OSU":
            _lend(data, "uns", path, _text_bytes(array.ravel()), kind="string-array")
        else:
            _lend(data, "uns", path, array)


def _lend_object(data, obj, texts):
    """The object's slots lent to `data` (`texts` False: a step's view, module note)."""
    x = getattr(obj, "X", None)
    if x is not None:
        _set_matrix(data, "X", "", x)
    _set_frame(data, "obs", obj.obs, texts)
    _set_frame(data, "var", obj.var, texts)
    if not texts:
        _set_column(data, "var", "", obj.var.index)  # the feature names: a step's gene lookups read them
    for slot in ("obsm", "varm", "obsp", "varp", "layers"):  # over AnnData's mapping slots
        held = getattr(obj, slot, None)  # (a MuData object's layers are None: its modalities hold them)
        for key, value in (held.items() if held is not None else ()):  # over the slot's entries
            _set_matrix(data, slot, str(key), value)
    for key, value in obj.uns.items():  # over uns's entries (metadata)
        _set_uns(data, str(key), value, texts)
    raw = getattr(obj, "raw", None)
    if texts and raw is not None:
        _set_matrix(data, "raw.X", "", raw.X)
        _set_frame(data, "raw.var", raw.var)
        for key, value in raw.varm.items():  # over raw.varm's entries
            _set_matrix(data, "raw.varm", str(key), value)


def _wrap(obj):
    """A step's view of an AnnData (or a MuData object's own slots) as a SingleCellData, its arrays lent (module
    note): once per call."""
    data = _h5ad("SingleCellData")()
    _lend_object(data, obj, False)
    return data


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
    _lend_object(data, adata, True)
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
    if kind == "nullable-integer":
        return _pandas.arrays.IntegerArray(_np.asarray(parts["data"]), _np.asarray(parts["mask"], dtype=bool))
    if kind == "nullable-boolean":
        return _pandas.arrays.BooleanArray(_np.asarray(parts["data"], dtype=bool),
                                           _np.asarray(parts["mask"], dtype=bool))
    return parts["data"]


def _frame(data, slot, take):
    """A data-frame slot as a pandas DataFrame: its index (key '') and its columns in order."""
    keys = list(data.keys(slot))
    index = _get(data, slot, "", take)["data"] if "" in keys else None
    columns = {k: _column(_get(data, slot, k, take)) for k in keys if k != ""}  # over the frame's columns
    return _pandas.DataFrame(columns, index=None if index is None else _pandas.Index(list(index)))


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
        elif kind == "categorical":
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
