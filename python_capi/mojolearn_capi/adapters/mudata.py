# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# Engineering notes (lane extras-into-core, 2026-12-09; before it lane old-python-core moved the old package's
# mojolearn.adapters.mudata onto the generated package). Every function of the AnnData front-end under the same name
# with one more keyword, `mod`. It decides nothing: on a modality it is one call of the AnnData front-end and the
# MuData object's own update methods for the slots the row writes; on the MuData object itself it is the AnnData
# driver with `joint` (lane w657: its own slots wrapped onto a SingleCellData and the step run by the core,
# adapters.single_cell.run with container_type 'mudata' and the modalities), where the core's plan applies mudata.json's refusals (a row
# that reads a modality's matrix, a missing joint representation or graph); `pp.intersect_obs` asks the core which
# cells every modality holds (adapters.single_cell.intersect_names) and subsets with AnnData's own selection. The
# refusal texts, the slots' update methods and the docstrings (assembled by the generator) are the core's table
# (core/schema/adapters/mudata.json, through the manifest).
"""Run Mojolearn on MuData objects, one modality at a time or on the joint slots."""
import inspect as _inspect
from types import SimpleNamespace as _Namespace

from ._optional import refuse_missing as _refuse_missing


def _import_mudata():
    try:
        import mudata
    except ImportError as exc:
        _refuse_missing(exc, "mudata", feature=__name__, package="mudata", extra="anndata")
    return mudata


_mudata = _import_mudata()

from . import anndata as _ad  # noqa: E402  (after the refusal above, so a missing mudata is named first)
from .._generated_adapters import FRAMEWORK_ADAPTERS as _TABLES  # noqa: E402

TABLE = _TABLES["mudata"]
__doc__ = TABLE.get("doc", __doc__)
__all__ = ["pp", "tl", "TABLE"]

_ADMISSION = TABLE["admission"]
_DOCS = TABLE.get("docs") or {}
_refuse = _ad._refuse


def _mudata_type(mdata):
    if not isinstance(mdata, _mudata.MuData):
        _refuse(_ADMISSION["type_text"], type=type(mdata).__name__)


def _admit(mdata, copy):
    _mudata_type(mdata)
    if mdata.isbacked:
        _refuse(_ADMISSION["backed_text"])
    if copy:
        return mdata.copy()
    if mdata.is_view:
        _refuse(_ADMISSION["view_text"])
    return mdata


def _modality(mdata, mod):
    if mod not in mdata.mod:
        _refuse(TABLE["modality_text"], mod=mod, modalities=list(mdata.mod))
    return mdata.mod[mod]


def _on_modality(function, updates, mdata, mod, arguments):
    copy = arguments.pop("copy")
    mdata = _admit(mdata, copy)
    function(_modality(mdata, mod), copy=False, **arguments)  # one call of the AnnData front-end, in place
    for update in updates:  # update_obs / update_var: the joint annotation the row wrote
        getattr(mdata, update)()
    return mdata if copy else None


def _function(row):
    namespace, short = row["name"].split(".", 1)
    target = getattr(getattr(_ad, namespace), short)
    parameters = list(_inspect.signature(target).parameters.values())[1:]
    first = next(i for i, p in enumerate(parameters) if p.kind is _inspect.Parameter.KEYWORD_ONLY)
    parameters.insert(first, _inspect.Parameter("mod", _inspect.Parameter.KEYWORD_ONLY, default=None))
    signature = _inspect.Signature([_inspect.Parameter("mdata", _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
                                   + parameters)
    # the MuData object's update method of each slot the row writes (the table's `updates`), resolved once here
    slots = {output["slot"] for output in row["outputs"]}  # over the row's output slots
    updates = tuple(update for slot, update in TABLE["updates"].items() if slot in slots)

    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        mdata, mod = arguments.pop("mdata"), arguments.pop("mod")
        if mod is not None:
            return _on_modality(target, updates, mdata, mod, arguments)
        copy = arguments.get("copy", False)
        mdata = _admit(mdata, copy)
        _ad._run(row, arguments, adata=mdata, joint=True)  # the core plans on mdata's own slots (its refusals first)
        return mdata if copy else None

    call.__name__ = short
    call.__qualname__ = row["name"]
    call.__module__ = __name__
    call.__signature__ = signature
    call.__doc__ = _DOCS.get(row["name"], row.get("doc", ""))
    return call


_CONTAINERS = {f["name"]: f for f in TABLE["functions"]}


def intersect_obs(mdata):
    mdata = _admit(mdata, False)
    modalities = list(mdata.mod.items())
    for name, adata in modalities:  # over the modalities
        if not isinstance(adata, _ad._anndata.AnnData):
            _refuse(_CONTAINERS["pp.intersect_obs"]["refusals"][0]["text"], name=name, type=type(adata).__name__)
    # lane w663 (task L2; w663a): every modality's obs names in ONE list, one modality after another, which the runtime
    # sends as ONE TEXT COLUMN (`_texts_value`: one join, one encode, offsets by one running sum, all in C). An object
    # Index of str gives its own str objects (`tolist`, `map(str, ...)` returns each str itself: no new object, no
    # Python frame per name); a name of another type is made its str as `.astype(str)` made it. Was `.astype(str)
    # .tolist()` (a new Index and a new str per name); lane w663's NumPy str array padded every name to the longest
    # one, four bytes a character, then encoded and gathered it (a copy of every modality, then a concatenate)
    names, counts = [], []
    for _, adata in modalities:  # over the modalities
        names.extend(map(str, adata.obs_names.tolist()))
        counts.append(adata.n_obs)
    keep, starts, subset = _ad._core("intersect_names")(names, _ad._np.asarray(counts, dtype=_ad._np.int64))
    keep = _ad._np.asarray(keep).view(_ad._np.bool_)  # one byte per name: a view, no copy
    starts, subset = _ad._np.asarray(starts), _ad._np.asarray(subset)
    for k, (_, adata) in enumerate(modalities):  # over the modalities
        if subset[k]:
            adata._inplace_subset_obs(keep[starts[k]:starts[k + 1]])  # AnnData's own in-place selection
    mdata.update_obs()


intersect_obs.__doc__ = _CONTAINERS["pp.intersect_obs"].get("doc")
intersect_obs.__qualname__ = "pp.intersect_obs"


def _namespace(prefix, extra=()):
    functions = {name.split(".", 1)[1]: _function(row) for name, row in _ad.ROWS.items()  # over the table's rows
                 if name.startswith(prefix + ".")}
    functions.update(extra)
    return _Namespace(**functions)


#: Preprocessing: every ``pp`` function of :mod:`mojolearn.adapters.anndata` (with ``mod``), and
#: ``pp.intersect_obs``.
pp = _namespace("pp", {"intersect_obs": intersect_obs})
#: Tools: every ``tl`` function of :mod:`mojolearn.adapters.anndata` (with ``mod``).
tl = _namespace("tl")
