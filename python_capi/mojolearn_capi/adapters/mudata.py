# SPDX-License-Identifier: Apache-2.0
#
# Engineering notes (lane old-python-core, 2026-12-08: the old package's mojolearn.adapters.mudata,
# bindings/mojolearn/adapters/mudata.py, last held at 78147d0095, moved onto the generated package). Every function
# of the AnnData front-end under the same name with one more keyword, `mod`; the joint input forms, the refusal texts,
# the slots updated and the doc assembly are the core's table (core/schema/adapters/mudata.json, through the
# manifest); none is typed here. It computes nothing.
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
_JOINT_SOURCES = frozenset(TABLE["joint_sources"])
_NOT_OFFERED = TABLE["not_offered"]
_JOINT = TABLE["joint"]
_DOC = TABLE["doc_rule"]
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


def _admitted(mdata, copy):
    return mdata  # `_on_mdata` admits (and copies) before it runs the row


def _modality(mdata, mod):
    if mod not in mdata.mod:
        _refuse(TABLE["modality_text"], mod=mod, modalities=list(mdata.mod))
    return mdata.mod[mod]


def _why(name):
    why = _NOT_OFFERED.get(name)
    return "" if why is None else "; " + why


def _joint_input(row, mdata, arguments):
    """The refusals of a row run on the MuData object itself, before any work (the table's `joint`)."""
    source = row["source"]
    if source == "umap":
        key = _ad._neighbors_meta(mdata, arguments).get("connectivities_key", "connectivities")
        source = "rep" if key not in mdata.obsp else "umap"
    if source == "rep":
        use_rep = arguments.get("use_rep")
        if use_rep is None and any(p["name"] == "use_rep" and p.get("inherit") for p in row["params"]):
            use_rep = _ad._neighbors_meta(mdata, arguments).get("params", {}).get("use_rep")
        if use_rep is None or use_rep == "X":
            _refuse(_JOINT["rep"]["text"], row=row["name"], why=_why(row["name"]))
    elif source == "graph" and arguments.get("adjacency") is None:
        key = _ad._neighbors_meta(mdata, arguments).get("connectivities_key", "connectivities")
        if key not in mdata.obsp:
            _refuse(_JOINT["graph"]["text"], key=key, why=_why(row["name"]),
                    adjacency=" or pass adjacency=" if "adjacency" in arguments else "")


def _on_modality(function, updates, mdata, mod, arguments):
    copy = arguments.pop("copy")
    mdata = _admit(mdata, copy)
    function(_modality(mdata, mod), copy=False, **arguments)  # one call of the AnnData front-end, in place
    for update in updates:  # update_obs / update_var: the joint annotation the row wrote
        getattr(mdata, update)()
    return mdata if copy else None


def _on_mdata(row, mdata, arguments):
    copy = arguments["copy"]
    mdata = _admit(mdata, copy)
    _joint_input(row, mdata, arguments)
    arguments.update(adata=mdata, copy=False)
    _ad._run(row, arguments, _admitted)  # the AnnData front-end's driver, the same row, on the MuData slots
    return mdata if copy else None


def _doc(row, joint):
    head, _, rest = _inspect.cleandoc(row.get("doc", "")).partition("\n")
    where = _DOC["where_joint"] if joint else _DOC["where_matrix"]
    parameter = _DOC["mod_parameter"].format(joint=_DOC["joint"] if joint else "",
                                             joint_text=_DOC["joint_text"] if joint else "")
    return head + "\n\n" + where + "\n" + rest.replace("adata : AnnData", "mdata : MuData\n" + parameter, 1)


def _function(row):
    namespace, short = row["name"].split(".", 1)
    target = getattr(getattr(_ad, namespace), short)
    joint = row["source"] in _JOINT_SOURCES
    parameters = list(_inspect.signature(target).parameters.values())[1:]
    first = next(i for i, p in enumerate(parameters) if p.kind is _inspect.Parameter.KEYWORD_ONLY)
    parameters.insert(first, _inspect.Parameter("mod", _inspect.Parameter.KEYWORD_ONLY, default=None))
    signature = _inspect.Signature([_inspect.Parameter("mdata", _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
                                   + parameters)
    slots = {output["slot"] for output in row["outputs"]}  # over the row's output slots
    updates = tuple(update for slot, update in TABLE["updates"].items() if slot in slots)

    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        mdata, mod = arguments.pop("mdata"), arguments.pop("mod")
        if mod is not None:
            return _on_modality(target, updates, mdata, mod, arguments)
        _mudata_type(mdata)
        if not joint:
            _refuse(TABLE["matrix_text"], row=row["name"], modalities=list(mdata.mod))
        return _on_mdata(row, mdata, arguments)

    call.__name__ = short
    call.__qualname__ = row["name"]
    call.__module__ = __name__
    call.__signature__ = signature
    call.__doc__ = _doc(row, joint)
    return call


def intersect_obs(mdata):
    mdata = _admit(mdata, False)
    modalities = list(mdata.mod.items())
    for name, adata in modalities:  # over the modalities
        if not isinstance(adata, _ad._anndata.AnnData):
            _refuse(_CONTAINERS["pp.intersect_obs"]["refusals"][0]["text"], name=name, type=type(adata).__name__)
    common = None
    for _, adata in modalities:  # over the modalities: pandas' own Index.intersection
        common = adata.obs_names if common is None else common.intersection(adata.obs_names, sort=False)
    for _, adata in modalities:  # over the modalities
        if adata.n_obs != len(common):
            adata._inplace_subset_obs(adata.obs_names.isin(common))  # AnnData's own in-place selection
    mdata.update_obs()


_CONTAINERS = {f["name"]: f for f in TABLE["functions"]}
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
