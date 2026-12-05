# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# Engineering notes (lane mudata-1, 2026-11-28; Andrew: the adapters are OPTIONAL, "so it won't pollute core
# experience"). One extra for both front-ends (Andrew, 2026-11-28): `mojolearn[anndata]` installs anndata and mudata
# (a small pure-Python package over anndata). adapters/anndata.py never imports mudata, so it works with anndata alone;
# this module refuses by name without mudata, pointing at that extra.
#
# WHAT THIS IS. The MuData front-end, on top of the AnnData front-end (adapters/anndata.py), in the sense of AGENTS.md
# "Framework adapters are the same API in another format": it computes nothing and holds no logic of its own beyond
# admission. Every function of the AnnData front-end's table is here under the same name with one more keyword, `mod`:
#   - mod="rna": ONE call of the AnnData front-end's function on `mdata.mod["rna"]`, in place, then the MuData
#     object's own update of the joint annotation the row wrote (`update_obs` for an obs write, `update_var` for a var
#     write; nothing for X, obsm, obsp or uns, which the MuData object does not mirror).
#   - mod=None, for the rows whose input is a representation, a graph or obs columns (`_JOINT_SOURCES`): the AnnData
#     front-end's own driver (`anndata._run`, the same row of its table) on the MuData object's own obsm, obsp, obs and
#     uns, as Scanpy runs on a MuData. A row that reads a matrix (X or a layer) needs `mod`.
# `pp.intersect_obs` is the container's own selection: pandas' Index.intersection of the modalities' obs_names, each
# modality subset in place by its obs_names.isin (AnnData's `_inplace_subset_obs`, the call Scanpy's filters make),
# then `mdata.update_obs()`, as muon does. No arithmetic on data, no loop or comprehension over values; the loops run
# over modalities, parameters and table rows (model structure).
#
# NOT WRITTEN (kernel gaps; none is computed in Python): muon's multimodal `pp.neighbors` (weighted nearest
# neighbours), `tl.mofa` (MOFA+), the multiplex `tl.leiden` / `tl.louvain` over the modalities' graphs, `tl.snf`.
# What each kernel would need is in the lane mudata-1 report (the user guide documents only what is live). At the
# MuData level `pp.neighbors` needs a named joint representation (`use_rep=`, or the one pp.neighbors recorded) and
# refuses otherwise, naming the gap, so a muon call never silently means a different method. `tl.umap` lays out the
# joint graph `mdata.obsp` holds (lane sc-umap-graph-1: UMAP's layout stage on a supplied graph), and without one
# needs a named joint representation as `pp.neighbors` does.
#
# QUALIFICATION. As the AnnData front-end: no identity lanes, verifier rows or sabotage arms; boundary tests
# (bindings/mojolearn/tests/test_mudata_adapter.py) and the installed-wheel smoke phase `mudata` of
# tools/adapter_wheel_smoke.py (tools/check_mudata_adapter.py). Nothing in the package imports this module, and
# `python -m mojolearn verify` (`_families.load_all`) does not load it.
"""Run Mojolearn on MuData objects, one modality at a time or on the joint slots.

``mojolearn.adapters.mudata`` gives a :class:`mudata.MuData` (several
modalities, such as ``mdata.mod['rna']``, ``['prot']`` and ``['atac']``,
over shared cells) the functions of :mod:`mojolearn.adapters.anndata`, under
the same names, with one more keyword, ``mod``:

- ``pp.pca(mdata, mod="rna")`` runs on the modality ``mdata.mod['rna']``
  exactly as ``mojolearn.adapters.anndata.pp.pca`` runs on an AnnData object,
  writes that modality's slots, and updates ``mdata``'s joint annotations;
- ``tl.leiden(mdata)`` (no ``mod``) runs on ``mdata``'s own slots: its joint
  graph ``mdata.obsp['connectivities']``, a joint representation in
  ``mdata.obsm``, its ``obs`` columns. This is offered for the functions that
  read a representation or a graph: ``pp.neighbors`` (with a named
  ``use_rep``), ``tl.umap`` (the joint graph in ``mdata.obsp``, else a named
  ``use_rep``), ``tl.tsne``, ``pp.shared_neighbors``,
  ``pp.harmony_integrate``, ``tl.leiden``, ``tl.louvain``, ``tl.diffmap``
  and ``tl.paga``.

``pp.intersect_obs(mdata)`` keeps the cells present in every modality, as
muon's function of that name.

Reading and writing ``.h5mu`` files is mudata's own job::

    import mudata
    from mojolearn.adapters.mudata import pp, tl

    mdata = mudata.read_h5mu("pbmc_citeseq.h5mu")
    pp.intersect_obs(mdata)
    pp.normalize_total(mdata, mod="rna", target_sum=1e4)
    pp.log1p(mdata, mod="rna")
    pp.pca(mdata, mod="rna", n_comps=30)
    pp.neighbors(mdata, mod="rna")
    tl.leiden(mdata, mod="rna")
    mdata.write_h5mu("pbmc_citeseq_mojolearn.h5mu")

The functions modify ``mdata`` in place and return None; with ``copy=True``
they work on a copy of the whole MuData object and return it. A view is
accepted with ``copy=True``; an object opened in backed mode is refused: read
it with ``mudata.read_h5mu(path)``.

Importing ``mojolearn`` never imports mudata. This module needs mudata and
anndata, which ``pip install "mojolearn[anndata]"`` installs together, and
refuses with that install hint when mudata is missing. muon and Scanpy are
not needed.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
"""
import inspect as _inspect
from types import SimpleNamespace as _Namespace

__all__ = ["pp", "tl"]


def _import_mudata():
    try:
        import mudata
    except ImportError as exc:
        from .._optional import refuse_missing as _refuse_missing
        _refuse_missing(exc, "mudata", feature="mojolearn.adapters.mudata", package="mudata", extra="anndata")
    return mudata


_mudata = _import_mudata()

from . import anndata as _ad  # noqa: E402  (after the refusal above, so a missing mudata is named first)

#: The input forms of the AnnData front-end's table (`anndata._SOURCES`) that read only obsm, obsp, obs and uns:
#: their rows also run on the MuData object's own slots (mod=None).
_JOINT_SOURCES = frozenset({"rep", "rep+batch", "graph", "knn", "knn+groups", "umap"})

#: Row name -> why its muon namesake is not this function at the MuData level (the refusal names it).
_NOT_OFFERED = {
    "pp.neighbors": "muon's multimodal pp.neighbors (weighted nearest neighbours across modalities) is not offered",
    "tl.umap": "a joint graph in mdata.obsp (such as muon's weighted nearest neighbour graph) is laid out when present",
    "tl.leiden": "clustering the modalities' graphs together (muon's multiplex tl.leiden) is not offered",
    "tl.louvain": "clustering the modalities' graphs together (muon's multiplex tl.louvain) is not offered",
}


# ---------------------------------------------------------------------------------------------------- admission

def _mudata_type(mdata):
    if not isinstance(mdata, _mudata.MuData):
        raise TypeError(f"expected a mudata.MuData, got {type(mdata).__name__} (for an AnnData object use "
                        "mojolearn.adapters.anndata)")


def _admit(mdata, copy):
    """The MuData object the call works on (UNPACK: type, backed mode, views); the AnnData front-end's `_admit`
    for a MuData."""
    _mudata_type(mdata)
    if mdata.isbacked:
        raise ValueError("mdata is opened in backed mode; read it into memory first with mudata.read_h5mu(path)")
    if copy:
        return mdata.copy()
    if mdata.is_view:
        raise ValueError("mdata is a view of another MuData object; pass copy=True, or make it an object of its "
                         "own first: mdata = mdata[...].copy()")
    return mdata


def _admitted(mdata, copy):
    # `_on_mdata` admits (and copies) before it runs the row; the driver takes the object as it is.
    return mdata


def _modality(mdata, mod):
    if mod not in mdata.mod:
        raise ValueError(f"mdata has no modality {mod!r}; its modalities are {list(mdata.mod)}")
    return mdata.mod[mod]


def _joint_input(row, mdata, arguments):
    """Refusals of a row run on the MuData object itself, before any work: a representation row needs a named joint
    representation (the MuData object has no X), a graph row a joint graph. tl.umap (source "umap") lays out the
    joint graph `mdata.obsp` holds; without one it reads a named joint representation, as a representation row."""
    source = row.source
    if source == "umap":
        key = _ad._neighbors_meta(mdata, arguments).get("connectivities_key", "connectivities")
        source = "rep" if key not in mdata.obsp else "umap"
    if source == "rep":
        use_rep = arguments.get("use_rep")
        if use_rep is None and any(p.name == "use_rep" and p.inherit for p in row.params):  # over the row's params
            use_rep = _ad._neighbors_meta(mdata, arguments).get("params", {}).get("use_rep")
        if use_rep is None or use_rep == "X":
            why = _NOT_OFFERED.get(row.name)
            raise ValueError(f"{row.name} on the MuData object itself reads a joint representation: name it with "
                             f"use_rep= (a key of mdata.obsm), or pass mod= to run it on one modality"
                             + ("" if why is None else f"; {why}"))
    elif source == "graph" and arguments.get("adjacency") is None:
        key = _ad._neighbors_meta(mdata, arguments).get("connectivities_key", "connectivities")
        if key not in mdata.obsp:
            why = _NOT_OFFERED.get(row.name)
            raise ValueError(f"mdata.obsp has no {key!r} graph: build a joint graph with pp.neighbors(mdata, "
                             f"use_rep=...)" + (" or pass adjacency=" if "adjacency" in arguments else "")
                             + ", or pass mod= to run it on one modality's graph" + ("" if why is None else f"; {why}"))


# ---------------------------------------------------------------------------------------------------- the calls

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


#: The `mod` entry of a function's Parameters section (numpydoc layout of the AnnData front-end's docstrings: the
#: name at column 0, its description indented four spaces).
_MOD_PARAMETER = ("mod : str{joint}\n"
                  "    The modality to run on: ``mdata.mod[mod]`` is the ``adata`` the text above describes.{joint_text}")


def _doc(row, joint):
    head, _, rest = _inspect.cleandoc(row.doc).partition("\n")
    where = ("With ``mod``, runs on that modality exactly as :mod:`mojolearn.adapters.anndata` runs on an AnnData "
             "object, and updates ``mdata``'s joint annotations. "
             + ("Without ``mod``, runs on ``mdata``'s own ``obsm``, ``obsp``, ``obs`` and ``uns``."
                if joint else "``mod`` is required: this function reads a modality's matrix."))
    parameter = _MOD_PARAMETER.format(
        joint=" or None, default None" if joint else "",
        joint_text=" None runs on ``mdata``'s own slots." if joint else "")
    return head + "\n\n" + where + "\n" + rest.replace("adata : AnnData", "mdata : MuData\n" + parameter, 1)


def _function(row):
    target = getattr(getattr(_ad, row.name.split(".")[0]), row.name.split(".")[1])
    joint = row.source in _JOINT_SOURCES
    # The AnnData front-end's signature with `mdata` for `adata` and the keyword `mod` leading the keyword-only ones.
    parameters = list(_inspect.signature(target).parameters.values())[1:]
    first = next(i for i, p in enumerate(parameters) if p.kind is _inspect.Parameter.KEYWORD_ONLY)
    parameters.insert(first, _inspect.Parameter("mod", _inspect.Parameter.KEYWORD_ONLY, default=None))
    signature = _inspect.Signature([_inspect.Parameter("mdata", _inspect.Parameter.POSITIONAL_OR_KEYWORD)]
                                   + parameters)
    slots = {output.slot for output in row.outputs}  # over the row's output slots
    updates = tuple(update for slot, update in (("obs", "update_obs"), ("var", "update_var")) if slot in slots)

    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        mdata, mod = arguments.pop("mdata"), arguments.pop("mod")
        if mod is not None:
            return _on_modality(target, updates, mdata, mod, arguments)
        _mudata_type(mdata)
        if not joint:
            raise ValueError(f"{row.name} reads a modality's matrix: name the modality with mod= (one of "
                             f"{list(mdata.mod)})")
        return _on_mdata(row, mdata, arguments)

    call.__name__ = row.name.split(".", 1)[1]
    call.__qualname__ = row.name
    call.__module__ = __name__
    call.__signature__ = signature
    call.__doc__ = _doc(row, joint)
    return call


def intersect_obs(mdata):
    """Keep only the cells present in every modality, as muon's ``pp.intersect_obs``.

    Each modality keeps, in its own order, the observations whose names
    appear in all modalities; ``mdata`` is then updated. Modifies ``mdata``
    in place and returns None.

    Parameters
    ----------
    mdata : MuData
        Its modalities must be AnnData objects.
    """
    mdata = _admit(mdata, False)
    modalities = list(mdata.mod.items())
    for name, adata in modalities:  # over the modalities
        if not isinstance(adata, _ad._anndata.AnnData):
            raise TypeError(f"modality {name!r} is a {type(adata).__name__}; pp.intersect_obs takes modalities that "
                            "are AnnData objects")
    common = None
    for _, adata in modalities:  # over the modalities: pandas' own Index.intersection
        common = adata.obs_names if common is None else common.intersection(adata.obs_names, sort=False)
    for _, adata in modalities:  # over the modalities
        if adata.n_obs != len(common):
            adata._inplace_subset_obs(adata.obs_names.isin(common))  # AnnData's own in-place selection
    mdata.update_obs()


def _namespace(prefix, extra=()):
    functions = {row.name.split(".", 1)[1]: _function(row) for row in _ad.FUNCTIONS  # over the table's rows
                 if row.lane == "main" and row.name.startswith(prefix + ".")}
    functions.update(extra)
    return _Namespace(**functions)


intersect_obs.__qualname__ = "pp.intersect_obs"

#: Preprocessing: every ``pp`` function of :mod:`mojolearn.adapters.anndata` (with ``mod``), and
#: ``pp.intersect_obs``.
pp = _namespace("pp", {"intersect_obs": intersect_obs})
#: Tools: every ``tl`` function of :mod:`mojolearn.adapters.anndata` (with ``mod``).
tl = _namespace("tl")
