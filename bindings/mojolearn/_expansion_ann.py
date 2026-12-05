# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ANN LANE'S PUBLIC DOOR.

Owned by the `ann` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_ann": "_mojolearn_x_ann_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

The indexes and functions are defined one module per algorithm
(`_ann_ivf_pq.py`, `_ann_cagra.py`, `_ann_ivf_sq.py`, `_ann_ivf_rabitq.py`,
`_ann_refine.py`, `_ann_knn_graph.py`; the manifold family's TSNE in
`_manifold_tsne.py`) over the shared part `_ann_common.py`; this door loads
every one of them once, at its import (`_hub_parts.load`, the declared hub
part load), holds every name it held when they were defined here (same
identity; each one's `__module__` is the module that defines it), and then
registers the indexes' save schemas and attribute owners, as it did after
them.
"""
from ._ann_common import (  # noqa: F401 - the shared names this door always held
    _native_archive_bridge, _native_family_bridge, _native_ann_method, NumericModeMixin,
    _ARCHIVE, _ARCHIVE_CONTEXT, _FAMILY, _FAMILY_CONTEXT, _backend, _ann_int, _AnnResident, _AnnSaved,
)

__all__ = ["IVFPQIndex", "TSNE", "CagraIndex", "IVFSQIndex", "IVFRaBitQIndex", "refine", "knn_graph",
           "neighbors_graph"]

# THE DECLARED HUB PART LOAD (bindings/mojolearn/_hub_parts.py): name -> the
# module that defines it, a literal, in the order the names were defined in
# this file before they moved to one module per algorithm.
# tools/lane_select.py charges a name a lane uses to its module, and nothing
# else of this table; tools/release_families.py check keeps every listed
# module's top level to definitions and its own connections.
from . import _hub_parts  # noqa: E402
_hub_parts.load(__name__, {
    "_native_runtime_manifold_bridge": "_manifold_tsne", "_NATIVE": "_manifold_tsne",
    "_NATIVE_CONTEXT": "_manifold_tsne",
    "IVFPQIndex": "_ann_ivf_pq", "TSNE": "_manifold_tsne", "CagraIndex": "_ann_cagra",
    "IVFSQIndex": "_ann_ivf_sq", "IVFRaBitQIndex": "_ann_ivf_rabitq", "refine": "_ann_refine",
    "knn_graph": "_ann_knn_graph", "neighbors_graph": "_ann_knn_graph",
})
del _hub_parts


# The schemas and owners below name every index class; they are registered
# here, once at import, after every class exists (the names are bound by the
# part load above). The selector charges the four index classes they evaluate
# to every lane that reaches this door (`_hub_part_table`: the names the
# door's own region evaluates), as they run for every such lane.
def _ann_save_schema(cls, items=None, device=None):
    """The save schema of one `_AnnSaved` class, from its fixed tables:
    every array present ("call fit before save"), the head, the int `params`
    (each an int and not a bool, as `_ann_int` refused), the `fitted` ints
    and the arrays as stored, in the members' 0.8.55 order. `device` maps an
    array a resident fit may hold only on the device to (marker, export
    entry, shape items, refusal): it is exported into the file."""
    items = items or {}
    device = device or {}
    return (
        *(("need_either", a, device[a][0], "RuntimeError", "mojolearn {cls}: call fit before save") if a in device
          else ("need", a, "RuntimeError", "mojolearn {cls}: call fit before save")
          for a, _dtype in cls._SAVE_ARRAYS),  # glue: fixed saved array table, at import
        *_native_archive_bridge.head(cls._SAVE_FORMAT),
        ("i8", "params", tuple(items.get(p, ("strict", p, "TypeError", f"mojolearn {{cls}}: {p} must be an int, got {{type}}"))
                               for p in cls._SAVE_PARAMS)),  # glue: fixed saved parameter table, at import
        ("i8", "fitted", tuple(("int", a) for a in cls._SAVE_FITTED)),  # glue: fixed fitted table, at import
        *(("device_array", a.rstrip("_"), a, device[a][0], device[a][1], device[a][2], dtype, "RuntimeError", device[a][3])
          if a in device else ("array", a.rstrip("_"), a)
          for a, dtype in cls._SAVE_ARRAYS),  # glue: fixed saved array table, at import
    )


def _ann_layout(cls, none_below=(), **defaults):
    """`host_archive_ann`'s load layout of one `_AnnSaved` class: its saved
    parameter, fitted and array tables, the constructor's other defaults
    and the parameters saved as -1 for None."""
    return (tuple(cls._SAVE_PARAMS), tuple(cls._SAVE_FITTED),
            tuple((a, a.rstrip("_"), dtype) for a, dtype in cls._SAVE_ARRAYS),  # glue: fixed saved array table, at import
            dict(defaults), tuple(none_below))


# CagraIndex saves random_state as -1 for None, else r % 2147483646 (the
# kernels' seed word minus one), refusing a non-int and a negative value.
_CAGRA_SEED = ("none_or", "random_state", -1, ("mod", ("at_least", (
    "strict", "random_state", "TypeError", "mojolearn CagraIndex: random_state must be an int, got {type}"),
    0, "ValueError", "mojolearn CagraIndex: random_state must be None or >= 0"), 2147483646))

# The loaded indexes (`_AnnSaved.load`): a saved random_state below 0 is
# CagraIndex's None; IVFSQIndex's build-only max_train_points_per_cluster is
# not saved and loads as its default.
_ANN_LAYOUTS = {
    IVFPQIndex._SAVE_FORMAT: _ann_layout(IVFPQIndex),
    CagraIndex._SAVE_FORMAT: _ann_layout(CagraIndex, none_below=("random_state",)),
    IVFSQIndex._SAVE_FORMAT: _ann_layout(IVFSQIndex, max_train_points_per_cluster=None),
    IVFRaBitQIndex._SAVE_FORMAT: _ann_layout(IVFRaBitQIndex),
}
_PQ_DEVICE = {"codes_": ("_device_codes", "x_ann_index_export_codes", (("int", "n_rows_"), ("int", "pq_dim_")),
                         "mojolearn IVFPQIndex: the resident index was released before its codes were read")}

# `save` runs core/native_archive_writer.mojo `native_archive_ann_members` over these steps (read in order by
# bindings/archive_schema_native_door.mojo `_typed_save_index`; `digest_` still runs them).
_native_archive_bridge.register(IVFPQIndex, IVFPQIndex._SAVE_FORMAT, _ann_save_schema(IVFPQIndex, device=_PQ_DEVICE),
                                native="ann", host_archive_ann_layouts=_ANN_LAYOUTS)
_native_archive_bridge.register(CagraIndex, CagraIndex._SAVE_FORMAT,
                                _ann_save_schema(CagraIndex, {"random_state": _CAGRA_SEED}),
                                native="ann", host_archive_ann_layouts=_ANN_LAYOUTS)
_native_archive_bridge.register(IVFSQIndex, IVFSQIndex._SAVE_FORMAT, _ann_save_schema(IVFSQIndex),
                                native="ann", host_archive_ann_layouts=_ANN_LAYOUTS)
_native_archive_bridge.register(IVFRaBitQIndex, IVFRaBitQIndex._SAVE_FORMAT, _ann_save_schema(IVFRaBitQIndex),
                                native="ann", host_archive_ann_layouts=_ANN_LAYOUTS)
# The device index of every x_ann kind is released by the native finalizer,
# through the minting binding's `x_ann_index_release`.
_native_archive_bridge.lifetime(_AnnResident, "x_ann_index_release")

# Import-time connection; native operations select the live configured binding.
_native_family_bridge.connect_bindings("_mojolearn_x_ann")

# Import-time native attribute ownership replaces PQ's lazy Python __getattr__.
# The native slot exports device codes on demand and publishes the completed
# Array/ndarray under the same public attribute, retaining the device owner.
from ._native_neighbor_queries import connect as _connect_ann_attributes
_ANN_ATTRIBUTE_CALL, _ANN_ATTRIBUTE_CONTEXT = _connect_ann_attributes(
    {IVFPQIndex: "ann_pq"}, _FAMILY_CONTEXT, _ARCHIVE_CONTEXT, ())
