# SPDX-License-Identifier: Apache-2.0
"""Import-time archive schemas for the compiled saved-model owner.

The saved-model contexts are built once, family-neutral (`connect`,
`connect_peer`, called by `_host_common` at its import), and each family's
host module then enters its own classes (`register`), its own fixed metadata
(`_host_common.publish_archive`) and, for the tree twins, `register_forest`.
A family that is not imported has no row here; the public loaders read a
file's format tag first (`host_archive_format`) and import the family's
module before the load (`_host_common._import_format_family`, lane
host-glue-finish-1), so the owner's refusal ("no supported schema for
<format>") is met only by a tag nothing registers (lane host-glue-split-1,
2026-11-28: the registry was one whole-package table before, which made every
host importer load every family's glue)."""


def connect(context, classical_formats):
    # glue: fixed native type metadata, connected once at import.
    # No class.load/from_file/constructor callback is installed here.
    # `classical_formats` is the fixed tuple of every classical saved-format
    # tag (`_host_common.CLASSICAL_FORMATS`): the owner's classical-only
    # admission reads it whether or not the family's module is imported.
    from ._native_classical_bridge import _numpy_free_context, _archive_npy_dtypes
    from types import GetSetDescriptorType, BuiltinFunctionType, MethodType
    from ._native_host_owner import _binding

    archive = dict(context)
    archive.update(_numpy_free_context())
    for key in ("ndarray", "scalar_type", "integer", "numeric_dtypes",  # glue: remove optional NumPy ABI metadata once at package connection
                "class_dtypes", "float_types", "float32", "float64", "int64"):
        archive.pop(key, None)
    archive["archive_npy_dtypes"] = _archive_npy_dtypes()
    archive["host_archive_dict_descriptor_type"] = GetSetDescriptorType
    archive["host_archive_formats"] = {}
    archive["host_archive_fitted_estimators"] = ()
    archive["host_archive_classical_formats"] = tuple(classical_formats)
    # No forest format until the tree twins register (`register_forest`); the
    # public archive context carries the same empty value
    # (`_native_archive_bridge.connect`).
    archive["host_archive_forest_formats"] = ()
    archive["host_archive_lifetime_layouts"] = {}
    # iforest_validate's absent-field sentinel (bindings/trees_public_iforest_door.mojo `_field`): a saved forest
    # loads into HostIsolationForest through THIS context (classical_trees_door host_archive_load); e05037cd81 put
    # it in host_inference_context only, so the load raised KeyError-as-ValueError 'trees_missing'.
    archive["trees_missing"] = object()
    module = _binding()._module
    finalize = getattr(module, "host_archive_finalize_call", None)
    if finalize is not None:
        if not isinstance(finalize, BuiltinFunctionType):
            raise TypeError("saved host model cleanup requires a compiled native entry")
        descriptor = module.classical_attribute_descriptor(MethodType(finalize, archive))
        archive["host_archive_finalizer_descriptor"] = descriptor
    prediction = dict(archive)
    prediction.update(host_tree_entry_type=BuiltinFunctionType, output_context=archive)
    context["host_tree_context"] = prediction
    context["host_archive_context"] = archive


def register(archive, copies, formats, cleanup_entries):
    # glue: one family's fixed native class registry, entered once at that
    # family's import. `copies` is every context copied from `archive`
    # (`_host_common._ARCHIVE_COPIES`, `archive` itself first): the format and
    # lifetime tables are one shared object in all of them, and the fitted
    # estimator names are rebound in each.
    from types import GetSetDescriptorType, BuiltinFunctionType
    from ._mode import SklearnTagsMixin
    for fmt, classes in formats.items():  # glue: copy the fixed native class registry once at family connection
        archive["host_archive_formats"][fmt] = dict(classes)
    fitted = archive["host_archive_fitted_estimators"] + tuple(
        name for classes in formats.values() for name, cls in classes.items()  # glue: fixed fitted-state ownership metadata at import
        # A class with no `fit` (Embedding: a layer built from its weights)
        # has no fitted state; its public loader writes no fitted marker and
        # the host load must restore the same fields.
        if issubclass(cls, SklearnTagsMixin) and name not in ("LinearRegression", "Ridge")
        and callable(getattr(cls, "fit", None))
    )
    for copy in copies:  # glue: the fixed saved-model contexts
        copy["host_archive_fitted_estimators"] = fitted
    descriptor = archive.get("host_archive_finalizer_descriptor")
    if descriptor is None:
        return
    # The public/host peer finalizers are linked by connect_peer, called
    # right after the common connection: this function then only stores into
    # mappings the connection built (tools/import_metadata_effects.py proof).
    for classes in formats.values():  # glue: connect fixed host class lifetime metadata at import
        for name, cls in classes.items():  # glue: fixed saved estimator class metadata
            if not any("__del__" in base.__dict__ for base in cls.__mro__):  # glue: inspect fixed finalizer slots once
                continue
            field_descriptor = next(base.__dict__["__dict__"] for base in cls.__mro__  # glue: fixed native instance layout
                                    if "__dict__" in base.__dict__)
            if not isinstance(field_descriptor, GetSetDescriptorType):
                raise TypeError("saved host model cleanup requires a native instance dictionary")
            release = cleanup_entries.get(name)
            if release is not None and not isinstance(release, BuiltinFunctionType):
                raise TypeError("saved host model release requires a compiled native entry")
            archive["host_archive_lifetime_layouts"][cls] = (release, field_descriptor)
            cls.__del__ = descriptor


def register_forest(archive, copies, tree_copies, forest_metadata):
    # glue: the tree twins' fixed archive metadata, entered once at the forest
    # host module's import (`_forest_host._register_tree_twins`). `copies` as
    # in `register`; `tree_copies` is the prediction context and every context
    # copied from it, which carry the forest image's native key.
    from types import BuiltinFunctionType
    for copy in copies:  # glue: the fixed saved-model contexts
        copy.update(forest_metadata)
    archive["host_archive_formats"].update(forest_metadata["host_archive_extra_formats"])
    descriptor = archive.get("host_archive_finalizer_descriptor")
    forest_binding = forest_metadata["host_archive_forest_binding"]
    if descriptor is not None:
        forest_cls = forest_metadata["host_tree_classes"][0]
        release = getattr(forest_binding, "forest_host_groves_release", None)
        if release is not None and not isinstance(release, BuiltinFunctionType):
            raise TypeError("forest grove cleanup requires a compiled native entry")
        archive["host_archive_lifetime_layouts"][forest_cls] = (release, forest_cls.__dict__["__dict__"], "groves")
        forest_cls.__del__ = descriptor
    # glue: once at import, the connected forest host image's (tier, vendor)
    # key of the native host entry table (core/host_entry_table.mojo); the
    # saved-model owner calls that image's published entry, not its Python
    # exports. An image without the probe leaves the key absent and the
    # owner refuses at the first call.
    try:
        mode = int(forest_binding.forest_host_numeric_mode())  # import-time: the image's compiled tier
    except Exception:  # noqa: BLE001 - absent binding or probe leaves the key absent
        mode = -1
    if mode in (0, 1):
        for copy in tree_copies:  # glue: the prediction context and its copies
            copy["host_tree_native_key"] = (mode, 0)


def connect_peer(context):
    # glue: link the public and host archive contexts' finalizer descriptors once at import.
    # A public class's load reaches a host subclass too (its layout check walks
    # the MRO): each context also accepts the other's finalizer (ed52d4d96).
    from . import _native_archive_bridge
    archive = context["host_archive_context"]
    descriptor = archive.get("host_archive_finalizer_descriptor")
    public = _native_archive_bridge.connect()[1].get("host_archive_context")
    if descriptor is None or public is None:
        return
    public["host_archive_peer_finalizer_descriptor"] = descriptor
    peer = public.get("host_archive_finalizer_descriptor")
    if peer is not None:
        archive["host_archive_peer_finalizer_descriptor"] = peer
        # the prediction context is a copy of the archive context taken in connect
        context["host_tree_context"]["host_archive_peer_finalizer_descriptor"] = peer
