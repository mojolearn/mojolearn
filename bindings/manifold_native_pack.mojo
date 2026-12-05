# SPDX-License-Identifier: Apache-2.0
# The compiled owner of TSNE (python/mojolearn/_expansion_ann.py), UMAP (_umap_impl.py), Isomap, MDS, ClassicalMDS, LocallyLinearEmbedding (_expansion_decomp.py): one native call per public method,
# reached from bindings/family_native.mojo for every `family_mani_*` operation:
# TSNE in bindings/mani_tsne_native.mojo, UMAP in bindings/mani_umap_native.mojo,
# the decomp lane's four in bindings/mani_decomp_native.mojo (on the decomp kit,
# bindings/mani_kit.mojo).
from std.python import Python, PythonObject
from bindings.mani_tsne_native_unpack import tsne_operation
from bindings.mani_umap_native_door import umap_graph_attribute, umap_transform_refused_without_x
from providers.python.member_manifold_boundary_door import umap_public_operation
from bindings.mani_decomp_native_door import mani_decomp_vendor_used, mani_decomp_numeric_mode_used
from providers.python.member_xdecomp_boundary_door import lle_public_fit, lle_public_transform, mds_public_fit
from providers.python.member_xdecomp_boundary_door import cmds_public_fit
from providers.python.member_xdecomp_boundary_door import iso_public_fit, iso_public_transform, iso_public_reconstruction_error
from bindings.manifold_settings_native_door import ManifoldSettings, manifold_transforms
from bindings.manifold_lifecycle_native_door import (
    manifold_method, manifold_require_fitted, manifold_input, manifold_ignored_target,
    manifold_check_width, manifold_finish,
)
from bindings.classifier_public_lifecycle_door import _feature_names
from bindings.py_balanced import py_type, py_call, py_setitem, py_get
from bindings.native_loaded_module_door import native_loaded_module
from bindings.sequence_array_native_unpack import sequence_array_release
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from bindings.manifold_errors_native_unpack import manifold_error
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end
from bindings.operation_names_mani import (
    MANI_OPN_FAMILY_MANI_ISO_RECONSTRUCTION_ERROR, MANI_OPN_FAMILY_MANI_MDS_FIT, MANI_OPN_FAMILY_MANI_MDS_FIT_TRANSFORM,
    MANI_OPN_FAMILY_MANI_TSNE_FIT, MANI_OPN_FAMILY_MANI_TSNE_FIT_TRANSFORM, MANI_OPN_FAMILY_MANI_UMAP_FIT,
    MANI_OPN_FAMILY_MANI_UMAP_TRANSFORM, MANI_OPN_FAMILY_MANI_VENDOR_USED, MANI_OPN_FAMILY_MANI_UMAP_GRAPH,
    MANI_OPN_FAMILY_MANI_NUMERIC_MODE_USED, MANI_OPN_FAMILY_MANI_LLE_FIT, MANI_OPN_FAMILY_MANI_LLE_FIT_TRANSFORM,
    MANI_OPN_FAMILY_MANI_LLE_TRANSFORM, MANI_OPN_FAMILY_MANI_ISO_FIT, MANI_OPN_FAMILY_MANI_ISO_FIT_TRANSFORM,
    MANI_OPN_FAMILY_MANI_ISO_TRANSFORM, MANI_OPN_FAMILY_MANI_CMDS_FIT, MANI_OPN_FAMILY_MANI_CMDS_FIT_TRANSFORM,
)
from bindings.mani_keys_unpack import mani_keys
from bindings.py_balanced import py_item


def manifold_unknown_operation(operation: String) raises:
    """A `family_mani_*` name that is not in the operation table (lane
    bw2-manifold): the texts the owners' chains raised, chosen by the same
    prefixes. Runs only for such a name, before any admission."""
    if operation.startswith("family_mani_umap_"):
        raise Error("RuntimeError: unknown UMAP operation " + operation)
    if operation.startswith("family_mani_tsne_"):
        raise Error("RuntimeError: unknown TSNE operation " + operation)
    raise Error("RuntimeError: unknown manifold operation " + operation)


def manifold_operation(model: PythonObject, operation: Int, args: PythonObject,
         shared_context: PythonObject) raises -> PythonObject:
    # Scalar snapshots belong to this operation, never a mutable global cache.
    # Retained connection tables remain shared; only this exact native mapping
    # receives private scalar owners and operation-local helper cache entries.
    var b = native_loaded_module("builtins")
    var context = py_call(b.dict, shared_context)
    # The kit's cross-call constants (the host 1 x 1 zero, the device zero
    # per binding) live in the long-lived shared context (row N290); only
    # the scalar snapshots and helper entries below are operation-local.
    var nk = mani_keys()
    py_setitem(context, nk[].k_family_mani_shared, shared_context)
    py_setitem(context, nk[].k_family_mani_scalar_cache, Python.dict())
    py_setitem(context, nk[].k_module_type, py_type(native_loaded_module("sys")))
    var release = sequence_array_release(context) if py_get(py_item(context, nk[].k_modules), nk[].k_numpy) is not None else 0
    py_setitem(context, nk[].k_family_mani_numpy_release, PythonObject(release))
    var settings = ManifoldSettings(model, operation, context)
    if operation == MANI_OPN_FAMILY_MANI_VENDOR_USED:
        # Metadata, no input and no lifecycle step (as PLS / the decomp kit).
        return mani_decomp_vendor_used(model, settings, context)
    # Operation codes (bindings/operation_names_mani.mojo): Isomap/LLE/MDS/TSNE/CMDS 0 .. 12, UMAP_FIT 13 ..
    # UMAP_TRANSFORM 15, VENDOR_USED 16, UMAP_GRAPH 17. The graph attribute (lane sc-umap-graph-1) is tested
    # inside the `>= UMAP_FIT` range after the UMAP lifecycle range (lane perf-fix-12a, perf-audit-11 A5): 17 is
    # above UMAP_TRANSFORM = 15, so the UMAP range never takes it, and the codes 0 .. 12 fail the first test as
    # they did before; every existing operation makes the compares it made at 0f0842675b.
    if operation >= MANI_OPN_FAMILY_MANI_UMAP_FIT:
        if operation <= MANI_OPN_FAMILY_MANI_UMAP_TRANSFORM:
            # UMAP's whole public lifecycle (the former `_mode` wrappers): the
            # fitted check (NotFittedError), X refusals, width and feature-name
            # checks, fit depth, then manifold_finish's fit bookkeeping and NumPy
            # results for callers outside the package.
            var umap_method = manifold_method(operation)
            manifold_require_fitted(model, settings, umap_method, context)
            var umap_source = args[0]
            var umap_names = _feature_names(umap_source, context)
            var depth = 0
            try:
                depth = lifecycle_begin(model, umap_method, umap_source, True, False, True, context)
            except error:
                # Refusal path only: a model fitted from a supplied graph without X is refused by name, not by the
                # width check its n_features_in_ (the graph's n) fails first.
                if operation == MANI_OPN_FAMILY_MANI_UMAP_TRANSFORM:
                    umap_transform_refused_without_x(settings)
                raise error^
            var umap_result: PythonObject
            try:
                umap_result = umap_public_operation(model, settings, operation, args, context)
            finally:
                lifecycle_end(model, umap_method, depth)
            return manifold_finish(settings, umap_result, umap_method, umap_names, context)
        if operation == MANI_OPN_FAMILY_MANI_UMAP_GRAPH:
            # `UMAP.graph_`: a fitted attribute read, no input and no lifecycle step
            # (the record is absent before a fit: AttributeError).
            return umap_graph_attribute(model, settings, b, context)
        if operation == MANI_OPN_FAMILY_MANI_NUMERIC_MODE_USED:
            # `numeric_mode_used` of the decomp four (lane mode-readback-2): metadata, no input and no lifecycle
            # step, as vendor_used. Code 18, tested after UMAP_GRAPH inside the `>= UMAP_FIT` range: no existing
            # operation makes a compare it did not make before.
            return mani_decomp_numeric_mode_used(model, settings, context)
    var method = manifold_method(operation)
    if operation == MANI_OPN_FAMILY_MANI_ISO_RECONSTRUCTION_ERROR:
        # Isomap (lane typed-core-L5, wave 4i): the member door; the old `_iso_*` are gone
        return iso_public_reconstruction_error(model, settings, args, context)
    manifold_require_fitted(model, settings, method, context)
    var name = String(py_type(model).__name__)
    var tsne = operation == MANI_OPN_FAMILY_MANI_TSNE_FIT or operation == MANI_OPN_FAMILY_MANI_TSNE_FIT_TRANSFORM
    var source = args[2]
    var x_pin = ArrayPin()
    var x = manifold_input(source, name, not tsne, context, x_pin)
    var names = _feature_names(source, context)
    var transforms = manifold_transforms(operation)
    if transforms:
        manifold_check_width(settings, x, names, name, context)
    else:
        # Staged public shells append the formerly ignored y. Old internal
        # callers remain valid while the import-time front doors are connected.
        var y_at = 4 if (operation == MANI_OPN_FAMILY_MANI_MDS_FIT or operation == MANI_OPN_FAMILY_MANI_MDS_FIT_TRANSFORM) else 3
        if len(args) > y_at:
            manifold_ignored_target(args[y_at], x.source.rows, name, context)
    var result: PythonObject
    try:
        if tsne:
            result = tsne_operation(model, settings, operation, args, x, x_pin, context)
        elif operation == MANI_OPN_FAMILY_MANI_ISO_FIT:
            # Isomap (wave 4i): the member door; the old `_iso_fit` / `_iso_transform` are gone
            _ = iso_public_fit(model, settings, args, x, context)
            result = model
        elif operation == MANI_OPN_FAMILY_MANI_ISO_FIT_TRANSFORM:
            result = iso_public_fit(model, settings, args, x, context)
        elif operation == MANI_OPN_FAMILY_MANI_ISO_TRANSFORM:
            result = iso_public_transform(model, settings, args, x, context)
        elif operation == MANI_OPN_FAMILY_MANI_LLE_FIT:
            # LocallyLinearEmbedding (lane typed-core-L5, wave 4h): the member door; the old `_lle_fit` /
            # `_lle_transform` are gone (recoverable at 302806a6dd)
            _ = lle_public_fit(model, settings, args, x, context)
            result = model
        elif operation == MANI_OPN_FAMILY_MANI_LLE_FIT_TRANSFORM:
            result = lle_public_fit(model, settings, args, x, context)
        elif operation == MANI_OPN_FAMILY_MANI_LLE_TRANSFORM:
            result = lle_public_transform(model, settings, args, x, context)
        elif operation == MANI_OPN_FAMILY_MANI_MDS_FIT:
            # MDS (wave 4h): the member door; the old `_mds_fit` is gone (recoverable at 2852b90f30)
            _ = mds_public_fit(model, settings, args, x, context)
            result = model
        elif operation == MANI_OPN_FAMILY_MANI_MDS_FIT_TRANSFORM:
            result = mds_public_fit(model, settings, args, x, context)
        elif operation == MANI_OPN_FAMILY_MANI_CMDS_FIT:
            # ClassicalMDS (lane typed-core-L5, wave 5): the member door; the old `_cmds_fit` is gone
            _ = cmds_public_fit(model, settings, args, x, context)
            result = model
        elif operation == MANI_OPN_FAMILY_MANI_CMDS_FIT_TRANSFORM:
            result = cmds_public_fit(model, settings, args, x, context)
        else:
            # Unreachable from the entry (an unknown name is refused there by name).
            raise Error("RuntimeError: unknown manifold operation code " + String(operation))
    except error:
        var refined = manifold_error(error, x.source.rows, x.source.cols, not transforms, name)
        raise refined^
    _ = source
    _ = x
    _ = x_pin^  # the door's pin held X through every RUN read
    return manifold_finish(settings, result, method, names, context)
