# SPDX-License-Identifier: Apache-2.0
# Public neighbor-family dispatch. PolynomialCountSketch UNPACK/PACK passes
# typed options, dimensions and requests to core.pcs_native_api; native PCS
# draw/sketch/FFT kernels and the existing route defaults remain unchanged.
# The PACK half of the former `bindings/neighbors_native.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/neighbors_native_unpack.mojo`.
from std.python import PythonObject
from bindings.py_balanced import py_type, py_setitem
from bindings.classical_arrays_door import classical_address
from core.pcs_native_api import PCSFitPlan, pcs_options
from bindings.pcs_native_boundary_pack import pcs_binding
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from providers.python.pcs_public_lifecycle_pyapi_unpack import pcs_public_begin
from providers.python.pcs_public_lifecycle_pyapi_pack import pcs_feature_names
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_finish, neighbors_public_refusal
from bindings.family_common_pack import family_field
from providers.python.radius_public_lifecycle_pyapi_door import radius_fit, radius_refusals
from bindings.neighbors_knn_native_door import neighbors_knn_operation, knn_release
from bindings.neighbors_semi_native_door import schi2_public_weights, schi2_public_set_weights
from providers.python.xneighbors_public_door import xn_sampler_public_operation, xn_local_public_operation
from providers.python.xneighbors_public_door import xn_svgp_public_operation
from providers.python.neighbors_feature_names_pyapi_door import neighbors_feature_names
from bindings.neighbors_graph_native_door import neighbors_graph_operation
from bindings.neighbors_ann_native_door import neighbors_ann_operation
from bindings.fingerprint_native_door import fingerprint_operation
from bindings.neighbors_spatial_native_door import neighbors_spatial_operation
from bindings.radius_estimators_door import radius_estimators_operation


from bindings.neighbors_native_unpack import _pcs_int, _pcs_real
from providers.python.xneighbors_public_door import xn_pcs_public_fit, xn_pcs_public_transform


# PolynomialCountSketch's fit and transform are adapters over the XNEIGHBORS
# member, kind 4 (providers/python/xneighbors_public_door.mojo
# `xn_pcs_public_fit` / `xn_pcs_public_transform`, wave 4i, lane
# typed-core-L4). Deleted: this file's `_pcs_transform` and
# bindings/neighbors_native_unpack.mojo `_pcs_fit` (same draw and query
# requests, run by core/xneighbors_member.mojo `_pc_fit` / `_pc_transform`);
# recoverable at the parent of the commit that removed them.


def _pcs_operation(model: PythonObject, operation: String, args: PythonObject,
                   context: PythonObject) raises -> PythonObject:
    var public = pcs_public_begin(model, operation, args, context)
    var result = PythonObject(None)
    try:
        var binding = pcs_binding(model, args, context)
        var settings = public.settings
        var fields = public.call.fields
        var degree = _pcs_int(settings["degree"], "degree")
        var components = _pcs_int(settings["n_components"], "n_components")
        var options = pcs_options(degree, components)
        var coef0 = _pcs_real(settings["coef0"], "coef0")
        var plan = PCSFitPlan(options, public.x.source.cols, coef0)
        if public.call.fitting:
            xn_pcs_public_fit(model, fields, settings, binding, plan, coef0, public.x.source.addr,
                public.x.source.rows, context)
            lifecycle_admit_fields(fields)
            py_setitem(settings, "n_features_in_", fields["n_features_in_"])
            py_setitem(settings, "indexHash_", fields["indexHash_"])
            py_setitem(settings, "bitHash_", fields["bitHash_"])
        if operation == "family_xn_pcs_fit":
            result = model
        else:
            var gamma = _pcs_real(settings["gamma"], "gamma")
            result = xn_pcs_public_transform(model, fields, settings, binding, plan, coef0, public.x.source.addr,
                public.x.source.rows, public.x.source.cols, gamma, context)
    except error:
        var refused = neighbors_public_refusal(error, public.call, model)
        raise refused^
    finally:
        neighbors_public_end(model, public.call)
    return neighbors_public_finish(model, operation, result, public.call, context)


def neighbors_operation(model: PythonObject, operation: String, args: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    if operation == "family_xn_knn_release":
        knn_release(model)
        return PythonObject(None)
    if operation == "family_xn_radius_refusals":
        radius_refusals(model, context)
        return PythonObject(None)
    if operation == "family_xn_radius_fit":
        return radius_fit(model, args, context)
    if operation == "family_xn_pcs_feature_names":
        return pcs_feature_names(model, context)
    if operation.startswith("family_xn_names_"):
        return neighbors_feature_names(model, operation, args, context)
    if operation == "family_xn_schi2_weights":
        return schi2_public_weights(model, context)
    if operation == "family_xn_schi2_set_weights":
        schi2_public_set_weights(model, args[0])
        return PythonObject(None)
    if (operation == "family_xn_pcs_fit" or operation == "family_xn_pcs_transform"
            or operation == "family_xn_pcs_fit_transform"):
        return _pcs_operation(model, operation, args, context)
    if operation.startswith("family_xn_knn_"):
        return neighbors_knn_operation(model, operation, args, context)
    # LocalOutlierFactor, KNNImputer (wave 4i), NearestCentroid (wave 5): adapters over the XNEIGHBORS member
    # (lane typed-core-L4).
    if operation.startswith("family_xn_loc_"):
        return xn_local_public_operation(model, operation, args, context)
    # AdditiveChi2Sampler, SkewedChi2Sampler (wave 4b), LabelPropagation, LabelSpreading (wave 5): adapters over
    # the XNEIGHBORS member (lane typed-core-L4); the old semi door's operation is deleted.
    if operation.startswith("family_xn_semi_"):
        return xn_sampler_public_operation(model, operation, args, context)
    if operation.startswith("family_xn_graph_"):
        # Lane typed-core-L4 wave 5b: SVGP's operations are the XNEIGHBORS member adapter's (the same lifecycle).
        if operation.startswith("family_xn_graph_svgp_"):
            return xn_svgp_public_operation(model, operation, args, context)
        return neighbors_graph_operation(model, operation, args, context)
    if operation.startswith("family_xn_ann_"):
        return neighbors_ann_operation(model, operation, args, context)
    # lane chem-graph-1 (2026-11-29): the fingerprint functions, after every older prefix
    if operation.startswith("family_xn_fp_"):
        return fingerprint_operation(model, operation, args, context)
    # lane spatial-1 (2026-11-29): the spatial-statistics door, tested after every older prefix
    if operation.startswith("family_xn_spatial_"):
        return neighbors_spatial_operation(model, operation, args, context)
    # lane radius-est-1 (2026-11-29): RadiusNeighborsClassifier / RadiusNeighborsRegressor fit, after every older prefix
    if operation.startswith("family_xn_rn_"):
        return radius_estimators_operation(model, operation, args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)
