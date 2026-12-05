# SPDX-License-Identifier: Apache-2.0
# Spectral public UNPACK/PACK and lifecycle metadata. Numerical execution,
# scratch, requests and resident handles use the typed native plans. Public
# Arrays and provider images remain boundary pins. Normalized scalar fields
# retain archive/attribute compatibility; execution consumes native config.
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.device_route_boundary_door import device_request
from core.function_device_fitted import function_device_fitted
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from core.function_device import function_device_default
from core.spectral_native_api import (
    SPECTRAL_CAP_AFFINITY, SPECTRAL_RBF,
    SPECTRAL_KNN,
    SPECTRAL_DPT, SpectralInput, SpectralEmbeddingOptions, SpectralEmbeddingRequest,
)
from std.memory import bitcast
from core.member_abi import MemberMatrix, member_call, member_new, member_free, MEMBER_OP_FIT, MEMBER_X_COO
from spectral.spectral_member_kinds import SPECTRAL_KIND_DIFFMAP
from bindings.spectral_native_boundary_unpack import (
    SpectralConnection, SpectralRoutePins, spectral_embedding_run,
)
from core.device_route import device_mode_word
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of, image_identity_mode_of
from bindings.admitted_family_door import admit_family_f64, admit_family_input
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.admitted_input_unpack import admit_typed
from bindings.py_balanced import py_call, py_type, py_contains, py_setitem, py_fields, py_get
from bindings.classical_arrays_door import classical_address
from core.host_finite_scan import host_all_finite_f32
from core.csr_structure_check import (
    csr_structure_code, csr_structure_words, CSR_STRUCTURE_OFFSETS, CSR_STRUCTURE_COLUMN,
)
from core.family_cast_impl import family_min_f32
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.family_common_unpack import (
    FAMILY_F32P, family_repr,
)
from bindings.family_common_pack import (
    family_call, family_array,
)
from std.python._cpython import GILReleased
from bindings.spectral_affinity_boundary import SpectralAffinityRoom
from core.spectral_preparation_api import (
    SpectralCOOCountRequest, SpectralCOOFillRequest, SpectralKNNRequest, SpectralAffinityStatus,
)
from core.spectral_preparation_api import (
    SpectralCOOCountRequest, SpectralCOOFillRequest, SpectralKNNRequest,
)
from bindings.operation_names_cfb import (
    CFB_OPN_FAMILY_CFB_SC_FIT, CFB_OPN_FAMILY_CFB_SC_FIT_PREDICT, CFB_OPN_FAMILY_CFB_SC_PREDICT,
    CFB_OPN_FAMILY_CFB_SC_PREDICT_EMBEDDING, CFB_OPN_FAMILY_CFB_SE_FIT, CFB_OPN_FAMILY_CFB_SE_FIT_TRANSFORM,
    CFB_OPN_FAMILY_CFB_SE_VALIDATE, CFB_OPN_FAMILY_CFB_SE_KNN_AFFINITY, CFB_OPN_FAMILY_CFB_SPECTRAL_EMBEDDING,
    CFB_OPN_FAMILY_CFB_COO_TRIPLES, CFB_OPN_FAMILY_CFB_DM_FIT,
)
from bindings.spectral_umap_routes_pack import (
    spectral_umap_route,
)
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_validate_unpack import classical_estimator_name
from bindings.classical_validate_run import classical_check_width
from bindings.classical_exceptions_door import classical_require_fitted, classical_not_fitted_class
from bindings.native_array_view_pack import native_array_ndarray_view
from bindings.native_owner_lifetime_door import native_release_admit
from providers.python.spectral_lifecycle_pyapi_unpack import spectral_input
from providers.python.spectral_lifecycle_pyapi_pack import spectral_admit
from providers.python.estimator_lifecycle_pyapi_unpack import (
    estimator_outside, estimator_feature_check, estimator_fit_begin, estimator_fit_end, estimator_fit_complete,
)
from providers.python.estimator_tabular_boundary_pyapi_unpack import _target, _refusal
from spectral.cfb_spectral_run import (
    spectral_csr_rows,
)
from bindings.cluster_keys_unpack import cluster_keys
from providers.python.member_spectral_boundary_door import (
    spectral_public_fit, spectral_public_predict, spectral_public_binding, se_public_fit, se_public_function,
    diffmap_member_plan,
)
from bindings.py_balanced import py_item
from bindings.cfb_spectral_admit_unpack import (
    SpectralPreparationConnection, _builtins, _routed, _int, _shape_of, _square, _as_i32, _is_sparse, _densified,
    _Coo, _coo_room, _coo_of_triples, _sparse_triples, _knn_admit, _seed, _EmbeddingOptionPins,
    _se_validate_options, _se_validate,
)


# ---- from bindings/spectral_preparation_boundary_unpack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# Spectral preparation boundary image pins around typed native requests. The
# connection struct moved to bindings/cfb_spectral_admit_unpack.mojo (lane
# typed-core-L4 wave 5, with the other UNPACK helpers below); the runs stay.



def spectral_coo_count_run(connection: SpectralPreparationConnection, request: SpectralCOOCountRequest) raises -> Int:
    var count: Int
    try:
        with GILReleased(Python()):
            count = connection.driver.count(request)
    finally:
        _ = connection.provider
    return count


def spectral_coo_fill_run(connection: SpectralPreparationConnection, request: SpectralCOOFillRequest) raises -> Int:
    var count: Int
    try:
        with GILReleased(Python()):
            count = connection.driver.fill(request)
    finally:
        _ = connection.provider
    return count


def spectral_knn_run(connection: SpectralPreparationConnection, request: SpectralKNNRequest) raises:
    try:
        with GILReleased(Python()):
            connection.driver.knn(request)
    finally:
        _ = connection.provider

# TOMBSTONE: `spectral_assignment_run`, `spectral_assignment_pack` (the inlined assignment UNPACK/PACK) and
# `cfb_borrow_copy` deleted by lane typed-core-L4 wave 5: SpectralClustering's fit is an adapter over the Spectral
# member (providers/python/member_spectral_boundary_door.mojo `spectral_public_fit`), which runs the assignment
# entry on its route and keeps `_fit_X` by the same rule (MEMBER_REFS_LENT). Recoverable at d8227f9461.



def _routes(model: PythonObject, context: PythonObject) raises -> SpectralRoutePins:
    """The three modules of a SpectralEmbedding fit. The base image runs
    `identical` only: the mode object is the one retained in the connection
    context, so the route compares it by identity (a new str per call would
    never hit). (Lane typed-core-L4 wave 5: the x_cluster module, read only by
    SpectralClustering's fit, is the Spectral member route's now; the
    `clustering` argument went with it.)"""
    var identical = context["family_cfb_identical"]
    return SpectralRoutePins(
        _routed(model, "spectral", "_mojolearn_spectral", PythonObject(None), context),
        _routed(model, "decomp", "_mojolearn_x_decomp", PythonObject(None), context),
        _routed(model, "base", "_mojolearn", identical, context), PythonObject(None))




def _coo_triples(source: PythonObject, who: String, base: PythonObject, context: PythonObject, public_storage: Bool = False) raises -> _Coo:
    """`_coo_triples(A, who)`: an exact SciPy COO/CSR/CSC input's stored
    triples (read natively), another SciPy format densified natively, a
    dense one through the base
    binding's float64 nonzero scan (exact zeros dropped, as
    `sp.coo_matrix(dense)` drops them)."""
    var triples = _sparse_triples(source, context)
    if triples is not None:
        return _coo_of_triples(triples[0], triples[1], triples[2], triples[3], who, context)
    var dense_source = _densified(source, context)
    var shape = _shape_of(dense_source)
    if not _square(shape):
        raise Error("mojolearn " + who + ": with affinity='precomputed', X "
                    + "must be a square affinity matrix or a SciPy sparse matrix, "
                    + "got shape " + family_repr(shape))
    # The metadata step of the one admission path (rank and emptiness
    # refusals), then the float64 widen of the same view (family_view deleted).
    var pin = ArrayPin()
    _ = admit_family_input(dense_source, 2, "X", context, pin)
    var dense = admit_family_f64(pin.keep, "X", context)
    var n = _int(shape[0])
    var size = Int(py=dense.size)
    var nnz = 0
    var connection: Optional[SpectralPreparationConnection] = None
    if size:
        connection = SpectralPreparationConnection(base, context)
        nnz = spectral_coo_count_run(connection.value(), SpectralCOOCountRequest(Int(py=classical_address(dense)), size, True))
        _ = dense  # keep the Python object alive through the native call above
    var room = _coo_room(n, nnz, public_storage, context)
    if nnz == 0:
        return room^
    var request = SpectralCOOFillRequest(Int(py=classical_address(dense)),
        room.row_address(), room.column_address(), room.value_address(), n, n, nnz, True)
    var wrote = spectral_coo_fill_run(connection.value(), request)
    _ = dense
    _ = room
    if wrote != nnz:
        raise Error("RuntimeError: mojolearn " + who + ": nonzero_f64_fill wrote "
                    + String(wrote) + " of " + String(nnz) + " entries")
    return room^


# TOMBSTONE: `_dense_coo`, `_dense_coo_span` (the float32 COO count / fill of a built affinity) and `_rbf_affinity`
# (the x_decomp RBF cells into a public or native affinity) deleted by lane typed-core-L4 wave 5b: their one live
# caller was `_se_execute` (`_dense_coo` had none); the member's `_se_coo` and `_rbf_affinity`
# (spectral/spectral_member.mojo) run the same preparation and x_decomp requests. Whole-repo rg: no other
# caller. Recoverable at the parent of the commit that removed them.



def _knn_refusal(status: SpectralAffinityStatus, k: Int) raises:
    """The kNN affinity's refusal words from its 3 status words."""
    var code = Int(status.words[0])
    var bad_row = Int(status.words[1])
    var stored = Int(status.words[2])
    if code == 1:
        raise Error("mojolearn SpectralEmbedding: a precomputed distance is negative or NaN")
    if code == 2:
        raise Error("mojolearn SpectralEmbedding: row " + String(bad_row) + " of the precomputed graph has "
                    + String(stored) + " stored distances, fewer than n_neighbors=" + String(k))


def _knn_affinity(fields: PythonObject, source: PythonObject, clustering: Bool, base: PythonObject,
                   context: PythonObject, native_options: Bool = False, neighbors: Int = 0,
                   automatic_neighbors: Bool = False, public_storage: Bool = True) raises -> SpectralAffinityRoom:
    """`SpectralEmbedding._precomputed_knn_affinity`: scikit-learn's
    `kneighbors_graph(mode='connectivity')` of a precomputed distance matrix,
    symmetrized 0.5 (C + C^T), by the base binding's `knn_affinity_f32`.
    Sets and returns `affinity_matrix_`."""
    var admitted = _knn_admit(fields, source, clustering, context, native_options, neighbors, automatic_neighbors)
    var n = admitted.n
    var k = admitted.k
    var a = SpectralAffinityRoom(n, public_storage, context)
    var nk = cluster_keys()
    if n == 0:
        if fields is not None:
            py_setitem(fields, nk[].k_affinity_matrix_, a.public_array)
        return a^
    var status = SpectralAffinityStatus()
    var connection = SpectralPreparationConnection(base, context)
    var request = SpectralKNNRequest(admitted.dense_address(), admitted.row_address(),
        admitted.column_address(), admitted.value_address(),
        a.address(), status.address(), n, k, admitted.nnz, admitted.sparse())
    spectral_knn_run(connection, request)
    _ = admitted  # keep the admitted Python arrays alive through the native call above
    _ = status  # retain native status storage through the call
    _ = a  # retain the public or native affinity owner through the call
    _knn_refusal(status, k)
    if fields is not None:
        py_setitem(fields, nk[].k_affinity_matrix_, a.public_array)
    return a^



# TOMBSTONE: `_sc_fit`, `_sc_resident`, `_sc_predict` (SpectralClustering's own fit, resident lease and Nystrom
# predict) deleted by lane typed-core-L4 wave 5: the class is an adapter over the Spectral member
# (providers/python/member_spectral_boundary_door.mojo `spectral_public_fit` / `spectral_public_predict`: the same
# fit, assignment, preparation, x_decomp and predict entries with the same requests; the held member state keeps
# its own resident prediction state). Recoverable at d8227f9461.



# TOMBSTONE: `_se_fit`, `_se_execute` and `_se_scope_slot` (SpectralEmbedding's fit and the function form's
# shared body, the dataset route's resident-store slot) deleted by lane typed-core-L4 wave 5b: the class's fit and
# `spectral_embedding` are adapters over the Spectral member, kind 1 (providers/python/member_spectral_boundary_door.mojo
# `se_public_fit`, `se_public_function`, `_se_store_slot`; spectral/spectral_member.mojo `_fit_se_rows`: the same
# fit entry's EMBED requests, the same preparation and x_decomp entries, the same refusals). Recoverable at the
# parent of the commit that removed them.


# TOMBSTONE: `_se_device_affinity` (the fused 'rbf' / 'precomputed_nearest_neighbors' route on an image with
# SPECTRAL_CAP_AFFINITY, lane vdf-misc3) deleted by lane typed-core-L4 wave 5b: the member's fused route
# (spectral/spectral_member.mojo `_fit_se_rows`, the same SPECTRAL_RBF / SPECTRAL_KNN requests, declining where
# this declined; no affinity download for the function form) carries it. Recoverable at the parent of the commit
# that removed it.


def _spectral_embedding(args: PythonObject, routes: SpectralRoutePins, context: PythonObject) raises -> PythonObject:
    """Unpack the public spectral_embedding arguments; retain route pins separately."""
    var b = _builtins()
    var names: List[String] = ["norm_laplacian", "drop_first"]
    var nk = cluster_keys()
    for i in range(2):  # small-loop(flags: norm_laplacian, drop_first): 2
        var value = args[6 + i]
        if py_type(value) is not b.bool:
            var type_name = py_call(py_item(b.type.__dict__, nk[].k___name__).__get__, py_type(value))
            raise Error("TypeError: mojolearn spectral_embedding: " + names[i] + " must be a bool, got "
                        + String(type_name))
    # Public convenience arguments cross the same exact scalar admission in
    # constructor-schema order. No temporary estimator/dictionary is needed.
    host_inference_scalar(args[2], context, True)
    host_inference_scalar(args[3], context, True)
    host_inference_scalar(args[4], context, True)
    host_inference_scalar(args[5], context, True)
    var options = _EmbeddingOptionPins(args[2], args[3], args[4], args[5],
        PythonObject(None), PythonObject(None), PythonObject(None))
    var config = _se_validate_options(options, context)
    # Lane typed-core-L4 wave 5b: the same member path as the class's fit (one path for both).
    return se_public_function(config, Bool(py=args[7]), Bool(py=args[6]), routes, args[1], context)


def _cfb_spectral_algorithm_operation(model: PythonObject, operation: Int, args: PythonObject,
                           context: PythonObject, supplied_binding: PythonObject, source: PythonObject) raises -> PythonObject:
    """Fit/predict shells pass (X,); route selection belongs to this owner."""
    var nk = cluster_keys()
    if operation == CFB_OPN_FAMILY_CFB_SC_FIT or operation == CFB_OPN_FAMILY_CFB_SC_FIT_PREDICT:
        # Lane typed-core-L4 wave 5: an adapter over the Spectral member (UNPACK, one member fit, PACK as views).
        spectral_public_fit(model, source, context)
        if operation == CFB_OPN_FAMILY_CFB_SC_FIT:
            return model
        return py_item(py_fields(model), nk[].k_labels_)
    if operation == CFB_OPN_FAMILY_CFB_SC_PREDICT or operation == CFB_OPN_FAMILY_CFB_SC_PREDICT_EMBEDDING:
        # The predict binding as before (the archive's CPU owner, the host binding, else the estimator's mode),
        # then the held member state's predict (`spectral_public_predict`).
        var binding = supplied_binding
        if binding is None:
            binding = spectral_public_binding(model, py_get(py_fields(model), nk[].k_numeric_mode), context)
        return spectral_public_predict(model, binding, source, operation == CFB_OPN_FAMILY_CFB_SC_PREDICT_EMBEDDING,
            context)
    if operation == CFB_OPN_FAMILY_CFB_SE_VALIDATE:
        _ = _se_validate(py_fields(model), context)
        return PythonObject(None)
    if operation == CFB_OPN_FAMILY_CFB_SE_KNN_AFFINITY:
        var base = _routed(model, "base", "_mojolearn", context["family_cfb_identical"], context)
        var result = _knn_affinity(py_fields(model), source, False, base, context)
        return result.public_array
    if operation == CFB_OPN_FAMILY_CFB_COO_TRIPLES:
        var base = spectral_umap_route(context, "base", PythonObject("identical"))
        var coo = _coo_triples(args[0], String(py=args[1]), base, context, True)
        return Python.tuple(coo.rows, coo.cols, coo.vals, PythonObject(coo.n))
    if operation == CFB_OPN_FAMILY_CFB_SE_FIT or operation == CFB_OPN_FAMILY_CFB_SE_FIT_TRANSFORM:
        # Lane typed-core-L4 wave 5b: an adapter over the Spectral member, kind 1 (UNPACK, one member fit, PACK
        # as views; the route held per estimator).
        var routed = _routes(model, context)
        se_public_fit(model, routed, source, context)
        if operation == CFB_OPN_FAMILY_CFB_SE_FIT:
            return model
        return py_item(py_fields(model), nk[].k_embedding_)
    if operation == CFB_OPN_FAMILY_CFB_SPECTRAL_EMBEDDING:
        # args[8] is the call's `device` (lane vdf-misc), admitted first in the
        # shared words. The function has the device images and the CPU
        # identical images of its three groups connected beside a GPU set
        # (`_mojolearn_spectral`, `_mojolearn_x_decomp`, `_mojolearn`:
        # python/mojolearn/_spectral_impl.py `connect_bindings`), so "cpu"
        # beside a GPU set selects those (estimator_binding_device); every
        # other admitted value runs today's process connection.
        var device = function_device_default()
        if args[8] is not None:
            device = function_device_admit(args[8], "spectral_embedding", True, True, context, _builtins())
        var routed: SpectralRoutePins
        if device.host_beside:
            routed = SpectralRoutePins(
                estimator_binding_device(device, PythonObject(None), "_mojolearn_spectral", context, False),
                estimator_binding_device(device, PythonObject(None), "_mojolearn_x_decomp", context, False),
                estimator_binding_device(device, PythonObject("identical"), "_mojolearn", context, False),
                PythonObject(None))
        else:
            routed = SpectralRoutePins(
                spectral_umap_route(context, "spectral", PythonObject(None)),
                spectral_umap_route(context, "decomp", PythonObject(None)),
                spectral_umap_route(context, "base", PythonObject("identical")), PythonObject(None))
        return _spectral_embedding(args, routed, context)
    raise Error("RuntimeError: unknown spectral operation code " + String(operation))


def cfb_spectral_vendor_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` of SpectralClustering and SpectralEmbedding: the
    vendor word of the x_decomp image the estimator's binding route names
    (`cpu` for a `device="cpu"` estimator beside a GPU set), the route every
    fit of these classes takes (`_routes`). Metadata, no input, in no loop."""
    var decomp = _routed(model, "decomp", "_mojolearn_x_decomp", PythonObject(None), context)
    # Lane IDR (wave 6): from the image's identity record (core/image_identity.mojo) when it published one.
    var vendor_text = String()
    var image_mode = 0
    if image_identity_words_of(decomp, "x_decomp", vendor_text, image_mode):
        return PythonObject(vendor_text)
    return py_call(decomp.x_decomp_vendor)


def cfb_spectral_numeric_mode_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`numeric_mode_used()` of SpectralClustering, SpectralEmbedding and
    DiffusionMap (lane mode-readback-2): the tier word of the x_decomp image
    `cfb_spectral_vendor_used` reads, from its compiled
    `x_decomp_numeric_mode` (1 identical, 0 fast). Metadata, no input, in no
    loop."""
    var decomp = _routed(model, "decomp", "_mojolearn_x_decomp", PythonObject(None), context)
    # Lane IDR (wave 6): from the image's identity record when it published one; else by name.
    var image_mode = image_identity_mode_of(decomp, "x_decomp")
    if image_mode >= 0:
        return PythonObject(device_mode_word(image_mode))
    return PythonObject(device_mode_word(Int(py=py_call(decomp.x_decomp_numeric_mode))))


def cfb_spectral_operation(model: PythonObject, operation: Int, args: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    # `operation` is the leaf code of bindings/operation_names_cfb.mojo
    # (spectral block; lane bw2-cluster: it was the name, up to twelve String
    # compares here and eleven in the algorithm owner, plus a method String
    # built per call from two suffix tests).
    classical_connect_numpy(context)
    var b = _builtins()
    if py_type(args) is not b.tuple:
        raise Error("TypeError: spectral public arguments require an exact tuple")
    var supplied_binding = PythonObject(None)
    var source_index = 0
    if operation == CFB_OPN_FAMILY_CFB_SC_PREDICT and len(args) == 2:
        # The archive recipe already carries its admitted CPU owner.
        supplied_binding = args[0]
        source_index = 1
    var clustering = operation >= CFB_OPN_FAMILY_CFB_SC_FIT and operation <= CFB_OPN_FAMILY_CFB_SC_PREDICT_EMBEDDING
    if model is None:
        return _cfb_spectral_algorithm_operation(model, operation, args, context, supplied_binding, PythonObject(None))
    var fitting = (operation == CFB_OPN_FAMILY_CFB_SC_FIT or operation == CFB_OPN_FAMILY_CFB_SC_FIT_PREDICT
                   or operation == CFB_OPN_FAMILY_CFB_SE_FIT or operation == CFB_OPN_FAMILY_CFB_SE_FIT_TRANSFORM)
    var fields = spectral_admit(model, clustering, fitting, context)
    if operation == CFB_OPN_FAMILY_CFB_SE_VALIDATE:
        for name in ["_n_components", "_n_neighbors", "_seed", "_gamma"]:  # small-loop(private validation output fields)
            if py_contains(fields, name):
                native_release_admit(fields[name], context)
        return _cfb_spectral_algorithm_operation(model, operation, args, context, supplied_binding, PythonObject(None))
    var public_prediction = operation == CFB_OPN_FAMILY_CFB_SC_PREDICT
    if public_prediction:
        # The not-fitted text's method: the only operation here is predict
        # (the old per-call `method` String gave "predict" for it).
        classical_require_fitted(model, False, "predict", context)
    var nk = cluster_keys()
    if operation == CFB_OPN_FAMILY_CFB_SE_KNN_AFFINITY and py_contains(fields, nk[].k_affinity_matrix_):
        native_release_admit(py_item(fields, nk[].k_affinity_matrix_), context)
    var source = args[source_index]
    var name = classical_estimator_name(model)
    var prepared = spectral_input(source, name, context)
    var rows = Int(py=prepared.shape[0])
    var columns = Int(py=prepared.shape[1])
    var depth = Int(py=py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0)))
    if depth == 0:
        if fitting:
            _target(args[1], rows, name, context)
        elif public_prediction:
            var width = py_get(fields, nk[].k_n_features_in_)
            if py_type(width) is b.int:
                classical_check_width(columns, Int(py=width), name)
            estimator_feature_check(model, fields, source, context)
    var initial_depth = estimator_fit_begin(fields) if fitting else 0
    var outside = not public_prediction and estimator_outside()
    var result = PythonObject(None)
    try:
        result = _cfb_spectral_algorithm_operation(model, operation, args, context, supplied_binding, prepared)
    except error:
        var refusal = _refusal(error, fitting, depth > 0, rows, columns, name)
        raise refusal^
    finally:
        if fitting:
            estimator_fit_end(model, initial_depth)
    if fitting:
        if not py_contains(fields, nk[].k_n_features_in_):
            py_setitem(fields, nk[].k_n_features_in_, PythonObject(columns))
        estimator_fit_complete(model, source, False, context)
    # predict has one result for every caller (Andrew, 2026-11-22, lane
    # predict-dtype): the labels as a NumPy view, with no caller test.
    if (((outside and fitting) or public_prediction)
            and py_type(result) is py_item(context, nk[].k_array_class) and py_get(context, nk[].k_ndarray) is not None):
        return native_array_ndarray_view(result, context)
    return result


# ---------------------------------------------------------------- DiffusionMap
# Lane sc-graph-1 (2026-11-28; Scanpy `tl.diffmap`). UNPACK: the fields, the
# connectivities as COO triples (`_coo_triples`: a SciPy matrix of any
# format read from its stored buffers, or a dense square array), their
# value refusals; RUN: the metrics image's `embed` on route
# SPECTRAL_DIFFMAP (spectral/impl/preprocessing/detail/diffmap.mojo, the
# spectral embedding's Laplacian and Lanczos), one GIL release; PACK: the
# embedding and the eigenvalues. No SpectralEmbedding schema is read: the
# class has its own two parameters.


def _dm_is_csr_record(source: PythonObject) raises -> Bool:
    """A non-SciPy object exposing `indptr`, `indices`, `data` and `shape`
    (the CSR record shared_neighbors_graph and PAGA return, or any CSR duck
    object): attribute presence only."""
    if _is_sparse(source):
        return False
    var b = _builtins()
    for name in ["indptr", "indices", "data", "shape"]:  # small-loop(the four CSR attribute names)
        if not Bool(py=family_call(b.hasattr, source, PythonObject(name))):
            return False
    return True


def _dm_csr_record(source: PythonObject, context: PythonObject) raises -> _Coo:
    """COO triples of a CSR record: the columns and values admitted as
    int32 / float32 (their own arrays when already so), the rows filled
    natively from indptr (`spectral_csr_rows`)."""
    var b = _builtins()
    var shape = family_call(b.getattr, source, PythonObject("shape"))
    if not _square(shape):
        raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix must be square, got shape "
                    + family_repr(shape))
    var n = _int(shape[0])
    var indptr = _as_i32(family_call(b.getattr, source, PythonObject("indptr")), "indptr", context)
    var cols = _as_i32(family_call(b.getattr, source, PythonObject("indices")), "indices", context)
    var vals = admit_typed(family_call(b.getattr, source, PythonObject("data")), "<f4", 1, "data", context).keep
    var nnz = Int(py=cols.shape[0])
    if Int(py=indptr.shape[0]) != n + 1 or Int(py=vals.shape[0]) != nnz:
        raise Error("ValueError: mojolearn DiffusionMap: indptr must hold n + 1 entries and data one per index")
    # THE STRUCTURE, ONCE, HERE (lane sc-hotpath-fix-1; core/csr_structure_check.mojo, split across the host
    # cores), before `spectral_csr_rows` writes a row word at every offset: an offset pair that is in order but
    # lies past the entry count would be written through before the later decrease was seen. A wrong first or
    # last offset is still `spectral_csr_rows`' own refusal, in its words.
    var structure = csr_structure_code(Int(py=classical_address(indptr)),
                                       Int(py=classical_address(cols)) if nnz > 0 else 0, n, n, nnz)
    if structure == CSR_STRUCTURE_OFFSETS:
        raise Error("ValueError: mojolearn DiffusionMap: the CSR indptr decreases")
    if structure == CSR_STRUCTURE_COLUMN:
        raise Error("ValueError: mojolearn DiffusionMap: " + csr_structure_words(structure, n, n, nnz))
    var rows = family_array(Python.tuple(nnz), "<i4", context)
    spectral_csr_rows(Int(py=classical_address(indptr)), n, nnz, Int(py=classical_address(rows)))
    _ = indptr  # keep the admitted indptr alive through the native fill above
    return _Coo(rows, cols, vals, n)


def cfb_diffmap_operation(model: PythonObject, operation: Int, args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """`DiffusionMap.fit(A)` / `fit_transform(A)`: args = (A, y)."""
    classical_connect_numpy(context)
    var b = _builtins()
    if py_type(args) is not b.tuple:
        raise Error("TypeError: DiffusionMap public arguments require an exact tuple")
    var fields = py_fields(model)
    var outside = estimator_outside()
    var source = args[0]
    var n_comps_value = py_get(fields, "n_comps")
    var random_state = py_get(fields, "random_state")
    host_inference_scalar(n_comps_value, context, True)
    host_inference_scalar(random_state, context, True)
    if py_type(n_comps_value) is not b.int:
        raise Error("TypeError: DiffusionMap: n_comps must be an int, got " + family_repr(n_comps_value))
    var k = Int(py=n_comps_value)
    if k < 1:
        raise Error("ValueError: DiffusionMap: n_comps must be at least 1, got " + String(k))
    var seed = 0 if random_state is None else _int(random_state)
    if seed < 0 or seed >= 4294967296:
        raise Error("ValueError: DiffusionMap: random_state must be in [0, 2**32), got " + String(seed))
    var depth = estimator_fit_begin(fields)
    var embedding = PythonObject(None)
    try:
        var routes = _routes(model, context)
        var coo = _dm_csr_record(source, context) if _dm_is_csr_record(source) else _coo_triples(
            source, "DiffusionMap", routes.base, context)
        var n = coo.n
        var nnz = coo.count()
        if nnz == 0:
            raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix has no nonzero entries")
        if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=coo.value_address()), nnz):
            raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix has a non-finite entry")
        if family_min_f32(FAMILY_F32P(unsafe_from_address=coo.value_address()), nnz) < 0:
            raise Error("ValueError: mojolearn DiffusionMap: the connectivity matrix has a negative entry")
        if k >= n:
            raise Error("ValueError: mojolearn DiffusionMap: n_comps=" + String(k) + " must be below the number "
                        + "of nodes (" + String(n) + ")")
        embedding = family_array(Python.tuple(n, k), "<f4", context)
        var eigenvalues = family_array(Python.tuple(k), "<f4", context)
        var connection = SpectralConnection(routes.metrics, context)
        # RUN (lane L4d, wave 6): the Spectral member, kind 2 (spectral/spectral_member.mojo `_fit_dm`: this
        # door's request and its column-count refusal, moved), one fit state for the call, the GIL released; the
        # outputs are the two arrays above, written in place.
        var plan = diffmap_member_plan(model, routes.metrics, connection, context)
        var words: List[Float64] = [Float64(SPECTRAL_KIND_DIFFMAP), 0.0, Float64(k), 0.0, 0.0, 0.0,
            bitcast[DType.float64](Int64(seed)), 0.0, 0.0, 0.0, 0.0, 0.0]
        plan.params = words^
        var triples = Array[Int, 4](fill=0)
        triples[0] = coo.row_address()
        triples[1] = coo.column_address()
        triples[2] = coo.value_address()
        triples[3] = nnz
        var call = member_new(plan)
        try:
            call.x = MemberMatrix(Int(triples.unsafe_ptr()), n, n)
            call.flags = MEMBER_X_COO
            call.dst = MemberMatrix(Int(py=classical_address(embedding)), n, k)
            call.y = MemberMatrix(Int(py=classical_address(eigenvalues)), 1, k)
            try:
                with GILReleased(Python()):
                    _ = member_call(plan.member, MEMBER_OP_FIT, call)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = fields
                _ = source
                _ = embedding
                _ = coo
                _ = eigenvalues
                raise released_error^
        finally:
            member_free(plan, call)
            _ = connection.provider
        _ = triples
        _ = coo  # keep the admitted triples alive through the native call above
        # PACK
        py_setitem(fields, "embedding_", embedding)
        py_setitem(fields, "eigenvalues_", eigenvalues)
        py_setitem(fields, "n_features_in_", PythonObject(n))
    finally:
        estimator_fit_end(model, depth)
    estimator_fit_complete(model, source, False, context)
    if operation == CFB_OPN_FAMILY_CFB_DM_FIT:
        return model
    if outside:
        return native_array_ndarray_view(embedding, context)
    return embedding


# ---------------------------------------------------------------- diffusion pseudotime
# Lane sc-dpt-1 (2026-11-28; Haghverdi et al. 2016, Scanpy `tl.dpt` with n_branchings 0). UNPACK: the map (an
# instance of the class the shell passes, fitted), root, n_dcs and n_branchings refused by name, the fitted
# eigenvalues and eigenvectors admitted as float32 (the fitted Arrays themselves: nothing is copied for a map
# `fit` made); RUN: the map's own spectral image (its device), route SPECTRAL_DPT, one GIL release; PACK: the
# pseudotimes, and the refusal of a map with no finite distance (Scanpy's empty maximum). Nothing of
# `cfb_diffmap_operation` runs here, and nothing here runs on `fit`.


def _dpt_index(value: PythonObject, name: String, context: PythonObject) raises -> Int:
    """An integer argument: an admitted scalar (a Python int or a NumPy integer, `operator.index`), a bool
    refused."""
    var b = _builtins()
    host_inference_scalar(value, context, False)
    if py_type(value) is b.bool:
        raise Error("TypeError: diffusion_pseudotime: " + name + " must be an integer, got a bool")
    var index = PythonObject(None)
    try:
        index = family_call(native_loaded_module("operator").index, value)
    except:
        raise Error("TypeError: diffusion_pseudotime: " + name + " must be an integer, got " + family_repr(value))
    return Int(py=index)


def cfb_dpt_operation(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`DiffusionMap.pseudotime(root, ...)` and `manifold.diffusion_pseudotime(map, root, ..., device)`: args =
    (the DiffusionMap class, map, root, n_dcs, n_branchings, device; None for the method)."""
    classical_connect_numpy(context)
    var b = _builtins()
    if py_type(args) is not b.tuple or len(args) != 6:
        raise Error("TypeError: diffusion_pseudotime public arguments require an exact tuple of six")
    var dm = args[1]
    if not Bool(py=family_call(b.isinstance, dm, args[0])):
        raise Error("TypeError: diffusion_pseudotime: the map must be a mojolearn.manifold.DiffusionMap, got "
                    + family_repr(py_type(dm)))
    if args[5] is not None:
        # A query of a fitted map runs where the map lives (its own route, below); an explicit `device` only
        # states the side the caller expects, and a disagreement is refused before any work
        # (core/function_device_fitted.mojo, as hdbscan.approximate_predict). None is one identity compare.
        var device = function_device_admit(args[5], "diffusion_pseudotime", True, True, context, b)
        function_device_fitted(device, device_request(py_fields(dm), b), "diffusion_pseudotime", "DiffusionMap")
    # n_branchings first: branch detection (Scanpy's n_branchings > 0) is another algorithm
    var n_branchings = _dpt_index(args[4], "n_branchings", context)
    if n_branchings < 0:
        raise Error("ValueError: diffusion_pseudotime: n_branchings must be 0, got " + String(n_branchings))
    if n_branchings > 0:
        raise Error("NotImplementedError: diffusion_pseudotime: n_branchings=" + String(n_branchings)
                    + " (branch detection, Scanpy's tl.dpt n_branchings > 0) is not implemented; pass 0")
    var fields = py_fields(dm)
    if not py_contains(fields, "embedding_") or not py_contains(fields, "eigenvalues_"):
        _ = classical_not_fitted_class(context)
        raise Error("NotFittedError: This DiffusionMap instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using pseudotime.")
    var vectors = admit_typed(py_get(fields, "embedding_"), "<f4", 2, "embedding_", context)
    var values = admit_typed(py_get(fields, "eigenvalues_"), "<f4", 1, "eigenvalues_", context)
    var n = vectors.shape[0]
    var stride = vectors.shape[1]
    if values.shape[0] != stride:
        raise Error("ValueError: diffusion_pseudotime: the map holds " + String(values.shape[0])
                    + " eigenvalues for " + String(stride) + " components")
    var root = _dpt_index(args[2], "root", context)
    if root < 0 or root >= n:
        raise Error("ValueError: diffusion_pseudotime: root=" + String(root) + " is not a cell of the map (it has "
                    + String(n) + ")")
    var used = stride
    if args[3] is not None:
        used = _dpt_index(args[3], "n_dcs", context)
        if used < 1 or used > stride:
            raise Error("ValueError: diffusion_pseudotime: n_dcs=" + String(used) + " must be in [1, "
                        + String(stride) + "], the map's components; compute the map with more components first")
    var pseudotime = family_array(Python.tuple(n), "<f4", context)
    var scale = family_array(Python.tuple(1), "<f4", context)
    var connection = SpectralConnection(
        _routed(dm, "spectral", "_mojolearn_spectral", PythonObject(None), context), context)
    var request = SpectralEmbeddingRequest(
        SpectralInput(values.addr, 0, 0, vectors.addr, SPECTRAL_DPT, n, used, 0, 0,
                      Int(py=classical_address(scale))),
        Int(py=classical_address(pseudotime)), SpectralEmbeddingOptions(stride, 1, root, False, False, 0, 0.0))
    # RUN
    var n_out = spectral_embedding_run(connection, request)
    _ = vectors^  # keep the admitted eigenvectors alive through the native call above
    _ = values^
    if n_out != 1:
        raise Error("RuntimeError: mojolearn diffusion_pseudotime: the kernel returned " + String(n_out)
                    + " columns where 1 was expected")
    # PACK
    var m = FAMILY_F32P(unsafe_from_address=Int(py=classical_address(scale)))[0]
    _ = scale  # read through its address on the line above
    if not (m >= Float32(0)):
        raise Error("ValueError: diffusion_pseudotime: no cell has a finite distance to the root")
    if estimator_outside():
        return native_array_ndarray_view(pseudotime, context)
    return pseudotime
