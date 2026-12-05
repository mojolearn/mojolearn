# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Spectral family (SpectralClustering, kind 0).

UNPACK / PACK of core/spectral_member.mojo, in the family's place in
`bindings/member_boundary_door.mojo`. Admit answers True for every
instance the class's fit admits (lane mf-clu6): every affinity, with or
without prediction data, after the class's own checks (`_sc_validate`, run
on a SCRATCH copy of the instance dictionary: the derived `_n_clusters`,
`_n_neighbors`, `_n_init`, `_eigen_tol`, `_gamma`, `_seed` it writes land in
the copy, so the template estimator a caller holds is never written; PACK
runs it again on the clone, which receives them as the class's fit writes
them).
SpectralEmbedding (kind 1, lane mf-member8) is a fit + export member (no
transform, no predict): `_se_admit` runs the class's checks (`_se_validate`)
on a scratch copy and builds the route of its fit (`_routes`: the metrics
image's spectral entry, the base image's preparation entry for
'precomputed_nearest_neighbors' or a graph affinity on a fit entry without
the dense capability, the x_decomp image for 'rbf'); `_se_pack` publishes what
`_se_execute` publishes for the affinity.

Route: `route.entry` = the class's fit binding (`_mojolearn_spectral`, the
process default mode) `spectral_native_api_v1` entry; `route.second` = its
predict binding (the host binding of the estimator's route, else
`_mojolearn_spectral` in the estimator's mode), whose mode and vendor are the
route's and whose capability word is `route.flags`; `route.third` = the
x_cluster image's `spectral_assign_native_api_v1` entry (the estimator's
mode); `route.fourth` = the base image's `spectral_preparation_native_api_v1`
entry (identical; 'precomputed_nearest_neighbors', or a graph affinity on a
fit entry without the dense capability); `route.fifth` = the x_decomp
image's entry ('rbf'). Pack publishes what the class's fit publishes for the
affinity: affinity_matrix_ (the precomputed X's copy, or the built affinity)
and n_features_in_ ('rbf'), or input_copied_ False, _fit_X (with prediction
data) and n_features_in_ (the dataset route); then embedding_,
n_components_, n_iter_assign_ ('discretize' only), labels_ and, with
prediction data, the four prediction-data arrays.

SpectralClustering's PUBLIC methods (lane typed-core-L4, wave 5) are adapters
over the same member, at the end of this file (`spectral_public_fit`,
`spectral_public_predict`), called by the lifecycle shell of
bindings/cfb_spectral_door.mojo: UNPACK, one member call, PACK as views of the
held state (THE VIEW HOLD); see the notes of that section.
"""
from std.memory import bitcast, unsafe_memcpy
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of
from bindings.admitted_family_door import admit_family
from bindings.cfb_spectral_admit_unpack import _routed, _sc_validate, SpectralPreparationConnection
from bindings.cfb_spectral_admit_unpack import _se_validate
from bindings.cfb_spectral_admit_unpack import (
    _builtins, _int, _densified, _shape_of, _square, _is_sparse, _sparse_triples, _coo_of_triples,
    _x_decomp_input, _knn_admit, _scalar_repr,
)
from bindings.admitted_family_door import admit_family_input, admit_family_f64
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.cluster_native_door import _reference_queries
from bindings.cluster_keys_unpack import cluster_keys
from bindings.classical_arrays_door import classical_is_array
from bindings.family_common_pack import family_call, family_field
from bindings.family_common_unpack import family_repr
from bindings.family_raw_attr_pack import family_raw_get_or
from bindings.family_raw_attr_unpack import family_raw_has
from bindings.member_family_view_pack import member_family_view
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, MEMBER_HELD_NO_ARRAY, member_held_key, member_held_object_keep,
    member_held_view_identify, member_held_object_view, member_route_plan, member_route_keep,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from spectral.spectral_member_kinds import SPECTRAL_KIND_DIFFMAP
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze, fitted_is_freezable
from bindings.py_balanced import py_item, py_contains
from core.member_abi import (
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_X_COO, MEMBER_REFS_LENT, MEMBER_F32, MEMBER_I32, member_resolve_family,
)
from core.member_families import MEMBER_FAMILY_SPECTRAL
from core.spectral_native_api import SPECTRAL_CAP_RESIDENT
from std.python._cpython import GILReleased
from bindings.family_raw_attr_pack import family_raw_get
from core.spectral_native_api import SPECTRAL_CAP_DENSE
from core.spectral_preparation_api import SPECTRAL_PREPARATION_COUNT
from x_decomp.descriptor_schema import XD_ABI_NAME, XD_OPERATION_COUNT
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_array
from bindings.member_owner_unpack import MemberOwner, member_host_only
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get, py_fields, py_setitem, py_type
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.spectral_native_boundary_unpack import SpectralConnection
from bindings.spectral_umap_routes_unpack import spectral_umap_entry
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU, device_vendor_code
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE,
    MEMBER_F64,
)
from core.spectral_assignment_api import SPECTRAL_ASSIGN_ABI, SPECTRAL_ASSIGN_COUNT
from core.spectral_native_api import SPECTRAL_MODE, SPECTRAL_NATIVE_COUNT
from providers.python.estimator_binding_pyapi_door import estimator_binding_host
from providers.python.host_estimator_binding_pyapi_door import host_estimator_binding, estimator_member_binding
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_connect_factory_once, neural_descriptor_connect_once,
)
# Lane typed-core-L4 wave 5b: the SpectralEmbedding public adapters (end of file).
from bindings.spectral_native_boundary_unpack import SpectralRoutePins
from bindings.function_scope_door import FunctionScope
from bindings.classical_pandas_door import classical_admit_value
from core.spectral_embedding_config import SpectralEmbeddingConfig
from core.metrics_store_ref import metrics_store_find, METRICS_STORE_PREFIX
from core.spectral_native_api import SPECTRAL_CAP_DEV_STORE
from core.member_abi import MEMBER_OP_TRANSFORM
from spectral.cfb_spectral_run import spectral_eigenpairs_fit

comptime _KIND_SPECTRAL = 0
comptime _KIND_EMBEDDING = 1
comptime _AFF_NN = 0
comptime _AFF_PRECOMPUTED = 1
comptime _AFF_RBF = 2
comptime _AFF_PNN = 3
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def _held_keep_or_free(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """`member_held_object_keep` of a NEW `state` (obligation 4 of bindings/member_held_view_door.mojo THE SAFETY
    RULES; wave 7 round 3, lane R3-CLU): the keep's only raise before it allocates the owner is its type refusal
    (the owner type is not loaded): the state is then still the caller's and is freed here, never leaked; any
    later raise is the owner's to free."""
    try:
        return member_held_object_keep(model, plan_key, context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def _vendor(binding: PythonObject) raises -> Int:
    # Lane IDR (wave 6): from the binding's identity record (core/image_identity.mojo) when it published one.
    var vendor_text = String()
    var image_mode = 0
    if not image_identity_words_of(binding, "spectral", vendor_text, image_mode):
        vendor_text = String(py_call(binding.spectral_vendor))
    var vendor = device_vendor_code(vendor_text)
    if vendor < 0:
        raise Error("ImportError: mojolearn: the spectral binding names no vendor")
    return vendor


def spectral_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. False where the class's own doors run the
    instance (see the module notes)."""
    if kind == _KIND_EMBEDDING:
        return _se_admit(model, fields, context, owner)
    if kind != _KIND_SPECTRAL:
        # Kinds 0 and 1 are marked (python/mojolearn/_spectral_impl.py); any
        # other mark is the member's own NEW refusal, raised here.
        raise Error("member ABI: spectral member kind " + String(kind) + " is not published")
    classical_connect_numpy(context)
    # The class's fit checks, in its order (`_sc_fit`), on a scratch copy:
    # `_sc_validate` writes its derived fields into the dictionary it reads.
    var builtins = native_loaded_module("builtins")
    var scratch = py_call(builtins.dict, fields)
    var config = _sc_validate(scratch, context)
    var prediction_data = py_get(fields, PythonObject("prediction_data"), PythonObject(None))
    if py_type(prediction_data) is not builtins.bool:
        raise Error("TypeError: mojolearn SpectralClustering: prediction_data must be a bool, "
                    + "got " + String(py_type(prediction_data).__name__))
    var affinity_code = _affinity_code(config.affinity)
    var mode_word = py_get(fields, PythonObject("numeric_mode"), PythonObject(None))
    var fit_dense = _sc_route(model, affinity_code, mode_word, PythonObject(None), False, context, owner)
    var options = config.fit
    var words: List[Float64] = [Float64(_KIND_SPECTRAL), Float64(options.clusters), Float64(options.components),
        Float64(options.initializations), Float64(options.neighbors), options.tolerance,
        bitcast[DType.float64](Int64(options.seed)), Float64(config.assignment), Float64(affinity_code),
        1.0 if options.keep_state else 0.0, config.gamma, 1.0 if fit_dense else 0.0]
    owner.plan.params = words^
    return True


def _sc_route(model: PythonObject, affinity_code: Int, mode_word: PythonObject, given_predict: PythonObject,
    wide: Bool, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """The SpectralClustering member's route and pins (moved unchanged out of
    `spectral_member_admit`, lane typed-core-L4 wave 5, so the public
    adapter resolves the same route once per estimator): the fit, predict,
    assignment, preparation and x_decomp entries `_sc_fit` and `_sc_predict`
    ran. `given_predict`: the predict binding the caller already resolved
    (None: resolved here, as the class's predict door asks it). `wide`: the
    fit reads a dense 'precomputed' X as float64 COO words (`_coo_triples`),
    which needs the preparation entry on any fit entry. Returns whether the
    fit entry serves a dense affinity (SPECTRAL_CAP_DENSE)."""
    # The fit binding: the process default mode, as `_routes` asks it. An explicit HostSpectralClustering (its
    # own host-only word, lane mf-iterimp3b): its import-connected host image for every binding of the route
    # (`estimator_member_binding`, `estimator_binding_host`), never a device one beside it.
    var host_class = member_host_only(model)
    var fit_binding = (estimator_member_binding(model, "_mojolearn_spectral", context) if host_class
                       else _routed(model, "spectral", "_mojolearn_spectral", PythonObject(None), context))
    var fit = SpectralConnection(fit_binding, context)
    var fit_mode = fit.driver.metadata(SPECTRAL_MODE)
    var fit_vendor = _vendor(fit_binding)
    # The predict binding, as the class's predict door asks it.
    var predict_binding = given_predict
    if predict_binding is None:
        predict_binding = host_estimator_binding(model, "_mojolearn_spectral", mode_word, context)
    if predict_binding is None:
        predict_binding = _routed(model, "spectral", "_mojolearn_spectral", mode_word, context)
    var query = SpectralConnection(predict_binding, context)
    var mode = query.driver.metadata(SPECTRAL_MODE)
    var vendor = _vendor(predict_binding)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(fit.driver.entry, entry_ref_word(fit_mode, fit_vendor, SPECTRAL_NATIVE_COUNT))
    route.second = EntryRef(query.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_NATIVE_COUNT))
    route.has_second = True
    route.flags = query.capabilities
    # The assignment entry (x_cluster, the estimator's mode), as `_sc_fit` runs it.
    var cluster_binding = (estimator_binding_host(model, "_mojolearn_x_cluster", context) if host_class
                           else _routed(model, "cluster", "_mojolearn_x_cluster", mode_word, context))
    var factory = spectral_umap_entry(cluster_binding, "spectral_assign_native_api_v1", context)
    var assign = neural_descriptor_connect_factory_once(factory, String(SPECTRAL_ASSIGN_ABI), SPECTRAL_ASSIGN_COUNT)
    route.third = EntryRef(assign.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry,
        entry_ref_word(mode, vendor, SPECTRAL_ASSIGN_COUNT))
    route.has_third = True
    # A graph affinity goes to the fit entry dense when it serves dense
    # matrices, else as COO triples (`_sc_fit`'s `use_dense`).
    var fit_dense = (fit.capabilities & SPECTRAL_CAP_DENSE) != 0
    var base_binding = PythonObject(None)
    var preparation = PythonObject(None)
    if _sc_needs_preparation(affinity_code, fit_dense, wide):
        # The base image's preparation entry (COO count/fill, the k-NN
        # affinity), identical only, as `_routes` asks it.
        base_binding = (estimator_binding_host(model, "_mojolearn", context) if host_class
                        else _routed(model, "base", "_mojolearn", context["family_cfb_identical"], context))
        var prep = SpectralPreparationConnection(base_binding, context)
        route.fourth = EntryRef(prep.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_PREPARATION_COUNT))
        route.has_fourth = True
        preparation = prep.provider
    var decomp_binding = PythonObject(None)
    var decomp = PythonObject(None)
    if affinity_code == _AFF_RBF:
        # The x_decomp image's RBF cells (process default mode), as `_routes` asks it.
        decomp_binding = (estimator_binding_host(model, "_mojolearn_x_decomp", context) if host_class
                          else _routed(model, "decomp", "_mojolearn_x_decomp", PythonObject(None), context))
        decomp = neural_descriptor_connect_once(decomp_binding, "x_decomp_native_api_v1", String(XD_ABI_NAME),
            XD_OPERATION_COUNT)
        route.fifth = EntryRef(decomp.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry,
            entry_ref_word(mode, vendor, XD_OPERATION_COUNT))
        route.has_fifth = True
    owner.plan.route = route
    owner.pins = Python.tuple(fit_binding, fit.provider, predict_binding, query.provider, cluster_binding, assign,
        base_binding, preparation, decomp_binding, decomp)
    return fit_dense


def _sc_needs_preparation(affinity_code: Int, fit_dense: Bool, wide: Bool) -> Bool:
    """Whether a fit reads the base image's preparation entry: the k-NN
    affinity, a graph affinity's COO count / fill on a fit entry without the
    dense capability, or a float64 'precomputed' X's COO words."""
    return affinity_code == _AFF_PNN or (affinity_code != _AFF_NN and not fit_dense) or wide


def _se_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """Lane mf-member8: UNPACK of a SpectralEmbedding member: the class's
    checks (`_se_validate`, on a scratch copy of the instance dictionary: the
    derived `_n_components`, `_n_neighbors`, `_seed`, `_gamma` land in the
    copy; PACK runs it again on the clone), its two flags, and the route of
    its fit (`_routes`: metrics and x_decomp in the process default mode, the
    base image identical)."""
    classical_connect_numpy(context)
    var builtins = native_loaded_module("builtins")
    var scratch = py_call(builtins.dict, fields)
    var config = _se_validate(scratch, context)
    var drop_first = Bool(py=py_call(builtins.bool, family_raw_get(model, "_drop_first")))
    var norm_laplacian = Bool(py=py_call(builtins.bool, family_raw_get(model, "_norm_laplacian")))
    var affinity_code = _affinity_code(config.affinity)
    var host_class = member_host_only(model)
    var fit_binding = (estimator_member_binding(model, "_mojolearn_spectral", context) if host_class
                       else _routed(model, "spectral", "_mojolearn_spectral", PythonObject(None), context))
    var fit_dense = _se_route(model, fit_binding, PythonObject(None), PythonObject(None), affinity_code, context,
        owner)
    owner.plan.params = _se_words(config, affinity_code, fit_dense, drop_first, norm_laplacian)
    return True


def _se_words(config: SpectralEmbeddingConfig, affinity_code: Int, fit_dense: Bool, drop_first: Bool,
    norm_laplacian: Bool) -> List[Float64]:
    """The fifteen NEW words of a SpectralEmbedding state (moved unchanged out of `_se_admit`, lane typed-core-L4
    wave 5b, so the public adapters build the same words)."""
    var automatic = (1 if config.automatic_neighbors else 0) + (2 if config.automatic_gamma else 0)
    var words: List[Float64] = [Float64(_KIND_EMBEDDING), 0.0, Float64(config.components), 0.0,
        Float64(config.neighbors), config.tolerance, bitcast[DType.float64](Int64(config.seed)), -1.0,
        Float64(affinity_code), 0.0, config.gamma, 1.0 if fit_dense else 0.0, 1.0 if drop_first else 0.0,
        1.0 if norm_laplacian else 0.0, Float64(automatic)]
    return words^


def _se_route(model: PythonObject, fit_binding: PythonObject, base_given: PythonObject, decomp_given: PythonObject,
    affinity_code: Int, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """The SpectralEmbedding member's route and pins (moved unchanged out of `_se_admit`, lane typed-core-L4
    wave 5b, so the class's public fit and the function form resolve the same route): the fit binding's spectral
    entry (`route.entry`, its capability word `route.flags`), the base image's preparation entry for
    'precomputed_nearest_neighbors' or a graph affinity on a fit entry without the dense capability
    (`route.fourth`), the x_decomp image's entry for 'rbf' (`route.fifth`). `base_given` / `decomp_given`: the
    caller's modules (the function form's routes; the public fit's `_routes`), or None: resolved here from
    `model` as `_se_admit` resolves them (`model` None: the function form, never host-only). Returns whether the
    fit entry serves a dense affinity (SPECTRAL_CAP_DENSE)."""
    var host_class = False
    if model is not None:
        host_class = member_host_only(model)
    var fit = SpectralConnection(fit_binding, context)
    var mode = fit.driver.metadata(SPECTRAL_MODE)
    var vendor = _vendor(fit_binding)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(fit.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_NATIVE_COUNT))
    route.flags = fit.capabilities
    var fit_dense = (fit.capabilities & SPECTRAL_CAP_DENSE) != 0
    var base_binding = PythonObject(None)
    var preparation = PythonObject(None)
    if affinity_code == _AFF_PNN or (affinity_code != _AFF_NN and not fit_dense):
        base_binding = base_given
        if base_binding is None:
            base_binding = (estimator_binding_host(model, "_mojolearn", context) if host_class
                            else _routed(model, "base", "_mojolearn", context["family_cfb_identical"], context))
        var prep = SpectralPreparationConnection(base_binding, context)
        route.fourth = EntryRef(prep.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_PREPARATION_COUNT))
        route.has_fourth = True
        preparation = prep.provider
    var decomp_binding = PythonObject(None)
    var decomp = PythonObject(None)
    if affinity_code == _AFF_RBF:
        decomp_binding = decomp_given
        if decomp_binding is None:
            decomp_binding = (estimator_binding_host(model, "_mojolearn_x_decomp", context) if host_class
                              else _routed(model, "decomp", "_mojolearn_x_decomp", PythonObject(None), context))
        decomp = neural_descriptor_connect_once(decomp_binding, "x_decomp_native_api_v1", String(XD_ABI_NAME),
            XD_OPERATION_COUNT)
        route.fifth = EntryRef(decomp.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry,
            entry_ref_word(mode, vendor, XD_OPERATION_COUNT))
        route.has_fifth = True
    owner.plan.route = route
    owner.pins = Python.tuple(fit_binding, fit.provider, base_binding, preparation, decomp_binding, decomp)
    return fit_dense


def _se_pack(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    """Lane mf-member8: `_se_execute`'s publications for the affinity, in its
    order: 'rbf' gamma_, affinity_matrix_ and n_features_in_; the dataset
    route input_copied_ (False: the member reads the caller's admitted X) and
    n_features_in_; n_neighbors_ (every route but a sparse precomputed one);
    then embedding_. The derived fields of `_se_validate` are written on the
    clone first, as the class's fit writes them."""
    var model_fields = py_fields(model)
    lifecycle_admit_fields(model_fields)
    _ = _se_validate(model_fields, context)
    var affinity = Int(plan.params[8])
    var call = MemberCall(plan.route, state)
    _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var k = Int(scalars[0])
    var neighbors = Int(scalars[1])
    var features = Int(scalars[2])
    var gamma = scalars[3]
    _export(plan, call, MEMBER_BLOCK_FAMILY + 1)
    var n = call.dst.rows
    var embedding = _f32_array(call.dst, Python.tuple(n, k), context)
    if affinity == _AFF_RBF:
        _export(plan, call, MEMBER_BLOCK_FAMILY + 7)
        var built = _f32_array(call.dst, Python.tuple(call.dst.rows, call.dst.cols), context)
        py_setitem(model_fields, "gamma_", PythonObject(gamma))
        py_setitem(model_fields, "affinity_matrix_", built)
        py_setitem(model_fields, "n_features_in_", PythonObject(features))
    if affinity == _AFF_NN:
        py_setitem(model_fields, "input_copied_", PythonObject(False))
    if neighbors >= 0:
        py_setitem(model_fields, "n_neighbors_", PythonObject(neighbors))
    if affinity == _AFF_NN:
        py_setitem(model_fields, "n_features_in_", PythonObject(features))
    py_setitem(model_fields, "embedding_", embedding)


def _se_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """Round b (lane mf-member8): a member state from a fitted SpectralEmbedding (a meta-estimator's held
    estimator): embedding_, the 'rbf' affinity_matrix_ when published, and the scalars [n_components_,
    n_neighbors_, n_features_in_, gamma_] (-1 for one not published)."""
    var source = py_get(fields, PythonObject("embedding_"), PythonObject(None))
    if source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var embedding = admit_family(source, 2, "embedding_", context).array
    var names: List[String] = ["n_neighbors_", "n_features_in_", "gamma_"]
    var scalars: List[Float64] = [Float64(Int(py=embedding.shape[1])), -1.0, -1.0, -1.0]
    for j in range(3):  # small-loop(three published scalars)
        var value = py_get(fields, PythonObject(names[j]), PythonObject(None))
        if value is not None:
            scalars[j + 1] = Float64(py=value)
    var built = PythonObject(None)
    if Int(plan.params[8]) == _AFF_RBF:
        var held = py_get(fields, PythonObject("affinity_matrix_"), PythonObject(None))
        if held is not None:
            built = admit_family(held, 2, "affinity_matrix_", context).array
    var call = member_new(plan)
    try:
        _import(plan, call, MEMBER_BLOCK_FAMILY + 1, _view(embedding, Int(py=embedding.shape[0]),
                                                           Int(py=embedding.shape[1])))
        if built is not None:
            _import(plan, call, MEMBER_BLOCK_FAMILY + 7, _view(built, Int(py=built.shape[0]), Int(py=built.shape[1])))
        _import(plan, call, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 4, MEMBER_F64),
                MEMBER_IMPORT_DONE)
    except error:
        member_free(plan, call)
        raise error
    _ = embedding
    _ = built
    _ = len(scalars)
    return call.state


def _affinity_code(affinity: String) raises -> Int:
    """The affinity names `_sc_validate` admits, as NEW word 8 carries them."""
    if affinity == "nearest_neighbors":
        return _AFF_NN
    if affinity == "precomputed":
        return _AFF_PRECOMPUTED
    if affinity == "rbf":
        return _AFF_RBF
    if affinity == "precomputed_nearest_neighbors":
        return _AFF_PNN
    raise Error("mojolearn SpectralClustering: affinity='" + affinity + "' passed the class's checks but has"
                + " no member code")


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)


def _f32_array(view: MemberMatrix, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    var array = family_array(shape, "<f4", context)
    var count = view.rows * view.cols
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(array))), src=f32_ptr(view.data), count=count)
    return array


def spectral_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the class's fit publishes them for its affinity (`_sc_fit`: same names,
    dtypes, shapes and order)."""
    classical_connect_numpy(context)
    if Int(plan.params[0]) == _KIND_EMBEDDING:
        _se_pack(model, context, plan, state)
        return
    var model_fields = py_fields(model)
    lifecycle_admit_fields(model_fields)
    # The derived fields the class's fit writes (`_n_clusters`, `_n_neighbors`,
    # `_n_init`, `_eigen_tol`, `_gamma`, `_seed`), into the clone, by the
    # class's own checks (the admit ran them on a scratch copy).
    _ = _sc_validate(model_fields, context)
    var clusters = Int(plan.params[1])
    var assignment = Int(plan.params[7])
    var affinity = Int(plan.params[8])
    var keep = plan.params[9] != 0.0
    var call = MemberCall(plan.route, state)
    _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var k = Int(scalars[0])
    var iterations = Int(scalars[1])
    _export(plan, call, MEMBER_BLOCK_FAMILY)
    var n = call.dst.cols
    var labels = family_array(Python.tuple(n), "<i4", context)
    if n > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=Int(py=classical_address(labels))),
            src=_I32P(unsafe_from_address=call.dst.data), count=n)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 6)
    var d = call.dst.cols
    var training = _f32_array(call.dst, Python.tuple(call.dst.rows, d), context)
    var built = PythonObject(None)
    if affinity == _AFF_RBF or affinity == _AFF_PNN:
        _export(plan, call, MEMBER_BLOCK_FAMILY + 7)
        built = _f32_array(call.dst, Python.tuple(n, n), context)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 1)
    var embedding = _f32_array(call.dst, Python.tuple(n, k), context)
    var eigenvalues = PythonObject(None)
    var eigenvectors = PythonObject(None)
    var diagonal = PythonObject(None)
    var centroids = PythonObject(None)
    if keep:
        _export(plan, call, MEMBER_BLOCK_FAMILY + 2)
        eigenvalues = _f32_array(call.dst, Python.tuple(k), context)
        _export(plan, call, MEMBER_BLOCK_FAMILY + 3)
        eigenvectors = _f32_array(call.dst, Python.tuple(n, k), context)
        _export(plan, call, MEMBER_BLOCK_FAMILY + 4)
        diagonal = _f32_array(call.dst, Python.tuple(n), context)
        _export(plan, call, MEMBER_BLOCK_FAMILY + 5)
        centroids = _f32_array(call.dst, Python.tuple(clusters, k), context)
    var dropped: List[String] = ["_pd_eigenvalues", "_pd_eigenvectors", "_pd_diag", "_pd_centroids", "_fit_X",
        "affinity_matrix_"]
    for i in range(len(dropped)):  # small-loop(prediction data and affinity: six cached attribute names)
        _ = py_call(model_fields.pop, PythonObject(dropped[i]), PythonObject(None))
    if affinity == _AFF_PRECOMPUTED:
        # The class publishes the X it was given; the member's copy of it.
        py_setitem(model_fields, "affinity_matrix_", training)
    elif affinity == _AFF_RBF:
        py_setitem(model_fields, "affinity_matrix_", built)
        py_setitem(model_fields, "n_features_in_", PythonObject(d))
    elif affinity == _AFF_PNN:
        py_setitem(model_fields, "affinity_matrix_", built)
    else:
        py_setitem(model_fields, "input_copied_", PythonObject(False))
        if keep:
            py_setitem(model_fields, "_fit_X", training)
        py_setitem(model_fields, "n_features_in_", PythonObject(d))
    py_setitem(model_fields, "embedding_", embedding)
    py_setitem(model_fields, "n_components_", PythonObject(k))
    _ = py_call(model_fields.pop, PythonObject("n_iter_assign_"), PythonObject(None))
    if assignment == 0:
        py_setitem(model_fields, "n_iter_assign_", PythonObject(iterations))
    # TOMBSTONE: `cres_forget(model, CRES_SPECTRAL)` (the old door's resident lease table) deleted by lane
    # typed-core-L4 wave 5: the table has no spectral entry any more (the held member state keeps its own
    # resident prediction state). Recoverable at d8227f9461.
    py_setitem(model_fields, "labels_", labels)
    if keep:
        py_setitem(model_fields, "_pd_eigenvalues", eigenvalues)
        py_setitem(model_fields, "_pd_eigenvectors", eigenvectors)
        py_setitem(model_fields, "_pd_diag", diagonal)
        py_setitem(model_fields, "_pd_centroids", centroids)


def _import(plan: MemberPlan, mut call: MemberCall, block: Int, view: MemberMatrix, flags: Int = 0) raises:
    call.block = block
    call.x = view
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)


def _view(array: PythonObject, rows: Int, cols: Int) raises -> MemberMatrix:
    if rows * cols == 0:
        return MemberMatrix(0, rows, cols)
    return MemberMatrix(Int(py=classical_address(array)), rows, cols)


def spectral_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding the prediction data of a fitted
    model (`_fit_X`, `_pd_eigenvalues`, `_pd_eigenvectors`, `_pd_diag`,
    `_pd_centroids`, n_components_, n_iter_assign_). The caller frees it
    (`member_free`). `query` (the public predict's hold miss, wave 6 audit
    AN): an n_iter_assign_ that is not a number imports as -1 instead of a
    refusal, as the old predict (f2ed0dbf1e bindings/cfb_spectral_door.mojo
    `_sc_predict` :1020-1113) never read it."""
    var lent = PythonObject(None)
    return _spectral_state(model, fields, context, plan, query, False, lent)


def _spectral_state(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    query: Bool, lend: Bool, mut lent: PythonObject) raises -> Int:
    """`spectral_member_state`. `lend` (the public predict's hold miss, lane SAVE-F, w7b F4): the admitted
    training rows, when they are an exact mojolearn Array (`_fit_X` itself, or the admission's cast copy: the
    fit's own rule for a lent X, so the first resident predict can freeze it as the old door froze `_fit_X`),
    are LENT to the state (IMPORT with MEMBER_REFS_LENT: no copy) and returned in `lent` for the caller's held
    owner to pin for the state's life; the old predict read `_fit_X` by address on every call. The META import
    (`lend` False) copies, as before."""
    classical_connect_numpy(context)
    if Int(plan.params[0]) == _KIND_EMBEDDING:
        return _se_state(fields, context, plan)
    # A precomputed fit keeps no training rows (its queries are affinities).
    var precomputed = Int(plan.params[8]) == _AFF_PRECOMPUTED
    var source = py_get(fields, PythonObject("_fit_X"), PythonObject(None))
    var values_source = py_get(fields, PythonObject("_pd_eigenvalues"), PythonObject(None))
    if (source is None and not precomputed) or values_source is None:
        raise Error("mojolearn SpectralClustering.predict: prediction data was not stored. Fit with"
            + " SpectralClustering(prediction_data=True), which keeps the eigenpairs, degrees and centroids"
            + " the Nystrom extension needs (DEVIATION 2860)")
    var training = PythonObject(None)
    if not precomputed:
        training = admit_family(source, 2, "fitted training rows", context).array
    var eigenvalues = admit_family(values_source, 1, "fitted eigenvalues", context).array
    var eigenvectors = admit_family(py_get(fields, PythonObject("_pd_eigenvectors"), PythonObject(None)), 2,
        "fitted eigenvectors", context).array
    var diagonal = admit_family(py_get(fields, PythonObject("_pd_diag"), PythonObject(None)), 1,
        "fitted degree diagonal", context).array
    var centroids = admit_family(py_get(fields, PythonObject("_pd_centroids"), PythonObject(None)), 2,
        "fitted centroids", context).array
    var n = Int(py=diagonal.shape[0]) if precomputed else Int(py=training.shape[0])
    var d = 0 if precomputed else Int(py=training.shape[1])
    var k = Int(py=eigenvalues.shape[0])
    var iterations = py_get(fields, PythonObject("n_iter_assign_"), PythonObject(None))
    var assigned = -1.0
    if iterations is not None:
        if query:
            try:
                assigned = Float64(py=iterations)
            except:
                assigned = -1.0
        else:
            assigned = Float64(py=iterations)
    var scalars: List[Float64] = [Float64(k), assigned]
    # Lent only when `_fit_X` is an exact mojolearn Array that is no held owner's view (`_pin` None: a loaded,
    # unpickled or cast Array): a previous state's view stays copied, so its owner is not kept alive.
    var lending = (lend and not precomputed and n * d > 0 and classical_is_array(training, context)
                   and training._pin is None)
    var call = member_new(plan)
    try:
        _import(plan, call, MEMBER_BLOCK_FAMILY + 6, _view(training, n, d), MEMBER_REFS_LENT if lending else 0)
        if lending:
            lent = training
        _import(plan, call, MEMBER_BLOCK_FAMILY + 2, _view(eigenvalues, 1, k))
        _import(plan, call, MEMBER_BLOCK_FAMILY + 3, _view(eigenvectors, n, k))
        _import(plan, call, MEMBER_BLOCK_FAMILY + 4, _view(diagonal, 1, n))
        _import(plan, call, MEMBER_BLOCK_FAMILY + 5,
            _view(centroids, Int(py=centroids.shape[0]), Int(py=centroids.shape[1])))
        _import(plan, call, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64),
            MEMBER_IMPORT_DONE)
    except error:
        member_free(plan, call)
        raise error
    _ = training
    _ = eigenvalues
    _ = eigenvectors
    _ = diagonal
    _ = centroids
    _ = source
    _ = values_source
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- SpectralClustering public adapter
# Lane typed-core-L4 wave 5: SpectralClustering's public fit, fit_predict, predict and _predict_embedding are
# ADAPTERS over the Spectral member (kind 0, spectral/spectral_member.mojo): UNPACK in the old door's order and
# words (bindings/cfb_spectral_door.mojo `_sc_fit` / `_sc_predict`, deleted), one member call with the GIL
# released, PACK as views. The member runs the same entries with the same requests (the fit entry's dataset,
# dense, graph, RBF and k-NN routes, the assignment entry, the predict entry's resident or plain query).
#
# THE PLAN: the member route (`_sc_route`: fit, predict, assignment, preparation and x_decomp entries) is
# resolved ONCE per estimator and kept in the held owner (`member_held_route_plan`); a refit resolves again only
# when the held route lacks an entry this fit's affinity reads. A predict whose state is not held (load,
# unpickle, clone, an assigned field) connects the predict binding's entry only (`_sc_query_plan`), as the old
# predict door did.
#
# THE VIEW HOLD: key = the class's predict binding (resolved per call as the old predict door resolved it:
# the host binding of the estimator's route, else `_mojolearn_spectral` in the estimator's mode). Views
# (compared): _pd_eigenvalues, _pd_eigenvectors, _pd_diag, _pd_centroids (state blocks), and _fit_X ('nearest_
# neighbors': the state's copy, or the admission's cast X pinned by the owner) or MEMBER_HELD_NO_ARRAY
# ('precomputed': its queries are affinities; no training rows are read). Words (compared): the affinity the
# predict reads (the CURRENT parameter, as the old door read it), n_components_, _n_clusters, _n_neighbors and
# n_features_in_ ('nearest_neighbors'; 0 else). labels_, embedding_ and the built affinity_matrix_ are views no
# query reads (not compared). On an image whose predict entry keeps the prediction state resident
# (SPECTRAL_CAP_RESIDENT) the prediction views and _fit_X are frozen at the first predict, before the member
# uploads them once per fitted state (`_sc_query_freeze`, the old door's point; lane FZ: they were frozen at fit).
comptime SC_PUBLIC_FIT = 0
comptime SC_PUBLIC_FIT_PREDICT = 1
comptime _SC_FIT_WORDS = 12
comptime _SC_LABELS = MEMBER_BLOCK_FAMILY
comptime _SC_EMBEDDING = MEMBER_BLOCK_FAMILY + 1
comptime _SC_TRAINING = MEMBER_BLOCK_FAMILY + 6
comptime _SC_AFFINITY = MEMBER_BLOCK_FAMILY + 7


def spectral_public_binding(model: PythonObject, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """The class's predict binding, as its predict door asks it (the host
    binding of the estimator's route, else `_mojolearn_spectral` in the
    estimator's `mode`): THE KEY of the held member state (fit keeps it under
    this binding, predict finds it under the same one)."""
    var binding = host_estimator_binding(model, "_mojolearn_spectral", mode, context)
    if binding is None:
        binding = _routed(model, "spectral", "_mojolearn_spectral", mode, context)
    return binding


def _sc_route_pins(prior: MemberHeldView) raises -> PythonObject:
    """The route pins of a held owner (its pins are (route pins, the lent X
    or None): a refit never carries the last fit's X along)."""
    var kept = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
    var route_pins = kept[0]  # a local, not a return-position subscript (part 6, the tail-call rule)
    return route_pins


def _sc_fit_plan(model: PythonObject, binding: PythonObject, affinity_code: Int, wide: Bool, mode: PythonObject,
    context: PythonObject, mut pins: PythonObject, mut fit_dense: Bool) raises -> MemberPlan:
    """The member plan of a fit: the held one when its route serves this
    fit (the assignment entry, and the preparation / x_decomp entries the
    affinity reads; `fit_dense` from its NEW word [11]), else resolved ONCE
    here (`_sc_route`, then the member entry)."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published and prior.plan.route.has_third and len(prior.plan.params) >= _SC_FIT_WORDS:
        var dense = prior.plan.params[11] != 0.0
        if ((not _sc_needs_preparation(affinity_code, dense, wide) or prior.plan.route.has_fourth)
                and (affinity_code != _AFF_RBF or prior.plan.route.has_fifth)):
            pins = _sc_route_pins(prior)
            fit_dense = dense
            var moved = MemberPlan()
            swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
            return moved^
    var owner = MemberOwner()
    fit_dense = _sc_route(model, affinity_code, mode, binding, wide, context, owner)
    owner.plan.family = MEMBER_FAMILY_SPECTRAL
    owner.plan.kind = _KIND_SPECTRAL
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SPECTRAL, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _sc_query_plan(model: PythonObject, binding: PythonObject, context: PythonObject,
    mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of a predict whose state is not held: the held route
    when one exists, else the predict binding's spectral entry only (the
    one connection the old predict door made), as `route.entry` and
    `route.second` (a predict reads `route.second` and its capability word)."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        pins = _sc_route_pins(prior)
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var query = SpectralConnection(binding, context)
    var mode = query.driver.metadata(SPECTRAL_MODE)
    var vendor = _vendor(binding)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(query.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_NATIVE_COUNT))
    route.second = EntryRef(query.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_NATIVE_COUNT))
    route.has_second = True
    route.flags = query.capabilities
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_SPECTRAL
    plan.kind = _KIND_SPECTRAL
    plan.route = route
    plan.member = member_resolve_family(MEMBER_FAMILY_SPECTRAL, plan.route)
    pins = Python.tuple(binding, query.provider)
    return plan^


def _sc_export(plan: MemberPlan, mut call: MemberCall, block: Int, flags: Int = 0) raises:
    call.block = block
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)


def _sc_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _sc_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, kept: PythonObject, fit: Bool, features: Int, lent: PythonObject) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write; `kept` = (route pins, the lent X or None)) and publish its blocks
    as views. `fit`: what `_sc_fit` published after its fit, in its order
    (the affinity's attributes, embedding_, n_components_, n_iter_assign_,
    labels_, the four prediction arrays); else (the hold's import) the
    prediction arrays and _fit_X re-pointed to the new state's views.
    `features`: X's columns (a fit's n_features_in_). `lent`: the fit's cast
    X kept as _fit_X (MEMBER_REFS_LENT: the state answers it as the view, no
    copy), or None. Returns the owner."""
    var nk = cluster_keys()
    var affinity = Int(plan.params[8])
    var keep = plan.params[9] != 0.0
    var clusters = Int(plan.params[1])
    var call = MemberCall(plan.route, state)
    var k = 0
    var iterations = -1
    var labels_address = 0
    var n = 0
    var embedding_address = 0
    var values_address = 0
    var vectors_address = 0
    var diagonal_address = 0
    var centroids_address = 0
    var training_address = 0
    var d = 0
    var affinity_address = 0
    try:
        _sc_export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        k = Int(scalars[0])
        iterations = Int(scalars[1])
        if fit:
            _sc_export(plan, call, _SC_LABELS)
            labels_address = call.dst.data
            n = call.dst.cols
            _sc_export(plan, call, _SC_EMBEDDING)
            embedding_address = call.dst.data
            if affinity == _AFF_RBF or affinity == _AFF_PNN:
                _sc_export(plan, call, _SC_AFFINITY)
                affinity_address = call.dst.data
        if keep:
            _sc_export(plan, call, MEMBER_BLOCK_FAMILY + 2)
            values_address = call.dst.data
            _sc_export(plan, call, MEMBER_BLOCK_FAMILY + 3)
            vectors_address = call.dst.data
            n = call.dst.rows
            _sc_export(plan, call, MEMBER_BLOCK_FAMILY + 4)
            diagonal_address = call.dst.data
            _sc_export(plan, call, MEMBER_BLOCK_FAMILY + 5)
            centroids_address = call.dst.data
            if affinity == _AFF_NN:
                # The training rows: the cast X the fit lent (no copy), else the state's one copy of the
                # caller's X (the old `cfb_borrow_copy`), or the imported rows.
                _sc_export(plan, call, _SC_TRAINING, MEMBER_REFS_LENT if lent is not None else 0)
                training_address = call.dst.data
                d = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    var rows_kept = keep and affinity == _AFF_NN
    var words: List[Float64] = [Float64(affinity), Float64(k), Float64(clusters), plan.params[4],
        Float64(d if rows_kept else 0)]
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the four prediction arrays and
    # _fit_X are keyed on their data address AND the identity of the published object (a view of the state, or
    # the lent cast X the owner pins), after they are published below; absent ones as None.
    var owner = _held_keep_or_free(model, binding, context, kept, plan, state, words^)
    # Published writable: the first predict that takes the resident prediction state freezes them
    # (`_sc_query_freeze`, the old door's point; lane FZ), so a write before it reaches that copy.
    var frozen = False
    if not fit:
        # The hold's import (lane R2-SAVE, round 2): the re-pointed prediction arrays keep the read-only flag of
        # the fields they replace (an unpickled model whose resident predict froze them holds read-only Arrays,
        # which the old predict read as they were on every route). One flag for the four, `_pd_centroids`',
        # the one `_sc_query_freeze` reads, so a resident predict never finds a half-frozen set.
        # A lent `_fit_X` keeps its own flag: a writable one beside read-only arrays takes writable views, so the
        # resident freeze (which reads `_pd_centroids` alone) still freezes it with the four.
        var prior = py_get(fields, nk[].k__pd_centroids, PythonObject(None))
        frozen = (classical_is_array(prior, context) and Bool(py=prior._readonly)
                  and (not rows_kept or lent is None or Bool(py=lent._readonly)))
    var fit_x = PythonObject(None)
    if rows_kept:
        if lent is not None:
            fit_x = lent
        else:
            fit_x = member_family_view(owner, training_address, n, d, "<f4", frozen, context)
    if fit:
        if affinity == _AFF_RBF:
            py_setitem(fields, nk[].k_affinity_matrix_, member_family_view(owner, affinity_address, n, n, "<f4",
                False, context))
            py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
        elif affinity == _AFF_PNN:
            py_setitem(fields, nk[].k_affinity_matrix_, member_family_view(owner, affinity_address, n, n, "<f4",
                False, context))
        elif affinity == _AFF_NN:
            if rows_kept:
                py_setitem(fields, nk[].k__fit_X, fit_x)
            py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
        py_setitem(fields, nk[].k_embedding_, member_family_view(owner, embedding_address, n, k, "<f4", False,
            context))
        py_setitem(fields, nk[].k_n_components_, PythonObject(k))
        _ = py_call(fields.pop, PythonObject("n_iter_assign_"), PythonObject(None))
        if Int(plan.params[7]) == 0:
            py_setitem(fields, nk[].k_n_iter_assign_, PythonObject(iterations))
        py_setitem(fields, nk[].k_labels_, member_family_view(owner, labels_address, n, 0, "<i4", False, context))
    elif rows_kept:
        py_setitem(fields, nk[].k__fit_X, fit_x)
    var values_view = PythonObject(None)
    var vectors_view = PythonObject(None)
    var diagonal_view = PythonObject(None)
    var centroids_view = PythonObject(None)
    if keep:
        values_view = member_family_view(owner, values_address, k, 0, "<f4", frozen, context)
        py_setitem(fields, nk[].k__pd_eigenvalues, values_view)
        vectors_view = member_family_view(owner, vectors_address, n, k, "<f4", frozen, context)
        py_setitem(fields, nk[].k__pd_eigenvectors, vectors_view)
        diagonal_view = member_family_view(owner, diagonal_address, n, 0, "<f4", frozen, context)
        py_setitem(fields, nk[].k__pd_diag, diagonal_view)
        centroids_view = member_family_view(owner, centroids_address, clusters, k, "<f4", frozen, context)
        py_setitem(fields, nk[].k__pd_centroids, centroids_view)
    var keys = List[Int](capacity=10)
    member_held_key(keys, values_view, values_address)
    member_held_key(keys, vectors_view, vectors_address)
    member_held_key(keys, diagonal_view, diagonal_address)
    member_held_key(keys, centroids_view, centroids_address)
    member_held_key(keys, fit_x, training_address if rows_kept else MEMBER_HELD_NO_ARRAY)
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def spectral_public_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises:
    """`SpectralClustering.fit(X)` (fit_predict returns the labels_ view it
    publishes): `_sc_fit`'s UNPACK in its order and words (the class's
    checks and derived fields, the prediction_data type, the dropped cached
    attributes, the affinity's admission of X), a NEW member state fitted
    with the GIL released (the member's route checks and refusals in
    `_sc_fit`'s order), PACK as views. X reaches the member as `_sc_fit`
    handed it to its entries: the dataset route's float32 rows; 'rbf' the
    densified float32 X; 'precomputed' the float32 square matrix (dense fit
    entry), an exact sparse container's stored triples (MEMBER_X_COO), or the
    float64 words of `_coo_triples`; 'precomputed_nearest_neighbors' the
    float32 distances or a sparse graph's stored triples."""
    var b = _builtins()
    var fields = py_fields(model)
    var config = _sc_validate(fields, context)
    var prediction_data = family_field(fields, "prediction_data")
    if py_type(prediction_data) is not b.bool:
        raise Error("TypeError: mojolearn SpectralClustering: prediction_data must be a bool, "
                    + "got " + String(py_type(prediction_data).__name__))
    var predicting = config.fit.keep_state
    var dropped: List[String] = ["_pd_eigenvalues", "_pd_eigenvectors", "_pd_diag", "_pd_centroids", "_fit_X"]
    for i in range(5):  # small-loop(prediction data: the five cached attribute names): 5
        _ = py_call(fields.pop, PythonObject(dropped[i]), PythonObject(None))
    _ = py_call(fields.pop, PythonObject("affinity_matrix_"), PythonObject(None))
    var affinity_code = _affinity_code(config.affinity)
    var nk = cluster_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    var binding = spectral_public_binding(model, mode, context)
    var pins = PythonObject(None)
    var fit_dense = False
    var plan = _sc_fit_plan(model, binding, affinity_code, False, mode, context, pins, fit_dense)
    # The admitted X (or the admitted triples' arrays), alive through the fit: every address the FIT reads is taken
    # from these function-scope owners, which are named after it (the branch locals end with their branch).
    var held_x = PythonObject(None)
    var coo_rows = PythonObject(None)
    var coo_cols = PythonObject(None)
    var coo_vals = PythonObject(None)
    var coo_words = List[Int]()
    var x_address = 0
    var rows = 0
    var cols = 0
    var wide = False
    var lent = PythonObject(None)
    if affinity_code == _AFF_RBF:
        var x = _x_decomp_input(source, context)
        rows = Int(py=x.shape[0])
        cols = Int(py=x.shape[1])
        held_x = x^
        x_address = Int(py=classical_address(held_x))
    elif affinity_code == _AFF_PNN:
        var admitted = _knn_admit(fields, source, True, context, True, config.fit.neighbors, False)
        rows = admitted.n
        cols = admitted.n
        if admitted.sparse():
            # `_KnnAdmitted.row_address()` & co.: the triples' data addresses, 0 when there is no stored entry
            coo_rows = admitted.rows
            coo_cols = admitted.cols
            coo_vals = admitted.vals
            if admitted.nnz:
                coo_words = [Int(py=classical_address(coo_rows)), Int(py=classical_address(coo_cols)),
                             Int(py=classical_address(coo_vals)), admitted.nnz]
            else:
                coo_words = [0, 0, 0, 0]
            x_address = Int(coo_words.unsafe_ptr())
        else:
            held_x = admitted.dense.value()
            x_address = Int(py=classical_address(held_x))
    elif affinity_code == _AFF_PRECOMPUTED:
        py_setitem(fields, nk[].k_affinity_matrix_, source)
        if fit_dense and not _is_sparse(source):
            var shape = _shape_of(source)
            if not _square(shape):
                raise Error("mojolearn SpectralClustering: with affinity='precomputed', X "
                            + "must be a square affinity matrix or a SciPy sparse matrix, "
                            + "got shape " + family_repr(shape))
            var dense = admit_family(source, 2, "X", context).array
            rows = Int(py=dense.shape[0])
            cols = Int(py=dense.shape[1])
            held_x = dense^
            x_address = Int(py=classical_address(held_x))
        else:
            # `_coo_triples`: an exact SciPy COO / CSR / CSC container's stored triples, else the (densified)
            # square matrix widened to float64 for the preparation entry's float64 count and fill.
            var triples = _sparse_triples(source, context)
            if triples is not None:
                var given = _coo_of_triples(triples[0], triples[1], triples[2], triples[3], "SpectralClustering",
                    context)
                rows = given.n
                cols = given.n
                # `_coo_of_triples` returns the Python-array form (no native storage): `_Coo.row_address()` & co.
                # are the arrays' data addresses
                coo_rows = given.rows
                coo_cols = given.cols
                coo_vals = given.vals
                coo_words = [Int(py=classical_address(coo_rows)), Int(py=classical_address(coo_cols)),
                             Int(py=classical_address(coo_vals)), given.count()]
                x_address = Int(coo_words.unsafe_ptr())
            else:
                var dense_source = _densified(source, context)
                var shape = _shape_of(dense_source)
                if not _square(shape):
                    raise Error("mojolearn SpectralClustering: with affinity='precomputed', X "
                                + "must be a square affinity matrix or a SciPy sparse matrix, "
                                + "got shape " + family_repr(shape))
                var pin = ArrayPin()
                _ = admit_family_input(dense_source, 2, "X", context, pin)
                var dense = admit_family_f64(pin.keep, "X", context)
                rows = _int(shape[0])
                cols = rows
                held_x = dense^
                x_address = Int(py=classical_address(held_x))
                wide = True
                if not plan.route.has_fourth:
                    # A dense-capable fit entry reads this X's float64 COO words on the preparation entry
                    # (`_coo_triples` on any fit entry): the held route gains it, resolved once.
                    plan = _sc_fit_plan(model, binding, affinity_code, True, mode, context, pins, fit_dense)
    else:
        var x = admit_family(source, 2, "X", context, finite=True,
                             refusal="mojolearn SpectralClustering: X contains NaN or "
                             + "infinity (the implemented path refuses it by name before any "
                             + "recorded stage)").array
        py_setitem(fields, nk[].k_input_copied_, PythonObject(not (x is source)))
        rows = Int(py=x.shape[0])
        cols = Int(py=x.shape[1])
        held_x = x
        x_address = Int(py=classical_address(held_x))
        # `cfb_borrow_copy`'s rule: the cast Array the admission made is kept as _fit_X (lent to the state,
        # pinned by its owner); the caller's own buffer is copied once by the state.
        if predicting and classical_is_array(x, context) and not (x is source):
            lent = x
    var options = config.fit
    # Word [12] = 1: a 'precomputed' state keeps no training rows (affinity_matrix_ is the caller's X).
    var words: List[Float64] = [Float64(_KIND_SPECTRAL), Float64(options.clusters), Float64(options.components),
        Float64(options.initializations), Float64(options.neighbors), options.tolerance,
        bitcast[DType.float64](Int64(options.seed)), Float64(config.assignment), Float64(affinity_code),
        1.0 if options.keep_state else 0.0, config.gamma, 1.0 if fit_dense else 0.0, 1.0]
    plan.params = words^
    # The keep's pins, built before NEW (obligation 4 of bindings/member_held_view_door.mojo THE SAFETY RULES; wave 7
    # round 3, lane R3-SPEC): a raise here leaves no state behind.
    var kept = Python.tuple(pins, lent)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(x_address, rows, cols, MEMBER_F64 if wide else MEMBER_F32)
        if len(coo_words) > 0:
            call.flags = MEMBER_X_COO
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = held_x
        _ = coo_rows
        _ = coo_cols
        _ = coo_vals
        _ = lent
        _ = kept
        member_free(plan, call)
        raise error^
    # The admitted X, the k-NN admission's arrays and the COO triples stay alive through the fit above.
    _ = len(coo_words)
    _ = held_x
    _ = coo_rows
    _ = coo_cols
    _ = coo_vals
    _ = _sc_pack_views(model, fields, context, plan, call.state, binding, kept, True, cols, lent)


def _sc_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, keys: List[Int],
    words: List[Float64], context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the prediction arrays
    (and _fit_X) are its views and `words` (affinity, n_components_,
    _n_clusters, _n_neighbors, n_features_in_) the ones it was kept with;
    else (load, unpickle, clone, an assigned field, a changed parameter) the
    fields imported ONCE (`spectral_member_state`: its refusals) for the
    affinity the predict reads, kept, and re-pointed to the new views."""
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var pins = PythonObject(None)
    var plan = _sc_query_plan(model, binding, context, pins)
    var fit_dense = (plan.params[11] != 0.0) if len(plan.params) >= _SC_FIT_WORDS else False
    # A predict reads n_clusters, n_components, n_neighbors, the affinity and prediction_data; the fit-only
    # words are NEW's admissible defaults; word [12]: no 'precomputed' training rows.
    var params: List[Float64] = [Float64(_KIND_SPECTRAL), words[2], words[1], 1.0, words[3], 1.0, 0.0, -1.0,
        words[0], 1.0, 0.0, 1.0 if fit_dense else 0.0, 1.0]
    plan.params = params^
    # The training rows are LENT to the state (lane SAVE-F, w7b F4: no copy of `_fit_X`, which the old predict
    # read by address on every call), as the fit lends its cast X: `_sc_pack_views` keeps `_fit_X` as that
    # Array, keyed on it, and its owner pins it ((route pins, lent), the fit's `kept`).
    var lent = PythonObject(None)
    var state = _spectral_state(model, fields, context, plan, True, True, lent)
    # The keep's pins (`lent` is the import's): built inside a try that frees the NEW state (obligation 4 of
    # bindings/member_held_view_door.mojo THE SAFETY RULES; wave 7 round 3, lane R3-SPEC).
    var kept = PythonObject(None)
    try:
        kept = Python.tuple(pins, lent)
    except error:
        var call = MemberCall(plan.route, state)
        member_free(plan, call)
        raise error^
    held.keeper = _sc_pack_views(model, fields, context, plan, state, binding, kept, False, 0, lent)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _sc_query_freeze(fields: PythonObject, route_flags: Int, rows: Bool, context: PythonObject) raises:
    """THE FIRST RESIDENT PREDICT (lane FZ, wave 6): on an image whose predict entry keeps the prediction state
    resident (SPECTRAL_CAP_RESIDENT: the member uploads it at its first predict), the four prediction arrays
    and, for 'nearest_neighbors' (`rows`), _fit_X are made read-only before that predict, so no in-place write
    can leave the copy stale. The old door's point and rule (f2ed0dbf1e bindings/cfb_spectral_door.mojo
    `_sc_resident` :983-1012: every one an exact mojolearn Array, else none frozen and the per-call route;
    `fitted_freeze` of each), never at fit. After the hold they are the state's views (or the fit's cast X it
    pins). A later predict: one flag read."""
    if (route_flags & SPECTRAL_CAP_RESIDENT) == 0:
        return
    var nk = cluster_keys()
    var centroids = py_item(fields, nk[].k__pd_centroids)
    if not fitted_is_freezable(centroids, context) or Bool(py=centroids._readonly):
        return  # not an Array (no resident copy is safe: the old per-call route), or frozen at an earlier predict
    var values = py_item(fields, nk[].k__pd_eigenvalues)
    var vectors = py_item(fields, nk[].k__pd_eigenvectors)
    var diagonal = py_item(fields, nk[].k__pd_diag)
    var training = py_item(fields, nk[].k__fit_X) if rows else PythonObject(None)
    if (not fitted_is_freezable(values, context) or not fitted_is_freezable(vectors, context)
            or not fitted_is_freezable(diagonal, context) or not fitted_is_freezable(centroids, context)
            or (rows and not fitted_is_freezable(training, context))):
        return
    _ = fitted_freeze(values, context)
    _ = fitted_freeze(vectors, context)
    _ = fitted_freeze(diagonal, context)
    _ = fitted_freeze(centroids, context)
    if rows:
        _ = fitted_freeze(training, context)


def spectral_public_predict(model: PythonObject, binding: PythonObject, source: PythonObject, embedding: Bool,
    context: PythonObject) raises -> PythonObject:
    """`SpectralClustering.predict(X)` (int32 labels) and `_predict_embedding(X)`
    (`embedding`: the tuple (labels, the n_new x n_components float32
    extended embedding)): `_sc_predict`'s reads and refusals in its order
    (fitted, prediction data, the affinity's out-of-sample rule,
    n_components_, the training rows' count; the precomputed affinity's
    shape and finite admission, or the queries' admission against
    n_features_in_; _n_clusters, _n_neighbors), then the hold and one member
    predict with the GIL released (the precomputed rows and negative-entry
    refusals are the member's, in that door's order and words). `binding`:
    the predict binding the lifecycle resolved (the archive's CPU owner, the
    host binding, else `_mojolearn_spectral` in the estimator's mode)."""
    var b = _builtins()
    if not family_raw_has(model, "labels_"):
        raise Error("mojolearn SpectralClustering.predict: this instance is not "
                    + "fitted yet; call fit first")
    var eigenvalues = family_raw_get_or(model, "_pd_eigenvalues", PythonObject(None))
    if eigenvalues is None:
        raise Error("mojolearn SpectralClustering.predict: prediction data was not "
                    + "stored. Fit with SpectralClustering(prediction_data=True), which "
                    + "keeps the eigenpairs, degrees and centroids the Nystrom extension "
                    + "needs (DEVIATION 2860)")
    var affinity = family_raw_get(model, "affinity")
    var nk = cluster_keys()
    var affinities = py_item(context, nk[].k_family_cfb_predict_affinities)
    if not py_contains(affinities, affinity):
        raise Error("mojolearn SpectralClustering.predict: affinity=" + _scalar_repr(affinity, context) + " "
                    + "has no out-of-sample rule; it must be one of "
                    + family_repr(py_call(b.list, affinities)))
    var k = _int(family_raw_get(model, "n_components_"))
    var diag = family_raw_get(model, "_pd_diag")
    var n_train = Int(py=diag.shape[0])
    var q = PythonObject(None)
    var training_view = MEMBER_HELD_NO_ARRAY
    var training_source = PythonObject(None)
    var n_features = 0
    var code = _AFF_NN
    if String(py=affinity) == "precomputed":
        # An exact SciPy container is densified natively; the caller's `toarray()` is never called.
        var a = _densified(source, context)
        var shape = _shape_of(a)
        if len(shape) != 2 or not Bool(py=family_call(b.bool, family_call(native_loaded_module("operator").eq,
                                                                           shape[1], PythonObject(n_train)))):
            raise Error("mojolearn SpectralClustering.predict: with affinity="
                        + "'precomputed', X must be the affinity between the new rows "
                        + "and the " + String(n_train) + " training rows, shape (n_new, " + String(n_train) + "); "
                        + "got shape " + family_repr(shape))
        q = admit_family(a, 2, "X", context, finite=True,
                         refusal="mojolearn SpectralClustering.predict: the affinity has a "
                         + "non-finite entry; refused by name").array
        code = _AFF_PRECOMPUTED
    else:
        var fitted = Int(py=family_raw_get(model, "n_features_in_"))
        q = _reference_queries(source, fitted, "SpectralClustering.predict", context)
        training_source = family_raw_get(model, "_fit_X")
        training_view = Int(py=classical_address(training_source))
        n_features = fitted
    var nq = Int(py=q.shape[0])
    var labels = family_array(Python.tuple(nq), "<i4", context)
    var extended = PythonObject(None)
    if embedding:
        extended = family_array(Python.tuple(nq, k), "<f4", context)
    var n_clusters = _int(family_raw_get(model, "_n_clusters"))
    var n_neighbors = _int(family_raw_get(model, "_n_neighbors"))
    var vectors_source = family_raw_get(model, "_pd_eigenvectors")
    var centroids_source = family_raw_get(model, "_pd_centroids")
    var keys = List[Int](capacity=10)
    member_held_key(keys, eigenvalues, _sc_field_address(eigenvalues))
    member_held_key(keys, vectors_source, _sc_field_address(vectors_source))
    member_held_key(keys, diag, _sc_field_address(diag))
    member_held_key(keys, centroids_source, _sc_field_address(centroids_source))
    member_held_key(keys, training_source, training_view)
    var words: List[Float64] = [Float64(code), Float64(k), Float64(n_clusters), Float64(n_neighbors),
        Float64(n_features)]
    var fields = py_fields(model)
    var held = _sc_hold(model, fields, binding, keys, words, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, Int(py=q.shape[1]))
    call.dst = MemberMatrix(Int(py=classical_address(labels)), nq, 1, MEMBER_I32)
    if embedding and nq > 0:
        # The member writes the extended embedding into the public array (no scratch, no copy).
        call.block = _SC_EMBEDDING
        call.y = MemberMatrix(Int(py=classical_address(extended)), nq, k)
    _sc_query_freeze(fields, held.plan.route.flags, code == _AFF_NN, context)
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = labels
        _ = extended
        _ = held.keeper
        raise released_error^
    # In-flight queries pin the held owner (its state and resident prediction state) and the admitted X.
    _ = held.keeper
    _ = q
    if embedding:
        return Python.tuple(labels, extended)
    return labels


# ---------------------------------------------------------------- SpectralEmbedding public adapters
# Lane typed-core-L4 wave 5b: SpectralEmbedding's public fit / fit_transform and the function form
# `spectral_embedding` are ADAPTERS over the Spectral member, kind 1 (spectral/spectral_member.mojo `_fit_se`,
# `_fit_se_rows`): ONE path for both, as the old door's `_se_execute` (bindings/cfb_spectral_door.mojo, deleted)
# was. UNPACK in `_se_execute`'s order and words (the option checks, the affinity's admission of X: the dataset
# route's finite float32 rows; 'rbf' the densified float32 X; 'precomputed' the float32 square matrix (dense fit
# entry), an exact sparse container's stored triples (MEMBER_X_COO) or the float64 words of `_coo_triples`;
# 'precomputed_nearest_neighbors' the `_knn_admit` distances or a sparse graph's stored triples; the dataset
# route's metrics-store slot inside a `resident()` scope), one member FIT with the GIL released (the same fit
# entry's EMBED operation, the same dense / graph / dataset / fused RBF and k-NN requests, the preparation and
# x_decomp entries, the refusals in `_se_execute`'s order), then PACK.
# The class: the route is resolved once per estimator and held (`member_held_route_plan`, key = the fit binding
# `_routes` names); embedding_ and the 'rbf' / 'precomputed_nearest_neighbors' affinity_matrix_ are VIEWS of the
# held state (the old door's fresh Arrays: one allocation each, the same count). No query reads the state (the
# class has no transform), so the hold only pins it. The function: the route of the call's modules, a state that
# writes the embedding straight into the returned fresh Array (fit_output MEMBER_OP_TRANSFORM) and builds no
# affinity block (_SE_NO_AFFINITY: the fused route downloads none, as the old function passed no output
# address), freed before returning.
comptime _SE_FIT_WORDS = 15
comptime _SE_KEEP_KNN = 1
comptime _SE_NO_AFFINITY = 2
comptime _SE_EMBEDDING = MEMBER_BLOCK_FAMILY + 1
comptime _SE_AFFINITY = MEMBER_BLOCK_FAMILY + 7


def _se_fit_plan(model: PythonObject, routes: SpectralRoutePins, affinity_code: Int, context: PythonObject,
    mut pins: PythonObject, mut fit_dense: Bool) raises -> MemberPlan:
    """The member plan of a SpectralEmbedding fit: the held one when its route serves this fit's affinity (the
    preparation entry for a k-NN affinity or a graph affinity on a fit entry without the dense capability, the
    x_decomp entry for 'rbf'; `fit_dense` from its NEW word [11]), else resolved ONCE here (`_se_route` over the
    modules `_routes` named, then the member entry)."""
    var prior = member_held_route_plan(model, routes.metrics, context)
    if prior.published and prior.plan.kind == _KIND_EMBEDDING and len(prior.plan.params) >= _SE_FIT_WORDS:
        var dense = prior.plan.params[11] != 0.0
        var preparation = affinity_code == _AFF_PNN or (affinity_code != _AFF_NN and not dense)
        if ((not preparation or prior.plan.route.has_fourth)
                and (affinity_code != _AFF_RBF or prior.plan.route.has_fifth)):
            pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
            fit_dense = dense
            var moved = MemberPlan()
            swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
            return moved^
    var owner = MemberOwner()
    fit_dense = _se_route(model, routes.metrics, routes.base, routes.decomp, affinity_code, context, owner)
    owner.plan.family = MEMBER_FAMILY_SPECTRAL
    owner.plan.kind = _KIND_EMBEDDING
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SPECTRAL, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _se_input(config: SpectralEmbeddingConfig, affinity_code: Int, fit_dense: Bool, source: PythonObject,
    fields: PythonObject, context: PythonObject, mut held: PythonObject, mut coo_words: List[Int],
    mut x_address: Int, mut rows: Int, mut cols: Int, mut wide: Bool) raises:
    """UNPACK of X, `_se_execute`'s admission per affinity in its words (shared by the class and the function
    form; `fields` None for the function): `held` keeps the admitted arrays alive through the fit; `coo_words`
    the four COO words (rows, columns, values, count) of a sparse input; `wide` a dense 'precomputed' X in
    float64 words. The dataset route publishes input_copied_ here, where the old door did (the class)."""
    if affinity_code == _AFF_RBF:
        var x = _x_decomp_input(source, context)
        rows = Int(py=x.shape[0])
        cols = Int(py=x.shape[1])
        x_address = Int(py=classical_address(x))
        held = x
    elif affinity_code == _AFF_PNN:
        var admitted = _knn_admit(fields, source, False, context, True, config.neighbors, config.automatic_neighbors)
        rows = admitted.n
        cols = admitted.n
        if admitted.sparse():
            coo_words = [admitted.row_address(), admitted.column_address(), admitted.value_address(), admitted.nnz]
            x_address = Int(coo_words.unsafe_ptr())
        else:
            x_address = admitted.dense_address()
        held = Python.tuple(admitted.rows, admitted.cols, admitted.vals,
            admitted.dense.value() if admitted.dense else PythonObject(None))
    elif affinity_code == _AFF_PRECOMPUTED:
        if fit_dense and not _is_sparse(source):
            var shape = _shape_of(source)
            if not _square(shape):
                raise Error("mojolearn SpectralEmbedding: with affinity='precomputed', X "
                            + "must be a square affinity matrix or a SciPy sparse matrix, "
                            + "got shape " + family_repr(shape))
            var dense = admit_family(source, 2, "X", context).array
            rows = Int(py=dense.shape[0])
            cols = Int(py=dense.shape[1])
            x_address = Int(py=classical_address(dense))
            held = dense
        else:
            # `_coo_triples`: an exact SciPy COO / CSR / CSC container's stored triples, else the (densified)
            # square matrix widened to float64 for the preparation entry's float64 count and fill.
            var triples = _sparse_triples(source, context)
            if triples is not None:
                var given = _coo_of_triples(triples[0], triples[1], triples[2], triples[3], "SpectralEmbedding",
                    context)
                rows = given.n
                cols = given.n
                coo_words = [given.row_address(), given.column_address(), given.value_address(), given.count()]
                x_address = Int(coo_words.unsafe_ptr())
                held = Python.tuple(given.rows, given.cols, given.vals)
            else:
                var dense_source = _densified(source, context)
                var shape = _shape_of(dense_source)
                if not _square(shape):
                    raise Error("mojolearn SpectralEmbedding: with affinity='precomputed', X "
                                + "must be a square affinity matrix or a SciPy sparse matrix, "
                                + "got shape " + family_repr(shape))
                var pin = ArrayPin()
                _ = admit_family_input(dense_source, 2, "X", context, pin)
                var dense = admit_family_f64(pin.keep, "X", context)
                rows = _int(shape[0])
                cols = rows
                x_address = Int(py=classical_address(dense))
                held = dense
                wide = True
    else:
        # Lane a8d: the admission's finite test (see `_x_decomp_input`).
        var x = admit_family(source, 2, "X", context, finite=True,
                             refusal="mojolearn SpectralEmbedding: X contains NaN or infinity").array
        if fields is not None:
            var nk = cluster_keys()
            py_setitem(fields, nk[].k_input_copied_, PythonObject(not (x is source)))
        rows = Int(py=x.shape[0])
        cols = Int(py=x.shape[1])
        x_address = Int(py=classical_address(x))
        held = x


def _se_store_slot(plan: MemberPlan, config: SpectralEmbeddingConfig, n_lanczos: Int, source: PythonObject,
    x: PythonObject, rows: Int, cols: Int, context: PythonObject) raises -> Int:
    """The dataset route's metrics-store slot of the admitted X inside the calling thread's `resident()` scope
    (the old door's `_se_scope_slot`, lane gd-resident-2: kept once per scope, a hit after), or -1: outside a
    scope (one atomic load), a fit entry without SPECTRAL_CAP_DEV_STORE (a host image), no published store, or
    an X the admission converted. The store is the fit route's (mode, vendor), the words the old door read
    (the fit entry's SPECTRAL_MODE, the binding's vendor). Only where the fit will run: a shape the member
    refuses (`_se_check_shape`, n_neighbors above n) puts nothing, as the old door refused before its put."""
    var scope = FunctionScope(context)
    if not scope.active() or (plan.route.flags & SPECTRAL_CAP_DEV_STORE) == 0:
        return -1
    if not spectral_eigenpairs_fit(n_lanczos, rows) or config.neighbors_for(rows) > rows:
        return -1
    var store = metrics_store_find(plan.route.mode, plan.route.vendor)
    if not store:
        return -1
    return scope.put(store.value(), String(METRICS_STORE_PREFIX), source, x, Int(py=classical_address(x)),
        rows * cols)


def se_public_fit(model: PythonObject, routes: SpectralRoutePins, source: PythonObject,
    context: PythonObject) raises:
    """`SpectralEmbedding.fit(X)` (fit_transform returns the embedding_ view it publishes): `_se_fit`'s UNPACK
    in its order and words (the class's checks and derived fields, its two flags, the affinity's admission),
    a NEW member state fitted with the GIL released, PACK as views in `_se_execute`'s publication order.
    `routes`: the modules `_routes` named for this fit (resolved per fit, as before)."""
    var b = _builtins()
    var fields = py_fields(model)
    var config = _se_validate(fields, context)
    var drop_first = Bool(py=family_call(b.bool, family_raw_get(model, "_drop_first")))
    var norm_laplacian = Bool(py=family_call(b.bool, family_raw_get(model, "_norm_laplacian")))
    var n_lanczos = config.components + 1 if drop_first else config.components
    var affinity_code = _affinity_code(config.affinity)
    var pins = PythonObject(None)
    var fit_dense = False
    var plan = _se_fit_plan(model, routes, affinity_code, context, pins, fit_dense)
    var held = PythonObject(None)
    var coo_words = List[Int]()
    var x_address = 0
    var rows = 0
    var cols = 0
    var wide = False
    _se_input(config, affinity_code, fit_dense, source, fields, context, held, coo_words, x_address, rows, cols,
        wide)
    var store_slot = -1
    if affinity_code == _AFF_NN:
        store_slot = _se_store_slot(plan, config, n_lanczos, source, held, rows, cols, context)
    var words = _se_words(config, affinity_code, fit_dense, drop_first, norm_laplacian)
    words.append(Float64(store_slot))
    words.append(Float64(_SE_KEEP_KNN))
    plan.params = words^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(x_address, rows, cols, MEMBER_F64 if wide else MEMBER_F32)
        if len(coo_words) > 0:
            call.flags = MEMBER_X_COO
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = pins
        _ = held
        member_free(plan, call)
        raise error^
    # The admitted X, the k-NN admission's arrays and the COO triples stay alive through the fit above.
    _ = held
    _ = len(coo_words)
    _se_pack_views(model, fields, context, plan, call.state, routes.metrics, pins, affinity_code)


def _se_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    binding: PythonObject, pins: PythonObject, affinity_code: Int) raises:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and publish what
    `_se_execute` published, in its order: 'rbf' gamma_, affinity_matrix_, n_features_in_; the k-NN
    affinity_matrix_; n_neighbors_; the dataset route's n_features_in_; embedding_ (input_copied_ was published
    at the admission)."""
    var nk = cluster_keys()
    var call = MemberCall(plan.route, state)
    var k = 0
    var neighbors = -1
    var features = -1
    var gamma = Float64(-1.0)
    var n = 0
    var embedding_address = 0
    var affinity_address = 0
    try:
        _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        k = Int(scalars[0])
        neighbors = Int(scalars[1])
        features = Int(scalars[2])
        gamma = scalars[3]
        _export(plan, call, _SE_EMBEDDING)
        embedding_address = call.dst.data
        n = call.dst.rows
        if affinity_code == _AFF_RBF or affinity_code == _AFF_PNN:
            _export(plan, call, _SE_AFFINITY)
            affinity_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4): no query reads this state (the class has no transform); the owner
    # pins it and serves the held plan, keyed on embedding_'s address and identity (identified after publication).
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, List[Float64]())
    if affinity_code == _AFF_RBF:
        py_setitem(fields, nk[].k_gamma_, PythonObject(gamma))
        py_setitem(fields, nk[].k_affinity_matrix_, member_family_view(owner, affinity_address, n, n, "<f4", False,
            context))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    elif affinity_code == _AFF_PNN:
        py_setitem(fields, nk[].k_affinity_matrix_, member_family_view(owner, affinity_address, n, n, "<f4", False,
            context))
    if neighbors >= 0:
        py_setitem(fields, nk[].k_n_neighbors_, PythonObject(neighbors))
    if affinity_code == _AFF_NN:
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    var embedding = member_family_view(owner, embedding_address, n, k, "<f4", False, context)
    py_setitem(fields, nk[].k_embedding_, embedding)
    var keys = List[Int](capacity=2)
    member_held_key(keys, embedding, embedding_address)
    member_held_view_identify(owner, keys, List[Int]())


def se_public_function(config: SpectralEmbeddingConfig, drop_first: Bool, norm_laplacian: Bool,
    routes: SpectralRoutePins, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`spectral_embedding(adjacency, ...)`: the old door's `_se_execute` with no estimator, through the same
    member: the route of the call's modules (connected per call, as before), the input's admission
    (`classical_admit_value`, then the affinity's), a state whose FIT writes the embedding straight into the
    returned fresh float32 Array (fit_output MEMBER_OP_TRANSFORM) and builds no affinity block, freed before
    returning."""
    var n_lanczos = config.components + 1 if drop_first else config.components
    var affinity_code = _affinity_code(config.affinity)
    var owner = MemberOwner()
    var fit_dense = _se_route(PythonObject(None), routes.metrics, routes.base, routes.decomp, affinity_code,
        context, owner)
    # The standalone function does not pass through spectral_input: its input's admission, before any shape read.
    classical_admit_value(source, context)
    var held = PythonObject(None)
    var coo_words = List[Int]()
    var x_address = 0
    var rows = 0
    var cols = 0
    var wide = False
    _se_input(config, affinity_code, fit_dense, source, PythonObject(None), context, held, coo_words, x_address,
        rows, cols, wide)
    owner.plan.family = MEMBER_FAMILY_SPECTRAL
    owner.plan.kind = _KIND_EMBEDDING
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SPECTRAL, owner.plan.route)
    var store_slot = -1
    if affinity_code == _AFF_NN:
        store_slot = _se_store_slot(owner.plan, config, n_lanczos, source, held, rows, cols, context)
    var words = _se_words(config, affinity_code, fit_dense, drop_first, norm_laplacian)
    words.append(Float64(store_slot))
    words.append(Float64(_SE_NO_AFFINITY))
    owner.plan.params = words^
    var k = config.components
    var embedding = family_array(Python.tuple(rows, k), "<f4", context)
    var call = member_new(owner.plan)
    try:
        call.x = MemberMatrix(x_address, rows, cols, MEMBER_F64 if wide else MEMBER_F32)
        if len(coo_words) > 0:
            call.flags = MEMBER_X_COO
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(Int(py=classical_address(embedding)), rows, k)
        try:
            with GILReleased(Python()):
                _ = member_call(owner.plan.member, MEMBER_OP_FIT, call)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = owner
            _ = held
            _ = embedding
            raise released_error^
    finally:
        member_free(owner.plan, call)
    _ = held
    _ = len(coo_words)
    _ = owner.pins  # the route's images stay loaded through the fit above
    return embedding


# ---------------------------------------------------------------- DiffusionMap (kind 2, lane L4d wave 6)


def diffmap_member_plan(model: PythonObject, binding: PythonObject, connection: SpectralConnection,
    context: PythonObject) raises -> MemberPlan:
    """The Spectral member plan of a DiffusionMap fit (spectral/spectral_member.mojo kind 2): the fit binding's
    spectral entry (the connection the class's fit makes, `route.entry`, its capability word `route.flags`) on
    the member entry and the image's (mode, vendor) resolved ONCE per estimator and binding (THE ROUTE RECORD,
    bindings/member_held_view_door.mojo `member_route_plan` / `member_route_keep`; dropped by set_params). A hit
    is one record read; the entry is this call's connection's."""
    var held = member_route_plan(model, binding, context)
    if held.published and held.plan.family == MEMBER_FAMILY_SPECTRAL and held.plan.kind == SPECTRAL_KIND_DIFFMAP:
        var kept = MemberPlan()
        swap(kept, held.plan)  # moved out of the view: no second copy (SHR-B)
        kept.route.entry = EntryRef(connection.driver.entry,
            entry_ref_word(kept.route.mode, kept.route.vendor, SPECTRAL_NATIVE_COUNT))
        kept.route.flags = connection.capabilities
        return kept^
    var mode = connection.driver.metadata(SPECTRAL_MODE)
    var vendor = _vendor(binding)
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(connection.driver.entry, entry_ref_word(mode, vendor, SPECTRAL_NATIVE_COUNT))
    route.flags = connection.capabilities
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_SPECTRAL
    plan.kind = SPECTRAL_KIND_DIFFMAP
    plan.route = route^
    plan.member = member_resolve_family(MEMBER_FAMILY_SPECTRAL, plan.route)
    member_route_keep(model, binding, context, binding, plan)
    return plan^
