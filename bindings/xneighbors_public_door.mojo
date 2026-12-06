# SPDX-License-Identifier: Apache-2.0
"""The public LocalOutlierFactor methods (the section of that name below:
fit, fit_predict, score_samples, decision_function, predict over kind
XNEIGHBORS_KIND_LOF) and the public AdditiveChi2Sampler and SkewedChi2Sampler methods
(python/mojolearn/_neighbors_chi2_samplers.py `fit`, `transform`,
`fit_transform`) as adapters over the XNEIGHBORS member, kinds
XNEIGHBORS_KIND_ACHI2 (core/xneighbors_member.mojo `_ac_fit`, `_ac_transform`)
and XNEIGHBORS_KIND_SCHI2 (`_sc_fit`, `_sc_transform`): UNPACK -> member_call
-> PACK. The member is the only implementation (wave 4b, lane typed-core-L4);
the old door's `_achi2_fit` / `_achi2_transform` / `_schi2_fit` /
`_schi2_transform` (bindings/neighbors_semi_native_door.mojo) are deleted.
NearestCentroid, KNNImputer, OneClassSVM, PolynomialCountSketch and
LabelPropagation / LabelSpreading follow in their own sections, the same way.

SkewedChi2Sampler (THE VIEW HOLD of the recipe): `_random_weights` (what the
public `random_weights_` property reads) -> SC_BLOCK_WEIGHTS and
`random_offset_` -> SC_BLOCK_OFFSET are views of the state's blocks (both
compared: every transform read them by address); skewedness and
n_components are words (compared: the old door read them per transform).
A miss (load, unpickle, clone, an assigned `random_weights_`, a set_params)
imports the two arrays ONCE (`_schi2_state`) and re-points both fields.

AdditiveChi2Sampler:

  * The hold: the class is stateless (its transform reads no fitted array and
    needs no fit), so the held member state carries the parameter words only:
    sample_steps, the interval and its validity, compared on every transform
    (a set_params(...) after fit makes one new state, as the old door read
    the fields per call). No fitted block exists to compare: the hold is the
    shared NO-ARRAY FORM (bindings/member_held_view_door.mojo
    `member_held_scalars_keep` / `member_held_scalars`: the one view word
    MEMBER_HELD_NO_ARRAY, never a data address).
  * The plan (route, entry, pins) is resolved once per estimator: the held
    plan when one exists, else `_route_of` on the door's binding.
  * A sparse X keeps its sparse result: the member counts the map's stored
    entries (MEMBER_DST_NONZEROS) and `achi2_csr_pack` builds the CSR arrays
    from the dense map, as the old door did.

SERIAL BY NATURE: one public call; the kernels run inside the member.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
# (the member fits / transforms there run with the GIL released, so their entries never change the GIL state)
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_field
from bindings.member_held_owner_unpack import MemberHeldOwner, member_held_type_ready
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_scalars, member_held_scalars_keep, member_held_key,
    member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.neighbors_semi_native_door import (
    _achi2_interval_unpack, _semi_kfeat_flags, _semi_int, _semi_x, _semi_out_written, _semi_at, _semi_b,
    achi2_csr_pack,
)
from bindings.py_balanced import py_call, py_fields, py_setitem
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_DST_NONZEROS,
)
from core.member_families import MEMBER_FAMILY_XNEIGHBORS
from core.xneighbors_member import XNEIGHBORS_KIND_ACHI2, XNEIGHBORS_KIND_SCHI2, SC_BLOCK_WEIGHTS, SC_BLOCK_OFFSET
from bindings.classical_arrays_door import classical_address
from bindings.family_common_pack import family_call
from bindings.family_common_unpack import family_is_int
from bindings.member_view_array_pack import member_view_array, member_view_native_array
from bindings.native_loaded_module_door import native_loaded_module
from bindings.neighbors_semi_native_door import _semi_seed, _semi_float, _semi_out, _schi2_weights
from bindings.py_balanced import py_get
from core.member_abi import MEMBER_OP_EXPORT
from neighbors.neighbors_semi_run import xn_schi2_missing_fit
from bindings.member_xneighbors_boundary_door import _schi2_state
from neighbors.neighbors_semi_run import xn_achi2_width
from bindings.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from bindings.family_public_lifecycle_run import family_lifecycle_spec
from bindings.member_xneighbors_boundary_door import _route_of
from bindings.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal
from bindings.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from bindings.neighbors_public_lifecycle_pyapi_door import neighbors_public_begin, neighbors_public_finish
from bindings.member_xneighbors_boundary_door import _lof_state
from bindings.neighbors_local_native_door import (
    neighbors_local_admit, _lof_check, _f32 as _loc_f32, _flag as _loc_flag, _truth as _loc_truth,
    _int_word as _loc_int, _eq as _loc_eq, _b as _loc_b,
)
from bindings.admitted_input_unpack import admitted_storage_native
from bindings.py_balanced import py_type
from neighbors.neighbors_local_run import (
    LOF_RESULT_SCORES, LOF_RESULT_DECISION, LOF_RESULT_LABELS, lof_check_novelty, lof_refuse_fit_predict_novelty,
)
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_OP_DECISION, MEMBER_OP_SCORE_SAMPLES, MEMBER_I64, MEMBER_F32
from bindings.member_xneighbors_boundary_door import _pcs_state, _imputer_state, _ocsvm_state
from bindings.svc_ocsvm_boundary_unpack import (
    oc_binding_unpack, oc_fit_unpack, _oc_float, _oc_int, _oc_kernel_code, _ocsvm_labels_available,
)
from bindings.svc_ocsvm_boundary_pack import oc_public_vector
from bindings.ocsvm_provider_unpack import OcConnection
from bindings.ocsvm_scalar_boundary_door import oc_precomputed
from bindings.svc_common_unpack import svc_field
from bindings.svc_common_pack import svc_scalar_array
from bindings.svm_keys_unpack import svm_keys
from bindings.gp_svm_gp_state_door import gp_x_known
from bindings.admitted_family_door import admit_family
from bindings.labels_descriptor_boundary_door import labels_scope, _labels_pin
from core.operation_names_svc import (
    SVC_OPN_FAMILY_SVC_OCSVM_FIT, SVC_OPN_FAMILY_SVC_OCSVM_SCORE_SAMPLES, SVC_OPN_FAMILY_SVC_OCSVM_DECISION,
    SVC_OPN_FAMILY_SVC_OCSVM_PREDICT, SVC_OPN_FAMILY_SVC_OCSVM_FIT_PREDICT,
)
from core.entry_table import EntryRef, entry_ref_word
from core.ocsvm_resident_api import OCSVM_RESIDENT_COUNT
from core.xneighbors_member import (
    XNEIGHBORS_KIND_OCSVM, OC_BLOCK_VECTORS, OC_BLOCK_DUAL, OC_BLOCK_SUPPORT, OC_BLOCK_SCALARS, OC_GAMMA_VALUE,
    OC_GAMMA_SCALE,
)
from bindings.x_neighbors_descriptor_pyapi_door import xn_module
from bindings.neighbors_local_native_door import _imp_check, _f32_scalar as _loc_f32_scalar, _out as _loc_out
from neighbors.neighbors_local_run import imp_check_features
from core.member_abi import MEMBER_OP_OUTPUTS
from core.xneighbors_member import XNEIGHBORS_KIND_IMPUTER, IM_BLOCK_ROWS, IM_BLOCK_VALID, IM_BLOCK_MISSING
from bindings.pcs_rng_pyapi_pack import pcs_seed
from bindings.neighbors_native_unpack import _pcs_int, _pcs_real
from bindings.pcs_native_boundary_unpack import pcs_seed_unpack
from bindings.pcs_native_boundary_pack import pcs_output
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from core.pcs_native_api import PCSFitPlan, pcs_feature_width
from core.xneighbors_member import XNEIGHBORS_KIND_PCS, PC_BLOCK_INDEX_HASH, PC_BLOCK_BIT_HASH
from core.xneighbors_member import (
    XNEIGHBORS_KIND_LOF, LOF_BLOCK_ROWS, LOF_BLOCK_DISTANCES, LOF_BLOCK_DENSITIES, LOF_BLOCK_SCORES,
    LOF_BLOCK_OFFSET, XN_LOF_OFFSET_GIVEN,
)
from core.xneighbors_member import (
    XNEIGHBORS_KIND_NEAREST_CENTROID, NC_BLOCK_CENTROIDS, NC_BLOCK_STD, NC_BLOCK_DEVIATIONS, NC_BLOCK_PRIOR,
    NC_PROBA_LOG,
)
from core.member_abi import MEMBER_OP_PREDICT_PROBA, MEMBER_F64, MEMBER_I32
from bindings.neighbors_local_native_door import _ne as _loc_ne, _class_array
from bindings.classical_labels_door import labels_cast, classical_encode_labels, classical_accuracy
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.admitted_input_unpack import admit_c_view, admitted_dtype
from bindings.py_balanced import py_contains
from neighbors.neighbors_local_run import (
    nc_refuse_metric, nc_check_label_rows, nc_check_classes, nc_check_priors_ndim, nc_check_priors_size,
    nc_refuse_decision_metric, nc_proba_mode,
)
from neighbors.nearest_centroid_run import NC_PRIORS_EMPIRICAL, NC_PRIORS_UNIFORM, NC_PRIORS_GIVEN
from bindings.member_xneighbors_boundary_door import _nc_state
from core.xneighbors_member import (
    XNEIGHBORS_KIND_LABEL_PROPAGATION, XNEIGHBORS_KIND_LABEL_SPREADING, LP_BLOCK_ROWS, LP_BLOCK_DISTRIBUTIONS,
    LP_BLOCK_TRANSDUCTION, LP_BLOCK_LOOP, LP_CODES_ADMITTED, LP_FITTED_CODES,
)
from bindings.neighbors_semi_native_door import _semi_eq, _semi_truth, _lp_alpha_f32, _semi_class_array
from bindings.neighbors_lp_query_unpack import lp_dense_available
from bindings.member_family_view_pack import member_family_view, member_family_view_shape
# Lane typed-core-L4 wave 5b: SVGP's adapter (section "SVGP" at the end).
from bindings.neighbors_graph_native_door import (
    _svgp_gamma, _attr as _graph_attr, _int as _graph_int, _truth as _graph_truth, _float_of as _graph_float_of,
)
from bindings.neighbors_ann_native_door import ann_keep_array
from bindings.mcls_cluster_door import mcls_score_r2
from bindings.estimator_binding_pyapi_door import estimator_binding
from bindings.member_xneighbors_boundary_door import _svgp_state
from core.xneighbors_member import (
    XNEIGHBORS_KIND_SVGP, SV_BLOCK_Z, SV_BLOCK_ALPHA, SV_BLOCK_C, SV_BLOCK_QMU, SV_BLOCK_QSQRT, SV_BLOCK_SCALARS,
    SV_Z_LENT, SV_QUERY_LATENT, SV_QUERY_NOISY, SV_DEFINITE_CALLER,
)
from neighbors.neighbors_graph_run import xn_svgp_definite_check
# Lane typed-core-L4 wave 5b: PageRank's adapter and the graph dispatch (section "PageRank" at the end).
from bindings.neighbors_graph_native_door import (
    neighbors_graph_operation, _csr_lists as _graph_csr_lists, _adjacency as _graph_adjacency,
)
from neighbors.neighbors_graph_run import xn_unit_missing, xn_unit_length_check, xn_pagerank_converged_check
from neighbors.graph_fit_run import XN_CAPABILITY_UNIT, xn_capabilities_run
from core.neighbors_native_driver import XnDriver
from core.xneighbors_member import XNEIGHBORS_KIND_PAGERANK, PR_BLOCK_RANK, PR_BLOCK_SCALARS
from core.xneighbors_member import XNEIGHBORS_KIND_LOUVAIN, LV_BLOCK_LABELS, LV_BLOCK_SCALARS
from bindings.neighbors_graph_native_door import _label_order as _graph_label_order
from bindings.neighbors_graph_native_door import (
    _held as _graph_held, _float as _graph_float, _csr_of_dense as _graph_csr_of_dense, _Csr as _GraphCsr,
)
from core.xneighbors_member import XNEIGHBORS_KIND_LEIDEN
from std.memory import bitcast
from core.xneighbors_member import (
    XNEIGHBORS_KIND_PAGA, PA_BLOCK_CONN_PTR, PA_BLOCK_CONN_IDX, PA_BLOCK_CONN_VAL, PA_BLOCK_TREE_PTR, PA_BLOCK_TREE_IDX,
    PA_BLOCK_TREE_VAL, PA_BLOCK_SIZES,
)
from bindings.neighbors_graph_native_door import csr_graph_record as _graph_record
from neighbors.neighbors_graph_run import xn_paga_size_check
from bindings.admitted_input_unpack import admit_typed
from core.xneighbors_member import (
    XNEIGHBORS_KIND_PHENOGRAPH, PH_BLOCK_LABELS, PH_BLOCK_INDPTR, PH_BLOCK_INDICES, PH_BLOCK_DATA, PH_BLOCK_SCALARS,
)
from bindings.neighbors_graph_native_door import _ph_partition_name as _graph_ph_partition_name
from neighbors.neighbors_graph_run import (
    XN_PH_LOUVAIN, xn_ph_algo, xn_ph_metric_check, xn_ph_nn_method_check, xn_ph_k_check, xn_ph_min_size_check,
)
from bindings.family_public_lifecycle_run import FamilyLifecycle
from core.admitted_refusals import admitted_finite_refuse
from neighbors.neighbors_graph_run import xn_leiden_iterations_check, xn_leiden_quality, xn_leiden_kl_check
from bindings.member_held_view_door import MEMBER_HELD_NO_ARRAY
from bindings.family_common_unpack import family_str
from neighbors.svgp_run import SVGP_VARIANCE_NONE, SVGP_VARIANCE_LATENT, SVGP_VARIANCE_NOISY
from bindings.family_common_unpack import family_repr, family_is_str
from neighbors.neighbors_semi_run import xn_lp_alpha_check, xn_lp_static_weight
from neighbors.neighbors_graph_run import xn_rows_match_check
from bindings.member_xneighbors_boundary_door import _lp_state


# TOMBSTONE: `_ACHI2_HOLD_MARKER` (the local one view word, 1) deleted by lane typed-core-L4 wave 5: the
# AdditiveChi2Sampler hold is the shared no-array form (`member_held_scalars*`, the same word
# MEMBER_HELD_NO_ARRAY = 1, so a record kept before reads the same). Recoverable at d8227f9461.


def _achi2_sparse(source: PythonObject, b: PythonObject) raises -> Bool:
    """The old door's sparse test of the public X (a scipy.sparse matrix)."""
    return (Bool(py=py_call(b.hasattr, source, PythonObject("toarray")))
            and Bool(py=py_call(b.hasattr, source, PythonObject("nnz"))))


def _xn_public_plan(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    kind: Int, mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the held one (a refit or a
    new transform state resolves nothing), else resolved ONCE here (the
    image's route and entry, `_route_of`, then the member entry). `pins`:
    what keeps the image loaded (the held owner's, or the route's)."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    _route_of(binding, b, owner)
    owner.plan.family = MEMBER_FAMILY_XNEIGHBORS
    owner.plan.kind = kind
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_XNEIGHBORS, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _achi2_keep(model: PythonObject, binding: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, steps: Int, interval: Tuple[Float64, Bool]) raises -> PythonObject:
    """Hand `state` to the estimator's held owner (one record write; the
    no-array form: words only)."""
    var words: List[Float64] = [Float64(steps), interval[0], 1.0 if interval[1] else 0.0]
    return member_held_scalars_keep(model, binding, context, pins, plan, state, words^)


def _achi2_hold(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    steps: Int, interval: Tuple[Float64, Bool]) raises -> MemberHeldView:
    """THE HOLD of a transform: the held state while the parameter words are
    the ones it was made with; else (no fit, load, unpickle, clone, a
    set_params) ONE new state with the current words, kept. Nothing is
    imported: the map reads no fitted state (the member transforms an
    unfitted state), so no refusal moves ahead of the transform's own."""
    var words: List[Float64] = [Float64(steps), interval[0], 1.0 if interval[1] else 0.0]
    var held = member_held_scalars(model, binding, context, words)
    if held.published:
        return held^
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_ACHI2, pins)
    # Word [4], the fit's device scan, is read by fit only.
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_ACHI2), Float64(steps), interval[0],
        1.0 if interval[1] else 0.0, 0.0]
    plan.params = params^
    var call = member_new(plan)
    var owner = PythonObject(None)
    try:
        owner = _achi2_keep(model, binding, context, pins, plan, call.state, steps, interval)
    except error:
        member_free(plan, call)
        raise error^
    held.state = call.state
    held.plan = plan^
    held.keeper = owner
    held.published = True
    return held^


def _achi2_public_fit(model: PythonObject, args: PythonObject, context: PythonObject,
    transformed: Bool) raises -> PythonObject:
    """`AdditiveChi2Sampler.fit(X)` (`transformed` False: the model) or
    `fit_transform(X)` (the map of X, sparse for a sparse X), in the old
    door's order: X, the negative-entry refusal (the device scan where the
    image has it), the interval check, n_features_in_; fit_transform then
    maps the same rows without the transform's second scan (`checked`).
    args: (binding, X)."""
    var b = _semi_b()
    var fields = py_fields(model)
    var binding = args[0]
    var source = args[1]
    var sparse = transformed and _achi2_sparse(source, b)
    var x = _semi_x(source, context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var count = Int(py=x.size)
    # XN_FAST_ACHI2_DEVSCAN: the device scan; it answers -2 below its size gate.
    var scan = count != 0 and (_semi_kfeat_flags(binding, context) & 1) != 0
    var interval = _achi2_interval_unpack(fields)
    var steps = _semi_int(family_field(fields, "sample_steps"))
    var width = xn_achi2_width(d, steps)
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_ACHI2, pins)
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_ACHI2), Float64(steps), interval[0],
        1.0 if interval[1] else 0.0, 1.0 if scan else 0.0]
    plan.params = words^
    # A negative width (sample_steps < 1): the old fit_transform fitted, then
    # its transform refused the map's shape; the fit runs alone here and the
    # same refusal follows it.
    var mapped = transformed and width >= 0
    var dst = PythonObject(None)
    if mapped:
        dst = _semi_out_written(Python.tuple(n, width), context)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(_semi_at(x), n, d)
        if mapped:
            call.dst = MemberMatrix(_semi_at(dst), n, width)
            call.fit_output = MEMBER_OP_TRANSFORM
            if sparse:
                call.flags |= MEMBER_DST_NONZEROS
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = fields
        _ = x
        _ = pins
        _ = dst
        member_free(plan, call)
        raise error^
    _ = x  # keep the admitted words alive through the member call above
    _ = dst
    _ = _achi2_keep(model, binding, context, pins, plan, call.state, steps, interval)
    py_setitem(fields, "n_features_in_", PythonObject(d))
    if not transformed:
        return model
    if not mapped:
        return _semi_out_written(Python.tuple(n, width), context)  # refuses the negative dimension
    if sparse:
        return achi2_csr_pack(dst, n, width, Int(call.value), context)
    return dst


def _achi2_public_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`AdditiveChi2Sampler.transform(X)` (no fit needed), in the old door's
    order: X, sample_steps, the map's shape, the interval; RUN refuses a
    negative entry, then an invalid interval. args: (binding, X)."""
    var b = _semi_b()
    var fields = py_fields(model)
    var binding = args[0]
    var source = args[1]
    var sparse = _achi2_sparse(source, b)
    var x = _semi_x(source, context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var steps = _semi_int(family_field(fields, "sample_steps"))
    var width = xn_achi2_width(d, steps)
    var dst = _semi_out_written(Python.tuple(n, width), context)
    var interval = _achi2_interval_unpack(fields)
    var held = _achi2_hold(model, binding, context, b, steps, interval)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(_semi_at(x), n, d)
    call.dst = MemberMatrix(_semi_at(dst), n, width)
    if sparse:
        call.flags |= MEMBER_DST_NONZEROS
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held
        _ = dst
        raise released_error^
    _ = held.keeper  # the held owner (its state) through the member call above
    _ = x
    if sparse:
        return achi2_csr_pack(dst, n, width, Int(call.value), context)
    return dst


# ---------------------------------------------------------------- SkewedChi2Sampler


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one (a missing field, a list): a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _schi2_fit_skew(fields: PythonObject) -> Float64:
    """skewedness as the state's word at fit. The old fit never read it (its
    transform did, first): an unreadable value is the word 0.0 here, so the
    fit refuses nothing new and the next transform misses the hold and
    raises its own refusal where the old transform did."""
    try:
        return _semi_float(family_field(fields, "skewedness"))
    except:
        return Float64(0.0)


def _schi2_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, skew: Float64, components: Int, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    point `_random_weights` and `random_offset_` at views of its blocks, in
    the old fit's order; `fit`: also n_features_in_. Used by fit and by the
    hold's import fallback (the re-point). Returns the owner."""
    var call = MemberCall(plan.route, state)
    var weights_address = 0
    var features = 0
    var offset_address = 0
    try:
        call.block = SC_BLOCK_WEIGHTS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        weights_address = call.dst.data
        features = call.dst.rows
        call.block = SC_BLOCK_OFFSET
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        offset_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [skew, Float64(components)]
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): both arrays keyed on their data
    # address AND the identity of the published object (`member_view_array`'s array: premise 1).
    var owner = member_held_object_keep(model, binding, context, pins, plan, state, words^)
    var weights = member_view_array(owner, weights_address, features, components, "<f4", context)
    py_setitem(fields, "_random_weights", weights)
    var offset = member_view_array(owner, offset_address, components, 0, "<f4", context)
    py_setitem(fields, "random_offset_", offset)
    var keys = List[Int](capacity=4)
    member_held_key(keys, weights, weights_address)
    member_held_key(keys, offset, offset_address)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def _schi2_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    skew: Float64, components: Int) raises -> MemberHeldView:
    """THE VIEW HOLD of a transform: the held state while `_random_weights`
    (else a plain `random_weights_`, as the getter reads) and
    `random_offset_` are still its views and skewedness and n_components its
    words; else the two arrays imported ONCE (the member's float32 import),
    kept, and both fields re-pointed."""
    var weights = py_get(fields, PythonObject("_random_weights"), PythonObject(None))
    if weights is None:
        weights = py_get(fields, PythonObject("random_weights_"), PythonObject(None))
    var offset = py_get(fields, PythonObject("random_offset_"), PythonObject(None))
    var keys = List[Int](capacity=4)
    member_held_key(keys, weights, _field_address(weights))
    member_held_key(keys, offset, _field_address(offset))
    var words: List[Float64] = [skew, Float64(components)]
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    # The old getter's AttributeError when no weights were fitted or set.
    _ = _schi2_weights(fields)
    var b = _semi_b()
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_SCHI2, pins)
    # SCHI2_LAZYW (kfeat bit 4: the image's one-call transform over the stored
    # weights), as the old transform read it; word [3], the seed, is fit's only.
    var lazy = (_semi_kfeat_flags(binding, context) & 4) != 0
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_SCHI2), Float64(components), skew, 0.0,
        1.0 if lazy else 0.0]
    plan.params = params^
    var state = _schi2_state(fields, context, plan, False)
    var owner = _schi2_pack_views(model, fields, binding, context, pins, plan, state, skew, components, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _schi2_public_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SkewedChi2Sampler.transform(X)`: X, skewedness, n_components, the
    map's buffer, the hold; RUN refuses an entry at or below -skewedness,
    then maps (log into the state's scratch and the map, or the one-call
    lazy map). args: (binding, X)."""
    var fields = py_fields(model)
    var binding = args[0]
    var x = _semi_x(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var skew = _semi_float(family_field(fields, "skewedness"))
    var components = _semi_int(family_field(fields, "n_components"))
    var dst = _semi_out(Python.tuple(n, components), "<f4", context)
    var held = _schi2_hold(model, fields, binding, context, skew, components)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(_semi_at(x), n, d)
    call.dst = MemberMatrix(_semi_at(dst), n, components)
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held
        _ = dst
        raise released_error^
    _ = held.keeper  # the held owner (its state and blocks) through the member call above
    _ = x
    return dst


def _schi2_public_fit(model: PythonObject, args: PythonObject, context: PythonObject,
    transformed: Bool) raises -> PythonObject:
    """`SkewedChi2Sampler.fit(X)`: the weights and offsets from the
    counter-based draw of the bound image, in the old door's order (X,
    n_components, the seed: a RandomState or None is one native draw, the
    refusal of an unusable shape or seed), PACK as views. fit_transform: then
    the transform, as the old door ran it. args: (binding, X)."""
    var fields = py_fields(model)
    var binding = args[0]
    var x = _semi_x(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var components = _semi_int(family_field(fields, "n_components"))
    var seed = _semi_seed(family_field(fields, "random_state"), context)
    if not (family_is_int(seed) and d > 0 and components > 0):
        xn_schi2_missing_fit(d, components)
    var word = Int(py=family_call(native_loaded_module("operator").and_, seed, PythonObject(0xFFFFFFFF)))
    var skew = _schi2_fit_skew(fields)
    var lazy = (_semi_kfeat_flags(binding, context) & 4) != 0
    var b = _semi_b()
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_SCHI2, pins)
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_SCHI2), Float64(components), skew, Float64(word),
        1.0 if lazy else 0.0]
    plan.params = words^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(_semi_at(x), n, d)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = fields
        _ = x
        _ = pins
        member_free(plan, call)
        raise error^
    _ = x  # keep the admitted words alive through the member call above
    _ = _schi2_pack_views(model, fields, binding, context, pins, plan, call.state, skew, components, True)
    if transformed:
        return _schi2_public_transform(model, args, context)
    return model


# ---------------------------------------------------------------- LocalOutlierFactor
#
# LocalOutlierFactor (wave 4i, lane typed-core-L4) is an adapter over the
# XNEIGHBORS member, kind 1 (core/xneighbors_member.mojo `_lof_fit`,
# `_lof_query`: neighbors/lof_run.mojo `lof_fit_run`, `lof_fit_labels_run`,
# `lof_query_run`, the kernels the deleted door ran, same requests, same
# order). THE VIEW HOLD: `_fit_X` is the admitted fit X itself (the member
# BORROWS it, MEMBER_BORROWS_FIT: the owner pins it, no copy, as the old door
# kept it), `_fit_dist`, `_lrd` and `negative_outlier_factor_` are views of
# the state's blocks 65, 66 and 67. Compared per query (what the old door
# read by address per call): `_fit_X`, `_fit_dist`, `_lrd`; words
# n_neighbors_, n_samples_fit_, offset_ and the current novelty (the member
# refuses on its fitted novelty; the old door read the field per call). A
# miss (load, unpickle, clone, an assigned field, set_params(novelty=...))
# imports the fields ONCE (`_lof_state`) and re-points the four arrays.

comptime _LOF_F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _IM_I32P = MutPointer[Int32, MutUntrackedOrigin]


def _lof_refuse(error: Error, name: String) -> Error:
    """Failure path only: the member names the class LocalOutlierFactor; the
    old door named the model's own class (a subclass's name)."""
    if name == "LocalOutlierFactor":
        return Error(String(error))
    return Error(String(error).replace("LocalOutlierFactor", name))


def _lof_plan(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    mut pins: PythonObject) raises -> MemberPlan:
    return _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_LOF, pins)


def _lof_plan_kind(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    kind: Int, mut pins: PythonObject) raises -> MemberPlan:
    """The member plan, resolved ONCE per estimator: the held one on a refit
    or a re-import, else the binding's route and the member entry. `pins`:
    the route's (an owner keeps (route pins, the borrowed fit X))."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        var kept = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        pins = kept[0]
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    _route_of(binding, b, owner)
    owner.plan.family = MEMBER_FAMILY_XNEIGHBORS
    owner.plan.kind = kind
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_XNEIGHBORS, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _lof_offset_word(fields: PythonObject, strict: Bool) raises -> Float64:
    """offset_ as this call's word (the member negates it: the old door's
    shift; passed per call under XN_LOF_OFFSET_GIVEN, never a hold key word:
    wave 7 round 3, lane R3-NEI). `strict` (decision_function, predict): the
    old door's reads and refusals (an exact float read directly, else
    float(-offset_)). score_samples never read offset_: an unreadable value is
    a NaN word, which no score reads."""
    if strict:
        return _lof_offset_value(fields)
    try:
        return _lof_offset_value(fields)
    except:
        var unread = Float64(0.0)
        return unread / unread


def _lof_offset_value(fields: PythonObject) raises -> Float64:
    var b = _loc_b()
    var offset = family_field(fields, "offset_")
    if py_type(offset) is b.float:
        return Float64(py=offset)
    # The old door's scalar negation (native integer / NumPy semantics), then float.
    var op = native_loaded_module("operator")
    return -Float64(py=family_call(b.float, family_call(op.neg, offset)))


def _lof_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, fit_x: PythonObject, var words: List[Float64],
    fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    publish `_fit_dist`, `_lrd`, `negative_outlier_factor_` as views of its
    blocks. `fit`: `_fit_X` is `fit_x` (borrowed, pinned) and the scalars are
    written, in the old `_lof_fit_pack` order, `words` filled here (novelty in
    words[2] from the caller); else (the re-point after an import) `_fit_X`
    is a view of the imported rows block and `words` are the caller's. THE
    HOLD WORDS (n_neighbors_, n_samples_fit_, novelty): offset_ is not one (a
    hand-set offset_ is read per call, `_lof_public_query`)."""
    var call = MemberCall(plan.route, state)
    var rows_address = 0
    var rows = 0
    var features = 0
    var dist_address = 0
    var k = 0
    var lrd_address = 0
    var score_address = 0
    var scores_held = True
    var offset = Float64(0.0)
    try:
        if fit:
            rows_address = Int(py=classical_address(fit_x))
            rows = Int(py=fit_x.shape[0])
            features = Int(py=fit_x.shape[1])
        else:
            call.block = LOF_BLOCK_ROWS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            rows_address = call.dst.data
            rows = call.dst.rows
            features = call.dst.cols
        call.block = LOF_BLOCK_DISTANCES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        dist_address = call.dst.data
        k = call.dst.cols
        call.block = LOF_BLOCK_DENSITIES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        lrd_address = call.dst.data
        call.block = LOF_BLOCK_SCORES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        score_address = call.dst.data
        # Zero rows: a query state that does not hold negative_outlier_factor_ (XN_IMPORT_QUERY, wave 6 lane ANB).
        scores_held = call.dst.rows > 0
        call.block = LOF_BLOCK_OFFSET
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        offset = _LOF_F64P(unsafe_from_address=call.dst.data)[0]
    except error:
        member_free(plan, call)
        raise error^
    if fit:
        var novelty = words[2]
        words = [Float64(k), Float64(rows), novelty]
    var kept = Python.tuple(pins, fit_x if fit else PythonObject(None))
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): `_fit_X` (the borrowed X the
    # owner pins, or a view of the imported rows), `_fit_dist` and `_lrd` keyed on their data address AND the
    # identity of the published object.
    var owner = member_held_object_keep(model, binding, context, kept, plan, state, words^)
    var rows_field = fit_x if fit else member_view_native_array(owner, rows_address, rows, features, "<f4", context)
    py_setitem(fields, "_fit_X", rows_field)
    var dist_field = member_view_native_array(owner, dist_address, rows, k, "<f4", context)
    py_setitem(fields, "_fit_dist", dist_field)
    var lrd_field = member_view_native_array(owner, lrd_address, rows, 0, "<f4", context)
    py_setitem(fields, "_lrd", lrd_field)
    var keys = List[Int](capacity=6)
    member_held_key(keys, rows_field, rows_address)
    member_held_key(keys, dist_field, dist_address)
    member_held_key(keys, lrd_field, lrd_address)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, "n_neighbors_", PythonObject(k))
        py_setitem(fields, "n_features_in_", PythonObject(features))
        py_setitem(fields, "n_samples_fit_", PythonObject(rows))
    if scores_held:
        py_setitem(fields, "negative_outlier_factor_", member_view_native_array(owner, score_address, rows, 0, "<f4",
            context))
    if fit:
        py_setitem(fields, "offset_", PythonObject(offset))
    return owner


def _lof_public_fit(model: PythonObject, args: PythonObject, context: PythonObject,
    labels: Bool) raises -> PythonObject:
    """`LocalOutlierFactor.fit(X)` (`labels` False: the model) or
    `fit_predict(X)` (the fit rows' int64 labels, fused into the fit), in
    the old door's order: fit_predict's novelty refusal, `_check_params`, X;
    the member checks the rows, picks k and refuses non-finite distances
    where the old RUN did. args: (binding, X, y)."""
    var fields = py_fields(model)
    var novelty = Float64(0.0)
    if labels:
        if _loc_truth(family_field(fields, "novelty")):
            lof_refuse_fit_predict_novelty()
    else:
        # The old fit never read novelty: the word only (an unreadable value is
        # 0, and the next query's own read refuses it where the old one did).
        try:
            novelty = 1.0 if _loc_truth(family_field(fields, "novelty")) else 0.0
        except:
            novelty = 0.0
    var b = _loc_b()
    _lof_check(fields, context)
    var binding = args[0]
    var x = _loc_f32(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var contamination = family_field(fields, "contamination")
    var auto = _loc_eq(contamination, PythonObject("auto"))
    var c = 0.0 if auto else Float64(py=family_call(b.float, contamination))
    var k = Int(py=family_call(b.int, family_field(fields, "n_neighbors")))
    var unfused = _loc_flag(context, "unfused_knn")
    var pins = PythonObject(None)
    var plan = _lof_plan(model, binding, context, b, pins)
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_LOF), Float64(k), novelty, 1.0 if auto else 0.0, c,
        1.0 if unfused else 0.0, 0.0]
    plan.params = params^
    var dst = PythonObject(None)
    if labels:
        dst = admitted_storage_native([n], "<i8", context, as_array=True)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if labels:
            call.dst = MemberMatrix(Int(py=classical_address(dst)), n, 1, MEMBER_I64)
            call.fit_output = MEMBER_OP_PREDICT
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = fields
        _ = x
        _ = pins
        _ = dst
        member_free(plan, call)
        # the class name read on the refusal only, as the old door's `_lof_fit_pack` (wave 7 leftovers)
        var failure = _lof_refuse(error, String(py_type(model).__name__))
        raise failure^
    var words: List[Float64] = [0.0, 0.0, novelty]
    _ = _lof_pack_views(model, fields, binding, context, pins, plan, call.state, x, words^, True)
    _ = x  # pinned by the owner from here on
    if labels:
        return dst
    return model


def _lof_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    fit_x: PythonObject, fit_dist: PythonObject, fit_lrd: PythonObject, words: List[Float64]) raises -> MemberHeldView:
    """THE VIEW HOLD of a query: the held state while `_fit_X`, `_fit_dist`
    and `_lrd` are its blocks and `words` (n_neighbors_, n_samples_fit_,
    novelty) the ones it was kept with; else the fields imported ONCE (the
    member's float32 import), kept with these words, and the four arrays
    re-pointed. offset_ is no hold word (wave 7 round 3, lane R3-NEI): a
    hand-set offset_ hits, and `_fit_X` stays the user's array."""
    var keys = List[Int](capacity=6)
    member_held_key(keys, fit_x, _field_address(fit_x))
    member_held_key(keys, fit_dist, _field_address(fit_dist))
    member_held_key(keys, fit_lrd, _field_address(fit_lrd))
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var b = _loc_b()
    var pins = PythonObject(None)
    var plan = _lof_plan(model, binding, context, b, pins)
    # Fit-only words ([3], [4]: contamination) are not read by a query.
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_LOF), words[0], words[2], 1.0, 0.0,
        1.0 if _loc_flag(context, "unfused_knn") else 0.0, 0.0]
    plan.params = params^
    var state = _lof_state(fields, context, b, plan, False)
    var owner = _lof_pack_views(model, fields, binding, context, pins, plan, state, PythonObject(None),
        words.copy(), False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _lof_public_query(model: PythonObject, args: PythonObject, context: PythonObject, operation: Int,
    kind: Int, what: String) raises -> PythonObject:
    """`score_samples(X)`, `decision_function(X)` or `predict(X)` (`kind`
    LOF_RESULT_SCORES / _DECISION / _LABELS), in the old door's order: the
    novelty refusal, X, n_neighbors_, n_samples_fit_, _fit_X, _fit_dist,
    _lrd, offset_ (decision and labels), the result buffer; then the hold
    and one member call with the GIL released. args: (binding, X)."""
    var fields = py_fields(model)
    var novelty = _loc_truth(family_field(fields, "novelty"))
    lof_check_novelty(novelty, what)
    var binding = args[0]
    var q = _loc_f32(args[1], context)
    var k = _loc_int(family_field(fields, "n_neighbors_"))
    var nf = _loc_int(family_field(fields, "n_samples_fit_"))
    var fit_x = family_field(fields, "_fit_X")
    var nq = Int(py=q.shape[0])
    var d = Int(py=q.shape[1])
    var fit_dist = family_field(fields, "_fit_dist")
    var fit_lrd = family_field(fields, "_lrd")
    var offset = _lof_offset_word(fields, kind != LOF_RESULT_SCORES)
    var labels = kind == LOF_RESULT_LABELS
    var dst = admitted_storage_native([nq], "<i8" if labels else "<f4", context, as_array=True)
    var words: List[Float64] = [Float64(k), Float64(nf), 1.0 if novelty else 0.0]
    var held = _lof_hold(model, fields, binding, context, fit_x, fit_dist, fit_lrd, words)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, d)
    call.dst = MemberMatrix(Int(py=classical_address(dst)), nq, 1, MEMBER_I64 if labels else MEMBER_F32)
    # This call's offset_ (the old door read it per call): one word by address, never a hold word.
    var given: Array[Float64, 1] = [offset]
    if kind != LOF_RESULT_SCORES:
        call.params = Int(given.unsafe_ptr())
        call.param_count = 1
        call.flags = XN_LOF_OFFSET_GIVEN
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, operation, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = dst
        _ = held.keeper  # obligation 1: the owner outlives the window on the raise edge too
        # the class name read on the refusal only (wave 7 leftovers; no string built per query)
        var failure = _lof_refuse(error, String(py_type(model).__name__))
        raise failure^
    _ = held.keeper  # the held owner (its state, blocks and pinned rows) through the member call above
    _ = given  # the member read the offset word by address
    _ = q
    return dst


def _lof_public_route(model: PythonObject, operation: String, var args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    var labels = neighbors_local_admit(model, operation, args, context)
    if operation == "family_xn_loc_nc_fit":
        _nc_public_fit(model, args, context)
        return model
    if operation == "family_xn_loc_nc_predict":
        return _nc_public_predict(model, args[0], args[1], context, labels, labels_scope(model, context))
    if operation == "family_xn_loc_nc_decision_function":
        return _nc_public_scored(model, args, context, MEMBER_OP_DECISION, False)
    if operation == "family_xn_loc_nc_predict_proba":
        return _nc_public_scored(model, args, context, MEMBER_OP_PREDICT_PROBA, False)
    if operation == "family_xn_loc_nc_predict_log_proba":
        return _nc_public_scored(model, args, context, MEMBER_OP_PREDICT_PROBA, True)
    if operation == "family_xn_loc_nc_score":
        return _nc_public_score(model, args, context, labels)
    if operation == "family_xn_loc_lof_fit":
        return _lof_public_fit(model, args, context, False)
    if operation == "family_xn_loc_lof_fit_predict":
        return _lof_public_fit(model, args, context, True)
    if operation == "family_xn_loc_lof_score_samples":
        return _lof_public_query(model, args, context, MEMBER_OP_SCORE_SAMPLES, LOF_RESULT_SCORES, "score_samples")
    if operation == "family_xn_loc_lof_decision_function":
        return _lof_public_query(model, args, context, MEMBER_OP_DECISION, LOF_RESULT_DECISION,
            "decision_function")
    if operation == "family_xn_loc_lof_predict":
        return _lof_public_query(model, args, context, MEMBER_OP_PREDICT, LOF_RESULT_LABELS, "predict")
    if operation == "family_xn_loc_imp_fit":
        _imp_public_fit(model, args, context)
        return model
    if operation == "family_xn_loc_imp_transform":
        return _imp_public_transform(model, args, context)
    if operation == "family_xn_loc_imp_fit_transform":
        _imp_public_fit(model, args, context)
        return _imp_public_transform(model, args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def xn_local_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """A LocalOutlierFactor, KNNImputer or NearestCentroid public operation inside the lifecycle the old
    door's `neighbors_local_operation` ran (begin, refusal translation, end,
    finish)."""
    var call = neighbors_public_begin(model, operation, args, context)
    var result = PythonObject(None)
    try:
        result = _lof_public_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return neighbors_public_finish(model, operation, result, call, context)


# ---------------------------------------------------------------- OneClassSVM
#
# OneClassSVM (wave 4i, lane typed-core-L4) is an adapter over the XNEIGHBORS
# member, kind 2 (core/xneighbors_member.mojo `_oc_fit`, `_oc_query`:
# svm/svc_ocsvm_native_run.mojo `oc_fit_run`, `oc_query_run`,
# `oc_decision_run`, `oc_labels_run`, core/ocsvm_plan.mojo `oc_take_rows_into`,
# the kernels the deleted door ran, same requests). UNPACK is the door's own
# `oc_fit_unpack` (every check, the resident probe, the weights), whose request
# becomes the member's NEW words (the gamma 'auto' value as the door computed
# it); a weighted fit (NEW word [12]) maps a support that dropped rows by the
# labels gather on the estimator's labels scope (route.third, else the host).
# THE VIEW HOLD: support_ (block 66, int32), support_vectors_ (64), dual_coef_
# (65) are views (mojolearn Arrays, as the door's `family_array`); intercept_
# stays a copied one-word array. Compared per query: the three blocks; words
# precomputed, the kernel code, degree, coef0, _gamma (0 for a precomputed
# kernel: its query reads none), offset_ (all read per query by the old door).
# A miss reads the words strictly (the door's refusals), imports ONCE
# (`_ocsvm_state`) and re-points the three arrays.


def _oc_word(fields: PythonObject, key: PythonObject, name: String, context: PythonObject, integer: Bool) -> Float64:
    """A query word read without refusing (a NaN word: a miss, whose strict
    reads refuse where the old door did)."""
    try:
        var value = svc_field(fields, key, name)
        if integer:
            return Float64(_oc_int(value, context))
        return _oc_float(value, context)
    except:
        var unread = Float64(0.0)
        return unread / unread


def _oc_query_words(fields: PythonObject, kernel: PythonObject, precomputed: Bool, context: PythonObject,
    strict: Bool, scores: Bool = False) raises -> List[Float64]:
    """[precomputed, kernel code, degree, coef0, _gamma, offset_].

    THE OFFSET WORD PER KIND (wave 6 lane ANB): the old score_samples (f2ed0dbf1e
    bindings/svc_ocsvm_boundary_unpack.mojo `oc_query_unpack` :252-312) never read offset_; decision_function
    and predict read it strictly on every call (:286, :311-312). `scores`: offset_ is read leniently, strict or
    not: its value, or NaN when absent or not a number (the hold's word compare takes NaN as equal to NaN, so a
    score_samples hold keeps matching; the import takes NaN too, `_ocsvm_state`). Otherwise offset_ is read
    STRICTLY, at the lookup too: the old per-call refusal, at the same point (nothing runs between this lookup
    and the miss's strict read), so a decision never hits a state a score_samples imported without an offset_;
    a decision whose offset_ is a NaN number and hits such a state computes with that same NaN. Before, the
    miss's strict read refused score_samples of a model whose offset_ was absent, and the decision lookup read
    offset_ leniently (a NaN word) only to refuse at the miss."""
    var nk = svm_keys()
    var offset = Float64(0.0)
    if scores:
        try:
            offset = _oc_float(svc_field(fields, nk[].k_offset_, "offset_"), context)
        except:
            var nan = Float64(0.0)
            offset = nan / nan
    else:
        offset = _oc_float(svc_field(fields, nk[].k_offset_, "offset_"), context)
    if strict:
        if precomputed:
            return [1.0, 0.0, 0.0, 0.0, 0.0, offset]
        return [0.0, Float64(_oc_kernel_code(kernel, context)),
            Float64(_oc_int(svc_field(fields, nk[].k_degree, "degree"), context)),
            _oc_float(svc_field(fields, nk[].k_coef0, "coef0"), context),
            _oc_float(svc_field(fields, nk[].k__gamma, "_gamma"), context), offset]
    if precomputed:
        return [1.0, 0.0, 0.0, 0.0, 0.0, offset]
    var code = Float64(0.0)
    try:
        code = Float64(_oc_kernel_code(kernel, context))
    except:
        var nan = Float64(0.0)
        code = nan / nan
    return [0.0, code, _oc_word(fields, nk[].k_degree, "degree", context, True),
        _oc_word(fields, nk[].k_coef0, "coef0", context, False),
        _oc_word(fields, nk[].k__gamma, "_gamma", context, False), offset]


def _oc_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, var words: List[Float64], fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    point support_, support_vectors_ and dual_coef_ at views of its blocks;
    `fit`: also the scalars, in `oc_fit_pack`'s order (words [4] and [5]
    filled here from the fitted gamma and offset)."""
    var call = MemberCall(plan.route, state)
    var support_address = 0
    var support_held = True
    var vectors_address = 0
    var dual_address = 0
    var supports = 0
    var width = 0
    var gamma = Float64(0.0)
    var rho = Float64(0.0)
    var iterations = 0
    var features = 0
    try:
        call.block = OC_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = _LOF_F64P(unsafe_from_address=call.dst.data)
        gamma = scalars[0]
        rho = scalars[1]
        iterations = Int(scalars[2])
        features = Int(scalars[3])
        call.block = OC_BLOCK_SUPPORT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        support_address = call.dst.data
        supports = call.dst.cols
        # Zero rows: a non-precomputed query state that does not hold support_ (XN_IMPORT_QUERY, wave 6 lane ANB).
        support_held = call.dst.rows > 0
        call.block = OC_BLOCK_VECTORS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        vectors_address = call.dst.data
        width = call.dst.cols
        call.block = OC_BLOCK_DUAL
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        dual_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    if fit and words[0] == 0.0:
        words[4] = gamma
    if fit:
        words[5] = rho
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): support_vectors_, dual_coef_
    # and support_ keyed on their data address AND the identity of the published view.
    var owner = member_held_object_keep(model, binding, context, pins, plan, state, words^)
    var nk = svm_keys()
    if fit:
        py_setitem(fields, nk[].k__gamma, PythonObject(gamma))
    # A support_ the state does not hold stays the model's field (not re-pointed), keyed as the query keys it.
    var support = py_get(fields, PythonObject("support_"), PythonObject(None))
    if support_held:
        support = member_view_native_array(owner, support_address, supports, 0, "<i4", context)
        py_setitem(fields, nk[].k_support_, support)
    var vectors = member_view_native_array(owner, vectors_address, supports, width, "<f4", context)
    py_setitem(fields, nk[].k_support_vectors_, vectors)
    var dual = member_view_native_array(owner, dual_address, 1, supports, "<f4", context)
    py_setitem(fields, nk[].k_dual_coef_, dual)
    var keys = List[Int](capacity=6)
    member_held_key(keys, vectors, vectors_address)
    member_held_key(keys, dual, dual_address)
    member_held_key(keys, support, support_address if support_held else _field_address(support))
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, nk[].k_intercept_, svc_scalar_array(-rho, "<f4", context))
        py_setitem(fields, nk[].k_offset_, PythonObject(rho))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(iterations))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
        py_setitem(fields, nk[].k_fit_status_, PythonObject(0))
    return owner


def _oc_public_fit(model: PythonObject, binding: PythonObject, source: PythonObject, sample_weight: PythonObject,
    context: PythonObject, mut connection: OcConnection) raises:
    """`OneClassSVM.fit(X, sample_weight)`: the door's UNPACK
    (`oc_fit_unpack`), its request as the member's NEW words, FIT with the GIL
    released, PACK as views. A failed fit leaves the estimator as it was."""
    var unpacked = oc_fit_unpack(model, binding, source, sample_weight, context, connection)
    var request = unpacked.request.copy()
    var b = _loc_b()
    var pins = PythonObject(None)
    var plan = _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_OCSVM, pins)
    var gamma_mode = OC_GAMMA_SCALE if request.gamma_scale else OC_GAMMA_VALUE
    # The door's labels probe (it asked per predict); once per fit here.
    var fused = (not request.precomputed) and _ocsvm_labels_available(binding)
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_OCSVM), Float64(request.kernel), request.nu,
        Float64(request.degree), request.coef0, Float64(gamma_mode), 0.0 if request.gamma_scale else request.gamma,
        Float64(request.cap), request.tol, Float64(request.solve), 1.0 if request.resident_fast else 0.0,
        1.0 if fused else 0.0, 1.0 if request.weighted else 0.0, 1.0 if request.precomputed else 0.0]
    plan.params = params^
    plan.route.has_second = False
    if unpacked.resident:
        plan.route.second = EntryRef(unpacked.resident.value().entry,
            entry_ref_word(plan.route.mode, plan.route.vendor, OCSVM_RESIDENT_COUNT))
        plan.route.has_second = True
    plan.route.has_third = False
    var labels_provider = PythonObject(None)
    if request.weighted:
        # The door's weight-row gather is a label step on the estimator's labels scope.
        var pin = _labels_pin(labels_scope(model, context))
        if pin.driver:
            plan.route.third = EntryRef(pin.driver.value().entry, 0)
            plan.route.has_third = True
        labels_provider = pin.provider
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(request.x, request.rows, request.features)
        if request.weighted:
            call.weights = MemberMatrix(request.weights, request.rows, 1)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = unpacked
        _ = pins
        _ = labels_provider
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [1.0 if request.precomputed else 0.0,
        0.0 if request.precomputed else Float64(request.kernel),
        0.0 if request.precomputed else Float64(request.degree),
        0.0 if request.precomputed else request.coef0, 0.0, 0.0]
    var kept = Python.tuple(pins, Python.tuple(connection.provider, connection.resident_provider, labels_provider))
    _ = _oc_pack_views(model, unpacked.fields, binding, context, kept, plan, call.state, words^, True)
    _ = unpacked  # X and the weights through the member call above


def _oc_public_query(model: PythonObject, binding: PythonObject, source: PythonObject, context: PythonObject,
    operation: Int, kind: Int) raises -> PythonObject:
    """score_samples / decision_function / predict (`kind` LOF_RESULT_*): X,
    dual_coef_, kernel, support_vectors_ as the door read them, the words,
    the hold (a miss: the words read strictly, one import), the result vector,
    one member call with the GIL released."""
    var fields = py_fields(model)
    var nk = svm_keys()
    var q = source if gp_x_known(source, context) else admit_family(source, 2, "X", context, True).array
    var dual = svc_field(fields, nk[].k_dual_coef_, "dual_coef_")
    var kernel = svc_field(fields, nk[].k_kernel, "kernel")
    var precomputed = oc_precomputed(kernel, context)
    var nq = Int(py=q.shape[0])
    var sv = svc_field(fields, nk[].k_support_vectors_, "support_vectors_")
    var support = py_get(fields, PythonObject("support_"), PythonObject(None))
    var keys = List[Int](capacity=6)
    member_held_key(keys, sv, _field_address(sv))
    member_held_key(keys, dual, _field_address(dual))
    member_held_key(keys, support, _field_address(support))
    var scores = kind == LOF_RESULT_SCORES
    var words = _oc_query_words(fields, kernel, precomputed, context, False, scores)
    var held = member_held_object_view(model, binding, context, keys, words)
    if not held.published:
        words = _oc_query_words(fields, kernel, precomputed, context, True, scores)
        var b = _loc_b()
        var pins = PythonObject(None)
        var plan = _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_OCSVM, pins)
        # The query words of NEW; the fit-only words ([2], [6]-[10], [12]) are not read by a query.
        var fused = (not precomputed) and _ocsvm_labels_available(binding)
        var params: List[Float64] = [Float64(XNEIGHBORS_KIND_OCSVM), words[1], 0.0, words[2], words[3],
            Float64(OC_GAMMA_VALUE), words[4], 0.0, 0.0, 0.0, 0.0, 1.0 if fused else 0.0, 0.0, words[0]]
        plan.params = params^
        var state = _ocsvm_state(fields, context, b, plan, False)
        held.keeper = _oc_pack_views(model, fields, binding, context, Python.tuple(pins, PythonObject(None)), plan,
            state, words.copy(), False)
        held.plan = plan^
        held.state = state
        held.published = True
    var labels = kind == LOF_RESULT_LABELS
    var result = oc_public_vector(nq, "<i8" if labels else "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, Int(py=q.shape[1]))
    call.dst = MemberMatrix(result.address, nq, 1, MEMBER_I64 if labels else MEMBER_F32)
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, operation, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = result
        _ = held
        _ = q
        raise released_error^
    _ = held.keeper  # the held owner (its blocks) through the member call above
    _ = q
    return result.value


def xn_ocsvm_public_operation(model: PythonObject, operation: Int, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """The OneClassSVM public operations, in the old door's frame (the
    binding admitted once, NumPy, one OcConnection for the fit's UNPACK)."""
    var binding = oc_binding_unpack(model, args[0], context)
    classical_connect_numpy(context)
    var connection = OcConnection(binding)
    try:
        if operation == SVC_OPN_FAMILY_SVC_OCSVM_FIT:
            _oc_public_fit(model, binding, args[1], args[2], context, connection)
            return model
        if operation == SVC_OPN_FAMILY_SVC_OCSVM_SCORE_SAMPLES:
            return _oc_public_query(model, binding, args[1], context, MEMBER_OP_SCORE_SAMPLES, LOF_RESULT_SCORES)
        if operation == SVC_OPN_FAMILY_SVC_OCSVM_DECISION:
            return _oc_public_query(model, binding, args[1], context, MEMBER_OP_DECISION, LOF_RESULT_DECISION)
        if operation == SVC_OPN_FAMILY_SVC_OCSVM_PREDICT:
            return _oc_public_query(model, binding, args[1], context, MEMBER_OP_PREDICT, LOF_RESULT_LABELS)
        if operation == SVC_OPN_FAMILY_SVC_OCSVM_FIT_PREDICT:
            _oc_public_fit(model, binding, args[1], PythonObject(None), context, connection)
            return _oc_public_query(model, binding, args[1], context, MEMBER_OP_PREDICT, LOF_RESULT_LABELS)
        raise Error("RuntimeError: unknown OneClassSVM operation " + String(operation))
    finally:
        _ = connection
        _ = args
        _ = binding


# ---------------------------------------------------------------- KNNImputer
#
# KNNImputer (wave 4i, lane typed-core-L4) is an adapter over the XNEIGHBORS
# member, kind 9 (core/xneighbors_member.mojo `_im_fit`, `_im_transform`:
# neighbors/knn_imputer_run.mojo `imp_fit_run`, `imp_transform_run`, the
# kernels the deleted door ran, same requests). The member builds the kept-
# column plan ONCE per fitted state (the old door rebuilt it per transform from
# a Python loop over `_valid`). THE VIEW HOLD: `_fit_X` is the admitted X
# when no number is masked (BORROWED: pinned in the owner as (route pins, X),
# as the estimator kept the user's rows), else a view of the member's masked
# rows (block 64); `_valid` and `_miss_cols` stay Python lists built from
# blocks 65 / 66 at fit, compared by identity (id) and pinned by the owner
# (so a held id is never reused by another list); words n_neighbors,
# weights == 'distance', missing_values (is a number, its float32 word),
# keep_empty_features, add_indicator, n_features_in_ (all read per transform by
# the old door). A miss imports `_fit_X`, `_valid`, `_miss_cols` ONCE
# (`_imputer_state`) and re-points `_fit_X`.


def _imp_object_word(value: PythonObject, b: PythonObject) raises -> Int:
    """The identity word of a fitted list (CPython's `id`: the object's address): a replaced list misses. Read
    from the object pointer the caller already holds (wave 7 round 1, lane R1-CLU: it was a Python call of the
    builtin `id`, two per transform, for the same word); `b` is not read."""
    return Int(value._obj_ptr)


def _imp_words(fields: PythonObject, size: Int, strict: Bool, width: Int = 0) raises -> List[Float64]:
    """[n_neighbors, distance, missing is a number, its float32 word,
    keep_empty_features, add_indicator (, n_features_in_ when `strict`, after
    the feature check of X's `width`)]: the old transform's reads in its
    order (`strict`); a fit (the old fit read none but missing_values) reads
    them non-raising, an unreadable value becoming 0 (the next transform's own
    read refuses it where the old one did)."""
    var mv = family_field(fields, "missing_values")
    var number = _loc_eq(mv, mv)
    var value = Float64(0.0)
    if number and size != 0:
        value = _loc_f32_scalar(mv)
    elif number:
        try:
            value = _loc_f32_scalar(mv)
        except:
            value = Float64(0.0)
    if strict:
        # The old transform's feature check, after its missing-number read.
        var features = Int(py=family_field(fields, "n_features_in_"))
        imp_check_features(width, features)
        var k = _loc_int(family_field(fields, "n_neighbors"))
        var distance = _loc_eq(family_field(fields, "weights"), PythonObject("distance"))
        var keep_empty = _loc_truth(family_field(fields, "keep_empty_features"))
        var indicator = _loc_truth(family_field(fields, "add_indicator"))
        return [Float64(k), 1.0 if distance else 0.0, 1.0 if number else 0.0, value, 1.0 if keep_empty else 0.0,
            1.0 if indicator else 0.0, Float64(features)]
    var words: List[Float64] = [0.0, 0.0, 1.0 if number else 0.0, value, 0.0, 0.0]
    try:
        words[0] = Float64(_loc_int(family_field(fields, "n_neighbors")))
    except:
        words[0] = 0.0
    try:
        words[1] = 1.0 if _loc_eq(family_field(fields, "weights"), PythonObject("distance")) else 0.0
    except:
        words[1] = 0.0
    try:
        words[4] = 1.0 if _loc_truth(family_field(fields, "keep_empty_features")) else 0.0
    except:
        words[4] = 0.0
    try:
        words[5] = 1.0 if _loc_truth(family_field(fields, "add_indicator")) else 0.0
    except:
        words[5] = 0.0
    return words^


def _imp_params(words: List[Float64], uncompact: Bool, lean: Bool) -> List[Float64]:
    return [Float64(XNEIGHBORS_KIND_IMPUTER), words[0], words[1], words[2], words[3], words[4], words[5],
        1.0 if uncompact else 0.0, 0.0, 1.0 if lean else 0.0]


def _imp_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`KNNImputer.fit(X)` in the old door's order: `_check`, X, the missing
    number, the image's lean fit entry (probed per fit, as before); the member
    masks the number's cells into its own rows (or borrows X) and computes the
    column masks with the GIL released; PACK: `_valid`, `_miss_cols`, `_fit_X`,
    n_features_in_."""
    var b = _loc_b()
    var fields = py_fields(model)
    _imp_check(fields, context)
    var binding = args[0]
    var x = _loc_f32(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var size = Int(py=x.size)
    var words = _imp_words(fields, size, False)
    var masked = words[2] != 0.0 and size != 0
    var lean = False
    var probe = py_call(b.getattr, xn_module(binding), PythonObject("x_neighbors_nc_fit_lean"), PythonObject(None))
    if probe is not None:
        lean = Int(py=family_call(b.int, family_call(probe))) != 0
    var pins = PythonObject(None)
    var plan = _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_IMPUTER, pins)
    plan.params = _imp_params(words, _loc_flag(context, "uncompact_impute"), lean)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = fields
        _ = x
        _ = pins
        member_free(plan, call)
        raise error^
    words.append(Float64(d))
    _ = _imp_pack_views(model, fields, binding, context, pins, plan, call.state, x, masked, words^, True)
    _ = x  # pinned by the owner when borrowed


def _imp_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, fit_x: PythonObject, masked: Bool, var words: List[Float64],
    fit: Bool) raises -> PythonObject:
    """PACK: `fit` builds `_valid` and `_miss_cols` from blocks 65 / 66 (the
    old PACK's two loops) and publishes `_fit_X` (the borrowed X, or a view of
    the masked rows); the re-point after an import only re-points `_fit_X` to
    a view of the imported rows and keeps the lists. One record write."""
    var b = _loc_b()
    var call = MemberCall(plan.route, state)
    var rows_address = 0
    var rows = 0
    var features = 0
    var valid = PythonObject(None)
    var miss = PythonObject(None)
    try:
        if fit and not masked:
            rows_address = Int(py=classical_address(fit_x))
            rows = Int(py=fit_x.shape[0])
            features = Int(py=fit_x.shape[1])
        else:
            call.block = IM_BLOCK_ROWS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            rows_address = call.dst.data
            rows = call.dst.rows
            features = call.dst.cols
        if fit:
            call.block = IM_BLOCK_VALID
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            valid = Python.list()
            var flags = _IM_I32P(unsafe_from_address=call.dst.data)
            for f in range(call.dst.cols):  # driver-loop: over the d feature columns (packing the fit's column masks)
                _ = py_call(valid.append, PythonObject(flags[f] != 0))
            call.block = IM_BLOCK_MISSING
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            miss = Python.list()
            var columns = _IM_I32P(unsafe_from_address=call.dst.data)
            for i in range(call.dst.cols):  # driver-loop: over the columns missing at fit (packing)
                _ = py_call(miss.append, PythonObject(Int(columns[i])))
        else:
            valid = family_field(fields, "_valid")
            miss = family_field(fields, "_miss_cols")
    except error:
        member_free(plan, call)
        raise error^
    var borrowed = fit and not masked
    # The owner pins the two lists whose `id` it holds (and the borrowed X): an id is an address the
    # allocator reuses once its list is freed, so a list the user put in place of these could otherwise take
    # the same id and hit this state. Pinned, the held ids cannot be reused while the owner lives. No
    # cycle: the lists hold bools and ints, never a view of the owner.
    var kept = Python.tuple(pins, fit_x if borrowed else PythonObject(None), valid, miss)
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): `_fit_X` (the borrowed X the
    # owner pins, or a view of the state's rows) keyed on its data address AND identity; the two pinned lists on
    # their `_imp_object_word` AND identity.
    var owner = member_held_object_keep(model, binding, context, kept, plan, state, words^)
    var rows_field = fit_x if borrowed else member_view_native_array(owner, rows_address, rows, features, "<f4",
        context)
    var keys = List[Int](capacity=6)
    member_held_key(keys, rows_field, rows_address)
    member_held_key(keys, valid, _imp_object_word(valid, b))
    member_held_key(keys, miss, _imp_object_word(miss, b))
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(fields, "_valid", valid)
        py_setitem(fields, "_miss_cols", miss)
    py_setitem(fields, "_fit_X", rows_field)
    if fit:
        py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def _imp_public_transform(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`KNNImputer.transform(X)` in the old door's reads: X, the missing
    number, n_features_in_, `_fit_X`, n_neighbors, weights,
    `_valid`, keep_empty_features, `_miss_cols`, add_indicator; then the hold,
    the result's width (the member's fitted plan; no per-feature loop), one
    member call with the GIL released (the feature and n_neighbors refusals
    where the old RUN's unpack made them)."""
    var b = _loc_b()
    var fields = py_fields(model)
    var binding = args[0]
    var x = _loc_f32(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var words = _imp_words(fields, Int(py=x.size), True, d)
    var fit_x = family_field(fields, "_fit_X")
    var valid = family_field(fields, "_valid")
    var miss = family_field(fields, "_miss_cols")
    var keys = List[Int](capacity=6)
    member_held_key(keys, fit_x, _field_address(fit_x))
    member_held_key(keys, valid, _imp_object_word(valid, b))
    member_held_key(keys, miss, _imp_object_word(miss, b))
    var held = member_held_object_view(model, binding, context, keys, words)
    if not held.published:
        var pins = PythonObject(None)
        var plan = _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_IMPUTER, pins)
        # Word [9] (the lean fit entry) is read by fit only.
        plan.params = _imp_params(words, _loc_flag(context, "uncompact_impute"), False)
        var state = _imputer_state(fields, context, plan, False)
        held.keeper = _imp_pack_views(model, fields, binding, context, pins, plan, state, PythonObject(None), True,
            words.copy(), False)
        held.plan = plan^
        held.state = state
        held.published = True
    var call = MemberCall(held.plan.route, held.state)
    _ = member_call(held.plan.member, MEMBER_OP_OUTPUTS, call)
    var width = call.out_cols
    if n == 0 and words[5] != 0.0:
        width -= len(miss)  # no indicator columns without rows (the member's `_im_width`)
    var dst = _loc_out(Python.tuple(n, width), "<f4", context)
    call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
    call.dst = MemberMatrix(Int(py=classical_address(dst)), n, width)
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held
        _ = dst
        raise released_error^
    _ = held.keeper  # the held owner (its rows) through the member call above
    _ = x
    return dst


# ---------------------------------------------------------------- PolynomialCountSketch
#
# PolynomialCountSketch (wave 4i, lane typed-core-L4) is an adapter over the
# XNEIGHBORS member, kind 4 (core/xneighbors_member.mojo `_pc_fit`,
# `_pc_transform`: core/pcs_native_api.mojo `PCSNativeDriver.draw` / `.query`,
# the kernels the deleted door ran, same requests). The lifecycle, settings,
# X admission and dispatch stay bindings/neighbors_native_pack.mojo
# `_pcs_operation`. THE VIEW HOLD: indexHash_ and bitHash_ are views (int32
# Arrays, as the door's `pcs_array`) of the state's blocks 64 and 65, both
# compared per transform (the old door re-admitted both per call); words
# degree, n_components, gamma, coef0 and n_features_in_ (read per call by the
# old door). A miss imports the settings' three fitted values ONCE
# (`_pcs_state`) and re-points both fields.


def _pcs_route_plan(model: PythonObject, binding: PythonObject, context: PythonObject,
    mut pins: PythonObject) raises -> MemberPlan:
    return _xn_public_plan(model, binding, context, _loc_b(), XNEIGHBORS_KIND_PCS, pins)


def _pcs_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    point indexHash_ and bitHash_ at views of its two tables (degree x
    augmented int32 each). Used by fit and by the hold's re-point."""
    var call = MemberCall(plan.route, state)
    var index_address = 0
    var bit_address = 0
    var degree = 0
    var augmented = 0
    try:
        call.block = PC_BLOCK_INDEX_HASH
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        index_address = call.dst.data
        degree = call.dst.rows
        augmented = call.dst.cols
        call.block = PC_BLOCK_BIT_HASH
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        bit_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): both tables keyed on their data
    # address AND the identity of the published view.
    var owner = member_held_object_keep(model, binding, context, pins, plan, state, words^)
    var index_hash = member_view_native_array(owner, index_address, degree, augmented, "<i4", context)
    py_setitem(fields, "indexHash_", index_hash)
    var bit_hash = member_view_native_array(owner, bit_address, degree, augmented, "<i4", context)
    py_setitem(fields, "bitHash_", bit_hash)
    var keys = List[Int](capacity=4)
    member_held_key(keys, index_hash, index_address)
    member_held_key(keys, bit_hash, bit_address)
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def xn_pcs_public_fit(model: PythonObject, fields: PythonObject, settings: PythonObject, binding: PythonObject,
    plan: PCSFitPlan, coef0: Float64, x_address: Int, rows: Int, context: PythonObject) raises:
    """`PolynomialCountSketch.fit` after the door's settings and X admission:
    the seed (`pcs_seed`; its word only when the tables are drawn, as the old
    `_pcs_fit`), the member's draw into its own tables (zeros with no
    augmented column), `lifecycle_admit_fields`, the tables as views,
    n_features_in_. gamma (the fit never read it) is a word only: an
    unreadable value is 0 here and the next transform's own read refuses it."""
    var seed = pcs_seed(family_field(settings, "random_state"), context)
    var word = 0
    if plan.augmented > 0:
        word = pcs_seed_unpack(seed)
    var gamma = Float64(0.0)
    try:
        gamma = _pcs_real(settings["gamma"], "gamma")
    except:
        gamma = Float64(0.0)
    var pins = PythonObject(None)
    var member = _pcs_route_plan(model, binding, context, pins)
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_PCS), Float64(plan.options.degree),
        Float64(plan.options.components), gamma, coef0, Float64(word), 0.0]
    member.params = params^
    var call = member_new(member)
    try:
        call.x = MemberMatrix(x_address, rows, plan.features)
        with DeviceWorkReleased():
            _ = member_call(member.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = pins
        member_free(member, call)
        raise error^
    lifecycle_admit_fields(fields)
    var words: List[Float64] = [Float64(plan.options.degree), Float64(plan.options.components), gamma, coef0,
        Float64(plan.features)]
    _ = _pcs_pack_views(model, fields, binding, context, pins, member, call.state, words^)
    py_setitem(fields, "n_features_in_", PythonObject(plan.features))


def xn_pcs_public_transform(model: PythonObject, fields: PythonObject, settings: PythonObject,
    binding: PythonObject, plan: PCSFitPlan, coef0: Float64, x_address: Int, rows: Int, cols: Int, gamma: Float64,
    context: PythonObject) raises -> PythonObject:
    """`PolynomialCountSketch.transform` in the old door's order: the width
    check against n_features_in_, the hold (the tables' admission only on a
    miss), the output, one member call with the GIL released."""
    var features = _pcs_int(settings["n_features_in_"], "n_features_in_")
    pcs_feature_width(cols, features)
    var index_source = settings["indexHash_"]
    var bit_source = settings["bitHash_"]
    var keys = List[Int](capacity=4)
    member_held_key(keys, index_source, _field_address(index_source))
    member_held_key(keys, bit_source, _field_address(bit_source))
    var words: List[Float64] = [Float64(plan.options.degree), Float64(plan.options.components), gamma, coef0,
        Float64(features)]
    var held = member_held_object_view(model, binding, context, keys, words)
    if not held.published:
        var pins = PythonObject(None)
        var member = _pcs_route_plan(model, binding, context, pins)
        var params: List[Float64] = [Float64(XNEIGHBORS_KIND_PCS), Float64(plan.options.degree),
            Float64(plan.options.components), gamma, coef0, 0.0, 0.0]
        member.params = params^
        var state = _pcs_state(settings, context, member)
        held.keeper = _pcs_pack_views(model, fields, binding, context, pins, member, state, words.copy())
        held.plan = member^
        held.state = state
        held.published = True
    var dst = pcs_output(plan.output_shape(rows), context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x_address, rows, cols)
    call.dst = MemberMatrix(Int(py=classical_address(dst)), rows, plan.options.components)
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held
        _ = dst
        raise released_error^
    _ = held.keeper  # the held owner (its tables) through the member call above
    return dst


# ---------------------------------------------------------------- dispatch


def _xn_public_route(model: PythonObject, operation: String, var args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    args = xn_admit_arguments(args, context)
    classical_connect_numpy(context)
    if operation == "family_xn_semi_achi2_fit":
        return _achi2_public_fit(model, args, context, False)
    if operation == "family_xn_semi_achi2_transform":
        return _achi2_public_transform(model, args, context)
    if operation == "family_xn_semi_achi2_fit_transform":
        return _achi2_public_fit(model, args, context, True)
    if operation == "family_xn_semi_schi2_fit":
        return _schi2_public_fit(model, args, context, False)
    if operation == "family_xn_semi_schi2_transform":
        return _schi2_public_transform(model, args, context)
    if operation == "family_xn_semi_schi2_fit_transform":
        return _schi2_public_fit(model, args, context, True)
    # LabelPropagation / LabelSpreading (wave 5): adapters over the XNEIGHBORS member, kinds 7 / 8.
    if operation == "family_xn_semi_lp_fit":
        _lp_public_fit(model, args, context)
        return model
    if operation == "family_xn_semi_lp_predict_proba":
        return _lp_public_query(model, args[0], args[1], False, context)
    if operation == "family_xn_semi_lp_predict":
        return _lp_public_predict(model, args[0], args[1], context)
    if operation == "family_xn_semi_lp_score":
        var prediction = _lp_public_predict(model, args[0], args[1], context)
        return PythonObject(classical_accuracy(args[2], prediction, args[3], PythonObject(None),
            labels_scope(model, context)))
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def xn_sampler_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """A `family_xn_semi_*` public operation (the chi2 samplers; LabelPropagation
    and LabelSpreading, wave 5) inside its lifecycle (the same lifecycle the
    deleted door's `neighbors_semi_operation` ran for every such operation:
    each has a lifecycle spec; begin, refusal translation, end, finish)."""
    var lifecycle = family_lifecycle_spec(operation)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _xn_public_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- NearestCentroid
#
# NearestCentroid (wave 5, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 0
# (core/xneighbors_member.mojo `_nc_fit`, `_nc_predict`, `_nc_decision`, `_nc_proba`:
# neighbors/nearest_centroid_run.mojo `nc_fit_count_run`, `nc_fit_priors_run`, `nc_fit_run`, `nc_labels_run`,
# `nc_decision_run`, `nc_proba_run`, the kernels the deleted door ran, same requests). UNPACK is the old
# `_nc_fit_unpack` / `_nc_query_unpack` read for read; the image's fused and wide capability words are the held
# plan's (resolved once per estimator, `_route_of`; the old door probed them through an NcConnection per call).
# predict_log_proba: PREDICT_PROBA with the family-local block word NC_PROBA_LOG. score: predict, then the same
# accuracy entry (`classical_accuracy` on the estimator's label scope), as before.
# THE VIEW HOLD: centroids_ (64), within_class_std_dev_ (65), class_prior_ (67, float64) are views (mojolearn
# Arrays, as the door's `admitted_storage_native`), compared (every query read them by address); deviations_ (66)
# a view, not compared; the word: euclidean (the metric every query read). A miss imports the four fields ONCE
# (`_nc_state`) and re-points them.


def _nc_refuse(error: Error, model: PythonObject) -> Error:
    """Failure path only: the member names the class NearestCentroid in its
    non-finite refusal ("Input X contains NaN or infinity (NearestCentroid)."); the
    old door named the model's own class (a subclass's name), as `_lof_refuse`."""
    var name = String("NearestCentroid")
    try:
        name = String(py_type(model).__name__)
    except:
        pass
    if name == "NearestCentroid":
        return Error(String(error))
    return Error(String(error).replace("(NearestCentroid).", "(" + name + ")."))


def _nc_plan(model: PythonObject, binding: PythonObject, context: PythonObject, b: PythonObject,
    mut pins: PythonObject, mut fused: Bool, mut wide: Bool) raises -> MemberPlan:
    """The member plan, resolved ONCE per estimator (`_route_of`: the image's
    route, entry and its fused / wide capability words), else the held one
    (its NEW words [4], [5] carry the two capabilities)."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published and len(prior.plan.params) >= 6:
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        fused = prior.plan.params[4] != 0.0
        wide = prior.plan.params[5] != 0.0
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    _route_of(binding, b, owner)
    fused = owner.plan.params[0] != 0.0
    wide = owner.plan.params[1] != 0.0
    owner.plan.family = MEMBER_FAMILY_XNEIGHBORS
    owner.plan.kind = XNEIGHBORS_KIND_NEAREST_CENTROID
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_XNEIGHBORS, owner.plan.route)
    pins = owner.pins
    return owner.plan.copy()


def _nc_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, euclidean: Bool, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    point class_prior_, centroids_, deviations_ and within_class_std_dev_ at
    views of its blocks, in the old fit's order. Used by fit and by the
    hold's re-point. Returns the owner."""
    var call = MemberCall(plan.route, state)
    var prior_address = 0
    var classes = 0
    var centroids_address = 0
    var features = 0
    var deviations_address = 0
    var deviations_held = True
    var std_address = 0
    try:
        call.block = NC_BLOCK_PRIOR
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        prior_address = call.dst.data
        classes = call.dst.cols
        call.block = NC_BLOCK_CENTROIDS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        centroids_address = call.dst.data
        features = call.dst.cols
        call.block = NC_BLOCK_DEVIATIONS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        deviations_address = call.dst.data
        # Zero rows: a query state that does not hold deviations_ (core/xneighbors_member.mojo XN_IMPORT_QUERY).
        deviations_held = call.dst.rows > 0
        call.block = NC_BLOCK_STD
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        std_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [1.0 if euclidean else 0.0]
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): centroids_,
    # within_class_std_dev_ and class_prior_ keyed on their data address AND the identity of the published view.
    var owner: PythonObject
    try:
        owner = member_held_object_keep(model, binding, context, pins, plan, state, words^)
    except error:
        # Obligation 4 (wave 7 round 3, lane R3-CLU): the keep's only raise before it allocates the owner is its
        # type refusal; the state is then still ours and is freed, never leaked.
        if not member_held_type_ready():
            member_free(plan, call)
        raise error^
    var prior = member_view_native_array(owner, prior_address, classes, 0, "<f8", context)
    py_setitem(fields, "class_prior_", prior)
    var centroids = member_view_native_array(owner, centroids_address, classes, features, "<f4", context)
    py_setitem(fields, "centroids_", centroids)
    if deviations_held:
        py_setitem(fields, "deviations_", member_view_native_array(owner, deviations_address, classes, features,
            "<f4", context))
    var std = member_view_native_array(owner, std_address, features, 0, "<f4", context)
    py_setitem(fields, "within_class_std_dev_", std)
    var keys = List[Int](capacity=6)
    member_held_key(keys, centroids, centroids_address)
    member_held_key(keys, std, std_address)
    member_held_key(keys, prior, prior_address)
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def _nc_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`NearestCentroid.fit(X, y)` in `_nc_fit_unpack`'s order and words (the
    metric, X, the label codes on the estimator's label scope, the label rows,
    the class count, the priors (given ones cast to float64 into the member's
    words), the shrink threshold), a NEW member state fitted with the GIL
    released (the class counts, the priors, the centroids and the shrunken
    deviations; its finite and variance refusals), PACK as views. args:
    (binding, X, y)."""
    var b = _loc_b()
    var fields = py_fields(model)
    var label_context = labels_scope(model, context)
    var binding = args[0]
    var metric = family_field(fields, "metric")
    if not py_contains(Python.tuple(PythonObject("euclidean"), PythonObject("manhattan")), metric):
        nc_refuse_metric()
    var x = _loc_f32(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var encoded = classical_encode_labels(args[2], label_context)
    var classes = encoded.classes
    var lab = encoded.codes
    nc_check_label_rows(Int(py=lab.size), n)
    var count = len(classes)
    nc_check_classes(count)
    var priors = family_field(fields, "priors")
    var kind = NC_PRIORS_GIVEN
    if py_type(priors) is b.str:
        var word = String(priors)
        if word == "empirical":
            kind = NC_PRIORS_EMPIRICAL
        elif word == "uniform":
            kind = NC_PRIORS_UNIFORM
    var euclidean = _loc_eq(metric, PythonObject("euclidean"))
    var words: List[Float64] = [Float64(XNEIGHBORS_KIND_NEAREST_CENTROID), 0.0 if euclidean else 1.0, Float64(kind),
        0.0, 0.0, 0.0]
    if kind == NC_PRIORS_GIVEN:
        # The old door cast the given priors into its float64 prior array; here into the member's words.
        var given = admit_c_view(priors, "priors", context)
        nc_check_priors_ndim(Int(py=given.ndim))
        nc_check_priors_size(Int(py=given.size), count)
        words.resize(6 + count, 0.0)
        labels_cast(Int(py=classical_address(given)), admitted_dtype(given, context), Int(words.unsafe_ptr()) + 6 * 8,
            "<f8", count, context)
        _ = given
    var threshold = family_field(fields, "shrink_threshold")
    words[3] = Float64(py=family_call(b.float, threshold)) if _loc_truth(threshold) else 0.0
    var pins = PythonObject(None)
    var fused = False
    var wide = False
    var plan = _nc_plan(model, binding, context, b, pins, fused, wide)
    words[4] = 1.0 if fused else 0.0
    words[5] = 1.0 if wide else 0.0
    plan.params = words^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        call.y = MemberMatrix(Int(py=classical_address(lab)), n, 1, MEMBER_I32)
        call.classes = count
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = binding
        _ = fields
        _ = x
        _ = pins
        _ = lab
        member_free(plan, call)
        var failure = _nc_refuse(error, model)
        raise failure^
    _ = x  # the rows and the label codes outlive the fit above
    _ = lab
    _ = _nc_pack_views(model, fields, binding, context, pins, plan, call.state, euclidean, True)
    py_setitem(fields, "classes_", classes)
    py_setitem(fields, "_codes_classes", classes)
    py_setitem(fields, "n_features_in_", PythonObject(d))


def _nc_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    euclidean: Bool) raises -> MemberHeldView:
    """THE VIEW HOLD of a query: the held state while centroids_,
    within_class_std_dev_ and class_prior_ are its blocks and the metric its
    word; else the four fitted fields imported ONCE (`_nc_state`), kept, and
    re-pointed."""
    var centroids = family_field(fields, "centroids_")
    var std = family_field(fields, "within_class_std_dev_")
    var prior = family_field(fields, "class_prior_")
    var keys = List[Int](capacity=6)
    member_held_key(keys, centroids, _field_address(centroids))
    member_held_key(keys, std, _field_address(std))
    member_held_key(keys, prior, _field_address(prior))
    var words: List[Float64] = [1.0 if euclidean else 0.0]
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var b = _loc_b()
    var pins = PythonObject(None)
    var fused = False
    var wide = False
    var plan = _nc_plan(model, binding, context, b, pins, fused, wide)
    # A query reads the metric and the two capability words; the priors word is fit's only.
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_NEAREST_CENTROID), 0.0 if euclidean else 1.0,
        Float64(NC_PRIORS_UNIFORM), 0.0, 1.0 if fused else 0.0, 1.0 if wide else 0.0]
    plan.params = params^
    var state = _nc_state(fields, context, plan, False)
    held.keeper = _nc_pack_views(model, fields, binding, context, pins, plan, state, euclidean, False)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _nc_public_predict(model: PythonObject, binding: PythonObject, source: PythonObject, context: PythonObject,
    labels: PythonObject, label_context: PythonObject) raises -> PythonObject:
    """`NearestCentroid.predict(X)`: X, the class labels (the admitted list,
    else `classes_`), the metric, the hold, one member predict (the class
    codes, GIL released), the codes decoded to the labels as before."""
    var fields = py_fields(model)
    var q = _loc_f32(source, context)
    var classes = labels if labels is not None else classifier_label_list(family_field(fields, "classes_"), context)
    var held = _nc_hold(model, fields, binding, context, _loc_eq(family_field(fields, "metric"),
        PythonObject("euclidean")))
    var rows = Int(py=q.shape[0])
    var codes = List[Int32](length=rows, fill=Int32(0))
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), rows, Int(py=q.shape[1]))
    call.dst = MemberMatrix(Int(codes.unsafe_ptr()), rows, 1, MEMBER_I32)
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = held.keeper  # obligation 1: the owner stays named past the released call on the raise edge too
        var failure = _nc_refuse(error, model)
        raise failure^
    _ = held.keeper
    _ = q
    var result = _class_array(classes, codes, label_context)
    _ = codes^  # the codes outlive the decode above
    return result


def _nc_public_scored(model: PythonObject, args: PythonObject, context: PythonObject, operation: Int,
    logarithmic: Bool) raises -> PythonObject:
    """decision_function / predict_proba / predict_log_proba: the euclidean
    refusal before the rows are admitted, X, the hold, the result in the old
    width (decision: one column for two classes; probabilities float64 when
    the image computes them wide, the logarithm float32), one member call."""
    var fields = py_fields(model)
    if _loc_ne(family_field(fields, "metric"), PythonObject("euclidean")):
        nc_refuse_decision_metric()
    var q = _loc_f32(args[1], context)
    var held = _nc_hold(model, fields, args[0], context, True)
    var rows = Int(py=q.shape[0])
    var classes = Int(py=family_field(fields, "class_prior_").size)
    var output: PythonObject
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), rows, Int(py=q.shape[1]))
    if operation == MEMBER_OP_DECISION:
        if classes == 2:
            output = admitted_storage_native([rows], "<f4", context, as_array=True)
        else:
            output = admitted_storage_native([rows, classes], "<f4", context, as_array=True)
        call.dst = MemberMatrix(Int(py=classical_address(output)), rows, 1 if classes == 2 else classes)
    else:
        var wide_words = nc_proba_mode(logarithmic, held.plan.params[5] != 0.0) == 2
        output = admitted_storage_native([rows, classes], "<f8" if wide_words else "<f4", context, as_array=True)
        call.dst = MemberMatrix(Int(py=classical_address(output)), rows, classes,
            MEMBER_F64 if wide_words else MEMBER_F32)
        if logarithmic:
            call.block = NC_PROBA_LOG
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, operation, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = output
        _ = q
        _ = held.keeper  # obligation 1: the owner stays named past the released call on the raise edge too
        var failure = _nc_refuse(error, model)
        raise failure^
    _ = held.keeper
    _ = q
    return output


def _nc_public_score(model: PythonObject, args: PythonObject, context: PythonObject,
    labels: PythonObject) raises -> PythonObject:
    """`NearestCentroid.score(X, y, sample_weight)`: predict, then the
    accuracy entry on the estimator's label scope, as before."""
    var label_context = labels_scope(model, context)
    var prediction = _nc_public_predict(model, args[0], args[1], context, labels, label_context)
    return PythonObject(classical_accuracy(args[2], prediction, args[3], PythonObject(None), label_context))


# ---------------------------------------------------------------- LabelPropagation / LabelSpreading
#
# LabelPropagation / LabelSpreading (wave 5, lane typed-core-L4) are adapters over the XNEIGHBORS member, kinds 7
# and 8 (core/xneighbors_member.mojo `_lp_fit`, `_lp_predict`, `_lp_proba`: neighbors/label_propagation_run.mojo
# `lp_fit_run` and `lp_query_run`, the RUN the deleted door ran, same requests). UNPACK is the old door's
# `_lp_fit` / `_lp_query` (with `lp_query_unpack`'s reads) read for read, in its order; the member fits the
# encoder's codes with the -1 marker's code as its marker word (word [13]), skips the presence pass
# (LP_CODES_ADMITTED: the old door made none) and predicts the fitted classes' codes (LP_FITTED_CODES: no per-row
# shift; decoded through classes_ as before). The plan (route, entry) is resolved once per estimator
# (`_lof_plan_kind`); the image's dense-proba operation and the graph-normalization switch are NEW words, read
# once per fit (the old query read the dense-proba export per call).
# THE VIEW HOLD: X_ (the admitted X itself, BORROWED by the member and pinned in the owner as (route pins, X), as
# the estimator keeps it; after an import, a view of the imported rows block) and label_distributions_ (block
# 65, a view), compared (every query read them by address); words: kernel == 'knn', and n_neighbors ('knn') or
# gamma ('rbf'), the query's own reads. transduction_ is decoded from block 66 at fit, as before; n_iter_ and
# fit_loop_ come from the member (block LP_BLOCK_LOOP: the door's FitLoop pair). A miss (load, unpickle, clone,
# an assigned field, a changed n_neighbors / gamma / kernel) imports X_, label_distributions_ and n_iter_ ONCE
# (`_lp_state`) and re-points X_ and label_distributions_.
comptime _LP_ADAPTER_BITS = LP_CODES_ADMITTED | LP_FITTED_CODES


def _lp_refuse(error: Error, model: PythonObject) -> Error:
    """Failure path only: the member names LabelPropagation / LabelSpreading
    in its non-finite refusal ("Input X contains NaN or infinity (...)."); the
    old door named the model's own class (a subclass's name), as `_lof_refuse`."""
    var name = String("")
    try:
        name = String(py_type(model).__name__)
    except:
        return Error(String(error))
    if name == "LabelPropagation" or name == "LabelSpreading":
        return Error(String(error))
    var text = String(error).replace("(LabelPropagation).", "(" + name + ").")
    return Error(text.replace("(LabelSpreading).", "(" + name + ")."))


def _lp_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, fit_x: PythonObject, classes: PythonObject,
    label_context: PythonObject, fit: Bool, var words: List[Float64]) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    publish. `fit`: the old `_lp_fit`'s fields in its order
    (`_classical_raw_graph` for 'rbf', X_ = the admitted `fit_x`,
    classes_, label_distributions_, n_iter_, fit_loop_, transduction_,
    n_features_in_); else (the hold's import) X_ and label_distributions_
    re-pointed to the new state's views. Returns the owner."""
    var call = MemberCall(plan.route, state)
    var rows_address = 0
    var rows = 0
    var features = 0
    var dist_address = 0
    var classes_count = 0
    var codes_address = 0
    var iterations = 0
    var milliseconds = Float64(0.0)
    try:
        if fit:
            # The rows are the caller's admitted X, borrowed (no export: an export would copy them).
            rows_address = Int(py=classical_address(fit_x))
            features = Int(py=fit_x.shape[1])
        else:
            call.block = LP_BLOCK_ROWS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            rows_address = call.dst.data
            features = call.dst.cols
        call.block = LP_BLOCK_DISTRIBUTIONS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        dist_address = call.dst.data
        rows = call.dst.rows
        classes_count = call.dst.cols
        if fit:
            call.block = LP_BLOCK_TRANSDUCTION
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            codes_address = call.dst.data
            call.block = LP_BLOCK_LOOP
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var loop = _LOF_F64P(unsafe_from_address=call.dst.data)
            iterations = Int(loop[0])
            milliseconds = loop[1]
    except error:
        member_free(plan, call)
        raise error^
    var kept = Python.tuple(pins, fit_x if fit else PythonObject(None))
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): X_ (the borrowed X the owner
    # pins, or a view of the imported rows) and label_distributions_ keyed on their data address AND identity.
    var owner = member_held_object_keep(model, binding, context, kept, plan, state, words^)
    var distributions: PythonObject
    if classes_count == 0:
        # An all-unlabeled y (zero classes): the door's (n, 0) array, published before its transduction_ refusal.
        distributions = member_family_view_shape(owner, dist_address, [rows, 0], "<f4", False, context)
    else:
        distributions = member_family_view(owner, dist_address, rows, classes_count, "<f4", False, context)
    var rows_field = fit_x if fit else member_family_view(owner, rows_address, rows, features, "<f4", False, context)
    var keys = List[Int](capacity=4)
    member_held_key(keys, rows_field, rows_address)
    member_held_key(keys, distributions, dist_address)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        py_setitem(fields, "X_", rows_field)
        py_setitem(fields, "label_distributions_", distributions)
        return owner
    if plan.params[1] == 0.0:
        py_setitem(fields, "_classical_raw_graph", PythonObject(plan.params[5] != 0.0))
    py_setitem(fields, "X_", fit_x)
    py_setitem(fields, "classes_", classes)
    py_setitem(fields, "label_distributions_", distributions)
    py_setitem(fields, "n_iter_", PythonObject(iterations))
    # `fit_loop_`: (n_iter_, the propagation loop's milliseconds), the old door's FitLoop pair.
    py_setitem(fields, "fit_loop_", Python.tuple(PythonObject(iterations), PythonObject(milliseconds)))
    var codes = member_family_view(owner, codes_address, rows, 0, "<i4", False, context)
    py_setitem(fields, "transduction_", _semi_class_array(classes, codes, label_context))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def _lp_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`_LabelPropagationBase.fit(X, y)` (and `LabelSpreading.fit`'s alpha
    refusal first), in the old `_lp_fit`'s order and words: the variant,
    alpha, X, the labels on the estimator's label scope, the rows check, the
    -1 marker and the classes without it, the clamp weight, the kernel's
    words, tol, max_iter, alpha's float32 word; then a NEW member state
    fitted with the GIL released (`lp_fit_run`; its finite refusal), PACK
    as views. args: (binding, X, y)."""
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var variant = py_call(b.getattr, py_type(model), PythonObject("_variant"))
    var spreading = not _semi_eq(variant, PythonObject("propagation"))
    if spreading:
        xn_lp_alpha_check(_semi_float(family_field(fields, "alpha")))
    var x = _semi_x(args[1], context)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    # The label steps run on the estimator's device (labels_scope), read once.
    var label_context = labels_scope(model, context)
    var encoded = classical_encode_labels(args[2], label_context)
    var allc = encoded.classes
    var codes = encoded.codes
    xn_rows_match_check(Int(py=codes.size), n)
    var skip = -1
    for i in range(len(allc)):  # driver-loop: over the k class labels (the unlabeled marker)
        var c = allc[i]
        if _semi_eq(c, PythonObject(-1)) and not family_is_str(c):
            skip = i
            break
    var classes = Python.list()
    for i in range(len(allc)):  # driver-loop: over the k class labels without the marker
        if i != skip:
            _ = py_call(classes.append, allc[i])
    var weight = Float64(1.0)
    if spreading:
        weight = xn_lp_static_weight(_semi_float(family_field(fields, "alpha")))
    var kernel = family_field(fields, "kernel")
    var knn = _semi_eq(kernel, PythonObject("knn"))
    var neighbors = 0
    var code = 0
    var gamma = Float64(0.0)
    var raw = False
    var unfused = False
    if knn:
        neighbors = _semi_int(family_field(fields, "n_neighbors"))
        unfused = _semi_truth(context["family_xn_semi_unfused_knn"])
    else:
        if not _semi_eq(kernel, PythonObject("rbf")):
            raise Error("NotImplementedError: " + String(py_type(model).__name__) + ": kernel=" + family_repr(kernel)
                        + " is not implemented ('rbf' or 'knn')")
        var kind_word = context["family_svc_xn_kernels"]["rbf"]
        gamma = _semi_float(family_field(fields, "gamma"))
        code = _semi_int(kind_word)
        # LabelPropagation's row normalization or LabelSpreading's normalized Laplacian; the raw affinity under
        # the image's classical-normalization switch (read per fit, as before).
        var flag = family_call(b.getattr, xn_module(binding), PythonObject("x_neighbors_classical_graph_normalization"),
                               PythonObject(None))
        raw = flag is not None and _semi_truth(family_call(flag))
    var tol = _semi_float(family_field(fields, "tol"))
    var max_iter = _semi_int(family_field(fields, "max_iter"))
    var alpha = _lp_alpha_f32(fields, spreading)
    var kind = XNEIGHBORS_KIND_LABEL_SPREADING if spreading else XNEIGHBORS_KIND_LABEL_PROPAGATION
    var pins = PythonObject(None)
    var plan = _lof_plan_kind(model, binding, context, b, kind, pins)
    # The image's dense-proba operation, read once per fit (the old query read it per call).
    var dense = (not knn) and lp_dense_available(binding)
    var words: List[Float64] = [Float64(kind), 1.0 if knn else 0.0, Float64(neighbors), Float64(code), gamma,
        1.0 if raw else 0.0, weight, alpha, tol, Float64(max_iter), 1.0 if unfused else 0.0,
        Float64(_LP_ADAPTER_BITS), 1.0 if dense else 0.0, Float64(skip)]
    plan.params = words^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        call.y = MemberMatrix(Int(py=classical_address(codes)), n, 1, MEMBER_I32)
        call.classes = len(allc)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = label_context
        _ = x
        _ = pins
        _ = classes
        _ = codes
        member_free(plan, call)
        var failure = _lp_refuse(error, model)
        raise failure^
    _ = codes  # the label codes outlive the fit above (X is pinned by the owner from here on)
    var held_words: List[Float64] = [1.0 if knn else 0.0, Float64(neighbors) if knn else gamma]
    _ = _lp_pack_views(model, fields, binding, context, pins, plan, call.state, x, classes, label_context, True,
        held_words^)


def _lp_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    fit_x: PythonObject, distributions: PythonObject, knn: Bool, words: List[Float64]) raises -> MemberHeldView:
    """THE VIEW HOLD of a query: the held state while X_ and
    label_distributions_ are its rows and block and `words` (kernel ==
    'knn', n_neighbors or gamma) the ones it was kept with; else the fitted
    fields imported ONCE (`_lp_state`: X_, label_distributions_, n_iter_)
    with the query's words (`lp_query_unpack`'s: the kNN arm and the 'rbf'
    kernel code from the family context, the image's dense-proba operation),
    kept, and re-pointed."""
    var keys = List[Int](capacity=4)
    member_held_key(keys, fit_x, _field_address(fit_x))
    member_held_key(keys, distributions, _field_address(distributions))
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var b = _semi_b()
    var spreading = not _semi_eq(py_call(b.getattr, py_type(model), PythonObject("_variant")),
        PythonObject("propagation"))
    var kind = XNEIGHBORS_KIND_LABEL_SPREADING if spreading else XNEIGHBORS_KIND_LABEL_PROPAGATION
    var pins = PythonObject(None)
    var plan = _lof_plan_kind(model, binding, context, b, kind, pins)
    var code = 0
    var unfused = False
    if knn:
        unfused = _semi_truth(context["family_xn_semi_unfused_knn"])
    else:
        code = _semi_int(context["family_svc_xn_kernels"]["rbf"])
    var dense = (not knn) and lp_dense_available(binding)
    # A query reads the kernel's words, the kNN arm and the dense-proba operation; the fit-only words are NEW's
    # admissible defaults (no marker: the state predicts the fitted classes' codes).
    var params: List[Float64] = [Float64(kind), 1.0 if knn else 0.0, words[1] if knn else 0.0, Float64(code),
        0.0 if knn else words[1], 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 if unfused else 0.0, Float64(_LP_ADAPTER_BITS),
        1.0 if dense else 0.0, -1.0]
    plan.params = params^
    var state = _lp_state(fields, context, b, plan, False)
    held.keeper = _lp_pack_views(model, fields, binding, context, pins, plan, state, PythonObject(None),
        PythonObject(None), PythonObject(None), False, words.copy())
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _lp_public_query(model: PythonObject, binding: PythonObject, source: PythonObject, want_labels: Bool,
    context: PythonObject) raises -> PythonObject:
    """predict_proba's float32 (nq, C) Array, or predict's int32 (nq,)
    class codes: the old `_lp_query`'s reads in its order (the queries, the
    kernel, X_, n_neighbors or gamma, label_distributions_), the hold, the
    output, one member query with the GIL released (its finite refusal)."""
    var q = _semi_x(source, context)
    var fields = py_fields(model)
    var knn = _semi_eq(family_field(fields, "kernel"), PythonObject("knn"))
    var fit_x = family_field(fields, "X_")
    _ = Int(py=fit_x.shape[0])  # the old unpack read X_'s shape here (its refusal of a field without one)
    var second: Float64
    if knn:
        second = Float64(_semi_int(family_field(fields, "n_neighbors")))
    else:
        second = _semi_float(family_field(fields, "gamma"))
    var distributions = family_field(fields, "label_distributions_")
    var c = Int(py=distributions.shape[1])
    var words: List[Float64] = [1.0 if knn else 0.0, second]
    var held = _lp_hold(model, fields, binding, context, fit_x, distributions, knn, words)
    var nq = Int(py=q.shape[0])
    var result: PythonObject
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, Int(py=q.shape[1]))
    if want_labels:
        result = _semi_out(Python.tuple(nq), "<i4", context)
        call.dst = MemberMatrix(Int(py=classical_address(result)), nq, 1, MEMBER_I32)
    else:
        result = _semi_out(Python.tuple(nq, c), "<f4", context)
        call.dst = MemberMatrix(Int(py=classical_address(result)), nq, c)
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT if want_labels else MEMBER_OP_PREDICT_PROBA, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = result
        _ = q
        _ = held.keeper  # obligation 1: the owner outlives the window on the raise edge too
        var failure = _lp_refuse(error, model)
        raise failure^
    _ = held.keeper  # the held owner (its state and pinned rows) through the member call above
    _ = q
    return result


def _lp_public_predict(model: PythonObject, binding: PythonObject, source: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`_LabelPropagationBase.predict(X)`: the fitted classes' codes decoded
    through classes_ (`_semi_class_array`, as before)."""
    var codes = _lp_public_query(model, binding, source, True, context)
    return _semi_class_array(family_field(py_fields(model), "classes_"), codes, labels_scope(model, context))


# ---------------------------------------------------------------- SVGP
#
# SVGP (wave 5b, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 10 (core/xneighbors_member.mojo
# `_sv_fit`, `_sv_predict`: neighbors/svgp_run.mojo `svgp_fit_run`, `svgp_query_run`, the RUN the deleted door ran,
# same requests). UNPACK is the old `_svgp_fit` / `_svgp_query` (bindings/neighbors_graph_native_door.mojo) read for
# read, in its order; predict_f / predict_y are PREDICT with the family-local block words SV_QUERY_LATENT /
# SV_QUERY_NOISY (the variance into call.y; predict_y's noise_variance, read per call as before, the word at
# call.params); score is predict then the same R^2 on the score binding. Caller-given inducing points are LENT
# (SV_Z_LENT): Z_ is the door's own `ann_keep_array` result, the member reads it in place (no copy) and the owner
# pins it. The plan (route, entry) is resolved once per estimator (`_lof_plan_kind`).
# THE VIEW HOLD: key = the x_neighbors binding the lifecycle hands in (pinned by the owner). Views (compared: every
# query read them by address): Z_ (the lent array, pinned in kept[1], or block 64), _alpha (65), _C (66). Words: the
# query's own reads, gamma (`_svgp_gamma` of lengthscale) and kernel_variance (a set_params of either misses and
# imports once with the current words, as the old query read them per call). q_mu_ (67) and q_sqrt_ (68) are views
# no query reads. A miss (load, unpickle, clone, an assigned field) imports Z_, _alpha, _C (and q_mu_ / q_sqrt_),
# elbo_ and n_features_in_ ONCE (`_svgp_state`, no finite scan: the old query read them by address) and re-points
# them.


def _svgp_pack_views(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject, plan: MemberPlan, state: Int, z_kept: PythonObject, fit: Bool,
    var words: List[Float64]) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write; kept = (route pins, the lent Z_ or
    None)). `fit`: the old `_svgp_fit`'s fields in its order (precision_, Z_, _alpha, _C, q_mu_, q_sqrt_, elbo_,
    n_features_in_); else (the hold's import) Z_ (unless lent), _alpha, _C, q_mu_, q_sqrt_ re-pointed. Returns the
    owner."""
    var call = MemberCall(plan.route, state)
    var elbo = Float64(0.0)
    var features = 0
    var m = 0
    var z_address = 0
    var alpha_address = 0
    var c_address = 0
    var qmu_address = 0
    var qsqrt_address = 0
    try:
        call.block = SV_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = _LOF_F64P(unsafe_from_address=call.dst.data)
        elbo = scalars[0]
        features = Int(scalars[1])
        call.block = SV_BLOCK_Z
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        z_address = call.dst.data
        m = call.dst.rows
        call.block = SV_BLOCK_ALPHA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        alpha_address = call.dst.data
        call.block = SV_BLOCK_C
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        c_address = call.dst.data
        call.block = SV_BLOCK_QMU
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        qmu_address = call.dst.data
        call.block = SV_BLOCK_QSQRT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        qsqrt_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    # A lent Z_ answers its own address (the state reads it in place).
    var kept = Python.tuple(pins, z_kept)
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): Z_ (the lent array the owner
    # pins, or a state view), _alpha and _C keyed on their data address AND the identity of the published object.
    var owner = member_held_object_keep(model, binding, context, kept, plan, state, words^)
    var z = z_kept if z_kept is not None else member_family_view(owner, z_address, m, features, "<f4", False,
        context)
    var alpha = member_family_view(owner, alpha_address, m, 0, "<f4", False, context)
    var c = member_family_view(owner, c_address, m, m, "<f4", False, context)
    var keys = List[Int](capacity=6)
    member_held_key(keys, z, z_address)
    member_held_key(keys, alpha, alpha_address)
    member_held_key(keys, c, c_address)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        if z_kept is None:
            py_setitem(fields, "Z_", z)
        py_setitem(fields, "_alpha", alpha)
        py_setitem(fields, "_C", c)
        # q_mu_ / q_sqrt_ round-trip only when the import read them (`_svgp_state`'s own condition).
        if (py_get(fields, PythonObject("q_mu_")) is not None
                and py_get(fields, PythonObject("q_sqrt_")) is not None):
            py_setitem(fields, "q_mu_", member_family_view(owner, qmu_address, m, 0, "<f4", False, context))
            py_setitem(fields, "q_sqrt_", member_family_view(owner, qsqrt_address, m, m, "<f4", False, context))
        return owner
    var qmu = member_family_view(owner, qmu_address, m, 0, "<f4", False, context)
    var qsqrt = member_family_view(owner, qsqrt_address, m, m, "<f4", False, context)
    py_setitem(fields, "precision_", PythonObject("float-float"))
    py_setitem(fields, "Z_", z)
    py_setitem(fields, "_alpha", alpha)
    py_setitem(fields, "_C", c)
    py_setitem(fields, "q_mu_", qmu)
    py_setitem(fields, "q_sqrt_", qsqrt)
    py_setitem(fields, "elbo_", PythonObject(elbo))
    py_setitem(fields, "n_features_in_", PythonObject(features))
    return owner


def _svgp_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`SVGP.fit(X, y)`: the old `_svgp_fit`'s reads and refusals in its order (X, y and the rows check, the
    inducing points admitted and kept as `ann_keep_array` kept them, or min(n_inducing, n) checked, gamma,
    kernel_variance, noise_variance, jitter), then a NEW member state fitted with the GIL released (the
    definite check after the RUN, as before), PACK as views. args: (binding, X, y)."""
    classical_connect_numpy(context)
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var x = admit_family(args[1], 2, "X", context, dense=True).array
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var yv = admit_family(args[2], 1, "y", context).array
    xn_rows_match_check(Int(py=yv.shape[0]), n)
    var inducing = _graph_attr(model, "inducing_points")
    var z_kept = PythonObject(None)
    var given_address = 0
    var given_rows = 0
    var given_cols = 0
    var n_inducing = 0
    if inducing is not None:
        z_kept = ann_keep_array(inducing, admit_family(inducing, 2, "inducing_points", context, dense=True).array,
            context)
        given_address = Int(py=classical_address(z_kept))
        given_rows = Int(py=z_kept.shape[0])
        given_cols = Int(py=z_kept.shape[1])
    else:
        var m_obj = family_call(b.min, _graph_int(_graph_attr(model, "n_inducing")), PythonObject(n))
        if _graph_truth(family_call(native_loaded_module("operator").le, m_obj, PythonObject(0))):
            # `as_i32_c` of the empty row list.
            raise Error("mojolearn: rows is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) "
                        + "while a minimum of 1 is required.")
        n_inducing = Int(py=m_obj)
    var gamma = _svgp_gamma(model)
    var kernel_variance = _graph_float_of(model, "kernel_variance")
    var noise_variance = _graph_float_of(model, "noise_variance")
    var jitter = _graph_float_of(model, "jitter")
    var pins = PythonObject(None)
    var plan = _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_SVGP, pins)
    var bits = SV_DEFINITE_CALLER | (SV_Z_LENT if inducing is not None else 0)
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_SVGP), Float64(n_inducing), gamma, kernel_variance,
        noise_variance, jitter, Float64(bits), Float64(given_address), Float64(given_rows), Float64(given_cols)]
    plan.params = params^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        call.y = MemberMatrix(Int(py=classical_address(yv)), n, 1)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = z_kept
        _ = yv
        _ = x
        _ = pins
        member_free(plan, call)
        raise error^
    _ = x  # X and y stay alive through the fit above (the state keeps neither)
    _ = yv
    if call.value == 0.0:
        # The old PACK's order: precision_ published, then the definite check's refusal (nothing else published).
        py_setitem(fields, "precision_", PythonObject("float-float"))
        member_free(plan, call)
        xn_svgp_definite_check(False)
    var held_words: List[Float64] = [gamma, kernel_variance]
    _ = _svgp_pack_views(model, fields, binding, context, pins, plan, call.state, z_kept, True, held_words^)


def _svgp_public_query(model: PythonObject, args: PythonObject, which: Int, context: PythonObject) raises -> PythonObject:
    """The mean (SVGP_VARIANCE_NONE), or `(mean, variance)` of the latent function or with noise_variance added:
    the old `_svgp_query`'s reads in its order (the queries, Z_ and its rows, _alpha, _C, gamma,
    kernel_variance, noise_variance for predict_y), the outputs, the hold, one member query with the GIL
    released. args: (binding, X, ...)."""
    classical_connect_numpy(context)
    var binding = args[0]
    var q = admit_family(args[1], 2, "X", context, dense=True).array
    var z = _graph_attr(model, "Z_")
    _ = Int(py=z.shape[0])  # the old query read m here (its refusal of a Z_ without a shape)
    var nq = Int(py=q.shape[0])
    var d = Int(py=q.shape[1])
    var alpha = _graph_attr(model, "_alpha")
    var c = _graph_attr(model, "_C")
    var gamma = _svgp_gamma(model)
    var kernel_variance = _graph_float_of(model, "kernel_variance")
    var noise: List[Float64] = [0.0]
    if which == SVGP_VARIANCE_NOISY:
        noise[0] = _graph_float_of(model, "noise_variance")
    var mean = _semi_out(Python.tuple(nq), "<f4", context)
    var variance = PythonObject(None)
    if which != SVGP_VARIANCE_NONE:
        variance = _semi_out(Python.tuple(nq), "<f4", context)
    var fields = py_fields(model)
    var words: List[Float64] = [gamma, kernel_variance]
    var keys = List[Int](capacity=6)
    member_held_key(keys, z, _field_address(z))
    member_held_key(keys, alpha, _field_address(alpha))
    member_held_key(keys, c, _field_address(c))
    var held = member_held_object_view(model, binding, context, keys, words)
    if not held.published:
        var b = _semi_b()
        var pins = PythonObject(None)
        var plan = _lof_plan_kind(model, binding, context, b, XNEIGHBORS_KIND_SVGP, pins)
        # A query reads gamma and kernel_variance; the fit-only words are NEW's admissible defaults.
        var params: List[Float64] = [Float64(XNEIGHBORS_KIND_SVGP), 1.0, gamma, kernel_variance, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0]
        plan.params = params^
        var state = _svgp_state(fields, context, b, plan, False)
        held.keeper = _svgp_pack_views(model, fields, binding, context, pins, plan, state, PythonObject(None),
            False, words.copy())
        held.plan = plan^
        held.state = state
        held.published = True
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, d)
    call.dst = MemberMatrix(Int(py=classical_address(mean)), nq, 1)
    if which != SVGP_VARIANCE_NONE:
        call.block = SV_QUERY_LATENT if which == SVGP_VARIANCE_LATENT else SV_QUERY_NOISY
        call.y = MemberMatrix(Int(py=classical_address(variance)), nq, 1)
        if which == SVGP_VARIANCE_NOISY:
            call.params = Int(noise.unsafe_ptr())
            call.param_count = 1
    try:
        with DeviceWorkReleased():
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = held
        _ = variance
        _ = mean
        raise released_error^
    _ = held.keeper  # the held owner (its state and the lent Z_) through the member call above
    _ = q
    _ = len(noise)
    if which == SVGP_VARIANCE_NONE:
        return mean
    return Python.tuple(mean, variance)


def _svgp_public_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`RegressorScoreMixin.score(X, y, sample_weight)` as SVGP inherited it (the old `_svgp_score`): y as
    float32, the prediction, then the R^2 on the score binding; args = (binding, X, y, sample_weight[, a score
    binding])."""
    classical_connect_numpy(context)
    var truth = admit_family(args[2], -1, "y", context).array
    var prediction = _svgp_public_query(model, args, SVGP_VARIANCE_NONE, context)
    var mode = py_get(py_fields(model), PythonObject("numeric_mode"), PythonObject(None))
    var score = args[4] if len(args) > 4 and args[4] is not None else estimator_binding(
        model, "_mojolearn_score", context)
    return mcls_score_r2(Python.tuple(score, truth, prediction, args[3],
                         PythonObject("uniform_average"), PythonObject(True), mode), context)


def _svgp_public_route(model: PythonObject, operation: String, var args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """The old graph route's SVGP branches: the arguments admitted once (`xn_admit_arguments`), then the
    operation."""
    args = xn_admit_arguments(args, context)
    if operation == "family_xn_graph_svgp_fit":
        _svgp_public_fit(model, args, context)
        return model
    if operation == "family_xn_graph_svgp_predict":
        return _svgp_public_query(model, args, SVGP_VARIANCE_NONE, context)
    if operation == "family_xn_graph_svgp_predict_f":
        return _svgp_public_query(model, args, SVGP_VARIANCE_LATENT, context)
    if operation == "family_xn_graph_svgp_predict_y":
        return _svgp_public_query(model, args, SVGP_VARIANCE_NOISY, context)
    if operation == "family_xn_graph_svgp_score":
        return _svgp_public_score(model, args, context)
    raise Error("RuntimeError: unknown neighbors operation " + operation)


def xn_svgp_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """A `family_xn_graph_svgp_*` public operation inside the lifecycle the old door's
    `neighbors_graph_operation` ran for it (its spec: begin, refusal translation, end, finish; none: straight
    to the route)."""
    var lifecycle = family_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        return _svgp_public_route(model, operation, args, context)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _svgp_public_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- PageRank
#
# PageRank (wave 5b, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 11 (core/xneighbors_member.mojo
# `_pr_fit`: neighbors/graph_fit_run.mojo `pagerank_fit_run`, the RUN the deleted door ran, the same request). UNPACK
# is the old `_pagerank_fit` (bindings/neighbors_graph_native_door.mojo) read for read, in its order: weight, the
# graph's CSR lists or its dense adjacency, tol, the three optional vectors (admitted after the image's `unit_ff`
# capability, as before), max_iter, alpha. The graph and the vectors are borrowed for the fit (their addresses are
# NEW words; the state keeps only the ranks). The plan (route, entry) is resolved once per estimator. pagerank_ is a
# view of the state's block, held (no query reads it: the hold pins the state).


def _pr_unit_admit(driver: XnDriver, v: PythonObject, n: Int, what: String,
    context: PythonObject) raises -> PythonObject:
    """UNPACK of `PageRank._unit(v, n, what)` (the old door's `_unit_admit`, on the plan's driver instead of a
    per-fit connection): the image must carry the `unit_ff` operation; the caller's vector as float32, of
    length n."""
    if (xn_capabilities_run(driver) & XN_CAPABILITY_UNIT) == 0:
        xn_unit_missing(what)
    var wv = admit_family(v, 1, what, context).array
    xn_unit_length_check(Int(py=wv.shape[0]), n, what)
    return wv


def _pagerank_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`PageRank.fit(A)`: the old `_pagerank_fit`'s reads and refusals in its order, a NEW member state fitted with
    the GIL released, then (converged) pagerank_ as a view and n_iter_, else the old refusal with max_iter's text.
    args: (binding, A)."""
    classical_connect_numpy(context)
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var weight = _graph_attr(model, "weight")
    var binary = weight is None or (py_type(weight) is b.bool and not Bool(py=weight))
    var csr = _graph_csr_lists(args[1], True, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _graph_adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var tol = _graph_float_of(model, "tol")
    var personalization = _graph_attr(model, "personalization")
    var dangling = _graph_attr(model, "dangling")
    var nstart = _graph_attr(model, "nstart")
    var pins = PythonObject(None)
    # The held owner keeps the route's pins as they are (`_xn_public_plan`'s form); `_lof_plan_kind` reads them
    # as (route pins, fit X) and would take the binding alone on a refit (wave 6 audit A4).
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_PAGERANK, pins)
    var driver = XnDriver(plan.route.entry.call)
    var p = PythonObject(None)
    var dw = PythonObject(None)
    var start = PythonObject(None)
    if personalization is not None:
        p = _pr_unit_admit(driver, personalization, n, "personalization", context)
    if dangling is not None:
        dw = _pr_unit_admit(driver, dangling, n, "dangling", context)
    if nstart is not None:
        start = _pr_unit_admit(driver, nstart, n, "nstart", context)
    var max_iter = Int(py=_graph_int(_graph_attr(model, "max_iter")))
    var alpha = _graph_float_of(model, "alpha")
    var has_vals = csr.present and csr.vals is not None
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_PAGERANK), Float64(max_iter), tol, 1.0 if binary else 0.0,
        alpha, 1.0 if csr.present else 0.0, Float64(Int(py=classical_address(csr.indptr))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indices))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.vals))) if has_vals else 0.0,
        Float64(Int(py=csr.indices.shape[0])) if csr.present else 0.0, Float64(n),
        0.0 if p is None else Float64(Int(py=classical_address(p))),
        0.0 if dw is None else Float64(Int(py=classical_address(dw))),
        0.0 if start is None else Float64(Int(py=classical_address(start)))]
    plan.params = params^
    var call = member_new(plan)
    try:
        if not csr.present:
            call.x = MemberMatrix(Int(py=classical_address(a)), n, n)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = p
        _ = csr
        _ = dw
        _ = pins
        _ = start
        _ = a
        member_free(plan, call)
        raise error^
    _ = csr^  # the admitted lists, the adjacency and the vectors stay alive through the fit above
    _ = a
    _ = p
    _ = dw
    _ = start
    if call.value == 0.0:
        # Not converged: the old PACK published nothing and refused with max_iter's text.
        member_free(plan, call)
        xn_pagerank_converged_check(False, family_str(_graph_attr(model, "max_iter")))
    var rank_address = 0
    var iterations = 0
    try:
        call.block = PR_BLOCK_RANK
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        rank_address = call.dst.data
        call.block = PR_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        iterations = Int(_LOF_F64P(unsafe_from_address=call.dst.data)[0])
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4): no query reads this state; the owner pins it and serves the held
    # plan, keyed on pagerank_'s address (MEMBER_HELD_NO_ARRAY for n = 0) and identity.
    var owner = member_held_object_keep(model, binding, context, pins, plan, call.state, List[Float64]())
    var ranks = member_family_view(owner, rank_address, n, 0, "<f4", False, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, ranks, rank_address if n > 0 else MEMBER_HELD_NO_ARRAY)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "pagerank_", ranks)
    py_setitem(fields, "n_iter_", PythonObject(iterations))


def _pagerank_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`family_xn_graph_pagerank_fit` inside the lifecycle the old door's `neighbors_graph_operation` ran for it,
    the arguments admitted once (`xn_admit_arguments`), as its route branch did."""
    var lifecycle = family_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        _pagerank_public_fit(model, xn_admit_arguments(args, context), context)
        return model
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        _pagerank_public_fit(model, xn_admit_arguments(call.args, context), context)
        result = model
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- Louvain
#
# Louvain (wave 5b, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 12 (core/xneighbors_member.mojo
# `_lv_fit`: neighbors/graph_fit_run.mojo `louvain_fit_run`, then `size_relabel_run` for labels by size, the RUN the
# deleted door ran, the same request). UNPACK is the old `_louvain_fit` read for read, in its order (max_level and its
# refusal, the graph, resolution, threshold, the label order); the graph is borrowed for the fit; labels_ is a view of
# the held state (fit_predict returns it, as before).


def _louvain_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`Louvain.fit(A)`: the old `_louvain_fit`'s reads and refusals in its order, a NEW member state fitted with the
    GIL released, PACK (n_communities_, labels_ as a view, modularity_, n_levels_). args: (binding, A)."""
    classical_connect_numpy(context)
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var max_level = _graph_attr(model, "max_level")
    var ml = PythonObject(0) if max_level is None else _graph_int(max_level)
    if max_level is not None and _graph_truth(family_call(native_loaded_module("operator").lt, ml, PythonObject(1))):
        raise Error("max_level must be a positive integer or None")
    var csr = _graph_csr_lists(args[1], True, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _graph_adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var resolution = _graph_float_of(model, "resolution")
    var threshold = _graph_float_of(model, "threshold")
    var by_size = _graph_label_order(model, fields)
    var has_vals = csr.present and csr.vals is not None
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_LOUVAIN, pins)  # PageRank's note
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_LOUVAIN), Float64(Int(py=ml)), resolution, threshold,
        1.0 if by_size else 0.0, 1.0 if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indptr))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indices))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.vals))) if has_vals else 0.0,
        Float64(Int(py=csr.indices.shape[0])) if csr.present else 0.0, Float64(n)]
    plan.params = params^
    var call = member_new(plan)
    try:
        if not csr.present:
            call.x = MemberMatrix(Int(py=classical_address(a)), n, n)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = csr
        _ = pins
        _ = a
        member_free(plan, call)
        raise error^
    _ = csr^  # the admitted lists and the adjacency stay alive through the fit above
    _ = a
    var labels_address = 0
    var count = 0
    var communities = 0
    var modularity = Float64(0.0)
    var levels = Float64(0.0)
    try:
        call.block = LV_BLOCK_LABELS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        labels_address = call.dst.data
        count = call.dst.cols
        call.block = LV_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = _LOF_F64P(unsafe_from_address=call.dst.data)
        communities = Int(scalars[0])
        modularity = scalars[1]
        levels = scalars[2]
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4): no query reads this state; keyed on labels_'s address and identity.
    var owner = member_held_object_keep(model, binding, context, pins, plan, call.state, List[Float64]())
    var labels = member_family_view(owner, labels_address, count, 0, "<i4", False, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, labels, labels_address)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "n_communities_", PythonObject(communities))
    py_setitem(fields, "labels_", labels)
    py_setitem(fields, "modularity_", PythonObject(modularity))
    py_setitem(fields, "n_levels_", _graph_int(PythonObject(levels)))


def _louvain_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`family_xn_graph_louvain_fit` / `_fit_predict` inside the lifecycle the old door's `neighbors_graph_operation`
    ran for them, the arguments admitted once, as its route branches did."""
    var predict = operation == "family_xn_graph_louvain_fit_predict"
    var lifecycle = family_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        _louvain_public_fit(model, xn_admit_arguments(args, context), context)
        return _graph_attr(model, "labels_") if predict else model
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        _louvain_public_fit(model, xn_admit_arguments(call.args, context), context)
        result = _graph_attr(model, "labels_") if predict else model
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- Leiden
#
# Leiden (wave 5b, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 13 (core/xneighbors_member.mojo
# `_lv_fit`'s Leiden arm: neighbors/graph_fit_run.mojo `leiden_fit_run`, then `size_relabel_run` for labels by size,
# the RUN the deleted door ran, the same request). UNPACK is the old `_leiden_fit` read for read, in its order
# (n_iterations, the quality, random_state, the graph, resolution, the label order, directed, use_weights and the
# quality / resolution check, an unweighted dense graph's CSR); labels_ is a view of the held state.


def _leiden_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`Leiden.fit(A)`: the old `_leiden_fit`'s reads and refusals in its order, a NEW member state fitted with the
    GIL released, PACK (n_communities_, labels_ as a view, quality_, n_iterations_). args: (binding, A)."""
    classical_connect_numpy(context)
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var n_iterations = xn_leiden_iterations_check(Int(py=_graph_int(_graph_attr(model, "n_iterations"))))
    var quality = xn_leiden_quality(family_str(_graph_attr(model, "objective_function")))
    var random_state = _graph_attr(model, "random_state")
    var seed = 0 if random_state is None else Int(py=_graph_int(random_state))
    var csr = _graph_csr_lists(args[1], True, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _graph_adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var resolution_obj = _graph_held(model, fields, "resolution")
    var resolution = 1.0 if resolution_obj is None else _graph_float(resolution_obj)
    var by_size = _graph_label_order(model, fields)
    var directed = _graph_held(model, fields, "directed")
    if directed is not None and py_type(directed) is not b.bool:
        raise Error("ValueError: Leiden: directed must be None, True or False")
    var use_weights = _graph_truth(_graph_held(model, fields, "use_weights"))
    xn_leiden_kl_check(quality, resolution_obj is not None, resolution,
                       use_weights and (not csr.present or csr.vals is not None), "resolution", "Leiden")
    if not use_weights and not csr.present:
        var lists = _graph_csr_of_dense(a, n, False, context)
        csr = _GraphCsr(True, lists[0], lists[1], PythonObject(None), n)
        a = PythonObject(None)
    var has_vals = csr.present and csr.vals is not None and use_weights
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_LEIDEN, pins)  # PageRank's note
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_LEIDEN), Float64(n_iterations), Float64(quality),
        bitcast[DType.float64](Int64(seed)), resolution, 1.0 if by_size else 0.0, 1.0 if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indptr))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indices))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.vals))) if has_vals else 0.0,
        Float64(Int(py=csr.indices.shape[0])) if csr.present else 0.0, Float64(n)]
    plan.params = params^
    var call = member_new(plan)
    try:
        if not csr.present:
            call.x = MemberMatrix(Int(py=classical_address(a)), n, n)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = csr
        _ = pins
        _ = a
        member_free(plan, call)
        raise error^
    _ = csr^  # the admitted lists and the adjacency stay alive through the fit above
    _ = a
    var labels_address = 0
    var count = 0
    var communities = 0
    var quality_value = Float64(0.0)
    var iterations = Float64(0.0)
    try:
        call.block = LV_BLOCK_LABELS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        labels_address = call.dst.data
        count = call.dst.cols
        call.block = LV_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = _LOF_F64P(unsafe_from_address=call.dst.data)
        communities = Int(scalars[0])
        quality_value = scalars[1]
        iterations = scalars[2]
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4): no query reads this state; keyed on labels_'s address and identity.
    var owner = member_held_object_keep(model, binding, context, pins, plan, call.state, List[Float64]())
    var labels = member_family_view(owner, labels_address, count, 0, "<i4", False, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, labels, labels_address)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "n_communities_", PythonObject(communities))
    py_setitem(fields, "labels_", labels)
    py_setitem(fields, "quality_", PythonObject(quality_value))
    py_setitem(fields, "n_iterations_", _graph_int(PythonObject(iterations)))


def _leiden_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`family_xn_graph_leiden_fit` / `_fit_predict` inside the lifecycle the old door's `neighbors_graph_operation`
    ran for them, the arguments admitted once, as its route branches did."""
    var predict = operation == "family_xn_graph_leiden_fit_predict"
    var lifecycle = family_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        _leiden_public_fit(model, xn_admit_arguments(args, context), context)
        return _graph_attr(model, "labels_") if predict else model
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        _leiden_public_fit(model, xn_admit_arguments(call.args, context), context)
        result = _graph_attr(model, "labels_") if predict else model
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- PAGA
#
# PAGA (wave 5b, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 14 (core/xneighbors_member.mojo
# `_pa_fit`: neighbors/graph_fit_run.mojo `paga_run`, the RUN the deleted door ran, the same request). UNPACK is the old
# `_paga_fit` read for read, in its order (model's version, the labels' presence, the graph, the int32 labels and the
# size check); connectivities_ / connectivities_tree_ are the same CSR records over VIEWS of the state's lists (the old
# PACK copied those lists into new arrays), group_sizes_ a view.


def _pa_view(owner: PythonObject, plan: MemberPlan, mut call: MemberCall, block: Int, typestr: String,
    context: PythonObject) raises -> PythonObject:
    """A 1-D view of one PAGA block, pinned by the held owner."""
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return member_family_view(owner, call.dst.data, call.dst.cols, 0, typestr, False, context)


def _paga_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`PAGA.fit(A, labels)`: the old `_paga_fit`'s reads and refusals in its order, a NEW member state fitted with
    the GIL released, PACK (connectivities_, connectivities_tree_, group_sizes_, n_groups_). args: (binding, A,
    labels)."""
    classical_connect_numpy(context)
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var version = family_str(_graph_attr(model, "model"))
    if version != "v1.2":
        raise Error("ValueError: PAGA: model must be 'v1.2', got '" + version + "'")
    if len(args) < 3 or args[2] is None:
        raise Error("ValueError: PAGA.fit requires the group labels (fit(A, labels))")
    var csr = _graph_csr_lists(args[1], False, context)
    var a = PythonObject(None)
    var n: Int
    if csr.present:
        n = csr.n
    else:
        a = _graph_adjacency(args[1], context)
        n = Int(py=a.shape[0])
    var labels = admit_typed(args[2], "<i4", 1, "labels", context).keep
    xn_paga_size_check(n, Int(py=labels.shape[0]))
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_PAGA, pins)  # PageRank's note
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_PAGA), 1.0 if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indptr))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indices))) if csr.present else 0.0,
        Float64(Int(py=csr.indices.shape[0])) if csr.present else 0.0, Float64(n),
        Float64(Int(py=classical_address(labels)))]
    plan.params = params^
    var call = member_new(plan)
    try:
        if not csr.present:
            call.x = MemberMatrix(Int(py=classical_address(a)), n, n)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = csr
        _ = pins
        _ = labels
        _ = a
        member_free(plan, call)
        raise error^
    _ = csr^  # the admitted lists, the adjacency and the labels stay alive through the fit above
    _ = a
    _ = labels
    var sizes_address = 0
    var c = 0
    try:
        call.block = PA_BLOCK_SIZES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        sizes_address = call.dst.data
        c = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4): no query reads this state; keyed on group_sizes_'s address
    # (MEMBER_HELD_NO_ARRAY for no group) and identity.
    var owner = member_held_object_keep(model, binding, context, pins, plan, call.state, List[Float64]())
    var sizes = member_family_view(owner, sizes_address, c, 0, "<i4", False, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, sizes, sizes_address if c > 0 else MEMBER_HELD_NO_ARRAY)
    member_held_view_identify(owner, keys, List[Int]())
    var conn = _graph_record(_pa_view(owner, plan, call, PA_BLOCK_CONN_VAL, "<f4", context),
        _pa_view(owner, plan, call, PA_BLOCK_CONN_IDX, "<i4", context),
        _pa_view(owner, plan, call, PA_BLOCK_CONN_PTR, "<i4", context), c, c)
    py_setitem(fields, "connectivities_", conn)
    var tree = _graph_record(_pa_view(owner, plan, call, PA_BLOCK_TREE_VAL, "<f4", context),
        _pa_view(owner, plan, call, PA_BLOCK_TREE_IDX, "<i4", context),
        _pa_view(owner, plan, call, PA_BLOCK_TREE_PTR, "<i4", context), c, c)
    py_setitem(fields, "connectivities_tree_", tree)
    py_setitem(fields, "group_sizes_", sizes)
    py_setitem(fields, "n_groups_", PythonObject(c))


def _paga_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`family_xn_graph_paga_fit` inside the lifecycle the old door's `neighbors_graph_operation` ran for it, the
    arguments admitted once, as its route branch did."""
    var lifecycle = family_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        _paga_public_fit(model, xn_admit_arguments(args, context), context)
        return model
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        _paga_public_fit(model, xn_admit_arguments(call.args, context), context)
        result = model
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


# ---------------------------------------------------------------- PhenoGraph
#
# PhenoGraph (wave 5b, lane typed-core-L4) is an adapter over the XNEIGHBORS member, kind 15 (core/xneighbors_member.mojo
# `_ph_fit`: neighbors/graph_fit_run.mojo `phenograph_run`, the RUN the deleted door ran, the same request). UNPACK is
# the old `_phenograph_fit` read for read, in its order (the algorithm, the directed / jaccard refusals, the metric and
# nn_method checks, prune, min_cluster_size, q_tol, Leiden's words, the data or kNN graph and k); X's finite refusal in
# the model's own class name (the member answers the status word); labels_ and graph_'s arrays are views of the held
# state (the old PACK copied the graph's indices and data into new arrays).


def _phenograph_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`PhenoGraph.fit(X)`: the old `_phenograph_fit`'s reads and refusals in its order, a NEW member state fitted
    with the GIL released, PACK (labels_, n_communities_, Q_, n_iterations_, graph_). args: (binding, X)."""
    classical_connect_numpy(context)
    var b = _semi_b()
    var binding = args[0]
    var fields = py_fields(model)
    var algo = xn_ph_algo(family_str(_graph_attr(model, "clustering_algo")))
    if _graph_truth(_graph_attr(model, "directed")):
        raise Error("ValueError: PhenoGraph: directed=True is not supported; Louvain and Leiden cluster the "
                    "symmetrized graph (directed=False)")
    if not _graph_truth(_graph_attr(model, "jaccard")):
        raise Error("ValueError: PhenoGraph: jaccard=False (phenograph's Gaussian kernel weights) is not "
                    "supported; the edge weights are the Jaccard indices of the neighbor lists")
    xn_ph_metric_check(family_str(_graph_attr(model, "primary_metric")))
    xn_ph_nn_method_check(family_str(_graph_attr(model, "nn_method")))
    var prune = _graph_truth(_graph_attr(model, "prune"))
    var min_size = Int(py=_graph_int(_graph_attr(model, "min_cluster_size")))
    xn_ph_min_size_check(min_size)
    var q_tol = _graph_float_of(model, "q_tol")
    if not (q_tol >= 0.0):
        raise Error("ValueError: PhenoGraph: q_tol must be a non-negative number, got " + String(q_tol))
    var resolution = 1.0
    var n_iterations = -1
    var quality = 0
    var seed = 0
    var weighted = True
    if algo != XN_PH_LOUVAIN:
        # lane ref-gaps-3: None is phenograph's "not passed" (cluster.py:123), leidenalg's default 1.0
        var resolution_obj = _graph_attr(model, "resolution_parameter")
        resolution = 1.0 if resolution_obj is None else _graph_float(resolution_obj)
        n_iterations = xn_leiden_iterations_check(Int(py=_graph_int(_graph_attr(model, "n_iterations"))))
        quality = xn_leiden_quality(_graph_ph_partition_name(_graph_attr(model, "partition_type")))
        var random_state = _graph_attr(model, "seed")
        seed = 0 if random_state is None else Int(py=_graph_int(random_state))
        weighted = _graph_truth(_graph_attr(model, "use_weights"))
        xn_leiden_kl_check(quality, resolution_obj is not None, resolution, weighted, "resolution_parameter",
                           "PhenoGraph")
    var csr = _graph_csr_lists(args[1], False, context)
    var x = PythonObject(None)
    var n: Int
    var d = 0
    var k = 0
    var nnz = 0
    if csr.present:
        n = csr.n
        nnz = Int(py=csr.indices.shape[0])
    else:
        x = admit_family(args[1], 2, "X", context, dense=True).array
        n = Int(py=x.shape[0])
        d = Int(py=x.shape[1])
        k = Int(py=_graph_int(_graph_attr(model, "k")))
        xn_ph_k_check(k, n)
    var pins = PythonObject(None)
    var plan = _xn_public_plan(model, binding, context, b, XNEIGHBORS_KIND_PHENOGRAPH, pins)  # PageRank's note
    var params: List[Float64] = [Float64(XNEIGHBORS_KIND_PHENOGRAPH), Float64(k), 1.0 if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indptr))) if csr.present else 0.0,
        Float64(Int(py=classical_address(csr.indices))) if csr.present else 0.0, Float64(nnz), Float64(n),
        1.0 if prune else 0.0, Float64(algo), 1.0 if weighted else 0.0, resolution, q_tol, Float64(n_iterations),
        Float64(quality), bitcast[DType.float64](Int64(seed)), Float64(min_size)]
    plan.params = params^
    var call = member_new(plan)
    try:
        if not csr.present:
            call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        with DeviceWorkReleased():
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = csr
        _ = x
        _ = pins
        member_free(plan, call)
        raise error^
    _ = csr^  # the admitted lists and X stay alive through the fit above
    _ = x
    var status = Int(call.value)
    if status != 0:
        # The old PACK's refusal of a non-finite X, in the model's own class name; nothing is published.
        member_free(plan, call)
        admitted_finite_refuse(status, String(py_type(model).__name__))
    var labels_address = 0
    var labels_count = 0
    var indptr_address = 0
    var indices_address = 0
    var data_address = 0
    var m = 0
    var communities = 0
    var quality_value = Float64(0.0)
    var iterations = Float64(0.0)
    try:
        call.block = PH_BLOCK_LABELS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        labels_address = call.dst.data
        labels_count = call.dst.cols
        call.block = PH_BLOCK_INDPTR
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        indptr_address = call.dst.data
        call.block = PH_BLOCK_INDICES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        indices_address = call.dst.data
        m = call.dst.cols
        call.block = PH_BLOCK_DATA
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        data_address = call.dst.data
        call.block = PH_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = _LOF_F64P(unsafe_from_address=call.dst.data)
        communities = Int(scalars[0])
        quality_value = scalars[1]
        iterations = scalars[2]
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT KEY (wave 6, audit lane A4): no query reads this state; keyed on labels_'s address and identity.
    var owner = member_held_object_keep(model, binding, context, pins, plan, call.state, List[Float64]())
    var data = member_family_view(owner, data_address, m, 0, "<f4", False, context)
    var indices = member_family_view(owner, indices_address, m, 0, "<i4", False, context)
    var indptr = member_family_view(owner, indptr_address, n + 1, 0, "<i4", False, context)
    var labels = member_family_view(owner, labels_address, labels_count, 0, "<i4", False, context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, labels, labels_address)
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, "labels_", labels)
    py_setitem(fields, "n_communities_", PythonObject(communities))
    py_setitem(fields, "Q_", PythonObject(quality_value))
    py_setitem(fields, "n_iterations_", _graph_int(PythonObject(iterations)))
    py_setitem(fields, "graph_", _graph_record(data, indices, indptr, n, n))


def _phenograph_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """`family_xn_graph_phenograph_fit` / `_fit_predict` as the old graph door ran them: its route admitted the
    arguments once, then `_phenograph_public`'s own lifecycle (Louvain's spec: fit or fit_predict, graph input)."""
    var spec = family_lifecycle_spec(operation)
    if spec.method.byte_length() != 0:
        # The old `neighbors_graph_operation` wrapped a spec'd operation; PhenoGraph has none today. Kept exact.
        var outer = family_lifecycle_begin(model, operation, spec, args, 1, context)
        var outer_result = PythonObject(None)
        try:
            outer_result = _phenograph_inner(model, operation, xn_admit_arguments(outer.args, context), context)
        except error:
            var failure = neighbors_public_refusal(error, outer, model)
            raise failure^
        finally:
            neighbors_public_end(model, outer)
        return family_lifecycle_finish(model, spec, outer_result, outer, context)
    return _phenograph_inner(model, operation, xn_admit_arguments(args, context), context)


def _phenograph_inner(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """The old `_phenograph_public` on admitted arguments: fit or fit_predict inside the graph estimators' lifecycle
    (begin, refusal, end, finish)."""
    var predict = operation == "family_xn_graph_phenograph_fit_predict"
    var lifecycle = FamilyLifecycle("fit_predict" if predict else "fit", replace=False, graph=True)
    var call = family_lifecycle_begin(model, operation, lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        _phenograph_public_fit(model, call.args, context)
        result = _graph_attr(model, "labels_") if predict else model
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)


def xn_graph_public_operation(model: PythonObject, operation: String, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """Every `family_xn_graph_*` public operation (bindings/neighbors_native_pack.mojo): the estimators whose public
    methods are XNEIGHBORS member adapters (SVGP, PageRank, Louvain, Leiden, PAGA, PhenoGraph; lane typed-core-L4
    wave 5b), else the graph door's own operation, unchanged."""
    if operation.startswith("family_xn_graph_svgp_"):
        return xn_svgp_public_operation(model, operation, args, context)
    if operation == "family_xn_graph_pagerank_fit":
        return _pagerank_public_operation(model, operation, args, context)
    if operation == "family_xn_graph_louvain_fit" or operation == "family_xn_graph_louvain_fit_predict":
        return _louvain_public_operation(model, operation, args, context)
    if operation == "family_xn_graph_leiden_fit" or operation == "family_xn_graph_leiden_fit_predict":
        return _leiden_public_operation(model, operation, args, context)
    if operation == "family_xn_graph_paga_fit":
        return _paga_public_operation(model, operation, args, context)
    if operation == "family_xn_graph_phenograph_fit" or operation == "family_xn_graph_phenograph_fit_predict":
        return _phenograph_public_operation(model, operation, args, context)
    return neighbors_graph_operation(model, operation, args, context)
