# SPDX-License-Identifier: Apache-2.0
"""GaussianProcessRegressor's public operations over its member (MEMBER_FAMILY_GP
kind 0, gaussian_process/gp_member.mojo) with THE VIEW HOLD (lane typed-core-L2,
wave 4f; recipe: the LINEAR worked form, providers/python/member_linear_boundary_door.mojo).

  * fit: UNPACK as the old door (`_gpr_validate`, the X / y admissions and
    refusals, same order); NEW + FIT of a new member state (the optimizer, the
    target normalization and the tenfold ridge retries run in the member, the
    same provider requests); its ridge notices raised as the door's
    RuntimeWarnings before anything is published; PACK AS VIEWS: X_train_ is
    the admission's own copy (the state borrows it, the owner pins it),
    y_train_ the admitted targets (pinned) or, with normalize_y, a view of the
    state's normalized words; L_ and alpha_ views of the state's blocks; the
    fitted scalars, `kernel_` and `optimizer_runs_` written in the old order.
  * predict (mean, return_std, return_cov), sample_y, log_marginal_likelihood
    (theta), score: the held state (one record read and four address compares:
    X_train_, y_train_, L_, alpha_), else ONE import of the fitted fields and
    the four fields re-pointed to the new state's views; the query X admitted
    as before (`gp_query`, the door's scan where its entry returns no status
    word); the member runs the same provider request.

Fitted arrays the resident route copies to the device (X_train_, L_,
alpha_) are frozen read-only, as the door's resident lease froze them.

SERIAL BY NATURE: one public call drives one member operation; the provider
runs it on every core / the GPU.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family, admit_family_owned
from bindings.boundary_read_door import read_bool, read_int_like
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_validate_unpack import classical_view
from bindings.family_common_pack import family_array, family_call
from bindings.family_common_unpack import family_repr, family_shape_repr
from bindings.gp_argument_pins_unpack import GPArgumentPins
from bindings.gp_common_native_pack import gp_numeric_mode_used, gp_with_free_values, gp_f32, gp_model_kernel
from bindings.gp_common_native_unpack import gp_kernel_arrays, gp_free, gp_n_dims, gp_fit_owned
from bindings.gp_fp_words_unpack import gp_fp_words_source
from bindings.gp_kernel_storage_boundary import GPPackedKernel
from bindings.gp_keys_unpack import gp_keys
from bindings.gp_native_boundary_door import (
    GPConnection, gp_seed_word, gp_entry_key, gp_route_is_owner, gp_route_cpu_metrics,
)
from bindings.gp_normalization_boundary_unpack import GPNormalizationConnection
from bindings.gp_query_x_door import GpQuery, gp_query, gp_query_scan
from bindings.gp_regressor_native_door import _gpr_validate, _gpr_ext, _gpr_theta, _is_integral
from bindings.gp_score_boundary_door import GPRPredictionRoom, gpr_score_result
from bindings.member_fit_notices_pack import member_fit_notices_raise
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.gp_svm_gp_state_door import gp_state_forget
from core.operation_names_gp import (
    GP_OPN_FAMILY_GP_GPR_FIT, GP_OPN_FAMILY_GP_GPR_PREDICT, GP_OPN_FAMILY_GP_GPR_SAMPLE_Y,
    GP_OPN_FAMILY_GP_GPR_LML, GP_OPN_FAMILY_GP_GPR_SCORE,
)
from bindings.p3nc_fitted_freeze_unpack import (
    fitted_owns_store_any, fitted_freeze_any, fitted_frozen_slot, fitted_frozen_any,
)
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.py_attr import py_attr
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_item, py_setitem
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.gp_native_api import GP_CAP_RESIDENT
from core.gp_native_storage import GPFreeParameters
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_STD, MEMBER_OP_CAPABILITIES,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_HOME_DEVICE, MEMBER_X_TESTED, MEMBER_ENTRY_TESTS, MEMBER_FAMILY_QUERY, MEMBER_NO_RESIDENT,
)
from core.member_abi import MEMBER_REFS_LENT
from core.member_families import MEMBER_FAMILY_GP, MEMBER_OPERATION_COUNT
from core.member_notices import member_notices_take
from gaussian_process.gp_member import gp_member_v2
from bindings.device_route_boundary_door import DeviceRouteOwner

comptime _GPR = "mojolearn GaussianProcessRegressor"
comptime _B_X = MEMBER_BLOCK_FAMILY
comptime _B_Y = MEMBER_BLOCK_FAMILY + 1
comptime _B_L = MEMBER_BLOCK_FAMILY + 2
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 3
comptime _B_KPARAMS = MEMBER_BLOCK_FAMILY + 4
comptime _B_KSCALES = MEMBER_BLOCK_FAMILY + 5
comptime _B_THETA = MEMBER_BLOCK_FAMILY + 6
comptime _B_VALUES = MEMBER_BLOCK_FAMILY + 7
comptime _B_RUNS = MEMBER_BLOCK_FAMILY + 8
comptime _SCALARS = 16
# gaussian_process/gp_member.mojo THE FAMILY QUERIES (MEMBER_FAMILY_QUERY, call.block).
comptime _Q_COVARIANCE = 1
comptime _Q_SAMPLE = 2
comptime _Q_LML = 3


def _gpr_released(member: MemberRef, operation: Int, mut call: MemberCall) raises:
    """RUN of one member operation with the GIL released, in a function of its own (THE SAFETY RULES
    obligation 1 and its doubt 1, bindings/member_held_view_door.mojo; w7 round 3 safety, lane R3-SVM): the
    caller's Python-holding locals (the hold view and its keeper, X's owners, the result) stay alive across
    this call on every path, the raise edge included, so none is destroyed (a Py_DECREF) inside the window."""
    with GILReleased(Python()):
        _ = member_call(member, operation, call)


def gpr_member_words(kernel: PythonObject, alpha: Float64, normalize: Bool, optimizer: PythonObject,
    restarts: Int, seed_source: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The regressor member's NEW words (gaussian_process/gp_member.mojo):
    the header, then `kernel`'s postfix table and its free hyperparameters'
    targets and bounds (`gp_kernel_arrays`, `gp_free`: the same admission and
    refusals). Word 7 (the normalization direct word) is the route's."""
    var b_mod = builtin_types()
    var packed = gp_kernel_arrays(kernel, context)
    var free = GPFreeParameters()
    gp_free(kernel, free, context)
    ref storage = packed.downcast_value_ptr[GPPackedKernel]()[].storage
    var nodes = len(storage.kinds)
    var scale_words = storage.scale_count
    # Node targets: 0 fixed, 1 a free parameter, 2 free length scales
    # (`gp_replace`'s walk). Every layout the door fits maps one to one onto
    # the packed table (lane mf-img3): a "leaf" is one packed node and one
    # free flag; a "pair" is its two subtrees' nodes then one operator node
    # with a fixed flag; a "nodes" layout (a loaded kernel) is its saved
    # postfix nodes, each with a fixed flag.
    var targets = List[Int]()
    var taken = 0
    for i in range(nodes):  # driver-loop: over the kernel's postfix nodes
        var target = 0
        if free.flags[i] != 0:
            target = 2 if storage.lengths[i] > 0 else 1
            taken += Int(storage.lengths[i]) if target == 2 else 1
        targets.append(target)
    if len(free.flags) != nodes or taken != len(free.values):
        # Not reachable from a connected layout (above): the two walks disagree only through a defect.
        raise Error("RuntimeError: mojolearn: the GP kernel's free hyperparameters do not match its packed nodes")
    var optimize = optimizer is not None and len(free.values) > 0
    var bits = gp_seed_word(family_call(b_mod[].t_int, PythonObject(0) if seed_source is None else seed_source))
    var words = List[Float64](length=12, fill=0.0)
    words[0] = 0.0
    words[1] = alpha
    words[2] = 1.0 if normalize else 0.0
    words[3] = 1.0 if optimize else 0.0
    words[4] = Float64(restarts)
    words[5] = Float64(Int(bits & UInt64(0xFFFFFFFF)))
    words[6] = Float64(Int(bits >> 32))
    words[8] = Float64(nodes)
    words[9] = Float64(scale_words)
    words[10] = Float64(len(free.values))
    words[11] = Float64(len(free.bounds))
    for i in range(nodes):  # driver-loop: kernel node kinds
        words.append(Float64(Int(storage.kinds[i])))
    for i in range(nodes):  # driver-loop: kernel node parameters
        words.append(Float64(storage.parameters[i]))
    for i in range(nodes):  # driver-loop: kernel node length-scale counts
        words.append(Float64(Int(storage.lengths[i])))
    for i in range(scale_words):  # driver-loop: kernel length scales
        words.append(Float64(storage.scales[i]))
    for i in range(nodes):  # driver-loop: kernel node targets
        words.append(Float64(targets[i]))
    for i in range(len(free.bounds)):  # driver-loop: free-value bounds
        words.append(Float64(free.bounds[i]))
    _ = packed^
    _ = free^
    return words^


def gp_member_route_of(ext: PythonObject, pins: PythonObject) raises -> DeviceRoute:
    """The member route of a checked GP binding `ext` (a module or the
    estimator's route owner): its device and vendor, and the entry
    `GPConnection` resolved (its table read and key check ran there) with its
    tier and capability word. Appends `ext` and its image to `pins`."""
    var connection = GPConnection(ext)
    var route = DeviceRoute(DEVICE_CPU)
    if gp_route_is_owner(ext):
        var held = ext.downcast_value_ptr[DeviceRouteOwner]()
        route = DeviceRoute(held[].route.device)
        route.vendor = held[].route.vendor
    else:
        var vendor = gp_entry_key(ext).vendor
        route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
        route.vendor = vendor
    route.mode = connection.native.mode
    route.entry = connection.native.entry
    route.flags = connection.native.capabilities
    _ = py_call(pins.append, ext)
    _ = py_call(pins.append, connection.image)
    return route


def gp_member_own(route: DeviceRoute) raises -> MemberRef:
    """The GP member entry of `route`: this door's own compiled `gp_member_v2`, with the capability mask its probe
    answers for `route` (the probe `member_resolve_family` made), once per plan.

    AUDIT-PYE (2026-12-05), the shape of 295f692cac (GaussianMixture): the process table's GP member for (mode,
    vendor 0) is published only by the fitting host image `_mojolearn_gp_host`; the inference image
    `_mojolearn_gp_infer_host` (mojolearn.host_model's binding for a saved GaussianProcessRegressor or Classifier)
    publishes none, and a second CPU publisher would abort the process (27e59a3845). So a saved GP queried with only
    the inference image loaded found no member and every query refused. The member is image-agnostic: its work goes
    through `route.entry` (the binding's own GP entry, `gp_member_route_of`) and its states, arena stores and scope
    records live in the process-wide named slots (`MojolearnGpMemberStoreV2`, core/arena_cache_run.mojo's
    `MojolearnArena*V1`), which every compiled copy shares and whose layout word stops a mixed build."""
    var member = MemberRef(EntryRef(gp_member_v2, entry_ref_word(route.mode, route.vendor, MEMBER_OPERATION_COUNT)), 0)
    var probe = MemberCall(route)
    member.capabilities = member_call(member, MEMBER_OP_CAPABILITIES, probe)
    return member


def gpr_member_route(model: PythonObject, binding: PythonObject, normalize: Bool, context: PythonObject,
    mut words: List[Float64], pins: PythonObject) raises -> DeviceRoute:
    """The regressor's route: `_gpr_ext` (the binding and mode check), the GP
    provider entry `GPConnection` resolved with its capability word in
    `route.flags`, and, for normalize_y, the scaler and program provider
    entries (as `_gpr_normalize` built them) in route slots two and three, its
    direct word into `words[7]`. Appends the Python owners to keep to `pins`
    (a list). `binding` is a module or the estimator's route owner."""
    var ext = _gpr_ext(model, binding, context)
    var route = gp_member_route_of(ext, pins)
    if normalize:
        var nk = gp_keys()
        var scaler_context = py_item(context, nk[].k_family_gp_scaler)[1]
        classical_connect_numpy(scaler_context)
        var mode = gp_numeric_mode_used(ext, context)
        var norm = GPNormalizationConnection(py_item(scaler_context, nk[].k_scaler_bindings)[mode],
            1 if String(mode) == "identical" else 0)
        words[7] = 1.0 if norm.direct else 0.0
        route.second = EntryRef(norm.scaler.entry, 0)
        route.third = EntryRef(norm.program.entry, 0)
        route.has_second = True
        route.has_third = True
        _ = py_call(pins.append, norm.scaler_provider)
        _ = py_call(pins.append, norm.program_provider)
    return route


def gpr_member_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, with_y: Bool,
    query: Bool = False, strict_ridge: Bool = True) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes in `fields`
    (X_train_, L_, alpha_, the fitted kernel `kernel_`; `with_y`: y_train_
    too, which log_marginal_likelihood reads; the ridge used `_alpha`). The
    caller frees it (`member_free`). `query` (the public queries' hold miss,
    `_gpr_hold`; wave 6 lane ANB): `nb_`, which no old query read, is an export
    word only (0 when not an integer), and `_alpha` is read as
    `_gpr_ridge_word(strict_ridge)`. The META import keeps both strict."""
    var x_lent = PythonObject(None)
    var y_lent = PythonObject(None)
    return _gpr_state(fields, context, plan, with_y, query, strict_ridge, False, x_lent, y_lent)


def gp_lendable(value: PythonObject, context: PythonObject) raises -> Bool:
    """A fitted field the hold's import may LEND to the state (lane SAVE-F, w7b F4): an exact mojolearn Array
    that is no held owner's view (`_pin` None: a loaded, unpickled or cast Array; a previous state's view stays
    copied, so its owner is not kept alive under the new one)."""
    return classical_is_array(value, context) and value._pin is None


def gp_prior_readonly(fields: PythonObject, key: PythonObject, fit: Bool, context: PythonObject) raises -> Bool:
    """The read-only flag the hold's import re-point keeps (lane R2-SAVE, round 2): True when `fit` is False and
    the field `key` it replaces is a mojolearn Array marked read-only. Failure-free read of one field, per miss."""
    if fit:
        return False
    var prior = py_get(fields, key, PythonObject(None))
    # the native slot by identity (`fitted_frozen_any`), never `bool()` of a stored object (lane TFIX3-B)
    return classical_is_array(prior, context) and fitted_frozen_any(prior)


def _gpr_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, with_y: Bool, query: Bool,
    strict_ridge: Bool, lend: Bool, mut x_lent: PythonObject, mut y_lent: PythonObject) raises -> Int:
    """`gpr_member_state`. `lend` (the queries' hold miss, lane SAVE-F, w7b F4): the admitted X_train_ and
    y_train_ (`gp_lendable`) are LENT to the state (IMPORT with MEMBER_REFS_LENT: no copy, as the fit lends
    its X and targets) and returned in `x_lent` / `y_lent` for the caller's held owner to pin for the
    state's life; the old queries read them by address on every call. L_ and alpha_ are copied (the state
    owns them, as after a fit)."""
    classical_connect_numpy(context)
    var nk = gp_keys()
    var xt = gp_f32(fields, nk[].k_X_train_, "X_train_", 2, context)
    var lf = gp_f32(fields, nk[].k_L_, "L_", -1, context)
    var dual = gp_f32(fields, nk[].k_alpha_, "alpha_", -1, context)
    var n = Int(py=xt.shape[0])
    var d = Int(py=xt.shape[1])
    if Int(py=lf.size) != n * n or Int(py=dual.size) != n:
        raise Error("ValueError: " + String(_GPR) + ": the fitted L_ and alpha_ do not match X_train_")
    var yt = PythonObject(None)
    if with_y and py_contains(fields, nk[].k_y_train_):
        yt = gp_f32(fields, nk[].k_y_train_, "y_train_", 1, context)
        if Int(py=yt.size) != n:
            raise Error("ValueError: " + String(_GPR) + ": the fitted y_train_ does not match X_train_")
    var packed = gp_kernel_arrays(gp_model_kernel(fields), context)
    ref storage = packed.downcast_value_ptr[GPPackedKernel]()[].storage
    var b_mod = builtin_types()
    var normalize = Bool(py=py_call(b_mod[].t_bool, py_get(fields, nk[].k_normalize_y_, PythonObject(False))))
    var scalars = List[Float64](length=_SCALARS, fill=0.0)
    scalars[1] = Float64(n)
    scalars[2] = Float64(d)
    scalars[3] = Float64(Int(py=py_item(fields, nk[].k_info_)))
    if query:
        try:
            scalars[4] = Float64(Int(py=py_get(fields, nk[].k_nb_, PythonObject(0))))
        except:
            scalars[4] = 0.0
    else:
        scalars[4] = Float64(Int(py=py_get(fields, nk[].k_nb_, PythonObject(0))))
    scalars[8] = Float64(py=py_item(fields, nk[].k__y_train_mean)) if normalize else 0.0
    scalars[9] = Float64(py=py_item(fields, nk[].k__y_train_std)) if normalize else 1.0
    scalars[10] = 1.0 if normalize else 0.0
    # The ridge the fit used (`_gpr_fit` left `_alpha` at it): what
    # log_marginal_likelihood(theta) refactors with.
    if query:
        scalars[11] = _gpr_ridge_word(fields, strict_ridge)
    else:
        var ridge = py_get(fields, nk[].k__alpha, PythonObject(None))
        scalars[11] = Float64(py=ridge) if ridge is not None else 0.0
    scalars[15] = Float64(len(storage.kinds))
    var lend_x = lend and n * d > 0 and gp_lendable(xt, context)
    var lend_y = lend and yt is not None and n > 0 and gp_lendable(yt, context)
    var call = member_new(plan)
    try:
        call.flags = 0
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, _SCALARS, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_X
        call.x = MemberMatrix(Int(py=classical_address(xt)), n, d)
        call.flags = MEMBER_REFS_LENT if lend_x else 0
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if yt is not None:
            call.block = _B_Y
            call.x = MemberMatrix(Int(py=classical_address(yt)), 1, n)
            call.flags = MEMBER_REFS_LENT if lend_y else 0
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.flags = 0
        if lend_x:
            x_lent = xt
        if lend_y:
            y_lent = yt
        call.block = _B_L
        call.x = MemberMatrix(Int(py=classical_address(lf)), n, n)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_DUAL
        call.x = MemberMatrix(Int(py=classical_address(dual)), 1, n)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_KPARAMS
        call.x = MemberMatrix(Int(storage.parameters.unsafe_ptr()), 1, len(storage.parameters))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_KSCALES
        call.x = MemberMatrix(Int(storage.scales.unsafe_ptr()), 1, len(storage.scales))
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = xt^
    _ = yt^
    _ = lf^
    _ = dual^
    _ = packed^
    _ = len(scalars)
    return call.state


def _gpr_plan(model: PythonObject, binding: PythonObject, context: PythonObject, var words: List[Float64],
    normalize: Bool, mut route_pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the plan its held state
    was made with (a refit resolves nothing; `route_pins` are that owner's
    first pin) when it has the slots this fit needs, else resolved ONCE
    here; `words` are this NEW's."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, context)
    if prior.published and (not normalize or prior.plan.route.has_second):
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        route_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
        if normalize:
            words[7] = plan.params[7]
    else:
        var pins = Python.list()
        plan.family = MEMBER_FAMILY_GP
        plan.kind = 0
        plan.route = gpr_member_route(model, binding, normalize, context, words, pins)
        plan.member = gp_member_own(plan.route)
        route_pins = pins
    plan.params = words^
    return plan^


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def gp_kernel_key(mut keys: List[Int], kernel: PythonObject) raises:
    """The fitted kernel object's key in THE OBJECT FORM (bindings/member_held_view_door.mojo): address 0 on both
    sides and its identity (case (b): the owner pins it, so its identity is never another kernel's while held);
    a user's replacement of `kernel_` is another key."""
    member_held_key(keys, kernel, 0)


def gp_hold_key_keep(owner: PythonObject, var keys: List[Int], kernel: PythonObject, pins: PythonObject,
    var words: List[Float64]) raises:
    """STEP 2 of THE OBJECT FORM for a GP held owner once the fitted fields
    are published: `keys` (the published arrays' address and identity pairs,
    `member_held_key`) and the fitted `kernel`'s key after them, the fitted
    scalar `words` the queries read, and `pins` (the owner's pins with
    `kernel` as their last entry; the route pins stay entry 0). Once per fit
    or import, never per query."""
    gp_kernel_key(keys, kernel)
    member_held_view_identify(owner, keys, List[Int]())
    var native = owner.downcast_value_ptr[MemberHeldOwner]()
    native[].words = words^
    native[].pins = pins


def _gpr_ridge_word(fields: PythonObject, strict: Bool) raises -> Float64:
    """The ridge `_alpha` as a held word: 0.0 when absent. `strict`
    (log_marginal_likelihood(theta), which the old door refactored with it:
    f2ed0dbf1e bindings/gp_regressor_native_door.mojo `_gpr_lml_grad` :231):
    float(_alpha), its refusal as before. Otherwise (predict, predict's
    covariance, sample_y: the old queries never read `_alpha`; wave 6 lane
    ANB) NaN when it is not a number: no refusal, and the hold's word compare
    takes NaN as equal to NaN, so the query keeps hitting; an lml(theta) whose
    strict read gives a NaN number computes with that same NaN, as the old."""
    var nk = gp_keys()
    var ridge = py_get(fields, nk[].k__alpha, PythonObject(None))
    if ridge is None:
        return 0.0
    if strict:
        return Float64(py=ridge)
    try:
        return Float64(py=ridge)
    except:
        var nan = Float64(0.0)
        return nan / nan


def _gpr_key_words(fields: PythonObject, strict_ridge: Bool = True) raises -> List[Float64]:
    """The fitted scalars the old door read on its queries, as held words:
    info_, normalize_y_, _y_train_mean / _y_train_std (read only when
    normalize_y_ is set, as the old `_gpr_normalization`), and the ridge
    `_alpha` log_marginal_likelihood(theta) refactors with (`_gpr_ridge_word`,
    lenient unless `strict_ridge`). A user's change of any of them is a hold
    miss: the next query imports once."""
    var nk = gp_keys()
    var b_mod = builtin_types()
    var normalize = Bool(py=py_call(b_mod[].t_bool, py_get(fields, nk[].k_normalize_y_, PythonObject(False))))
    var words: List[Float64] = [
        Float64(Int(py=py_item(fields, nk[].k_info_))),
        Float64(1.0 if normalize else 0.0),
        Float64(py=py_item(fields, nk[].k__y_train_mean)) if normalize else 0.0,
        Float64(py=py_item(fields, nk[].k__y_train_std)) if normalize else 1.0,
        _gpr_ridge_word(fields, strict_ridge),
    ]
    return words^


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _f64_words(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> List[Float64]:
    var view = _export(plan, call, block)
    var count = view.rows * view.cols
    var words = List[Float64](length=count, fill=0.0)
    var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)
    for i in range(count):  # driver-loop: over one small float64 block (theta, values, runs)
        words[i] = source[i]
    return words^



def gp_query_freeze(mirrors: List[PythonObject]) raises -> Bool:
    """THE READ-ONLY RULE of the old GP doors (f2ed0dbf1e bindings/gp_resident_boundary_unpack.mojo
    `gp_resident_lease`), at a resident query, before the member uploads: when EVERY fitted array the device copy
    is taken of is an exact mojolearn Array owning its words, all are frozen (`fitted_freeze_any`: the `_readonly`
    flag, which the Array's `__array_interface__` and `__buffer__` both honour, so a NumPy view made later is
    read-only on every Python version) and True comes back: the member keeps its lease. Otherwise nothing is frozen
    and False comes back: the caller sets MEMBER_NO_RESIDENT and the member uploads for this call alone (lease 0), as
    the old door did. Once frozen: two slot reads per array per call (the old door compared its lease's
    identities). Audit lane AMISC (wave 6): replaced `_freeze_view` at PACK, which froze at fit, before any
    query."""
    for i in range(len(mirrors)):  # driver-loop: over the fitted arrays of the device copy (3; GPC 1 + 4 per member)
        if not fitted_owns_store_any(mirrors[i]):
            return False
    for i in range(len(mirrors)):  # driver-loop: over the same arrays
        # The flag is read as the native slot by identity (admitted above), never `bool()` of what a caller stored
        # there; anything but True is replaced through `fitted_freeze_any`, which admits the old flag's owner
        # first (f2ed0dbf1e `_fitted_mark`), as the old lease did (lane TFIX3-B: 4119d7fdd9 ran its `__bool__`).
        if not fitted_frozen_slot(mirrors[i]):
            _ = fitted_freeze_any(mirrors[i])
    return True


def _gpr_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, binding: PythonObject,
    plan: MemberPlan, state: Int, route_pins: PythonObject, x_keep: PythonObject, y_keep: PythonObject,
    fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write; pins: the route's, and `x_keep` / `y_keep`, the admitted arrays the
    state borrows as X_train_ / y_train_) and point X_train_, y_train_, L_ and
    alpha_ at its blocks (`x_keep` / `y_keep` themselves when given); `fit`:
    the fitted scalars, `kernel_` and `optimizer_runs_` too, in `_gpr_fit`'s
    order. Returns the owner."""
    var nk = gp_keys()
    var call = MemberCall(plan.route, state)
    var views = List[Int]()
    var n = 0
    var d = 0
    var info = 0
    var nb = 0
    var logdet = 0.0
    var ydotalpha = 0.0
    var lml = 0.0
    var y_mean = 0.0
    var y_std = 1.0
    var normalize = False
    var alpha_used = 0.0
    var optimized = False
    var values = List[Float64]()
    var theta = List[Float64]()
    var runs = List[Float64]()
    try:
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_export(plan, call, MEMBER_BLOCK_SCALARS).data)
        n = Int(s[1])
        d = Int(s[2])
        info = Int(s[3])
        nb = Int(s[4])
        logdet = s[5]
        ydotalpha = s[6]
        lml = s[7]
        y_mean = s[8]
        y_std = s[9]
        normalize = s[10] != 0.0
        alpha_used = s[11]
        optimized = s[12] != 0.0
        views.append(_export(plan, call, _B_X).data)
        var y_view = _export(plan, call, _B_Y)
        views.append(y_view.data if y_view.data != 0 else -1)
        views.append(_export(plan, call, _B_L).data)
        views.append(_export(plan, call, _B_DUAL).data)
        if fit and optimized:
            values = _f64_words(plan, call, _B_VALUES)
            theta = _f64_words(plan, call, _B_THETA)
            runs = _f64_words(plan, call, _B_RUNS)
    except error:
        member_free(plan, call)
        raise error^
    var addresses = views^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then the keys (data
    # address and identity of X_train_ (the view, or the admission's own copy the owner pins), y_train_ (the
    # view, the admitted targets the owner pins, or None at -1), L_ and alpha_ (views), then the kernel's).
    var owner = member_held_object_keep(model, binding, context, Python.tuple(route_pins, x_keep, y_keep), plan,
        state, List[Float64]())
    # mojolearn Arrays, with or without NumPy, as the old door published them (`family_array`, the admission's
    # owned copies); writable until a resident query freezes them (`gp_query_freeze`). Audit lane AMISC (wave 6):
    # these were `member_view_array` (a NumPy ndarray when NumPy is connected) frozen here at PACK.
    # The hold's import (`fit` False; lane R2-SAVE, round 2): each re-pointed view keeps the read-only flag of the
    # field it replaces (an unpickled model whose resident query froze them holds read-only Arrays, which the
    # old queries read as they were on every route); a fit publishes them writable.
    var xt = x_keep if x_keep is not None else member_view_native_array(owner, addresses[0], n, d, "<f4", context,
        gp_prior_readonly(fields, nk[].k_X_train_, fit, context))
    var yt = y_keep
    if yt is None and addresses[1] > 0:
        yt = member_view_native_array(owner, addresses[1], n, 0, "<f4", context,
            gp_prior_readonly(fields, nk[].k_y_train_, fit, context))
    var lf = member_view_native_array(owner, addresses[2], n, n, "<f4", context,
        gp_prior_readonly(fields, nk[].k_L_, fit, context))
    var dual = member_view_native_array(owner, addresses[3], n, 0, "<f4", context,
        gp_prior_readonly(fields, nk[].k_alpha_, fit, context))
    var keys = List[Int](capacity=10)
    member_held_key(keys, xt, addresses[0])
    member_held_key(keys, yt, addresses[1])
    member_held_key(keys, lf, addresses[2])
    member_held_key(keys, dual, addresses[3])
    if not fit:
        py_setitem(fields, nk[].k_X_train_, xt)
        if yt is not None:
            py_setitem(fields, nk[].k_y_train_, yt)
        py_setitem(fields, nk[].k_L_, lf)
        py_setitem(fields, nk[].k_alpha_, dual)
        var imported = gp_model_kernel(fields)
        gp_hold_key_keep(owner, keys^, imported, Python.tuple(route_pins, x_keep, y_keep, imported),
                         _gpr_key_words(fields))
        return owner
    # `_gpr_fit`'s ridge retries: the private `_alpha` left at the ridge used.
    if alpha_used > Float64(py=py_item(fields, nk[].k__alpha)):
        py_setitem(fields, nk[].k__alpha, PythonObject(alpha_used))
    var kernel_fit = py_item(fields, nk[].k__kernel)
    var runs_out = Python.list()
    if optimized:
        var b_mod = builtin_types()
        var stops = py_item(context, nk[].k_family_gp_opt_stops)
        if py_type(stops) is not b_mod[].t_tuple and py_type(stops) is not b_mod[].t_list:
            raise Error("TypeError: native GP optimizer stop metadata requires an exact sequence")
        for run in range(len(runs) // 4):  # driver-loop: pack public optimizer restart records
            _ = py_call(runs_out.append, Python.tuple(PythonObject(Int(runs[run * 4])),
                PythonObject(Int(runs[run * 4 + 1])), stops[Int(runs[run * 4 + 2])],
                PythonObject(-runs[run * 4 + 3])))
        kernel_fit = gp_with_free_values(kernel_fit, values, theta, context)
    py_setitem(fields, nk[].k_optimizer_runs_, runs_out)
    py_setitem(fields, nk[].k_X_train_, xt)
    py_setitem(fields, nk[].k_y_train_, yt)
    py_setitem(fields, nk[].k__y_train_mean, PythonObject(y_mean))
    py_setitem(fields, nk[].k__y_train_std, PythonObject(y_std))
    py_setitem(fields, nk[].k_normalize_y_, PythonObject(normalize))
    py_setitem(fields, nk[].k_kernel_, kernel_fit)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    py_setitem(fields, nk[].k_L_, lf)
    py_setitem(fields, nk[].k_alpha_, dual)
    py_setitem(fields, nk[].k_info_, PythonObject(info))
    py_setitem(fields, nk[].k_nb_, PythonObject(nb))
    py_setitem(fields, nk[].k_log_marginal_likelihood_value_, PythonObject(lml))
    py_setitem(fields, nk[].k__logdet, PythonObject(logdet))
    py_setitem(fields, nk[].k__ydotalpha, PythonObject(ydotalpha))
    gp_hold_key_keep(owner, keys^, kernel_fit, Python.tuple(route_pins, x_keep, y_keep, kernel_fit),
                     _gpr_key_words(fields))
    return owner


def _gpr_public_fit(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises:
    """`GaussianProcessRegressor.fit(X, y)`; args = (binding, X, y)."""
    classical_connect_numpy(context)
    _gpr_validate(model, context)
    var fields = py_fields(model)
    # lane api-gaps-nn: packed fingerprint words under a Tanimoto-only kernel (bindings/gp_fp_words_unpack.mojo)
    var source = admit_family(gp_fp_words_source(fields, args[1], context), 2, "X", context).array
    var nk = gp_keys()
    py_setitem(fields, nk[].k_input_copied_, PythonObject(not (source is args[1])))
    var x = gp_fit_owned(source, args[1], context)
    _ = source^
    var n_rows = Int(py=x.shape[0])
    var n_cols = Int(py=x.shape[1])
    var view = classical_view(args[2], context, "y")
    var rank = Int(py=view.ndim)
    if rank != 1:
        raise Error(String(_GPR) + ": y must be 1-D, got "
                    + String(rank) + "-D shape " + family_shape_repr(view) + "; multi-target GP fits are not "
                    + "implemented (the n_targets refusal in __init__ is this same "
                    + "boundary)")
    # The admitted view goes on to the float32 cast (lane p3-svm-gp-kernel,
    # row 878): y is not viewed and converted a second time.
    var targets = admit_family_owned(admit_family(view, 1, "y", context).array, context)
    _ = view^
    if Int(py=targets.shape[0]) != n_rows:
        raise Error(String(_GPR) + ": y has " + String(Int(py=targets.shape[0]))
                    + " entries, X has " + String(n_rows) + " rows")
    var normalize = Bool(py=py_item(fields, nk[].k__normalize_y))
    var words = gpr_member_words(py_item(fields, nk[].k__kernel), Float64(py=py_item(fields, nk[].k__alpha)),
        normalize, py_item(fields, nk[].k__optimizer), Int(py=py_item(fields, nk[].k__n_restarts_optimizer)),
        py_item(fields, nk[].k__random_state), context)
    var binding = args[0]
    var route_pins = PythonObject(None)
    var plan = _gpr_plan(model, binding, context, words^, normalize, route_pins)
    var call = member_new(plan)
    call.x = MemberMatrix(Int(py=classical_address(x)), n_rows, n_cols)
    call.y = MemberMatrix(Int(py=classical_address(targets)), n_rows, 1)
    # The door's admissions above are the fit's tests (the public door's X
    # scan, its target check): the member scans nothing again.
    call.flags = MEMBER_X_TESTED
    var notices = List[Float64]()
    try:
        _gpr_released(plan.member, MEMBER_OP_FIT, call)
        lifecycle_admit_fields(fields)
        # The tenfold ridge retries' RuntimeWarnings, before anything is
        # published (the door warned inside its retry loop).
        member_notices_take(plan, call.state, notices)
        member_fit_notices_raise(notices, context)
    except error:
        member_free(plan, call)
        raise error^
    # X_train_ is the admission's own copy (gp_fit_owned), read in place by
    # the state; y_train_ the admitted targets unless normalize_y made the
    # state's own normalized words.
    _ = _gpr_pack_views(model, fields, context, binding, plan, call.state, route_pins, x,
        PythonObject(None) if normalize else targets, True)
    _ = x
    _ = targets


def _gpr_fitted(fields: PythonObject, message: String) raises:
    var nk = gp_keys()
    if not py_contains(fields, nk[].k_alpha_):
        raise Error(String(_GPR) + ": " + message)


def _gpr_hold(model: PythonObject, fields: PythonObject, binding: PythonObject,
    context: PythonObject, strict_ridge: Bool = True) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while X_train_, y_train_, L_
    and alpha_ are still its blocks and kernel_ and the fitted scalars the
    ones it was kept with; else (unpickle, clone, an assigned array, kernel_
    or a scalar) the fitted fields imported ONCE (`gpr_member_state`), kept, and
    the four fields re-pointed to the new state's views. `strict_ridge` False
    (predict, its covariance, sample_y; wave 6 lane ANB): `_alpha`, which those
    old queries never read, is no refusal (`_gpr_ridge_word`)."""
    var nk = gp_keys()
    var keys = List[Int](capacity=10)
    var x_train = py_get(fields, nk[].k_X_train_)
    member_held_key(keys, x_train, _field_address(x_train))
    var y_train = py_get(fields, nk[].k_y_train_)
    member_held_key(keys, y_train, _field_address(y_train))
    var lf = py_get(fields, nk[].k_L_)
    member_held_key(keys, lf, _field_address(lf))
    var dual = py_get(fields, nk[].k_alpha_)
    member_held_key(keys, dual, _field_address(dual))
    # The fitted kernel's identity and the fitted scalars (the old door read
    # them on every query): a user's replacement is a miss, imported once.
    gp_kernel_key(keys, gp_model_kernel(fields))
    var held = member_held_object_view(model, binding, context, keys, _gpr_key_words(fields, strict_ridge))
    if held.published:
        return held^
    var b_mod = builtin_types()
    var normalize = Bool(py=py_call(b_mod[].t_bool, py_get(fields, nk[].k_normalize_y_, PythonObject(False))))
    var words = gpr_member_words(gp_model_kernel(fields), _gpr_ridge_word(fields, strict_ridge),
        normalize, PythonObject(None), 0, PythonObject(None), context)
    var route_pins = PythonObject(None)
    var plan = _gpr_plan(model, binding, context, words^, False, route_pins)
    # X_train_ and y_train_ are LENT to the state (lane SAVE-F, w7b F4: no copy of the arrays the old queries
    # read by address on every call), as the fit lends its X and targets: `_gpr_pack_views` keeps them as
    # those Arrays (`x_keep` / `y_keep`), keyed on them, and its owner pins them. Not lendable: copied and
    # re-pointed to views, as before.
    var x_lent = PythonObject(None)
    var y_lent = PythonObject(None)
    var state = _gpr_state(fields, context, plan, True, True, strict_ridge, True, x_lent, y_lent)
    var owner = _gpr_pack_views(model, fields, context, binding, plan, state, route_pins, x_lent, y_lent, False)
    # THE MISS RELEASE (lane audit-t2misc, 2026-12-06; the GP twin of AUDIT-T2NEIGH's ALS `_refit_release_device`):
    # this call's public door admitted the fields BEFORE this import and recorded them (`gp_state_remember`: its key
    # pins every field's value), so the record still held the replaced state's views (X_train_, L_, y_train_) and
    # through their `_pin` its owner, and that state's device lease stayed open beside the new one until the next
    # call (test_gp_svm_resident_lifecycle GPR/GPC: live2 + 1). The fields were just re-pointed, so the record can
    # never hit again: it is dropped here, once per import. The next call admits in full and records the new views,
    # as it already did on the key miss. A hit pays nothing.
    gp_state_forget(model)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _gpr_query(fields: PythonObject, source: PythonObject, context: PythonObject,
               entry_tests: Bool = False) raises -> GpQuery:
    """`as_f32_c(X, ndim=2, name="X")` with the fitted feature count, as a
    GpQuery (bindings/gp_query_x_door.mojo; lane a7a): `entry_tests` (the
    resident predict, which returns the query's status words) keeps a
    cross-validation fold on the device. A caller whose entry returns no
    status word calls gp_query_scan."""
    # The public door already admitted this X as C-order float32 and
    # registered it (bindings/gp_svm_records.mojo): no second snapshot.
    var q = gp_query(gp_fp_words_source(fields, source, context), "GaussianProcessRegressor", context, entry_tests)
    var nk = gp_keys()
    var fitted = Int(py=py_item(fields, nk[].k_n_features_in_))
    if q.cols != fitted:
        raise Error(String(_GPR) + ": X has " + String(q.cols) + " "
                    + "features, fit saw " + String(fitted))
    return q^


def _gpr_query_x(mut call: MemberCall, gq: GpQuery) raises:
    """The query as the member reads it: the host words, or a DeviceRows fold
    (`x` the base store, `row_index` the fold's index store; the resident
    entry gathers and tests it, MEMBER_ENTRY_TESTS)."""
    if gq.store.active():
        var base = MemberMatrix(gq.store.base_id, gq.store.base_rows, gq.cols)
        base.home = MEMBER_HOME_DEVICE
        var index = MemberMatrix(gq.store.index_id, gq.rows, 1, MEMBER_I64)
        index.home = MEMBER_HOME_DEVICE
        call.x = base
        call.row_index = index
        call.flags |= MEMBER_ENTRY_TESTS
    else:
        call.x = MemberMatrix(Int(py=classical_address(gq.q)), gq.rows, gq.cols)


def _gpr_predict_result(model: PythonObject, fields: PythonObject,
                        binding: PythonObject, source: PythonObject, return_std: Bool,
                        private_mean: Bool, context: PythonObject) raises -> GPRPredictionRoom:
    """One query of the held state; score can retain its mean in native storage."""
    _gpr_fitted(fields, "call fit() first (the unfitted-prior arm of sklearn's predict is not implemented)")
    var held = _gpr_hold(model, fields, binding, context, strict_ridge=False)
    var resident = (held.plan.route.flags & GP_CAP_RESIDENT) == GP_CAP_RESIDENT
    var gq = _gpr_query(fields, source, context, resident)
    var n_star = gq.rows
    var mean = GPRPredictionRoom(n_star, private_mean, context)
    # The std and clamp outputs exist only for return_std (lane
    # p3-svm-gp-kernel, row 628).
    var std = PythonObject(None)
    var clamped = PythonObject(None)
    if return_std:
        std = family_array(Python.tuple(n_star), "<f4", context)
        clamped = family_array(Python.tuple(n_star), "<i4", context)
    if not resident:
        # These entries return no status word: the query is tested here.
        gp_query_scan(gq, "GaussianProcessRegressor", context)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = MEMBER_X_TESTED
    if resident:
        # the old door's lease mirrors, in its order: X_train_, alpha_, L_ (frozen, or the per-call upload)
        var nk = gp_keys()
        var mirrors = List[PythonObject](capacity=3)
        mirrors.append(py_get(fields, nk[].k_X_train_))
        mirrors.append(py_get(fields, nk[].k_alpha_))
        mirrors.append(py_get(fields, nk[].k_L_))
        if not gp_query_freeze(mirrors):
            call.flags |= MEMBER_NO_RESIDENT
    _gpr_query_x(call, gq)
    if return_std:
        call.dst = MemberMatrix(Int(py=classical_address(std)), n_star, 1)
        call.y = MemberMatrix(mean.mean_address(), n_star, 1)
        call.weights = MemberMatrix(Int(py=classical_address(clamped)), n_star, 1, MEMBER_I32)
        _gpr_released(held.plan.member, MEMBER_OP_PREDICT_STD, call)
    else:
        call.dst = MemberMatrix(mean.mean_address(), n_star, 1)
        _gpr_released(held.plan.member, MEMBER_OP_PREDICT, call)
    lifecycle_admit_fields(fields)
    # The held state and the query outlive RUN.
    _ = held.keeper
    _ = gq^
    if return_std:
        var nk = gp_keys()
        py_setitem(fields, nk[].k_clamped_, clamped)
        py_setitem(fields, nk[].k_n_clamped_, PythonObject(Int(call.value)))
        mean.stddev = std
    return mean^


def _gpr_predict(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`predict(X, return_std, return_cov)`; args = (binding, X, return_std, return_cov)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var return_std = read_bool(args[2])
    var return_cov = read_bool(args[3])
    if return_cov and return_std:
        raise Error("RuntimeError: " + String(_GPR) + ": at most one of return_std "
                    + "or return_cov can be requested (scikit-learn's rule)")
    if return_cov:
        return _gpr_predict_cov(model, args, context)
    var result = _gpr_predict_result(model, fields, args[0], args[1], return_std, False, context)
    if return_std:
        return Python.tuple(result.mean, result.stddev)
    return result.mean


def _gpr_predict_cov(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`predict(X, return_cov=True)`: (mean, cov), the member's COVARIANCE query."""
    var fields = py_fields(model)
    _gpr_fitted(fields, "call fit() first (the unfitted-prior arm of sklearn's predict is not implemented)")
    # This entry returns no status word: the query is tested here (lane a7a).
    var gq = _gpr_query(fields, args[1], context)
    gp_query_scan(gq, "GaussianProcessRegressor", context)
    var n_star = gq.rows
    var held = _gpr_hold(model, fields, args[0], context, strict_ridge=False)
    # n_star >= 1 (as_f32_c refuses an empty X), so max(n, 1) is n.
    var mean = family_array(Python.tuple(n_star), "<f4", context)
    var cov = family_array(Python.tuple(n_star, n_star), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(gq.q)), n_star, gq.cols)
    call.dst = MemberMatrix(Int(py=classical_address(cov)), n_star, n_star)
    call.y = MemberMatrix(Int(py=classical_address(mean)), n_star, 1)
    call.block = _Q_COVARIANCE
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_X_TESTED
    _gpr_released(held.plan.member, MEMBER_OP_PREDICT, call)
    lifecycle_admit_fields(fields)
    _ = held.keeper
    _ = gq^
    return Python.tuple(mean, cov)


def _gpr_sample_y(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`sample_y(X, n_samples, random_state)`; args = (binding, X, n_samples, random_state)."""
    classical_connect_numpy(context)
    var bt = builtin_types()
    var fields = py_fields(model)
    _gpr_fitted(fields, "call fit() first (sampling the unfitted prior is not implemented)")
    if not _is_integral(args[2], context):
        raise Error("TypeError: " + String(_GPR) + ": n_samples must be an int")
    var seed = args[3]
    var bad = not _is_integral(seed, context)
    var nk = gp_keys()
    if not bad:
        var value = family_call(bt[].t_int, seed)
        bad = not (Bool(py=py_call(py_attr(bt[].t_int, "__ge__"), value, PythonObject(0)))
                   and Bool(py=py_call(py_attr(bt[].t_int, "__lt__"), value, py_item(context, nk[].k_family_gp_seed_bound))))
    if bad:
        raise Error(String(_GPR) + ": sample_y needs random_state to "
                    + "be an int in [0, 2**64), got " + family_repr(seed) + "; it is the key of every "
                    + "draw (DEVIATION 2793)")
    seed = family_call(bt[].t_int, seed)
    var n = read_int_like(args[2])
    # This entry returns no status word: the query is tested here (lane a7a).
    var gq = _gpr_query(fields, args[1], context)
    gp_query_scan(gq, "GaussianProcessRegressor", context)
    var n_star = gq.rows
    var held = _gpr_hold(model, fields, args[0], context, strict_ridge=False)
    # Never a zero-length buffer: a refused n still addresses real memory
    # (the provider refuses n_samples < 1 by name).
    var whole = n_star * n >= 1
    var out = family_array(Python.tuple(n_star, n) if whole else Python.tuple(1), "<f4", context)
    var seed_bits = gp_seed_word(seed)
    var seed_words = List[Int64](length=2, fill=0)
    seed_words[0] = Int64(Int(seed_bits & UInt64(0xFFFFFFFF)))
    seed_words[1] = Int64(Int(seed_bits >> 32))
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(gq.q)), n_star, gq.cols)
    call.dst = MemberMatrix(Int(py=classical_address(out)), n_star if whole else 1, n if whole else 1)
    call.y = MemberMatrix(Int(seed_words.unsafe_ptr()), 1, 2, MEMBER_I64)
    call.classes = n
    call.block = _Q_SAMPLE
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_X_TESTED
    _gpr_released(held.plan.member, MEMBER_OP_PREDICT, call)
    lifecycle_admit_fields(fields)
    _ = held.keeper
    _ = gq^
    _ = seed_words^
    if not whole:
        raise Error("mojolearn: cannot reshape size 1 into (" + String(n_star) + ", " + String(n) + ")")
    return out


def _gpr_log_marginal_likelihood(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`log_marginal_likelihood(theta, eval_gradient, clone_kernel)`;
    args = (binding, theta, eval_gradient, clone_kernel)."""
    classical_connect_numpy(context)
    var bt = builtin_types()
    var fields = py_fields(model)
    _gpr_fitted(fields, "call fit() first")
    var eval_gradient = args[2]
    var nk = gp_keys()
    if args[1] is not None:
        if not py_contains(Python.tuple(PythonObject(True), PythonObject(False)), eval_gradient):
            raise Error("TypeError: " + String(_GPR) + ": eval_gradient must be a bool")
        var kern = py_item(fields, nk[].k_kernel_)
        var theta = _gpr_theta(args[1], context)
        var n_dims = gp_n_dims(kern, context)
        if len(theta) != n_dims:
            raise Error(String(_GPR) + ": theta has " + String(len(theta)) + " entries, "
                        + "kernel_ has " + String(n_dims) + " free hyperparameters")
        var held = _gpr_hold(model, fields, args[0], context)
        var grad = List[Float64](length=max(len(theta), 1), fill=0.0)
        var call = MemberCall(held.plan.route, held.state)
        call.x = MemberMatrix(Int(theta.unsafe_ptr()), 1, len(theta), MEMBER_F64)
        call.dst = MemberMatrix(Int(grad.unsafe_ptr()), 1, max(len(theta), 1), MEMBER_F64)
        call.block = _Q_LML
        call.flags = MEMBER_FAMILY_QUERY
        _gpr_released(held.plan.member, MEMBER_OP_PREDICT, call)
        lifecycle_admit_fields(fields)
        _ = held.keeper
        var lml = call.value
        if Bool(py=py_call(bt[].t_bool, eval_gradient)):
            var packed = Python.list()
            for i in range(len(theta)):  # driver-loop: pack the public hyperparameter gradient
                _ = py_call(packed.append, PythonObject(grad[i]))
            return Python.tuple(PythonObject(lml), packed)
        _ = theta^
        return PythonObject(lml)
    if read_bool(eval_gradient):
        raise Error(String(_GPR) + ": eval_gradient=True needs a theta, "
                    + "scikit-learn's rule (_gpr.py:582)")
    var info = Int(py=py_item(fields, nk[].k_info_))
    if info != 0:
        raise Error("RuntimeError: " + String(_GPR) + ": the factorization "
                    + "failed (info=" + String(info) + "), so the leading minor of order "
                    + String(info) + " of K + alpha*I was not positive definite and "
                    + "there is no marginal likelihood to report. For a Gaussian "
                    + "process that is a RESULT and not a bug: this kernel and "
                    + "this ridge do not describe these points. The usual causes "
                    + "are duplicate or near-duplicate training rows, a length "
                    + "scale far larger than the spread of the data, and alpha=0. "
                    + "sklearn's optimizer answers -inf here (_gpr.py:593) "
                    + "because it is comparing candidates; there is no optimizer "
                    + "in this lane (DEVIATION 1761), so this refuses instead. "
                    + "DEVIATION 1634")
    return py_item(fields, nk[].k_log_marginal_likelihood_value_)


def _gpr_score(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`score(X, y)`: R^2 from `linear_model._r2_sums`' one program (the y
    mean rounded to float32 on the device, both sums of squares binary64);
    1.0 for a constant target predicted exactly, else 0.0 when SS_tot is 0.
    args = (binding, X, y)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var pred = _gpr_predict_result(model, fields, args[0], args[1], False, True, context)
    var n = pred.rows
    var view = classical_view(args[2], context, "y")
    if Int(py=view.ndim) != 1 or Int(py=view.shape[0]) != n:
        raise Error(String(_GPR) + ": y must be 1-D with one "
                    + "entry per row of X, got shape " + family_shape_repr(view) + " against "
                    + String(n) + " predictions")
    var nk = gp_keys()
    if not py_contains(context, nk[].k_family_metrics_prog_context):
        raise Error("ImportError: mojolearn GaussianProcessRegressor.score needs the metrics owner (mojolearn._expansion_metrics)")
    # The admitted view goes on to the float32 cast (lane p3-svm-gp-kernel,
    # row 629): y is not viewed and converted a second time.
    var t = admit_family(view, 1, "y", context).array
    _ = view^
    # A CPU route resolved beside a GPU set scores on the CPU metrics image
    # its route holds; every other route and every module scores as before.
    var cpu_metrics = gp_route_cpu_metrics(args[0])
    var result = gpr_score_result(pred.score.value(), t, cpu_metrics, context)
    _ = pred
    _ = t
    return PythonObject(result)


def gp_regressor_operation(model: PythonObject, operation: Int, args: GPArgumentPins,
                           context: PythonObject) raises -> PythonObject:
    """GaussianProcessRegressor's public operations: args[0] is the resolved binding."""
    if operation == GP_OPN_FAMILY_GP_GPR_FIT:
        _gpr_public_fit(model, args, context)
        return model
    if operation == GP_OPN_FAMILY_GP_GPR_PREDICT:
        return _gpr_predict(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPR_SAMPLE_Y:
        return _gpr_sample_y(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPR_LML:
        return _gpr_log_marginal_likelihood(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPR_SCORE:
        return _gpr_score(model, args, context)
    raise Error("RuntimeError: unknown gaussian process regressor operation code " + String(operation))
