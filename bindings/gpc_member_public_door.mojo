# SPDX-License-Identifier: Apache-2.0
"""GaussianProcessClassifier's public operations over its member (MEMBER_FAMILY_GP
kind 1, gaussian_process/gp_member.mojo) with THE VIEW HOLD (lane typed-core-L2,
wave 4f; the regressor's form, providers/python/gpr_member_public_door.mojo).

  * fit: UNPACK as the old door (`gpc_validate`, the X admission, the label
    encoding, the row-count and one-class refusals, same order); NEW + FIT of a
    new member state (every binary Laplace fit, through the one-vs-rest entry
    when the provider has it, else one fit per column: the same requests);
    PACK AS VIEWS: X_train_ is the admission's own copy (borrowed, pinned),
    each `_BinaryLaplace` of `estimators_` holds views of its slice of the
    state's back-to-back y_train_, L_, pi_ and W_sr_ blocks; `_gpc_set_fitted`
    publishes them as before.
  * predict, predict_proba, latent_mean_and_variance, score: the held state
    (one record read; X_train_ and each fit's four arrays compared by
    address), else ONE import of the fitted fields and the fields re-pointed
    to the new state's views; the query X admitted as before (`_gpc_query`:
    the door's scan where its entry returns no status word, a DeviceRows fold
    kept on the device for the one-vs-rest entry); the codes decoded as before.
  * log_marginal_likelihood: the stored scalar, as before.

The fitted arrays the one-vs-rest resident entry copies to the device are
frozen read-only, as the door's resident lease froze them.

SERIAL BY NATURE: one public call drives one member operation; the provider
runs the fits and the queries on every core / the GPU.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_pack import family_array
from bindings.family_common_unpack import family_repr
from bindings.gp_argument_pins_unpack import GPArgumentPins
from bindings.gp_classifier_native_door import (
    gpc_validate, _gpc_ext, _gpc_binary_result, _gpc_set_fitted, GPCFitPublication,
)
from bindings.gp_common_native_pack import gp_f32, gp_model_kernel
from bindings.gp_common_native_unpack import gp_kernel_arrays, gp_fit_owned
from bindings.gp_fp_words_unpack import gp_fp_words_source
from bindings.gp_kernel_storage_boundary import GPPackedKernel
from bindings.gp_keys_unpack import gp_keys
from bindings.gp_labels_native_door import gp_encode_labels, gp_decode_labels, gp_decode_score_labels
from bindings.gp_native_boundary_door import gp_route_cpu_metrics
from bindings.gp_query_x_door import GpQuery, gp_query, gp_query_scan
from bindings.gp_score_boundary_door import GPCPredictionCodes
from bindings.gp_score_labels_boundary_door import gpc_score_result
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.mcls_common_unpack import mc_shape_of
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.mode_metadata_native_door import _fields
from core.operation_names_gp import (
    GP_OPN_FAMILY_GP_GPC_LML, GP_OPN_FAMILY_GP_GPC_FIT, GP_OPN_FAMILY_GP_GPC_PREDICT,
    GP_OPN_FAMILY_GP_GPC_PREDICT_PROBA, GP_OPN_FAMILY_GP_GPC_LATENT, GP_OPN_FAMILY_GP_GPC_SCORE,
)
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_fields, py_item, py_setitem
from core.device_route import DeviceRoute
from core.gp_native_api import GP_CAP_OVR, GP_CAP_RESIDENT
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_HOME_DEVICE, MEMBER_X_TESTED, MEMBER_ENTRY_TESTS, MEMBER_FAMILY_QUERY, MEMBER_NO_RESIDENT,
)
from core.member_families import MEMBER_FAMILY_GP
from core.native_label_codes import NativeLabelCodes
from bindings.gpr_member_public_door import (
    gp_member_own, gp_member_route_of, gp_query_freeze, _field_address, gp_kernel_key, gp_hold_key_keep, gp_lendable,
    gp_prior_readonly,
)
from bindings.gp_svm_gp_state_door import gp_state_forget
from core.member_abi import MEMBER_REFS_LENT

comptime _NAME = "mojolearn GaussianProcessClassifier"
comptime _GPC = "mojolearn GaussianProcessClassifier"
comptime _B_X = MEMBER_BLOCK_FAMILY
comptime _B_Y = MEMBER_BLOCK_FAMILY + 1
comptime _B_L = MEMBER_BLOCK_FAMILY + 2
comptime _B_KPARAMS = MEMBER_BLOCK_FAMILY + 4
comptime _B_KSCALES = MEMBER_BLOCK_FAMILY + 5
comptime _B_PI = MEMBER_BLOCK_FAMILY + 9
comptime _B_WSR = MEMBER_BLOCK_FAMILY + 10
comptime _B_MEMBERS = MEMBER_BLOCK_FAMILY + 11
comptime _SCALARS = 16
# gaussian_process/gp_member.mojo THE CLASSIFIER'S FAMILY QUERY.
comptime _Q_LATENT = 4


def _gpc_released(member: MemberRef, operation: Int, mut call: MemberCall) raises:
    """RUN of one member operation with the GIL released, in a function of its own (THE SAFETY RULES
    obligation 1 and its doubt 1, bindings/member_held_view_door.mojo; w7 round 3 safety, lane R3-SVM): the
    caller's Python-holding locals (the hold view and its keeper, X's owners, the result) stay alive across
    this call on every path, the raise edge included, so none is destroyed (a Py_DECREF) inside the window."""
    with GILReleased(Python()):
        _ = member_call(member, operation, call)


def gpc_member_words(kernel: PythonObject, max_iter: Int, context: PythonObject) raises -> List[Float64]:
    """The classifier member's NEW words (gaussian_process/gp_member.mojo kind
    1): the header and `kernel`'s postfix table, every node fixed (the
    kernel is used as given: optimizer=None is the only one admitted)."""
    var packed = gp_kernel_arrays(kernel, context)
    ref storage = packed.downcast_value_ptr[GPPackedKernel]()[].storage
    var nodes = len(storage.kinds)
    var scale_words = storage.scale_count
    var words = List[Float64](length=12, fill=0.0)
    words[0] = 1.0
    words[1] = Float64(max_iter)
    words[8] = Float64(nodes)
    words[9] = Float64(scale_words)
    for i in range(nodes):  # driver-loop: kernel node kinds
        words.append(Float64(Int(storage.kinds[i])))
    for i in range(nodes):  # driver-loop: kernel node parameters
        words.append(Float64(storage.parameters[i]))
    for i in range(nodes):  # driver-loop: kernel node length-scale counts
        words.append(Float64(Int(storage.lengths[i])))
    for i in range(scale_words):  # driver-loop: kernel length scales
        words.append(Float64(storage.scales[i]))
    for _ in range(nodes):  # driver-loop: kernel node targets (all fixed)
        words.append(0.0)
    _ = packed^
    return words^


def gpc_member_route(model: PythonObject, binding: PythonObject, context: PythonObject,
    pins: PythonObject) raises -> DeviceRoute:
    """The classifier's route: `_gpc_ext` (the binding and mode check) and the
    GP provider entry with its capability word. Appends the Python owners to
    keep to `pins` (a list)."""
    return gp_member_route_of(_gpc_ext(model, binding, context), pins)


def _gpc_concat(fits: PythonObject, key: PythonObject, name: String, per: Int,
                context: PythonObject) raises -> List[Float32]:
    """One fitted array of every binary fit, back to back (the member's
    import layout)."""
    var m = len(fits)
    var words = List[Float32](length=max(1, m * per), fill=Float32(0))
    for i in range(m):  # driver-loop: over the fitted binary fits
        var array = gp_f32(py_fields(fits[i]), key, name, -1, context)
        if Int(py=array.size) != per:
            raise Error("ValueError: " + String(_GPC) + ": the fitted " + name + " does not match X_train_")
        if per > 0:
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()) + 4 * i * per),
                src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(array))), count=per)
        _ = array^
    return words^


def gpc_member_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a classifier member state from a fitted
    GaussianProcessClassifier. The caller frees it (`member_free`). `query`
    (the public queries' hold miss, `_gpc_hold`; wave 6 lane ANB): each binary
    fit's log_marginal_likelihood_value_, n_iter_ and nb_, which the old
    queries never read (f2ed0dbf1e bindings/gp_classifier_native_door.mojo
    `_gpc_latent` :458-486 read y_train_, pi_, W_sr_ and L_ per fit), are
    export words only (0 when absent or not a number); before, an absent or
    non-number one refused every query. The META import keeps them strict."""
    var x_lent = PythonObject(None)
    return _gpc_state(fields, context, plan, query, False, x_lent)


def _gpc_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, query: Bool, lend: Bool,
    mut x_lent: PythonObject) raises -> Int:
    """`gpc_member_state`. `lend` (the queries' hold miss, lane SAVE-F, w7b F4): the admitted X_train_
    (`gp_lendable`) is LENT to the state (IMPORT with MEMBER_REFS_LENT: no copy, as the fit lends its X) and
    returned in `x_lent` for the caller's held owner to pin for the state's life; the old queries read it by
    address on every call. Each fit's y_train_, L_, pi_ and W_sr_ are gathered and copied, as before."""
    classical_connect_numpy(context)
    var nk = gp_keys()
    var xt = gp_f32(fields, nk[].k_X_train_, "X_train_", 2, context)
    var n = Int(py=xt.shape[0])
    var d = Int(py=xt.shape[1])
    var fits = py_item(fields, nk[].k_estimators_)
    var m = len(fits)
    var k = Int(py=py_item(fields, nk[].k_n_classes_))
    if k < 2 or m != (1 if k == 2 else k):
        raise Error("ValueError: " + String(_GPC) + ": the fitted estimators_ do not match n_classes_")
    var targets = _gpc_concat(fits, nk[].k_y_train_, "y_train_", n, context)
    var factors = _gpc_concat(fits, nk[].k_L_, "L_", n * n, context)
    var pis = _gpc_concat(fits, nk[].k_pi_, "pi_", n, context)
    var wsrs = _gpc_concat(fits, nk[].k_W_sr_, "W_sr_", n, context)
    var fit_words = List[Float64](length=3 * m, fill=0.0)
    for i in range(m):  # driver-loop: over the fitted binary fits (their scalars)
        var own = py_fields(fits[i])
        if query:
            try:
                fit_words[3 * i] = Float64(py=py_item(own, nk[].k_log_marginal_likelihood_value_))
            except:
                fit_words[3 * i] = 0.0
            try:
                fit_words[3 * i + 1] = Float64(Int(py=py_item(own, nk[].k_n_iter_)))
            except:
                fit_words[3 * i + 1] = 0.0
            try:
                fit_words[3 * i + 2] = Float64(Int(py=py_get(own, nk[].k_nb_, PythonObject(0))))
            except:
                fit_words[3 * i + 2] = 0.0
            continue
        fit_words[3 * i] = Float64(py=py_item(own, nk[].k_log_marginal_likelihood_value_))
        fit_words[3 * i + 1] = Float64(Int(py=py_item(own, nk[].k_n_iter_)))
        fit_words[3 * i + 2] = Float64(Int(py=py_get(own, nk[].k_nb_, PythonObject(0))))
    var packed = gp_kernel_arrays(gp_model_kernel(fields), context)
    ref storage = packed.downcast_value_ptr[GPPackedKernel]()[].storage
    var scalars = List[Float64](length=_SCALARS, fill=0.0)
    scalars[0] = 1.0
    scalars[1] = Float64(n)
    scalars[2] = Float64(d)
    scalars[3] = Float64(k)
    scalars[4] = Float64(m)
    scalars[5] = plan.params[1] if len(plan.params) > 1 else 0.0
    scalars[15] = Float64(len(storage.kinds))
    var lend_x = lend and n * d > 0 and gp_lendable(xt, context)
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
        call.flags = 0
        if lend_x:
            x_lent = xt
        call.block = _B_Y
        call.x = MemberMatrix(Int(targets.unsafe_ptr()), m, n)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_L
        call.x = MemberMatrix(Int(factors.unsafe_ptr()), m * n, n)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_PI
        call.x = MemberMatrix(Int(pis.unsafe_ptr()), m, n)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_WSR
        call.x = MemberMatrix(Int(wsrs.unsafe_ptr()), m, n)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_MEMBERS
        call.x = MemberMatrix(Int(fit_words.unsafe_ptr()), m, 3, MEMBER_F64)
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
    _ = packed^
    _ = len(scalars)
    _ = len(targets)
    _ = len(factors)
    _ = len(pis)
    _ = len(wsrs)
    _ = len(fit_words)
    return call.state


def _gpc_plan(model: PythonObject, binding: PythonObject, context: PythonObject, var words: List[Float64],
    mut route_pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the plan its held state
    was made with (a refit resolves nothing), else resolved ONCE here."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        route_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
    else:
        var pins = Python.list()
        plan.family = MEMBER_FAMILY_GP
        plan.kind = 1
        plan.route = gpc_member_route(model, binding, context, pins)
        plan.member = gp_member_own(plan.route)  # the door's own member entry (AUDIT-PYE: gpr door)
        route_pins = pins
    plan.params = words^
    return plan^


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _gpc_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, binding: PythonObject,
    plan: MemberPlan, state: Int, route_pins: PythonObject, x_keep: PythonObject, classes: PythonObject,
    fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write; pins: the route's and `x_keep`, the admission's copy the state
    borrows as X_train_) and point X_train_ and every binary fit's y_train_,
    L_, pi_ and W_sr_ at their slices of the state's blocks. `fit`: one new
    `_BinaryLaplace` per fit and `_gpc_set_fitted` (with `classes`), as the
    old fit; else the existing fits' fields (and the binary aliases) are
    re-pointed. Returns the owner."""
    var nk = gp_keys()
    var call = MemberCall(plan.route, state)
    var n = 0
    var d = 0
    var m = 0
    var x_address = 0
    var targets = MemberMatrix()
    var factors = MemberMatrix()
    var pis = MemberMatrix()
    var wsrs = MemberMatrix()
    var fit_words = List[Float64]()
    try:
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_export(plan, call, MEMBER_BLOCK_SCALARS).data)
        n = Int(s[1])
        d = Int(s[2])
        m = Int(s[4])
        x_address = _export(plan, call, _B_X).data
        targets = _export(plan, call, _B_Y)
        factors = _export(plan, call, _B_L)
        pis = _export(plan, call, _B_PI)
        wsrs = _export(plan, call, _B_WSR)
        var words = _export(plan, call, _B_MEMBERS)
        if (targets.rows * targets.cols != m * n or factors.rows * factors.cols != m * n * n
                or pis.rows * pis.cols != m * n or wsrs.rows * wsrs.cols != m * n
                or words.rows * words.cols != 3 * m):
            raise Error("RuntimeError: mojolearn: a Gp classifier member block has the wrong size")
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=words.data)
        fit_words = List[Float64](length=3 * m, fill=0.0)
        for i in range(3 * m):  # small-loop(three scalars per binary fit)
            fit_words[i] = w[i]
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then the keys (data
    # address and identity of X_train_ (the view, or the admission's own copy the owner pins) and of each
    # binary fit's four views of its slices, then the kernel's: `gp_hold_key_keep`).
    var owner = member_held_object_keep(model, binding, context, Python.tuple(route_pins, x_keep), plan, state,
        List[Float64]())
    # mojolearn Arrays with or without NumPy, as the old door published them; writable until a one-vs-rest
    # resident query freezes them (`_gpc_resident_flag`). Audit lane AMISC (wave 6): these were
    # `member_view_array` (an ndarray when NumPy is connected) frozen here at PACK.
    # The hold's import (`fit` False; lane R2-SAVE, round 2): each re-pointed view keeps the read-only flag of the
    # field it replaces (an unpickled model whose resident query froze them holds read-only Arrays, which the old
    # queries read as they were on every route); a fit publishes them writable.
    var xt = x_keep if x_keep is not None else member_view_native_array(owner, x_address, n, d, "<f4", context,
        gp_prior_readonly(fields, nk[].k_X_train_, fit, context))
    var keys = List[Int](capacity=2 + 8 * m + 2)
    member_held_key(keys, xt, x_address)
    var fits = GPCFitPublication(m if fit else 0)
    var existing = PythonObject(None) if fit else py_item(fields, nk[].k_estimators_)
    for i in range(m):  # driver-loop: one binary fit's four public views
        var prior = PythonObject(None) if fit else py_fields(existing[i])
        var y01 = member_view_native_array(owner, targets.data + 4 * i * n, n, 0, "<f4", context,
            gp_prior_readonly(prior, nk[].k_y_train_, fit, context))
        var lf = member_view_native_array(owner, factors.data + 4 * i * n * n, n, n, "<f4", context,
            gp_prior_readonly(prior, nk[].k_L_, fit, context))
        var pi = member_view_native_array(owner, pis.data + 4 * i * n, n, 0, "<f4", context,
            gp_prior_readonly(prior, nk[].k_pi_, fit, context))
        var wsr = member_view_native_array(owner, wsrs.data + 4 * i * n, n, 0, "<f4", context,
            gp_prior_readonly(prior, nk[].k_W_sr_, fit, context))
        member_held_key(keys, y01, targets.data + 4 * i * n)
        member_held_key(keys, lf, factors.data + 4 * i * n * n)
        member_held_key(keys, pi, pis.data + 4 * i * n)
        member_held_key(keys, wsr, wsrs.data + 4 * i * n)
        if fit:
            fits.append(_gpc_binary_result(context, y01, lf, pi, wsr, fit_words[3 * i], Int(fit_words[3 * i + 1]),
                Int(fit_words[3 * i + 2])))
        else:
            var own = prior
            py_setitem(own, nk[].k_y_train_, y01)
            py_setitem(own, nk[].k_L_, lf)
            py_setitem(own, nk[].k_pi_, pi)
            py_setitem(own, nk[].k_W_sr_, wsr)
            if m == 1:
                # The binary classifier's own aliases of its one fit.
                py_setitem(fields, nk[].k_y_train_, y01)
                py_setitem(fields, nk[].k_L_, lf)
                py_setitem(fields, nk[].k_pi_, pi)
                py_setitem(fields, nk[].k_W_sr_, wsr)
    if fit:
        _gpc_set_fitted(fields, xt, classes, fits, context)
    else:
        py_setitem(fields, nk[].k_X_train_, xt)
    # The fitted kernel's identity completes the key (no fitted scalar is
    # read by a query): a user's replacement of `kernel_` is a hold miss.
    var kernel = gp_model_kernel(fields)
    gp_hold_key_keep(owner, keys^, kernel, Python.tuple(route_pins, x_keep, kernel), List[Float64]())
    return owner


def _gpc_public_fit(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises:
    """`fit(X, y)`; args = (binding, base binding, X, y)."""
    classical_connect_numpy(context)
    gpc_validate(model, context)
    var fields = py_fields(model)
    # lane api-gaps-nn: packed fingerprint words under a Tanimoto-only kernel (bindings/gp_fp_words_unpack.mojo)
    var source = admit_family(gp_fp_words_source(fields, args[2], context), 2, "X", context).array
    var nk = gp_keys()
    py_setitem(fields, nk[].k_input_copied_, PythonObject(not (source is args[2])))
    var x = gp_fit_owned(source, args[2], context)
    _ = source^
    var n_rows = Int(py=x.shape[0])
    var n_cols = Int(py=x.shape[1])
    var encoded = gp_encode_labels(args[3], args[1], context)
    var classes = encoded.classes
    var codes = NativeLabelCodes(0)
    swap(codes, encoded.codes)
    var n_codes = codes.count()
    if n_codes != n_rows:
        raise Error(String(_NAME) + ": y has " + String(n_codes) + " entries, X has " + String(n_rows) + " rows")
    var n_classes = len(classes)
    if n_classes == 1:
        raise Error(String(_NAME) + " requires 2 or more distinct classes; got 1 class "
                    + "(only class " + family_repr(classes[0]) + " is present)")
    var words = gpc_member_words(py_item(fields, nk[].k__kernel), Int(py=py_item(fields, nk[].k__max_iter_predict)),
        context)
    var binding = args[0]
    var route_pins = PythonObject(None)
    var plan = _gpc_plan(model, binding, context, words^, route_pins)
    var call = member_new(plan)
    call.x = MemberMatrix(Int(py=classical_address(x)), n_rows, n_cols)
    call.y = MemberMatrix(codes.address(), n_rows, 1, MEMBER_I32)
    call.classes = n_classes
    # The door's admissions above are the fit's tests: no second scan.
    call.flags = MEMBER_X_TESTED
    try:
        _gpc_released(plan.member, MEMBER_OP_FIT, call)
        lifecycle_admit_fields(fields)
    except error:
        member_free(plan, call)
        raise error^
    _ = _gpc_pack_views(model, fields, context, binding, plan, call.state, route_pins, x, classes, True)
    _ = codes^
    _ = x


def _gpc_fitted(fields: PythonObject) raises:
    var nk = gp_keys()
    if not py_contains(fields, nk[].k_estimators_):
        raise Error(String(_NAME) + ": call fit() or load() first")


def _gpc_hold(model: PythonObject, fields: PythonObject, binding: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while X_train_ and every fit's
    y_train_, L_, pi_ and W_sr_ are still its blocks and kernel_ the kernel it
    was kept with; else (unpickle, clone, an assigned array or kernel_) the fitted fields imported ONCE (`gpc_member_state`),
    kept, and the fields re-pointed to the new state's views."""
    var nk = gp_keys()
    var b_mod = builtin_types()
    var keys = List[Int]()
    var x_train = py_get(fields, nk[].k_X_train_)
    member_held_key(keys, x_train, _field_address(x_train))
    var fits = py_get(fields, nk[].k_estimators_)
    if py_type(fits) is b_mod[].t_list or py_type(fits) is b_mod[].t_tuple:
        for i in range(len(fits)):  # driver-loop: four fitted arrays per binary fit
            var own = py_fields(fits[i])
            var y01 = py_get(own, nk[].k_y_train_)
            member_held_key(keys, y01, _field_address(y01))
            var lf = py_get(own, nk[].k_L_)
            member_held_key(keys, lf, _field_address(lf))
            var pi = py_get(own, nk[].k_pi_)
            member_held_key(keys, pi, _field_address(pi))
            var wsr = py_get(own, nk[].k_W_sr_)
            member_held_key(keys, wsr, _field_address(wsr))
    gp_kernel_key(keys, gp_model_kernel(fields))
    var held = member_held_object_view(model, binding, context, keys, List[Float64]())
    if held.published:
        return held^
    # The import's words: the fitted kernel and the Newton cap the fit used
    # (only a fit reads the cap; a model without the private field imports
    # with scikit-learn's default).
    # wave 6 lane ANB: the old queries never read `_max_iter_predict` either: a value that is not an integer is
    # scikit-learn's default here too (it was a refusal).
    var cap = py_get(fields, nk[].k__max_iter_predict, PythonObject(None))
    var cap_value = 100
    if cap is not None:
        try:
            cap_value = Int(py=cap)
        except:
            cap_value = 100
    var words = gpc_member_words(gp_model_kernel(fields), cap_value, context)
    var route_pins = PythonObject(None)
    var plan = _gpc_plan(model, binding, context, words^, route_pins)
    # X_train_ is LENT to the state (lane SAVE-F, w7b F4: no copy of the array the old queries read by address
    # on every call), as the fit lends its X: `_gpc_pack_views` keeps it as that Array (`x_keep`), keyed on it,
    # and its owner pins it. Not lendable: copied and re-pointed to a view, as before.
    var x_lent = PythonObject(None)
    var state = _gpc_state(fields, context, plan, True, True, x_lent)
    var owner = _gpc_pack_views(model, fields, context, binding, plan, state, route_pins, x_lent,
        PythonObject(None), False)
    # THE MISS RELEASE (lane audit-t2misc, 2026-12-06): the public door's admission record (`gp_state_remember`,
    # made before this import) pins the replaced state's views and so its owner and device lease; the fields were
    # just re-pointed, so it is dropped once here (bindings/gpr_member_public_door.mojo `_gpr_hold`, same reason).
    gp_state_forget(model)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _gpc_query(fields: PythonObject, source: PythonObject, context: PythonObject,
               entry_tests: Bool = False) raises -> GpQuery:
    """`_query(X)` as a GpQuery (bindings/gp_query_x_door.mojo; lane a7a):
    `entry_tests` (the one-vs-rest entries, which return the query's status
    words) keeps a cross-validation fold on the device; any other route tests
    the query first (gp_query_scan)."""
    _gpc_fitted(fields)
    var nk = gp_keys()
    # The public door already admitted this X as C-order float32 and
    # registered it (bindings/gp_svm_records.mojo): no second snapshot.
    var q = gp_query(gp_fp_words_source(fields, source, context), "GaussianProcessClassifier", context, entry_tests)
    var fitted = Int(py=py_item(fields, nk[].k_n_features_in_))
    if q.cols != fitted:
        raise Error(String(_NAME) + ": X has " + String(q.cols) + " features, fit saw " + String(fitted))
    if not entry_tests:
        gp_query_scan(q, "GaussianProcessClassifier", context)
    return q^


def _gpc_query_x(mut call: MemberCall, gq: GpQuery) raises:
    """The query as the member reads it: the host words, or a DeviceRows fold
    (`x` the base store, `row_index` the fold's index store; the one-vs-rest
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


def _gpc_resident_flag(fields: PythonObject, flags: Int) raises -> Int:
    """THE READ-ONLY RULE at a one-vs-rest resident query (the old door's `gp_resident_lease` mirrors, f2ed0dbf1e
    bindings/gp_classifier_native_door.mojo :591-623: X_train_, then each binary fit's y_train_, pi_, W_sr_, L_):
    all frozen and 0 (the member keeps its lease), else MEMBER_NO_RESIDENT (lease 0, the per-call upload, as the
    old door). Any other route: 0, nothing read. Audit lane AMISC (wave 6): replaced the freeze at PACK."""
    if (flags & GP_CAP_OVR) != GP_CAP_OVR or (flags & GP_CAP_RESIDENT) != GP_CAP_RESIDENT:
        return 0
    var nk = gp_keys()
    var fits = py_item(fields, nk[].k_estimators_)
    var mirrors = List[PythonObject](capacity=1 + 4 * len(fits))
    mirrors.append(py_get(fields, nk[].k_X_train_))
    for i in range(len(fits)):  # driver-loop: four fitted arrays per binary fit
        var own = py_fields(fits[i])
        mirrors.append(py_get(own, nk[].k_y_train_))
        mirrors.append(py_get(own, nk[].k_pi_))
        mirrors.append(py_get(own, nk[].k_W_sr_))
        mirrors.append(py_get(own, nk[].k_L_))
    return 0 if gp_query_freeze(mirrors) else MEMBER_NO_RESIDENT


def _gpc_prediction_codes(model: PythonObject, binding: PythonObject,
                          source: PythonObject, context: PythonObject) raises -> GPCPredictionCodes:
    """The held state's class codes (int64, the entries' own) with the
    retained class pins."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    _gpc_fitted(fields)
    var held = _gpc_hold(model, fields, binding, context)
    var all_entry = (held.plan.route.flags & GP_CAP_OVR) == GP_CAP_OVR
    var gq = _gpc_query(fields, source, context, all_entry)
    var n_star = gq.rows
    var codes = List[Int64](length=n_star, fill=0)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = MEMBER_X_TESTED | _gpc_resident_flag(fields, held.plan.route.flags)
    _gpc_query_x(call, gq)
    call.dst = MemberMatrix(Int(codes.unsafe_ptr()), n_star, 1, MEMBER_I64)
    _gpc_released(held.plan.member, MEMBER_OP_PREDICT, call)
    lifecycle_admit_fields(fields)
    _ = held.keeper
    _ = gq^
    var nk = gp_keys()
    return GPCPredictionCodes(codes^, py_item(fields, nk[].k_classes_))


def _gpc_predict(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """Public prediction packing; arguments are (binding, base binding, X)."""
    var result = _gpc_prediction_codes(model, args[0], args[2], context)
    return gp_decode_labels(model, result.classes, result.codes, args[1], context)


def _gpc_predict_proba(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`predict_proba(X)`; args = (binding, X)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    _gpc_fitted(fields)
    var held = _gpc_hold(model, fields, args[0], context)
    var all_entry = (held.plan.route.flags & GP_CAP_OVR) == GP_CAP_OVR
    var gq = _gpc_query(fields, args[1], context, all_entry)
    var nk = gp_keys()
    var n_star = gq.rows
    var k = Int(py=py_item(fields, nk[].k_n_classes_))
    var probabilities = family_array(Python.tuple(n_star, k), "<f8", context)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = MEMBER_X_TESTED | _gpc_resident_flag(fields, held.plan.route.flags)
    _gpc_query_x(call, gq)
    call.dst = MemberMatrix(Int(py=classical_address(probabilities)), n_star, k, MEMBER_F64)
    _gpc_released(held.plan.member, MEMBER_OP_PREDICT_PROBA, call)
    lifecycle_admit_fields(fields)
    _ = held.keeper
    _ = gq^
    return probabilities


def _gpc_latent_mean_and_variance(model: PythonObject, args: GPArgumentPins, context: PythonObject) raises -> PythonObject:
    """`latent_mean_and_variance(X)`; args = (binding, X)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var gq = _gpc_query(fields, args[1], context)
    var nk = gp_keys()
    var n_classes = Int(py=py_item(fields, nk[].k_n_classes_))
    if n_classes > 2:
        raise Error("Returning the mean and variance of the latent function f is "
                    + "only supported for binary classification, received "
                    + String(n_classes) + " classes.")
    var held = _gpc_hold(model, fields, args[0], context)
    var n_star = gq.rows
    var mean = family_array(Python.tuple(n_star), "<f4", context)
    var variance = family_array(Python.tuple(n_star), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(gq.q)), n_star, gq.cols)
    call.dst = MemberMatrix(Int(py=classical_address(mean)), n_star, 1)
    call.y = MemberMatrix(Int(py=classical_address(variance)), n_star, 1)
    call.block = _Q_LATENT
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_X_TESTED
    _gpc_released(held.plan.member, MEMBER_OP_PREDICT, call)
    lifecycle_admit_fields(fields)
    _ = held.keeper
    _ = gq^
    return Python.tuple(mean, variance)


def gp_classifier_operation(model: PythonObject, operation: Int, args: GPArgumentPins,
                            context: PythonObject) raises -> PythonObject:
    """GaussianProcessClassifier's public operations: args[0] is the resolved binding."""
    if operation == GP_OPN_FAMILY_GP_GPC_LML:
        # The complete public operation: refusal order, fitted state and final
        # scalar are native. Admit truth values before any boolean protocol.
        if args[0] is not None:
            raise Error("NotImplementedError: " + String(_NAME) + ": log_marginal_likelihood(theta) at other "
                        + "hyperparameters is refused; it serves the optimizer, which is "
                        + "refused (DEVIATION 1761)")
        classical_connect_numpy(context)
        host_inference_scalar(args[1], context, True)
        if Bool(py=args[1]):
            raise Error("Gradient can only be evaluated for theta!=None")
        var fields = _fields(model)
        var nk = gp_keys()
        if not py_contains(fields, nk[].k_estimators_):
            raise Error(String(_NAME) + ": call fit() first")
        # Return the stored native scalar without calling a descriptor or
        # conversion protocol; clone_kernel remains accepted and unused.
        var result = py_item(fields, nk[].k_log_marginal_likelihood_value_)
        host_inference_scalar(result, context)
        return result
    if operation == GP_OPN_FAMILY_GP_GPC_FIT:
        _gpc_public_fit(model, args, context)
        return model
    if operation == GP_OPN_FAMILY_GP_GPC_PREDICT:
        return _gpc_predict(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPC_PREDICT_PROBA:
        return _gpc_predict_proba(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPC_LATENT:
        return _gpc_latent_mean_and_variance(model, args, context)
    if operation == GP_OPN_FAMILY_GP_GPC_SCORE:
        # `score(X, y)`: predict, the row-count refusal, then
        # `accuracy_fraction(y, pred)`; args = (binding, base binding, X, y).
        var prediction = _gpc_prediction_codes(model, args[0], args[2], context)
        var pred = gp_decode_score_labels(model, prediction.classes, prediction.codes, args[1], context)
        var shape = mc_shape_of(args[3], context)  # admits y once; the accuracy pair reuses it
        var n_truth = 0
        if len(shape) > 0:
            n_truth = Int(py=py_call(builtin_types()[].t_int, shape[0]))
        var n_pred = pred.rows
        if n_truth != n_pred:
            raise Error("mojolearn GaussianProcessClassifier: y has " + String(n_truth) + " entries for "
                        + String(n_pred) + " rows")
        # A CPU route resolved beside a GPU set scores on the CPU metrics
        # image its route holds; every other route scores as before.
        var cpu_metrics = gp_route_cpu_metrics(args[0])
        var result = gpc_score_result(args[3], pred, cpu_metrics, context)
        _ = prediction
        _ = pred
        return PythonObject(result)
    raise Error("RuntimeError: unknown gaussian process classifier operation code " + String(operation))
