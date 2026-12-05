# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the LinearSvm family; RUN is
core/linear_svm_member.mojo. Published kinds: 0 LinearSVC, 1 LinearSVR
(`_mojolearn_member = (MEMBER_FAMILY_LINEAR_SVM, kind)` on each class).

  * `linear_svm_member_admit` (UNPACK, once per member): the estimator's own
    refusals (bindings/svc_linear_boundary_unpack.mojo
    `linear_svc_check_fields` / `linear_svr_check_fields`), its own device
    route (bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`: the
    driver of its device; a hit is one record read), for LinearSVR the
    x_metrics program entry (its estimator's own score program) of the route's tier and device in the fifth
    slot when that image is loaded, and the 11 parameter words
    (core/linear_svm_member.mojo docstring), then LinearSVC's class-weight
    tail (lane mf-adm3, core/member_class_weight.mojo: 'balanced', or a
    dict's pending table the caller fills over its labels). Not admitted
    (False; the caller keeps the estimator's own doors): a class_weight that
    is neither None, 'balanced' nor an exact dict (its own fit refuses it),
    and a binary built with the PY2MOJO rows arm off (its two-class predict
    decodes through the label threshold). The host image answers the
    multiclass class-code query since lane mf-img3, so LinearSVC is a member
    on every default image, host column included.
  * `linear_svm_member_pack` (PACK): the fitted attributes the own fit
    writes (bindings/svc_linear_boundary_pack.mojo), in its order; the
    member borrowed X, so `input_copied_` is False. `classes_` is the
    caller's.
  * `linear_svm_member_state` (UNPACK): a member state from a fitted
    estimator (`_w`, `n_iter_`, `objective_`, `retcode_`).

SERIAL BY NATURE: one member's admission or publication; a caller runs its
members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family, admit_family_copied, admit_family_meta, admit_family_weights_array
from bindings.classical_labels_door import classical_encode_labels
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.linear_svc_boundary_unpack import LinearSvcPrediction
from bindings.member_class_weight_unpack import member_cw_fill_plan
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array

from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_address
from bindings.family_common_unpack import FAMILY_F32P, FAMILY_I64P
from bindings.family_common_pack import family_array
from bindings.member_owner_unpack import MemberOwner
from bindings.member_class_weight_unpack import member_cw_kind, member_cw_invalid_message
from core.member_class_weight import (
    MEMBER_CW_BALANCED, MEMBER_CW_DICT, MEMBER_CW_INVALID, member_cw_balanced_words, member_cw_pending_words,
    member_cw_invalid_words,
)
from core.member_families import MEMBER_FAMILY_LINEAR_SVM
from bindings.py_balanced import py_call, py_get, py_setitem, py_fields
from bindings.linear_svc_boundary_unpack import linear_svc_route
from bindings.svc_linear_boundary_unpack import linear_svc_check_fields, linear_svr_check_fields, linear_svm_strengths
from bindings.svc_common_unpack import svc_field, svc_attr, svc_float, svc_int, svc_truthy, svc_has, svc_name, svc_shape_of, svc_builtins
from bindings.svm_keys_unpack import svm_keys
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_DECISION,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS,
    MEMBER_IMPORT_DONE, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)
from core.linear_svm_member import (
    LINEAR_SVM_MEMBER_PARAMS, LINEAR_SVM_MEMBER_SVC, LINEAR_SVM_MEMBER_SVR, LINEAR_SVM_BLOCK_INFO, LINEAR_SVM_BLOCK_W,
)
from providers.python.metrics_route_boundary_door import member_metrics_program_fifth
from providers.python.device_route_boundary_door import device_route_value


def _linear_svm_released(member: MemberRef, operation: Int, mut call: MemberCall) raises:
    """RUN of one member operation with the GIL released, in a function of its own (THE SAFETY RULES
    obligation 1 and its doubt 1, bindings/member_held_view_door.mojo; w7 round 3 safety, lane R3-SVM): the
    caller's Python-holding locals (the hold view and its keeper, X's owners, the result) stay alive across
    this call on every path, the raise edge included, so none is destroyed (a Py_DECREF) inside the window."""
    with GILReleased(Python()):
        _ = member_call(member, operation, call)


def linear_svm_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Always True (lane mf-lin6): a class_weight
    the door refuses is the INVALID tail, and a binary with the PY2MOJO rows
    arm off runs the member's class-code query (the door's same decision
    and threshold)."""
    var words = linear_svm_member_words(model, fields, kind, b)
    var connection = linear_svc_route(model, fields, context)
    # A binary built with the PY2MOJO rows arm off (-D MOJOLEARN_PY2MOJO_linear_OFF, no LINEAR_SVC_ROUTE_ROWS
    # bit) is a member too (lane mf-lin6): its door decoded two classes as the decision scores then the strict
    # `score > 0` threshold (the deleted bindings/svc_linear_native_door.mojo `_linear_svc_decided`); the
    # member's binary class-code query (QN_NATIVE_BINARY, answered by every image whatever the define) is that
    # same decision body followed by the same strict `z > 0` (core/classical_host_predict.mojo
    # `host_qn_predict_binary_into`), so its codes are the door's codes. The admission no longer reads the bit.
    var route = device_route_value(connection.provider)
    if kind == LINEAR_SVM_MEMBER_SVR and not route.has_fifth:
        # The x_metrics program entry of the route's tier on its device (the
        # program LinearSVR's own score runs), when that image is loaded.
        member_metrics_program_fifth(route, route.mode, route.vendor)
    owner.plan.route = route
    owner.plan.params = words^
    owner.pins = Python.tuple(connection.provider)
    return True


def linear_svm_member_words(model: PythonObject, fields: PythonObject, kind: Int,
    b: PythonObject) raises -> List[Float64]:
    """The estimator's own parameter refusals (in its fit's order) and the
    member's NEW words (11, then LinearSVC's class-weight tail: pending for
    a dict, which the fit's UNPACK fills over its labels). Shared by the
    member admission and the public fit (`linear_svm_public_fit`)."""
    var nk = svm_keys()
    if kind != LINEAR_SVM_MEMBER_SVC and kind != LINEAR_SVM_MEMBER_SVR:
        raise Error("RuntimeError: mojolearn: unknown LinearSvm member kind " + String(kind))
    var epsilon = 0.0
    var weighting = 0
    if kind == LINEAR_SVM_MEMBER_SVR:
        epsilon = svc_float(linear_svr_check_fields(model, fields))
    else:
        linear_svc_check_fields(model, fields)
        weighting = member_cw_kind(py_get(fields, nk[].k_class_weight, PythonObject(None)), b)
        # A value the estimator's fit door refuses (lane mf-left4): the INVALID
        # tail, whose words the FIT caller's UNPACK raises (`member_cw_fill_plan`);
        # -1 is never a value the door accepts (lane mf-cal5: exact types only, `member_cw_invalid_message`
        # has words for every other value).
        if weighting < 0:
            weighting = MEMBER_CW_INVALID
    var strengths = linear_svm_strengths(fields)
    var loss = Int(py=svc_attr(model, nk[].k__LOSSES)[svc_field(fields, nk[].k_loss, "loss")])
    var words: List[Float64] = [Float64(kind),
        1.0 if svc_truthy(svc_field(fields, nk[].k_fit_intercept, "fit_intercept")) else 0.0,
        Float64(svc_int(svc_field(fields, nk[].k_max_iter, "max_iter"))),
        Float64(svc_int(svc_field(fields, nk[].k_linesearch_max_iter, "linesearch_max_iter"))),
        Float64(svc_int(svc_field(fields, nk[].k_lbfgs_memory, "lbfgs_memory"))),
        1.0 if svc_truthy(svc_attr(model, nk[].k_penalty_normalized)) else 0.0,
        Float64(loss), strengths[0], strengths[1], svc_float(svc_field(fields, nk[].k_tol, "tol")), epsilon]
    if weighting == MEMBER_CW_BALANCED:
        member_cw_balanced_words(words)
    elif weighting == MEMBER_CW_DICT:
        member_cw_pending_words(words)
    elif weighting == MEMBER_CW_INVALID:
        member_cw_invalid_words(words)
    return words^


def linear_svm_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: the own fit's fields. LinearSVC: `input_copied_`, `_w`, `coef_`
    (fits, d), `intercept_` (fits,), `n_iter_`, `objective_`, `retcode_`
    (scalars for one machine, else lists), `n_features_in_`. LinearSVR:
    `input_copied_`, `objective_`, `retcode_`, `_w`, `coef_` (d,),
    `intercept_` (a float), `n_iter_`, `n_features_in_`."""
    var nk = svm_keys()
    var svr = Int(plan.params[0]) == LINEAR_SVM_MEMBER_SVR
    var intercept = plan.params[1] != 0.0
    var call = MemberCall(plan.route, state)
    call.block = LINEAR_SVM_BLOCK_W
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var width = call.dst.rows
    var fits = call.dst.cols
    var cols = width - Int(intercept)
    var w = family_array(Python.tuple(PythonObject(width * fits)), "<f4", context)
    unsafe_memcpy(dest=FAMILY_F32P(unsafe_from_address=Int(py=classical_address(w))),
        src=FAMILY_F32P(unsafe_from_address=call.dst.data), count=width * fits)
    call.block = MEMBER_BLOCK_COEF
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var coef = family_array(Python.tuple(PythonObject(cols)), "<f4", context) if svr else family_array(
        Python.tuple(PythonObject(fits), PythonObject(cols)), "<f4", context)
    unsafe_memcpy(dest=FAMILY_F32P(unsafe_from_address=Int(py=classical_address(coef))),
        src=FAMILY_F32P(unsafe_from_address=call.dst.data), count=fits * cols)
    call.block = MEMBER_BLOCK_INTERCEPT
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var bias = FAMILY_F32P(unsafe_from_address=call.dst.data)
    var intercepts = PythonObject(None)
    if svr:
        intercepts = PythonObject(Float64(bias[0]) if intercept else 0.0)
    else:
        intercepts = family_array(Python.tuple(PythonObject(fits)), "<f4", context)
        unsafe_memcpy(dest=FAMILY_F32P(unsafe_from_address=Int(py=classical_address(intercepts))), src=bias,
            count=fits)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var n_iter = family_array(Python.tuple(PythonObject(1)), "<i8", context)
    FAMILY_I64P(unsafe_from_address=Int(py=classical_address(n_iter)))[0] = Int64(
        Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[0]))
    call.block = LINEAR_SVM_BLOCK_INFO
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var info = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var objectives = Python.list()
    var retcodes = Python.list()
    for fit in range(fits):  # boundary PACK: one public scalar per machine
        _ = py_call(objectives.append, PythonObject(info[2 * fit]))
        _ = py_call(retcodes.append, PythonObject(Int(info[2 * fit + 1])))
    py_setitem(fields, nk[].k_input_copied_, PythonObject(False))
    if svr:
        py_setitem(fields, nk[].k_objective_, objectives[0])
        py_setitem(fields, nk[].k_retcode_, retcodes[0])
        py_setitem(fields, nk[].k__w, w)
        py_setitem(fields, nk[].k_coef_, coef)
        py_setitem(fields, nk[].k_intercept_, intercepts)
        py_setitem(fields, nk[].k_n_iter_, n_iter)
    else:
        py_setitem(fields, nk[].k__w, w)
        py_setitem(fields, nk[].k_coef_, coef)
        py_setitem(fields, nk[].k_intercept_, intercepts)
        py_setitem(fields, nk[].k_n_iter_, n_iter)
        py_setitem(fields, nk[].k_objective_, objectives[0] if fits == 1 else objectives)
        py_setitem(fields, nk[].k_retcode_, retcodes[0] if fits == 1 else retcodes)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))


def linear_svm_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding `_w`, `n_iter_`, `objective_` and
    `retcode_` (and the class count of `classes_` for LinearSVC). The caller
    frees it (`member_free`). `query` True (the public queries' hold miss,
    `_linear_svm_hold`): only what the old queries read is tested (below)."""
    # wave 6 lane ANB (`query`): the old queries (f2ed0dbf1e bindings/svc_linear_boundary_unpack.mojo
    # `linear_svc_codes_unpack` :331-349; bindings/svm_mixture_native_door.mojo `_qn_scores` :62-76) read `_w` by
    # raw address with no NaN / inf scan, n_features_in_, fit_intercept and classes_, never n_iter_, objective_ or
    # retcode_. Before, the import's `admit_x` (finite by default) refused a NaN / inf `_w`, and an absent or
    # unconvertible n_iter_ / objective_ / retcode_ refused the query. Now, on the public miss, `_w` is admitted
    # without the scan and those three are export words only (0 when absent or not a number; the miss re-points
    # `_w` alone, so nothing is published from them). The META import is unchanged.
    var nk = svm_keys()
    var svr = Int(plan.params[0]) == LINEAR_SVM_MEMBER_SVR
    var name = String("LinearSVR") if svr else String("LinearSVC")
    var source = py_get(fields, nk[].k__w)
    if source is None:
        raise Error("mojolearn " + name + ": call fit first")
    var classes = 0
    var fits = 1
    if not svr:
        classes = len(svc_field(fields, nk[].k_classes_, "classes_"))
        fits = 1 if classes == 2 else classes
    var w = admit_x(source, 1, "_w", context, finite=not query)
    var count = Int(py=w.size)
    if fits < 1 or count % fits != 0:
        raise Error("mojolearn " + name + ": the fitted _w does not hold one column per machine")
    var info = List[Float64](length=2 * fits, fill=0.0)
    var scalars: List[Float64] = [0.0]
    if query:
        # Export words only (note above): 0 for anything absent or unconvertible.
        try:
            var objective = svc_field(fields, nk[].k_objective_, "objective_")
            var retcode = svc_field(fields, nk[].k_retcode_, "retcode_")
            if fits == 1:
                info[0] = svc_float(objective)
                info[1] = Float64(svc_int(retcode))
            else:
                for fit in range(fits):  # boundary UNPACK: one public scalar per machine
                    info[2 * fit] = svc_float(objective[fit])
                    info[2 * fit + 1] = Float64(svc_int(retcode[fit]))
        except:
            info = List[Float64](length=2 * fits, fill=0.0)
        try:
            scalars[0] = Float64(svc_int(svc_field(fields, nk[].k_n_iter_, "n_iter_")[0]))
        except:
            scalars[0] = 0.0
    else:
        var objective = svc_field(fields, nk[].k_objective_, "objective_")
        var retcode = svc_field(fields, nk[].k_retcode_, "retcode_")
        if fits == 1:
            info[0] = svc_float(objective)
            info[1] = Float64(svc_int(retcode))
        else:
            for fit in range(fits):  # boundary UNPACK: one public scalar per machine
                info[2 * fit] = svc_float(objective[fit])
                info[2 * fit + 1] = Float64(svc_int(retcode[fit]))
        scalars[0] = Float64(svc_int(svc_field(fields, nk[].k_n_iter_, "n_iter_")[0]))
    var call = member_new(plan)
    try:
        call.block = LINEAR_SVM_BLOCK_W
        call.x = MemberMatrix(Int(py=classical_address(w)), count // fits, fits)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = LINEAR_SVM_BLOCK_INFO
        call.x = MemberMatrix(Int(info.unsafe_ptr()), fits, 2, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        call.classes = classes
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = w
    _ = len(scalars)
    _ = len(info)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L2, wave 4, 2026-12-04: Python out of the core). The public
# LinearSVC / LinearSVR operations (bindings/svc_linear_native_door.mojo fit,
# predict, score; bindings/svm_mixture_native_door.mojo LinearSVC
# decision_function and LinearSVR predict) are UNPACK -> member_call -> PACK
# over THIS family's member (core/linear_svm_member.mojo), with THE VIEW HOLD
# (bindings/member_held_view_door.mojo, the recipe of lane typed-core-L1):
# `_w`, `coef_` and LinearSVC's `intercept_` ARE views of the member state's
# W, COEF and INTERCEPT blocks. UNPACK keeps the old door's admissions,
# refusals and their order; RUN is the member, through the same driver entry
# of the estimator's held route (`linear_svc_route`): the one-vs-rest fit
# (`LinearSvcDriver.fit`, `linear_svc_pack`), LinearSVR's `QnSingleFitPlan.run`
# and the QN queries (QN_NATIVE_BINARY / MULTICLASS / DECISION). The score
# metrics stay the door's PACK (bindings/svc_linear_boundary_pack.mojo).
# Old door code deleted (recoverable at f2ed0dbf1e): bindings/svc_linear_boundary_unpack.mojo
# `linear_svr_fit_unpack`, `linear_svc_fit_unpack`, `linear_svc_codes_unpack`, `_qn_row_weights`;
# bindings/svc_linear_boundary_pack.mojo `linear_svr_fit_pack`, `linear_svc_fit_pack`;
# bindings/svm_mixture_native_door.mojo `_qn_scores`, `_qn_scores_native`, `_qn_score_input`;
# bindings/svc_linear_native_door.mojo `_linear_svc_decided` (the decision-score fallback).


def _linear_svm_refuse(error: Error, model: PythonObject, svr: Bool) raises:
    """The public words of a member refusal (failure path only): the
    feature-count refusal with the estimator's class name, as the door's
    own check raised it. Returns for any other error (the caller re-raises)."""
    var member_name = String("LinearSVR") if svr else String("LinearSVC")
    if String(error) == "mojolearn " + member_name + " feature count differs from fit":
        raise Error("mojolearn " + svc_name(model) + " feature count differs from fit")


def _linear_svm_public_plan(model: PythonObject, provider: PythonObject, context: PythonObject, svr: Bool,
    var words: List[Float64]) raises -> MemberPlan:
    """The member plan of this estimator's held route: the plan its held
    state was made with (a refit resolves nothing), else resolved ONCE
    here; `words` are this fit's (or this import's) NEW words."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, provider, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_LINEAR_SVM
        plan.kind = LINEAR_SVM_MEMBER_SVR if svr else LINEAR_SVM_MEMBER_SVC
        plan.route = device_route_value(provider)
        plan.member = member_resolve_family(MEMBER_FAMILY_LINEAR_SVM, plan.route)
    plan.params = words^
    return plan^


def _linear_svm_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, provider: PythonObject, svr: Bool, fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point `_w` at a view of its W block; `fit`: also `coef_` (a
    view of COEF), `intercept_` (LinearSVC: a view of INTERCEPT; LinearSVR:
    the float), `n_iter_`, `objective_`, `retcode_` and `n_features_in_`, in
    the old door's order. THE BLOCK LIST: `_w` -> W (a view, compared: the
    only block predict and decision read); `coef_` -> COEF and LinearSVC's
    `intercept_` -> INTERCEPT (views, not compared: no query reads them, as
    the old door's queries read only `_w`); `n_iter_` an int64 copy (its
    block is float64). The import fallback (`fit` False) re-points `_w`
    only: the user's other fields are left as they are. Returns the owner."""
    var nk = svm_keys()
    var intercept = plan.params[1] != 0.0
    var call = MemberCall(plan.route, state)
    var w_address = 0
    var width = 0
    var fits = 1
    var coef_address = 0
    var bias_address = 0
    var scalars_address = 0
    var info_address = 0
    try:
        call.block = LINEAR_SVM_BLOCK_W
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        w_address = call.dst.data
        width = call.dst.rows
        fits = call.dst.cols
        if fit:
            call.block = MEMBER_BLOCK_COEF
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            coef_address = call.dst.data
            call.block = MEMBER_BLOCK_INTERCEPT
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            bias_address = call.dst.data
            call.block = MEMBER_BLOCK_SCALARS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            scalars_address = call.dst.data
            call.block = LINEAR_SVM_BLOCK_INFO
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            info_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var cols = width - Int(intercept)
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the `_w` view, then its key
    # (address and identity of the published object, the root of its base chain).
    var owner = member_held_object_keep(model, provider, context, provider, plan, state, List[Float64]())
    # mojolearn Arrays with or without NumPy, as the old door published them (f2ed0dbf1e
    # bindings/svc_linear_boundary_pack.mojo, bindings/svc_linear_boundary_unpack.mojo :235: `family_array`).
    # w7 round 2 (R2-SVM): these were `member_view_array`, an ndarray when NumPy is connected.
    var w = member_view_native_array(owner, w_address, width * fits, 0, "<f4", context)
    var keys = List[Int](capacity=2)
    member_held_key(keys, w, w_address)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        py_setitem(fields, nk[].k__w, w)
        return owner
    var coef = member_view_native_array(owner, coef_address, cols, 0, "<f4", context) if svr else member_view_native_array(
        owner, coef_address, fits, cols, "<f4", context)
    var n_iter = family_array(Python.tuple(PythonObject(1)), "<i8", context)
    FAMILY_I64P(unsafe_from_address=Int(py=classical_address(n_iter)))[0] = Int64(
        Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_address)[0]))
    var info = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=info_address)
    if svr:
        # LinearSVR's fit order: objective_, retcode_, _w, coef_, intercept_, n_iter_.
        py_setitem(fields, nk[].k_objective_, PythonObject(info[0]))
        py_setitem(fields, nk[].k_retcode_, PythonObject(Int(info[1])))
        py_setitem(fields, nk[].k__w, w)
        py_setitem(fields, nk[].k_coef_, coef)
        py_setitem(fields, nk[].k_intercept_, PythonObject(Float64(
            FAMILY_F32P(unsafe_from_address=bias_address)[0]) if intercept else 0.0))
        py_setitem(fields, nk[].k_n_iter_, n_iter)
    else:
        # LinearSVC's fit order: _w, coef_, intercept_, n_iter_, objective_, retcode_.
        var objectives = Python.list()
        var retcodes = Python.list()
        for fit_index in range(fits):  # boundary PACK: one public scalar per machine
            _ = py_call(objectives.append, PythonObject(info[2 * fit_index]))
            _ = py_call(retcodes.append, PythonObject(Int(info[2 * fit_index + 1])))
        py_setitem(fields, nk[].k__w, w)
        py_setitem(fields, nk[].k_coef_, coef)
        py_setitem(fields, nk[].k_intercept_, member_view_native_array(owner, bias_address, fits, 0, "<f4", context))
        py_setitem(fields, nk[].k_n_iter_, n_iter)
        py_setitem(fields, nk[].k_objective_, objectives[0] if fits == 1 else objectives)
        py_setitem(fields, nk[].k_retcode_, retcodes[0] if fits == 1 else retcodes)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    return owner


def linear_svm_public_fit(model: PythonObject, args: PythonObject, svr: Bool, context: PythonObject) raises:
    """`LinearSVC.fit(X, y, sample_weight)` / `LinearSVR.fit(X, y,
    sample_weight)`; args = (None, X, y, sample_weight). UNPACK as the old
    door (bindings/svc_linear_boundary_unpack.mojo, same admissions and
    refusals in the same order), a NEW member state fitted with the GIL
    released, PACK as views."""
    var fields = py_fields(model)
    var nk = svm_keys()
    var b = svc_builtins()
    var words = linear_svm_member_words(model, fields, LINEAR_SVM_MEMBER_SVR if svr else LINEAR_SVM_MEMBER_SVC, b)
    var xc_pin = ArrayPin()
    var xc = admit_family_meta(args[1], 2, "X", context, xc_pin)
    py_setitem(fields, nk[].k_input_copied_, PythonObject(admit_family_copied(xc, args[1])))
    var x = xc_pin.keep
    var rows = Int(py=x.shape[0])
    var cols = Int(py=x.shape[1])
    var target = PythonObject(None)
    var classes = PythonObject(None)
    var k = 0
    if svr:
        # `_target_1d`
        if len(svc_shape_of(args[2], context)) != 1:
            raise Error("mojolearn LinearSVR requires a 1-D y")
        target = admit_family(args[2], 1, "y", context, False).array
        if Int(py=target.shape[0]) != rows:
            raise Error("mojolearn LinearSVR X and y lengths differ")
    else:
        if len(svc_shape_of(args[2], context)) != 1:
            raise Error("mojolearn LinearSVC requires a 1-D y")
        var encoded = classical_encode_labels(args[2], labels_scope(model, context))
        if encoded.n != rows:
            raise Error("mojolearn LinearSVC X and y lengths differ")
        classes = encoded.classes
        target = encoded.codes
        py_setitem(fields, nk[].k_classes_, classes)
        k = len(classes)
        if k < 2:
            raise Error("mojolearn LinearSVC: y has one class")
    var sw = PythonObject(None)
    if args[3] is not None:
        sw = admit_family_weights_array(args[3], rows, False, context)
    if not svr:
        # The class_weight refusals of the old door's `_qn_row_weights` (after
        # the sample weights, before the route), and a dict's table over this
        # fit's classes (`member_cw_fill_plan` reads the family, kind and words).
        var words_plan = MemberPlan()
        words_plan.family = MEMBER_FAMILY_LINEAR_SVM
        words_plan.kind = LINEAR_SVM_MEMBER_SVC
        words_plan.params = words^
        _ = member_cw_fill_plan(words_plan, model, fields, classes, context, b)
        words = words_plan.params.copy()
    var connection = linear_svc_route(model, fields, context)
    var plan = _linear_svm_public_plan(model, connection.provider, context, svr, words^)
    var call = member_new(plan)
    call.x = MemberMatrix(Int(py=classical_address(x)), rows, cols)
    call.y = MemberMatrix(Int(py=classical_address(target)), rows, 1, MEMBER_F32 if svr else MEMBER_I32)
    if sw is not None:
        call.weights = MemberMatrix(Int(py=classical_address(sw)), rows, 1)
    call.classes = k
    try:
        _linear_svm_released(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # X, y (or the codes) and the weights are read by the fit only: alive until it returned.
    _ = x
    _ = xc_pin
    _ = target
    _ = sw
    _ = _linear_svm_pack_views(model, fields, context, plan, call.state, connection.provider, svr, True)
    _ = connection


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one:
    a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _linear_svm_hold(model: PythonObject, fields: PythonObject, provider: PythonObject, context: PythonObject,
    svr: Bool) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while `_w` is still its W
    view; else (unpickle, clone, an assigned `_w`) the fitted fields imported
    ONCE (`linear_svm_member_state`), kept, and `_w` re-pointed to the new
    state's view. The import's NEW words are the kind and `fit_intercept`
    (the old door read `fit_intercept` on every query); no fit reads the rest."""
    var nk = svm_keys()
    var w = py_get(fields, nk[].k__w)
    var keys = List[Int](capacity=2)
    member_held_key(keys, w, _field_address(w))
    var held = member_held_object_view(model, provider, context, keys, List[Float64]())
    if held.published:
        return held^
    var words = List[Float64](length=LINEAR_SVM_MEMBER_PARAMS, fill=0.0)
    words[0] = Float64(LINEAR_SVM_MEMBER_SVR if svr else LINEAR_SVM_MEMBER_SVC)
    words[1] = 1.0 if svc_truthy(svc_field(fields, nk[].k_fit_intercept, "fit_intercept")) else 0.0
    var plan = _linear_svm_public_plan(model, provider, context, svr, words^)
    var state = linear_svm_member_state(model, fields, context, svc_builtins(), plan, query=True)
    var owner = _linear_svm_pack_views(model, fields, context, plan, state, provider, svr, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def _linear_svm_query(model: PythonObject, fields: PythonObject, x: PythonObject, operation: Int,
    dst: MemberMatrix, svr: Bool, context: PythonObject) raises:
    """RUN one query of the held state over the admitted `x` into `dst`
    (no rows: nothing runs, as the old door's code query)."""
    var rows = Int(py=x.shape[0])
    # The old width refusal against the fitted n_features_in_, right after X (f2ed0dbf1e
    # bindings/svc_linear_boundary_unpack.mojo `linear_svc_codes_unpack` :339-340, bindings/svm_mixture_native_door.mojo
    # `_qn_score_input` :56-57), before the route and `_w`, and for an empty X too (the member's own check runs
    # after the hold's import and not at all for no rows). w7 round 2 (R2-SVM).
    var nk = svm_keys()
    if Int(py=x.shape[1]) != svc_int(svc_field(fields, nk[].k_n_features_in_, "n_features_in_")):
        raise Error("mojolearn " + svc_name(model) + " feature count differs from fit")
    var connection = linear_svc_route(model, fields, context)
    var held = _linear_svm_hold(model, fields, connection.provider, context, svr)
    if rows == 0:
        _ = held.keeper
        return
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), rows, Int(py=x.shape[1]))
    call.dst = dst
    try:
        _linear_svm_released(held.plan.member, operation, call)
    except error:
        _linear_svm_refuse(error, model, svr)
        raise error^
    _ = x
    _ = held.keeper
    _ = connection


def linear_svc_public_codes(model: PythonObject, source: PythonObject,
    context: PythonObject) raises -> LinearSvcPrediction:
    """LinearSVC predict / score: the class codes (int64, the store the
    label decode reads) of each row of `source`, RUN by the held state."""
    var fields = py_fields(model)
    var nk = svm_keys()
    if not svc_has(fields, nk[].k__w):
        raise Error("mojolearn LinearSVC: call fit first")
    var classes = svc_field(fields, nk[].k_classes_, "classes_")
    var x = admit_family(source, 2, "X", context, False).array
    var rows = Int(py=x.shape[0])
    var codes = List[Int64](length=rows, fill=0)
    _linear_svm_query(model, fields, x, MEMBER_OP_PREDICT, MemberMatrix(Int(codes.unsafe_ptr()), rows, 1,
        MEMBER_I64), False, context)
    _ = x
    return LinearSvcPrediction(classes, codes^)


def linear_svm_public_scores(model: PythonObject, source: PythonObject, n_targets: Int, svr: Bool,
    context: PythonObject) raises -> PythonObject:
    """LinearSVC `decision_function` (n_targets: 1 for two classes, else the
    class count) / LinearSVR `predict` (1): float32 scores of the decision
    query, RUN by the held state, in the arrays the old door returned."""
    var fields = py_fields(model)
    var x = admit_family(source, 2, "X", context).array
    var rows = Int(py=x.shape[0])
    var result = family_array(Python.tuple(rows, n_targets), "<f4", context) if n_targets > 1 else family_array(
        Python.tuple(rows), "<f4", context)
    _linear_svm_query(model, fields, x, MEMBER_OP_PREDICT if svr else MEMBER_OP_DECISION,
        MemberMatrix(Int(py=classical_address(result)), rows, max(n_targets, 1)), svr, context)
    _ = x
    return result
