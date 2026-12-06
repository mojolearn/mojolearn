# SPDX-License-Identifier: Apache-2.0
"""SVC and SVR: the public operations over their member (svm/kernel_svm_member.mojo,
MEMBER_FAMILY_KERNEL_SVM kinds 0 / 1) with THE VIEW HOLD (lane typed-core-L2, wave 5b;
the recipe of pyout-L1-RESULT.md "Lifetime scheme v2"; the form of
providers/python/gpc_member_public_door.mojo). bindings/svc_kernel_native_door.mojo
`svc_kernel_operation` keeps the lifecycle (fit bookkeeping, the fitted and feature-name
checks, the NumPy views) and calls these.

  * fit: UNPACK as the old door (bindings/svc_kernel_fit_unpack.mojo `svc_fit_unpack` /
    bindings/svc_kernel_svr_unpack.mojo `svr_fit_unpack`, recoverable at this file's
    first commit's parent): the settings admission, the fingerprint rows or the X
    admission (a DeviceRows fold kept on the device for the device-X fit, else host
    rows), the one label encoding, the row and shape refusals, the host finite scan and
    gamma='scale''s admission where the door made them, the sample weights, then the
    class weight's words (`member_cw_fill_plan`: the door's refusals and their place);
    NEW + FIT of a new member state with the GIL released (MEMBER_ENTRY_TESTS: the
    door's routes and words; KSVM_FIT_LABEL_PAIR for two classes: the solver's float32
    labels and its label-pair check; KSVM_FIT_FP_*: the Gram matrix made by the
    member); PACK AS VIEWS in the old PACK's order (`svc_fit_pack` / `svr_fit_pack`,
    then `svm_fp_publish`).
  * decision_function, predict, predict_proba, predict_log_proba, score's codes, SVR
    predict and coef_: the held state (one record read; the fitted arrays the old
    queries read compared by address, the fitted scalars they read by value), else ONE
    import of the fitted fields and the fields re-pointed to the new state's views; the
    query X admitted as the old door did (a fold kept on the device for the resident
    entry, else the admission's finite test), its per-call decision_function_shape /
    break_ties / log words handed to the member.

THE BLOCK LIST (views of the state's blocks, no copy at fit): support_, dual_coef_,
support_vectors_ (not for a fingerprint fit: its support_vectors_ are the fingerprint
rows, `svm_fp_publish`), intercept_, and for more than two classes n_support_, n_iter_
and each `_pairs` entry's dual, sv and support. Copies, as before: probA_, probB_
(float64 from the interleaved sigmoid block), `_prob_ab`, the pair and binary scalars.
An empty block is a fresh empty Array, as the old PACK built it. Every view is writable
from PACK, as the old fresh arrays were; on a GPU route whose member keeps device copies
(the lease), the query that opens the state's lease (the member says so in
`call.value`) makes the arrays the old lease froze read-only (the binary machine's or
each pair's dual and support rows; SVR's dual_coef_ and support_vectors_:
`_ksvm_freeze`), as the old lease froze them at the first query.

THE HOLD KEY (`_ksvm_key`, THE OBJECT FORM of bindings/member_held_view_door.mojo:
each array by its data address AND its identity): the arrays the old queries read per
call (binary and SVR: dual_coef_, support_vectors_ or, for a precomputed kernel,
support_; more classes: each pair's dual and sv, or support); `_fp_kernel_rows` for a
precomputed kernel; words = the scalars they read per call (binary SVC: intercept_[0],
_label0, _label1, n_support_; SVR: intercept_[0], n_support_; each pair: b, i, j;
_gamma; the identity of `_prob_ab`). A hit needs the same binding (plan key) and
context. Every published array is a `member_view_native_array` Array (the root of its
base chain) or a fresh empty Array, so an array starting at a held block's first byte
is the published object or keeps it alive: its identity is not reused while it exists;
`_prob_ab` and the fingerprint rows are pinned by the owner. A miss resolves the route
first, admits X, then imports (the old door admitted X before it read the machines).

SERIAL BY NATURE: one public call drives one member operation; the member runs the
machines, the epilogues and the casts across the cores / on the GPU.
"""
from std.math import isinf, isnan
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family, admit_family_copied, admit_family_fold_meta, admit_family_weights
from bindings.classical_arrays_door import classical_address
from bindings.classical_labels_door import classical_encode_labels
from core.device_rows_door_run import DoorRowsStore
from bindings.family_common_pack import family_array
from bindings.family_common_unpack import family_repr
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.label_admission_native_unpack import labels_primitive_kind
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.member_class_weight_unpack import member_cw_fill_plan, member_cw_kind_accepted
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view, member_held_object_extra,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze_any, fitted_frozen_any
from bindings.classical_pandas_door import classical_admit_value
from core.admitted_input import admitted_f64_overflow_refuse
from core.neighbors_native_driver import XnDriver
from neighbors.fp_run import FpRows, fp_admit_run
from bindings.py_balanced import py_call, py_contains, py_fields, py_get, py_item, py_setitem, py_type
from bindings.py_scalars import builtin_types
from bindings.family_common_pack import family_call
from bindings.svc_common_unpack import (
    svc_builtins, svc_field, svc_float, svc_has, svc_int, svc_read_f32, svc_shape_of, svc_truthy,
)
from bindings.svc_kernel_params_unpack import svm_settings_unpack, svm_scale_gamma_admit, _kernel_code
from bindings.svc_kernel_rows_unpack import (
    _SvmQuery, _svm_fit_admit, _svm_fit_host_rows, _svm_x_scan, _svm_query, svm_device_ok,
)
from bindings.svm_fp_kernel_door import (
    SvmFpFit, SvmFpFitted, svm_fp_fit_rows, svm_fp_fitted, svm_fp_query_rows, svm_fp_publish, svm_fp_xn_connection,
    svm_fp_cross_width,
)
from bindings.svm_keys_unpack import svm_keys
from bindings.fingerprint_input_unpack import FpInput
from bindings.admitted_input_unpack import AdmittedBuf
from bindings.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once
from bindings.member_kernel_svm_boundary_door import (
    kernel_svm_member_route, kernel_svm_member_words, kernel_svm_member_state,
)
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_DECISION, MEMBER_OP_PREDICT_PROBA,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FAMILY,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_HOME_DEVICE,
    MEMBER_ENTRY_TESTS, MEMBER_FAMILY_QUERY,
)
from core.member_class_weight import MEMBER_CW_INVALID
from core.member_families import MEMBER_FAMILY_KERNEL_SVM
from core.svc_native_api import SvcDrivers
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from x_neighbors.fp_cells import FP_MINMAX

# svm/kernel_svm_member.mojo's words and block names (its docstring; plain words here so the
# adapter does not compile the member's module).
comptime _KIND_SVC = 0
comptime _KIND_SVR = 1
comptime _PRECOMPUTED = 4
comptime _B_SUPPORT = MEMBER_BLOCK_FAMILY
comptime _B_VECTORS = MEMBER_BLOCK_FAMILY + 1
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 2
comptime _B_N_SUPPORT = MEMBER_BLOCK_FAMILY + 3
comptime _B_N_ITER = MEMBER_BLOCK_FAMILY + 4
comptime _B_MACHINES = MEMBER_BLOCK_FAMILY + 5
comptime _B_PROB = MEMBER_BLOCK_FAMILY + 6
comptime _B_MACHINE0 = MEMBER_BLOCK_FAMILY + 16
comptime _FIT_LABEL_PAIR = 1        # KSVM_FIT_LABEL_PAIR
comptime _FIT_FP_TANIMOTO = 2       # KSVM_FIT_FP_TANIMOTO
comptime _FIT_FP_MINMAX = 4         # KSVM_FIT_FP_MINMAX
comptime _FIT_FP_ADMITTED = 8       # KSVM_FIT_FP_ADMITTED
comptime _QUERY_WORDS = -1          # KSVM_QUERY_WORDS
comptime _Q_OVO = 1                 # KSVM_Q_OVO
comptime _Q_TIES = 2                # KSVM_Q_TIES
comptime _Q_LOG = 4                 # KSVM_Q_LOG
comptime _QUERY_COEF = 1            # KSVM_QUERY_COEF
# The queries of SVC (the old door's SVC_QUERY_*).
comptime SVC_QUERY_DECISION = 0
comptime SVC_QUERY_CODES = 1
comptime SVC_QUERY_PROBA = 2
comptime SVC_QUERY_LOG_PROBA = 3

comptime _DEV636_Y = "mojolearn SVC: y contains a non-finite value (DEVIATION 636: a NaN or inf cannot be fitted; a computed NaN carries a vendor-specific payload and cannot sit in a hashed stage)"
# The member's label-pair refusals (svm/kernel_svm_member.mojo `_fit_svc`), which the adapter words as the old door
# did (bindings/svc_kernel_fit_unpack.mojo `svc_fit_refused`: the values' Python reprs, the classes' reprs).
comptime _PAIR_BINARY = "RuntimeError: mojolearn SVC: the solver's label pair ("
comptime _PAIR_CODES = "RuntimeError: mojolearn SVC: the solver's label pair for class codes ("


# ---------------------------------------------------------------- the route, the words, the views


def _ksvm_fp_admit_released(xn: XnDriver, counts: FpRows, name: String) raises:
    """`fp_admit_run` with the GIL released, in a function of its own for the same reason as `_ksvm_released`
    (the fit's fingerprint owner `fp`, whose words the admission reads, stays alive on the raise edge)."""
    with GILReleased(Python()):
        fp_admit_run(xn, counts, name)


def _ksvm_released(member: MemberRef, operation: Int, mut call: MemberCall) raises:
    """RUN of one member operation with the GIL released, in a function of its own (THE SAFETY RULES
    obligation 1 and its doubt 1, bindings/member_held_view_door.mojo; w7 round 3 safety, lane R3-SVM): the
    caller's Python-holding locals (the hold view and its keeper, X's owners, the result) stay alive across
    this call on every path, the raise edge included, so none is destroyed (a Py_DECREF) inside the window."""
    with GILReleased(Python()):
        _ = member_call(member, operation, call)


def _ksvm_plan(model: PythonObject, binding: PythonObject, kind: Int, fp: Bool, context: PythonObject,
    mut route_pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the plan its held state
    was made with (a refit or a query resolves nothing), else resolved ONCE
    here (`kernel_svm_member_route`: the binding's SVC / SVR tables, its
    vendor; `member_resolve_family`). A fingerprint kernel also needs the
    x_neighbors table (route.fourth), connected once per route (the old door
    connected it per fit and per query). `params` is the caller's."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        route_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
    else:
        var pins = PythonObject(None)
        plan.family = MEMBER_FAMILY_KERNEL_SVM
        plan.kind = kind
        # -1: gamma='scale''s binding check is the door's own (`svm_scale_gamma_admit`), at its place.
        plan.route = kernel_svm_member_route(binding, kind == _KIND_SVC, -1, pins)
        plan.member = member_resolve_family(MEMBER_FAMILY_KERNEL_SVM, plan.route)
        route_pins = pins
    if fp:
        _ksvm_fp_route(model, context, plan, route_pins)
    return plan^


def _ksvm_fp_route(model: PythonObject, context: PythonObject, mut plan: MemberPlan,
    mut route_pins: PythonObject) raises:
    """A fingerprint kernel's x_neighbors table in route.fourth (its pins
    added to the route's), unless the route already holds it."""
    if plan.route.has_fourth:
        return
    var xn = svm_fp_xn_connection(model, context)
    plan.route.fourth = EntryRef(xn.driver.entry, entry_ref_word(plan.route.mode, plan.route.vendor,
                                                                 XN_OPERATION_COUNT))
    plan.route.has_fourth = True
    route_pins = Python.tuple(route_pins, xn.provider)


def _ksvm_drivers(plan: MemberPlan) -> SvcDrivers:
    """The SVC tables of the plan's route (the member's `_drivers`; the old
    door's `svc_connection(binding).drivers`)."""
    var route = plan.route
    return SvcDrivers(route.entry.call, route.second.call if route.has_second else route.entry.call, route.has_second)


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _view(pin: PythonObject, address: Int, rows: Int, cols: Int, typestr: String, readonly: Bool,
          context: PythonObject) raises -> PythonObject:
    """A public fitted array over a state block (`cols` 0: 1-D), a view
    pinned by the owner `pin`; an empty one a fresh empty Array, as the old
    PACK built it."""
    if rows * (1 if cols == 0 else cols) == 0:
        return family_array(Python.tuple(rows) if cols == 0 else Python.tuple(rows, cols), typestr, context)
    return member_view_native_array(pin, address, rows, cols, typestr, context, readonly)


def _view2(pin: PythonObject, address: Int, rows: Int, cols: Int, typestr: String, readonly: Bool,
           context: PythonObject) raises -> PythonObject:
    """`_view` of a 2-D array whose column count may be 0 (an empty block of
    a (rows, 0) shape: a fresh Array of that shape)."""
    if rows * cols == 0:
        return family_array(Python.tuple(rows, cols), typestr, context)
    return member_view_native_array(pin, address, rows, cols, typestr, context, readonly)


def _address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one:
    a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _ksvm_key(fields: PythonObject, classifier: Bool, precomputed: Bool, mut keys: List[Int],
              mut words: List[Float64], context: PythonObject) raises:
    """THE HOLD KEY (module docstring) of the fields as they are now, in THE
    OBJECT FORM (bindings/member_held_view_door.mojo `member_held_key`): each
    compared array by its data address AND its identity (the field object the
    address is read from). A field that cannot be read leaves no key (a miss:
    the import then raises the fields' own refusal)."""
    var nk = svm_keys()
    try:
        var pairs = py_get(fields, nk[].k__pairs) if classifier else PythonObject(None)
        if pairs is None:
            var dual = py_get(fields, nk[].k_dual_coef_)
            member_held_key(keys, dual, _address(dual))
            var rows = py_get(fields, nk[].k_support_ if precomputed else nk[].k_support_vectors_)
            member_held_key(keys, rows, _address(rows))
            words.append(svc_read_f32(py_get(fields, nk[].k_intercept_), 0))
            if classifier:
                words.append(svc_float(py_get(fields, nk[].k__label0)))
                words.append(svc_float(py_get(fields, nk[].k__label1)))
            words.append(Float64(svc_int(py_get(fields, nk[].k_n_support_))))
        else:
            for q in range(len(pairs)):  # driver-loop: over the class pairs (the fields the old query read)
                var pair = pairs[q]
                var dual = py_get(pair, nk[].k_dual)
                member_held_key(keys, dual, _address(dual))
                var rows = py_get(pair, nk[].k_support if precomputed else nk[].k_sv)
                member_held_key(keys, rows, _address(rows))
                words.append(svc_float(py_item(pair, nk[].k_b)))
                words.append(Float64(Int(py=py_item(pair, nk[].k_i))))
                words.append(Float64(Int(py=py_item(pair, nk[].k_j))))
        words.append(svc_float(py_get(fields, nk[].k__gamma)))
        # The kernel settings the old query read per call (f2ed0dbf1e bindings/svc_kernel_query_unpack.mojo
        # `svc_predict_settings` :42-48; bindings/svc_kernel_svr_unpack.mojo `svr_query_unpack` :213-252: SVR's
        # degree / coef0 for 'poly' and 'sigmoid' only), as `_ksvm_import_words` reads them: a hand-written
        # `_hp_*` (or a `_validate_params()` after set_params) is a miss and one import with it, as the old door
        # saw it. w7 round 2 (R2-SVM): before, they were the held state's as fitted.
        words.append(Float64(_kernel_code(fields, context)))
        var degree_read = classifier
        if not classifier:
            var name = String(svc_field(fields, nk[].k__hp_kernel, "_hp_kernel"))
            degree_read = name == "poly" or name == "sigmoid"
        if degree_read:
            words.append(Float64(svc_int(svc_field(fields, nk[].k__hp_degree, "_hp_degree"))))
            words.append(svc_float(svc_field(fields, nk[].k__hp_coef0, "_hp_coef0")))
        words.append(svc_float(svc_field(fields, nk[].k__hp_cache_size, "_hp_cache_size")))
        # (wave 6 lane ANC: `_prob_ab`'s identity is no longer a word every query compares: only predict_proba /
        # predict_log_proba read it, so it is the owner's extra key, compared by them alone (`_ksvm_lookup`).)
        if precomputed:
            # The fingerprint rows: the owner pins them (case (b) of THE OBJECT FORM), None for 'precomputed'.
            var fp_rows = py_get(fields, PythonObject("_fp_kernel_rows"))
            member_held_key(keys, fp_rows, _address(fp_rows))
    except:
        keys = List[Int]()
        words = List[Float64]()


#: The extra key of an SVC state that holds no sigmoid block (wave 6 lane ANC): an address no field reads as
#: (`_address` gives -1 or a data address) and identity 0, so a probability query never hits it.
comptime _PROB_UNHELD = -2


def _ksvm_key_keep(owner: PythonObject, fields: PythonObject, classifier: Bool, precomputed: Bool,
                   pins: PythonObject, prob_held: Bool, context: PythonObject) raises:
    """STEP 2 of THE OBJECT FORM, once the fitted fields are published (fit or
    import, never per query): the key of the fields as published (each
    published array is a `member_view_native_array` Array, the root of its
    base chain, or a fresh empty Array; the fingerprint rows and `_prob_ab`
    are pinned), its scalar words, and `pins` (the route's at entry 0;
    `_prob_ab` and the fingerprint rows the key names by identity). An SVC
    owner's EXTRA key 0 (wave 6 lane ANC): `_prob_ab` (address -1, its
    identity) when the state holds its sigmoid block (`prob_held`), else
    (`_PROB_UNHELD`, 0); compared by the probability queries only."""
    var keys = List[Int]()
    var words = List[Float64]()
    _ksvm_key(fields, classifier, precomputed, keys, words, context)
    var extras = List[Int](capacity=2)
    if classifier:
        if prob_held:
            var nk = svm_keys()
            member_held_key(extras, py_get(fields, nk[].k__prob_ab), -1)
        else:
            extras.append(_PROB_UNHELD)
            extras.append(0)
    member_held_view_identify(owner, keys, extras)
    var native = owner.downcast_value_ptr[MemberHeldOwner]()
    native[].words = words^
    native[].pins = pins


def _ksvm_import_words(fields: PythonObject, kind: Int, context: PythonObject) raises -> List[Float64]:
    """The NEW words of an import: the settings the old query read per call
    (the kernel code, degree, coef0 and cache size: SVC's for every kernel,
    SVR's degree / coef0 only for 'poly' and 'sigmoid', as `svr_query_unpack`);
    C 1.0 (only a fit reads it; NEW refuses a C <= 0); probability from
    `_prob_ab` (the capabilities of an unfitted state only). The fitted gamma,
    labels and machines are the import's blocks."""
    var nk = svm_keys()
    var words = List[Float64](length=17, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(_kernel_code(fields, context))
    words[2] = 3.0
    if kind == _KIND_SVC:
        words[2] = Float64(svc_int(svc_field(fields, nk[].k__hp_degree, "_hp_degree")))
        words[3] = svc_float(svc_field(fields, nk[].k__hp_coef0, "_hp_coef0"))
    else:
        var name = String(svc_field(fields, nk[].k__hp_kernel, "_hp_kernel"))
        if name == "poly" or name == "sigmoid":
            words[2] = Float64(svc_int(svc_field(fields, nk[].k__hp_degree, "_hp_degree")))
            words[3] = svc_float(svc_field(fields, nk[].k__hp_coef0, "_hp_coef0"))
    words[6] = 1.0
    words[11] = svc_float(svc_field(fields, nk[].k__hp_cache_size, "_hp_cache_size"))
    words[12] = 1.0 if (kind == _KIND_SVC and py_get(fields, nk[].k__prob_ab) is not None) else 0.0
    return words^


def _ksvm_pack(model: PythonObject, fields: PythonObject, context: PythonObject, binding: PythonObject,
    plan: MemberPlan, state: Int, route_pins: PythonObject, fp_owner: PythonObject, fit: Bool, copied: Bool,
    classes: PythonObject, fp: SvmFpFit) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write; its key completed once the fields are published) and point the
    fitted arrays at the state's blocks. `fit`: every fitted field in the old
    PACK's order (`svc_fit_pack` / `svr_fit_pack`), the probability fields,
    then `svm_fp_publish(fp)`; else (an import) the array fields re-pointed
    to the new state's views, nothing else written. Returns the owner."""
    var nk = svm_keys()
    var classifier = plan.kind == _KIND_SVC
    var precomputed = Int(plan.params[1]) == _PRECOMPUTED
    var finger = fp_owner is not None
    var call = MemberCall(plan.route, state)
    var k = 0
    var gamma = 0.0
    var machines = 0
    var total = 0
    var cols = 0
    var label0 = 0.0
    var label1 = 1.0
    var probability = False
    var table = List[Float64]()
    var parts = List[MemberMatrix]()
    var support = MemberMatrix()
    var vectors = MemberMatrix()
    var dual = MemberMatrix()
    var intercept = MemberMatrix()
    var n_support = MemberMatrix()
    var n_iter = MemberMatrix()
    var prob = MemberMatrix()
    try:
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_export(plan, call, MEMBER_BLOCK_SCALARS).data)
        k = Int(s[1])
        gamma = s[2]
        machines = Int(s[3])
        total = Int(s[4])
        cols = Int(s[5])
        label0 = s[6]
        label1 = s[7]
        probability = s[8] != 0.0
        var t = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_export(plan, call, _B_MACHINES).data)
        table = List[Float64](length=4 * machines, fill=0.0)
        for i in range(4 * machines):  # small-loop(the machine table: four words per machine)
            table[i] = t[i]
        if machines > 1:
            for q in range(machines):  # driver-loop: over the class pairs (their three blocks)
                parts.append(_export(plan, call, _B_MACHINE0 + 3 * q))
                parts.append(_export(plan, call, _B_MACHINE0 + 3 * q + 1))
                parts.append(_export(plan, call, _B_MACHINE0 + 3 * q + 2))
        support = _export(plan, call, _B_SUPPORT)
        if not finger:
            vectors = _export(plan, call, _B_VECTORS)
        dual = _export(plan, call, _B_DUAL)
        intercept = _export(plan, call, MEMBER_BLOCK_INTERCEPT)
        n_support = _export(plan, call, _B_N_SUPPORT)
        n_iter = _export(plan, call, _B_N_ITER)
        if probability and fit:
            prob = _export(plan, call, _B_PROB)
    except error:
        member_free(plan, call)
        raise error^
    # STEP 1 of THE OBJECT FORM: the owner, no key yet (`_ksvm_key_keep` keys it once the fields are published).
    var owner = member_held_object_keep(model, binding, context, route_pins, plan, state, List[Float64]())
    # Every view is writable here, as the old PACK's fresh arrays were: the arrays the old resident lease froze
    # are made read-only by the query that opens the state's device lease (`_ksvm_freeze`), as the old lease did.
    var multi = classifier and k > 2
    # wave 6 lane ANC: an import of a kernel other than 'precomputed' may hold no support indices (one it could
    # not admit; none is read by such a state's queries): the member exports them empty, and the fields keep them.
    var support_held = support.rows > 0 or total == 0
    # Every public array is built before the first field is written (the old PACK's rule).
    var support_a = PythonObject(None)
    if support_held:
        support_a = _view(owner, support.data, total, 0, "<i4",
            _ksvm_prior_readonly(fields, nk[].k_support_, fit), context)
    var vectors_a = PythonObject(None)
    if not finger:
        vectors_a = _view2(owner, vectors.data, total, cols, "<f4",
            _ksvm_prior_readonly(fields, nk[].k_support_vectors_, fit), context)
    var dual_a = _view2(owner, dual.data, (k - 1) if multi else 1, total, "<f4",
        _ksvm_prior_readonly(fields, nk[].k_dual_coef_, fit), context)
    # wave 6 lane ANC (audit of af5be90bee): a multiclass import that holds none of the six top-level blocks has
    # an EMPTY intercept block (its words pointer 0): a view of `machines` words over it raised "a fitted block has
    # no words" (member_view_array_pack.mojo `member_view_native_array`) before the re-point could skip it, so
    # every such query was refused. Built only when held (always at a fit and for one machine).
    var intercept_held = intercept.cols == machines
    var intercept_a = PythonObject(None)
    if intercept_held:
        intercept_a = _view(owner, intercept.data, machines, 0, "<f4",
            _ksvm_prior_readonly(fields, nk[].k_intercept_, fit), context)
    var pair_arrays = Python.list()
    if multi:
        # An import re-point keeps each replaced field's read-only flag (`_ksvm_prior_readonly`; lane LEFTOVERS'
        # rule, 32bd64b0c6): one read of `_pairs` per miss, none at a fit.
        var prior_pairs = PythonObject(None) if fit else py_get(fields, nk[].k__pairs)
        for q in range(machines):  # driver-loop: over the class pairs (their three public views)
            var n_sv = Int(table[4 * q + 3])
            var prior_pair = PythonObject(None)
            if not fit:
                prior_pair = prior_pairs[q]
            var d = parts[3 * q]
            var v = parts[3 * q + 1]
            var u = parts[3 * q + 2]
            # (wave 6 lane ANC: a pair support the import could not hold exports empty: None, not re-pointed)
            var u_view = PythonObject(None)
            if u.rows > 0 or n_sv == 0:
                u_view = _view(owner, u.data, n_sv, 0, "<i4",
                    _ksvm_prior_readonly(prior_pair, nk[].k_support, fit), context)
            _ = py_call(pair_arrays.append, Python.tuple(
                _view2(owner, d.data, 1, n_sv, "<f4", _ksvm_prior_readonly(prior_pair, nk[].k_dual, fit), context),
                _view2(owner, v.data, n_sv, v.cols, "<f4", _ksvm_prior_readonly(prior_pair, nk[].k_sv, fit), context),
                u_view))
    if not fit:
        # THE IMPORT: re-point the array fields to the new state's views (the L1 recipe).
        if multi:
            var pairs = py_get(fields, nk[].k__pairs)
            for q in range(machines):  # driver-loop: over the class pairs (re-pointed views)
                var pair = pairs[q]
                py_setitem(pair, nk[].k_dual, pair_arrays[q][0])
                py_setitem(pair, nk[].k_sv, pair_arrays[q][1])
                if pair_arrays[q][2] is not None:
                    py_setitem(pair, nk[].k_support, pair_arrays[q][2])
            if not intercept_held:
                # wave 6 lane ANB: the public miss imported none of the six top-level blocks (one of those fields,
                # which no query reads, could not be admitted: member_kernel_svm_boundary_door.mojo `top`), so
                # the state holds none of them and none is re-pointed: the fields stay as the model has them.
                _ksvm_key_keep(owner, fields, classifier, precomputed, Python.tuple(route_pins, fp_owner,
                                                                                    py_get(fields, nk[].k__prob_ab)),
                               probability, context)
                return owner
            py_setitem(fields, nk[].k_n_support_, _view(owner, n_support.data, k, 0, "<i4",
                _ksvm_prior_readonly(fields, nk[].k_n_support_, fit), context))
            py_setitem(fields, nk[].k_n_iter_, _view(owner, n_iter.data, machines, 0, "<i4",
                _ksvm_prior_readonly(fields, nk[].k_n_iter_, fit), context))
        py_setitem(fields, nk[].k_intercept_, intercept_a)
        if support_held:
            py_setitem(fields, nk[].k_support_, support_a)
        if not finger:
            py_setitem(fields, nk[].k_support_vectors_, vectors_a)
        py_setitem(fields, nk[].k_dual_coef_, dual_a)
        _ksvm_key_keep(owner, fields, classifier, precomputed, Python.tuple(route_pins, fp_owner,
                                                                            py_get(fields, nk[].k__prob_ab)),
                       probability, context)
        return owner
    var prob_ab = Python.list()
    var prob_a = PythonObject(None)
    var prob_b = PythonObject(None)
    if probability:
        var pairs = k * (k - 1) // 2
        var ab = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=prob.data)
        prob_a = family_array(Python.tuple(PythonObject(pairs)), "<f8", context)
        prob_b = family_array(Python.tuple(PythonObject(pairs)), "<f8", context)
        var pa = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(prob_a)))
        var pb = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(prob_b)))
        for q in range(pairs):  # driver-loop: over the class pairs (their sigmoid parameters)
            _ = py_call(prob_ab.append, Python.tuple(PythonObject(ab[2 * q]), PythonObject(ab[2 * q + 1])))
            pa[q] = ab[2 * q]
            pb[q] = ab[2 * q + 1]
    if not classifier:
        # `svr_fit_pack`'s order.
        py_setitem(fields, nk[].k_input_copied_, PythonObject(copied))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        py_setitem(fields, nk[].k_n_support_, PythonObject(total))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(MutPointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=n_iter.data)[0])))
        py_setitem(fields, nk[].k_intercept_, intercept_a)
        py_setitem(fields, nk[].k_support_, support_a)
        py_setitem(fields, nk[].k_support_vectors_, vectors_a)
        py_setitem(fields, nk[].k_dual_coef_, dual_a)
        py_setitem(fields, nk[].k__gamma, PythonObject(gamma))
    elif multi:
        # `svc_fit_pack`'s order for more than two classes.
        var pairs_list = Python.list()
        var iters = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=n_iter.data)
        for q in range(machines):  # driver-loop: over the class pairs (one fitted machine each)
            var pair = Python.dict()
            py_setitem(pair, nk[].k_i, PythonObject(Int(table[4 * q])))
            py_setitem(pair, nk[].k_j, PythonObject(Int(table[4 * q + 1])))
            py_setitem(pair, nk[].k_dual, pair_arrays[q][0])
            py_setitem(pair, nk[].k_sv, pair_arrays[q][1])
            py_setitem(pair, nk[].k_support, pair_arrays[q][2])
            py_setitem(pair, nk[].k_b, PythonObject(table[4 * q + 2]))
            py_setitem(pair, nk[].k_n_iter, PythonObject(Int(iters[q])))
            _ = py_call(pairs_list.append, pair)
        var n_support_a = _view(owner, n_support.data, k, 0, "<i4", False, context)
        var n_iter_a = _view(owner, n_iter.data, machines, 0, "<i4", False, context)
        py_setitem(fields, nk[].k_input_copied_, PythonObject(copied))
        py_setitem(fields, nk[].k_classes_, classes)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        py_setitem(fields, nk[].k__pairs, pairs_list)
        py_setitem(fields, nk[].k_support_, support_a)
        py_setitem(fields, nk[].k_support_vectors_, vectors_a)
        py_setitem(fields, nk[].k_dual_coef_, dual_a)
        py_setitem(fields, nk[].k_intercept_, intercept_a)
        py_setitem(fields, nk[].k_n_support_, n_support_a)
        py_setitem(fields, nk[].k_n_iter_, n_iter_a)
        py_setitem(fields, nk[].k__gamma, PythonObject(gamma))
        py_setitem(fields, nk[].k__label0, PythonObject(0.0))
        py_setitem(fields, nk[].k__label1, PythonObject(1.0))
    else:
        # `svc_fit_pack`'s order for two classes: the binary machine's arrays.
        py_setitem(fields, nk[].k_input_copied_, PythonObject(copied))
        if py_contains(fields, nk[].k__pairs):
            _ = family_call(fields.pop, PythonObject("_pairs"), PythonObject(None))
        py_setitem(fields, nk[].k_classes_, classes)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        py_setitem(fields, nk[].k_n_support_, PythonObject(total))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(Int(MutPointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=n_iter.data)[0])))
        py_setitem(fields, nk[].k_intercept_, intercept_a)
        py_setitem(fields, nk[].k_support_, support_a)
        py_setitem(fields, nk[].k_support_vectors_, vectors_a)
        py_setitem(fields, nk[].k_dual_coef_, dual_a)
        py_setitem(fields, nk[].k__gamma, PythonObject(gamma))
        py_setitem(fields, nk[].k__label0, PythonObject(label0))
        py_setitem(fields, nk[].k__label1, PythonObject(label1))
    if classifier:
        if probability:
            py_setitem(fields, nk[].k__prob_ab, prob_ab)
            py_setitem(fields, nk[].k_probA_, prob_a)
            py_setitem(fields, nk[].k_probB_, prob_b)
        elif py_contains(fields, nk[].k__prob_ab):
            _ = family_call(fields.pop, PythonObject("_prob_ab"), PythonObject(None))
    svm_fp_publish(fields, fp, context)  # lane chem-graph-3: one compare, one dictionary read per fit
    _ksvm_key_keep(owner, fields, classifier, precomputed, Python.tuple(route_pins, fp_owner,
                                                                        py_get(fields, nk[].k__prob_ab)),
                   probability, context)
    return owner


def _ksvm_lookup(model: PythonObject, fields: PythonObject, binding: PythonObject, kind: Int, precomputed: Bool,
    fp: Bool, context: PythonObject, mut route_pins: PythonObject, proba: Bool = False) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD, first half (no refusal of a field here): the
    held state while the fields the old queries read are still its own (THE
    HOLD KEY: one record read and its compares). On a miss (unpickle, load,
    clone, an assigned array or scalar) `published` is False and `plan` is
    the estimator's route plan (`_ksvm_plan`: the held route, else resolved
    once; `fp` adds the x_neighbors table), so the query admits X on the
    route's rules BEFORE `_ksvm_import` reads the fitted fields: the old
    door admitted X before it read the machines' fields."""
    var keys = List[Int]()
    var words = List[Float64]()
    _ksvm_key(fields, kind == _KIND_SVC, precomputed, keys, words, context)
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published and proba:
        # predict_proba / predict_log_proba (wave 6 lane ANC): `_prob_ab` is still the one the state's sigmoid
        # block was read from (extra key 0; a state without that block never matches): one more compare, these
        # two queries only. The other queries never read `_prob_ab` (the old door did not either).
        var nk = svm_keys()
        var ab = py_get(fields, nk[].k__prob_ab)
        if not member_held_object_extra(held, 0, ab, -1):
            held.published = False
    if not held.published:
        held.plan = _ksvm_plan(model, binding, kind, fp, context, route_pins)
    return held^


def _ksvm_import(model: PythonObject, fields: PythonObject, binding: PythonObject, kind: Int,
    fitted: SvmFpFitted, route_pins: PythonObject, context: PythonObject, mut held: MemberHeldView,
    proba: Bool = False) raises:
    """UNPACK of THE VIEW HOLD, second half, on a miss of `_ksvm_lookup`: the
    fitted fields imported ONCE (`kernel_svm_member_state`) into a state of
    `held.plan`, kept, and the array fields re-pointed to the new state's
    views (`_ksvm_pack`). `proba`: a probability query (`_prob_ab` read as
    the old door read it there; any other query holds it only when it reads
    whole)."""
    held.plan.params = _ksvm_import_words(fields, kind, context)
    var state = kernel_svm_member_state(model, fields, context, svc_builtins(), held.plan, query=True, proba=proba)
    var owner = _ksvm_pack(model, fields, context, binding, held.plan, state, route_pins, fitted.owner, False, False,
                           PythonObject(None), SvmFpFit())
    held.state = state
    held.keeper = owner
    held.published = True


def _ksvm_prior_readonly(container: PythonObject, key: PythonObject, fit: Bool) raises -> Bool:
    """The read-only flag an import re-point keeps (lane LEFTOVERS' rule, 32bd64b0c6; lane R2-SAVE c54203e38c):
    True when `fit` is False and the field `key` of `container` (the fields, or one `_pairs` entry) it replaces is
    an exact mojolearn Array marked read-only (an unpickled model whose query froze it before the pickle,
    `_ksvm_freeze`, holds a read-only Array, which the old queries read as it was). A fit publishes writable views.
    One field read per re-pointed array at a miss; a hit reads nothing."""
    if fit:
        return False
    var prior = py_get(container, key)
    return fitted_frozen_any(prior)  # the native slot by identity, never `bool()` of a stored flag (TFIX3-B)


def _ksvm_freeze(fields: PythonObject, classifier: Bool) raises:
    """THE OLD LEASE'S READ-ONLY RULE (bindings/fitted_resident_door.mojo at
    f2ed0dbf1e, `fitted_resident_lease`): the query that opened the state's
    device lease (the member says so in `call.value`, once per state) makes
    the arrays the lease mirrors read-only, as the old door froze them at
    its first resident query: the binary machine's (and SVR's) dual_coef_
    and support_vectors_, or each `_pairs` entry's dual and sv. After a hit
    or an import they are this state's own views (or the fresh empty Arrays
    of an empty machine, which the old lease froze too)."""
    var nk = svm_keys()
    var pairs = py_get(fields, nk[].k__pairs) if classifier else PythonObject(None)
    if pairs is None:
        _ = fitted_freeze_any(py_get(fields, nk[].k_dual_coef_))
        _ = fitted_freeze_any(py_get(fields, nk[].k_support_vectors_))
        return
    for q in range(len(pairs)):  # driver-loop: over the class pairs (once per state: the lease's mirrors)
        var pair = pairs[q]
        _ = fitted_freeze_any(py_get(pair, nk[].k_dual))
        _ = fitted_freeze_any(py_get(pair, nk[].k_sv))


# ---------------------------------------------------------------- fit


struct _SvcLabelsUnpacked(Movable):
    """The fit's one label encoding: the class list, the int32 code of every
    row, and the binary solver's label pair (p0, p1): the numeric classes'
    values, else (0.0, 1.0)."""
    var classes: PythonObject
    var codes: PythonObject
    var p0: Float64
    var p1: Float64

    def __init__(out self, classes: PythonObject, codes: PythonObject, p0: Float64, p1: Float64):
        self.classes = classes
        self.codes = codes
        self.p0 = p0
        self.p1 = p1


def _svc_labels(y: PythonObject, context: PythonObject) raises -> _SvcLabelsUnpacked:
    """`svc_labels_unpack` (the old door's, its refusals in order): the 1-D
    test, the one label encoder, the class count. The binary solver's float32
    labels are now made by the member from the codes and the pair
    (KSVM_FIT_LABEL_PAIR): the old door's float32 y of numeric classes holds
    exactly the two classes' values, so its finite test (_DEV636_Y) is the
    test of those two words, with no pass over y."""
    var shape = PythonObject(None)
    var classes = PythonObject(None)
    var codes = PythonObject(None)
    try:
        shape = svc_shape_of(y, context)
        if len(shape) == 1:
            var encoded = classical_encode_labels(y, context)
            classes = encoded.classes
            codes = encoded.codes
    except error:
        if String(error).find("NaN label") < 0:
            raise error
        raise Error(_DEV636_Y)
    if len(shape) != 1:
        raise Error("mojolearn SVC: y must be 1-D, got " + String(len(shape)) + "-D shape " + family_repr(shape))
    if len(classes) < 2:
        raise Error("mojolearn SVC: y has " + String(len(classes)) + " class; at least two are needed")
    if len(classes) > 2:
        return _SvcLabelsUnpacked(classes, codes, 0.0, 1.0)
    var real = True
    for i in range(len(classes)):  # small-loop(classes: the two labels)
        if labels_primitive_kind(py_type(classes[i]), context) < 2:
            real = False
    if not real:
        # non-numeric labels: the solver sees each row's code, 0.0 or 1.0
        return _SvcLabelsUnpacked(classes, codes, 0.0, 1.0)
    var p0 = svc_float(classes[0])
    var p1 = svc_float(classes[1])
    var w0 = Float64(Float32(p0))
    var w1 = Float64(Float32(p1))
    # The old cast's verdict, in its order (core/admitted_input.mojo `admitted_cast_f32`): a finite class value
    # whose float32 word is an infinity (only a float64 y holds one) is the overflow refusal of y's one column;
    # then a non-finite word is DEVIATION 636.
    if (isinf(w0) and not isinf(p0)) or (isinf(w1) and not isinf(p1)):
        admitted_f64_overflow_refuse(0)
    if isinf(w0) or isnan(w0) or isinf(w1) or isnan(w1):
        raise Error(_DEV636_Y)
    return _SvcLabelsUnpacked(classes, codes, p0, p1)


def _ksvm_pair_words(text: String, labels: _SvcLabelsUnpacked, pair: List[Float64]) raises -> String:
    """A refused SVC fit's words (refusal path only): the member's label-pair
    refusals in the old door's words (bindings/svc_kernel_fit_unpack.mojo
    `svc_fit_refused`): two classes, the solver's pair (the member wrote it
    into `pair`) and the host's (p0, p1) by their Python reprs; more classes,
    the two classes (the member wrote their codes into `pair`) by their
    reprs. Any other refusal is returned as it is."""
    if text.startswith(_PAIR_BINARY):
        return (String(_PAIR_BINARY) + family_repr(PythonObject(pair[0])) + ", " + family_repr(PythonObject(pair[1]))
                + ") does not match the host's sorted unique (" + family_repr(PythonObject(labels.p0)) + ", "
                + family_repr(PythonObject(labels.p1)) + "); the class mapping cannot be trusted")
    if text.startswith(_PAIR_CODES):
        return ("RuntimeError: mojolearn SVC: the solver's label pair for classes ("
                + family_repr(labels.classes[Int(pair[0])]) + ", " + family_repr(labels.classes[Int(pair[1])])
                + ") is not (0.0, 1.0); the class mapping cannot be trusted")
    return text


def _fit_x(mut call: MemberCall, fp: SvmFpFit, fold: DoorRowsStore, x_meta: ArrayMetadata, rows: Int, cols: Int):
    """FIT's X: the fingerprint rows (KSVM_FIT_FP_*), a DeviceRows fold
    (device-home base and index, MEMBER_ENTRY_TESTS), or the admitted host
    float32 C-order words."""
    if fp.metric >= 0:
        call.x = MemberMatrix(fp.address, fp.rows, fp.width, MEMBER_F32 if fp.metric == FP_MINMAX else MEMBER_U8)
        call.block |= (_FIT_FP_MINMAX if fp.metric == FP_MINMAX else _FIT_FP_TANIMOTO) | _FIT_FP_ADMITTED
    elif fold.active():
        var base = MemberMatrix(fold.base_id, fold.base_rows, cols)
        base.home = MEMBER_HOME_DEVICE
        var index = MemberMatrix(fold.index_id, fold.rows, 1, MEMBER_I64)
        index.home = MEMBER_HOME_DEVICE
        call.x = base
        call.row_index = index
    else:
        call.x = MemberMatrix(x_meta.source.addr, rows, cols)


def _fit_state(plan: MemberPlan, mut call: MemberCall) raises:
    """RUN: the member's FIT with the GIL released (the old door released it
    around its RUN); the new state freed on a refusal."""
    try:
        _ksvm_released(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^


def ksvm_public_fit(model: PythonObject, args: PythonObject, kind: Int, context: PythonObject) raises:
    """`SVC.fit(X, y, sample_weight)` / `SVR.fit(X, y, sample_weight)`;
    args = (binding, X, y, sample_weight). UNPACK in the old door's order,
    NEW + FIT of a new member state, PACK as views."""
    var fields = py_fields(model)
    var nk = svm_keys()
    var b = svc_builtins()
    var binding = args[0]
    var classifier = kind == _KIND_SVC
    var name = String("SVC") if classifier else String("SVR")
    # The route first: the old door connected the binding's tables before validation.
    var route_pins = PythonObject(None)
    var plan = _ksvm_plan(model, binding, kind, False, context, route_pins)
    var hp = svm_settings_unpack(model, fields, classifier, context)
    var entry = plan.route.has_second
    var fold = DoorRowsStore.none()
    var x_pin = ArrayPin()
    # lane chem-graph-3: kernel='tanimoto' / 'minmax' solve on their Gram matrix, made by the member from the
    # fingerprint rows admitted here (bindings/svm_fp_kernel_door.mojo); asked only when the settings say precomputed.
    var fp = SvmFpFit()
    var fp_rows = _no_fp_rows()
    if hp.precomputed:
        fp_rows = svm_fp_fit_rows(fields, args[1], name, context, fp)
    var fingerprint = fp.metric >= 0
    var x_meta: ArrayMetadata
    if fingerprint:
        _ksvm_fp_route(model, context, plan, route_pins)
        # The rows' own admission where the old door's Gram launch made it (`fp_pairs_run`'s `fp_admit_run`: the
        # MinMax counts checked once, before X, the labels and the weights), the GIL released as there; the
        # member then makes the Gram matrix without checking them again (KSVM_FIT_FP_ADMITTED).
        var counts = FpRows(fp.address, fp.address, fp.rows, fp.rows, fp.width, fp.metric)
        var xn = XnDriver(plan.route.fourth.call)
        _ksvm_fp_admit_released(xn, counts, name)
        # The Gram matrix's shape record (n x n; the member makes its words).
        x_meta = admit_family_fold_meta(fp.rows, fp.rows)
    else:
        x_meta = _svm_fit_admit(args[1], name, entry, context, fold, x_pin)
    # The Gram matrix is a fresh float32 C-order kernel the old admission never copied.
    var copied = False if fingerprint else (True if fold.active() else admit_family_copied(x_meta, args[1]))
    var n_rows = x_meta.shape[0]
    var n_cols = x_meta.shape[1]
    var labels = _SvcLabelsUnpacked(PythonObject(None), PythonObject(None), 0.0, 1.0)
    var targets = PythonObject(None)
    var k = 0
    if classifier:
        labels = _svc_labels(args[2], labels_scope(model, context))
        k = len(labels.classes)
        var n_y = Int(py=labels.codes.shape[0])
        if n_y != n_rows:
            raise Error("mojolearn SVC: y has " + String(n_y) + " entries, X has " + String(n_rows) + " rows")
    else:
        # `_as_targets`: y refused non-finite here, in scikit-learn's wording.
        var shape = svc_shape_of(args[2], context)
        if len(shape) != 1:
            raise Error("mojolearn SVR: y must be 1-D, got " + String(len(shape)) + "-D shape " + family_repr(shape))
        targets = admit_family(args[2], 1, "y", context, False, True,
                               refusal="Input y contains NaN or infinity (SVR).").array
        if Int(py=targets.shape[0]) != n_rows:
            raise Error("mojolearn SVR: y has " + String(Int(py=targets.shape[0])) + " entries, X has " + String(n_rows)
                        + " rows")
    if hp.precomputed and n_cols != n_rows:
        raise Error("mojolearn " + name + ": kernel='precomputed' needs the square n x n "
                    + "kernel matrix as X, got " + String(n_rows) + " x " + String(n_cols))
    # The device-X route: SVC one binary machine without probability, SVR any, on a computed kernel.
    var device_x = entry and not hp.precomputed and (not classifier or (k == 2 and not hp.probability))
    if fold.active() and not device_x:
        x_meta = _svm_fit_host_rows(args[1], context, x_pin)
        fold = DoorRowsStore.none()
    if not device_x:
        if not fingerprint:
            # A fingerprint fit's Gram matrix is tested by the member as it makes it (the door's same scan).
            _svm_x_scan(x_meta, name)
        svm_scale_gamma_admit(hp, _ksvm_drivers(plan), x_meta)
    var sw_pin = ArrayPin()
    var sw_address = 0
    if args[3] is not None:
        var weights = admit_family_weights(args[3], n_rows, False, context, sw_pin, True)
        sw_address = weights.source.addr
    var weighting = 0
    if classifier:
        var class_weight = py_get(fields, nk[].k_class_weight, PythonObject(None))
        if class_weight is not None:
            weighting = member_cw_kind_accepted(MEMBER_FAMILY_KERNEL_SVM, model, class_weight, b)
            if weighting < 0:
                weighting = MEMBER_CW_INVALID
    var words_plan = MemberPlan()
    words_plan.family = MEMBER_FAMILY_KERNEL_SVM
    words_plan.kind = kind
    words_plan.params = kernel_svm_member_words(fields, kind, hp, weighting)
    if classifier:
        # The class weight's refusals (the old `svm_weights_unpack`: after the sample weights) and a dict's
        # table over this fit's classes.
        _ = member_cw_fill_plan(words_plan, model, fields, labels.classes, context, b)
    plan.params = words_plan.params.copy()
    var call = member_new(plan)
    call.flags = MEMBER_ENTRY_TESTS
    _fit_x(call, fp, fold, x_meta, n_rows, n_cols)
    var pair: List[Float64] = [labels.p0, labels.p1]
    if classifier:
        call.y = MemberMatrix(Int(py=classical_address(labels.codes)), n_rows, 1, MEMBER_I32)
        call.classes = k
        if k == 2:
            call.block |= _FIT_LABEL_PAIR
        # Two classes: the label pair; on a label-pair refusal the member writes there what the old door's words
        # name (the solver's pair, or for more classes the two class codes).
        call.dst = MemberMatrix(Int(pair.unsafe_ptr()), 1, 2, MEMBER_F64)
    else:
        call.y = MemberMatrix(Int(py=classical_address(targets)), n_rows, 1)
    if sw_address != 0:
        call.weights = MemberMatrix(sw_address, n_rows, 1, MEMBER_F64)
    try:
        _fit_state(plan, call)
    except error:
        if classifier:
            raise Error(_ksvm_pair_words(String(error), labels, pair))
        raise error^
    # X (its pin or fold), the codes or targets, the weights and the pair are read by the fit only.
    _ = x_pin
    _ = sw_pin
    _ = targets
    _ = pair^
    _ = fp_rows^  # the fingerprint rows' admission record (its pin) through the fit, as the old Gram launch
    _ = _ksvm_pack(model, fields, context, binding, plan, call.state, route_pins, fp.keep if fingerprint
                   else PythonObject(None), True, copied, labels.classes, fp)
    _ = labels^


# ---------------------------------------------------------------- queries


def _query_x(mut call: MemberCall, q: _SvmQuery):
    """The query as the member reads it: the host words, or a DeviceRows fold
    (`x` the base store, `row_index` the fold's index store; the resident
    entry gathers and tests it)."""
    if q.store.active():
        var base = MemberMatrix(q.store.base_id, q.store.base_rows, q.cols)
        base.home = MEMBER_HOME_DEVICE
        var index = MemberMatrix(q.store.index_id, q.rows, 1, MEMBER_I64)
        index.home = MEMBER_HOME_DEVICE
        call.x = base
        call.row_index = index
    else:
        call.x = MemberMatrix(q.address, q.rows, q.cols)


struct _KsvmQueryUnpacked(Movable):
    """A query's admitted X and its owners: a fingerprint model's admitted
    query rows (`fp`, `metric` >= 0; the record keeps their admission pin
    through the RUN, as the old door kept it through its cross-kernel
    launch), else the admitted host words or fold (`q`)."""
    var q: _SvmQuery
    var fp: FpInput
    var metric: Int

    def __init__(out self, var q: _SvmQuery, var fp: FpInput, metric: Int):
        self.q = q^
        self.fp = fp^
        self.metric = metric

    def rows(self) -> Int:
        return self.fp.rows if self.metric >= 0 else self.q.rows

    def into(self, mut call: MemberCall):
        if self.metric >= 0:
            call.x = MemberMatrix(self.fp.buf.addr, self.fp.rows, self.fp.width,
                                  MEMBER_F32 if self.metric == FP_MINMAX else MEMBER_U8)
        else:
            _query_x(call, self.q)


def _no_fp_rows() -> FpInput:
    return FpInput(AdmittedBuf(PythonObject(None), 0, List[Int]()), 0, 0)


def _ksvm_query_x(fields: PythonObject, source: PythonObject, name: String, fitted: SvmFpFitted,
                  entry_tests: Bool, context: PythonObject) raises -> _KsvmQueryUnpacked:
    """The old door's query admission (`_query` / `svr_query_unpack`): a
    fingerprint model's query rows (their admission and width check, then
    the fitted test; the member makes and tests the cross-kernel), else the
    fitted test, X (a fold kept on the device when the resident entry tests
    it, else the admission's finite test) and the feature-count refusal (a
    fingerprint fit's cross-kernel width is never refused: `svm_fp_cross_width`)."""
    var nk = svm_keys()
    if fitted.metric >= 0:
        var rows = svm_fp_query_rows(fitted, source, name, context)
        if not svc_has(fields, nk[].k_dual_coef_):
            raise Error("mojolearn " + name + ": call fit() first")
        var empty = _SvmQuery(PythonObject(None), PythonObject(None), 0, 0, 0, DoorRowsStore.none())
        return _KsvmQueryUnpacked(empty^, rows^, fitted.metric)
    if not svc_has(fields, nk[].k_dual_coef_):
        raise Error("mojolearn " + name + ": call fit() first")
    var q = _svm_query(source, name, context, entry_tests)
    var d = svc_int(svc_field(fields, nk[].k_n_features_in_, "n_features_in_"))
    if q.cols != d and not svm_fp_cross_width(fields, q.cols):
        raise Error("mojolearn " + name + ": X has " + String(q.cols) + " features, fit saw " + String(d))
    return _KsvmQueryUnpacked(q^, _no_fp_rows(), -1)


def ksvm_public_query(model: PythonObject, args: PythonObject, kind: Int, context: PythonObject) raises -> PythonObject:
    """SVC `decision_function` / codes (predict, score) / `predict_proba` /
    `predict_log_proba` (`kind`: SVC_QUERY_*); args = (binding, X, ...).
    The old door's reads and refusals in their order, the held state's RUN,
    the result array the old PACK returned (codes: int64, decoded by the
    caller)."""
    var fields = py_fields(model)
    var nk = svm_keys()
    var binding = args[0]
    if kind == SVC_QUERY_PROBA or kind == SVC_QUERY_LOG_PROBA:
        if py_get(fields, nk[].k__prob_ab, PythonObject(None)) is None:
            raise Error("AttributeError: mojolearn SVC: predict_proba is not available when "
                        + "probability=False (scikit-learn's rule); fit with probability=True")
    var pairs = py_get(fields, nk[].k__pairs, PythonObject(None))
    var binary = pairs is None
    var kernel = _kernel_code(fields, context)
    var precomputed = kernel == _PRECOMPUTED
    var n_machines = 1 if binary else len(pairs)
    var supports = List[Int]()
    if binary:
        supports.append(svc_int(svc_field(fields, nk[].k_n_support_, "n_support_")) if svc_has(fields, nk[].k_dual_coef_)
                        else 0)
    else:
        for pno in range(n_machines):  # driver-loop: over the class pairs (one support count each)
            supports.append(Int(py=py_item(pairs[pno], nk[].k_dual).shape[1]))
    var fitted = SvmFpFitted()
    if precomputed:
        fitted = svm_fp_fitted(fields, context)
    var route_pins = PythonObject(None)
    var proba = kind == SVC_QUERY_PROBA or kind == SVC_QUERY_LOG_PROBA
    var held = _ksvm_lookup(model, fields, binding, _KIND_SVC, precomputed, fitted.metric >= 0, context, route_pins,
                            proba)
    # The device entry (a GPU binding's device table) runs every machine and tests the query.
    var resident = held.plan.route.has_second and n_machines > 0
    var x = _ksvm_query_x(fields, args[1], "SVC", fitted, svm_device_ok(resident, kernel, supports), context)
    if not held.published:
        _ksvm_import(model, fields, binding, _KIND_SVC, fitted, route_pins, context, held, proba)
    var n_rows = x.rows()
    var operation = MEMBER_OP_PREDICT
    var w = 0
    var result = PythonObject(None)
    var dst = MemberMatrix()
    if kind == SVC_QUERY_DECISION:
        operation = MEMBER_OP_DECISION
        if binary:
            result = family_array(Python.tuple(PythonObject(n_rows)), "<f4", context)
            dst = MemberMatrix(Int(py=classical_address(result)), n_rows, 1)
        elif String(svc_field(fields, nk[].k_decision_function_shape, "decision_function_shape")) == "ovo":
            w |= _Q_OVO
            result = family_array(Python.tuple(PythonObject(n_rows), PythonObject(n_machines)), "<f4", context)
            dst = MemberMatrix(Int(py=classical_address(result)), n_rows, n_machines)
        else:
            var k = len(svc_field(fields, nk[].k_classes_, "classes_"))
            result = family_array(Python.tuple(PythonObject(n_rows), PythonObject(k)), "<f8", context)
            dst = MemberMatrix(Int(py=classical_address(result)), n_rows, k, MEMBER_F64)
    elif kind == SVC_QUERY_CODES:
        if not binary and svc_truthy(svc_field(fields, nk[].k__hp_break_ties, "_hp_break_ties")):
            w |= _Q_TIES
        result = family_array(Python.tuple(PythonObject(n_rows)), "<i8", context)
        dst = MemberMatrix(Int(py=classical_address(result)), n_rows, 1, MEMBER_I64)
    else:
        operation = MEMBER_OP_PREDICT_PROBA
        if kind == SVC_QUERY_LOG_PROBA:
            w |= _Q_LOG
        var k = len(svc_field(fields, nk[].k_classes_, "classes_"))
        result = family_array(Python.tuple(PythonObject(n_rows), PythonObject(k)), "<f8", context)
        dst = MemberMatrix(Int(py=classical_address(result)), n_rows, k, MEMBER_F64)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = MEMBER_ENTRY_TESTS
    call.block = _QUERY_WORDS - w
    x.into(call)
    call.dst = dst
    _ksvm_released(held.plan.member, operation, call)
    if call.value != 0.0:
        # This query opened the state's device lease (once per state): the old lease's read-only rule.
        _ksvm_freeze(fields, True)
    # The owners of X, the fitted state and the result outlive the RUN.
    _ = x^
    _ = held.keeper
    _ = fitted^
    return result


def ksvm_public_svr_predict(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SVR.predict`; args = (binding, X): the old door's reads and refusals
    (`svr_query_unpack`) in their order, the held state's RUN into the public
    float32 vector."""
    var fields = py_fields(model)
    var nk = svm_keys()
    var binding = args[0]
    if not svc_has(fields, nk[].k_dual_coef_):
        raise Error("mojolearn SVR: call fit() first")
    var n_support = svc_int(svc_field(fields, nk[].k_n_support_, "n_support_"))
    var kernel = _kernel_code(fields, context)
    var precomputed = kernel == _PRECOMPUTED
    var fitted = SvmFpFitted()
    if precomputed:
        fitted = svm_fp_fitted(fields, context)
    var route_pins = PythonObject(None)
    var held = _ksvm_lookup(model, fields, binding, _KIND_SVR, precomputed, fitted.metric >= 0, context, route_pins)
    var resident = held.plan.route.has_second
    var x = _ksvm_query_x(fields, args[1], "SVR", fitted, svm_device_ok(resident, 4 if precomputed else 0, [n_support]),
                          context)
    if not held.published:
        _ksvm_import(model, fields, binding, _KIND_SVR, fitted, route_pins, context, held)
    var n_rows = x.rows()
    var result = family_array(Python.tuple(PythonObject(n_rows)), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = MEMBER_ENTRY_TESTS
    x.into(call)
    call.dst = MemberMatrix(Int(py=classical_address(result)), n_rows, 1)
    _ksvm_released(held.plan.member, MEMBER_OP_PREDICT, call)
    if call.value != 0.0:
        # This query opened the state's device lease (once per state): the old lease's read-only rule.
        _ksvm_freeze(fields, False)
    _ = x^
    _ = held.keeper
    _ = fitted^
    return result


def _ksvm_coef_snapshot(value: PythonObject, name: String, context: PythonObject,
                        mut pin: ArrayPin) raises -> ArrayMetadata:
    """The old coef_ capture's checks of one fitted array (bindings/svc_kernel_query_unpack.mojo `_coef_snapshot`
    at f2ed0dbf1e, word for word), made on a hold miss only."""
    var nk = svm_keys()
    if py_type(value) is not py_item(context, nk[].k_array_class) and py_type(value) is not py_get(context, nk[].k_ndarray):
        raise Error("TypeError: " + name + " requires an admitted native array")
    classical_admit_value(value, context)
    var shape = array_shape_once(value, context)
    var captured = array_metadata_once(value, shape^, name, context, pin)
    if len(captured.shape) != 2 or not captured.f32_c() or not captured.native_byte_order:
        raise Error("TypeError: " + name + " requires a contiguous native float32 matrix")
    return captured^


def ksvm_public_coef(model: PythonObject, binding: PythonObject, classifier: Bool,
                     context: PythonObject) raises -> PythonObject:
    """Public `coef_` (kernel='linear'): the old door's refusals in their
    order (`svc_coef_unpack`: fitted, the exact kernel string, 'linear', the
    feature count, the exact pair state), then one GEMV per fitted machine of
    the held state into the public float32 (machines x features) matrix
    (MEMBER_FAMILY_QUERY KSVM_QUERY_COEF, the same table op and sign word)."""
    var fields = py_fields(model)
    var b = builtin_types()
    var name = String("SVC" if classifier else "SVR")
    var nk = svm_keys()
    if not svc_has(fields, nk[].k_dual_coef_):
        raise Error("AttributeError: mojolearn " + name + ": call fit() first")
    if py_type(py_item(fields, nk[].k__hp_kernel)) is not b[].t_str:
        raise Error("TypeError: fitted SVM kernel requires an exact native string")
    if String(py_item(fields, nk[].k__hp_kernel)) != "linear":
        raise Error("AttributeError: mojolearn " + name + ": coef_ is only available for kernel='linear'")
    host_inference_scalar(py_item(fields, nk[].k_n_features_in_), context)
    var d = Int(py=py_item(fields, nk[].k_n_features_in_))
    if d < 0:
        raise Error("ValueError: SVM feature count cannot be negative")
    var pairs = py_get(fields, nk[].k__pairs) if classifier else PythonObject(None)
    if pairs is not None and py_type(pairs) is not b[].t_list and py_type(pairs) is not b[].t_tuple:
        raise Error("TypeError: SVM pair state requires an exact list or tuple")
    var count = len(pairs) if pairs is not None else 1
    var kind = _KIND_SVC if classifier else _KIND_SVR
    var route_pins = PythonObject(None)
    var held = _ksvm_lookup(model, fields, binding, kind, False, False, context, route_pins)
    for row in range(count):  # driver-loop: the old capture's refusals of each fitted machine's state
        var pair = pairs[row] if pairs is not None else fields
        if py_type(pair) is not b[].t_dict:
            raise Error("TypeError: SVM pair state requires an exact dictionary")
        var keys = py_call(b[].t_list, pair)
        for i in range(len(keys)):  # driver-loop: reject key equality/hash hooks before field lookups
            if py_type(keys[i]) is not b[].t_str:
                raise Error("TypeError: SVM fitted state requires exact string keys")
        if not held.published:
            # A miss only (the fields are not the held state's views): the old capture's checks of the machine's
            # two arrays, in its order and words, before the import reads them.
            var dual_pin = ArrayPin()
            var sv_pin = ArrayPin()
            var dual = _ksvm_coef_snapshot(pair["dual" if pairs is not None else "dual_coef_"], "dual_coef_", context,
                                           dual_pin)
            var sv = _ksvm_coef_snapshot(pair["sv" if pairs is not None else "support_vectors_"], "support_vectors_",
                                         context, sv_pin)
            if dual.shape[0] != 1 or dual.shape[1] != sv.shape[0] or sv.shape[1] != d:
                raise Error("ValueError: SVM coefficient and support-vector shapes disagree")
    if not held.published:
        _ksvm_import(model, fields, binding, kind, SvmFpFitted(), route_pins, context, held)
    var result = family_array(Python.tuple(count, d), "<f4", context)
    var call = MemberCall(held.plan.route, held.state)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = _QUERY_COEF
    call.dst = MemberMatrix(Int(py=classical_address(result)), count, d)
    _ksvm_released(held.plan.member, MEMBER_OP_PREDICT, call)
    _ = held.keeper
    return result
