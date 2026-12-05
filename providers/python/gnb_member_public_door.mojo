# SPDX-License-Identifier: Apache-2.0
"""GaussianNB's public operations over its member (MEMBER_FAMILY_NAIVE_BAYES
kind 0, core/naive_bayes_member.mojo) with THE VIEW HOLD (lane typed-core-L2,
wave 4h; the form of providers/python/gpc_member_public_door.mojo). The
callers are bindings/prep_classify_native_door.mojo `_dispatch`: the public
door and model selection's fixed-owner calls (a DeviceRows fold).

  * fit: UNPACK as the old door's `_gnb_fit` (`gnb_refuse`, X, the label
    encoding, the requested mode, the weights, the priors; same order); NEW +
    FIT of a new member state (the same `cls_gnb_fit_program`); PACK AS VIEWS:
    theta_, var_, _const, class_count_, class_prior_ and _raw_var are views of
    the state's blocks (pinned by the held owner), epsilon_, numeric_mode_ and
    n_features_in_ written as `_gnb_publish` wrote them.
  * partial_fit: UNPACK as `_gnb_partial_fit` (X, `partial_codes`, the mode,
    the weights, the parameter words); the held state when its blocks are
    still the fields' and its words the call's, else a new state (first call)
    or ONE import of the fitted fields; PARTIAL_FIT merges into the state's
    own class_count_, theta_ and _raw_var (the same `cls_gnb_partial_program`)
    and copies the merged blocks over its words, so the public views stay the
    state's; an unknown device-coded label is named by the walk
    (`partial_walk`), as `partial_refuse`.
  * predict, predict_proba, predict_log_proba, predict_joint_log_proba,
    score: the held state (the six block addresses and the identity of the
    fitted `numeric_mode_` compared), else ONE import of the fitted fields
    with the image of `numeric_mode_` (the old door selected it per call) and
    the fields re-pointed to the new state's views; the same
    `cls_score_program`.

X: the admitted host words; a model-selection fold that `cls_x2d` keeps as
its DeviceRows (base proved finite) is handed as its whole base and int64 row
numbers on a route that gathers (`nb_route_gathers`, the door's `ClsProg.run`
gather), its labels and weights being the fold's own (FIT `call.block`
NB_FIT_ROWS_TAKEN); otherwise its host rows, as the door's fallback. Inside
the thread's `resident()` scope X's owner is offered as the scope cache's pin
(THE PIN RULE, core/member_abi.mojo).

SERIAL BY NATURE: one public call drives one member operation; the x_prep
programs run on the route's device across its cores.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.admitted_input_unpack import admit_weight_words
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.classical_labels_door import classical_decode_labels, classical_score_from_codes
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.member_view_array_pack import member_view_array
from bindings.prep_classify_common_door import (
    XIn, check_fitted, check_width, cls_x2d, cls_requested_mode, cls_float, given_priors, encode_y,
    partial_codes, partial_walk, PartialCodes, gnb_refuse,
)
from bindings.prep_classify_prog_door import f32_array, i32_array
from bindings.prep_keys_unpack import prep_keys
from bindings.py_balanced import py_call, py_get, py_item, py_setitem, py_type, py_fields
from bindings.x_prep_native_inputs_door import _values, _rows_fields, _dense_values
from bindings.x_prep_native_owner_door import _scope_word
from bindings.x_prep_native_owner_run import xprep_r3
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    member_pin_settle,
    MEMBER_OP_EXPORT, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_BLOCK_SCALARS, MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)
from core.member_families import MEMBER_FAMILY_NAIVE_BAYES
from core.naive_bayes_member import (
    NB_KIND_GAUSSIAN, NB_GAUSSIAN_PARAM_HEAD, NB_BLOCK_THETA, NB_BLOCK_VAR, NB_BLOCK_CONST,
    NB_BLOCK_CLASS_COUNT, NB_BLOCK_CLASS_PRIOR, NB_BLOCK_RAW_VAR, NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE,
    NB_ROUTE_PROBA64, NB_PARTIAL_CODES, NB_FIT_ROWS_TAKEN, NB_QUERY_LOG_PROBA, NB_QUERY_JOINT, nb_route_gathers,
)
from providers.python.member_naive_bayes_boundary_door import (
    naive_bayes_member_route, naive_bayes_member_state, naive_bayes_query_state,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

# The public queries (`gnb_public_query`).
comptime GNB_PREDICT = 0
comptime GNB_PROBA = 1
comptime GNB_LOG_PROBA = 2
comptime GNB_JOINT = 3
comptime GNB_SCORE = 4


def nb_weights(sample_weight: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`check_sample_weight(sample_weight, n)` as a float32 Array (None when
    not given): the words `_nb_weights` put. (Moved from
    bindings/prep_classify_native_door.mojo `_weights`; every naive Bayes
    fit reads it.)"""
    if sample_weight is None:
        return PythonObject(None)
    var m = admit_weight_words(sample_weight, n, context)
    var w = f32_array(n, context)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(w))), src=_F32P(unsafe_from_address=m.address),
                  count=n)
    _ = w  # keep the Python object alive through the native call above
    _ = m^
    return w


def _nb_pin_unheld(owner: PythonObject, fields: PythonObject, held: List[Bool], names: List[PythonObject],
    route_pins: PythonObject, mode: PythonObject) raises:
    """THE SAFETY RULES obligation 5 (w7 round 3 safety, R3-SVM): a block a query import's scoring state does not
    hold is keyed by its field object as the model has it (`nb_field_key`: its own address and identity, no view
    of the state), so the owner pins those objects beside the route's pins and the mode (`names[i]` the field
    of block i, read when `held[i]` is False). Nothing pinned beyond the keep's own when every block is held (a
    fit's state)."""
    var unheld = Python.list()
    for i in range(min(len(held), len(names))):  # small-loop(the family's fixed fitted blocks)
        if not held[i]:
            _ = py_call(unheld.append, py_get(fields, names[i]))
    if len(unheld) > 0:
        owner.downcast_value_ptr[MemberHeldOwner]()[].pins = Python.tuple(route_pins, mode, unheld)


def _gnb_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a hold miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def nb_field_key(mut keys: List[Int], fields: PythonObject, name: PythonObject) raises:
    """THE OBJECT FORM's key of one fitted field (bindings/member_held_view_door.mojo `member_held_key`): its data
    address (-1 without one: a miss) and the identity of the object read; the naive Bayes and discriminant
    adapters' one key reader."""
    var value = py_get(fields, name)
    member_held_key(keys, value, _gnb_address(value))


def _gnb_field_keys(fields: PythonObject) raises -> List[Int]:
    """THE VIEW HOLD's key (THE OBJECT FORM): the six fitted fields' data
    addresses and identities, in the state's block order."""
    var nk = prep_keys()
    var keys = List[Int](capacity=12)
    nb_field_key(keys, fields, nk[].k_gnb_theta_)
    nb_field_key(keys, fields, nk[].k_gnb_var_)
    nb_field_key(keys, fields, nk[].k_gnb__const)
    nb_field_key(keys, fields, nk[].k_gnb_class_count_)
    nb_field_key(keys, fields, nk[].k_gnb_class_prior_)
    nb_field_key(keys, fields, nk[].k_gnb__raw_var)
    return keys^


def _mode_words(mode: PythonObject) -> List[Float64]:
    """THE VIEW HOLD's scalar word: the identity of the fitted `numeric_mode_`
    object the state's image was selected for (the owner pins it, so the
    address is never another object's while held). One pointer read; a
    user's assignment of numeric_mode_ is a miss and one import with the
    image of the new mode, as the old door's per-call selection saw it."""
    var words: List[Float64] = [Float64(Int(mode._obj_ptr))]
    return words^


def _gnb_words(fields: PythonObject, K: Int, context: PythonObject) raises -> List[Float64]:
    """The member's parameter words (core/naive_bayes_member.mojo), read and
    refused as the door's fit and partial_fit read them per call."""
    var nk = prep_keys()
    var var_smoothing = cls_float(py_item(fields, nk[].k_var_smoothing))
    var priors = List[Float64]()
    if py_item(fields, nk[].k_priors) is not None:
        priors = given_priors(py_item(fields, nk[].k_priors), K, "GaussianNB", True, context)
    var words = List[Float64](length=NB_GAUSSIAN_PARAM_HEAD + len(priors), fill=0.0)
    words[0] = Float64(NB_KIND_GAUSSIAN)
    words[1] = var_smoothing
    words[2] = 1.0
    words[3] = 1.0 if xprep_r3("work") else 0.0
    words[4] = Float64(len(priors))
    for i in range(len(priors)):  # driver-loop: over the user prior list (class-count sized)
        words[NB_GAUSSIAN_PARAM_HEAD + i] = priors[i]
    return words^


def _gnb_same_words(held: List[Float64], words: List[Float64]) -> Bool:
    """True when the held state's parameter words are the call's: the length
    (the fixed head plus the prior count) and every word, element by element
    (no List equality operator relied on)."""
    if len(held) != len(words):
        return False
    for i in range(len(words)):  # driver-loop: over the parameter words (head + class-count priors)
        if held[i] != words[i]:
            return False
    return True


def _gnb_plan(model: PythonObject, mode: PythonObject, context: PythonObject, var words: List[Float64],
    mut route_pins: PythonObject, kind: Int = NB_KIND_GAUSSIAN) raises -> MemberPlan:
    """The member plan of the image `mode` selects: the held state's plan
    when it was made in this route context for the same mode (a refit or an
    import resolves nothing), else resolved ONCE here (`cls_selection` and the
    image's words, as the door's run selected them)."""
    var identical = String(mode) == "identical"
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, context, context)
    if prior.published and (prior.plan.route.mode == 1) == identical:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        route_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
    else:
        var owner = MemberOwner()
        naive_bayes_member_route(model, mode, context, owner)
        plan = owner.plan.copy()
        plan.family = MEMBER_FAMILY_NAIVE_BAYES
        plan.kind = kind
        plan.member = member_resolve_family(MEMBER_FAMILY_NAIVE_BAYES, plan.route)
        route_pins = owner.pins
    plan.params = words^
    return plan^


struct _GnbX(Movable):
    """X of one operation as member views: `x` the words (a fold's whole
    base), `index` a fold's int64 row numbers (rows 0: X is whole), `keep`
    the owners of those words, `pin_source` the object the scope may pin."""
    var x: MemberMatrix
    var index: MemberMatrix
    var keep: PythonObject
    var pin_source: PythonObject

    def __init__(out self, x: MemberMatrix, index: MemberMatrix, keep: PythonObject, pin_source: PythonObject):
        self.x = x
        self.index = index
        self.keep = keep
        self.pin_source = pin_source


def _gnb_x(arr: XIn, flags: Int, gather: Bool, context: PythonObject) raises -> _GnbX:
    """UNPACK of X for the member: `cls_x2d`'s admitted words, or its
    DeviceRows fold as base + row numbers on a route that gathers (`gather`:
    an operation that takes a row index), else the fold's host rows."""
    var nk = prep_keys()
    if py_type(arr.value) is py_item(context, nk[].k_maxabs_rows_class):
        var pc = context["prog_context"]
        if gather and nb_route_gathers(flags) and arr.n >= 1:
            var fold = _rows_fields(arr.value, pc)
            var base = _dense_values(fold.base, pc)
            var indices = fold.indices
            var x = MemberMatrix(Int(py=classical_address(base)), Int(py=base.size) // arr.d, arr.d)
            var index = MemberMatrix(Int(py=classical_address(indices)), fold.rows, 1, MEMBER_I64)
            return _GnbX(x, index, Python.tuple(base, indices), base)
        var host = _values(arr.value, pc, True)
        return _GnbX(MemberMatrix(Int(py=classical_address(host)), arr.n, arr.d), MemberMatrix(), host, host)
    return _GnbX(MemberMatrix(Int(py=classical_address(arr.value)), arr.n, arr.d), MemberMatrix(), arr.value,
                 arr.value)


def _gnb_run(plan: MemberPlan, mut call: MemberCall, operation: Int, pin_source: PythonObject,
    context: PythonObject) raises:
    """RUN of one member operation. On a route with the range runner and the
    device store, inside the thread's `resident()` scope (read where the
    door's `ClsProg.run` read it), X's owner is offered once as the scope
    cache's pin; the references no cache took are returned after the call.
    The GIL is released around it (MEMBER_GIL_DOOR, as the door's run)."""
    call.pin = 0
    var token = 0
    var ranged = NB_ROUTE_RANGES | NB_ROUTE_DEV_STORE
    if (plan.route.flags & ranged) == ranged:
        var scope = _scope_word(context["prog_context"])
        if scope >= 0:
            call.scope = scope
            token = member_pin_take(pin_source, 1)
            call.pin = token
    try:
        with GILReleased(Python()):
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))


def _nb_partial_call(plan: MemberPlan, state: Int, previous: Int, arr: XIn, pc: PartialCodes, K: Int,
    w: PythonObject, context: PythonObject) raises -> Float64:
    """UNPACK and RUN of one naive Bayes MEMBER_OP_PARTIAL_FIT into `state`
    (`previous` nonzero: THE PREVIOUS STATE whose blocks the batch merges
    into, core/naive_bayes_member.mojo). Returns `call.value` (the unknown
    device-coded label count)."""
    var x = _gnb_x(arr, plan.route.flags, False, context)
    var handle = List[Int64](length=1, fill=Int64(previous))
    var call = MemberCall(plan.route, state)
    if previous != 0:
        call.params = Int(handle.unsafe_ptr())
        call.param_count = 1
    call.x = x.x
    call.classes = K
    if pc.dev:
        # the raw label words, looked up among the K class words on the device
        call.block = 1 + pc.kind
        call.y = MemberMatrix(Int(py=classical_address(pc.words)), Int(py=pc.words.size), 1, MEMBER_I32)
        call.dst = MemberMatrix(Int(py=classical_address(pc.cats)), Int(py=pc.cats.size), 1, MEMBER_F32)
    else:
        call.block = NB_PARTIAL_CODES
        call.y = MemberMatrix(Int(py=classical_address(pc.codes)), arr.n, 1, MEMBER_I32)
    if w is not None:
        call.weights = MemberMatrix(Int(py=classical_address(w)), arr.n, 1)
    _gnb_run(plan, call, MEMBER_OP_PARTIAL_FIT, x.pin_source, context)
    _ = x.keep  # X's words are read by address through the call above
    _ = w
    _ = handle[0]  # the previous state's handle word, read by address through the call above
    return call.value


def nb_partial_merge(plan: MemberPlan, state: Int, previous: Int, keeper: PythonObject, arr: XIn,
    pc: PartialCodes, K: Int, w: PythonObject, context: PythonObject) raises -> Bool:
    """The partial_fit run of GaussianNB and the discrete naive Bayes doors
    over the NEW `state` this call made (`previous` nonzero with `keeper`
    its owner: the held state merged into, read only). Frees `state` on a
    raise and when the batch held an unknown device-coded label (returns
    True: nothing was merged). `keeper` is named after the run, past the
    GIL-released window (THE SAFETY RULES obligation 1)."""
    var unknown = 0.0
    try:
        unknown = _nb_partial_call(plan, state, previous, arr, pc, K, w, context)
    except error:
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        _ = keeper
        raise error^
    _ = keeper  # the previous state's owner holds it through the run above
    if unknown > 0.0:
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        return True
    return False


def _gnb_export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _gnb_scalars(plan: MemberPlan, state: Int) raises -> Tuple[Int, Int, Float64]:
    """(n_features_in_, classes, epsilon_) of the state."""
    var call = MemberCall(plan.route, state)
    var scalars = _gnb_export(plan, call, MEMBER_BLOCK_SCALARS)
    var words = _F64P(unsafe_from_address=scalars.data)
    return (Int(words[0]), Int(words[1]), words[2])


def _gnb_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan, state: Int,
    route_pins: PythonObject, mode: PythonObject, publish: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write; pins: the route's and the `mode` object of the key) and point the
    six fitted fields at the state's blocks. `publish` (a fit or partial_fit):
    epsilon_, numeric_mode_ (`mode`) and n_features_in_ too, in the order of
    the door's `_gnb_publish`. Frees `state` when it raises before the owner
    holds it. Returns the owner."""
    var nk = prep_keys()
    var views = List[Int](capacity=6)
    # Whether the state holds each block (a query import's scoring state may not hold class_count_,
    # class_prior_ or _raw_var: its export answers zero rows, wave 6 lane ANB, NB_IMPORT_SCORED). A fit's state
    # holds all six.
    var held = List[Bool](capacity=6)
    var d = 0
    var K = 0
    var epsilon = 0.0
    try:
        var head = _gnb_scalars(plan, state)
        d = head[0]
        K = head[1]
        epsilon = head[2]
        var call = MemberCall(plan.route, state)
        var blocks: List[Int] = [NB_BLOCK_THETA, NB_BLOCK_VAR, NB_BLOCK_CONST, NB_BLOCK_CLASS_COUNT,
                                 NB_BLOCK_CLASS_PRIOR, NB_BLOCK_RAW_VAR]
        for i in range(len(blocks)):  # driver-loop: over the six fitted blocks
            var view = _gnb_export(plan, call, blocks[i])
            views.append(view.data)
            held.append(view.rows > 0)
    except error:
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        raise error^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then their keys (data
    # address and identity of each published view, the root of its base chain), in the block order.
    var owner = member_held_object_keep(model, context, context, Python.tuple(route_pins, mode), plan, state,
        _mode_words(mode))
    # The array context the old door's ClsProg.get published through: the bridge's
    # `_numpy_free_context()` (python/mojolearn/_native_prep_classify_bridge.py:54) holds
    # array_class, array_storage_slots and modules and no ndarray key, so the views are
    # mojolearn Arrays as the old fields were.
    var oc = py_item(context, nk[].k_output_context)
    var theta = member_view_array(owner, views[0], K, d, "<f4", oc)
    var var_ = member_view_array(owner, views[1], K, d, "<f4", oc)
    var count = PythonObject(None)
    var prior = PythonObject(None)
    py_setitem(fields, nk[].k_gnb_theta_, theta)
    py_setitem(fields, nk[].k_gnb_var_, var_)
    if held[3]:
        count = member_view_array(owner, views[3], K, 0, "<f4", oc)
        py_setitem(fields, nk[].k_gnb_class_count_, count)
    if held[4]:
        prior = member_view_array(owner, views[4], K, 0, "<f4", oc)
        py_setitem(fields, nk[].k_gnb_class_prior_, prior)
    if publish:
        py_setitem(fields, nk[].k_gnb_epsilon_, PythonObject(epsilon))
    var constant = member_view_array(owner, views[2], K, 0, "<f4", oc)
    var raw_var = PythonObject(None)
    py_setitem(fields, nk[].k_gnb__const, constant)
    if held[5]:
        raw_var = member_view_array(owner, views[5], K, d, "<f4", oc)
        py_setitem(fields, nk[].k_gnb__raw_var, raw_var)
    var keys = List[Int](capacity=12)
    member_held_key(keys, theta, views[0])
    member_held_key(keys, var_, views[1])
    member_held_key(keys, constant, views[2])
    # A block the state does not hold: its field as the model has it (the lookup's own key of it), never a view.
    if held[3]:
        member_held_key(keys, count, views[3])
    else:
        nb_field_key(keys, fields, nk[].k_gnb_class_count_)
    if held[4]:
        member_held_key(keys, prior, views[4])
    else:
        nb_field_key(keys, fields, nk[].k_gnb_class_prior_)
    if held[5]:
        member_held_key(keys, raw_var, views[5])
    else:
        nb_field_key(keys, fields, nk[].k_gnb__raw_var)
    member_held_view_identify(owner, keys, List[Int]())
    _nb_pin_unheld(owner, fields, held, [PythonObject(None), PythonObject(None), PythonObject(None),
                                         nk[].k_gnb_class_count_, nk[].k_gnb_class_prior_, nk[].k_gnb__raw_var],
                   route_pins, mode)
    if publish:
        py_setitem(fields, nk[].k_numeric_mode_, mode)
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    return owner


def _gnb_import_words() raises -> List[Float64]:
    """The parameter words of a state imported for a query: the scoring
    program reads only the R3 word (a partial_fit compares its own words and
    imports again with them)."""
    var words: List[Float64] = [Float64(NB_KIND_GAUSSIAN), 0.0, 1.0, 1.0 if xprep_r3("work") else 0.0, 0.0]
    return words^


def _gnb_hold(model: PythonObject, fields: PythonObject, mode: PythonObject,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the six fitted fields are
    still its blocks and numeric_mode_ the object it was kept with; else
    (unpickle, clone, an assigned array or mode) the fitted fields imported
    ONCE with the image of `mode`, kept, and the model's fields re-pointed to
    the new state's views."""
    var held = member_held_object_view(model, context, context, _gnb_field_keys(fields), _mode_words(mode))
    if held.published:
        return held^
    var route_pins = PythonObject(None)
    var plan = _gnb_plan(model, mode, context, _gnb_import_words(), route_pins)
    # The scoring state (wave 6 lane ANB): the blocks the old scoring read, the rest when held.
    var state = naive_bayes_query_state(model, fields, context, plan)
    var owner = _gnb_pack_views(model, py_fields(model), context, plan, state, route_pins, mode, False)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def gnb_public_fit(model: PythonObject, fields: PythonObject, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """GaussianNB.fit; args = (X, y, sample_weight)."""
    var nk = prep_keys()
    gnb_refuse(fields, context)
    var arr = cls_x2d(args[0], context)
    var n = arr.n
    var codes = encode_y(model, fields, args[1], n, context)
    var K = len(py_item(fields, nk[].k_classes_))
    var mode = cls_requested_mode(fields, context)
    var w = nb_weights(args[2], n, context)
    var route_pins = PythonObject(None)
    var plan = _gnb_plan(model, mode, context, _gnb_words(fields, K, context), route_pins)
    var x = _gnb_x(arr, plan.route.flags, True, context)
    var call = member_new(plan)
    call.x = x.x
    call.row_index = x.index
    # A fold's labels and weights are its own rows (FIT's family word).
    call.block = NB_FIT_ROWS_TAKEN
    call.y = MemberMatrix(Int(py=classical_address(codes)), n, 1, MEMBER_I32)
    call.classes = K
    if w is not None:
        call.weights = MemberMatrix(Int(py=classical_address(w)), n, 1)
    try:
        _gnb_run(plan, call, MEMBER_OP_FIT, x.pin_source, context)
    except error:
        member_free(plan, call)
        raise error^
    _ = x.keep  # X's words are read by address through the call above
    _ = codes
    _ = w
    _ = _gnb_pack_views(model, fields, context, plan, call.state, route_pins, mode, True)
    return model


def gnb_public_partial_fit(model: PythonObject, fields: PythonObject, args: PythonObject,
    context: PythonObject) raises -> PythonObject:
    """GaussianNB.partial_fit; args = (X, y, classes, sample_weight)."""
    var nk = prep_keys()
    gnb_refuse(fields, context)
    var arr = cls_x2d(args[0], context)
    var n = arr.n
    var d = arr.d
    var pc = partial_codes(model, fields, args[1], args[2], n, context)
    var K = len(py_item(fields, nk[].k_classes_))
    var mode = cls_requested_mode(fields, context)
    if not pc.first:
        check_width(model, fields, d)
        mode = py_item(fields, nk[].k_numeric_mode_)
    var w = nb_weights(args[3], n, context)
    var words = _gnb_words(fields, K, context)
    var route_pins = PythonObject(None)
    var plan = MemberPlan()
    var state = 0
    # The state this call made (the first call's, one import, or the NEW state a held state's batch is merged
    # into), freed here on a refusal and handed to a new owner after the merge. THE PREVIOUS STATE
    # (core/naive_bayes_member.mojo, w7 round 3 safety): a held state is never merged into in place, since its
    # blocks are the published arrays a user may hold and another thread's query may be reading with the GIL
    # released; the old door published new arrays per call. `keeper` holds the previous state through the run.
    var keeper = PythonObject(None)
    var previous = 0
    if pc.first:
        plan = _gnb_plan(model, mode, context, words.copy(), route_pins)
        var made = member_new(plan)
        state = made.state
    else:
        var held = member_held_object_view(model, context, context, _gnb_field_keys(fields), _mode_words(mode))
        if held.published and _gnb_same_words(held.plan.params, words):
            plan = MemberPlan()
            swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
            previous = held.state
            keeper = held.keeper
            route_pins = keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
            var made = member_new(plan)
            state = made.state
        else:
            plan = _gnb_plan(model, mode, context, words.copy(), route_pins)
            state = naive_bayes_member_state(model, fields, context, PythonObject(None), plan)
    var unknown = nb_partial_merge(plan, state, previous, keeper, arr, pc, K, w, context)
    if unknown:
        # an unknown device-coded label: nothing was merged (the new state freed); the walk names it
        _ = partial_walk(fields, pc.y, pc.n, context)
        raise Error("mojolearn: a target label in y does not exist in the initial classes")
    _ = _gnb_pack_views(model, fields, context, plan, state, route_pins, mode, True)
    return model


def gnb_public_query(model: PythonObject, fields: PythonObject, X: PythonObject, y: PythonObject, query: Int,
    context: PythonObject) raises -> PythonObject:
    """predict (GNB_PREDICT), predict_proba, predict_log_proba,
    predict_joint_log_proba and score over the held state; `y` is read by
    score only."""
    var nk = prep_keys()
    check_fitted(model, fields)
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var arr = cls_x2d(X, context)
    check_width(model, fields, arr.d)
    var n = arr.n
    var classes = py_item(fields, nk[].k_classes_)
    var K = len(classes)
    var held = _gnb_hold(model, fields, mode, context)
    var x = _gnb_x(arr, held.plan.route.flags, True, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = x.x
    call.row_index = x.index
    var oc = py_item(context, nk[].k_output_context)
    var result = PythonObject(None)
    var operation = MEMBER_OP_PREDICT
    if query == GNB_PROBA:
        # float64 probabilities on an image that exports x_prep_proba64
        var p64 = (held.plan.route.flags & NB_ROUTE_PROBA64) != 0
        result = classical_typed(Python.tuple(n, K), "<f8" if p64 else "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, K, MEMBER_F64 if p64 else MEMBER_F32)
        operation = MEMBER_OP_PREDICT_PROBA
    elif query == GNB_LOG_PROBA or query == GNB_JOINT:
        result = classical_typed(Python.tuple(n, K), "<f4", oc)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, K, MEMBER_F32)
        call.flags = MEMBER_FAMILY_QUERY
        call.block = NB_QUERY_LOG_PROBA if query == GNB_LOG_PROBA else NB_QUERY_JOINT
    else:
        result = i32_array(n, context)
        call.dst = MemberMatrix(Int(py=classical_address(result)), n, 1, MEMBER_I32)
    _gnb_run(held.plan, call, operation, x.pin_source, context)
    _ = x.keep  # X's words are read by address through the call above
    _ = held.keeper  # the owner holds the state through the call above
    if query == GNB_PREDICT:
        return classical_decode_labels(classes, result, context)
    if query == GNB_SCORE:
        return PythonObject(classical_score_from_codes(y, classes, result, PythonObject(None), PythonObject(None),
                                                       context))
    return result
