# SPDX-License-Identifier: Apache-2.0
# The native owner of IterativeImputer (dispatched by bindings/prep_owner_native.mojo).
# fit, fit_transform and transform are each one call here: UNPACK (the
# parameter refusals, the selection, X, the initial SimpleImputer's words and,
# for transform, the fitted fields and the addresses of the fitted vectors),
# the typed RUN (x_prep/iterimp_run.mojo `iterimp_fit` / `iterimp_transform`:
# the initial fill, the statistics and orders, the n_nearest_features draws,
# every round of the built-in Bayesian ridge in one program, the indicator),
# then PACK (the fitted attributes, read from the arenas the runner holds).
# A user estimator whose class is a native member (core/member_abi.mojo; lane
# mf-iterimp, 2026-11-23) is admitted ONCE per fit (`_member`: its family's
# member entry, the kind's mask) and its rounds are the typed RUN
# x_prep/iterimp_run.mojo `iterimp_member_rounds` (per step: the gather
# program, the member's FIT on the gathered rows and PREDICT, or PREDICT_STD
# and the mean for sample_posterior, then the scatter program), the member
# calls with the GIL released for a kind that allows it; PACK writes each
# step's state into a clone of the estimator (`member_pack`: the attributes
# its own fit writes) for `imputation_sequence_`, HANDS the state to that
# clone (`member_held_adopt`, lane mf-iterimp2) and raises the fits'
# notices. transform with such an estimator (lane mf-iterimp2) reads each
# fitted step's held state once (`_held_steps`: a hit is a record read, no
# import) and runs `iterimp_member_transform` (per step the gather program,
# the member's PREDICT / PREDICT_STD on the held state, the scatter
# program). sample_posterior goes through the member route for the
# families whose PREDICT_STD also answers the same query's mean
# (`_posterior_family`: GaussianProcessRegressor, BayesianRidge,
# ARDRegression; these are the only plans that serve predict_std, so
# `_refuse` refuses sample_posterior for every other estimator first).
# Lane mf-iterimp3: a CLASSIFIER member is served too (each step's classes
# and codes made natively, the labels published as the classifier's own fit
# publishes them, kept as `_step_classes` for transform); fewer than two
# kept features is scikit-learn's edge case (n_iter_ = 0, the initial
# imputation, no estimator fitted: `iterimp_initial_only`); a kept column
# with no observed value is marked not missing as scikit-learn marks it
# (`_empty_kept`; every route). Lane mf-iterimp3b: every explicit Host*
# class whose public class has a member mark carries its own
# (bindings/mojolearn/_classical_host.py), so HostLinearRegression / HostRidge
# run as linear members on their CPU context.
# Lane mf-iterimp7 (2026-11-23): the member rounds are the ONLY rounds of a
# supplied estimator. The door rounds (a clone, a fit and a predict of the
# estimator's compiled plan per step, `_ii_take` / `_ii_put` / `_ii_stop`,
# and the same over the fitted steps in transform) are deleted. `_member`
# admits with the family's RAISING admission (the words its own fit door
# raises, in its order, since the round-6 admissions: lanes mf-*6), so a
# setting the family refuses raises those words here, where the door
# rounds' first step fit raised them. LabelPropagation / LabelSpreading are
# admitted with deferred labels and each step writes the code of its -1
# class into the marker word (`iterimp_marker_code`), as model selection's
# units do. A class with no fit or predict (its member kind serves neither,
# or a connected class with no mark and no predict) is refused in
# scikit-learn's own words (its parameter check: `estimator` must implement
# fit and predict). transform reads every step's held member state and
# raises when one is gone (`_held_steps`).
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.member_boundary_door import member_admit_labeled, member_pack, member_pack_labeled, member_state
from bindings.member_class_weight_unpack import member_cw_fill_keyed
from bindings.member_fit_notices_pack import member_fit_notices_raise
from bindings.member_owner_unpack import MemberOwner, member_mark
from bindings.classifier_public_lifecycle_door import _public_labels
from bindings.member_xneighbors_boundary_door import xneighbors_kind_reads_marker
from core.xneighbors_member import LP_MARKER_WORD
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_kind_capabilities, member_call_of, member_free,
    member_output_dtype,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_PREDICT, MEMBER_I32,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_STD, MEMBER_CAN_CLASSIFIER, MEMBER_BORROWS_FIT,
    MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_CAN_IMPORT,
)
from core.member_families import MEMBER_FAMILY_GP, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_TREE
from bindings.trees_public_forest_door import forest_kind, forest_dt_random_inner, forest_dt_random_adopt
from bindings.member_held_door import MemberHeld, member_held, member_held_adopt, member_held_release
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_arrays_door import classical_typed, classical_address
from bindings.scaler_lifecycle_native_door import scaler_entries
from bindings.x_prep_native_owner_door import xprep_values, xprep_storage, xprep_run_records
from core.x_prep_native_owner_run import XprepInput, XprepCaps, XPREP_OWNER_NATIVE, xprep_r3
from bindings.user_objects_native_door import user_objects_call
from bindings.prep_stateless_native_door import _name
from bindings.prep_stateless_words_unpack import _int_like, _repr, _fam
from bindings.prep_native_estimator_door import (
    prep_estimator_admit, prep_estimator_clone, prep_estimator_has, prep_estimator_plan)
from core.prep_encode_prog_run import EncProgram
from core.prep_encode_imputer_run import (
    ImputerFit, ImputerApply, IMP_MEAN, IMP_MEDIAN, IMP_MOST_FREQUENT, IMP_CONSTANT)
from bindings.prep_encode_words_unpack import _seed64
from bindings.prep_encode_native_door import (
    _precheck, _fitted_flat, _default_mode, _take1, _take2)
# Lane pyout-w5-L6: `_int_list` moved unchanged to the encoders' PACK leaf, `_check_width` to their UNPACK leaf.
from bindings.prep_encode_cats_pack import _int_list
from bindings.prep_encode_cats_unpack import _check_width
# Lane pyout-w5-L6: `_index_list` moved unchanged to this leaf.
from bindings.prep_encode_cats_unpack import _index_list
from bindings.prep_encode_words_unpack import (
    enc_caps, IDN_STATS_BLOCKED, _missing_mark, _qselect, _real_like, _truth, _float, _is_str)
from bindings.prep_owner_route_unpack import prep_route_context
from bindings.prep_keys_unpack import (
    prep_keys,
    PREP_OPN_FIT, PREP_OPN_FIT_TRANSFORM, PREP_OPN_TRANSFORM,
)
from bindings.py_balanced import py_item
from x_prep.iterimp_run import (
    IterImpRunner, IterImpFit, IterImpFitted, IterImpApply, IterImpStep, iterimp_fit, iterimp_prepare,
    iterimp_transform, II_NONE, II_ASCENDING, II_DESCENDING, II_ROMAN, II_ARABIC, II_RANDOM,
    IterImpMember, IterImpMemberFit, iterimp_member_rounds, iterimp_member_free, IterImpHeldStep,
    IterImpApplied, iterimp_member_transform, iterimp_initial_only, iterimp_marker_code)
# Lane ENS2 (wave 6): the class runs in the META_ITERIMP member (core/meta_iterimp_run.mojo); this door is its
# adapter (UNPACK, the member call, PACK). Audit lane AIMP (wave 6): the door's own route (`_DoorRunner`,
# `_door_fit_transform`, the door branches of `_transform`) is kept WHOLE for what the member cannot serve,
# decided once per operation (`_iterimp_route`, the supplied kind's GIL bits), and the step states are again
# their step estimators' (`_member_pack`, `_held_steps`), read per transform as the door read them.
from core.member_abi import (
    MemberMatrix, member_new, member_pin_settle, member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_I64, MEMBER_SCOPE_NONE,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.ensemble_member import META_ITERIMP, META_PARAM_COUNT, meta_iterimp_keep_result, meta_iterimp_adopt
from core.meta_iterimp_run import MetaIterImpFitBox, MetaIterImpApplyBox, MetaIterImpOut, META_ITERIMP_BOX
from core.prep_x_record import PREP_ROUTE_RANGES
from core.prep_encode_prog_run import OUT_MARK
from bindings.member_held_owner_unpack import MemberHeldOwner, member_held_type_ready
from bindings.member_held_view_door import (
    member_held_scalars_keep, member_held_scalars, member_route_keep, member_route_plan,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.x_prep_native_owner_door import _scope_word
from bindings.classical_arrays_door import classical_wrap_array
from bindings.native_array_storage_door import native_array_unfilled
from bindings.member_prep_route_unpack import prep_route_admit

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime F64P = MutPointer[Float64, MutUntrackedOrigin]


# ---------------------------------------------------------------- small helpers
def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _u64_of(value: PythonObject) raises -> UInt64:
    # A Python int (already reduced mod 2**64) as its 64-bit word.
    var words = _seed64(value)
    return (UInt64(words[1]) << 32) | UInt64(words[0])


def _u64_obj(value: UInt64) raises -> PythonObject:
    # The 64-bit word as a nonnegative Python int.
    return py_call(_b().int, PythonObject(String(value)))


def _floats_from(value: PythonObject) raises -> List[Float64]:
    """`_user_objects.call("floats", v)`: float(x) of every entry."""
    var words = user_objects_call(Python.tuple("floats", value))
    var n = len(words)
    var src = F64P(unsafe_from_address=Int(py=py_call(words.buffer_info)[0]))
    # One native copy of the float64 words (no per-entry append).
    var out = List[Float64](length=n, fill=0.0)
    if n > 0:
        unsafe_memcpy(dest=F64P(unsafe_from_address=Int(out.unsafe_ptr())), src=src, count=n)
    _ = words  # keep the Python object alive through the native copy above
    return out^


# ---------------------------------------------------------------- parameters
# `_refuse`'s sample_posterior words; the member admission raises the same (lane mf-ens6b).
comptime _POSTERIOR_WORDS = "mojolearn: If 'sample_posterior' is True, the estimator must support 'return_std' in its 'predict' method."


def _has_methods_words(estimator: PythonObject) raises -> String:
    """scikit-learn's parameter check of `estimator` (sklearn/impute/
    _iterative.py `_parameter_constraints`: `[None, HasMethods(["fit",
    "predict"])]`, raised by `_validate_params` as InvalidParameterError, a
    ValueError), for a class that fits or predicts nothing as a member (lane
    mf-iterimp7). The value is named by its class, not its repr: a repr would
    call the estimator's Python `__repr__`."""
    return ("ValueError: The 'estimator' parameter of IterativeImputer must be None or an object implementing "
            + "'fit' and 'predict'. Got a " + String(py_type(estimator).__name__) + " instance instead.")


def _refuse(model: PythonObject, context: PythonObject) raises:
    var nk = prep_keys()
    # `_refuse`: the parameter refusals, before X is read.
    var b = _b()
    var fields = py_fields(model)
    var estimator = py_item(fields, nk[].k_estimator)
    if estimator is not None:
        # A user estimator is a mojolearn estimator with a connected native
        # plan (its clone, fit and predict are compiled operations); any other
        # class is refused by name first.
        prep_estimator_admit(estimator, "IterativeImputer", context)
        # A connected class with no member mark and no predict (Cholesky,
        # NearestNeighbors, OPTICS, the manifold embeddings): scikit-learn's
        # parameter check refuses it first, in its words (lane mf-iterimp7).
        var plan = prep_estimator_plan(estimator, context)
        if py_get(plan, "member") is None and not prep_estimator_has(estimator, "predict", context):
            raise Error(_has_methods_words(estimator))
    var mi = py_item(fields, nk[].k_max_iter)
    if Bool(py=py_call(b.isinstance, mi, b.bool)) or not _int_like(mi, context) or Int(py=py_call(b.int, mi)) < 0:
        raise Error("The 'max_iter' parameter of IterativeImputer must be an int in the range [0, inf). Got "
                    + _repr(mi) + " instead.")
    var order = py_item(fields, nk[].k_imputation_order)
    var text = String(order) if _is_str(order) else String("")
    if text != "ascending" and text != "descending" and text != "roman" and text != "arabic" and text != "random":
        raise Error("mojolearn: invalid imputation_order " + _repr(order))
    var nnf = py_item(fields, nk[].k_n_nearest_features)
    if nnf is not None and (not _int_like(nnf, context) or Int(py=py_call(b.int, nnf)) < 1):
        raise Error("mojolearn: n_nearest_features must be an int >= 1; got " + _repr(nnf))
    if (_truth(py_item(fields, nk[].k_sample_posterior)) and estimator is not None
            and not prep_estimator_has(estimator, "predict_std", context)):
        # The native plan declares the supported return_std operation;
        # inspecting/calling the estimator's Python predict is unnecessary.
        raise Error(_POSTERIOR_WORDS)


def _per_bound(v: PythonObject, d: Int) raises -> List[Float64]:
    # `_bounds.per`: a list, tuple or array-like as given, else v for every column.
    var b = _b()
    var vals = PythonObject(None)
    if Bool(py=py_call(b.isinstance, v, Python.tuple(b.list, b.tuple))) or Bool(py=py_call(b.hasattr, v, "tolist")):
        vals = py_call(b.list, v)
    else:
        vals = Python.list()
        for _ in range(d):  # driver-loop: over the columns (one bound argument each)
            _ = py_call(vals.append, v)
    var out = List[Float64]()
    for i in range(len(vals)):  # driver-loop: over the columns' min_value / max_value parameters (one per feature)
        out.append(_float(vals[i]))
    return out^


def _float_list(values: List[Float64]) raises -> PythonObject:
    var out = Python.list()
    for i in range(len(values)):  # driver-loop: over fitted per-column bounds
        _ = py_call(out.append, PythonObject(values[i]))
    return out


def _bounds_of(model: PythonObject) raises -> List[Float64]:
    var nk = prep_keys()
    # The fitted `_bounds_k` list.
    var items = py_call(_b().list, py_item(py_fields(model), nk[].k__bounds_k))
    var out = List[Float64]()
    for i in range(len(items)):  # driver-loop: over fitted per-column bounds
        out.append(_float(items[i]))
    return out^


def _nbl_of(value: PythonObject) raises -> List[Int]:
    return _index_list(value)


# ---------------------------------------------------------------- the door's runner (THE DOOR'S ROUTE)
# Audit lane AIMP (wave 6): `_DoorRunner` restored UNCHANGED from 03f5cd3028 (lane ENS2 had deleted it). It is
# the route of what the META_ITERIMP member cannot serve, decided ONCE per operation before X is read
# (`_iterimp_route`, `_fit_transform`, `_transform`): a build whose x_trees image publishes no META member for
# the route, or whose preprocessing image has no scaler kernel table (`prep_route_admit` refuses), where the
# door ran; and a supplied estimator whose kind has neither MEMBER_GIL_FREE nor MEMBER_GIL_DOOR: this runner
# releases the GIL around each x_prep program (`xprep_run_records`) and holds it around that kind's member calls
# only, which a Python-free member cannot do (it would hold the GIL through the whole run).
struct _DoorRunner(IterImpRunner):
    """The RUN's programs over the x_prep transport of the operation's image
    (`xprep_run_records`: UNPACK of X's record, the typed run with the GIL
    released, cleanup). Owner 0 is X as `xprep_values` converted it; a
    RUN-held or door-held native buffer (owner k >= 1) is an
    XPREP_OWNER_NATIVE record at `seconds[k - 1]`. Each arena (and output
    store) is held until `release` or the runner's end; PACK reads them
    with `_take1` / `_take2` (`ran`). `release_members`: a supplied
    estimator's member operations run with the GIL released (its kind has
    MEMBER_GIL_FREE or MEMBER_GIL_DOOR; set by the door after `_member`).
    It runs every typed RUN of this owner (the built-in ridge, the typed
    prologue and the member rounds); it never held a door-round step, so the
    door rounds' deletion (lane mf-iterimp7) leaves it whole."""
    var owners: List[PythonObject]
    var entries: PythonObject
    var context: PythonObject
    var caps: XprepCaps
    var held: List[PythonObject]
    var addresses: List[Int]
    var release_members: Bool

    def __init__(out self, values: PythonObject, entries: PythonObject, context: PythonObject, caps: XprepCaps):
        self.owners = List[PythonObject]()
        self.owners.append(values)
        self.entries = entries
        self.context = context
        self.caps = caps
        self.held = List[PythonObject]()
        self.addresses = List[Int]()
        self.release_members = False

    def member(mut self, plan: MemberPlan, operation: Int, mut call: MemberCall) raises -> Int:
        # THE GIL RULE (core/member_abi.mojo): released around the one call
        # for a kind that allows it (every argument is a typed word, read
        # before the region), else the call runs with the GIL held.
        if not self.release_members:
            return member_call(plan.member, operation, call)
        var result = 0
        var py = Python()
        with GILReleased(py):
            result = member_call(plan.member, operation, call)
        return result

    def run(mut self, mut prog: EncProgram, seconds: List[Int]) raises -> Int:
        prog.check_bound()
        var host = prog.host
        var scratch = prog.scratch_size
        var out_words = prog.out_words
        var device_scratch = scratch > 0 and (self.caps.has_out or self.caps.has_scratch)
        var arena = xprep_storage(host + (0 if device_scratch else scratch), self.context)
        var store = xprep_storage(out_words, self.context) if out_words > 0 else PythonObject(None)
        var records = List[XprepInput](capacity=len(prog.inputs))
        for i in range(len(prog.inputs)):  # driver-loop: over the program's input records
            var record = prog.inputs[i]
            if record.owner >= 1:
                records.append(XprepInput(record.offset, record.words, seconds[record.owner - 1], XPREP_OWNER_NATIVE))
            else:
                records.append(record)
        xprep_run_records(arena, host, scratch, store, out_words, prog.stage_words(), records, self.owners,
                          self.entries, self.context, out_words, prog.inout_ranges, self.caps)
        self.held.append(Python.tuple(arena, store))
        self.addresses.append(Int(py=arena[1]))
        return len(self.held) - 1

    def words(self, handle: Int) -> Int:
        return self.addresses[handle]

    def release(mut self, handle: Int):
        self.held[handle] = PythonObject(None)
        self.addresses[handle] = 0


# ---------------------------------------------------------------- the META member (lane ENS2, wave 6)
struct _IterImpRoute(Movable):
    """The META_ITERIMP route of one operation (`_iterimp_route`): `published` False: the door's route (this
    build cannot serve the member); else its `plan` and `keeper` (the route record or the pins that keep the
    route's entries alive: named past the member calls)."""
    var published: Bool
    var plan: MemberPlan
    var keeper: PythonObject

    def __init__(out self):
        self.published = False
        self.plan = MemberPlan()
        self.keeper = PythonObject(None)


def _iterimp_route(model: PythonObject, entries: PythonObject, context: PythonObject,
                   caps: XprepCaps) raises -> _IterImpRoute:
    """The META_ITERIMP plan of this operation's image selection, once per public call and before X is read:
    the one this estimator's route record keeps (one record read and two compares: a refit or a transform
    resolves nothing), else the x_prep route of the image (`prep_route_admit`: the transport entry and its
    capability words, read from `caps` as the door's runner read them) and the META member of that tier and
    vendor, resolved here and kept (`member_route_keep`). Audit lane AIMP: a build that cannot serve it (the
    x_trees image is not loaded or publishes no META member for the vendor: `member_resolve_family` raises; or the
    image publishes no x_prep transport, where `caps` is not held: `prep_route_admit`'s `xprep_caps` raises. Since
    wave 7b PREP-IMG `prep_route_admit` reads no scaler table, so a process without the preprocessing image takes
    the META member route over the x_prep transport, the door's same programs) answers `published`
    False and the caller takes the door's route, whole, where lane ENS2's conversion refused (nothing the old
    door accepted is refused). On such a build nothing is kept, so each operation tries the resolution once."""
    var out_route = _IterImpRoute()
    var prior = member_route_plan(model, entries, context)
    if prior.published:
        out_route.published = True
        swap(out_route.plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        out_route.keeper = prior.keeper
        return out_route^
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_ENSEMBLE
    owner.plan.kind = META_ITERIMP
    try:
        prep_route_admit(model, entries, context, owner, caps, False)
        var words = List[Float64](length=META_PARAM_COUNT, fill=0.0)
        words[0] = Float64(META_ITERIMP)
        owner.plan.params = words^
        owner.plan.member = member_resolve_family(MEMBER_FAMILY_ENSEMBLE, owner.plan.route)
    except:
        return out_route^  # the door's route
    member_route_keep(model, entries, context, owner.pins, owner.plan)
    out_route.published = True
    out_route.plan = owner.plan.copy()
    out_route.keeper = owner.pins
    return out_route^


def _x_views(values: PythonObject, mut x: MemberMatrix, mut row_index: MemberMatrix) raises:
    """X of the door's admitted record (`xprep_values`) as member views (providers/python/prep_public_x_unpack.mojo
    `prep_public_x`'s rule): a fold kept on the device (kind 1) is its whole base and its int64 row numbers."""
    var cols = Int(py=values[4])
    var base = values[1]
    var whole = Int(py=values[3])
    if Int(py=values[0]) == 1:
        var indices = values[2]
        row_index = MemberMatrix(Int(py=classical_address(indices)), whole, 1, MEMBER_I64)
        _ = indices  # the record keeps the row numbers alive
        whole = Int(py=base.shape[0])
    x = MemberMatrix(Int(py=classical_address(base)), whole, cols)
    _ = base  # the record keeps X's words alive


def _iterimp_call(plan: MemberPlan, mut call: MemberCall, operation: Int, values: PythonObject, box: Int,
                  release: Bool, context: PythonObject) raises:
    """RUN of one META_ITERIMP operation over the record's X: the request box at `box`; the thread's resident
    scope read where the door's transport read it (an image with the range runner) and X's object offered once
    as the cache's pin (THE PIN RULE; the door's cache pinned the same object, `xprep_run_records` :374); the
    GIL released when every call of the run may be (`release`: the ridge's programs, or a supplied kind with
    MEMBER_GIL_FREE / MEMBER_GIL_DOOR, as the door's runner released it), else held."""
    var x = MemberMatrix()
    var row_index = MemberMatrix()
    _x_views(values, x, row_index)
    call.x = x
    call.row_index = row_index
    call.params = box
    call.param_count = META_ITERIMP_BOX
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    var token = 0
    if (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(context)
        if scope >= 0:
            call.scope = scope
            token = member_pin_take(values[1], 1)
            call.pin = token
    try:
        if release:
            with GILReleased(Python()):
                _ = member_call(plan.member, operation, call)
        else:
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))
    _ = values  # X's words are read through the views above


def _zero_copy(ran: MetaIterImpOut, count: Int) -> Bool:
    """Whether the door's `xprep_take` (bindings/x_prep_native_owner_door.mojo :77-107) returned the run's own
    storage without a copy: a mapped storage (`xprep_storage` :68: at least 262144 words with the R3 `mapped`
    change) viewed for a large result (:82: at least 1048576 words with `view`), or a plain storage that IS
    the result (:105: offset 0 and the storage's length the result's). (Audit lane AIMP: the parameter of this
    and the three helpers below was named `out`, a reserved word, AGENTS.md part 6.)"""
    var words = max(ran.storage_words(), 1)
    var offset = 0 if ran.offset == OUT_MARK else ran.offset
    if words >= 262144 and xprep_r3("mapped"):
        return count >= 1048576 and xprep_r3("view")
    return offset == 0 and words == count


def _taken(ran: MetaIterImpOut, offset: Int, rows: Int, cols: Int, mut kept: PythonObject, plan: MemberPlan,
           plan_key: PythonObject, context: PythonObject) raises -> PythonObject:
    """PACK of one result inside handed run words `ran` (at word `offset`, OUT_MARK: the store), as the door's
    `_take2` / `_take1` took it (`cols` 0: 1-D) and at the same copy count: no words, an empty Array; a result
    the door returned WITHOUT a copy (`_zero_copy`), a view of the run's words pinned by `kept`, the owner of a
    per-call META_ITERIMP result state that keeps `ran`'s words (`meta_iterimp_keep_result`, made at the first
    such view; without the owner type loaded, one copy instead); else ONE copy into a fresh float32 Array (the
    door's slice copy). Frees nothing: the caller frees `ran` when `kept` is still None after its last read."""
    var nk = prep_keys()
    var output_context = py_item(context, nk[].k_output_context)
    var count = rows * (1 if cols == 0 else cols)
    var shape = Python.tuple(rows) if cols == 0 else Python.tuple(rows, cols)
    if count == 0:
        return classical_wrap_array(py_call(context["array_type"], "f"), shape, "<f4", "C", output_context)
    var at = ran.copy()
    at.offset = offset
    var address = at.address()
    if _zero_copy(at, count) and member_held_type_ready():
        if kept is None:
            var result_call = member_new(plan)
            var handed = ran.copy()
            try:
                meta_iterimp_keep_result(result_call.state, handed)
            except error:
                member_free(plan, result_call)
                raise error^
            kept = PythonObject(alloc=MemberHeldOwner(plan.copy(), result_call.state, plan_key, context, plan_key,
                                                      List[Int](), List[Float64]()))
        return member_view_native_array(kept, address, rows, cols, "<f4", output_context)
    # The door's copy (`xprep_take` :101-107: an array.array slice, or `frombytes` of a mapped storage, wrapped by
    # `classical_wrap_array`): a mojolearn Array owning a new array.array of the result's words, whatever the
    # output context (audit lane AIMP: lane ENS2's `classical_typed` returned a NumPy ndarray when NumPy is
    # connected, where the door returned a mojolearn Array). One copy, no fill pass (`native_array_unfilled`).
    var store = native_array_unfilled(String("f"), count)
    var copied = classical_wrap_array(store, shape, "<f4", "C", output_context)
    unsafe_memcpy(dest=F32P(unsafe_from_address=Int(py=classical_address(copied))),
                  src=F32P(unsafe_from_address=address), count=count)
    _ = copied
    return copied


def _settle(mut ran: MetaIterImpOut, kept: PythonObject):
    """After the last read of handed words: freed when no view keeps them, else left to the result state that
    owns them (the fields cleared, so no later `free` touches them). Never raises."""
    if kept is None:
        ran.free()
    else:
        ran.arena = 0
        ran.store = 0


def _result(mut ran: MetaIterImpOut, var kept: PythonObject, plan: MemberPlan, plan_key: PythonObject,
            context: PythonObject) raises -> PythonObject:
    """The operation's (`ran.rows`, `ran.cols`) result (the door's `_take2`), then the run words settled
    (`kept`: the owner of a result state that already keeps these words, None: none)."""
    var rows = ran.rows
    var cols = ran.cols
    var offset = ran.offset
    try:
        var result = _taken(ran, offset, rows, cols, kept, plan, plan_key, context)
        _settle(ran, kept)
        return result
    except error:
        _settle(ran, kept)
        raise error^


def _pack_ridge(model: PythonObject, fields: PythonObject, mut box: MetaIterImpFitBox, plan: MemberPlan,
                plan_key: PythonObject, context: PythonObject, mut kept: PythonObject) raises:
    """PACK of the built-in ridge's fitted vectors, the door's :695-710 in its order: `n_iter_`,
    `imputation_sequence_` ((j, coef, intercept) per finished step), `_posterior`, `_rng`, `_post_step`; each
    vector `_taken` from the rounds words as the door's `_take1` took it from the rounds arena (`kept`: the owner
    of the result state of any vector the door returned without a copy). The rounds words are settled here
    unless they are the result's (`rounds_is_out`: the caller settles them with the result, `kept` carried)."""
    var nk = prep_keys()
    var dk = len(box.fitted.keep)
    var words = box.out.copy() if box.rounds_is_out else box.rounds.copy()
    try:
        py_setitem(fields, nk[].k_n_iter_, PythonObject(box.fitted.n_iter))
        var sequence = Python.list()
        for s in range(len(box.fitted.seq_j)):  # driver-loop: fitted imputation sequence (finished imputation steps)
            _ = py_call(sequence.append, Python.tuple(
                box.fitted.seq_j[s], _taken(words, box.fitted.seq_coef[s], dk, 0, kept, plan, plan_key, context),
                _taken(words, box.fitted.seq_inter[s], 1, 0, kept, plan, plan_key, context)))
        py_setitem(fields, nk[].k_imputation_sequence_, sequence)
        var post = Python.list()
        for s in range(len(box.fitted.post_sig)):  # driver-loop: fitted posterior (finished imputation steps)
            var side = box.fitted.post_side[s]
            _ = py_call(post.append, Python.tuple(
                _nbl_obj(box.fitted.post_has_nbl[s], box.fitted.post_nbl[s]),
                _taken(words, box.fitted.post_sig[s], side * side, 0, kept, plan, plan_key, context),
                _taken(words, box.fitted.post_al[s], 2, 0, kept, plan, plan_key, context),
                _taken(words, box.fitted.post_means[s], dk, 0, kept, plan, plan_key, context)))
        py_setitem(fields, nk[].k__posterior, post)
        py_setitem(fields, nk[].k__rng, _u64_obj(box.fitted.rng))
        py_setitem(fields, nk[].k__post_step, PythonObject(box.fitted.post_step))
    finally:
        if not box.rounds_is_out:
            _settle(box.rounds, kept)
            kept = PythonObject(None)  # the result's words are other words: their own result state, if any


# Audit lane AIMP (wave 6): lane ENS2's imputer-level hold of the steps (`_iterimp_keep` / `_iterimp_keys`, THE
# OBJECT FORM keyed by the identity of `imputation_sequence_`, `_step_classes` and each step estimator) is
# deleted: it served a step estimator's state as it was at the imputer's fit after the user refit, replaced
# the fitted attributes of, or set_params on that estimator, where the door's transform read each step
# estimator's own held state per call (`_held_steps`, `member_held`: a hit when nothing changed). The steps are
# again their estimators' (`_member_pack`, `member_held_adopt`), read per transform as the door read them.


def _f32_array(values: List[Float32], context: PythonObject) raises -> PythonObject:
    # A fitted float32 vector (`_Prog.get(off, count)`) from the RUN's copy.
    var nk = prep_keys()
    var out = classical_typed(Python.tuple(len(values)), "<f4", py_item(context, nk[].k_output_context))
    if len(values) > 0:
        unsafe_memcpy(dest=F32P(unsafe_from_address=Int(py=classical_address(out))),
                      src=F32P(unsafe_from_address=Int(values.unsafe_ptr())), count=len(values))
    _ = values  # the RUN's copy stays alive through the native copy above
    return out


# ---------------------------------------------------------------- fit: UNPACK
def _initial(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The initial `SimpleImputer(missing_values, strategy=initial_strategy,
    fill_value, keep_empty_features)`: a fresh instance holding
    SimpleImputer.__init__'s six parameters and this estimator's `device`
    (None for an instance saved before the parameter existed), its route
    resolved for this operation's context, its parameter refusals raised.
    The RUN fits it; PACK stores its fitted fields."""
    var nk = prep_keys()
    var fields = py_fields(model)
    var cls = py_item(py_item(context, nk[].k_prep_owner_classes), nk[].k_SimpleImputer)
    var imputer = py_call(_b().object.__new__, cls)
    var own = py_fields(imputer)
    py_setitem(own, nk[].k_missing_values, py_item(fields, nk[].k_missing_values))
    py_setitem(own, nk[].k_strategy, py_item(fields, nk[].k_initial_strategy))
    py_setitem(own, nk[].k_fill_value, py_item(fields, nk[].k_fill_value))
    py_setitem(own, nk[].k_copy, PythonObject(True))
    py_setitem(own, nk[].k_add_indicator, PythonObject(False))
    py_setitem(own, nk[].k_keep_empty_features, py_item(fields, nk[].k_keep_empty_features))
    py_setitem(own, nk[].k_device, py_get(fields, nk[].k_device))
    _ = prep_route_context(imputer, context)
    _precheck(imputer, "simple_imputer", context)
    return imputer


def _initial_request(imputer: PythonObject, n: Int, d: Int, mode: PythonObject, entries: PythonObject,
                     context: PythonObject) raises -> ImputerFit:
    # `_imputer_fit`'s UNPACK of the initial imputer's parameters (X is owner 0).
    var fields = py_fields(imputer)
    var strategy_field = fields["strategy"]
    var name = String(strategy_field) if _is_str(strategy_field) else String("")
    var strategy = IMP_MEAN
    if name == "median":
        strategy = IMP_MEDIAN
    elif name == "most_frequent":
        strategy = IMP_MOST_FREQUENT
    elif name == "constant":
        strategy = IMP_CONSTANT
    elif name != "mean":
        raise Error("mojolearn: SimpleImputer strategy " + _repr(strategy_field) + " is not valid")
    var konst = strategy == IMP_CONSTANT
    var fill_value = fields["fill_value"]
    if konst and fill_value is not None and not _real_like(fill_value, context):
        raise Error("TypeError: mojolearn: SimpleImputer fill_value must be numeric")
    var mark = _missing_mark(fields["missing_values"])
    var fill = 0.0
    if konst and fill_value is not None:
        fill = _float(fill_value)
    return ImputerFit(n, d, 0, mark[0], mark[1], strategy,
                      strategy == IMP_MEDIAN and _qselect(mode, entries, context),
                      (_fam(mode, entries) & IDN_STATS_BLOCKED) != 0, fill, _truth(fields["keep_empty_features"]))


def _order_code(fields: PythonObject) raises -> Int:
    var nk = prep_keys()
    var name = String(py_item(fields, nk[].k_imputation_order))  # admitted by `_refuse`
    if name == "descending":
        return II_DESCENDING
    if name == "roman":
        return II_ROMAN
    if name == "arabic":
        return II_ARABIC
    if name == "random":
        return II_RANDOM
    return II_ASCENDING


def _fit_request(model: PythonObject, values: PythonObject, init: ImputerFit, mode: PythonObject,
                 entries: PythonObject, caps: XprepCaps) raises -> IterImpFit:
    # UNPACK: this estimator's parameters, read once into the typed request.
    var nk = prep_keys()
    var b = _b()
    var fields = py_fields(model)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    var mark = _missing_mark(py_item(fields, nk[].k_missing_values))
    var nnf_field = py_item(fields, nk[].k_n_nearest_features)
    var nnf = II_NONE if nnf_field is None else Int(py=py_call(b.int, nnf_field))
    return IterImpFit(init.copy(), n, d, mark[0], mark[1], (_fam(mode, entries) & IDN_STATS_BLOCKED) != 0,
                      xprep_r3("work"), caps.has_out, _order_code(fields),
                      _truth(py_item(fields, nk[].k_skip_complete)), _truth(py_item(fields, nk[].k_sample_posterior)),
                      _truth(py_item(fields, nk[].k_add_indicator)), Int(py=py_call(b.int, py_item(fields, nk[].k_max_iter))),
                      nnf, _float(py_item(fields, nk[].k_tol)), _u64_of(py_item(fields, nk[].k_random_state)),
                      _per_bound(py_item(fields, nk[].k_min_value), d), _per_bound(py_item(fields, nk[].k_max_value), d))


# ---------------------------------------------------------------- fit: PACK
def _pack_initial(model: PythonObject, imputer: PythonObject, fitted: IterImpFitted, mode: PythonObject, d: Int,
                  context: PythonObject) raises:
    """The initial imputer's fitted fields (`_imputer_fit`'s PACK: one object
    for statistics_ and _fill when they are the same values), then this
    estimator's fields that the prologue decided."""
    var nk = prep_keys()
    var own = py_fields(imputer)
    var statistics = _f32_array(fitted.statistics, context)
    py_setitem(own, "statistics_", statistics)
    py_setitem(own, "_fill", statistics if fitted.shared else _f32_array(fitted.fill, context))
    py_setitem(own, "_keep", _int_list(fitted.keep))
    py_setitem(own, "_indicator", _int_list(List[Int]()))
    py_setitem(own, "numeric_mode_", mode)
    py_setitem(own, "n_features_in_", d)
    var fields = py_fields(model)
    py_setitem(fields, nk[].k_initial_imputer_, imputer)
    py_setitem(fields, nk[].k__keep, _int_list(fitted.keep))
    # the kept positions with no observed value at fit, which transform marks
    # not missing as scikit-learn's `_is_empty_feature` does
    py_setitem(fields, "_empty_kept", _int_list(fitted.empty))
    py_setitem(fields, nk[].k__bounds_k, _float_list(fitted.bounds))
    py_setitem(fields, nk[].k__indicator, _int_list(fitted.indicator))
    py_setitem(fields, nk[].k_n_features_with_missing_, PythonObject(fitted.n_missing))
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))


def _nbl_obj(has: Bool, nbl: List[Int]) raises -> PythonObject:
    if not has:
        return PythonObject(None)
    return _int_list(nbl)


# ---------------------------------------------------------------- a supplied estimator as a member
struct _Member(Movable):
    """The supplied estimator's hold as a native member, built once per fit
    (`_member`): `owner` (its plan and the pins that keep its images loaded,
    alive through PACK), `template` the first step's clone (the admission
    read its fields) and `fields` its instance dictionary, `member_context`
    the family's context, `fields_get` the plan's field reader (for the
    other steps' clones), `plan_key` the class's import-time plan (the
    held-state record's key), `borrows` / `release` the kind's
    MEMBER_BORROWS_FIT and GIL bits, `classifier` a classifier kind whose
    PREDICT writes codes of `code_dtype` (lane mf-iterimp3); `cw_refusal`
    the estimator's own words for a class_weight it refuses (lane mf-left4:
    raised by the RUN at its first classifier fit, where the estimator's own
    first fit raised them); `marker_word` the plan word of the -1 marker's
    code for LabelPropagation / LabelSpreading (-1: a kind without one; lane
    mf-iterimp7)."""
    var owner: MemberOwner
    var plan_key: PythonObject
    var template: PythonObject
    var fields: PythonObject
    var member_context: PythonObject
    var fields_get: PythonObject
    var borrows: Bool
    var release: Bool
    var classifier: Bool
    var code_dtype: Int
    var cw_refusal: String
    var marker_word: Int
    # A DecisionTree* splitter='random' estimator (lane w3f2-cal): `template`
    # is its clone's inner ExtraTrees forest; `dt_context` the tree's family
    # context, which builds each later step's inner forest at PACK.
    var dt_random: Bool
    var dt_context: PythonObject

    def __init__(out self):
        self.cw_refusal = String("")
        self.owner = MemberOwner()
        self.plan_key = PythonObject(None)
        self.template = PythonObject(None)
        self.fields = PythonObject(None)
        self.member_context = PythonObject(None)
        self.fields_get = PythonObject(None)
        self.borrows = False
        self.release = False
        self.classifier = False
        self.code_dtype = MEMBER_I32
        self.marker_word = -1
        self.dt_random = False
        self.dt_context = PythonObject(None)


def _posterior_family(family: Int) -> Bool:
    """The families whose PREDICT_STD writes the same query's mean to
    `call.y` when given (core/gp_member.mojo, core/xlinear_member.mojo): the
    pair a sample_posterior step draws from, in one member call."""
    return family == MEMBER_FAMILY_GP or family == MEMBER_FAMILY_XLINEAR


def _member(estimator: PythonObject, posterior: Bool, context: PythonObject) raises -> _Member:
    """UNPACK, once per fit: the estimator as a native member, the only
    route of a supplied estimator (lane mf-iterimp7: the door rounds are
    deleted). Its KIND fits and predicts one target (a regressor, or a
    classifier: lane mf-iterimp3, fitted on each step's codes as
    scikit-learn fits it on the float target; the kind's own capability bit
    says which, so a meta kind over a classifier reads codes whatever its
    class's `_estimator_type`), and for sample_posterior one whose kind
    publishes PREDICT_STD answering the same query's mean too
    (`_posterior_family`: GaussianProcessRegressor, BayesianRidge,
    ARDRegression).

    Raises, in this order: the family's admission words (its own fit door's
    refusal of a setting, raised natively since the round-6 admissions,
    where the door rounds' first step fit raised them); the pre-mark words
    for a class whose family admits nothing for it (a predict-only saved
    model such as HostGBDT, whose clone holds no model); `_refuse`'s
    posterior words for a kind with no posterior pair; scikit-learn's
    parameter words for a kind that does not fit or predict."""
    var out = _Member()
    # TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    var b = _b()
    var name = String(py_type(estimator).__name__)
    var plan = prep_estimator_plan(estimator, context)
    if plan is None or py_get(plan, "member") is None:
        # `_refuse` admitted the class and refused one without predict;
        # every connected class with a predict carries a member mark.
        raise Error("TypeError: mojolearn: IterativeImputer requires a mojolearn estimator; got " + name)
    var template = prep_estimator_clone(estimator, context)
    var member_context = plan["context"]
    var fields_get = plan["fields_get"]
    var fields = py_call(fields_get, template, py_type(template))
    # A DecisionTree* splitter='random' (lane w3f2-cal): the tree's own fit
    # grows its inner one-tree ExtraTrees forest (bindings/trees_public_forest_door.mojo
    # `dt_random_fit`), so its member is that inner forest's, as AdaBoost's
    # member rounds admit it (bindings/member_ensemble_boundary_door.mojo,
    # `forest_dt_random_inner`): the template becomes the clone's unfitted
    # inner forest, admitted below as an extra-trees member; PACK packs each
    # step into a clone's inner forest, which the clone adopts (`_member_pack`).
    # Once per fit; the same rows, seed and settings the tree's own fit hands
    # its inner forest.
    var tree_mark = member_mark(plan, b)
    if tree_mark.family == MEMBER_FAMILY_TREE:
        var splitter = py_get(fields, "splitter")
        if splitter is not None and py_type(splitter) is b.str and String(splitter) == "random":
            out.dt_random = True
            out.dt_context = member_context
            template = forest_dt_random_inner(template, forest_kind(template, member_context), member_context)
            plan = prep_estimator_plan(template, context)
            if plan is None or py_get(plan, "member") is None:
                raise Error("TypeError: mojolearn: IterativeImputer requires a mojolearn estimator; got " + name)
            member_context = plan["context"]
            fields_get = plan["fields_get"]
            fields = py_call(fields_get, template, py_type(template))
    # LabelPropagation / LabelSpreading read -1 in y as unlabeled: admitted
    # with deferred labels (an empty list: the codes 0 .. classes-1), each
    # step writes its -1 class's code into the marker word (RUN), as model
    # selection's units do after their encode (lane mf-meta5).
    var mark = member_mark(plan, b)
    var marker = xneighbors_kind_reads_marker(mark.family, mark.kind)
    var labels = Python.list() if marker else PythonObject(None)
    # The family's admission, raising its own fit door's words.
    var owner = member_admit_labeled(template, fields, plan, member_context, b, labels)
    if not owner.published:
        raise Error("TypeError: mojolearn: IterativeImputer requires a mojolearn estimator; got " + name)
    # The mask of THIS kind (the family's union holds its other kinds'
    # bits): one state minted, asked and released, once per fit.
    var mask = member_kind_capabilities(owner.plan)
    var classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
    if posterior and (classifier or not _posterior_family(owner.plan.family)
                      or (mask & MEMBER_CAN_PREDICT_STD) == 0):
        raise Error(_POSTERIOR_WORDS)  # `_refuse`'s words (lane mf-ens6b)
    if (mask & (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT)) != (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT):
        raise Error(_has_methods_words(estimator))
    # A classifier's class_weight dict is keyed by the step's values, read
    # into the KEYED tail here (lane mf-adm3); each step makes its table over
    # its classes (x_prep/iterimp_run.mojo `_member_step`). A value or a key
    # the estimator refuses leaves its words for the RUN's first classifier
    # fit (lane mf-left4). Every family whose tail can be pending reads a
    # dict (bindings/member_class_weight_unpack.mojo `_dict_values`), so the
    # False answer is unreachable; it is refused rather than served wrong.
    var refusal = String("")
    var complete = True
    try:
        complete = member_cw_fill_keyed(owner, template, fields, member_context, b)
    except error:
        refusal = String(error)
    if not complete:
        raise Error("TypeError: mojolearn: IterativeImputer cannot read the class_weight of " + name)
    if classifier:
        # The element type of its predicted codes is asked once by the META FIT after the prologue, where this
        # admission ran before (core/meta_iterimp_run.mojo `meta_iterimp_fit`, the same query; lane ENS2), or
        # on the door's route by `_member_codes` where this admission ran (audit lane AIMP).
        out.classifier = True
        if marker and len(owner.plan.params) > LP_MARKER_WORD:
            out.marker_word = LP_MARKER_WORD
    out.cw_refusal = refusal
    out.borrows = (mask & MEMBER_BORROWS_FIT) != 0
    out.release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    out.owner = owner^
    out.plan_key = plan
    out.template = template
    out.fields = fields
    out.member_context = member_context
    out.fields_get = fields_get
    return out^


def _member_codes(mut member: _Member, dk: Int) raises:
    """The tail of the door's `_member` (f2ed0dbf1e :582-587, unchanged) that needs the kept count `dk`: a
    classifier kind's element type of its predicted codes, asked once (two classes stand in for the steps'
    counts: the type is the kind's). Audit lane AIMP: the door's route calls it where the door's `_member`
    asked it (after the prologue, two or more kept features); the META route asks the same query in its FIT
    (core/meta_iterimp_run.mojo `meta_iterimp_fit`)."""
    if member.classifier:
        var two = member.owner.plan.copy()
        two.classes = 2
        member.code_dtype = member_output_dtype(two, MEMBER_OP_PREDICT, max(dk - 1, 1), 1, MEMBER_I32)


def _member_pack(estimator: PythonObject, member: _Member, mut fit: IterImpMemberFit, labels: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    """PACK of the member rounds: `imputation_sequence_`, one (feat_idx,
    neighbor_feat_idx, estimator) triple per finished step, each estimator a
    clone of the supplied one (the first is the admission's) with the step's
    member state written into it (`member_pack`: the attributes its own fit
    writes). One clone per step, as scikit-learn clones per step. Each step's state
    is then HANDED to its estimator (`member_held_adopt`, lane mf-iterimp2):
    transform predicts through it with no import; its word in `fit.states`
    becomes 0 so `iterimp_member_free` leaves it to the estimator. (Audit lane
    AIMP: restored unchanged from f2ed0dbf1e :603-667 on both routes; lane ENS2
    had left the states to the imputer's META state.) A
    classifier step's estimator gets its labels as its own fit publishes
    them for the float target (`_public_labels` over the classes as Python
    floats, `member_pack_labeled`), its plan the step's class count; the
    labels are also kept in `labels` (one entry per step, None for a
    regressor), which the door stores as `_step_classes` for transform."""
    var b = _b()
    var seq = Python.list()
    for s in range(len(fit.states)):  # driver-loop: over the fitted imputation steps (one clone and one pack each)
        var est = member.template
        var fields = member.fields
        var published_est = est
        if member.dt_random:
            # A random-splitter tree (lane w3f2-cal, `_member`): the step's
            # tree clone, its inner forest built as the tree's own fit builds
            # it; the step packs into the inner forest, the tree adopts it
            # (`forest_dt_random_adopt`, its own fit's PACK) before the held
            # state is handed over, and the tree is the published estimator.
            published_est = prep_estimator_clone(estimator, context)
            est = forest_dt_random_inner(published_est, forest_kind(published_est, member.dt_context),
                                         member.dt_context)
            fields = py_call(member.fields_get, est, py_type(est))
        elif s > 0:
            est = prep_estimator_clone(estimator, context)
            fields = py_call(member.fields_get, est, py_type(est))
            published_est = est
        if len(fit.classes[s]) == 0:
            member_pack(est, fields, member.member_context, b, member.owner.plan, fit.states[s])
            if member.dt_random:
                forest_dt_random_adopt(published_est, est)
            if member_held_adopt(est, member.plan_key, member.member_context, member.owner.pins, member.owner.plan,
                                 fit.states[s]):
                fit.states[s] = 0  # the estimator's now
            _ = py_call(labels.append, PythonObject(None))
        else:
            var plan = member.owner.plan.copy()
            plan.classes = len(fit.classes[s])
            if member.marker_word >= 0:
                # the -1 class's code, as the step's fit read it (`iterimp_marker_code`):
                # the pack leaves it out of classes_, the held state predicts around it
                var code = iterimp_marker_code(fit.classes[s])
                if code >= 0:
                    plan.params[member.marker_word] = Float64(code)
            var values = Python.list()
            for c in range(len(fit.classes[s])):  # driver-loop: over one step's classes
                _ = py_call(values.append, PythonObject(Float64(fit.classes[s][c])))
            var published = _public_labels(values, member.member_context)
            member_pack_labeled(est, fields, member.member_context, b, plan, fit.states[s], published)
            if member.dt_random:
                forest_dt_random_adopt(published_est, est)
            if member_held_adopt(est, member.plan_key, member.member_context, member.owner.pins, plan,
                                 fit.states[s]):
                fit.states[s] = 0  # the estimator's now
            _ = py_call(labels.append, published)
        _ = py_call(seq.append, Python.tuple(fit.seq_j[s], _int_list(fit.seq_nbl[s]), published_est))
    return seq


# ---------------------------------------------------------------- fit
def _fit_transform(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    # UNPACK: the refusals, the selection (ONCE per operation: every program
    # of the rounds runs on it), X, the initial imputer and the request.
    _refuse(model, context)
    var fields = py_fields(model)
    var mode = _default_mode(context)
    var entries = scaler_entries(model, mode, context)
    var caps = enc_caps(model, entries)
    var estimator = py_item(fields, nk[].k_estimator)
    var has_member = estimator is not None
    var posterior = _truth(py_item(fields, nk[].k_sample_posterior))  # `_refuse` read the same field
    # THE ONE DECISION (audit lane AIMP), once per fit, before X is read, reading no row: the META_ITERIMP
    # route (`_iterimp_route`), and for a supplied estimator its admission as a member (`_member`, the door's
    # UNPACK of it, :493-600). The door made that admission after the prologue and only with two or more kept
    # features (:718-729), so a refusal is KEPT here and raised after the initial PACK when the fit has two or
    # more kept features (the META FIT's `stopped`, or the door's route at its own point), as the door raised
    # it; with fewer, never. The door's route, whole, serves what the member cannot: no META route on this
    # build, or a kind with neither GIL bit (the door held the GIL around its member calls only).
    var route = _iterimp_route(model, entries, context, caps)
    var member = _Member()
    var refusal = String("")
    var admitted = False
    if has_member:
        try:
            member = _member(estimator, posterior, context)
            admitted = True
        except error:
            refusal = String(error)
    if not route.published or (admitted and not member.release):
        return _door_fit_transform(model, x, context, fields, mode, entries, caps, admitted, member^, refusal)
    var values = xprep_values(x, entries, context)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    var imputer = _initial(model, context)
    var request = _fit_request(model, values, _initial_request(imputer, n, d, mode, entries, context), mode,
                               entries, caps)
    var run = IterImpMember(MemberPlan(), False, request.posterior)
    if admitted:
        run = IterImpMember(member.owner.plan.copy(), member.borrows, request.posterior)
        run.classifier = member.classifier
        run.cw_refusal = member.cw_refusal
        run.marker_word = member.marker_word
    # RUN: NEW + FIT of the META_ITERIMP member (core/meta_iterimp_run.mojo) with the GIL released: its x_prep
    # programs (the door's runner released the GIL around each) and the member calls of a kind with
    # MEMBER_GIL_FREE or MEMBER_GIL_DOOR (the door's runner released it around each); nothing else runs in it
    var plan = MemberPlan()
    swap(plan, route.plan)  # moved out of the view: no second copy (SHR-B)
    var box = MetaIterImpFitBox(request^, run^, has_member, admitted, MEMBER_GIL_DOOR)
    var call = member_new(plan)
    try:
        _iterimp_call(plan, call, MEMBER_OP_FIT, values, Int(UnsafePointer(to=box)), True, context)
    except error:
        member_free(plan, call)
        if box.prologue_done:
            # the door wrote the initial imputer's attributes before its rounds raised (:716)
            _pack_initial(model, imputer, box.fitted, mode, d, context)
        raise error^
    var state = call.state
    # PACK, in the door's order (:692-711, :716-753)
    try:
        _pack_initial(model, imputer, box.fitted, mode, d, context)
        if box.stopped:
            raise Error(refusal)  # the admission's words, where the door's `_member` raised them (:729)
        var result = PythonObject(None)
        if not has_member:
            var kept = PythonObject(None)
            _pack_ridge(model, fields, box, plan, entries, context, kept)
            result = _result(box.out, kept, plan, entries, context)
            if member_held_type_ready():
                # the ridge's (empty) META state, held by the estimator for its transforms (no array, no word);
                # from the owner's allocation on the owner frees it, so it is no longer this call's
                var held_state = state
                state = 0
                _ = member_held_scalars_keep(model, entries, context, entries, plan, held_state, List[Float64]())
            return result
        var dk = len(box.fitted.keep)
        if dk < 2:
            # scikit-learn's edge case (fewer than two kept features): n_iter_ = 0, no step, the initial
            # imputation; the estimator is never fitted (door :718-727)
            py_setitem(fields, nk[].k__rng, _u64_obj(box.fitted.rng))
            py_setitem(fields, nk[].k__post_step, PythonObject(0))
            py_setitem(fields, nk[].k_n_iter_, PythonObject(0))
            py_setitem(fields, nk[].k_imputation_sequence_, Python.list())
            py_setitem(fields, "_step_classes", Python.list())
            return _result(box.out, PythonObject(None), plan, entries, context)
        # PACK (every state is released after it, on every path): each step's state HANDED to its step
        # estimator (`_member_pack`, `member_held_adopt`), the rest freed (door :740-749)
        var run_member = box.member.copy()
        try:
            var labels = Python.list()
            var seq = _member_pack(estimator, member, box.fit, labels, context)
            py_setitem(fields, nk[].k__rng, _u64_obj(box.fit.rng))
            py_setitem(fields, nk[].k__post_step, PythonObject(0))
            py_setitem(fields, nk[].k_n_iter_, PythonObject(box.fit.n_iter))
            py_setitem(fields, nk[].k_imputation_sequence_, seq)
            py_setitem(fields, "_step_classes", labels)
        finally:
            iterimp_member_free(run_member, box.fit)
        # The steps' fit notices, in step order, as the estimator's own fits raised them (door :751).
        member_fit_notices_raise(box.fit.notices, member.member_context)
        _ = member.owner.published  # the member's images stay loaded past its last call
        return _result(box.out, PythonObject(None), plan, entries, context)
    finally:
        box.out.free()  # nothing when `_result` took it
        box.rounds.free()
        if state != 0:
            # the fit's META state: it keeps nothing a later call reads (the ridge's is held above)
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
        _ = route.keeper  # the route's entries stay pinned past the member calls


def _door_fit_transform(model: PythonObject, x: PythonObject, context: PythonObject, fields: PythonObject,
                        mode: PythonObject, entries: PythonObject, caps: XprepCaps, admitted: Bool,
                        var member: _Member, refusal: String) raises -> PythonObject:
    """THE DOOR'S ROUTE of fit / fit_transform (audit lane AIMP): the door's `_fit_transform` (03f5cd3028
    :671-753), UNCHANGED from X's UNPACK on, run when the META_ITERIMP member cannot serve this fit
    (`_fit_transform`'s decision). Its UNPACK up to the selection ran in the caller, once; the supplied
    estimator's admission too (`member`, or its `refusal` when not `admitted`), raised or completed
    (`_member_codes`) exactly where the door's `_member` ran."""
    var nk = prep_keys()
    var values = xprep_values(x, entries, context)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    var imputer = _initial(model, context)
    var request = _fit_request(model, values, _initial_request(imputer, n, d, mode, entries, context), mode,
                               entries, caps)
    var runner = _DoorRunner(values, entries, context, caps)
    var estimator = py_item(fields, nk[].k_estimator)
    if estimator is None:
        # RUN: the built-in Bayesian ridge, every program typed (x_prep/iterimp_run.mojo)
        var fitted = iterimp_fit(runner, request)
        # PACK
        _pack_initial(model, imputer, fitted, mode, d, context)
        var dk = len(fitted.keep)
        var got = runner.held[fitted.rounds]
        py_setitem(fields, nk[].k_n_iter_, PythonObject(fitted.n_iter))
        var sequence = Python.list()
        for s in range(len(fitted.seq_j)):  # driver-loop: fitted imputation sequence views (finished imputation steps)
            _ = py_call(sequence.append, Python.tuple(fitted.seq_j[s], _take1(got, fitted.seq_coef[s], dk, context),
                                                      _take1(got, fitted.seq_inter[s], 1, context)))
        py_setitem(fields, nk[].k_imputation_sequence_, sequence)
        var post = Python.list()
        for s in range(len(fitted.post_sig)):  # driver-loop: fitted posterior views (finished imputation steps)
            var side = fitted.post_side[s]
            _ = py_call(post.append, Python.tuple(_nbl_obj(fitted.post_has_nbl[s], fitted.post_nbl[s]),
                                                  _take1(got, fitted.post_sig[s], side * side, context),
                                                  _take1(got, fitted.post_al[s], 2, context),
                                                  _take1(got, fitted.post_means[s], dk, context)))
        py_setitem(fields, nk[].k__posterior, post)
        py_setitem(fields, nk[].k__rng, _u64_obj(fitted.rng))
        py_setitem(fields, nk[].k__post_step, PythonObject(fitted.post_step))
        return _take2(runner.held[fitted.out_handle], fitted.out_offset, n, fitted.cols, context)
    # A supplied estimator: the typed prologue (programs 1 to 4), then the
    # rounds over its native member (the only route; lane mf-iterimp7)
    var fitted = IterImpFitted()
    var plan = iterimp_prepare(runner, request, fitted)
    _pack_initial(model, imputer, fitted, mode, d, context)
    var dk = len(fitted.keep)
    if dk < 2:
        # scikit-learn's edge case (fewer than two kept features): n_iter_ = 0,
        # no step, the initial imputation; the estimator is never fitted
        iterimp_initial_only(runner, request, plan, fitted)
        py_setitem(fields, nk[].k__rng, _u64_obj(fitted.rng))
        py_setitem(fields, nk[].k__post_step, PythonObject(0))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(0))
        py_setitem(fields, nk[].k_imputation_sequence_, Python.list())
        py_setitem(fields, "_step_classes", Python.list())
        return _take2(runner.held[fitted.out_handle], fitted.out_offset, n, fitted.cols, context)
    # UNPACK of the member (raises the family's, scikit-learn's or the posterior words): the decision's
    # admission, raised or completed here, where the door's `_member` ran (audit lane AIMP)
    if not admitted:
        raise Error(refusal)
    _member_codes(member, dk)
    # RUN: the rounds over the native member (x_prep/iterimp_run.mojo)
    runner.release_members = member.release
    var run = IterImpMember(member.owner.plan.copy(), member.borrows, request.posterior)
    run.classifier = member.classifier
    run.code_dtype = member.code_dtype
    run.cw_refusal = member.cw_refusal
    run.marker_word = member.marker_word
    var fit = IterImpMemberFit()
    iterimp_member_rounds(runner, request, plan, fitted, run, fit)
    # PACK (every state is released after it, on every path)
    try:
        var labels = Python.list()
        var seq = _member_pack(estimator, member, fit, labels, context)
        py_setitem(fields, nk[].k__rng, _u64_obj(fit.rng))
        py_setitem(fields, nk[].k__post_step, PythonObject(0))
        py_setitem(fields, nk[].k_n_iter_, PythonObject(fit.n_iter))
        py_setitem(fields, nk[].k_imputation_sequence_, seq)
        py_setitem(fields, "_step_classes", labels)
    finally:
        iterimp_member_free(run, fit)
    # The steps' fit notices, in step order, as the estimator's own fits raised them.
    member_fit_notices_raise(fit.notices, member.member_context)
    _ = member.owner.published  # the member's images stay loaded past its last call
    return _take2(runner.held[fit.out_handle], fit.out_offset, n, fit.cols, context)


# ---------------------------------------------------------------- transform
def _steps(sequence: PythonObject, posts: PythonObject, posterior: Bool) raises -> List[IterImpStep]:
    """UNPACK of the fitted steps: each step's feature and the addresses of its
    coef and intercept vectors (and, with sample_posterior, its neighbour list
    and the addresses and sizes of its sigma, alpha and means). The door
    keeps `sequence` and `posts` alive through the RUN."""
    var out_steps = List[IterImpStep]()
    for s in range(len(sequence)):  # driver-loop: over the fitted imputation steps (one record read each)
        var step = sequence[s]
        var has = False
        var nbl = List[Int]()
        var sig = 0
        var sig_words = 0
        var al = 0
        var al_words = 0
        var means = 0
        var means_words = 0
        if posterior:
            var post = posts[s]
            if post[0] is not None:
                has = True
                nbl = _nbl_of(post[0])
            sig_words = Int(py=post[1].size)
            al_words = Int(py=post[2].size)
            means_words = Int(py=post[3].size)
            sig = Int(py=classical_address(post[1])) if sig_words > 0 else 0
            al = Int(py=classical_address(post[2])) if al_words > 0 else 0
            means = Int(py=classical_address(post[3])) if means_words > 0 else 0
        out_steps.append(IterImpStep(Int(py=step[0]), Int(py=classical_address(step[1])),
                                     Int(py=classical_address(step[2])), has, nbl^, sig, sig_words, al, al_words,
                                     means, means_words))
    return out_steps^


struct _HeldSteps(Movable):
    """transform's hold on the fitted steps' member states (`_held_steps`):
    `steps` (in order, each step's held plan and state), `keepers` the
    estimators' owner objects (kept named until the RUN has joined), `loose`
    the steps whose state no owner keeps (freed by `_held_free`), `release`
    every step's kind allows its member calls with the GIL released."""
    var steps: List[IterImpHeldStep]
    var keepers: PythonObject
    var loose: List[Bool]
    var release: Bool

    def __init__(out self):
        self.steps = List[IterImpHeldStep]()
        self.keepers = PythonObject(None)
        self.loose = List[Bool]()
        self.release = False


def _held_free(mut held: _HeldSteps):
    """Free the states no estimator keeps (never raises; after the RUN, or
    on a refusal)."""
    for s in range(len(held.steps)):  # driver-loop: over the fitted imputation steps (one state each)
        if held.loose[s] and held.steps[s].state != 0:
            try:
                var call = member_call_of(held.steps[s].plan, held.steps[s].state)
                member_free(held.steps[s].plan, call)
            except:
                pass  # member_call_of builds words only; a state that cannot be freed is the store's
            held.steps[s].state = 0


# Audit lane AIMP: lane ENS2's `_step_import` (a fresh import per step on every miss, never the step
# estimator's own held state) is deleted with its caller's change: `_held_steps` reads each step estimator's
# held state again (`member_held`), as the door did.


def _unheld(s: Int, estimator: PythonObject, why: String) raises -> String:
    """transform's refusal of a fitted step whose estimator holds no member
    state it can serve (lane mf-iterimp7: no door rounds remain to answer
    it). A step fitted by these rounds always holds one; this is a step
    whose estimator was replaced or changed after fit."""
    return ("RuntimeError: mojolearn: IterativeImputer's imputation_sequence_ step " + String(s) + " holds a "
            + String(py_type(estimator).__name__) + " " + why + "; fit the imputer again")


def _held_marker_import(est: PythonObject, fields: PythonObject, plan: PythonObject, member_context: PythonObject,
                        b: PythonObject, step_classes: PythonObject, s: Int, needs: Int) raises -> MemberHeld:
    """The held-state IMPORT of a LabelPropagation / LabelSpreading step whose
    estimator holds no state of this process (a deep copy, an unpickled
    imputer): `member_held` admits with no labels, which `_lp_admit` leaves
    unpublished (providers/python/member_xneighbors_boundary_door.mojo
    `_lp_admit`: `owner.labels is None`). Here it is admitted with deferred
    labels as the fit admitted it, the -1 class's code read from the
    imputer's fitted `_step_classes[s]` (the step's classes in code order,
    the marker included; its fitted `classes_` leaves the marker out) into
    LP_MARKER_WORD, and the state imported from its fitted fields
    (`member_state`: X_, label_distributions_, n_iter_). Its predicted codes
    are then the step's codes, as at fit (lane mf-iterimp7). Any other kind:
    unpublished, as before. The state is the operation's (`loose`)."""
    var held = MemberHeld()
    var mark = member_mark(plan, b)
    if not xneighbors_kind_reads_marker(mark.family, mark.kind):
        return held^
    var labels = PythonObject(None)
    if step_classes is not None and s < len(step_classes):
        labels = step_classes[s]
    if labels is None:
        return held^
    var values = _floats_from(labels)
    var owner = member_admit_labeled(est, fields, plan, member_context, b, Python.list())
    if not owner.published or not owner.plan.member.has(needs | MEMBER_CAN_IMPORT):
        return held^
    var classes = List[Float32](capacity=len(values))
    for c in range(len(values)):  # driver-loop: over one step's classes
        classes.append(Float32(values[c]))
    var code = iterimp_marker_code(classes)
    if code >= 0 and len(owner.plan.params) > LP_MARKER_WORD:
        owner.plan.params[LP_MARKER_WORD] = Float64(code)
    owner.plan.classes = len(classes)
    var state = member_state(est, fields, member_context, b, owner.plan)
    if state == 0:
        return held^
    held.plan = owner.plan.copy()
    held.state = state
    held.loose = True
    held.keeper = owner.pins  # the member's images stay loaded through the RUN
    held.published = True
    return held^


def _held_steps(sequence: PythonObject, step_classes: PythonObject, posterior: Bool,
                context: PythonObject) raises -> _HeldSteps:
    """UNPACK, once per transform: every fitted step's estimator as its HELD
    member state (bindings/member_held_door.mojo `member_held`: the state its
    fit handed it, a hit; else one import, kept), each a kind serving
    PREDICT (and, with sample_posterior, PREDICT_STD with the mean:
    `_posterior_family`). A classifier step (its kind's capability bit, as
    the fit read it; lane mf-iterimp3) also needs the labels its fit stored
    (`step_classes`, the fitted `_step_classes`) and the element type of its
    codes (asked once per transform: the kind's). An empty sequence (fewer
    than two kept features: n_iter_ = 0) is served with no step. A step the
    member route cannot serve raises (`_unheld`), after every state taken so
    far is released (lane mf-iterimp7: the door rounds that served it are
    deleted)."""
    var out = _HeldSteps()
    # TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    try:
        var b = _b()
        out.keepers = Python.list()
        var needs = MEMBER_CAN_PREDICT
        if posterior:
            needs |= MEMBER_CAN_PREDICT_STD
        var release = True
        var code_dtype = -1
        for s in range(len(sequence)):  # driver-loop: over the fitted imputation steps (one held-state read each)
            var step = sequence[s]
            var est = step[2]
            var plan = prep_estimator_plan(est, context)
            if plan is None or py_get(plan, "member") is None:
                raise Error(_unheld(s, est, "that is not a native member"))
            var member_context = plan["context"]
            var fields = py_call(plan["fields_get"], est, py_type(est))
            # A random-splitter tree's step (lane w3f2-cal) predicts through
            # its fitted inner ExtraTrees forest, which holds the step's
            # member state (`_member_pack`), as the tree's own predict does.
            var inner = py_get(fields, "_random_inner")
            if inner is not None:
                est = inner
                plan = prep_estimator_plan(est, context)
                if plan is None or py_get(plan, "member") is None:
                    raise Error(_unheld(s, est, "that is not a native member"))
                member_context = plan["context"]
                fields = py_call(plan["fields_get"], est, py_type(est))
            var held = member_held(est, fields, plan, member_context, b, needs)
            if not held.published:
                held = _held_marker_import(est, fields, plan, member_context, b, step_classes, s, needs)
            if not held.published:
                raise Error(_unheld(s, est, "with no fitted member state"))
            # held first, so a refusal below releases it with the others
            # The hold's plan moved into the step (lane SHR-B, F1 option b: no second copy per step per transform);
            # read from the step below.
            var step_plan = MemberPlan()
            swap(step_plan, held.plan)
            out.steps.append(IterImpHeldStep(Int(py=step[0]), _nbl_of(step[1]), step_plan^, held.state))
            out.loose.append(held.loose)
            _ = py_call(out.keepers.append, held.keeper)
            var at = len(out.steps) - 1
            var ask = MemberCall(out.steps[at].plan.route, held.state)
            var mask = member_call(out.steps[at].plan.member, MEMBER_OP_CAPABILITIES, ask)
            var classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
            if posterior and (classifier or not _posterior_family(out.steps[at].plan.family)):
                raise Error(_POSTERIOR_WORDS)
            if (mask & needs) != needs:
                raise Error(_unheld(s, est, "whose member does not predict"))
            if classifier:
                var labels = PythonObject(None)
                if step_classes is not None and s < len(step_classes):
                    labels = step_classes[s]
                if labels is None:
                    raise Error(_unheld(s, est, "without the classes its fit stored"))
                var last = len(out.steps) - 1
                var values = _floats_from(labels)
                if len(values) == 0:
                    raise Error(_unheld(s, est, "without the classes its fit stored"))
                for c in range(len(values)):  # driver-loop: over one step's classes
                    out.steps[last].classes.append(Float32(values[c]))
                if code_dtype < 0:
                    code_dtype = member_output_dtype(out.steps[last].plan, MEMBER_OP_PREDICT,
                                                     max(len(out.steps[last].nbl), 1), 1, MEMBER_I32)
                out.steps[last].code_dtype = code_dtype
            release = release and (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
        out.release = release
    except error:
        _held_free(out)
        raise error^
    return out^


def _apply_request(model: PythonObject, fields: PythonObject, imputer: PythonObject, n: Int, d: Int,
                   mark: Tuple[Bool, Float64], keep_at: Int, bounds_at: Int,
                   indicator_at: Int, posterior: Bool, rng: UInt64, caps: XprepCaps,
                   steps_at: Int, mut fill: PythonObject, context: PythonObject) raises -> IterImpApply:
    """UNPACK of transform's typed request: the initial imputer's transform
    words (`_imputer_transform`'s UNPACK; its fitted fill vector is returned
    in `fill`, which the caller keeps alive through the RUN) and the fitted
    fields. The lists are the caller's, LENT by address (IterImpApply BORROWED LISTS): the caller keeps them alive
    past the RUN."""
    var nk = prep_keys()
    var own = py_fields(imputer)
    _check_width(imputer, d)
    var init_mark = _missing_mark(own["missing_values"])
    fill = _fitted_flat(imputer, "_fill", own["_fill"], context)
    var fill_words = Int(py=fill[2])
    var init = ImputerApply(n, d, 0, init_mark[0], init_mark[1], 1, fill_words, _index_list(own["_keep"]),
                            _index_list(own["_indicator"]))
    return IterImpApply(init^, Int(py=classical_address(fill[1])), n, d, mark[0], mark[1], xprep_r3("work"),
                        caps.has_out, keep_at, bounds_at, indicator_at, posterior, Int(rng & 0x7FFFFFFF),
                        Int(py=py_call(_b().int, py_item(fields, nk[].k__post_step))), steps_at)


def _transform(model: PythonObject, x: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = prep_keys()
    # UNPACK
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_imputation_sequence_):
        raise Error("RuntimeError: mojolearn: this IterativeImputer instance is not fitted yet")
    var mode = py_item(fields, nk[].k_numeric_mode_)
    var entries = scaler_entries(model, mode, context)  # once per operation; passed to every round's programs
    var caps = enc_caps(model, entries)
    var values = xprep_values(x, entries, context)
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    _check_width(model, d)
    var keep = _index_list(py_item(fields, nk[].k__keep))
    var bounds = _bounds_of(model)
    var imputer = py_item(fields, nk[].k_initial_imputer_)
    if not py_contains(py_fields(imputer), nk[].k_n_features_in_):
        raise Error("RuntimeError: mojolearn: this " + _name(imputer) + " instance is not fitted yet")
    var posterior = _truth(py_item(fields, nk[].k_sample_posterior))
    var rng = _u64_of(py_item(fields, nk[].k__rng))
    var sequence = py_item(fields, nk[].k_imputation_sequence_)
    var indicator = _index_list(py_item(fields, nk[].k__indicator))
    var mark = _missing_mark(py_item(fields, nk[].k_missing_values))
    # the kept positions marked not missing (scikit-learn's `_is_empty_feature`)
    var empty_field = py_get(fields, "_empty_kept")
    var empty = _index_list(empty_field) if empty_field is not None else List[Int]()
    # The META_ITERIMP route (one route-record read on a hit; audit lane AIMP): not published, the door's route
    var route = _iterimp_route(model, entries, context, caps)
    if py_item(fields, nk[].k_estimator) is not None:
        # The fitted steps' held member states (lane mf-iterimp2), the only
        # route of a supplied estimator since the door rounds' deletion (lane
        # mf-iterimp7): the step programs, the members' PREDICT /
        # PREDICT_STD on their fitted states (no import on a hit, no Python
        # estimator call). `_held_steps` raises when a step has none.
        # (Audit lane AIMP: read per call from each step estimator, as the door read them, so a step estimator
        # the user refit, edited or set_params on is seen; on Python 3.12+ a hit is a generation read and a
        # record read per step, no import; on 3.10 / 3.11 one import per step per call, as the door.)
        var held = _held_steps(sequence, py_get(fields, "_step_classes"), posterior, context)
        var fill = PythonObject(None)
        var no_steps = List[IterImpStep]()
        var request = _apply_request(model, fields, imputer, n, d, mark, Int(UnsafePointer(to=keep)),
                                     Int(UnsafePointer(to=bounds)), Int(UnsafePointer(to=indicator)), posterior, rng,
                                     caps, Int(UnsafePointer(to=no_steps)), fill, context)
        request.empty_at = Int(UnsafePointer(to=empty))
        if not route.published or not held.release:
            # THE DOOR'S ROUTE (03f5cd3028 :1005, :1017-1030, unchanged): no META route on this build, or a step
            # kind with neither GIL bit (the door held the GIL around its member calls only)
            var runner = _DoorRunner(values, entries, context, caps)
            runner.release_members = held.release
            var applied = IterImpApplied(II_NONE, 0, 0, 0)
            try:
                # RUN (x_prep/iterimp_run.mojo)
                applied = iterimp_member_transform(runner, request, held.steps, rng)
            except error:
                _held_free(held)
                raise error^
            _held_free(held)
            _ = held.keepers  # the estimators' owner objects stay alive past the member calls
            _ = fill  # the fitted fill vector the RUN read stays alive past it
            _ = len(keep)  # the lists the request borrowed by address stay alive past the RUN
            _ = len(bounds)
            _ = len(indicator)
            _ = len(empty)
            _ = len(no_steps)
            # PACK
            py_setitem(fields, nk[].k__rng, _u64_obj(rng))
            return _take2(runner.held[applied.out_handle], applied.out_offset, n, applied.cols, context)
        # RUN: TRANSFORM of a per-call META_ITERIMP state that BORROWS the steps read above (core/ensemble_member.mojo
        # `meta_iterimp_adopt`), the GIL released (every step's kind allows it: `held.release`); the states no
        # estimator keeps are freed after it (`_held_free`), as the door freed them
        # (audit R1-MSE, wave 7: the route's plan read in place; a copy of it per call allocated for nothing)
        ref plan = route.plan
        var box = MetaIterImpApplyBox(request^, rng)
        try:
            var call = member_new(plan)
            try:
                meta_iterimp_adopt(call.state, held.steps.copy(), MEMBER_GIL_DOOR)
                _iterimp_call(plan, call, MEMBER_OP_TRANSFORM, values, Int(UnsafePointer(to=box)), True, context)
            finally:
                member_free(plan, call)
        finally:
            _held_free(held)
        _ = held.keepers  # the estimators' owner objects stay alive past the member calls
        _ = fill  # the fitted fill vector the RUN read stays alive past it
        _ = len(keep)  # the lists the request borrowed by address stay alive past the RUN
        _ = len(bounds)
        _ = len(indicator)
        _ = len(empty)
        _ = len(no_steps)
        _ = route.keeper
        # PACK
        try:
            py_setitem(fields, nk[].k__rng, _u64_obj(box.rng))
            return _result(box.out, PythonObject(None), plan, entries, context)
        finally:
            box.out.free()  # nothing when `_result` took it
    # The initial imputer's transform words (`_imputer_transform`'s UNPACK)
    var posts = py_item(fields, nk[].k__posterior) if posterior else PythonObject(None)
    var fill = PythonObject(None)
    var steps = _steps(sequence, posts, posterior)
    var request = _apply_request(model, fields, imputer, n, d, mark, Int(UnsafePointer(to=keep)),
                                 Int(UnsafePointer(to=bounds)), Int(UnsafePointer(to=indicator)), posterior, rng, caps,
                                 Int(UnsafePointer(to=steps)), fill, context)
    request.empty_at = Int(UnsafePointer(to=empty))
    if not route.published:
        # THE DOOR'S ROUTE (03f5cd3028 :1005, :1037-1044, unchanged): no META route on this build
        var runner = _DoorRunner(values, entries, context, caps)
        # RUN (x_prep/iterimp_run.mojo)
        var applied = iterimp_transform(runner, request)
        _ = fill  # the fitted fill vector the RUN read stays alive past it
        _ = len(keep)  # the lists the request borrowed by address stay alive past the RUN
        _ = len(bounds)
        _ = len(indicator)
        _ = len(empty)
        _ = len(steps)
        _ = sequence  # and the fitted steps' vectors
        _ = posts
        # PACK
        py_setitem(fields, nk[].k__post_step, PythonObject(applied.post_step))
        return _take2(runner.held[applied.out_handle], applied.out_offset, n, applied.cols, context)
    # RUN: TRANSFORM of the ridge's held (empty) META state over the fitted vectors' addresses read above (the
    # door's `_steps` per call); a miss makes one and holds it (no words: nothing fitted is in it). Without the
    # owner type loaded nothing is held: the state is this call's (audit lane AIMP: the keep raised there).
    ref plan = route.plan  # (audit R1-MSE, wave 7: read in place, no copy per call)
    var held = member_held_scalars(model, entries, context, List[Float64]())
    var state = held.state
    var keeper = held.keeper
    var own_state = False
    if not held.published:
        var made = member_new(plan)
        state = made.state
        if member_held_type_ready():
            # from the owner's allocation on the owner frees the state (never this call)
            keeper = member_held_scalars_keep(model, entries, context, entries, plan, state, List[Float64]())
        else:
            own_state = True
    var box = MetaIterImpApplyBox(request^, rng)
    try:
        var call = member_call_of(plan, state)
        _iterimp_call(plan, call, MEMBER_OP_TRANSFORM, values, Int(UnsafePointer(to=box)), True, context)
    finally:
        if own_state:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = fill  # the fitted fill vector the RUN read stays alive past it
    _ = len(keep)  # the lists the request borrowed by address stay alive past the RUN
    _ = len(bounds)
    _ = len(indicator)
    _ = len(empty)
    _ = len(steps)
    _ = sequence  # and the fitted steps' vectors
    _ = posts
    _ = route.keeper
    # PACK
    try:
        py_setitem(fields, nk[].k__post_step, PythonObject(box.post_step))
        return _result(box.out, PythonObject(None), plan, entries, context)
    finally:
        box.out.free()  # nothing when `_result` took it


# ---------------------------------------------------------------- the door
def prep_iterimp_call(model: PythonObject, op: Int, operation: String, args: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    """IterativeImputer.fit(X, y=None) (returns the model), fit_transform(X,
    y=None) and transform(X)."""
    if op == PREP_OPN_FIT:
        _ = _fit_transform(model, args[0], context)
        return model
    if op == PREP_OPN_FIT_TRANSFORM:
        return _fit_transform(model, args[0], context)
    if op == PREP_OPN_TRANSFORM:
        return _transform(model, args[0], context)
    raise Error("TypeError: the native IterativeImputer owner does not serve " + operation)
