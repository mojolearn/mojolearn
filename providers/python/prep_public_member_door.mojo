# SPDX-License-Identifier: Apache-2.0
"""The PUBLIC adapter of the Prep family (lane pyout-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 3): a public Prep
estimator's fit, fit_transform and transform as UNPACK -> `member_call` -> PACK over the family's native member
(core/prep_member.mojo), the one implementation. The estimator's door (bindings/robust_native_pack.mojo for
RobustScaler) keeps its parameter and lifecycle operations and calls these for its data operations; it decides and
computes nothing of its own.

  UNPACK  the estimator's image route, resolved once (`scaler_entries`, `scaler_route_held`: the record reads the
          door made), X through the door's own admission (`xprep_values`: dtype conversion, a DeviceRows fold as the
          whole base plus its int64 row numbers), y's check (`_target`), then the family's admission
          (providers/python/member_prep_boundary_door.mojo, the one admit) over that route.
  RUN     one member operation (FIT with `fit_output` = TRANSFORM for fit_transform, or TRANSFORM) on the public
          thread, the GIL released around it when the kind says so (MEMBER_GIL_DOOR: the door released it around
          its transport run), X kept resident in the thread's `resident()` scope with the scope word and one pin,
          as the door's transport did.
  PACK    the family's one pack (`prep_member_pack`: the fitted attributes the door wrote), the output array (the
          door's storage type, `xprep_storage` / `xprep_take`), and the fitted state HELD by the estimator.

THE FITTED STATE BETWEEN CALLS: the member state is kept in the estimator's native record table
(bindings/member_held_owner_unpack.mojo `MemberHeldOwner`, MEMBER-ABI-V2.md item 19, the scheme this family's
meta-estimator callers already use), adopted at fit and keyed by the estimator's generation word, the class's
member plan and the route context. A transform HIT is one generation read, one record read and three compares: no
admission, no import, no copy of the fitted state (the door read four fields, resolved the route and re-admitted
center_ / scale_ per call). A MISS (first transform after a write to the estimator, `set_params`, an unpickled
estimator, another route) admits the member on the FITTED mode's image and imports the fitted attributes once.
When no generation can be kept (Python 3.10 / 3.11, no plain `__dict__`) or the owner type is not loaded, the
state is the operation's own: one admission and one import per transform (the meta callers' rule; a cost the door
did not pay on those interpreters, listed in the lane's RESULT).

The member boundary of every family (bindings/member_boundary_door.mojo, member_held_door.mojo) is not imported:
it reaches every family's boundary door (over a thousand modules), and the prep host image builds none of them.
This file reaches the Prep family's boundary door, the held-owner type and the record table only.

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member splits its own rows across the cores.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_item
from bindings.classical_arrays_door import classical_address
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import MemberHeldOwner, MEMBER_HELD_SLOT, member_held_type_ready
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.py_model_records import model_generation, records_get, records_put, records_stampable, RECORDS_PREPARED
from bindings.scaler_lifecycle_native_door import scaler_entries, scaler_requested_mode
from bindings.scaler_route_unpack import scaler_route_held
from bindings.x_prep_native_inputs_door import _target
from bindings.x_prep_native_owner_door import xprep_values, xprep_storage, xprep_take, _scope_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, member_own,
    member_pin_settle, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_CAPABILITIES, MEMBER_GIL_DOOR, MEMBER_GIL_FREE, MEMBER_I64,
    MEMBER_SCOPE_NONE,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import PREP_KIND_ROBUST, PREP_ROUTE_RANGES
from providers.python.member_prep_boundary_door import (
    prep_member_admit, prep_robust_fill, prep_member_pack, prep_member_state,
)


struct PrepPublicX(Movable):
    """X of one public operation as member views: `record` is the door's x_prep record (it owns X's admitted
    words: keep it named past the RUN), `x` the whole X (a fold's base), `row_index` a fold's int64 row numbers
    (rows 0: X is whole), `rows` x `cols` the rows the operation reads."""
    var record: PythonObject
    var x: MemberMatrix
    var row_index: MemberMatrix
    var rows: Int
    var cols: Int

    def __init__(out self, var record: PythonObject, x: MemberMatrix, row_index: MemberMatrix, rows: Int, cols: Int):
        self.record = record^
        self.x = x
        self.row_index = row_index
        self.rows = rows
        self.cols = cols


def prep_public_x(source: PythonObject, entries: PythonObject, run: PythonObject) raises -> PrepPublicX:
    """UNPACK: X through the door's admission (`xprep_values`, unchanged: the same conversion, refusals and the
    DeviceRows device test). A fold kept on the device (record kind 1) is handed as its whole base and its int64
    row numbers (MEMBER_CAN_ROW_INDEX: the member gathers it on the device where the door's transport did)."""
    var record = xprep_values(source, entries, run)
    var rows = Int(py=record[3])
    var cols = Int(py=record[4])
    var base = record[1]
    var address = Int(py=classical_address(base))
    var index = MemberMatrix()
    var whole = rows
    if Int(py=record[0]) == 1:
        var indices = record[2]
        index = MemberMatrix(Int(py=classical_address(indices)), rows, 1, MEMBER_I64)
        _ = indices  # the record keeps the row numbers alive
        whole = Int(py=base.shape[0])
    _ = base  # the record keeps X's words alive
    return PrepPublicX(record^, MemberMatrix(address, whole, cols), index, rows, cols)


def _prep_public_call(plan: MemberPlan, mut call: MemberCall, operation: Int, x: PrepPublicX,
    run: PythonObject) raises:
    """RUN of one member operation over X. The thread's resident scope is read where the door's transport read it
    (an image with the range runner), and X's object is offered once as the scope cache's pin (THE PIN RULE,
    core/member_abi.mojo; the door's cache pinned the same object). The GIL is released around the call for a kind
    with MEMBER_GIL_DOOR / MEMBER_GIL_FREE (asked of the state's own kind), else held."""
    call.x = x.x
    call.row_index = x.row_index
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    var token = 0
    if (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(run)
        if scope >= 0:
            call.scope = scope
            token = member_pin_take(x.record[1], 1)
            call.pin = token
    try:
        var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, call)
        if (mask & (MEMBER_GIL_DOOR | MEMBER_GIL_FREE)) != 0:
            with GILReleased(Python()):
                _ = member_call(plan.member, operation, call)
        else:
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))


def _prep_admit_resolved(model: PythonObject, fields: PythonObject, kind: Int, mode: PythonObject,
    entries: PythonObject, run: PythonObject, mut owner: MemberOwner) raises:
    """The family's admission over the route the fit already resolved (no second route read)."""
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = kind
    if kind == PREP_KIND_ROBUST:
        prep_robust_fill(model, fields, mode, entries, scaler_route_held(model, entries), run, owner)
    else:
        raise Error("RuntimeError: mojolearn: Prep member kind " + String(kind) + " has no public adapter")
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True


def _prep_held_keep(model: PythonObject, plan_key: PythonObject, run: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int) raises -> Bool:
    """Give `state` to a `MemberHeldOwner` kept for `model` (bindings/member_held_door.mojo `_member_held_keep`,
    the same record and keys); the caller tested `member_held_type_ready` and `records_stampable`. True: the owner
    object frees the state from here (kept in the table or not)."""
    var generation = model_generation(model)
    var owner = MemberHeldOwner(plan.copy(), state, generation, plan_key, run, pins)
    var record = PythonObject(alloc=owner^)
    try:
        _ = records_put(RECORDS_PREPARED, model, MEMBER_HELD_SLOT, record)
    except:
        pass
    _ = record
    return True


def prep_public_fit(model: PythonObject, fields: PythonObject, kind: Int, source: PythonObject,
    target: PythonObject, run: PythonObject, project: Bool, plan_key: PythonObject) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the transformed training rows) of the public
    Prep estimator `model` of member kind `kind` on its route context `run`. `plan_key`: the class's member plan
    (`{"member": (35, kind)}`, held by the door's context), the held state's key."""
    var b = py_item(run, "prep_builtins")  # the builtins module the scaler context holds (_native_prep_device)
    # UNPACK, in the door's order: the route, X, y, then the parameters (their refusals after X's).
    var mode = scaler_requested_mode(fields, run)
    var entries = scaler_entries(model, mode, run)
    var x = prep_public_x(source, entries, run)
    _target(target, x.rows, run)
    var owner = MemberOwner()
    _prep_admit_resolved(model, fields, kind, mode, entries, run, owner)
    var output = PythonObject(None)
    var call = member_new(owner.plan)
    var kept = False
    try:
        var dst = PythonObject(None)
        if project:
            # fit_transform: the training rows' transform into the output (the member's fused program when the
            # door fused it, else its transform on the same X: X is admitted once, as the door's record path).
            dst = xprep_storage(x.rows * x.cols, run)
            call.dst = MemberMatrix(Int(py=dst[1]), x.rows, x.cols)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN
        _prep_public_call(owner.plan, call, MEMBER_OP_FIT, x, run)
        # PACK
        if project:
            output = xprep_take(dst[0], 0, x.rows, x.cols, py_item(run, "output_context"))
        _ = dst
        prep_member_pack(model, fields, run, b, owner.plan, call.state)
        # The fitted state stays with the estimator (read after the pack's writes); the prep member owns its
        # fitted words, so `member_own` copies nothing.
        if member_held_type_ready() and records_stampable(model):
            member_own(owner.plan, call.state)
            kept = _prep_held_keep(model, plan_key, run, owner.pins, owner.plan, call.state)
    finally:
        if not kept:
            member_free(owner.plan, call)
    _ = x^
    _ = owner.pins
    if project:
        return output
    return model


struct PrepHeld(Movable):
    """One transform's hold on the estimator's fitted member state (bindings/member_held_door.mojo `MemberHeld`):
    `keeper` the owner object (keep it named until the RUN returned), `loose` a state this operation frees."""
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool

    def __init__(out self):
        self.plan = MemberPlan()
        self.state = 0
        self.keeper = PythonObject(None)
        self.loose = False


def _prep_held(model: PythonObject, fields: PythonObject, kind: Int, plan_key: PythonObject, run: PythonObject,
    b: PythonObject) raises -> PrepHeld:
    """UNPACK: the estimator's held fitted state (a hit), else one admitted on the fitted mode's image (a serving
    admission) and imported from its fitted attributes, kept when a generation can be kept. Raises the family's
    own words (an unfitted estimator, a malformed fitted attribute)."""
    var held = PrepHeld()
    var generation = model_generation(model)
    if generation != 0:
        var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
        if record is not None:
            var native = record.downcast_value_ptr[MemberHeldOwner]()
            if native[].generation == generation and native[].plan_key is plan_key and native[].context is run:
                held.plan = native[].plan.copy()
                held.state = native[].state
                held.keeper = record
                return held^
    var owner = MemberOwner()
    owner.serving = True
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = kind
    _ = prep_member_admit(model, fields, kind, run, b, owner)
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    var state = prep_member_state(model, fields, run, b, owner.plan)
    held.plan = owner.plan.copy()
    held.state = state
    held.loose = True
    try:
        if member_held_type_ready() and records_stampable(model):
            var keep = MemberHeldOwner(owner.plan.copy(), state, model_generation(model), plan_key, run, owner.pins)
            var record = PythonObject(alloc=keep^)
            # From here the owner object frees the state, kept in the table or not.
            held.loose = False
            held.keeper = record
            _ = records_put(RECORDS_PREPARED, model, MEMBER_HELD_SLOT, record)
    except:
        pass
    _ = owner.pins
    return held^


def _prep_held_release(mut held: PrepHeld):
    """Every exit of a transform, after its RUN returned: frees a state no owner keeps. Never raises."""
    if held.loose and held.state != 0:
        var call = MemberCall(held.plan.route, held.state)
        member_free(held.plan, call)
    held.state = 0
    held.loose = False
    held.keeper = PythonObject(None)


def prep_public_transform(model: PythonObject, fields: PythonObject, kind: Int, source: PythonObject,
    run: PythonObject, plan_key: PythonObject) raises -> PythonObject:
    """transform of the fitted public Prep estimator `model` (kinds whose output has X's width) on its route
    context `run`. The caller has made the door's fitted-state refusals (not fitted, no n_features_in_)."""
    var b = py_item(run, "prep_builtins")  # the builtins module the scaler context holds (_native_prep_device)
    # UNPACK: the fitted mode's image, as the door's transform read it, for X's admission.
    var entries = scaler_entries(model, py_item(fields, "numeric_mode_"), run)
    var x = prep_public_x(source, entries, run)
    var held = _prep_held(model, fields, kind, plan_key, run, b)
    var output = PythonObject(None)
    try:
        var dst = xprep_storage(x.rows * x.cols, run)
        var call = member_call_of(held.plan, held.state)
        call.dst = MemberMatrix(Int(py=dst[1]), x.rows, x.cols)
        # RUN (the member refuses another feature count in the door's words before it writes dst)
        _prep_public_call(held.plan, call, MEMBER_OP_TRANSFORM, x, run)
        # PACK
        output = xprep_take(dst[0], 0, x.rows, x.cols, py_item(run, "output_context"))
        _ = dst
    finally:
        _prep_held_release(held)
    _ = x^
    return output
