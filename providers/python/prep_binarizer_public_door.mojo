# SPDX-License-Identifier: Apache-2.0
"""Binarizer's PUBLIC adapter (lane pyout-w4d-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit, fit_transform and
transform as UNPACK -> `member_call` -> PACK over the Prep member kind 2 (core/prep_member.mojo), the one
implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe: the lane typed-core-L1 RESULT
"Lifetime scheme v2"). The estimator's door (bindings/prep_stateless_native_door.mojo `_stateless_kinds`) keeps the
public lifecycle around these (lifecycle_begin / end / complete / result) and decides and computes nothing of its own.

  UNPACK  the image selection of the door (`stateless_entries` on the process's default mode at fit, on
          `numeric_mode_` at transform), X through the door's admission (`_binarizer_x` = `xprep_values`), the door's
          fitted refusals at transform, in its words; the family's admission (`prep_stateless_admit`: the route words; no
          threshold, which the door's fit never read) on the estimator's FIRST fit only: a refit reuses the held plan (`member_held_route_plan`).
  RUN     one member operation, the GIL released (kind 2 is MEMBER_GIL_DOOR: the door released it around its
          transport): FIT (with `fit_output` = TRANSFORM for fit_transform) into a NEW state, or TRANSFORM on the held
          state with the CURRENT threshold word (`call.params`: the door read `threshold` per transform).
          The output's arena is the door's (`xprep_storage` of its layout, `prep_dst_arena`), handed as `dst` under
          MEMBER_DST_ARENA (lane pyout-w4e-L6): the member runs in it and copies nothing.
  PACK    `n_features_in_` and `numeric_mode_` in the door's `_fit` order; the output (`xprep_take` at the layout's
          output word: a view of a large mapped arena, else one copy, by the door's own thresholds).

THE BLOCK LIST of Binarizer: no fitted array; `n_features_in_` -> SCALARS[0] (a word, compared: the door's transform
read it per call). THE NO-ARRAY FORM of the hold (`member_held_scalars_keep` / `member_held_scalars`, wave 6: the
marker view MEMBER_HELD_NO_ARRAY on both sides, the same compare as before). A MISS (no owner: unpickle, clone, copy; a changed
`n_features_in_`) imports the width once (`prep_stateless_state`) and holds it. Without the owner type loaded
(`member_held_type_ready` False) each transform imports once and frees (the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_item, py_call, py_type, py_setitem, py_contains, py_fields
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import member_held_scalars_keep, member_held_scalars, member_held_route_plan
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.prep_stateless_route_unpack import stateless_entries
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, _scope_word
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, member_pin_settle,
    member_y_pin_settle, member_weights_pin_settle,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_SCOPE_NONE, MEMBER_DST_ARENA,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import PREP_KIND_BINARIZER, PrepDstArena, prep_dst_arena, PREP_CSR_PINS
from core.prep_x_record import PREP_ROUTE_RANGES
from providers.python.member_prep_route_unpack import prep_stateless_admit_on, prep_stateless_state
from bindings.x_prep_native_owner_door import xprep_values
from bindings.classical_arrays_door import classical_address
from core.member_abi import MEMBER_I64, MEMBER_X_CSR


struct _BinarizerX(Movable):
    """X of one public operation as member views (the fields of providers/python/prep_public_member_door.mojo
    `PrepPublicX`): `record` is the door's x_prep record (it owns X's admitted words: keep it named past the RUN)."""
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


def _binarizer_x(source: PythonObject, entries: PythonObject, run: PythonObject) raises -> _BinarizerX:
    """UNPACK X through the door's admission (`xprep_values`, unchanged), as `prep_public_x` does: a fold kept on
    the device (record kind 1) is handed as its whole base and its int64 row numbers. `prep_public_x` itself is not
    imported: its module imports the member boundary, which imports the stateless door, which imports this adapter
    (a module cycle; AGENTS.md part 6). INTEGRATION: use `prep_public_x` once it lives in a leaf (ask to lane 8)."""
    return prep_record_x(xprep_values(source, entries, run))


def prep_record_x(var record: PythonObject) raises -> _BinarizerX:
    """X of an x_prep record the door already admitted (`xprep_values`) as member views (lane pyout-w4g-L6: the
    encode door admits X before its fit and transform)."""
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
    var out = _BinarizerX(record^, MemberMatrix(address, whole, cols), index, rows, cols)
    _ = base  # named after the result takes the address; the record (in the result) keeps X's words alive
    return out^


def _call(plan: MemberPlan, mut call: MemberCall, operation: Int, x: _BinarizerX, run: PythonObject) raises:
    prep_stateless_member_call(plan, call, operation, x.x, x.row_index, x.record[1], run)


def prep_stateless_member_call(plan: MemberPlan, mut call: MemberCall, operation: Int, x: MemberMatrix,
    row_index: MemberMatrix, pin_object: PythonObject, run: PythonObject) raises:
    """RUN of one stateless Prep member operation (Binarizer, Normalizer) over X with the GIL released. The thread's
    resident scope is read where the door's transport read it (an image with the range runner) and X's object
    (`pin_object`) is offered once as the cache's pin (THE PIN RULE, core/member_abi.mojo), as MaxAbsScaler's program
    route."""
    prep_member_call_pinned(plan, call, operation, x, row_index, pin_object, PythonObject(None), PythonObject(None),
                            run)


def prep_member_call_pinned(plan: MemberPlan, mut call: MemberCall, operation: Int, x: MemberMatrix,
    row_index: MemberMatrix, pin_object: PythonObject, y_object: PythonObject, weights_object: PythonObject,
    run: PythonObject) raises:
    """`prep_stateless_member_call` with THE PER-INPUT PINS of a fit's second buffers (orchestrator item 2a, audit
    lane L6f): inside the thread's resident scope, on a range-runner image, one reference each on `y_object` (the
    object that owns the words of `call.y`) and `weights_object` (those of `call.weights`) is offered as
    `call.y_pin` / `call.weights_pin` (None: none), as the door's run kept every record it owned resident pinning its
    object (core/prep_member.mojo `_second_pinned`); every reference no cache took is returned after the call,
    returned or raised. A caller offers an object only for words it never rewrites in place."""
    call.x = x
    call.row_index = row_index
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    call.y_pin = 0
    call.weights_pin = 0
    var token = 0
    var y_token = 0
    var w_token = 0
    if (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(run)
        if scope >= 0:
            call.scope = scope
            token = member_pin_take(pin_object, 1)
            call.pin = token
            if y_object is not None:
                y_token = member_pin_take(y_object, 1)
                call.y_pin = y_token
            if weights_object is not None:
                w_token = member_pin_take(weights_object, 1)
                call.weights_pin = w_token
    try:
        with GILReleased(Python()):
            _ = member_call(plan.member, operation, call)
    finally:
        if token != 0:
            member_pin_return(token, 1 - member_pin_settle(call))
        if y_token != 0:
            member_pin_return(y_token, 1 - member_y_pin_settle(call))
        if w_token != 0:
            member_pin_return(w_token, 1 - member_weights_pin_settle(call))


def prep_csr_member_call(plan: MemberPlan, mut call: MemberCall, operation: Int, n: Int, d: Int, nnz: Int,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, run: PythonObject) raises:
    """RUN of one count-data Prep member operation over the count-data door's admitted CSR X (lane pyout-w6-L6d)
    with the GIL released: the request block (core/prep_member.mojo `_ScX`: [indptr, indices, data, nnz], owners
    1..3, read in place) and, on a range-runner image inside the thread's resident scope, one reference on each of
    the three buffers' objects (PREP_CSR_PINS: words 4..6; the member writes words 7..9 when its cache kept one), as
    the door's run kept each buffer resident pinning its object; every reference no cache took is returned after
    the call, returned or raised. The scope is read once. (It replaced `prep_stateless_member_call` for a CSR X,
    which pinned `data` as X's `call.pin`: a word no CSR kind reads.)"""
    prep_csr_member_call_pinned(plan, call, operation, n, d, nnz, indptr, indices, data, PythonObject(None), run)


def prep_csr_member_call_pinned(plan: MemberPlan, mut call: MemberCall, operation: Int, n: Int, d: Int, nnz: Int,
    indptr: PythonObject, indices: PythonObject, data: PythonObject, y_object: PythonObject,
    run: PythonObject) raises:
    """`prep_csr_member_call` with `call.y`'s object offered as `call.y_pin` (None: none) inside the scope, as
    `prep_member_call_pinned` offers it for a dense X (THE PER-INPUT PINS; audit lane L6f, orchestrator item 2a)."""
    var block: List[Int] = [Int(py=classical_address(indptr)), Int(py=classical_address(indices)),
                            Int(py=classical_address(data)), nnz, 0, 0, 0, 0, 0, 0]
    call.flags |= MEMBER_X_CSR
    call.x = MemberMatrix(Int(block.unsafe_ptr()), n, d)
    call.row_index = MemberMatrix()
    call.scope = MEMBER_SCOPE_NONE
    call.pin = 0
    call.y_pin = 0
    var y_token = 0
    if (plan.route.flags & PREP_ROUTE_RANGES) != 0:
        var scope = _scope_word(run)
        if scope >= 0:
            call.scope = scope
            block[4] = member_pin_take(indptr, 1)
            block[5] = member_pin_take(indices, 1)
            block[6] = member_pin_take(data, 1)
            call.flags |= PREP_CSR_PINS
            if y_object is not None:
                y_token = member_pin_take(y_object, 1)
                call.y_pin = y_token
    try:
        with GILReleased(Python()):
            _ = member_call(plan.member, operation, call)
    finally:
        for i in range(3):  # small-loop(pins: the CSR buffers' three tokens)
            if block[4 + i] != 0:
                member_pin_return(block[4 + i], 0 if block[7 + i] != 0 else 1)
        if y_token != 0:
            member_pin_return(y_token, 1 - member_y_pin_settle(call))
    _ = len(block)  # the request block lives past the RUN


def _threshold(fields: PythonObject) raises -> Float64:
    """The door's `float(threshold)` (its transform read it per call)."""
    return Float64(py=py_call(builtin_types()[].t_float, fields["threshold"]))


def _plan(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection and
    context (a refit resolves nothing), else admitted and resolved ONCE here."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_BINARIZER
    prep_stateless_admit_on(model, fields, PREP_KIND_BINARIZER, entries, run, owner)
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _dst(mut call: MemberCall, layout: PrepDstArena, x: _BinarizerX, run: PythonObject) raises -> PythonObject:
    return prep_stateless_dst(call, layout, x.rows, x.cols, run)


def prep_stateless_dst(mut call: MemberCall, layout: PrepDstArena, rows: Int, cols: Int,
    run: PythonObject) raises -> PythonObject:
    """The door's storage for a stateless transform's output (`xprep_storage` of its layout, `prep_dst_arena`):
    its arena handed to the member as `dst` under MEMBER_DST_ARENA (the member runs there and copies nothing), or,
    for an output in the image's output region, the door's n x d output store. The PACK takes the output with
    `xprep_take(storage[0], layout.out, rows, cols, ...)` as the door did."""
    if layout.words == 0:
        # The door's separate output store (a large output with the output region), or past the Int32 bound,
        # where the member refuses in the door's words before it touches dst (one word then: nothing is written).
        var store = xprep_storage(1 if layout.out < 0 else rows * cols, run)
        call.dst = MemberMatrix(Int(py=store[1]), rows, cols)
        return store
    var arena = xprep_storage(layout.words, run)
    call.dst = MemberMatrix(Int(py=arena[1]), 1, layout.words)
    call.flags |= MEMBER_DST_ARENA
    return arena


def _layout(plan: MemberPlan, x: _BinarizerX) -> PrepDstArena:
    return prep_dst_arena(PREP_KIND_BINARIZER, x.rows, x.cols, False, plan.route.flags)


def _keep(model: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    d: Int) raises -> PythonObject:
    """Hand `state` to the estimator's held owner (one record write); the owner frees it from here."""
    var words: List[Float64] = [Float64(d)]
    return member_held_scalars_keep(model, entries, run, entries, plan, state, words^)


def binarizer_public_fit(model: PythonObject, source: PythonObject, run: PythonObject,
    project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the binarized training rows) of the public
    Binarizer `model` on its route context `run`."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the selection on the default mode, X.
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var plan = _plan(model, fields, entries, run, False)
    var transform = project
    var refusal = String()
    if project:
        # fit_transform binarizes with the current threshold (the door's transform read it); a plain fit reads none.
        # The door's fit_transform was its fit, then its transform: a threshold float() refuses leaves the estimator
        # fitted (n_features_in_, numeric_mode_) and raises after, as here.
        try:
            plan.params[1] = _threshold(fields)
        except error:
            refusal = String(error)
            transform = False
    var layout = _layout(plan, x)
    var call = member_new(plan)
    var dst = PythonObject(None)
    try:
        if transform:
            dst = _dst(call, layout, x, run)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN
        _call(plan, call, MEMBER_OP_FIT, x, run)
    except error:
        member_free(plan, call)
        raise error^
    # PACK, in the door's `_fit` order.
    var output = PythonObject(None)
    if transform:
        # The door's `xprep_take(arena, out, n, d)`: a view of a large mapped arena, else one copy. A raise here
        # frees the new state (wave 7 round 3, R3-PREP; THE SAFETY RULES 4).
        try:
            output = xprep_take(dst[0], layout.out, x.rows, x.cols, py_item(run, "output_context"))
        except error:
            member_free(plan, call)
            raise error^
    _ = dst
    if member_held_type_ready():
        _ = _keep(model, entries, run, plan, call.state, x.cols)
    else:
        member_free(plan, call)
    py_setitem(fields, "n_features_in_", x.cols)
    py_setitem(fields, "numeric_mode_", mode)
    _ = x^
    _ = entries
    if project and not transform:
        raise Error(refusal)
    if project:
        return output
    return model


def binarizer_public_transform(model: PythonObject, source: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public Binarizer `model` on its route context `run`, with the door's refusals in its words."""
    var fields = py_fields(model)
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + String(py_type(model).__name__) + " instance is not fitted yet")
    # UNPACK: the fitted mode's image (the door's order: X is admitted on it), X, the door's width check.
    var mode = fields["numeric_mode_"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var words: List[Float64] = [Float64(x.cols)]
    var held = member_held_scalars(model, entries, run, words)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the width imported ONCE, then held.
        plan = _plan(model, fields, entries, run, True)
        state = prep_stateless_state(fields, plan)
        if member_held_type_ready():
            keeper = _keep(model, entries, run, plan, state, x.cols)
        else:
            loose = True
    var output = PythonObject(None)
    try:
        # Inside the try (wave 7 round 3, R3-PREP; THE SAFETY RULES 4): a `float(threshold)` refusal frees a loose
        # state.
        plan.params[1] = _threshold(fields)
        var layout = _layout(plan, x)
        var call = member_call_of(plan, state)
        var dst = _dst(call, layout, x, run)
        # RUN
        _call(plan, call, MEMBER_OP_TRANSFORM, x, run)
        # PACK: the door's `xprep_take(arena, out, n, d)` (a view of a large mapped arena, else one copy)
        output = xprep_take(dst[0], layout.out, x.rows, x.cols, py_item(run, "output_context"))
        _ = dst
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output
