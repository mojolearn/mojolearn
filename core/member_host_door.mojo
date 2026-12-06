# SPDX-License-Identifier: Apache-2.0
"""THE HOST DOOR OF A MEMBER CALL, ONCE, FOR EVERY ADAPTER WITH NO PYTHON (lane MOJOAPI, 2026-12-05): the three
steps a caller with no Python makes around a member FIT or a member operation, in the order the C library root
first wrote them (capi/mojolearn_core_capi.mojo `mojolearn_member_fit` / `mojolearn_member_call`), so that the
C API (capi/) and the Mojo API (mojo_api/) run the SAME admission and the SAME lifetime rule instead of a copy
each:

  member_host_mask(plan, state)            the state's kind-exact capability mask (MEMBER_OP_CAPABILITIES with
                                           the state: fixed at NEW)
  member_host_fit(plan, call)              admission (core/member_host_surface.mojo `member_host_admit`, the
                                           Python doors' words, the estimator named by the mask), then FIT, then
                                           THE LIFETIME RULE: a kind with MEMBER_BORROWS_FIT is sent
                                           MEMBER_EXPORT_OWN once, so the caller's arrays may go at once
                                           (core/member_abi.mojo THE LIFETIME RULE)
  member_host_apply(plan, operation, call) admission for `operation` (x and y; no weights), then the operation
  member_host_new_named(index, keys, values)
                                           a state of schema estimator `index` from NAMED values (lane ADAPTER-GEN:
                                           the C library's `mojolearn_estimator_new_named` and the Mojo API share it):
                                           the construct-stage checks, the NEW words (core/member_schema.mojo
                                           `schema_words_staged`), the host route of the device the values name, NEW
  member_host_fit_named(plan, call, index, keys, values)
                                           `member_host_fit` of such a state with its fit-stage checks
  member_host_cast(view, ints, held)       THE INPUT CAST (lane AUDIT-GEN, moved here from the C root's
                                           `_cast_view`): a float64 / int32 / int64 X, or one whose dtype word
                                           carries MEMBER_LAYOUT_COLUMN_MAJOR (R, Julia, Fortran order), becomes
                                           dense row-major float32 ONCE, by the Python door's cast
                                           (core/admitted_input.mojo `admitted_cast_f32`, row tasks over the host's
                                           cores); fit and apply run it at the point the Python door admits X (after
                                           the FIT stage of a named state), so a refusal keeps Python's order

`plan` is the route core/member_route_resolve.mojo `member_route_host` resolved; `call` the caller's
`MemberCall` with its views filled (`call.state` the member's state). A refusal raises the member's or the
admission's words unchanged. The Python adapter keeps its own doors (bindings/), unchanged.

Serial by nature: one member operation per call; the member's RUN and the admission's scans
(core/host_finite_scan.mojo) are split over the host's cores inside.
"""
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
)
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.member_host_surface import member_host_admit, member_host_admit_weights, member_host_estimator
from core.member_schema import schema_check_on, schema_words_staged
from core.member_schema_types import (
    SchemaValue, SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_FIT_DATA,
)
from core.member_schema_table import schema_estimator
from core.member_route_resolve import member_route_host
from checks.numerics import GLOBAL_NUMERIC_MODE


#: Or-ed into a view's dtype word by an adapter (the C API's MOJOLEARN_LAYOUT_COLUMN_MAJOR mirrors it;
#: tools/ops/check_capi_header.py): element (i, j) at i + j * rows. `member_host_cast` takes it off.
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256


struct MemberNamed(Movable):
    """A member state made from named values: its host plan and state handle."""
    var plan: MemberPlan
    var state: Int

    def __init__(out self, var plan: MemberPlan, state: Int):
        self.plan = plan^
        self.state = state


def member_host_mask(plan: MemberPlan, state: Int) raises -> Int:
    """The capability mask of `state`'s kind (one metadata call)."""
    var probe = MemberCall(plan.route, state)
    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)


def member_host_cast(view: MemberMatrix, ints: Bool, mut held: List[Float32]) raises -> MemberMatrix:
    """A caller's view as the members take it (dense row-major float32). A float32 row-major view (and a
    column-major one of one row or one column: the same layout) is returned as it is: no copy, as before. A float64
    view (and, with `ints`, an int32 / int64 one), or a column-major one, is cast ONCE into `held` (sized here,
    uninitialised: the cast writes every element, so no second pass) by `admitted_cast_f32` (the Python door's
    classical float32 words and its float64 overflow refusal; row tasks across the host's cores). Without `ints`
    an int32 view is kept as it is (a classifier's class codes). A view of another dtype passes through for the
    member to take or refuse in its own words; a column-major one of several columns is refused here. The caller
    names `held` again after the member call that reads the returned view. Once per public call."""
    var dtype = view.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (view.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and view.rows > 1 and view.cols > 1
    var item = 0
    var kind = CAST_KIND_FLOAT
    if dtype == MEMBER_F32:
        item = 4
    elif dtype == MEMBER_F64:
        item = 8
    elif ints and dtype == MEMBER_I32:
        item = 4
        kind = CAST_KIND_SIGNED
    elif ints and dtype == MEMBER_I64:
        item = 8
        kind = CAST_KIND_SIGNED
    var same = view  # every other field (stride, offset, home, steps) kept
    if item == 0:
        if column_major:
            raise Error("ValueError: mojolearn core: a column-major matrix of dtype " + String(dtype)
                + " is not cast by the core (float32, float64, int32 and int64 are)")
        same.dtype = dtype  # passed through: the member takes it or refuses it in its own words
        return same
    if (dtype == MEMBER_F32 and not column_major) or not view.given() or view.cols <= 0:
        # read as it is (no copy), or nothing to read: a view not given, or of no columns, whose refusal is the
        # admission's in the float32 words the Python door's cast would give it
        same.dtype = MEMBER_F32
        return same
    var rows = view.rows
    var cols = view.cols
    held = List[Float32](unsafe_uninit_length=rows * cols)
    var first = view.data + view.offset * view.stride * item
    var s0 = item if column_major else view.stride * item
    var s1 = rows * item if column_major else item
    _ = admitted_cast_f32(first, s0, s1, rows, cols, item, kind,
                          MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))
    return MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)


def member_host_fit(plan: MemberPlan, mut call: MemberCall) raises:
    """Cast (`member_host_cast`), admit, FIT, then make the fitted state own what it would otherwise read from the
    caller's arrays."""
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    call.x = member_host_cast(call.x, True, x_held)
    call.y = member_host_cast(call.y, False, y_held)
    var mask = member_host_mask(plan, call.state)
    member_host_admit(plan.family, mask, MEMBER_OP_FIT, call.x, call.y, call.weights, call.classes,
                      member_host_estimator(plan.family, mask))
    _ = member_call(plan.member, MEMBER_OP_FIT, call)
    if (mask & MEMBER_BORROWS_FIT) != 0:
        var held = MemberCall(plan.route, call.state)
        held.flags = MEMBER_EXPORT_OWN
        _ = member_call(plan.member, MEMBER_OP_EXPORT, held)
    _ = len(x_held)  # the cast X and y are read through call's views: keep them alive past the FIT and the own
    _ = len(y_held)


def member_host_apply(plan: MemberPlan, operation: Int, mut call: MemberCall) raises:
    """Cast (`member_host_cast`), admit `operation`'s x (and y), then run it."""
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    call.x = member_host_cast(call.x, True, x_held)
    call.y = member_host_cast(call.y, False, y_held)
    var mask = member_host_mask(plan, call.state)
    member_host_admit(plan.family, mask, operation, call.x, call.y, MemberMatrix(), 0,
                      member_host_estimator(plan.family, mask))
    _ = member_call(plan.member, operation, call)
    _ = len(x_held)  # read through call's views: keep them alive past the operation
    _ = len(y_held)


def member_host_fit_named(plan: MemberPlan, mut call: MemberCall, index: Int, keys: List[String],
                          values: List[SchemaValue]) raises:
    """`member_host_fit` of a state made BY NAME (lane CAPI, the staged schema): the named parameters' fit
    stages run where the Python surface raises them (core/member_schema_types.mojo SCHEMA_STAGE_*): FIT before
    any data, FIT_XY after X and y, FIT_DATA after the weights, then FIT and THE LIFETIME RULE. The table is
    built once for the fit; nothing here runs on a predict."""
    var e = schema_estimator(index)
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT, True)
    # X is cast where the Python door admits it: after the FIT stage (a bad fit-stage value is refused before an
    # overflowing float64 X, as in Python)
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    call.x = member_host_cast(call.x, True, x_held)
    call.y = member_host_cast(call.y, False, y_held)
    var mask = member_host_mask(plan, call.state)
    member_host_admit(plan.family, mask, MEMBER_OP_FIT, call.x, call.y, MemberMatrix(), call.classes,
                      member_host_estimator(plan.family, mask))
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT_XY, True)
    member_host_admit_weights(plan.family, call.weights)
    schema_check_on(e, keys, values, SCHEMA_STAGE_FIT_DATA, True)
    _ = member_call(plan.member, MEMBER_OP_FIT, call)
    if (mask & MEMBER_BORROWS_FIT) != 0:
        var held = MemberCall(plan.route, call.state)
        held.flags = MEMBER_EXPORT_OWN
        _ = member_call(plan.member, MEMBER_OP_EXPORT, held)
    _ = len(x_held)  # the cast X and y are read through call's views: keep them alive past the FIT and the own
    _ = len(y_held)


def member_host_new_named(index: Int, keys: List[String], values: List[SchemaValue]) raises -> MemberNamed:
    """A state of schema estimator `index` from named values (moved here from the C library root, lane
    ADAPTER-GEN, so the C and Mojo adapters run one copy). Refuses only what the Python constructor refuses: an
    unknown or repeated name and the construct-stage checks; the packed words never refuse (a value a later stage
    refuses packs its default; core/member_schema.mojo `schema_words_staged`). The plan is the host route of the device
    the values name, in this binary's numeric mode. Once per construction."""
    var e = schema_estimator(index)
    schema_check_on(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True)
    var packed = schema_words_staged(index, keys, values)
    var plan = member_route_host(e.family, packed.device, Int(GLOBAL_NUMERIC_MODE), 0)
    var call = MemberCall(plan.route)
    call.params = Int(packed.words.unsafe_ptr())
    call.param_count = len(packed.words)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(packed.words)  # the words are read by NEW through the address above: keep them alive past it
    return MemberNamed(plan^, call.state)
