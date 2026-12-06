# SPDX-License-Identifier: Apache-2.0
"""THE VIEW HOLD: a public estimator's fitted member state, held from fit to
predict on every supported Python version (lane typed-core-L1, wave 3).
The owner type is bindings/member_held_owner_unpack.mojo `MemberHeldOwner`
(the same record slot as bindings/member_held_door.mojo's generation hold);
this file imports no member boundary, so a family boundary door may import it
(bindings/member_held_door.mojo imports bindings/member_boundary_door.mojo,
which imports every family's boundary door).

Two key forms: the ADDRESS form (`member_held_view_keep` / `member_held_view`,
the data address of each fitted block) and THE OBJECT FORM (lane HK, wave 5:
`member_held_object_keep` / `member_held_view_identify` /
`member_held_object_view`, address AND object identity of each fitted array;
see "THE OBJECT KEY" below). The address form is retired family by family and
deleted when no caller is left.

SERIAL BY NATURE: one record read or write per public operation.
"""
from std.python import Python, PythonObject
from bindings.member_held_owner_unpack import MemberHeldOwner, MEMBER_HELD_SLOT, member_held_type_ready
from bindings.py_model_records import records_get, records_put, records_drop, RECORDS_PREPARED
from core.device_route import DeviceRoute
from core.member_abi import MemberPlan


struct MemberHeldView(Movable):
    """One operation's hold on a fitted member state (THE VIEW HOLD).
    `published` False: nothing held. `keeper` is the owner object: keep it
    named until the RUN has joined. The owner frees the state, never the
    caller."""
    var published: Bool
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject

    def __init__(out self):
        self.published = False
        self.plan = MemberPlan()
        self.state = 0
        self.keeper = PythonObject(None)


# ------------------------------------------------------------ THE VIEW HOLD
# (lane typed-core-L1, wave 3, 2026-12-04; the one fit-to-predict hold of a
# public estimator whose door is adapter only; docs: the RESULT recipe
# ~/mojolearn-evidence/briefs-20261204/pyout-L1-RESULT.md "Lifetime scheme").
#
# AT FIT: the adapter fits a NEW member state (MEMBER_OP_NEW + MEMBER_OP_FIT,
# never a refit in place), reads the address of every fitted block it
# publishes (MEMBER_OP_EXPORT: a view, no copy), makes the owner with
# `member_held_view_keep` and builds each public fitted array as a view of
# its block pinned by that owner (bindings/member_view_array_pack.mojo). No
# copy at fit: the public arrays ARE the state's blocks, so an in-place write
# to one reaches the next predict, as the old doors' per-call address reads
# did.
#
# AT PREDICT: the adapter reads the data address of each fitted field (the
# old doors read the same fields by address on every call) and the scalar
# fitted attributes, and asks `member_held_view`: a HIT is one record read and
# one compare per block and per word (no generation word, so no dictionary
# watcher and no Python-version branch: the same on 3.10 through the newest).
# A write of any other attribute (a predict that records something, a user's
# own attribute) is no block and never misses. A MISS (no owner: unpickle,
# load, clone; or a field that is no longer the held block: the user assigned
# `model.coef_ = other`) imports the fields ONCE (the family's
# `*_member_state`) and keeps that state with `member_held_view_keep`, keyed
# by the fields' own addresses; nothing the user holds is re-pointed.
#
# THE CYCLE RULE (lane typed-core-L8 wave 4, the ask of lane L3): a public view
# pins its owner (`_pin`), and `MemberHeldOwner` has no GC traversal, so an
# owner must never pin (in `pins`) a Python object that holds one of its own
# views: such a cycle is never collected. A family whose fitted attributes are
# kept in an identity-keyed sequence the owner pins holds COPIES there (as DART
# does), never views.
#
# THE SHARED SLOT: the generation hold (bindings/member_held_door.mojo) and this
# hold keep their owner under the same MEMBER_HELD_SLOT. A view owner has
# generation 0 and the generation hold reads a record only for a nonzero
# generation, so it never takes a view owner for its own (it misses and
# replaces it); a generation owner has no views, so this hold misses on it.
#
# THE SAFETY RULES (wave 7 round 3, lane R3-SHR; what every family's door
# and member must do for this hold to be memory- and thread-safe; the store
# lock covers mint, free and lookup only, so nothing below is enforced by the
# store: ~/mojolearn-evidence/briefs-20261204/w7-round3-SHR-RESULT.md
# "Family-side obligations"):
#   1. A run keeps the view (`held`, or its `keeper`) NAMED AFTER the
#      `with GILReleased` block that runs on `held.state` (`_ = held.keeper`
#      after the block, and in its `except` arm when the try wraps the
#      block). The keeper is what stops a refit, set_params or death on
#      another thread from freeing the state under the run; and a
#      PythonObject whose last use is inside the block is released there,
#      without the GIL.
#   2. A refit, fit or import makes a NEW state (MEMBER_OP_NEW); FIT /
#      IMPORT is never sent to a held state, and an in-place operation on a
#      held state (partial_fit) never reallocates a block a public view
#      points at.
#   3. Every member operation on a held state is reentrant: two threads run
#      the same state at once (two predicts on one model). A per-state cache
#      or scratch written by a query is built once under the slot's own lock
#      word, never written per call.
#   4. Between MEMBER_OP_NEW and the keep, every raising path frees the
#      state; a raise from the keep frees nothing more except its type
#      refusal (`member_held_type_ready()` False).
#   5. A miss that keeps the user's own arrays as they are pins each keyed
#      object (`pins`); the case-(a) re-pointed views are keyed, never pinned.
#   6. A META caller's PACK writes copies, never views, of a state it hands
#      to `member_held_adopt` (that owner is replaced at any generation
#      change).
#
# The hold owns FITTED state only: nothing here calls `member_own`. A kind
# whose state reads its fit buffers after FIT (`MEMBER_BORROWS_FIT`) puts
# those Python owners into `pins`, which the owner keeps; no copy is made.


# THE NO-ARRAY FORM (lane typed-core-L8 wave 4e, the ask of lanes L4 and L6):
# an estimator with no fitted array (Binarizer, Normalizer,
# AdditiveChi2Sampler: only scalar words) is held by its words alone. Its
# owner carries the one view word MEMBER_HELD_NO_ARRAY, never an address (1
# is below every mapped page and not aligned), so: this hold hits on it by
# the words (one compare of the marker, then one per word); the generation
# hold never takes it (generation 0); and `member_held_route_plan` finds it
# (a non-empty view list). An EMPTY view list stays the generation owner's
# mark and always misses here. Callers use `member_held_scalars_keep` /
# `member_held_scalars` (or pass `[MEMBER_HELD_NO_ARRAY]` themselves, the
# same record): no fallback to the generation hold.
comptime MEMBER_HELD_NO_ARRAY = 1


def member_held_view_keep(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    member: MemberPlan, state: Int, var views: List[Int], var words: List[Float64]) raises -> PythonObject:
    """Give the fitted `state` to a new owner object kept in `model`'s
    record (replacing, and so releasing, the previous one) and return that
    owner: the `_pin` of every public view of the state's blocks. From the
    call on, the owner frees the state (its `__del__`), kept or not; the
    caller never frees it after this returns or raises past the allocation."""
    if not member_held_type_ready():
        raise Error("ImportError: mojolearn: the held member state type is not loaded "
            + "(the runtime classical host image registers it)")
    var record = PythonObject(alloc=MemberHeldOwner(member.copy(), state, plan_key, context, pins, views^, words^))
    _ = records_put(RECORDS_PREPARED, model, MEMBER_HELD_SLOT, record)
    return record


# (132518e712's `member_held_views_set`, the two-step keep, was deleted unused: THE OBJECT FORM below,
# `member_held_view_identify`, is the one form of that step; recoverable at 132518e712.)
def _held_word_same(held: Float64, current: Float64) -> Bool:
    # The same word, a NaN equal to a NaN (a NaN fitted scalar never misses
    # on every call).
    return held == current or (held != held and current != current)


def member_held_view(model: PythonObject, plan_key: PythonObject, context: PythonObject, views: List[Int],
    words: List[Float64]) raises -> MemberHeldView:
    """The held state of `model` when every fitted block address in `views`
    and every fitted scalar in `words` is still the one its owner holds, and
    the owner was made for this `plan_key` (the estimator's route owner) and
    `context`. `published` False: the caller imports once and keeps the
    state (`member_held_view_keep`). Never frees anything."""
    var held = MemberHeldView()
    var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
    if record is None:
        return held^
    var native = record.downcast_value_ptr[MemberHeldOwner]()
    if native[].plan_key is not plan_key or native[].context is not context:
        return held^
    if len(native[].views) != len(views) or len(native[].words) != len(words) or len(views) == 0:
        return held^
    for i in range(len(views)):  # small-loop(the family's fixed fitted blocks)
        if native[].views[i] != views[i]:
            return held^
    for i in range(len(words)):  # small-loop(the family's fixed fitted scalars)
        if not _held_word_same(native[].words[i], words[i]):
            return held^
    held.plan = native[].plan.copy()
    held.state = native[].state
    held.keeper = record
    held.published = True
    return held^


# ------------------------------------------------------------ THE OBJECT KEY
# (lane HK, wave 5, 2026-12-04; the finding: ~/mojolearn-evidence/briefs-20261204/
# w5-audit-L7-RESULT.md "Item 7".) `member_held_view` hits when every fitted
# block's DATA ADDRESS is the held one. A different array that starts at the
# same byte (`model.coef_ = model.coef_[:, :j]`, a reshape, a `.view` of
# another dtype) has that address too: the hold hit and ran the held state,
# where the old doors admitted the new array on that call (refused it or read
# it with its new shape). THE OBJECT FORM keys each fitted array on BOTH its
# data address and its object identity:
#   * identity alone is unsafe: the owner never pins its own views (THE CYCLE
#     RULE), so a dead view's identity can be reused by another object;
#   * address alone is unsafe: the defect above;
#   * both: an array whose data starts in a held block is the published
#     object or derives from it, and a derived view keeps the published
#     object alive (NumPy: its `base` collapses to the first array whose base
#     is not an ndarray, which is the published one, an ndarray over the
#     mojolearn Array or over a memoryview; a mojolearn Array view: its
#     `_base`), so while such an array exists the published identity is not
#     reused. CONDITION on the family: the published object must be that
#     first array (`member_view_array` / `member_view_native_array` itself, or
#     an ndarray over a memoryview of it as `xseq_readonly_view` makes), never
#     an ndarray view of another ndarray (`.view()`, a slice, `reshape`).
#
# The views pin the owner, so the owner exists before them and the keep is
# two steps (one record write, then one list write, once per fit):
#   1. `member_held_object_keep`: the owner, kept with no key yet (a query
#      misses on it; `member_held_route_plan` finds it);
#   2. publish the views, then `member_held_view_identify(owner, keys,
#      extras)`: `keys` holds, per compared array, its data address then its
#      identity (`member_held_key`), in the family's fixed order; `extras` the
#      same pairs of arrays a later, narrower check compares
#      (`member_held_object_extra`, e.g. BayesianRidge's posterior), which the
#      main query does not compare.
# The query `member_held_object_view` costs what `member_held_view` costs plus
# one compare per call (the key count) and one per array (the identity): the
# caller already holds each field's object to read its address, and its
# identity is that object's pointer (no attribute read, no Python call).
#
# THE OWNER'S `views` IN THIS FORM: [count of `keys`, keys..., extras...].
# The count is a small integer, never an address, so an address-form query
# never matches it and this query never matches an address-form owner.
#
# A MISS import serves two cases with the same functions:
#   (a) the fields re-pointed to views of the imported state (the linear
#       family's import fallback): its keys are those views', as at a fit;
#   (b) the user's own arrays held as they are (a borrowed or imported field
#       left in place, ARIMA's `_y` / `params_`): the owner PINS each keyed
#       object (`pins`; they are not its views, so no cycle), which is what
#       makes their identities safe; the pin is required, not optional.
# Not seen by any key: an in-place change of the SAME object (`arr.shape =
# ...`, `arr.dtype = ...`): it hits, as the old identity-keyed resident
# records did; no per-call header read is added for it.

#: The key count an owner holds before `member_held_view_identify`: never a
#: query's count (a query has at least one key pair), so nothing hits.
comptime MEMBER_HELD_UNKEYED = 0


@always_inline
def member_held_key(mut keys: List[Int], value: PythonObject, address: Int) raises:
    """Append one fitted array's key: `address` (its data address, as the
    caller read it from `value`) and the identity of `value` itself."""
    keys.append(address)
    keys.append(Int(value._obj_ptr))


def member_held_object_keep(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    member: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """STEP 1 of THE OBJECT FORM: `member_held_view_keep` with no key yet
    (the owner's view list is [MEMBER_HELD_UNKEYED]). Same ownership rule:
    from the call on, the owner frees `state`. Publish the views pinned by
    the returned owner, then call `member_held_view_identify`."""
    var views: List[Int] = [MEMBER_HELD_UNKEYED]
    return member_held_view_keep(model, plan_key, context, pins, member, state, views^, words^)


def member_held_view_identify(owner: PythonObject, keys: List[Int], extras: List[Int]) raises:
    """STEP 2 of THE OBJECT FORM: give `owner` (from `member_held_object_keep`)
    the key of every published array its query compares (`keys`: address,
    identity pairs from `member_held_key`) and of those a narrower check
    compares (`extras`, the same pairs; may be empty). One list write."""
    var native = owner.downcast_value_ptr[MemberHeldOwner]()
    var views = List[Int](capacity=1 + len(keys) + len(extras))
    views.append(len(keys))
    for i in range(len(keys)):  # small-loop(the family's fixed fitted blocks)
        views.append(keys[i])
    for i in range(len(extras)):  # small-loop(the family's fixed fitted blocks)
        views.append(extras[i])
    native[].views = views^


def member_held_object_view(model: PythonObject, plan_key: PythonObject, context: PythonObject, keys: List[Int],
    words: List[Float64]) raises -> MemberHeldView:
    """THE OBJECT FORM of `member_held_view`: the held state of `model` when
    every (address, identity) pair in `keys` is the one its owner was given
    by `member_held_view_identify`, every fitted scalar in `words` is the
    held one, and the owner was made for this `plan_key` and `context`.
    `published` False: the caller imports once and keeps (steps 1 and 2).
    Never frees anything."""
    return _held_object_view(model, plan_key, context, keys, words, -1)


def member_held_object_view_head(model: PythonObject, plan_key: PythonObject, context: PythonObject, keys: List[Int],
    words: List[Float64], fixed: Int) raises -> MemberHeldView:
    """`member_held_object_view` whose hit copies the owner's plan with only its first `fixed` parameter words (lane
    M-PREP, loop-prep's finding handed to the Prep owner): KBinsDiscretizer's and SplineTransformer's transforms
    replace every word past the kind's header (the per-column n_bins, the given knots) with the call's own, so a full
    copy paid O(d) / O(r c) words per transform that nothing read (bindings/prep_encode_cats_unpack.mojo
    `encode_held_plan_head` is the encoders' form of the same fix). The hit rule and every other field are
    `member_held_object_view`'s (one body, `_held_object_view`)."""
    return _held_object_view(model, plan_key, context, keys, words, fixed)


def _held_object_view(model: PythonObject, plan_key: PythonObject, context: PythonObject, keys: List[Int],
    words: List[Float64], fixed: Int) raises -> MemberHeldView:
    """THE ONE BODY of the two object-form views. `fixed` < 0: the whole plan is copied (as before); else the plan
    without its parameter words (swapped out for the copy and back: no allocation for them; the caller holds the GIL,
    and every RUN reads its own copy) and then its first `fixed` words."""
    var held = MemberHeldView()
    var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
    if record is None:
        return held^
    var native = record.downcast_value_ptr[MemberHeldOwner]()
    if native[].plan_key is not plan_key or native[].context is not context:
        return held^
    var count = len(keys)
    if (count == 0 or len(native[].views) <= count or native[].views[0] != count
            or len(native[].words) != len(words)):
        return held^
    for i in range(count):  # small-loop(the family's fixed fitted blocks: address, identity)
        if native[].views[i + 1] != keys[i]:
            return held^
    for i in range(len(words)):  # small-loop(the family's fixed fitted scalars)
        if not _held_word_same(native[].words[i], words[i]):
            return held^
    if fixed < 0:
        held.plan = native[].plan.copy()
    else:
        var params = List[Float64]()
        swap(params, native[].plan.params)
        held.plan = native[].plan.copy()
        swap(params, native[].plan.params)
        var head = List[Float64](capacity=fixed)
        for i in range(min(fixed, len(native[].plan.params))):  # small-loop(params: the kind's fixed words)
            head.append(native[].plan.params[i])
        held.plan.params = head^
    held.state = native[].state
    held.keeper = record
    held.published = True
    return held^


@always_inline
def member_held_object_extra(held: MemberHeldView, index: Int, value: PythonObject, address: Int) raises -> Bool:
    """True when extra key `index` (0-based, in the order given to
    `member_held_view_identify`) of the owner `held.keeper` is `address` and
    the identity of `value`. False for an owner without that extra (or not
    in THE OBJECT FORM). Inlined (wave 6 lane ANC): a query that compares
    its extras one by one pays their compares, not a call each (the keys
    split into a main key and extras compare the same words as before)."""
    if held.keeper is None:
        return False
    var native = held.keeper.downcast_value_ptr[MemberHeldOwner]()
    var size = len(native[].views)
    if size == 0:
        return False
    var at = 1 + native[].views[0] + 2 * index
    if native[].views[0] <= 0 or index < 0 or at + 1 >= size:
        return False
    return native[].views[at] == address and native[].views[at + 1] == Int(value._obj_ptr)


def member_held_scalars_keep(model: PythonObject, plan_key: PythonObject, context: PythonObject,
    pins: PythonObject, member: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """THE NO-ARRAY FORM of `member_held_view_keep`: hold `state` of an
    estimator with no fitted array by its fitted scalar `words` alone (the
    view list is the one marker MEMBER_HELD_NO_ARRAY). Same ownership rule."""
    var views: List[Int] = [MEMBER_HELD_NO_ARRAY]
    return member_held_view_keep(model, plan_key, context, pins, member, state, views^, words^)


def member_held_scalars(model: PythonObject, plan_key: PythonObject, context: PythonObject,
    words: List[Float64]) raises -> MemberHeldView:
    """THE NO-ARRAY FORM of `member_held_view`: a hit when the owner was kept
    by `member_held_scalars_keep` (or with the marker view) for this
    `plan_key` and `context` and every word is still the held one."""
    var views: List[Int] = [MEMBER_HELD_NO_ARRAY]
    return member_held_view(model, plan_key, context, views, words)


def member_held_route_plan(model: PythonObject, plan_key: PythonObject, context: PythonObject) raises -> MemberHeldView:
    """AT A REFIT: the plan of the state `model` holds when it was made for
    the same `plan_key` (the estimator's route owner) and `context`,
    whatever its blocks: its resolved member entry and its route (with the
    metrics entry a score filled in), so a refit resolves nothing again.
    `published` False: no such owner (the caller resolves once). Reads the
    plan only; the old state stays the owner's until the new owner replaces it."""
    var held = MemberHeldView()
    var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
    if record is None:
        return held^
    var native = record.downcast_value_ptr[MemberHeldOwner]()
    if native[].plan_key is not plan_key or native[].context is not context or len(native[].views) == 0:
        return held^
    held.plan = native[].plan.copy()
    held.keeper = record
    held.published = True
    return held^


def member_held_refit_view(model: PythonObject) raises -> MemberHeldView:
    """AT A REFIT, before the new state is made: the state `model` holds now,
    whatever its plan key, context or blocks: its plan, its handle and its
    owner (`keeper`: keep it named past the member call that uses the
    state). `published` False: no held state. Reads only (one record read);
    the state stays the owner's until the new owner replaces it. For a refit
    whose old door freed the old state's device copies before fitting: the
    adapter sends this state its member's release (lane FZ, wave 6)."""
    var held = MemberHeldView()
    var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
    if record is None:
        return held^
    var native = record.downcast_value_ptr[MemberHeldOwner]()
    held.plan = native[].plan.copy()
    held.state = native[].state
    held.keeper = record
    held.published = True
    return held^


def member_held_set_route(held: MemberHeldView, route: DeviceRoute, pins: PythonObject) raises:
    """Store a route the holder completed (a score's metrics entry, resolved
    once) in the owner `held.keeper`, with the `pins` that keep its new
    entry's images loaded, so the next operation reads it."""
    if held.keeper is None:
        return
    var native = held.keeper.downcast_value_ptr[MemberHeldOwner]()
    native[].plan.route = route
    # The old pins are read into a local first: the field is never both the destination and an argument of the
    # call that builds its new value (core/decomposition_member.mojo `_fit_pca`, lane TFIX3-B / AUDIT-T3).
    var old_pins = native[].pins.copy()
    native[].pins = Python.tuple(old_pins, pins)


def member_held_drop(model: PythonObject) raises:
    """`model`'s held state is no longer its fitted state (set_params reset
    its fitted attributes): drop the record. The state lives on while a
    public view of it does."""
    records_drop(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)


# ------------------------------------------------------------ THE ROUTE RECORD
# (lane typed-core-L8, wave 4, 2026-12-04.) A FIT-ONLY public estimator (no
# query, so no fitted state is held: OPTICS) still resolves its member route
# (entries, vendor, the member table and its capabilities) once, on its first
# fit, as `linear_public_fit` does through `member_held_route_plan`. The record
# is a `MemberHeldOwner` with no state (its `__del__` frees nothing), kept under
# its own slot so it never meets a view or generation hold.

#: The record name of a fit-only estimator's resolved route (one per estimator).
comptime MEMBER_ROUTE_SLOT = "member_route_v1"


def member_route_keep(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan) raises:
    """Keep `plan`'s resolved route and member entry for `model`, made for
    `plan_key` (the binding the route was resolved from) and `context`, with
    the `pins` that keep its images loaded. Without the owner type (the
    registering image not loaded) nothing is kept: the next fit resolves
    again, as before this record existed."""
    if not member_held_type_ready():
        return
    var record = PythonObject(alloc=MemberHeldOwner(plan.copy(), 0, plan_key, context, pins, List[Int](),
        List[Float64]()))
    _ = records_put(RECORDS_PREPARED, model, MEMBER_ROUTE_SLOT, record)


def member_route_plan(model: PythonObject, plan_key: PythonObject, context: PythonObject) raises -> MemberHeldView:
    """The plan `member_route_keep` kept for `model` when it was made for the
    same `plan_key` and `context` (one record read and two identity
    compares); `published` False: none (the caller resolves once and keeps
    it). `keeper` is the record: keep it named past the RUN (it pins the
    route's images)."""
    var held = MemberHeldView()
    var record = records_get(RECORDS_PREPARED, model, MEMBER_ROUTE_SLOT)
    if record is None:
        return held^
    var native = record.downcast_value_ptr[MemberHeldOwner]()
    if native[].plan_key is not plan_key or native[].context is not context:
        return held^
    held.plan = native[].plan.copy()
    held.keeper = record
    held.published = True
    return held^


def member_records_drop(model: PythonObject) raises:
    """`set_params` changed `model` (bindings/full_reset_params_native_door.mojo,
    every changing branch): drop its held member state and its resolved member
    route at once, so a reset model frees its fitted state now (not at its next
    fit or at its death) and a device move resolves its route again. Two record
    drops, on set_params only; fit, predict and transform read nothing more.
    The next call misses and imports or resolves once, as on a first call; a
    public view of the dropped state still pins it until the view goes."""
    member_held_drop(model)
    records_drop(RECORDS_PREPARED, model, MEMBER_ROUTE_SLOT)
