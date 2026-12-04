# SPDX-License-Identifier: Apache-2.0
"""A fitted estimator's HELD member state (MEMBER-ABI-V2.md item 19): the
calls a predict-side caller makes instead of `member_admit` + `member_state`
(an IMPORT of the fitted state) at every public operation.

UNPACK, GIL held, ONCE PER PUBLIC OPERATION and per member estimator (never
per row chunk, per fold or per worker):

    var held = member_held(model, fields, plan, context, b, needs)
    if not held.published: <the member's own doors, as before the mark>
    ... RUN: MemberCall(held.plan.route, held.state); PREDICT / TRANSFORM ...
    member_held_release(held)        # every exit; after the RUN has joined

A HIT is one generation read of the estimator (bindings/py_model_records.mojo
`model_generation`: the instance dictionary's watch epoch, its address and
the class address), one record read and three compares. No admission, no
parameter read, no IMPORT, no copy of the fitted state. A MISS (first use,
a refit, `set_params`, any write to the instance dictionary, another class
plan or context) admits the member, imports the fitted attributes once
(`member_state`) and keeps the new state, which replaces and frees the old.

WHAT IT REPLACES: the member's own predict door through the Python model
(parameter and fitted-state checks at every call), or one `member_state`
IMPORT per public call. A hit does strictly less than either.

WHEN NOTHING IS KEPT (`held.loose` True): the estimator's generation word is
0 (no dictionary watcher: Python 3.10 / 3.11, an instance without a plain
`__dict__`), the estimator takes no weak reference, or the owner type's image
(the runtime classical host) is not loaded. The state is then this operation's own and
`member_held_release` frees it: one IMPORT per public operation, as before.

THE FALLBACK RULE holds: `member_held` never raises for a member it cannot
serve (unpublished family, a missing capability bit, an admission or an
IMPORT the family refuses, an estimator that is not fitted): `published` is
False and the caller's old path runs and raises its own words.

ONE CALL AT A TIME PER HELD STATE: a held state is the estimator's fitted
state. A caller makes one member call at a time on it (the member splits its
own rows across the cores); it never hands one state to several workers
unless the family's member file documents its predict as reentrant. Workers
that need their own states are fits (`member_new`), not this.

AT FIT (`member_held_adopt`): a caller that fitted a member natively and
packed it into a Python estimator (`member_pack`) hands the fitted state to
that estimator instead of freeing it, so its first predict is already a hit.

SERIAL BY NATURE: one record read per member estimator per operation.
"""
from std.python import PythonObject
from bindings.py_balanced import py_get
from bindings.member_boundary_door import member_admit_serving, member_state, member_admit_labeled
from bindings.member_held_owner_unpack import MemberHeldOwner, MEMBER_HELD_SLOT, member_held_type_ready
from bindings.py_model_records import (
    model_generation, records_get, records_put, records_drop, records_stampable, RECORDS_PREPARED,
)
from core.member_abi import MemberPlan, MemberCall, member_free, member_own, MEMBER_CAN_IMPORT


struct MemberHeld(Movable):
    """One operation's hold on a fitted member state. `published` False:
    nothing is held, take the old path. `keeper` is the estimator's owner
    object: keep `held` alive until the RUN has joined. `loose`: no owner
    could be kept and `member_held_release` frees the state."""
    var published: Bool
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool

    def __init__(out self):
        self.published = False
        self.plan = MemberPlan()
        self.state = 0
        self.keeper = PythonObject(None)
        self.loose = False


def _member_held_keep(model: PythonObject, plan: PythonObject, context: PythonObject, pins: PythonObject,
    mut held: MemberHeld) raises:
    """Give `held.state` to an owner object and keep it for `model`. The
    generation is read HERE, after the admission and the import (either may
    have written the instance dictionary). Leaves `held.loose` True when no
    owner type or no generation exists."""
    held.loose = True
    if not member_held_type_ready():
        return
    # Opens the estimator's record entry (and its dictionary watch) when this
    # is its first record; False when no generation can be kept for it.
    if not records_stampable(model):
        return
    var generation = model_generation(model)
    var owner = MemberHeldOwner(held.plan.copy(), held.state, generation, plan, context, pins)
    # From here the owner object frees the state (its `__del__`), kept or not.
    var record = PythonObject(alloc=owner^)
    held.loose = False
    held.keeper = record
    _ = records_put(RECORDS_PREPARED, model, MEMBER_HELD_SLOT, record)


def member_held(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, needs: Int) raises -> MemberHeld:
    """The fitted member state of the fitted estimator `model`: the one it
    holds when nothing changed since it was made, else a new one imported
    from its fitted attributes and kept. `plan` is the class's import-time
    plan, `context` the family context and `needs` every capability bit the
    caller will ask (as for `member_admit_serving`). Raises only for a
    failure of the record table itself."""
    return _member_held(model, fields, plan, context, b, needs, False)


def member_held_or_raise(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, needs: Int) raises -> MemberHeld:
    """`member_held` that raises the member's OWN words where `member_held`
    answers unpublished (lane w3f3-b: a caller with no door to fall back to,
    an owner's call of a member-only class): the family's raising admission
    (`member_admit_labeled`: its parameter refusals) and the fitted-state
    import (`member_state`: an unfitted estimator's words). Unpublished only
    when neither raises (a kind without an operation in `needs`)."""
    return _member_held(model, fields, plan, context, b, needs, True)


def _member_held(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, needs: Int, raising: Bool) raises -> MemberHeld:
    var held = MemberHeld()
    var generation = model_generation(model)
    if generation != 0:
        var record = records_get(RECORDS_PREPARED, model, MEMBER_HELD_SLOT)
        if record is not None:
            var native = record.downcast_value_ptr[MemberHeldOwner]()
            if (native[].generation == generation and native[].plan_key is plan and native[].context is context
                    and native[].plan.member.has(needs)):
                held.plan = native[].plan.copy()
                held.state = native[].state
                held.keeper = record
                held.published = True
                return held^
    var owner = member_admit_serving(model, fields, plan, context, b, needs | MEMBER_CAN_IMPORT)
    if not owner.published:
        if raising:
            # the family's raising admission: its own words, if it refuses
            _ = member_admit_labeled(model, fields, plan, context, b, PythonObject(None)).published
        return held^
    var state = 0
    try:
        # A prefit classifier's class count is its public `classes_`
        # (member_state's rule: the caller sets `plan.classes` first).
        var labels = py_get(fields, "classes_")
        if labels is not None and owner.plan.classes == 0:
            owner.plan.classes = len(labels)
        state = member_state(model, fields, context, b, owner.plan)
    except error:
        if raising:
            raise error^
        return held^
    if state == 0:
        return held^
    held.plan = owner.plan.copy()
    held.state = state
    held.published = True
    try:
        _member_held_keep(model, plan, context, owner.pins, held)
    except:
        # Nothing kept: the state is this operation's (`loose`), unless the
        # owner object was already made, which then frees it itself.
        pass
    return held^


def member_held_adopt(model: PythonObject, plan: PythonObject, context: PythonObject, pins: PythonObject,
    member: MemberPlan, state: Int) raises -> Bool:
    """AT FIT: make the fitted member `state` the held state of `model`, the
    Python estimator it was just packed into (call after `member_pack`: the
    generation is read after the pack's writes). True: the estimator owns
    the state now, do NOT free it. False: nothing was kept and the state is
    still the caller's to free.

    THE LIFETIME RULE (core/member_abi.mojo): a held state outlives the
    operation and so every buffer its fit was handed (the caller's X, a
    gathered fold, a draw). A kind that borrows its fit buffers
    (`MEMBER_BORROWS_FIT`) is therefore told to own its rows HERE, once per
    adopted state (`member_own`: one capability question; a kind that owns
    its state, or a state its export already copied, copies nothing), and
    only when the state will be kept. A member that cannot own is not
    adopted (False): the caller frees it and the estimator's first predict
    imports its fitted attributes instead. The caller's fit buffers must
    still be valid when this is called."""
    var held = MemberHeld()
    held.plan = member.copy()
    held.state = state
    try:
        # The two tests `_member_held_keep` makes first: no copy is made for
        # a state nothing would keep.
        if not member_held_type_ready() or not records_stampable(model):
            return False
        member_own(member, state)
    except:
        return False
    try:
        _member_held_keep(model, plan, context, pins, held)
    except:
        pass
    if held.loose:
        return False
    # Kept in the table, or the owner object dies here and frees the state:
    # either way it is no longer the caller's.
    return True


def member_held_release(mut held: MemberHeld):
    """End of the operation, every exit, after the RUN has joined. Frees a
    state no owner keeps; a kept state stays with its estimator. Never raises."""
    if held.loose and held.state != 0:
        var call = MemberCall(held.plan.route, held.state)
        member_free(held.plan, call)
    held.state = 0
    held.loose = False
    held.published = False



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
# The hold owns FITTED state only: nothing here calls `member_own`. A kind
# whose state reads its fit buffers after FIT (`MEMBER_BORROWS_FIT`) puts
# those Python owners into `pins`, which the owner keeps; no copy is made.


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


def _held_word_same(held: Float64, current: Float64) -> Bool:
    # The same word, a NaN equal to a NaN (a NaN fitted scalar never misses
    # on every call).
    return held == current or (held != held and current != current)


def member_held_view(model: PythonObject, plan_key: PythonObject, context: PythonObject, views: List[Int],
    words: List[Float64]) raises -> MemberHeld:
    """The held state of `model` when every fitted block address in `views`
    and every fitted scalar in `words` is still the one its owner holds, and
    the owner was made for this `plan_key` (the estimator's route owner) and
    `context`. `published` False: the caller imports once and keeps the
    state (`member_held_view_keep`). Never frees anything; `held.loose` is
    always False (the record or a view keeps the state)."""
    var held = MemberHeld()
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
