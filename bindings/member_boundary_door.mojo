# SPDX-License-Identifier: Apache-2.0
"""The one place a caller's UNPACK and PACK reach a family's member boundary
(core/member_abi.mojo; recipe: MEMBER-ABI-V2.md).

A class that runs as a native member carries `_mojolearn_member = (family,
kind)`; model selection's import-time plan holds it (`plan["member"]`,
python/mojolearn/_native_msel_dispatch.py). `member_admit` reads the mark,
has the family fill the member's route and parameter words and resolves the
family's entry: once per member, with every refusal here. Everything after
it is typed (`MemberPlan`, `MemberCall`) and runs with the GIL released.

SERIAL BY NATURE: one member's admission; a caller with many members admits
each once and runs them on its own workers.
"""
from std.python import Python, PythonObject
from bindings.member_owner_unpack import MemberOwner, member_mark, member_labels_hold, member_labels_take
from bindings.member_leaf_boundary_door import member_leaf_fill, member_leaf_pack, member_leaf_state
from bindings.py_balanced import py_setitem
from core.member_abi import MemberPlan, member_resolve_family, MEMBER_CAN_FIT
from core.member_class_weight import member_cw_start, member_cw_pending
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE,
    MEMBER_FAMILY_SEARCH,
    MEMBER_FAMILY_PIPELINE,
)
from providers.python.member_ensemble_boundary_door import ensemble_member_admit, ensemble_member_pack, ensemble_member_state
from providers.python.member_search_boundary_door import search_member_admit, search_member_pack, search_member_state
from providers.python.member_pipeline_boundary_door import pipeline_member_admit, pipeline_member_pack, pipeline_member_state


def member_admit(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject) raises -> MemberOwner:
    """The native member of `model`, or an owner with `published` False when
    its class has no member entry (the caller then keeps the member's own
    doors). `plan` is the class's model-selection plan, `context` the
    member's family context (`plan["context"]`), `fields` the instance
    dictionary, `b` the builtins module the caller already admitted."""
    return member_admit_labeled(model, fields, plan, context, b, PythonObject(None))


def member_admit_labeled(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, labels: PythonObject, serving: Bool = False, public_fit: Int = 0) raises -> MemberOwner:
    """`member_admit` for a FIT caller that holds the labels of the codes it
    fits on (`labels`, in code order; None or an empty list: none known).
    A META family reads them from `owner.labels` and hands each nested
    estimator the labels ITS fit sees (lane mf-split4,
    providers/python/member_ensemble_boundary_door.mojo `_child_labels`), so
    a nested class_weight table is filled as `member_set_admit` fills a
    leaf's; a leaf family does not read them (its caller fills its table).
    `serving` (lane mf-door7): the caller only predicts on fitted state; a
    META family then skips what only its FIT reads (`MemberOwner.serving`).
    `public_fit` (lane 7 wave 5; a word since audit A7b, 0: not one): the
    caller is the meta-estimator's own public fit and the route it took
    (`ensemble_member_admit`); no other family reads it."""
    var owner = MemberOwner()
    owner.labels = labels
    owner.serving = serving
    var mark = member_mark(plan, b)
    if mark.family < 0:
        return owner^
    owner.plan.family = mark.family
    owner.plan.kind = mark.kind
    var filled = False
    if owner.plan.family == MEMBER_FAMILY_ENSEMBLE:
        filled = ensemble_member_admit(model, fields, mark.kind, context, b, owner, public_fit)
    elif owner.plan.family == MEMBER_FAMILY_SEARCH:
        filled = search_member_admit(model, fields, mark.kind, context, b, owner)
    elif owner.plan.family == MEMBER_FAMILY_PIPELINE:
        filled = pipeline_member_admit(model, fields, mark.kind, context, b, owner)
    else:
        filled = member_leaf_fill(model, fields, owner.plan.family, mark.kind, context, b, owner)
    if not filled:
        return owner^
    owner.plan.member = member_resolve_family(owner.plan.family, owner.plan.route)
    owner.published = True
    return owner^


def member_admit_serving(model: PythonObject, fields: PythonObject, plan: PythonObject, context: PythonObject,
    b: PythonObject, needs: Int) -> MemberOwner:
    """`member_admit` for a caller that had a path for this class before
    its member mark: the native member when the family serves EVERY
    capability bit of `needs` for this estimator, else an owner with
    `published` False, and the caller takes the path an unmarked class
    takes. Never raises: an admission the family refuses (a parameter it
    does not take as words, a class_weight value its estimator refuses, an
    image that is not loaded) is the same silent fallback, and that path then
    raises its own words if the request is wrong. A member mark never turns
    a call that worked into a refusal.

    A classifier whose class_weight is a dict (lane mf-adm3) is admitted
    with its table pending (core/member_class_weight.mojo): served for a
    caller that only predicts (`needs` without MEMBER_CAN_FIT: the weights
    shaped the fitted state, not the predictions), refused here for a fit,
    whose caller hands over its labels through
    `member_admit_serving_labeled` instead."""
    return member_admit_serving_labeled(model, fields, plan, context, b, needs, PythonObject(None))


def member_admit_serving_labeled(model: PythonObject, fields: PythonObject, plan: PythonObject,
    context: PythonObject, b: PythonObject, needs: Int, labels: PythonObject) -> MemberOwner:
    """`member_admit_serving` for a FIT caller that holds the labels of the
    codes it fits on (`labels`: the classes in code order; None: it holds
    none). A pending class_weight table stays pending here: the caller
    completes it with `member_cw_fill` outside this never-raising call, so
    a dict the estimator refuses raises its own words there (lane mf-adm3).
    Without labels a FIT admission of such a member is the fallback."""
    try:
        var owner = member_admit_labeled(model, fields, plan, context, b, labels, (needs & MEMBER_CAN_FIT) == 0)
        if owner.published and not owner.plan.member.has(needs):
            owner.published = False
        if owner.published and (needs & MEMBER_CAN_FIT) != 0 and labels is None:
            if member_cw_pending(owner.plan.params, member_cw_start(owner.plan.family, owner.plan.kind,
                                                                    owner.plan.params)):
                owner.published = False
        return owner^
    except:
        return MemberOwner()


def member_admit_serving_deferred(model: PythonObject, fields: PythonObject, plan: PythonObject,
    context: PythonObject, b: PythonObject, needs: Int) -> MemberOwner:
    """`member_admit_serving_labeled` for a FIT caller that reads its class
    labels only AFTER admitting its members (model selection's units: the
    one label encode follows the admission, lane mf-left4). A pending
    class_weight tail stays pending: the caller completes every member's
    plan with `member_cw_fill_plan` over the encode's classes before any
    fit, and an invalid value or a refused dict raises there."""
    # An EMPTY list, not None: `member_admit_serving_labeled` reads None as "no labels and none coming" and unpublishes
    # a member whose class_weight is pending; the deferred caller completes it after its encode. Python.list() may
    # raise, this function may not: the except arm is unreachable in practice.
    try:
        return member_admit_serving_labeled(model, fields, plan, context, b, needs, Python.list())
    except:
        return member_admit_serving_labeled(model, fields, plan, context, b, needs, PythonObject(None))


def member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of member state `state` into the
    estimator `model` (`best_estimator_`, `estimators_`), as its own fit
    would have."""
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        ensemble_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_SEARCH:
        search_member_pack(model, fields, context, b, plan, state)
        return
    if plan.family == MEMBER_FAMILY_PIPELINE:
        pipeline_member_pack(model, fields, context, b, plan, state)
        return
    member_leaf_pack(model, fields, context, b, plan, state)


def member_pack_labeled(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int, labels: PythonObject) raises:
    """PACK of a CLASSIFIER member: `member_pack`, with the caller's class
    labels (the object the estimator's own fit publishes as its classes for
    the `y` the caller encoded: code `c` is `labels[c]`).

    The labels never enter the typed plan. They are held in the instance
    dictionary under the one reserved key while the family's pack runs
    (bindings/member_owner_unpack.mojo `member_labels_hold`). A family whose
    fitted estimator keeps the labels in its own form (a property over a
    private field, a label-name table) takes them with
    `member_labels_take(fields, b)` inside its pack and writes that form. A
    family that does not take them gets the plain attribute: `classes_` is
    written here, as the estimators that keep it as an instance field do.
    If the family's pack raises, the caller drops the estimator; the key is
    not removed from an estimator nobody will see."""
    member_labels_hold(fields, labels)
    member_pack(model, fields, context, b, plan, state)
    var left = member_labels_take(fields, b)
    if left is not None:
        py_setitem(fields, PythonObject("classes_"), left)


def member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of the
    fitted estimator `model` (a prefit member). The caller frees it. A prefit
    classifier's labels are its public `classes_`: the caller reads them at
    its own UNPACK and sets `plan.classes` before this call."""
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        return ensemble_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_SEARCH:
        return search_member_state(model, fields, context, b, plan)
    if plan.family == MEMBER_FAMILY_PIPELINE:
        return pipeline_member_state(model, fields, context, b, plan)
    return member_leaf_state(model, fields, context, b, plan)
