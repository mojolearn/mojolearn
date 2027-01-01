# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REGRESSOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w849): the entry core/nested_regressor.mojo calls through the
late-bound slot (its module note says why). A clone is a meta-estimator's (ensemble/meta_admit.mojo `MetaNested`), kept in
this file's store until its holder closes it; its fits and predictions are the calls ensemble/meta_ttr_run.mojo makes of
TransformedTargetRegressor's regressor. The device's lock is held by the holder's call and nests
(core/device_work_lock.mojo)."""
from core.abi.abi_core import (
    MemberMatrix, member_call, member_call_of, member_free, member_new, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_GIL_FREE,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM,
)
from core.abi.abi_nested import member_call_staged, member_fit_own
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT, MEMBER_DEVICE_Y_FIT
from core.device_route import DEVICE_CPU, DeviceRoute
from core.member_chain import member_step_dtype, member_step_into, member_step_width
from core.io.io_core import member_device_dst, member_device_x, member_handoff_route, member_word_view
from core.nested_answer import nested_answer_into
from core.member_param_aliases import schema_param_of
from core.member_schema import _truthy
from core.member_schema_cache import schema_estimator_ref
from core.member_store import MemberStore
from core.meta_words import MetaNested
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.nested_regressor import (
    NESTED_FACT_INTERCEPT, NESTED_FACT_LINEAR, NESTED_FACT_PARALLEL, NESTED_FACT_POSITIVE, NESTED_REGRESSOR_CLOSE,
    NESTED_REGRESSOR_FACTS, NESTED_REGRESSOR_FIT, NESTED_REGRESSOR_FREE, NESTED_REGRESSOR_OPEN, NESTED_REGRESSOR_PREDICT,
    NESTED_REGRESSOR_COPY, NESTED_REGRESSOR_TRANSFORM, NESTED_REGRESSOR_WIDTH,
)
from core.member_schema_types import SchemaValue
from core.member_labels import MemberLabels
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_meta_archive import _mint_kept, meta_clone
from core.member_state_drop import member_state_free_made
from core.member_state_entry import member_state_find, MEMBER_STATE_LIBRARY
from core.member_state_table import member_state_find_held
from core.meta_words import META_SEARCH_CLASSIFIER, META_SEARCH_REGRESSOR, MetaAdmitFit, meta_carrier_renews
from core.nested_regressor import NESTED_FACT_SEARCHES, NESTED_FACT_SLOTS, NESTED_FACT_SLOT_TRANSFORMS, NESTED_FACT_SLOT_WEIGHTS
from ensemble.meta_admit import meta_nested_of_handle, meta_nested_release
from ensemble.meta_admit_named import _estimator_fresh  # a search, admitted again for each fit
from ensemble.meta_admit_result import _seeded, meta_fitted_clone_shaped, meta_named_state


struct NestedRegressorSlot(Copyable, Movable, Defaultable):
    """One clone (none until it is opened). A search, or a meta-estimator with one below it, reads its grid, its folds and
    its targets at each fit (scikit-learn fits a clone of it): `own` is this slot's own state of it (0: any other
    regressor), which every fit admits again for its rows; `fitted[i]` is the plan that made the state `states[i]`, kept
    as long as that state lives (RANSACRegressor's trial and model; DRLearner's one a treatment). `owner`: the holder's
    class, for a refusal."""
    var nested: List[MetaNested]
    var own: Int
    var owner: String
    var fitted: List[MetaNested]
    var states: List[Int]

    def __init__(out self):
        self.nested = List[MetaNested]()
        self.own = 0
        self.owner = String("")
        self.fitted = List[MetaNested]()
        self.states = List[Int]()

    def of(self, state: Int) -> Int:
        """Where `state`'s plan is among `fitted`; -1: the clone's own plan made it."""
        for i in range(len(self.states)):  # small-loop(a search's states: two, or one a treatment; empty for any other)
            if self.states[i] == state:
                return i
        return -1


comptime _STORE = MemberStore[NestedRegressorSlot, "MojolearnNestedRegressorStoreV2", 2, "nested regressor", 64, 16777216]
comptime _Slot = MutPointer[NestedRegressorSlot, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _seeded_twin(handle: Int, seed: Int) raises -> Int:
    """The regressor `handle` made again with random_state = `seed`, a state of this call's own; 0 where it has no
    random_state (scikit-learn's `estimator.set_params(random_state=...)`, whose ValueError it passes over). Once per
    holder."""
    var entry = member_state_find_held(handle)
    if not entry[].record.named() or entry[].library != MEMBER_STATE_LIBRARY:
        return 0  # refused, or cloned by its library with its own seed, by `meta_nested_of_handle`
    var index = entry[].record.index
    var keys = List[String]()
    var values = List[SchemaValue]()
    _seeded(index, entry[].record.keys, entry[].record.values, seed, keys, values)
    if schema_param_of(schema_estimator_ref(index)[], String("random_state")) < 0:
        return 0  # (`_seeded` set nothing)
    if entry[].family == MEMBER_FAMILY_ENSEMBLE:
        # a meta-estimator's nested estimators may have been freed since it was made: its settings' own copy names live
        # ones, which the twin clones in its turn
        var kept = _mint_kept(meta_clone(entry[].plan, entry[].record, entry[].state))
        try:
            ref own = member_state_find(kept)[].record
            _seeded(index, own.keys, own.values, seed, keys, values)
            var twin = meta_named_state(index, keys, values)
            member_state_free_made(kept)
            return twin
        except error:
            member_state_free_made(kept)
            raise error^
    var train = entry[].record.fold_train.copy()  # the folds given after its construction (a cv's index lists)
    var train_ends = entry[].record.fold_train_ends.copy()
    var test = entry[].record.fold_test.copy()
    var test_ends = entry[].record.fold_test_ends.copy()
    var twin = meta_named_state(index, keys, values)
    ref made = member_state_find(twin)[].record
    made.fold_train = train^
    made.fold_train_ends = train_ends^
    made.fold_test = test^
    made.fold_test_ends = test_ends^
    return twin


def _owner(seed: Int) -> String:
    """The holder's class, in a refusal: RANSACRegressor gives its random_state, DRLearner none (-1)."""
    return String("DRLearner") if seed < 0 else String("RANSACRegressor")


def _searches(nested: MetaNested) -> Bool:
    """Whether each fit of the clone admits it again: a search, or a meta-estimator with a search below it. Once per
    holder."""
    if nested.plan.family != MEMBER_FAMILY_ENSEMBLE or len(nested.plan.params) == 0:
        return False
    var kind = Int(nested.plan.params[0])
    return kind == META_SEARCH_CLASSIFIER or kind == META_SEARCH_REGRESSOR or meta_carrier_renews(nested.plan)


def _own_state(handle: Int, seed: Int) raises -> Int:
    """This slot's own state of the search `handle`, its random_state (where it has one) `seed`: the caller may free or
    change theirs. Once per holder of a search."""
    var twin = _seeded_twin(handle, seed) if seed >= 0 else 0
    if twin != 0:
        return twin
    var entry = member_state_find_held(handle)
    if entry[].library != MEMBER_STATE_LIBRARY:
        var owner = _owner(seed)
        raise Error("NotImplementedError: mojolearn: " + entry[].record.name + " was made by the library of another "
                    + "device, and each fit of " + owner + " admits it again; make it on " + owner + "'s device")
    return _mint_kept(meta_clone(entry[].plan, entry[].record, entry[].state))


def _cloned(handle: Int, seed: Int) raises -> MetaNested:
    """The clone, a search's too (`seed` -1: the estimator's own random_state)."""
    var twin = _seeded_twin(handle, seed) if seed >= 0 else 0
    try:
        var nested = meta_nested_of_handle(twin if twin != 0 else handle, 0, True, True)
        member_state_free_made(twin)  # (0: nothing); the clone shares no state with it
        nested.source = handle
        return nested^
    except error:
        member_state_free_made(twin)
        raise error^


def _open(handle: Int, seed: Int) raises -> Int:
    var state = NestedRegressorSlot()
    state.nested.append(_cloned(handle, seed))
    if state.nested[0].classifier():
        var name = state.nested[0].name.copy()
        meta_nested_release(state.nested[0])
        raise Error("ValueError: " + _owner(seed) + "'s estimator must be a regressor, got " + name)
    state.owner = _owner(seed)
    if _searches(state.nested[0]):
        try:
            state.own = _own_state(handle, seed)
        except error:
            meta_nested_release(state.nested[0])
            raise error^
    if len(state.nested[0].aux) > 0:  # its lent arrays, by the address of the clone's own words
        state.nested[0].plan.lent = Int(state.nested[0].aux.unsafe_ptr())
    return _STORE.mint(state^)


def _slot_facts(mask: Int, route: DeviceRoute) -> Int:
    """NESTED_FACT_SLOTS, NESTED_FACT_SLOT_WEIGHTS and (lane w1197) NESTED_FACT_SLOT_TRANSFORMS of a clone, by its kind's own
    bits, where its route has the hand-off store: a kind that predicts and transforms may say both."""
    if not member_handoff_route(route) or not member_device_x(mask, MEMBER_OP_FIT):
        return 0
    var facts = 0
    if member_device_x(mask, MEMBER_OP_TRANSFORM) and member_device_dst(mask, MEMBER_OP_TRANSFORM):
        facts = NESTED_FACT_SLOT_TRANSFORMS
    if member_device_x(mask, MEMBER_OP_PREDICT) and (mask & MEMBER_DEVICE_Y_FIT) != 0:
        facts |= NESTED_FACT_SLOTS | (NESTED_FACT_SLOT_WEIGHTS if (mask & MEMBER_DEVICE_W_FIT) != 0 else 0)
    return facts


def _facts(slot: NestedRegressorSlot) -> Int:
    ref nested = slot.nested[0]
    var there = _slot_facts(nested.mask, nested.plan.route)
    if slot.own != 0:
        return NESTED_FACT_SEARCHES | there
    var free = (nested.mask & MEMBER_GIL_FREE) != 0 and nested.plan.route.device == DEVICE_CPU
    var parallel = (NESTED_FACT_PARALLEL if free else 0) | there
    if nested.name != "LinearRegression":
        return parallel
    var intercept = True
    var positive = False
    for k in range(len(nested.keys)):  # small-loop(the clone's named values)
        if nested.keys[k] == "fit_intercept":
            intercept = _truthy(nested.values[k])
        elif nested.keys[k] == "positive":
            positive = _truthy(nested.values[k])
    return (parallel | NESTED_FACT_LINEAR | (NESTED_FACT_INTERCEPT if intercept else 0)
            | (NESTED_FACT_POSITIVE if positive else 0))


def _fit(nested: MetaNested, x: Int, y: Int, weights: Int, n: Int, d: Int, t: Int) raises -> Int:
    if weights != 0 and (nested.mask & MEMBER_CAN_SAMPLE_WEIGHT) == 0:
        raise Error("ValueError: " + nested.name + " does not support sample_weight. Sample weights are only used for "
                    + "the calibration itself.")
    var fit = member_new(nested.plan)
    try:
        fit.x = member_word_view(x, n, d)
        if y != 0:  # (0: a transformer, fitted on X alone)
            fit.y = member_word_view(y, n, t)
        if weights != 0:
            fit.weights = member_word_view(weights, n, 1)
        member_fit_own(nested.plan, fit)
        _ = member_call(nested.plan.member, MEMBER_OP_FIT, fit)
    except error:
        member_free(nested.plan, fit)
        raise error^
    return fit.state


def _fit_searched(slot: _Slot, x: Int, y: Int, weights: Int, n: Int, d: Int, t: Int) raises -> Int:
    """`_fit` of a clone every fit admits again (`NestedRegressorSlot.own`), for these rows and targets, as a selector's
    estimator is (ensemble/meta_admit_named.mojo `_estimator_fresh`). The holder's call holds the process lock: its mask
    says so (x_linear/linext_member.mojo `_linext_member`, causal/causal_member.mojo `_capabilities`)."""
    var labels = MetaAdmitFit()  # (a regressor's targets are encoded nowhere)
    var targets = member_word_view(y, n, t) if y != 0 else MemberMatrix()  # (a featurizer's: X alone)
    var fresh = _estimator_fresh(slot[].own, targets, 0, n, d, List[String](), List[SchemaValue](), slot[].owner, labels)
    var state = 0
    try:
        state = _fit(fresh, x, y, weights, n, d, t)
    except error:
        meta_nested_release(fresh)
        raise error^
    slot[].fitted.append(fresh^)
    slot[].states.append(state)
    return state


def _freed(slot: _Slot, state: Int) raises:
    """A fitted state freed, then the plan that made it."""
    var at = slot[].of(state)
    if at < 0:
        var free = member_call_of(slot[].nested[0].plan, state)
        member_free(slot[].nested[0].plan, free)
        return
    var made = slot[].fitted.pop(at)
    _ = slot[].states.pop(at)
    try:
        var free = member_call_of(made.plan, state)
        member_free(made.plan, free)
    finally:
        meta_nested_release(made)


def _predict(nested: MetaNested, state: Int, x: Int, n: Int, d: Int, t: Int, dst: Int) raises -> Int:
    """The clone's predictions at `dst` (core/nested_answer.mojo); answers the call's `crossed`."""
    return nested_answer_into(nested.plan, state, nested.name, MEMBER_OP_PREDICT, x, n, d, t, dst)


def _copied(nested: MetaNested, state: Int) raises -> Int:
    """`state`, which a fit of `nested` made, as a new state of the state table (a regressor's or a transformer's: no classes)."""
    return meta_fitted_clone_shaped(nested.index, nested.keys, nested.values, nested.plan, state, List[MemberLabels](), List[Int](), -1)


def _width(nested: MetaNested, state: Int) raises -> Int:
    var asked = member_call_of(nested.plan, state)
    return member_step_width(nested.plan, asked, MEMBER_OP_TRANSFORM)


def _transform(nested: MetaNested, state: Int, x: Int, n: Int, d: Int, k: Int, dst: Int) raises:
    var asked = member_call_of(nested.plan, state)
    if member_step_width(nested.plan, asked, MEMBER_OP_TRANSFORM) != k:
        raise Error("mojolearn: internal error (please report it): a nested transformer answers another width")
    var call = member_call_staged(nested.plan, state)
    call.x = member_word_view(x, n, d)
    if dst < 0:  # (lane w1197: the caller asked NESTED_FACT_SLOT_TRANSFORMS)
        call.dst = member_word_view(dst, n, k)
        _ = member_call(nested.plan.member, MEMBER_OP_TRANSFORM, call)
        return
    member_step_into(nested.plan, call, MEMBER_OP_TRANSFORM, n, k, member_step_dtype(asked), dst)


def nested_regressor_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The operations of core/nested_regressor.mojo (its words)."""
    try:
        if np < 1 or pp == 0 or ((operation == NESTED_REGRESSOR_FIT or operation == NESTED_REGRESSOR_PREDICT
                                  or operation == NESTED_REGRESSOR_TRANSFORM) and aa == 0):
            raise Error("mojolearn: internal error (please report it): a nested regressor call names its clone")
        var a = _IntP(unsafe_from_address=aa)
        var p = _IntP(unsafe_from_address=pp)
        var word = 0
        if operation == NESTED_REGRESSOR_OPEN:
            word = _open(p[unsafe_offset=0], p[unsafe_offset=1])
        elif operation == NESTED_REGRESSOR_CLOSE:
            var gone = _STORE.release(p[unsafe_offset=0])
            for u in range(len(gone.nested)):  # small-loop(the one clone)
                meta_nested_release(gone.nested[u])
            for u in range(len(gone.fitted)):  # small-loop(the plans of states its holder freed before: none)
                meta_nested_release(gone.fitted[u])
            member_state_free_made(gone.own)  # (0: nothing)
        else:
            var slot = _Slot(unsafe_from_address=_STORE.lookup(p[unsafe_offset=0]))
            if operation == NESTED_REGRESSOR_FACTS:
                word = _facts(slot[])
            elif operation == NESTED_REGRESSOR_FIT:
                if slot[].own != 0:
                    word = _fit_searched(slot, a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
                else:
                    word = _fit(slot[].nested[0], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
            elif operation == NESTED_REGRESSOR_PREDICT:
                var at = slot[].of(p[unsafe_offset=1])
                if at < 0:
                    word = _predict(slot[].nested[0], p[unsafe_offset=1], a[unsafe_offset=0], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=1])
                else:
                    word = _predict(slot[].fitted[at], p[unsafe_offset=1], a[unsafe_offset=0], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=1])
            elif operation == NESTED_REGRESSOR_FREE:
                _freed(slot, p[unsafe_offset=1])
            elif operation == NESTED_REGRESSOR_WIDTH:
                var at = slot[].of(p[unsafe_offset=1])
                if at < 0:
                    word = _width(slot[].nested[0], p[unsafe_offset=1])
                else:
                    word = _width(slot[].fitted[at], p[unsafe_offset=1])
            elif operation == NESTED_REGRESSOR_TRANSFORM:
                var at = slot[].of(p[unsafe_offset=1])
                if at < 0:
                    _transform(slot[].nested[0], p[unsafe_offset=1], a[unsafe_offset=0], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=1])
                else:
                    _transform(slot[].fitted[at], p[unsafe_offset=1], a[unsafe_offset=0], p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], a[unsafe_offset=1])
            elif operation == NESTED_REGRESSOR_COPY:
                var at = slot[].of(p[unsafe_offset=1])
                if at < 0:
                    word = _copied(slot[].nested[0], p[unsafe_offset=1])
                else:
                    word = _copied(slot[].fitted[at], p[unsafe_offset=1])
            else:
                raise Error("mojolearn: internal error (please report it): a nested regressor has no operation " + String(operation))
        if result:
            _IntP(unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
