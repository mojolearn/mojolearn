# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of AdaBoostClassifier (SAMME) and AdaBoostRegressor (AdaBoost.R2) `fit`
over a tree member (lane mf-ada, 2026-11-23; every tree base lane mf-ada2,
2026-11-23). No Python import: `tools/python_free_dirs.sh` covers this
directory.

The door's UNPACK (bindings/trees_public_boost_door.mojo `ada_fit`) reads the
estimator, the labels or targets, the starting weights, the base tree's
configuration (`ForestConfig`, ONCE per fit; the rounds differ only in the
member seed, slot `ADA_SEED_SLOT`), the image's forest entry and capability
bits, the data session it opened, the class_weight rows and the predict route
words into `AdaFitPlan`. `ada_fit_run` runs every round on typed values and
returns the kept rounds' export handles with their weights and errors
(`AdaFitResult`); the door's PACK builds one member per kept round, in round
order, from those handles (`forest_export_handle`) and the three lists.

Three routes, the ones the door ran before:
  device rounds (XF_CAP_ADA): XF_ADA_OPEN once (the weights, labels or targets
      and class_weight rows stay on the session's device), then per round
      XF_FIT_ADA_ROUND, which fits the member, predicts, steps and rescales
      there; only the step's four words come back.
  host rounds: per round the weights times n as float32 (`xt_scale_to_f32`),
      times the class_weight rows (the label weights multiply) for a
      classifier; the member fit on the session (XF_FIT_SESSION) or, without
      one, on the column-major X (XF_FIT); its predict of the training X on the
      member's own route (`ForestState`: sequential walk, strict or resident
      snapshot); the SAMME or R2 step (`xt_samme_step` / `xt_r2_step`), the
      early stops and the rescale (`xt_scale`). The regressor draws its rows
      from the weights (`xt_weighted_sample`) and fits them on the session
      (or, without one, on their column-major gather: the same fit body).
  member rounds (`member_route`, lane mf-ada2): every other tree base
      (RandomForest*, ExtraTrees*, a DecisionTree* with splitter='random'
      (its inner one-tree ExtraTrees forest) or a regression criterion the
      session does not fit; a RandomForest* with oob_score=True too, lane
      mf-oob3: its member computes the out-of-bag outputs in every fit,
      parameter word 11, and the door's PACK writes them). Each round's member is a NEW state of the
      base's native member (core/forest_member_run.mojo through
      core/member_abi.mojo; the door admits the base ONCE,
      `forest_member_admit_common` with the caller's class rows), differing
      from the first only in its seed words: the classifier fits the
      row-major X with the round's float32 weights times the class_weight
      rows (one correctly rounded product per row, the multiply the forest
      door's `trees_weighted_rows` ran), the regressor its drawn rows'
      row-major gather and targets, after the deviance criteria's target
      check of those targets (`forest_target_check`, the forest door's
      words). The member's own predict of the training X (its route: the
      estimator's predict rule) feeds the step. The kept states go to the
      door's PACK (`forest_member_pack_common`), the fit notices of every
      fitted round with them (`member_notices_take`).
  THE UNIT ROUNDS (`unit_rounds`), the member rounds of a base that is no
      tree: scikit-learn boosts any estimator. The caller admits one unit a
      round into a member set (each with its own seed and construction words,
      core/member_set_run.mojo) over this fit's X and targets; a round
      rewrites the weights (summing to one) or the drawn rows the units read
      and fits its unit by the set's own turn, so a member that reads a row
      index or the y as given takes them as it does in every other
      composition. The base's class_weight and target checks are its own.
  THE ROUNDS IN SLOTS (lane w1177; `plan.there()`): X, the targets and the
      boosting weights lie in device slots (words below 0). The device rounds
      open their state on those; the member and the unit rounds run the same
      programs as above with a slot in the place of each host array
      (`_fit_there`, `_step_there`): the weights are rescaled and stepped
      where they lie, a regressor's drawn rows and targets gathered there,
      the member's predictions left there. Only a step's four words come
      home, and the bits are the host arrays' runs'. A member that leaves no
      predictions there, or takes its weights on the host (lane w1196), costs
      a round that one array's crossing, counted (`_answered_home`,
      `_weights_home`).

THE GIL (lane mf-ada2): the door RELEASES it around the WHOLE RUN, every
round. Nothing here touches Python: the forest entry is marked GIL-free
(`entry_ref_gil_free`, the door), so the data session operations and the
fits and walks run bare (the session registries have their own lock words,
core/forest_entry.mojo), the glue and the label weights driver never touch
the GIL, and the forest member is `MEMBER_GIL_FREE`.

Serial by nature: each round's weights are the previous round's rescaled
weights, so round j + 1 cannot start before round j's step. The parallelism
is inside each launch (the image's fit and predict, the glue kernels).
"""
from std.memory import bitcast
from core.entry_table import EntryRef
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.host_finite_scan import host_all_finite_f32
# lane nested-meta: a nested estimator's own words
# THE UNIT ROUNDS
from core.abi.abi_core import (
    MemberPlan, MemberMatrix, member_new, member_call, member_call_of, member_free, member_own, member_outputs_of,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
)
from core.abi.abi_layouts import MEMBER_X_F_ORDER
from core.abi.abi_nested import member_call_staged, member_fit_own
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_convert import member_convert
from core.io.io_core import member_handoff_free, member_word_view, member_x_word  # lane w1132b: X in a slot
from core.fold_x_word import fold_x_slot
from core.member_codes_there import member_codes_leave, member_codes_there  # lane w1177: THE ROUNDS IN SLOTS
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT
from core.io.io_core import MemberHandoff, member_handoff_put, member_handoff_read_view
from core.io.io_words import (
    member_handoff_class_weight_rows, member_handoff_weight_marks, HANDED_W_NEGATIVE, HANDED_W_NONFINITE,
    HANDED_W_POSITIVE, HANDED_W_ZERO,
)
from core.io.io_core import member_handoff_new
from core.member_predict_dst import MemberLeft
from core.member_set_run import member_set_turn, member_slot_drawn
from core.member_notices import member_notice_add, member_notices_take
from core.member_notice_code_boost_overflow import MEMBER_NOTICE_BOOST_OVERFLOW
from ensemble.forest_calls import (
    xf_ada_open, xf_fit_ada_round, xf_fit_session, xf_export_sizes, xf_export_into, xf_export_release, xf_predict,
    xf_resident_prepare, xf_resident_predict, xf_resident_labels, xf_strict_prepare, xf_strict_predict,
    xf_snapshot_release,
)
from ensemble.forest_fit_request import ForestFitArgs, XF_RESIDENT_RELEASE, XF_STRICT_RELEASE
from ensemble.forest_member_run import _argmax_rows
from core.label_weights_native_api import LabelWeightsDriver, LabelWeightsRequest, LABEL_WEIGHTS_MULTIPLY
from ensemble.forest_config_run import (
    ForestConfig, forest_request, forest_target_need, forest_target_check, FOREST_TARGET_ANY, FOREST_TARGET_POISSON,
)
from ensemble.forest_predict_run import (
    ForestState, forest_labels_route, FOREST_ROUTE_SEQUENTIAL, FOREST_ROUTE_STRICT,
)
from xtrees.glue_calls import (
    gather_view_f32, xt_gather_f32, xt_r2_step, xt_samme_step, xt_scale, xt_scale_to_f32, xt_transpose_f32, xt_weighted_sample,
)
from xtrees.trees_forest_run import ForestFit, forest_fit_core, forest_export_counts
from xtrees.trees_boost_run import _sub_seed
# lane untangle3 (2026-12-09): the seed words, the plan and result structs, the release helpers and the extreme, SPLIT
# out unchanged into the leaf the META member and the AdaBoost admission name (xtrees/trees_ada_plan.mojo)
from xtrees.trees_ada_plan import (
    ADA_SEED_SLOT, ADA_MEMBER_SEED_WORD, AdaFitPlan, AdaFitResult, ada_release_handles, ada_release_members,
    _extreme,
)

#: The step's status words (`xt_samme_step` / `xt_r2_step` / XF_FIT_ADA_ROUND)
#: (0.0: go on; 1.0: a perfect member, stop after keeping it; 2.0: worse than
#: random, stop without it)
comptime ADA_STEP_PERFECT = 1.0
comptime ADA_STEP_WORSE = 2.0


def _release_one(plan: AdaFitPlan, handle: Int):
    """One round's export handle or member state back (non-raising)."""
    if handle == 0:
        return
    if plan.member_route:
        try:
            var call = member_call_of(plan.member_plan, handle)
            member_free(plan.member_plan, call)
        except:
            pass
        return
    try:
        xf_export_release(plan.forest, handle)
    except:
        pass


def _member_seed(mut plan: AdaFitPlan, index: Int):
    """The round's member seed in the member plan's seed slot words (an
    exact nonnegative int: both readings, no flag; `_member_like`)."""
    var s = _sub_seed(plan.seed, index)
    plan.member_plan.params[ADA_MEMBER_SEED_WORD] = bitcast[DType.float64](Int64(s))
    plan.member_plan.params[ADA_MEMBER_SEED_WORD + 1] = Float64(s)
    plan.member_plan.params[ADA_MEMBER_SEED_WORD + 2] = 0.0


def _member_fit(mut plan: AdaFitPlan, index: Int, x: Int, y: Int, weights: Int, f_order: Bool) raises -> Int:
    """One round's member: a new state of the admitted base with the
    round's seed, fitted on the float32 X at `x` (n x d; row-major, or the
    caller's column-major copy with `f_order`: MEMBER_X_F_ORDER), the
    class codes or targets at `y` and the float32 row weights at `weights`
    (0: none); its state handle (the caller frees it)."""
    _member_seed(plan, index)
    var call = member_new(plan.member_plan)
    try:
        call.x = member_word_view(x, plan.n, plan.d)  # (host rows, or the slot a word below 0 names: lane w1132b)
        if f_order:
            call.flags |= MEMBER_X_F_ORDER  # x is the caller's column-major copy (plan.xcm), made once per fit
        # (the targets and the weights too: host words, or the slots of THE ROUNDS IN SLOTS, lane w1177)
        call.y = member_word_view(y, plan.n, 1)
        if plan.classifier:
            call.y.dtype = MEMBER_I32
            call.classes = plan.k
            if weights != 0:
                call.weights = member_word_view(weights, plan.n, 1)
        # lane nested-meta (P3 a / a3): the base's own fit option words, flags and lent words (the words AdaBoost
        # serves itself are zeroed at construction: ensemble/meta_admit.mojo `meta_nested_carry`); one body, inlined
        # (lane w904): one length test and two compares per round for a base without
        member_fit_own(plan.member_plan, call)
        _ = member_call(plan.member_plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan.member_plan, call)
        raise error^
    return call.state


def _unit_fit(mut plan: AdaFitPlan, index: Int) raises -> Int:
    """THE UNIT ROUNDS (module docstring): round `index`'s member, fitted as its own unit of `plan.units`; its state (the
    caller frees it), which owns whatever it reads of the round's rows and weights, since the next round rewrites them."""
    if plan.classifier:
        # weights that sum to one, as scikit-learn hands them: an estimator whose penalty stands against the summed loss
        # (a LogisticRegression's or an SVC's C) would answer otherwise to the trees' weights of mean one
        _ = xt_scale_to_f32(plan.glue, plan.weights, Int(plan.round_weights.unsafe_ptr()), plan.n, 1.0)
    else:
        _ = xt_weighted_sample(plan.glue, plan.weights, Int(plan.round_rows.unsafe_ptr()), plan.n, plan.n, plan.seed, index)
    member_set_turn(plan.units, index)
    return _unit_taken(plan, index)


def _unit_taken(mut plan: AdaFitPlan, index: Int) raises -> Int:
    """The state of round `index`'s unit, just fitted, out of the set and owning what it reads; its refusal raised."""
    if plan.units.failed[index] != UInt8(0):
        raise Error(plan.units.errors[index].copy())
    var state = plan.units.states[index]
    plan.units.states[index] = 0
    try:
        member_own(plan.units.plans[index], state)
    except error:
        _release_one(plan, state)
        raise error^
    plan.units.part_free(index)
    return state


def _unit_predict(plan: AdaFitPlan, index: Int, state: Int, dst: Int, mut wide: List[Int64]) raises:
    """`_member_predict` of a unit round: the member answers in its own type, converted once where that is not the step's."""
    ref unit = plan.units.plans[index]
    var asked = member_call_of(unit, state)
    _ = member_outputs_of(unit, asked, MEMBER_OP_PREDICT)
    var own = MEMBER_I32 if plan.classifier else MEMBER_F32
    var call = member_call_staged(unit, state)
    call.x = member_word_view(plan.x, plan.n, plan.d)
    if asked.out_dtype != (MEMBER_I64 if plan.classifier else MEMBER_F64):
        call.dst = MemberMatrix(dst, plan.n, 1, own)
        _ = member_call(unit.member, MEMBER_OP_PREDICT, call)
        return
    if len(wide) == 0:
        wide = List[Int64](length=max(plan.n, 1), fill=Int64(0))  # 8 bytes a row, kept for the later rounds
    call.dst = MemberMatrix(Int(wide.unsafe_ptr()), plan.n, 1, asked.out_dtype)
    _ = member_call(unit.member, MEMBER_OP_PREDICT, call)
    member_convert(Int(wide.unsafe_ptr()), asked.out_dtype, 1, dst, own, plan.n, 1, False)


def _member_predict(plan: AdaFitPlan, index: Int, state: Int, dst: Int, mut wide: List[Int64]) raises:
    """The round's member predicts the training X on its own route: int32
    codes (classifier) or float32 values at `dst`."""
    if plan.unit_rounds:
        _unit_predict(plan, index, state, dst, wide)
        return
    var call = member_call_staged(plan.member_plan, state)  # its call-stage option words (lane nested-meta P3 a2)
    call.x = member_word_view(plan.x, plan.n, plan.d)
    call.dst = MemberMatrix(dst, plan.n, 1, MEMBER_I32 if plan.classifier else MEMBER_F32)
    _ = member_call(plan.member_plan.member, MEMBER_OP_PREDICT, call)


def _target_check(plan: AdaFitPlan, y: Int, rows: Int) raises:
    """The deviance criteria's check of the round's drawn targets, as the
    forest door's `_target_check` ran it on each member's y: finite, the
    smallest and, for Poisson when that passed, the largest value."""
    if plan.target_need == FOREST_TARGET_ANY:
        return
    var finite = host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y), rows)
    var lowest = 0.0
    var highest = 1.0
    if finite and rows > 0:
        lowest = _extreme(y, rows, False)
        if plan.target_need == FOREST_TARGET_POISSON and not lowest < 0.0:
            highest = _extreme(y, rows, True)
    forest_target_check(plan.config, finite, lowest, highest)


def _target_check_there(plan: AdaFitPlan) raises:
    """`_target_check` of the round's drawn targets in their slot: what the check reads of them (a value that is not finite,
    one below 0, a 0, one above 0) is asked there in one pass, whose flags come home."""
    if plan.target_need == FOREST_TARGET_ANY:
        return
    var marks = member_handoff_weight_marks(plan.member_plan.route, member_word_view(plan.slot_y, plan.n, 1))
    var lowest = Float64(-1.0) if (marks & HANDED_W_NEGATIVE) != 0 else (0.0 if (marks & HANDED_W_ZERO) != 0 else 1.0)
    forest_target_check(plan.config, (marks & HANDED_W_NONFINITE) == 0, lowest,
                        1.0 if (marks & HANDED_W_POSITIVE) != 0 else 0.0)


def _weights_home(plan: AdaFitPlan, word: Int) raises -> Int:
    """The round's float32 weights of the slot `word` names, home in `plan.round_weights` for a member whose fit reads them on
    the host (lane w1196; one crossing a round, counted, where the whole round's arrays crossed before): their address."""
    var at = Int(plan.round_weights.unsafe_ptr())
    member_handoff_read_view(plan.member_plan.route, member_word_view(word, plan.n, 1), at)
    return at


def _fit_there(mut plan: AdaFitPlan, index: Int) raises -> Int:
    """THE ROUNDS IN SLOTS (module docstring), one round's member: the weights, or the drawn rows and their targets, written
    in the fit's own slots by the programs of the host rounds, then the member's fit on them; its state."""
    var n = plan.n
    var x = plan.x  # locals: `plan` is passed mutably beside them
    var codes = plan.codes
    if plan.classifier:
        var at = plan.slot_weights
        _ = xt_scale_to_f32(plan.glue, plan.weights, at, n, Float64(1) if plan.unit_rounds else Float64(n))
        if not plan.unit_rounds:
            var weighed = MemberLeft(MemberHandoff())
            if len(plan.class_words) > 0:
                weighed.slot = member_handoff_class_weight_rows(plan.member_plan.route, member_word_view(codes, n, 1),
                                                                plan.class_words, fold_x_slot(at))
                at = member_x_word(weighed.slot.view())
            if plan.weights_home:
                at = _weights_home(plan, at)
            var state = _member_fit(plan, index, x, codes, at, False)
            _ = weighed.slot.given()  # read by the fit above
            return state
        if plan.weights_home:
            _ = _weights_home(plan, at)  # (each unit was admitted over those words)
    else:
        _ = xt_weighted_sample(plan.glue, plan.weights, plan.slot_rows, n, n, plan.seed, index)
        var columns = Int(plan.columns.unsafe_ptr())
        _ = xt_gather_f32(plan.glue, plan.y, plan.slot_rows, columns, plan.slot_y, n, 1, n, 1)
        _ = xt_gather_f32(plan.glue, x, plan.slot_rows, columns, plan.slot_x, n, plan.d, n, plan.d)
        _ = len(plan.columns)  # read by the gathers above
        if not plan.unit_rounds:
            _target_check_there(plan)
            var drawn = plan.slot_x
            var targets = plan.slot_y
            return _member_fit(plan, index, drawn, targets, 0, False)
    member_set_turn(plan.units, index)
    return _unit_taken(plan, index)


def _answered_home(plan: AdaFitPlan, member: MemberPlan, index: Int, state: Int, mut wide: List[Int64]) raises -> MemberHandoff:
    """The round's predictions by a member that leaves none in a slot (lane w1196): host words of the step's type, as the
    host rounds ask them, put in a slot the caller frees; one upload a round, counted. Before, such a base kept every array
    of the rounds on the host: the weights, the targets and the predictions went up at each step, and the weights came back."""
    var words = List[Int32](length=max(plan.n, 1), fill=Int32(0))  # (int32 codes, or float32 values: four bytes a row)
    _member_predict(plan, index, state, Int(words.unsafe_ptr()), wide)
    var up = member_handoff_put(member.route, Int(words.unsafe_ptr()), plan.n, 1)
    _ = len(words)  # written and read through its address above
    return up^


def _step_there(plan: AdaFitPlan, member: MemberPlan, index: Int, state: Int, stats: Int, last: Int,
                mut wide: List[Int64]) raises:
    """That round's predictions of the training X by its fitted `member`, in a slot, and its step over them, the targets and
    the weights where those lie (`xt_samme_step`, `xt_r2_step`): the step's four words come home."""
    var call = member_call_staged(member, state)  # its call-stage option words
    call.x = member_word_view(plan.x, plan.n, plan.d)
    var asked = member_call_of(member, state)
    var mask = member_call(member.member, MEMBER_OP_CAPABILITIES, asked)  # one question of the round's new state
    if plan.classifier:
        var said = MemberLeft(MemberHandoff())
        if member_codes_leave(mask):
            said.slot = member_codes_there(member, call, plan.n, plan.k, mask)
        else:
            said.slot = _answered_home(plan, member, index, state, wide)
        _ = xt_samme_step(plan.glue, plan.weights, member_x_word(said.slot.view()), plan.codes, stats, plan.n, plan.k,
                          plan.rate, last, plan.tree_base)
        _ = said.slot.given()  # read by the step above
        return
    var values = MemberLeft(MemberHandoff())
    if (mask & MEMBER_DEVICE_DST_PREDICT) != 0:
        values.slot = member_handoff_new(member.route, plan.n, 1)
        call.dst = values.slot.view()
        _ = member_call(member.member, MEMBER_OP_PREDICT, call)
    else:
        values.slot = _answered_home(plan, member, index, state, wide)
    _ = xt_r2_step(plan.glue, plan.weights, member_x_word(values.slot.view()), plan.y, stats, plan.n, plan.loss, plan.rate,
                   last, plan.tree_base)
    _ = values.slot.given()  # read by the step above


def _seed_slot(mut plan: AdaFitPlan, index: Int):
    """The round's member seed in the configuration's seed slot (an exact
    nonnegative int: both readings, no flag), as `_member_like` gives the
    round's member its own `random_state`."""
    var s = _sub_seed(plan.seed, index)
    plan.config.ints[ADA_SEED_SLOT] = s
    plan.config.floats[ADA_SEED_SLOT] = Float64(s)
    plan.config.bad[ADA_SEED_SLOT] = UInt8(0)


def _round_request(mut plan: AdaFitPlan, index: Int, rows: Int, x: Int, y: Int, weights: Int) raises -> ForestFitArgs:
    """The round's typed request: the configuration read once, the round's
    seed, the data slots and addresses."""
    _seed_slot(plan, index)
    var classes = plan.k if plan.classifier else 0
    return forest_request(plan.config, plan.forest, rows, plan.d, classes, x, y,
                          ForestFit(plan.classifier, weights=weights), False)


def _predict_train(plan: AdaFitPlan, handle: Int, dst: Int) raises:
    """The round's member predicts the training X (row-major) on its own
    route (the estimator's `ForestState` rule): int32 class codes at `dst`
    for a classifier (the resident fused labels where served, else the
    first-max argmax of the votes), float32 values for a regressor. The model
    is the round's export, copied out of the image for the walk and dropped
    after it; the handle stays owned for the PACK."""
    var sizes = xf_export_sizes(plan.forest, handle)
    var counts = forest_export_counts(sizes)
    var offsets = List[Int32](length=counts[0], fill=0)
    var colid = List[Int32](length=counts[1], fill=0)
    var quesval = List[Float32](length=counts[2], fill=0.0)
    var left = List[Int32](length=counts[3], fill=0)
    var leaves = List[Float32](length=counts[4], fill=0.0)
    var model: List[Int] = [Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()), Int(quesval.unsafe_ptr()),
                            Int(left.unsafe_ptr()), Int(leaves.unsafe_ptr())]
    xf_export_into(plan.forest, sizes, model)
    var trees = sizes.trees
    var outputs = sizes.outputs
    var state = ForestState(plan.forest, 0, plan.caps, plan.fast, plan.groves, plan.d, trees, outputs)
    var n = plan.n
    var votes = List[Float32]()
    var target = dst
    var labels = plan.classifier and forest_labels_route(state)
    if plan.classifier and not labels:
        votes = List[Float32](length=n * outputs, fill=0.0)
        target = Int(votes.unsafe_ptr())
    var wrote = 0
    if state.route == FOREST_ROUTE_SEQUENTIAL:
        wrote = xf_predict(plan.forest, model, plan.x, target, n, plan.d, trees, outputs, not plan.classifier)
    else:
        var release_op = XF_STRICT_RELEASE if state.route == FOREST_ROUTE_STRICT else XF_RESIDENT_RELEASE
        var snapshot = 0
        if state.route == FOREST_ROUTE_STRICT:
            snapshot = xf_strict_prepare(plan.forest, model, plan.d, trees, outputs)
        else:
            snapshot = xf_resident_prepare(plan.forest, model, plan.d, trees, outputs, state.ordered)
        try:
            if labels:
                wrote = xf_resident_labels(plan.forest, snapshot, plan.x, target, n, plan.d, outputs)
            elif state.route == FOREST_ROUTE_STRICT:
                wrote = xf_strict_predict(plan.forest, snapshot, plan.x, target, n, plan.d, outputs)
            else:
                wrote = xf_resident_predict(plan.forest, snapshot, plan.x, target, n, plan.d, outputs)
        finally:
            xf_snapshot_release(plan.forest, release_op, snapshot)
    _ = len(model)
    _ = len(offsets)  # the walk and the snapshot above read the five arrays through `model`
    _ = len(colid)
    _ = len(quesval)
    _ = len(left)
    _ = len(leaves)
    if wrote != n:
        raise Error("RuntimeError: forest prediction wrote " + String(wrote) + " of " + String(n) + " rows")
    if plan.classifier and not labels:
        _argmax_rows(target, dst, n, outputs)
    _ = len(votes)  # the argmax above read the votes through `target`


# Removed 2026-11-24 (lane w3-fix-h): `_export_notice`, the per-round export-size
# read of a DecisionTree round's notice word. A DecisionTree* (splitter='best')
# fit has no bootstrap and no max_samples, so its only notice was the n_bins
# clamp, which is no longer raised (ensemble/rf_notices.mojo); these rounds
# have no notices.


def _keep(mut result: AdaFitResult, handle: Int, alpha: Float64, error: Float64):
    result.handles.append(handle)
    result.alphas.append(alpha)
    result.errors.append(error)


def _round_fit(mut plan: AdaFitPlan, index: Int, rows: List[Int32], yr: List[Float32], w32: List[Float32],
               wt: List[Float32], mut xg: List[Float32], xc: List[Float32], all_cols: List[Int32], stats: Int,
               mut launched: Bool) raises -> Int:
    """One round's member fit (device round, session fit or the plain fit);
    returns its export handle. A device round also wrote the step at
    `stats`."""
    var n = plan.n
    var last = 1 if index == plan.rounds - 1 else 0
    if plan.device_rounds:
        var request = _round_request(plan, index, n, 0, 0, 0)
        if not plan.classifier:
            if request.criterion != plan.squared:
                raise Error("a forest data session fits squared_error members")
            request.round_seed = plan.seed
            request.round = index
            request.loss = plan.loss
        request.session = plan.session
        request.stats = stats
        request.rate = plan.rate
        request.last = last
        return xf_fit_ada_round(plan.forest, plan.classifier, request)
    if plan.classifier:
        var w_addr = Int(w32.unsafe_ptr())
        if plan.class_rows != 0:
            w_addr = Int(wt.unsafe_ptr())
        var xcm = plan.xcm  # locals: `plan` is passed mutably beside them
        var codes = plan.codes
        var request = _round_request(plan, index, n, xcm, codes, w_addr)
        if plan.session > 0:
            request.session = plan.session
            var handle = xf_fit_session(plan.forest, True, request)
            _ = len(w32)  # the fit above read the weights through their address
            _ = len(wt)
            return handle
        launched = True
        var handle = forest_fit_core(plan.forest, True, False, request, False)
        _ = len(w32)
        _ = len(wt)
        return handle
    if plan.session > 0:
        # The regressor's session fit on the drawn rows of the session's X.
        var request = _round_request(plan, index, n, Int(rows.unsafe_ptr()), Int(yr.unsafe_ptr()), 0)
        if request.criterion != plan.squared:
            raise Error("a forest data session fits squared_error members")
        request.session = plan.session
        var handle = xf_fit_session(plan.forest, False, request)
        _ = len(rows)  # the fit above read the row ids and targets through their addresses
        _ = len(yr)
        return handle
    # Without a session (an image without XF_CAP_SESSION, a Mojo check): the
    # drawn rows gathered (`gather_view_f32`) and laid out column-major
    # (`xt_transpose_f32`), the bytes a host session's row gather writes
    # (ensemble/mojolearn_rf_host_impl.mojo `rf_host_session_rows_x`), then the
    # plain unweighted column-major fit, the body the session fit runs.
    gather_view_f32(plan.glue, plan.x, n, plan.d, Span(rows), n, Span(all_cols), plan.d, xg)
    _ = xt_transpose_f32(plan.glue, Int(xg.unsafe_ptr()), Int(xc.unsafe_ptr()), n, plan.d)
    var request = _round_request(plan, index, n, Int(xc.unsafe_ptr()), Int(yr.unsafe_ptr()), 0)
    if request.criterion != plan.squared:
        raise Error("a forest data session fits squared_error members")
    launched = True
    var handle = forest_fit_core(plan.forest, False, False, request, False)
    _ = len(xg)  # the transpose and the fit above read these words through their addresses
    _ = len(xc)
    _ = len(yr)
    return handle


def ada_fit_run(mut plan: AdaFitPlan) raises -> AdaFitResult:
    """`ada_fit_into` in a result of its own."""
    var result = AdaFitResult()
    ada_fit_into(plan, result)
    return result^


def ada_fit_into(mut plan: AdaFitPlan, mut result: AdaFitResult) raises:
    """The boosting rounds of one AdaBoost fit (see the module docstring), into the caller's new `result`.
    Refuses a classifier whose first member is worse than random in the
    estimator's words. On a refusal every owned handle (or member state) is
    released, and `result.notices` holds the warnings of the rounds up to the one that refused, its own included."""
    result.members = plan.member_route
    var n = plan.n
    var stats = List[Float64](length=4, fill=0.0)
    var stats_addr = Int(stats.unsafe_ptr())
    var sp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=stats_addr)
    var w32 = List[Float32]()
    var wt = List[Float32]()
    var pred_codes = List[Int32]()
    var pred_values = List[Float32]()
    var rows = List[Int32]()
    var yr = List[Float32]()
    var col0 = List[Int32](length=1, fill=0)
    var xg = List[Float32]()
    var xc = List[Float32]()
    var all_cols = List[Int32]()
    var wide = List[Int64]()  # a unit round's predictions in their own type (`_unit_predict`); empty for every other fit
    var there = plan.there() and not plan.device_rounds  # THE ROUNDS IN SLOTS: no host word of a row
    if plan.unit_rounds and not there:
        if plan.classifier:
            pred_codes = List[Int32](length=max(n, 1), fill=0)
        else:
            pred_values = List[Float32](length=max(n, 1), fill=0.0)
    elif not plan.device_rounds and not there:
        w32 = List[Float32](length=max(n, 1), fill=0.0)
        if plan.classifier:
            pred_codes = List[Int32](length=max(n, 1), fill=0)
            if plan.class_rows != 0:
                wt = List[Float32](length=max(n, 1), fill=0.0)
        else:
            pred_values = List[Float32](length=max(n, 1), fill=0.0)
            rows = List[Int32](length=max(n, 1), fill=0)
            yr = List[Float32](length=max(n, 1), fill=0.0)
            if (plan.session == 0 or plan.member_route) and plan.x >= 0:  # (a slot's rows are gathered in a slot)
                xg = List[Float32](length=max(n * plan.d, 1), fill=0.0)
                if not plan.member_route:
                    xc = List[Float32](length=max(n * plan.d, 1), fill=0.0)
                all_cols = List[Int32](length=max(plan.d, 1), fill=0)
                for c in range(plan.d):  # small-loop(the d column ids of the gather, once per fit)
                    all_cols[c] = Int32(c)
    var handle = 0
    try:
        if plan.device_rounds:
            xf_ada_open(plan.forest, plan.session, plan.weights, plan.codes if plan.classifier else plan.y,
                        plan.class_rows if plan.classifier else 0, n, plan.k if plan.classifier else 0)
        # The fit loop clock (lane alm-left, 2026-11-24): read once after the
        # round scratch and the device rounds' open, immediately before the
        # first round, and once after the last. Every round ends on the host
        # read of its four step words (`sp[0]`), which waits on the round's
        # device work, so no sync is added. `ran` is one register store per
        # round (no lookup, allocation, sync or clock read inside the loop).
        # Measurement only: no bit changes.
        var loop_start = fit_loop_start()
        var ran = 0
        for it in range(plan.rounds):  # driver-loop: over the boosting rounds (serial: each round's weights are the last round's)
            ran = it + 1
            var last = 1 if it == plan.rounds - 1 else 0
            if not plan.device_rounds and not plan.unit_rounds and not there:
                if plan.classifier:
                    _ = xt_scale_to_f32(plan.glue, plan.weights, Int(w32.unsafe_ptr()), n, Float64(n))
                    if plan.class_rows != 0:
                        _ = plan.multiply.value().run(LABEL_WEIGHTS_MULTIPLY, LabelWeightsRequest(
                            Int(w32.unsafe_ptr()), plan.class_rows, Int(wt.unsafe_ptr()), n, 0))
                else:
                    _ = xt_weighted_sample(plan.glue, plan.weights, Int(rows.unsafe_ptr()), n, n, plan.seed, it)
                    gather_view_f32(plan.glue, plan.y, n, 1, Span(rows), n, Span(col0), 1, yr)
            if there:
                handle = _fit_there(plan, it)
                member_notices_take(plan.member_plan, handle, result.notices)
                if plan.unit_rounds:
                    _step_there(plan, plan.units.plans[it], it, handle, stats_addr, last, wide)
                else:
                    _step_there(plan, plan.member_plan, it, handle, stats_addr, last, wide)
            elif plan.member_route:
                if plan.unit_rounds:
                    handle = _unit_fit(plan, it)
                elif plan.classifier:
                    var w_addr = Int(wt.unsafe_ptr()) if plan.class_rows != 0 else Int(w32.unsafe_ptr())
                    var f_order = plan.xcm != 0  # the column-major X made once per fit (core/ensemble_member.mojo)
                    var x_addr = plan.xcm if f_order else plan.x  # locals: `plan` is passed mutably beside them
                    var codes_addr = plan.codes
                    handle = _member_fit(plan, it, x_addr, codes_addr, w_addr, f_order)
                elif plan.x < 0:
                    # (lane w1132b) the drawn rows of an X in a hand-off slot, gathered on the device into the round's slot
                    _target_check(plan, Int(yr.unsafe_ptr()), n)
                    var drawn = member_slot_drawn(plan.member_plan.route, plan.x, n, plan.d, Int(rows.unsafe_ptr()), n, 0, 0,
                                                  False)
                    try:
                        handle = _member_fit(plan, it, member_x_word(drawn.view()), Int(yr.unsafe_ptr()), 0, False)
                    finally:
                        member_handoff_free(drawn)
                else:
                    # the drawn rows' row-major gather (the forest door's
                    # `_gather`), checked and fitted unweighted
                    gather_view_f32(plan.glue, plan.x, n, plan.d, Span(rows), n, Span(all_cols), plan.d, xg)
                    _target_check(plan, Int(yr.unsafe_ptr()), n)
                    handle = _member_fit(plan, it, Int(xg.unsafe_ptr()), Int(yr.unsafe_ptr()), 0, False)
                member_notices_take(plan.member_plan, handle, result.notices)
                if plan.classifier:
                    _member_predict(plan, it, handle, Int(pred_codes.unsafe_ptr()), wide)
                    _ = xt_samme_step(plan.glue, plan.weights, Int(pred_codes.unsafe_ptr()), plan.codes, stats_addr,
                                      n, plan.k, plan.rate, last, plan.tree_base)
                else:
                    _member_predict(plan, it, handle, Int(pred_values.unsafe_ptr()), wide)
                    _ = xt_r2_step(plan.glue, plan.weights, Int(pred_values.unsafe_ptr()), plan.y, stats_addr,
                                   n, plan.loss, plan.rate, last, plan.tree_base)
            else:
                var launched = False
                handle = _round_fit(plan, it, rows, yr, w32, wt, xg, xc, all_cols, stats_addr, launched)
                if launched:
                    result.launched = True
            if not plan.device_rounds and not plan.member_route:
                if plan.classifier:
                    _predict_train(plan, handle, Int(pred_codes.unsafe_ptr()))
                    _ = xt_samme_step(plan.glue, plan.weights, Int(pred_codes.unsafe_ptr()), plan.codes, stats_addr,
                                      n, plan.k, plan.rate, last, plan.tree_base)
                else:
                    _predict_train(plan, handle, Int(pred_values.unsafe_ptr()))
                    _ = xt_r2_step(plan.glue, plan.weights, Int(pred_values.unsafe_ptr()), plan.y, stats_addr,
                                   n, plan.loss, plan.rate, last, plan.tree_base)
            var status = sp[unsafe_offset=0]
            var total = sp[unsafe_offset=3]
            if status == ADA_STEP_WORSE:
                if len(result.handles) == 0:
                    if plan.classifier:
                        raise Error("BaseClassifier in AdaBoostClassifier ensemble is worse than random,"
                                    + " ensemble can not be fit.")
                    # AdaBoost.R2 keeps its first member with weight 0 and, its loss not recorded, the error 1.
                    _keep(result, handle, 0.0, 1.0)
                    handle = 0
                    break
                _release_one(plan, handle)
                handle = 0
                break
            _keep(result, handle, sp[unsafe_offset=1], sp[unsafe_offset=2])
            handle = 0
            if status == ADA_STEP_PERFECT or not total > 0:
                break
            if total - total != 0.0:  # (infinite: the rounds stop, with scikit-learn's warning)
                member_notice_add(result.notices, MEMBER_NOTICE_BOOST_OVERFLOW, Float64(it))
                break
            # A device round rescaled its resident weights by the total.
            if not plan.device_rounds and it < plan.rounds - 1:
                _ = xt_scale(plan.glue, plan.weights, n, total, True)
        result.loop = fit_loop_stop(loop_start, ran)
    except error:
        _release_one(plan, handle)
        for u in range(len(plan.units.notices)):  # small-loop(the rounds' units: only one that refused kept its warnings)
            result.notices.extend(plan.units.notices[u].copy())
        if plan.member_route:
            ada_release_members(plan.member_plan, result.handles)
        else:
            ada_release_handles(plan.forest, result.handles)
        raise error^
    _ = len(stats)  # every step above wrote its four words through `stats_addr`
    _ = len(w32)
    _ = len(wt)
    _ = len(pred_codes)
    _ = len(pred_values)
    _ = len(rows)
    _ = len(yr)
    _ = len(xg)
    _ = len(xc)
