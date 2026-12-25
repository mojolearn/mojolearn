# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PIPELINE KIND'S RUN (lane w25-pipeline, 2026-12-12; Andrew: "it should be in core no?"): scikit-learn's
Pipeline as a META member kind (core/meta_words.mojo META_PIPE_CLASSIFIER 17 / META_PIPE_REGRESSOR 18), its nested
members the steps that are not 'passthrough' / None, in step order, in the META state's own `plans` / `states` (so
the META machinery's export, import, restore walk, digest, archive, clone, `estimators_`-style results and nested
`step__param` get / set_params serve it unchanged: ensemble/ensemble_member.mojo calls these bodies, holds nothing
here). Imports no META member: plain functions over the nested plans, masks, states and the kind's words.

THE WORDS (the plan entry's settings words, `MetaPlanSlot.words`, written by ensemble/meta_admit_pipeline.mojo):
[0] the step count S (>= 1), then one word per step: the index of its nested plan, or PIPE_PASSTHROUGH (-1) for a
step given as 'passthrough' or None (scikit-learn treats both alike). The declared final step is step S - 1; the
LAST FITTED step is the last step that is not passthrough (-1: every step is passthrough).

FIT (`pipe_fit`, scikit-learn's `Pipeline.fit`: `_fit` then the final's fit): each fitted step in order is fitted on
the current block (the caller's X for the first one), with y as the step reads it (`_step_y`), its own construction
words (core/member_abi.mojo `member_fit_own`), and every step before the last fitted one sends the training rows
through its TRANSFORM (`_through`) into the next block. A step's float32 output is the next block as it is (no
copy); another dtype is rounded once to float32 (core/member_convert.mojo `member_convert`), the rounding the C
admission of the next estimator's X makes when the steps are run by hand, so the answer equals the steps run by
hand bit for bit. The blocks live in the META state until its next fit or FREE (a nested state may borrow its fit
block: THE LIFETIME RULE). A fit_output (fit_transform, fit_predict) is the last fitted step's own fit output into
the caller's dst (scikit-learn's `fit_transform` / `fit_predict` of the final step on the transformed rows).
PREDICT / PREDICT_PROBA / DECISION / SCORE / SCORE_SAMPLES / TRANSFORM (`pipe_call`): X through every fitted step
before the last fitted one (`_through`), then the last fitted step's own call into the caller's dst (transform), or
the declared final's (every other call; a passthrough final has none: refused in the ABI's words).
predict_log_proba: PREDICT_PROBA with MEMBER_FAMILY_QUERY and block PIPE_QUERY_LOG_PROBA, the final's probabilities
then their natural log in their own dtype by the product's identical log (checks/numerics.mojo `identical_log` /
`identical_log64`: the same bits on every vendor; scikit-learn's ClassifierMixin `predict_log_proba` is log of
predict_proba), row tasks on the host cores over the caller's host dst.
SCORE of a final step without a member SCORE: composed from its PREDICT (accuracy over the class codes for a
classifier, R^2 for a regressor, weighted when weights are given), as the core scores the class itself
(`meta_score_composed`, ONE BODY with THE RFE KIND's composed score).
INVERSE_TRANSFORM (`pipe_inverse`): the fitted steps in reverse, the first fitted step writing the caller's dst.

DATA STAYS WHERE IT IS: on the host column the only copy between steps is a non-float32 output's one rounding (the
next estimator's own admission). On a GPU route (lane w29-device-io, THE DEVICE HAND-OFF: core/member_abi.mojo,
core/member_device_io.mojo) a block between two steps is a HAND-OFF SLOT when the producing step writes its TRANSFORM
dst on the device (MEMBER_DEVICE_DST_TRANSFORM) and the consuming step reads its X there for every call the chain
makes of it (FIT and its TRANSFORM of the training rows; at a call its TRANSFORM, or the final's operation): the
block never visits the host. Otherwise the block is a host block, as on the host column, and every step that keeps
the chain on host views is NAMED at fit (`_host_step_notices`: one MEMBER_NOTICE_HOST_STEP fit notice per step and
operation, raised in that step's context), so the remaining host steps are visible, never silent. The slots of one
fit or call are the carrier's and are freed when it returns (a hand-off X is never kept by a FIT: a borrowing kind
is handed a host block). A slot holds the bytes the host block holds: the same bits as the steps run by hand.

PARALLEL: the steps are serial by nature (each reads its predecessor's output); each step's member runs its own work
on every core. Cost (AGENTS.md "Care"): per fit and per call, one OUTPUTS question and one block per transforming step
(the transform output itself) and nothing per row outside the members' kernels and the one rounding pass.
"""
# the product's identical log bodies (the same bits on every vendor; tools/identity_math_lint.py), never std math
from checks.numerics import identical_log, identical_log64
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_call_staged, member_call_options,
    member_new, member_free, member_outputs, member_output_dtype, member_outputs_of, member_fit_own, member_unsupported,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_DTYPE_UNSAID, MEMBER_FAMILY_QUERY,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_NOTICES, MEMBER_BORROWS_FIT,
    MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_IGNORES_Y,
)
from core.member_abi import member_said_sparse, MEMBER_OUTPUTS_SPARSE
from core.member_convert import member_convert
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_kinds import PREP_KIND_SC_POINTWISE
from core.member_notices import member_notices_take, member_notice_add, MEMBER_NOTICE_HOST_STEP
from core.member_device_io import (
    MemberHandoff, member_device_x, member_device_dst, member_is_handoff, member_handoff_new, member_handoff_route,
    member_handoff_routes_match, member_handoff_read_view, member_handoffs_free, member_word_view,
)
from core.host_parallel import host_parallelize
from core.native_unit_os_threads_run import native_unit_cores
from core.seam_metrics import seam_score_accuracy, seam_score_accuracy_weighted, seam_score_r2, seam_score_r2_weighted

comptime PIPE_STEPS = 0
comptime PIPE_HEAD = 1
comptime PIPE_PASSTHROUGH = -1
#: predict_log_proba of a Pipeline (core/schema/pipeline.json): PREDICT_PROBA with MEMBER_FAMILY_QUERY and this block
comptime PIPE_QUERY_LOG_PROBA = 1

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: A step that reads its target as numbers inside a classifier Pipeline: the META hands its steps the fit's class
#: codes, which are not the caller's labels (exact gap: the labels as given are not carried to the steps).
comptime PIPE_STEP_Y_CODES = (
    "NotImplementedError: mojolearn core: a Pipeline whose final step is a classifier hands its other steps the "
    "fit's class codes; a step that reads y as numbers (not as classes) is not served there yet: step "
)
comptime PIPE_STEP_Y_CLASSES = (
    "NotImplementedError: mojolearn core: a Pipeline whose final step is no classifier hands its steps y as "
    "numbers; a step that reads y as classes is not served there yet: step "
)


# ------------------------------------------------------------------ the words


@always_inline
def pipe_steps(words: List[Float64]) -> Int:
    """The step count S of a Pipeline's words (0 for words that hold none)."""
    return Int(words[PIPE_STEPS]) if len(words) > PIPE_STEPS else 0


@always_inline
def pipe_plan_at(words: List[Float64], s: Int) -> Int:
    """The nested plan index of step `s`, PIPE_PASSTHROUGH for 'passthrough' / None."""
    return Int(words[PIPE_HEAD + s])


def pipe_last_step(words: List[Float64]) -> Int:
    """The LAST FITTED step: the last step that is not passthrough (-1: none)."""
    var count = pipe_steps(words)
    var s = count - 1
    while s >= 0:  # small-loop(the steps, from the end: a handful)
        if pipe_plan_at(words, s) >= 0:
            return s
        s -= 1
    return -1


def pipe_first_step(words: List[Float64]) -> Int:
    """The FIRST fitted step (-1: none)."""
    for s in range(pipe_steps(words)):  # small-loop(the steps)
        if pipe_plan_at(words, s) >= 0:
            return s
    return -1


def pipe_final_plan(words: List[Float64]) -> Int:
    """The nested plan index of the declared final step (PIPE_PASSTHROUGH: a passthrough final)."""
    var count = pipe_steps(words)
    if count < 1:
        return PIPE_PASSTHROUGH
    return pipe_plan_at(words, count - 1)


def pipe_words_ok(words: List[Float64], plans: Int) -> Bool:
    """The words name S >= 1 steps, each a distinct plan index in order or a passthrough, every plan named once."""
    var count = pipe_steps(words)
    if count < 1 or len(words) != PIPE_HEAD + count:
        return False
    var next = 0
    for s in range(count):  # small-loop(the steps)
        var u = pipe_plan_at(words, s)
        if u == PIPE_PASSTHROUGH:
            continue
        if u != next:
            return False
        next += 1
    return next == plans


# ------------------------------------------------------------------ the capability mask


def pipe_mask(classifier: Bool, masks: List[Int], words: List[Float64]) -> Int:
    """The kind-exact capability mask of a Pipeline state (scikit-learn's `available_if` of each Pipeline method):
    fit always; predict / predict_proba / decision_function / score_samples / a 2-D y as the declared final step
    answers them; score when the final scores or predicts (a composed score); transform when the final transforms
    or is passthrough; inverse_transform when every fitted step has it; no sample weights (Pipeline.fit takes none,
    scikit-learn routes them by step name); MEMBER_IGNORES_Y when no step reads y; the GIL bits every step has."""
    # MEMBER_CAN_NOTICES always (lane w29-device-io): a fit on a GPU route names its host steps
    # (MEMBER_NOTICE_HOST_STEP), whichever steps carry notices of their own; one notices read per fitted Pipeline
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT | MEMBER_CAN_NOTICES
    if classifier:
        mask |= MEMBER_CAN_CLASSIFIER
    var final = pipe_final_plan(words)
    if final >= 0 and final < len(masks):
        var f = masks[final]
        mask |= f & (MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE
                     | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_MULTI_OUTPUT)
        if (f & MEMBER_CAN_PREDICT) != 0:
            mask |= MEMBER_CAN_SCORE
        if (f & MEMBER_CAN_TRANSFORM) != 0:
            mask |= MEMBER_CAN_TRANSFORM
    else:
        mask |= MEMBER_CAN_TRANSFORM  # a passthrough final: transform is the last fitted step's (or X itself)
    var inverse = True
    var ignores = True
    var free = True
    var either = True
    for u in range(len(masks)):  # driver-loop: over the fitted steps (one mask each)
        var m = masks[u]
        if (m & MEMBER_CAN_INVERSE_TRANSFORM) == 0:
            inverse = False
        if (m & MEMBER_IGNORES_Y) == 0:
            ignores = False
        if (m & MEMBER_GIL_FREE) == 0:
            free = False
        if (m & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) == 0:
            either = False
        if (m & MEMBER_CAN_NOTICES) != 0:
            mask |= MEMBER_CAN_NOTICES
    if inverse:
        mask |= MEMBER_CAN_INVERSE_TRANSFORM
    if ignores:
        mask |= MEMBER_IGNORES_Y
    if free:
        mask |= MEMBER_GIL_FREE
    elif either:
        mask |= MEMBER_GIL_DOOR
    return mask


# ------------------------------------------------------------------ FIT


struct PipeFit(Movable):
    """What one Pipeline fit made: the nested states by plan index (0: not fitted), the training blocks between the
    steps (float32, owned by the META state from the fit's end), the fit notices in fit order (owner plan index and
    words)."""
    var states: List[Int]
    var blocks: List[List[Float32]]
    var owner: List[Int]
    var notices: List[List[Float64]]
    # lane w28-compose: a classifier pipeline's label values by class code (empty: no step reads y as numbers), and
    # which of `blocks` holds the float32 targets made of them once per fit for such steps (`_step_y`; -1: none): a
    # block, so a step that borrows its fit y keeps it alive with the state, as its X blocks (THE LIFETIME RULE)
    var label_values: List[Float32]
    var label_block: Int

    def __init__(out self, plans: Int):
        self.states = List[Int](length=plans, fill=0)
        self.blocks = List[List[Float32]]()
        self.owner = List[Int]()
        self.notices = List[List[Float64]]()
        self.label_values = List[Float32]()
        self.label_block = -1


def pipe_free_states(plans: List[MemberPlan], mut states: List[Int]):
    """Every nested state of `states` freed (a failed fit's cleanup). Never raises."""
    for u in range(min(len(states), len(plans))):  # driver-loop: over the fitted steps (one release each)
        if states[u] != 0:
            var call = MemberCall(plans[u].route, states[u])
            member_free(plans[u], call)
        states[u] = 0


def pipe_fit_check(masks: List[Int], words: List[Float64], call: MemberCall, classifier: Bool) raises:
    """A Pipeline FIT's y and weights checks, in scikit-learn's words, before anything is fitted (CHECK FIRST): y's
    rows against X's; a classifier pipeline's y one column of class codes with its count; a regressor pipeline's y
    float32 (several columns only when the final step takes them); no y when a step reads one (check_X_y's words);
    no sample weights (Pipeline.fit takes none: scikit-learn routes them as stepname__sample_weight)."""
    if call.y.given() and call.y.rows != call.x.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(call.x.rows)
                    + ", " + String(call.y.rows) + "]")
    var reads_y = False
    for u in range(len(masks)):  # small-loop(the fitted steps)
        if (masks[u] & MEMBER_IGNORES_Y) == 0:
            reads_y = True
    if not call.y.given():
        if reads_y:
            raise Error("ValueError: estimator requires y to be passed, but the target y is None")
    elif classifier:
        if not call.y.dense_host(MEMBER_I32) or call.y.cols != 1:
            raise Error("TypeError: a Pipeline member reads y as one dense host column of int32 class codes")
        if call.classes < 1:
            raise Error("member ABI: a Pipeline member needs its class count at fit")
    else:
        var final = pipe_final_plan(words)
        var multi = final >= 0 and final < len(masks) and (masks[final] & MEMBER_CAN_MULTI_OUTPUT) != 0
        if not call.y.dense_host(MEMBER_F32) or (call.y.cols != 1 and not multi):
            raise Error("TypeError: a Pipeline member reads y as dense host float32 targets")
    if call.weights.given():
        raise Error("ValueError: Pipeline.fit does not accept the sample_weight parameter. You can pass parameters to "
                    + "specific steps of your pipeline using the stepname__parameter format, e.g. "
                    + "`Pipeline.fit(X, y, logisticregression__sample_weight=sample_weight)`.")


def _step_y(mask: Int, classifier: Bool, call: MemberCall, mut step: MemberCall, s: Int, mut out: PipeFit) raises:
    """The y step `s` is fitted on: none for a step whose fit reads no target; the fit's class codes with their count
    (classifier pipeline) or its float32 targets (any other), as scikit-learn hands every step the pipeline's y. A
    step of a classifier pipeline that reads y as numbers (lane w28-compose) gets the labels' VALUES, one float32 per
    row (`out.label_values` by class code, written by the fit-time admission; made once per fit into one of
    `out.blocks`, which the state keeps)."""
    if (mask & MEMBER_IGNORES_Y) != 0 or not call.y.given():
        return
    var step_classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
    if classifier and not step_classifier:
        if len(out.label_values) == 0 or not call.y.dense_host(MEMBER_I32):
            raise Error(String(PIPE_STEP_Y_CODES) + String(s))
        if out.label_block < 0:
            # each row's label value by its class code, row tasks across the host cores (was one serial pass over the
            # rows); a code outside the values flags its task and is refused after the tasks
            var n = call.y.rows
            var k = len(out.label_values)
            var targets = List[Float32](length=max(n, 1), fill=Float32(0.0))
            var tasks = max(1, min(n, native_unit_cores()))
            var per = (n + tasks - 1) // tasks
            var flags = List[UInt8](length=tasks, fill=UInt8(0))
            var codes_at = call.y.data
            var t_at = Int(targets.unsafe_ptr())
            var v_at = Int(out.label_values.unsafe_ptr())
            var f_at = Int(flags.unsafe_ptr())

            def _part(t: Int) {imm codes_at, imm t_at, imm v_at, imm f_at, imm k, imm n, imm per}:
                var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at)
                var dst = _F32P(unsafe_from_address=t_at)
                var values = _F32P(unsafe_from_address=v_at)
                for i in range(t * per, min(n, t * per + per)):
                    var c = Int(codes[i])
                    if c < 0 or c >= k:
                        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f_at)[t] = UInt8(1)
                    else:
                        dst[i] = values[c]

            host_parallelize(_part, tasks)
            for t in range(tasks):  # small-loop(the row tasks' flags)
                if flags[t] != UInt8(0):
                    raise Error("member ABI: a Pipeline's class code is outside its label values")
            _ = len(out.label_values)  # read by the tasks above
            out.blocks.append(targets^)
            out.label_block = len(out.blocks) - 1
        step.y = MemberMatrix(Int(out.blocks[out.label_block].unsafe_ptr()), call.y.rows, 1, MEMBER_F32)
        return
    if step_classifier and not classifier:
        raise Error(String(PIPE_STEP_Y_CLASSES) + String(s))
    step.y = call.y
    if classifier:
        step.classes = call.classes
        step.class_counts = call.class_counts


def _take_notices(plan: MemberPlan, state: Int, u: Int, mut out: PipeFit):
    """Step `u`'s fit notices, kept in fit order (raised by the PACK in that step's context). Never raises."""
    try:
        var words = List[Float64]()
        member_notices_take(plan, state, words)
        if len(words) > 0:
            out.owner.append(u)
            out.notices.append(words^)
    except:
        pass


def meta_through_block(plan: MemberPlan, mut t: MemberCall, operation: Int, n: Int, k: Int, dtype: Int,
                       mut block: List[Float32]) raises:
    """The staged call `t` (its x set) of a fitted member's `operation` (TRANSFORM / INVERSE_TRANSFORM) written as a
    new float32 block of n x k: a float32 output into the block itself; another dtype in its own type, rounded once
    (`member_convert`), as the next estimator's C admission rounds it. ONE BODY: the Pipeline's host blocks
    (`_through`) and TransformedTargetRegressor's targets (ensemble/meta_ttr_run.mojo `_through`)."""
    block = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
    if dtype == MEMBER_F32:
        t.dst = MemberMatrix(Int(block.unsafe_ptr()), n, k, MEMBER_F32)
        _ = member_call(plan.member, operation, t)
        return
    var wide = List[Int64](length=max(n * k, 1), fill=Int64(0))  # 8 bytes per element: any member dtype fits
    t.dst = MemberMatrix(Int(wide.unsafe_ptr()), n, k, dtype)
    _ = member_call(plan.member, operation, t)
    member_convert(Int(wide.unsafe_ptr()), dtype, k, Int(block.unsafe_ptr()), MEMBER_F32, n, k, False)
    _ = len(wide)  # written by the member and read by the rounding above


def _through(plan: MemberPlan, state: Int, mask: Int, operation: Int, x: MemberMatrix, device_out: Bool,
             mut blocks: List[List[Float32]], mut slots: List[MemberHandoff]) raises -> MemberMatrix:
    """`x` (a host float32 block, or a hand-off slot the step reads on the device) through the fitted step's
    TRANSFORM or INVERSE_TRANSFORM; answers the output as a view. With `device_out` (the caller planned the next step
    to read it on the device) and a step that writes this operation's float32 dst there, a hand-off slot appended to
    `slots` (the carrier's until it returns). Otherwise a new float32 block appended to `blocks`: a float32 output is
    written into the block itself; another dtype is written in its own type and rounded once (`member_convert`), as
    the next estimator's C admission rounds it. `mask` is the step's kind-exact mask."""
    var asked = member_call_of(plan, state)  # OUTPUTS reads NEW-word params (never the call-stage words)
    # (lane w696b: a step that kept no column says MEMBER_COLS_ZERO_WIDTH = -2; its block is n x 0, which the carrier
    # refuses for the next step in scikit-learn's words, `_no_column`)
    var k = max(member_outputs_of(plan, asked, operation), 0)
    var dtype = asked.out_dtype if asked.out_dtype != MEMBER_DTYPE_UNSAID else MEMBER_F32
    var n = x.rows
    var t = member_call_staged(plan, state)
    t.x = x
    var back = List[Float32]()
    if member_is_handoff(x) and not member_device_x(mask, operation):
        # THE FALLBACK (no plan makes it: a slot is handed only to a step that reads it on the device), counted
        back = List[Float32](length=max(n * x.cols, 1), fill=Float32(0.0))
        member_handoff_read_view(plan.route, x, Int(back.unsafe_ptr()))
        t.x = MemberMatrix(Int(back.unsafe_ptr()), n, x.cols)
    if device_out and dtype == MEMBER_F32 and member_device_dst(mask, operation):
        slots.append(member_handoff_new(plan.route, n, k))  # owned by the carrier before the call: freed on a raise
        t.dst = slots[len(slots) - 1].view()
        _ = member_call(plan.member, operation, t)
        _ = len(back)  # read by the call above
        return slots[len(slots) - 1].view()
    var block = List[Float32]()
    meta_through_block(plan, t, operation, n, k, dtype, block)
    _ = len(back)  # read by the call above
    var view = MemberMatrix(Int(block.unsafe_ptr()), n, k)
    blocks.append(block^)  # the List's words do not move with it
    return view


def _no_column(block: MemberMatrix, reader: MemberPlan) raises:
    """scikit-learn's refusal of a block of NO column by the step that reads it (check_array, utils/validation.py:
    ensure_min_features=1): a step before kept none (a feature selector, a MissingIndicator), and the member of the next
    one is never handed an n x 0 X (lane w696c: nothing refused it, whatever that member did with no column). A
    FunctionTransformer checks nothing (validate=False, preprocessing/_function_transformer.py) and reads it, as the
    count-data transforms of its member kind do. Two compares per step hand-over, outside every row loop."""
    if block.cols != 0 or block.rows <= 0:
        return
    if (reader.family == MEMBER_FAMILY_PREP and len(reader.params) > 0
            and reader.params[0] == Float64(PREP_KIND_SC_POINTWISE)):
        return
    raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(block.rows) + ", 0)) while a minimum of 1 "
                + "is required.")


def _next_step(words: List[Float64], s: Int) -> Int:
    """The next fitted step after step `s` (-1: none)."""
    for t in range(s + 1, pipe_steps(words)):  # small-loop(the steps)
        if pipe_plan_at(words, t) >= 0:
            return t
    return -1


def _pipe_on_device(plans: List[MemberPlan], words: List[Float64]) -> Bool:
    """Whether the chain may hand blocks on the device (THE DEVICE HAND-OFF): at least two fitted steps, every one on
    a GPU route of one image whose x_prep store is published. One store question (the first step's route) and two
    compares a step, once per fit or call."""
    var first = pipe_first_step(words)
    var last = pipe_last_step(words)
    if first < 0 or first == last:
        return False
    var route = plans[pipe_plan_at(words, first)].route
    if not member_handoff_route(route):
        return False
    for s in range(first + 1, last + 1):  # small-loop(the steps)
        var u = pipe_plan_at(words, s)
        if u >= 0 and not member_handoff_routes_match(route, plans[u].route):
            return False
    return True


def _final_operation(mask: Int, operation: Int) -> Int:
    """The operation the last fitted step runs on its input block for a Pipeline call `operation`: a SCORE of a step
    with no member SCORE is its PREDICT (`meta_score_composed`)."""
    if operation == MEMBER_OP_SCORE and (mask & MEMBER_CAN_SCORE) == 0:
        return MEMBER_OP_PREDICT
    return operation


def _host_step_notices(masks: List[Int], words: List[Float64], mut out: PipeFit):
    """THE HOST STEPS of a chain on a GPU route (module note): for every fitted step that is handed a block or hands
    one on and lacks the device form of that operation, one MEMBER_NOTICE_HOST_STEP notice [step, operation], owned by
    the step (raised in its context). The last fitted step is named for its predict (a predictor) or its transform (a
    transformer final) when it lacks the device X of it. Once per fit; nothing for a chain of one fitted step."""
    var first = pipe_first_step(words)
    var last = pipe_last_step(words)
    if first < 0 or first == last:
        return
    for s in range(first, last + 1):  # driver-loop: over the fitted steps (once per fit)
        var u = pipe_plan_at(words, s)
        if u < 0:
            continue
        var m = masks[u]
        var found = List[Float64]()
        if s > first and not member_device_x(m, MEMBER_OP_FIT):
            member_notice_add(found, MEMBER_NOTICE_HOST_STEP, Float64(s), Float64(MEMBER_OP_FIT))
        if s < last:
            if not member_device_dst(m, MEMBER_OP_TRANSFORM) or (s > first and not member_device_x(m, MEMBER_OP_TRANSFORM)):
                member_notice_add(found, MEMBER_NOTICE_HOST_STEP, Float64(s), Float64(MEMBER_OP_TRANSFORM))
        elif (m & MEMBER_CAN_PREDICT) != 0:
            if not member_device_x(m, MEMBER_OP_PREDICT):
                member_notice_add(found, MEMBER_NOTICE_HOST_STEP, Float64(s), Float64(MEMBER_OP_PREDICT))
        elif (m & MEMBER_CAN_TRANSFORM) != 0 and not member_device_x(m, MEMBER_OP_TRANSFORM):
            member_notice_add(found, MEMBER_NOTICE_HOST_STEP, Float64(s), Float64(MEMBER_OP_TRANSFORM))
        if len(found) > 0:
            out.owner.append(u)
            out.notices.append(found^)


def pipe_x_into(x: MemberMatrix, mut dst: MemberMatrix) raises:
    """transform(X) of a Pipeline whose every step is passthrough: X itself in the caller's dst dtype (one
    conversion pass, `member_convert`)."""
    if not dst.given() or dst.rows != x.rows or dst.cols != x.cols:
        raise Error("TypeError: a Pipeline member writes transform as dense host rows of X's " + String(x.cols)
                    + " columns")
    member_convert(x.data, MEMBER_F32, x.cols, dst.data, dst.dtype, x.rows, x.cols, False)


def pipe_fit(plans: List[MemberPlan], masks: List[Int], words: List[Float64], mut call: MemberCall, classifier: Bool,
             mut out: PipeFit) raises:
    """Pipeline.fit (module note, FIT) over the caller's dense host float32 X (`call.x`) and y as the checks admitted
    it. `out.states` holds each fitted step's state; on a raise every state made is freed and nothing is kept."""
    var count = pipe_steps(words)
    var last = pipe_last_step(words)
    var cur = MemberMatrix(call.x.data, call.x.rows, call.x.cols)
    # THE DEVICE HAND-OFF (module note): the training blocks between GPU steps are slots, freed when the fit returns
    var device = _pipe_on_device(plans, words)
    var slots = List[MemberHandoff]()
    try:
        for s in range(count):  # driver-loop: over the steps in order (serial by nature: each reads its predecessor)
            var u = pipe_plan_at(words, s)
            if u < 0:
                continue
            ref plan = plans[u]
            var fit = member_new(plan)
            out.states[u] = fit.state
            fit.x = cur
            _step_y(masks[u], classifier, call, fit, s, out)
            member_fit_own(plan, fit)
            var tail = s == last
            if tail and call.fit_output != 0 and (s == count - 1 or call.fit_output == MEMBER_OP_TRANSFORM):
                # fit_transform / fit_predict: the last fitted step's own fit output into the caller's dst
                fit.fit_output = call.fit_output
                fit.dst = call.dst
            _ = member_call(plan.member, MEMBER_OP_FIT, fit)
            _take_notices(plan, fit.state, u, out)
            if tail:
                if fit.fit_output != 0:
                    call.out_cols = fit.out_cols
                break
            # the next fitted step reads this block at its FIT and (unless it is the last) its TRANSFORM
            var v = pipe_plan_at(words, _next_step(words, s))
            var to_device = device and member_device_x(masks[v], MEMBER_OP_FIT) and (
                _next_step(words, s) == last or member_device_x(masks[v], MEMBER_OP_TRANSFORM))
            cur = _through(plan, fit.state, masks[u], MEMBER_OP_TRANSFORM, cur, to_device, out.blocks, slots)
            _no_column(cur, plans[v])
        if last < 0 and call.fit_output == MEMBER_OP_TRANSFORM:
            pipe_x_into(call.x, call.dst)
            call.out_cols = call.x.cols
        if device:
            _host_step_notices(masks, words, out)
    except error:
        _ = member_handoffs_free(slots)
        pipe_free_states(plans, out.states)
        out.blocks = List[List[Float32]]()
        raise error^
    # every step that read a slot has returned (no FIT keeps a hand-off X: `member_device_x`)
    var failure = member_handoffs_free(slots)
    if failure.byte_length() > 0:
        pipe_free_states(plans, out.states)
        out.blocks = List[List[Float32]]()
        raise Error("RuntimeError: a Pipeline member's device hand-off slot was not freed: " + failure)


# ------------------------------------------------------------------ the calls


def meta_score_composed(plan: MemberPlan, state: Int, x: Int, n: Int, k: Int, classifier: Bool, classes: Int,
                        call: MemberCall, name: String) raises -> Float64:
    """The score of a fitted estimator whose member has no SCORE, composed from its PREDICT on the n x k float32 rows
    at `x`: accuracy over the caller's int32 class codes (a classifier) or R^2 over its float32 targets (a
    regressor), weighted when the call gives sample_weight, as the core scores the class itself
    (core/member_host_door.mojo `_score_composed`). ONE BODY: THE RFE KIND (its kept columns) and THE PIPELINE KIND
    (its transformed rows) call it. One predict and one metric pass per call."""
    return meta_score_composed(plan, state, member_word_view(x, n, k), classifier, classes, call, name)


def meta_score_composed(plan: MemberPlan, state: Int, x: MemberMatrix, classifier: Bool, classes: Int,
                        call: MemberCall, name: String) raises -> Float64:
    """`meta_score_composed` over the rows of the view `x` (a host block, or a hand-off slot the estimator reads on
    the device: THE DEVICE HAND-OFF, the Pipeline's last block)."""
    var n = x.rows
    var y = call.y
    # a regressor's y may hold several targets (a MEMBER_CAN_MULTI_OUTPUT final: its predict writes n x t, scored as
    # scikit-learn's uniform-average R^2); a classifier's is one column of codes (its fit admitted no other)
    var t = max(y.cols, 1)
    if not y.dense_host(MEMBER_I32 if classifier else MEMBER_F32) or y.rows != n or (classifier and t != 1):
        raise Error("TypeError: " + name + " member scores y as " + (
            String("one dense host column of int32 class codes") if classifier
            else String("dense host float32 targets")) + " of the call's rows")
    var weighted = call.weights.rows > 0
    if weighted and not call.weights.dense_host(MEMBER_F32):
        raise Error("TypeError: " + name + " member reads sample_weight as one dense host float32 column")
    var predict = member_call_staged(plan, state)  # its call-stage option words (lane nested-meta)
    predict.x = x
    if classifier:
        var codes = List[Int32](length=max(n, 1), fill=Int32(0))
        predict.dst = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
        var value: Float64
        if weighted:
            value = seam_score_accuracy_weighted(y.data, Int(codes.unsafe_ptr()), n, classes, call.weights.data)
        else:
            value = seam_score_accuracy(y.data, Int(codes.unsafe_ptr()), n)
        _ = len(codes)  # read by the metric above
        return value
    # n x t predictions (was n x 1 whatever y's width: a multi-output final wrote past the block)
    var pred = List[Float32](length=max(n * t, 1), fill=Float32(0.0))
    predict.dst = MemberMatrix(Int(pred.unsafe_ptr()), n, t, MEMBER_F32)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
    var r2: Float64
    if weighted or t > 1:
        # one body for weights and several targets (ensemble/meta_ttr_run.mojo `ttr_score` reads the same; 0: none)
        r2 = seam_score_r2_weighted(y.data, Int(pred.unsafe_ptr()), n, t, call.weights.data if weighted else 0)
    else:
        r2 = seam_score_r2(y.data, Int(pred.unsafe_ptr()), n)
    _ = len(pred)  # read by the metric above
    return r2


def meta_log_in_place(dst: MemberMatrix) raises:
    """The natural log of every element of the caller's dense host float64 or float32 dst, in its own dtype (row tasks
    across the host cores): predict_log_proba from predict_proba."""
    var n = dst.rows
    var k = dst.cols
    if n * k <= 0:
        return
    if dst.dtype != MEMBER_F64 and dst.dtype != MEMBER_F32:
        raise Error("TypeError: a meta-estimator member writes predict_log_proba as float64 or float32 rows")
    var wide = dst.dtype == MEMBER_F64
    var data = dst.data
    var tasks = max(1, min(n, native_unit_cores()))
    var per = (n + tasks - 1) // tasks

    def _part(t: Int) {imm data, imm wide, imm n, imm k, imm per}:
        var first = t * per
        var last = min(n, first + per)
        for i in range(first * k, last * k):
            if wide:
                var p = _F64P(unsafe_from_address=data)
                p[i] = identical_log64(p[i])
            else:
                var q = _F32P(unsafe_from_address=data)
                q[i] = identical_log(q[i])

    host_parallelize(_part, tasks)


def meta_log_proba_own(plan: MemberPlan, mut inner: MemberCall, flags: Int) raises -> Bool:
    """THE FINAL ESTIMATOR'S OWN predict_log_proba (lane w695b): when the nested `plan` carries its class's own method
    (core/member_abi.mojo MemberPlan.log_proba_op, set at the META's admission: ensemble/meta_admit.mojo
    `_nested_log_proba`), `inner` (its state, x and dst set by the caller) is made that method's call (its family
    query and block on the caller's `flags`, the plan's call-stage option words) and CALLED here; True: the dst holds
    the answer and the caller takes no log. False: `inner` untouched and nothing called; the caller asks
    predict_proba and takes `meta_log_in_place` (a class without its own method, or one whose dtype cannot fill the
    dst). scikit-learn's RFE, Pipeline and searches call `estimator_.predict_log_proba`, which a discriminant or
    naive Bayes class answers in the log domain (finite where its probability rounds to 0; the log of predict_proba
    answered -inf there). THE DST'S DTYPE: the caller sized it by predict_proba, which an image with float64
    probabilities (NB_ROUTE_PROBA64) writes as float64 while the class's log method writes float32: the method then
    answers into its own float32 rows and each word is widened into the dst (exact; row tasks across the host
    cores). A few integer compares once per predict_log_proba call of a META, and that one n x k pass in place of
    the log pass; nothing for any other call."""
    if plan.log_proba_op < 0 or plan.log_proba_query < 0:
        return False
    var same = plan.log_proba_dtype == inner.dst.dtype
    if not same and not (plan.log_proba_dtype == MEMBER_F32 and inner.dst.dense_host(MEMBER_F64)):
        return False
    inner.flags = flags | MEMBER_FAMILY_QUERY
    inner.block = plan.log_proba_query
    member_call_options(plan, inner)
    if same:
        _ = member_call(plan.member, plan.log_proba_op, inner)
        return True
    var wide = inner.dst
    var n = wide.rows
    var k = wide.cols
    var narrow = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
    var src = Int(narrow.unsafe_ptr())
    inner.dst = MemberMatrix(src, n, k, MEMBER_F32)
    _ = member_call(plan.member, plan.log_proba_op, inner)
    inner.dst = wide
    var data = wide.data
    var tasks = max(1, min(n, native_unit_cores()))
    var per = (n + tasks - 1) // tasks

    def _widen(t: Int) {imm src, imm data, imm n, imm k, imm per}:
        var from32 = _F32P(unsafe_from_address=src)
        var to64 = _F64P(unsafe_from_address=data)
        for i in range(t * per * k, min(n, (t + 1) * per) * k):
            to64[i] = Float64(from32[i])

    if n * k > 0:
        host_parallelize(_widen, tasks)
    _ = len(narrow)  # read through `src` by the call and the tasks above
    return True


def pipe_call(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64], mut call: MemberCall,
              operation: Int, classifier: Bool, classes: Int, name: String) raises:
    """predict / predict_proba / decision_function / score / score_samples / transform of a fitted Pipeline (module
    note): X through every fitted step before the last fitted one, then that step's own call (transform) or the
    declared final's (every other). The caller's dst, y, weights and flags are the last call's."""
    var count = pipe_steps(words)
    var last = pipe_last_step(words)
    var final = pipe_final_plan(words)
    if operation != MEMBER_OP_TRANSFORM and final < 0:
        member_unsupported(name, operation)  # a passthrough final step answers transform only
    if call.row_index.rows > 0 or call.column_index.rows > 0:
        raise Error("TypeError: a Pipeline member reads whole host views (no row or column index)")
    if not call.x.dense_host(MEMBER_F32):
        raise Error("TypeError: a Pipeline member reads X as a dense host float32 view")
    # the caller's rows, or the slot a prediction was handed (lane w833), which the first fitted step reads
    var cur = member_word_view(call.x.data, call.x.rows, call.x.cols)
    if last < 0:
        pipe_x_into(call.x, call.dst)  # every step passthrough: transform(X) is X
        call.out_cols = call.x.cols
        return
    var blocks = List[List[Float32]]()
    # THE DEVICE HAND-OFF (module note): the blocks between GPU steps are slots, freed when the call returns
    var device = _pipe_on_device(plans, words)
    var slots = List[MemberHandoff]()
    var u = pipe_plan_at(words, last)
    var final_op = _final_operation(masks[u], operation)
    var own_log = False  # the final step answered its own predict_log_proba (lane w695b): no log is taken below
    var log_proba = (operation == MEMBER_OP_PREDICT_PROBA and (call.flags & MEMBER_FAMILY_QUERY) != 0
                     and call.block == PIPE_QUERY_LOG_PROBA)
    # the final step's class has its own predict_log_proba: its block is a host block, which that method reads (lane
    # w702a: a chain of GPU steps took the log of predict_proba instead, -inf where the CPU column's answer is finite).
    # Two compares per predict_log_proba call
    var own_ask = log_proba and plans[u].log_proba_op >= 0 and plans[u].log_proba_query >= 0
    try:
        for s in range(last):  # driver-loop: over the steps before the last fitted one (serial by nature)
            var w = pipe_plan_at(words, s)
            if w < 0:
                continue
            # the next fitted step reads this block at its TRANSFORM, or (the last) at the call's operation
            var t = _next_step(words, s)
            var to_device = (device and not (own_ask and t == last)
                             and member_device_x(masks[pipe_plan_at(words, t)],
                                                 MEMBER_OP_TRANSFORM if t < last else final_op))
            cur = _through(plans[w], states[w], masks[w], MEMBER_OP_TRANSFORM, cur, to_device, blocks, slots)
            _no_column(cur, plans[pipe_plan_at(words, t)])
        ref plan = plans[u]
        if final_op != operation:
            call.value = meta_score_composed(plan, states[u], cur, classifier, classes, call, "a Pipeline")
        else:
            var inner = member_call_of(plan, states[u])
            inner.x = cur
            inner.y = call.y
            inner.weights = call.weights
            inner.dst = call.dst
            # lane w695b: the final step's own predict_log_proba where its class has one (`meta_log_proba_own`), on the
            # host block planned above, on every column
            own_log = own_ask and meta_log_proba_own(plan, inner, call.flags)
            if not own_log:
                inner.flags = (call.flags & ~MEMBER_FAMILY_QUERY) if log_proba else call.flags
                member_call_options(plan, inner)  # the step's call-stage option words, after the flags (lane nested-meta)
                _ = member_call(plan.member, operation, inner)
            call.value = inner.value
            call.out_cols = inner.out_cols
    except error:
        _ = member_handoffs_free(slots)
        raise error^
    _ = len(blocks)  # read through the calls above
    var failure = member_handoffs_free(slots)  # every call that read a slot has returned
    if failure.byte_length() > 0:
        raise Error("RuntimeError: a Pipeline member's device hand-off slot was not freed: " + failure)
    if log_proba and not own_log:
        meta_log_in_place(call.dst)


def pipe_inverse(plans: List[MemberPlan], states: List[Int], words: List[Float64], mut call: MemberCall) raises:
    """Pipeline.inverse_transform: the fitted steps in reverse order (scikit-learn's `reversed(self._iter())`), each
    one's INVERSE_TRANSFORM, the first fitted step writing the caller's dst in its own dtype; X itself when every step
    is passthrough."""
    if not call.x.dense_host(MEMBER_F32):
        raise Error("TypeError: a Pipeline member reads X as a dense host float32 view")
    var first = pipe_first_step(words)
    if first < 0:
        pipe_x_into(call.x, call.dst)
        call.out_cols = call.x.cols
        return
    var cur = MemberMatrix(call.x.data, call.x.rows, call.x.cols)
    var blocks = List[List[Float32]]()
    # inverse_transform has no device form in the member interface (no MEMBER_DEVICE_* bit): host blocks only
    var slots = List[MemberHandoff]()
    var s = pipe_steps(words) - 1
    while s > first:  # driver-loop: over the fitted steps after the first, in reverse (serial by nature)
        var u = pipe_plan_at(words, s)
        if u >= 0:
            cur = _through(plans[u], states[u], 0, MEMBER_OP_INVERSE_TRANSFORM, cur, False, blocks, slots)
        s -= 1
    var u = pipe_plan_at(words, first)
    var inner = member_call_staged(plans[u], states[u])
    inner.x = cur
    inner.dst = call.dst
    _ = member_call(plans[u].member, MEMBER_OP_INVERSE_TRANSFORM, inner)
    _ = len(blocks)  # read through the call above
    call.out_cols = inner.out_cols


# ------------------------------------------------------------------ OUTPUTS


def pipe_outputs_fitted(plans: List[MemberPlan], states: List[Int], words: List[Float64], features: Int,
                        mut call: MemberCall, classes: Int, name: String) raises:
    """OUTPUTS of a fitted Pipeline: transform the last fitted step's (X's width when every step is passthrough,
    float32), inverse_transform the first fitted step's, every other call the declared final's."""
    var asked = call.flags
    var target = pipe_final_plan(words)
    if asked == MEMBER_OP_TRANSFORM:
        var last = pipe_last_step(words)
        target = pipe_plan_at(words, last) if last >= 0 else PIPE_PASSTHROUGH
    elif asked == MEMBER_OP_INVERSE_TRANSFORM:
        var first = pipe_first_step(words)
        target = pipe_plan_at(words, first) if first >= 0 else PIPE_PASSTHROUGH
    elif target < 0:
        member_unsupported(name, asked)
    if target < 0:
        call.out_cols = features
        call.out_dtype = MEMBER_F32
        call.classes = classes
        return
    var inner = member_call_of(plans[target], states[target])
    call.out_cols = member_outputs_of(plans[target], inner, asked)
    call.out_dtype = inner.out_dtype
    call.classes = classes
    if asked == MEMBER_OP_TRANSFORM and member_said_sparse(plans[target], inner):
        call.dst.dtype |= MEMBER_OUTPUTS_SPARSE  # the last step's transform is a sparse matrix, so the Pipeline's is


def pipe_outputs_plan(plans: List[MemberPlan], words: List[Float64], mut call: MemberCall, classes: Int,
                      name: String) raises:
    """OUTPUTS of a Pipeline before its fit (a caller sizing a fit_transform / fit_predict dst, or a search sizing its
    candidates' responses): the width chained through each transforming step's plan (`member_outputs` over the
    caller's X width; a step that cannot say it before a fit refuses in its own words), then the asked call of the
    last fitted step (transform) or of the declared final (every other)."""
    var asked = call.flags
    if asked == MEMBER_OP_INVERSE_TRANSFORM:
        raise Error("NotFittedError: this " + name + " member's inverse_transform columns follow its fit: fit it first")
    var last = pipe_last_step(words)
    var target_step = last if asked == MEMBER_OP_TRANSFORM else pipe_steps(words) - 1
    if asked != MEMBER_OP_TRANSFORM and pipe_final_plan(words) < 0:
        member_unsupported(name, asked)
    var width = max(call.x.cols, 1)
    for s in range(max(target_step, 0)):  # small-loop(the steps before the asked one, once per sizing)
        var u = pipe_plan_at(words, s)
        if u >= 0:
            width = member_outputs(plans[u], MEMBER_OP_TRANSFORM, width, 1)
            if width <= 0:
                # (lane w696c: a step that keeps no column, SelectKBest(k=0): the zero-width word went into the next
                # step's sizing as its feature count. The fit refuses the n x 0 block or fits it (`_no_column`); its
                # answer's width is read then: core/member_present_entry.mojo `_WIDTH_AFTER_FIT`)
                raise Error("NotFittedError: this " + name + " member's output width is known after its fit")
    if target_step < 0:
        call.out_cols = width
        call.out_dtype = MEMBER_F32
        call.classes = classes
        return
    var u = pipe_plan_at(words, target_step)
    var plan = plans[u].copy()
    plan.classes = classes if (plan.member.can(MEMBER_CAN_CLASSIFIER) and classes > 0) else plan.classes
    call.out_cols = member_outputs(plan, asked, width, max(call.y.cols, 1))
    call.out_dtype = member_output_dtype(plan, asked, width, max(call.y.cols, 1), MEMBER_DTYPE_UNSAID)
    call.classes = classes
