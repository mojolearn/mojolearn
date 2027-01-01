# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRANSFORMED-TARGET KIND'S RUN (lane w25-pipeline, 2026-12-12): scikit-learn's TransformedTargetRegressor
(core/meta_words.mojo META_TTR 21). Its nested members: the regressor (plan 0) and, when given, the target transformer
(plan 1), in the META state's own `plans` / `states` (export, import, clone, digest and `regressor__param` get /
set_params are the META machinery's). Imports no META member.

THE WORDS: [0] 1.0 when a transformer is given (else the identity: scikit-learn's FunctionTransformer() with no
func), [1] check_inverse (read by the admission; module note below).

FIT (`ttr_fit`, scikit-learn's `TransformedTargetRegressor.fit`): y (float32, one column per target) as the
transformer's X (`_fit_transformer`: y reshaped to a column), its transform of y rounded once to float32 (the
regressor's C admission of its y), then the regressor fitted on X and that y (sample weights handed to it, as
`fit_params`). The transformed y lives in the META state until its next fit or FREE (the regressor may borrow it).
PREDICT (`ttr_predict`): the regressor's predict, then the transformer's inverse_transform of it (rounded once to
float32 first: the transformer's C admission of its X), written in the transformer's own dtype; the identity: the
regressor's predict as it is. SCORE: R^2 of that predict (RegressorMixin.score), weighted when weights are given.
check_inverse (lane w28-compose): after the transformer's fit, every max(1, n // 10)-th target row through its
transform and inverse_transform, not np.allclose to the rows: scikit-learn's UserWarning as the fit notice
MEMBER_NOTICE_TTR_INVERSE (`_not_inverse`), in the transformer's context. func / inverse_func (Python callables) are
refused by the admission (no Python runs in the core): give a transformer.

PARALLEL: the two fits are serial by nature (the regressor reads the transformer's output); each member's own work
runs on every core. Cost: one block of the targets per fit, one of the predictions per predict.
"""
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free, member_outputs,
    member_output_dtype, member_outputs_of, member_unsupported, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_SCORE, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_NOTICES,
    MEMBER_BORROWS_FIT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR,
)
from core.abi.abi_nested import member_call_staged, member_fit_own
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_finite import member_x_told
from core.member_convert import member_convert
from core.io.io_core import (
    MemberHandoff, member_handoff_new, member_handoff_put, member_handoff_routes_match, member_handoffs_free,
    member_is_handoff, member_word_view, member_x_word,
)
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_inspection import member_handoff_part
from core.io.io_columns import member_handoff_rows
# lane w1143: the targets, their transform and a prediction through the transformer in hand-off slots
from core.abi.abi_residency import (
    MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_DST_PREDICT,
)
from core.member_families import MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_SCALER, MEMBER_FAMILY_XDECOMP
from core.member_predict_dst import MemberLeft
from checks.numerics import identical_mul64
from core.member_notices import member_notice_add, MEMBER_NOTICE_TTR_INVERSE  # lane w28-compose: check_inverse
from core.seam_metrics import seam_score_r2_weighted
# ONE BODY: a member's width, its output as a float32 block, its fit notices
from core.member_chain import (
    member_step_block, member_step_dtype, member_step_notices, member_step_through, member_step_width, member_steps_refused,
)

comptime TTR_TRANSFORMER = 0
comptime TTR_CHECK_INVERSE = 1
comptime TTR_WORDS = 2


def ttr_words_ok(words: List[Float64], plans: Int) -> Bool:
    """Two words; one plan (the regressor) or two (and the transformer) as word 0 says."""
    if len(words) != TTR_WORDS:
        return False
    return plans == (2 if words[TTR_TRANSFORMER] != 0.0 else 1)


def ttr_mask(masks: List[Int]) -> Int:
    """The kind-exact mask: fit, predict, score (R^2 of its predict), export and import; sample weights and a 2-D y
    when the regressor takes them; the GIL bits both members have."""
    # (lane w28-compose: MEMBER_CAN_NOTICES always: its own check_inverse warning, `_not_inverse`)
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                | MEMBER_BORROWS_FIT | MEMBER_CAN_NOTICES)
    if len(masks) == 0:
        return mask
    # several target columns when the regressor takes them (`ttr_score`: the uniform-average R^2)
    mask |= masks[0] & (MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_MULTI_OUTPUT)
    var free = True
    var either = True
    for u in range(len(masks)):  # small-loop(the regressor and the transformer)
        if (masks[u] & MEMBER_GIL_FREE) == 0:
            free = False
        if (masks[u] & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) == 0:
            either = False
        if (masks[u] & MEMBER_CAN_NOTICES) != 0:
            mask |= MEMBER_CAN_NOTICES
    if free:
        mask |= MEMBER_GIL_FREE
    elif either:
        mask |= MEMBER_GIL_DOOR
    return mask


struct TtrFit(Movable):
    """One fit's states (regressor, then transformer), the float32 transformed targets and the fit notices."""
    var states: List[Int]
    var targets: List[Float32]
    var owner: List[Int]
    var notices: List[List[Float64]]

    def __init__(out self, plans: Int):
        self.states = List[Int](length=plans, fill=0)
        self.targets = List[Float32]()
        self.owner = List[Int]()
        self.notices = List[List[Float64]]()


def _through(plan: MemberPlan, state: Int, operation: Int, x: Int, n: Int, d: Int, mut block: List[Float32]) raises -> Int:
    """`x` (n x d float32) through the fitted transformer's TRANSFORM / INVERSE_TRANSFORM into a float32 `block` (a
    non-float32 output rounded once); answers its width."""
    var asked = member_call_of(plan, state)
    # (lane w696c: scikit-learn's next check_array refuses the n x 0 targets of a transformer that keeps no column, in
    # these words. One compare per call)
    var k = member_step_width(plan, asked, operation)
    if k == 0 and n > 0:
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(n) + ", 0)) while a minimum of 1 is "
                    + "required.")
    var dtype = member_step_dtype(asked)
    var t = member_call_staged(plan, state)
    t.x = MemberMatrix(x, n, d)
    member_step_block(plan, t, operation, n, k, dtype, block)  # the chain's one body
    return k


def _not_inverse(plan: MemberPlan, state: Int, y_at: Int, n: Int, cols: Int) raises -> Bool:
    """check_inverse (lane w28-compose; sklearn/compose/_target.py `_fit_transformer`): every max(1, n // 10)-th target
    row (`slice(None, None, step)`), the fitted transformer's transform of them, its inverse_transform of that (each
    block in the member's C form: float32), and True when they are not np.allclose to the rows (|a - b| <= 1e-8 +
    1e-5 |b| for every element; a NaN never close; equal values close). Once per fit with check_inverse: a tenth of the
    targets through two calls."""
    var step = max(1, n // 10)
    var picked = List[Float32]()
    var rows = 0
    if y_at < 0:
        # (lane w1143) targets in a hand-off slot, by its word: those rows alone are taken there and read, nineteen at most
        var numbers = List[Int64]()
        for i in range(0, n, step):  # small-loop(the picked rows' numbers)
            numbers.append(Int64(i))
        rows = len(numbers)
        var few = MemberLeft(member_handoff_rows(member_handoff_adopt(plan.route, member_word_view(y_at, n, cols)), numbers))
        picked = member_handoff_part(few.slot, 0, rows * cols)
        _ = few.slot.given()  # read above
    else:
        var y = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y_at)
        var r = 0
        while r < n:  # driver-loop: over the picked rows (a tenth of the targets, once per fit)
            for c in range(cols):  # small-loop(one row's targets)
                picked.append(y[unsafe_offset=r * cols + c])
            rows += 1
            r += step
    var forward = List[Float32]()
    var k = _through(plan, state, MEMBER_OP_TRANSFORM, Int(picked.unsafe_ptr()), rows, cols, forward)
    var back = List[Float32]()
    var width = _through(plan, state, MEMBER_OP_INVERSE_TRANSFORM, Int(forward.unsafe_ptr()), rows, k, back)
    _ = len(forward)
    if width != cols:
        return True
    for i in range(rows * cols):  # driver-loop: over the picked targets (np.allclose, element by element)
        var a = Float64(picked[i])
        var b = Float64(back[i])
        if a == b:
            continue
        var diff = a - b if a >= b else b - a
        var size = b if b >= 0.0 else -b
        # the pinned product (contraction census, lane w95-census-a): np.allclose's `atol + rtol * |b|`, a rounded
        # product then the add on every column, never an fma the backend chose
        if not (diff <= 1e-8 + identical_mul64(1e-5, size)):
            return True
    return False


def ttr_fit_check(call: MemberCall, name: String) raises:
    """y required (float32 targets, its rows X's), weights a float32 column when given."""
    if not call.y.given():
        raise Error("ValueError: " + name + " requires y to be passed, but the target y is None")
    if call.y.rows != call.x.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(call.x.rows)
                    + ", " + String(call.y.rows) + "]")
    # (lane w1143: or in hand-off slots beside X's, for a fit that reads them there: ensemble_member.mojo `_fit_targets_stay`)
    if not call.y.dense_host(MEMBER_F32) and not (member_is_handoff(call.y) and call.y.dtype == MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads y as dense host float32 targets")
    if call.weights.given() and ((not call.weights.dense_host(MEMBER_F32) and not member_is_handoff(call.weights))
                                 or call.weights.rows != call.x.rows):
        raise Error("TypeError: a " + name + " member reads the sample weights as one dense host float32 column")


def ttr_answers_there(plans: List[MemberPlan], states: List[Int], masks: List[Int], fitted: Int) raises -> Bool:
    """Whether a fitted TransformedTargetRegressor given a transformer makes its prediction on the device (lane w1143): its
    regressor leaves float32 predictions in a slot (`fitted`: its capabilities over its fitted state), and its transformer
    reads and writes slots at its inverse_transform, in float32, as the scalers and the decompositions do by their
    transform's bits. One question of each, once per capability question of a fitted state."""
    comptime _BOTH = MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
    if len(plans) < 2 or len(states) < 2 or len(masks) < 2 or states[0] == 0 or states[1] == 0:
        return False
    var family = plans[1].family
    if (masks[1] & _BOTH) != _BOTH or not member_handoff_routes_match(plans[0].route, plans[1].route) or (
            family != MEMBER_FAMILY_SCALER and family != MEMBER_FAMILY_DECOMPOSITION and family != MEMBER_FAMILY_XDECOMP):
        return False
    if (fitted & MEMBER_DEVICE_DST_PREDICT) == 0:
        return False
    var said = member_call_of(plans[0], states[0])
    _ = member_outputs_of(plans[0], said, MEMBER_OP_PREDICT)
    if member_step_dtype(said) != MEMBER_F32:
        return False
    var back = member_call_of(plans[1], states[1])
    _ = member_outputs_of(plans[1], back, MEMBER_OP_INVERSE_TRANSFORM)
    return member_step_dtype(back) == MEMBER_F32


def ttr_fit(plans: List[MemberPlan], masks: List[Int], words: List[Float64], call: MemberCall, mut out: TtrFit) raises:
    """TransformedTargetRegressor.fit (module note). On a raise every state made is freed. A y in a hand-off slot (lane
    w1143) is the transformer's X there, and its transform of it a slot that goes when the regressor's fit has returned;
    the rows that check_inverse compares are read."""
    var n = call.x.rows
    var t_cols = call.y.cols
    var there = member_is_handoff(call.y)
    var y_at = member_x_word(call.y)
    var slots = List[MemberHandoff]()  # (the transformed targets', when y is in one)
    try:
        if words[TTR_TRANSFORMER] != 0.0:
            var tfit = member_new(plans[1])
            out.states[1] = tfit.state
            tfit.x = member_word_view(y_at, n, t_cols)  # y as the transformer's X (scikit-learn: a column)
            member_fit_own(plans[1], tfit)
            _ = member_call(plans[1].member, MEMBER_OP_FIT, tfit)
            member_step_notices(plans[1], tfit.state, 1, out.owner, out.notices)
            if words[TTR_CHECK_INVERSE] != 0.0 and _not_inverse(plans[1], tfit.state, y_at, n, call.y.cols):
                # lane w28-compose: scikit-learn's check_inverse UserWarning, in the transformer's context, before the
                # regressor's fit (as `_fit_transformer` warns)
                var note = List[Float64]()
                member_notice_add(note, MEMBER_NOTICE_TTR_INVERSE)
                out.owner.append(1)
                out.notices.append(note^)
            if there:
                y_at = _through_there(plans[1], tfit.state, masks[1], call.y, slots, t_cols)
            else:
                t_cols = _through(plans[1], tfit.state, MEMBER_OP_TRANSFORM, call.y.data, n, call.y.cols, out.targets)
                y_at = Int(out.targets.unsafe_ptr())
        var rfit = member_new(plans[0])
        out.states[0] = rfit.state
        rfit.x = call.x
        rfit.y = member_word_view(y_at, n, t_cols)
        rfit.weights = call.weights
        member_fit_own(plans[0], rfit)
        _ = member_call(plans[0].member, MEMBER_OP_FIT, rfit)
        member_step_notices(plans[0], rfit.state, 0, out.owner, out.notices)
    except error:
        member_steps_refused(plans, out.states, out.owner, out.notices)
        for u in range(len(out.states)):  # small-loop(the regressor and the transformer)
            if out.states[u] != 0:
                var free = MemberCall(plans[u].route, out.states[u])
                member_free(plans[u], free)
                out.states[u] = 0
        _ = member_handoffs_free(slots)
        raise error^
    _ = member_handoffs_free(slots)  # (read by the regressor's fit, which keeps nothing of it)


def _through_there(plan: MemberPlan, state: Int, mask: Int, y: MemberMatrix, mut slots: List[MemberHandoff],
                   mut cols: Int) raises -> Int:
    """`_through` of the targets of the hand-off view `y`, at the fitted transformer's TRANSFORM: the word of a new slot of
    `slots`, `cols` its width. The chain's one body (`member_step_through`), which writes a slot for a transformer that
    leaves float32 rows in one, as `ensemble_member.mojo` `_ttr_target_there` asked it."""
    var blocks = List[List[Float32]]()
    var moved = member_step_through(plan, state, mask, MEMBER_OP_TRANSFORM, y, True, blocks, slots)
    cols = moved.cols
    if cols == 0 and y.rows > 0:
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(y.rows) + ", 0)) while a minimum of 1 is "
                    + "required.")
    if not member_is_handoff(moved):
        # (its answer is of another type than float32: rounded on the host, as `_through` rounds it, and taken up once)
        slots.append(member_handoff_put(plan.route, moved.data, moved.rows, moved.cols))
        moved = slots[len(slots) - 1].view()
        _ = len(blocks)  # read by the upload above
    return member_x_word(moved)


def ttr_predict(plans: List[MemberPlan], states: List[Int], words: List[Float64], mut call: MemberCall) raises:
    """TransformedTargetRegressor.predict (module note) into the caller's dst (the dtype OUTPUTS answered)."""
    var n = call.x.rows
    var reg = member_call_staged(plans[0], states[0])
    reg.x = member_word_view(call.x.data, call.x.rows, call.x.cols)  # (or the slot the caller handed: lane w833)
    reg.flags |= member_x_told(call.flags)
    if words[TTR_TRANSFORMER] == 0.0:
        reg.dst = call.dst
        _ = member_call(plans[0].member, MEMBER_OP_PREDICT, reg)
        call.out_cols = reg.out_cols
        call.crossed += reg.crossed
        return
    var asked = member_call_of(plans[0], states[0])
    var k = member_outputs_of(plans[0], asked, MEMBER_OP_PREDICT)
    var dtype = member_step_dtype(asked)
    if member_is_handoff(call.dst):
        # (lane w1143, `ttr_answers_there`) the regressor's predictions in a slot, and the inverse of them in the caller's
        var made = MemberLeft(member_handoff_new(plans[0].route, n, k))
        reg.dst = made.slot.view()
        _ = member_call(plans[0].member, MEMBER_OP_PREDICT, reg)
        var there = member_call_staged(plans[1], states[1])
        there.x = made.slot.view()
        there.dst = call.dst
        _ = member_call(plans[1].member, MEMBER_OP_INVERSE_TRANSFORM, there)
        _ = made.slot.given()  # read by the call above
        call.out_cols = there.out_cols
        return
    var pred32 = List[Float32]()
    member_step_block(plans[0], reg, MEMBER_OP_PREDICT, n, k, dtype, pred32)  # the chain's one body
    var inv = member_call_staged(plans[1], states[1])
    inv.x = MemberMatrix(Int(pred32.unsafe_ptr()), n, k)
    inv.dst = call.dst
    _ = member_call(plans[1].member, MEMBER_OP_INVERSE_TRANSFORM, inv)
    _ = len(pred32)
    call.out_cols = inv.out_cols


def ttr_outputs(plans: List[MemberPlan], states: List[Int], words: List[Float64], fitted: Bool,
                mut call: MemberCall, name: String) raises:
    """OUTPUTS of PREDICT: the transformer's inverse_transform width and dtype over the regressor's predict width (the
    regressor's own for the identity); fitted states asked when there are, else the plans."""
    if call.flags != MEMBER_OP_PREDICT:
        member_unsupported(name, call.flags)
    call.classes = 0
    var targets = max(call.y.cols, 1)
    var k: Int
    var dtype: Int
    if fitted:
        var asked = member_call_of(plans[0], states[0])
        k = member_outputs_of(plans[0], asked, MEMBER_OP_PREDICT)
        dtype = member_step_dtype(asked)
    else:
        k = member_outputs(plans[0], MEMBER_OP_PREDICT, max(call.x.cols, 1), targets)
        dtype = member_output_dtype(plans[0], MEMBER_OP_PREDICT, max(call.x.cols, 1), targets, MEMBER_F32)
    if words[TTR_TRANSFORMER] == 0.0:
        call.out_cols = k
        call.out_dtype = dtype
        return
    if fitted:
        var inv = member_call_of(plans[1], states[1])
        call.out_cols = member_outputs_of(plans[1], inv, MEMBER_OP_INVERSE_TRANSFORM)
        call.out_dtype = member_step_dtype(inv)
    else:
        call.out_cols = k
        call.out_dtype = member_output_dtype(plans[1], MEMBER_OP_INVERSE_TRANSFORM, k, 1, MEMBER_F32)


def ttr_score(plans: List[MemberPlan], states: List[Int], words: List[Float64], call: MemberCall) raises -> Float64:
    """RegressorMixin.score: R^2 of the predict, in the type it is written in, over the caller's float32 y, weighted when
    weights are given."""
    var n = call.x.rows
    if not call.y.dense_host(MEMBER_F32) or call.y.rows != n:
        raise Error("TypeError: a TransformedTargetRegressor member scores y as dense host float32 targets of the "
                    + "call's rows")
    var cols = max(call.y.cols, 1)
    var asked = MemberCall(plans[0].route, 0)
    asked.flags = MEMBER_OP_PREDICT
    asked.x = call.x
    asked.y = call.y
    ttr_outputs(plans, states, words, True, asked, String("TransformedTargetRegressor"))
    var dtype = member_step_dtype(asked)
    var wide = List[Int64](length=max(n * asked.out_cols, 1), fill=Int64(0))
    var p = MemberCall(plans[0].route, 0)
    p.x = call.x
    p.flags = member_x_told(call.flags)
    p.dst = MemberMatrix(Int(wide.unsafe_ptr()), n, asked.out_cols, dtype)
    ttr_predict(plans, states, words, p)
    var numbers = List[Float64]()
    var at = Int(wide.unsafe_ptr())
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:  # (a transformer that inverts to whole numbers)
        numbers = List[Float64](length=max(n * asked.out_cols, 1), fill=0.0)
        member_convert(at, dtype, asked.out_cols, Int(numbers.unsafe_ptr()), MEMBER_F64, n, asked.out_cols, False)
        at = Int(numbers.unsafe_ptr())
    # one body for one or several targets (several: scikit-learn's uniform average of the per-target R^2), weights 0: none
    var r2 = seam_score_r2_weighted(call.y.data, at, n, cols, call.weights.data if call.weights.rows > 0 else 0,
                                    dtype != MEMBER_F32)
    _ = len(wide)
    _ = len(numbers)
    return r2
