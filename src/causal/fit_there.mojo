# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FITS OF ARRAYS IN SLOTS (lane w1178): a fit whose X, outcome or sample weights a session lent
(core/member_device_io.mojo) runs every stage where they lie. The stages are causal/meta.mojo's and causal/dr.mojo's, in their
order and on the same words, so the answers are a host fit's: an arm's or a fold's rows are gathered on the device by their
numbers, the models are the linear family's members on slots (causal/nuisance.mojo `linear_fit_at`, `logit_fit_at`), and the
steps between them are the family's own requests, whose arrays may be slots' words (causal/device.mojo). What comes home of a
fit is its models' words and its statistics.

THE TREATMENT is a keyword of the call: numbers of the host, coded there (causal/causal_member.mojo `_coded`), which the folds
and each arm's row numbers are made of; its codes go up once and are read in a slot at every stage. An array given on the host
beside one in a slot goes up once too.

MODELS OF ANY CLASS (causal/given_models.mojo), and a DRLearner's final model or featurizer of its own (causal/final_model.mojo),
are fitted on the same slots where every one of them reads its rows, its targets and the weights there. One that does not
(another library's, a CPU one) has the fit's arrays brought home once, counted (`_home` of causal/causal_member.mojo).

Serial over the models: each is a whole fit on the one device. No module state. No loop over rows here."""
from core.device_route import DeviceRoute
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MemberMatrix
from core.io.io_core import (
    MemberHandoff, member_handoff_finite, member_handoff_input, member_handoff_new, member_word_view, member_x_word,
)
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_columns import member_handoff_columns, member_handoff_rows, member_identity_columns
from core.io.io_answer import member_handoff_widened
from core.io.io_words import member_y_floats
from core.member_predict_dst import MemberLeft, member_handoff_floats, member_handoff_placed
from causal.causal_plans import CAUSAL_REG_CATE0, CAUSAL_REG_MODEL0, CausalNested
from causal.causal_words import LinearSpec, LogitSpec
from causal.common import F32P, F64P, ptr32, ptr64, rows_where, to_i64
from causal.dr import DrResult, dr_fold_words, dr_model_at
from causal.folds import rows_matching
from causal.meta import META_S, META_T, XL_G, XL_MU0, XL_MU1, XL_TAU0, XL_TAU1
from causal.nuisance import linear_fit_at, logit_fit_at
from causal.request import DOP_ARM_CODES, DOP_ARMS_DESIGN, DOP_DR, DOP_WEIGHTS, DOP_X_IMPUTE, Words, causal_run


# ---------------------------------------------------------------- the slots


def slot_word(h: MemberLeft) -> Int:
    """The word a request or a member reads the slot by. Good while `h` is held."""
    return member_x_word(h.slot.view())


def slot_word(h: MemberHandoff) -> Int:
    return member_x_word(h.view())


def slot_wide_input(route: DeviceRoute, values: F64P, n: Int) raises -> MemberLeft:
    """The n host float64 words at `values` in a slot of float64 words (one upload of their 8 n bytes as they are)."""
    var h = member_handoff_input(route, Int(values), n, 2)
    h.cols = 1
    h.dtype = MEMBER_F64
    return MemberLeft(h^)


def slot_f32_input(route: DeviceRoute, values: F32P, rows: Int, cols: Int) raises -> MemberLeft:
    return MemberLeft(member_handoff_input(route, Int(values), rows, cols))


def slot_named(route: DeviceRoute, word: Int, rows: Int, cols: Int) raises -> MemberHandoff:
    """The slot that `word` names, whose owner outlives the value: nothing is freed with it."""
    var view = member_word_view(word, rows, cols)
    var h = member_handoff_adopt(route, view)
    h.dtype = view.dtype
    return h^


def slot_wide_of(route: DeviceRoute, view: MemberMatrix) raises -> MemberLeft:
    """A vector in a slot (its word: core/member_device_io.mojo `member_handoff_enter`) as float64 words in a slot of the
    fit's own: float32 and int32 ones widened exactly, float64 ones as they are."""
    if view.dtype == MEMBER_I32:
        return MemberLeft(member_y_floats(route, view, True))
    var given = slot_named(route, view.data, view.rows, view.cols)
    if view.dtype != MEMBER_F64:
        return MemberLeft(member_handoff_widened(route, given))
    var own = member_handoff_new(route, view.rows, view.cols, MEMBER_F64)
    var word = member_word_view(member_x_word(own.view()), view.rows, 2 * view.cols)
    word.dtype = MEMBER_F32
    given.cols = 2 * view.cols  # (two four-byte words an element, copied as they are)
    given.dtype = MEMBER_F32
    var held = MemberLeft(own^)
    member_handoff_columns(route, given.view(), member_identity_columns(2 * view.cols), word, 0, 1.0)
    return held^


def slot_narrow(route: DeviceRoute, src: MemberLeft) raises -> MemberLeft:
    """The float64 words of `src` rounded once to float32, in a slot (causal/common.mojo `to_f32`)."""
    return MemberLeft(member_handoff_floats(route, src.slot))


def slot_rows(src: MemberHandoff, rows: List[Int]) raises -> MemberLeft:
    """The rows `rows` of `src`, of whatever four- or eight-byte elements, gathered on the device."""
    var named = MemberHandoff()
    named.store = src.store
    named.slot = src.slot
    named.rows = src.rows
    named.cols = src.cols * (2 if src.dtype == MEMBER_F64 else 1)
    var h = member_handoff_rows(named, to_i64(rows))
    h.cols = src.cols
    h.dtype = src.dtype
    return MemberLeft(h^)


def slot_finite(route: DeviceRoute, h: MemberLeft) raises -> Bool:
    return member_handoff_finite(route, h.slot.view())


def slot_arm_codes(route: DeviceRoute, arms_at: MemberLeft, arms: Int, mut stray: Int, mut treated: Int) raises -> MemberLeft:
    """Each row's arm as int32 from its float64 code (causal/device_there.mojo `op_arm_codes`): what a classifier's fit reads.
    `stray` the rows whose number is none of 0 .. arms - 1, `treated` those of arm 1."""
    var n = arms_at.slot.rows
    var codes = MemberLeft(member_handoff_new(route, n, 1, MEMBER_I32))
    var said = List[Int64](length=2, fill=Int64(0))
    var w = Words(DOP_ARM_CODES)
    w.put(slot_word(arms_at))
    w.put(n)
    w.put(arms)
    w.put(slot_word(codes))
    w.put(Int(said.unsafe_ptr()))
    causal_run(route, w)
    stray = Int(said[0])
    treated = Int(said[1])
    return codes^


def slot_weights(route: DeviceRoute, weights: MemberHandoff, mut total: Float64) raises -> MemberLeft:
    """The sample weights scaled to sum to n, float64 in a slot, and their sum (`op_weights`)."""
    var n = weights.rows
    var scaled = MemberLeft(member_handoff_new(route, n, 1, MEMBER_F64))
    var said = List[Float64](length=1, fill=0.0)
    var w = Words(DOP_WEIGHTS)
    w.put(slot_word(weights))
    w.put(n)
    w.put(slot_word(scaled))
    w.put(Int(said.unsafe_ptr()))
    causal_run(route, w)
    total = said[0]
    return scaled^


def _no_weights() -> MemberMatrix:
    return MemberMatrix(0, 0, 1)


def slot_beside(route: DeviceRoute, x: MemberHandoff, w: MemberLeft) raises -> MemberLeft:
    """[X, W]: the two slots' columns side by side in a third (causal/common.mojo `hstack_f32`)."""
    var both = MemberLeft(member_handoff_new(route, x.rows, x.cols + w.slot.cols))
    member_handoff_columns(route, x.view(), member_identity_columns(x.cols), both.slot.view(), 0, 1.0)
    member_handoff_columns(route, w.slot.view(), member_identity_columns(w.slot.cols), both.slot.view(), x.cols, 1.0)
    return both^


# ---------------------------------------------------------------- the meta-learners


def _arm_model(x: MemberHandoff, y: MemberHandoff, rows: List[Int], spec: LinearSpec, coef: F32P) raises:
    """causal/meta.mojo `_fit_arm`: a linear model of the float32 targets y on x, of the rows given."""
    var xa = slot_rows(x, rows)
    var ya = slot_rows(y, rows)
    linear_fit_at(xa.slot.view(), ya.slot.view(), spec, coef, _no_weights())
    _ = xa.slot.given()  # read by the fit above
    _ = ya.slot.given()


def meta_fit_there(route: DeviceRoute, kind: Int, nested: CausalNested, x: MemberHandoff, y: MemberLeft, codes: F64P, arms: Int,
                   coefs: F32P) raises:
    """THE RUN of an S-, a T- or an X-learner over the linear family (causal/causal_member.mojo `_pair_fit`, `_arms_fit`) on the
    float32 rows `x` and the float64 outcomes `y`, both in slots; `codes` each row's arm, on the host. Its `arms_words` at
    `coefs`."""
    var n = x.rows
    var d = x.cols
    var y32 = slot_narrow(route, y)
    if kind == META_S:
        var arms_at = slot_wide_input(route, codes, n)
        var design = MemberLeft(member_handoff_new(route, n, d + arms))
        var w = Words(DOP_ARMS_DESIGN)
        w.put(slot_word(x))
        w.put(slot_word(arms_at))
        w.put(n)
        w.put(d)
        w.put(arms)
        w.put(slot_word(design))
        causal_run(route, w)
        _ = arms_at.slot.given()  # read by the request above
        linear_fit_at(design.slot.view(), y32.slot.view(), nested.regs[CAUSAL_REG_MODEL0], coefs, _no_weights())
        _ = design.slot.given()
        _ = y32.slot.given()
        return
    if kind == META_T:
        for a in range(arms):  # driver-loop: over the arms' models (a fit on the device each)
            _arm_model(x, y32.slot, rows_where(codes, n, Float64(a)), nested.regs[nested.reg(a, False)],
                       coefs.unsafe_offset(a * (d + 1)))
        return
    if arms == 2:
        _pair_there(route, nested, x, y, y32, codes, n, 1, coefs, False)
        return
    var table = 5 * (d + 1)
    var controls = rows_where(codes, n, 0.0)
    for j in range(1, arms):  # driver-loop: over the treatments' two-arm learners (causal/causal_member.mojo `_x_arm_fit`)
        var both = controls.copy()
        both.extend(rows_where(codes, n, Float64(j)))
        var m = len(both)
        var own_x = slot_rows(x, both)
        var own_y = slot_rows(y.slot, both)
        var own_y32 = slot_rows(y32.slot, both)
        var t = List[Float64](length=len(controls), fill=0.0)  # the control's rows, then the treatment's
        t.extend(List[Float64](length=m - len(controls), fill=1.0))
        var into = coefs.unsafe_offset((j - 1) * table)
        if j > 1:  # the control's outcome model is every treatment's
            for w in range(d + 1):  # small-loop(a model's words)
                into[unsafe_offset=w] = coefs[unsafe_offset=w]
        _pair_there(route, nested, own_x.slot, own_y, own_y32, ptr64(t), m, j, into, j > 1)
        _ = len(t)
        _ = own_x.slot.given()  # read by the fits above


def _pair_there(route: DeviceRoute, nested: CausalNested, x: MemberHandoff, y: MemberLeft, y32: MemberLeft, t: F64P, n: Int, arm: Int,
                coefs: F32P, control_fitted: Bool) raises:
    """An X-learner of two arms (causal/meta.mojo `meta_fit_stage1`, the imputed effects, `meta_fit_stage2`)."""
    var width = x.cols + 1
    var r0 = rows_where(t, n, 0.0)
    var r1 = rows_where(t, n, 1.0)
    if not control_fitted:
        _arm_model(x, y32.slot, r0, nested.regs[CAUSAL_REG_MODEL0], coefs.unsafe_offset(XL_MU0 * width))
    _arm_model(x, y32.slot, r1, nested.regs[nested.reg(arm, False)], coefs.unsafe_offset(XL_MU1 * width))
    var arms_at = slot_wide_input(route, t, n)
    var stray = 0
    var treated = 0
    var codes = slot_arm_codes(route, arms_at, 2, stray, treated)
    _ = logit_fit_at(x.view(), codes.slot.view(), nested.logit, coefs.unsafe_offset(XL_G * width), _no_weights())
    _ = codes.slot.given()  # read by the fit above
    var imputed = MemberLeft(member_handoff_new(route, n, 1, MEMBER_F64))
    var w = Words(DOP_X_IMPUTE)
    w.put(slot_word(x))
    w.put(width - 1)
    w.put(n)
    w.put(Int(coefs))
    w.put(Int(coefs.unsafe_offset(width)))
    w.put(slot_word(y))
    w.put(slot_word(arms_at))
    w.put(slot_word(imputed))
    causal_run(route, w)
    _ = arms_at.slot.given()  # read by the request above
    var effects = slot_narrow(route, imputed)
    _arm_model(x, effects.slot, r0, nested.regs[CAUSAL_REG_CATE0], coefs.unsafe_offset(XL_TAU0 * width))
    _arm_model(x, effects.slot, r1, nested.regs[nested.reg(arm, True)], coefs.unsafe_offset(XL_TAU1 * width))


# ---------------------------------------------------------------- DRLearner


struct DrThere(Movable):
    """The n-sized answers of a doubly robust fit, float64 in slots of the state's own: the treatments' propensities, the
    control's predictions, the treatments' and their pseudo-outcomes (causal/dr.mojo `DrResult` e, mu0, mu1, phi)."""
    var e: MemberLeft
    var mu0: MemberLeft
    var mu1: MemberLeft
    var phi: MemberLeft

    def __init__(out self, route: DeviceRoute, treatments: Int, n: Int) raises:
        self.e = MemberLeft(member_handoff_new(route, treatments, n, MEMBER_F64))
        self.mu0 = MemberLeft(member_handoff_new(route, 1, n, MEMBER_F64))
        self.mu1 = MemberLeft(member_handoff_new(route, treatments, n, MEMBER_F64))
        self.phi = MemberLeft(member_handoff_new(route, treatments, n, MEMBER_F64))


def dr_fit_there(route: DeviceRoute, nested: CausalNested, logit: LogitSpec, x: MemberHandoff, y: MemberLeft, codes: F64P,
                 folds: List[Int], k: Int, weights: MemberHandoff, scaled: MemberLeft, mp: Float64, iterations: Int, median: Bool,
                 arms: Int, mut res: DrResult) raises -> DrThere:
    """THE CROSS-FITTING and THE ESTIMATE (causal/dr.mojo `dr_nuisance_fits`, causal/device_dr.mojo `op_dr`) over the linear
    family's members, on the covariates `x`, the outcomes `y` and, where given, the float32 `weights` and `scaled` ones; `res`
    takes the statistics."""
    var n = x.rows
    var d = x.cols
    var weighted = weights.given()
    var y32 = slot_narrow(route, y)
    var arms_at = slot_wide_input(route, codes, n)
    var stray = 0
    var treated = 0
    var labels = slot_arm_codes(route, arms_at, arms, stray, treated)
    var coefs = List[Float32](length=k * iterations * dr_fold_words(arms, d), fill=0.0)
    for u in range((arms + 1) * k * iterations):  # driver-loop: over the member fits of each iteration (`_unit_fit`'s units)
        var which = u % (arms + 1)
        var fold = u // (arms + 1)
        var train = rows_matching(folds, codes, n, fold % k, False, which - 1, fold // k * n)
        var xt = slot_rows(x, train)
        var wt = MemberLeft(MemberHandoff())
        var wt_view = _no_weights()
        if weighted:
            wt = slot_rows(weights, train)
            wt_view = wt.slot.view()
        var into = ptr32(coefs).unsafe_offset(dr_model_at(u, arms, d))
        if which == 0:
            var tt = slot_rows(labels.slot, train)
            _ = logit_fit_at(xt.slot.view(), tt.slot.view(), logit, into, wt_view, arms)
            _ = tt.slot.given()  # read by the fit above
        else:
            var yt = slot_rows(y32.slot, train)
            linear_fit_at(xt.slot.view(), yt.slot.view(), nested.regs[CAUSAL_REG_MODEL0], into, wt_view)
            _ = yt.slot.given()  # read by the fit above
        _ = xt.slot.given()
        _ = wt.slot.given()
    var made = DrThere(route, arms - 1, n)
    var fold_words = to_i64(folds)
    var w = Words(DOP_DR)
    w.put(slot_word(x))
    w.put(d)
    w.put(slot_word(y))
    w.put(slot_word(arms_at))
    w.put(n)
    w.put(Int(fold_words.unsafe_ptr()))
    w.put(k)
    w.put(Int(coefs.unsafe_ptr()))
    w.put(1 if nested.logit.intercept else 0)
    w.put_word(mp)
    w.put_word(1.0 - mp)
    w.put(slot_word(made.e))
    w.put(slot_word(made.mu0))
    w.put(slot_word(made.mu1))
    w.put(slot_word(made.phi))
    w.put(Int(ptr64(res.stats)))
    w.put(slot_word(scaled) if weighted else 0)
    w.put(iterations)
    w.put(1 if median else 0)
    w.put(arms)
    w.put(Int(ptr64(res.cross)))
    causal_run(route, w)
    _ = len(fold_words)  # read through their addresses by the request above
    _ = len(coefs)
    _ = arms_at.slot.given()
    return made^


def slot_part(route: DeviceRoute, src: MemberLeft, first: Int, rows: Int) raises -> MemberLeft:
    """`rows` float32 words of `src` from word `first` on, a column in a slot."""
    var part = MemberLeft(member_handoff_new(route, rows, 1))
    member_handoff_placed(route, src.slot, slot_word(part), rows, [first], [1])
    return part^


def dr_final_there(route: DeviceRoute, x: MemberHandoff, targets: MemberLeft, treatments: Int, spec: LinearSpec,
                   weights: MemberHandoff) raises -> List[Float32]:
    """THE FINAL MODEL of each treatment (causal/dr.mojo `dr_final_fits`): the least squares of its pseudo-outcomes on `x`.
    `targets`: the pseudo-outcomes rounded once to float32, n a treatment."""
    var n = x.rows
    var d = x.cols
    var coefs = List[Float32](length=treatments * (d + 1), fill=0.0)
    var weigh = _no_weights()
    if weights.given():
        weigh = weights.view()
    for j in range(treatments):  # driver-loop: over the treatments' fits (one on the device each)
        var own = slot_part(route, targets, j * n, n)
        linear_fit_at(x.view(), own.slot.view(), spec, ptr32(coefs).unsafe_offset(j * (d + 1)), weigh)
        _ = own.slot.given()  # read by the fit above
    return coefs^
