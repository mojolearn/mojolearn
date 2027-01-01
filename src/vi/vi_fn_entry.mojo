# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.infer behind the C interface: the table "mojolearn.vi.functions.v1" (core/schema/functions/infer.json), NumPyro's
variational inference.

  1 make_model        a Model as one array                 2 make_guide     a guide of its sites as one array (I_KIND)
  3 svi_init          the optimizer's state at the start   4 svi_update     one step
  5 svi_run           many                                 6 svi_evaluate   the loss of the next step, no step taken
  7 svi_get_params    the parameters a state holds         8 elbo_loss      the loss at given parameters
  9 elbo_value_and_grad   and its gradient                10 guide_sample_posterior
 11 guide_median                                          12 guide_quantiles
 13 guide_vjp         the pull of 10, 11, 12 or 7         14 predictive     15 predictive_vjp
 16 svi_evaluate_and_grad   6 and its gradient in the state and the data
 17 log_density       a model at given sites              18 log_density_and_grad
 19 svi_run_vjp       the pull of 5, and with one step of 4

A model and a caller's guide are saved mojolearn.ops programs, never functions of the caller's language.

THE REQUEST (VI_FN_ADDRESSES, _INTS, _FLOATS): vi/admit.mojo names every word. The two packed objects and the settings are read
on the host; the parameters, the state, the data, the samples and a given gradient where they lie, and of a call that was lent
one of them on a device the answers stay there, as svi_run's do for a caller that says it keeps them (I_KEEPS).

Python-free; no state; each function of this file once per call."""
from core.device_lent import LentAnswers
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_mint, f5_shape_text,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.normal_dist_helpers_run import normal_inv_cdf64
from core.result_store import ResultArray
from core.step_run import StepInts
from optimize.program_work import program_work
from vi.admit import (
    A_ARGS, A_GIVEN, A_GUIDE, A_INIT, A_MODEL, A_PARAMS, A_QUANTILES, A_SAMPLES, A_STATE, I_KEEPS, I_NOISE, I_OF, I_PROGRAM, I_SAMPLES, I_STEPS,
    admit_guide, admit_loss, admit_model, admit_optimizer, start_of, vi_count, vi_counted, vi_seed, vi_shape, vi_there,
)
from vi.packed import ViGuide, ViModel, ViProgram, ViSite, guide_of, model_of, programs_of, same_sites, sites_copy, sites_free, sites_numbers
from vi.solve import ViDriver, ViLayout, ViSettings, lay_curve, lay_draws, lay_loss, lay_steps, state_of, tail_of
from vi.words import VO_GLOSS, VO_GSTATE, VO_LAM, VO_YBAR
from vi.words import (
    GK_DELTA, GK_FULL, GK_LAPLACE, GK_PROGRAM, LS_GRAPH, MOST_STEPS, ST_BACK_PULL, ST_DEVIATION, ST_STATE_PULL, ST_WORDS, SUP_REAL, VN_SCALE, VO_ARGS, VO_C, VO_EPS, VO_FULL, VO_GA, VO_GIVEN, VO_GRAD, VO_GU, VO_GX, VO_LOSS, VO_LP, VO_NUM, VO_OM, VO_OUT, VO_POINT, VO_PRIOR_LOC,
    VO_PRIOR_SCALE, VO_STATE, VO_XS, VS_D, VS_K, VS_M, VS_MARGINAL, VS_NA, VS_NATURAL, VS_NE, VS_NF, VS_NOISE, VS_P, VS_PLAN_PREDICT, VS_PN,
    VS_UNIFORM, VS_X, parameters_of,
)

comptime VI_FN_ABI = "mojolearn.vi.functions.v1"
comptime VI_FN_MODEL = 1
comptime VI_FN_GUIDE = 2
comptime VI_FN_INIT = 3
comptime VI_FN_UPDATE = 4
comptime VI_FN_RUN = 5
comptime VI_FN_EVALUATE = 6
comptime VI_FN_PARAMS = 7
comptime VI_FN_LOSS = 8
comptime VI_FN_LOSS_GRAD = 9
comptime VI_FN_SAMPLE = 10
comptime VI_FN_MEDIAN = 11
comptime VI_FN_QUANTILES = 12
comptime VI_FN_PULL = 13
comptime VI_FN_PREDICT = 14
comptime VI_FN_PREDICT_PULL = 15
comptime VI_FN_EVALUATE_GRAD = 16
comptime VI_FN_DENSITY = 17
comptime VI_FN_DENSITY_GRAD = 18
comptime VI_FN_RUN_PULL = 19
comptime VI_FN_OPERATION_COUNT = 20  # one past the highest code
comptime VI_FN_OPERATIONS = "1 make_model -;2 make_guide -;3 svi_init -;4 svi_update -;5 svi_run -;6 svi_evaluate -;7 svi_get_params -;8 elbo_loss -;9 elbo_value_and_grad -;10 guide_sample_posterior -;11 guide_median -;12 guide_quantiles -;13 guide_vjp -;14 predictive -;15 predictive_vjp -;16 svi_evaluate_and_grad -;17 log_density -;18 log_density_and_grad -;19 svi_run_vjp -"
comptime VI_FN_ADDRESSES = 15
comptime VI_FN_INTS = 156
comptime VI_FN_FLOATS = 8

comptime _OF_SAMPLE = 0
comptime _OF_MEDIAN = 1
comptime _OF_QUANTILES = 2
comptime _OF_PARAMS = 3


def _answer(mut made: LentAnswers, mut fields: List[ResultArray], name: String, shape: List[Int]) raises -> Int:
    """The words of one float32 answer: on the device where the call was lent an array there, else a field of the RESULT."""
    if made.there:
        return made.make(name.copy(), MEMBER_F32, shape, 4 * f5_count(shape), len(fields))
    fields.append(f5_field(name.copy(), MEMBER_F32, shape, False))
    return f5_addr(fields[len(fields) - 1])


def _packed(name: String, words: List[Int32], result: Int) raises:
    """An object's array as the call's one answer."""
    var field = f5_field(name, MEMBER_I32, List[Int](length=1, fill=len(words)), False)
    f5_fill(field, words)
    var fields = List[ResultArray]()
    fields.append(field^)
    f5_mint(fields^, result)


def _model_given(a: F5IntPtr, q: F5IntPtr, where: String) raises -> ViModel:
    return model_of(a[unsafe_offset=A_MODEL], vi_count(a, q, A_MODEL), where)


def _guide_given(a: F5IntPtr, q: F5IntPtr, where: String) raises -> ViGuide:
    return guide_of(a[unsafe_offset=A_GUIDE], vi_count(a, q, A_GUIDE), where)


def _own_parameters(guide: ViGuide) -> Int:
    return len(guide.init) if guide.kind == GK_PROGRAM else 0


def _state_numbers(guide: ViGuide) -> Int:
    """The optimizer's numbers for a guide."""
    return parameters_of(guide.kind, sites_free(guide.sites), guide.rank, _own_parameters(guide))


def _parameter_numbers(guide: ViGuide) -> Int:
    """The numbers of its parameters as the caller has them: AutoDelta's are the sites' own; a Laplace approximation's are a full
    covariance's."""
    if guide.kind == GK_DELTA:
        return sites_numbers(guide.sites)
    if guide.kind == GK_LAPLACE:
        return parameters_of(GK_FULL, sites_free(guide.sites), 0, 0)
    return _state_numbers(guide)


def _line(n: Int) -> List[Int]:
    return List[Int](length=1, fill=n)


def _data_counted(a: F5IntPtr, q: F5IntPtr, wanted: Int, where: String) raises:
    """args holds what the model's program reads behind the sites."""
    if wanted == 0:
        if vi_count(a, q, A_ARGS) != 0:
            raise Error("ValueError: " + where + ": args are the numbers of the program's inputs behind the sites, and it has none")
        return
    vi_counted(a, q, A_ARGS, wanted, "args", "the data of the model's program, one input behind another", where)


# ---------------------------------------------------------------- the training


def _loss_layout(model: ViModel, guide: ViGuide, settings: ViSettings, samples: Int, kind: Int) raises -> ViLayout:
    """The held words of a loss: the sites, the priors, the settings."""
    var lay = ViLayout(model.sites, kind, guide.rank, _own_parameters(guide), guide.noise, samples)
    lay.data_rows(model)
    lay.hold(VO_PRIOR_LOC, model.prior_loc)
    lay.hold(VO_PRIOR_SCALE, model.prior_scale)
    lay.hold(VO_NUM, settings.numbers)
    return lay^


def _matched(model: ViModel, guide: ViGuide, where: String) raises:
    if not same_sites(model.sites, guide.sites):
        raise Error("ValueError: " + where + ": the guide draws the sites of another model: make it from this one")


def _laplace(a: F5IntPtr, q: F5IntPtr, model: ViModel, guide: ViGuide, state: Int, there: Bool, answer: Int, stays: Bool, where: String) raises:
    """The parameters of the Laplace approximation at the mode of the state at address `state`, into `answer` (vi/solve.mojo `curve`)."""
    var d = sites_free(guide.sites)
    var settings = ViSettings()
    if model.data_size > 0:
        settings.numbers[VN_SCALE] = Float32(Float64(model.data_size) / Float64(model.subsample))
    var lay = _loss_layout(model, guide, settings, 2 * d if model.density.replayed else 1, GK_LAPLACE)
    lay.room(VO_STATE, 3 * d + ST_WORDS)
    lay.room(VO_C, d)
    lay_loss(lay, model, guide, settings, 1, False)
    lay_curve(lay)
    var driver = ViDriver(lay^, where)
    try:
        driver.model_programs(model, False, where)
        driver.run.load(driver.p[VO_STATE], state, 3 * d + ST_WORDS, there)
        driver.run.load(driver.p[VO_ARGS], a[unsafe_offset=A_ARGS], driver.p[VS_NF], vi_there(a, q, A_ARGS))
        driver.natural()
        driver.curve(where)
        driver.run.give(driver.p[VO_OUT], d + d * (d + 1) // 2, answer, stays)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^


def _train(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, steps: Int, whole: Bool, result: Int) raises:
    """svi_run (`whole`: the parameters, the state and every loss) and svi_update (the state and its loss)."""
    var where = String("mojolearn.infer.SVI")
    var model = _model_given(a, q, where)
    var guide = _guide_given(a, q, where)
    _matched(model, guide, where)
    var settings = admit_loss(q, f, model, guide, where)
    admit_optimizer(q, f, settings, where)
    if steps < 1 or steps > MOST_STEPS:
        raise Error("ValueError: " + where + ": num_steps must be from 1 to 16777216, got " + String(steps))
    var p = _state_numbers(guide)
    var state_words = 3 * p + ST_WORDS
    var given = a[unsafe_offset=A_STATE] != 0
    if given and a[unsafe_offset=A_PARAMS] != 0:
        raise Error("ValueError: " + where + ": a run begins from init_state or from init_params, not both")
    if given or not whole:
        vi_counted(a, q, A_STATE, state_words, "svi_state", "what init, update or run of the same model and guide answered", where)
    var there = vi_there(a, q, A_STATE) or vi_there(a, q, A_ARGS)
    var lay = _loss_layout(model, guide, settings, settings.particles, guide.kind)
    _data_counted(a, q, lay.p[VS_NF], where)
    there = there or (whole and q[unsafe_offset=I_KEEPS] != 0)
    if given:
        lay.room(VO_STATE, state_words)
    else:
        lay.hold(VO_STATE, start_of(a, q, A_PARAMS, guide, _parameter_numbers(guide), vi_seed(q, where), where))
    lay.room(VO_C, max(p, lay.p[VS_PN]))
    lay_loss(lay, model, guide, settings, steps, False)
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var params_at = _answer(made, fields, "params", _line(_parameter_numbers(guide))) if whole else 0
    var state_at = _answer(made, fields, "state" if whole else "svi_state", _line(state_words))
    var losses_at = _answer(made, fields, "losses", _line(steps)) if whole else _answer(made, fields, "loss", List[Int]())
    var driver = ViDriver(lay^, where)
    try:
        driver.model_programs(model, False, where)
        driver.guide_programs(guide, True, where)
        if given:
            driver.run.load(driver.p[VO_STATE], a[unsafe_offset=A_STATE], state_words, vi_there(a, q, A_STATE))
        driver.run.load(driver.p[VO_ARGS], a[unsafe_offset=A_ARGS], driver.p[VS_NF], vi_there(a, q, A_ARGS))
        driver.train(steps)
        driver.run.give(driver.p[VO_STATE], state_words, state_at, there)
        driver.run.give(driver.p[VO_LOSS], steps, losses_at, there)
        if whole and guide.kind != GK_LAPLACE:
            driver.run.give(driver.p[VO_C], driver.p[VS_PN], params_at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    if whole and guide.kind == GK_LAPLACE:
        _laplace(a, q, model, guide, state_at, there, params_at, there, where)
    made.give_into(fields)
    f5_mint(fields^, result)


def _run_pull(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """svi_run_vjp: A_PARAMS, A_SAMPLES and A_GIVEN hold the gradients given in the run's parameters, state and losses."""
    var where = String("mojolearn.infer.svi_run_vjp")
    var model = _model_given(a, q, where)
    var guide = _guide_given(a, q, where)
    _matched(model, guide, where)
    var settings = admit_loss(q, f, model, guide, where)
    admit_optimizer(q, f, settings, where)
    if settings.loss == LS_GRAPH:
        raise Error("ValueError: " + where + ": the score function's gradient is not the derivative of the loss that 'TraceGraph_ELBO' answers, so "
                    + "the derivative of its steps is not offered: use a guide whose draws have derivatives")
    var steps = q[unsafe_offset=I_STEPS]
    if steps < 1 or steps > MOST_STEPS:
        raise Error("ValueError: " + where + ": num_steps must be from 1 to 16777216, got " + String(steps))
    var of_params = a[unsafe_offset=A_PARAMS] != 0
    var of_state = a[unsafe_offset=A_SAMPLES] != 0
    var of_losses = a[unsafe_offset=A_GIVEN] != 0
    if not (of_params or of_state or of_losses):
        raise Error("TypeError: " + where + ": give grad_params, grad_state or grad_losses, the gradient in one of the run's answers")
    if of_params and guide.kind == GK_LAPLACE:
        raise Error("ValueError: " + where + ": the scale of an AutoLaplaceApproximation is the model's curvature, whose derivative is a third one "
                    + "of the model's program: it is not offered. The derivative of its state is: give grad_state")
    var p = _state_numbers(guide)
    var state_words = 3 * p + ST_WORDS
    if of_params:
        vi_counted(a, q, A_PARAMS, _parameter_numbers(guide), "grad_params", "the gradient in the run's parameters", where)
    if of_state:
        vi_counted(a, q, A_SAMPLES, state_words, "grad_state", "the gradient in the run's state", where)
    if of_losses:
        vi_counted(a, q, A_GIVEN, steps, "grad_losses", "the gradient in the run's losses", where)
    var given = a[unsafe_offset=A_STATE] != 0
    if given and a[unsafe_offset=A_INIT] != 0:
        raise Error("ValueError: " + where + ": a run begins from svi_state or from init_params, not both")
    if given:
        vi_counted(a, q, A_STATE, state_words, "svi_state", "what init, update or run of the same model and guide answered", where)
    var lay = _loss_layout(model, guide, settings, settings.particles, guide.kind)
    _data_counted(a, q, lay.p[VS_NF], where)
    var data = lay.p[VS_NA] > 0
    if not given and not data:
        raise Error("ValueError: " + where + ": a run from init_params or the guide's own start, of a model without data, has nothing to be "
                    + "differentiated in: give svi_state")
    if given:
        lay.room(VO_STATE, state_words)
    else:
        lay.hold(VO_STATE, start_of(a, q, A_INIT, guide, _parameter_numbers(guide), vi_seed(q, where), where))
    lay.room(VO_C, max(p, lay.p[VS_PN]))
    lay_loss(lay, model, guide, settings, steps, data)
    lay_steps(lay, steps, data)
    var there = (vi_there(a, q, A_STATE) or vi_there(a, q, A_ARGS) or vi_there(a, q, A_PARAMS) or vi_there(a, q, A_SAMPLES)
                 or vi_there(a, q, A_GIVEN))
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var state_at = _answer(made, fields, "grad_svi_state", vi_shape(q, A_STATE)) if given else 0
    var args_at = _answer(made, fields, "grad_args", vi_shape(q, A_ARGS)) if data else 0
    var driver = ViDriver(lay^, where)
    try:
        driver.model_programs(model, data, where)
        driver.guide_programs(guide, True, where)
        if given:
            driver.run.load(driver.p[VO_STATE], a[unsafe_offset=A_STATE], state_words, vi_there(a, q, A_STATE))
        driver.run.load(driver.p[VO_ARGS], a[unsafe_offset=A_ARGS], driver.p[VS_NF], vi_there(a, q, A_ARGS))
        if of_params:
            driver.run.load(driver.p[VO_GIVEN], a[unsafe_offset=A_PARAMS], driver.p[VS_PN], vi_there(a, q, A_PARAMS))
        if of_state:
            driver.run.load(driver.p[VO_GSTATE], a[unsafe_offset=A_SAMPLES], 3 * p, vi_there(a, q, A_SAMPLES))
        if of_losses:
            driver.run.load(driver.p[VO_GLOSS], a[unsafe_offset=A_GIVEN], steps, vi_there(a, q, A_GIVEN))
        else:
            driver.fill(VO_GLOSS, steps)
        driver.pull_back(steps, of_params, of_state, data)
        driver.run.give(driver.p[VO_LAM], state_words, state_at, there)
        driver.run.give(driver.p[VO_YBAR], driver.p[VS_NF], args_at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    made.give_into(fields)
    f5_mint(fields^, result)


def _init(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """svi_init."""
    var where = String("mojolearn.infer.SVI")
    var guide = _guide_given(a, q, where)
    if a[unsafe_offset=A_MODEL] != 0:
        _matched(_model_given(a, q, where), guide, where)
    var state = state_of(guide, vi_seed(q, where))
    var field = f5_field("svi_state", MEMBER_F32, _line(len(state)), False)
    f5_fill(field, state)
    var fields = List[ResultArray]()
    fields.append(field^)
    f5_mint(fields^, result)


def _params(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """svi_get_params."""
    var where = String("mojolearn.infer.SVI")
    var guide = _guide_given(a, q, where)
    var p = _state_numbers(guide)
    vi_counted(a, q, A_STATE, 3 * p + ST_WORDS, "svi_state", "what init, update or run of the same model and guide answered", where)
    var laplace = guide.kind == GK_LAPLACE
    var there = vi_there(a, q, A_STATE) or (laplace and vi_there(a, q, A_ARGS))
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var at = _answer(made, fields, "params", _line(_parameter_numbers(guide)))
    if laplace:
        var model = _model_given(a, q, where)
        _matched(model, guide, where)
        var lay = _loss_layout(model, guide, ViSettings(), 1, GK_LAPLACE)
        _data_counted(a, q, lay.p[VS_NF], where)
        _laplace(a, q, model, guide, a[unsafe_offset=A_STATE], vi_there(a, q, A_STATE), at, there, where)
    else:
        if vi_count(a, q, A_ARGS) != 0:
            raise Error("ValueError: " + where + ": args are read by get_params of an AutoLaplaceApproximation alone, whose scale is the model's curvature")
        var lay = ViLayout(guide.sites, guide.kind, guide.rank, _own_parameters(guide), guide.noise, 1)
        lay.room(VO_STATE, 3 * p + ST_WORDS)
        lay.room(VO_C, max(p, lay.p[VS_PN]))
        var driver = ViDriver(lay^, where)
        driver.run.load(driver.p[VO_STATE], a[unsafe_offset=A_STATE], 3 * p + ST_WORDS, vi_there(a, q, A_STATE))
        driver.natural()
        driver.run.give(driver.p[VO_C], driver.p[VS_PN], at, there)
        driver.close()
    made.give_into(fields)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the loss at given parameters


def _loss(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, of_state: Bool, grads: Bool, result: Int) raises:
    """svi_evaluate and svi_evaluate_and_grad (`of_state`), elbo_loss and elbo_value_and_grad (`grads`)."""
    var where = String("mojolearn.infer.SVI.evaluate") if of_state else String("mojolearn.infer.elbo_loss")
    var model = _model_given(a, q, where)
    var guide = _guide_given(a, q, where)
    _matched(model, guide, where)
    var settings = admit_loss(q, f, model, guide, where)
    if guide.kind == GK_LAPLACE and not of_state:
        raise Error("ValueError: " + where + ": AutoLaplaceApproximation is trained as a mode, and its loss is not a function of the scale its "
                    + "parameters hold: ask it of an AutoMultivariateNormal, which has the same parameters")
    var p = _state_numbers(guide)
    var lay = _loss_layout(model, guide, settings, settings.particles, guide.kind)
    _data_counted(a, q, lay.p[VS_NF], where)
    var data = grads and lay.p[VS_NA] > 0
    var there = vi_there(a, q, A_ARGS)
    if of_state:
        vi_counted(a, q, A_STATE, 3 * p + ST_WORDS, "svi_state", "what init, update or run of the same model and guide answered", where)
        there = there or vi_there(a, q, A_STATE)
        lay.room(VO_STATE, 3 * p + ST_WORDS)
    else:
        vi_counted(a, q, A_PARAMS, lay.p[VS_PN], "params", "the guide's parameters", where)
        there = there or vi_there(a, q, A_PARAMS)
        lay.p[VS_NATURAL] = 1
        var tail = List[Float32](length=3 * p, fill=Float32(0))
        tail.extend(tail_of(vi_seed(q, where)))
        lay.hold(VO_STATE, tail)
    lay.room(VO_C, max(p, lay.p[VS_PN]))
    lay_loss(lay, model, guide, settings, 1, data)
    if grads and of_state:
        lay.p[VO_GIVEN] = lay.p[VO_GRAD]  # (the gradient in the parameters goes on into the state)
        lay.room(VO_OUT, 3 * p + ST_WORDS)
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var loss_at = _answer(made, fields, "loss", List[Int]())
    var params_at = 0
    if grads:
        params_at = (_answer(made, fields, "grad_state", vi_shape(q, A_STATE)) if of_state
                     else _answer(made, fields, "grad_params", vi_shape(q, A_PARAMS)))
    var args_at = _answer(made, fields, "grad_args", vi_shape(q, A_ARGS)) if data else 0
    var driver = ViDriver(lay^, where)
    try:
        driver.model_programs(model, data, where)
        driver.guide_programs(guide, True, where)
        driver.run.load(driver.p[VO_ARGS], a[unsafe_offset=A_ARGS], driver.p[VS_NF], vi_there(a, q, A_ARGS))
        if of_state:
            driver.run.load(driver.p[VO_STATE], a[unsafe_offset=A_STATE], 3 * p + ST_WORDS, vi_there(a, q, A_STATE))
            driver.natural()
        else:
            driver.run.load(driver.p[VO_C], a[unsafe_offset=A_PARAMS], driver.p[VS_PN], vi_there(a, q, A_PARAMS))
        driver.lost(0)
        driver.run.give(driver.p[VO_LOSS], 1, loss_at, there)
        if grads:
            driver.gradient()
            if of_state:
                driver.run.run[ST_STATE_PULL](3 * p + ST_WORDS, 0, 40, StepInts(1))
                driver.run.give(driver.p[VO_OUT], 3 * p + ST_WORDS, params_at, there)
            else:
                driver.run.give(driver.p[VO_GRAD], driver.p[VS_PN], params_at, there)
        if data:
            driver.data_gradient(0)
            driver.run.give(driver.p[VO_FULL], driver.p[VS_NF], args_at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    made.give_into(fields)
    f5_mint(fields^, result)


def _density(a: F5IntPtr, q: F5IntPtr, grads: Bool, result: Int) raises:
    """log_density, and log_density_and_grad (`grads`): the log joint at one point, AutoDelta's particle, as it is and not as a loss."""
    var where = String("mojolearn.infer.log_density")
    var model = _model_given(a, q, where)
    if model.data_size > 0:
        raise Error("ValueError: " + where + ": the model reads a minibatch of its rows, and its density would be a draw's: make a model of every row")
    var guide = ViGuide(GK_DELTA)
    guide.sites = sites_copy(model.sites)
    var settings = ViSettings()
    var lay = _loss_layout(model, guide, settings, 1, GK_DELTA)
    _data_counted(a, q, lay.p[VS_NF], where)
    vi_counted(a, q, A_PARAMS, lay.p[VS_PN], "sites", "the sites' numbers one behind another", where)
    var data = grads and lay.p[VS_NA] > 0
    var there = vi_there(a, q, A_ARGS) or vi_there(a, q, A_PARAMS)
    lay.p[VS_NATURAL] = 1
    var tail = List[Float32](length=3 * lay.p[VS_P], fill=Float32(0))
    tail.extend(tail_of(0))
    lay.hold(VO_STATE, tail)
    lay.room(VO_C, lay.p[VS_PN])
    lay_loss(lay, model, guide, settings, 1, data)
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var value_at = _answer(made, fields, "log_density", List[Int]())
    var sites_at = _answer(made, fields, "grad_sites", vi_shape(q, A_PARAMS)) if grads else 0
    var args_at = _answer(made, fields, "grad_args", vi_shape(q, A_ARGS)) if data else 0
    var driver = ViDriver(lay^, where)
    try:
        driver.model_programs(model, data, where)
        driver.run.load(driver.p[VO_ARGS], a[unsafe_offset=A_ARGS], driver.p[VS_NF], vi_there(a, q, A_ARGS))
        driver.run.load(driver.p[VO_C], a[unsafe_offset=A_PARAMS], driver.p[VS_PN], vi_there(a, q, A_PARAMS))
        driver.lost(0)
        driver.run.give(driver.p[VO_LP], 1, value_at, there)
        if grads:
            driver.fill(VO_OM, 1, -1)  # (the loss is minus the density: its gradient's weight turned)
            driver.gradient()
            driver.run.give(driver.p[VO_GRAD], driver.p[VS_PN], sites_at, there)
        if data:
            driver.data_gradient(0)
            driver.run.give(driver.p[VO_FULL], driver.p[VS_NF], args_at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    made.give_into(fields)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- a guide's draws


def _drawn(guide: ViGuide, seed: Int, samples: Int, quantiles: List[Float32], noise: Int) raises -> ViLayout:
    """The places of `samples` draws of a guide, or (`quantiles`: standard normal ones) of its points at them."""
    # (a Laplace approximation's parameters are a full covariance's)
    var kind = GK_FULL if guide.kind == GK_LAPLACE else guide.kind
    var lay = ViLayout(guide.sites, kind, guide.rank, _own_parameters(guide), guide.noise, samples)
    lay.p[VS_NATURAL] = 1
    var tail = List[Float32](length=3 * lay.p[VS_P], fill=Float32(0))
    tail.extend(tail_of(seed))
    lay.hold(VO_STATE, tail)
    if len(quantiles) > 0:
        lay.p[VS_MARGINAL] = 1
        lay.p[VS_NE] = 1
        lay.hold(VO_EPS, quantiles)
    lay.room(VO_C, max(lay.p[VS_P], lay.p[VS_PN]))
    lay_draws(lay, guide, noise)
    return lay^


def _spread(mut driver: ViDriver) raises:
    """The points of the call: x in VO_XS."""
    if driver.p[VS_MARGINAL] != 0:
        if driver.p[VS_P] > driver.p[VS_D]:
            driver.run.run[ST_DEVIATION](driver.p[VS_D], 0, 4 * driver.p[VS_D] + 8, StepInts())
    else:
        driver.noise(0)
    driver.spread()


def _levels(a: F5IntPtr, q: F5IntPtr, guide: ViGuide, of: Int, where: String) raises -> List[Float32]:
    """The standard normal quantiles of the levels asked for: 0 for the median, none for draws."""
    var made = List[Float32]()
    if of == _OF_SAMPLE:
        return made^
    if guide.kind == GK_PROGRAM:
        raise Error("ValueError: " + where + ": a caller's guide has no quantiles in closed form: take those of its draws (sample_posterior)")
    if of == _OF_MEDIAN:
        made.append(Float32(0))
        return made^
    if a[unsafe_offset=A_QUANTILES] == 0 or vi_count(a, q, A_QUANTILES) < 1:
        raise Error("TypeError: " + where + ": quantiles is required: the levels, each between 0 and 1")
    var levels = f5_lent[DType.float64](a[unsafe_offset=A_QUANTILES], vi_count(a, q, A_QUANTILES))
    for k in range(len(levels)):  # small-loop(the levels)
        if not (levels[k] > 0.0) or not (levels[k] < 1.0):
            raise Error("ValueError: " + where + ": quantiles must lie between 0 and 1, got " + String(levels[k]))
        made.append(Float32(normal_inv_cdf64(levels[k])))
    return made^


def _samples_of(q: F5IntPtr, where: String) raises -> Int:
    var samples = q[unsafe_offset=I_SAMPLES]
    if samples < 1 or samples > 2147483647:
        raise Error("ValueError: " + where + ": num_samples must be from 1 to 2147483647, got " + String(samples))
    return samples


def _points(a: F5IntPtr, q: F5IntPtr, of: Int, result: Int) raises:
    """guide_sample_posterior, guide_median and guide_quantiles."""
    var where = String("mojolearn.infer.") + ("guide_sample_posterior" if of == _OF_SAMPLE else ("guide_median" if of == _OF_MEDIAN else "guide_quantiles"))
    var guide = _guide_given(a, q, where)
    vi_counted(a, q, A_PARAMS, _parameter_numbers(guide), "params", "the guide's parameters", where)
    var levels = _levels(a, q, guide, of, where)
    var samples = _samples_of(q, where) if of == _OF_SAMPLE else len(levels)
    var lay = _drawn(guide, vi_seed(q, where), samples, levels, 0)
    var there = vi_there(a, q, A_PARAMS)
    var shape: List[Int] = [samples, lay.p[VS_X]]
    if of == _OF_MEDIAN:
        shape = _line(lay.p[VS_X])
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var at = _answer(made, fields, String("samples") if of == _OF_SAMPLE else (String("median") if of == _OF_MEDIAN else String("values")), shape)
    var driver = ViDriver(lay^, where)
    try:
        driver.guide_programs(guide, False, where)
        driver.run.load(driver.p[VO_C], a[unsafe_offset=A_PARAMS], driver.p[VS_PN], there)
        _spread(driver)
        driver.run.give(driver.p[VO_XS], samples * driver.p[VS_X], at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    made.give_into(fields)
    f5_mint(fields^, result)


def _state_pull(a: F5IntPtr, q: F5IntPtr, guide: ViGuide, where: String, result: Int) raises:
    """guide_vjp of='params': a gradient in the parameters as one in the state they came from."""
    if guide.kind == GK_LAPLACE:
        raise Error("ValueError: " + where + ": the scale of an AutoLaplaceApproximation is the model's curvature, whose derivative is a third one "
                    + "of the model's program: it is not offered")
    var p = _state_numbers(guide)
    var words = 3 * p + ST_WORDS
    vi_counted(a, q, A_STATE, words, "svi_state", "the state whose parameters they are", where)
    vi_counted(a, q, A_GIVEN, _parameter_numbers(guide), "grad", "the gradient in the parameters", where)
    var there = vi_there(a, q, A_STATE) or vi_there(a, q, A_GIVEN)
    var lay = ViLayout(guide.sites, guide.kind, guide.rank, _own_parameters(guide), guide.noise, 1)
    lay.room(VO_STATE, words)
    lay.room(VO_C, max(p, lay.p[VS_PN]))
    lay.room(VO_GU, max(p, lay.p[VS_PN]))
    lay.room(VO_GIVEN, lay.p[VS_PN])
    lay.p[VO_XS] = lay.p[VO_C]  # (AutoDelta's site values are its parameters, and the gradient given is one in them)
    lay.p[VO_GX] = lay.p[VO_GIVEN]
    lay.room(VO_OUT, words)
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var at = _answer(made, fields, "grad_params", vi_shape(q, A_STATE))  # (the schema's one answer, whatever `of` says)
    var driver = ViDriver(lay^, where)
    driver.run.load(driver.p[VO_STATE], a[unsafe_offset=A_STATE], words, vi_there(a, q, A_STATE))
    driver.run.load(driver.p[VO_GIVEN], a[unsafe_offset=A_GIVEN], driver.p[VS_PN], vi_there(a, q, A_GIVEN))
    driver.natural()
    if guide.kind == GK_DELTA:
        driver.run.run[ST_BACK_PULL](driver.p[VS_K], 0, 60 * driver.p[VS_X] // driver.p[VS_K], StepInts(1))
    driver.run.run[ST_STATE_PULL](words, 0, 40, StepInts())
    driver.run.give(driver.p[VO_OUT], words, at, there)
    driver.close()
    made.give_into(fields)
    f5_mint(fields^, result)


def _pull(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """guide_vjp."""
    var where = String("mojolearn.infer.guide_vjp")
    var guide = _guide_given(a, q, where)
    var of = q[unsafe_offset=I_OF]
    if of == _OF_PARAMS:
        _state_pull(a, q, guide, where, result)
        return
    vi_counted(a, q, A_PARAMS, _parameter_numbers(guide), "params", "the guide's parameters", where)
    var levels = _levels(a, q, guide, of, where)
    var samples = _samples_of(q, where) if of == _OF_SAMPLE else len(levels)
    if of == _OF_SAMPLE and guide.score:
        raise Error("ValueError: " + where + ": the draws of a guide with reparameterized=False have no derivative")
    var lay = _drawn(guide, vi_seed(q, where), samples, levels, 0)
    vi_counted(a, q, A_GIVEN, samples * lay.p[VS_X], "grad", "the gradient in the draws, the median or the quantiles", where)
    var there = vi_there(a, q, A_PARAMS) or vi_there(a, q, A_GIVEN)
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var at = _answer(made, fields, "grad_params", vi_shape(q, A_PARAMS))
    var driver = ViDriver(lay^, where)
    try:
        driver.guide_programs(guide, False, where)
        driver.run.load(driver.p[VO_C], a[unsafe_offset=A_PARAMS], driver.p[VS_PN], vi_there(a, q, A_PARAMS))
        driver.run.load(driver.p[VO_GX], a[unsafe_offset=A_GIVEN], samples * driver.p[VS_X], vi_there(a, q, A_GIVEN))
        if guide.kind != GK_PROGRAM:
            _spread(driver)
        driver.draws_pull(guide.kind != GK_PROGRAM)
        driver.run.give(driver.p[VO_GRAD], driver.p[VS_PN], at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    made.give_into(fields)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- a predictive program


def _predict(a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    """predictive, and predictive_vjp (`pulls`)."""
    var where = String("mojolearn.infer.predictive_vjp") if pulls else String("mojolearn.infer.Predictive")
    if q[unsafe_offset=I_PROGRAM] == 0:
        raise Error("TypeError: " + where + ": give program, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of the latent "
                    + "sites, then the data, then its own noise")
    var program = ViProgram()
    var programs = programs_of([q[unsafe_offset=I_PROGRAM]], ["program"], where)
    swap(program, programs[0])
    var na = vi_count(a, q, A_ARGS)
    var from_guide = a[unsafe_offset=A_SAMPLES] == 0
    var guide = ViGuide(GK_DELTA)
    var samples: Int
    if from_guide:
        if a[unsafe_offset=A_GUIDE] == 0 or a[unsafe_offset=A_PARAMS] == 0:
            raise Error("TypeError: " + where + ": give posterior_samples, or guide and params to draw num_samples from")
        guide = _guide_given(a, q, where)
        if pulls and guide.score:
            raise Error("ValueError: " + where + ": the draws of a guide with reparameterized=False have no derivative")
        samples = _samples_of(q, where)
        vi_counted(a, q, A_PARAMS, _parameter_numbers(guide), "params", "the guide's parameters", where)
    else:
        if a[unsafe_offset=A_GUIDE] != 0 or a[unsafe_offset=A_PARAMS] != 0:
            raise Error("ValueError: " + where + ": give posterior_samples, or guide and params, not both")
        if q[unsafe_offset=I_SAMPLES] != 0:
            raise Error("ValueError: " + where + ": num_samples is the count drawn from a guide: posterior_samples has its own")
        var shape = vi_shape(q, A_SAMPLES)
        if (len(shape) != 1 and len(shape) != 2) or f5_count(shape) < 1:
            raise Error("ValueError: " + where + ": posterior_samples must be (samples, the sites' numbers), or (samples,) for one number, got shape "
                        + f5_shape_text(shape))
        samples = shape[0]
        guide.sites.append(ViSite(SUP_REAL, shape[1] if len(shape) == 2 else 1))
    var x = sites_numbers(guide.sites)
    # the inputs: the sites and the data, whole; what is left is the program's noise
    var before = 0
    var at_data = False
    for k in range(len(program.inputs)):  # small-loop(the program's inputs)
        before += program.inputs[k]
        at_data = at_data or before == x + na
    var noise = program.words() - x - na
    var law = q[unsafe_offset=I_NOISE]
    if not at_data or noise < 0 or (noise > 0) != (law != 0):
        raise Error("ValueError: " + where + ": the program takes " + String(program.words()) + " numbers; the sites have " + String(x) + " and args "
                    + String(na) + ". Numbers of its own noise, in an input behind them, are named by noise='normal' or 'uniform'")
    var m = program.outputs
    var lay = _drawn(guide, vi_seed(q, where), samples, List[Float32](), noise)
    lay.p[VS_NA] = na
    lay.p[VS_NOISE] = noise
    lay.p[VS_M] = m
    lay.program(VS_PLAN_PREDICT, program)
    lay.widened()  # (the guide's own replays take the same room)
    lay.room(VO_ARGS, na)
    lay.room(VO_OUT, samples * m)
    # (a replay's whole points: vi/solve.mojo `predict`, `predict_pull`; a caller's guide's own is shorter)
    lay.room(VO_POINT, max(2 * (x + na), na + noise))
    if pulls:
        lay.room(VO_GIVEN, samples * m)
        lay.room(VO_GA, samples * na)
        lay.room(VO_FULL, na)
        vi_counted(a, q, A_GIVEN, samples * m, "grad", "the gradient in what predictive answers", where)
    var there = vi_there(a, q, A_ARGS) or vi_there(a, q, A_SAMPLES) or vi_there(a, q, A_PARAMS) or (pulls and vi_there(a, q, A_GIVEN))
    var fields = List[ResultArray]()
    var made = LentAnswers(there)
    var shape: List[Int] = [samples]
    if m != 1:
        shape.append(m)
    if pulls:
        shape = vi_shape(q, A_PARAMS if from_guide else A_SAMPLES)
    var first_at = _answer(made, fields, String("grad_samples") if pulls else String("samples"), shape)
    var args_at = _answer(made, fields, "grad_args", vi_shape(q, A_ARGS)) if pulls and na > 0 else 0
    var driver = ViDriver(lay^, where)
    try:
        if program.replayed:
            driver.at_predict = driver.opened(program, where, x + (na if pulls else 0))
        else:
            driver.work = 4 * program_work(program.plan)
        driver.run.load(driver.p[VO_ARGS], a[unsafe_offset=A_ARGS], na, vi_there(a, q, A_ARGS))
        if from_guide:
            driver.guide_programs(guide, False, where)
            driver.run.load(driver.p[VO_C], a[unsafe_offset=A_PARAMS], driver.p[VS_PN], vi_there(a, q, A_PARAMS))
            _spread(driver)
        else:
            driver.run.load(driver.p[VO_XS], a[unsafe_offset=A_SAMPLES], samples * x, vi_there(a, q, A_SAMPLES))
        driver.p[VS_UNIFORM] = 1 if law == 2 else 0  # (the guide's own noise is drawn)
        if pulls:
            driver.run.load(driver.p[VO_GIVEN], a[unsafe_offset=A_GIVEN], samples * m, vi_there(a, q, A_GIVEN))
            driver.predict_pull()
            if from_guide:
                driver.p[VS_UNIFORM] = 1 if guide.uniform else 0
                driver.draws_pull(noise == 0)
                driver.run.give(driver.p[VO_GRAD], driver.p[VS_PN], first_at, there)
            else:
                driver.run.give(driver.p[VO_GX], samples * x, first_at, there)
            driver.run.give(driver.p[VO_FULL], na, args_at, there)
        else:
            driver.predict()
            driver.run.give(driver.p[VO_OUT], samples * m, first_at, there)
        driver.close()
    except problem:
        driver.asked.close()
        raise problem^
    made.give_into(fields)
    f5_mint(fields^, result)


def vi_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                   sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.vi.functions.v1" (module note)."""
    try:
        if na != VI_FN_ADDRESSES or np != VI_FN_INTS or nf != VI_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn vi entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == VI_FN_MODEL:
            var model = admit_model(a, q, "mojolearn.infer.Model")
            _packed("model", model.packed(), result)
        elif operation == VI_FN_GUIDE:
            var where = String("mojolearn.infer: a guide")
            var model = _model_given(a, q, where)
            var guide = admit_guide(a, q, f, model, where)
            _packed("guide", guide.packed(), result)
        elif operation == VI_FN_INIT:
            _init(a, q, result)
        elif operation == VI_FN_UPDATE:
            _train(a, q, f, 1, False, result)
        elif operation == VI_FN_RUN:
            _train(a, q, f, q[unsafe_offset=I_STEPS], True, result)
        elif operation == VI_FN_EVALUATE:
            _loss(a, q, f, True, False, result)
        elif operation == VI_FN_PARAMS:
            _params(a, q, result)
        elif operation == VI_FN_LOSS:
            _loss(a, q, f, False, False, result)
        elif operation == VI_FN_LOSS_GRAD:
            _loss(a, q, f, False, True, result)
        elif operation == VI_FN_SAMPLE:
            _points(a, q, _OF_SAMPLE, result)
        elif operation == VI_FN_MEDIAN:
            _points(a, q, _OF_MEDIAN, result)
        elif operation == VI_FN_QUANTILES:
            _points(a, q, _OF_QUANTILES, result)
        elif operation == VI_FN_PULL:
            _pull(a, q, result)
        elif operation == VI_FN_PREDICT:
            _predict(a, q, False, result)
        elif operation == VI_FN_PREDICT_PULL:
            _predict(a, q, True, result)
        elif operation == VI_FN_EVALUATE_GRAD:
            _loss(a, q, f, True, True, result)
        elif operation == VI_FN_DENSITY:
            _density(a, q, False, result)
        elif operation == VI_FN_DENSITY_GRAD:
            _density(a, q, True, result)
        elif operation == VI_FN_RUN_PULL:
            _run_pull(a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn vi entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
