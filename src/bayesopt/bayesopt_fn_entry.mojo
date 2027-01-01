# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.bayesopt behind the C interface: the table "mojolearn.bayesopt.functions.v1" (core/schema/functions/bayesopt.json), with BoTorch's names.

  1 single_task_gp    the fit of a process, as one array           2 posterior        its mean, variance and covariance
  3 posterior_vjp     the pull of gradients in those three         4 gp_hyperparameters
  5 the acquisition functions (I_KIND), each as one array          6 acqf_value       7 acqf_vjp
  8 optimize_acqf     9 optimize_acqf_discrete
 10 make_optimizer    11 suggest    12 observe    13 best          14 bayes_opt
 15 single_task_gp_vjp   16 acqf_model_vjp   17 optimize_acqf_vjp   18 suggest_vjp

THE REQUEST: bayesopt/admit.mojo names every word. The work is float64 on every column; the answers of the points' size are float32, a model and an
acquisition function float64. Of a call that was lent an array on the device they stay there. Python-free; no state; each function of this file
once per call."""
from core.device_lent import LentAnswers
from core.lent_options import lent_options
from core.fn_entry_kit import field_i64
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.d64_words import dlog, dv, dw
from randstreams.stream import rs_stream, rs_u32_at
from bayesopt.acquire import BoAsk, BoHead, BoSeek, bo_front_boxes, bo_make_on, bo_optimize_on, bo_posterior_on, bo_value_on
from bayesopt.admit import (
    A_PARTS, A_REF, F_ALPHA, A_ACQF, A_AVOID, A_BOUNDS, A_CHOICES, A_OPTIONS, A_OPTION_KEYS, I_MOST, I_OPTION_BYTES, I_OPTION_COUNT, I_PRUNE, I_VALUES, A_FRONT, A_GRAD, A_GRAD_COVARIANCE, A_GRAD_VARIANCE, A_LENGTHS, A_LIMITS, A_MODEL, A_PENDING, A_STARTS, A_STATE, A_X,
    A_Y, A_YVAR, BO_FN_ADDRESSES, BO_FN_FLOATS, BO_FN_INTS, F_BEST, F_BETA, F_ETA, F_NOISE, F_SCALE, F_TAU_MAX, F_TAU_RELU, I_ACQUISITION,
    I_BEST_ONLY, I_COVARIANCE, I_FAT, I_HANDLE, I_INITIAL, I_KERNEL, I_KIND, I_MAXIMIZE, I_MAXITER, I_NOISE, I_NOISE_GIVEN, I_NORMALIZE, I_OBJECTIVE,
    I_PRIOR, I_Q, I_RAW, I_RESTARTS, I_SAMPLES, I_SCALE_GIVEN, I_SEQUENTIAL, I_STANDARDIZE, I_TURNS, I_UNIQUE, I_WRT, bo_batches, bo_bounds, bo_count,
    bo_doubles_of, bo_finite, bo_head_of, bo_limited, bo_limits, bo_model_shape, bo_numbers, bo_required, bo_rows, bo_seed, bo_shape, bo_singles_of,
    bo_there,
)
from optimize.word_column import WordColumn
from bayesopt.column import BoDevice, BoHost
from bayesopt.fit import BoFit, BoGiven, bo_fit_on
from bayesopt.fit_pull import bo_fit_pull_on
from bayesopt.loop import (
    RS_ACQUISITION, RS_BETA, RS_D, RS_INITIAL, RS_LEN, RS_LIMITED, RS_M, RS_MAXIMIZE, RS_N, RS_RAW, RS_RESTARTS, RS_SEED_HIGH, RS_SEED_LOW,
    BoRecord, bo_closed_on, bo_discrete_on, bo_greedy_on, bo_incumbent_on, bo_prune_on, bo_suggest_bar_on, bo_suggest_on,
)
from bayesopt.model_pull import bo_front_bar_on, bo_optimum_bar_on, bo_posterior_bar_on, bo_value_bar_on
from bayesopt.words import (
    AH_CELLS, AH_GOALS, AK_EHVI, AK_Q_EHVI, AK_Q_NEHVI, AK_Q_NPAREGO, VOLUME_MOST_Q,
    AH_BEST, AH_BETA, AH_D, AH_ETA, AH_F, AH_FAT, AH_FB, AH_GIVEN, AH_KIND, AH_LIMITED, AH_M, AH_N, AH_OBJECTIVE, AH_S, AH_SIGN, AH_TAU_MAX, AH_TAU_RELU,
    AK_CEI, AK_KG, AK_LOG_CEI, AK_Q_EI, AK_Q_LOG_EI, AK_Q_NEI, AK_Q_UCB, AK_UCB, MR_MEAN, MR_NOISE, MR_SCALE, MR_VALUE, model_cols, model_rows, model_words,
)

comptime BO_FN_ABI = "mojolearn.bayesopt.functions.v1"
comptime BO_FN_FIT = 1
comptime BO_FN_POSTERIOR = 2
comptime BO_FN_POSTERIOR_VJP = 3
comptime BO_FN_NUMBERS = 4
comptime BO_FN_MAKE = 5
comptime BO_FN_VALUE = 6
comptime BO_FN_VALUE_VJP = 7
comptime BO_FN_OPTIMIZE = 8
comptime BO_FN_DISCRETE = 9
comptime BO_FN_BEGIN = 10
comptime BO_FN_SUGGEST = 11
comptime BO_FN_OBSERVE = 12
comptime BO_FN_BEST = 13
comptime BO_FN_LOOP = 14
comptime BO_FN_FIT_VJP = 15
comptime BO_FN_MAKE_VJP = 16
comptime BO_FN_OPTIMIZE_VJP = 17
comptime BO_FN_SUGGEST_VJP = 18
comptime BO_FN_OPERATION_COUNT = 19  # one past the highest code
comptime BO_FN_OPERATIONS = "1 single_task_gp -;2 posterior -;3 posterior_vjp -;4 gp_hyperparameters -;5 make_acqf -;6 acqf_value -;7 acqf_vjp -;8 optimize_acqf -;9 optimize_acqf_discrete -;10 make_optimizer -;11 suggest -;12 observe -;13 best -;14 bayes_opt -;15 single_task_gp_vjp -;16 acqf_model_vjp -;17 optimize_acqf_vjp -;18 suggest_vjp -"

comptime _MOST_ITERATIONS = 100000
comptime _MOST_SAMPLES = 65536
comptime _MOST_RAW = 1048576

comptime _where_root = "mojolearn.bayesopt."


struct _Answers(Movable):
    """The answers of a call: a field of the RESULT each, or device words of the call's."""

    var made: LentAnswers
    var fields: List[ResultArray]

    def __init__(out self, there: Bool):
        self.made = LentAnswers(there)
        self.fields = List[ResultArray]()

    def add(mut self, name: String, shape: List[Int], wide: Bool) raises -> BoGiven:
        """One more, and where it is written."""
        var dtype = MEMBER_F64 if wide else MEMBER_F32
        if self.made.there and f5_count(shape) > 0:
            return BoGiven(self.made.make(name.copy(), dtype, shape, (8 if wide else 4) * f5_count(shape), len(self.fields)), wide, True)
        var field = f5_field(name, dtype, shape, False)
        var at = f5_addr(field)
        self.fields.append(field^)
        return BoGiven(at, wide, False)

    def mint(mut self, result: Int) raises:
        var own = List[ResultArray]()
        swap(own, self.fields)
        self.made.give_into(own)
        f5_mint(own^, result)


def _line(name: String, values: List[Float32], shape: List[Int]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_F32, shape, False)
    f5_fill(field, values)
    return field^


def _wide_line(name: String, values: List[Float64], shape: List[Int]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_F64, shape, False)
    f5_fill(field, values)
    return field^


# ---------------------------------------------------------------- the process


def _outcomes(q: F5IntPtr, k: Int, name: String, n: Int, where: String) raises -> Int:
    """The outputs of an (n, m) array."""
    var shape = bo_shape(q, k)
    if len(shape) != 2 or shape[0] != n or shape[1] < 1:
        raise Error("ValueError: " + where + ": " + name + " must hold a row of outcomes for each of the " + String(n) + " points, (" + String(n)
                    + ", m), got shape " + f5_shape_text(shape))
    return shape[1]


def _asked_fit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> BoFit:
    """What a fit and its gradient are asked: the data and the settings."""
    bo_required(a, A_X, "train_X", where)
    bo_required(a, A_Y, "train_Y", where)
    var shape = bo_shape(q, A_X)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise Error("ValueError: " + where + ": train_X must be the points, (n, d), got shape " + f5_shape_text(shape))
    var n = shape[0]
    var d = shape[1]
    var m = _outcomes(q, A_Y, "train_Y", n, where)
    if m * model_rows(n) > 2147483647 // model_cols(n, d):
        raise Error("ValueError: " + where + ": a model of " + String(n) + " points and " + String(m) + " outcomes passes 2147483647 numbers")
    var x = bo_singles_of(a, q, A_X)
    var y = bo_singles_of(a, q, A_Y)
    bo_finite(x, n * d, "train_X", where)
    bo_finite(y, n * m, "train_Y", where)
    var g = BoFit(n, d, m, x, y)
    g.kernel = q[unsafe_offset=I_KERNEL]
    g.prior = q[unsafe_offset=I_PRIOR] != 0
    g.standardize = q[unsafe_offset=I_STANDARDIZE] != 0
    g.normalize = q[unsafe_offset=I_NORMALIZE] != 0
    if a[unsafe_offset=A_YVAR] != 0:
        if _outcomes(q, A_YVAR, "train_Yvar", n, where) != m:
            raise Error("ValueError: " + where + ": train_Yvar must have the shape of train_Y, " + f5_shape_text(bo_shape(q, A_Y)) + ", got "
                        + f5_shape_text(bo_shape(q, A_YVAR)))
        g.noise = bo_singles_of(a, q, A_YVAR)
        bo_finite(g.noise, n * m, "train_Yvar", where)
    if a[unsafe_offset=A_BOUNDS] != 0:
        if not g.normalize:
            raise Error("ValueError: " + where + ": bounds are the box input_transform='normalize' scales the variables by, and it is None")
        var bounds = bo_bounds(a, q, d, where)
        for j in range(2 * d):  # small-loop(the variables)
            g.box.append(bounds[j] - bounds[j - d] if j >= d else bounds[j])
    if a[unsafe_offset=A_LENGTHS] != 0:
        var count = f5_count(bo_shape(q, A_LENGTHS))
        if count != 1 and count != d:
            raise Error("ValueError: " + where + ": lengthscale must be one number or one for each of the " + String(d) + " variables, got "
                        + String(count))
        var given = bo_numbers(bo_doubles_of(a, q, A_LENGTHS), count)
        for j in range(d):  # small-loop(the variables)
            g.held.append(given[j if count == d else 0])
        g.held.append(f[unsafe_offset=F_SCALE] if q[unsafe_offset=I_SCALE_GIVEN] != 0 else 1.0)
        g.held.append(f[unsafe_offset=F_NOISE] if q[unsafe_offset=I_NOISE_GIVEN] != 0 else 1.0e-4)
        for j in range(d + 2):  # small-loop(the numbers that are held)
            if not (g.held[j] > 0.0) or g.held[j] - g.held[j] != 0.0:
                raise Error("ValueError: " + where + ": lengthscale, outputscale and noise must be positive numbers")
        if g.noise.address != 0 and q[unsafe_offset=I_NOISE_GIVEN] != 0:
            raise Error("ValueError: " + where + ": train_Yvar and noise both give the observations' variance: give one of them")
    elif q[unsafe_offset=I_SCALE_GIVEN] != 0 or q[unsafe_offset=I_NOISE_GIVEN] != 0:
        raise Error("ValueError: " + where + ": outputscale and noise are held together with lengthscale: give it too, or none of them, for a fit")
    return g^


def _fit[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "SingleTaskGP"
    var g = _asked_fit(a, q, f, where)
    g.maxiter = bo_count(q, I_MAXITER, "maxiter", 1, _MOST_ITERATIONS, where)
    var answers = _Answers(g.x.there or g.y.there or g.noise.there)
    var to = answers.add("model", [g.m, model_rows(g.n), model_cols(g.n, g.d)], True)
    bo_fit_on[C](g, to.address, to.there, where)
    answers.mint(result)


def _fit_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The four gradients, an empty array for an argument that was not given."""
    var where = String(_where_root) + "single_task_gp_vjp"
    var g = _asked_fit(a, q, f, where)
    var shape = bo_model_shape(a, q, where)
    var wanted: List[Int] = [g.m, model_rows(g.n), model_cols(g.n, g.d)]
    if shape.m != g.m or shape.n != g.n or shape.d != g.d:
        raise Error("ValueError: " + where + ": model must be the one fitted to these points and outcomes, " + f5_shape_text(wanted) + ", got shape "
                    + f5_shape_text(bo_shape(q, A_MODEL)))
    bo_required(a, A_GRAD, "grad_model", where)
    var bar = _shaped(a, q, A_GRAD, "grad_model", wanted, where)
    var model = bo_doubles_of(a, q, A_MODEL)
    var sought = a[unsafe_offset=A_LENGTHS] == 0
    var lengths = 0 if sought else f5_count(bo_shape(q, A_LENGTHS))
    var answers = _Answers(g.x.there or g.y.there or g.noise.there or bar.there or model.there)
    var to_x = answers.add("grad_train_X", [g.n, g.d], False)
    var to_y = answers.add("grad_train_Y", [g.n, g.m], False)
    var to_noise = answers.add("grad_train_Yvar", [g.n if g.noise.address != 0 else 0, g.m], False)
    var to_lengths = answers.add("grad_lengthscale", List[Int](length=1, fill=lengths), False)
    bo_fit_pull_on[C](g, sought, model, bar, to_x, to_y, to_noise if g.noise.address != 0 else BoGiven(), to_lengths if lengths > 0 else BoGiven(),
                      lengths, where)
    answers.mint(result)


def _numbers[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The fitted numbers: of each output the model's last three rows, where they lie."""
    var where = String(_where_root) + "SingleTaskGP"
    var g = bo_model_shape(a, q, where)
    var model = bo_doubles_of(a, q, A_MODEL)
    var cols = model_cols(g.n, g.d)
    var answers = _Answers(model.there)
    var lengths = answers.add("lengthscale", [g.m, g.d], False)
    var names: List[String] = ["outputscale", "noise", "mean", "mll"]
    var rows: List[Int] = [0, 0, 0, 1]
    var places: List[Int] = [MR_SCALE, MR_NOISE, MR_MEAN, MR_VALUE]
    var to = List[BoGiven]()
    for k in range(4):  # small-loop(the four numbers)
        to.append(answers.add(names[k], [g.m], False))
    var c = C(3 * cols, 1)
    for o in range(g.m):  # small-loop(the outputs)
        c.load(0, model.past((o * model_rows(g.n) + g.n) * cols).address, 3 * cols, model.wide, model.there)
        c.give(2 * cols, g.d, lengths.past(o * g.d).address, False, lengths.there)
        for k in range(4):  # small-loop(the four numbers)
            c.give(rows[k] * cols + g.d + places[k], 1, to[k].past(o).address, False, to[k].there)
        c.finish()
    answers.mint(result)


def _joined(lead: List[Int], tail: List[Int]) -> List[Int]:
    var shape = lead.copy()
    shape.extend(tail.copy())
    return shape^


def _posterior[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "posterior"
    var g = bo_model_shape(a, q, where)
    var points = bo_batches(a, q, A_X, "X", g.d, where)
    var x = bo_singles_of(a, q, A_X)
    var model = bo_doubles_of(a, q, A_MODEL)
    var covariance = q[unsafe_offset=I_COVARIANCE] != 0
    var answers = _Answers(x.there or model.there)
    # (without covariances a point is a batch of its own)
    var ask = BoAsk(points.b if covariance else points.b * points.q, points.q if covariance else 1, x)
    ask.noise = q[unsafe_offset=I_NOISE] != 0
    ask.mean = answers.add("mean", _joined(points.lead, [points.q, g.m]), False)
    ask.variance = answers.add("variance", _joined(points.lead, [points.q, g.m]), False)
    if covariance:
        ask.covariance = answers.add("covariance", _joined(points.lead, [g.m, points.q, points.q]), False)
    bo_posterior_on[C](model, g.m, g.n, g.d, ask)
    answers.mint(result)


def _shaped(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, wanted: List[Int], where: String) raises -> BoGiven:
    """Array k, a gradient of the shape `wanted`, or none."""
    if a[unsafe_offset=k] != 0 and f5_shape_text(bo_shape(q, k)) != f5_shape_text(wanted):
        raise Error("ValueError: " + where + ": " + name + " must have the shape " + f5_shape_text(wanted) + ", got "
                    + f5_shape_text(bo_shape(q, k)))
    return bo_singles_of(a, q, k)


def _posterior_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "posterior_vjp"
    var g = bo_model_shape(a, q, where)
    var points = bo_batches(a, q, A_X, "X", g.d, where)
    var x = bo_singles_of(a, q, A_X)
    var model = bo_doubles_of(a, q, A_MODEL)
    var each = _joined(points.lead, [points.q, g.m])
    var mean = _shaped(a, q, A_GRAD, "grad_mean", each, where)
    var variance = _shaped(a, q, A_GRAD_VARIANCE, "grad_variance", each, where)
    var covariance = _shaped(a, q, A_GRAD_COVARIANCE, "grad_covariance", _joined(points.lead, [g.m, points.q, points.q]), where)
    if mean.address == 0 and variance.address == 0 and covariance.address == 0:
        raise Error("TypeError: " + where + ": give grad_mean, grad_variance or grad_covariance")
    var whole = covariance.address != 0
    var answers = _Answers(x.there or model.there or mean.there or variance.there or covariance.there)
    var ask = BoAsk(points.b if whole else points.b * points.q, points.q if whole else 1, x)
    ask.pulls = True
    ask.noise = q[unsafe_offset=I_NOISE] != 0
    ask.mean = mean
    ask.variance = variance
    ask.covariance = covariance
    if q[unsafe_offset=I_WRT] != 0:
        ask.to = answers.add("gradient", bo_shape(q, A_MODEL), False)
        bo_posterior_bar_on[C](model, g.m, g.n, g.d, ask)
    else:
        ask.to = answers.add("gradient", bo_shape(q, A_X), False)
        bo_posterior_on[C](model, g.m, g.n, g.d, ask)
    answers.mint(result)


# ---------------------------------------------------------------- the acquisition functions


def _acqf_name(kind: Int) -> String:
    var names: List[String] = ["PosteriorMean", "ProbabilityOfImprovement", "ExpectedImprovement", "LogExpectedImprovement", "UpperConfidenceBound",
                               "ConstrainedExpectedImprovement", "LogConstrainedExpectedImprovement", "ExpectedHypervolumeImprovement",
                               "KnowledgeGradient", "qExpectedImprovement", "qLogExpectedImprovement", "qUpperConfidenceBound",
                               "qNoisyExpectedImprovement", "qNParEGO", "qExpectedHypervolumeImprovement", "qNoisyExpectedHypervolumeImprovement"]
    return names[kind].copy()


def _goals(a: F5IntPtr, q: F5IntPtr, mut head: BoHead, where: String) raises -> BoGiven:
    """What a function of several objectives is asked: the reference point, or the weights of a random scalarization, on the host; the boxes of a
    front that is given, where they lie."""
    var kind = head.whole(AH_KIND)
    var m = head.whole(AH_M)
    if kind == AK_Q_NPAREGO:
        var goals = m
        if a[unsafe_offset=A_REF] != 0:
            goals = f5_count(bo_shape(q, A_REF))
            head.goals = bo_numbers(bo_doubles_of(a, q, A_REF), goals)
        else:
            # (uniform on the simplex: exponentials over their sum, of the function's own stream)
            var stream = rs_stream(head.seed(), UInt64(0xA0000000) << 32)
            var total = 0.0
            for e in range(goals):  # small-loop(the objectives)
                var v = -dv(dlog(dw((Float64(Int(rs_u32_at(stream, UInt64(e)))) + 0.5) / 4294967296.0)))
                head.goals.append(v)
                total += v
            for e in range(goals):  # small-loop(the objectives)
                head.goals[e] = head.goals[e] / total
        if goals < 2 or goals > m:
            raise Error("ValueError: " + where + ": the scalarization takes from 2 to the model's " + String(m) + " outcomes, got " + String(goals))
        for e in range(goals):  # small-loop(the objectives)
            if not (head.goals[e] >= 0.0) or head.goals[e] - head.goals[e] != 0.0:
                raise Error("ValueError: " + where + ": scalarization_weights must be finite numbers of at least 0")
        head.numbers[AH_GOALS] = Float64(goals)
        return BoGiven()
    bo_required(a, A_REF, "ref_point", where)
    var goals = f5_count(bo_shape(q, A_REF))
    if goals < 2 or goals > m:
        raise Error("ValueError: " + where + ": ref_point must hold a number for each objective, from 2 to the model's " + String(m) + " outcomes, got "
                    + String(goals))
    head.goals = bo_numbers(bo_doubles_of(a, q, A_REF), goals)
    for e in range(goals):  # small-loop(the objectives)
        if head.goals[e] - head.goals[e] != 0.0:
            raise Error("ValueError: " + where + ": ref_point must hold finite numbers")
    head.numbers[AH_GOALS] = Float64(goals)
    if kind == AK_Q_NEHVI:
        head.numbers[AH_CELLS] = Float64(bo_front_boxes(head.whole(AH_F), goals, head.whole(AH_S), where))
        return BoGiven()
    bo_required(a, A_PARTS, "partitioning", where)
    var shape = bo_shape(q, A_PARTS)
    if len(shape) != 3 or shape[0] != 2 or shape[1] < 1 or shape[1] > (1 << 26) or shape[2] != goals:
        raise Error("ValueError: " + where + ": partitioning must hold the lower and the upper corners of the boxes, (2, boxes, " + String(goals)
                    + "), as moo.nondominated_partitioning answers them, got shape " + f5_shape_text(shape))
    head.numbers[AH_CELLS] = Float64(shape[1])
    return bo_doubles_of(a, q, A_PARTS)


def _together(head: BoHead, q: Int, sequential: Bool, where: String) raises:
    """The refusals of the functions whose cost or whose front sets how their points are asked."""
    var kind = head.whole(AH_KIND)
    if kind != AK_Q_EHVI and kind != AK_Q_NEHVI:
        return
    if kind == AK_Q_EHVI:
        # (its pending points, the ones a sequential search has found among them, are members of every batch)
        var waiting = head.whole(AH_F)
        if q + waiting > VOLUME_MOST_Q:
            raise Error("ValueError: " + where + ": " + _acqf_name(kind) + " values at most " + String(VOLUME_MOST_Q) + " points together, the pending "
                        + "ones among them, for its cost doubles with each, got q = " + String(q) + " and " + String(waiting)
                        + " pending; qNoisyExpectedHypervolumeImprovement finds more with sequential=True")
    elif not sequential and q > VOLUME_MOST_Q:
        raise Error("ValueError: " + where + ": " + _acqf_name(kind) + " values at most " + String(VOLUME_MOST_Q) + " points together, for its cost "
                    + "doubles with each, got q = " + String(q) + "; take sequential=True for more")


def _make[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var kind = q[unsafe_offset=I_KIND]
    var where = String(_where_root) + _acqf_name(kind)
    var g = bo_model_shape(a, q, where)
    var head = BoHead(kind, g.m, g.n, g.d)
    head.numbers[AH_OBJECTIVE] = Float64(bo_count(q, I_OBJECTIVE, "objective_index", 0, g.m - 1, where))
    head.numbers[AH_SIGN] = 1.0 if q[unsafe_offset=I_MAXIMIZE] != 0 else -1.0
    var best = f[unsafe_offset=F_BEST]
    if best - best != 0.0:
        raise Error("ValueError: " + where + ": best_f must be a finite number")
    head.numbers[AH_BEST] = best
    var beta = f[unsafe_offset=F_BETA]
    if (kind == AK_UCB or kind == AK_Q_UCB) and (not (beta >= 0.0) or beta - beta != 0.0):
        raise Error("ValueError: " + where + ": beta must be a finite number of at least 0, got " + String(beta))
    head.numbers[AH_BETA] = beta
    head.limits = bo_limits(a, q, g.m, 0, "constraints", where)
    var limited = bo_limited(head.limits)
    head.numbers[AH_LIMITED] = 1.0 if limited else 0.0
    if (kind == AK_CEI or kind == AK_LOG_CEI) and not limited:
        raise Error("ValueError: " + where + ": constraints must bound an outcome; without one take ExpectedImprovement")
    var baseline = BoGiven()
    var pending = BoGiven()
    if kind >= AK_KG:
        head.numbers[AH_S] = Float64(bo_count(q, I_SAMPLES, "num_samples", 1, _MOST_SAMPLES, where))
        head.set_seed(bo_seed(q, where))
        var front = 0
        if kind == AK_KG or kind == AK_Q_NEI or kind == AK_Q_NEHVI or kind == AK_Q_NPAREGO:
            var name = String("X_discrete") if kind == AK_KG else String("X_baseline")
            bo_required(a, A_FRONT, name, where)
            front = bo_rows(a, q, A_FRONT, name, g.d, where)
            if front < 1:
                raise Error("ValueError: " + where + ": " + name + " holds no point")
            baseline = bo_singles_of(a, q, A_FRONT)
        if kind == AK_KG and g.m != 1:
            raise Error("ValueError: " + where + ": the knowledge gradient takes a model of one outcome, got " + String(g.m))
        var waiting = bo_rows(a, q, A_PENDING, "X_pending", g.d, where)
        if waiting > 0:
            pending = bo_singles_of(a, q, A_PENDING)
        head.numbers[AH_F] = Float64(front + waiting)
        head.numbers[AH_FB] = Float64(front)
    var volume = BoGiven()
    if kind == AK_EHVI or kind >= AK_Q_NPAREGO:
        volume = _goals(a, q, head, where)
        _together(head, 1, False, where)  # (the pending points leave room for one more)
        if kind == AK_Q_EHVI and head.whole(AH_F) > 0 and head.whole(AH_GOALS) * head.whole(AH_F) > (1 << 26) // head.whole(AH_S):
            raise Error("ValueError: " + where + ": the samples of the pending points pass what one call keeps: take fewer num_samples")
        if kind == AK_Q_NPAREGO:
            head.goals.append(f[unsafe_offset=F_ALPHA])
            if not (head.goals[len(head.goals) - 1] >= 0.0) or f[unsafe_offset=F_ALPHA] - f[unsafe_offset=F_ALPHA] != 0.0:
                raise Error("ValueError: " + where + ": alpha must be a finite number of at least 0")
    if kind >= AK_Q_EI:
        head.numbers[AH_FAT] = 1.0 if q[unsafe_offset=I_FAT] != 0 else 0.0
        var settings: List[Int] = [F_ETA, F_TAU_MAX, F_TAU_RELU]
        var fields: List[Int] = [AH_ETA, AH_TAU_MAX, AH_TAU_RELU]
        var names: List[String] = ["eta", "tau_max", "tau_relu"]
        for k in range(3):  # small-loop(the three smoothings, those the function takes)
            if kind == AK_Q_UCB or (k > 0 and kind != AK_Q_LOG_EI) or kind >= AK_Q_EHVI:
                continue
            var v = f[unsafe_offset=settings[k]]
            if not (v > 0.0) or v - v != 0.0:
                raise Error("ValueError: " + where + ": " + names[k] + " must be a positive number, got " + String(v))
            head.numbers[fields[k]] = v
    var model = bo_doubles_of(a, q, A_MODEL)
    if kind == AK_Q_NEI and q[unsafe_offset=I_PRUNE] != 0:
        bo_prune_on[C](head, model, baseline, where)
    var answers = _Answers(model.there or baseline.there or pending.there or volume.there)
    var to = answers.add("acq_function", List[Int](length=1, fill=head.words()), True)
    bo_make_on[C](head, model, BoGiven(), 0, baseline, pending, volume, to.address, to.there, where)
    answers.mint(result)


def _one_point(head: BoHead, q: Int, where: String) raises:
    var kind = head.whole(AH_KIND)
    if kind < AK_Q_EI and q != 1:
        raise Error("ValueError: " + where + ": " + _acqf_name(kind) + " values one point at a time (q = 1), got q = " + String(q)
                    + "; take a q-batch function, whose name begins with q, for several")


def _value[C: WordColumn](a: F5IntPtr, q: F5IntPtr, pulls: Bool, result: Int) raises:
    var where = String(_where_root) + ("acqf_vjp" if pulls else "acqf_value")
    var head = bo_head_of(a, q, where)
    var points = bo_batches(a, q, A_X, "X", head.whole(AH_D), where)
    _one_point(head, points.q, where)
    _together(head, points.q, False, where)
    if pulls and q[unsafe_offset=I_WRT] != 0 and head.whole(AH_KIND) >= AK_Q_NPAREGO:
        raise Error("NotImplementedError: " + where + ": " + _acqf_name(head.whole(AH_KIND)) + " has no gradient in its array: the boxes and the "
                    + "scalarization made of its front are constants; its gradient in X is served")
    var x = bo_singles_of(a, q, A_X)
    var acqf = bo_doubles_of(a, q, A_ACQF)
    var shape = points.lead.copy()
    if len(shape) == 0:
        shape.append(1)
    var given = BoGiven()
    if pulls:
        bo_required(a, A_GRAD, "grad_outputs", where)
        given = _shaped(a, q, A_GRAD, "grad_outputs", shape, where)
    var answers = _Answers(x.there or acqf.there or given.there)
    if pulls and q[unsafe_offset=I_WRT] != 0:
        var whole = answers.add("gradient", bo_shape(q, A_ACQF), False)
        bo_value_bar_on[C](head, acqf, x, points.b, points.q, given, whole, where)
        answers.mint(result)
        return
    var to = answers.add("gradient", bo_shape(q, A_X), False) if pulls else answers.add("value", shape, False)
    bo_value_on[C](head, acqf, x, points.b, points.q, given, to, where)
    answers.mint(result)


def _make_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "acqf_model_vjp"
    var head = bo_head_of(a, q, where)
    if head.whole(AH_KIND) >= AK_Q_NPAREGO:
        raise Error("NotImplementedError: " + where + ": " + _acqf_name(head.whole(AH_KIND)) + " has no gradient in its array, so none in the model "
                    + "and the points it was made of; its gradient in X is served")
    var acqf = bo_doubles_of(a, q, A_ACQF)
    bo_required(a, A_GRAD, "grad_acq_function", where)
    var bar = _shaped(a, q, A_GRAD, "grad_acq_function", bo_shape(q, A_ACQF), where)
    var n = head.whole(AH_N)
    var d = head.whole(AH_D)
    var f = head.whole(AH_GIVEN)
    var answers = _Answers(acqf.there or bar.there)
    var to_model = answers.add("grad_model", [head.whole(AH_M), model_rows(n), model_cols(n, d)], False)
    var to_points = answers.add("grad_points", [f, d], False)
    bo_front_bar_on[C](head, acqf, bar, to_model, to_points if f > 0 else BoGiven())
    answers.mint(result)


def _optimize_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "optimize_acqf_vjp"
    var head = bo_head_of(a, q, where)
    var d = head.whole(AH_D)
    if head.whole(AH_KIND) >= AK_KG:
        raise Error("NotImplementedError: " + where + ": the point where " + _acqf_name(head.whole(AH_KIND)) + " is largest has no derivative: it is a "
                    + "mean of largest outcomes over samples, whose slope has corners; take a function of one point in closed form")
    var wanted: List[Int] = [1, d]
    bo_required(a, A_X, "candidates", where)
    bo_required(a, A_GRAD, "grad_candidates", where)
    var x = _shaped(a, q, A_X, "candidates", wanted, where)
    var given = _shaped(a, q, A_GRAD, "grad_candidates", wanted, where)
    bo_finite(x, d, "candidates", where)
    var acqf = bo_doubles_of(a, q, A_ACQF)
    var answers = _Answers(acqf.there or x.there or given.there)
    var to = answers.add("gradient", bo_shape(q, A_ACQF), False)
    bo_optimum_bar_on[C](head, acqf, bo_numbers(x, d), bo_numbers(given, d), bo_bounds(a, q, d, where), to, where)
    answers.mint(result)


def _options(a: F5IntPtr, q: F5IntPtr, mut seek: BoSeek, where: String) raises:
    """The settings of optimize_acqf's dict, over the arguments of the same names."""
    var given = lent_options(a[unsafe_offset=A_OPTIONS], a[unsafe_offset=A_OPTION_KEYS], q[unsafe_offset=I_OPTION_COUNT], q[unsafe_offset=I_OPTION_BYTES])
    for k in range(len(given.keys)):  # small-loop(the options given)
        var name = given.keys[k].copy()
        var v = given.values[k]
        var least = 0.0 if name == "seed" else 1.0
        var most = 4294967295.0 if name == "seed" else Float64(_MOST_ITERATIONS if name == "maxiter" else _MOST_RAW)
        if name != "maxiter" and name != "seed" and name != "batch_limit":
            raise Error("ValueError: " + where + ": options takes maxiter, seed and batch_limit, got " + given.keys_text())
        if not (v >= least and v <= most) or Float64(Int(v)) != v:
            raise Error("ValueError: " + where + ": options['" + name + "'] must be a whole number from " + String(Int(least)) + " to "
                        + String(Int(most)) + ", got " + String(v))
        if name == "maxiter":
            seek.maxiter = Int(v)
        elif name == "seed":
            seek.seed = UInt64(Int(v))


def _optimize[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "optimize_acqf"
    var head = bo_head_of(a, q, where)
    var d = head.whole(AH_D)
    var batch = bo_count(q, I_Q, "q", 1, 1024, where)
    _one_point(head, batch, where)
    var sequential = q[unsafe_offset=I_SEQUENTIAL] != 0 and batch > 1
    _together(head, batch, sequential, where)
    var seek = BoSeek(batch, bo_count(q, I_RESTARTS, "num_restarts", 1, _MOST_RAW, where), 0, bo_bounds(a, q, d, where))
    seek.raw = q[unsafe_offset=I_RAW]
    seek.seed = bo_seed(q, where)
    seek.maxiter = bo_count(q, I_MAXITER, "maxiter", 1, _MOST_ITERATIONS, where)
    _options(a, q, seek, where)
    var valued = q[unsafe_offset=I_VALUES] != 0
    seek.every = q[unsafe_offset=I_BEST_ONLY] == 0
    if sequential and seek.every:
        raise Error("ValueError: " + where + ": return_best_only=False answers every restart's points; found one after another (sequential=True) there is "
                    + "one set of them")
    var acqf = bo_doubles_of(a, q, A_ACQF)
    if a[unsafe_offset=A_STARTS] != 0:
        var given = bo_batches(a, q, A_STARTS, "batch_initial_conditions", d, where)
        var wanted = 1 if sequential else batch
        if given.q != wanted:
            raise Error("ValueError: " + where + ": batch_initial_conditions must hold starts of " + String(wanted) + " points, (count, " + String(wanted)
                        + ", " + String(d) + "), got shape " + f5_shape_text(bo_shape(q, A_STARTS)))
        seek.starts = bo_singles_of(a, q, A_STARTS)
        seek.given = given.b
    if seek.raw == -1:
        seek.raw = 0 if seek.given > 0 else 512
    if seek.raw < 0 or seek.raw > _MOST_RAW or seek.raw + seek.given < 1:
        raise Error("ValueError: " + where + ": raw_samples must be from 1 to " + String(_MOST_RAW) + " (or 0 where batch_initial_conditions are given), got "
                    + String(seek.raw))
    var answers = _Answers(acqf.there or seek.starts.there)
    if sequential:
        # (each point is read, where it was written, by the next search's function)
        var found = answers.add("candidates", [batch, d], False)
        # (the values are of the searches' info rows, which `BoSearch.run` counts as they come home)
        var each = bo_greedy_on[C](head, acqf, seek, found, where)
        if valued:
            answers.fields.append(_line("acq_value", each, List[Int](length=1, fill=batch)))
        answers.mint(result)
        return
    var restarts = min(seek.restarts, seek.raw + seek.given)
    var shape = List[Int]()
    if seek.every:
        shape.append(restarts)
    var to = answers.add("candidates", _joined(shape, [batch, d]), False)
    var values = bo_optimize_on[C](head, acqf, seek, to, where)
    if valued:
        answers.fields.append(_line("acq_value", values, shape))
    answers.mint(result)


def _discrete[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "optimize_acqf_discrete"
    var head = bo_head_of(a, q, where)
    var d = head.whole(AH_D)
    var batch = bo_count(q, I_Q, "q", 1, 1024, where)
    _one_point(head, batch, where)
    _together(head, batch, batch > 1, where)
    bo_required(a, A_CHOICES, "choices", where)
    var count = bo_rows(a, q, A_CHOICES, "choices", d, where)
    var unique = q[unsafe_offset=I_UNIQUE] != 0
    if count < (batch if unique else 1):
        raise Error("ValueError: " + where + ": choices holds " + String(count) + " points; q = " + String(batch) + " are asked for")
    var acqf = bo_doubles_of(a, q, A_ACQF)
    var choices = bo_singles_of(a, q, A_CHOICES)
    var most = bo_count(q, I_MOST, "max_batch_size", 1, 2147483647, where)
    var avoid = bo_rows(a, q, A_AVOID, "X_avoid", d, where)
    var answers = _Answers(acqf.there or choices.there)
    var to = answers.add("candidates", [batch, d], False)
    var values = bo_discrete_on[C](head, acqf, choices, count, batch, unique, bo_singles_of(a, q, A_AVOID), avoid, most, to, where)
    if q[unsafe_offset=I_VALUES] != 0:
        answers.fields.append(_line("acq_value", values, List[Int](length=1, fill=batch)))
    answers.mint(result)


# ---------------------------------------------------------------- the loop


def _begun(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> BoRecord:
    """A record with nothing tried."""
    var bounds = bo_bounds(a, q, 0, where)
    var d = len(bounds) // 2
    var m = 1
    if a[unsafe_offset=A_LIMITS] != 0:
        m = 1 + bo_shape(q, A_LIMITS)[0]
    var limits = bo_limits(a, q, m, 1, "outcome_constraints", where)
    var record = BoRecord(d, m)
    var initial = q[unsafe_offset=I_INITIAL]
    if initial == -1:
        initial = max(2 * d + 2, 5)
    if initial < 1 or initial > _MOST_RAW:
        raise Error("ValueError: " + where + ": num_initial must be from 1 to " + String(_MOST_RAW) + ", got " + String(initial))
    var beta = f[unsafe_offset=F_BETA]
    if not (beta >= 0.0) or beta - beta != 0.0:
        raise Error("ValueError: " + where + ": beta must be a finite number of at least 0, got " + String(beta))
    var seed = bo_seed(q, where)
    record.numbers[RS_INITIAL] = Float64(initial)
    record.numbers[RS_ACQUISITION] = Float64(q[unsafe_offset=I_ACQUISITION])
    record.numbers[RS_MAXIMIZE] = 1.0 if q[unsafe_offset=I_MAXIMIZE] != 0 else 0.0
    record.numbers[RS_SEED_LOW] = Float64(Int(seed & 0xFFFF))
    record.numbers[RS_SEED_HIGH] = Float64(Int((seed >> 16) & 0xFFFF))
    record.numbers[RS_RAW] = Float64(bo_count(q, I_RAW, "raw_samples", 1, _MOST_RAW, where))
    record.numbers[RS_RESTARTS] = Float64(bo_count(q, I_RESTARTS, "num_restarts", 1, _MOST_RAW, where))
    record.numbers[RS_LIMITED] = 1.0 if bo_limited(limits) else 0.0
    record.numbers[RS_BETA] = beta
    for k in range(2 * d):  # small-loop(the bounds)
        record.numbers[RS_LEN + k] = bounds[k]
    for k in range(2 * m):  # small-loop(two bounds an outcome)
        record.numbers[record.limits_at() + k] = limits[k]
    return record^


def _record(a: F5IntPtr, q: F5IntPtr, where: String) raises -> BoRecord:
    bo_required(a, A_STATE, "state", where)
    return BoRecord(bo_numbers(bo_doubles_of(a, q, A_STATE), f5_count(bo_shape(q, A_STATE))), where)


def _kept(record: BoRecord) raises -> ResultArray:
    return _wide_line("state", record.numbers, List[Int](length=1, fill=len(record.numbers)))


def _suggest[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "BayesOptimizer.suggest"
    var record = _record(a, q, where)
    var d = record.whole(RS_D)
    var batch = bo_count(q, I_Q, "q", 1, 1024, where)
    var waiting = List[Float32]()
    var count = bo_rows(a, q, A_PENDING, "X_pending", d, where)
    if count > 0:
        var home = bo_numbers(bo_singles_of(a, q, A_PENDING), count * d)
        for k in range(count * d):  # small-loop(the points that are waited for)
            waiting.append(Float32(home[k]))
    var found = bo_suggest_on[C](record, batch, waiting, where)
    var fields = List[ResultArray]()
    fields.append(_line("X", found, [batch, d]))
    f5_mint(fields^, result)


def _suggest_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "suggest_vjp"
    var record = _record(a, q, where)
    var d = record.whole(RS_D)
    var wanted: List[Int] = [1, d]
    bo_required(a, A_X, "X", where)
    bo_required(a, A_GRAD, "grad_X", where)
    var x = bo_numbers(_shaped(a, q, A_X, "X", wanted, where), d)
    var bar = bo_numbers(_shaped(a, q, A_GRAD, "grad_X", wanted, where), d)
    var found = bo_suggest_bar_on[C](record, x, bar, where)
    var singles = List[Float32](capacity=len(found))
    for k in range(len(found)):  # PACK: the gradient, rounded once
        singles.append(Float32(found[k]))
    var fields = List[ResultArray]()
    fields.append(_line("gradient", singles, List[Int](length=1, fill=len(singles))))
    f5_mint(fields^, result)


def _observe(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "BayesOptimizer.observe"
    var record = _record(a, q, where)
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    bo_required(a, A_X, "X", where)
    bo_required(a, A_Y, "Y", where)
    var count = bo_rows(a, q, A_X, "X", d, where)
    var shape = bo_shape(q, A_Y)
    var fits = (len(shape) == 2 and shape[0] == count and shape[1] == m) or (m == 1 and len(shape) == 1 and shape[0] == count)
    if count < 1 or not fits:
        raise Error("ValueError: " + where + ": Y must hold the " + String(m) + " outcomes of each of the " + String(count) + " points of X, ("
                    + String(count) + ", " + String(m) + "), got shape " + f5_shape_text(shape))
    bo_finite(bo_singles_of(a, q, A_Y), count * m, "Y", where)
    var next = record.told(bo_numbers(bo_singles_of(a, q, A_X), count * d), bo_numbers(bo_singles_of(a, q, A_Y), count * m))
    var fields = List[ResultArray]()
    fields.append(_kept(next))
    f5_mint(fields^, result)


def _best_fields[C: WordColumn](record: BoRecord, mut fields: List[ResultArray]) raises:
    """x, fun and feasible of the best observation."""
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    var best = bo_incumbent_on[C](record)
    var place = Int(best[1])
    var x = List[Float32](capacity=d)
    for j in range(d):  # small-loop(the variables)
        x.append(Float32(record.numbers[record.points_at() + place * d + j]))
    fields.append(_line("x", x, List[Int](length=1, fill=d)))
    var fun = List[Float32](length=1, fill=Float32(record.numbers[record.outcomes_at() + place * m]))
    fields.append(_line("fun", fun, List[Int]()))
    fields.append(field_i64("feasible", Int(best[2])))
    fields.append(field_i64("index", place))


def _best[C: WordColumn](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var where = String(_where_root) + "BayesOptimizer.best"
    var record = _record(a, q, where)
    if record.whole(RS_N) < 1:
        raise Error("ValueError: " + where + ": nothing was observed yet")
    var fields = List[ResultArray]()
    _best_fields[C](record, fields)
    f5_mint(fields^, result)


def _loop[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "bayes_opt"
    var record = _begun(a, q, f, where)
    var turns = bo_count(q, I_TURNS, "n_calls", 1, 100000, where)
    var batch = bo_count(q, I_Q, "q", 1, 1024, where)
    record = bo_closed_on[C](record^, q[unsafe_offset=I_HANDLE], turns, batch, where)
    var d = record.whole(RS_D)
    var m = record.whole(RS_M)
    var n = record.whole(RS_N)
    var fields = List[ResultArray]()
    _best_fields[C](record, fields)
    var tried = List[Float32](capacity=n * d)
    for k in range(n * d):  # PACK: the points tried
        tried.append(Float32(record.numbers[record.points_at() + k]))
    var outcomes = List[Float32](capacity=n * m)
    for k in range(n * m):  # PACK: their outcomes
        outcomes.append(Float32(record.numbers[record.outcomes_at() + k]))
    fields.append(field_i64("nfev", n))
    fields.append(_line("X", tried, [n, d]))
    fields.append(_line("Y", outcomes, [n, m]))
    fields.append(_kept(record))
    f5_mint(fields^, result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == BO_FN_FIT:
        _fit[C](a, q, f, result)
    elif operation == BO_FN_POSTERIOR:
        _posterior[C](a, q, result)
    elif operation == BO_FN_POSTERIOR_VJP:
        _posterior_vjp[C](a, q, result)
    elif operation == BO_FN_NUMBERS:
        _numbers[C](a, q, result)
    elif operation == BO_FN_MAKE:
        _make[C](a, q, f, result)
    elif operation == BO_FN_VALUE:
        _value[C](a, q, False, result)
    elif operation == BO_FN_VALUE_VJP:
        _value[C](a, q, True, result)
    elif operation == BO_FN_OPTIMIZE:
        _optimize[C](a, q, result)
    elif operation == BO_FN_DISCRETE:
        _discrete[C](a, q, result)
    elif operation == BO_FN_BEGIN:
        var fields = List[ResultArray]()
        fields.append(_kept(_begun(a, q, f, String(_where_root) + "BayesOptimizer")))
        f5_mint(fields^, result)
    elif operation == BO_FN_SUGGEST:
        _suggest[C](a, q, result)
    elif operation == BO_FN_OBSERVE:
        _observe(a, q, result)
    elif operation == BO_FN_BEST:
        _best[C](a, q, result)
    elif operation == BO_FN_LOOP:
        _loop[C](a, q, f, result)
    elif operation == BO_FN_FIT_VJP:
        _fit_vjp[C](a, q, f, result)
    elif operation == BO_FN_MAKE_VJP:
        _make_vjp[C](a, q, result)
    elif operation == BO_FN_OPTIMIZE_VJP:
        _optimize_vjp[C](a, q, result)
    elif operation == BO_FN_SUGGEST_VJP:
        _suggest_vjp[C](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn bayesopt entry: unknown operation " + String(operation))


def bayesopt_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.bayesopt.functions.v1" (module note)."""
    try:
        if na != BO_FN_ADDRESSES or np != BO_FN_INTS or nf != BO_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn bayesopt entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[BoHost](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        else:
            _run[BoDevice](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
