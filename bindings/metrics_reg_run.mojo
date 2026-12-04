# SPDX-License-Identifier: Apache-2.0
# RUN of the regression metrics (bindings/metrics_reg_door.mojo): the typed
# `_Reg` program builder and the post-run checks. No Python import
# (tools/python_free_dirs.sh).
#
# Lane metric-programs-2 (2026-11-12): `_Reg` held the validated y / p / w
# Arrays, the custom multioutput weights Array and a `_Prog` with a Python
# opcode snapshot. It is now typed: the shape (n, d), the multioutput rule,
# the custom weights as binary64 values read once at UNPACK, and the
# MetricProgramPlan (stage records through the typed op table). The door
# pins y, p and w in the order `program` declares them as inputs. Same
# arena layout, same records, same parameter words: the bits do not move.
from std.memory import bitcast
from core.metrics_program_plan import MetricProgramPlan, metric_term
from core.host_finite_scan import host_all_finite_f32
from bindings.arena_prog_run import MetricArenaOwner, MetricRoute, metric_slots_run
from core.family_cast_impl import family_min_f32, family_max_f32

comptime _NONE = -1
# reg_epi (op 60, x_metrics/reg_epi.mojo): kinds, MEAN modes, AVG modes.
comptime _RE_MEAN = 0
comptime _RE_PCT = 1
comptime _RE_ASM = 2
comptime _RE_AVG = 3
comptime _RE_SIGN = 4
comptime _RE_DIV = 1
comptime _RE_ROOT = 2
comptime _RE_UNIFORM = 1
comptime _RE_CUSTOM = 2
comptime _RE_VARIANCE = 3
# flag_scan tests (x_metrics/tail.mojo).
comptime _SCAN_LOG_DOMAIN = 0


struct _Reg(Movable):
    """`_expansion_metrics._Reg`: the validated (n, D) float32 targets'
    shape, whether weights are present, the multioutput rule and the program
    being built. The caller buffers are the door's pins (y, p, then w)."""
    var n: Int
    var d: Int
    var has_w: Bool
    var mo: String               # "raw_values", "uniform_average", "variance_weighted" or "custom"
    var custom: List[Float64]    # the custom weights (mo == "custom"), binary64
    var plan: MetricProgramPlan
    var y_off: Int
    var p_off: Int
    var s_off: Int
    var w_off: Int
    var key: Int
    var sw: Int

    def __init__(out self, n: Int, d: Int, has_w: Bool, mo: String, var custom: List[Float64]):
        self.n = n
        self.d = d
        self.has_w = has_w
        self.mo = String(mo)
        self.custom = custom^
        self.plan = MetricProgramPlan()
        self.y_off = _NONE
        self.p_off = _NONE
        self.s_off = _NONE
        self.w_off = _NONE
        self.key = _NONE
        self.sw = _NONE

    def group(mut self, key: Int, n: Int, m: Int, values: Int, vstride: Int, weights: Int, width: Int) raises -> Int:
        """`_group`: the stable counting sort and the PairSums; returns OUT."""
        return self.plan.group(key, n, m, values, vstride, weights, width)[1]

    def program(mut self, scalar: Float64) raises:
        """`_Reg.program`: y, p, the kind's scalar (Float32), the weights,
        the one-group key and the weight total. Inputs y, p (n * d words)
        and w (n words) are the door's pins, in that order."""
        self.y_off = self.plan.input(self.n * self.d)
        self.p_off = self.plan.input(self.n * self.d)
        self.s_off = self.plan.input_f32(scalar)
        if self.has_w:
            self.w_off = self.plan.input(self.n)
        self.key = self.plan.scratch(self.n)
        self.plan.stage_op("pair_key", self.n, [0, 0, self.key, 1, 2])
        if self.has_w:
            self.sw = self.group(self.key, self.n, 1, _NONE, 1, self.w_off, 1)

    def term(mut self, kind: Int, v: Int, p: Int, broadcast: Bool) raises -> Int:
        var out = self.plan.scratch(self.n * self.d)
        self.plan.stage_op("reg_term", self.n * self.d, [v, p, out, self.d, kind, self.s_off, 1 if broadcast else 0])
        return out

    def sums(mut self, v: Int) raises -> Int:
        return self.group(self.key, self.n, 1, v, self.d, self.w_off, self.d)

    def fin(mut self, sums: Int, mode: Int) raises -> Int:
        """reg_epi MEAN without the Float32 column: dst."""
        var dst = self.plan.alloc(2 * self.d)
        self.plan.stage_op("reg_epi", self.d, [_RE_MEAN, self.d, sums, self.sw, self.n, dst, _NONE, mode])
        return dst

    def fin32(mut self, sums: Int, mode: Int) raises -> Int:
        """reg_epi MEAN with the Float32 broadcast column: d32."""
        var dst = self.plan.alloc(2 * self.d)
        var d32 = self.plan.scratch(self.d)
        self.plan.stage_op("reg_epi", self.d, [_RE_MEAN, self.d, sums, self.sw, self.n, dst, d32, mode])
        return d32

    def stage_mean(mut self, kind: Int, mode: Int, v: Int, p: Int, broadcast: Bool) raises -> Int:
        var terms = self.term(kind, v, p, broadcast)
        var sums = self.sums(terms)
        return self.fin(sums, mode)

    def percentile(mut self, v: Int, rank: Float64, f32: Bool) raises -> Int:
        """`_Reg.percentile` (average=True): dst, or d32 with f32."""
        var n = self.n
        var d = self.d
        var order = self.plan.scratch(n * d)
        self.plan.stage_op("col_sort", d, [v, n, d, order])
        var r = self.plan.input_f32(rank)
        var out = self.plan.scratch(d)
        var cdf = self.plan.scratch(n * d)
        self.plan.stage_op("wpercentile", d, [v, n, d, order, self.w_off, r, 1, out, cdf])
        var dst = self.plan.alloc(2 * d)
        var d32 = self.plan.scratch(d) if f32 else _NONE
        self.plan.stage_op("reg_epi", d, [_RE_PCT, d, out, cdf, n, dst, d32])
        return d32 if f32 else dst

    def scan_sign(mut self, v: Int) raises -> Int:
        var flags = self.plan.alloc(2)
        self.plan.stage_op("reg_epi", self.n * self.d, [_RE_SIGN, self.n * self.d, v, flags])
        return self.plan.want(flags, 2, -1, 1)

    def scan_log_domain(mut self) raises -> Int:
        var total = self.n * self.d
        var flag = self.plan.alloc(1)
        if total:
            self.plan.stage_op("flag_scan", total, [self.y_off, total, _SCAN_LOG_DOMAIN, flag])
        self.plan.stage_op("flag_scan", total, [self.p_off, total, _SCAN_LOG_DOMAIN, flag])
        return self.plan.want(flag, 1, -1, 1)

    def average(mut self, vals: Int, nan_rule: Bool, variance: Int) raises -> Int:
        """`_Reg.average`: the values themselves (raw_values) or one reg_epi AVG unit."""
        var d = self.d
        if self.mo == "raw_values":
            return self.plan.want(vals, 2 * d, -1, 1)
        var mode = _RE_UNIFORM
        var w = _NONE
        if self.mo == "variance_weighted":
            mode = _RE_VARIANCE
            w = variance
        elif self.mo == "custom":
            mode = _RE_CUSTOM
            # `_words64`: the binary64 weights as their Int32 word pairs, low
            # first (program-owned words, read once at UNPACK)
            w = self.plan.input_f64s(self.custom)
        var dst = self.plan.alloc(2)
        self.plan.stage_op("reg_epi", 1, [_RE_AVG, d, vals, mode, w, dst, 1 if nan_rule else 0])
        return self.plan.want(dst, 2, -1, 1)

    def assemble(mut self, num: Int, den: Int, force_finite: Bool, average: Bool) raises -> Int:
        """`_assemble`: the per-output `1 - num / den` and their average."""
        var scores = self.plan.alloc(2 * self.d)
        self.plan.stage_op("reg_epi", self.d, [_RE_ASM, self.d, num, den, 1 if force_finite else 0, scores])
        if average:
            return self.average(scores, True, den)
        return scores


def reg_raw_values(r: _Reg, out_buf: Int, arena: MetricArenaOwner) -> List[Float64]:
    """The per-output binary64 values of a raw_values result (low word first)."""
    var values = List[Float64](capacity=r.d)
    for i in range(r.d):  # driver-loop: over the metric's outputs
        values.append(arena.f64(out_buf + 2 * i))
    return values^


def tweedie_check(flags_y: Int, flags_p: Int, power: Float64, shown: String, arena: MetricArenaOwner) raises:
    """`_tweedie_domain`'s check, after the run. The words are built only
    on a refusal (lane typed-core-L8: they were built on every call)."""
    var y_neg = arena.i32(flags_y) != 0
    var y_nonpos = arena.i32(flags_y + 1) != 0
    var p_nonpos = arena.i32(flags_p + 1) != 0
    if power < 0:
        if p_nonpos:
            raise Error(_tweedie_words(shown) + "strictly positive y_pred.")
    elif power >= 1 and power < 2:
        if y_neg or p_nonpos:
            raise Error(_tweedie_words(shown) + "non-negative y and strictly positive y_pred.")
    elif power >= 2:
        if y_nonpos or p_nonpos:
            raise Error(_tweedie_words(shown) + "strictly positive y and y_pred.")


def _tweedie_words(shown: String) -> String:
    return "Mean Tweedie deviance error with power=" + shown + " can only be used on "


# ---------------------------------------------------------------- the typed builders
# Lane mf-metric4 (2026-11-23): each regression metric's program assembly,
# moved word for word out of bindings/metrics_reg_door.mojo (`_mean_error`,
# `_median_absolute_error`, `_max_error`, `_explained_variance`, `_tweedie`,
# `_d2_pinball`, `_r2_options`): typed words in, the program out. The door's
# UNPACK reads the arrays and options once and calls them; a typed RUN (the
# search scorers, core/msel_scorer_run.mojo) calls the same builders over its
# own buffers. One body per metric: the same stages in the same order, the
# same arena layout, the same declared outputs, so the bits do not move.


def reg_mean_error_stages(mut r: _Reg, kind: Int, root: Bool, scalar: Float64,
                          log_domain: Bool) raises -> Tuple[Int, Int]:
    """`_mean_error`'s program: (the result offset, the log-domain flag or
    `_NONE`). `kind` is the `metric_term` code."""
    r.program(scalar)
    var flag = _NONE
    if log_domain:
        flag = r.scan_log_domain()
    var mode = _RE_DIV | (_RE_ROOT if root else 0)
    var y_off = r.y_off
    var p_off = r.p_off
    var mean = r.stage_mean(kind, mode, y_off, p_off, False)
    return (r.average(mean, False, _NONE), flag)


def reg_median_stages(mut r: _Reg, abs_term: Int) raises -> Int:
    """`_median_absolute_error`'s program: the result offset (`abs_term` is
    `metric_term("abs")`)."""
    r.program(0.0)
    var y_off = r.y_off
    var p_off = r.p_off
    var t = r.term(abs_term, y_off, p_off, False)
    var median = r.percentile(t, 50.0, False)
    return r.average(median, False, _NONE)


def reg_max_error_stages(mut plan: MetricProgramPlan, n: Int, abs_term: Int) raises -> Int:
    """`_max_error`'s program over its two inputs y and p (n words each, in
    that order): the Float32 result offset."""
    var y = plan.input(n)
    var p = plan.input(n)
    var t = plan.scratch(n)
    plan.stage_op("reg_term", n, [y, p, t, 1, abs_term, y, 0])
    var out = plan.want(plan.alloc(1), 1, -1, 1)
    plan.stage_op("col_max", 1, [t, n, 1, out])
    return out


def reg_explained_variance_stages(mut r: _Reg, sq: Int, diff: Int, force_finite: Bool) raises -> Int:
    """`_explained_variance`'s program: the result offset."""
    r.program(0.0)
    var y_off = r.y_off
    var p_off = r.p_off
    # `_diff_and_y_means`, then `_centered` twice.
    var d = r.term(diff, y_off, p_off, False)
    var diff_sums = r.sums(d)
    var diff_mean = r.fin32(diff_sums, _RE_DIV)
    var y_sums = r.sums(y_off)
    var y_mean = r.fin32(y_sums, _RE_DIV)
    var num_terms = r.term(sq, d, diff_mean, True)
    var num_sums = r.sums(num_terms)
    var num = r.fin(num_sums, _RE_DIV)
    var den_terms = r.term(sq, y_off, y_mean, True)
    var den_sums = r.sums(den_terms)
    var den = r.fin(den_sums, _RE_DIV)
    return r.assemble(num, den, force_finite, True)


@fieldwise_init
struct RegTweedie(ImplicitlyCopyable, Movable):
    """`_tweedie`'s program offsets: the result, the y and p sign flags
    (`_NONE` at power 0)."""
    var out: Int
    var fy: Int
    var fp: Int


def reg_tweedie_power_refuse(power: Float64, caller: String) raises:
    """`_tweedie_domain`'s power refusal, in the door's words. Raised before
    any input is opened or uploaded (the door's order: after the shape
    checks and the NaN answer, before the program run; lane typed-core-L8
    wave 4 restored it ahead of the admitted door's `resident()` upload)."""
    if not (power <= 0 or power >= 1):
        raise Error("mojolearn " + caller + ": power in (0, 1) is not a Tweedie distribution")


def reg_tweedie_stages(mut r: _Reg, tweedie: Int, power: Float64, d2: Bool, caller: String) raises -> RegTweedie:
    """`_tweedie`'s program from `r.program(power)` on. Its power refusal is
    `reg_tweedie_power_refuse`, which every caller has raised before the
    stages (the RUN for an unadmitted caller, the door for an admitted one)."""
    r.program(power)
    var y_off = r.y_off
    var p_off = r.p_off
    # `_tweedie_domain`: the power was refused before; the sign scans staged.
    var fy = _NONE
    var fp = _NONE
    if power != 0:
        fy = r.scan_sign(y_off)
        fp = r.scan_sign(p_off)
    var out: Int
    if d2:
        var num = r.stage_mean(tweedie, _RE_DIV, y_off, p_off, False)
        var y_sums = r.sums(y_off)
        var y_avg = r.fin32(y_sums, _RE_DIV)
        var den = r.stage_mean(tweedie, _RE_DIV, y_off, y_avg, True)
        out = r.assemble(num, den, False, False)
    else:
        out = r.stage_mean(tweedie, _RE_DIV, y_off, p_off, False)
    _ = r.plan.want(out, 2, -1, 1)
    return RegTweedie(out, fy, fp)


def reg_d2_pinball_stages(mut r: _Reg, pinball: Int, alpha: Float64) raises -> Int:
    """`_d2_pinball`'s program (n >= 2): the result offset."""
    r.program(alpha)
    var y_off = r.y_off
    var p_off = r.p_off
    var num = r.stage_mean(pinball, _RE_DIV, y_off, p_off, False)
    var quant = r.percentile(y_off, alpha * 100, True)
    var den = r.stage_mean(pinball, _RE_DIV, y_off, quant, True)
    return r.assemble(num, den, True, True)


def reg_r2_stages(mut r: _Reg, sq: Int, force_finite: Bool) raises -> Int:
    """`_r2_options`' program (n >= 2): SS_res over SS_tot, the result offset."""
    r.program(0.0)
    # `_r2_parts`: the y mean (Float32 column), SS_res, SS_tot.
    var y_off = r.y_off
    var p_off = r.p_off
    var y_sums = r.sums(y_off)
    var y_mean = r.fin32(y_sums, _RE_DIV)
    var res_terms = r.term(sq, y_off, p_off, False)
    var res_sums = r.sums(res_terms)
    var num = r.fin(res_sums, 0)
    var tot_terms = r.term(sq, y_off, y_mean, True)
    var tot_sums = r.sums(tot_terms)
    var den = r.fin(tot_sums, 0)
    return r.assemble(num, den, force_finite, True)


# ---------------------------------------------------------------- one metric over typed buffers
#: `reg_metric_run`'s metrics (the search scorers' regression family).
comptime REG_R2 = 0
comptime REG_MSE = 1
comptime REG_MAE = 2
comptime REG_RMSE = 3
comptime REG_MSLE = 4
comptime REG_RMSLE = 5
comptime REG_MAPE = 6
comptime REG_MEDAE = 7
comptime REG_EXPLAINED_VARIANCE = 8
comptime REG_MAX_ERROR = 9
comptime REG_POISSON = 10
comptime REG_GAMMA = 11
comptime REG_D2_ABSOLUTE = 12
#: Lane mf-score8 (appended): the metrics with an alpha or a power of their
#: own (bindings/metrics_reg_door.mojo `metrics_reg_operation`'s PINBALL,
#: TWEEDIE, D2_TWEEDIE and D2_PINBALL rows).
comptime REG_PINBALL = 13
comptime REG_TWEEDIE = 14
comptime REG_D2_TWEEDIE = 15
comptime REG_D2_PINBALL = 16
#: Lane mf-score8: the multioutput rules of a 1-D target as words
#: (`_reg_new`'s `mo`): the metric's default 'uniform_average', 'raw_values',
#: 'variance_weighted' (r2_score and explained_variance_score only).
comptime REG_MO_UNIFORM = 0
comptime REG_MO_RAW = 1
comptime REG_MO_VARIANCE = 2
#: Lane typed-core-L8: d binary64 custom weights (the door's `mo == "custom"`).
comptime REG_MO_CUSTOM = 3
#: Lane typed-core-L8: regression_report, the mean squared error, the mean
#: absolute error and the R^2 score of one program (`reg_report_run`).
comptime REG_REPORT = 17


def reg_metric_d2(metric: Int) -> Bool:
    """Lane mf-score8: True for the D^2 metrics (their fewer-than-two-samples
    warning names D^2, not R^2)."""
    return metric == REG_D2_ABSOLUTE or metric == REG_D2_TWEEDIE or metric == REG_D2_PINBALL


def reg_metric_takes_multioutput(metric: Int) -> Bool:
    """Lane mf-score8: the metrics whose public signature has `multioutput`
    (python/mojolearn/_native_msel_metric_plans.py): all but max_error and
    the Tweedie family (mean_tweedie_deviance, its poisson / gamma forms and
    d2_tweedie_score)."""
    return not (metric == REG_MAX_ERROR or metric == REG_POISSON or metric == REG_GAMMA or metric == REG_TWEEDIE
                or metric == REG_D2_TWEEDIE)


def reg_metric_takes_variance(metric: Int) -> Bool:
    """Lane mf-score8: the metrics `_reg_new` lets take 'variance_weighted'
    (its `variance_ok`): r2_score and explained_variance_score."""
    return metric == REG_R2 or metric == REG_EXPLAINED_VARIANCE


def reg_metric_caller(metric: Int) -> String:
    """The public function name each metric's refusals carry."""
    if metric == REG_R2:
        return "r2_score"
    if metric == REG_MSE:
        return "mean_squared_error"
    if metric == REG_MAE:
        return "mean_absolute_error"
    if metric == REG_RMSE:
        return "root_mean_squared_error"
    if metric == REG_MSLE:
        return "mean_squared_log_error"
    if metric == REG_RMSLE:
        return "root_mean_squared_log_error"
    if metric == REG_MAPE:
        return "mean_absolute_percentage_error"
    if metric == REG_MEDAE:
        return "median_absolute_error"
    if metric == REG_EXPLAINED_VARIANCE:
        return "explained_variance_score"
    if metric == REG_MAX_ERROR:
        return "max_error"
    if metric == REG_D2_ABSOLUTE or metric == REG_D2_PINBALL:
        return "d2_pinball_score"
    if metric == REG_PINBALL:
        return "mean_pinball_loss"
    if metric == REG_D2_TWEEDIE:
        return "d2_tweedie_score"
    return "mean_tweedie_deviance"


def reg_metric_run(route: MetricRoute, metric: Int, y: Int, p: Int, n: Int, mut warn: Int) raises -> Float64:
    """`reg_metric_run` unweighted."""
    return reg_metric_run(route, metric, y, p, n, 0, warn)


def reg_metric_run(route: MetricRoute, metric: Int, y: Int, p: Int, n: Int, w: Int, mut warn: Int) raises -> Float64:
    """`reg_metric_options_run` with the metric's default options."""
    return reg_metric_options_run(route, metric, y, p, n, w, REG_MO_UNIFORM, True, _reg_nan(), False, String(""), warn)


def reg_metric_options_run(route: MetricRoute, metric: Int, y: Int, p: Int, n: Int, w: Int, mo: Int,
                           force_finite: Bool, param: Float64, param_given: Bool, param_shown: String,
                           mut warn: Int) raises -> Float64:
    """`reg_metric_options_run` over one output."""
    var per_output = List[Float64]()
    return reg_metric_options_run(route, metric, y, p, n, 1, w, mo, force_finite, param, param_given, param_shown,
                                  per_output, warn)


def reg_metric_options_run(route: MetricRoute, metric: Int, y: Int, p: Int, n: Int, d: Int, w: Int, mo: Int,
                           force_finite: Bool, param: Float64, param_given: Bool, param_shown: String,
                           mut per_output: List[Float64], mut warn: Int) raises -> Float64:
    """`reg_metric_request_run` for a typed caller that admitted nothing (the
    search scorers): every refusal runs here, no custom weights, host inputs."""
    # the scorers admit their own weights: no weight scan here, as before
    return reg_metric_request_run(route, metric, y, p, n, d, w, mo, List[Float64](), force_finite, param,
                                  param_given, param_shown, False, False, List[Int](), per_output, warn)


def reg_metric_request_run(route: MetricRoute, metric: Int, y: Int, p: Int, n: Int, d: Int, w: Int, mo: Int,
                           var custom: List[Float64], force_finite: Bool, param: Float64, param_given: Bool,
                           param_shown: String, admitted: Bool, check_weights: Bool, slots: List[Int],
                           mut per_output: List[Float64], mut warn: Int) raises -> Float64:
    """`d` (lane mf-score8 round b): the outputs, y and p n x d float32
    words (row-major, as the door's (n, d) arrays): `_Reg(n, d)`, the door's
    per-output stages and its multioutput rule; 'raw_values' over d > 1
    fills `per_output` (answering the first). max_error and the Tweedie
    family refuse d > 1 in the door's words.
    THE ONE BODY of the regression metrics with their options (lane
    mf-score8; the public door's entry since lane typed-core-L8 wave 3,
    core/metrics_reg_entry.mojo): `mo` the multioutput rule (REG_MO_*: the
    door's `_reg_new` `mo` string, whose AVG stage or raw values the builders
    stage; on one output every rule answers the output's value, but the
    program is the door's; REG_MO_CUSTOM with `custom`, d binary64 weights),
    `force_finite` (r2_score, explained_variance_score), `param`
    the metric's alpha (mean_pinball_loss, d2_pinball_score) or power
    (mean_tweedie_deviance, d2_tweedie_score) when `param_given`, else the
    metric's default (alpha 0.5, power 0); `param_shown` the given power as
    the door prints it (`str(power)`, the Tweedie domain words). The door's
    refusals in its order: alpha out of [0, 1] first (`_check_alpha`, read
    before the targets), then the targets', the weights', the custom
    weights', then the Tweedie power and domain words (`reg_tweedie_stages`,
    `tweedie_check`).
    `admitted` (lane typed-core-L8): the caller's UNPACK already ran the
    value refusals through the same functions (`reg_check_alpha`,
    `reg_check_target`, `reg_check_weights`, `reg_check_custom`,
    `reg_metric_shape_check`) at the door's points of its argument order;
    none runs twice. `check_weights`: an unadmitted caller's weights get
    `reg_check_weights` (the entry's outside callers; the search scorers
    admit their own and pass False, their path unchanged). `slots` (empty,
    or one word per buffer input of the program, y, p, then w):
    a resident store slot (bindings/arena_prog_run.mojo `metric_slots_run`)
    whose address is not read; only an admitted caller passes one.
    `w` (lane mf-score6): n float32 sample weights (0: none), the
    builder's third input (`_Reg(has_w)`: its weight total and weighted
    sums, the door's weighted program); max_error takes none.
    A metric of fewer than two samples that the door answers NaN with a
    warning answers NaN and sets `warn` to 1 (lane mf-score5: the caller
    raises the door's warning, "R^2 / D^2 score is not well-defined with less
    than two samples."). No Python."""
    warn = 0
    var caller = reg_metric_caller(metric)
    var alpha = 0.5
    var power = 0.0
    if metric == REG_PINBALL or metric == REG_D2_PINBALL:
        if param_given:
            # `_check_alpha` (the door reads alpha before the targets)
            if not admitted:
                reg_check_alpha(param)
            alpha = param
    elif metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE:
        if param_given:
            power = param
    if mo == REG_MO_VARIANCE and not reg_metric_takes_variance(metric):
        raise Error("RuntimeError: 'variance_weighted' on a regression metric that does not take it")
    if mo != REG_MO_UNIFORM and not reg_metric_takes_multioutput(metric):
        raise Error("RuntimeError: a multioutput rule on a regression metric that takes none")
    if len(slots) > 0 and not admitted:
        raise Error("RuntimeError: a resident regression metric input needs an admitting caller")
    var mo_words = reg_mo_words(mo)
    if not admitted:
        if n == 0:
            raise Error("mojolearn " + caller + ": y_true must be a nonempty (n,) or (n, n_outputs) array")
        reg_check_target(y, n * d, caller, "y_true")
        reg_check_target(p, n * d, caller, "y_pred")
        if w != 0 and check_weights:
            reg_check_weights(w, n, caller)
        if mo == REG_MO_CUSTOM:
            reg_check_custom(len(custom), d)
        if reg_metric_shape_check(metric, n, d, w):
            # the doors' `_undefined` NaN (`_r2_options`, `_d2_pinball`, `_tweedie(d2)`)
            warn = 1
            return _reg_nan()
        if metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE:
            # the door's power refusal (an admitted caller raised it before opening its inputs)
            reg_tweedie_power_refuse(power, caller)
    var addresses: List[Int] = [y, p]
    var sizes: List[Int] = [n * d, n * d]
    if metric == REG_MAX_ERROR:
        var plan = MetricProgramPlan()
        var out = reg_max_error_stages(plan, n, metric_term("abs"))
        var arena = metric_slots_run(route, plan, addresses, sizes, slots)
        return arena.f32(out)
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var r = _Reg(n, d, w != 0, mo_words, custom^)
    var out = _NONE
    var flag = _NONE
    var tw = RegTweedie(_NONE, _NONE, _NONE)
    var shown = String("0")
    if metric == REG_R2:
        out = reg_r2_stages(r, metric_term("sq"), force_finite)
    elif metric == REG_MSE or metric == REG_RMSE:
        out = reg_mean_error_stages(r, metric_term("sq"), metric == REG_RMSE, 0.0, False)[0]
    elif metric == REG_MAE:
        out = reg_mean_error_stages(r, metric_term("abs"), False, 0.0, False)[0]
    elif metric == REG_MSLE or metric == REG_RMSLE:
        var got = reg_mean_error_stages(r, metric_term("sqlog"), metric == REG_RMSLE, 0.0, True)
        out = got[0]
        flag = got[1]
    elif metric == REG_MAPE:
        out = reg_mean_error_stages(r, metric_term("ape"), False, 0.0, False)[0]
    elif metric == REG_MEDAE:
        out = reg_median_stages(r, metric_term("abs"))
    elif metric == REG_EXPLAINED_VARIANCE:
        out = reg_explained_variance_stages(r, metric_term("sq"), metric_term("diff"), force_finite)
    elif metric == REG_POISSON or metric == REG_GAMMA:
        power = 1.0 if metric == REG_POISSON else 2.0
        shown = String("1") if metric == REG_POISSON else String("2")
        tw = reg_tweedie_stages(r, metric_term("tweedie"), power, False, caller)
        out = tw.out
    elif metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE:
        # lane mf-score8: `_tweedie(args, power, caller, d2)`, its power as given
        tw = reg_tweedie_stages(r, metric_term("tweedie"), power, metric == REG_D2_TWEEDIE, caller)
        out = tw.out
    elif metric == REG_D2_ABSOLUTE:
        out = reg_d2_pinball_stages(r, metric_term("pinball"), 0.5)
    elif metric == REG_D2_PINBALL:
        # lane mf-score8: `_d2_pinball(args, alpha)`
        out = reg_d2_pinball_stages(r, metric_term("pinball"), alpha)
    elif metric == REG_PINBALL:
        # lane mf-score8: `_mean_error(args, "pinball", ..., alpha)`
        out = reg_mean_error_stages(r, metric_term("pinball"), False, alpha, False)[0]
    else:
        raise Error("RuntimeError: unknown regression metric " + String(metric))
    var arena = metric_slots_run(route, r.plan, addresses, sizes, slots)
    if flag != _NONE and arena.i32(flag) != 0:
        var words = String("Mean Squared Logarithmic Error") if metric == REG_MSLE else String(
            "Root Mean Squared Logarithmic Error")
        raise Error(words + " cannot be used when targets contain values less than or equal to -1.")
    if tw.fy != _NONE:
        if (metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE) and param_given:
            # the power as given (no copy of the words)
            tweedie_check(tw.fy, tw.fp, power, param_shown, arena)
        else:
            tweedie_check(tw.fy, tw.fp, power, shown, arena)
    var value = arena.f64(out)
    if d > 1 and mo == REG_MO_RAW:
        per_output = reg_raw_values(r, out, arena)
    _ = r^
    return value


def reg_report_run(route: MetricRoute, y: Int, p: Int, n: Int, d: Int, w: Int, mo: Int, var custom: List[Float64],
                   force_finite: Bool, admitted: Bool, slots: List[Int], mut values: List[Float64],
                   mut warn: Int) raises:
    """regression_report (bindings/metrics_reg_door.mojo `_regression_report`):
    one program for the mean squared error, the mean absolute error and the
    R^2 score; `values` gets the three results, each one value (d words with
    'raw_values'), in that order. Fewer than two samples: the program still
    runs (the door's order) and `warn` is 1 (the door answers R^2 NaN with
    its warning). The refusals as in `reg_metric_request_run`."""
    warn = 0
    var caller = String("regression_report")
    if mo == REG_MO_VARIANCE:
        raise Error("RuntimeError: 'variance_weighted' on a regression metric that does not take it")
    if len(slots) > 0 and not admitted:
        raise Error("RuntimeError: a resident regression metric input needs an admitting caller")
    if not admitted:
        if n == 0:
            raise Error("mojolearn " + caller + ": y_true must be a nonempty (n,) or (n, n_outputs) array")
        reg_check_target(y, n * d, caller, "y_true")
        reg_check_target(p, n * d, caller, "y_pred")
        if w != 0:
            reg_check_weights(w, n, caller)
        if mo == REG_MO_CUSTOM:
            reg_check_custom(len(custom), d)
    var addresses: List[Int] = [y, p]
    var sizes: List[Int] = [n * d, n * d]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var r = _Reg(n, d, w != 0, reg_mo_words(mo), custom^)
    var outs = reg_report_stages(r, force_finite)
    var arena = metric_slots_run(route, r.plan, addresses, sizes, slots)
    var raw = mo == REG_MO_RAW
    _reg_put(values, r, outs[0], raw, arena)
    _reg_put(values, r, outs[1], raw, arena)
    _reg_put(values, r, outs[2], raw, arena)
    if n < 2:
        warn = 1
    _ = r^


def _reg_put(mut values: List[Float64], r: _Reg, at: Int, raw: Bool, arena: MetricArenaOwner):
    """One report result: its d binary64 values ('raw_values') or its one."""
    if not raw:
        values.append(arena.f64(at))
        return
    for i in range(r.d):  # driver-loop: over the metric's outputs
        values.append(arena.f64(at + 2 * i))


def reg_report_stages(mut r: _Reg, force_finite: Bool) raises -> Tuple[Int, Int, Int]:
    """`_regression_report`'s program, moved word for word out of
    bindings/metrics_reg_door.mojo (lane typed-core-L8): the existing
    report's stage order and shared target loads. The (mse, mae, r2) result
    offsets."""
    r.program(0.0)
    var y = r.y_off
    var p = r.p_off
    var squared = r.term(metric_term("sq"), y, p, False)
    var absolute = r.term(metric_term("abs"), y, p, False)
    var squared_sums = r.sums(squared)
    var squared_means = r.fin(squared_sums, _RE_DIV)
    var mse = r.average(squared_means, False, _NONE)
    var absolute_sums = r.sums(absolute)
    var absolute_means = r.fin(absolute_sums, _RE_DIV)
    var mae = r.average(absolute_means, False, _NONE)
    var y_sums = r.sums(y)
    var y_mean = r.fin32(y_sums, _RE_DIV)
    var centered = r.term(metric_term("sq"), y, y_mean, True)
    var centered_sums = r.sums(centered)
    var denominator = r.fin(centered_sums, 0)
    var numerator = r.fin(squared_sums, 0)
    var r2 = r.assemble(numerator, denominator, force_finite, True)
    return (mse, mae, r2)


# ---------------------------------------------------------------- the value refusals (lane typed-core-L8)
# One body each, in the public door's words. The door's UNPACK calls them at
# its points of the argument order (the alpha before the targets, each
# target's after its dtype and shape admission); a caller that admitted
# nothing gets them from `reg_metric_request_run`. Never both.


def reg_check_alpha(alpha: Float64) raises:
    """`_expansion_metrics._check_alpha`'s range: a real number in [0, 1]."""
    if not (alpha >= 0 and alpha <= 1):
        raise Error("alpha must be a real number in [0, 1]")


def reg_check_target(address: Int, count: Int, caller: String, name: String) raises:
    """A target's float32 words are finite (`_reg_target`)."""
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count):
        raise Error("mojolearn " + caller + ": " + name + " contains NaN or infinity")


def reg_check_weights(address: Int, n: Int, caller: String) raises:
    """`_metrics_impl._sample_weight_f32`'s values: finite and nonnegative,
    a positive total (`_reg_weights`)."""
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    if not host_all_finite_f32(words, n) or (n > 0 and family_min_f32(words, n) < 0):
        raise Error("mojolearn " + caller + ": sample_weight must have finite nonnegative entries")
    if n == 0 or not family_max_f32(words, n) > 0:
        raise Error("mojolearn " + caller + ": sample_weight must have positive total weight")


def reg_check_custom(count: Int, d: Int) raises:
    """The custom multioutput weights' count (`_reg_new`)."""
    if d == 1:
        raise Error("Custom weights are useful only in multi-output cases.")
    if count != d:
        raise Error("There must be equally many custom weights (" + String(count) + ") as outputs (" + String(d) + ").")


def reg_metric_shape_check(metric: Int, n: Int, d: Int, w: Int) raises -> Bool:
    """The refusals of the output count and the weights the door raises after
    `_reg_new` (max_error and the Tweedie family take one output, max_error
    no weights), then True when the metric is not defined for `n` samples
    (R^2 and D^2 below two: the door's NaN and warning, no program)."""
    if d > 1 and metric == REG_MAX_ERROR:
        raise Error("Multioutput not supported in max_error")
    if d > 1 and (metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE or metric == REG_POISSON or metric == REG_GAMMA):
        raise Error("Multioutput not supported in " + reg_metric_caller(metric))
    if metric == REG_MAX_ERROR and w != 0:
        raise Error("TypeError: native metric received an unexpected keyword argument")
    return (metric == REG_R2 or reg_metric_d2(metric)) and n < 2


def reg_mo_words(mo: Int) -> String:
    """The `_Reg.mo` spelling of a REG_MO_* word."""
    if mo == REG_MO_RAW:
        return String("raw_values")
    if mo == REG_MO_VARIANCE:
        return String("variance_weighted")
    if mo == REG_MO_CUSTOM:
        return String("custom")
    return String("uniform_average")


def _reg_nan() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))
