# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN half of ProphetForecaster (`bindings/xseq_prophet_native.mojo` is the
UNPACK/PACK boundary; lane doorsplit-cnn-xseq, 2026-11-11;
docs/plans/PYTHON_AT_THE_BOUNDARY.md section 2.2).

Typed values only: the day, feature, changepoint, fit and predict glue calls
(`sequence/xseq_door_run.mojo` `xseq_run_glue`) with their argument words,
the changepoint plan arithmetic, the automatic seasonality periods, and the
model's refusals in its own texts. The boundary snapshots the model's
fields, admits and allocates every buffer (addresses arrive as words), keeps
them alive, releases the GIL around each glue call here, and publishes the
fitted state.
"""
from std.math import floor
from std.memory import ArcPointer
# lane w1180: times that lie in a slot of the hand-off store, and what a fit makes of them left in slots
from core.device_route import DeviceRoute
from core.io.io_core import member_handoff_new, member_x_word
from core.io.io_columns import member_handoff_rows
from core.member_predict_dst import MemberLeft
from sequence.prophet_changes import prophet_changepoint_rows
from core.xseq_entry_table import (
    XS_PROPHET_DAYS, XS_PROPHET_FEATURES, XS_PROPHET_CHANGEPOINTS, XS_PROPHET_FIT, XS_PROPHET_PREDICT,
    XS_PROPHET_PREDICT_DAYS,
)
from core.xseq_entry_table import XS_PROPHET_DESIGN, XS_PROPHET_SLOPE  # lane w1116
from core.entry_table import EntryRef
from sequence.xseq_door_run import xseq_run_glue

comptime _P = "ProphetForecaster: "
#: the growth words of the glue's fit and predict entries (sequence/prophet.mojo)
comptime PROPHET_GROWTH_LINEAR = 0
comptime PROPHET_GROWTH_LOGISTIC = 1
comptime PROPHET_GROWTH_FLAT = 2


struct ProphetTrend(ImplicitlyCopyable, Movable):
    """The trend's form of one fit or predict call: the growth word and, for a logistic one, the addresses of the
    capacity and the floor at the call's times (float32, one each per time), which the caller keeps alive. The
    default is linear, whose entry words are the same as ever."""
    var growth: Int
    var cap: Int
    var floor: Int

    def __init__(out self, growth: Int = 0, cap: Int = 0, floor: Int = 0):
        self.growth = growth
        self.cap = cap
        self.floor = floor

    def add(self, mut addresses: List[Int], mut words: List[Int]):
        """The entry's two addresses and one word more, of a trend that is not linear."""
        if self.growth != PROPHET_GROWTH_LINEAR:
            addresses.append(self.cap)
            addresses.append(self.floor)
            words.append(self.growth)


def prophet_run_capacity(given_cap: Bool, cap: List[Float32], floor: List[Float32]) raises:
    """Prophet's refusals of a logistic trend's `cap` and `floor` columns, each already one value per time."""
    if not given_cap:
        raise Error("ValueError: Capacities must be supplied for logistic growth in column \"cap\"")
    for i in range(len(cap)):  # native input admission: one compare per time, once per fit or predict
        if cap[i] - cap[i] != 0.0 or floor[i] - floor[i] != 0.0:
            raise Error("ValueError: Found NaN or infinity in column cap or floor")
        if cap[i] <= floor[i]:
            raise Error("ValueError: cap must be greater than floor (which defaults to 0).")


@fieldwise_init
struct ProphetFitRequest(Copyable, Movable):
    """The fit entry's buffers (addresses) and words."""
    var y: Int                  # float32 (B, N)
    var t_scaled: Int           # float32 (N,)
    var phases: Int             # float32 (N, max(ns, 1))
    var orders: Int             # float32 Fourier orders
    var holidays: Int           # float32 (N, max(nh, 1))
    var changepoints: Int       # float32 (S,)
    var priors: Int             # float32 prior scales (max(K, 1),)
    var params: Int             # float32 (B, 3 + S + K), written
    var info: Int               # float32 (B, 4), written
    var batch: Int
    var n: Int
    var n_seasons: Int
    var nh: Int
    var k: Int
    var s: Int
    var multiplicative: Bool
    var max_iter: Int
    var changepoint_prior_scale: Float64
    var trend: ProphetTrend


@fieldwise_init
struct ProphetPredictRequest(Copyable, Movable):
    """The predict entries' buffers (addresses) and words. `fused` builds
    the features from the days on the executor (`days`, `periods`, `start`,
    `t_scale`); otherwise `t_scaled` and `phases` are the feature call's."""
    var fused: Bool
    var days: Int               # float64 (M,), fused
    var periods: Int            # float64 seasonal periods, fused
    var t_scaled: Int           # float32 (M,), not fused
    var phases: Int             # float32 (M, max(ns, 1)), not fused
    var params: Int
    var info: Int
    var orders: Int
    var holidays: Int
    var changepoints: Int
    var yhat: Int               # float32 (B, M), written
    var trend: Int              # float32 (B, M), written
    var batch: Int
    var m: Int
    var n_seasons: Int
    var nh: Int
    var k: Int
    var n_changepoints: Int
    var multiplicative: Bool
    var start: Float64
    var t_scale: Float64
    var growth: ProphetTrend


# ---------------------------------------------------------------- days and features

def prophet_run_days(entry: EntryRef, src: Int, days: Int, info: Int, n: Int, datetime: Bool) raises:
    """`_days(t)`: days float64 (n,) and info [status, span, least spacing]
    from float64 values or datetime64 nanoseconds. The boundary skips the
    call for an empty `t`."""
    var addresses: List[Int] = [src, days, info]
    var words: List[Int] = [n, 1 if datetime else 0]
    _ = xseq_run_glue(entry, XS_PROPHET_DAYS, addresses, words, List[Float64]())


def prophet_run_check_days(status: Int) raises:
    """The day conversion's status word: 1 a NaN, 2 not ascending."""
    if status == 1:
        raise Error("ValueError: " + _P + "t must not hold NaN")
    if status == 2:
        raise Error("ValueError: " + _P + "t must be sorted ascending")


def prophet_run_features(entry: EntryRef, days: Int, periods: Int, t_scaled: Int, phases: Int, n: Int,
                         n_seasons: Int, start: Float64, t_scale: Float64) raises:
    """`_features(days)`: scaled times float32 (n,) and seasonal phases
    float32 (n, max(n_seasons, 1))."""
    var addresses: List[Int] = [days, periods, t_scaled, phases]
    var words: List[Int] = [n, n_seasons]
    var floats: List[Float64] = [start, t_scale]
    _ = xseq_run_glue(entry, XS_PROPHET_FEATURES, addresses, words, floats)


def prophet_run_auto_period(name: String) -> Float64:
    """The period of an automatic seasonality: yearly 365.25 days, weekly 7,
    daily 1."""
    return 365.25 if name == "yearly" else (7.0 if name == "weekly" else 1.0)


def prophet_run_scale(span: Float64) -> Float64:
    """`t_scale_`: the day span, or 1 for a single instant."""
    return span if span > 0 else 1.0


# ---------------------------------------------------------------- fit

def prophet_run_check_lengths(n: Int, n_days: Int) raises:
    if n != n_days or n < 2:
        raise Error("ValueError: " + _P + "y and t lengths differ, or fewer than 2 points")


def prophet_run_check_finite(finite: Bool) raises:
    if not finite:
        raise Error("ValueError: " + _P + "y must be finite")


def prophet_run_changepoint_plan(n: Int, changepoint_range: Float64, n_changepoints: Int) -> List[Int]:
    """[hist, n_cp] of automatic changepoints: floor(n * changepoint_range)
    (one IEEE product, floored exactly) history points, and at most one less
    than that many changepoints."""
    var hist = Int(floor(Float64(n) * changepoint_range))
    var n_cp = max(min(n_changepoints, hist - 1), 0)
    return [hist, n_cp]


def prophet_run_changepoint_count(n_user: Int, n_cp: Int) -> Int:
    """Words of the changepoint buffer: the user's count, else the planned
    one, at least one."""
    return max(n_user, max(n_cp, 1))


def prophet_run_changepoints(entry: EntryRef, days: Int, user: Int, changepoints: Int, n: Int, n_user: Int,
                             hist: Int, n_cp: Int, start: Float64, t_scale: Float64) raises -> Int:
    """The changepoint plan (scaled float32 times); `n_user` -1 when the
    model has no user changepoints. The answer is their count, negative when
    a user changepoint falls outside the training data."""
    # cpu-route: changepoint plan over a handful of changepoints
    var addresses: List[Int] = [days, user, changepoints]
    var words: List[Int] = [n, n_user, hist, n_cp]
    var floats: List[Float64] = [start, t_scale]
    return xseq_run_glue(entry, XS_PROPHET_CHANGEPOINTS, addresses, words, floats)


def prophet_run_check_changepoints(count: Int) raises:
    if count < 0:
        raise Error("ValueError: Changepoints must fall within training data.")


def prophet_run_parameter_count(n_changepoints: Int, k: Int) -> Int:
    """Parameters per series: growth, offset, noise, one per changepoint,
    one per seasonal and holiday column."""
    return 3 + n_changepoints + k


def prophet_run_fit(entry: EntryRef, request: ProphetFitRequest) raises:
    """The MAP fit of every series (`XS_PROPHET_FIT`)."""
    var addresses: List[Int] = [request.y, request.t_scaled, request.phases, request.orders, request.holidays,
                                request.changepoints, request.priors, request.params, request.info]
    var words: List[Int] = [request.batch, request.n, request.n_seasons, request.nh, request.k, request.s,
                            1 if request.multiplicative else 0, request.max_iter]
    var floats: List[Float64] = [request.changepoint_prior_scale]
    request.trend.add(addresses, words)
    _ = xseq_run_glue(entry, XS_PROPHET_FIT, addresses, words, floats)


# ---------------------------------------------------------------- predict

def prophet_run_check_holidays_given(nh: Int, given: Bool) raises:
    if nh != 0 and not given:
        raise Error("ValueError: " + _P + "the model has holiday columns; pass them for t")


def prophet_run_check_order(order: Int) raises:
    if order < 0:
        raise Error("ValueError: ProphetForecaster Fourier orders must be nonnegative")


def prophet_run_check_schema(nh: Int, k: Int, feature_count: Int) raises:
    """The fitted feature schema: 2 * order columns per seasonality plus the
    holiday columns make the fitted K. `k` is not read when `nh` is
    negative."""
    if nh < 0 or k < 0 or feature_count + nh != k:
        raise Error("ValueError: ProphetForecaster seasonalities changed after fit; fit the model again")


def prophet_run_check_info_shape(rows: Int, cols: Int, batch: Int) raises:
    if rows != batch or cols != 4:
        raise Error("ValueError: ProphetForecaster fitted diagnostics shape disagrees")


def prophet_run_check_params_shape(cols: Int, n_changepoints: Int, k: Int) raises:
    if cols != prophet_run_parameter_count(n_changepoints, k):
        raise Error("ValueError: ProphetForecaster fitted parameter shape disagrees")


def prophet_run_check_holiday_columns(nh: Int, columns: Int) raises:
    if nh != 0 and columns != nh:
        raise Error("ValueError: ProphetForecaster holiday column count differs from fit")


def prophet_run_predict(entry: EntryRef, request: ProphetPredictRequest) raises:
    """The forecast and trend of every series: `XS_PROPHET_PREDICT_DAYS`
    (features built on the executor) when fused, `XS_PROPHET_PREDICT` from
    the feature call's buffers otherwise."""
    var words: List[Int] = [request.batch, request.m, request.n_seasons, request.nh, request.k,
                            request.n_changepoints, 1 if request.multiplicative else 0]
    if request.fused:
        var fused_addresses: List[Int] = [request.days, request.periods, request.params, request.info,
                                          request.orders, request.holidays, request.changepoints, request.yhat,
                                          request.trend]
        var floats: List[Float64] = [request.start, request.t_scale]
        request.growth.add(fused_addresses, words)
        _ = xseq_run_glue(entry, XS_PROPHET_PREDICT_DAYS, fused_addresses, words, floats)
    else:
        var addresses: List[Int] = [request.params, request.info, request.t_scaled, request.phases, request.orders,
                                    request.holidays, request.changepoints, request.yhat, request.trend]
        request.growth.add(addresses, words)
        _ = xseq_run_glue(entry, XS_PROPHET_PREDICT, addresses, words, List[Float64]())


# ---------------------------------------------------------------- typed fit preparation
# Lane py-tail (2026-11-15): the fit's input preparation as one typed entry.
# Before, the door interleaved the day conversion, the refusals, the
# automatic seasonalities, the feature and changepoint glue calls and the
# prior/order vectors with Python list and array work. Now the door unpacks
# the model's settings and the t/y/holiday buffers into the records below,
# calls `prophet_run_prepare_fit` and `prophet_run_fit_plan`, and publishes
# the plan. The glue calls, their argument words and the refusal order are
# the door's (days, float64 y, y rank, lengths, finite y, changepoints, then
# the door's holiday admission, then the fit): same entries, same bits.

comptime PROPHET_AUTO_AUTO = 0      # the string 'auto'
comptime PROPHET_AUTO_ON = 1        # True
comptime PROPHET_AUTO_OFF = 2       # False
comptime PROPHET_AUTO_ORDER = 3     # an explicit Fourier order


@fieldwise_init
struct ProphetSeason(Copyable, Movable):
    """One seasonality record: name, period in days, Fourier order, prior scale."""
    var name: String
    var period: Float64
    var fourier_order: Int
    var prior_scale: Float64


@fieldwise_init
struct ProphetAuto(Copyable, Movable):
    """One automatic seasonality setting (`yearly_seasonality`, ...): `kind`
    is a PROPHET_AUTO_* word; `order` is read for PROPHET_AUTO_ORDER."""
    var kind: Int
    var order: Int


@fieldwise_init
struct ProphetTimes(Copyable, Movable):
    """A time column: `src` is a contiguous float64 (n,) buffer, or int64
    nanoseconds when `datetime`."""
    var src: Int
    var n: Int
    var datetime: Bool


@fieldwise_init
struct ProphetFitInput(Copyable, Movable):
    """The fit's typed inputs. `n` is the series length; `y_finite` is read
    only after the length check."""
    var t: ProphetTimes
    # TOMBSTONE: y_float64 (the "float64 y is refused" flag) deleted 2026-11-27 by lane fp64-inputs: the door
    # converts float64 y once while packing the training buffer (now sequence/prophet_member_form.mojo, the C library's
    # Prophet form; tsa/prophet_input_marshal.mojo was deleted by lane caps-behind-c, recoverable at fb7dc9295a).
    var n: Int
    var y_finite: Bool
    var seasons: List[ProphetSeason]
    var yearly: ProphetAuto
    var weekly: ProphetAuto
    var daily: ProphetAuto
    var seasonality_prior_scale: Float64
    var has_user_changepoints: Bool
    var user_changepoints: ProphetTimes
    var changepoint_range: Float64
    var n_changepoints: Int


@fieldwise_init
struct ProphetFitPlan(Movable):
    """The prepared fit: every seasonality in publication order (the last
    `n_added` are the automatic additions), the points, start and scale, the
    feature buffers and the changepoint buffer (its first `s` entries are the
    plan)."""
    var seasons: List[ProphetSeason]
    var n_added: Int
    var n: Int
    var start: Float64
    var t_scale: Float64
    var t_scaled: List[Float32]
    var phases: List[Float32]
    var changepoints: List[Float32]
    var s: Int
    # lane w1180: of times that lie on the device (`prophet_run_prepare_fit_there`), the scaled times, the phases and, where
    # the fit placed them, the changepoints, each in a slot; the lists they stand for are then empty. Empty otherwise
    var there: List[ArcPointer[MemberLeft]]

    def address(self, which: Int) -> Int:
        """Where the fit reads the scaled times (0), the phases (1) or the changepoints (2): a slot's word or a host address."""
        if len(self.there) > which:
            return member_x_word(self.there[which][].slot.view())
        if which == 0:
            return Int(self.t_scaled.unsafe_ptr())
        return Int(self.phases.unsafe_ptr()) if which == 1 else Int(self.changepoints.unsafe_ptr())


def _prophet_days_into(entry: EntryRef, times: ProphetTimes, mut days: List[Float64], mut info: List[Float64]) raises:
    """`_days(t)` into native buffers; an empty `t` makes no call (info stays 0)."""
    days = List[Float64](length=times.n, fill=0.0)
    info = List[Float64](length=3, fill=0.0)
    if times.n:
        prophet_run_days(entry, times.src, Int(days.unsafe_ptr()), Int(info.unsafe_ptr()), times.n, times.datetime)
        _ = len(days)  # keep both buffers alive through the glue call above
        _ = len(info)


def _prophet_auto_season(mut seasons: List[ProphetSeason], name: String, setting: ProphetAuto, default_order: Int,
                         ok: Bool, prior_scale: Float64) -> Bool:
    """`_auto(name, arg, default_order, ok)`: True when it adds the season."""
    for i in range(len(seasons)):  # driver-loop: over the model's seasonalities (a name already present wins)
        if seasons[i].name == name:
            return False
    var use: Bool
    var order: Int
    if setting.kind == PROPHET_AUTO_AUTO:
        use = ok
        order = default_order
    elif setting.kind == PROPHET_AUTO_ON:
        use = True
        order = default_order
    elif setting.kind == PROPHET_AUTO_OFF:
        use = False
        order = 0
    else:
        use = True
        order = setting.order
    if use:
        seasons.append(ProphetSeason(name, prophet_run_auto_period(name), order, prior_scale))
    return use


def _prophet_auto_seasons(mut seasons: List[ProphetSeason], fit_input: ProphetFitInput, span: Float64,
                          dmin: Float64) -> Int:
    """Prophet's three automatic seasonalities, by the days' span and their least spacing; how many joined `seasons`."""
    var added = 0
    if _prophet_auto_season(seasons, "yearly", fit_input.yearly, 10, span >= 730, fit_input.seasonality_prior_scale):
        added += 1
    if _prophet_auto_season(seasons, "weekly", fit_input.weekly, 3, span >= 14 and dmin < 7,
                            fit_input.seasonality_prior_scale):
        added += 1
    if _prophet_auto_season(seasons, "daily", fit_input.daily, 4, span >= 2 and dmin < 1, fit_input.seasonality_prior_scale):
        added += 1
    return added


def _prophet_periods(seasons: List[ProphetSeason]) -> List[Float64]:
    """The seasonalities' periods, one 1.0 placeholder without any."""
    var periods = List[Float64](length=max(len(seasons), 1), fill=1.0)
    for i in range(len(seasons)):  # driver-loop: over the seasonalities (one period each)
        periods[i] = seasons[i].period
    return periods^


def prophet_run_prepare_fit(entry: EntryRef, fit_input: ProphetFitInput) raises -> ProphetFitPlan:
    """Days, refusals, automatic seasonalities, features and changepoints of
    one fit, in the door's former order. The caller keeps the `t`, `y` and
    user changepoint buffers alive and has released the GIL."""
    var days = List[Float64]()
    var info = List[Float64]()
    _prophet_days_into(entry, fit_input.t, days, info)
    prophet_run_check_days(Int(info[0]))
    prophet_run_check_lengths(fit_input.n, len(days))
    prophet_run_check_finite(fit_input.y_finite)
    var span = info[1]
    var seasons = fit_input.seasons.copy()
    var added = _prophet_auto_seasons(seasons, fit_input, span, info[2])
    var start = days[0]
    var t_scale = prophet_run_scale(span)
    var ns = len(seasons)
    var periods = _prophet_periods(seasons)
    var t_scaled = List[Float32](length=fit_input.n, fill=0.0)
    var phases = List[Float32](length=fit_input.n * max(ns, 1), fill=0.0)
    prophet_run_features(entry, Int(days.unsafe_ptr()), Int(periods.unsafe_ptr()), Int(t_scaled.unsafe_ptr()),
                         Int(phases.unsafe_ptr()), fit_input.n, ns, start, t_scale)
    _ = len(periods)  # keep the periods alive through the glue call above
    var user = List[Float64](length=1, fill=0.0)
    var n_user = -1
    var hist = 0
    var n_cp = 0
    if fit_input.has_user_changepoints:
        var user_info = List[Float64]()
        _prophet_days_into(entry, fit_input.user_changepoints, user, user_info)
        n_user = len(user)
    else:
        var plan = prophet_run_changepoint_plan(fit_input.n, fit_input.changepoint_range, fit_input.n_changepoints)
        hist = plan[0]
        n_cp = plan[1]
    var changepoints = List[Float32](length=prophet_run_changepoint_count(n_user, n_cp), fill=0.0)
    var s = prophet_run_changepoints(entry, Int(days.unsafe_ptr()), Int(user.unsafe_ptr()),
                                     Int(changepoints.unsafe_ptr()), fit_input.n, n_user, hist, n_cp, start, t_scale)
    _ = len(user)  # keep the user changepoints alive through the glue call above
    prophet_run_check_changepoints(s)
    return ProphetFitPlan(seasons^, added, len(days), start, t_scale, t_scaled^, phases^, changepoints^, s,
                          List[ArcPointer[MemberLeft]]())


def prophet_run_prepare_fit_there(route: DeviceRoute, fit_input: ProphetFitInput) raises -> ProphetFitPlan:
    """`prophet_run_prepare_fit` of times that lie in a slot of the hand-off store as float64 days (`fit_input.t.src` its
    word, below 0; lane w1180): the same refusals in the same order and the same operations over the same words, the scaled
    times and the phases left in slots. A changepoint that the fit places at point i has i's scaled time, the same
    subtraction, division and rounding, so the placed ones are those rows gathered there. The caller's changepoints are
    numbers of its construction: scaled on the host, and held against the first and the last day, which came home."""
    var entry = route.entry
    var n = fit_input.n
    var info = List[Float64](length=5, fill=0.0)
    var asked: List[Int] = [fit_input.t.src, 0, Int(info.unsafe_ptr())]
    var words: List[Int] = [fit_input.t.n, 0]
    _ = xseq_run_glue(entry, XS_PROPHET_DAYS, asked, words, List[Float64]())
    prophet_run_check_days(Int(info[0]))
    prophet_run_check_lengths(n, fit_input.t.n)
    prophet_run_check_finite(fit_input.y_finite)
    var seasons = fit_input.seasons.copy()
    var added = _prophet_auto_seasons(seasons, fit_input, info[1], info[2])
    var start = info[3]
    var t_scale = prophet_run_scale(info[1])
    var ns = len(seasons)
    var periods = _prophet_periods(seasons)
    var there = List[ArcPointer[MemberLeft]]()
    there.append(ArcPointer(MemberLeft(member_handoff_new(route, n, 1))))
    there.append(ArcPointer(MemberLeft(member_handoff_new(route, n, max(ns, 1)))))
    prophet_run_features(entry, fit_input.t.src, Int(periods.unsafe_ptr()), member_x_word(there[0][].slot.view()),
                         member_x_word(there[1][].slot.view()), n, ns, start, t_scale)
    _ = len(periods)  # keep the periods alive through the glue call above
    var changepoints = List[Float32]()
    var s = 1
    var plan = prophet_run_changepoint_plan(n, fit_input.changepoint_range, fit_input.n_changepoints)
    if not fit_input.has_user_changepoints and plan[1] > 0:
        if plan[0] > n:
            raise Error("prophet_changepoints: hist must be in [1, N]")  # (`prophet_changepoints`' own words)
        var placed = member_handoff_rows(there[0][].slot, prophet_changepoint_rows(plan[0], plan[1]))
        there.append(ArcPointer(MemberLeft(placed^)))
        s = plan[1]
    else:
        # the caller's, or none at all (Prophet's one at 0): the host's plan over the two days it reads
        var ends: List[Float64] = [info[3], info[4]]
        var user = List[Float64](length=1, fill=0.0)
        var n_user = -1
        if fit_input.has_user_changepoints:
            var user_info = List[Float64]()
            _prophet_days_into(entry, fit_input.user_changepoints, user, user_info)
            n_user = len(user)
        changepoints = List[Float32](length=prophet_run_changepoint_count(n_user, 0), fill=0.0)
        s = prophet_run_changepoints(entry, Int(ends.unsafe_ptr()), Int(user.unsafe_ptr()),
                                     Int(changepoints.unsafe_ptr()), 2, n_user, 0, 0, start, t_scale)
        _ = len(user)  # keep the caller's changepoints and the two days alive through the glue call above
        _ = len(ends)
        prophet_run_check_changepoints(s)
    return ProphetFitPlan(seasons^, added, n, start, t_scale, List[Float32](), List[Float32](), changepoints^, s, there^)


def prophet_run_prior_count(plan: ProphetFitPlan, nh: Int) -> Int:
    """K: two parameters per Fourier order of every seasonality, one per
    holiday column."""
    var k = nh
    for i in range(len(plan.seasons)):  # driver-loop: over the seasonalities
        k += max(2 * plan.seasons[i].fourier_order, 0)
    return k


def prophet_run_fit_plan(entry: EntryRef, plan: ProphetFitPlan, y: Int, batch: Int, holidays: Int, nh: Int,
                         holidays_prior_scale: Float64, params: Int, info: Int, multiplicative: Bool, max_iter: Int,
                         changepoint_prior_scale: Float64, growth: Int = 0, cap: Int = 0, floor: Int = 0) raises:
    """The MAP fit of every series from a prepared plan: the Fourier orders
    (one 0 placeholder without seasonalities) and the prior scale of every
    Fourier parameter, then of every holiday column (one 1.0 placeholder when
    K is 0), rounded to float32 as the door's arrays were. `params` is
    (batch, 3 + s + K) and `info` (batch, 4), float32, allocated by the
    caller, which keeps `y`, `holidays`, `params` and `info` alive and has
    released the GIL."""
    var ns = len(plan.seasons)
    var orders = List[Float32](length=max(ns, 1), fill=0.0)
    var priors = List[Float32]()
    for i in range(ns):  # driver-loop: over the seasonalities
        orders[i] = Float32(plan.seasons[i].fourier_order)
        for _ in range(2 * plan.seasons[i].fourier_order):  # driver-loop: over one seasonality's Fourier parameters (model structure)
            priors.append(Float32(plan.seasons[i].prior_scale))
    for _ in range(nh):  # driver-loop: over the holiday columns (model structure)
        priors.append(Float32(holidays_prior_scale))
    var k = len(priors)
    if k == 0:
        priors.append(Float32(1.0))
    var request = ProphetFitRequest(
        y, plan.address(0), plan.address(1), Int(orders.unsafe_ptr()), holidays,
        plan.address(2), Int(priors.unsafe_ptr()), params, info, batch, plan.n, ns, nh,
        k, plan.s, multiplicative, max_iter, changepoint_prior_scale, ProphetTrend(growth, cap, floor))
    prophet_run_fit(entry, request)
    _ = len(orders)  # keep the orders and priors alive through the glue call above
    _ = len(priors)


def prophet_run_copy_changepoints(plan: ProphetFitPlan, dst: Int) raises:
    """`changepoints_t_`: the plan's first `s` changepoints into the caller's
    float32 (s,) buffer."""
    if plan.s <= 0:
        return
    if dst == 0:
        raise Error("ProphetForecaster: null changepoint buffer")
    var target = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
    for i in range(plan.s):  # driver-loop: over the changepoints (model structure, at most n_changepoints)
        target[unsafe_offset=i] = plan.changepoints[i]


# ---------------------------------------------------------------- typed predict setup
# Lane bm-rest-graph (2026-11-23): what bindings/xseq_prophet_native_door.mojo `prophet_predict` composed over
# Python arrays between its UNPACK and the predict entry (the day conversion, the seasonal periods and Fourier
# orders, the separate feature call of an empty `t`, the no-holiday placeholder, the fitted-schema refusals, the
# predict request) as one typed RUN over one typed fitted plan. The door UNPACKs the fitted attributes into a
# `ProphetPredictPlan` once per predict (it read every one of them per predict before; the estimator's pickled
# attributes stay its only state, so pickle and get_params are untouched); a native check builds the same plan from
# a fit's own `ProphetFitPlan` (`prophet_predict_plan`). Same glue calls, words and refusal order: same bits.


@fieldwise_init
struct ProphetPredictPlan(Copyable, Movable):
    """The fitted state ProphetForecaster.predict reads. `periods` and
    `order_values` are the seasonalities' periods and Fourier orders in
    dictionary order (the orders as the values the model holds, rounded to
    float32 at the predict), `orders` their integer words (the schema
    check); `k` is 0 when `nh` is negative (never read then). `params`
    (batch, params_cols), `info` (info_rows, info_cols) and `changepoints`
    (n_changepoints,) are float32 addresses the caller keeps alive."""
    var periods: List[Float64]
    var order_values: List[Float64]
    var orders: List[Int]
    var start: Float64
    var t_scale: Float64
    var nh: Int
    var k: Int
    var multiplicative: Bool
    var params: Int
    var batch: Int
    var params_cols: Int
    var info: Int
    var info_rows: Int
    var info_cols: Int
    var changepoints: Int
    var n_changepoints: Int


@fieldwise_init
struct ProphetPredictInput(Copyable, Movable):
    """One predict call: the time column, the holiday matrix (float32 (m,
    holiday_cols), read when the plan's `nh` is not 0; else 0) and the
    float32 (batch, m) outputs the caller allocated."""
    var times: ProphetTimes
    var holidays: Int
    var holiday_cols: Int
    var yhat: Int
    var trend: Int


def prophet_predict_plan(plan: ProphetFitPlan, params: Int, batch: Int, info: Int, nh: Int, k: Int,
                         multiplicative: Bool) -> ProphetPredictPlan:
    """The predict plan of a fit's own typed output (`params` (batch, 3 + s
    + k) and `info` (batch, 4) from `prophet_run_fit_plan`). It reads the
    fit plan's changepoint buffer by address: keep `plan` alive."""
    var ns = len(plan.seasons)
    var periods = List[Float64](capacity=ns)
    var values = List[Float64](capacity=ns)
    var orders = List[Int](capacity=ns)
    for i in range(ns):  # driver-loop: over the seasonalities
        periods.append(plan.seasons[i].period)
        values.append(Float64(plan.seasons[i].fourier_order))
        orders.append(plan.seasons[i].fourier_order)
    return ProphetPredictPlan(periods^, values^, orders^, plan.start, plan.t_scale, nh, k, multiplicative, params,
                              batch, prophet_run_parameter_count(plan.s, k), info, batch, 4,
                              Int(plan.changepoints.unsafe_ptr()), plan.s)


def prophet_run_predict_setup(entry: EntryRef, plan: ProphetPredictPlan, request: ProphetPredictInput,
                              growth: Int = 0, cap: Int = 0, floor: Int = 0) raises:
    """ProphetForecaster.predict after its UNPACK: the days (no call for an
    empty `t`), the seasonal periods (a 1.0 placeholder without
    seasonalities), the separate feature call when `t` is empty (the fused
    entry builds the features otherwise), the Fourier orders (one 0
    placeholder), the fitted-schema refusals, then the forecast and trend
    into `request.yhat` / `request.trend`. The caller has released the GIL
    and keeps every address alive."""
    var m = request.times.n
    # (lane w1180) times in a slot are float64 days already, read there by the one call that builds the features from them
    var there = request.times.src < 0
    var days = List[Float64](length=1 if there else max(m, 1), fill=0.0)
    var day_info = List[Float64](length=3, fill=0.0)
    if m and not there:
        prophet_run_days(entry, request.times.src, Int(days.unsafe_ptr()), Int(day_info.unsafe_ptr()), m,
                         request.times.datetime)
    var ns = len(plan.periods)
    var periods = List[Float64](length=max(ns, 1), fill=1.0)
    for i in range(ns):  # driver-loop: over the seasonalities (one period each)
        periods[i] = plan.periods[i]
    var fused = m > 0
    var t_scaled = List[Float32](length=0 if fused else max(m, 1), fill=0)
    var phases = List[Float32](length=0 if fused else max(m * max(ns, 1), 1), fill=0)
    if not fused:
        prophet_run_features(entry, Int(days.unsafe_ptr()), Int(periods.unsafe_ptr()), Int(t_scaled.unsafe_ptr()),
                             Int(phases.unsafe_ptr()), m, ns, plan.start, plan.t_scale)
    var no_holidays = List[Float32](length=0 if plan.nh != 0 else max(m, 1), fill=0)
    var holidays = request.holidays if plan.nh != 0 else Int(no_holidays.unsafe_ptr())
    var orders = List[Float32](length=max(ns, 1), fill=0)
    for i in range(ns):  # driver-loop: over the seasonalities (one order each)
        orders[i] = Float32(plan.order_values[i])
    _prophet_fitted_schema(plan, request.holiday_cols)
    # The feature words of the route not taken stay 0: the fused entry reads
    # days, periods, start and scale; the plain one the feature call's
    # scaled times and phases.
    var predict = ProphetPredictRequest(
        fused, (request.times.src if there else Int(days.unsafe_ptr())) if fused else 0, Int(periods.unsafe_ptr()) if fused else 0,
        0 if fused else Int(t_scaled.unsafe_ptr()), 0 if fused else Int(phases.unsafe_ptr()), plan.params, plan.info,
        Int(orders.unsafe_ptr()), holidays, plan.changepoints, request.yhat, request.trend, plan.batch, m,
        ns, plan.nh, plan.k, plan.n_changepoints, plan.multiplicative, plan.start if fused else 0.0,
        plan.t_scale if fused else 0.0, ProphetTrend(growth, cap, floor))
    prophet_run_predict(entry, predict)
    _ = len(days)  # keep every native buffer alive through the glue calls above
    _ = len(day_info)
    _ = len(periods)
    _ = len(t_scaled)
    _ = len(phases)
    _ = len(no_holidays)
    _ = len(orders)


# ---------------------------------------------------------------- what a gradient through the fit reads (lane w1116)
# The fitted model's feature columns at given times, and the gradient of the fit's objective at the fitted parameters
# on given data: asked by ProphetForecaster.features and .objective_gradient, never by a fit or a predict. Both take
# the typed fitted plan a predict takes (`ProphetPredictPlan`) and make the day, feature and schema steps in the
# predict's order.


def _prophet_fitted_schema(plan: ProphetPredictPlan, holiday_cols: Int) raises:
    """What a predict, the features and the objective's gradient ask of the fitted model's shapes, in this order."""
    var feature_count = 0
    for i in range(len(plan.orders)):  # driver-loop: fitted feature-schema bounds before the native feature writer
        prophet_run_check_order(plan.orders[i])
        feature_count += 2 * plan.orders[i]
    prophet_run_check_schema(plan.nh, plan.k, feature_count)
    prophet_run_check_info_shape(plan.info_rows, plan.info_cols, plan.batch)
    prophet_run_check_params_shape(plan.params_cols, plan.n_changepoints, plan.k)
    prophet_run_check_holiday_columns(plan.nh, holiday_cols if plan.nh != 0 else 0)


def prophet_run_design(entry: EntryRef, plan: ProphetPredictPlan, times: ProphetTimes, holidays: Int,
                       holiday_cols: Int, t_scaled: Int, design: Int) raises:
    """The model's feature columns at `times` (`XS_PROPHET_DESIGN`): the scaled times into `t_scaled` (float32 (m,))
    and the columns its seasonal and holiday coefficients multiply into `design` (float32 (m, plan.k), row-major: each
    seasonality's sin / cos pairs in the model's order, then the holiday columns). `holidays` is the float32 (m,
    holiday_cols) matrix of those times, read when the fit had holidays. The caller keeps every address alive."""
    var m = times.n
    if m < 1:
        raise Error("ValueError: " + _P + "features takes at least one time")
    var days = List[Float64](length=m, fill=0.0)
    var day_info = List[Float64](length=3, fill=0.0)
    prophet_run_days(entry, times.src, Int(days.unsafe_ptr()), Int(day_info.unsafe_ptr()), m, times.datetime)
    if Int(day_info[0]) == 1:
        raise Error("ValueError: " + _P + "t must not hold NaN")
    var ns = len(plan.periods)
    var periods = List[Float64](length=max(ns, 1), fill=1.0)
    var orders = List[Float32](length=max(ns, 1), fill=0)
    for i in range(ns):  # driver-loop: over the seasonalities (one period and one order each)
        periods[i] = plan.periods[i]
        orders[i] = Float32(plan.order_values[i])
    _prophet_fitted_schema(plan, holiday_cols)
    var no_holidays = List[Float32](length=1, fill=0)
    var addresses: List[Int] = [Int(days.unsafe_ptr()), Int(periods.unsafe_ptr()), Int(orders.unsafe_ptr()),
                                holidays if plan.nh != 0 else Int(no_holidays.unsafe_ptr()), t_scaled, design]
    var words: List[Int] = [m, ns, plan.nh, plan.k]
    var floats: List[Float64] = [plan.start, plan.t_scale]
    _ = xseq_run_glue(entry, XS_PROPHET_DESIGN, addresses, words, floats)
    _ = len(days)  # keep every native buffer alive through the glue calls above
    _ = len(day_info)
    _ = len(periods)
    _ = len(orders)
    _ = len(no_holidays)


def prophet_run_slope(entry: EntryRef, plan: ProphetPredictPlan, priors: List[Float32], times: ProphetTimes, y: Int,
                      holidays: Int, holiday_cols: Int, changepoint_prior_scale: Float64, gradient: Int,
                      growth: Int = 0, cap: Int = 0, floor: Int = 0) raises:
    """The gradient of the fit's objective at the fitted parameters, on the data given (`XS_PROPHET_SLOPE`): `y`
    float32 (plan.batch, m) at `times` (the fit's own, or others: the model's start_ and t_scale_ scale them),
    `priors` the prior scale of every seasonal and holiday coefficient as the fit rounds them (one placeholder when
    the model has none), into `gradient` (float32 (plan.batch, 3 + s + K), in params_' order). The day, feature and
    schema steps are the fit's and the predict's. The caller keeps every address alive."""
    var m = times.n
    var days = List[Float64](length=max(m, 1), fill=0.0)
    var day_info = List[Float64](length=3, fill=0.0)
    if m:
        prophet_run_days(entry, times.src, Int(days.unsafe_ptr()), Int(day_info.unsafe_ptr()), m, times.datetime)
    prophet_run_check_days(Int(day_info[0]))
    if m < 2:
        raise Error("ValueError: " + _P + "y and t lengths differ, or fewer than 2 points")
    var ns = len(plan.periods)
    var periods = List[Float64](length=max(ns, 1), fill=1.0)
    var orders = List[Float32](length=max(ns, 1), fill=0)
    for i in range(ns):  # driver-loop: over the seasonalities (one period and one order each)
        periods[i] = plan.periods[i]
        orders[i] = Float32(plan.order_values[i])
    _prophet_fitted_schema(plan, holiday_cols)
    var t_scaled = List[Float32](length=m, fill=0)
    var phases = List[Float32](length=m * max(ns, 1), fill=0)
    prophet_run_features(entry, Int(days.unsafe_ptr()), Int(periods.unsafe_ptr()), Int(t_scaled.unsafe_ptr()),
                         Int(phases.unsafe_ptr()), m, ns, plan.start, plan.t_scale)
    var no_holidays = List[Float32](length=m, fill=0)
    var addresses: List[Int] = [y, Int(t_scaled.unsafe_ptr()), Int(phases.unsafe_ptr()), Int(orders.unsafe_ptr()),
                                holidays if plan.nh != 0 else Int(no_holidays.unsafe_ptr()), plan.changepoints,
                                Int(priors.unsafe_ptr()), plan.params, plan.info, gradient]
    var words: List[Int] = [plan.batch, m, ns, plan.nh, plan.k, plan.n_changepoints,
                            1 if plan.multiplicative else 0]
    var floats: List[Float64] = [changepoint_prior_scale]
    var trend = ProphetTrend(growth, cap, floor)
    trend.add(addresses, words)
    _ = xseq_run_glue(entry, XS_PROPHET_SLOPE, addresses, words, floats)
    _ = len(days)  # keep every native buffer alive through the glue calls above
    _ = len(day_info)
    _ = len(periods)
    _ = len(orders)
    _ = len(t_scaled)
    _ = len(phases)
    _ = len(no_holidays)
    _ = len(priors)
