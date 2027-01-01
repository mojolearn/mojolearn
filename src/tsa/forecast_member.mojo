# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARIMA as a MEMBER (core/member_abi.mojo), family 37
`MEMBER_FAMILY_FORECAST`.

One entry, `forecast_member_v2`, named by the family's route rows
(tsa/member_route_rows_forecast.mojo). It
runs the family's existing typed RUN (core/arima_run.mojo: `arima_fit_run`,
`arima_forecast_run`, the resident prepare / query / release) over the
operations entry of the `DeviceRoute` it is handed, the same entry the
estimator's own door (bindings/tsa_arima_native_door.mojo `_arima_fit`,
`arima_predict` with `forecast`) calls. No kernel is touched.

THE FORECAST FORM (MEMBER_CAN_FORECAST): FIT reads the series in `y`, host
float32, observations x series; optional regressors in `x` (host float32,
(series * observations) x n_exog, every series' observations in turn: the
series-major form's block).
PREDICT writes `dst` = horizon x series float32: `dst.rows` is the horizon;
with regressors `x` holds the future ones, (series * horizon) x n_exog.

KINDS: 0 ARIMA.

ROUTE SLOTS (filled by providers/python/member_forecast_boundary_door.mojo):
  * `entry`: the ARIMA operations entry of the route's image
    (`arima_route`, the door's route); `flags` its ARIMA_HAS_* bits.

MEMBER_OP_NEW parameters (Float64 words, 11): [0] kind 0; [1 .. 7] the
order p, d, q and the seasonal order P, D, Q, s; [8] the trend's word
(core/arima_trend_word.mojo: 0 none, 1 an intercept, bit j the power j of time, bit 30
simple_differencing=False, bits 26 to 28 what the fit searches; the `k` of every native entry); [9] method code (the connected `arima_methods` table's code of `method`);
[10] maxiter.

FITTED-STATE BLOCKS, in index order:
  0 `MEMBER_BLOCK_SCALARS` float64 [kind, series, observations, n_exog,
    complexity N];
  1 `MEMBER_BLOCK_FAMILY` float32 series x observations: `_y`;
  2 `+1` float32 (series * observations) x n_exog: `_exog` (rows 0: none);
  3 `+2` float32 series x N: `params_`;  4 `+3` `x_`;  5 `+4` `x0_`;
  6 `+5` float32 1 x 2 series: the log-likelihoods then `fx_`;
  7 `+6` int32 1 x 2 series: `n_iter_` then `retcode_`;
  8 `+7` float64 1 x 2 series: `aic_` then `bic_`.
An import needs blocks 0, 1, 3 (and 2 with regressors); the rest are
optional (a predict reads only the series, the regressors and params_).

THE PUBLIC FORM (lane typed-core-L7, wave 4b; the estimator's own
predict, bindings/tsa_arima_native_door.mojo `arima_predict_fields`):
IMPORT with `MEMBER_SERIES_MAJOR` BORROWS the series (series x
observations), regressors ((series * observations) x n_exog) and params_
(series x N) blocks in place (the caller's held owner pins them); with
MEMBER_IMPORT_DONE `call.classes` 1 says the caller froze them read-only,
so a resident copy may be made, 0 that every predict reads them in place
(the door's per-call path). PREDICT with `MEMBER_SERIES_MAJOR` writes
`dst` = series x width; with `MEMBER_PREDICT_SPAN` it is the estimator's
`predict(start, end)` (start in `call.classes`, end = start + width) through
the predict kernels, else the forecast; future regressors in `x` as
(series * future rows) x n_exog. FIT with `MEMBER_SERIES_MAJOR` (lane
typed-core-L7, wave 5; the estimator's own fit, `_arima_fit`): `y` series x
observations and `x` (series * observations) x n_exog BORROWED in place
(`_fit_major`); the fitted blocks are the state's, which the door publishes
as views (params_, x_, x0_).

THE C FORM (lane P3-M-FCST, C_LIBRARY_PASS3_SPEC.md 2.2 / 2.6: ARIMA.forecast
and .predict through mojolearn_member_call_named): a state whose FIT was
series-major (MEMBER_SERIES_MAJOR: the C library's and the Mojo API's fit by
name, core/schema/forecast.json "fit_flag"), or whose IMPORT_DONE carried
that flag, answers a PREDICT WITHOUT MEMBER_SERIES_MAJOR in the estimator's
own public form, series x width, its scalars in the call's option words
(MEMBER_FIT_OPTIONS, the method's keywords packed by the schema):
  * `predict(start=0, end=None)`: plain PREDICT; option words [0] start,
    [1] end, [2] 1 when end was given (None: the fitted length); no option
    words at all is predict() (start 0, end n_obs).
  * `forecast(steps)`: PREDICT with MEMBER_FAMILY_QUERY, `call.block`
    ARIMA_QUERY_FORECAST (0); option word [0] steps (required).
  * `predict_interval(start, end, level)` and `forecast_interval(steps,
    level)`: the queries ARIMA_QUERY_PREDICT_INTERVAL (2) and
    ARIMA_QUERY_FORECAST_INTERVAL (3), the words of the two methods above and
    then the level (word 3, word 1); no dst: the point predictions and the
    two bounds are kept (`_interval`) and read as the blocks `+50` .. `+52`.
  `dst` is series x (end - start) (forecast: series x steps); future
  regressors in `x` as (series * future rows) x n_exog, the fit's form. The
  C form is translated into the door's words (MEMBER_SERIES_MAJOR, with
  MEMBER_PREDICT_SPAN and start in `call.classes` for predict) and runs the
  ONE predict body below (`_predict`): the same kernels and bits as the
  Python door's `arima_predict_fields`, whose argument refusals (steps,
  start < end) are made here in its words. The Python door and the meta
  forms pass their flags as before and never reach the C form. An UNFITTED
  state's PREDICT without MEMBER_SERIES_MAJOR is the C form's too (lane
  AUDIT-P3-M-FCST: it fell to `_predict`'s member words), so its refusal is
  Python's: predict's NotFittedError of the public door
  (bindings/tsa_public_native_door.mojo `classical_require_fitted`, before
  the arguments are read), forecast's "call fit() before forecast"
  (bindings/tsa_arima_native_door.mojo `arima_predict`).

NAMED BLOCKS (EXPORT by name only, never by index or IMPORT; lane P3-M-FCST:
the Python class's named views into params_, bindings/arima_lifecycle_pyapi_door.mojo
`arima_parameter`, here as strided views of the params block, no copy):
  `+8` mu_ (series x 1; refused without an intercept), `+9` beta_ (series x
  the trend's powers of time then n_exog; refused without either), `+10` ar_ (series x p), `+11` ma_
  (series x q), `+12` sar_ (series x P), `+13` sma_ (series x Q), `+14`
  sigma2_ (series x 1); `+15` the eleven NEW words (float64 1 x 11), `+32`
  k_ (float64 1 x 1, 1 with an intercept; both answered before a fit, as the
  Python class sets k_ at construction).

THE LIFETIME RULE (lane fam2-g; state-exact since lane PASS2-WIRE): a state
answers MEMBER_BORROWS_FIT while it borrows a block, since a
series-major FIT borrows `y` (and `x`); EXPORT with MEMBER_EXPORT_OWN copies
every block the state still borrows into words it owns, once (a caller that
does not pin the fit's buffers, the C library and the Mojo API through
core/member_host_door.mojo, asks it right after FIT; the Python door pins its
arrays and never asks). A state that borrows nothing copies nothing.

RESIDENT STATE: on a route with the resident operations (a GPU image), the
first PREDICT of a fitted state uploads it once (`arima_resident_prepare_run`)
and every predict queries it, as the estimator's own predict record does;
refit, import and FREE release it.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted; the store's lock covers only mint, free and
the handle lookup. The series copy and the forecast publication split their
series (or rows) across the host workers; the fit and the forecast are the
image's own batched operations.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_RESULT_THERE, MEMBER_READS_SERIES
from std.math import isnan
from std.memory import ArcPointer, unsafe_memcpy
# lane w1132d: the series and a prediction in slots of the hand-off store
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.io.io_enter import MemberHanded, member_y_home
from core.io.io_block import member_handoff_copy
from core.io.io_core import (
    member_handoff_finite, member_handoff_home, member_handoff_read, member_handoff_route, member_word_view,
    member_words_view, member_x_word,
)
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.member_predict_dst import MemberLeft
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_FORECAST, MEMBER_HOME_HOST, MEMBER_HOME_HANDOFF,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_BORROWS_FIT,
    MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_series import MEMBER_SERIES_MAJOR, MEMBER_PREDICT_SPAN
from core.abi.abi_core import MEMBER_GIL_FREE
from core.member_refusals import member_not_fitted
from core.device_route import DeviceRoute
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_unlock, shared_slot_try_lock
from core.member_store import MemberStore
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_column import host_transpose_f32 as _transpose  # lane dedup-core: the one body
from arima.arima_run import (
    arima_fit_run, arima_forecast_run, arima_predict_run, arima_route_fits, arima_route_resident, arima_resident_prepare_run,
    arima_resident_release_run, arima_resident_query_run,
)
from arima.tsa_arima_run import _penalties
from arima.tsa_arima_resident_run import arima_resident_words
from arima.impl.css_body import ARIMA_FIT_STARTS, ARIMA_METHOD_MLE
from core.arima_trend_word import (
    ARIMA_ASKS_VARIANCE, ARIMA_WORD_END, arima_frees_ar, arima_keeps_differences, arima_trend_check, arima_trend_count,
    arima_trend_intercept,
)
from tsa.exog_rows import forecast_exog_rows
from tsa.forecast_admit import forecast_admit_series
# the interval methods
from core.entry_table import entry_ref_call
from core.normal_dist_helpers_run import normal_inv_cdf64
from core.xseq_entry_table import XS_ARIMA_INTERVAL
from sequence.forecast_levels import FL_HI, FL_LO, FL_MEAN, ForecastIntervals

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _KIND_ARIMA = 0
comptime _WORDS = 11
comptime _SCALAR_WORDS = 5
comptime _BLOCK_SERIES = MEMBER_BLOCK_FAMILY
comptime _BLOCK_EXOG = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_X = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_X0 = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_STATS = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_FLAGS = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_ICS = MEMBER_BLOCK_FAMILY + 7
# The named blocks (by name only; module note "NAMED BLOCKS", lane P3-M-FCST).
comptime _BLOCK_MU = MEMBER_BLOCK_FAMILY + 8
comptime _BLOCK_BETA = MEMBER_BLOCK_FAMILY + 9
comptime _BLOCK_AR = MEMBER_BLOCK_FAMILY + 10
comptime _BLOCK_MA = MEMBER_BLOCK_FAMILY + 11
comptime _BLOCK_SAR = MEMBER_BLOCK_FAMILY + 12
comptime _BLOCK_SMA = MEMBER_BLOCK_FAMILY + 13
comptime _BLOCK_SIGMA2 = MEMBER_BLOCK_FAMILY + 14
comptime _BLOCK_WORDS = MEMBER_BLOCK_FAMILY + 15
# Task T17 (2026-12-22), by name only: statsmodels' fittedvalues and resid of the fitted series (their own range, 30 ..
# 31), made at the first read of either after a fit or import (`_resid_block`)
comptime _BLOCK_FITTEDVALUES = MEMBER_BLOCK_FAMILY + 30
comptime _BLOCK_RESID = MEMBER_BLOCK_FAMILY + 31
comptime _BLOCK_K = MEMBER_BLOCK_FAMILY + 32
#: `call.block` of a PREDICT with MEMBER_FAMILY_QUERY in the C form (module note): ARIMA.forecast(steps).
comptime ARIMA_QUERY_FORECAST = 0
#: predict_interval(start, end, exog, level) and forecast_interval(steps, exog, level), AutoARIMA's numbers
comptime ARIMA_QUERY_PREDICT_INTERVAL = 2
comptime ARIMA_QUERY_FORECAST_INTERVAL = 3
#: their results' blocks, by name only: the point predictions, the lower, the upper bounds
comptime _BLOCK_INTERVAL = MEMBER_BLOCK_FAMILY + 50
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _A = "ARIMA: "
# The public door's prefix (bindings/tsa_arima_native_door.mojo `_A`): the C form's argument refusals are its words.
comptime _A_DOOR = "mojolearn ARIMA: "


struct ForecastMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var words: List[Float64]
    var scalars: List[Float64]
    var series: List[Float32]
    var exog: List[Float32]
    var params: List[Float32]
    var x: List[Float32]
    var x0: List[Float32]
    var stats: List[Float32]
    var flags: List[Int32]
    var ics: List[Float64]
    # The resident upload of the fitted state (0: none) and the route that
    # made it (its release goes through the same entry).
    var resident: Int
    var resident_route: DeviceRoute
    # BORROWED blocks (an IMPORT with MEMBER_SERIES_MAJOR): their addresses
    # and word counts (0: the owned lists above), and whether the caller
    # froze them (a resident copy is allowed; owned lists always are).
    var series_at: Int
    var series_count: Int
    var exog_at: Int
    var exog_count: Int
    var params_at: Int
    var params_count: Int
    var frozen: Bool
    # The predict claim (round 3 R3-NN; V4): one word, 0 free, 1 while a predict builds or queries the resident
    # upload above (`resident`, `resident_route`). A heap word so its address stays put when the slot is copied
    # into its chunk.
    var claim: List[Int64]
    # THE C FORM (module note; lane P3-M-FCST): the state's FIT (or IMPORT_DONE) was series-major, so a PREDICT
    # without MEMBER_SERIES_MAJOR is the estimator's public predict / forecast with its keywords in option words.
    var major: Bool
    # Task T17 (V7): fittedvalues_ then resid_ (series x observations each), made at the first read of either after a
    # fit or import (`_resid_block`), empty until then; dropped by the next fit or import.
    var pair: List[Float32]
    # k_ (V8): 1 with an intercept, 0 without, from the trend's word at `_new`.
    var intercept: List[Float64]
    # V9: the last interval call's point predictions, lower and upper bounds (series x steps each; `_interval`),
    # dropped by the next fit or import.
    var intervals: ForecastIntervals
    # V10: the series of a fit given it in a hand-off slot (series x observations float32), in a slot of the state's own
    # (one or none): `series_at` is then its address word (below 0), which the kernels' uploads read, and `series` stays
    # empty until a host reader asks (`_series_host`).
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.intervals = ForecastIntervals()
        self.intercept = List[Float64](length=1, fill=0.0)
        self.fitted = False
        self.major = False
        self.pair = List[Float32]()
        self.words = List[Float64]()
        self.scalars = List[Float64]()
        self.series = List[Float32]()
        self.exog = List[Float32]()
        self.params = List[Float32]()
        self.x = List[Float32]()
        self.x0 = List[Float32]()
        self.stats = List[Float32]()
        self.flags = List[Int32]()
        self.ics = List[Float64]()
        self.resident = 0
        self.resident_route = DeviceRoute(0)
        self.claim = List[Int64](length=1, fill=Int64(0))
        self.series_at = 0
        self.series_count = 0
        self.exog_at = 0
        self.exog_count = 0
        self.params_at = 0
        self.params_count = 0
        self.frozen = True


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# ForecastMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock). V6: the store became MemberStoreTable[ForecastMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 (audit XC, wave 6): ForecastMemberSlot gained the borrowed blocks' fields (`series_at`, `exog_at`,
# `params_at`, their counts, `frozen`) this wave (THE RULE, core/shared_slot.mojo).
# V4 (round 3 R3-NN): ForecastMemberSlot gained `claim` (the predict claim word).
# V5 (lane P3-M-FCST): ForecastMemberSlot gained `major` (the C form of predict / forecast).
# V7 (task T17, 2026-12-22): ForecastMemberSlot gained `pair` (fittedvalues_ and resid_, made at their first read).
# V8 (ARIMA's time trend): ForecastMemberSlot gained `intercept` (k_).
# V9: ForecastMemberSlot gained `intervals` (predict_interval's and forecast_interval's results).
# V10: ForecastMemberSlot gained `there` (the series in a slot of the state's own).
comptime _STORE = MemberStore[ForecastMemberSlot, "MojolearnForecastMemberStoreV10", 10, "ARIMA", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[ForecastMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _clear(slot: _SlotP):
    slot[].fitted = False
    slot[].major = False
    slot[].there = List[ArcPointer[MemberLeft]]()
    slot[].intervals = ForecastIntervals()
    slot[].pair = List[Float32]()
    slot[].scalars = List[Float64]()
    slot[].series = List[Float32]()
    slot[].exog = List[Float32]()
    slot[].params = List[Float32]()
    slot[].x = List[Float32]()
    slot[].x0 = List[Float32]()
    slot[].stats = List[Float32]()
    slot[].flags = List[Int32]()
    slot[].ics = List[Float64]()
    slot[].series_at = 0
    slot[].series_count = 0
    slot[].exog_at = 0
    slot[].exog_count = 0
    slot[].params_at = 0
    slot[].params_count = 0
    slot[].frozen = True


def _series(slot: _SlotP) -> Int:
    """The series as the kernels' uploads read it: a host address, or the address word of the state's own slot (below 0)."""
    return slot[].series_at if slot[].series_at != 0 else Int(slot[].series.unsafe_ptr())


def _series_host(slot: _SlotP) raises -> Int:
    """The series' host words, for a reader on the host (the fitted attributes y_ and resid_, a saved model): those of a
    slot brought home at the first such read, once a fit, counted; the kernels go on reading the slot."""
    if slot[].series_at >= 0:
        return _series(slot)
    if len(slot[].series) == 0:
        var home = List[Float32](length=slot[].series_count, fill=0.0)
        member_handoff_read(slot[].there[0][].slot, Int(home.unsafe_ptr()))
        slot[].series = home^
    return Int(slot[].series.unsafe_ptr())


def _series_len(slot: _SlotP) -> Int:
    return slot[].series_count if slot[].series_at != 0 else len(slot[].series)


def _exog(slot: _SlotP) -> Int:
    return slot[].exog_at if slot[].exog_at != 0 else Int(slot[].exog.unsafe_ptr())


def _exog_len(slot: _SlotP) -> Int:
    return slot[].exog_count if slot[].exog_at != 0 else len(slot[].exog)


def _params(slot: _SlotP) -> Int:
    return slot[].params_at if slot[].params_at != 0 else Int(slot[].params.unsafe_ptr())


def _params_len(slot: _SlotP) -> Int:
    return slot[].params_count if slot[].params_at != 0 else len(slot[].params)


def _release_resident(slot: _SlotP) raises:
    """Release the resident upload (outside the store's lock)."""
    if slot[].resident != 0:
        var handle = slot[].resident
        slot[].resident = 0
        arima_resident_release_run(slot[].resident_route, handle)


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is what
    `_clear` leaves, with no resident upload and its own free claim word)."""
    var state = ForecastMemberSlot()
    state.intercept[0] = Float64(arima_trend_intercept(Int(words[8])))
    state.words = words^
    return _STORE.mint(state^)


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if not view.dense_host(dtype):
        var kind = String("float32") if dtype == MEMBER_F32 else (
            String("int32") if dtype == MEMBER_I32 else String("float64"))
        raise Error("TypeError: an ARIMA member reads " + what + " as a dense host " + kind + " view")


def _whole(call: _CallP) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: an ARIMA member reads whole host views (no row or column index)")


# _transpose: deleted by lane dedup-core (2026-12-10); the one body is core/host_column.mojo `host_transpose_f32`,
# imported as `_transpose`.


def _order(slot: _SlotP) -> List[Int]:
    """[p, d, q, P, D, Q, s]."""
    ref w = slot[].words  # read in place (care-trees-stats: the state's NEW words were copied per call)
    var out: List[Int] = [Int(w[1]), Int(w[2]), Int(w[3]), Int(w[4]), Int(w[5]), Int(w[6]), Int(w[7])]
    return out^


def _complexity(order: List[Int], k: Int, n_exog: Int) -> Int:
    """The parameters per series; `k` is the trend's word: its intercept, and a coefficient a power of time."""
    return (order[0] + order[2] + order[3] + order[5] + arima_trend_intercept(k) + arima_trend_count(k) + n_exog + 1)


def _copy_f32(view: MemberMatrix) -> List[Float32]:
    var count = view.rows * view.cols
    var words = List[Float32](length=count, fill=0.0)
    if count:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=count)
    return words^


def _method_word(slot: _SlotP, call: _CallP, batch: Int, big_n: Int, mut x0: List[Float32]) raises -> Int:
    """The fit's method word (arima/impl/css_body.mojo THE FIT'S METHOD WORD): the constructor's method with the fit's
    keywords, option word 0 truncate, word 1 the count of start_params, whose values follow word 2, its form. Starting
    parameters are copied into x0, which the fit reads and then overwrites with the point it started from: a row of N a
    series, or one row for every series. Once per fit; without keywords one test."""
    var method = Int(slot[].words[9])
    var count = _option_count(call)
    if count == 0:
        return method
    var w = _F64P(unsafe_from_address=call[].params)
    var truncate = Int(w[unsafe_offset=0])
    if truncate > 0 and method == ARIMA_METHOD_MLE:
        raise Error("ValueError: " + String(_A_DOOR) + "truncate says where the conditional sum of squares starts, and "
            + "method='ml' sums none; use method='css' or 'css-ml'")
    method |= truncate << 8
    var given = Int(w[unsafe_offset=1]) if count > 1 else 0
    if given == 0:
        return method
    if given != big_n and given != batch * big_n:
        raise Error("ValueError: " + String(_A_DOOR) + "start_params holds " + String(given) + " values; this model has "
            + String(big_n) + " parameters a series (mu, beta, ar, ma, sar, sma, sigma2), and takes one row of them or a "
            + "row for each of its " + String(batch) + " series")
    if count < 3 + given:
        raise Error("mojolearn: internal error (please report it): ARIMA's start_params ends before its values")
    for i in range(batch * big_n):  # small-loop(the starting parameters, once per fit that gives them)
        x0[i] = Float32(w[unsafe_offset=3 + (i % given)])
    return method | ARIMA_FIT_STARTS


def _fit_major(slot: _SlotP, call: _CallP) raises:
    """THE PUBLIC FIT (lane typed-core-L7, wave 5; MEMBER_SERIES_MAJOR on FIT, the estimator's own fit,
    bindings/tsa_arima_native_door.mojo `_arima_fit`, whose RUN this is, moved unchanged): `y` is the
    door's series-major float32 copy (series x observations) and, with regressors, `x` its
    (series * observations) x n_exog block: both BORROWED (no copy; the caller's held owner pins them as
    `_y` / `_exog`). The fitted blocks (params_, x_, x0_, the log-likelihoods and fx_, n_iter_ and
    retcode_, aic_ and bic_) are this state's, written by the one `arima_fit_run`, as the door's arrays
    were. The borrowed blocks are not frozen (`frozen` False): this state is the fit's publication; the
    public predict imports its own state on its first call, freezing what the door's first predict froze."""
    _dense(call[].y, MEMBER_F32, "the series y (series x observations)")
    var batch = call[].y.rows
    var n_obs = call[].y.cols
    forecast_admit_series(batch, n_obs)  # the door's words (lane fam1-g); the Python door checked first
    var n_exog = 0
    if call[].x.rows > 0:
        call[].x = forecast_exog_rows(call[].x, batch * n_obs, batch)  # lane runtime-decisions: any rank, laid out
        _dense(call[].x, MEMBER_F32, "the regressors x ((series * observations) x n_exog)")
        if call[].x.rows != batch * n_obs:
            raise Error("ValueError: " + String(_A) + "dimensions mismatch, the regressors and y differ in rows")
        n_exog = call[].x.cols
        if n_exog < 1:  # the door's words (bindings/tsa_arima_native_door.mojo:147); once per fit
            raise Error("ValueError: " + String(_A_DOOR) + "exog has no regressor columns, shape ("
                + String(call[].x.rows) + ", 0)")
    if not arima_route_fits(call[].route):
        raise Error("AttributeError: the ARIMA binding has no arima_fit")
    _release_resident(slot)
    _clear(slot)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var order = _order(slot)
    var k = Int(w[unsafe_offset=8])
    var big_n = _complexity(order, k, n_exog)
    var total = batch * big_n
    # Without regressors the kernel still reads a live address (the door's one-word `_no_exog`).
    var no_exog = List[Float32](length=1, fill=0.0)
    var exog_at = call[].x.data if n_exog > 0 else Int(no_exog.unsafe_ptr())
    var params = List[Float32](length=total, fill=0.0)
    var x = List[Float32](length=total, fill=0.0)
    var x0 = List[Float32](length=total, fill=0.0)
    var stats = List[Float32](length=2 * batch, fill=0.0)
    var flags = List[Int32](length=2 * batch, fill=0)
    var ics = List[Float64](length=2 * batch, fill=0.0)
    var pens = _penalties(order, big_n, n_obs)
    var method = _method_word(slot, call, batch, big_n, x0)
    var written = arima_fit_run(call[].route, call[].y.data, exog_at, Int(params.unsafe_ptr()), Int(x.unsafe_ptr()),
        Int(x0.unsafe_ptr()), Int(stats.unsafe_ptr()), Int(flags.unsafe_ptr()), Int(ics.unsafe_ptr()), batch, n_obs,
        order, k, n_exog, method, Int(w[unsafe_offset=10]), pens[0], pens[1])
    _ = len(no_exog)  # read through its address by the fit above
    if written != total:
        raise Error("RuntimeError: mojolearn ARIMA: the fit wrote " + String(written) + " parameters, batch_size * N is "
            + String(total) + " (an internal error: the parameter count of the order disagrees; please report it)")
    slot[].series_at = call[].y.data
    slot[].series_count = batch * n_obs
    if call[].y.data < 0:
        # (lane w1132d) the series lies in the caller's slot, which goes when the fit returns: a copy of the state's own,
        # made on the device
        slot[].there.append(ArcPointer(MemberLeft(member_handoff_copy(call[].route, call[].y))))
        slot[].series_at = member_x_word(slot[].there[0][].slot.view())
    if n_exog > 0:
        slot[].exog_at = call[].x.data
        slot[].exog_count = batch * n_obs * n_exog
    # (nothing borrowed where the series is a slot of the state's own and there are no regressors: a resident copy may be made)
    slot[].frozen = slot[].series_at < 0 and n_exog == 0
    slot[].params = params^
    slot[].x = x^
    slot[].x0 = x0^
    slot[].stats = stats^
    slot[].flags = flags^
    slot[].ics = ics^
    slot[].scalars = [Float64(_KIND_ARIMA), Float64(batch), Float64(n_obs), Float64(n_exog), Float64(big_n)]
    slot[].major = True  # THE C FORM of its predict (module note; lane P3-M-FCST)
    slot[].fitted = True


def _fit(slot: _SlotP, call: _CallP) raises:
    _whole(call)
    if call[].fit_output != 0:
        member_unsupported("ARIMA", call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: an ARIMA member fits without sample weights")
    if call[].x.data < 0:
        # (lane w1132d) regressors in a slot: their layout, their finite test and the constant column's are host passes
        # (arima/exog_layout.mojo), so they are brought home once, counted, and the state keeps its own copy
        var home = member_handoff_home(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols))
        call[].x = member_words_view(home, call[].x.rows, call[].x.cols)
        _fit_given(slot, call)
        if slot[].exog_at != 0:
            slot[].exog = _borrowed_copy(slot[].exog_at, slot[].exog_count)
            slot[].exog_at = 0
            slot[].frozen = slot[].series_at < 0  # (a series the caller lent is still borrowed)
        _ = len(home)  # read through its address above
        return
    _fit_given(slot, call)


def _fit_given(slot: _SlotP, call: _CallP) raises:
    """`_fit` of regressors in host words, or none."""
    if (call[].flags & MEMBER_SERIES_MAJOR) != 0:
        _fit_major(slot, call)
        return
    var y_home = List[Float32]()
    member_y_home(call, y_home)  # (observations x series is laid out series by series on the host: one compare)
    _dense(call[].y, MEMBER_F32, "the series y (observations x series)")
    var n_obs = call[].y.rows
    var batch = call[].y.cols
    forecast_admit_series(batch, n_obs)  # the door's words (lane fam1-g): the C / meta form had no empty check
    var n_exog = 0
    if call[].x.rows > 0:
        call[].x = forecast_exog_rows(call[].x, batch * n_obs, batch)  # lane runtime-decisions: any rank, laid out here
        _dense(call[].x, MEMBER_F32, "the regressors x ((series * observations) x n_exog)")
        if call[].x.rows != batch * n_obs:
            raise Error("ValueError: " + String(_A) + "dimensions mismatch, the regressors have " + String(call[].x.rows)
                + " rows and need one per series and observation, " + String(batch * n_obs)
                + ": every series' observations in turn")
        n_exog = call[].x.cols
        if n_exog < 1:  # the door's words (bindings/tsa_arima_native_door.mojo:147); once per fit
            raise Error("ValueError: " + String(_A_DOOR) + "exog has no regressor columns, shape ("
                + String(call[].x.rows) + ", 0)")
    if not arima_route_fits(call[].route):
        raise Error("AttributeError: the ARIMA binding has no arima_fit")
    _release_resident(slot)
    _clear(slot)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var order = _order(slot)
    var k = Int(w[unsafe_offset=8])
    var big_n = _complexity(order, k, n_exog)
    var total = batch * big_n
    # The estimator's own fit keeps a private series-major copy (`_y`) and,
    # with regressors, a private copy of them (`_exog`).
    var series = List[Float32](length=batch * n_obs, fill=0.0)
    _transpose(call[].y.data, Int(series.unsafe_ptr()), n_obs, batch)
    _ = len(y_home)  # read through call.y above
    var exog = _copy_f32(call[].x) if n_exog > 0 else List[Float32](length=1, fill=0.0)
    var params = List[Float32](length=total, fill=0.0)
    var x = List[Float32](length=total, fill=0.0)
    var x0 = List[Float32](length=total, fill=0.0)
    var stats = List[Float32](length=2 * batch, fill=0.0)
    var flags = List[Int32](length=2 * batch, fill=0)
    var ics = List[Float64](length=2 * batch, fill=0.0)
    var pens = _penalties(order, big_n, n_obs)
    var method = _method_word(slot, call, batch, big_n, x0)
    var written = arima_fit_run(call[].route, Int(series.unsafe_ptr()), Int(exog.unsafe_ptr()),
        Int(params.unsafe_ptr()), Int(x.unsafe_ptr()), Int(x0.unsafe_ptr()), Int(stats.unsafe_ptr()),
        Int(flags.unsafe_ptr()), Int(ics.unsafe_ptr()), batch, n_obs, order, k, n_exog, method, Int(w[unsafe_offset=10]),
        pens[0], pens[1])
    if written != total:
        raise Error("RuntimeError: " + String(_A) + "the fit wrote " + String(written)
            + " parameters, batch_size * N is " + String(total))
    slot[].series = series^
    if n_exog > 0:
        slot[].exog = exog^
    slot[].params = params^
    slot[].x = x^
    slot[].x0 = x0^
    slot[].stats = stats^
    slot[].flags = flags^
    slot[].ics = ics^
    slot[].scalars = [Float64(_KIND_ARIMA), Float64(batch), Float64(n_obs), Float64(n_exog), Float64(big_n)]
    slot[].fitted = True


def _predict(slot: _SlotP, call: _CallP) raises:
    if not slot[].fitted:
        member_not_fitted("ARIMA")
    _whole(call)
    var batch = Int(slot[].scalars[1])
    var n_obs = Int(slot[].scalars[2])
    var n_exog = Int(slot[].scalars[3])
    var major = (call[].flags & MEMBER_SERIES_MAJOR) != 0
    var span = (call[].flags & MEMBER_PREDICT_SPAN) != 0
    var width: Int
    if major:
        # series x width (the public estimator's own result layout).
        if (call[].dst.data == 0 or call[].dst.rows <= 0 or call[].dst.home != MEMBER_HOME_HOST
                or call[].dst.dtype != MEMBER_F32 or call[].dst.stride != call[].dst.cols or call[].dst.offset != 0):
            raise Error("TypeError: an ARIMA member writes the prediction buffer (series x width) as a dense host "
                + "float32 view")
        if call[].dst.rows != batch:
            raise Error("ValueError: the prediction buffer holds one row per fitted series")
        width = call[].dst.cols
    else:
        _dense(call[].dst, MEMBER_F32, "the forecast buffer (horizon x series)")
        if call[].dst.cols != batch:
            raise Error("ValueError: the forecast buffer holds one column per fitted series")
        width = call[].dst.rows
    if span and not major:
        raise Error("mojolearn: internal error (please report it): an ARIMA span predict writes series x width (MEMBER_SERIES_MAJOR)")
    var start = call[].classes if span else n_obs
    var end = start + width
    var future_rows = end - n_obs if end > n_obs else 0
    # An unread future pointer must still be a live address (the door's rule): the parameters, which are host words.
    var future = _params(slot)
    if n_exog > 0 and future_rows > 0:
        if call[].x.rows == 0:
            raise Error("ValueError: " + String(_A) + "the model was fit with a regression component, so future "
                + "values must be provided via `exog`")
        var rows = batch * future_rows
        call[].x = forecast_exog_rows(call[].x, rows, batch)  # lane runtime-decisions: any rank
        _dense(call[].x, MEMBER_F32, "the future regressors x ((series * horizon) x n_exog)")
        if call[].x.rows != rows or call[].x.cols != n_exog:
            raise Error("ValueError: " + String(_A) + "dimensions mismatch, `exog` has " + String(call[].x.cols)
                + " regressor column(s) and the model was fit with " + String(n_exog))
        future = call[].x.data
    elif call[].x.rows > 0:
        if n_exog > 0:
            raise Error("ValueError: " + String(_A) + "a value was given for `exog` but only in-sample predictions "
                + "were requested")
        raise Error("ValueError: " + String(_A) + "a value was given for `exog` but the model was fit without any "
            + "regression component")
    var exog = _exog(slot) if n_exog > 0 else _params(slot)
    # Series-major (batch x width); one series, or the public form, is the
    # caller's layout already.
    var staged = List[Float32]()
    var target = call[].dst.data
    if not major and batch > 1:
        staged = List[Float32](length=batch * width, fill=0.0)
        target = Int(staged.unsafe_ptr())
    var order = _order(slot)
    var k = Int(slot[].words[8])
    if arima_route_resident(call[].route) and slot[].frozen:
        # THE CLAIM (round 3 R3-NN, orchestrator decision): the slot's resident upload is built and queried by
        # ONE predict at a time. One try-claim (a compare-exchange, never a wait): the winner builds the upload
        # at the first predict and queries it; only a claim holder reads or writes `resident` / `resident_route`,
        # so no reader sees them half written. A predict that loses the claim (another thread is inside this
        # state's predict) builds a PRIVATE upload of the same state, queries it and releases it (the same
        # words; the old door's rule for a concurrent predict, whose resident record was taken by one call at a
        # time). Before, two first predicts both uploaded (one upload never released) and one could read the
        # route the other was writing. The claim is released on every exit.
        var claim = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].claim.unsafe_ptr())
        var owned = shared_slot_try_lock(claim)
        try:
            if owned:
                if slot[].resident == 0:
                    var words = arima_resident_words(batch, n_obs, order, k, n_exog)
                    var made = arima_resident_prepare_run(call[].route, _series(slot), exog, _params(slot), words)
                    slot[].resident_route = call[].route
                    slot[].resident = made
                # The public form passes the door's span words; the meta form its own.
                _ = arima_resident_query_run(slot[].resident_route, slot[].resident, future, target,
                    start if major else 0, end if major else 0, width, not span)
            else:
                var private_words = arima_resident_words(batch, n_obs, order, k, n_exog)
                var own_upload = arima_resident_prepare_run(call[].route, _series(slot), exog, _params(slot),
                                                         private_words)
                try:
                    _ = arima_resident_query_run(call[].route, own_upload, future, target,
                        start if major else 0, end if major else 0, width, not span)
                except error:
                    try:
                        arima_resident_release_run(call[].route, own_upload)
                    except:
                        pass  # the query's own error is the one raised
                    raise error^
                arima_resident_release_run(call[].route, own_upload)
        finally:
            if owned:
                shared_slot_unlock(claim)
    elif span:
        _ = arima_predict_run(call[].route, _series(slot), exog, future, _params(slot), target, batch, n_obs,
            start, end, order, k, n_exog)
    else:
        _ = arima_forecast_run(call[].route, _series(slot), exog, future, _params(slot), target, batch, n_obs,
            width, order, k, n_exog)
    if not major and batch > 1:
        _transpose(target, call[].dst.data, batch, width)
    _ = staged^

from core.member_call_words import member_option_count as _option_count


def _named_start(slot: _SlotP, call: _CallP, forecast: Bool, count: Int) -> Int:
    """THE C FORM's first time (`_predict_named`): forecast(steps) is predict(n_obs, n_obs + steps), as in the door;
    predict(start=0, end=None) reads word 0 start. Read by the call and by its sizing (`_outputs_named`)."""
    if forecast:
        return Int(slot[].scalars[2])
    return Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0]) if count >= 1 else 0


def _named_end(slot: _SlotP, call: _CallP, forecast: Bool, count: Int) -> Int:
    """THE C FORM's end, excluded: forecast n_obs + steps (word 0); predict word 1 when word 2 is 1 (end given),
    else n_obs (None)."""
    var n_obs = Int(slot[].scalars[2])
    if forecast:
        return n_obs + Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    if count >= 3:
        var w = _F64P(unsafe_from_address=call[].params)
        if w[unsafe_offset=2] != 0.0:
            return Int(w[unsafe_offset=1])
    return n_obs


def _outputs_named(slot: _SlotP, call: _CallP):
    """OUTPUTS of THE C FORM (lane GENFIX3, AUDIT-W2-CORE "MEMBERS": core/member_host_door.mojo
    `member_host_call_result` asks it with the call's option words, and the forecast query, to size an X-less output
    the keywords decide): `call.dst.rows` the fitted series and out_cols the width end - start, read as
    `_predict_named` reads them. A call `_predict_named` refuses (unfitted, steps missing, an empty span, another
    query, a state fitted observations x series) is answered 1 x 1: the call then refuses in its own words before it
    writes. A handful of word reads, once per sizing call."""
    var forecast = (call[].flags & MEMBER_FAMILY_QUERY) != 0
    var count = _option_count(call)
    call[].dst.rows = 1
    call[].out_cols = 1
    if (forecast and (call[].block != ARIMA_QUERY_FORECAST or count < 1)) or not slot[].fitted or not slot[].major:
        return
    var width = _named_end(slot, call, forecast, count) - _named_start(slot, call, forecast, count)
    if width > 0:
        call[].dst.rows = Int(slot[].scalars[1])
        call[].out_cols = width
        if forecast and member_handoff_route(call[].route):
            member_second_there(call)  # (lane w1132d: the query's one answer in a slot, as predict's)


def _predict_named(slot: _SlotP, call: _CallP) raises:
    """THE C FORM of ARIMA.predict(start, end) and ARIMA.forecast(steps) (module note; lane P3-M-FCST): the
    keywords read from the call's option words, refused in the Python door's words and order
    (bindings/tsa_arima_native_door.mojo `arima_predict` and `arima_predict_fields`: the missing argument, the fitted
    state, the width), the output checked as series x width, then the call translated into the door's own words
    (MEMBER_SERIES_MAJOR; predict: MEMBER_PREDICT_SPAN with start in `call.classes`) for the ONE predict body
    (`_predict`): the same kernels, the same bits. A handful of word reads per call; no loop."""
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    var forecast = query == ARIMA_QUERY_FORECAST or query == ARIMA_QUERY_FORECAST_INTERVAL
    var interval = query == ARIMA_QUERY_PREDICT_INTERVAL or query == ARIMA_QUERY_FORECAST_INTERVAL
    var method = String("forecast") if forecast else String("predict")
    if query >= 0 and not forecast and not interval:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ARIMA member answers query " + String(ARIMA_QUERY_FORECAST)
            + " (forecast), " + String(ARIMA_QUERY_PREDICT_INTERVAL) + " (predict_interval) and "
            + String(ARIMA_QUERY_FORECAST_INTERVAL) + " (forecast_interval), got " + String(query))
    var count = _option_count(call)
    if forecast and count < 1:
        # Python binds the arguments before the body runs (`ARIMA.forecast(self, steps, exog=None)`)
        raise Error("TypeError: ARIMA.forecast() missing 1 required positional argument: 'steps'")
    if not slot[].fitted:
        if forecast:
            # bindings/tsa_arima_native_door.mojo `arima_predict` (forecast has no fitted guard before it)
            raise Error("ValueError: " + String(_A_DOOR) + "call fit() before forecast")
        # predict: the public door's guard before the arguments are read (bindings/tsa_public_native_door.mojo
        # TSA_OPN_ARIMA_PREDICT `classical_require_fitted`, bindings/classical_exceptions_door.mojo:82; lane
        # AUDIT-P3-M-FCST: was the forecast's ValueError words)
        raise Error("NotFittedError: This ARIMA instance is not fitted yet. Call 'fit' with appropriate arguments "
            + "before using predict.")
    if not slot[].major:
        raise Error("mojolearn: this ARIMA was fitted inside another estimator, and its predict there takes no keywords; "
            + "call fit on an ARIMA of its own to choose the steps")
    var batch = Int(slot[].scalars[1])
    var n_obs = Int(slot[].scalars[2])
    var n_exog = Int(slot[].scalars[3])
    var start = _named_start(slot, call, forecast, count)
    var end = _named_end(slot, call, forecast, count)
    var width = end - start
    if width <= 0:
        if forecast:
            # the schema's words (core/schema/forecast.json ARIMA forecast steps "min")
            raise Error("ValueError: ARIMA.forecast: steps must be a whole number of at least 1, got " + String(width))
        raise Error("ValueError: " + String(_A_DOOR) + "need start < end; end is excluded")
    # the regressors' refusals in the door's words and order (`arima_predict_fields`; the member's own checks in
    # `_predict` say the same with its shorter prefix and are not reached from here)
    var exog = call[].x.rows > 0
    if n_exog > 0 and end > n_obs and not exog:
        raise Error("ValueError: " + String(_A_DOOR) + "the model was fit with a regression component, so future "
            + "values must be provided via `exog`")
    if n_exog == 0 and exog:
        raise Error("ValueError: " + String(_A_DOOR) + "a value was given for `exog` but the model was fit without "
            + "any regression component")
    if end <= n_obs and exog:
        raise Error("ValueError: " + String(_A_DOOR) + "a value was given for `exog` but only in-sample predictions "
            + "were requested")
    if exog:
        var future_rows = end - n_obs
        call[].x = forecast_exog_rows(call[].x, batch * future_rows, batch)  # lane runtime-decisions: any rank
        if call[].x.rows != batch * future_rows:
            # the C form of the door's leading-shape refusal (`_exog_array`): the future regressors are
            # (series * future rows) x n_exog, as the fit's regressors are (series * observations) x n_exog
            raise Error("ValueError: " + String(_A_DOOR) + "dimensions mismatch, exog has " + String(call[].x.rows)
                + " rows and must have batch_size * rows = " + String(batch * future_rows) + " (batch_size="
                + String(batch) + ", rows=" + String(future_rows) + "), one row per series and future step")
        if call[].x.cols != n_exog:
            raise Error("ValueError: " + String(_A_DOOR) + "dimensions mismatch, `exog` has " + String(call[].x.cols)
                + " regressor column(s) and the model was fit with " + String(n_exog))
    if interval:
        _interval(slot, call, start, width, forecast, count)
        return
    if (call[].dst.data == 0 or call[].dst.home != MEMBER_HOME_HOST or call[].dst.dtype != MEMBER_F32
            or call[].dst.stride != call[].dst.cols or call[].dst.offset != 0):
        raise Error("TypeError: an ARIMA member writes ARIMA." + method + " (series x width) into a dense host "
            + "float32 view")
    if call[].dst.rows != batch or call[].dst.cols != width:
        raise Error("ValueError: ARIMA." + method + " writes series x " + (String("steps") if forecast else String(
            "(end - start)")) + " = " + String(batch) + " x " + String(width) + " values; the output buffer is "
            + String(call[].dst.rows) + " x " + String(call[].dst.cols))
    call[].flags |= MEMBER_SERIES_MAJOR
    if not forecast:
        call[].flags |= MEMBER_PREDICT_SPAN
        call[].classes = start
    _predict(slot, call)


def _has_gaps(y: Int, count: Int) raises -> Bool:
    """Whether the fitted series hold a missing value: one read of them a call for intervals, split over the host's workers."""
    var src = _F32P(unsafe_from_address=y)
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var seen = List[Int](length=tasks, fill=0)
    var seen_at = seen.unsafe_ptr()

    def task(unit: Int) {imm src, imm chunk, imm count, imm seen_at}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one task's values)
            if isnan(src[unsafe_offset=i]):
                seen_at[unsafe_offset=unit] = 1
                break

    host_parallelize(task, tasks)
    var any = 0
    for t in range(len(seen)):  # small-loop(one word a task)
        any += seen[t]
    return any > 0


def _interval(slot: _SlotP, call: _CallP, start: Int, steps: Int, forecast: Bool, count: Int) raises:
    """ARIMA.predict_interval(start, end, exog, level) and forecast_interval(steps, exog, level), after `_predict_named`'s
    refusals: the point predictions of the ONE predict body, then one launch over the series for the bounds
    (XS_ARIMA_INTERVAL on the route's glue entry, the body AutoARIMA's intervals run: sequence/forecast_interval.mojo),
    whose variance is the ARIMA errors' alone, as statsmodels' (its coefficients count as known). The results stay in
    the state for the caller's RESULT until the next such call, fit or import. Option word `level`: 1 of forecast_interval,
    3 of predict_interval."""
    var at = 1 if forecast else 3
    var level = _F64P(unsafe_from_address=call[].params)[unsafe_offset=at] if count > at else 0.95
    if not (level > 0.0 and level < 1.0):
        raise Error("ValueError: ARIMA: level must be between 0 and 1, got " + String(level))
    var batch = Int(slot[].scalars[1])
    # (lane w1132d) the results of a state whose series lies in a slot are made in slots too
    var made = ForecastIntervals(call[].route, batch, steps, 0, 1, False) if slot[].series_at < 0 else ForecastIntervals(
        batch, steps, 0, 1, False)
    var inner = MemberCall(call[].route, call[].state)
    inner.flags = MEMBER_SERIES_MAJOR if forecast else MEMBER_SERIES_MAJOR | MEMBER_PREDICT_SPAN
    inner.classes = start
    inner.x = call[].x
    inner.dst = MemberMatrix(made.address(FL_MEAN), batch, steps)
    _predict(slot, _CallP(unsafe_from_address=Int(Pointer(to=inner))))
    _ = inner.flags  # read through its address by `_predict` (AGENTS.md part 6: named past that use)
    var order = _order(slot)
    var trend = Int(slot[].words[8])
    var before_ar = arima_trend_intercept(trend) + arima_trend_count(trend) + Int(slot[].scalars[3])
    var addresses: List[Int] = [made.address(FL_MEAN), _params(slot), made.address(FL_LO), made.address(FL_HI)]
    var n_obs = Int(slot[].scalars[2])
    var words: List[Int] = [batch, start, steps, n_obs, order[0], order[1], order[2], order[3], order[4], order[5], order[6],
                            before_ar]
    var z: List[Float64] = [normal_inv_cdf64(0.5 + 0.5 * level)]
    # a filter whose steps do not run at their steady state, over gaps or with the differences in its state, tells its own
    # variances: the predict of the same entry with one bit more in the trend's word, into a buffer the bounds are made from
    var kept = arima_keeps_differences(trend) and order[1] + order[4] > 0
    if arima_frees_ar(trend) and not kept:
        if order[1] + order[4] == 0:
            kept = True  # (no steady state to start in: its first predictions' errors are unbounded, which the filter says)
        else:
            var known = order[1] + order[6] * order[4] + max(order[0] + order[6] * order[3], order[2] + order[6] * order[5] + 1)
            if start < min(known, n_obs):
                raise Error("ValueError: ARIMA: with enforce_stationarity=False a series differenced before the fit has no "
                    + "interval at its first " + String(known) + " values, which find the model's state; start there or "
                    + "later, or use simple_differencing=False")
    # (an infinite value was refused at the fit, so a word of the slot that is not finite is a gap: one flag comes home)
    var gaps = not member_handoff_finite(call[].route, slot[].there[0][].slot.view()) if slot[].series_at < 0 else _has_gaps(
        _series(slot), batch * n_obs)
    var variances = List[Float32]()
    if gaps and order[1] + order[4] > 0 and not kept:
        raise Error("ValueError: ARIMA: a series with missing values that is differenced before the fit has no interval at "
            + "the values beside a gap; use simple_differencing=False, whose filter knows how far each prediction can be off")
    if gaps or kept:
        variances = List[Float32](length=batch * steps, fill=0.0)
        var n_exog = Int(slot[].scalars[3])
        var exog = _exog(slot) if n_exog > 0 else _params(slot)  # (unread, and still a live host address)
        var future = call[].x.data if n_exog > 0 and call[].x.rows > 0 else _params(slot)
        _ = arima_predict_run(call[].route, _series(slot), exog, future, _params(slot), Int(variances.unsafe_ptr()), batch,
            n_obs, start, start + steps, order, trend | ARIMA_ASKS_VARIANCE, n_exog)
        addresses.append(Int(variances.unsafe_ptr()))
    _ = entry_ref_call(call[].route.third, XS_ARIMA_INTERVAL, addresses, words, z)
    _ = len(variances)  # read through its address above
    slot[].intervals = made^


def _resid_block(slot: _SlotP, call: _CallP, which: Int) raises -> Int:
    """fittedvalues_ (which 0) or resid_ (which 1) of every fitted series, series x observations float32 (task T17:
    statsmodels' ARIMAResults.fittedvalues, the one-step in-sample predictions, and resid = y - fittedvalues), made at
    the first read of either after a fit or import and kept in `pair` until the next one. fittedvalues_ IS predict(0,
    n_obs): the ONE predict body (`_predict` with the public span form: the resident query of a GPU route, else the
    route's predict kernels, the Kalman filter over the series), so every column gives predict's bits. Returns the
    address of the asked one. Cost: nothing for a caller who never reads them; one in-sample predict and one pass over
    the series at the first read (its independent elements split across the host's workers)."""
    var batch = Int(slot[].scalars[1])
    var n_obs = Int(slot[].scalars[2])
    var count = batch * n_obs
    if len(slot[].pair) != 2 * count:
        var pair = List[Float32](length=2 * count, fill=0.0)
        if count > 0:
            # the public predict(0, n_obs) into the first half, series-major (MEMBER_SERIES_MAJOR | MEMBER_PREDICT_SPAN,
            # start 0 in `classes`: the form `_outputs_named` gives predict())
            var inner = MemberCall(call[].route, call[].state)
            inner.flags = MEMBER_SERIES_MAJOR | MEMBER_PREDICT_SPAN
            inner.classes = 0
            inner.dst = MemberMatrix(Int(pair.unsafe_ptr()), batch, n_obs)
            _predict(slot, _CallP(unsafe_from_address=Int(Pointer(to=inner))))
            _ = inner.flags  # read through its address by `_predict` (AGENTS.md part 6: named past that use)
            var dst = _F32P(unsafe_from_address=Int(pair.unsafe_ptr()))
            var y = _F32P(unsafe_from_address=_series_host(slot))
            var tasks = host_predict_task_count_work(count, count)
            var chunk = host_predict_chunk(count, tasks)

            def task(unit: Int) {imm dst, imm y, imm chunk, imm count}:
                for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one task's elements)
                    dst[unsafe_offset=count + i] = y[unsafe_offset=i] - dst[unsafe_offset=i]  # statsmodels' resid: endog - fittedvalues

            host_parallelize(task, tasks)
        slot[].pair = pair^
    return Int(slot[].pair.unsafe_ptr()) + 4 * which * count


def _export_named(slot: _SlotP, call: _CallP) raises:
    """A named view into params_ (module note "NAMED BLOCKS"; lane P3-M-FCST): the Python class's mu_, beta_, ar_,
    ma_, sar_, sma_, sigma2_ (bindings/arima_lifecycle_pyapi_door.mojo `arima_parameter`: its offsets, widths, words
    and order) as a series x width view of the params block with the row stride N, no copy; the reader copies it
    once per attribute read."""
    var block = call[].block
    var k = arima_trend_intercept(Int(slot[].words[8]))
    if block == _BLOCK_MU and k == 0:
        raise Error("AttributeError: mojolearn ARIMA: there is no mu_ because this model has no intercept; "
            + ("construct with trend='c'" if slot[].words[2] + slot[].words[5] == 0.0 else
               "a differenced model takes trend='t', a drift, whose coefficient is in beta_"))
    # the regressors of params_: the trend's powers of time, then the caller's
    var n_exog = arima_trend_count(Int(slot[].words[8])) + (Int(slot[].scalars[3]) if slot[].fitted else 0)
    if block == _BLOCK_BETA and n_exog == 0:
        raise Error("AttributeError: mojolearn ARIMA: there is no beta_ because this model was fit without exogenous "
            + "regressors; pass exog to fit")
    var names: List[String] = ["mu_", "beta_", "ar_", "ma_", "sar_", "sma_", "sigma2_"]
    if not slot[].fitted:
        raise Error("AttributeError: mojolearn ARIMA: call fit() before " + names[block - _BLOCK_MU])
    var order = _order(slot)
    var batch = Int(slot[].scalars[1])
    var big_n = Int(slot[].scalars[4])
    var offset = k + n_exog
    var width = 0
    if block == _BLOCK_MU:
        offset = 0
        width = 1
    elif block == _BLOCK_BETA:
        offset = k
        width = n_exog
    elif block == _BLOCK_AR:
        width = order[0]
    elif block == _BLOCK_MA:
        offset += order[0]
        width = order[2]
    elif block == _BLOCK_SAR:
        offset += order[0] + order[2]
        width = order[3]
    elif block == _BLOCK_SMA:
        offset += order[0] + order[2] + order[3]
        width = order[5]
    else:
        offset = big_n - 1
        width = 1
    if offset < 0 or width < 0 or offset + width > big_n:
        raise Error("ValueError: ARIMA parameter metadata exceeds fitted storage")
    var view = MemberMatrix(_params(slot) + offset * 4, batch, width)
    view.stride = big_n
    call[].dst = view
    call[].block = block
    call[].out_cols = 9


def _borrowed_copy(address: Int, count: Int) -> List[Float32]:
    var words = List[Float32](length=count, fill=0.0)
    if count:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=count)
    return words^


def _own_borrowed(slot: _SlotP):
    """THE LIFETIME RULE (MEMBER_EXPORT_OWN, module note): every block this state borrows (the series, the
    regressors, params_) copied into words it owns, once; then the state reads no caller buffer. Owned blocks are
    frozen (they cannot change under a resident copy); the resident copy, made from the same values, stays."""
    if slot[].series_at > 0:
        slot[].series = _borrowed_copy(slot[].series_at, slot[].series_count)
        slot[].series_at = 0
    if slot[].exog_at != 0:
        slot[].exog = _borrowed_copy(slot[].exog_at, slot[].exog_count)
        slot[].exog_at = 0
    if slot[].params_at != 0:
        slot[].params = _borrowed_copy(slot[].params_at, slot[].params_count)
        slot[].params_at = 0
    slot[].frozen = True


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, valid until this state's next fit,
    import or free. With MEMBER_EXPORT_OWN alone: THE LIFETIME RULE (`_own_borrowed`). The named blocks (module
    note, by name only): the NEW words at any time (k_ exists from construction, as in the Python class), the
    params_ views with the Python door's refusals before its fitted refusal (`_export_named`)."""
    if (call[].flags & (MEMBER_BLOCK_BY_INDEX | MEMBER_EXPORT_OWN)) == 0:
        if call[].block == _BLOCK_WORDS:
            call[].dst = MemberMatrix(Int(slot[].words.unsafe_ptr()), 1, len(slot[].words), MEMBER_F64)
            call[].out_cols = 9
            return
        if call[].block == _BLOCK_K:
            call[].dst = MemberMatrix(Int(slot[].intercept.unsafe_ptr()), 1, 1, MEMBER_F64)
            call[].out_cols = 9
            return
        if call[].block >= _BLOCK_MU and call[].block <= _BLOCK_SIGMA2:
            _export_named(slot, call)
            return
        if call[].block >= _BLOCK_INTERVAL and call[].block <= _BLOCK_INTERVAL + FL_HI:
            # the last interval call's results, series x steps (no view before one)
            slot[].intervals.settle(call[].dst.home == MEMBER_HOME_HANDOFF)
            call[].dst = slot[].intervals.shown(MemberMatrix(slot[].intervals.address(call[].block - _BLOCK_INTERVAL),
                                                             slot[].intervals.series, slot[].intervals.steps))
            call[].out_cols = 9
            return
        if call[].block == _BLOCK_FITTEDVALUES or call[].block == _BLOCK_RESID:
            # task T17: made at their first read (`_resid_block`); before a fit, the class's AttributeError
            if not slot[].fitted:
                raise Error("AttributeError: mojolearn ARIMA: call fit() before "
                    + ("fittedvalues_" if call[].block == _BLOCK_FITTEDVALUES else "resid_"))
            var which = call[].block - _BLOCK_FITTEDVALUES
            call[].dst = MemberMatrix(_resid_block(slot, call, which), Int(slot[].scalars[1]),
                                      Int(slot[].scalars[2]))
            call[].block = _BLOCK_FITTEDVALUES + which
            call[].out_cols = 9
            return
    if not slot[].fitted:
        member_not_fitted("ARIMA")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        _own_borrowed(slot)
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 8:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ARIMA member has nine fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    var batch = Int(slot[].scalars[1])
    var n_obs = Int(slot[].scalars[2])
    var n_exog = Int(slot[].scalars[3])
    var big_n = Int(slot[].scalars[4])
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_SERIES:
        call[].dst = MemberMatrix(_series_host(slot), batch, n_obs)
    elif block == _BLOCK_EXOG:
        if n_exog > 0:
            call[].dst = MemberMatrix(_exog(slot), batch * n_obs, n_exog)
        else:
            call[].dst = MemberMatrix()
    elif block == _BLOCK_PARAMS:
        call[].dst = MemberMatrix(_params(slot), batch, big_n)
    elif block == _BLOCK_X:
        call[].dst = MemberMatrix(Int(slot[].x.unsafe_ptr()), batch, len(slot[].x) // max(batch, 1))
    elif block == _BLOCK_X0:
        call[].dst = MemberMatrix(Int(slot[].x0.unsafe_ptr()), batch, len(slot[].x0) // max(batch, 1))
    elif block == _BLOCK_STATS:
        call[].dst = MemberMatrix(Int(slot[].stats.unsafe_ptr()), 1, len(slot[].stats))
    elif block == _BLOCK_FLAGS:
        call[].dst = MemberMatrix(Int(slot[].flags.unsafe_ptr()), 1, len(slot[].flags), MEMBER_I32)
    elif block == _BLOCK_ICS:
        call[].dst = MemberMatrix(Int(slot[].ics.unsafe_ptr()), 1, len(slot[].ics), MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ARIMA member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 9


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var block = call[].block
    slot[].intervals = ForecastIntervals()
    slot[].pair = List[Float32]()  # task T17: an imported block makes fittedvalues_ / resid_ again at their next read
    if block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "a fitted block")
        if call[].x.rows * call[].x.cols != _SCALAR_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the ARIMA scalars block is five host float64 words")
        var words = List[Float64](length=_SCALAR_WORDS, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=_SCALAR_WORDS)
        slot[].scalars = words^
    elif block == _BLOCK_FLAGS:
        _dense(call[].x, MEMBER_I32, "a fitted block")
        var count = call[].x.rows * call[].x.cols
        var words = List[Int32](length=count, fill=0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](
            unsafe_from_address=call[].x.data), count=count)
        slot[].flags = words^
    elif block == _BLOCK_ICS:
        _dense(call[].x, MEMBER_F64, "a fitted block")
        var count = call[].x.rows * call[].x.cols
        var words = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].ics = words^
    elif (call[].flags & MEMBER_SERIES_MAJOR) != 0 and (block == _BLOCK_SERIES or block == _BLOCK_EXOG
            or block == _BLOCK_PARAMS):
        # BORROWED (the public estimator's own fitted arrays, pinned by its
        # held owner): the address and the word count, no copy.
        _dense(call[].x, MEMBER_F32, "a fitted block")
        var count = call[].x.rows * call[].x.cols
        if block == _BLOCK_SERIES:
            slot[].series = List[Float32]()
            slot[].series_at = call[].x.data
            slot[].series_count = count
        elif block == _BLOCK_EXOG:
            slot[].exog = List[Float32]()
            slot[].exog_at = call[].x.data
            slot[].exog_count = count
        else:
            slot[].params = List[Float32]()
            slot[].params_at = call[].x.data
            slot[].params_count = count
    elif block >= _BLOCK_SERIES and block <= _BLOCK_STATS:
        # An empty block is what `_export` answers for one the state does not hold (the exogenous block of a fit
        # without exog: an unset view), so the SAVE walk carries it empty; before (lane SFIX-RESTORE) its restore
        # refused it as "not a dense host float32 view". The completion checks every size against the scalars.
        var words = List[Float32]()
        var there = block == _BLOCK_SERIES and call[].x.home == MEMBER_HOME_HANDOFF
        if call[].x.rows * call[].x.cols > 0 and not there:
            _dense(call[].x, MEMBER_F32, "a fitted block")
            words = _copy_f32(call[].x)
        if there:
            # (lane w1180c) an AutoARIMA model adopted from its search, whose series lies in a slot: a copy of the state's
            # own, as its fit makes one
            slot[].series = List[Float32]()
            slot[].there = List[ArcPointer[MemberLeft]]()
            slot[].there.append(ArcPointer(MemberLeft(member_handoff_copy(call[].route, call[].x))))
            slot[].series_at = member_x_word(slot[].there[0][].slot.view())
            slot[].series_count = call[].x.rows * call[].x.cols
        elif block == _BLOCK_SERIES:
            slot[].series = words^
            slot[].series_at = 0
        elif block == _BLOCK_EXOG:
            slot[].exog = words^
            slot[].exog_at = 0
        elif block == _BLOCK_PARAMS:
            slot[].params = words^
            slot[].params_at = 0
        elif block == _BLOCK_X:
            slot[].x = words^
        elif block == _BLOCK_X0:
            slot[].x0 = words^
        else:
            slot[].stats = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ARIMA member has no fitted block " + String(block))
    slot[].fitted = False
    if slot[].series_at >= 0:
        slot[].there = List[ArcPointer[MemberLeft]]()  # (an imported series took the place of a fit's own slot)
    _release_resident(slot)
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALAR_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted ARIMA state needs its scalars block")
    var batch = Int(slot[].scalars[1])
    var n_obs = Int(slot[].scalars[2])
    var n_exog = Int(slot[].scalars[3])
    var big_n = Int(slot[].scalars[4])
    var k = Int(slot[].words[8])
    if batch <= 0 or n_obs <= 0 or n_exog < 0 or big_n != _complexity(_order(slot), k, n_exog):
        raise Error("ValueError: ARIMA fitted dimension metadata is invalid")
    # The counts are pickled words (`batch_size_`, `n_obs_`, `n_exog_`, `complexity_`): each product is compared
    # by division (lane R3-SAVE: a wrapped product equal to a short buffer admitted it, and the forecast indexed
    # past it). batch, n_obs > 0 here.
    var series = _series_len(slot)
    var params = _params_len(slot)
    if (series % batch != 0 or series // batch != n_obs or big_n < 0 or params % batch != 0
            or params // batch != big_n):
        raise Error("ValueError: ARIMA fitted buffer dimensions disagree with model metadata")
    if n_exog > 0:
        var exog = _exog_len(slot)
        if exog % series != 0 or exog // series != n_exog:
            raise Error("ValueError: ARIMA fitted exog dimensions disagree")
    # Borrowed blocks: the caller says whether it froze them (`call.classes`);
    # owned copies cannot change under a resident copy.
    var borrowed = slot[].series_at > 0 or slot[].params_at != 0 or slot[].exog_at != 0
    slot[].frozen = not borrowed or call[].classes == 1
    # THE C FORM (module note; lane P3-M-FCST): an import completed with MEMBER_SERIES_MAJOR predicts in the public
    # form when a PREDICT comes without that flag (the Python door's hold passes it on every predict: unchanged)
    slot[].major = (call[].flags & MEMBER_SERIES_MAJOR) != 0
    slot[].fitted = True


def _capabilities() -> Int:
    # MEMBER_BORROWS_FIT is STATE-EXACT (lane PASS2-WIRE, afam2-g W5): answered only by a state that borrows a block
    # now (`_forecast_member`), so a meta path that never fits series-major holds no gathered block for it; the
    # C / Mojo door asks it AFTER the FIT (core/member_host_door.mojo `_fit_steps`).
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_MULTI_OUTPUT
        | MEMBER_CAN_FORECAST)


def _new(call: _CallP) raises:
    if call[].param_count != _WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ARIMA member takes eleven parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    if w[unsafe_offset=0] != Float64(_KIND_ARIMA):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown ARIMA member kind")
    for i in range(1, 8):  # driver-loop: over the seven order words
        if w[unsafe_offset=i] < 0.0:
            raise Error("mojolearn: the numbers of ARIMA's order and seasonal_order are non-negative")
    var words = List[Float64](length=_WORDS, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=_WORDS)
    if not (words[8] >= 0.0 and words[8] < Float64(ARIMA_WORD_END)) or words[9] < 0.0 or words[10] < 0.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ARIMA member's trend, method or maxiter word is out of range")
    arima_trend_check(Int(words[8]), Int(words[2]), Int(words[5]))
    call[].state = _mint(words^)


def _forecast_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_RESULT_THERE | MEMBER_READS_SERIES
        var mask = _capabilities()
        if call[].state != 0:
            var held = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            if held[].series_at > 0 or held[].exog_at != 0 or held[].params_at != 0:
                mask |= MEMBER_BORROWS_FIT  # this state reads a caller's block now (THE LIFETIME RULE)
        if member_handoff_route(call[].route):
            # (lane w1132d) a fit reads its series, and a predict and a forecast write their answer, in a slot
            mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_DST_PREDICT
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store has
        # its lock, the ARIMA resident registry (arima/resident_state.mojo) its lock word and views (round 4's
        # "resident table held by the door" is that registry: every step locked, a query works on a view), the tsa
        # store (tsa/tsa_store.mojo) is a core DeviceStore, the contexts are used under the device-work lock. So its
        # C calls take no process lock.
        return mask | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # No state: one float32 forecast column per series of the fit to come.
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported("ARIMA", call[].flags)
        call[].classes = 0
        call[].out_cols = max(1, call[].y.cols)
        call[].out_dtype = MEMBER_F32
        return 0
    if operation == MEMBER_OP_FREE:
        var dying = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        _release_resident(dying)
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        # THE C FORM (module note; lane P3-M-FCST): a PREDICT without MEMBER_SERIES_MAJOR of a series-major state or
        # of an unfitted one (lane AUDIT-P3-M-FCST: its refusal is Python's), or one carrying the method's keywords or
        # the forecast query; every other caller passes its flags as before (the Python door MEMBER_SERIES_MAJOR, the
        # meta forms none on a state fitted observations x series). One flag test and two Bool reads more per predict.
        if (call[].flags & MEMBER_SERIES_MAJOR) == 0 and (slot[].major or not slot[].fitted
                or (call[].flags & (MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY)) != 0):
            _predict_named(slot, call)
        else:
            _predict(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        # (lane GENFIX3: the C form's sizing carries its option words and the forecast query: `_outputs_named`;
        # every other sizing caller asks the plain PREDICT as before)
        if (call[].flags & ~(MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY)) != MEMBER_OP_PREDICT:
            member_unsupported("ARIMA", call[].flags)
        call[].classes = 0
        call[].out_dtype = MEMBER_F32
        if (call[].flags & (MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY)) != 0:
            _outputs_named(slot, call)
        else:
            call[].out_cols = Int(slot[].scalars[1]) if slot[].fitted else max(1, call[].y.cols)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported("ARIMA", operation)
    return 0


def forecast_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of ARIMA (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallP(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "ARIMA", fits=True)
        var left = MemberHandedDst(call, operation)  # (one compare each for host words)
        var word = 0
        try:
            if left.given and call[].dst.rows > 0:  # (not the mark of a caller that keeps an interval's results there)
                # series x steps is the predict body's own layout; steps x series, a composition's, is laid out on the host
                if (call[].flags & MEMBER_SERIES_MAJOR) != 0 or call[].dst.cols == 1 or _SlotP(
                        unsafe_from_address=_STORE.lookup(call[].state))[].major:
                    left.open_slot(call)
                else:
                    left.open_host(call)
            word = _forecast_member(operation, address)
            if call[].dst.rows > 0:
                left.keep(call)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
