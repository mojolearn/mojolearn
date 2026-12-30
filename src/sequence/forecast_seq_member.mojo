# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence-image forecasters (the theta models and ETS) as MEMBERS
(core/member_abi.mojo), family 43 `MEMBER_FAMILY_FORECAST_SEQ`.

One entry, `forecast_seq_member_v2`. It runs
the family's existing typed RUN (sequence/xseq_forecast_run.mojo: the theta
checks, `forecast_run_theta`, `forecast_run_theta_forecast`; the ETS
checks and `forecast_run_ets`) over the glue entry of the `DeviceRoute` it
is handed, the same entry the estimator's own door
(bindings/xseq_forecast_native_door.mojo `_theta_fit` / `_theta_predict`,
`_ets_fit` / `_ets_predict`) calls. No kernel is touched.

THE FORECAST FORM (MEMBER_CAN_FORECAST): FIT reads the series in `y`, host
float32, observations x series (one column per series); `x` must not be
given (the models have no exogenous part, as statsforecast's
`uses_exog = False` says). PREDICT with `x` not given writes `dst` = horizon x
series float32: `dst.rows` is the horizon h.

KINDS: 0 theta (AutoTheta and its four fixed-model classes); 1 ETS (ETS; DampedETS, ETS(A,Ad,N), is
ETS(model="AAN", damped=True) since lane w520-d1).

ROUTE SLOTS (filled by providers/python/member_forecast_seq_boundary_door.mojo):
  * `entry`: the glue entry of the route's sequence image (`xseq_route`'s
    `route.entry`, the door's `route.glue`).

MEMBER_OP_NEW parameters (Float64 words):
  ETS, 14 words: [0] kind 1; [1] season_length m; [2] error (0 A, 1 M,
  2 Z); [3] trend (0 N, 1 A, 2 M, 3 Z; 4 more: damped and undamped both tried);
  [4] season of the spec (0 N, 1 A, 2 M, 3 Z); with a Z, both or a trend M each
  series keeps a model of its own (sequence/ets_forms.mojo); [5] damped
  (0 / 1); [6] fixed-setting mask (1 alpha, 2 beta, 4 phi, 8 gamma); [7]
  alpha; [8] beta; [9] phi; [10] gamma (0 when free); [11] 1: the FAST
  stop is set (`_fast_stall`); [12] its iteration word; [13] its relative
  drop (appended to the glue's words and floats, as the door's predict
  does). A spec that needs positive data (error or season M) scans the
  stored host series on every route (`host_all_finite_f32`, then
  `family_min_f32` above zero: the door's host form; the answer is a truth
  value, the same on every route; lane mf-ens6).
  theta, 8 words: [0] kind 0; [1] season_length; [2] model code (-1 auto
  selection, 0 STM, 1 OTM, 2 DSTM, 3 DOTM: the estimator's `model` mapped by
  the connected code table); [3] decomposition (1 additive, 0
  multiplicative); [4] fixed-setting mask (1 initial level, 2 alpha, 4
  theta); [5] initial_smoothed; [6] alpha; [7] theta (0 when free).

FITTED-STATE BLOCKS, in index order:
  0 `MEMBER_BLOCK_SCALARS` float64 [kind, series, observations, season
    letter (ETS: the season the fit kept, 0 N, 1 A, 2 M, 3 each series' own; theta: 0)];
  1 `MEMBER_BLOCK_FAMILY` float32 series x observations: the series,
    series-major (the estimator's `_y`).
An import needs both. By name only (EXPORT, lane typed-core-L7 wave 4):
  `MEMBER_BLOCK_FAMILY + 1` float32 series x info words (theta 8, ETS 10):
    the info rows of the fit the last PREDICT ran (0 rows before one).
  `MEMBER_BLOCK_FAMILY + 2` float32 series x m (ETS only; m the season
    length, 1 for season N): the seasonal states of the fit the last
    PREDICT ran (0 rows before one), the estimator's `seasonal_states_`
    (lane typed-core-L7, wave 4b).

FIT WITH `MEMBER_FIT_CHECKED` (ETS, the public estimator's adapter): its own
fit ran the length, positivity, tiny-data and parameter-count checks once on
`_y` and kept the season letter; the member runs none of them again and
takes that letter from `call.classes` (0 N, 1 A, 2 M, 3 each series' own).

SERIES-MAJOR (`MEMBER_SERIES_MAJOR` in `call.flags`, the public estimator's
adapter, bindings/xseq_forecast_native_door.mojo `_theta_predict`): FIT
reads `y` as series x observations and BORROWS it (no copy: it is the
estimator's own private `_y`, pinned by its held owner for the state's
life); PREDICT writes `dst` as series x horizon (`dst.cols` is h). Without
the flag (the meta-estimators) the forms above are unchanged. THE LIFETIME
RULE (lane fam2-g; state-exact since lane PASS2-WIRE): a state answers MEMBER_BORROWS_FIT while it borrows; EXPORT with
MEMBER_EXPORT_OWN copies a borrowed series into the state's own words, once
(the C library and the Mojo API ask it right after FIT through
core/member_host_door.mojo; the Python door pins `_y` and never asks).

THE C FORM (lane P3-M-FCST, C_LIBRARY_PASS3_SPEC.md 2.2 / 2.6: predict(h) and
forecast(y, h) through the C library): a state whose FIT (or IMPORT_DONE)
was series-major (the C library's and the Mojo API's fit by name,
core/schema/forecast_seq.json "fit_flag") answers a PREDICT WITHOUT
MEMBER_SERIES_MAJOR as the estimator's public predict(h): `h` in option
word 0 (MEMBER_FIT_OPTIONS: the method's keyword packed by the schema;
none is Python's missing-argument TypeError), `dst` series x h, no X, y or
weights. A FIT with `fit_output` MEMBER_OP_PREDICT, series-major and the
same option word is forecast(y, h): the fit, then that predict into `dst`,
in one call. Both are translated into the door's own form
(MEMBER_SERIES_MAJOR) and run the ONE predict body (`_predict`): the same
kernels and bits as the Python door's `_theta_predict` / `_ets_predict`.
The Python door and the meta forms pass their flags as before and never
reach the C form.

NAMED BLOCK `MEMBER_BLOCK_FAMILY + 3` (theta only, by name only; lane
P3-M-FCST): int32 series x 1, the selected model code of each series
(column 4 of the info rows truncated toward zero,
sequence/xseq_forecast_run.mojo `forecast_run_theta_codes`, the reading the
Python door's `model_` makes), the C library's `model_` (printed as STM,
OTM, DSTM, DOTM by the schema). The info rows, the seasonal states and the
codes exist once a PREDICT ran (the Python class sets info_, model_ and
seasonal_states_ in predict): EXPORT refuses them before, in words, and
refuses the seasonal states of a fit that kept no season (the Python class
never sets them then). The words are Python's (lane AUDIT-P3-M-FCST):
"'<Class>' object has no attribute ...", and an unfitted predict's
NotFittedError, whose class (Theta, ETS ...) this member does not know:
it writes `{estimator}`, which the C library fills with the class the caller
made on the raise edge (core/member_host_door.mojo `_apply`,
core/member_schema_run.mojo `schema_attribute_read`). Python's predict
ignores X ("Unused"), and ETS.forecast fits without X: the C form ignores a
given X there, as Python does; theta's forecast forwards X to its fit, which
refuses it in the door's words.

WHEN THE MODEL IS ESTIMATED: as in the estimator, the fit stores the series
(one series-major copy: the estimator's own fit copies too) and checks its
length; the first PREDICT runs the whole theta fit and forecast at its
horizon and keeps the fit's info rows; a later PREDICT at another horizon
runs the fit's forecast-only tail from those rows (no Nelder-Mead; the fit
does not read h, so its words are the whole call's at that horizon), and a
PREDICT at the stored horizon publishes the stored forecast, as the
estimator's stored-forecast reuse does. ETS: the fit stores the series and
runs the estimator's fit checks (length, positivity, tiny data, parameter
count) and keeps the season letter; the first PREDICT (or the first read of
fittedvalues_ / resid_) runs the whole ETS estimation and forecast
(`forecast_run_ets`) once and keeps its parameters, final states and forecast; a
PREDICT at any horizon up to the stored one publishes the first steps of the
stored forecast (a step does not read the horizon, so its words are the whole
call's), and a longer one is one forecast launch from the kept final states
(`forecast_run_ets_forecast`): a fit is never estimated twice.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted; the store's lock covers only mint, free and
the handle lookup. The series copy and the forecast publication split their
series (or rows) across the host workers; the theta runs are the image's
own glue operations (one task per series inside the glue).
"""
from std.memory import ArcPointer, unsafe_memcpy
# lane w1132d: the series and the stored forecast in slots of the hand-off store
from core.device_route import DeviceRoute
from core.member_abi import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT, MEMBER_HOME_HANDOFF
from core.member_device_io import (
    MemberHanded, member_handoff_below, member_handoff_columns, member_handoff_copy, member_handoff_finite,
    member_handoff_home, member_handoff_new, member_handoff_read, member_handoff_route, member_handoff_write_list,
    member_identity_columns, member_word_view, member_x_word, member_y_home,
)
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_MULTI_OUTPUT,
    MEMBER_CAN_FORECAST, MEMBER_GIL_FREE, MEMBER_SERIES_MAJOR, MEMBER_FIT_CHECKED, MEMBER_HOME_HOST,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS, MEMBER_I32,
    member_call_from_spans, member_unsupported, MEMBER_FIT_OUTPUT_HELD,
)
from core.sparse_result import dense_f32_result  # fix-csmoke audit: forecast(y, h)'s held output (a leaf module)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_unlock, shared_slot_try_lock
from core.member_store import MemberStore
from core.member_walk import walk_take_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_task_count_work, host_predict_chunk
from core.host_column import host_transpose_f32 as _transpose  # lane dedup-core: the one body
from core.family_cast_impl import family_min_f32
from core.host_finite_scan import host_all_finite_f32
from sequence.xseq_forecast_run import (
    forecast_run_theta_check_n, forecast_run_theta, forecast_run_theta_forecast, forecast_run_ets_check_n,
    forecast_run_ets_season, forecast_run_ets_needs_positive, forecast_run_ets_check_positive,
    forecast_run_ets_check_tiny, forecast_run_ets_check_counts, forecast_run_ets, forecast_run_letter,
    forecast_run_theta_codes, forecast_run_ets_forecast, forecast_run_ets_forms, forecast_run_ets_check_short,
)
# task T17: the ETS Calc body's keep variant (the fitted values of the last predict's fit)
from sequence.ets import ets_final_width, ets_fitted
from sequence.ets_forms import (
    ETS_AUTO_DAMPED, ETS_INFO_FORM, ETS_TREND_M, ets_candidates, ets_form, ets_form_error, ets_form_season,
    ets_form_trend,
)
from sequence.ets_paths import ETS_PATHS_MAX
# prediction intervals and fitted values: the results' shapes, the level words, the two glue operations
from core.entry_table import entry_ref_call
from core.member_abi import MEMBER_FAMILY_QUERY, MEMBER_OP_PREDICT_STD
from core.xseq_entry_table import XS_THETA_INTERVAL, XS_ETS_INTERVAL
from sequence.forecast_levels import (
    FL_BLOCK_OFFSET, FL_COUNT, FL_FITTED, FL_FITTED_HI, FL_FITTED_LO, FL_HI, FL_LO, FL_MEAN, ForecastIntervals,
    forecast_level_quantiles, forecast_levels,
)

#: PREDICT query of predict_interval(h, level) (core/schema/forecast_seq.json)
comptime FS_QUERY_INTERVAL = 1
#: the interval results' blocks (`ForecastIntervals`), by name only
comptime _BLOCK_INTERVAL = MEMBER_BLOCK_FAMILY + FL_BLOCK_OFFSET

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _KIND_THETA = 0
comptime _KIND_ETS = 1
comptime _THETA_WORDS = 8
comptime _ETS_WORDS = 14
comptime _ETS_INFO = 10
# [kind, series, observations, season letter, 1 for a series-major fit (THE C FORM of its predict)]
comptime _SCALAR_WORDS = 5
comptime _THETA_INFO = 8
comptime _BLOCK_SERIES = MEMBER_BLOCK_FAMILY
# The info rows of the last predict's fit (batch x 8 theta, x 10 ETS): lane typed-core-L7, wave 4.
comptime _BLOCK_INFO = MEMBER_BLOCK_FAMILY + 1
# The seasonal states of the last predict's ETS fit (batch x m): lane typed-core-L7, wave 4b.
comptime _BLOCK_STATES = MEMBER_BLOCK_FAMILY + 2
# The stored forecast (batch x its horizon) and the ETS fit's final states, in the save walk and at IMPORT only (lane
# w723a). A state whose predict made the estimation saves it (info rows, forecast, then ETS's two states): a loaded
# model answers info_, model_ and seasonal_states_ and its next predict estimates nothing, as the saved one's
comptime _BLOCK_FORECAST = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_LAST = MEMBER_BLOCK_FAMILY + 5
# The selected model code of each series of the last predict's theta fit (series x 1 int32), by name only (EXPORT):
# the C library's model_ (lane P3-M-FCST, module note).
comptime _BLOCK_CODES = MEMBER_BLOCK_FAMILY + 3
# Task T17 (2026-12-22), ETS only, by name only: statsmodels' ETSResults.fittedvalues and resid of the last predict's
# fit (their own range, 30 .. 31), made at the first read of either after that predict (`_ets_pair_block`)
comptime _BLOCK_FITTEDVALUES = MEMBER_BLOCK_FAMILY + 30
comptime _BLOCK_RESID = MEMBER_BLOCK_FAMILY + 31
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct StoredForecast(Copyable, Movable):
    """A forecast, series x its horizon float32, where the state's series lies: host words, or a slot of the hand-off store
    the operations write in their place."""
    var words: List[Float32]
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.words = List[Float32]()
        self.there = List[ArcPointer[MemberLeft]]()

    def __init__(out self, route: DeviceRoute, there: Bool, batch: Int, h: Int) raises:
        self.words = List[Float32](length=0 if there else batch * h, fill=0.0)
        self.there = List[ArcPointer[MemberLeft]]()
        if there and batch * h > 0:
            self.there.append(ArcPointer(MemberLeft(member_handoff_new(route, batch, h))))

    def address(self) -> Int:
        """What an operation writes or reads the forecast by: a host address, or the slot's address word (below 0)."""
        return member_x_word(self.there[0][].slot.view()) if len(self.there) > 0 else Int(self.words.unsafe_ptr())

    def host(mut self) raises -> Int:
        """Its host words, those of a slot brought home once, counted, for the readers that are on the host (a saved model)."""
        if len(self.there) > 0:
            ref h = self.there[0][].slot
            var home = List[Float32](length=h.rows * h.cols, fill=0.0)
            member_handoff_read(h, Int(home.unsafe_ptr()))
            self.words = home^
            self.there = List[ArcPointer[MemberLeft]]()
        return Int(self.words.unsafe_ptr())


struct ForecastSeqMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var fitted: Bool
    var words: List[Float64]
    # The series, series-major (batch x n), and its two counts.
    var series: List[Float32]
    var batch: Int
    var n: Int
    # The season letter a fit keeps (ETS; theta 0).
    var letter: Int
    # A BORROWED series-major series (FIT with MEMBER_SERIES_MAJOR: the
    # public estimator's own `_y`, pinned by its held owner), 0: `series`.
    var borrowed: Int
    # The fit's info rows (batch x info words), once a predict ran the fit.
    var info: List[Float32]
    var info_ready: Bool
    # The ETS fit's seasonal states (batch x m), with the info rows.
    var states: List[Float32]
    # The stored forecast (batch x forecast_h), -1: none.
    var forecast: StoredForecast
    var forecast_h: Int
    # The scalars block: kind, batch, n, letter.
    var scalars: List[Float64]
    # The predict claim (round 3 R3-NN; V4): one word, 0 free, 1 while a predict reads or rewrites the stored
    # forecast / info / states above (`_predict`). A heap word so its address stays put when the slot is copied
    # into its chunk.
    var claim: List[Int64]
    # THE C FORM (module note; lane P3-M-FCST): the FIT (or IMPORT_DONE) was series-major, so a PREDICT without
    # MEMBER_SERIES_MAJOR is the estimator's public predict(h) with h in an option word.
    var major: Bool
    # The model codes `_BLOCK_CODES` exports (theta), made from the info rows at that EXPORT.
    var codes: List[Int32]
    # Task T17 (V7): ETS's fittedvalues_ then resid_ (batch x n each), made at the first read of either after a fit
    # (`_ets_pair_block`); empty until then, dropped by the next fit or import (a longer predict keeps the estimation:
    # they stay).
    var pair: List[Float32]
    # The ETS fit's final states (batch x `ets_final_width`), with the info rows (V8): what a longer horizon's
    # forecast starts from.
    var last_states: List[Float32]
    # The last interval call's results (V9; `_interval`): none until one runs, dropped by the next fit or import.
    var intervals: ForecastIntervals
    # V10: the series of a fit given it in a hand-off slot, in a slot of the state's own (one or none): `borrowed` is then
    # its address word (below 0), and `series` stays empty until a host reader asks (`_series_host`).
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.intervals = ForecastIntervals()
        self.kind = 0
        self.fitted = False
        self.major = False
        self.codes = List[Int32]()
        self.pair = List[Float32]()
        self.last_states = List[Float32]()
        self.words = List[Float64]()
        self.series = List[Float32]()
        self.batch = 0
        self.n = 0
        self.letter = 0
        self.borrowed = 0
        self.info = List[Float32]()
        self.info_ready = False
        self.states = List[Float32]()
        self.forecast = StoredForecast()
        self.forecast_h = -1
        self.scalars = List[Float64]()
        self.claim = List[Int64](length=1, fill=Int64(0))


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# ForecastSeqMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock). V6: the store became MemberStoreTable[ForecastSeqMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 (audit XC, wave 6): ForecastSeqMemberSlot gained `borrowed`, `states` this wave (THE RULE,
# core/shared_slot.mojo).
# V4 (round 3 R3-NN): ForecastSeqMemberSlot gained `claim` (the predict claim word).
# V5 (lane P3-M-FCST): ForecastSeqMemberSlot gained `major` (the C form) and `codes` (the model_ block).
# V7 (task T17, 2026-12-22): ForecastSeqMemberSlot gained `pair` (ETS's fittedvalues and resid).
# V8 (lane w705b, 2026-12-22): ForecastSeqMemberSlot gained `last_states` (ETS's final states).
# V9: ForecastSeqMemberSlot gained `intervals`.
# V10: ForecastSeqMemberSlot gained `there`, and `forecast` became a StoredForecast.
comptime _STORE = MemberStore[ForecastSeqMemberSlot, "MojolearnForecastSeqMemberStoreV10", 10, "forecaster", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[ForecastSeqMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _clear(slot: _SlotP):
    slot[].fitted = False
    slot[].major = False
    slot[].there = List[ArcPointer[MemberLeft]]()
    slot[].intervals = ForecastIntervals()
    slot[].codes = List[Int32]()
    slot[].pair = List[Float32]()
    slot[].last_states = List[Float32]()
    slot[].series = List[Float32]()
    slot[].batch = 0
    slot[].n = 0
    slot[].letter = 0
    slot[].borrowed = 0
    slot[].info = List[Float32]()
    slot[].info_ready = False
    slot[].states = List[Float32]()
    slot[].forecast = StoredForecast()
    slot[].forecast_h = -1
    slot[].scalars = List[Float64]()


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is what
    `_clear` leaves, with its own free claim word)."""
    var state = ForecastSeqMemberSlot()
    state.kind = Int(words[0])
    state.words = words^
    return _STORE.mint(state^)


def _series_addr(slot: _SlotP) -> Int:
    """The series-major series as the operations read it: the borrowed public `_y`
    (MEMBER_SERIES_MAJOR fit), the address word of the state's own slot (below 0), else its own copy."""
    if slot[].borrowed != 0:
        return slot[].borrowed
    return Int(slot[].series.unsafe_ptr())


def _series_host(slot: _SlotP) raises -> Int:
    """The series' host words, for a reader on the host (y_, fittedvalues_, a saved model): those of a slot brought home at
    the first such read, once a fit, counted."""
    if slot[].borrowed >= 0:
        return _series_addr(slot)
    if len(slot[].series) == 0:
        var home = List[Float32](length=slot[].batch * slot[].n, fill=0.0)
        member_handoff_read(slot[].there[0][].slot, Int(home.unsafe_ptr()))
        slot[].series = home^
    return Int(slot[].series.unsafe_ptr())


def _name(slot: _SlotP) -> String:
    """The class the caller made, which this member does not know (its kind is theta or ETS for seven classes):
    `{estimator}`, filled by the C library on the raise edge (core/member_host_door.mojo `_apply`). Every refusal of
    this member names it, never a shared or defining class ("Theta" for a fixed-model AutoTheta class)."""
    return String("{estimator}")


from core.member_call_words import member_option_count as _option_count


def _no_attribute(name: String) -> String:
    """Python's refusal of an attribute the class has not set (info_, model_, seasonal_states_ before a predict, or
    seasonal_states_ of a fit that kept no season): "'<Class>' object has no attribute '<name>'", with the class the
    caller made (Theta, ETS ...), which this member does not know: `{estimator}`, filled by the C library's
    reader on the raise edge (lane AUDIT-P3-M-FCST SHARED NEED A, core/member_schema_run.mojo
    `schema_attribute_read`). Only the C library reads these blocks by name (the Python door writes them through
    `call.y` / `call.weights`)."""
    return "AttributeError: '{estimator}' object has no attribute '" + name + "'"


def _ets_spec(w: _F64P) raises -> String:
    """The model spec letters of the NEW words ("AAN" ...)."""
    return (forecast_run_letter("AM", Int(w[unsafe_offset=2])) + forecast_run_letter("NA", Int(w[unsafe_offset=3]))
        + forecast_run_letter("NAM", Int(w[unsafe_offset=4])))


def _ets_asks(slot: _SlotP) -> Bool:
    """Whether this ETS's letters ask a model for each series (sequence/ets_forms.mojo): a letter is Z, damped is None,
    or the trend is multiplicative (one model, run by the same operations)."""
    return slot[].words[2] == 2.0 or slot[].words[3] >= 2.0 or slot[].words[4] == 3.0


def _ets_forms(slot: _SlotP) -> Bool:
    """Whether each series of this fit keeps a model of its own: the letters ask it, or the series are constant ones a
    stated model does not fit (`_ets_checks`: the season's letter kept is then 3)."""
    return _ets_asks(slot) or slot[].letter == 3


def _ets_constant(route: DeviceRoute, series: Int, n: Int, size: Int) raises -> Bool:
    """Whether every series is one repeated value. Read only where a check is about to refuse the fit; it ends at the
    first change. (lane w1132d: a series in a slot comes home for it, counted, on that path alone.)"""
    var home = List[Float32]()
    var at = series
    if series < 0:
        home = member_handoff_home(route, member_word_view(series, size, 1))
        at = Int(home.unsafe_ptr())
    var y = _F32P(unsafe_from_address=at)
    var constant = True
    for i in range(size):  # native data loop (up to the first change)
        if not (y[unsafe_offset=i] == y[unsafe_offset=i - i % n]):
            constant = False
            break
    _ = len(home)  # read through its address above
    return constant


def _ets_candidates(slot: _SlotP, n: Int, letter: Int) -> List[Int]:
    """The models the letters admit for series of n observations, the season's letter as the fit keeps it; none for a stated
    model (a constant series is fitted without one)."""
    if not _ets_asks(slot):
        return List[Int]()
    var trend = Int(slot[].words[3])
    var both = trend >= 4  # sequence/forecast_seq_admit.mojo: 4 more for damped None
    return ets_candidates(Int(slot[].words[2]), trend - 4 if both else trend, letter,
                          ETS_AUTO_DAMPED if both else Int(slot[].words[5]), n, Int(slot[].words[1]) if letter != 0 else 1)


def _ets_check_positive(route: DeviceRoute, series: Int, size: Int) raises:
    if series < 0:
        # (lane w1132d) the series in a slot, tested there: one flag, and one more of a finite series, come home
        var there = member_word_view(series, size, 1)
        forecast_run_ets_check_positive(member_handoff_finite(route, there)
                                        and not member_handoff_below(route, there, 0, False))
        return
    var words = _F32P(unsafe_from_address=series)
    var positive = host_all_finite_f32(words, size)
    if positive:
        positive = family_min_f32(words, size) > 0.0
    forecast_run_ets_check_positive(positive)


def _ets_forms_checks(slot: _SlotP, route: DeviceRoute, series: Int, n: Int, size: Int) raises -> Int:
    """The checks where the letters ask a model for each series, in the order of statsforecast's `ets_f`: the season's
    letter kept (0 N, 1 A, 2 M, 3 chosen for each series; N for a period of 1 or a series no longer than a period), a
    letter that needs positive data, the shortest series, and a model at least that the series can estimate."""
    forecast_run_ets_check_n(n)
    var m = Int(slot[].words[1])
    var letter = Int(slot[].words[4]) if m > 1 and n > m else 0
    var trend = Int(slot[].words[3]) % 4
    if slot[].words[2] == 1.0 or trend == ETS_TREND_M or letter == 2:
        _ets_check_positive(route, series, size)
    var known = 2 + (2 if trend == 1 or trend == ETS_TREND_M else 0) + (2 if letter == 1 or letter == 2 else 0)
    if slot[].words[3] < 4.0 and slot[].words[5] != 0.0:
        known += 1
    forecast_run_ets_check_short(n, known)
    if len(_ets_candidates(slot, n, letter)) == 0:
        raise Error("ValueError: ETS: no model able to be fitted (" + String(n) + " observations a series are too few for "
            + "every model the letters allow)")
    return letter


def _ets_checks(slot: _SlotP, route: DeviceRoute, series: Int, n: Int, size: Int) raises -> Int:
    """The estimator's ETS fit checks on the series given (series-major words at `series`); returns the season letter the
    fit keeps (0 N, 1 A, 2 M, 3 each series its own). A series of one repeated value is ETS(A,N,N) in statsforecast
    before its letters or its length are looked at (ets.py `ets_f`), so where a check refuses and every series is one, the
    fit is served by sequence/ets_forms.mojo's rule for them."""
    var asks = _ets_asks(slot)
    try:
        return _ets_forms_checks(slot, route, series, n, size) if asks else _ets_stated_checks(slot, route, series, n, size)
    except error:
        if n < 4 or not _ets_constant(route, series, n, size):
            raise error^
    if not asks:
        return 3
    return Int(slot[].words[4]) if slot[].words[1] > 1.0 and Float64(n) > slot[].words[1] else 0


def _ets_stated_checks(slot: _SlotP, route: DeviceRoute, series: Int, n: Int, size: Int) raises -> Int:
    """The checks of a fit of one stated model, in the estimator's order."""
    forecast_run_ets_check_n(n)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var spec = _ets_spec(w)
    var m = Int(w[unsafe_offset=1])
    var s = forecast_run_ets_season(spec, n, m)
    if forecast_run_ets_needs_positive(spec, s):
        _ets_check_positive(route, series, size)
    var damped = w[unsafe_offset=5] != 0.0
    forecast_run_ets_check_tiny(spec, s, n, damped)
    var mask = Int(w[unsafe_offset=6])
    var alpha_free = (mask & 1) == 0
    var beta_free = forecast_run_letter(spec, 1) != "N" and (mask & 2) == 0
    var gamma_free = s != "N" and (mask & 8) == 0
    var phi_free = damped and (mask & 4) == 0
    forecast_run_ets_check_counts(spec, s, n, m, damped, alpha_free, beta_free, gamma_free, phi_free)
    return String("NAM").find(s)


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        var kind = String("float32") if dtype == MEMBER_F32 else String("float64")
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host " + kind + " view")


from core.member_refusals import member_whole_views as _whole


def _no_exog(call: _CallP, estimator: String) raises:
    """These models have no exogenous part (statsforecast declares them `uses_exog = False` and never reads the X it is
    given): a given X is refused, never ignored."""
    if call[].x.rows > 0:
        raise Error("ValueError: " + estimator + ": the model has no exogenous part, so X would change nothing: give X=None"
            + " (ARIMA, VAR and GARCH take exogenous regressors)")


# _transpose: deleted by lane dedup-core (2026-12-10); the one body is core/host_column.mojo `host_transpose_f32`,
# imported as `_transpose`.


def _copy_rows(src: Int, dst: Int, rows: Int, cols: Int, src_cols: Int):
    """`dst` (rows x cols float32, dense) = the first `cols` words of each `src` row (rows x src_cols, dense), split
    over the rows across the host workers (as `_transpose`): one copy per task where the two widths are equal, else
    one per row."""
    if rows <= 1 or cols == 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src), count=rows * cols)
        return
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm rows, imm cols, imm src_cols}:
        var first = unit * chunk
        var last = min((unit + 1) * chunk, rows)
        if last <= first:
            return
        if src_cols == cols:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=dst + first * cols * 4),
                src=_F32P(unsafe_from_address=src + first * cols * 4), count=(last - first) * cols)
            return
        for r in range(first, last):  # one task's rows
            unsafe_memcpy(dest=_F32P(unsafe_from_address=dst + r * cols * 4),
                src=_F32P(unsafe_from_address=src + r * src_cols * 4), count=cols)

    host_parallelize(task, tasks)


def _fit(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    _whole(call, estimator)
    var major = (call[].flags & MEMBER_SERIES_MAJOR) != 0
    # forecast(y, h) (THE C FORM, module note; lane P3-M-FCST): a series-major FIT whose output is the PREDICT at the
    # horizon in its option word; every other fit output is refused, as before
    var forecast = call[].fit_output == MEMBER_OP_PREDICT and major
    # forecast_interval(y, h, level, fitted): the same fit, whose results are the interval blocks (`_interval`)
    var interval = call[].fit_output == MEMBER_OP_PREDICT_STD and major
    if call[].fit_output != 0 and not forecast and not interval:
        member_unsupported(estimator, call[].fit_output)
    if (forecast or interval) and _option_count(call) < 1:
        # Python binds the arguments before the body runs: no fit without h
        raise Error("TypeError: " + _name(slot) + (String(".forecast()") if forecast else String(".forecast_interval()"))
            + " missing 1 required positional argument: 'h'")
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits without sample weights")
    if (forecast or interval) and slot[].kind == _KIND_ETS:
        # ETS.forecast(y, h, X=None, ...) fits with no X (bindings/xseq_forecast_native_door.mojo
        # `_forecast_operation`: `args[2] if kind == _KIND_THETA else None`): a C caller's X is ignored, as Python's;
        # theta's forecast forwards X to its fit, which refuses it below (lane AUDIT-P3-M-FCST)
        call[].x = MemberMatrix()
    _no_exog(call, estimator)
    if major:
        _dense(call[].y, MEMBER_F32, "the series y (series x observations)", estimator)
    else:
        _dense(call[].y, MEMBER_F32, "the series y (observations x series)", estimator)
    var n = call[].y.cols if major else call[].y.rows
    var batch = call[].y.rows if major else call[].y.cols
    if slot[].kind == _KIND_THETA:
        forecast_run_theta_check_n(n)
    # the series the state will read, series-major: the public estimator's own fit made its private copy (`_y`, the
    # door's one cast copy), read in place, the caller's held owner pinning it (no second copy); a fit given
    # observations x series keeps a copy of its own
    var at = call[].y.data
    var series = List[Float32]()
    if not major:
        var y_home = List[Float32]()
        member_y_home(call, y_home)  # (observations x series is laid out series by series on the host: one compare)
        series = List[Float32](length=batch * n, fill=0.0)
        at = Int(series.unsafe_ptr())
        _transpose(call[].y.data, at, n, batch)
        _ = len(y_home)  # read through call.y above
    var letter = 0
    if slot[].kind == _KIND_ETS:
        if (call[].flags & MEMBER_FIT_CHECKED) != 0:
            # The public fit ran these checks once and kept the letter.
            if call[].classes < 0 or call[].classes > 3:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ETS fit's kept season letter is 0 N, 1 A, 2 M or 3 each series' own")
            letter = call[].classes
        else:
            letter = _ets_checks(slot, call[].route, at, n, batch * n)
    if interval:
        _ = _interval_levels(slot, call, String("forecast_interval"), _levels_at(slot, 3), letter)
    # every refusal of the data and of the interval's words is above: a refused fit keeps the previous one
    var own = List[ArcPointer[MemberLeft]]()
    if major and at < 0:
        # (lane w1132d) the series lies in the caller's slot, which goes when the fit returns: a copy of the state's own,
        # made on the device
        own.append(ArcPointer(MemberLeft(member_handoff_copy(call[].route, call[].y))))
        at = member_x_word(own[0][].slot.view())
    _clear(slot)
    slot[].there = own^
    if major:
        slot[].borrowed = at
    slot[].series = series^
    slot[].batch = batch
    slot[].n = n
    slot[].letter = letter
    slot[].scalars = [Float64(slot[].kind), Float64(batch), Float64(n), Float64(slot[].letter), 1.0 if major else 0.0]
    slot[].major = major  # THE C FORM of its predict (module note; lane P3-M-FCST)
    slot[].fitted = True
    # (at most one of the two holds: `fit_output` is one word)
    if interval:
        _interval(slot, call, String("forecast_interval"), _levels_at(slot, 3), _option_word(call, 2) != 0.0)
    elif forecast:
        # the predict of forecast(y, h) on the state just fitted: `y` was the series (read in place by the state, the
        # caller's views stay alive through this call), not an info rows buffer for the predict
        call[].y = MemberMatrix()
        # fix-csmoke audit (MEMBER_FIT_OUTPUT_HELD; was refused in every adapter: "the output of <forecaster>.predict is
        # not sized before the call"): forecast(y, h) asked with NO dst writes its series x h forecast into words held
        # here (the size `_predict_named` checks: the fitted series, h) and appends them to the caller's result list.
        # One allocation and one copy, once per such call; a call given a dst pays one Bool
        var held = List[Float32]()
        var sink = 0
        if not call[].dst.given() and call[].result_sink != 0:
            var h_held = max(Int(_option_word(call, 0)), 0)
            held = List[Float32](length=max(slot[].batch * h_held, 1), fill=0.0)
            call[].dst = MemberMatrix(Int(held.unsafe_ptr()), slot[].batch, h_held, MEMBER_F32)
            sink = call[].result_sink
        _predict_named(slot, call, String("forecast"))
        if sink != 0:
            dense_f32_result(sink, call[].dst.rows, call[].dst.cols, Int(held.unsafe_ptr()))
            call[].dst = MemberMatrix()  # the held words are this frame's: never left named past the call
        _ = len(held)  # written through call.dst above


def _option_word(call: _CallP, at: Int) -> Float64:
    """Option word `at`, 0 when the call carries none there."""
    if _option_count(call) <= at:
        return 0.0
    return _F64P(unsafe_from_address=call[].params)[unsafe_offset=at]


def _levels_at(slot: _SlotP, words: Int) -> Int:
    """Where an interval call's levels are packed: after its `words` option words, and for ETS after n_paths too."""
    return words + 1 if slot[].kind == _KIND_ETS else words


def _interval_levels(slot: _SlotP, call: _CallP, method: String, at: Int, letter: Int) raises -> List[Float64]:
    """The levels of an interval call (option words from `at`), after the refusals of its words: h below 1, a level
    outside [0, 100), and a level of an ETS model whose forecast variance has no closed form (`letter` its season's).
    A few word reads, once per call (twice for forecast_interval: before its fit is made, and after)."""
    var who = _name(slot) + "." + method
    var h = Int(_option_word(call, 0))
    if h < 1:
        raise Error("ValueError: " + who + ": h must be a whole number of at least 1, got " + String(h))
    var levels = forecast_levels(call[].params, _option_count(call), at, who)
    if slot[].kind == _KIND_ETS:
        var paths = _option_word(call, at - 1)
        if not (paths >= 1.0 and paths <= Float64(ETS_PATHS_MAX)):
            raise Error("ValueError: " + who + ": n_paths must be a whole number of 1 to " + String(ETS_PATHS_MAX) + ", got "
                + String(paths))
    if slot[].kind == _KIND_ETS and len(levels) > 0 and letter == 2 and slot[].words[2] == 0.0:
        raise Error("ValueError: " + who + ": Forbidden model combination: additive errors with a multiplicative "
            + "season have no forecast variance in closed form; fit the model with multiplicative errors ('M' first) "
            + "to ask its intervals")
    return levels^


def _interval(slot: _SlotP, call: _CallP, method: String, at: Int, fitted: Bool) raises:
    """predict_interval(h, level) and forecast_interval(y, h, level, fitted): the point forecasts predict(h) answers,
    each level's bounds about them and, when asked, the in-sample fitted values with theirs, in the state's
    `intervals` for the caller's RESULT. Option words: [0] h, the levels' count and values from `at`, before them
    ETS's n_paths. The estimation
    is the stored one, made here when no predict has (or, when another thread's predict holds the claim, a private
    one, as `_predict` runs it); one launch more on the state's own route computes the rest
    (sequence/forecast_interval.mojo)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This {estimator} instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using " + method + ".")
    var levels = _interval_levels(slot, call, method, at, slot[].letter)
    var h = Int(_option_word(call, 0))
    var ets = slot[].kind == _KIND_ETS
    var z = forecast_level_quantiles(levels)
    var batch = slot[].batch
    var n = slot[].n
    # (lane w1132d) the results of a state whose series lies in a slot are made in slots too
    var there = slot[].borrowed < 0
    var made = ForecastIntervals(call[].route, batch, h, n, len(levels), fitted) if there else ForecastIntervals(
        batch, h, n, len(levels), fitted)
    var info = List[Float32]()
    var states = List[Float32]()
    var last = List[Float32]()
    var claim = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].claim.unsafe_ptr())
    if shared_slot_try_lock(claim):
        try:
            if ets:
                if slot[].forecast_h < h:
                    _ets_run(slot, call, h)
                slot[].info_ready = True
                states = slot[].states.copy()
                last = slot[].last_states.copy()
            elif slot[].forecast_h != h:
                _theta_run(slot, call, h)
            _first_steps(call[].route, slot[].forecast.address(), made.address(FL_MEAN), batch, h, slot[].forecast_h)
            info = slot[].info.copy()
        finally:
            shared_slot_unlock(claim)
    else:
        if ets:
            _ets_full(slot, call, h, made.address(FL_MEAN), info, states, last)
        else:
            _theta_full(slot, call, h, made.address(FL_MEAN), info)
    if len(levels) > 0 or fitted:
        var addresses: List[Int] = [_series_addr(slot), Int(info.unsafe_ptr()), made.address(FL_MEAN),
                                    Int(z.unsafe_ptr()), made.address(FL_LO), made.address(FL_HI),
                                    made.address(FL_FITTED), made.address(FL_FITTED_LO), made.address(FL_FITTED_HI)]
        var words: List[Int] = [batch, n, h, _ets_states_m(slot) if ets else Int(slot[].words[1]), len(levels)]
        if ets:
            addresses.append(Int(states.unsafe_ptr()))
            addresses.append(Int(last.unsafe_ptr()))
            words.append(Int(slot[].words[2]))
            words.append(_ets_trend_word(slot))
            words.append(slot[].letter)
            words.append(Int(_option_word(call, at - 1)))  # n_paths
        _ = entry_ref_call(call[].route.entry, XS_ETS_INTERVAL if ets else XS_THETA_INTERVAL, addresses, words, levels)
    _ = len(z)  # each read through its address above
    _ = len(info)
    _ = len(states)
    _ = len(last)
    slot[].intervals = made^


def _made_there(slot: _SlotP, call: _CallP) -> Bool:
    """Whether a forecast is made in a slot: the state's series lies in one, or this call's answer does (a state fitted on
    host words, asked by a caller that keeps answers on the device). Two compares."""
    return slot[].borrowed < 0 or call[].dst.data < 0


def _theta_run(slot: _SlotP, call: _CallP, h: Int) raises:
    """The stored forecast at horizon h: the whole fit and forecast at the
    first predict, the forecast-only tail from the fit's info rows after."""
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var batch = slot[].batch
    var n = slot[].n
    var season = Int(w[unsafe_offset=1])
    var forecast = StoredForecast(call[].route, _made_there(slot, call), batch, h)
    if slot[].info_ready:
        forecast_run_theta_forecast(call[].route.entry, _series_addr(slot),
            Int(slot[].info.unsafe_ptr()), forecast.address(), batch, n, h, season)
    else:
        var info = List[Float32]()
        _theta_full(slot, call, h, forecast.address(), info)
        slot[].info = info^
        slot[].info_ready = True
    slot[].forecast = forecast^
    slot[].forecast_h = h


def _theta_full(slot: _SlotP, call: _CallP, h: Int, forecast: Int, mut info: List[Float32]) raises:
    """The whole theta fit and forecast at horizon h into the words at `forecast` (batch x h, the caller's: a host address, or
    a slot's address word) and
    `info` (batch x 8, allocated here). Reads only the fitted words and the series: never the stored cache."""
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var batch = slot[].batch
    info = List[Float32](length=batch * _THETA_INFO, fill=0.0)
    var settings: List[Float64] = [w[unsafe_offset=5], w[unsafe_offset=6], w[unsafe_offset=7]]
    forecast_run_theta(call[].route.entry, _series_addr(slot), forecast,
        Int(info.unsafe_ptr()), batch, slot[].n, h, Int(w[unsafe_offset=1]), Int(w[unsafe_offset=2]), w[unsafe_offset=3] != 0.0, Int(w[unsafe_offset=4]), settings)


def _ets_run(slot: _SlotP, call: _CallP, h: Int) raises:
    """The stored ETS forecast made at least h steps long; the caller holds the claim. The estimation runs once a fit
    (the first call: its info rows, seasonal states and final states kept); a longer horizon after that is one
    forecast launch from the kept final states (sequence/ets.mojo `ets_forecast`: no step reads the horizon, so each
    step's words are the whole call's)."""
    var steps = max(h, 1)  # the kernels take at least one step; h 0 publishes none of them
    var forecast = StoredForecast(call[].route, _made_there(slot, call), slot[].batch, steps)
    if slot[].forecast_h < 0:
        var info = List[Float32]()
        var states = List[Float32]()
        var last = List[Float32]()
        _ets_full(slot, call, steps, forecast.address(), info, states, last)
        slot[].info = info^
        slot[].states = states^
        slot[].last_states = last^
    else:
        var m = _ets_states_m(slot)
        forecast_run_ets_forecast(call[].route.entry, Int(slot[].last_states.unsafe_ptr()),
            Int(slot[].info.unsafe_ptr()), forecast.address(), slot[].batch, steps, _ets_trend_word(slot),
            slot[].letter if m > 1 else 0, m)
    slot[].forecast = forecast^
    slot[].forecast_h = steps


def _ets_trend_word(slot: _SlotP) -> Int:
    """The trend the forecast and the interval operations are told: 0 N, 1 A, 3 each series its own model."""
    return 3 if _ets_forms(slot) else Int(slot[].words[3])


def _ets_states_m(slot: _SlotP) -> Int:
    """The seasonal states' width m of the ETS fit (1 without a season; a season is kept by series longer than one alone)."""
    return Int(slot[].words[1]) if slot[].letter != 0 and Float64(slot[].n) > slot[].words[1] else 1


def _ets_full(slot: _SlotP, call: _CallP, h: Int, forecast: Int, mut info: List[Float32],
              mut states: List[Float32], mut last: List[Float32]) raises:
    """The whole ETS fit and forecast at horizon h into the words at `forecast` (batch x h, the caller's, as
    `_theta_full`'s) and fresh `info`, `states` (the initial seasonal states) and `last` (the final states) (allocated here). Reads only the fitted words and the series: never the
    stored cache."""
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var batch = slot[].batch
    var m = _ets_states_m(slot)
    info = List[Float32](length=batch * _ETS_INFO, fill=0.0)
    states = List[Float32](length=batch * m, fill=0.0)
    last = List[Float32](length=batch * ets_final_width(m), fill=0.0)
    if _ets_forms(slot):
        var settings: List[Float64] = [w[unsafe_offset=7], w[unsafe_offset=8], w[unsafe_offset=9], w[unsafe_offset=10]]
        var stop = -1
        if w[unsafe_offset=11] != 0.0:
            stop = Int(w[unsafe_offset=12])
            settings.append(w[unsafe_offset=13])
        var candidates = _ets_candidates(slot, slot[].n, slot[].letter)
        if len(candidates) == 0:
            candidates.append(ets_form(0, 0, 0, False))  # constant series (`_ets_checks`): no candidate is looked at
        forecast_run_ets_forms(call[].route.entry, _series_addr(slot), forecast, Int(info.unsafe_ptr()),
            Int(states.unsafe_ptr()), Int(last.unsafe_ptr()), batch, slot[].n, h, Int(w[unsafe_offset=6]), m, stop,
            candidates, settings)
        return
    var words: List[Int] = [batch, slot[].n, h, Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), Int(w[unsafe_offset=5]), Int(w[unsafe_offset=6]), slot[].letter, m]
    var floats: List[Float64] = [w[unsafe_offset=7], w[unsafe_offset=8], w[unsafe_offset=9], w[unsafe_offset=10]]
    if w[unsafe_offset=11] != 0.0:
        # The FAST stop's quality sweep, as the door's `_ets_predict` appends it.
        words.append(Int(w[unsafe_offset=12]))
        floats.append(w[unsafe_offset=13])
    forecast_run_ets(call[].route.entry, _series_addr(slot), forecast,
        Int(info.unsafe_ptr()), Int(states.unsafe_ptr()), Int(last.unsafe_ptr()), words, floats)


def _predict(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _whole(call, estimator)
    _no_exog(call, estimator)
    var major = (call[].flags & MEMBER_SERIES_MAJOR) != 0
    if major:
        # series x horizon (the public estimator's own forecast layout); a
        # horizon of 0 is a series x 0 buffer, as the estimator's.
        if (call[].dst.data == 0 or call[].dst.rows <= 0 or call[].dst.home != MEMBER_HOME_HOST
                or call[].dst.dtype != MEMBER_F32 or call[].dst.stride != call[].dst.cols or call[].dst.offset != 0):
            raise Error("TypeError: a " + estimator + " member writes the forecast buffer (series x horizon) "
                + "as a dense host float32 view")
        if call[].dst.rows != slot[].batch:
            raise Error("ValueError: the forecast buffer holds one row per fitted series")
    else:
        _dense(call[].dst, MEMBER_F32, "the forecast buffer (horizon x series)", estimator)
        if call[].dst.cols != slot[].batch:
            raise Error("ValueError: the forecast buffer holds one column per fitted series")
    var h = call[].dst.cols if major else call[].dst.rows
    # The fit's info rows (`call.y`, batch x info words) and, for ETS, its seasonal states (`call.weights`,
    # batch x m), when the caller asks for them with this predict (round 3 R3-NN: the public door's PACK read
    # them by EXPORT after the run, unclaimed, while another thread's predict could be rewriting them).
    var info_words = _ETS_INFO if slot[].kind == _KIND_ETS else _THETA_INFO
    if call[].y.rows > 0:
        _dense(call[].y, MEMBER_F32, "the info rows buffer", estimator)
        if call[].y.rows != slot[].batch or call[].y.cols != info_words:
            raise Error("ValueError: the info rows buffer holds one row of fit info per fitted series")
    if call[].weights.rows > 0:
        _dense(call[].weights, MEMBER_F32, "the seasonal states buffer", estimator)
        if slot[].kind != _KIND_ETS or call[].weights.rows != slot[].batch or call[].weights.cols != _ets_states_m(slot):
            raise Error("ValueError: the seasonal states buffer holds one row of states per fitted series")
    # THE CLAIM (round 3 R3-NN, orchestrator decision): the stored forecast, info rows and states are read and
    # rewritten by ONE predict at a time. One try-claim (a compare-exchange, never a wait): the winner refreshes
    # the stored forecast at a new horizon and publishes from it; a predict that loses the claim (another thread
    # is inside this state's predict) runs the whole fit and forecast into its own buffers and never touches the
    # stored ones: the old door's rule (f2ed0dbf1e bindings/xseq_forecast_native_door.mojo `_theta_predict`:
    # the kernels ran into fresh arrays, the caches were written with the GIL held). Before, two predicts at two
    # horizons both reassigned the stored Lists (a double free) or copied out of one being replaced. The claim is
    # released on every exit.
    var claim = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].claim.unsafe_ptr())
    var owned = shared_slot_try_lock(claim)
    try:
        if owned:
            if slot[].kind == _KIND_ETS:
                if slot[].forecast_h < h:
                    _ets_run(slot, call, h)
                slot[].info_ready = True  # info_ and seasonal_states_ are a predict's attributes
            elif slot[].forecast_h != h:
                _theta_run(slot, call, h)
            _publish(slot, call, major, h, slot[].forecast_h, slot[].forecast.address(),
                     Int(slot[].info.unsafe_ptr()), Int(slot[].states.unsafe_ptr()), info_words)
        else:
            var steps = max(h, 1) if slot[].kind == _KIND_ETS else h
            var forecast = StoredForecast(call[].route, _made_there(slot, call), slot[].batch, steps)
            var info = List[Float32]()
            var states = List[Float32]()
            var last = List[Float32]()
            if slot[].kind == _KIND_ETS:
                _ets_full(slot, call, steps, forecast.address(), info, states, last)
            else:
                _theta_full(slot, call, h, forecast.address(), info)
            _publish(slot, call, major, h, steps, forecast.address(), Int(info.unsafe_ptr()),
                     Int(states.unsafe_ptr()), info_words)
            _ = forecast^  # the private buffers live past the copies above
            _ = info^
            _ = states^
    finally:
        if owned:
            shared_slot_unlock(claim)


def _predict_named(slot: _SlotP, call: _CallP, method: String) raises:
    """THE C FORM of predict(h) (`method` "predict") and of forecast(y, h)'s predict (`method` "forecast", from
    `_fit`) (module note; lane P3-M-FCST): h read from option word 0, refused in the Python door's words (the missing
    argument, a negative horizon in the schema's words), the output checked as series x h, then the call put in
    the door's own form (MEMBER_SERIES_MAJOR) for the ONE predict body (`_predict`): the same kernels and bits. A
    handful of word reads per call; no loop."""
    var count = _option_count(call)
    if count < 1:
        raise Error("TypeError: " + _name(slot) + "." + method + "() missing 1 required positional argument: 'h'")
    if not slot[].fitted:
        # Python's guard before the arguments are read (bindings/xseq_forecast_native_door.mojo `xseq_forecast`
        # step 3: `classical_require_fitted`, bindings/classical_exceptions_door.mojo:82, which names
        # type(model).__name__): `{estimator}`, the class the caller made, filled by the C library on the raise edge
        # (lane AUDIT-P3-M-FCST SHARED NEED A, core/member_host_door.mojo `_apply`; was the member's own words)
        raise Error("NotFittedError: This {estimator} instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using predict.")
    if not slot[].major:
        raise Error("mojolearn: this forecaster was fitted inside another estimator, and its predict there takes no "
            + "keywords; call fit on a forecaster of its own to choose h")
    if method == "predict":
        # Python's predict(h, X=None, level=None) documents X "Unused" and never reads it (the door's
        # `_theta_predict` / `_ets_predict` take args[0] and args[2] only): a C caller's X is ignored, as Python's,
        # never refused (lane AUDIT-P3-M-FCST: `_predict` refused it as exogenous regressors)
        call[].x = MemberMatrix()
    if call[].y.rows > 0 or call[].weights.rows > 0:
        # the door's form reads `y` / `weights` as the info rows and seasonal states the predict writes: a C caller's
        # y or weights are never written
        raise Error("TypeError: " + _name(slot) + "." + method + "() takes no y or sample weights in the C library")
    var h = Int(_option_word(call, 0))
    if h < 0:
        # the schema's words (core/schema/forecast_seq.json h "min"), which refuse it first on the C path
        raise Error("ValueError: " + _name(slot) + "." + method + ": h must be a whole number of at least 0, got "
            + String(h))
    if call[].dst.rows != slot[].batch or call[].dst.cols != h:
        raise Error("ValueError: " + _name(slot) + "." + method + " writes series x h = " + String(slot[].batch)
            + " x " + String(h) + " values; the output buffer is " + String(call[].dst.rows) + " x "
            + String(call[].dst.cols))
    call[].flags |= MEMBER_SERIES_MAJOR
    _predict(slot, call)


def _first_steps(route: DeviceRoute, src: Int, dst: Int, batch: Int, h: Int, stored_h: Int) raises:
    """The first h of each series' `stored_h` steps at `src` into `dst` (batch x h), each a host address or a slot's address
    word: host to host as `_copy_rows`; slot to slot on the device; a slot read into host words is brought home once, counted;
    host words into a slot (a state fitted on them, asked by a caller that keeps answers on the device) go up once."""
    if batch * h < 1:
        return
    if src >= 0 and dst >= 0:
        _copy_rows(src, dst, batch, h, stored_h)
        return
    if src < 0 and dst < 0:
        member_handoff_columns(route, member_word_view(src, batch, stored_h), member_identity_columns(h),
                               member_word_view(dst, batch, h), 0, 1.0)
        return
    if src < 0:
        var home = member_handoff_home(route, member_word_view(src, batch, stored_h))
        _copy_rows(Int(home.unsafe_ptr()), dst, batch, h, stored_h)
        _ = len(home)  # read through its address above
        return
    var rows = List[Float32](length=batch * h, fill=0.0)
    _copy_rows(src, Int(rows.unsafe_ptr()), batch, h, stored_h)
    member_handoff_write_list(route, member_word_view(dst, batch, h), rows)


def _publish(slot: _SlotP, call: _CallP, major: Bool, h: Int, stored_h: Int, forecast: Int, info: Int, states: Int,
             info_words: Int) raises:
    """The first h steps of the forecast (batch x stored_h at `forecast`) into the caller's buffer, and the info rows
    / states when the caller asked for them (`_predict` checked their shapes)."""
    if major or (call[].dst.data < 0 and slot[].batch == 1):
        # the stored layout: one copy split over the series (one series' steps are one column of h rows, the same words)
        _first_steps(call[].route, forecast, call[].dst.data, slot[].batch, h, stored_h)
    elif forecast < 0:
        # (lane w1132d) h x batch of a forecast in a slot: brought home, counted, then as below
        var there = List[Float32](length=max(slot[].batch * h, 1), fill=0.0)
        _first_steps(call[].route, forecast, Int(there.unsafe_ptr()), slot[].batch, h, stored_h)
        _transpose(Int(there.unsafe_ptr()), call[].dst.data, slot[].batch, h)
        _ = len(there)  # read through its address above
    elif stored_h == h:
        # batch x h -> h x batch (the caller's layout).
        _transpose(forecast, call[].dst.data, slot[].batch, h)
    else:
        # the first h steps made dense once, then as above
        var dense = List[Float32](length=max(slot[].batch * h, 1), fill=0.0)
        _copy_rows(forecast, Int(dense.unsafe_ptr()), slot[].batch, h, stored_h)
        _transpose(Int(dense.unsafe_ptr()), call[].dst.data, slot[].batch, h)
        _ = len(dense)  # read through its address above
    if call[].y.rows > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].y.data), src=_F32P(unsafe_from_address=info),
                      count=slot[].batch * info_words)
    if call[].weights.rows > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].weights.data), src=_F32P(unsafe_from_address=states),
                      count=slot[].batch * _ets_states_m(slot))


def _ets_pair_rows[FORMS: Bool](slot: _SlotP, dst: _F32P, y: _F32P, info: _F32P, states: _F32P):
    """`_ets_pair_block`'s rows: every series' one-step forecasts, then its residuals, at its info row and initial
    seasonal states, the series split across the host's workers. FORMS: each series' model is its info row's
    (sequence/ets_forms.mojo); without it the one model is the state's and nothing of FORMS is compiled."""
    var b = slot[].batch
    var n = slot[].n
    var count = b * n
    var err = Int(slot[].words[2])
    var trend = slot[].words[3] != 0.0
    var season = slot[].letter
    var m = _ets_states_m(slot)
    var tasks = host_predict_task_count_work(b, count)
    var chunk = host_predict_chunk(b, tasks)

    def task(unit: Int) {imm dst, imm y, imm info, imm states, imm chunk, imm b, imm n, imm count, imm err,
                         imm trend, imm season, imm m}:
        var ring = List[Float32](length=m, fill=0.0)  # one series' seasonal states (once per task)
        var r = host_list_ptr(ring)
        for s in range(unit * chunk, min((unit + 1) * chunk, b)):  # driver-loop: over the series of one task
            var row = info.unsafe_offset(s * _ETS_INFO)
            if season != 0:
                for j in range(m):  # small-loop(one series' m seasonal states)
                    ring[j] = states[unsafe_offset=s * m + j]
            var series = y.unsafe_offset(s * n)
            var fit = dst.unsafe_offset(s * n)
            comptime if FORMS:
                var form = Int(row[unsafe_offset=ETS_INFO_FORM])
                var own = ets_form_season(form)
                var width = m if own != 0 else 1
                if ets_form_trend(form) == ETS_TREND_M:
                    ets_fitted[True](series, n, ets_form_error(form), True, own, width, r, row[unsafe_offset=0], row[unsafe_offset=1],
                                     row[unsafe_offset=8], row[unsafe_offset=2], row[unsafe_offset=3], row[unsafe_offset=4], fit)
                else:
                    ets_fitted(series, n, ets_form_error(form), ets_form_trend(form) == 1, own, width, r, row[unsafe_offset=0], row[unsafe_offset=1],
                               row[unsafe_offset=8], row[unsafe_offset=2], row[unsafe_offset=3], row[unsafe_offset=4], fit)
            else:
                ets_fitted(series, n, err, trend, season, m, r, row[unsafe_offset=0], row[unsafe_offset=1],
                           row[unsafe_offset=8], row[unsafe_offset=2], row[unsafe_offset=3], row[unsafe_offset=4], fit)
            for t in range(n):  # native data loop (one series' observations)
                dst[unsafe_offset=count + s * n + t] = y[unsafe_offset=s * n + t] - dst[unsafe_offset=s * n + t]  # resid: y - fittedvalues
        _ = len(ring)  # read through `r` above (AGENTS.md part 6)

    host_parallelize(task, tasks)


def _ets_codes(slot: _SlotP) -> List[Int32]:
    """The model each series keeps, as the form's number (sequence/ets_forms.mojo `ets_form`): its info row's word, or
    the one model of the state. Once per EXPORT of the block."""
    var codes = List[Int32](capacity=slot[].batch)
    if _ets_forms(slot):
        for s in range(slot[].batch):  # native data loop (one code per fitted series, once per export)
            codes.append(Int32(slot[].info[s * _ETS_INFO + ETS_INFO_FORM]))
        return codes^
    var form = ets_form(Int(slot[].words[2]), Int(slot[].words[3]), slot[].letter, slot[].words[5] != 0.0)
    return List[Int32](length=slot[].batch, fill=Int32(form))


def _ets_pair_block(slot: _SlotP, call: _CallP, which: Int) raises -> Int:
    """ETS's fittedvalues_ (which 0) or resid_ (which 1), batch x n float32 (task T17: statsmodels' ETSModel results'
    fittedvalues, each step's one-step forecast, the 'fitted' of statsforecast's ETS; resid = y - fittedvalues;
    underscored as ETS's other fitted attributes y_, info_ are), made at the first read of either after a fit and
    kept in `pair` until the next fit or import. They are a function of the fitted state alone (the series and the
    settings: the ETS estimation does not read the horizon), which digest_ hashes, so digest_ does not hash them
    (core/member_digest.mojo `_run_names`). The parameters are the info rows and seasonal states of the stored
    estimation, which this read makes and keeps when no predict has (`_ets_run`, so the next predict estimates
    nothing; info_ and seasonal_states_ still appear with a predict: `info_ready`); a read that loses the claim to a
    running predict estimates into private rows, as `_predict` does. ETS's fit keeps the series and the settings
    only (audit w530-t17a: running the estimation at fit would cost every fit). The body is the fit's own Calc recursion
    (sequence/ets.mojo `ets_fitted`, the keep variant of the likelihood's `ets_calc`) at the fitted smoothing
    parameters and initial states (info alpha 0, beta 1, phi 2, l0 3, b0 4, gamma 8; the initial seasonal states in
    order): the same words on every column, since those parameters are. Returns the address of the asked one.
    Cost: nothing for a caller who never reads them; at the first read the estimation when no predict ran, then one
    Calc pass per series, the series split across the host's workers (each series' recursion is serial by
    nature)."""
    var b = slot[].batch
    var n = slot[].n
    var count = b * n
    if len(slot[].pair) != 2 * count:
        var own_forecast = List[Float32](length=b, fill=0.0)  # (one step a series, where the estimation is a private one)
        var own_info = List[Float32]()
        var own_states = List[Float32]()
        var own_last = List[Float32]()
        var claim = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].claim.unsafe_ptr())
        if shared_slot_try_lock(claim):
            # the stored estimation (made and kept here when no predict has), copied out under the claim: a predict
            # may replace it once the claim is free
            try:
                if slot[].forecast_h < 0:
                    _ets_run(slot, call, 1)
                own_info = slot[].info.copy()
                own_states = slot[].states.copy()
            finally:
                shared_slot_unlock(claim)
        else:
            _ets_full(slot, call, 1, Int(own_forecast.unsafe_ptr()), own_info, own_states, own_last)
        var info_at = Int(own_info.unsafe_ptr())
        var states_at = Int(own_states.unsafe_ptr())
        var pair = List[Float32](length=2 * count, fill=0.0)
        var dst = _F32P(unsafe_from_address=Int(pair.unsafe_ptr()))
        var y = _F32P(unsafe_from_address=_series_host(slot))
        var info = _F32P(unsafe_from_address=info_at)
        var states = _F32P(unsafe_from_address=states_at)
        if count > 0:
            if _ets_forms(slot):
                _ets_pair_rows[True](slot, dst, y, info, states)
            else:
                _ets_pair_rows[False](slot, dst, y, info, states)
        _ = len(own_info)  # read through `info` / `states` above (AGENTS.md part 6)
        _ = len(own_states)
        _ = len(own_forecast)
        slot[].pair = pair^
    return Int(slot[].pair.unsafe_ptr()) + 4 * which * count


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, valid until this state's next fit,
    import or free. With MEMBER_EXPORT_OWN alone: THE LIFETIME RULE (the
    borrowed series copied into words the state owns, once; module note)."""
    if (call[].flags & (MEMBER_BLOCK_BY_INDEX | MEMBER_EXPORT_OWN)) == 0:
        # The attributes the Python class sets in predict (info_, model_; seasonal_states_ only for a fit that kept a
        # season: bindings/xseq_forecast_native_door.mojo `_ets_predict` `if s != "N"`), by name: before a fit, before
        # a predict since the fit, or (seasonal_states_) after a fit with no season, the class has no such attribute,
        # and Python's AttributeError says so (lane AUDIT-P3-M-FCST: were the member's NotFittedError and its own
        # "is set by predict(h)" words). A handful of compares per EXPORT by name.
        var attribute = String("")
        if call[].block == _BLOCK_INFO:
            attribute = String("info_")
        elif call[].block == _BLOCK_STATES and slot[].kind == _KIND_ETS:
            attribute = String("seasonal_states_")
        elif call[].block == _BLOCK_CODES:
            attribute = String("model_")
        if not slot[].fitted and slot[].kind == _KIND_ETS and (call[].block == _BLOCK_FITTEDVALUES
                or call[].block == _BLOCK_RESID):
            # task T17: before a fit the class has no fittedvalues_ / resid_ (after one they are made at their first
            # read, `_ets_pair_block`, with or without a predict)
            raise Error(_no_attribute(String("fittedvalues_") if call[].block == _BLOCK_FITTEDVALUES else String("resid_")))
        if attribute.byte_length() > 0 and (not slot[].fitted or not slot[].info_ready
                or (call[].block == _BLOCK_STATES and slot[].letter == 0)):
            raise Error(_no_attribute(attribute))
    if not slot[].fitted:
        raise Error("NotFittedError: this forecaster is not fitted yet")
    if (call[].flags & MEMBER_EXPORT_OWN) != 0:
        if slot[].borrowed > 0:
            var count = slot[].batch * slot[].n
            var owned = List[Float32](length=count, fill=0.0)
            if count:
                unsafe_memcpy(dest=owned.unsafe_ptr(), src=_F32P(unsafe_from_address=slot[].borrowed), count=count)
            slot[].series = owned^
            slot[].borrowed = 0
        return
    var block = call[].block
    var ets = slot[].kind == _KIND_ETS
    var count = 2 if not slot[].info_ready else (6 if ets else 4)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this forecaster state has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (_BLOCK_SERIES if block == 1 else (
            _BLOCK_INFO if block == 2 else (_BLOCK_FORECAST if block == 3 else (
            _BLOCK_STATES if block == 4 else _BLOCK_LAST))))
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_SERIES:
        call[].dst = MemberMatrix(_series_host(slot), slot[].batch, slot[].n)
    elif block == _BLOCK_INFO:
        # The fit's info rows (a predict ran the fit), the C library's
        # `info_`. Before a predict: refused in Python's words above
        # (lane P3-M-FCST: was a 0-row view, where the Python class has no
        # info_ yet).
        var words = _ETS_INFO if slot[].kind == _KIND_ETS else _THETA_INFO
        call[].dst = MemberMatrix(Int(slot[].info.unsafe_ptr()), slot[].batch, words)
    elif block == _BLOCK_STATES and slot[].kind == _KIND_ETS:
        # The fit's seasonal states (`seasonal_states_`), as
        # the info rows. The Python class sets them only for a fit that kept
        # a season (bindings/xseq_forecast_native_door.mojo `_ets_predict`:
        # `if s != "N"`), so a fit that kept none has no such attribute
        # (lane P3-M-FCST: was a series x 1 view; refused in Python's words
        # above, with the caller's class: ETS(A,Ad,N) keeps no season; its
        # save walk carries the one word a series the kernel reads).
        call[].dst = MemberMatrix(Int(slot[].states.unsafe_ptr()), slot[].batch, _ets_states_m(slot))
    elif block == _BLOCK_FORECAST and slot[].info_ready:
        call[].dst = MemberMatrix(slot[].forecast.host(), slot[].batch, slot[].forecast_h)
    elif block == _BLOCK_LAST and ets and slot[].info_ready:
        call[].dst = MemberMatrix(Int(slot[].last_states.unsafe_ptr()), slot[].batch,
                                  ets_final_width(_ets_states_m(slot)))
    elif block == _BLOCK_CODES and ets:
        slot[].codes = _ets_codes(slot)
        call[].dst = MemberMatrix(Int(slot[].codes.unsafe_ptr()), slot[].batch, 1, MEMBER_I32)
    elif block == _BLOCK_CODES:
        # The selected model of each series (module note; lane P3-M-FCST): column 4 of the info rows truncated toward
        # zero, the reading of the Python door's `model_` (`forecast_run_theta_codes`), made here once per EXPORT of
        # this block into the state's own int32 words (the view below reads them). Before a predict: refused above.
        var found = forecast_run_theta_codes(Int(slot[].info.unsafe_ptr()), slot[].batch)
        var codes = List[Int32](capacity=len(found))
        for i in range(len(found)):  # native data loop (one code per fitted series, once per export)
            codes.append(Int32(found[i]))
        slot[].codes = codes^
        call[].dst = MemberMatrix(Int(slot[].codes.unsafe_ptr()), slot[].batch, 1, MEMBER_I32)
    elif block >= _BLOCK_INTERVAL and block < _BLOCK_INTERVAL + FL_COUNT:
        slot[].intervals.settle(call[].dst.home == MEMBER_HOME_HANDOFF)
        call[].dst = slot[].intervals.view(block - _BLOCK_INTERVAL)
    elif (block == _BLOCK_FITTEDVALUES or block == _BLOCK_RESID) and slot[].kind == _KIND_ETS:
        # task T17: fittedvalues_ / resid_ of the fit, made at their first read (`_ets_pair_block`)
        call[].dst = MemberMatrix(_ets_pair_block(slot, call, block - _BLOCK_FITTEDVALUES), slot[].batch, slot[].n)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forecaster member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    if block == _BLOCK_SERIES:
        _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        var scalars = slot[].scalars.copy()
        _clear(slot)
        slot[].scalars = scalars^
        slot[].series = words^
        slot[].batch = call[].x.rows
        slot[].n = call[].x.cols
    elif block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "a fitted block", estimator)
        if call[].x.rows * call[].x.cols != _SCALAR_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forecaster scalars block is five host float64 words")
        var words = List[Float64](length=_SCALAR_WORDS, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=_SCALAR_WORDS)
        slot[].fitted = False
        slot[].scalars = words^
    elif block == _BLOCK_INFO:
        slot[].info = walk_take_f32(call[].x, estimator, "info rows")
    elif block == _BLOCK_FORECAST:
        slot[].forecast = StoredForecast()
        slot[].forecast.words = walk_take_f32(call[].x, estimator, "stored forecast")
        slot[].forecast_h = max(call[].x.cols, 0)
    elif block == _BLOCK_STATES:
        slot[].states = walk_take_f32(call[].x, estimator, "seasonal states")
    elif block == _BLOCK_LAST:
        slot[].last_states = walk_take_f32(call[].x, estimator, "final states")
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forecaster member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALAR_WORDS or len(slot[].series) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted forecaster state needs its scalars and series blocks")
    if Int(slot[].scalars[0]) != slot[].kind:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the fitted forecaster state is of another kind")
    if Int(slot[].scalars[1]) != slot[].batch or Int(slot[].scalars[2]) != slot[].n:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the forecaster scalars do not match the series block")
    slot[].letter = Int(slot[].scalars[3])
    if slot[].letter < 0 or slot[].letter > 3:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved forecaster's season letter is 0 N, 1 A, 2 M or 3 each series' own")
    slot[].pair = List[Float32]()
    var batch = slot[].batch
    slot[].info_ready = len(slot[].info) > 0
    if slot[].info_ready:
        # the saved estimation, of the sizes its readers index by
        var ets = slot[].kind == _KIND_ETS
        var m = _ets_states_m(slot) if ets else 1
        var whole = (len(slot[].info) == batch * (_ETS_INFO if ets else _THETA_INFO)
                     and slot[].forecast_h >= (1 if ets else 0)
                     and len(slot[].forecast.words) == batch * slot[].forecast_h)
        if ets:
            whole = (whole and len(slot[].states) == batch * m
                     and len(slot[].last_states) == batch * ets_final_width(m))
        if not whole:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved " + estimator + " estimation's blocks are not of its series' sizes")
    else:
        slot[].forecast_h = -1
    # THE C FORM (module note; lane P3-M-FCST): the saved state's own form (lane w723a: a model file's load completed
    # without MEMBER_SERIES_MAJOR, so every loaded theta and ETS refused its predict), or an import completed with
    # MEMBER_SERIES_MAJOR, predicts in the public form when a PREDICT comes without that flag
    slot[].major = slot[].scalars[4] != 0.0 or (call[].flags & MEMBER_SERIES_MAJOR) != 0
    slot[].scalars[4] = 1.0 if slot[].major else 0.0
    slot[].fitted = True


def _outputs_named(slot: _SlotP, call: _CallP):
    """OUTPUTS of THE C FORM of predict(h) (lane GENFIX3, AUDIT-W2-CORE "MEMBERS": core/member_host_door.mojo
    `member_host_call_result` asks it with the call's option words to size the X-less output h decides): float32
    `call.dst.rows` the fitted series x out_cols h (option word 0), as `_predict_named` reads it. A call
    `_predict_named` refuses (h missing or negative, unfitted, a state fitted observations x series) is answered
    1 x 1: the call then refuses in its own words before it writes. One word read, once per sizing call."""
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    call[].dst.rows = 1
    call[].out_cols = 1
    if _option_count(call) < 1 or not slot[].fitted or not slot[].major:
        return
    var h = Int(_option_word(call, 0))
    if h >= 0:
        # (h 0: Python's empty series x 0 forecast; out_cols 0 is refused by the core's sizing in its words)
        call[].dst.rows = slot[].batch
        call[].out_cols = h


def _outputs(call: _CallP, fitted_batch: Int) raises:
    """OUTPUTS with or without a state: PREDICT writes float32, one column
    per series (the fitted state's, else the caller's `y.cols`); another
    operation is refused, never sized."""
    if call[].flags != MEMBER_OP_PREDICT:
        member_unsupported("a forecaster member", call[].flags)
    call[].classes = 0
    call[].out_cols = fitted_batch if fitted_batch > 0 else max(1, call[].y.cols)
    call[].out_dtype = MEMBER_F32


def _capabilities() -> Int:
    # MEMBER_BORROWS_FIT is STATE-EXACT (lane PASS2-WIRE, afam2-g W5): answered only by a state that borrows the
    # series now (`_forecast_seq_member`), so a meta path that never fits series-major holds no gathered block for
    # it; the C / Mojo door asks it AFTER the FIT (core/member_host_door.mojo `_fit_steps`).
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_MULTI_OUTPUT
        | MEMBER_CAN_FORECAST)


def _new(call: _CallP) raises:
    if not call[].params or call[].param_count < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forecaster member takes its kind word first")
    var w = _F64P(unsafe_from_address=call[].params)
    var count: Int
    if w[unsafe_offset=0] == Float64(_KIND_THETA):
        count = _THETA_WORDS
        if call[].param_count != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a theta member takes eight parameters")
        if w[unsafe_offset=1] < 1.0 or w[unsafe_offset=2] < -1.0 or w[unsafe_offset=2] > 3.0 or (w[unsafe_offset=3] != 0.0 and w[unsafe_offset=3] != 1.0) or w[unsafe_offset=4] < 0.0 or w[unsafe_offset=4] > 7.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a theta member's season, model, decomposition or mask word is out of range")
    elif w[unsafe_offset=0] == Float64(_KIND_ETS):
        count = _ETS_WORDS
        if call[].param_count != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ETS member takes fourteen parameters")
        if (w[unsafe_offset=1] < 1.0 or w[unsafe_offset=2] < 0.0 or w[unsafe_offset=2] > 2.0 or w[unsafe_offset=3] < 0.0 or w[unsafe_offset=3] > 7.0 or w[unsafe_offset=4] < 0.0
                or w[unsafe_offset=4] > 3.0 or (w[unsafe_offset=5] != 0.0 and w[unsafe_offset=5] != 1.0) or w[unsafe_offset=6] < 0.0 or w[unsafe_offset=6] > 15.0
                or (w[unsafe_offset=11] != 0.0 and w[unsafe_offset=11] != 1.0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ETS member's season, letter, damped or mask word is out of range")
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown forecaster member kind")
    var words = List[Float64](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=count)
    call[].state = _mint(words^)


def _forecast_seq_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var borrows = 0
        if call[].state != 0:
            # every kind answers the same bits, but MEMBER_BORROWS_FIT only while the state borrows the series
            var held = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            if held[].borrowed > 0:
                borrows = MEMBER_BORROWS_FIT
        if member_handoff_route(call[].route):
            # (lane w1132d) a fit reads its series, and a predict writes its forecast, in a slot
            borrows |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_DST_PREDICT
        # MEMBER_GIL_FREE (THE GIL RULE; lane lock-device, 2026-12-09; was
        # MEMBER_GIL_DOOR, fx-gil round 4): `forecast_run_theta`,
        # `forecast_run_theta_forecast`, `forecast_run_ets` are the RUN
        # functions the old forecast door ran with the GIL released; the
        # `forecast_run_*_check_*` helpers read the call's own words; the
        # store has its own lock; the sequence image's registries have theirs
        # and its contexts are used only under the device-work lock. So its C
        # calls take no process lock.
        # fix-csmoke audit: forecast(y, h) holds its output when asked with no dst (`_fit`, MEMBER_FIT_OUTPUT_HELD)
        return _capabilities() | MEMBER_GIL_FREE | borrows | MEMBER_FIT_OUTPUT_HELD
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # No state: one forecast column per series of the fit to come.
        _outputs(call, 0)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        # THE C FORM (module note; lane P3-M-FCST): a PREDICT without MEMBER_SERIES_MAJOR of a series-major state, or
        # one carrying the method's keywords; the Python door (MEMBER_SERIES_MAJOR) and the meta forms (none, on a
        # state fitted observations x series) as before. One flag test and one Bool read more per predict.
        # An unfitted state's PREDICT without MEMBER_SERIES_MAJOR is the C form's too (lane AUDIT-P3-M-FCST: Python's
        # missing-h and NotFittedError words, in Python's order, instead of `_predict`'s member words).
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
            if call[].block != FS_QUERY_INTERVAL:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a forecaster member answers PREDICT query 1 (predict_interval), not "
                    + String(call[].block))
            _interval(slot, call, String("predict_interval"), _levels_at(slot, 1), False)
        elif (call[].flags & MEMBER_SERIES_MAJOR) == 0 and (slot[].major or not slot[].fitted
                or (call[].flags & MEMBER_FIT_OPTIONS) != 0):
            _predict_named(slot, call, String("predict"))
        else:
            _predict(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        # (lane GENFIX3: the C form's sizing carries its option word h: `_outputs_named`; every other sizing caller
        # asks the plain PREDICT as before)
        if call[].flags == (MEMBER_OP_PREDICT | MEMBER_FIT_OPTIONS):
            _outputs_named(slot, call)
        else:
            _outputs(call, slot[].batch if slot[].fitted else 0)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def forecast_seq_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the theta and ETS forecasters (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallP(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "forecaster", fits=True)
        var left = MemberHandedDst(call, operation)  # (one compare each for host words)
        var word = 0
        try:
            if left.given and call[].dst.rows > 0:  # (not the mark of a caller that keeps an interval's results there)
                # series x h is the stored layout; h x series, a composition's, is laid out on the host
                if (call[].flags & MEMBER_SERIES_MAJOR) != 0 or call[].dst.cols == 1 or _SlotP(
                        unsafe_from_address=_STORE.lookup(call[].state))[].major:
                    left.open_slot(call)
                else:
                    left.open_host(call)
            word = _forecast_seq_member(operation, address)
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
