# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROPHET MEMBER (family 58 `MEMBER_FAMILY_FORECAST_X`, kind 8 `FX_KIND_PROPHET`; lane P3-N-PROPHET, pass 3 wave
1, the ProphetForecaster that lane P3-N-FCST left refused): ProphetForecaster whole through C, as one member entry,
`prophet_member_v2`, compiled into the C library and the Mojo API. Its route is the FORECAST_X row of kind 8
(tsa/forecast_x_rows.mojo: the x_sequence glue entry, the same entry the Python door's `route.glue` names; the
WIRING LINES of the lane's RESULT name this entry for kind 8).

ONE BODY (C_LIBRARY_PASS3_SPEC.md 7.0): every kernel call, word list and refusal is the typed RUN the Python door
calls, sequence/xseq_prophet_run.mojo: `prophet_run_prepare_fit` (the day conversion, the length / finite
refusals, the automatic seasonalities, the features, the changepoint plan), `prophet_run_prior_count`,
`prophet_run_parameter_count`, `prophet_run_fit_plan` (the MAP fit), `prophet_run_copy_changepoints`,
`prophet_run_check_holidays_given` and `prophet_run_predict_setup` (the predict days, features, fitted-schema
refusals and the forecast). The float32 casts are the core's one cast body (core/admitted_input.mojo
`admitted_cast_f32`, which the door's `prophet_numeric_copy` reaches through `admitted_cast_nd_f32`: the same words and
the same float64 overflow refusal). What lived ONLY in the Python doors is written here once, in their words:
bindings/xseq_prophet_native_door.mojo (`_times`' time-column forms, `_auto_setting`, the holiday reshape, the staged
publication of the automatic seasonalities, start_, t_scale_, changepoints_t_, params_, info_, objective_, n_iter_ and
trend_) and bindings/prophet_lifecycle_pyapi_pack.mojo `prophet_add_seasonality` (the period / order refusal, the prior
default, the in-place replacement). The doors switch to this member in the Python pass (C_LIBRARY_PASS3_SPEC.md 7.4)
and their copies go then. Nothing in a kernel changes: bits unchanged.

THE C FORMS (core/schema/forecast_x.json, ProphetForecaster):
  * fit(t, y, holidays=None): X is the time column t, TAKEN AS GIVEN (the member answers MEMBER_X_AS_GIVEN: the core
    does not cast X to float32; SHARED NEED X1 of audit-p3-n-prophet-RESULT.md): X's rows * cols values in C order
    (Python's `reshape(-1)`), of dtype MEMBER_F64 (days, read in place), MEMBER_F32 / MEMBER_I32 / MEMBER_I64 /
    MEMBER_U8 (numbers of days, converted to float64 once as Python's `astype(float64)`) or MEMBER_DATETIME_NS (int64
    nanoseconds since 1970, Python's datetime64[ns]: the RUN's datetime form, read in place; SHARED NEED X2). THE
    UNIT RULE: a datetime is taken in NANOSECONDS ONLY; an int64 column is always numbers of days (Python's int t),
    never ticks, so a datetime of another unit is never misread: the adapter hands it as datetime64[ns] (the door's
    own target dtype, bindings/prophet_buffers_pyapi_door.mojo:238-242 `prophet_nanoseconds`). y is
    SERIES x OBSERVATIONS (y.rows the series, y.cols the observations; Python's one-series (n_obs,) is one row), cast
    to float32 by the core as the door casts it (an int32 / int64 / uint8 y passes the core uncast and is cast here by
    the same body). `cap` and `floor` (option words [2], [3] and [4], [5], as holidays') are a logistic trend's
    columns: one value per time, or one for all. `holidays` is a KEYWORD of the fit (an ARRAY or list of numbers,
    option words [0] given, [1] its element count, the elements after the fit's six words): Python's `reshape(N, -1)` of it, cast to float32.
  * predict(t, holidays=None): X the time column as fit's (m = its rows * cols values); dst is SERIES x TIMES,
    Python's (batch_size, n_times) row-major (audit-p3-n-prophet: the lane wrote times x series, the transpose of
    Python's, through a second buffer and a transposition pass); one series: any vector of m values (Python's (m,)).
    The forecast is written by the RUN straight into dst (no copy). OUTPUTS answers the sizing: out_cols = m and
    `call.dst.rows` = the fitted series (SHARED NEED X6 of audit-p3-n-prophet-RESULT.md: the core's sizing takes a
    member's own row count). `holidays` as fit's (call option words [0], [1], then the elements); a fit without
    holiday columns ignores it, as Python's door does (it reads holidays only when the model has some).
  * add_seasonality(name, period, fourier_order, prior_scale=None): the PREDICT query PROPHET_QUERY_ADD_SEASONALITY,
    no X, no output (Python returns the estimator): option words [0] period, [1] fourier_order, [2] prior_scale given,
    [3] prior_scale, [4] the name's count word (MINUS its UTF-8 byte count: a text, the SPLIT lane's R1-6 packing of a
    TEXT value of a count_tail keyword; a non-negative count is numbers, refused in the door's words), the name's
    bytes one per word after the words.
  * the constructor's NEW words (`_W_*` below); `changepoints` is a count_tail ARRAY of times in days (float64, read
    exactly), or (word `_W_CP_DATETIME` 1: a MOJOLEARN_VALUE_DATETIMES value, SHARED NEED X3) of datetime64
    nanoseconds, whose float64 view the words hold.
  * a seasonality setting (`yearly_seasonality`, ...) is read at FIT, only for a name the table does not hold yet
    (the door's `_auto_setting`, bindings/xseq_prophet_native_door.mojo:120-134): None packs code 6 and is refused
    there in int()'s words (audit-p3-n-prophet: the schema refused None at construction, where Python accepts it).

FITTED BLOCKS (EXPORT by name; BY_INDEX the state walk, `_walk`: SCALARS, info_, changepoints_t_, params_, every
seasonality's name and values, trend_; IMPORT reads it back, lane w19-core):
  MEMBER_BLOCK_SCALARS  float64 x 12 (word 11: a logistic fit was given a floor): [0 kind 8, 1 series, 2 observations, 3 changepoints s, 4 K, 5 holiday columns,
                        6 start_, 7 t_scale_, 8 the `seasonalities` list's item count (2 per seasonality: its name,
                        its values), 9 the last predict's times, 10 1 while unfitted]; served before a fit too
                        (`seasonalities` counts its items there; start_ / t_scale_ refuse while word 10 is not 0)
  FAMILY      info_ (series x 4: y_scale, objective, iterations, 0)
  FAMILY+1    changepoints_t_ (s x 1)          FAMILY+2  params_ (series x (3 + s + K))
  FAMILY+3    objective_ (series x 1: info_'s column 1, a strided view, as Python's `info_[:, 1]`)
  FAMILY+4    n_iter_ (series x 1, int64: info_'s column 2, made at its export)
  FAMILY+5    trend_ (series x times of the last predict, Python's layout)
  FAMILY+6+2i seasonality i's NAME, TEXT (its UTF-8 bytes and a NUL; SCHEMA_DTYPE_TEXT), in the model's order
  FAMILY+7+2i seasonality i's values, float64 1 x 3 (period, fourier_order, prior_scale): Python's dict
              `seasonalities` as its items (name, value) in order (SHARED NEED X5: the list's "cycle" of item dtypes)

THE STATE is OWNED here, in a process-wide store of fixed chunks (core/shared_slot.mojo), as the FORECAST_X member's:
a slot never moves; the store's lock covers only mint, free and the handle lookup. ONE STATE, ONE THREAD (the C
library's THREADS rule). A refused or failed fit, predict or add_seasonality leaves the state as it was (Python's door
stages its fields and commits them at the end).

Cost (AGENTS.md "Care"): every refusal and option read is once per public call; the time-column conversion is one
pass over its values, split into contiguous tasks over the host's cores (`_convert_times`); a float64 or datetime
time column is read in place (no copy); the forecast is written into the caller's dst by the RUN (no transposition,
no second buffer). Nothing is done per series at a fit (objective_ is a view of info_; n_iter_ is made at its
export, paid only by a caller who reads it). The other host loops are driver loops over model structure
(seasonalities) or the bytes of one name.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_RESULT_THERE, MEMBER_READS_TIMES
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_FORECAST, MEMBER_GIL_FREE, MEMBER_HOME_HOST, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_DATETIME_NS, MEMBER_C64, MEMBER_C128,
)
from core.abi.abi_given import MEMBER_X_AS_GIVEN
# lane w19-core: the state walk (export by index, import) through the walk's common part
from core.abi.abi_core import MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE
from core.member_walk import walk_name, walk_take_f32, walk_take_f64, walk_take_text
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore, MEMBER_STORE_GONE
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.admitted_input import admitted_cast_f32
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from core.member_schema_types import SCHEMA_DTYPE_TEXT
# lane seams (2026-12-10): this member and its RUN moved unchanged from sequence/ to tsa/ (the series unit routes them)
from tsa.xseq_prophet_run import (
    ProphetSeason, ProphetAuto, ProphetTimes, ProphetFitInput, ProphetFitPlan, ProphetPredictPlan,
    ProphetPredictInput, PROPHET_AUTO_AUTO, PROPHET_AUTO_ON, PROPHET_AUTO_OFF, PROPHET_AUTO_ORDER,
    prophet_run_prepare_fit, prophet_run_prior_count, prophet_run_parameter_count, prophet_run_fit_plan,
    prophet_run_copy_changepoints, prophet_run_check_holidays_given, prophet_run_predict_setup,
    PROPHET_GROWTH_LOGISTIC, prophet_run_capacity,
)
from tsa.xseq_prophet_run import prophet_run_design, prophet_run_slope  # lane w1116
# lane w1180: the times, the series and the forecast in slots of the hand-off store
from tsa.xseq_prophet_run import prophet_run_prepare_fit_there
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_Y_FIT,
)
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.io.io_enter import MemberHanded
from core.io.io_core import MemberHandoff, member_handoff_finite, member_handoff_route, member_word_view
from core.io.io_answer import member_handoff_widened
from core.io.io_words import member_y_floats
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft
from core.store_entry_table import xp_store_ref
from sequence.stored_answer import StoredAnswer

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
#: The kind of ProphetForecaster in the FORECAST_X family (core/schema/forecast_x.json "kind" 8; NEW word 0).
comptime FX_KIND_PROPHET = 8
#: The PREDICT query of add_seasonality (core/schema/forecast_x.json "query").
comptime PROPHET_QUERY_ADD_SEASONALITY = 1
#: lane w1116: what a gradient through the fit reads (core/schema/forecast_x.json features, objective_gradient), each a
#: RESULT block read by name right after its call
comptime PROPHET_QUERY_FEATURES = 2
comptime PROPHET_QUERY_OBJECTIVE_GRADIENT = 3
# THE NEW WORDS (core/schema/forecast_x.json ProphetForecaster "words": 18, then the changepoints' elements)
comptime _W_GROWTH = 1              # 0 'linear', 1 'logistic', 2 'flat' (tsa/xseq_prophet_run.mojo PROPHET_GROWTH_*)
comptime _W_N_CHANGEPOINTS = 2      # int(n_changepoints)
comptime _W_CHANGEPOINT_RANGE = 3   # float(changepoint_range)
comptime _W_YEARLY = 4              # yearly_seasonality: code word, then order word (`_auto`)
comptime _W_WEEKLY = 6
comptime _W_DAILY = 8
comptime _W_MODE = 10               # 0 'additive', 1 'multiplicative'
comptime _W_SEASONALITY_PRIOR = 11  # float(seasonality_prior_scale)
comptime _W_HOLIDAYS_PRIOR = 12     # float(holidays_prior_scale)
comptime _W_CHANGEPOINT_PRIOR = 13  # float(changepoint_prior_scale)
comptime _W_MAX_ITER = 14           # int(max_iter)
comptime _W_CP_GIVEN = 15           # 1: changepoints is not None
comptime _W_CP_DATETIME = 16        # 1: the changepoints are datetime64 nanoseconds (SHARED NEED X3), 0: days
comptime _W_CP_COUNT = 17           # the changepoints' element count; the elements follow the 18 words
comptime _WORDS = 18
# the seasonality setting codes of the schema's union forms (`_auto`): 0 'auto', 3 an order, 4 a bool (order word 1
# True, 0 False), 6 None (refused at fit in int()'s words when read: audit-p3-n-prophet)
comptime _SET_AUTO = 0
comptime _SET_ORDER = 3
comptime _SET_BOOL = 4
comptime _SET_NONE = 6
comptime _SCALAR_WORDS = 12
# THE CALL'S OPTION WORDS (fit and predict): the list keywords holidays, cap and floor, each a given flag and an
# element count, then their elements in that order
comptime _O_CAP = 2
comptime _O_FLOOR = 4
comptime _CALL_WORDS = 6
comptime _B_INFO = MEMBER_BLOCK_FAMILY
comptime _B_CHANGEPOINTS = MEMBER_BLOCK_FAMILY + 1
comptime _B_PARAMS = MEMBER_BLOCK_FAMILY + 2
comptime _B_OBJECTIVE = MEMBER_BLOCK_FAMILY + 3
comptime _B_N_ITER = MEMBER_BLOCK_FAMILY + 4
comptime _B_TREND = MEMBER_BLOCK_FAMILY + 5
comptime _B_SEASON = MEMBER_BLOCK_FAMILY + 6
#: the RESULT blocks of features and objective_gradient (lane w1116), above every seasonality item a model can hold
comptime _B_FEATURES = MEMBER_BLOCK_FAMILY + 8192
comptime _B_GRADIENT = MEMBER_BLOCK_FAMILY + 8193
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _P = "ProphetForecaster: "
comptime _CLASS = "ProphetForecaster"
#: the dtype word's dtype part (a layout bit, MEMBER_LAYOUT_COLUMN_MAJOR 256, may be or-ed in by an adapter)
comptime _DTYPE_PART = 255
comptime _COLUMN_MAJOR = 256


struct ProphetSlot(Copyable, Movable, Defaultable):
    """One state: its NEW words, its seasonality table (Python's `seasonalities` dict, in its order: add_seasonality's
    records, then the automatic ones a fit published), and the fitted / predicted blocks (module note)."""
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var seasons: List[ProphetSeason]
    var fitted: Bool
    # a logistic fit was given a floor (its predict then takes one, Prophet's `logistic_floor`)
    var floored: Bool
    var batch: Int
    var n: Int
    var s: Int
    var k: Int
    var nh: Int
    var start: Float64
    var t_scale: Float64
    # (V6, lane w1180: a fit of tensors leaves them in slots of the state's own, where a predict reads them; an attribute
    # or a saved model brings one home at its first read, `StoredAnswer.host`)
    var params: StoredAnswer
    var info: StoredAnswer
    var changepoints: StoredAnswer
    # trend_ of the last predict (series x times); `predicted` False: Python's model has no trend_ yet
    var predicted: Bool
    var trend: StoredAnswer
    var trend_batch: Int
    var trend_m: Int
    # the SCALARS block, one seasonality record or name and n_iter_, made at their EXPORT (valid until the next
    # operation on the state)
    var scalars: List[Float64]
    var record: List[Float64]
    var name_bytes: List[UInt8]
    var n_iter: List[Int64]
    # the RESULT of the last features / objective_gradient call (lane w1116; `made_block` 0: none), read by its export
    # right after the call; no part of the fitted state, of the walk or of a saved model
    var made: List[Float32]
    var made_block: Int
    var made_rows: Int
    var made_cols: Int

    def __init__(out self):
        self.made = List[Float32]()
        self.made_block = 0
        self.made_rows = 0
        self.made_cols = 0
        self.words = List[Float64]()
        self.seasons = List[ProphetSeason]()
        self.fitted = False
        self.floored = False
        self.batch = 0
        self.n = 0
        self.s = 0
        self.k = 0
        self.nh = 0
        self.start = 0.0
        self.t_scale = 0.0
        self.params = StoredAnswer()
        self.info = StoredAnswer()
        self.changepoints = StoredAnswer()
        self.predicted = False
        self.trend = StoredAnswer()
        self.trend_batch = 0
        self.trend_m = 0
        self.scalars = List[Float64]()
        self.record = List[Float64]()
        self.name_bytes = List[UInt8]()
        self.n_iter = List[Int64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as ProphetStore /
# _slot_address / _lookup / the store half of _mint and of _free (same lock, same handle words, same refusals; FREE's
# lists are freed after the unlock). V3: the store became MemberStoreTable[ProphetSlot] (generation / live moved from
# the slot to the store's cell); name and version moved together.
# V1 (lane P3-N-PROPHET): the first layout. V2 (audit-p3-n-prophet): objective_ a view of info_, n_iter_ and a
# seasonality name made at export (THE RULE, core/shared_slot.mojo: a layout change bumps the name and version).
# V4: the slot's `floored`. V5 (lane w1116): the slot's `made` RESULT of features / objective_gradient and its three words.
# V6 (lane w1180): params, info, changepoints and trend became `StoredAnswer`s (host words, or a slot).
comptime _STORE = MemberStore[ProphetSlot, "MojolearnProphetMemberStoreV6", 6, "ProphetForecaster", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[ProphetSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state has no fit and
    no seasonality: Python's __init__, `seasonalities` = {})."""
    var state = ProphetSlot()
    state.words = words^
    return _STORE.mint(state^)


def _free(handle: Int) raises:
    """FREE: refused as a lookup refuses (a released, foreign or made-up handle), then the state comes back from the
    store and its lists are freed after the unlock. A store refusal of the release itself (only a concurrent FREE that
    took the state between the two calls) is skipped silently, as the old live / generation test skipped it."""
    _ = _STORE.lookup(handle)
    try:
        _ = _STORE.release(handle)
    except problem:
        # only the store's own refusal is skipped (audit store-rollout: was a bare except that hid every error)
        if String(problem) != MEMBER_STORE_GONE:
            raise problem^


# ---------------------------------------------------------------- shared readings


from core.member_call_words import member_option_at as _option, member_option_count as _options, member_query as _query
from core.member_refusals import member_whole_views as _whole


def _no_attribute(name: String) -> String:
    """Python's refusal of an attribute the object does not have yet."""
    return "AttributeError: '" + String(_CLASS) + "' object has no attribute '" + name + "'"


def _not_fitted() -> String:
    """The door's NotFittedError (bindings/xseq_prophet_native_door.mojo:267 `classical_require_fitted`, with
    type(model).__name__)."""
    return ("NotFittedError: This ProphetForecaster instance is not fitted yet. Call 'fit' with appropriate arguments "
        + "before using predict.")


def _element_bytes(dtype: Int) -> Int:
    """The bytes of one element of a time-column dtype this member reads, 0 for any other dtype."""
    if dtype == MEMBER_F64 or dtype == MEMBER_I64 or dtype == MEMBER_DATETIME_NS:
        return 8
    if dtype == MEMBER_F32 or dtype == MEMBER_I32:
        return 4
    if dtype == MEMBER_U8:
        return 1
    # lane old-python-core r2 F9: complex64 / complex128 (interleaved (re, im) pairs): read as their real part, as the
    # old door's numpy cast did (bindings/prophet_buffers_pyapi_door.mojo:202-207); the ComplexWarning is the core's
    # (core/member_state_ops.mojo `member_state_complex_notices`)
    if dtype == MEMBER_C64:
        return 8
    if dtype == MEMBER_C128:
        return 16
    return 0


# ---------------------------------------------------------------- the time column (X taken as given)


@always_inline
def _time_at(k: Int, base: Int, rows: Int, cols: Int, stride: Int, item: Int, column_major: Bool) -> Int:
    """The address of value k (C order) of a rows x cols time column at `base`."""
    var i = k // cols if cols > 0 else 0
    var j = k - i * cols
    return base + ((i + j * rows) if column_major else (i * stride + j)) * item


def _convert_times(view: MemberMatrix, dtype: Int, item: Int, column_major: Bool, n: Int, datetime: Bool,
                   mut days: List[Float64], mut ticks: List[Int64]):
    """The time column's n values in C order (Python's `reshape(-1)`) into `days` (float64: Python's `astype(float64)`
    of float32 / int32 / int64 / uint8 days, a float64 copied) or, `datetime`, into `ticks` (int64 nanoseconds).
    One pass, split into contiguous tasks over the host's cores (the values are independent; the output does not
    depend on the split). Once per fit or predict whose time column is not read in place."""
    var rows = view.rows
    var cols = view.cols
    var base = view.data + view.offset * view.stride * item
    var stride = view.stride
    var out_days = Int(days.unsafe_ptr())
    var out_ticks = Int(ticks.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * item)
    var chunk = host_predict_chunk(n, tasks)

    # care-series (2026-12-06): the dtype is chosen ONCE per task (one loop per dtype), no longer tested for every
    # value; the address of value k is `_time_at` (the same words as before)
    def _task(t: Int) {imm base, imm rows, imm cols, imm stride, imm item, imm dtype, imm column_major, imm datetime,
                       imm out_days, imm out_ticks, imm chunk, imm n}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        if datetime:
            var ticks_at = _I64P(unsafe_from_address=out_ticks)
            for k in range(lo, hi):  # native input marshaling: this task's time values
                ticks_at[unsafe_offset=k] = _I64P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[]
            return
        var dst = _F64P(unsafe_from_address=out_days)
        if dtype == MEMBER_F64:
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = _F64P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[]
        elif dtype == MEMBER_F32:
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = Float64(_F32P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[])
        elif dtype == MEMBER_I32:
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = Float64(_I32P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[])
        elif dtype == MEMBER_I64:
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = Float64(_I64P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[])
        elif dtype == MEMBER_C128:
            # lane old-python-core r2 F9: the real part (the pair's first float64), numpy's complex -> float64 cast
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = _F64P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[]
        elif dtype == MEMBER_C64:
            # lane old-python-core r2 F9: the real part (the pair's first float32), widened as numpy's cast widens it
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = Float64(_F32P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[])
        else:
            for k in range(lo, hi):  # native input marshaling: this task's time values
                dst[unsafe_offset=k] = Float64(_U8P(unsafe_from_address=_time_at(k, base, rows, cols, stride, item, column_major))[])

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)


def _times(view: MemberMatrix, method: String, mut days: List[Float64], mut ticks: List[Int64]) raises -> ProphetTimes:
    """The door's `_times` (bindings/xseq_prophet_native_door.mojo:101-112) over the C time column X (module note THE
    C FORMS): float64 days, or int64 nanoseconds of a datetime64[ns] column (`datetime`), contiguous, n values. A dense
    row-major float64 or datetime column is read IN PLACE (the caller keeps X alive through the call); any other is
    converted once into `days` / `ticks`, which the caller keeps alive. A t not given (no buffer) is Python's argument
    TypeError; an EMPTY t (a buffer of no rows) reaches the RUN's length refusal, as Python's empty array does
    (audit-p3-n-prophet: `given()` also called an empty t missing)."""
    if view.data == 0:
        raise Error("TypeError: ProphetForecaster." + method + "() missing 1 required positional argument: 't'")
    if view.data < 0:  # (lane w1180: float64 days in a slot, by its word: `_days_lent`, core `member_handoff_enter`)
        return ProphetTimes(view.data, view.rows * view.cols, False)
    if view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: a ProphetForecaster member reads its time column t as a host view")
    var dtype = view.dtype & _DTYPE_PART
    var item = _element_bytes(dtype)
    if item == 0:
        raise Error("TypeError: " + String(_P) + "t is float64 days, float32 / int32 / int64 / uint8 numbers of days "
            + "(complex64 / complex128: their real part), or datetime64[ns] nanoseconds (MOJOLEARN_DTYPE_DATETIME_NS); "
            + "got dtype " + String(dtype))
    var rows = view.rows
    var cols = view.cols if view.cols > 0 else 0
    var n = rows * cols
    var datetime = dtype == MEMBER_DATETIME_NS
    var column_major = (view.dtype & _COLUMN_MAJOR) != 0 and rows > 1 and cols > 1
    var dense = view.offset == 0 and (view.stride == cols or rows <= 1) and not column_major
    if n == 0:
        return ProphetTimes(0, 0, datetime)
    if dense and (dtype == MEMBER_F64 or datetime):
        return ProphetTimes(view.data, n, datetime)
    if datetime:
        ticks = List[Int64](length=n, fill=0)
        _convert_times(view, dtype, item, column_major, n, True, days, ticks)
        return ProphetTimes(Int(ticks.unsafe_ptr()), n, True)
    days = List[Float64](length=n, fill=0.0)
    _convert_times(view, dtype, item, column_major, n, False, days, ticks)
    return ProphetTimes(Int(days.unsafe_ptr()), n, False)


# ---------------------------------------------------------------- the holiday keyword


def _holidays(call: _CallP, rows: Int, mut held: List[Float32]) raises -> Int:
    """The holidays keyword of fit / predict (option words [0] given, [1] its element count, the elements after the
    call's words): Python's `prophet_contiguous(holidays, float32).reshape(rows, -1)` (bindings/
    xseq_prophet_native_door.mojo:235, :298) into `held` (rows x columns float32, the core's one float64 -> float32
    cast and its overflow refusal). Answers the column count; -1 when holidays is None or not given (no keyword)."""
    var count_words = _options(call)
    if count_words < 2 or _option(call, 0) == 0.0:
        return -1
    var count = Int(_option(call, 1))
    if count < 0:
        # a TEXT value (its bytes packed with a negative count): Python's float() of a str element
        raise Error("ValueError: could not convert string to float: the holidays are numbers")
    var first = _CALL_WORDS
    if first + count > count_words:
        raise Error("mojolearn: internal error (please report it): the holidays keyword's " + String(count) + " elements do not follow the call's words")
    if rows <= 0 or count % rows != 0:
        raise Error("ValueError: cannot reshape array of size " + String(count) + " into shape (" + String(rows)
            + ",newaxis)")
    var cols = count // rows
    held = List[Float32](length=max(count, 1), fill=0.0)
    if count > 0:
        _ = admitted_cast_f32(call[].params + first * 8, cols * 8, 8, rows, cols, 8, CAST_KIND_FLOAT,
                              _F32P(unsafe_from_address=Int(held.unsafe_ptr())))
    return cols


def _given_count(call: _CallP, flag: Int) -> Int:
    """The element count of the list keyword whose given flag is option word `flag`, its count the next; 0 not given."""
    if _options(call) < _CALL_WORDS or _option(call, flag) == 0.0:
        return 0
    return max(Int(_option(call, flag + 1)), 0)


def _per_time(call: _CallP, flag: Int, name: String, rows: Int, mut held: List[Float32]) raises -> Bool:
    """The keyword `cap` or `floor` (option words `flag` given, `flag` + 1 its count) as one float32 per time in
    `held`: a value for each of the `rows` times, or one for all; 0 at every time when it is not given (Prophet's
    default floor). Answers whether it was given. Once per fit or predict of a logistic model."""
    held = List[Float32](length=max(rows, 1), fill=0.0)
    if _options(call) < _CALL_WORDS or _option(call, flag) == 0.0:
        return False
    var count = Int(_option(call, flag + 1))
    if count < 0:
        raise Error("ValueError: could not convert string to float: " + name + " takes numbers")
    if count != rows and count != 1:
        raise Error("ValueError: ProphetForecaster: " + name + " takes one value, or one for each of the "
            + String(rows) + " times; got " + String(count))
    # the elements follow the call's words in the keywords' order: holidays, cap, floor
    var first = _CALL_WORDS
    for before in range(0, flag, 2):  # small-loop(the keywords before this one)
        first += _given_count(call, before)
    if first + count > _options(call):
        raise Error("mojolearn: internal error (please report it): the " + name + " keyword's elements do not follow the call's words")
    for i in range(rows):  # native input marshaling: one value per time
        held[i] = Float32(_option(call, first + (i if count == rows else 0)))
    return True


def _trend_columns(call: _CallP, growth: Int, rows: Int, mut cap: List[Float32], mut floor: List[Float32]
                   ) raises -> Bool:
    """`cap` and `floor` at the call's times, with Prophet's refusals; only a logistic trend reads them, and another
    refuses them. Answers whether a floor was given."""
    if growth != PROPHET_GROWTH_LOGISTIC:
        if _options(call) >= _CALL_WORDS and (_option(call, _O_CAP) != 0.0 or _option(call, _O_FLOOR) != 0.0):
            raise Error("ValueError: ProphetForecaster: cap and floor are read with growth='logistic' only")
        return False
    var given_cap = _per_time(call, _O_CAP, String("cap"), rows, cap)
    var given_floor = _per_time(call, _O_FLOOR, String("floor"), rows, floor)
    prophet_run_capacity(given_cap, cap, floor)
    return given_floor


# ---------------------------------------------------------------- fit


def _auto(words: List[Float64], at: Int, seasons: List[ProphetSeason], name: String) raises -> ProphetAuto:
    """The door's `_auto_setting` (bindings/xseq_prophet_native_door.mojo:120-134) from the schema's two words, in its
    order: a seasonality the model already has is never read (False, as the door answers :126-127); then 'auto',
    True, False or int(arg) (the union's forms: code 0 'auto'; 4 a bool, the order word 1 True / 0 False; 3 a number,
    the order word its int(); 6 None, whose int() is refused here in Python's words, :134). Once per fit."""
    for i in range(len(seasons)):  # driver-loop: over the model's seasonalities (a name already present is not read)
        if seasons[i].name == name:
            return ProphetAuto(PROPHET_AUTO_OFF, 0)
    var code = Int(words[at])
    var order = Int(words[at + 1])
    if code == _SET_NONE:
        raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'")
    if code == _SET_AUTO:
        return ProphetAuto(PROPHET_AUTO_AUTO, 0)
    if code == _SET_BOOL:
        return ProphetAuto(PROPHET_AUTO_ON if order != 0 else PROPHET_AUTO_OFF, 0)
    return ProphetAuto(PROPHET_AUTO_ORDER, order)


def _user_changepoints(words: List[Float64], mut days: List[Float64], mut ticks: List[Int64]) -> ProphetTimes:
    """The constructor's changepoints (the door's `_times(changepoints)`): the elements after the 18 words, float64
    days read in place, or (word `_W_CP_DATETIME`) datetime64 nanoseconds: the words hold Float64(ns) (a datetime of
    today is above 2^53 ns, so that word is ns ROUNDED to float64, not ns itself); the RUN's day conversion is
    `Float64(ns) / 86400e9` (sequence/prophet_prep.mojo:98), whose first step is that same rounding, and Int64 of the
    rounded word is exact, so Float64(Int64(word)) / 86400e9 gives the days Python's int64 nanoseconds give (same
    bits). (audit-p3-n-prophet: the lane's note called the float64 word exact.)"""
    var count = Int(words[_W_CP_COUNT])
    if count <= 0:
        return ProphetTimes(0, 0, False)
    if words[_W_CP_DATETIME] != 0.0:
        ticks = List[Int64](length=count, fill=0)
        for i in range(count):  # driver-loop: over the user changepoints (model structure, a handful)
            ticks[i] = Int64(words[_WORDS + i])
        return ProphetTimes(Int(ticks.unsafe_ptr()), count, True)
    return ProphetTimes(Int(words.unsafe_ptr()) + _WORDS * 8, count, False)


def _series(call: _CallP, mut held: List[Float32]) raises -> Int:
    """y as the fit reads it: float32 series x observations, dense on the host. The core cast a float64 y (the
    door's `prophet_contiguous(y, False)` body); an int32 / int64 / uint8 y the core passed uncast is cast here by
    the same body (Python's int -> float32). Answers its address."""
    var y = call[].y
    if not y.given():
        raise Error("TypeError: ProphetForecaster.fit() missing 1 required positional argument: 'y'")
    if y.data < 0:  # (lane w1180: float32 series x observations in a slot, by its word)
        return y.data
    if y.home != MEMBER_HOME_HOST:
        raise Error("TypeError: a ProphetForecaster member reads y as a host view")
    if y.dtype == MEMBER_F32 and y.offset == 0 and (y.stride == y.cols or y.rows <= 1):
        return y.data
    var kind = -1
    var item = 0
    if y.dtype == MEMBER_I32:
        kind = CAST_KIND_SIGNED
        item = 4
    elif y.dtype == MEMBER_I64:
        kind = CAST_KIND_SIGNED
        item = 8
    elif y.dtype == MEMBER_U8:
        kind = CAST_KIND_UNSIGNED
        item = 1
    elif y.dtype == MEMBER_F32:
        kind = CAST_KIND_FLOAT
        item = 4
    # lane old-python-core r2 F9: a complex64 / complex128 y (passed through uncast by the core) is read as its real
    # part, the pair's first word, element after element (`element` the pair's bytes), as the old door's numpy cast
    # (bindings/prophet_buffers_pyapi_door.mojo:202-207); the core raises its ComplexWarning after the fit
    var element = item
    if y.dtype == MEMBER_C64:
        kind = CAST_KIND_FLOAT
        item = 4
        element = 8
    elif y.dtype == MEMBER_C128:
        kind = CAST_KIND_FLOAT
        item = 8
        element = 16
    if kind < 0:
        raise Error("TypeError: a ProphetForecaster member reads y as float32, float64, int32, int64, uint8, complex64 "
            + "or complex128 values")
    held = List[Float32](length=max(y.rows * y.cols, 1), fill=0.0)
    var first = y.data + y.offset * y.stride * element
    _ = admitted_cast_f32(first, y.stride * element, element, y.rows, y.cols, item, kind,
                          _F32P(unsafe_from_address=Int(held.unsafe_ptr())))
    return Int(held.unsafe_ptr())


def _prepared(call: _CallP, fit_input: ProphetFitInput) raises -> ProphetFitPlan:
    """The typed preparation of a fit, made where its times lie. One compare for times on the host."""
    if fit_input.t.src < 0:
        return prophet_run_prepare_fit_there(call[].route, fit_input)
    return prophet_run_prepare_fit(call[].route.entry, fit_input)


def _fit(slot: _SlotP, call: _CallP) raises:
    """fit(t, y, holidays=None) (bindings/xseq_prophet_native_door.mojo `prophet_fit`, in its order): the time column,
    y, the typed preparation (days, rank, lengths, finite y, automatic seasonalities, features, changepoints), the
    holiday columns, the MAP fit; then the staged publication (a refused or failed fit keeps the previous state)."""
    if call[].fit_output != 0:
        member_unsupported(String(_CLASS), call[].fit_output)
    _whole(call, _CLASS)
    if call[].weights.rows > 0:
        raise Error("TypeError: ProphetForecaster.fit() got an unexpected keyword argument 'sample_weight'")
    ref words = slot[].words
    var t_days = List[Float64]()
    var t_ticks = List[Int64]()
    var t = _times(call[].x, String("fit"), t_days, t_ticks)
    var y_held = List[Float32]()
    var y = _series(call, y_held)
    var batch = call[].y.rows
    var n = call[].y.cols
    var finite = True
    if n >= 2 and n == t.n and y < 0:
        finite = member_handoff_finite(call[].route, member_word_view(y, batch, n))  # (the same verdict, made there)
    elif n >= 2 and n == t.n:
        # the door's `forecast_finite` verdict (every float32 word finite), across the host's cores
        finite = host_all_finite_f32(_F32P(unsafe_from_address=y), batch * n)
    var has_cp = words[_W_CP_GIVEN] != 0.0
    var cp_days = List[Float64]()
    var cp_ticks = List[Int64]()
    var cp = ProphetTimes(0, 0, False)
    var changepoint_range = 0.0
    var n_changepoints = 0
    if has_cp:
        cp = _user_changepoints(words, cp_days, cp_ticks)
    else:
        changepoint_range = words[_W_CHANGEPOINT_RANGE]
        n_changepoints = Int(words[_W_N_CHANGEPOINTS])
    var seasonality_prior = words[_W_SEASONALITY_PRIOR]
    # the settings in the door's order (yearly, weekly, daily: :208-210), each read only when its name is new
    var yearly = _auto(words, _W_YEARLY, slot[].seasons, String("yearly"))
    var weekly = _auto(words, _W_WEEKLY, slot[].seasons, String("weekly"))
    var daily = _auto(words, _W_DAILY, slot[].seasons, String("daily"))
    var fit_input = ProphetFitInput(
        t.copy(), n, finite, slot[].seasons.copy(), yearly^, weekly^, daily^, seasonality_prior, has_cp, cp.copy(),
        changepoint_range, n_changepoints)
    var there = t.src < 0  # (lane w1180: the times lie in a slot; what the fit makes is then left in slots too)
    var plan = _prepared(call, fit_input)
    # the holiday columns after the preparation (the door's order, :233-236): none is an N x 1 zero placeholder
    var h_held = List[Float32]()
    var nh = _holidays(call, n, h_held)
    if nh < 0:
        nh = 0
        h_held = List[Float32](length=max(n, 1), fill=0.0)
    var k = prophet_run_prior_count(plan, nh)
    var p = prophet_run_parameter_count(plan.s, k)
    var params = StoredAnswer(call[].route, there, batch, p)
    var info = StoredAnswer(call[].route, there, batch, 4)
    var multiplicative = words[_W_MODE] != 0.0
    var holidays_prior = words[_W_HOLIDAYS_PRIOR] if nh > 0 else 0.0
    var growth = Int(words[_W_GROWTH])
    var cap = List[Float32]()
    var low = List[Float32]()
    var floored = _trend_columns(call, growth, n, cap, low)
    prophet_run_fit_plan(call[].route.entry, plan, y, batch, Int(h_held.unsafe_ptr()), nh, holidays_prior,
                         params.address(), info.address(), multiplicative, Int(words[_W_MAX_ITER]),
                         words[_W_CHANGEPOINT_PRIOR], growth, Int(cap.unsafe_ptr()), Int(low.unsafe_ptr()))
    var changepoints = StoredAnswer()
    if len(plan.there) > 2:
        changepoints.there.append(plan.there[2].copy())
    else:
        changepoints.words = List[Float32](length=max(plan.s, 1), fill=0.0)
        prophet_run_copy_changepoints(plan, changepoints.address())
    # objective_ / n_iter_ are info_'s columns 1 / 2, served at their export (audit-p3-n-prophet: a per-series host
    # loop here copied them at every fit, for callers who never read them)
    # PUBLICATION (the door's `_commit`): the automatic seasonalities this fit added join the table (the RUN never
    # adds a name the table has), with the model's seasonality_prior_scale; then the fitted state. A trend_ of an
    # earlier predict stays, as Python's fields keep it.
    for i in range(len(plan.seasons) - plan.n_added, len(plan.seasons)):  # driver-loop: over the automatic seasonality additions (at most three)
        slot[].seasons.append(ProphetSeason(plan.seasons[i].name, plan.seasons[i].period, plan.seasons[i].fourier_order,
                                            seasonality_prior))
    slot[].fitted = True
    slot[].floored = floored
    slot[].batch = batch
    slot[].n = n
    slot[].s = plan.s
    slot[].k = k
    slot[].nh = nh
    slot[].start = plan.start
    slot[].t_scale = plan.t_scale
    slot[].params = params^
    slot[].info = info^
    slot[].changepoints = changepoints^
    _ = len(t_days)  # the converted time columns and the cast y / holidays are read through addresses above: named
    _ = len(t_ticks)  # again past the RUN calls
    _ = len(cp_days)
    _ = len(cp_ticks)
    _ = len(y_held)
    _ = len(h_held)
    _ = len(cap)
    _ = len(low)


# ---------------------------------------------------------------- predict


def _predict(slot: _SlotP, call: _CallP) raises:
    """predict(t, holidays=None) (bindings/xseq_prophet_native_door.mojo `prophet_predict`, in its order): the fitted
    guard, the time column, the holiday columns when the model has some, the typed predict plan over the CURRENT
    seasonality table (an add_seasonality after the fit is refused by the RUN's schema check, as Python's), the
    forecast into dst (series x times, Python's (batch, n_times); one series: any vector of the m values) and trend_
    (published at the end)."""
    _whole(call, _CLASS)
    if not slot[].fitted:
        raise Error(_not_fitted())
    var t_days = List[Float64]()
    var t_ticks = List[Int64]()
    var times = _times(call[].x, String("predict"), t_days, t_ticks)
    var m = times.n
    var nh = slot[].nh
    var h_held = List[Float32]()
    var holiday_cols = 0
    if nh != 0:
        var given = _options(call) >= 2 and _option(call, 0) != 0.0
        prophet_run_check_holidays_given(nh, given)
        holiday_cols = _holidays(call, m, h_held)
    var ns = len(slot[].seasons)
    var periods = List[Float64](capacity=ns)
    var order_values = List[Float64](capacity=ns)
    var orders = List[Int](capacity=ns)
    for i in range(ns):  # driver-loop: over the seasonalities (period and Fourier order each)
        periods.append(slot[].seasons[i].period)
        order_values.append(Float64(slot[].seasons[i].fourier_order))
        orders.append(slot[].seasons[i].fourier_order)
    var batch = slot[].batch
    var plan = ProphetPredictPlan(
        periods^, order_values^, orders^, slot[].start, slot[].t_scale, nh, slot[].k, slot[].words[_W_MODE] != 0.0,
        slot[].params.address(), batch, prophet_run_parameter_count(slot[].s, slot[].k),
        slot[].info.address(), batch, 4, slot[].changepoints.address(), slot[].s)
    # dst: series x times float32, Python's (batch_size, n_times) row-major (one series: a vector of m), on the host or
    # (lane w1180) a slot's word
    ref d = call[].dst
    var host = d.home == MEMBER_HOME_HOST and d.dtype == MEMBER_F32 and d.offset == 0
    var dense = d.stride == d.cols or d.rows <= 1
    var exact = d.rows == batch and d.cols == m
    var vector = batch == 1 and (d.rows == 1 or d.cols == 1) and d.rows * d.cols == m
    if not host or not dense or not (exact or vector) or (m * batch > 0 and d.data == 0):
        raise Error("ValueError: ProphetForecaster.predict writes " + String(batch) + " x " + String(m)
            + " float32 values (series x times); the output buffer is " + String(d.rows) + " x " + String(d.cols))
    # (trend_ lies where the forecast does; one word at least, for a t of no times)
    var trend = StoredAnswer(call[].route, d.data < 0, batch, max(m, 1))
    var request = ProphetPredictInput(times.copy(), Int(h_held.unsafe_ptr()) if nh != 0 else 0, holiday_cols, d.data,
                                      trend.address())
    var growth = Int(slot[].words[_W_GROWTH])
    var cap = List[Float32]()
    var low = List[Float32]()
    var floored = _trend_columns(call, growth, m, cap, low)
    if floored != slot[].floored:
        if floored:
            raise Error("ValueError: ProphetForecaster: the model was fitted without a floor")
        raise Error("ValueError: Expected column \"floor\".")
    prophet_run_predict_setup(call[].route.entry, plan, request, growth, Int(cap.unsafe_ptr()), Int(low.unsafe_ptr()))
    # PUBLICATION: trend_ of this predict (Python's layout, series x times)
    slot[].predicted = True
    slot[].trend = trend^
    slot[].trend_batch = batch
    slot[].trend_m = m
    _ = len(t_days)  # read through addresses above: named again past the RUN call
    _ = len(t_ticks)
    _ = len(h_held)
    _ = len(cap)
    _ = len(low)


# ---------------------------------------------------------------- features, objective_gradient (lane w1116)
# What a gradient through the fit reads and no attribute held: the columns the seasonal and holiday coefficients
# multiply, as numbers, at times the caller gives (the fit keeps neither its times nor its y), and the gradient of the
# fit's objective at params_ on data the caller gives. The changepoint deltas are params_' columns 2 .. 2 + s as the
# fit left them: its L-BFGS takes the Laplace prior's subgradient and ends at no exact zero, so no delta is held. A
# fit or a predict runs none of this.


def _fitted_plan(slot: _SlotP) -> ProphetPredictPlan:
    """The typed plan of the fitted state over the CURRENT seasonality table, as `_predict` makes it."""
    var ns = len(slot[].seasons)
    var periods = List[Float64](capacity=ns)
    var order_values = List[Float64](capacity=ns)
    var orders = List[Int](capacity=ns)
    for i in range(ns):  # driver-loop: over the seasonalities (period and Fourier order each)
        periods.append(slot[].seasons[i].period)
        order_values.append(Float64(slot[].seasons[i].fourier_order))
        orders.append(slot[].seasons[i].fourier_order)
    var batch = slot[].batch
    return ProphetPredictPlan(
        periods^, order_values^, orders^, slot[].start, slot[].t_scale, slot[].nh, slot[].k,
        slot[].words[_W_MODE] != 0.0, slot[].params.address(), batch,
        prophet_run_parameter_count(slot[].s, slot[].k), slot[].info.address(), batch, 4,
        slot[].changepoints.address(), slot[].s)


def _features(slot: _SlotP, call: _CallP) raises:
    """features(t, holidays=None): the model's feature columns at the times t, float32 (n_times, K): for each
    seasonality in the model's order the pairs sin, cos of 2 pi j phase (j = 1 .. its Fourier order), then the holiday
    columns given. The numbers the fit and predict multiply params_' last K columns by (tsa/xseq_prophet_run.mojo
    `prophet_run_design`, on the state's route). Kept as the RESULT block until the state's next features or
    objective_gradient call, or its free."""
    _whole(call, _CLASS)
    if not slot[].fitted:
        raise Error(_not_fitted())
    var t_days = List[Float64]()
    var t_ticks = List[Int64]()
    var times = _times(call[].x, String("features"), t_days, t_ticks)
    var m = times.n
    var nh = slot[].nh
    var h_held = List[Float32]()
    var holiday_cols = 0
    if nh != 0:
        var given = _options(call) >= 2 and _option(call, 0) != 0.0
        prophet_run_check_holidays_given(nh, given)
        holiday_cols = _holidays(call, m, h_held)
    var k = slot[].k
    var plan = _fitted_plan(slot)
    var scaled = List[Float32](length=max(m, 1), fill=0.0)
    var design = List[Float32](length=max(m * k, 1), fill=0.0)
    prophet_run_design(call[].route.entry, plan, times.copy(), Int(h_held.unsafe_ptr()) if nh != 0 else 0,
                       holiday_cols, Int(scaled.unsafe_ptr()), Int(design.unsafe_ptr()))
    _ = len(t_days)  # read through addresses above: named again past the RUN call
    _ = len(t_ticks)
    _ = len(h_held)
    _ = len(scaled)
    slot[].made = design^
    slot[].made_block = _B_FEATURES
    slot[].made_rows = m
    slot[].made_cols = k


def _objective_gradient(slot: _SlotP, call: _CallP) raises:
    """objective_gradient(t, y, holidays=None, cap=None, floor=None): the gradient of the fit's objective (minus the
    log posterior the fit minimises, on y scaled by the fit's y_scale_) at params_, float32 (n_series, 3 + s + K) in
    params_' order, on the data given: with the fit's own t, y and columns it says how far the fit stopped from a
    stationary point (tsa/xseq_prophet_run.mojo `prophet_run_slope`, on the state's route; the Laplace prior's term is
    the fit's subgradient). Kept as the RESULT block until the state's next features or objective_gradient call, or its
    free."""
    _whole(call, _CLASS)
    if not slot[].fitted:
        raise Error(_not_fitted())
    ref words = slot[].words
    var t_days = List[Float64]()
    var t_ticks = List[Int64]()
    var times = _times(call[].x, String("objective_gradient"), t_days, t_ticks)
    var y_held = List[Float32]()
    var y = _series(call, y_held)
    var batch = call[].y.rows
    var n = call[].y.cols
    if batch != slot[].batch:
        raise Error("ValueError: " + String(_P) + "objective_gradient takes the " + String(slot[].batch)
            + " series of the fit; got " + String(batch))
    if n != times.n or n < 2:
        raise Error("ValueError: " + String(_P) + "y and t lengths differ, or fewer than 2 points")
    if not host_all_finite_f32(_F32P(unsafe_from_address=y), batch * n):
        raise Error("ValueError: " + String(_P) + "y must be finite")
    var nh = slot[].nh
    var h_held = List[Float32]()
    var holiday_cols = 0
    if nh != 0:
        var given = _options(call) >= 2 and _option(call, 0) != 0.0
        prophet_run_check_holidays_given(nh, given)
        holiday_cols = _holidays(call, n, h_held)
    var growth = Int(words[_W_GROWTH])
    var cap = List[Float32]()
    var low = List[Float32]()
    var floored = _trend_columns(call, growth, n, cap, low)
    if floored != slot[].floored:
        if floored:
            raise Error("ValueError: ProphetForecaster: the model was fitted without a floor")
        raise Error("ValueError: Expected column \"floor\".")
    # the prior scale of every coefficient, as the fit rounds them (tsa/xseq_prophet_run.mojo `prophet_run_fit_plan`)
    var priors = List[Float32]()
    for i in range(len(slot[].seasons)):  # driver-loop: over the seasonalities
        for _ in range(2 * slot[].seasons[i].fourier_order):  # driver-loop: over one seasonality's Fourier parameters (model structure)
            priors.append(Float32(slot[].seasons[i].prior_scale))
    for _ in range(nh):  # driver-loop: over the holiday columns (model structure)
        priors.append(Float32(words[_W_HOLIDAYS_PRIOR]))
    if len(priors) == 0:
        priors.append(Float32(1.0))
    var plan = _fitted_plan(slot)
    var p = prophet_run_parameter_count(slot[].s, slot[].k)
    var gradient = List[Float32](length=max(batch * p, 1), fill=0.0)
    prophet_run_slope(call[].route.entry, plan, priors, times.copy(), y, Int(h_held.unsafe_ptr()) if nh != 0 else 0,
                      holiday_cols, words[_W_CHANGEPOINT_PRIOR], Int(gradient.unsafe_ptr()), growth,
                      Int(cap.unsafe_ptr()), Int(low.unsafe_ptr()))
    _ = len(t_days)  # read through addresses above: named again past the RUN call
    _ = len(t_ticks)
    _ = len(y_held)
    _ = len(h_held)
    _ = len(cap)
    _ = len(low)
    slot[].made = gradient^
    slot[].made_block = _B_GRADIENT
    slot[].made_rows = batch
    slot[].made_cols = p


# ---------------------------------------------------------------- add_seasonality


def _name(call: _CallP) raises -> String:
    """add_seasonality's name from its option words (module note): a TEXT (negative count) as its UTF-8 bytes; numbers
    are the door's refusal (bindings/prophet_lifecycle_pyapi_pack.mojo:100-101)."""
    var count_words = _options(call)
    var count = Int(_option(call, 4)) if count_words > 4 else 0
    if count >= 0 or count_words < 5:
        raise Error("TypeError: seasonality name requires a native string")
    var length = -count
    var first = count_words - length
    if first < 5:
        raise Error("mojolearn: internal error (please report it): add_seasonality's name bytes do not follow its five words")
    var raw = List[UInt8](length=max(length, 1), fill=0)
    for i in range(length):  # small-loop(the bytes of one name, once per call)
        raw[i] = UInt8(Int(_option(call, first + i)))
    if length == 0:
        return String("")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(raw.unsafe_ptr())),
                     length=length)
    var name = String(from_utf8=bytes)
    _ = len(raw)  # read through the span above: named again past the copy
    return name^


def _add_seasonality(slot: _SlotP, call: _CallP) raises:
    """add_seasonality(name, period, fourier_order, prior_scale=None) (bindings/prophet_lifecycle_pyapi_pack.mojo
    `prophet_add_seasonality`, in its order after the schema's kind checks): the name a str; int(fourier_order) and
    float(period) (the schema's truncation and reading); `fourier_order < 1 or period <= 0` refused; the prior scale
    None -> the model's seasonality_prior_scale; the record replaces one of the same name IN PLACE (a dict keeps a
    key's position) or joins the end. Before or after a fit (after: the next predict refuses the changed schema, as
    Python's). Returns nothing (Python returns the estimator)."""
    if _options(call) < 4:
        raise Error("TypeError: ProphetForecaster.add_seasonality() missing 3 required positional arguments: 'name', "
            + "'period', and 'fourier_order'")
    var name = _name(call)
    var order = Int(_option(call, 1))
    var period = _option(call, 0)
    if order < 1 or period <= 0.0:
        raise Error("ValueError: add_seasonality: period > 0 and fourier_order >= 1")
    var prior = _option(call, 3) if _option(call, 2) != 0.0 else slot[].words[_W_SEASONALITY_PRIOR]
    var record = ProphetSeason(name, period, order, prior)
    for i in range(len(slot[].seasons)):  # driver-loop: over the model's seasonalities (a name already present is replaced)
        if slot[].seasons[i].name == name:
            slot[].seasons[i] = record.copy()
            return
    slot[].seasons.append(record^)


# ---------------------------------------------------------------- export


def _scalars(slot: _SlotP):
    # word 8: the `seasonalities` list's items, a name and its values per seasonality (Python's dict items)
    slot[].scalars = [Float64(FX_KIND_PROPHET), Float64(slot[].batch), Float64(slot[].n), Float64(slot[].s),
                      Float64(slot[].k), Float64(slot[].nh), slot[].start, slot[].t_scale,
                      Float64(2 * len(slot[].seasons)), Float64(slot[].trend_m), 0.0 if slot[].fitted else 1.0,
                      1.0 if slot[].floored else 0.0]


def _attribute_name(block: Int) -> String:
    if block == _B_INFO:
        return "info_"
    if block == _B_CHANGEPOINTS:
        return "changepoints_t_"
    if block == _B_PARAMS:
        return "params_"
    if block == _B_OBJECTIVE:
        return "objective_"
    if block == _B_N_ITER:
        return "n_iter_"
    if block == _B_TREND:
        return "trend_"
    return ""


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one block (module note FITTED BLOCKS), valid until this state's next operation. The state never
    borrows a fit buffer, so MEMBER_EXPORT_OWN has nothing to copy."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        if not slot[].fitted:
            raise Error(_not_fitted())
        return
    var block = call[].block
    var walked = 2
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        # lane w19-core: THE STATE WALK (`_walk`; was scalars and info_ only, with no import: the C smoke's restore
        # check skipped the class), read back by `_import`
        var names = _walk(slot)
        block = walk_name(names, block, String(_CLASS))
        walked = len(names)
    var b = slot[].batch
    if block == MEMBER_BLOCK_SCALARS:
        _scalars(slot)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _B_FEATURES or block == _B_GRADIENT:
        # lane w1116: the RESULT of the last features / objective_gradient call (one compare pair on a seasonality read)
        if slot[].made_block != block:
            raise Error(_no_attribute(String("features") if block == _B_FEATURES else String("objective_gradient")))
        call[].dst = MemberMatrix(Int(slot[].made.unsafe_ptr()), slot[].made_rows, slot[].made_cols)
    elif block >= _B_SEASON:
        # item `item` of the `seasonalities` list (Python's dict as its items, in its order), before or after a fit:
        # an even item is seasonality i's NAME (TEXT: its UTF-8 bytes and a NUL), an odd one its three values
        var item = block - _B_SEASON
        var i = item // 2
        if i >= len(slot[].seasons):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member has " + String(len(slot[].seasons))
                + " seasonalities, not " + String(i + 1))
        if item % 2 == 0:
            var bytes = slot[].seasons[i].name.as_bytes()
            slot[].name_bytes = List[UInt8](capacity=len(bytes) + 1)
            for ci in range(len(bytes)):  # small-loop(the bytes of one seasonality name, once per export)
                slot[].name_bytes.append(bytes[ci])  # (care-series: was `b`, the batch's name above)
            slot[].name_bytes.append(UInt8(0))
            call[].dst = MemberMatrix(Int(slot[].name_bytes.unsafe_ptr()), 1, len(slot[].name_bytes),
                                      SCHEMA_DTYPE_TEXT)
        else:
            slot[].record = [slot[].seasons[i].period, Float64(slot[].seasons[i].fourier_order),
                             slot[].seasons[i].prior_scale]
            call[].dst = MemberMatrix(Int(slot[].record.unsafe_ptr()), 1, 3, MEMBER_F64)
    elif _attribute_name(block).byte_length() == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member has no fitted block " + String(block))
    elif block == _B_TREND:
        if not slot[].predicted:
            raise Error(_no_attribute("trend_"))
        call[].dst = MemberMatrix(slot[].trend.host(), slot[].trend_batch, slot[].trend_m)
    elif not slot[].fitted:
        raise Error(_no_attribute(_attribute_name(block)))
    elif block == _B_INFO:
        call[].dst = MemberMatrix(slot[].info.host(), b, 4)
    elif block == _B_CHANGEPOINTS:
        call[].dst = MemberMatrix(slot[].changepoints.host(), slot[].s, 1)
    elif block == _B_PARAMS:
        call[].dst = MemberMatrix(slot[].params.host(), b,
                                  prophet_run_parameter_count(slot[].s, slot[].k))
    elif block == _B_OBJECTIVE:
        # info_[:, 1], a strided view (Python's own `info_out[:, 1]` view: no copy)
        var column = MemberMatrix(slot[].info.host() + 4, b, 1)
        column.stride = 4
        call[].dst = column
    else:
        # n_iter_: int64 of info_[:, 2] (the door's `xseq_column_i64`), made here, once per export of it
        slot[].n_iter = List[Int64](length=max(b, 1), fill=0)
        _ = slot[].info.host()
        for r in range(b):  # native result publication: one word per series, paid only by a reader of n_iter_
            slot[].n_iter[r] = Int64(slot[].info.words[r * 4 + 2])
        call[].dst = MemberMatrix(Int(slot[].n_iter.unsafe_ptr()), b, 1, MEMBER_I64)
    call[].block = block
    call[].out_cols = walked


def _walk(slot: _SlotP) -> List[Int]:
    """THE STATE WALK (lane w19-core; core/member_walk.mojo): SCALARS (the fit's shape, start_, t_scale_, the
    seasonality item count, word 10 unfitted), then, fitted, info_, changepoints_t_ and params_; every seasonality's
    name and values in the model's order (the table a predict reads, add_seasonality's records included); trend_ last
    when a predict made it. Once per walk index of a save (a handful of words)."""
    var names: List[Int] = [MEMBER_BLOCK_SCALARS]
    if slot[].fitted:
        names.append(_B_INFO)
        names.append(_B_CHANGEPOINTS)
        names.append(_B_PARAMS)
    for i in range(len(slot[].seasons)):  # driver-loop: over the model's seasonalities (two items each)
        names.append(_B_SEASON + 2 * i)
        names.append(_B_SEASON + 2 * i + 1)
    if slot[].predicted:
        names.append(_B_TREND)
    return names^


@always_inline
def _one_at_least(var values: List[Float32]) -> List[Float32]:
    """`values`, or one zero word for an empty block: the fit's own form (`max(..., 1)` words), so a RUN handed its
    address reads a real word."""
    if len(values) == 0:
        return List[Float32](length=1, fill=0.0)
    return values^


def _import(slot: _SlotP, call: _CallP) raises:
    """THE STATE WALK read back (lane w19-core; was refused "not imported from blocks yet (owed: lane S1)"): each
    block by the name `_export` answered, SCALARS first (a new state: the earlier fit, table and trend_ go); a
    seasonality's name item makes its record, its values item fills it; MEMBER_IMPORT_DONE checks the fitted blocks
    against the scalars' shape and marks the state fitted as its saved word 10 says. No RUN. One copy per block."""
    var block = call[].block
    var x = call[].x
    if block == MEMBER_BLOCK_SCALARS:
        var w = walk_take_f64(x, String(_CLASS), "scalars", _SCALAR_WORDS)
        if len(w) != _SCALAR_WORDS or Int(w[0]) != FX_KIND_PROPHET:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the ProphetForecaster state's scalars block is " + String(_SCALAR_WORDS)
                + " dense host float64 values, word 0 kind " + String(FX_KIND_PROPHET))
        slot[].fitted = False
        slot[].predicted = False
        slot[].seasons = List[ProphetSeason]()
        slot[].params = StoredAnswer()
        slot[].info = StoredAnswer()
        slot[].changepoints = StoredAnswer()
        slot[].trend = StoredAnswer()
        slot[].trend_batch = 0
        slot[].trend_m = 0
        slot[].batch = Int(w[1])
        slot[].n = Int(w[2])
        slot[].s = Int(w[3])
        slot[].k = Int(w[4])
        slot[].nh = Int(w[5])
        slot[].start = w[6]
        slot[].t_scale = w[7]
        slot[].floored = w[11] != 0.0
        slot[].scalars = w^
    elif len(slot[].scalars) != _SCALAR_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the ProphetForecaster state imports its scalars block first")
    elif block == _B_INFO:
        slot[].info.words = _one_at_least(walk_take_f32(x, String(_CLASS), "info_", slot[].batch * 4))
    elif block == _B_CHANGEPOINTS:
        slot[].changepoints.words = _one_at_least(walk_take_f32(x, String(_CLASS), "changepoints_t_", slot[].s))
    elif block == _B_PARAMS:
        slot[].params.words = _one_at_least(walk_take_f32(x, String(_CLASS), "params_",
                                                    slot[].batch * prophet_run_parameter_count(slot[].s, slot[].k)))
    elif block == _B_TREND:
        slot[].trend.words = _one_at_least(walk_take_f32(x, String(_CLASS), "trend_"))
        slot[].trend_batch = x.rows if x.rows > 0 else 0
        slot[].trend_m = x.cols if x.cols > 0 else 0
        slot[].predicted = True
    elif block >= _B_SEASON:
        var item = block - _B_SEASON
        var i = item // 2
        if item % 2 == 0:
            if i != len(slot[].seasons):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster state imports its seasonality items in order")
            slot[].seasons.append(ProphetSeason(walk_take_text(x, String(_CLASS), "seasonality name"), 0.0, 0, 0.0))
        else:
            if i != len(slot[].seasons) - 1:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster state imports a seasonality's values after its name")
            var values = walk_take_f64(x, String(_CLASS), "seasonality values", 3)
            if len(values) != 3:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster seasonality's values are (period, fourier_order, "
                    + "prior_scale)")
            slot[].seasons[i].period = values[0]
            slot[].seasons[i].fourier_order = Int(values[1])
            slot[].seasons[i].prior_scale = values[2]
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var b = slot[].batch
    var fitted = slot[].scalars[10] == 0.0
    if 2 * len(slot[].seasons) != Int(slot[].scalars[8]) or (fitted and (
            b < 1 or len(slot[].info.words) != max(b * 4, 1)
            or len(slot[].params.words) != max(b * prophet_run_parameter_count(slot[].s, slot[].k), 1)
            or len(slot[].changepoints.words) != max(slot[].s, 1))):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded ProphetForecaster state needs its scalars, info_, changepoints_t_, params_ "
            + "and every seasonality in the fit's sizes")
    slot[].fitted = fitted


def _outputs(call: _CallP, fitted_batch: Int) raises:
    """OUTPUTS: PREDICT writes float32 SERIES x TIMES (Python's (batch_size, n_times)): `call.dst.rows` the fitted
    series (1 before a fit) and out_cols the m time values of the coming call's t (its X: `call.x.rows` x
    `call.x.cols`, the sizing's rows and features; X's columns alone when the sizing gave no rows). The core takes the
    member's row count by SHARED NEED X6 of audit-p3-n-prophet-RESULT.md. Once per sizing call. (Lane GENFIX3: the
    core's RESULT sizing, `member_host_call_result`, asks with predict's option words, holidays: the size does not
    depend on them; MEMBER_FIT_OPTIONS is not part of the operation asked.)"""
    if (call[].flags & ~MEMBER_FIT_OPTIONS) != MEMBER_OP_PREDICT:
        member_unsupported(String(_CLASS), call[].flags)
    var cols = call[].x.cols if call[].x.cols > 0 else 0
    call[].classes = 0
    # care-series (Part 2 of sfix-geo's capi `_x_view`): a GIVEN empty t (non-NULL, 0 rows) now keeps its width; it
    # has 0 time values (out_cols 0, as when the C API dropped its width), never `cols`
    var empty_given = call[].x.rows <= 0 and call[].x.data != 0
    call[].out_cols = call[].x.rows * cols if (call[].x.rows > 0 or empty_given) else cols
    call[].dst.rows = fitted_batch if fitted_batch > 0 else 1
    call[].out_dtype = MEMBER_F32


def _capabilities() -> Int:
    # MEMBER_X_AS_GIVEN: X is the time column, read in the caller's dtype (float64 days, datetime64 nanoseconds):
    # the core does not cast it (SHARED NEED X1). MEMBER_CAN_IMPORT (lane w19-core): the state walk read back
    # (`_import`); no MEMBER_BORROWS_FIT: every fit copies what the state reads later.
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_MULTI_OUTPUT
            | MEMBER_CAN_FORECAST | MEMBER_X_AS_GIVEN)


# ---------------------------------------------------------------- NEW


def _new(call: _CallP) raises:
    """The NEW words (module note): the kind, the 18 words, then the changepoints' elements. The constructor's
    refusals (growth, seasonality_mode, the int() / float() readings, device, numeric_mode) are the schema's, in the
    door's words (bindings/prophet_lifecycle_pyapi_pack.mojo:60-91); the seasonality settings are read at fit (the
    union's value stage), as Python reads them; the seasonality table starts empty."""
    if not call[].params or call[].param_count < _WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member takes " + String(_WORDS) + " parameters and its "
            + "changepoints")
    var w = _F64P(unsafe_from_address=call[].params)
    if Int(w[unsafe_offset=0]) != FX_KIND_PROPHET:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member is FORECAST_X kind " + String(FX_KIND_PROPHET))
    var tail = Int(w[unsafe_offset=_W_CP_COUNT]) if w[unsafe_offset=_W_CP_GIVEN] != 0.0 else 0
    if tail < 0 or call[].param_count != _WORDS + tail:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member takes " + String(_WORDS) + " parameters and its "
            + String(tail) + " changepoints")
    var words = List[Float64](length=call[].param_count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=call[].param_count)
    if not (w[unsafe_offset=_W_CP_GIVEN] != 0.0):
        words[_W_CP_COUNT] = 0.0  # None: no changepoints (the count word holds the pack's none number)
    call[].state = _mint(words^)


def _prophet_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_RESULT_THERE | MEMBER_READS_TIMES
        # MEMBER_GIL_FREE (THE GIL RULE, as the FORECAST_X member; lane lock-device, 2026-12-09: was the DOOR bit,
        # "not traced"; now read): the glue entry is the sequence image forecast_seq reaches (its registries locked,
        # its contexts under the device-work lock) and the store has its lock. So its C calls take no process lock.
        var mask = _capabilities() | MEMBER_GIL_FREE
        if call[].state != 0 and member_handoff_route(call[].route):
            # (lane w1180) a fit reads its times and its series, and a predict its times, in slots, and the forecast is left
            # in one
            mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        return mask
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        _outputs(call, 0)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        var query = _query(call)
        if query == 0:
            _predict(slot, call)
        elif query == PROPHET_QUERY_ADD_SEASONALITY:
            _add_seasonality(slot, call)
        elif query == PROPHET_QUERY_FEATURES:
            _features(slot, call)
        elif query == PROPHET_QUERY_OBJECTIVE_GRADIENT:
            _objective_gradient(slot, call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster member answers PREDICT query "
                + String(PROPHET_QUERY_ADD_SEASONALITY) + " (add_seasonality), not " + String(query))
    elif operation == MEMBER_OP_OUTPUTS:
        _outputs(call, slot[].batch if slot[].fitted else 0)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)  # lane w19-core: the state walk read back
    else:
        member_unsupported(String(_CLASS), operation)
    return 0


def _days_lent(call: _CallP) raises -> MemberLeft:
    """The times of the hand-off view `call.x` as the operations read them, float64 days: the caller's slot where it holds
    those; else a slot this call owns, each float32 or int32 widened exactly on the device, which `call.x` then names."""
    var x = call[].x
    var made = MemberHandoff()
    if x.dtype == MEMBER_I32:
        made = member_y_floats(call[].route, x, True)
    elif x.dtype == MEMBER_F32:
        var lent = MemberHandoff()  # (the caller's slot: read here, never freed)
        lent.store = xp_store_ref(call[].route.mode, call[].route.vendor)
        lent.slot = x.data
        lent.rows = x.rows
        lent.cols = x.cols
        made = member_handoff_widened(call[].route, lent)
    if made.given():
        call[].x = made.view()
    return MemberLeft(made^)


def prophet_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of ProphetForecaster (FORECAST_X kind 8; schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallP(unsafe_from_address=address)
        # (lane w1180) times, a series and a forecast in slots stand in the call as their address words while the operation
        # runs; three compares for host words
        var given = call[].x
        var days = MemberLeft(MemberHandoff())
        if given.home == MEMBER_HOME_HANDOFF and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT):
            days = _days_lent(call)
        var handed = MemberHanded(call, operation, "ProphetForecaster", fits=True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            left.open_slot(call)  # (nothing for a host dst)
            word = _prophet_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
            call[].x = given
        _ = days.slot.given()  # read by the operation through the call's X
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
