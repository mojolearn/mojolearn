# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AUTOARIMA AS A MEMBER (family 58 `MEMBER_FAMILY_FORECAST_X`, kind 7; lane P3-N-AUTOARIMA, 2026-12-06): the entry
`autoarima_member_v2`, compiled into the C library and the Mojo API, over the one body tsa/auto_arima_search.mojo
(the search, fit and forecast the Python doors held). The route row (tsa/autoarima_rows.mojo, hooked into
tsa/forecast_x_rows.mojo by one line: RESULT "WIRING LINES") gives this entry for kind 7, with the ARIMA operations
entry of the column in `route.entry` (its ARIMA_HAS_* bits in `route.flags`) and the TSA operations entry (select_d)
in `route.second`. Its own store, so the FORECAST_X member of lane P3-N-FCST (sequence/forecast_x_member.mojo) is not
edited; a raw FORECAST_X state of kind 7 made without a kind reaches that member's NEW, which refuses the kind.

THE C FORMS (core/schema/forecast_x.json, the AutoARIMA entry in RESULT "WIRING LINES"):
  * the constructor's `endog` is an ARRAY parameter the core lends at every FIT and PARTIAL_FIT as `call.y`
    (core/member_host_door.mojo `_aux_lend`: series x observations, a vector one series).
  * `search(...)` is the PARTIAL_FIT operation (MEMBER_OP_PARTIAL_FIT; X-less), its keywords in the option words:
      [0] ic code (0 aic, 1 aicc, 2 bic), [1] maxiter, [2] s, [3] 1 when s is not None,
      then for D, d, p, q, P, Q, fit_intercept at 4, 7, 10, 13, 16, 19, 22 three words each: [form] (1 one value,
      2 a list, 3 "auto": fit_intercept only, 4 D only: a float / str / None / dict the door refuses when it reads
      D, i.e. with a season), [value] (form 1), [count] (form 2: its values follow the 28 words in the schema's
      parameter order, d, D, p, q, P, Q, fit_intercept, as the core appends them; the schema's count_tail);
      [25] trace (task T17: 1 keeps every candidate's criterion as trace_), [26] method (lane w782: 0 'auto' and 'ml',
      1 'css', 2 'css-ml'), [27] truncate (0 all);
    a call with no keywords takes Python's defaults (s=None, d=range(3), D=range(2), p=q=range(1, 4),
    P=Q=range(3), fit_intercept="auto", ic="aicc", maxiter=20). ic / test / method / h / truncate / maxiter / s are
    checked by the schema (their kind and value texts are the door's); the order options' rules are this body's.
  * `fit(h=1e-8, maxiter=1000, method="ml", truncate=0)` is the FIT operation (X-less): option words [0] maxiter,
    [1] method (lane w782: 0 'ml', 1 'css', 2 'css-ml') (h and truncate are the schema's refusals).
  * `predict(start=0, end=None, level=None)` is the plain PREDICT (X-less): option words [0] start, [1] end, [2] 1
    when end is not None; `forecast(nsteps, level=None)` is PREDICT with MEMBER_FAMILY_QUERY, `call.block` 1:
    option word [0] nsteps (required). `level` is the schema's refusal. dst is series x steps float32 (Python's
    (batch_size, steps)); a vector dst is taken in either orientation when one side is 1.
  The order of the door's refusals (bindings/tsa_public_native_door.mojo:356-364, autoarima_lifecycle_pyapi_door.mojo
  `autoarima_forecast`, tsa_autoarima_native_door.mojo `autoarima_fit`): predict before any fit is the public door's
  NotFittedError first; then steps >= 1; then "call fit() first" (a search after a fit drops the fitted models, as
  the door's search commits `_fitted` = [None, ...]).

FITTED BLOCKS (EXPORT by name; BY_INDEX 0 SCALARS, 1 d_, 2 order_, 3 ic_, 4 models, 5 the models' series, 6 the fitted
models: lane doors-data P8, the SAVE walk, which IMPORT reads back in that order: `_import`, no fit runs on a load):
  MEMBER_BLOCK_SCALARS float64 x 7: [kind 7, series, observations, models, searched (0 / 1), fitted (0 / 1), the
                       search's maxiter]
  FAMILY+1 d_       int64 series x 1        FAMILY+3 ic_     float64 series x 1
  FAMILY+2 order_   int64 series x 8        FAMILY+4 models  int64 models x 8 (p, d, q, P, D, Q, s, k per row; Python's
                                                              ((p, d, q), (P, D, Q, s), k) tuples; 0 rows before a search,
                                                              Python's [] at construction)
  d_ / order_ / ic_ before a search: "AttributeError: 'AutoARIMA' object has no attribute ..." (Python sets them in
  search). The chosen models' ARIMA states are this state's (one per model, tsa/forecast_member.mojo), freed by the
  next search or fit and by FREE; Python keeps them private (`_fitted`), so no attribute reads them.

THE STATE is OWNED here, in a process-wide store of fixed chunks (core/shared_slot.mojo, the FORECAST_X member's
form): a slot never moves; the store's lock covers only mint, free and the handle lookup. ONE STATE, ONE THREAD (the
C library's THREADS rule): a search, fit or predict of one state runs on the calling thread (its units across the
host workers inside the body). MEMBER_GIL_FREE, as the family's other member (lane lock-device, 2026-12-09; was the
DOOR bit): the store has its lock, the ARIMA resident registry (arima/resident_state.mojo) its lock word and views,
the tsa store (tsa/tsa_store.mojo) is a core DeviceStore, the contexts are used under the device-work lock.

Cost (AGENTS.md "Care"): the option words are read once per call; nothing per row beyond the body's.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_RESULT_THERE
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PARTIAL_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_FORECAST,
    MEMBER_GIL_FREE, MEMBER_HOME_HOST, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_EXPORT_OWN, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported, member_call,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore, MEMBER_STORE_GONE
from tsa.auto_arima_search import (
    AutoArimaSearch, AUTOARIMA_ORDER_WIDTH, AUTOARIMA_SEARCH_MAXITER, AUTOARIMA_FIT_MAXITER,
    autoarima_arima_member, autoarima_default_options, autoarima_options, autoarima_search_run, autoarima_fit_run,
    autoarima_predict_run, autoarima_free_models, AUTOARIMA_TRACE_WIDTH, autoarima_search_method, autoarima_fit_method,
)
# lane doors-data P8: the LOAD rebuilds the groups and the chosen models' ARIMA states
from tsa.auto_arima_search import AutoArimaGroup, AutoArimaBlock, _arima_new
from core.device_route import DeviceRoute
from core.abi.abi_core import MemberRef, MEMBER_IMPORT_DONE, MEMBER_CAN_IMPORT
from core.member_refusals import member_not_fitted
# lane w1180b: an answer left in a hand-off slot
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT
from core.io.io_core import member_handoff_route
# lane w1180c: the series put in a slot once a search, the intervals of several models made there
from std.memory import ArcPointer
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.io.io_core import member_handoff_input, member_word_view, member_x_word
from core.member_predict_dst import MemberLeft
from tsa.auto_arima_search import autoarima_join, autoarima_model_there
from core.member_handed_dst import MemberHandedDst, member_second_there
# the interval methods
from core.entry_table import entry_ref_call
from core.normal_dist_helpers_run import normal_inv_cdf64
from core.xseq_entry_table import XS_ARIMA_INTERVAL
from sequence.forecast_levels import FL_HI, FL_LO, FL_MEAN, ForecastIntervals

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
#: the FORECAST_X kind of AutoARIMA (core/schema/forecast_x.json "kind"; NEW word 0)
comptime AUTOARIMA_KIND = 7
#: the PREDICT query of forecast(nsteps) (core/schema/forecast_x.json "query")
comptime AUTOARIMA_QUERY_FORECAST = 1
#: the PREDICT queries of predict_interval(start, end, level) and forecast_interval(nsteps, level)
comptime AUTOARIMA_QUERY_PREDICT_INTERVAL = 2
comptime AUTOARIMA_QUERY_FORECAST_INTERVAL = 3
#: their results' blocks, by name only: the point predictions, the lower, the upper bounds
comptime _BLOCK_INTERVAL = MEMBER_BLOCK_FAMILY + 50
comptime _SCALAR_WORDS = 7
comptime _BLOCK_D = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_ORDER = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_IC = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_MODELS = MEMBER_BLOCK_FAMILY + 4
# rt4r2-walk (2026-12-08): by name only, the chosen models' fitted words predict / forecast run on (each model's
# series block, then its params_ block, models in group order; `_model_words`), core/schema/forecast_x.json
# models_state_, hashed by digest_ (before: only d_, order_ and ic_ of the search)
comptime _BLOCK_MODEL_WORDS = MEMBER_BLOCK_FAMILY + 5
comptime _ARIMA_BLOCK_SERIES = MEMBER_BLOCK_FAMILY       # tsa/forecast_member.mojo _BLOCK_SERIES
comptime _ARIMA_BLOCK_PARAMS = MEMBER_BLOCK_FAMILY + 2   # tsa/forecast_member.mojo _BLOCK_PARAMS
comptime _ARIMA_BLOCK_WORDS = MEMBER_BLOCK_FAMILY + 15   # tsa/forecast_member.mojo _BLOCK_WORDS (its NEW words)
comptime _ARIMA_SCALAR_WORDS = 5                         # tsa/forecast_member.mojo _SCALAR_WORDS
# lane doors-data P8 (SAVE / LOAD, the walk core/member_meta_archive.mojo runs: EXPORT by index, IMPORT in that order,
# the last with MEMBER_IMPORT_DONE): by index 5 the chosen models' series (int64 1 x m: per model its count, then its
# series' rows), by index 6 the fitted models (float64 1 x m: per model its NEW word count, its NEW words, the ARIMA
# scalars (5), its series (rows x observations) and params_ (rows x N) words; 1 x 0 before a fit)
comptime _BLOCK_GROUPS = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_FITTED = MEMBER_BLOCK_FAMILY + 7
comptime _BLOCKS_BY_INDEX = 7
# task T17 (2026-12-22; its own range): trace_, the criterion of every candidate a search with
# trace=True evaluated (float64 rows x AUTOARIMA_TRACE_WIDTH: series, p, d, q, P, D, Q, s, k, criterion); refused in
# words after a search without it. The save walk's last block when the search kept it (`_walk_blocks`; lane w723a: a
# loaded model had lost it).
comptime _BLOCK_TRACE = MEMBER_BLOCK_FAMILY + 30
# the search's option words (module note THE C FORMS)
comptime _OPT_IC = 0
comptime _OPT_MAXITER = 1
comptime _OPT_S = 2
comptime _OPT_S_GIVEN = 3
comptime _OPT_ORDERS = 4  # D, d, p, q, P, Q, fit_intercept: three words each from here
comptime _OPT_TRACE = 25  # task T17: pmdarima's trace (core/schema/forecast_x.json search "trace", option 25)
comptime _OPT_METHOD = 26  # lane w782: the candidates' fitting method (search "method", option 26)
comptime _OPT_TRUNCATE = 27  # the observations the orders are compared on (search "truncate", option 27; 0: all)
comptime _OPT_WORDS = 28  # the tails follow
comptime _FIT_OPT_METHOD = 1  # lane w782: fit's method (fit "method", option 1)
comptime _FORM_VALUE = 1
comptime _FORM_LIST = 2
comptime _FORM_AUTO = 3
comptime _FORM_REFUSED = 4  # D only: a kind the door refuses when it reads D (with a season)
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _A = "AutoARIMA"


struct AutoArimaSlot(Copyable, Movable, Defaultable):
    """One state: the committed search, the chosen models' ARIMA states (one per model, 0 none) and the fit flags
    (`fitted`: every model fitted since the last search; `ever_fitted`: the public door's fitted mark, kept across a
    later search as Python keeps `_mojolearn_fitted`)."""
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var searched: Bool
    var fitted: Bool
    var ever_fitted: Bool
    var search: AutoArimaSearch
    var handles: List[Int]
    var models: List[Int64]
    var scalars: List[Float64]
    # rt4r2-walk: the _BLOCK_MODEL_WORDS export's words (filled at its export)
    var model_words: List[Float32]
    # lane doors-data P8: the SAVE walk's _BLOCK_GROUPS / _BLOCK_FITTED words (made at their export), and the same two
    # blocks as a LOAD imported them (read at MEMBER_IMPORT_DONE)
    var io_groups: List[Int64]
    var io_fitted: List[Float64]
    # the last interval call's point predictions, lower and upper bounds (series x steps each; V6, `_interval`), dropped
    # by the next search, fit or import
    var intervals: ForecastIntervals
    # (V8, lane w1180c) the searched series on the device (one slot; none on the host column, before a search and after a
    # load), read by the search and by every fit of its models
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.intervals = ForecastIntervals()
        self.words = List[Float64]()
        self.searched = False
        self.fitted = False
        self.ever_fitted = False
        self.search = AutoArimaSearch()
        self.handles = List[Int]()
        self.models = List[Int64]()
        self.scalars = List[Float64]()
        self.model_words = List[Float32]()
        self.io_groups = List[Int64]()
        self.io_fitted = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as AutoArimaStore
# / _slot_address / _lookup / the store half of _mint and of _free (same lock, same handle words, same refusals; FREE
# returns the model states first, then the state's lists are freed after the unlock). V4: the store became
# MemberStoreTable[AutoArimaSlot] (generation / live moved from the slot to the store's cell); name and version moved
# together.
# V1 (lane P3-N-AUTOARIMA): the first layout (THE RULE, core/shared_slot.mojo: a layout change bumps the name and
# version). V2 (rt4r2-walk): model_words. V3 (lane doors-data P8): io_groups, io_fitted.
# V5 (task T17, 2026-12-22): the held AutoArimaSearch gained `trace` (the candidates' criteria of search(trace=True)).
# V6: intervals.
# V7 (lane w1146): `intervals`' layout changed (sequence/forecast_levels.mojo ForecastIntervals' `there` and `place`).
# V8 (lane w1180c): AutoArimaSlot gained `there`.
comptime _STORE = MemberStore[AutoArimaSlot, "MojolearnAutoArimaMemberStoreV8", 8, "AutoARIMA", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[AutoArimaSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is what `_drop`
    leaves)."""
    var state = AutoArimaSlot()
    state.words = words^
    return _STORE.mint(state^)


def _free(handle: Int, call: _CallP) raises:
    """FREE: the model states returned through the state's route (outside the store's lock), then the state comes back
    from the store and its lists are freed after the unlock. A store refusal of the release itself (only a concurrent
    FREE that took the state between the two calls) is skipped silently, as the old live / generation test skipped
    it."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(handle))
    autoarima_free_models(call[].route, autoarima_arima_member(), slot[].handles)
    slot[].handles = List[Int]()
    try:
        _ = _STORE.release(handle)
    except problem:
        # only the store's own refusal is skipped (audit store-rollout: was a bare except that hid every error)
        if String(problem) != MEMBER_STORE_GONE:
            raise problem^


# ---------------------------------------------------------------- readings


from core.member_call_words import (
    member_option_at as _option, member_option_count as _options, member_option_int as _option_int, member_query as _query,
)


def _no_attribute(name: String) -> String:
    return "AttributeError: '" + String(_A) + "' object has no attribute '" + name + "'"


def _endog(call: _CallP) raises:
    """The constructor's endog as the core lends it (series x observations), refused in the constructor's words
    when it is not there (bindings/autoarima_lifecycle_pyapi_door.mojo:127-128)."""
    if not call[].y.dense_host(MEMBER_F32) or call[].y.rows * call[].y.cols == 0:
        raise Error("ValueError: AutoARIMA: endog must be (batch_size, n_obs)")


def _no_x(call: _CallP, method: String) raises:
    if call[].x.rows > 0:
        raise Error("TypeError: AutoARIMA." + method + "() reads the constructor's endog and takes no X")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or call[].weights.rows > 0:
        raise Error("TypeError: AutoARIMA." + method + "() takes no row or column index and no sample weights")


def _order_option(call: _CallP, which: Int, mut tail: Int) raises -> List[Float64]:
    """Order option `which` (0 D, 1 d, 2 p, 3 q, 4 P, 5 Q) as its raw values: the default list when the call carries
    no options, one value (form 1), or its count of tail values (form 2), the tail cursor advanced."""
    var count = _options(call)
    if count == 0:
        return autoarima_default_options(which)
    var at = _OPT_ORDERS + 3 * which
    var form = Int(_option(call, at))
    if form == _FORM_VALUE:
        var one: List[Float64] = [_option(call, at + 1)]
        return one^
    if form != _FORM_LIST:
        return autoarima_default_options(which)
    var n = Int(_option(call, at + 2))
    if n < 0 or tail + n > count:
        raise Error("RuntimeError: mojolearn core: AutoARIMA.search's option words are shorter than their lists")
    var values = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(one order option list: a handful of values)
        values[i] = _option(call, tail + i)
    tail += n
    return values^


# ---------------------------------------------------------------- search (PARTIAL_FIT)


def _search(slot: _SlotP, call: _CallP) raises:
    """`search(...)`: the options (module note), then the body's search over the lent endog; committed whole only
    after it returns (a refused search keeps the previous search and fit, as the door's commit at its end), which
    drops the previous fit's models (the door's `_fitted` = [None, ...])."""
    _no_x(call, "search")
    if call[].fit_output != 0:
        member_unsupported(_A, call[].fit_output)
    var count = _options(call)
    if count > 0 and count < _OPT_WORDS:
        raise Error("RuntimeError: mojolearn core: AutoARIMA.search takes " + String(_OPT_WORDS)
            + " option words, got " + String(count))
    var ic = _option_int(call, _OPT_IC, 1)
    var maxiter = _option_int(call, _OPT_MAXITER, AUTOARIMA_SEARCH_MAXITER)
    var s_given = count > 0 and _option(call, _OPT_S_GIVEN) != 0.0
    var s = _option_int(call, _OPT_S, 0)
    var tail = _OPT_WORDS
    # the tails in the order the core appends them: the schema's parameter order (s, d, D, p, q, P, Q,
    # fit_intercept; core/member_schema.mojo `schema_words_read` packs every keyword, given or default, in that
    # order). Lane sfix-ts: D's tail was read before d's, so search(d=[1, 2]) read D = [1, 2] and d = D's default
    # [0, 1] (the d-list refusal never ran), and every call whose d and D lists differ in length misread both.
    var raw_d = _order_option(call, 1, tail)
    var raw_seasonal_d = _order_option(call, 0, tail)
    var raw_p = _order_option(call, 2, tail)
    var raw_q = _order_option(call, 3, tail)
    var raw_seasonal_p = _order_option(call, 4, tail)
    var raw_seasonal_q = _order_option(call, 5, tail)
    var auto_k = True
    var raw_k = List[Float64]()
    if count > 0:
        var at = _OPT_ORDERS + 3 * 6
        var form = Int(_option(call, at))
        if form == _FORM_VALUE:
            auto_k = False
            raw_k.append(_option(call, at + 1))
        elif form == _FORM_LIST:
            auto_k = False
            var n = Int(_option(call, at + 2))
            if n < 0 or tail + n > count:
                raise Error("RuntimeError: mojolearn core: AutoARIMA.search's option words are shorter than their lists")
            for i in range(n):  # small-loop(the intercept options: at most a handful)
                raw_k.append(_option(call, tail + i))
    # D in a kind the door's `_options` refuses (form 4: a float, str, None or dict scalar) is refused by the body only
    # with a season, where the door reads D (audit-p3-n-autoarima: the schema refused it always)
    var seasonal_d_refused = count > 0 and Int(_option(call, _OPT_ORDERS)) == _FORM_REFUSED
    var opts = autoarima_options(ic, maxiter, s_given, s, raw_seasonal_d, raw_d, raw_p, raw_q, raw_seasonal_p,
                                 raw_seasonal_q, auto_k, raw_k, seasonal_d_refused)
    # task T17: trace=True keeps every candidate's criterion (trace_); read once per search
    opts.trace = count > 0 and _option(call, _OPT_TRACE) != 0.0
    opts.method = autoarima_search_method(_option_int(call, _OPT_METHOD, 0))
    opts.truncate = _option_int(call, _OPT_TRUNCATE, 0)
    _endog(call)  # after the option rules, where the door reads endog (autoarima_search_pyapi_door.mojo:177-180)
    # (lane w1180c) on a GPU library the series goes to the device once, here, into a slot of the state's: the stationarity
    # tests, every candidate and the chosen models' fits read it there. Before, each of them sent its own copy
    var y = call[].y.data
    var there = List[ArcPointer[MemberLeft]]()
    if member_handoff_route(call[].route):
        there.append(ArcPointer(MemberLeft(member_handoff_input(call[].route, y, call[].y.rows, call[].y.cols))))
        y = member_x_word(there[0][].slot.view())
    var found = autoarima_search_run(call[].route, autoarima_arima_member(), y, call[].y.rows, call[].y.cols, opts)
    swap(slot[].there, there)  # (the search's is read by its fits; the previous one's goes with this frame)
    # commit: the previous fit's models go, the new search is the state's
    autoarima_free_models(call[].route, autoarima_arima_member(), slot[].handles)
    slot[].handles = List[Int]()
    var groups = len(found.groups)
    var models = List[Int64](length=groups * AUTOARIMA_ORDER_WIDTH, fill=Int64(0))
    for g in range(groups):  # driver-loop: over the chosen models (their order rows)
        for c in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(the eight columns of one order)
            models[g * AUTOARIMA_ORDER_WIDTH + c] = Int64(found.groups[g].order[c])
    slot[].scalars = [Float64(AUTOARIMA_KIND), Float64(found.batch), Float64(found.n_obs), Float64(groups), 1.0, 0.0,
                      Float64(found.maxiter)]
    slot[].models = models^
    slot[].search = found^
    slot[].intervals = ForecastIntervals()
    slot[].searched = True
    slot[].fitted = False


# ---------------------------------------------------------------- fit (FIT)


def _fit(slot: _SlotP, call: _CallP) raises:
    """`fit(h, maxiter, method, truncate)`: search first (the door's words); every chosen model made by the body
    (staged: a refused fit keeps the previous models)."""
    _no_x(call, "fit")
    if call[].fit_output != 0:
        member_unsupported(_A, call[].fit_output)
    if not slot[].searched or len(slot[].search.groups) == 0:
        raise Error("RuntimeError: AutoARIMA: call search() before fit()")
    var maxiter = _option_int(call, 0, AUTOARIMA_FIT_MAXITER)
    var method = autoarima_fit_method(_option_int(call, _FIT_OPT_METHOD, 0))
    _endog(call)
    if call[].y.rows != slot[].search.batch or call[].y.cols != slot[].search.n_obs:
        raise Error("ValueError: AutoARIMA stored dimensions disagree with endog")
    var y = member_x_word(slot[].there[0][].slot.view()) if len(slot[].there) > 0 else call[].y.data  # (`_search`)
    var handles = autoarima_fit_run(call[].route, autoarima_arima_member(), y, slot[].search, maxiter, method)
    autoarima_free_models(call[].route, autoarima_arima_member(), slot[].handles)
    slot[].handles = handles^
    slot[].intervals = ForecastIntervals()
    slot[].fitted = True
    slot[].ever_fitted = True
    slot[].scalars[5] = 1.0


# ---------------------------------------------------------------- predict / forecast (PREDICT)


def _dst(call: _CallP, rows: Int, cols: Int) raises -> Int:
    """The output buffer of rows x cols float32 (a vector of rows * cols values in either orientation when one side
    is 1), refused in words otherwise; its address."""
    ref d = call[].dst
    var host = d.home == MEMBER_HOME_HOST and d.dtype == MEMBER_F32 and d.offset == 0
    var dense = d.stride == d.cols or d.rows <= 1
    var exact = d.rows == rows and d.cols == cols
    var vector = (rows == 1 or cols == 1) and (d.rows == 1 or d.cols == 1) and d.rows * d.cols == rows * cols
    if not host or not dense or not (exact or vector) or (rows * cols > 0 and d.data == 0):
        raise Error("ValueError: AutoARIMA writes " + String(rows) + " x " + String(cols)
            + " float32 values (series x steps); the output buffer is " + String(d.rows) + " x " + String(d.cols))
    return d.data


def _predict(slot: _SlotP, call: _CallP) raises:
    """`predict(start, end)` and `forecast(nsteps)` (module note THE C FORMS, the door's order of refusals)."""
    if call[].x.rows > 0:
        raise Error("TypeError: AutoARIMA's predict and forecast take no X")
    var query = _query(call)
    # the interval methods read the same words, then their level, and keep their results (`_interval`)
    var interval = query == AUTOARIMA_QUERY_PREDICT_INTERVAL or query == AUTOARIMA_QUERY_FORECAST_INTERVAL
    var forecast = query == AUTOARIMA_QUERY_FORECAST or query == AUTOARIMA_QUERY_FORECAST_INTERVAL
    if query != 0 and not forecast and not interval:
        member_unsupported(_A, call[].flags)
    if not forecast and not slot[].ever_fitted:
        # the public door's guard before the arguments (bindings/tsa_public_native_door.mojo:361-363)
        raise Error("NotFittedError: This AutoARIMA instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using predict.")
    if forecast and _options(call) == 0:
        raise Error("TypeError: AutoARIMA.forecast() missing 1 required positional argument: 'nsteps'")
    var observations = slot[].search.n_obs
    var start: Int
    var end: Int
    if forecast:
        start = observations
        end = observations + _option_int(call, 0, 0)
    else:
        start = _option_int(call, 0, 0)
        end = _option_int(call, 1, observations) if _options(call) > 2 and _option(call, 2) != 0.0 else observations
    var steps = end - start
    if steps < 1:
        if forecast:
            # the schema's words (core/schema/forecast_x.json AutoARIMA forecast nsteps "min")
            raise Error("ValueError: AutoARIMA.forecast: nsteps must be a whole number of at least 1, got "
                + String(steps))
        raise Error("ValueError: AutoARIMA.predict: start must be below end, got start=" + String(start) + ", end="
            + String(end))
    if not slot[].fitted or len(slot[].handles) != len(slot[].search.groups):
        raise Error("RuntimeError: AutoARIMA: call fit() first")
    if interval:
        _interval(slot, call, start, steps, not forecast, _option(call, 1 if forecast else 3))
        return
    var dst = _dst(call, slot[].search.batch, steps)
    autoarima_predict_run(call[].route, autoarima_arima_member(), slot[].search, slot[].handles, dst, start, steps,
                          not forecast)


def _interval(slot: _SlotP, call: _CallP, start: Int, steps: Int, span: Bool, level: Float64) raises:
    """predict_interval(start, end, level) and forecast_interval(nsteps, level): the point predictions of
    `autoarima_predict_run`, then one launch per chosen model for its series' bounds (XS_ARIMA_INTERVAL on the
    route's glue entry: the model's params_ rows decide the variance of every step)."""
    if not (level > 0.0 and level < 1.0):
        raise Error("ValueError: AutoARIMA: level must be between 0 and 1, got " + String(level))
    ref search = slot[].search
    if member_handoff_route(call[].route):
        _interval_there(slot, call, start, steps, span, level)
        return
    var made = ForecastIntervals(search.batch, steps, 0, 1, False)
    autoarima_predict_run(call[].route, autoarima_arima_member(), search, slot[].handles, made.address(FL_MEAN), start,
                          steps, span)
    var z: List[Float64] = [normal_inv_cdf64(0.5 + 0.5 * level)]
    for g in range(len(search.groups)):  # driver-loop: over the chosen models (each launch batched across its series)
        ref group = search.groups[g]
        var rows = len(group.ids)
        var params = _model_params(slot, call, g)
        ref o = group.order  # p, d, q, P, D, Q, s, k
        var own = ForecastIntervals(rows, steps, 0, 1, False)  # the model's series' rows of the three results
        for i in range(rows):  # native data loop (one model's series: one row copy each)
            for j in range(steps):
                own.values[FL_MEAN][i * steps + j] = made.values[FL_MEAN][group.ids[i] * steps + j]
        var addresses: List[Int] = [own.address(FL_MEAN), Int(params.unsafe_ptr()), own.address(FL_LO),
                                    own.address(FL_HI)]
        var words: List[Int] = [rows, start, steps, search.n_obs, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]]
        _ = entry_ref_call(call[].route.third, XS_ARIMA_INTERVAL, addresses, words, z)
        for i in range(rows):  # native data loop (one model's series: one row copy each)
            for j in range(steps):
                made.values[FL_LO][group.ids[i] * steps + j] = own.values[FL_LO][i * steps + j]
                made.values[FL_HI][group.ids[i] * steps + j] = own.values[FL_HI][i * steps + j]
        _ = len(params)  # read through its address above
    slot[].intervals = made^


def _model_params(slot: _SlotP, call: _CallP, g: Int) raises -> List[Float32]:
    """The fitted parameters of chosen model `g`, its series x N, which the ARIMA state holds in host words (params_)."""
    ref group = slot[].search.groups[g]
    ref o = group.order  # p, d, q, P, D, Q, s, k
    var params = List[Float32]()
    var held = MemberCall(call[].route, slot[].handles[g])
    held.block = _ARIMA_BLOCK_PARAMS
    _ = member_call(autoarima_arima_member(), MEMBER_OP_EXPORT, held)
    _append_block(held, params)
    if len(params) != len(group.ids) * (o[7] + o[0] + o[2] + o[3] + o[5] + 1):
        raise Error("RuntimeError: AutoARIMA: a model's parameters disagree with its order")
    return params^


def _interval_there(slot: _SlotP, call: _CallP, start: Int, steps: Int, span: Bool, level: Float64) raises:
    """`_interval` on a GPU library (lane w1180c): each model's point predictions and bounds made in slots by the same
    launches, and the rows of several models joined and put in the series' order there (tsa/auto_arima_search.mojo
    `autoarima_join`); one model of every series writes the results themselves. A reader on the host brings them home at its
    first read (`_export`)."""
    ref search = slot[].search
    var route = call[].route
    var groups = len(search.groups)
    var made = ForecastIntervals(route, search.batch, steps, 0, 1, False)
    var z: List[Float64] = [normal_inv_cdf64(0.5 + 0.5 * level)]
    var parts = List[ForecastIntervals]()  # each model's rows of the three results
    var means = List[Int]()
    var lows = List[Int]()
    var highs = List[Int]()
    for g in range(groups):  # driver-loop: over the chosen models (each launch batched across its series)
        ref group = search.groups[g]
        var rows = len(group.ids)
        var params = _model_params(slot, call, g)
        if groups > 1:
            parts.append(ForecastIntervals(route, rows, steps, 0, 1, False))
            means.append(parts[g].address(FL_MEAN))
            lows.append(parts[g].address(FL_LO))
            highs.append(parts[g].address(FL_HI))
        else:
            means.append(made.address(FL_MEAN))
            lows.append(made.address(FL_LO))
            highs.append(made.address(FL_HI))
        autoarima_model_there(route, autoarima_arima_member(), slot[].handles[g], means[g], rows, start, steps, span)
        ref o = group.order  # p, d, q, P, D, Q, s, k
        var addresses: List[Int] = [means[g], Int(params.unsafe_ptr()), lows[g], highs[g]]
        var words: List[Int] = [rows, start, steps, search.n_obs, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]]
        _ = entry_ref_call(route.third, XS_ARIMA_INTERVAL, addresses, words, z)
        _ = len(params)  # read through its address above
    if groups > 1:
        autoarima_join(route, search, means, member_word_view(made.address(FL_MEAN), search.batch, steps), steps)
        autoarima_join(route, search, lows, member_word_view(made.address(FL_LO), search.batch, steps), steps)
        autoarima_join(route, search, highs, member_word_view(made.address(FL_HI), search.batch, steps), steps)
    _ = len(parts)  # the slots the joins read
    slot[].intervals = made^


# ---------------------------------------------------------------- export


def _attribute_name(block: Int) -> String:
    if block == _BLOCK_D:
        return "d_"
    if block == _BLOCK_ORDER:
        return "order_"
    if block == _BLOCK_IC:
        return "ic_"
    if block == _BLOCK_MODELS:
        return "models"
    if block == _BLOCK_TRACE:
        return "trace_"
    return ""


def _append_block(arima_call: MemberCall, mut words: List[Float32]):
    """The float32 words of one exported block of a model, row by row (its stride and offset kept)."""
    var view = arima_call.dst
    if view.rows * view.cols <= 0 or view.data == 0:
        return
    var first = view.data + view.offset * view.stride * 4
    for i in range(view.rows):  # small-loop(one model block's rows, once per export)
        var row = _F32P(unsafe_from_address=first + i * view.stride * 4)
        for j in range(view.cols):  # small-loop(one row's words)
            words.append(row[unsafe_offset=j])


def _model_words(slot: _SlotP, call: _CallP) raises:
    """`_BLOCK_MODEL_WORDS`: each chosen model's series block and params_ block (tsa/forecast_member.mojo
    _BLOCK_SERIES, _BLOCK_PARAMS: what its predict reads), models in group order, into `slot.model_words`. Once per
    export; never on a fit or a call. Modelled on tsa/auto_arima_search.mojo `_predict_model` (the same member, the
    same route)."""
    var words = List[Float32]()
    var arima = autoarima_arima_member()
    for g in range(len(slot[].handles)):  # driver-loop: over the chosen models (one export pair each)
        if slot[].handles[g] == 0:
            continue  # no model for this group
        var series = MemberCall(call[].route, slot[].handles[g])
        series.block = _ARIMA_BLOCK_SERIES
        _ = member_call(arima, MEMBER_OP_EXPORT, series)
        _append_block(series, words)
        var params = MemberCall(call[].route, slot[].handles[g])
        params.block = _ARIMA_BLOCK_PARAMS
        _ = member_call(arima, MEMBER_OP_EXPORT, params)
        _append_block(params, words)
    slot[].model_words = words^


def _groups_words(slot: _SlotP):
    """lane doors-data P8: _BLOCK_GROUPS's words: per chosen model its series count, then its series' rows. Once per
    save."""
    var words = List[Int64]()
    for g in range(len(slot[].search.groups)):  # driver-loop: over the chosen models (model structure)
        ref ids = slot[].search.groups[g].ids
        words.append(Int64(len(ids)))
        for i in range(len(ids)):  # small-loop(one model's series rows)
            words.append(Int64(ids[i]))
    slot[].io_groups = words^


def _append_view(view: MemberMatrix, mut words: List[Float64]) raises:
    """The elements of one exported ARIMA block (float32 or float64, row by row with its stride) as float64 words
    (float32 exact in float64)."""
    if view.rows * view.cols <= 0 or view.data == 0:
        return
    if view.dtype == MEMBER_F64:
        var first = view.data + view.offset * view.stride * 8
        for i in range(view.rows):  # small-loop(one block's rows, once per save)
            var row = _F64P(unsafe_from_address=first + i * view.stride * 8)
            for j in range(view.cols):  # small-loop(one row's words)
                words.append(row[unsafe_offset=j])
        return
    if view.dtype != MEMBER_F32:
        raise Error("RuntimeError: mojolearn core: an AutoARIMA model block of dtype " + String(view.dtype))
    var first = view.data + view.offset * view.stride * 4
    for i in range(view.rows):  # small-loop(one block's rows, once per save)
        var row = _F32P(unsafe_from_address=first + i * view.stride * 4)
        for j in range(view.cols):  # small-loop(one row's words)
            words.append(Float64(row[unsafe_offset=j]))


def _fitted_words(slot: _SlotP, call: _CallP) raises:
    """lane doors-data P8: _BLOCK_FITTED's words (module note at its constant): every chosen model's NEW words, ARIMA
    scalars, series and params_ (what its predict reads), models in group order; empty before a fit. Once per save
    (a driver loop over the models, each three exports)."""
    var words = List[Float64]()
    if slot[].fitted and len(slot[].handles) == len(slot[].search.groups):
        var arima = autoarima_arima_member()
        for g in range(len(slot[].handles)):  # driver-loop: over the chosen models (each its exports)
            var new_words = MemberCall(call[].route, slot[].handles[g])
            new_words.block = _ARIMA_BLOCK_WORDS
            _ = member_call(arima, MEMBER_OP_EXPORT, new_words)
            words.append(Float64(new_words.dst.rows * new_words.dst.cols))
            _append_view(new_words.dst, words)
            var scalars = MemberCall(call[].route, slot[].handles[g])
            scalars.block = MEMBER_BLOCK_SCALARS
            _ = member_call(arima, MEMBER_OP_EXPORT, scalars)
            if scalars.dst.rows * scalars.dst.cols != _ARIMA_SCALAR_WORDS:
                raise Error("RuntimeError: mojolearn core: an AutoARIMA model's scalars are not five words")
            _append_view(scalars.dst, words)
            var series = MemberCall(call[].route, slot[].handles[g])
            series.block = _ARIMA_BLOCK_SERIES
            _ = member_call(arima, MEMBER_OP_EXPORT, series)
            _append_view(series.dst, words)
            var params = MemberCall(call[].route, slot[].handles[g])
            params.block = _ARIMA_BLOCK_PARAMS
            _ = member_call(arima, MEMBER_OP_EXPORT, params)
            _append_view(params.dst, words)
    slot[].io_fitted = words^


def _import_copy(call: _CallP, dtype: Int, what: String) raises -> Int:
    """The element count of an imported block of `dtype` (dense host), refused in words otherwise."""
    ref x = call[].x
    var n = x.rows * x.cols
    if n > 0 and (x.home != MEMBER_HOME_HOST or x.dtype != dtype or x.data == 0 or (x.rows > 1 and x.stride != x.cols)
                  or x.offset != 0):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AutoARIMA " + what + " block is a dense host view of its saved dtype")
    return n if n > 0 else 0


def _import(slot: _SlotP, call: _CallP) raises:
    """lane doors-data P8 (the LOAD; was refused: "owed: lane S1"): one saved block in, by its name (`_export`'s by-index
    order); MEMBER_IMPORT_DONE rebuilds the search and, when the saved state was fitted, every chosen model's ARIMA state
    from its saved words (NEW, then its scalars, series and params_ imported: no fit runs, the same bits). The state's
    previous models are freed first. Once per block of a load."""
    var block = call[].block
    var x = call[].x
    if block == MEMBER_BLOCK_SCALARS:
        var n = _import_copy(call, MEMBER_F64, "scalars")
        if n != _SCALAR_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AutoARIMA scalars block is " + String(_SCALAR_WORDS) + " float64 words")
        var w = _F64P(unsafe_from_address=x.data)
        slot[].scalars = List[Float64](length=_SCALAR_WORDS, fill=0.0)
        for k in range(_SCALAR_WORDS):  # small-loop(seven words)
            slot[].scalars[k] = w[unsafe_offset=k]
        slot[].search.trace = List[Float64]()  # the walk's first block: a search saved without a trace keeps none
    elif block == _BLOCK_TRACE:
        var n = _import_copy(call, MEMBER_F64, "trace_")
        if n > 0 and x.cols != AUTOARIMA_TRACE_WIDTH:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the AutoARIMA trace_ block is rows x " + String(AUTOARIMA_TRACE_WIDTH))
        var values = List[Float64](length=n, fill=0.0)
        for k in range(n):  # small-loop(one saved block's words, once per load)
            values[k] = _F64P(unsafe_from_address=x.data)[unsafe_offset=k]
        slot[].search.trace = values^
    elif block == _BLOCK_D or block == _BLOCK_ORDER or block == _BLOCK_MODELS:
        var n = _import_copy(call, MEMBER_I64, "d_ / order_ / models")
        var values = List[Int64](length=n, fill=Int64(0))
        for k in range(n):  # small-loop(one saved block's words, once per load)
            values[k] = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x.data)[unsafe_offset=k]
        if block == _BLOCK_D:
            slot[].search.d = values^
        elif block == _BLOCK_ORDER:
            slot[].search.order = values^
        else:
            slot[].models = values^
    elif block == _BLOCK_IC:
        var n = _import_copy(call, MEMBER_F64, "ic_")
        var values = List[Float64](length=n, fill=0.0)
        for k in range(n):  # small-loop(one saved block's words, once per load)
            values[k] = _F64P(unsafe_from_address=x.data)[unsafe_offset=k]
        slot[].search.ic = values^
    elif block == _BLOCK_GROUPS:
        var n = _import_copy(call, MEMBER_I64, "models' series")
        slot[].io_groups = List[Int64](length=n, fill=Int64(0))
        for k in range(n):  # small-loop(one saved block's words, once per load)
            slot[].io_groups[k] = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=x.data)[unsafe_offset=k]
    elif block == _BLOCK_FITTED:
        var n = _import_copy(call, MEMBER_F64, "fitted models")
        slot[].io_fitted = List[Float64](length=n, fill=0.0)
        for k in range(n):  # small-loop(one saved block's words, once per load)
            slot[].io_fitted[k] = _F64P(unsafe_from_address=x.data)[unsafe_offset=k]
    elif not (block == 0 and (call[].flags & MEMBER_IMPORT_DONE) != 0):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AutoARIMA member has no block " + String(block) + " to import")
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    _import_done(slot, call)


def _import_done(slot: _SlotP, call: _CallP) raises:
    """MEMBER_IMPORT_DONE (`_import`): the search's groups from the models and their series, then the fitted models."""
    if len(slot[].scalars) != _SCALAR_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a saved AutoARIMA state needs its scalars block")
    var batch = Int(slot[].scalars[1])
    var groups = Int(slot[].scalars[3])
    if len(slot[].models) != groups * AUTOARIMA_ORDER_WIDTH or len(slot[].search.d) != batch or len(
            slot[].search.order) != batch * AUTOARIMA_ORDER_WIDTH or len(slot[].search.ic) != batch:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved AutoARIMA blocks disagree with its scalars")
    slot[].search.batch = batch
    slot[].search.n_obs = Int(slot[].scalars[2])
    slot[].search.maxiter = Int(slot[].scalars[6])
    slot[].search.blocks = List[AutoArimaBlock]()  # a refit after a load fits afresh (no search block to adopt)
    var built = List[AutoArimaGroup]()
    var at = 0
    for g in range(groups):  # driver-loop: over the chosen models (model structure)
        var group = AutoArimaGroup()
        for c in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(the eight columns of one order)
            group.order.append(Int(slot[].models[g * AUTOARIMA_ORDER_WIDTH + c]))
        if at >= len(slot[].io_groups):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved AutoARIMA models' series are shorter than its models")
        var count = Int(slot[].io_groups[at])
        at += 1
        if count < 0 or at + count > len(slot[].io_groups):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved AutoARIMA models' series are malformed")
        for i in range(count):  # small-loop(one model's series rows)
            group.ids.append(Int(slot[].io_groups[at + i]))
        at += count
        built.append(group^)
    slot[].search.groups = built^
    slot[].searched = True
    # the fitted models, made from their saved words (no fit)
    var arima = autoarima_arima_member()
    autoarima_free_models(call[].route, arima, slot[].handles)
    slot[].handles = List[Int]()
    slot[].there = List[ArcPointer[MemberLeft]]()  # (a fit of a loaded search reads the constructor's endog)
    slot[].intervals = ForecastIntervals()
    slot[].fitted = False
    var fitted = slot[].scalars[5] != 0.0 and len(slot[].io_fitted) > 0
    if fitted:
        var handles = List[Int]()
        var w = slot[].io_fitted.copy()
        var pos = 0
        try:
            for g in range(groups):  # driver-loop: over the chosen models (each made and imported)
                if pos >= len(w):
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved AutoARIMA fitted models are shorter than its models")
                var nwords = Int(w[pos])
                pos += 1
                if nwords < 0 or pos + nwords + _ARIMA_SCALAR_WORDS > len(w):
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved AutoARIMA fitted models are malformed")
                var new_words = List[Float64](capacity=nwords)
                for k in range(nwords):  # small-loop(one model's NEW words)
                    new_words.append(w[pos + k])
                pos += nwords
                var handle = _arima_new(call[].route, arima, new_words)
                handles.append(handle)
                var scalars = List[Float64](capacity=_ARIMA_SCALAR_WORDS)
                for k in range(_ARIMA_SCALAR_WORDS):  # small-loop(the five ARIMA scalars)
                    scalars.append(w[pos + k])
                pos += _ARIMA_SCALAR_WORDS
                var rows = Int(scalars[1])
                var obs = Int(scalars[2])
                var big_n = Int(scalars[4])
                if rows < 0 or obs < 0 or big_n < 0 or pos + rows * obs + rows * big_n > len(w):
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the saved AutoARIMA fitted models are malformed")
                var series = List[Float32](capacity=rows * obs)
                for k in range(rows * obs):  # small-loop(one model's series words, once per load)
                    series.append(Float32(w[pos + k]))
                pos += rows * obs
                var params = List[Float32](capacity=rows * big_n)
                for k in range(rows * big_n):  # small-loop(one model's params_ words, once per load)
                    params.append(Float32(w[pos + k]))
                pos += rows * big_n
                _arima_import(call[].route, arima, handle, MemberMatrix(Int(scalars.unsafe_ptr()), 1,
                              _ARIMA_SCALAR_WORDS, MEMBER_F64), MEMBER_BLOCK_SCALARS, False)
                _arima_import(call[].route, arima, handle, MemberMatrix(Int(series.unsafe_ptr()), rows, obs,
                              MEMBER_F32), _ARIMA_BLOCK_SERIES, False)
                _arima_import(call[].route, arima, handle, MemberMatrix(Int(params.unsafe_ptr()), rows, big_n,
                              MEMBER_F32), _ARIMA_BLOCK_PARAMS, True)
                _ = len(scalars)  # read by the imports through their addresses
                _ = len(series)
                _ = len(params)
        except error:
            autoarima_free_models(call[].route, arima, handles)
            raise error^
        slot[].handles = handles^
        slot[].fitted = True
        slot[].ever_fitted = True
    slot[].io_groups = List[Int64]()
    slot[].io_fitted = List[Float64]()


def _arima_import(route: DeviceRoute, arima: MemberRef, handle: Int, view: MemberMatrix, block: Int,
                  done: Bool) raises:
    """One block into a chosen model's ARIMA state (tsa/forecast_member.mojo `_import`: copied), the last with
    MEMBER_IMPORT_DONE."""
    var call = MemberCall(route, handle)
    call.block = block
    call.x = view
    call.flags = MEMBER_IMPORT_DONE if done else 0
    _ = member_call(arima, MEMBER_OP_IMPORT, call)


def _walk_blocks(slot: _SlotP) -> Int:
    """The blocks of this state's save walk: seven, and trace_ after a search with trace=True."""
    return _BLOCKS_BY_INDEX + (1 if len(slot[].search.trace) > 0 else 0)


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one block, valid until this state's next search or free (module note FITTED BLOCKS). The state never
    borrows a caller's buffer (the model states own their series), so MEMBER_EXPORT_OWN has nothing to copy."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        return
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _walk_blocks(slot):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AutoARIMA member has seven blocks by index (scalars, d_, order_, ic_, models, "
                + "the models' series, the fitted models), and trace_ after a search that kept it")
        if block == 5:
            block = _BLOCK_GROUPS
        elif block == 6:
            block = _BLOCK_FITTED
        elif block == 7:
            block = _BLOCK_TRACE
        else:
            block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block
    if block == _BLOCK_GROUPS or block == _BLOCK_FITTED:
        # lane doors-data P8: the SAVE walk's two blocks (refused before a search, as the scalars are)
        if not slot[].searched:
            member_not_fitted("AutoARIMA")
        if block == _BLOCK_GROUPS:
            _groups_words(slot)
            call[].dst = MemberMatrix(Int(slot[].io_groups.unsafe_ptr()), 1, len(slot[].io_groups), MEMBER_I64)
        else:
            _fitted_words(slot, call)
            call[].dst = MemberMatrix(Int(slot[].io_fitted.unsafe_ptr()), 1, len(slot[].io_fitted), MEMBER_F64)
        call[].block = block
        call[].out_cols = _walk_blocks(slot)
        return
    if block == _BLOCK_MODELS:
        # Python's `models` exists from construction (an empty list)
        call[].dst = MemberMatrix(Int(slot[].models.unsafe_ptr()), len(slot[].models) // AUTOARIMA_ORDER_WIDTH,
                                  AUTOARIMA_ORDER_WIDTH, MEMBER_I64)
    elif not slot[].searched:
        if block == MEMBER_BLOCK_SCALARS or (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            member_not_fitted("AutoARIMA")
        var name = _attribute_name(block)
        if name.byte_length() == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AutoARIMA member has no block " + String(block))
        raise Error(_no_attribute(name))
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_D:
        call[].dst = MemberMatrix(Int(slot[].search.d.unsafe_ptr()), slot[].search.batch, 1, MEMBER_I64)
    elif block == _BLOCK_ORDER:
        call[].dst = MemberMatrix(Int(slot[].search.order.unsafe_ptr()), slot[].search.batch, AUTOARIMA_ORDER_WIDTH,
                                  MEMBER_I64)
    elif block == _BLOCK_IC:
        call[].dst = MemberMatrix(Int(slot[].search.ic.unsafe_ptr()), slot[].search.batch, 1, MEMBER_F64)
    elif block == _BLOCK_TRACE:
        # task T17: the candidates' criteria of a search with trace=True (`AutoArimaSearch.trace`)
        if len(slot[].search.trace) == 0:
            raise Error("AttributeError: 'AutoARIMA' object has no attribute 'trace_'; call search(..., trace=True) "
                + "to keep every candidate's criterion")
        call[].dst = MemberMatrix(Int(slot[].search.trace.unsafe_ptr()),
                                  len(slot[].search.trace) // AUTOARIMA_TRACE_WIDTH, AUTOARIMA_TRACE_WIDTH, MEMBER_F64)
    elif block == _BLOCK_MODEL_WORDS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        if not slot[].fitted or len(slot[].handles) != len(slot[].search.groups):
            raise Error(_no_attribute("models_state_"))
        _model_words(slot, call)
        call[].dst = MemberMatrix(Int(slot[].model_words.unsafe_ptr()), 1, len(slot[].model_words))
    elif block >= _BLOCK_INTERVAL and block <= _BLOCK_INTERVAL + 2:
        # the last interval call's results, series x steps (of slots, for a caller that keeps them there: `_interval_there`)
        slot[].intervals.settle(call[].dst.home == MEMBER_HOME_HANDOFF)
        call[].dst = slot[].intervals.shown(MemberMatrix(slot[].intervals.address(block - _BLOCK_INTERVAL),
                                                         slot[].intervals.series, slot[].intervals.steps))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AutoARIMA member has no block " + String(block))
    call[].block = block
    call[].out_cols = _walk_blocks(slot)  # lane doors-data P8: the save walk's block count (was 5)


def _outputs(call: _CallP, batch: Int) raises:
    """OUTPUTS: PREDICT writes float32, one row per series; the columns are the method's keywords' (end - start,
    nsteps): the caller sizes dst from them."""
    if call[].flags != MEMBER_OP_PREDICT:
        member_unsupported(_A, call[].flags)
    call[].classes = 0
    call[].out_cols = batch if batch > 0 else max(1, call[].y.rows)
    call[].out_dtype = MEMBER_F32


def _outputs_keyworded(slot: _SlotP, call: _CallP) raises:
    """OUTPUTS of a PREDICT with its option words or the forecast query (lane smoke-rest; smoke 17b5d89640
    identity.m-autoarima-predict "AutoARIMA.predict's member does not size this call's output"): the C library's
    sizing caller (core/member_host_door.mojo `member_host_call_result`) asks it to size an X-less output the keywords
    decide, as ARIMA's `_outputs_named` answers it: `dst.rows` the fitted series, `out_cols` the width end - start,
    read as `_predict` reads them. A call `_predict` refuses (another query, unfitted, steps missing, an empty span)
    is answered 0 x 0, so the door keeps the plain answer and the call refuses in its own words. A handful of word
    reads, once per sizing call."""
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    call[].dst.rows = 0
    call[].out_cols = 0
    var query = _query(call)
    var forecast = query == AUTOARIMA_QUERY_FORECAST
    if (query != 0 and not forecast) or not slot[].fitted or not slot[].ever_fitted:
        return
    if forecast and _options(call) == 0:
        return
    var observations = slot[].search.n_obs
    var start: Int
    var end: Int
    if forecast:
        start = observations
        end = observations + _option_int(call, 0, 0)
    else:
        start = _option_int(call, 0, 0)
        end = _option_int(call, 1, observations) if _options(call) > 2 and _option(call, 2) != 0.0 else observations
    if end - start >= 1:
        call[].dst.rows = slot[].search.batch
        call[].out_cols = end - start
        if forecast and member_handoff_route(call[].route):
            member_second_there(call)  # (lane w1180b: this query's one answer in a slot, as predict's)


def _capabilities() -> Int:
    # MEMBER_CAN_IMPORT (lane doors-data P8): a state is rebuilt from its saved blocks (`_import`); no
    # MEMBER_BORROWS_FIT: nothing the caller lends is kept (the model states own their copies)
    return (MEMBER_CAN_FIT | MEMBER_CAN_PARTIAL_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_MULTI_OUTPUT
        | MEMBER_CAN_FORECAST | MEMBER_CAN_IMPORT)


def _new(call: _CallP) raises:
    if not call[].params or call[].param_count != 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an AutoARIMA member takes one parameter (its kind word)")
    var w = _F64P(unsafe_from_address=call[].params)
    if w[unsafe_offset=0] != Float64(AUTOARIMA_KIND):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown AutoARIMA member kind")
    var words: List[Float64] = [w[unsafe_offset=0]]
    call[].state = _mint(words^)


def _autoarima_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_RESULT_THERE
        # MEMBER_GIL_FREE (THE GIL RULE, as the FORECAST_X member): one operation at a time on the calling thread
        if call[].state != 0 and member_handoff_route(call[].route):
            # (lane w1180b) a predict and a forecast leave their answer in a slot (tsa/auto_arima_search.mojo `_predict_there`)
            return _capabilities() | MEMBER_GIL_FREE | MEMBER_DEVICE_DST_PREDICT
        return _capabilities() | MEMBER_GIL_FREE
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        _outputs(call, 0)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state, call)
        call[].state = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_PARTIAL_FIT:
        _search(slot, call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        if (call[].flags & ~(MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY)) == MEMBER_OP_PREDICT and (
                call[].flags & (MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY)) != 0:
            _outputs_keyworded(slot, call)  # lane smoke-rest: the keywords' width (one compare for the plain ask)
        else:
            _outputs(call, slot[].search.batch if slot[].searched else 0)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)  # lane doors-data P8 (was refused: "owed: lane S1")
    else:
        member_unsupported(_A, operation)
    return 0


def autoarima_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of AutoARIMA (schema `MEMBER_ABI`; FORECAST_X kind 7)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallP(unsafe_from_address=address)
        var left = MemberHandedDst(call, operation)  # (one compare for a host dst)
        var word = 0
        try:
            if left.given and call[].dst.rows > 0:
                left.open_slot(call)
            word = _autoarima_member(operation, address)
        finally:
            left.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
