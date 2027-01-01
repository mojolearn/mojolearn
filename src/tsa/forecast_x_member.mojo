# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORECAST_X MEMBER (family 58 `MEMBER_FAMILY_FORECAST_X`; lane P3-N-FCST, C_LIBRARY_PASS3_SPEC.md 5.1 and row
N-FCST of 7.1): the forecasters that had no C form, as one member entry, `forecast_x_member_v2`, compiled into the C
library and the Mojo API. It runs the family's EXISTING typed RUN over the entry its route names (tsa/
forecast_x_rows.mojo: the x_sequence glue entry for kinds 0-5, the Holt-Winters operations entry for kind 6), the same
entries and argument words the Python doors use, so the same kernels and the same bits:

  kind 0 CrostonClassic, 1 CrostonOptimized, 2 CrostonSBA   sequence/xseq_forecast_run.mojo `forecast_run_croston*`
                                                              (bindings/xseq_forecast_native_door.mojo _croston_fit /
                                                              _croston_predict / _forecast_operation)
  kind 3 GARCH                                                `forecast_run_garch*` (the door's _garch_fit and the
                                                              GARCH branch of _forecast_operation)
  kind 4 VAR (and its VARResults)                             XS_VAR_FIT / XS_VAR_FORECAST + core/xseq_marshal.mojo
                                                              `xseq_var_blocks` (bindings/forecast_matrix_pyapi_door
                                                              .mojo _var_fit / _var_forecast / _var_publish)
  kind 5 STL (and its DecomposeResult)                        XS_STL (forecast_matrix_pyapi_door.mojo _stl_initialize /
                                                              _stl_fit)
  kind 6 ExponentialSmoothing                                 core/tsa_hw_run.mojo (bindings/tsa_hw_native_door.mojo
                                                              hw_fit / hw_forecast / hw_predict / hw_score /
                                                              hw_component, the resident query of a GPU route)

ONE BODY (AGENTS.md "One body per operation"): every kernel call, word list, refusal text that a core RUN function
already raises (`forecast_run_croston_check_n`, `_check_h`, `forecast_run_garch_check_n`, `_check_finite`,
`_horizon`, `_words`) and every derived array (`xseq_var_blocks`, `xseq_column_copy_f32` / `_i64`,
`hw_component_gather`) is the one the Python door calls. What lived ONLY in a Python door (VAR / STL / Holt-Winters
argument refusals, the STL default smoother lengths, GARCH's refit on a longer forecast, Holt-Winters' result shapes)
is written here once, in the door's words; the doors switch to this member in the Python pass (C_LIBRARY_PASS3_SPEC.md
7.4) and their copies go then. Nothing in a kernel changes: no bits change.

THE C FORMS (core/schema/forecast_x.json):
  * a series y is SERIES x OBSERVATIONS (y.rows the series, y.cols the observations): Croston and GARCH fit(y). A
    one-series Python input (n_obs,) is one row here; Python's one-series results squeeze that row away, the C results
    keep it (1 x ...), as the theta / ETS members' C form.
  * the constructor's `endog` (VAR, STL, ExponentialSmoothing) is an ARRAY parameter the core lends at every FIT as
    `call.y` (core/member_host_door.mojo `_aux_lend`, MEMBER_SEEDS_LENT; schema "aux_lent"): its own rows x cols
    (VAR: observations x variables; STL / ExponentialSmoothing: series x observations, a vector one series).
  * a method's keywords arrive as option words (MEMBER_FIT_OPTIONS, `call.params`); a call with no keyword carries
    none and the member applies Python's defaults (a required keyword missing is Python's argument TypeError).
  * an X-less method (Croston predict(h), GARCH forecast(horizon), the Holt-Winters queries) reads no X; Python's
    "Unused" X of Croston's predict is ignored, as Python ignores it.
  * PREDICT queries (MEMBER_FAMILY_QUERY, `call.block`): ExponentialSmoothing FX_QUERY_HW_FORECAST 1
    forecast(h, index), _SCORE 2 score(index), _LEVEL 3 / _TREND 4 / _SEASON 5 get_level / get_trend / get_season
    (index); its plain PREDICT is predict(start, end, index). GARCH FX_QUERY_GARCH_SIMULATE 1 simulate(nobs, burn,
    simulations, seed) (values in dst, their volatility in the method's second output `call.y`); its plain PREDICT
    is forecast(horizon, method, simulations, seed).
  * GARCH's innovation density (NEW word 5, audit-p3-n-fcst applying lane audit-new-finance's merge note): 0
    'normal' / 'gaussian', 1 't' / 'studentst', 2 'skewt' / 'skewstudent', 3 'ged' / 'generalized error'
    (sequence/garch_words.mojo); params_ ends with the density's shapes (arch's order: nu, or eta and lambda) and the
    fit words carry the density. NEW words 4 and 6 .. 15, then two tails: the mean, the power, hold_back, lags, x, rescale
    (`_GARCH_WORDS`, `_garch_mean`). (`forecast_run_garch_dist`: the plain normal fit's words,
    and so its bits, are the 7-word form the Python door sends). forecast(method='simulation') and simulate run
    XS_GARCH_SIMULATE (sequence/garch_sim_impl.mojo) from the fitted params_ (and, for the forecast, the fitted end
    state: the stored series and conditional_volatility_).
  * an aux_lent estimator's endog is lent to NEW too when the core lends it there (MEMBER_SEEDS_LENT at NEW:
    audit-p3-n-fcst SHARED NEED C): STL's `n < 1` is then refused at construction, as Python's `_stl_initialize`,
    and VAR's neqs (set by Python's `_var_initialize`) is read before a fit. Without it both wait for the fit.

FITTED BLOCKS (EXPORT by name; BY_INDEX 0 SCALARS, 1 the stored series, then the kind's fitted results: THE SAVE WALK;
IMPORT: `_import`, that walk and, for ExponentialSmoothing, its model file `mojolearn-holtwinters-1` (lane lack-a3: FX_BLOCK_HW_COMPONENTS FAMILY+10
the packed components and FAMILY+4 .. +9 the statistics, then the scalars; no endog, no refit, as Python's `load`)):
  MEMBER_BLOCK_SCALARS  float64 x 7: [kind, series (VAR: neqs), observations, w3, w4, w5, w6]
                        (VAR: w3 k_ar, w4 k_trend, w5 nobs, w6 df_resid; ExponentialSmoothing: w3 seasonal_periods;
                        GARCH: w3 p, w4 o, w5 q, w6 the density)
  read BEFORE a fit too: VAR +7 neqs (int64 1 x 1, from endog lent at NEW); STL +5 config (int64 1 x 11, Python's
  `config` dict in its key order: period, seasonal, seasonal_deg, seasonal_jump, trend, trend_deg, trend_jump,
  low_pass, low_pass_deg, low_pass_jump, robust; trend and low_pass as NEW computed them)
  FAMILY      the stored series as the fit read it: Croston none (0 rows), GARCH y (series x n), VAR endog (n x k),
              STL `observed` (series x n), ExponentialSmoothing endog (ts_num x n)
  FAMILY+1..  by kind (`_export`): Croston +1 mean_ (s x 1); GARCH +1 params_ (s x (2+p+o+q)), +2
              conditional_volatility_ (s x n), +3 loglikelihood_ (s x 1), +4 n_iter_ (s x 1 int64), +6 scale_ (s x 1); VAR +1 params
              (m x k), +2 coefs ((k_ar * k) x k: coefs[i] stacked), +3 intercept (k x 1), +4 sigma_u (k x k), +5 resid
              (nobs x k), +6 fittedvalues (nobs x k); STL +1 seasonal, +2 trend, +3 resid, +4 weights (s x n each);
              ExponentialSmoothing +1 level_, +2 trend_, +3 season_ (ts_num x (n - seasonal_periods), series-major,
              made at their first EXPORT after a fit, as Python's lazy `__getattr__`), +4 sse_, +5 alpha_, +6 beta_,
              +7 gamma_ (ts_num x 1 float32), +8 n_iter_, +9 criterion_ (ts_num x 1 int32).
  by name only, made at their first read after a fit (task T17, b6): GARCH +30 resid_, +31 std_resid_ (s x n);
              ExponentialSmoothing +32 fittedvalues_, +33 resid_ (ts_num x n, series-major)

THE STATE is OWNED here, in a process-wide store of fixed chunks (core/shared_slot.mojo), as the theta / ETS member's:
a slot never moves; the store's lock covers only mint, free and the handle lookup. ONE STATE, ONE THREAD (the C
library's THREADS rule, capi/mojolearn_core.h): GARCH's refit inside forecast and ExponentialSmoothing's lazy
components and resident copy are written by the call that reads them. The GPU resident copy of the Holt-Winters
components (TSA_HAS_RESIDENT routes, as the Python door's `_hw_mint`) is minted at the first query after a fit, kept
with the state and released by the next fit and by FREE through the state's own route.

Cost (AGENTS.md "Care"): every refusal and option read is once per public call; the series copies are one memcpy per
fit (the Python doors keep their own copy too: `_y`, `_endog`, `_data`); no loop over rows is added beside the
kernels' own. The few host loops here are publication loops over one result (one task per call), as the doors'.
"""
from core.abi.abi_reads import MEMBER_READS_Y_COLUMNS, MEMBER_READS_RESULT_THERE, MEMBER_READS_SERIES
from std.math import ceil, floor
from std.memory import ArcPointer, unsafe_memcpy, bitcast
from std.atomic import Atomic, Ordering
# lane w1180: a series read in a slot of the hand-off store, and what is made of it left in one
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT
from core.io.io_enter import MemberHanded
from core.io.io_block import member_handoff_copy
from core.io.io_core import (
    member_handoff_finite, member_handoff_new, member_handoff_read, member_handoff_route, member_word_view,
    member_x_word,
)
from core.member_handed_dst import MemberHandedDst, MemberHandedSecond, member_second_there
from core.member_predict_dst import MemberLeft
from sequence.stored_answer import StoredAnswer, answer_first_steps
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT,
    MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_FORECAST, MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE, MEMBER_GIL_FREE,
    MEMBER_HOME_HOST, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_EXPORT_OWN,
    MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD
from core.sparse_result import dense_f32_result  # fix-csmoke audit: forecast(y, h)'s held output (a leaf module)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore, MEMBER_STORE_GONE
from core.member_walk import walk_row_f32, walk_view_i64, walk_take_f32, walk_take_i64  # THE SAVE WALK
from core.host_finite_scan import host_all_finite_f32
from core.entry_table import entry_ref_call
from core.xseq_entry_table import XS_VAR_FIT, XS_VAR_FORECAST, XS_STL
from sequence.xseq_marshal import xseq_var_blocks, xseq_column_copy_f32, xseq_column_copy_i64
from holtwinters.tsa_hw_run import (
    tsa_hw_fit_run, tsa_hw_forecast_run, tsa_hw_predict_run, tsa_hw_resident_prepare_run,
    tsa_hw_resident_release_run, tsa_hw_query_kept_run, tsa_hw_query_resident_run, tsa_hw_route_fits,
    tsa_hw_route_resident,
)
from holtwinters.impl.tsa.holtwinters_params import hw_packed_len  # the components and the in-sample head
# lane seams (2026-12-10): this member moved unchanged from sequence/ to tsa/ (the series unit routes it: rule-b edges
# tsa/forecast_x_rows -> sequence/*); its Croston and GARCH runs moved with it (tsa/xseq_forecast_x_run.mojo)
from tsa.xseq_forecast_x_run import (
    forecast_run_croston_check_n, forecast_run_croston_check_h, forecast_run_croston, forecast_run_croston_forecast,
    forecast_run_garch_check_n, forecast_run_garch_check_finite, forecast_run_garch_check_horizon,
    forecast_run_garch_words, forecast_run_garch_mean, forecast_run_garch_scale, GarchMeanRun,
    forecast_run_garch, forecast_run_garch_dist, forecast_run_garch_width, forecast_run_garch_simulate_words,
    forecast_run_garch_simulate, forecast_run_croston_scores, forecast_run_croston_places,
    forecast_run_croston_conformal, forecast_run_croston_fitted,
)
from core.abi.abi_core import MEMBER_OP_PREDICT_STD
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.fold_x_word import fold_x_word
from core.cluster_member_words import member_words_f32_slots, member_words_take_f32
from checks.numerics import identical_log64
from sequence.forecast_levels import (
    FL_BLOCK_OFFSET, FL_COUNT, FL_FITTED, FL_FITTED_HI, FL_FITTED_LO, FL_HI, FL_LO, FL_MEAN, ForecastIntervals,
    forecast_level_quantiles, forecast_levels,
)
from tsa.tsa_hw_run import hw_component_gather
# task T17: the one bodies of GARCH's residual and standardized residual (the fit's objective calls the same)
from sequence.garch import garch_mean_at, garch_resid, garch_std_resid
from sequence.garch_words import GARCH_DIST_COUNT, GARCH_NP_GENERAL, GARCH_NP_PLAIN, garch_dist_shapes
from core.d64_words import dsqrt64  # the maxlags default's fourth root
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
# lane untangle-nn (2026-12-09): the series-split words, moved UNCHANGED to sequence/forecast_x_words.mojo (the
# parallel drivers read them without this member); imported back here
from sequence.forecast_x_words import FX_BLOCK_HW_COMPS, FX_BLOCK_HW_STATS, FX_BLOCK_HW_FLAGS, FX_FIT_SERIES_GIVEN
from sequence.forecast_x_words import FX_BLOCK_HW_RESIDENT, FX_SERIES_THERE  # lane w1142

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# The kinds (core/schema/forecast_x.json "kind"; NEW word 0).
comptime FX_KIND_CROSTON_CLASSIC = 0
comptime FX_KIND_CROSTON_OPTIMIZED = 1
comptime FX_KIND_CROSTON_SBA = 2
comptime FX_KIND_GARCH = 3
comptime FX_KIND_VAR = 4
comptime FX_KIND_STL = 5
comptime FX_KIND_HW = 6
comptime FX_KIND_COUNT = 7
# The PREDICT queries of ExponentialSmoothing (core/schema/forecast_x.json "query").
comptime FX_QUERY_HW_FORECAST = 1
comptime FX_QUERY_HW_SCORE = 2
comptime FX_QUERY_HW_LEVEL = 3
comptime FX_QUERY_HW_TREND = 4
comptime FX_QUERY_HW_SEASON = 5
# ExponentialSmoothing's packed time-major components (3 x cl float32, the fit's `b1`, the `components` member of its
# model file `mojolearn-holtwinters-1`): EXPORT by name and IMPORT (lane lack-a3: the model file's save and load,
# core/archive_member_forecast.mojo). Not a public attribute (level_ / trend_ / season_ are made from it).
comptime FX_BLOCK_HW_COMPONENTS = MEMBER_BLOCK_FAMILY + 10
# Task T17 (2026-12-22): the intermediate results made at their first read after a fit (by name only; their own range,
# 30 .. 33, so no other block of this member shares a number): GARCH's resid_ / std_resid_ (arch's resid, std_resid)
# and ExponentialSmoothing's fittedvalues_ / resid_ (statsmodels' HoltWintersResults fittedvalues / resid, underscored as this class's other fitted attributes are). Both pairs live in b6 (the
# first result, then the second), made together at the first read of either (the `made` bit below) and dropped by the
# next fit, import or load. A caller who never reads them pays nothing: nothing is computed, stored or downloaded.
comptime FX_BLOCK_GARCH_RESID = MEMBER_BLOCK_FAMILY + 30
comptime FX_BLOCK_GARCH_STD_RESID = MEMBER_BLOCK_FAMILY + 31
comptime FX_BLOCK_HW_FITTEDVALUES = MEMBER_BLOCK_FAMILY + 32
comptime FX_BLOCK_HW_RESID = MEMBER_BLOCK_FAMILY + 33
# the `made` bit of the pair in b6 (ExponentialSmoothing's components use bits 1, 2, 4)
comptime _MADE_PAIR = 8
# Lane w1116: ExponentialSmoothing's initial_state_ (series x (seasonal_periods + 2) float32: the level, the trend and
# the seasonal_periods seasons the recurrence starts from), by name only, made at its first read after a fit
# (`_hw_initial_block`) and kept in b7 until the next fit, import or load. The fit keeps nothing for it: a caller who
# never reads it pays nothing, and the first read fits the kept endog once more with the start states asked
# (TSA_OP_HW_FIT's fifth address), which answers the same fit's own words.
comptime FX_BLOCK_HW_INITIAL = MEMBER_BLOCK_FAMILY + 34
comptime _MADE_INITIAL = 16
# The PREDICT query of GARCH (core/schema/forecast_x.json "simulate").
comptime FX_QUERY_GARCH_SIMULATE = 1
#: PREDICT query of Croston's predict_interval(h, level) (core/schema/forecast_x.json)
comptime FX_QUERY_CROSTON_INTERVAL = 1
#: the interval results' blocks (`ForecastIntervals`), by name only
comptime _BLOCK_INTERVAL = MEMBER_BLOCK_FAMILY + FL_BLOCK_OFFSET
# XS_GARCH_SIMULATE's modes (sequence/garch_sim.mojo GSIM_MODE_SIMULATE / _FORECAST; named here so the member does
# not import a kernel module)
comptime _GSIM_SIMULATE = 0
comptime _GSIM_FORECAST = 1
# GARCH forecast's `method` codes (core/schema/forecast_x.json: 'analytic' 0, 'simulation' 1)
comptime _GARCH_SIMULATION = 1
comptime _GARCH_BOOTSTRAP = 2
# its `output` codes: 'variance' 0, 'mean' 1, 'residual_variance' 2
comptime _GARCH_OUTPUT_MEAN = 1
# what a bootstrap adds to XS_GARCH_SIMULATE's density word (sequence/garch_sim.mojo GSIM_BOOTSTRAP)
comptime _GSIM_BOOTSTRAP = 4
comptime _SCALAR_WORDS = 7
comptime _BLOCK_SERIES = MEMBER_BLOCK_FAMILY
# THE SAVE WALK (lane w723a): the state's float32 result lists b1 .. b6 as they are (+0 .. +5) and its int64 words (+6),
# in the walk by index and at IMPORT only (40 .. 46: no other block of this member has these numbers)
comptime _BLOCK_RESULT = MEMBER_BLOCK_FAMILY + 40
comptime _BLOCK_RESULT_I64 = MEMBER_BLOCK_FAMILY + 46
# lane untangle-nn (2026-12-09): THE SERIES IMPORT's block codes (FX_BLOCK_HW_COMPS / _STATS / _FLAGS) and THE SERIES
# FIT's flag (FX_FIT_SERIES_GIVEN), with their notes, moved UNCHANGED to sequence/forecast_x_words.mojo (imported in
# the import block above)
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _HW = "mojolearn ExponentialSmoothing: "
comptime _INT_MAX = 9223372036854775807


struct ForecastXSlot(Copyable, Movable, Defaultable):
    """One state. The float32 result lists b1 .. b6 hold, by kind (module note FITTED BLOCKS): Croston b1 mean_;
    GARCH b1 params_, b2 scale_, b3 conditional_volatility_, b4 the stored forecast (s x fh), b5
    loglikelihood_; VAR b1 params, b2 sigma_u, b3 resid, b4 intercept, b5 coefs, b6 fittedvalues; STL b1 seasonal, b2
    trend, b3 weights, b4 resid; ExponentialSmoothing b1 the packed time-major components (3 x cl), b2 the statistics
    (sse, alpha, beta, gamma: 4 x ts_num), b3 / b4 / b5 the series-major level_ / trend_ / season_ (made at their first
    EXPORT). `i32` ExponentialSmoothing's flags (n_iter, criterion: 2 x ts_num); `i64` GARCH's n_iter_, VAR's [neqs]
    and STL's config (11 words), the last two kept from NEW (and rewritten by each fit)."""
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var fitted: Bool
    var words: List[Float64]
    var series: List[Float32]
    var batch: Int
    var n: Int
    var b1: List[Float32]
    var b2: List[Float32]
    var b3: List[Float32]
    var b4: List[Float32]
    var b5: List[Float32]
    var b6: List[Float32]
    var i32: List[Int32]
    var i64: List[Int64]
    # GARCH: the stored forecast's horizon (Python's `_fc` width); VAR: the lag order p; HW: seasonal_periods
    var width: Int
    # ExponentialSmoothing: which of level_ / trend_ / season_ were made since the fit (bits 1, 2, 4)
    var made: Int
    # ExponentialSmoothing on a TSA_HAS_RESIDENT route: the resident components' handle (0 none)
    var resident: Int
    var scalars: List[Float64]
    # Croston's last interval call's results (V4; `_croston_interval`)
    var intervals: ForecastIntervals
    # ExponentialSmoothing's initial_state_ (V6, lane w1116; `_hw_initial_block`): empty until its first read
    var b7: List[Float32]
    # GARCH fitted on a series in a hand-off slot (V8; `_kept_at`): its series, its volatility and its stored forecast in
    # slots of the state's own, in that order; `series`, b3 and b4 then stay empty until a host reader asks (`_kept_home`).
    # Croston fitted so with prediction_intervals: its conformity scores, b2 then empty. Empty for every other fit
    var there: List[ArcPointer[MemberLeft]]
    # the numbers such a fit answers and every later call of the state reads (V8; `_first_at`): Croston's mean_, GARCH's
    # params_, in a slot of the state's own, so that a predict sends none; b1 is then empty until a host reader asks
    # (`_first_home`). Empty for every other fit
    var first: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.first = List[ArcPointer[MemberLeft]]()
        self.intervals = ForecastIntervals()
        self.kind = 0
        self.fitted = False
        self.words = List[Float64]()
        self.series = List[Float32]()
        self.batch = 0
        self.n = 0
        self.b1 = List[Float32]()
        self.b2 = List[Float32]()
        self.b3 = List[Float32]()
        self.b4 = List[Float32]()
        self.b5 = List[Float32]()
        self.b6 = List[Float32]()
        self.i32 = List[Int32]()
        self.i64 = List[Int64]()
        self.width = 0
        self.made = 0
        self.resident = 0
        self.scalars = List[Float64]()
        self.b7 = List[Float32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as ForecastXStore
# / _slot_address / _lookup / the store half of _mint and of _free (same lock, same handle words, same refusals; FREE
# returns the resident copy first, then the state's lists are freed after the unlock). V3: the store became
# MemberStoreTable[ForecastXSlot] (generation / live moved from the slot to the store's cell); name and version moved
# together.
# V1 (lane P3-N-FCST): the first layout (THE RULE, core/shared_slot.mojo: a layout change bumps the name and version).
# V2 (audit-p3-n-fcst): the same fields, read differently (GARCH words 6 with the density; `i64` holds VAR's neqs and
# STL's config): a V1 state read by this code would answer a wrong block, so the two never share a store.
# V4: ForecastXSlot gained `intervals`; Croston's words hold its interval settings, its b2 the conformity scores.
# V5: GARCH's words hold its mean's settings and its power after the density.
# V6 (lane w1116): ForecastXSlot gained `b7`, ExponentialSmoothing's initial_state_.
# V7 (lane w1146): `intervals`' layout changed (sequence/forecast_levels.mojo ForecastIntervals' `there` and `place`).
# V8 (lane w1180): ForecastXSlot gained `there` and `first`.
comptime _STORE = MemberStore[ForecastXSlot, "MojolearnForecastXMemberStoreV8", 8, "forecaster", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[ForecastXSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _drop_results(slot: _SlotP):
    """Every fitted list of the state (the series and the scalars included); the resident handle is the caller's."""
    slot[].fitted = False
    slot[].there = List[ArcPointer[MemberLeft]]()
    slot[].first = List[ArcPointer[MemberLeft]]()
    slot[].intervals = ForecastIntervals()
    slot[].series = List[Float32]()
    slot[].batch = 0
    slot[].n = 0
    slot[].b1 = List[Float32]()
    slot[].b2 = List[Float32]()
    slot[].b3 = List[Float32]()
    slot[].b4 = List[Float32]()
    slot[].b5 = List[Float32]()
    slot[].b6 = List[Float32]()
    slot[].b7 = List[Float32]()
    slot[].i32 = List[Int32]()
    slot[].i64 = List[Int64]()
    slot[].width = 0
    slot[].made = 0
    slot[].scalars = List[Float64]()


def _release_resident(slot: _SlotP, call: _CallP) raises:
    """Return the Holt-Winters resident components through the state's own route (the entry that minted them: a
    state's route is fixed at its construction). Once per refit or free of a state that minted them."""
    if slot[].resident != 0:
        var handle = slot[].resident
        slot[].resident = 0
        tsa_hw_resident_release_run(call[].route, handle)


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state has no results
    and no resident handle)."""
    var state = ForecastXSlot()
    state.kind = Int(words[0])
    state.words = words^
    return _STORE.mint(state^)


def _free(handle: Int, call: _CallP) raises:
    """FREE: the resident copy returned through the state's route (outside the store's lock: a device call), then
    the slot released under the lock."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(handle))
    _release_resident(slot, call)
    try:
        _ = _STORE.release(handle)  # the state's lists are freed here, after the store's unlock
    except problem:
        # the lookup above found it live: the store's refusal here is a concurrent FREE that took it first, which the
        # old body skipped silently (its `if live and generation` test) -- the same here; any other error propagates
        # (audit store-rollout: was a bare except that hid every error)
        if String(problem) != MEMBER_STORE_GONE:
            raise problem^


# ---------------------------------------------------------------- shared readings


def _class(kind: Int) -> String:
    """The public class of a kind (Croston's three: `{estimator}`, the class the caller made, which the C library
    fills on the raise edge: lane AUDIT-P3-M-FCST SHARED NEED A)."""
    if kind == FX_KIND_GARCH:
        return "GARCH"
    if kind == FX_KIND_VAR:
        return "VAR"
    if kind == FX_KIND_STL:
        return "STL"
    if kind == FX_KIND_HW:
        return "ExponentialSmoothing"
    return "{estimator}"


def _croston(kind: Int) -> Bool:
    return kind == FX_KIND_CROSTON_CLASSIC or kind == FX_KIND_CROSTON_OPTIMIZED or kind == FX_KIND_CROSTON_SBA


def _croston_name(kind: Int) -> String:
    """The public class of a Croston kind, the name its refusals give (never the shared base class's)."""
    if kind == FX_KIND_CROSTON_OPTIMIZED:
        return String("CrostonOptimized")
    if kind == FX_KIND_CROSTON_SBA:
        return String("CrostonSBA")
    return String("CrostonClassic")


from core.member_call_words import (  # the method's keywords, packed by the schema: every keyword when any was given
    member_option_at as _option, member_option_count as _options, member_option_int as _option_int, member_query as _query,
)


def _option_seed(call: _CallP, k: Int) -> Int:
    """A seed packed SPLIT32 at option words k (low 32 bits) and k + 1 (high 32 bits) (forecast_x.json GARCH forecast /
    simulate `seed`: Python's int() masked to 64 bits, exact; parity-wiring, lane seeds W9: one float64 option word
    rounded every seed above 2**53), 0 when the call carries no options."""
    if _options(call) <= k + 1:
        return 0
    var low = UInt64(Int(_option(call, k))) & UInt64(0xFFFFFFFF)
    var high = UInt64(Int(_option(call, k + 1))) & UInt64(0xFFFFFFFF)
    return Int(bitcast[DType.int64]((high << 32) | low))


from core.member_refusals import member_not_fitted, member_whole_views as _whole


def _dense_in(view: MemberMatrix, what: String, estimator: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host float32 view")


def _dst(call: _CallP, rows: Int, cols: Int, method: String) raises:
    """The output buffer of a method writing rows x cols float32 (a vector of `rows * cols` values is taken in
    either orientation: one row or one column): refused in words otherwise."""
    ref d = call[].dst
    var host = d.home == MEMBER_HOME_HOST and d.dtype == MEMBER_F32 and d.offset == 0
    var dense = d.stride == d.cols or d.rows <= 1
    var exact = d.rows == rows and d.cols == cols
    var vector = (rows == 1 or cols == 1) and (d.rows == 1 or d.cols == 1) and d.rows * d.cols == rows * cols
    if not host or not dense or not (exact or vector) or (rows * cols > 0 and d.data == 0):
        raise Error("ValueError: " + method + " writes " + String(rows) + " x " + String(cols)
            + " float32 values; the output buffer is " + String(d.rows) + " x " + String(d.cols))


def _copy(src: Int, dst: Int, count: Int):
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src), count=count)


def _scalars(slot: _SlotP, w3: Int, w4: Int, w5: Int, w6: Int):
    slot[].scalars = [Float64(slot[].kind), Float64(slot[].batch), Float64(slot[].n), Float64(w3), Float64(w4),
                      Float64(w5), Float64(w6)]


def _no_attribute(estimator: String, name: String) -> String:
    """Python's refusal of an attribute the object does not have (before its fit, or the fit's result object's
    attribute asked of the estimator): "'<Class>' object has no attribute '<name>'"."""
    return "AttributeError: '" + estimator + "' object has no attribute '" + name + "'"


# ---------------------------------------------------------------- Croston (kinds 0-2)


def _croston_fit(slot: _SlotP, call: _CallP, forecast: Bool) raises:
    """fit(y, X=None) (bindings/xseq_forecast_native_door.mojo `_croston_fit`): X refused in the door's words; the
    series checked by the RUN's own check; one `forecast_run_croston` (the variant is the kind). `forecast`:
    forecast(y, h)'s fit, whose h and output are checked BEFORE the fit is committed (the door's
    `_forecast_operation` stages the fit and commits it only after its predict returned: a refused h keeps the
    previous fit)."""
    var estimator = _croston_name(slot[].kind)
    _whole(call, estimator)
    if call[].x.rows > 0:
        # (statsforecast's Croston models declare `uses_exog = False` and never read the X they are given: refused, not ignored)
        raise Error("ValueError: " + estimator + ": the model has no exogenous part, so X would change nothing: give X=None"
            + " (ARIMA, VAR and GARCH take exogenous regressors)")
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member fits without sample weights")
    if not call[].y.given():
        raise Error("TypeError: " + estimator + ".fit() missing 1 required positional argument: 'y'")
    _dense_in(call[].y, "the series y (series x observations)", estimator)
    var batch = call[].y.rows
    var n = call[].y.cols
    forecast_run_croston_check_n(n, estimator)
    var mean = StoredAnswer(call[].route, call[].y.data < 0, batch, 1)  # (lane w1180: where the series lies)
    forecast_run_croston(call[].route.entry, call[].y.data, mean.address(), batch, n, slot[].kind)
    if forecast:
        # the predict's checks of the staged fit (`_croston_predict`: h, then the output), before the commit
        forecast_run_croston_check_h(Int(_option(call, 0)), estimator + ".forecast")
        _dst(call, batch, Int(_option(call, 0)), estimator + ".forecast")
    # prediction_intervals=(n_windows, h): the absolute errors of the forecasts of the last windows of the series, each
    # made from the observations before it (statsforecast's `_conformity_scores`), kept for the intervals' calls
    var windows = 0
    var steps = 0
    var scores = StoredAnswer()  # (lane w1180: in a slot where the series lies in one)
    if len(slot[].words) == 5:
        steps = Int(slot[].words[4])
        if n < 2 * steps + 1:
            raise Error("ValueError: Prediction intervals settings require at least " + String(2 * steps + 1)
                + " samples, serie has " + String(n) + ".")
        windows = min(Int(slot[].words[3]), (n - 1) // steps)
        scores = StoredAnswer(call[].route, call[].y.data < 0, batch, windows * steps)
        forecast_run_croston_scores(call[].route.entry, call[].y.data, scores.address(), batch, n, slot[].kind, windows,
                                    steps)
    # a refused fit keeps the previous one (the door commits its staged fields only at the end)
    _drop_results(slot)
    swap(slot[].b1, mean.words)
    swap(slot[].first, mean.there)
    swap(slot[].b2, scores.words)
    swap(slot[].there, scores.there)
    slot[].batch = batch
    slot[].n = n
    _scalars(slot, windows, steps, 0, 0)
    slot[].fitted = True


def _croston_interval(slot: _SlotP, call: _CallP, method: String, at: Int, fitted: Bool, commit: Bool) raises:
    """predict_interval(h, level) and forecast_interval(y, h, level, fitted) (the results: `ForecastIntervals`): the
    flat forecast, its conformal bounds from the fit's scores and, with `fitted`, the forecast from each prefix of
    `call.y` with its normal bounds. `commit` False only checks the call's words (before a fit is made). Option words:
    [0] h, the levels' count and values from `at`."""
    var who = _croston_name(slot[].kind) + "." + method
    if _options(call) < 1:
        raise Error("TypeError: " + who + "() missing 1 required positional argument: 'h'")
    var h = Int(_option(call, 0))
    if h < 1:
        raise Error("ValueError: " + who + ": h must be a whole number of at least 1, got " + String(h))
    var levels = forecast_levels(call[].params, _options(call), at, who)
    if len(levels) > 0:
        if len(slot[].words) != 5:
            raise Error("ValueError: " + who + ": You have to instantiate the class with `prediction_intervals` to "
                + "calculate them: prediction_intervals=(n_windows, h)")
        if h > Int(slot[].words[4]):
            raise Error("ValueError: " + who + ": h is " + String(h) + " but prediction_intervals calibrates "
                + String(Int(slot[].words[4])) + " steps")
    if not commit:
        return
    var batch = slot[].batch
    var n = slot[].n
    var count = len(levels)
    # (lane w1180) made in slots where the series of this fit lies in one, or the fit left its scores in one
    var there = call[].y.data < 0 or len(slot[].there) > 0
    var made = ForecastIntervals(call[].route, batch, h, n, count, fitted) if there else ForecastIntervals(
        batch, h, n, count, fitted)
    forecast_run_croston_forecast(call[].route.entry, _first_at(slot), made.address(FL_MEAN), batch, h)
    if count > 0:
        var windows = Int(slot[].scalars[3])
        var places = forecast_run_croston_places(levels, windows, slot[].words[1] != 0.0)
        var scores = member_x_word(slot[].there[0][].slot.view()) if len(slot[].there) > 0 else Int(slot[].b2.unsafe_ptr())
        forecast_run_croston_conformal(call[].route.entry, _first_at(slot), scores,
                                       Int(places.unsafe_ptr()), made.address(FL_LO), made.address(FL_HI), batch,
                                       windows, Int(slot[].scalars[4]), h, count)
        _ = len(places)  # read through its address above
    if fitted:
        var z = forecast_level_quantiles(levels)
        forecast_run_croston_fitted(call[].route.entry, call[].y.data, Int(z.unsafe_ptr()), made.address(FL_FITTED),
                                    made.address(FL_FITTED_LO), made.address(FL_FITTED_HI), batch, n, slot[].kind,
                                    count)
        _ = len(z)  # read through its address above
    slot[].intervals = made^


def _croston_predict(slot: _SlotP, call: _CallP, method: String) raises:
    """predict(h, X=None, level=None) (`_croston_predict`; `level` is the schema's refusal, X Python's "Unused"):
    every row of the forecast its series' mean."""
    if _options(call) < 1:
        raise Error("TypeError: " + _croston_name(slot[].kind) + "." + method + "() missing 1 required positional argument: 'h'")
    if not slot[].fitted:
        # Python's guard before the arguments are read (bindings/xseq_forecast_native_door.mojo `xseq_forecast` step
        # 3: `classical_require_fitted`, classical_exceptions_door.mojo:82, with type(model).__name__)
        raise Error("NotFittedError: This {estimator} instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using predict.")
    var h = Int(_option(call, 0))
    forecast_run_croston_check_h(h, _croston_name(slot[].kind) + "." + method)
    _dst(call, slot[].batch, h, _croston_name(slot[].kind) + "." + method)
    if h > 0:
        forecast_run_croston_forecast(call[].route.entry, _first_at(slot), call[].dst.data, slot[].batch, h)


# ---------------------------------------------------------------- GARCH (kind 3)

#: arch's refusal (`GARCH._check_forecasting_method`)
comptime _GARCH_NO_ANALYTIC = ("ValueError: Analytic forecasts not available for horizon > 1 when power != 2")
#: the NEW words before the tails: [4] the mean (core/schema/forecast_x.json), [5] the density, [6] the power, [7]
#: hold_back (-1 None), [8] the form of lags (0 None, 1 a list, 2 a number), [9] the list's count, [10] the number,
#: [11..13] x's header, [14] the list's rank, [15] rescale; then the list and its extents, then x's float32 values
comptime _GARCH_WORDS = 16
comptime _GARCH_MEAN_LS = 2
comptime _GARCH_MEAN_AR = 3
comptime _GARCH_MEAN_ARX = 4
comptime _GARCH_MEAN_HAR = 5
comptime _GARCH_MEAN_HARX = 6


@always_inline
def _at(values: List[Float32]) -> Int:
    """The host address of a list the caller names again after its last use through it."""
    return Int(values.unsafe_ptr())


@always_inline
def _a_series(values: List[Float32]) -> MemberMatrix:
    """The view of a fitted list with one word a series."""
    return MemberMatrix(_at(values), len(values), 1)


def _garch_check_lags(w: _F64P, mean: Int) raises:
    """A list of lags' rules at construction, arch's: whole numbers of at least 1; the first and last lags of the
    windows as two rows for a 'har' mean, no window a sum or a difference of the others (each window an edge between the
    observation before its first and its last: independent when the edges close no loop)."""
    var count = Int(w[unsafe_offset=9])
    if count < 1:
        raise Error("ValueError: lags must be an integer of at least 0 or a non-empty list of integers of at least 1")
    for i in range(count):  # small-loop(the lags)
        var lag = w[unsafe_offset=_GARCH_WORDS + i]
        if lag != floor(lag):
            raise Error("TypeError: lags must be an integer or a list of integers")
        if not (lag >= 1.0 and lag < 16777216.0):
            raise Error("ValueError: the lags of GARCH's mean are at least 1")
    if w[unsafe_offset=14] != 2.0:
        return
    if mean != _GARCH_MEAN_HAR and mean != _GARCH_MEAN_HARX:
        raise Error("ValueError: lags must be an integer of at least 0 or a list of integers of at least 1; the "
            + "first and last lags of windows, two rows, are for mean 'har' or 'harx'")
    if w[unsafe_offset=_GARCH_WORDS + count] != 2.0:
        raise Error("ValueError: a table of lags has two rows, the first and the last lag of each window")
    var windows = count // 2
    var points = List[Int]()
    var group = List[Int]()
    for j in range(windows):  # small-loop(the lag windows)
        var first = Int(w[unsafe_offset=_GARCH_WORDS + j])
        var last = Int(w[unsafe_offset=_GARCH_WORDS + windows + j])
        if last < first:
            raise Error("ValueError: a window's last lag is at least its first")
        var ends: List[Int] = [first - 1, last]
        var at: List[Int] = [-1, -1]
        for e in range(2):  # small-loop(a window's two ends)
            for k in range(len(points)):  # small-loop(the ends seen)
                if points[k] == ends[e]:
                    at[e] = k
            if at[e] < 0:
                at[e] = len(points)
                points.append(ends[e])
                group.append(len(group))
        var kept = group[at[0]]
        var joined = group[at[1]]
        if kept == joined:
            raise Error("ValueError: lags contains redundant entries")
        for k in range(len(group)):  # small-loop(the ends seen)
            if group[k] == joined:
                group[k] = kept


def _garch_table_windows(w: List[Float64], mut made: GarchMeanRun):
    """The windows of a two-row table of lags, ascending by their first lag, then their last."""
    var windows = Int(w[9]) // 2
    for j in range(windows):  # small-loop(the lag windows)
        var lo = Int(w[_GARCH_WORDS + j]) - 1
        var hi = Int(w[_GARCH_WORDS + windows + j])
        var at = len(made.lo)
        while at > 0 and (made.lo[at - 1] > lo or (made.lo[at - 1] == lo and made.hi[at - 1] > hi)):
            at -= 1
        made.lo.insert(at, lo)
        made.hi.insert(at, hi)


def _garch_mean(w: List[Float64], n: Int, admitting: Bool = False) raises -> GarchMeanRun:
    """The general form of the state's settings over series of n observations: the power, hold_back (at least the
    longest lag, as arch raises it), the windows of the lags (an 'ar' lag l is the observation l steps back, a 'har' one
    the mean of the l last observations; both ascending, as arch orders them) and x, a row an observation. `admitting`:
    a fit or a loaded state, which reads x for a value that is not finite; the state's later calls read the same words."""
    var made = GarchMeanRun()
    made.power = Float32(w[6])
    var kind = Int(w[4])
    var averaged = kind == _GARCH_MEAN_HAR or kind == _GARCH_MEAN_HARX
    var listed = w[8] == 1.0
    var count = Int(w[9]) if listed else (Int(w[10]) if w[8] == 2.0 else 0)
    if not listed and count >= n:
        raise Error("ValueError: lags must be smaller than the number of observations (" + String(n) + "), got "
            + String(count))
    if listed and w[14] == 2.0:
        _garch_table_windows(w, made)
        count = 0
    var lags = List[Int]()
    for i in range(count):  # small-loop(the lags)
        var lag = Int(w[_GARCH_WORDS + i]) if listed else i + 1
        var at = len(lags)
        while at > 0 and lags[at - 1] >= lag:
            at -= 1
        if at < len(lags) and lags[at] == lag:
            if averaged:
                continue
            raise Error("ValueError: lags contains redundant entries")
        lags.insert(at, lag)
    for i in range(len(lags)):  # small-loop(the lags)
        made.lo.append(0 if averaged else lags[i] - 1)
        made.hi.append(lags[i])
    made.hold = max(Int(w[7]), made.longest())
    if made.hold >= n:
        raise Error("ValueError: GARCH.fit: the largest lag and hold_back must be smaller than the number of "
            + "observations (" + String(n) + "), got " + String(made.hold))
    if w[11] != 0.0:
        # a vector is one regressor, a value an observation
        var rows = Int(w[12])
        made.kx = Int(w[13])
        if rows == 1 and made.kx == n:
            rows = n
            made.kx = 1
        if rows != n:
            raise Error("ValueError: x must be nobs by n, where nobs is the same as the number of elements in y; got "
                + String(rows) + " rows for " + String(n) + " observations")
        var tail = Int(w[9]) + Int(w[14]) if listed else 0  # the lags and their extents
        made.x = member_words_take_f32(Int(w.unsafe_ptr()), _GARCH_WORDS + tail, n * made.kx)
        if admitting and not host_all_finite_f32(_F32P(unsafe_from_address=_at(made.x)), n * made.kx):
            raise Error("ValueError: GARCH: x holds a non-finite value")
    made.general = made.hold > 0 or made.regressors() > 0 or made.power != Float32(2.0)
    return made^


def _garch_steps_x(call: _CallP, at: Int, steps: Int, kx: Int, method: String) raises -> List[Float32]:
    """The regressors a call gives for its `steps` steps (option words [at ..] the header, the values after the words
    before them), steps x kx: required with a mean that has regressors, refused without."""
    var given = _options(call) > at + 2 and _option(call, at) != 0.0
    if not given:
        if kx > 0:
            raise Error("TypeError: x is None but the model contains exogenous variables. GARCH." + method
                + " needs their values, one row a step")
        return List[Float32]()
    if kx == 0:
        raise Error("TypeError: x is not None but the model does not contain any exogenous variables.")
    var rows = Int(_option(call, at + 1))
    var cols = Int(_option(call, at + 2))
    if kx == 1 and rows == 1:  # a vector: one regressor, a value a step
        rows = cols
        cols = 1
    if rows != steps or cols != kx:
        raise Error("ValueError: GARCH." + method + ": x must hold " + String(steps) + " rows of " + String(kx)
            + " regressors, got " + String(rows) + " x " + String(cols))
    if _options(call) < at + 3 + member_words_f32_slots(rows * cols):
        raise Error("mojolearn: internal error (please report it): x's option words end before its data")
    var values = member_words_take_f32(call[].params, at + 3, rows * cols)
    if not host_all_finite_f32(_F32P(unsafe_from_address=_at(values)), rows * cols):
        raise Error("ValueError: GARCH." + method + ": x holds a non-finite value")
    return values^


def _first_at(slot: _SlotP) -> Int:
    """Where the operations read a Croston fit's mean_ or a GARCH fit's params_: the state's own slot's address word, or a
    host address."""
    if len(slot[].first) > 0:
        return member_x_word(slot[].first[0][].slot.view())
    return _at(slot[].b1)


def _first_home(slot: _SlotP) raises:
    """`_first_at`'s words for a reader on the host (the attribute, a saved model, GARCH's residuals), brought home at the
    first such read; the slot stays for the calls to come. Two length tests for a fit on host words."""
    if len(slot[].first) == 0 or len(slot[].b1) > 0:
        return
    ref h = slot[].first[0][].slot
    var home = List[Float32](length=h.rows * h.cols, fill=0.0)
    member_handoff_read(h, _at(home))
    slot[].b1 = home^


def _garch_params_width(slot: _SlotP) -> Int:
    """params_' columns, wherever they lie."""
    if len(slot[].first) > 0:
        return slot[].first[0][].slot.cols
    return len(slot[].b1) // slot[].batch if slot[].batch > 0 else 0


def _kept_at(slot: _SlotP, which: Int) -> Int:
    """Where the operations read what a GARCH fit keeps: its series (0), its volatility (1) or its forecast (2), as the
    address word of the state's own slot or as a host address."""
    if len(slot[].there) > which:
        return member_x_word(slot[].there[which][].slot.view())
    if which == 0:
        return _at(slot[].series)
    return _at(slot[].b3) if which == 1 else _at(slot[].b4)


def _kept_home(slot: _SlotP, which: Int) raises:
    """`_kept_at`'s words for a reader on the host (y_, conditional_volatility_, resid_, a saved model): those of a slot
    brought home at the first such read, once a fit, counted. One compare for a fit on host words."""
    if len(slot[].there) <= which:
        return
    var held = len(slot[].series) if which == 0 else (len(slot[].b3) if which == 1 else len(slot[].b4))
    if held > 0:
        return
    ref h = slot[].there[which][].slot
    var home = List[Float32](length=h.rows * h.cols, fill=0.0)
    member_handoff_read(h, _at(home))
    if which == 0:
        slot[].series = home^
    elif which == 1:
        slot[].b3 = home^
    else:
        slot[].b4 = home^


def _there_home(slot: _SlotP, block: Int) raises:
    """What an export of the block `block` reads of the state's slots, brought home: of a GARCH fit `_kept_at`'s three, of a
    Croston fit its conformity scores. Called where the state holds slots."""
    if slot[].kind != FX_KIND_GARCH:
        if block == _BLOCK_RESULT + 1 and len(slot[].b2) == 0:
            ref s = slot[].there[0][].slot
            var home = List[Float32](length=s.rows * s.cols, fill=0.0)
            member_handoff_read(s, _at(home))
            slot[].b2 = home^
        return
    var k = block - MEMBER_BLOCK_FAMILY
    var pair = block == FX_BLOCK_GARCH_RESID or block == FX_BLOCK_GARCH_STD_RESID
    if pair:
        _first_home(slot)
    if block == _BLOCK_SERIES or (pair and (slot[].made & _MADE_PAIR) == 0):
        _kept_home(slot, 0)
    if k == 2 or block == _BLOCK_RESULT + 2 or (pair and (slot[].made & _MADE_PAIR) == 0):
        _kept_home(slot, 1)
    if k == 5 or block == _BLOCK_RESULT + 3:
        _kept_home(slot, 2)


def _garch_run(slot: _SlotP, call: _CallP, y: Int, var own: List[ArcPointer[MemberLeft]], batch: Int, n: Int,
               horizon: Int, mut mean: GarchMeanRun) raises:
    """The door's `_garch_fit` after its checks (`fit` made them on the caller's y; a refit reads the stored series,
    which passed them at its fit: the same verdict, so not scanned again): the fit and forecast at `horizon` (at
    least 1: the callers check it) and the published attributes, replaced only once the kernel returned (a refused
    or failed run keeps the previous fit, as the door's staged commit does). `y` is series-major batch x n float32, in
    host words, or in the slot `own` holds (lane w1180): the volatility and the forecast are then left in slots too.
    `mean` is the settings' form the caller read (`_garch_mean`)."""
    var h = horizon
    ref w = slot[].words
    var p = Int(w[1])
    var o = Int(w[2])
    var q = Int(w[3])
    var dist = Int(w[5])
    if n - mean.hold < 10:
        raise Error("ValueError: GARCH.fit: each series needs at least 10 observations after the first "
            + String(mean.hold) + ", which lags or hold_back leaves out")
    if h > 1 and mean.power != Float32(2.0):
        raise Error(_GARCH_NO_ANALYTIC)
    var searched = 1 + p + o + q + (1 if w[4] != 0.0 else 0) + mean.regressors() + garch_dist_shapes(dist)
    if searched > GARCH_NP_GENERAL:
        raise Error("ValueError: GARCH.fit estimates at most " + String(GARCH_NP_GENERAL) + " parameters; the mean, the "
            + "volatility and the distribution have " + String(searched))
    if searched > GARCH_NP_PLAIN:
        mean.general = True  # the plain form's rows hold fewer
    # mu, the mean's other coefficients, omega, alpha[p], gamma[o], beta[q], the density's shapes (arch's order)
    var params = StoredAnswer(call[].route, y < 0, batch, forecast_run_garch_width(p, o, q, dist, mean.regressors()))
    var info = List[Float32](length=batch * 4, fill=0.0)
    var sigma = StoredAnswer(call[].route, y < 0, batch, n)
    var forecast = StoredAnswer(call[].route, y < 0, batch, h)
    var words = forecast_run_garch_words(batch, n, h, p, o, q, w[4] != 0.0)
    # the density word (nothing for 'normal': the door's 7-word form, so the normal fit's bits are the door's)
    forecast_run_garch_dist(words, dist)
    forecast_run_garch(call[].route.entry, y, params.address(), _at(info), sigma.address(), forecast.address(), words, mean,
                       _at(mean.x))
    _ = len(mean.x)  # read through its address above
    var loglik = List[Float32](length=batch, fill=0.0)
    var iterations = List[Int64](length=batch, fill=Int64(0))
    xseq_column_copy_f32(_F32P(unsafe_from_address=Int(info.unsafe_ptr())),
                         _F32P(unsafe_from_address=Int(loglik.unsafe_ptr())), batch, 4, 0)
    xseq_column_copy_i64(_F32P(unsafe_from_address=Int(info.unsafe_ptr())),
                         _I64P(unsafe_from_address=Int(iterations.unsafe_ptr())), batch, 4, 1)
    _ = len(info)  # read through its address by the two copies above
    slot[].fitted = False
    slot[].b1 = List[Float32]()
    slot[].first = List[ArcPointer[MemberLeft]]()  # (a refit at a longer horizon: the fit before it goes)
    swap(slot[].b1, params.words)
    swap(slot[].first, params.there)
    if y < 0:
        own.append(sigma.there[0].copy())
        own.append(forecast.there[0].copy())
    slot[].there = own^
    swap(slot[].b3, sigma.words)  # (empty lists where the two lie in slots)
    swap(slot[].b4, forecast.words)
    slot[].b5 = loglik^
    slot[].i64 = iterations^
    # task T17: the previous fit's resid_ / std_resid_ go with it (made again at their next read)
    slot[].b6 = List[Float32]()
    slot[].made = 0
    slot[].width = h
    slot[].batch = batch
    slot[].n = n
    _scalars(slot, p, o, q, dist)
    slot[].fitted = True


def _garch_fit(slot: _SlotP, call: _CallP) raises:
    """fit(y, horizon=1) (`_garch_fit`): the series kept (Python's `_y`, read again by a longer forecast)."""
    var estimator = String("GARCH")
    _whole(call, estimator)
    if call[].x.rows > 0:
        raise Error("TypeError: GARCH.fit() takes a series y and no X")
    if call[].weights.rows > 0:
        raise Error("TypeError: a GARCH member fits without sample weights")
    if not call[].y.given():
        raise Error("TypeError: GARCH.fit() missing 1 required positional argument: 'y'")
    _dense_in(call[].y, "the series y (series x observations)", estimator)
    var batch = call[].y.rows
    var n = call[].y.cols
    var horizon = _option_int(call, 0, 1)
    forecast_run_garch_check_horizon(horizon, "fit")
    forecast_run_garch_check_n(n)
    var count = batch * n
    var there = call[].y.data < 0  # (lane w1180: the series lies in a slot of the caller's, and is tested there)
    if there:
        forecast_run_garch_check_finite(member_handoff_finite(call[].route, member_word_view(call[].y.data, batch, n)))
    else:
        forecast_run_garch_check_finite(host_all_finite_f32(_F32P(unsafe_from_address=call[].y.data), count))
    # the series Python keeps as `_y` (read again by a longer forecast): the state's copy, kept once the run returned; in
    # a slot of the state's own where the caller's is one, which goes when the fit returns
    var kept = List[Float32](length=0 if there else count, fill=0.0)
    var own = List[ArcPointer[MemberLeft]]()
    var scales = List[Float32](length=batch, fill=Float32(1.0))
    var mean = _garch_mean(slot[].words, n, True)
    var rescaled = slot[].words[15] != 0.0
    if there and rescaled:
        own.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, batch, n))))
    elif there:
        own.append(ArcPointer(MemberLeft(member_handoff_copy(call[].route, call[].y))))
    var y = member_x_word(own[0][].slot.view()) if there else _at(kept)
    if rescaled:
        # arch's rescale=True: the model is estimated on, and answers for, the scaled series
        forecast_run_garch_scale(call[].route.entry, call[].y.data, _at(mean.x), _at(scales), y, batch, n,
                                 slot[].words[4] != 0.0, mean)
        _ = len(mean.x)  # read through its address above
    elif not there:
        _copy(call[].y.data, y, count)
    _garch_run(slot, call, y, own^, batch, n, horizon, mean)
    slot[].b2 = scales^
    slot[].series = kept^


def _garch_sim_words(slot: _SlotP, sims: Int, length: Int, extra: Int, mode: Int, seed: Int) -> List[Int]:
    """XS_GARCH_SIMULATE's words for this fitted state (sequence/xseq_forecast_run.mojo
    `forecast_run_garch_simulate_words`): its orders and density from the NEW words."""
    ref w = slot[].words
    return forecast_run_garch_simulate_words(slot[].batch, sims, length, Int(w[1]), Int(w[2]), Int(w[3]), extra, mode,
                                             Int(w[5]), seed)


def _garch_answer(slot: _SlotP, call: _CallP, variances: Int, h: Int, output: Int, mean: GarchMeanRun) raises:
    """forecast's answer from the residual variances at `variances` (series x h; a host address or a slot's word): arch's
    `mean` or `variance`, whose h steps read the mean's lags and the caller's x (`XS_GARCH_MEAN`), into the call's dst.
    The other of the two is not asked (0)."""
    var future = _garch_steps_x(call, 6, h, mean.kx, "forecast")
    var b = slot[].batch
    var first = output == _GARCH_OUTPUT_MEAN
    var width = _garch_params_width(slot)
    forecast_run_garch_mean(call[].route.entry, _kept_at(slot, 0), _first_at(slot), variances, _at(future),
                            call[].dst.data if first else 0, 0 if first else call[].dst.data, b, slot[].n, h, width, mean)
    _ = len(future)  # read through its address above


def _garch_forecast(slot: _SlotP, call: _CallP) raises:
    """forecast(horizon=1, method='analytic', simulations=1000, seed=0), horizon a whole number of at least 1 (both
    methods: `forecast_run_garch_check_horizon`). 'analytic' (the GARCH branch of `_forecast_operation`): the stored
    forecast's first `horizon` columns; a horizon longer than the stored one refits the stored series at that horizon
    first, as Python does. 'simulation' (arch's `ARCHModelResult.forecast(method='simulation')`): `simulations` paths
    from the fitted end state (the stored series and conditional_volatility_, params_), the variance forecast their
    mean; 'bootstrap' the same with innovations drawn from the fit's standardized residuals. `output`: arch's
    `residual_variance` (that forecast), `variance` (the series': the same without lags in the mean) or `mean`. Series
    x horizon."""
    if not slot[].fitted:
        raise Error("NotFittedError: This GARCH instance is not fitted yet. Call 'fit' with appropriate arguments "
            + "before using forecast.")
    var h = _option_int(call, 0, 1)
    forecast_run_garch_check_horizon(h, "forecast")
    var method = _option_int(call, 1, 0)
    var output = _option_int(call, 5, 0)
    # the mean's own forecast is asked by its output, or by the variance of a series whose mean has lags
    var mean = _garch_mean(slot[].words, slot[].n)
    var answered = output == _GARCH_OUTPUT_MEAN or (output == 0 and len(mean.lo) > 0)
    if not answered:
        # neither the residuals' variance nor a series' without lags reads the future regressors: x is not asked, and a
        # given one is checked and leaves the answer as it is, as in arch
        if _options(call) > 8 and _option(call, 6) != 0.0:
            _ = _garch_steps_x(call, 6, h, mean.kx, "forecast")
    if method == _GARCH_SIMULATION or method == _GARCH_BOOTSTRAP:
        var sims = _option_int(call, 2, 1000)
        if sims < 1:
            raise Error("ValueError: GARCH.forecast: simulations must be >= 1")
        if method == _GARCH_BOOTSTRAP and slot[].n - mean.hold <= 100:
            raise Error("ValueError: start must include more than 100 observations")
        var b = slot[].batch
        _dst(call, b, h, "GARCH.forecast")
        # the paths' values and variances (arch's `.simulations`) stay where the operation makes them: the mean over them is
        # the answer, or (`answered`) what the answer is made of, in a slot where the answer is one
        var folded = StoredAnswer(call[].route, call[].dst.data < 0, b, h) if answered else StoredAnswer()
        var words = _garch_sim_words(slot, sims, h, slot[].n, _GSIM_FORECAST, _option_seed(call, 3))
        if method == _GARCH_BOOTSTRAP:
            words[8] += _GSIM_BOOTSTRAP
            mean.general = True
        elif words[8] > 1:
            mean.general = True  # the plain form draws the normal and the Student-t alone
        forecast_run_garch_simulate(call[].route.entry, _first_at(slot), _kept_at(slot, 0), _kept_at(slot, 1), 0, 0,
                                    folded.address() if answered else call[].dst.data, words, mean, _at(mean.x))
        if answered:
            _garch_answer(slot, call, folded.address(), h, output, mean)
        _ = folded.given()  # written and read through its address above
        _ = len(mean.x)
        return
    if h > 1 and mean.power != Float32(2.0):
        raise Error(_GARCH_NO_ANALYTIC)
    if h > slot[].width:
        # the stored series refitted at the longer horizon (the door's `_garch_fit(model, fields, (y, h))`): every
        # fitted attribute is replaced, as Python's; the series itself is read, never replaced
        var own = List[ArcPointer[MemberLeft]]()
        if len(slot[].there) > 0:
            own.append(slot[].there[0].copy())
        _garch_run(slot, call, _kept_at(slot, 0), own^, slot[].batch, slot[].n, h, mean)
    var width = min(h, slot[].width)
    _dst(call, slot[].batch, width, "GARCH.forecast")
    if answered:
        var kept = StoredAnswer(call[].route, len(slot[].there) > 0 or call[].dst.data < 0, slot[].batch, width)
        answer_first_steps(call[].route, _kept_at(slot, 2), kept.address(), slot[].batch, width, slot[].width)
        _garch_answer(slot, call, kept.address(), width, output, mean)
        _ = kept.given()  # written and read through its address above
        return
    # the first `width` steps of every series (the usual call: the whole stored forecast, the fit's horizon)
    answer_first_steps(call[].route, _kept_at(slot, 2), call[].dst.data, slot[].batch, width, slot[].width)


def _garch_simulate(slot: _SlotP, call: _CallP) raises:
    """simulate(nobs, burn=500, simulations=1, seed=0) (arch's `arch_model(...).simulate(params, nobs, burn)` with
    the fitted params_, `simulations` paths per series): dst (series * simulations) x nobs the simulated values (path
    s of series b on row b * simulations + s), the method's second output (`call.y`, when the caller asks it) their
    conditional volatility. The variance starts at the unconditional omega / (1 - persistence) (omega when the
    persistence is >= 1, as arch) and the first `burn` steps are dropped (sequence/garch_sim.mojo)."""
    if _options(call) < 1:
        raise Error("TypeError: GARCH.simulate() missing 1 required positional argument: 'nobs'")
    if not slot[].fitted:
        raise Error("NotFittedError: This GARCH instance is not fitted yet. Call 'fit' with appropriate arguments "
            + "before using simulate.")
    var nobs = Int(_option(call, 0))
    var burn = _option_int(call, 1, 500)
    var sims = _option_int(call, 2, 1)
    if nobs < 1 or burn < 0 or sims < 1:
        raise Error("ValueError: GARCH.simulate: nobs >= 1, burn >= 0 and simulations >= 1 (nobs=" + String(nobs)
            + ", burn=" + String(burn) + ", simulations=" + String(sims) + ")")
    var rows = slot[].batch * sims
    _dst(call, rows, nobs, "GARCH.simulate")
    ref second = call[].y
    var into = 0  # (the volatility not asked: it stays where the operation makes it)
    if second.given():
        var exact = second.rows == rows and second.cols == nobs
        if (not second.dense_host(MEMBER_F32)) or not exact:
            raise Error("ValueError: GARCH.simulate writes its volatility as " + String(rows) + " x " + String(nobs)
                + " float32 values; the second output buffer is " + String(second.rows) + " x " + String(second.cols))
        into = second.data
    var mean = _garch_mean(slot[].words, slot[].n)
    # arch reads x for the burnt steps too: nobs + burn rows
    var x = _garch_steps_x(call, 5, nobs + burn, mean.kx, "simulate")
    var words = _garch_sim_words(slot, sims, nobs, burn, _GSIM_SIMULATE, _option_seed(call, 3))
    if words[8] > 1:
        mean.general = True  # the plain form draws the normal and the Student-t alone
    forecast_run_garch_simulate(call[].route.entry, _first_at(slot), 0, 0, call[].dst.data, into, 0, words, mean, _at(x))
    _ = len(x)


def _garch_resid_block(slot: _SlotP, which: Int) raises -> Int:
    """GARCH's resid_ (which 0) or std_resid_ (which 1), series x observations float32 (task T17: arch's `resid` and
    `std_resid`), made from the fitted series (y_), the mean of params_ (mu, column 0, with mean 'Constant'; 0 with
    'Zero') and conditional_volatility_ at the first read of either after a fit, kept in b6 (resid_ then std_resid_)
    until the next fit. The bodies are the fit's own (sequence/garch.mojo `garch_resid`, `garch_std_resid`); the state
    is host words on every column, so every column gives the same bits. Returns the address of the asked one.
    Cost: nothing for a caller who never reads them; one pass over series x observations at the first read, its
    independent elements split across the host's workers."""
    var b = slot[].batch
    var n = slot[].n
    var count = b * n
    if (slot[].made & _MADE_PAIR) == 0:
        var pair = List[Float32](length=2 * count, fill=0.0)
        var width = len(slot[].b1) // b if b > 0 else 0
        var has_mean = slot[].words[4] != 0.0
        var dst = _F32P(unsafe_from_address=Int(pair.unsafe_ptr()))
        var y = _F32P(unsafe_from_address=Int(slot[].series.unsafe_ptr()))
        var vol = _F32P(unsafe_from_address=Int(slot[].b3.unsafe_ptr()))
        var par = _F32P(unsafe_from_address=Int(slot[].b1.unsafe_ptr()))
        var mean = _garch_mean(slot[].words, n)
        var plain = mean.hold == 0 and mean.regressors() == 0
        if count > 0 and width > 0 and not plain:
            _garch_mean_resid(mean, dst, y, vol, par, b, n, width)
        elif count > 0 and width > 0:
            var tasks = host_predict_task_count_work(count, count)
            var chunk = host_predict_chunk(count, tasks)

            def task(unit: Int) {imm dst, imm y, imm vol, imm par, imm chunk, imm count, imm n, imm width,
                                 imm has_mean}:
                for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one task's elements)
                    var mu = par[unsafe_offset=(i // n) * width] if has_mean else Float32(0.0)
                    var r = garch_resid(y[unsafe_offset=i], mu)
                    dst[unsafe_offset=i] = r
                    dst[unsafe_offset=count + i] = garch_std_resid(r, vol[unsafe_offset=i])

            host_parallelize(task, tasks)
        slot[].b6 = pair^
        slot[].made |= _MADE_PAIR
    return Int(slot[].b6.unsafe_ptr()) + 4 * which * count


def _garch_mean_resid(mean: GarchMeanRun, dst: _F32P, y: _F32P, vol: _F32P, par: _F32P, b: Int, n: Int,
                      width: Int) raises:
    """`_garch_resid_block`'s pass with a regression mean or held-back observations, which have no residual (NaN, as
    arch gives)."""
    var nl = len(mean.lo)
    var kx = mean.kx
    var hold = mean.hold
    var count = b * n
    var table = List[Float32](length=max(2 * nl, 1), fill=0.0)
    for j in range(nl):  # small-loop(the lag windows)
        table[j] = Float32(mean.lo[j])
        table[nl + j] = Float32(mean.hi[j])
    var windows = _F32P(unsafe_from_address=_at(table))
    var x = _F32P(unsafe_from_address=_at(mean.x))
    var none = bitcast[DType.float32](UInt32(0x7FC00000))
    var tasks = host_predict_task_count_work(count, count * (1 + mean.longest() + kx))
    var chunk = host_predict_chunk(count, tasks)

    def task(unit: Int) {imm dst, imm y, imm vol, imm par, imm windows, imm x, imm chunk, imm count, imm n, imm width,
                         imm nl, imm kx, imm hold, imm none}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one task's elements)
            var s = i // n
            var t = i - s * n
            var r = none
            var z = none
            if t >= hold:
                var series = y.unsafe_offset(s * n)
                r = garch_resid(series[unsafe_offset=t],
                                garch_mean_at(series, x, windows, nl, kx, par.unsafe_offset(s * width), t))
                z = garch_std_resid(r, vol[unsafe_offset=i])
            dst[unsafe_offset=i] = r
            dst[unsafe_offset=count + i] = z

    host_parallelize(task, tasks)
    _ = len(table)  # read by the tasks through its address
    _ = len(mean.x)


# ---------------------------------------------------------------- VAR (kind 4)


#: VAR.fit's `ic` codes (core/schema/forecast_x.json; 0 none)
comptime _IC_AIC = 1
comptime _IC_BIC = 2
comptime _IC_HQIC = 3
comptime _IC_FPE = 4


def _var_select(call: _CallP, exog: Int, n: Int, k: Int, kx: Int, maxlags: Int, ic: Int) raises -> Int:
    """statsmodels' VAR.select_order as its fit calls it: the lag order 0 .. maxlags whose fit has the least criterion,
    the first of equal ones, every order fitted with a constant (whatever trend the fit then takes) on the same last
    n - maxlags observations. One fit a candidate on the state's own route, which answers one word: the log-determinant
    of the residuals' cross products (k x k), taken on that route (-inf of a singular one, which every criterion prefers,
    as numpy's slogdet has it)."""
    comptime kt = 1
    var best = -1
    var least = 0.0
    var nobs = n - maxlags
    var t = Float64(nobs)
    var over = Float64(k) * identical_log64(t)  # the maximum likelihood covariance is the products over nobs
    var cross = List[Float32](length=1, fill=0.0)
    for p in range(maxlags + 1):  # driver-loop: over the candidate lag orders
        var m = kt + kx + k * p
        var skip = maxlags - p
        var addresses: List[Int] = [call[].y.data + 4 * skip * k, Int(cross.unsafe_ptr()), 0, 0,
                                    0 if kx == 0 else exog + 4 * skip * kx]
        var ints: List[Int] = [n - skip, k, p, kt, kx, 1]
        _var_solved(entry_ref_call(call[].route.entry, XS_VAR_FIT, addresses, ints, List[Float64]()))
        var ld = Float64(cross[0]) - over
        var free = Float64(p * k * k + k * (kt + kx))
        var value: Float64
        if ic == _IC_AIC:
            value = ld + 2.0 / t * free
        elif ic == _IC_BIC:
            value = ld + identical_log64(t) / t * free
        elif ic == _IC_HQIC:
            value = ld + 2.0 * identical_log64(identical_log64(t)) / t * free
        else:
            # the log of the final prediction error ((nobs + m) / (nobs - m))^k det, the same order
            value = ld + Float64(k) * identical_log64((t + Float64(m)) / (t - Float64(m)))
        if best < 0 or value < least:
            best = p
            least = value
    return best


def _var_run(call: _CallP, y: Int, exog: Int, n: Int, k: Int, p: Int, kt: Int, kx: Int, mut params: List[Float32],
             mut sigma: List[Float32], mut resid: List[Float32]) raises:
    """One OLS fit (XS_VAR_FIT) into the three lists; a rank deficient design refused as numpy's LinAlgError."""
    var addresses: List[Int] = [y, Int(params.unsafe_ptr()), Int(sigma.unsafe_ptr()), Int(resid.unsafe_ptr())]
    var ints: List[Int] = [n, k, p, kt]
    if kx > 0:
        addresses.append(exog)
        ints.append(kx)
    _var_solved(entry_ref_call(call[].route.entry, XS_VAR_FIT, addresses, ints, List[Float64]()))


def _var_solved(code: Int) raises:
    if code:
        raise Error("LinAlgError: VAR.fit: the lagged design is rank deficient (Cholesky pivot of column "
            + String(code - 1) + ")")


def _var_fit(slot: _SlotP, call: _CallP) raises:
    """VAR(endog, exog=None).fit(maxlags=1, method='ols', ic=None, trend='c') (bindings/forecast_matrix_pyapi_door.mojo
    `_var_fit` and `_var_publish`): method / trend are refused by the schema in the door's words; endog is the
    constructor's array, lent as `call.y` (n_obs x n_variables), exog its second, in the state's words. `ic` chooses
    the lag order up to maxlags (`_var_select`). Python returns a VARResults; the C state answers its attributes and
    its forecast."""
    var estimator = String("VAR")
    _whole(call, estimator)
    if call[].x.rows > 0 or call[].weights.rows > 0:
        raise Error("TypeError: VAR.fit() takes no data: endog is the constructor's")
    # option words [0] maxlags, [1] trend (its terms: 0 'n', 1 'c', 2 'ct', 3 'ctt'), [2] ic, [3] 1 when maxlags is given
    # (None: 1, or the order search's default)
    var p = _option_int(call, 0, 1)
    var kt = _option_int(call, 1, 1)
    var ic = _option_int(call, 2, 0)
    if not call[].y.given():
        # a (0, n_variables) endog (its vector / no-column forms are the schema's construction refusal, `ndim_text`,
        # the door's `_var_initialize` words): Python's construction passes it and its fit refuses it here
        raise Error("ValueError: VAR.fit needs a matrix with 0 <= maxlags < observations")
    _dense_in(call[].y, "endog (n_obs x n_variables)", estimator)
    var n = call[].y.rows
    var k = call[].y.cols
    if p < 0 or p >= n:
        raise Error("ValueError: VAR.fit needs a matrix with 0 <= maxlags < observations")
    var kx = 0
    var exog = List[Float32]()
    if slot[].words[1] != 0.0:
        # a vector exog is one regressor, a row an observation
        var er = Int(slot[].words[2])
        kx = Int(slot[].words[3])
        if er == 1 and kx == n:
            er = n
            kx = 1
        if er != n or kx < 1:
            raise Error("ValueError: VAR: exog must hold one row for each of the " + String(n) + " observations, got "
                + String(er) + " x " + String(kx))
        exog = member_words_take_f32(Int(slot[].words.unsafe_ptr()), 4, n * kx)
    if ic != 0:
        # statsmodels' select_order: the largest order its regressions can estimate, and its default below it
        var largest = max((n - k - 1) // (1 + k), 0)
        if _option_int(call, 3, 0) == 0:
            p = min(Int(floor(12.0 * dsqrt64(dsqrt64(Float64(n) / 100.0)) + 0.5)), largest)
        elif p > largest:
            raise Error("ValueError: maxlags is too large for the number of observations and the number of equations. "
                + "The largest model cannot be estimated.")
        p = _var_select(call, Int(exog.unsafe_ptr()), n, k, kx, p, ic)
    var m = k * p + kt + kx
    if m < 1:
        raise Error("ValueError: VAR.fit: a model of no lag needs an intercept (trend 'c') or exog")
    var rows = n - p
    # the state's copy of endog (the door's `_endog`), kept with the results once the fit succeeded (a refused fit
    # keeps the previous results, as Python's VAR keeps its earlier VARResults)
    var kept = List[Float32](length=n * k, fill=0.0)
    _copy(call[].y.data, Int(kept.unsafe_ptr()), n * k)
    var params = List[Float32](length=m * k, fill=0.0)
    var sigma = List[Float32](length=k * k, fill=0.0)
    var resid = List[Float32](length=rows * k, fill=0.0)
    _var_run(call, Int(kept.unsafe_ptr()), Int(exog.unsafe_ptr()), n, k, p, kt, kx, params, sigma, resid)
    _ = len(exog)  # read through its address above
    var intercept = List[Float32](length=k, fill=0.0)
    var coefs = List[Float32](length=p * k * k, fill=0.0)
    var fitted = List[Float32](length=rows * k, fill=0.0)
    xseq_var_blocks(_F32P(unsafe_from_address=Int(params.unsafe_ptr())),
                    _F32P(unsafe_from_address=Int(kept.unsafe_ptr())),
                    _F32P(unsafe_from_address=Int(resid.unsafe_ptr())),
                    _F32P(unsafe_from_address=Int(intercept.unsafe_ptr())),
                    _F32P(unsafe_from_address=Int(coefs.unsafe_ptr())),
                    _F32P(unsafe_from_address=Int(fitted.unsafe_ptr())), p, kt + kx, k, rows)
    if kt == 0:
        for j in range(k):  # small-loop(the variables: no intercept row, the first row is exog's)
            intercept[j] = Float32(0.0)
    _drop_results(slot)
    slot[].series = kept^
    slot[].b1 = params^
    slot[].b2 = sigma^
    slot[].b3 = resid^
    slot[].b4 = intercept^
    slot[].b5 = coefs^
    slot[].b6 = fitted^
    slot[].i64 = [Int64(k)]  # neqs (VARResults.neqs; Python's VAR sets it at construction)
    slot[].batch = k
    slot[].n = n
    slot[].width = p
    _scalars(slot, p, kt, rows, rows - m)
    slot[].fitted = True


def _var_forecast(slot: _SlotP, call: _CallP) raises:
    """VARResults.forecast(y, steps) (`_var_forecast`): `steps` ahead from the last k_ar rows of X (the history,
    rows x neqs float32); dst steps x neqs."""
    if not slot[].fitted:
        # every forecaster's words before its fit (statsmodels' VAR had no forecast before fit: an AttributeError)
        raise Error("NotFittedError: This VAR instance is not fitted yet. Call 'fit' with appropriate arguments "
            + "before using forecast.")
    if not call[].x.given():
        raise Error("TypeError: VAR.forecast() missing 1 required positional argument: 'y'")
    if _options(call) < 1:
        raise Error("TypeError: VAR.forecast() missing 1 required positional argument: 'steps'")
    _whole(call, "VAR")
    _dense_in(call[].x, "the history y (rows x neqs)", "VAR")
    var steps = Int(_option(call, 0))
    var k = slot[].batch
    var p = slot[].width
    var kt = Int(slot[].scalars[4])
    if steps < 0:
        # the schema's words (core/schema/forecast_x.json VAR forecast steps "min")
        raise Error("ValueError: VAR.forecast: steps must be a whole number of at least 0, got " + String(steps))
    if call[].x.cols != k or call[].x.rows < p:
        raise Error("ValueError: VAR.forecast: y must hold " + String(k) + " columns and at least " + String(p)
            + " rows (k_ar), got " + String(call[].x.rows) + " x " + String(call[].x.cols))
    _dst(call, steps, k, "VAR.forecast")
    var history = call[].x.data + (call[].x.rows - p) * k * 4
    var addresses: List[Int] = [history, Int(slot[].b1.unsafe_ptr()), call[].dst.data]
    var powers = max(kt - 1, 0)  # a trend's t and t t: rows of params before exog's, given as its first regressors
    var ints: List[Int] = [k, p, kt - powers, steps]
    # exog_future: option words [1..3] its header, its values after them (statsmodels' words when one is missing)
    var kx = len(slot[].b1) // k - kt - p * k
    var given = _options(call) > 3 and _option(call, 1) != 0.0
    if (kx > 0) != given:
        if kx > 0:
            raise Error("ValueError: Please provide an exog_future argument to the forecast method.")
        raise Error("ValueError: No exog in model, so no exog_future supported in forecast method.")
    var future = List[Float32]()
    if given:
        var er = Int(_option(call, 2))
        var ec = Int(_option(call, 3))
        if kx == 1 and er == 1:  # a vector: one regressor, a value a step
            er = ec
            ec = 1
        if er != steps:
            raise Error("ValueError: exog_future only has " + String(er) + " observations. It must have steps ("
                + String(steps) + ") observations.")
        if ec != kx:
            raise Error("ValueError: VAR.forecast: exog_future must hold the model's " + String(kx)
                + " regressors in its columns, got " + String(ec))
        if _options(call) < 4 + member_words_f32_slots(er * ec):
            raise Error("mojolearn: internal error (please report it): exog_future's option words end before its data")
        future = member_words_take_f32(call[].params, 4, er * ec)
    if powers > 0:
        # statsmodels counts on from the sample: the first step's t is n + 1, wherever y was taken from
        var wide = List[Float32](capacity=steps * (powers + kx))
        for s in range(steps):  # small-loop(the forecast steps)
            var at = Float32(slot[].n + 1 + s)
            wide.append(at)
            if powers > 1:
                wide.append(at * at)
            for e in range(kx):  # small-loop(the regressors)
                wide.append(future[s * kx + e])
        future = wide^
    if powers + kx > 0:
        addresses.append(Int(future.unsafe_ptr()))
        ints.append(powers + kx)
    _ = entry_ref_call(call[].route.entry, XS_VAR_FORECAST, addresses, ints, List[Float64]())
    _ = len(future)  # read through its address above


# ---------------------------------------------------------------- STL (kind 5)


def _stl_config(slot: _SlotP):
    """STL.config (forecast_matrix_pyapi_door.mojo `_stl_config`: the dict of the normalized settings, in its key
    order) as int64 words from the NEW words: period, seasonal, seasonal_deg, seasonal_jump, trend, trend_deg,
    trend_jump, low_pass, low_pass_deg, low_pass_jump, robust (1 / 0). Python stores each as `_integer` (int(),
    truncating) and robust as bool, at construction. Once per construction and per fit."""
    ref w = slot[].words
    slot[].i64 = [Int64(Int(w[1])), Int64(Int(w[2])), Int64(Int(w[7])), Int64(Int(w[11])), Int64(Int(w[3])),
                  Int64(Int(w[8])), Int64(Int(w[12])), Int64(Int(w[5])), Int64(Int(w[9])), Int64(Int(w[13])),
                  Int64(1 if w[10] != 0.0 else 0)]


def _stl_fit(slot: _SlotP, call: _CallP) raises:
    """STL(endog, ...).fit(inner_iter=None, outer_iter=None) (`_stl_fit`): the plan words in the door's order, one
    XS_STL; Python returns a DecomposeResult (observed, seasonal, trend, resid, weights), the C state answers them."""
    var estimator = String("STL")
    _whole(call, estimator)
    if call[].x.rows > 0 or call[].weights.rows > 0:
        raise Error("TypeError: STL.fit() takes no data: endog is the constructor's")
    if not call[].y.given() or call[].y.cols < 1:
        raise Error("ValueError: STL: endog must be (n_obs,) or (batch_size, n_obs)")
    _dense_in(call[].y, "endog (series x observations)", estimator)
    ref w = slot[].words
    var robust = w[10] != 0.0
    # inner_iter (option 0, given flag 1), outer_iter (option 2, given flag 3): None is statsmodels' default
    var inner = 2 if robust else 5
    var outer = 15 if robust else 0
    if _options(call) >= 4:
        if _option(call, 1) != 0.0:
            inner = Int(_option(call, 0))
        if _option(call, 3) != 0.0:
            outer = Int(_option(call, 2))
    var batch = call[].y.rows
    var n = call[].y.cols
    var count = batch * n
    # the state's copy of endog (DecomposeResult.observed), kept with the components once XS_STL returned
    var kept = List[Float32](length=count, fill=0.0)
    _copy(call[].y.data, Int(kept.unsafe_ptr()), count)
    var season = List[Float32](length=count, fill=0.0)
    var trend = List[Float32](length=count, fill=0.0)
    var weights = List[Float32](length=count, fill=0.0)
    var resid = List[Float32](length=count, fill=0.0)
    # batch, n, period, seasonal, trend, low_pass, the degree bits, the three jumps, inner, outer
    var plan: List[Int] = [batch, n, Int(w[1]), Int(w[2]), Int(w[3]), Int(w[5]),
                           Int(w[7]) + 2 * Int(w[8]) + 4 * Int(w[9]), Int(w[11]), Int(w[12]), Int(w[13]), inner, outer]
    var addresses: List[Int] = [Int(kept.unsafe_ptr()), Int(season.unsafe_ptr()), Int(trend.unsafe_ptr()),
                                Int(weights.unsafe_ptr()), Int(resid.unsafe_ptr())]
    _ = entry_ref_call(call[].route.entry, XS_STL, addresses, plan, List[Float64]())
    _drop_results(slot)
    _stl_config(slot)
    slot[].series = kept^
    slot[].b1 = season^
    slot[].b2 = trend^
    slot[].b3 = weights^
    slot[].b4 = resid^
    slot[].batch = batch
    slot[].n = n
    _scalars(slot, 0, 0, 0, 0)
    slot[].fitted = True


# ---------------------------------------------------------------- ExponentialSmoothing (kind 6)


def _hw_fit(slot: _SlotP, call: _CallP) raises:
    """ExponentialSmoothing(endog, ...).fit() (bindings/tsa_hw_native_door.mojo `hw_fit`, `_check_dims`,
    `_set_fitted`): endog lent as `call.y` (ts_num x n), the door's checks in its words and order, one
    `tsa_hw_fit_run`; the kernel's own refusals (cuML's constraints) are its words."""
    var estimator = String("ExponentialSmoothing")
    _whole(call, estimator)
    if call[].x.rows > 0 or call[].weights.rows > 0:
        raise Error("TypeError: ExponentialSmoothing.fit() takes no data: endog is the constructor's")
    ref w = slot[].words
    var ts_num = Int(w[4])
    if (call[].flags & FX_FIT_SERIES_GIVEN) != 0:
        ts_num = call[].y.rows  # THE SERIES FIT: a range of the batch (one compare for every other fit)
    var period = Int(w[2])
    if not call[].y.given() or call[].y.rows * call[].y.cols == 0:
        raise Error("ValueError: " + _HW + "endog is empty")
    _dense_in(call[].y, "endog (ts_num x n)", estimator)
    var rows = call[].y.rows
    var n = call[].y.cols
    if ts_num != rows:
        raise Error("ValueError: " + _HW + "initialized series count disagrees with data")
    if ts_num < 1 or n <= period or n - period > _INT_MAX // 12 // ts_num:
        raise Error("ValueError: Holt-Winters fitted extent is invalid")
    var cl = (n - period) * ts_num
    if not tsa_hw_route_fits(call[].route):
        raise Error("AttributeError: the forecast binding has no holtwinters_fit")
    # A SERIES RANGE OF A FIT OVER SEVERAL DEVICES (lane w1142; sequence/forecast_x_words.mojo FX_SERIES_THERE): its
    # components stay on its device as the state's resident copy, and the driver holds endog, so neither is copied here
    var there = (call[].flags & FX_SERIES_THERE) != 0
    # the state's copy of endog (the door's `_data`), kept with the fit once the kernel returned (a refused fit keeps
    # the previous one: the door commits only at the end)
    var kept = List[Float32](length=0 if there else rows * n, fill=0.0)
    if not there:
        _copy(call[].y.data, Int(kept.unsafe_ptr()), rows * n)
    # the three component blocks and the in-sample head (the predictions at t < 2 * period, from the fit's start
    # state: holtwinters_params.mojo `hw_packed_len`), which predict(start=0) reads (was NaN: the fit kept no start)
    var comps = List[Float32](length=0 if there else hw_packed_len(n, ts_num, period), fill=0.0)
    var stats = List[Float32](length=4 * ts_num, fill=0.0)
    var flags = List[Int32](length=2 * ts_num, fill=Int32(0))
    var made = tsa_hw_fit_run(call[].route, call[].y.data if there else Int(kept.unsafe_ptr()),
                              0 if there else Int(comps.unsafe_ptr()),
                              Int(stats.unsafe_ptr()), Int(flags.unsafe_ptr()), n, ts_num, period, Int(w[3]), Int(w[6]),
                              Int(w[1]), w[5])
    # the previous fit's resident components go with it (the door's next query misses and mints again)
    _release_resident(slot, call)
    _drop_results(slot)
    slot[].series = kept^
    slot[].b1 = comps^
    slot[].b2 = stats^
    slot[].i32 = flags^
    slot[].batch = ts_num
    slot[].n = n
    slot[].width = period
    _scalars(slot, period, 0, 0, 0)
    if there:
        slot[].resident = made  # the components' handle, the state's own from here (`_release_resident`)
    slot[].fitted = True


def _hw_handle(slot: _SlotP, call: _CallP) raises -> Int:
    """The handle of the state's resident components, made at its first query after a fit, on a TSA_HAS_RESIDENT route."""
    # THE FIRST-QUERY RACE (lane concurrency): the kind is MEMBER_GIL_FREE, so two door predicts of one state may
    # run at once with the GIL released; both used to see no resident copy, both minted one and one leaked. The
    # mint is published with one compare-exchange: the loser releases its own copy and queries the winner's.
    # One acquire load per query once minted (as the plain read before).
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].resident)))
    var handle = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if handle == 0:
        var made = tsa_hw_resident_prepare_run(call[].route, Int(slot[].b1.unsafe_ptr()), slot[].n, slot[].batch,
                                               slot[].width)
        var expected = Int64(0)
        if Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.ACQUIRE](
                word, expected, Int64(made)):
            handle = made
        else:
            tsa_hw_resident_release_run(call[].route, made)
            handle = Int(expected)
    return handle


def _hw_steps(slot: _SlotP, call: _CallP, start: Int, end: Int, target: Int, index: Int = -1) raises:
    """Steps [start, end) of every series, time-major ((end - start) x ts_num float32 at `target`, which the
    caller owns and keeps alive): the resident query on a TSA_HAS_RESIDENT route (`_hw_handle`; there `index` >= 0 asks
    that one series' steps, and `target` may be a hand-off slot's word), else the per-call in-sample prediction and / or
    forecast (the door's `hw_predict_fields`).
    (care-series, 2026-12-06: was a `mut whole: List` the callers then copied into dst; the whole-block calls now
    pass dst itself, and a forecast that starts at n writes straight to `target`, with no scratch and no copy.)"""
    var b = slot[].batch
    var n = slot[].n
    var period = slot[].width
    var steps = end - start
    var seasonal = Int(slot[].words[1])
    if tsa_hw_route_resident(call[].route):
        _ = tsa_hw_query_resident_run(call[].route, _hw_handle(slot, call), target, start, end, seasonal, index)
        return
    var comps = Int(slot[].b1.unsafe_ptr())
    if start == n:
        # forecast(h) and predict(n, end): the forecast is exactly the asked steps
        _ = tsa_hw_forecast_run(call[].route, comps, target, n, b, period, end - n, seasonal)
        return
    if start > n:
        var fc = List[Float32](length=(end - n) * b, fill=0.0)
        _ = tsa_hw_forecast_run(call[].route, comps, Int(fc.unsafe_ptr()), n, b, period, end - n, seasonal)
        _copy(Int(fc.unsafe_ptr()) + 4 * (start - n) * b, target, steps * b)
        # lane sfix-ts: `fc` is read through its address by the copy above; named again past it (AGENTS.md part 6:
        # a local is freed at its last named use), else the copy read freed storage: the CPU column's
        # ExponentialSmoothing.forecast(6) came back non-finite and predict(n, n + 6) differed from it
        _ = len(fc)
        return
    var k_in = min(end, n) - start
    _ = tsa_hw_predict_run(call[].route, comps, target, n, b, period, start, start + k_in, seasonal)
    if end > n:
        _ = tsa_hw_forecast_run(call[].route, comps, target + 4 * k_in * b, n, b, period, end - n, seasonal)


def _hw_answer(slot: _SlotP, call: _CallP, start: Int, end: Int, index: Int, method: String) raises:
    """Steps [start, end) into dst: the whole block (steps x ts_num; one series is steps x 1) computed straight into
    dst, which `_dst` checked first; one series' column (index >= 0) taken out on the device (lane w1142: the whole block
    came home for it), or on the CPU column through a scratch block and the door's `_shaped` column gather. (care-series:
    the whole-block answer was computed into scratch and copied.) A hand-off dst (MEMBER_DEVICE_DST_PREDICT, lane w1142)
    is written where it lies; under FX_SERIES_THERE it names no slot and the answer stays on this thread's device."""
    var b = slot[].batch
    var steps = end - start
    if call[].dst.home == MEMBER_HOME_HANDOFF:
        ref d = call[].dst
        if (not tsa_hw_route_resident(call[].route) or d.dtype != MEMBER_F32 or d.rows != steps
                or d.cols != (b if index < 0 else 1) or d.stride != d.cols or d.offset != 0):
            raise Error("ValueError: " + method + " writes " + String(steps) + " x " + String(b if index < 0 else 1)
                + " float32 values; the output buffer is " + String(d.rows) + " x " + String(d.cols))
        if (call[].flags & FX_SERIES_THERE) == 0:
            _hw_steps(slot, call, start, end, fold_x_word(d.data), index)
        elif index < 0:
            call[].value = Float64(tsa_hw_query_kept_run(call[].route, _hw_handle(slot, call), start, end,
                                                         Int(slot[].words[1])))
        else:
            raise Error("ValueError: " + method + " keeps the steps of every series of a range on its device, not of one")
        return
    if index >= 0 and tsa_hw_route_resident(call[].route):
        _dst(call, steps, 1, method)
        _hw_steps(slot, call, start, end, call[].dst.data, index)
        return
    if index < 0:
        _dst(call, steps, b, method)
        _hw_steps(slot, call, start, end, call[].dst.data)
        return
    _dst(call, steps, 1, method)
    var whole = List[Float32](length=steps * b, fill=0.0)
    _hw_steps(slot, call, start, end, Int(whole.unsafe_ptr()))
    xseq_column_copy_f32(_F32P(unsafe_from_address=Int(whole.unsafe_ptr())),
                         _F32P(unsafe_from_address=call[].dst.data), steps, b, index)
    _ = len(whole)  # read through its address above (AGENTS.md part 6)


def _hw_shaped(slot: _SlotP, call: _CallP, src: Int, steps: Int, index: Int, method: String) raises:
    """The door's `_shaped` over a time-major steps x ts_num block at `src`: one series' column (index >= 0), else
    the whole block (steps x ts_num; one series is steps x 1)."""
    var b = slot[].batch
    if index >= 0:
        _dst(call, steps, 1, method)
        xseq_column_copy_f32(_F32P(unsafe_from_address=src), _F32P(unsafe_from_address=call[].dst.data), steps, b,
                             index)
        return
    _dst(call, steps, b, method)
    _copy(src, call[].dst.data, steps * b)


def _given(call: _CallP, flag: Int) -> Bool:
    """Whether an `=None` keyword was given a value (its given flag, option word `flag`: the schema's
    none_flag_word); a call with no option words gave none."""
    return _options(call) > flag and _option(call, flag) != 0.0


def _hw_forecast(slot: _SlotP, call: _CallP) raises:
    """forecast(h=1, index=None) (`hw_forecast`): h (option 0), index (option 1, given flag 2)."""
    if not slot[].fitted:
        raise Error("ValueError: " + _HW + "fit() the model before forecast()")
    var h = _option_int(call, 0, 1)
    var given = _given(call, 2)
    var index = Int(_option(call, 1)) if given else -1
    var b = slot[].batch
    if h <= 0:
        # the schema's words (core/schema/forecast_x.json ExponentialSmoothing forecast h "min")
        raise Error("ValueError: ExponentialSmoothing.forecast: h must be a whole number of at least 1, got " + String(h))
    if given and (index < 0 or index >= b):
        raise Error("IndexError: " + _HW + "index outside series range")
    if h > _INT_MAX // 4 // b:
        raise Error("ValueError: Holt-Winters forecast extent exceeds native indexing bounds")
    _hw_answer(slot, call, slot[].n, slot[].n + h, index, "ExponentialSmoothing.forecast")


def _hw_index(k: Int, n: Int) -> Int:
    """A predict index as statsmodels counts it on its RangeIndex (`get_index_loc`): -k with k <= n is n - k (from the
    end of the sample), any other value as given (below -n the call refuses it). One compare per index, per call.
    This class is cuML's `ExponentialSmoothing`, which has no predict; predict(start, end) is Mojolearn's own
    (2026-09-15, the old door's docstring: "One-step-ahead predictions at times start to end - 1") and its end is
    the index it stops before, as cuML's ARIMA.predict ("end ... excluded"), where statsmodels' HoltWintersResults
    and ETSResults include end. Only the counting of a negative index follows statsmodels."""
    return n + k if k < 0 and -k <= n else k


def _hw_predict(slot: _SlotP, call: _CallP) raises:
    """predict(start=0, end=None, index=None) (`hw_predict`): start (option 0), end (option 1, given flag 2; None:
    n), index (option 3, given flag 4)."""
    if not slot[].fitted:
        raise Error("ValueError: " + _HW + "fit() the model before predict()")
    var n = slot[].n
    var b = slot[].batch
    var start = _option_int(call, 0, 0)
    var end = n
    if _given(call, 2):
        end = Int(_option(call, 1))
    var given = _given(call, 4)
    var index = Int(_option(call, 3)) if given else -1
    if start < -n:
        raise Error("KeyError: The `start` argument could not be matched to a location related to the index of the "
            + "data.")
    if end < -n:
        raise Error("KeyError: The `end` argument could not be matched to a location related to the index of the "
            + "data.")
    start = _hw_index(start, n)
    end = _hw_index(end, n)
    if start < 0 or end <= start:
        raise Error("ValueError: " + _HW + "need 0 <= start < end (start=" + String(start) + ", end=" + String(end)
            + ")")
    if given and (index < 0 or index >= b):
        raise Error("IndexError: " + _HW + "index input: " + String(index) + " outside of range [0, " + String(b)
            + ")")
    var steps = end - start
    if steps > _INT_MAX // 4 // b or (end > n and end - n > _INT_MAX // 4 // b):
        raise Error("ValueError: Holt-Winters prediction extent exceeds native indexing bounds")
    _hw_answer(slot, call, start, end, index, "ExponentialSmoothing.predict")


def _hw_score(slot: _SlotP, call: _CallP) raises:
    """score(index=None) (`hw_score`): every series' SSE (ts_num values), or one series' (one value)."""
    if not slot[].fitted:
        raise Error("ValueError: " + _HW + "fit() the model before score()")
    var b = slot[].batch
    var given = _given(call, 1)
    var sse = Int(slot[].b2.unsafe_ptr())
    if not given:
        _dst(call, b, 1, "ExponentialSmoothing.score")
        _copy(sse, call[].dst.data, b)
        return
    var index = Int(_option(call, 0))
    if index < 0 or index >= b:
        raise Error("IndexError: " + _HW + "index input: " + String(index) + " outside of range [0, " + String(b)
            + ")")
    _dst(call, 1, 1, "ExponentialSmoothing.score")
    _copy(sse + 4 * index, call[].dst.data, 1)


def _hw_component(slot: _SlotP, call: _CallP, which: Int, method: String) raises:
    """get_level / get_trend / get_season(index=None) (`hw_component`): the time-major component block ((n -
    seasonal_periods) x ts_num; one series' column with index)."""
    if not slot[].fitted:
        raise Error("ValueError: " + _HW + "fit() the model to get components")
    var b = slot[].batch
    var rows = slot[].n - slot[].width
    var given = _given(call, 1)
    var index = Int(_option(call, 0)) if given else -1
    if given and (index < 0 or index >= b):
        raise Error("IndexError: " + _HW + "index outside series range")
    var src = Int(slot[].b1.unsafe_ptr()) + 4 * which * rows * b
    _hw_shaped(slot, call, src, rows, index, method)


def _hw_component_block(slot: _SlotP, which: Int) raises -> Int:
    """The series-major level_ / trend_ / season_ (ts_num x rows), made from the packed components at its first
    EXPORT after a fit (Python's lazy `__getattr__` component, `hw_component(attribute=True)`), kept until the next
    fit. Returns its address."""
    var b = slot[].batch
    var rows = slot[].n - slot[].width
    var bit = 1 << which
    if (slot[].made & bit) == 0:
        # (not named `out`: a reserved argument convention, AGENTS.md part 6)
        var block = List[Float32](length=b * rows, fill=0.0)
        hw_component_gather(Int(slot[].b1.unsafe_ptr()), Int(block.unsafe_ptr()), which, rows, b)
        if which == 0:
            slot[].b3 = block^
        elif which == 1:
            slot[].b4 = block^
        else:
            slot[].b5 = block^
        slot[].made |= bit
    if which == 0:
        return Int(slot[].b3.unsafe_ptr())
    if which == 1:
        return Int(slot[].b4.unsafe_ptr())
    return Int(slot[].b5.unsafe_ptr())


def _hw_pair_block(slot: _SlotP, call: _CallP, which: Int) raises -> Int:
    """ExponentialSmoothing's fittedvalues_ (which 0) or resid_ (which 1), series x observations float32 (task T17:
    statsmodels' HoltWintersResults.fittedvalues, the one-step in-sample predictions, and resid = endog -
    fittedvalues), made at the first read of either after a fit and kept in b6 (fittedvalues, then resid) until the
    next fit, import or load. fittedvalues IS predict(0, n): the same body on the state's route (`_hw_steps`: the
    resident query of a GPU route, else the route's in-sample predict), so every column gives predict's bits; it is
    gathered from predict's time-major steps into the attribute's series-major rows. A model loaded from its file
    holds no endog: its fittedvalues are made, its resid is refused (AttributeError: the digest then leaves it out).
    Cost: nothing for a caller who never reads them; one in-sample predict and one pass over the series at the first
    read."""
    var b = slot[].batch
    var n = slot[].n
    var count = b * n
    var has_endog = len(slot[].series) == count
    if (slot[].made & _MADE_PAIR) == 0:
        var steps = List[Float32](length=count, fill=0.0)
        if count > 0:
            _hw_steps(slot, call, 0, n, Int(steps.unsafe_ptr()))
        var pair = List[Float32](length=(2 if has_endog else 1) * count, fill=0.0)
        var dst = _F32P(unsafe_from_address=Int(pair.unsafe_ptr()))
        var tm = _F32P(unsafe_from_address=Int(steps.unsafe_ptr()))
        var y = _F32P(unsafe_from_address=Int(slot[].series.unsafe_ptr()))
        if count > 0:
            var tasks = host_predict_task_count_work(count, count)
            var chunk = host_predict_chunk(count, tasks)

            def task(unit: Int) {imm dst, imm tm, imm y, imm chunk, imm count, imm n, imm b, imm has_endog}:
                for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one task's elements)
                    var fitted = tm[unsafe_offset=(i % n) * b + i // n]  # step t of series s, time-major t * b + s
                    dst[unsafe_offset=i] = fitted
                    if has_endog:
                        dst[unsafe_offset=count + i] = y[unsafe_offset=i] - fitted  # statsmodels' resid: endog - fittedvalues

            host_parallelize(task, tasks)
        _ = len(steps)  # read through `tm` above (AGENTS.md part 6)
        slot[].b6 = pair^
        slot[].made |= _MADE_PAIR
    if which == 1 and len(slot[].b6) != 2 * count:
        raise Error("AttributeError: ExponentialSmoothing: resid_ needs the fitted endog; a model loaded from its file "
            + "holds none (fittedvalues_ is there)")
    return Int(slot[].b6.unsafe_ptr()) + 4 * which * count


def _hw_initial_block(slot: _SlotP, call: _CallP) raises -> Int:
    """ExponentialSmoothing's initial_state_ (lane w1116), series x (seasonal_periods + 2) float32, row s: the level, the
    trend and the seasons of phases 0 .. seasonal_periods - 1 that series s's recurrence starts from. With
    initialization_method='estimated' they are the fit's own chosen l0, b0 and s_0 .. s_(f-1) at t = 0 (the parameters
    the fit minimises its squared one-step errors over, beside alpha, beta and gamma); with 'cuml' the heuristic
    seeds, from which that fit's recurrence starts at t = seasonal_periods.
    MADE AT THE FIRST READ after a fit, kept in b7 until the next fit, import or load: the fit keeps no start state
    (its packed components begin at t = seasonal_periods), so the first read fits the kept endog once more with the
    start states asked. The fit is a function of the endog and the settings alone, so this is the same fit and these
    are its own words. A model loaded from its file holds no endog and has no initial_state_ (AttributeError, as
    resid_). Cost: nothing for a caller who never reads it."""
    var b = slot[].batch
    var n = slot[].n
    var period = slot[].width
    var count = b * n
    var width = period + 2
    if (slot[].made & _MADE_INITIAL) == 0:
        if len(slot[].series) != count or count == 0:
            raise Error("AttributeError: ExponentialSmoothing: initial_state_ needs the fitted endog; a model loaded from "
                + "its file holds none")
        if not tsa_hw_route_fits(call[].route):
            raise Error("AttributeError: the forecast binding has no holtwinters_fit")
        ref w = slot[].words
        var comps = List[Float32](length=hw_packed_len(n, b, period), fill=0.0)
        var stats = List[Float32](length=4 * b, fill=0.0)
        var flags = List[Int32](length=2 * b, fill=Int32(0))
        var states = List[Float32](length=width * b, fill=0.0)
        _ = tsa_hw_fit_run(call[].route, Int(slot[].series.unsafe_ptr()), Int(comps.unsafe_ptr()),
                           Int(stats.unsafe_ptr()), Int(flags.unsafe_ptr()), n, b, period, Int(w[3]), Int(w[6]),
                           Int(w[1]), w[5], Int(states.unsafe_ptr()))
        _ = len(comps)
        _ = len(stats)
        _ = len(flags)
        # the operation's state-major words [k * b + s] into the attribute's series-major rows [s * width + k]
        var total = width * b
        var rows = List[Float32](length=total, fill=0.0)
        var dst = _F32P(unsafe_from_address=Int(rows.unsafe_ptr()))
        var src = _F32P(unsafe_from_address=Int(states.unsafe_ptr()))
        var tasks = host_predict_task_count_work(total, total)
        var chunk = host_predict_chunk(total, tasks)

        def task(unit: Int) {imm dst, imm src, imm chunk, imm total, imm width, imm b}:
            for i in range(unit * chunk, min((unit + 1) * chunk, total)):  # native data loop (one task's elements)
                dst[unsafe_offset=i] = src[unsafe_offset=(i % width) * b + i // width]
                # (series s = i // width and state k = i % width, read at the operation's [k * b + s])

        host_parallelize(task, tasks)
        _ = len(states)  # read through `src` above (AGENTS.md part 6)
        slot[].b7 = rows^
        slot[].made |= _MADE_INITIAL
    return Int(slot[].b7.unsafe_ptr())


# ---------------------------------------------------------------- fit, predict, export


def _fit(slot: _SlotP, call: _CallP) raises:
    var kind = slot[].kind
    if _croston(kind):
        # forecast(y, h, X=None, X_future=None, level=None, fitted=False) (`_forecast_operation`): fitted / level are
        # the schema's refusals at the fit stage; Croston's X and X_future are ignored, as Python's door ignores them
        if call[].fit_output == MEMBER_OP_PREDICT_STD:
            # forecast_interval(y, h, level, fitted): its words checked before the fit is made, X ignored as forecast's
            var fitted = _option_int(call, 2, 0) != 0
            _croston_interval(slot, call, String("forecast_interval"), 3, fitted, False)
            call[].x = MemberMatrix()
            _croston_fit(slot, call, False)
            _croston_interval(slot, call, String("forecast_interval"), 3, fitted, True)
            return
        var forecast = call[].fit_output == MEMBER_OP_PREDICT
        if call[].fit_output != 0 and not forecast:
            member_unsupported("Croston", call[].fit_output)
        if forecast and _options(call) < 1:
            # Python binds the arguments before the body runs: no fit without h
            raise Error("TypeError: " + _croston_name(kind) + ".forecast() missing 1 required positional argument: 'h'")
        if forecast:
            call[].x = MemberMatrix()
        # fix-csmoke audit (MEMBER_FIT_OUTPUT_HELD; was refused in every adapter: "the output of CrostonClassic.predict
        # is not sized before the call"): forecast(y, h) asked with NO dst writes its series x h forecast into words
        # held here (the size its own checks name: y's series, h) and appends them to the caller's result list; a
        # refused h still refuses before the fit is committed (`_croston_fit`). One allocation and one copy, once per
        # such call; a call given a dst pays one Bool
        var held = List[Float32]()
        var sink = 0
        if forecast and not call[].dst.given() and call[].result_sink != 0:
            var h_held = max(Int(_option(call, 0)), 0)
            held = List[Float32](length=max(call[].y.rows * h_held, 1), fill=0.0)
            call[].dst = MemberMatrix(Int(held.unsafe_ptr()), call[].y.rows, h_held, MEMBER_F32)
            sink = call[].result_sink
        _croston_fit(slot, call, forecast)
        if forecast:
            _croston_predict(slot, call, String("forecast"))
        if sink != 0:
            dense_f32_result(sink, call[].dst.rows, call[].dst.cols, Int(held.unsafe_ptr()))
            call[].dst = MemberMatrix()  # the held words are this frame's: never left named past the call
        _ = len(held)  # written through call.dst above
        return
    if call[].fit_output != 0:
        member_unsupported(_class(kind), call[].fit_output)
    if kind == FX_KIND_GARCH:
        _garch_fit(slot, call)
    elif kind == FX_KIND_VAR:
        _var_fit(slot, call)
    elif kind == FX_KIND_STL:
        _stl_fit(slot, call)
    else:
        _hw_fit(slot, call)


def _predict(slot: _SlotP, call: _CallP) raises:
    var kind = slot[].kind
    var query = _query(call)
    var garch_query = kind == FX_KIND_GARCH and query == FX_QUERY_GARCH_SIMULATE
    if _croston(kind) and query == FX_QUERY_CROSTON_INTERVAL:
        if not slot[].fitted:
            raise Error("NotFittedError: This {estimator} instance is not fitted yet. Call 'fit' with appropriate "
                + "arguments before using predict_interval.")
        _croston_interval(slot, call, String("predict_interval"), 1, False, True)
        return
    if kind != FX_KIND_HW and query != 0 and not garch_query:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class(kind) + " member answers no PREDICT query " + String(query))
    if _croston(kind):
        _croston_predict(slot, call, String("predict"))
    elif garch_query:
        _garch_simulate(slot, call)
    elif kind == FX_KIND_GARCH:
        _garch_forecast(slot, call)
    elif kind == FX_KIND_VAR:
        _var_forecast(slot, call)
    elif kind == FX_KIND_STL:
        # Python's STL and its DecomposeResult have no predict
        raise Error(_no_attribute("STL", "predict"))
    elif query == 0:
        _hw_predict(slot, call)
    elif query == FX_QUERY_HW_FORECAST:
        _hw_forecast(slot, call)
    elif query == FX_QUERY_HW_SCORE:
        _hw_score(slot, call)
    elif query == FX_QUERY_HW_LEVEL:
        _hw_component(slot, call, 0, String("ExponentialSmoothing.get_level"))
    elif query == FX_QUERY_HW_TREND:
        _hw_component(slot, call, 1, String("ExponentialSmoothing.get_trend"))
    elif query == FX_QUERY_HW_SEASON:
        _hw_component(slot, call, 2, String("ExponentialSmoothing.get_season"))
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExponentialSmoothing member answers PREDICT queries 1 .. 5, not "
            + String(query))


def _attribute_name(kind: Int, block: Int) -> String:
    """The public name of a by-name block of `kind` (for the refusal words), "" for a block the kind lacks."""
    var k = block - MEMBER_BLOCK_FAMILY
    if _croston(kind):
        return "mean_" if k == 1 else ""
    if kind == FX_KIND_GARCH:
        if k == 1:
            return "params_"
        if k == 2:
            return "conditional_volatility_"
        if k == 3:
            return "loglikelihood_"
        if k == 4:
            return "n_iter_"
        if k == 6:
            return "scale_"
        if block == FX_BLOCK_GARCH_RESID:
            return "resid_"
        if block == FX_BLOCK_GARCH_STD_RESID:
            return "std_resid_"
        return ""
    if kind == FX_KIND_VAR:
        if k == 1:
            return "params"
        if k == 2:
            return "coefs"
        if k == 3:
            return "intercept"
        if k == 4:
            return "sigma_u"
        if k == 5:
            return "resid"
        if k == 6:
            return "fittedvalues"
        if k == 7:
            return "neqs"
        return ""
    if kind == FX_KIND_STL:
        if k == 0:
            return "observed"
        if k == 1:
            return "seasonal"
        if k == 2:
            return "trend"
        if k == 3:
            return "resid"
        if k == 4:
            return "weights"
        if k == 5:
            return "config"
        return ""
    if k == 1:
        return "level_"
    if k == 2:
        return "trend_"
    if k == 3:
        return "season_"
    if k == 4:
        return "sse_"
    if k == 5:
        return "alpha_"
    if k == 6:
        return "beta_"
    if k == 7:
        return "gamma_"
    if k == 8:
        return "n_iter_"
    if k == 9:
        return "criterion_"
    if block == FX_BLOCK_HW_FITTEDVALUES:
        return "fittedvalues_"
    if block == FX_BLOCK_HW_RESID:
        return "resid_"
    if block == FX_BLOCK_HW_INITIAL:
        return "initial_state_"
    return ""


def _unfitted_attribute(kind: Int, block: Int) raises:
    """An attribute read before a fit, in Python's words: Croston / GARCH set theirs in fit ("'<Class>' object has
    no attribute ..."); VAR's and STL's live on fit's result object, which does not exist yet; ExponentialSmoothing's
    `__getattr__` refuses a lazy component "has no fitted component" and any other name "has no such attribute"
    (bindings/tsa_public_native_door.mojo:298-306, tsa_hw_native_door.mojo:684)."""
    var name = _attribute_name(kind, block)
    if kind == FX_KIND_HW:
        if block >= MEMBER_BLOCK_FAMILY + 1 and block <= MEMBER_BLOCK_FAMILY + 3:
            raise Error("AttributeError: ExponentialSmoothing has no fitted component")
        raise Error("AttributeError: ExponentialSmoothing has no such attribute")
    if kind == FX_KIND_STL and (block == MEMBER_BLOCK_FAMILY + 1 or block == MEMBER_BLOCK_FAMILY + 2):
        # Python's STL HAS `seasonal` and `trend` before a fit: its settings (the C state's parameters); the
        # components of these names are DecomposeResult's, which only fit makes
        raise Error("AttributeError: mojolearn core C API: STL." + name + " is DecomposeResult." + name
            + " (the component), made by fit(); the setting " + name + " is read with mojolearn_estimator_get_param")
    if name.byte_length() > 0:
        raise Error(_no_attribute(_class(kind), name))
    member_not_fitted(_class(kind))


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, valid until this state's next fit or free (module note FITTED BLOCKS). The state
    never borrows a fit buffer, so MEMBER_EXPORT_OWN has nothing to copy."""
    if (call[].flags & MEMBER_EXPORT_OWN) != 0 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        if not slot[].fitted:
            member_not_fitted(_class(slot[].kind))
        return
    var block = call[].block
    var kind = slot[].kind
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        block = _walk_at(kind, block)
    # the two read before a fit too, as Python's (set at construction): VAR.neqs and STL.config
    var settings = ((kind == FX_KIND_VAR and block == MEMBER_BLOCK_FAMILY + 7 and len(slot[].i64) == 1)
                    or (kind == FX_KIND_STL and block == MEMBER_BLOCK_FAMILY + 5 and len(slot[].i64) == 11))
    if settings:
        call[].dst = MemberMatrix(Int(slot[].i64.unsafe_ptr()), 1, len(slot[].i64), MEMBER_I64)
        call[].block = block
        call[].out_cols = _walk_count(kind)
        return
    if not slot[].fitted:
        if block == MEMBER_BLOCK_SCALARS or (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
            # the fitted shape's reading and the by-index walk (not a public attribute)
            member_not_fitted(_class(kind))
        _unfitted_attribute(kind, block)
    var b = slot[].batch
    var n = slot[].n
    if len(slot[].there) > 0:
        _there_home(slot, block)
    if len(slot[].first) > 0 and (block == MEMBER_BLOCK_FAMILY + 1 or block == _BLOCK_RESULT):
        _first_home(slot)  # (lane w1180: mean_, params_)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_SERIES:
        if _croston(kind):
            call[].dst = MemberMatrix(Int(slot[].series.unsafe_ptr()), 0, 0)
        elif kind == FX_KIND_VAR:
            call[].dst = MemberMatrix(Int(slot[].series.unsafe_ptr()), n, b)
        elif len(slot[].series) != b * n:
            # (lane lack-a3) an ExponentialSmoothing state loaded from its model file holds no endog (the file does
            # not save it; Python's loaded model has endog None): no words, never a view past the empty list
            call[].dst = MemberMatrix(Int(slot[].series.unsafe_ptr()), 0, 0)
        else:
            call[].dst = MemberMatrix(Int(slot[].series.unsafe_ptr()), b, n)
    elif block >= _BLOCK_RESULT and block <= _BLOCK_RESULT_I64:
        call[].dst = _result_view(slot, block)
    elif _croston(kind) and block >= _BLOCK_INTERVAL and block < _BLOCK_INTERVAL + FL_COUNT:
        slot[].intervals.settle(call[].dst.home == MEMBER_HOME_HANDOFF)
        call[].dst = slot[].intervals.view(block - _BLOCK_INTERVAL)
    elif kind == FX_KIND_HW and block >= FX_BLOCK_HW_COMPS and block <= FX_BLOCK_HW_FLAGS:
        # THE SERIES IMPORT's raw blocks (lane p1b2): views of the fit's own lists
        if block == FX_BLOCK_HW_COMPS and len(slot[].b1) == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this ExponentialSmoothing state's components "
                + "are on its device (FX_SERIES_THERE)")  # (a driver's own range, never a caller's state)
        if block == FX_BLOCK_HW_COMPS:
            # the three blocks' rows, then the head's 2 * period rows (`hw_packed_len`), b columns each
            call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), 3 * (n - slot[].width) + 2 * slot[].width, b)
        elif block == FX_BLOCK_HW_STATS:
            call[].dst = MemberMatrix(Int(slot[].b2.unsafe_ptr()), 4, b)
        else:
            call[].dst = MemberMatrix(Int(slot[].i32.unsafe_ptr()), 2, b, MEMBER_I32)
    elif kind == FX_KIND_GARCH and block == MEMBER_BLOCK_FAMILY + 5 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # rt4r2-walk (2026-12-08): by name only, the stored forecast (series x the fit's horizon) forecast(h) answers
        # from (`_garch_forecast` :614-620); core/schema/forecast_x.json forecast_, hashed by digest_
        call[].dst = MemberMatrix(Int(slot[].b4.unsafe_ptr()), b, slot[].width if len(slot[].b4) > 0 else 0)
    elif kind == FX_KIND_HW and block == FX_BLOCK_HW_COMPONENTS:
        # (lane lack-a3) the packed time-major components the fit keeps (the model file's `components`)
        call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), 1, len(slot[].b1))
    elif kind == FX_KIND_GARCH and (block == FX_BLOCK_GARCH_RESID or block == FX_BLOCK_GARCH_STD_RESID):
        # task T17: resid_ / std_resid_, made at their first read after a fit (`_garch_resid_block`)
        call[].dst = MemberMatrix(_garch_resid_block(slot, block - FX_BLOCK_GARCH_RESID), b, n)
    elif kind == FX_KIND_HW and (block == FX_BLOCK_HW_FITTEDVALUES or block == FX_BLOCK_HW_RESID):
        # task T17: fittedvalues_ / resid_, made at their first read after a fit (`_hw_pair_block`)
        call[].dst = MemberMatrix(_hw_pair_block(slot, call, block - FX_BLOCK_HW_FITTEDVALUES), b, n)
    elif kind == FX_KIND_HW and block == FX_BLOCK_HW_INITIAL:
        # lane w1116: initial_state_, made at its first read after a fit (`_hw_initial_block`)
        call[].dst = MemberMatrix(_hw_initial_block(slot, call), b, slot[].width + 2)
    elif kind == FX_KIND_HW and block == FX_BLOCK_HW_RESIDENT:
        # lane w1142: the resident components' handle (0: none made yet), for the driver that joins the ranges
        call[].dst = MemberMatrix(Int(Pointer(to=slot[].resident)), 1, 1, MEMBER_I64)
    elif _attribute_name(kind, block).byte_length() == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class(kind) + " member has no fitted block " + String(block))
    else:
        var k = block - MEMBER_BLOCK_FAMILY
        if _croston(kind):
            call[].dst = _a_series(slot[].b1)
        elif kind == FX_KIND_GARCH:
            if k == 1:
                call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), b, len(slot[].b1) // b if b > 0 else 0)
            elif k == 2:
                call[].dst = MemberMatrix(Int(slot[].b3.unsafe_ptr()), b, n)
            elif k == 3:
                call[].dst = _a_series(slot[].b5)
            elif k == 6:
                call[].dst = _a_series(slot[].b2)
            else:
                call[].dst = MemberMatrix(Int(slot[].i64.unsafe_ptr()), b, 1, MEMBER_I64)
        elif kind == FX_KIND_VAR:
            var p = slot[].width
            var rows = Int(slot[].scalars[5])
            if k == 1:
                call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), len(slot[].b1) // b, b)
            elif k == 2:
                call[].dst = MemberMatrix(Int(slot[].b5.unsafe_ptr()), p * b, b)
            elif k == 3:
                call[].dst = MemberMatrix(Int(slot[].b4.unsafe_ptr()), b, 1)
            elif k == 4:
                call[].dst = MemberMatrix(Int(slot[].b2.unsafe_ptr()), b, b)
            elif k == 5:
                call[].dst = MemberMatrix(Int(slot[].b3.unsafe_ptr()), rows, b)
            else:
                call[].dst = MemberMatrix(Int(slot[].b6.unsafe_ptr()), rows, b)
        elif kind == FX_KIND_STL:
            if k == 1:
                call[].dst = MemberMatrix(Int(slot[].b1.unsafe_ptr()), b, n)
            elif k == 2:
                call[].dst = MemberMatrix(Int(slot[].b2.unsafe_ptr()), b, n)
            elif k == 3:
                call[].dst = MemberMatrix(Int(slot[].b4.unsafe_ptr()), b, n)
            else:
                call[].dst = MemberMatrix(Int(slot[].b3.unsafe_ptr()), b, n)
        else:
            var rows = n - slot[].width
            if k <= 3:
                call[].dst = MemberMatrix(_hw_component_block(slot, k - 1), b, rows)
            elif k <= 7:
                call[].dst = MemberMatrix(Int(slot[].b2.unsafe_ptr()) + 4 * (k - 4) * b, b, 1)
            else:
                call[].dst = MemberMatrix(Int(slot[].i32.unsafe_ptr()) + 4 * (k - 8) * b, b, 1, MEMBER_I32)
    call[].block = block
    call[].out_cols = _walk_count(kind)


# ---------------------------------------------------------------- THE SAVE WALK (lane w723a)
# Every kind's walk carries its fitted words, and the import takes them back: nothing is fitted again. Before, GARCH's,
# VAR's, STL's and ExponentialSmoothing's walks held the series alone and the import refitted it from the state's
# settings, so what the fit was GIVEN was lost: a loaded STL fitted with fit(inner_iter=1, outer_iter=3) answered the
# default iterations' components, and a loaded GARCH fitted with fit(y, horizon=5) held one forecast step.


def _walk_count(kind: Int) -> Int:
    """The blocks of a kind's walk by index."""
    if _croston(kind):
        return 4  # scalars, no series, mean_, the conformity scores (empty without prediction_intervals)
    if kind == FX_KIND_GARCH:
        return 8  # scalars, y, params_, scale_, conditional_volatility_, the stored forecast, loglikelihood_, n_iter_
    if kind == FX_KIND_VAR:
        return 8  # scalars, endog, params, sigma_u, resid, intercept, coefs, fittedvalues
    if kind == FX_KIND_STL:
        return 6  # scalars, observed, seasonal, trend, weights, resid
    return 5  # scalars, endog, and the raw components, statistics and flags (`_hw_raw_import`)


def _walk_at(kind: Int, index: Int) raises -> Int:
    """The block name at walk `index`."""
    if index < 0 or index >= _walk_count(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _class(kind) + " state has " + String(_walk_count(kind))
            + " fitted blocks, not block " + String(index))
    if index == 0:
        return MEMBER_BLOCK_SCALARS
    if index == 1:
        return _BLOCK_SERIES
    if _croston(kind):
        return MEMBER_BLOCK_FAMILY + 1 if index == 2 else _BLOCK_RESULT + 1
    if kind == FX_KIND_HW:
        return FX_BLOCK_HW_COMPS + index - 2
    if kind == FX_KIND_GARCH:
        return _BLOCK_RESULT_I64 if index == 7 else _BLOCK_RESULT + index - 2  # b1 to b5, then the iteration counts
    return _BLOCK_RESULT + index - 2


def _result_view(slot: _SlotP, block: Int) -> MemberMatrix:
    """A fitted result list b1 .. b6 (`_BLOCK_RESULT` + 0 .. 5) or the int64 words, as one row; an empty list an empty
    block."""
    if block == _BLOCK_RESULT_I64:
        return walk_view_i64(slot[].i64, 1, len(slot[].i64))
    var k = block - _BLOCK_RESULT
    if k == 0:
        return walk_row_f32(slot[].b1)
    if k == 1:
        return walk_row_f32(slot[].b2)
    if k == 2:
        return walk_row_f32(slot[].b3)
    if k == 3:
        return walk_row_f32(slot[].b4)
    if k == 4:
        return walk_row_f32(slot[].b5)
    return walk_row_f32(slot[].b6)


def _result_import(slot: _SlotP, call: _CallP) raises:
    """One block of `_result_view` copied back in."""
    var est = _class(slot[].kind)
    slot[].fitted = False
    if call[].block == _BLOCK_RESULT_I64:
        slot[].i64 = walk_take_i64(call[].x, est, "integer results")
        return
    var words = walk_take_f32(call[].x, est, "results")
    var k = call[].block - _BLOCK_RESULT
    if k == 0:
        slot[].b1 = words^
    elif k == 1:
        slot[].b2 = words^
    elif k == 2:
        slot[].b3 = words^
    elif k == 3:
        slot[].b4 = words^
    elif k == 4:
        slot[].b5 = words^
    else:
        slot[].b6 = words^


def _result_restore(slot: _SlotP, batch: Int, n: Int) raises:
    """The completing import of a GARCH, VAR or STL state: every imported list has the size its scalars and the state's
    settings give it (each reader of the state indexes by those sizes), then the state is fitted, as its fit left it.
    A few compares, once per load."""
    var kind = slot[].kind
    ref s = slot[].scalars
    ref w = slot[].words
    var whole = Int(s[0]) == kind and batch >= 1 and n >= 1 and n <= _INT_MAX // 64 // batch
    whole = whole and len(slot[].series) == batch * n
    var width = 0
    if whole and kind == FX_KIND_GARCH:
        # the orders and the density the fit ran with are the settings the state was made with
        var params = forecast_run_garch_width(Int(w[1]), Int(w[2]), Int(w[3]), Int(w[5]), _garch_mean(w, n, True).regressors())
        width = len(slot[].b4) // batch
        whole = (s[3] == w[1] and s[4] == w[2] and s[5] == w[3] and s[6] == w[5]
                 and len(slot[].b1) == batch * params and len(slot[].b2) == batch and len(slot[].b3) == batch * n
                 and width >= 1 and len(slot[].b4) == batch * width and len(slot[].b5) == batch
                 and len(slot[].i64) == batch)
    elif whole and kind == FX_KIND_VAR:
        var p = Int(s[3])
        var kt = Int(s[4])
        whole = (p >= 0 and p < n and kt >= 0 and kt <= 3 and Int(s[5]) == n - p
                 and p * batch + kt <= _INT_MAX // batch)
        var kx = 0
        if whole and w[1] != 0.0:
            kx = 1 if Int(w[2]) == 1 and Int(w[3]) == n else Int(w[3])  # `_var_fit`'s reading of exog
        var m = batch * p + kt + kx if whole else 0
        whole = (whole and len(slot[].b1) == m * batch and len(slot[].b2) == batch * batch
                 and len(slot[].b3) == (n - p) * batch and len(slot[].b4) == batch
                 and len(slot[].b5) == p * batch * batch and len(slot[].b6) == (n - p) * batch)
        width = p
        if whole:
            slot[].i64 = [Int64(batch)]  # neqs, as the fit writes it
    elif whole:
        whole = (len(slot[].b1) == batch * n and len(slot[].b2) == batch * n and len(slot[].b3) == batch * n
                 and len(slot[].b4) == batch * n)
        if whole:
            _stl_config(slot)
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded " + _class(kind) + " state needs its scalars, its series and every fitted "
            + "result, of the sizes its fit and its settings give them")
    slot[].batch = batch
    slot[].n = n
    slot[].width = width
    slot[].made = 0
    slot[].fitted = True


def _hw_raw_import(slot: _SlotP, call: _CallP) raises:
    """THE SERIES IMPORT's raw blocks (module note at FX_BLOCK_HW_COMPS; lane p1b2): one of the components, statistics
    and flags copied in, after SCALARS (the seven exported words) and FAMILY (the series, ts_num x n), which `_import`
    copies as every import's; MEMBER_IMPORT_DONE on the flags checks every size against the scalars and makes the state
    fitted from the imported words (no refit; the previous fit's resident copy and results go). One copy per block,
    once per import (a driver's device copy, made once per fit). (lane wire-core2: lane p1b2's whole-import body and
    lane lack-a2/a3's `_import` were two IMPORT paths for the HW kind, the second unreachable; one now, the raw
    blocks told apart by their numbers, lack-a3's model file by its empty endog, lack-a2's refit by neither.)"""
    var block = call[].block
    var x = call[].x
    var count = x.rows * x.cols
    if block == FX_BLOCK_HW_COMPS:
        _dense_in(x, "the imported components", "ExponentialSmoothing")
        slot[].b1 = List[Float32](length=count, fill=0.0)
        _copy(x.data, Int(slot[].b1.unsafe_ptr()), count)
    elif block == FX_BLOCK_HW_STATS:
        _dense_in(x, "the imported statistics", "ExponentialSmoothing")
        slot[].b2 = List[Float32](length=count, fill=0.0)
        _copy(x.data, Int(slot[].b2.unsafe_ptr()), count)
    elif block == FX_BLOCK_HW_FLAGS:
        if not x.dense_host(MEMBER_I32):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExponentialSmoothing import's flags are int32 2 x ts_num")
        slot[].i32 = List[Int32](length=count, fill=Int32(0))
        unsafe_memcpy(dest=slot[].i32.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=x.data),
                      count=count)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExponentialSmoothing state imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALAR_WORDS or Int(slot[].scalars[0]) != FX_KIND_HW:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an imported ExponentialSmoothing state needs its scalars block first")
    var b = Int(slot[].scalars[1])
    var n = Int(slot[].scalars[2])
    var period = Int(slot[].scalars[3])
    # (a state loaded from its model file holds no series and walks without one)
    if (b < 1 or n <= period or (len(slot[].series) != b * n and len(slot[].series) != 0)
            or len(slot[].b1) != hw_packed_len(n, b, period)
            or len(slot[].b2) != 4 * b or len(slot[].i32) != 2 * b):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an imported ExponentialSmoothing state needs its scalars, series, components, "
            + "statistics and flags, of the sizes its scalars give")
    # lane rt3 (2026-12-08; smoke a81d6963ca: parallel_forecasting.predict_exponential_smoothing exit 139 in verify
    # serial 838 and function_smoke case 27): the merge of wire-core2 called `_drop_results` HERE, after the blocks
    # above were copied in, which emptied the series, components (b1), statistics (b2) and flags (i32) just imported;
    # the series twin's predict then read 3 * (n - period) * b components from an empty list (`_hw_steps`, a null
    # read in tsa_hw_forecast_run). As `_hw_restore`: the resident copy of an earlier fit goes, the other kinds'
    # lists go, the imported ones stay.
    _release_resident(slot, call)
    slot[].b3 = List[Float32]()
    slot[].b4 = List[Float32]()
    slot[].b5 = List[Float32]()
    slot[].b6 = List[Float32]()
    slot[].i64 = List[Int64]()
    slot[].batch = b
    slot[].n = n
    slot[].width = period
    slot[].made = 0
    _scalars(slot, period, 0, 0, 0)
    slot[].fitted = True


def _hw_there_import(slot: _SlotP, call: _CallP) raises:
    """A series range whose components lie on its device (lane w1142; sequence/forecast_x_words.mojo FX_BLOCK_HW_RESIDENT):
    after SCALARS, the handle of the components, which the state owns from here; a fitted state that answers predict and
    forecast. Nothing is copied. Once per range and fit of a loaded model."""
    ref x = call[].x
    if (not x.dense_host(MEMBER_I64) or x.rows * x.cols != 1 or (call[].flags & MEMBER_IMPORT_DONE) == 0
            or not tsa_hw_route_resident(call[].route) or len(slot[].scalars) != _SCALAR_WORDS
            or Int(slot[].scalars[0]) != FX_KIND_HW):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExponentialSmoothing range is imported by its "
            + "scalars, then the handle of its components")
    var b = Int(slot[].scalars[1])
    var n = Int(slot[].scalars[2])
    var period = Int(slot[].scalars[3])
    _release_resident(slot, call)
    _drop_results(slot)
    slot[].resident = Int(_I64P(unsafe_from_address=x.data)[])
    slot[].batch = b
    slot[].n = n
    slot[].width = period
    _scalars(slot, period, 0, 0, 0)
    slot[].fitted = True


def _outputs_named(slot: _SlotP, call: _CallP):
    """OUTPUTS of a C-form PREDICT whose rows the keywords decide (lane GENFIX3, AUDIT-W2-CORE "MEMBERS":
    core/member_host_door.mojo `member_host_call_result` asks it with the call's option words and query): float32
    `call.dst.rows` x out_cols read from the option words exactly as the call reads them (`_predict`'s dispatch):
    Croston predict(h) series x h; GARCH forecast(horizon, method) series x the horizon (the analytic slice's width),
    simulate(nobs, burn, simulations) (series * simulations) x nobs; VAR forecast(y, steps) steps x neqs;
    ExponentialSmoothing predict(start, end, index) / forecast(h, index) steps x (series, or 1 with index), score
    series x 1 (1 x 1 with index), get_level / _trend / _season (n - seasonal_periods) x (series, or 1). A call the
    method refuses (unfitted, a required keyword missing, a value out of range, another query) is answered 1 x 1: the
    call then refuses in its own words before it writes. A few word reads, once per sizing call."""
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    call[].dst.rows = 1
    call[].out_cols = 1
    if not slot[].fitted:
        return
    var kind = slot[].kind
    var query = _query(call)
    var b = slot[].batch
    var rows = 0
    var cols = 0
    if _croston(kind) and query == 0:
        if _options(call) < 1:
            return
        rows = b
        cols = Int(_option(call, 0))
    elif kind == FX_KIND_GARCH and query == FX_QUERY_GARCH_SIMULATE:
        if _options(call) < 1:
            return
        var nobs = Int(_option(call, 0))
        var sims = _option_int(call, 2, 1)
        if nobs < 1 or _option_int(call, 1, 500) < 0 or sims < 1:
            return
        rows = b * sims
        cols = nobs
        if member_handoff_route(call[].route):
            member_second_there(call)  # (lane w1180: the paths and their volatility, both in slots)
    elif kind == FX_KIND_GARCH and query == 0:
        var h = _option_int(call, 0, 1)
        if h < 1 or (_option_int(call, 1, 0) == _GARCH_SIMULATION and _option_int(call, 2, 1000) < 1):
            return  # refused by the call in its words (`forecast_run_garch_check_horizon`, simulations >= 1)
        rows = b
        # the horizon as given, both methods (`_garch_forecast`: a longer analytic horizon refits at it)
        cols = h
    elif kind == FX_KIND_VAR and query == 0:
        if _options(call) < 1:
            return
        rows = Int(_option(call, 0))
        cols = b
    elif kind == FX_KIND_HW and query == 0:
        # the same resolution of a negative index as `_hw_predict` (from the end of the sample)
        var start = _hw_index(_option_int(call, 0, 0), slot[].n)
        var end = _hw_index(Int(_option(call, 1)) if _given(call, 2) else slot[].n, slot[].n)
        rows = end - start
        cols = 1 if _given(call, 4) else b
    elif kind == FX_KIND_HW and query == FX_QUERY_HW_FORECAST:
        rows = _option_int(call, 0, 1)
        cols = 1 if _given(call, 2) else b
        if tsa_hw_route_resident(call[].route) and member_handoff_route(call[].route):
            member_second_there(call)  # (lane w1180: this query's one answer in a slot, as predict's: `_hw_answer`)
    elif kind == FX_KIND_HW and query == FX_QUERY_HW_SCORE:
        rows = 1 if _given(call, 1) else b
        cols = 1
    elif kind == FX_KIND_HW and (query == FX_QUERY_HW_LEVEL or query == FX_QUERY_HW_TREND
                                 or query == FX_QUERY_HW_SEASON):
        rows = slot[].n - slot[].width
        cols = 1 if _given(call, 1) else b
    else:
        return  # STL's predict, another query: the call refuses in its words
    if rows < 0 or cols < 0 or (kind == FX_KIND_HW and (rows == 0 or cols == 0)):
        return  # refused by the call (a negative horizon, an empty Holt-Winters span)
    # (a valid empty answer, Croston h 0, VAR steps 0: no rows and no columns, which the core's
    # sizing refuses in its words: Python's empty array has no C form here)
    call[].dst.rows = rows if cols > 0 else 0
    call[].out_cols = cols if rows > 0 else 0


def _outputs(call: _CallP, fitted_batch: Int) raises:
    """OUTPUTS: PREDICT writes float32, one column per series (VAR: per variable) of the fitted state; the rows are
    the method's keywords' (h, horizon, steps, end - start): the caller sizes dst from them (the theta / ETS form)."""
    if call[].flags != MEMBER_OP_PREDICT:
        member_unsupported("a FORECAST_X member", call[].flags)
    call[].classes = 0
    call[].out_cols = fitted_batch if fitted_batch > 0 else max(1, call[].y.cols)
    call[].out_dtype = MEMBER_F32


def _capabilities() -> Int:
    # MEMBER_CAN_IMPORT (lane lack-a2): `_import` rebuilds a state from its walk (the check hand-over); was none
    # (`_capabilities` was without it); no MEMBER_BORROWS_FIT: every fit copies what the state reads later
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_MULTI_OUTPUT | MEMBER_CAN_FORECAST
            | MEMBER_CAN_IMPORT)


# ---------------------------------------------------------------- NEW


def _new_garch(w: _F64P) raises:
    """GARCH's construction rules after the schema's kind checks (bindings/forecast_initialize_pyapi_pack.mojo:71-84,
    in its order: mean, dist and power are the schema's; then the orders)."""
    var p = Int(w[unsafe_offset=1])
    var o = Int(w[unsafe_offset=2])
    var q = Int(w[unsafe_offset=3])
    if min(p, min(o, q)) < 0 or p + o + q < 1:
        raise Error("ValueError: GARCH: p, o, q >= 0 with at least one term")
    if o > 0 and p == 0:
        raise Error("ValueError: GARCH: o > 0 needs p > 0 (arch refuses it too)")
    # (raw NEW words reach here unchecked)
    if not (w[unsafe_offset=5] >= 0.0 and w[unsafe_offset=5] < Float64(GARCH_DIST_COUNT)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: GARCH's density word is 0 (normal), 1 (Student-t), 2 "
            + "(skewed t) or 3 (generalized error)")
    if not (w[unsafe_offset=6] > 0.0 and w[unsafe_offset=6] < 3.0e38):
        raise Error("ValueError: power must be a finite number larger than 0")
    var mean = Int(w[unsafe_offset=4])
    var form = w[unsafe_offset=8]
    var lags = Int(w[unsafe_offset=9]) if form == 1.0 else (Int(w[unsafe_offset=10]) if form == 2.0 else 0)
    if lags < 0 or w[unsafe_offset=7] < -1.0:
        raise Error("ValueError: GARCH: lags and hold_back are at least 0")
    # a setting the mean does not read is refused, where arch drops it without a word
    if lags > 0 and mean < _GARCH_MEAN_AR:
        raise Error("ValueError: GARCH: lags needs mean 'ar', 'arx', 'har' or 'harx'")
    if form == 1.0:
        _garch_check_lags(w, mean)
    if (w[unsafe_offset=11] != 0.0 and mean != _GARCH_MEAN_LS and mean != _GARCH_MEAN_ARX
            and mean != _GARCH_MEAN_HARX):
        raise Error("ValueError: GARCH: x needs mean 'ls', 'arx' or 'harx'")


def _new_stl(mut words: List[Float64]) raises:
    """STL's construction rules (bindings/forecast_matrix_pyapi_door.mojo `_stl_initialize`, in its order after the
    kind checks): period required and >= 2; the default trend and low-pass lengths (statsmodels', computed once here
    in float64 as the door's `1.5 * period / (1.0 - 1.5 / seasonal)` and math.ceil); the degrees 0 or 1. Words: [1]
    period, [2] seasonal (as given), [3] trend, [4] trend given, [5] low_pass, [6] low_pass given, [7..9] the degrees,
    [10] robust, [11..13] the jumps, [14] period given."""
    if words[14] == 0.0:
        raise Error("ValueError: STL: period is required")
    var period = Int(words[1])
    if period < 2:
        raise Error("ValueError: period must be a positive integer >= 2")
    if words[4] == 0.0:
        var seasonal = words[2]
        if seasonal == 0.0 or seasonal == 1.5:
            raise Error("ZeroDivisionError: STL default trend smoother has a zero denominator")
        var value = 1.5 * Float64(period) / (1.0 - 1.5 / seasonal)
        var calculated = Int(ceil(value))
        words[3] = Float64(calculated + (1 if calculated % 2 == 0 else 0))
    if words[6] == 0.0:
        words[5] = Float64(period + 1 + (1 if (period + 1) % 2 == 0 else 0))
    for i in range(7, 10):  # small-loop(the three smoother degrees, once per construction)
        if words[i] != 0.0 and words[i] != 1.0:
            raise Error("ValueError: STL smoother degrees must be 0 or 1")


def _word_count(kind: Int) -> Int:
    """The NEW words of each kind (core/schema/forecast_x.json "words")."""
    if kind == FX_KIND_GARCH:
        return _GARCH_WORDS  # then the lags' and x's values (`_new`)
    if kind == FX_KIND_STL:
        return 15
    if kind == FX_KIND_HW:
        return 7
    if kind == FX_KIND_VAR:
        return 4  # [1..3] exog's header (`_new`)
    return 3  # Croston: [1] the interval method, [2] the count of prediction_intervals (`_new`)


def _new(call: _CallP) raises:
    if not call[].params or call[].param_count < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FORECAST_X member takes its kind word first")
    var w = _F64P(unsafe_from_address=call[].params)
    var kind = Int(w[unsafe_offset=0])
    if kind == 8:  # FX_KIND_PROPHET (tsa/prophet_member_form.mojo): its own member, routed by its kind
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ProphetForecaster state (FORECAST_X kind 8) is made through its own member: "
            + "construct it as ProphetForecaster")
    if Float64(kind) != w[unsafe_offset=0] or kind < 0 or kind >= FX_KIND_COUNT:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown FORECAST_X member kind")
    var count = _word_count(kind)
    if call[].param_count > count and _croston(kind):
        # [1] the interval method (0 conformal_distribution, 1 conformal_error), [2] the given count, n_windows and h
        count = 5
        if w[unsafe_offset=2] != 2.0 or call[].param_count != count:
            raise Error("ValueError: {estimator}: prediction_intervals is (n_windows, h), two whole numbers")
        if w[unsafe_offset=3] < 2.0:
            raise Error("ValueError: You need at least two windows to compute conformal intervals")
        if w[unsafe_offset=4] < 1.0:
            raise Error("ValueError: h >= 1 to compute conformal intervals")
        if w[unsafe_offset=3] != floor(w[unsafe_offset=3]) or w[unsafe_offset=4] != floor(w[unsafe_offset=4]):
            raise Error("ValueError: {estimator}: prediction_intervals is (n_windows, h), two whole numbers")
    elif kind == FX_KIND_GARCH and call[].param_count >= count:
        if w[unsafe_offset=8] == 1.0:
            count += Int(w[unsafe_offset=9]) + Int(w[unsafe_offset=14])
        if w[unsafe_offset=11] != 0.0:
            count += member_words_f32_slots(Int(w[unsafe_offset=12]) * Int(w[unsafe_offset=13]))
    elif kind == FX_KIND_VAR and call[].param_count >= count and w[unsafe_offset=1] != 0.0:
        # [1..3] exog's header (given, rows, columns), its float32 values packed after it
        count += member_words_f32_slots(Int(w[unsafe_offset=2]) * Int(w[unsafe_offset=3]))
    if call[].param_count != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FORECAST_X member of kind " + String(kind) + " takes " + String(count)
            + " parameters")
    var words = List[Float64](length=count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=count)
    # endog, when the core lends it to NEW (SHARED NEED C of audit-p3-n-fcst; `_aux_lend`'s view): rows x cols
    var lent = (call[].flags & MEMBER_SEEDS_LENT) != 0
    if kind == FX_KIND_GARCH:
        _new_garch(w)
    elif kind == FX_KIND_STL:
        if lent and call[].y.cols < 1:
            # `_stl_initialize` (forecast_matrix_pyapi_door.mojo:239-240), before its period checks: an endog with no
            # observations (an empty vector, a (b, 0) matrix; a (0, n) matrix passes, as there)
            raise Error("ValueError: STL: endog must be (n_obs,) or (batch_size, n_obs)")
        _new_stl(words)
    var handle = _mint(words^)
    if kind == FX_KIND_VAR or kind == FX_KIND_STL:
        # the settings Python sets at construction (VAR.neqs: `_var_initialize` :94; STL.config: `_stl_initialize`)
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(handle))
        if kind == FX_KIND_STL:
            _stl_config(slot)
        elif lent and call[].y.cols >= 1:
            slot[].i64 = [Int64(call[].y.cols)]
    call[].state = handle


def _hw_import_block(slot: _SlotP, call: _CallP, k: Int, count: Int) raises:
    """(lane lack-a3) One fitted block of an ExponentialSmoothing model file (core/archive_member_forecast.mojo
    `archive_load_holtwinters`), copied in: k 10 the packed components (b1; the state then holds no endog, as Python's
    loaded model), 4 .. 7 sse_ / alpha_ / beta_ / gamma_ (float32, ts_num each, into b2 at their offsets), 8 / 9
    n_iter_ / criterion_ (int32, into i32). Once per block per load; one copy each."""
    var est = String("ExponentialSmoothing")
    if k >= 8 and k <= 9:
        if count > 0 and not call[].x.dense_host(MEMBER_I32):
            raise Error("TypeError: a " + est + " member reads n_iter_ / criterion_ as a dense host int32 view")
    elif count > 0:
        _dense_in(call[].x, "a fitted block", est)
    if k == 10:
        var words = List[Float32](length=count, fill=Float32(0.0))
        _copy(call[].x.data, Int(words.unsafe_ptr()), count)
        slot[].b1 = words^
        slot[].series = List[Float32]()  # no endog: the restore below reads the components, never refits
    elif k <= 7:
        if len(slot[].b2) != 4 * count:
            slot[].b2 = List[Float32](length=4 * count, fill=Float32(0.0))
        _copy(call[].x.data, Int(slot[].b2.unsafe_ptr()) + 4 * (k - 4) * count, count)
    elif k <= 9:
        if len(slot[].i32) != 2 * count:
            slot[].i32 = List[Int32](length=2 * count, fill=Int32(0))
        _copy(call[].x.data, Int(slot[].i32.unsafe_ptr()) + 4 * (k - 8) * count, count)  # 4-byte words
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExponentialSmoothing member imports no fitted block FAMILY+" + String(k))


def _hw_restore(slot: _SlotP, call: _CallP, batch: Int, n: Int) raises:
    """(lane lack-a3) The completing import of an ExponentialSmoothing model file: the state answers forecast,
    predict, score, the components and the statistics from the imported words (Python's `host_archive_holtwinters`
    sets the same fields and no endog), checked against the settings it was made with. Once per load."""
    var period = Int(slot[].scalars[3])
    if batch < 1 or batch != Int(slot[].words[4]) or period != Int(slot[].words[2]):
        raise Error("ValueError: mojolearn ExponentialSmoothing: the saved ts_num / seasonal_periods disagree with "
            + "the settings the state was made with")
    if n <= period or n - period > _INT_MAX // 12 // batch:
        raise Error("ValueError: Holt-Winters fitted extent is invalid")
    var cl = (n - period) * batch
    var packed = hw_packed_len(n, batch, period)  # the three blocks and the in-sample head
    if len(slot[].b1) != packed or len(slot[].b2) != 4 * batch or len(slot[].i32) != 2 * batch:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a loaded ExponentialSmoothing state needs its components (" + String(packed)
            + " values), four statistics and two flags a series")
    _release_resident(slot, call)  # a resident copy of an earlier fit goes (none on a state just made)
    slot[].b3 = List[Float32]()
    slot[].b4 = List[Float32]()
    slot[].b5 = List[Float32]()
    slot[].b6 = List[Float32]()
    slot[].i64 = List[Int64]()
    slot[].batch = batch
    slot[].n = n
    slot[].width = period
    slot[].made = 0
    _scalars(slot, period, 0, 0, 0)
    slot[].fitted = True


def _import(slot: _SlotP, call: _CallP) raises:
    """IMPORT (lane lack-a2; the model file, state blob and hand-over of core/member_meta_archive.mojo walk the BY_INDEX
    blocks): the scalars, the stored series and the fitted results copied in (THE SAVE WALK above; Croston: its mean_,
    its fit keeping no series); MEMBER_IMPORT_DONE checks their sizes and the state is fitted. No fit runs."""
    var block = call[].block
    var kind = slot[].kind
    var count = call[].x.rows * call[].x.cols
    slot[].there = List[ArcPointer[MemberLeft]]()  # (the imported words take the place of a fit's own slots)
    slot[].first = List[ArcPointer[MemberLeft]]()  # (and of its mean_ or params_, which `_first_at` reads before b1)
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64):
            raise Error("TypeError: a " + _class(kind) + " member reads its scalars block as a dense host float64 view")
        if count != 7:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FORECAST_X scalars block is seven float64 words")
        var words = List[Float64](length=7, fill=0.0)
        _copy(call[].x.data, Int(words.unsafe_ptr()), 14)  # 7 float64 words as 14 float32-sized moves
        slot[].scalars = words^
    elif block == _BLOCK_SERIES or (_croston(kind) and block == MEMBER_BLOCK_FAMILY + 1):
        var words = List[Float32](length=count, fill=Float32(0.0))
        if count > 0:
            _dense_in(call[].x, "a fitted block", _class(kind))
            _copy(call[].x.data, Int(words.unsafe_ptr()), count)
        if block == _BLOCK_SERIES:
            slot[].series = words^
        else:
            slot[].b1 = words^
    elif kind == FX_KIND_HW and block >= MEMBER_BLOCK_FAMILY + 4 and block <= FX_BLOCK_HW_COMPONENTS:
        _hw_import_block(slot, call, block - MEMBER_BLOCK_FAMILY, count)
    elif kind == FX_KIND_HW and block >= FX_BLOCK_HW_COMPS and block <= FX_BLOCK_HW_FLAGS:
        _hw_raw_import(slot, call)  # lane p1b2's series import (its DONE finishes there)
        return
    elif kind == FX_KIND_HW and block == FX_BLOCK_HW_RESIDENT:
        _hw_there_import(slot, call)
        return
    elif ((kind == FX_KIND_GARCH or kind == FX_KIND_VAR or kind == FX_KIND_STL)
          and block >= _BLOCK_RESULT and block <= _BLOCK_RESULT_I64) or (
            _croston(kind) and block == _BLOCK_RESULT + 1):
        _result_import(slot, call)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _class(kind) + " member imports no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 7:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + _class(kind) + " state needs its scalars block")
    var batch = Int(slot[].scalars[1])
    var n = Int(slot[].scalars[2])
    if kind == FX_KIND_HW and len(slot[].series) == 0:
        # (lane lack-a3) the model file's form: the components and statistics were imported, no endog (Python's
        # `load` rebuilds the fitted state from them and does not refit)
        _hw_restore(slot, call, batch, n)
        return
    if _croston(kind):
        if batch < 1 or len(slot[].b1) != batch:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Croston state needs one mean_ word per series")
        var windows = Int(slot[].scalars[3])
        var steps = Int(slot[].scalars[4])
        if (windows < 0 or steps < 0 or windows > n or steps > n or len(slot[].b2) != batch * windows * steps
                or (len(slot[].words) == 5) != (windows > 0)
                or (windows > 0 and steps != Int(slot[].words[4]))):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted Croston state needs the conformity scores its settings give it")
        slot[].batch = batch
        slot[].n = n
        slot[].fitted = True
        return
    if kind == FX_KIND_HW:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an ExponentialSmoothing state's import ends with its flags block (or its model file's "
            + "scalars)")
    _result_restore(slot, batch, n)


def _forecast_x_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_RESULT_THERE | MEMBER_READS_SERIES
        # MEMBER_GIL_FREE (THE GIL RULE, as the theta / ETS member; lane lock-device, 2026-12-09: was the DOOR bit,
        # "the images are not traced"; now read): the glue entry is the sequence image forecast_seq reaches (its
        # registries locked, its contexts under the device-work lock), the Holt-Winters resident registry
        # (holtwinters/resident_state.mojo) has its lock word and hands out views, the resident mint is one
        # compare-exchange (below), the store has its lock. So its C calls take no process lock.
        var mask = _capabilities() | MEMBER_GIL_FREE
        if call[].state != 0:
            var kind = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))[].kind
            if _croston(kind):
                # fix-csmoke audit: Croston's forecast(y, h) holds its output when asked with no dst (`_fit`); kind-exact,
                # read once per construction
                mask |= MEMBER_FIT_OUTPUT_HELD
            if (_croston(kind) or kind == FX_KIND_GARCH) and member_handoff_route(call[].route):
                # lane w1180: a fit reads its series, and a predict or a forecast writes its answer, in a slot
                mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_DST_PREDICT
            elif kind == FX_KIND_HW and tsa_hw_route_resident(call[].route):
                # lane w1142: ExponentialSmoothing's predict into a hand-off slot (`_hw_answer`); the member's other kinds
                # (one route for all of them) write a dst in host memory only
                mask |= MEMBER_DEVICE_DST_PREDICT
        return mask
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
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        # (lane GENFIX3: a sizing that carries the method's option words or a query, core/member_host_door.mojo
        # `member_host_call_result`, is answered from them: `_outputs_named`; every other caller as before)
        var named = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
        if (call[].flags & named) != 0 and (call[].flags & ~named) == MEMBER_OP_PREDICT:
            _outputs_named(slot, call)
        else:
            _outputs(call, slot[].batch if slot[].fitted else 0)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_class(slot[].kind), operation)
    return 0


def forecast_x_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the FORECAST_X forecasters (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallP(unsafe_from_address=address)
        # (lane w1180) a series, an answer and a second answer in slots stand in the call as their address words while the
        # operation runs, for the kinds that say they take them (`_forecast_x_member`'s capabilities); three compares for
        # host words. ExponentialSmoothing's answer keeps its view: its driver over several devices marks one that names no
        # slot (`_hw_answer`)
        var handed = MemberHanded(call, operation, "forecaster", fits=True)
        var left = MemberHandedDst(call, operation)
        var second = MemberHandedSecond(call)
        var word = 0
        try:
            if left.given and call[].dst.rows > 0 and _SlotP(
                    unsafe_from_address=_STORE.lookup(call[].state))[].kind != FX_KIND_HW:
                left.open_slot(call)
            word = _forecast_x_member(operation, address)
        finally:
            second.close(call)
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
