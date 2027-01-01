# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AUTOARIMA'S SEARCH, FIT AND FORECAST AS ONE CORE BODY (lane P3-N-AUTOARIMA, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 5.1
and the AutoARIMA item that row N-FCST of 7.1 left refused). Python-free: typed words, addresses, the ARIMA operations
entry of a `DeviceRoute` and the ARIMA MEMBER (tsa/forecast_member.mojo `forecast_member_v2`), whose own NEW / FIT /
EXPORT / IMPORT / PREDICT run every candidate and every chosen model.

WHAT MOVED HERE (the Python door keeps its copy until the Python pass, C_LIBRARY_PASS3_SPEC.md 7.4, which switches
`AutoARIMA.search` / `fit` / `predict` / `forecast` to this body and deletes the door's):
  * bindings/autoarima_search_pyapi_door.mojo `autoarima_search`: the option rules (`_options`: int() of every
    option, the values outside [low, high] dropped, "no valid option" when none is left; the season and D rules; the
    d list 0 .. d_max), d per series (the KPSS `select_d` of the stationarity operations entry), the grouping of the series by d, the candidate grid in `itertools.product`
    order (p, q, P, Q, k; the all-zero order skipped; s only with a seasonal term; the intercept options of
    fit_intercept="auto"), the information-criterion penalty (arima/autoarima_search_run.mojo `_penalty`, the same
    function), the three grouped search entries of the ARIMA operations table (device choice, grouped likelihoods,
    grouped likelihoods with the fit block), the per-candidate ARIMA fits with the running first-minimum fold
    (core/hotpath_impl.mojo `ic_running_min_f32_host` / `_f64_host` on the host column, core/ic_min_device.mojo
    `device_ic_running_min` on a GPU column: the two bodies the Python base bindings call), the chosen order and
    criterion per series, the models in trial order with their series and search-block rows.
  * bindings/tsa_autoarima_native_door.mojo `autoarima_fit` / `_adopt_reuse`: one ARIMA per chosen model, fitted on
    its series (the search's maxiter is reused only through the search's fit block: same maxiter, a block kept) or
    ADOPTED from that block (the gathers of `_adopt_reuse`, the criteria of the plain fit's kernel `arima_ic_run`,
    bindings/tsa_arima_native_door.mojo `_adopt`), staged: nothing replaces the previous fit until every model is
    made.
  * bindings/autoarima_lifecycle_pyapi_door.mojo `autoarima_forecast`: each model's predict (span) or forecast, its
    rows scattered back to the series' rows.

THE STATIONARITY TEST: d is chosen by the TSA operations entry's TSA_OP_SELECT_D (core/tsa_hw_run.mojo
`tsa_select_d_run`), the same request lane F9's function entry makes (tsa/fn_entry.mojo on lane/audit-p3-f9,
`TSA_FN_OP_SELECT_D`: it checks d_max's bound, then calls this same operation with the same words). AutoARIMA's
d_max is already in 0 .. 2 - D (its options are clipped there), so this body calls the operation directly on the
route's second entry (`route.second`, tsa/autoarima_rows.mojo): one body (the KPSS kernels), no copy of F9's.

BITS: the same entries, words, candidate order, fold and gathers as the Python door, so the same selected models
and the same fitted bits on the same column. The per-candidate fits of the host column run across the host's workers
(below); each is the same batched fit of its own candidate, so the bits do not depend on the split.

PARALLEL PLAN (AGENTS.md "write code to run in parallel"): the independent units are the CANDIDATE ORDERS of one
differencing group (their fits), the CHOSEN MODELS of a fit and the MODELS of a predict. On the host column they run
across the host's workers (`host_parallelize`, one task per candidate / model; a model's own series loop then runs
on its task's thread under the nested rule, core/host_parallel.mojo) when they are at least as many as the workers or
the series too few to fill them; otherwise one after another, each fit's own series split filling the workers
(`_split_units`: the larger of the two splits); the fold over the candidates' likelihoods is
sequential BY NATURE (a running first minimum: the earlier candidate wins a tie) and runs after every fit, in trial
order, as a cheap pass of `count` compares per candidate. ON A GPU COLUMN THE CANDIDATES RUN AS A SET (lane w1180c:
every method's and every width's; arima/impl/fast_order_search.mojo, arima/impl/css_order_set.mojo), and the choice
among them there: an order and a criterion a series come home. The candidates that search does not hold (a `fast`
build's 'css' or seasonal grid) and THE CHOSEN MODELS are fitted as a set too (lane w1198: arima/impl/fit_set.mojo, one
wait for the set where each had its own). One case is fitted one after another: a grid or a choice with a model whose
workspace alone is past the held bound (arima/impl/batched_kalman.mojo `eval_ws_fits`, 2^27 words): its own batch fills
what a fit may hold, so two of them do not lie on the device together. The predictions of the chosen models are launched
one after another: a launch each, with no optimizer to wait for. The row gathers and scatters split their rows across the
workers, or run on the device where the series lie there (`_series_rows`).

Cost (AGENTS.md "Care"): every option and route word is read once per search; per candidate one ARIMA state (NEW,
FIT, one EXPORT, FREE) as the door's one `ARIMA` object per candidate; per chosen model one gather of its series (the
door's), one fit (or adoption) and, after a fit, the state's own copy of the borrowed series (MEMBER_EXPORT_OWN, the
C library's lifetime rule for every ARIMA fit: it freezes the state, so a GPU route predicts on its resident copy as
the door's held import does). Nothing per row beyond the door's gathers.
"""
from std.memory import unsafe_memcpy
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberRef, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_EXPORT_OWN, MEMBER_IMPORT_DONE, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY,
)
from core.abi.abi_series import MEMBER_SERIES_MAJOR, MEMBER_PREDICT_SPAN
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
# lane w1180b: a predict left in a hand-off slot (`_predict_there`)
# lane w1180c: a search's and a fit's series in one (`SeriesRows`)
from core.io.io_block import MemberBlockParts, member_handoff_block
from core.io.io_columns import member_handoff_columns, member_handoff_rows, member_identity_columns
from core.io.io_core import (
    member_handoff_new, member_word_view, MemberHandoff, member_handoff_finite, member_handoff_home, member_x_word,
)
from core.io.io_fit_output import member_handoff_adopt
from core.member_predict_dst import MemberLeft
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk, host_predict_workers
from arima.arima_run import (
    arima_order_caps_run, arima_search_switches_run, arima_route_searches,
    arima_route_has_ic, arima_order_search_run, arima_order_search_fit_run,
    arima_order_search_device_run, arima_ic_run, arima_fit_set_run,
)
from arima.arima_entry_table import ARIMA_SWITCH_ORDER_BATCH, ARIMA_SWITCH_SEARCH_REUSE
from holtwinters.tsa_hw_run import tsa_kpss_run, tsa_select_d_run
from core.entry_table import entry_ref_call
from core.xseq_entry_table import XS_STL_STRENGTH
from std.math import ceil, isfinite
from core.hotpath_impl import ic_running_min_f32_host, ic_running_min_f64_host
from tsa.ic_min_device import device_ic_running_min
from core.neural_context import process_ctx
from core.core_devctx_slot import CORE_DEVCTX_SLOT  # lane untangle3: the shared word, not the Parallel base entry
from arima.autoarima_search_run import _penalty
from arima.impl.css_body import ARIMA_METHOD_CSS, ARIMA_METHOD_CSS_ML, ARIMA_METHOD_CSS_RANKED, ARIMA_METHOD_MLE
from arima.tsa_arima_run import _penalties
from tsa.forecast_member import forecast_member_v2

#: the columns of one chosen order (order_, models): p, d, q, P, D, Q, s, k
comptime AUTOARIMA_ORDER_WIDTH = 8
#: task T17: the columns of one trace_ row: the series, the eight order columns, the criterion
comptime AUTOARIMA_TRACE_WIDTH = 10
#: the default search options of `AutoARIMA.search` (bindings/mojolearn/_x_sequence_autoarima.py:110-112)
comptime AUTOARIMA_SEARCH_MAXITER = 20
comptime AUTOARIMA_FIT_MAXITER = 1000
# the ARIMA member's fitted blocks this body reads or imports (tsa/forecast_member.mojo FITTED-STATE BLOCKS)
comptime _ARIMA_SERIES = MEMBER_BLOCK_FAMILY
comptime _ARIMA_PARAMS = MEMBER_BLOCK_FAMILY + 2
comptime _ARIMA_X = MEMBER_BLOCK_FAMILY + 3
comptime _ARIMA_X0 = MEMBER_BLOCK_FAMILY + 4
comptime _ARIMA_STATS = MEMBER_BLOCK_FAMILY + 5
comptime _ARIMA_FLAGS = MEMBER_BLOCK_FAMILY + 6
comptime _ARIMA_ICS = MEMBER_BLOCK_FAMILY + 7
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
# the largest magnitude a float64 option keeps exactly as an Int (a larger value is outside every order range)
comptime _INT_SPAN = 4.0e18
comptime _INT_SPAN_INT: Int = 4000000000000000000  # the same span as an Int (Int() of a float literal does not compile)
#: the door's refusal of an order option that is not an int, bool, list, tuple, range or 1-d array
#: (bindings/autoarima_search_pyapi_door.mojo:124-127: `_buffer` of a scalar has no axis); the same words the schema's
#: kind texts of d, p, q, P, Q and fit_intercept carry (RUN OWED: the parity fixture records Python's own text)
comptime AUTOARIMA_OPTION_KIND_TEXT: StaticString = "TypeError: AutoARIMA order options require a native vector, range, list or tuple"


def autoarima_arima_member() -> MemberRef:
    """The ARIMA member entry every candidate and chosen model runs on (compiled into this library; no table)."""
    return MemberRef(EntryRef(forecast_member_v2, 0), 0)


# ---------------------------------------------------------------- the options


struct AutoArimaOptions(Copyable, Movable):
    """`search`'s settings after the door's option rules (`autoarima_options`)."""
    var criterion: String
    var maxiter: Int
    var period: Int
    var seasonal_d: Int
    # several values of D were given: each series takes the least or the greatest by its seasonal strength
    # (`_search_seasonal`), and d's list is clipped again to 0 .. 2 - D from the values as given (`raw_ds`)
    var seasonal_test: Bool
    var raw_ds: List[Float64]
    # the last observations the candidates are fitted on (0: all); d and D are chosen on the whole series
    var truncate: Int
    var ds: List[Int]
    var ps: List[Int]
    var qs: List[Int]
    var seasonal_ps: List[Int]
    var seasonal_qs: List[Int]
    var auto_k: Bool
    var ks: List[Int]
    # task T17 (2026-12-22): pmdarima's `trace` keyword: True keeps every candidate's criterion (`AutoArimaSearch.trace`)
    var trace: Bool
    # lane w782: the ARIMA method code of the candidate fits (arima/impl/css_body.mojo): MLE, CSS_RANKED or CSS_ML
    var method: Int

    def __init__(out self):
        self.trace = False
        self.method = ARIMA_METHOD_MLE
        self.criterion = String("aicc")
        self.maxiter = AUTOARIMA_SEARCH_MAXITER
        self.period = 0
        self.seasonal_d = 0
        self.seasonal_test = False
        self.raw_ds = List[Float64]()
        self.truncate = 0
        self.ds = List[Int]()
        self.ps = List[Int]()
        self.qs = List[Int]()
        self.seasonal_ps = List[Int]()
        self.seasonal_qs = List[Int]()
        self.auto_k = True
        self.ks = List[Int]()


def _option_int(x: Float64) raises -> Int:
    """Python's int() of one option value (`_integer_object`): toward zero; NaN and infinity refused in int()'s
    words. A finite value beyond every order range is returned as a value outside it."""
    if x != x:
        raise Error("ValueError: cannot convert float NaN to integer")
    if x != 0.0 and x * 0.5 == x:  # +-infinity (every finite nonzero value changes when halved)
        raise Error("OverflowError: cannot convert float infinity to integer")
    if x >= _INT_SPAN:
        return _INT_SPAN_INT
    if x <= -_INT_SPAN:
        return -_INT_SPAN_INT
    return Int(x)


def _options(name: String, raw: List[Float64], low: Int, high: Int) raises -> List[Int]:
    """The door's `_options`: every value int()'d in the given order (repeats kept: they repeat a candidate, as
    `itertools.product` repeats it), the values in [low, high] kept; none left is refused in its words."""
    var kept = List[Int]()
    for i in range(len(raw)):  # driver-loop: over one order option list (a handful of values)
        var word = _option_int(raw[i])
        if word >= low and word <= high:
            kept.append(word)
    if len(kept) == 0:
        raise Error("ValueError: AutoARIMA: no valid option for " + name)
    return kept^


def autoarima_search_method(word: Int) raises -> Int:
    """The candidates' ARIMA method code of search's `method` word (core/schema/forecast_x.json: 0 'auto' and 'ml',
    1 'css', 2 'css-ml', ARIMA's own codes). 'css' ranks its candidates by the exact likelihood at each conditional
    optimum (cuML's `information_criterion`): ARIMA_METHOD_CSS_RANKED. Once per search."""
    if word != ARIMA_METHOD_MLE and word != ARIMA_METHOD_CSS and word != ARIMA_METHOD_CSS_ML:
        raise Error("ValueError: AutoARIMA: method must be auto, ml, css or css-ml")
    return ARIMA_METHOD_CSS_RANKED if word == ARIMA_METHOD_CSS else word


def autoarima_fit_method(word: Int) raises -> Int:
    """The chosen models' ARIMA method code of fit's `method` word (0 'ml', 1 'css', 2 'css-ml'), ARIMA's own codes.
    Once per fit."""
    if word != ARIMA_METHOD_MLE and word != ARIMA_METHOD_CSS and word != ARIMA_METHOD_CSS_ML:
        raise Error("ValueError: AutoARIMA.fit: method must be ml, css or css-ml")
    return word


def autoarima_default_options(which: Int) -> List[Float64]:
    """The default option list of D (0), d (1), p (2), q (3), P (4), Q (5): range(2), range(3), range(1, 4),
    range(1, 4), range(3), range(3) (bindings/mojolearn/_x_sequence_autoarima.py:110)."""
    if which == 0:
        return [0.0, 1.0]
    if which == 1 or which == 4 or which == 5:
        return [0.0, 1.0, 2.0]
    return [1.0, 2.0, 3.0]


def autoarima_options(ic: Int, maxiter: Int, s_given: Bool, s: Int, raw_seasonal_d: List[Float64],
                      raw_d: List[Float64], raw_p: List[Float64], raw_q: List[Float64], raw_seasonal_p: List[Float64],
                      raw_seasonal_q: List[Float64], auto_k: Bool, raw_k: List[Float64],
                      seasonal_d_refused: Bool = False) raises -> AutoArimaOptions:
    """`search`'s option rules in the door's order (bindings/autoarima_search_pyapi_door.mojo:148-176, after the
    kind checks of ic, test, method, h, truncate and maxiter, which are the schema's): ic's code (0 aic, 1 aicc, 2
    bic); the season (None, 0 or 1 is none); D (only with a season: 0, 1, or both, then the seasonal
    strength chooses per series: `autoarima_search_run`); d in 0 .. 2 - D; p, q in 0 .. s - 1
    with a season, else 0 .. 4; P, Q in 0 .. 4 with a season, else 0; an explicit intercept list in 0 .. 1.
    `seasonal_d_refused`: D was given in a kind the door's `_options` refuses (a float, str, None or dict scalar: the
    schema's D forms pass it as form 4, audit-p3-n-autoarima); refused HERE, only with a season, because the door
    reads D only then (:163-164): without a season Python accepts any D."""
    var opts = AutoArimaOptions()
    if ic == 0:
        opts.criterion = String("aic")
    elif ic == 1:
        opts.criterion = String("aicc")
    elif ic == 2:
        opts.criterion = String("bic")
    else:
        raise Error("ValueError: AutoARIMA: ic must be aic, aicc or bic")
    opts.maxiter = maxiter
    var period = s if s_given else 0
    if period <= 1:
        period = 0
    opts.period = period
    if period != 0:
        if seasonal_d_refused:
            raise Error(String(AUTOARIMA_OPTION_KIND_TEXT))
        var seasonal = _options("D", raw_seasonal_d, 0, 1)
        opts.seasonal_d = seasonal[0]
        for i in range(1, len(seasonal)):  # small-loop(D's options, each 0 or 1)
            opts.seasonal_test = opts.seasonal_test or seasonal[i] != seasonal[0]
        if opts.seasonal_test:
            opts.raw_ds = raw_d.copy()
            _ = _options("d", raw_d, 0, 1)  # a series that takes D = 1 needs a d too: refused before any fit
            opts.seasonal_d = 0
    opts.ds = _options("d", raw_d, 0, 2 - opts.seasonal_d)
    opts.ps = _options("p", raw_p, 0, period - 1 if period != 0 else 4)
    opts.qs = _options("q", raw_q, 0, period - 1 if period != 0 else 4)
    opts.seasonal_ps = _options("P", raw_seasonal_p, 0, 4 if period != 0 else 0)
    opts.seasonal_qs = _options("Q", raw_seasonal_q, 0, 4 if period != 0 else 0)
    opts.auto_k = auto_k
    if not auto_k:
        opts.ks = _options("k", raw_k, 0, 1)
    return opts^


# ---------------------------------------------------------------- the search result


struct AutoArimaBlock(Copyable, Movable):
    """One grouped search's fit block (ARIMA_OP_ORDER_SEARCH_FIT), kept for the fit's adoption: the float block
    (per trial at `offsets[t]`: params, x, x0 (rows x N each), then fx (rows)), the int32 flags (per trial: n_iter
    then retcode, rows each), the likelihoods (trials x rows) and the group's row count."""
    var f: List[Float32]
    var flags: List[Int32]
    var ll: List[Float32]
    var offsets: List[Int]
    var rows: Int

    def __init__(out self):
        self.f = List[Float32]()
        self.flags = List[Int32]()
        self.ll = List[Float32]()
        self.offsets = List[Int]()
        self.rows = 0


struct AutoArimaGroup(Copyable, Movable):
    """One chosen model: its order (p, d, q, P, D, Q, s, k), its series (ascending), and where the search's fit block
    holds its candidate (`block` -1: none; `trial`; `local`: its series' rows in that search group)."""
    var order: List[Int]
    var ids: List[Int]
    var block: Int
    var trial: Int
    var local: List[Int]

    def __init__(out self):
        self.order = List[Int]()
        self.ids = List[Int]()
        self.block = -1
        self.trial = 0
        self.local = List[Int]()


struct AutoArimaSearch(Copyable, Movable, Defaultable):
    """What `search` commits: d_ (series), order_ (series x 8), ic_ (series), the models in trial order with their
    series, the fit blocks, and the search's maxiter (the fit adopts a block only at the same maxiter)."""
    var batch: Int
    var n_obs: Int
    var maxiter: Int
    var d: List[Int64]
    var order: List[Int64]
    var ic: List[Float64]
    var groups: List[AutoArimaGroup]
    var blocks: List[AutoArimaBlock]
    # task T17 (2026-12-22): with trace=True, one row of AUTOARIMA_TRACE_WIDTH float64 words per (series, candidate)
    # the search evaluated: the series, p, d, q, P, D, Q, s, k and the criterion, in the search's own order (the
    # differencing groups in d order, the candidates in trial order, the group's series ascending); empty without it
    var trace: List[Float64]

    def __init__(out self):
        self.trace = List[Float64]()
        self.batch = 0
        self.n_obs = 0
        self.maxiter = 0
        self.d = List[Int64]()
        self.order = List[Int64]()
        self.ic = List[Float64]()
        self.groups = List[AutoArimaGroup]()
        self.blocks = List[AutoArimaBlock]()


@fieldwise_init
struct _Candidate(Copyable, Movable):
    var p: Int
    var q: Int
    var seasonal_p: Int
    var seasonal_q: Int
    var period: Int
    var intercept: Int
    var penalty: Float64


# ---------------------------------------------------------------- the ARIMA member, driven


def _arima_new(route: DeviceRoute, arima: MemberRef, words: List[Float64]) raises -> Int:
    """NEW of an ARIMA state: the eleven words [0, p, d, q, P, D, Q, s, k, method code, maxiter] (the door's
    `_new_arima` fields; the member refuses a negative maxiter in its words, as under Python)."""
    var call = MemberCall(route)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _ = member_call(arima, MEMBER_OP_NEW, call)
    _ = len(words)  # read through its address above
    return call.state


def _arima_free(route: DeviceRoute, arima: MemberRef, state: Int) raises:
    if state != 0:
        var call = MemberCall(route, state)
        _ = member_call(arima, MEMBER_OP_FREE, call)


def _arima_free_quiet(route: DeviceRoute, arima: MemberRef, state: Int):
    """FREE on a refusal path: the refusal being raised is the one reported."""
    try:
        _arima_free(route, arima, state)
    except:
        pass


def _arima_words(order: List[Int], maxiter: Int, method: Int) -> List[Float64]:
    """The ARIMA NEW words of an order row (p, d, q, P, D, Q, s, k) and a method code."""
    var words: List[Float64] = [
        0.0, Float64(order[0]), Float64(order[1]), Float64(order[2]), Float64(order[3]), Float64(order[4]),
        Float64(order[5]), Float64(order[6]), Float64(order[7]), Float64(method), Float64(maxiter),
    ]
    return words^


def _arima_fit_major(route: DeviceRoute, arima: MemberRef, state: Int, y: Int, rows: Int, n_obs: Int) raises:
    """The estimator's own fit (MEMBER_SERIES_MAJOR: y rows x n_obs, borrowed for the call), the door's
    `arima_fit_routed`."""
    var call = MemberCall(route, state)
    call.flags = MEMBER_SERIES_MAJOR
    call.y = member_word_view(y, rows, n_obs)  # (host words, or the hand-off view of a slot's word)
    _ = member_call(arima, MEMBER_OP_FIT, call)


def _arima_own(route: DeviceRoute, arima: MemberRef, state: Int) raises:
    """THE LIFETIME RULE of the ARIMA member: its copy of the borrowed series (and frozen blocks)."""
    var call = MemberCall(route, state)
    call.flags = MEMBER_EXPORT_OWN
    _ = member_call(arima, MEMBER_OP_EXPORT, call)


def _arima_block(route: DeviceRoute, arima: MemberRef, state: Int, block: Int) raises -> MemberMatrix:
    var call = MemberCall(route, state)
    call.block = block
    _ = member_call(arima, MEMBER_OP_EXPORT, call)
    return call.dst


def _arima_import(route: DeviceRoute, arima: MemberRef, state: Int, block: Int, view: MemberMatrix) raises:
    var call = MemberCall(route, state)
    call.block = block
    call.x = view
    _ = member_call(arima, MEMBER_OP_IMPORT, call)


def _candidate_llf(route: DeviceRoute, arima: MemberRef, sub: Int, count: Int, n_obs: Int,
                   words: List[Float64]) raises -> List[Float32]:
    """One candidate's fit on its group (the door's per-candidate `ARIMA` and `arima_fit_routed`) and its float32
    log-likelihoods (the door's `llf_` narrowed back: the first `count` words of the stats block, exact)."""
    var state = _arima_new(route, arima, words)
    try:
        _arima_fit_major(route, arima, state, sub, count, n_obs)
        var stats = _arima_block(route, arima, state, _ARIMA_STATS)
        if stats.rows * stats.cols < count:
            raise Error("RuntimeError: AutoARIMA: a candidate fit kept fewer log-likelihoods than series")
        var llf = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=llf.unsafe_ptr(), src=_F32P(unsafe_from_address=stats.data), count=count)
        _arima_free(route, arima, state)
        return llf^
    except error:
        _arima_free_quiet(route, arima, state)
        raise error^


def _candidate_words(c: _Candidate, d: Int, seasonal_d: Int, maxiter: Int, method: Int) -> List[Float64]:
    var order: List[Int] = [c.p, d, c.q, c.seasonal_p, seasonal_d, c.seasonal_q, c.period, c.intercept]
    return _arima_words(order, maxiter, method)


def _candidate_llfs(route: DeviceRoute, arima: MemberRef, sub: Int, count: Int, n_obs: Int, d: Int,
                    seasonal_d: Int, maxiter: Int, method: Int, grid: List[_Candidate]) raises -> List[List[Float32]]:
    """Every candidate's log-likelihoods (module note PARALLEL PLAN): across the host's workers on the host column
    (one task per candidate), one after another on a GPU column. A failed candidate raises its own words; with
    several, the earliest candidate's (the door's loop raised the first it met)."""
    var trials = len(grid)
    var results = List[List[Float32]](length=trials, fill=List[Float32]())
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var errors = List[String](length=trials, fill=String(""))
        var failed = List[Int](length=trials, fill=0)
        var results_at = results.unsafe_ptr()
        var errors_at = errors.unsafe_ptr()
        var failed_at = failed.unsafe_ptr()
        var grid_at = grid.unsafe_ptr()

        def task(t: Int) {imm results_at, imm errors_at, imm failed_at, imm grid_at, imm route, imm arima, imm sub,
                           imm count, imm n_obs, imm d, imm seasonal_d, imm maxiter, imm method}:
            try:
                results_at[unsafe_offset=t] = _candidate_llf(route, arima, sub, count, n_obs,
                                               _candidate_words(grid_at[unsafe_offset=t], d, seasonal_d, maxiter, method))
            except error:
                failed_at[unsafe_offset=t] = 1
                errors_at[unsafe_offset=t] = String(error)

        if _split_units(trials, count):
            host_parallelize(task, trials, trials * _fit_work(count, n_obs, maxiter))
        else:
            for t in range(trials):  # driver-loop: over candidates, each fit splitting its own series across the workers
                task(t)
        for t in range(trials):  # driver-loop: over the candidates' outcomes, in trial order
            if failed[t] != 0:
                raise Error(errors[t])
        _ = len(errors)
    else:
        if _candidate_llfs_set(route, sub, count, n_obs, d, seasonal_d, maxiter, method, grid, results):
            return results^
        for t in range(trials):  # driver-loop: over candidate orders (each fit batched across the series on the device)
            results[t] = _candidate_llf(route, arima, sub, count, n_obs,
                                        _candidate_words(grid[t], d, seasonal_d, maxiter, method))
    _ = len(grid)
    return results^


def _route_fits_sets(route: DeviceRoute) raises -> Bool:
    """Whether this route's ARIMA entry fits several models beside each other (arima/impl/fit_set.mojo). Once a fit or a
    search group; False while an identity trace records, whose steps are one fit's."""
    return arima_route_searches(route) and (arima_search_switches_run(route) & ARIMA_SWITCH_ORDER_BATCH) != 0


def _candidate_llfs_set(route: DeviceRoute, sub: Int, count: Int, n_obs: Int, d: Int, seasonal_d: Int, maxiter: Int,
                        method: Int, grid: List[_Candidate], mut results: List[List[Float32]]) raises -> Bool:
    """`_candidate_llfs` on a GPU column (lane w1198): the candidates fitted beside each other, each one's likelihoods in
    `results`. False: the entry took no such set, and nothing is written."""
    if len(grid) < 2 or not _route_fits_sets(route):
        return False
    var places = List[Int](capacity=4 * len(grid))
    var plan: List[Int] = [n_obs, maxiter, method]
    for t in range(len(grid)):  # driver-loop: over the candidates' plan words
        results[t] = List[Float32](length=count, fill=0.0)
        places.append(sub)
        places.append(0)
        places.append(0)
        places.append(Int(results[t].unsafe_ptr()))
        ref c = grid[t]
        var words: List[Int] = [count, c.p, d, c.q, c.seasonal_p, seasonal_d, c.seasonal_q, c.period, c.intercept]
        for w in range(len(words)):  # small-loop(one model's nine words)
            plan.append(words[w])
    return arima_fit_set_run(route, places, plan) == len(grid)


def _ic_fold(device_ic: Bool, llf: List[Int], count: Int, grid: List[_Candidate], ic: Int, best_ic: Int,
             best: Int, keep_trace: Bool, ids: List[Int], table: List[Int], mut trace: List[Float64]) raises:
    """The running first-minimum order choice over the candidates, in trial order (sequential by nature: an earlier
    candidate wins a tie): the float32 criterion when the build's ARIMA answers order_caps & 4, else the float64 one;
    the host body on the host column, the device body on a GPU column (one context, read once per group).
    `keep_trace` (task T17, search(trace=True)): after each candidate's step, its criterion of every series of the
    group (the step's own `ic` words, which it writes for its compare) is appended to `trace` as rows of
    AUTOARIMA_TRACE_WIDTH words (`_trace_rows`); on a GPU column the step's copies are waited for first. Nothing
    of this runs for a search that does not ask (one Bool test per candidate)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        for t in range(len(llf)):  # driver-loop: over candidate orders (each fold one pass over the group's series)
            if device_ic:
                _ = ic_running_min_f32_host(llf[t], count, grid[t].penalty, t, ic, best_ic, best)
            else:
                _ = ic_running_min_f64_host(llf[t], count, grid[t].penalty, t, ic, best_ic, best)
            if keep_trace:
                _trace_rows(device_ic, ic, count, t, ids, table, trace)
    else:
        var ctx = process_ctx[CORE_DEVCTX_SLOT]()
        for t in range(len(llf)):  # driver-loop: over candidate orders (each fold one device launch over the series)
            device_ic_running_min(ctx, not device_ic, llf[t], count, grid[t].penalty, t, ic, best_ic, best)
            if keep_trace:
                ctx.synchronize()  # the step's criteria copied back to `ic` before they are read
                _trace_rows(device_ic, ic, count, t, ids, table, trace)


def _trace_rows(f32: Bool, ic: Int, count: Int, t: Int, ids: List[Int], table: List[Int],
                mut trace: List[Float64]):
    """Candidate t's trace rows (task T17): for each series of the group, its row of `ids`, the candidate's order (row
    t of `table`, AUTOARIMA_ORDER_WIDTH columns) and its criterion (float32 words when `f32`, else float64), appended
    to `trace`. Once per candidate of a search with trace=True; a host pass over the group's series."""
    for i in range(count):  # native data loop (one row per series of the group)
        trace.append(Float64(ids[i]))
        for c in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(the eight columns of one order)
            trace.append(Float64(table[t * AUTOARIMA_ORDER_WIDTH + c]))
        if f32:
            trace.append(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ic)[unsafe_offset=i]))
        else:
            trace.append(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ic)[unsafe_offset=i])


# ---------------------------------------------------------------- rows


#: One observation of one filter pass, in scalar operations (core/host_predict_threads.mojo's unit): the state of a
#: small order, as arima/host/arima_oracle.mojo counts it.
comptime _OBSERVATION_WORK = 64


def _fit_work(series: Int, n_obs: Int, maxiter: Int) -> Int:
    """One order's fit of `series` series: at most `maxiter` iterations, each about eight filter passes (a gradient's
    perturbed passes and the line search). What a unit costs, stated once per split; it moves no word."""
    return _OBSERVATION_WORK * series * n_obs * 8 * max(min(maxiter, 50), 1)


def _split_units(units: Int, series: Int) -> Bool:
    """Whether the independent units (candidates, models) run across the host workers (module note PARALLEL PLAN):
    the LARGER of the two splits, capped by the workers: the units when they fill the workers or are at least as many
    as the series; else the units run one after another on the calling thread and each unit's batched fit or query
    splits its series across the workers. Once per search group, fit or predict; the bits do not depend on it (every
    series is computed by the same body in the caller's floating-point environment).
    (audit-p3-n-autoarima: was `units >= workers or series < workers`, which split 18 candidates over 64 workers
    when 32 series would have kept 32 busy.)"""
    var workers = host_predict_workers()
    return units >= min(series, workers)


def _gather_rows(src: Int, ids: List[Int], width: Int, row_words: Int = 0) -> List[Float32]:
    """Rows `ids` of a row-major float32 matrix of `width` columns, in that order (the door's `gather_rows_bytes`),
    split across the host workers. `row_words`: the words from one row to the next when `src` is a part of its rows
    (0: `width`)."""
    var stride = row_words if row_words > 0 else width
    var count = len(ids)
    var gathered = List[Float32](length=count * width, fill=0.0)
    if count * width == 0:
        return gathered^
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=Int(gathered.unsafe_ptr()))
    var rows = ids.unsafe_ptr()
    var tasks = host_predict_task_count_work(count, count * width)
    var chunk = host_predict_chunk(count, tasks)

    def task(unit: Int) {imm source, imm target, imm rows, imm chunk, imm count, imm width, imm stride}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one host task's rows)
            unsafe_memcpy(dest=target.unsafe_offset(i * width), src=source.unsafe_offset(rows[unsafe_offset=i] * stride), count=width)

    host_parallelize(task, tasks)
    _ = len(ids)
    return gathered^


struct SeriesRows(Movable):
    """Some series of a batch, or their last observations, rows of their own: host words, or (lane w1180c) a slot of the
    hand-off store for a batch that lies in one; or the batch itself, where they are all of it."""
    var host: List[Float32]
    var there: MemberLeft
    var whole: Int  # the batch's own address or word; 0: `host` or `there` holds them

    def __init__(out self, var host: List[Float32]):
        self.host = host^
        self.there = MemberLeft(MemberHandoff())
        self.whole = 0

    def __init__(out self, whole: Int, var there: MemberHandoff):
        self.host = List[Float32]()
        self.there = MemberLeft(there^)
        self.whole = whole

    def address(self) -> Int:
        """What an entry reads them by: a host address, or a slot's word, below 0. This value is named past that read."""
        if self.whole != 0:
            return self.whole
        return member_x_word(self.there.slot.view()) if self.there.slot.given() else Int(self.host.unsafe_ptr())


def _series_rows(route: DeviceRoute, y: Int, batch: Int, n_obs: Int, ids: List[Int], span: Int) raises -> SeriesRows:
    """The last `span` observations of the series `ids` (ascending) of the batch at `y` (batch x n_obs, row-major): a host
    address's gathered on the host's workers, a slot's on the device, where a batch taken whole is read as it lies."""
    if y >= 0:
        return SeriesRows(_gather_rows(y + 4 * (n_obs - span), ids, span, n_obs))
    if len(ids) == batch and span == n_obs:
        return SeriesRows(y, MemberHandoff())
    # (a value that names the batch's slot and does not own it: nothing frees it here)
    var rows = member_handoff_adopt(route, member_word_view(y, batch, n_obs))
    var taken = MemberLeft(MemberHandoff())
    if len(ids) < batch:
        var numbers = List[Int64](capacity=len(ids))
        for i in range(len(ids)):  # native data loop (one row number a series)
            numbers.append(Int64(ids[i]))
        taken = MemberLeft(member_handoff_rows(rows, numbers))
    if span < n_obs:
        var last = List[Int32](capacity=span)
        for t in range(n_obs - span, n_obs):  # native data loop (one column number an observation)
            last.append(Int32(t))
        var cut = MemberLeft(member_handoff_new(route, len(ids), span))
        member_handoff_columns(route, taken.slot.view() if taken.slot.given() else rows.view(), last, cut.slot.view(), 0,
                               1.0)
        swap(taken, cut)
    var made = MemberHandoff()
    swap(made, taken.slot)
    return SeriesRows(0, made^)


def _gather_i32(src: Int, ids: List[Int]) -> List[Int32]:
    var picked = List[Int32](length=len(ids), fill=0)
    var source = _I32P(unsafe_from_address=src)
    for i in range(len(ids)):  # native data loop (one model's series: a block's flags, once per adoption)
        picked[i] = source[unsafe_offset=ids[i]]
    return picked^


# ---------------------------------------------------------------- search


def _select_listed_d(route: DeviceRoute, y: Int, batch: Int, n_obs: Int, seasonal_d: Int, period: Int,
                     ds: List[Int], mut d32: List[Int32]) raises:
    """d per series from a list with a gap, or in another order than 0, 1, ..: the listed values alone are tested, in
    the order given; a series takes the first at which the KPSS test finds it stationary, else the last. One test of
    the whole batch a value (the stationarity entry's kpss_test, select_d's own kernels), none of the last."""
    if not route.has_second:
        raise Error("RuntimeError: mojolearn core: this AutoARIMA route holds no stationarity entry")
    var tsa = route
    tsa.entry = route.second
    var last = len(ds) - 1
    for i in range(batch):  # native data loop (one word per series)
        d32[i] = Int32(-1)
    var flags = List[UInt8](length=batch, fill=UInt8(0))
    var stats = List[Float32](length=batch, fill=0.0)
    for j in range(last):  # driver-loop: over the bounded differencing options
        _ = tsa_kpss_run(tsa, y, Int(flags.unsafe_ptr()), Int(stats.unsafe_ptr()), batch, n_obs, ds[j], seasonal_d,
                         period, 0.05)
        for i in range(batch):  # native data loop (one word per series)
            if d32[i] < 0 and flags[i] != 0:
                d32[i] = Int32(ds[j])
    for i in range(batch):  # native data loop (one word per series)
        if d32[i] < 0:
            d32[i] = Int32(ds[last])
    _ = len(stats)


def _strong_seasons(route: DeviceRoute, y: Int, batch: Int, n_obs: Int, period: Int) raises -> List[Bool]:
    """Whether each series wants a seasonal difference: its seasonal strength above 0.64 (statsforecast 2.1.1
    arima.py `nsdiffs`, `seas_heuristic`), max(0, 1 - var(resid) / var(season + resid)) of the STL decomposition its
    mstl makes of one season: a seasonal window of 11, flat seasonal loess, straight trend and low-pass ones,
    statsmodels' window lengths, five inner passes, no robust one. A series of at most two seasons wants none, untested
    (`auto_arima_f`)."""
    var strong = List[Bool](length=batch, fill=False)
    if n_obs <= 2 * period:
        return strong^
    if not route.has_third:
        raise Error("RuntimeError: mojolearn core: this AutoARIMA route holds no decomposition entry")
    var low_pass = period + 1
    low_pass += 1 - low_pass % 2
    var trend = Int(ceil(1.5 * Float64(period) / (1.0 - 1.5 / 11.0)))
    trend += 1 - trend % 2
    var plan: List[Int] = [batch, n_obs, period, 11, trend, low_pass, 2 + 4, 1, 1, 1, 5, 0]
    var strength = List[Float32](length=batch, fill=0.0)
    var addresses: List[Int] = [y, Int(strength.unsafe_ptr())]
    _ = entry_ref_call(route.third, XS_STL_STRENGTH, addresses, plan, List[Float64]())
    for i in range(batch):  # native data loop (one word per series)
        strong[i] = strength[i] > Float32(0.64)
    return strong^


def _search_seasonal(route: DeviceRoute, arima: MemberRef, y: Int, batch: Int, n_obs: Int,
                     opts: AutoArimaOptions) raises -> AutoArimaSearch:
    """The search with D chosen per series (`_strong_seasons`): the series of each D searched together by the body
    below, D fixed and d's list clipped to it, and their answers put back in the caller's series order. One more
    gather of the rows; a search given one D never comes here."""
    var strong = _strong_seasons(route, y, batch, n_obs, opts.period)
    var found = AutoArimaSearch()
    found.batch = batch
    found.n_obs = n_obs
    found.maxiter = opts.maxiter
    found.d = List[Int64](length=batch, fill=Int64(0))
    found.order = List[Int64](length=batch * AUTOARIMA_ORDER_WIDTH, fill=Int64(0))
    found.ic = List[Float64](length=batch, fill=0.0)
    for seasonal_d in range(2):  # driver-loop: over the two seasonal differencing orders
        var ids = List[Int]()
        for i in range(batch):  # native data loop (one word per series)
            if strong[i] == (seasonal_d == 1):
                ids.append(i)
        if len(ids) == 0:
            continue
        var fixed = opts.copy()
        fixed.seasonal_test = False
        fixed.seasonal_d = seasonal_d
        fixed.ds = _options("d", opts.raw_ds, 0, 2 - seasonal_d)
        var rows = _series_rows(route, y, batch, n_obs, ids, n_obs)
        var part = _search_one_seasonal_d(route, arima, rows.address(), len(ids), n_obs, fixed)
        _ = rows^  # read through its address by the search
        for i in range(len(ids)):  # native data loop (one order row and two words per series)
            found.d[ids[i]] = part.d[i]
            found.ic[ids[i]] = part.ic[i]
            for c in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(the eight columns of one order)
                found.order[ids[i] * AUTOARIMA_ORDER_WIDTH + c] = part.order[i * AUTOARIMA_ORDER_WIDTH + c]
        var held = len(found.blocks)
        for g in range(len(part.groups)):  # driver-loop: over the chosen models
            var group = part.groups[g].copy()
            for j in range(len(group.ids)):  # native data loop (one model's series)
                group.ids[j] = ids[group.ids[j]]
            if group.block >= 0:
                group.block += held
            found.groups.append(group^)
        for b in range(len(part.blocks)):  # driver-loop: over the fit blocks
            var block = AutoArimaBlock()
            swap(block, part.blocks[b])  # moved: `part` ends here
            found.blocks.append(block^)
        for t in range(len(part.trace) // AUTOARIMA_TRACE_WIDTH):  # small-loop(the rows of a trace that was asked for)
            found.trace.append(Float64(ids[Int(part.trace[t * AUTOARIMA_TRACE_WIDTH])]))
            for c in range(1, AUTOARIMA_TRACE_WIDTH):  # small-loop(one trace row)
                found.trace.append(part.trace[t * AUTOARIMA_TRACE_WIDTH + c])
    return found^


def _refuse_missing(route: DeviceRoute, y: Int, batch: Int, n_obs: Int) raises:
    """A search takes no missing value on any column: its stationarity test reads every value, and its candidates would be
    compared over different ones (ARIMA itself fits a series with gaps). One pass over the caller's series a search, split
    over the host's workers; the first bad index is named. A series in a slot is tested there, one flag home; it comes home
    for the refusal alone, whose index the same pass then names."""
    if y >= 0:
        _refuse_missing_host(y, batch, n_obs)
        return
    var view = member_word_view(y, batch, n_obs)
    if not member_handoff_finite(route, view):
        var home = member_handoff_home(route, view)
        _refuse_missing_host(Int(home.unsafe_ptr()), batch, n_obs)
        _ = len(home)  # read through its address above


def _refuse_missing_host(y: Int, batch: Int, n_obs: Int) raises:
    """`_refuse_missing` of host words."""
    var count = batch * n_obs
    var src = _F32P(unsafe_from_address=y)
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var first = List[Int](length=tasks, fill=-1)
    var first_at = first.unsafe_ptr()

    def task(unit: Int) {imm src, imm chunk, imm count, imm first_at}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # native data loop (one task's values)
            if not isfinite(src[unsafe_offset=i]):
                first_at[unsafe_offset=unit] = i
                break

    host_parallelize(task, tasks)
    for t in range(len(first)):  # small-loop(one word a task)
        if first[t] >= 0:
            raise Error("ValueError: AutoARIMA: y contains a non-finite value at index " + String(first[t])
                        + "; the order search takes no missing values: fill them, or fit an ARIMA of a chosen order")


def autoarima_search_run(route: DeviceRoute, arima: MemberRef, y: Int, batch: Int, n_obs: Int,
                         opts: AutoArimaOptions) raises -> AutoArimaSearch:
    """`AutoARIMA.search` over the row-major float32 series `y` (batch x n_obs), a host address or the word of a hand-off
    slot, whose series no step of the search brings home. Nothing of the caller's state changes here: the result is
    committed by the caller."""
    if batch <= 0 or n_obs <= 0:
        raise Error("ValueError: AutoARIMA endog must be a nonempty matrix")
    _refuse_missing(route, y, batch, n_obs)
    if opts.seasonal_test:
        return _search_seasonal(route, arima, y, batch, n_obs, opts)
    return _search_one_seasonal_d(route, arima, y, batch, n_obs, opts)


def _search_one_seasonal_d(route: DeviceRoute, arima: MemberRef, y: Int, batch: Int, n_obs: Int,
                           opts: AutoArimaOptions) raises -> AutoArimaSearch:
    """The search with D fixed (`opts.seasonal_d`), the door's body in its order (module note)."""
    # the observations a candidate is fitted on: the last `truncate` (statsforecast's truncate), or all
    var span = opts.truncate if opts.truncate > 0 and opts.truncate < n_obs else n_obs
    # the search words of the route's ARIMA entry, read once per search (the door's)
    var caps = arima_order_caps_run(route)
    var switches = arima_search_switches_run(route)
    var device_ic = (caps & 4) != 0
    var period = opts.period
    var seasonal_d = opts.seasonal_d
    ref ds = opts.ds
    var d32 = List[Int32](length=batch, fill=0)
    if len(ds) == 1:
        for i in range(batch):  # native data loop (one word per series: the one d option)
            d32[i] = Int32(ds[0])
    else:
        var listed = False  # another list than 0, 1, ..., d_max
        for i in range(len(ds)):  # driver-loop: over the bounded differencing options
            listed = listed or ds[i] != i
        var d_max = ds[len(ds) - 1]
        if listed:
            _select_listed_d(route, y, batch, n_obs, seasonal_d, period, ds, d32)
        else:
            # select_d on the stationarity entry of this route's column (tsa/autoarima_rows.mojo: `second`)
            if not route.has_second:
                raise Error("RuntimeError: mojolearn core: this AutoARIMA route holds no stationarity entry")
            var tsa = route
            tsa.entry = route.second
            _ = tsa_select_d_run(tsa, y, Int(d32.unsafe_ptr()), batch, n_obs, seasonal_d, period, d_max, 0.05)
    var found = AutoArimaSearch()
    found.batch = batch
    found.n_obs = n_obs
    found.maxiter = opts.maxiter
    found.d = List[Int64](length=batch, fill=Int64(0))
    found.order = List[Int64](length=batch * AUTOARIMA_ORDER_WIDTH, fill=Int64(0))
    found.ic = List[Float64](length=batch, fill=0.0)
    # the series of each d, ascending (the door's bincount and select_fold over the d words)
    var by_d = List[List[Int]](length=3, fill=List[Int]())
    for i in range(batch):  # native data loop (one word per series)
        var word = Int(d32[i])
        if word < 0 or word > 2:
            raise Error("RuntimeError: AutoARIMA: a differencing order outside 0 .. 2")
        found.d[i] = Int64(word)
        by_d[word].append(i)
    # invariant across the groups: the plain (non-seasonal, no order 4) grid decision
    var plain = period == 0 and seasonal_d == 0
    for i in range(len(opts.ps)):  # driver-loop: over AR candidate metadata once per search
        plain = plain and opts.ps[i] != 4
    for i in range(len(opts.qs)):  # driver-loop: over MA candidate metadata once per search
        plain = plain and opts.qs[i] != 4
    var maxiter = opts.maxiter
    for d in range(3):  # driver-loop: over the three differencing groups
        ref ids = by_d[d]
        var count = len(ids)
        if count == 0:
            continue
        var sub = _series_rows(route, y, batch, n_obs, ids, span)
        var sub_at = sub.address()
        var ks = opts.ks.copy()
        if opts.auto_k:
            ks = List[Int]()
            if d + seasonal_d > 1:
                ks.append(0)
            else:
                ks.append(1)
        var grid = List[_Candidate]()
        var table = List[Int]()
        var packed = List[Int]()
        var pens = List[Float64]()
        for ip in range(len(opts.ps)):  # driver-loop: over AR candidate metadata
            for iq in range(len(opts.qs)):  # driver-loop: over MA candidate metadata
                for isp in range(len(opts.seasonal_ps)):  # driver-loop: over seasonal AR candidate metadata
                    for isq in range(len(opts.seasonal_qs)):  # driver-loop: over seasonal MA candidate metadata
                        for ik in range(len(ks)):  # driver-loop: over intercept candidate metadata
                            var p = opts.ps[ip]
                            var q = opts.qs[iq]
                            var sp = opts.seasonal_ps[isp]
                            var sq = opts.seasonal_qs[isq]
                            var k = ks[ik]
                            if p + q + sp + sq + k == 0:
                                continue
                            var s = period if sp + seasonal_d + sq != 0 else 0
                            var penalty = _penalty(p + q + sp + sq + k + 1, opts.criterion, span, d, seasonal_d, s)
                            grid.append(_Candidate(p, q, sp, sq, s, k, penalty))
                            table.append(p)
                            table.append(d)
                            table.append(q)
                            table.append(sp)
                            table.append(seasonal_d)
                            table.append(sq)
                            table.append(s)
                            table.append(k)
                            packed.append(p)
                            packed.append(q)
                            packed.append(sp)
                            packed.append(sq)
                            packed.append(k)
                            pens.append(penalty)
        var trials = len(grid)
        if trials == 0:
            raise Error("ValueError: AutoARIMA: no (p, q, P, Q, k) order to try")
        var best = List[Int64](length=count, fill=Int64(0))
        var best_ic32 = List[Float32](length=count, fill=0.0)
        var best_ic64 = List[Float64](length=count, fill=0.0)
        var ic_k32 = List[Float32](length=count, fill=0.0)
        var ic_k64 = List[Float64](length=count, fill=0.0)
        var grouped = List[Float32]()
        var has_grouped = False
        var block = AutoArimaBlock()
        var has_block = False
        var chosen = False
        # (lane w1180c) 'css' and 'css-ml' too, on a column whose search stays on its device: the candidates' conditional
        # optima are found together there, before their exact likelihoods (arima/impl/css_order_set.mojo). Of the older
        # grouped entries, below, none does
        if (span > 2 and (switches & ARIMA_SWITCH_ORDER_BATCH) != 0 and arima_route_searches(route)):
            if (caps & 1) != 0 and (plain or (caps & 2) != 0):
                var best32 = List[Int32](length=count, fill=0)
                var expected = count if device_ic else trials * count
                var res = List[Float32](length=expected, fill=0.0)
                var plan: List[Int] = [count, span, d, seasonal_d, period, maxiter, (1 if device_ic else 0) + 2 * opts.method]
                for w in range(len(packed)):  # driver-loop: over the candidate plan words of this group
                    plan.append(packed[w])
                var written = arima_order_search_device_run(route, sub_at, Int(res.unsafe_ptr()),
                                                            Int(best32.unsafe_ptr()), plan, pens)
                if written != 0 and written != expected:
                    raise Error("RuntimeError: AutoARIMA: incomplete grouped search output")
                if written != 0:
                    if device_ic:
                        chosen = True
                        for i in range(count):  # native data loop (one word per series of the group)
                            best[i] = Int64(best32[i])
                            best_ic32[i] = res[i]
                        if opts.trace:
                            # task T17, search(trace=True): the device choice keeps only each series' best criterion,
                            # so the same grouped entry runs once more with its likelihood output (plan word 6 = 0,
                            # trials x count words, the same likelihood kernel), and the float32 fold of `_ic_fold`
                            # (the criterion formula of the device choice) writes every candidate's rows into the
                            # trace; its own choice is discarded (the choice above stands). Only when trace is asked.
                            var plan2 = plan.copy()
                            plan2[6] = 2 * opts.method
                            var lls = List[Float32](length=trials * count, fill=0.0)
                            var picked = List[Int32](length=count, fill=0)
                            var wrote2 = arima_order_search_device_run(route, sub_at, Int(lls.unsafe_ptr()),
                                                                       Int(picked.unsafe_ptr()), plan2, pens)
                            if wrote2 != trials * count:
                                raise Error("RuntimeError: AutoARIMA: incomplete grouped likelihood output for the "
                                    + "trace")
                            var rows_at = List[Int](length=trials, fill=0)
                            for t in range(trials):  # driver-loop: over the candidates' rows of the likelihoods
                                rows_at[t] = Int(lls.unsafe_ptr()) + t * count * 4
                            var scratch_ic = List[Float32](length=count, fill=0.0)
                            var scratch_best_ic = List[Float32](length=count, fill=0.0)
                            var scratch_best = List[Int64](length=count, fill=Int64(0))
                            _ic_fold(True, rows_at, count, grid, Int(scratch_ic.unsafe_ptr()),
                                     Int(scratch_best_ic.unsafe_ptr()), Int(scratch_best.unsafe_ptr()), True, ids, table,
                                     found.trace)
                            _ = len(lls)  # read through `rows_at` above (AGENTS.md part 6)
                            _ = len(picked)
                            _ = len(scratch_ic)
                            _ = len(scratch_best_ic)
                            _ = len(scratch_best)
                    else:
                        grouped = res^
                        has_grouped = True
            elif plain and opts.method == ARIMA_METHOD_MLE:
                var compact: List[Int] = [count, span, d, maxiter]
                var offsets = List[Int]()
                var off = 0
                for t in range(trials):  # driver-loop: over candidate search plan metadata
                    compact.append(grid[t].p)
                    compact.append(grid[t].q)
                    compact.append(grid[t].intercept)
                    offsets.append(off)
                    off += count * (3 * (grid[t].p + grid[t].q + grid[t].intercept + 1) + 1)
                var ll = List[Float32](length=trials * count, fill=0.0)
                var written = 0
                if (switches & ARIMA_SWITCH_SEARCH_REUSE) != 0 and span == n_obs:  # (a part's fit is no fit of the whole)
                    var fitf = List[Float32](length=max(off, 1), fill=0.0)
                    var fiti = List[Int32](length=max(2 * count * trials, 1), fill=0)
                    written = arima_order_search_fit_run(route, sub_at, Int(ll.unsafe_ptr()), Int(fitf.unsafe_ptr()),
                                                         Int(fiti.unsafe_ptr()), compact)
                    block.f = fitf^
                    block.flags = fiti^
                    block.offsets = offsets^
                    block.rows = count
                    has_block = True
                else:
                    written = arima_order_search_run(route, sub_at, Int(ll.unsafe_ptr()), compact)
                if written == 0:
                    has_block = False
                elif written != trials * count:
                    raise Error("RuntimeError: AutoARIMA: incomplete grouped likelihood output")
                else:
                    # the block takes these likelihoods by move once the fold below has read them (care-series:
                    # was a copy of every candidate's row here)
                    grouped = ll^
                    has_grouped = True
        if not chosen:
            var llfs = List[List[Float32]]()
            var addresses = List[Int](length=trials, fill=0)
            if has_grouped:
                for t in range(trials):  # driver-loop: over the candidates' rows of the grouped likelihoods
                    addresses[t] = Int(grouped.unsafe_ptr()) + t * count * 4
            else:
                llfs = _candidate_llfs(route, arima, sub_at, count, span, d, seasonal_d, maxiter, opts.method, grid)
                for t in range(trials):  # driver-loop: over the candidates' likelihood rows
                    addresses[t] = Int(llfs[t].unsafe_ptr())
            if device_ic:
                _ic_fold(True, addresses, count, grid, Int(ic_k32.unsafe_ptr()), Int(best_ic32.unsafe_ptr()),
                         Int(best.unsafe_ptr()), opts.trace, ids, table, found.trace)
            else:
                _ic_fold(False, addresses, count, grid, Int(ic_k64.unsafe_ptr()), Int(best_ic64.unsafe_ptr()),
                         Int(best.unsafe_ptr()), opts.trace, ids, table, found.trace)
            _ = len(llfs)  # read through the addresses above (AGENTS.md part 6: named again past the last read)
            _ = len(grouped)
            _ = len(ic_k32)
            _ = len(ic_k64)
        _ = sub^  # the grouped entries and the candidate fits read it by address
        # the chosen order and criterion of every series of the group (the door's table gather and scatters)
        var members = List[List[Int]](length=trials, fill=List[Int]())
        for i in range(count):  # native data loop (one chosen trial per series)
            var t = Int(best[i])
            if t < 0 or t >= trials:
                raise Error("RuntimeError: AutoARIMA: a chosen order outside the candidate table")
            var row = ids[i]
            for c in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(the eight columns of one order)
                found.order[row * AUTOARIMA_ORDER_WIDTH + c] = Int64(table[t * AUTOARIMA_ORDER_WIDTH + c])
            found.ic[row] = Float64(best_ic32[i]) if device_ic else best_ic64[i]
            members[t].append(i)
        # the models in trial order, each with its series and its rows of this group's fit block
        var block_index = len(found.blocks) if has_block else -1
        for t in range(trials):  # driver-loop: over selected candidate model groups
            if len(members[t]) == 0:
                continue
            var group = AutoArimaGroup()
            for c in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(the eight columns of one order)
                group.order.append(table[t * AUTOARIMA_ORDER_WIDTH + c])
            for j in range(len(members[t])):  # native data loop (one model's series)
                group.ids.append(ids[members[t][j]])
            group.block = block_index
            group.trial = t
            swap(group.local, members[t])  # moved, not copied (members[t] is not read again)
            found.groups.append(group^)
        if has_block:
            # has_block holds only with the grouped likelihoods (the plain grouped branch), read above by address
            block.ll = grouped^
            found.blocks.append(block^)
    return found^


# ---------------------------------------------------------------- fit


def _adopt(route: DeviceRoute, arima: MemberRef, state: Int, sub: SeriesRows, n_obs: Int, block: AutoArimaBlock,
           group: AutoArimaGroup) raises:
    """The chosen model ADOPTED from the search's fit block (bindings/tsa_autoarima_native_door.mojo `_adopt_reuse`
    and bindings/tsa_arima_native_door.mojo `_adopt`): its rows of params, x, x0, the likelihoods and fx, n_iter and
    retcode gathered; aic / bic by the plain fit's criterion kernel; every block IMPORTED (copied) into the state."""
    var trial = group.trial
    var rows = block.rows
    var n_offsets = len(block.offsets)
    var count = len(group.ids)
    var big_n = group.order[0] + group.order[2] + group.order[3] + group.order[5] + group.order[7] + 1
    if (trial < 0 or trial >= n_offsets or rows <= 0 or len(block.flags) < 2 * rows * n_offsets
            or len(block.ll) < rows * n_offsets):
        raise Error("ValueError: AutoARIMA search reuse dimensions disagree")
    var offset = block.offsets[trial]
    if offset < 0 or offset + rows * (3 * big_n + 1) > len(block.f):
        raise Error("ValueError: AutoARIMA selected search block is incomplete")
    if len(group.local) != count:
        raise Error("ValueError: AutoARIMA search reuse local indices disagree")
    var base = Int(block.f.unsafe_ptr())
    var params = _gather_rows(base + 4 * offset, group.local, big_n)
    var x = _gather_rows(base + 4 * (offset + rows * big_n), group.local, big_n)
    var x0 = _gather_rows(base + 4 * (offset + 2 * rows * big_n), group.local, big_n)
    var llf = _gather_rows(Int(block.ll.unsafe_ptr()) + 4 * trial * rows, group.local, 1)
    var fx = _gather_rows(base + 4 * (offset + 3 * rows * big_n), group.local, 1)
    var n_iter = _gather_i32(Int(block.flags.unsafe_ptr()) + 4 * 2 * rows * trial, group.local)
    var retcode = _gather_i32(Int(block.flags.unsafe_ptr()) + 4 * (2 * rows * trial + rows), group.local)
    var stats = List[Float32](length=2 * count, fill=0.0)
    var flags = List[Int32](length=2 * count, fill=0)
    for i in range(count):  # native data loop (one model's series: the two stats and flags rows)
        stats[i] = llf[i]
        stats[count + i] = fx[i]
        flags[i] = n_iter[i]
        flags[count + i] = retcode[i]
    var ics = List[Float64](length=2 * count, fill=0.0)
    if not arima_route_has_ic(route):
        raise Error("AttributeError: the ARIMA binding has no arima_ic_from_loglike")
    var order7: List[Int] = [group.order[0], group.order[1], group.order[2], group.order[3], group.order[4],
                             group.order[5], group.order[6]]
    var pens = _penalties(order7, big_n, n_obs)
    var written = arima_ic_run(route, Int(stats.unsafe_ptr()), Int(ics.unsafe_ptr()), count, pens[0], pens[1])
    if written != count:
        raise Error("RuntimeError: mojolearn ARIMA: the criterion kernel wrote " + String(written)
            + " series, batch_size is " + String(count))
    var scalars: List[Float64] = [0.0, Float64(count), Float64(n_obs), 0.0, Float64(big_n)]
    _arima_import(route, arima, state, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 5, MEMBER_F64))
    _arima_import(route, arima, state, _ARIMA_SERIES, member_word_view(sub.address(), count, n_obs))
    _arima_import(route, arima, state, _ARIMA_PARAMS, MemberMatrix(Int(params.unsafe_ptr()), count, big_n))
    _arima_import(route, arima, state, _ARIMA_X, MemberMatrix(Int(x.unsafe_ptr()), count, big_n))
    _arima_import(route, arima, state, _ARIMA_X0, MemberMatrix(Int(x0.unsafe_ptr()), count, big_n))
    _arima_import(route, arima, state, _ARIMA_STATS, MemberMatrix(Int(stats.unsafe_ptr()), 1, 2 * count))
    _arima_import(route, arima, state, _ARIMA_FLAGS, MemberMatrix(Int(flags.unsafe_ptr()), 1, 2 * count, MEMBER_I32))
    _arima_import(route, arima, state, _ARIMA_ICS, MemberMatrix(Int(ics.unsafe_ptr()), 1, 2 * count, MEMBER_F64))
    var done = MemberCall(route, state)
    done.flags = MEMBER_IMPORT_DONE
    _ = member_call(arima, MEMBER_OP_IMPORT, done)
    # every list above was read through its address by an IMPORT (copied in): named again past the last one
    _ = len(scalars)
    _ = len(params)
    _ = len(x)
    _ = len(x0)
    _ = len(stats)
    _ = len(flags)
    _ = len(ics)
    # (`sub` is the caller's, which names it after this call)


def _fit_model(route: DeviceRoute, arima: MemberRef, y: Int, search: AutoArimaSearch, g: Int,
               maxiter: Int, method: Int) raises -> Int:
    """One chosen model's ARIMA state (the door's `autoarima_fit` loop body): its series gathered; adopted from the
    search's fit block when that block exists (an 'ml' search's only) and the fit is 'ml' at the search's maxiter,
    else fitted by `method` (the member's own series-major fit) and then holding its own copy of the series."""
    ref group = search.groups[g]
    var count = len(group.ids)
    var sub = _series_rows(route, y, search.batch, search.n_obs, group.ids, search.n_obs)
    var state = _arima_new(route, arima, _arima_words(group.order, maxiter, method))
    try:
        if group.block >= 0 and maxiter == search.maxiter and method == ARIMA_METHOD_MLE:
            _adopt(route, arima, state, sub, search.n_obs, search.blocks[group.block], group)
        else:
            _arima_fit_major(route, arima, state, sub.address(), count, search.n_obs)
            _arima_own(route, arima, state)
        _ = sub.whole  # borrowed by the fit until the state's own copy above
        return state
    except error:
        _arima_free_quiet(route, arima, state)
        raise error^


def _fit_models_set(route: DeviceRoute, arima: MemberRef, y: Int, search: AutoArimaSearch, maxiter: Int, method: Int,
                    mut handles: List[Int]) raises -> Bool:
    """The chosen models of a GPU column fitted beside each other (lane w1198; arima/impl/fit_set.mojo), each then adopted
    from its fit block as a search's is (`_adopt`), its state in `handles`. False: one model, models the search has fitted
    already, or a set the entry did not take; nothing is made then. A refusal frees what it made."""
    var groups = len(search.groups)
    if groups < 2 or not arima_route_has_ic(route) or not _route_fits_sets(route):
        return False
    if maxiter == search.maxiter and method == ARIMA_METHOD_MLE and len(search.blocks) > 0:
        return False
    var series = List[SeriesRows](capacity=groups)
    var blocks = List[AutoArimaBlock](capacity=groups)
    var places = List[Int](capacity=4 * groups)
    var plan: List[Int] = [search.n_obs, maxiter, method]
    for g in range(groups):  # driver-loop: over the chosen models
        ref group = search.groups[g]
        ref o = group.order  # p, d, q, P, D, Q, s, k
        var count = len(group.ids)
        var block = AutoArimaBlock()
        block.rows = count
        block.offsets.append(0)
        block.f = List[Float32](length=count * (3 * (o[0] + o[2] + o[3] + o[5] + o[7] + 1) + 1), fill=0.0)
        block.flags = List[Int32](length=2 * count, fill=0)
        block.ll = List[Float32](length=count, fill=0.0)
        series.append(_series_rows(route, y, search.batch, search.n_obs, group.ids, search.n_obs))
        places.append(series[g].address())
        places.append(Int(block.f.unsafe_ptr()))
        places.append(Int(block.flags.unsafe_ptr()))
        places.append(Int(block.ll.unsafe_ptr()))
        blocks.append(block^)  # (moved: its lists' words stay where they are)
        plan.append(count)
        for w in range(AUTOARIMA_ORDER_WIDTH):  # small-loop(one order)
            plan.append(o[w])
    if arima_fit_set_run(route, places, plan) != groups:
        return False
    try:
        for g in range(groups):  # driver-loop: over the chosen models
            var own = search.groups[g].copy()
            own.trial = 0
            own.local = List[Int](capacity=len(own.ids))
            for i in range(len(own.ids)):  # native data loop (one row number a series of the model)
                own.local.append(i)
            handles[g] = _arima_new(route, arima, _arima_words(own.order, maxiter, method))
            _adopt(route, arima, handles[g], series[g], search.n_obs, blocks[g], own)
    except error:
        for g in range(groups):  # driver-loop: over the states made here (refusal path)
            _arima_free_quiet(route, arima, handles[g])
            handles[g] = 0
        raise error^
    _ = len(series)  # read through their addresses above
    _ = len(blocks)
    return True


def autoarima_fit_run(route: DeviceRoute, arima: MemberRef, y: Int, search: AutoArimaSearch,
                      maxiter: Int, method: Int) raises -> List[Int]:
    """`AutoARIMA.fit`: one ARIMA state per chosen model, fitted by the ARIMA method code `method` (module note PARALLEL
    PLAN: across the host's workers on the host column, as a set on a GPU column). STAGED: on any refusal every state made here is freed and the earliest model's refusal raised; the
    caller replaces its previous states only with a whole new list."""
    var groups = len(search.groups)
    var handles = List[Int](length=groups, fill=0)
    var errors = List[String](length=groups, fill=String(""))
    var failed = List[Int](length=groups, fill=0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var handles_at = handles.unsafe_ptr()
        var errors_at = errors.unsafe_ptr()
        var failed_at = failed.unsafe_ptr()
        var search_at = Pointer(to=search)

        def task(g: Int) {imm handles_at, imm errors_at, imm failed_at, imm search_at, imm route, imm arima, imm y,
                           imm maxiter, imm method}:
            try:
                handles_at[unsafe_offset=g] = _fit_model(route, arima, y, search_at[], g, maxiter, method)
            except error:
                failed_at[unsafe_offset=g] = 1
                errors_at[unsafe_offset=g] = String(error)

        if _split_units(groups, search.batch):
            # the models' series together are the batch; a model whose fit the search kept is a copy and one filter pass
            var kept = maxiter == search.maxiter and method == ARIMA_METHOD_MLE and len(search.blocks) > 0
            var work = _OBSERVATION_WORK * search.batch * search.n_obs
            host_parallelize(task, groups, work if kept else _fit_work(search.batch, search.n_obs, maxiter))
        else:
            for g in range(groups):  # driver-loop: over models, each fit splitting its own series across the workers
                task(g)
    else:
        if _fit_models_set(route, arima, y, search, maxiter, method, handles):
            return handles^
        for g in range(groups):  # driver-loop: over chosen models (each fit batched across its series on the device)
            try:
                handles[g] = _fit_model(route, arima, y, search, g, maxiter, method)
            except error:
                failed[g] = 1
                errors[g] = String(error)
                break
    for g in range(groups):  # driver-loop: over the models' outcomes, in model order
        if failed[g] != 0:
            for h in range(groups):  # driver-loop: over the states made by this fit (refusal path)
                _arima_free_quiet(route, arima, handles[h])
            raise Error(errors[g])
    return handles^


# ---------------------------------------------------------------- predict / forecast


def _predict_model(route: DeviceRoute, arima: MemberRef, group: AutoArimaGroup, handle: Int, dst: Int, start: Int,
                   steps: Int, span: Bool) raises:
    """One model's predict (span: `predict(start, end)`) or forecast, series x steps, its rows scattered into the
    series' rows of `dst` (batch x steps), the door's per-group query and `scatter_rows_bytes`."""
    var rows = len(group.ids)
    var part = List[Float32](length=rows * steps, fill=0.0)
    var call = MemberCall(route, handle)
    call.dst = MemberMatrix(Int(part.unsafe_ptr()), rows, steps)
    call.flags = (MEMBER_SERIES_MAJOR | MEMBER_PREDICT_SPAN) if span else MEMBER_SERIES_MAJOR
    call.classes = start
    _ = member_call(arima, MEMBER_OP_PREDICT, call)
    var target = _F32P(unsafe_from_address=dst)
    var source = _F32P(unsafe_from_address=Int(part.unsafe_ptr()))
    for i in range(rows):  # native data loop (one model's series: one row copy each)
        unsafe_memcpy(dest=target.unsafe_offset(group.ids[i] * steps), src=source.unsafe_offset(i * steps), count=steps)
    _ = len(part)


def _predict_slot(route: DeviceRoute, arima: MemberRef, handle: Int, into: MemberMatrix, start: Int, span: Bool) raises:
    """One model's predict or forecast, series x steps, left in the hand-off slot `into` (the ARIMA member's own form of a
    device answer)."""
    var call = MemberCall(route, handle)
    call.dst = into
    call.flags = (MEMBER_SERIES_MAJOR | MEMBER_PREDICT_SPAN) if span else MEMBER_SERIES_MAJOR
    call.classes = start
    _ = member_call(arima, MEMBER_OP_PREDICT, call)


def _predict_there(route: DeviceRoute, arima: MemberRef, search: AutoArimaSearch, handles: List[Int], dst: Int,
                   start: Int, steps: Int, span: Bool) raises:
    """`autoarima_predict_run` into the slot the negative word `dst` names (lane w1180b); no forecast visits the host. One
    model of every series writes it itself; the rows of several, each model's in a slot of its own, are joined one model
    behind another and then taken in the series' order, on the device: three store calls a predict, whatever the models."""
    var into = member_word_view(dst, search.batch, steps)
    var groups = len(search.groups)
    if groups == 1:
        _predict_slot(route, arima, handles[0], into, start, span)
        return
    var held = List[MemberLeft](capacity=groups)
    var words = List[Int](capacity=groups)
    for g in range(groups):  # driver-loop: over chosen models (each query batched across its series on the device)
        held.append(MemberLeft(member_handoff_new(route, len(search.groups[g].ids), steps)))
        _predict_slot(route, arima, handles[g], held[g].slot.view(), start, span)
        words.append(member_x_word(held[g].slot.view()))
    autoarima_join(route, search, words, into, steps)
    _ = len(held)  # read by the join above


def autoarima_model_there(route: DeviceRoute, arima: MemberRef, handle: Int, word: Int, rows: Int, start: Int, steps: Int,
                          span: Bool) raises:
    """One chosen model's predictions, its `rows` series x steps, left in the slot `word` names (an interval's: the member's
    `_interval_there`)."""
    _predict_slot(route, arima, handle, member_word_view(word, rows, steps), start, span)


def autoarima_join(route: DeviceRoute, search: AutoArimaSearch, words: List[Int], into: MemberMatrix, steps: Int) raises:
    """The rows of every chosen model, each model's (its series x steps) in the slot `words[g]` names, joined one model behind
    another and taken in the series' order into the hand-off view `into` (batch x steps), on the device."""
    var parts = MemberBlockParts()
    var place = List[Int64](length=search.batch, fill=Int64(0))  # each series' row among the joined ones
    var at = 0
    for g in range(len(search.groups)):  # small-loop(the chosen models)
        ref ids = search.groups[g].ids
        parts.words_at(words[g], len(ids) * steps)
        for i in range(len(ids)):  # native data loop (one row number a series)
            place[ids[i]] = Int64(at + i)
        at += len(ids)
    var joined = MemberLeft(member_handoff_block(route, parts))
    joined.slot.rows = at
    joined.slot.cols = steps
    var ordered = MemberLeft(member_handoff_rows(joined.slot, place))
    member_handoff_columns(route, ordered.slot.view(), member_identity_columns(steps), into, 0, 1.0)
    _ = joined.slot.given()  # both are read by the store calls above
    _ = ordered.slot.given()


def autoarima_predict_run(route: DeviceRoute, arima: MemberRef, search: AutoArimaSearch, handles: List[Int],
                          dst: Int, start: Int, steps: Int, span: Bool) raises:
    """`AutoARIMA.predict(start, end)` (span) or `forecast(nsteps)`: dst is batch x steps float32, row-major, a host address
    or a hand-off slot's word (`_predict_there`); every model writes its own series' rows (module note PARALLEL PLAN: across
    the host's workers on the host column). A refusal raises the earliest model's words."""
    var groups = len(search.groups)
    if len(handles) != groups:
        raise Error("RuntimeError: AutoARIMA: call fit() first")
    if dst < 0:
        _predict_there(route, arima, search, handles, dst, start, steps, span)
        return
    var errors = List[String](length=groups, fill=String(""))
    var failed = List[Int](length=groups, fill=0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var errors_at = errors.unsafe_ptr()
        var failed_at = failed.unsafe_ptr()
        var search_at = Pointer(to=search)
        var handles_at = handles.unsafe_ptr()

        def task(g: Int) {imm errors_at, imm failed_at, imm search_at, imm handles_at, imm route, imm arima, imm dst,
                           imm start, imm steps, imm span}:
            try:
                _predict_model(route, arima, search_at[].groups[g], handles_at[unsafe_offset=g], dst, start, steps, span)
            except error:
                failed_at[unsafe_offset=g] = 1
                errors_at[unsafe_offset=g] = String(error)

        if _split_units(groups, search.batch):
            # a filter pass over the training series, then the steps
            host_parallelize(task, groups, _OBSERVATION_WORK * search.batch * (search.n_obs + steps))
        else:
            for g in range(groups):  # driver-loop: over models, each query splitting its own series across the workers
                task(g)
    else:
        for g in range(groups):  # driver-loop: over chosen models (each query batched across its series on the device)
            _predict_model(route, arima, search.groups[g], handles[g], dst, start, steps, span)
    for g in range(groups):  # driver-loop: over the models' outcomes, in model order
        if failed[g] != 0:
            raise Error(errors[g])
    _ = len(handles)


def autoarima_free_models(route: DeviceRoute, arima: MemberRef, handles: List[Int]):
    """Every model state of a fit returned (a refit, a new search, FREE). A failure is not raised: the states are
    the ARIMA member's, released by handle; a stale one is the member's own refusal."""
    for h in range(len(handles)):  # driver-loop: over the fit's model states
        _arima_free_quiet(route, arima, handles[h])
