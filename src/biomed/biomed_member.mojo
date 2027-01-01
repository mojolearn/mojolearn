# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BIOMED MEMBER FAMILY (lane NEW-BIOMED, 2026-12-06; core/member_abi.mojo): the healthcare and biomedical
estimators served through the C library's member calls, one entry `biomed_member_v2` for every kind:

  kind 0  CoxTimeVaryingFitter   (survival/cox_tv.mojo: lifelines' CoxTimeVaryingFitter, R's coxph on (start, stop])
  kind 1  ComBat                 (combat/combat.mojo: neuroCombat's harmonization as a fitted transformer)

The family number is MEMBER_FAMILY_BIOMED (core/member_families.mojo; the wiring lane assigns it: WIRING LINES of
~/mojolearn-evidence/briefs-20261206/new-biomed-RESULT.md). The schema is core/schema/biomed.json, the route rows
core/member_route_rows_biomed.mojo.

THE COLUMN. `call.route.device` DEVICE_CPU: every step on the host cores (survival/run.mojo `run_host`, the host
bodies of combat/combat.mojo); a GPU column: the time-varying fit's request through `route.entry` (the survival
device entry, survival/native_entry.mojo `survival_native_v1`: the shared Cox fit's device column) and its
concordance on survival/cox_tv_device.mojo; ComBat's per-feature steps on combat/combat_device.mojo. The same bodies
on both columns, so the same words.

NEW WORDS (`params`, BIOMED_PARAM_COUNT float64 words; the schema packs them):
  [0] kind
  CoxTimeVaryingFitter: [1] alpha, [2] penalizer, [3] l1_ratio, [4] the constructor's strata column (-1: none),
                        [5] ties (0 efron, 1 breslow)
  ComBat:               [1] batch column, [2] eb (0 / 1), [3] parametric (0 / 1), [4] mean_only (0 / 1),
                        [5] ref_batch given (0 / 1), [6] ref_batch's label, [7] the count of categorical columns,
                        [8] the count of continuous columns; then the categorical columns and the continuous columns
                        as given (the schema's count_tail words), so `param_count` = 9 + both counts
FIT OPTIONS (MEMBER_FIT_OPTIONS: `call.params` holds `param_count` words for this one FIT):
  CoxTimeVaryingFitter: [0] event_col, [1] start_col, [2] stop_col, [3] id_col (-1), [4] weights_col (-1),
                        [5] strata (-1: the constructor's), [6] robust (0 / 1), [7] step_size, [8] precision,
                        [9] r_precision, [10] max_steps, [11..15] fit_options (survival/surv_member_words.mojo
                        `surv_tv_fit_options_hook`), [16] initial_point's count, [17] formula's (minus its bytes),
                        [18] formula given (0 / 1), [19] initial_point given (0 / 1); then the values of
                        initial_point and the bytes of formula
  ComBat:               none
THE CALLS: FIT x = the table (dense host float32, n x columns: lifelines' and neuroCombat's DataFrame, columns by
position); PREDICT (CoxTimeVaryingFitter) x = the covariates (m x p float32, the fit's covariate order), dst m float64
partial hazards, with MEMBER_FAMILY_QUERY and block 1 the log partial hazards; TRANSFORM (ComBat) x = a table of the
fit's layout, dst rows x features float32 (the harmonized features).
FITTED BLOCKS (EXPORT / IMPORT; float64 views the state owns): `MEMBER_BLOCK_SCALARS` and `MEMBER_BLOCK_FAMILY + i`,
each kind's list at its fill function (`_tv_blocks`, `_combat_blocks`).

LIFETIME: the state owns every block; nothing points into a FIT buffer after FIT. THE GIL: MEMBER_GIL_FREE (no
operation touches CPython; the store has its own lock; the survival device entry is the one the survival door calls
with the GIL released). The store is one process slot by name (the core/manifold_member.mojo form): the C library and
any image that compiles this file share it. SERIAL BY NATURE here: the store's bookkeeping and the blocks' copies;
the fits are the kinds' own parallel work.
"""
from std.memory import unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y, MEMBER_CAN_COEF,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FIT_OPTIONS,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_residency import (
    MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY, MEMBER_DEVICE_X_TRANSFORM,
    MEMBER_DEVICE_DST_TRANSFORM,
)
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_route, member_word_view, member_x_word
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.member_predict_dst import MemberLeft
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.device_route import DEVICE_CPU
from core.entry_table import entry_ref_call
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, tasks_for
from survival.cox import COX_EFRON, COX_BRESLOW, COX_PARTIAL_HAZARD, COX_LOG_PARTIAL_HAZARD
from survival.run import run_host, COX_OUT_TV_CINDEX
from survival.native_abi import SURVIVAL_OP_DEVICE_RUN
from survival.cox_tv import (
    CoxTvRoles, CoxTvOptions, CoxTvPlan, CoxTvFit, CoxTvTable, cox_tv_table, cox_tv_formula_table, cox_tv_finish,
    cox_tv_eta_host, cox_tv_concordance_host, cox_tv_predict_request, COX_TV_NO_COLUMN,
)
from survival.cox_tv_formula import tv_formula_columns, TV_FACTOR_WORDS
from survival.surv_member_words import SurvOptions, surv_fit_options_refuse, surv_vec_check, surv_copy
from survival.saved_state import saved_state_check
# lane design-choices (decision 2): `cox_tv_concordance_device` is no longer imported here; the device fit writes the
# start-stop concordance (COX_OUT_TV_CINDEX)
from combat.combat_work import CombatSpec
from combat.combat import CombatModel, combat_fit, combat_transform_blocks, COMBAT_SCALAR_WORDS
from combat.combat_there import combat_fit_there, combat_transform_there  # a table in a slot of the device
from survival.cox_tv_there import cox_tv_formula_table_there, cox_tv_table_there
from combat.combat import combat_layout  # lane owed-core: the unfitted sizing reads the fit's own layout

comptime BIOMED_KIND_COX_TV = 0
comptime BIOMED_KIND_COMBAT = 1
comptime BIOMED_PARAM_COUNT = 9
#: what a fitted state holds: its scalars, and the blocks after them (`_tv_blocks`, `_combat_blocks`)
comptime _TV_SCALARS = 17
comptime _TV_ARRAYS = 20
comptime _COMBAT_ARRAYS = 16
#: the fit options of CoxTimeVaryingFitter (module note)
comptime BIOMED_TV_OPTION_COUNT = 20
comptime _TV_OPTIONS = 11  # fit_options' code, then its four values (-1: the key is not given)
comptime _TV_INITIAL_COUNT = 16
comptime _TV_FORMULA_COUNT = 17
comptime _TV_FORMULA_FORM = 18
comptime _TV_INITIAL_FORM = 19  # the highest fixed word (survival/surv_member_words.mojo, THE ARRAY KEYWORD FORM)
#: PREDICT's query: the log partial hazard
comptime BIOMED_QUERY_LOG_PARTIAL_HAZARD = 1

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the survival and ComBat
# entries are API tables published once; no other state is reached. So its C calls take no process lock.
comptime _CAPS_TV = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    | MEMBER_GIL_FREE | MEMBER_IGNORES_Y)
comptime _CAPS_COMBAT = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    | MEMBER_GIL_FREE | MEMBER_IGNORES_Y)


struct BiomedSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]
    #: block 0 is MEMBER_BLOCK_SCALARS, block i >= 1 is MEMBER_BLOCK_FAMILY + i - 1; float64, rows x cols
    var blocks: List[List[Float64]]
    var rows: List[Int]
    var cols: List[Int]

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.blocks = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as BiomedStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's cleared
# lists are freed after the unlock). V3: the store became MemberStoreTable[BiomedSlot] (generation / live moved from
# the slot to the store's cell); name and version moved together.
comptime _STORE = MemberStore[BiomedSlot, "MojolearnBiomedMemberStoreV3", 3, "biomed", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[BiomedSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(words: _F64P, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = BiomedSlot()
    state.kind = Int(words[unsafe_offset=0])
    var params = List[Float64](length=count, fill=0.0)
    for i in range(count):  # small-loop(params: the NEW words)
        params[i] = words[unsafe_offset=i]
    state.params = params^
    return _STORE.mint(state^)


def _name(kind: Int) -> String:
    return String("CoxTimeVaryingFitter") if kind == BIOMED_KIND_COX_TV else String("ComBat")


def _put(mut blocks: List[List[Float64]], mut rows: List[Int], mut cols: List[Int], var words: List[Float64],
         r: Int, c: Int):
    """Append one fitted block (r x c float64 words; an empty block keeps one word so its address is real)."""
    if len(words) == 0:
        words.append(0.0)
    blocks.append(words^)
    rows.append(r)
    cols.append(c)


def _take(mut src: List[Float64]) -> List[Float64]:
    """`src`'s words, moved out by a swap (`src` left empty, its aggregate destructible): no copy."""
    var out = List[Float64]()
    swap(out, src)
    return out^


def _as_f64(view: MemberMatrix) -> List[Float64]:
    """A dense host float32 view's words as float64, across the host cores (the one cast of a member call)."""
    var count = view.rows * view.cols
    var out = List[Float64](length=max(count, 1), fill=0.0)
    var src = _F32P(unsafe_from_address=view.data)
    var dst = _F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var units = tasks_for(count, count)
    var chunk = host_predict_chunk(count, units)

    def cast(unit: Int) {imm count, imm chunk, imm src, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):  # this task's words
            dst[unsafe_offset=i] = Float64(src[unsafe_offset=i])

    if count > 0:
        host_parallelize(cast, units)
    return out^


# ================================================================ CoxTimeVaryingFitter (kind 0)


def _tv_option(call: _CallPtr, at: Int) raises -> Float64:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or not call[].params or call[].param_count < BIOMED_TV_OPTION_COUNT:
        raise Error("TypeError: CoxTimeVaryingFitter.fit() missing required arguments: 'event_col', 'start_col' and"
            + " 'stop_col' (the C form names the table's columns by position)")
    return _F64P(unsafe_from_address=call[].params)[unsafe_offset=at]


def _tv_setting(call: _CallPtr, which: Int) raises -> Float64:
    """step_size, precision, r_precision or max_steps (0 .. 3): fit_options' value where the key is given (not -1)."""
    var stated = _tv_option(call, _TV_OPTIONS + 1 + which)
    return stated if stated >= 0.0 else _tv_option(call, 7 + which)


def _tv_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """lifelines' CoxTimeVaryingFitter.fit on the table in `call.x` (survival/cox_tv.mojo), on the call's column."""
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a CoxTimeVaryingFitter member reads the table as a dense host float32 view")
    if call[].weights.rows > 0:
        raise Error("TypeError: CoxTimeVaryingFitter takes its weights as a column of the table (weights_col)")
    var strata_col = Int(_tv_option(call, 5))
    if strata_col == COX_TV_NO_COLUMN:
        strata_col = Int(slot[].params[4])
    elif Int(slot[].params[4]) != COX_TV_NO_COLUMN:
        raise Error("ValueError: CoxTimeVaryingFitter: strata given to the constructor and to fit; give it once")
    var roles = CoxTvRoles(Int(_tv_option(call, 1)), Int(_tv_option(call, 2)), Int(_tv_option(call, 0)),
                           Int(_tv_option(call, 3)), Int(_tv_option(call, 4)), strata_col)
    var options = CoxTvOptions()
    options.alpha = slot[].params[1]
    options.penalizer = slot[].params[2]
    options.l1_ratio = slot[].params[3]
    options.ties = COX_BRESLOW if Int(slot[].params[5]) == 1 else COX_EFRON
    options.robust = _tv_option(call, 6) != 0.0
    # fit_options' keys, else the keywords of their names (survival/surv_member_words.mojo `surv_tv_fit_options_hook`)
    surv_fit_options_refuse(Int(_tv_option(call, _TV_OPTIONS)), "CoxTimeVaryingFitter", False)
    options.step_size = _tv_setting(call, 0)
    options.precision = _tv_setting(call, 1)
    options.r_precision = _tv_setting(call, 2)
    options.max_steps = Int(_tv_setting(call, 3))
    if options.step_size > 1.0:
        raise Error("ValueError: step_size must be in (0, 1]")
    if options.precision > 1.0:
        raise Error("AssertionError: precision must be less than or equal to 1.")
    var given = SurvOptions(Int(call[].params), call[].param_count)
    var counts_at: List[Int] = [_TV_INITIAL_COUNT, _TV_FORMULA_COUNT]
    given.begin(counts_at)
    var start = given.tail(_TV_INITIAL_FORM, _TV_INITIAL_COUNT, -1)
    var formula = given.tail(_TV_FORMULA_FORM, _TV_FORMULA_COUNT, -1)
    var initial = List[Float64]()
    if start.given():
        surv_vec_check(start.ptr(), start.count, "CoxTimeVaryingFitter", "initial_point")
        initial = surv_copy(start.ptr(), start.count)
    var host = call[].route.device == DEVICE_CPU
    var table: CoxTvTable
    var held = List[MemberLeft]()  # the columns' slots of a table in a slot, read by the fit below
    var text = List[UInt8](capacity=formula.count)
    for b in range(formula.count):  # small-loop(the formula's bytes, once per fit)
        text.append(UInt8(Int(formula.ptr()[unsafe_offset=b])))
    if call[].x.data < 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: the CPU library holds no device table")
        else:
            var there = member_word_view(call[].x.data, call[].x.rows, call[].x.cols)
            if formula.given():
                table = cox_tv_formula_table_there(call[].route, there, roles, text^, held)
            else:
                table = cox_tv_table_there(call[].route, there, roles, held)
    elif formula.given():
        table = cox_tv_formula_table(call[].x.data, call[].x.rows, call[].x.cols, roles, text^, host)
    else:
        table = cox_tv_table(call[].x.data, call[].x.rows, call[].x.cols, roles)
    if start.given() and start.count != table.p:
        raise Error("ValueError: CoxTimeVaryingFitter: initial_point has " + String(start.count)
            + " values; the fit has " + String(table.p) + " covariates")
    var plan = CoxTvPlan(table^, options, initial)
    if host:
        run_host(plan.address(), plan.count())
    else:
        var words: List[Int] = [plan.address()]
        var counts: List[Int] = [plan.count()]
        _ = entry_ref_call(call[].route.entry, SURVIVAL_OP_DEVICE_RUN, words, counts, List[Float64]())
    _ = len(held)  # (read by the run through their words)
    var concordance: Float64
    if host:
        var p = plan.table.p
        var params_std = List[Float64](length=max(p, 1), fill=0.0)
        for j in range(p):  # small-loop(p: params_ = beta / std, as the summary computes it)
            params_std[j] = plan.beta[j] / plan.std[j]
        var eta = cox_tv_eta_host(plan.table, plan.mean, params_std)
        concordance = cox_tv_concordance_host(plan.table, eta)
    else:
        # lane design-choices (decision 2; care-survival design choice 2): the device fit computed the start-stop
        # concordance on the table it uploaded (survival/survival_device.mojo `_cox_fit_on`, `tv_concordance`); was a
        # second upload of the whole table here (`cox_tv_concordance_device`)
        concordance = plan.scalars[COX_OUT_TV_CINDEX]
    var fit = cox_tv_finish(plan, concordance)
    _tv_blocks(slot, fit, plan.table.factors, call[].x.cols)


def _tv_blocks(slot: _SlotPtr, mut fit: CoxTvFit, factors: List[Float64], width: Int):
    """The fitted blocks of kind 0 (EXPORT order):
      SCALARS (1 x 17): p, k, rows, subjects, log_likelihood_, the null log-likelihood, events, iterations_,
        converged_, concordance_index_, AIC_partial_, the likelihood-ratio statistic and p-value, the baseline's
        time count, alpha, penalizer, the fitted table's columns
      FAMILY+0 params_, +1 hazard_ratios_, +2 standard_errors_ (1 x p); +3 variance_matrix_ (p x p);
      +4 confidence_intervals_ (p x 2, lower and upper); +5 z, +6 p, +7 -log2(p), +8 exp(coef) lower 95%,
      +9 exp(coef) upper 95% (1 x p); +10 baseline timeline (t x 1); +11 baseline_cumulative_hazard_,
      +12 baseline_survival_, +13 baseline_hazard_ (t x k); +14 norm_mean_, +15 norm_std_, +16 score_ (1 x p);
      +17 the table columns of the covariates (1 x p, float64 integers, -1 of a formula's that is no single column);
      +18 the strata labels (1 x k); +19 a formula's factors (f x 4: survival/cox_tv_formula.mojo, THE COVARIATES;
      0 x 4 without a formula)."""
    var p = fit.p
    var kept = fit.n_times
    var blocks = List[List[Float64]]()
    var rows = List[Int]()
    var cols = List[Int]()
    var s: List[Float64] = [Float64(p), Float64(fit.k), Float64(fit.n_rows), Float64(fit.n_subjects), fit.loglik,
                            fit.ll_null, fit.n_events, Float64(fit.iterations), 1.0 if fit.converged else 0.0,
                            fit.concordance, fit.aic_partial, fit.lr_stat, fit.lr_p, Float64(kept),
                            slot[].params[1], slot[].params[2], Float64(width)]
    _put(blocks, rows, cols, s^, 1, _TV_SCALARS)
    # the fit's lists are TAKEN (swapped out, `fit` stays destructible), never copied (care-signal: a copy of every
    # block a fit, the baseline's t x k tables included)
    _put(blocks, rows, cols, _take(fit.summary.params), 1, p)
    _put(blocks, rows, cols, _take(fit.summary.hr), 1, p)
    _put(blocks, rows, cols, _take(fit.summary.se), 1, p)
    _put(blocks, rows, cols, _take(fit.variance), p, p)
    _put(blocks, rows, cols, _take(fit.summary.ci), p, 2)
    _put(blocks, rows, cols, _take(fit.summary.z), 1, p)
    _put(blocks, rows, cols, _take(fit.summary.pv), 1, p)
    _put(blocks, rows, cols, _take(fit.summary.nlp), 1, p)
    _put(blocks, rows, cols, _take(fit.summary.elo), 1, p)
    _put(blocks, rows, cols, _take(fit.summary.ehi), 1, p)
    _put(blocks, rows, cols, _take(fit.times), kept, 1)
    _put(blocks, rows, cols, _take(fit.cumulative), kept, fit.k)
    _put(blocks, rows, cols, _take(fit.survival), kept, fit.k)
    _put(blocks, rows, cols, _take(fit.hazard), kept, fit.k)
    _put(blocks, rows, cols, _take(fit.mean), 1, p)
    _put(blocks, rows, cols, _take(fit.std), 1, p)
    _put(blocks, rows, cols, _take(fit.score), 1, p)
    var cov = List[Float64](length=max(p, 1), fill=0.0)
    for j in range(p):  # small-loop(p: the covariate columns)
        cov[j] = Float64(fit.covariates[j])
    _put(blocks, rows, cols, cov^, 1, p)
    var strata_count = len(fit.strata_labels)
    _put(blocks, rows, cols, _take(fit.strata_labels), 1, strata_count)
    _put(blocks, rows, cols, factors.copy(), len(factors) // TV_FACTOR_WORDS, TV_FACTOR_WORDS)
    slot[].blocks = blocks^
    slot[].rows = rows^
    slot[].cols = cols^
    slot[].fitted = True


def _tv_predict(slot: _SlotPtr, call: _CallPtr) raises:
    """predict_partial_hazard / predict_log_partial_hazard (survival/cox.mojo `cox_predict_body` on the column)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This CoxTimeVaryingFitter instance is not fitted yet. Call 'fit' first.")
    var p = Int(slot[].blocks[0][0])
    var formula = slot[].rows[20] > 0
    if formula:
        # the formula reads the fitted table's columns by position, so X is a table of that layout
        if not call[].x.dense_host(MEMBER_F32) or call[].x.cols != Int(slot[].blocks[0][16]):
            raise Error("ValueError: CoxTimeVaryingFitter: a fit with a formula predicts from a table of the fitted "
                + "table's " + String(Int(slot[].blocks[0][16])) + " columns, in its order")
    elif not call[].x.dense_host(MEMBER_F32) or call[].x.cols != p:
        raise Error("ValueError: CoxTimeVaryingFitter: X must hold the " + String(p)
            + " covariate columns of the fit, in the fit's order (no start, stop, event, id, weights or strata column)")
    var m = call[].x.rows
    # (a slot's word, below 0: float64 words, or float32 ones the run rounds to: survival/device_words.mojo `surv_down_w`)
    if (not call[].dst.dense_host(MEMBER_F64) and not (call[].dst.data < 0 and call[].dst.home == 0)) or call[].dst.rows != m:
        raise Error("ValueError: the output buffer holds one value per row of X")
    var kind = COX_PARTIAL_HAZARD
    if (call[].flags & MEMBER_FAMILY_QUERY) != 0:
        if call[].block != BIOMED_QUERY_LOG_PARTIAL_HAZARD:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: CoxTimeVaryingFitter has no prediction query " + String(call[].block))
        kind = COX_LOG_PARTIAL_HAZARD
    var host = call[].route.device == DEVICE_CPU
    var x: List[Float64]
    if formula and host:
        x = tv_formula_columns(call[].x.data, m, call[].x.cols, slot[].blocks[20], False)
    elif formula or call[].x.data < 0:
        x = List[Float64](length=1, fill=0.0)  # the device makes the covariates from the table, or reads their slot (below)
    else:
        x = _as_f64(call[].x)
    # the partial hazards read params_ and norm_mean_ only (no baseline: the request's nb is 0), so only those two
    # p-word blocks are copied per call (audit-new-biomed: the baseline blocks were copied on every prediction)
    var fit = CoxTvFit(p)
    fit.summary.params = slot[].blocks[1].copy()
    fit.mean = slot[].blocks[15].copy()
    fit.k = Int(slot[].blocks[0][1])
    var rows_at = call[].x.data if call[].x.data < 0 else Int(x.unsafe_ptr())
    var request = cox_tv_predict_request(fit, rows_at, m, kind, call[].dst.data)
    if formula and not host:
        request.table = call[].x.data
        request.table_cols = call[].x.cols
        request.factors = Int(slot[].blocks[20].unsafe_ptr())
        request.factor_count = slot[].rows[20]
    var words = request.write()
    if host:
        run_host(words.address(), words.count())
    else:
        var a: List[Int] = [words.address()]
        var c: List[Int] = [words.count()]
        _ = entry_ref_call(call[].route.entry, SURVIVAL_OP_DEVICE_RUN, a, c, List[Float64]())
    # the request words are read by the run through their address: named again so they outlive it (their last named
    # use was `.count()`, so they were freed before the run read word 0: "unknown survival request <a heap address>",
    # smoke_biomed.h:105)
    _ = words^
    _ = len(x)
    _ = fit^


# ================================================================ ComBat (kind 1)


def _combat_spec(slot: _SlotPtr) raises -> CombatSpec:
    var spec = CombatSpec()
    spec.batch_col = Int(slot[].params[1])
    spec.eb = slot[].params[2] != 0.0
    spec.parametric = slot[].params[3] != 0.0
    spec.mean_only = slot[].params[4] != 0.0
    spec.has_ref = slot[].params[5] != 0.0
    spec.ref_label = slot[].params[6]
    var n_cat = Int(slot[].params[7])
    var n_cont = Int(slot[].params[8])
    if n_cat < 0 or n_cont < 0 or len(slot[].params) != BIOMED_PARAM_COUNT + n_cat + n_cont:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ComBat member's NEW words end with its categorical and continuous column lists")
    for t in range(n_cat):  # small-loop(the categorical columns, as given)
        spec.categorical.append(Int(slot[].params[BIOMED_PARAM_COUNT + t]))
    for t in range(n_cont):  # small-loop(the continuous columns, as given)
        spec.continuous.append(Int(slot[].params[BIOMED_PARAM_COUNT + n_cat + t]))
    return spec^


def _combat_fit(slot: _SlotPtr, call: _CallPtr) raises:
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a ComBat member reads the table as a dense host float32 view")
    if call[].weights.rows > 0:
        raise Error("TypeError: ComBat takes no sample_weight")
    var spec = _combat_spec(slot)
    var model: CombatModel
    if call[].x.data < 0:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: the CPU library holds no device table")
        else:
            model = combat_fit_there(call[].route, member_word_view(call[].x.data, call[].x.rows, call[].x.cols), spec)
    else:
        model = combat_fit(call[].x.data, call[].x.rows, call[].x.cols, spec, call[].route.device == DEVICE_CPU)
    _combat_blocks(slot, model)
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _combat_transform_into(slot, call)


def _combat_blocks(slot: _SlotPtr, mut model: CombatModel):
    """The fitted blocks of kind 1 (neuroCombat's estimates dictionary; EXPORT order):
      SCALARS (1 x COMBAT_SCALAR_WORDS): combat/combat.mojo CombatModel.scalars (features, batches, design columns,
        categorical levels, continuous count, the fit's rows, the reference batch's index or -1, eb, parametric,
        mean_only, the iterations of the parametric solve, the largest share of a covariate explained by the sites
        and its design column: combat/combat_work.mojo `combat_rank_check`)
      FAMILY+0 batches (1 x b: the batch labels, ascending); +1 var.pooled (1 x d); +2 grand mean (1 x d: stand.mean
      without the covariates); +3 B.hat (design columns x d); +4 gamma.star, +5 delta.star, +6 gamma.hat,
      +7 delta.hat (b x d); +8 gamma.bar, +9 t2, +10 a.prior, +11 b.prior (1 x b); +12 the feature columns (1 x d,
      table positions); +13 the categorical levels (1 x L: for each categorical column its sorted labels, columns in
      table order); +14 their counts (1 x C); +15 mod.mean of the fit's rows (n x d)."""
    var blocks = List[List[Float64]]()
    var rows = List[Int]()
    var cols = List[Int]()
    var d = model.d
    var b = model.b
    # the model's lists are TAKEN (swapped out), never copied (care-signal: a copy of every block a fit, the training
    # rows' n x d mod.mean included); the caller reads nothing of `model` after
    var n_levels = len(model.levels)
    var n_counts = len(model.level_counts)
    var q = model.q
    var n = model.n
    _put(blocks, rows, cols, _take(model.scalars), 1, COMBAT_SCALAR_WORDS)
    _put(blocks, rows, cols, _take(model.batches), 1, b)
    _put(blocks, rows, cols, _take(model.var_pooled), 1, d)
    _put(blocks, rows, cols, _take(model.grand_mean), 1, d)
    _put(blocks, rows, cols, _take(model.b_hat), q, d)
    _put(blocks, rows, cols, _take(model.gamma_star), b, d)
    _put(blocks, rows, cols, _take(model.delta_star), b, d)
    _put(blocks, rows, cols, _take(model.gamma_hat), b, d)
    _put(blocks, rows, cols, _take(model.delta_hat), b, d)
    _put(blocks, rows, cols, _take(model.gamma_bar), 1, b)
    _put(blocks, rows, cols, _take(model.t2), 1, b)
    _put(blocks, rows, cols, _take(model.a_prior), 1, b)
    _put(blocks, rows, cols, _take(model.b_prior), 1, b)
    _put(blocks, rows, cols, _take(model.features), 1, d)
    _put(blocks, rows, cols, _take(model.levels), 1, n_levels)
    _put(blocks, rows, cols, _take(model.level_counts), 1, n_counts)
    _put(blocks, rows, cols, _take(model.mod_mean), n, d)
    slot[].blocks = blocks^
    slot[].rows = rows^
    slot[].cols = cols^
    slot[].fitted = True


# `_combat_model` (eight fitted blocks copied into a model at every transform call) is removed (lane design-choices,
# decision 5): the transform reads the state's fitted blocks in place (combat/combat.mojo `combat_transform_blocks`).


def _combat_transform_into(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This ComBat instance is not fitted yet. Call 'fit' first.")
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("TypeError: a ComBat member reads the table as a dense host float32 view")
    var spec = _combat_spec(slot)
    var d = Int(slot[].blocks[0][0])  # the scalars' feature count (COMBAT_S_FEATURES)
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != call[].x.rows or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds " + String(d) + " values per row of X")
    if call[].x.data < 0:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            combat_transform_there(call[].route, slot[].blocks, spec,
                                   member_word_view(call[].x.data, call[].x.rows, call[].x.cols), call[].dst.data)
            return
    combat_transform_blocks(slot[].blocks, spec, call[].x.data, call[].x.rows, call[].x.cols, call[].dst.data,
                            call[].route.device == DEVICE_CPU)


# ================================================================ export / import (both kinds)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot[].kind) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var count = len(slot[].blocks)
    var index: Int
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        index = call[].block
    elif call[].block == MEMBER_BLOCK_SCALARS:
        index = 0
    else:
        index = call[].block - MEMBER_BLOCK_FAMILY + 1
    if index < 0 or index >= count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind) + " member has no fitted block " + String(call[].block))
    call[].dst = MemberMatrix(Int(slot[].blocks[index].unsafe_ptr()), slot[].rows[index], slot[].cols[index],
                              MEMBER_F64)
    call[].block = MEMBER_BLOCK_SCALARS if index == 0 else MEMBER_BLOCK_FAMILY + index - 1
    call[].out_cols = count


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in (float64, the export's shape); MEMBER_IMPORT_DONE completes the state, whose blocks are
    this version's, no more and no fewer (`saved_state_check`). The first block of a state replaces a fitted one whole, so
    that no block of the old one stands in for one the new state lacks."""
    var index = 0 if call[].block == MEMBER_BLOCK_SCALARS else call[].block - MEMBER_BLOCK_FAMILY + 1
    var done = (call[].flags & MEMBER_IMPORT_DONE) != 0
    # a bare completion (DONE, no words, no data block named) only completes; an EMPTY data block that carries DONE is
    # still a block (care-signal: the RESTORE walk imports its last block with DONE, and CoxTimeVaryingFitter's last
    # block, the strata labels, is 1 x 0 without strata: it was skipped and the state refused "needs its 20 blocks")
    var bare = done and call[].x.rows * call[].x.cols == 0 and (index < 1 or index > 64)
    if not bare:
        if index < 0 or index > 64:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind) + " member has no fitted block " + String(call[].block))
        if call[].x.rows * call[].x.cols > 0 and not call[].x.dense_host(MEMBER_F64):
            # an empty block has no words to read (its address may be NULL): its shape is all it carries
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot[].kind) + " member's blocks are dense host float64 views")
        if slot[].fitted:
            slot[].fitted = False
            slot[].blocks = List[List[Float64]]()
            slot[].rows = List[Int]()
            slot[].cols = List[Int]()
        while len(slot[].blocks) <= index:  # small-loop(the block list up to this index: at most 64)
            slot[].blocks.append(List[Float64](length=1, fill=0.0))
            slot[].rows.append(0)
            slot[].cols.append(0)
        var count = call[].x.rows * call[].x.cols
        var words = List[Float64](length=max(count, 1), fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].blocks[index] = words^
        slot[].rows[index] = call[].x.rows
        slot[].cols[index] = call[].x.cols
    if not done:
        return
    var scalars = _TV_SCALARS if slot[].kind == BIOMED_KIND_COX_TV else COMBAT_SCALAR_WORDS
    var arrays = _TV_ARRAYS if slot[].kind == BIOMED_KIND_COX_TV else _COMBAT_ARRAYS
    var held = slot[].rows[0] * slot[].cols[0] if len(slot[].blocks) > 0 else 0
    saved_state_check(_name(slot[].kind), held, scalars, max(len(slot[].blocks) - 1, 0), arrays)
    slot[].fitted = True


# ================================================================ the entry


def _biomed_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _CAPS_TV | _CAPS_COMBAT
        var probe = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        var there = member_handoff_route(call[].route)
        if probe[].kind == BIOMED_KIND_COX_TV:
            # the long table and a prediction's rows are read in a slot (survival/cox_tv_there.mojo; `surv_up_w`), and the
            # hazards left in one of float64 words (`member_second_there` in OUTPUTS below)
            return _CAPS_TV | (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY if there else 0)
        # the table is read in a slot, the harmonized features left in one (combat/combat_there.mojo)
        return _CAPS_COMBAT | (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM if there else 0)
    if operation == MEMBER_OP_NEW:
        if call[].param_count < BIOMED_PARAM_COUNT or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a biomed member takes at least " + String(BIOMED_PARAM_COUNT) + " parameters")
        var words = _F64P(unsafe_from_address=call[].params)
        var kind = Int(words[unsafe_offset=0])
        if kind != BIOMED_KIND_COX_TV and kind != BIOMED_KIND_COMBAT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown biomed member kind " + String(kind))
        if kind == BIOMED_KIND_COX_TV and call[].param_count != BIOMED_PARAM_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CoxTimeVaryingFitter member takes " + String(BIOMED_PARAM_COUNT)
                + " parameters")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if operation == MEMBER_OP_OUTPUTS:
        if not slot[].fitted and kind == BIOMED_KIND_COMBAT and call[].x.cols > 0 and len(slot[].params) >= (
                BIOMED_PARAM_COUNT):
            # lane fix-csmoke (round 1: csmoke_a.biomed_combat_walk, cases2_biomed_combat_row_alone: fit_transform
            # refused "a ComBat member has no operation 8"): THE FIT OUTPUT's width before the fit, from the NEW words
            # and the coming table's columns: every column but the batch column and the covariate columns
            # (combat/combat.mojo `combat_layout`: the features, in table order), float32. Lane owed-core
            # (fix-csmoke-AUDIT doubt): the width is the fit's OWN layout of these columns, so a layout the fit
            # refuses (a column given two roles, a role outside the table, no feature column) is refused HERE in
            # ComBat's words; the count `cols - 1 - n_cat - n_cont` sized a duplicated role's table one column too
            # narrow and the call was refused at the output buffer's check. Once per sizing: one pass over the columns
            # owed-core audit: the fit's ORDER (combat/combat.mojo `combat_fit`: at least two subjects, then the finite
            # scan, then the layout); the sizing knows the rows (not the data), so the subjects' words come first here
            # too. One compare per sizing
            if call[].x.rows < 2:
                raise Error("ValueError: ComBat: at least two subjects are needed")
            var layout = combat_layout(_combat_spec(slot), call[].x.cols)
            call[].out_cols = len(layout.features)
            call[].out_dtype = MEMBER_F32
            return 0
        if not slot[].fitted:
            member_unsupported(_name(kind), operation)
        call[].out_cols = 1 if kind == BIOMED_KIND_COX_TV else Int(slot[].blocks[0][0])
        # the output's own dtype (core/member_host_door.mojo `_member_said`): the partial hazards are float64
        # (biomed.json "F64[m]"; `_tv_predict` writes float64 only), the harmonized table float32. Unsaid, the door
        # handed a float64 caller's dst to the member as a float32 view and the prediction refused it
        # (smoke_biomed.h:103)
        call[].out_dtype = MEMBER_F64 if kind == BIOMED_KIND_COX_TV else MEMBER_F32
        if kind == BIOMED_KIND_COX_TV and call[].x.rows > 0:
            # lane fix-csmoke (round 1: csmoke_a.cases2_biomed_cox_tv_relations, predict_log_partial_hazard (the family
            # query, block 1) refused "its output is not sized by the core"): a query is sized only by the rows its
            # member answers (core/member_host_door.mojo `member_host_call_result`); both hazards are one per X row
            call[].dst.rows = call[].x.rows
        if kind == BIOMED_KIND_COX_TV and member_handoff_route(call[].route):
            member_second_there(call)  # (its one float64 output, written in a slot of such words)
        return 0
    if operation == MEMBER_OP_FIT:
        if kind == BIOMED_KIND_COX_TV:
            _tv_fit(slot, call)
        else:
            _combat_fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and kind == BIOMED_KIND_COX_TV:
        _tv_predict(slot, call)
    elif operation == MEMBER_OP_TRANSFORM and kind == BIOMED_KIND_COMBAT:
        _combat_transform_into(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(kind), operation)
    return 0


def biomed_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the BIOMED family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = _CallPtr(unsafe_from_address=address)
        var handed = MemberHanded(call, operation, "biomed", False, True, True)
        var word = 0
        try:
            var left = MemberHandedDst(call, operation, "ComBat", True)  # (a prediction's is opened below)
            if left.predicts:
                # (a slot of float64 words, or of float32 ones)
                call[].dst = MemberMatrix(member_x_word(left.saved), left.saved.rows, left.saved.cols, left.saved.dtype)
            try:
                word = _biomed_member(operation, address)
            finally:
                left.close(call)
        finally:
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
