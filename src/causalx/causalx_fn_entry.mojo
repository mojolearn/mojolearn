# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.causal's estimates of this directory (lane w1363, 2026-12-31): the table
"mojolearn.causalx.functions.v1", one `NativeDescriptorCall` per column (`causalx_fn_v1[DEVICE]`; causalx/function_rows_causalx.mojo
names the instance of the column). core/schema/functions/causalx.json describes the public functions over the operations below, and the
objects (IV2SLS, PanelOLS, LinearDML, ..) over the functions.

THE REQUEST begins as the linalg table's (gemm/linalg_fn_entry.mojo THE REQUEST), whose helpers and kit are called: the three
companions at addresses 0 to 2, input j at address 3 + j, its dtype at int 8 + j and its rank and extents at ints 16 + 9 j .. 24 + 9 j; V's
list at address 14, float64. The settings follow it, at the ints _Q_* and the floats _F_* below; a function that has not one of them
leaves its word 0.

  op  inputs                                                answers
   0  -                                                     what an object holds before a fit: every array empty
   1  dependent, exog, endog, instruments, weights, clusters   causalx/iv.mojo
   2  y, treated, post, exog, weights, clusters             the two by two difference in differences, the same least squares
   3  dependent, exog, entity, time, weights, clusters      causalx/panel.mojo panel_fit
   4  y, entity, time, cohort, weights, clusters            causalx/panel.mojo event_fit
   5  y, entity, time, cohort, covariates                   causalx/staggered.mojo
   6  Y1, Y0, X1, X0                                        causalx/synth.mojo synth_fit
   7  Y1, Y0                                                causalx/synth.mojo synth_did_fit
   8  Y, T, X, W, sample_weight, groups                     causalx/dml.mojo, the linear or the sparse final stage
   9  params, cov, X                                        its effects
  10  Y, T, X, W, sample_weight, groups                     causalx/forest.mojo
  11  X, offsets, feature, threshold, left, moments         its effects
  12  x, entity, time                                       causalx/panel.mojo demeaned
  13  Y, -, X, W, sample_weight, groups                     causalx/crossfit.mojo's linear models alone, or the adjoint of their residuals
  14  X, offsets, feature, threshold, left                  the leaves the rows reach
  15  X                                                     the rows that say each tree's leaves
  16  Y, grad_residuals, X, W, sample_weight, groups        causalx/crossfit.mojo: the gradients of operation 13 in all it reads
  17  y, entity, time, cohort, covariates, grad_att         causalx/staggered.mojo: those of operation 5's att in y and covariates

THE RESULT: a RESULT this entry mints. AN ARRAY LENT ON THE DEVICE is read where it lies and every array answered stays there; the
host's fields are a few numbers a coefficient, a cell or a unit, and a forest's nodes. A forest's thresholds are read where they lie; its
offsets, features and first children are checked on the host, where a walk's end is known by them (operation 14: a counted copy each).
CARE: once per call. No state: a second binary compiling this file holds nothing."""
from std.math import isfinite
from core.device_lent import lent_home_counted
from core.fn_entry_kit import FN_F32, FN_I32, fn_lent
from core.lent_call import LentCall, lent_inputs
from core.member_families import MEMBER_FAMILY_CAUSAL
from core.member_state_drop import member_state_free_made
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.result_words import result_bytes
from core.seam_meta_state import seam_meta_publish_late
from core.seed_none import SEED_NONE_MODEL, seed_of_none
from core.normal_dist_helpers_run import normal_inv_cdf64
from core.tensor_view import shape_text
from causalx.crossfit import DmlAsk, DmlRows, cx_lines_back, cx_lines_moved, dml_residuals
from causalx.dml import DmlMade, cx_lasso, dml_effects, dml_linear, dml_marginal, dml_sparse
from causalx.forest import CF_MOST, ForestAsk, cf_width, forest_checked, forest_effects, forest_fit, forest_nodes, forest_rows
from causalx.groups import cx_whole_numbers
from causalx.iv import IV_CLUSTERED, IV_GMM, IV_LIML, IV_UNADJUSTED, IvAsk, IvData, cx_pvalues, iv_answers, iv_fit
from causalx.panel import PanelAsk, demeaned, event_answers, event_fit, panel_answers, panel_fit
from causalx.staggered import staggered_answers, staggered_fit
from causalx.steps import cx_field, cx_level, cx_number, cx_ones, cx_refused, cx_whole
from causalx.synth import SY_GIVEN, synth_answers, synth_did_answers, synth_did_fit, synth_fit
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_on
from decomposition.tri_wave_run import Planar
from dmd.steps import dm_matrix, dm_words
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_CALL, LINALG_FN_DTYPE0, LINALG_FN_IN0, LINALG_FN_LENT, LINALG_FN_OWN_WORDS, _finite_or_refuse, _kit,
    _lent_call, linalg_fn_count, linalg_fn_field, linalg_fn_given, linalg_fn_mint, linalg_fn_own_words, linalg_fn_shape,
)
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, I32_MAX, LinKit, OP_ABS, OP_ADD, OP_MUL, OP_SCALE, OP_SUB

comptime CX_ABI = "mojolearn.causalx.functions.v1"
comptime CX_OPERATION_COUNT = 18
comptime CX_OPERATIONS = "0 dml_new -;1 iv_fit -;2 did_2x2 -;3 panel_ols_fit -;4 event_study -;5 att_gt -;6 synthetic_control -;7 synthetic_did -;8 linear_dml_fit -;9 linear_dml_effect -;10 causal_forest_fit -;11 causal_forest_effect -;12 demean -;13 linear_dml_residuals -;14 causal_forest_apply -;15 causal_forest_rows -;16 linear_dml_residuals_vjp -;17 att_gt_vjp -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime CX_ADDRESSES = LINALG_FN_ADDRESSES
comptime CX_INTS = 112
comptime CX_FLOATS = 22

comptime CX_NEW = 0
comptime CX_IV = 1
comptime CX_DID = 2
comptime CX_PANEL = 3
comptime CX_EVENT = 4
comptime CX_STAGGERED = 5
comptime CX_SYNTH = 6
comptime CX_SYNTH_DID = 7
comptime CX_DML = 8
comptime CX_DML_EFFECT = 9
comptime CX_FOREST = 10
comptime CX_FOREST_EFFECT = 11
comptime CX_DEMEAN = 12
comptime CX_CROSSFIT = 13
comptime CX_FOREST_APPLY = 14
comptime CX_FOREST_ROWS = 15
comptime CX_CROSSFIT_MOVED = 16
comptime CX_STAGGERED_BACK = 17

# the settings' ints
comptime _Q_PART = 71  # fixed: which of an operation's functions
comptime _Q_COV = 72
comptime _Q_DEBIASED = 73
comptime _Q_GROUP_DEBIAS = 74
comptime _Q_EARLIER = 75
comptime _Q_WEIGHT = 76
comptime _Q_ITER_LIMIT = 77
comptime _Q_ENTITY = 78
comptime _Q_TIME = 79
comptime _Q_CLUSTER_ENTITY = 80
comptime _Q_CLUSTER_TIME = 81
comptime _Q_AUTO_DF = 82
comptime _Q_COUNT_EFFECTS = 83
comptime _Q_LEADS = 84
comptime _Q_LAGS = 85
comptime _Q_REFERENCE = 86
comptime _Q_CONTROL = 87
comptime _Q_BASE = 88
comptime _Q_ANTICIPATION = 89
comptime _Q_FIRST = 90
comptime _Q_V = 91
comptime _Q_V_COUNT = 92
comptime _Q_PLACEBO = 93
comptime _Q_MODEL_Y = 94
comptime _Q_MODEL_T = 95
comptime _Q_BINARY = 96
comptime _Q_FOLDS = 97
comptime _Q_ITERATIONS = 98
comptime _Q_SEED = 99
comptime _Q_SEED_GIVEN = 100
comptime _Q_INTERCEPT = 101
comptime _Q_METHOD = 102
comptime _Q_TREATMENTS = 103
comptime _Q_TREES = 104
comptime _Q_DEPTH = 105
comptime _Q_MIN_SPLIT = 106
comptime _Q_MIN_LEAF = 107
comptime _Q_HONEST = 108
comptime _Q_BAG = 109
comptime _Q_INFERENCE = 110
comptime _Q_ADJOINT = 111
comptime _Q_COLUMNS = 72  # of a forest, which has no cov_type: how max_features is said (`_split_columns`)
comptime _Q_ALPHA = 104  # of the sparse fit, which has no trees, this and the next four: 1 where alpha is a number
comptime _Q_ALPHA_COV = 105
comptime _Q_ALPHAS = 106
comptime _Q_ALPHAS_COV = 107
comptime _Q_TURNS = 108
comptime _Q_T_RANK = 102  # of an effect, which has no weights to solve for: the axes that the fit's T had
# the settings' floats
comptime _F_KAPPA = 8
comptime _F_FULLER = 9
comptime _F_TOL = 10
comptime _F_NEVER = 11
comptime _F_RIDGE = 12
comptime _F_THRESHOLD = 13
comptime _F_ZETA = 14
comptime _F_ALPHA = 15
comptime _F_MAX_FEATURES = 16
comptime _F_MAX_SAMPLES = 17
comptime _F_T0 = 18
comptime _F_T1 = 19
comptime _F_LASSO = 20
comptime _F_LASSO_COV = 21

#: the parts of the two effect operations
comptime _EFFECT = 0
comptime _INTERVAL = 1
comptime _MEAN = 2
comptime _MEAN_INTERVAL = 3
comptime _MARGINAL = 4

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


# ---------------------------------------------------------------- the arguments


@always_inline
def _lies(a: MxIntPtr, which: Int) -> Bool:
    """Input `which` lies on the device."""
    return a[unsafe_offset=LINALG_FN_CALL] != 0 and _lent_call(a)[].lies(which)


@always_inline
def _yes(q: MxIntPtr, at: Int) -> Bool:
    return q[unsafe_offset=at] != 0


def _table(a: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, name: String, who: String) raises -> Int:
    """Array `which`, of `rows` rows (-1: any), as a matrix of finite numbers; a vector is one column. -1 where it is not given."""
    if not linalg_fn_given(a, which):
        return -1
    var shape = linalg_fn_shape(a, which)
    if len(shape) < 1 or len(shape) > 2 or linalg_fn_count(shape) == 0:
        raise cx_refused(who, name + " must be a vector or a 2-D array with a number or more, got shape " + shape_text(shape))
    var n = shape[0]
    var cols = shape[1] if len(shape) == 2 else 1
    if rows >= 0 and n != rows:
        raise cx_refused(who, name + " has " + String(n) + " rows and " + String(rows) + " are needed")
    if n >= F32_INDEX_MAX or cols >= F32_INDEX_MAX or n > I32_MAX // cols:
        raise cx_refused(who, name + " has shape " + shape_text(shape) + ": fewer than 16777216 rows and columns and 2^31 elements are taken")
    _finite_or_refuse(a, which, n * cols)
    return mx_on(kit, a[unsafe_offset=LINALG_FN_IN0 + which], n, cols, _lies(a, which))


def _column(a: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, name: String, who: String) raises -> Int:
    """`_table` of one column."""
    var m = _table(a, kit, which, rows, name, who)
    if m >= 0 and kit.c(m) != 1:
        raise cx_refused(who, name + " must be one number a row, got " + String(kit.c(m)) + " columns")
    return m


def _numbers(a: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, name: String, who: String) raises -> Int:
    """`_column` of numbers that name a group or a time: below 2^24, where float32 tells two of them apart."""
    var m = _column(a, kit, which, rows, name, who)
    if m >= 0 and not cx_whole_numbers(kit, m):
        raise cx_refused(who, name + " must hold numbers below 16777216: number the groups from 0")
    return m


def _needed(m: Int, name: String, who: String) raises:
    if m < 0:
        raise Error("TypeError: mojolearn.causal." + who + ": " + name + " is required")


def _seed(q: MxIntPtr, who: String) raises -> UInt64:
    if not _yes(q, _Q_SEED_GIVEN):
        return seed_of_none(SEED_NONE_MODEL, String("mojolearn.causal.") + who)
    return UInt64(q[unsafe_offset=_Q_SEED])


def _at_least(value: Float64, least: Float64, name: String, who: String) raises -> Float64:
    if not isfinite(value) or value < least:
        raise cx_refused(who, name + " must be a number of at least " + String(least) + ", got " + String(value))
    return value


# ---------------------------------------------------------------- instrumental variables and panels


def _iv[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var names: List[String] = [String("IV2SLS"), String("IVLIML"), String("IVGMM")]
    var who = names[q[unsafe_offset=_Q_PART]].copy()
    var y = _column(a, kit, 0, -1, String("dependent"), who)
    _needed(y, String("dependent"), who)
    var n = kit.r(y)
    var data = IvData(y, _table(a, kit, 1, n, String("exog"), who), _table(a, kit, 2, n, String("endog"), who),
                      _table(a, kit, 3, n, String("instruments"), who), _column(a, kit, 4, n, String("weights"), who),
                      _numbers(a, kit, 5, n, String("clusters"), who))
    var ask = IvAsk(who)
    ask.method = q[unsafe_offset=_Q_PART]
    ask.cov = q[unsafe_offset=_Q_COV]
    ask.debiased = _yes(q, _Q_DEBIASED)
    ask.group_debias = _yes(q, _Q_GROUP_DEBIAS)
    if ask.method == IV_GMM:
        ask.weight = q[unsafe_offset=_Q_WEIGHT]
        ask.iter_limit = q[unsafe_offset=_Q_ITER_LIMIT]
        if ask.iter_limit < 1:
            raise cx_refused(who, "iter_limit must be at least 1, got " + String(ask.iter_limit))
        ask.tol = _at_least(f[unsafe_offset=_F_TOL], 0.0, String("tol"), who)
    elif ask.method == IV_LIML:
        ask.fuller = _at_least(f[unsafe_offset=_F_FULLER], 0.0, String("fuller"), who)
        ask.kappa = f[unsafe_offset=_F_KAPPA]
        # (-1, which no caller means, stands for None: LIML finds its own)
        ask.kappa_given = ask.kappa != -1.0
        if ask.kappa_given:
            ask.kappa = _at_least(ask.kappa, 0.0, String("kappa"), who)
    var made = iv_fit[DEVICE](a, kit, data, ask, held)
    iv_answers(a, kit, made, n, ask.debiased, ask.method == IV_GMM)


def _did[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    """y on a constant, treated, post, their product and the caller's own columns."""
    var who = String("did_2x2")
    var y = _column(a, kit, 0, -1, String("y"), who)
    _needed(y, String("y"), who)
    var n = kit.r(y)
    var treated = _column(a, kit, 1, n, String("treated"), who)
    var post = _column(a, kit, 2, n, String("post"), who)
    _needed(treated, String("treated"), who)
    _needed(post, String("post"), who)
    for k in range(2):  # small-loop(the two marks)
        var m = treated if k == 0 else post
        var off = kit.ew(OP_SUB, kit.ew(OP_MUL, m, m), m)
        if kit.max_word(kit.ew(OP_ABS, off)) != Float32(0.0):
            raise cx_refused(who, (String("treated") if k == 0 else String("post")) + " must be 0 or 1 in every row")
    var both = kit.ew(OP_MUL, treated, post)
    var x = kit.hstack2(kit.hstack2(cx_ones(kit, n, 1), treated), kit.hstack2(post, both))
    var more = _table(a, kit, 3, n, String("exog"), who)
    if more >= 0:
        x = kit.hstack2(x, more)
    var ask = IvAsk(who)
    ask.cov = q[unsafe_offset=_Q_COV]
    ask.debiased = _yes(q, _Q_DEBIASED)
    ask.group_debias = _yes(q, _Q_GROUP_DEBIAS)
    var made = iv_fit[DEVICE](a, kit, IvData(y, x, -1, -1, _column(a, kit, 4, n, String("weights"), who),
                                             _numbers(a, kit, 5, n, String("clusters"), who)), ask, held)
    var place = dm_matrix(kit, [Float32(3.0)], 1, 1)
    cx_field(a, kit, String("att"), List[Int](), kit.take_rows(made.params, place))
    cx_field(a, kit, String("std_error"), List[Int](), kit.take_rows(kit.reshape(made.errors, kit.n(made.errors), 1), place))
    var t = kit.ptr(kit.take_rows(kit.reshape(made.tstats, kit.n(made.tstats), 1), place))[unsafe_offset=0]
    cx_number(a, String("pvalue"), cx_pvalues([t], made.df_resid, ask.debiased)[0])
    var k = kit.r(made.params)
    cx_field(a, kit, String("params"), [k], made.params)
    cx_field(a, kit, String("cov"), [k, k], made.cov)
    cx_field(a, kit, String("resids"), [n], made.resids)
    cx_whole(a, String("df_resid"), made.df_resid)


def _panel_ask(q: MxIntPtr, who: String, clustered: Bool) -> PanelAsk:
    var ask = PanelAsk(who)
    ask.entity_effects = _yes(q, _Q_ENTITY)
    ask.time_effects = _yes(q, _Q_TIME)
    ask.cov = q[unsafe_offset=_Q_COV]
    ask.debiased = _yes(q, _Q_DEBIASED)
    ask.group_debias = _yes(q, _Q_GROUP_DEBIAS)
    ask.cluster_entity = _yes(q, _Q_CLUSTER_ENTITY)
    ask.cluster_time = _yes(q, _Q_CLUSTER_TIME)
    ask.auto_df = _yes(q, _Q_AUTO_DF)
    ask.count_effects = _yes(q, _Q_COUNT_EFFECTS)
    if clustered:
        ask.cluster_entity = False
        ask.cluster_time = False
    return ask^


def _panel[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("PanelOLS")
    var y = _column(a, kit, 0, -1, String("dependent"), who)
    _needed(y, String("dependent"), who)
    var n = kit.r(y)
    var x = _table(a, kit, 1, n, String("exog"), who)
    _needed(x, String("exog"), who)
    var entity = _numbers(a, kit, 2, n, String("entity"), who)
    var time = _numbers(a, kit, 3, n, String("time"), who)
    var clusters = _numbers(a, kit, 5, n, String("clusters"), who)
    var ask = _panel_ask(q, who, clusters >= 0)
    if (ask.entity_effects or ask.cluster_entity) and entity < 0:
        raise cx_refused(who, "entity_effects and cluster_entity need entity, a number a row")
    if (ask.time_effects or ask.cluster_time) and time < 0:
        raise cx_refused(who, "time_effects and cluster_time need time, a number a row")
    var made = panel_fit[DEVICE](a, kit, y, x, entity, time, _column(a, kit, 4, n, String("weights"), who), clusters, ask, held)
    panel_answers(a, kit, made, n, ask.debiased)


def _demean[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("demean")
    var x = _table(a, kit, 0, -1, String("x"), who)
    _needed(x, String("x"), who)
    var n = kit.r(x)
    var entity = _numbers(a, kit, 1, n, String("entity"), who)
    var time = _numbers(a, kit, 2, n, String("time"), who)
    if entity < 0 and time < 0:
        raise cx_refused(who, "entity or time is required")
    cx_field(a, kit, String("demeaned"), linalg_fn_shape(a, 0), demeaned[DEVICE](a, kit, x, entity, time, who, held))


def _event[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("event_study")
    var y = _column(a, kit, 0, -1, String("y"), who)
    _needed(y, String("y"), who)
    var n = kit.r(y)
    var entity = _numbers(a, kit, 1, n, String("entity"), who)
    var time = _numbers(a, kit, 2, n, String("time"), who)
    var cohort = _numbers(a, kit, 3, n, String("cohort"), who)
    _needed(entity, String("entity"), who)
    _needed(time, String("time"), who)
    _needed(cohort, String("cohort"), who)
    var clusters = _numbers(a, kit, 5, n, String("clusters"), who)
    var ask = _panel_ask(q, who, clusters >= 0)
    ask.entity_effects = True
    ask.time_effects = True
    if ask.cov == IV_CLUSTERED and clusters < 0 and not ask.cluster_time:
        ask.cluster_entity = True  # (clusters None: the entities, unless the times alone are asked for)
    var made = event_fit[DEVICE](a, kit, y, entity, time, cohort, _column(a, kit, 4, n, String("weights"), who), clusters,
                                 q[unsafe_offset=_Q_LEADS], q[unsafe_offset=_Q_LAGS], q[unsafe_offset=_Q_REFERENCE],
                                 f[unsafe_offset=_F_NEVER], ask, held)
    event_answers(a, kit, made, n, ask.debiased)


def _staggered[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar], backward: Bool) raises:
    """att_gt, or (`backward`) the gradients of a number in y and the covariates, given in input 5 its gradient in att."""
    var who = String("att_gt_vjp") if backward else String("att_gt")
    var y = _column(a, kit, 0, -1, String("y"), who)
    _needed(y, String("y"), who)
    var n = kit.r(y)
    var entity = _numbers(a, kit, 1, n, String("entity"), who)
    var time = _numbers(a, kit, 2, n, String("time"), who)
    var cohort = _numbers(a, kit, 3, n, String("cohort"), who)
    _needed(entity, String("entity"), who)
    _needed(time, String("time"), who)
    _needed(cohort, String("cohort"), who)
    var foreseen = q[unsafe_offset=_Q_ANTICIPATION]
    if foreseen < 0:
        raise cx_refused(who, "anticipation must be at least 0, got " + String(foreseen))
    var covariates = _table(a, kit, 4, n, String("covariates"), who)
    var g = -1
    if backward:
        g = _column(a, kit, 5, -1, String("grad_att"), who)
        _needed(g, String("grad_att"), who)
    var made = staggered_fit[DEVICE](a, kit, y, entity, time, cohort, f[unsafe_offset=_F_NEVER], q[unsafe_offset=_Q_CONTROL],
                                     q[unsafe_offset=_Q_BASE], foreseen, covariates, q[unsafe_offset=_Q_METHOD], who, held, g)
    if not backward:
        staggered_answers(a, kit, made)
        return
    cx_field(a, kit, String("grad_y"), linalg_fn_shape(a, 0), made.in_y)
    cx_field(a, kit, String("grad_covariates"), linalg_fn_shape(a, 4) if covariates >= 0 else [0], made.in_x if covariates >= 0 else made.in_y)


# ---------------------------------------------------------------- synthetic control


def _times_before(q: MxIntPtr, times: Int, who: String) raises -> Int:
    var first = q[unsafe_offset=_Q_FIRST]
    if first < 1 or first >= times:
        raise cx_refused(who, "n_pre must be from 1 to " + String(times - 1) + ", one time or more on each side of the treatment; got " + String(first))
    return first


def _synth[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("synthetic_control")
    var y0 = _table(a, kit, 1, -1, String("Y0"), who)
    _needed(y0, String("Y0"), who)
    var times = kit.r(y0)
    var y1 = _table(a, kit, 0, times, String("Y1"), who)
    _needed(y1, String("Y1"), who)
    var first = _times_before(q, times, who)
    var x0 = _table(a, kit, 3, -1, String("X0"), who)
    var x1 = _table(a, kit, 2, kit.r(x0) if x0 >= 0 else -1, String("X1"), who)
    if (x0 >= 0) != (x1 >= 0):
        raise cx_refused(who, "X1 and X0 are given together or not at all")
    if x0 >= 0 and kit.c(x0) != kit.c(y0):
        raise cx_refused(who, "X0 has " + String(kit.c(x0)) + " columns and Y0 " + String(kit.c(y0)) + ": a column a donor")
    var form = q[unsafe_offset=_Q_V]
    var v = -1
    var rows = kit.r(x0) if x0 >= 0 else first
    if form == SY_GIVEN:
        var count = q[unsafe_offset=_Q_V_COUNT]
        if count != rows:
            raise cx_refused(who, "V has " + String(count) + " numbers for " + String(rows) + " predictors")
        var given = fn_lent[DType.float64](a[unsafe_offset=LINALG_FN_LENT], count)
        var words = List[Float32](capacity=count)
        for i in range(count):  # small-loop(a number a predictor)
            words.append(Float32(_at_least(given[i], 0.0, String("a number of V"), who)))
        v = dm_matrix(kit, words, count, 1)
    var earlier = q[unsafe_offset=_Q_EARLIER]
    if earlier < 0 or earlier >= first:
        raise cx_refused(who, "placebo_time must be from 1 to " + String(first - 1) + ", a time or more on each side of it before the treatment; got "
            + String(earlier))
    var made = synth_fit[DEVICE](a, kit, y1, y0, first, x1, x0, form, v, _at_least(f[unsafe_offset=_F_RIDGE], 0.0, String("lambda_"), who),
                                 _yes(q, _Q_PLACEBO), _at_least(f[unsafe_offset=_F_THRESHOLD], 0.0, String("mspe_threshold"), who), earlier, who, held)
    synth_answers(a, kit, made)


def _synth_did[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("synthetic_did")
    var y0 = _table(a, kit, 1, -1, String("Y0"), who)
    _needed(y0, String("Y0"), who)
    var y1 = _table(a, kit, 0, kit.r(y0), String("Y1"), who)
    _needed(y1, String("Y1"), who)
    var zeta = f[unsafe_offset=_F_ZETA]
    if zeta != -1.0:  # (-1 stands for None: the paper's own)
        zeta = _at_least(zeta, 0.0, String("zeta"), who)
    var made = synth_did_fit[DEVICE](a, kit, y1, y0, _times_before(q, kit.r(y0), who), zeta, _yes(q, _Q_INFERENCE), who, held)
    synth_did_answers(a, kit, made)


# ---------------------------------------------------------------- double machine learning


struct _DmlGiven(Movable):
    """What the two fits read alike: the rows, and the final stage's features."""
    var rows: DmlRows
    var x: Int

    def __init__(out self, var rows: DmlRows, x: Int):
        self.rows = rows^
        self.x = x


struct _Features(Movable):
    """X, and X beside W, what the two models read; -1 where there is none."""
    var x: Int
    var both: Int

    def __init__(out self, x: Int, both: Int):
        self.x = x
        self.both = both


def _features(a: MxIntPtr, mut kit: LinKit, n: Int, who: String) raises -> _Features:
    var x = _table(a, kit, 2, n, String("X"), who)
    var w = _table(a, kit, 3, n, String("W"), who)
    var both = x
    if w >= 0:
        both = w if x < 0 else kit.hstack2(x, w)
    return _Features(x, both)


def _positive(a: MxIntPtr, mut kit: LinKit, n: Int, who: String) raises -> Int:
    """sample_weight, -1 where it is not given."""
    var weights = _column(a, kit, 4, n, String("sample_weight"), who)
    if weights >= 0 and not (kit.max_word(kit.ew(OP_SCALE, weights, scalar=-1.0)) < Float32(0.0)):
        raise cx_refused(who, "sample_weight must be positive in every row")
    return weights


def _dml_rows(a: MxIntPtr, mut kit: LinKit, who: String) raises -> _DmlGiven:
    var y = _column(a, kit, 0, -1, String("Y"), who)
    _needed(y, String("Y"), who)
    var n = kit.r(y)
    var t = _table(a, kit, 1, n, String("T"), who)
    _needed(t, String("T"), who)
    var features = _features(a, kit, n, who)
    var weights = _positive(a, kit, n, who)
    return _DmlGiven(DmlRows(y, t, features.both, weights, _numbers(a, kit, 5, n, String("groups"), who)), features.x)


def _dml_ask(q: MxIntPtr, who: String) raises -> DmlAsk:
    # the entry of an estimator fitted inside another's fit, published before the first of them (core/seam_meta_state.mojo)
    seam_meta_publish_late(MEMBER_FAMILY_CAUSAL)
    var ask = DmlAsk(who)
    ask.model_y = q[unsafe_offset=_Q_MODEL_Y]
    ask.model_t = q[unsafe_offset=_Q_MODEL_T]
    ask.binary = _yes(q, _Q_BINARY)
    ask.folds = q[unsafe_offset=_Q_FOLDS]
    ask.iterations = max(q[unsafe_offset=_Q_ITERATIONS], 1)  # (None and 0 are once)
    ask.seed = _seed(q, who)
    return ask^


def _dml_fields(a: MxIntPtr, mut kit: LinKit, made: DmlMade, treatments: Int, intercept: Bool, rows: Int) raises:
    """params and cov, and the coefficients by name: intercept_ (d,), coef_ (d, p)."""
    var q = kit.r(made.params)
    var per = q // treatments
    cx_field(a, kit, String("params"), [q], made.params)
    cx_field(a, kit, String("cov"), [q, q], made.cov)
    var table = kit.reshape(made.params, treatments, per)
    var skip = 1 if intercept else 0
    if intercept:
        cx_field(a, kit, String("intercept_"), [treatments], mx_cols(kit, KitPair(table, -1), 0, 1).re)
    else:
        cx_field(a, kit, String("intercept_"), [treatments], kit.constant(Float32(0.0), treatments, 1))
    if per > skip:
        cx_field(a, kit, String("coef_"), [treatments, per - skip], mx_cols(kit, KitPair(table, -1), skip, per).re)
    else:
        cx_field(a, kit, String("coef_"), [treatments, 0], table)
    cx_whole(a, String("n_treatments"), treatments)
    cx_whole(a, String("n_samples"), rows)


def _dml[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var sparse = _yes(q, _Q_PART)
    var who = String("SparseLinearDML") if sparse else String("LinearDML")
    var given = _dml_rows(a, kit, who)
    var ask = _dml_ask(q, who)
    var n = kit.r(given.rows.y)
    var treatments = kit.c(given.rows.t)
    var intercept = _yes(q, _Q_INTERCEPT)
    if given.x < 0 and not intercept:
        raise cx_refused(who, "fit_cate_intercept = False needs X: nothing is left to estimate")
    var r = dml_residuals[DEVICE](a, kit, given.rows, ask, held)
    var made: DmlMade
    if not sparse:
        made = dml_linear[DEVICE](a, kit, r, given.x, given.rows.weights, intercept, q[unsafe_offset=_Q_COV] != IV_UNADJUSTED, who, held)
    else:
        if given.rows.weights >= 0:
            raise cx_refused(who, "the lasso's final stage takes no sample_weight: use LinearDML")
        var lasso = 0
        var rest = 0
        try:
            var turns = q[unsafe_offset=_Q_TURNS]
            var tol = _at_least(f[unsafe_offset=_F_TOL], 0.0, String("tol"), who)
            if turns < 1:
                raise cx_refused(who, "max_iter must be at least 1, got " + String(turns))
            lasso = cx_lasso(_penalty(q, f, _Q_ALPHA, _F_LASSO, String("alpha"), who), _tried(q, _Q_ALPHAS, String("n_alphas"), who), turns, tol)
            rest = cx_lasso(_penalty(q, f, _Q_ALPHA_COV, _F_LASSO_COV, String("alpha_cov"), who),
                            _tried(q, _Q_ALPHAS_COV, String("n_alphas_cov"), who), turns, tol)
            made = dml_sparse[DEVICE](a, kit, r, given.x, intercept, lasso, rest, who, held)
        finally:
            member_state_free_made(lasso)
            member_state_free_made(rest)
    _dml_fields(a, kit, made, treatments, intercept, n)
    cx_field(a, kit, String("residuals_y"), [n], r.y)
    cx_field(a, kit, String("residuals_t"), [n, treatments], r.t)
    if sparse:
        var size = kit.r(made.params)
        cx_field(a, kit, String("lasso_params"), [size], made.lasso)
        cx_field(a, kit, String("inverse"), [size, size], made.inverse)
    _rank_of_t(a)


def _rank_of_t(a: MxIntPtr) raises:
    """The axes of the fit's T, by which const_marginal_effect answers a vector for a vector."""
    cx_whole(a, String("t_rank"), 1 if len(linalg_fn_shape(a, 1)) < 2 else 2)


def _marginal_shape(q: MxIntPtr, rows: Int, treatments: Int, who: String) raises -> List[Int]:
    """What const_marginal_effect answers: a column a treatment, and no such axis for a T that was a vector."""
    var rank = q[unsafe_offset=_Q_T_RANK]
    if rank == 2:
        return [rows, treatments]
    if rank != 1 or treatments != 1:
        raise cx_refused(who, "t_rank is 2, or 1 for one treatment, got " + String(rank) + " for " + String(treatments))
    return [rows]


def _penalty(q: MxIntPtr, f: _F64P, form: Int, at: Int, name: String, who: String) raises -> Float64:
    """A lasso's penalty, 0 where it is to be found."""
    if not _yes(q, form):
        return 0.0
    var value = f[unsafe_offset=at]
    if not isfinite(value) or value <= 0.0:
        raise cx_refused(who, name + " must be a number above 0, or 'auto' to have it found, got " + String(value))
    return value


def _tried(q: MxIntPtr, at: Int, name: String, who: String) raises -> Int:
    """How many penalties a cross-validation tries."""
    if q[unsafe_offset=at] < 1:
        raise cx_refused(who, name + " must be at least 1, got " + String(q[unsafe_offset=at]))
    return q[unsafe_offset=at]


def _effect_fields(a: MxIntPtr, mut kit: LinKit, effect: Int, error: Int, part: Int, alpha: Float64, who: String) raises:
    """One effect a row, or the mean, or the two ends of an interval of probability 1 - alpha by the normal law."""
    var one = part == _MEAN or part == _MEAN_INTERVAL
    var shape = List[Int]()
    if not one:
        shape.append(kit.r(effect))
    if part == _EFFECT or part == _MEAN:
        cx_field(a, kit, String("effect"), shape, effect)
        return
    var z = normal_inv_cdf64(1.0 - 0.5 * cx_level(alpha, who))
    var half = kit.ew(OP_SCALE, error, scalar=z)
    cx_field(a, kit, String("lower"), shape, kit.ew(OP_SUB, effect, half))
    cx_field(a, kit, String("upper"), shape, kit.ew(OP_ADD, effect, half))


def _fitted(a: MxIntPtr, which: Int, who: String) raises:
    """The object was fitted: its array `which` holds something."""
    if not linalg_fn_given(a, which) or linalg_fn_count(linalg_fn_shape(a, which)) == 0:
        raise cx_refused(who, "there is no fit yet: call fit first")


def _dml_effect(a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit) raises:
    var who = String("LinearDML")
    _fitted(a, 0, who)
    var params = _column(a, kit, 0, -1, String("params"), who)
    var x = _table(a, kit, 2, -1, String("X"), who)
    var treatments = max(q[unsafe_offset=_Q_TREATMENTS], 1)
    if kit.r(params) % treatments != 0:
        raise cx_refused(who, String(kit.r(params)) + " params are not of " + String(treatments) + " treatments")
    var rows = kit.r(x) if x >= 0 else 1
    var part = q[unsafe_offset=_Q_PART]
    if part == _MARGINAL:
        cx_field(a, kit, String("effect"), _marginal_shape(q, rows, treatments, who), dml_marginal(kit, params, x, treatments, rows, who))
        return
    var cov = -1
    if part == _INTERVAL or part == _MEAN_INTERVAL:
        cov = _table(a, kit, 1, kit.r(params), String("cov"), who)
        _needed(cov, String("cov"), who)
    var made = dml_effects(kit, params, cov, x, treatments, rows, f[unsafe_offset=_F_T1] - f[unsafe_offset=_F_T0],
                           part == _MEAN or part == _MEAN_INTERVAL, who)
    _effect_fields(a, kit, made.effect, made.error, part, f[unsafe_offset=_F_ALPHA], who)


def _whole_words(a: MxIntPtr, var name: String, words: List[Int32]) raises:
    var bytes = result_bytes(words.unsafe_ptr(), len(words))
    linalg_fn_field(a, name^, FN_I32, [len(words)], bytes^)


def _crossfit[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    """What the default linear models leave of every column of Y, or the adjoint of that on them."""
    var who = String("linear_dml_residuals")
    var y = _table(a, kit, 0, -1, String("Y"), who)
    _needed(y, String("Y"), who)
    var n = kit.r(y)
    var features = _features(a, kit, n, who).both
    var weights = _positive(a, kit, n, who)
    var rows = DmlRows(mx_cols(kit, KitPair(y, -1), 0, 1).re, y, features, weights, _numbers(a, kit, 5, n, String("groups"), who))
    var ask = DmlAsk(who)
    ask.folds = q[unsafe_offset=_Q_FOLDS]
    ask.iterations = max(q[unsafe_offset=_Q_ITERATIONS], 1)
    ask.seed = _seed(q, who)
    var made: Int
    if _yes(q, _Q_ADJOINT):
        made = cx_lines_back[DEVICE](a, kit, rows, y, ask, held)
    else:
        seam_meta_publish_late(MEMBER_FAMILY_CAUSAL)  # (the models are fitted where the one factorization does not answer)
        made = dml_residuals[DEVICE](a, kit, rows, ask, held).t
    cx_field(a, kit, String("residuals"), linalg_fn_shape(a, 0), made)


def _crossfit_moved[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    """The gradients of a number in everything the residuals of the default linear models are made of: input 1 its gradient in them."""
    var who = String("linear_dml_residuals_vjp")
    var y = _table(a, kit, 0, -1, String("Y"), who)
    _needed(y, String("Y"), who)
    var n = kit.r(y)
    var g = _table(a, kit, 1, n, String("grad_residuals"), who)
    _needed(g, String("grad_residuals"), who)
    if kit.c(g) != kit.c(y):
        raise cx_refused(who, "grad_residuals has " + String(kit.c(g)) + " columns and Y has " + String(kit.c(y)))
    var features = _features(a, kit, n, who)
    var weights = _positive(a, kit, n, who)
    var rows = DmlRows(mx_cols(kit, KitPair(y, -1), 0, 1).re, y, features.both, weights, _numbers(a, kit, 5, n, String("groups"), who))
    var ask = DmlAsk(who)
    ask.folds = q[unsafe_offset=_Q_FOLDS]
    ask.iterations = max(q[unsafe_offset=_Q_ITERATIONS], 1)
    ask.seed = _seed(q, who)
    var made = cx_lines_moved[DEVICE](a, kit, rows, y, g, ask, held)
    cx_field(a, kit, String("grad_Y"), linalg_fn_shape(a, 0), made.targets)
    # (the columns are 1, X's and W's; an array that was not given has no element)
    var first = 1
    var names: List[String] = [String("grad_X"), String("grad_W")]
    for k in range(2):  # small-loop(the two tables the models read)
        var cols = 0
        if linalg_fn_given(a, 2 + k):
            var shape = linalg_fn_shape(a, 2 + k)
            cols = shape[1] if len(shape) == 2 else 1
            cx_field(a, kit, names[k].copy(), shape, mx_cols(kit, KitPair(made.columns, -1), first, first + cols).re)
        else:
            cx_field(a, kit, names[k].copy(), [0], made.targets)
        first += cols
    cx_field(a, kit, String("grad_sample_weight"), linalg_fn_shape(a, 4) if weights >= 0 else [0], made.weights if weights >= 0 else made.targets)


def _forest_ask(q: MxIntPtr, f: _F64P, who: String) raises -> ForestAsk:
    """The settings of a forest's draws."""
    var ask = ForestAsk(who)
    ask.trees = q[unsafe_offset=_Q_TREES]
    ask.max_samples = f[unsafe_offset=_F_MAX_SAMPLES]
    ask.honest = _yes(q, _Q_HONEST)
    ask.inference = _yes(q, _Q_INFERENCE)
    ask.bag = q[unsafe_offset=_Q_BAG]
    ask.seed = _seed(q, who)
    forest_checked(ask)
    return ask^


def _forest_rows[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("CausalForestDML")
    if not linalg_fn_given(a, 0) or linalg_fn_count(linalg_fn_shape(a, 0)) == 0:
        raise cx_refused(who, "X must have a row or more")
    var ask = _forest_ask(q, f, who)
    var made = forest_rows[DEVICE](kit, linalg_fn_shape(a, 0)[0], ask, held)
    cx_field(a, kit, String("rows"), [kit.r(made), kit.c(made)], made)


def _split_columns(q: MxIntPtr, f: _F64P, cols: Int, who: String) raises -> Int:
    """How many of the columns a split looks at: every one ('auto', None), a number of them, a share, their root or their logarithm."""
    var form = q[unsafe_offset=_Q_COLUMNS]
    if form == 0:
        return cols
    var value = f[unsafe_offset=_F_MAX_FEATURES]
    var count = 0
    if form == 1:
        if value < 1.0:
            raise cx_refused(who, "max_features must be at least 1 as a whole number, got " + String(Int(value)))
        return Int(value) if value < Float64(cols) else cols
    if form == 2:
        if not isfinite(value) or value <= 0.0 or value > 1.0:
            raise cx_refused(who, "max_features must lie in (0, 1] as a share of the columns, got " + String(value))
        count = Int(value * Float64(cols))
    elif form == 3:
        while (count + 1) * (count + 1) <= cols:  # small-loop(the whole root of a number of columns)
            count += 1
    else:
        while (2 << count) <= cols:  # small-loop(the whole logarithm)
            count += 1
    return max(count, 1)


def _forest[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("CausalForestDML")
    var given = _dml_rows(a, kit, who)
    _needed(given.x, String("X"), who)
    var n = kit.r(given.rows.y)
    var ask = _forest_ask(q, f, who)
    ask.max_depth = q[unsafe_offset=_Q_DEPTH]
    ask.min_samples_split = q[unsafe_offset=_Q_MIN_SPLIT]
    ask.min_samples_leaf = q[unsafe_offset=_Q_MIN_LEAF]
    ask.max_features = _split_columns(q, f, kit.c(given.x), who)
    var r = dml_residuals[DEVICE](a, kit, given.rows, _dml_ask(q, who), held)
    var made = forest_fit[DEVICE](kit, r, given.x, given.rows.weights, ask, held)
    var nodes = len(made.feature)
    var treatments = kit.c(r.t)
    _whole_words(a, String("offsets"), made.offsets)
    _whole_words(a, String("feature"), made.feature)
    var bytes = result_bytes(made.threshold.unsafe_ptr(), nodes)
    linalg_fn_field(a, String("threshold"), FN_F32, [nodes], bytes^)
    _whole_words(a, String("left"), made.left)
    cx_field(a, kit, String("moments"), [nodes, cf_width(treatments)], made.moments)
    cx_field(a, kit, String("residuals_y"), [n], r.y)
    cx_field(a, kit, String("residuals_t"), [n, treatments], r.t)
    _rank_of_t(a)


def _trees_given(a: MxIntPtr, who: String) raises -> Int:
    """How many trees the four arrays hold."""
    var nodes = linalg_fn_count(linalg_fn_shape(a, 2))
    var trees = linalg_fn_count(linalg_fn_shape(a, 1)) - 1
    if trees < 1 or linalg_fn_count(linalg_fn_shape(a, 3)) != nodes or linalg_fn_count(linalg_fn_shape(a, 4)) != nodes:
        raise cx_refused(who, "offsets, feature, threshold and left are not one forest's")
    return trees


def _wholes_home(a: MxIntPtr, mut kit: LinKit, which: Int, name: String, who: String) raises -> List[Int32]:
    """Array `which`, whole numbers that came as float32, home: counted where it lies on the device."""
    if _lies(a, which):
        lent_home_counted()
    var home = dm_words(kit, _numbers(a, kit, which, -1, name, who))
    var made = List[Int32](capacity=len(home))
    for i in range(len(home)):  # small-loop(a number a node, which the walk's check reads on the host)
        made.append(Int32(Int(home[i])))
    return made^


def _forest_apply[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("CausalForestDML")
    _fitted(a, 2, who)
    var x = _table(a, kit, 0, -1, String("X"), who)
    _needed(x, String("X"), who)
    var trees = _trees_given(a, who)
    if kit.r(x) > I32_MAX // trees:
        raise cx_refused(who, String(kit.r(x)) + " rows in " + String(trees) + " trees pass 2^31 numbers: ask fewer rows at once")
    var offsets = _wholes_home(a, kit, 1, String("offsets"), who)
    var feature = _wholes_home(a, kit, 2, String("feature"), who)
    _ = _column(a, kit, 3, -1, String("threshold"), who)  # (its refusals; the walk reads it where it lies)
    var left = _wholes_home(a, kit, 4, String("left"), who)
    var nodes = len(feature)
    _sound_nodes(Int(offsets.unsafe_ptr()), Int(feature.unsafe_ptr()), Int(left.unsafe_ptr()), trees, nodes, kit.c(x), who)
    var made = forest_nodes[DEVICE](kit, x, Int(offsets.unsafe_ptr()), Int(feature.unsafe_ptr()),
                                    a[unsafe_offset=LINALG_FN_IN0 + 3], _lies(a, 3), Int(left.unsafe_ptr()), nodes, trees, held)
    _ = len(offsets)  # read through their addresses by the run above
    _ = len(feature)
    _ = len(left)
    cx_field(a, kit, String("leaves"), [kit.r(x), trees], made)


def _forest_effect[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("CausalForestDML")
    _fitted(a, 2, who)
    var x = _table(a, kit, 0, -1, String("X"), who)
    _needed(x, String("X"), who)
    var nodes = linalg_fn_count(linalg_fn_shape(a, 2))
    var trees = _trees_given(a, who)
    _sound_nodes(a[unsafe_offset=LINALG_FN_IN0 + 1], a[unsafe_offset=LINALG_FN_IN0 + 2], a[unsafe_offset=LINALG_FN_IN0 + 4], trees, nodes,
                 kit.c(x), who)
    var moments = _table(a, kit, 5, nodes, String("moments"), who)
    _needed(moments, String("moments"), who)
    var treatments = 1
    while treatments < CF_MOST and cf_width(treatments) < kit.c(moments):  # small-loop(the treatments a forest takes: 8 at most)
        treatments += 1
    if kit.c(moments) != cf_width(treatments):
        raise cx_refused(who, "moments has " + String(kit.c(moments)) + " columns, which no number of treatments has")
    var part = q[unsafe_offset=_Q_PART]
    var wants = part == _INTERVAL
    var bag = q[unsafe_offset=_Q_BAG]
    if wants and (not _yes(q, _Q_INFERENCE) or bag < 2 or trees % bag != 0 or trees < 2 * bag):
        raise cx_refused(who, "an interval needs a forest fitted with inference = True, in bags of subforest_size trees")
    var move = f[unsafe_offset=_F_T1] - f[unsafe_offset=_F_T0]
    var at = LINALG_FN_IN0
    var made = forest_effects[DEVICE](kit, x, a[unsafe_offset=at + 1], a[unsafe_offset=at + 2], a[unsafe_offset=at + 3],
                                      _lies(a, 3), a[unsafe_offset=at + 4], nodes, trees, moments, treatments, max(bag, 1), _yes(q, _Q_INTERCEPT), wants, part == _MARGINAL, held)
    if part == _MARGINAL:
        cx_field(a, kit, String("effect"), _marginal_shape(q, kit.r(x), treatments, who), made)
        return
    var effect = kit.ew(OP_SCALE, mx_cols(kit, KitPair(made, -1), 0, 1).re, scalar=move)
    if part == _MEAN:
        effect = kit.ew(OP_SCALE, kit._sum(effect, True), scalar=1.0 / Float64(kit.r(x)))
    var error = -1
    if wants:
        error = kit.ew(OP_SCALE, mx_cols(kit, KitPair(made, -1), 1, 2).re, scalar=move if move >= 0.0 else -move)
    _effect_fields(a, kit, effect, error, part, f[unsafe_offset=_F_ALPHA], who)


def _sound_nodes(offsets_at: Int, feature_at: Int, left_at: Int, trees: Int, nodes: Int, cols: Int, who: String) raises:
    """The trees' arrays, at their host addresses, name nodes and columns that exist, and each child stands behind its parent: a walk over
    them ends."""
    var offsets = _I32P(unsafe_from_address=offsets_at)
    var feature = _I32P(unsafe_from_address=feature_at)
    var left = _I32P(unsafe_from_address=left_at)
    var fine = Int(offsets[unsafe_offset=0]) == 0 and Int(offsets[unsafe_offset=trees]) == nodes
    for t in range(trees):  # small-loop(the trees)
        var base = Int(offsets[unsafe_offset=t])
        var end = Int(offsets[unsafe_offset=t + 1])
        if not fine or base < 0 or end <= base or end > nodes:
            fine = False
            break
        for i in range(base, end):  # small-loop(the tree's nodes)
            var child = Int(left[unsafe_offset=i])
            if child == -1:
                continue
            var c = Int(feature[unsafe_offset=i])
            if child <= i - base or base + child + 1 >= end or c < 0 or c >= cols:
                fine = False
    if not fine:
        raise cx_refused(who, "the forest's arrays do not fit X: it has " + String(cols) + " columns")


def _new(a: MxIntPtr) raises:
    """An object before its fit: every array one of the objects holds, empty."""
    var names: List[String] = [String("params"), String("cov"), String("intercept_"), String("coef_"), String("threshold"), String("moments"),
                               String("residuals_y"), String("residuals_t")]
    for k in range(len(names)):  # small-loop(the arrays an object holds)
        linalg_fn_field(a, names[k].copy(), FN_F32, [0], List[UInt8](length=8, fill=UInt8(0)))
    var wholes: List[String] = [String("offsets"), String("feature"), String("left")]
    for k in range(len(wholes)):  # small-loop(the arrays an object holds)
        linalg_fn_field(a, wholes[k].copy(), FN_I32, [0], List[UInt8](length=8, fill=UInt8(0)))
    cx_whole(a, String("n_treatments"), 1)
    cx_whole(a, String("n_samples"), 0)
    cx_whole(a, String("t_rank"), 2)


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    if operation == CX_NEW:
        _new(a)
        return
    var held = List[Planar]()
    var kit = _kit(a)
    try:
        if operation == CX_IV:
            _iv[DEVICE](a, q, f, kit, held)
        elif operation == CX_DID:
            _did[DEVICE](a, q, kit, held)
        elif operation == CX_PANEL:
            _panel[DEVICE](a, q, kit, held)
        elif operation == CX_EVENT:
            _event[DEVICE](a, q, f, kit, held)
        elif operation == CX_STAGGERED or operation == CX_STAGGERED_BACK:
            _staggered[DEVICE](a, q, f, kit, held, operation == CX_STAGGERED_BACK)
        elif operation == CX_SYNTH:
            _synth[DEVICE](a, q, f, kit, held)
        elif operation == CX_SYNTH_DID:
            _synth_did[DEVICE](a, q, f, kit, held)
        elif operation == CX_DML:
            _dml[DEVICE](a, q, f, kit, held)
        elif operation == CX_DML_EFFECT:
            _dml_effect(a, q, f, kit)
        elif operation == CX_FOREST:
            _forest[DEVICE](a, q, f, kit, held)
        elif operation == CX_FOREST_EFFECT:
            _forest_effect[DEVICE](a, q, f, kit, held)
        elif operation == CX_CROSSFIT:
            _crossfit[DEVICE](a, q, kit, held)
        elif operation == CX_FOREST_APPLY:
            _forest_apply[DEVICE](a, kit, held)
        elif operation == CX_FOREST_ROWS:
            _forest_rows[DEVICE](a, q, f, kit, held)
        elif operation == CX_CROSSFIT_MOVED:
            _crossfit_moved[DEVICE](a, q, kit, held)
        else:
            _demean[DEVICE](a, kit, held)
    finally:
        kit.close()
    _ = len(held)  # its words were read in place by the kit


def causalx_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.causalx.functions.v1" on the column DEVICE names (module note)."""
    try:
        if na != CX_ADDRESSES or np != CX_INTS or nf != CX_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.causal entry: the request layout differs")
        if operation < 0 or operation >= CX_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.causal entry: unknown operation " + String(operation))
        var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var a = MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = MxIntPtr(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var there = 0
        for k in range(0, 6, 2):  # small-loop(the six inputs)
            there |= lent_inputs(q[unsafe_offset=LINALG_FN_DTYPE0 + k], q[unsafe_offset=LINALG_FN_DTYPE0 + k + 1],
                                 a[unsafe_offset=LINALG_FN_IN0 + k], a[unsafe_offset=LINALG_FN_IN0 + k + 1]) << k
        if there != 0:
            var call = LentCall(there)
            a[unsafe_offset=LINALG_FN_CALL] = Int(MutPointer(to=call))
            _run[DEVICE](operation, a, q, f)
            call.give(fields)
        else:
            _run[DEVICE](operation, a, q, f)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own` by the operation above
        _ = len(own)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
