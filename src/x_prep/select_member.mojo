# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Select family as MEMBERS (core/member_abi.mojo): VarianceThreshold
(kind 0) and SelectKBest (kind 1, the four score functions with a typed
program). RFE is a meta-estimator (x_prep/prep_select_run.mojo).

One entry, `select_member_v2`, named by the route rows of
metricsfn/member_route_rows_fam2f.mojo. VarianceThreshold runs its
door's own x_prep programs (bindings/prep_stateless_native_door.mojo
`_variance_fit`: x_prep/prep_stateless_native_run.mojo `_variance_program`,
column statistics, var_ptp, the binary64 key and compare; `_select_gather_run`:
one gather_cols stage) through the typed RUN of the x_prep transport
(x_prep/prep_member.mojo `_execute`, bindings/x_prep_native_owner_run.mojo
`xprep_execute`) over the transport entry of the `DeviceRoute` it is handed
(`second`), with the same arena layout and input records, so no bit moves.
No kernel is touched. No score, no inverse_transform.
SelectKBest runs the encode door's typed score programs
(bindings/prep_encode_select_run.mojo `score_classif_stage` /
`score_pearson_stage` and `score_topk_stage` in the same program, door
bindings/prep_encode_native_door.mojo `_select_fit`) on an `EncProgram`
through x_prep/prep_member.mojo `_enc_run` (owner 0 X, owner 1 y), then the
same gather_cols transform as VarianceThreshold. mutual_info_classif /
mutual_info_regression (lane mf-ens6) run the select door's typed scoring
program (bindings/prep_select_run.mojo `mi_class_count_stage`, `mi_stage`, door
bindings/prep_select_native_door.mojo `prep_mutual_info_call` with the
arguments `_select_fit` hands it: discrete_features 'auto' on a dense X, so
every column is continuous; n_neighbors 3; random_state None, seed 0), with
`score_topk_stage` on the scores in the same program (the door runs the same
c2_key64 / c2_topk stages over the float32 scores it got back: same mask).

Route slots read: `second` the x_prep transport entry; `flags` the Prep
member's PREP_ROUTE_OUT / SCRATCH / RANGES / DEV_PUT bits (the same admit,
providers/python/member_prep_boundary_door.mojo `_route_admit`).

MEMBER_OP_NEW parameters, VarianceThreshold (Float64 words, 4):
  [0] kind: 0 VarianceThreshold
  [1] threshold (binary64, compared in binary64 on the device as the door)
  [2] the image's identical family switches word (`_idn_fam`, 0 on fast)
  [3] R3 work region 0 / 1 (`xprep_r3("work")`)
MEMBER_OP_NEW parameters, SelectKBest (Float64 words, 7):
  [0] kind: 1 SelectKBest
  [1] score_func: 0 f_classif, 1 chi2, 2 f_regression, 3 r_regression
      (center and force_finite True, as `score_func(X, y)`), 4
      mutual_info_classif, 5 mutual_info_regression
  [2] k as int(k) (any integer; checked 0 <= k <= features at fit after
      the scores, the door's words; a negative k too)
  [3] the image's identical family switches word (`_idn_fam`, 0 on fast)
  [4] R3 work region 0 / 1
  [5] 1: k is 'all' (word [2] unread)
  [6] the mutual-information work words as scratch (MOJOLEARN_MI_WORK on
      the fast tier, the door's `scratch`)
MEMBER_OP_NEW parameters, the univariate selectors on SelectKBest's body (lane w550-a2; Float64 words, 9):
SelectPercentile (kind 2), SelectFpr (3), SelectFdr (4), SelectFwe (5), GenericUnivariateSelect (6)
  [0] kind; [1] score_func as SelectKBest's; [2] 0 (unread); [3] / [4] / [6] SelectKBest's route words
  [5] 1: GenericUnivariateSelect's param is 'all' (mode 'k_best' keeps every column), else 0
  [7] the rule's parameter: percentile, alpha, or GenericUnivariateSelect's param (its k for mode 'k_best', an
      integral value)
  [8] the mode (x_prep/select_rule.mojo SELECT_MODE_*: 0 percentile, 1 k_best, 2 fpr, 3 fdr, 4 fwe): fixed for the four
      named selectors, GenericUnivariateSelect's `mode`
  ONE BODY with SelectKBest: the same scoring program (`_kbest_stage`), run, kept scores and p-values
  (`_kbest_scores_run`, `_kbest_mi_run`); the mode decides the kept columns: k_best by the program's own top-k stage
  (SelectKBest's), every other mode by its rule over the d kept scores / p-values (x_prep/select_rule.mojo
  `select_univariate_support`, once per fit). Fitted blocks, transform, inverse_transform, get_support and export /
  import are SelectKBest's (four blocks).
SelectKBest views: y is required: f_classif / chi2 read int32 class codes
(`MEMBER_I32`, rows x 1, `call.classes` classes: MEMBER_CAN_CLASSIFIER for
those kinds), f_regression / r_regression a float32 target (rows x 1).

Views: X dense row-major host float32 (NaN allowed, as the estimator allows
it); no y (ignored), no sample weights (refused), no column index, no
device-home view. ROW INDEX and SCOPE (lane vdf-scope-neural; answered only on
a route that puts X, gathers rows on the device and has device scratch,
`_gathers`): `call.row_index` a dense host int32 / int64 vector of rows of
the WHOLE X; the whole X is put (or found resident in the caller's scope,
THE PIN RULE: `call.pin_kept` written when the scope's cache takes the pin)
and the fold taken on the device, exactly the Prep member's record rule
(x_prep/prep_member.mojo `_x_record`; on any other route the same call
gathers the fold on the host). SelectKBest's `y` is then the whole X's
target and the fold's words are taken on the host (n words, row tasks). The transform width is the kept column count: known
after the fit only (OUTPUTS before a state refuses in words).
`call.fit_output = MEMBER_OP_TRANSFORM` fits, then gathers the kept columns.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), VarianceThreshold:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_]
  1 `SELECT_BLOCK_VARIANCES` (MEMBER_BLOCK_FAMILY) float32 1 x features (variances_)
  2 `SELECT_BLOCK_SUPPORT` float32 1 x features, 1 kept / 0 dropped (the support mask)
SelectKBest:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_]
  1 `SELECT_BLOCK_SCORES` (= SELECT_BLOCK_VARIANCES) float32 1 x features (scores_)
  2 `SELECT_BLOCK_SUPPORT` float32 1 x features (the top-k mask)
  3 `SELECT_BLOCK_PVALUES` float32 1 x features (pvalues_; 1 x 0 for r_regression)

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's store): a slot never moves once minted, the lock covers only
mint, free and the handle lookup. Serial by nature here: the store's
bookkeeping; the programs are the family's.
"""
from std.memory import unsafe_memcpy, bitcast
from checks.numerics import pinned_mul_f64
from x_prep.x_prep_native_owner_run import XprepRunInput
from x_prep.prep_stateless_native_run import PrepLayout, OP_GATHER_COLS, _variance_program, _place_scratch
from x_prep.preprocessing_program import prep_program_stage as _stage
from x_prep.prep_x_record import _execute as prep_execute, _execute_at as prep_execute_at, PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH
from x_prep.prep_member import PrepDstArena
from x_prep.prep_x_record import PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_TAKE_ROWS
from x_prep.prep_member import _enc_run as prep_enc_run
from x_prep.prep_x_record import _x_record as prep_x_record, PrepXHeld
from x_prep.prep_x_record import _enc_arena_words as prep_enc_arena_words
from x_prep.prep_member import _whole as prep_whole, _rows as prep_rows
from x_prep.prep_member import _x_rows as prep_x_rows, _dst_rows as prep_dst_rows, _kept_in_slot as prep_kept_in_slot
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_Y_FIT
from core.io.io_core import member_is_handoff  # lane w1143: y in a slot (`_run_with_y`)
from x_prep.prep_member import _enc_run_gathered as prep_enc_run_gathered
from core.host_parallel import host_parallelize
from core.admitted_refusals import admitted_rows_range_refusal
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from x_prep.host_zero_arena import HostZeroArena
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.prep_encode_select_run import (
    ScoreClassif, ScorePearson, ScorePlan, score_classif_stage, score_pearson_stage, score_topk_stage,
)
from x_prep.prep_encode_cats_run import CatBlock
from x_prep.prep_select_run import (
    mi_check_neighbors, mi_check_shape, mi_class_count_stage, mi_int_words, mi_class_check, mi_stage, MiProgram,
)
# Lane L6g: the public mutual_info_* with discrete columns (`_fit_mi_discrete`).
from x_prep.prep_select_run import mi_columns, mi_gather_stage, mi_discrete_check, mi_scatter
from x_prep.prep_encode_cats_run import CatFit, cat_fit_stage, cat_auto_held, cat_auto_state
# lane w520-s5: SelectorMixin.inverse_transform
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_CAN_CLASSIFIER, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE,
    MEMBER_OP_FIT, MEMBER_OP_OUTPUTS, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_GIL_FREE,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_CAN_INVERSE_TRANSFORM,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_COLS_ZERO_WIDTH, MEMBER_I64, MEMBER_U8
from core.abi.abi_layouts import MEMBER_DST_ARENA
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore

# lane split-seams-b: the kind words live in core/prep_kinds.mojo (moved unchanged), imported back
from core.prep_kinds import SELECT_KIND_VARIANCE, SELECT_KIND_KBEST
# lane w550-a2: the univariate selectors on SelectKBest's body and their one selection rule
from core.prep_kinds import (
    SELECT_KIND_PERCENTILE, SELECT_KIND_FPR, SELECT_KIND_FDR, SELECT_KIND_FWE, SELECT_KIND_GENERIC,
    select_kind_univariate,
)
from x_prep.select_rule import (
    select_univariate_support, SELECT_MODE_PERCENTILE, SELECT_MODE_K_BEST, SELECT_MODE_FPR, SELECT_MODE_FDR,
    SELECT_MODE_FWE,
)
comptime SELECT_VARIANCE_PARAM_COUNT = 4
comptime SELECT_KBEST_PARAM_COUNT = 7
#: lane w550-a2: the univariate selectors' NEW words (module note): SelectKBest's seven, then the rule's parameter
#: (word 7) and the mode (word 8)
comptime SELECT_UNIVARIATE_PARAM_COUNT = 9
comptime _W_PARAM = 7
comptime _W_MODE = 8
# Lane L6g (pyout-w6-FW, the public score functions f_classif / chi2 / f_regression / r_regression on this kind, the
# encode door's `prep_encode_scores_call`): SelectKBest's seven words, then [7] center and [8] force_finite (1.0
# True) of f_regression / r_regression; a score function's words keep every column ([5] 1.0: no top-k stage).
comptime SELECT_KBEST_SCORE_COUNT = 9
# Lane L6g (pyout-w6-FW, the public mutual_info_classif / mutual_info_regression on this kind: the encode owner's
# `prep_mutual_info_call`): the nine words, then [9] n_neighbors, [10] the 30-bit noise seed, [11] the discrete
# block's packed category route + 1 (0: none) and [12] its fallback route (the encode door's `_cat_fit` reads of the
# image), then one word per column of X, 1.0 where it is discrete (SELECT_MI_FUNCTION_HEAD + d words in all).
comptime SELECT_MI_FUNCTION_HEAD = 13
comptime SELECT_SCORE_F_CLASSIF = 0
comptime SELECT_SCORE_CHI2 = 1
comptime SELECT_SCORE_F_REGRESSION = 2
comptime SELECT_SCORE_R_REGRESSION = 3
comptime SELECT_SCORE_MI_CLASSIF = 4
comptime SELECT_SCORE_MI_REGRESSION = 5
# `_select_fit`'s mutual_info_*(X, y) defaults: n_neighbors 3.
comptime _MI_NEIGHBORS = 3
# x_prep_idn_fam bits (the encode door's): 1 stats blocked, 2 class onepass, 4 select blocked.
comptime _IDN_STATS_BLOCKED = 1
comptime _IDN_CLASS_ONEPASS = 2
comptime _IDN_SELECT_BLOCKED = 4

comptime SELECT_BLOCK_VARIANCES = MEMBER_BLOCK_FAMILY
comptime SELECT_BLOCK_SUPPORT = MEMBER_BLOCK_FAMILY + 1
comptime SELECT_BLOCK_SCORES = SELECT_BLOCK_VARIANCES
comptime SELECT_BLOCK_PVALUES = MEMBER_BLOCK_FAMILY + 2
# Lane lack-b2: get_support(indices=False) (SelectorMixin): PREDICT with MEMBER_FAMILY_QUERY and call.block
# SELECT_QUERY_SUPPORT, no X, option word 0 `indices` (MEMBER_FIT_OPTIONS); the answer is export block
# SELECT_BLOCK_GET_SUPPORT (by name only, never a saved block): the support mask as U8 0 / 1 bytes (1 x features,
# Python's bool array), or with indices the kept columns as int64 (1 x kept, `np.where(mask)[0]`). The door copies it
# into a RESULT (core/member_host_door.mojo `_result_exports`). Once per call, one pass over the features.
comptime SELECT_QUERY_SUPPORT = 1
comptime SELECT_BLOCK_GET_SUPPORT = MEMBER_BLOCK_FAMILY + 3

comptime _INT32_BOUND = 2147483647
#: x_prep op 140 (x_prep/units.mojo `hcat_unit`): [A | B] row by row (lane w520-s5: the inverse's zero column)
comptime _OP_HCAT = 140
#: x_prep op 24 (`fill_unit`): the inverse's zero column made on the transport (lane w520-s5a)
comptime _OP_FILL = 24
# Call flag (TRANSFORM; lane pyout-w4i-L6, 2^47 as a Select-family word; lane pyout-w5-L6: the words are read in
# place): `call.column_index` is NOT a column selection of X's input then: it is a dense host MEMBER_F32 view of the
# caller's CURRENT kept column indices as float32 index words (rows x cols = k words in total: the door's `_words(keep)`
# of the current `_mask`, or RFE's fitted `_support_words_`), which the gather_cols stage reads in place, each checked
# to be a column of X. The public doors read `_mask` per transform, so a user edit behaves as before. Default off: the
# state's kept columns.
comptime SELECT_COLUMNS_GIVEN = 140737488355328
# Call flag (EXPORT; lane pyout-w5-L6, 2^48 as a Select-family word, default off): after a FIT that refused once its
# scores were computed (VarianceThreshold: no feature met the threshold; SelectKBest: k out of range), the state still
# holds that fit's VARIANCES / SCORES words (and VarianceThreshold's all-zero support mask, SelectKBest's p-values),
# and EXPORT of SELECT_BLOCK_VARIANCES / SELECT_BLOCK_SUPPORT / SELECT_BLOCK_PVALUES reads them. The public doors wrote
# `variances_` and `_mask` (VarianceThreshold) or `scores_` and `pvalues_` (SelectKBest) before those refusals
# (scikit-learn sets them before raising too); the public adapter publishes them the same way. Without the flag an
# unfitted state refuses every export, as before.
comptime SELECT_EXPORT_REFUSED = 281474976710656
# Call flag (FIT of SelectKBest; lane pyout-w5-L6, 2^49 as a Select-family word, default off): with a row index,
# `call.y` holds the FOLD's own targets (one per indexed row: the public door's y of an X that is a fold of a
# device-resident base), not the whole X's; without it y is the whole X's target, as before.
comptime SELECT_Y_OF_ROWS = 562949953421312
# Call flag (FIT of SelectKBest; lane pyout-w6-L6c, 2^50 as a Select-family word, default off): THE SCORES IN THE
# CALLER'S ARENA. The scoring program (the score stages or the mutual-information program, with the top-k stages)
# runs in the caller's arena `call.dst` (1 x `select_kbest_build(...).words` float32 words), as the encode door ran it in its
# `xprep_storage`, so that the caller takes `scores_` / `pvalues_` from there as the door's `_take1` did (a view of a
# large mapped arena, else one copy). The member answers the scores' word in `call.value` and the p-values' in
# `call.out_cols` (-1: none) once the program has run, before its refusals; the state keeps its words as before.
# Audit lane A6g: a public function's state (SELECT_KBEST_SCORE_COUNT words, or mutual_info's words) keeps nothing
# under the flag (its caller frees it at once); with mutual_info's discrete columns `call.dst` is the caller's 1 x d
# float32 result instead, into which the scores are scattered (`_fit_mi_discrete`).
comptime SELECT_SCORES_IN_ARENA = 1125899906842624
# Call flag (FIT of SelectKBest under SELECT_SCORES_IN_ARENA; wave 7b PREP-IMG, 2^51 as a Select-family word, default
# off): THE PROGRAM GIVEN. `call.block` holds the address of a `KbestBuilt` the caller made with `select_kbest_build`
# for this call (the same words, rows, columns and class count), the build its arena was sized from; the FIT runs that
# program instead of building it a second time (the old door built its scoring program once per call). A discrete
# target's class counts, known only after the member's class-count run, are written into the given program's count
# words (`_kbest_counts_into`: the words `mi_stage` puts first). Only a caller in THIS image may set it: the struct's
# layout is this build's (the public score functions and mutual_info_*, which run the member compiled into their own
# image: bindings/member_prep_route_unpack.mojo `prep_function_route`; SelectKBest's fit, whose never-held
# state runs on that same local member: bindings/select_public_door.mojo `kbest_public_fit`, wave 7 round 1
# R1-PREP). Without it the FIT builds as before.
comptime SELECT_PROGRAM_GIVEN = 2251799813685248


@fieldwise_init
struct KbestStaged(ImplicitlyCopyable, Movable):
    # The arena words of SelectKBest's scoring program: the d scores, the d p-values (-1: none), chi2's negative
    # column-minimum count (-1: none) and the top-k mask (-1: not staged).
    var scores: Int
    var pvalues: Int
    var extra: Int
    var mask: Int


@always_inline
def _score_fn(words: List[Float64]) -> Bool:
    """A public score function's words (SELECT_KBEST_SCORE_COUNT words of kind SelectKBest: [7] center, [8]
    force_finite), not a univariate selector's nine (lane w550-a2: the same count, words 7 / 8 its rule's)."""
    return Int(words[0]) == SELECT_KIND_KBEST and len(words) == SELECT_KBEST_SCORE_COUNT


@always_inline
def _mode(words: List[Float64]) -> Int:
    """The selection rule of a univariate state (lane w550-a2): SelectKBest's top-k, else its word 8."""
    if Int(words[0]) == SELECT_KIND_KBEST:
        return SELECT_MODE_K_BEST
    return Int(words[_W_MODE])


@always_inline
def _k_of(words: List[Float64]) -> Int:
    """The k of the top-k rule: SelectKBest's word 2, GenericUnivariateSelect's param (word 7, integral: `_fit_kbest`
    refuses another value before the scores run)."""
    if Int(words[0]) == SELECT_KIND_GENERIC:
        return Int(words[_W_PARAM])
    return Int(words[2])


def _kbest_stage(mut prog: EncProgram, n: Int, d: Int, words: List[Float64], classes: Int,
    var counts: List[Int]) -> KbestStaged:
    """SelectKBest's scoring program on `prog` (lane pyout-w6-L6c: one builder for the member's FIT and the caller's
    arena size, `select_kbest_build`): the encode door's score stages (`_scores_classif` / `_pearson`) or
    `prep_mutual_info_call`'s program as `_select_fit` called it (dense X, discrete_features 'auto': every column
    continuous; n_neighbors 3; random_state None: seed 0), then the top-k stages on the float32 scores when k is in
    range and not 'all'. X is owner 0, y owner 1 (n words). `counts`: a discrete target's class counts (their number
    is all the layout reads)."""
    var score = Int(words[1])
    var fam = Int(words[3])
    var k = _k_of(words)
    var keep_all = words[5] != 0.0
    var k_ok = keep_all or (0 <= k and k <= d)
    # lane w550-a2: only the top-k rule stages the top-k (SelectKBest, GenericUnivariateSelect mode 'k_best'); every
    # other mode keeps its columns by its rule over the kept scores after the run (`_kbest_scores_run`)
    var topk = _mode(words) == SELECT_MODE_K_BEST
    var out = KbestStaged(-1, -1, -1, -1)
    if score == SELECT_SCORE_MI_CLASSIF or score == SELECT_SCORE_MI_REGRESSION:
        var cont = List[Int](capacity=d)
        for j in range(d):  # driver-loop: over the column kinds (feature count): 'auto' on dense X, all continuous
            cont.append(j)
        # The public mutual_info_* (SELECT_MI_FUNCTION_HEAD words, no discrete column: lane L6g): its n_neighbors and
        # seed; SelectKBest's: 3 and 0, as `_select_fit` called it.
        var mi_words = len(words) > SELECT_MI_FUNCTION_HEAD
        var staged = mi_stage(prog, MiProgram(n, Int(words[9]) if mi_words else _MI_NEIGHBORS,
            Int(words[10]) if mi_words else 0, score == SELECT_SCORE_MI_CLASSIF,
            words[6] != 0.0, (fam & _IDN_STATS_BLOCKED) != 0, cont^, List[Int](), 0, 1, n, counts^, -1,
            CatBlock(-1, 0, 0, -1, 0), List[Int]()))
        out.scores = staged.outc
    else:
        var plan = ScorePlan(0, 0, -1)
        if _classif(words):
            plan = score_classif_stage(prog, ScoreClassif(n, d, 0, 1, n, classes, score == SELECT_SCORE_CHI2,
                (fam & _IDN_STATS_BLOCKED) != 0, (fam & _IDN_CLASS_ONEPASS) != 0, (fam & _IDN_SELECT_BLOCKED) != 0))
        else:
            # SELECT_KBEST_SCORE_COUNT words (the public f_regression / r_regression, lane L6g): their center and
            # force_finite; SelectKBest's seven words: both True, as `_select_fit` called `_pearson`.
            # (lane w550-a2: a univariate selector's nine words carry its rule there, not center / force_finite)
            var fn_words = _score_fn(words)
            var center = not fn_words or words[7] != 0.0
            var finite = not fn_words or words[8] != 0.0
            plan = score_pearson_stage(prog, ScorePearson(n, d, 0, 1, center, finite,
                                                          (fam & _IDN_SELECT_BLOCKED) != 0))
        out.scores = plan.extra if score == SELECT_SCORE_R_REGRESSION else plan.scores
        out.pvalues = -1 if score == SELECT_SCORE_R_REGRESSION else plan.pvalues
        out.extra = plan.extra
    if topk and not keep_all and k_ok:
        out.mask = score_topk_stage(prog, out.scores, 0, d, k)
    return out


struct KbestBuilt(Movable):
    """SelectKBest's scoring program built once by the caller (`select_kbest_build`): the program, its staged
    offsets, the call it was built for (rows, columns, class count) and its arena words (0: past the Int32 bound).
    Under SELECT_PROGRAM_GIVEN the FIT runs this program (wave 7b PREP-IMG)."""
    var prog: EncProgram
    var staged: KbestStaged
    var n: Int
    var d: Int
    var classes: Int
    var words: Int

    def __init__(out self, var prog: EncProgram, staged: KbestStaged, n: Int, d: Int, classes: Int, words: Int):
        self.prog = prog^
        self.staged = staged
        self.n = n
        self.d = d
        self.classes = classes
        self.words = words


def select_kbest_build(n: Int, d: Int, words: List[Float64], classes: Int, route_flags: Int) raises -> KbestBuilt:
    """SelectKBest's scoring program for the call (`_kbest_stage`, a discrete target's class counts as zero words of
    the right number: only their number shapes the program) and the arena SELECT_SCORES_IN_ARENA runs it in (the
    encode door's `run_caps` storage: its host words and, unless the route keeps scratch on the device, its scratch).
    One build, no run. A caller of this image hands it to the FIT (SELECT_PROGRAM_GIVEN): one build per call, as the
    door's."""
    var prog = EncProgram(words[4] != 0.0)
    var staged = _kbest_stage(prog, n, d, words, classes, List[Int](length=max(classes, 0), fill=0))
    var arena = 0
    if prog.host + prog.scratch_size <= _INT32_BOUND:
        arena = prep_enc_arena_words(prog, route_flags)
    return KbestBuilt(prog^, staged, n, d, classes, arena)


comptime _BuiltP = MutPointer[KbestBuilt, MutUntrackedOrigin]


def _kbest_given(call: _Call, n: Int, d: Int) raises -> Int:
    # SELECT_PROGRAM_GIVEN: the caller's `KbestBuilt` (its address), checked to be this call's; 0 without the flag.
    if (call[].flags & SELECT_PROGRAM_GIVEN) == 0:
        return 0
    var given = _BuiltP(unsafe_from_address=call[].block)
    if ((call[].flags & SELECT_SCORES_IN_ARENA) == 0 or call[].block == 0 or given[].n != n or given[].d != d
            or given[].classes != call[].classes):
        raise Error("mojolearn: internal error (please report it): SELECT_PROGRAM_GIVEN takes call.block as this call's select_kbest_build "
                    + "(SELECT_SCORES_IN_ARENA, the same rows, columns and class count)")
    return call[].block


def _kbest_counts_into(mut prog: EncProgram, counts: List[Int]) raises:
    """A discrete target's class counts into a given program's count words: `mi_stage`'s
    `put_floats(enc_floats_of(counts))`, the program's first parameter list (`_kbest_stage` stages the mutual
    information program on a fresh program: `cat_i2f_stage` puts no parameter list before it), with the same
    rounding (Int -> Float64 -> Float32), so the program is word for word the one built with these counts."""
    if len(prog.consts_f) == 0 or len(prog.consts_f[0]) != max(len(counts), 1):
        raise Error("mojolearn: internal error (please report it): SELECT_PROGRAM_GIVEN: the given program's class count words do not match")
    for c in range(len(counts)):  # driver-loop: over the classes (a few)
        prog.consts_f[0][c] = Float32(Float64(counts[c]))


def _kbest_arena_at(call: _Call, prog: EncProgram) raises -> Int:
    # SELECT_SCORES_IN_ARENA: the caller's arena (the door's bound refusal first, then its word count checked
    # against the program's); 0 without the flag (the member's own arena, as before).
    if (call[].flags & SELECT_SCORES_IN_ARENA) == 0:
        return 0
    prog.check_bound()
    var words = prep_enc_arena_words(prog, call[].route.flags)
    if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != 1 or call[].dst.cols != words:
        raise Error("ValueError: the caller's arena holds the program's " + String(words) + " host words")
    return call[].dst.data


def select_dst_arena(n: Int, d: Int, k: Int) -> PrepDstArena:
    """The door's arena of one selector transform (`_select_gather_run`, before lane pyout-w4i-L6): X, the k
    column index words, the n x k output at `out`. Past the Int32 bound `out` is -1 (the door's refusal). Pure
    arithmetic."""
    var host = n * d + k + n * k
    if host > _INT32_BOUND:
        return PrepDstArena(0, -1)
    return PrepDstArena(host, n * d + k)
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct SelectMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var variances: List[Float32]
    var support: List[Float32]
    # The kept column indices as float32 index words (the door's `_words`),
    # built once per fitted state.
    var columns: List[Float32]
    var scalars: List[Float64]
    var pvalues: List[Float32]
    # Lane lack-b2: the last get_support answer (SELECT_BLOCK_GET_SUPPORT): the mask bytes or the kept indices,
    # `answer_form` -1 none, 0 the mask, 1 the indices
    var answer_mask: List[UInt8]
    var answer_ids: List[Int64]
    var answer_form: Int

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.variances = List[Float32]()
        self.support = List[Float32]()
        self.columns = List[Float32]()
        self.scalars = List[Float64]()
        self.pvalues = List[Float32]()
        self.answer_mask = List[UInt8]()
        self.answer_ids = List[Int64]()
        self.answer_form = -1

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.variances = List[Float32]()
        self.support = List[Float32]()
        self.columns = List[Float32]()
        self.scalars = List[Float64]()
        self.pvalues = List[Float32]()
        self.answer_mask = List[UInt8]()
        self.answer_ids = List[Int64]()
        self.answer_form = -1


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# SelectMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock). V4: the store became MemberStoreTable[SelectMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 (hand-numbers, 2026-12-08): SelectMemberSlot gained `answer_mask`, `answer_ids`, `answer_form` (lane lack-b2),
# which moved neither (core/shared_slot.mojo THE RULE).
comptime _STORE = MemberStore[SelectMemberSlot, "MojolearnSelectMemberStoreV4", 4, "Select", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[SelectMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear)."""
    var state = SelectMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


def _kind_name(kind: Int) -> String:
    if kind == SELECT_KIND_KBEST:
        return String("SelectKBest")
    if kind == SELECT_KIND_PERCENTILE:
        return String("SelectPercentile")
    if kind == SELECT_KIND_FPR:
        return String("SelectFpr")
    if kind == SELECT_KIND_FDR:
        return String("SelectFdr")
    if kind == SELECT_KIND_FWE:
        return String("SelectFwe")
    if kind == SELECT_KIND_GENERIC:
        return String("GenericUnivariateSelect")
    return String("VarianceThreshold")


def _classif(words: List[Float64]) -> Bool:
    # SelectKBest and the univariate selectors on its body (lane w550-a2): f_classif / chi2 / mutual_info_classif read
    # y as class codes
    return (select_kind_univariate(Int(words[0]))
            and (Int(words[1]) == SELECT_SCORE_F_CLASSIF or Int(words[1]) == SELECT_SCORE_CHI2
                 or Int(words[1]) == SELECT_SCORE_MI_CLASSIF))


def _name(slot: _Slot) -> String:
    return _kind_name(slot[].kind())


from core.member_refusals import member_dense_f32 as _dense


def _gathers(flags: Int) -> Bool:
    """THE RESIDENT ROUTE (lane vdf-scope-neural): the route puts X on the
    device, gathers a fold's rows there (`x_prep_dev_take_rows`) and runs the
    range runner with device scratch: the Prep member's device record rule
    (x_prep/prep_member.mojo `_x_record`). Only there does the kind answer
    MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE (read once per call from the
    route words the caller's UNPACK wrote)."""
    return ((flags & PREP_ROUTE_DEV_PUT) != 0 and (flags & PREP_ROUTE_RANGES) != 0
            and (flags & PREP_ROUTE_TAKE_ROWS) != 0 and (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0)


def _whole(call: _Call, estimator: String) raises:
    # Every column; a row index is the fold's rows of the WHOLE X
    # (x_prep/prep_member.mojo `_whole`: a dense host int32 / int64 vector).
    prep_whole(call, estimator)


def _rows_only(call: _Call, estimator: String) raises:
    # `_whole`'s row index rule when `call.column_index` holds SELECT_COLUMNS_GIVEN's kept columns (not a column
    # selection of X): the same check as x_prep/prep_member.mojo `_whole`, in its words.
    var index = call[].row_index
    if index.rows > 0 and not ((index.dtype == MEMBER_I32 or index.dtype == MEMBER_I64) and index.cols == 1
                               and index.dense_host(index.dtype)):
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member reads a dense host int32 / int64 row index vector")


def _fold_y(call: _Call, n: Int) raises -> List[Int32]:
    """The target words of the fold's rows (`call.row_index` over the whole
    X's target, one 4-byte word a row: int32 class codes or float32 values,
    copied as bytes), bounds-checked, split across the host's workers. The
    label take the naive Bayes members make (core/naive_bayes_member.mojo
    `_fit_views`): n words, once per fit; X itself is taken on the device."""
    var base = call[].y.rows
    var out = List[Int32](length=max(n, 1), fill=Int32(0))
    # a row: its index read and tested twice, the word there copied into the row's own place
    var tasks = host_predict_task_count_work(n, 4 * n)
    var chunk = host_predict_chunk(n, tasks)
    var bad = List[Int](length=tasks, fill=0)
    var flags = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var wide = call[].row_index.dtype == MEMBER_I64
    var source = call[].row_index.data
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
    var into = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr()))

    def task(worker: Int) {imm chunk, imm n, imm base, imm wide, imm source, imm flags, imm words, imm into}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        var out_of_range = 0
        for r in range(begin, end):
            var row = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=source)[unsafe_offset=r]) if wide else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=source)[unsafe_offset=r])
            if row < 0 or row >= base:
                out_of_range = 1
                continue
            into[unsafe_offset=r] = words[unsafe_offset=row]
        flags[unsafe_offset=worker] = out_of_range

    host_parallelize(task, tasks)
    for w in range(tasks):  # driver-loop: over the workers' range flags
        if bad[w] != 0:
            raise Error(admitted_rows_range_refusal(base))
    return out^


def _fixed5(value: Float64) -> String:
    """`format(value, ".5f")` for the door's refusal words (finite values;
    anything else as Mojo writes it)."""
    if value != value or value > 1.0e15 or value < -1.0e15:
        return String(value)
    var negative = value < 0.0
    # contraction census (lane w95-census-d, 2026-12-14; cpc1-0018, 1/0): the product pinned before the + 0.5, so
    # the refusal's digits are the same on every column whatever the compiler fuses (text only, once per refusal).
    var scaled = Int(pinned_mul_f64(-value if negative else value, 100000.0) + 0.5)
    var whole = scaled // 100000
    var fraction = String(scaled % 100000)
    while fraction.byte_length() < 5:  # small-loop(params: at most five pad digits)
        fraction = "0" + fraction
    return ("-" if negative and scaled > 0 else "") + String(whole) + "." + fraction


def _keep_columns(slot: _Slot):
    # The kept column indices as float32 index words, once per fitted state.
    slot[].columns = List[Float32](capacity=slot[].features)
    for j in range(slot[].features):  # driver-loop: over the fitted support mask (feature metadata)
        if slot[].support[j] != 0:
            slot[].columns.append(Float32(j))


def _fit_variance(slot: _Slot, call: _Call) raises:
    """The door's `_variance_fit` over the caller's X: the same layout,
    program and threshold words."""
    var estimator = _name(slot)
    _whole(call, estimator)
    prep_x_rows(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = prep_rows(call)
    var d = call[].x.cols
    var threshold = slot[].words[1]
    var layout = PrepLayout(n * d, slot[].words[3] != 0.0)
    var program = List[Int32]()
    var placed = _variance_program(program, layout, Int(slot[].words[2]), n, d, threshold == 0.0)
    var variance = placed[0]
    var mask = placed[1]
    var limit = placed[2]
    if layout.host + layout.scratch > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    _place_scratch(program, layout.host)
    var flags = call[].route.flags
    var device_scratch = layout.scratch > 0 and (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    var arena = HostZeroArena(max(layout.host + (0 if device_scratch else layout.scratch), 1))
    # The threshold as its binary64 word, two 4-byte words (`_f64_input`).
    var limit_words = List[Float32](length=2, fill=Float32(0))
    MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(limit_words.unsafe_ptr()))[] = bitcast[DType.uint64](threshold)
    var inputs = List[XprepRunInput](capacity=2)
    # X: resident in the caller's scope / the fold taken on the device on a
    # gathering route, else as before (x_prep/prep_member.mojo `_x_record`).
    var held = PrepXHeld()
    inputs.append(prep_x_record(call, 0, n * d, held, False, _gathers(flags)))
    inputs.append(XprepRunInput(limit, 2, Int(limit_words.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    prep_execute(call, arena, layout.host, layout.scratch, 0, 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    _ = limit_words^
    var ap = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    slot[].clear()
    slot[].variances = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].variances.unsafe_ptr(), src=ap.unsafe_offset(variance), count=d)
    slot[].support = List[Float32](length=d, fill=Float32(0))
    var any_kept = False
    for j in range(d):  # driver-loop: over the fitted support mask (feature metadata)
        if ap[unsafe_offset=mask + j] != 0:
            slot[].support[j] = Float32(1)
            any_kept = True
    _ = arena^
    if not any_kept:
        # The state stays unfitted (`clear` above), but keeps this fit's variances and support words for an EXPORT
        # under SELECT_EXPORT_REFUSED (the public door published both before raising); the next fit, import or
        # free clears them.
        # scikit-learn's wording, with its one-sample note. The public adapter rebuilds the threshold's text with
        # Python's own format(threshold, ".5f") (bindings/select_public_door.mojo); `_fixed5` serves the
        # native callers.
        var message = "No feature in X meets the variance threshold " + _fixed5(threshold)
        if n == 1:
            message += " (X contains only one sample)"
        raise Error(message)
    slot[].features = d
    slot[].scalars = [Float64(d)]
    _keep_columns(slot)
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_select(slot, call)


def _fit_kbest(slot: _Slot, call: _Call) raises:
    """The door's `_select_fit` for the four typed score functions: the score
    program with the top-k stages in it, then the chi2 refusal and the
    k-range refusal in the door's words."""
    var estimator = _name(slot)
    _whole(call, estimator)
    prep_x_rows(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = prep_rows(call)
    var d = call[].x.cols
    var score = Int(slot[].words[1])
    var classif = _classif(slot[].words)
    # (lane w1143) y in a hand-off slot beside X in one, class codes or numbers: the programs read it there (`_run_with_y`)
    var y_there = member_is_handoff(call[].y) and member_is_handoff(call[].x) and call[].y.dtype == (
        MEMBER_I32 if classif else MEMBER_F32)
    if (not y_there and not call[].y.dense_host(MEMBER_I32 if classif else MEMBER_F32)) or call[].y.cols != 1:
        raise Error("TypeError: a " + estimator + " member reads y as one dense host "
                    + ("int32 class-code" if classif else "float32") + " column")
    # SELECT_Y_OF_ROWS: y is the fold's own targets (one per indexed row), else the whole X's.
    var y_of_rows = (call[].flags & SELECT_Y_OF_ROWS) != 0
    if call[].y.rows != (n if y_of_rows else call[].x.rows):
        raise Error("ValueError: mojolearn: X and y have different numbers of rows")
    # Under a row index y is the whole X's target: the fold's words, once.
    var fold_y = List[Int32]()
    var y_at = call[].y.data
    if call[].row_index.rows > 0 and not y_of_rows:
        fold_y = _fold_y(call, n)
        y_at = Int(fold_y.unsafe_ptr())
    var scoped = _gathers(call[].route.flags)
    if classif and call[].classes < 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member with a classification score needs the class count (mojolearn_member_fit's classes)")
    var k = _k_of(slot[].words)
    var keep_all = slot[].words[5] != 0.0
    var mode = _mode(slot[].words)
    # (lane w550-a2a: GenericUnivariateSelect's param='all' under a mode other than 'k_best', and a non-integer k_best
    # param, fit as scikit-learn's do and raise where the mask is read: `_late_refusal`)
    # The door's order (`prep_encode_native_door` SelectKBest fit): the scores
    # run first, then chi2's non-negative check, then the k range refusal.
    # (lane w550-a2: only the top-k rule has a k range; the other modes' parameters are their schema rows' ranges)
    var k_ok = mode != SELECT_MODE_K_BEST or keep_all or (0 <= k and k <= d)
    if (call[].flags & SELECT_SCORES_IN_ARENA) != 0 and call[].fit_output != 0:
        raise Error("mojolearn: internal error (please report it): SELECT_SCORES_IN_ARENA takes call.dst as the scoring arena (no fit_output)")
    if score == SELECT_SCORE_MI_CLASSIF or score == SELECT_SCORE_MI_REGRESSION:
        _fit_kbest_mi(slot, call, n, d, k, keep_all, k_ok, y_at, scoped)
        _ = len(fold_y)  # the fold's target words live past the runs
        return
    # SELECT_PROGRAM_GIVEN (wave 7b PREP-IMG): the caller's one build, else built here as before.
    var given = _kbest_given(call, n, d)
    if given != 0:
        var built = _BuiltP(unsafe_from_address=given)
        _kbest_scores_run(slot, call, built[].prog, built[].staged, d, score, k, keep_all, k_ok, y_at, scoped)
    else:
        var prog = EncProgram(slot[].words[4] != 0.0)
        var plan = _kbest_stage(prog, n, d, slot[].words, call[].classes, List[Int]())
        _kbest_scores_run(slot, call, prog, plan, d, score, k, keep_all, k_ok, y_at, scoped)
    _ = len(fold_y)  # the fold's target words live past the run


def _run_with_y(call: _Call, mut prog: EncProgram, seconds: List[Int], scoped: Bool, at: Int = 0) raises -> HostZeroArena:
    """A scoring program's run (`_enc_run`), whose owner 1, the first of `seconds`, is the fit's y: the slot it lies in when it
    is one (lane w1143). One compare a run."""
    if member_is_handoff(call[].y):
        return prep_enc_run_gathered(call, prog, seconds, 0, scoped, at, 1, MemberMatrix())
    return prep_enc_run(call, prog, seconds, 0, scoped, at)


def _kbest_scores_run(slot: _Slot, call: _Call, mut prog: EncProgram, plan: KbestStaged, d: Int, score: Int, k: Int,
    keep_all: Bool, k_ok: Bool, y_at: Int, scoped: Bool) raises:
    """`_fit_kbest` after its build (moved unchanged, wave 7b PREP-IMG, so that a given program runs the same way):
    the scoring run, chi2's refusal, the kept words, the k range refusal, the support."""
    var score_at = plan.scores
    var mo = plan.mask
    var at = _kbest_arena_at(call, prog)
    var seconds: List[Int] = [y_at]
    var arena = _run_with_y(call, prog, seconds, scoped, at)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var ap = _F32P(unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    if at != 0:
        call[].value = Float64(score_at)
        call[].out_cols = plan.pvalues
    if score == SELECT_SCORE_CHI2 and ap[unsafe_offset=plan.extra] != 0:
        # the device's count of negative column minima (one word)
        raise Error("ValueError: mojolearn: Input X must be non-negative.")
    if at != 0 and _score_fn(slot[].words):
        # A public score function's run (audit lane A6g, class A): its caller takes the scores and p-values from its
        # own arena (the door's `_take1`) and frees this state at once, so nothing is kept (no per-call copy of the
        # d scores, the d p-values, the support and the kept columns into a state nobody reads).
        _ = arena^
        return
    slot[].clear()
    slot[].variances = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].variances.unsafe_ptr(), src=ap.unsafe_offset(score_at), count=d)
    if score != SELECT_SCORE_R_REGRESSION:
        slot[].pvalues = List[Float32](length=d, fill=Float32(0))
        unsafe_memcpy(dest=slot[].pvalues.unsafe_ptr(), src=ap.unsafe_offset(plan.pvalues), count=d)
    if not k_ok:
        # After the scores are kept (the state stays unfitted): the door published scores_ / pvalues_ before this
        # refusal; SELECT_EXPORT_REFUSED reads them.
        raise Error("ValueError: mojolearn: k should be 0 <= k <= n_features = " + String(d) + "; got " + String(k))
    _kbest_support(slot, ap, mo, d, keep_all)
    _ = arena^
    slot[].features = d
    slot[].scalars = [Float64(d)]
    _keep_columns(slot)
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_select(slot, call)


def _late_refusal(slot: _Slot) -> String:
    """scikit-learn's words where a p-value mode reads p-values its score function did not return (lane w550-a2a;
    `_BaseFilter.fit` keeps pvalues_ None, then SelectFpr's mask `self.pvalues_ < self.alpha` and SelectFdr's / SelectFwe's
    `len(self.pvalues_)` raise at transform, inverse_transform or get_support; GenericUnivariateSelect hands its
    pvalues_ to the mode's selector): decided from the state itself (its kind, its mode word and its kept p-values),
    so a saved and loaded state answers the same. Empty: none. A few compares, once per call."""
    if not select_kind_univariate(slot[].kind()) or Int(slot[].words[0]) == SELECT_KIND_KBEST:
        return String("")
    var mode = _mode(slot[].words)
    # GenericUnivariateSelect's param handed to its mode's selector (`_make_selector`): 'all' (word 5) is a number only
    # to SelectKBest, and k_best slices an index array by it; scikit-learn's fit takes both, its mask's read raises
    var generic_all = Int(slot[].words[0]) == SELECT_KIND_GENERIC and slot[].words[5] != 0.0
    if Int(slot[].words[0]) == SELECT_KIND_GENERIC and mode == SELECT_MODE_K_BEST:
        if not generic_all and slot[].words[_W_PARAM] != Float64(Int(slot[].words[_W_PARAM])):
            return String("TypeError: slice indices must be integers or None or have an __index__ method")
        return String("")
    if generic_all and mode == SELECT_MODE_PERCENTILE:
        return String("TypeError: unsupported operand type(s) for -: 'int' and 'str'")  # np.percentile(s, 100 - 'all')
    if mode != SELECT_MODE_FPR and mode != SELECT_MODE_FDR and mode != SELECT_MODE_FWE:
        return String("")
    if len(slot[].pvalues) > 0 and len(slot[].pvalues) == len(slot[].variances):  # the d scores' p-values kept
        if not generic_all:
            return String("")
        if mode == SELECT_MODE_FPR:  # pvalues_ < 'all'
            return String("TypeError: ufunc 'less' did not contain a loop with signature matching types (<class "
                          + "'numpy.dtypes.Float64DType'>, <class 'numpy.dtypes.StrDType'>) -> None")
        if mode == SELECT_MODE_FDR:  # float(self.alpha)
            return String("ValueError: could not convert string to float: 'all'")
        return String("TypeError: unsupported operand type(s) for /: 'str' and 'int'")  # self.alpha / len(pvalues_)
    if mode == SELECT_MODE_FPR:
        if generic_all:
            return String("TypeError: '<' not supported between instances of 'NoneType' and 'str'")
        return String("TypeError: '<' not supported between instances of 'NoneType' and 'float'")
    return String("TypeError: object of type 'NoneType' has no len()")


def _kbest_support(slot: _Slot, ap: _F32P, mo: Int, d: Int, keep_all: Bool) raises:
    """The fitted support of a univariate state, after its scores (and p-values) are kept (lane w550-a2, ONE BODY):
    the top-k rule reads the device's top-k mask at `mo` (SelectKBest's, as before; every column for 'all'); every
    other mode its rule over the kept scores / p-values (x_prep/select_rule.mojo `select_univariate_support`, scikit-
    learn's `_get_support_mask`; its refusal of absent p-values leaves the state unfitted with its scores kept, as the
    k range refusal does). Once per fit, over the d features."""
    var mode = _mode(slot[].words)
    if mode != SELECT_MODE_K_BEST:
        if _late_refusal(slot).byte_length() > 0:
            # a p-value mode over a score function that returns none (mutual_info_*, r_regression): scikit-learn's
            # fit succeeds and its mask's read raises (`_late_refusal`); every column stands in until then
            slot[].support = List[Float32](length=d, fill=Float32(1))
            return
        slot[].support = select_univariate_support(mode, slot[].words[_W_PARAM], slot[].variances, slot[].pvalues, d)
        return
    slot[].support = List[Float32](length=d, fill=Float32(1))
    if not keep_all:
        for j in range(d):  # driver-loop: the device's top-k mask (feature metadata)
            slot[].support[j] = Float32(1) if ap[unsafe_offset=mo + j] != 0 else Float32(0)


def _fit_kbest_mi(slot: _Slot, call: _Call, n: Int, d: Int, k: Int, keep_all: Bool, k_ok: Bool, y_at: Int,
    scoped: Bool) raises:
    """mutual_info_classif / mutual_info_regression: `prep_mutual_info_call`
    as `_select_fit` calls it (dense X, discrete_features 'auto': every
    column continuous; n_neighbors 3; random_state None: seed 0), in its
    order: the neighbour and shape checks, a discrete target's class counts
    (one program) and their check, then the one scoring program with the
    top-k stages on its float32 scores; then the door's k range refusal."""
    var discrete_target = Int(slot[].words[1]) == SELECT_SCORE_MI_CLASSIF
    # The public function (lane L6g): its words carry n_neighbors and one discrete word per column of X.
    var mi_words = len(slot[].words) > SELECT_MI_FUNCTION_HEAD
    if mi_words and len(slot[].words) != SELECT_MI_FUNCTION_HEAD + d:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a mutual_info member takes one discrete word per column of X")
    var discrete = 0
    if mi_words:
        for j in range(d):  # driver-loop: over the column kinds (feature count)
            if slot[].words[SELECT_MI_FUNCTION_HEAD + j] != 0.0:
                discrete += 1
    mi_check_shape(n, d)
    mi_check_neighbors(Int(slot[].words[9]) if mi_words else _MI_NEIGHBORS, discrete_target, n, d - discrete)
    var r3 = slot[].words[4] != 0.0
    var counts = List[Int]()
    if discrete_target:
        var classes = call[].classes
        var pc = EncProgram(r3)
        var tot = mi_class_count_stage(pc, 1, n, n, classes)
        var counted = _run_with_y(call, pc, [y_at], scoped)
        counts = mi_int_words(Int(counted.unsafe_ptr()), tot, classes)
        _ = counted^  # the arena lives through the reads above
        _ = len(pc.consts_f)
        mi_class_check(counts, discrete < d)  # the door's `len(cont) > 0`
    if discrete > 0:
        _fit_mi_discrete(slot, call, n, d, counts^, y_at, scoped)
        return
    # SELECT_PROGRAM_GIVEN (wave 7b PREP-IMG): the caller's one build (a discrete target's counts written into its
    # count words), else built here with the counts as before.
    var given = _kbest_given(call, n, d)
    if given != 0:
        var built = _BuiltP(unsafe_from_address=given)
        if discrete_target:
            _kbest_counts_into(built[].prog, counts)
        _kbest_mi_run(slot, call, built[].prog, built[].staged, d, k, keep_all, k_ok, y_at, scoped, mi_words)
        return
    var prog = EncProgram(r3)
    var staged = _kbest_stage(prog, n, d, slot[].words, call[].classes, counts^)
    _kbest_mi_run(slot, call, prog, staged, d, k, keep_all, k_ok, y_at, scoped, mi_words)


def _kbest_mi_run(slot: _Slot, call: _Call, mut prog: EncProgram, staged: KbestStaged, d: Int, k: Int, keep_all: Bool,
    k_ok: Bool, y_at: Int, scoped: Bool, mi_words: Bool) raises:
    """`_fit_kbest_mi` after its build (moved unchanged, wave 7b PREP-IMG, so that a given program runs the same
    way): the scoring run, the kept scores, the k range refusal, the support."""
    var mo = staged.mask
    var at = _kbest_arena_at(call, prog)
    var seconds: List[Int] = [y_at]
    var arena = _run_with_y(call, prog, seconds, scoped, at)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var ap = _F32P(unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    if at != 0:
        call[].value = Float64(staged.scores)
        call[].out_cols = -1
        if mi_words:
            # The public mutual_info_* (audit lane A6g, class A): its caller takes the scores from its own arena and
            # frees this state at once: nothing is kept (no per-call copy into a state nobody reads).
            _ = arena^
            return
    slot[].clear()
    slot[].variances = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].variances.unsafe_ptr(), src=ap.unsafe_offset(staged.scores), count=d)
    if not k_ok:
        # After the scores are kept (the state stays unfitted): the door published scores_ (and pvalues_ None)
        # before this refusal; SELECT_EXPORT_REFUSED reads them.
        raise Error("ValueError: mojolearn: k should be 0 <= k <= n_features = " + String(d) + "; got " + String(k))
    _kbest_support(slot, ap, mo, d, keep_all)  # lane w550-a2: the mode's rule (no p-values: the p-value modes refuse)
    _ = arena^
    slot[].features = d
    slot[].scalars = [Float64(d)]
    _keep_columns(slot)
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_select(slot, call)


def _fit_mi_discrete(slot: _Slot, call: _Call, n: Int, d: Int, var counts: List[Int], y_at: Int,
    scoped: Bool) raises:
    """The public mutual_info_* with discrete columns (lane L6g, pyout-w6-FW): the encode owner's
    `prep_mutual_info_call` after its class counts (bindings/prep_mutual_info_native_door.mojo :187-215 at
    7ecb14b958), MOVED: the continuous block gathered from X (one program, when a column is continuous), the
    discrete block gathered (one program), its categories fitted (the door's `_cat_fit`: the packed route where the
    image has it, then its fallback; `cat_auto_held` / `cat_auto_state`, the door's `_cat_fit_pack` and
    `_category_build` over the same words), a continuous target's discrete-column refusal, the scoring program
    (`mi_stage`, the same request: owners renumbered, each record the same words) and its scores scattered to their
    columns (`mi_scatter`) into the state's SCORES block. X is owner 0, y owner 1; the gathered blocks, the category
    block and its size words are the next owners. Each block is one run's host words, read in place by the next run
    (the door copied each into an Array first: the same words).
    Audit lane A6g (class A): under SELECT_SCORES_IN_ARENA `call.dst` is the caller's 1 x d float32 result (the
    scoring arena's size is known only after the category fit, so it is not the arena here): the scores are
    scattered straight into it, as the door scattered them into its fresh Array, and no state is kept (the caller
    frees it at once); without the flag they go to the state's SCORES block as before."""
    var into = 0
    if (call[].flags & SELECT_SCORES_IN_ARENA) != 0:
        if not call[].dst.dense_host(MEMBER_F32) or call[].dst.rows != 1 or call[].dst.cols != d:
            raise Error("ValueError: the caller's result holds the " + String(d) + " scores")
        into = call[].dst.data
    var mask = List[Bool](capacity=d)
    for j in range(d):  # driver-loop: over the column kinds (feature count)
        mask.append(slot[].words[SELECT_MI_FUNCTION_HEAD + j] != 0.0)
    var columns = mi_columns(mask)
    var cont = columns[0].copy()
    var disc = columns[1].copy()
    var dd = len(disc)
    var discrete_target = Int(slot[].words[1]) == SELECT_SCORE_MI_CLASSIF
    var r3 = slot[].words[4] != 0.0
    var stats_blocked = (len(cont) > 0 or not discrete_target) and (Int(slot[].words[3]) & _IDN_STATS_BLOCKED) != 0
    # the door's `_mi_gather(values, cont)` (when a column is continuous), then `_mi_gather(values, disc)`
    var cont_run = Optional[HostZeroArena](None)
    var cont_at = 0
    if len(cont) > 0:
        var gc = EncProgram(r3)
        var at = mi_gather_stage(gc, 0, n, d, cont)
        cont_run = Optional[HostZeroArena](prep_enc_run(call, gc, List[Int](), 0, scoped))
        _ = len(gc.consts_f)  # the program's own input words live past the run
        cont_at = Int(cont_run.value().unsafe_ptr()) + 4 * at
    var gd = EncProgram(r3)
    var disc_offset = mi_gather_stage(gd, 0, n, d, disc)
    var disc_run = prep_enc_run(call, gd, List[Int](), 0, scoped)
    _ = len(gd.consts_f)
    var xd_at = Int(disc_run.unsafe_ptr()) + 4 * disc_offset
    # the door's `_fit_categories(xd)`: `_cat_fit`'s route order over the discrete block (owner 1 here)
    var packed = Int(slot[].words[11]) - 1
    var fallback = Int(slot[].words[12])
    var held: List[Int] = [xd_at]
    var cprog = EncProgram(r3)
    var cplan = cat_fit_stage(cprog, CatFit(n, dd, 1, -1, packed if packed >= 0 else fallback))
    var cats_run = prep_enc_run(call, cprog, held, 0, scoped)
    _ = len(cprog.consts_f)
    if packed >= 0 and not cat_auto_held(Int(cats_run.unsafe_ptr()), cplan, dd):
        var again = EncProgram(r3)
        cplan = cat_fit_stage(again, CatFit(n, dd, 1, -1, fallback))
        cats_run = prep_enc_run(call, again, held, 0, scoped)
        _ = len(again.consts_f)
    var state = cat_auto_state(Int(cats_run.unsafe_ptr()), cplan, n, dd)
    _ = cats_run^  # the category words were read into `state` above
    var kx = state.sizes.copy()
    if not discrete_target:
        mi_discrete_check(kx, disc, n)
    # `_category_build`'s size words (max(dd, 1) float32 words)
    var sizes = List[Float32](length=max(dd, 1), fill=Float32(0))
    for j in range(dd):  # driver-loop: over the per-column category counts (discrete feature count)
        sizes[j] = Float32(kx[j])
    var seconds: List[Int] = [y_at]
    var x_owner = -1
    if len(cont) > 0:
        seconds.append(cont_at)
        x_owner = len(seconds)
    seconds.append(xd_at)
    var xd_owner = len(seconds)
    seconds.append(Int(state.block.unsafe_ptr()))
    var block_owner = len(seconds)
    seconds.append(Int(sizes.unsafe_ptr()))
    var sizes_owner = len(seconds)
    var prog = EncProgram(r3)
    var staged = mi_stage(prog, MiProgram(n, Int(slot[].words[9]), Int(slot[].words[10]), discrete_target,
        slot[].words[6] != 0.0, stats_blocked, cont.copy(), disc.copy(), x_owner, 1, n, counts^, xd_owner,
        CatBlock(block_owner, len(state.block), state.kmax, sizes_owner, max(dd, 1)), kx^))
    var arena = _run_with_y(call, prog, seconds, scoped)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    # Every buffer the runs above read lives to here (Mojo frees a local at its last named use).
    _ = len(state.block)
    _ = len(sizes)
    _ = disc_run^
    if cont_run:
        _ = cont_run.value().unsafe_ptr()
    if into != 0:
        # the door's `mi_scatter` into its result Array (audit lane A6g): the caller's words, nothing kept
        mi_scatter(Int(arena.unsafe_ptr()), staged, cont, disc, into)
        _ = arena^
        return
    slot[].clear()
    slot[].variances = List[Float32](length=d, fill=Float32(0))
    mi_scatter(Int(arena.unsafe_ptr()), staged, cont, disc, Int(slot[].variances.unsafe_ptr()))
    _ = arena^
    slot[].support = List[Float32](length=d, fill=Float32(1))
    slot[].features = d
    slot[].scalars = [Float64(d)]
    _keep_columns(slot)
    slot[].fitted = True


def _transform_select(slot: _Slot, call: _Call) raises:
    """The door's `_select_gather_run`: one gather_cols stage of the kept
    columns. Lane pyout-w4i-L6: under SELECT_COLUMNS_GIVEN the kept columns
    are the caller's current ones (each a column of X); under
    MEMBER_DST_ARENA the run is in the caller's arena (the door's layout,
    `select_dst_arena`; the output stays there, no copy)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("RuntimeError: mojolearn: this " + estimator + " instance is not fitted yet")
    var late = _late_refusal(slot)  # lane w550-a2a: a p-value mode without p-values raises here, as scikit-learn's
    if late.byte_length() > 0:
        raise Error(late^)
    var given = (call[].flags & SELECT_COLUMNS_GIVEN) != 0
    if given:
        _rows_only(call, estimator)
    else:
        _whole(call, estimator)
    prep_x_rows(call, estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    if len(slot[].columns) == 0 and not given:
        # lane w696: NO KEPT COLUMN (a univariate selector may keep none: SelectPercentile whose percentile keeps no tie,
        # an alpha no p-value passes, SelectKBest(k=0)): scikit-learn's SelectorMixin.transform warns and answers
        # X.shape[0] x 0, which the core sized from `_outputs` (MEMBER_COLS_ZERO_WIDTH): nothing to write. One compare
        # per call (the width check moved above the output buffer's, whose words a zero-width output never reads)
        return
    prep_dst_rows(call, estimator)
    var n = prep_rows(call)
    var k = len(slot[].columns)
    var columns_at = Int(slot[].columns.unsafe_ptr())
    if given:
        # The caller's float32 index words, read in place (no copy): each checked to be a column of X (the door's
        # gather read outside X's row otherwise), a read of k metadata words beside the n x k gather.
        var view = call[].column_index
        if not view.dense_host(MEMBER_F32):
            raise Error("mojolearn: internal error (please report it): SELECT_COLUMNS_GIVEN reads the kept columns as dense host float32 index words")
        k = view.rows * view.cols
        columns_at = view.data
        var words = _F32P(unsafe_from_address=columns_at)
        for i in range(k):  # driver-loop: over the kept columns (feature metadata)
            var j = words[unsafe_offset=i]
            if not (j >= 0 and j < Float32(d)):
                raise Error("ValueError: mojolearn: a kept column index is out of range for X's " + String(d) + " features")
    var layout = select_dst_arena(n, d, k)
    var in_arena = (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0
    if in_arena:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
    elif call[].dst.rows != n or call[].dst.cols != k:
        raise Error("ValueError: the output buffer holds one value per kept column of each row")
    if n * k == 0:
        return  # SelectKBest(k=0): no column is kept
    var ko = n * d
    var out = ko + k
    var host = out + n * k
    if host > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    var program = List[Int32]()
    _stage(program, OP_GATHER_COLS, n * k, 0, n, d, ko, k, out)
    var inputs = List[XprepRunInput](capacity=2)
    var held = PrepXHeld()
    inputs.append(prep_x_record(call, 0, n * d, held, False, _gathers(call[].route.flags)))
    inputs.append(XprepRunInput(ko, k, columns_at, -1, False, 0, False, 0, 0, 0))
    if in_arena:
        prep_execute_at(call, call[].dst.data, host, 0, 0, 0, program, inputs, List[Int]())
        _ = held^  # the fold words X's record addresses live past the run
        return
    var arena = HostZeroArena(max(host, 1))
    var stays = prep_kept_in_slot(call, inputs, out, n * k)
    prep_execute(call, arena, host, 0, 0, 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    if not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=n * k)
    _ = arena^


def _inverse_select(slot: _Slot, call: _Call) raises:
    """inverse_transform of SelectKBest and VarianceThreshold (lane w520-s5; scikit-learn's
    `SelectorMixin.inverse_transform`): X (n x k, the kept columns) back to the fitted width d, each kept column in its
    place and every removed column zero. Three x_prep stages on the transport, as the transform's gather: the zero column
    (`fill_unit`, op 24), [X | 0]
    (`hcat_unit`, op 140) then the gather of d columns
    (`gather_cols_unit`, op 61) whose index word is the column's place among the kept ones, or k (the zero column).
    Bit for bit (copies only): the same words on every column.
    CARE: once per call: the d index words (one pass over the fitted support, outside the element loop), three one-word
    inputs, one program run; the element loops are the stages'."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using inverse_transform.")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    if call[].x.cols == 0 and prep_rows(call) > 0:  # (check_array counts the samples first; RFE's branch has this test)
        # lane w696b: an X of no column (what a selector that kept none transforms to) is refused by scikit-learn's
        # check_array before its width is compared (feature_selection/_base.py inverse_transform); it answered zeros
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(prep_rows(call)) + ", 0)) while a "
                    + "minimum of 1 is required.")
    _dense(call[].dst, "the output buffer", estimator)
    var n = prep_rows(call)
    var d = slot[].features
    var k = len(slot[].columns)
    if call[].x.cols != k:
        raise Error("ValueError: X has a different shape than during fitting.")
    if call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds one value per fitted feature of each row")
    if n * d == 0:
        return
    var keep = List[Float32](length=d, fill=Float32(k))
    for i in range(k):  # driver-loop: over the kept columns (feature metadata, once per call)
        keep[Int(slot[].columns[i])] = Float32(i)
    # lane w520-s5a: the zero column is made by a stage (`fill_unit`, op 24, reading one NaN word for every row so each
    # takes STAT, 0.0), not an n-word host list filled and copied per call (a host loop over the rows)
    var nan_word: List[Float32] = [bitcast[DType.float32](UInt32(0x7FC00000))]
    var zero_word: List[Float32] = [Float32(0)]
    var nan_at = n * k
    var stat_at = nan_at + 1
    var kz_at = stat_at + 1
    var z = kz_at + 1
    var x1 = z + n
    var width = k + 1
    var ko = x1 + n * width
    var out = ko + d
    var host = out + n * d
    if host > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    var program = List[Int32]()
    var inputs = List[XprepRunInput](capacity=5)
    var held = PrepXHeld()
    # fill_unit q = [X, n, d, STAT, OUT, KEEP, dout]: X the one NaN word read with stride 0, one output column of zeros
    _stage(program, _OP_FILL, n, nan_at, n, 0, stat_at, z, kz_at, 1)
    # (k >= 1 here: an X of no column is refused above)
    _stage(program, _OP_HCAT, n * width, 0, k, z, 1, x1)
    inputs.append(prep_x_record(call, 0, n * k, held, False, _gathers(call[].route.flags)))
    _stage(program, OP_GATHER_COLS, n * d, x1, n, width, ko, d, out)
    inputs.append(XprepRunInput(nan_at, 1, Int(nan_word.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(stat_at, 1, Int(zero_word.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(kz_at, 1, Int(zero_word.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(ko, d, Int(keep.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var arena = HostZeroArena(max(host, 1))
    prep_execute(call, arena, host, 0, 0, 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    _ = len(nan_word)  # read by the run through their addresses
    _ = len(zero_word)
    _ = len(keep)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
        src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=n * d)
    _ = arena^


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    var block = call[].block
    if not slot[].fitted:
        # SELECT_EXPORT_REFUSED: the refused fit's variances / scores, support and p-value words (see the flag),
        # by name only.
        var refused = ((call[].flags & SELECT_EXPORT_REFUSED) != 0 and len(slot[].variances) > 0
                       and (block == SELECT_BLOCK_VARIANCES or block == SELECT_BLOCK_SUPPORT
                            or block == SELECT_BLOCK_PVALUES))
        if not refused:
            raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var count = 4 if select_kind_univariate(slot[].kind()) else 3  # lane w550-a2: every univariate kind has p-values
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else SELECT_BLOCK_VARIANCES + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == SELECT_BLOCK_VARIANCES:
        call[].dst = MemberMatrix(Int(slot[].variances.unsafe_ptr()), 1, len(slot[].variances))
    elif block == SELECT_BLOCK_SUPPORT:
        call[].dst = MemberMatrix(Int(slot[].support.unsafe_ptr()), 1, len(slot[].support))
    elif block == SELECT_BLOCK_PVALUES and count == 4:
        call[].dst = MemberMatrix(Int(slot[].pvalues.unsafe_ptr()), 1, len(slot[].pvalues))
    elif block == SELECT_BLOCK_GET_SUPPORT and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane lack-b2: the last get_support answer (by name only; -1: none asked yet)
        if slot[].answer_form == 0:
            call[].dst = MemberMatrix(Int(slot[].answer_mask.unsafe_ptr()), 1, len(slot[].answer_mask), MEMBER_U8)
        elif slot[].answer_form == 1:
            call[].dst = MemberMatrix(Int(slot[].answer_ids.unsafe_ptr()), 1, len(slot[].answer_ids), MEMBER_I64)
        else:
            call[].block = -1
            return
        call[].dst.steps = -1  # Both support and indices are vectors in a member-ranked result.
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    if block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is one host float64 word")
        slot[].scalars = [MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)[]]
    elif (block == SELECT_BLOCK_VARIANCES or block == SELECT_BLOCK_SUPPORT
            or (block == SELECT_BLOCK_PVALUES and select_kind_univariate(slot[].kind()))):
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=Float32(0))
        if size > 0:
            _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=size)
        if block == SELECT_BLOCK_VARIANCES:
            slot[].variances = words^
        elif block == SELECT_BLOCK_SUPPORT:
            slot[].support = words^
        else:
            slot[].pvalues = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var d = Int(slot[].scalars[0])
    if (d < 1 or len(slot[].support) != d or (len(slot[].variances) != 0 and len(slot[].variances) != d)
            or (len(slot[].pvalues) != 0 and len(slot[].pvalues) != d)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its support mask, one word per feature")
    slot[].features = d
    _keep_columns(slot)
    # (a univariate selector may keep no column: SelectKBest(k=0), SelectPercentile(percentile=0), an alpha no p-value
    # passes; lane w550-a2)
    if len(slot[].columns) == 0 and not select_kind_univariate(slot[].kind()):
        raise Error("ValueError: mojolearn: no features were selected")
    slot[].fitted = True


def _get_support(slot: _Slot, call: _Call) raises:
    """get_support(indices=False) (SELECT_QUERY_SUPPORT's note): scikit-learn's SelectorMixin over the fitted support
    mask (`_get_support_mask`, its NotFittedError first); the answer kept as export block SELECT_BLOCK_GET_SUPPORT.
    Once per call: one pass over the features (metadata, serial by nature)."""
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if query != SELECT_QUERY_SUPPORT:
        member_unsupported(_name(slot), MEMBER_OP_PREDICT)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    var indices = False
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].param_count >= 1 and call[].params:
        indices = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0] != 0.0
    var d = slot[].features
    if indices:
        slot[].answer_ids = List[Int64](capacity=len(slot[].columns))
        for j in range(d):  # driver-loop: over the fitted support mask (feature metadata)
            if slot[].support[j] != 0:
                slot[].answer_ids.append(Int64(j))
        slot[].answer_form = 1
    else:
        slot[].answer_mask = List[UInt8](length=d, fill=UInt8(0))
        for j in range(d):  # driver-loop: over the fitted support mask (feature metadata)
            if slot[].support[j] != 0:
                slot[].answer_mask[j] = UInt8(1)
        slot[].answer_form = 0


def _outputs(call: _Call) raises:
    """`call.out_cols` of transform: the kept column count, known after the fit."""
    call[].classes = 0
    # Every transform / inverse_transform of the family writes float32.
    call[].out_dtype = MEMBER_F32
    var kind = SELECT_KIND_VARIANCE
    var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    if call[].state == 0 and call[].param_count >= 1 and call[].params:
        kind = Int(source[unsafe_offset=0])
    if call[].flags != MEMBER_OP_TRANSFORM and call[].flags != MEMBER_OP_INVERSE_TRANSFORM:
        member_unsupported(_kind_name(kind), call[].flags)
    if call[].state == 0:
        if kind == SELECT_KIND_KBEST and call[].param_count == SELECT_KBEST_PARAM_COUNT:
            # k columns ('all': X's width), as a state fitted on such X keeps.
            var k = Int(source[unsafe_offset=2])
            var every = source[unsafe_offset=5] != 0.0
            if every or (0 <= k and k <= call[].x.cols):
                # (lane w696c: k=0 is a size, ZERO COLUMNS; fit_transform's sizing before the fit said 0, "not sized")
                call[].out_cols = call[].x.cols if every else (k if k > 0 else MEMBER_COLS_ZERO_WIDTH)
                return
        # lane w696: "known after its fit" is the phrase core/member_present_entry.mojo `_WIDTH_AFTER_FIT` reads to size
        # fit_transform after the fit ("chosen by its fit" refused SelectPercentile / GenericUnivariateSelect's)
        raise Error("NotFittedError: a " + _kind_name(kind) + " member's output width (its kept columns) is known after "
                    + "its fit")
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (its output width is known after its fit)")
    # lane w520-s5: inverse_transform answers the fitted width (SelectorMixin.inverse_transform)
    call[].out_cols = slot[].features if call[].flags == MEMBER_OP_INVERSE_TRANSFORM else len(slot[].columns)
    if call[].out_cols == 0:
        # lane w696: a fit that kept no column answers scikit-learn's X.shape[0] x 0 (ZERO COLUMNS, as
        # x_prep/prep_member.mojo's MissingIndicator): 0 is the core's "not sized" (core/member_host_door.mojo), so the
        # transform after a SelectPercentile / GenericUnivariateSelect fit that kept nothing was refused "does not size"
        call[].out_cols = MEMBER_COLS_ZERO_WIDTH


def _select_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var mask = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_INVERSE_TRANSFORM
        # THE RESIDENT ROUTE (`_gathers`): the fold's rows of the whole X
        # taken on the device, a pinned X kept in the caller's scope.
        if _gathers(call[].route.flags):
            mask |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            # THE DEVICE HAND-OFF (x_prep/prep_member.mojo `_x_rows`): the same route's words
            mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
        # THE SERIAL MODE THAT RELEASES AS THE DOOR DOES (core/member_abi.mojo MEMBER_GIL_FREE; lane pyout-w4i-L6,
        # the public VarianceThreshold and the selectors' transforms run this member): (1) no operation of the family
        # touches CPython; (2) its RUN calls are the transport (`prep_execute` / `prep_execute_at` / `prep_enc_run`)
        # the doors' `xprep_run_caps` / `EncProg.run_caps` ran inside their GIL release, over programs built from
        # local words; (3) the slot store has its own lock (`_mint` / `_STORE.lookup`).
        # MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the transport's tables are published
        # once, the x_prep stores are core DeviceStores, the arena cache and this store have their locks, the
        # context is used under the device-work lock; no nested estimator runs here (RFE / SelectFromModel's rounds
        # are x_prep/prep_select_run.mojo's function, not this member). So its C calls take no process lock.
        mask |= MEMBER_GIL_FREE
        if call[].state == 0:
            return mask | MEMBER_CAN_CLASSIFIER  # the family's union
        # Kind-exact: f_classif / chi2 read y as class codes.
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if _classif(held[].words):
            mask |= MEMBER_CAN_CLASSIFIER
        if select_kind_univariate(held[].kind()) and (mask & MEMBER_DEVICE_X_FIT) != 0:
            mask |= MEMBER_DEVICE_Y_FIT  # (lane w1143: the score programs' second input, `_run_with_y`)
        return mask
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Select member takes its parameter words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if source[unsafe_offset=0] == Float64(SELECT_KIND_VARIANCE):
            if call[].param_count != SELECT_VARIANCE_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a VarianceThreshold member takes four parameters")
        elif source[unsafe_offset=0] == Float64(SELECT_KIND_KBEST):
            if (call[].param_count != SELECT_KBEST_PARAM_COUNT and call[].param_count != SELECT_KBEST_SCORE_COUNT
                    and not (call[].param_count > SELECT_MI_FUNCTION_HEAD
                             and (source[unsafe_offset=1] == Float64(SELECT_SCORE_MI_CLASSIF)
                                  or source[unsafe_offset=1] == Float64(SELECT_SCORE_MI_REGRESSION)))):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SelectKBest member takes seven parameters (nine: a score function's; "
                            + "thirteen and a word per column: mutual_info's)")
            if source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > 5.0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown SelectKBest score_func code")
        elif select_kind_univariate(Int(source[unsafe_offset=0])) and source[unsafe_offset=0] == Float64(Int(source[unsafe_offset=0])):
            # lane w550-a2: SelectPercentile, SelectFpr, SelectFdr, SelectFwe, GenericUnivariateSelect (module note)
            var kind = Int(source[unsafe_offset=0])
            if call[].param_count != SELECT_UNIVARIATE_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes nine parameters")
            if source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > 5.0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown " + _kind_name(kind) + " score_func code")
            var mode = source[unsafe_offset=_W_MODE]
            var fixed = -1.0
            if kind == SELECT_KIND_PERCENTILE:
                fixed = Float64(SELECT_MODE_PERCENTILE)
            elif kind == SELECT_KIND_FPR:
                fixed = Float64(SELECT_MODE_FPR)
            elif kind == SELECT_KIND_FDR:
                fixed = Float64(SELECT_MODE_FDR)
            elif kind == SELECT_KIND_FWE:
                fixed = Float64(SELECT_MODE_FWE)
            if mode != Float64(Int(mode)) or mode < 0.0 or mode > Float64(SELECT_MODE_FWE) or (fixed >= 0.0
                                                                                              and mode != fixed):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member's mode word is not its rule")
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown or unpublished Select member kind")
        var words = List[Float64](length=call[].param_count, fill=0.0)
        for index in range(call[].param_count):  # driver-loop: the parameter words
            words[index] = source[unsafe_offset=index]
        call[].state = _mint(words^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if slot[].fitted and (operation == MEMBER_OP_INVERSE_TRANSFORM or operation == MEMBER_OP_PREDICT
                          or (operation == MEMBER_OP_EXPORT and call[].block == SELECT_BLOCK_SUPPORT
                              and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0)):
        # THE MASK'S REFUSAL AT ITS READ (lane w550-a2a): scikit-learn raises a p-value mode's absent p-values where
        # `_get_support_mask` reads them (inverse_transform, get_support here; transform in `_transform_select`, which
        # fit_transform reaches too), not at fit (`_late_refusal`)
        var late = _late_refusal(slot)
        if late.byte_length() > 0:
            raise Error(late^)
    if operation == MEMBER_OP_FIT:
        if select_kind_univariate(slot[].kind()):  # SelectKBest and the univariate selectors on its body
            _fit_kbest(slot, call)
        else:
            _fit_variance(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform_select(slot, call)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM:
        _inverse_select(slot, call)  # lane w520-s5
    elif operation == MEMBER_OP_PREDICT:
        _get_support(slot, call)  # lane lack-b2: get_support, a family query
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def select_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Select family (schema `MEMBER_ABI`)."""
    try:
        var word = _select_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
