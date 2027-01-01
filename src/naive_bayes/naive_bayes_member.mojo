# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NaiveBayes family as MEMBERS (core/member_abi.mojo): GaussianNB
(kind 0), MultinomialNB (kind 1), BernoulliNB (kind 2), ComplementNB
(kind 3) and CategoricalNB (kind 4, lane mf-shap2, 2026-11-23: its two fit
programs and its scoring program are the door's typed builders,
bindings/prep_classify_prog_run.mojo `cls_cat_count_program`,
`cls_cat_categories`, `cls_cat_bounds`, `cls_cat_table_program`,
`cls_score_program` with CLS_KIND_CAT, and the door's range refusals).

One entry, `naive_bayes_member_v2`, named by the member route rows of both
columns beside the program transport of x_prep/transport_device.mojo or
x_prep/transport_host.mojo. A member runs the estimator's own x_prep
programs: the typed builders the door builds through
(bindings/prep_classify_prog_run.mojo `cls_gnb_fit_program`,
`cls_dnb_counts`, `cls_dnb_params`, `cls_score_program`) and the typed run
the door runs (`cls_borrowed_run`: `cls_run_route`, `cls_input_choice`,
`cls_prog_run`) over the transport entry of the `DeviceRoute` it is handed.
Same programs, same stages, same order as the door: no bit moves. No kernel
is touched.

Route slots read: `entry` the x_prep transport entry of the image; `flags`
NB_ROUTE_OUT (x_prep_run_out), NB_ROUTE_SCRATCH (x_prep_run_scratch),
NB_ROUTE_RANGES (x_prep_run_ranges), NB_ROUTE_DEV_STORE (x_prep_dev_put and
x_prep_dev_free), NB_ROUTE_TAKE_ROWS (x_prep_dev_take_rows),
NB_ROUTE_PROBA64 (the image exports x_prep_proba64), NB_ROUTE_CLASS_ONEPASS
(`x_prep_idn_fam` & IDN_CLASS_ONEPASS of an identical image),
NB_ROUTE_NB_ONEPASS (`x_prep_idn_int` & IDN_NB_ONEPASS of an identical
image; the discrete kinds' one-pass count).

MEMBER_OP_NEW parameters, GaussianNB (Float64 words, 5 + P):
  [0] kind: 0 GaussianNB
  [1] var_smoothing (checked at admission)
  [2] reserved (was the 2048-row statistics blocks bit; written 1, unread)
  [3] R3 work region 0 / 1 (`xprep_r3("work")`)
  [4] P: the count of the `priors` parameter (0: priors=None)
  [5 .. 5 + P) the priors (non-negative, summing to one: checked at
      admission; P must equal the class count at fit)

MEMBER_OP_NEW parameters, the discrete kinds (Float64 words, 9 + A + P):
  [0] kind: 1 MultinomialNB, 2 BernoulliNB, 3 ComplementNB
  [1] alpha (at least 0: checked at admission), read when A is 0
  [2] A: the count of an `alpha` given as an array, one smoothing a feature
      (0: a number)
  [3] R3 work region 0 / 1
  [4] P: the count of the `class_prior` parameter (0: None)
  [5] fit_prior 0 / 1 (read when P is 0)
  [6] binarize given 0 / 1 (BernoulliNB; 0 for the other kinds)
  [7] the binarize threshold
  [8] norm 0 / 1 (ComplementNB)
  [9 .. 9 + A) the smoothings (at least 0: checked at admission; A must
      equal the feature count at fit)
  [9 + A .. 9 + A + P) the class priors (non-negative: checked at admission;
      P must equal the class count at fit)

MEMBER_OP_NEW parameters, CategoricalNB (Float64 words, 9 + P + L):
  [0] kind: 4 CategoricalNB
  [1] alpha (at least 0: checked at admission)
  [2] reserved (was the 2048-row statistics blocks bit; written 1, unread)
  [3] R3 work region 0 / 1
  [4] P: the count of the `class_prior` parameter (0: None)
  [5] fit_prior 0 / 1 (read when P is 0)
  [6] min_categories: 0 None, 1 one integer for every feature, 2 a list
  [7] that integer (word 6 is 1)
  [8] L: the count of that list (word 6 is 2; 0 otherwise)
  [9 .. 9 + P) the class priors; [9 + P .. 9 + P + L) the list (its
      length is checked against the feature count at fit, in the door's words)

Views: X dense row-major host float32 (finite: the caller's admission
tests it; MultinomialNB and ComplementNB refuse a negative word at fit, in
the estimator's words); `y` the class CODES 0..classes-1, one host column,
int32 (read in place) or int64; `call.classes` the class count at FIT (at
least one); sample weights one host float32 column
(`MEMBER_CAN_SAMPLE_WEIGHT`). PREDICT writes codes, one column, int32 or
int64 as `dst` says. PREDICT_PROBA writes rows x classes, float64 on a
route with NB_ROUTE_PROBA64, else float32 (`MEMBER_OP_OUTPUTS` answers
which). PREDICT with MEMBER_FAMILY_QUERY: block NB_QUERY_LOG_PROBA /
NB_QUERY_JOINT, rows x classes float32. PARTIAL_FIT: GaussianNB and the
discrete kinds and CategoricalNB (see NB_PARTIAL_CODES). No score, no decision function, no column index, no
device-home view. A CSR X (NB_X_CSR, MultinomialNB and ComplementNB fit
and scoring): the door's CSR route, moved in (wave 4i).

`call.row_index` (`MEMBER_CAN_ROW_INDEX`, answered only on a route that can
gather: NB_ROUTE_RANGES and NB_ROUTE_TAKE_ROWS with device scratch): host
int64 row numbers, or int32 (a meta-estimator's draws: widened once per call
in chunks across the host's cores, `nb_wide_index`); X is then the WHOLE base and its rows are taken on the
device (the door's DeviceRows gather); y and the weights are the base's
columns, read through the index (FIT with `call.block` NB_FIT_ROWS_TAKEN:
they are the selected rows already). `call.scope` / `call.pin`
(`MEMBER_CAN_SCOPE`, answered on a route with NB_ROUTE_DEV_STORE and
NB_ROUTE_RANGES): with a scope and `pin != 0`, X (the whole base under a
row index) stays resident in the scope's x_prep cache, the door's cache, so
the next call of any member or door over the same buffer is one lookup. When
the cache took the pin's reference the member writes `call.pin_kept`
nonzero at that moment (THE PIN RULE, core/member_abi.mojo); the caller
keeps and later drops every reference no cache took.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), GaussianNB:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, classes, epsilon_]
  1 `NB_BLOCK_THETA` (MEMBER_BLOCK_FAMILY) float32 classes x features (theta_)
  2 `NB_BLOCK_VAR` float32 classes x features (var_)
  3 `NB_BLOCK_CONST` float32 1 x classes (the per-class constant `_const`)
  4 `NB_BLOCK_CLASS_COUNT` float32 1 x classes (class_count_)
  5 `NB_BLOCK_CLASS_PRIOR` float32 1 x classes (class_prior_)
  6 `NB_BLOCK_RAW_VAR` float32 classes x features (the unsmoothed variances `_raw_var`)

Fitted-state blocks, CategoricalNB (cmax: the largest category count):
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, classes, cmax (`_cmax`)]
  1 `NB_BLOCK_LOG_PROB` float32 (features x classes) x cmax (`_flp`)
  2 `NB_BLOCK_LOG_PRIOR` float32 1 x classes (class_log_prior_)
  3 `NB_BLOCK_FEATURE_COUNT` float32 (features x classes) x cmax (`_cc`)
  4 `NB_BLOCK_CLASS_COUNT` float32 1 x classes (class_count_)
  5 `NB_BLOCK_CATEGORIES` float64 1 x features (n_categories_)

Fitted-state blocks, the discrete kinds:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, classes, 1 when the fit's alpha was 0 else 0]
  1 `NB_BLOCK_LOG_PROB` float32 classes x features (feature_log_prob_; -inf, or ComplementNB's +inf, with alpha 0)
  2 `NB_BLOCK_LOG_PRIOR` float32 1 x classes (class_log_prior_)
  3 `NB_BLOCK_FEATURE_COUNT` float32 classes x features (feature_count_)
  4 `NB_BLOCK_CLASS_COUNT` float32 1 x classes (class_count_)
  5 `NB_BLOCK_W` float32 classes x features (BernoulliNB `_w`; with alpha 0 the logs of the absences)
  6 `NB_BLOCK_BIAS` float32 1 x classes (BernoulliNB `_bias`; with alpha 0 class_log_prior_)

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's store): a slot never moves once minted, the lock covers only
mint, free and the handle lookup. Serial by nature here: the store's
bookkeeping. The label / weight takes of an indexed or int64 `y`, the int32
widen of a row index and of int64 output codes run in row tasks across the
host's cores; the programs are the family's and run on the route's device.
"""
from std.sys.info import size_of
from std.sys.compile import is_defined
from std.memory import unsafe_memcpy
from x_prep.prep_classify_prog_run import (
    ClsProgram, ClsRunPlan, ClsBorrowed, ClsLabels, CLS_NONE, CLS_W_PREDICT, CLS_W_PROBA, CLS_W_LOG,
    CLS_PRIOR_GIVEN, CLS_PRIOR_FIT, CLS_PRIOR_UNIFORM,
    cls_gnb_fit_program, cls_gnb_partial_program, cls_dnb_counts, cls_dnb_partial_program, cls_dnb_params, cls_score_program,
    cls_cat_count_program, cls_cat_categories, cls_cat_bounds, cls_cat_table_program,
    cls_any_unsmoothed, cls_unsmoothed_score_program,
    ClsCounts, ClsScore, ClsBorrowedDone, CLS_OP_ADD_ARRAYS, cls_buffer, cls_prior_stages, cls_tail_stages,
)
# the program run: the prep stack's (seam 502, once per program run; lane untangle2-map)
from x_prep.cls_run_seam import cls_borrowed_run
from x_prep.fastnb_csr import NB_TEXT_CSR, IDN_NB_CSR, nb_csr_fit, nb_csr_fit_int, nb_csr_jll, nb_csr_jll_chk
from x_prep.blocked import IDN_NB_ONEPASS, IDN_CLASS_ONEPASS, IDN_NB_CSR_DENSE
from x_prep.proba64 import PROBA64
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_PARTIAL_FIT,
    MEMBER_FAMILY_QUERY, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_GIL_FREE, MEMBER_CAN_PARTIAL_FIT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_residency import (
    MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_W_FIT,
    MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_X_STEP,
)
from core.fold_x_word import fold_x_slot
from core.member_handed_dst import MemberHandedDst, member_second_there
from core.member_predict_dst import MemberLeft, member_call_at, member_handoff_narrowed
from core.io.io_enter import MemberHanded
from core.io.io_core import MemberHandoff, member_handoff_new
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.host_parallel import host_widen_index_i64, host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

# THE CSR ENTRIES IN THIS COLUMN (CFIX-3): x_prep/fastnb_csr.mojo's kernels run on
# the image's DeviceContext (x_prep/store_slot.mojo `x_prep_ctx`), which a host
# image (-D MOJOLEARN_COLUMN_CPU, bindings/merged_build.sh) has no target for:
# instantiating them there fails the optimized Linux host build ("target
# 'unknown' is not supported"). The host x_prep image exports no
# x_prep_nb_csr_fit / x_prep_nb_csr_jll (bindings/_mojolearn_x_prep_host.mojo),
# so its route never carries NB_ROUTE_CSR and `_csr_kind_check` refuses before
# these arms in that column, with the same words the arms' fall-through gives.
# The same test core/classical_fast_nvamd.mojo puts on CF_IDN_NB_CSR.
comptime _NB_HOST_COLUMN = is_defined["MOJOLEARN_COLUMN_CPU"]()
comptime _NB_CSR_IDN = IDN_NB_CSR and not _NB_HOST_COLUMN
comptime _NB_CSR_FAST = NB_TEXT_CSR and not _NB_HOST_COLUMN

comptime NB_KIND_GAUSSIAN = 0
comptime NB_KIND_MULTINOMIAL = 1  # the scoring program's CLS_KIND_MNB
comptime NB_KIND_BERNOULLI = 2    # CLS_KIND_BNB
comptime NB_KIND_COMPLEMENT = 3   # CLS_KIND_CNB
comptime NB_KIND_CATEGORICAL = 4  # CLS_KIND_CAT
#: The parameter words of a discrete kind before its class priors.
comptime NB_DISCRETE_PARAM_HEAD = 9
#: GaussianNB's parameter words before its priors.
comptime NB_GAUSSIAN_PARAM_HEAD = 5

comptime NB_BLOCK_THETA = MEMBER_BLOCK_FAMILY
comptime NB_BLOCK_VAR = MEMBER_BLOCK_FAMILY + 1
comptime NB_BLOCK_CONST = MEMBER_BLOCK_FAMILY + 2
comptime NB_BLOCK_CLASS_COUNT = MEMBER_BLOCK_FAMILY + 3
comptime NB_BLOCK_CLASS_PRIOR = MEMBER_BLOCK_FAMILY + 4
comptime NB_BLOCK_RAW_VAR = MEMBER_BLOCK_FAMILY + 5
comptime NB_BLOCK_LOG_PROB = MEMBER_BLOCK_FAMILY + 6
comptime NB_BLOCK_LOG_PRIOR = MEMBER_BLOCK_FAMILY + 7
comptime NB_BLOCK_FEATURE_COUNT = MEMBER_BLOCK_FAMILY + 8
comptime NB_BLOCK_W = MEMBER_BLOCK_FAMILY + 9
comptime NB_BLOCK_BIAS = MEMBER_BLOCK_FAMILY + 10
comptime NB_BLOCK_CATEGORIES = MEMBER_BLOCK_FAMILY + 11
# CategoricalNB's two LIST attributes (lane M-NB, C_LIBRARY_PASS3_SPEC.md 2.3 / 9.1 D12; core/schema/naive_bayes.json
# category_count_ and feature_log_prob_ with "list": {"count_at": 0, "step": 2}): EXPORT only, never saved or
# imported, not in the kind's block index (`_block_at`). Item j of category_count_ is block NB_BLOCK_CAT_ITEMS + 2j,
# item j of feature_log_prob_ NB_BLOCK_CAT_ITEMS + 2j + 1: a VIEW (no copy) of feature j's classes x n_categories_[j]
# words of `_cc` / `_flp` ((features x classes) x cmax, row stride cmax), the door's `_cat_blocks`
# (bindings/member_naive_bayes_boundary_door.mojo:261: per feature j, row k from word (j * K + k) * cmax).
comptime NB_BLOCK_CAT_ITEMS = MEMBER_BLOCK_FAMILY + 12
#: ComplementNB's feature_all_ (lane w520-s1; core/schema/naive_bayes.json "block": "FAMILY+4096"): EXPORT only, never
#: saved or imported, not in the kind's block index: the classes' sum of feature_count_, one float32 word per feature
comptime NB_BLOCK_FEATURE_ALL = MEMBER_BLOCK_FAMILY + 4096
comptime NB_GAUSSIAN_SCALARS = 3
#: the third word: 1 when the fit's alpha was 0 (`_unsmoothed`: the fitted logs', whatever a later set_params says)
comptime NB_DISCRETE_SCALARS = 3
comptime NB_CATEGORICAL_SCALARS = 3

# lane untangle3 (O7): the route words, the image route flags, the run plan and the call's row plumbing SPLIT out
# unchanged into the kernel leaf naive_bayes/nb_route_rows.mojo (the covariance members and the Discriminant member
# name it), imported back
from naive_bayes.nb_route_rows import (
    _Call, _F32P, NB_ROUTE_OUT, NB_ROUTE_SCRATCH, NB_ROUTE_RANGES, NB_ROUTE_DEV_STORE, NB_ROUTE_TAKE_ROWS,
    NB_ROUTE_PROBA64, NB_ROUTE_CLASS_ONEPASS, NB_ROUTE_NB_ONEPASS, NB_ROUTE_CSR, NB_X_CSR, NB_CSR_DENSIFY,
    NB_ROUTE_CSR_DENSE, naive_bayes_route_image_flags, _run_plan, _route_gathers, _Rows, nb_wide_index, _rows,
    _x_source, _plain, _copy_out,
)
# `call.flags` word (a shared flag value given to this lane, family-local
# meaning): X is CSR, described by `call.column_index`, a dense host int64
# 6 x 1 record [indptr address (n + 1 int32), indices address (nnz int32),
# data address (nnz float32), n, d, nnz]; `call.x` is not read. FIT (no
# sample weights) and PREDICT / PREDICT_PROBA / the family queries. An
# IDENTICAL route that refuses the rows and has no NB_ROUTE_CSR_DENSE answers
# `call.value` = NB_CSR_DENSIFY and writes nothing: the caller densifies X
# and calls again with the dense block (the door's `X.toarray()`).
# bindings/prep_classify_common_door.mojo OP_CSR_DENSE (the door's `csr_dense_x`)
comptime NB_OP_CSR_DENSE = 164

# MEMBER_OP_PARTIAL_FIT (GaussianNB, wave 4g; MultinomialNB / BernoulliNB /
# ComplementNB / CategoricalNB, wave 4i; the public doors call it; lane typed-core-L2; answered as
# MEMBER_CAN_PARTIAL_FIT since lane M-NB, which serves it through the C library), family-local
# `call.block`: NB_PARTIAL_CODES, y is the door's walk's int32 class codes;
# 1 + k, y is the raw label words of lab_load kind k (int32 words) and `dst`
# the K exact ascending float32 class words, looked up on the device (the
# door's `_partial_dev`). `call.classes`: the class count on the first call
# (0 or the same after). An unknown label: `call.value` = their count and the
# state is unchanged.
# THE PREVIOUS STATE (w7 round 3 safety, lane R3-SVM), family-local `call.params` / `call.param_count` of
# PARTIAL_FIT: param_count 1 and `params` the address of one Int64 word, the handle of a FITTED state of the same
# kind whose blocks the batch merges into; `call.state` is then a NEW state (MEMBER_OP_NEW with the call's words,
# nothing fitted) that receives every merged block, and the previous state is only READ. A published state's
# blocks are the public arrays (views) and other threads' queries read them with the GIL released, so a later
# batch never writes them: the old door published new arrays per partial_fit. The caller keeps the previous
# state's owner alive through the call. param_count 0 (the first batch, or a state the caller has just imported
# and published nowhere): the state merges into itself, as before.
comptime NB_PARTIAL_CODES = 0
# FIT under a row index, family-local `call.block` (lane typed-core-L2, wave
# 4h; the public GaussianNB door's model-selection fold, whose y and weights
# are the fold's own): NB_FIT_ROWS_TAKEN says y and the weights already hold
# the n selected rows in row-index order, so only X is gathered through the
# index (the door's DeviceRows fit). 0 (every other caller): y and the
# weights are the base's columns, read through the index.
# Callers checked (wave 4i): every other FIT under a row index builds its call fresh
# (member_new / member_call_of: block 0) and sets no block before FIT: msel_member_units_door
# _fit_one, member_set_run's units, ensemble_member's search forward (a fresh inner call) and
# gathered fit (index cleared), prep_select_run's RFE (no row index). So 1 is the door's alone.
comptime NB_FIT_ROWS_TAKEN = 1
# MEMBER_FAMILY_QUERY blocks (call.block of PREDICT; dst rows x classes
# float32): the door's `_predict_log_proba` and `_joint_log_proba`.
comptime NB_QUERY_LOG_PROBA = 1
comptime NB_QUERY_JOINT = 2
# MEMBER_OP_IMPORT, family-local `call.flags` bit read with MEMBER_IMPORT_DONE (wave 6 lane ANB; set only by
# the public doors' query imports, bindings/member_naive_bayes_boundary_door.mojo
# `naive_bayes_query_state`): a SCORING state. Only the blocks the scoring program reads must be whole (GaussianNB
# theta_, var_, _const; MultinomialNB feature_log_prob_ and class_log_prior_; ComplementNB feature_log_prob_ and,
# with one class, class_log_prior_; BernoulliNB _w and _bias; CategoricalNB _flp, class_log_prior_ and
# n_categories_); every other block is held whole or not at all (empty), and an export of a block the state does
# not hold answers zero rows (`_export`), so a caller publishes nothing for it. Such a state is imported with
# parameter word [2] 0.0, so a partial_fit (whose words carry 1.0) never continues from it. Off (every other
# caller): every block must be whole, as before.
comptime NB_IMPORT_SCORED = 1125899906842624

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct NaiveBayesMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var classes: Int
    #: The element type `y` had at fit (the type predict answers by default).
    var label_dtype: Int
    var scalars: List[Float64]
    var theta: List[Float32]
    var variance: List[Float32]
    var constant: List[Float32]
    var class_count: List[Float32]
    var class_prior: List[Float32]
    var raw_variance: List[Float32]
    #: The discrete kinds: feature_log_prob_, class_log_prior_,
    #: feature_count_ and, BernoulliNB, `_w` and `_bias`.
    var log_prob: List[Float32]
    var log_prior: List[Float32]
    var feature_count: List[Float32]
    var w: List[Float32]
    var bias: List[Float32]
    #: CategoricalNB: n_categories_ per feature (its `_flp` and `_cc` are
    #: `log_prob` and `feature_count`, (features x classes) x cmax).
    var categories: List[Float64]
    #: Blocks a partial_fit replaced while public views may still read them
    #: (CategoricalNB's `_cc` / `_flp` when the category count grows): retired,
    #: never freed before the state; `clear` (a refit, an import, the state's
    #: release) frees them with the rest.
    var retired: List[List[Float32]]
    #: ComplementNB's feature_all_ (lane w520-s1): the column sums of feature_count, filled at its EXPORT only
    #: (NB_BLOCK_FEATURE_ALL), in place, so only a caller who reads it pays for it
    var feature_all: List[Float32]

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.classes = 0
        self.label_dtype = MEMBER_I64
        self.scalars = List[Float64]()
        self.theta = List[Float32]()
        self.variance = List[Float32]()
        self.constant = List[Float32]()
        self.class_count = List[Float32]()
        self.class_prior = List[Float32]()
        self.raw_variance = List[Float32]()
        self.log_prob = List[Float32]()
        self.log_prior = List[Float32]()
        self.feature_count = List[Float32]()
        self.w = List[Float32]()
        self.bias = List[Float32]()
        self.categories = List[Float64]()
        self.retired = List[List[Float32]]()
        self.feature_all = List[Float32]()

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.classes = 0
        self.scalars = List[Float64]()
        self.theta = List[Float32]()
        self.variance = List[Float32]()
        self.constant = List[Float32]()
        self.class_count = List[Float32]()
        self.class_prior = List[Float32]()
        self.raw_variance = List[Float32]()
        self.log_prob = List[Float32]()
        self.log_prior = List[Float32]()
        self.feature_count = List[Float32]()
        self.w = List[Float32]()
        self.bias = List[Float32]()
        self.categories = List[Float64]()
        self.retired = List[List[Float32]]()
        self.feature_all = List[Float32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# NaiveBayesMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists, retired blocks included, are freed after the unlock). V4: the store became
# MemberStoreTable[NaiveBayesMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together.
# V3 (audit XC, wave 6): NaiveBayesMemberSlot gained `retired` this wave (THE RULE, core/shared_slot.mojo).
# V5 (lane w520-s1): NaiveBayesMemberSlot gained `feature_all`; name and version moved together.
comptime _STORE = MemberStore[NaiveBayesMemberSlot, "MojolearnNaiveBayesMemberStoreV5", 5, "NaiveBayes", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[NaiveBayesMemberSlot, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear)."""
    var state = NaiveBayesMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


def _kind_name(kind: Int) -> String:
    if kind == NB_KIND_GAUSSIAN:
        return String("GaussianNB")
    if kind == NB_KIND_MULTINOMIAL:
        return String("MultinomialNB")
    if kind == NB_KIND_BERNOULLI:
        return String("BernoulliNB")
    if kind == NB_KIND_COMPLEMENT:
        return String("ComplementNB")
    if kind == NB_KIND_CATEGORICAL:
        return String("CategoricalNB")
    return String("NaiveBayes")


def naive_bayes_kind_published(kind: Int) -> Bool:
    """The kinds this entry serves (a class is marked when its kind is here)."""
    return kind >= NB_KIND_GAUSSIAN and kind <= NB_KIND_CATEGORICAL


def _capabilities(flags: Int) -> Int:
    # No MEMBER_CAN_TEST_ROWS, for all four kinds (read 2026-11-21): the
    # stage kernels these programs run (x_prep/stats.mojo, x_prep/blocked.mojo,
    # x_prep/fastnb.mojo) and the transports (x_prep/transport_host.mojo,
    # x_prep/transport_device.mojo) hold no finite test and no refusal of a
    # NaN or infinite word of X, y or the weights; the only refusal after a
    # run is the negative minimum of MultinomialNB / ComplementNB
    # (`_fit_discrete`), which a NaN passes. The caller's admission tests.
    # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane mf-shaprfe,
    # 2026-11-23): one member operation at a time on the public thread; the
    # caller releases the GIL around it, as the family's own door does around
    # the same RUN (bindings/prep_classify_prog_door.mojo `ClsProg.run`:
    # `cls_prog_run` and the resident put, inside `with GILReleased`). A
    # member operation runs `cls_borrowed_run` (core/prep_classify_prog_run.mojo):
    # the route words, `cls_input_choice`, the scope's leased caches
    # (core/arena_cache_run.mojo `ARENA_SCOPES.acquire`, its own lock) and
    # that same `cls_prog_run`; the label passes and block copies read the
    # call's own views. No CPython: neither this file nor
    # core/prep_classify_prog_run.mojo imports std.python. The store has
    # its own lock (`shared_slot_lock`). (Lane lock-device, 2026-12-09: was
    # the DOOR bit, "the x_prep transports behind the route are not traced":
    # now read: their tables are published once, the x_prep stores are core
    # DeviceStores, the arena cache has its lock, the context is used under
    # the device-work lock. So MEMBER_GIL_FREE: no process lock at its calls.)
    # MEMBER_CAN_PARTIAL_FIT (lane M-NB, 2026-12-06): every kind serves PARTIAL_FIT (NB_PARTIAL_CODES), and the C
    # library serves partial_fit with its classes= (core/member_partial_classes.mojo). Read only by a META's
    # `needs: partial_fit` check (core/member_schema.mojo `schema_need_mask`); no door reads the bit (rg, wave 1).
    var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT
                | MEMBER_CAN_IMPORT | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_PARTIAL_FIT
                | MEMBER_GIL_FREE)
    if (flags & NB_ROUTE_DEV_STORE) != 0 and (flags & NB_ROUTE_RANGES) != 0:
        # (lane w1090) a fit's programs read X and the class codes there too, and keep nothing of either (every kind)
        # (lane w1108) and so do a partial_fit's, over the same records (`_partial_gaussian`, `_partial_discrete`,
        # `_partial_categorical`)
        # (lane w1132b) and the sample weights, one more record of theirs
        mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_W_FIT | MEMBER_DEVICE_X_STEP
        # (lane w833) DEVICE_X_PREDICT: the scoring program reads a hand-off slot as it reads a resident input
        # (x_prep/prep_classify_run.mojo; `MemberHanded` in the ABI entry)
        # DEVICE_DST_PREDICT (lane w1041): and keeps its answer in one (`_score_dense`)
        mask |= MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_CODES
    if _route_gathers(flags):
        mask |= MEMBER_CAN_ROW_INDEX
    return mask


struct _FitViews(Movable):
    """y and the sample weights of one fit as the program's records read
    them: n int32 class codes and n float32 weights in row order, in place
    (the caller's words) or in the lists this value owns (an int64 `y`, a
    row index). The addresses stay valid while this value is alive."""
    var codes: List[Int32]
    var taken: List[Float32]
    var codes_address: Int
    var weights_address: Int
    var weighted: Bool
    var label_dtype: Int

    def __init__(out self, var codes: List[Int32], var taken: List[Float32], codes_address: Int,
                 weights_address: Int, weighted: Bool, label_dtype: Int):
        self.codes = codes^
        self.taken = taken^
        self.codes_address = codes_address
        self.weights_address = weights_address
        self.weighted = weighted
        self.label_dtype = label_dtype

    def keep(self) -> Int:
        # Named after the run: the addressed words stay live through it.
        return len(self.codes) + len(self.taken)


def _take_codes(src: Int, wide: Bool, index: Int, dst: Int, n: Int):
    """`dst[i]` (int32) = the class code of row `index[i]` (row i when `index`
    is 0) of `src` (int32, or int64 narrowed: codes are class indices, exact),
    in row tasks across the host's cores (lane fx-audit 30: was a serial loop
    over rows). The door hands the kernels int32 codes its label encode wrote
    and gathers a fold's rows with the fold (no separate pass)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm src, imm wide, imm index, imm dst, imm n, imm chunk}:
        var out = _I32P(unsafe_from_address=dst)
        var rows = _I64P(unsafe_from_address=index)
        var narrow = _I32P(unsafe_from_address=src)
        var codes64 = _I64P(unsafe_from_address=src)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var r = Int(rows[unsafe_offset=i]) if index != 0 else i
            out[unsafe_offset=i] = Int32(codes64[unsafe_offset=r]) if wide else narrow[unsafe_offset=r]

    host_parallelize(task, tasks)


def _take_weights(src: Int, index: Int, dst: Int, n: Int):
    """`dst[i]` = the float32 weight of row `index[i]` of `src`, in row tasks
    across the host's cores (lane fx-audit 30)."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm src, imm index, imm dst, imm n, imm chunk}:
        var out = _F32P(unsafe_from_address=dst)
        var rows = _I64P(unsafe_from_address=index)
        var given = _F32P(unsafe_from_address=src)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            out[unsafe_offset=i] = given[unsafe_offset=Int(rows[unsafe_offset=i])]

    host_parallelize(task, tasks)


def _fit_views(call: _Call, rows: _Rows, estimator: String) raises -> _FitViews:
    """The view checks of y and the weights (every kind's fit), and their
    words in row order: read in place, or narrowed / taken through the row
    index (one word per row)."""
    var n = rows.n
    var label_dtype = call[].y.dtype
    # NB_FIT_ROWS_TAKEN: y and the weights are the selected rows already (n
    # words each); only X is read through the index.
    var rows_taken = rows.index != 0 and call[].block == NB_FIT_ROWS_TAKEN
    var label_rows = n if rows_taken else rows.base_rows
    var take_index = 0 if rows_taken else rows.index
    if (not (call[].y.dense_host(MEMBER_I32) or call[].y.dense_host(MEMBER_I64)) or call[].y.cols != 1
            or call[].y.rows != label_rows):
        raise Error("TypeError: a " + estimator + " member reads y as one host int32 or int64 column of class codes, "
                    + "one per row of X")
    var weighted = call[].weights.rows > 0
    if weighted and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.cols != 1
                     or call[].weights.rows != label_rows):
        raise Error("TypeError: a " + estimator + " member reads sample weights as one host float32 column, "
                    + "one per row of X")
    var codes = List[Int32]()
    var codes_address = call[].y.data
    if take_index != 0 or label_dtype == MEMBER_I64:
        codes = List[Int32](unsafe_uninit_length=max(n, 1))
        _take_codes(call[].y.data, label_dtype == MEMBER_I64, take_index, Int(codes.unsafe_ptr()), n)
        codes_address = Int(codes.unsafe_ptr())
    var taken = List[Float32]()
    var weights_address = call[].weights.data
    if weighted and take_index != 0:
        taken = List[Float32](unsafe_uninit_length=max(n, 1))
        _take_weights(call[].weights.data, take_index, Int(taken.unsafe_ptr()), n)
        weights_address = Int(taken.unsafe_ptr())
    return _FitViews(codes^, taken^, codes_address, weights_address, weighted, label_dtype)


def _fit_shape(call: _Call, rows: _Rows, estimator: String) raises:
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if rows.n < 1 or rows.d < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one row and one feature")
    if call[].classes < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one class (call.classes)")


def _smoothing_count(kind: Int, word: Float64) -> Int:
    """How many smoothings stand between a kind's head words and its priors: word 2 of the three kinds whose alpha may be an
    array (the other kinds do not read that word)."""
    return Int(word) if (kind == NB_KIND_MULTINOMIAL or kind == NB_KIND_BERNOULLI or kind == NB_KIND_COMPLEMENT) else 0


def _priors(slot: _Slot, K: Int, estimator: String) raises -> List[Float64]:
    # The prior words of the state's parameters (word 4: their count), after the head words and the smoothings.
    var p = slot[].words.unsafe_ptr()
    var kind = slot[].kind()
    var head = (NB_GAUSSIAN_PARAM_HEAD if kind == NB_KIND_GAUSSIAN else NB_DISCRETE_PARAM_HEAD) + _smoothing_count(
        kind, p[unsafe_offset=2])
    var prior_count = Int(p[unsafe_offset=4])
    if prior_count != 0 and prior_count != K:
        raise Error("mojolearn: " + estimator + ": number of priors must match number of classes")
    var priors = List[Float64](capacity=prior_count)
    for i in range(prior_count):  # driver-loop: over the user prior list (class-count sized)
        priors.append(p[unsafe_offset=head + i])
    return priors^


def _smoothings(slot: _Slot, d: Int) raises -> List[Float64]:
    """MultinomialNB's, BernoulliNB's or ComplementNB's smoothing: one value, or one a feature (word 2: their count), whose
    number must be X's features. Once a fit."""
    ref words = slot[].words
    var count = Int(words[2])
    if count == 0:
        return [words[1]]
    if count != d:
        raise Error("ValueError: When alpha is an array, it should contains `n_features`. Got " + String(count)
                    + " elements instead of " + String(d) + ".")
    var alphas = List[Float64](capacity=count)
    for i in range(count):  # driver-loop: over the smoothings given (feature count)
        alphas.append(words[NB_DISCRETE_PARAM_HEAD + i])
    return alphas^


def _discrete_scalars(d: Int, K: Int, alphas: List[Float64]) -> List[Float64]:
    """A discrete fit's scalars block (module note)."""
    return [Float64(d), Float64(K), Float64(1.0) if cls_any_unsmoothed(alphas) else Float64(0.0)]


def _fit_gaussian(slot: _Slot, call: _Call) raises:
    """GaussianNB.fit: the door's fit program (`_gnb_fit`) over the caller's
    views; the fitted blocks are copied out of the arena into the slot."""
    var estimator = String("GaussianNB")
    var rows = _rows(call, estimator)
    _fit_shape(call, rows, estimator)
    var n = rows.n
    var d = rows.d
    var K = call[].classes
    var views = _fit_views(call, rows, estimator)
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var has_priors = len(priors) != 0
    # p[2] (blocked statistics) is reserved and unread: the blocked order is the only order (lane dead-ops).
    var onepass = (call[].route.flags & NB_ROUTE_CLASS_ONEPASS) != 0
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    var o = cls_gnb_fit_program(program, n, d, K, views.weighted, p[unsafe_offset=1], has_priors, priors, onepass)
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(_x_source(call, rows))
    sources.append(_plain(views.codes_address, n))
    if views.weighted:
        sources.append(_plain(views.weights_address, n))
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes
    # `call.pin_kept` at the moment the scope's cache takes the caller's
    # reference, so the caller reads it even when a later stage raises.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    _ = views.keep()
    slot[].clear()
    slot[].theta = _copy_out(done.arena.f32(o.theta), K * d)
    slot[].variance = _copy_out(done.arena.f32(o.var_), K * d)
    slot[].constant = _copy_out(done.arena.f32(o.cst), K)
    slot[].class_count = _copy_out(done.arena.f32(o.cnt), K)
    slot[].class_prior = _copy_out(done.arena.f32(o.prior), K)
    slot[].raw_variance = _copy_out(done.arena.f32(o.raw), K * d)
    slot[].scalars = [Float64(d), Float64(K), Float64(done.arena.f32(o.eps)[unsafe_offset=0])]
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = views.label_dtype
    slot[].fitted = True


def _keep_into(mut block: List[Float32], source: _F32P, count: Int):
    """A partial_fit's merged block into the state: copied over the state's
    own words when they are the same size (every call after the first: the
    public views of them stay the state's, and nothing is allocated), else
    one new block (the first call)."""
    if len(block) != count:
        block = _copy_out(source, count)
        return
    if count > 0:
        unsafe_memcpy(dest=block.unsafe_ptr(), src=source, count=count)


def _keep_retiring(mut block: List[Float32], mut retired: List[List[Float32]], source: _F32P, count: Int):
    """`_keep_into` for a block a public view may read whose size can grow
    between partial_fit calls (CategoricalNB's `_cc` / `_flp` under a grown
    category count): the old words are moved to the state's retired list
    (no copy; freed with the state), then one new block. Same size: copied
    over in place, as `_keep_into`."""
    if len(block) != count and len(block) > 0:
        var old = List[Float32]()
        swap(old, block)
        retired.append(old^)
    _keep_into(block, source, count)


def _partial_labels(call: _Call, n: Int, estimator: String) raises -> ClsLabels:
    """The batch's labels of a PARTIAL_FIT (call.block, NB_PARTIAL_CODES or
    1 + a lab_load kind; the door's `partial_labels`): the walk's int32 codes
    in `y`, one per row; or the raw label words in `y` with the K exact
    ascending float32 class words in `dst`, looked up on the device."""
    if call[].block == NB_PARTIAL_CODES:
        if not call[].y.dense_host(MEMBER_I32) or call[].y.cols != 1 or call[].y.rows != n:
            raise Error("TypeError: a " + estimator + " member's partial_fit reads y as one host int32 column of "
                        + "class codes, one per row of X")
        return ClsLabels(False, n, n, 0, 0, 0)
    if not call[].y.dense_host(MEMBER_I32) or not call[].dst.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member's device-coded partial_fit reads the label words in y "
                    + "(int32) and the class words in dst (float32)")
    return ClsLabels(True, n, 0, call[].y.rows * call[].y.cols, call[].block - 1, call[].dst.rows * call[].dst.cols)


def _partial_previous(slot: _Slot, call: _Call) raises -> _Slot:
    """THE PREVIOUS STATE of a PARTIAL_FIT (note at NB_PARTIAL_CODES): the
    fitted state `call.params` names, whose blocks the batch merges into
    while `slot` (new, nothing fitted) receives them; `slot` itself without
    one. The handle is checked by `_STORE.lookup` (generation word): a released
    or made-up handle is refused, never read."""
    if call[].param_count == 0:
        return slot
    var estimator = _kind_name(slot[].kind())
    if call[].param_count != 1 or not call[].params:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member's partial_fit takes no words, or one: the previous "
                    + "state")
    var handle = Int(_I64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    if handle == call[].state:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member's partial_fit reads a previous state other than its own")
    var previous = _Slot(unsafe_from_address=_STORE.lookup(handle))
    if slot[].fitted or not previous[].fitted or previous[].kind() != slot[].kind():
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member's partial_fit merges a fitted state of its kind into a "
                    + "new state")
    # The blocks the merge reads by address, whole (a query import's scoring state, NB_IMPORT_SCORED, may hold
    # none of them: the doors never continue from one, parameter word [2]; refused here rather than read).
    var K = previous[].classes
    var d = previous[].features
    var whole = len(previous[].class_count) == K
    if previous[].kind() == NB_KIND_GAUSSIAN:
        whole = whole and len(previous[].theta) == K * d and len(previous[].raw_variance) == K * d
    elif previous[].kind() == NB_KIND_CATEGORICAL:
        whole = (whole and len(previous[].categories) == d and len(previous[].scalars) == NB_CATEGORICAL_SCALARS
                 and len(previous[].feature_count) == d * K * Int(previous[].scalars[2]))
    else:
        whole = whole and len(previous[].feature_count) == K * d
    if not whole:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member's partial_fit needs the previous state's fitted counts")
    return previous


def _partial_gaussian(prev: _Slot, slot: _Slot, call: _Call) raises:
    """GaussianNB.partial_fit: the door's partial program (`_gnb_partial_fit`,
    `cls_gnb_partial_program`) over the caller's views, merged into `prev`'s
    class_count_, theta_ and `_raw_var` (none on the first call, which merges
    into zeros); the merged blocks are copied into `slot`'s words
    (`_keep_into`; `prev` is `slot` itself, or THE PREVIOUS STATE, read only).
    An unknown label of a device-coded batch: call.value = their count and the
    state is left as it was (the door names them)."""
    var estimator = String("GaussianNB")
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member's partial_fit takes no row index")
    var rows = _rows(call, estimator)
    var n = rows.n
    var d = rows.d
    if n < 1 or d < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one row and one feature")
    var first = not prev[].fitted
    var K = call[].classes if first else prev[].classes
    if K < 1 or (call[].classes != 0 and call[].classes != K):
        raise Error("ValueError: a " + estimator + " member's partial_fit keeps the classes of its first call")
    if not first and d != prev[].features:
        raise Error("mojolearn: X has " + String(d) + " features, but " + estimator + " was fitted with "
                    + String(prev[].features))
    var weighted = call[].weights.rows > 0
    if weighted and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.cols != 1
                     or call[].weights.rows != n):
        raise Error("TypeError: a " + estimator + " member reads sample weights as one host float32 column, "
                    + "one per row of X")
    var labels = _partial_labels(call, n, estimator)
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var prev_sizes = List[Int]()
    if not first:
        prev_sizes = [K, K * d, K * d]
    var onepass = (call[].route.flags & NB_ROUTE_CLASS_ONEPASS) != 0
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    var o = cls_gnb_partial_program(program, n, d, K, labels, p[unsafe_offset=1], weighted, prev_sizes, len(priors) != 0, priors,
                                    onepass)
    # The records in `cls_gnb_partial_program`'s order: X, the labels (the
    # codes; or the label words, then the class words), the weights, then the
    # previous class_count_, theta_ and `_raw_var`.
    var sources = List[ClsBorrowed](capacity=7)
    sources.append(_x_source(call, rows))
    if labels.dev:
        sources.append(_plain(call[].y.data, labels.label_words))
        sources.append(_plain(call[].dst.data, labels.K))
    else:
        sources.append(_plain(call[].y.data, n))
    if weighted:
        sources.append(_plain(call[].weights.data, n))
    if not first:
        sources.append(_plain(Int(prev[].class_count.unsafe_ptr()), K))
        sources.append(_plain(Int(prev[].theta.unsafe_ptr()), K * d))
        sources.append(_plain(Int(prev[].raw_variance.unsafe_ptr()), K * d))
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    call[].value = 0.0
    if o.neg != CLS_NONE and done.arena.f32(o.neg)[unsafe_offset=0] > 0:
        call[].value = Float64(done.arena.f32(o.neg)[unsafe_offset=0])
        _ = done^
        return
    var f = o.fit
    _keep_into(slot[].theta, done.arena.f32(f.theta), K * d)
    _keep_into(slot[].variance, done.arena.f32(f.var_), K * d)
    _keep_into(slot[].constant, done.arena.f32(f.cst), K)
    _keep_into(slot[].class_count, done.arena.f32(f.cnt), K)
    _keep_into(slot[].class_prior, done.arena.f32(f.prior), K)
    _keep_into(slot[].raw_variance, done.arena.f32(f.raw), K * d)
    slot[].scalars = [Float64(d), Float64(K), Float64(done.arena.f32(f.eps)[unsafe_offset=0])]
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = MEMBER_I32 if first else prev[].label_dtype
    slot[].fitted = True


def _partial_discrete(prev: _Slot, slot: _Slot, call: _Call) raises:
    """MultinomialNB / BernoulliNB / ComplementNB partial_fit: the door's
    partial program (`_dnb_partial_fit`, `cls_dnb_partial_program`, then the
    class's `cls_dnb_params`) over the caller's views, the batch's counts
    added to `prev`'s class_count_ and feature_count_ (none on the first
    call); the door's refusal of a negative word (MultinomialNB,
    ComplementNB) after the unknown label count, as the door's `_params`
    ordered them. The merged blocks are copied into `slot`'s words
    (`_keep_into`; `prev` is `slot` itself, or THE PREVIOUS STATE, read
    only). An unknown label of a device-coded batch: call.value = their
    count and the state is left as it was (the door names them)."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member's partial_fit takes no row index")
    var rows = _rows(call, estimator)
    var n = rows.n
    var d = rows.d
    if n < 1 or d < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one row and one feature")
    var first = not prev[].fitted
    var K = call[].classes if first else prev[].classes
    if K < 1 or (call[].classes != 0 and call[].classes != K):
        raise Error("ValueError: a " + estimator + " member's partial_fit keeps the classes of its first call")
    if not first and d != prev[].features:
        raise Error("mojolearn: X has " + String(d) + " features, but " + estimator + " was fitted with "
                    + String(prev[].features))
    var weighted = call[].weights.rows > 0
    if weighted and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.cols != 1
                     or call[].weights.rows != n):
        raise Error("TypeError: a " + estimator + " member reads sample weights as one host float32 column, "
                    + "one per row of X")
    var labels = _partial_labels(call, n, estimator)
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var prior = CLS_PRIOR_UNIFORM
    if len(priors) != 0:
        prior = CLS_PRIOR_GIVEN
    elif p[unsafe_offset=5] != 0.0:
        prior = CLS_PRIOR_FIT
    var prev_sizes = List[Int]()
    if not first:
        prev_sizes = [K, K * d]
    var onepass = (call[].route.flags & NB_ROUTE_NB_ONEPASS) != 0
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    var o = cls_dnb_partial_program(program, kind, n, d, K, labels, weighted, p[unsafe_offset=6] != 0.0, p[unsafe_offset=7], onepass, prev_sizes,
                                    prior, priors)
    var c = o.counts
    var alphas = _smoothings(slot, d)
    var q = cls_dnb_params(program, kind, c, alphas, p[unsafe_offset=8] != 0.0)
    # The records in `cls_dnb_partial_program`'s order: X, the weights, the
    # labels (the codes; or the label words, then the class words), then the
    # previous class_count_ and feature_count_.
    var sources = List[ClsBorrowed](capacity=6)
    sources.append(_x_source(call, rows))
    if weighted:
        sources.append(_plain(call[].weights.data, n))
    if labels.dev:
        sources.append(_plain(call[].y.data, labels.label_words))
        sources.append(_plain(call[].dst.data, labels.K))
    else:
        sources.append(_plain(call[].y.data, n))
    if not first:
        sources.append(_plain(Int(prev[].class_count.unsafe_ptr()), K))
        sources.append(_plain(Int(prev[].feature_count.unsafe_ptr()), K * d))
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    call[].value = 0.0
    if o.neg != CLS_NONE and done.arena.f32(o.neg)[unsafe_offset=0] > 0:
        call[].value = Float64(done.arena.f32(o.neg)[unsafe_offset=0])
        _ = done^
        return
    if kind == NB_KIND_MULTINOMIAL or kind == NB_KIND_COMPLEMENT:
        var minimum = done.arena.f32(c.st + 3 * d)
        for j in range(d):  # driver-loop: over the per-column minimum statistics (feature count)
            if minimum[unsafe_offset=j] < 0:
                raise Error("mojolearn: Negative values in data passed to " + estimator + " (input X)")
    _keep_into(slot[].class_count, done.arena.f32(c.cnt), K)
    _keep_into(slot[].feature_count, done.arena.f32(c.fc), K * d)
    _keep_into(slot[].log_prior, done.arena.f32(c.clp), K)
    _keep_into(slot[].log_prob, done.arena.f32(q.flp), K * d)
    if kind == NB_KIND_BERNOULLI:
        _keep_into(slot[].w, done.arena.f32(q.w), K * d)
        _keep_into(slot[].bias, done.arena.f32(q.bias), K)
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    slot[].scalars = _discrete_scalars(d, K, alphas)
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = MEMBER_I32 if first else prev[].label_dtype
    slot[].fitted = True


def _fit_discrete(slot: _Slot, call: _Call) raises:
    """MultinomialNB / BernoulliNB / ComplementNB fit: a CSR X (NB_X_CSR)
    takes the door's CSR route (`_fit_discrete_csr`), else the dense fit."""
    if (call[].flags & NB_X_CSR) != 0:
        _fit_discrete_csr(slot, call)
        return
    _fit_discrete_from(slot, call, _Csr(), False)


def _fit_discrete_from(slot: _Slot, call: _Call, csr: _Csr, from_csr: Bool) raises:
    """The door's dense fit program (`_fit_counts`, `_prior_stages`, the
    class's `_params`) over the caller's views, or (`from_csr`, IDENTICAL's
    CSR refusal) over the block the device builds from the CSR arrays (the
    door's `csr_dense_x`, its three records first); the door's refusal of a
    negative word (MultinomialNB, ComplementNB), the fitted blocks copied out
    of the arena."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    var rows = _Rows(csr.n, csr.d, csr.n, 0) if from_csr else _rows(call, estimator)
    _fit_shape(call, rows, estimator)
    var n = rows.n
    var d = rows.d
    var K = call[].classes
    var views = _fit_views(call, rows, estimator)
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var prior = CLS_PRIOR_UNIFORM
    if len(priors) != 0:
        prior = CLS_PRIOR_GIVEN
    elif p[unsafe_offset=5] != 0.0:
        prior = CLS_PRIOR_FIT
    # p[2] (blocked statistics) is reserved and unread: the blocked order is the only order (lane dead-ops).
    var onepass = (call[].route.flags & NB_ROUTE_NB_ONEPASS) != 0
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    # record order: X (or the CSR arrays), the weights, the class codes
    var sources = List[ClsBorrowed](capacity=5)
    var xo = CLS_NONE
    if from_csr:
        xo = _csr_dense_stage(program, csr, sources)
    var c = cls_dnb_counts(program, kind, xo, n, d, K, views.weighted, p[unsafe_offset=6] != 0.0, p[unsafe_offset=7], onepass,
                           prior, priors)
    var alphas = _smoothings(slot, d)
    var o = cls_dnb_params(program, kind, c, alphas, p[unsafe_offset=8] != 0.0)
    if not from_csr:
        sources.append(_x_source(call, rows))
    if views.weighted:
        sources.append(_plain(views.weights_address, n))
    sources.append(_plain(views.codes_address, n))
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes
    # `call.pin_kept` at the moment the scope's cache takes the caller's
    # reference, so the caller reads it even when a later stage raises.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    _ = views.keep()
    if kind == NB_KIND_MULTINOMIAL or kind == NB_KIND_COMPLEMENT:
        var minimum = done.arena.f32(c.st + 3 * d)
        for j in range(d):  # driver-loop: over the per-column minimum statistics (feature count)
            if minimum[unsafe_offset=j] < 0:
                raise Error("mojolearn: Negative values in data passed to " + estimator + " (input X)")
    _discrete_keep(slot, done^, kind, c, o.flp, o.w, o.bias, d, K, alphas, views.label_dtype)


def _discrete_keep(slot: _Slot, var done: ClsBorrowedDone, kind: Int, c: ClsCounts, flp: Int, w: Int, bias: Int,
                   d: Int, K: Int, alphas: List[Float64], label_dtype: Int):
    """A discrete fit's blocks copied out of its arena into the slot."""
    slot[].clear()
    slot[].class_count = _copy_out(done.arena.f32(c.cnt), K)
    slot[].feature_count = _copy_out(done.arena.f32(c.fc), K * d)
    slot[].log_prior = _copy_out(done.arena.f32(c.clp), K)
    slot[].log_prob = _copy_out(done.arena.f32(flp), K * d)
    if kind == NB_KIND_BERNOULLI:
        slot[].w = _copy_out(done.arena.f32(w), K * d)
        slot[].bias = _copy_out(done.arena.f32(bias), K)
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    slot[].scalars = _discrete_scalars(d, K, alphas)
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = label_dtype
    slot[].fitted = True


def _fit_categorical(slot: _Slot, call: _Call) raises:
    """CategoricalNB.fit: the door's two fit programs (`_cat_fit_programs`
    with `merge` False) over the caller's views: the column range of X, the
    class counts and the class log prior; the refusal of a negative category
    index and each feature's category count (`cls_cat_categories`), raised to
    `min_categories` (`cls_cat_bounds`, its words); then the category counts
    and the feature log probabilities. The fitted blocks are copied out of
    the two arenas into the slot."""
    var estimator = String("CategoricalNB")
    var rows = _rows(call, estimator)
    _fit_shape(call, rows, estimator)
    var n = rows.n
    var d = rows.d
    var K = call[].classes
    var views = _fit_views(call, rows, estimator)
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var prior = CLS_PRIOR_UNIFORM
    if len(priors) != 0:
        prior = CLS_PRIOR_GIVEN
    elif p[unsafe_offset=5] != 0.0:
        prior = CLS_PRIOR_FIT
    # p[2] (blocked statistics) is reserved and unread: the blocked order is the only order (lane dead-ops).
    # The class codes as the door's walk hands them (`partial_labels` of a plain fit): one int32 record.
    var labels = ClsLabels(False, n, n, 0, 0, 0)
    var first = ClsProgram(p[unsafe_offset=3] != 0.0)
    var o = cls_cat_count_program(first, n, d, K, labels, views.weighted, 0, False, prior, priors)
    # record order: X, the class codes, the weights
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(_x_source(call, rows))
    sources.append(_plain(views.codes_address, n))
    if views.weighted:
        sources.append(_plain(views.weights_address, n))
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): each run writes
    # `call.pin_kept` at the moment the scope's cache takes the caller's
    # reference; the second run finds X resident and takes nothing again.
    var done = cls_borrowed_run(_run_plan(call), first, sources, call[].scope, call[].pin_kept)
    var ncat = cls_cat_categories(done.arena.address, o.st, d)
    var has_min = p[unsafe_offset=6] != 0.0
    var mins = List[Int]()
    if p[unsafe_offset=6] == 1.0:
        mins = List[Int](length=d, fill=Int(p[unsafe_offset=7]))
    elif p[unsafe_offset=6] == 2.0:
        var listed = Int(p[unsafe_offset=8])
        var at = NB_DISCRETE_PARAM_HEAD + Int(p[unsafe_offset=4])
        for j in range(listed):  # driver-loop: over the user min_categories list (feature-count sized)
            mins.append(Int(p[unsafe_offset=at + j]))
    var cmax = cls_cat_bounds(ncat, has_min, mins, List[Int]())
    var second = ClsProgram(p[unsafe_offset=3] != 0.0)
    var t = cls_cat_table_program(second, n, d, K, labels, ncat, cmax, p[unsafe_offset=1], views.weighted, False, 0, 0)
    # record order: X, the class codes, the first program's class_count_, the weights
    var table_sources = List[ClsBorrowed](capacity=4)
    table_sources.append(_x_source(call, rows))
    table_sources.append(_plain(views.codes_address, n))
    table_sources.append(_plain(Int(done.arena.f32(o.cnt)), K))
    if views.weighted:
        table_sources.append(_plain(views.weights_address, n))
    var table = cls_borrowed_run(_run_plan(call), second, table_sources, call[].scope, call[].pin_kept)
    _ = views.keep()
    var words = d * K * cmax
    slot[].clear()
    slot[].class_count = _copy_out(done.arena.f32(o.cnt), K)
    slot[].log_prior = _copy_out(done.arena.f32(o.clp), K)
    _ = done^  # the first arena is read by the second run and the copies above
    slot[].feature_count = _copy_out(table.arena.f32(t.cc), words)
    slot[].log_prob = _copy_out(table.arena.f32(t.flp), words)
    _ = table^
    var categories = List[Float64](capacity=d)
    for j in range(d):  # driver-loop: over the feature columns (model structure)
        categories.append(Float64(ncat[j]))
    slot[].categories = categories^
    slot[].scalars = [Float64(d), Float64(K), Float64(cmax)]
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = views.label_dtype
    slot[].fitted = True


def _partial_categorical(prev: _Slot, slot: _Slot, call: _Call) raises:
    """CategoricalNB.partial_fit: the door's two programs
    (`_cat_fit_programs`; `merge` once `prev` is fitted) over the caller's
    views: the column range of X and the class counts added to `prev`'s
    class_count_; each feature's category count raised to `min_categories`
    and to `prev`'s n_categories_ (`cls_cat_bounds`); then the category
    counts added to `prev`'s `_cc` (its old cmax) and the feature log
    probabilities, all written into `slot` (`prev` is `slot` itself, or THE
    PREVIOUS STATE, read only). An unknown label of a device-coded batch
    (either program's count): call.value = their count and the state is left
    as it was (the door names them). The blocks are copied over `slot`'s
    words when their size is unchanged (`_keep_into`), else one new block
    (a new state; or a grown cmax in place: the old `_cc` / `_flp` retired,
    not freed, so a view of them stays readable until the caller re-points
    it)."""
    var estimator = String("CategoricalNB")
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member's partial_fit takes no row index")
    var rows = _rows(call, estimator)
    var n = rows.n
    var d = rows.d
    if n < 1 or d < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one row and one feature")
    var merge = prev[].fitted
    var K = call[].classes if not merge else prev[].classes
    if K < 1 or (call[].classes != 0 and call[].classes != K):
        raise Error("ValueError: a " + estimator + " member's partial_fit keeps the classes of its first call")
    if merge and d != prev[].features:
        raise Error("mojolearn: X has " + String(d) + " features, but " + estimator + " was fitted with "
                    + String(prev[].features))
    var weighted = call[].weights.rows > 0
    if weighted and (not call[].weights.dense_host(MEMBER_F32) or call[].weights.cols != 1
                     or call[].weights.rows != n):
        raise Error("TypeError: a " + estimator + " member reads sample weights as one host float32 column, "
                    + "one per row of X")
    var labels = _partial_labels(call, n, estimator)
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var prior = CLS_PRIOR_UNIFORM
    if len(priors) != 0:
        prior = CLS_PRIOR_GIVEN
    elif p[unsafe_offset=5] != 0.0:
        prior = CLS_PRIOR_FIT
    var first = ClsProgram(p[unsafe_offset=3] != 0.0)
    var o = cls_cat_count_program(first, n, d, K, labels, weighted, K if merge else 0, merge, prior, priors)
    # record order: X, the labels (the codes; or the label words, then the
    # class words), the weights, then the previous class_count_
    var sources = List[ClsBorrowed](capacity=5)
    sources.append(_x_source(call, rows))
    if labels.dev:
        sources.append(_plain(call[].y.data, labels.label_words))
        sources.append(_plain(call[].dst.data, labels.K))
    else:
        sources.append(_plain(call[].y.data, n))
    if weighted:
        sources.append(_plain(call[].weights.data, n))
    if merge:
        sources.append(_plain(Int(prev[].class_count.unsafe_ptr()), K))
    var done = cls_borrowed_run(_run_plan(call), first, sources, call[].scope, call[].pin_kept)
    call[].value = 0.0
    if o.neg != CLS_NONE and done.arena.f32(o.neg)[unsafe_offset=0] > 0:
        call[].value = Float64(done.arena.f32(o.neg)[unsafe_offset=0])
        _ = done^
        return
    var ncat = cls_cat_categories(done.arena.address, o.st, d)
    var has_min = p[unsafe_offset=6] != 0.0
    var mins = List[Int]()
    if p[unsafe_offset=6] == 1.0:
        mins = List[Int](length=d, fill=Int(p[unsafe_offset=7]))
    elif p[unsafe_offset=6] == 2.0:
        var listed = Int(p[unsafe_offset=8])
        var at = NB_DISCRETE_PARAM_HEAD + Int(p[unsafe_offset=4])
        for j in range(listed):  # driver-loop: over the user min_categories list (feature-count sized)
            mins.append(Int(p[unsafe_offset=at + j]))
    var prev_ncat = List[Int]()
    var prev_cmax = 0
    if merge:
        prev_ncat = List[Int](capacity=d)
        for j in range(d):  # driver-loop: over the feature columns (model structure)
            prev_ncat.append(Int(prev[].categories[j]))
        prev_cmax = Int(prev[].scalars[2])
    var cmax = cls_cat_bounds(ncat, has_min, mins, prev_ncat)
    var prev_words = d * K * prev_cmax if prev_cmax > 0 else 0
    var second = ClsProgram(p[unsafe_offset=3] != 0.0)
    var t = cls_cat_table_program(second, n, d, K, labels, ncat, cmax, p[unsafe_offset=1], weighted, merge, prev_cmax,
                                  prev_words)
    # record order: X, the labels, the first program's class_count_, the
    # weights, then the previous `_cc` (a fitted cmax above zero)
    var table_sources = List[ClsBorrowed](capacity=6)
    table_sources.append(_x_source(call, rows))
    if labels.dev:
        table_sources.append(_plain(call[].y.data, labels.label_words))
        table_sources.append(_plain(call[].dst.data, labels.K))
    else:
        table_sources.append(_plain(call[].y.data, n))
    table_sources.append(_plain(Int(done.arena.f32(o.cnt)), K))
    if weighted:
        table_sources.append(_plain(call[].weights.data, n))
    if prev_words > 0:
        table_sources.append(_plain(Int(prev[].feature_count.unsafe_ptr()), prev_words))
    var table = cls_borrowed_run(_run_plan(call), second, table_sources, call[].scope, call[].pin_kept)
    if t.neg != CLS_NONE and table.arena.f32(t.neg)[unsafe_offset=0] > 0:
        call[].value = Float64(table.arena.f32(t.neg)[unsafe_offset=0])
        _ = table^
        _ = done^
        return
    var words = d * K * cmax
    _keep_into(slot[].class_count, done.arena.f32(o.cnt), K)
    _keep_into(slot[].log_prior, done.arena.f32(o.clp), K)
    _ = done^  # the first arena is read by the second run and the copies above
    _keep_retiring(slot[].feature_count, slot[].retired, table.arena.f32(t.cc), words)
    _keep_retiring(slot[].log_prob, slot[].retired, table.arena.f32(t.flp), words)
    _ = table^
    # n_categories_ and the scalars in place once `slot` is fitted (same d, same count: a view of either stays the
    # state's); a new state (the first call, or THE PREVIOUS STATE's new one) builds them.
    if slot[].fitted:
        for j in range(d):  # driver-loop: over the feature columns (model structure)
            slot[].categories[j] = Float64(ncat[j])
        slot[].scalars[2] = Float64(cmax)
    else:
        var categories = List[Float64](capacity=d)
        for j in range(d):  # driver-loop: over the feature columns (model structure)
            categories.append(Float64(ncat[j]))
        slot[].categories = categories^
        slot[].scalars = [Float64(d), Float64(K), Float64(cmax)]
    slot[].features = d
    slot[].classes = K
    slot[].label_dtype = MEMBER_I32 if not merge else prev[].label_dtype
    slot[].fitted = True


def _cat_refusals(arena: Int, chk: Int, d: Int, categories: List[Float64]) raises:
    """The door's `_score_refusals` of CategoricalNB over the scoring run's
    column statistics at `chk` (row 3 the minimum, row 4 the maximum): a
    category index outside the fitted range, before any output is written."""
    var words = _F32P(unsafe_from_address=arena)
    for j in range(d):  # driver-loop: over the feature columns' fitted category counts
        if Float64(words[unsafe_offset=chk + 3 * d + j]) < 0:
            raise Error("IndexError: mojolearn: CategoricalNB got a category index outside the fitted range")
    for j in range(d):  # driver-loop: over the feature columns' fitted category counts
        if Int(Float64(words[unsafe_offset=chk + 4 * d + j])) >= Int(categories[j]):
            raise Error("IndexError: mojolearn: CategoricalNB got a category index outside the fitted range")


def _score_query(call: _Call, operation: Int, estimator: String) raises -> Int:
    """The family query of a PREDICT (MEMBER_FAMILY_QUERY: call.block), else 0."""
    var query = call[].block if (operation == MEMBER_OP_PREDICT
                                 and (call[].flags & MEMBER_FAMILY_QUERY) != 0) else 0
    if query != 0 and query != NB_QUERY_LOG_PROBA and query != NB_QUERY_JOINT:
        raise Error("ValueError: a " + estimator + " member has no family query " + String(query))
    return query


def _score_dst_check(call: _Call, n: Int, K: Int, proba: Bool, query: Int, p64: Bool, estimator: String) raises:
    """The output view a scoring operation writes: dense host, its shape and type."""
    if not call[].dst.given() or call[].dst.home != 0 or call[].dst.stride != call[].dst.cols or call[].dst.offset != 0:
        raise Error("TypeError: a " + estimator + " member writes a dense host view")
    if query != 0:
        if call[].dst.rows != n or call[].dst.cols != K or call[].dst.dtype != MEMBER_F32:
            raise Error("ValueError: the log-probability buffer holds " + String(K) + " float32 values per row of X")
    elif proba:
        if call[].dst.rows != n or call[].dst.cols != K or call[].dst.dtype != (MEMBER_F64 if p64 else MEMBER_F32):
            raise Error("ValueError: the probability buffer holds " + String(K) + (" float64" if p64 else " float32")
                        + " values per row of X")
    elif (call[].dst.rows != n or call[].dst.cols != 1
            or (call[].dst.dtype != MEMBER_I32 and call[].dst.dtype != MEMBER_I64)):
        raise Error("ValueError: the prediction buffer holds one int32 or int64 class code per row of X")


def _fitted_check(slot: _Slot, estimator: String) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")


def _score(slot: _Slot, call: _Call, operation: Int) raises:
    """predict / predict_proba: the door's scoring program (`_base_scores`)
    with the slot's blocks as its fitted records; a CSR X (NB_X_CSR) takes
    the door's CSR route (`_score_csr`)."""
    if (call[].flags & NB_X_CSR) != 0:
        _score_csr(slot, call, operation)
        return
    _score_dense(slot, call, operation, _Csr(), False)


def _score_dense(slot: _Slot, call: _Call, operation: Int, csr: _Csr, from_csr: Bool) raises:
    """The scoring program over X: the caller's dense view, or (`from_csr`)
    the block the device builds from the CSR arrays (the door's
    `_base_scores` over `csr_dense_x`: its three records first)."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    _fitted_check(slot, estimator)
    var rows = _Rows(csr.n, csr.d, csr.n, 0) if from_csr else _rows(call, estimator)
    var n = rows.n
    var d = slot[].features
    var K = slot[].classes
    if rows.d != d:
        raise Error("mojolearn: X has " + String(rows.d) + " features, but " + estimator + " was fitted with "
                    + String(d))
    if n < 1:
        raise Error("ValueError: a " + estimator + " member scores at least one row")
    var proba = operation == MEMBER_OP_PREDICT_PROBA
    var query = _score_query(call, operation, estimator)
    var p64 = proba and (call[].route.flags & NB_ROUTE_PROBA64) != 0
    # (a slot: float32 words, or float64 ones where the caller made it of them)
    _score_dst_check(call, n, K, proba, query, p64 and (call[].dst.data >= 0 or call[].dst.dtype == MEMBER_F64), estimator)
    var p = slot[].words.unsafe_ptr()
    # The class's fitted records in the order `cls_jll_stages` creates them
    # (a record of no words is not created: no source for it).
    var a = _plain(Int(slot[].theta.unsafe_ptr()), K * d)
    var b = _plain(Int(slot[].variance.unsafe_ptr()), K * d)
    var c = _plain(Int(slot[].constant.unsafe_ptr()), K)
    var has_threshold = False
    var threshold = 0.0
    var cmax = 0
    if kind == NB_KIND_CATEGORICAL:
        # `_flp` and class_log_prior_ (`cls_jll_stages`' CategoricalNB records), the category bound and the
        # blocked column statistics of the range refusals, as the door's `_base_scores`.
        cmax = Int(slot[].scalars[2])
        a = _plain(Int(slot[].log_prob.unsafe_ptr()), len(slot[].log_prob))
        b = _plain(Int(slot[].log_prior.unsafe_ptr()), K)
        c = _plain(0, 0)
    elif kind == NB_KIND_BERNOULLI:
        a = _plain(Int(slot[].w.unsafe_ptr()), K * d)
        b = _plain(Int(slot[].bias.unsafe_ptr()), K)
        c = _plain(0, 0)
        has_threshold = p[unsafe_offset=6] != 0.0
        threshold = p[unsafe_offset=7]
    elif kind != NB_KIND_GAUSSIAN:
        a = _plain(Int(slot[].log_prob.unsafe_ptr()), K * d)
        # ComplementNB adds the class log prior only with one class
        b = _plain(Int(slot[].log_prior.unsafe_ptr()), K if (kind == NB_KIND_MULTINOMIAL or K == 1) else 0)
        c = _plain(0, 0)
    var unsmoothed = _unsmoothed(slot)
    if unsmoothed and kind == NB_KIND_BERNOULLI:
        # the logs themselves, not the folded form (naive_bayes/nb.mojo `bnb_params_unit`): feature_log_prob_, `_w`
        # (the logs of the absences), class_log_prior_
        if len(slot[].log_prob) != K * d or len(slot[].log_prior) != K:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a BernoulliNB state with alpha = 0 scores from its feature_log_prob_ and class_log_prior_")
        a = _plain(Int(slot[].log_prob.unsafe_ptr()), K * d)
        b = _plain(Int(slot[].w.unsafe_ptr()), K * d)
        c = _plain(Int(slot[].log_prior.unsafe_ptr()), K)
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    var sources = List[ClsBorrowed](capacity=6)
    var xo = CLS_NONE
    if from_csr:
        xo = _csr_dense_stage(program, csr, sources)
    var o = cls_unsmoothed_score_program(program, kind, xo, n, d, K, _score_want(proba, query), p64, has_threshold,
                                         threshold) if unsmoothed else (
        cls_score_program(program, kind, xo, n, d, K, a.words, b.words, c.words,
                          _score_want(proba, query), p64, False, has_threshold, threshold, cmax))
    if not from_csr:
        sources.append(_x_source(call, rows))
    sources.append(a)
    if b.words > 0:
        sources.append(b)
    if c.words > 0:
        sources.append(c)
    var wide = _proba_kept(call, program, o, n, K, p64)
    # THE PIN RULE (core/member_abi.mojo `MemberCall.pin`): the run writes
    # `call.pin_kept` at the moment the scope's cache takes the caller's
    # reference, so the caller reads it even when a later stage raises.
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    if kind == NB_KIND_CATEGORICAL:
        _cat_refusals(done.arena.address, o.chk, d, slot[].categories)
    if call[].dst.data < 0:
        _proba_left(call, wide, n * K)
        _ = done^
        return
    _score_write(call, done^, o, n, K, proba, query, p64)


def _proba_kept(call: _Call, mut program: ClsProgram, o: ClsScore, n: Int, K: Int, p64: Bool) raises -> MemberLeft:
    """A HAND-OFF DST (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): the program's probabilities stay on
    the device in the caller's slot (`ClsProgram.keep`); float64 ones in the slot of this call that is answered, which
    `_proba_left` rounds there after the run. A predict's class codes stay in an int32 slot the same way (lane w1132b;
    MEMBER_DEVICE_DST_CODES). Nothing for a host dst. (Queries were refused in the ABI entry, and codes for any other slot.)"""
    if call[].dst.data >= 0:
        return MemberLeft(MemberHandoff())
    if call[].dst.dtype == MEMBER_I32:
        program.keep(o.am, n, fold_x_slot(call[].dst.data))
        return MemberLeft(MemberHandoff())
    if not p64 or call[].dst.dtype == MEMBER_F64:  # (lane w1184: float64 ones as they are, in a slot of float64 words)
        program.keep(o.pp, 2 * n * K if p64 else n * K, fold_x_slot(call[].dst.data))
        return MemberLeft(MemberHandoff())
    var wide = MemberLeft(member_handoff_new(call[].route, n, 2 * K))
    program.keep(o.pp, 2 * n * K, wide.slot.slot)
    return wide^


def _proba_left(call: _Call, wide: MemberLeft, words: Int) raises:
    """`_proba_kept`'s float64 probabilities, rounded once into the caller's slot; nothing for float32 ones."""
    if wide.slot.given():
        member_handoff_narrowed(call[].route, wide.slot, call[].dst.data, words)


def _unsmoothed(slot: _Slot) -> Bool:
    """A MultinomialNB, BernoulliNB or ComplementNB fitted with alpha = 0, whose log probabilities may be infinite:
    `cls_unsmoothed_score_program`. The fit's own word, not the parameter's: set_params(alpha=...) keeps the fit.
    (CategoricalNB looks its logs up and multiplies none.) Once per scoring call."""
    var kind = slot[].kind()
    return (kind == NB_KIND_MULTINOMIAL or kind == NB_KIND_BERNOULLI or kind == NB_KIND_COMPLEMENT) and (
        len(slot[].scalars) == NB_DISCRETE_SCALARS and slot[].scalars[2] != 0.0)


def _score_want(proba: Bool, query: Int) -> Int:
    return CLS_W_PROBA if proba else (CLS_W_LOG if query == NB_QUERY_LOG_PROBA else (
        0 if query == NB_QUERY_JOINT else CLS_W_PREDICT))


def _score_write(call: _Call, var done: ClsBorrowedDone, o: ClsScore, n: Int, K: Int, proba: Bool, query: Int,
                 p64: Bool) raises:
    """The scoring run's answer into the caller's `dst`: the log
    probabilities or joint log likelihood, the probabilities, or the codes."""
    if query != 0:
        # The log probabilities or the joint log likelihood, n x K float32:
        # `done` named again after the copy (its arena).
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
                      src=done.arena.f32(o.lp if query == NB_QUERY_LOG_PROBA else o.jll), count=n * K)
        _ = done^
        return
    if proba:
        # float64 probabilities are two arena words each
        # `done` owns the arena the copy reads: named again after the copy
        # (Mojo frees a local at its last named use; mf-gate-fix-a 2026-11-23:
        # the copy read the freed arena, a segfault once the arena was large
        # enough to be unmapped, trees_shap test_agnostic_categorical_member).
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=done.arena.f32(o.pp),
                      count=(2 if p64 else 1) * n * K)
        _ = done^
        return
    # `found` points into the run's arena: `done` is named again after each
    # read (Mojo frees a local at its last named use; the arena is freed with
    # it). Proving suite 2026-11-22: a member's codes were read from the freed
    # arena and Voting / MultiOutput over a device="cpu" member refused
    # "code out of range".
    var found = _I32P(unsafe_from_address=done.arena.address + 4 * o.am)
    if call[].dst.dtype == MEMBER_I32:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=call[].dst.data), src=found, count=n)
        _ = done^
        return
    # int64 output: the codes widened in chunks across the host's cores.
    host_widen_index_i64(Int(found), call[].dst.data, n)
    _ = done^


@fieldwise_init
struct _Csr(ImplicitlyCopyable, Movable):
    """A CSR X (NB_X_CSR): the host addresses of indptr (n + 1 int32),
    indices (nnz int32) and data (nnz float32), and n, d, nnz."""
    var indptr: Int
    var indices: Int
    var data: Int
    var n: Int
    var d: Int
    var nnz: Int

    def __init__(out self):
        self.indptr = 0
        self.indices = 0
        self.data = 0
        self.n = 0
        self.d = 0
        self.nnz = 0


def _csr_of(call: _Call, estimator: String) raises -> _Csr:
    """The CSR record of `call.column_index` (NB_X_CSR), MultinomialNB and
    ComplementNB only, on a route whose image has the CSR entries."""
    var record = call[].column_index
    if not record.dense_host(MEMBER_I64) or record.rows * record.cols != 6:
        raise Error("TypeError: a " + estimator + " member reads a CSR X as one host int64 record of six words")
    var w = _I64P(unsafe_from_address=record.data)
    var csr = _Csr(Int(w[unsafe_offset=0]), Int(w[unsafe_offset=1]), Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]))
    if csr.indptr == 0 or (csr.nnz > 0 and (csr.indices == 0 or csr.data == 0)):
        raise Error("TypeError: a " + estimator + " member's CSR X has no words")
    return csr


def _csr_kind_check(kind: Int, flags: Int, estimator: String, entry: String) raises:
    if kind != NB_KIND_MULTINOMIAL and kind != NB_KIND_COMPLEMENT:
        raise Error("TypeError: a " + estimator + " member reads X as a dense host float32 view")
    if (flags & NB_ROUTE_CSR) == 0:
        raise Error("RuntimeError: the numeric mode's binding has no " + entry)


def _csr_dense_stage(mut program: ClsProgram, csr: _Csr, mut sources: List[ClsBorrowed]) raises -> Int:
    """The door's `csr_dense_x`: the X block the device builds from the CSR
    arrays (op NB_OP_CSR_DENSE), its three records appended to `sources`."""
    if csr.n * csr.d > 2147483647:
        raise Error("mojolearn: X exceeds the native Int32 indexing bound")
    var xo = program.work(csr.n * csr.d)
    var ip = cls_buffer(program, csr.n + 1)
    var ix = cls_buffer(program, csr.nnz)
    var dv = cls_buffer(program, csr.nnz)
    var words: List[Int] = [ip, ix, dv, csr.d, xo]
    program.stage(NB_OP_CSR_DENSE, csr.n, words)
    sources.append(_plain(csr.indptr, csr.n + 1))
    sources.append(_plain(csr.indices, csr.nnz))
    sources.append(_plain(csr.data, csr.nnz))
    return xo


def _score_csr(slot: _Slot, call: _Call, operation: Int) raises:
    """The door's `_scores` CSR route (MultinomialNB, ComplementNB): the
    joint log likelihood of the CSR rows on the host image's CSR entry
    (`nb_csr_jll`; IDENTICAL `nb_csr_jll_chk`, whose refusal of a row takes
    the dense scoring program over the device-built block, or answers
    NB_CSR_DENSIFY without NB_ROUTE_CSR_DENSE), then the tail stages."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    _fitted_check(slot, estimator)
    var csr = _csr_of(call, estimator)
    var n = csr.n
    var d = slot[].features
    var K = slot[].classes
    if csr.d != d:
        raise Error("mojolearn: X has " + String(csr.d) + " features, but " + estimator + " was fitted with "
                    + String(d))
    _csr_kind_check(kind, call[].route.flags, estimator, "x_prep_nb_csr_jll")
    if n < 1:
        raise Error("ValueError: a " + estimator + " member scores at least one row")
    var proba = operation == MEMBER_OP_PREDICT_PROBA
    var query = _score_query(call, operation, estimator)
    var p64 = proba and (call[].route.flags & NB_ROUTE_PROBA64) != 0
    # (a slot: float32 words, or float64 ones where the caller made it of them)
    _score_dst_check(call, n, K, proba, query, p64 and (call[].dst.data >= 0 or call[].dst.dtype == MEMBER_F64), estimator)
    if _unsmoothed(slot):
        # alpha = 0: the CSR kernel multiplies a stored zero by an infinite log probability, so the rows take the
        # unsmoothed program over the dense block (built on the device where the image can, else by the caller)
        if (call[].route.flags & NB_ROUTE_CSR_DENSE) == 0:
            call[].value = NB_CSR_DENSIFY
            return
        _score_dense(slot, call, operation, csr, True)
        return
    var jll_h = List[Float32](length=n * K, fill=Float32(0))
    var flag = List[Int32](length=1, fill=Int32(0))
    var flp = Int(slot[].log_prob.unsafe_ptr())
    # ComplementNB adds the class log prior only with one class
    var bias = Int(slot[].log_prior.unsafe_ptr()) if (kind == NB_KIND_MULTINOMIAL or K == 1) else 0
    var identical = call[].route.mode == 1
    var ran = False
    comptime if _NB_CSR_IDN:
        if identical:
            # the dense chain without its zero terms; a row whose columns do not
            # ascend strictly takes the dense program, its block built on the device
            nb_csr_jll_chk(n, d, K, csr.nnz, csr.indptr, csr.indices, csr.data, flp, bias,
                           Int(jll_h.unsafe_ptr()), Int(flag.unsafe_ptr()))
            ran = True
    comptime if _NB_CSR_FAST:
        if not identical:
            nb_csr_jll(n, d, K, csr.nnz, csr.indptr, csr.indices, csr.data, flp, bias, Int(jll_h.unsafe_ptr()))
            ran = True
    if not ran:
        raise Error("RuntimeError: the numeric mode's binding has no x_prep_nb_csr_jll")
    if identical and flag[0] != 0:
        if (call[].route.flags & NB_ROUTE_CSR_DENSE) == 0:
            call[].value = NB_CSR_DENSIFY
            return
        _score_dense(slot, call, operation, csr, True)
        return
    call[].value = 0.0
    var p = slot[].words.unsafe_ptr()
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    var z = program.alloc(n * K)
    var jll = program.alloc(n * K)
    var h = cls_buffer(program, n * K)
    var add: List[Int] = [h, z, jll]
    program.stage(CLS_OP_ADD_ARRAYS, n * K, add)
    var o = cls_tail_stages(program, n, d, K, jll, _score_want(proba, query), p64, False, CLS_NONE)
    var sources = List[ClsBorrowed](capacity=1)
    sources.append(_plain(Int(jll_h.unsafe_ptr()), n * K))
    call[].came_home()  # the joint log likelihood of the CSR rows, which the tail's program uploads
    var wide = _proba_kept(call, program, o, n, K, p64)
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    _ = len(jll_h)  # read by address through the run above
    if call[].dst.data < 0:
        _proba_left(call, wide, n * K)
        _ = done^
        return
    _score_write(call, done^, o, n, K, proba, query, p64)


def _fit_discrete_csr(slot: _Slot, call: _Call) raises:
    """The door's `_fit_counts_csr` (MultinomialNB, ComplementNB; no sample
    weights): the counts of the CSR rows on the image's CSR entry
    (`nb_csr_fit`; IDENTICAL `nb_csr_fit_int`, whose level 1 takes the dense
    fit program over the device-built block, or answers NB_CSR_DENSIFY
    without NB_ROUTE_CSR_DENSE), the door's refusal of a negative word, then
    the counts into a program with the prior stages and the class's
    parameter stage (`cls_dnb_params`). Same entries, stages and order."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    var csr = _csr_of(call, estimator)
    _csr_kind_check(kind, call[].route.flags, estimator, "x_prep_nb_csr_fit")
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    var n = csr.n
    var d = csr.d
    var K = call[].classes
    if n < 1 or d < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one row and one feature")
    if K < 1:
        raise Error("ValueError: a " + estimator + " member fits at least one class (call.classes)")
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member's CSR fit takes no sample weights")
    if not call[].y.dense_host(MEMBER_I32) or call[].y.cols != 1 or call[].y.rows != n:
        raise Error("TypeError: a " + estimator + " member's CSR fit reads y as one host int32 column of class "
                    + "codes, one per row of X")
    var fc = List[Float32](length=K * d, fill=Float32(0))
    var cnt = List[Float32](length=K, fill=Float32(0))
    var flag = List[Int32](length=1, fill=Int32(0))
    var identical = call[].route.mode == 1
    var ran = False
    comptime if _NB_CSR_IDN:
        if identical:
            nb_csr_fit_int(n, d, K, csr.nnz, csr.indptr, csr.indices, csr.data, call[].y.data,
                           Int(fc.unsafe_ptr()), Int(cnt.unsafe_ptr()), Int(flag.unsafe_ptr()))
            ran = True
    comptime if _NB_CSR_FAST:
        if not identical:
            nb_csr_fit(n, d, K, csr.nnz, csr.indptr, csr.indices, csr.data, call[].y.data,
                       Int(fc.unsafe_ptr()), Int(cnt.unsafe_ptr()), Int(flag.unsafe_ptr()))
            ran = True
    if not ran:
        raise Error("RuntimeError: the numeric mode's binding has no x_prep_nb_csr_fit")
    var level = Int(flag[0])
    if identical:
        # x_prep/fastnb_csr.mojo: 2 a negative value; 1 a value the CSR route
        # does not take (the dense program runs)
        if level == 1:
            if (call[].route.flags & NB_ROUTE_CSR_DENSE) == 0:
                call[].value = NB_CSR_DENSIFY
                return
            _fit_discrete_from(slot, call, csr, True)
            return
        level = 1 if level == 2 else 0
    if level != 0:
        raise Error("mojolearn: Negative values in data passed to " + estimator + " (input X)")
    call[].value = 0.0
    var p = slot[].words.unsafe_ptr()
    var priors = _priors(slot, K, estimator)
    var prior = CLS_PRIOR_UNIFORM
    if len(priors) != 0:
        prior = CLS_PRIOR_GIVEN
    elif p[unsafe_offset=5] != 0.0:
        prior = CLS_PRIOR_FIT
    var program = ClsProgram(p[unsafe_offset=3] != 0.0)
    var st = program.alloc(6 * d)
    var z = program.alloc(K * d)
    var cnt_o = program.alloc(K)
    var fc_o = program.alloc(K * d)
    var clp = program.alloc(K)
    var co = cls_buffer(program, K)
    var add_counts: List[Int] = [co, z, cnt_o]
    program.stage(CLS_OP_ADD_ARRAYS, K, add_counts)
    var fo = cls_buffer(program, K * d)
    var add_features: List[Int] = [fo, z, fc_o]
    program.stage(CLS_OP_ADD_ARRAYS, K * d, add_features)
    cls_prior_stages(program, prior, priors, K, cnt_o, clp)
    var c = ClsCounts(n, d, K, st, cnt_o, fc_o, clp)
    var alphas = _smoothings(slot, d)
    var o = cls_dnb_params(program, kind, c, alphas, p[unsafe_offset=8] != 0.0)
    # record order: the CSR class counts, then the feature counts
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(_plain(Int(cnt.unsafe_ptr()), K))
    sources.append(_plain(Int(fc.unsafe_ptr()), K * d))
    var done = cls_borrowed_run(_run_plan(call), program, sources, call[].scope, call[].pin_kept)
    _ = len(cnt)  # read by address through the run above
    _ = len(fc)
    # the door's `_check_nonnegative` over the program's (zero) column statistics
    var minimum = done.arena.f32(c.st + 3 * d)
    for j in range(d):  # driver-loop: over the per-column minimum statistics (feature count)
        if minimum[unsafe_offset=j] < 0:
            raise Error("mojolearn: Negative values in data passed to " + estimator + " (input X)")
    _discrete_keep(slot, done^, kind, c, o.flp, o.w, o.bias, d, K, alphas, MEMBER_I32)


def _block_count(kind: Int) -> Int:
    if kind == NB_KIND_GAUSSIAN or kind == NB_KIND_BERNOULLI:
        return 7
    if kind == NB_KIND_CATEGORICAL:
        return 6
    return 5


def _scalar_count(kind: Int) -> Int:
    if kind == NB_KIND_CATEGORICAL:
        return NB_CATEGORICAL_SCALARS
    return NB_GAUSSIAN_SCALARS if kind == NB_KIND_GAUSSIAN else NB_DISCRETE_SCALARS


def _block_at(kind: Int, index: Int) -> Int:
    # The block of an index in the kind's order (the module docstring).
    if index == 0:
        return MEMBER_BLOCK_SCALARS
    if kind == NB_KIND_GAUSSIAN:
        return NB_BLOCK_THETA + index - 1
    if index == 1:
        return NB_BLOCK_LOG_PROB
    if index == 2:
        return NB_BLOCK_LOG_PRIOR
    if index == 3:
        return NB_BLOCK_FEATURE_COUNT
    if index == 4:
        return NB_BLOCK_CLASS_COUNT
    if kind == NB_KIND_CATEGORICAL:
        return NB_BLOCK_CATEGORIES
    return NB_BLOCK_W if index == 5 else NB_BLOCK_BIAS


def _has_block(kind: Int, block: Int) -> Bool:
    for index in range(1, _block_count(kind)):  # driver-loop: over the kind's at most six family blocks
        if _block_at(kind, index) == block:
            return True
    return False


def _block_view(slot: _Slot, block: Int) raises -> MemberMatrix:
    var K = slot[].classes
    var d = slot[].features
    if slot[].kind() == NB_KIND_CATEGORICAL:
        var cmax = Int(slot[].scalars[2])
        if block == NB_BLOCK_LOG_PROB:
            return MemberMatrix(Int(slot[].log_prob.unsafe_ptr()), d * K, cmax)
        if block == NB_BLOCK_FEATURE_COUNT:
            return MemberMatrix(Int(slot[].feature_count.unsafe_ptr()), d * K, cmax)
        if block == NB_BLOCK_CATEGORIES:
            return MemberMatrix(Int(slot[].categories.unsafe_ptr()), 1, d, MEMBER_F64)
    if block == NB_BLOCK_THETA:
        return MemberMatrix(Int(slot[].theta.unsafe_ptr()), K, d)
    if block == NB_BLOCK_VAR:
        return MemberMatrix(Int(slot[].variance.unsafe_ptr()), K, d)
    if block == NB_BLOCK_CONST:
        return MemberMatrix(Int(slot[].constant.unsafe_ptr()), 1, K)
    if block == NB_BLOCK_CLASS_COUNT:
        return MemberMatrix(Int(slot[].class_count.unsafe_ptr()), 1, K)
    if block == NB_BLOCK_CLASS_PRIOR:
        return MemberMatrix(Int(slot[].class_prior.unsafe_ptr()), 1, K)
    if block == NB_BLOCK_RAW_VAR:
        return MemberMatrix(Int(slot[].raw_variance.unsafe_ptr()), K, d)
    if block == NB_BLOCK_LOG_PROB:
        return MemberMatrix(Int(slot[].log_prob.unsafe_ptr()), K, d)
    if block == NB_BLOCK_LOG_PRIOR:
        return MemberMatrix(Int(slot[].log_prior.unsafe_ptr()), 1, K)
    if block == NB_BLOCK_FEATURE_COUNT:
        return MemberMatrix(Int(slot[].feature_count.unsafe_ptr()), K, d)
    if block == NB_BLOCK_W:
        return MemberMatrix(Int(slot[].w.unsafe_ptr()), K, d)
    return MemberMatrix(Int(slot[].bias.unsafe_ptr()), 1, K)


def _block_words(slot: _Slot, block: Int) -> Int:
    """The words a fitted block holds (0: a scoring state does not hold it, NB_IMPORT_SCORED)."""
    if block == NB_BLOCK_THETA:
        return len(slot[].theta)
    if block == NB_BLOCK_VAR:
        return len(slot[].variance)
    if block == NB_BLOCK_CONST:
        return len(slot[].constant)
    if block == NB_BLOCK_CLASS_COUNT:
        return len(slot[].class_count)
    if block == NB_BLOCK_CLASS_PRIOR:
        return len(slot[].class_prior)
    if block == NB_BLOCK_RAW_VAR:
        return len(slot[].raw_variance)
    if block == NB_BLOCK_LOG_PROB:
        return len(slot[].log_prob)
    if block == NB_BLOCK_LOG_PRIOR:
        return len(slot[].log_prior)
    if block == NB_BLOCK_FEATURE_COUNT:
        return len(slot[].feature_count)
    if block == NB_BLOCK_W:
        return len(slot[].w)
    if block == NB_BLOCK_CATEGORIES:
        return len(slot[].categories)
    return len(slot[].bias)


def _cat_item_view(slot: _Slot, block: Int) raises -> MemberMatrix:
    """One item of CategoricalNB's category_count_ (even offset from NB_BLOCK_CAT_ITEMS) or feature_log_prob_ (odd):
    feature j's classes x n_categories_[j] float32 words of `_cc` / `_flp`, a view with row stride cmax (the note at
    NB_BLOCK_CAT_ITEMS). A feature outside the fit is refused in words; a block a scoring state does not hold
    (NB_IMPORT_SCORED: `_cc` may be absent) answers zero rows, as `_export` does for a whole block. Once per item read
    (the C library's mojolearn_estimator_attribute_item); no copy."""
    var offset = block - NB_BLOCK_CAT_ITEMS
    var j = offset // 2
    var d = slot[].features
    var K = slot[].classes
    if j >= d:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CategoricalNB member has no fitted block " + String(block) + " (feature " + String(j)
                    + " of " + String(d) + ")")
    var cmax = Int(slot[].scalars[2])
    var counts = offset % 2 == 0
    var words = len(slot[].feature_count) if counts else len(slot[].log_prob)
    var base = Int(slot[].feature_count.unsafe_ptr()) if counts else Int(slot[].log_prob.unsafe_ptr())
    var view = MemberMatrix(base + j * K * cmax * size_of[Float32](), K, Int(slot[].categories[j]))
    view.stride = cmax
    if words != d * K * cmax:
        view.rows = 0  # NB_IMPORT_SCORED without `_cc`: nothing to read
    return view^


def _held(words: Int, full: Int, scored: Bool) -> Bool:
    """A block's completeness at MEMBER_IMPORT_DONE: whole, or (a scoring state, NB_IMPORT_SCORED, for a block
    its scoring does not read) not held at all."""
    return words == full or (scored and words == 0)


def _fill_feature_all(slot: _Slot):
    """ComplementNB's feature_all_ (scikit-learn: feature_count_.sum(axis=0)): each feature's counts summed over the
    classes in class order, into the slot's own d words (allocated once per fit, refilled in place, so a view an
    earlier read published stays valid until the next fit; a partial_fit since is reflected). Only at this block's
    EXPORT: K x d additions per read, nothing on a fit or a predict."""
    var K = slot[].classes
    var d = slot[].features
    if len(slot[].feature_all) != d:
        slot[].feature_all = List[Float32](length=d, fill=Float32(0))
    if len(slot[].feature_count) != K * d:
        return
    for j in range(d):  # driver-loop: over the features of one attribute read (no fit or predict reaches it)
        var total = Float32(0)
        for c in range(K):  # small-loop(the classes, in order)
            total += slot[].feature_count[c * d + j]
        slot[].feature_all[j] = total


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _block_count(kind):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block index " + String(block))
        block = _block_at(kind, block)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif kind == NB_KIND_CATEGORICAL and block >= NB_BLOCK_CAT_ITEMS:
        call[].dst = _cat_item_view(slot, block)
    elif kind == NB_KIND_COMPLEMENT and block == NB_BLOCK_FEATURE_ALL:
        _fill_feature_all(slot)
        call[].dst = MemberMatrix(Int(slot[].feature_all.unsafe_ptr()), 1, slot[].features)
        if len(slot[].feature_count) != slot[].classes * slot[].features:
            call[].dst.rows = 0  # a scoring state (NB_IMPORT_SCORED) holds no feature_count_ to sum
    elif _has_block(kind, block):
        call[].dst = _block_view(slot, block)
        if _block_words(slot, block) == 0:
            # A block a scoring state does not hold (NB_IMPORT_SCORED): zero rows, so nothing is published.
            # A fitted state holds every block (K, d >= 1): this never applies to it.
            call[].dst.rows = 0
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = _block_count(kind)


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var kind = slot[].kind()
    var estimator = _kind_name(kind)
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    if block == MEMBER_BLOCK_SCALARS:
        var count = _scalar_count(kind)
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is " + String(count)
                        + " host float64 words (n_features_in_, classes"
                        + (", cmax)" if kind == NB_KIND_CATEGORICAL else (
                            ", epsilon_)" if kind == NB_KIND_GAUSSIAN else ", whether alpha was 0)")))
        var given = _F64P(unsafe_from_address=call[].x.data)
        var scalars = List[Float64](capacity=count)
        for i in range(count):  # driver-loop: over the three scalar words
            scalars.append(given[unsafe_offset=i])
        slot[].scalars = scalars^
    elif block == NB_BLOCK_CATEGORIES and kind == NB_KIND_CATEGORICAL:
        var size = call[].x.rows * call[].x.cols
        if size < 1 or not call[].x.dense_host(MEMBER_F64):
            raise Error("TypeError: a CategoricalNB member reads n_categories_ as a dense host float64 view")
        var given = _F64P(unsafe_from_address=call[].x.data)
        var categories = List[Float64](capacity=size)
        for j in range(size):  # driver-loop: over the feature columns (model structure)
            categories.append(given[unsafe_offset=j])
        slot[].categories = categories^
    elif _has_block(kind, block):
        var size = call[].x.rows * call[].x.cols
        if size > 0 and not call[].x.dense_host(MEMBER_F32):
            raise Error("TypeError: a " + estimator + " member reads a fitted block as a dense host float32 view")
        # An empty block is what `_export` answers for one a scoring state (NB_IMPORT_SCORED) does not hold, so the
        # SAVE walk of such a state carries it empty (lane SFIX-RESTORE: its restore refused it); the completion's
        # `_held` decides whether the state may lack it.
        var words = _copy_out(_F32P(unsafe_from_address=call[].x.data), size) if size > 0 else List[Float32]()
        if block == NB_BLOCK_THETA:
            slot[].theta = words^
        elif block == NB_BLOCK_VAR:
            slot[].variance = words^
        elif block == NB_BLOCK_CONST:
            slot[].constant = words^
        elif block == NB_BLOCK_CLASS_COUNT:
            slot[].class_count = words^
        elif block == NB_BLOCK_CLASS_PRIOR:
            slot[].class_prior = words^
        elif block == NB_BLOCK_RAW_VAR:
            slot[].raw_variance = words^
        elif block == NB_BLOCK_LOG_PROB:
            slot[].log_prob = words^
        elif block == NB_BLOCK_LOG_PRIOR:
            slot[].log_prior = words^
        elif block == NB_BLOCK_FEATURE_COUNT:
            slot[].feature_count = words^
        elif block == NB_BLOCK_W:
            slot[].w = words^
        else:
            slot[].bias = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _scalar_count(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var d = Int(slot[].scalars[0])
    var K = Int(slot[].scalars[1])
    # NB_IMPORT_SCORED: the blocks the scoring program does not read may be absent (`_held`); every scored block
    # is whole as before. Off: `_held` is plain equality, the old rule word for word.
    var scored = (call[].flags & NB_IMPORT_SCORED) != 0
    var whole = d >= 1 and K >= 1 and _held(len(slot[].class_count), K, scored)
    if kind == NB_KIND_CATEGORICAL:
        var cmax = Int(slot[].scalars[2])
        # By division too (R3-SAVE's form): `cmax` is the pickled `_cmax`, so `d * K * cmax` can wrap onto a held
        # length; the quotient matches only when the true product does (`whole` is False before any d or K of 0).
        whole = (whole and cmax >= 1 and len(slot[].log_prob) == d * K * cmax
                 and len(slot[].log_prob) // d // K == cmax and len(slot[].log_prior) == K
                 and _held(len(slot[].feature_count), d * K * cmax, scored)
                 and (len(slot[].feature_count) // d // K == cmax or (scored and len(slot[].feature_count) == 0))
                 and len(slot[].categories) == d)
    elif kind == NB_KIND_GAUSSIAN:
        whole = (whole and len(slot[].theta) == K * d and len(slot[].variance) == K * d and len(slot[].constant) == K
                 and _held(len(slot[].class_prior), K, scored) and _held(len(slot[].raw_variance), K * d, scored))
    else:
        # BernoulliNB scores from _w / _bias only; ComplementNB reads class_log_prior_ with one class only.
        var bernoulli = kind == NB_KIND_BERNOULLI
        var prior_read = kind == NB_KIND_MULTINOMIAL or (kind == NB_KIND_COMPLEMENT and K == 1)
        whole = (whole and _held(len(slot[].log_prob), K * d, scored and bernoulli)
                 and _held(len(slot[].log_prior), K, scored and not prior_read)
                 and _held(len(slot[].feature_count), K * d, scored))
        if bernoulli:
            whole = whole and len(slot[].w) == K * d and len(slot[].bias) == K
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].features = d
    slot[].classes = K
    # lane w723a: a fit's class codes are int32 through the C interface, so a loaded state's predict of a fit on codes
    # answers int32 as the fitted state's does (it answered int64)
    slot[].label_dtype = MEMBER_I32
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """`call.out_cols`, `call.out_dtype` and `call.classes` of predict and
    predict_proba, with a state (its fitted class count and label type) or
    without one (the caller's `call.classes`; every kind answers alike)."""
    var asked = call[].flags
    var classes = call[].classes
    var label_dtype = MEMBER_I64
    var estimator = String("NaiveBayes")
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        estimator = _kind_name(slot[].kind())
        if slot[].fitted:
            classes = slot[].classes
            label_dtype = slot[].label_dtype
    if asked == MEMBER_OP_PREDICT:
        call[].out_cols = 1
        call[].out_dtype = label_dtype
    elif asked == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F64 if (call[].route.flags & NB_ROUTE_PROBA64) != 0 else MEMBER_F32
        if call[].out_dtype == MEMBER_F64:
            member_second_there(call)  # (lane w1184: left unrounded in a slot of float64 words, `_proba_kept`)
    else:
        member_unsupported(estimator, asked)
    call[].classes = classes


def _new(call: _Call) raises:
    """MEMBER_OP_NEW: the parameter words checked (kind, counts, ranges)
    and kept in a new state."""
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a NaiveBayes member takes its parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if Float64(kind) != source[unsafe_offset=0] or not naive_bayes_kind_published(kind):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: NaiveBayes member kind " + String(source[unsafe_offset=0]) + " is not published")
    var estimator = _kind_name(kind)
    var head = NB_GAUSSIAN_PARAM_HEAD if kind == NB_KIND_GAUSSIAN else NB_DISCRETE_PARAM_HEAD
    var shape = "ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member takes " + String(head) + " parameter words and its priors"
    if call[].param_count < head:
        raise Error(shape)
    var prior_count = Int(source[unsafe_offset=4])
    # CategoricalNB's min_categories list follows its priors (word 8: its count).
    var listed = Int(source[unsafe_offset=8]) if kind == NB_KIND_CATEGORICAL else 0
    var smoothings = _smoothing_count(kind, source[unsafe_offset=2])
    if (Float64(prior_count) != source[unsafe_offset=4] or prior_count < 0 or listed < 0 or smoothings < 0
            or call[].param_count != head + smoothings + prior_count + listed):
        raise Error(shape)
    for i in range(smoothings):  # driver-loop: over the smoothings given (feature count)
        if not (source[unsafe_offset=head + i] >= 0.0):
            raise Error("ValueError: All values in alpha must be greater than 0.")
    if kind == NB_KIND_GAUSSIAN:
        if not (source[unsafe_offset=1] >= 0.0):
            raise Error("mojolearn: GaussianNB var_smoothing must be a non-negative number")
    elif not (source[unsafe_offset=1] >= 0.0):
        raise Error("mojolearn: " + estimator + " alpha must be a non-negative number")
    var words = List[Float64](length=call[].param_count, fill=0.0)
    for index in range(call[].param_count):  # driver-loop: the parameter words
        words[index] = source[unsafe_offset=index]
    call[].state = _mint(words^)


def _naive_bayes_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # Every published kind honors the same bits. Scope and row index
        # depend on the route the caller resolved, never on the state.
        return _capabilities(call[].route.flags)
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    # A host int32 row index (a meta-estimator's draws): widened once to the
    # int64 row numbers every kind reads, the caller's view restored after.
    var given = call[].row_index
    var wide = List[Int64]()
    var widened = nb_wide_index(call, wide)
    try:
        if operation == MEMBER_OP_FIT:
            if slot[].kind() == NB_KIND_GAUSSIAN:
                _fit_gaussian(slot, call)
            elif slot[].kind() == NB_KIND_CATEGORICAL:
                _fit_categorical(slot, call)
            else:
                _fit_discrete(slot, call)
        elif operation == MEMBER_OP_PARTIAL_FIT:
            var prev = _partial_previous(slot, call)
            if slot[].kind() == NB_KIND_GAUSSIAN:
                _partial_gaussian(prev, slot, call)
            elif slot[].kind() == NB_KIND_CATEGORICAL:
                _partial_categorical(prev, slot, call)
            else:
                _partial_discrete(prev, slot, call)
        elif operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA:
            _score(slot, call, operation)
        elif operation == MEMBER_OP_EXPORT:
            _export(slot, call)
        elif operation == MEMBER_OP_IMPORT:
            _import(slot, call)
        else:
            member_unsupported(_kind_name(slot[].kind()), operation)
    finally:
        if widened:
            call[].row_index = given
    _ = wide^
    return 0


def naive_bayes_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NaiveBayes family (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var handed = MemberHanded(given, operation, "NaiveBayes", False, True)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given and not left.open_codes(given):  # (lane w1132b: predict's codes in an int32 slot)
                left.refuse(_kind_name(_STORE.state(given[].state)[].kind()), operation == MEMBER_OP_PREDICT,
                            (given[].flags & MEMBER_FAMILY_QUERY) != 0)
                left.open_slot(given, (given[].route.flags & NB_ROUTE_PROBA64) != 0)  # (probabilities, its only rows)
            word = _naive_bayes_member(operation, address)
        finally:
            left.close(given)
            handed.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
