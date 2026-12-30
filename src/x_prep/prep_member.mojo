# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Prep family as MEMBERS (core/member_abi.mojo): RobustScaler (kind 0),
MaxAbsScaler (kind 1), Binarizer (kind 2), Normalizer (kind 3),
PolynomialFeatures (kind 4), QuantileTransformer (kind 5) and
PowerTransformer (kind 6), SimpleImputer (kind 7), KBinsDiscretizer (kind 8),
SplineTransformer (kind 9), OrdinalEncoder (kind 10) and OneHotEncoder
(kind 11), the encoders in the restricted form (categories='auto', no
infrequent grouping); TargetEncoder (kind 12, lane pyout-w5-L6: its public
adapter's two-call fit, the flags' note at PREP_TARGET_CATEGORIES).
IterativeImputer is a meta-estimator (x_prep/meta_iterimp_owner.mojo).

One entry, `prep_member_v2`, published by each preprocessing image beside
the scaler member (`prep_member_publish`, bindings/_mojolearn_preprocessing.mojo
and bindings/_mojolearn_preprocessing_host.mojo). RobustScaler runs the
door's own x_prep programs (x_prep/robust_native_run.mojo
`robust_fit_plan` + `robust_fit_program`, `robust_apply_plan` + `robust_apply_program`) through the typed RUN of the
x_prep transport (bindings/x_prep_native_owner_run.mojo `xprep_execute`,
`xprep_release`) over the transport entry of the `DeviceRoute` it is handed
(`second`): the same arena layout, input records, range runner, device
scratch and output region the door built (bindings/robust_native_pack.mojo
`robust_fit` / `robust_transform`, deleted by lane pyout-L6: the public
RobustScaler now runs this member through
providers/python/prep_public_member_door.mojo), so no bit moves. No kernel is
touched. MaxAbsScaler runs its door's x_prep programs the same way
(x_prep/maxabs_native_run.mojo `_maxabs_fit_program`, the affine stage 3;
door bindings/maxabs_native_door.mojo `maxabs_fit` / `_maxabs_apply`). No
score; no inverse_transform for kinds 0 to 4 (their classes have none). Binarizer and
Normalizer are stateless: their fit records X's width only (X is not
uploaded), their transform is the door's one-stage program
(bindings/prep_stateless_native_door.mojo `_transform` binarizer branch,
bindings/prep_normalizer_lifecycle_pack.mojo `_normalizer_apply`).
PolynomialFeatures, QuantileTransformer and PowerTransformer run the stateless
door's programs (bindings/prep_stateless_native_door.mojo `_fit` / `_transform`
polynomial branch, `_quantile_fit` / `_quantile_apply`, `_power_fit` /
`_power_apply`; programs in x_prep/prep_stateless_native_run.mojo) with the
same layouts, inputs and stages. PolynomialFeatures writes the caller's
row-major dst: `order='F'` changes only the public array's memory order, so
the member runs no p2m_transpose stage (the values are the door's).
QuantileTransformer and PowerTransformer publish inverse_transform.
SimpleImputer runs the encode door's typed stage builders
(bindings/prep_encode_imputer_run.mojo `imputer_fit_stage` /
`imputer_transform_stage` on an `EncProgram`, door
bindings/prep_encode_native_door.mojo `_imputer_fit` / `_imputer_transform`):
the member resolves the program's input records itself (owner 0 X, owner 1
the fitted fill vector, -1 the program's own words) and runs it through the
same transport, inout ranges and output region.

Route slots read: `second` the x_prep transport entry; `flags`
PREP_ROUTE_OUT (x_prep_run_out), PREP_ROUTE_SCRATCH (x_prep_run_scratch),
PREP_ROUTE_RANGES (x_prep_run_ranges),
PREP_ROUTE_DEV_PUT (x_prep_dev_put and x_prep_dev_free). The switches the
door reads per call (the R3
`work` choice) are read once at the caller's UNPACK.

MEMBER_OP_NEW parameters, RobustScaler (Float64 words, 9):
  [0] kind: 0 RobustScaler
  [1] with_centering 0 / 1   [2] with_scaling 0 / 1
  [3] quantile_range lower, [4] upper (percent, checked at admission)
  [5] unit_variance 0 / 1
  [6] radix quantile selection 0 / 1 (the door's `select`: fast, Metal, robust_qselect)
  [7] reserved (was the 2048-row statistics blocks bit; written 1, unread)
  [8] R3 work region 0 / 1 (`xprep_r3("work")`)

MEMBER_OP_NEW parameters, MaxAbsScaler (Float64 words, 3):
  [0] kind: 1 MaxAbsScaler
  [1] reserved (was the 2048-row statistics blocks bit; written 1, unread)
  [2] R3 work region 0 / 1 (`xprep_r3("work")`)
MEMBER_OP_NEW parameters, Binarizer (Float64 words, 2): [0] kind 2,
[1] threshold (rounded to float32 at transform, as the door).
MEMBER_OP_NEW parameters, Normalizer (Float64 words, 2): [0] kind 3,
[1] norm: 0 'l1', 1 'l2', 2 'max'.
MEMBER_OP_NEW parameters, PolynomialFeatures (Float64 words, 5): [0] kind 4,
[1] min_degree, [2] max_degree, [3] interaction_only 0 / 1,
[4] include_bias 0 / 1 (order is checked at admission; see above).
MEMBER_OP_NEW parameters, QuantileTransformer (Float64 words, 8): [0] kind 5,
[1] output_distribution: 0 'uniform', 1 'normal', [2] n_quantiles,
[3] subsample (-1: None), [4] seed low 32 bits, [5] seed high 32 bits
(random_state, None = 0), [6] the identical binding's family word
(`x_prep_idn_fam`, 0 on another tier), [7] R3 work region 0 / 1.
MEMBER_OP_NEW parameters, PowerTransformer (Float64 words, 8): [0] kind 6,
[1] method: 0 'yeo-johnson', 1 'box-cox', [2] standardize 0 / 1, [3] the
family word (as QuantileTransformer [6]), [4] the fast binding's
`x_prep_ptimpute_flags` (0 on another tier), [5] host-column binding 0 / 1,
[6] identical tier 0 / 1, [7] R3 work region 0 / 1.
MEMBER_OP_NEW parameters, SimpleImputer (Float64 words, 10): [0] kind 7,
[1] strategy: 0 'mean', 1 'median', 2 'most_frequent', 3 'constant',
[2] a numeric missing_values is marked NaN first 0 / 1, [3] that value,
[4] median by radix select 0 / 1 (the door's `_qselect`), [5] blocked column
statistics 0 / 1 (`x_prep_idn_fam` & IDN_STATS_BLOCKED), [6] fill_value
(constant; 0 for None), [7] keep_empty_features 0 / 1, [8] add_indicator
0 / 1, [9] R3 work region 0 / 1. Output width = kept + indicator columns.
MEMBER_OP_NEW parameters, KBinsDiscretizer (Float64 words, 11 + c): [0] kind
8, [1] encode 0 'onehot', 1 'onehot-dense', 2 'ordinal', [2] strategy 0
'uniform', 3 'kmeans', quantile by quantile_method 1 averaged_inverted_cdf,
2 linear, 4 inverted_cdf, 5 closest_observation, 6
interpolated_inverted_cdf, 7 hazen, 8 weibull, 9 median_unbiased, 10
normal_unbiased, [3] subsample (-1 None), [4] / [5] the uint64 random_state
low / high 32-bit words, [6] blocked column statistics 0 / 1, [7] R3 work
region 0 / 1, [8] c: 0 = one n_bins for every column in [9], [10] 1:
random_state is a RandomState (refused at the draw in the door's words,
`KB_RNG_WORDS`), else c per-column n_bins in [11 .. 11 + c). sample_weight (MEMBER_CAN_SAMPLE_WEIGHT,
this kind only): a dense host float32 vector, one weight per row of X (of
the whole X with a row index). Transform: ordinal codes (features columns)
or one-hot blocks (sum of n_bins_ columns), float32; inverse_transform: the
bin centers (features columns).
MEMBER_OP_NEW parameters, SplineTransformer (Float64 words, 14 + r * c): [0]
kind 9, [1] degree, [2] knots 0 given / 1 'quantile' / 2 'uniform', [3]
n_knots (not given), [4] extrapolation 0 'constant', 1 'continue' or
'error', 2 'linear', 3 'periodic', [5] extrapolation is 'error' 0 / 1, [6]
handle_missing is 'error' 0 / 1, [7] include_bias 0 / 1, [8] the image's
fused route (`x_prep_spline_fused` on the fast build) 0 / 1, [9] blocked
column statistics 0 / 1, [10] R3 work region 0 / 1, [11] order 'F' 0 / 1
(the caller's layout; the member writes row-major dst), [12] r given knot
rows, [13] c their columns (-1: rows of unequal lengths), then the r x c
knots row-major (float32 values). sample_weight as KBinsDiscretizer's.
Transform: n_features_out_ columns, float32.
MEMBER_OP_NEW parameters, OrdinalEncoder (Float64 words, 15 + sections): [0] kind 10,
[1] the category fit route: 0 CAT_FIT_UNIQUE, 1 CAT_FIT_SCAN (the fast
image's unique scans), 2 CAT_FIT_PACK_SORT / 3 CAT_FIT_PACK_PRESENT (the
fast image built with x_prep_cls2_cat: the packed route first, the scan
when it did not hold the values, as the door; an image without ops 157-161,
x_prep/cat_cls2.mojo CAT_PACK_OPS, refuses 2 / 3 at NEW), [2] the C08 fit_transform route 0 / 1 (`x_prep_c08_routes`
bit 4 on the identical image: with `fit_output` the transform reads the
fit's inverse), [3] R3 work region 0 / 1, [4] handle_unknown
'use_encoded_value' 0 / 1 (0: 'error'), [5] unknown_value (NaN allowed; 0
unused), [6] unknown_value is an integer 0 / 1 (how a refusal prints it),
[7] encoded_missing_value (NaN allowed), [8] it is an integer 0 / 1, then
the shared words at t = 9. Transform and inverse_transform: features columns, float32 (codes; NaN
category -> [7], unknown -> [5]); X is every word a category (no finite
refusal, MEMBER_CAN_TEST_ROWS: the estimator's rule, applied in full).
MEMBER_OP_NEW parameters, OneHotEncoder (Float64 words, 12 + sections): [0] kind 11,
[1] / [2] / [3] as OrdinalEncoder's (the C08 route is `x_prep_c08_routes`
bit 2), [4] handle_unknown 0 'error', 1 'ignore', 2 'infrequent_if_exist',
3 'warn' (the transform's warnings are notice words, MEMBER_CAN_NOTICES),
[5] drop 0 None, 1 'first', 2 'if_binary', 3 one category per column (the
drop entries), then the shared words at t = 6. Transform: the one-hot
blocks (sum of the fitted widths columns; known after the fit), float32;
inverse_transform: features columns.
The encoders' shared words (lane mf-enc6; DATA of the estimator read once at
UNPACK): [t] infrequent grouping 0 / 1, [t + 1] max_categories (-1 None),
[t + 2] min_frequency 0 None, 1 a count, 2 a fraction (CAT_MF_*), [t + 3]
its value, [t + 4] c given category lists (-1 'auto'), [t + 5] e given drop
entries; then c lists `[k, k float32 values]` (the user's values as the
door's `encode_given_words` reads them, checked at FIT in the door's order),
or `[-(k + 1), k entries]` for a list with a text in it (lane w938), then
the e drop entries; an entry is `[how it was written, value, m, the m
codepoints of str(value)]` (x_prep/encode_given.mojo). The public encoder adapter's words (lane
pyout-w5-L6, default off): PREP_ENC_WORDS_GIVEN (a transform's current
handle words and fitted lists, in the caller's arena), PREP_ENC_CODES_GIVEN
(the C08 fit's codes), PREP_EXPORT_REFUSED (a refused fit's categories),
and FIT under MEMBER_DST_ARENA (the C08 fit in the caller's arena,
`prep_cat_codes_fit_words`); each note is beside its flag.
MEMBER_OP_NEW parameters, TargetEncoder (Float64 words, 17 + sections; lane
pyout-w5-L6): [0] kind 12, [1] / [2] / [3] as OrdinalEncoder's (the C08
route is `x_prep_c08_routes` bit 1), [4] the codes stay in device scratch
(`x_prep_target_scratch` on the fast image) 0 / 1, [5] the host column's
te_enc grouping (`x_prep_host_column`) 0 / 1, [6] smooth (-1 'auto'), [7]
fit_transform's cv folds, [8] / [9] its seed low / high 32-bit words, [10]
shuffle 0 / 1 ([7..10] 0 for a fit), then the shared words at t = 11 (no
grouping, no drops: only the given category lists). Transform: n_features_in_
x T columns, float32. Its FIT is two calls (PREP_TARGET_CATEGORIES,
PREP_TARGET_RUN).
MEMBER_OP_NEW parameters, Log1pTransformer / ArcsinhTransformer (Float64
words, 5; lane pyout-w5-L6): [0] kind 13, [1] 0 log1p / 1 asinh, [2] log1p
has a base 0 / 1, [3] the base (log1p) or the cofactor (asinh), [4] R3 work
region 0 / 1. FIT records the width; TRANSFORM (and asinh's
INVERSE_TRANSFORM) of dense X or, under MEMBER_X_CSR, a CSR's stored values
(the note at `_apply_sc_pointwise`); state: SCALARS [n_features_in_] only.
MEMBER_OP_NEW parameters, TotalCountNormalizer (Float64 words, 8; lane
pyout-w5-L6): [0] kind 14, [1] target_sum is None (the median) 0 / 1, [2]
target_sum, [3] exclude_highly_expressed 0 / 1, [4] max_fraction, [5]
columns: -2 every column, -1 a boolean mask (FIT `call.y`: its d EXCL
float32 words), k >= 0 indices (FIT `call.y`: k int32 words), [6] R3 work
region 0 / 1, [7] 0. X dense or CSR (as kind 13). State: SCALARS
[n_features_in_, target_sum_], `PREP_BLOCK_CENTER` excluded_ (d words).
TRANSFORM reads target_sum from the caller's words [2] when it passes the
kind's eight.

MaxAbsScaler's direct fit (`maxabs_fit_direct`, x_prep/fastmaxabs.mojo, the
measured PREP3_MAXABS route of the public door; lane pyout-w4-L6) is a member
route: where the image ships it (PREP_ROUTE_MAXABS_DIRECT, the transport
operation XP_MAXABS_FIT_DIRECT) a fit over a whole host X runs it, as the
door did; a fold (row index) keeps the program route.

Views: X dense row-major host float32 (NaN allowed, as the estimator allows
it); no y (ignored), no sample weights (refused, except KBinsDiscretizer and SplineTransformer), no column index, no
device-home view. ROW INDEX (MEMBER_CAN_ROW_INDEX): `call.row_index` a
dense host int32 / int64 vector of rows of the WHOLE X in `call.x` (bounds
checked; repeats allowed); the operation reads those rows, `dst` has one
row per index. On a device route whose image has the range runner, the put
and the device row gather, the whole X is put (or found resident) and the
fold is taken on the device; elsewhere the fold's rows are gathered on the
host. SCOPE (MEMBER_CAN_SCOPE): with `call.scope` >= 0 and `call.pin` != 0
on such a route, the whole X (a fold's base at any size, a plain X from the
scope's floor up) is kept resident in the caller's scope cache: one scope
read, one cache lease and one typed lookup per operation, as the door.
When the cache publishes X it keeps `call.pin` as the entry's pin (one
reference the scope drops at its close) and the member writes
`call.pin_kept` nonzero at that moment (THE PIN RULE, core/member_abi.mojo
`MemberCall.pin`); otherwise it stays 0 and the pin stays the caller's. A caller hands `pin` only for X's own buffer, never for a
gathered fold. `call.fit_output = MEMBER_OP_TRANSFORM` writes the
training rows' transform to `dst` (rows x features): in the fit's own
program when rows * features < 2^27 (the door's fused fit_transform), else
the fit then the transform program, as the door.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), RobustScaler:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_]
  1 `PREP_BLOCK_CENTER` (MEMBER_BLOCK_FAMILY) float32 1 x features (1 x 0 without centering)
  2 `PREP_BLOCK_SCALE` float32 1 x features (1 x 0 without scaling)
MaxAbsScaler:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, n_samples_seen_]
  1 `PREP_BLOCK_MAX_ABS` (= PREP_BLOCK_CENTER) float32 1 x features (max_abs_)
  2 `PREP_BLOCK_SCALE` float32 1 x features (scale_)
Binarizer, Normalizer: 0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_] only.
PolynomialFeatures:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, n_output_features_]
  1 `PREP_BLOCK_POLY_INDEX` (= PREP_BLOCK_CENTER) float32 term feature indices (`_poly_index`)
  2 `PREP_BLOCK_POLY_START` (= PREP_BLOCK_SCALE) float32 term starts (`_poly_start`)
QuantileTransformer:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, n_quantiles_]
  1 `PREP_BLOCK_QUANTILES` (= PREP_BLOCK_CENTER) float32 features x n_quantiles_ (`_q`)
  2 `PREP_BLOCK_REFERENCES` (= PREP_BLOCK_SCALE) float32 n_quantiles_ (references_)
  3 `PREP_BLOCK_EXTRA` float32 n_quantiles_ x features (quantiles_)
PowerTransformer:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_]
  1 `PREP_BLOCK_CENTER` float32 features (`_mean`; 1 x 0 without standardize)
  2 `PREP_BLOCK_SCALE` float32 features (`_scale`; 1 x 0 without standardize)
  3 `PREP_BLOCK_EXTRA` float32 features (lambdas_)
  4 `PREP_BLOCK_ANCHOR` float32 features (`_pt_anchor`; 1 x 0 when not kept)
  5 `PREP_BLOCK_ANCHOR_KIND` float32 features (`_pt_anchor_kind`; 1 x 0 when not kept)
SimpleImputer:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, statistics_ is _fill 0 / 1]
  1 `PREP_BLOCK_CENTER` float32 features (statistics_)
  2 `PREP_BLOCK_SCALE` float32 features (`_fill`)
  3 `PREP_BLOCK_EXTRA` float32 kept column indices (`_keep`)
  4 `PREP_BLOCK_ANCHOR` float32 indicator column indices (`_indicator`)
KBinsDiscretizer:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, `_stride` (max n_bins + 1)]
  1 `PREP_BLOCK_CENTER` float32 features x `_stride` (`_edges`, each row's first n_bins_ + 1 words used)
  2 `PREP_BLOCK_SCALE` float32 features (`_ne`, the edge counts = n_bins_ + 1)
SplineTransformer:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, `_nk`, `_k`, n_features_out_]
  1 `PREP_BLOCK_CENTER` float32 features x (`_nk` + 2 `_k`) (`_knots`; bsplines_, `_lo`, `_hi` are its words)
OrdinalEncoder (the encode door's category record, bindings/prep_encode_cats_run.mojo `CatAuto`):
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, kmax (the widest column's category count)]
  1 `PREP_BLOCK_CENTER` float32 max(features x kmax, 1) (row j's first sizes[j] words: categories_[j])
  2 `PREP_BLOCK_SCALE` float32 features (the category counts)
  3 `PREP_BLOCK_EXTRA` float32 features (`_missing`: the NaN slot, -1 none)
  4 / 5 empty (`PREP_BLOCK_ANCHOR`, `PREP_BLOCK_ANCHOR_KIND`)
  6 `PREP_BLOCK_GROUPS` float32 `_grouping`: per column `[k, k grouped codes]` (k 0: None); 1 x 0: `_grouping` None
  7 `PREP_BLOCK_INFREQUENT` float32 `_infrequent`: per column `[k, k category indices]`; 1 x 0 with no grouping
  last, only for a state fitted on a table with a column of texts: `PREP_BLOCK_TEXTS` uint8 (x_prep/encode_texts.mojo
  `enc_texts_words`); such a column's category words are 0 .. k-1, the places of its texts
OneHotEncoder: OrdinalEncoder's blocks 1-3, then
  4 `PREP_BLOCK_ANCHOR` float32 features (`_drop_after`: the dropped code after the grouping, -1 none)
  5 empty, 6 / 7 as OrdinalEncoder's
  8 `PREP_BLOCK_DROP_IDX` float32 features (drop_idx_, -1 None; 1 x 0 for drop=None)
TargetEncoder (lane pyout-w5-L6):
  0 `MEMBER_BLOCK_SCALARS` float64 [n_features_in_, kmax, T, cmax]
  1 `PREP_BLOCK_CENTER` / 2 `PREP_BLOCK_SCALE`: the category block and sizes, as OrdinalEncoder's (and last, for a
    column of texts, its `PREP_BLOCK_TEXTS`)
  3 `PREP_BLOCK_EXTRA` float32 d x cmax x T (`_enc`), 4 `PREP_BLOCK_ANCHOR` float32 T x 2 (`_meta`)
MEMBER_BLOCK_NOTICES (by name, every kind; OneHotEncoder only sets it): the
last fit_transform's or transform's MEMBER_NOTICE_ONEHOT_UNKNOWN words.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's store): a slot never moves once minted, the lock covers only
mint, free and the handle lookup. Serial by nature here: the store's
bookkeeping; the programs are the family's.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy, bitcast
from core.admitted_refusals import admitted_rows_range_refusal
from core.admitted_refusals import admitted_finite_wording  # FunctionTransformer's validate
from core.host_finite_scan import host_all_finite_f32_strided
from core.seed_u64 import seed_of_word
from x_prep.x_prep_native_owner_run import XprepRunInput
from x_prep.x_prep_native_owner_run import xprep_slot_record  # audit w1027a: `_slot_record`'s body, one for two runners
from x_prep.prep_x_record import (
    PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH, PREP_ROUTE_RANGES, PREP_ROUTE_DEV_PUT, PREP_ROUTE_MAXABS_DIRECT, _PUT_WORDS, PrepXHeld, _resident_pinned, _x_record, _gathered_record,
    _enc_arena_words, _execute, _execute_at,
)
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_MAXABS_FIT_DIRECT
from x_prep.host_zero_arena import HostZeroArena
from x_prep.robust_native_run import (
    robust_fit_plan, robust_fit_program, robust_fill_fractions, robust_check_features, robust_apply_plan,
    robust_apply_program,
)
from x_prep.maxabs_native_run import (
    maxabs_fit_plan, maxabs_fit_program, maxabs_fit_refuse, maxabs_check_features, maxabs_apply_plan,
    maxabs_apply_program, maxabs_apply_large, MAXABS_FUSED_LIMIT,
)
from x_prep.prep_stateless_native_run import (
    OP_BINARIZE, OP_NORMALIZE, OP_POLY, OP_TRANSPOSE, OP_QT_APPLY, OP_QT_INVERSE, OP_RGATHER, OP_PERM_ROWS,
    OP_PT_APPLY, OP_PT_INVERSE, OUT_MIN_WORDS, PrepLayout, _place_scratch, _poly_terms, _poly_powers, I64P,
    _quantile_program, _power_program,
)
from x_prep.preprocessing_program import prep_program_stage as _stage
from x_prep.prep_encode_prog_run import EncProgram, enc_sel_chunks, enc_input, SCRATCH_SPAN, ENC_ROW_BLOCK, OUT_MARK
from x_prep.prep_labels_prog_run import (
    LabelWords, LabelCats, lab_fit_stage, lab_transform_stage, lab_inverse_stage, lab_list_transform_stage_at,
    lab_lookup_codes_of, LabelUnbinarize, lab_binarize, lab_buffer_codes, lab_indicator_stage, lab_unbinarize_stage,
    LAB_NONE, LAB_Y_MULTILABEL, LAB_Y_MULTICLASS, LAB_Y_BINARY, lab_row_ones_stage, lab_scatter_ones_of,
)
from core.str_labels_table import StrTable, StrClasses, str_classes
from core.str_labels_native_run import _str_unique_native, _str_codes_native
# TargetEncoder's one-call fit encodes an integral 'auto' target with the one encoder (lane M-PREP)
from core.member_labels import member_labels_encode, MEMBER_LABELS_TEXT
# lanes w938, w938a: the encoders' columns of texts
from core.admission_table import table_numbers
from x_prep.encode_given import ENC_GIVEN_NUMBER, ENC_GIVEN_MISSING, ENC_GIVEN_TEXT
from x_prep.encode_texts import (
    TextColumn, GivenColumn, InverseBlocks, enc_texts_fit, enc_texts_apply, enc_texts_answer, enc_text_code,
    enc_texts_shown, enc_texts_words, enc_texts_parse, ENC_TEXT_UNKNOWN,
)
# LabelEncoder's unseen-label refusal prints the labels as Python prints them (audit lane audit-p3-m-prep; refusal path)
from core.float_text import schema_float_repr  # (the two leaves, not the schema's text readings: no schema type here)
from core.py_str_repr import py_str_repr
# LabelEncoder.inverse_transform's refusal: the bad codes sorted, printed as NumPy's str (`_label_c_bad_codes_text`)
from std.builtin.sort import sort
from core.numpy_array_repr import numpy_int_array_str, numpy_float_array_str
from core.native_string import unsafe_string_from_utf8_cstr
# Scrublet (kind 19, lane M-PREP): the door's RUN, moved to x_prep (spec Q11), and its size checks
from std.math import nan
from core.d64_words import dsqrt64  # the owned float64 sqrt (lane mathlint, 2026-12-09)
from neighbors.neighbors_entry_table import NeighborsEntryKey
from x_prep.scrublet import db_round_half_even, db_check, DB_THRESHOLD_OK
from x_prep.scrublet_run import (
    ScrubletRequest, ScrubletOutputs, scrublet_run, scrublet_mask_genes, scrublet_every_gene,
)
from x_prep.prep_encode_kbins_run import (
    KBinsFit, KBinsApply, KBinsInverse, kbins_fit_stage, kbins_transform_stage, kbins_inverse_stage,
    enc_weights_stage, KB_DRAW_NONE, KB_DRAW_PLAIN, KB_DRAW_WEIGHTED, KB_RNG_WORDS,
)
from x_prep.prep_encode_spline_run import (
    SplineFit, SplineApply, spline_fit_stage, spline_transform_stage, spline_features,
    SPL_KNOTS_GIVEN, SPL_PERIODIC,
)
from x_prep.prep_encode_imputer_run import (
    ImputerFit, ImputerApply, imputer_fit_stage, imputer_transform_stage,
    missing_counts_stage, missing_indicator_stage,  # lane w550-a1: MissingIndicator
)
from core.prep_kinds import IMP_CONSTANT  # audit layer-ens: moved from x_prep/prep_encode_imputer_run.mojo
from x_prep.prep_encode_cats_run import (
    CatFit, CatFitPlan, CatBlock, CatAuto, CatInfrequent, InfrequentFit, cat_fit_stage, cat_auto_state, cat_auto_held,
    cat_codes_stage, cat_infrequent_stage, cat_infrequent_ks, cat_infrequent_threshold, cat_infrequent_lists,
    cat_grouped_sizes, cat_given_column, cat_given_state, CAT_FIT_INVERSE, CAT_FIT_SCAN, CAT_FIT_PACK_SORT,
    CAT_FIT_PACK_PRESENT, cat_list_max,
)
from x_prep.cat_cls2 import CAT_PACK_OPS
from x_prep.prep_encode_target_run import (
    TargetFit, TargetApply, target_fit_stage, target_transform_stage, TE_FOLDS_NONE, TE_FOLDS_STAGED, TE_FOLDS_GIVEN,
)
from x_prep.prep_encode_select_run import score_integral_stage
from x_prep.prep_scprep_run import (
    SpInput, log1p_stage, asinh_stage, func_stage, func_check_inverse_stage, RowTotalFit, RowTotalApply,
    rowtotal_fit_stage, rowtotal_fit_transform_stage,
    rowtotal_apply_stage, ScaleApply, gene_blocks_begin, col_moments_stage, scale_apply_at, scale_apply_stage,
    RegressFit, RegressApply, regress_fit_stage, regress_apply_stage,
    HvgDispersion, HvgV3Loess, HvgV3Select, hvg_dispersion_stage, hvg_v3_loess_stage, col_clipped_stage,
    hvg_v3_select_stage, keep_stage, select_dense_stage, select_csr_stage, _blocks as sp_scan_blocks,
    CsrSelectPlan, csr_answer_hold, csr_answer_stage,
)
from x_prep.sc_prep import SP_PRE_NONE, SP_PRE_EXPM1, SP_SEURAT, SP_SEURAT_V3
# lane w550-a1 (audit w550-a1a: the Session's elements and kw_args): FunctionTransformer's function words
from x_prep.sc_prep import ft_code_known, ft_keys_taken, ft_words
from core.sparse_result import sparse_csr_result  # lane sparse2: HighlyVariableGenes' CSR RESULT (a leaf module)
from core.member_abi import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM  # lane w999: `_prep_member`
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_DST_CSR, MEMBER_DEVICE_X_STEP
from core.member_abi import MEMBER_WRITES_CSR, MEMBER_TAKES_NO_COLUMN  # lane w1131: a chain's words
from core.member_csr_x import csr_slots_asked, csr_slots_counted, csr_slots_made  # audit w1095a: a CSR answer in slots
from core.member_device_io import (
    member_handoff_finite, member_handoff_read_view, member_is_handoff,
)
# lane w1027: TargetEncoder's cross-fitted fit output in a slot its fit makes (`_fit_target_c`)
from core.member_device_io import MemberHandoff, member_handoff_new, member_handoff_free, member_slot_asked
from core.member_device_io import (
    member_handoff_columns, member_handoff_part, member_handoff_route, member_handoff_rows, member_handoffs_free,
    member_identity_columns,
)
from core.seam_front_words import PrepSplitsHeld
from model_selection.msel_member_splits import msel_word_splits  # audit w1063a: a composition's TargetEncoder given a splitter
from core.member_abi import MEMBER_FIT_OUTPUT_SLOT
from core.sparse_result import dense_f32_result  # fix-csmoke audit: TargetEncoder's held fit output
from x_prep.prep_encode_ordinal_run import (
    OrdinalApply, OrdinalInverse, ordinal_transform_stage, ordinal_inverse_stage, ordinal_cards_clash,
    ordinal_auto_refusal, ord_number_text,
)
from x_prep.prep_encode_onehot_run import (
    OneHotApply, OneHotInverse, OneHotDrops, onehot_transform_stage, onehot_inverse_stage, onehot_drop_index,
    onehot_widths, onehot_total, OH_DROP_NONE, OH_DROP_GIVEN,
)
from core.member_notices import MEMBER_NOTICE_WORDS, MEMBER_NOTICE_ONEHOT_UNKNOWN, member_notice_add
from core.member_notices import MEMBER_NOTICE_FUNC_INVERSE  # lane w550-a1: FunctionTransformer's check_inverse
# lane wiring-rows (parity-main G06 W-G06-1): the C path's given columns, converted by the door's split passes
from x_prep.column_subset import column_mask_excl_words, column_indices_narrow_words
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_CAN_SCOPE, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_TEST_ROWS,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_OUTPUTS,
    MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_BLOCK_NOTICES,
    MEMBER_CAN_NOTICES, MEMBER_GIL_FREE, MEMBER_DST_ARENA, MEMBER_DST_F_ORDER, MEMBER_X_CSR,
    member_publish, member_call_from_spans, member_unsupported, MEMBER_FIT_OPTIONS,
    MEMBER_SEEDS_LENT, MEMBER_OP_PREDICT, MEMBER_SPLITS_GIVEN,
    MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_PARTIAL_FIT,  # lane w520-s5: MaxAbsScaler.partial_fit
)
from core.member_abi import MEMBER_IGNORES_Y  # lane w35-core: the y-free kinds say so (CAPABILITIES)
from core.member_abi import MEMBER_U8, MEMBER_X_TEXTS  # lanes w938, w938a: PREP_BLOCK_TEXTS, a table's columns of texts
from core.member_abi import MEMBER_COLS_ZERO_WIDTH  # HighlyVariableGenes with no gene kept: an (n, 0) output
from core.member_families import MEMBER_FAMILY_PREP
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_unlock, shared_slot_wait_lock
from core.member_store import MemberStore
from std.atomic import Atomic, Ordering
from core.entry_table import EntryRef, entry_ref_unresolved
from core.arena_state import ARENA_CACHES, arena_handle
from core.arena_cache_run import (
    arena_scope_floor, arena_scope_cache, arena_cache_find_or_put, arena_cache_drop, arena_cache_route,
    arena_unlink_epoch_at,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
# lane split-seams-b: the kind words live in core/prep_kinds.mojo (moved unchanged; the front's admission names them
# without compiling this member); imported back so every importer of this module names them as before
from core.prep_kinds import (
    PREP_KIND_ROBUST, PREP_KIND_MAXABS, PREP_KIND_BINARIZER, PREP_KIND_NORMALIZER, PREP_KIND_POLYNOMIAL,
    PREP_KIND_QUANTILE, PREP_KIND_POWER, PREP_KIND_IMPUTER, PREP_KIND_KBINS, PREP_KIND_SPLINE, PREP_KIND_ORDINAL,
    PREP_KIND_ONEHOT, PREP_KIND_TARGET, PREP_KIND_SC_POINTWISE, PREP_KIND_SC_ROWTOTAL, PREP_KIND_SC_SCALE,
    PREP_KIND_SC_REGRESS, PREP_KIND_SC_HVG, PREP_KIND_LABEL, PREP_KIND_SCRUBLET,
)

comptime PREP_ROBUST_PARAM_COUNT = 9
comptime PREP_MAXABS_PARAM_COUNT = 4  # lane w520-s5: word 3 is clip (MaxAbsScaler(clip=True))
comptime PREP_STATELESS_PARAM_COUNT = 2
comptime PREP_POLY_PARAM_COUNT = 5
comptime PREP_QUANTILE_PARAM_COUNT = 8
comptime PREP_POWER_PARAM_COUNT = 8
comptime PREP_IMPUTER_PARAM_COUNT = 10
#: MissingIndicator (lane w550-a1, 2026-12-22): kind 7 with thirteen words, SimpleImputer's ten (strategy 0, the
#: missing_values words [2] / [3], the blocked statistics word [5], add_indicator [8] 1, the R3 word [9]) then [10]
#: features (PREP_MISSING_ONLY / PREP_MISSING_ALL), [11] error_on_new 0 / 1, [12] sparse=True 1 ('auto' and
#: False 0; the core reads the named value: core/member_host_door.mojo `member_host_csr_asked`). FIT: `missing_counts_stage` (no statistic, no fill value),
#: ANCHOR the indicator columns (features_), EXTRA empty (no kept column). TRANSFORM: `missing_indicator_stage`, the
#: (n, len(features_)) float32 indicator.
comptime PREP_MISSING_PARAM_COUNT = 13
comptime PREP_MISSING_ONLY = 1
comptime PREP_MISSING_ALL = 2
#: KBinsDiscretizer's fixed words; `words[8]` per-column n_bins words follow.
comptime PREP_KBINS_HEADER = 11
#: KBinsDiscretizer's encode codes.
comptime PREP_KBINS_ONEHOT = 0
comptime PREP_KBINS_ONEHOT_DENSE = 1
comptime PREP_KBINS_ORDINAL = 2
# Call flag (FIT with sample_weight; lane pyout-w4h-L6, the shared value 2^47 as a Prep-family word): `call.weights`
# holds one weight per row of the fold (`call.row_index`), as the public door's sample_weight did, not the whole X's.
# Default off: a native caller's weights are the whole X's and are gathered by the fold's rows.
comptime PREP_WEIGHTS_OF_ROWS = 140737488355328
# Call flag (KBinsDiscretizer TRANSFORM / INVERSE_TRANSFORM; lane pyout-w4i-L6, the shared value 2^48 as a Prep-family
# word): `call.params` holds the kind's words with `words[8]` = m and then the caller's CURRENT m n_bins_ entries (the
# public door read n_bins_ per call for the one-hot widths and the inverse's code bounds, so a user edit behaves as
# before). Default off: the widths are the fitted edge counts less one (the state's).
comptime PREP_KBINS_WIDTHS_GIVEN = 281474976710656
# The same Prep-family bit read by SplineTransformer (kind 9) TRANSFORM only (lane pyout-w4i-L6): `call.params` holds
# the kind's words (words[12] = words[13] = 0, no knot words) and then the caller's CURRENT 2 d knot limits, `_lo`
# then `_hi` (the public door read them per transform for extrapolation='error'). Default off: the fitted knots'.
comptime PREP_SPLINE_LIMITS_GIVEN = PREP_KBINS_WIDTHS_GIVEN
# PREP_KIND_SPLINE (9): core/prep_kinds.mojo
#: SplineTransformer's fixed words; `words[12] * words[13]` given knot words follow.
comptime PREP_SPLINE_HEADER = 14
# PREP_KIND_ORDINAL (10): core/prep_kinds.mojo
#: The encoders' fixed words; the given category lists and the given drop
#: entries follow (the docstring's layout, `_enc_sections`).
comptime PREP_ORDINAL_PARAM_COUNT = 15
# PREP_KIND_ONEHOT (11): core/prep_kinds.mojo
comptime PREP_ONEHOT_PARAM_COUNT = 12
#: Where each encoder's shared words start (grouping, categories, drops).
comptime PREP_ENC_TAIL_ORDINAL = 9
comptime PREP_ENC_TAIL_ONEHOT = 6
comptime PREP_ENC_TAIL_WORDS = 6
#: OneHotEncoder handle_unknown codes.
comptime PREP_ONEHOT_ERROR = 0
comptime PREP_ONEHOT_IGNORE = 1
comptime PREP_ONEHOT_INFREQUENT = 2
comptime PREP_ONEHOT_WARN = 3
#: A handle_unknown set after the fit that is none of the fit's values (a caller's per-call words only, below): the
#: public door's transform took neither branch for it (OrdinalEncoder: no refusal, no unknown_value; OneHotEncoder: no
#: refusal, no infrequent slot, an inverse's infrequent column strict).
comptime PREP_ORDINAL_OTHER = 2
comptime PREP_ONEHOT_OTHER = 4
# Call flag (OrdinalEncoder / OneHotEncoder TRANSFORM and INVERSE_TRANSFORM; lane pyout-w5-L6, the Prep-family bit
# 2^48 as KBinsDiscretizer's and SplineTransformer's, read by kinds 10 / 11 only; default off): THE PUBLIC ADAPTER'S
# PER-CALL WORDS. `call.params` holds the kind's fixed words with the caller's CURRENT handle words (OrdinalEncoder [4]
# 0 'error', 1 'use_encoded_value', PREP_ORDINAL_OTHER, [5] unknown_value, [7] encoded_missing_value; OneHotEncoder [4]
# the handle code or PREP_ONEHOT_OTHER, [5] 0 when `drop` is None, else 1), then the fitted lists the public door read
# on every call, in this order:
# OrdinalEncoder `[m, the m `_missing` words]`; both `[c, then c lists [k, k grouped codes]]` (`_grouping`; c -1:
# None, k 0: a None entry); OneHotEncoder the d `_drop_after` words (-1: None) and, inverse_transform only, d flags
# (1: `_infrequent[j]` is not None). The state then gives only the category block, its sizes, kmax and the width.
# The flag requires MEMBER_DST_ARENA (the caller's arena, `prep_encoder_dst_words` words): the member writes nothing
# in the state (a held state is read by concurrent transforms: no notices), answers the output's word in the arena
# as `call.value` and OneHotEncoder's / OrdinalEncoder's per-column unknown counts' word as `call.out_cols`.
comptime PREP_ENC_WORDS_GIVEN = PREP_KBINS_WIDTHS_GIVEN
# Call flag (kinds 10 / 11 TRANSFORM under PREP_ENC_WORDS_GIVEN; lane pyout-w5-L6, 2^49 as a Prep-family word,
# default off): `call.y` is the n x d dense host float32 codes of a C08 fit (fit_transform's FIT left them in the
# caller's arena, see MEMBER_DST_ARENA on FIT below); the transform reads them and looks nothing up in X, as the
# encode door's transform of the fit's inverse did.
comptime PREP_ENC_CODES_GIVEN = 562949953421312
# EXPORT flag (kinds 10 / 11; lane pyout-w5-L6, 2^48 on EXPORT, default off): a fit the member REFUSED after the encode
# door had written its categories and grouping (an OrdinalEncoder code clash, a OneHotEncoder drop not found) keeps
# those blocks in the (unfitted) state; this flag exports them by name (CENTER, SCALE, EXTRA, GROUPS, INFREQUENT and
# SCALARS). Without it an unfitted state refuses every export, as before. The next fit, import or free clears them.
# TargetEncoder (kind 12): the categories its PREP_TARGET_CATEGORIES FIT kept, the same blocks.
comptime PREP_EXPORT_REFUSED = PREP_KBINS_WIDTHS_GIVEN
#: TargetEncoder (lane pyout-w5-L6, wave 5b; the encode door's `_target_run` / `_target_transform`).
# PREP_KIND_TARGET (12): core/prep_kinds.mojo
#: TargetEncoder's fixed words; the given category lists follow (the encoders' shared words at t = 11).
comptime PREP_TARGET_PARAM_COUNT = 17
comptime PREP_ENC_TAIL_TARGET = 11
#: The per-call words of TargetEncoder's second FIT (PREP_TARGET_RUN), after its NEW words.
comptime PREP_TARGET_CALL_WORDS = 7
# FIT flags of TargetEncoder (kind 12 only; lane pyout-w5-L6, the Prep-family bits 2^48 / 2^49 on FIT; default off).
# Its fit is the door's two programs, one call each, so that the second runs in the caller's arena (the door's
# `_take2` of the fit_transform output: a view of a large mapped arena, no copy), sized from the first's categories:
# PREP_TARGET_CATEGORIES: the category fit only (auto, given, or the C08 program in the caller's arena under
#   MEMBER_DST_ARENA, its (n, d) codes left there at the word `call.value` answers); with `call.y` given (a dense
#   host float32 / float64 vector) first the door's `_all_integral` program over it: `call.out_cols` 1 when every
#   value is finite and an integer, 0 when not, -1 without y. The state keeps the categories, unfitted.
# PREP_TARGET_RUN: the target program over those categories (`target_fit_stage`) in the caller's arena
#   (MEMBER_DST_ARENA, `prep_target_fit_dst_words`); `call.params` = the NEW words, then PREP_TARGET_CALL_WORDS words
#   [y kind 0 continuous / 1 class codes, T outputs, K classes, folds kind (TE_FOLDS_*), n_folds, apply 0 / 1, the
#   C08 codes 0 / 1]; `call.x` X (or, codes 1, the C08 codes, n x d float32), `call.y` the target (float32 n words,
#   or the int32 class codes), `call.weights` the given int32 folds (TE_FOLDS_GIVEN). `call.value`: the applied
#   block's word (apply). The state is then fitted: the encodings and the statistics of the full data.
comptime PREP_TARGET_CATEGORIES = PREP_KBINS_WIDTHS_GIVEN
comptime PREP_TARGET_RUN = PREP_ENC_CODES_GIVEN
# PREP_TARGET_ENC_IN_ARENA (2^50, with PREP_TARGET_RUN only; audit lane A6): the full-data encodings (`_enc`) stay
#   in the caller's arena, which the caller keeps alive as long as the state (the held owner pins it): the state
#   reads them there (`extra_at`) and copies nothing. The public adapter sets it exactly where the encode door's
#   `_take1` of `_enc` was a view of its mapped arena (no copy), so the fit makes no copy the door did not make.
#   Every RUN call answers the encodings' word in `call.out_cols`.
comptime PREP_TARGET_ENC_IN_ARENA = 1125899906842624
# PREP_TARGET_OUT_TABLE (2^51, with PREP_TARGET_RUN and MEMBER_DST_ARENA only; lane pyout-w6-L6c, default off):
#   THE DESTINATION AS A TABLE OF STORE ADDRESSES (the form of MEMBER_X_COO and the manifold member's
#   MANIFOLD_GRAPH_OUT). For a fit_transform whose applied block takes the image's output region (`target_fit_stage`'s
#   `prog.output(n * d * T, region)`), `call.dst.data` is the address of PREP_TARGET_OUT_TABLE_WORDS host Int words
#   [arena address, arena words, output store address, output words] (`call.dst` 1 x 4, MEMBER_I64): the program's
#   host arena (its host words and non-device scratch, `_enc_arena_words`) and the region's own store, the encode
#   door's two `xprep_storage`s of `EncProg.run_caps`. The member writes the applied block in the second store at its
#   word 0, as the door did: the returned array keeps no working words alive and is never a slice copy of them.
#   Bit 2^51 is family-local here (L5's 2^51 is read only by core/xdecomp_member.mojo).
comptime PREP_TARGET_OUT_TABLE = 2251799813685248
comptime PREP_TARGET_OUT_TABLE_WORDS = 4
#: Log1pTransformer / ArcsinhTransformer (lane pyout-w5-L6, wave 5b; the count-data door's `_log_transform` /
#: `_asinh_apply`, bindings/prep_scprep_native_door.mojo): one stage over the dense words or a CSR's stored values.
# PREP_KIND_SC_POINTWISE (13): core/prep_kinds.mojo
comptime PREP_SC_POINTWISE_PARAM_COUNT = 5
comptime PREP_SC_LOG1P = 0
comptime PREP_SC_ASINH = 1
#: FunctionTransformer (lane w550-a1, 2026-12-22; audit w550-a1a): kind 13's third operation, thirteen words [13, 2,
#: func's function word, inverse_func's function word (x_prep/sc_prep.mojo THE NAMED FUNCTIONS: a one-argument
#: special code, a Session element, NumPy's square; 0 the identity, scikit-learn's None), the R3 work region word,
#: check_inverse 0 / 1, then kw_args [6] key bits, [7] / [8] its two float words, and inv_kw_args [9] / [10] / [11]
#: (x_prep/prep_schema_hooks.mojo `func_kw_args_hook`), then [12] validate]. Stateless (scikit-learn's requires_fit False): a transform
#: before any fit reads X's width. FIT records the width and, with check_inverse and both functions given, runs
#: `func_check_inverse_stage` and leaves MEMBER_NOTICE_FUNC_INVERSE when the round trip is not np.allclose.
#: TRANSFORM / INVERSE_TRANSFORM: `func_stage` of the dense X (a CSR X is refused).
comptime PREP_SC_FUNC = 2
comptime PREP_SC_FUNC_PARAM_COUNT = 13
#: validate: 1 refuses a NaN or an infinity of X at fit, transform and inverse_transform, as scikit-learn's check does
comptime _FUNC_VALIDATE_WORD = 12
#: the first word of kw_args (inv_kw_args: three words further)
comptime _FUNC_KW_WORD = 6


def _func_side(words: List[Float64], inverse: Bool) raises -> Tuple[Int, Float64, Float64]:
    """FunctionTransformer's function word of func (or inverse_func) and its two float words from kw_args (or
    inv_kw_args), each keyword not given at the Session method's default (`ft_words`). Once per call, host words."""
    var code = Int(words[3] if inverse else words[2])
    var at = _FUNC_KW_WORD + (3 if inverse else 0)
    var mask = Int(words[at])
    if (mask & ~ft_keys_taken(code)) != 0:
        # lane w696 (moved from NEW): scikit-learn's func(X, **kw_args) raises TypeError for a keyword its function
        # does not take when the function is called, never at construction. One mask test per call
        raise Error("TypeError: FunctionTransformer " + (String("inv_kw_args") if inverse else String("kw_args"))
            + " names a keyword its function does not take: leaky_relu and elu take alpha, hard_sigmoid alpha and "
            + "beta, clip min and max, pow_scalar exponent; every other function takes none")
    var ab = ft_words(code, mask, words[at + 1], words[at + 2])
    return (code, ab[0], ab[1])
#: TotalCountNormalizer (lane pyout-w5-L6, wave 5b; the count-data door's `_rowtotal_fit` / `_rowtotal_transform`).
# PREP_KIND_SC_ROWTOTAL (14): core/prep_kinds.mojo
comptime PREP_SC_ROWTOTAL_PARAM_COUNT = 8
#: Its columns word [5]: every column / a boolean mask's d EXCL words (`call.y`, float32) / k column indices.
comptime PREP_SC_COLUMNS_ALL = -2
comptime PREP_SC_COLUMNS_MASK = -1
#: lane wiring-rows (parity-main G06 W-G06-1): the C path's given columns follow the eight words: [8] their element
#: count m, then m float64 words (a mask's 0 / 1, or the column indices); core/prep_schema_hooks.mojo writes them
comptime _SC_ROWTOTAL_TAIL = PREP_SC_ROWTOTAL_PARAM_COUNT
#: ClippedStandardScaler (lane pyout-w6-L6c; the count-data door's `_scale_fit` / `_scale_transform`). Words
#: [15, zero_center, clip (max_value given), max_value, the work region word]; a TRANSFORM reads the caller's
#: current five when it passes them (the door read zero_center / max_value per call). State: mean_ in CENTER, the
#: deviations (scale_, std_) in SCALE, var_ in EXTRA (empty after an import that could not take it: never read by a
#: transform), scalars [n_features_in_, n_samples_seen_].
# PREP_KIND_SC_SCALE (15): core/prep_kinds.mojo
comptime PREP_SC_SCALE_PARAM_COUNT = 5
#: RegressOut (lane pyout-w6-L6d; the count-data door's `_regress_fit` / `_regress_transform`). Words [16, the work
#: region word]. THE COVARIATES are the kind's SECOND GATHERED INPUT (`_enc_run_gathered`): `call.y` their whole
#: dense host float32 base (rows x n_covariates) and `call.y_pin` its pin, as the door's `xprep_values` record
#: (`EncProg.own_x`, taken by X's rules: resident in the caller's scope, a fold's rows taken on the device); this
#: kind reads `call.weights` (it takes no sample weights) as the covariates' fold rows, a dense host int32 / int64
#: vector of X's row count (rows 0: the whole base, which then has X's row count). State: covariate_mean_ in CENTER,
#: covariate_scale_ in SCALE, mean_ in EXTRA, the k x d coefficients (coef_ and `_coef`) in ANCHOR, scalars
#: [n_features_in_, n_covariates_].
# PREP_KIND_SC_REGRESS (16): core/prep_kinds.mojo
comptime PREP_SC_REGRESS_PARAM_COUNT = 2
#: HighlyVariableGenes (lane pyout-w6-L6d; the count-data door's `_hvg_fit` / `_hvg_transform`). Words [17, flavor
#: (SP_SEURAT / SP_CELL_RANGER / SP_SEURAT_V3), n_top_genes (-1: the cutoffs), n_bins, span, min_mean, max_mean,
#: min_disp, max_disp, batches, the work region word]; a FIT's batch codes (`batches` > 1, or y given) are `call.y`
#: (dense host int32, one per row X reads). State: means_ in CENTER, dispersions_ / variances_ in SCALE,
#: dispersions_norm_ / variances_norm_ in EXTRA, highly_variable_rank_ in ANCHOR (seurat_v3; else empty), and as
#: int32 words in float32 slots: highly_variable_ in ANCHOR_KIND, highly_variable_nbatches_ in GROUPS (empty: None),
#: `_keep_idx` (max(k, 1) words) in INFREQUENT, `_keep_inv` (d words) in DROP_IDX; scalars [n_features_in_,
#: n_highly_variable_]. A TRANSFORM of a CSR X runs in the caller's arena only (its result's size is the run's) and
#: answers the result's indptr word in `call.value` (its indices follow at + n + 1, its data at + max(nnz, 1) more).
# PREP_KIND_SC_HVG (17): core/prep_kinds.mojo
comptime PREP_SC_HVG_PARAM_COUNT = 11
# PREP_CSR_PINS (2^52, with MEMBER_X_CSR only; lane pyout-w6-L6d, default off; Prep uses 2^47..2^51): THE CSR
#   BUFFERS' PINS. The count-data kinds' CSR request block (`_ScX`: [indptr, indices, data, nnz], owners 1..3) holds
#   ten words: then a reference token on each of the three buffers' objects (words 4..6, THE PIN RULE at
#   `MemberCall.pin`, word for word, one per buffer) and three kept words (7..9) the member writes 1 the moment its
#   cache PUBLISHED an entry holding that token (0 from the caller). `_enc_run_gathered` then keeps each buffer
#   resident in the caller's scope by the door's rule for a host record (bindings/x_prep_native_owner_door.mojo
#   `xprep_run_records`: in a scope, at or above its floor), as the door's run kept them (pinning their objects):
#   a scope's later run (HighlyVariableGenes.fit_transform's transform; a user's `resident()` block) finds them.
comptime PREP_CSR_PINS = 4503599627370496

comptime PREP_BLOCK_CENTER = MEMBER_BLOCK_FAMILY
comptime PREP_BLOCK_SCALE = MEMBER_BLOCK_FAMILY + 1
#: MaxAbsScaler's max_abs_ sits in the block RobustScaler's center_ uses.
comptime PREP_BLOCK_MAX_ABS = PREP_BLOCK_CENTER
comptime PREP_BLOCK_EXTRA = MEMBER_BLOCK_FAMILY + 2
comptime PREP_BLOCK_ANCHOR = MEMBER_BLOCK_FAMILY + 3
comptime PREP_BLOCK_ANCHOR_KIND = MEMBER_BLOCK_FAMILY + 4
#: The encoders' infrequent grouping and OneHotEncoder's drop_idx_ (lane mf-enc6).
comptime PREP_BLOCK_GROUPS = MEMBER_BLOCK_FAMILY + 5
comptime PREP_BLOCK_INFREQUENT = MEMBER_BLOCK_FAMILY + 6
comptime PREP_BLOCK_DROP_IDX = MEMBER_BLOCK_FAMILY + 7
#: The encoders' columns of texts (lane w938; x_prep/encode_texts.mojo `enc_texts_words`), uint8: by name, and the last
#: block of the BY-INDEX walk of a state fitted on a table with a column of texts; no other state has it.
comptime PREP_BLOCK_TEXTS = MEMBER_BLOCK_FAMILY + 14
#: PolynomialFeatures' term table, QuantileTransformer's fitted quantiles.
comptime PREP_BLOCK_POLY_INDEX = PREP_BLOCK_CENTER
comptime PREP_BLOCK_POLY_START = PREP_BLOCK_SCALE
comptime PREP_BLOCK_QUANTILES = PREP_BLOCK_CENTER
comptime PREP_BLOCK_REFERENCES = PREP_BLOCK_SCALE

# The route words PREP_ROUTE_* and the direct put's limit `_PUT_WORDS` are in core/prep_x_record.mojo (lane
# pyout-w6-L6e: moved with the X-handling helpers into that leaf).

#: The door's limits: the fused fit_transform and the output region
#: (bindings/robust_native_pack.mojo).
comptime _FUSED_LIMIT = 134217728
comptime _INT32_BOUND = 2147483647

comptime _CHUNK = 256


@fieldwise_init
struct PrepDstArena(Copyable, Movable):
    """The host arena a Prep transform's public door ran in (MEMBER_DST_ARENA):
    `words` zeroed float32 words, the output's n x d words at `out`. `words`
    0 and `out` 0: the output goes to the image's output region (the caller
    hands the door's separate n x d output store as `dst`). `words` 0 and
    `out` -1: the layout exceeds the Int32 bound and the member refuses it in
    the door's words before it touches `dst` (the caller allocates nothing)."""
    var words: Int
    var out: Int


def _prep_not_fitted(estimator: String) -> String:
    """An unfitted prep state's refusal: scikit-learn's NotFittedError class and words, as the deleted doors raised the
    class (old bindings/member_prep_route_unpack.mojo:1075-1078 `prep_encoder_state`, "NotFittedError: this member is
    not fitted yet"; audit deleted-doors-audit table re-read G3a row 4: was RuntimeError). Refusal path only."""
    return ("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
        + "arguments before using this estimator.")


def prep_dst_arena(kind: Int, n: Int, d: Int, has_scale: Bool, route_flags: Int) -> PrepDstArena:
    """The door's arena layout of one transform of an n x d X, for the caller
    that allocates it (as the door's `xprep_storage(host)`) and takes the output
    from it (the door's `xprep_take(arena, out, n, d)`), and for the member
    that checks and runs in it: Binarizer, Normalizer and MaxAbsScaler (the
    three kinds that take MEMBER_DST_ARENA). Pure arithmetic, no refusal."""
    var words = n * d
    var route_out = (route_flags & PREP_ROUTE_OUT) != 0
    if kind == PREP_KIND_BINARIZER:
        # The door's binarizer branch: X, the threshold word, the output; always host words (it never took the output
        # region, at any size).
        var host = 2 * words + 1
        if host > _INT32_BOUND:
            return PrepDstArena(0, -1)
        return PrepDstArena(host, words + 1)
    if kind == PREP_KIND_NORMALIZER:
        # The door's _normalizer_apply: X then the output; a large output goes to the output region.
        if 2 * words > _INT32_BOUND:
            return PrepDstArena(0, -1)
        if words >= OUT_MIN_WORDS and route_out:
            return PrepDstArena(0, 0)
        return PrepDstArena(2 * words, words)
    if kind == PREP_KIND_MAXABS:
        # maxabs_apply_plan without its refusal: X, scale_ (when held), the output.
        var dest = words + (d if has_scale else 0)
        if dest + words > _INT32_BOUND:
            return PrepDstArena(0, -1)
        if maxabs_apply_large(n, d) and route_out:
            return PrepDstArena(0, 0)
        return PrepDstArena(dest + words, dest)
    return PrepDstArena(0, 0)


def prep_fit_dst_arena(kind: Int, n: Int, d: Int, work: Bool, route_flags: Int, direct: Bool) -> PrepDstArena:
    """The door's arena of one fit_transform (FIT with TRANSFORM output) of an n x d X under MEMBER_DST_ARENA:
    MaxAbsScaler's fused program runs in the fit's own arena (the door's `xprep_storage(plan.arena)`, the scaled X
    taken at `plan.dest`); the direct fit, or an output too large to fuse, runs the transform after the fit in the
    transform's arena (`prep_dst_arena`, scale_ held). `work`: the parameter word 2; `direct`: the member's direct
    route condition (PREP_ROUTE_MAXABS_DIRECT and no row index). Pure arithmetic, no refusal."""
    if kind == PREP_KIND_MAXABS and not direct and n * d < MAXABS_FUSED_LIMIT:
        try:
            var plan = maxabs_fit_plan(n, d, work, True, (route_flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0)
            return PrepDstArena(plan.arena, plan.dest)
        except:
            # Past the Int32 bound: the member's maxabs_fit_plan refuses in the door's words before it touches dst.
            return PrepDstArena(0, -1)
    return prep_dst_arena(kind, n, d, True, route_flags)


def prep_poly_dst_arena(n: Int, d: Int, index_words: Int, start_words: Int, fortran: Bool,
    route_flags: Int) -> PrepDstArena:
    """The door's arena of one PolynomialFeatures transform (its `_transform`, before lane pyout-w4f-L6): X, the
    term indices, the term starts, the products and, for order='F', the transposed block after them; an F-order
    output large enough for the image's output region goes there (`words` 0, `out` 0: the caller hands the door's
    n x n_output_features_ output store). `out` is the output's first word (the transposed block for 'F'). Past
    the Int32 bound `out` is -1 (the member refuses in the door's words before it touches dst). Pure arithmetic."""
    var nout = start_words - 1
    var words = n * nout
    var out = n * d + index_words + start_words
    var transpose = fortran and words > 0
    var dev_out = transpose and words >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    var host = out + words + (words if transpose and not dev_out else 0)
    if host + (words if dev_out else 0) > _INT32_BOUND:
        return PrepDstArena(0, -1)
    if dev_out:
        return PrepDstArena(0, 0)
    return PrepDstArena(host, out + words if transpose else out)


def prep_quantile_dst_arena(n: Int, d: Int, nq: Int, route_flags: Int) -> PrepDstArena:
    """The door's arena of one QuantileTransformer transform or inverse_transform (its `_quantile_apply`, before lane
    pyout-w4g-L6): X, `_q` (nq x d), references_ (nq), then the n x d output; a large output goes to the image's
    output region (`words` 0, `out` 0: the caller hands the door's n x d output store). Past the Int32 bound `out` is
    -1 (the member refuses in the door's words before it touches dst). Pure arithmetic."""
    var words = n * d
    var out = words + nq * d + nq
    var dev_out = words >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    var host = out + (0 if dev_out else words)
    if host + (words if dev_out else 0) > _INT32_BOUND:
        return PrepDstArena(0, -1)
    if dev_out:
        return PrepDstArena(0, 0)
    return PrepDstArena(host, out)


def prep_power_dst_arena(n: Int, d: Int, standardize: Bool, anchored: Bool, route_flags: Int) -> PrepDstArena:
    """The door's arena of one PowerTransformer transform or inverse_transform (its `_power_apply`, before lane
    pyout-w4g-L6): X, lambdas_, `_mean` and `_scale` (standardize), the n x d output (unless it goes to the image's
    output region: `words` 0, `out` 0, the caller hands the door's output store), then `_pt_anchor` and
    `_pt_anchor_kind` (anchored). Past the Int32 bound `out` is -1 (the member refuses in the door's words before it
    touches dst). Pure arithmetic."""
    var words = n * d
    var out = words + d + (2 * d if standardize else 0)
    var dev_out = words >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    var host = out + (0 if dev_out else words) + (2 * d if anchored else 0)
    if host + (words if dev_out else 0) > _INT32_BOUND:
        return PrepDstArena(0, -1)
    if dev_out:
        return PrepDstArena(0, 0)
    return PrepDstArena(host, out)


def prep_imputer_dst_arena(n: Int, d: Int, mark: Bool, fill_words: Int, kept: Int, indicators: Int,
    route_flags: Int) -> PrepDstArena:
    """The door's arena of one SimpleImputer transform (its `_imputer_transform`, before lane pyout-w4g-L6): the
    words `imputer_transform_stage` lays out on an EncProgram, in its order: X, the marked X (a numeric
    missing_values: its one word, then n x d), the fill vector, the kept columns' list (one word at least), the
    filled kept block and, with indicator columns, their list, the mask block and the joined output (the image's
    output region when large: `words` 0, `out` 0, the caller hands the door's output store). Past the Int32 bound
    `out` is -1 (the member refuses in the door's words before it touches dst). Pure arithmetic."""
    var host = n * d
    if mark:
        host += 1 + n * d
    host += max(fill_words, 0) + max(kept, 1)
    var out = host
    host += n * kept
    if indicators > 0:
        host += indicators + n * indicators
        var total = n * (kept + indicators)
        if total >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0:
            if host + total > _INT32_BOUND:
                return PrepDstArena(0, -1)
            return PrepDstArena(0, 0)
        out = host
        host += total
    if host > _INT32_BOUND:
        return PrepDstArena(0, -1)
    return PrepDstArena(host, out)


def prep_kbins_dst_arena(n: Int, d: Int, edges_words: Int, counts_words: Int, onehot: Bool, total: Int,
    route_flags: Int, blocks: Int = -1) -> PrepDstArena:
    """The door's arena of one KBinsDiscretizer transform (its `_kbins_transform`, before lane pyout-w4h-L6): the
    words `kbins_transform_stage` lays out on an EncProgram, in its order: X, the fitted edges, the fitted edge
    counts (an empty one: no words), the n x d codes (ordinal: the output) and, one-hot, the block starts (one word
    at least) and the n x `total` one-hot output (the image's output region when large: `words` 0, `out` 0, the
    caller hands the door's output store). Past the Int32 bound `out` is -1 (the member refuses in the door's words
    before it touches dst). `blocks`: the one-hot widths' entries (the n_bins_ the door read; -1: d). Pure
    arithmetic."""
    var host = n * d + max(edges_words, 0) + max(counts_words, 0)
    var codes = host
    host += n * d
    if not onehot:
        if host > _INT32_BOUND:
            return PrepDstArena(0, -1)
        return PrepDstArena(host, codes)
    host += max(d if blocks < 0 else blocks, 1)
    var words = n * total
    if words >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0:
        if host + words > _INT32_BOUND:
            return PrepDstArena(0, -1)
        return PrepDstArena(0, 0)
    var out = host
    host += words
    if host > _INT32_BOUND:
        return PrepDstArena(0, -1)
    return PrepDstArena(host, out)


def prep_kbins_inverse_dst_arena(n: Int, cols: Int, d: Int, edges_words: Int, ordinal: Bool,
    route_flags: Int) -> PrepDstArena:
    """The door's arena of one KBinsDiscretizer inverse_transform (its `_kbins_inverse`, before lane pyout-w4i-L6):
    the words `kbins_inverse_stage` lays out on an EncProgram, in its order, for an n x `cols` X and `d` columns
    (the given n_bins_ entries): X; ordinal: the n x d codes, the missing slots (d words, one at least), the two
    zero words, the widths (d, one at least); one-hot: the block starts and widths (d words each, one at least),
    the codes; then the n x d centers (the image's output region when large: `words` 0, `out` 0, the member runs
    in its own arena as the door did and the caller hands the door's output store), the fitted edges, and
    `enc_bad_rows_stages`' words (flags, rows, the chunk counts, the total). Past the Int32 bound `out` is -1.
    Pure arithmetic."""
    var host = n * cols
    var slots = max(d, 1)
    if ordinal:
        host += n * d + slots + 2 + slots
    else:
        host += slots + slots + n * d
    var words = n * d
    var region = words >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    var out = host
    if not region:
        host += words
    host += max(edges_words, 0)
    var chunks = enc_sel_chunks(n)
    host += n + n + chunks[1] + 1
    if host + (words if region else 0) > _INT32_BOUND:
        return PrepDstArena(0, -1)
    if region:
        return PrepDstArena(0, 0)
    return PrepDstArena(host, out)


def prep_spline_dst_arena(n: Int, d: Int, knots_words: Int, features: Int, check: Bool, blocked: Bool,
    work_on: Bool, fortran: Bool, route_flags: Int) -> PrepDstArena:
    """The door's arena of one SplineTransformer transform (its `_spline_transform`, before lane pyout-w4i-L6): the
    words `spline_transform_stage` lays out on an EncProgram, in its order: X, the fitted knots, the n x `features`
    block (order 'F': host words; else the image's output region when large), col_stats' six rows of d, with
    `check` on the blocked route (`blocked`: the fused or the blocked statistics word) its partial sums (device
    scratch under `work_on` below the scratch span, else host words), and, order 'F', the transposed block (the
    output region when large). `out` is the output's offset (order 'F': the transposed block). An output in the
    region: `words` 0, `out` 0 (the member runs in its own arena as the door did and the caller hands the door's
    output store). Past the Int32 bound `out` is -1. Pure arithmetic."""
    var total = n * features
    var region = total >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    var host = n * d + max(knots_words, 0)
    var out = host
    if fortran or not region:
        host += total
    host += 6 * d
    if check and blocked:
        var nb = (n + ENC_ROW_BLOCK - 1) // ENC_ROW_BLOCK
        var part = 5 * nb * d
        if not work_on or part >= SCRATCH_SPAN:
            host += part
    if fortran and total > 0:
        out = host
        if not region:
            host += total
    if host + (total if region else 0) > _INT32_BOUND:
        return PrepDstArena(0, -1)
    if region:
        return PrepDstArena(0, 0)
    return PrepDstArena(host, out)


# ---------------------------------------------------------------- the encoders' caller arenas (lane pyout-w5-L6)
# The words of the arena the encode door ran each public OrdinalEncoder / OneHotEncoder program in (its `EncProg`
# storage), so the public adapter allocates that storage and the member runs there under MEMBER_DST_ARENA and
# copies nothing (the door took the output with `_take2`: a view of a large mapped arena, else one copy). Pure
# arithmetic over the builders' allocations in their order (core/prep_encode_ordinal_run.mojo,
# core/prep_encode_onehot_run.mojo, core/prep_encode_cats_run.mojo); the member checks the caller's word
# count against the program it builds (`_enc_arena_at`) and answers the output's and the unknown counts' words, so a
# miscount refuses and never misplaces a read. 0: past the Int32 bound (the caller hands one word; the member
# refuses in the door's words before it reads dst). OneHotEncoder's large output (the image's output region) is
# placed right after the host words in the same storage (the door's separate output store: the same bytes).
def prep_enc_table_words(groups: List[List[Int]], inverse: Bool) -> Int:
    """The words `cat_grouping_table` lays out for `groups` (its padded table, then the lengths)."""
    var stride = 1
    for j in range(len(groups)):  # driver-loop: over the per-column grouping lists (feature metadata)
        var size = len(groups[j])
        if inverse and size > 0:
            size = cat_list_max(groups[j]) + 1
        stride = max(stride, size)
    return max(len(groups) * stride, 1) + max(len(groups), 1)


def _enc_codes_words(n: Int, d: Int, block_words: Int, sizes_words: Int, from_codes: Bool) -> Int:
    # `cat_codes_stage` (X, the block, the sizes, the codes) or `cat_held_codes_stage` (the given codes), then the
    # d unknown counts.
    var host = n * d
    if not from_codes:
        host += max(block_words, 0) + max(sizes_words, 0) + n * d
    return host + d


def prep_ordinal_dst_words(n: Int, d: Int, block_words: Int, sizes_words: Int, from_codes: Bool,
    missing: List[Int], grouped: Bool, table_words: Int, use_unknown: Bool) -> Int:
    """The arena of `ordinal_transform_stage`: the codes, the grouping table and remap, where_neg's value and
    block, where_code's block, NaN slots and value."""
    var host = _enc_codes_words(n, d, block_words, sizes_words, from_codes)
    if grouped:
        host += table_words + n * d
    if use_unknown:
        host += 1 + n * d
    var any_missing = False
    for j in range(len(missing)):  # driver-loop: checks for a NaN category slot (per-column NaN category slots)
        any_missing = any_missing or missing[j] >= 0
    if any_missing:
        host += n * d + max(len(missing), 1) + 1
    return host if host <= _INT32_BOUND else 0


def prep_onehot_dst_words(n: Int, d: Int, block_words: Int, sizes_words: Int, from_codes: Bool, grouped: Bool,
    table_words: Int, unknown_slots: Bool, group_count: Int, total: Int, columns: Int) -> Int:
    """The arena of `onehot_transform_stage`: the codes, the grouping table, the unknown slots (one word per
    grouping list, `group_count`) and remap, the block starts and drops (one per fitted column, `columns`: X's d, or
    more for a `categories_` wider than X), then the n x `total` output (past the host words when it takes the
    image's output region: the same count)."""
    var host = _enc_codes_words(n, d, block_words, sizes_words, from_codes)
    if grouped:
        host += table_words
        if unknown_slots:
            host += max(group_count, 1)
        host += n * d
    host += max(columns, 1) + max(columns, 1)
    host += n * total
    return host if host <= _INT32_BOUND else 0


def prep_ordinal_inverse_dst_words(n: Int, d: Int, block_words: Int, missing_count: Int, grouped: Bool,
    table_words: Int, columns: Int) -> Int:
    """The arena of `ordinal_inverse_stage`: the inverse grouping table, X, the NaN slots, the two value words, the
    code counts (one per fitted column, `columns`: X's d, or more for a `categories_` wider than X), the codes (and
    their remap), the gathered values and `enc_bad_rows_stages`' words."""
    var host = table_words if grouped else 0
    host += n * d + max(missing_count, 1) + 1 + 1 + max(columns, 1) + n * d
    if grouped:
        host += n * d
    host += max(block_words, 0) + n * d
    host += n + n + enc_sel_chunks(n)[1] + 1
    return host if host <= _INT32_BOUND else 0


def prep_onehot_inverse_dst_words(n: Int, d: Int, total: Int, block_words: Int, grouped: Bool,
    table_words: Int) -> Int:
    """The arena of `onehot_inverse_stage`: X, the block starts, widths and drops, the codes (and the inverse
    grouping table and remap), the gathered values, the strict flags and `enc_bad_rows_stages`' words."""
    var host = n * total + 3 * max(d, 1) + n * d
    if grouped:
        host += table_words + n * d
    host += max(block_words, 0) + n * d + max(d, 1)
    host += n + n + enc_sel_chunks(n)[1] + 1
    return host if host <= _INT32_BOUND else 0


def prep_cat_codes_fit_words(n: Int, d: Int, work_on: Bool, route_flags: Int) -> Int:
    """The arena of the C08 category fit (`cat_fit_stage` on CAT_FIT_INVERSE: the sort, the dictionary, the counts
    and the (n, d) codes the fit_transform's transform reads), as `_enc_run` sizes it; built from the stage (one
    small build per fit_transform, no run). 0: past the Int32 bound."""
    var prog = EncProgram(work_on)
    _ = cat_fit_stage(prog, CatFit(n, d, 0, -1, CAT_FIT_INVERSE))
    if prog.host + prog.scratch_size + prog.out_words > _INT32_BOUND:
        return 0
    return _enc_arena_words(prog, route_flags)


def prep_target_fit_request(n: Int, d: Int, words: List[Float64], call_words: List[Float64], sizes: List[Int],
    block_words: Int, target_words: Int, folds_words: Int) -> TargetFit:
    """TargetEncoder's target program request (the encode door's `_target_run`), one function for the member's
    PREP_TARGET_RUN FIT and the caller's arena layout (`prep_target_fit_dst_words`): `words` the NEW words,
    `call_words` the PREP_TARGET_CALL_WORDS words, `sizes` the fitted per-column category counts. Owners: X 0 with
    the category block 1 and the size words 2, or (the C08 codes) the codes 1; then the target, then the given
    folds."""
    var cmax = 0
    for j in range(len(sizes)):  # driver-loop: largest category count (per-column category counts)
        cmax = max(cmax, sizes[j])
    var from_codes = call_words[6] != 0.0
    var cats = CatBlock(-1, 0, 0, -1, 0) if from_codes else CatBlock(1, block_words, cmax, 2, max(d, 1))
    var target = 2 if from_codes else 3
    return TargetFit(n, d, Int(call_words[1]), 0, cats^, words[4] != 0.0, from_codes, 1, call_words[0] == 0.0,
                     target, target_words, Int(call_words[2]), Int(call_words[3]), Int(call_words[4]), target + 1,
                     folds_words, Int(words[8]), Int(words[9]), words[10] != 0.0, sizes.copy(), cmax, words[6],
                     words[5] != 0.0, call_words[5] != 0.0)


def prep_target_fit_dst_words(request: TargetFit, work_on: Bool, route_flags: Int) raises -> Int:
    """The arena of TargetEncoder's target program, as `_enc_run` sizes it (its host words and non-device scratch,
    then its output region): built from the request (one build per fit, no run). 0: past the Int32 bound."""
    var prog = EncProgram(work_on)
    _ = target_fit_stage(prog, request, (route_flags & PREP_ROUTE_OUT) != 0)
    if prog.host + prog.scratch_size + prog.out_words > _INT32_BOUND:
        return 0
    return _enc_arena_words(prog, route_flags) + prog.out_words


def prep_target_dst_words(n: Int, d: Int, T: Int, block_words: Int, sizes_words: Int, enc_words: Int,
    meta_words: Int, device_codes: Bool, route_flags: Int) -> Int:
    """The arena of `target_transform_stage` (the encode door's `_target_transform`): X, the block, the size
    words, the codes (device scratch when `device_codes`, else host words and their unknown counts), the fitted
    encodings and statistics, then the n x d * T output (past the host words in the image's output region when
    large). Pure arithmetic over the builder's allocations; 0 past the Int32 bound."""
    var host = n * d + max(block_words, 0) + max(sizes_words, 0)
    var scratch = 0
    if device_codes:
        if n * d < SCRATCH_SPAN:
            scratch = n * d
        else:
            host += n * d
    else:
        host += n * d + d
    host += max(enc_words, 0) + max(meta_words, 0)
    var out = n * d * T
    var region = out >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    if not region:
        host += out
    if host + scratch + (out if region else 0) > _INT32_BOUND:
        return 0
    var device_scratch = scratch > 0 and (route_flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    return host + (0 if device_scratch else scratch) + (out if region else 0)


def prep_target_in_region(n: Int, d: Int, T: Int, route_flags: Int) -> Bool:
    """True when TargetEncoder's transform output takes the image's output region (`target_transform_stage`'s
    `prog.output(n * d * T, region)`): the caller then hands the door's separate n x d * T output store as `dst`
    without MEMBER_DST_ARENA (the member runs its own host arena, as the door ran its `xprep_storage(host)` beside
    the store), so the returned array keeps only its own words (audit A6)."""
    return n * d * T >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0


def prep_onehot_in_region(n: Int, total: Int, route_flags: Int) -> Bool:
    """True when OneHotEncoder's transform output takes the image's output region (`onehot_transform_stage`'s
    `prog.output(n * total, region)`): the public adapter then hands the door's separate output store in
    `call.weights` (PREP_ENC_WORDS_GIVEN only; audit A6), and its arena holds the host words alone."""
    return n * total >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0


def _enc_arena_at(call: _Call, prog: EncProgram, given: Bool, estimator: String,
    region_apart: Bool = False) raises -> Int:
    """The caller's arena under MEMBER_DST_ARENA (`given`) for `prog`: the door's refusal past the Int32 bound
    first, then the caller's word count checked against the program's (its host words, then its output region,
    unless `region_apart`: the caller hands the region's store separately); 0 when not given (the member's own
    arena)."""
    if not given:
        return 0
    prog.check_bound()
    var words = _enc_arena_words(prog, call[].route.flags) + (0 if region_apart else prog.out_words)
    _dense(call[].dst, "the caller's arena", estimator)
    if call[].dst.rows != 1 or call[].dst.cols != words:
        raise Error("ValueError: the caller's arena holds the program's " + String(words) + " host words")
    return call[].dst.data


def _dst_arena_given(call: _Call, layout: PrepDstArena, n: Int, d: Int, estimator: String) raises -> Bool:
    """Checks `call.dst` (the caller's arena under MEMBER_DST_ARENA when the
    layout has one, else the n x d output) and says which it is."""
    _dst_rows(call, estimator)
    if (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
        return True
    if call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds one value per element of X")
    return False
comptime _INDEX_SPAN = 16777216


struct PrepMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var features: Int
    var center: List[Float32]
    var scale: List[Float32]
    var scalars: List[Float64]
    var extra: List[Float32]
    var anchor: List[Float32]
    var anchor_kind: List[Float32]
    # lane w35-core (wave34-core-causes, parity_b_names2 test_target_encoder_names): TargetEncoder's one-call fit kept
    # its classes as int64 words in `anchor_kind` (an 'auto' fit on an integer y: classes_ are ints, scikit-learn's
    # names read "x0_0"); False: float64 words (codes, a float y)
    var target_i64: Bool
    # The encoders' fitted infrequent grouping (lane mf-enc6): the export
    # words (`_lists_words`; empty: no grouping, the door's None) and the
    # parsed per-column lists the transforms read; OneHotEncoder's drop_idx_
    # words; the notices the last fit_transform or transform raised.
    var groups_words: List[Float32]
    var groups: List[List[Int]]
    var inf_words: List[Float32]
    var infrequent: List[List[Int]]
    # lane w520-s5a: infrequent_categories_ (scikit-learn's), per column the category values at `infrequent[j]` (empty:
    # the column has none, scikit-learn's None), built ONCE per fitted state (`_inf_values_build`: the fit, the import)
    var inf_values: List[List[Float32]]
    var drop_idx: List[Float32]
    var notices: List[Float64]
    # lane w938: the encoders' columns of texts, one entry a fitted column, and the same as a saved state holds them
    # (PREP_BLOCK_TEXTS); both empty when every column was fitted on numbers
    var texts: List[TextColumn]
    var texts_words: List[UInt8]
    # Lane lack-b2: PolynomialFeatures' powers_ (n_output_features_ x n_features_in_) or KBinsDiscretizer's n_bins_
    # (1 x n_features_in_), int64, built ONCE per fitted state (`_derive`: the fit, the import) from the term table /
    # the edge counts, as the old PACK built them at every fit; export block PREP_BLOCK_DERIVED is a view of them.
    var derived: List[Int64]
    # Lane lack-b2: MultiLabelBinarizer.inverse_transform's last answer (PREP_BLOCK_MLB_LABELS / _COUNTS)
    var mlb_codes: List[Int32]
    var mlb_counts: List[Int64]
    # TargetEncoder (kind 12) under PREP_TARGET_ENC_IN_ARENA: the address of its encodings in the caller's arena
    # (0: they are `extra`, the state's own words). Audit lane A6.
    var extra_at: Int
    # Kind 18's TEXT classes (lane M-PREP): the CLASS TABLE as the lookup reads it and its sorted lookup form, built
    # ONCE per fit (`_label_table_keep`); every TEXT transform reads them in place (they were a copy of the table and
    # a sort of the K classes on every call). Empty for every other kind and form.
    var label_table: StrTable
    var label_lookup: StrClasses
    # THE STATE'S DEVICE COPY (lane pyout-w6-L6e; `_dev_source`): the device copies of the state's own fitted
    # blocks inside the caller's `resident()` scope. `dev_lock` the slot's own lock word (the build path and
    # `_dev_drop` only); `dev_scope` (acquire / release) the scope word + 1 the memo serves (0: none) and
    # `dev_count` (acquire / release) its published entries, `dev_keys` 3 x _DEV_CAP words (address, words, store
    # id; allocated once, never grown, so a reader's index stays valid); `dev_cache` the memo scope's x_prep cache
    # word; `dev_put` (cache, address, words) of every entry this state published in any scope's cache, dropped
    # by `_dev_drop` before the blocks change or go; `dev_store` / `dev_route` the transport entry the ids live in.
    # `clear()` leaves these alone: only `_dev_drop` resets them.
    var dev_lock: Int64
    var dev_scope: Int64
    var dev_count: Int64
    var dev_keys: List[Int]
    var dev_cache: Int
    var dev_put: List[Int]
    var dev_store: EntryRef
    var dev_route: Int
    # Audit lane L6f: the memo is served only while THE UNLINK EPOCH word (`dev_epoch_at`, its address) still reads
    # `dev_epoch` and the caller's transport route is `dev_memo_route` (route + 1), all three set at the rebind under
    # `dev_lock`; while `dev_scope` names the memo's scope only `dev_epoch` moves (atomically, under `dev_lock`:
    # `_dev_memo_recheck`, lane L6g) (core/arena_cache_run.mojo `_Unlinks`).
    var dev_epoch: Int
    var dev_epoch_at: Int
    var dev_memo_route: Int

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.features = 0
        self.center = List[Float32]()
        self.scale = List[Float32]()
        self.scalars = List[Float64]()
        self.extra = List[Float32]()
        self.anchor = List[Float32]()
        self.anchor_kind = List[Float32]()
        self.target_i64 = False
        self.groups_words = List[Float32]()
        self.groups = List[List[Int]]()
        self.inf_words = List[Float32]()
        self.infrequent = List[List[Int]]()
        self.inf_values = List[List[Float32]]()
        self.drop_idx = List[Float32]()
        self.notices = List[Float64]()
        self.texts = List[TextColumn]()
        self.texts_words = List[UInt8]()
        self.derived = List[Int64]()
        self.mlb_codes = List[Int32]()
        self.mlb_counts = List[Int64]()
        self.extra_at = 0
        self.label_table = StrTable()
        self.label_lookup = StrClasses(List[Int](), List[Int]())
        self.dev_lock = 0
        self.dev_scope = 0
        self.dev_count = 0
        self.dev_keys = List[Int]()
        self.dev_cache = -1
        self.dev_put = List[Int]()
        self.dev_store = entry_ref_unresolved()
        self.dev_route = 0
        self.dev_epoch = 0
        self.dev_epoch_at = 0
        self.dev_memo_route = 0

    def kind(self) -> Int:
        return Int(self.words[0])

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.center = List[Float32]()
        self.scale = List[Float32]()
        self.scalars = List[Float64]()
        self.extra = List[Float32]()
        self.anchor = List[Float32]()
        self.anchor_kind = List[Float32]()
        self.target_i64 = False
        self.groups_words = List[Float32]()
        self.groups = List[List[Int]]()
        self.inf_words = List[Float32]()
        self.infrequent = List[List[Int]]()
        self.inf_values = List[List[Float32]]()
        self.drop_idx = List[Float32]()
        self.notices = List[Float64]()
        self.texts = List[TextColumn]()
        self.texts_words = List[UInt8]()
        self.derived = List[Int64]()
        self.mlb_codes = List[Int32]()
        self.mlb_counts = List[Int64]()
        self.extra_at = 0
        self.label_table = StrTable()
        self.label_lookup = StrClasses(List[Int](), List[Int]())


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# PrepMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE drops the device copies first (`_dev_drop`), then the state's lists are freed after the unlock). V8: the store
# became MemberStoreTable[PrepMemberSlot] (generation / live moved from the slot to the store's cell); name and version
# moved together.
# V3 (audit lane A6): PrepMemberSlot gained `extra_at` (core/shared_slot.mojo THE RULE: name and version move together
# on a field change of the stored type; the slot list's element layout changed though size_of[PrepMemberStore] did not).
# V4 (lane pyout-w6-L6e): PrepMemberSlot gained the device-copy words `dev_*` (`_dev_source`).
# V5 (audit lane L6f): PrepMemberSlot gained `dev_epoch`, `dev_epoch_at`, `dev_memo_route`.
# V6 (lane M-PREP): PrepMemberSlot gained `label_table`, `label_lookup` (kind 18's TEXT classes, built once per fit).
# V7 (hand-numbers, 2026-12-08): PrepMemberSlot gained `derived`, `mlb_codes`, `mlb_counts`, which moved neither.
# V9 (lane w35-core): PrepMemberSlot gained `target_i64` (TargetEncoder's int64 classes).
# V11 (lane w938): PrepMemberSlot gained `texts`, `texts_words` (the encoders' columns of texts).
comptime _STORE = MemberStore[PrepMemberSlot, "MojolearnPrepMemberStoreV11", 11, "Prep", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[PrepMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _mint(var words: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is clear, with
    no device copies)."""
    var state = PrepMemberSlot()
    state.words = words^
    return _STORE.mint(state^)


# THE STATE'S DEVICE COPY (lane pyout-w6-L6e, orchestrator decision; pyout-w6-L6e.md item 2).
# The doors kept every host record of a run that was at or above the scope's floor resident in the thread's
# `resident()` scope, pinning its Python object (bindings/x_prep_native_owner_door.mojo `xprep_run_records` :352-373
# at f2ed0dbf1e: `resident.keeps(rows, extent)` -> `resident.slot(value, address, extent)`), the converted fitted
# arrays among them (`prep_fitted_vector` handed back the published float32 Array itself, so the key was the same on
# every call and the copy was put once per scope). The member's fitted blocks have no Python object to pin, so the
# STATE owns that copy: built once per (state, scope) on the first run that reads the block, read by every later run
# of the scope, freed when the scope ends (the copy is an entry of the scope's x_prep cache, pin 0: the close frees
# it) or when the state's blocks change or go (`_dev_drop`, at FIT / IMPORT / FREE: the entries are unlinked before
# the blocks are freed, so no later buffer at a reused address can find them), whichever is first. Never a second
# copy on the host. The forest member's resident-model pattern (core/forest_member_run.mojo `_ensure_prepared`): a
# hit is one acquire load of `dev_scope` (and of `dev_count`) and a scan of at most _DEV_CAP entries; the slot's
# own lock word is taken only on the build path. A run outside any scope does nothing new (`_dev_inputs`: one
# compare). The rule a block is kept by is the door's for a host record: the range runner and the device put
# (`ranges and dev_put_on`), not an in-out input, `words` at or above the scope's floor.
comptime _DEV_CAP = 8


def _dev_in(block: List[Float32], address: Int, words: Int) -> Bool:
    # Whether (`address`, `words`) is the leading span of the fitted block `block`.
    return len(block) > 0 and Int(block.unsafe_ptr()) == address and words <= len(block)


def _dev_owned(slot: _Slot, address: Int, words: Int) -> Bool:
    """Whether a program's input record (`address`, `words`) is one of the state's own fitted blocks (an address
    of a live block is no other live buffer's)."""
    return (_dev_in(slot[].center, address, words) or _dev_in(slot[].scale, address, words)
            or _dev_in(slot[].extra, address, words) or _dev_in(slot[].anchor, address, words)
            or _dev_in(slot[].anchor_kind, address, words) or _dev_in(slot[].groups_words, address, words)
            or _dev_in(slot[].inf_words, address, words) or _dev_in(slot[].drop_idx, address, words))


def _dev_find(slot: _Slot, count: Int, address: Int, words: Int) -> Int:
    # The memo's store id of (`address`, `words`) among its first `count` entries (-1: absent).
    for i in range(min(count, _DEV_CAP)):  # small-loop(_DEV_CAP): at most eight fitted blocks
        if slot[].dev_keys[3 * i] == address and slot[].dev_keys[3 * i + 1] == words:
            return slot[].dev_keys[3 * i + 2]
    return -1


def _dev_cache_live(word: Int) -> Bool:
    # Whether the cache handle `word` still names a live cache (a closed scope released its caches; handle words
    # carry a generation, so a released word never names another cache).
    if word < 0:
        return False
    try:
        _ = ARENA_CACHES.acquire(arena_handle(word))
        return True
    except error:
        return False


def _dev_source(slot: _Slot, call: _Call, address: Int, words: Int) raises -> Int:
    """The store id of the state's device copy of its block (`address`, `words`) in the caller's scope, or -1 (the
    run copies it as before). The caller checked the scope, the route and that the record is the state's block."""
    var mine = Int64(call[].scope + 1)
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_scope)))
    if Atomic.load[ordering=Ordering.ACQUIRE](flag) == mine and _dev_memo_valid(slot, call):
        var counted = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_count)))
        var found = _dev_find(slot, Int(Atomic.load[ordering=Ordering.ACQUIRE](counted)), address, words)
        if found >= 0:
            return found
    return _dev_build(slot, call, address, words)


@always_inline
def _dev_memo_valid(slot: _Slot, call: _Call) -> Bool:
    """Audit lane L6f: whether the memo (its scope already matched) may serve this run: the caller's transport
    route is the memo's (a store id names a slot of one store), and no entry left a live cache since the memo began
    (THE UNLINK EPOCH: an in-out drop, a release or a scope release may have unlinked and freed a copy the memo
    names; the door looked every record up per call and re-put it). The three words are written at the rebind,
    before the scope flag's release; while the flag names the scope only `dev_epoch` moves, atomically, when
    `_dev_memo_recheck` re-arms the memo (lane L6g). Per run: one acquire load of the epoch and one RELAXED load of
    `dev_epoch` (audit lane A6g: the cost of the plain read it replaced; no word is published through `dev_epoch`,
    the keys are never rewritten under a reader, so a stale value only sends the run to the build path, whose
    recheck re-arms it under the lock), one compare, no lookup."""
    if slot[].dev_epoch_at == 0 or slot[].dev_memo_route != arena_cache_route(call[].route.second) + 1:
        return False
    var epoch = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=slot[].dev_epoch_at)
    return Atomic.load[ordering=Ordering.ACQUIRE](epoch) == Atomic.load[ordering=Ordering.RELAXED](_dev_epoch_word(slot))


@always_inline
def _dev_epoch_word(slot: _Slot) -> MutPointer[Int64, MutUntrackedOrigin]:
    # The memo's recorded epoch `dev_epoch` (an Int: the 64-bit word read and written atomically here, because
    # `_dev_memo_recheck` re-arms it while the scope flag still names the memo's scope).
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_epoch)))


def _dev_memo_recheck(slot: _Slot, call: _Call) -> Bool:
    """Audit lane L6g: THE UNLINK EPOCH moved since the memo (scope already matched) was armed. The epoch counts
    every entry any caller unlinked from a live cache, anywhere in the process: a fold's y dropped by a search
    (msel `_fold_y_key_drop` / `_target_y_release`), a host record's in-out drop, a release. Most such removals name
    no entry of this memo. The memo is re-armed (the epoch value read FIRST, then every memoized key found in the
    memo's cache under its own id) when none of its entries left; otherwise (one of this state's copies was
    unlinked by another caller) False, and this state alone stops memoizing for the rest of the scope. So one
    removal costs another state one recheck (at most _DEV_CAP finds) on its next run, never the memo for the rest
    of the scope. Build path only, under `dev_lock`; the keys are not rewritten (a lock-free reader may be reading
    them); only `dev_epoch` moves, atomically. Never raises: a cache that cannot be read is a stale memo."""
    if slot[].dev_epoch_at == 0 or slot[].dev_memo_route != arena_cache_route(call[].route.second) + 1:
        return False
    # Audit lane A6g (class A): a memo found dead (one of its own entries gone, below) answers False at once on every
    # later run of the scope: no lease and no finds again per run (the state takes the build path's lookup as e2d273a357
    # did after any removal). `dev_epoch` -1 matches no epoch (a count from 0); the rebind sets it again.
    if Atomic.load[ordering=Ordering.RELAXED](_dev_epoch_word(slot)) < 0:
        return False
    var epoch = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=slot[].dev_epoch_at)
    var now = Atomic.load[ordering=Ordering.ACQUIRE](epoch)  # before the finds: an unlink after it moves it again
    var counted = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_count)))
    var count = min(Int(Atomic.load[ordering=Ordering.ACQUIRE](counted)), _DEV_CAP)
    var alive = True
    try:
        var lease = ARENA_CACHES.acquire(arena_handle(slot[].dev_cache))
        for i in range(count):  # small-loop(_DEV_CAP): at most eight memoized blocks
            if lease[].find(slot[].dev_keys[3 * i], slot[].dev_keys[3 * i + 1], False) != slot[].dev_keys[3 * i + 2]:
                alive = False
                break
    except error:
        alive = False
    Atomic.store[ordering=Ordering.RELEASE](_dev_epoch_word(slot), now if alive else Int64(-1))
    return alive


def _dev_build(slot: _Slot, call: _Call, address: Int, words: Int) raises -> Int:
    """The build path of `_dev_source`, under the slot's own lock word. Two first runs of one state in one scope:
    the second finds the first's entry here (one copy). The memo serves one scope at a time: it is rebound to the
    caller's scope only when the scope it serves has ended (its cache released: no run of that scope is left to
    read it); a run of another LIVE scope (the same state used inside two threads' scopes at once) puts its copy in
    its own scope's cache, recorded in `dev_put` but not memoized (its later runs find it through that cache)."""
    var flag = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_scope)))
    var counted = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_count)))
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_lock)))
    shared_slot_wait_lock(lock)  # lane concurrency: held across device allocation and upload, so a waiter yields
    try:
        var mine = Int64(call[].scope + 1)
        var store = call[].route.second
        var route = arena_cache_route(store) + 1  # + 1: 0 means no copy published yet
        if slot[].dev_route != 0 and slot[].dev_route != route and len(slot[].dev_put) > 0:
            return -1  # the state's copies live in another transport entry's store: copied as before
        var memo = True
        var current = Atomic.load[ordering=Ordering.ACQUIRE](flag)
        if current == mine:
            if _dev_memo_valid(slot, call) or _dev_memo_recheck(slot, call):
                var found = _dev_find(slot, Int(Atomic.load[ordering=Ordering.ACQUIRE](counted)), address, words)
                if found >= 0:
                    return found
            else:
                # Audit lane L6f: one of this memo's entries left the live cache (or another route): the memo
                # serves this scope no more (no key is rewritten under a reader; the next scope rebinds it). Another
                # caller's removal of an entry that is not this state's re-arms it (`_dev_memo_recheck`, lane L6g).
                memo = False
        elif current != 0 and _dev_cache_live(slot[].dev_cache):
            memo = False
        if words < arena_scope_floor(call[].scope):
            return -1
        var cache = arena_scope_cache(call[].scope, store, "x_prep")
        if memo and current != mine:
            # Rebind: the scope the memo served has ended (or none was served). Records of released caches go
            # (their entries were freed by their scope's close).
            var kept = List[Int](capacity=len(slot[].dev_put))
            for i in range(len(slot[].dev_put) // 3):  # driver-loop: over the state's published entries (a few)
                if _dev_cache_live(slot[].dev_put[3 * i]):
                    kept.append(slot[].dev_put[3 * i])
                    kept.append(slot[].dev_put[3 * i + 1])
                    kept.append(slot[].dev_put[3 * i + 2])
            slot[].dev_put = kept^
            Atomic.store[ordering=Ordering.RELEASE](counted, Int64(0))
            if len(slot[].dev_keys) == 0:
                slot[].dev_keys = List[Int](length=3 * _DEV_CAP, fill=0)
            slot[].dev_cache = cache
            # Audit lane L6f: the memo's validity words, before the flag's release (`_dev_memo_valid`). The epoch is
            # read BEFORE the entries below are found or put, so an unlink after that read invalidates them.
            slot[].dev_epoch_at = arena_unlink_epoch_at()
            slot[].dev_epoch = Int(Atomic.load[ordering=Ordering.ACQUIRE](
                MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=slot[].dev_epoch_at)))
            slot[].dev_memo_route = route
            Atomic.store[ordering=Ordering.RELEASE](flag, mine)
        var put = arena_cache_find_or_put(cache, store, address, words, 0)
        if put.pinned:
            # This run published the copy: the state frees it at `_dev_drop` if its scope has not ended first.
            slot[].dev_put.append(cache)
            slot[].dev_put.append(address)
            slot[].dev_put.append(words)
            slot[].dev_store = store
            slot[].dev_route = route
        if memo:
            var count = Int(Atomic.load[ordering=Ordering.ACQUIRE](counted))
            if count < _DEV_CAP:
                slot[].dev_keys[3 * count] = address
                slot[].dev_keys[3 * count + 1] = words
                slot[].dev_keys[3 * count + 2] = put.store_id
                Atomic.store[ordering=Ordering.RELEASE](counted, Int64(count + 1))
        return put.store_id
    finally:
        shared_slot_unlock(lock)


def _dev_drop(slot: _Slot) -> String:
    """Unlink and free every device copy the state published (`dev_put`) from each cache that is still live
    (`arena_cache_drop`: unlinked first, never linked again), then reset the memo. Called before the state's blocks
    change or go (FIT, IMPORT, FREE: no run of the state is in flight, the caller owns it). Returns the first
    failed free's words (empty: none); never raises. A state that never built a copy pays two compares."""
    if len(slot[].dev_put) == 0 and slot[].dev_scope == 0:
        return String("")
    var lock = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_lock)))
    var failure = String("")
    shared_slot_wait_lock(lock)  # lane concurrency: held across device frees, so a waiter yields
    try:
        var done = List[Int]()
        for i in range(len(slot[].dev_put) // 3):  # driver-loop: over the state's published entries (a few)
            var cache = slot[].dev_put[3 * i]
            var seen = False
            for j in range(len(done)):  # small-loop: the distinct caches already dropped (a few scopes)
                if done[j] == cache:
                    seen = True
            if seen:
                continue
            done.append(cache)
            var addresses = List[Int]()
            var counts = List[Int]()
            for k in range(i, len(slot[].dev_put) // 3):  # driver-loop: over this cache's entries
                if slot[].dev_put[3 * k] == cache:
                    addresses.append(slot[].dev_put[3 * k + 1])
                    counts.append(slot[].dev_put[3 * k + 2])
            try:
                # epoch False: only this state's own entries, which no other memo names (another state's blocks
                # are at other addresses), so the other states' memos stay valid (audit lane L6f)
                var released = arena_cache_drop(cache, slot[].dev_store, addresses, counts, False)
                if released.failure.byte_length() > 0 and failure.byte_length() == 0:
                    failure = String(released.failure)
            except error:
                pass  # the cache was released: its scope's close freed these copies
        slot[].dev_put = List[Int]()
        slot[].dev_cache = -1
        slot[].dev_route = 0
        Atomic.store[ordering=Ordering.RELEASE](
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_count))), Int64(0))
        Atomic.store[ordering=Ordering.RELEASE](
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=slot[].dev_scope))), Int64(0))
    finally:
        shared_slot_unlock(lock)
    return failure^


def _dev_inputs(state: Int, call: _Call, mut inputs: List[XprepRunInput], inout_ranges: List[Int],
    scratch: Int) raises:
    """THE STATE'S DEVICE COPY at a run: every input record that is the state's own fitted block (`state`: the slot's
    address; 0: none) and that the door's rule keeps resident is read from the state's copy in the caller's scope
    (`_dev_source`) instead of being copied (or put) again. Outside any scope, or off the range runner with the
    put, nothing is read: one compare (two)."""
    if state == 0 or call[].scope < 0:
        return
    var flags = call[].route.flags
    if not ((flags & PREP_ROUTE_DEV_PUT) != 0 and (flags & PREP_ROUTE_RANGES) != 0
            and (scratch == 0 or (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0)):
        return
    var slot = _Slot(unsafe_from_address=state)
    for i in range(len(inputs)):  # driver-loop: over the program's input records
        var record = inputs[i]
        if record.source >= 0 or record.rows or record.address == 0:
            continue
        if not _dev_owned(slot, record.address, record.words):
            continue
        var rewritten = False
        for j in range(len(inout_ranges) // 2):  # driver-loop: over the program's in-out input ranges
            if inout_ranges[2 * j] == record.offset and inout_ranges[2 * j + 1] == record.offset + record.words:
                rewritten = True
        if rewritten:
            continue
        var source = _dev_source(slot, call, record.address, record.words)
        if source >= 0:
            inputs[i] = XprepRunInput(record.offset, record.words, 0, source, False, 0, False, 0, 0, 0)


def _kind_name(kind: Int) -> String:
    if kind == PREP_KIND_MAXABS:
        return String("MaxAbsScaler")
    if kind == PREP_KIND_BINARIZER:
        return String("Binarizer")
    if kind == PREP_KIND_NORMALIZER:
        return String("Normalizer")
    if kind == PREP_KIND_POLYNOMIAL:
        return String("PolynomialFeatures")
    if kind == PREP_KIND_QUANTILE:
        return String("QuantileTransformer")
    if kind == PREP_KIND_POWER:
        return String("PowerTransformer")
    if kind == PREP_KIND_IMPUTER:
        return String("SimpleImputer")
    if kind == PREP_KIND_KBINS:
        return String("KBinsDiscretizer")
    if kind == PREP_KIND_SPLINE:
        return String("SplineTransformer")
    if kind == PREP_KIND_ORDINAL:
        return String("OrdinalEncoder")
    if kind == PREP_KIND_ONEHOT:
        return String("OneHotEncoder")
    if kind == PREP_KIND_TARGET:
        return String("TargetEncoder")
    if kind == PREP_KIND_SC_POINTWISE:
        return String("Log1pTransformer, ArcsinhTransformer or FunctionTransformer")
    if kind == PREP_KIND_SC_ROWTOTAL:
        return String("TotalCountNormalizer")
    if kind == PREP_KIND_SC_SCALE:
        return String("ClippedStandardScaler")
    if kind == PREP_KIND_SC_REGRESS:
        return String("RegressOut")
    if kind == PREP_KIND_SC_HVG:
        return String("HighlyVariableGenes")
    if kind == PREP_KIND_LABEL:
        return String("LabelEncoder")
    if kind == PREP_KIND_SCRUBLET:
        return String("Scrublet")
    return String("RobustScaler")


def _block_count(kind: Int) -> Int:
    # Fitted blocks, the scalars block included (the docstring's table).
    if kind == PREP_KIND_BINARIZER or kind == PREP_KIND_NORMALIZER:
        return 1
    if kind == PREP_KIND_SPLINE:
        return 2
    if kind == PREP_KIND_QUANTILE:
        return 4
    if kind == PREP_KIND_POWER:
        return 6
    if kind == PREP_KIND_IMPUTER:
        return 5
    if kind == PREP_KIND_ORDINAL:
        return 8  # blocks 4 / 5 (ANCHOR, ANCHOR_KIND) are empty
    if kind == PREP_KIND_ONEHOT:
        return 9  # block 5 (ANCHOR_KIND) is empty
    if kind == PREP_KIND_TARGET:
        # SCALARS, CENTER (block), SCALE (sizes), EXTRA (`_enc`), ANCHOR (`_meta`); then (lane M-PREP, the one-call
        # fit's) ANCHOR_KIND (the classes, float64) and GROUPS (the target kind, int32), empty after a door's fit
        return 7
    if kind == PREP_KIND_SC_POINTWISE:
        return 1
    if kind == PREP_KIND_SC_ROWTOTAL:
        return 2  # SCALARS, CENTER (excluded_)
    if kind == PREP_KIND_SC_SCALE:
        return 4  # SCALARS, CENTER (mean_), SCALE (scale_ / std_), EXTRA (var_)
    if kind == PREP_KIND_SC_REGRESS:
        return 5  # SCALARS, CENTER (covariate_mean_), SCALE (covariate_scale_), EXTRA (mean_), ANCHOR (coef_)
    if kind == PREP_KIND_SC_HVG:
        return 9  # SCALARS and the eight blocks of PREP_KIND_SC_HVG's note
    if kind == PREP_KIND_LABEL:
        return 5  # SCALARS, CENTER (the class words), SCALE / EXTRA / ANCHOR (the CLASS TABLE)
    if kind == PREP_KIND_SCRUBLET:
        return 8  # SCALARS and the seven blocks of PREP_KIND_SCRUBLET's note (lane M-PREP)
    return 3


def _scalar_count(kind: Int) -> Int:
    if (kind == PREP_KIND_MAXABS or kind == PREP_KIND_POLYNOMIAL or kind == PREP_KIND_QUANTILE
            or kind == PREP_KIND_IMPUTER or kind == PREP_KIND_KBINS or _encoder(kind)
            or kind == PREP_KIND_SC_ROWTOTAL or kind == PREP_KIND_SC_SCALE or kind == PREP_KIND_SC_REGRESS
            or kind == PREP_KIND_SC_HVG or kind == PREP_KIND_LABEL):
        return 2
    if kind == PREP_KIND_SPLINE or kind == PREP_KIND_TARGET:
        return 4
    if kind == PREP_KIND_SCRUBLET:
        return _SCRUBLET_SCALARS
    return 1


def _import_scalar_count(slot: _Slot) -> Int:
    """The scalars words a state's walk carries: `_scalar_count`, except kind 18's C form, whose fit keeps four
    (`_fit_label_c`: K, PREP_LABEL_C_FORM, neg_label, pos_label; lane SFIX-RESTORE2: its import wanted the Python
    door's two and refused every C-form label transformer's restore)."""
    if _label_c(slot):
        return 4
    return _scalar_count(slot[].kind())


def _import_scalars_ok(slot: _Slot, given: Int) -> Bool:
    """`given` scalars words are the walk of this state (`_import_scalar_count`), or (lane onnx-ext) a C-form
    LabelEncoder's four and its imported default code (PREP_LABEL_C_DEFAULT_WORD: an ONNX LabelEncoder's
    default_int64, core/onnx_ml_import.mojo `_label_encoder_load`). Once per import."""
    if given == _import_scalar_count(slot):
        return True
    return (_label_c(slot) and Int(slot[].words[4]) == PREP_LABEL_C_ENCODER
            and given == PREP_LABEL_C_DEFAULT_WORD + 1)


def _block_dtype(slot: _Slot, block: Int) -> Int:
    """The dtype `_block_view` exports a family block in, for the import to take it back as it is (lane
    SFIX-RESTORE2): kind 18's C-form ANCHOR (y_type_) and TargetEncoder's / Scrublet's GROUPS (target_type_,
    doublet_parents_) int32 words; TargetEncoder's ANCHOR_KIND (its classes) float64 words; HighlyVariableGenes'
    INFREQUENT / DROP_IDX (`_keep_idx`, `_keep_inv`: lane w696c) int32 words; every other block float32
    (an int32 block exported as float32 slots, Scrublet's predicted_doublets_, is taken as those slots).

    Lane w696c: `_keep_inv` says -1 for a dropped gene, the word 0xFFFFFFFF, which as a float32 is a NaN: a saved or
    exported copy of a float32 block has its NaN words rewritten to the one NaN word (core/nan_canon.mojo), so a loaded
    HighlyVariableGenes read a dropped gene as kept column 2143289344 and its transform of a CSR X was wrong. The other
    int32 blocks kept in float32 slots hold counts and 0 / 1 masks only, never a NaN's bits."""
    var kind = slot[].kind()
    if block == PREP_BLOCK_ANCHOR and _label_c(slot):
        return MEMBER_I32
    if block == PREP_BLOCK_GROUPS and (kind == PREP_KIND_TARGET or kind == PREP_KIND_SCRUBLET):
        return MEMBER_I32
    if (block == PREP_BLOCK_INFREQUENT or block == PREP_BLOCK_DROP_IDX) and kind == PREP_KIND_SC_HVG:
        return MEMBER_I32
    if block == PREP_BLOCK_ANCHOR_KIND and kind == PREP_KIND_TARGET:
        return MEMBER_I64 if slot[].target_i64 else MEMBER_F64  # lane w35-core: an integer y's classes
    return MEMBER_F32


def _invertible(kind: Int) -> Bool:
    return (kind == PREP_KIND_QUANTILE or kind == PREP_KIND_POWER or kind == PREP_KIND_KBINS or kind == PREP_KIND_ROBUST
            or kind == PREP_KIND_MAXABS or kind == PREP_KIND_IMPUTER  # lane w520-s5: `_inverse_scale`, `_inverse_imputer`
            or _encoder(kind) or kind == PREP_KIND_LABEL)


def _encoder(kind: Int) -> Bool:
    # The category encoders (the restricted form of the encode door).
    return kind == PREP_KIND_ORDINAL or kind == PREP_KIND_ONEHOT


def _categorical(kind: Int) -> Bool:
    # The kinds whose fit is the encode door's category fit (the encoders and TargetEncoder, lane pyout-w5-L6):
    # their NEW words carry the category route and the given lists (`_enc_sections`).
    return _encoder(kind) or kind == PREP_KIND_TARGET


@always_inline
def _func_kind(slot: _Slot) -> Bool:
    """A FunctionTransformer state (kind 13, operation word PREP_SC_FUNC; lane w550-a1)."""
    return slot[].kind() == PREP_KIND_SC_POINTWISE and slot[].words[1] == Float64(PREP_SC_FUNC)


@always_inline
def _missing_kind(slot: _Slot) -> Bool:
    """A MissingIndicator state (kind 7 with PREP_MISSING_PARAM_COUNT words; lane w550-a1)."""
    return slot[].kind() == PREP_KIND_IMPUTER and len(slot[].words) == PREP_MISSING_PARAM_COUNT


def _func_validate(slot: _Slot, call: _Call) raises:
    """validate=True (scikit-learn's check_array of X): one pass over X's words on the host's cores, once per call of a
    transformer that asks for it; one compare otherwise."""
    if slot[].words[_FUNC_VALIDATE_WORD] == 0.0:
        return
    if member_is_handoff(call[].x):
        if not member_handoff_finite(call[].route, call[].x):  # on the device
            raise Error("ValueError: " + admitted_finite_wording(String("FunctionTransformer"), "X"))
        return
    if not call[].x.dense_host(MEMBER_F32):
        return
    if not host_all_finite_f32_strided(call[].x.data, call[].x.cols * 4, 4, call[].x.rows, call[].x.cols):
        raise Error("ValueError: " + admitted_finite_wording(String("FunctionTransformer"), "X"))


def _func_sparse_text() -> String:
    """FunctionTransformer's refusal of a sparse X (lane w550-a1): its named functions are applied to every value of a
    dense array (expit, erfc, ndtr and i0 are not zero at zero, so a sparse matrix's stored values alone would not be
    the answer). Refusal path only."""
    return String("TypeError: FunctionTransformer applies its function to a dense X; a sparse matrix was passed. "
        + "Use X.toarray() to convert it to a dense array.")


def _name(slot: _Slot) -> String:
    if slot[].kind() == PREP_KIND_SC_POINTWISE:
        # kind 13 serves three classes, told apart by its operation word (lane w550-a1: FunctionTransformer)
        if slot[].words[1] == Float64(PREP_SC_FUNC):
            return String("FunctionTransformer")
        return String("ArcsinhTransformer") if slot[].words[1] == Float64(PREP_SC_ASINH) else String(
            "Log1pTransformer")
    if _missing_kind(slot):
        return String("MissingIndicator")  # lane w550-a1: kind 7's thirteen-word form
    if slot[].kind() == PREP_KIND_LABEL and len(slot[].words) == PREP_LABEL_C_PARAM_COUNT:
        # kind 18's C form names its class by word 4 (lane M-PREP)
        return _label_c_name(Int(slot[].words[4]))
    return _kind_name(slot[].kind())


from core.member_refusals import member_dense_f32 as _dense


def _handed(view: MemberMatrix, what: String, estimator: String) raises:
    """A hand-off slot of whole float32 rows (core/member_abi.mojo THE DEVICE HAND-OFF)."""
    if view.dtype != MEMBER_F32 or view.stride != view.cols or view.offset != 0 or view.rows <= 0:
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a float32 hand-off slot")


# THE DEVICE HAND-OFF of a chain's steps (`_prep_member`, MEMBER_DEVICE_*): X in a slot is the program's input record as
# any resident X is (`_x_record`); a slot dst takes the output words out of the run's own arena on the device, in place of
# the image's output region and of the copy home. One compare each for a host view.


def _x_rows(call: _Call, estimator: String) raises:
    """X as the operation reads it: a dense host float32 view, or a hand-off slot read whole."""
    if not member_is_handoff(call[].x):
        _dense(call[].x, "X", estimator)
        return
    _handed(call[].x, "X", estimator)
    if call[].row_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads a hand-off X whole (no row index)")


def _dst_rows(call: _Call, estimator: String) raises:
    """The output rows: a dense host float32 view, or a hand-off slot."""
    if member_is_handoff(call[].dst):
        _handed(call[].dst, "the output buffer", estimator)
    else:
        _dense(call[].dst, "the output buffer", estimator)


def _region(call: _Call) -> Bool:
    """Whether a large output may take the image's output region, which goes to the host."""
    return (call[].route.flags & PREP_ROUTE_OUT) != 0 and not member_is_handoff(call[].dst)


def _slot_record(mut inputs: List[XprepRunInput], offset: Int, words: Int, slot: Int):
    """The record of an answer kept in slot `slot` (x_prep/x_prep_native_owner_run.mojo), in its place by offset: the run
    lists the words between two records as the ones to bring home. (audit w1027a: the body is
    x_prep/x_prep_native_owner_run.mojo `xprep_slot_record`, moved there unchanged for the IterativeImputer's runner.)"""
    xprep_slot_record(inputs, offset, words, slot)


def _kept_in_slot(call: _Call, mut inputs: List[XprepRunInput], offset: Int, words: Int) -> Bool:
    """With a hand-off dst, the output's `words` words at `offset` go there and none comes home; else False."""
    if not member_is_handoff(call[].dst):
        return False
    _slot_record(inputs, offset, words, call[].dst.data)
    return True


def _kept_by(call: _Call, mut prog: EncProgram, offset: Int, words: Int) -> Bool:
    """`_kept_in_slot` of an `EncProgram`, whose records `_enc_run` makes."""
    if not member_is_handoff(call[].dst):
        return False
    prog.keep_in_slot(offset, words, call[].dst.data)
    return True


def _whole(call: _Call, estimator: String) raises:
    """Every column of X; a row index is a dense host int32 / int64 vector
    (the fold's rows of the WHOLE X the caller hands, MEMBER_CAN_ROW_INDEX)."""
    if call[].column_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member reads every column of X (no column index)")
    var index = call[].row_index
    if index.rows > 0 and not ((index.dtype == MEMBER_I32 or index.dtype == MEMBER_I64) and index.cols == 1
                               and index.dense_host(index.dtype)):
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member reads a dense host int32 / int64 row index vector")


def _rows(call: _Call) -> Int:
    """The rows an operation reads: the row index's length, else X's."""
    return call[].row_index.rows if call[].row_index.rows > 0 else call[].x.rows


# `PrepXHeld`, `_fold_rows` / `_fold_rows_of`, `_resident_of` / `_resident_pinned`, `_x_record` /
# `_gathered_record`, `_enc_arena_words` and `_execute` / `_execute_ranges` / `_execute_at` are in
# core/prep_x_record.mojo (lane pyout-w6-L6e: moved unchanged into that leaf; imported above).


def _x_input(call: _Call, words: Int, mut held: PrepXHeld) raises -> XprepRunInput:
    return _x_record(call, 0, words, held, False)


def _x_input(call: _Call, words: Int) -> XprepRunInput:
    # A whole X of a member that reads neither a scope nor a row index (the
    # Select family): copied into the arena by the transport, or put on the
    # device directly when the image has the put and X is large.
    var put = (call[].route.flags & PREP_ROUTE_DEV_PUT) != 0 and words >= _PUT_WORDS
    return XprepRunInput(0, words, call[].x.data, -1, put, words, False, 0, 0, 0)


def _fit_robust(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = _rows(call)
    var d = call[].x.cols
    var project = call[].fit_output == MEMBER_OP_TRANSFORM
    if project:
        _dst_rows(call, estimator)
        if call[].dst.rows != n or call[].dst.cols != d:
            raise Error("ValueError: the output buffer holds one value per element of X")
    var centering = slot[].words[1] != 0.0
    var scaling = slot[].words[2] != 0.0
    var lo = slot[].words[3]
    var hi = slot[].words[4]
    var unit = slot[].words[5] != 0.0
    var select = slot[].words[6] != 0.0
    # words[7] (blocked statistics) is reserved and unread: the blocked order is the only order (lane dead-ops).
    var work = slot[].words[8] != 0.0
    # The door's plan (x_prep/robust_native_run.mojo, lane typed-core-L1): the same layout, fractions, program and
    # fused fit_transform the door builds.
    var flags = call[].route.flags
    var plan = robust_fit_plan(n, d, work, select, project, (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0)
    var center = plan.center
    var scale = plan.scale
    var fused = plan.fused
    var dest = plan.dest
    var arena = HostZeroArena(max(plan.arena, 1))
    var fraction_values = List[Float32](length=3, fill=Float32(0))
    robust_fill_fractions(_F32P(unsafe_from_address=Int(fraction_values.unsafe_ptr())), lo, hi)
    var inputs = List[XprepRunInput](capacity=2)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    inputs.append(XprepRunInput(plan.fractions, 3, Int(fraction_values.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var program = List[Int32]()
    robust_fit_program(program, plan, unit, centering, scaling)
    var stays = fused and _kept_in_slot(call, inputs, dest, n * d)
    _execute(call, arena, plan.host, plan.scratch, 0, 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    _ = fraction_values^
    slot[].clear()
    var ap = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    if centering:
        slot[].center = List[Float32](length=d, fill=Float32(0))
        unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=ap.unsafe_offset(center), count=d)
    if scaling:
        slot[].scale = List[Float32](length=d, fill=Float32(0))
        unsafe_memcpy(dest=slot[].scale.unsafe_ptr(), src=ap.unsafe_offset(scale), count=d)
    slot[].features = d
    slot[].scalars = [Float64(d)]
    slot[].fitted = True
    if fused and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=ap.unsafe_offset(dest), count=n * d)
    _ = arena^
    if project and not fused:
        _transform_robust(slot, call)


def _transform_robust(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This RobustScaler instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using transform.")
    _whole(call, estimator)
    _x_rows(call, estimator)
    _dst_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    robust_check_features(call[].x.cols, d)
    if call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds one value per element of X")
    var has_center = len(slot[].center) > 0
    var has_scale = len(slot[].scale) > 0
    # The door's plan (x_prep/robust_native_run.mojo robust_apply_plan): center_ and scale_ after X, the output
    # region for a large output.
    var plan = robust_apply_plan(n, d, has_center, has_scale, _region(call))
    var dest = plan.dest
    var dev_out = plan.dev_out
    var arena = HostZeroArena(max(plan.host, 1))
    var inputs = List[XprepRunInput](capacity=3)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    if has_center:
        inputs.append(XprepRunInput(plan.center_at, d, Int(slot[].center.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    if has_scale:
        inputs.append(XprepRunInput(plan.scale_at, d, Int(slot[].scale.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var program = List[Int32]()
    robust_apply_program(program, plan)
    # THE STATE'S DEVICE COPY (lane pyout-w6-L6e): center_ / scale_ kept in the caller's scope as the door kept them.
    _dev_inputs(Int(slot), call, inputs, List[Int](), 0)
    var stays = _kept_in_slot(call, inputs, dest, n * d)
    # A large output comes back through the image's output region straight
    # into the caller's buffer (the door's output store).
    _execute(call, arena, plan.host, 0, call[].dst.data if dev_out else 0, n * d if dev_out else 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    if not dev_out and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(dest), count=n * d)
    _ = arena^


def _fit_maxabs(slot: _Slot, call: _Call) raises:
    """The door's `maxabs_fit` (deleted bindings/maxabs_native_door.mojo, at f2ed0dbf1e) over the
    caller's X: the same arena layout, program and fused fit_transform."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = _rows(call)
    var d = call[].x.cols
    var project = call[].fit_output == MEMBER_OP_TRANSFORM
    var flags = call[].route.flags
    # (the direct fit uploads a host X: a hand-off X, there already, is the program's own input)
    var direct = ((flags & PREP_ROUTE_MAXABS_DIRECT) != 0 and call[].row_index.rows == 0
                  and not member_is_handoff(call[].x))
    var work = slot[].words[2] != 0.0
    # MEMBER_DST_ARENA (fit_transform): the fused program runs in the caller's arena (the door's fit arena) and the
    # scaled X stays there for the caller's `xprep_take` at plan.dest; else the transform after the fit runs in the
    # caller's transform arena (`_transform_maxabs`). Same layout function as the caller (prep_fit_dst_arena).
    var given = False
    if project:
        given = _dst_arena_given(call, prep_fit_dst_arena(PREP_KIND_MAXABS, n, d, work, flags, direct), n, d, estimator)
    # The door's plan (x_prep/maxabs_native_run.mojo, lane typed-core-pilot): the same layout, program and fused
    # fit_transform the door builds. words[1] (blocked statistics) is reserved and unread: the blocked order is the
    # only order (lane dead-ops).
    if direct:
        _fit_maxabs_direct(slot, call, n, d, project)
        return
    var plan = maxabs_fit_plan(n, d, work, project, (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0)
    # The caller's arena only holds the fused layout; the unfused fit (n*d at the fused limit) keeps its own.
    var in_dst = given and plan.fused
    var arena = HostZeroArena(unallocated=True) if in_dst else HostZeroArena(max(plan.arena, 1))
    var program = List[Int32]()
    maxabs_fit_program(program, plan, _maxabs_clip(slot))
    var inputs = List[XprepRunInput](capacity=1)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    var address = call[].dst.data if in_dst else Int(arena.unsafe_ptr())
    var stays = plan.fused and _kept_in_slot(call, inputs, plan.dest, n * d)
    _execute_at(call, address, plan.host, plan.scratch, 0, 0, program, inputs, List[Int]())
    _ = held^  # the fold words X's record addresses live past the run
    var ap = _F32P(unsafe_from_address=address)
    var ma = plan.ma
    var sc = plan.sc
    maxabs_fit_refuse(ap.unsafe_offset(ma), d)
    slot[].clear()
    slot[].center = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=ap.unsafe_offset(ma), count=d)
    slot[].scale = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].scale.unsafe_ptr(), src=ap.unsafe_offset(sc), count=d)
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(n)]
    slot[].fitted = True
    if plan.fused and not in_dst and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=ap.unsafe_offset(plan.dest), count=n * d)
    _ = arena^
    if project and not plan.fused:
        _transform_maxabs(slot, call)


def _fit_maxabs_direct(slot: _Slot, call: _Call, n: Int, d: Int, project: Bool) raises:
    """The door's direct fit (the deleted bindings/maxabs_native_door.mojo `maxabs_fit` direct route, recoverable at
    f2ed0dbf1e; lane pyout-w4-L6):
    the image's `maxabs_fit_direct` writes max_abs_ then scale_ (2 d words) from the whole host X (one upload, two
    launches), the infinite-input refusal, then for fit_transform the transform program on the same X (the door's
    `_maxabs_apply` after a direct fit: no fused projection on this route). The same calls and words as the door."""
    # The shape and buffer checks are the transport operation's (the entry's own, in its words).
    var output = List[Float32](length=2 * d, fill=Float32(0))
    var addresses: List[Int] = [call[].x.data, Int(output.unsafe_ptr())]
    _ = xp_transport_call(call[].route.second, XP_MAXABS_FIT_DIRECT, addresses, [n, d])
    var op = _F32P(unsafe_from_address=Int(output.unsafe_ptr()))
    maxabs_fit_refuse(op, d)
    slot[].clear()
    slot[].center = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=op, count=d)
    slot[].scale = List[Float32](length=d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].scale.unsafe_ptr(), src=op.unsafe_offset(d), count=d)
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(n)]
    slot[].fitted = True
    _ = output^
    if project:
        _transform_maxabs(slot, call)


def _transform_maxabs(slot: _Slot, call: _Call) raises:
    """The door's `_maxabs_apply`: stage 3 with scale_ after X."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This MaxAbsScaler instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using transform.")
    _whole(call, estimator)
    _x_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    maxabs_check_features(call[].x.cols, d)
    # The door's plan (x_prep/maxabs_native_run.mojo): scale_ after X (none for an empty scale_ block: the public
    # transform of an estimator whose scale_ is None, as the door), the output region for a large output.
    var has_scale = len(slot[].scale) > 0
    var given = _dst_arena_given(call, prep_dst_arena(PREP_KIND_MAXABS, n, d, has_scale, call[].route.flags), n, d,
                                 estimator)
    var plan = maxabs_apply_plan(n, d, has_scale, _region(call))
    # MEMBER_DST_ARENA: the run is in the caller's arena (the door's `xprep_storage(host)`), nothing is copied; else
    # an arena of the member's own and one copy into the n x d `dst`.
    var arena = HostZeroArena(unallocated=True) if given else HostZeroArena(max(plan.host, 1))
    var inputs = List[XprepRunInput](capacity=2)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    if has_scale:
        inputs.append(XprepRunInput(n * d, d, Int(slot[].scale.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var program = List[Int32]()
    maxabs_apply_program(program, plan, _maxabs_clip(slot))
    _dev_inputs(Int(slot), call, inputs, List[Int](), 0)  # THE STATE'S DEVICE COPY: scale_ (lane pyout-w6-L6e)
    var stays = _kept_in_slot(call, inputs, plan.dest, n * d)
    # A large output comes back through the image's output region straight
    # into the caller's buffer (the door's output store).
    _execute_at(call, call[].dst.data if given else Int(arena.unsafe_ptr()), plan.host, 0,
                call[].dst.data if plan.dev_out else 0, n * d if plan.dev_out else 0, program, inputs, List[Int]())
    _ = held^  # the fold words X's record addresses live past the run
    if not plan.dev_out and not given and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.dest), count=n * d)
    _ = arena^


def _partial_fit_maxabs(slot: _Slot, call: _Call) raises:
    """MaxAbsScaler.partial_fit (lane w520-s5; scikit-learn's `MaxAbsScaler.partial_fit`): a first batch is the fit
    (`_fit_maxabs`); a later batch runs the same fit program over the batch, then keeps the larger of each column's two
    maxima as max_abs_, scale_ from it (a zero made one, `_handle_zeros_in_scale`) and n_samples_seen_ the sum. The
    batch's refusals (an infinite value) come before the state changes. CARE: once per batch, one d-word merge on the
    host after the fit program (a maximum has one answer: no order to fix), outside every element loop."""
    if call[].fit_output != 0:
        member_unsupported(_name(slot), call[].fit_output)
    if not slot[].fitted:
        _fit_maxabs(slot, call)
        return
    var d = slot[].features
    maxabs_check_features(call[].x.cols, d)
    var old_max = slot[].center.copy()
    var seen = slot[].scalars[1] if len(slot[].scalars) > 1 else Float64(0)
    _fit_maxabs(slot, call)
    var n = Float64(_rows(call))
    if len(old_max) == d and len(slot[].center) == d and len(slot[].scale) == d:
        for j in range(d):  # driver-loop: over the fitted columns (the merge, once per batch)
            var m = slot[].center[j]
            if old_max[j] != old_max[j] or old_max[j] > m:  # np.maximum: a NaN maximum stays NaN (lane w520-s5a)
                m = old_max[j]
            slot[].center[j] = m
            slot[].scale[j] = Float32(1) if m == Float32(0) else m
    slot[].scalars = [Float64(d), seen + n]


@always_inline
def _maxabs_clip(slot: _Slot) -> Bool:
    """MaxAbsScaler(clip=True): parameter word 3 (lane w520-s5, scikit-learn's `clip`); read once per program build, it
    picks the affine stage's op (3, or 92 with the clip), so no element reads it (lane w520-s5a)."""
    return len(slot[].words) > 3 and slot[].words[3] != 0.0


def _inverse_scale(slot: _Slot, call: _Call) raises:
    """inverse_transform of RobustScaler and MaxAbsScaler (lane w520-s5; scikit-learn's X * scale_ + center_ and
    X * scale_): the SAME affine stage 3 the transform runs (x_prep/robust_native_run.mojo `robust_apply_plan` /
    `robust_apply_program`, one body), given the inverse map's words: (X - C') / S' with S' = 1 / scale_ and
    C' = -center_ / scale_ (RobustScaler with centering; -center_ without scaling), computed once per call over the d
    fitted columns on the host (the same IEEE float32 division on every column, so every vendor's words agree). The
    two words are not the state's, so the state's device copy (`_dev_inputs`) is not used: they travel as inputs.
    A NaN entry is copied bit for bit, as the transform copies it. Rounding: the result is within about one and a half
    float32 units in the last place of scikit-learn's X * scale_ + center_ (a reciprocal and a division in place of one
    product). MaxAbsScaler keeps max_abs_ in `center`: no centre is read for it.
    CARE: one d-word loop per call outside the element loop; the element loop is the transform's own stage."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using inverse_transform.")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var n = _rows(call)
    var d = slot[].features
    var maxabs = slot[].kind() == PREP_KIND_MAXABS
    if maxabs:
        maxabs_check_features(call[].x.cols, d)
    else:
        robust_check_features(call[].x.cols, d)
    if call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds one value per element of X")
    var has_center = (not maxabs) and len(slot[].center) == d and d > 0
    var has_scale = len(slot[].scale) == d and d > 0
    var inv_scale = List[Float32]()
    var inv_center = List[Float32]()
    if has_scale:
        inv_scale = List[Float32](length=d, fill=Float32(0))
        for j in range(d):  # driver-loop: over the fitted columns (the inverse map's d words, once per call)
            inv_scale[j] = Float32(1) / slot[].scale[j]
    if has_center:
        inv_center = List[Float32](length=d, fill=Float32(0))
        for j in range(d):  # driver-loop: over the fitted columns (once per call)
            if has_scale:
                inv_center[j] = -(slot[].center[j] / slot[].scale[j])
            else:
                inv_center[j] = -slot[].center[j]
    var plan = robust_apply_plan(n, d, has_center, has_scale, _region(call))
    var dest = plan.dest
    var dev_out = plan.dev_out
    var arena = HostZeroArena(max(plan.host, 1))
    var inputs = List[XprepRunInput](capacity=3)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    if has_center:
        inputs.append(XprepRunInput(plan.center_at, d, Int(inv_center.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    if has_scale:
        inputs.append(XprepRunInput(plan.scale_at, d, Int(inv_scale.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var program = List[Int32]()
    robust_apply_program(program, plan)
    _execute(call, arena, plan.host, 0, call[].dst.data if dev_out else 0, n * d if dev_out else 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    _ = len(inv_scale)  # read by the run through their addresses
    _ = len(inv_center)
    if not dev_out:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(dest), count=n * d)
    _ = arena^


def _fit_stateless(slot: _Slot, call: _Call) raises:
    """Binarizer / Normalizer fit: X's width, as the doors' fit records it
    (nothing is uploaded or computed); fit_transform then transforms."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    slot[].clear()
    slot[].features = call[].x.cols
    slot[].scalars = [Float64(call[].x.cols)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_stateless(slot, call)


def _transform_stateless(slot: _Slot, call: _Call) raises:
    var estimator = _name(slot)
    # lane w17-core (FOLLOWUPS 12:40: scikit-learn's Normalizer / Binarizer need no fit, requires_fit False in
    # core/schema/prep.json): an unfitted state transforms X at its own width; a fitted one keeps its width check
    _whole(call, estimator)
    _x_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features if slot[].fitted else call[].x.cols
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var kind = slot[].kind()
    var layout = prep_dst_arena(kind, n, d, False, call[].route.flags)
    # MEMBER_DST_ARENA: the run is in the caller's arena (the door's `xprep_storage(host)`, taken as the door took
    # it: a view or one copy), nothing is copied here; else an arena of the member's own and one copy into `dst`.
    var given = _dst_arena_given(call, layout, n, d, estimator)
    var words = n * d
    var program = List[Int32]()
    var inputs = List[XprepRunInput](capacity=2)
    var held = PrepXHeld()
    inputs.append(_x_input(call, words, held))
    # The kind's word (Binarizer threshold, Normalizer norm code) is the caller's current one (`call.params` [1] when
    # it passes the kind's two words: each public door read `threshold` / `norm` per transform, and set_params may
    # change it after fit), else the state's.
    var word = slot[].words[1]
    if call[].param_count == PREP_STATELESS_PARAM_COUNT and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(kind):
            word = given_words[unsafe_offset=1]
    if kind == PREP_KIND_BINARIZER:
        # X, the threshold word, then the output, all host words at every size (the door's binarizer branch,
        # bindings/prep_stateless_native_door.mojo `_transform` before lane pyout-w4d-L6: it never took the output
        # region).
        var threshold: List[Float32] = [Float32(word)]
        var out = words + 1
        var host = out + words
        if host > _INT32_BOUND:
            raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
        inputs.append(XprepRunInput(words, 1, Int(threshold.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
        _stage(program, OP_BINARIZE, words, 0, words, words, out)
        var stays = _kept_in_slot(call, inputs, out, words)
        var arena = HostZeroArena(unallocated=True) if given else HostZeroArena(max(host, 1))
        _execute_at(call, call[].dst.data if given else Int(arena.unsafe_ptr()), host, 0, 0, 0, program, inputs,
                    List[Int]())
        _ = held^  # the fold words X's record addresses live past the run
        _ = threshold^
        if not given and not stays:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
                src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=words)
        _ = arena^
        return
    # Normalizer (the door's _normalizer_apply): a large output comes back
    # through the image's output region straight into the caller's buffer.
    var dev_out = words >= OUT_MIN_WORDS and _region(call)
    var host = words + (0 if dev_out else words)
    if host + (words if dev_out else 0) > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    _stage(program, OP_NORMALIZE, n, 0, n, d, Int(word), host if dev_out else words)
    var stays = _kept_in_slot(call, inputs, words, words)
    var arena = HostZeroArena(unallocated=True) if given else HostZeroArena(max(host, 1))
    _execute_at(call, call[].dst.data if given else Int(arena.unsafe_ptr()), host, 0,
                call[].dst.data if dev_out else 0, words if dev_out else 0, program, inputs, List[Int]())
    _ = held^  # the fold words X's record addresses live past the run
    if not dev_out and not given and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(words), count=words)
    _ = arena^


def _fit_begin(slot: _Slot, call: _Call) raises:
    # The checks every fit shares: whole X (dense host rows or a hand-off
    # slot), no weights, the one fit output a transformer has.
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].weights.rows > 0:
        raise Error("TypeError: a " + estimator + " member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)


def _apply_begin(slot: _Slot, call: _Call, out_cols: Int) raises:
    # The checks every transform shares (the stateless door's words).
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    if call[].dst.rows != _rows(call) or call[].dst.cols != out_cols:
        raise Error("ValueError: the output buffer holds " + String(out_cols) + " values per row of X")


def _run_layout(call: _Call, mut program: List[Int32], layout: PrepLayout,
    inputs: List[XprepRunInput]) raises -> HostZeroArena:
    """The door's `_run_layout`: scratch words placed past the host words,
    device scratch when the image has it; returns the arena."""
    if layout.host + layout.scratch > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    _place_scratch(program, layout.host)
    var device_scratch = layout.scratch > 0 and (call[].route.flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    var arena = HostZeroArena(max(layout.host + (0 if device_scratch else layout.scratch), 1))
    _execute(call, arena, layout.host, layout.scratch, 0, 0, program, inputs)
    return arena^


def _take(arena: HostZeroArena, offset: Int, count: Int) -> List[Float32]:
    var words = List[Float32](unsafe_uninit_length=count)  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(offset),
            count=count)
    return words^


def _poly_table(words: List[Float64], d: Int, mut index: List[Int], mut start: List[Int]):
    # The door's `_fit` term table from the parameter words.
    _poly_terms(d, Int(words[1]), Int(words[2]), words[3] == 0.0, words[4] != 0.0, index, start)


def _fit_poly(slot: _Slot, call: _Call) raises:
    """The door's `_fit` polynomial branch: the term table of X's width, as
    float32 index words (`_words`: count max(len, 1), exact below 2^24)."""
    _fit_begin(slot, call)
    var d = call[].x.cols
    var index = List[Int]()
    var start = List[Int]()
    _poly_table(slot[].words, d, index, start)
    var nout = len(start) - 1
    slot[].clear()
    slot[].center = List[Float32](length=max(len(index), 1), fill=Float32(0))
    for i in range(len(index)):  # driver-loop: over polynomial term table words (feature metadata)
        slot[].center[i] = Float32(index[i])
    slot[].scale = List[Float32](length=max(len(start), 1), fill=Float32(0))
    for i in range(len(start)):  # driver-loop: over polynomial term starts (feature metadata)
        slot[].scale[i] = Float32(start[i])
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(nout)]
    slot[].fitted = True
    _derive(slot)  # lane lack-b2: powers_, once per fit
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_poly(slot, call)


def _transform_poly(slot: _Slot, call: _Call) raises:
    """The door's `_transform` polynomial branch (X, the term indices, the
    term starts, the products; with MEMBER_DST_F_ORDER, its order='F'
    transpose into a column-major block, through the image's output region
    when large) into the caller's dst, or in the caller's arena under
    MEMBER_DST_ARENA (lane pyout-w4f-L6: the door's layout, `prep_poly_dst_arena`)."""
    var estimator = _name(slot)
    var nout = Int(slot[].scalars[1]) if slot[].fitted else 0
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var fortran = (call[].flags & MEMBER_DST_F_ORDER) != 0
    var layout = prep_poly_dst_arena(n, d, len(slot[].center), len(slot[].scale), fortran, call[].route.flags)
    _dst_rows(call, estimator)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0
    if given:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
    elif call[].dst.rows != n or call[].dst.cols != nout:
        raise Error("ValueError: the output buffer holds " + String(nout) + " values per row of X")
    if len(slot[].scale) != nout + 1:
        raise Error("RuntimeError: PolynomialFeatures term table does not match n_output_features_")
    var words = n * nout
    if words == 0:
        return
    var io = n * d
    var so = io + len(slot[].center)
    var out = so + len(slot[].scale)
    var fo = out + words
    var dev_out = fortran and words >= OUT_MIN_WORDS and _region(call)
    var host = out + words + (words if fortran and not dev_out else 0)
    if host + (words if dev_out else 0) > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    var inputs = List[XprepRunInput](capacity=3)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    inputs.append(XprepRunInput(io, len(slot[].center), Int(slot[].center.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(so, len(slot[].scale), Int(slot[].scale.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var program = List[Int32]()
    _stage(program, OP_POLY, words, 0, n, d, io, so, nout, out)
    if fortran:
        _stage(program, OP_TRANSPOSE, words, out, n, nout, host if dev_out else fo)
    var arena = HostZeroArena(unallocated=True) if given else HostZeroArena(host)
    _dev_inputs(Int(slot), call, inputs, List[Int](), 0)  # THE STATE'S DEVICE COPY: the term table (lane pyout-w6-L6e)
    var stays = _kept_in_slot(call, inputs, fo if fortran else out, words)
    # A large F-order output comes back through the image's output region straight into the caller's buffer (the
    # door's output store).
    _execute_at(call, call[].dst.data if given else Int(arena.unsafe_ptr()), host, 0,
                call[].dst.data if dev_out else 0, words if dev_out else 0, program, inputs, List[Int]())
    _ = held^  # the fold words X's record addresses live past the run
    if not given and not dev_out and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(fo if fortran else out), count=words)
    _ = arena^


def _fit_quantile(slot: _Slot, call: _Call) raises:
    """The door's `_quantile_fit`: the optional keyed row subsample
    (f2_perm_rows, p2m_rgather), then `_quantile_program`."""
    _fit_begin(slot, call)
    var n_all = _rows(call)
    var d = call[].x.cols
    var n = n_all
    var subsample = Int(slot[].words[3])
    var permute = subsample >= 0 and n_all > subsample
    if permute:
        n = subsample
    var nq = max(1, min(Int(slot[].words[2]), n))
    var layout = PrepLayout(n_all * d, slot[].words[7] != 0.0)
    var program = List[Int32]()
    var inputs = List[XprepRunInput](capacity=3)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n_all * d, held))
    var xo = 0
    # The uint64 seed's (low, high) 32-bit words (`_seed_words`).
    var seed_words = List[Float32](length=2, fill=Float32(0))
    if permute:
        var rows = layout.alloc(n)
        var sample = layout.alloc(n * d)
        var so = layout.alloc(2)
        var bits = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(seed_words.unsafe_ptr()))
        bits[unsafe_offset=0] = UInt32(Int(slot[].words[4]))
        bits[unsafe_offset=1] = UInt32(Int(slot[].words[5]))
        inputs.append(XprepRunInput(so, 2, Int(seed_words.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
        _stage(program, OP_PERM_ROWS, n, so, n_all, rows)
        _stage(program, OP_RGATHER, n * d, xo, d, rows, sample)
        xo = sample
    var placed = _quantile_program(program, layout, Int(slot[].words[6]), xo, n, d, nq)
    var grid = placed[0]
    var nb = placed[1]
    var qo = placed[2]
    var qt = placed[3]
    var level: List[Float32] = [Float32(nq - 1)]
    inputs.append(XprepRunInput(nb, 1, Int(level.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var arena = _run_layout(call, program, layout, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    _ = seed_words^
    _ = level^
    slot[].clear()
    slot[].center = _take(arena, qo, nq * d)
    slot[].scale = _take(arena, grid, nq)
    slot[].extra = _take(arena, qt, nq * d)
    _ = arena^
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(nq)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _apply_quantile(slot, call, False)


def _apply_quantile(slot: _Slot, call: _Call, inverse: Bool) raises:
    """The door's `_quantile_apply`: one qt_apply / qt_inverse stage, into the caller's n x d dst, or in the caller's
    arena under MEMBER_DST_ARENA (lane pyout-w4g-L6: the door's layout, `prep_quantile_dst_arena`; no copy)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var nq = Int(slot[].scalars[1])
    var given = _dst_arena_given(call, prep_quantile_dst_arena(n, d, nq, call[].route.flags), n, d, estimator)
    if len(slot[].center) != nq * d or len(slot[].scale) != nq:
        raise Error("RuntimeError: QuantileTransformer fitted quantiles do not match n_quantiles_")
    # output_distribution is the caller's current word (`call.params` [1] when it passes the kind's words: the public
    # door read it per transform, and set_params may change it after fit), else the state's (lane pyout-w4g-L6).
    var normal_word = slot[].words[1]
    if call[].param_count == PREP_QUANTILE_PARAM_COUNT and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_QUANTILE):
            normal_word = given_words[unsafe_offset=1]
    var normal = normal_word != 0.0
    var words = n * d
    var qo = words
    var ro = qo + nq * d
    var out = ro + nq
    var dev_out = words >= OUT_MIN_WORDS and _region(call)
    var host = out + (0 if dev_out else words)
    if host + (words if dev_out else 0) > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    var inputs = List[XprepRunInput](capacity=3)
    var held = PrepXHeld()
    inputs.append(_x_input(call, words, held))
    inputs.append(XprepRunInput(qo, nq * d, Int(slot[].center.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(ro, nq, Int(slot[].scale.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var program = List[Int32]()
    _stage(program, OP_QT_INVERSE if inverse else OP_QT_APPLY, words, 0, n, d, qo, nq, ro, 1 if normal else 0, out)
    _dev_inputs(Int(slot), call, inputs, List[Int](), 0)  # THE STATE'S DEVICE COPY: quantiles, references
    var stays = _kept_in_slot(call, inputs, out, words)
    var arena = HostZeroArena(unallocated=True) if given else HostZeroArena(max(host, 1))
    # A large output comes back through the image's output region straight
    # into the caller's buffer (the door's output store).
    _execute_at(call, call[].dst.data if given else Int(arena.unsafe_ptr()), host, 0,
                call[].dst.data if dev_out else 0, words if dev_out else 0, program, inputs, List[Int]())
    _ = held^  # the fold words X's record addresses live past the run
    if not given and not dev_out and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=words)
    _ = arena^


def _fit_power(slot: _Slot, call: _Call) raises:
    """The door's `_power_fit`: `_power_program` with the words its door
    reads per fit (family word, fast flags, host-column binding, tier),
    then the Box-Cox refusal on the column minima, in the door's words."""
    _fit_begin(slot, call)
    var n = _rows(call)
    var d = call[].x.cols
    var method = Int(slot[].words[1])
    var standardize = slot[].words[2] != 0.0
    var layout = PrepLayout(n * d, slot[].words[7] != 0.0)
    var program = List[Int32]()
    var placed = _power_program(program, layout, Int(slot[].words[3]), Int(slot[].words[4]), slot[].words[5] != 0.0,
        slot[].words[6] != 0.0, n, d, method, standardize)
    var st = placed[0]
    var lam = placed[1]
    var anchor = placed[2]
    var anchor_kind = placed[3]
    var mean = placed[4]
    var scale = placed[5]
    var centered = placed[6]
    var inputs = List[XprepRunInput](capacity=1)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * d, held))
    var arena = _run_layout(call, program, layout, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    if method == 1:
        var base = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
        for j in range(d):  # driver-loop: over the per-column minima (feature metadata)
            if base[unsafe_offset=st + 3 * d + j] <= 0:
                raise Error("ValueError: mojolearn: The Box-Cox transformation can only be applied to strictly positive data")
    slot[].clear()
    slot[].extra = _take(arena, lam, d)
    if centered and standardize:
        slot[].anchor = _take(arena, anchor, d)
        slot[].anchor_kind = _take(arena, anchor_kind, d)
    if standardize:
        slot[].center = _take(arena, mean, d)
        slot[].scale = _take(arena, scale, d)
    _ = arena^
    slot[].features = d
    slot[].scalars = [Float64(d)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _apply_power(slot, call, False)


def _apply_power(slot: _Slot, call: _Call, inverse: Bool) raises:
    """The door's `_power_apply`: one pt_apply / pt_inverse stage over the
    fitted lambdas, standardization and anchors, in the door's layout, into the caller's n x d dst, or in the
    caller's arena under MEMBER_DST_ARENA (lane pyout-w4g-L6: the door's layout, `prep_power_dst_arena`; no copy).
    The method and standardize words are the caller's current ones (`call.params` [1], [2] when it passes the kind's
    words: the public door read `_method` and `standardize` per transform), else the state's."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var method = Int(slot[].words[1])
    var standardize = len(slot[].center) > 0
    if call[].param_count == PREP_POWER_PARAM_COUNT and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_POWER):
            method = Int(given_words[unsafe_offset=1])
            standardize = given_words[unsafe_offset=2] != 0.0
    if standardize and (len(slot[].center) != d or len(slot[].scale) != d):
        raise Error("RuntimeError: PowerTransformer was fitted without standardize: _mean and _scale are not set")
    var anchored = len(slot[].anchor) > 0
    var given = _dst_arena_given(call, prep_power_dst_arena(n, d, standardize, anchored, call[].route.flags), n, d,
                                 estimator)
    var words = n * d
    var inputs = List[XprepRunInput](capacity=6)
    var held = PrepXHeld()
    inputs.append(_x_input(call, words, held))
    var host = words
    var lo = host
    host += d
    inputs.append(XprepRunInput(lo, d, Int(slot[].extra.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var mo = -1
    var so = -1
    if standardize:
        mo = host
        host += d
        so = host
        host += d
        inputs.append(XprepRunInput(mo, d, Int(slot[].center.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
        inputs.append(XprepRunInput(so, d, Int(slot[].scale.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var dev_out = words >= OUT_MIN_WORDS and _region(call)
    var out = host
    if not dev_out:
        host += words
    var ao = -1
    var ko = -1
    if anchored:
        ao = host
        host += d
        ko = host
        host += d
        inputs.append(XprepRunInput(ao, d, Int(slot[].anchor.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
        inputs.append(XprepRunInput(ko, d, Int(slot[].anchor_kind.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    if host + (words if dev_out else 0) > _INT32_BOUND:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    if dev_out:
        out = host
    var program = List[Int32]()
    _stage(program, OP_PT_INVERSE if inverse else OP_PT_APPLY, words, 0, n, d, lo, method, mo, so, out, ao, ko)
    _dev_inputs(Int(slot), call, inputs, List[Int](), 0)  # THE STATE'S DEVICE COPY: lambdas_ and the scaler words
    var stays = _kept_in_slot(call, inputs, out, words)
    var arena = HostZeroArena(unallocated=True) if given else HostZeroArena(max(host, 1))
    _execute_at(call, call[].dst.data if given else Int(arena.unsafe_ptr()), host, 0,
                call[].dst.data if dev_out else 0, words if dev_out else 0, program, inputs, List[Int]())
    _ = held^  # the fold words X's record addresses live past the run
    if not given and not dev_out and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=words)
    _ = arena^


def _enc_run(call: _Call, mut prog: EncProgram, second: Int, output: Int, scoped: Bool = True) raises -> HostZeroArena:
    """`_enc_run` with one second buffer (owner 1)."""
    var seconds: List[Int] = [second]
    return _enc_run(call, prog, seconds, output, scoped)


def _enc_run(call: _Call, mut prog: EncProgram, seconds: List[Int], output: Int, scoped: Bool = True,
    at: Int = 0, state: Int = 0) raises -> HostZeroArena:
    """The encode door's `EncProg.run_caps` over the member's own input
    records: owner 0 is the caller's X (`_x_record`: resident in the caller's
    scope, gathered by the fold's row index, or put on the device when the
    image has the put and X is large), owner k >= 1 the buffer at
    `seconds[k - 1]` (a fitted vector, y, the weights), -1 the program's own words. `output`: the caller's buffer for the
    program's output region (0: none). `scoped` False: a member without
    MEMBER_CAN_SCOPE (the Select family) never reads the caller's scope or
    pin. `state`: the slot's address when the seconds include the state's fitted blocks (THE STATE'S DEVICE COPY,
    `_dev_inputs`; 0: none). Returns the host arena."""
    return _enc_run_gathered(call, prog, seconds, output, scoped, at, -1, MemberMatrix(), state)


def _in_out(prog: EncProgram, offset: Int, words: Int) -> Bool:
    # Whether a stage of `prog` rewrites the input record at `offset` (the door's rule: in-out inputs are copied up,
    # never resident, device-gathered or put directly).
    for j in range(len(prog.inout_ranges) // 2):  # driver-loop: over the program's in-out input ranges
        if prog.inout_ranges[2 * j] == offset and prog.inout_ranges[2 * j + 1] == offset + words:
            return True
    return False


def _enc_run_gathered(call: _Call, mut prog: EncProgram, seconds: List[Int], output: Int, scoped: Bool, at: Int,
    y_owner: Int, y_index: MemberMatrix, state: Int = 0) raises -> HostZeroArena:
    """`_enc_run` with a SECOND GATHERED INPUT (lane pyout-w6-L6d): the owner `y_owner` (>= 1; -1: none) is the
    whole base in `call.y` with its fold's rows `y_index` (rows 0: the whole base) and its pin `call.y_pin`, taken
    by X's rules (`_gathered_record`): RegressOut's covariates, an `xprep_values` record the door owned as it owned
    X (`EncProg.own_x`). Every other caller buffer (owner >= 1) is the door's rule for a host record
    (bindings/x_prep_native_owner_door.mojo `xprep_run_records`): put on the device directly when the run has the
    range runner and the put and it holds 2^20 words or more (lane pyout-w6-L6d: the member had staged every one
    through the host arena, the B arm MOJOLEARN_XPREP_FAST_DIRECT_OFF lost: a count-data CSR X's buffers, a large
    fitted block, a long y), else copied into the arena."""
    prog.check_bound()
    var held = PrepXHeld()
    var held_y = PrepXHeld()
    var flags = call[].route.flags
    # The door's `ranges and dev_put_on` for a direct put (`ranges`: no scratch, or an output or scratch entry, and
    # the range runner), read once per run.
    var direct = ((flags & PREP_ROUTE_DEV_PUT) != 0 and (flags & PREP_ROUTE_RANGES) != 0
                  and (prog.scratch_size == 0 or (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0))
    # PREP_CSR_PINS: owners 1..3 are the CSR request block's buffers with their pins (words 4..6) and kept words
    # (7..9); on a device route with the range runner (`_gathered_record`'s rule) each is kept resident in the scope.
    var csr_pins = scoped and (call[].flags & MEMBER_X_CSR) != 0 and (call[].flags & PREP_CSR_PINS) != 0
    var resident_route = ((flags & PREP_ROUTE_DEV_PUT) != 0 and (flags & PREP_ROUTE_RANGES) != 0
                          and (flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0)
    var block = call[].x.data if csr_pins else 0
    # `x_free`: no record is X (owner 0) and X is no CSR block: a second record that is the whole `call.x` (kind 18's
    # label buffer, read as owner 1) may take X's pin (`_second_pinned`), which then names one entry only.
    var x_free = (call[].flags & MEMBER_X_CSR) == 0 and call[].pin != 0
    if x_free:
        for i in range(len(prog.inputs)):  # driver-loop: over the program's input records (a few)
            if prog.inputs[i].owner == 0:
                x_free = False
    var inputs = List[XprepRunInput](capacity=len(prog.inputs))
    for i in range(len(prog.inputs)):  # driver-loop: over the program's input records
        var record = prog.inputs[i]
        if record.owner == 0:
            # X: a resident or gathered record never for an input a stage rewrites.
            inputs.append(_x_record(call, record.offset, record.words, held, _in_out(prog, record.offset, record.words),
                                    scoped))
        elif y_owner >= 1 and record.owner == y_owner:
            # `y_owner` -1 is "no second gathered input" (`_enc_run`), the same word as a program-owned parameter
            # list's owner (`EncProgram.input`, owner -1): without the `>= 1` test every parameter list of every
            # `_enc_run` program was read as `call.y` (address 0 when the call has no y: a segfault).
            inputs.append(_gathered_record(call, record.offset, record.words, held_y,
                                           _in_out(prog, record.offset, record.words), scoped, call[].y, y_index, True))
        else:
            var address = record.address if record.owner < 0 else seconds[record.owner - 1]
            if csr_pins and resident_route and record.owner >= 1 and record.owner <= 3 and address != 0:
                var words_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=block)
                var pin = words_at[unsafe_offset=3 + record.owner]
                if pin != 0 and not _in_out(prog, record.offset, record.words):
                    var source = _resident_pinned(call, address, record.words, False, pin, False,
                                                  block + 8 * (6 + record.owner))
                    if source >= 0:
                        inputs.append(XprepRunInput(record.offset, record.words, 0, source, False, 0, False, 0, 0, 0))
                        continue
            if (scoped and direct and record.owner >= 1 and address != 0
                    and (call[].y_pin != 0 or call[].weights_pin != 0 or (x_free and call[].pin != 0))
                    and not _in_out(prog, record.offset, record.words)):
                var kept = _second_pinned(call, address, record.words, x_free)
                if kept >= 0:
                    inputs.append(XprepRunInput(record.offset, record.words, 0, kept, False, 0, False, 0, 0, 0))
                    continue
            var put = (record.owner > 0 and direct and address != 0 and record.words >= _PUT_WORDS
                       and not _in_out(prog, record.offset, record.words))
            inputs.append(XprepRunInput(record.offset, record.words, address, -1, put, record.words if put else 0, False,
                                        0, 0, 0))
    # THE STATE'S DEVICE COPY (lane pyout-w6-L6e): the state's fitted blocks among the records, inside a scope.
    if scoped:
        _dev_inputs(state, call, inputs, prog.inout_ranges, prog.scratch_size)
    for k in range(len(prog.slot_output) // 3):  # small-loop(the outputs kept in slots, three at most; none for every other run)
        _slot_record(inputs, prog.slot_output[3 * k], prog.slot_output[3 * k + 1], prog.slot_output[3 * k + 2])
    var host = prog.host
    var scratch = prog.scratch_size
    # `at` nonzero: the caller's zeroed arena of the program's host words (MEMBER_DST_ARENA; lane pyout-w4g-L6).
    var arena = HostZeroArena(unallocated=True) if at != 0 else HostZeroArena(max(_enc_arena_words(prog, call[].route.flags), 1))
    _execute_at(call, at if at != 0 else Int(arena.unsafe_ptr()), host, scratch,
        output if prog.out_words > 0 else 0, prog.out_words, prog.stage_words(), inputs, prog.inout_ranges)
    _ = held^  # the fold words X's record addresses live past the run
    _ = held_y^  # the second gathered input's fold words too
    return arena^


def _second_pinned(call: _Call, address: Int, words: Int, x_free: Bool) raises -> Int:
    """THE PER-INPUT PINS of a fit's second buffers (orchestrator item 2a, audit lane L6f): the store id of the
    resident copy of `call.y` (`call.y_pin`) or `call.weights` (`call.weights_pin`) when the record at `address` is
    that whole buffer, in the caller's scope at or above its floor (found, or put once and published with that pin,
    `y_pin_kept` / `weights_pin_kept` set), else -1 (copied or put as before). The door's run kept each record it
    owned resident by this rule, pinning its object (f2ed0dbf1e x_prep_native_owner_door `xprep_run_records`
    :366-372: a TargetEncoder's target and folds, a KBins / Spline sample_weight, a TotalCountNormalizer's columns,
    HighlyVariableGenes' batch codes). Only a record of the WHOLE buffer (its words as the matrix gives them, 8-byte
    items counted twice) takes the pin, so a token is published in at most one entry (THE PIN RULE). The caller has
    checked the scope, the route (the door's `ranges and dev_put_on`) and that the record is not in-out. With
    `x_free` (the program has no X record) the whole `call.x` read as a second record takes X's pin `call.pin`
    (`pin_kept`): kind 18's label buffer, which the door's `_own_labels` owned (audit lane L6f)."""
    if x_free and call[].pin != 0 and address == call[].x.data and words == _matrix_words(call[].x):
        return _resident_pinned(call, address, words, False, call[].pin, False, 0)
    if call[].y_pin != 0 and address == call[].y.data and words == _matrix_words(call[].y):
        return _resident_pinned(call, address, words, False, call[].y_pin, True, 0)
    if call[].weights_pin != 0 and address == call[].weights.data and words == _matrix_words(call[].weights):
        return _resident_pinned(call, address, words, False, call[].weights_pin, False,
                                Int(Pointer(to=call[].weights_pin_kept)))
    return -1


def _matrix_words(m: MemberMatrix) -> Int:
    # The 4-byte words of a dense host matrix (an 8-byte item is two).
    return m.rows * m.cols * (2 if m.dtype == MEMBER_F64 or m.dtype == MEMBER_I64 else 1)


def _iword(arena: HostZeroArena, offset: Int) -> Int:
    # An int32 word a stage wrote into the arena (the door's `_iword`).
    return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(arena.unsafe_ptr()))[unsafe_offset=offset])


def _fold_weights(call: _Call) raises -> List[Float32]:
    """The weights of the fold's rows (`call.row_index` over the whole X's
    weights), bounds-checked, split across the host's workers."""
    var n = call[].row_index.rows
    var base = call[].weights.rows
    var out = List[Float32](length=n, fill=Float32(0))
    # a row: its index read and tested twice, the weight there copied into the row's own place
    var tasks = host_predict_task_count_work(n, 4 * n)
    var chunk = host_predict_chunk(n, tasks)
    var bad = List[Int](length=tasks, fill=0)
    var flags = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var wide = call[].row_index.dtype == MEMBER_I64
    var source = call[].row_index.data
    var weights = _F32P(unsafe_from_address=call[].weights.data)
    var into = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))

    def task(worker: Int) {imm chunk, imm n, imm base, imm wide, imm source, imm flags, imm weights, imm into}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        var out_of_range = 0
        for r in range(begin, end):
            var row = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=source)[unsafe_offset=r]) if wide else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=source)[unsafe_offset=r])
            if row < 0 or row >= base:
                out_of_range = 1
                continue
            into[unsafe_offset=r] = weights[unsafe_offset=row]
        flags[unsafe_offset=worker] = out_of_range

    host_parallelize(task, tasks)
    for w in range(tasks):  # driver-loop: over the workers' range flags
        if bad[w] != 0:
            raise Error(admitted_rows_range_refusal(base))
    return out^


struct PrepWeights(Movable):
    """A fit's checked sample weights: `address` of n float32 words (the
    caller's, or the fold's gathered into `fold`), `positive` of them
    positive; `given` False: none."""
    var given: Bool
    var fold: List[Float32]
    var address: Int
    var positive: Int

    def __init__(out self):
        self.given = False
        self.fold = List[Float32]()
        self.address = 0
        self.positive = 0


def _weights_check(call: _Call, n: Int, estimator: String, blocked: Bool, work: Bool,
    known: Int = -1) raises -> PrepWeights:
    """The encode door's `_check_weights` over `call.weights` (the fold's
    rows of the whole X's weights with a row index): its program
    (`enc_weights_stage` on owner 1) and its two refusals, in its words.
    `known` >= 0: this fit's weights were already checked by its program
    (their positive count; SplineTransformer's second FIT in a resized
    caller arena, audit A6): the program is not run again."""
    var out = PrepWeights()
    if call[].weights.rows == 0:
        return out^
    if not call[].weights.dense_host(MEMBER_F32) or call[].weights.cols != 1:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member reads sample_weight as a dense host float32 vector")
    # PREP_WEIGHTS_OF_ROWS: the weights are the fold's own rows (one per row of call.row_index; the public door's
    # sample_weight, aligned with the X it was given), never gathered.
    var own_rows = (call[].flags & PREP_WEIGHTS_OF_ROWS) != 0 and call[].row_index.rows > 0
    var expect = call[].row_index.rows if own_rows else call[].x.rows
    if call[].weights.rows != expect:
        raise Error("ValueError: mojolearn: sample_weight has " + String(call[].weights.rows) + " entries; X has "
                    + String(expect) + " rows")
    out.given = True
    out.address = call[].weights.data
    if call[].row_index.rows > 0 and not own_rows:
        out.fold = _fold_weights(call)
        out.address = Int(out.fold.unsafe_ptr())
    if known >= 0:
        out.positive = known
        return out^
    var check = EncProgram(work)
    var plan = enc_weights_stage(check, 1, n, blocked)
    var ran = _enc_run(call, check, out.address, 0)
    var ap = _F32P(unsafe_from_address=Int(ran.unsafe_ptr()))
    var count = ap[unsafe_offset=plan.stats]
    var low = ap[unsafe_offset=plan.stats + 3]
    out.positive = _iword(ran, plan.positives)
    _ = ran^
    _ = len(check.consts_f)  # the program's own input words live past the run
    # a NaN is not counted by col_stats
    if Int(count) != n or low < 0:
        raise Error("ValueError: mojolearn: " + estimator + " sample_weight must be nonnegative")
    if out.positive == 0:
        raise Error("ValueError: mojolearn: " + estimator + " sample_weight is all zero")
    return out^


def _kbins_method(strategy: Int) -> String:
    # The quantile_method a strategy code stands for (the door's `_kbins_strategy`).
    if strategy == 1:
        return String("averaged_inverted_cdf")
    if strategy == 2:
        return String("linear")
    if strategy == 4:
        return String("inverted_cdf")
    if strategy == 5:
        return String("closest_observation")
    if strategy == 6:
        return String("interpolated_inverted_cdf")
    if strategy == 7:
        return String("hazen")
    if strategy == 8:
        return String("weibull")
    if strategy == 9:
        return String("median_unbiased")
    return String("normal_unbiased")


def _kbins_given_widths(call: _Call, mut widths: List[Int]) raises -> Bool:
    """Under PREP_KBINS_WIDTHS_GIVEN: `widths` = the caller's current n_bins_
    entries (`call.params` past the kind's words; the public door read them
    per call) and True; else False and `widths` untouched."""
    if (call[].flags & PREP_KBINS_WIDTHS_GIVEN) == 0:
        return False
    if call[].params == 0 or call[].param_count < PREP_KBINS_HEADER:
        raise Error("mojolearn: internal error (please report it): PREP_KBINS_WIDTHS_GIVEN takes the kind's words and the n_bins_ entries")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var m = Int(w[unsafe_offset=8])
    if w[unsafe_offset=0] != Float64(PREP_KIND_KBINS) or m < 0 or call[].param_count != PREP_KBINS_HEADER + m:
        raise Error("mojolearn: internal error (please report it): PREP_KBINS_WIDTHS_GIVEN takes the kind's words and words[8] n_bins_ entries")
    widths = List[Int](capacity=m)
    for j in range(m):  # driver-loop: over the given per-column bin counts (feature metadata)
        widths.append(Int(w[unsafe_offset=PREP_KBINS_HEADER + j]))
    return True


def _kbins_widths(slot: _Slot) -> List[Int]:
    # n_bins_: each column's edge count less one.
    var widths = List[Int](capacity=len(slot[].scale))
    for j in range(len(slot[].scale)):  # driver-loop: over the fitted per-column edge counts (feature metadata)
        widths.append(Int(slot[].scale[j]) - 1)
    return widths^


def _kbins_cols(slot: _Slot) -> Int:
    # transform's width: the codes (ordinal) or the one-hot blocks.
    if slot[].words[1] == Float64(PREP_KBINS_ORDINAL):
        return slot[].features
    var total = 0
    for j in range(len(slot[].scale)):  # driver-loop: over the fitted per-column edge counts (feature metadata)
        total += Int(slot[].scale[j]) - 1
    return total


def _fit_kbins(slot: _Slot, call: _Call) raises:
    """The encode door's `_kbins_fit` (bindings/prep_encode_native_door.mojo):
    `_check_weights`' program on the weights when given, then
    `kbins_fit_stage` over X (subsample drawn in the program), in the door's
    order and words. The weights of a fold are its rows of the whole X's."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = _rows(call)
    var d = call[].x.cols
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var strat = Int(w[unsafe_offset=2])
    var blocked = w[unsafe_offset=6] != 0.0
    var work = w[unsafe_offset=7] != 0.0
    var weights = _weights_check(call, n, estimator, blocked, work)
    var given = weights.given
    var subsample = Int(w[unsafe_offset=3])
    var resample = subsample >= 0 and n > subsample
    var draw = KB_DRAW_NONE
    var draws = 0
    if resample:
        if w[unsafe_offset=10] != 0.0:
            raise Error(KB_RNG_WORDS)
        draws = subsample
        # a weighted resample with replacement is drawn in the fit's program,
        # and the edges of its rows are then unweighted
        draw = KB_DRAW_WEIGHTED if given else KB_DRAW_PLAIN
    var weighted = given and not resample
    var per_column = Int(w[unsafe_offset=8])
    var bins = List[Int](capacity=d)
    if per_column == 0:
        for _ in range(d):  # driver-loop: over the per-column n_bins argument
            bins.append(Int(w[unsafe_offset=9]))
    else:
        for j in range(per_column):  # driver-loop: over the per-column n_bins argument
            bins.append(Int(w[unsafe_offset=PREP_KBINS_HEADER + j]))
    var smallest = bins[0] if len(bins) > 0 else 0
    var nbmax = 0
    for j in range(len(bins)):  # driver-loop: over the per-column n_bins argument
        smallest = min(smallest, bins[j])
        nbmax = max(nbmax, bins[j])
    if len(bins) != d or smallest < 2:
        raise Error("ValueError: mojolearn: n_bins must be >= 2 per feature")
    if weighted and strat != 0 and strat != 1 and strat != 3 and strat != 4:
        raise Error("ValueError: mojolearn: When fitting with strategy='quantile' and sample weights, quantile_method "
                    + "should either be set to 'averaged_inverted_cdf' or 'inverted_cdf', got "
                    + "quantile_method='" + _kbins_method(strat) + "' instead.")
    var prog = EncProgram(work)
    var request = KBinsFit(n, d, 0, strat, bins^, nbmax, draw, draws, Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]), weighted,
                           1 if given else -1, weights.positive, blocked)
    var plan = kbins_fit_stage(prog, request)
    var arena = _enc_run(call, prog, weights.address, 0)
    _ = weights^  # the fold's weights live past the run
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var stride = nbmax + 1
    slot[].clear()
    slot[].center = _take(arena, plan.edges, d * stride)
    slot[].scale = _take(arena, plan.counts, d)
    _ = arena^
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(stride)]
    slot[].fitted = True
    _derive(slot)  # lane lack-b2: n_bins_, once per fit
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_kbins(slot, call)


def _transform_kbins(slot: _Slot, call: _Call) raises:
    """The encode door's `_kbins_transform`: `kbins_transform_stage` (the
    codes, then the one-hot blocks), its output region straight into the
    caller's dst when the image has one and the output is large; under
    MEMBER_DST_ARENA in the caller's arena (lane pyout-w4h-L6: the door's
    layout, `prep_kbins_dst_arena`; no copy). The encode word is the caller's
    current one (`call.params` [1] when it passes the kind's words: the public
    door read `encode` per transform), else the state's. The one-hot widths
    are the caller's current n_bins_ under PREP_KBINS_WIDTHS_GIVEN (lane
    pyout-w4i-L6: the door read them per transform; all of them are summed
    and laid out as its program did), else the fitted edge counts less one."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    var onehot = slot[].words[1] != Float64(PREP_KBINS_ORDINAL)
    if call[].param_count >= PREP_KBINS_HEADER and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_KBINS):
            onehot = given_words[unsafe_offset=1] != Float64(PREP_KBINS_ORDINAL)
    var d = slot[].features
    var widths = List[Int]()
    var blocks = -1
    if onehot:
        if _kbins_given_widths(call, widths):
            blocks = len(widths)
            if blocks < d:
                # The door's block starts held one word per entry and its one-hot stage read d of them.
                raise Error("ValueError: mojolearn: n_bins_ holds " + String(blocks) + " entries; " + estimator
                            + " was fitted with " + String(d) + " features")
        else:
            widths = _kbins_widths(slot)
    var cols = d
    if onehot:
        cols = 0
        for j in range(len(widths)):  # driver-loop: over the fitted per-column bin counts
            cols += widths[j]
    _whole(call, estimator)
    _x_rows(call, estimator)
    _dst_rows(call, estimator)
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var n = _rows(call)
    var layout = prep_kbins_dst_arena(n, d, len(slot[].center), len(slot[].scale), onehot, cols, call[].route.flags,
        blocks)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0
    if given:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
    elif call[].dst.rows != n or call[].dst.cols != cols:
        raise Error("ValueError: the output buffer holds " + String(cols) + " values per row of X")
    if n * cols == 0:
        return
    var prog = EncProgram(slot[].words[7] != 0.0)
    var request = KBinsApply(n, d, 0, 1, len(slot[].center), 2, len(slot[].scale), Int(slot[].scalars[1]), onehot,
                             widths^)
    var result = kbins_transform_stage(prog, request, _region(call))
    var stays = _kept_by(call, prog, result, n * cols)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr()), Int(slot[].scale.unsafe_ptr())]
    var arena = _enc_run(call, prog, seconds, call[].dst.data, True, call[].dst.data if given else 0, Int(slot))
    if prog.out_words == 0 and not given and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(result), count=n * cols)
    _ = arena^
    _ = len(prog.consts_f)  # the program's own input words live past the run


def _inverse_kbins(slot: _Slot, call: _Call) raises:
    """The encode door's `_kbins_inverse`: codes (ordinal) or one-hot blocks
    back to the bin centers; rows naming no bin refused in the door's words
    (the first ten). Under MEMBER_DST_ARENA in the caller's arena (lane
    pyout-w4i-L6: the door's layout, `prep_kbins_inverse_dst_arena`; the
    centers stay there, no copy; the refusal reads the bad rows there). The
    encode word is the caller's current one (`call.params` [1] when it passes
    the kind's words: the public door read `encode` per call), else the
    state's. Under PREP_KBINS_WIDTHS_GIVEN the code bounds / one-hot widths
    and the output's columns are the caller's current n_bins_ entries (the
    door's `d = len(n_bins_)`), else the fitted edge counts less one."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var ordinal = slot[].words[1] == Float64(PREP_KBINS_ORDINAL)
    if call[].param_count >= PREP_KBINS_HEADER and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_KBINS):
            ordinal = given_words[unsafe_offset=1] == Float64(PREP_KBINS_ORDINAL)
    var widths = List[Int]()
    var d = slot[].features
    if _kbins_given_widths(call, widths):
        # The door's columns are the n_bins_ entries it read (lane pyout-w4i-L6); more than the fitted features
        # made its kernel read past `_edges`.
        if len(widths) > d:
            raise Error("ValueError: mojolearn: n_bins_ holds " + String(len(widths)) + " entries; " + estimator
                        + " was fitted with " + String(d) + " features")
        d = len(widths)
    else:
        widths = _kbins_widths(slot)
    var n = _rows(call)
    var cols = call[].x.cols
    var why = String("hold codes that name no bin")
    if ordinal:
        if cols != slot[].features:
            raise Error("ValueError: mojolearn: X has " + String(cols) + " features, " + estimator + " was fitted with "
                        + String(slot[].features))
    else:
        var total = 0
        for j in range(len(widths)):  # driver-loop: over the per-column bin counts (feature metadata)
            total += widths[j]
        if cols != total:
            raise Error("ValueError: mojolearn: X has " + String(cols) + " columns, expected " + String(total))
        why = "can not be inverted because they contain all zeros"
    var layout = prep_kbins_inverse_dst_arena(n, cols, d, len(slot[].center), ordinal, call[].route.flags)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0
    if given:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
    elif call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds " + String(d) + " values per row of X")
    if n == 0:
        return
    var prog = EncProgram(slot[].words[7] != 0.0)
    var request = KBinsInverse(n, cols, 0, ordinal, widths^, 1, len(slot[].center), Int(slot[].scalars[1]))
    var plan = kbins_inverse_stage(prog, request, _region(call))
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr())]
    var arena = _enc_run(call, prog, seconds, call[].dst.data, True, call[].dst.data if given else 0, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    # The words the run wrote: the caller's arena (MEMBER_DST_ARENA) or the member's own.
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data if given else Int(
        arena.unsafe_ptr()))
    var k = Int(words[unsafe_offset=plan.bad_count])
    if k > 0:
        var text = String("[")
        for i in range(min(k, 10)):  # driver-loop: over at most ten reported rows
            text += (", " if i > 0 else "") + String(Int(words[unsafe_offset=plan.bad_rows + i]))
        raise Error("ValueError: mojolearn: samples " + text + "] " + why)
    if prog.out_words == 0 and not given:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.centers), count=n * d)
    _ = arena^


def _spline_width(words: MutPointer[Float64, MutUntrackedOrigin], d: Int) -> Int:
    # n_features_out_ from the words: the given knots' rows, else n_knots.
    var nk = Int(words[unsafe_offset=12]) if Int(words[unsafe_offset=2]) == SPL_KNOTS_GIVEN else Int(words[unsafe_offset=3])
    return spline_features(d, nk, Int(words[unsafe_offset=1]), Int(words[unsafe_offset=4]) == SPL_PERIODIC, words[unsafe_offset=7] != 0.0)


def prep_spline_features(words: List[Float64], d: Int) -> Int:
    """`_spline_width` over a fit plan's kind words (lane pyout-w5-L6: the public adapter sizes the fused
    fit_transform's output from the same words the member fits with). Pure arithmetic."""
    var width = _spline_width(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), d)
    _ = len(words)  # the words live past the read above
    return width


def _spline_fit_request(w: MutPointer[Float64, MutUntrackedOrigin], n: Int, d: Int, weighted: Bool, positive: Int,
    apply: Bool) raises -> SplineFit:
    """The fit's typed request from the kind's words `w` (lane pyout-w5-L6: split out of `_fit_spline`, unchanged):
    the user's knots checked and packed column-major, the n_knots and periodic refusals, in the door's words and
    order. `positive`: the weights' positive count (read only with `weighted`)."""
    var k = Int(w[unsafe_offset=1])
    var kind = Int(w[unsafe_offset=2])
    var extrap = Int(w[unsafe_offset=4])
    var bias = w[unsafe_offset=7] != 0.0
    var fused = w[unsafe_offset=8] != 0.0
    var blocked = w[unsafe_offset=9] != 0.0
    var nk = Int(w[unsafe_offset=3])
    var cols = List[Float64]()
    if kind == SPL_KNOTS_GIVEN:
        # The user's knots (rows x columns, float32 words; columns -1: rows
        # of unequal lengths), checked and packed column-major as the door.
        nk = Int(w[unsafe_offset=12])
        var given_cols = Int(w[unsafe_offset=13])
        if nk < 2:
            raise Error("ValueError: mojolearn: Number of knots, knots.shape[0], must be >= 2.")
        if given_cols != d:
            raise Error("ValueError: mojolearn: knots.shape[1] == n_features is violated.")
        var table = w.unsafe_offset(PREP_SPLINE_HEADER)
        for c in range(d):  # driver-loop: over the knots columns (feature count)
            for i in range(1, nk):  # driver-loop: over one knots column
                if not (Float32(table[unsafe_offset=i * d + c]) > Float32(table[unsafe_offset=(i - 1) * d + c])):
                    raise Error("ValueError: mojolearn: knots must be sorted without duplicates.")
        cols = List[Float64](capacity=d * nk)
        for c in range(d):  # driver-loop: packs the user knots column-major (feature count)
            for i in range(nk):  # driver-loop: over one knots column
                cols.append(table[unsafe_offset=i * d + c])
    elif nk < 2:
        raise Error("ValueError: mojolearn: SplineTransformer needs n_knots >= 2")
    var periodic = extrap == SPL_PERIODIC
    if periodic and nk <= k:
        raise Error("ValueError: mojolearn: Periodic splines require degree < n_knots. Got n_knots=" + String(nk) + " and "
                    + "degree=" + String(k) + ".")
    return SplineFit(n, d, 0, k, nk, kind, cols^, extrap, bias, weighted, 1 if weighted else -1, positive, fused,
                     blocked, apply)


def prep_spline_fit_dst_arena(words: List[Float64], n: Int, d: Int, weighted: Bool, positive: Int,
    route_flags: Int) -> PrepDstArena:
    """The door's arena of SplineTransformer's FUSED fit_transform (its `_spline_fit(fuse=True)`, before lane
    pyout-w5-L6): the words `spline_fit_stage` lays out with the apply stage, built here from the kind's words exactly
    as the member builds them (`_spline_fit_request`), with `positive` of the n weights positive (n: the caller has
    not seen the weights; the member checks the arena's size against its own program and, when zero weights moved
    the layout, refuses and answers the real count in `call.value`, so the caller sizes again, as the door sized its
    arena after its weights check). An output in the image's output region: `words` 0, `out` 0 (the caller hands
    the door's output store). A refusal (the knots checks, the Int32 bound): `words` 0, `out` -1, and the member
    raises it in the door's words before it touches dst. Pure arithmetic over a program build, no run."""
    try:
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
        var prog = EncProgram(w[10] != 0.0)
        var plan = spline_fit_stage(prog, _spline_fit_request(w, n, d, weighted, positive, True),
                                    (route_flags & PREP_ROUTE_OUT) != 0)
        prog.check_bound()
        _ = len(words)  # the words live past the reads above
        if plan.applied == OUT_MARK:
            return PrepDstArena(0, 0)
        return PrepDstArena(_enc_arena_words(prog, route_flags), plan.applied)
    except:
        return PrepDstArena(0, -1)


def _fit_spline(slot: _Slot, call: _Call) raises:
    """The encode door's `_spline_fit`: the weights check, the knots program
    (col_stats, the given / quantile / uniform base knots, spline_knots) and,
    on the image's fused route, the spline_apply of X in the same program
    (the door's fused fit_transform); the missing-value refusal, in the
    door's words and order. Lane pyout-w5-L6: the fused fit_transform runs in
    the caller's arena under MEMBER_DST_ARENA (`prep_spline_fit_dst_arena`,
    the door's storage, taken with the door's `xprep_take`): no copy. An arena
    of another size is refused before the run; with weights, `call.value`
    then answers their positive count (zero weights move the layout)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(estimator, call[].fit_output)
    var n = _rows(call)
    var d = call[].x.cols
    if n < 2:
        raise Error("ValueError: Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", "
                    + String(d) + ")) while a minimum of 2 is required by SplineTransformer.")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var k = Int(w[unsafe_offset=1])
    var fused = w[unsafe_offset=8] != 0.0
    var blocked = w[unsafe_offset=9] != 0.0
    # The positive count a refused caller arena answered (below) on this unfitted state, for the same weights: the
    # caller's second FIT in the arena sized at that count does not run the weights program again (the door ran it
    # once per fit; audit A6). Marker: scalars [-1, positive, the weights' address].
    var known = -1
    if (not slot[].fitted and len(slot[].scalars) == 3 and slot[].scalars[0] == -1.0
            and call[].weights.rows > 0 and slot[].scalars[2] == Float64(call[].weights.data)
            and (call[].flags & MEMBER_DST_ARENA) != 0):
        known = Int(slot[].scalars[1])
    if not slot[].fitted:
        slot[].scalars = List[Float64]()
    var weights = _weights_check(call, n, estimator, blocked, w[unsafe_offset=10] != 0.0, known)
    # The door fuses fit_transform only on the image's fused route and
    # without extrapolation='error' (whose limits the transform checks).
    var apply = call[].fit_output == MEMBER_OP_TRANSFORM and fused and w[unsafe_offset=5] == 0.0
    var request = _spline_fit_request(w, n, d, weights.given, weights.positive, apply)
    var nk = request.knots
    var features = spline_features(d, nk, k, request.extrapolation == SPL_PERIODIC, request.bias)
    var wd = nk + 2 * k
    var in_arena = False
    if apply:
        # MEMBER_DST_ARENA: the caller's arena of the door's layout (`prep_spline_fit_dst_arena`; the output stays
        # there at the program's `applied` words), else the n x features output (or, in the image's output region,
        # the door's output store).
        _dst_rows(call, estimator)
        in_arena = (call[].flags & MEMBER_DST_ARENA) != 0
        if not in_arena and (call[].dst.rows != n or call[].dst.cols != features):
            raise Error("ValueError: the output buffer holds " + String(features) + " values per row of X")
    var prog = EncProgram(w[unsafe_offset=10] != 0.0)
    var plan = spline_fit_stage(prog, request, _region(call))
    var stays = apply and _kept_by(call, prog, plan.applied, n * features)
    var at = 0
    if in_arena:
        prog.check_bound()
        var words = _enc_arena_words(prog, call[].route.flags)
        if plan.applied == OUT_MARK or call[].dst.rows != 1 or call[].dst.cols != words:
            # A weight vector with zeros moves the layout (uniform knots gather the positive-weight rows first):
            # the caller sized the arena before the weights were checked; the real count goes back so the caller
            # sizes it again (the door sized its arena after its weights check). Nothing was written to dst.
            if weights.given:
                call[].value = Float64(weights.positive)
                if not slot[].fitted:
                    slot[].scalars = [-1.0, Float64(weights.positive), Float64(call[].weights.data)]
            raise Error("ValueError: the caller's arena holds the program's " + String(words) + " host words")
        at = call[].dst.data
    var seconds: List[Int] = [weights.address]
    var arena = _enc_run(call, prog, seconds, call[].dst.data if apply and not in_arena else 0, True, at)
    _ = weights^  # the fold's weights live past the run
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var ap = Int(arena.unsafe_ptr()) if at == 0 else at
    if w[unsafe_offset=6] != 0.0:
        _spline_no_nan_at(ap, plan.stats, d, n)
    slot[].clear()
    slot[].center = List[Float32](length=d * wd, fill=Float32(0))
    if d * wd > 0:
        unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=_F32P(unsafe_from_address=ap).unsafe_offset(plan.knots), count=d * wd)
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(nk), Float64(k), Float64(features)]
    slot[].fitted = True
    if apply:
        # In the caller's arena the applied block is already where the caller takes it.
        if not in_arena and not stays and prog.out_words == 0 and n * features > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
                src=_F32P(unsafe_from_address=ap).unsafe_offset(plan.applied), count=n * features)
        _ = arena^
        return
    _ = arena^
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_spline(slot, call)


def _spline_no_nan_at(address: Int, stats: Int, d: Int, n: Int) raises:
    # The door's `_no_nan`: handle_missing='error' refuses a column with a NaN; over the arena at `address` (the
    # member's own, or the caller's under MEMBER_DST_ARENA; lane pyout-w5-L6: was `_spline_no_nan(arena, ...)`).
    var ap = _F32P(unsafe_from_address=address)
    for j in range(d):  # driver-loop: over the per-column non-NaN counts (feature metadata)
        if Int(ap[unsafe_offset=stats + j]) != n:
            raise Error("ValueError: mojolearn: Input X contains NaN values and `SplineTransformer` is configured to "
                        + "error in this case (handle_missing='error'). To avoid this error, set "
                        + "handle_missing='zeros' to encode missing values as splines with value 0 or ensure "
                        + "no missing values in X.")


def _csr_answer(call: _Call) -> Bool:
    """This TRANSFORM answers its sparse_output=True CSR matrix into the core's result list (core/member_host_door.mojo
    `member_host_csr_asked`), and has no dst. Two compares a transform of the classes that have one."""
    return call[].result_sink != 0 and not call[].dst.given()


def _csr_answer_empty(call: _Call, rows: Int, cols: Int, dtype: Int) raises:
    """The CSR answer of a transform with no entry: a program would have nothing to write."""
    var starts = List[Int32](length=rows + 1, fill=Int32(0))
    sparse_csr_result(call[].result_sink, rows, cols, Int(starts.unsafe_ptr()), 0, 0, dtype)
    _ = len(starts)  # read through its address above


def _csr_answer_stays(call: _Call, mut prog: EncProgram, plan: CsrSelectPlan, rows: Int, most: Int) raises:
    """A composition's step whose next one reads a CSR on the device (MEMBER_DEVICE_DST_CSR): the three arrays, `most` the
    bound `csr_answer_stage` was given, stay in slots and none of them comes home. Three compares for any other answer."""
    if not csr_slots_asked(call[].dst):
        return
    var ids = csr_slots_made(call[].route, call[].dst, rows, most)
    prog.keep_in_slot(plan.indptr, rows + 1, ids[0])
    prog.keep_in_slot(plan.indices, max(most, 1), ids[1])
    prog.keep_in_slot(plan.data, max(most, 1), ids[2])


def _csr_answer_take(call: _Call, base: Int, plan: CsrSelectPlan, rows: Int, cols: Int, dtype: Int) raises:
    """The CSR answer a program's `csr_answer_stage` left in the member's own arena at `base`, or in slots
    (`_csr_answer_stays`)."""
    if csr_slots_asked(call[].dst):
        csr_slots_counted(call[].route, call[].dst, rows)
        return
    sparse_csr_result(call[].result_sink, rows, cols, base + plan.indptr * 4, base + plan.indices * 4,
                      base + plan.data * 4, dtype)


def _transform_spline(slot: _Slot, call: _Call) raises:
    """The encode door's `_spline_transform`: spline_apply over the fitted
    knots (the column statistics staged when a refusal reads them), the
    refusals in its words, the C-order block into the caller's dst (its
    output region when the image has one and the block is large). Lane
    pyout-w4i-L6: the extrapolation, handle_missing, include_bias and route
    words are the caller's current ones (`call.params` when it passes the
    kind's words: the public door read them per transform), else the
    state's; under PREP_SPLINE_LIMITS_GIVEN the knot limits are the caller's
    `_lo` / `_hi`; under MEMBER_DST_F_ORDER the door's transpose stage writes
    the output column-major; under MEMBER_DST_ARENA the run is in the
    caller's arena (the door's layout, `prep_spline_dst_arena`; no copy);
    under `_csr_answer` the dense block stays with the program and its
    entries that are not zero are the answer (`csr_answer_stage`)."""
    var estimator = _name(slot)
    var csr = _csr_answer(call)
    var features = Int(slot[].scalars[3]) if slot[].fitted else 0
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    if not csr:
        _dst_rows(call, estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var n = _rows(call)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var limits = w  # a placeholder (a pointer cannot be built from a literal 0); read only when `limits_given`
    var limits_given = False
    if call[].param_count >= PREP_SPLINE_HEADER and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_SPLINE):
            w = given_words
            if (call[].flags & PREP_SPLINE_LIMITS_GIVEN) != 0:
                if call[].param_count != PREP_SPLINE_HEADER + 2 * d:
                    raise Error("mojolearn: internal error (please report it): PREP_SPLINE_LIMITS_GIVEN takes the kind's words and 2 d knot limits")
                limits = given_words.unsafe_offset(PREP_SPLINE_HEADER)
                limits_given = True
    var nk = Int(slot[].scalars[1])
    var k = Int(slot[].scalars[2])
    var extrap_error = w[unsafe_offset=5] != 0.0
    var missing_error = w[unsafe_offset=6] != 0.0
    var check = extrap_error or missing_error
    var fortran = (call[].flags & MEMBER_DST_F_ORDER) != 0 and not csr
    var work_on = w[unsafe_offset=10] != 0.0
    var layout = prep_spline_dst_arena(n, d, len(slot[].center), features, check, w[unsafe_offset=8] != 0.0 or w[unsafe_offset=9] != 0.0,
        work_on, fortran, call[].route.flags)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0 and not csr
    if given:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
    elif not csr and (call[].dst.rows != n or call[].dst.cols != features):
        raise Error("ValueError: the output buffer holds " + String(features) + " values per row of X")
    if n * features == 0:
        if csr:
            _csr_answer_empty(call, n, features, MEMBER_F32)
        return
    var prog = EncProgram(work_on)
    if csr:
        csr_answer_hold(prog, n * features)
    var request = SplineApply(n, d, 0, 1, len(slot[].center), nk, k, Int(w[unsafe_offset=4]), features, w[unsafe_offset=7] != 0.0, fortran,
                              check, check and w[unsafe_offset=8] != 0.0, check and w[unsafe_offset=9] != 0.0)
    var plan = spline_transform_stage(prog, request, _region(call))
    var stays = not csr and _kept_by(call, prog, plan.transposed if fortran else plan.applied, n * features)
    var kept = CsrSelectPlan(0, 0, 0)
    if csr:
        # (a value has degree + 1 splines at most, whatever the extrapolation: x_prep/spline.mojo `spline_apply_unit`)
        var most = min(n * features, n * d * (k + 1))
        kept = csr_answer_stage(prog, plan.applied, n, features, most, True)
        _csr_answer_stays(call, prog, kept, n, most)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr())]
    var arena = _enc_run(call, prog, seconds, call[].dst.data, True, call[].dst.data if given else 0, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    # The words the run wrote: the caller's arena (MEMBER_DST_ARENA) or the member's own.
    var ap = _F32P(unsafe_from_address=call[].dst.data if given else Int(arena.unsafe_ptr()))
    if missing_error:
        for j in range(d):  # driver-loop: over the per-column non-NaN counts (feature metadata)
            if Int(ap[unsafe_offset=plan.stats + j]) != n:
                raise Error("ValueError: mojolearn: Input X contains NaN values and `SplineTransformer` is configured to "
                            + "error in this case (handle_missing='error'). To avoid this error, set "
                            + "handle_missing='zeros' to encode missing values as splines with value 0 or ensure "
                            + "no missing values in X.")
    if extrap_error:
        var wd = nk + 2 * k
        for j in range(d):  # driver-loop: over the per-column knot limits (feature metadata)
            var low = limits[unsafe_offset=j] if limits_given else Float64(slot[].center[j * wd + k])
            var high = limits[unsafe_offset=d + j] if limits_given else Float64(slot[].center[j * wd + k + nk - 1])
            if Float64(ap[unsafe_offset=plan.stats + 3 * d + j]) < low or Float64(ap[unsafe_offset=plan.stats + 4 * d + j]) > high:
                raise Error("ValueError: mojolearn: X contains values beyond the limits of the knots")
    if csr:
        _csr_answer_take(call, Int(arena.unsafe_ptr()), kept, n, features, MEMBER_F32)
    elif prog.out_words == 0 and not given and not stays:
        var at = plan.transposed if fortran else plan.applied
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(at), count=n * features)
    _ = arena^


def _index_words(values: List[Float32]) -> List[Int]:
    var out = List[Int](capacity=len(values))
    for i in range(len(values)):  # driver-loop: over fitted column indices (feature metadata)
        out.append(Int(values[i]))
    return out^


def _fit_missing(slot: _Slot, call: _Call) raises:
    """MissingIndicator.fit (lane w550-a1; scikit-learn's `_get_missing_features_info`): each column's non-missing
    count from one program (`missing_counts_stage`), then features_ (ANCHOR): the columns with a missing value
    (features='missing-only') or every column ('all'). Keeps no statistic and no kept column."""
    _fit_begin(slot, call)
    var n = _rows(call)
    var d = call[].x.cols
    var every = slot[].words[10] == Float64(PREP_MISSING_ALL)
    var prog = EncProgram(slot[].words[9] != 0.0)
    var plan = missing_counts_stage(prog, n, d, 0, slot[].words[2] != 0.0, slot[].words[3], slot[].words[5] != 0.0)
    var arena = _enc_run(call, prog, 0, 0)
    var ap = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    slot[].clear()
    for j in range(d):  # driver-loop: over the per-column non-missing counts (feature metadata)
        if every or Int(ap[unsafe_offset=plan.stats + j]) < n:
            slot[].anchor.append(Float32(j))
    _ = arena^
    _ = len(prog.consts_f)  # the program's own input words live past the run
    slot[].features = d
    slot[].scalars = [Float64(d), 0.0]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_missing(slot, call)


def _transform_missing(slot: _Slot, call: _Call) raises:
    """MissingIndicator.transform (lane w550-a1; scikit-learn's): the (n, len(features_)) indicator of the fitted
    columns (`missing_indicator_stage`, its output the caller's dst or the image's output region: no copy). With
    features='missing-only' and error_on_new, a column outside features_ that has a missing value in X is refused in
    scikit-learn's words; the column counts are then computed in the same program (only when features_ leaves a
    column out). Under `_csr_answer` (sparse=True) the indicator stays with the program and its ones are the answer
    (`csr_answer_stage`)."""
    var estimator = _name(slot)
    var csr = _csr_answer(call)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    if not csr:
        _dst_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
                    + " is expecting " + String(d) + " features as input.")
    var m = len(slot[].anchor)
    if not csr and (call[].dst.rows != n or call[].dst.cols != m):
        raise Error("ValueError: the output buffer holds " + String(m) + " values per row of X")
    var counts = (slot[].words[10] == Float64(PREP_MISSING_ONLY) and slot[].words[11] != 0.0 and m < d)
    if n * m == 0 and not counts:
        if csr:
            _csr_answer_empty(call, n, m, MEMBER_F32)
        return
    var prog = EncProgram(slot[].words[9] != 0.0)
    var region = _region(call)
    if csr and n * m > 0:
        csr_answer_hold(prog, n * m)
    var plan = missing_indicator_stage(prog, n, d, 0, slot[].words[2] != 0.0, slot[].words[3],
        _index_words(slot[].anchor), counts, slot[].words[5] != 0.0, region)
    var ones = CsrSelectPlan(0, 0, 0)
    if csr and n * m > 0:
        ones = csr_answer_stage(prog, plan.out, n, m, n * m, True)
        _csr_answer_stays(call, prog, ones, n, n * m)
    var stays = not csr and n * m > 0 and _kept_by(call, prog, plan.out, n * m)
    var arena = _enc_run(call, prog, List[Int](), call[].dst.data, True)  # no fitted block among the inputs
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if counts:
        # scikit-learn: np.setdiff1d(features, self.features_), the columns with a missing value now and none in fit
        var ap = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
        var fitted = List[Bool](length=d, fill=False)
        for i in range(m):  # driver-loop: over the fitted indicator columns (feature metadata)
            fitted[Int(slot[].anchor[i])] = True
        var new_cols = String("")
        for j in range(d):  # driver-loop: over the per-column non-missing counts (feature metadata)
            if not fitted[j] and Int(ap[unsafe_offset=plan.stats + j]) < n:
                new_cols += (String(" ") if new_cols.byte_length() > 0 else String("")) + String(j)
        if new_cols.byte_length() > 0:
            raise Error("ValueError: The features [" + new_cols + "] have missing values in transform but have no "
                        + "missing values in fit.")
    if csr:
        if n * m > 0:
            _csr_answer_take(call, Int(arena.unsafe_ptr()), ones, n, m, MEMBER_F32)
        else:
            _csr_answer_empty(call, n, m, MEMBER_F32)
    elif prog.out_words == 0 and n * m > 0 and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.out), count=n * m)
    _ = arena^


def _fit_imputer(slot: _Slot, call: _Call) raises:
    """The door's `_imputer_fit` over the caller's X: `imputer_fit_stage`,
    then the kept and indicator columns from the per-column counts."""
    if _missing_kind(slot):
        _fit_missing(slot, call)  # lane w550-a1: MissingIndicator, kind 7's thirteen-word form
        return
    _fit_begin(slot, call)
    var n = _rows(call)
    var d = call[].x.cols
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var strategy = Int(w[unsafe_offset=1])
    var konst = strategy == IMP_CONSTANT
    var keep_empty = w[unsafe_offset=7] != 0.0
    var indicators = w[unsafe_offset=8] != 0.0
    var prog = EncProgram(w[unsafe_offset=9] != 0.0)
    var request = ImputerFit(n, d, 0, w[unsafe_offset=2] != 0.0, w[unsafe_offset=3], strategy, w[unsafe_offset=4] != 0.0, w[unsafe_offset=5] != 0.0, w[unsafe_offset=6], keep_empty)
    var plan = imputer_fit_stage(prog, request)
    var arena = _enc_run(call, prog, 0, 0)
    var ap = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    var any_empty = False
    for j in range(d):  # driver-loop: over the per-column non-missing counts (feature metadata)
        any_empty = any_empty or Int(ap[unsafe_offset=plan.stats + j]) == 0
    slot[].clear()
    var shared = not (konst or any_empty)
    if shared:
        slot[].center = _take(arena, plan.source, d)
        slot[].scale = slot[].center.copy()
    else:
        slot[].center = _take(arena, plan.statistics, d)
        slot[].scale = _take(arena, plan.fill, d)
    for j in range(d):  # driver-loop: over the kept columns (feature metadata)
        if keep_empty or Int(ap[unsafe_offset=plan.stats + j]) != 0:
            slot[].extra.append(Float32(j))
    if indicators:
        for j in range(d):  # driver-loop: over the indicator columns (feature metadata)
            if Int(ap[unsafe_offset=plan.stats + j]) < n:
                slot[].anchor.append(Float32(j))
    _ = arena^
    _ = len(prog.consts_f)  # the program's own input words live past the run
    slot[].features = d
    slot[].scalars = [Float64(d), 1.0 if shared else 0.0]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_imputer(slot, call)


def _transform_imputer(slot: _Slot, call: _Call) raises:
    """The door's `_imputer_transform`: `imputer_transform_stage` (the filled
    kept columns, then the indicator columns), its output region straight
    into the caller's dst when the image has one and the output is large; under
    MEMBER_DST_ARENA in the caller's arena (lane pyout-w4g-L6: the door's layout,
    `prep_imputer_dst_arena`; no copy). The missing_values words are the
    caller's current ones (`call.params` [2], [3] when it passes the kind's
    words: the public door read `missing_values` per transform), else the
    state's."""
    if _missing_kind(slot):
        _transform_missing(slot, call)  # lane w550-a1: MissingIndicator, kind 7's thirteen-word form
        return
    var estimator = _name(slot)
    var kept = len(slot[].extra)
    var indicators = len(slot[].anchor)
    var cols = kept + indicators
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    _dst_rows(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var mark = slot[].words[2] != 0.0
    var missing = slot[].words[3]
    if call[].param_count == PREP_IMPUTER_PARAM_COUNT and call[].params != 0:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_IMPUTER):
            mark = given_words[unsafe_offset=2] != 0.0
            missing = given_words[unsafe_offset=3]
    var layout = prep_imputer_dst_arena(n, d, mark, len(slot[].scale), kept, indicators, call[].route.flags)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0 and layout.words > 0
    if given:
        if call[].dst.rows != 1 or call[].dst.cols != layout.words:
            raise Error("ValueError: the caller's arena holds the program's " + String(layout.words) + " host words")
    elif call[].dst.rows != n or call[].dst.cols != cols:
        raise Error("ValueError: the output buffer holds " + String(cols) + " values per row of X")
    if n * cols == 0:
        return
    var prog = EncProgram(slot[].words[9] != 0.0)
    var request = ImputerApply(n, d, 0, mark, missing, 1, len(slot[].scale),
        _index_words(slot[].extra), _index_words(slot[].anchor))
    var region = _region(call)
    var out = imputer_transform_stage(prog, request, region)
    var stays = _kept_by(call, prog, out, n * cols)
    var seconds: List[Int] = [Int(slot[].scale.unsafe_ptr())]
    var arena = _enc_run(call, prog, seconds, call[].dst.data, True, call[].dst.data if given else 0, Int(slot))
    if prog.out_words == 0 and not given and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=n * cols)
    _ = arena^
    _ = len(prog.consts_f)  # the program's own input words live past the run


#: x_prep op ids the imputer's inverse runs (x_prep/units.mojo): gather_cols, where_code (lane w520-s5)
comptime _OP_GATHER_COLS = 61
comptime _OP_WHERE_CODE = 79
#: missing_values as NaN: the one quiet NaN word (x_prep/common.mojo `canonical_nan`'s bits)
comptime _NAN_BITS = UInt32(0x7FC00000)


def _inverse_imputer(slot: _Slot, call: _Call) raises:
    """SimpleImputer.inverse_transform (lane w520-s5; scikit-learn's): only with add_indicator=True, X being transform's
    output (the filled kept features, then the indicator columns); each fitted feature is back in its place, holding
    missing_values where its indicator column says missing. Three x_prep stages, copies and one select (no arithmetic,
    so the same words on every column): the d source columns gathered from X (each kept feature its column), the d
    indicator columns gathered from X (each feature with an indicator its column), then `where_code_unit`:
    missing_values where a feature's indicator is 1, else the source (a feature with no indicator column is never
    replaced: its code word is -1). scikit-learn's loop gives an imputed column to the next feature not all missing
    in X's mask; this gives it to the next KEPT feature, the same columns for any X transform returned (a feature
    dropped at fit was all missing, so it has an indicator and holds missing_values where it says 1).
    CARE: once per call: 3 d index words on the host (feature metadata, outside the element loops), one program run."""
    var estimator = _name(slot)
    if _missing_kind(slot):
        member_unsupported(estimator, MEMBER_OP_INVERSE_TRANSFORM)  # lane w550-a1: MissingIndicator has no inverse
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    if slot[].words[8] == 0.0:
        raise Error("ValueError: 'inverse_transform' works only when 'SimpleImputer' is instantiated with "
                    + "'add_indicator=True'. Got 'add_indicator=False' instead.")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var n = _rows(call)
    var d = slot[].features
    var kept = len(slot[].extra)
    var indicators = len(slot[].anchor)
    var w = kept + indicators
    if call[].x.cols != w:
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + estimator
                    + ".inverse_transform expects " + String(w) + " (the filled features and the indicator columns)")
    if call[].dst.rows != n or call[].dst.cols != d:
        raise Error("ValueError: the output buffer holds one value per fitted feature of each row")
    if n * d == 0:
        return
    # missing_values: NaN unless the state marks a number (word 2), then word 3
    var missing = Float32(slot[].words[3])
    if slot[].words[2] == 0.0:
        missing = bitcast[DType.float32](_NAN_BITS)
    var source = List[Float32](length=d, fill=Float32(0))
    var codes = List[Float32](length=d, fill=Float32(0))
    var marks = List[Float32](length=d, fill=Float32(-1))
    for i in range(kept):  # driver-loop: over the kept features (feature metadata, once per call)
        source[Int(slot[].extra[i])] = Float32(i)
    for i in range(indicators):  # driver-loop: over the indicator features (feature metadata, once per call)
        codes[Int(slot[].anchor[i])] = Float32(kept + i)
        marks[Int(slot[].anchor[i])] = Float32(1)
    var value: List[Float32] = [missing]
    var ks = n * w
    var kc = ks + d
    var src = kc + d
    var cod = src + n * d
    var mk = cod + n * d
    var val = mk + d
    var out = val + 1
    var host = out + n * d
    if host > 2147483647:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    var program = List[Int32]()
    _stage(program, _OP_GATHER_COLS, n * d, 0, n, w, ks, d, src)
    _stage(program, _OP_GATHER_COLS, n * d, 0, n, w, kc, d, cod)
    _stage(program, _OP_WHERE_CODE, n * d, cod, n, d, mk, val, src, out)
    var inputs = List[XprepRunInput](capacity=5)
    var held = PrepXHeld()
    inputs.append(_x_input(call, n * w, held))
    inputs.append(XprepRunInput(ks, d, Int(source.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(kc, d, Int(codes.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(mk, d, Int(marks.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    inputs.append(XprepRunInput(val, 1, Int(value.unsafe_ptr()), -1, False, 0, False, 0, 0, 0))
    var arena = HostZeroArena(max(host, 1))
    _execute(call, arena, host, 0, 0, 0, program, inputs)
    _ = held^  # the fold words X's record addresses live past the run
    _ = len(source)  # read by the run through their addresses
    _ = len(codes)
    _ = len(marks)
    _ = len(value)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
        src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(out), count=n * d)
    _ = arena^


# ---------------------------------------------------------------- the category encoders
# The encode door's category fits (bindings/prep_encode_native_door.mojo
# `_ordinal_fit`, `_onehot_fit`), every form (lane mf-enc6): categories
# 'auto' or given, with or without the infrequent grouping, every drop and
# handle_unknown. FIT runs the door's category program on the route the
# admit read (CAT_FIT_UNIQUE; CAT_FIT_SCAN on the fast image with unique
# scans; the packed CAT_FIT_PACK_* first on the fast image built with
# x_prep_cls2_cat, the scan when its region did not hold the values; the C08
# program for a fit_transform where the image has it), or checks the given
# lists (`cat_given_column`, the unknown codes program under 'error'), then
# the door's infrequent program (`cat_infrequent_stage`), its code checks
# (`ordinal_cards_clash`) and its drops (`onehot_drop_index`): the typed
# bodies the door runs, so the two routes hold the same words. The slot
# keeps the (d, kmax) block in `center`, the sizes in `scale`, the NaN slots
# in `extra` (float32 words, the words the door's programs read), [d, kmax]
# in `scalars`, the grouping in `groups` / `infrequent` (export words
# `groups_words` / `inf_words`), OneHotEncoder's `_drop_after` in `anchor`
# and drop_idx_ in `drop_idx`. The state OWNS them (copied from the fit's
# arena): MEMBER_BORROWS_FIT clear.
def _enc_tail(kind: Int) -> Int:
    if kind == PREP_KIND_TARGET:
        return PREP_ENC_TAIL_TARGET
    return PREP_ENC_TAIL_ORDINAL if kind == PREP_KIND_ORDINAL else PREP_ENC_TAIL_ONEHOT


def _enc_sections(source: MutPointer[Float64, MutUntrackedOrigin], count: Int, tail: Int) -> Int:
    """The word count of an encoder member's parameter words (the fixed
    header, then each given category list `[k, k words]` or `[-(k + 1), k
    entries]`, then the given drop entries, an entry `[how it was written,
    value, t, t codepoints]`: the module note); -1 when the sections do not
    fit `count`."""
    var at = tail + PREP_ENC_TAIL_WORDS
    for _ in range(max(Int(source[unsafe_offset=tail + 4]), 0)):  # driver-loop: over the given category lists (feature metadata)
        if at >= count:
            return -1
        if source[unsafe_offset=at] >= 0.0:
            at += 1 + Int(source[unsafe_offset=at])
            continue
        at = _enc_entries_end(source, count, at + 1, -Int(source[unsafe_offset=at]) - 1)
        if at < 0:
            return -1
    return _enc_entries_end(source, count, at, max(Int(source[unsafe_offset=tail + 5]), 0))


def _enc_entries_end(source: MutPointer[Float64, MutUntrackedOrigin], count: Int, first: Int, entries: Int) -> Int:
    """The word after the `entries` entries that start at `first`; -1 when they do not fit `count` words."""
    var at = first
    for _ in range(entries):  # driver-loop: over the given entries (feature metadata)
        if at + 2 >= count or source[unsafe_offset=at + 2] < 0.0:
            return -1
        at += 3 + Int(source[unsafe_offset=at + 2])
    return at


def _entry_text(w: MutPointer[Float64, MutUntrackedOrigin], at: Int) -> String:
    """The str() of the value of the entry at `at`, from its codepoints."""
    var text = String("")
    for c in range(Int(w[unsafe_offset=at + 2])):  # driver-loop: over one given value's str() codepoints
        text += chr(Int(w[unsafe_offset=at + 3 + c]))
    return text^


def _given_lists(slot: _Slot) -> List[GivenColumn]:
    # The given category lists (the admit's UNPACK of `categories`): float32 words and, for a list with a text in it,
    # how each value was written.
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var tail = _enc_tail(slot[].kind())
    var at = tail + PREP_ENC_TAIL_WORDS
    var lists = List[GivenColumn]()
    for _ in range(max(Int(w[unsafe_offset=tail + 4]), 0)):  # driver-loop: over the given category lists (feature metadata)
        var column = GivenColumn()
        column.named = w[unsafe_offset=at] < 0.0
        var k = -Int(w[unsafe_offset=at]) - 1 if column.named else Int(w[unsafe_offset=at])
        at += 1
        for _ in range(k):  # driver-loop: over one given category list
            if not column.named:
                column.values.append(Float32(w[unsafe_offset=at]))
                at += 1
                continue
            var how = Int(w[unsafe_offset=at])
            column.flags.append(how)
            column.values.append(_f32_nan() if how == ENC_GIVEN_MISSING else Float32(w[unsafe_offset=at + 1]))
            column.texts.append(_entry_text(w, at))
            at += 3 + Int(w[unsafe_offset=at + 2])
        lists.append(column^)
    return lists^


def _f32_nan() -> Float32:
    return bitcast[DType.float32](_NAN_BITS)


struct _DropGiven(Movable):
    # The given drop entries (the admit's UNPACK of `drop`).
    var nan: List[Bool]
    var values: List[Float32]
    var texts: List[String]
    var flags: List[Int]  # ENC_GIVEN_*: how each was written

    def __init__(out self):
        self.nan = List[Bool]()
        self.values = List[Float32]()
        self.texts = List[String]()
        self.flags = List[Int]()


def _drop_given(slot: _Slot) -> _DropGiven:
    var given = _DropGiven()
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var tail = _enc_tail(slot[].kind())
    var at = tail + PREP_ENC_TAIL_WORDS
    for _ in range(max(Int(w[unsafe_offset=tail + 4]), 0)):  # driver-loop: over the given category lists (feature metadata)
        if w[unsafe_offset=at] >= 0.0:
            at += 1 + Int(w[unsafe_offset=at])
        else:
            at = _enc_entries_end(w, len(slot[].words), at + 1, -Int(w[unsafe_offset=at]) - 1)
    for _ in range(max(Int(w[unsafe_offset=tail + 5]), 0)):  # driver-loop: over the given drop entries (feature metadata)
        given.flags.append(Int(w[unsafe_offset=at]))
        given.nan.append(Int(w[unsafe_offset=at]) == ENC_GIVEN_MISSING)
        given.values.append(Float32(w[unsafe_offset=at + 1]))
        given.texts.append(_entry_text(w, at))
        at += 3 + Int(w[unsafe_offset=at + 2])
    return given^


def _drop_of_texts(slot: _Slot, mut given: _DropGiven) raises -> List[Bool]:
    """The given drop values against the fitted columns (lane w938): in a column of texts the place of the value's text
    among its categories (none: ENC_TEXT_UNKNOWN, no category's number); in a column of numbers a text that is no number
    is refused in float()'s words. Which columns hold texts, for the refusal. Once per fit with a given drop."""
    var texts = List[Bool](length=len(given.values), fill=False)
    for j in range(len(given.values)):  # driver-loop: over the given drop entries (feature metadata)
        if j < len(slot[].texts) and slot[].texts[j].text:
            texts[j] = True
            if given.flags[j] == ENC_GIVEN_NUMBER:
                given.values[j] = ENC_TEXT_UNKNOWN  # a number is no text's category
            elif given.flags[j] != ENC_GIVEN_MISSING:
                given.values[j] = enc_text_code(slot[].texts[j], given.texts[j])
        elif given.flags[j] == ENC_GIVEN_TEXT:
            raise Error("ValueError: could not convert string to float: '" + given.texts[j] + "'")
    return texts^


def _lists_words(lists: List[List[Int]]) -> List[Float32]:
    # Per-column lists as export words: `[k, k words]` per column.
    var words = List[Float32]()
    for j in range(len(lists)):  # driver-loop: over the per-column lists (feature metadata)
        words.append(Float32(len(lists[j])))
        for i in range(len(lists[j])):  # driver-loop: over one column's list
            words.append(Float32(lists[j][i]))
    return words^


def _exact_mul(a: Int, b: Int) -> Int:
    """`a * b` of two nonnegative fitted words as an import compares it with a block's length: the exact
    product, or -1 (which no length equals) for a negative factor or a product past Int (lane R3-SAVE: a
    hand-edited `_stride` / `_nk` / `_k` / `_cmax` / `_T` whose product wrapped could equal a short block's
    length and admit words the transform then indexes past)."""
    if a < 0 or b < 0:
        return -1
    if a == 0 or b == 0:
        return 0
    if a > 9223372036854775807 // b:
        return -1
    return a * b


def _whole_in(words: List[Float32], low: Int, high: Int) -> Bool:
    """Every float32 index word of an imported block is a whole number in [low, high) (lane w696c: an index a transform
    reads through with no bound of its own; a NaN fails the first compare). Once per import, over feature metadata."""
    for i in range(len(words)):  # driver-loop: over a fitted block's index words (feature metadata, once per import)
        var v = words[i]
        if not (v >= Float32(low) and v < Float32(high)) or Float32(Int(v)) != v:
            return False
    return True


def _ints_in(words: List[Float32], count: Int, low: Int, high: Int) -> Bool:
    """`_whole_in` for the first `count` int32 words a block keeps in float32 slots (fewer when it holds fewer)."""
    var ints = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(min(count, len(words))):  # driver-loop: over a fitted block's index words (once per import)
        var v = Int(ints[unsafe_offset=i])
        if v < low or v >= high:
            return False
    _ = len(words)  # read through `ints` above
    return True


def _words_lists(words: List[Float32], d: Int, mut lists: List[List[Int]]) -> Bool:
    """The inverse of `_lists_words` for d columns; False when the words are
    not d whole lists."""
    lists = List[List[Int]]()
    var at = 0
    for _ in range(d):  # driver-loop: over the per-column lists (feature metadata)
        if at >= len(words) or not (words[at] >= 0 and words[at] <= Float32(len(words))):  # (a NaN or an infinity too)
            return False
        var k = Int(words[at])
        if at + 1 + k > len(words):
            return False
        var column = List[Int](capacity=k)
        for i in range(k):  # driver-loop: over one column's list
            column.append(Int(words[at + 1 + i]))
        lists.append(column^)
        at += 1 + k
    return at == len(words)


def _cat_fit(slot: _Slot, call: _Call, capture: Bool, mut arena: Optional[HostZeroArena],
    mut base: Int) raises -> CatFitPlan:
    """The category program over the caller's X (owner 0) on the admit's
    route (the door's `_auto_fit` / `_cat_fit`), its host words left in
    `arena`; a packed route whose region did not hold the values runs the
    sort with a run scan, as the door. `base`: the address of the words the
    program left (the member's arena, or under MEMBER_DST_ARENA the caller's,
    lane pyout-w5-L6: the C08 fit of a public fit_transform, whose (n, d)
    codes stay in the caller's storage for its transform; `call.value`
    answers their word)."""
    var n = _rows(call)
    var d = call[].x.cols
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var route = CAT_FIT_INVERSE if capture else Int(w[unsafe_offset=1])
    var prog = EncProgram(w[unsafe_offset=3] != 0.0)
    var plan = cat_fit_stage(prog, CatFit(n, d, 0, -1, route))
    var at = _enc_arena_at(call, prog, (call[].flags & MEMBER_DST_ARENA) != 0, _name(slot))
    if at != 0:
        call[].value = Float64(plan.inverse)
    arena = Optional[HostZeroArena](_enc_run(call, prog, List[Int](), 0, True, at))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    base = at if at != 0 else arena.value().address
    if (route == CAT_FIT_PACK_SORT or route == CAT_FIT_PACK_PRESENT) and not cat_auto_held(base, plan, d):
        var again = EncProgram(w[unsafe_offset=3] != 0.0)
        plan = cat_fit_stage(again, CatFit(n, d, 0, -1, CAT_FIT_SCAN))
        arena = Optional[HostZeroArena](_enc_run(call, again, List[Int](), 0))
        _ = len(again.consts_f)  # the program's own input words live past the run
        base = arena.value().address
    return plan^


def _size_words(state: CatAuto) -> List[Float32]:
    # The category record's size words (max(d, 1) float32 words).
    var words = List[Float32](length=max(state.d, 1), fill=Float32(0))
    for j in range(state.d):  # driver-loop: over the per-column category counts (feature metadata)
        words[j] = Float32(state.sizes[j])
    return words^


def _given_state(slot: _Slot, call: _Call, who: String, mut texts: List[TextColumn]) raises -> CatAuto:
    """The door's `_given_categories`, in its order and words: one list per
    column of X, each checked and canonicalized (`cat_given_column`); with
    handle_unknown='error' a training value outside its column's list is
    refused (the door's code lookup program, `cat_codes_stage`)."""
    var lists = _given_lists(slot)
    var d = call[].x.cols
    if len(lists) != d:
        raise Error("ValueError: mojolearn: " + who + " categories has " + String(len(lists)) + " lists; X has " + String(d)
                    + " features")
    var columns = List[List[Float32]](capacity=d)
    if call[].x_text.rows > 0:
        texts = enc_texts_fit(call[].x, call[].x_text, call[].x_text_info, who, lists)  # lane w938
    for j in range(d):  # driver-loop: validates the given categories (user category lists)
        if j < len(texts) and texts[j].text:
            # the column's cells are the places of its texts in the list now: 0 .. k-1, then NaN for a missing one
            var places = List[Float32]()
            for i in range(texts[j].labels.count()):  # driver-loop: over one user category list
                places.append(Float32(i))
            if len(places) < len(lists[j].values):
                places.append(_f32_nan())
            columns.append(places^)
            continue
        for i in range(len(lists[j].flags)):  # driver-loop: over one user category list
            if lists[j].flags[i] == ENC_GIVEN_TEXT:
                raise Error("ValueError: could not convert string to float: '" + lists[j].texts[i] + "'")
        columns.append(cat_given_column(lists[j].values, j, who))
    var state = cat_given_state(columns)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    if w[unsafe_offset=4] != 0.0 or slot[].kind() == PREP_KIND_TARGET:
        # not 'error': no check at fit (the door's check_unknown); TargetEncoder never checks (its door's
        # `_given_categories(..., False, "TargetEncoder")`, lane pyout-w5-L6; its word [4] is another word)
        return state^
    var n = _rows(call)
    var sizes = _size_words(state)
    var prog = EncProgram(w[unsafe_offset=3] != 0.0)
    var codes = cat_codes_stage(prog, n, d, 0, CatBlock(1, len(state.block), state.kmax, 2, len(sizes)), False)
    var seconds: List[Int] = [Int(state.block.unsafe_ptr()), Int(sizes.unsafe_ptr())]
    var arena = _enc_run(call, prog, seconds, 0)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    _ = len(sizes)  # the size words the run read live past it
    var bad = _unknown_text(arena, codes.unknown, d)
    _ = arena^
    if bad.byte_length() > 0:
        raise Error("ValueError: mojolearn: " + who + " found unknown categories in column(s) " + bad + " during fit")
    return state^


def _infrequent_fit(slot: _Slot, call: _Call, state: CatAuto, ignore_missing: Bool, inverse: Int) raises -> CatInfrequent:
    """The door's `_fit_infrequent`: the counts of X's codes (looked up in
    the fitted block, or the C08 fit's inverse at `inverse` when nonzero),
    the min_frequency / max_categories masks and the grouped codes
    (`cat_infrequent_stage`), as the per-column lists the door packs."""
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var tail = _enc_tail(slot[].kind())
    var n = _rows(call)
    var d = state.d
    var ks = cat_infrequent_ks(state.sizes, state.missing, ignore_missing)
    var threshold = cat_infrequent_threshold(n, Int(w[unsafe_offset=tail + 2]), w[unsafe_offset=tail + 3])
    var sizes = _size_words(state)
    var from_inverse = inverse != 0
    var block = CatBlock(-1, 0, 0, -1, 0)
    var seconds = List[Int]()
    if from_inverse:
        seconds.append(inverse)
    else:
        block = CatBlock(1, len(state.block), state.kmax, 2, len(sizes))
        seconds.append(Int(state.block.unsafe_ptr()))
        seconds.append(Int(sizes.unsafe_ptr()))
    var prog = EncProgram(w[unsafe_offset=3] != 0.0)
    var request = InfrequentFit(n, d, -1 if from_inverse else 0, block.copy(), from_inverse, 1 if from_inverse else -1,
                                ks.copy(), state.kmax, threshold, Int(w[unsafe_offset=tail + 1]))
    var plan = cat_infrequent_stage(prog, request)
    var arena = _enc_run(call, prog, seconds, 0)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    _ = len(sizes)  # the size words the run read live past it
    var lists = cat_infrequent_lists(Int(arena.unsafe_ptr()), plan, ks, state.kmax)
    _ = arena^
    return lists^


def _cat_keep(slot: _Slot, state: CatAuto):
    # The fitted category state into the slot (the docstring's blocks).
    slot[].clear()
    slot[].center = state.block.copy()
    slot[].scale = List[Float32](capacity=state.d)
    slot[].extra = List[Float32](capacity=state.d)
    for j in range(state.d):  # driver-loop: over the per-column category counts (feature metadata)
        slot[].scale.append(Float32(state.sizes[j]))
        slot[].extra.append(Float32(state.missing[j]))
    slot[].features = state.d
    slot[].scalars = [Float64(state.d), Float64(state.kmax)]
    slot[].fitted = True


def _inf_values_build(slot: _Slot):
    """infrequent_categories_ (lane w520-s5a; scikit-learn's `category[indices]` per column): column j's category
    words at its infrequent indices (`slot[].infrequent[j]`, indices into row j of the category block, kmax words a
    row), empty where the column has none or the encoder groups nothing (scikit-learn's None). Once per fitted state
    (the fit, the import), feature metadata only: a few words a column, never a loop over rows."""
    slot[].inf_values = List[List[Float32]]()
    var d = len(slot[].scale)
    var kmax = Int(slot[].scalars[1]) if len(slot[].scalars) > 1 else 0
    for j in range(d):  # driver-loop: over the fitted columns (their infrequent category words)
        var values = List[Float32]()
        if j < len(slot[].infrequent):
            for t in range(len(slot[].infrequent[j])):  # small-loop(one column's infrequent categories)
                var at = j * kmax + slot[].infrequent[j][t]
                if at >= 0 and at < len(slot[].center):
                    values.append(slot[].center[at])
        slot[].inf_values.append(values^)


def _texts_keep(slot: _Slot, var texts: List[TextColumn]):
    """The columns of texts of a fitted state (lanes w938, w938a), after its categories and grouping: what `categories_`
    and `infrequent_categories_` show, and the block a saved state holds. Once per fit or import of a state with a column
    of texts, and by no other."""
    slot[].texts = texts^
    for j in range(len(slot[].texts)):  # driver-loop: over the fitted columns (feature metadata)
        if slot[].texts[j].text:
            var rare = slot[].infrequent[j].copy() if j < len(slot[].infrequent) else List[Int]()
            enc_texts_shown(slot[].texts[j], Int(slot[].scale[j]), rare)
    slot[].texts_words = enc_texts_words(slot[].texts)


def _texts_apply(slot: _Slot, call: _Call) raises:
    """A transform's columns of texts coded in its dense X (lane w938; x_prep/encode_texts.mojo `enc_texts_apply`), before
    the transform. One test for a state fitted on numbers and an X of numbers; an unfitted state and an X of no row are
    the transform's own refusals."""
    if len(slot[].texts) + call[].x_text.rows == 0 or not slot[].fitted:
        return
    if call[].x.cols != slot[].features:
        # (refused here: TargetEncoder's transform serves an X narrower than its fit's, whose texts it could not name)
        raise Error("ValueError: X has " + String(call[].x.cols) + " features, but " + _name(slot) + " is expecting "
                    + String(slot[].features) + " features as input.")
    if call[].x.rows > 0:
        enc_texts_apply(slot[].texts, call[].x, call[].x_text, call[].x_text_info, _name(slot))


def _texts_handed(slot: _Slot, call: _Call) raises:
    """An encoder's transform of a hand-off X by a state fitted on a column of texts (lane w999): the texts' places are
    kept on the host, so the rows come home once, counted (core/member_device_io.mojo THE FALLBACK). A carrier hands such
    a state its table of texts on the host; only an X of numbers alone reaches this."""
    var given = call[].x
    var rows = List[Float32](length=max(given.rows * given.cols, 1), fill=0.0)
    member_handoff_read_view(call[].route, given, Int(rows.unsafe_ptr()))
    call[].x = MemberMatrix(Int(rows.unsafe_ptr()), given.rows, given.cols)
    try:
        _texts_apply(slot, call)
        if slot[].kind() == PREP_KIND_ONEHOT:
            _transform_onehot(slot, call, 0)
        elif slot[].kind() == PREP_KIND_ORDINAL:
            _transform_ordinal(slot, call, 0)
        else:
            _transform_target(slot, call)
    finally:
        call[].x = given
    _ = len(rows)  # read through its address by the transform


def _inverse_texts(slot: _Slot, call: _Call) raises:
    """inverse_transform of an encoder fitted on a column of texts (lane w938a): the encoder's own inverse over the places
    of the texts, into words held here, answered as texts in the call's result list (x_prep/encode_texts.mojo
    `enc_texts_answer`); refused for a caller's numeric buffer, which holds no text. (Also here, to be refused: an X that
    is a table of texts; the codes are numbers.) Once per such call."""
    var estimator = _name(slot)
    if call[].x_text.rows > 0:
        table_numbers(call[].x_text_info)
        raise Error("TypeError: mojolearn: " + estimator + ".inverse_transform takes X as numbers, not texts")
    if call[].dst.given() or call[].result_sink == 0:
        raise Error("TypeError: mojolearn: " + estimator + ".inverse_transform answers texts, as the columns were fitted: "
                    + "pass no output buffer and read the call's result")
    var n = _rows(call)
    var d = slot[].features
    var places = List[Float32](length=max(n * d, 1), fill=Float32(0))
    var onehot = slot[].kind() == PREP_KIND_ONEHOT
    call[].dst = MemberMatrix(Int(places.unsafe_ptr()), n, d)
    try:
        if onehot:
            _inverse_onehot(slot, call)
        else:
            _inverse_ordinal(slot, call)
    finally:
        call[].dst = MemberMatrix()  # `places` is this frame's
    var blocks = InverseBlocks(onehot)
    var widths = _onehot_widths(slot) if onehot else List[Int](length=d, fill=1)
    var first = 0
    for j in range(d):  # driver-loop: over the fitted columns (feature metadata)
        blocks.first.append(first)
        blocks.width.append(widths[j])
        first += widths[j]
        var grouped = j < len(slot[].infrequent) and len(slot[].infrequent[j]) > 0
        blocks.rare.append(cat_list_max(slot[].groups[j]) if grouped else -1)
    enc_texts_answer(slot[].texts, places, call[].x, blocks, n, call[].result_sink)
    call[].out_cols = d
    _ = len(places)  # call[].dst pointed into it until the `finally` above; named past the call's last use


def _cat_block(slot: _Slot, sizes: Bool) -> CatBlock:
    # The fitted block as owner 1 (and the sizes as owner 2 with `sizes`).
    return CatBlock(1, len(slot[].center), Int(slot[].scalars[1]), 2 if sizes else -1, len(slot[].scale) if sizes else 0)


def _cat_words(values: List[Float32]) -> List[Int]:
    # Per-column integer words (sizes, NaN slots) of the fitted state.
    var out = List[Int](capacity=len(values))
    for j in range(len(values)):  # driver-loop: over the per-column words (feature metadata)
        out.append(Int(values[j]))
    return out^


def _grouped(slot: _Slot) -> Bool:
    # The door's `_grouping is not None`.
    return len(slot[].groups_words) > 0


def _code_sizes(slot: _Slot) -> List[Int]:
    # The per-column code counts after the grouping (the door's `_grouped_sizes`).
    return cat_grouped_sizes(_cat_words(slot[].scale), slot[].groups)


def _unknown_text(arena: HostZeroArena, offset: Int, d: Int) -> String:
    # The columns whose unknown count the program set, as the door prints them ("" when none).
    return _unknown_text_at(Int(arena.unsafe_ptr()), offset, d)


def _unknown_text_at(address: Int, offset: Int, d: Int) -> String:
    # `_unknown_text` of the words at `address` (the member's arena or the caller's; lane pyout-w5-L6).
    var ap = _F32P(unsafe_from_address=address)
    var text = String("")
    var count = 0
    for j in range(d):  # driver-loop: over the per-column unknown flags (feature metadata)
        if ap[unsafe_offset=offset + j] > 0:
            text += (", " if count > 0 else "") + String(j)
            count += 1
    return String("[") + text + "]" if count > 0 else String("")


def _fit_encoder(slot: _Slot, call: _Call) raises:
    """The encode door's `_ordinal_fit` / `_onehot_fit` in their order and
    words (the module note above); with `fit_output` the transform, reading
    the C08 program's inverse when the image has it and the categories are
    'auto', as the door. MEMBER_DST_ARENA (lane pyout-w5-L6; with no
    `fit_output`): the C08 fit runs in the caller's arena of
    `prep_cat_codes_fit_words` words and leaves its (n, d) codes there at the
    word `call.value` answers (the public fit_transform's FIT; its TRANSFORM
    reads them under PREP_ENC_CODES_GIVEN), as the door's fit left its
    inverse in its arena; only where the C08 route applies (the image's
    word [2], categories 'auto'). A code clash (OrdinalEncoder) or a drop
    not found (OneHotEncoder) is refused AFTER the categories and the
    grouping are kept, the state unfitted (PREP_EXPORT_REFUSED reads them:
    the door had written those fields before raising)."""
    _fit_begin(slot, call)
    var kind = slot[].kind()
    var who = _name(slot)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var tail = _enc_tail(kind)
    var grouping = w[unsafe_offset=tail] != 0.0
    var auto = w[unsafe_offset=tail + 4] < 0.0
    var arena_given = (call[].flags & MEMBER_DST_ARENA) != 0
    if arena_given and (call[].fit_output != 0 or w[unsafe_offset=2] == 0.0 or not auto):
        raise Error("mojolearn: internal error (please report it): an encoder FIT takes MEMBER_DST_ARENA for the C08 fit only (categories 'auto' on "
                    + "an image with the C08 route, no fit output)")
    var capture = (call[].fit_output == MEMBER_OP_TRANSFORM or arena_given) and w[unsafe_offset=2] != 0.0 and auto
    var n = _rows(call)
    var d = call[].x.cols
    var arena = Optional[HostZeroArena](None)
    var inverse = 0
    var state = CatAuto()
    var texts = List[TextColumn]()
    if auto:
        if call[].x_text.rows > 0:
            # lane w938: the cells of a column of texts become the places of their texts, 0 .. k-1 (NaN: missing), so
            # the category program below answers those places as the column's categories
            texts = enc_texts_fit(call[].x, call[].x_text, call[].x_text_info, who, List[GivenColumn]())
        var base = 0
        var plan = _cat_fit(slot, call, capture, arena, base)
        state = cat_auto_state(base, plan, n, d)
        if capture:
            inverse = base + 4 * plan.inverse
    else:
        state = _given_state(slot, call, who, texts)
    var lists = CatInfrequent()
    if grouping:
        lists = _infrequent_fit(slot, call, state, kind == PREP_KIND_ORDINAL, inverse)
    # The categories and the grouping are kept first (lane pyout-w5-L6): the refusals below leave them for
    # PREP_EXPORT_REFUSED, the state unfitted.
    _cat_keep(slot, state)
    if grouping:
        slot[].groups = lists.groups.copy()
        slot[].infrequent = lists.infrequent.copy()
        slot[].groups_words = _lists_words(lists.groups)
        slot[].inf_words = _lists_words(lists.infrequent)
    _inf_values_build(slot)  # lane w520-s5a: infrequent_categories_ (empty lists without a grouping)
    if len(texts) > 0:
        _texts_keep(slot, texts^)
    var drops = OneHotDrops()
    try:
        if kind == PREP_KIND_ORDINAL:
            var clash = ordinal_cards_clash(cat_grouped_sizes(state.cards(), lists.groups), state.missing,
                                            w[unsafe_offset=4] != 0.0, w[unsafe_offset=5], w[unsafe_offset=7])
            if len(clash) > 0:
                raise Error(ordinal_auto_refusal(clash, ord_number_text(w[unsafe_offset=5], w[unsafe_offset=6] != 0.0),
                                                 ord_number_text(w[unsafe_offset=7], w[unsafe_offset=8] != 0.0)))
        else:
            var word = Int(w[unsafe_offset=5])
            var given = _drop_given(slot)
            var columns = List[List[Float32]]()
            var of_texts = List[Bool]()
            if word == OH_DROP_GIVEN:
                for j in range(d):  # driver-loop: over the per-column category words (feature metadata)
                    columns.append(state.column(j))
                of_texts = _drop_of_texts(slot, given)
            drops = onehot_drop_index(word, cat_grouped_sizes(state.sizes, lists.groups), columns, lists.groups,
                                      lists.infrequent, given.nan, given.values, given.texts, of_texts)
    except error:
        slot[].fitted = False
        raise error^
    if kind == PREP_KIND_ONEHOT:
        for j in range(d):  # driver-loop: over the per-column drop indices (feature metadata)
            slot[].anchor.append(Float32(-1) if drops.none else Float32(drops.after[j]))
        if not drops.none:
            for j in range(len(drops.idx)):  # driver-loop: over the per-column drop indices (feature metadata)
                slot[].drop_idx.append(Float32(drops.idx[j]))
        _derive(slot)  # lane lack-b2: drop_idx_ as int64 words, once per fit
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        if kind == PREP_KIND_ORDINAL:
            _transform_ordinal(slot, call, inverse)
        else:
            _transform_onehot(slot, call, inverse)
    _ = arena^  # the C08 inverse the transform read lives past it


struct _EncWords(Movable):
    """The words one encoder transform or inverse_transform reads (lane pyout-w5-L6): the handle words at
    `address` (the caller's under PREP_ENC_WORDS_GIVEN, `given`; else the state's NEW words), OrdinalEncoder's NaN
    slots, the grouping, OneHotEncoder's drops and, for its inverse_transform, the columns holding an infrequent
    category: the caller's current fitted lists under the flag (the public door read them per call), else the
    state's."""
    var given: Bool
    var address: Int
    var missing: List[Int]
    var grouped: Bool
    var groups: List[List[Int]]
    var drops: List[Int]
    var infrequent: List[Bool]

    def __init__(out self):
        self.given = False
        self.address = 0
        self.missing = List[Int]()
        self.grouped = False
        self.groups = List[List[Int]]()
        self.drops = List[Int]()
        self.infrequent = List[Bool]()


def _enc_words_refusal() -> Error:
    return Error("mojolearn: internal error (please report it): an encoder call with given words takes the arena destination, the kind's words and the "
                 + "per-call fitted lists (an internal error; please report it)")


def _enc_words(slot: _Slot, call: _Call, inverse: Bool, width: Int) raises -> _EncWords:
    """The words of one encoder transform (`inverse` False) or inverse_transform: under PREP_ENC_WORDS_GIVEN the
    caller's (the flag's layout; a `_missing` or `_grouping` shorter than `width`, the columns the door's programs
    read them over, refuses), else the state's (the meta callers, as before). OneHotEncoder's drops and infrequent
    flags are one per fitted column (the door's `_onehot_drops` read len(categories_) of them)."""
    var kind = slot[].kind()
    var d = slot[].features
    var out = _EncWords()
    if (call[].flags & PREP_ENC_WORDS_GIVEN) == 0:
        out.address = Int(slot[].words.unsafe_ptr())
        if kind == PREP_KIND_ORDINAL:
            out.missing = _cat_words(slot[].extra)
        out.grouped = _grouped(slot)
        out.groups = slot[].groups.copy()
        if kind == PREP_KIND_ONEHOT:
            out.drops = _cat_words(slot[].anchor)
        # (`infrequent` stays empty: the inverse reads the state's lists, as before.)
        return out^
    var fixed = _new_count(kind)
    var count = call[].param_count
    if (call[].flags & MEMBER_DST_ARENA) == 0 or call[].params == 0 or count < fixed:
        raise _enc_words_refusal()
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    if w[unsafe_offset=0] != Float64(kind):
        raise _enc_words_refusal()
    out.given = True
    out.address = call[].params
    var at = fixed
    var short = False
    if kind == PREP_KIND_ORDINAL:
        if at >= count or w[unsafe_offset=at] < 0.0 or at + 1 + Int(w[unsafe_offset=at]) > count:
            raise _enc_words_refusal()
        var m = Int(w[unsafe_offset=at])
        var any_missing = False
        for i in range(m):  # driver-loop: over the per-column NaN slots (feature metadata)
            out.missing.append(Int(w[unsafe_offset=at + 1 + i]))
            any_missing = any_missing or w[unsafe_offset=at + 1 + i] >= 0.0
        at += 1 + m
        # The door's transform read d NaN slots only when one of them names a slot (its where_code stage); its
        # inverse always read d (ord_inverse). A shorter list the door never read past is served as the door served
        # it (audit A6: the refusal was wider than the door's read).
        short = m < width and (inverse or any_missing)
    if at >= count or w[unsafe_offset=at] < -1.0:
        raise _enc_words_refusal()
    var c = Int(w[unsafe_offset=at])
    at += 1
    if c >= 0:
        out.grouped = True
        for _ in range(c):  # driver-loop: over the per-column grouping lists (feature metadata)
            if at >= count or w[unsafe_offset=at] < 0.0 or at + 1 + Int(w[unsafe_offset=at]) > count:
                raise _enc_words_refusal()
            var k = Int(w[unsafe_offset=at])
            var column = List[Int](capacity=k)
            for i in range(k):  # driver-loop: over one column's grouping
                column.append(Int(w[unsafe_offset=at + 1 + i]))
            out.groups.append(column^)
            at += 1 + k
        short = short or c < width
    if kind == PREP_KIND_ONEHOT:
        if at + d > count:
            raise _enc_words_refusal()
        for j in range(d):  # driver-loop: over the per-column drop indices (feature metadata)
            out.drops.append(Int(w[unsafe_offset=at + j]))
        at += d
        if inverse:
            if at + d > count:
                raise _enc_words_refusal()
            for j in range(d):  # driver-loop: over the per-column infrequent flags (feature metadata)
                out.infrequent.append(w[unsafe_offset=at + j] != 0.0)
            at += d
    if at != count:
        raise _enc_words_refusal()
    if short:
        # The door's programs read `width` words of `_missing` and `width` grouping tables: fewer read past them.
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    return out^


def _enc_x_width(slot: _Slot, call: _Call, given: Bool) -> Int:
    """The columns an encoder transform's programs run over: X's width. Under PREP_ENC_WORDS_GIVEN (the public
    adapter) X may be NARROWER than the state's categories (a user-assigned `categories_` with more columns than
    `n_features_in_`, which the adapter's width check holds X to): the encode door then ran its programs over X's
    d columns with the whole category block and size words, read the first d columns' categories and served (lane
    pyout-w6-L6c: restored; it had been refused). Wider X refuses below, as before (the door read past the block)."""
    var cols = call[].x.cols
    if given and cols < slot[].features:
        return cols
    return slot[].features


def _enc_drops_check(e: _EncWords, sizes: List[Int], width: Int) raises:
    # The caller's `_drop_after` (PREP_ENC_WORDS_GIVEN): each a code of its column or -1 (the door's one-hot program
    # wrote, and its inverse read, past a column's block for any other), as the import checks the state's, over the
    # `width` columns the program writes or reads.
    if not e.given:
        return
    for j in range(min(min(len(e.drops), len(sizes)), width)):  # driver-loop: over the per-column drop indices (feature metadata)
        if e.drops[j] < -1 or e.drops[j] >= sizes[j]:
            raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")


def _enc_codes(slot: _Slot, call: _Call, e: _EncWords, n: Int, d: Int, inverse: Int) raises -> Int:
    # The C08 codes a transform reads: the fit's own at `inverse` (fit_output), the caller's `call.y` under
    # PREP_ENC_CODES_GIVEN (lane pyout-w5-L6: the public fit_transform's), else 0 (X is looked up).
    if inverse != 0 or not e.given or (call[].flags & PREP_ENC_CODES_GIVEN) == 0:
        return inverse
    _dense(call[].y, "the fit's codes", _name(slot))
    if call[].y.rows != n or call[].y.cols != d:
        raise Error("ValueError: the fit's codes hold one word per element of X")
    return call[].y.data


def _transform_ordinal(slot: _Slot, call: _Call, inverse: Int) raises:
    """The encode door's `_ordinal_transform`: `ordinal_transform_stage`
    (lookup, or the C08 fit's inverse at `inverse` when nonzero; the
    grouping remap; where_neg, where_code), the unknown refusal under
    handle_unknown='error' in the door's words. Under PREP_ENC_WORDS_GIVEN
    (lane pyout-w5-L6) the handle words and the fitted lists are the
    caller's current ones, the C08 codes may be the caller's
    (PREP_ENC_CODES_GIVEN) and the program runs in the caller's arena: no
    copy, `call.value` the output's word, `call.out_cols` the unknown
    counts'. `d` is X's width (`_enc_x_width`)."""
    var d = _enc_x_width(slot, call, (call[].flags & PREP_ENC_WORDS_GIVEN) != 0)
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    var e = _enc_words(slot, call, False, d)
    _whole(call, estimator)
    _x_rows(call, estimator)
    _dst_rows(call, estimator)
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var n = _rows(call)
    if not e.given and (call[].dst.rows != n or call[].dst.cols != d):
        raise Error("ValueError: the output buffer holds " + String(d) + " values per row of X")
    if n * d == 0:
        return
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=e.address)
    # [4]: 0 'error' (unknown categories refused), 1 'use_encoded_value'; 2 (a caller's words only) any other value
    # set after the fit: neither, as the door's transform treated it.
    var use = w[unsafe_offset=4] == 1.0
    var any_missing = False
    for j in range(len(e.missing)):  # driver-loop: checks for a NaN category slot (per-column NaN category slots)
        any_missing = any_missing or e.missing[j] >= 0
    var codes = _enc_codes(slot, call, e, n, d, inverse)
    var held = codes != 0
    # The lists move into the request (swapped out of `e`: no copy, as the state's lists did before).
    var groups = List[List[Int]]()
    swap(groups, e.groups)
    var missing = List[Int]()
    swap(missing, e.missing)
    var request = OrdinalApply(n, d, 0, _cat_block(slot, True), held, 1 if held else -1, e.grouped,
                               groups^, use, w[unsafe_offset=5] if use else 0.0, any_missing, missing^,
                               w[unsafe_offset=7] if any_missing else 0.0)
    var prog = EncProgram(slot[].words[3] != 0.0)
    var plan = ordinal_transform_stage(prog, request)
    var stays = _kept_by(call, prog, plan.encoded, n * d)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr()), Int(slot[].scale.unsafe_ptr())]
    if held:
        seconds = [codes]
    var at = _enc_arena_at(call, prog, e.given, estimator)
    var arena = _enc_run(call, prog, seconds, 0, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var base = at if at != 0 else Int(arena.unsafe_ptr())
    if w[unsafe_offset=4] == 0.0:
        var bad = _unknown_text_at(base, plan.unknown, d)
        if bad.byte_length() > 0:
            raise Error("ValueError: mojolearn: OrdinalEncoder found unknown categories in column(s) " + bad + " during transform")
    if e.given:
        call[].value = Float64(plan.encoded)
        call[].out_cols = plan.unknown
    elif not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.encoded), count=n * d)
    _ = arena^


def _inverse_ordinal(slot: _Slot, call: _Call) raises:
    """The encode door's `_ordinal_inverse`: `ordinal_inverse_stage`
    (ord_inverse, the inverse grouping remap, cat_gather, the bad-row
    compaction), the rows naming no category refused in the door's words
    (the first ten)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    # `d` is X's width (`_enc_x_width`; the door's ord_inverse over X's d columns, the d sizes words of the whole
    # fitted list).
    var d = _enc_x_width(slot, call, (call[].flags & PREP_ENC_WORDS_GIVEN) != 0)
    var e = _enc_words(slot, call, True, d)
    var n = _rows(call)
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    if not e.given and (call[].dst.rows != n or call[].dst.cols != d):
        raise Error("ValueError: the output buffer holds " + String(d) + " values per row of X")
    if n == 0:
        return
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=e.address)
    var encoded = w[unsafe_offset=4] == 1.0  # [4] 2 (a caller's words): neither 'error' nor 'use_encoded_value', as the door
    var sizes = cat_grouped_sizes(_cat_words(slot[].scale), e.groups)
    var groups = List[List[Int]]()
    swap(groups, e.groups)
    var missing = List[Int]()
    swap(missing, e.missing)
    var request = OrdinalInverse(n, d, 0, _cat_block(slot, False), e.grouped, groups^, sizes^, missing^, w[unsafe_offset=7],
                                 encoded, w[unsafe_offset=5] if encoded else 0.0)
    var prog = EncProgram(slot[].words[3] != 0.0)
    var plan = ordinal_inverse_stage(prog, request)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr())]
    var at = _enc_arena_at(call, prog, e.given, estimator)
    var arena = _enc_run(call, prog, seconds, 0, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    # The words the run wrote: the caller's arena (PREP_ENC_WORDS_GIVEN) or the member's own.
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    var k = Int(words[unsafe_offset=plan.bad_count])
    if k > 0:
        var text = String("[")
        for i in range(min(k, 10)):  # driver-loop: over at most ten reported rows
            text += (", " if i > 0 else "") + String(Int(words[unsafe_offset=plan.bad_rows + i]))
        raise Error("ValueError: mojolearn: rows " + text + "] hold codes that name no category")
    if e.given:
        call[].value = Float64(plan.values)
        call[].out_cols = -1
    else:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.values), count=n * d)
    _ = arena^


def _onehot_widths(slot: _Slot) -> List[Int]:
    # `_widths` of the fitted state: the grouped sizes less the dropped code.
    return onehot_widths(_code_sizes(slot), _cat_words(slot[].anchor))


def _transform_onehot(slot: _Slot, call: _Call, inverse: Int) raises:
    """The encode door's `_onehot_transform`: `onehot_transform_stage`
    (lookup, or the C08 fit's inverse at `inverse` when nonzero; the
    grouping remap with the unknown slots; onehot), its output region
    straight into the caller's dst when the image has one and the output is
    large; the unknown refusal under handle_unknown='error' in the door's
    words. Where the door warns ('warn', or 'ignore' / 'infrequent_if_exist'
    with a drop) the state keeps the warning as notice words
    (MEMBER_NOTICE_ONEHOT_UNKNOWN, one per column), replacing the last
    transform's: the caller raises them (core/member_notices.mojo). Under
    PREP_ENC_WORDS_GIVEN (lane pyout-w5-L6) the handle words and the fitted
    lists are the caller's current ones, the C08 codes may be the caller's
    (PREP_ENC_CODES_GIVEN), the program runs in the caller's arena (a large
    output in the region right after its host words: no copy), the state is
    not written (no notices: the caller reads the unknown counts at the word
    `call.out_cols` answers; `call.value` is the output's word), and a
    transform with no output column still runs (the door's program refused
    unknown categories under 'error' then too)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    # `d` is X's width (`_enc_x_width`): the door's lookup and one-hot stage over X's d columns, its block widths,
    # starts and drops over every fitted column (an output as wide as all their blocks, the blocks past d zero).
    var d = _enc_x_width(slot, call, (call[].flags & PREP_ENC_WORDS_GIVEN) != 0)
    var e = _enc_words(slot, call, False, d)
    var sizes = cat_grouped_sizes(_cat_words(slot[].scale), e.groups)
    _enc_drops_check(e, sizes, d)
    var widths = onehot_widths(sizes, e.drops)
    var total = onehot_total(widths)
    # (lane w999) `csr`: no dst, the entries that are not zero are the answer (`csr_answer_stage`), a one a row and column
    # at most. `there`: X or dst is a hand-off slot, which the program reads or fills on the device
    var csr = _csr_answer(call) and not e.given
    var there = member_is_handoff(call[].dst)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if not csr:
        _dst_rows(call, estimator)
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var n = _rows(call)
    if not e.given:
        if not csr and (call[].dst.rows != n or call[].dst.cols != total):
            raise Error("ValueError: the output buffer holds " + String(total) + " values per row of X")
        slot[].notices = List[Float64]()
    if n * d == 0:
        if csr:
            _csr_answer_empty(call, n, total, MEMBER_F32)
        return
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=e.address)
    var handle = Int(w[unsafe_offset=4])
    if not e.given and total == 0 and handle != PREP_ONEHOT_ERROR:
        # nothing to write and nothing to refuse; under 'error' the lookup still runs (lane w696c: an unknown category
        # is refused whether or not a column is left, scikit-learn's _transform before the encoding)
        if csr:
            _csr_answer_empty(call, n, 0, MEMBER_F32)
        return
    var codes = _enc_codes(slot, call, e, n, d, inverse)
    var held = codes != 0
    var groups = List[List[Int]]()
    swap(groups, e.groups)
    var drops = List[Int]()
    swap(drops, e.drops)
    var request = OneHotApply(n, d, 0, _cat_block(slot, True), held, 1 if held else -1, e.grouped,
                              groups^, handle == PREP_ONEHOT_INFREQUENT or handle == PREP_ONEHOT_WARN,
                              widths^, drops^)
    var prog = EncProgram(slot[].words[3] != 0.0)
    if csr and total > 0:
        csr_answer_hold(prog, n * total)
    var plan = onehot_transform_stage(prog, request, _region(call))
    var kept = CsrSelectPlan(0, 0, 0)
    if csr and total > 0:
        kept = csr_answer_stage(prog, plan.encoded, n, total, n * min(d, total), True)
        _csr_answer_stays(call, prog, kept, n, n * min(d, total))
    elif total > 0:
        there = _kept_by(call, prog, plan.encoded, n * total)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr()), Int(slot[].scale.unsafe_ptr())]
    if held:
        seconds = [codes]
    # Under the flag, an output in the image's output region goes to the caller's separate store in `call.weights`
    # (n x total float32 words; a transform reads no weights), the door's own store beside its arena (audit A6).
    var apart = e.given and call[].weights.rows * call[].weights.cols > 0
    if apart:
        _dense(call[].weights, "the output region's store", estimator)
        if prog.out_words == 0 or call[].weights.rows * call[].weights.cols != prog.out_words:
            raise Error("mojolearn: internal error (please report it): a OneHotEncoder transform takes a separate output store (`call.weights`) only "
                        + "for an output in the image's output region, of its n x total words")
    var at = _enc_arena_at(call, prog, e.given, estimator, apart)
    # The output region's buffer: the caller's output (as before), under the flag the caller's separate store, or
    # the words right after the program's host arena in the caller's storage.
    var host_words = _enc_arena_words(prog, call[].route.flags)
    var output = call[].dst.data if at == 0 else (call[].weights.data if apart else at + 4 * host_words)
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var base = at if at != 0 else Int(arena.unsafe_ptr())
    if handle == PREP_ONEHOT_ERROR:
        var bad = _unknown_text_at(base, plan.unknown, d)
        if bad.byte_length() > 0:
            raise Error("ValueError: mojolearn: OneHotEncoder found unknown categories in column(s) " + bad + " during transform")
    elif not e.given and (handle == PREP_ONEHOT_WARN or Int(w[unsafe_offset=5]) != OH_DROP_NONE):
        var ap = _F32P(unsafe_from_address=base)
        var zeros = 1.0 if handle == PREP_ONEHOT_IGNORE else 0.0
        for j in range(d):  # driver-loop: over the per-column unknown flags (feature metadata)
            if ap[unsafe_offset=plan.unknown + j] > 0:
                member_notice_add(slot[].notices, MEMBER_NOTICE_ONEHOT_UNKNOWN, Float64(j), zeros)
    if e.given:
        call[].value = Float64(host_words if prog.out_words > 0 else plan.encoded)
        call[].out_cols = plan.unknown
    elif csr:
        if total > 0:
            _csr_answer_take(call, base, kept, n, total, MEMBER_F32)
        else:
            _csr_answer_empty(call, n, 0, MEMBER_F32)
    elif prog.out_words == 0 and not there:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.encoded), count=n * total)
    _ = arena^


def _inverse_onehot(slot: _Slot, call: _Call) raises:
    """The encode door's `_onehot_inverse`: `onehot_inverse_stage`
    (block_argmax, the inverse grouping remap, cat_gather, the strict
    bad-row compaction: an all-zero block is refused under
    handle_unknown='error', and under the other settings but 'ignore' for a
    column with an infrequent category; NaN otherwise), in the door's words
    (the first ten rows). Under PREP_ENC_WORDS_GIVEN (lane pyout-w5-L6)
    the handle words and the fitted lists (`_grouping`, `_drop_after`, which
    columns hold an infrequent category) are the caller's current ones and
    the program runs in the caller's arena (no copy; `call.value` the
    output's word)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    _dense(call[].dst, "the output buffer", estimator)
    # The door's inverse reads every fitted column (its d is len(categories_)).
    var e = _enc_words(slot, call, True, slot[].features)
    var sizes = cat_grouped_sizes(_cat_words(slot[].scale), e.groups)
    _enc_drops_check(e, sizes, slot[].features)
    var widths = onehot_widths(sizes, e.drops)
    var total = onehot_total(widths)
    var d = slot[].features
    var n = _rows(call)
    if call[].x.cols != total:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " columns, expected " + String(total))
    if not e.given and (call[].dst.rows != n or call[].dst.cols != d):
        raise Error("ValueError: the output buffer holds " + String(d) + " values per row of X")
    if n == 0:
        return
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=e.address)
    var handle = Int(w[unsafe_offset=4])
    var grouped = e.grouped
    var strict = List[Float64](capacity=d)
    for j in range(d):  # driver-loop: over the per-column strictness flags
        var infrequent = e.infrequent[j] if e.given else (grouped and len(slot[].infrequent[j]) > 0)
        var hard = handle == PREP_ONEHOT_ERROR or (handle != PREP_ONEHOT_IGNORE and infrequent)
        strict.append(1.0 if hard else 0.0)
    var groups = List[List[Int]]()
    swap(groups, e.groups)
    var drops = List[Int]()
    swap(drops, e.drops)
    var request = OneHotInverse(n, 0, _cat_block(slot, False), widths^, drops^, grouped, groups^, strict^)
    var prog = EncProgram(slot[].words[3] != 0.0)
    var plan = onehot_inverse_stage(prog, request)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr())]
    var at = _enc_arena_at(call, prog, e.given, estimator)
    var arena = _enc_run(call, prog, seconds, 0, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    # The words the run wrote: the caller's arena (PREP_ENC_WORDS_GIVEN) or the member's own.
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    var k = Int(words[unsafe_offset=plan.bad_count])
    if k > 0:
        var text = String("[")
        for i in range(min(k, 10)):  # driver-loop: over at most ten reported rows
            text += (", " if i > 0 else "") + String(Int(words[unsafe_offset=plan.bad_rows + i]))
        raise Error("ValueError: mojolearn: samples " + text + "] can not be inverted when drop=None and "
                    + "handle_unknown='error' because they contain all zeros")
    if e.given:
        call[].value = Float64(plan.values)
        call[].out_cols = -1
    else:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(plan.values), count=n * d)
    _ = arena^


# ---------------------------------------------------------------- TargetEncoder (kind 12, lane pyout-w5-L6)
# The encode door's `_target_run` (the category fit, then one target program: the codes, the target words, the
# folds, te_global, the bucketed te_enc and, for fit_transform, te_apply over the training rows) and
# `_target_transform` (the codes and te_apply over the fitted encodings): the same typed builders
# (core/prep_encode_target_run.mojo, core/prep_encode_cats_run.mojo), programs and arenas. Its fit is two
# FIT calls (PREP_TARGET_CATEGORIES, then PREP_TARGET_RUN), the door's two programs, so the second runs in the
# caller's arena. The state: the category block in `center`, the sizes in `scale`, the full-data encodings
# (`_enc`, d x cmax x T) in `extra`, their target statistics (`_meta`, T x 2) in `anchor`, scalars [n_features_in_,
# kmax, T, cmax].
def _target_enc(slot: _Slot) -> MemberMatrix:
    # TargetEncoder's full-data encodings: the state's own words, or (PREP_TARGET_ENC_IN_ARENA) the d x cmax x T words
    # the caller's arena keeps (audit lane A6).
    if slot[].extra_at != 0:
        return MemberMatrix(slot[].extra_at, 1, slot[].features * Int(slot[].scalars[3]) * Int(slot[].scalars[2]))
    return MemberMatrix(Int(slot[].extra.unsafe_ptr()), 1, len(slot[].extra))


def _target_integral(slot: _Slot, call: _Call) raises -> Int:
    """The door's `_all_integral` over `call.y` (a dense host float32 / float64 vector, read in place as its
    float32 words): 1 when every value is finite and an integer, else 0."""
    var y = call[].y
    var f64 = y.dtype == MEMBER_F64
    if not (y.dense_host(MEMBER_F32) or y.dense_host(MEMBER_F64)):
        raise Error("TypeError: mojolearn: the integral test takes a float32 or float64 vector")
    var n = y.rows * y.cols
    var per = 2 if f64 else 1
    if n == 0 or n * per > 1073741824:
        raise Error("TypeError: mojolearn: the integral test takes a float32 or float64 vector")
    var prog = EncProgram(slot[].words[3] != 0.0)
    var tot = score_integral_stage(prog, 1, n * per, 4 if f64 else 0, n)
    var seconds: List[Int] = [y.data]
    var arena = _enc_run(call, prog, seconds, 0)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var total = _iword(arena, tot)
    _ = arena^
    return 1 if total == 0 else 0


def _fit_target_categories(slot: _Slot, call: _Call) raises:
    """PREP_TARGET_CATEGORIES: the door's `_target_run` category fit (the C08 program where the image has it and the
    categories are 'auto', in the caller's arena; the image's sort / scan / packed route; or the given lists,
    checked and canonicalized, never checked against X), after the target's integral test when `call.y` is given."""
    var estimator = _name(slot)
    _whole(call, estimator)
    _x_rows(call, estimator)
    if call[].fit_output != 0 or call[].weights.rows > 0:
        raise Error("mojolearn: internal error (please report it): a TargetEncoder categories FIT takes X (and the target to test) only")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var auto = w[unsafe_offset=PREP_ENC_TAIL_TARGET + 4] < 0.0
    var arena_given = (call[].flags & MEMBER_DST_ARENA) != 0
    if arena_given and (w[unsafe_offset=2] == 0.0 or not auto):
        raise Error("mojolearn: internal error (please report it): a TargetEncoder FIT takes MEMBER_DST_ARENA for the C08 fit only (categories "
                    + "'auto' on an image with the C08 route)")
    # The door tested the target (its `_target_info`) before its category fit.
    var integral = -1
    if call[].y.rows * call[].y.cols > 0:
        integral = _target_integral(slot, call)
    var n = _rows(call)
    var d = call[].x.cols
    var arena = Optional[HostZeroArena](None)
    var state = CatAuto()
    var texts = List[TextColumn]()
    if auto:
        if call[].x_text.rows > 0:
            # lane w938a: as the encoders' (`_fit_encoder`); the target program after this one reads the same dense X
            texts = enc_texts_fit(call[].x, call[].x_text, call[].x_text_info, estimator, List[GivenColumn]())
        var base = 0
        var plan = _cat_fit(slot, call, arena_given, arena, base)
        state = cat_auto_state(base, plan, n, d)
    else:
        state = _given_state(slot, call, estimator, texts)
    _cat_keep(slot, state)
    if len(texts) > 0:
        _texts_keep(slot, texts^)
    slot[].fitted = False  # the categories of a TargetEncoder fit: PREP_TARGET_RUN completes it
    call[].out_cols = integral
    _ = arena^


def _target_out_table(call: _Call, prog: EncProgram, host_words: Int) raises -> Tuple[Int, Int]:
    """PREP_TARGET_OUT_TABLE: (the host arena's address, the output store's address) from the caller's table, each
    store's word count checked against the program's (its host words; its output region, which this flag needs).
    The door's refusal past the Int32 bound first, as `_enc_arena_at`."""
    prog.check_bound()
    if not call[].dst.dense_host(MEMBER_I64) or call[].dst.rows != 1 or call[].dst.cols != PREP_TARGET_OUT_TABLE_WORDS:
        raise Error("mojolearn: internal error (please report it): PREP_TARGET_OUT_TABLE takes a 1 x " + String(PREP_TARGET_OUT_TABLE_WORDS)
                    + " int64 table of the caller's stores")
    var table = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)
    if prog.out_words == 0 or table[unsafe_offset=0] == 0 or table[unsafe_offset=2] == 0:
        raise Error("mojolearn: internal error (please report it): PREP_TARGET_OUT_TABLE is for an applied block in the image's output region")
    if table[unsafe_offset=1] != host_words or table[unsafe_offset=3] != prog.out_words:
        raise Error("ValueError: the caller's stores hold the program's " + String(host_words) + " host words and "
                    + String(prog.out_words) + " output words")
    return (table[unsafe_offset=0], table[unsafe_offset=2])


def _fit_target_run(slot: _Slot, call: _Call, keep: Int = -1) raises:
    """PREP_TARGET_RUN: the door's target program (`target_fit_stage`) over the categories the first FIT kept, in
    the caller's arena; the stratified folds' refusal in the door's words; then the full-data encodings and
    statistics (the door's `_take1` of `_enc` / `_meta`) into the state.

    `keep` (lane w1027, MEMBER_FIT_OUTPUT_SLOT; -1: none, every caller but `_fit_target_c`'s slot form): a slot of the
    hand-off store of n x d * T words: the cross-fitted output stays in the run's own arena on the device and goes into
    that slot, as a transform's with a hand-off dst (`_kept_by`); none of its words comes home and the image's output
    region, which goes to the host, is not taken."""
    var estimator = _name(slot)
    if slot[].fitted or len(slot[].scalars) != 2:
        raise Error("mojolearn: internal error (please report it): a TargetEncoder PREP_TARGET_RUN FIT follows its PREP_TARGET_CATEGORIES FIT")
    var count = len(slot[].words)
    if call[].params == 0 or call[].param_count != count + PREP_TARGET_CALL_WORDS or (call[].flags & MEMBER_DST_ARENA) == 0:
        raise Error("mojolearn: internal error (please report it): PREP_TARGET_RUN takes MEMBER_DST_ARENA, the NEW words and the "
                    + String(PREP_TARGET_CALL_WORDS) + " per-call words")
    var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var call_words = List[Float64](capacity=PREP_TARGET_CALL_WORDS)
    for i in range(PREP_TARGET_CALL_WORDS):  # small-loop(params: the per-call words)
        call_words.append(given_words[unsafe_offset=count + i])
    var from_codes = call_words[6] != 0.0
    var continuous = call_words[0] == 0.0
    var folds_kind = Int(call_words[3])
    if from_codes:
        _dense(call[].x, "the codes", estimator)
    else:
        _x_rows(call, estimator)
    if from_codes and call[].row_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): the C08 codes are the fold's own rows (no row index)")
    _whole(call, estimator)
    var n = _rows(call)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var target_words = call[].y.rows * call[].y.cols
    if not call[].y.dense_host(MEMBER_F32 if continuous else MEMBER_I32) or (continuous and target_words != n):
        raise Error("mojolearn: internal error (please report it): a TargetEncoder target is n float32 words or the int32 class codes")
    var folds_words = 0
    if folds_kind == TE_FOLDS_GIVEN:
        if not call[].weights.dense_host(MEMBER_I32):
            raise Error("mojolearn: internal error (please report it): TargetEncoder's given folds are a dense host int32 vector")
        folds_words = call[].weights.rows * call[].weights.cols
    var sizes = _cat_words(slot[].scale)
    var request = prep_target_fit_request(n, d, slot[].words, call_words, sizes, len(slot[].center), target_words,
                                          folds_words)
    var T = request.outputs
    var F = request.n_folds
    var cmax = request.cmax
    var prog = EncProgram(slot[].words[3] != 0.0)
    var plan = target_fit_stage(prog, request, _region(call) and keep < 0)
    if keep >= 0:
        if not request.apply or n * d * T <= 0:
            raise Error("mojolearn: internal error (please report it): a TargetEncoder fit keeps its cross-fitted output in a slot (fit_transform alone)")
        prog.keep_in_slot(plan.applied, n * d * T, keep)
    var seconds = List[Int]()
    if from_codes:
        seconds.append(call[].x.data)
    else:
        seconds.append(Int(slot[].center.unsafe_ptr()))
        seconds.append(Int(slot[].scale.unsafe_ptr()))
    seconds.append(call[].y.data)
    seconds.append(call[].weights.data if folds_kind == TE_FOLDS_GIVEN else 0)
    var host_words = _enc_arena_words(prog, call[].route.flags)
    var at = 0
    var output = 0
    if (call[].flags & PREP_TARGET_OUT_TABLE) != 0:
        # The door's two stores (`EncProg.run_caps`): the host arena and the output region's own store.
        var table = _target_out_table(call, prog, host_words)
        at = table[0]
        output = table[1]
    else:
        at = _enc_arena_at(call, prog, True, estimator)
        output = at + 4 * host_words
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    _ = len(prog.consts_i)
    var ap = _F32P(unsafe_from_address=at)
    if plan.flag >= 0 and ap[unsafe_offset=plan.flag] != 0:
        raise Error("ValueError: mojolearn: n_splits=" + String(F) + " cannot be greater than the number of members in "
                    + "each class")
    var words = d * cmax * T
    var enc_word = plan.enc + F * words
    if (call[].flags & PREP_TARGET_ENC_IN_ARENA) != 0 and words > 0:
        # The encodings stay where the program wrote them (the caller keeps the arena with the state; audit A6).
        slot[].extra = List[Float32]()
        slot[].extra_at = at + 4 * enc_word
    else:
        slot[].extra = List[Float32](length=words, fill=Float32(0))
        slot[].extra_at = 0
        if words > 0:
            unsafe_memcpy(dest=slot[].extra.unsafe_ptr(), src=ap.unsafe_offset(enc_word), count=words)
    call[].out_cols = enc_word
    slot[].anchor = List[Float32](length=2 * T, fill=Float32(0))
    unsafe_memcpy(dest=slot[].anchor.unsafe_ptr(), src=ap.unsafe_offset(plan.meta).unsafe_offset(2 * F * T), count=2 * T)
    slot[].scalars = [Float64(d), slot[].scalars[1], Float64(T), Float64(cmax)]
    slot[].fitted = True
    call[].value = Float64(host_words if prog.out_words > 0 else plan.applied)
    _ = arena^


def _fit_target(slot: _Slot, call: _Call) raises:
    if (call[].flags & PREP_TARGET_CATEGORIES) != 0:
        _fit_target_categories(slot, call)
    elif (call[].flags & PREP_TARGET_RUN) != 0:
        _fit_target_run(slot, call)
    else:
        # neither flag: the ONE-CALL fit of a caller with no door of its own (the C library, the Mojo API), which
        # stages the two calls here (lane M-PREP)
        _fit_target_c(slot, call)


# TargetEncoder's ONE-CALL FIT (lane M-PREP, C_LIBRARY_PASS3_SPEC.md 2.1: "a staged two-call fit inside the member"):
# the Python door's `target_public_fit` order (bindings/prep_target_public_door.mojo:273) over the words the C door
# hands, the SAME two member calls (`_fit_target_categories`, then `_fit_target_run`) with the arenas the door
# allocated now allocated here, so a C fit and a Python fit on the same column run the same programs (the same bits).
#   target_type: the fit option word 0 (the schema's spellings: 0 auto, 1 binary, 2 continuous, 3 multiclass).
#   y: 'binary' / 'multiclass': the int32 codes the core's door encoded (call.classes = K, classes_ in the state's
#      record; the door's `_class_target`: binary T = 1, multiclass T = K); TEXT labels likewise (classes =
#      MOJOLEARN_CLASSES_LABELS under any target type but 'continuous'). Otherwise y is the caller's numbers AS GIVEN
#      (float32, float64, int32 or int64: the state's capability PREP_Y_AS_GIVEN, so the core's door does not cast it;
#      audit lane audit-p3-m-prep), as the door's `_target_info` reads them: 'continuous' -> the float32 target (the
#      door's `_f32_target`, an astype: one cast here for a float64 or integer y); 'auto' on an INTEGER y -> classes
#      (the door's `classical_encode_labels` of y as given: core/member_labels.mojo, the one encoder, int64 classes, no
#      float32 rounding above 2^24); 'auto' on a FLOAT y -> its integral test in its own dtype (the door's
#      `_all_integral`, run inside the categories FIT as the door runs it, float64 words read in place): not integral ->
#      continuous; integral -> classes of y as given; then `_class_target` (binary for at most two classes).
#   fit_transform (fit_output TRANSFORM): the staged cross-fitting folds from cv / random_state / shuffle (NEW words
#      7 .. 10, the door's TE_FOLDS_STAGED; cv as a splitter or explicit folds: the core's door hands their splits as
#      MEMBER_SPLITS_GIVEN rows, read into the door's row -> fold table, TE_FOLDS_GIVEN: lane parity-large-a,
#      `_target_given_folds`), the output copied once into
#      the caller's n x d * T float32 dst.
#   The fitted classes are kept as K float64 words in the ANCHOR_KIND block (class codes 0 .. K-1 when the record holds
#      the labels, the class values for 'auto'; `classes_` prints them as the fit's labels) and the target kind as one
#      int32 word in the GROUPS block (`target_type_`: 0 binary, 1 multiclass, 2 continuous); a Python-fitted state
#      keeps both empty (its door keeps them in its fields).
comptime PREP_TARGET_C_BINARY = 0
comptime PREP_TARGET_C_MULTICLASS = 1
comptime PREP_TARGET_C_CONTINUOUS = 2


def _target_f32(y: MemberMatrix, n: Int, mut held: List[Float32]) -> MemberMatrix:
    """A continuous target given as float64, int32 or int64 numbers as n float32 words in `held` (sized here; the door's
    `_f32_target`: numpy's astype, round to nearest), split over the host's cores. Once per fit of such a y."""
    held = List[Float32](length=max(n, 1), fill=Float32(0))
    var src = y.data
    var dst = Int(held.unsafe_ptr())
    var dtype = y.dtype
    # a row: two tests of the type, one conversion, one store of the row's own word
    var tasks = host_predict_task_count_work(n, n * 4)
    var chunk = host_predict_chunk(n, tasks)

    def _cast(t: Int) {imm src, imm dst, imm dtype, imm n, imm chunk}:
        var written = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native input marshaling: this task's targets
            if dtype == MEMBER_F64:
                written[unsafe_offset=i] = Float32(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
            elif dtype == MEMBER_I64:
                written[unsafe_offset=i] = Float32(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])
            else:
                written[unsafe_offset=i] = Float32(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)[unsafe_offset=i])

    if n > 0:
        if tasks <= 1:
            _cast(0)
        else:
            host_parallelize(_cast, tasks)
    return MemberMatrix(dst, n, 1, MEMBER_F32)


comptime _TARGET_COVER = ("mojolearn: Validation indices from `cv` must cover each sample index exactly once with no "
    + "overlap. Pass a splitter with non-overlapping validation folds as `cv`.")


@always_inline
def _split_side(words_at: Int, k: Int, side: Int) -> Span[Int64, ImmUntrackedOrigin]:
    """The row numbers of split k's training (`side` 0) or test (1) rows, of the MEMBER_SPLITS_GIVEN words at `words_at`."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=words_at)
    return Span(unsafe_ptr=Pointer[Int64, ImmUntrackedOrigin](unsafe_from_address=Int(w[unsafe_offset=4 * k + 2 * side])),
                length=Int(w[unsafe_offset=4 * k + 2 * side + 1]))


def _target_train_table(words_at: Int, k: Int, mut table: List[Int32]):
    """`table` (a word a row) as split k's own: 0 for a row outside its training rows, -1, no fold, for a training row.
    Once a split of a cv whose training rows are not every row outside the test fold."""
    for i in range(len(table)):  # native data loop: one split's table cleared
        table[i] = Int32(0)
    var tr = _split_side(words_at, k, 0)
    for i in range(len(tr)):  # native data loop: one split's training rows
        table[Int(tr[i])] = Int32(-1)


def _target_test_rows(words_at: Int, k: Int, block: Span[Float32, _], width: Int, mut rows: List[Float32]):
    """Split k's test rows of a run's n x `width` output `block` into the same rows of `rows`. Once a split likewise."""
    var te = _split_side(words_at, k, 1)
    for i in range(len(te)):  # native data loop: one split's test rows
        var at = Int(te[i]) * width
        for j in range(width):
            rows[at + j] = block[at + j]


def _target_splits_run(slot: _Slot, call: _Call, words_at: Int, splits: Int, n: Int, width: Int,
                       mut table: List[Int32]) raises -> MemberHandoff:
    """The target program run a split at a time on the device, and every row's encodings gathered there from the run of
    the split that tests it: the slot of n x `width` words the caller frees. Two slots go through the splits: a run's
    output, and a pair, whose rows hold the rows gathered so far beside that output; read as 2 n rows of `width` words,
    one gather a split (`member_handoff_rows`) takes the second of a test row's two. Only row numbers cross the bus.
    Once per fit_transform of such a cv on a device; a host column writes the rows in place (`_target_test_rows`)."""
    var route = call[].route
    var kept_scalars = slot[].scalars.copy()  # (what the category fit left, read again by each run)
    var own = member_identity_columns(width)
    var pick = List[Int64](capacity=n)
    for i in range(n):  # native data loop: the first of each row's two, once per fit
        pick.append(Int64(2 * i))
    var blocks = List[MemberHandoff]()  # [the run's output, the pair, the rows gathered so far]
    try:
        blocks.append(member_handoff_new(route, n, width))
        if splits > 1:
            blocks.append(member_handoff_new(route, n, 2 * width))
            blocks.append(MemberHandoff())
        for k in range(splits):  # driver-loop: over the splits, one run each
            _target_train_table(words_at, k, table)
            slot[].scalars = kept_scalars.copy()
            slot[].fitted = False
            _fit_target_run(slot, call, blocks[0].slot)
            if splits == 1:
                break
            member_handoff_columns(route, blocks[0].view(), own, blocks[1].view(), 0 if k == 0 else width, 1.0)
            if k == 0:
                continue  # (every row from the first run: the rows other splits test are taken from theirs below)
            var te = _split_side(words_at, k, 1)
            for i in range(len(te)):  # native data loop: one split's test rows
                pick[Int(te[i])] += 1
            blocks[1].rows = 2 * n
            blocks[1].cols = width
            var gathered = member_handoff_rows(blocks[1], pick)
            blocks[1].rows = n
            blocks[1].cols = 2 * width
            for i in range(len(te)):  # native data loop: the same rows put back
                pick[Int(te[i])] -= 1
            swap(blocks[2], gathered)
            member_handoff_free(gathered)
            if k + 1 < splits:
                member_handoff_columns(route, blocks[2].view(), own, blocks[1].view(), 0, 1.0)
    except error:
        _ = member_handoffs_free(blocks)
        raise error^
    var answer = MemberHandoff()
    swap(answer, blocks[len(blocks) - 1])
    _ = member_handoffs_free(blocks)
    return answer^


def _target_given_folds(rows: MemberMatrix, n: Int, mut table: List[Int32], mut partial: Bool) raises -> Int:
    """The given splits of a TargetEncoder fit_transform (lane parity-large-a; x_prep/prep_target_splits.mojo): the
    splits of a splitter or explicit folds (`rows`, four int64 words a split) as the old door's row ->
    fold table (bindings/prep_encode_native_door.mojo `_target_splitter_folds` :2514-2550, origin/main): every row in
    exactly one test fold; its refusals in its words. Returns the split count. `partial`: a fold's training rows leave
    out some row outside its test fold, so the one table does not say them (`_fit_target_c` then runs a split at a
    time). The test rows scatter serially (a row's second fold is the refusal: serial by nature without atomics); the
    train checks run one fold a task over the host's cores. Once per fit_transform given such a cv."""
    var F = rows.rows
    if F < 1:
        raise Error(_TARGET_COVER)
    if not rows.dense_host(MEMBER_I64) or rows.cols != 4:
        raise Error("mojolearn: internal error (please report it): MEMBER_SPLITS_GIVEN rows are four int64 words a split")
    table = List[Int32](length=max(n, 1), fill=Int32(-1))
    var sizes = List[Int](length=F, fill=0)
    for k in range(F):  # driver-loop: over the splits (each one's test rows scattered once)
        var te = _split_side(rows.data, k, 1)
        for i in range(len(te)):  # serial by nature: a row met twice is the refusal (the old `assign_fold_i64`)
            var r = Int(te[i])
            if r < 0 or r >= n or table[r] >= 0:
                raise Error(_TARGET_COVER)
            table[r] = Int32(k)
        sizes[k] = len(te)
    var covered = 0
    for k in range(F):  # driver-loop: over the splits' test counts
        covered += sizes[k]
    if covered != n:
        raise Error(_TARGET_COVER)
    var bad = List[Int](length=F, fill=0)
    var bad_at = Int(bad.unsafe_ptr())
    var table_at = Int(table.unsafe_ptr())
    var words_at = rows.data

    def _train(k: Int) {imm bad_at, imm table_at, imm words_at, imm n}:
        # one split's training rows: each in range, distinct, none in this fold (else 2); n minus its test count of them
        # (else 1: some row outside the fold is left out)
        var fold = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=table_at)
        var tr = _split_side(words_at, k, 0)
        var flag = 0 if len(tr) == n - len(_split_side(words_at, k, 1)) else 1
        var seen = List[Bool](length=max(n, 1), fill=False)
        for i in range(len(tr)):  # native data loop: this split's training rows
            var r = Int(tr[i])
            if r < 0 or r >= n or Int(fold[unsafe_offset=r]) == k or seen[r]:
                flag = 2
                break
            seen[r] = True
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=k] = flag

    if F <= 1:
        _train(0)
    else:
        host_parallelize(_train, F, 4 * F * n)
    for k in range(F):  # driver-loop: over the splits' verdicts
        if bad[k] == 2:
            raise Error("ValueError: mojolearn: TargetEncoder: the training rows of fold " + String(k) + " of cv must be "
                + "rows of X, each at most once and none of the fold's test rows")
        partial = partial or bad[k] == 1
    _ = len(table)  # read through table_at by the tasks above
    return F


def _fit_target_c(slot: _Slot, call: _Call) raises:
    """TargetEncoder's one-call fit (section note above)."""
    var estimator = _name(slot)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var tt = 0
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 1:
        tt = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0])
    var project = call[].fit_output == MEMBER_OP_TRANSFORM
    if call[].fit_output != 0 and not project:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0 or call[].row_index.rows > 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TargetEncoder member's FIT takes X and y: no sample weights")
    _x_rows(call, estimator)
    var n = call[].x.rows
    var d = call[].x.cols
    var labelled = call[].classes > 0
    var y = call[].y
    if not y.given():
        raise Error(String("TargetEncoder requires y to be passed, but the target y is None."))
    # fit_transform's folds words, in the door's order (before the target's rows check): cv (5 for None: the
    # schema's default) against the rows
    var cv = Int(w[unsafe_offset=7])
    if cv < 2:
        cv = 5  # cv=None (the reading packs no word for a None or a splitter): the door's `5 if cv is None`
    # a splitter's or explicit folds' splits: no integer-cv words. The core's door hands a state's own fit its rows
    # (MEMBER_SPLITS_GIVEN, lane parity-large-a); a composition's encoder has the splitter's spec in its cv word (audit
    # w1063a: the word was not written and the encoder fitted with 5 folds whatever splitter it was given)
    var split_rows = MemberMatrix()
    var splits_held = PrepSplitsHeld()
    var splits = project and (call[].flags & MEMBER_SPLITS_GIVEN) != 0
    if splits:
        split_rows = call[].column_index
        # (the two staged calls below see no column selection and no splits flag)
        call[].column_index = MemberMatrix()
        call[].flags = call[].flags & ~MEMBER_SPLITS_GIVEN
    elif project and w[unsafe_offset=7] < 0.0:
        if y.rows * y.cols != n:
            raise Error("ValueError: mojolearn: X and y have different numbers of rows")  # (before its splits read y)
        split_rows = msel_word_splits(w[unsafe_offset=7], call[], n, splits_held)
        splits = True
    if project and not splits and n < cv:
        raise Error("ValueError: mojolearn: cv=" + String(cv) + " folds need at least " + String(cv) + " rows")
    var given_folds = List[Int32]()
    # A SPLIT AT A TIME (lane w1063): a cv whose training rows are not every row outside the test fold. scikit-learn's
    # rule is the same for any cv: a fold's test rows are encoded from its training rows. One run of the target program
    # a split, over one fold that holds every row but its training rows (`_target_train_table`): the fold's encodings
    # are then its training rows', and its test rows' output is theirs. 0 for every other fit, which runs once
    var alone = 0
    if splits:
        var partial = False
        cv = _target_given_folds(split_rows, n, given_folds, partial)  # the old door read its splits before the target
        if partial:
            alone = cv
            cv = 1
    if y.rows * y.cols != n or (y.cols != 1 and y.rows != 1):
        raise Error("ValueError: mojolearn: X and y have different numbers of rows")
    # y's form (section note): the core's class codes, else the caller's numbers as given (PREP_Y_AS_GIVEN)
    var ints = not labelled and (y.dense_host(MEMBER_I32) or y.dense_host(MEMBER_I64))
    var floats = not labelled and (y.dense_host(MEMBER_F32) or y.dense_host(MEMBER_F64))
    if labelled and not y.dense_host(MEMBER_I32):
        raise Error("mojolearn: internal error (please report it): a TargetEncoder one-call fit reads labels as the core's int32 class codes")
    if not labelled and not ints and not floats:
        raise Error("TypeError: mojolearn core: a TargetEncoder target is float32, float64, int32 or int64 numbers, "
            + "or labels the core encodes (classes = MOJOLEARN_CLASSES_LABELS, TEXT included)")
    if labelled and tt == 2:
        # the door's `_target_info` with target_type='continuous' reads y as numbers, never as labels
        raise Error("ValueError: mojolearn: a continuous TargetEncoder target must be numeric")
    var saved_flags = call[].flags
    var saved_dst = call[].dst
    var saved_params = call[].params
    var saved_count = call[].param_count
    # RUN 1: the category fit (the C08 program in a fit arena held here where the door held it), after the target's
    # integral test ('auto' on float targets only)
    var auto_categories = w[unsafe_offset=PREP_ENC_TAIL_TARGET + 4] < 0.0
    var capture = w[unsafe_offset=2] != 0.0 and auto_categories
    var fit_arena = List[Float32]()
    call[].fit_output = 0
    call[].params = 0
    call[].param_count = 0
    call[].flags = (saved_flags & ~MEMBER_FIT_OPTIONS) | PREP_TARGET_CATEGORIES
    if capture:
        var fit_words = max(prep_cat_codes_fit_words(n, d, w[unsafe_offset=3] != 0.0, call[].route.flags), 1)
        fit_arena = List[Float32](length=fit_words, fill=Float32(0))
        call[].dst = MemberMatrix(Int(fit_arena.unsafe_ptr()), 1, fit_words)
        call[].flags |= MEMBER_DST_ARENA
    call[].y = y if (floats and tt == 0) else MemberMatrix()  # the integral test of a float 'auto' y, its own dtype
    _fit_target_categories(slot, call)
    var integral = call[].out_cols
    var codes_at = Int(fit_arena.unsafe_ptr()) + 4 * Int(call[].value) if capture else 0
    # the target, as the door's `_target_info` decided it
    var kind = PREP_TARGET_C_CONTINUOUS
    var T = 1
    var K = 0
    var target = y
    var class_words = List[Float64]()
    var class_ints = List[Int64]()  # lane w35-core: an integer y's classes, kept as int64 words (`target_i64`)
    var auto_codes = List[Int32]()
    if labelled:
        K = call[].classes
        kind = PREP_TARGET_C_BINARY if (tt == 1 or (tt == 0 and K <= 2)) else PREP_TARGET_C_MULTICLASS
        T = 1 if kind == PREP_TARGET_C_BINARY else K
        for c in range(K):  # small-loop(the fit's classes: their codes, printed as the record's labels)
            class_words.append(Float64(c))
    elif tt == 0 and (ints or integral == 1):
        # 'auto' on an integer or integral target: the door's `classical_encode_labels` of y AS GIVEN (the one encoder;
        # int64 classes for an integer y, float64 for a float one) and `_class_target`
        var labels = member_labels_encode(y, estimator, auto_codes)
        K = labels.count()
        kind = PREP_TARGET_C_BINARY if K <= 2 else PREP_TARGET_C_MULTICLASS
        T = 1 if kind == PREP_TARGET_C_BINARY else K
        if labels.dtype == MEMBER_I64:
            # lane w35-core: kept as int64 words (scikit-learn's classes_ of an integer y are ints: "x0_0", not
            # "x0_0.0"; was widened to float64 here)
            var whole = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels.address())
            for c in range(K):  # small-loop(the fit's classes, once per fit)
                class_ints.append(whole[unsafe_offset=c])
        else:
            var values = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=labels.address())
            for c in range(K):  # small-loop(the fit's classes, once per fit)
                class_words.append(values[unsafe_offset=c])
        target = MemberMatrix(Int(auto_codes.unsafe_ptr()), n, 1, MEMBER_I32)
        _ = len(labels.words)  # read through `whole` / `values` above
    elif tt != 2 and tt != 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TargetEncoder 'binary' / 'multiclass' fit takes y as int32 class codes")
    var continuous = kind == PREP_TARGET_C_CONTINUOUS
    # a continuous target is float32 words (the door's `_f32_target`: a float32 y read in place, any other cast once)
    var target_held = List[Float32]()
    if continuous:
        target = MemberMatrix(y.data, n, 1, MEMBER_F32) if y.dense_host(MEMBER_F32) else _target_f32(y, n, target_held)
    # the categories the first call kept (an unfitted state), for the target arena
    var sizes = _cat_words(slot[].scale)
    var kmax = Int(slot[].scalars[1])
    var folds_kind = (TE_FOLDS_GIVEN if splits else TE_FOLDS_STAGED) if project else TE_FOLDS_NONE
    var call_words: List[Float64] = [0.0 if continuous else 1.0, Float64(T), Float64(K), Float64(folds_kind),
                                     Float64(cv if project else 0), 1.0 if project else 0.0, 1.0 if capture else 0.0]
    var target_words = n
    var request = prep_target_fit_request(n, d, slot[].words, call_words, sizes, max(d * kmax, 1), target_words,
                                          n if splits else 0)
    # lane w1027 (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT): asked for the cross-fitted output in a slot this fit
    # makes (a carrier whose next step reads it on the device), now that the width d * T is known: the slot, and the
    # arena of the program built with no output region (its output stays in the run's arena on the device and goes
    # into the slot, `_fit_target_run`'s `keep`).
    # THE ARENA'S COUNT, by arithmetic (audit w1027a; the lane's doubt 5): `_fit_target_run` with `keep` builds
    # `target_fit_stage(prog, request, False)` on `EncProgram(slot.words[3] != 0)` and checks the caller's arena against
    # `_enc_arena_words(prog, route flags) + prog.out_words` (`_enc_arena_at`). With no region `prog.output` allocates
    # the n * d * T output in the host words and leaves `out_words` 0; `keep_in_slot` writes three words of the program
    # and allocates nothing; `_enc_arena_words` reads the program's `host`, `scratch_size` and the route flags alone. So
    # the count is `_enc_arena_words` of the same builder on the same words under the same flags, which is what is
    # built here: equal. RUN 2 makes its own request from the category block's length and the given folds' rows, where
    # this one is made from `d * kmax` and `n`: the same two numbers the plain form's count already rests on
    # (`prep_target_fit_dst_words` is given this same request). One program build for either form (was two for a
    # slotted fit: the region form's count was built first and thrown away)
    var made = MemberHandoff()
    var arena_words = 1
    # (a split at a time, on a device: every run's output stays there, whatever dst was asked, `_target_splits_run`)
    var gathers = alone > 0 and n * d * T > 0 and member_handoff_route(call[].route)
    if gathers or (project and alone == 0 and member_slot_asked(saved_dst) and n * d * T > 0):
        var sized = EncProgram(slot[].words[3] != 0.0)
        _ = target_fit_stage(sized, request, False)
        arena_words = max(_enc_arena_words(sized, call[].route.flags), 1)
        if not gathers:
            made = member_handoff_new(call[].route, n, d * T)
    else:
        arena_words = max(prep_target_fit_dst_words(request, w[unsafe_offset=3] != 0.0, call[].route.flags), 1)
    var storage = List[Float32](length=arena_words, fill=Float32(0))
    var params = slot[].words.copy()
    for i in range(len(call_words)):  # small-loop(params: the per-call words)
        params.append(call_words[i])
    # RUN 2: the target program in the arena held here
    var x_saved = call[].x
    if capture:
        call[].x = MemberMatrix(codes_at, n, d)
    call[].y = target
    call[].dst = MemberMatrix(Int(storage.unsafe_ptr()), 1, arena_words)
    call[].params = Int(params.unsafe_ptr())
    call[].param_count = len(params)
    call[].flags = (saved_flags & ~MEMBER_FIT_OPTIONS & ~MEMBER_SPLITS_GIVEN) | MEMBER_DST_ARENA | PREP_TARGET_RUN
    var by_split = List[Float32](length=n * d * T if alone > 0 and not gathers else 0, fill=Float32(0))
    if splits:
        call[].weights = MemberMatrix(Int(given_folds.unsafe_ptr()), n, 1, MEMBER_I32)  # TE_FOLDS_GIVEN's table
    try:
        if made.given():
            try:
                _fit_target_run(slot, call, made.slot)
            except error:
                try:
                    member_handoff_free(made)  # (a fit that raises frees the slot it made: MEMBER_FIT_OUTPUT_SLOT)
                except:
                    pass
                raise error^
        elif alone == 0:
            _fit_target_run(slot, call)
        elif gathers:
            made = _target_splits_run(slot, call, split_rows.data, alone, n, d * T, given_folds)
        else:
            var kept_scalars = slot[].scalars.copy()  # (what the category fit left, read again by each run)
            for k in range(alone):  # driver-loop: over the splits, one run each
                _target_train_table(split_rows.data, k, given_folds)
                slot[].scalars = kept_scalars.copy()
                slot[].fitted = False
                _fit_target_run(slot, call)
                _target_test_rows(split_rows.data, k, Span(storage)[Int(call[].value) :], d * T, by_split)
    finally:
        call[].weights = MemberMatrix()
        call[].x = x_saved
        call[].y = y
        call[].dst = saved_dst
        call[].params = saved_params
        call[].param_count = saved_count
        call[].flags = saved_flags
        call[].fit_output = MEMBER_OP_TRANSFORM if project else 0
    var applied = Int(call[].value)
    _ = len(splits_held.rows)  # a composition's splits, read through `split_rows` above
    if alone > 0:  # (the test rows of every split, in place of the last run's output)
        applied = 0
        if gathers and not member_slot_asked(saved_dst):
            try:
                by_split = member_handoff_part(made, 0, n * d * T)  # the caller's own output: home once, after the last split
            finally:
                member_handoff_free(made)
    # where the output lies: the splits' own list, or the arena the one run wrote (named by the call until it was restored)
    var output_at = Int(by_split.unsafe_ptr()) if alone > 0 else Int(storage.unsafe_ptr())
    # the C form's kept classes and target kind (section note)
    # (8-byte words either way: int64 for an integer y's classes, `target_i64`; float64 otherwise)
    slot[].target_i64 = len(class_ints) > 0
    slot[].anchor_kind = List[Float32](length=2 * (len(class_words) + len(class_ints)), fill=Float32(0))
    var kept = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].anchor_kind.unsafe_ptr()))
    for c in range(len(class_words)):  # small-loop(the fit's classes, once per fit)
        kept[unsafe_offset=c] = class_words[c]
    var kept_ints = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].anchor_kind.unsafe_ptr()))
    for c in range(len(class_ints)):  # small-loop(an integer y's classes, once per fit)
        kept_ints[unsafe_offset=c] = class_ints[c]
    slot[].groups_words = List[Float32](length=1, fill=Float32(0))
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].groups_words.unsafe_ptr()))[unsafe_offset=0] = Int32(kind)
    if made.given():
        # lane w1027 (MEMBER_FIT_OUTPUT_SLOT): the output is in the slot this fit made, the caller's from here
        call[].dst = made.view()
        call[].out_cols = d * T
    elif project and member_slot_asked(saved_dst):
        var unmade = saved_dst  # (an output of no word: no slot, its width said)
        unmade.cols = d * T
        unmade.stride = d * T
        call[].dst = unmade
        call[].out_cols = d * T
    elif project and not saved_dst.given() and call[].result_sink != 0:
        # fix-csmoke audit (MEMBER_FIT_OUTPUT_HELD): a fit_transform asked with no dst (its width d * T is this fit's)
        # appends the cross-fitted output to the caller's result list, the one copy the dst took below; ONE fit
        dense_f32_result(call[].result_sink, n, d * T, output_at + 4 * applied)
    elif project:
        var cols = d * T
        var dst = saved_dst
        if not dst.dense_host(MEMBER_F32) or dst.rows != n or dst.cols != cols:
            raise Error("ValueError: the output buffer holds " + String(cols) + " values per row of X")
        if n * cols > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=dst.data),
                          src=_F32P(unsafe_from_address=output_at).unsafe_offset(applied), count=n * cols)
    call[].value = 0.0
    _ = len(fit_arena)  # the C08 codes the target program read live past it
    _ = len(target_held)  # a cast continuous target, read by the target program above
    _ = len(storage)
    _ = len(by_split)
    _ = len(params)
    _ = len(auto_codes)
    _ = len(given_folds)  # the given row -> fold table, read by the target program above


def _transform_target(slot: _Slot, call: _Call) raises:
    """The encode door's `_target_transform`: the codes (device scratch where the binding keeps them there) and
    te_apply over the fitted encodings and statistics, in the caller's arena under MEMBER_DST_ARENA (no copy;
    `call.value` the output's word), else in the member's own arena copied to the n x d * T dst."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _x_rows(call, estimator)
    _dst_rows(call, estimator)
    # `d` is X's width (`_enc_x_width`; the public adapter is this kind's only caller): the door's te_apply over X's d
    # columns with the whole category block and size words (lane pyout-w6-L6c).
    var d = _enc_x_width(slot, call, True)
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator + " was fitted with "
                    + String(d))
    var n = _rows(call)
    var T = Int(slot[].scalars[2])
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    if not given and (call[].dst.rows != n or call[].dst.cols != d * T):
        raise Error("ValueError: the output buffer holds " + String(d * T) + " values per row of X")
    if n * d == 0:
        return
    var enc = _target_enc(slot)
    if enc.cols < d * Int(slot[].scalars[3]) * T:
        # Encodings of fewer columns than X's (an import of r < d columns): te_apply would read past them.
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    var request = TargetApply(n, d, T, Int(slot[].scalars[3]), 0, _cat_block(slot, True), slot[].words[4] != 0.0, 3,
                              enc.cols, 4, len(slot[].anchor))
    var prog = EncProgram(slot[].words[3] != 0.0)
    var result = target_transform_stage(prog, request, _region(call))
    var stays = _kept_by(call, prog, result, n * d * T)
    var seconds: List[Int] = [Int(slot[].center.unsafe_ptr()), Int(slot[].scale.unsafe_ptr()),
                              enc.data, Int(slot[].anchor.unsafe_ptr())]
    var at = _enc_arena_at(call, prog, given, estimator)
    var host_words = _enc_arena_words(prog, call[].route.flags)
    var output = call[].dst.data if at == 0 else at + 4 * host_words
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if given:
        call[].value = Float64(host_words if prog.out_words > 0 else result)
    elif prog.out_words == 0 and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(result), count=n * d * T)
    _ = arena^


# ---------------------------------------------------------------- Log1pTransformer / ArcsinhTransformer (kind 13)
# The count-data door's stateless pair (lane pyout-w5-L6): the fit records X's width (no program, as the door's);
# transform (and ArcsinhTransformer's inverse) is the door's one stage (`log1p_stage` / `asinh_stage`,
# core/prep_scprep_run.mojo) over dense X (owner 0, the caller's view) or a CSR X's stored values: under
# MEMBER_X_CSR `call.x.data` is the address of four Int words [indptr, indices, data, nnz] (the leading words of
# core/tsvd_csr_api.mojo's request block; this kind writes none back) and `call.x.rows` x `call.x.cols` the shape;
# the three buffers are owners 1..3, as the door's `_SpX.own` recorded them. The parameter words are the caller's
# current ones when it passes the kind's five (the door read `base` / `cofactor` per call), else the state's.
def prep_sc_pointwise_dst_words(n: Int, d: Int, csr: Bool, nnz: Int, op: Int, has_base: Bool,
    route_flags: Int) -> Int:
    """The arena of the door's one-stage program (`sp_input`, the parameter word, the output; a large output past
    the host words in the image's output region): pure arithmetic over the builder's allocations; 0 past the Int32
    bound."""
    var host = (n + 1 + nnz + nnz) if csr else n * d
    if op == PREP_SC_ASINH or has_base:
        host += 1
    var count = nnz if csr else n * d
    var region = count >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    var words = host + count
    if words > _INT32_BOUND:
        return 0
    _ = region  # the output takes the same words whether in the host arena or the region after it
    return words


def prep_sc_pointwise_in_region(n: Int, d: Int, csr: Bool, nnz: Int, route_flags: Int) -> Bool:
    """True when the one-stage program's output takes the image's output region (`EncProgram.output`): the caller
    then hands the door's separate output store as `dst` (no MEMBER_DST_ARENA; the member runs its own host arena,
    as the door ran its `xprep_storage(host)` beside the store), so the returned array keeps only its own words
    (audit A6: in one storage with the host words it kept those alive with it, and was a slice copy with R3
    'mapped' off)."""
    var count = nnz if csr else n * d
    return count >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0


def _fit_sc_pointwise(slot: _Slot, call: _Call) raises:
    # The door's fit: X's width (the parameter check and X's admission are the caller's UNPACK); no program.
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0 or (call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member's FIT takes X only: no sample weights, and "
                    + "fit_output 0 or TRANSFORM")
    slot[].clear()
    var func = _func_kind(slot)
    if func and (call[].flags & MEMBER_X_CSR) != 0:
        raise Error(_func_sparse_text())
    if func:
        _func_validate(slot, call)
    if func and slot[].words[5] != 0.0 and slot[].words[2] != 0.0 and slot[].words[3] != 0.0:
        # FunctionTransformer's check_inverse (lane w550-a1; scikit-learn's fit: only with check_inverse and both
        # func and inverse_func given): one program over X's sampled rows, one flag word read back; the warning is a
        # fit notice (MEMBER_NOTICE_FUNC_INVERSE), never a refusal
        _x_rows(call, estimator)
        var prog = EncProgram(slot[].words[4] != 0.0)
        var x = SpInput(_rows(call), call[].x.cols, False, 0, -1, -1, -1, 0)
        var fw = _func_side(slot[].words, False)
        var iw = _func_side(slot[].words, True)
        var flag = func_check_inverse_stage(prog, x, fw[0], fw[1], fw[2], iw[0], iw[1], iw[2])
        var arena = _enc_run(call, prog, 0, 0)
        if _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))[unsafe_offset=flag] != Float32(0):
            member_notice_add(slot[].notices, MEMBER_NOTICE_FUNC_INVERSE)
        _ = arena^
        _ = len(prog.consts_f)  # the program's own input words live past the run
    slot[].features = call[].x.cols
    slot[].scalars = [Float64(call[].x.cols)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        # fit_transform in one call (lane fam2-f): the C / Mojo adapters' FIT with fit_output TRANSFORM (the schema's
        # fit_transform method) applies the transform body to the same X; the Python door's transform is a second
        # call and never sets fit_output here.
        _apply_sc_pointwise(slot, call, False)


struct _ScX(Movable):
    """X of one count-data operation as the door's `_SpX.own` recorded it: dense (owner 0, the caller's view) or,
    under MEMBER_X_CSR, the request block's three buffers as owners 1..3 (`seconds`); `count` the output's words
    (n x d, or nnz)."""
    var x: SpInput
    var seconds: List[Int]
    var n: Int
    var csr: Bool
    var count: Int

    def __init__(out self, call: _Call, d: Int, estimator: String) raises:
        self.csr = (call[].flags & MEMBER_X_CSR) != 0
        self.n = _rows(call)
        self.seconds = List[Int]()
        if self.csr:
            if call[].row_index.rows > 0:
                raise Error("mojolearn: internal error (please report it): a CSR X is read whole (no row index)")
            var block = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
            self.n = call[].x.rows
            self.x = SpInput(self.n, d, True, -1, 1, 2, 3, block[unsafe_offset=3])
            self.seconds = [block[unsafe_offset=0], block[unsafe_offset=1], block[unsafe_offset=2]]
            self.count = block[unsafe_offset=3]
        else:
            _x_rows(call, estimator)
            self.x = SpInput(self.n, d, False, 0, -1, -1, -1, 0)
            self.count = self.n * d


def prep_sc_rowtotal_fit_dst_words(x: SpInput, columns: Int, n_columns: Int, rule: Bool, max_fraction: Float64,
    median: Bool, target: Float64, work_on: Bool, route_flags: Int) raises -> Int:
    """The arena of TotalCountNormalizer's chained fit_transform program (`rowtotal_fit_transform_stage`), as
    `_enc_run` sizes it, built from the request (one build per fit_transform, no run); 0 past the Int32 bound."""
    var prog = EncProgram(work_on)
    _ = rowtotal_fit_transform_stage(prog, RowTotalFit(x.copy(), columns, n_columns, rule, max_fraction, median),
                                     target, (route_flags & PREP_ROUTE_OUT) != 0)
    if prog.host + prog.scratch_size + prog.out_words > _INT32_BOUND:
        return 0
    return _enc_arena_words(prog, route_flags) + prog.out_words


def prep_sc_rowtotal_dst_words(n: Int, d: Int, csr: Bool, nnz: Int, work_on: Bool, route_flags: Int) -> Int:
    """The arena of `rowtotal_apply_stage` (the door's `_rowtotal_transform`): X (dense, or the CSR buffers), the
    fitted EXCL words, the row totals (device scratch under the work change), the target word, then the output (in
    the image's output region past the host words when large). Pure arithmetic; 0 past the Int32 bound."""
    var host = ((n + 1 + nnz + nnz) if csr else n * d) + max(d, 0)
    var scratch = 0
    if work_on and n < SCRATCH_SPAN:
        scratch = n
    else:
        host += max(n, 0)
    host += 1
    var count = nnz if csr else n * d
    var region = count >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    if not region:
        host += count
    if host + scratch + (count if region else 0) > _INT32_BOUND:
        return 0
    var device_scratch = scratch > 0 and (route_flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    return host + (0 if device_scratch else scratch) + (count if region else 0)


def _fit_sc_rowtotal(slot: _Slot, call: _Call) raises:
    """The door's `_rowtotal_fit` program (`rowtotal_fit_stage`; with `fit_output` the chained
    `rowtotal_fit_transform_stage`, in the caller's arena under MEMBER_DST_ARENA): the EXCL words and the target
    (the median of the positive row totals when target_sum is None, refused in the door's words when every total is
    zero). `call.y` the columns' words (a mask's d EXCL float32 words, or k int32 indices: word [5])."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0 or (call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TotalCountNormalizer member's FIT takes X only: no sample weights, and fit_output 0 or TRANSFORM")
    var d = call[].x.cols
    var sx = _ScX(call, d, estimator)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var median = w[unsafe_offset=1] != 0.0
    var form = Int(w[unsafe_offset=5])
    var columns = -1
    var n_columns = 0
    var seconds = sx.seconds.copy()
    # lane wiring-rows (parity-main G06 W-G06-1): columns given through the C library are the state's NEW words (the
    # schema hook core/prep_schema_hooks.mojo `rowtotal_columns_hook`: [8] the element count m, then m words), read
    # here once per fit in the old door's order and words (origin/main bindings/prep_scprep_native_door.mojo:296-316)
    # and converted by the door's split passes (core/column_subset.mojo) into `given_words`, which the program reads as
    # it read `call.y`. A caller that lends `call.y` (the door's form) is read as before
    var given_words = List[Float32]()
    var given_indices = List[Int32]()
    var columns_view = call[].y  # the columns the program reads: the caller's lent `call.y`, or the words below
    if form != PREP_SC_COLUMNS_ALL and not call[].y.given() and len(slot[].words) > _SC_ROWTOTAL_TAIL:
        var m = Int(w[unsafe_offset=_SC_ROWTOTAL_TAIL])
        if m < 0 or _SC_ROWTOTAL_TAIL + 1 + m > len(slot[].words):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TotalCountNormalizer member's columns words do not hold " + String(m) + " elements past word "
                        + String(_SC_ROWTOTAL_TAIL))
        var src = Int(slot[].words.unsafe_ptr()) + 8 * (_SC_ROWTOTAL_TAIL + 1)
        if form == PREP_SC_COLUMNS_MASK:
            if m != d:
                raise Error("ValueError: a boolean columns mask must have one entry per feature (" + String(d)
                            + "), got " + String(m))
            given_words = List[Float32](length=max(d, 1), fill=Float32(0))
            column_mask_excl_words(src, d, Int(given_words.unsafe_ptr()))
            columns_view = MemberMatrix(Int(given_words.unsafe_ptr()), 1, max(d, 1), MEMBER_F32)
        else:
            given_indices = List[Int32](length=max(m, 1), fill=Int32(0))
            var bad = column_indices_narrow_words(src, m, d, Int(given_indices.unsafe_ptr()))
            if bad >= 0:
                # the refusal's words name the first index out of range (one read, error path only)
                raise Error("ValueError: column index " + String(Int(w[unsafe_offset=_SC_ROWTOTAL_TAIL + 1 + bad]))
                            + " is out of range for " + String(d) + " features")
            columns_view = MemberMatrix(Int(given_indices.unsafe_ptr()), 1, max(m, 1), MEMBER_I32)
    if form != PREP_SC_COLUMNS_ALL:
        var expected = d if form == PREP_SC_COLUMNS_MASK else form
        if not columns_view.dense_host(MEMBER_F32 if form == PREP_SC_COLUMNS_MASK else MEMBER_I32) or (
                columns_view.rows * columns_view.cols != max(expected, 1)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TotalCountNormalizer member's FIT takes as y its columns: a mask of one float32 "
                        + "word per column of X, or k int32 indices")
        columns = len(seconds) + 1
        n_columns = form  # -1: the mask (the builder's n_columns < 0)
        seconds.append(columns_view.data)
    var request = RowTotalFit(sx.x.copy(), columns, n_columns, w[unsafe_offset=3] != 0.0, w[unsafe_offset=4], median)
    var prog = EncProgram(w[unsafe_offset=6] != 0.0)
    var chain = call[].fit_output == MEMBER_OP_TRANSFORM
    var excl = 0
    var med = 0
    var out = -1
    if chain:
        var both = rowtotal_fit_transform_stage(prog, request, w[unsafe_offset=2], _region(call))
        excl = both.excl
        med = both.median
        out = both.out
    else:
        var plan = rowtotal_fit_stage(prog, request)
        excl = plan.excl
        med = plan.median
    var given = chain and (call[].flags & MEMBER_DST_ARENA) != 0
    if chain and not given and call[].dst.rows * call[].dst.cols != sx.count:
        raise Error("ValueError: the output buffer holds " + String(sx.count) + " values")
    var stays = chain and sx.count > 0 and _kept_by(call, prog, out, sx.count)
    var at = _enc_arena_at(call, prog, given, estimator)
    var host_words = _enc_arena_words(prog, call[].route.flags)
    var output = (call[].dst.data if at == 0 else at + 4 * host_words) if chain else 0
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    _ = len(given_words)  # (lane wiring-rows) the columns' words the run read by address live past it
    _ = len(given_indices)
    var base = _F32P(unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    var target = w[unsafe_offset=2]
    if median:
        var value = base[unsafe_offset=med]
        if value != value:
            raise Error("ValueError: target_sum=None takes the median of the positive row totals, and every row "
                        + "total is zero")
        target = Float64(value)
    slot[].clear()
    slot[].center = List[Float32](length=d, fill=Float32(0))
    if d > 0:
        unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=base.unsafe_offset(excl), count=d)
    slot[].features = d
    slot[].scalars = [Float64(d), target]
    slot[].fitted = True
    if chain:
        if given:
            call[].value = Float64(host_words if prog.out_words > 0 else out)
        elif prog.out_words == 0 and sx.count > 0 and not stays:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=base.unsafe_offset(out), count=sx.count)
    _ = arena^


def _transform_sc_rowtotal(slot: _Slot, call: _Call) raises:
    """The door's `_rowtotal_transform` (`rowtotal_apply_stage`) over the state's EXCL words and the caller's
    current target_sum_ (`call.params` [2] when it passes the kind's words: the door read the field per call), in
    the caller's arena under MEMBER_DST_ARENA (no copy; `call.value` the output's word), else into dst."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dst_rows(call, estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator
                    + " was fitted with " + String(d))
    var target = slot[].scalars[1]
    if call[].params != 0 and call[].param_count == PREP_SC_ROWTOTAL_PARAM_COUNT:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_SC_ROWTOTAL):
            target = given_words[unsafe_offset=2]
    var sx = _ScX(call, d, estimator)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    if not given and call[].dst.rows * call[].dst.cols != sx.count:
        raise Error("ValueError: the output buffer holds " + String(sx.count) + " values")
    var seconds = sx.seconds.copy()
    seconds.append(Int(slot[].center.unsafe_ptr()))
    var prog = EncProgram(slot[].words[6] != 0.0)
    var o = rowtotal_apply_stage(prog, RowTotalApply(sx.x.copy(), len(seconds), target, _region(call)))
    var stays = sx.count > 0 and _kept_by(call, prog, o, sx.count)
    var at = _enc_arena_at(call, prog, given, estimator)
    var host_words = _enc_arena_words(prog, call[].route.flags)
    var output = call[].dst.data if at == 0 else at + 4 * host_words
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if given:
        call[].value = Float64(host_words if prog.out_words > 0 else o)
    elif prog.out_words == 0 and sx.count > 0 and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(o), count=sx.count)
    _ = arena^


# ---------------------------------------------------------------- ClippedStandardScaler (kind 15, lane pyout-w6-L6c)
# The count-data door's `_scale_fit` (one program: X once, the column moments of every gene block, then scale_ =
# x_prep op 102 `std_scale` of the variances; fit_transform chains `scale_apply_at` on the words the fit wrote) and
# `_scale_transform` (`scale_apply_stage` over the fitted mean_ / scale_), the same builders and stages
# (core/prep_scprep_run.mojo). X as `_ScX` (dense owner 0, or the CSR request block's owners 1..3).
@fieldwise_init
struct ScScalePlan(ImplicitlyCopyable, Movable):
    # The arena words of the fit program: the means (then the variances, d words on), the deviations, the output.
    var moments: Int
    var scale: Int
    var out: Int


def _sc_scale_fit_stage(mut prog: EncProgram, x: SpInput, chain: Bool, zero_center: Bool, clip: Bool,
    max_value: Float64, region: Bool) raises -> ScScalePlan:
    """The door's `_scale_fit` program on `prog`: one builder for the member's FIT and the caller's arena size."""
    var d = x.d
    var blk = gene_blocks_begin(prog, x, -1, 1)
    var mo = col_moments_stage(prog, blk, SP_PRE_NONE, False)
    var sc = prog.alloc(d)
    _stage(prog.program, 102, d, mo + d, sc)  # the door's `_scale_of`
    var out = 0
    if chain:
        out = scale_apply_at(prog, blk.x, blk.at, mo, sc,
                             ScaleApply(blk.x.copy(), -1, -1, zero_center, clip, max_value, region))
    return ScScalePlan(mo, sc, out)


def prep_sc_scale_fit_dst_words(x: SpInput, zero_center: Bool, clip: Bool, max_value: Float64, work_on: Bool,
    route_flags: Int) raises -> Int:
    """The arena of ClippedStandardScaler's chained fit_transform program, as `_enc_run` sizes it (its host words
    and non-device scratch; an output in the image's output region is the caller's separate store), built from the
    same builder (one build per fit_transform, no run); 0 past the Int32 bound."""
    var prog = EncProgram(work_on)
    _ = _sc_scale_fit_stage(prog, x, True, zero_center, clip, max_value, (route_flags & PREP_ROUTE_OUT) != 0)
    if prog.host + prog.scratch_size + prog.out_words > _INT32_BOUND:
        return 0
    return _enc_arena_words(prog, route_flags)


def prep_sc_scale_dst_words(n: Int, d: Int, csr: Bool, nnz: Int, clip: Bool, route_flags: Int) -> Int:
    """The arena of `scale_apply_stage` (the door's `_scale_transform`): X (dense, or the CSR buffers), the fitted
    means and deviations, the max_value word (clip), then the output when it is not in the image's output region
    (then the caller's separate store). Pure arithmetic over the builder's allocations; 0 past the Int32 bound."""
    var host = ((n + 1 + nnz + nnz) if csr else n * d) + max(d, 0) + max(d, 0)
    if clip:
        host += 1
    var count = nnz if csr else n * d
    var region = count >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    if host + count > _INT32_BOUND:
        return 0
    return host if region else host + count


def _sc_scale_words(slot: _Slot, call: _Call) -> MutPointer[Float64, MutUntrackedOrigin]:
    # The option words a call reads: the caller's current five when it passes them (the door read zero_center and
    # max_value per call), else the state's.
    if call[].params != 0 and call[].param_count == PREP_SC_SCALE_PARAM_COUNT:
        var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given[unsafe_offset=0] == Float64(PREP_KIND_SC_SCALE):
            return given
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))


#: The count-data door's refusal of a centred transform of a sparse X, word for word
#: (bindings/prep_scprep_native_door.mojo:419-420, :436-437).
comptime _SC_SCALE_SPARSE_CENTER: StaticString = "ValueError: zero_center=True makes a sparse X dense (every zero becomes -mean / std); pass zero_center=False to keep it sparse, or a dense X"


def _fit_sc_scale(slot: _Slot, call: _Call) raises:
    """The door's `_scale_fit` program (with `fit_output` TRANSFORM the chained apply: in the caller's arena under
    MEMBER_DST_ARENA, `call.value` the output's word; an output in the image's output region in the caller's
    separate store `dst`): mean_, var_ and the deviations kept; n_samples_seen_ X's rows. The door's refusals (fewer
    than two rows; a sparse X with zero_center for fit_transform) are the caller's UNPACK."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0 or (call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ClippedStandardScaler member's FIT takes X only: no sample weights, and fit_output 0 or TRANSFORM")
    var d = call[].x.cols
    var sx = _ScX(call, d, estimator)
    var w = _sc_scale_words(slot, call)
    var chain = call[].fit_output == MEMBER_OP_TRANSFORM
    if chain and sx.csr and w[unsafe_offset=1] != 0.0:
        # the door's fit_transform refusal (bindings/prep_scprep_native_door.mojo:417-420), before the one program;
        # lane sparse moved it into core for the C library's CSR X
        raise Error(_SC_SCALE_SPARSE_CENTER)
    var prog = EncProgram(w[unsafe_offset=4] != 0.0)
    var plan = _sc_scale_fit_stage(prog, sx.x, chain, w[unsafe_offset=1] != 0.0, w[unsafe_offset=2] != 0.0, w[unsafe_offset=3],
                                   _region(call))
    var given = chain and (call[].flags & MEMBER_DST_ARENA) != 0
    if chain and not given and call[].dst.rows * call[].dst.cols != sx.count:
        raise Error("ValueError: the output buffer holds " + String(sx.count) + " values")
    var stays = chain and sx.count > 0 and _kept_by(call, prog, plan.out, sx.count)
    var at = _enc_arena_at(call, prog, given, estimator, True)
    # An output in the output region goes to the caller's separate store (`dst`, no arena); a host-word output
    # stays in the arena (`call.value` its word) or is copied to `dst`.
    var output = call[].dst.data if chain and at == 0 else 0
    if given and prog.out_words > 0:
        raise Error("mojolearn: internal error (please report it): a ClippedStandardScaler fit_transform with its output in the output region takes "
                    + "the caller's separate store as dst (no MEMBER_DST_ARENA)")
    var arena = _enc_run(call, prog, sx.seconds, output, True, at)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var base = _F32P(unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    slot[].clear()
    slot[].center = List[Float32](length=d, fill=Float32(0))
    slot[].extra = List[Float32](length=d, fill=Float32(0))
    slot[].scale = List[Float32](length=d, fill=Float32(0))
    if d > 0:
        unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=base.unsafe_offset(plan.moments), count=d)
        unsafe_memcpy(dest=slot[].extra.unsafe_ptr(), src=base.unsafe_offset(plan.moments).unsafe_offset(d), count=d)
        unsafe_memcpy(dest=slot[].scale.unsafe_ptr(), src=base.unsafe_offset(plan.scale), count=d)
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(sx.n)]
    slot[].fitted = True
    if chain:
        if given:
            call[].value = Float64(plan.out)
        elif prog.out_words == 0 and sx.count > 0 and not stays:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=base.unsafe_offset(plan.out), count=sx.count)
    _ = arena^


def _transform_sc_scale(slot: _Slot, call: _Call) raises:
    """The door's `_scale_transform` (`scale_apply_stage`) over the state's mean_ and deviations with the caller's
    current options, in the caller's arena under MEMBER_DST_ARENA (no copy; `call.value` the output's word), else
    into `dst` (an output in the image's output region written there directly)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dst_rows(call, estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator
                    + " was fitted with " + String(d))
    var w = _sc_scale_words(slot, call)
    var sx = _ScX(call, d, estimator)
    if sx.csr and w[unsafe_offset=1] != 0.0:
        raise Error(_SC_SCALE_SPARSE_CENTER)  # the door's `_scale_transform` refusal (lane sparse: moved into core)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    if not given and call[].dst.rows * call[].dst.cols != sx.count:
        raise Error("ValueError: the output buffer holds " + String(sx.count) + " values")
    var seconds = sx.seconds.copy()
    seconds.append(Int(slot[].center.unsafe_ptr()))
    seconds.append(Int(slot[].scale.unsafe_ptr()))
    var prog = EncProgram(w[unsafe_offset=4] != 0.0)
    var o = scale_apply_stage(prog, ScaleApply(sx.x.copy(), len(seconds) - 1, len(seconds), w[unsafe_offset=1] != 0.0, w[unsafe_offset=2] != 0.0,
                                               w[unsafe_offset=3], _region(call)))
    var stays = sx.count > 0 and _kept_by(call, prog, o, sx.count)
    var at = _enc_arena_at(call, prog, given, estimator, True)
    if given and prog.out_words > 0:
        raise Error("mojolearn: internal error (please report it): a ClippedStandardScaler transform with its output in the output region takes the "
                    + "caller's separate store as dst (no MEMBER_DST_ARENA)")
    var output = call[].dst.data if at == 0 else 0
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if given:
        call[].value = Float64(o)
    elif prog.out_words == 0 and sx.count > 0 and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(o), count=sx.count)
    _ = arena^


# ---------------------------------------------------------------- RegressOut (kind 16, lane pyout-w6-L6d)
# The count-data door's `_regress_fit` (one program: the covariates' column statistics and standardization, the
# normal equations' pseudo-inverse, X centred in the residual block, every gene's coefficients; fit_transform the
# residuals in the same program) and `_regress_transform` (`regress_apply_stage` over the fitted words), the same
# builders and stages (core/prep_scprep_run.mojo). X as `_ScX` (dense owner 0, or the CSR request block's
# owners 1..3); the covariates the second gathered input (`_ScCov`, owner len(seconds) after X's). The residuals are
# dense n x d (a CSR X densified by the stage), as the door returned them.
struct _ScCov(Movable):
    """RegressOut's covariates (PREP_KIND_SC_REGRESS's note): `call.y` the whole dense host float32 base (rows x
    `k`), `index` their fold's rows (this kind's `call.weights`; rows 0: the whole base)."""
    var k: Int
    var index: MemberMatrix

    def __init__(out self, call: _Call, n: Int, estimator: String) raises:
        _dense(call[].y, "the covariates", estimator)
        self.k = call[].y.cols
        self.index = call[].weights
        if self.index.rows > 0 and not ((self.index.dtype == MEMBER_I32 or self.index.dtype == MEMBER_I64)
                                        and self.index.cols == 1 and self.index.dense_host(self.index.dtype)):
            raise Error("mojolearn: internal error (please report it): a " + estimator + " member reads the covariates' fold rows as a dense host "
                        + "int32 / int64 vector")
        # The door's `_Cov` refusals (its UNPACK makes them first; here for a caller that did not), in its words.
        var rows = self.index.rows if self.index.rows > 0 else call[].y.rows
        if rows != n:
            raise Error("ValueError: X has " + String(n) + " rows but the covariates have " + String(rows))
        if self.k < 1:
            raise Error("ValueError: RegressOut needs at least one covariate column")


def prep_sc_regress_fit_dst_words(x: SpInput, k: Int, work_on: Bool, route_flags: Int) raises -> Int:
    """The arena of RegressOut's fit_transform program (`regress_fit_stage` with the residuals), as `_enc_run` sizes
    it (its host words and non-device scratch; residuals in the image's output region are the caller's separate
    store), built from the same builder the FIT runs (one build per fit_transform, no run); 0 past the Int32
    bound (the member refuses in the door's words first)."""
    var prog = EncProgram(work_on)
    _ = regress_fit_stage(prog, RegressFit(x.copy(), 4 if x.csr else 1, k, True, (route_flags & PREP_ROUTE_OUT) != 0))
    if prog.host + prog.scratch_size + prog.out_words > _INT32_BOUND:
        return 0
    return _enc_arena_words(prog, route_flags)


def prep_sc_regress_dst_words(n: Int, d: Int, csr: Bool, nnz: Int, k: Int, work_on: Bool, route_flags: Int) -> Int:
    """The arena of `regress_apply_stage` (the door's `_regress_transform`): the covariates (n x k), the fitted
    covariate means and deviations (k each), means (d) and coefficients (k x d), the standardized covariates (device
    scratch under the work change), X (dense, or the CSR buffers), then the n x d residuals when they are not in the
    image's output region (then the caller's separate store). Pure arithmetic over the builder's allocations; 0
    past the Int32 bound."""
    var host = max(n * k, 0) + max(k, 0) + max(k, 0) + max(d, 0) + max(k * d, 0)
    var scratch = 0
    if work_on and n * k < SCRATCH_SPAN:
        scratch = max(n * k, 0)
    else:
        host += max(n * k, 0)
    host += (n + 1 + nnz + nnz) if csr else max(n * d, 0)
    var count = n * d
    var region = count >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    if not region:
        host += max(count, 0)
    if host + scratch + (count if region else 0) > _INT32_BOUND:
        return 0
    var device_scratch = scratch > 0 and (route_flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    return host + (0 if device_scratch else scratch)


def _fit_sc_regress(slot: _Slot, call: _Call) raises:
    """The door's `_regress_fit` program (with `fit_output` TRANSFORM the residuals in the same program: in the
    caller's arena under MEMBER_DST_ARENA, `call.value` their word; in the image's output region the caller's
    separate store `dst`): covariate_mean_, covariate_scale_, mean_ and the k x d coefficients kept. The door's
    refusals (the covariates' presence, form, rows and columns) are the caller's UNPACK (`_ScCov` repeats the ones
    a member can see)."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a RegressOut member's FIT takes X and its covariates, and fit_output 0 or TRANSFORM")
    var d = call[].x.cols
    var sx = _ScX(call, d, estimator)
    var cov = _ScCov(call, sx.n, estimator)
    var k = cov.k
    var residuals = call[].fit_output == MEMBER_OP_TRANSFORM
    var seconds = sx.seconds.copy()
    seconds.append(call[].y.data)
    var cov_owner = len(seconds)
    var prog = EncProgram(slot[].words[1] != 0.0)
    var plan = regress_fit_stage(prog, RegressFit(sx.x.copy(), cov_owner, k, residuals,
                                                  _region(call)))
    var count = sx.n * d
    var given = residuals and (call[].flags & MEMBER_DST_ARENA) != 0
    if residuals and not given:
        _dense(call[].dst, "the output buffer", estimator)
        if call[].dst.rows * call[].dst.cols != count:
            raise Error("ValueError: the output buffer holds " + String(count) + " values")
    var at = _enc_arena_at(call, prog, given, estimator, True)
    if given and prog.out_words > 0:
        raise Error("mojolearn: internal error (please report it): a RegressOut fit_transform with its residuals in the output region takes the "
                    + "caller's separate store as dst (no MEMBER_DST_ARENA)")
    # Residuals in the output region go to the caller's separate store (`dst`, no arena); host-word residuals stay
    # in the arena (`call.value` their word) or are copied to `dst`.
    var output = call[].dst.data if residuals and at == 0 else 0
    var arena = _enc_run_gathered(call, prog, seconds, output, True, at, cov_owner, cov.index)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var base = _F32P(unsafe_from_address=at if at != 0 else Int(arena.unsafe_ptr()))
    slot[].clear()
    slot[].center = List[Float32](length=k, fill=Float32(0))
    slot[].scale = List[Float32](length=k, fill=Float32(0))
    slot[].extra = List[Float32](length=d, fill=Float32(0))
    slot[].anchor = List[Float32](length=k * d, fill=Float32(0))
    unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=base.unsafe_offset(plan.cmean), count=k)
    unsafe_memcpy(dest=slot[].scale.unsafe_ptr(), src=base.unsafe_offset(plan.cstd), count=k)
    if d > 0:
        unsafe_memcpy(dest=slot[].extra.unsafe_ptr(), src=base.unsafe_offset(plan.xmean), count=d)
        unsafe_memcpy(dest=slot[].anchor.unsafe_ptr(), src=base.unsafe_offset(plan.coef), count=k * d)
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(k)]
    slot[].fitted = True
    if residuals:
        if given:
            call[].value = Float64(plan.out)
        elif prog.out_words == 0 and count > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=base.unsafe_offset(plan.out), count=count)
    _ = arena^


def _transform_sc_regress(slot: _Slot, call: _Call) raises:
    """The door's `_regress_transform` (`regress_apply_stage`) over the state's fitted words and the caller's
    covariates, in the caller's arena under MEMBER_DST_ARENA (no copy; `call.value` the residuals' word), else into
    `dst` (residuals in the image's output region written there directly)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dense(call[].dst, "the output buffer", estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator
                    + " was fitted with " + String(d))
    var k = Int(slot[].scalars[1])
    var sx = _ScX(call, d, estimator)
    var cov = _ScCov(call, sx.n, estimator)
    if cov.k != k:
        raise Error("ValueError: the covariates have " + String(cov.k) + " columns, RegressOut was fitted with "
                    + String(k))
    var count = sx.n * d
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    if not given and call[].dst.rows * call[].dst.cols != count:
        raise Error("ValueError: the output buffer holds " + String(count) + " values")
    var seconds = sx.seconds.copy()
    seconds.append(call[].y.data)
    var cov_owner = len(seconds)
    seconds.append(Int(slot[].center.unsafe_ptr()))
    seconds.append(Int(slot[].scale.unsafe_ptr()))
    seconds.append(Int(slot[].extra.unsafe_ptr()))
    seconds.append(Int(slot[].anchor.unsafe_ptr()))
    var prog = EncProgram(slot[].words[1] != 0.0)
    var o = regress_apply_stage(prog, RegressApply(sx.x.copy(), cov_owner, k, cov_owner + 1, cov_owner + 2,
                                                   cov_owner + 3, cov_owner + 4,
                                                   _region(call)))
    var at = _enc_arena_at(call, prog, given, estimator, True)
    if given and prog.out_words > 0:
        raise Error("mojolearn: internal error (please report it): a RegressOut transform with its residuals in the output region takes the caller's "
                    + "separate store as dst (no MEMBER_DST_ARENA)")
    var output = call[].dst.data if at == 0 else 0
    var arena = _enc_run_gathered(call, prog, seconds, output, True, at, cov_owner, cov.index, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if given:
        call[].value = Float64(o)
    elif prog.out_words == 0 and count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(o), count=count)
    _ = arena^


# ---------------------------------------------------------------- HighlyVariableGenes (kind 17, lane pyout-w6-L6d)
# The count-data door's `_hvg_fit` (one program per flavor: seurat / cell_ranger the batch moments and the
# dispersion stages; seurat_v3 the moments with the whole-data segment, the loess, the clipped sums and the
# selection; both then the kept-column tables) and `_hvg_transform` (`select_dense_stage` over `_keep_idx`, or
# `select_csr_stage` over `_keep_inv`), the same builders and stages (core/prep_scprep_run.mojo). fit_transform
# is FIT then TRANSFORM, two programs, as the door's (the transform's size is the fit's result); the door's own
# scope keeps X's device copy across the two.
def _hvg_i32_block(base: _F32P, offset: Int, count: Int) -> List[Float32]:
    # `count` int32 words of the arena at `offset`, kept as they are in a float32 slot (the door's `_take_i32` words).
    var words = List[Float32](unsafe_uninit_length=count)  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=base.unsafe_offset(offset), count=count)
    return words^


def _hvg_f32_block(base: _F32P, offset: Int, count: Int) -> List[Float32]:
    # `count` float32 words of the arena at `offset` (the door's `_take1` words).
    var words = List[Float32](unsafe_uninit_length=count)  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=base.unsafe_offset(offset), count=count)
    return words^


def _fit_sc_hvg(slot: _Slot, call: _Call) raises:
    """The door's `_hvg_fit` program of the flavor in words [1] over X (`_ScX`) and the batch codes (`call.y`),
    every reported vector and the kept-column tables kept. The door's parameter refusals, X's admission, the
    fewer-than-two-rows refusal and the batches' encoding and row count are the caller's UNPACK."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].weights.rows > 0 or (call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a HighlyVariableGenes member's FIT takes X and its batch codes: no sample weights, "
                    + "and fit_output 0 or TRANSFORM")
    var d = call[].x.cols
    var sx = _ScX(call, d, estimator)
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var flavor = Int(w[unsafe_offset=1])
    var n_top = Int(w[unsafe_offset=2])
    var n_bins = Int(w[unsafe_offset=3])
    var batches = Int(w[unsafe_offset=9])
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 1:
        # The C / Mojo adapters' fit (core/member_host_door.mojo `_fit_steps`, spec C42): the batch count is the
        # class count of the labels the core encoded into `call.y`, handed as fit option word 0
        # (core/schema/prep.json HighlyVariableGenes "classes_option": 0), because a NEW word cannot be written after
        # NEW. The Python door writes it into NEW word 9 and never sets MEMBER_FIT_OPTIONS here (lane fam2-f).
        batches = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0])
    var seconds = sx.seconds.copy()
    var co = -1
    if call[].y.rows > 0:
        if not call[].y.dense_host(MEMBER_I32) or call[].y.rows * call[].y.cols != sx.n:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a HighlyVariableGenes member reads y, the batch codes, as one dense host "
                        + "int32 word per row of X")
        seconds.append(call[].y.data)
        co = len(seconds)
    elif batches != 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a HighlyVariableGenes member with several batches reads their codes as y")
    var prog = EncProgram(w[unsafe_offset=10] != 0.0)
    var blk = gene_blocks_begin(prog, sx.x, co, batches)
    var means = 0
    var spread = 0
    var norm = 0
    var rank = -1
    var hv = 0
    var nbatches = -1
    var keep = KeepPlanCopy(0, 0, 0)
    if flavor != SP_SEURAT_V3:
        var pre = SP_PRE_EXPM1 if flavor == SP_SEURAT else SP_PRE_NONE
        var mo = col_moments_stage(prog, blk, pre, False)
        var cuts: List[Float64] = [w[unsafe_offset=5], w[unsafe_offset=6], w[unsafe_offset=7], w[unsafe_offset=8]]
        var plan = hvg_dispersion_stage(prog, HvgDispersion(d, batches, flavor, n_bins if flavor == SP_SEURAT else 20,
                                                            mo, mo + batches * d, n_top, cuts^))
        var kp = keep_stage(prog, d, plan.hv)
        keep = KeepPlanCopy(kp.idx, kp.inv, kp.count)
        means = plan.means
        spread = plan.disp
        norm = plan.disp_norm
        hv = plan.hv
        nbatches = plan.nbatches
    else:
        var segments = batches + 1
        var mo = col_moments_stage(prog, blk, SP_PRE_NONE, True)
        var vo = mo + segments * d
        var lp = hvg_v3_loess_stage(prog, HvgV3Loess(d, batches, mo, vo, blk.start, w[unsafe_offset=4]))
        var so = col_clipped_stage(prog, blk, lp.clip)
        var sel = hvg_v3_select_stage(prog, HvgV3Select(d, batches, mo, lp.regstd, so, so + batches * d, lp.ncnt,
                                                        n_top))
        var kp = keep_stage(prog, d, sel.hv)
        keep = KeepPlanCopy(kp.idx, kp.inv, kp.count)
        # the whole-data moments (the segment after the batches)
        means = mo + batches * d
        spread = vo + batches * d
        norm = sel.varnorm
        rank = sel.rank
        hv = sel.hv
        nbatches = sel.nbatches
    var arena = _enc_run(call, prog, seconds, 0, True)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var base = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    var k = _iword(arena, keep.count)
    slot[].clear()
    slot[].center = _hvg_f32_block(base, means, d)
    slot[].scale = _hvg_f32_block(base, spread, d)
    slot[].extra = _hvg_f32_block(base, norm, d)
    slot[].anchor = _hvg_f32_block(base, rank, d) if rank >= 0 else List[Float32]()
    slot[].anchor_kind = _hvg_i32_block(base, hv, d)
    slot[].groups_words = _hvg_i32_block(base, nbatches, d) if nbatches >= 0 else List[Float32]()
    slot[].inf_words = _hvg_i32_block(base, keep.idx, max(k, 1))
    slot[].drop_idx = _hvg_i32_block(base, keep.inv, d)
    _ = arena^
    slot[].features = d
    slot[].scalars = [Float64(d), Float64(k)]
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        # fit_transform in one call (lane fam2-f): the C / Mojo adapters' FIT with fit_output TRANSFORM (the schema's
        # fit_transform method) runs the transform body over the same X after the fit, as the Python door's two
        # calls do; the Python door never sets fit_output here.
        _transform_sc_hvg(slot, call)


@fieldwise_init
struct KeepPlanCopy(ImplicitlyCopyable, Movable):
    # The arena words of `keep_stage`'s tables (core/prep_scprep_run.mojo KeepPlan), held across the flavors.
    var idx: Int
    var inv: Int
    var count: Int


def prep_sc_hvg_dense_dst_words(n: Int, d: Int, k: Int, route_flags: Int) -> Int:
    """The arena of `select_dense_stage` (the door's dense `_hvg_transform`): X, the k kept column numbers, then the
    n x k output when it is not in the image's output region (then the caller's separate store). Pure arithmetic
    over the builder's allocations; 0 past the Int32 bound."""
    var host = max(n * d, 0) + max(k, 0)
    var count = n * k
    var region = count >= OUT_MIN_WORDS and (route_flags & PREP_ROUTE_OUT) != 0
    if host + count > _INT32_BOUND:
        return 0
    return host if region else host + count


def prep_sc_hvg_csr_dst_words(n: Int, d: Int, nnz: Int, work_on: Bool, route_flags: Int) -> Int:
    """The arena of `select_csr_stage` (the door's CSR `_hvg_transform`): X's three buffers, the d renumbering
    words, the row counts and the scan's block words (device scratch under the work change), then the result's
    indptr (n + 1), indices and data (max(nnz, 1) each). Pure arithmetic over the builder's allocations; 0 past the
    Int32 bound."""
    var host = (n + 1 + max(nnz, 0) + max(nnz, 0)) + max(d, 0)
    var scratch = 0
    if work_on and n < SCRATCH_SPAN:
        scratch += max(n, 0)
    else:
        host += max(n, 0)
    var part = sp_scan_blocks(n) + 1
    if work_on and scratch + part < SCRATCH_SPAN:
        scratch += part
    else:
        host += part
    host += (n + 1) + max(nnz, 1) + max(nnz, 1)
    if host + scratch > _INT32_BOUND:
        return 0
    var device_scratch = scratch > 0 and (route_flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    return host + (0 if device_scratch else scratch)


def _transform_sc_hvg(slot: _Slot, call: _Call) raises:
    """The door's `_hvg_transform`: a dense X's kept columns (`select_dense_stage` over the state's k `_keep_idx`
    words; in the caller's arena under MEMBER_DST_ARENA, `call.value` the output's word, else into `dst`), or a CSR
    X's (`select_csr_stage` over the d `_keep_inv` words, in the caller's arena only: `call.value` the result's
    indptr word). Lane sparse2: a CSR X with no arena and a result list (`call.result_sink`, the C library's
    sparse RESULT, WIRE_WAVE1_CONTRACT.md A3.6) runs in the member's own arena and answers the result as the fields
    data / indices / indptr / shape (core/sparse_result.mojo), the same stage and words the door's arena holds."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    # lane sparse2: one compare chain per call (the flags and the sink word); a dense X never takes it
    var to_result = ((call[].flags & MEMBER_X_CSR) != 0 and (call[].flags & MEMBER_DST_ARENA) == 0
                     and call[].result_sink != 0)
    if not to_result:
        _dst_rows(call, estimator)
    var d = slot[].features
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator
                    + " was fitted with " + String(d))
    var k = Int(slot[].scalars[1])
    var sx = _ScX(call, d, estimator)
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    var seconds = sx.seconds.copy()
    var prog = EncProgram(slot[].words[10] != 0.0)
    if sx.csr:
        if len(slot[].drop_idx) < d:
            # `_keep_inv` shorter than the d words the door's stage read (an import that could not take it).
            raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
        if not given and not to_result:
            raise Error("mojolearn: internal error (please report it): a HighlyVariableGenes transform of a CSR X runs in the caller's arena "
                        + "(MEMBER_DST_ARENA) or answers a result (call.result_sink)")
        seconds.append(Int(slot[].drop_idx.unsafe_ptr()))
        var plan = select_csr_stage(prog, sx.x, len(seconds))
        var at = _enc_arena_at(call, prog, given, estimator)
        var arena = _enc_run(call, prog, seconds, 0, True, at, Int(slot))
        _ = len(prog.consts_f)  # the program's own input words live past the run
        if to_result:
            # the member's own arena (`at` 0): the result's indptr (n + 1), indices and data words at the plan's
            # words, read as the door's PACK reads its arena (int32 index words, float32 values)
            var base = Int(arena.unsafe_ptr())
            sparse_csr_result(call[].result_sink, sx.n, k, base + plan.indptr * 4, base + plan.indices * 4,
                              base + plan.data * 4)
        else:
            call[].value = Float64(plan.indptr)
        _ = arena^
        return
    if len(slot[].inf_words) < k:
        # `_keep_idx` shorter than the k words the door's stage read.
        raise Error("RuntimeError: mojolearn: a fitted attribute does not match the fitted sizes")
    var count = sx.n * k
    if not given and call[].dst.rows * call[].dst.cols != count:
        raise Error("ValueError: the output buffer holds " + String(count) + " values")
    if k == 0 and not given:
        return  # no gene kept: the (n, 0) answer holds nothing to write (X was checked above)
    seconds.append(Int(slot[].inf_words.unsafe_ptr()))
    var o = select_dense_stage(prog, sx.x, len(seconds), k, _region(call))
    var stays = count > 0 and _kept_by(call, prog, o, count)
    var at = _enc_arena_at(call, prog, given, estimator, True)
    if given and prog.out_words > 0:
        raise Error("mojolearn: internal error (please report it): a HighlyVariableGenes transform with its output in the output region takes the "
                    + "caller's separate store as dst (no MEMBER_DST_ARENA)")
    var output = call[].dst.data if at == 0 else 0
    var arena = _enc_run(call, prog, seconds, output, True, at, Int(slot))
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if given:
        call[].value = Float64(o)
    elif prog.out_words == 0 and count > 0 and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(o), count=count)
    _ = arena^


# ---------------------------------------------------------------- LabelEncoder (kind 18, lane pyout-w6-L6e)
# The public LabelEncoder runs this kind (bindings/prep_labels_native_door.mojo, section "LabelEncoder on the Prep
# member"; the door's own routes named below are recoverable at 62fa0d0cbb). The buffer routes: the three
# numeric label-buffer programs the door ran through its EncProg, the same builders (core/prep_labels_prog_run.mojo)
# with the same owners (the label buffer, then the fitted class words), in the caller's arena (MEMBER_DST_ARENA) so
# the adapter's PACK keeps the door's `_take_words` view of a mapped arena; an output in the image's output region
# goes to the caller's separate store (`dst`, no MEMBER_DST_ARENA), as RegressOut's.
#   FIT        door `_label_fit_run` :355 (`lab_fit_stage`): the presence program when the caller asks for it, else the
#              sort and run scan; with fit_output TRANSFORM each label's int32 code. The door's None (the presence
#              BAD flag, no class, or a NaN last class) is `call.value` = -1 and the state stays unfitted (the caller
#              runs the sort program next, or the label input step, as the door's `_label_fit_device` :380 and
#              `_fit_labels` :881 do); else CENTER = the K class words and `call.value` the codes' word.
#   TRANSFORM  door `_le_transform_device` :938 (`lab_transform_stage`): an unknown label (a set per-chunk flag) is
#              `call.value` = -1 (the door's None: the label input step names the refusal), else the codes' word.
#   INVERSE    door `_le_inverse_device` :1034 (`lab_inverse_stage`): a code outside the classes refuses in the door's
#              words; else `call.value` the 64-bit class words' arena word.
# `call.x` = the label buffer's raw words (rows = labels, cols = words per label: 1 or 2); `call.value` IN = the
# lab_load kind (0 f4, 1 i4, 2 u4, 3 i8, 4 f8) + PREP_LABEL_PRESENT (fit: the presence program) + PREP_LABEL_INTS
# (inverse: int classes). State: CENTER the K float32 class words; scalars [K, 1.0 for float labels].
#   WORDS (`call.value` + PREP_LABEL_WORDS; `call.x` the n Float64 label values the caller read from a Python list,
#              `_numeric_label_words` :395, read in place): FIT = the door's `_label_classes` :467 numeric branch
#              (`_fit_category_words` -> prep_encode_native_door.mojo `_cat_fit` :323 / `_cat_fit_try` / `_cat_fit_pack`
#              :818 over one column of program-owned words: the packed route words[2] - 1 first when >= 0, a packed
#              result that did not hold the values runs the fallback route words[3]); PREP_LABEL_INTS = every label
#              integral (the float flag of the scalars). TRANSFORM = the door's list program (`_le_transform`
#              :1021-1031, `lab_list_transform_stage`): an unknown label refused in the door's words.
#   TEXT (`call.value` + PREP_LABEL_TEXT; `call.x.data` the address of the caller's `StrTable` of the labels'
#              code points, `_text_labels` :673, read in place, never written; kind-local: the same source and
#              layout in every image that links this member): FIT = the door's `_text_fit` :696 (`str_unique_into`'s
#              native work, each label's int32 code into `dst`, n words), the classes' code points kept as the
#              state's CLASS TABLE; TRANSFORM = the door's `_text_codes` :718 over the held table (the door re-read
#              the classes from `_classes` on every call): codes into `dst`, `call.value` the unseen count, the
#              first five unseen rows into `call.y` (5 Int words); no table (classes not all str) -> -1 (the door's
#              None).
#   OBJECT (`call.value` + PREP_LABEL_OBJECT): FIT of classes the caller ordered (the door's ORDER RULE,
#              `_sorted_classes`, a Python step): `call.out_cols` = K; with PREP_LABEL_TEXT too, `call.x.data` the
#              `StrTable` of the K str classes (each class one row), kept as the CLASS TABLE.
# CLASS TABLE: EXTRA the classes' code points (UInt32 bits), SCALE their starts, ANCHOR their lengths (Int32 bits);
# scalars [K, form]: form 0 int labels, 1 float labels, 2 str classes (a table), 3 other classes.
# PREP_KIND_LABEL (18): core/prep_kinds.mojo
comptime PREP_LABEL_PARAM_COUNT = 4  # [18, the work region word, the packed category route + 1 (0: none), the fallback]
comptime PREP_LABEL_PRESENT = 8
comptime PREP_LABEL_INTS = 16
comptime PREP_LABEL_WORDS = 32
comptime PREP_LABEL_TEXT = 64
comptime PREP_LABEL_OBJECT = 128
# LabelBinarizer on kind 18 (lane L6f; the same fitted class state as LabelEncoder's, its fit is LabelEncoder's).
# TRANSFORM with PREP_LABEL_BINARIZE: the dense label_binarize output (n, W) int32 of the door's `_lb_transform`
# (bindings/prep_labels_native_door.mojo at 774fab9e82, :1561ff), from the labels' float codes: the label buffer
# among the class words (no form bit: `lab_binarize_buffer_stage`), the held 'U' CLASS TABLE (+ TEXT: the codes
# `_text_codes(..., as_float=True)` made natively, then `lab_binarize_codes_stage` over them; no table: -1, the
# door's None), numeric list values among the class words (+ WORDS: LAB_CODES_LOOKUP), a float32 code buffer
# (+ PREP_LABEL_CODES: LAB_CODES_BUFFER, the door's `_str_codes` result) or n Float64 code words (+ CODES + WORDS:
# LAB_CODES_WORDS, the door's `_object_code_words`). PREP_LABEL_INDICATOR: `lab_indicator_stage` over the
# caller's float32 (n, K) indicator. The words after the NEW words: [K, W, neg_label, pos_label].
# INVERSE with PREP_LABEL_UNBINARIZE: the door's `_lb_inverse` program (`lab_unbinarize_stage`) over X (owner 0,
# the door's `own_x`): words [target, K, W, threshold]; + PREP_LABEL_GATHER (numeric classes, not multilabel:
# the class words gathered, doubled for one class as the door's table) and + PREP_LABEL_INTS. `call.value` OUT:
# the result's arena word (OUT_MARK: the output region).
comptime PREP_LABEL_BINARIZE = 256
comptime PREP_LABEL_INDICATOR = 512
comptime PREP_LABEL_CODES = 1024
comptime PREP_LABEL_UNBINARIZE = 2048
comptime PREP_LABEL_GATHER = 4096
comptime PREP_LABEL_BIN_WORDS = 4
# MultiLabelBinarizer on kind 18 (lane L6f; its fit is LabelEncoder's forms over its flat labels): TRANSFORM with
# PREP_LABEL_ROWS (+ the label kind: the door's `_mlb_transform_flat`) or PREP_LABEL_SCATTER (+ CODES / WORDS: its
# ragged route), words [K, rows] after the NEW words (`_mlb_label`).
comptime PREP_LABEL_ROWS = 8192
comptime PREP_LABEL_SCATTER = 16384
comptime _LabelTablePtr = MutPointer[StrTable, MutUntrackedOrigin]
#: THE TABLE'S LAYOUT WORD (audit L6f): a caller hands its `StrTable` by address with `call.x.cols` = ITS image's
#: `size_of[StrTable]()` (this constant, evaluated where the caller is compiled); the member compares it with its
#: own before reading the struct, as `member_call_from_spans` compares MemberCall's layout word. The adapter and the
#: member may be two binaries (the Prep member is resolved by family and route): the same source, read only.
comptime PREP_LABEL_TABLE_LAYOUT = size_of[StrTable]()


def _label_table_of(call: _Call) raises -> _LabelTablePtr:
    # The caller's label table, after its layout word.
    if call[].x.cols != PREP_LABEL_TABLE_LAYOUT or call[].x.data == 0:
        raise Error("mojolearn: internal error (please report it): the caller's label table layout differs (mixed binary versions)")
    return _LabelTablePtr(unsafe_from_address=call[].x.data)


def _label_table_keep(slot: _Slot, rows: StrTable, firsts: List[Int]):
    # The CLASS TABLE from the rows `firsts` of `rows` (one class each, in class order): once per fit.
    var k = len(firsts)
    var total = 0
    for c in range(k):  # driver-loop: over the distinct classes
        total += rows.lengths[firsts[c]]
    var points = List[UInt32](length=max(total, 1), fill=UInt32(0))
    slot[].scale = List[Float32](length=k, fill=Float32(0))
    slot[].anchor = List[Float32](length=k, fill=Float32(0))
    var starts = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].scale.unsafe_ptr()))
    var lengths = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].anchor.unsafe_ptr()))
    var at = 0
    var known = StrTable()
    known.starts = List[Int](capacity=k)
    known.lengths = List[Int](capacity=k)
    for c in range(k):  # driver-loop: over the distinct classes (one code-point run each)
        var row = firsts[c]
        var length = rows.lengths[row]
        if length > 0:
            unsafe_memcpy(dest=points.unsafe_ptr().unsafe_offset(at), src=rows.points.unsafe_ptr().unsafe_offset(rows.starts[row]), count=length)
        starts[unsafe_offset=c] = Int32(at)
        lengths[unsafe_offset=c] = Int32(length)
        known.starts.append(at)
        known.lengths.append(length)
        at += length
    slot[].extra = List[Float32](length=max(total, 1), fill=Float32(0))
    unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].extra.unsafe_ptr())),
                  src=points.unsafe_ptr(), count=max(total, 1))
    # THE LOOKUP FORM, ONCE PER FIT (lane M-PREP; loop-prep's kept item): the table as the lookup reads it and its
    # sorted classes, which every TEXT transform read again (a copy of the table and a sort of the K classes per call,
    # `_label_table` + `str_classes`, both deleted from the call path). The exported blocks above stay the adapter's.
    known.points = points^
    slot[].label_lookup = str_classes(known, k)
    slot[].label_table = known^


def _fit_label_text(slot: _Slot, call: _Call) raises:
    """The TEXT fit (module note above): the door's `_text_fit` :696."""
    var rows = _label_table_of(call)
    var n = len(rows[].starts)
    if call[].dst.rows * call[].dst.cols != n or call[].dst.dtype != MEMBER_I32:
        raise Error("mojolearn: internal error (please report it): a LabelEncoder text fit writes one int32 code per label into dst")
    var firsts = _str_unique_native(rows[], n, call[].dst.data)
    slot[].clear()
    _label_table_keep(slot, rows[], firsts)
    var K = len(firsts)
    slot[].features = K
    slot[].scalars = [Float64(K), 2.0]
    slot[].fitted = True
    call[].value = 0.0


def _fit_label_object(slot: _Slot, call: _Call) raises:
    """The OBJECT fit (module note above): K classes ordered by the caller; their table when every one is a str."""
    var K = call[].out_cols
    if K < 0:
        raise Error("mojolearn: internal error (please report it): a LabelEncoder object fit takes its class count in out_cols")
    slot[].clear()
    var form = 3.0
    if (Int(call[].value) & PREP_LABEL_TEXT) != 0:
        var rows = _label_table_of(call)
        if len(rows[].starts) != K:
            raise Error("mojolearn: internal error (please report it): a LabelEncoder object fit's class table holds one row per class")
        var firsts = List[Int](capacity=K)
        for c in range(K):  # driver-loop: over the classes (each its own row)
            firsts.append(c)
        _label_table_keep(slot, rows[], firsts)
        form = 2.0
    slot[].features = K
    slot[].scalars = [Float64(K), form]
    slot[].fitted = True
    call[].value = 0.0


def _transform_label_text(slot: _Slot, call: _Call) raises:
    """The TEXT transform (module note above): the door's `_text_codes` :718 over the held CLASS TABLE."""
    var K = Int(slot[].scalars[0])
    if Int(slot[].scalars[1]) != 2 or K == 0:
        call[].value = -1.0  # the door's None: a class is not a str (or none): the label input step
        return
    var rows = _label_table_of(call)
    var n = len(rows[].starts)
    if call[].dst.rows * call[].dst.cols != n or call[].dst.dtype != MEMBER_I32:
        raise Error("mojolearn: internal error (please report it): a LabelEncoder text transform writes one int32 code per label into dst")
    if call[].y.rows < 5 or not call[].y.dense_host(MEMBER_I64):
        raise Error("mojolearn: internal error (please report it): a LabelEncoder text transform writes the first five unseen rows into call.y")
    # the class table and its sorted lookup, built once per fit and read in place (lane M-PREP)
    var unseen = _str_codes_native(rows[], slot[].label_table, slot[].label_lookup, call[].dst.data, False)
    var first = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].y.data)
    for u in range(min(len(unseen.rows), 5)):  # driver-loop: over the first five unseen labels
        first[unsafe_offset=u] = unseen.rows[u]
    call[].value = Float64(unseen.count)
comptime _LABEL_UNSEEN = "mojolearn: y contains previously unseen labels"
#: lane onnx-ext: the C form's unseen-label refusal carries scikit-learn's exception class (ValueError): without the
#: word every adapter raised its generic core error (Python's MojolearnError, a RuntimeError) for it
comptime _LABEL_C_UNSEEN_WORD = "ValueError: "


def prep_label_fit_layout(kind: Int, n: Int, per: Int, present: Bool, codes: Bool, work_on: Bool,
    route_flags: Int) raises -> Tuple[Int, Int]:
    """(the caller's arena words, the output-region words) of the label fit program (`lab_fit_stage`), from the
    same builder the FIT runs: one build per fit, no run."""
    var prog = EncProgram(work_on)
    _ = lab_fit_stage(prog, LabelWords(kind, n, n * per, 1), present, codes, (route_flags & PREP_ROUTE_OUT) != 0)
    return (_enc_arena_words(prog, route_flags), prog.out_words)


def prep_label_transform_layout(kind: Int, n: Int, per: Int, classes: Int, work_on: Bool,
    route_flags: Int) raises -> Tuple[Int, Int]:
    """(arena words, output-region words) of `lab_transform_stage` over `classes` fitted words."""
    var prog = EncProgram(work_on)
    _ = lab_transform_stage(prog, LabelWords(kind, n, n * per, 1), LabelCats(2, classes, classes),
                            (route_flags & PREP_ROUTE_OUT) != 0)
    return (_enc_arena_words(prog, route_flags), prog.out_words)


def prep_label_inverse_layout(kind: Int, n: Int, per: Int, classes: Int, ints: Bool, work_on: Bool,
    route_flags: Int) raises -> Int:
    """The arena words of `lab_inverse_stage` (it has no output region)."""
    var prog = EncProgram(work_on)
    _ = lab_inverse_stage(prog, LabelWords(kind, n, n * per, 1), LabelCats(2, classes, classes), ints)
    return _enc_arena_words(prog, route_flags)


def prep_label_list_layout(n: Int, classes: Int, work_on: Bool, route_flags: Int) -> Int:
    """The arena words of `lab_list_transform_stage_at` over n label values: the builder's allocations in its order
    (the label words' input record of max(n, 1) words as `put_floats_at` makes it, then `lab_lookup_codes_of` and the
    n code words), without reading any value."""
    var prog = EncProgram(work_on)
    var xo = prog.input(max(n, 1), -1, 0)
    _ = lab_lookup_codes_of(prog, xo, n, LabelCats(1, classes, classes))
    _ = prog.alloc(n)
    return _enc_arena_words(prog, route_flags)


def _label_run(slot: _Slot, call: _Call, mut prog: EncProgram, seconds: List[Int], state: Int) raises -> HostZeroArena:
    # One label program: in the caller's arena (MEMBER_DST_ARENA), or with an output region in the member's own arena
    # and the region in the caller's separate store `dst`.
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    var at = _enc_arena_at(call, prog, given, String("LabelEncoder"), True)
    if given and prog.out_words > 0:
        raise Error("mojolearn: internal error (please report it): a LabelEncoder program with its output in the output region takes the caller's "
                    + "separate store as dst (no MEMBER_DST_ARENA)")
    var output = call[].dst.data if at == 0 and prog.out_words > 0 else 0
    var arena = _enc_run(call, prog, seconds, output, True, at, state)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    return arena^


def _label_base(call: _Call, arena: HostZeroArena) -> _F32P:
    # The words the program left: the caller's arena, or the member's own.
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    return _F32P(unsafe_from_address=call[].dst.data if given else Int(arena.unsafe_ptr()))


def _label_words(call: _Call) raises -> LabelWords:
    # The label buffer `call.x` as the builders read it (the door's `_own_labels` :276: owner 1 here).
    var spec = Int(call[].value)
    var kind = spec % PREP_LABEL_PRESENT
    if kind < 0 or kind > 4 or call[].x.rows < 1 or (call[].x.cols != 1 and call[].x.cols != 2):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelEncoder member reads a label buffer of 1 or 2 raw words a label")
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or call[].weights.rows > 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelEncoder member reads its whole label buffer and takes no sample weights")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(String("LabelEncoder"), call[].fit_output)
    return LabelWords(kind, call[].x.rows, call[].x.rows * call[].x.cols, 1)


def _label_cat_try(slot: _Slot, call: _Call, route: Int, mut cats: List[Float32]) raises -> Bool:
    """One category program over the caller's n label values (the door's `_cat_fit_try` with `values` None: the
    words program-owned, one column) and its PACK's check (`_cat_fit_pack` :818): False when a packed plan did not
    hold the values; else `cats` = the sorted distinct words."""
    var n = call[].x.rows
    var prog = EncProgram(slot[].words[1] != 0.0)
    var held = prog.put_floats_at(call[].x.data, n)
    var plan = cat_fit_stage(prog, CatFit(n, 1, -1, held, route))
    var arena = _enc_run(call, prog, List[Int](), 0, True)
    _ = len(prog.consts_f)  # the program's own input words live past the run
    var base = _F32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    var count = Int(base[unsafe_offset=plan.counts])
    if plan.packed:
        if plan.flags >= 0 and Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(base))[unsafe_offset=plan.flags]) != 0:
            _ = arena^
            return False
        if count > plan.cap:
            _ = arena^
            return False
    cats = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=cats.unsafe_ptr(), src=base.unsafe_offset(plan.values), count=count)
    _ = arena^
    return True


def _fit_label_words(slot: _Slot, call: _Call) raises:
    """The WORDS fit (module note above): the door's `_cat_fit` route order over the caller's label values."""
    if call[].x.rows < 1 or call[].x.cols != 1 or call[].x.dtype != MEMBER_F64:
        raise Error("mojolearn: internal error (please report it): a LabelEncoder member reads its list labels as n Float64 values")
    if call[].fit_output != 0:
        member_unsupported(String("LabelEncoder"), call[].fit_output)
    var cats = List[Float32]()
    var packed = Int(slot[].words[2]) - 1
    var done = False
    if packed >= 0:
        done = _label_cat_try(slot, call, packed, cats)
    if not done:
        _ = _label_cat_try(slot, call, Int(slot[].words[3]), cats)
    var K = len(cats)
    slot[].clear()
    slot[].center = cats^
    slot[].features = K
    slot[].scalars = [Float64(K), 0.0 if (Int(call[].value) & PREP_LABEL_INTS) != 0 else 1.0]
    slot[].fitted = True
    call[].value = 0.0


def _fit_label(slot: _Slot, call: _Call) raises:
    """The door's `_label_fit_run` :355 over the caller's label buffer (module note above, kind 18), or the
    OBJECT, TEXT or WORDS fit its form word names; a state made with the C FORM's five NEW words fits the codes the
    core's door encoded (`_fit_label_c`, lane M-PREP)."""
    if _label_c(slot):
        _fit_label_c(slot, call)
        return
    var form = Int(call[].value)
    if form >= 0 and (form & PREP_LABEL_OBJECT) != 0:
        _fit_label_object(slot, call)
        return
    if form >= 0 and (form & PREP_LABEL_TEXT) != 0:
        _fit_label_text(slot, call)
        return
    if form >= 0 and (form & PREP_LABEL_WORDS) != 0:
        _fit_label_words(slot, call)
        return
    var w = _label_words(call)
    var present = (Int(call[].value) & PREP_LABEL_PRESENT) != 0
    var codes = call[].fit_output == MEMBER_OP_TRANSFORM
    var prog = EncProgram(slot[].words[1] != 0.0)
    var plan = lab_fit_stage(prog, w, present, codes, _region(call))
    var seconds: List[Int] = [call[].x.data]
    var arena = _label_run(slot, call, prog, seconds, 0)
    var base = _label_base(call, arena)
    if present and Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(base))[unsafe_offset=plan.bad]) != 0:
        call[].value = -1.0  # the door's None: the sort program next
        _ = arena^
        return
    # The door's `_label_classes_of` :306: the class count word, then None for no class or a NaN last class.
    var K = Int(base[unsafe_offset=plan.k])
    if K == 0 or base[unsafe_offset=plan.u + K - 1] != base[unsafe_offset=plan.u + K - 1]:
        call[].value = -1.0
        _ = arena^
        return
    slot[].clear()
    slot[].center = List[Float32](length=K, fill=Float32(0))
    unsafe_memcpy(dest=slot[].center.unsafe_ptr(), src=base.unsafe_offset(plan.u), count=K)
    slot[].features = K
    slot[].scalars = [Float64(K), 1.0 if (w.kind == 0 or w.kind == 4) else 0.0]
    slot[].fitted = True
    call[].value = Float64(plan.codes) if codes else 0.0
    _ = arena^


def _transform_label(slot: _Slot, call: _Call) raises:
    """The door's `_le_transform_device` :938 over the caller's label buffer and the state's class words."""
    if _label_c(slot):
        _transform_label_c(slot, call)  # the C FORM (lane M-PREP)
        return
    if not slot[].fitted:
        raise Error("RuntimeError: mojolearn: this LabelEncoder instance is not fitted yet")
    if (Int(call[].value) & (PREP_LABEL_BINARIZE | PREP_LABEL_INDICATOR)) != 0:
        _binarize_label(slot, call)  # LabelBinarizer (lane L6f)
        return
    if (Int(call[].value) & (PREP_LABEL_ROWS | PREP_LABEL_SCATTER)) != 0:
        _mlb_label(slot, call)  # MultiLabelBinarizer (lane L6f)
        return
    if (Int(call[].value) & PREP_LABEL_TEXT) != 0:
        _transform_label_text(slot, call)
        return
    if (Int(call[].value) & PREP_LABEL_WORDS) != 0:
        # The door's list program (`_le_transform` :1021-1031): the caller's n label values among the class words.
        if call[].x.rows < 1 or call[].x.cols != 1 or call[].x.dtype != MEMBER_F64:
            raise Error("mojolearn: internal error (please report it): a LabelEncoder member reads its list labels as n Float64 values")
        var k = len(slot[].center)
        var listed = EncProgram(slot[].words[1] != 0.0)
        var lplan = lab_list_transform_stage_at(listed, call[].x.data, call[].x.rows, LabelCats(1, k, k))
        var held: List[Int] = [Int(slot[].center.unsafe_ptr())]
        var ran = _label_run(slot, call, listed, held, Int(slot))
        if _label_base(call, ran)[unsafe_offset=lplan.neg] > 0:
            raise Error(_LABEL_UNSEEN)
        call[].value = Float64(lplan.codes)
        _ = ran^
        return
    var w = _label_words(call)
    var K = len(slot[].center)
    var prog = EncProgram(slot[].words[1] != 0.0)
    var plan = lab_transform_stage(prog, w, LabelCats(2, K, K), _region(call))
    var seconds: List[Int] = [call[].x.data, Int(slot[].center.unsafe_ptr())]
    var arena = _label_run(slot, call, prog, seconds, Int(slot))
    var flags = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(_label_base(call, arena)))
    var unknown = False
    for i in range(plan.chunks):  # native data loop (not a driver loop): the per-chunk unknown flags (the door's)
        if flags[unsafe_offset=plan.neg + i] != 0:
            unknown = True
            break
    call[].value = -1.0 if unknown else Float64(plan.codes)
    _ = arena^


def _inverse_label(slot: _Slot, call: _Call) raises:
    """The door's `_le_inverse_device` :1034 over the caller's code buffer and the state's class words."""
    if _label_c(slot):
        _inverse_label_c(slot, call)  # the C FORM (lane M-PREP)
        return
    if not slot[].fitted:
        raise Error("RuntimeError: mojolearn: this LabelEncoder instance is not fitted yet")
    if (Int(call[].value) & PREP_LABEL_UNBINARIZE) != 0:
        _unbinarize_label(slot, call)  # LabelBinarizer (lane L6f)
        return
    var w = _label_words(call)
    var ints = (Int(call[].value) & PREP_LABEL_INTS) != 0
    var K = len(slot[].center)
    var prog = EncProgram(slot[].words[1] != 0.0)
    var plan = lab_inverse_stage(prog, w, LabelCats(2, K, K), ints)
    var seconds: List[Int] = [call[].x.data, Int(slot[].center.unsafe_ptr())]
    var arena = _label_run(slot, call, prog, seconds, Int(slot))
    if _label_base(call, arena)[unsafe_offset=plan.bad] > 0:
        raise Error(_LABEL_UNSEEN)
    call[].value = Float64(plan.words)
    _ = arena^


def _lab_bin_program(mut prog: EncProgram, form: Int, n: Int, per: Int, address: Int, kc: Int, K: Int, W: Int,
    neg: Int, pos: Int, region: Bool, layout: Bool) raises -> Int:
    """THE ONE BODY of a LabelBinarizer transform program (kind 18 note): the door's builders in its order, owners
    1 (the caller's buffer, or the 'U' codes) and 2 (the class words; 1 for the lookup of list values). `layout`:
    the same program over no data (the adapter's arena size): a list's words are an input record of the same size
    (`prep_label_list_layout`'s rule). Returns the output offset."""
    if (form & PREP_LABEL_INDICATOR) != 0:
        return lab_indicator_stage(prog, 1, n * per, neg, pos, region)
    var codes = 0
    if (form & (PREP_LABEL_TEXT | PREP_LABEL_CODES | PREP_LABEL_WORDS)) != 0:
        codes = _lab_codes_program(prog, form, n, address, kc, layout)
    else:
        codes = lab_buffer_codes(prog, LabelWords(form % PREP_LABEL_PRESENT, n, n * per, 1), LabelCats(2, kc, kc))
    return lab_binarize(prog, codes, n, K, W, neg, pos, region)


def _lab_codes_program(mut prog: EncProgram, form: Int, n: Int, address: Int, kc: Int, layout: Bool) -> Int:
    """The door's `lab_codes` of n labels' float codes (its `_list_codes` / `_text_codes` sources): a code buffer
    of owner 1 (TEXT, or CODES), the caller's n Float64 words read in place (CODES + WORDS: LAB_CODES_WORDS), or
    the n label values looked up among the class words of owner 1 (WORDS: LAB_CODES_LOOKUP). Returns the codes'
    offset. `layout`: no word is read (an input record of the same size)."""
    if (form & PREP_LABEL_TEXT) != 0 or ((form & PREP_LABEL_CODES) != 0 and (form & PREP_LABEL_WORDS) == 0):
        return enc_input(prog, n, 1)  # LAB_CODES_BUFFER (`lab_codes`)
    var xo = prog.input(max(n, 1), -1, 0) if layout else prog.put_floats_at(address, n)
    if (form & PREP_LABEL_CODES) != 0:
        return xo  # LAB_CODES_WORDS (`prog.put_floats(values)`)
    return lab_lookup_codes_of(prog, xo, n, LabelCats(1, kc, kc))[0]  # LAB_CODES_LOOKUP


def _mlb_program(mut prog: EncProgram, form: Int, m: Int, per: Int, address: Int, rows_at: Int, kc: Int, K: Int,
    rows: Int, region: Bool, layout: Bool) raises -> Int:
    """THE ONE BODY of a MultiLabelBinarizer transform program (kind 18 note): ROWS = the door's
    `_mlb_transform_flat` (`lab_row_ones_stage`: the flat int64 label buffer, owner 1, among the class words,
    owner 2, with the rows + 1 int32 offsets, owner 3); SCATTER = its ragged route (`lab_scatter_ones_stage`: the
    m labels' codes as `_lab_codes_program` makes them, then their rows' m Float64 words read in place at
    `rows_at`; no label: the zero indicator, no stage). Returns the (rows, K) indicator's offset."""
    if (form & PREP_LABEL_ROWS) != 0:
        return lab_row_ones_stage(prog, LabelWords(form % PREP_LABEL_PRESENT, m, m * per, 1), LabelCats(2, kc, kc),
                                  rows, 3, K, region)
    if m == 0:
        return prog.alloc(rows * max(K, 1))
    var codes = _lab_codes_program(prog, form, m, address, kc, layout)
    var ro = prog.input(max(m, 1), -1, 0) if layout else prog.put_floats_at(rows_at, m)
    return lab_scatter_ones_of(prog, codes, ro, m, rows, K, region)


def prep_label_mlb_layout(form: Int, m: Int, per: Int, kc: Int, K: Int, rows: Int, work_on: Bool,
    route_flags: Int) raises -> Tuple[Int, Int]:
    """(the caller's arena words, the output-region words) of a MultiLabelBinarizer transform (`_mlb_program`)."""
    var prog = EncProgram(work_on)
    _ = _mlb_program(prog, form, m, per, 0, 0, kc, K, rows, (route_flags & PREP_ROUTE_OUT) != 0, True)
    return (_enc_arena_words(prog, route_flags), prog.out_words)


def _mlb_label(slot: _Slot, call: _Call) raises:
    """MultiLabelBinarizer.transform (kind 18 note): words [K, rows]; ROWS: `call.x` the flat label buffer and
    `call.y` the rows + 1 int32 offsets; SCATTER: `call.x` the codes source (CODES / WORDS / CODES + WORDS, as
    LabelBinarizer's list forms; 0 rows: no label) and `call.y` the labels' rows as m Float64 words."""
    var form = Int(call[].value)
    var w = _label_call_words(call, 2)
    var K = Int(w[0])
    var rows = Int(w[1])
    var kc = len(slot[].center)
    var m = call[].x.rows
    var per = call[].x.cols
    var seconds = List[Int]()
    var state = 0
    if (form & PREP_LABEL_ROWS) != 0:
        _ = _label_words(call)
        if not call[].y.dense_host(MEMBER_I32) or call[].y.rows * call[].y.cols != rows + 1:
            raise Error("mojolearn: internal error (please report it): a MultiLabelBinarizer member reads the rows + 1 int32 offsets (`call.y`)")
        seconds = [call[].x.data, Int(slot[].center.unsafe_ptr()), call[].y.data]
        state = Int(slot)
    elif m > 0:
        if not call[].y.dense_host(MEMBER_F64) or call[].y.rows * call[].y.cols != m:
            raise Error("mojolearn: internal error (please report it): a MultiLabelBinarizer member reads each label's row as m Float64 words")
        if (form & PREP_LABEL_CODES) != 0 and (form & PREP_LABEL_WORDS) == 0:
            if not call[].x.dense_host(MEMBER_F32) or per != 1:
                raise Error("mojolearn: internal error (please report it): a MultiLabelBinarizer code buffer is m float32 words")
            seconds.append(call[].x.data)
        elif (form & PREP_LABEL_WORDS) != 0:
            if per != 1 or call[].x.dtype != MEMBER_F64:
                raise Error("mojolearn: internal error (please report it): a MultiLabelBinarizer member reads its list values as m Float64 words")
            if (form & PREP_LABEL_CODES) == 0:
                seconds.append(Int(slot[].center.unsafe_ptr()))
                state = Int(slot)
        else:
            raise Error("mojolearn: internal error (please report it): a MultiLabelBinarizer scatter takes CODES, WORDS or CODES + WORDS")
    var prog = EncProgram(slot[].words[1] != 0.0)
    var out = _mlb_program(prog, form, m, per, call[].x.data, call[].y.data, kc, K, rows,
                           _region(call), False)
    var arena = _label_run(slot, call, prog, seconds, state)
    call[].value = Float64(out)
    _ = arena^


def prep_label_binarize_layout(form: Int, n: Int, per: Int, kc: Int, K: Int, W: Int, work_on: Bool,
    route_flags: Int) raises -> Tuple[Int, Int]:
    """(the caller's arena words, the output-region words) of a LabelBinarizer transform (`_lab_bin_program`)."""
    var prog = EncProgram(work_on)
    _ = _lab_bin_program(prog, form, n, per, 0, kc, K, W, 0, 1, (route_flags & PREP_ROUTE_OUT) != 0, True)
    return (_enc_arena_words(prog, route_flags), prog.out_words)


def _label_call_words(call: _Call, count: Int) raises -> List[Float64]:
    # The per-call words after kind 18's NEW words (TargetEncoder's PREP_TARGET_RUN convention).
    if call[].params == 0 or call[].param_count != PREP_LABEL_PARAM_COUNT + count:
        raise Error("mojolearn: internal error (please report it): this LabelBinarizer operation takes the NEW words and " + String(count)
                    + " per-call words")
    var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var words = List[Float64](capacity=count)
    for i in range(count):  # small-loop(params: the per-call words)
        words.append(given[unsafe_offset=PREP_LABEL_PARAM_COUNT + i])
    return words^


def _binarize_label(slot: _Slot, call: _Call) raises:
    """LabelBinarizer.transform (kind 18 note): the door's `_lb_transform_indicator`, `_lb_transform_device` and
    `_lb_binarize_run` programs, the codes of a 'U' vector from the held CLASS TABLE."""
    var form = Int(call[].value)
    var w = _label_call_words(call, PREP_LABEL_BIN_WORDS)
    var K = Int(w[0])
    var W = Int(w[1])
    var kc = len(slot[].center)
    var region = _region(call)
    var prog = EncProgram(slot[].words[1] != 0.0)
    var n = call[].x.rows
    var per = call[].x.cols
    var seconds = List[Int]()
    var text_codes = List[Float32]()
    var state = 0
    if (form & PREP_LABEL_INDICATOR) != 0:
        seconds.append(call[].x.data)
    elif (form & PREP_LABEL_TEXT) != 0:
        # the door's `_text_codes(classes, text, as_float=True)`: None when the classes are not all str
        var kt = Int(slot[].scalars[0])
        if Int(slot[].scalars[1]) != 2 or kt == 0:
            call[].value = -1.0
            return
        var rows = _label_table_of(call)
        n = len(rows[].starts)
        per = 1
        text_codes = List[Float32](length=max(n, 1), fill=Float32(0))
        # the class table and its sorted lookup, built once per fit and read in place (lane M-PREP)
        _ = _str_codes_native(rows[], slot[].label_table, slot[].label_lookup, Int(text_codes.unsafe_ptr()), True)
        seconds.append(Int(text_codes.unsafe_ptr()))
    elif (form & PREP_LABEL_CODES) != 0 and (form & PREP_LABEL_WORDS) == 0:
        if not call[].x.dense_host(MEMBER_F32) or per != 1:
            raise Error("mojolearn: internal error (please report it): a LabelBinarizer code buffer is n float32 words")
        seconds.append(call[].x.data)
    elif (form & PREP_LABEL_WORDS) != 0:
        if call[].x.cols != 1 or call[].x.dtype != MEMBER_F64:
            raise Error("mojolearn: internal error (please report it): a LabelBinarizer member reads its list values as n Float64 words")
        if (form & PREP_LABEL_CODES) == 0:
            seconds.append(Int(slot[].center.unsafe_ptr()))
            state = Int(slot)
    else:
        _ = _label_words(call)
        seconds.append(call[].x.data)
        seconds.append(Int(slot[].center.unsafe_ptr()))
        state = Int(slot)
    var out = _lab_bin_program(prog, form, n, per, call[].x.data, kc, K, W, Int(w[2]), Int(w[3]), region, False)
    var arena = _label_run(slot, call, prog, seconds, state)
    call[].value = Float64(out)
    _ = arena^
    _ = len(text_codes)  # the 'U' codes are read by the run above


def _unbinarize_label(slot: _Slot, call: _Call) raises:
    """LabelBinarizer.inverse_transform (kind 18 note): the door's `_lb_inverse` program over X, the class words
    gathered (doubled for one class, the door's table) or the float codes left for the caller's decode."""
    var form = Int(call[].value)
    var w = _label_call_words(call, 4)
    var target = Int(w[0])
    var K = Int(w[1])
    var W = Int(w[2])
    if call[].x.cols != W:
        raise Error("mojolearn: LabelBinarizer.inverse_transform reads the " + String(W) + " columns transform answers, got "
                    + String(call[].x.cols))
    var n = _rows(call)
    var gather = (form & PREP_LABEL_GATHER) != 0 and target != LAB_Y_MULTILABEL
    var ints = (form & PREP_LABEL_INTS) != 0
    var seconds = List[Int]()
    var doubled = List[Float32]()
    var cats = LabelCats(LAB_NONE, 0, 0)
    var state = 0
    if gather:
        var kc = len(slot[].center)
        if K <= 1:
            # the door's table for one class: its words twice (both codes name it)
            doubled = List[Float32](length=max(2 * kc, 1), fill=Float32(0))
            for r in range(2):  # driver-loop: over the two codes that name the one class
                for i in range(kc):  # driver-loop: over the fitted class words (one)
                    doubled[r * kc + i] = slot[].center[i]
            seconds.append(Int(doubled.unsafe_ptr()))
            cats = LabelCats(1, 2 * kc, 2 * kc)
        else:
            seconds.append(Int(slot[].center.unsafe_ptr()))
            cats = LabelCats(1, kc, kc)
            state = Int(slot)
    var prog = EncProgram(slot[].words[1] != 0.0)
    var plan = lab_unbinarize_stage(prog, LabelUnbinarize(target, n, W, K, 0, w[3], gather, cats^, ints))
    var arena = _label_run(slot, call, prog, seconds, state)
    call[].value = Float64(plan.codes if (not gather and target != LAB_Y_MULTILABEL) else plan.words)
    _ = arena^
    _ = len(doubled)  # the doubled class words are read by the run above


def prep_label_unbinarize_layout(target: Int, n: Int, W: Int, K: Int, kc: Int, gather: Bool, ints: Bool,
    work_on: Bool, route_flags: Int) raises -> Int:
    """The arena words of a LabelBinarizer inverse (`lab_unbinarize_stage`; no output region)."""
    var prog = EncProgram(work_on)
    var words = (2 * kc if K <= 1 else kc) if gather else 0
    _ = lab_unbinarize_stage(prog, LabelUnbinarize(target, n, W, K, 0, 0.0, gather and target != LAB_Y_MULTILABEL,
                                                   LabelCats(1 if gather else LAB_NONE, words, words), ints))
    return _enc_arena_words(prog, route_flags)


# ---------------------------------------------------------------- kind 18's C FORM (lane M-PREP, pass 3)
# LabelEncoder, LabelBinarizer and MultiLabelBinarizer through the C library (docs/plans/C_LIBRARY_PASS3_SPEC.md 2.1
# and 7.1 M-PREP; owed O4). A state made by name packs FIVE NEW words: kind 18's four and `which` (word 4:
# PREP_LABEL_C_ENCODER / _BINARIZER / _MULTILABEL, core/schema/prep.json "fixed"). The Python door's states keep their
# four words and every form above: nothing of the Python path changes. THE LABELS ARE THE CORE'S: the C door
# (core/member_host_door.mojo) encodes the caller's numeric or TEXT labels once per fit with the one encoder
# (core/member_labels.mojo, the Python door's ORDER RULE), keeps the classes in the state's record (`classes_` reads
# them there) and hands this member the int32 codes (`call.y`, one per label) and the class count (`call.classes`); at
# a transform it looks the caller's labels up among the fit's classes (-1: a label the fit did not see) and at an
# inverse_transform it maps the int32 codes this member writes back to the labels (SHARED NEEDS of lane M-PREP). So
# this form computes on codes only, with the Python door's program builders (one body):
#   FIT        LabelEncoder, LabelBinarizer: y alone (no X). MultiLabelBinarizer: ITS RAGGED INPUT, X = each row's label
#              count (n x 1) and y = every row's labels one after the other (m = the counts' sum). State: scalars
#              [K, PREP_LABEL_C_FORM, neg_label, pos_label]; LabelBinarizer's neg_label / pos_label are its fit
#              option words 0 / 1 (MEMBER_FIT_OPTIONS) and its y_type_ code (0 'binary': K <= 2, 1 'multiclass') is
#              the ANCHOR block's one int32 word. fit_output TRANSFORM writes fit_transform's output (below).
#   TRANSFORM  LabelEncoder: the codes into the n int32 dst; a label the fit did not see is refused in the door's words
#              (an encoder imported from ONNX with a default code, scalars word PREP_LABEL_C_DEFAULT_WORD, answers
#              that code instead, as the ONNX file says: lane onnx-ext).
#              LabelBinarizer: `_lab_bin_program`'s CODES form (the door's label_binarize), n x W int32 (W 1 for
#              K <= 2, else K); an unseen label is a row of neg_label. MultiLabelBinarizer: `_mlb_program`'s
#              SCATTER + CODES form (the door's ragged route), the (n, K) int32 indicator; an unseen label is ignored.
#   INVERSE    LabelEncoder: `call.y` the codes (int32, int64, or integral float32), each checked against K, written as
#              int32 into dst (the door decodes them). LabelBinarizer: Y (X, n x W float32) through the door's
#              `lab_unbinarize_stage` (the block argmax for multiclass, the threshold for binary), the int32 codes into
#              dst (the door decodes); the threshold is the method's option words [threshold, given] (given 0: halfway
#              between neg_label and pos_label, the door's `_threshold`). MultiLabelBinarizer: c_pending (its ragged
#              output, the schema's words; refused here too).
comptime PREP_LABEL_C_PARAM_COUNT = 5
comptime PREP_LABEL_C_ENCODER = 0
comptime PREP_LABEL_C_BINARIZER = 1
comptime PREP_LABEL_C_MULTILABEL = 2
#: scalars[1] of a C-form fit: the classes are the C owner's (its record); the state holds their count K.
comptime PREP_LABEL_C_FORM = 4
#: lane onnx-ext (2026-12-11): scalars word 4 of a C-form LabelEncoder IMPORTED from an ONNX LabelEncoder: the file's
#: default_int64, the code its transform answers for a label the classes do not hold (ONNX's semantics: an imported
#: model predicts what the file says). A LabelEncoder fitted here keeps four words and refuses an unseen label in
#: scikit-learn's words, as before; a refit drops the word (`_fit_label_c` writes four).
comptime PREP_LABEL_C_DEFAULT_WORD = 4
#: The capability bit of a state whose fit takes any numeric labels as classes, continuous ones included
#: (LabelEncoder, MultiLabelBinarizer: scikit-learn's `np.unique` of any y), so the core's encoder skips the classifier
#: target's "continuous" refusal for it (and takes an infinite label as a class, refusing only NaN in the Python
#: door's words). 2^32 of the CAPABILITY mask (an int64; MEMBER_CAN_* end at MEMBER_IGNORES_Y 2^31). Audit lane
#: audit-p3-m-prep: it was 2^30, which is MEMBER_READS_Y_GIVEN (core/member_abi.mojo:263: a META caller gathers its
#: given y for a member with that bit), so a C-form LabelEncoder inside a META would have been handed a gathered y it
#: never reads. Its MEMBER_LABELS_ANY (SHARED NEED 1, the door's reading) mirrors it. (The call-flag word's 2^32 is
#: another word: XDECOMP_CODER_LENT.)
comptime PREP_LABELS_ANY = 4294967296
#: The capability bit of a state whose fit reads its y AS THE CALLER GAVE IT (no float32 cast by the core's door):
#: TargetEncoder (kind 12), whose 'auto' target type is decided from the labels as given (the Python door's
#: `_target_info`: an integer y is classes, a float y is tested for integral values in its own dtype; audit lane
#: audit-p3-m-prep: the door's float32 cast merged integers above 2^24 and tested a float64 y after rounding). 2^33 of
#: the capability mask; its MEMBER_Y_AS_GIVEN (SHARED NEED 7) mirrors it. The Python door hands its own words and
#: never reads it.
comptime PREP_Y_AS_GIVEN = 8589934592
#: The capability bit of a LABEL TRANSFORMER (kind 18's C form: LabelEncoder, LabelBinarizer, MultiLabelBinarizer):
#: the core's door looks its TRANSFORM's y labels up among the fit's classes and decodes its INVERSE_TRANSFORM's codes
#: to them. 2^34 of the capability mask; its MEMBER_LABEL_TRANSFORMER (SHARED NEED 1) mirrors it. Audit lane
#: audit-p3-m-prep: the door had gated that on `record.y_labels`, which SelectKBest's f_classif fit also sets, so its
#: inverse_transform (X, not codes) would have been decoded as labels.
comptime PREP_LABEL_TRANSFORMER = 17179869184
#: fix-csmoke audit: the capability bit of a kind whose fit HOLDS its own fit output when asked with no dst
#: (TargetEncoder: `_fit_target_c`). 2^38 of the capability mask; its MEMBER_FIT_OUTPUT_HELD mirrors it.
comptime PREP_FIT_OUTPUT_HELD = 274877906944


def _label_c(slot: _Slot) -> Bool:
    """A kind 18 state made with the C form's five NEW words (two compares, once per label call)."""
    return slot[].kind() == PREP_KIND_LABEL and len(slot[].words) == PREP_LABEL_C_PARAM_COUNT


def _label_c_name(which: Int) -> String:
    """The public class of a C-form kind 18 state."""
    if which == PREP_LABEL_C_BINARIZER:
        return String("LabelBinarizer")
    if which == PREP_LABEL_C_MULTILABEL:
        return String("MultiLabelBinarizer")
    return String("LabelEncoder")


def _label_c_codes(call: _Call, est: String) raises -> Int:
    """The number of int32 codes the core's door handed in `call.y` (one per label, a vector; none: 0), refused in
    the member ABI's words in any other form."""
    var y = call[].y
    if not y.given():
        return 0
    if not y.dense_host(MEMBER_I32) or (y.cols != 1 and y.rows != 1):
        raise Error("mojolearn: internal error (please report it): a C-form " + est + " member reads y as the int32 codes the core encoded, one per label")
    return y.rows * y.cols


def _label_c_codes_f32(address: Int, n: Int) -> List[Float32]:
    """The n int32 codes as the float32 code words the label builders read (-1 stays -1), split over the host's
    cores. Once per call."""
    var codes = List[Float32](length=max(n, 1), fill=Float32(0))
    if n == 0:
        return codes^
    var dst = Int(codes.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * 2)  # a code: one conversion, one store of its own word
    var chunk = host_predict_chunk(n, tasks)

    def _words(t: Int) {imm address, imm dst, imm n, imm chunk}:
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        var written = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native input marshaling: this task's codes
            written[unsafe_offset=i] = Float32(src[unsafe_offset=i])

    if tasks <= 1:
        _words(0)
    else:
        host_parallelize(_words, tasks)
    return codes^


def _label_c_unseen(address: Int, n: Int) -> Int:
    """The number of -1 codes (labels the fit did not see) among n int32 codes, counted over the host's cores."""
    if n == 0:
        return 0
    var tasks = host_predict_task_count_work(n, n * 2)  # a code: one test, one count (integers: any split's sum)
    var chunk = host_predict_chunk(n, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var at = Int(counts.unsafe_ptr())

    def _count(t: Int) {imm address, imm at, imm n, imm chunk}:
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var c = 0
        for i in range(lo, hi):  # native input marshaling: this task's codes
            if src[unsafe_offset=i] < 0:
                c += 1
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=t] = c

    if tasks <= 1:
        _count(0)
    else:
        host_parallelize(_count, tasks)
    var total = 0
    for t in range(len(counts)):  # driver-loop: over the host tasks' counts
        total += counts[t]
    return total


def _label_c_fill_unseen(address: Int, n: Int, code: Int32):
    """lane onnx-ext: every -1 among the n int32 codes at `address` (a label the classes do not hold) set to `code`
    (an imported LabelEncoder's default, PREP_LABEL_C_DEFAULT_WORD), split over the host's cores as
    `_label_c_unseen` counts them. Nothing to do for the default -1 (ONNX's own default). Once per transform that saw
    an unseen label."""
    if n == 0 or code == Int32(-1):
        return
    var tasks = host_predict_task_count_work(n, n * 2)  # a code: one test, one store of its own word
    var chunk = host_predict_chunk(n, tasks)

    def _fill(t: Int) {imm address, imm n, imm chunk, imm code}:
        var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native output writing: this task's codes
            if dst[unsafe_offset=i] < 0:
                dst[unsafe_offset=i] = code

    if tasks <= 1:
        _fill(0)
    else:
        host_parallelize(_fill, tasks)


def _label_c_unseen_text(labels: MemberMatrix, codes_at: Int, n: Int) raises -> String:
    """LabelEncoder's unseen-label refusal in the Python door's words (bindings/prep_labels_native_door.mojo:1365,
    :1340: `UNSEEN + ": " + str(first)`, the first five unseen labels in label order, as Python prints them): the codes
    at `codes_at` (-1: unseen) name the rows; `labels` is the caller's labels as given (int32 / int64: their digits;
    float32 / float64: Python's float repr of the value; TEXT: Python's str repr), lent by the core's door for this
    text only. Without them (a caller that lends none): the bare words. ON THE REFUSAL PATH ONLY: a serial scan that
    stops at the fifth unseen label (a TEXT walk to it: its labels' boundaries are sequential)."""
    var dtype = labels.dtype & 255
    var texts = dtype == MEMBER_LABELS_TEXT
    if not labels.given() or labels.rows * labels.cols != n or not (
            texts or dtype == MEMBER_I32 or dtype == MEMBER_I64 or dtype == MEMBER_F32 or dtype == MEMBER_F64):
        return String(_LABEL_C_UNSEEN_WORD) + String(_LABEL_UNSEEN)
    var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at)
    var shown = String("[")
    var count = 0
    var byte = 0  # TEXT: the first byte of label i
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels.data)
    for i in range(n):  # refusal path: the labels up to the fifth unseen one
        if count == 5:
            break
        var start = byte
        if texts:
            while bytes[unsafe_offset=byte] != 0:  # refusal path: label i's bytes
                byte += 1
            byte += 1  # its NUL
        if codes[unsafe_offset=i] >= 0:
            continue
        if count > 0:
            shown += ", "
        count += 1
        if texts:
            var one = List[UInt8](capacity=byte - start)
            for b in range(start, byte):  # refusal path: label i's bytes and its NUL
                one.append(bytes[unsafe_offset=b])
            shown += py_str_repr(unsafe_string_from_utf8_cstr(one.unsafe_ptr()))
            _ = len(one)
        elif dtype == MEMBER_I32:
            shown += String(Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=labels.data)[unsafe_offset=i]))
        elif dtype == MEMBER_I64:
            shown += String(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels.data)[unsafe_offset=i]))
        elif dtype == MEMBER_F32:
            shown += schema_float_repr(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=labels.data)[unsafe_offset=i]))
        else:
            shown += schema_float_repr(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=labels.data)[unsafe_offset=i])
    return String(_LABEL_C_UNSEEN_WORD) + String(_LABEL_UNSEEN) + ": " + shown + "]"


def _label_c_bad_codes_text(y: MemberMatrix, n: Int, K: Int) raises -> String:
    """LabelEncoder.inverse_transform's refusal of codes that name no class (outside 0 .. K-1, or not whole), in
    scikit-learn's words: `"y contains previously unseen labels: %s" % str(np.setdiff1d(y, np.arange(K)))`, so the
    codes sorted ascending, each once (NaN last), printed as NumPy prints the array (core/numpy_array_repr.mojo
    `numpy_int_array_str` / `numpy_float_array_str`: padded to one width, wrapped at 75 columns, more than 1000
    shortened to the first and last three around "..."). ON THE REFUSAL PATH ONLY: one serial scan and one sort of
    the bad codes."""
    if y.dtype == MEMBER_I32 or y.dtype == MEMBER_I64:
        var bad = List[Int]()
        for i in range(n):  # refusal path: every code, once
            var code = (Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=y.data)[unsafe_offset=i]) if y.dtype == MEMBER_I32
                        else Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=y.data)[unsafe_offset=i]))
            if code < 0 or code >= K:
                bad.append(code)
        var m = len(bad)

        def ascending(a: Int, b: Int) {imm m} -> Bool:
            _ = m
            return a < b

        sort(Span(unsafe_ptr=bad.unsafe_ptr(), length=m), ascending)
        var unique = List[Int64]()
        for i in range(m):  # refusal path: the sorted bad codes, each once
            if i == 0 or bad[i] != bad[i - 1]:
                unique.append(Int64(bad[i]))
        return String(_LABEL_C_UNSEEN_WORD) + String(_LABEL_UNSEEN) + ": " + numpy_int_array_str(unique)
    var wrong = List[Float64]()
    for i in range(n):  # refusal path: every code, once
        var v = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y.data)[unsafe_offset=i]
        if v == v and v >= 0.0 and v < Float32(K) and Float32(Int(v)) == v:
            continue
        wrong.append(Float64(v))
    var w = len(wrong)

    def nan_last(a: Float64, b: Float64) {imm w} -> Bool:
        _ = w
        if a != a:
            return False
        return b != b or a < b

    sort(Span(unsafe_ptr=wrong.unsafe_ptr(), length=w), nan_last)
    var kept = List[Float64]()
    for i in range(w):  # refusal path: the sorted bad codes, each once (NumPy's unique keeps one NaN)
        var v = wrong[i]
        if i == 0 or not (v == wrong[i - 1] or (v != v and wrong[i - 1] != wrong[i - 1])):
            kept.append(v)
    return String(_LABEL_C_UNSEEN_WORD) + String(_LABEL_UNSEEN) + ": " + numpy_float_array_str(kept, True)


def _label_c_rows(call: _Call, m: Int, est: String) raises -> List[Float64]:
    """MultiLabelBinarizer's RAGGED INPUT: `call.x` holds each row's label count (n x 1 float32: the core's cast of
    the caller's integers) and y the m labels row after row; returns each label's row as the Float64 words the scatter
    reads (the door's `row_of`). A count that is negative or not whole, or counts that do not add up to y's labels, is
    refused in words. The row starts are a prefix over the rows (serial by nature: each start is the previous row's
    end; one compare and one add a row); the fill splits the rows over the host's cores."""
    var x = call[].x
    if not x.dense_host(MEMBER_F32) or x.cols != 1:
        raise Error("ValueError: mojolearn core: " + est + " takes X as each row's label count (n_samples x 1) and y as "
            + "every row's labels, one row after the other")
    var n = x.rows
    var counts = _F32P(unsafe_from_address=x.data)
    var starts = List[Int](length=n + 1, fill=0)
    for r in range(n):  # native input marshaling: the row starts, a prefix over the counts (serial by nature)
        var c = counts[unsafe_offset=r]
        if c != c or c < 0.0 or c > 2147483647.0 or Float32(Int(c)) != c:
            raise Error("ValueError: mojolearn core: " + est + " X holds each row's label count, a whole number >= 0; "
                + "row " + String(r) + " has " + String(c))
        starts[r + 1] = starts[r] + Int(c)
    if starts[n] != m:
        raise Error("ValueError: mojolearn core: " + est + " X's label counts add up to " + String(starts[n])
            + " labels, y holds " + String(m))
    var rows = List[Float64](length=max(m, 1), fill=0.0)
    if m == 0 or n == 0:
        return rows^
    var dst = Int(rows.unsafe_ptr())
    var at = Int(starts.unsafe_ptr())
    # a row: its two bounds read; a label: its row's number stored in the label's own place
    var tasks = host_predict_task_count_work(n, 4 * n + m)
    var chunk = host_predict_chunk(n, tasks)

    def _fill(t: Int) {imm dst, imm at, imm n, imm chunk}:
        var first = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)
        var written = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for r in range(lo, hi):  # native input marshaling: this task's rows
            for j in range(first[unsafe_offset=r], first[unsafe_offset=r + 1]):  # native input marshaling: the labels of row r
                written[unsafe_offset=j] = Float64(r)

    if tasks <= 1:
        _fill(0)
    else:
        host_parallelize(_fill, tasks)
    _ = len(starts)  # read through `at` above
    return rows^


def _label_c_dst(call: _Call, rows: Int, cols: Int, est: String) raises:
    """dst is the dense host int32 rows x cols the operation writes (a vector output may be n x 1 or 1 x n)."""
    var dst = call[].dst
    var shaped = (dst.rows == rows and dst.cols == cols) or (cols == 1 and dst.rows == 1 and dst.cols == rows)
    if not dst.dense_host(MEMBER_I32) or not shaped:
        raise Error("ValueError: mojolearn core: " + est + " writes " + String(rows) + " x " + String(cols)
            + " int32 values into dst")


def _label_c_out(call: _Call, prog: EncProgram, arena: HostZeroArena, offset: Int, words: Int):
    """The program's int32 output into dst: the run wrote it there (dst was its output region), else one copy of its
    words out of the member's arena."""
    if prog.out_words > 0 or words == 0:
        return
    unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=_label_base(call, arena).unsafe_offset(offset), count=words)


# LabelBinarizer's MULTILABEL INDICATOR (lane parity-large-a, G06; origin/main bindings/prep_labels_native_door.mojo
# `_multilabel_buffer` :783-835, `_lb_fit` :1093-1100, `_lb_transform` :1155-1161, `_lb_inverse` :1227-1271): a 2-D y
# of K >= 2 columns whose values are finite, whole and at most two distinct is an indicator; classes_ is range(K) (the
# core's door keeps it in the record), y_type_ 'multilabel-indicator' (the ANCHOR's code 2); transform maps each nonzero
# cell to pos_label and each zero to neg_label (`lab_indicator_stage`, the door's `_lb_transform_indicator`); inverse
# thresholds every cell (`lab_unbinarize_stage` LAB_Y_MULTILABEL), an n x K int32 indicator. The core's door hands the
# matrix cast once to float32 (`call.y`, rows x K).
comptime _LABEL_Y_MULTILABEL_CODE = 2
comptime _REFUSE_MULTIOUTPUT = "mojolearn: Multioutput target data is not supported with label binarization"


def _label_c_indicator_given(call: _Call) -> Bool:
    """`call.y` is the core's float32 cast of a 2-D y of two or more columns (the multilabel form), not codes."""
    var y = call[].y
    return y.given() and y.dense_host(MEMBER_F32) and y.cols >= 2


def _label_c_multilabel(slot: _Slot) -> Bool:
    """A C-form LabelBinarizer fitted on a multilabel indicator (its ANCHOR's y_type_ code 2)."""
    return (Int(slot[].words[4]) == PREP_LABEL_C_BINARIZER and len(slot[].anchor) == 1
            and Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].anchor.unsafe_ptr()))[unsafe_offset=0])
            == _LABEL_Y_MULTILABEL_CODE)


def _label_c_indicator_check(address: Int, count: Int) raises:
    """The door's `_multilabel_buffer` test over `count` float32 cells: each finite and whole, at most two distinct
    values; else its multioutput refusal. Two passes split over the host's cores (bounds, then the cells outside
    them); once per fit or transform of an indicator."""
    if count == 0:
        return
    # a cell: five tests, a conversion and two bounds, or two comparisons in the second pass; the bounds of the whole are
    # the least and the greatest of the tasks' and the counts are integers, whatever the split
    var tasks = host_predict_task_count_work(count, count * 8)
    var chunk = host_predict_chunk(count, tasks)
    var lows = List[Float32](length=max(tasks, 1), fill=Float32(0))
    var highs = List[Float32](length=max(tasks, 1), fill=Float32(0))
    var bad = List[Int](length=max(tasks, 1), fill=0)
    var lows_at = Int(lows.unsafe_ptr())
    var highs_at = Int(highs.unsafe_ptr())
    var bad_at = Int(bad.unsafe_ptr())

    def _bounds(t: Int) {imm address, imm count, imm chunk, imm lows_at, imm highs_at, imm bad_at}:
        var cells = _F32P(unsafe_from_address=address)
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        var low = Float32(0)
        var high = Float32(0)
        var seen = False
        var odd = 0
        for i in range(lo, hi):  # native input marshaling: this task's cells
            var v = cells[unsafe_offset=i]
            # NaN, an infinity, or a fraction (a float32 of magnitude 2**23 or more is whole; Int(v) below it only)
            if v != v or (v - v) != (v - v) or (abs(v) < Float32(8388608.0) and Float32(Int(v)) != v):
                odd += 1
                continue
            if not seen:
                low = v
                high = v
                seen = True
            low = min(low, v)
            high = max(high, v)
        _F32P(unsafe_from_address=lows_at)[unsafe_offset=t] = low
        _F32P(unsafe_from_address=highs_at)[unsafe_offset=t] = high
        # -1: no cell in this task (its bounds are not read)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=t] = odd if (seen or odd > 0) else -1

    if tasks <= 1:
        _bounds(0)
    else:
        host_parallelize(_bounds, tasks)
    var low = Float32(0)
    var high = Float32(0)
    var found = False
    for t in range(len(bad)):  # driver-loop: over the host tasks' bounds
        if bad[t] > 0:
            raise Error(_REFUSE_MULTIOUTPUT)
        if bad[t] < 0:
            continue
        if not found:
            low = lows[t]
            high = highs[t]
            found = True
        low = min(low, lows[t])
        high = max(high, highs[t])

    def _outside(t: Int) {imm address, imm count, imm chunk, imm low, imm high, imm bad_at}:
        var cells = _F32P(unsafe_from_address=address)
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        var odd = 0
        for i in range(lo, hi):  # native input marshaling: this task's cells against the two values
            if cells[unsafe_offset=i] != low and cells[unsafe_offset=i] != high:
                odd += 1
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=t] = odd

    if tasks <= 1:
        _outside(0)
    else:
        host_parallelize(_outside, tasks)
    for t in range(len(bad)):  # driver-loop: over the host tasks' counts
        if bad[t] > 0:
            raise Error(_REFUSE_MULTIOUTPUT)
    _ = len(lows)  # written through their addresses above
    _ = len(highs)


def _fit_label_c_indicator(slot: _Slot, call: _Call, K: Int) raises:
    """FIT of a C-form LabelBinarizer on a multilabel indicator (section note above): neg_label / pos_label as the
    labels fit's, the indicator checked, classes_ range(K) (the door's record), y_type_ code 2."""
    var y = call[].y
    var est = String("LabelBinarizer")
    if K != y.cols:
        raise Error("mojolearn: internal error (please report it): a C-form LabelBinarizer indicator fit takes its column count as call.classes")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(est, call[].fit_output)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or call[].weights.rows > 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelBinarizer member's FIT takes y alone: no sample weights")
    if call[].x.given():
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelBinarizer member's FIT takes y alone: no X")
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count < 2:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelBinarizer is fitted by name (mojolearn_estimator_new_named), which reads neg_label and pos_label")
    var options = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
    var neg = options[unsafe_offset=0]
    var pos = options[unsafe_offset=1]
    _label_c_indicator_check(y.data, y.rows * y.cols)
    slot[].clear()
    slot[].features = K
    slot[].scalars = [Float64(K), Float64(PREP_LABEL_C_FORM), neg, pos]
    slot[].anchor = List[Float32](length=1, fill=Float32(0))
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].anchor.unsafe_ptr()))[unsafe_offset=0] = Int32(
        _LABEL_Y_MULTILABEL_CODE)
    slot[].fitted = True
    call[].value = 0.0
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_label_c(slot, call)


def _transform_label_c_indicator(slot: _Slot, call: _Call, K: Int) raises:
    """TRANSFORM of an indicator-fitted LabelBinarizer (section note above): the door's `_lb_transform_indicator`."""
    var y = call[].y
    var n = y.rows
    if y.cols != K:
        var shown = String("[")
        for c in range(K):  # refusal path: Python's list of the K column classes
            if c > 0:
                shown += ", "
            shown += String(c)
        raise Error("ValueError: mojolearn: classes " + shown + "] mismatch with the " + String(y.cols) + " label columns in y")
    var csr = _csr_answer(call)
    if csr and n == 0:
        _csr_answer_empty(call, 0, K, MEMBER_I32)
        return
    if not csr:
        _label_c_dst(call, n, K, String("LabelBinarizer"))
    if n == 0:
        return
    _label_c_indicator_check(y.data, n * K)
    var prog = EncProgram(slot[].words[1] != 0.0)
    if csr:
        csr_answer_hold(prog, n * K)
    var out = lab_indicator_stage(prog, 1, n * K, Int(slot[].scalars[2]), Int(slot[].scalars[3]),
                                  _region(call))
    var kept = CsrSelectPlan(0, 0, 0)
    if csr:
        kept = csr_answer_stage(prog, out, n, K, n * K, False)
    var seconds: List[Int] = [y.data]
    var arena = _label_run(slot, call, prog, seconds, 0)
    if csr:
        _csr_answer_take(call, Int(arena.unsafe_ptr()), kept, n, K, MEMBER_I32)
    else:
        _label_c_out(call, prog, arena, out, n * K)
    call[].value = 0.0
    _ = arena^


def _fit_label_c(slot: _Slot, call: _Call) raises:
    """FIT of the C form (section note): the class count the core encoded, LabelBinarizer's neg_label / pos_label,
    MultiLabelBinarizer's counts checked; fit_transform's output by the transform's own body."""
    var which = Int(slot[].words[4])
    var est = _label_c_name(which)
    var K = call[].classes
    if which == PREP_LABEL_C_BINARIZER and _label_c_indicator_given(call):
        _fit_label_c_indicator(slot, call, K)  # lane parity-large-a: the 2-D multilabel indicator y
        return
    if K < 1:
        raise Error("mojolearn: internal error (please report it): a C-form " + est + " fit takes the class count the core encoded (call.classes)")
    var m = _label_c_codes(call, est)
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(est, call[].fit_output)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or call[].weights.rows > 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + est + " member's FIT takes y alone: no sample weights")
    if which == PREP_LABEL_C_MULTILABEL:
        if call[].fit_output == 0:
            _ = _label_c_rows(call, m, est)  # the counts' check (fit_transform's transform makes it once below)
    elif call[].x.given():
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + est + " member's FIT takes y alone: no X")
    var neg = 0.0
    var pos = 1.0
    if which == PREP_LABEL_C_BINARIZER:
        if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelBinarizer is fitted by name (mojolearn_estimator_new_named), which reads neg_label and pos_label")
        var options = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        neg = options[unsafe_offset=0]
        pos = options[unsafe_offset=1]
    slot[].clear()
    slot[].features = K
    slot[].scalars = [Float64(K), Float64(PREP_LABEL_C_FORM), neg, pos]
    if which == PREP_LABEL_C_BINARIZER:
        # y_type_: 'binary' (code 0) for at most two classes, else 'multiclass' (1); an int32 word (`_block_view`)
        slot[].anchor = List[Float32](length=1, fill=Float32(0))
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(slot[].anchor.unsafe_ptr()))[unsafe_offset=0] = Int32(
            0 if K <= 2 else 1)
    slot[].fitted = True
    call[].value = 0.0
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        _transform_label_c(slot, call)


def _transform_label_c(slot: _Slot, call: _Call) raises:
    """TRANSFORM of the C form (section note), into the caller's int32 dst; under `_csr_answer` the indicator stays with
    the program and its entries that are not zero are the answer (`csr_answer_stage`; neg_label is 0 there: the schema)."""
    var csr = _csr_answer(call)
    var which = Int(slot[].words[4])
    var est = _label_c_name(which)
    if not slot[].fitted:
        raise Error("RuntimeError: mojolearn: this " + est + " instance is not fitted yet")
    var K = Int(slot[].scalars[0])
    if which == PREP_LABEL_C_BINARIZER:
        # lane parity-large-a: a multilabel indicator y against the fit's form, in the door's words (`_lb_transform`
        # :1156-1160); two compares for a LabelBinarizer of labels
        var indicator = _label_c_indicator_given(call)
        var fitted_indicator = _label_c_multilabel(slot)
        if indicator and not fitted_indicator:
            raise Error("ValueError: mojolearn: The object was not fitted with multilabel input.")
        if fitted_indicator and not indicator:
            raise Error("ValueError: mojolearn: y is not a multilabel indicator; the binarizer was fitted with one")
        if fitted_indicator:
            _transform_label_c_indicator(slot, call, K)
            return
    var m = _label_c_codes(call, est)
    # LabelEncoder / LabelBinarizer transform y alone; `call.x`, when given, is the caller's labels as given, which the
    # core's door lends for the unseen refusal's words only (SHARED NEED 3; audit lane audit-p3-m-prep)
    if which != PREP_LABEL_C_MULTILABEL and call[].x.given() and call[].x.rows * call[].x.cols != m:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + est + " member's TRANSFORM takes y; an X beside it holds the same labels as given")
    if which == PREP_LABEL_C_ENCODER:
        _label_c_dst(call, m, 1, est)
        var unseen = _label_c_unseen(call[].y.data, m)
        # lane onnx-ext: an imported encoder's default code (PREP_LABEL_C_DEFAULT_WORD) answers an unseen label; read
        # only when a label is unseen (the refusal path of every encoder fitted here: one length compare more there)
        if unseen > 0 and len(slot[].scalars) <= PREP_LABEL_C_DEFAULT_WORD:
            raise Error(_label_c_unseen_text(call[].x, call[].y.data, m))
        if m > 0:
            unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].dst.data),
                          src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=call[].y.data), count=m)
        if unseen > 0:
            _label_c_fill_unseen(call[].dst.data, m, Int32(Int(slot[].scalars[PREP_LABEL_C_DEFAULT_WORD])))
        call[].value = 0.0
        return
    var region = _region(call)
    var codes = _label_c_codes_f32(call[].y.data if m > 0 else 0, m)
    var seconds: List[Int] = [Int(codes.unsafe_ptr())]
    var prog = EncProgram(slot[].words[1] != 0.0)
    var out = 0
    var words = 0
    var n = m
    var W = K
    if which == PREP_LABEL_C_BINARIZER:
        W = 1 if K <= 2 else K
        if csr and m == 0:
            _csr_answer_empty(call, 0, W, MEMBER_I32)
            return
        if csr:
            csr_answer_hold(prog, m * W)
        else:
            _label_c_dst(call, m, W, est)
        if m == 0:
            return
        out = _lab_bin_program(prog, PREP_LABEL_CODES, m, 1, 0, K, K, W, Int(slot[].scalars[2]),
                               Int(slot[].scalars[3]), region, False)
        words = m * W
    else:
        var rows = _label_c_rows(call, m, est)
        n = call[].x.rows
        if csr and (n == 0 or m == 0):
            _csr_answer_empty(call, n, K, MEMBER_I32)
            return
        if csr:
            csr_answer_hold(prog, n * K)
        else:
            _label_c_dst(call, n, K, est)
        if n == 0:
            return
        out = _mlb_program(prog, PREP_LABEL_SCATTER | PREP_LABEL_CODES, m, 1, 0, Int(rows.unsafe_ptr()), K, K, n,
                           region, False)
        words = n * K
        _ = len(rows)  # read in place by the builder above (`put_floats_at`)
    var kept = CsrSelectPlan(0, 0, 0)
    if csr:
        kept = csr_answer_stage(prog, out, n, W, min(words, m), False)  # (an entry a label at most)
    var arena = _label_run(slot, call, prog, seconds, 0)
    if csr:
        _csr_answer_take(call, Int(arena.unsafe_ptr()), kept, n, W, MEMBER_I32)
    else:
        _label_c_out(call, prog, arena, out, words)
    call[].value = 0.0
    _ = arena^
    _ = len(codes)  # read by the run above


def _inverse_label_c(slot: _Slot, call: _Call) raises:
    """INVERSE_TRANSFORM of the C form (section note): the int32 codes into dst, which the core's door decodes."""
    var which = Int(slot[].words[4])
    var est = _label_c_name(which)
    if not slot[].fitted:
        raise Error("RuntimeError: mojolearn: this " + est + " instance is not fitted yet")
    var K = Int(slot[].scalars[0])
    if which == PREP_LABEL_C_MULTILABEL:
        _inverse_mlb_c(slot, call, K, est)  # lane lack-b2: the ragged output as two RESULT blocks
        return
    if which == PREP_LABEL_C_ENCODER:
        # the codes: `call.y` as the caller gave them (int32, int64 or float32 after the core's cast)
        var y = call[].y
        var n = y.rows * y.cols if y.given() else 0
        if y.given() and y.cols != 1 and y.rows != 1:
            raise Error("ValueError: mojolearn core: LabelEncoder.inverse_transform takes a vector of codes")
        if y.given() and not (y.dense_host(MEMBER_I32) or y.dense_host(MEMBER_I64) or y.dense_host(MEMBER_F32)):
            raise Error("TypeError: mojolearn core: LabelEncoder.inverse_transform takes int32, int64 or float codes")
        _label_c_dst(call, n, 1, est)
        if _label_c_inverse_codes(y.data, y.dtype, n, K, call[].dst.data) > 0:
            # a code outside 0 .. K-1 (or not whole) is never looked up: scikit-learn's ValueError, naming the codes
            # as the transform's refusal names its labels
            raise Error(_label_c_bad_codes_text(y, n, K))
        call[].value = 0.0
        return
    # LabelBinarizer: Y (X) through the door's unbinarize program; its float codes into dst as int32
    var x = call[].x
    var multilabel = _label_c_multilabel(slot)  # lane parity-large-a: an indicator fit answers an n x K indicator
    var W = K if multilabel else (1 if K <= 2 else K)
    _dense(x, "Y", est)
    if x.cols != W:
        raise Error("ValueError: mojolearn: Y has " + String(x.cols) + " columns, expected " + String(W))
    var n = _rows(call)
    _label_c_dst(call, n, K if multilabel else 1, est)
    if n == 0:
        return
    var neg = slot[].scalars[2]
    var pos = slot[].scalars[3]
    var threshold = (neg + pos) / 2.0
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0 and call[].param_count >= 2:
        var options = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if options[unsafe_offset=1] != 0.0:
            threshold = options[unsafe_offset=0]  # threshold given (word 1 the schema's none flag)
    if multilabel:
        # the door's `_lb_inverse` LAB_Y_MULTILABEL (:1227-1230, :1270-1271): every cell against the threshold, the
        # n x K int32 indicator copied out of the program's words (no gather: classes_ are the column indices)
        var mprog = EncProgram(slot[].words[1] != 0.0)
        var mplan = lab_unbinarize_stage(mprog, LabelUnbinarize(LAB_Y_MULTILABEL, n, K, K, 0, threshold, False,
                                                                LabelCats(LAB_NONE, 0, 0), False))
        var marena = _label_run(slot, call, mprog, List[Int](), 0)
        _label_c_out(call, mprog, marena, mplan.words, n * K)
        call[].value = 0.0
        _ = marena^
        return
    var target = LAB_Y_BINARY if K <= 2 else LAB_Y_MULTICLASS
    var prog = EncProgram(slot[].words[1] != 0.0)
    var plan = lab_unbinarize_stage(prog, LabelUnbinarize(target, n, W, K, 0, threshold, False,
                                                          LabelCats(LAB_NONE, 0, 0), False))
    var arena = _label_run(slot, call, prog, List[Int](), 0)
    var src = Int(_label_base(call, arena).unsafe_offset(plan.codes))
    var dst = call[].dst.data
    var tasks = host_predict_task_count_work(n, n * 4)  # a row: one test, two conversions, one store of its own word
    var chunk = host_predict_chunk(n, tasks)

    def _codes(t: Int) {imm src, imm dst, imm n, imm K, imm chunk}:
        var codes = _F32P(unsafe_from_address=src)
        var written = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native output marshaling: this task's float codes as int32
            # one class: both codes name it (the door's doubled table), so every row is class 0
            written[unsafe_offset=i] = Int32(0) if K <= 1 else Int32(Int(codes[unsafe_offset=i]))

    if tasks <= 1:
        _codes(0)
    else:
        host_parallelize(_codes, tasks)
    call[].value = 0.0
    _ = arena^


#: Lane lack-b2: MultiLabelBinarizer.inverse_transform's RAGGED OUTPUT (by name only, the last call's answer): the set
#: classes of every row, row after row, as int32 class codes (the adapter maps them through classes_, as every class
#: code output: C_LIBRARY_PASS3_SPEC.md 9.7), and each row's count (int64); the core's door copies both into a RESULT
#: (core/member_host_door.mojo `_result_exports`).
comptime PREP_BLOCK_MLB_LABELS = MEMBER_BLOCK_FAMILY + 20
comptime PREP_BLOCK_MLB_COUNTS = MEMBER_BLOCK_FAMILY + 21


def _inverse_mlb_c(slot: _Slot, call: _Call, K: Int, est: String) raises:
    """MultiLabelBinarizer.inverse_transform (the door's `_mlb_inverse`, bindings/prep_labels_native_door.mojo
    :2033-2108): per row of the indicator yt (`call.x`, n x c float32 after the core's cast) the classes whose cell is
    set (nonzero or NaN: Python's truth test), in column order; a set cell at a column past the K classes is the
    door's IndexError. Two passes over the n x c cells, split over the host's cores by rows: each row's count, then
    (after one prefix over the n counts, serial by nature) each row's codes at its offset."""
    var x = call[].x
    if call[].row_index.rows > 0:
        raise Error("TypeError: mojolearn core: " + est + ".inverse_transform reads a whole host yt")
    _dense(x, "yt", est)
    var n = x.rows
    var c = x.cols
    slot[].mlb_counts = List[Int64](length=n, fill=Int64(0))
    if n == 0:
        slot[].mlb_codes = List[Int32]()
        call[].value = 0.0
        return
    var src = x.data
    var counts_at = Int(slot[].mlb_counts.unsafe_ptr())
    # a cell and pass: one test, one count or one code stored where the counts before it say; a row: its two bounds
    var tasks = host_predict_task_count_work(n, n * (2 * c + 4))
    var chunk = host_predict_chunk(n, tasks)
    var past = List[Int](length=max(tasks, 1), fill=0)  # per task: a set cell past the classes
    var past_at = Int(past.unsafe_ptr())

    def _count(t: Int) {imm src, imm counts_at, imm past_at, imm n, imm c, imm K, imm chunk}:
        var cells = _F32P(unsafe_from_address=src)
        var counts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=counts_at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var bad = 0
        for i in range(lo, hi):  # native output marshaling: this task's rows of the indicator
            var hits = 0
            for j in range(c):  # one row's cells
                if cells[unsafe_offset=i * c + j] != 0:  # NaN is set too (Python's truth of a float)
                    if j >= K:
                        bad += 1
                    hits += 1
            counts[unsafe_offset=i] = Int64(hits)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=past_at)[unsafe_offset=t] = bad

    if tasks <= 1:
        _count(0)
    else:
        host_parallelize(_count, tasks)
    for t in range(len(past)):  # small-loop(the tasks' flags)
        if past[t] > 0:
            raise Error("IndexError: list index out of range")
    var offsets = List[Int](length=n + 1, fill=0)
    for i in range(n):  # serial by nature: the prefix of the n row counts
        offsets[i + 1] = offsets[i] + Int(slot[].mlb_counts[i])
    var total = offsets[n]
    slot[].mlb_codes = List[Int32](length=total, fill=Int32(0))
    var codes_at = Int(slot[].mlb_codes.unsafe_ptr())
    var offsets_at = Int(offsets.unsafe_ptr())

    def _fill(t: Int) {imm src, imm codes_at, imm offsets_at, imm n, imm c, imm chunk}:
        var cells = _F32P(unsafe_from_address=src)
        var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at)
        var starts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=offsets_at)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native output marshaling: this task's rows' class codes
            var at = starts[unsafe_offset=i]
            for j in range(c):  # one row's cells
                if cells[unsafe_offset=i * c + j] != 0:
                    codes[unsafe_offset=at] = Int32(j)
                    at += 1

    if tasks <= 1:
        _fill(0)
    else:
        host_parallelize(_fill, tasks)
    _ = len(offsets)  # read through offsets_at above
    _ = len(past)
    call[].value = 0.0


def _label_c_inverse_codes(address: Int, dtype: Int, n: Int, K: Int, dst: Int) -> Int:
    """LabelEncoder.inverse_transform's codes (int32, int64 or float32) as int32 into `dst`, split over the host's
    cores; returns how many are not a class index (outside 0 .. K-1, or not whole), which the caller refuses."""
    if n == 0:
        return 0
    var tasks = host_predict_task_count_work(n, n * 8)  # a code: its type, its range, its wholeness, its own word stored
    var chunk = host_predict_chunk(n, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var at = Int(counts.unsafe_ptr())

    def _codes(t: Int) {imm address, imm dtype, imm n, imm K, imm dst, imm at, imm chunk}:
        var written = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        var bad = 0
        for i in range(lo, hi):  # native input marshaling: this task's codes
            var code = -1
            if dtype == MEMBER_I32:
                code = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i])
            elif dtype == MEMBER_I64:
                var wide = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]
                code = Int(wide) if wide >= 0 and wide < Int64(K) else -1
            else:
                var v = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]
                code = Int(v) if (v == v and v >= 0.0 and v < Float32(K) and Float32(Int(v)) == v) else -1
            if code < 0 or code >= K:
                bad += 1
                code = 0
            written[unsafe_offset=i] = Int32(code)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=t] = bad

    if tasks <= 1:
        _codes(0)
    else:
        host_parallelize(_codes, tasks)
    var total = 0
    for t in range(len(counts)):  # driver-loop: over the host tasks' counts
        total += counts[t]
    return total


# ---------------------------------------------------------------- Scrublet (kind 19, lane M-PREP)
# The doublet detector through the C library (C_LIBRARY_PASS3_SPEC.md 1.6 / 7.1 M-PREP: "a Prep kind 19"). The Python
# class keeps its own door (bindings/prep_scprep_native_door.mojo `_scrublet_fit`); this kind runs THE SAME RUN, moved
# to x_prep/scrublet_run.mojo (spec Q11: the door imports it from there), in the door's order and words, over the
# same tables (the Scrublet, PCA and neighbors entries of the route's mode and vendor; the C library publishes them
# once, core/member_route_rows_fam2f.mojo `fam2f_route_words`), so a C fit and a Python fit on one column are the same
# bits.
#   NEW words (core/schema/prep.json Scrublet): [19, sim_doublet_ratio, n_neighbors, expected_doublet_rate,
#     stdev_doublet_rate, n_prin_comps, log_transform, threshold given (0: None, automatic), threshold, random_state,
#     n_neighbors given (0: None, round(0.5 sqrt(n)))], every parameter's kind and range checked by the schema in the
#     door's words; the size checks (`db_check`) here, after X, as the door makes them.
#   FIT: dense X (n cells x G genes, float32; the door also takes CSR X, which the C library has no input form for
#     yet: C_LIBRARY_PASS3_SPEC.md 9.6 sparse X); gene_mask lent at the fit as the core's aux array (MEMBER_SEEDS_LENT,
#     `call.y`: G values, each 0 or 1), none: every gene. fit_output PREDICT (fit_predict): predicted_doublets_ as
#     n int32 0 / 1 values into dst.
#   Blocks: SCALARS [n_features_in_, threshold_, detected_doublet_rate_, detectable_doublet_fraction_,
#     overall_doublet_rate_ (NaN for the door's None: no simulated doublet above the threshold), n_neighbors_, n, m];
#     CENTER doublet_scores_ (n), SCALE doublet_errors_ (n), EXTRA doublet_scores_sim_ (m), ANCHOR doublet_errors_sim_
#     (m), ANCHOR_KIND z_scores_ (n), GROUPS doublet_parents_ (m x 2 int32 words), INFREQUENT predicted_doublets_ (n int32
#     words, 0 / 1).
# PREP_KIND_SCRUBLET (19): core/prep_kinds.mojo
comptime PREP_SCRUBLET_PARAM_COUNT = 11
comptime _SCRUBLET_SCALARS = 8
comptime _SCRUBLET_NO_MODES = "RuntimeError: mojolearn Scrublet: the automatic threshold found no two modes in the simulated doublets' score histogram; pass threshold= explicitly"


def _scrublet_key(call: _Call) -> NeighborsEntryKey:
    """The (mode, vendor word) of the tables the fit reads: the route's mode, and its vendor on a device route (one
    with the device transport's PREP_ROUTE_OUT; core/member_route_rows_fam2f.mojo), 0 on the CPU column."""
    var vendor = call[].route.vendor if _region(call) else 0
    return NeighborsEntryKey(call[].route.mode, vendor)


def _i32_words(values: List[Int32], count: Int) -> List[Float32]:
    """`count` int32 values kept as the float32 slots of a block (their bits; read back as MEMBER_I32)."""
    var words = List[Float32](length=count, fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())),
                      src=values.unsafe_ptr(), count=count)
    return words^


def _scrublet_flags(predicted: List[UInt8], n: Int) -> List[Int32]:
    """The n called-doublet bytes as int32 0 / 1 words (the block's and fit_predict's form), split over the host's
    cores."""
    var flags = List[Int32](length=max(n, 1), fill=Int32(0))
    if n == 0:
        return flags^
    var src = Int(predicted.unsafe_ptr())
    var dst = Int(flags.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, 2 * n)  # a row: one byte widened into its own word
    var chunk = host_predict_chunk(n, tasks)

    def _widen(t: Int) {imm src, imm dst, imm n, imm chunk}:
        var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src)
        var written = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # native output marshaling: this task's rows
            written[unsafe_offset=i] = Int32(bytes[unsafe_offset=i])

    if tasks <= 1:
        _widen(0)
    else:
        host_parallelize(_widen, tasks)
    _ = len(predicted)  # read through `src` above
    return flags^


def _f32_part(values: List[Float32], first: Int, count: Int) -> List[Float32]:
    var words = List[Float32](unsafe_uninit_length=count)  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=values.unsafe_ptr().unsafe_offset(first), count=count)
    return words^


def _fit_scrublet(slot: _Slot, call: _Call) raises:
    """Scrublet.fit / fit_predict (section note): the door's `_scrublet_fit` after its parameter reads (the schema's
    stages), then the one RUN, then the fitted blocks."""
    var est = String("Scrublet")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_PREDICT:
        member_unsupported(est, call[].fit_output)
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or call[].weights.rows > 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Scrublet member's FIT takes X only: no sample weights")
    # A CSR X (MEMBER_X_CSR, lane sparse: the C library's sparse X admitted by core/sparse_admit.mojo, the block's int32
    # offsets / columns and float32 values): the RUN's CSR form (x_prep/scrublet.mojo `db_total_csr` / `db_row_csr`, the
    # Python door's `_scrublet_fit` on a CSR); else the dense rows as before
    var csr = (call[].flags & MEMBER_X_CSR) != 0
    var x_at = call[].x.data
    var ptr_at = 0
    var idx_at = 0
    var nnz = 0
    if csr:
        var block = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        ptr_at = block[unsafe_offset=0]
        idx_at = block[unsafe_offset=1]
        x_at = block[unsafe_offset=2]
        nnz = block[unsafe_offset=3]
    else:
        _dense(call[].x, "X", est)
    var n = call[].x.rows
    var genes_all = call[].x.cols
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    # the gene mask (the door's `_scrublet_genes`): the lent aux array, else every gene
    var genes = List[Int32](length=max(genes_all, 1), fill=Int32(0))
    var g = genes_all
    if (call[].flags & MEMBER_SEEDS_LENT) != 0 and call[].y.given():
        var mask = call[].y
        var count = mask.rows * mask.cols
        if not mask.dense_host(MEMBER_F32) or (mask.rows != 1 and mask.cols != 1):
            raise Error("TypeError: mojolearn Scrublet: gene_mask must be None or a 1-D boolean mask")
        if count != genes_all:
            raise Error("ValueError: mojolearn Scrublet: gene_mask must have one entry per gene (" + String(genes_all)
                        + "), got " + String(count))
        var marks = List[UInt8](length=max(genes_all, 1), fill=UInt8(0))
        var values = _F32P(unsafe_from_address=mask.data)
        for j in range(genes_all):  # driver-loop: over the genes (the mask, feature metadata)
            if values[unsafe_offset=j] != 0.0 and values[unsafe_offset=j] != 1.0:
                raise Error("TypeError: mojolearn Scrublet: gene_mask must be None or a 1-D boolean mask")
            marks[j] = UInt8(1) if values[unsafe_offset=j] != 0.0 else UInt8(0)
        g = scrublet_mask_genes(Int(marks.unsafe_ptr()), genes_all, Int(genes.unsafe_ptr()))
        _ = len(marks)  # read through its address above
    elif genes_all > 0:
        scrublet_every_gene(Int(genes.unsafe_ptr()), genes_all)
    var ratio = w[unsafe_offset=1]
    var rho = w[unsafe_offset=3]
    var se_rho = w[unsafe_offset=4]
    var comps = Int(w[unsafe_offset=5])
    var log_transform = w[unsafe_offset=6] != 0.0
    var automatic = w[unsafe_offset=7] == 0.0
    var seed = seed_of_word(w[unsafe_offset=9])  # the seed's int64 bits (prep.json Scrublet pack word_bits; parity-wiring, seeds W9)
    var m = Int(Float64(n) * ratio)
    var k = db_round_half_even(0.5 * dsqrt64(Float64(n))) if w[unsafe_offset=10] == 0.0 else Int(w[unsafe_offset=2])
    var k_adj = db_round_half_even(Float64(k) * (1.0 + Float64(m) / Float64(max(n, 1))))
    db_check(n, genes_all, g, m, k, k_adj, comps)
    var cells = n + m
    var scores = List[Float32](length=cells, fill=Float32(0))
    var errors = List[Float32](length=cells, fill=Float32(0))
    var zvals = List[Float32](length=n, fill=Float32(0))
    var pairs = List[Int32](length=2 * m, fill=Int32(0))
    var predicted = List[UInt8](length=n, fill=UInt8(0))
    var thr_word = List[Float32](length=1, fill=Float32(w[unsafe_offset=8]))
    var above = List[Int32](length=2, fill=Int32(0))
    var request = ScrubletRequest(x_at, ptr_at, idx_at, Int(genes.unsafe_ptr()), n, genes_all, nnz, csr, g, m, seed,
                                  log_transform, comps, k, k_adj, rho, se_rho, automatic)
    var outputs = ScrubletOutputs(Int(scores.unsafe_ptr()), Int(errors.unsafe_ptr()), Int(zvals.unsafe_ptr()),
                                  Int(pairs.unsafe_ptr()), Int(thr_word.unsafe_ptr()), Int(above.unsafe_ptr()),
                                  Int(predicted.unsafe_ptr()))
    var status = scrublet_run(_scrublet_key(call), request, outputs)
    _ = len(genes)  # read by the run through its address
    if status != DB_THRESHOLD_OK:
        raise Error(String(_SCRUBLET_NO_MODES))
    var detected = Float64(Int(above[0])) / Float64(n)
    var detectable = Float64(Int(above[1])) / Float64(m)
    var overall = detected / detectable if Int(above[1]) > 0 else nan[DType.float64]()
    var flags = _scrublet_flags(predicted, n)
    slot[].clear()
    slot[].center = _f32_part(scores, 0, n)
    slot[].scale = _f32_part(errors, 0, n)
    slot[].extra = _f32_part(scores, n, m)
    slot[].anchor = _f32_part(errors, n, m)
    slot[].anchor_kind = zvals^
    slot[].groups_words = _i32_words(pairs, 2 * m)
    slot[].inf_words = _i32_words(flags, n)
    slot[].scalars = [Float64(genes_all), Float64(thr_word[0]), detected, detectable, overall, Float64(k), Float64(n),
                      Float64(m)]
    slot[].features = genes_all
    slot[].fitted = True
    call[].value = 0.0
    if call[].fit_output == MEMBER_OP_PREDICT:
        var dst = call[].dst
        if not dst.dense_host(MEMBER_I32) or dst.rows * dst.cols != n or (dst.cols != 1 and dst.rows != 1):
            raise Error("ValueError: mojolearn core: Scrublet.fit_predict writes " + String(n)
                        + " int32 values (1 for a called doublet) into dst")
        if n > 0:
            unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst.data),
                          src=flags.unsafe_ptr(), count=n)


def _apply_sc_pointwise(slot: _Slot, call: _Call, inverse: Bool) raises:
    """The door's `_log_transform` / `_asinh_apply` (`inverse`: sinh(x) * cofactor), in the caller's arena under
    MEMBER_DST_ARENA (no copy; `call.value` the output's word), else into dst (dense: n x d; CSR: 1 x nnz)."""
    var estimator = _name(slot)
    var func = _func_kind(slot)
    if not slot[].fitted and not func:
        # (lane w550-a1: FunctionTransformer is stateless, scikit-learn's requires_fit False: X's own width before fit)
        raise Error(_prep_not_fitted(estimator))
    _whole(call, estimator)
    _dst_rows(call, estimator)
    var csr = (call[].flags & MEMBER_X_CSR) != 0
    if func and csr:
        raise Error(_func_sparse_text())
    if func and call[].fit_output == 0:  # (a fit_transform's X was read by its fit)
        _func_validate(slot, call)
    var d = slot[].features if slot[].fitted else call[].x.cols
    if call[].x.cols != d:
        raise Error("ValueError: mojolearn: X has " + String(call[].x.cols) + " features, " + estimator
                    + " was fitted with " + String(d))
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    if call[].params != 0 and call[].param_count == PREP_SC_POINTWISE_PARAM_COUNT:
        var given_words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if given_words[unsafe_offset=0] == Float64(PREP_KIND_SC_POINTWISE):
            w = given_words
    var op = PREP_SC_FUNC if func else Int(w[unsafe_offset=1])  # a FunctionTransformer reads no caller words (its words are its own)
    if inverse and op != PREP_SC_ASINH and op != PREP_SC_FUNC:
        member_unsupported(estimator, MEMBER_OP_INVERSE_TRANSFORM)
    var n = _rows(call)
    var seconds = List[Int]()
    var x = SpInput(n, d, False, 0, -1, -1, -1, 0)
    if csr:
        if call[].row_index.rows > 0:
            raise Error("mojolearn: internal error (please report it): a CSR X is read whole (no row index)")
        var block = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        n = call[].x.rows
        x = SpInput(n, d, True, -1, 1, 2, 3, block[unsafe_offset=3])
        seconds = [block[unsafe_offset=0], block[unsafe_offset=1], block[unsafe_offset=2]]
    else:
        _x_rows(call, estimator)
    var count = x.nnz if csr else n * d
    var given = (call[].flags & MEMBER_DST_ARENA) != 0
    if not given and (call[].dst.rows * call[].dst.cols != count):
        raise Error("ValueError: the output buffer holds " + String(count) + " values")
    if count == 0:
        return
    var prog = EncProgram(slot[].words[4] != 0.0)
    var region = _region(call)
    var o: Int
    if op == PREP_SC_FUNC:
        # FunctionTransformer (lane w550-a1): func's (word 2) or inverse_func's (word 3) operation, the state's words
        # (its functions are construction parameters, never a transform's)
        # and its kw_args (or inv_kw_args) words, once per call
        var side = _func_side(slot[].words, inverse)
        o = func_stage(prog, x, side[0], side[1], side[2], region)
    elif op == PREP_SC_ASINH:
        o = asinh_stage(prog, x, w[unsafe_offset=3], inverse, region)
    else:
        o = log1p_stage(prog, x, w[unsafe_offset=3], w[unsafe_offset=2] != 0.0, region)
    var stays = _kept_by(call, prog, o, count)
    var at = _enc_arena_at(call, prog, given, estimator)
    var host_words = _enc_arena_words(prog, call[].route.flags)
    var output = call[].dst.data if at == 0 else at + 4 * host_words
    var arena = _enc_run(call, prog, seconds, output, True, at)  # no fitted block: no state copy
    _ = len(prog.consts_f)  # the program's own input words live past the run
    if given:
        call[].value = Float64(host_words if prog.out_words > 0 else o)
    elif prog.out_words == 0 and not stays:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data),
            src=_F32P(unsafe_from_address=Int(arena.unsafe_ptr())).unsafe_offset(o), count=count)
    _ = arena^


def _block_view(slot: _Slot, block: Int) raises -> MemberMatrix:
    if block == PREP_BLOCK_CENTER:
        return MemberMatrix(Int(slot[].center.unsafe_ptr()), 1, len(slot[].center))
    if block == PREP_BLOCK_SCALE:
        return MemberMatrix(Int(slot[].scale.unsafe_ptr()), 1, len(slot[].scale))
    if block == PREP_BLOCK_EXTRA:
        if slot[].extra_at != 0:
            return _target_enc(slot)
        if slot[].kind() == PREP_KIND_QUANTILE and slot[].features > 0 and len(slot[].extra) > 0 and (
                len(slot[].extra) % slot[].features == 0):
            # quantiles_ is n_quantiles_ x features (`_fit_quantile`), scikit-learn's shape; it was exported 1 x (q*d)
            return MemberMatrix(Int(slot[].extra.unsafe_ptr()), len(slot[].extra) // slot[].features, slot[].features)
        return MemberMatrix(Int(slot[].extra.unsafe_ptr()), 1, len(slot[].extra))
    if block == PREP_BLOCK_ANCHOR:
        if _label_c(slot):
            # kind 18's C form: LabelBinarizer's y_type_ code, an int32 word (lane M-PREP; empty otherwise)
            return MemberMatrix(Int(slot[].anchor.unsafe_ptr()), 1, len(slot[].anchor), MEMBER_I32)
        return MemberMatrix(Int(slot[].anchor.unsafe_ptr()), 1, len(slot[].anchor))
    if block == PREP_BLOCK_GROUPS:
        if slot[].kind() == PREP_KIND_TARGET:
            # TargetEncoder's one-call fit: target_type_'s code, one int32 word (lane M-PREP; empty after a door's fit)
            return MemberMatrix(Int(slot[].groups_words.unsafe_ptr()), 1, len(slot[].groups_words), MEMBER_I32)
        if slot[].kind() == PREP_KIND_SCRUBLET:
            # Scrublet: doublet_parents_, m x 2 int32 words (lane M-PREP)
            return MemberMatrix(Int(slot[].groups_words.unsafe_ptr()), len(slot[].groups_words) // 2, 2, MEMBER_I32)
        return MemberMatrix(Int(slot[].groups_words.unsafe_ptr()), 1, len(slot[].groups_words))
    if block == PREP_BLOCK_INFREQUENT:
        return MemberMatrix(Int(slot[].inf_words.unsafe_ptr()), 1, len(slot[].inf_words), _block_dtype(slot, block))
    if block == PREP_BLOCK_DROP_IDX:
        return MemberMatrix(Int(slot[].drop_idx.unsafe_ptr()), 1, len(slot[].drop_idx), _block_dtype(slot, block))
    if slot[].kind() == PREP_KIND_TARGET:
        # TargetEncoder's one-call fit: the K classes as float64 words (two float32 words each; lane M-PREP), int64
        # words for an integer y's classes (lane w35-core, `target_i64`)
        return MemberMatrix(Int(slot[].anchor_kind.unsafe_ptr()), 1, len(slot[].anchor_kind) // 2,
                            MEMBER_I64 if slot[].target_i64 else MEMBER_F64)
    return MemberMatrix(Int(slot[].anchor_kind.unsafe_ptr()), 1, len(slot[].anchor_kind))


#: TargetEncoder's LIST attributes (audit lane audit-p3-m-prep; core/schema/prep.json categories_ / encodings_, the
#: schema's "list" form, core/member_schema_run.mojo `schema_attribute_item`): item j of categories_ is export block
#: PREP_TARGET_LIST_BLOCK + 2 j, item j of encodings_ block PREP_TARGET_LIST_BLOCK + 2 j + 1, each a view of the
#: state's words (no copy): the first sizes[j] words of row j of the category block (the Python PACK's
#: `CatAuto.column(j)`), and the sizes[j] x T encodings of column j at j x cmax x T in the encodings (its `_take1` of
#: `enc_word + j cmax T`). Named by block number only (not by index); read once per item asked.
comptime PREP_TARGET_LIST_BLOCK = MEMBER_BLOCK_FAMILY + 16


def _target_list_view(slot: _Slot, item: Int) raises -> MemberMatrix:
    var j = item // 2
    if item < 0 or j >= len(slot[].scale) or len(slot[].scalars) < 4:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TargetEncoder member has no list block " + String(PREP_TARGET_LIST_BLOCK + item))
    var size = Int(slot[].scale[j])
    if item % 2 == 0:
        if j < len(slot[].texts) and slot[].texts[j].text:
            # lane w938a: a column of texts answers texts, as the encoders' (`_list_view`)
            return MemberMatrix(Int(slot[].texts[j].shown.unsafe_ptr()), 1, len(slot[].texts[j].shown), MEMBER_LABELS_TEXT)
        var kmax = Int(slot[].scalars[1])
        return MemberMatrix(Int(slot[].center.unsafe_ptr()) + 4 * j * kmax, 1, size)
    var per = Int(slot[].scalars[3]) * Int(slot[].scalars[2])  # cmax x T
    var enc = _target_enc(slot)
    if per <= 0 or (j + 1) * per > enc.rows * enc.cols:
        raise Error("AttributeError: mojolearn: this TargetEncoder holds no encodings of column " + String(j))
    return MemberMatrix(enc.data + 4 * j * per, 1, size * Int(slot[].scalars[2]))


#: Lane lack-b2: the fitted attributes the old PACK built from the fitted blocks (bindings/member_prep_boundary_door.mojo
#: `_pack_stateless_fitted` powers_, `_pack_kbins` n_bins_; bindings/prep_encode_cats_pack.mojo `encode_drop_fields`
#: drop_idx_), int64 words kept by the state (`slot.derived`, built once per fitted state by `_derive`), exported by
#: name only (not by index: never a saved block, a load rebuilds them): PolynomialFeatures' powers_
#: (n_output_features_ x n_features_in_), KBinsDiscretizer's n_bins_ (1 x n_features_in_), OneHotEncoder's drop_idx_
#: (1 x n_features_in_, -1 a column with no dropped category; 1 x 0 for drop=None, Python's None).
comptime PREP_BLOCK_DERIVED = MEMBER_BLOCK_FAMILY + 15


def _derive(slot: _Slot):
    """`slot.derived` of a fitted PolynomialFeatures / KBinsDiscretizer / OneHotEncoder (PREP_BLOCK_DERIVED's note), from
    its fitted blocks: once per fit or import, a handful of feature-metadata words (serial by nature)."""
    var kind = slot[].kind()
    slot[].derived = List[Int64]()
    if kind == PREP_KIND_POLYNOMIAL and len(slot[].scalars) >= 2:
        # powers_[t, j]: how often feature j occurs in term t (x_prep `_poly_powers`, the door's `_fit`)
        var d = Int(slot[].scalars[0])
        var nout = Int(slot[].scalars[1])
        var index = List[Int](capacity=len(slot[].center))
        var start = List[Int](capacity=len(slot[].scale))
        for i in range(len(slot[].center)):  # driver-loop: over polynomial term table words (feature metadata)
            index.append(Int(slot[].center[i]))
        for i in range(len(slot[].scale)):  # driver-loop: over polynomial term starts (feature metadata)
            start.append(Int(slot[].scale[i]))
        if d < 1 or nout < 0 or len(start) < nout + 1:
            return
        slot[].derived = List[Int64](length=max(nout, 1) * d, fill=Int64(0))
        _poly_powers(I64P(unsafe_from_address=Int(slot[].derived.unsafe_ptr())), d, nout, index, start)
    elif kind == PREP_KIND_KBINS:
        # n_bins_: each column's edge count less one (the door's `_kbins_fit`: `dest[j] = count - 1`)
        slot[].derived = List[Int64](capacity=len(slot[].scale))
        for j in range(len(slot[].scale)):  # driver-loop: over the per-column edge counts (feature metadata)
            slot[].derived.append(Int64(Int(slot[].scale[j]) - 1))
    elif kind == PREP_KIND_ONEHOT:
        # drop_idx_: the dropped category's index per column (-1: None), as `encode_drop_fields`; empty for drop=None
        slot[].derived = List[Int64](capacity=len(slot[].drop_idx))
        for j in range(len(slot[].drop_idx)):  # driver-loop: over the per-column drop indices (feature metadata)
            slot[].derived.append(Int64(Int(slot[].drop_idx[j])))


def _derived_view(slot: _Slot) raises -> MemberMatrix:
    """PREP_BLOCK_DERIVED of a fitted state (its note): a view of `slot.derived`, no copy."""
    var kind = slot[].kind()
    if kind == PREP_KIND_POLYNOMIAL:
        var d = Int(slot[].scalars[0])
        return MemberMatrix(Int(slot[].derived.unsafe_ptr()), len(slot[].derived) // d if d > 0 else 0, d, MEMBER_I64)
    if kind == PREP_KIND_KBINS or kind == PREP_KIND_ONEHOT:
        return MemberMatrix(Int(slot[].derived.unsafe_ptr()), 1, len(slot[].derived), MEMBER_I64)
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(PREP_BLOCK_DERIVED))


def _list_view(slot: _Slot, item: Int) raises -> MemberMatrix:
    """Item `item` of the LIST attributes of block PREP_TARGET_LIST_BLOCK + item (lane lack-b2; TargetEncoder's are
    `_target_list_view`), each a view of the state's words (no copy), the old PACK's per-column arrays: item 2 j of
    OrdinalEncoder's / OneHotEncoder's categories_ (row j's first sizes[j] words of the category block, the Python
    PACK's `CatAuto.column(j)`), of KBinsDiscretizer's bin_edges_ (row j's n_bins_[j] + 1 edges, `_pack_kbins`), of
    SplineTransformer's bsplines_ (row j of the knot block, `_pack_spline`). Odd items: an encoder's item 2 j + 1 is
    infrequent_categories_[j] (lane w520-s5a, `_inf_values_build`); no other kind has one."""
    var kind = slot[].kind()
    var j = item // 2
    var d = Int(slot[].scalars[0]) if len(slot[].scalars) > 0 else 0
    if item >= 0 and j < len(slot[].texts) and slot[].texts[j].text:
        # lane w938: a column of texts answers texts, each with its NUL (`enc_texts_shown`)
        if item % 2 == 1:
            return MemberMatrix(Int(slot[].texts[j].rare.unsafe_ptr()), 1, len(slot[].texts[j].rare), MEMBER_LABELS_TEXT)
        return MemberMatrix(Int(slot[].texts[j].shown.unsafe_ptr()), 1, len(slot[].texts[j].shown), MEMBER_LABELS_TEXT)
    if _encoder(kind) and item >= 0 and item % 2 == 1 and j < d and j < len(slot[].inf_values):
        # lane w520-s5a: item 2 j + 1 of an encoder is infrequent_categories_[j] (`_inf_values_build`; 0 words: None)
        var held = len(slot[].inf_values[j])
        return MemberMatrix(Int(slot[].inf_values[j].unsafe_ptr()), 1, held)
    if item < 0 or item % 2 != 0 or j >= d:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no list block " + String(PREP_TARGET_LIST_BLOCK + item))
    if _encoder(kind) and j < len(slot[].scale):
        var kmax = Int(slot[].scalars[1])
        return MemberMatrix(Int(slot[].center.unsafe_ptr()) + 4 * j * kmax, 1, Int(slot[].scale[j]))
    if kind == PREP_KIND_KBINS and j < len(slot[].scale):
        var stride = Int(slot[].scalars[1])
        return MemberMatrix(Int(slot[].center.unsafe_ptr()) + 4 * j * stride, 1, Int(slot[].scale[j]))
    if kind == PREP_KIND_SPLINE and len(slot[].scalars) >= 3:
        var wd = Int(slot[].scalars[1]) + 2 * Int(slot[].scalars[2])  # `_nk` + 2 `_k`
        return MemberMatrix(Int(slot[].center.unsafe_ptr()) + 4 * j * wd, 1, wd)
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no list block " + String(PREP_TARGET_LIST_BLOCK + item))


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free. MEMBER_BLOCK_NOTICES (by
    name, every kind): the notices of the last fit_transform or transform
    (OneHotEncoder's unknown-category warnings; rows 0 elsewhere)."""
    if call[].block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
        return
    var count = _block_count(slot[].kind())
    var block = call[].block
    if not slot[].fitted:
        # PREP_EXPORT_REFUSED (lane pyout-w5-L6): the categories and grouping an encoder fit kept before its refusal
        # (`_fit_encoder`), or a TargetEncoder's first FIT kept (`_fit_target_categories`), by name only.
        var refused = ((call[].flags & PREP_EXPORT_REFUSED) != 0 and _categorical(slot[].kind())
                       and len(slot[].scalars) == 2
                       and (block == MEMBER_BLOCK_SCALARS or block == PREP_BLOCK_CENTER or block == PREP_BLOCK_SCALE
                            or block == PREP_BLOCK_EXTRA or block == PREP_BLOCK_GROUPS
                            or block == PREP_BLOCK_INFREQUENT))
        if not refused:
            raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    # lane w938: a state with columns of texts has one block more, the last of its walk
    var walk = count + (1 if len(slot[].texts_words) > 0 else 0)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= walk:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block index " + String(block))
        if block == count:
            block = PREP_BLOCK_TEXTS
        else:
            block = MEMBER_BLOCK_SCALARS if block == 0 else PREP_BLOCK_CENTER + block - 1
    if block == PREP_BLOCK_TEXTS and len(slot[].texts_words) > 0:
        call[].dst = MemberMatrix(Int(slot[].texts_words.unsafe_ptr()), 1, len(slot[].texts_words), MEMBER_U8)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block >= PREP_BLOCK_CENTER and block < PREP_BLOCK_CENTER + count - 1:
        call[].dst = _block_view(slot, block)
    elif slot[].kind() == PREP_KIND_TARGET and block >= PREP_TARGET_LIST_BLOCK and slot[].fitted:
        call[].dst = _target_list_view(slot, block - PREP_TARGET_LIST_BLOCK)  # categories_ / encodings_ items
    elif block >= PREP_TARGET_LIST_BLOCK and slot[].fitted and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and (
            _encoder(slot[].kind()) or slot[].kind() == PREP_KIND_KBINS or slot[].kind() == PREP_KIND_SPLINE):
        call[].dst = _list_view(slot, block - PREP_TARGET_LIST_BLOCK)  # lane lack-b2: categories_ / bin_edges_ / bsplines_
    elif block == PREP_BLOCK_DERIVED and slot[].fitted and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0 and (
            slot[].kind() == PREP_KIND_POLYNOMIAL or slot[].kind() == PREP_KIND_KBINS
            or slot[].kind() == PREP_KIND_ONEHOT):
        call[].dst = _derived_view(slot)  # lane lack-b2: powers_ / n_bins_ / drop_idx_
    elif (block == PREP_BLOCK_MLB_LABELS or block == PREP_BLOCK_MLB_COUNTS) and slot[].kind() == PREP_KIND_LABEL and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane lack-b2: MultiLabelBinarizer.inverse_transform's last answer (`_inverse_mlb_c`)
        if block == PREP_BLOCK_MLB_LABELS:
            call[].dst = MemberMatrix(Int(slot[].mlb_codes.unsafe_ptr()), 1, len(slot[].mlb_codes), MEMBER_I32)
        else:
            call[].dst = MemberMatrix(Int(slot[].mlb_counts.unsafe_ptr()), 1, len(slot[].mlb_counts), MEMBER_I64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _name(slot) + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = walk


def _import_texts(slot: _Slot, kmax: Int) -> Bool:
    """The columns of texts of an imported state (lanes w938, w938a; PREP_BLOCK_TEXTS), after its other blocks were found
    whole; False when they are not this state's: such a column's category words are the places of its texts, 0 .. k-1,
    and NaN for the missing one. Once per import of a state with them."""
    var texts = List[TextColumn]()
    if not enc_texts_parse(slot[].texts_words, slot[].scale, texts):
        return False
    for j in range(len(texts)):  # driver-loop: over the fitted columns (feature metadata)
        if not texts[j].text:
            continue
        var k = texts[j].labels.count()
        for i in range(k):  # driver-loop: over one column's categories
            if slot[].center[j * kmax + i] != Float32(i):
                return False
        if k < Int(slot[].scale[j]) and slot[].center[j * kmax + k] == slot[].center[j * kmax + k]:
            return False
    _texts_keep(slot, texts^)
    return True


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var kind = slot[].kind()
    var block = call[].block
    if slot[].fitted:
        slot[].clear()
    var count = _block_count(kind)
    if block == MEMBER_BLOCK_SCALARS:
        var scalar_count = call[].x.rows * call[].x.cols
        if not call[].x.dense_host(MEMBER_F64) or not _import_scalars_ok(slot, scalar_count):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is " + String(_import_scalar_count(slot))
                        + " host float64 words")
        var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=scalar_count, fill=0.0)
        for index in range(scalar_count):  # driver-loop: one or two scalar words
            slot[].scalars[index] = given[unsafe_offset=index]
    elif block >= PREP_BLOCK_CENTER and block < PREP_BLOCK_CENTER + count - 1:
        var size = call[].x.rows * call[].x.cols
        var words = List[Float32](length=size, fill=Float32(0))
        if size > 0:
            # Lane SFIX-RESTORE2: the block in the dtype `_block_view` exports it (an int32 or float64 block of the
            # kind, `_block_dtype`), its bytes kept as they are (no conversion); float32 words of the same bytes as
            # before (an int32 block's slots) stay accepted.
            var dtype = _block_dtype(slot, block)
            if block == PREP_BLOCK_ANCHOR_KIND and kind == PREP_KIND_TARGET:
                # lane w35-core: TargetEncoder's classes come as int64 words (an integer y's) or float64 words, each
                # kept as it is, so a loaded model names its classes as the saved one did
                slot[].target_i64 = call[].x.dense_host(MEMBER_I64)
                dtype = MEMBER_I64 if slot[].target_i64 else MEMBER_F64
            if dtype != MEMBER_F32 and call[].x.dense_host(dtype):
                if dtype == MEMBER_F64 or dtype == MEMBER_I64:
                    words = List[Float32](length=2 * size, fill=Float32(0))  # two float32 slots per 8-byte word
            elif dtype != MEMBER_F32 and not call[].x.dense_host(MEMBER_F32):
                raise Error("TypeError: a " + estimator + " member reads fitted block " + String(block)
                            + " as a dense host " + (String("float64") if dtype == MEMBER_F64 else (
                                String("int64") if dtype == MEMBER_I64 else String("int32"))) + " view")
            else:
                _dense(call[].x, "a fitted block", estimator)
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=len(words))
        if block == PREP_BLOCK_CENTER:
            slot[].center = words^
        elif block == PREP_BLOCK_SCALE:
            slot[].scale = words^
        elif block == PREP_BLOCK_EXTRA:
            slot[].extra = words^
            slot[].extra_at = 0
        elif block == PREP_BLOCK_ANCHOR:
            slot[].anchor = words^
        elif block == PREP_BLOCK_GROUPS:
            slot[].groups_words = words^
        elif block == PREP_BLOCK_INFREQUENT:
            slot[].inf_words = words^
        elif block == PREP_BLOCK_DROP_IDX:
            slot[].drop_idx = words^
        else:
            slot[].anchor_kind = words^
    elif block == PREP_BLOCK_TEXTS and _categorical(kind):
        # lane w938: the columns of texts, read once the state is whole (below)
        var size = call[].x.rows * call[].x.cols
        if size > 0 and not call[].x.dense_host(MEMBER_U8):
            raise Error("TypeError: a " + estimator + " member reads its columns of texts as a dense host uint8 view")
        var words = List[UInt8](unsafe_uninit_length=max(size, 0))
        if size > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=size)
        slot[].texts_words = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    # audit onnx-ext: the same admission as the scalars block's (`_import_scalars_ok`): an imported C-form
    # LabelEncoder's five words (its ONNX default code) are complete; the lane had widened the block's check only, so
    # every such import was refused here at MEMBER_IMPORT_DONE
    if not _import_scalars_ok(slot, len(slot[].scalars)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars block")
    var d = Int(slot[].scalars[0])
    # Lane pyout-w6-L6d: count-data kinds take a width of 0: their door admits a CSR X of n x 0
    # (bindings/prep_scprep_native_door.mojo `_SpX`, no column-count refusal); every other kind's X admission
    # refused zero columns before any fitted field was read (bindings/scaler_door_unpack.mojo `_input`).
    # Lane pyout-w6-L6e audit (class B): only the count-data kinds whose door transform read no fitted vector
    # through `prep_fitted_vector` served that width: Log1p / Arcsinh (none) and HighlyVariableGenes (its tables read
    # raw, `p.own(field, words)`). TotalCountNormalizer, ClippedStandardScaler and RegressOut converted theirs with
    # `prep_fitted_vector`, whose `_input` refused an empty vector ("Scaler requires a nonempty two-dimensional
    # input"; their adapters refuse it in those words on a hit, and their miss conversions before any import), so
    # they keep d >= 1 here.
    var complete = d >= 1 or (d == 0 and (kind == PREP_KIND_SC_POINTWISE or kind == PREP_KIND_SC_HVG))
    if kind == PREP_KIND_MAXABS:
        # max_abs_ (center) is never read by a transform, and a None scale_ is a transform with no divisor (the
        # door's `_maxabs_apply`): either may be an empty block (lane pyout-w6-L6c, the public transform's miss).
        complete = (complete and (len(slot[].center) == d or len(slot[].center) == 0)
                    and (len(slot[].scale) == d or len(slot[].scale) == 0))
    elif kind == PREP_KIND_POLYNOMIAL:
        var nout = Int(slot[].scalars[1])
        # lane w696c: the term table's words index X's columns and the table itself (the transform's program and
        # `_derive`'s powers_, which WRITES at them): each a column, the starts from 0 never falling nor past the table
        complete = (complete and nout >= 0 and nout < len(slot[].scale) and len(slot[].scale) == nout + 1
                    and len(slot[].center) >= 1 and _whole_in(slot[].center, 0, d)
                    and _whole_in(slot[].scale, 0, len(slot[].center) + 1) and slot[].scale[0] == 0)
        for t in range(len(slot[].scale) - 1 if complete else 0):  # driver-loop: over the term starts (once per import)
            complete = complete and slot[].scale[t] <= slot[].scale[t + 1]
    elif kind == PREP_KIND_QUANTILE:
        var nq = Int(slot[].scalars[1])
        # quantiles_ (extra) is never read by a transform: a serving import leaves it empty (lane pyout-w4i-L6;
        # the old door's transform accepted any quantiles_).
        complete = (complete and nq >= 1 and len(slot[].center) == _exact_mul(nq, d) and len(slot[].scale) == nq
                    and (len(slot[].extra) == _exact_mul(nq, d) or len(slot[].extra) == 0))
    elif kind == PREP_KIND_IMPUTER:
        # statistics_ (center) is never read by the transform: a serving import of an unusable one is an empty
        # block (lane pyout-w4h-L6; the old door's transform accepted any statistics_). `_keep` / `_indicator`
        # (extra / anchor) may hold any number of entries, repeats included, as the door's transform took them
        # (lane pyout-w4i-L6); each is a column of X (the import's range check).
        # (lane w550-a1: a MissingIndicator keeps no statistic and no fill value: its blocks are features_ alone)
        # (lane w696c: that range check, which no line made: a saved file's column past X was read)
        complete = complete and (_missing_kind(slot) or (
            (len(slot[].center) == d or len(slot[].center) == 0) and len(slot[].scale) == d)) and (
            _whole_in(slot[].extra, 0, d) and _whole_in(slot[].anchor, 0, d))
    elif kind == PREP_KIND_SPLINE:
        var nk = Int(slot[].scalars[1])
        var k = Int(slot[].scalars[2])
        # Each term is bounded by the block's length before the sum and the product (R3-SAVE: no wrap).
        var span = len(slot[].center)
        complete = (complete and nk >= 2 and k >= 0 and nk <= span and k <= span and Int(slot[].scalars[3]) >= 0
                    and span == _exact_mul(d, nk + 2 * k))
        if complete:
            # lane w696c: n_features_out_ is what these knots give, periodic or not, with the bias or without (the
            # state's own words may have changed since the fit: set_params keeps the fitted blocks)
            var width = Int(slot[].scalars[3])
            complete = (width == spline_features(d, nk, k, False, True) or width == spline_features(d, nk, k, False, False)
                        or width == spline_features(d, nk, k, True, True)
                        or width == spline_features(d, nk, k, True, False))
    elif kind == PREP_KIND_KBINS:
        var stride = Int(slot[].scalars[1])
        complete = complete and stride >= 2 and len(slot[].center) == _exact_mul(d, stride) and len(slot[].scale) == d
        for j in range(len(slot[].scale)):  # driver-loop: over the fitted per-column edge counts
            complete = complete and Int(slot[].scale[j]) >= 2 and Int(slot[].scale[j]) <= stride
    elif _encoder(kind):
        var kmax = Int(slot[].scalars[1])
        complete = (complete and kmax >= 0 and len(slot[].center) == max(_exact_mul(d, kmax), 1)
                    and _exact_mul(d, kmax) >= 0 and len(slot[].scale) == d
                    and len(slot[].extra) == d and (kind != PREP_KIND_ONEHOT or len(slot[].anchor) == d)
                    and (len(slot[].drop_idx) == 0 or len(slot[].drop_idx) == d))
        for j in range(min(len(slot[].scale), len(slot[].extra))):  # driver-loop: over the fitted per-column sizes
            var size = Int(slot[].scale[j])
            var nan_slot = Int(slot[].extra[j])
            complete = complete and size >= 0 and size <= kmax and (nan_slot == -1 or (size > 0 and nan_slot == size - 1))
        # The grouping (lane mf-enc6): none (both blocks empty), or d lists
        # each, a grouped column's codes one per category it groups.
        slot[].groups = List[List[Int]]()
        slot[].infrequent = List[List[Int]]()
        if len(slot[].groups_words) > 0 and complete:
            var groups = List[List[Int]]()
            var infrequent = List[List[Int]]()
            complete = (_words_lists(slot[].groups_words, d, groups)
                        and _words_lists(slot[].inf_words, d, infrequent))
            if complete:
                for j in range(d):  # driver-loop: over the fitted per-column groupings
                    # A grouped code is a one-hot column offset and an inverse table index (cat_grouping_table):
                    # never negative (R3-SAVE; a pickled `_grouping` is read as it is, encode_group_lists).
                    for g in range(len(groups[j])):  # driver-loop: over one column's grouped codes
                        complete = complete and groups[j][g] >= 0
                    complete = (complete and len(groups[j]) <= Int(slot[].scale[j])
                                and len(infrequent[j]) <= len(groups[j])
                                and (len(groups[j]) > 0) == (len(infrequent[j]) > 0))
                slot[].groups = groups^
                slot[].infrequent = infrequent^
        else:
            complete = complete and len(slot[].inf_words) == 0
        if complete:
            _inf_values_build(slot)  # lane w520-s5a: infrequent_categories_ of the imported grouping (or none)
        if complete and len(slot[].texts_words) > 0:
            complete = _import_texts(slot, kmax)
        if kind == PREP_KIND_ONEHOT and complete:
            var sizes = _code_sizes(slot)
            for j in range(min(len(slot[].anchor), len(sizes))):  # driver-loop: over the fitted drop indices
                var drop = Int(slot[].anchor[j])
                complete = complete and drop >= -1 and drop < sizes[j]
    elif kind == PREP_KIND_SC_ROWTOTAL:
        # Lane pyout-w5-L6: excluded_ (d words; the transform reads all of them) and target_sum_.
        complete = complete and len(slot[].center) == d
    elif kind == PREP_KIND_SC_SCALE:
        # Lane pyout-w6-L6c: mean_ and scale_ (d words each; the transform reads them), var_ (d words, or empty:
        # never read by a transform).
        complete = (complete and len(slot[].center) == d and len(slot[].scale) == d
                    and (len(slot[].extra) == d or len(slot[].extra) == 0))
    elif kind == PREP_KIND_SC_REGRESS:
        # Lane pyout-w6-L6d: covariate_mean_, covariate_scale_ (k words each), mean_ (d) and `_coef` (k x d): every
        # word the transform reads (the door refused other sizes in its own words before the program).
        var k = Int(slot[].scalars[1])
        complete = (complete and k >= 1 and len(slot[].center) == k and len(slot[].scale) == k
                    and len(slot[].extra) == d and len(slot[].anchor) == _exact_mul(k, d))
    elif kind == PREP_KIND_SC_HVG:
        # Lane pyout-w6-L6d: a transform reads only `_keep_idx` (k words, dense X) or `_keep_inv` (d words, CSR X);
        # a miss imports the one its X needs (and the other when usable): the transform refuses a block shorter than
        # its read. The fit's reporting blocks are never read after it (empty after an import).
        var k = Int(slot[].scalars[1])
        # (lane w696c: each word the transform's kernels index by is a column of X, or for `_keep_inv` a kept column's
        # place or -1; a file's word past them was read)
        complete = (complete and k >= 0 and k <= d and (len(slot[].drop_idx) == d or len(slot[].drop_idx) == 0)
                    and _ints_in(slot[].inf_words, k, 0, d) and _ints_in(slot[].drop_idx, d, -1, k))
    elif kind == PREP_KIND_LABEL and _label_c(slot):
        # Lane SFIX-RESTORE2: the C FORM's walk (`_fit_label_c`): scalars [K, PREP_LABEL_C_FORM, neg_label,
        # pos_label], no class words (the classes are the C owner's record: mojolearn_member_labels_restore), and
        # LabelBinarizer's ANCHOR its one int32 y_type_ code (0 for K <= 2, else 1); empty for the other two.
        var which = Int(slot[].words[4])
        complete = (complete and Int(slot[].scalars[1]) == PREP_LABEL_C_FORM and len(slot[].center) == 0
                    and len(slot[].scale) == 0 and len(slot[].extra) == 0)
        if which == PREP_LABEL_C_BINARIZER:
            # y_type_ code 0 / 1 by the class count, or 2: a multilabel indicator fit (lane parity-large-a)
            var code = Int(MutPointer[Int32, MutUntrackedOrigin](
                unsafe_from_address=Int(slot[].anchor.unsafe_ptr()))[unsafe_offset=0]) if len(slot[].anchor) == 1 else -1
            complete = (complete and len(slot[].anchor) == 1
                        and (code == (0 if d <= 2 else 1) or (code == _LABEL_Y_MULTILABEL_CODE and d >= 2)))
        else:
            complete = complete and len(slot[].anchor) == 0
    elif kind == PREP_KIND_LABEL:
        # Lane pyout-w6-L6e (kind 18): an import is the numeric classes' (the adapter's miss: `_cats`); scalars
        # [K, form], CENTER the K class words.
        complete = complete and len(slot[].center) == d
    elif kind == PREP_KIND_SCRUBLET:
        # Lane SFIX-RESTORE2: the seven blocks of PREP_KIND_SCRUBLET's note, of the sizes its scalars name (n cells,
        # m simulated doublets): doublet_scores_ / doublet_errors_ / z_scores_ / predicted_doublets_ n words each,
        # doublet_scores_sim_ / doublet_errors_sim_ m words, doublet_parents_ 2 m int32 words. Before, the generic
        # check below wanted n_features_in_ words of the cell blocks and refused every fitted Scrublet.
        var n = Int(slot[].scalars[6])
        var m = Int(slot[].scalars[7])
        complete = (complete and n >= 1 and m >= 0 and len(slot[].center) == n and len(slot[].scale) == n
                    and len(slot[].extra) == m and len(slot[].anchor) == m and len(slot[].anchor_kind) == n
                    and len(slot[].groups_words) == _exact_mul(2, m) and len(slot[].inf_words) == n)
    elif kind == PREP_KIND_TARGET:
        # Lane pyout-w5-L6: the category block and sizes, `_enc` (r x cmax x T for r <= d columns: lane pyout-w6-L6c,
        # the encodings of X's columns when a user-assigned `categories_` is wider than X; the transform refuses an X
        # wider than r) and `_meta` (T x 2).
        var kmax = Int(slot[].scalars[1])
        var T = Int(slot[].scalars[2])
        var cmax = Int(slot[].scalars[3])
        var per = _exact_mul(cmax, T)
        var enc_ok = per >= 0 and (len(slot[].extra) == 0 if per == 0 else (len(slot[].extra) % per == 0
                                                                            and len(slot[].extra) // per <= d))
        complete = (complete and kmax >= 0 and T >= 1 and cmax >= 0 and len(slot[].center) == max(_exact_mul(d, kmax), 1)
                    and _exact_mul(d, kmax) >= 0
                    and len(slot[].scale) == d and enc_ok and len(slot[].anchor) == 2 * T)
        for j in range(len(slot[].scale)):  # driver-loop: over the fitted per-column sizes
            # (lane w696c: a column's categories index its cmax encodings too)
            complete = (complete and Int(slot[].scale[j]) >= 0 and Int(slot[].scale[j]) <= kmax
                        and Int(slot[].scale[j]) <= cmax)
        if complete and len(slot[].texts_words) > 0:
            complete = _import_texts(slot, kmax)
    elif kind == PREP_KIND_POWER:
        complete = (complete and len(slot[].extra) == d and len(slot[].center) == len(slot[].scale)
                    and (len(slot[].center) == 0 or len(slot[].center) == d)
                    and len(slot[].anchor) == len(slot[].anchor_kind)
                    and (len(slot[].anchor) == 0 or len(slot[].anchor) == d))
    else:
        complete = (complete and (len(slot[].center) == 0 or len(slot[].center) == d)
                    and (len(slot[].scale) == 0 or len(slot[].scale) == d))
    if not complete:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs every fitted block, of the fitted sizes")
    slot[].features = d
    slot[].fitted = True
    _derive(slot)  # lane lack-b2: powers_ / n_bins_ / drop_idx_ rebuilt from the loaded blocks, once per import


def _outputs(call: _Call) raises:
    """`call.out_cols` of transform (and inverse_transform where the kind has
    it): X's width, or PolynomialFeatures' term count, or (after the fit) the
    width the fit chose (HighlyVariableGenes' kept genes, the encoders')."""
    call[].classes = 0
    # Every transform / inverse_transform of the family writes float32.
    call[].out_dtype = MEMBER_F32
    if call[].state == 0:
        # Asked before any state (`member_outputs`): answered from the words.
        var kind = PREP_KIND_ROBUST
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        if call[].param_count >= 1 and call[].params:
            kind = Int(source[unsafe_offset=0])
        if kind == PREP_KIND_SCRUBLET:
            # fit_predict's output (lane M-PREP): one int32 0 / 1 per cell
            if call[].flags != MEMBER_OP_PREDICT:
                member_unsupported(String("Scrublet"), call[].flags)
            call[].out_cols = 1
            call[].out_dtype = MEMBER_I32
            return
        if kind == PREP_KIND_LABEL:
            if call[].param_count == PREP_LABEL_C_PARAM_COUNT and source[unsafe_offset=4] == Float64(PREP_LABEL_C_ENCODER):
                # the C form's LabelEncoder (lane M-PREP): one int32 code per label, both ways (the door decodes)
                if call[].flags != MEMBER_OP_TRANSFORM and call[].flags != MEMBER_OP_INVERSE_TRANSFORM:
                    member_unsupported(String("LabelEncoder"), call[].flags)
                call[].out_cols = 1
                call[].out_dtype = MEMBER_I32
                return
            # its codes are int32 and its inverse 64-bit class words, left in the caller's arena (kind 18's note);
            # the C form's binarizers are as wide as the fitted classes
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelEncoder's outputs are sized for one made by name (mojolearn_estimator_new_named)")
        # (audit w550-a1a: the kind and operation words compared apart from `call[].flags`, check_hand_numbers' rule)
        var sized_inverse = _invertible(kind) or (kind == PREP_KIND_SC_POINTWISE and (
            source[unsafe_offset=1] == Float64(PREP_SC_ASINH) or source[unsafe_offset=1] == Float64(PREP_SC_FUNC)))
        if call[].flags != MEMBER_OP_TRANSFORM and not (call[].flags == MEMBER_OP_INVERSE_TRANSFORM and sized_inverse):
            # (lane fix-csmoke: ArcsinhTransformer's inverse is sized as its transform, as the fitted state's below;
            # lane w550-a1: FunctionTransformer's inverse_transform too, X's width both ways)
            member_unsupported(_kind_name(kind), call[].flags)
        if kind == PREP_KIND_POLYNOMIAL:
            if call[].param_count != PREP_POLY_PARAM_COUNT:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a PolynomialFeatures member takes five parameters")
            var words = List[Float64](length=PREP_POLY_PARAM_COUNT, fill=0.0)
            for w in range(PREP_POLY_PARAM_COUNT):  # driver-loop: the parameter words
                words[w] = source[unsafe_offset=w]
            var index = List[Int]()
            var start = List[Int]()
            _poly_table(words, call[].x.cols, index, start)
            call[].out_cols = len(start) - 1
            return
        if kind == PREP_KIND_KBINS and call[].flags == MEMBER_OP_TRANSFORM:
            # ordinal codes keep X's width; one-hot blocks are as wide as the
            # fitted bins (duplicate edges are dropped by the fit).
            if call[].param_count < PREP_KBINS_HEADER or source[unsafe_offset=1] != Float64(PREP_KBINS_ORDINAL):
                raise Error("mojolearn: KBinsDiscretizer is not fitted yet: with encode='onehot' its output width is known after its fit")
        if kind == PREP_KIND_SPLINE and call[].flags == MEMBER_OP_TRANSFORM:
            if call[].param_count < PREP_SPLINE_HEADER:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SplineTransformer member's output width needs its parameter words")
            call[].out_cols = _spline_width(source, call[].x.cols)
            return
        if kind == PREP_KIND_ONEHOT:
            # the one-hot blocks are as wide as the fitted categories
            raise Error("mojolearn: OneHotEncoder is not fitted yet: its output width is known after its fit")
        if kind == PREP_KIND_TARGET:
            # n_features_in_ times the target's outputs (a multiclass target's class count)
            raise Error("mojolearn: TargetEncoder is not fitted yet: its output width is known after its fit")
        if kind == PREP_KIND_SC_HVG:
            # the kept genes: the fit's selection (n_top_genes, or the cutoffs), not X's width (lane cfix-f)
            raise Error("mojolearn: HighlyVariableGenes is not fitted yet: its output width is known after its fit")
        if kind == PREP_KIND_IMPUTER and call[].param_count == PREP_MISSING_PARAM_COUNT:
            # MissingIndicator (lane w550-a1): features='all' keeps every column; 'missing-only' is chosen by the fit
            if source[unsafe_offset=10] != Float64(PREP_MISSING_ALL):
                raise Error("mojolearn: MissingIndicator is not fitted yet: its output width is known after its fit")
        elif kind == PREP_KIND_IMPUTER:
            # keep_empty_features without add_indicator keeps every column;
            # otherwise the width is chosen by the fit.
            if call[].param_count != PREP_IMPUTER_PARAM_COUNT or source[unsafe_offset=7] == 0.0 or source[unsafe_offset=8] != 0.0:
                raise Error("mojolearn: SimpleImputer is not fitted yet: its output width is known after its fit")
        call[].out_cols = call[].x.cols
        return
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if slot[].kind() == PREP_KIND_SCRUBLET:
        # fit_predict's output (lane M-PREP): one int32 0 / 1 per cell, fitted or not
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported(_name(slot), call[].flags)
        call[].out_cols = 1
        call[].out_dtype = MEMBER_I32
        return
    if _label_c(slot):
        # kind 18's C form (lane M-PREP): int32 outputs; a transform is 1 (LabelEncoder), W (LabelBinarizer: 1 for at
        # most two classes, else K) or K (MultiLabelBinarizer) columns; an inverse one code per row (the door decodes)
        var which = Int(slot[].words[4])
        if call[].flags != MEMBER_OP_TRANSFORM and call[].flags != MEMBER_OP_INVERSE_TRANSFORM:
            member_unsupported(_name(slot), call[].flags)
        call[].out_dtype = MEMBER_I32
        if slot[].fitted and _label_c_multilabel(slot):
            # lane parity-large-a: an indicator-fitted LabelBinarizer answers n x K both ways
            call[].out_cols = Int(slot[].scalars[0])
            return
        if call[].flags == MEMBER_OP_INVERSE_TRANSFORM or which == PREP_LABEL_C_ENCODER:
            call[].out_cols = 1
            return
        if not slot[].fitted:
            raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (its output width is known after its fit)")
        var K = Int(slot[].scalars[0])
        call[].out_cols = (1 if K <= 2 else K) if which == PREP_LABEL_C_BINARIZER else K
        return
    if slot[].kind() == PREP_KIND_LABEL:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a LabelEncoder's outputs are sized for one made by name (mojolearn_estimator_new_named)")
    # lane fix-csmoke (round 1: csmoke_a.fam2f_arcsinh's inverse_transform refused "a ArcsinhTransformer member has no
    # inverse_transform" by this sizing; the member inverts it, its capabilities say MEMBER_CAN_INVERSE_TRANSFORM):
    # ArcsinhTransformer's inverse is sized as its transform (X's width)
    # (audit w550-a1a: the kind and operation words compared apart from `call[].flags`, check_hand_numbers' rule)
    var state_inverse = _invertible(slot[].kind()) or (slot[].kind() == PREP_KIND_SC_POINTWISE and (
        slot[].words[1] == Float64(PREP_SC_ASINH) or _func_kind(slot)))
    if call[].flags != MEMBER_OP_TRANSFORM and not (call[].flags == MEMBER_OP_INVERSE_TRANSFORM and state_inverse):
        member_unsupported(_name(slot), call[].flags)
    if not slot[].fitted and (slot[].kind() == PREP_KIND_BINARIZER or slot[].kind() == PREP_KIND_NORMALIZER
                              or _func_kind(slot)):
        # lane w17-core: a stateless kind needs no fit (requires_fit False): X's own width, as its transform reads it
        # (lane w550-a1: FunctionTransformer too)
        call[].out_cols = call[].x.cols
        return
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet (its output width is known after its fit)")
    if slot[].kind() == PREP_KIND_POLYNOMIAL and call[].flags == MEMBER_OP_TRANSFORM:
        call[].out_cols = Int(slot[].scalars[1])
        return
    if slot[].kind() == PREP_KIND_IMPUTER:
        # lane w520-s5: inverse_transform answers the fitted width
        if call[].flags == MEMBER_OP_INVERSE_TRANSFORM:
            call[].out_cols = slot[].features
            return
        call[].out_cols = len(slot[].extra) + len(slot[].anchor)
        if call[].out_cols == 0:
            # MissingIndicator with no missing column in fit (lane w550-a1): scikit-learn's (n, 0), ZERO COLUMNS; and
            # (lane w696c) a SimpleImputer whose every column was empty at fit, which drops them all
            call[].out_cols = MEMBER_COLS_ZERO_WIDTH
        return
    if slot[].kind() == PREP_KIND_KBINS and call[].flags == MEMBER_OP_TRANSFORM:
        call[].out_cols = _kbins_cols(slot)
        return
    if slot[].kind() == PREP_KIND_SPLINE:
        call[].out_cols = Int(slot[].scalars[3])
        return
    if slot[].kind() == PREP_KIND_ONEHOT and call[].flags == MEMBER_OP_TRANSFORM:
        # (lane w696c: drop='first' over one-category columns leaves no column, scikit-learn's (n, 0))
        var total = onehot_total(_onehot_widths(slot))
        call[].out_cols = total if total > 0 else MEMBER_COLS_ZERO_WIDTH
        return
    if slot[].kind() == PREP_KIND_TARGET:
        call[].out_cols = slot[].features * Int(slot[].scalars[2])
        return
    if slot[].kind() == PREP_KIND_SC_HVG:
        # the k kept genes (n_highly_variable_, SCALARS [1]): the count `_hvg_transform` checks its dst against
        # (lane cfix-f: was X's width, so the C path sized a d-wide buffer and the transform refused it,
        # smoke_fam2f.h:152). No gene kept: ZERO COLUMNS (scanpy's subset is (n, 0)), never 0, which the core reads
        # as "not sized" and refused the RESULT call ("pass its dsts")
        var kept = Int(slot[].scalars[1])
        call[].out_cols = kept if kept > 0 else MEMBER_COLS_ZERO_WIDTH
        return
    call[].out_cols = slot[].features
    if len(slot[].texts) > 0 and call[].flags == MEMBER_OP_INVERSE_TRANSFORM:
        # lane w938a: texts, or a list of columns of texts and of numbers: `_inverse_texts` appends them to the result
        call[].out_dtype = MEMBER_LABELS_TEXT


def _new_count(kind: Int) raises -> Int:
    if kind == PREP_KIND_ROBUST:
        return PREP_ROBUST_PARAM_COUNT
    if kind == PREP_KIND_MAXABS:
        return PREP_MAXABS_PARAM_COUNT
    if kind == PREP_KIND_BINARIZER or kind == PREP_KIND_NORMALIZER:
        return PREP_STATELESS_PARAM_COUNT
    if kind == PREP_KIND_POLYNOMIAL:
        return PREP_POLY_PARAM_COUNT
    if kind == PREP_KIND_QUANTILE:
        return PREP_QUANTILE_PARAM_COUNT
    if kind == PREP_KIND_POWER:
        return PREP_POWER_PARAM_COUNT
    if kind == PREP_KIND_IMPUTER:
        return PREP_IMPUTER_PARAM_COUNT
    if kind == PREP_KIND_KBINS:
        return PREP_KBINS_HEADER  # plus words[8] per-column n_bins words
    if kind == PREP_KIND_SPLINE:
        return PREP_SPLINE_HEADER  # plus words[12] * words[13] given knot words
    if kind == PREP_KIND_ORDINAL:
        return PREP_ORDINAL_PARAM_COUNT
    if kind == PREP_KIND_ONEHOT:
        return PREP_ONEHOT_PARAM_COUNT
    if kind == PREP_KIND_TARGET:
        return PREP_TARGET_PARAM_COUNT
    if kind == PREP_KIND_SC_POINTWISE:
        return PREP_SC_POINTWISE_PARAM_COUNT
    if kind == PREP_KIND_SC_ROWTOTAL:
        return PREP_SC_ROWTOTAL_PARAM_COUNT
    if kind == PREP_KIND_SC_SCALE:
        return PREP_SC_SCALE_PARAM_COUNT
    if kind == PREP_KIND_SC_REGRESS:
        return PREP_SC_REGRESS_PARAM_COUNT
    if kind == PREP_KIND_SC_HVG:
        return PREP_SC_HVG_PARAM_COUNT
    if kind == PREP_KIND_LABEL:
        return PREP_LABEL_PARAM_COUNT
    if kind == PREP_KIND_SCRUBLET:
        return PREP_SCRUBLET_PARAM_COUNT
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown or unpublished Prep member kind")


def _prep_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # Every kind reads a fold's row index of the whole X and keeps a
        # pinned X resident in the caller's scope (`_x_record`).
        # MEMBER_GIL_FREE on EVERY kind (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was
        # MEMBER_GIL_DOOR on the kinds traced below and no bit on the rest): every kind runs the same transport
        # (x_prep/transport_host.mojo, transport_device.mojo: API tables published once), the slot store (lock word),
        # the x_prep stores (x_prep/store_slot.mojo X_PREP_STORE, prep_member_store.mojo: core DeviceStore), the
        # scope's arena cache (its lock word) and the x_prep context (published once; used under the device-work
        # lock); its programs and str tables are built from the call's and the state's own words. The per-kind
        # notes below name the old door's GIL release each kind matched (`mask |= MEMBER_GIL_FREE` there is now the
        # same bit again). So the family's C calls take no process lock.
        var mask = (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
                    | MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_GIL_FREE)
        if call[].state == 0:
            return (mask | MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_TEST_ROWS | MEMBER_CAN_PARTIAL_FIT
                    | MEMBER_CAN_NOTICES | MEMBER_GIL_FREE)  # the family's union
        # Kind-exact: QuantileTransformer, PowerTransformer and
        # KBinsDiscretizer invert; KBinsDiscretizer and SplineTransformer
        # read weights; no kind reads a column index.
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        if held[].kind() == PREP_KIND_ROBUST or held[].kind() == PREP_KIND_MAXABS:
            # THE SERIAL MODE THAT RELEASES AS THE DOOR DOES (core/member_abi.mojo MEMBER_GIL_FREE; lane pyout-L6,
            # the public RobustScaler runs this member): (1) no operation of the kind touches CPython (fx-gil trace:
            # CLEAN); (2) its RUN calls are the transport `xprep_execute` / `xprep_release`, which the door ran inside
            # its GIL release (bindings/x_prep_native_owner_door.mojo `xprep_run_records`), the resident scope's
            # cache (core/arena_cache_run.mojo, written to run with the lock released, its own lock word), and
            # pure layout / program builders (x_prep/robust_native_run.mojo) over local words; (3) the slot store has
            # its own lock (`_mint` / `_STORE.lookup`). The other kinds stay GIL-held until each is traced.
            # MaxAbsScaler (lane pyout-w4-L6, its public door runs this member): the same three facts (its programs
            # are x_prep/maxabs_native_run.mojo builders over local words, the same transport and cache), and its
            # direct fit is the transport operation the door's entry ran with the GIL released.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_BINARIZER or held[].kind() == PREP_KIND_NORMALIZER:
            # Binarizer (lane pyout-w4d-L6) and Normalizer (lane pyout-w4e-L6; its door's `_normalizer_apply` ran
            # `xprep_run`, the same transport inside the same GIL release), their public doors run this member:
            # the same three facts. Its fit
            # records X's width (no CPython), its transform's program is `_stage` over local words and its RUN the
            # transport `_execute`, which the door's `xprep_run_caps` ran inside its GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_POLYNOMIAL:
            # PolynomialFeatures (lane pyout-w4f-L6; its public door runs this member): the same three facts. Its
            # fit builds the term table from local words (`_poly_terms`, no CPython); its transform's program is
            # `_stage` over local words and its RUN the transport `_execute_at`, which the door's `xprep_run_caps`
            # ran inside its GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_POWER:
            # PowerTransformer (lane pyout-w4g-L6; its public door runs this member): the same three facts. Its fit's
            # program is `_power_program` over local words (the binding words from the parameter words) and its
            # Box-Cox refusal reads the arena; its RUN `_run_layout` / `_execute_at`, the transport the door's
            # `_run_layout` and `xprep_run_caps` ran inside their GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_IMPUTER:
            # SimpleImputer (lane pyout-w4g-L6; its public door runs this member): the same three facts. Its programs
            # are the typed `imputer_fit_stage` / `imputer_transform_stage` over local words (EncProgram) and its RUN
            # `_enc_run`, the transport the door's `EncProg.run_caps` (`xprep_run_records`) ran inside its GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_KBINS:
            # KBinsDiscretizer (lane pyout-w4h-L6; its public door runs this member): its fit and transform are the
            # typed `kbins_fit_stage` / `kbins_transform_stage` (and the weights' `enc_weights_stage`) over local
            # words (EncProgram) and its RUN `_enc_run`, the transport the door's `EncProg.run_caps` ran inside its
            # GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_SPLINE:
            # SplineTransformer (lane pyout-w4i-L6; its public door runs this member): the same three facts. Its fit
            # and transform are the typed `spline_fit_stage` / `spline_transform_stage` (and the weights'
            # `enc_weights_stage`) over local words (EncProgram) and its RUN `_enc_run`, the transport the door's
            # `EncProg.run_caps` ran inside its GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_QUANTILE:
            # QuantileTransformer (lane pyout-w4g-L6; its public door runs this member): the same three facts. Its
            # fit's programs are `_stage` / `_quantile_program` over local words (the seed words from the parameter
            # words, no CPython) and its RUN `_run_layout` / `_execute_at`, the transport the door's `_run_layout`
            # and `xprep_run_caps` ran inside their GIL release.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_MAXABS:
            mask |= MEMBER_CAN_PARTIAL_FIT  # lane w520-s5: scikit-learn's MaxAbsScaler.partial_fit (`_partial_fit_maxabs`)
        if _invertible(held[].kind()) and not _missing_kind(held):
            mask |= MEMBER_CAN_INVERSE_TRANSFORM  # (lane w550-a1: MissingIndicator has no inverse_transform)
        if held[].kind() >= PREP_KIND_ROBUST and held[].kind() <= PREP_KIND_ONEHOT:
            # MEMBER_IGNORES_Y (lane w35-core; wave34-core-causes): RobustScaler .. OneHotEncoder (kinds 0 .. 11) read
            # no target (scikit-learn's fit(X, y=None)), so a classifier Pipeline neither renews label values for them
            # nor copies its labels into such a step per fit; TargetEncoder, the single-cell kinds, LabelEncoder and
            # Scrublet are not claimed here
            mask |= MEMBER_IGNORES_Y
        if held[].kind() == PREP_KIND_KBINS or held[].kind() == PREP_KIND_SPLINE:
            mask |= MEMBER_CAN_SAMPLE_WEIGHT
        # (lane w1131) what a chain of steps reads of a kind: it writes the sparse matrix it was made to answer as a CSR
        # (`_csr_answer`); it reads a block of no column, which every other kind's admission refuses
        var said = held[].kind()
        if said == PREP_KIND_SC_POINTWISE:
            mask |= MEMBER_TAKES_NO_COLUMN
        elif said == PREP_KIND_ONEHOT or said == PREP_KIND_SPLINE or said == PREP_KIND_IMPUTER:
            mask |= MEMBER_WRITES_CSR
        if _encoder(held[].kind()):
            # The encoders' rule is the door's: every word of X is a category
            # (NaN is the NaN category, an infinity a value; the door's X
            # admission `xprep_values` scans nothing), and the RUN applies it
            # in full, so a caller makes no finite scan.
            mask |= MEMBER_CAN_TEST_ROWS
        if _categorical(held[].kind()):
            mask |= MEMBER_X_TEXTS  # lanes w938, w938a: a table's columns may hold texts (x_prep/encode_texts.mojo)
        if held[].kind() == PREP_KIND_ONEHOT:
            # the transform's unknown-category warnings (`_transform_onehot`)
            mask |= MEMBER_CAN_NOTICES
        # THE DEVICE HAND-OFF (`_x_rows`): the fit and the transform read a hand-off X as a resident record and the
        # transform leaves a hand-off dst in its slot, where the image has the range runner with the put (a GPU route's
        # words alone: the put is the store's, core/prep_entry_table.mojo). Not here: RegressOut, whose transform needs its
        # covariates and so is no step of a composition; LabelEncoder and Scrublet, which are none either
        var has = call[].route.flags
        if ((has & PREP_ROUTE_DEV_PUT) != 0 and (has & PREP_ROUTE_RANGES) != 0
                and (has & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0):
            var of = held[].kind()
            if of <= PREP_KIND_SC_SCALE or of == PREP_KIND_SC_HVG:
                mask |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
            if of == PREP_KIND_MAXABS:
                mask |= MEMBER_DEVICE_X_STEP  # (lane w1108: `_partial_fit_maxabs` runs the fit's program over the batch)
            if of == PREP_KIND_ONEHOT or of == PREP_KIND_SPLINE or _missing_kind(held):
                mask |= MEMBER_DEVICE_DST_CSR  # (`_csr_answer_stays`: the classes with a sparse_output or a sparse)
            if of == PREP_KIND_TARGET:
                # lane w1027: its fit leaves its cross-fitted output in a slot it makes (`_fit_target_c`), on the routes
                # where its transform leaves a hand-off dst in its slot (the same runner: `EncProgram.keep_in_slot`)
                mask |= MEMBER_FIT_OUTPUT_SLOT
        if held[].kind() == PREP_KIND_TARGET:
            # TargetEncoder (lane pyout-w5-L6; its public door runs this member): X is every word a category, as
            # the encoders' (no finite refusal); the same three facts: its programs are the typed category and
            # target builders over local words (EncProgram), its RUN `_enc_run`, the transport the door's
            # `EncProg.run_caps` ran inside its GIL release; its transform writes nothing in the state.
            mask |= MEMBER_CAN_TEST_ROWS | MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_SC_POINTWISE:
            # Log1pTransformer / ArcsinhTransformer (lane pyout-w5-L6; their public door runs this member): the
            # same three facts (the stage builders over local words, `_enc_run`, the transport the count-data
            # door's `EncProg.run` ran inside its GIL release; the transform writes nothing in the state).
            # ArcsinhTransformer inverts.
            mask |= MEMBER_GIL_FREE
            if held[].words[1] == Float64(PREP_SC_ASINH):
                mask |= MEMBER_CAN_INVERSE_TRANSFORM
            if _func_kind(held):
                # FunctionTransformer (lane w550-a1): inverse_transform by inverse_func, and check_inverse's warning
                mask |= MEMBER_CAN_INVERSE_TRANSFORM | MEMBER_CAN_NOTICES
        if held[].kind() == PREP_KIND_SC_ROWTOTAL:
            # TotalCountNormalizer (lane pyout-w5-L6; its public door runs this member): the same three facts.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_SC_SCALE:
            # ClippedStandardScaler (lane pyout-w6-L6c; its public door runs this member): the same three facts.
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_SC_REGRESS:
            # RegressOut (lane pyout-w6-L6d; its public door runs this member): the same three facts (its programs
            # are the typed `regress_fit_stage` / `regress_apply_stage` over local words, its RUN `_enc_run_gathered`,
            # the transport the count-data door's `EncProg.run` ran inside its GIL release; the covariates' resident
            # copy goes through the scope's cache with its own lock, as X's).
            mask |= MEMBER_GIL_FREE
        if held[].kind() == PREP_KIND_LABEL:
            # LabelEncoder (lane pyout-w6-L6e, kind 18): the same three facts (the typed label builders and str tables
            # over local words, `_enc_run`, the transport the door's `EncProg.run_caps` ran inside its GIL release).
            mask |= MEMBER_GIL_FREE
            if _label_c(held):
                mask |= PREP_LABEL_TRANSFORMER  # the core's door encodes, looks up and decodes its labels
            if _label_c(held) and Int(held[].words[4]) != PREP_LABEL_C_BINARIZER:
                # the C form's LabelEncoder / MultiLabelBinarizer take any numeric labels (lane M-PREP)
                mask |= PREP_LABELS_ANY
        if held[].kind() == PREP_KIND_TARGET:
            # TargetEncoder: its fit reads y as given (PREP_Y_AS_GIVEN; read by the C door only, audit-p3-m-prep)
            mask |= PREP_Y_AS_GIVEN
            # fix-csmoke audit: its cross-fitted fit_transform (never its transform of the training rows) is held by
            # the one fit when asked with no dst (core/member_abi.mojo MEMBER_FIT_OUTPUT_HELD, `_fit_target_c`)
            mask |= PREP_FIT_OUTPUT_HELD
        if held[].kind() == PREP_KIND_SC_HVG:
            # HighlyVariableGenes (lane pyout-w6-L6d; its public door runs this member): the same three facts (the
            # typed dispersion / seurat_v3 / keep / select builders over local words, `_enc_run`, the transport the
            # count-data door's `EncProg.run` ran inside its GIL release).
            mask |= MEMBER_GIL_FREE
        return mask
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Prep member takes its parameter words")
        var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)
        var kind = Int(source[unsafe_offset=0])
        var expected = _new_count(kind)
        if kind == PREP_KIND_KBINS and call[].param_count >= PREP_KBINS_HEADER and source[unsafe_offset=8] >= 0.0:
            expected += Int(source[unsafe_offset=8])
        if kind == PREP_KIND_SPLINE and call[].param_count >= PREP_SPLINE_HEADER and source[unsafe_offset=12] >= 0.0:
            expected += Int(source[unsafe_offset=12]) * max(Int(source[unsafe_offset=13]), 0)
        if (kind == PREP_KIND_SC_ROWTOTAL and call[].param_count > PREP_SC_ROWTOTAL_PARAM_COUNT
                and source[unsafe_offset=PREP_SC_ROWTOTAL_PARAM_COUNT] >= 0.0):
            # lane wiring-rows (parity-main G06 W-G06-1): the given columns' words after the eight (`_SC_ROWTOTAL_TAIL`:
            # their count m, then m words; written by x_prep/prep_schema_hooks.mojo `rowtotal_columns_hook`)
            expected += 1 + Int(source[unsafe_offset=PREP_SC_ROWTOTAL_PARAM_COUNT])
        if kind == PREP_KIND_SC_POINTWISE and call[].param_count >= 2 and source[unsafe_offset=1] == Float64(PREP_SC_FUNC):
            # FunctionTransformer's thirteen words (lane w550-a1, audit w550-a1a; PREP_SC_FUNC's note)
            expected = PREP_SC_FUNC_PARAM_COUNT
        if kind == PREP_KIND_IMPUTER and call[].param_count == PREP_MISSING_PARAM_COUNT:
            # MissingIndicator's thirteen words (lane w550-a1; PREP_MISSING_PARAM_COUNT's note)
            expected = PREP_MISSING_PARAM_COUNT
            if source[unsafe_offset=10] != Float64(PREP_MISSING_ONLY) and source[unsafe_offset=10] != Float64(PREP_MISSING_ALL):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MissingIndicator member's features word is 'missing-only' (1) or 'all' (2)")
        if _categorical(kind) and call[].param_count >= expected:
            # the given category lists and drop entries (`_enc_sections`)
            expected = _enc_sections(source, call[].param_count, _enc_tail(kind))
        if kind == PREP_KIND_LABEL and call[].param_count == PREP_LABEL_C_PARAM_COUNT:
            # kind 18's C form (lane M-PREP): word 4 names the class; the Python door's states keep four words
            if (source[unsafe_offset=4] != Float64(PREP_LABEL_C_ENCODER) and source[unsafe_offset=4] != Float64(PREP_LABEL_C_BINARIZER)
                    and source[unsafe_offset=4] != Float64(PREP_LABEL_C_MULTILABEL)):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a label member's word 4 is LabelEncoder (0), LabelBinarizer (1) or "
                            + "MultiLabelBinarizer (2)")
            expected = PREP_LABEL_C_PARAM_COUNT
        if Float64(kind) != source[unsafe_offset=0] or call[].param_count != expected:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + _kind_name(kind) + " member takes " + String(_new_count(kind))
                        + " parameter words")
        if kind == PREP_KIND_NORMALIZER and source[unsafe_offset=1] != 0.0 and source[unsafe_offset=1] != 1.0 and source[unsafe_offset=1] != 2.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Normalizer norm code")
        if kind == PREP_KIND_POLYNOMIAL and (source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > source[unsafe_offset=2]):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: invalid PolynomialFeatures degree words")
        if kind == PREP_KIND_QUANTILE and (source[unsafe_offset=2] < 1.0 or (source[unsafe_offset=1] != 0.0 and source[unsafe_offset=1] != 1.0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: invalid QuantileTransformer parameter words")
        if kind == PREP_KIND_POWER and source[unsafe_offset=1] != 0.0 and source[unsafe_offset=1] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown PowerTransformer method code")
        if kind == PREP_KIND_IMPUTER and (source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > 3.0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown SimpleImputer strategy code")
        if kind == PREP_KIND_KBINS and (source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > 2.0 or source[unsafe_offset=2] < 0.0 or source[unsafe_offset=2] > 10.0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: invalid KBinsDiscretizer encode or strategy code")
        if kind == PREP_KIND_SPLINE and (source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > 7.0 or source[unsafe_offset=2] < 0.0 or source[unsafe_offset=2] > 2.0
                                         or source[unsafe_offset=4] < 0.0 or source[unsafe_offset=4] > 3.0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: invalid SplineTransformer degree, knots or extrapolation code")
        if _categorical(kind) and (source[unsafe_offset=1] < 0.0 or source[unsafe_offset=1] > 3.0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an encoder member's category fit route is CAT_FIT_UNIQUE, CAT_FIT_SCAN or a "
                        + "CAT_FIT_PACK_* route")
        if kind == PREP_KIND_TARGET and (source[unsafe_offset=PREP_ENC_TAIL_TARGET] != 0.0 or source[unsafe_offset=PREP_ENC_TAIL_TARGET + 5] != 0.0):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TargetEncoder member has no infrequent grouping and no drop entries")
        if (kind == PREP_KIND_SC_POINTWISE and source[unsafe_offset=1] != Float64(PREP_SC_LOG1P) and source[unsafe_offset=1] != Float64(PREP_SC_ASINH)
                and source[unsafe_offset=1] != Float64(PREP_SC_FUNC)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a count-data pointwise member's operation is log1p (0), asinh (1) or a named "
                        + "function (2)")
        if kind == PREP_KIND_SC_POINTWISE and source[unsafe_offset=1] == Float64(PREP_SC_FUNC):
            # FunctionTransformer (lane w550-a1; audit w550-a1a): each function word one of x_prep/sc_prep.mojo THE
            # NAMED FUNCTIONS (or 0, the identity; the schema's spellings name only those). Lane w696: the kw_args
            # keys, pow_scalar's exponent and clip's min <= max are checked where the function is CALLED (`_func_side`:
            # transform, inverse_transform, fit's check_inverse round trip), as scikit-learn's func(X, **kw_args)
            # raises its TypeError there; refusing them here refused the construction scikit-learn accepts
            for w in range(2, 4):  # small-loop(func and inverse_func)
                var code = Int(source[unsafe_offset=w])
                if Float64(code) != source[unsafe_offset=w] or not ft_code_known(code):
                    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a FunctionTransformer member's function words are the named functions' "
                                + "words, or 0")
        if kind == PREP_KIND_SC_ROWTOTAL and source[unsafe_offset=5] < Float64(PREP_SC_COLUMNS_ALL):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TotalCountNormalizer member's columns word is -2, -1 or an index count")
        # lane w3-fix-c (2026-11-23): a packed route needs ops 157-161 (x_prep/cat_cls2.mojo CAT_PACK_OPS);
        # an image without them refuses the word here instead of running an empty unit.
        comptime if not CAT_PACK_OPS:
            if _categorical(kind) and source[unsafe_offset=1] >= 2.0:
                raise Error("mojolearn: internal error (please report it): this image has no packed category fit route (CAT_FIT_PACK_*); the encoder "
                            + "member's category fit route is CAT_FIT_UNIQUE or CAT_FIT_SCAN")
        if kind == PREP_KIND_ONEHOT and (source[unsafe_offset=4] < 0.0 or source[unsafe_offset=4] > 3.0 or source[unsafe_offset=5] < 0.0 or source[unsafe_offset=5] > 3.0
                                         or (source[unsafe_offset=5] != 3.0 and source[unsafe_offset=PREP_ENC_TAIL_ONEHOT + 5] != 0.0)):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: invalid OneHotEncoder handle_unknown or drop code")
        var words = List[Float64](length=call[].param_count, fill=0.0)
        for index in range(call[].param_count):  # driver-loop: the parameter words
            words[index] = source[unsafe_offset=index]
        call[].state = _mint(words^)
        return 0
    if operation == MEMBER_OP_FREE:
        # THE STATE'S DEVICE COPY: its scope copies are unlinked and freed before its blocks go (`_dev_drop`).
        var dropped = _dev_drop(_Slot(unsafe_from_address=_STORE.lookup(call[].state)))
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        if dropped.byte_length() > 0:
            raise Error("RuntimeError: x_prep slot cleanup failed: " + dropped)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind()
    if operation == MEMBER_OP_FIT or operation == MEMBER_OP_IMPORT or operation == MEMBER_OP_PARTIAL_FIT:
        # THE STATE'S DEVICE COPY: a fit or import replaces the blocks; their scope copies go first (`_dev_drop`;
        # a state that built none pays two compares).
        var dropped = _dev_drop(slot)
        if dropped.byte_length() > 0:
            raise Error("RuntimeError: x_prep slot cleanup failed: " + dropped)
    if operation == MEMBER_OP_FIT:
        if kind == PREP_KIND_BINARIZER or kind == PREP_KIND_NORMALIZER:
            _fit_stateless(slot, call)
        elif kind == PREP_KIND_MAXABS:
            _fit_maxabs(slot, call)
        elif kind == PREP_KIND_POLYNOMIAL:
            _fit_poly(slot, call)
        elif kind == PREP_KIND_QUANTILE:
            _fit_quantile(slot, call)
        elif kind == PREP_KIND_POWER:
            _fit_power(slot, call)
        elif kind == PREP_KIND_IMPUTER:
            _fit_imputer(slot, call)
        elif kind == PREP_KIND_KBINS:
            _fit_kbins(slot, call)
        elif kind == PREP_KIND_SPLINE:
            _fit_spline(slot, call)
        elif _encoder(kind):
            _fit_encoder(slot, call)
        elif kind == PREP_KIND_TARGET:
            _fit_target(slot, call)
        elif kind == PREP_KIND_SC_POINTWISE:
            _fit_sc_pointwise(slot, call)
        elif kind == PREP_KIND_SC_ROWTOTAL:
            _fit_sc_rowtotal(slot, call)
        elif kind == PREP_KIND_SC_SCALE:
            _fit_sc_scale(slot, call)
        elif kind == PREP_KIND_SC_REGRESS:
            _fit_sc_regress(slot, call)
        elif kind == PREP_KIND_SC_HVG:
            _fit_sc_hvg(slot, call)
        elif kind == PREP_KIND_LABEL:
            _fit_label(slot, call)
        elif kind == PREP_KIND_SCRUBLET:
            _fit_scrublet(slot, call)
        else:
            _fit_robust(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        if kind == PREP_KIND_BINARIZER or kind == PREP_KIND_NORMALIZER:
            _transform_stateless(slot, call)
        elif kind == PREP_KIND_MAXABS:
            _transform_maxabs(slot, call)
        elif kind == PREP_KIND_POLYNOMIAL:
            _transform_poly(slot, call)
        elif kind == PREP_KIND_QUANTILE:
            _apply_quantile(slot, call, False)
        elif kind == PREP_KIND_POWER:
            _apply_power(slot, call, False)
        elif kind == PREP_KIND_IMPUTER:
            _transform_imputer(slot, call)
        elif kind == PREP_KIND_KBINS:
            _transform_kbins(slot, call)
        elif kind == PREP_KIND_SPLINE:
            _transform_spline(slot, call)
        elif len(slot[].texts) > 0 and member_is_handoff(call[].x):  # (an encoder's state alone holds texts)
            _texts_handed(slot, call)
        elif kind == PREP_KIND_ORDINAL:
            _texts_apply(slot, call)
            _transform_ordinal(slot, call, 0)
        elif kind == PREP_KIND_ONEHOT:
            _texts_apply(slot, call)
            _transform_onehot(slot, call, 0)
        elif kind == PREP_KIND_TARGET:
            _texts_apply(slot, call)
            _transform_target(slot, call)
        elif kind == PREP_KIND_SC_POINTWISE:
            _apply_sc_pointwise(slot, call, False)
        elif kind == PREP_KIND_SC_ROWTOTAL:
            _transform_sc_rowtotal(slot, call)
        elif kind == PREP_KIND_SC_SCALE:
            _transform_sc_scale(slot, call)
        elif kind == PREP_KIND_SC_REGRESS:
            _transform_sc_regress(slot, call)
        elif kind == PREP_KIND_SC_HVG:
            _transform_sc_hvg(slot, call)
        elif kind == PREP_KIND_LABEL:
            _transform_label(slot, call)
        elif kind == PREP_KIND_SCRUBLET:
            member_unsupported(_name(slot), operation)  # Scrublet has fit and fit_predict only
        else:
            _transform_robust(slot, call)
    elif operation == MEMBER_OP_PARTIAL_FIT and kind == PREP_KIND_MAXABS:
        _partial_fit_maxabs(slot, call)  # lane w520-s5
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and (kind == PREP_KIND_ROBUST or kind == PREP_KIND_MAXABS):
        _inverse_scale(slot, call)  # lane w520-s5
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_IMPUTER:
        _inverse_imputer(slot, call)  # lane w520-s5
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_QUANTILE:
        _apply_quantile(slot, call, True)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_POWER:
        _apply_power(slot, call, True)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_KBINS:
        _inverse_kbins(slot, call)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and _encoder(kind) and len(slot[].texts) + call[].x_text.rows > 0:
        _inverse_texts(slot, call)  # lane w938a (one test for a state fitted on numbers and an X of numbers)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_ORDINAL:
        _inverse_ordinal(slot, call)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_ONEHOT:
        _inverse_onehot(slot, call)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_LABEL:
        _inverse_label(slot, call)
    elif operation == MEMBER_OP_INVERSE_TRANSFORM and kind == PREP_KIND_SC_POINTWISE:
        _apply_sc_pointwise(slot, call, True)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def prep_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the Prep family (schema `MEMBER_ABI`)."""
    try:
        var word = _prep_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def prep_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's Prep member entry. One line in the image's
    module initialization, after its kernel tables are published."""
    member_publish[MEMBER_FAMILY_PREP](mode, vendor, publisher, prep_member_v2)
