# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR OF A MEMBER CALL, ONCE, FOR EVERY ADAPTER WITH NO PYTHON (lane MOJOAPI, 2026-12-05): the steps a
caller with no Python makes around a member FIT or a member operation, in the order the C library root first wrote
them (capi/mojolearn_core_capi.mojo `mojolearn_member_fit` / `mojolearn_member_call`), so that the C API (capi/)
and the Mojo API (mojo_api/) run the SAME admission, the SAME casts and the SAME lifetime rule instead of a copy
each:

  member_host_mask(plan, state)            the state's kind-exact capability mask (MEMBER_OP_CAPABILITIES with
                                           the state: fixed at NEW; read once, at construction, into the record)
  member_host_record(plan, state)          the record of a state NOT made by name (its mask and class name), once
                                           per construction; a state made by name gets its record from
                                           `member_host_new_named`

THE STATE'S RECORD (lane CAPI-STATE, 2026-12-06): every function below that serves a made state takes its `record`
(core/member_schema_state.mojo `MemberSchemaRecord`), which the state's OWNER holds (the C library's state-table
entry, the Mojo API's `Member`) and passes by reference: its mask, class name, schema estimator, named values, call
words, call refusal, pending methods, fitted shape and fit labels are read through it, with no lock, no scan and no
copy (they were three process-wide stores every call locked and scanned). A fit FILLS what it changed
(`MemberFitKept`, an out-argument filled the moment the member's FIT returns, so a later step that raises still
reports the fit the member holds: lane AUDIT-STATE), which the owner keeps (`MemberSchemaRecord.keep_fit`) whether
the fit call returned or raised; an import is the owner's `forget_fit`.

  member_host_fit(plan, record, call, fit_keys, fit_values)
                                           the input casts, admission (core/member_host_surface.mojo
                                           `member_host_admit`, the Python doors' words, the estimator named by the
                                           mask), the caller's numeric labels encoded (below), then FIT (with the
                                           training rows' output in the caller's dtype and layout, below), then THE
                                           LIFETIME RULE: a kind with MEMBER_BORROWS_FIT is sent MEMBER_EXPORT_OWN
                                           once, so the caller's arrays may go at once (core/member_abi.mojo)
                                           A state made by name runs its fit-stage checks and the fit method's
                                           KEYWORDS (lane CORE-ADMIT: RandomForest's feature_importances), checked at
                                           their stages and handed to the member as its option words (the former
                                           `member_host_fit_named`: the record says whether the state was named)
  member_host_apply(plan, record, operation, call)
                                           the casts and admission for `operation` (x and y; no weights), then the
                                           operation, its output written in the caller's dtype and layout; a
                                           classifier fitted on labels predicts labels and scores labels
  member_host_outputs(plan, record, state, op, features, targets)
                                           [columns, dtype] of `op`'s output (MEMBER_OP_OUTPUTS; the label dtype for a
                                           classifier fitted on labels)
  member_host_labels_restore(plan, record, state, dtype, words, count)
                                           a restored classifier's numeric classes, checked and returned for the
                                           owner's record (lane AUDIT-ADMIT: the exported blocks hold codes only, so a
                                           save keeps classes_ beside them and a restore hands them back after the
                                           import)
  member_host_new_named(index, keys, values)
                                           a state of schema estimator `index` from NAMED values (lane ADAPTER-GEN:
                                           the C library's `mojolearn_estimator_new_named` and the Mojo API share it):
                                           the construct-stage checks, the NEW words (core/member_schema.mojo
                                           `schema_words_staged`), the host route of the device the values name, NEW,
                                           and the state's record
  member_host_cast(view, ints, held)       THE INPUT CAST (lane AUDIT-GEN): a float64 / int32 / int64 view, or one
                                           whose dtype word carries MEMBER_LAYOUT_COLUMN_MAJOR (R, Julia, Fortran
                                           order), becomes dense row-major float32 ONCE, by the Python door's cast
                                           (core/admitted_input.mojo `admitted_cast_f32`, row tasks over the host's
                                           cores): X, a regressor's y and (lane CORE-ADMIT) the sample weights

ABI 9 (lane R1 READER-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.2, 2.5, 2.6, 3.3, P35):

  member_host_call(plan, record, op, call, keys, values, second, result)
                                           a non-fit call with the method's KEYWORDS (scalars such as h, steps,
                                           n_samples travel here, never as a fake X), a SECOND OUTPUT (the member's
                                           `call.y`), no X for a method the schema marks X-less, and the data-sized
                                           outputs of a RESULT method copied into the result store's
                                           `ResultArray` list (core/member_result.mojo, core/result_store.mojo);
                                           without any of
                                           them it is `member_host_apply` (one body, `_apply`)
  member_host_nested(plan, state, record, handle)
                                           what a nested state handle is (an ESTIMATOR value's SchemaNested): the
                                           resolver of the C library calls it per handle, before the reader checks
  member_host_grid(record, grid, key, values), member_host_folds(record, k, train, n_train, test, n_test)
                                           a search's param_grid entry (checked by the nested estimator's schema)
                                           and explicit folds, kept in the record for the fit
  member_host_new_admitted(index, keys, values, plan)
                                           ABI 9 (lane P3-W1): a META state from its kind's ADMITTED plan (its six
                                           NEW words), the C library's construction of a meta-estimator by name;
                                           `member_host_new_named` refuses family ENSEMBLE in words
  THE AUX LENDING: an estimator whose member reads it ("aux_lent") gets its array parameters copied once at
  construction and lent at every fit (`_aux_lend`: MEMBER_SEEDS_LENT, `call.y` or `call.eval_x`)
  `available_when`: a method that exists only under a setting is decided once at construction and refused by a
  call of it in Python's words (the pending-method mechanism)

THE CALLER'S OUTPUT DTYPE AND LAYOUT (lane CORE-ADMIT, ABI 6). A member writes float32 or int32, row-major, or,
when its MEMBER_OP_OUTPUTS says so, float64 / int64 (LogisticRegression's int64 codes and float64 probabilities,
SVC / GaussianProcessClassifier / AdaBoost / DART / the binary GBDT's float64 probabilities, LocalOutlierFactor's
and OneClassSVM's int64 labels; lanes cfix-a, cfix-b, cfix-shared). A caller names the dtype and layout it wants
in the dst dtype word: float64, int64, and MEMBER_LAYOUT_COLUMN_MAJOR (an R matrix as R allocates it). Only a
WIDE request (a float64 / int64 dst, or a predict decoded to labels) asks the member its own dtype (one
MEMBER_OP_OUTPUTS call, `_member_said`): a member that writes that wide dtype is handed the caller's row-major dst
as it is; otherwise the member writes into a buffer the door holds (its own dtype: float32 / int32, or the wide
one it said) and the door writes the caller's dst once, over row tasks (`_out_close`, core/member_convert.mojo).
A float32 / int32 row-major dst (every caller before ABI 6) is handed to the member as it is: two compares, no
call, no copy; so is a column-major float32 / int32 dst of one column or one row (the same layout). Never two
copies: the conversion IS the one boundary copy the adapter made before (the R glue's serial `ml_to_r`, deleted).

THE CALLER'S NUMERIC LABELS (lane CORE-ADMIT, Andrew's decision 2): a FIT whose `call.classes` is
MEMBER_CLASSES_LABELS takes y as the caller's numeric labels; core/member_labels.mojo encodes them after X's
admission (the Python door's order), the member fits the codes, and the classes are kept for the state: PREDICT
then writes labels, SCORE takes its y as labels, `classes_` reads them by name.

`plan` is the route core/member_route_resolve.mojo `member_route` resolved (the library's column: the CPU, or one
GPU vendor whose kernels upload the caller's host buffers once per call, as under the Python door); `call` the caller's
`MemberCall` with its views filled (`call.state` the member's state). A refusal raises the member's or the
admission's words unchanged. The Python adapter keeps its own doors (bindings/) until it joins.

Serial by nature: one member operation per call; the member's RUN, the admission's scans
(core/host_finite_scan.mojo), the casts and the output writes are split over the host's cores inside.
"""
from core.member_abi import MEMBER_SEEDS_LENT
from core.member_abi import MEMBER_OP_SCORE_SAMPLES  # lane w707a: the pruning path's fit output
from core.member_devices import member_devices_call  # lane w520-d2: the estimator's devices (a sized RESULT call)
from core.member_state_entry import MemberStatePtr  # lane w520-d2a: the sized call's state entry (its devices)
from core.member_abi import MEMBER_CW_GIVEN  # parity-main G19: an XLinear classifier's dict class_weight table
from core.member_abi import MEMBER_U32  # lane wiring-core (G09 W2): a data output stated uint32
from core.member_abi import MEMBER_U16  # lane w5-jrm: a column-major 2-byte matrix reordered as its words
from core.member_abi import MEMBER_U64, MEMBER_X_FP_WORDS  # w31-pa: a fingerprint fit's width in bits
from core.member_abi import MEMBER_NONE  # lane runtime-decisions: an output's "none_negative" field
from core.member_abi import member_score_lengths_refusal  # w51-native: the one short-y score refusal
from core.member_families import MEMBER_FAMILY_XLINEAR
from core.member_families import MEMBER_FAMILY_HDBSCAN  # audit w1012a: a precomputed matrix's missing distances
from core.member_families import MEMBER_FAMILY_LINEAR_EXT  # lane w550-a4: its CV classes' splitter splits
from core.member_families import MEMBER_FAMILY_COVARIANCE  # lane w734: GraphicalLassoCV's, the same way
from core.member_family_dummy import (  # lane w743: DummyClassifier's constant, matched to the fit's classes
    MEMBER_FAMILY_DUMMY, DUMMY_KIND_CLASSIFIER, DUMMY_WORD_STRATEGY, DUMMY_WORD_CONSTANT, DUMMY_STRATEGY_CONSTANT,
)
from core.member_class_weight import member_cw_given_family, member_cw_given_wide  # lane core-owed-d: dicts lent
from core.member_family_dummy import DUMMY_CONSTANT_DICT  # a nested DummyClassifier's constant, matched as a dict
from core.member_plan_cw import (
    member_cw_absent_words, member_cw_constant_repr, member_nested_class_dict, member_plan_cw_spec,
)
from core.member_plan_cw import member_plan_cw_option_table  # the one dict table write
from core.member_plan_cw import member_plan_cw_monotonic_refuse  # lane w652: the trees' monotonic_cst before a table
from core.member_abi import MemberCwGiven  # lane core-owed-f: the one GIVEN table holder (a nested plan's too)
from core.member_schema_types import SCHEMA_UNION, SCHEMA_PACK_WORD
from core.member_fit_names import member_fit_name_words  # lane w1056: a dict keyed by column name, names to positions
from core.member_label_one import member_scorer_given  # lane w1068: early stopping by a scorer's name
from core.member_result import member_result_array, member_result_labels, member_result_text_labels
from core.member_result import member_result_rank4  # lane w1180: `_slot_field`
from core.member_abi import MEMBER_STEPS_RANK4_BASE
from core.member_result import member_result_shaped_by  # lane runtime-decisions (an output's "shape_block")
from core.member_result import member_result_field_rows  # lane fix-convc-audit (a method's "field_block")
from core.member_result import member_result_negative  # lane runtime-decisions (an output's "none_negative")
from core.member_container_result import member_result_container  # lane thin5-core (D3): a method output's container
from core.member_result import member_result_list_by, member_result_list_sizes  # audit runtime-decisions ("list_by")
from core.member_result import member_result_pairs  # lane thin2-core: THE PAIRS FORM (a window method's "pairs")
from core.member_result import member_result_list_into  # lane thin2-core: the list form into the caller's dsts
from core.member_result import member_result_list_dsts_ready  # lane thin3-core: its dsts checked before the call
from core.member_result import member_result_text_value  # lane thin2-core (row 32): a U8 output's text form
from core.member_result import member_result_text_join  # lane thin3-core: a TEXT output's values joined
from core.member_result import member_result_pair_dict  # lane thin4-core (D1 f): the pair answer (first, {dict})
from core.member_result import member_result_cut_by  # lane thin4-core (D1 d / g): a values field cut by its counts
from core.member_result import member_result_per_output_list  # lane core12 (last-py N1): a per-output output's list
from core.member_abi import MEMBER_BOOL  # lane thin2-core (row 32): a "bool" U8 output's dtype
from core.member_schema_types import SCHEMA_VALUE_FLOAT  # lane thin4-core (D1 f): a given float parameter's field
from core.member_schema_types import SCHEMA_DICT_NAMES  # lane w80-r-adapter: a dict of the language's names
from core.result_store import ResultNesting  # audit runtime-decisions: the list form's "@nesting" fields
from core.member_present import member_present_text_coded  # lane core-labels-out (NOT_IN_CORE rows 5-6)
from core.member_present import member_present_keeps_label_dtype  # lane doors-data D1
from core.member_present import member_present_label_dtype  # a RESULT predict in the fit's label dtype
from core.member_present import member_present_text_form  # lane w14-core item 1: the labels' TEXT form
from core.member_present import member_present_asked_dtype  # an encoder's `dtype`
from core.member_present import member_present_step_rank  # a recurrent predict of one row a step: (n, T[, width])
from core.member_schema_types import SCHEMA_ROLE_CLASS_CODES, SCHEMA_SPARSE_OUTPUT_SAME, SCHEMA_OUT_STATE
from core.result_store import ResultArray, result_zero_width
from core.result_array import RESULT_ANSWER_CSR, RESULT_FORM_FIELD  # a CSR answer's "@form" word
from core.prep_kinds import PREP_KIND_IMPUTER, PREP_KIND_LABEL, PREP_KIND_ONEHOT, PREP_KIND_SPLINE  # a leaf of kind numbers: `member_host_csr_asked`
from core.member_abi import MEMBER_COLS_ZERO_WIDTH  # parity-api: an (n, 0) output
from core.member_dtypes import MEMBER_C64  # lane w1178: a spherical transform's answer in a slot
from core.member_dtypes import MEMBER_ROWS_EMPTY  # a family query's (0, n) answer
# lane adapters-thin (row 1, THE LIST FORM): the counts attribute read by the core (was every adapter's read after the call)
from core.member_abi import MEMBER_OP_PREDICT_PROBA
from core.member_schema_run import schema_attribute_read, schema_attribute_copy
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call,
    MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_OP_OUTPUTS, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_BORROWS_FIT, MEMBER_EXPORT_OWN, MEMBER_CAN_CLASSIFIER, MEMBER_FIT_OPTIONS,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8,
    MEMBER_HOME_HOST, MEMBER_FAMILY_QUERY, MEMBER_OP_TRANSFORM, MEMBER_OP_PARTIAL_FIT, MEMBER_DTYPE_UNSAID,
    MEMBER_OP_INVERSE_TRANSFORM, MEMBER_LABELS_ANY, MEMBER_Y_AS_GIVEN, MEMBER_X_AS_GIVEN, MEMBER_LABEL_TRANSFORMER,
    MEMBER_PAIRED, member_dtype_bytes, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_VALUES_GIVEN,
)
from std.memory import bitcast
from std.math import nan
from std.memory import unsafe_memcpy  # lane doors-data P9: copy=False's write-back
from core.admitted_input import admitted_cast_f32
from core.admitted_refusals import meta_nonfinite_member  # lane w4-core-owed: a META fit's nested finite proof
from core.member_admit_words import member_value_error_finite
from core.member_abi import MEMBER_X_UNTESTED, MEMBER_Y_UNTESTED, MEMBER_HOME_HANDOFF
from core.member_abi import MEMBER_X_NONFINITE
from core.meta_words import META_ITERIMP, META_RFE_CLASSIFIER  # (the schema's kind word of RFE and the selectors like it)
from core.meta_words import META_MULTI_CLASSIFIER  # w520-s2-audit: MultiOutputClassifier.partial_fit's labels
from core.meta_words import meta_search_renews  # audit w1090g: `_y_stays`' `rows_split` of a search
from core.meta_words import meta_more_renews  # lane w1108: and of a tuned threshold
from core.meta_words import meta_outputs_kind, meta_y_there  # lane w1143: and the outputs of a MultiOutput's and a chain's y
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_FLOAT
from core.cast_in import CAST_KIND_BOOL  # lane thin4-core: a regressor's BOOL targets
from core.member_abi import MEMBER_BOOL32  # lane thin4-core (D2): R's 4-byte logical
from core.member_convert import member_convert, member_reorder_words
from core.member_convert import member_convert_published  # 2026-12-17: an output's conversion writes the one NaN word
from core.nan_canon import NAN_CANON_ON, nan_canon_dtype, nan_canon_rows
from core.nan_canon import nan_canon_words  # lane w451a-audit: a core-held RESULT output published once
from core.member_host_surface import (
    member_host_admit, member_host_admit_weights, member_host_estimator, member_host_shape, member_host_x_deferred,
    member_host_x_flags, member_host_entry_refuse, member_host_admit_shape, member_host_admit_settings,
    member_host_admit_after_xy, member_host_x_deferred_kernel_svm, member_host_shape_from_fit,
    member_host_handed_flags, member_host_handed_refuse, member_host_tree_family,
)
from core.kernel_admit_words import kernel_family_fit_flags, kernel_svm_fingerprint
from core.seam_admit import seam_ksvm_fp_admit_fit, seam_ksvm_fp_admit_shape  # split-seams-b: the kernel unit when split
from core.member_families import (
    MEMBER_FAMILY_SCALER, MEMBER_FAMILY_DECOMPOSITION, MEMBER_FAMILY_SPECTRAL, MEMBER_FAMILY_XNEIGHBORS,
    MEMBER_FAMILY_CHOLESKY, MEMBER_FAMILY_PREP, MEMBER_FAMILY_SELECT, MEMBER_FAMILY_FORECAST,
    MEMBER_FAMILY_FORECAST_SEQ, MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_SPLIT, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_XDECOMP,
    MEMBER_FAMILY_NAIVE_BAYES, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_TREE, MEMBER_FAMILY_EXTRA_TREES,
    MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_MLP,
    MEMBER_FAMILY_GP,  # w49-native: a fingerprint fit's width in bits is the GP's only
    MEMBER_FAMILY_FORECAST_X,  # lane w1180: a series in a slot
    MEMBER_FAMILY_STATESPACE,  # lane w1180: a filter's answers in slots
)
# lane untangle-front (2026-12-09): the door's family calls (the outlier label, TargetEncoder's splits,
# Sequential.layers) through core/seam_door_family.mojo: inlined direct calls in the single library, the family's unit
# in a split build; each once per fit or property read
from core.seam_door_family import seam_outlier_label_block, seam_prep_target_splits, seam_sequential_layers_result
from core.seam_front_words import PrepSplitsHeld, SEQUENTIAL_LAYERS_QUERY
#: core/neighbors_member.mojo NB_KIND_RADIUS_CLASSIFIER (that member is not on the door's import path)
comptime _NB_RADIUS_CLASSIFIER = 4
# the linear classifiers' `scoring`; a lent list of words read (`member_label_words_read`)
from core.member_label_one import member_label_one_at, member_label_words, member_label_words_read
from core.member_label_texts import member_label_texts, member_label_texts_asked  # UMAP's target_metric='string'
from core.member_label_texts import member_label_values  # a MultiOutputClassifier's partial_fit over a class_weight dict
from core.label_values import label_values_group
from core.member_score_labels import member_final_scorer, member_score_numbers  # `score` of labels the fit did not see (lane w999)
from core.msel_scorer_words import msel_scorer_regression, msel_scorer_row
# Pipeline.fit's stepname__keyword (`_step_fit_words`)
from core.member_fit_keyword import member_hands_keywords, member_pipe_value_words, StepKeyword
from core.same_ints import same_ints
from core.meta_words import MetaStepWeights, STEP_TAKES_OPTIONS, meta_steps_words, meta_steps_wide
from core.member_fit_handed import MemberFitViews, VIEWS_LABELS, VIEWS_WORDS
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f32_strided
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.sparse_admit import sparse_given
from core.member_host_sparse import (
    MemberSparseHeld, member_host_sparse_x, member_host_sparse_dst_open, member_host_sparse_dst_close,
    member_host_sparse_retry, member_host_sparse_carry, member_sparse_copy_text, SPARSE_HELD_DENSE,
)
from core.member_partial_classes import (
    member_partial_takes_classes, member_partial_classes_named, member_partial_classes_split,
    member_partial_classes_refused, member_partial_classes_codes, member_partial_labels, member_labels_given_order,
    member_labels_given_value, member_partial_classes_outputs, member_partial_indicator, member_warm_same_classes,
)
from core.split_grid_words import split_grid_words  # lane untangle-front: moved unchanged out of model_selection/
from core.member_names import member_feature_names
from core.member_schema_state import MemberSchemaRecord, MemberFitKept, MEMBER_FORGET_NEVER, MEMBER_FORGET_AT_START
from core.member_schema_state import MEMBER_FORGET_AFTER_PARAMS, MEMBER_FORGET_AFTER_X_SHAPE

# lane split-seams-a: a composed score's metric through core/seam_metrics.mojo (inlined direct calls in the single
# library; the metricsfn unit in a split build): once per score call
from core.seam_metrics import (
    seam_score_accuracy, seam_score_accuracy_weighted, seam_score_r2_weighted,
)
from core.reg_check_weights import reg_check_weights  # lane untangle-front: moved unchanged out of metrics/
from core.member_labels import (
    MemberLabels, MEMBER_CLASSES_LABELS, member_labels_encode, member_labels_decode_rows, member_labels_codes,
    member_labels_encode_unlabeled, MEMBER_LABELS_TEXT, MEMBER_LABELS_CLASSES,
    MEMBER_LABELS_ANY_NUMBER, MEMBER_LABELS_ANY_FINITE, member_labels_decode_columns, member_labels_codes_columns,
    member_labels_encode_columns, member_labels_subset_misses, member_labels_check_outputs_targets,
    member_labels_indicator, member_labels_indicator_truth, member_labels_table,
)
from core.member_indicator_family import member_labels_indicator_family
from core.member_schema import (
    schema_check_at, SchemaAt, SchemaPacked, schema_check_param,
    SchemaGiven, schema_given, schema_check_given, schema_check_missing, schema_words_read,
)
from core.member_schema import schema_check_missing_none  # lane w6-core: a fit given no keywords
from core.member_schema import schema_outputs_absent  # a method output's "when" on the call's finals
from core.member_schema import _truthy  # the reader's truth of a value (sparse_output, dense_output)
from core.member_abi import MEMBER_OUTPUTS_ENTRIES, member_call_of, member_outputs_of  # a Pipeline that ends in a CSR's writer
from core.member_abi import MEMBER_OUTPUTS_ENTRIES_F32  # audit w1108a: a union's CSR in its answer's own type
from core.member_csr_x import csr_own_dst
from core.sparse_result import csr_values_as, dense_csr_result, sparse_csr_result  # a transform's rows as a CSR answer
from core.sparse_result import held_result_csr  # a fit's own rows as one
from core.member_device_io import member_device_dst, member_handoff_entries, member_handoff_free, member_handoff_new
# lane w1090: a supervised fit's y in a slot (`_fit_steps`)
from core.member_abi import MEMBER_DEVICE_Y_FIT
from core.member_device_io import member_handoff_home, member_words_view
from core.member_device_io import member_word_view  # lane w1183: a recurrent fit's lengths in a slot
from core.member_device_io import MemberAnswer, member_handoff_route  # lane w1132: an answer that stays on the device
from core.member_abi import (  # lane w1132b: a predict's labels made on the device (`_codes_op`)
    MEMBER_CODES_OF_DECISION, MEMBER_CODES_OF_PROBA, MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_OP_DECISION,
    MEMBER_PROBA_F32_EXACT,
)
from core.member_families import MEMBER_FAMILY_SURVIVAL, MEMBER_FAMILY_SURVX  # lane w1132c: `member_host_call_result`
from core.member_device_io import MemberHandoff  # (a float64 answer's float32 words: `_answered_there`)
from core.member_device_io import member_device_x  # lane w1108: a partial_fit's X, y and weights in slots
from core.member_partial_there import (
    handed_partial_classes, handed_partial_indicator, handed_partial_labels, handed_partial_outputs,
)
from core.member_device_io import member_handoff_finite  # audit w1090g: a composition's targets in a slot (`_fit_steps`)
from core.member_families import MEMBER_FAMILY_KERNEL_SVM
from core.member_handed_y import handed_indicator, handed_labels, handed_targets
from core.member_handed_y import handed_label_columns, handed_labels_unlabeled  # lane w1090i
from core.member_handed_y import handed_weights  # lane w1090c: a fit's sample weights in a slot
from core.member_abi import MEMBER_DEVICE_W_FIT
from core.member_y_columns import member_codes_wide, member_targets_wide  # several columns of y in a slot (`_y_stays`)
from core.member_families import MEMBER_FAMILY_PLS  # lane w1145: `member_answers_there`
from core.member_families import (  # lane w1178: answers left in slots
    MEMBER_FAMILY_BIOMED, MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_FFT, MEMBER_FAMILY_GEOSTAT, MEMBER_FAMILY_SIGNAL,
    MEMBER_FAMILY_SIGNAL_SPATIAL,
)
from core.msel_split_words import msel_spec_stratified  # lane w1090e: `_y_stays`, a splitter that reads the labels
from core.member_predict_dst import MemberLeft
from core.member_device_io import member_handoff_largest, member_x_word, member_y_floats  # lane w1143: `_score_there`
from core.member_device_io import member_handoff_recoded  # lane w1178: a fit's labels in a slot beside a `classes` list
from core.member_score_there import score_codes_there, score_kind_there, score_vectors_there
from core.member_score_there import score_columns_there, score_labels_paired  # lane w1196: `_score_outputs_there`
from core.member_score_there import score_member_reads, score_member_there  # lane w1177: a scoring's score, a D^2
from core.member_score_labels import SCORES_ITSELF, member_scores_by
from core.member_abi import member_answers_sparse
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_XY,
    SCHEMA_STAGE_FIT_DATA, SCHEMA_STAGE_FIT_X, SCHEMA_STAGE_CALL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT, SCHEMA_SCORE_MEMBER, SCHEMA_SCORE_ACCURACY,
    SCHEMA_SCORE_R2, SCHEMA_SCORE_MEMBER_OR_ACCURACY,
    SCHEMA_INPUT_NO_X, SCHEMA_INPUT_Y, SCHEMA_OUTPUT_RESULT, SCHEMA_OUTPUT_SCALAR,
    SCHEMA_OUTPUT_SELF, SCHEMA_SIZE_BASE, SCHEMA_SIZE_SCALAR,
    SCHEMA_INPUT_Y_OPTIONAL, SCHEMA_INPUT_WEIGHTS, SCHEMA_ESTIMATOR_FORECASTER, SCHEMA_OP_NAMES, SCHEMA_ATTR_STATE,
    SCHEMA_DTYPE_TEXT, SCHEMA_PACK_FIT_OPTION, SCHEMA_VALUE_DICT,
    SchemaMethod, SCHEMA_SIZE_SQUARE, SCHEMA_SPARSE_OUTPUT_CSR,
    SCHEMA_SHAPE_FORM_VECTOR, SCHEMA_SIZE_UNKNOWN, SCHEMA_SHAPE_FORM_X3, SCHEMA_SHAPE_FORM_MATRIX, SCHEMA_SHAPE_FORM_BY_Y,
    SCHEMA_INPUT_X,  # lane doors-meta P5: a plain method's optional X (`_x_optional`)
)
from core.class_weight_plan import class_weight_dict_refused, class_weight_text_key
from core.outlier_label_decode import outlier_label_given, outlier_decode_labels, outlier_score_codes  # doors-meta D4
from core.member_schema_text import schema_float_repr
# lane w55-schema-tables (2026-12-13): the count, and each estimator's family and kind WITHOUT decoding it, from the
# index (a scan of the table that decoded every estimator would, in a split library, ask every unit for its rows)
# (lane w622-untangle-hubs: from the directory, core/member_schema_directory_source.mojo: no list compiled here)
from core.member_schema_directory_source import schema_directory
# lane wire-core3 (lack-b3 W-SEQ-*): a recurrent classifier's steps in the label and score paths (a leaf over
# sequence/xseq_neural_run.mojo, which the schema table above already imports)
from core.member_sequence_steps import (
    sequence_step_labels, sequence_step_codes, sequence_score_lengths, sequence_score_predict_words,
    sequence_step_weights, handed_step_labels, handed_partial_step_labels, handed_score_steps, handed_score_weights,
    sequence_score_slot, sequence_score_words_home,  # lane w1183: a score's lengths in a slot
)
from core.device_route import DEVICE_GPU, DEVICE_INSTALL, DeviceRoute
# lane LOOP-SPINE: every per-call, per-fit and per-step read of a schema estimator reads the one built per binary
from core.member_schema_cache import schema_estimator_ref, schema_method_view_ref, SchemaEstimatorPtr, schema_kind_ref
from core.member_abi import MEMBER_OP_PREDICT_STD
from core.member_schema_text import schema_repr_text, schema_class_named
from core.state_copy_words import state_refused_argument  # a member's refusal of what it was handed
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT, MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
# lane lack-b2 W6 (lane wire-core2): a leaf of the door (it imports no door, resolver or member module)
# lane split-seams-a: through core/seam_sequence.mojo (inlined direct calls; the nnmodels unit in a split build)
from core.seam_sequence import seam_sequence_state_dict, seam_sequence_load_state_dict
# lane wire6 (genfix3's open item): Sequential.layers as the old package's tuples, names included (lane untangle-front:
# through core/seam_door_family.mojo, imported above)
from core.member_families import MEMBER_FAMILY_NN_SEQUENTIAL
# (lane w662: core/seam_nn_optim.mojo, the optimizer's device word and the schedules' from_config device, removed
# with lr_schedule and from_config; the NN_OPTIM / NN_SCHEDULE family words it needed with it)
# lane doors-device (P1): the caller-held resident scope's offer, once per public member call (one atomic load outside
# every scope); IsolationForest's multi-device plan through C (D9)
from core.resident_scope import resident_offer, resident_offer_scope, resident_withdraw
from core.member_abi import MEMBER_SCOPE_NONE  # doors-device-audit: the offer's "no scope" answer
from core.member_host_surface import member_host_iforest_devices
from core.member_families import MEMBER_FAMILY_ISOLATION_FOREST
from core.member_families import MEMBER_FAMILY_COPULA  # lane w1332: `member_host_call_result`


#: Or-ed into a view's dtype word by an adapter (the C API's MOJOLEARN_LAYOUT_COLUMN_MAJOR mirrors it;
#: tools/ops/check_capi_header.py): element (i, j) at i + j * rows. An input view is cast to row-major by
#: `member_host_cast`; an output view is written column-major by `_out_close`.
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256
#: lane forms-c (ABI 15, same bump; capi MOJOLEARN_LAYOUT_DEVICE): or-ed into an array block entry's dtype word, the
#: pointer is a `mojolearn_device_array` descriptor of a device array the CALLER owns (core/device_route.mojo
#: DEVICE_ARRAY_WORDS words). Taken only by a Program's run (autograd/session_op_admit.mojo `SessionArrays.device_input`;
#: capi `_array_check` refuses it for every other method); never cast by this door.
comptime MEMBER_LAYOUT_DEVICE = 16384
#: core/admission_array.mojo ADMIT_LAYOUT_STRIDED (restated: the cast's guard only; interface version 14)
comptime _LAYOUT_STRIDED = 2048


# THE CONSTRUCTION HALF is core/member_host_make.mojo (2026-12-27; AGENTS.md part 5 "Compilation and verification are
# untangled"): `MemberNamed`, the mask read, every construction by name and its record, the nested estimator's and the
# grid's stages, the labels given back, and the helpers both halves read, moved there unchanged. This module imports
# them (the names below are also what its importers still take from here); that module never imports this one, so a
# library that only makes states (the tokenizer's, the trees', the statistics') no longer compiles the fit and the calls.
from core.member_host_make import (
    MemberNamed, member_host_mask, member_host_nested, member_host_grid, member_host_labels_restore,
    member_host_named_refusal, member_host_new_named, member_host_set_params_refusal, member_host_adopt,
)
from core.member_host_make import _fit_takes_labels, _has_stage, _aux_copy, _aux_view, _exported_words, _new_made
from core.member_host_make import _warm_start_given


def member_host_record(plan: MemberPlan, state: Int) raises -> MemberSchemaRecord:
    """The record of a state NOT made by name (lane CAPI-STATE): no schema estimator (index and kind -1), its
    kind-exact capability mask (one metadata call) and its public class name by the mask's rule. A refusal raises
    the member's words; the caller frees the NEW state. Once per construction."""
    var record = MemberSchemaRecord()
    record.mask = member_host_mask(plan, state)
    record.name = member_host_estimator(plan.family, record.mask)
    return record^


def member_host_cast(view: MemberMatrix, ints: Bool, mut held: List[Float32],
                     targets: Bool = False) raises -> MemberMatrix:
    """A caller's view as the members take it (dense row-major float32). A float32 row-major view (and a
    column-major one of one row or one column: the same layout) is returned as it is: no copy, as before. A float64
    view (and, with `ints`, an int32 / int64 one), or a column-major one, is cast ONCE into `held` (sized here,
    uninitialised: the cast writes every element, so no second pass) by `admitted_cast_f32` (the Python door's
    classical float32 words and its float64 overflow refusal; row tasks across the host's cores). Without `ints`
    an int32 view is kept as it is (a classifier's class codes). A view of another dtype passes through for the
    member to take or refuse in its own words; a column-major one of several columns is refused here. The caller
    names `held` again after the member call that reads the returned view. Once per public call. A SPARSE view (its
    dtype word carries MEMBER_LAYOUT_SPARSE: the address of one `mojolearn_sparse` descriptor, docs/plans/
    C_LIBRARY_SPARSE_INPUT.md 2.1) passes through untouched to the member's admission (core/member_csr_input.mojo;
    decision (g), audit-p3-m-mani SN2: without it 1024 & 255 = 0 = MEMBER_F32 read the descriptor as dense rows)."""
    if (view.dtype & MEMBER_LAYOUT_SPARSE) != 0:
        # the method's sparse rule ran first (core/member_host_sparse.mojo, lane sparse): what still carries the bit is
        # the descriptor a member admits itself or the core's CSR block, both read by the member, never cast here
        return view
    if (view.dtype & _LAYOUT_STRIDED) != 0:
        # interface version 14 (lane core-admission W-ADM2): a `mojolearn_strided` descriptor is admitted where the C
        # call is decoded (capi `_strided_in`, core/admission_array.mojo); one reaching the cast was not, and is never
        # read as rows. One bit test per cast
        raise Error("ValueError: mojolearn core: a strided array descriptor reached the input cast unadmitted (pass it "
            + "through mojolearn_member_fit / _call / _call_named)")
    var dtype = view.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (view.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and view.rows > 1 and view.cols > 1
    var item = 0
    var kind = CAST_KIND_FLOAT
    if dtype == MEMBER_F32:
        item = 4
    elif dtype == MEMBER_F64:
        item = 8
    elif ints and dtype == MEMBER_I32:
        item = 4
        kind = CAST_KIND_SIGNED
    elif ints and dtype == MEMBER_I64:
        item = 8
        kind = CAST_KIND_SIGNED
    elif ints and targets and dtype == MEMBER_BOOL:
        # lane thin4-core (thin4-g2 check 1: MATLAB sends a logical y as MOJOLEARN_DTYPE_BOOL to every estimator): a
        # regressor's BOOL targets cast once to float32 0.0 / 1.0, as MATLAB's double y was (a classifier's BOOL labels
        # are widened by the label encoder before, `_widen_labels`). One compare more, only for a dtype passed through.
        # lane thin5-core (D2 g): TARGETS only (`targets`, the fit's y cast): a BOOL X still passes through as given,
        # as before thin4-core (k-NN / GP Tanimoto and Jaccard read boolean fingerprint rows as their bytes,
        # cluster/neighbors_member.mojo `_fp_word_bytes`, gaussian_process/gp_member.mojo `_fp_word_item`)
        item = 1
        kind = CAST_KIND_BOOL
    elif ints and targets and dtype == MEMBER_BOOL32:
        # lane thin4-core (D2): R's 4-byte logical targets (0 / 1 int32 words) cast to float32 as int32 is
        item = 4
        kind = CAST_KIND_SIGNED
    var same = view  # every other field (stride, offset, home, steps) kept
    if item == 0:
        if column_major and view.given():
            # lane w5-jrm (2026-12-12; julia.log py110 / py111 Tanimoto fingerprints, fn42 complex pairs: "a
            # column-major matrix of dtype 4 / 16 / 11 is not cast"): a column-major matrix of a dtype passed through
            # (uint8 / bool fingerprint bytes, complex64 pairs, ...) is reordered ONCE into row-major in its own dtype,
            # its words copied as an unsigned integer of the same width (core/member_convert.mojo, row tasks; a
            # same-width copy changes no bit), then passed through as before. Only a call that was refused pays it
            # (w7-audit: the one reorder body `_reorder_once`, shared with `member_host_as_given`)
            held = List[Float32](unsafe_uninit_length=(view.rows * view.cols * _reorder_bytes(dtype) + 3) // 4)
            return _reorder_once(view, dtype, Int(held.unsafe_ptr()))
        same.dtype = dtype  # passed through: the member takes it or refuses it in its own words
        return same
    if (dtype == MEMBER_F32 and not column_major) or not view.given() or view.cols <= 0:
        # read as it is (no copy), or nothing to read: a view not given, or of no columns, whose refusal is the
        # admission's in the float32 words the Python door's cast would give it
        same.dtype = MEMBER_F32
        return same
    var rows = view.rows
    var cols = view.cols
    held = List[Float32](unsafe_uninit_length=rows * cols)
    var first = view.data + view.offset * view.stride * item
    var s0 = item if column_major else view.stride * item
    var s1 = rows * item if column_major else item
    _ = admitted_cast_f32(first, s0, s1, rows, cols, item, kind,
                          MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr())))
    var cast = MemberMatrix(Int(held.unsafe_ptr()), rows, cols, MEMBER_F32)
    cast.steps = view.steps  # a rank-3 X keeps its T (lane PASS2-WIRE: the cast dropped it)
    return cast


def member_host_as_given(view: MemberMatrix, mut held: List[UInt8]) raises -> MemberMatrix:
    """X / y AS GIVEN (MEMBER_X_AS_GIVEN / MEMBER_Y_AS_GIVEN, audit-p3-n-prophet X1; lane AUDIT-W2-CORE): the caller's
    view in ITS OWN dtype, with the layout bit resolved as `member_host_cast` resolves it for every other member, so an
    opted-in member never sees MEMBER_LAYOUT_COLUMN_MAJOR: one row or one column is the same layout (the bit dropped);
    a column-major matrix of several columns is reordered ONCE into `held` in its own dtype (core/member_convert.mojo,
    row tasks; a dtype the converter does not write is refused in words, as `member_host_cast` refuses it). A sparse view
    passes through. The member then takes or refuses the dtype in its own words (split / TargetEncoder y, Pelt's signal,
    ProphetForecaster's t, the survival kinds). A column-major matrix of TEXTS keeps its bit: its values have no one
    width to reorder by, and the reader of several text columns (a splitter's y) reads them by the layout. Once per call
    of an opted-in state; nothing for any other state."""
    if (view.dtype & MEMBER_LAYOUT_SPARSE) != 0 or (view.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) == 0:
        return view
    var dtype = view.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var same = view
    same.dtype = dtype
    if not view.given() or view.rows <= 1 or view.cols <= 1:
        return same
    if dtype == MEMBER_LABELS_TEXT:
        return view
    held = List[UInt8](unsafe_uninit_length=view.rows * view.cols * _reorder_bytes(dtype))
    return _reorder_once(view, dtype, Int(held.unsafe_ptr()))


def member_host_x_admit(mut call: MemberCall, mask: Int, mut x_held: List[Float32], mut xg_held: List[UInt8]) raises:
    """THE CALL'S X as the member reads it (lane w27-core: ONE BODY of the fit's, the method's and the predict's
    `member_host_cast` / `member_host_as_given` choice, which were three): cast or reordered once into `x_held` /
    `xg_held` (the caller keeps them alive past the member call), or the caller's view as it is. A copy marks
    `call.x_copied` (THE LIFETIME RULE: it dies with the call, so a member that reads X after the call owns a copy).
    One compare more per call."""
    var before = call.x.data
    if (mask & MEMBER_X_AS_GIVEN) == 0:
        call.x = member_host_cast(call.x, True, x_held)
    else:
        call.x = member_host_as_given(call.x, xg_held)
    if call.x.data != before:
        call.x_copied = True


def _reorder_bytes(dtype: Int) raises -> Int:
    """The element width of a column-major matrix `_reorder_once` reorders: 1, 2, 4, 8 or 16 bytes (complex128); any
    other is refused in words. Once per reordered input."""
    var bytes = member_dtype_bytes(dtype)
    if bytes != 1 and bytes != 2 and bytes != 4 and bytes != 8 and bytes != 16:
        raise Error("ValueError: mojolearn core: a column-major matrix of dtype " + String(dtype)
            + " is not reordered by the core (elements of 1, 2, 4, 8 or 16 bytes are)")
    return bytes


def _reorder_once(view: MemberMatrix, dtype: Int, dst: Int) raises -> MemberMatrix:
    """THE ONE REORDER of a column-major matrix into row-major in its own dtype (w7-audit: the body of
    `member_host_cast`'s passed-through dtypes and `member_host_as_given`, which were two): its words copied as the
    unsigned or integer word of the same width (core/member_convert.mojo, row tasks; a same-width copy changes no bit)
    into the caller's `dst` (rows x cols x `_reorder_bytes(dtype)` bytes). A column-major rows x cols block is a
    row-major cols x rows one (row stride `rows`): written column-major, that is the caller's matrix row-major. One
    copy per reordered input."""
    var bytes = _reorder_bytes(dtype)
    var first = view.data + view.offset * view.stride * bytes
    if bytes == 16:
        # complex128 (w7-audit): two uint64 words an element, the same rule word by word (core/member_convert.mojo
        # `member_reorder_words`; no scalar dtype is 16 bytes wide)
        member_reorder_words(first, view.rows, dst, view.cols, view.rows, 2)
    else:
        var word = MEMBER_U8 if bytes == 1 else MEMBER_U16 if bytes == 2 else MEMBER_I32 if bytes == 4 else MEMBER_I64
        member_convert(first, word, view.rows, dst, word, view.cols, view.rows, True)
    var dense = MemberMatrix(dst, view.rows, view.cols, dtype)
    dense.steps = view.steps
    return dense


# ---- the caller's output dtype and layout (module note)


struct _Out(Movable):
    """A caller's output view and what the member writes instead (`member`): the caller's own view (`convert`
    False) or a buffer of the member's dtype the door holds (`held`, one 4-byte word an element of float32 / int32,
    two of float64 / int64), written into the caller's by `_out_close`."""
    var caller: MemberMatrix
    var member: MemberMatrix
    var held: List[UInt32]
    var convert: Bool
    var labels: Bool
    var column_major: Bool
    var whole: Bool  # the member's float32 words become the caller's integers: a NaN or an infinity is refused

    def __init__(out self, caller: MemberMatrix):
        self.caller = caller
        self.member = caller
        self.held = List[UInt32]()
        self.convert = False
        self.labels = False
        self.column_major = False
        self.whole = False


def _out_wide(dst: MemberMatrix, labels: Bool) -> Bool:
    """The call asks a wide output: a given float64 / int64 dst, or a predict decoded to labels. Only such a call
    asks the member its own dtype (`_member_said`); a float32 / int32 dst pays these compares and nothing else."""
    if not dst.given():
        return False
    var wanted = dst.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    return labels or wanted == MEMBER_F64 or wanted == MEMBER_I64


def _member_said(plan: MemberPlan, state: Int, operation: Int, features: Int, targets: Int, classes: Int = 0) -> Int:
    """The member's own dtype of `operation`'s output for its live `state` (MEMBER_OP_OUTPUTS `out_dtype`), or
    MEMBER_DTYPE_UNSAID when it does not answer (no word, or an operation its OUTPUTS does not size: the operation
    itself then refuses in its own words). Asked only for a wide request (`_out_wide`), once per call (lanes cfix-a,
    cfix-b, reconciled by cfix-shared: X's and y's columns as `member_host_outputs` gives them)."""
    # audit verify-parts K4 (2026-12-09; identity.trees-stacking-clf-fit-transform, identity.m-voting-clf-calls: "a
    # StackingClassifier member writes transform as dense host float64 rows of 5 columns"): a FIT OUTPUT asks before the
    # fit, and an unfitted soft vote / stack sizes its transform from the class count; asked with none it refused, the
    # dtype went unsaid and the float64 dst was staged as float32. The fit passes its encoded class count (`classes`)
    try:
        var ask = MemberCall(plan.route, state)
        ask.flags = operation
        ask.x.cols = features
        ask.y.cols = targets
        ask.classes = classes
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
        return ask.out_dtype
    except error:
        _ = error
        return MEMBER_DTYPE_UNSAID


def _member_said_with(plan: MemberPlan, call: MemberCall, operation: Int) -> Int:
    """`_member_said` for a call with option words, which `call` already carries: the dtype of an answer the member
    sizes by them, which is one that gives its rows (`member_host_call_result`'s rule); MEMBER_DTYPE_UNSAID when it
    sizes none so. Once per call with option words and a wide dst."""
    try:
        var ask = MemberCall(plan.route, call.state)
        ask.flags = operation | MEMBER_FIT_OPTIONS
        ask.params = call.params
        ask.param_count = call.param_count
        ask.x.rows = call.x.rows
        ask.x.cols = call.x.cols
        ask.y.cols = call.y.cols if call.y.given() else 0
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
        return ask.out_dtype if ask.dst.rows > 0 and ask.out_cols > 0 else MEMBER_DTYPE_UNSAID
    except:
        return MEMBER_DTYPE_UNSAID


def _member_cols(plan: MemberPlan, state: Int, operation: Int, features: Int) -> Int:
    """The member's own column count of `operation`'s output for its live `state` (MEMBER_OP_OUTPUTS `out_cols`), 1
    when it does not answer: a recurrent classifier fitted with output='sequence' answers its steps per row
    (sequence/sequence_member.mojo `_outputs`; lane mlpseq WIRING 2). Once per composed score of a SEQUENCE state."""
    try:
        var ask = MemberCall(plan.route, state)
        ask.flags = operation
        ask.x.cols = features
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
        return max(1, ask.out_cols)
    except error:
        _ = error
        return 1


# A recurrent fit's array block in its declared order (core/schema/sequence.json fit "arrays";
# sequence/sequence_member.mojo _FA_*): lengths, h_0, c_0, then validation_data's X_val, y_val, lengths_val
comptime _SEQ_FA_LENGTHS = 0
comptime _SEQ_FA_XVAL = 3
comptime _SEQ_FA_YVAL = 4
comptime _SEQ_FA_LENGTHS_VAL = 5


struct _SeqBlockHeld(Movable):
    """A recurrent fit's array block as the member reads it (lane wire-core3): the addresses and dtype words in this
    frame (the caller's own words are never written), the float32 casts, a classifier's y_val codes."""
    var ptrs: List[Int]
    var dtypes: List[Int64]
    var casts: List[List[Float32]]
    var codes: List[Int32]
    var ranks: Int
    var shapes: Int

    def __init__(out self):
        self.ptrs = List[Int]()
        self.dtypes = List[Int64]()
        self.casts = List[List[Float32]]()
        self.codes = List[Int32]()
        self.ranks = 0
        self.shapes = 0


def _seq_extent(held: _SeqBlockHeld, i: Int, k: Int) -> Int:
    """Extent k of block array i (1 past its rank)."""
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=held.ranks)[unsafe_offset=i])
    if k >= rank:
        return 1
    var shape = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=held.shapes)[unsafe_offset=i]
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape)[unsafe_offset=k]) if shape != 0 else 1


def _sequence_fit_block(route: DeviceRoute, mut call: MemberCall, mut held: _SeqBlockHeld, classifier: Bool,
                        mut left: List[MemberLeft]) raises:
    """W-SEQ-YVAL's cast (lack-b3; the C54 rule for a block the member reads as float32): each given array of a
    recurrent fit's block that is not float32 row-major cast ONCE (`member_host_cast`: a 2-D view of its leading
    extents x its last) into `held`; a classifier's y_val left for `_sequence_yval_codes` (labels coded by the fit's
    classes; class codes as given). `call.arrays` / `array_dtypes` then name `held`'s lists. Once per such fit."""
    var n = call.array_count
    held.ranks = call.array_ranks
    held.shapes = call.array_shapes
    var src = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.arrays)
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.array_dtypes)
    held.ptrs = List[Int](capacity=n)
    held.dtypes = List[Int64](capacity=n)
    for i in range(n):  # small-loop(the fit's arrays: up to six)
        held.ptrs.append(src[unsafe_offset=i])
        held.dtypes.append(words[unsafe_offset=i])
    for i in range(n):  # small-loop(the fit's arrays: up to six)
        var at = held.ptrs[i]
        var word = Int(held.dtypes[i])
        if at == 0 or (i == _SEQ_FA_YVAL and classifier):
            continue
        if (word & 255) == MEMBER_F32 and (word & MEMBER_LAYOUT_COLUMN_MAJOR) == 0:
            continue
        var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=held.ranks)[unsafe_offset=i])
        var r = 1
        for k in range(rank - 1):  # small-loop(the leading extents of one array)
            r *= _seq_extent(held, i, k)
        var c = _seq_extent(held, i, rank - 1) if rank > 0 else 1
        if at < 0:
            # (lane w1198) int32 numbers of a session in a slot (core/member_keyword_slot.mojo): float32 in a slot of this
            # fit's own, one launch
            left.append(MemberLeft(member_y_floats(route, member_word_view(at, r * c, 1))))
            held.ptrs[i] = member_x_word(left[len(left) - 1].slot.view())
            held.dtypes[i] = Int64(MEMBER_F32)
            continue
        var one = List[Float32]()
        var view = member_host_cast(MemberMatrix(at, r, c, word & (MEMBER_LAYOUT_COLUMN_MAJOR * 2 - 1)), True, one)
        held.ptrs[i] = view.data
        held.dtypes[i] = Int64(MEMBER_F32)
        held.casts.append(one^)  # the cast's buffer moves with its list: `view.data` stays valid
    call.arrays = Int(held.ptrs.unsafe_ptr())
    call.array_dtypes = Int(held.dtypes.unsafe_ptr())


def _sequence_yval_codes(route: DeviceRoute, mut held: _SeqBlockHeld, labels: MemberLabels, est: String,
                         mut left: List[MemberLeft]) raises:
    """W-SEQ-YVAL (lack-b3): validation_data's y_val (labels, any numeric or TEXT dtype) coded by the FITTED classes
    into int32 codes (`member_labels_codes`), a label the fit did not see at a valid step refused. One label per step
    (y_val (n_val, T) in any layout, or n_val T labels): with lengths_val only the valid steps' labels are read and
    coded, padded steps code 0 (`sequence_step_labels` / `sequence_step_codes`, the fit's own pair). Once per fit
    given a validation target."""
    var at = held.ptrs[_SEQ_FA_YVAL]
    var word = Int(held.dtypes[_SEQ_FA_YVAL])
    var count = 1
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=held.ranks)[unsafe_offset=_SEQ_FA_YVAL])
    var r = 1
    for k in range(rank):  # small-loop(the extents of y_val)
        var extent = _seq_extent(held, _SEQ_FA_YVAL, k)
        count *= extent
        if k < rank - 1:
            r *= extent
    var c = _seq_extent(held, _SEQ_FA_YVAL, rank - 1) if rank > 0 else 1
    var nv = _seq_extent(held, _SEQ_FA_XVAL, 0) if len(held.ptrs) > _SEQ_FA_XVAL else count
    var per = count // nv if nv > 0 and count % nv == 0 else 1
    if at < 0:
        # (lane w1198) labels of a session in a slot: coded there among their own classes, then each class's code its place
        # among the fit's (as a labelled fit given `classes` does); a class the fit did not see is refused as below. A padded
        # step holds its sequence's first label, and the loss weighs it 0
        var y = member_word_view(at, count, 1)
        y.dtype = word & 255
        var y_lengths = held.ptrs[_SEQ_FA_LENGTHS_VAL] if per > 1 and len(held.ptrs) > _SEQ_FA_LENGTHS_VAL else 0
        var own = handed_labels(route, y, est, left) if per == 1 else handed_step_labels(
            route, y, nv, per, y_lengths, _seq_extent(held, _SEQ_FA_LENGTHS_VAL, 0) if y_lengths != 0 else 0, est, left)
        var place = List[Int32]()
        member_labels_codes(labels, MemberMatrix(own.address(), own.count(), 1, own.dtype), est, place)
        _ = own.count()  # read through its address above
        sequence_step_codes(place, own.count(), 1, List[Int](), String("y"))
        member_handoff_recoded(left[len(left) - 1].slot, place)
        held.ptrs[_SEQ_FA_YVAL] = member_x_word(left[len(left) - 1].slot.view())
        held.dtypes[_SEQ_FA_YVAL] = Int64(MEMBER_I32)
        return
    if per == 1:
        # one label a sequence (output='final'): the vector as given, every label coded
        member_labels_codes(labels, MemberMatrix(at, count, 1, word), est, held.codes)
        sequence_step_codes(held.codes, count, 1, List[Int](), String("y"))
    else:
        var lengths = held.ptrs[_SEQ_FA_LENGTHS_VAL] if len(held.ptrs) > _SEQ_FA_LENGTHS_VAL else 0
        var lengths_n = _seq_extent(held, _SEQ_FA_LENGTHS_VAL, 0) if lengths != 0 else 0
        var starts = List[Int]()
        var gathered = List[UInt8]()
        var steps = sequence_step_labels(MemberMatrix(at, r, c, word), nv, per, lengths, lengths_n, String("fit"),
                                         starts, gathered)
        member_labels_codes(labels, steps, est, held.codes)
        sequence_step_codes(held.codes, nv, per, starts, String("y"))
        _ = len(gathered)  # read by the coding through `steps`
    held.ptrs[_SEQ_FA_YVAL] = Int(held.codes.unsafe_ptr())
    held.dtypes[_SEQ_FA_YVAL] = Int64(MEMBER_I32)


def _sequence_yval_indicator(route: DeviceRoute, mut held: _SeqBlockHeld, columns: Int, est: String,
                             mut left: List[MemberLeft]) raises:
    """validation_data's y_val of a fit on a label indicator (lane w1065): an indicator of the same `columns`, its 0 / 1
    truth as int32 words, rows x columns. Once per fit given a validation target."""
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=held.ranks)[unsafe_offset=_SEQ_FA_YVAL])
    var wide = _seq_extent(held, _SEQ_FA_YVAL, 1) if rank == 2 else 1
    if rank != 2 or wide != columns:
        raise Error("ValueError: validation_data's y_val must be a label indicator of the training y's "
            + String(columns) + " labels, shape (n_samples, " + String(columns) + ")")
    if held.ptrs[_SEQ_FA_YVAL] < 0:
        # (lane w1198) in a slot: its float32 truth in a slot too, which the member reads as it is
        var there = member_word_view(held.ptrs[_SEQ_FA_YVAL], _seq_extent(held, _SEQ_FA_YVAL, 0), wide)
        there.dtype = Int(held.dtypes[_SEQ_FA_YVAL]) & 255
        _ = handed_indicator(route, there, est, left)
        held.ptrs[_SEQ_FA_YVAL] = member_x_word(left[len(left) - 1].slot.view())
        held.dtypes[_SEQ_FA_YVAL] = Int64(MEMBER_F32)
        return
    var view = MemberMatrix(held.ptrs[_SEQ_FA_YVAL], _seq_extent(held, _SEQ_FA_YVAL, 0), wide,
                            Int(held.dtypes[_SEQ_FA_YVAL]))
    _ = member_labels_indicator(view, est, held.codes)
    held.ptrs[_SEQ_FA_YVAL] = Int(held.codes.unsafe_ptr())
    held.dtypes[_SEQ_FA_YVAL] = Int64(MEMBER_I32)


def _sequence_yval_source_codes(mut held: _SeqBlockHeld, est: String) raises:
    """A STREAMED recurrent classifier's validation y_val (fit(source=, validation_data=(X_val, y_val[, lengths_val]))):
    the fit has no labels to code it by (the source's targets are class indices already, `batch_source_class_scan`),
    so integer class indices are taken as given, converted ONCE to the int32 codes the member reads (the core's one
    converter, row tasks across the host's cores); the member checks them against the source's classes. A float or
    other dtype is refused in words (it was refused as 'reaches the member as int32 class codes', an int64 yv the old
    door took). Once per such fit."""
    var at = held.ptrs[_SEQ_FA_YVAL]
    var word = Int(held.dtypes[_SEQ_FA_YVAL])
    var kind = word & 255
    if kind == MEMBER_I32 and (word & MEMBER_LAYOUT_COLUMN_MAJOR) == 0:
        return
    if kind != MEMBER_I64 and kind != MEMBER_I32 and kind != MEMBER_U8:
        raise Error("TypeError: " + est + ".fit(source=): validation_data's y_val holds the source's class indices, "
            + "integers, got dtype word " + String(word))
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=held.ranks)[unsafe_offset=_SEQ_FA_YVAL])
    var r = 1
    for k in range(rank - 1):  # small-loop(the leading extents of y_val)
        r *= _seq_extent(held, _SEQ_FA_YVAL, k)
    var c = _seq_extent(held, _SEQ_FA_YVAL, rank - 1) if rank > 0 else 1
    held.codes = List[Int32](length=max(r * c, 1), fill=Int32(0))
    var column_major = (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and r > 1 and c > 1
    if column_major:
        member_convert(at, kind, r, Int(held.codes.unsafe_ptr()), MEMBER_I32, c, r, True)
    else:
        member_convert(at, kind, c, Int(held.codes.unsafe_ptr()), MEMBER_I32, r, c, False)
    held.ptrs[_SEQ_FA_YVAL] = Int(held.codes.unsafe_ptr())
    held.dtypes[_SEQ_FA_YVAL] = Int64(MEMBER_I32)


def _weights_of_steps(mut call: MemberCall, rows: Int, per: Int, lengths: List[Float32], caller: String,
                      mut held: List[Float32]) raises -> Int:
    """W-SEQ-SCORE: a per-step score's weights, n T float32 words in `held` (or the caller's own): with `lengths` each step's
    validity times the sample weight (n or n T words), as the door's `xseq_rnn_sequence_score` over
    `xseq_run_step_weights`, so that a padded step counts nothing; without, `_step_weights`. 0: no weight at all. `caller`:
    the score's name in a refusal of the weights (`_score_weights`). Once per such score."""
    if len(lengths) == 0:
        return _step_weights(call, rows, per, caller, held) if call.weights.given() else 0
    var sw = 0
    var sw_steps = False
    if call.weights.given():
        var count = call.weights.rows * max(call.weights.cols, 1)
        sw_steps = count == rows * per and (call.weights.rows != rows or call.weights.cols != 1)
        if sw_steps:
            sw = _step_weights(call, rows, per, caller, held)
        else:
            sw = _score_weights(call, rows, caller, held)
    var stepped = sequence_step_weights(rows, per, lengths, sw, sw_steps)
    swap(held, stepped)  # the step weights are read from here on; the admitted words leave with `stepped`
    return Int(held.unsafe_ptr())


def _step_weights(mut call: MemberCall, rows: Int, per: Int, caller: String, mut held: List[Float32]) raises -> Int:
    """A per-step score's sample_weight (lane mlpseq WIRING 2; Python's `xseq_rnn_sequence_score` over
    `xseq_run_step_weights` without lengths: every step valid): n T words (one per step, a vector or dense n x T rows)
    admitted as given, or n words (one per sequence) admitted by the score's rule (`_score_weights`), then each repeated
    over its sequence's `per` steps into `held` (row tasks across the host's cores). Returns the n T float32 words'
    address. Once per score."""
    var w = call.weights
    var count = w.rows * max(w.cols, 1)
    if count == rows * per and (w.rows != rows or w.cols != 1):
        # an (n, T) weight matrix column-major (R, Julia, MATLAB) or float64 is laid out ONCE as float32 rows
        # (`member_host_cast`; a float32 row-major one is read in place, as before), then read as n T words: was refused
        # when column-major, so a per-step weight from those languages could not be scored
        var laid = member_host_cast(w, False, held)
        if laid.stride != laid.cols or laid.offset != 0:
            raise Error("ValueError: sample_weight must have shape (n_samples,) or (n_samples, n_timesteps)")
        call.weights = MemberMatrix(laid.data, rows * per, 1, laid.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1))
        return _score_weights(call, rows * per, caller, held)
    var first = _score_weights(call, rows, caller, held)
    var steps = List[Float32](unsafe_uninit_length=rows * per)
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=first)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(steps.unsafe_ptr()))
    var tasks = (rows + 4095) // 4096

    def task(worker: Int) {imm src, imm dst, imm rows, imm per}:
        for r in range(worker * 4096, min((worker + 1) * 4096, rows)):
            for t in range(per):
                dst[unsafe_offset=r * per + t] = src[unsafe_offset=r]

    # the split's work for the grain rule (core/host_parallel.mojo `host_split_threads`): one float32 store per step
    # weight, rows * per scalar element operations in all; below twice the grain the tasks run on the calling thread.
    # Each word is written once, by the task that owns its row, so the thread count moves no bit
    host_parallelize(task, tasks, rows * per)
    swap(held, steps)  # the expanded words are read from here on; the admitted cast (if any) leaves with `steps`
    return Int(held.unsafe_ptr())


def _out_open(dst: MemberMatrix, labels: Bool, said: Int, floats: Bool = False) raises -> _Out:
    """The member's view of the caller's `dst` (module note). `labels`: the member writes class codes the door
    decodes into the caller's labels. `said`: the member's own dtype of this output (`_member_said`, asked only for
    a wide request; MEMBER_DTYPE_UNSAID otherwise: float32 / int32). A float32 / int32 row-major dst (and a
    column-major one of one row or one column) of a call without labels is the member's own view: two compares, no
    buffer, no copy; so is a float64 / int64 one of a member that said that dtype. `floats`: the estimator was asked
    this integer dtype (an encoder's `dtype`): the member writes float32, every code of it whole, converted once."""
    # `sink`, never `out`: `out` is an argument convention (AGENTS.md part 6; lane AUDIT-ADMIT renamed it here)
    var sink = _Out(dst)
    var dtype = dst.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    sink.caller.dtype = dtype
    sink.member.dtype = dtype
    if not dst.given():
        return sink^
    var column_major = (dst.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and dst.rows > 1 and dst.cols > 1
    var native = dtype
    if labels:
        # the member's class codes: int64 from a member that says so (LogisticRegression), else int32
        native = MEMBER_I64 if said == MEMBER_I64 else MEMBER_I32
    elif floats and (dtype == MEMBER_I32 or dtype == MEMBER_I64):
        native = MEMBER_F32
        sink.whole = True
    elif dtype == MEMBER_F64 or dtype == MEMBER_I64:
        # the member's own dtype when it said one the caller's dtype holds exactly (it refuses any other): the
        # caller's dst itself when they agree, else the held buffer of that dtype, converted once (an int32 / int64
        # code column widened into a float64 dst; int32 into int64). Unsaid, or a float an int64 dst would truncate:
        # float32 / int32, as before (the member then takes it or refuses in its own words).
        var exact = said == MEMBER_I32 or said == MEMBER_I64 or (dtype == MEMBER_F64 and said == MEMBER_F32)
        if said == dtype and not column_major:
            return sink^  # the member writes the caller's float64 / int64 dst itself
        if said == dtype or exact:
            native = said
        else:
            native = MEMBER_F32 if dtype == MEMBER_F64 else MEMBER_I32
    elif not column_major:
        return sink^  # the member writes the caller's dst itself (every caller before ABI 6)
    if dtype != MEMBER_F32 and dtype != MEMBER_F64 and dtype != MEMBER_I32 and dtype != MEMBER_I64 and not (
            labels and member_present_keeps_label_dtype(dtype)):
        # (lane doors-data D1: class labels are also written in the label dtype of the fit's y, bool .. float16, by
        # the one decode `_out_close` runs; one more Bool test only for a dtype that was refused here before)
        raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32 or int64, not dtype "
            + String(dtype))
    if dst.stride != dst.cols or dst.offset != 0:
        raise Error("ValueError: mojolearn core: an output the core converts (its dtype or layout) is dense")
    sink.convert = True
    sink.labels = labels
    sink.column_major = column_major
    var width = 2 if native == MEMBER_F64 or native == MEMBER_I64 else 1  # 4-byte words an element
    sink.held = List[UInt32](unsafe_uninit_length=dst.rows * dst.cols * width)  # the member writes every element
    sink.member = MemberMatrix(Int(sink.held.unsafe_ptr()), dst.rows, dst.cols, native)
    return sink^


def _out_close(sink: _Out, labels: List[MemberLabels]) raises:
    """Write what the member wrote into the caller's dst (once, over row tasks): widened, transposed to
    column-major, or (labels) decoded to the classes."""
    if not sink.convert:
        return
    var src = Int(sink.held.unsafe_ptr())
    var dst = sink.caller.data
    var rows = sink.caller.rows
    var cols = sink.caller.cols
    var dtype = sink.caller.dtype
    if sink.labels:
        if len(labels) > 1 and len(labels) == cols:
            # a MultiOutputClassifier's predict (audit-p3-e0b F2): column j decoded with output j's labels
            member_labels_decode_columns(labels, src, dst, dtype, rows, cols, sink.column_major, sink.member.dtype)
        else:
            member_labels_decode_rows(labels[0], src, dst, dtype, rows, cols, sink.column_major, sink.member.dtype)
    else:
        if sink.whole and not host_all_finite_f32_strided(src, cols * 4, 4, rows, cols):
            # scikit-learn's OrdinalEncoder refusal (a missing or unknown value encoded as NaN has no integer)
            raise Error("ValueError: There are missing values in features. For OrdinalEncoder to encode missing values "
                + "with an integer dtype, set encoded_missing_value to a non-nan value, or set dtype to a float dtype")
        # published: a float NaN is written as its format's one word in this copy (core/nan_canon.mojo)
        member_convert_published(src, sink.member.dtype, cols, dst, dtype, rows, cols, sink.column_major)
    _ = len(sink.held)  # read through `src` above


def member_publish_view(view: MemberMatrix):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over an output view a member wrote ITSELF into the caller's host
    memory (no conversion copy to fold it into): every NaN word of a float view becomes its format's one word, so a
    NaN a host kernel computed (x86-64 0xFFC00000, arm64 0x7FC00000), one the GPU wrote (NVIDIA 0x7FFFFFFF, AMD the
    operand's word) and a caller's NaN carried through arithmetic leave as the same bits on every column. An integer,
    bool or label view pays one dtype compare; a device-resident hand-off view (a carrier's step between two device
    steps, never the caller's memory) is not read; `fast` compiles nothing. Cost: one read of the view's words over
    the host's cores right after the member wrote them, a store only where a NaN is."""
    comptime if NAN_CANON_ON:
        if view.given() and view.home == MEMBER_HOME_HOST and nan_canon_dtype(view.dtype):
            _ = nan_canon_rows(view.data + view.offset * view.stride * view.element_bytes(), view.dtype, view.rows,
                               view.cols, view.stride)


def member_publish_dst_block(call: MemberCall):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over the caller's DST BLOCK (`call.dsts` / `dst_ranks` / `dst_shapes`
    / `dst_dtypes`, mojolearn_member_call_named's n_dst buffers as the C caller gave them) after an ADMIT method wrote
    them itself: a session's tensor reads, a Program's outputs, an optimizer's or a stream's arrays, a decode state's
    words (lane w451a-audit: `member_publish_view` covers `call.dst` and the second output only, so these left with
    the vendor's NaN word). Each dense host float dst (dtype word: its dtype, row- or column-major) passed once over
    the host's cores; a NULL dst (an output not written), a descriptor (MEMBER_LAYOUT_DEVICE: a caller's device array,
    published by its writer, autograd/program_device_execution.mojo; strided or sparse) and every non-float dst pay one
    compare and are never read. `fast` compiles nothing. Cost: one read of each float output, the words just written."""
    comptime if NAN_CANON_ON:
        if call.dsts == 0 or call.dst_count <= 0 or call.dst_dtypes == 0 or call.dst_ranks == 0:
            return
        var ptrs = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.dsts)
        var dtypes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst_dtypes)
        var ranks = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst_ranks)
        for k in range(call.dst_count):  # small-loop(the call's dsts: a handful)
            var word = Int(dtypes[unsafe_offset=k])
            var at = ptrs[unsafe_offset=k]
            if at == 0 or (word & ~(255 | MEMBER_LAYOUT_COLUMN_MAJOR)) != 0 or not nan_canon_dtype(word):
                continue
            var rank = Int(ranks[unsafe_offset=k])
            var count = 1
            if rank > 0:
                if call.dst_shapes == 0:
                    continue
                var shape_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.dst_shapes)[unsafe_offset=k]
                if shape_at == 0:
                    continue
                var extents = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
                for a in range(min(rank, 8)):  # small-loop(the dst's extents: at most 8)
                    count *= max(Int(extents[unsafe_offset=a]), 0)
            _ = nan_canon_words(at, word, count)


# ---- fit


def _labelled(record: MemberSchemaRecord) -> Bool:
    """A CLASSIFIER state fitted on numeric labels: its classes are `record.labels[0]` (lane CAPI-STATE: read in
    the owner's record, no lookup; was a locked scan of a process-wide store and a copy of the classes). A state of
    any other kind pays one bit test."""
    return (record.mask & MEMBER_CAN_CLASSIFIER) != 0 and len(record.labels) > 0


def _fit_method(e: SchemaEstimator, name: String) raises -> Int:
    """The index of `e`'s method `name`: "fit" (whose keywords every fit form takes: fit_predict and fit_transform
    pass theirs to fit, as scikit-learn's **fit_params) or "partial_fit"."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit given keywords)
        if e.methods[i].name == name:
            return i
    raise Error("ValueError: mojolearn core: " + e.name + " has no " + name + " method in the schema")


def _fit_keyword_method(e: SchemaEstimator, partial: Bool, fit_output: Int) raises -> Int:
    """The method whose keywords a fit reads: partial_fit's; else the FIT method of this fit_output when it declares
    keywords of its own (a forecaster's forecast(y, h), lane P3-M-FCST SN1; LDA's fit_transform(normalize=), lane
    P3-M-XDEC G2: one text serves both), else fit's (fit_predict and fit_transform pass theirs to fit, as
    scikit-learn's **fit_params). Once per fit given keywords."""
    var fm = _fit_keyword_method_at(e, partial, fit_output)
    if fm < 0:
        raise Error("ValueError: mojolearn core: " + e.name + " has no " + ("partial_fit" if partial else "fit")
            + " method in the schema")
    return fm


def _fit_keyword_method_at(e: SchemaEstimator, partial: Bool, fit_output: Int) -> Int:
    """`_fit_keyword_method`'s choice, -1 when the schema has no such method (lane w6-core: the no-keyword missing
    check asks it without a refusal; was inline in `_fit_keyword_method`). Once per fit."""
    if partial:
        # the PARTIAL_FIT-op method, whatever its name (lane P3-N-AUTOARIMA SHARED NEED A: AutoARIMA.search is that
        # operation; scikit-learn's partial_fit otherwise)
        for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per partial fit)
            if e.methods[i].op == MEMBER_OP_PARTIAL_FIT:
                return i
        return -1
    if fit_output != 0:
        # fit_predict's own keyword view when it declares keywords (Pelt.fit_predict's pen: audit-p3-n-sigspec X3)
        for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit)
            ref m = e.methods[i]
            if m.op == MEMBER_OP_FIT and m.fit_output == fit_output and len(m.params) > 0:
                return i
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit)
        if e.methods[i].name == "fit":
            return i
    return -1


def _fit_keywords_parted(m: SchemaMethod, fit_keys: List[String], fit_values: List[SchemaValue],
                         mut own_keys: List[String], mut own_values: List[SchemaValue], mut handed_keys: List[String],
                         mut handed_values: List[SchemaValue]):
    """The keywords of a fit that the fit method `m` declares into `own_keys` / `own_values`, every other, one it hands to a
    fit below it, into `handed_keys` / `handed_values`. A few names, once per such fit given keywords."""
    for k in range(len(fit_keys)):  # small-loop(the fit's keywords)
        var own = False
        for j in range(len(m.params)):  # small-loop(the method's own keyword params: one)
            if m.params[j].name == fit_keys[k]:
                own = True
        if own:
            own_keys.append(fit_keys[k].copy())
            own_values.append(fit_values[k].copy())
        else:
            handed_keys.append(fit_keys[k].copy())
            handed_values.append(fit_values[k].copy())


def _forwarded_fit_words(e: SchemaEstimator, fm: Int, record: MemberSchemaRecord, fit_keys: List[String],
                         fit_values: List[SchemaValue], mut own_keys: List[String],
                         mut own_values: List[SchemaValue]) raises -> List[Float64]:
    """Lane wiring-core (parity-main G01 W1; SchemaMethod.fit_keywords_of): RFE.fit(**fit_params). The keywords fit
    method `fm` declares go to `own_keys` / `own_values`; every other is the NESTED estimator's fit keyword (the param
    `fit_keywords_of` names, made by name): read by that estimator's fit view, so an unknown one is refused in its
    words ("TypeError: <Estimator>.fit() got an unexpected keyword argument '<k>'", origin/main's
    providers/python/member_rfe_boundary_door.mojo:557-560), checked at its fit stage and packed into its option words,
    which the META FIT hands to every round's fit and the final fit. Once per such fit given keywords."""
    ref m = e.methods[fm]
    var fwd_keys = List[String]()
    var fwd_values = List[SchemaValue]()
    _fit_keywords_parted(m, fit_keys, fit_values, own_keys, own_values, fwd_keys, fwd_values)
    if len(fwd_keys) == 0:
        return List[Float64]()
    ref pname = e.params[m.fit_keywords_of].name
    var nested_index = -1
    for i in range(len(record.keys)):  # small-loop(the construction's named values)
        if record.keys[i] == pname and len(record.values[i].nested) > 0:
            nested_index = record.values[i].nested[0].index
    if nested_index < 0:
        raise Error("TypeError: " + e.name + ".fit() got an unexpected keyword argument '" + fwd_keys[0] + "'")
    return _nested_fit_words(nested_index, fwd_keys, fwd_values)


def _nested_fit_words(index: Int, keys: List[String], values: List[SchemaValue]) raises -> List[Float64]:
    """The fit keywords `keys` of a nested estimator of schema `index`, read by its own fit's view, as its option words."""
    ref ne = schema_estimator_ref(index)[]
    var view = schema_method_view_ref(index, _fit_keyword_method(ne, False, 0))
    var readv = schema_given(view[], keys, values)  # an unknown keyword: the nested estimator's words
    schema_check_missing(view[], readv)
    schema_check_given(view[], readv, SCHEMA_STAGE_FIT, True, SchemaAt())
    var packed = schema_words_read(view[], readv, True)
    var words = List[Float64]()
    swap(words, packed.words)
    return words^


def _step_fit_words(record: MemberSchemaRecord, keys: List[String], values: List[SchemaValue],
                    n: Int, mut given: MetaStepWeights) raises -> List[Float64]:
    """The keywords of a fit of the Pipeline `record` over `n` rows as the option words its member reads first
    (core/member_fit_keyword.mojo; core/meta_words.mojo `meta_steps_words`): a step's values are packed together, by its
    own fit's view. Empty where no step is told anything. `given` (the caller's, empty): what the words are of; they name
    its row weights, its group ids and the words of the arrays its steps' fits declare where it keeps them
    (core/meta_words.mojo THE WORDS OF ONE KEYWORD), so the caller keeps it until the fit has returned. Once per fit of a
    Pipeline given keywords."""
    var others = List[StepKeyword]()
    member_pipe_value_words(record, keys, values, n, given, others)
    var packed = List[Bool](length=len(others), fill=False)
    for i in range(len(others)):  # small-loop(the steps' values)
        if packed[i]:
            continue
        var own_keys = List[String]()
        var own_values = List[SchemaValue]()
        for j in range(i, len(others)):  # small-loop(those of the same step)
            # (a selector's own keyword and one it hands to its estimator are read by two fits' views)
            if not same_ints(others[i].path, others[j].path) or others[i].selector != others[j].selector:
                continue
            packed[j] = True
            own_keys.append(others[j].key.copy())
            own_values.append(others[j].value.copy())
        var words = _nested_fit_words(others[i].index, own_keys, own_values)
        if len(words) > 0 and others[i].selector >= 0:
            # those of the estimator a selector fits, as its own fit is handed them (`_forwarded_fit_words`): after the
            # option words it reads itself, their count and they
            var wide = List[Float64](length=others[i].selector, fill=0.0)
            wide.append(Float64(len(words)))
            wide.extend(words^)
            words = wide^
        if len(words) > 0:
            given.give(others[i].path.copy(), STEP_TAKES_OPTIONS, words^)
    return meta_steps_words(given) if given.count() > 0 else List[Float64]()


struct HeldOutCodes(Movable, Defaultable):
    """The codes of a fit's held-out labels, or the numbers they are where the fit's y is numbers, which its call and its
    option words name: alive past the member's FIT."""
    var own: List[Int32]
    var steps: List[List[Int32]]
    var numbers: List[List[Float32]]

    def __init__(out self):
        self.own = List[Int32]()
        self.steps = List[List[Int32]]()
        self.numbers = List[List[Float32]]()


def _held_out_words(mut call: MemberCall, mut words: List[Float64]) raises -> Bool:
    """The option words that tell a Pipeline or a search its steps' keywords (core/member_fit_arrays.mojo) taken out of the
    call as the last of `words`, where the held-out sets among them are written over; False: it was told none."""
    if (call.flags & MEMBER_FIT_OPTIONS) == 0 or call.param_count <= 0:
        return False
    words.extend(member_label_words_read(MemberMatrix(call.params, call.param_count, 1, MEMBER_F64)))
    call.flags &= ~MEMBER_FIT_OPTIONS
    call.params = 0
    call.param_count = 0
    return True


def member_held_out_codes(labels: MemberLabels, mut call: MemberCall, est: String, mut words: List[Float64],
                          mut held: HeldOutCodes, unlabelled: Bool = False) raises:
    """A classifier's held-out labels as codes of THIS fit's classes `labels`: the call's (`_eval_label_codes`), and, of a
    Pipeline or a search told of its steps' keywords in option words (core/member_fit_arrays.mojo), the further steps' own
    (`_step_label_codes`): those words are then the last of `words`, and the call names them no longer. The door runs it
    after its one encoding of y, and core/member_state_ops.mojo where a fit-time admission encoded y. `unlabelled`: y's
    rows of the label -1 have the code -1 (core/meta_words.mojo `MetaAdmitFit`), and so do held-out ones. Once per fit given
    held-out labels."""
    _eval_label_codes(labels, call.eval_y, est, held.own, unlabelled)
    if _held_out_words(call, words):
        _step_label_codes(labels, words, est, held.steps, unlabelled)


def member_held_out_numbers(mut call: MemberCall, mut words: List[Float64], mut held: HeldOutCodes) raises:
    """The held-out labels of the classifier steps of a fit whose y is numbers (a Pipeline that ends in no classifier, or a
    search of one), cast to float32 as that y is (`member_host_cast`): the Pipeline codes both by one table, the classes of
    the rows it is fitted on (ensemble/meta_pipeline_run.mojo `pipe_held_out`), so each fold of a search by its own.
    scikit-learn 1.9.1 pipeline.py hands a step the keywords that name it, whatever the last step is (audit w1087a: labels
    of int32 were read as codes, any other refused). Labels given as texts stay so, and are refused there. The further
    steps' as `member_held_out_codes` writes them. Once per fit given held-out labels."""
    _held_out_number(call.eval_y, held.numbers)
    if not _held_out_words(call, words):
        return
    var wide = meta_steps_wide(words)
    for w in range(len(wide)):  # small-loop(the further steps given a set: none for most fits)
        if words[wide[w] + VIEWS_LABELS] == 0.0:
            continue
        var views = MemberFitViews(words, wide[w])
        _held_out_number(views.eval_y, held.numbers)
        var told = views.words(False)
        for k in range(VIEWS_WORDS):  # small-loop(the views' words)
            words[wide[w] + k] = told[k]


def _held_out_number(mut y: MemberMatrix, mut held: List[List[Float32]]) raises:
    """One held-out y of `member_held_out_numbers`: a float32 one stays where it is, a cast one is kept in `held`."""
    if (y.dtype & 255) == MEMBER_LABELS_TEXT:
        return
    var words = List[Float32]()
    y = member_host_cast(y, True, words, True)
    held.append(words^)  # (their buffer does not move with the list that holds it)


def _step_label_codes(labels: MemberLabels, mut words: List[Float64], est: String, mut held: List[List[Int32]],
                      unlabelled: Bool) raises:
    """The held-out labels of each further step of a Pipeline given a set of its own (lane w1087: told in `words`,
    core/member_fit_handed.mojo `MemberFitViews.words`), coded as the call's are (`_eval_label_codes`), and the words made
    the codes'. Once per fit given held-out labels by name: a scan of its steps' keywords."""
    var wide = meta_steps_wide(words)
    for w in range(len(wide)):  # small-loop(the further steps given a set: none for most fits)
        if words[wide[w] + VIEWS_LABELS] == 0.0:
            continue
        var views = MemberFitViews(words, wide[w])
        var codes = List[Int32]()
        _eval_label_codes(labels, views.eval_y, est, codes, unlabelled)
        var told = views.words(False)
        for k in range(VIEWS_WORDS):  # small-loop(the views' words)
            words[wide[w] + k] = told[k]
        held.append(codes^)  # the codes' buffer does not move with the list that holds it


def _eval_label_codes(labels: MemberLabels, mut y: MemberMatrix, est: String, mut held: List[Int32],
                      unlabelled: Bool) raises:
    """W4 (lane parity-classic2): a boosting classifier's RAW held-out labels (`y`, the call's `eval_y`, as given) coded
    against THIS fit's classes `labels` (the one encode of y the fit just made), into int32 codes in `held`, which
    `y` then views (the caller keeps `held` alive past FIT): the form the member reads a classifier's
    held-out codes in, as the fit's own (gbdt/gbdt_member.mojo `_fit_body`). The door's words (bindings/
    trees_public_gbdt_fit_door.mojo `_adapter_eval`): labels of another kind (`_label_kind`) or a label outside the
    training classes refuse with "eval_set contains labels outside the training vocabulary". Once per fit given
    eval_set: one binary search per eval label (member_labels_codes), one test per code. Lane w726: they were handed
    as float32, which the member refuses, so no classifier took a held-out set. `unlabelled` (audit w1087a): the label -1
    is y's mark of a row without a label, whose code -1 it has here too: a second search, for such a fit alone."""
    # (lane care-spine: the refusal's text is a literal at its raises; it was a String built before any check)
    if labels.is_text() != ((y.dtype & 255) == MEMBER_LABELS_TEXT):
        raise Error("eval_set contains labels outside the training vocabulary")
    member_labels_codes(labels, y, est, held)
    var marks = List[Int32]()  # 0 for the label -1, where that is no class
    if unlabelled:
        var mark: List[UInt64] = [bitcast[DType.uint64](Int64(-1))]
        member_labels_codes(MemberLabels(MEMBER_I64, mark^), y, est, marks)
    for i in range(len(held)):  # native input marshaling: the eval labels' codes, once per fit given eval_set
        if held[i] < 0 and (not unlabelled or marks[i] != 0):
            raise Error("eval_set contains labels outside the training vocabulary")
    y = MemberMatrix(Int(held.unsafe_ptr()), len(held), 1, MEMBER_I32)


def _forget_mark(record: MemberSchemaRecord, mut kept: MemberFitKept):
    """Decision (p): from here a refusal of this refit leaves the state unfitted (`keep_fit` forgets the record's fit
    and keeps scikit-learn's NotFittedError as its call refusal); the member's FIT returning unmarks it. Once per refit
    of such a class only (the NotFittedError text built here, never on another fit)."""
    kept.cleared = True
    kept.cleared_text = _not_fitted_words(record.name)


def _not_fitted_words(name: String) -> String:
    """scikit-learn's NotFittedError words for class `name` (one text for the forgotten refit and the call that carries
    nothing on an unfitted state). Built on the refusal path only."""
    return ("NotFittedError: This " + name + " instance is not fitted yet. Call 'fit' with appropriate arguments "
        + "before using this estimator.")


def _method_name_of(record: MemberSchemaRecord, operation: Int, query: Int) raises -> String:
    # lane AUDIT-W2-CORE: `raises` (schema_estimator_ref raises; W2-CORE's non-raising def did not compile)
    """The name of the state's method of (operation, query) ("" when not made by name or not found): the `{method}` of a
    kept call-stage refusal (audit-p3-n-seqss SN3 (b): "KalmanFilter.filter: ..."). The refusal path only."""
    if not record.named():
        return String("")
    ref e = schema_estimator_ref(record.index)[]
    var m = _call_method(e, operation, query)
    return e.methods[m].name.copy() if m >= 0 else String("")


def _nested_stage(record: MemberSchemaRecord, stage: Int, at: SchemaAt) raises:
    """THE NESTED FIT-STAGE CHECKS (lane RECONCILE; E0 SHARED NEED 2): each nested estimator of a META checked at
    `stage` of the META's fit, right after the META's own check of that stage, against the META's data (`at`), in
    the nested estimator's own words. A state with no nested estimator pays one length test; a nested estimator
    whose params use no fit stage builds nothing. Once per stage per fit (never per row)."""
    for n in range(len(record.nested_index)):  # small-loop(the nested estimators of one META: a handful)
        if (record.nested_stages[n] & (1 << stage)) == 0:
            continue
        # read in place (lane LOOP-SPINE: was a whole build of the nested estimator per stage per fit)
        var nested_e = schema_estimator_ref(record.nested_index[n])
        schema_check_at(nested_e[], record.nested_keys[n], record.nested_values[n], stage, True, at)


def _meta_nonfinite_refuse(error: Error, record: MemberSchemaRecord) raises:
    """A META fit's NESTED FINITE PROOF refusal (core/admitted_refusals.mojo `META_NONFINITE`: the nested member's
    index and "X" / "y") in scikit-learn's words in THAT nested estimator's name, as the standalone estimator's fit
    refuses it (`member_value_error_finite`, the one text); the META's own name for a nested estimator not made by name.
    Returns for any other error (the caller re-raises it). Failure path only."""
    var found = meta_nonfinite_member(String(error))
    if found[0] < 0:
        return
    var est = record.name.copy()
    if found[0] < len(record.nested_index) and record.nested_index[found[0]] >= 0:
        est = schema_estimator_ref(record.nested_index[found[0]])[].name.copy()
    raise Error(member_value_error_finite(est, found[1]))


def _stage_checks(record: MemberSchemaRecord, e: SchemaEstimator, named_read: SchemaGiven, fit_e: SchemaEstimator,
                  fit_read: SchemaGiven, keywords: Bool, stage: Int, at: SchemaAt) raises:
    """ONE FIT STAGE'S PARAMETER CHECKS (lane audit-wire: the one body of `_fit_steps` and `member_host_fit_checks`):
    the constructor's named values (a state made by name), then the fit keywords' (`keywords`), then a META's nested
    estimators, each against what the stage knows of the data (`at`). Once per stage per fit."""
    if record.index >= 0:
        schema_check_given(e, named_read, stage, True, at)
    if keywords:
        schema_check_given(fit_e, fit_read, stage, True, at)
    _nested_stage(record, stage, at)


def _pending_fit_refuse(record: MemberSchemaRecord, operation: Int, fit_output: Int) raises:
    """A fit method the C path does not serve yet (spec C27), told apart by its fit_output (a partial_fit by its
    operation), refused in its words before anything is read. One length test for every other state."""
    var partial = operation == MEMBER_OP_PARTIAL_FIT
    for k in range(len(record.pending_ops)):  # small-loop(the pending methods of one estimator)
        if record.pending_ops[k] == operation and (partial or record.pending_queries[k] == fit_output):
            raise Error(record.pending_texts[k])


def member_host_pending_fit_refuse(record: MemberSchemaRecord, fit_output: Int) raises:
    """`_pending_fit_refuse` of a FIT of `fit_output` for a caller that sizes the fit's output before the fit (lane
    fix-csmoke: capi/mojolearn_core_capi.mojo `_fit_output_result`; LocalOutlierFactor(novelty=True).fit_predict is
    refused in Python's AttributeError words before any sizing). One length test for every other state."""
    _pending_fit_refuse(record, MEMBER_OP_FIT, fit_output)


def member_host_pending_refuse(record: MemberSchemaRecord, operation: Int, query: Int) raises:
    """`_pending_refuse` for a caller that SIZES a method's output before the call (w2-core-b, w2-adapters-b item 9:
    capi mojolearn_member_output_form, which every adapter but C asks first): VotingClassifier(voting='hard')
    .predict_proba and SVC(probability=False).predict_log_proba answered the member's "a ... member has no
    predict_proba" from the sizing, never the method's available_when words the call gives. One length test for a
    state with no pending method."""
    _pending_refuse(record, operation, query)


def member_host_unfitted_first(record: MemberSchemaRecord, operation: Int, query: Int) raises:
    """THE FITTED CHECK FIRST (lane w14-core item 4): a non-fit call of a method that reads X, asked with NOTHING (no X,
    no y, no keyword) on a state of a class with a fit that holds none, is scikit-learn's NotFittedError
    (`check_is_fitted` runs before the input is read), so an adapter that cannot read the caller's X asks the call's
    form once with nothing and raises these words, never a second call of its own (was python_capi `_apply`'s second
    `_apply`). Asked by mojolearn_member_call_form only for a call that carries nothing; a few compares, refusal path
    and nothing-given asks only. A state with no fit (a splitter, a copula) and an X-less method (sample, a forecast)
    are their members' to answer. Lane w15-audit (item 1): a class that needs no fit (scikit-learn's requires_fit False,
    SchemaEstimator.requires_fit: SparseCoder, AdditiveChi2Sampler) is its member's to answer too (the empty input's
    words, as before this check); one table read on this refusal-only path. The C root asks it for a state of this
    library and for a forwarded CPU state alike (the entry's record, the same layout in both libraries)."""
    if (record.fitted or not record.named() or len(record.fit_inputs) == 0 or operation == MEMBER_OP_FIT
            or operation == MEMBER_OP_PARTIAL_FIT or record.no_x(operation, query)):
        return
    if not schema_estimator_ref(record.index)[].requires_fit:
        return
    raise Error(_not_fitted_words(record.name))


def member_host_fit_checks(record: MemberSchemaRecord, operation: Int) raises:
    """THE FIT'S PARAMETER CHECKS ONLY (lane audit-wire, for lane audit-par's item 12: a series fit split over devices,
    parallel/parallel_devices_shard.mojo `devices_fit_es_split`, runs each range's member FIT itself): what the plain fit of
    an X-less, y-less call (`_fit_steps`, the forecaster's own data) checks of the parameters before the member's FIT,
    in its order and words: the pending refusal, then the FIT, FIT_X, FIT_XY and FIT_DATA stages of the named values
    and the nested estimators (`_stage_checks`, the plain fit's own body). No data read, no admission, no member call.
    Once per such fit, on the caller's state."""
    _pending_fit_refuse(record, operation, 0)
    if record.index < 0:
        return
    ref e = schema_estimator_ref(record.index)[]
    var named_read = schema_given(e, record.keys, record.values)
    var no_keywords = SchemaGiven()
    var at = SchemaAt()
    at.input_y = False
    at.partial = operation == MEMBER_OP_PARTIAL_FIT
    at.n_samples = 0
    at.n_features = 0
    var stages: List[Int] = [SCHEMA_STAGE_FIT, SCHEMA_STAGE_FIT_X, SCHEMA_STAGE_FIT_XY, SCHEMA_STAGE_FIT_DATA]
    for s in range(len(stages)):  # small-loop(the four fit stages)
        _stage_checks(record, e, named_read, e, no_keywords, False, stages[s], at)


def _cw_key_is(value: SchemaValue, key: Int, table: MemberLabels, c: Int, coded: Bool) raises -> Bool:
    """Python's dict lookup `class_weight[cls]`: key `key` of the DICT `value` equals class c (a numeric key: 1 ==
    1.0; a text key of text classes: the same str). `coded`: the fit's classes are codes 0 .. k-1. Lane
    w64-r-classweight (wave54 C1): a TEXT key of NUMERIC classes (codes or a numeric table) names the class whose number
    it spells (core/class_weight_plan.mojo `class_weight_text_key`: "3" names 3 and 3.0, exactly for an int64 class),
    since an R named list carries a numeric label only as text; a text spelling no number names none
    (was: a text key never named a numeric class, so R's class_weight = list("0" = 1) was refused in every fit).
    Lane w80-r-adapter (FOLLOWUPS w64a-keys-runner): only a dict of the language's NAMES does that (an R named list,
    marked SCHEMA_DICT_NAMES at the boundary: core/member_schema.mojo `_tree_dict`); a text key the caller chose (a
    Python str, a Julia String) names no numeric class, as scikit-learn's lookup: {'0': 2} on int labels 0 / 1 is its
    absent-key refusal again (w64 had matched it). One compare per (key, class) pair, before the key's parse."""
    var k: Float64
    if len(value.keys) > 0:
        if not coded and table.is_text():
            var one = table.text_item(c)
            _ = one.pop()  # its NUL
            var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(one.unsafe_ptr())),
                            length=len(one))
            var text = String(from_utf8=span)
            _ = len(one)  # read through the span above
            return value.keys[key] == text
        if value.integer != SCHEMA_DICT_NAMES:
            return False  # a str key never equals a number (scikit-learn), unless it is one of R's names
        var spelled = Int64(0)
        var is_whole = False
        var ok = False
        k = class_weight_text_key(value.keys[key], spelled, is_whole, ok)
        if not ok:
            return False
        if is_whole:
            # audit w64a-keys-runner: a whole key compares as the integer it spells, never as its rounded double
            # ("9007199254740993" named the code / float class 2^53 through Float64(whole) == 2^53)
            if coded:
                return spelled == Int64(c)
            if table.dtype == MEMBER_I64:
                return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table.address())[unsafe_offset=c] == spelled
            var f = spelled.cast[DType.float64]()
            if not (f >= -9223372036854775808.0 and f < 9223372036854775808.0) or f.cast[DType.int64]() != spelled:
                return False  # the integer is no double exactly: no float class equals it
            return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=table.address())[unsafe_offset=c] == f
    else:
        k = value.numbers[key]
    if coded:
        return k == Float64(c)
    if table.is_text():
        return False
    if table.dtype == MEMBER_I64:
        var whole = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table.address())[unsafe_offset=c]
        return k == k and k > -9007199254740992.0 and k < 9007199254740992.0 and k == Float64(Int(whole))
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=table.address())[unsafe_offset=c] == k


def _cw_class_repr(table: MemberLabels, c: Int, coded: Bool) raises -> String:
    """Class c as scikit-learn's absent-key words print it (`np.array(unweighted).tolist()`): an int, a float's repr,
    or a str's repr. Refusal path only."""
    if coded:
        return String(c)
    if table.is_text():
        var one = table.text_item(c)
        _ = one.pop()
        var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(one.unsafe_ptr())),
                        length=len(one))
        var text = String(from_utf8=span)
        _ = len(one)
        return schema_repr_text(text)
    if table.dtype == MEMBER_I64:
        return String(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=table.address())[unsafe_offset=c]))
    var v = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=table.address())[unsafe_offset=c]
    if v == v and v > -9.2e18 and v < 9.2e18 and v == Float64(Int(v)):
        return String(Int(v))  # scikit-learn lists int(c) of an integral class (class_weight.py:105-106)
    return schema_float_repr(v)


def _class_weight_table(e: SchemaEstimator, readv: SchemaGiven, fit_classes: List[MemberLabels], labelled: Bool,
                        count: Int, mut options: List[Float64]) raises:
    """A DICT class_weight packed as a fit option (audit-p3-m-trees SN3; the reader packed MEMBER_CW_DICT at its option
    word): the dict's keys matched to THIS fit's `count` classes (the encoded labels `fit_classes` of a labelled fit,
    else codes 0 .. count-1), as bindings/class_weight_boundary_unpack.mojo:64-100 matches them: a class no key names
    weighs 1.0; a key naming no class is refused only when some class is left unweighted
    (core/class_weight_plan.mojo `class_weight_dict_refused`, scikit-learn's words). Writes after the option word:
    [k, all-one, k weights in class order] (core/forest_member_run.mojo FM_OPTION_CW_TABLE). One pass over the
    estimator's params per fit; the table only for a state given a dict (k compares per key)."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if p.pack != SCHEMA_PACK_FIT_OPTION or j >= len(readv.finals) or readv.finals[j].kind != SCHEMA_VALUE_DICT:
            continue
        var weights = _cw_match(readv.finals[j], fit_classes, labelled, count)
        var all_one = True
        for c in range(count):  # small-loop(the fit's classes)
            all_one = all_one and weights[c] == 1.0
        # the table's writes: core/member_plan_cw.mojo `member_plan_cw_option_table`, the nested fit's same body
        # (core-owed-d: was a second copy here)
        # (lane w652) a tree given monotonic_cst on more than two classes: scikit-learn's refusal before the table
        member_plan_cw_monotonic_refuse(e.family, options, 1, count)
        member_plan_cw_option_table(options, p.index, weights, all_one)
        return


def _class_weight_tables_multi(e: SchemaEstimator, readv: SchemaGiven, fit_classes: List[MemberLabels],
                               labelled: Bool, counts: List[Int], mut options: List[Float64]) raises:
    """A MULTI-OUTPUT fit's class_weight packed as a fit option (lane trees-multi2; scikit-learn
    `compute_sample_weight`): a LIST of dicts (the reader packed MEMBER_CW_DICT_LIST), one dict per output, each
    dict's keys matched to ITS output's classes (`_cw_match`: the output's encoded labels of a labelled fit, else
    codes 0 .. k_o - 1; a class no key names weighs 1.0; scikit-learn's absent-key refusal per output). Writes after
    the option word: [K, all-one, the K weights output after output], K the counts' sum (the forest member reads each
    output's k_o from `call.class_counts`). A single dict refused in scikit-learn's words (a multi-output y takes a
    list of dicts or 'balanced'); 'balanced' needs nothing here (the member computes it per output). One pass over the
    estimator's params per fit; the tables only for a state given a class_weight list."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if p.pack != SCHEMA_PACK_FIT_OPTION or j >= len(readv.finals):
            continue
        ref given = readv.finals[j]
        if given.kind == SCHEMA_VALUE_DICT:
            raise Error("ValueError: For multi-output, class_weight should be a list of dicts, or the string "
                + "'balanced'.")
        if given.kind != _CW_VALUE_TREE or len(given.exact) < 2:
            continue
        var dicts = _cw_tree_dicts(given)
        if len(dicts) != len(counts):
            raise Error("ValueError: For multi-output, number of elements in class_weight should match number of "
                + "outputs.")
        var total = 0
        for o in range(len(counts)):  # small-loop(the outputs)
            total += counts[o]
        # (lane w652) a tree given monotonic_cst on several outputs: scikit-learn's refusal before the tables
        member_plan_cw_monotonic_refuse(e.family, options, len(counts), total)
        var at = p.index + 1
        while len(options) < at + 2 + total:  # small-loop(the tables' option words, once per fit)
            options.append(0.0)
        options[at] = Float64(total)
        var all_one = True
        var w = at + 2
        for o in range(len(counts)):  # small-loop(the outputs: each dict matched to its output's classes)
            var own = List[MemberLabels]()
            if labelled and o < len(fit_classes):
                own.append(fit_classes[o].copy())
            var weights = _cw_match(dicts[o], own, labelled and len(own) > 0, counts[o])
            for c in range(counts[o]):  # small-loop(one output's classes)
                options[w] = weights[c]
                all_one = all_one and weights[c] == 1.0
                w += 1
        options[at + 1] = 1.0 if all_one else 0.0
        return


#: core/member_param_tree.mojo SCHEMA_VALUE_TREE and its container kinds (restated: that module imports this one)
comptime _CW_VALUE_TREE = 16
comptime _CW_TREE_DICT = 22


def _cw_tree_dicts(value: SchemaValue) raises -> List[SchemaValue]:
    """A list-of-dicts TREE value's dicts as DICT values (lane trees-multi2): text keys in `keys` with the weights in
    `numbers`, or numeric keys as n keys then n weights in `numbers` (the DICT kind's two forms; a dict mixing str and
    number keys is refused in words). The reader admitted the shape and the weights (core/member_schema.mojo
    `_cw_dict_list_refused`). Once per fit given such a value."""
    var out = List[SchemaValue]()
    var n_nodes = len(value.exact) // 2
    var dicts = Int(value.exact[0]) >> 8
    var j = 1
    for _ in range(dicts):  # small-loop(the outputs' dicts)
        if j >= n_nodes or (Int(value.exact[2 * j]) & 255) != _CW_TREE_DICT:
            raise Error("ValueError: For multi-output, class_weight should be a list of dicts, or the string "
                + "'balanced'.")
        var entries = Int(value.exact[2 * j]) >> 8
        var names = value.exact[2 * j + 1] == 1  # lane w80-r-adapter: an R named list's dict (SCHEMA_DICT_NAMES)
        j += 1
        var keys = List[String]()
        var nkeys = List[Float64]()
        var weights = List[Float64]()
        for _ in range(entries):  # small-loop(one dict's entries)
            var kk = Int(value.exact[2 * j]) & 255
            var vk = Int(value.exact[2 * (j + 1)]) & 255
            if kk == SCHEMA_VALUE_TEXT:
                keys.append(value.texts[j] if j < len(value.texts) else String(""))
            elif kk == SCHEMA_VALUE_INT:
                nkeys.append(Float64(value.exact[2 * j + 1]))
            else:
                nkeys.append(value.numbers[j] if j < len(value.numbers) else 0.0)
            if vk == SCHEMA_VALUE_INT:
                weights.append(Float64(value.exact[2 * (j + 1) + 1]))
            else:
                weights.append(value.numbers[j + 1] if j + 1 < len(value.numbers) else 0.0)
            j += 2
        if len(keys) > 0 and len(nkeys) > 0:
            raise Error("ValueError: mojolearn: a class_weight dict mixes str and number keys; each output's dict "
                + "keys its output's labels")
        var d = SchemaValue(SCHEMA_VALUE_DICT, List[Float64](), 0, List[String]())
        if len(keys) > 0:
            d.keys = keys^
            d.numbers = weights^
            if names:
                d.integer = SCHEMA_DICT_NAMES
        else:
            for k in range(len(nkeys)):  # small-loop(one dict's keys, then its weights)
                d.numbers.append(nkeys[k])
            for k in range(len(weights)):  # small-loop(one dict's weights)
                d.numbers.append(weights[k])
        out.append(d^)
    return out^


def member_host_cw_codes_spec(value: SchemaValue, labels: MemberLabels, mut names: List[String]) raises -> List[Float64]:
    """A class_weight DICT keyed by the labels `labels` of a fit, re-keyed by its CLASS CODES, in core/member_plan_cw.mojo's
    spec form [keys naming no class, n, (code, weight) x n], matched as `_cw_match` matches them (`_cw_key_is`); `names` the
    classes as scikit-learn prints them (`_cw_class_repr`), and after them a DummyClassifier's constant as it was given, as
    `member_plan_cw_rekey` leaves them. Never refuses: each fit or fold of the nested estimator reads the spec over the
    classes it holds (core/member_plan_cw.mojo, the absent-key rule there). For a search's own candidates, whose admission
    holds the labels themselves. Once per candidate per fit."""
    var table = labels.copy()
    var count = table.count()
    var n = len(value.keys) if len(value.keys) > 0 else len(value.numbers) // 2
    var first = 0 if len(value.keys) > 0 else n
    var pairs = List[Float64]()
    var unknown = 0
    for key in range(n):  # small-loop(the dict's keys, once per fit)
        var found = False
        for c in range(count):  # small-loop(the fit's classes)
            if _cw_key_is(value, key, table, c, False):
                pairs.append(Float64(c))
                pairs.append(value.numbers[first + key])
                found = True
                break
        if not found:
            unknown += 1
    var spec = List[Float64](capacity=2 + len(pairs))
    spec.append(Float64(unknown) if value.integer != DUMMY_CONSTANT_DICT else Float64(-1 - unknown))
    spec.append(Float64(len(pairs) // 2))
    for i in range(len(pairs)):  # small-loop(the matched pairs)
        spec.append(pairs[i])
    names = List[String]()
    for c in range(count):  # small-loop(the fit's classes: their printed form, once per fit)
        names.append(_cw_class_repr(table, c, False))
    if value.integer == DUMMY_CONSTANT_DICT:
        names.append(member_cw_constant_repr(member_plan_cw_spec(value)))
    _ = table.dtype  # read through its address by `_cw_key_is` above
    return spec^


@always_inline
def _cw_class_index(x: Float64) -> Int:
    """A numeric class_weight key as a streamed fit's class index (0 .. 2^24-1, the fits' row bound), else -1: a
    negative, fractional or larger key names no class a source can hold."""
    if x >= 0.0 and x < 16777216.0 and x == Float64(Int(x)):
        return Int(x)
    return -1


def _cw_weights_admitted(value: SchemaValue, first: Int, n: Int) raises:
    """Each of a class_weight dict's `n` weights (from `first` in `numbers`) finite and nonnegative, the door's words
    (core/class_weight_plan.mojo `class_weight_value`, the one text). One compare a key, once per fit given a dict."""
    for key in range(n):  # small-loop(the dict's keys, once per fit)
        var w = value.numbers[first + key] if first + key < len(value.numbers) else 0.0
        if not (w >= 0.0 and w - w == 0.0):  # NaN fails the first, +inf the second
            raise Error("ValueError: class weights must be finite nonnegative real numbers")


def _cw_stream_table(e: SchemaEstimator, readv: SchemaGiven, mut options: List[Float64]) raises:
    """A STREAMED classifier's DICT class_weight (fit(source=): the member counts the source's classes, the core cannot)
    over the class indices 0 .. K-1 its integer keys reach, in the standalone table layout
    (`member_plan_cw_option_table`) with two departures the member reads (sequence/sequence_member.mojo
    `_fit_c_source`): an index no key names holds NaN (a weight is never NaN: admitted here), and the all-one word holds
    the count of keys that index no class (negative, fractional, past 2^24). The member then applies scikit-learn's
    absent-key rule over the source's own classes (`class_weight_dict_refused`: refused only when a class is left
    unweighted AND a key names no class; extra keys are ignored when every class is weighted). A key of a dict of R's
    NAMES (SCHEMA_DICT_NAMES) names the index whose number it spells (lane w64-r-classweight, narrowed by lane
    w80-r-adapter: `_cw_key_is`'s rule for numeric classes); any other text key indexes no class. A dict none of whose
    keys reaches an index writes the empty table (k 0, every key stray), so the member refuses it in scikit-learn's
    words as the in-memory fit does (lane w80a-r: it wrote nothing, and the member's table check then said "holds -1
    classes").
    Once per streamed fit; a handful of keys."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if p.pack != SCHEMA_PACK_FIT_OPTION or j >= len(readv.finals) or readv.finals[j].kind != SCHEMA_VALUE_DICT:
            continue
        ref value = readv.finals[j]
        var texts = len(value.keys) > 0
        var n = len(value.keys) if texts else len(value.numbers) // 2
        var first = 0 if texts else n
        # lane w80-r-adapter: only a dict of the language's names (SCHEMA_DICT_NAMES, `_cw_key_is`'s rule) reads a text
        # key as the number it spells; a str key the caller chose indexes no class (scikit-learn's lookup)
        var names = value.integer == SCHEMA_DICT_NAMES
        # the keys as numbers once (a text spelling no number: -1, which indexes no class)
        var numbers = List[Float64](capacity=n)
        for key in range(n):  # small-loop(the dict's keys)
            if not texts:
                numbers.append(value.numbers[key])
                continue
            if not names:
                numbers.append(-1.0)
                continue
            var spelled = Int64(0)
            var is_whole = False
            var ok = False
            var number = class_weight_text_key(value.keys[key], spelled, is_whole, ok)
            numbers.append(number if ok else -1.0)
        var reach = 0
        for key in range(n):  # small-loop(the dict's keys)
            reach = max(reach, _cw_class_index(numbers[key]) + 1)
        # (lane w80a-r: no early return for reach 0: {'7': 0.25} from Python, {-1: 2} or {} write the k = 0 table, whose
        # stray count is every key, and the member applies the absent-key rule over the source's classes)
        _cw_weights_admitted(value, first, n)
        var weights = List[Float64](length=reach, fill=nan[DType.float64]())
        var stray = 0
        for key in range(n):  # small-loop(the dict's keys)
            var c = _cw_class_index(numbers[key])
            if c < 0:
                stray += 1
            else:
                weights[c] = value.numbers[first + key]
        member_plan_cw_option_table(options, p.index, weights, False)
        options[p.index + 2] = Float64(stray)
        return


def _cw_match(value: SchemaValue, fit_classes: List[MemberLabels], labelled: Bool, count: Int) raises -> List[Float64]:
    """A DICT class_weight's weights in THIS fit's class order (moved out of `_class_weight_table`, parity-main G19,
    unchanged): the dict's keys matched to the fit's `count` classes (the encoded labels `fit_classes` of a labelled
    fit, else codes 0 .. count-1), as bindings/class_weight_boundary_unpack.mojo:64-100 matches them: a class no key
    names weighs 1.0; a key naming no class is refused only when some class is left unweighted
    (core/class_weight_plan.mojo `class_weight_dict_refused`, scikit-learn's words). Once per fit given a dict only."""
    var coded = not labelled or len(fit_classes) == 0
    # the fit's classes (a copy of a handful of words, once per fit given a dict class_weight only)
    var table = fit_classes[0].copy() if not coded else MemberLabels(MEMBER_F64, List[UInt64]())
    var n = len(value.keys) if len(value.keys) > 0 else len(value.numbers) // 2
    var first = 0 if len(value.keys) > 0 else n
    var weights = List[Float64](length=count, fill=1.0)
    var named = List[Bool](length=count, fill=False)
    var unknown = 0
    for key in range(n):  # small-loop(the dict's keys, once per fit)
        var found = False
        for c in range(count):  # small-loop(the fit's classes)
            if _cw_key_is(value, key, table, c, coded):
                weights[c] = value.numbers[first + key]
                named[c] = True
                found = True
                break
        if not found:
            unknown += 1
    var unweighted = 0
    for c in range(count):  # small-loop(the fit's classes)
        if not named[c]:
            unweighted += 1
    if class_weight_dict_refused(unknown, unweighted):
        var listed = String("[")
        var shown = 0
        for c in range(count):  # small-loop(the unweighted classes, refusal words only)
            if not named[c]:
                listed += (", " if shown > 0 else "") + _cw_class_repr(table, c, coded)
                shown += 1
        # the door's words (bindings/class_weight_absent_unpack.mojo, scikit-learn's ValueError) with Python's exception
        # class first, as every core refusal carries it (decision (n); lane audit-wire for audit-lack W-D)
        raise Error("ValueError: " + member_cw_absent_words(String(""), listed + "]"))
    # lane fix-convc: each weight admitted AFTER the keys, as the door's ClassWeightInputs admitted them (finite,
    # nonnegative; the reader admitted them at the make, before the unknown-key words above: class_weight={2: -1} on
    # classes [1] said the value's words, where the old package said scikit-learn's key words first). Once per fit given
    # a dict, one compare a key
    _cw_weights_admitted(value, first, n)
    _ = table.dtype  # read through its address by `_cw_key_is` above
    return weights^


def _class_weight_given(e: SchemaEstimator, readv: SchemaGiven, fit_classes: List[MemberLabels], labelled: Bool,
                        count: Int, mut given: List[Float64]) raises -> Bool:
    """A DICT class_weight of a member that reads its table as MEMBER_CW_GIVEN (core/member_class_weight.mojo
    `member_cw_given_family`: parity-main G19's XLinear classifiers RidgeClassifier and LogisticRegressionCV,
    origin/main's door handed the same table, bindings/member_xlinear_boundary_door.mojo:2560-2594; lane core-owed-d's
    SGD, LogisticRegression, LinearSVC and SVC): a union param packed at a word whose final is a dict (the reader packs
    nothing for it, core/member_schema.mojo `_union`), its weights matched to THIS fit's classes (`_cw_match`) as
    `count` float64 words in `given` (the caller narrows them for a float32 reader). True when there is one. One pass
    over the params per fit of such a family; the table only for a state given a dict. (Lane w1056) The Gbdt family's
    `class_weight` (HistGradientBoostingClassifier's) is read by the family's hook, which packs nothing for a dict
    either: it is taken by its name, as that family holds another parameter a dict is a value of (`monotonic_cst`)."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if j >= len(readv.finals) or readv.finals[j].kind != SCHEMA_VALUE_DICT:
            continue
        if not ((p.reads == SCHEMA_UNION and p.pack == SCHEMA_PACK_WORD)
                or (e.family == MEMBER_FAMILY_GBDT and p.name == "class_weight")):
            continue
        given = _cw_match(readv.finals[j], fit_classes, labelled, count)
        return True
    return False


def _partial_table_kept(mut classes: List[MemberLabels], mut kept: MemberFitKept):
    """A first partial_fit's class table into `kept` AT ONCE (AUDIT M-NB: Python's classes_ stand when the batch or the
    member then refuses); nothing for a later call (its table is the record's, empty here). Once per partial_fit."""
    if len(classes) > 0:
        kept.labels_set = True
        swap(kept.labels, classes)


def _has_scoped_call(e: SchemaEstimator) -> Bool:
    """Some call-stage parameter of `e` is scoped to its methods (SchemaParam.call_ops; M-NBR SN5). One pass over the
    estimator's parameters, once per fit of an estimator with a call stage."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        if len(e.params[j].call_ops) > 0:
            return True
    return False


def _call_stage_scoped(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], at: SchemaAt,
                       mut refusal: String, mut kept: MemberFitKept):
    """THE CALL STAGE PARAM BY PARAM (M-NBR SN5): each call-stage parameter checked alone (`schema_check_param`, both
    phases, against the fitted rows `at`), in the schema's order; an unscoped one's first refusal into `refusal`
    (every non-fit call's, as before), a scoped one's into `kept.scoped_*` with its (op, query) pairs. Once per fit of
    an estimator with a scoped call-stage parameter."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per fit)
        ref p = e.params[j]
        if p.stage != SCHEMA_STAGE_CALL and p.value_stage != SCHEMA_STAGE_CALL:
            continue
        var said = String("")
        try:
            schema_check_param(e, keys, values, j, True, at)
        except error:
            said = String(error)
        if len(p.call_ops) > 0:
            kept.scoped_texts.append(said^)
            kept.scoped_ops.append(p.call_ops.copy())
        elif refusal.byte_length() == 0 and said.byte_length() > 0:
            refusal = said^


def _fit_weights_unread(e: SchemaEstimator, operation: Int, call: MemberCall, est: String, text: String) -> String:
    """The refusal of a refused fit that was given sample_weight: when the member refused what it was handed (`text`) and
    the fit method of `e` reads no weights, Python's words for an argument the method does not take (an adapter whose fit
    takes sample_weight for every class hands it on); any other refusal as it is. Refusal path only: one test for a
    fit without weights, else one pass over the estimator's methods (none for a state not made by name)."""
    if not call.weights.given() or (call.flags & MEMBER_PAIRED) != 0 or not state_refused_argument(text):
        return text.copy()
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, refusal path only)
        ref m = e.methods[i]
        if m.op == operation and (operation == MEMBER_OP_PARTIAL_FIT or m.fit_output == call.fit_output):
            if (m.inputs & SCHEMA_INPUT_WEIGHTS) != 0:
                return text.copy()
            return "TypeError: " + est + "." + m.name + "() got an unexpected keyword argument 'sample_weight'"
    return text.copy()


#: x_linear/linext_words.mojo LX_KIND_RANSAC, restated (the core imports no family's words): the kind whose fit names y
#: before X where both hold a NaN (`handed_targets`' `x_any`)
comptime _Y_FIRST_KIND_RANSAC = 6
#: survx/survx_member.mojo SURVX_KIND_RSF, restated: the kind whose y is (event, time) rows its member tests (`handed_targets`)
comptime _SURVX_KIND_FOREST = 7


def _y_stays(record: MemberSchemaRecord, e: SchemaEstimator, call: MemberCall, plain: Bool, labels: Bool,
             partial: Bool, wide: Bool, rows_split: Bool = False, label_columns: Bool = False,
             indicator: Bool = False) -> Bool:
    """Whether this fit takes a y in a hand-off slot where it lies (lane w1090): its kind reads one, and y is one column of
    plain class labels (`plain`: no indicator, no label a step; the label -1 may mark a row of no label, lane w1090i) or of
    targets, read by nothing on the host. The forms the core reads here (labels of a transformer, class codes given with
    their count, a held-out set's labels coded by y's, splits drawn from y) take a host y. `wide` (lane w1090c): the family
    reads several columns of targets in a slot too (LinearRegression and Ridge: glm/linear_member.mojo `_fit_whole`).
    `label_columns` (lane w1090i): and several columns of labels, each coded on its own (`member_codes_wide`). A partial_fit's
    batch (lane w1108) is coded against the first call's classes there (core/member_partial_there.mojo). `indicator` (audit
    w1108a): y is a label indicator that the family reads there (MLPClassifier: `handed_indicator`). A few compares, once a
    fit given one."""
    var columns = ((indicator or (label_columns and (e.y_outputs or partial))) and call.y.rows == call.x.rows) if (
        labels) else wide
    if partial and not member_device_x(record.mask, MEMBER_OP_PARTIAL_FIT):
        return False  # (lane w1108: a partial_fit has a bit of its own, MEMBER_DEVICE_X_STEP)
    if ((record.mask & MEMBER_DEVICE_Y_FIT) == 0 or (call.y.cols != 1 and not columns)
            or call.y.cols < 1 or call.eval_y.given()
            # (lane w1132c: or a y with no X, lent to a fit that takes none, capi `_member_reads_inside` bit 32)
            or (call.x.home != MEMBER_HOME_HANDOFF and call.x.given()) or record.y_raw or record.index < 0
            # (lane w1143: but a selector's, whose score programs read either form; lane w1144: and UMAP's, whose labels are
            # coded and whose numbers are tested below, where they lie)
            # (lane w1179: and TargetEncoder's, whose labels are coded there and whose numbers its member codes or reads)
            or (e.y_by_param >= 0 and e.family != MEMBER_FAMILY_SELECT and e.family != MEMBER_FAMILY_PREP and not e.unlabeled)
            # (lane w1132c: a kind that takes a host y as given and answers the y bit too, CoxPHFitter, reads the slot)
            or (record.mask & (MEMBER_LABELS_ANY | MEMBER_LABEL_TRANSFORMER)) != 0):
        return False
    # the splits of a fit given a splitter or folds are drawn from a host y (model_selection/msel_member_splits.mojo
    # `msel_call_sides`). `rows_split` (lane w1090e, asked by lane w1090f): the family reads y in a slot under splits:
    # the caller's folds, a splitter that reads the rows alone, and (lane w1090h) a stratifying splitter, which reads the
    # labels where they lie (model_selection/msel_split_spec_run.mojo `msel_spec_sides`, THE CODES IN A DEVICE SLOT). The
    # x_linear CV kinds and a search; such a fit whose splitter's programs do not read the store that holds the slot
    # brings y home itself, once and counted (x_linear/xlinear_member.mojo `_split_labels`, ensemble/ensemble_member.mojo
    # `_fit_search`). Before lane w1090h a stratifying splitter's y came home here for every family
    if len(record.cv_spec) > 0 or len(record.fold_test_ends) > 0:
        if not rows_split:
            return False
    if labels:
        return plain
    # (audit w1090g) class codes with their count take a host y, but for the int32 codes that this fit's own admission
    # coded on the device from a session's labels (a search: core/member_state_ops.mojo hands them with the labels' words,
    # `call.labels_told`; model_selection/meta_admit_search.mojo `_fit_labels_there`): those lie in a slot the fit owns.
    # (lane w1143: a MultiOutputClassifier's too, a column an output, each output's count beside them)
    return call.classes == 0 or (call.classes > 0 and call.labels_told.rows > 0 and call.y.dtype == MEMBER_I32
                                 and (call.y.cols == 1 or call.class_counts != 0))


def _fit_steps(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
               fit_values: List[SchemaValue], operation: Int, mut kept: MemberFitKept,
               classes_given: List[SchemaValue]) raises:
    """The one FIT of the door (`member_host_fit`, `member_host_partial_fit`): for a state made by name (`record`'s
    schema index), the named stages where the Python surface raises them (FIT before any data, FIT_XY after X and
    y, FIT_DATA after the weights); the casts, the admission, the labels, the fit keywords, FIT, its output, the
    lifetime rule. `operation` MEMBER_OP_FIT, or MEMBER_OP_PARTIAL_FIT (lane PASS2-WIRE: one more batch over the
    state, after the same casts, admission and weights; its keywords are the partial_fit method's). `kept` receives
    what the fit changed in the record, for its owner to keep (lane CAPI-STATE: was three locked store writes) EVEN
    WHEN THIS RAISES (lane AUDIT-STATE): it is filled the moment the member's own FIT returns, so a step after it
    that fails (the fit output's write, the lifetime rule) leaves a record that describes the fit the member really
    holds (its labels, its fitted shape), never the previous fit's; a failed lifetime rule (the state may still read
    the caller's arrays) becomes the state's call refusal until it is fitted again. A refusal BEFORE the member's FIT
    leaves `kept` empty: the member was not refitted, the record keeps what it had, except a first partial_fit's
    classes, kept as soon as they are encoded (Python's classes_; AUDIT M-NB). `classes_given`: partial_fit's
    `classes=` taken out of the keywords by `member_host_partial_fit` (core/member_partial_classes.mojo; empty: none)."""
    if sparse_given(call.y) or sparse_given(call.weights):
        # lane thin7-core (thin6-g3 T1; was lean.c `ml_inputs_sparse`'s local refusal): a sparse matrix is taken as X
        # only; a sparse y or sample_weight refused in the core's words for every language. Two bit tests per fit
        raise Error("ValueError: y and sample_weight are dense arrays (a sparse matrix is taken as X)")
    var partial = operation == MEMBER_OP_PARTIAL_FIT
    var keywords = len(fit_keys) > 0
    var named = record.index
    # decision (p) (audit-a3-cpp SN2): a refit of a class that FORGETS its fit when the refit is refused, at the point
    # of the old package's fit where it forgets (record.forget_at, MEMBER_FORGET_*: lane AUDIT-W2-CORE; W2-CORE marked
    # the forests and extra-trees only, at the fit's start, so a refused parameter also forgot); unmarked below the
    # moment the member's FIT returns, so only a refused refit leaves the state unfitted. One compare per point
    var forgets = record.forget_at != MEMBER_FORGET_NEVER and record.fitted and not partial
    if forgets and record.forget_at == MEMBER_FORGET_AT_START:
        _forget_mark(record, kept)
    ref keys = record.keys
    ref values = record.values
    if named < 0 and keywords:
        raise Error("ValueError: mojolearn core: fit keywords are read by the schema: make the state by name")
    # the schema estimator READ IN PLACE (lane LOOP-SPINE, core/member_schema_cache.mojo: it was built whole per fit
    # and per partial_fit step); a state not made by name reads a blank one (never read past the `named` tests
    # below; `blank` is named again at the end so the address stays valid)
    var blank = SchemaEstimator(String(""), plan.family, 0, 0)
    var e_at = SchemaEstimatorPtr(unsafe_from_address=Int(MutPointer(to=blank)))
    var kind = -1
    if named >= 0:
        e_at = schema_estimator_ref(named)
        kind = e_at[].kind
    ref e = e_at[]
    # what the construction kept (the record: its NEW words, the constructor's fit option words and flags), read
    # in place; a state not made by name has none
    ref settings = record.words
    # a fit method the C path does not serve yet (spec C27), told apart by its fit_output (a partial_fit by its
    # operation), before anything is read
    _pending_fit_refuse(record, operation, call.fit_output)
    # the fit method's keyword view, kept once per binary and read in place (lane LOOP-SPINE: it copied the method's
    # params and every cond per fit given keywords); none without keywords (a blank, never read: `keywords` tests)
    var fit_blank = SchemaEstimator(String(""), plan.family, 0, 0)
    var fit_at = SchemaEstimatorPtr(unsafe_from_address=Int(MutPointer(to=fit_blank)))
    var fit_read = SchemaGiven()
    # lane wiring-core (parity-main G01 W1): a fit that also takes its nested estimator's fit keywords (RFE.fit(**
    # fit_params)): its own keywords here, the forwarded ones packed by the nested estimator's fit view (`fwd_words`,
    # appended after the method's own option words below). Empty (no heap) for every other fit
    var own_keys = List[String]()
    var own_values = List[SchemaValue]()
    var fwd_words = List[Float64]()
    var fwd_at = -1
    var step_words = List[Float64]()  # (lane w1034: a Pipeline's, the weights of its steps' fits)
    var step_given = MetaStepWeights()  # (lane w1086a2: what those words are of; its row weights are read by view)
    if keywords:
        # an unknown keyword is refused first, as Python's call refuses it (keywords need a named state: above); the
        # keywords are read ONCE here (the names check) and every stage and the packing reuse the reading
        # (w10-python: a fit output made after the fit, `call.keyword_output`, keeps its method's keyword view)
        var fm = _fit_keyword_method(e, partial, call.fit_output if call.fit_output != 0 else call.keyword_output)
        fit_at = schema_method_view_ref(named, fm)
        if e.methods[fm].fit_keywords_of >= 0 and member_hands_keywords(e.family, e.kind):
            # Pipeline.fit(X, y, stepname__keyword=...): every keyword is a step's, none the method's own; (lane w1069) a
            # search's fit has its own `groups` and hands every other keyword to its candidates' fits
            var handed_keys = List[String]()
            var handed_values = List[SchemaValue]()
            _fit_keywords_parted(e.methods[fm], fit_keys, fit_values, own_keys, own_values, handed_keys, handed_values)
            step_words = _step_fit_words(record, handed_keys, handed_values, call.x.rows, step_given)
            fit_read = schema_given(fit_at[], own_keys, own_values)
        elif e.methods[fm].fit_keywords_of >= 0:
            fwd_at = e.methods[fm].options
            fwd_words = _forwarded_fit_words(e, fm, record, fit_keys, fit_values, own_keys, own_values)
            fit_read = schema_given(fit_at[], own_keys, own_values)
        else:
            fit_read = schema_given(fit_at[], fit_keys, fit_values)
        schema_check_missing(fit_at[], fit_read)  # a required fit keyword (forecast(y, h)'s h): Python's binding words
    # w313 (the default-settings cases, 2026-12-15): a fit given NO keywords by a caller that passes none (C, every
    # language but Python, whose wrapper passes each keyword) packed no option words, so a member that reads its fit
    # option words refused the default call (Sequential.fit "packed 0 option words, not 16", 25 cases): the fit
    # method's option words are packed at their declared defaults, as the Python call packs them. Once per fit without
    # keywords of a state made by name whose fit method has option words; nothing for any other fit. The fit method
    # is found once (`fd`) and read again by the missing-keyword check below, which found it a second time before
    var fit_defaults = False
    var fd = -1
    if not keywords and named >= 0:
        fd = _fit_keyword_method_at(e, partial, call.fit_output if call.fit_output != 0 else call.keyword_output)
        if fd >= 0 and e.methods[fd].options > 0:
            fit_at = schema_method_view_ref(named, fd)
            fit_read = schema_given(fit_at[], own_keys, own_values)  # (both empty: every keyword at its default)
            fit_defaults = True
    ref fit_e = fit_at[]
    if named >= 0 and not call.y.supplied():
        # decision (o) (audit-a3-r SN1): a GIVEN-but-EMPTY y (a pointer, 0 rows: Python's y=[]) is GIVEN: it reaches the
        # admission's "Found array with 0 sample(s)" in Python's order, never this missing-argument refusal.
        # A MISSING REQUIRED y (lane P3-W1B, audit-rsce G): the fit method that takes y without the schema's optional
        # mark ("y:...?", SCHEMA_INPUT_Y_OPTIONAL) is refused in Python's argument-binding words, after an unknown
        # keyword (Python binds keywords first) and before any stage, so no adapter decides it by role. A fit given y
        # pays this one test; a fit without y one pass over the estimator's methods
        for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit given no y)
            ref m = e.methods[i]
            if (m.op == operation and (partial or m.fit_output == call.fit_output)
                    and (m.inputs & SCHEMA_INPUT_Y) != 0 and (m.inputs & SCHEMA_INPUT_Y_OPTIONAL) == 0):
                if m.missing_y.byte_length() > 0:
                    # a fit whose y argument has another name (the schema's "fit_missing_y", naming the estimator:
                    # PLSCanonical's 'Y', the AFT fitters' 'durations')
                    raise Error(m.missing_y)
                raise Error("TypeError: " + e.name + "." + m.name + "() missing 1 required positional argument: 'y'")
    if named >= 0 and not keywords:
        # lane w6-core (w5-jrm J10): a fit given NO keywords whose method requires one (econml's fit(Y, T): T) is
        # refused in Python's binding words here, after the missing y and before any stage or body check (Y's shape
        # check answered first). A fit given keywords made this check above (`schema_check_missing`). Once per fit
        # without keywords: the method's kept view (read in place) and one pass over its parameters (the method
        # `fd`, found once above)
        if fd >= 0:
            var any_required = False
            for k in range(len(e.methods[fd].params)):  # small-loop(the fit method's keywords, once per fit)
                any_required = any_required or e.methods[fd].params[k].required
            if any_required:
                schema_check_missing_none(schema_method_view_ref(named, fd)[])
    # what each stage knows of the data (core/member_schema.mojo SchemaAt): y given, then X's shape (fit_x), the
    # class count (fit_data), the fitted rows (the call stage)
    var at = SchemaAt()
    at.input_y = call.y.given()
    at.partial = partial  # a `fit_only` param is not checked at a partial_fit's stages (audit-p3-m-xdec S1)
    if partial and record.fitted:
        # a later partial_fit step: a parameter's rows check (rows_text) is the FIRST step's only, as the Python door
        # (bindings/member_xcluster_public_door.mojo:752-757) and scikit-learn; one Bool test per step (audit-p3-m-xcl
        # X1)
        at.rows_checked = False
    var named_read = SchemaGiven()
    if named >= 0:
        named_read = schema_given(e, keys, values)  # read once per fit (lane LOOP-SPINE: was per stage)
    # each stage: the named values, the keywords (the reading made at the names check), then a META's nested
    # estimators (lane RECONCILE; one length test otherwise): `_stage_checks`, the body `member_host_fit_checks` runs
    _stage_checks(record, e, named_read, fit_e, fit_read, keywords, SCHEMA_STAGE_FIT, at)
    if forgets and record.forget_at == MEMBER_FORGET_AFTER_PARAMS:
        _forget_mark(record, kept)  # decision (p): StandardScaler forgets after its parameter checks, before X
    # X (and a regressor's y) are cast where the Python door admits them: after the FIT stage (a bad fit-stage
    # value is refused before an overflowing float64 X, as in Python)
    var labels = call.classes == MEMBER_CLASSES_LABELS
    if record.y_raw:
        # y AS GIVEN (audit-p3-m-xcl X3, "y:batch[n,c]": Harmony's batch covariates in any dtype, TEXT included): no
        # label encoding, no cast below; the member encodes its own batch. One Bool for every other state
        labels = False
        if call.classes == MEMBER_CLASSES_LABELS:
            call.classes = 0
    if (not labels and not partial and named >= 0 and e.y_by_param >= 0 and call.classes == 0 and call.y.given()
            and _fit_takes_labels(e, keys, values)):
        # spec C41 (lane cfix-f SHARED FIX 2): a spelling whose y is labels (SelectKBest's default f_classif, chi2,
        # mutual_info_classif) takes the caller's y as labels in any dtype the encoder takes, unmarked: the Python
        # door encodes any y there (bindings/select_public_door.mojo:378 `classical_encode_labels`). Class codes
        # with their count (classes > 0) are kept as they are. Only an estimator with y_by_param pays the test.
        labels = True
    if (not labels and not partial and call.classes > 0 and call.y.given() and call.y.cols > 1 and named >= 0
            and (e.y_outputs or member_labels_indicator_family(plan.family, record.fit_words))
            and (call.y.rows != 1 or call.x.rows == 1)):
        # (an indicator family's y of several columns is read as labels whatever count came with it: lane w1047)
        # owed-core audit (item 2): a MULTI-OUTPUT fit on class codes (classes > 0, rows x outputs) of a y_outputs
        # classifier (k-NN, RandomForest / DecisionTree / ExtraTrees classifiers) was refused by the member ("needs
        # each output's class count"): one `classes` word cannot carry each output's count. The old package and
        # scikit-learn fit such a y (each column's unique values its classes): it is encoded per output as labels
        # (the branch below, `member_labels_encode_columns`), as MultiOutputClassifier already reads several outputs
        # of codes (ensemble/meta_admit_vote.mojo `meta_vote_renew`). One compare (`classes > 0`) for every other fit
        labels = True
    if not labels and not partial and call.classes > 0 and call.y.given() and named >= 0 and (
            record.mask & MEMBER_LABEL_TRANSFORMER) != 0 and _fit_takes_labels(e, keys, values):
        # lane r8-core (owed-core audit doubt: LabelEncoder / LabelBinarizer / MultiLabelBinarizer reached the fitted
        # digest with no stored labels): a label transformer fitted on CLASS CODES (classes > 0: the C smoke's fixture
        # fit, capi_smoke.c `case_fit_of`, hands its y_codes so) kept no labels, so its classes_ was absent (the code
        # fit's class count is no Prep shape entry) and outside the digest. Its y IS labels (scikit-learn's
        # LabelEncoder.fit takes any integer y; classes_ = np.unique(y)): the codes are encoded as labels (the branch
        # below), as a labelled fit keeps them, so classes_ is there and hashed. One compare (`classes > 0`) for every
        # other fit; a label transformer's fit has no partial form
        labels = True
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var w_held = List[Float32]()
    var codes = List[Int32]()
    var classes = List[MemberLabels]()
    # a MULTI-OUTPUT labelled fit's class count per output (lane labels-2d; `call.class_counts`, read by the member
    # during FIT); empty (no heap) for every other fit
    var class_counts = List[Int]()
    # a boosting classifier's held-out labels as int32 codes of THIS fit's classes (`_eval_label_codes`, lane
    # parity-classic2 W4), read by the member through `call.eval_y` during FIT; empty for every other fit
    var eval_codes = HeldOutCodes()
    # A PARTIAL FIT ON LABELS (core/member_partial_classes.mojo; lanes M-NB, M-MLPSEQ, one module by decision (j)):
    # every batch coded against the FIRST call's classes. classes= goes with labels, never ignored with codes
    if partial and not labels:
        member_partial_classes_refused(classes_given, record.name)
    # the three rules (audit-p3-m-mlpseq MERGE NOTE): naive Bayes' classes= (its door's words, coded after X below),
    # MLPClassifier's classes= (coded BEFORE X, the MLP door's order: bindings/member_mlp_boundary_door.mojo:843-868
    # before `_mlp_public_fit`), the recurrent classifiers' first labels (after X, member_rnn_boundary_door.mojo:756-770)
    var takes_classes = labels and partial and named >= 0 and member_partial_takes_classes(e)
    var nb_partial = labels and partial and plan.family == MEMBER_FAMILY_NAIVE_BAYES
    # w520-s2-audit: MultiOutputClassifier.partial_fit takes y rows x outputs, each output coded by its own classes
    # (core/member_partial_classes.mojo `member_partial_classes_outputs`, after X); two compares per labelled partial
    var multi_partial = labels and partial and plan.family == MEMBER_FAMILY_ENSEMBLE and kind == META_MULTI_CLASSIFIER
    var early = takes_classes and not nb_partial and not multi_partial
    var partial_count = 0
    # ONE LABEL A STEP: a recurrent classifier constructed with output='sequence' (its fit option word 1, the schema's
    # "fit_option": 1 of core/schema/sequence.json, 1.0 for 'sequence'; set_params remakes the record) reads y as
    # (n, T) labels, T X's steps: fit, partial_fit, validation_data's y_val and score code them by the valid steps
    # (core/member_sequence_steps.mojo). 0 for every other fit: two compares and a family compare, once per fit
    var seq_steps = 0
    if (labels and plan.family == MEMBER_FAMILY_SEQUENCE and len(record.fit_words) > 1
            and record.fit_words[1] != 0.0):
        seq_steps = max(call.x.steps, 1)
    # A MULTILABEL INDICATOR (lane w1047; scikit-learn's MLPClassifier, and CNNClassifier the same way): y of several
    # columns, one logistic output each. A one-row y of an X of several rows is a label vector laid out as a row (the
    # rule of a multi-output y below). Two compares for every other labelled fit
    var multilabel = (labels and call.y.cols > 1 and (call.y.rows != 1 or call.x.rows == 1)
                      and member_labels_indicator_family(plan.family, record.fit_words))
    # THE DEVICE HAND-OFF of y (lane w1090; core/member_handed_y.mojo): a session's y lent beside its X. A kind that reads
    # y in a slot (MEMBER_DEVICE_Y_FIT) keeps it there: labels are coded and targets tested on the device below. Any
    # other form of the fit takes a host y, so the slot comes home here, once and counted. One compare for a host y in a GPU
    # library, nothing in a CPU library
    var y_left = List[MemberLeft]()  # the slots this fit made of it, freed with this frame
    var y_home = List[Float32]()
    var y_there = not MEMBER_ROUTE_COLUMN_HOST and call.y.home == MEMBER_HOME_HANDOFF
    # (audit w1108a: MLPClassifier's indicator, read there; lane w1152: and a recurrent classifier's)
    var marks = multilabel and (plan.family == MEMBER_FAMILY_MLP or plan.family == MEMBER_FAMILY_SEQUENCE)
    # (lanes w1150, w1152) a label a step is coded where it lies too, a fit's (`handed_step_labels`) and a partial_fit's
    # batch (`handed_partial_step_labels`)
    var step_codes = seq_steps > 0
    if y_there and not _y_stays(record, e, call, labels and (marks or not multilabel), labels, partial,
                                # (lane w1108: a MultiOutputRegressor's batch, a column an estimator; lane w1143: and every
                                # fit of a meta-estimator that reads several columns there, a MultiOutput's and a chain's)
                                member_targets_wide(plan.family) or (plan.family == MEMBER_FAMILY_ENSEMBLE
                                                         and (partial or meta_outputs_kind(plan))),
                                # (audit w1090g: a search too; lane w1108: and a TunedThresholdClassifierCV)
                                # (lane w1143: and a stack, a calibration and a chain, which draw their folds from it there)
                                # (lane w1179: and TargetEncoder, x_prep/prep_splits_there.mojo)
                                plan.family == MEMBER_FAMILY_XLINEAR or plan.family == MEMBER_FAMILY_PREP
                                or meta_search_renews(plan) or meta_more_renews(plan)
                                or meta_y_there(plan),
                                member_codes_wide(plan.family) or multi_partial, marks or step_codes):
        y_home = member_handoff_home(plan.route, call.y)
        call.y = MemberMatrix(member_words_view(y_home, call.y.rows, call.y.cols).data, call.y.rows, call.y.cols,
                              call.y.dtype)
        y_there = False
    if (partial and labels and seq_steps == 0 and call.y.cols > 1 and call.y.rows != 1
            and not multilabel and not multi_partial):
        # lane labels-2d: a partial_fit step takes one label column, refused in scikit-learn's words (`column_or_1d`)
        # before any batch is coded; one Bool test for every fit, one compare for a labelled partial step.
        # MLPClassifier's partial_fit takes a multilabel indicator y (`multilabel`), as scikit-learn's
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(call.y.rows) + ", "
            + String(call.y.cols) + ") instead.")
    if early and multilabel:
        try:
            if y_there:  # (`call.y` is the slot of its float32 truth now)
                partial_count = handed_partial_indicator(plan.route, record.labels, classes_given, call.y, record.name, y_left,
                                                         classes)
            else:
                partial_count = member_partial_indicator(record.labels, classes_given, call.y, record.name, codes, classes)
        finally:
            _partial_table_kept(classes, kept)
    elif early:
        try:
            # (the flag of MLPClassifier alone: one family compare a call of any other)
            var warm_batch = plan.family == MEMBER_FAMILY_MLP and _warm_start_given(keys, values)
            if y_there:  # (lane w1108: `call.y` is the slot of the codes now)
                partial_count = handed_partial_labels(plan.route, record.labels, True, classes_given, call.y, record.name,
                                                      y_left, classes, warm_batch)
            else:
                partial_count = member_partial_labels(record.labels, True, classes_given, call.y, record.name, codes,
                                                      classes, warm_batch)
        finally:
            _partial_table_kept(classes, kept)
    var x_given = call.x.given()
    # X AS GIVEN (MEMBER_X_AS_GIVEN, the kind-exact mask read once at construction; audit-p3-n-prophet X1): the caller's
    # view in its own dtype goes to the member, which admits it (its layout bit resolved: `member_host_as_given`); one
    # AND for every other state
    var xg_held = List[UInt8]()
    var yg_held = List[UInt8]()
    # A SPARSE X (lane sparse, core/member_host_sparse.mojo): the fit method's C60 rule, once, before the cast (one bit
    # test for a dense X)
    var sp_held = MemberSparseHeld()
    if named >= 0 and sparse_given(call.x):
        member_host_sparse_x(e, plan.family, settings, operation, -1, call, sp_held, record.mask)
    member_host_x_admit(call, record.mask, x_held, xg_held)
    # the parameter that chooses y's form (spec C41: SelectKBest's score_func) is read BEFORE y, as the Python door
    # reads it (bindings/select_public_door.mojo:365-388: the words, score_func's refusal, then y by the score function:
    # `admit_f32(y, ...)` at :385, which casts an int y and refuses an overflowing float64 one): such an estimator's
    # float32 target is cast after that check (below; lane P3-R1-AUDIT: it was cast here, so a bad y was refused
    # before a bad score_func), with integers cast too when the spelling takes float32 targets (the door's admit_f32
    # takes an int y; `ints` False passed an int32 y through to the member, which refused it as "not a float32
    # column"). One extra `_fit_takes_labels` read per fit of such an estimator only.
    var y_by_param = named >= 0 and e.y_by_param >= 0
    if not labels and not y_by_param and not record.y_raw and not y_there:  # (targets in a slot: `handed_targets` below)
        if (record.mask & MEMBER_Y_AS_GIVEN) == 0:
            # lane core-labels-out (NOT_IN_CORE row 4): a y with classes 0 is TARGETS (class codes always come with
            # their count), so an integer y is cast here once with the float ones; every adapter copied it to float64
            # itself (python_capi `_target_in`). Codes with their count (classes > 0) pass as they are
            call.y = member_host_cast(call.y, call.classes == 0, y_held, True)  # (thin5-core D2 g: targets)
        else:
            call.y = member_host_as_given(call.y, yg_held)
        if plan.family == MEMBER_FAMILY_ENSEMBLE and call.classes == 0 and call.eval_y.given():
            # (audit w1087a) the held-out labels of a classifier step of a Pipeline that ends in no classifier, or the
            # held-out targets of an RFE's or a search's regressor, which are float32 already: as y. Two compares for every
            # other such fit
            member_held_out_numbers(call, step_words, eval_codes)
    # the kind-exact mask and the public class (the schema estimator a state was made from, spec C30, else the
    # capability mask's rule), both read once at construction into the record (lane CAPI-STATE: was a metadata call
    # and a String build per fit)
    var mask = record.mask
    ref est = record.name
    # X's finite test where the Python GPU door makes it (a GPU column: the member or its device entry; compile-time
    # False on the CPU column, whose scan is unchanged; lane AUDIT-CAPIDEV). A fingerprint SVC / SVR (kernel=
    # 'tanimoto' / 'minmax'): X is fingerprint rows, admitted as the Python door admits them (shape, then the MinMax
    # counts, before the labels), never scanned as float32 features (audit-p3-m-svm SN2'; two compares for any other)
    var fingerprint = kernel_svm_fingerprint(plan.family, settings)
    # THE DEVICE HAND-OFF (lane w925, as `_apply` reads it): a fit given a slot of the hand-off store has X's words on the
    # device, so the member tests them there, before its state changes; one compare a fit for a host X in a GPU library,
    # nothing in a CPU library, which has no hand-off store (lane w930a)
    var handed = not MEMBER_ROUTE_COLUMN_HOST and call.x.home == MEMBER_HOME_HANDOFF
    # (audit w1012a) HDBSCAN(metric='precomputed'): an infinite cell is a missing distance, so the member's own stages test
    # the matrix (a NaN is refused there); two compares for every other fit
    var deferred = (handed or member_host_x_deferred(plan, MEMBER_OP_FIT) or fingerprint
                    or (plan.family == MEMBER_FAMILY_HDBSCAN and record.precomputed))
    call.flags |= member_host_handed_flags(plan.family, record.kind) if handed else member_host_x_flags(plan.family, deferred)
    if handed and plan.family == MEMBER_FAMILY_KERNEL_SVM:
        # (lane w1090) a kernel SVM's queries test the words their entry copies; of its fits the binary device form alone
        # does (svm/kernel_svm_member.mojo `_fit_svc`), so a fit's slot is tested before it (`member_handoff_enter`)
        call.flags |= MEMBER_X_UNTESTED
    # THE NESTED FINITE PROOF of a META fit (ensemble/ensemble_member.mojo `_prove_nested_finite`, the old public meta
    # door's rule; lane w4-core-owed, parity_a meta2 row 6 / refusals row 1): X (and a float y) handed untested, so the
    # META proves them once for the first nested estimator that does not test its own rows, before any nested fit, and
    # a nested entry's own non-finite refusal names its member; the refusal is raised in scikit-learn's words in that
    # nested estimator's name (`_meta_nonfinite_refuse`). Was: no flag on the C path, so a VotingRegressor of trees fitted
    # an X holding inf and a Bagging forest refused NaN in its builder's words. Not for IterativeImputer (takes NaN).
    # Two compares for every other fit; the scan is the META's one parallel host pass, as the old door's
    var meta_proof = plan.family == MEMBER_FAMILY_ENSEMBLE and operation == MEMBER_OP_FIT and kind != META_ITERIMP
    if meta_proof:
        call.flags |= MEMBER_X_UNTESTED | MEMBER_Y_UNTESTED
    # X's shape (the family's own empty-X words), then the FIT_X stage, which knows X's rows and columns (C11)
    if fingerprint:
        call.flags |= seam_ksvm_fp_admit_fit(plan, settings, call.x, est)
    elif (mask & MEMBER_X_AS_GIVEN) == 0 and (x_given or not (record.fit_no_x or (partial and record.partial_inputs >= 0
            and (record.partial_inputs & SCHEMA_INPUT_NO_X) != 0))):
        # (lane w735: a partial_fit whose own X is optional while the fit's is not, Birch.partial_fit(X=None), is an X-less
        # step too; a fit given X pays the one test it paid)
        # a kind that reads X AS GIVEN admits X (and its absence) in its door's words (survival, Pelt's empty signal,
        # ProphetForecaster's t, the splitters), and an X-LESS fit (the schema's fit has no X input: forecasters, state
        # space, mixed models, MCMC, kriging, random streams) given no X has none to admit: the schema's and the mask's
        # words decide, no family list (lane W2-CORE, for the families of N-SURV R1-1, N-FCST A, N-MIXBAYES R1-D, N-SEQSS
        # S1, N-SIGSPEC's doubt); two compares for every other fit
        member_host_admit_shape(plan.family, kind, MEMBER_OP_FIT, call.x, est)
    at.n_samples = call.x.rows if call.x.rows > 0 else 0
    at.n_features = call.x.cols if call.x.cols > 0 else 0
    _stage_checks(record, e, named_read, fit_e, fit_read, keywords, SCHEMA_STAGE_FIT_X, at)
    if forgets and record.forget_at == MEMBER_FORGET_AFTER_X_SHAPE:
        # decision (p): the trees and GradientBoosting forget after X's shape and their parameter checks, before the
        # finite scan, the targets and the classes
        _forget_mark(record, kept)
    # A RECURRENT FIT'S ARRAY BLOCK (lane wire-core3: lack-b3 W-SEQ-YVAL / W-SEQ-LABELS; C54 lengths, h_0, c_0,
    # validation_data): every array cast ONCE to float32 row-major into this frame's lists (the member reads float32
    # only), a classifier's y_val kept for its coding by THIS fit's classes below. One family compare otherwise
    var seq_block = _SeqBlockHeld()
    # a per-step y's valid-step positions and gathered labels (`seq_steps` > 0 only; empty, no heap, otherwise)
    var seq_starts = List[Int]()
    var seq_labels_held = List[UInt8]()
    var seq = plan.family == MEMBER_FAMILY_SEQUENCE and call.array_count > 0 and call.arrays != 0
    if seq:
        _sequence_fit_block(plan.route, call, seq_block, (mask & MEMBER_CAN_CLASSIFIER) != 0, y_left)
    if labels:
        # X first (the Python door admits X, then reads the labels), then the labels encoded by the core: a
        # classifier's, or a transformer's whose fit takes y as labels (spec C32: HVG batches, TargetEncoder, ...)
        member_host_admit(plan.family, kind, mask, MEMBER_OP_PREDICT, call.x, MemberMatrix(), MemberMatrix(), 0, est,
                          deferred)
        var y_labels = named >= 0 and _fit_takes_labels(e, keys, values)
        if (mask & MEMBER_CAN_CLASSIFIER) == 0 and not y_labels:
            raise Error("ValueError: mojolearn core: " + est + " is not a classifier: its y is not class labels")
        if y_by_param:
            # the parameter that chooses y's form is read BEFORE y (C_LIBRARY_PASS3_SPEC.md P35, lane R1 READER-3:
            # SelectKBest's door refuses score_func before it reads y, bindings/select_public_door.mojo:365-381; the
            # C path encoded y first, so a bad y was refused before a bad score_func). Its stage check repeats this
            # one later with the same verdict; only an estimator with y_by_param pays it, once per fit.
            schema_check_param(e, keys, values, e.y_by_param, True, at)
        var indicator = False  # LabelBinarizer's multilabel indicator y (set below; lane parity-large-a)
        if early:
            pass  # MLPClassifier's batch was coded against its classes before X (above)
        elif nb_partial:
            # naive Bayes partial_fit on labels (lane M-NB): the first call's classes= (else the record's), the batch
            # coded against them in the Python door's words. The first call's table goes into `kept` AT ONCE, whatever
            # follows (AUDIT M-NB): Python sets classes_ before it codes the batch (bindings/
            # prep_classify_common_door.mojo:668-669, scikit-learn `_check_partial_fit_first_call`), so they stand
            # when the batch or the member's PARTIAL_FIT is then refused; the owner keeps `kept` on both paths
            try:
                if y_there:
                    partial_count = handed_partial_classes(plan.route, record.labels, classes_given, call.y, call.x.rows,
                                                           est, y_left, classes)
                else:
                    partial_count = member_partial_classes_codes(record.labels, classes_given, call.y, call.x.rows, est,
                                                                 codes, classes)
            finally:
                _partial_table_kept(classes, kept)
        elif seq_steps > 0:
            # ONE LABEL A STEP (output='sequence'): y (n, T) labels in any layout, or one vector of n T; with lengths
            # only the valid steps' labels are read (a padded step's label is no class and need not be a valid label),
            # gathered once in sequence order (`sequence_step_labels`; a view of y when every step is valid and y is
            # row-major). fit encodes them as one vector; partial_fit's first call fixes classes_ from them, a later
            # call codes them against the record's (refusing an unseen label in its words). Their codes are laid out
            # n x T, 0 at a padded step (the loss weighs it 0), as the streamed fit's batches and the member's
            # `_fit_c_views` read them. Once per such fit
            var lengths_at = 0
            var lengths_n = 0
            if seq and len(seq_block.ptrs) > _SEQ_FA_LENGTHS and seq_block.ptrs[_SEQ_FA_LENGTHS] != 0:
                lengths_at = seq_block.ptrs[_SEQ_FA_LENGTHS]
                lengths_n = _seq_extent(seq_block, _SEQ_FA_LENGTHS, 0)
            var n_seq = (call.y.rows * max(call.y.cols, 1)) // seq_steps
            if y_there and partial:  # (lane w1152)
                partial_count = handed_partial_step_labels(plan.route, record.labels, classes_given, call.y, n_seq, seq_steps,
                                                           lengths_at, lengths_n, est, y_left, classes)
            elif y_there:  # (lane w1150: `call.y` is the slot of the codes now)
                classes.append(handed_step_labels(plan.route, call.y, n_seq, seq_steps, lengths_at, lengths_n, est, y_left))
            else:
                var lengths_home = List[Float32]()
                if lengths_at < 0:  # (lane w1183: lengths a session lent in a slot beside labels on the host: home, once, counted)
                    lengths_home = member_handoff_home(plan.route, member_word_view(lengths_at, lengths_n, 1))
                    lengths_at = Int(lengths_home.unsafe_ptr())
                var step_labels = sequence_step_labels(call.y, n_seq, seq_steps, lengths_at, lengths_n, String("fit"),
                                                       seq_starts, seq_labels_held)
                _ = len(lengths_home)  # read through its address above
                if partial:
                    partial_count = member_partial_labels(record.labels, False, classes_given, step_labels, est, codes,
                                                          classes)
                else:
                    classes.append(member_labels_encode(step_labels, est, codes))
                sequence_step_codes(codes, n_seq, seq_steps, seq_starts, String(""))
                # the gathered labels are read through `step_labels`' address above (2026-12-16: freed at the call that
                # filled them, so with lengths classes_ held words of freed memory and the fit was coded against them)
                _ = len(seq_labels_held)
        elif multi_partial:
            # w520-s2-audit: MultiOutputClassifier.partial_fit: the first call's classes= every output's table (kept
            # for the record below), each output coded against its own; the codes rows x outputs with each output's
            # class count (`class_counts`, laid out below as a multi-output fit's)
            if y_there:
                handed_partial_outputs(plan.route, record.labels, classes_given, call.y, call.x.rows, est, y_left, classes,
                                       class_counts)
            else:
                member_partial_classes_outputs(record.labels, classes_given, call.y, call.x.rows, est, codes, classes,
                                               class_counts)
            partial_count = class_counts[0] if len(class_counts) > 0 else 0
        elif partial and multilabel:
            # a recurrent classifier's partial_fit of a label indicator (lane w1065): the first call's columns are the
            # classes, a later call has the same ones
            if y_there:  # (lane w1152: `call.y` is the slot of its float32 truth now)
                partial_count = handed_partial_indicator(plan.route, record.labels, classes_given, call.y, est, y_left, classes,
                                                         False)
            else:
                partial_count = member_partial_indicator(record.labels, classes_given, call.y, est, codes, classes, False)
        elif partial:
            # a recurrent classifier's partial_fit (no classes=; lane M-MLPSEQ): the first call's own labels fix the
            # table, kept after the member's fit (below); a later call codes y against the record's table in place
            if y_there:
                partial_count = handed_partial_labels(plan.route, record.labels, False, classes_given, call.y, est, y_left,
                                                      classes)
            else:
                partial_count = member_partial_labels(record.labels, False, classes_given, call.y, est, codes, classes)
        elif call.y.cols > 1 and named >= 0 and e.y_outputs and (call.y.rows != 1 or call.x.rows == 1):
            # lane labels-2d: a MULTI-OUTPUT classifier's rows x outputs labels (the schema's "y_outputs": the k-NN
            # classifiers), each output's column encoded once, the outputs across the host's cores
            # (`member_labels_encode_columns`); its classes kept per output, its codes rows x outputs with each output's
            # class count (below). One compare (`call.y.cols > 1`) for every other labelled fit. A one-row y of an
            # X of several rows is a label VECTOR laid out as a row (`_vector`'s other form), never 1 x n outputs
            # (audit labels-2d E)
            if y_there:  # (lane w1090i: each column coded where it lies; `call.y` is the slot of the codes now)
                handed_label_columns(plan.route, call.y, est, y_left, classes, class_counts)
            else:
                member_labels_encode_columns(call.y, est, codes, classes, class_counts)
        elif named >= 0 and e.unlabeled:
            # C43 (spec 2.1, lane R1 READER-3): a label -1 is an unlabeled row, no class (LabelPropagation /
            # LabelSpreading); only such an estimator pays the one extra pass over the codes. UMAP's categorical
            # target (its y_by_param: target_metric) codes any FINITE float label as the door does (M-MANI SN2)
            var numbers = MEMBER_LABELS_ANY_FINITE if e.y_by_param >= 0 else MEMBER_LABELS_CLASSES
            if y_there:  # (lane w1090i: coded where it lies, -1 for a row of no label)
                classes.append(handed_labels_unlabeled(plan.route, call.y, est, y_left, e.y_by_param >= 0))
            else:
                classes.append(member_labels_encode_unlabeled(call.y, est, codes, numbers))
        else:
            # a label transformer's labels (MEMBER_LABELS_ANY, audit-p3-m-prep SN3): any number a class, NaN refused
            var any_numbers = MEMBER_LABELS_ANY_NUMBER if (mask & MEMBER_LABELS_ANY) != 0 else MEMBER_LABELS_CLASSES
            # a label transformer given `classes=` (lane parity-large-a, G06: MultiLabelBinarizer, origin/main
            # bindings/prep_labels_native_door.mojo:1461-1464 `_mlb_fit`): classes_ the list as given, y coded against
            # it (a label not in it -1: ignored by the scatter, as the old transform's lookup ignored it). Only a label
            # transformer pays the scan of its few named values, and Xdawn, whose `classes` are the ones it keeps filters
            # of (lane w992: an epoch of another label counts in the baseline covariance alone)
            var given_at = member_labels_given_value(record.keys, record.values) if (
                (mask & MEMBER_LABEL_TRANSFORMER) != 0 or est == "Xdawn") else -1
            # LabelBinarizer's 2-D MULTILABEL INDICATOR y (lane parity-large-a, G06; origin/main
            # bindings/prep_labels_native_door.mojo:1093-1100 `_lb_fit`): classes_ the column indices range(K),
            # y_type_ 'multilabel-indicator'; y goes to the member as the caller's matrix cast once to float32 (below),
            # which checks it is an indicator in the door's words. One compare chain for a label transformer only
            indicator = ((mask & MEMBER_LABEL_TRANSFORMER) != 0 and call.y.given() and call.y.cols >= 2
                         and call.y.rows >= 1 and (call.y.dtype & 255) != MEMBER_LABELS_TEXT and est == "LabelBinarizer")
            if multilabel:
                # (after a warm start's fit too: the classes of an indicator are its columns)
                if y_there:  # (`call.y` is the slot of its float32 truth now)
                    classes.append(handed_indicator(plan.route, call.y, est, y_left))
                else:
                    classes.append(member_labels_indicator(call.y, est, codes))
                if record.fitted and len(record.labels) == 1 and _warm_start_given(keys, values):
                    member_warm_same_classes(record.labels[0], classes[0])
            elif given_at >= 0:
                classes.append(member_labels_given_order(record.values[given_at], call.y.dtype & 255, est))
                if y_there:
                    # (lane w1178) coded where they lie (`call.y` is the slot of the codes now), then each class's code its place
                    # in the list given, -1 for a label it does not hold
                    var own = handed_labels(plan.route, call.y, est, y_left)
                    var place = List[Int32]()
                    member_labels_codes(classes[0], MemberMatrix(own.address(), own.count(), 1, own.dtype), est, place)
                    _ = own.count()  # read through its address above
                    member_handoff_recoded(y_left[len(y_left) - 1].slot, place)
                    call.y = y_left[len(y_left) - 1].slot.view()
                    call.y.dtype = MEMBER_I32
                else:
                    member_labels_codes(classes[0], call.y, est, codes)
            elif indicator:
                var columns = List[UInt64](capacity=call.y.cols)
                for c in range(call.y.cols):  # small-loop(the indicator's columns, once per fit): range(K)
                    columns.append(UInt64(c))
                classes.append(MemberLabels(MEMBER_I64, columns^))
            else:
                if y_there:
                    classes.append(handed_labels(plan.route, call.y, est, y_left))  # (`call.y` is the slot of the codes now)
                else:
                    classes.append(member_labels_encode(call.y, est, codes, any_numbers))
                if (plan.family == MEMBER_FAMILY_MLP and not partial and record.fitted and len(record.labels) == 1
                        and _warm_start_given(keys, values)):
                    # MLPClassifier(warm_start=True) goes on from its fit: the same classes, or scikit-learn's refusal.
                    # One family compare for every other labelled fit
                    member_warm_same_classes(record.labels[0], classes[0])
            if call.eval_y.given() and (plan.family == MEMBER_FAMILY_GBDT or plan.family == MEMBER_FAMILY_ENSEMBLE):
                # (lane capi-root2, checks-a gap 3: an RFE over a GradientBoostingClassifier is handed the booster's
                # raw eval labels too, core/member_fit_arrays.mojo `_forwarded_to`; coded here against RFE's classes,
                # the classes every round's and the final fit's codes are. Only a META given eval_set sets eval_y)
                # W4 (lane parity-classic2): GradientBoostingClassifier.fit(eval_set=...) handed its RAW eval labels
                # (core/member_fit_arrays.mojo `_adapter_eval_set`); they are coded against the classes this one encode
                # just made (it was a second encode of y there). One Bool test for every other labelled fit
                member_held_out_codes(classes[0], call, est, step_words, eval_codes)
        if seq and len(seq_block.ptrs) > _SEQ_FA_YVAL and seq_block.ptrs[_SEQ_FA_YVAL] != 0:
            # W-SEQ-YVAL (lane wire-core3): validation_data's y_val coded by THIS fit's classes (a later partial_fit:
            # the record's), int32, as the door's `_codes_against`; once per fit given a validation target
            if multilabel:
                _sequence_yval_indicator(plan.route, seq_block, call.y.cols, est, y_left)  # (lane w1065: its 0 / 1 words)
            elif len(classes) > 0:
                _sequence_yval_codes(plan.route, seq_block, classes[0], est, y_left)
            elif len(record.labels) > 0:
                _sequence_yval_codes(plan.route, seq_block, record.labels[0], est, y_left)
        if indicator:
            call.y = member_host_cast(call.y, True, y_held)  # the indicator as float32 rows x K, one cast per fit
        elif multilabel:
            # the 0 / 1 truth of the caller's indicator as the network's float32 target, rows x L, one cast per fit
            # (made where y lies, for one in a slot)
            if not y_there:
                call.y = member_host_cast(MemberMatrix(Int(codes.unsafe_ptr()), call.y.rows, call.y.cols, MEMBER_I32), True,
                                          y_held)
        elif len(class_counts) > 0:
            # lane labels-2d: the codes rows x outputs and each output's class count (core/member_abi.mojo layout 4,
            # THE 2-D y); `class_counts` is named again after the member's FIT
            if not y_there:
                call.y = MemberMatrix(Int(codes.unsafe_ptr()), call.y.rows, len(class_counts), MEMBER_I32)
            call.class_counts = Int(class_counts.unsafe_ptr())
        elif not y_there:
            call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
        call.classes = partial_count if partial else classes[0].count()
    else:
        if y_by_param:
            schema_check_param(e, keys, values, e.y_by_param, True, at)  # P35: before y is read (above)
            # the door's admit_f32 order and casts (above) for a spelling whose y is float32 targets; class codes
            # given with their count (call.classes > 0) to a spelling that takes labels stay int32, as before
            if y_there:
                pass  # (lanes w1143 and w1144: `handed_targets` below reads it as float32, where it lies)
            elif (mask & MEMBER_Y_AS_GIVEN) == 0:
                call.y = member_host_cast(call.y, not _fit_takes_labels(e, keys, values), y_held)
            else:
                # the member reads y as the caller gave it (TargetEncoder's 'auto' tests int64 / float64 y in its own
                # dtype; audit-p3-m-prep SN7), no float32 cast; its layout bit resolved (lane AUDIT-W2-CORE)
                call.y = member_host_as_given(call.y, yg_held)
        if (seq and (mask & MEMBER_CAN_CLASSIFIER) != 0 and len(seq_block.ptrs) > _SEQ_FA_YVAL
                and seq_block.ptrs[_SEQ_FA_YVAL] != 0):
            # a recurrent classifier fitted on class indices, not labels (fit(source=): the source's targets; or codes
            # given with their count): validation_data's y_val integer indices as given, int32 once. One family test
            # (`seq`) for every other fit
            _sequence_yval_source_codes(seq_block, est)
        if (call.classes > 0 and call.eval_y.given() and (call.eval_y.dtype & 255) != MEMBER_I32
                and (plan.family == MEMBER_FAMILY_GBDT or plan.family == MEMBER_FAMILY_ENSEMBLE)):
            # audit w726a: a boosting classifier fitted on CLASS CODES with their count (the Mojo adapter's y, classes):
            # held-out codes of another dtype (its y_val, a list of float64) are coded against 0 .. classes - 1 as raw
            # labels are, one outside refused in those words; the member refused them as no int32 view. Two compares
            # for every other such fit
            var numbered = List[UInt64](capacity=call.classes)
            for c in range(call.classes):  # small-loop(the classes, once per such fit)
                numbered.append(UInt64(c))
            member_held_out_codes(MemberLabels(MEMBER_I64, numbered^), call, est, step_words, eval_codes)
        member_host_admit(plan.family, kind, mask, MEMBER_OP_FIT, call.x, call.y, MemberMatrix(), call.classes, est,
                          deferred)
        var composed = (y_there and plan.family == MEMBER_FAMILY_ENSEMBLE and call.classes == 0
                        and call.y.dtype != MEMBER_I32)
        # (lane w1108: a MultiOutputRegressor's batch is its estimators' to test, as a host batch is)
        if composed and not partial and not member_handoff_finite(plan.route, call.y):
            # (audit w1090g) A COMPOSITION'S TARGETS THAT ARE NOT FINITE take the path of a host y: a search fails the
            # folds whose fits refuse them, by its error_score, and a Pipeline's refusal is its estimator's, in that one's
            # name (ensemble/ensemble_member.mojo `_prove_nested_finite`, the fits' own tests). The door refused them
            # whole, in the composition's name, where a host y was refused fold by fold. They come home once, counted;
            # the test is the one `handed_targets` made (no launch more)
            y_home = member_handoff_home(plan.route, call.y)
            call.y = MemberMatrix(member_words_view(y_home, call.y.rows, call.y.cols).data, call.y.rows, call.y.cols,
                                  MEMBER_F32)
            y_there = False
        elif composed:
            call.y.dtype = MEMBER_F32  # (what `handed_targets` leaves of float targets)
        elif y_there and call.classes == 0:
            # (lane w1090c: a boosting kind takes a NaN in X, so only y is named there, as its host admission names it)
            # (lane w1090e, asked by the audit of lane w1090d: RANSACRegressor's X is its estimator's to test, scikit-learn
            # 1.9.1 linear_model/_ransac.py `fit`, so with a NaN in both it is y that is named)
            # (audit w1090g: targets alone. Class codes with their count, which a search's admission coded on the
            # device, `_y_stays`, are int32 words that no test reads and nothing turns into numbers)
            handed_targets(plan.route, call.x, call.y, est, y_left,
                           plan.family == MEMBER_FAMILY_GBDT or plan.family == MEMBER_FAMILY_DUMMY  # (which reads no X)
                           or (plan.family == MEMBER_FAMILY_LINEAR_EXT and kind == _Y_FIRST_KIND_RANSAC),
                           plan.family,  # (the family's own words of a non-finite y: `handed_y_words`)
                           plan.family == MEMBER_FAMILY_SURVX and kind == _SURVX_KIND_FOREST)
    # lack-b3 W-OUTLIER (lane wire-core3): RadiusNeighborsClassifier given an outlier_label (NEW word [5] 2, packed by
    # the schema): the label matched to THIS fit's classes (core/member_outlier_label.mojo) and handed to the member as
    # the fit's one-array block of (column, code) pairs; lane w743: DummyClassifier's given constant the same way. Three
    # compares for every other fit
    var outlier_pairs = List[Int32]()
    var outlier_ptrs = List[Int]()
    if ((plan.family == MEMBER_FAMILY_NEIGHBORS and record.kind == _NB_RADIUS_CLASSIFIER and len(settings) > 5
            and settings[5] == 2.0)
            or (plan.family == MEMBER_FAMILY_DUMMY and record.kind == DUMMY_KIND_CLASSIFIER
                and len(settings) > DUMMY_WORD_CONSTANT
                and settings[DUMMY_WORD_STRATEGY] == Float64(DUMMY_STRATEGY_CONSTANT)
                and settings[DUMMY_WORD_CONSTANT] != 0.0)):
        var n_out = max(len(classes), 1) if labels else max(call.y.cols, 1)
        outlier_pairs = seam_outlier_label_block(record, classes, 0 if labels else call.classes, n_out)
        outlier_ptrs.append(Int(outlier_pairs.unsafe_ptr()))
        call.arrays = Int(outlier_ptrs.unsafe_ptr())
        call.array_count = 1
    # the precomputed flag the construction read from these same named values (`_new_made`; set_params makes the
    # record again), read in place (lane LOOP-SPINE: was a String compare walk of the parameters per fit)
    if handed and plan.family == MEMBER_FAMILY_DECOMPOSITION:
        # PCA's and TruncatedSVD's fit rows read X's shape only (x_decomp/decomp_families_host_admit.mojo), of a host view:
        # the slot's shape as one, so a too small X is refused before a bad n_components wherever its words lie
        var shape = MemberMatrix(call.x.data, call.x.rows, call.x.cols)
        member_host_admit_settings(plan.family, kind, MEMBER_OP_FIT, shape, est, settings, record.precomputed,
                                   plan.route.mode, -1)
    else:
        member_host_admit_settings(plan.family, kind, MEMBER_OP_FIT, call.x, est, settings, record.precomputed,
                                   plan.route.mode, -1)
    _stage_checks(record, e, named_read, fit_e, fit_read, keywords, SCHEMA_STAGE_FIT_XY, at)
    member_host_admit_after_xy(plan.family, kind, mask, MEMBER_OP_FIT, call.x, call.y, est, settings)
    if handed:  # (lane w1132)
        member_host_handed_refuse(plan, kind, MEMBER_OP_FIT, call.x, est)
    # the sample weights, float64 (or float32) as the caller holds them, cast once (lane CORE-ADMIT: R's own
    # double -> float32 weight copy deleted), then admitted after X and y as the doors admit them
    # THE DEVICE HAND-OFF of the weights (lane w1090c; core/member_handed_y.mojo `handed_weights`): a session's
    # sample_weight lent beside its X. A kind that reads its weights in a slot (MEMBER_DEVICE_W_FIT) keeps them there,
    # admitted on the device in the host admission's words; any other fit takes host weights, so the slot comes home
    # here, once and counted. One compare for host weights in a GPU library, nothing in a CPU library
    var w_home = List[Float32]()
    if not MEMBER_ROUTE_COLUMN_HOST and call.weights.home == MEMBER_HOME_HANDOFF:
        if ((record.mask & MEMBER_DEVICE_W_FIT) != 0 and handed
                and (not partial or member_device_x(record.mask, MEMBER_OP_PARTIAL_FIT)) and call.weights.cols == 1
                and (call.flags & MEMBER_PAIRED) == 0):
            handed_weights(plan.route, plan.family, call.weights, call.x.rows)
        else:
            w_home = member_handoff_home(plan.route, call.weights)
            call.weights = MemberMatrix(member_words_view(w_home, call.weights.rows, call.weights.cols).data,
                                        call.weights.rows, call.weights.cols, MEMBER_F32)
            member_host_admit_weights(plan.family, kind, call.weights, call.x.rows)
    else:
        call.weights = member_host_cast(call.weights, False, w_held)
        member_host_admit_weights(plan.family, kind, call.weights, call.x.rows)
    if call.classes > 0:
        at.classes = call.classes
    # X's width (a max_features count), the keywords, the nested estimators (`_stage_checks`)
    _stage_checks(record, e, named_read, fit_e, fit_read, keywords, SCHEMA_STAGE_FIT_DATA, at)
    # the fit's flags (C19): the estimator's own and a union form's (packed at construction), and KernelRidge's
    # y-tested bit when its admission scanned y (spec C30)
    call.flags |= record.fit_flags  # 0 for a state not made by name
    call.flags |= kernel_family_fit_flags(plan.family)
    var options = List[Float64]()
    if keywords or fit_defaults:
        # the one reading (lane LOOP-SPINE), packed as the C path checked it (lane SFIX-BIO: a text_read str)
        var fit_packed = schema_words_read(fit_e, fit_read, True)
        swap(options, fit_packed.words)  # moved out, not copied
    if len(record.fit_words) > 0:
        # the constructor's fit_option words (C21) merged with the keywords': the generator gives the two disjoint
        # option indexes (it refuses an index both use) and each list is 0 where the other writes, so the merge is
        # their sum word by word
        while len(options) < len(record.fit_words):  # small-loop(the fit's option words, once per fit)
            options.append(0.0)
        for k in range(len(record.fit_words)):  # small-loop(the constructor's fit option words)
            # the constructor's word where it wrote one, as its BITS, never a sum (audit-p3-n-seqss SN1: 0.0 + w turned
            # a packed float32 pair whose high half is -0.0 into +0.0, quieted a signalling-NaN payload, flushed a
            # subnormal int64-bits word under FTZ / DAZ); one integer compare a word
            if bitcast[DType.uint64](record.fit_words[k]) != 0:
                options[k] = record.fit_words[k]
    if named >= 0 and len(record.fit_words) > 0 and call.classes > 0:
        # a DICT class_weight (audit-p3-m-trees SN3): its keys matched to THIS fit's classes, the table after its
        # option word (one pass over the estimator's params; nothing for a state without a dict class_weight)
        if partial and labels and len(classes) == 0:
            # a later partial_fit on labels (lane mlpseq WIRING 1, applied by lane wire-core): the dict's keys match the
            # FIRST call's classes, the record's (read in place); one compare per such fit
            _class_weight_table(e, named_read, record.labels, labels, call.classes, options)
        elif len(class_counts) > 0:
            # lane trees-multi2: a multi-output labelled fit, one class_weight dict per output (one length test for
            # every other fit given a class_weight)
            _class_weight_tables_multi(e, named_read, classes, labels, class_counts, options)
        else:
            _class_weight_table(e, named_read, classes, labels, call.classes, options)
    elif (named >= 0 and len(record.fit_words) > 0 and call.classes == 0 and not call.y.supplied()
          and plan.family == MEMBER_FAMILY_SEQUENCE and (mask & MEMBER_CAN_CLASSIFIER) != 0):
        # a STREAMED recurrent classifier (fit(source=): the source's targets are class indices the member counts,
        # `batch_source_class_scan`; the core has no classes): a DICT class_weight over the indices 0 .. K-1 its
        # integer keys reach (`_cw_stream_table`); the member applies scikit-learn's absent-key rule over the source's
        # classes. Nothing for a dict-less fit: the key scan only runs when the param holds a dict
        _cw_stream_table(e, named_read, options)
    # a DICT class_weight of a classifier whose reader packs no word for it (parity-main G19: XLinear; lane
    # core-owed-d: SGD, LogisticRegression, LinearSVC, SVC): its table by THIS fit's classes (`_cw_match`, the one
    # body), lent as the member's MEMBER_CW_GIVEN words in `call.y_given`: k float64 for the float64 readers, k float32
    # for x_linear and SGD (as origin/main's door lent them). Five compares for every other family
    # (core/member_abi.mojo `MemberCwGiven`: the one holder, a nested plan's too, so both take the same words)
    var cw_given = MemberCwGiven()
    if named >= 0 and call.classes > 0 and member_cw_given_family(plan.family):
        # a later partial_fit on labels (SGD) matches the FIRST call's classes, the record's, as the table above does
        var cw_found = False
        var cw_weights = List[Float64]()
        if partial and labels and len(classes) == 0:
            cw_found = _class_weight_given(e, named_read, record.labels, labels, call.classes, cw_weights)
        else:
            cw_found = _class_weight_given(e, named_read, classes, labels, call.classes, cw_weights)
        if cw_found:
            cw_given.set(cw_weights^, member_cw_given_wide(plan.family))
            cw_given.lend(call)
    if named >= 0 and e.classes_option >= 0 and call.classes > 0:
        # spec C42 (C33's data_words): the class count of a labelled fit into its fit option word (HighlyVariable-
        # Genes' batch count); the member's reading of it is pass 2's
        while len(options) <= e.classes_option:  # small-loop(the fit's option words, once per fit)
            options.append(0.0)
        options[e.classes_option] = Float64(call.classes)
    if fwd_at >= 0 and len(fwd_words) > 0:
        # lane wiring-core (G01 W1): the forwarded keywords' words after the method's own: [count, words...] at word
        # `fwd_at` (the method's own option count), read by the META FIT (core/ensemble_member.mojo `_fit_rfe`)
        if len(options) > fwd_at:
            raise Error("ValueError: mojolearn core: " + e.name + ".fit: " + String(len(options)) + " option words, "
                + "more than the method's own " + String(fwd_at) + ": no place for the forwarded fit keywords")
        while len(options) < fwd_at:  # small-loop(the method's own option words: one)
            options.append(0.0)
        options.append(Float64(len(fwd_words)))
        for k in range(len(fwd_words)):  # small-loop(the nested fit's option words, once per fit)
            options.append(fwd_words[k])
    var told_scorer = False  # (lane w1068) a boosting classifier whose early stopping reads a scorer of its labels
    if named >= 0 and plan.family == MEMBER_FAMILY_GBDT:
        told_scorer = call.classes > 0 and member_scorer_given(e, named_read.finals)
        # (lane w1056) a boosting class's monotone constraint given as a dict keyed by COLUMN NAMES: each name's
        # column among THIS fit's feature names (the C entry keeps them on the record before a Gbdt fit,
        # capi/mojolearn_core_capi.mojo `_feature_names_before_fit`), as the fit's option words behind `eval_at`'s
        # (core/member_fit_names.mojo; refused there in scikit-learn's words when X has no names or not that one).
        # One family compare a fit for every other family; one parameter lookup a Gbdt fit
        member_fit_name_words(e, named_read.finals, record.feature_names, options)
    if len(step_words) > 0:
        if (call.flags & MEMBER_FIT_OPTIONS) != 0:  # (core/member_fit_arrays.mojo: some given as arrays by name too)
            step_words.extend(member_label_words_read(MemberMatrix(call.params, call.param_count, 1, MEMBER_F64)))
        step_words.extend(options.copy())  # (they stand first: core/meta_words.mojo `meta_told_given`)
        options = step_words^
    if member_label_texts_asked(plan.family, settings) and len(classes) == 1:
        # UMAP(target_metric='string') measures the texts of its labels: they are told as a meta-estimator tells a nested
        # fit (core/label_values.mojo), before its option words. One family compare for every other family
        var texts = label_values_group(member_label_texts(classes[0]))
        texts.extend(options.copy())
        options = texts^
    var selects_partial = (labels and partial and plan.family == MEMBER_FAMILY_ENSEMBLE
                           and record.kind == META_RFE_CLASSIFIER)  # lane w1107: SelectFromModel.partial_fit
    if (multi_partial or selects_partial) and len(record.nested_keys) > 0 and member_nested_class_dict(
            record.nested_keys[0], record.nested_values[0]).kind == SCHEMA_VALUE_DICT:
        # a MultiOutputClassifier's, or a SelectFromModel's, partial_fit over an estimator with a class_weight dict, whose keys are labels: each
        # output's are told as a meta-estimator tells a nested fit (ensemble/ensemble_member.mojo `_partial_tables`), the
        # first call's or the record's, as a direct call's dict is matched to them above. One Bool for every other fit
        var told = List[Float64]()
        for j in range(len(classes) if len(classes) > 0 else len(record.labels)):  # small-loop(the outputs)
            told.extend(member_label_values(classes[j]) if len(classes) > 0 else member_label_values(record.labels[j]))
        options = label_values_group(told)  # (the method has no option word of its own)
    if len(options) > 0:
        var one_at = member_label_one_at(plan.family, record.kind)
        if one_at > 0 and len(options) == one_at and options[one_at - 1] != 0.0:
            # its `scoring` (lane w708a; LogisticRegressionCV's, lane w999), the last of its own option words: the label
            # words follow it (core/member_label_one.mojo). A fit on bare class codes (lane w708b): the codes are its labels
            options.extend(member_label_words(classes, call.classes))
        call.flags |= MEMBER_FIT_OPTIONS  # the member reads its option words for this one fit
        call.params = Int(options.unsafe_ptr())
        call.param_count = len(options)
    var label_words = List[Float64]()
    if (plan.family == MEMBER_FAMILY_ENSEMBLE or told_scorer) and call.classes > 0 and call.labels_told.rows == 0:
        # (lane w1068: HistGradientBoostingClassifier's `scoring` reads them itself)
        # (lane w708c) a classifier meta-estimator hands its label words down to a nested linear classifier with a
        # `scoring` (core/member_label_one.mojo). Its fit-time admission says them first when it encoded the labels
        # (core/member_state_ops.mojo). Three compares for every other family, a scan of the classes for a META's fit
        label_words = member_label_words(classes, call.classes)
        call.labels_told = MemberMatrix(Int(label_words.unsafe_ptr()), len(label_words), 1, MEMBER_F64)
    if keywords:
        # lane dist-train W-4 (wired by genfix4): the fit's keywords that have no option word ("ignored" params with no
        # pack: Sequential.fit devices / logical_shards / checkpoint_every / checkpoint_path, read by
        # sequence/sequential_member.mojo _FV_*) reach the member as the reader's FINALS of the fit method, in its
        # order (`fit_read`, read once above; the same block an admit method gets, without MEMBER_VALUES_GIVEN). A fit
        # without keywords keeps values 0 (every final reads NONE: its default). No copy: the finals are lent by
        # pointer for this one call, `fit_read` named again after it
        call.values = Int(fit_read.finals.unsafe_ptr())
        call.value_count = len(fit_read.finals)
    member_host_sparse_dst_open(call, sp_held)  # a fit_transform whose result has X's structure (one Bool otherwise)
    var said = MEMBER_DTYPE_UNSAID
    if call.fit_output != 0 and _out_wide(call.dst, False):
        # a float64 / int64 fit output (LocalOutlierFactor / OneClassSVM fit_predict: int64 labels): the member's
        # own dtype of the operation it writes, once per such fit (lane cfix-shared, the fit side of cfix-a's fix)
        said = _member_said(plan, call.state, call.fit_output, call.x.cols, call.y.cols if call.y.given() else 0,
                            max(call.classes, 0))
    var sink = _out_open(call.dst, False, said, call.fit_output != 0
                         and member_present_asked_dtype(plan.family, record.kind, record.fit_words, call.fit_output) >= 0)
    call.dst = sink.member
    # the array parameters lent as the member's auxiliary words (spec 2.5, lane R1 READER-3): the record's own copy,
    # by pointer, for this fit; a state with none pays one length test
    _aux_lend(record, call)
    if (call.fit_output == MEMBER_OP_PREDICT and named >= 0 and e.role == SCHEMA_ESTIMATOR_FORECASTER
            and _has_stage(e, SCHEMA_STAGE_CALL)):
        # forecast(y, h) = fit(y).predict(h): the predict's call-stage refusal is raised before the output is
        # computed, as Python's predict raises it (lane P3-M-FCST SN4); one compare on every other fit
        var early_at = at.copy()
        early_at.n_samples_fit = at.n_samples
        schema_check_given(e, named_read, SCHEMA_STAGE_CALL, True, early_at)
    if call.dst_count == 2 and call.fit_output != 0:
        # lane lack-b2 W4 (lane wire-core2): a fit_transform with TWO outputs (PLS: x_scores into dst, y_scores into
        # the second, through mojolearn_member_call_named op FIT with n_dst 2): the second is written by the member
        # into `call.weights` under MEMBER_PAIRED (`second_in_weights`, as PLS transform's), float32 row-major dense
        # (the caller's own words: refused otherwise, no conversion buffer). One compare for every other fit
        _fit_second_pair(e, call)
    elif call.fit_output != 0 and named >= 0 and (call.flags & MEMBER_PAIRED) == 0:
        # (rt-classical) a two-output fit_transform given ONE dst (mojolearn_member_fit's fit_output, or call_named with
        # n_dst 1): refused in the C API's words before the member, which answered "a PLSRegression member has no
        # transform". One pass over the estimator's methods per fit with a fit output; none for a plain fit
        _fit_second_missing(e, call)
    # TargetEncoder's cv as a splitter or explicit folds (lane parity-large-a, G06; core/prep_target_splits.mojo): the
    # splits of this fit_transform's rows as MEMBER_SPLITS_GIVEN rows, held in this frame through the fit. One family
    # compare for every other fit
    var splits_held = PrepSplitsHeld()
    if plan.family == MEMBER_FAMILY_PREP and call.fit_output == MEMBER_OP_TRANSFORM and named >= 0:
        _ = seam_prep_target_splits(record, call, est, splits_held)
    elif ((plan.family == MEMBER_FAMILY_XLINEAR or plan.family == MEMBER_FAMILY_LINEAR_EXT
            or plan.family == MEMBER_FAMILY_COVARIANCE) and named >= 0
            and operation == MEMBER_OP_FIT and (len(record.cv_spec) > 0 or len(record.fold_test_ends) > 0)):
        # lane w734: GraphicalLassoCV's splits (covariance/covariance_member.mojo `_glasso_splits`), of X alone
        # lane w550-a4: the LinearExt CV classes (OrthogonalMatchingPursuitCV, MultiTaskElasticNetCV,
        # MultiTaskLassoCV) take their splitter's splits the same way (x_linear/linext_member.mojo `_folds_of`)
        # lane doors-meta P4: RidgeCV / LassoCV / ElasticNetCV / LogisticRegressionCV given a splitter (its spec copied
        # at construction) or explicit folds (mojolearn_estimator_folds): the splits of THIS fit's rows, by the same
        # body (the splitter's plans over the class codes or the targets), as MEMBER_SPLITS_GIVEN rows the member's
        # split path reads (x_linear/xlinear_member.mojo), as the deleted door's `_xl_cv_spec` / `_xl_listed` /
        # `_xl_cv_splits` made them (e8b04101e1^ bindings/member_xlinear_boundary_door.mojo:279, :326;
        # x_linear_cv_unpack.mojo:93). An integer cv or None: two length tests, nothing else
        _ = seam_prep_target_splits(record, call, est, splits_held)
    # lane doors-device (D9): IsolationForest's device plan of the process (MOJOLEARN_IFOREST_DEVICE_COUNT > 1, no plan
    # bound by a cooperative caller) handed to the member as `call.devices`, as the old GPU door handed it
    # (bindings/member_isolation_forest_boundary_door.mojo:303-310); the member keeps it for every run of the state.
    # One family compare for every other fit; one plan read per IsolationForest fit on a GPU column
    var if_devices = List[Int]()
    if plan.family == MEMBER_FAMILY_ISOLATION_FOREST and call.device_count == 0:
        if_devices = member_host_iforest_devices()
        if len(if_devices) > 1:
            call.devices = Int(if_devices.unsafe_ptr())
            call.device_count = len(if_devices)
    # lane doors-device (P1): the caller-held resident scope's offer of X / y / weights, after every cast (the member
    # sees these very views). doors-device-audit: outside every caller-held scope one named-slot probe and one atomic
    # load (`resident_offer_scope`); inside one, the door's own buffers of this call are named (stamped whole: their
    # addresses are reused by the next call's copies) and the caller's get the constant-time sample stamp
    var offered = False
    var offer_scope = resident_offer_scope(call)
    if offer_scope != MEMBER_SCOPE_NONE:
        var held: List[Int] = [Int(x_held.unsafe_ptr()), Int(xg_held.unsafe_ptr()), Int(y_held.unsafe_ptr()),
                               Int(yg_held.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(w_held.unsafe_ptr()),
                               Int(sp_held.dense.unsafe_ptr())]
        # PLS' paired fit writes call.weights: y and weights are offered only when they are inputs
        offered = resident_offer(call, offer_scope, (call.flags & MEMBER_PAIRED) == 0, held)
    try:
        _ = member_call(plan.member, operation, call)
        if member_host_sparse_retry(call, sp_held, plan.family):
            _ = member_call(plan.member, operation, call)  # naive Bayes' NB_CSR_DENSIFY: the dense X (lane sparse)
    except error:
        call.labels_told = MemberMatrix()  # a refused fit's call names no words of this frame
        if offered:
            resident_withdraw(call)
        if deferred:
            member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
        if meta_proof:
            _meta_nonfinite_refuse(error, record)
        # a member that does not know the caller's class names it `{estimator}` in its FIT refusals too (the
        # forecasters: lane w754; only `_apply` put the name in)
        raise Error(_fit_weights_unread(e, operation, call, est, schema_class_named(String(error), est)))
    if offered:
        resident_withdraw(call)  # the call names no scope past this fit (a reused call is offered afresh)
    _ = len(if_devices)  # read by the member through `call.devices` during FIT (D9): alive past it
    if len(if_devices) > 1:
        call.devices = 0  # the list ends here: the call no longer names it (the member copied the ids at FIT)
        call.device_count = 0
    _ = len(eval_codes.own)  # read by the member through `call.eval_y` during FIT: kept alive past it (W4)
    _ = len(eval_codes.steps)  # (and those of a Pipeline's further steps, through its option words)
    _ = len(eval_codes.numbers)
    _ = cw_given.count()  # read by the member through `call.y_given` during FIT (parity-main G19): alive past it
    call.labels_told = MemberMatrix()  # the call no longer names the words below, which the member read during FIT
    _ = len(label_words)  # the owner, named after the last use of its address
    _ = len(fit_read.finals)  # read by the member through `call.values` during FIT (dist-train W-4): alive past it
    call.values = 0
    call.value_count = 0
    # The member holds THIS fit from here on (lane AUDIT-STATE): what the record keeps of it is put into `kept` now,
    # before any step below can raise, so the owner's record never describes the previous fit of a refitted member.
    kept.cleared = False  # decision (p): the refit was not refused
    if labels and len(classes) > 0:
        kept.labels_set = True
        swap(kept.labels, classes)  # the one encoded class list, for the record (no copy); a later partial_fit
                                    # batch encodes none and the record's classes stand
    elif (mask & MEMBER_CAN_CLASSIFIER) != 0 and not partial and not labels:
        kept.labels_set = True  # a refit on codes: the state's older labels go (kept.labels is empty)
    # whether the core's cast copied the fit's input (input_copied_ / fortran_copied_, SCHEMA_ATTR_FIT_COPIED; lanes
    # M-NB SN4, M-SVM SN3, M-FCST SN5, M-XDEC G3): X's held copy, or y's for a fit without X (a forecaster's series)
    kept.copied_set = True
    kept.copied = len(x_held) > 0 or (not x_given and len(y_held) > 0)
    if sp_held.form == SPARSE_HELD_DENSE:
        kept.dense_copy = member_sparse_copy_text(sp_held)  # lane w1092c: said after the fit, never silent
    if named >= 0 and (x_given or not partial) and member_host_shape_from_fit(plan.family):
        # (lane w735: a partial step given no X, Birch.partial_fit(), saw no shape: the one kept stands)
        # the fitted shape of a family with no shape reading of its own (lane PASS2-WIRE: n_features_in_,
        # n_outputs_, n_classes_ by name), the shape this fit saw; once per fit of those families only
        var features = call.x.cols if call.x.cols > 0 else 0
        if call.x.steps > 0 and features % call.x.steps == 0:
            features = features // call.x.steps
        if (mask & MEMBER_X_FP_WORDS) != 0 and plan.family == MEMBER_FAMILY_GP:
            # w31-pa (box run 0098, parity_a tail4 row 25: a GPR(TanimotoKernel) on (32, 8) packed uint8 rows answered
            # n_features_in_ 8): a GP Tanimoto state reads UNSIGNED words as packed bits, one feature per bit
            # (gaussian_process/gp_member.mojo `_fp_words_in`), so its fitted width is the bit count; signed words and
            # bools are one feature a column. w49-native (wave49-core-causes entry 4, job 0104 every adapter):
            # SVC(kernel='tanimoto') and the k-NN fingerprint metrics keep the PACKED width (n_features_in_ = bytes per
            # row, as their refusal counts them). Two compares otherwise
            var word = call.x.dtype & 255
            var item = 1 if word == MEMBER_U8 else (2 if word == MEMBER_U16 else (4 if word == MEMBER_U32 else (
                8 if word == MEMBER_U64 else 0)))
            if item > 0:
                features = features * item * 8
        var outputs = call.y.cols if call.y.given() else 0
        var fitted: List[Int] = [features, outputs, call.classes if call.classes > 0 else 0]
        kept.shape_set = True
        swap(kept.shape, fitted)
    # THE CALL STAGE (spec C11): checked ONCE after the member's fit, against the fitted rows (a check of the named
    # values alone: no member call); its refusal is kept and raised by the state's next non-fit call (one compare on
    # that call's path), as Python refuses at the first predict / transform / kneighbors. Every fit that reached the
    # member sets the refusal ("" none), so a refusal an earlier fit left (below) goes with the next fit.
    var refusal = String("")
    if named >= 0 and _has_stage(e, SCHEMA_STAGE_CALL):
        var fitted_at = at.copy()
        fitted_at.n_samples_fit = at.n_samples
        if not _has_scoped_call(e):
            try:
                schema_check_given(e, named_read, SCHEMA_STAGE_CALL, True, fitted_at)
            except error:
                refusal = String(error)
        else:
            # PER-METHOD CALL STAGE (M-NBR SN5): a call-stage param with `call_ops` is checked ALONE and its refusal
            # kept for its methods only (NearestNeighbors' radius by radius_neighbors, never by kneighbors); the
            # others keep today's rule (their first refusal, every non-fit call). Once per fit of such an estimator
            _call_stage_scoped(e, keys, values, fitted_at, refusal, kept)
    kept.refusal_set = True
    swap(kept.refusal, refusal)
    # the fit output into the caller's dst (its sink never decodes labels: opened with labels False)
    _out_close(sink, kept.labels)
    # (`dst_minted`: the core's own buffers kept as RESULT fields, published once at their mint: not read here)
    # (a sparse SAME output asked as a RESULT, `sp_held.result_sink`: its bytes become the minted "data" field, too)
    if not sink.convert and not call.dst_minted and sp_held.result_sink == 0:
        member_publish_view(sink.caller)  # written by the member itself: the one NaN word (a converted one already is)
    if call.dst_count == 2 and call.fit_output != 0 and (call.flags & MEMBER_PAIRED) != 0 and not call.dst_minted:
        member_publish_view(call.weights)  # a two-output fit_transform's second dst (`_fit_second_pair`), the same
    member_host_sparse_dst_close(sp_held)  # a SAME output's values and structure (lane sparse; one Bool otherwise)
    # THE LIFETIME RULE. The forecast members answer MEMBER_BORROWS_FIT state-exactly (only while a series-major fit
    # borrows: lane PASS2-WIRE, afam2-g W5, so a meta path that never borrows holds no gathered block), so they are
    # asked again AFTER the fit (one metadata call per fit of those two families); every other family's mask is
    # kind-exact and the one read before the fit answers (two compares, no call)
    try:
        var borrows = (mask & MEMBER_BORROWS_FIT) != 0
        if plan.family == MEMBER_FAMILY_FORECAST or plan.family == MEMBER_FAMILY_FORECAST_SEQ:
            borrows = (member_host_mask(plan, call.state) & MEMBER_BORROWS_FIT) != 0
        if borrows:
            var held = MemberCall(plan.route, call.state)
            held.flags = MEMBER_EXPORT_OWN
            _ = member_call(plan.member, MEMBER_OP_EXPORT, held)
    except error:
        # the fitted state may still read the caller's arrays, which go when this call returns: every later non-fit
        # call of the state is refused (the kept call refusal) until a fit succeeds (lane AUDIT-STATE)
        kept.refusal = ("RuntimeError: mojolearn core: " + est + " was fitted but could not take its own copy of the "
            + "training arrays (" + String(error) + "): fit it again before using it")
        raise error^
    _ = len(x_held)  # the cast X, y and weights, the codes and the options are read through call's views and
    _ = len(y_held)  # addresses: keep them alive past the FIT and the own
    _ = len(y_left)  # (lane w1090: the slots of a y on the device, or that y brought home; lane w1198: a validation's too)
    _ = len(y_home)
    _ = len(w_home)  # (lane w1090c: weights in a slot brought home for a fit that reads them on the host)
    _ = len(xg_held)
    _ = len(yg_held)
    _ = len(w_held)
    _ = len(codes)
    _ = len(class_counts)  # a multi-output fit's class counts, read through call.class_counts by the FIT (labels-2d)
    _ = len(splits_held.rows)  # TargetEncoder's given splits, read through call.column_index by the FIT
    _ = len(options)
    _ = step_given.count()  # a Pipeline's steps' row weights, read by its fit where this keeps them (their address in `options`)
    _ = len(seq_block.ptrs)  # a recurrent fit's cast array block (lane wire-core3): read through call.arrays
    _ = len(seq_block.dtypes)
    _ = len(seq_block.casts)
    _ = len(seq_block.codes)
    _ = len(outlier_pairs)  # the radius classifier's (column, code) block (W-OUTLIER): read through call.arrays
    _ = len(outlier_ptrs)
    _ = sp_held.form  # its CSR, dense copy and record are read through call's views: alive past the FIT
    _ = fit_blank.family  # `fit_e` reads it through `fit_at` (no keywords): keep it alive past every read
    _ = blank.family  # `e` may read it through `e_at` (a state not made by name): keep it alive past every read


def member_host_fit(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
                    fit_values: List[SchemaValue], mut kept: MemberFitKept) raises:
    """Cast (`member_host_cast`), admit, encode numeric labels (`call.classes` MEMBER_CLASSES_LABELS), FIT (its
    output in the caller's dtype and layout), then make the fitted state own what it would otherwise read from the
    caller's arrays. A state made BY NAME (lane CAPI, the staged schema; `record.index` >= 0) runs its named
    parameters' fit stages where the Python surface raises them (core/member_schema_types.mojo SCHEMA_STAGE_*): FIT
    before any data, FIT_XY after X and y, FIT_DATA after the weights; `fit_keys` / `fit_values`: the fit method's
    keywords (lane CORE-ADMIT; none: nothing is added), checked at their stages after the constructor's and handed
    to the member as its option words (MEMBER_FIT_OPTIONS); a state not made by name takes no keywords. `kept`
    receives what the fit changed in `record`, also when this raises after the member's own FIT (`_fit_steps`): the
    owner keeps it (`MemberSchemaRecord.keep_fit`) on BOTH paths. Nothing here runs on a predict."""
    _fit_steps(plan, record, call, fit_keys, fit_values, MEMBER_OP_FIT, kept, List[SchemaValue]())


def member_host_partial_fit(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                            fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept) raises:
    """PARTIAL_FIT of a state (lane PASS2-WIRE: the C library's mojolearn_member_fit with MOJOLEARN_OP_PARTIAL_FIT,
    the Mojo API's `Member.update`): one more batch over the state, after the same casts, admission, weights and
    (a state made by name) fit stages as `member_host_fit`, with the partial_fit method's keywords; a partial_fit
    the C path does not serve yet (its c_pending) is refused first. y is a classifier's class codes with their count,
    or its labels (MOJOLEARN_CLASSES_LABELS): every batch coded against the FIRST call's classes, scikit-learn's
    `classes=` travelling as the partial_fit keyword `classes` of an estimator whose partial_fit lists it
    (core/member_partial_classes.mojo; lanes M-NB, M-MLPSEQ). `kept` receives what it changed, as `member_host_fit`'s
    does."""
    # partial_fit's classes= is read by core/member_partial_classes.mojo, not by the schema's keyword reader, for an
    # estimator whose partial_fit lists it (SCHEMA_INPUT_CLASSES); any other estimator's reader refuses it as an
    # unexpected keyword, as Python does. A call without keywords pays one length test
    var given = List[SchemaValue]()
    if (len(fit_keys) > 0 and record.index >= 0 and member_partial_classes_named(fit_keys)
            and member_partial_takes_classes(schema_estimator_ref(record.index)[])):
        var rest_keys = List[String]()
        var rest_values = List[SchemaValue]()
        member_partial_classes_split(fit_keys, fit_values, rest_keys, rest_values, given)
        _fit_steps(plan, record, call, rest_keys, rest_values, MEMBER_OP_PARTIAL_FIT, kept, given)
        return
    _fit_steps(plan, record, call, fit_keys, fit_values, MEMBER_OP_PARTIAL_FIT, kept, given)


def member_host_fit_on_twin(plan: MemberPlan, fit_output: Int) -> Bool:
    """(lane w707a) Whether a RESULT fit runs on an unfitted TWIN and leaves the state as it was: the decision trees'
    `cost_complexity_pruning_path` (core/schema/tree.json, fit_output SCORE_SAMPLES, which no fit of the family writes),
    scikit-learn's `clone(self).set_params(ccp_alpha=0.0).fit(X, y, sample_weight)`. Two compares per RESULT fit."""
    return plan.family == MEMBER_FAMILY_TREE and fit_output == MEMBER_OP_SCORE_SAMPLES


def _fit_result_on_twin(record: MemberSchemaRecord, mut call: MemberCall, fit_keys: List[String],
                        fit_values: List[SchemaValue], mut result: List[ResultArray]) raises:
    """`member_host_fit_result` of a method `member_host_fit_on_twin` names: a new state of the record's own named
    values but `ccp_alpha` (0.0, its default), fitted on the call's X, y and weights, its out_blocks copied into
    `result`, then freed. Nothing of the caller's state or record changes. One NEW, one FIT and one FREE a call."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    for k in range(len(record.keys)):  # small-loop(the state's given named values, once per such call)
        if record.keys[k] == "ccp_alpha":
            continue
        keys.append(record.keys[k])
        values.append(record.values[k].copy())
    var twin = member_host_new_named(record.index, keys, values)
    if len(record.kept_arrays) > 0:
        twin.record.keep_arrays_of(record)  # as `member_host_clone`: the twin reads the same owned words
    var state = call.state
    var route = call.route
    call.state = twin.state
    call.route = twin.plan.route
    var kept = MemberFitKept()
    try:
        _fit_steps(twin.plan, twin.record, call, fit_keys, fit_values, MEMBER_OP_FIT, kept, List[SchemaValue]())
        ref e = schema_estimator_ref(record.index)[]
        for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per such call)
            ref method = e.methods[i]
            if (method.op == MEMBER_OP_FIT and method.fit_output == call.fit_output
                    and method.output == SCHEMA_OUTPUT_RESULT):
                _ = _result_exports(twin.plan, kept.labels, call.state, method, result, twin.record)
                break
    finally:
        call.state = state
        call.route = route
        var free = MemberCall(twin.plan.route, twin.state)
        try:
            _ = member_call(twin.plan.member, MEMBER_OP_FREE, free)
        except:
            pass  # best effort: the path (or its refusal) is the caller's


def member_host_fit_result(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                           fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept,
                           mut result: List[ResultArray], stays: Bool = False) raises:
    """(`stays`, lane w1150: the caller, a Session, keeps answers on the device.)
    THE FIT SIDE OF A RESULT METHOD (audit-p3-m-trees SN2; RandomTreesEmbedding.fit_transform, whose width is known
    only after the fit): `member_host_fit` with the method's `call.fit_output` and NO dst (the member keeps the output
    as its export block), then each of the method's `out_blocks` copied once into a `ResultArray` appended to `result`
    (as `member_host_call` copies a non-fit RESULT). The C library's mojolearn_member_call_named sends op FIT here
    only for a method the record lists (`record.returns_result(MEMBER_OP_FIT, fit_output)`). Once per such fit."""
    if not record.named():
        raise Error("ValueError: mojolearn core: a fit's RESULT is read by the schema: make the state by name")
    if call.dst.given():
        raise Error("ValueError: mojolearn core C API: " + record.name + "'s fit output is a RESULT (its size is "
            + "known after the fit): pass no dst")
    if member_host_fit_on_twin(plan, call.fit_output):
        _fit_result_on_twin(record, call, fit_keys, fit_values, result)
        return
    # (lane w520-s4a) RandomTreesEmbedding(sparse_output=True).fit_transform: the member appends the CSR result itself
    # (as its transform does), so the dense embedding block is left out; one family compare for every other fit
    var csr = member_host_csr_asked(plan, record, call.fit_output, call.state)
    if csr:
        call.result_sink = Int(MutPointer(to=result))
    try:
        _fit_steps(plan, record, call, fit_keys, fit_values, MEMBER_OP_FIT, kept, List[SchemaValue]())
    finally:
        call.result_sink = 0
    # (lane w1150) a forecaster's intervals, made in slots by its fit: `_result_exports` asks for the slot, as a
    # predict_interval's caller does. Two compares a fit whose outputs are a RESULT
    # (lane w1180: a Croston model's too)
    var there = stays and (plan.family == MEMBER_FAMILY_FORECAST_SEQ or plan.family == MEMBER_FAMILY_FORECAST_X)
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per such fit)
        ref method = e.methods[i]
        if method.op != MEMBER_OP_FIT or method.fit_output != call.fit_output or method.output != SCHEMA_OUTPUT_RESULT:
            continue
        if csr:
            _csr_appended(plan, record, call.fit_output, result)
            member_present_mark(method, (1 << len(method.out_blocks)) - 1, result)  # the dense outputs left out
            return
        # the labels of THIS fit (kept, not yet in the record) when it encoded some (lane core-labels-out)
        var left_out = 0
        if kept.labels_set:
            left_out = _result_exports(plan, kept.labels, call.state, method, result, record, 0, there)
        else:
            left_out = _result_exports(plan, record.labels, call.state, method, result, record, 0, there)
        member_present_mark(method, left_out, result)  # the outputs left out, marked absent ("@present")
        return


def member_host_fit_sparse_result(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                                  fit_keys: List[String], fit_values: List[SchemaValue], mut kept: MemberFitKept,
                                  mut result: List[ResultArray]) raises:
    """A FIT OUTPUT OF A SPARSE X ANSWERED AS A RESULT (lane sparse2, WIRE_WAVE1_CONTRACT.md A3.6: HighlyVariableGenes'
    fit_transform of a CSR X, whose kept columns are a CSR matrix of a new structure): `member_host_fit` with the
    call's `fit_output`, NO dst and `call.result_sink` = `result`; the member appends the fields data / indices /
    indptr / shape (core/sparse_result.mojo) and the door's C60 rule checks the method is one of "output": "csr"
    (core/member_host_sparse.mojo). The C library's mojolearn_member_call_named sends op FIT here for a sparse X
    (MOJOLEARN_LAYOUT_SPARSE) with n_dst 0 and a result. Once per such fit; no other caller pays anything."""
    if not record.named():
        raise Error("ValueError: mojolearn core: a fit's RESULT is read by the schema: make the state by name")
    if call.dst.given() or not sparse_given(call.x):
        raise Error("ValueError: mojolearn core C API: " + record.name + "'s fit output of a sparse X is a RESULT: "
            + "pass a sparse X, no dst and a result")
    call.result_sink = Int(MutPointer(to=result))
    _fit_steps(plan, record, call, fit_keys, fit_values, MEMBER_OP_FIT, kept, List[SchemaValue]())
    call.result_sink = 0
    _ = len(result)  # appended to by the member through `call.result_sink`


# ---- one operation over a fitted state


def member_host_apply(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                      x_inout: Bool = False) raises:
    """Cast (`member_host_cast`), admit `operation`'s x (and y), then run it; its output in the caller's dtype and
    layout. A classifier fitted on numeric labels predicts labels (PREDICT) and takes SCORE's y as labels (a label
    the fit did not see is a miss). (The call with keywords, several outputs or a RESULT: `member_host_call`.)"""
    # the call-stage words the record keeps (spec C22), read in place; no second output (lane R1 READER-3: the body
    # is `_apply`, shared with `member_host_call`: an existing caller does the same work as before)
    # P9 (lane doors-data; audit doors-data F): copy=False writes back only into an X the caller marked writable
    # (MOJOLEARN_ARRAY_INOUT on x_dtype, `x_inout`): one Bool for every other call, nothing built
    _apply(plan, record, operation, call, record.call_words, MemberMatrix(), -1, False, False,
           x_inout and _copy_false(plan, record, operation, List[String](), List[SchemaValue]()))


def _pending_refuse(record: MemberSchemaRecord, operation: Int, query: Int) raises:
    """A method the C path does not serve yet (spec C27: the method's c_pending words) or that does not exist under
    the state's settings (`available_when`), refused in its words before anything of the call is read. A state with
    no such method pays one length test."""
    if len(record.pending_ops) > 0:
        for k in range(len(record.pending_ops)):  # small-loop(the pending methods of one estimator)
            if record.pending_ops[k] == operation and record.pending_queries[k] == query:
                raise Error(record.pending_texts[k])


def _query_said(plan: MemberPlan, record: MemberSchemaRecord, call: MemberCall, operation: Int,
                query: Int) raises -> Int:
    """The dtype a FAMILY QUERY with a wide dst is written in (`_apply`; lanes M-SVM SN1 and audit-p3-m-nb SN7, one
    text): the member's own dtype of the method its schema sizes it as (`size_op`), else the schema method's own
    float64 / int64 output dtype, else MEMBER_DTYPE_UNSAID (the float32 / int32 view). A state not made by name:
    unsaid. Once per query call with a wide dst; a float32 / int32 dst never reaches it."""
    if not record.named():
        return MEMBER_DTYPE_UNSAID
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per wide query call)
        ref m = e.methods[i]
        if m.op != operation or m.query != query:
            continue
        if m.size_op >= 0:
            var sized = _member_said(plan, call.state, m.size_op, call.x.cols, call.y.cols if call.y.given() else 0)
            if sized != MEMBER_DTYPE_UNSAID:
                return sized
        if m.output_dtype == MEMBER_F64 or m.output_dtype == MEMBER_I64:
            return m.output_dtype
        return MEMBER_DTYPE_UNSAID
    return MEMBER_DTYPE_UNSAID


def _write_back(x: MemberMatrix, dst: MemberMatrix, cast: Bool):
    """P9 (lane doors-data): a scaler's copy=False result written into the caller's X when X is a dense row-major
    host float32 matrix of the output's shape the core read in place (not cast: a cast X is a copy, as numpy's copy=
    False keeps a converted array a copy). One copy of the output, once per such call. Reached only for an X the
    caller marked WRITABLE (MOJOLEARN_ARRAY_INOUT on mojolearn_member_call / _call_named's x_dtype; audit doors-data
    F): every other X is const and never written (capi/mojolearn_core.h)."""
    if cast or not x.given() or x.home != MEMBER_HOME_HOST or x.dtype != MEMBER_F32 or x.offset != 0:
        return
    if x.rows > 1 and x.stride != x.cols:
        return
    if dst.data == 0 or dst.data == x.data or dst.rows != x.rows or dst.cols != x.cols or (dst.dtype & 255) != MEMBER_F32:
        return
    if (dst.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and x.rows > 1 and x.cols > 1:
        return
    if dst.rows > 1 and dst.stride != dst.cols:
        return
    var n = x.rows * x.cols
    if n > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.data),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.data), count=n)


def _copy_false(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, keys: List[String],
                values: List[SchemaValue]) -> Bool:
    """P9 (lane doors-data; the deleted door preprocessing_input_pyapi_door.mojo:162 `scaler_snapshot_write_back`): a
    scaler's transform / inverse_transform with copy=False, the call's keyword, or (None / not given) the
    constructor's: the result is written back into the caller's X. One family compare for every other call; a scan
    of the call's keywords and the record's named values (a handful) for a scaler's transform only."""
    if plan.family != MEMBER_FAMILY_SCALER or (operation != MEMBER_OP_TRANSFORM
                                              and operation != MEMBER_OP_INVERSE_TRANSFORM):
        return False
    for k in range(len(keys)):  # small-loop(the call's keywords: a handful)
        if keys[k] == "copy" and values[k].kind == SCHEMA_VALUE_BOOL:
            return values[k].integer == 0
    for k in range(len(record.keys)):  # small-loop(the state's named values: a handful)
        if record.keys[k] == "copy" and record.values[k].kind == SCHEMA_VALUE_BOOL:
            return record.values[k].integer == 0
    return False


def _applied(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
             options: List[Float64], second: MemberMatrix, second_dtype: Int, pending_checked: Bool,
             second_in_weights: Bool = False, in_place: Bool = False) raises:
    """THE ONE BODY of a non-fit call (`member_host_apply`, `member_host_call`): `options` the call's option words
    (the record's call words, merged with the method's keywords by `member_host_call`); `second` the caller's second
    output (rows 0: none), which the member writes into `call.y` in `second_dtype` (the schema's dtype of output 1:
    C_LIBRARY_PASS3_SPEC.md 2.6, the form its queries write their second array: kneighbors' indices, GP's std). A
    method without X (the record's `no_x`, spec 2.6) skips X's cast and admission when the caller gives no X."""
    # the state's record (core/member_schema_state.mojo), held by its owner and read in place: its schema estimator
    # and kind, mask and class name, call-stage refusal and call words, SCORE composition, the methods the C path
    # does not serve yet, its fit labels (lane CAPI-STATE: was a locked scan of every live state's record, a second
    # one for the labels with a copy of the classes, a metadata call for the mask and a String build for the name)
    if len(record.pending_ops) > 0 and not pending_checked:
        # a method the C path does not serve yet (spec C27: the method's c_pending words), before anything is read
        # (`member_host_call` checked it already, before the method's keywords: `pending_checked`)
        _pending_refuse(record, operation, call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1)
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if record.call_refusal.byte_length() > 0:
        # the CALL stage's refusal, kept after the fit (spec C11), or made ONCE at construction for a state with no fit
        # (a splitter, a copula, a Kalman filter: audit-p3-n-rand R1-7 = audit-p3-n-seqss SN3) or before its first fit
        # (audit-p3-n-geo S-A); {method} is the calling method's name, filled on this refusal path only
        raise Error(record.call_refusal.replace("{method}", _method_name_of(record, operation, query)))
    if len(record.call_scoped_texts) > 0:
        # a call-stage refusal scoped to some methods (M-NBR SN5: NearestNeighbors' radius by radius_neighbors only);
        # one length test for every other state
        var scoped = record.call_scoped_refusal(operation, query)
        if scoped.byte_length() > 0:
            raise Error(scoped)
    # lane lack-a: SCHEMA_SCORE_MEMBER_OR_ACCURACY keeps the member's own SCORE (and its resident fold path) unless
    # sample_weight is given; the one added compare runs once per call, only for such a state's SCORE
    # audit trees-multioutput E: a MULTI-OUTPUT labelled fit (RandomForestClassifier on rows x outputs labels) scores
    # through the composed accuracy too, where scikit-learn's `_check_targets` typing runs (multiclass-multioutput
    # refused in its words, as DecisionTreeClassifier's and the k-NN classifiers' score); one length test more, only
    # for such a state's SCORE without sample_weight
    # lane w696b: a QUERY of op SCORE (EllipticEnvelope.error_norm: a method of its own) is the member's, never the
    # composition of the estimator's `score` (it was refused "EllipticEnvelope.score() missing 1 required positional
    # argument: 'y'"). One integer compare more, only for a SCORE
    var scores = operation == MEMBER_OP_SCORE and query < 0
    if scores and record.score != SCHEMA_SCORE_MEMBER and (
            record.score != SCHEMA_SCORE_MEMBER_OR_ACCURACY or call.weights.rows > 0 or len(record.labels) > 1):
        _score_composed(plan, record, call, options)
        return
    if (scores and record.score == SCHEMA_SCORE_MEMBER and call.y.cols > 1
            and (record.mask & MEMBER_CAN_CLASSIFIER) == 0
            and member_scores_by(plan, call.state) != SCORES_ITSELF):  # (lane w1177: a `scoring` scores several targets itself)
        # a REGRESSOR whose member scores one target (MLPRegressor, the recurrent regressors: "the member scores one
        # output column; the caller predicts and runs its own multi-output R^2") given a multi-output y: the core's
        # composed R^2, uniform over the targets (scikit-learn's RegressorMixin.score), never an adapter's. Three
        # compares for every other SCORE
        _score_composed(plan, record, call, options)
        return
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var codes = List[Int32]()
    var mask = record.mask
    # (lane w696c: `scores`, not the operation: a query of op SCORE takes no y as the fit's labels either)
    var labels = (operation == MEMBER_OP_PREDICT or scores) and _labelled(record)
    # a label transformer (kind 18's C form; the member's MEMBER_LABEL_TRANSFORMER, never record.y_labels, which
    # SelectKBest's f_classif fit also sets): TRANSFORM's labels looked up, INVERSE_TRANSFORM's codes decoded
    # (audit-p3-m-prep SN3); two compares for every other state
    var label_transform = ((mask & MEMBER_LABEL_TRANSFORMER) != 0 and len(record.labels) > 0
        and (operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM))
    var given_labels = call.y  # the caller's labels as given (LabelEncoder's unseen refusal prints them)
    var label_numbers = List[Float64]()  # `call.labels_told`'s words (a scorer's score of labels the fit did not see)
    ref est = record.name
    # a method without X given none (spec 2.6; lane R1 READER-3): no X to cast or admit. A state with no such method
    # pays one length test (`no_x`); a call given X is admitted as before
    var no_x = not call.x.given() and len(record.no_x_ops) > 0 and record.no_x(operation, query)
    # X / y AS GIVEN (MEMBER_X_AS_GIVEN / MEMBER_Y_AS_GIVEN, the kind-exact mask; audit-p3-n-prophet X1, which replaces
    # audit-p3-n-split R1-5's family test): a SPLIT member reads X's row count only and y in its own dtype (a float64 y
    # is never narrowed to float32: two labels equal in float32 stay two classes), ProphetForecaster's t, Pelt's signal,
    # the survival kinds in their own dtype; no copy (its layout bit resolved: `member_host_as_given`); one AND for
    # every other state
    var xg_held = List[UInt8]()
    var yg_held = List[UInt8]()
    # A SPARSE X (lane sparse, core/member_host_sparse.mojo): the method's C60 rule, once, before the cast (one bit test
    # for a dense X)
    var sp_held = MemberSparseHeld()
    if record.index >= 0 and not no_x and sparse_given(call.x):
        member_host_sparse_x(schema_estimator_ref(record.index)[], plan.family, record.words, operation, query, call,
                             sp_held, mask)
    var caller_x = call.x  # P9 (lane doors-data): the caller's own X, written back by copy=False (`in_place` only)
    member_host_x_admit(call, mask, x_held, xg_held)
    if labels and operation == MEMBER_OP_SCORE and call.y.given() and len(record.labels) > 1:
        # a MultiOutputClassifier's labelled SCORE (audit-p3-e0b F3): each output's y column coded by its own labels
        member_labels_codes_columns(record.labels, call.y, est, codes)
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), call.y.rows, len(record.labels), MEMBER_I32)
    elif (label_transform and operation == MEMBER_OP_TRANSFORM and call.y.given() and call.y.cols >= 2
            and (call.y.dtype & 255) != MEMBER_LABELS_TEXT and est == "LabelBinarizer"):
        # LabelBinarizer's 2-D multilabel indicator y (lane parity-large-a, G06; origin/main `_lb_transform` :1155-1161):
        # the matrix cast once to float32 for the member, which answers it (fitted on an indicator) or refuses it in
        # the door's words (fitted on labels); a label transformer's y of one column pays the compares only
        call.y = member_host_cast(call.y, True, y_held)
    elif ((labels and operation == MEMBER_OP_SCORE) or (label_transform and operation == MEMBER_OP_TRANSFORM)) and (
            call.y.given()):
        member_labels_codes(record.labels[0], call.y, est, codes)
        var scorer = member_final_scorer(plan, call.state) if scores else 0
        if scorer != 0:
            # (lane w999) a `scoring` of LogisticRegressionCV, a search or an RFECV, whose metric reads the labels the fit did
            # not see too (core/member_score_labels.mojo), itself or below a Pipeline, a search, an RFE or a FrozenEstimator,
            # at any depth. One family compare for every other estimator's labelled score, one member call for a meta-estimator's
            label_numbers = member_score_numbers(record.labels[0], given_labels, codes,
                                                 msel_scorer_regression(msel_scorer_row(scorer)), est)
            call.labels_told = MemberMatrix(Int(label_numbers.unsafe_ptr()), len(label_numbers), 1, MEMBER_F64)
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), len(codes), 1, MEMBER_I32)
    elif (mask & MEMBER_Y_AS_GIVEN) == 0:
        call.y = member_host_cast(call.y, False, y_held)
    else:
        call.y = member_host_as_given(call.y, yg_held)
    # X's finite test where the Python GPU door makes it (`member_host_x_deferred`, KernelSvm's query rule; CPU column:
    # unchanged)
    var deferred = False
    if not no_x:
        # a fingerprint SVC / SVR: X is fingerprint rows, shape-checked as the door does, never scanned as float32
        # features (audit-p3-m-svm SN2'); two compares for any other state
        var fingerprint = kernel_svm_fingerprint(plan.family, record.words)
        # THE DEVICE HAND-OFF (lane w830: permutation_importance and partial_dependence give the method a slot of the
        # hand-off store): X's words are on the device, so its finite test is made there, never here
        var handed = call.x.home == MEMBER_HOME_HANDOFF
        deferred = handed or member_host_x_deferred(plan, operation) or member_host_x_deferred_kernel_svm(
            plan, operation, record.precomputed or not record.named()) or fingerprint
        call.flags |= member_host_handed_flags(plan.family, record.kind) if handed else member_host_x_flags(plan.family, deferred)
        if (plan.family == MEMBER_FAMILY_ENSEMBLE and record.kind == META_RFE_CLASSIFIER
                and (not handed or operation == MEMBER_OP_TRANSFORM)):
            # RFE and the selectors like it test X by their estimator's tag (a slot at their transform too: lane w1042)
            call.flags |= MEMBER_X_UNTESTED
        if plan.family == MEMBER_FAMILY_ENSEMBLE:
            call.flags |= MEMBER_X_NONFINITE  # nobody read this X: the trees and forests it holds look for a NaN in it
        if fingerprint:
            seam_ksvm_fp_admit_shape(call.x, est)
        elif (mask & MEMBER_X_AS_GIVEN) == 0:  # X AS GIVEN: the member admits it in its door's words (one AND)
            member_host_admit_shape(plan.family, record.kind, operation, call.x, est)
        # a forest / tree / extra-trees FAMILY QUERY (apply, staged_predict, predict_with_leaves: blocks 76-78) admits X
        # without a finite test, as Python's (bindings/trees_public_auxiliary_door.mojo:263 finite=False); the glue
        # reads X as `forest_auxiliary` does (audit-p3-m-trees SN1)
        var no_scan = query >= 76 and query <= 78 and (plan.family == MEMBER_FAMILY_FOREST
            or plan.family == MEMBER_FAMILY_TREE or plan.family == MEMBER_FAMILY_EXTRA_TREES)
        member_host_admit(plan.family, record.kind, mask, operation, call.x, call.y, MemberMatrix(), 0, est,
                          deferred or no_scan)
        if handed:  # (lane w1132)
            member_host_handed_refuse(plan, record.kind, operation, call.x, est)
    var w_held = List[Float32]()
    if operation == MEMBER_OP_SCORE and call.weights.given():
        # SCORE's sample_weight (lane PASS2-WIRE: the C call carries it), cast once and admitted after X and y as a
        # fit's are; every other operation takes none (the C library refuses weights there). Nothing on a call
        # without weights.
        call.weights = member_host_cast(call.weights, False, w_held)
        member_host_admit_weights(plan.family, record.kind, call.weights, call.x.rows)
    if _needs_settings(plan.family) and not no_x:
        # the NEW words and the precomputed flag read in place (were copied out of the store per call)
        var fitted_n = -1
        if plan.family == MEMBER_FAMILY_CHOLESKY:
            # lane fix-round2 (C smoke py214_cholesky_refusals call 3): a solve of an UNFITTED state is refused in the
            # solve's words (the old door's, bindings/linalg_native_door.mojo:534, and the member's own `_solve`), not
            # the export's NotFittedError that this shape read met first. Only the refusal edge is caught.
            try:
                fitted_n = member_host_shape(plan, call.state, mask, record.kind, record.fitted_shape)[0]
            except error:
                if operation == MEMBER_OP_PREDICT and String(error).startswith("NotFittedError"):
                    raise Error("NotFittedError: This Cholesky instance is not fitted yet. Call 'fit' with "
                                + "appropriate arguments before using solve.")
                raise error^
        member_host_admit_settings(plan.family, record.kind, operation, call.x, est, record.words,
                                   record.precomputed, plan.route.mode, fitted_n)
        if operation == MEMBER_OP_TRANSFORM:
            member_host_admit_after_xy(plan.family, record.kind, mask, operation, call.x, call.y, est, record.words)
    if len(options) > 0:
        # the call-stage params' option words (spec C22: the MEMBER_FIT_OPTIONS bit, reused on a non-fit call), read
        # by the member through the record's own words for this call (no copy: the record outlives the call), or the
        # words `member_host_call` merged with the method's keywords (alive in its frame past this call)
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(options.unsafe_ptr())
        call.param_count = len(options)
    # a PREDICT-op family query (predict_log_proba, GPC latent) writes floats, never class codes (lane M-GP R1-4); a
    # label transformer's INVERSE_TRANSFORM writes codes the door decodes into its labels (audit-p3-m-prep SN3)
    # (lane w1132b: codes asked into a slot stay codes: `_labels_there` reads the labels through them on the device)
    var decoded = ((labels and operation == MEMBER_OP_PREDICT and (call.flags & MEMBER_FAMILY_QUERY) == 0
                    and call.dst.home != MEMBER_HOME_HANDOFF)
                   or (label_transform and operation == MEMBER_OP_INVERSE_TRANSFORM))
    member_host_sparse_dst_open(call, sp_held)  # a transform whose result has X's structure (one Bool otherwise)
    var said = MEMBER_DTYPE_UNSAID
    if _out_wide(call.dst, decoded):
        if (call.flags & MEMBER_FAMILY_QUERY) == 0:
            # a float64 / int64 dst or a labelled predict: the member's own dtype (module note), one OUTPUTS call per
            # such call; a float32 / int32 dst pays the compares only (lanes cfix-a, cfix-b, cfix-shared)
            # (lane w1057) with option words, the member's dtype for THIS call where it sizes one by them
            # (GradientBoosting's predict(prediction_type='Probability') of a binary loss: float64 pairs, its plain
            # predict float32 classes)
            if len(options) > 0:
                said = _member_said_with(plan, call, operation)
            if said == MEMBER_DTYPE_UNSAID:
                said = _member_said(plan, call.state, operation, call.x.cols, call.y.cols if call.y.given() else 0)
        else:
            # a family query is not sized by OUTPUTS of its own operation (OUTPUTS answers the plain one): one sized
            # as another method (its schema "size_as": SVC.predict_log_proba as predict_proba, lane M-SVM SN1) takes
            # that method's dtype from the member; else its schema method's own float64 / int64 output dtype
            # (LogisticRegression.predict_log_proba, F64: the member reads a float64 dst only; audit-p3-m-nb SN7);
            # else the float32 / int32 view as before (NB / LDA / QDA log proba). One text serves both lanes' needs:
            # only a query with a wide dst pays one method scan (and one OUTPUTS call when sized as another method)
            said = _query_said(plan, record, call, operation, query)
    var sink = _out_open(call.dst, decoded, said,
                         member_present_asked_dtype(plan.family, record.kind, record.fit_words, operation) >= 0)
    call.dst = sink.member
    # the second output (lane R1 READER-3, spec 2.6): written by the member into `call.y` in the schema's dtype; the
    # caller's own view when it asks that dtype row-major, else a held buffer written into the caller's once after.
    # A method that reads y and writes its second output into `call.weights` under MEMBER_PAIRED (PLS transform's
    # y_scores: audit-p3-m-xdec S2, `second_in_weights`) gets it there instead
    var second_held = List[UInt32]()
    var second_convert = False
    if second.given():
        var second_view = _second_open(second, second_dtype, second_held)
        if second_in_weights:
            call.weights = second_view
            call.flags |= MEMBER_PAIRED
        else:
            call.y = second_view
        second_convert = len(second_held) > 0
    if label_transform and operation == MEMBER_OP_TRANSFORM and not call.x.given() and given_labels.given():
        call.x = given_labels  # lent (a view, no copy) for LabelEncoder's unseen-label words; refusal path only
    # lane doors-device (P1): the caller-held resident scope's offer, after every cast (one atomic load outside every
    # scope); y and weights only when they are inputs (a second OUTPUT rides in call.y or call.weights otherwise).
    # doors-device-audit: the door's own buffers named only inside a scope (as in `_fit_steps`)
    var offered = False
    var offer_scope = resident_offer_scope(call)
    if offer_scope != MEMBER_SCOPE_NONE:
        var held: List[Int] = [Int(x_held.unsafe_ptr()), Int(xg_held.unsafe_ptr()), Int(y_held.unsafe_ptr()),
                               Int(yg_held.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(w_held.unsafe_ptr()),
                               Int(sp_held.dense.unsafe_ptr())]
        offered = resident_offer(call, offer_scope, not second.given(), held)
    try:
        _ = member_call(plan.member, operation, call)
        if member_host_sparse_retry(call, sp_held, plan.family):
            _ = member_call(plan.member, operation, call)  # naive Bayes' NB_CSR_DENSIFY: the dense X (lane sparse)
    except error:
        if offered:
            resident_withdraw(call)
        if deferred:
            member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
        # a member that does not know the caller's class names it `{estimator}` (Python's type(model).__name__: the
        # forecasters' NotFittedError; audit-p3-m-fcst SN A); the raise edge only
        raise Error(schema_class_named(String(error), est))
    if offered:
        resident_withdraw(call)  # the call names no scope past this call (a reused call is offered afresh)
    # StandardScaler(copy=False) (core/schema/scaler.json FILE FIX "in_place"): a caller may pass its X as the
    # transform's dst (an elementwise transform may alias X). Lane doors-data P9 (the deleted door's write-back,
    # preprocessing_input_pyapi_door.mojo:162): with copy=False the CORE writes the result back into a float32 X it
    # read in place (`_write_back`), so no adapter decides it; copy=True (the default) never writes X. Audit doors-data
    # F: only an X the caller handed WRITABLE (MOJOLEARN_ARRAY_INOUT on x_dtype) is written; any other X stays const
    if sink.labels and _outlier_decoded(plan, record, operation):
        # lane doors-meta D4: a RadiusNeighborsClassifier given an outlier_label that is no class decodes its outlier
        # rows' code `count` to that label (core/outlier_label_decode.mojo); two compares for every other call
        _out_close(sink, outlier_decode_labels(record))
    else:
        _out_close(sink, record.labels)  # read only when the predict was decoded to labels
    # (`dst_minted`: the core's own buffers kept as RESULT fields, published once at their mint: not read here)
    # (a sparse SAME output asked as a RESULT, `sp_held.result_sink`: its bytes become the minted "data" field, too)
    if not sink.convert and not call.dst_minted and sp_held.result_sink == 0:
        member_publish_view(sink.caller)  # written by the member itself: the one NaN word (a converted one already is)
    if in_place:
        _write_back(caller_x, sink.caller, len(x_held) > 0)  # P9 (lane doors-data): copy=False only (one Bool otherwise)
    member_host_sparse_dst_close(sp_held)  # a SAME output's values and structure (lane sparse; one Bool otherwise)
    if second_convert:
        var column_major = (second.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and second.rows > 1 and second.cols > 1
        member_convert_published(Int(second_held.unsafe_ptr()), second_dtype, second.cols, second.data,
                                 second.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1), second.rows, second.cols, column_major)
    elif second.given() and not call.dst_minted:
        member_publish_view(second)  # the caller's own view, written by the member: the one NaN word
    _ = len(second_held)  # written by the member through `call.y` above
    _ = sp_held.form  # its CSR, dense copy and record are read through call's views (lane sparse)
    _ = len(x_held)  # read through call's views: keep them alive past the operation
    _ = len(xg_held)
    _ = len(yg_held)
    _ = len(y_held)
    _ = len(w_held)
    _ = len(codes)
    _ = len(label_numbers)


def _fit_second_pair(e: SchemaEstimator, mut call: MemberCall) raises:
    """A two-output fit_transform's SECOND dst (lane lack-b2 W4): the fit method of `call.fit_output` must say
    `second_in_weights`; dst 1 of `call.dsts` (its data, rank, shape, dtype words) becomes `call.weights` under
    MEMBER_PAIRED. Float32 row-major only (no conversion buffer: the member writes it in place). Once per such fit."""
    var m = -1
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per two-output fit)
        if e.methods[i].op == MEMBER_OP_FIT and e.methods[i].fit_output == call.fit_output:
            m = i
            break
    if m < 0 or not e.methods[m].second_in_weights:
        raise Error("TypeError: mojolearn core: " + e.name + "'s fit with fit_output " + String(call.fit_output)
            + " writes one output (n_dst 1)")
    var data = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.dsts)[unsafe_offset=1]
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst_ranks)[unsafe_offset=1])
    var dtype = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst_dtypes)[unsafe_offset=1])
    var shape_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call.dst_shapes)[unsafe_offset=1] if call.dst_shapes != 0 else 0
    if data == 0 or dtype != MEMBER_F32 or rank < 1 or rank > 2 or shape_at == 0:
        raise Error("TypeError: mojolearn core: " + e.name + "." + e.methods[m].name + "'s second output is a float32 "
            + "row-major matrix (MOJOLEARN_DTYPE_F32, rank 1 or 2)")
    var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=shape_at)
    var rows = Int(shape[unsafe_offset=0])
    var cols = Int(shape[unsafe_offset=1]) if rank == 2 else 1
    call.weights = MemberMatrix(data, rows, cols, MEMBER_F32)
    call.flags |= MEMBER_PAIRED


def _fit_second_missing(e: SchemaEstimator, call: MemberCall) raises:
    """A fit method of `call.fit_output` that writes TWO outputs (`second_in_weights`: PLS fit_transform's x_scores and
    y_scores, Python's tuple) given one dst: refused in words (rt-classical). Once per fit with a fit output."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit with a fit output)
        ref m = e.methods[i]
        if m.op == MEMBER_OP_FIT and m.fit_output == call.fit_output:
            if m.second_in_weights:
                raise Error("TypeError: mojolearn core C API: " + e.name + "." + m.name + " answers two arrays (its "
                    + "outputs in order, Python's tuple): call it with mojolearn_member_call_named op FIT and n_dst 2")
            return


def _second_open(second: MemberMatrix, dtype: Int, mut held: List[UInt32]) raises -> MemberMatrix:
    """The member's view of the caller's SECOND output (spec 2.6; lane R1 READER-3): written by the member in the
    schema's `dtype` (its out_dtypes[1]); the caller's own view when it asks that dtype row-major (no copy), else a
    buffer of that dtype held in `held` (sized here; the member writes every element), which `_apply` writes into
    the caller's dtype and layout once after the call (core/member_convert.mojo, row tasks)."""
    if second.home == MEMBER_HOME_HANDOFF:
        return second  # (lane w1132c: a slot the member writes, `_two_answered_there`)
    if dtype < 0:
        raise Error("RuntimeError: mojolearn core: the schema gives this method no dtype for its second output")
    var wanted = second.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (second.dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and second.rows > 1 and second.cols > 1
    if wanted == dtype and not column_major:
        var same = second
        same.dtype = dtype
        return same
    if wanted != MEMBER_F32 and wanted != MEMBER_F64 and wanted != MEMBER_I32 and wanted != MEMBER_I64:
        raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32 or int64, not dtype "
            + String(wanted))
    if second.stride != second.cols or second.offset != 0:
        raise Error("ValueError: mojolearn core: an output the core converts (its dtype or layout) is dense")
    var width = 2 if dtype == MEMBER_F64 or dtype == MEMBER_I64 else 1  # 4-byte words an element
    held = List[UInt32](unsafe_uninit_length=second.rows * second.cols * width)
    return MemberMatrix(Int(held.unsafe_ptr()), second.rows, second.cols, dtype)


def _call_method(e: SchemaEstimator, operation: Int, query: Int) -> Int:
    """The index of `e`'s non-fit method of `operation` and `query` (-1 none), -1 when it has none."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per call given keywords)
        if e.methods[i].op == operation and e.methods[i].query == query and operation != MEMBER_OP_FIT:
            return i
    return -1


def _standard_method_name(operation: Int) -> String:
    """The public name of the query-less method (query -1) of `operation` where every class of the schema names it
    alike, "" otherwise. Census of core/schema/*.json (2026-12-15): PREDICT_PROBA is predict_proba (52 methods),
    INVERSE_TRANSFORM inverse_transform (30), PREDICT_STD predict_std (2). The other operations carry several public
    names at query -1, so the operation alone does not name the method: DECISION (decision_function, cdf),
    SCORE_SAMPLES (score_samples, logpdf, mahalanobis), PARTIAL_FIT (partial_fit, extend, search), and PREDICT,
    TRANSFORM and SCORE (many). tools/ops/gen_member_schema.py `STANDARD_METHOD_NAMES` refuses a schema whose
    query-less method of these three operations has another name, so the two cannot drift. Refusal path only."""
    if operation == MEMBER_OP_PREDICT_PROBA:
        return String("predict_proba")
    if operation == MEMBER_OP_INVERSE_TRANSFORM:
        return String("inverse_transform")
    if operation == MEMBER_OP_PREDICT_STD:
        return String("predict_std")
    return String("")


def _method_name_of(e: SchemaEstimator, operation: Int, query: Int) -> String:
    """The name of `e`'s non-fit method of `operation` and `query`, "" when it has none. Refusal path only."""
    for k in range(len(e.methods)):  # small-loop(that class's methods)
        if e.methods[k].op == operation and e.methods[k].query == query and operation != MEMBER_OP_FIT:
            return e.methods[k].name.copy()
    return String("")


def member_host_no_method(record: MemberSchemaRecord, operation: Int, query: Int) raises -> String:
    """THE REFUSAL OF A METHOD THE STATE'S CLASS DOES NOT HAVE, the one sentence of every site that finds no schema
    method of (`operation`, `query`) for a state made by name: Python's attribute-lookup words ("AttributeError:
    'MaxPool2d' object has no attribute 'pin_weights'", "AttributeError: 'RandomForestRegressor' object has no
    attribute 'predict_proba'"), naming the class the caller made (`MemberSchemaRecord.user_class`). The method's
    name, first found first (step 1, the method of another class whose construction made the state, went with
    HostForest and `made_as`, 2026-12-17):
    2. a family whose classes share one query numbering (rt-cnn, C smoke cfcc7709c5 p3nncnn :728, :797: the CNN
       layers' set_weights / pin_weights are Conv2d's and Conv1d's, query 4 / 9): the neighbouring classes of the
       same family (the table keeps a family's classes together), for a query method (`query` >= 0) only;
    3. a query-less method (`query` -1) of an operation whose public name the operation fixes
       (`_standard_method_name`: predict_proba, inverse_transform, predict_std).
    No name: the core's own words, still naming the caller's class. Refusal path only: nothing is read for a call of
    a method the class has."""
    ref e = schema_estimator_ref(record.index)[]
    var shown = record.user_class()
    var name = String("")
    var step = -1
    var d = schema_directory()  # lane w622: once, before the walk (refusal path only; the walk reads its digits)
    while query >= 0 and step <= 1 and name.byte_length() == 0:  # small-loop(the two directions)
        var i = record.index + step
        while i >= 0 and i < d.count:  # small-loop(the family's classes beside this one: a dozen)
            if d.family_at(i) != e.family:  # the directory's word: the neighbour of another family is not decoded
                break
            name = _method_name_of(schema_estimator_ref(i)[], operation, query)
            if name.byte_length() > 0:
                break
            i += step
        step += 2
    if name.byte_length() == 0 and query < 0:
        name = _standard_method_name(operation)
    if name.byte_length() > 0:
        return "AttributeError: '" + shown + "' object has no attribute '" + name + "'"
    return ("ValueError: mojolearn core: " + shown + " has no method of operation " + String(operation)
        + " and query " + String(query))


def member_host_call(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                     keys: List[String], values: List[SchemaValue], second: MemberMatrix,
                     mut result: List[ResultArray], x_inout: Bool = False, outputs_decided: Bool = False) raises:
    """A non-fit call of ABI 9 (C_LIBRARY_PASS3_SPEC.md 2.6: `mojolearn_member_call_named`; lane R1 READER-3):
    `member_host_apply` plus the METHOD'S KEYWORDS (`keys` / `values`: checked by the method's keyword view, Python's
    words for an unknown one, packed into its option words with the record's call words: the generator gives the two
    disjoint indexes, as for a fit), a SECOND OUTPUT (`second`, rows 0: none; written into the member's `call.y` in
    the schema's out_dtypes[1]), a call WITHOUT X (x not given, for a method the schema marks X-less: a sample, a
    forecaster's predict(h), whose scalars travel as keywords, never as a fake X), and a RESULT (a method whose output
    is SCHEMA_OUTPUT_RESULT: each `out_blocks[k]` export block copied once into a `ResultArray` appended to `result`
    under `out_names[k]` after the call (core/member_result.mojo; the caller mints the list into the one result
    store: core/result_store.mojo `result_mint(-1, result^)`). A call with none of these is `member_host_apply`'s, at its cost (one length test more). The schema is read
    (`schema_estimator`) only by a call that uses one of them: once per such call."""
    if operation == SCHEMA_OP_NAMES:
        # get_feature_names_out (decision (a)): answered by the core, no member call (core/member_names.mojo)
        _pending_refuse(record, operation, -1)
        result.append(member_host_feature_names(plan, record, call.state, keys, values))
        return
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if (record.admit_all or len(record.admit_ops) > 0) and record.admits(operation, query):
        # an ADMIT method (C59; interface version 13, lane wire-core): one compare (`admit_all`) or one length test for
        # every other state
        member_host_admit_call(plan, record, operation, call, keys, values, result)
        if len(record.per_output_ops) > 0:
            # lane core12 (last-py N1; was python_capi `_list_fields(result, "output")` and every adapter's own read
            # of "output<k>"): a PER-OUTPUT output answered as the LIST "<name>" of "<name>.<k>", read by each
            # language's one nested reader. One length test for every other state
            var per_output = record.per_output_name(operation, query)
            if per_output.byte_length() > 0:
                member_result_per_output_list(result, per_output)
        return
    if plan.family == MEMBER_FAMILY_SEQUENCE and operation == MEMBER_OP_PREDICT and (query == 3 or query == 4):
        # lane lack-b2 W6 (lane wire-core2): the recurrent estimators' state_dict (query 3: the named arrays of params_
        # as RESULT fields) and load_state_dict (query 4: the keywords are the layout's names, read by its own body, no
        # method view) answered in core (sequence/sequence_state_dict.mojo). One family compare for every other call
        _pending_refuse(record, operation, query)
        if query == 3:
            seam_sequence_state_dict(plan, record, call.state, result)
        else:
            seam_sequence_load_state_dict(plan, record, call.state, keys, values)
        return
    if (plan.family == MEMBER_FAMILY_NN_SEQUENTIAL and operation == MEMBER_OP_TRANSFORM
            and query == SEQUENTIAL_LAYERS_QUERY):
        # lane wire6 (genfix3's open item): Sequential.layers answered as the old property's list of tuples, each
        # layer's NAME included (core/sequential_layers_result.mojo), never codes an adapter maps. One family compare
        # for every other call (the one above already paid it)
        _pending_refuse(record, operation, query)
        seam_sequential_layers_result(plan, call.state, result)
        return
    var y_query_codes = List[Int32]()
    if query >= 0 and operation == MEMBER_OP_PREDICT and call.y.given() and len(record.labels) == 1:
        # (lane w520-s4a) a query PREDICT given y on a fit on labels (AdaBoostClassifier.staged_score): y coded against
        # the fit's classes (a label it never saw -1, never a predicted code), as the composed score codes it; the
        # member reads int32 codes. Three compares for every other call
        member_labels_codes(record.labels[0], call.y, record.name, y_query_codes)
        call.y = MemberMatrix(Int(y_query_codes.unsafe_ptr()), len(y_query_codes), 1, MEMBER_I32)
    if query < 0 and member_host_csr_asked(plan, record, operation, call.state):
        # a CSR answer (core/sparse_result.mojo), in the RESULT only: a dense dst is refused, never left unwritten
        if call.dst.given():
            raise Error("TypeError: mojolearn core C API: " + record.name + ".transform returns a sparse matrix here: "
                + "pass no dst and a result (its fields data, indices, indptr and shape)")
        if plan.family == MEMBER_FAMILY_ENSEMBLE:
            var asked = member_call_of(plan, call.state)
            _ = member_outputs_of(plan, asked, operation)
            var exact = (asked.dst.dtype & MEMBER_OUTPUTS_ENTRIES) != 0
            if not exact and (asked.dst.dtype & MEMBER_OUTPUTS_ENTRIES_F32) == 0:
                _dense_as_csr(plan, record, operation, call, second, result)
                return
            # (audit w1095a) a Pipeline whose last step writes its entries: they are the answer. Before: rows x columns
            # words, gigabytes for a vocabulary, searched for the entries the step had just written there
            # (audit w1108a: a union with a float64 block, or a weighted one of another type, joins its entries in the
            # answer's own type when a caller asks: `csr_own_dst`)
            call.dst = MemberMatrix() if exact else csr_own_dst()
            call.result_sink = Int(MutPointer(to=result))
            _apply(plan, record, operation, call, record.call_words, second, -1, False, False, False)
            call.result_sink = 0
            call.dst = MemberMatrix()
            _csr_typed(result, asked.out_dtype)
            _csr_form(result)
            return
        # (lane w520-s4a) RandomTreesEmbedding knows each row's columns: its member appends the fields itself. So do
        # SplineTransformer's, LabelBinarizer's, MultiLabelBinarizer's and OneHotEncoder's, whose own program finds the
        # entries on its column (lanes w993a, w999; x_prep/prep_member.mojo `_csr_answer`)
        if plan.family == MEMBER_FAMILY_PREP and record.kind == PREP_KIND_ONEHOT:
            member_host_unfitted_first(record, operation, -1)
        call.result_sink = Int(MutPointer(to=result))
        _apply(plan, record, operation, call, record.call_words, second, -1, False, False, False)
        call.result_sink = 0
        _csr_appended(plan, record, operation, result)
        return
    if sparse_given(call.x):
        if query < 0 and not call.dst.given() and member_host_projects_sparse(plan, record, operation):
            _dense_as_csr(plan, record, operation, call, second, result)
            return
        # lane sparse2 (WIRE_WAVE1_CONTRACT.md A3.6): a method of "output": "csr" answers a sparse X's result as RESULT
        # fields the member appends (core/sparse_result.mojo; HighlyVariableGenes.transform); `result` lives in the
        # caller's frame past this call. One bit test for a dense X
        call.result_sink = Int(MutPointer(to=result))
    var wants_result = len(record.result_ops) > 0 and record.returns_result(operation, query)
    # a method with keyword params called with none still packs their DEFAULT option words and checks their required
    # ones (audit-p3-m-gp S1, audit-p3-m-xdec S4: one source of a default, Python's TypeError for a missing one); one
    # length test for a state with no keyword method
    var defaults = len(keys) == 0 and len(record.keyword_ops) > 0 and record.takes_keywords(operation, query)
    # a ParameterGrid / ParameterSampler's grid (mojolearn_estimator_grid, kept in the record) is the call's words
    # (core/split_grid.mojo split_grid_words; lane N-SPLIT R1-3); one length test for every other state
    var grid = len(record.grid_counts) > 0 and plan.family == MEMBER_FAMILY_SPLIT
    if len(keys) == 0 and not second.given() and not wants_result and not defaults and not grid:
        _apply(plan, record, operation, call, record.call_words, second, -1, False, False,
               x_inout and _copy_false(plan, record, operation, keys, values))  # P9: one Bool otherwise (audit F)
        call.result_sink = 0  # audit-misc (sparse2 D): the caller's `result` is not this call's past its return
        return
    # a pending or unavailable method is refused before its keywords are read, as Python's attribute lookup fails
    # before the call's arguments are bound (lane P3-R1-AUDIT: the keywords were checked first); `_apply` skips it
    _pending_refuse(record, operation, query)
    if not record.named():
        raise Error("ValueError: mojolearn core: a call's keywords, second output and result are read by the schema: "
            + "make the state by name")
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE: was built per call given keywords)
    var m = _call_method(e, operation, query)
    if m < 0:
        raise Error(member_host_no_method(record, operation, query))
    var options =split_grid_words(record.grid_dicts, record.grid_keys, record.grid_counts) if grid else (
        record.call_words.copy())
    # a method's outputs that do not exist in this call (the schema's "when": kneighbors' and radius_neighbors'
    # distances under return_distance=False), decided on the keywords' finals read below. A RESULT method's are not
    # exported (no copy); a caller's dst for one is left untouched (not written, as a function's dst for an absent
    # output is: core/function_call.mojo gives such an output no buffer). Either way the call's RESULT marks them
    # absent ("@present", `member_present_mark`). `outputs_decided`: the caller (`member_host_call_result`) decided
    # them already and gave the member no buffer for them. One length test for a method without the mark
    var absent = 0
    var marks = len(e.methods[m].out_when) > 0 and not e.methods[m].admit and not outputs_decided
    if len(keys) > 0 or defaults or marks:
        # the method's keyword view: an unknown keyword is refused first (Python's call), then every check of its
        # keywords at this call (they are the call's own arguments), then their option words
        ref view = schema_method_view_ref(record.index, m)[]  # kept once per binary (lane LOOP-SPINE: built per call)
        # ONE reading of the keywords (lane LOOP-SPINE: the names check, the stage check and the packing each matched
        # every key and copied every value): an unknown keyword is refused here first, as before
        var read = schema_given(view, keys, values)
        var at = SchemaAt()
        at.n_samples = call.x.rows if call.x.given() else -1
        at.n_features = call.x.cols if call.x.given() else -1
        schema_check_missing(view, read)
        schema_check_given(view, read, -1, True, at)
        var packed = schema_words_read(view, read, True)  # packed as checked (the C path: lane SFIX-BIO)
        if marks:
            absent = schema_outputs_absent(e.methods[m].out_when, read.finals)
        var words = List[Float64]()
        swap(words, packed.words)  # moved out, not copied
        while len(options) < len(words):  # small-loop(the call's option words, once per call given keywords)
            options.append(0.0)
        for k in range(len(words)):  # small-loop(the method's option words)
            # the keyword's word as its BITS, never a sum (audit-p3-n-seqss SN1: 0.0 + w turned a packed float32 pair
            # whose high half is -0.0 into +0.0, would quiet a signalling-NaN payload or flush a subnormal int64-bits
            # word under FTZ / DAZ); the generator keeps the two lists' declared indexes disjoint, so the call word
            # stands wherever the keywords wrote nothing
            if bitcast[DType.uint64](words[k]) != 0:
                options[k] = words[k]
    var second_dtype = -1
    var second_in_weights = False
    var second_used = second
    if absent != 0 and not wants_result:
        # the dst form: a caller's buffer for an output this call does not have is left untouched (the member then
        # keeps that output in its own scratch, or on the device: kneighbors' distances under return_distance=False)
        if (absent & 1) != 0:
            call.dst = MemberMatrix()
        if (absent & 2) != 0:
            second_used = MemberMatrix()
    if second_used.given():
        ref method = e.methods[m]
        if len(method.out_dtypes) < 2:
            raise Error("TypeError: mojolearn core: " + e.name + "." + method.name + " has one output")
        if (method.inputs & SCHEMA_INPUT_Y) != 0 and not method.second_in_weights:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + method.name + " reads y, so its second "
                + "output has no view in the member call")
        # PLS transform with y (audit-p3-m-xdec S2): the member writes the second output into `call.weights` under
        # MEMBER_PAIRED, so y keeps `call.y`
        second_in_weights = method.second_in_weights
        second_dtype = method.out_dtypes[1]
    var stays = wants_result and call.dst.home == MEMBER_HOME_HANDOFF and call.dst.data == 0  # (lane w1132c: the mark)
    if stays:
        call.dst = MemberMatrix()
    _apply(plan, record, operation, call, options, second_used, second_dtype, True, second_in_weights,
           x_inout and _copy_false(plan, record, operation, keys, values))  # P9: one Bool otherwise (audit F)
    call.result_sink = 0  # audit-misc (sparse2 D): set above for a sparse X only; never left naming `result`
    _ = len(options)  # read by the member through call.params
    _ = len(y_query_codes)  # read by the member through call.y (lane w520-s4a)
    if wants_result:
        var left_out = _result_exports(plan, record.labels, call.state, e.methods[m], result, record, absent, stays)
        member_present_mark(e.methods[m], left_out, result)  # the outputs left out, marked absent ("@present")
    else:
        # the dst form: the outputs this call does not have, marked as a function's are (the C call keeps a RESULT for
        # the mark when the caller asked one). One compare when none
        member_present_mark(e.methods[m], absent, result)


#: the RESULT form field naming which outputs of the call exist: a function's (capi `_function_present`) and a
#: method's (`member_present_mark`), the same field and bytes
comptime MEMBER_PRESENT_FIELD = "@present"


def member_present_mark(method: SchemaMethod, absent: Int, mut result: List[ResultArray]) raises:
    """THE PRESENCE FIELD OF A METHOD CALL, the function's (capi `_function_present`: the uint8 rank-1 form field
    "@present", one byte per output in mojolearn_estimator_method_output's order, 1 exists / 0 absent): appended to the
    call's RESULT fields when `absent` (bit k: output k does not exist in this call) is not 0. Written where the core
    leaves the output out (an output whose "when" fails, `schema_outputs_absent`; an empty absent_when_empty output, the
    method form of a function's entry_omits), so every adapter reads the absence from the core and decides nothing.
    Nothing for a call whose outputs all exist (one compare)."""
    if absent == 0:
        return
    var n = len(method.out_names)
    if n == 0:
        return
    var present = List[UInt8](length=n, fill=UInt8(1))
    for k in range(min(n, 63)):  # small-loop(the method's outputs)
        if ((absent >> k) & 1) != 0:
            present[k] = UInt8(0)
    result.append(ResultArray(String(MEMBER_PRESENT_FIELD), MEMBER_U8, 1, n, 0, present^))


def _drop_absent(method: SchemaMethod, mut result: List[ResultArray]) -> Int:
    """Remove from `result` each EMPTY field named by an absent_when_empty output of `method` (lane nn3b W2). Once per
    such admit call; a scan of the call's fields, nothing copied (the kept fields stay where they are). Returns the
    outputs left out (bit k: output k), which `member_present_mark` marks absent."""
    var dropped = 0
    var i = len(result)
    while i > 0:  # small-loop(the fields of one call: a handful to twenty), last first so the indexes hold
        i -= 1
        if len(result[i].data) != 0:
            continue
        for k in range(len(method.out_names)):  # small-loop(the method's outputs)
            if ((method.out_absent_when_empty >> k) & 1) != 0 and method.out_names[k] == result[i].name:
                _ = result.pop(i)
                if k < 63:
                    dropped |= 1 << k
                break
    return dropped


def member_host_admit_call(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                           keys: List[String], values: List[SchemaValue], mut result: List[ResultArray]) raises:
    """AN ADMIT METHOD'S CALL (grammar C59; interface version 13, lane wire-core applying lane NN1's W6; docs/plans/
    WIRE_WAVE1_CONTRACT.md A3.4): a pending method refused first; the method's values read and checked ONCE at the
    call stage in its order (`schema_given`, the missing required ones, every check: Python's words); then NO X cast,
    no admission and no option packing: the member gets the FINALS (`call.values` / `value_count`, every param given
    or defaulted, alive in this frame for the call), the array and dst blocks the C library put in `call` as the caller
    gave them, the RESULT list (`call.result_sink`), and runs the method by `call.block` (its query) under
    MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN. A method called with no keyword still reads its defaults. A FIT admit
    method is found by its fit_output. Once per call; the reading is the one every keyword call makes."""
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    _pending_refuse(record, operation, query)
    if record.call_refusal.byte_length() > 0 and operation != MEMBER_OP_FIT and operation != MEMBER_OP_PARTIAL_FIT:
        # the estimator's own CALL-stage refusal (spec C11), as `_apply` raises it for every other non-fit call: an
        # admit method read past it (PatchExtractor(patch_size=(2, 2, 2)).transform; run r26, lane w757). One length
        # test per admit call
        raise Error(record.call_refusal.replace("{method}", _method_name_of(record, operation, query)))
    if not record.named():
        raise Error("ValueError: mojolearn core: an admit method's values are read by the schema: make the state by name")
    ref e = schema_estimator_ref(record.index)[]
    var m = -1
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per admit call)
        ref method = e.methods[i]
        if method.op == operation and (method.fit_output if operation == MEMBER_OP_FIT else method.query) == query:
            m = i
            break
    if m < 0:
        raise Error(member_host_no_method(record, operation, query))
    ref view = schema_method_view_ref(record.index, m)[]
    var read = schema_given(view, keys, values)
    schema_check_missing(view, read)
    var at = SchemaAt()
    at.n_samples = call.x.rows if call.x.given() else -1
    at.n_features = call.x.cols if call.x.given() else -1
    schema_check_given(view, read, -1, True, at)
    call.values = Int(read.finals.unsafe_ptr())
    call.value_count = len(read.finals)
    call.flags |= MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN
    call.block = query
    call.result_sink = Int(MutPointer(to=result))
    try:
        _ = member_call(plan.member, operation, call)
    except error:
        raise Error(schema_class_named(String(error), e.name))
    member_publish_dst_block(call)  # lane w451a-audit: the dsts the member wrote itself, the one NaN word
    _ = len(read.finals)  # read by the member through call.values: alive past the call
    call.values = 0
    call.result_sink = 0
    # the outputs this call does not have, marked by the core ("@present", `member_present_mark`) as every other
    # method's and function's are, so no adapter decides them from the manifest: an output whose "when" fails on the
    # finals read above (C55: the session's lstm / gru / rnn state under return_state, SCVI's get_latent_representation
    # under return_dist, get_elbo / get_marginal_ll under return_mean: one name twice, one of the two absent; the member
    # writes only the one that exists), and an empty absent_when_empty field (left out below). One length test and one
    # compare for every other admit method
    var left_out = 0
    if len(e.methods[m].out_when) > 0:
        left_out = schema_outputs_absent(e.methods[m].out_when, read.finals)
    if e.methods[m].out_absent_when_empty != 0:
        # lane nn3b W2 (lane wire-core2): a field the member appended EMPTY for an absent_when_empty output is left
        # out (Python's state_dict omits the absent tensors). One compare for every other admit method
        left_out |= _drop_absent(e.methods[m], result)
    member_present_mark(e.methods[m], left_out, result)  # the outputs left out, marked absent ("@present")
    _method_text_forms(e.methods[m], result)  # lane thin2-core (row 32): one compare for a method without one
    _method_container(e.methods[m], result)  # lane thin5-core (D3): one compare for a method without one


def _method_container(method: SchemaMethod, mut result: List[ResultArray]) raises:
    """A method output's container (lane thin5-core, D3; was python_capi `_contain` over Session.shape /
    learning_rates): output `container_output` answered as its tuple / list of typed items by the core
    (core/member_container_result.mojo `member_result_container`), for every adapter. One compare for a method
    without one."""
    if method.container_output < 0 or method.container_output >= len(method.out_names):
        return
    member_result_container(result, method.out_names[method.container_output], method.container_form,
                            method.container_types, method.container_rows)


def _method_text_forms(method: SchemaMethod, mut result: List[ResultArray]) raises:
    """Row 32 (lane thin2-core; was every adapter's decoding of a U8 output's bytes: python_capi `_decode_text`, Go
    admit.go:270-285, Julia jl:2611, R model.R:599 / glue.c:1645, MATLAB Model.m:1562, Lean Runtime.lean:568): each
    RESULT output the schema marks "text" answered in its form, ONE TEXT value ("utf8" / "json") or BOOL ("bool")
    (SchemaMethod.out_text_string / out_text_bool). One compare for a method without a text output; a scan of the
    RESULT's fields per such output, once per call."""
    if method.out_text_string == 0 and method.out_text_bool == 0:
        return
    for k in range(len(method.out_names)):  # small-loop(the method's outputs: a handful)
        var string = ((method.out_text_string >> k) & 1) != 0
        var boolean = ((method.out_text_bool >> k) & 1) != 0
        if not string and not boolean:
            continue
        for f in range(len(result)):  # small-loop(the fields of one result)
            if result[f].name == method.out_names[k] and result[f].dtype == MEMBER_U8:
                if boolean:
                    result[f].dtype = MEMBER_BOOL  # the same bytes, 0 false
                else:
                    var text = member_result_text_value(result[f])
                    result[f] = text^
            elif string and result[f].name == method.out_names[k] and result[f].dtype == SCHEMA_DTYPE_TEXT and (
                    result[f].rank > 0 or result[f].count() > 1):
                # lane thin3-core (thin3-g3 NEEDS 2; was Lean's ml_text_form join): a "utf8" / "json" TEXT output of
                # several values (a JSON text written in pieces) answered as ONE rank-0 TEXT value, the values joined
                var joined = member_result_text_join(result[f])
                result[f] = joined^


def _given_field(record: MemberSchemaRecord, method: SchemaMethod, k: Int, mut result: List[ResultArray]) raises:
    """Output `k` of `method` when it is one the core answers from what it was GIVEN (SchemaMethod.out_given_*; lane
    thin4-core, D1 f, was python_capi `_ordered_answer`: a schedule's config() "kind" and "device"): the class's
    constant as a rank-0 TEXT, or the construction parameter's value as given (a text TEXT, an int int64, a float
    float64, a bool BOOL; not given, or None: Python's None), appended in the output's place. Nothing for an output
    without such an entry. Once per RESULT call of such a method (a few names compared)."""
    for g in range(len(method.out_given_at)):  # small-loop(the method's given outputs: one or two)
        if method.out_given_at[g] != k:
            continue
        var name = method.out_names[k].copy()
        if method.out_given_param[g].byte_length() == 0:
            result.append(_text_field(name^, method.out_given_text[g]))
            return
        for v in range(len(record.keys)):  # small-loop(the state's named values, once per such output)
            if record.keys[v] != method.out_given_param[g]:
                continue
            ref given = record.values[v]
            if given.kind == SCHEMA_VALUE_TEXT:
                result.append(_text_field(name^, given.text))
                return
            if given.kind == SCHEMA_VALUE_INT or given.kind == SCHEMA_VALUE_BOOL:
                var bytes = List[UInt8](length=8, fill=UInt8(0))
                MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = given.integer
                if given.kind == SCHEMA_VALUE_BOOL:
                    bytes.resize(1, UInt8(0))
                    bytes[0] = UInt8(1) if given.integer != 0 else UInt8(0)
                result.append(ResultArray(name^, MEMBER_BOOL if given.kind == SCHEMA_VALUE_BOOL else MEMBER_I64, 0, 1,
                                          0, bytes^))
                return
            if given.kind == SCHEMA_VALUE_FLOAT:
                var bytes = List[UInt8](length=8, fill=UInt8(0))
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = given.number
                result.append(ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^))
                return
            break
        result.append(ResultArray(name^, MEMBER_NONE, 0, 0, 0, List[UInt8]()))  # not given, or None: Python's None
        return


def _text_field(var name: String, text: String) -> ResultArray:
    """A rank-0 TEXT field of one value (its UTF-8 bytes and a NUL)."""
    var span = text.as_bytes()
    var bytes = List[UInt8](capacity=len(span) + 1)
    for b in range(len(span)):  # small-loop(the bytes of one short text)
        bytes.append(span[b])
    bytes.append(UInt8(0))
    return ResultArray(name^, SCHEMA_DTYPE_TEXT, 0, 1, 0, bytes^)


def _slot_field(plan: MemberPlan, var name: String, view: MemberMatrix, rank: Int) raises -> ResultArray:
    """An export block that lies in a member's slot as the RESULT's device field `name` (lane w1132c), of the shape
    `member_result_array` gives a host block of it: its words copied once on the device into words the RESULT owns (the
    slot is the member's, which its next read replaces). None comes home."""
    var answer = MemberAnswer(plan.route, view.rows, view.cols, view.dtype)
    answer.copied_of(view)
    var shape: List[Int] = [view.rows * view.cols]
    if rank == -2 and view.steps > 0:  # (lane w1132d: the member's own rank, said by its view as a host block's says it)
        shape = [view.rows, view.steps, view.cols // view.steps]
    elif rank == -2 and view.steps < MEMBER_STEPS_RANK4_BASE:  # (lane w1180: four axes, by the same one rule)
        shape = member_result_rank4(name, view.rows, view.cols, view.steps)
    elif rank == 2 or (rank == -2 and view.steps == 0) or (rank == -1 and view.rows > 1 and view.cols > 1):
        shape = [view.rows, view.cols]
    return answer.field(name^, shape)


def _result_exports(plan: MemberPlan, labels: List[MemberLabels], state: Int, method: SchemaMethod,
                    mut result: List[ResultArray], record: MemberSchemaRecord, absent: Int = 0,
                    stays: Bool = False) raises -> Int:
    """A RESULT method's data-sized outputs (spec 2.6): each `out_blocks[k]` export block copied ONCE into a
    `ResultArray` named `out_names[k]` (core/member_result.mojo). An output the member has not for this state (it
    answers `call.block` < 0: MCMC's sites a target lacks, lane N-MIXBAYES R1-E) is left out and marked absent (the
    returned bit, "@present" 0); a rank -2 output's rank
    is the member's exported view's `steps` word (audit-p3-n-mixbayes R1-I, one form for audit-p3-n-geo S-B). Once per
    RESULT call; one compare per array."""
    # lane wiring-rows (parity-main G12 W7): the state's own field names (SchemaMethod.rename_block: a UserModel's
    # param_names over MCMC's default theta names), one export per RESULT call of such a method; none: one compare
    var renames = List[String]()
    if method.rename_block >= 0:
        var ren = MemberCall(plan.route, state)
        ren.block = method.rename_block
        _ = member_call(plan.member, MEMBER_OP_EXPORT, ren)
        if ren.block >= 0 and ren.dst.data != 0 and ren.dst.rows * ren.dst.cols > 0:
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=ren.dst.data)
            var start = 0
            for b in range(ren.dst.rows * ren.dst.cols):  # small-loop(the pairs' bytes: a few dozen)
                if src[unsafe_offset=b] == 0:
                    renames.append(String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=src.unsafe_offset(start), length=b - start))))
                    start = b + 1
    # the outputs left out for a reason the core knows (bit k: output k), returned for `member_present_mark`: those
    # absent by their "when" (`absent`), an output the member has not for this state and an empty absent_when_empty
    # block below
    var left_out = absent
    for k in range(len(method.out_blocks)):  # small-loop(the arrays of one result: a handful)
        if k < 63 and ((absent >> k) & 1) != 0:
            continue  # output k does not exist in this call (its "when", `schema_outputs_absent`): not exported, no copy
        if method.out_blocks[k] < 0:
            if len(method.out_given_at) > 0:
                _given_field(record, method, k, result)  # lane thin4-core (D1 f): an output the core was GIVEN
            continue
        if k < len(method.out_kinds) and method.out_kinds[k] == SCHEMA_OUT_STATE:
            # lane rt-seq: a STATE output's block is the member's [kind, member handle] pair, minted and written as
            # (family, C handle) under the same name by core/member_state_ops.mojo `member_state_outputs` after the
            # call; copied here too it came FIRST in the RESULT, so a caller read the member's kind as the family and
            # its slot token as a C handle (smoke cfcc7709c5 p3lm1: "state 16777218 is not a live XLinear state" for
            # TrainedBpeVocabulary kind 2, "Cd" for TokenBatches kind 4, "Linear" for the tokenizer kind 0). One
            # compare per output
            continue
        var export = MemberCall(plan.route, state)
        export.block = method.out_blocks[k]
        if stays:  # (lane w1132c) a caller that keeps answers on the device: a view of the slot, where the member left one
            export.dst.home = MEMBER_HOME_HANDOFF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
        if stays and export.dst.home == MEMBER_HOME_HANDOFF and export.dst.rows * export.dst.cols > 0:
            result.append(_slot_field(plan, method.out_names[k].copy() if k < len(method.out_names) else "output" + String(k),
                                      export.dst, method.out_ranks[k] if k < len(method.out_ranks) else -1))
            continue
        if export.block < 0:
            # the member has no such output for this state (lane N-MIXBAYES R1-E: an MCMC target's site it does not
            # have): left out AND marked absent ("@present" 0), so an adapter reads the absence from the core as for an
            # output whose "when" fails; was left out unmarked, so a reader of "@present" took it for present (replay
            # py_mcmc_samples_by_site_*: "coef: absent from the RESULT, but the core does not mark it absent")
            if k < 63:
                left_out |= 1 << k
            continue
        if ((method.out_absent_when_empty >> k) & 1) != 0 and (export.dst.data == 0
                                                               or export.dst.rows * export.dst.cols == 0):
            # lane nn3b W2 (lane wire-core2): an empty block of an absent_when_empty output is left out (and marked
            # absent, as a function's entry_omits output is)
            if k < 63:
                left_out |= 1 << k
            continue
        var name = method.out_names[k].copy() if k < len(method.out_names) else "output" + String(k)
        for r in range(0, len(renames) - 1, 2):  # small-loop(the state's renames: at most four pairs)
            if name == renames[r]:
                name = renames[r + 1].copy()
            elif name.startswith(renames[r] + "__"):
                name = name.replace(renames[r] + "__", renames[r + 1] + "__")
        var rank = method.out_ranks[k] if k < len(method.out_ranks) else -1
        if method.out_role(k) == SCHEMA_ROLE_CLASS_CODES and len(labels) > 0:
            # lane core-labels-out (NOT_IN_CORE row 6): a class-coded field (MultiLabelBinarizer.inverse_transform's
            # "labels") written as the fit's labels (TEXT values, or numbers in the labels' dtype), never as codes an
            # adapter maps through classes_. One compare per field for every other RESULT
            result.append(member_result_labels(member_result_array(name^, export.dst, rank), labels))
            continue
        if (k < len(method.out_dtypes) and method.out_dtypes[k] == MEMBER_U32 and export.dst.dtype == MEMBER_I64
                and export.dst.data != 0):
            # lane wiring-core (parity-main G09 W2): an int64 block the schema states uint32 (get_tree_leaf_counts, as
            # origin/main answered it): narrowed once into the field (values below 2^32); one compare otherwise
            var count = export.dst.rows * max(export.dst.cols, 1)
            var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=export.dst.data)
            var narrow = List[UInt32](capacity=count)
            for i in range(count):  # small-loop(the block's counts: one per tree, once per call)
                narrow.append(UInt32(Int(src[unsafe_offset=i])))
            var view = MemberMatrix(Int(narrow.unsafe_ptr()), export.dst.rows, export.dst.cols, MEMBER_U32)
            result.append(member_result_array(name^, view, rank))
            _ = len(narrow)  # the narrowed words live until the field copied them
            continue
        if ((method.out_none_negative >> k) & 1) != 0 and member_result_negative(export.dst):
            # lane runtime-decisions (an output's "none_negative"; was python_capi `_ordered_answer`): the member's
            # negative word for "none" (a schedule's total_steps -1) answered as Python's None for every adapter
            result.append(ResultArray(name^, MEMBER_NONE, 0, 0, 0, List[UInt8]()))
            continue
        if (k < len(method.out_dtypes) and method.out_dtypes[k] == SCHEMA_DTYPE_TEXT
                and (export.dst.dtype & 255) == MEMBER_U8):
            # w31-pa (box run 0098, parity_a lm row 11: parameter_registry's names "is not text"): an output the schema
            # states TEXT that the member exports as its text block (NUL-ended values, MEMBER_U8: the reader's
            # text_block form, training/byte_lm_member.mojo `LmBlocks.text`) is the TEXT field of those values, as a
            # TEXT export block makes it (member_result.mojo `member_result_array`). One compare per field otherwise
            var text_view = export.dst
            text_view.dtype = SCHEMA_DTYPE_TEXT
            result.append(member_result_array(name^, text_view, rank))
            continue
        result.append(member_result_array(name^, export.dst, rank))
        if k == method.shape_output and method.shape_block >= 0:
            # lane runtime-decisions (an output's "shape_block"; was python_capi `_shaped`): the field just copied laid
            # out at the extents the member's block holds (RandomStream's draws in NumPy's size shape, rank 0 for one
            # value), for every adapter. One compare per field for every other RESULT
            var extents = MemberCall(plan.route, state)
            extents.block = method.shape_block
            _ = member_call(plan.member, MEMBER_OP_EXPORT, extents)
            if extents.block >= 0:
                member_result_shaped_by(result[len(result) - 1], extents.dst)
        if k == method.list_output and method.list_sizes_block >= 0:
            # audit runtime-decisions (an output's "list_by"; was the nine adapters' hand-made cutting, python_capi
            # `_split_cols` / `_split_by`): the field just copied answered as the LIST of its parts, sized by the
            # integers the member's block holds (core/member_result.mojo THE LIST-OF-ARRAYS RESULT FORM). One compare
            # per field for every other RESULT; nothing is declared by a schema yet (the WIDE part declares each)
            var sizes_call = MemberCall(plan.route, state)
            sizes_call.block = method.list_sizes_block
            _ = member_call(plan.member, MEMBER_OP_EXPORT, sizes_call)
            if sizes_call.block >= 0:
                var nesting = ResultNesting()
                member_result_list_by(result, len(result) - 1, member_result_list_sizes(sizes_call.dst),
                                      not method.list_by_rows, nesting)
                var declared = nesting.fields()
                for d in range(len(declared)):  # small-loop(the three nesting fields)
                    result.append(declared[d].copy())
    if method.nested_separator.byte_length() > 0:
        # lane adapters-thin (row 10): a "nested_result" method's names ("<site>__<column>": MCMC.summary) answered as
        # DOTTED names, the RESULT's one nesting grammar (core/result_store.mojo: every prefix a mapping), so every
        # adapter reads the dict of dicts with its one nested reader (was each adapter's split at "__"). Once per
        # RESULT call of such a method; one length test for every other
        for f in range(len(result)):  # small-loop(the fields of one result)
            result[f].name = result[f].name.replace(method.nested_separator, ".")
    _method_text_forms(method, result)  # lane thin2-core (row 32): one compare for a method without a text output
    if method.fold_pairs and len(method.out_names) >= 3:
        # lane thin2-core (THE PAIRS FORM, core/member_result.mojo): an "iterated" window method's splits answered as
        # the list of (train, test) pairs, cut by the core (was every adapter's cut by train_ends / test_ends). Once
        # per window call; one Bool test for every other RESULT
        member_result_pairs(result, method.out_names[0], method.out_names[2])
    if method.cut_values.byte_length() > 0:
        # lane thin4-core (D1 g; was python_capi `_Estimator._ragged_out`): the values cut by the per-row counts into
        # the list of their tuples (MultiLabelBinarizer.inverse_transform). One length test for every other RESULT
        member_result_cut_by(result, method.cut_values, method.cut_counts, True)
    if method.pair_first.byte_length() > 0:
        # lane thin4-core (D1 f; was python_capi `_shaped`'s key): the answer as the pair (first, {name: value}), the
        # core's nesting (Generator.dropout's (y, key)). One length test for every other RESULT
        member_result_pair_dict(result, method.pair_first, method.pair_dict)
    _method_container(method, result)  # lane thin5-core (D3): one compare for a method without one
    return left_out


def member_host_list_attribute(record: MemberSchemaRecord, operation: Int, query: Int) -> Int:
    """THE LIST FORM's counts attribute of (`operation`, `query`) (lane adapters-thin, row 1: the method's
    "split_by_attribute", resolved once into the record's presented-form word, bits 48 .. 59), -1 none. Only a
    PREDICT_PROBA can carry one today (the multi-output classifiers), so every other call pays one compare."""
    if operation != MEMBER_OP_PREDICT_PROBA:
        return -1
    var word = record.present_word(operation, query)
    if word < 0:
        return -1
    return ((word >> 48) & 4095) - 1


def member_host_list_sizes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, attribute: Int) raises -> List[Int]:
    """The per-output counts the fitted attribute `attribute` holds (n_classes_per_output_), EMPTY when it is Python's
    None (a fit of one output: the answer is one array). One attribute read (a view of the state's words) and one copy
    of its t integers, once per such call (lane adapters-thin; was every adapter's read after the call)."""
    var out = List[Int]()
    if not record.named():
        return out^
    ref e = schema_estimator_ref(record.index)[]
    var attr = schema_attribute_read(plan, record, state, e, attribute)
    if attr.none or attr.dtype == MEMBER_NONE:  # (a member's None block: a k-NN classifier fitted on one output)
        return out^
    var n = attr.rows * max(attr.cols, 1)
    if n <= 0:
        return out^
    var words = List[Int64](length=n, fill=Int64(0))
    schema_attribute_copy(attr, Int(words.unsafe_ptr()), n * 8, MEMBER_I64)
    for i in range(n):  # small-loop(the fit's outputs: one count each)
        if words[i] < 0:
            raise Error("RuntimeError: mojolearn core: a per-output count of " + e.attributes[attribute].name
                + " is negative")
        out.append(Int(words[i]))
    return out^


def member_host_list_dst_sizes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int,
                               query: Int, n_dst: Int) raises -> List[Int]:
    """A DST call of a list-form method (lane thin2-core, item 3; was lane adapters-thin's refusal of every dst call of
    a several-output fit): the fit's per-output counts when it has SEVERAL outputs and the caller gives ONE DST PER
    OUTPUT (the list form written in place: `member_host_call_list_dsts`); empty for a fit of one output (the plain
    call) and for every other method. Any other dst count of a several-output fit is refused in the core's words. One
    compare for every other operation; one attribute read for such a method."""
    var attribute = member_host_list_attribute(record, operation, query)
    if attribute < 0:
        return List[Int]()
    var sizes = member_host_list_sizes(plan, record, state, attribute)
    if len(sizes) == 0 or len(sizes) == n_dst:
        return sizes^
    ref e = schema_estimator_ref(record.index)[]
    var m = _call_method(e, operation, query)
    var name = e.methods[m].name.copy() if m >= 0 else String("predict_proba")
    raise Error("ValueError: " + e.name + "." + name + ": this fit has " + String(len(sizes)) + " outputs, so the "
        + "answer is one array per output: give " + String(len(sizes)) + " dsts (their columns: "
        + "mojolearn_member_list_counts), or ask its form (MOJOLEARN_CALL_FORM_LIST) and read the list from the RESULT")


# (Deleted by the audit of lane behind-c-a: member_host_list_refuse, mojolearn_member_call's one-dst list-form refusal:
# that entry forwards to the named call's body, which checks a dst call by `member_host_list_dst_sizes` itself; grep
# -rnw member_host_list_refuse: no other user.)


def member_host_call_list_dsts(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                               keys: List[String], values: List[SchemaValue], sizes: List[Int],
                               dsts: List[MemberMatrix]) raises:
    """THE LIST FORM INTO THE CALLER'S DSTS (lane thin2-core, item 3): the call runs as the RESULT call does (the member
    writes the whole answer once into a core buffer, `member_host_call_result` with no cut), then output j's columns
    go straight into dst j (core/member_result.mojo `member_result_list_into`): one copy, no RESULT kept. Once per
    such call. Lane thin3-core: the dst count, homes and columns are checked BEFORE the member runs
    (`member_result_list_dsts_ready`): a wrong dst costs no work and nothing is written."""
    member_result_list_dsts_ready(sizes, dsts)
    var kept = List[ResultArray]()
    member_host_call_result(plan, record, operation, call, keys, values, kept, False)
    if len(kept) == 0:
        raise Error("RuntimeError: mojolearn core: the list-form call answered no output")
    member_result_list_into(kept[0], sizes, dsts)


def _unsized(estimator: String, method: String) -> String:
    """The refusal of a query output the core does not size (`member_host_call_result`), built on its raise only."""
    return ("NotImplementedError: mojolearn core C API: " + estimator + "." + method + "'s output is not sized by the "
        + "core (its shape names a size the inputs do not give): pass its dsts")


def _keywords_first(record: MemberSchemaRecord, m: Int, call: MemberCall, keys: List[String],
                    values: List[SchemaValue]) raises:
    """THE CALL'S KEYWORDS CHECKED BEFORE A SIZING REFUSAL (lane fix-csmoke, round 1: GaussianProcessRegressor.
    sample_y(n_samples=1.5) answered "its output is not sized by the core" and kneighbors(n_neighbors=2.5) the member's
    "n_neighbors must be in [1, reference rows]" where Python's own words are "TypeError: ... must be an int"): method
    `m`'s keyword checks at the call stage (`schema_check_given`, as `member_host_call` runs them), raised in their
    words; returns when they pass, and the caller raises its sizing refusal. Refusal path only: a call that is sized
    never runs it (its checks run once, in `member_host_call`)."""
    if len(keys) == 0:
        return
    ref view = schema_method_view_ref(record.index, m)[]
    var read = schema_given(view, keys, values)
    schema_check_missing(view, read)
    var at = SchemaAt()
    at.n_samples = call.x.rows if call.x.given() else -1
    at.n_features = call.x.cols if call.x.given() else -1
    schema_check_given(view, read, -1, True, at)


def _scalar_then_rows(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, query: Int, mut call: MemberCall,
                      keys: List[String], values: List[SchemaValue], method: SchemaMethod,
                      mut kept: List[ResultArray]) raises:
    """A RESULT call of a method whose first output is a scalar and whose second is rows of X (`method.out_dtypes[1]`,
    written by the member into `call.y`): the scalar into a one-element float64 dst, the second into X's rows x its
    width (one column at rank 1; else the width the member's OUTPUTS answers as `dst.cols`, as for a query's second
    output), both kept under the method's output names. Once per call: one OUTPUTS ask for a rank-2 second output."""
    var rows = call.x.rows
    var second_dtype = method.out_dtypes[1] if method.out_dtypes[1] >= 0 else MEMBER_F64
    var second_vector = len(method.out_ranks) > 1 and method.out_ranks[1] == 1
    var second_cols = 1
    if not second_vector:
        var ask = MemberCall(plan.route, call.state)
        ask.flags = operation
        if query >= 0:
            ask.flags |= MEMBER_FAMILY_QUERY
            ask.block = query
        ask.x.rows = call.x.rows
        ask.x.cols = call.x.cols
        ask.x.steps = call.x.steps
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
        second_cols = ask.dst.cols
        if second_cols <= 0:
            raise Error("NotImplementedError: mojolearn core C API: " + method.name + "'s member does not size its "
                + "second output: pass its dsts")
    var scalar = List[UInt8](length=8, fill=UInt8(0))
    call.dst = MemberMatrix(Int(scalar.unsafe_ptr()), 1, 1, MEMBER_F64)
    var second_bytes = List[UInt8](length=max(rows * second_cols * member_dtype_bytes(second_dtype), 8),
                                   fill=UInt8(0))
    var second = MemberMatrix(Int(second_bytes.unsafe_ptr()), rows, second_cols, second_dtype)
    var unused = List[ResultArray]()
    # both buffers become this call's fields: published once here, not by the door (`dst_minted`), and marked so a
    # mint does not read them again (`member_host_call_result`'s rule)
    call.dst_minted = True
    try:
        member_host_call(plan, record, operation, call, keys, values, second, unused)
    finally:
        call.dst_minted = False
    _ = nan_canon_words(Int(scalar.unsafe_ptr()), MEMBER_F64, 1)
    _ = nan_canon_words(Int(second_bytes.unsafe_ptr()), second_dtype, rows * second_cols)
    _ = len(scalar)  # lent as call.dst above
    var name0 = method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy()
    var field0 = ResultArray(name0^, MEMBER_F64, 0, 1, 0, scalar^)
    field0.published = True
    kept.append(field0^)
    var name1 = method.out_names[1].copy() if len(method.out_names) > 1 else method.name + "_1"
    if second_vector:
        kept.append(ResultArray(name1^, second_dtype, 1, rows, 0, second_bytes^))
    else:
        kept.append(ResultArray(name1^, second_dtype, 2, rows, second_cols, second_bytes^))
    kept[len(kept) - 1].published = True


def _first_rank(method: SchemaMethod, record: MemberSchemaRecord, cols: Int, steps: Int) -> Int:
    """The rank of a call's first output kept as a RESULT field (moved out of `member_host_call_result`, its two readers).
    Lane w22-core (C2 of wave23-core-causes-w23-python): a keyword-sized method's one column is a vector only when the
    member asked for it (`steps` -1: ImportedTreeModel.predict without strict_shape), else (strict_shape=True)
    XGBoost's (n, 1); was decided from the column count alone, so the member's ask never decided.
    An "[n,k]" output (shape_form MATRIX: predict_proba of a one-component mixture or HMM) stays rank 2 at one column,
    as the dst form presents it (core/member_present.mojo `member_present_rank_words`) and scikit-learn / hmmlearn
    answer (n, 1); it was kept a vector of n. A decision_function's "[n,c]" is not MATRIX
    (tools/ops/gen_member_schema.py `output_shape_form`: UNSET, scikit-learn's (n,) for a binary fit).
    (Lane w938a: and an "[n,t]" output after a fit on a y of shape (n, 1), as the dst form presents it:
    LinearRegression.predict.) A few compares, once per call."""
    if len(method.out_ranks) > 0:
        return method.out_ranks[0]
    if method.keyword_sized:
        return 1 if steps == -1 else 2
    if method.shape_form == SCHEMA_SHAPE_FORM_MATRIX or (method.shape_form == SCHEMA_SHAPE_FORM_BY_Y and record.y_matrix):
        return 2
    return 1 if cols == 1 else 2


def member_answers_there(plan: MemberPlan, state: Int, operation: Int, wide: Bool = False) raises -> Bool:
    """Whether the state leaves the float32 rows of `operation` in a slot of its route's store (its own bits,
    core/member_abi.mojo MEMBER_DEVICE_DST_TRANSFORM and MEMBER_DEVICE_DST_PREDICT; lane w1132). `wide`: its public answer is
    float64, which those rows are only for probabilities computed in float32 (MEMBER_PROBA_F32_EXACT: the forests and trees;
    lane w1132b). One capability question, once per call of a caller that keeps answers on the device."""
    var mask = member_host_mask(plan, state)
    # (lane w1132c) and an isolation forest's scores and decisions, float32 values its public float64 answer holds exactly
    var scores = plan.family == MEMBER_FAMILY_ISOLATION_FOREST and (
        operation == MEMBER_OP_DECISION or operation == MEMBER_OP_SCORE_SAMPLES)
    if wide and ((operation != MEMBER_OP_PREDICT_PROBA and not scores) or (mask & MEMBER_PROBA_F32_EXACT) == 0):
        return False
    # (lane w1132c) an inverse_transform's rows too, by the transform's bit, of the families whose one download serves both:
    # those whose inverse reads its X in a slot by the transform's bit (capi `_member_reads_inside`)
    var asked = operation
    if operation == MEMBER_OP_INVERSE_TRANSFORM and (plan.family == MEMBER_FAMILY_SCALER
            or plan.family == MEMBER_FAMILY_DECOMPOSITION or plan.family == MEMBER_FAMILY_XDECOMP
            or plan.family == MEMBER_FAMILY_PLS or plan.family == MEMBER_FAMILY_PREP  # (lane w1145)
            or plan.family == MEMBER_FAMILY_SIGNAL_SPATIAL):  # (lane w1178)
        asked = MEMBER_OP_TRANSFORM
    return member_device_dst(mask, asked) and member_handoff_route(plan.route)


def _codes_op(plan: MemberPlan, record: MemberSchemaRecord, state: Int, plain: Bool, mut width: Int) raises -> Int:
    """Which operation says a prediction's integers on the device (lane w1132b): MEMBER_OP_PREDICT where the state writes them
    into an int32 slot (MEMBER_DEVICE_DST_CODES); MEMBER_OP_DECISION or MEMBER_OP_PREDICT_PROBA, `width` numbers a row, where
    it leaves those rows in a slot and its codes are read off them (MEMBER_CODES_OF_*); -1: neither. `plain`: the call names
    no keyword of predict, which the other two would not read. One capability question, one more of the width."""
    var mask = member_host_mask(plan, state)
    if not member_handoff_route(plan.route):
        return -1
    if (mask & MEMBER_DEVICE_DST_CODES) != 0:
        return MEMBER_OP_PREDICT
    if ((mask & MEMBER_DEVICE_DST_PREDICT) == 0 or (mask & (MEMBER_CODES_OF_DECISION | MEMBER_CODES_OF_PROBA)) == 0
            or not plain or len(record.pending_ops) > 0 or record.call_refusal.byte_length() > 0
            or len(record.call_scoped_texts) > 0):  # (a refusal that names its method names predict)
        return -1
    var op = MEMBER_OP_DECISION if (mask & MEMBER_CODES_OF_DECISION) != 0 else MEMBER_OP_PREDICT_PROBA
    var ask = member_call_of(plan, state)
    width = max(member_outputs_of(plan, ask, op), 1)
    # (one column of probabilities is a fit on rows of one class, whose code is 0: not a sign, as one decision is)
    return op if op == MEMBER_OP_DECISION or width > 1 else -1


def _labels_there(plan: MemberPlan, record: MemberSchemaRecord, op: Int, width: Int, mut call: MemberCall,
                  keys: List[String], values: List[SchemaValue], rows: Int, cols: Int, dtype: Int, vector: Bool,
                  var name: String, mut kept: List[ResultArray]) raises:
    """A labelled predict's answer, rows x cols labels of `dtype`, as a device field (lane w1132b): the member's int32 codes, or
    the scores they are read off (`op`, `width`: `_codes_op`), in a slot of this call's own, and the fit's labels read
    through them on the device (core/member_device_io.mojo `MemberAnswer.labels_of`). Only the table of the classes goes up.
    Before, the codes came to the host, were decoded there and went up again at the next operation that read them. A state of
    no labels whose public integers are int64 (an outlier detector's -1 and 1): its int32 words widened there, no table."""
    var labelled = _labelled(record)
    var classes = 0
    # (audit w1152a: one table for every column of a fit of one output, a label a step or a label's 0 / 1: the answer is then
    # read as one column. It was made and sent up once a step)
    var tables = cols if labelled and len(record.labels) > 1 else 1
    # each column's labels in the answer's own type (core/member_labels.mojo, the one body; cross_val_predict's too)
    var table = List[Int32]()
    if labelled:
        table = member_labels_table(record.labels, tables, dtype, classes)
    var scores = op != MEMBER_OP_PREDICT
    var answer = MemberAnswer(plan.route, rows * cols // tables, tables, dtype)
    var said = member_handoff_new(plan.route, rows, width if scores else cols, MEMBER_F32 if scores else MEMBER_I32)
    var unused = List[ResultArray]()
    var known = False
    call.dst = said.view()
    try:
        member_host_call(plan, record, op, call, keys, values, MemberMatrix(), unused, False, not scores)
        known = answer.labels_of(said, scores, table, classes)
    finally:
        call.dst = MemberMatrix()
        member_handoff_free(said)
    if not known:
        raise Error("mojolearn: internal error (please report it): a " + record.name + "'s predict named a class its fit "
                    + "did not see")
    var shape: List[Int] = [rows]
    if not vector:
        shape.append(cols)
    kept.append(answer.field(name^, shape))


def _answered_there(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall, keys: List[String],
                    values: List[SchemaValue], rows: Int, cols: Int, vector: Bool, var name: String,
                    mut kept: List[ResultArray], dtype: Int = MEMBER_F32, own_words: Bool = False, steps: Int = 0) raises:
    """The call's one answer, rows x cols float32 or int32 words (`vector`: rows; lane w1152, `steps` above 0: a row a step,
    rows x steps x cols / steps, the same words), written by the member into the RESULT's own device words
    (core/member_device_io.mojo `MemberAnswer`) and kept as its device field. Before (lane w1132), an estimator's answer
    came to a host buffer and went up again at the next operation that read it."""
    var answer = MemberAnswer(plan.route, rows, cols, dtype)
    var unused = List[ResultArray]()
    # (lane w1132b) float64 for a member that computes it in float32: its words in a slot of this call's own, then widened
    # (`own_words`, lane w1132c: a member that computes it in float64 writes the field's own words)
    var narrow = MemberHandoff()
    if dtype == MEMBER_F64 and not own_words:
        narrow = member_handoff_new(plan.route, rows, cols)
    call.dst = narrow.view() if narrow.given() else answer.view()
    call.dst_minted = True  # (the field's words are published on the device: `MemberAnswer.field`)
    try:
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), unused, False, True)
        if narrow.given():
            answer.widened_of(narrow)
    finally:
        call.dst_minted = False
        call.dst = MemberMatrix()
        member_handoff_free(narrow)  # (nothing for a float32 or an int32 answer)
    var shape: List[Int] = [rows]
    if steps > 0:
        shape.append(steps)
        shape.append(cols // steps)
    elif not vector:
        shape.append(cols)
    kept.append(answer.field(name^, shape))


def _two_answered_there(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall, keys: List[String],
                        values: List[SchemaValue], rows: Int, cols: List[Int], dtypes: List[Int], vectors: List[Bool],
                        names: List[String], mut kept: List[ResultArray], last: Int = 0, first_on: Bool = True) raises:
    """`_answered_there` of a call of TWO outputs from one run (kneighbors' distances and indices, approximate_predict's
    labels and probabilities, predict_std's deviations and means; lane w1132c), each in the RESULT's own device words. An
    int64 second output, row numbers a member finds as int32, is widened from a slot of this call's own on the device
    (`MemberAnswer.labels_of`, no table). Before, both came to host buffers. Two answers and one run.
    `last` (lane w1180) above 0: the first output has three axes, rows x cols / last x last, the same words. `first_on` False
    (lane w1179): the call has no first output (kneighbors with return_distance=False): its words are this call's own, freed
    here."""
    var first = MemberAnswer(plan.route, rows, cols[0], dtypes[0])
    var second = MemberAnswer(plan.route, rows, cols[1], dtypes[1])
    var narrow = MemberHandoff()
    if dtypes[1] == MEMBER_I64:
        narrow = member_handoff_new(plan.route, rows, cols[1], MEMBER_I32)
    var unused = List[ResultArray]()
    call.dst = first.view()
    call.dst_minted = True  # (the fields' words are published on the device: `MemberAnswer.field`)
    try:
        member_host_call(plan, record, operation, call, keys, values, narrow.view() if narrow.given() else second.view(),
                         unused, False, True)
        if narrow.given():
            _ = second.labels_of(narrow, False, List[Int32](), 0)
    finally:
        call.dst_minted = False
        call.dst = MemberMatrix()
        member_handoff_free(narrow)  # (nothing without one)
    var shape: List[Int] = [rows]
    if last > 0:
        shape.append(cols[0] // last)
        shape.append(last)
    elif not vectors[0]:
        shape.append(cols[0])
    if first_on:
        kept.append(first.field(names[0].copy(), shape))
    var shape_1: List[Int] = [rows]
    if not vectors[1]:
        shape_1.append(cols[1])
    kept.append(second.field(names[1].copy(), shape_1))


def member_host_call_result(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                            keys: List[String], values: List[SchemaValue], mut kept: List[ResultArray],
                            list_cut: Bool = True, devices_run: Int = 0, answers_there: Bool = False) raises:
    """`answers_there` (lane w1132): the caller keeps the answer on the device where it can lie there (`_answered_there`).
    A call whose outputs the CORE sizes and keeps (decision (m); audit-a3-rust SN4, audit-a3-go SN2, audit-a3-julia SN3:
    the C library's mojolearn_member_call_named with n_dst 0 and result != NULL): every output of a rows method
    (several outputs: kneighbors' distances and indices, PLS transform with y, GaussianMixture.sample, predict with
    return_std; a keyword-sized one: kneighbors' n_neighbors, sample's n_samples; an X-less one: a forecaster's
    predict(h)) sized by the member's OUTPUTS asked WITH the call's option words (its keywords packed as the call packs
    them) and its rows (`call.dst.rows` of the answer when the member says them, else X's), allocated here, written by
    the call (`member_host_call`), and kept in `kept` under the method's output names; a second output takes output
    0's rows and, at rank 1, one column (its schema rank). A RESULT method, get_feature_names_out, a SCORE or a scalar
    method: as `member_host_call` (a SCORE's / scalar's value kept as a float64 field named its output). Once per call;
    the existing call paths are untouched (a new path, paid by its callers only)."""
    var query = call.block if (call.flags & MEMBER_FAMILY_QUERY) != 0 else -1
    if operation == SCHEMA_OP_NAMES or (len(record.result_ops) > 0 and record.returns_result(operation, query)):
        # (lane w1132d: and a forecaster's prediction intervals)
        if answers_there and (plan.family == MEMBER_FAMILY_SURVIVAL or plan.family == MEMBER_FAMILY_SURVX
                              or plan.family == MEMBER_FAMILY_FORECAST_X  # (lane w1180: Croston's intervals)
                              or plan.family == MEMBER_FAMILY_STATESPACE  # (lane w1180: a filter's means and covariances)
                              or plan.family == MEMBER_FAMILY_FORECAST or plan.family == MEMBER_FAMILY_FORECAST_SEQ
                              or plan.family == MEMBER_FAMILY_SEQUENCE  # (audit w1152a: hidden_sequence, step)
                              # (lane w1178: a learner's scores and effects; a packet tree's level, node and signal; a kriging's
                              # estimates and variances)
                              or plan.family == MEMBER_FAMILY_CAUSAL or plan.family == MEMBER_FAMILY_SIGNAL
                              or plan.family == MEMBER_FAMILY_GEOSTAT
                              # (lane w1179: kneighbors_graph, cluster/knn_graph_there.mojo)
                              or plan.family == MEMBER_FAMILY_NEIGHBORS or plan.family == MEMBER_FAMILY_XNEIGHBORS
                              # (lane w1332: a copula's draws, `rvs`)
                              or plan.family == MEMBER_FAMILY_COPULA):
            # (lane w1132c) a survival read, whose size its call alone knows: `member_host_call` asks its export for the
            # slot the member left it in. A mark, not a dst: it names no words. Three compares for a RESULT method of a
            # caller that keeps answers there, one for any other
            call.dst.home = MEMBER_HOME_HANDOFF
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), kept)
        return
    if not record.named():
        raise Error("ValueError: mojolearn core: a call's outputs are sized by the schema: make the state by name")
    ref e = schema_estimator_ref(record.index)[]
    var m = _call_method(e, operation, query)
    if m < 0:
        raise Error(member_host_no_method(record, operation, query))
    ref method = e.methods[m]
    if (method.sparse_output == SCHEMA_SPARSE_OUTPUT_CSR or method.sparse_output == SCHEMA_SPARSE_OUTPUT_SAME) and (
            sparse_given(call.x)):
        # lane core-labels-out (NOT_IN_CORE row 25): a SAME output of a sparse X asked as a RESULT is the RESULT fields
        # data / indices / indptr / shape / layout with X's own structure (core/member_result.mojo
        # `member_result_sparse_same`, written by core/member_host_sparse.mojo's close), never a dense output sized here
        # lane sparse2 (WIRE_WAVE1_CONTRACT.md A3.6): a sparse X's result of a new structure (HighlyVariableGenes.
        # transform) is the four RESULT fields the member appends, never a dense output sized here. One compare for
        # every other call of this path
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), kept)
        return
    if query < 0 and (member_host_csr_asked(plan, record, operation, call.state)
                      or (sparse_given(call.x) and member_host_projects_sparse(plan, record, operation))):
        # a CSR answer: `member_host_call` makes it, no dense output is sized here
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), kept)
        return
    if method.output == SCHEMA_OUTPUT_SELF and operation != MEMBER_OP_SCORE:
        # a call that returns the estimator (ProphetForecaster.add_seasonality, a PREDICT query with "output": "self"):
        # nothing to size or keep; the call runs as `member_host_call` with no dst (lane sfix-ts: it was refused as
        # an output the core cannot size)
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), kept)
        return
    if operation != MEMBER_OP_SCORE and method.output == SCHEMA_OUTPUT_SCALAR and len(method.out_dtypes) > 1 and (
            len(method.out_when) == 0 and call.x.given()):
        # a scalar FIRST output and a rows SECOND one (an HMM's decode: log_prob and state_sequence; score_samples:
        # log_prob and posteriors): both kept, as the dst form writes them. It kept the scalar only (and read it from
        # the value word, which these members leave unset), so a RESULT caller lost the second output
        _scalar_then_rows(plan, record, operation, query, call, keys, values, method, kept)
        return
    if operation == MEMBER_OP_SCORE or method.output == SCHEMA_OUTPUT_SCALAR:
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), kept)
        var bytes = List[UInt8](length=8, fill=UInt8(0))
        var name = method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy()
        if method.output_dtype == MEMBER_I64 or method.output_dtype == MEMBER_I32:
            # lane thin7-core (item 1, Lean / Mojo (i) 5; was Lean `countOf` reading an int, a float or a one-element
            # array): a COUNT (a scalar output the schema declares integer) is ONE rank-0 int64, its value word's exact
            # integer, in every language. One compare for every other scalar answer
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = Int64(Int(call.value))
            kept.append(ResultArray(name^, MEMBER_I64, 0, 1, 0, bytes^))
            return
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = call.value
        kept.append(ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^))
        return
    _pending_refuse(record, operation, query)
    # the call's option words as `member_host_call` packs them (the record's call words, the method's keywords as bits)
    var options = record.call_words.copy()
    # the outputs that do not exist in this call (the schema's "when" on a method output, SchemaMethod.out_when:
    # kneighbors' distances under return_distance=False), decided on the keywords' finals read once below; such an
    # output gets no buffer and no RESULT field, and the RESULT marks it absent ("@present", `member_present_mark`,
    # below). A method without the mark pays one length test
    var absent = 0
    var marked = len(method.out_when) > 0 and not method.admit
    if len(keys) > 0 or marked or (len(record.keyword_ops) > 0 and record.takes_keywords(operation, query)):
        ref view = schema_method_view_ref(record.index, m)[]
        var read = schema_given(view, keys, values)
        schema_check_missing(view, read)
        var packed = schema_words_read(view, read, True)  # the C path's reading (lane SFIX-BIO)
        while len(options) < len(packed.words):  # small-loop(the call's option words)
            options.append(0.0)
        for k in range(len(packed.words)):  # small-loop(the method's option words: their bits)
            if bitcast[DType.uint64](packed.words[k]) != 0:
                options[k] = packed.words[k]
        if marked:
            absent = schema_outputs_absent(method.out_when, read.finals)
    # the member's size of output 0 for THIS call (its keywords in the option words, its rows when not X's).
    # lane AUDIT-W2-CORE: a FAMILY QUERY is never sized by the member's OUTPUTS of its own block (the members answer the
    # plain operation's width there: a KNeighborsClassifier's kneighbors would get predict's one column and the member
    # would write k columns past the buffer; NearestNeighbors' OUTPUTS refuses): the schema's size rule decides, as
    # `member_host_outputs_sized` does (SIZE_BASE: the method its "size_as" names, asked as a plain call; SIZE_SQUARE:
    # d x d); any other query is refused in words (its dsts are passed). An X-less method's SIZE_SQUARE likewise
    var sized_as = operation
    # lane GENFIX3 (AUDIT-W2-CORE "MEMBERS"): a query with no schema size rule (a forecaster's forecast(steps), a
    # mixture's sample(n_samples), a stream's draws) is asked AS ITSELF (the operation | MEMBER_FAMILY_QUERY, block the
    # query, the call's option words): it is sized only when the member answers its rows (`dst.rows` > 0, the
    # keyword-sized members' answer); a member that refuses the query or answers no rows (one sizing only its plain
    # operation's width) leaves it refused in the words below, never mis-sized
    var asks_query = query >= 0 and method.size_rule != SCHEMA_SIZE_BASE and method.size_rule != SCHEMA_SIZE_SQUARE
    var second_width = 0  # a query's second output width, when its member answers one (below)
    # (lane care-spine: the refusal's words are built on its raise only, `_unsized`; they were built on every call)
    if query >= 0 and method.size_op >= 0:
        sized_as = method.size_op
    var ask = MemberCall(plan.route, call.state)
    ask.flags = sized_as
    if asks_query:
        ask.flags |= MEMBER_FAMILY_QUERY
        ask.block = query
    if len(options) > 0:
        ask.flags |= MEMBER_FIT_OPTIONS
        ask.params = Int(options.unsafe_ptr())
        ask.param_count = len(options)
    ask.x.rows = call.x.rows if call.x.given() else 0
    ask.x.cols = call.x.cols if call.x.given() else 0
    if call.x.rows > 0 and call.x.cols == 0:
        # lane owed-core (fix-conv-ab-AUDIT doubt 1): an X of rows and NO column (n x 0, which a C caller may pass with
        # no storage: `given()` is False for it) still says its rows, so the member's OUTPUTS refuses it in its own
        # words (Cholesky solve: "B must have at least one column") instead of reading "no X". Two compares per call
        ask.x.rows = call.x.rows
    # lane fix-csmoke (round 1: csmoke_a.new_csp_xdawn, Xdawn.transform of a rank-3 X refused "the width of
    # transform_into='csp_space' is n_components x the times of X"): X's steps reach the member's sizing, as they reach
    # its call (a rank-3 X's width is per step)
    ask.x.steps = call.x.steps if call.x.given() else 0
    ask.y.cols = call.y.cols if call.y.given() else 0
    if asks_query:
        try:
            _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
        except error:
            # a member that does not size this query refuses it as an operation it lacks (member_unsupported's
            # words) or as an error of the library: the refusal above; any other text is the member's own refusal of the
            # call (an unfitted state, in Python's words) and stands
            var why = String(error)
            _keywords_first(record, m, call, keys, values)  # lane fix-csmoke: a bad keyword's words first
            # (lane w17-core: or the words of a member that sizes nothing before its call, `member_outputs_in_result`)
            if why.startswith("mojolearn: internal error (please report it):") or why.startswith(
                    "ValueError: mojolearn core C API: mojolearn_member_*:") or (why.startswith("AttributeError: a ")
                                                   and why.find(" member has no ") >= 0) or (
                    why.find(MEMBER_NOT_SIZED_BEFORE_CALL) >= 0):
                raise Error(_unsized(e.name, method.name))
            raise error^
        # (MEMBER_ROWS_EMPTY: the member says ZERO rows, an empty answer, not "not sized": one compare on the refusal
        # branch only)
        if (ask.dst.rows <= 0 and ask.dst.rows != MEMBER_ROWS_EMPTY) or ask.out_cols <= 0:
            _keywords_first(record, m, call, keys, values)  # lane fix-csmoke: a bad keyword's words first
            raise Error(_unsized(e.name, method.name))
        # lane fix-trees-meta (smoke 2afcec3334: the trees' predict_with_leaves): a query whose SECOND output is a
        # matrix of another width than the first (prediction rows x outputs, leaves rows x trees) has that width
        # answered by the member's OUTPUTS as `dst.cols`; 0 (every other member): the first output's width, as before
        second_width = ask.dst.cols
    else:
        # lane GENFIX3: the plain operation asked first exactly as every other sizing caller asks it (no option words:
        # a member's OUTPUTS compares the operation word whole, and one that met MEMBER_FIT_OPTIONS there refused or
        # answered another operation's width); then, for a call with option words, asked again with them: that answer
        # is taken only when it gives its rows (`dst.rows` > 0: the keyword-sized members, ARIMA's predict(start,
        # end), a forecaster's predict(h), VAR's forecast(steps)); a member that refuses it or answers no rows keeps
        # the plain answer. One more OUTPUTS call for a call with keywords, once per call
        var plain = MemberCall(plan.route, call.state)
        plain.flags = sized_as
        plain.x.rows = ask.x.rows
        plain.x.cols = ask.x.cols
        plain.x.steps = ask.x.steps  # lane fix-csmoke (above)
        plain.y.cols = ask.y.cols
        var said = String("")
        var answered = True
        try:
            _ = member_call(plan.member, MEMBER_OP_OUTPUTS, plain)
        except error:
            said = String(error)
            answered = False
        var keyworded = False
        if len(options) > 0:
            try:
                _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
                keyworded = ask.dst.rows > 0 and ask.out_cols > 0
            except:
                keyworded = False
        if not keyworded:
            if not answered:
                _keywords_first(record, m, call, keys, values)  # lane fix-csmoke: a bad keyword's words first
                raise Error(said)
            ask = plain^
    _ = len(options)  # read by the member through ask.params
    # rows: the member's own (prophet's series x times), else X's, else y's (an X-less method of y: a label
    # transformer's transform(y); lane AUDIT-W2-CORE), d for a SIZE_SQUARE output
    var rows = ask.dst.rows if ask.dst.rows > 0 else (
        call.x.rows if call.x.given() else (call.y.rows if call.y.given() else 0))
    if method.size_rule == SCHEMA_SIZE_SQUARE:
        rows = ask.out_cols
    # parity-api (2026-12-09): ZERO COLUMNS (MEMBER_COLS_ZERO_WIDTH: scikit-learn's (n, 0), LDA's rank-0 projection) is
    # a size, kept below as a rows x 0 field; 0 stays "not sized" and is refused. One compare for every other call
    var zero_width = ask.out_cols == MEMBER_COLS_ZERO_WIDTH and rows > 0 and method.size_rule != SCHEMA_SIZE_SQUARE
    # lane fix-csmoke (round 1: csmoke_b.p3hdb_leaf_fit_and_queries call 14, HDBSCAN.approximate_predict of a (0, 3) X
    # refused "its member does not size this call's output" before the member's own words "Found array with 0
    # sample(s)"): an EMPTY X (0 rows, its columns given) is sized 0 x the member's width and reaches the call, whose
    # admission refuses it in its words; a member that serves it answers an empty field. One compare for every other call
    # 2026-12-15: a family query whose member says ZERO rows (MEMBER_ROWS_EMPTY, core/member_dtypes.mojo:
    # KernelDensity.sample(n_samples=0)) takes the same empty answer; `rows` is then 0 (the X-rows fallback above
    # reads no X for an X-less query)
    if ask.dst.rows == MEMBER_ROWS_EMPTY:
        rows = 0
    var empty_x = rows <= 0 and ask.out_cols > 0 and (
        (call.x.rows == 0 and call.x.cols > 0) or ask.dst.rows == MEMBER_ROWS_EMPTY) and (
        method.size_rule != SCHEMA_SIZE_SQUARE)
    if (rows <= 0 or ask.out_cols <= 0) and not zero_width and not empty_x:
        # audit fix-hand: an UNFITTED state's OUTPUTS answers no columns (a k-NN classifier sizes predict_proba by its
        # fitted classes; with a state and no fit it answers the call's 0), so its RESULT call was refused as "not
        # sized" where Python refused it as not fitted: the state's own fitted check (its shape read, the export's
        # words) is asked first and a NotFittedError stands. Refusal path only: nothing on a sized call
        try:
            _ = member_host_shape(plan, call.state, record.mask, record.kind, record.fitted_shape)
        except error:
            if String(error).startswith("NotFittedError"):
                raise error^
        _keywords_first(record, m, call, keys, values)  # lane fix-csmoke: a bad keyword's words first
        raise Error("NotImplementedError: mojolearn core C API: " + e.name + "." + method.name + "'s member does not "
            + "size this call's output (its OUTPUTS answers no rows for it): pass its dsts")
    var dtype = ask.out_dtype
    if dtype == SCHEMA_DTYPE_TEXT:
        # lane w938a: a member whose OUTPUTS says TEXT answers texts, or columns of texts and of numbers, which no dst
        # holds (the encoders' inverse_transform of a state fitted on a column of texts): it appends the fields itself,
        # named as its method. One compare for every other call of this path
        call.dst = MemberMatrix()
        call.result_sink = Int(MutPointer(to=kept))
        try:
            member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), kept)
        finally:
            call.result_sink = 0  # the list is the caller's: never left named past the call
        return
    var asked = member_present_asked_dtype(plan.family, record.kind, record.fit_words, operation) if query < 0 else -1
    if asked >= 0:
        dtype = asked  # an encoder's `dtype`, as the presented form says it (`member_host_outputs`)
    if operation == MEMBER_OP_PREDICT and query < 0 and _labelled(record):
        # the labels in the dtype the fit's y had (int32 labels predict int32), as the presented form gives a dst
        # (core/member_present_entry.mojo, `member_present_label_dtype`) and the old adapters answered; was the labels'
        # stored dtype, so a RESULT predict of a fit on int32 labels answered int64 (replay
        # py_text_and_numeric_labels_through_a_fit_and_its_state_blob). One call for a labelled predict only
        var stored = record.labels[0].output_dtype()
        var shown = member_present_label_dtype(record.y_dtype, stored)
        dtype = stored if shown == SCHEMA_DTYPE_TEXT else shown  # (TEXT labels: `text_coded` below decides)
    if dtype < 0:
        dtype = method.out_dtypes[0] if len(method.out_dtypes) > 0 and method.out_dtypes[0] >= 0 else (
            method.output_dtype if method.output_dtype >= 0 else MEMBER_F32)
    # lane core-labels-out (NOT_IN_CORE row 5): a class-coded output of a fit on TEXT labels is kept as the LABELS (a
    # TEXT field, below), never as class indices an adapter maps through classes_: the member writes int32 indices
    # into `first`, written once as their texts. Two compares for every other call
    var text_coded = member_present_text_coded(record, operation, query, method.role)
    if text_coded:
        dtype = MEMBER_I32
    if zero_width:
        # parity-api: the member still runs the call (its fitted check and X's validation, in its words) on a rows x 0
        # dst it writes nothing into; the buffer holds a vector's bytes so no reader of cols 0 as a vector can pass its
        # end. The output is a zero-width field (core/result_store.mojo `result_zero_width`); a second output has none
        var room = List[UInt8](length=max(rows * member_dtype_bytes(dtype), 8), fill=UInt8(0))
        call.dst = MemberMatrix(Int(room.unsafe_ptr()), rows, 0, dtype)
        var ignored = List[ResultArray]()
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), ignored)
        _ = len(room)  # lent as call.dst above
        var name_z = method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy()
        if (absent & 1) == 0:
            kept.append(result_zero_width(name_z^, dtype, rows))
        member_present_mark(method, absent, kept)  # output 0 absent by its "when": no field, marked (one compare)
        return
    if empty_x:
        # lane fix-csmoke (above): the call runs on a 0-row dst (a few bytes, written by no row); an answer is the
        # empty field of the method's output
        var none = List[UInt8](length=8, fill=UInt8(0))
        call.dst = MemberMatrix(Int(none.unsafe_ptr()), 0, ask.out_cols, dtype)
        var dropped = List[ResultArray]()
        member_host_call(plan, record, operation, call, keys, values, MemberMatrix(), dropped)
        _ = len(none)  # lent as call.dst above
        var name_e = method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy()
        var vector = ask.dst.steps == -1 and ask.out_cols == 1
        if (absent & 1) == 0:
            kept.append(ResultArray(name_e^, dtype, 1 if vector else 2, 0, 0 if vector else ask.out_cols,
                                    List[UInt8]()))
        member_present_mark(method, absent, kept)  # output 0 absent by its "when": no field, marked (one compare)
        return
    var cols = ask.out_cols
    if method.second_in_weights and call.y.given() and second_width == 0:
        second_width = ask.dst.cols  # (lane w1145: y_reconstructed has the targets' width; 0: the first output's)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # AN ANSWER THAT STAYS ON THE DEVICE (lane w1132): a caller that lent X where it lies and keeps answers there (a
        # Session's estimator node) is given a device field, which the next node reads as any device tensor. One Bool test
        # for every other call. Not the forms below that a slot of rows x columns float32 words does not hold: a second
        # output, class labels, integers, an answer computed in float64, one of three axes, a field of its own extents, a
        # list of arrays
        # (lane w1132d: a query of one float32 output too, ARIMA's forecast(steps), where its own sizing says it writes it there)
        # (lane w1178: or of one float64 output, CoxTimeVaryingFitter's partial hazards)
        var asked_there = (query >= 0 and (dtype == MEMBER_F32 or (dtype == MEMBER_F64 and plan.family == MEMBER_FAMILY_BIOMED))
                           and len(method.out_dtypes) < 2 and ask.y.home == MEMBER_HOME_HANDOFF)
        if (answers_there and plan.family == MEMBER_FAMILY_FFT and method.field_block >= 0 and absent == 0 and query < 0
                and (dtype == MEMBER_F32 or dtype == MEMBER_C64) and devices_run == 0 and rows * cols > 0
                and member_answers_there(plan, call.state, operation)):
            # (lane w1178) a spherical field: each row one field, laid in its own extents as the host form's below
            var field_at = len(kept)
            _answered_there(plan, record, operation, call, keys, values, rows, cols, False,
                            method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy(), kept, dtype)
            var extents = MemberCall(plan.route, call.state)
            extents.block = method.field_block
            _ = member_call(plan.member, MEMBER_OP_EXPORT, extents)
            member_result_field_rows(kept[field_at], extents.dst, call.x.given() and call.x.rows == rows)
            return
        if (answers_there and (dtype == MEMBER_F32 or dtype == MEMBER_F64) and (query < 0 or asked_there) and absent == 0
                # (lane w1132c: a PLS transform given no y answers one array of the two it declares, `has_second` below)
                and (len(method.out_dtypes) < 2 or (method.second_in_weights and operation == MEMBER_OP_TRANSFORM
                                                    and not call.y.given()))
                # (lane w1152: of three axes too, a recurrent network's, by the shape its host answer has, below)
                # (lane w1180: and one whose sizing says its last extent, a query's: `shape_m` below, no fourth axis)
                # (lane w1183: and an estimator of matrices given an X of three axes, n rows of t f features: its answer is
                # the matrix's; only an answer in X's own three axes is left to the host's form below)
                and devices_run == 0 and rows * cols > 0 and (ask.dst.steps <= 0 or (
                    asked_there and ask.dst.offset <= 0 and cols % ask.dst.steps == 0)) and (
                    # (lane w1178: or of epochs, an answer in X's three axes too: its steps are said below)
                    plan.family == MEMBER_FAMILY_SIGNAL_SPATIAL or
                    call.x.steps <= 1 or plan.family == MEMBER_FAMILY_SEQUENCE or method.shape_form != SCHEMA_SHAPE_FORM_X3)
                and method.field_block < 0 and method.list_attribute < 0
                and not (operation == MEMBER_OP_PREDICT and _labelled(record))
                # (lane w1132c: or float64 rows a member computes in float64 and says it writes there, `member_second_there`)
                and ((dtype == MEMBER_F64 and ask.y.home == MEMBER_HOME_HANDOFF) or asked_there
                     or member_answers_there(plan, call.state, operation, dtype == MEMBER_F64))):
            _answered_there(plan, record, operation, call, keys, values, rows, cols,
                            cols == 1 and (_first_rank(method, record, cols, ask.dst.steps) == 1 or ask.dst.steps == -1),
                            method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy(), kept, dtype,
                            dtype == MEMBER_F64 and ask.y.home == MEMBER_HOME_HANDOFF,
                            # (rows x this x the rest: `_answered_there`'s form of three axes)
                            cols // ask.dst.steps if ask.dst.steps > 0 else (
                                ask.x.steps if member_present_step_rank(plan.family, record.fit_words, operation, query, cols,
                                                                        ask.x.steps) == 3 else (
                                    # (lane w1178) an "[n,t,f]" answer of epochs, by the shape its host form has below
                                    ask.x.steps if plan.family == MEMBER_FAMILY_SIGNAL_SPATIAL
                                    and method.shape_form == SCHEMA_SHAPE_FORM_X3 and ask.x.steps > 0
                                    and cols % ask.x.steps == 0 else 0)))
            return
        # TWO OUTPUTS OF ONE RUN (lane w1132c), where the member's own sizing said it writes both there
        # (core/member_handed_dst.mojo `member_second_there`): a query's too, sized as itself
        # (lane w1179: or the second alone, `absent` 1: kneighbors' row numbers under return_distance=False)
        if (answers_there and ask.y.home == MEMBER_HOME_HANDOFF and absent <= 1 and len(method.out_dtypes) == 2
                and (not method.second_in_weights or call.y.home == MEMBER_HOME_HANDOFF)  # (lane w1145: a PLS pair, all in slots)
                and devices_run == 0 and rows * cols > 0 and (ask.dst.steps <= 0 or (  # (lane w1180: as above)
                    query >= 0 and ask.dst.offset <= 0 and cols % ask.dst.steps == 0))
                and (call.x.steps <= 1 or (plan.family != MEMBER_FAMILY_SEQUENCE  # (lane w1183: as the one output above)
                                           and method.shape_form != SCHEMA_SHAPE_FORM_X3))
                and method.field_block < 0 and method.list_attribute < 0 and not text_coded
                and (dtype == MEMBER_F32 or dtype == MEMBER_I32)):
            var second_rank_1 = len(method.out_ranks) > 1 and method.out_ranks[1] == 1
            var second_wide = max(ask.dst.cols, 1) if second_rank_1 else (second_width if second_width > 0 else cols)
            var second_type = method.out_dtypes[1] if method.out_dtypes[1] >= 0 else MEMBER_F32
            _two_answered_there(plan, record, operation, call, keys, values, rows, [cols, second_wide], [dtype, second_type],
                                [cols == 1 and (_first_rank(method, record, cols, ask.dst.steps) == 1 or ask.dst.steps == -1),
                                 second_wide == 1 and second_rank_1],
                                [method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy(),
                                 method.out_names[1].copy() if len(method.out_names) > 1 else method.name + "_1"], kept,
                                max(ask.dst.steps, 0), absent == 0)
            member_present_mark(method, absent, kept)  # (one compare)
            return
        # A PREDICT'S INTEGERS (lane w1132b), under the same exclusions: a classifier's labels, a clustering's, an outlier
        # detector's -1 and 1. Text labels have no number to keep there; a label given to the outliers of a radius classifier
        # is no class of the fit. (lane w1152) A recurrent classifier's too: a label a step is rows x steps labels, cols the
        # steps, which is the shape its host answer has
        if (answers_there and operation == MEMBER_OP_PREDICT and query < 0 and absent == 0 and len(method.out_dtypes) < 2
                and devices_run == 0 and rows * cols > 0 and ask.dst.steps <= 0 and (
                    call.x.steps <= 1 or plan.family == MEMBER_FAMILY_SEQUENCE or method.shape_form != SCHEMA_SHAPE_FORM_X3)
                and method.field_block < 0 and method.list_attribute < 0 and not text_coded):
            var labelled = _labelled(record)
            var width = 0
            var op = -1
            if (labelled and member_dtype_bytes(dtype) >= 4 and not _outlier_decoded(plan, record, operation)) or (
                    not labelled and (dtype == MEMBER_I32 or dtype == MEMBER_I64)):
                op = _codes_op(plan, record, call.state, len(keys) == 0, width)
            if op == MEMBER_OP_PREDICT or (labelled and op >= 0 and cols == 1):
                var vector = cols == 1 and (_first_rank(method, record, cols, ask.dst.steps) == 1 or ask.dst.steps == -1)
                var name_l = method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy()
                if labelled or dtype == MEMBER_I64:
                    _labels_there(plan, record, op, width, call, keys, values, rows, cols, dtype, vector, name_l^, kept)
                else:
                    _answered_there(plan, record, operation, call, keys, values, rows, cols, vector, name_l^, kept, dtype)
                return
    # output 0 absent in this call ("when"): no buffer; the member gets no dst (kneighbors then keeps its distances in
    # its own scratch, or on the device, and the RESULT holds its indices only)
    var first_on = (absent & 1) == 0
    var first = List[UInt8](length=max(rows * cols * member_dtype_bytes(dtype), 8) if first_on else 0, fill=UInt8(0))
    call.dst = MemberMatrix(Int(first.unsafe_ptr()), rows, cols, dtype) if first_on else MemberMatrix()
    var second_bytes = List[UInt8]()
    var second = MemberMatrix()
    var second_cols = 0
    var second_dtype = MEMBER_F32
    # lane fix-classical (smoke 2afcec3334: "a PLSRegression member reads the second operand as a dense host float32
    # view", 7 verify lanes): a second output written under MEMBER_PAIRED (`second_in_weights`: PLS / CCA transform's
    # y_scores, inverse_transform's y_reconstructed) exists only when the call gives y, as scikit-learn returns x_scores
    # alone for transform(X); lent without y, it made the member read an absent y. One compare per call of this path
    var has_second = len(method.out_dtypes) > 1 and (not method.second_in_weights or call.y.given()) and (
        (absent & 2) == 0)
    if has_second:
        second_dtype = method.out_dtypes[1] if method.out_dtypes[1] >= 0 else MEMBER_F32
        # lane w708: a rank-1 second output of several targets (GaussianProcessRegressor's prior mean, n_targets before a
        # fit) is as wide as the member's OUTPUTS says (`dst.cols` above 1; 0 or 1: a vector, as before) and kept rank 2
        second_cols = max(ask.dst.cols, 1) if (len(method.out_ranks) > 1 and method.out_ranks[1] == 1) else (
            second_width if second_width > 0 else cols)
        second_bytes = List[UInt8](length=max(rows * second_cols * member_dtype_bytes(second_dtype), 8), fill=UInt8(0))
        second = MemberMatrix(Int(second_bytes.unsafe_ptr()), rows, second_cols, second_dtype)
    var unused = List[ResultArray]()
    # (the outputs' "when" decided above, once: `outputs_decided`, so the call does not read them again)
    # `first` and `second_bytes` become this call's fields: the door does not read them (`dst_minted`); they are
    # published ONCE here, whatever route the call took, and their fields leave marked so a mint does not read them again
    # (lane w451a-audit: they were read by the door and again at the mint). Every user of `kept` (the C library's mint,
    # the list form into the caller's dsts, a recipe's answers, a scorer) receives published words
    call.dst_minted = True
    try:
        if devices_run != 0:
            # lane w520-d2 (NO_DUPLICATES P1): the state's `devices` given: the sized call goes to the multi-device
            # drivers' entry (core/member_devices.mojo), which runs this same call with the plan bound or splits it
            # over the devices into these buffers. `devices_run` is the state's table entry (lane w520-d2a: its
            # resolved `devices`; the caller tests their length once). One compare for every other call
            member_devices_call(MemberStatePtr(unsafe_from_address=devices_run), operation, call, keys, values, second,
                                Int(MutPointer(to=unused)), False, True)
        else:
            member_host_call(plan, record, operation, call, keys, values, second, unused, False, True)
    finally:
        call.dst_minted = False
    if first_on:
        _ = nan_canon_words(Int(first.unsafe_ptr()), dtype, rows * cols)
    if has_second:
        _ = nan_canon_words(Int(second_bytes.unsafe_ptr()), second_dtype, rows * second_cols)
    var name0 = method.out_names[0].copy() if len(method.out_names) > 0 else method.name.copy()
    var rank0 = _first_rank(method, record, cols, ask.dst.steps)
    var first_at = len(kept)  # lane adapters-thin: output 0's field, cut below for a list-form fit
    # a recurrent predict / predict_proba of one row a step (output='sequence'): (n, T) or (n, T, width), the presented
    # form a dst caller gets (core/member_present.mojo `member_present_step_rank`); two compares for every other family
    var step_rank = member_present_step_rank(plan.family, record.fit_words, operation, query, cols, ask.x.steps)
    if not first_on:
        _ = len(first)  # output 0 does not exist in this call: no field (its "when"), the C call marks it absent
    elif text_coded and _outlier_decoded(plan, record, operation):
        # lane doors-meta D4: TEXT labels with a given outlier_label that is no class (core/outlier_label_decode.mojo)
        kept.append(member_result_text_labels(name0^, outlier_decode_labels(record), Int(first.unsafe_ptr()),
                                              MEMBER_I32, rows, cols, member_present_text_form(record)))
        _ = len(first)  # read through its address above
    elif text_coded:
        # lane w14-core item 1: the labels in the form the fit's y had (fixed-width text or objects), scikit-learn's
        # predict in the dtype of classes_ (one AND)
        kept.append(member_result_text_labels(name0^, record.labels, Int(first.unsafe_ptr()), MEMBER_I32, rows, cols,
                                              member_present_text_form(record), step_rank == 2))
        _ = len(first)  # read through its address above
    elif step_rank == 3:
        # one row of `width` a step: (rows, X's steps, cols / steps), the same row-major words
        var shape_s: List[Int] = [rows, ask.x.steps, cols // ask.x.steps]
        var field_s = ResultArray(name0^, dtype, 3, rows, cols, first^)
        field_s.shape = shape_s^
        kept.append(field_s^)
    elif step_rank == 2:
        kept.append(ResultArray(name0^, dtype, 2, rows, cols, first^))
    elif method.shape_form == SCHEMA_SHAPE_FORM_X3 and ask.x.steps > 0 and cols % ask.x.steps == 0 and (
            method.field_block < 0):
        # an "[n,t,f]" output of a rank-3 X (the neural blocks' forward / step / decode) keeps its three extents
        # (rows, X's steps, cols / steps), the presented form a dst caller gets (core/member_present.mojo
        # `member_present_rank_words`); it was kept rows x cols, rank 2, so a RESULT caller got (2, 48) for (2, 6, 8).
        # X's steps as the sizing ask read them before the call (`ask.x.steps`: the call may replace call.x by a
        # cast view). The bytes are the same row-major words (rows x cols, cols = steps * f, its flat view). One compare
        # for every other call; the rank-3 field's one shape list moved in, never built and copied again
        var shape3: List[Int] = [rows, ask.x.steps, cols // ask.x.steps]
        var field3 = ResultArray(name0^, dtype, 3, rows, cols, first^)
        field3.shape = shape3^
        kept.append(field3^)
    elif ask.dst.steps > 0 and cols % ask.dst.steps == 0:
        # lane w708: the member's OUTPUTS says a RANK-3 answer, its last extent in `dst.steps` (GaussianProcessRegressor's
        # prior of several targets: predict_cov (n, n, n_targets), sample_y (n, n_targets, n_samples)): the same
        # row-major words, rows x cols their flat view. One compare for every other call. `dst.offset` above 0 is the
        # extent before the last of a RANK-4 answer (ImportedTreeModel.predict's strict leaf table and interactions)
        var shape_m: List[Int] = [rows, cols // ask.dst.steps, ask.dst.steps]
        if ask.dst.offset > 0:
            shape_m = [rows, cols // (ask.dst.offset * ask.dst.steps), ask.dst.offset, ask.dst.steps]
        var field_m = ResultArray(name0^, dtype, len(shape_m), rows, cols, first^)
        field_m.shape = shape_m^
        kept.append(field_m^)
    elif cols == 1 and (rank0 == 1 or ask.dst.steps == -1):
        kept.append(ResultArray(name0^, dtype, 1, rows, 0, first^))
    else:
        kept.append(ResultArray(name0^, dtype, 2, rows, cols, first^))
    if method.field_block >= 0 and not text_coded and first_on:
        # lane fix-convc-audit (THE FIELD FORM; core/member_result.mojo `member_result_field_rows`): each row one field
        # in its own extents (the member's block), Python's trailing output axes; one compare for every other call
        var field_ext = MemberCall(plan.route, call.state)
        field_ext.block = method.field_block
        _ = member_call(plan.member, MEMBER_OP_EXPORT, field_ext)
        member_result_field_rows(kept[first_at], field_ext.dst, call.x.given() and call.x.rows == rows)
    if has_second:
        var name1 = method.out_names[1].copy() if len(method.out_names) > 1 else method.name + "_1"
        if second_cols == 1 and len(method.out_ranks) > 1 and method.out_ranks[1] == 1:
            kept.append(ResultArray(name1^, second_dtype, 1, rows, 0, second_bytes^))
        else:
            kept.append(ResultArray(name1^, second_dtype, 2, rows, second_cols, second_bytes^))
    for k in range(first_at, len(kept)):  # small-loop(this call's fields: at most a few)
        kept[k].published = True  # made of the words published above (moved or copied, never computed again)
    if method.list_attribute >= 0 and list_cut and first_on:
        # (lane thin2-core: `list_cut` False: the dst form, `member_host_call_list_dsts`, cuts into the caller's dsts)
        # lane adapters-thin (row 1, MOJOLEARN_CALL_FORM_LIST): a fit of SEVERAL outputs answers one array per output,
        # cut here by columns by the fitted counts (core/member_result.mojo THE LIST-OF-ARRAYS RESULT FORM: fields
        # "<output>.<j>", "@nesting" a LIST of t; counts that do not cover the answer refused in words); a fit of one
        # output (counts None) keeps the one field. Was every adapter's read of the counts and its cut. One compare
        # for every other method; one attribute read and one copy of the answer's columns for this one
        var sizes = member_host_list_sizes(plan, record, call.state, method.list_attribute)
        if len(sizes) > 0:
            var nesting = ResultNesting()
            member_result_list_by(kept, first_at, sizes, True, nesting)
            var declared = nesting.fields()
            for d in range(len(declared)):  # small-loop(the three nesting fields)
                kept.append(declared[d].copy())
    # the outputs this call does not have (their "when"), marked as a function's are: "@present" (one compare when none)
    member_present_mark(method, absent, kept)


def member_host_feature_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                              values: List[SchemaValue]) raises -> ResultArray:
    """get_feature_names_out of a state made by name (decision (a); core/member_names.mojo `member_feature_names`):
    its schema method of op SCHEMA_OP_NAMES, answered as ONE TEXT field "names". Once per call."""
    if not record.named():
        raise Error("ValueError: mojolearn core: get_feature_names_out is read by the schema: make the state by name")
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per call)
        if e.methods[i].op == SCHEMA_OP_NAMES:
            return member_feature_names(plan, record, state, e, i, keys, values)
    raise Error("AttributeError: '" + e.name + "' object has no attribute 'get_feature_names_out'")


def member_host_folds(mut record: MemberSchemaRecord, fold: Int, train: Int, n_train: Int, test: Int,
                      n_test: Int) raises:
    """Explicit folds of a `cv` parameter (C_LIBRARY_PASS3_SPEC.md 3.3 `mojolearn_estimator_folds(state, k, train,
    n_train, test, n_test)`; lane R1 READER-3): fold `fold`'s train and test row numbers (int64 words at `train` /
    `test`), given in order 0, 1, ...; kept in the record for the fit, which reads them against X's rows
    (model_selection/msel_split_spec_run.mojo `msel_sides_within`, the one rule: below 0 from the end, past either end
    refused). Once per fold, before the fit."""
    if fold != len(record.fold_train_ends):
        raise Error("ValueError: mojolearn core C API: folds are given in order: fold " + String(fold) + " after "
            + String(len(record.fold_train_ends)) + " folds")
    if n_train < 0 or n_test < 0 or (n_train > 0 and train == 0) or (n_test > 0 and test == 0):
        raise Error("ValueError: mojolearn core C API: fold " + String(fold) + " has " + String(n_train) + " train and "
            + String(n_test) + " test rows at a NULL address")
    var t = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=train)
    for i in range(n_train):  # small-loop(the train rows of one fold, once per fold)
        record.fold_train.append(t[unsafe_offset=i])
    var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=test)
    for i in range(n_test):  # small-loop(the test rows of one fold, once per fold)
        record.fold_test.append(s[unsafe_offset=i])
    record.fold_train_ends.append(len(record.fold_train))
    record.fold_test_ends.append(len(record.fold_test))


def member_host_aux_admit(e: SchemaEstimator, packed: SchemaPacked, mut aux: List[Float32],
                          mut parts: List[Int]) raises:
    """THE AUX COPY of a construction that is not minted here (lane nested-meta P3 a3: a META's schema-default nested
    estimator, a search's candidate): the same float32 copy as `_new_made` makes for a state by name (one body:
    `_aux_copy`). Once per such clone."""
    if len(packed.aux) == 0:
        return
    if not e.aux_lent:
        # (no class: tools/ops/gen_member_schema.py refuses such a schema)
        raise Error("mojolearn: internal error (please report it): " + e.name + "'s member reads no array parameter")
    _aux_copy(packed, aux, parts)


def _aux_lend(record: MemberSchemaRecord, mut call: MemberCall):
    """THE AUX LENDING (C_LIBRARY_PASS3_SPEC.md 2.5; lane R1 READER-3), at every FIT / PARTIAL_FIT of a state with
    aux arrays: `call.flags` MEMBER_SEEDS_LENT and the state's own float32 aux words as one dense host view, the
    slot a schema's "aux_lent" names (core/member_abi.mojo MEMBER_SEEDS_LENT): ONE array in its own shape (rows x cols; a
    vector 1 x n), several end to end as 1 x total (the member knows each one's size from its NEW words). The view
    is `call.eval_x` for a supervised estimator (role regressor or classifier: SVGP's inducing_points; its y is its
    targets; no member with aux reads a held-out set), else `call.y` (every unsupervised member above). Chosen by the
    schema role, never by whether the caller passed a y (lane P3-R1-AUDIT: an unsupervised fit given a y, which
    scikit-learn ignores, sent the aux words to `eval_x`, which those members never read). Borrowed by pointer for
    the call: the record outlives it. A state with none pays one length test."""
    # an EMPTY array given is lent too, as 0 rows (audit-p3-m-xnb SN2: it was not lent and SVGP silently picked rows
    # of X; its member refuses it in the door's words): the test is the parts, not the words
    if len(record.aux_parts) == 0:
        return
    _aux_view(record.aux, record.aux_parts, record.role, record.aux_eval_x, call)


def _needs_settings(family: Int) -> Bool:
    """The families whose admission reads a setting of the state (core/member_host_surface.mojo
    `member_host_admit_settings`) or makes a data check before a transform (`member_host_admit_after_xy`)."""
    return (family == MEMBER_FAMILY_DECOMPOSITION or family == MEMBER_FAMILY_SPECTRAL
            or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_CHOLESKY or family == MEMBER_FAMILY_PREP
            or family == MEMBER_FAMILY_SELECT)


def _score_weights(mut call: MemberCall, rows: Int, caller: String, mut held: List[Float32]) raises -> Int:
    """The composed SCORE's sample_weight (`call.weights`; not given: 0), admitted by the SCORE's own rule, where and as
    Python's score admits it: after the predict ran (scikit-learn's `score` calls `accuracy_score(y, self.predict(X),
    sample_weight=...)` / `r2_score(...)`), by `_metrics_impl._sample_weight_f32` (bindings/metrics_reg_door.mojo:179
    `_reg_weights`, bindings/metrics_matrix_input_pyapi_unpack.mojo:16-22 for an exact vector): n entries, cast to
    float32, finite and nonnegative, a positive total, in the texts `mojolearn <caller>: sample_weight ...`
    (core/metrics_reg_run.mojo `reg_check_weights`). `caller`: "accuracy_score" (bindings/mcls_classify_door.mojo:947)
    or "r2_score" (bindings/mcls_cluster_door.mojo:669). Lane AUDIT-WIRE: lane PASS2-WIRE admitted them by the
    FAMILY'S FIT rule before the predict (another order and other words; a zero total was not refused). Returns the
    float32 words' address; `held` keeps a cast. Once per score call."""
    if not call.weights.given():
        return 0
    if call.weights.rows != rows:
        raise Error("mojolearn " + caller + ": sample_weight has " + String(call.weights.rows) + " entries for "
            + String(rows) + " samples")
    call.weights = member_host_cast(call.weights, False, held)
    if not call.weights.dense_host(MEMBER_F32):
        raise Error("mojolearn " + caller + ": sample_weight must be 1-D, got " + String(call.weights.cols)
            + " columns")
    reg_check_weights(call.weights.data, rows, caller)
    return call.weights.data


@always_inline
def _apply(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
           options: List[Float64], second: MemberMatrix, second_dtype: Int, pending_checked: Bool,
           second_in_weights: Bool = False, in_place: Bool = False) raises:
    """`_applied`, or (lane w1143) of a SCORE whose y or weights a session lent in slots `_score_lent`. One compare for every
    other operation of a GPU library, nothing in a CPU library."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if operation == MEMBER_OP_SCORE and (call.y.home == MEMBER_HOME_HANDOFF or call.weights.home == MEMBER_HOME_HANDOFF):
            _score_lent(plan, record, call, options, second, second_dtype, pending_checked, second_in_weights, in_place)
            return
    _applied(plan, record, operation, call, options, second, second_dtype, pending_checked, second_in_weights, in_place)


def _score_lent(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, options: List[Float64],
                second: MemberMatrix, second_dtype: Int, pending_checked: Bool, second_in_weights: Bool,
                in_place: Bool) raises:
    """A SCORE given y or weights in slots (lane w1143): where they lie (`_score_there`), else the host's own body over their
    words, brought home here, each once and counted: a y it refuses, or a state that scores by host words after all."""
    if (call.flags & MEMBER_FAMILY_QUERY) == 0 and _score_there(plan, record, call, options):
        return
    var y_home = List[Float32]()
    var w_home = List[Float32]()
    if call.y.home == MEMBER_HOME_HANDOFF:
        y_home = member_handoff_home(plan.route, call.y)
        call.y = MemberMatrix(member_words_view(y_home, call.y.rows, call.y.cols).data, call.y.rows, call.y.cols,
                              call.y.dtype)
    if call.weights.home == MEMBER_HOME_HANDOFF:
        w_home = member_handoff_home(plan.route, call.weights)
        call.weights = MemberMatrix(member_words_view(w_home, call.weights.rows, call.weights.cols).data, call.weights.rows,
                                    call.weights.cols, call.weights.dtype)
    if plan.family == MEMBER_FAMILY_SEQUENCE:
        # (lane w1183) and its lengths, where a session lent them in a slot
        _applied(plan, record, MEMBER_OP_SCORE, call, sequence_score_words_home(plan.route, options), second, second_dtype,
                 pending_checked, second_in_weights, in_place)
    else:
        _applied(plan, record, MEMBER_OP_SCORE, call, options, second, second_dtype, pending_checked, second_in_weights, in_place)
    _ = len(y_home)  # read through the call's views above
    _ = len(w_home)


def _score_codes_op(plan: MemberPlan, record: MemberSchemaRecord, state: Int, mut width: Int) raises -> Int:
    """The operation that leaves a classifier's codes for its score in a slot (`_codes_op`); -1: none, or a score that is not
    the plain accuracy of one column of codes, or of one a step (a label indicator, an outlier_label that is no class)."""
    if member_labels_indicator_family(plan.family, record.fit_words) and (
            # (audit w1152a: a recurrent state answers one code a sequence unless it was fitted on an indicator)
            plan.family != MEMBER_FAMILY_SEQUENCE or _member_cols(plan, state, MEMBER_OP_PREDICT, 0) > 1):
        return -1
    if _outlier_decoded(plan, record, MEMBER_OP_PREDICT):
        return -1
    return _codes_op(plan, record, state, True, width)


def member_host_score_reads(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> Bool:
    """Whether the state's `score` reads y, and the weights, in slots (lane w1143; core/member_score_there.mojo): what capi
    `_member_reads_inside` tells a session, once a score of one. A few compares and two or three member questions."""
    if score_member_reads(plan, record, state):
        return True
    var classifier = False
    if not score_kind_there(plan, record, state, classifier):
        return False
    if not classifier:
        return member_answers_there(plan, state, MEMBER_OP_PREDICT)
    var width = 1
    var op = _score_codes_op(plan, record, state, width)
    return op == MEMBER_OP_PREDICT if len(record.labels) > 1 else op >= 0  # (`_score_outputs_there`)


def _predicted_there(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut predict: MemberCall,
                     words: List[Float64]) raises:
    """`_score_there`'s one prediction, by the record's call words, or by `words` where the score has some of its own."""
    if len(words) > 0:
        _applied(plan, record, operation, predict, words, MemberMatrix(), -1, False, False, False)
    else:
        _applied(plan, record, operation, predict, record.call_words, MemberMatrix(), -1, False, False, False)


def _score_steps_of(plan: MemberPlan, record: MemberSchemaRecord, x: MemberMatrix) -> Int:
    """The rows a sequence's prediction is scored as: X's steps for a recurrent network of output='sequence', else 1."""
    return x.steps if (plan.family == MEMBER_FAMILY_SEQUENCE and x.steps > 1 and len(record.fit_words) > 1
                       and record.fit_words[1] != 0.0) else 1


def _score_outputs_there(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, y: MemberMatrix,
                         mut predict: MemberCall) raises -> Bool:
    """`_score_there` of a classifier fitted on SEVERAL LABEL COLUMNS (lane w1196): the share of the rows whose every output is
    predicted, by the weights, over y's codes among each output's classes and the codes the member's predict writes, both in
    slots. The host's body has scikit-learn's test of the two types first (`member_labels_check_outputs_targets`): y of
    more than two numbers goes to it, whose words refuse it, and a fit on more never comes here
    (`score_labels_paired`). Before, y came home, and so did the predictions."""
    var width = 1
    if _score_codes_op(plan, record, call.state, width) != MEMBER_OP_PREDICT or y.cols != len(record.labels):
        return False
    var own = List[MemberLabels]()
    var truth = MemberLeft(score_columns_there(plan.route, y, record.labels, record.name, own))
    if not truth.slot.given() or (record.score != SCHEMA_SCORE_MEMBER and not score_labels_paired(own)):
        return False
    var classes = 1
    for j in range(len(record.labels)):  # small-loop(the outputs)
        classes = max(classes, record.labels[j].count())
    var said = MemberLeft(member_handoff_new(plan.route, y.rows, y.cols, MEMBER_I32))
    predict.dst = said.slot.view()
    _predicted_there(plan, record, MEMBER_OP_PREDICT, predict, List[Float64]())
    var weights = member_x_word(call.weights) if call.weights.given() else 0
    call.value = seam_score_accuracy_weighted(member_x_word(truth.slot.view()), member_x_word(said.slot.view()), y.rows, classes,
                                              weights, y.cols)
    _ = truth.slot.given()  # (the slots, read through their words above)
    _ = said.slot.given()
    return True


def _score_there(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall, options: List[Float64]) raises -> Bool:
    """`_score_composed` where X, y and the weights lie (lane w1143): the predictions left in a slot, the accuracy or the R^2
    of the vectors there. True: `call.value` is the score. False: nothing was made of the call, and the host's body answers
    or refuses. Once per such score: the member's predict, y's coding or its finite test, one metric. (audit w1152a) A
    recurrent network's too: `options` hold its `lengths`, which its prediction takes, and with output='sequence' every
    step is a row of the score, weighed by its validity times its sequence's weight, as the host's body weighs it."""
    if score_member_there(plan, record, call, options):
        return True
    var classifier = False
    if not score_kind_there(plan, record, call.state, classifier) or not score_vectors_there(call):
        return False
    var rows = call.x.rows
    var y = call.y
    y.dtype = y.dtype & 255
    if y.dtype != MEMBER_F32 and y.dtype != MEMBER_I32:
        return False
    var outputs = max(y.cols, 1)
    var steps = _score_steps_of(plan, record, call.x)
    var sent = List[Float32]()  # lengths given as numbers
    var lengths = 0  # their address, or the word of the slot a session lent them in (lane w1183); 0: none
    var words = List[Float64]()  # a prediction's own option words, given `lengths` alone
    if plan.family == MEMBER_FAMILY_SEQUENCE:
        var given = 0
        lengths = sequence_score_slot(options, given)
        if lengths == 0:
            sent = sequence_score_lengths(options)
            given = len(sent)
            lengths = Int(sent.unsafe_ptr()) if given > 0 else 0
        if outputs % steps != 0 or (lengths != 0 and given != rows):
            return False  # (the host's bodies refuse either in their words)
        if lengths != 0:
            words = sequence_score_predict_words(options)
    var held = List[MemberLeft]()  # the slots the steps' labels and weights are read in
    var weights = 0
    var predict = MemberCall(plan.route, call.state)
    predict.x = call.x
    if classifier and len(record.labels) > 1:
        return _score_outputs_there(plan, record, call, y, predict)
    if classifier:
        var width = 1
        var op = _score_codes_op(plan, record, call.state, width)
        if op < 0 or outputs != steps:
            return False
        if steps > 1:
            y = handed_score_steps(plan.route, y, rows, steps, lengths, held)
        var truth = MemberLeft(score_codes_there(plan.route, y, record.labels[0], record.name))
        if not truth.slot.given():
            return False
        var scores = op != MEMBER_OP_PREDICT
        var said = MemberLeft(member_handoff_new(plan.route, rows, width if scores else steps,
                                                 MEMBER_F32 if scores else MEMBER_I32))
        predict.dst = said.slot.view()
        _predicted_there(plan, record, op, predict, words)
        weights = handed_score_weights(plan.route, rows, steps, lengths, call.weights, held)
        var codes = MemberLeft(MemberHandoff())
        var classes = record.labels[0].count()
        if scores:
            codes.slot = member_handoff_largest(said.slot, classes)
        var predicted = member_x_word(codes.slot.view() if scores else said.slot.view())
        if weights != 0:
            call.value = seam_score_accuracy_weighted(member_x_word(truth.slot.view()), predicted, rows * steps, classes,
                                                      weights)
        else:
            call.value = seam_score_accuracy(member_x_word(truth.slot.view()), predicted, rows * steps)
        _ = said.slot.given()  # (the slots, read through their words above)
        _ = codes.slot.given()
        _ = truth.slot.given()
        _ = len(held)
        _ = len(sent)  # (and the lengths, through their address)
        return True
    if (not member_answers_there(plan, call.state, MEMBER_OP_PREDICT)
            or _member_said(plan, call.state, MEMBER_OP_PREDICT, call.x.cols, outputs) == MEMBER_F64
            or (outputs > 1 and _member_cols(plan, call.state, MEMBER_OP_PREDICT, call.x.cols) != outputs)):
        return False  # (float64 predictions are scored as they were written, on the host)
    var targets = MemberLeft(MemberHandoff())
    if y.dtype == MEMBER_I32:
        targets.slot = member_y_floats(plan.route, y)
        y = targets.slot.view()
    elif not member_handoff_finite(plan.route, y):
        return False
    var answer = MemberLeft(member_handoff_new(plan.route, rows, outputs))
    predict.dst = answer.slot.view()
    _predicted_there(plan, record, MEMBER_OP_PREDICT, predict, words)
    weights = handed_score_weights(plan.route, rows, steps, lengths, call.weights, held)
    call.value = seam_score_r2_weighted(member_x_word(y), member_x_word(answer.slot.view()), rows * steps, outputs // steps,
                                        weights)
    _ = targets.slot.given()  # (the slots, read through their words above)
    _ = answer.slot.given()
    _ = len(held)
    _ = len(sent)  # (and the lengths, through their address)
    return True


def _score_composed(plan: MemberPlan, record: MemberSchemaRecord, mut call: MemberCall,
                    options: List[Float64]) raises:
    """SCORE through PREDICT and a metric (spec C25): the member's PREDICT into a core buffer (its class codes, or
    its float32 values), then the metric in core (core/member_score.mojo) into `call.value`. y: class codes or the
    fit's labels (mapped to codes as a labelled SCORE maps them; a label the fit did not see is a miss) for
    accuracy, float32 targets for R^2. sample_weight (`call.weights`, lane PASS2-WIRE, afam2-g item 5): the
    weighted accuracy and the weighted R^2, as each class's Python score computes them. The predict runs with the
    state's call-stage option words (`record`'s, spec C22) as `member_host_apply`'s predict does (afam2-g item 5:
    a recurrent `_predict` reads its chunk from them). Once per score call. `options`: the SCORE's own words (the
    record's call words with its keywords packed: `member_host_call`); a recurrent classifier's score given `lengths`
    (lack-b3 W-SEQ-SCORE, lane wire-core3) hands them to its predict re-laid as the predict's words and weighs each
    step by its validity (`sequence_step_weights`); every other score reads the record's call words as before."""
    var x_held = List[Float32]()
    var y_held = List[Float32]()
    var w_held = List[Float32]()
    var codes = List[Int32]()
    var mask = record.mask
    ref est = record.name  # the schema estimator's name (a composed SCORE exists only for a state made by name)
    var labelled = _labelled(record)
    if not call.y.given():
        raise Error("TypeError: " + est + ".score() missing 1 required positional argument: 'y'")
    # EllipticEnvelope (XDECOMP kind 14; lane parity-classic2): its door's own row and weight refusals before the
    # accuracy's (bindings/mcd_native_door.mojo `elliptic_score` :98-108). Two integer compares per composed score
    var envelope = plan.family == MEMBER_FAMILY_XDECOMP and record.kind == 14
    var xg_held = List[UInt8]()
    # A SPARSE X (lane sparse): the PREDICT method's C60 rule (the score composes it), once (one bit test otherwise)
    var sp_held = MemberSparseHeld()
    if record.index >= 0 and sparse_given(call.x):
        member_host_sparse_x(schema_estimator_ref(record.index)[], plan.family, record.words, MEMBER_OP_PREDICT, -1,
                             call, sp_held, mask)
    # X AS GIVEN (audit-p3-n-prophet X1): one AND for every other state; its layout bit resolved (lane AUDIT-W2-CORE)
    member_host_x_admit(call, mask, x_held, xg_held)
    # the predict's X test where the Python GPU door makes it (KernelSvm's query rule; CPU column: the host scan)
    # a fingerprint SVC / SVR: shape-checked as the door does, never scanned as float32 features (audit-p3-m-svm SN2')
    var fingerprint = kernel_svm_fingerprint(plan.family, record.words)
    # a hand-off slot (lane w833): never scanned here; the member tests it on the device (`_apply`'s rule)
    var handed = call.x.home == MEMBER_HOME_HANDOFF
    # (lane w1101) the trees and forests: X's one test is their member's prediction's (a NaN goes by the model's missing
    # sides), so none is made here
    var deferred = handed or member_host_x_deferred_kernel_svm(
        plan, MEMBER_OP_PREDICT, record.precomputed or not record.named()) or fingerprint or (
        member_host_tree_family(plan.family))
    if fingerprint:
        seam_ksvm_fp_admit_shape(call.x, est)
    elif (mask & MEMBER_X_AS_GIVEN) == 0:
        member_host_admit_shape(plan.family, record.kind, MEMBER_OP_PREDICT, call.x, est)
    member_host_admit(plan.family, record.kind, mask, MEMBER_OP_PREDICT, call.x, MemberMatrix(), MemberMatrix(), 0,
                      est, deferred)
    if len(record.no_x_ops) > 0 and not call.x.given() and record.no_x(MEMBER_OP_SCORE, -1):
        # lane w743: score(None, y) of an estimator whose answer reads no X (DummyClassifier, DummyRegressor: scikit-learn
        # predicts len(y) rows): y's rows. One length test for every other composed score
        call.x = MemberMatrix(0, call.y.rows, 1)
    var rows = call.x.rows
    # output='sequence' (lane mlpseq WIRING 2, applied by lane wire-core): a recurrent classifier fitted with one label
    # per step predicts `per` codes per sequence; Python scores every step (bindings/xseq_neural_native_door.mojo
    # `xseq_rnn_sequence_score`): y and the prediction flattened to n T rows, the steps' weights. One OUTPUTS call per
    # score of a SEQUENCE state; one compare for every other family
    var per = 1
    var indicator = labelled and member_labels_indicator_family(plan.family, record.fit_words)
    if plan.family == MEMBER_FAMILY_SEQUENCE and record.score == SCHEMA_SCORE_ACCURACY and not indicator:
        per = _member_cols(plan, call.state, MEMBER_OP_PREDICT, call.x.cols)
    # W-SEQ-SCORE (lane wire-core3): a recurrent classifier's score(lengths=): the lengths (one copy) and the predict's
    # words carrying them; one family compare for every other score. Read before y: the lengths say which steps' labels
    # are read
    var seq_lengths = List[Float32]()
    var seq_words = List[Float64]()
    if plan.family == MEMBER_FAMILY_SEQUENCE:
        seq_lengths = sequence_score_lengths(options)
        if len(seq_lengths) > 0:
            if len(seq_lengths) != rows:
                raise Error("ValueError: lengths must hold one length per sequence (" + String(rows) + ")")
            seq_words = sequence_score_predict_words(options)
    var seq_starts = List[Int]()
    var seq_held = List[UInt8]()
    if per > 1:
        var count = call.y.rows * max(call.y.cols, 1)
        if count != rows * per:
            # the door's reshape of y to one row per step (`xseq_reshape(y, (n T,))`), NumPy's words
            raise Error("ValueError: cannot reshape array of size " + String(count) + " into shape ("
                + String(rows * per) + ",)")
        # y (n, T) in any layout (column-major as R, Julia and MATLAB hold it) or n T labels, as one vector in sequence
        # order; labels given with lengths are read at the valid steps only (a padded step's label is not read: it is
        # weighed 0 below) and their codes laid out n x T after the coding (`sequence_step_codes`). Class codes are read
        # at every step. A view of y when every step is read and y is row-major
        var lengths_at = Int(seq_lengths.unsafe_ptr()) if labelled and len(seq_lengths) > 0 else 0
        call.y = sequence_step_labels(call.y, rows, per, lengths_at, len(seq_lengths), String("score"), seq_starts,
                                      seq_held)
    elif call.y.rows != rows:
        if envelope:
            raise Error("y and X have different numbers of rows")  # the EllipticEnvelope door's words (:101)
        # w49-native (job 0104 parity_a members row 21): scikit-learn's words, then the old package's score words
        # (216b2387dc bindings/classical_labels_door.mojo:1767 "y_true and y_pred lengths differ", which its forest,
        # logistic, linear and GP scores raised): both texts callers match on, in one refusal (core/member_abi.mojo)
        raise member_score_lengths_refusal(rows, call.y.rows)
    var weights = 0
    var predict = MemberCall(plan.route, call.state)
    predict.x = call.x
    if handed:
        predict.flags |= member_host_handed_flags(plan.family, record.kind)
    elif member_host_tree_family(plan.family):
        predict.flags |= member_host_x_flags(plan.family, True)  # X's one test, left to the prediction above
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        predict.flags |= MEMBER_X_NONFINITE  # (as `_apply` tells a meta-estimator)
    # lane old-python-core r2 F8: a table X's category keys go with its X (GradientBoostingRegressor's R^2, a weighted
    # score): the predict codes its categorical columns from them; two view copies (rows 0 for every other call)
    predict.x_text = call.x_text
    predict.x_text_info = call.x_text_info
    member_host_sparse_carry(call, predict, sp_held)  # a sparse X's member form (lane sparse; one compare otherwise)
    if len(seq_words) > 0:
        predict.flags |= MEMBER_FIT_OPTIONS
        predict.params = Int(seq_words.unsafe_ptr())
        predict.param_count = len(seq_words)
    elif len(record.call_words) > 0:
        # the call-stage params' option words (spec C22), as every other non-fit call of the state reads them (the
        # record's own words, no copy)
        predict.flags |= MEMBER_FIT_OPTIONS
        predict.params = Int(record.call_words.unsafe_ptr())
        predict.param_count = len(record.call_words)
    # lane labels-2d: a MULTI-OUTPUT labelled fit (the k-NN classifiers' rows x outputs y) scores as scikit-learn's
    # accuracy scores a 2-D y: y_true and y_pred typed after the predict (`member_labels_check_outputs_targets`), a
    # multilabel indicator scored by SUBSET accuracy (a row right when every output is); one length test for every
    # other score
    var outs = len(record.labels) if labelled else 1
    # lane w1047: a model fitted on a multilabel indicator predicts one 0 / 1 word a label, and its score is the same
    # subset accuracy: one OUTPUTS ask a score of an MLP or CNN classifier, one compare for every other family
    var several = outs > 1
    if record.score == SCHEMA_SCORE_ACCURACY or record.score == SCHEMA_SCORE_MEMBER_OR_ACCURACY:
        var labels_wide = 1
        if indicator:
            labels_wide = _member_cols(plan, call.state, MEMBER_OP_PREDICT, call.x.cols)
        if labels_wide > 1:
            member_labels_indicator_truth(call.y, rows, labels_wide, est, codes)
            per = labels_wide
            several = True
        elif outs > 1:
            member_labels_codes_columns(record.labels, call.y, est, codes)  # rows x outputs, each by its own classes
            per = outs
        elif labelled:
            member_labels_codes(record.labels[0], call.y, est, codes)
            # the valid steps' codes laid out n x T, 0 at a padded step (weighed 0 below); nothing without lengths
            sequence_step_codes(codes, rows, per, seq_starts, String(""))
        if labelled and _outlier_decoded(plan, record, MEMBER_OP_PREDICT):
            # lane doors-meta D4: y holding a given outlier_label that is no class is a hit where the predict answers
            # that label (core/outlier_label_decode.mojo); four compares for every other labelled score
            outlier_score_codes(record, call.y, est, codes)
        if not labelled:
            var y = call.y
            var y_codes = y.dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
            # lane core-labels-out (NOT_IN_CORE row 4): int64 codes are narrowed here once (python_capi `_score_y` copied
            # them to int32 itself: EllipticEnvelope's +-1)
            var floats = y_codes == MEMBER_F32 or y_codes == MEMBER_F64
            if (y_codes != MEMBER_I32 and y_codes != MEMBER_I64 and not floats) or y.cols != 1:
                raise Error("TypeError: mojolearn core: " + est + ".score takes y as int32 class codes (one column) "
                    + "or, for a fit on numeric labels, the labels")
            codes = List[Int32](unsafe_uninit_length=rows * per)
            if floats:
                # w49-native (job 0104 parity_a search row 5): a float y of whole labels (EllipticEnvelope's +-1.0, as
                # scikit-learn's accuracy_score takes them) was refused. Read as float64 once (`member_convert`), each
                # value whole and int32 or refused in words (a fraction is a continuous target, never truncated
                # into a hit); one compare for an integer y
                var wide = List[Float64](unsafe_uninit_length=rows * per)
                member_convert(y.data + y.offset * y.stride * member_dtype_bytes(y_codes), y_codes, y.stride,
                               Int(wide.unsafe_ptr()), MEMBER_F64, rows * per, 1, False)
                for i in range(rows * per):  # small-loop(the score's y labels, as member_convert's own copy)
                    var v = wide[i]
                    if not (v >= -2147483648.0 and v <= 2147483647.0) or v != Float64(Int64(v)):  # NaN fails the range
                        raise Error("ValueError: mojolearn core: " + est + ".score: y holds " + String(v)
                            + ", which is no class label (classification metrics take whole labels, not a continuous "
                            + "target)")
                    codes[i] = Int32(Int64(v))
            else:
                member_convert(y.data + y.offset * y.stride * member_dtype_bytes(y_codes), y_codes, y.stride,
                               Int(codes.unsafe_ptr()), MEMBER_I32, rows * per, 1, False)
        var predicted = List[Int32](unsafe_uninit_length=rows * per)
        # n x T codes for a per-step classifier (lane mlpseq; the member's `_predict_options_body`), n x 1 otherwise
        predict.dst = MemberMatrix(Int(predicted.unsafe_ptr()), rows, per, MEMBER_I32)
        try:
            _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
            if member_host_sparse_retry(predict, sp_held, plan.family):
                _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)  # naive Bayes' NB_CSR_DENSIFY (lane sparse)
        except error:
            if deferred:
                member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
            raise error^
        if several:
            # lane labels-2d: the subset accuracy's rows, one miss word per row (0 right, 1 not) against a truth of
            # zeros, which the one accuracy below reads (plain or weighted, one row a cell); a multi-output score only.
            # First scikit-learn's `_check_targets` (audit labels-2d D1): a mix, or multiclass- / continuous-multioutput,
            # refused in its words; a label outside the fit's classes is then a miss, as its value differs from y_pred's
            # (an indicator model's y was typed when it was read, `member_labels_indicator_truth`)
            if outs > 1:
                member_labels_check_outputs_targets(record.labels, call.y, Int(predicted.unsafe_ptr()), rows)
            var missed = member_labels_subset_misses(Int(codes.unsafe_ptr()), Int(predicted.unsafe_ptr()), rows, per)
            codes = List[Int32](length=max(rows, 1), fill=Int32(0))
            predicted = missed^
            per = 1
        if per > 1:
            weights = _weights_of_steps(call, rows, per, seq_lengths, "accuracy_score", w_held)
        else:
            if envelope and call.weights.given():
                # the EllipticEnvelope door's checks of sample_weight after its predict (:104-108), in its words, then
                # the accuracy's own (`_score_weights`: finite, nonnegative, a positive total). A C vector is n x 1
                # (or n x 0); more columns are Python's 2-D array
                if call.weights.cols > 1:
                    raise Error("mojolearn: sample_weight must be 1-D, got 2-D")
                if call.weights.rows != rows:
                    raise Error("sample_weight and X have different numbers of rows")
            weights = _score_weights(call, rows, "accuracy_score", w_held)
        if weights != 0:
            # the fit's class count: the labels' (a fit on numeric labels) or the fitted state's
            var k = record.labels[0].count() if labelled else member_host_shape(plan, call.state, mask, record.kind,
                                                                                record.fitted_shape)[2]
            call.value = seam_score_accuracy_weighted(Int(codes.unsafe_ptr()), Int(predicted.unsafe_ptr()),
                                                      rows * per, k, weights)
        else:
            call.value = seam_score_accuracy(Int(codes.unsafe_ptr()), Int(predicted.unsafe_ptr()), rows * per)
        _ = len(predicted)
        _ = len(w_held)
    else:
        # the composed R^2 reads float32 targets (member_score_r2_weighted below), so y is cast
        # for EVERY state here (lane AUDIT-W2-CORE: W2-CORE skipped the cast for a y-AS-GIVEN state, whose float64 y the
        # metric would then read as float32 words); the member never reads this y
        # lane core-labels-out (NOT_IN_CORE row 4): a regressor's integer y is targets, cast here (`ints`), as every
        # adapter copied it to float64 itself (python_capi `_score_y` -> `_target_in`)
        call.y = member_host_cast(call.y, True, y_held)
        var targets = call.y.cols if call.y.cols > 0 else 1
        var y = call.y
        if y.stride != targets or y.offset != 0:
            raise Error("ValueError: mojolearn core: " + est + ".score takes y as dense rows")
        if record.score == SCHEMA_SCORE_R2 and targets != 1 and member_host_shape(
                plan, call.state, mask, record.kind, record.fitted_shape)[1] != targets:
            # SVR / SVGP and a GPR fitted on one target score one; a GPR fitted on `targets` (lane w708a) is averaged over
            # them. A one-target score pays one compare
            raise Error("ValueError: mojolearn core: " + est + ".score takes y as one target, got " + String(targets)
                + " columns")
        # a NaN or infinite target is refused, never scored to a NaN R^2: the tree doors' words
        # (bindings/trees_public_score_door.mojo:150 `trees_r2`, the metrics' core/metrics_fn_regression.mojo:55). One
        # parallel scan of the dense float32 y per score call (core/host_finite_scan.mojo), before the predict
        if y.rows > 0 and not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y.data),
                                                  y.rows * targets):
            raise Error("mojolearn metrics: y_true contains NaN or infinity; remove or replace the non-finite "
                + "values first")
        # a member whose predict writes float64 (VotingRegressor, BaggingRegressor, a MultiOutputRegressor over a float64
        # base, a StackingRegressor whose final estimator writes float64) refuses a float32 dst: it writes its own
        # float64, which the metric reads as it is (lane w974: it was rounded to float32 first). One OUTPUTS question per
        # score call (audit-p3-e1a SHARED NEED 2 = audit-p3-e0b D); a float32 member then predicts as before
        var native = _member_said(plan, call.state, MEMBER_OP_PREDICT, call.x.cols, targets)
        var wide = native == MEMBER_F64
        var predicted = List[Float64](unsafe_uninit_length=rows * targets if wide else (rows * targets + 1) // 2)
        predict.dst = MemberMatrix(Int(predicted.unsafe_ptr()), rows, targets, MEMBER_F64 if wide else MEMBER_F32)
        try:
            _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
            if member_host_sparse_retry(predict, sp_held, plan.family):
                _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)  # naive Bayes' NB_CSR_DENSIFY (lane sparse)
        except error:
            if deferred:
                member_host_entry_refuse(error, est, plan.family)  # the deferred test's refusal in the door's words
            raise error^
        # (audit w1152a) a recurrent regressor of output='sequence': every step is a row of the score, as its member scores a y
        # of one step a row (sequence/sequence_member.mojo `_score_steps`), and with `lengths` a valid one. The steps were
        # averaged as so many targets, the padded ones among them
        var steps = _score_steps_of(plan, record, call.x)
        if targets % steps != 0:
            steps = 1  # (the member refused such a width above)
        if steps > 1:
            weights = _weights_of_steps(call, rows, steps, seq_lengths, "r2_score", w_held)
        else:
            weights = _score_weights(call, rows, "r2_score", w_held)
        # the one R^2 body (metricsfn/member_score.mojo); it refuses a NaN or infinite prediction itself, as
        # scikit-learn's r2_score does, by its sums (no scan of the predictions here)
        call.value = seam_score_r2_weighted(y.data, Int(predicted.unsafe_ptr()), rows * steps, targets // steps, weights, wide)
        _ = len(predicted)
    _ = sp_held.form  # its CSR, dense copy and record are read through the predict's views (lane sparse)
    _ = len(x_held)  # read through the views above: keep them alive past the metric
    _ = len(seq_held)  # a per-step y's gathered labels, read through call.y
    # read by the predict through predict.params (W-SEQ-SCORE) in BOTH arms (lane w697: it was named in the labels arm
    # only, so a regressor's predict read the freed option words)
    _ = len(seq_words)
    _ = len(xg_held)
    _ = len(y_held)
    _ = len(w_held)
    _ = len(codes)


def member_host_outputs(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, features: Int,
                        targets: Int, rows: Int = 0, steps: Int = 0) raises -> List[Int]:
    """[columns per row, dtype, rows the member writes (0: one per X row)] of `operation`'s output for a call of
    `features` X columns and `targets` y columns (MEMBER_OP_OUTPUTS; dtype -1: the member does not say). `rows` the
    coming call's X rows (0 not known): a member whose output rows are not X's (ProphetForecaster: series x times;
    audit-p3-n-prophet X6) answers them in OUTPUTS as `call.dst.rows`. `steps` a rank-3 X's steps (its second extent;
    0 a matrix X): the member's sizing reads them as its call does (fix-csmoke audit: Xdawn's csp_space transform of a
    rank-3 X was refused by every adapter's mojolearn_member_output_form; the lane passed them on the RESULT path
    only). A classifier fitted on numeric labels answers its PREDICT in the labels' dtype (float64 or int64), read in
    its `record`."""
    var call = MemberCall(plan.route, state)
    call.flags = operation
    call.x.rows = rows
    call.x.cols = features
    call.x.steps = steps
    call.y.cols = targets
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    var answer: List[Int] = [call.out_cols, call.out_dtype, call.dst.rows]
    var asked = member_present_asked_dtype(plan.family, record.kind, record.fit_words, operation)
    if asked >= 0:
        answer[1] = asked
    if operation == MEMBER_OP_PREDICT and state != 0 and _labelled(record):
        answer[1] = record.labels[0].output_dtype()  # TEXT labels: the class index, int32 (lane P3-W1B)
        for j in range(1, len(record.labels)):  # small-loop(the outputs: float64 when any output's labels are)
            # audit-p3-e0b F4 (`_trees_multioutput.py` predict: int64 when every output's labels are integers)
            if record.labels[j].output_dtype() == MEMBER_F64:
                answer[1] = MEMBER_F64
    if (operation == MEMBER_OP_INVERSE_TRANSFORM and state != 0 and (record.mask & MEMBER_LABEL_TRANSFORMER) != 0
            and len(record.labels) > 0):
        answer[1] = record.labels[0].output_dtype()  # a label transformer's inverse answers its labels (lane M-PREP)
    if call.dst.steps > 0:
        # a RANK-3 answer, its last extent (VotingClassifier.transform with flatten_transform=False: members x rows x
        # classes): a fourth word, read by core/member_present_entry.mojo. One compare per sizing call
        answer.append(call.dst.steps)
    return answer^


def _outlier_decoded(plan: MemberPlan, record: MemberSchemaRecord, operation: Int) -> Bool:
    """Lane doors-meta D4: a PREDICT of a RadiusNeighborsClassifier made with a given outlier_label, whose outlier
    rows may carry the code one past the classes (core/outlier_label_decode.mojo). Family and op compares first."""
    return (plan.family == MEMBER_FAMILY_NEIGHBORS and operation == MEMBER_OP_PREDICT
            and record.name == "RadiusNeighborsClassifier" and outlier_label_given(record))


def _x_optional(record: MemberSchemaRecord, operation: Int) raises -> Bool:
    """Lane doors-meta P5: the plain method of `operation` (no query) takes an OPTIONAL X ("X:F32[n,d]?": its inputs
    hold SCHEMA_INPUT_X beside SCHEMA_INPUT_NO_X), so its X-less call is the same method without X, not a method of
    keywords only. Once per sizing call of a state with an X-less method."""
    if not record.named():
        return False
    ref e = schema_estimator_ref(record.index)[]
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per sizing call)
        if e.methods[i].op == operation and e.methods[i].query < 0:
            return (e.methods[i].inputs & SCHEMA_INPUT_X) != 0 and (e.methods[i].inputs & SCHEMA_INPUT_NO_X) != 0
    return False


#: The words of `member_host_outputs_sized`'s refusal of an output its call sizes (a query method whose schema size
#: rule is neither base, scalar nor square: staged_predict, apply, sample_y, mahalanobis ...). core/
#: member_present_entry.mojo `member_present_output_into` presents such an output as a RESULT of unknown width on the
#: same words (audit fix-py-conf), as the fit-output ask does on `_WIDTH_AFTER_FIT`. Lane w17-core: defined in
#: core/member_abi.mojo, so a member that sizes nothing before its call (`member_outputs_in_result`) says the same words
from core.member_abi import MEMBER_NOT_SIZED_BEFORE_CALL


def member_host_query_sized(plan: MemberPlan, state: Int, operation: Int, query: Int, rows: Int, features: Int,
                            targets: Int, steps: Int) -> List[Int]:
    """[rows, columns, dtype] of family query `query` asked AS ITSELF (the member's OUTPUTS with MEMBER_FAMILY_QUERY and
    the query's block, as `member_host_call_result` asks a query with no size rule), when the member answers its rows
    and columns; empty when it refuses or answers none (the caller keeps its own rule). Lane w14-core item 6: a staged
    query whose member sizes it (a forest's staged_predict: rows x (trees * outputs), the outputs a classifier's
    classes) was sized as predict's columns x the stage count, one column per stage for a classifier, so every
    adapter's dst was refused "the staged buffer holds rows x (trees * outputs)". Once per staged sizing call."""
    var ask = MemberCall(plan.route, state)
    ask.flags = operation | MEMBER_FAMILY_QUERY
    ask.block = query
    ask.x.rows = rows
    ask.x.cols = features
    ask.x.steps = steps
    ask.y.cols = targets
    try:
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
    except:
        return List[Int]()
    if ask.dst.rows <= 0 or ask.out_cols <= 0 or ask.out_cols == MEMBER_COLS_ZERO_WIDTH:
        return List[Int]()
    var answer: List[Int] = [rows if rows > 0 else ask.dst.rows, ask.out_cols,
                             ask.out_dtype if ask.out_dtype >= 0 else MEMBER_F32]
    # (lane w520-s4a) a member that knows its FITTED stage count (an early-stopped boosting's n_estimators_, not its
    # n_estimators) reports it in `value`: the fourth word, the rank-3 answer's stages (`member_present_output_into`)
    if ask.value >= 1.0:
        answer.append(Int(ask.value))
    return answer^


def member_host_outputs_sized(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, query: Int,
                              rows: Int, features: Int, targets: Int, steps: Int = 0) raises -> List[Int]:
    """[rows, columns, dtype] of the output of (`operation`, `query`: -1 none) for a coming call of `rows` X rows,
    `features` X columns and `targets` y columns: THE SIZING OF THE TWO-CALL PROTOCOL (ask, allocate, call; lane
    P3-W1B, mojolearn_member_outputs). A plain method: `member_host_outputs` (the member's OUTPUTS, which an unfitted
    state answers where the member reads its NEW words: KMeans' fit_transform width) and the call's rows. A QUERY
    method (a state made by name): its schema method's `size_rule`: SCHEMA_SIZE_SCALAR one float64; SCHEMA_SIZE_BASE
    the sizing of the method its schema "size_as" names (`size_op`: predict_log_proba as predict_proba; lane
    AUDIT-W1B); any other is refused in words, never answered
    with the base operation's width (kneighbors' k columns are not predict's). A method without X (its rows come from
    its keywords) is refused in words likewise. Once per sizing call; nothing here runs on a fit or a call."""
    # a label transformer's transform / inverse (LabelEncoder, LabelBinarizer, MultiLabelBinarizer: X-less methods of
    # y) is sized by its member as a plain method (audit-p3-m-prep SN3); two compares for every other state
    var label_sized = query < 0 and (record.mask & MEMBER_LABEL_TRANSFORMER) != 0 and (
        operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_INVERSE_TRANSFORM)
    if (query < 0 and not label_sized and len(record.no_x_ops) > 0 and record.no_x(operation, query)
            and _x_optional(record, operation)):
        # lane doors-meta P5: a PLAIN method whose X is optional ("X:F32[n,d]?": the radius estimators' predict /
        # predict_proba, X None the training rows) is sized as a plain method: its member's OUTPUTS answers the rows
        # it writes when X is not given (`rows` 0: the fitted rows, `call.dst.rows`), else the call's rows. Only a
        # state that has an X-less method pays the schema walk
        var plain = member_host_outputs(plan, record, state, operation, features, targets, rows, steps)
        var own_rows = plain[2]
        plain[2] = plain[1]
        plain[1] = plain[0]
        plain[0] = rows if (rows > 0 or own_rows <= 0) else own_rows
        return plain^
    if query >= 0 or (not label_sized and len(record.no_x_ops) > 0 and record.no_x(operation, query)):
        if not record.named():
            raise Error("ValueError: mojolearn core C API: a query method is sized by the schema: make the state by "
                + "name (mojolearn_estimator_new_named)")
        ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE: was built per sizing call)
        var rule = -1
        var sized_as = operation
        var name = String("")
        var vector_of_rows = False
        var vector_dtype = MEMBER_F32
        for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per sizing call)
            if e.methods[i].op == operation and e.methods[i].query == query:
                # the schema's size rule (a query's; an X-less method's own when GEN writes one: "size_square")
                rule = e.methods[i].size_rule
                # lane nf-pa: a query taking X whose output is "[n]" (shape_form VECTOR: one value per X row,
                # MinCovDet / EllipticEnvelope.mahalanobis) is sized by the call's rows, which the inputs do give
                vector_of_rows = (e.methods[i].shape_form == SCHEMA_SHAPE_FORM_VECTOR
                                  and (e.methods[i].inputs & SCHEMA_INPUT_X) != 0
                                  and (e.methods[i].inputs & SCHEMA_INPUT_NO_X) == 0)
                vector_dtype = e.methods[i].output_dtype
                if e.methods[i].size_op >= 0:
                    # lane AUDIT-W1B: the schema's "size_as" (NB / LDA / QDA predict_log_proba, op PREDICT, sized as
                    # predict_proba: the class count, not predict's one column)
                    sized_as = e.methods[i].size_op
                name = e.methods[i].name.copy()
        if name.byte_length() == 0:
            raise Error(member_host_no_method(record, operation, query))  # the one refusal of a method the class lacks
        if rule == SCHEMA_SIZE_SCALAR:
            var scalar: List[Int] = [1, 1, MEMBER_F64]
            return scalar^
        if rule == SCHEMA_SIZE_SQUARE:
            # d x d, d the member's OUTPUTS width of the method's op (get_precision / get_covariance: audit-new-finance 2)
            var sq = member_host_outputs(plan, record, state, sized_as, features, targets, 0, steps)
            var square: List[Int] = [sq[0], sq[0], sq[1]]
            return square^
        if rule == SCHEMA_SIZE_UNKNOWN and vector_of_rows and rows > 0:
            var by_rows: List[Int] = [rows, 1, vector_dtype]
            return by_rows^
        if rule != SCHEMA_SIZE_BASE:
            raise Error("NotImplementedError: mojolearn core C API: the output of " + e.name + "." + name + " "
                + MEMBER_NOT_SIZED_BEFORE_CALL + " (its shape names a size the inputs do not give): pass its dst in "
                + "the shape the C header documents for it, or read it as a RESULT")
        var base_answer = member_host_outputs(plan, record, state, sized_as, features, targets, 0, steps)
        # [cols, dtype, member rows] reordered in place into [rows, cols, dtype] (lane care-spine: one list per sizing
        # call, the member's answer; a second list was built per call)
        base_answer[2] = base_answer[1]
        base_answer[1] = base_answer[0]
        base_answer[0] = rows
        return base_answer^
    var answer = member_host_outputs(plan, record, state, operation, features, targets, rows, steps)
    # the member's own rows where its output's rows are not X's (audit-p3-n-prophet X6), else the call's; reordered in
    # place into [rows, cols, dtype] (lane care-spine: the sizing call of every two-call predict built a second list)
    var member_rows = answer[2]
    answer[2] = answer[1]
    answer[1] = answer[0]
    answer[0] = member_rows if member_rows > 0 else rows
    return answer^


def member_host_clone(record: MemberSchemaRecord) raises -> MemberNamed:
    """scikit-learn's `clone` of a state made by name (decision (e); audit-a2-julia SN1, `mojolearn_estimator_clone`):
    an UNFITTED state of the same schema estimator from the state's own named values (its nested estimators as the
    construction described them). A META state is refused in words (its nested states are re-admitted from their
    handles: lane p3-e0b's META core). Once per clone."""
    if not record.named():
        raise Error("ValueError: mojolearn core: a clone is made by the schema: make the state by name")
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    if e.family == MEMBER_FAMILY_ENSEMBLE:
        raise Error("NotImplementedError: mojolearn core: a clone of the meta-estimator " + e.name + " is made by the "
            + "META core (its nested states re-admitted from their handles)")
    var made = member_host_new_named(record.index, record.keys, record.values)
    if len(record.kept_arrays) > 0:
        # a keep:false copied array (lane wire-core3): the clone views the same owned words, one reference more
        made.record.keep_arrays_of(record)
    return made^


def member_host_fit_outputs_sized(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int,
                                  rows: Int, features: Int, targets: Int, steps: Int = 0) raises -> List[Int]:
    """[rows, columns, dtype] of a FIT OUTPUT (fit_transform, fit_predict: `operation` the fit_output) for a coming
    fit of `rows` x `features` X and `targets` y columns (`steps` > 0: X of rank 3, `features` its whole row width as
    every other sizing ask gives it, `steps` its second extent: CSP / SPoC's channels, which bound n_components; was
    dropped here, so CSP(n_components=4) on 3 channels was sized 4 wide and its fit refused the dst), from the
    constructor's settings and the new input, NEVER
    the last fit (decision (e); audit-a2-go: a fitted member answers its OUTPUTS from its last fit, PCA with
    n_components=None, a scaler's width): an unfitted state is asked as it is; a FITTED one through its unfitted
    clone (`member_host_clone`), freed after. The C library calls it for a sizing ask it knows is a fit output. Once
    per such sizing call; a fitted state pays one NEW and one FREE of a twin. A fit method the state does not serve
    (a pending entry: LocalOutlierFactor(novelty=True).fit_predict, a Pipeline whose final step has no fit_predict) is
    refused first, in its words, as the fit itself refuses it (one length test for every other state)."""
    _pending_fit_refuse(record, MEMBER_OP_FIT, operation)
    if not record.fitted or not record.named():
        try:
            return member_host_outputs_sized(plan, record, state, operation, -1, rows, features, targets, steps)
        except error:
            return _fit_outputs_before_state(plan, record, operation, rows, features, targets, error^, steps)
    var twin = member_host_clone(record)
    var answer = List[Int]()
    var refused = False
    var why = Error("")
    try:
        answer = member_host_outputs_sized(twin.plan, twin.record, twin.state, operation, -1, rows, features, targets,
                                           steps)
    except error:
        refused = True
        why = error^
    var free = MemberCall(twin.plan.route, twin.state)
    try:
        _ = member_call(twin.plan.member, MEMBER_OP_FREE, free)
    except:
        pass  # best effort: the sizing answer (or its refusal) is the caller's
    if refused:
        return _fit_outputs_before_state(plan, record, operation, rows, features, targets, why^, steps)
    return answer^


def _fit_outputs_before_state(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, rows: Int, features: Int,
                              targets: Int, var why: Error, steps: Int = 0) raises -> List[Int]:
    """A FIT OUTPUT's size where the unfitted state's OUTPUTS refuses ("... output width is known after its fit": a
    scaler, an imputer, a selector, whose width follows the X it is fitted on; lane SFIX-CORE, smoke_w1c.h:74 refused
    StandardScaler's fit_transform sizing): the member asked BEFORE ANY STATE (`call.state` 0, `call.params` the
    state's NEW words, `call.x.cols` the coming X's width), the form every member's OUTPUTS documents as "the width of
    the X it will be fitted on, as a fitted state answers" (preprocessing/scaler_member.mojo, x_prep/select_member.mojo's k).
    A member that refuses that ask too: the first refusal, in its words. Only a refusal that says the width waits for a
    fit is asked again (any other, an operation the member does not serve, stays the answer). Once per such sizing call."""
    var said = String(why)
    if not (said.startswith("NotFittedError") or said.find("known after its fit") >= 0):
        raise why^
    var call = MemberCall(plan.route, 0)
    call.flags = operation
    call.x.cols = features
    call.x.steps = steps
    call.y.cols = targets
    call.params = Int(record.words.unsafe_ptr())
    call.param_count = len(record.words)
    try:
        _ = member_call(plan.member, MEMBER_OP_OUTPUTS, call)
    except:
        raise why^
    # (the NEW words the member read through call.params are the borrowed record's: alive for the whole call)
    var asked = member_present_asked_dtype(plan.family, record.kind, record.fit_words, operation)
    var sized: List[Int] = [rows, call.out_cols, call.out_dtype if asked < 0 else asked]
    return sized^


def member_host_attribute_state(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                                which: Int, item: Int) raises -> MemberNamed:
    """THE READER SIDE OF A HANDLE-VALUED ATTRIBUTE (decision (d); the form audit-p3-e1c built for best_estimator_):
    attribute `which` of source SCHEMA_ATTR_STATE (item `item` of a list, -1 none) of the fitted `state` is a NEW
    state the caller owns, made from the member's exported spec words (word 0 the member KIND of the new state, the
    rest its NEW words: a GP kernel_'s fitted kernel, core/gp_schema.mojo's canonical layout). The C library mints
    it (its state table) and answers it as the int64 RESULT field named the attribute, plus "family". The new state
    is made with no named values (its parameters are its words). Once per read."""
    if which < 0 or which >= len(e.attributes):
        raise Error("ValueError: mojolearn core: " + e.name + " has no attribute " + String(which))
    ref a = e.attributes[which]
    if a.source != SCHEMA_ATTR_STATE:
        raise Error("TypeError: mojolearn core C API: " + e.name + "." + a.name + " is not a state-valued attribute")
    if not record.is_class(e.name):
        raise Error("ValueError: mojolearn core: this state is a " + record.name + ", not a " + e.name)
    # the spec block, kept before the member's EXPORT (which may write call.block) for the fitted blocks after it
    var spec_block = a.block + (item * (a.list_step if a.list_step > 0 else 1) if item >= 0 else 0)
    var lead = 0.0
    var words = _exported_words(plan, state, spec_block, 1, e.name, a.name, lead)
    var kind = Int(lead)
    # the new state's family: the state's own, or another the attribute names (audit-p3-n-surv SN-STATE: a survival
    # model's fitters_ are CoxPHFitter states of family SURVIVAL)
    var family = a.state_family if a.state_family >= 0 else plan.family
    # the schema estimator of (family, kind): the class the new state is (one pass over the kept table, once per read)
    # (audit w622a: the scan and the estimator under ONE section lookup, as the old code paid one: the scan read the
    # generated digits at no lookup and then `schema_estimator_ref`; core/member_schema_cache.mojo `schema_kind_ref`)
    var found = -1
    var made_at = schema_kind_ref(family, kind, False, found)
    if found < 0:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " names member kind " + String(kind)
            + ", which no schema estimator of its family is")
    ref made_e = made_at[]
    var new_plan = member_route(made_e.family, made_e.kind, DEVICE_INSTALL, MEMBER_ROUTE_MODE_DEFAULT, -1)
    var packed = SchemaPacked(List[Float64](), DEVICE_INSTALL)
    var made = _new_made(found, made_e, List[String](), List[SchemaValue](), new_plan^, words^, packed)
    if a.state_fitted > 0:
        # a FITTED nested state (audit-p3-n-surv SN-STATE): the source's blocks B + 1 .. B + state_fitted imported into
        # the new state (the first as its SCALARS, the rest its FAMILY blocks), the last with MEMBER_IMPORT_DONE; its
        # record marked fitted. Once per read; one copy of each block by the member's IMPORT
        try:
            for i in range(a.state_fitted):  # small-loop(the fitted blocks of one nested state)
                var part = MemberCall(plan.route, state)
                part.block = spec_block + 1 + i
                _ = member_call(plan.member, MEMBER_OP_EXPORT, part)
                var into = MemberCall(made.plan.route, made.state)
                # the import block's name: the schema's "state_blocks" when its fitted blocks are not consecutive (lane
                # lack-a3, W14: GaussianProcessClassifier.estimators_), else SCALARS then FAMILY + i - 1 (one length
                # compare per block of a read)
                if i < len(a.state_blocks):
                    into.block = a.state_blocks[i]
                else:
                    into.block = MEMBER_BLOCK_SCALARS if i == 0 else MEMBER_BLOCK_FAMILY + i - 1
                into.flags = MEMBER_IMPORT_DONE if i == a.state_fitted - 1 else 0
                # the exported view itself (its stride and offset kept: lane AUDIT-W2-CORE; a rebuilt 4-word matrix
                # dropped them and read a strided block as dense)
                into.x = part.dst
                _ = member_call(made.plan.member, MEMBER_OP_IMPORT, into)
            made.record.fitted = True
        except error:
            var free = MemberCall(made.plan.route, made.state)
            try:
                _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
            except:
                pass
            raise error^
    return made^


def member_host_csr_asked(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, state: Int) raises -> Bool:
    """The transform of a DENSE X that answers a CSR matrix as a RESULT, as scikit-learn's does:
    RandomTreesEmbedding and OneHotEncoder but where sparse_output=False, SplineTransformer, LabelBinarizer and
    MultiLabelBinarizer made with sparse_output=True (LabelEncoder is the binarizers' kind too and has no such value),
    MissingIndicator made with sparse=True (SimpleImputer is its kind too and has no such value); a Pipeline whose last step
    answers one, a FeatureUnion with an entry that does, a ColumnTransformer whose fit found its output sparser than
    sparse_threshold (`plan.answers_sparse`, then the fitted state's own answer: one OUTPUTS ask). Three compares for an
    estimator of another family, three more for another preprocessing class."""
    if operation != MEMBER_OP_TRANSFORM:
        return False
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        return plan.answers_sparse and record.fitted and state != 0 and member_answers_sparse(plan, state)
    if plan.family != MEMBER_FAMILY_EXTRA_TREES and not (plan.family == MEMBER_FAMILY_PREP and (
            record.kind == PREP_KIND_ONEHOT or record.kind == PREP_KIND_SPLINE or record.kind == PREP_KIND_LABEL
            or record.kind == PREP_KIND_IMPUTER)):
        return False
    # (what sparse_output is when it is not given, scikit-learn's: True for the one-hot encoder and the trees' embedding)
    return _sparse_output_asked(record, record.named() and (
        plan.family == MEMBER_FAMILY_EXTRA_TREES or record.kind == PREP_KIND_ONEHOT))


def member_host_csr_possible(plan: MemberPlan, record: MemberSchemaRecord, operation: Int) raises -> Bool:
    """Before a fit: its transform output may be a CSR matrix (`member_host_csr_asked`; a ColumnTransformer's is
    decided by the fit), so it is presented as a RESULT whose form the call says."""
    if plan.family == MEMBER_FAMILY_ENSEMBLE:
        return operation == MEMBER_OP_TRANSFORM and plan.answers_sparse
    return member_host_csr_asked(plan, record, operation, 0)


def member_host_projects_sparse(plan: MemberPlan, record: MemberSchemaRecord, operation: Int) -> Bool:
    """SparseRandomProjection(dense_output=False), the default: its transform of a SPARSE X answers a CSR matrix, as
    scikit-learn's product of two sparse matrices; a dense X, or dense_output=True, a dense array. Two compares for
    every other estimator; asked for a sparse X only."""
    if operation != MEMBER_OP_TRANSFORM or plan.family != MEMBER_FAMILY_XDECOMP:
        return False
    if record.name != "SparseRandomProjection":
        return False
    for k in range(len(record.keys)):  # small-loop(the state's named values: a handful)
        if record.keys[k] == "dense_output":
            return not _truthy(record.values[k])
    return True


def member_host_order_f(record: MemberSchemaRecord) -> Bool:
    """PolynomialFeatures(order='F') and SplineTransformer(order='F'): their matrix answer is laid out column by column
    where the caller's arrays have either order (capi MOJOLEARN_CALL_DST_ORDER). Asked with that flag only."""
    if record.name != "PolynomialFeatures" and record.name != "SplineTransformer":
        return False
    for k in range(len(record.keys)):  # small-loop(the state's named values: a handful)
        if record.keys[k] == "order":
            return record.values[k].kind == SCHEMA_VALUE_TEXT and record.values[k].text == "F"
    return False


def _dense_as_csr(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                  second: MemberMatrix, mut result: List[ResultArray]) raises:
    """THE CSR ANSWER OF A TRANSFORM WHOSE MEMBER WRITES DENSE ROWS (`member_host_csr_asked`,
    `member_host_projects_sparse`): the member writes its rows once into a held matrix of the answer's own type, whose
    nonzero entries are the answer (core/sparse_result.mojo `dense_csr_result`). Where the member writes float32 rows on
    the device (a composition whose steps all do), they stay there and so does the search for the entries
    (`_slot_as_csr`). Rows x columns words held for the one call."""
    member_host_unfitted_first(record, operation, -1)
    var sized = member_host_outputs(plan, record, call.state, operation, call.x.cols, 0, call.x.rows)
    var cols = max(sized[0], 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # (a table with columns of texts is read on the host: core/member_chain.mojo `member_step_texts`)
        if ((sized[1] == MEMBER_F32 or sized[1] == MEMBER_DTYPE_UNSAID) and call.x.rows * cols > 0 and call.x_text.rows == 0
                and not sparse_given(call.x) and member_device_dst(member_host_mask(plan, call.state), operation)):
            _slot_as_csr(plan, record, operation, call, second, cols, result)
            return
    if sized[1] == MEMBER_F64:
        _dense_as_csr_in[DType.float64](plan, record, operation, call, second, cols, MEMBER_F64, result)
    elif sized[1] == MEMBER_I64:
        _dense_as_csr_in[DType.int64](plan, record, operation, call, second, cols, MEMBER_I64, result)
    elif sized[1] == MEMBER_I32:
        _dense_as_csr_in[DType.int32](plan, record, operation, call, second, cols, MEMBER_I32, result)
    else:
        _dense_as_csr_in[DType.float32](plan, record, operation, call, second, cols, MEMBER_F32, result)


def _slot_as_csr(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                 second: MemberMatrix, cols: Int, mut result: List[ResultArray]) raises:
    """`_dense_as_csr` of a member that writes a hand-off dst (its capability bit, which only a GPU route gives): its rows
    go into a slot of this library's store and their entries are found there (core/member_device_io.mojo
    `member_handoff_entries`); only the entries come to the host. The slot is freed on every path."""
    var route = DeviceRoute(DEVICE_GPU)
    route.mode = MEMBER_ROUTE_MODE
    route.vendor = MEMBER_ROUTE_VENDOR
    var rows = call.x.rows
    var slot = member_handoff_new(route, rows, cols)
    var starts = List[Int32]()
    var columns = List[Int32]()
    var values = List[Float32]()
    try:
        call.dst = slot.view()
        _apply(plan, record, operation, call, record.call_words, second, -1, False, False, False)
        call.dst = MemberMatrix()
        member_handoff_entries(slot, starts, columns, values)
    finally:
        member_handoff_free(slot)
    sparse_csr_result(Int(MutPointer(to=result)), rows, cols, Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()),
                      Int(values.unsafe_ptr()))
    _ = len(starts) + len(columns) + len(values)  # read through their addresses above
    _csr_form(result)


def _dense_as_csr_in[D: DType](plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut call: MemberCall,
                               second: MemberMatrix, cols: Int, word: Int, mut result: List[ResultArray]) raises:
    var rows = call.x.rows
    var dense = List[Scalar[D]](length=max(rows * cols, 1), fill=Scalar[D](0))
    # (the member call's one form of an output: a view by address; `dense` is read after it)
    call.dst = MemberMatrix(Int(dense.unsafe_ptr()), rows, cols, word)
    _apply(plan, record, operation, call, record.call_words, second, -1, False, False, False)
    call.dst = MemberMatrix()
    dense_csr_result(result, dense, rows, cols)
    _csr_form(result)


def member_host_held_dst(plan: MemberPlan, operation: Int) -> MemberMatrix:
    """The dst of a fit asked for the output it holds (MEMBER_FIT_OUTPUT_HELD), a caller's: a composition whose transform may
    be a sparse matrix is asked its CSR, in the answer's own type (audit w1108a; core/member_csr_x.mojo `csr_own_dst`);
    every other fit is given no dst. Two compares, once per such fit."""
    if plan.family == MEMBER_FAMILY_ENSEMBLE and plan.answers_sparse and operation == MEMBER_OP_TRANSFORM:
        return csr_own_dst()
    return MemberMatrix()


def member_host_held_csr(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, state: Int,
                         mut held: List[ResultArray], mut result: List[ResultArray]) raises -> Bool:
    """A FIT OUTPUT THE FIT HELD (core/member_abi.mojo MEMBER_FIT_OUTPUT_HELD) of a composition whose transform is a sparse
    matrix (`member_host_csr_asked`: a FeatureUnion or a ColumnTransformer with a OneHotEncoder beside a TargetEncoder, a
    Pipeline that ends in an encoder after one), appended to `result` in the form its transform answers: the CSR the fit
    answered (`member_host_held_dst`), or the nonzero entries of the dense rows of one that writes no entries. False,
    nothing taken, for every other. Once per such fit."""
    if plan.family != MEMBER_FAMILY_ENSEMBLE or not member_host_csr_asked(plan, record, operation, state):
        return False
    if len(held) == 4:
        var asked = member_call_of(plan, state)
        _ = member_outputs_of(plan, asked, operation)
        _csr_typed(held, asked.out_dtype)
        held.reverse()
        for _ in range(4):  # small-loop(the four fields, moved in their order)
            result.append(held.pop())
    else:
        held_result_csr(held[0], result)
    _csr_form(result)
    return True


def _csr_typed(mut result: List[ResultArray], dtype: Int) raises:
    """The values of a composition's CSR answer in the type its OUTPUTS said, where its member wrote exact float32 ones for
    it. One name and one type test a field for an answer that has its type."""
    if dtype == MEMBER_DTYPE_UNSAID:
        return
    for k in range(len(result)):  # small-loop(the answer's four fields)
        if result[k].name == "data":
            if result[k].dtype != dtype:
                csr_values_as(result, dtype)
            return


def _csr_appended(plan: MemberPlan, record: MemberSchemaRecord, operation: Int, mut result: List[ResultArray]) raises:
    """The end of a CSR answer the member appended itself: OneHotEncoder's values in its `dtype` (float32 as every encoder
    computes them; the one family compare of any other class), then the form word."""
    var asked = member_present_asked_dtype(plan.family, record.kind, record.fit_words, operation)
    if asked >= 0 and asked != MEMBER_F32:
        csr_values_as(result, asked)
    _csr_form(result)


def _csr_form(mut result: List[ResultArray]):
    """"@form" CSR after a CSR answer's four fields: says what they are. Once per such call."""
    var word = List[UInt8](length=8, fill=UInt8(0))
    word[0] = UInt8(RESULT_ANSWER_CSR)  # (the int64 word, little-endian)
    result.append(ResultArray(String(RESULT_FORM_FIELD), MEMBER_I64, 0, 1, 0, word^))


def _sparse_output_asked(record: MemberSchemaRecord, otherwise: Bool) -> Bool:
    """(lane w520-s4a) The state's `sparse_output` named value is True: its transform and fit_transform answer the CSR
    result; so does MissingIndicator's `sparse` value True (its other word, 'auto', is the form of X, dense here).
    `otherwise`: the class's default, where the value was not given. A loop over the state's few named values, only for
    the classes `member_host_csr_asked` names."""
    for k in range(len(record.keys)):  # small-loop(the state's named values: a handful)
        if record.keys[k] == "sparse_output":
            return _truthy(record.values[k])
        if record.keys[k] == "sparse" and record.values[k].kind == SCHEMA_VALUE_BOOL:
            return record.values[k].number != 0.0
    return otherwise
