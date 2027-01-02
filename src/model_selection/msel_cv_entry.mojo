# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VALIDATION TOOLS' TYPED FUNCTION ENTRY (lane misc-a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 3.6
and row E2 META-FN of 7.1): cross_val_score, cross_validate, cross_val_predict, validation_curve, learning_curve and
permutation_test_score (bindings/mojolearn/model_selection.py :252, :1378, :1450, :1926, :1986, :2061) over an
ESTIMATOR given as a STATE HANDLE (spec 3.3), Python-free.

ONE BODY (the Python doors' own route, bindings/msel_cv_door.mojo `msel_cv_by_search` and bindings/msel_search_door.mojo
`msel_validation_curve` / `msel_learning_curve` / `msel_permutation_test_score`): every tool is THE ONE TYPED SEARCH RUN
(core/msel_search_run.mojo) over a CARRIER GridSearchCV made BY NAME in core with the tool's estimator, scoring, cv,
n_jobs, error_score, refit=False and return_train_score, through the C construction's own steps
(core/member_state_ops.mojo `member_state_new_named`; the search kind's admission core/meta_admit_search.mojo), fitted
through the C fit's own core steps (the fit-time admission `meta_admit_renew`, then core/member_host_door.mojo
`member_host_fit`, what the fit changed kept in the record: core/member_state_ops.mojo `member_state_fit`'s three
steps, `_carrier_fit` below, with THE CV TOOLS' tail written between the admission and the member fit), read back from
its search words (core/ensemble_member.mojo `_fit_search`'s layout, the META_BLOCK_SEARCH export) and freed. Nothing
here fits, scores, predicts or splits: the search kind's RUN does (its units over the host's workers or batched on
the device); this file reads the request, makes the carrier, writes the tail and reads the answer.

  MSEL_CV_SCORE (0)       cross_val_score: the carrier's cv as given (None / int / a splitter handle; groups only with
                          a splitter: msel_fold_source's words), error_score nan by default (scikit-learn's); field `scores` (F64 [k])
  MSEL_CV_VALIDATE (1)    cross_validate: the tool tail (THE CV TOOLS: units' fit / score seconds, kept unit states,
                          fold rows); fields fit_time, score_time, test_<name> (test_score for one scorer), with
                          return_train_score train_<name>, with return_estimator `estimator` (I64 [k]: NEW state handles
                          the caller owns, core/meta_admit_result.mojo `meta_fitted_clone` of each kept unit, 0 for a
                          failed fit) and `estimator_family`, with return_indices `indices_train` / `indices_test` (I64,
                          every fold's rows end to end) and `indices_train_ends` / `indices_test_ends`
  MSEL_CV_PREDICT (2)     cross_val_predict: the tool tail with a response (predict, predict_proba, decision_function,
                          predict_log_proba): the RUN writes each unit's response at its test rows into the result
                          buffer made here (the door's `_admit_search` THE RESULT BUFFER rule: width, int64 codes or
                          float64); a classifier's predict decoded here into its labels (core/member_labels.mojo); field
                          `predictions`
  MSEL_CV_VALIDATION (3)  validation_curve: the carrier's grid {param_name: param_range} (core/member_host_door.mojo
                          `member_host_grid`), return_train_score; fields train_scores, test_scores (F64 [m, k])
  MSEL_CV_LEARNING (4)    learning_curve: the base folds (`msel_fn_default_folds` / a splitter's
                          `msel_spec_sides`), the sizes (core/msel_search_stats_run.mojo `msel_train_sizes_run`), with
                          shuffle each fold's train rows in one draw per fold (core/msel_split_plan_run.mojo
                          `msel_draw_rows`, the door's permute stages), the size-major units (train[:size], test) given
                          as the carrier's explicit folds; fields train_sizes_abs (I64 [s]), train_scores, test_scores
                          (F64 [s, k]) and with return_times fit_times, score_times
  MSEL_CV_PERMUTATION (5) permutation_test_score: the base folds explicit, THE TARGETS descriptor
                          (core/msel_search_run.mojo MSEL_TARGETS_*) on the carrier's fit: the permutations drawn in the
                          RUN from the seed (random_state, MselRng's rule), within each group (the group order made here:
                          a stable counting sort, the door's `group_sort` stages), a splitter that reads y redrawn per
                          permutation from its spec; fields score, permutation_scores, pvalue

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (MSEL_CV_ADDRESSES): 0 X (float32 n x d, cast once by the generic call), 1 y (as given, dtype at int 3; 0
    none), 2 groups (as given, dtype at int 4; 0 none), 3 scoring's UTF-8 bytes, 4 param_name's UTF-8 bytes,
    5 param_range (float64 words; int64 words when int 24 is 1), 6 train_sizes (float64 words; int64 words when
    int 2 is 1), 7 `params` as JSON text (its bytes at int 26). cross_val_score's 7 is `devices` (their count at int 26)
    and its `params` stand at 4 (their bytes at int 24)
  ints (MSEL_CV_INTS): 0 n, 1 d, 2 train_sizes given as INTEGERS (the generic call's `aux_exact` flag), 3 y's dtype, 4 groups' dtype, 5 the estimator's handle, 6 cv (0 None, an
    int, or a splitter handle), 7 scoring's handle (a make_scorer specification; 0 none), 8 scoring's text bytes,
    9 n_jobs, 10 n_jobs given, 11 return_train_score, 12 return_estimator, 13 return_indices, 14 method
    (cross_val_predict: 0 predict, 1 predict_proba, 2 decision_function, 3 predict_log_proba), 15 param_name's bytes,
    16 param_range's count, 17 train_sizes' count, 18 n_permutations, 19 random_state, 20 random_state given,
    21 shuffle, 22 return_times, 23 error_score: 1 'raise', 0 a number (its value at float 0), 2 not given (the tool's nan),
    24 param_range given as INTEGERS (`aux_exact`), 25 y's columns t (lane w22-meta: a MULTI-OUTPUT y of cross_val_score,
    cross_validate and cross_val_predict, "[n] or [n,t]"; 1 for a vector; 0 for the tools that lay out a vector y) (the
    union words 9, 19, 23 are read with `fn_word_int`, flags 10, 20 with `fn_given`), 27 X's dtype word (a sparse X:
    MSEL_CV_INTS' note)
  floats (MSEL_CV_FLOATS): 0 error_score's number, 1 unused
THE RESULT WORD: the RESULT handle the entry minted.

C FORMS (each in the parameter's doc): scoring is a scorer name, several names joined by chr(31) (cross_validate's
multi-metric list), a make_scorer specification handle, or None; param_range and train_sizes keep Python's int / float
kinds (lane misc-a2, D-MSEL-1 settled): an INTEGERS value (MOJOLEARN_VALUE_INTEGERS) is lent as its exact int64 words
with its flag int 1 (the generic call's `aux_exact`), so `train_sizes=[1]` is one row and `[1.0]` is every row, and a
param_range of ints sets int values; a NUMBERS value is floats (fractions, float candidates); groups are numeric group ids; explicit (train, test) index lists are not a cv value of the C
library (as split_descriptor). A MULTI-OUTPUT y (lane w22-meta; scikit-learn's tools hand the estimator its 2-D y)
is taken by cross_val_score, cross_validate and cross_val_predict(method='predict') (every output's predictions, a
classifier's decoded with each output's labels: core/member_labels.mojo `member_labels_decode_columns`); a
multi-output classifier's cross_val_predict of predict_proba / predict_log_proba answers scikit-learn's list of
per-output arrays (lane w27-core: "predictions.<j>", "predictions" a LIST of the RESULT's nesting); decision_function
and a non-classifier's response over several outputs are refused in words.

CARE: once per call: one carrier construction, one fit (its RUN parallel inside), one export of its words, the
outputs' bytes allocated once; the per-call reads below run over the units or folds (a few) and, for
cross_val_predict's labels, one decode pass over the rows (core/member_labels.mojo, parallel). Nothing per element
in a serial loop but the fold-row gathers of learning_curve's shuffle and the group counting sort (one pass each,
serial by nature: a prefix sum). State: none here (the carrier is freed on every path).

SECOND BINARY: the C library only (it reads the C state table). Reads and writes core/ensemble_member.mojo's search
slot through its public entries only (lane misc-a2: `meta_state_search_tool` for THE CV TOOLS' tail, written after the
fit-time admission made the fit's state; `meta_state_kept_units` / `meta_state_base_plan`; the search words through
core/meta_admit_search.mojo `meta_search_fitted_words`; msel_fn_entry's helpers through their `msel_fn_*` names).
"""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.native_descriptor_abi import NativeDescriptorError
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER, SEED_NONE_SPLITTER
from core.native_descriptor_call import native_descriptor_report
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, member_outputs,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MemberPlan, member_output_dtype  # lane w22-meta: the width and dtype of an unfitted plan
from core.member_labels import MEMBER_CLASSES_LABELS, member_labels_decode_rows
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_refuse_text  # audit w1095a: a sparse X
from core.admission_array import ADMIT_RANK_2, admission_rank_text  # lane w1108: documents
from core.abi.abi_sparse import MEMBER_X_DOCUMENTS
from core.member_csr_x import DocumentRows, FORM_DOCUMENTS
from core.member_labels import member_labels_decode_columns  # lane w22-meta: a multi-output cross_val_predict
from core.member_present import member_present_text_form
from core.member_result import member_result_text_labels  # a multi-output cross_val_predict of TEXT labels
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberFitKept, MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SchemaNested, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR, SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_DTYPE_TEXT,
)
from core.member_host_make import member_host_named_refusal, member_host_grid
from core.host_door_api import member_host_fit
from core.member_state_ops import member_state_new_named, member_state_free, member_state_nested_of
from core.member_state_entry import member_state_find, MemberStatePtr
from ensemble.meta_admit_named import meta_admit_renew
from ensemble.meta_admit_result import meta_fitted_clone_shaped  # lane w80-shapes: the kept folds keep the shape
from model_selection.meta_admit_search import meta_search_fitted_words, meta_search_tool_notices, meta_search_renew
from ensemble.ensemble_member import (
    META_SEARCH_HEAD, meta_state_search_target_failure, meta_state_search_tool, meta_state_kept_units, meta_state_base_plan,
    meta_state_search_params,  # lane w1001: `params`
    meta_state_glue_there,  # lane w1177: cross_val_predict's logarithms on the device
)
from ensemble.ensemble_member import meta_state_search_failures_read  # audit doors-meta (P2): a carrier's failed score
from model_selection.msel_search_run import msel_all_fits_failed_words  # audit doors-meta (P2)
from model_selection.msel_route_entries import meta_route_entries  # lane untangle2-meta: not the Ensemble rows
from core.result_store import ResultArray, result_mint, result_notices_append
from core.refusal_fields import refusal_notices  # `_tool_refused`
from core.abi.abi_core import MEMBER_CAN_NOTICES  # `_member_told`
from core.member_notice_text import member_notice_beside, member_notice_words_told
from core.member_notices import member_notices_read, MEMBER_NOTICE_SCORE_FAILED, MEMBER_NOTICE_WORDS
from core.result_store import ResultNesting  # lane w27-core: a multi-output predict_proba's LIST
from core.fn_entry_kit import (
    fn_text, fn_numbers, field_bytes, field_vector, field_matrix, field_f64, field_i64,
)
from core.fn_words import fn_given, fn_word_int
from core.member_schema_text import schema_float_fixed
from model_selection.msel_search_run import (
    MSEL_TARGETS_COUNT, MSEL_TARGETS_N, MSEL_TARGETS_SEED, MSEL_TARGETS_ROUTE, MSEL_TARGETS_MEANS,
    MSEL_TARGETS_GROUPS, MSEL_TARGETS_GROUP_KEY, MSEL_TARGETS_GROUP_ORDER, MSEL_TARGETS_GROUP_OFFSETS,
    MSEL_TARGETS_GROUP_INVERSE, MSEL_TARGETS_SPEC, MSEL_TARGETS_SEEDS, MSEL_TARGETS_WORDS,
)
from model_selection.msel_search_stats_run import (
    msel_train_sizes_run, msel_pvalue, msel_row_means, MSEL_TRAIN_SIZES_FRACTIONS, MSEL_TRAIN_SIZES_ABSOLUTE,
)
from model_selection.msel_split_run import MselCounterRng
from model_selection.msel_split_plan_run import MselSplitRoute, msel_draw_rows, msel_mix_seed
from core.arena_prog_run import MetricArenaOwner
from model_selection.msel_split_spec_run import (
    MselSplitSpec, MselSides, MselGroupCodes, MselTargetCodes, msel_spec_sides, msel_spec_stratified,
    msel_spec_grouped, MSEL_SPEC_NONE, MSEL_SPEC_KFOLD, MSEL_SPEC_STRATIFIED_KFOLD, MSEL_SPEC_GROUP_KFOLD,
    MSEL_SPEC_STRATIFIED_GROUP_KFOLD, MSEL_SPEC_TIME_SERIES, MSEL_SPEC_LOO, MSEL_SPEC_LPO, MSEL_SPEC_LOGO,
    MSEL_SPEC_LPGO, MSEL_SPEC_PREDEFINED, MSEL_SPEC_SHUFFLE, MSEL_SPEC_GROUP_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE,
    MSEL_SPEC_REPEATED_KFOLD, MSEL_SPEC_REPEATED_STRATIFIED_KFOLD,
)
from model_selection.split_member import split_spec_of_handle
from model_selection.inspection_run import inspection_permutation_importance, inspection_partial_dependence
from model_selection.msel_group_order import MselGroupOrder, msel_group_order
from model_selection.msel_cv_units import msel_requested_sizes, msel_size_major
from model_selection.msel_cv_params import MselFitParams, msel_fit_params  # `params`
from core.member_families import MEMBER_FAMILY_ENSEMBLE
# learning_curve's exploit_incremental_learning (`_incremental_curve`)
from std.memory import bitcast
from std.time import perf_counter_ns
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.abi.abi_core import MEMBER_CAN_PARTIAL_FIT, MEMBER_GIL_FREE, MEMBER_OP_PARTIAL_FIT
from core.member_schema_types import SCHEMA_INPUT_CLASSES, SCHEMA_INPUT_WEIGHTS, SCHEMA_INPUT_Y
from core.member_state_ops import member_state_fit
from core.native_unit_os_threads_run import native_unit_cores
from ensemble.meta_admit import meta_admit_cap, meta_admit_encode
# ONE BODY (as msel_fn_entry.mojo takes the split member's): the default folds, the label and group encoders of the
# model-selection function entry, called, never copied
from model_selection.msel_fn_entry import (
    _at, msel_fn_default_folds, msel_fn_fold_count, msel_fn_codes, msel_fn_group_codes, msel_fn_all_whole, msel_fn_mint_named, MSEL_FN_HANDLE_FLOOR,
)
# lane w520-d2 (NO_DUPLICATES P3): cross_val_score's `devices` (the fold-per-device driver, moved from the deleted
# parallel/parallel_fn_entry.mojo)
# (a y of several columns over several devices: `_columns_codes`)
from core.meta_words import MetaAdmitFit
from core.msel_scorer_words import msel_multi_output_type
from ensemble.ensemble_member import meta_joined_labels, meta_joined_values
from ensemble.ensemble_member import meta_plan_last  # `_ends_in_chain`
from core.meta_words import META_CHAIN_CLASSIFIER, META_PIPE_CLASSIFIER
from ensemble.meta_admit import meta_admit_encode_outputs, meta_pairwise
from model_selection.meta_admit_search import _Labels, _label_set, _multi_target_type
from model_selection.msel_split_spec_run import msel_joined_row_codes
from model_selection.msel_search_run import msel_score_failed_words, msel_some_fits_failed_words
from core.abi.abi_core import MEMBER_OP_SCORE
from core.member_dtypes import member_dtype_bytes
from core.host_door_api import member_host_apply
from core.seed_fit_words import SeedFitWords  # the folds' seeds over several devices (`_fold_seeds`)
from ensemble.ensemble_member import meta_state_search_seeds, meta_state_search_seed
from core.member_state_ops import member_state_clone  # lane w818: base.clone
from model_selection.tree_text_run import tree_export_graphviz, tree_export_text  # lane w818
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# lane w1090h: X and y lent on the device to cross_val_score, cross_validate and cross_val_predict (`_carrier_fit_sized`)
from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT
from core.lent_sparse import HomeSparse  # (a sparse X with parts lent: `_Request`)
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT
from core.abi.abi_core import MEMBER_OP_FIT
from core.io.io_lent import MemberLent
from core.io.io_core import member_device_x, member_handoff_route
# lane w1090i: stratified folds of a lent y (`_folds_there`), an incremental curve's steps (`_partial_step`)
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_words import member_handoff_label_codes
from core.io.io_columns import member_handoff_rows
from core.io.io_core import member_word_view, member_x_word
from core.member_labels_types import MemberLabels  # lane w1108: a lent y's classes (`_partial_labels_there`)
# lane w1177: cross_val_predict's answer where a lent X lies (`_predictions_there`)
from core.device_route import DeviceRoute
from core.io.io_answer import MemberAnswer
from core.io.io_core import MemberHandoff, member_handoff_new
from core.io.io_columns import member_handoff_columns
from core.io.io_words import member_y_floats
from core.member_label_one import member_label_words  # (what a carrier's codes stand for)
from core.member_labels import member_labels_table
from core.member_predict_dst import MemberLeft
from model_selection.msel_split_spec_run import msel_spec_sides_targets, msel_spec_slot_ok
from neighbors.handed_slot import HandedSlot
from core.member_host_make import member_host_mask
from core.device_plan import device_plan_logical
from parallel.parallel_plan_run import plan_one_gpu_admits
from parallel.parallel_drive import (
    par_dispatch, par_unit_enter, par_unit_exit, par_twin_unfitted, par_twin_free, par_named_admit, par_vendor_name,
)

comptime MSEL_CV_ABI = "mojolearn.msel.cv.v1"
comptime MSEL_CV_SCORE = 0
comptime MSEL_CV_VALIDATE = 1
comptime MSEL_CV_PREDICT = 2
comptime MSEL_CV_VALIDATION = 3
comptime MSEL_CV_LEARNING = 4
comptime MSEL_CV_PERMUTATION = 5
#: lane w550-a7: the inspection functions over a fitted estimator (model_selection/inspection_run.mojo: their request
#: words and bodies; this entry only routes them)
comptime MSEL_CV_PERMUTATION_IMPORTANCE = 6
comptime MSEL_CV_PARTIAL_DEPENDENCE = 7
#: lane w818: scikit-learn's base.clone as a function (`_clone`), and tree.export_text / tree.export_graphviz
#: (model_selection/tree_text_run.mojo: their request words and bodies): this table's calls borrow an estimator
comptime MSEL_CV_CLONE = 8
comptime MSEL_CV_EXPORT_TEXT = 9
comptime MSEL_CV_EXPORT_GRAPHVIZ = 10
#: lane w1368: streaming.progressive_val_score, the prequential score of an estimator that has a partial_fit
comptime MSEL_CV_PROGRESSIVE = 11
comptime MSEL_CV_OPERATION_COUNT = 12
#: its batch_size (permutation_test_score's n_permutations)
comptime _I_BATCH = 18
comptime MSEL_CV_ADDRESSES = 8
comptime MSEL_CV_INTS = 28  # lane w22-meta: int 25, y's columns (the symbol t; 1 for a vector, 0 when not laid out)
#: audit w1095a: X's dtype word; with the sparse layout bit, address 0 is one mojolearn_sparse descriptor, which the
#: carrier's fit admits as a search's own fit does; with the device bit (lane w1090h; the tools' "device_read"), X was LENT
#: where it lies on the device (core/function_call.mojo `_device_views`), as y is by the same bit of its own dtype word
#: (int 3). (The six tools; the other functions of this table read no such word)
comptime _I_X_DTYPE = 27
#: lane w520-d2 (NO_DUPLICATES P3): cross_val_score's `devices` (was parallel_model_selection.cross_val_score): its
#: float64 words at address 7, their count at int 26 (0: None, the folds on one device as before)
comptime _A_DEVICES = 7
comptime _I_DEVICES = 26
#: `params` of the six tools as JSON text (address, bytes): cross_val_score's beside its `devices`, the other five's
comptime _A_SCORE_PARAMS = 4
comptime _I_SCORE_PARAMS = 24
comptime _A_PARAMS = 7
comptime _I_PARAMS = 26
comptime MSEL_CV_FLOATS = 2
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime MSEL_CV_OPERATIONS = "0 cross_val_score -;1 cross_validate -;2 cross_val_predict -;3 validation_curve -;4 learning_curve -;5 permutation_test_score -;6 permutation_importance max_samples;7 partial_dependence -;8 clone -;9 export_text -;10 export_graphviz -;11 progressive_val_score -"

#: chr(31): several scorer names in one TEXT (core/meta_admit_search.mojo `_scorer_names`, D5)
comptime _SEPARATOR = "\x1f"
#: THE CV TOOLS' tail words (core/ensemble_member.mojo META_SEARCH_TOOL_WORDS)
comptime _TOOL_WORDS = 7

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


# ---------------------------------------------------------------- the request's values


struct _Request(Movable):
    """What every tool reads of the request, once per call."""
    var x: Int
    var x_dtype: Int  # float32 rows, or that with the sparse layout bit: `x` is one descriptor (int 27); or FORM_DOCUMENTS
    var documents: DocumentRows  # (a list of texts: the block `x` then names)
    var n: Int
    var d: Int
    var y: Int
    var y_dtype: Int
    var y_cols: Int  # lane w22-meta: y's columns (int 25; a vector, or a tool that lays out none: 1)
    var groups: Int
    var groups_dtype: Int
    var estimator: Int
    var classifier: Bool
    var cv: Int
    var scoring: SchemaValue
    var names: List[String]
    var many: Bool
    var n_jobs: SchemaValue
    var fit: MselFitParams  # `params`: what each fold's fit is given beside X and y (model_selection/msel_cv_params.mojo)
    # X AND y LENT ON THE DEVICE (lane w1090h): `x` / `y` is then a DEVICE address (a Session's tensor, lent where it
    # lies: the tool's schema declares "device_read"), which the carrier's fit copies device to device into a hand-off
    # slot (`_carrier_fit_sized`) or, where it reads host words, brings home once, counted (`host`). False: host words
    var x_lent: Bool
    var y_lent: Bool
    var x_home: List[Float32]
    var y_home: List[Float32]
    var x_parts: HomeSparse  # (a sparse X's parts lent on the device, brought home: what `x` then names)
    # (sweep w1168) the words of the slots that hold the whole lent X and y already (0: none), and the store they lie in: an
    # incremental curve's, whose scores, one carrier a size and fold, read them there and copy neither again
    var x_slot: Int
    var y_slot: Int
    var slot_mode: Int
    var slot_vendor: Int

    def __init__(out self, a: _IntP, q: _IntP, params_at: Int = _A_PARAMS, params_bytes: Int = _I_PARAMS) raises:
        self.x_dtype = MEMBER_F32 | (q[unsafe_offset=_I_X_DTYPE] & SPARSE_LAYOUT_BIT)
        var texts = q[unsafe_offset=_I_X_DTYPE] == SCHEMA_DTYPE_TEXT  # (a list of documents: one compare for any other X)
        # A SPARSE X whose parts a Session lends on the device: the admission orders its rows' columns and sums the repeated
        # places on the host (core/member_host_sparse.mojo), so each lent part comes home here, once and counted. One bit
        # test for a dense X, one more for a host sparse one
        var parts = HomeSparse()
        self.x = a[unsafe_offset=0]
        if self.x_dtype != MEMBER_F32:
            self.x = parts.address_of(self.x)
        self.x_parts = parts^
        self.n = q[unsafe_offset=0]
        self.d = q[unsafe_offset=1]
        self.documents = DocumentRows()
        if texts:
            # DOCUMENTS (lane w1108; core/member_csr_x.mojo FORM_DOCUMENTS): the caller's texts named where they lie, which
            # the folds then name by their rows. `d` was the bytes of the array
            self.documents.of_values(self.x, self.n, self.d)
            self.x = self.documents.laid()
            self.x_dtype = FORM_DOCUMENTS
            self.d = 1
        self.y = a[unsafe_offset=1]
        self.y_dtype = q[unsafe_offset=3]
        self.x_lent = self.x_dtype == MEMBER_F32 and (q[unsafe_offset=_I_X_DTYPE] & DEVICE_ARRAY_BIT) != 0
        self.y_lent = self.y != 0 and (self.y_dtype & DEVICE_ARRAY_BIT) != 0
        if self.y_lent:
            self.y_dtype = self.y_dtype & ~DEVICE_ARRAY_BIT
        self.x_home = List[Float32]()
        self.y_home = List[Float32]()
        self.x_slot = 0
        self.y_slot = 0
        self.slot_mode = -1
        self.slot_vendor = -1
        self.y_cols = max(q[unsafe_offset=25], 1)
        self.groups = a[unsafe_offset=2]
        self.groups_dtype = q[unsafe_offset=4]
        self.estimator = q[unsafe_offset=5]
        if self.estimator == 0:
            raise Error("TypeError: estimator must be a Mojolearn estimator (a state handle of this library)")
        self.classifier = member_state_find(self.estimator)[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER
        self.cv = q[unsafe_offset=6]
        self.names = List[String]()
        self.many = False
        if q[unsafe_offset=7] != 0:
            self.scoring = _handle_value(q[unsafe_offset=7])
        elif q[unsafe_offset=8] > 0:
            var text = fn_text(a[unsafe_offset=3], q[unsafe_offset=8])
            self.scoring = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text.copy())
            if text.find(_SEPARATOR) >= 0:
                # several names (`_scorer_names`' reading: one of each, in the caller's order)
                self.many = True
                var parts = text.split(_SEPARATOR)
                for i in range(len(parts)):  # small-loop(the scorer names, once per call)
                    var name = String(parts[i])
                    if name.byte_length() == 0:
                        continue
                    var seen = False
                    for j in range(len(self.names)):  # small-loop(the names so far)
                        seen = seen or self.names[j] == name
                    if not seen:
                        self.names.append(name^)
            else:
                self.names.append(text^)
        else:
            self.scoring = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        if fn_given(q, 10):
            self.n_jobs = SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(fn_word_int(q, 9)), String(""))
        else:
            self.n_jobs = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        self.fit = MselFitParams()
        if q[unsafe_offset=params_bytes] > 0:
            self.fit = msel_fit_params(fn_text(a[unsafe_offset=params_at], q[unsafe_offset=params_bytes]), self.n,
                                       self.estimator)
            if len(self.fit.groups) > 0 and self.groups != 0:
                # (the folds and the inner search's read one vector of group ids here)
                for i in range(self.n):  # driver-loop: over the group ids, a call that gives both only
                    if self.groups_dtype == SCHEMA_DTYPE_TEXT or _at(self.groups, self.groups_dtype, i) != self.fit.groups[i]:
                        raise Error("ValueError: groups and params={'groups': ...} name different groups")
            elif len(self.fit.groups) > 0 and self.cv >= MSEL_FN_HANDLE_FLOOR:
                if msel_spec_grouped(split_spec_of_handle(self.cv).kind):
                    raise Error("ValueError: The 'groups' parameter should not be None.")

    def host(mut self, x_too: Bool = True, y_too: Bool = True) raises:
        """X and y LENT ON THE DEVICE brought to the host, each once and counted (core/device_lent.mojo `lent_home`), for
        a path that reads host words; `x` / `y` are host addresses from here. Nothing for host arrays (two compares)."""
        if x_too and self.x_lent:
            self.x_home = lent_home(self.x, self.n * self.d)
            self.x = Int(self.x_home.unsafe_ptr())
            self.x_lent = False
        if y_too and self.y_lent:
            # (a slot's four-byte words, float32 or int32: brought home as bytes, read in `y_dtype`)
            self.y_home = lent_home(self.y, self.n * self.y_cols)
            self.y = Int(self.y_home.unsafe_ptr())
            self.y_lent = False


def _score_request(a: _IntP, q: _IntP) raises -> _Request:
    """cross_val_score's request: its `params` stand at other words, its `devices` at the other tools'."""
    return _Request(a, q, _A_SCORE_PARAMS, _I_SCORE_PARAMS)


def _handle_value(handle: Int) -> SchemaValue:
    """An ESTIMATOR value naming state `handle`, resolved once as the C library decodes MOJOLEARN_VALUE_ESTIMATOR
    (core/member_state_ops.mojo `member_state_nested_of`; the core verify's `_ref_value` form)."""
    var handles = List[Int64]()
    handles.append(Int64(handle))
    var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    var nested = List[SchemaNested]()
    nested.append(member_state_nested_of(Int64(handle)))
    value.nested = nested^
    return value^


def _error_score(q: _IntP, f: _F64P) -> SchemaValue:
    """error_score: 'raise' (word 23 = 1), a number (0: its value at float 0), or not given (2: scikit-learn's
    default nan of cross_validate, cross_val_score and the curves; lane w520-s5: cross_val_score's default was
    'raise' until 2026-12-20, scikit-learn's is nan)."""
    var which = fn_word_int(q, 23)
    if which == 1:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("raise"))
    if which == 2:
        return SchemaValue(SCHEMA_VALUE_FLOAT, nan_f64(), String(""))
    return SchemaValue(SCHEMA_VALUE_FLOAT, f[unsafe_offset=0], String(""))


def _cv_value(cv: Int) -> SchemaValue:
    """The carrier's cv: None (0), an int, or a splitter handle."""
    if cv == 0:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if cv >= MSEL_FN_HANDLE_FLOOR:
        return _handle_value(cv)
    return SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(cv), String(""))


def _groups_numbers(r: _Request) raises -> List[Float64]:
    """The groups as the carrier's fit keyword reads them (core/meta_admit.mojo `meta_admit_groups`: numeric group ids,
    each as given); none: empty."""
    var out = List[Float64]()
    if r.groups == 0:
        out = r.fit.groups.copy()  # (an inner search's own, given in `params`; none: empty)
        return out^
    if r.groups_dtype == SCHEMA_DTYPE_TEXT:
        raise Error("TypeError: mojolearn core C API: groups are integer group ids (numbers); text group labels are not "
            + "taken by the C library")
    out = List[Float64](capacity=r.n)
    for i in range(r.n):  # driver-loop: over the group ids (once per call: the fit keyword's float64 words)
        out.append(_at(r.groups, r.groups_dtype, i))
    return out^


def _refuse_groups_without_splitter(r: _Request) raises:
    """`msel_fold_source` (bindings/msel_cv_door.mojo:175-179): groups with an int or default cv are refused."""
    if r.groups != 0 and r.cv < MSEL_FN_HANDLE_FLOOR:
        raise Error("ValueError: mojolearn cross_val_score: groups is read only by a splitter passed as cv; the default "
            + "unshuffled folds would ignore it, so it is refused (pass cv=<splitter with .split(X, y, groups)>)")


# ---------------------------------------------------------------- the carrier


def _carrier(r: _Request, cv: SchemaValue, error_score: SchemaValue, return_train: Bool) raises -> Int:
    """The carrier GridSearchCV over ONE candidate (the door's `msel_cv_carrier`: estimator, scoring, n_jobs,
    error_score, refit=False, return_train_score; its cv), made by name through the C construction's core steps
    (the c_pending / unrouted refusal first, then `member_state_new_named`: the search kind's admission clones the
    estimator's specification). Its handle; the caller frees it on every path."""
    var index = schema_find(String("GridSearchCV"))
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named 'GridSearchCV' in this library's schema")
    var first = member_host_named_refusal(schema_estimator_ref(index)[])
    if first.byte_length() > 0:
        raise Error(first)
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("estimator"))
    values.append(_handle_value(r.estimator))
    keys.append(String("scoring"))
    values.append(r.scoring.copy())
    keys.append(String("cv"))
    values.append(cv.copy())
    keys.append(String("n_jobs"))
    values.append(r.n_jobs.copy())
    keys.append(String("error_score"))
    values.append(error_score.copy())
    keys.append(String("refit"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    keys.append(String("return_train_score"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if return_train else 0.0, String("")))
    return member_state_new_named(index, keys, values)


def _free(handle: Int):
    """Free a carrier (its family read from the table); its refusal is dropped (the tool's own is reported)."""
    if handle == 0:
        return
    try:
        member_state_free(member_state_find(handle)[].family, handle)
    except:
        pass


def _explicit_folds(handle: Int, sides: MselSides):
    """The carrier's folds given as explicit index lists (the record fields mojolearn_estimator_folds writes, read by
    core/meta_admit.mojo `meta_admit_folds` at the fit): every fold's rows end to end and each fold's end."""
    _explicit_units(handle, sides.train, sides.test)


def _explicit_units(handle: Int, train: List[List[Int64]], test: List[List[Int64]]):
    """`_explicit_folds` over unit u = (train[u], test[u % len(test)]) for u < len(train): learning_curve's size-major
    units read each fold's test rows in place (audit-misc: they were copied once per size into the units, then again
    here), and every list is sized once before its words are written (no growth per row)."""
    try:
        var entry = member_state_find(handle)
        ref record = entry[].record
        var units = len(train)
        var nf = len(test)
        var n_train = 0
        var n_test = 0
        for u in range(units):  # small-loop(the units: sizes x folds)
            n_train += len(train[u])
            n_test += len(test[u % nf]) if nf > 0 else 0
        record.fold_train = List[Int64](capacity=n_train)
        record.fold_train_ends = List[Int](capacity=units)
        record.fold_test = List[Int64](capacity=n_test)
        record.fold_test_ends = List[Int](capacity=units)
        if nf == 0:
            return
        for u in range(units):  # driver-loop: over the units (their rows, once per call)
            record.fold_train.extend(Span(train[u]))
            record.fold_train_ends.append(len(record.fold_train))
            record.fold_test.extend(Span(test[u % nf]))
            record.fold_test_ends.append(len(record.fold_test))
    except:
        pass  # a carrier this call just made is live


def _tool_tail(state: Int, tool: List[Float64]) raises:
    """THE CV TOOLS' tail (core/ensemble_member.mojo META_SEARCH_TOOL_WORDS) on the fit's search state: the words
    `_fit_search` reads after the scorer groups (keep, response, rows, the result buffer, its width and dtype, log)."""
    meta_state_search_tool(state, tool)  # lane misc-a2: the public entry (W-MSEL-2), not the private slot


def _carrier_fit(handle: Int, r: _Request, tool: List[Float64], targets: Int,
                 seed: Optional[SeedFitWords] = None) raises:
    """`_carrier_fit_sized` with the tool tail as given (no buffer sized by the fit's classes)."""
    var words = tool.copy()  # the tail's seven words, once per call
    var unused = List[UInt8]()
    var no_blocks = List[List[UInt8]]()
    var no_slot = MemberLeft(MemberHandoff())
    _carrier_fit_sized(handle, r, words, targets, False, False, unused, no_blocks, no_slot, seed)


def _carrier_fit_sized(handle: Int, r: _Request, mut tool: List[Float64], targets: Int, sized: Bool, proba: Bool,
                       mut buffer: List[UInt8], mut blocks: List[List[UInt8]], mut left: MemberLeft,
                       seed: Optional[SeedFitWords] = None, joint: Bool = False) raises:
    """(`joint`: cross_val_predict of a classifier whose several outputs are one array, `_ends_in_chain`.)
    THE RESPONSES (`tool`'s second word, cross_val_predict): written into `buffer` (`blocks`), made here; or, where the
    carrier takes the lent X in a slot (lane w1177), left on the device in the slot that `left` then holds, in the member's
    own type (model_selection/msel_response_there.mojo), and no buffer is made.
    The carrier's fit through the C fit's core steps (core/member_state_ops.mojo `member_state_fit`: the fit-time
    admission, the member fit, what the fit changed kept in the record), with THE CV TOOLS' tail written on the fit's
    state between the admission (which makes that state) and the member fit (which reads it), and THE TARGETS
    descriptor (`targets`, 0 none) on the call. y is handed as given: a classifier's labels with
    MEMBER_CLASSES_LABELS (the admission encodes them once), a regressor's targets in their dtype (the fit casts).
    `sized` (cross_val_predict's classifier response other than predict): the RESULT BUFFER's width is the class
    count THE ADMISSION'S ONE ENCODE found (the door's rule: k for predict_proba or k > 2, else 1), `buffer` made here
    and the tail's dst / width words (3, 4) set before the tail is written (audit-misc: the entry encoded y a second
    time, `msel_fn_codes`, only to count its classes before the fit)."""
    var entry = member_state_find(handle)
    if r.x_dtype == FORM_DOCUMENTS and (member_host_mask(entry[].plan, entry[].state) & MEMBER_X_DOCUMENTS) == 0:
        raise Error(admission_rank_text("X", 1, ADMIT_RANK_2))  # (a list of texts to an estimator that reads a matrix, as at its fit)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var groups = _groups_numbers(r)
    if len(groups) > 0:
        keys.append(String("groups"))
        values.append(SchemaValue(groups^))
    # lane w22-meta: a multi-output y as given (rows x outputs, row-major): the carrier's admission encodes each output's
    # labels once (model_selection/meta_admit_search.mojo `_fit_labels`) and its RUN fits and scores every output
    var y_view = MemberMatrix(r.y, r.n, r.y_cols, r.y_dtype) if r.y != 0 else MemberMatrix()
    # (dense rows, one sparse descriptor, or documents: `_Request.x_dtype`)
    var x_view = MemberMatrix(r.x, r.n, r.d, r.x_dtype)
    # X AND y LENT ON THE DEVICE (lane w1090h; `_Request.x_lent`, `y_lent`): the carrier is a search, and a search reads
    # a fit's X, y and weights in hand-off slots (ensemble/ensemble_member.mojo `_fit_slot_bit`), so each lent array
    # becomes a slot by one device copy (core/member_device_io.mojo MemberLent, as a Session's estimator node's arrays
    # do) and the carrier's admission and fit read it there: the folds, each fold's targets and its scores, with no row
    # on the host. What the carrier answers of ITSELF decides, asked before its admission (its candidates' masks say the
    # same after it): a carrier that takes no slot (an estimator on the CPU, a kind that fits host rows) has the array
    # brought home here, once and counted; a fit that keeps X in its slot and reads y on the host after all brings y
    # home itself (`_fit_search`). One compare for host arrays
    var lent = List[MemberLent]()
    var x_home = List[Float32]()
    var y_home = List[Float32]()
    var stays = False
    if r.x_lent or r.y_lent:
        var x_there = False
        var y_there = False
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if r.x_lent and member_handoff_route(entry[].plan.route):
                var mask = member_host_mask(entry[].plan, entry[].state)
                x_there = member_device_x(mask, MEMBER_OP_FIT)
                # (lane w1177: several columns too; a carrier whose candidates read those on the host brings them home itself)
                y_there = x_there and r.y_lent and (mask & MEMBER_DEVICE_Y_FIT) != 0
        var held = r.slot_mode == entry[].plan.route.mode and r.slot_vendor == entry[].plan.route.vendor
        if x_there and held and r.x_slot < 0:
            x_view = member_word_view(r.x_slot, r.n, r.d)
        elif x_there:
            lent.append(MemberLent(entry[].plan.route, r.x, r.n, r.d))
            x_view = lent[0].slot.view()
        elif r.x_lent:
            x_home = lent_home(r.x, r.n * r.d)
            x_view = MemberMatrix(Int(x_home.unsafe_ptr()), r.n, r.d, MEMBER_F32)
        if y_there:
            if held and r.y_slot < 0:
                y_view = member_word_view(r.y_slot, r.n, r.y_cols)
            else:
                lent.append(MemberLent(entry[].plan.route, r.y, r.n, r.y_cols))
                y_view = lent[len(lent) - 1].slot.view()
            y_view.dtype = r.y_dtype  # (float32 targets or labels, or int32 labels: the slot holds their words)
        elif r.y_lent:
            y_home = lent_home(r.y, r.n * r.y_cols)
            y_view = MemberMatrix(Int(y_home.unsafe_ptr()), r.n, r.y_cols, r.y_dtype)
        # (lane w1177: a response stays where X lies; labels that are texts are host words)
        stays = x_there and len(tool) > 0 and tool[1] >= 0.0 and r.n > 0 and r.y_dtype != SCHEMA_DTYPE_TEXT
    var classes = MEMBER_CLASSES_LABELS if r.classifier and r.y != 0 else 0
    # (the carrier is a GridSearchCV; `sized`: scikit-learn's cross_val_predict codes y before it fits, so the label -1 is a
    # class to an estimator that reads it as no label in every other tool, lane w973)
    var meta_fit = meta_search_renew(entry, y_view, classes, r.n, r.d, keys, values, sized)
    if stays and tool[6] != 0.0:  # (a logarithm is the glue's, which then has to read the store of the slots)
        stays = meta_state_glue_there(entry[].state)
    if sized and len(meta_fit.counts) > 1 and joint:
        # a ClassifierChain's one array: a float64 column an output
        tool[4] = Float64(len(meta_fit.counts))
    elif sized and len(meta_fit.counts) > 1 and stays:
        tool[4] = Float64(-len(meta_fit.counts))  # (every output's columns in the one slot)
    elif sized and len(meta_fit.counts) > 1:
        # lane w27-core (wave24-w24-audit item 3: was refused): a MULTI-OUTPUT classifier's predict_proba /
        # predict_log_proba, scikit-learn's LIST of per-output (n, classes_j) arrays: one float64 block per output,
        # the RUN's per-output buffers (model_selection/msel_search_run.mojo `_place_multi_proba`: width word minus
        # the outputs, the dst word the address of the blocks' addresses, kept in `buffer`). Once per call
        var outputs = len(meta_fit.counts)
        buffer = List[UInt8](length=8 * outputs, fill=UInt8(0))
        var addresses = _IntP(unsafe_from_address=Int(buffer.unsafe_ptr()))
        blocks = List[List[UInt8]](capacity=outputs)
        for j in range(outputs):  # small-loop(the outputs: one result block each)
            blocks.append(List[UInt8](length=max(8 * r.n * meta_fit.counts[j], 8), fill=UInt8(0)))
            addresses[unsafe_offset=j] = Int(blocks[j].unsafe_ptr())
        tool[3] = Float64(Int(buffer.unsafe_ptr()))
        tool[4] = Float64(-outputs)
    elif sized:
        var k = meta_fit.classes() if meta_fit.encoded() else 0
        tool[4] = Float64(k if (proba or k > 2) else 1)
    if stays:
        tool[3] = Float64(Int(Pointer(to=left.slot)))
        tool[5] = -1.0  # (`MselSearchPlan.respond_dtype`: the responses stay on the device)
    elif len(tool) > 0 and tool[1] >= 0.0 and tool[4] > 0.0:
        buffer = List[UInt8](length=max(8 * r.n * Int(tool[4]), 8), fill=UInt8(0))
        tool[3] = Float64(Int(buffer.unsafe_ptr()) if r.n > 0 else 0)
    if len(tool) > 0:
        _tool_tail(entry[].state, tool)
    if r.fit.weighed():
        meta_state_search_params(entry[].state, r.fit.steps)  # (`params`: for the fits, never for the scores)
    if seed:
        meta_state_search_seed(entry[].state, seed.value())  # this one fold's, dealt by `_fold_seeds`
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.x = x_view
    call.y = y_view
    call.classes = classes
    # (`r` holds the weights past this call; the search hands them to its fits alone, `MselSearchPlan.weights`)
    call.weights = (MemberMatrix(Int(r.fit.weights.unsafe_ptr()), r.n, 1, MEMBER_F32) if len(r.fit.weights) > 0
                    else MemberMatrix())
    call.flags = 0
    call.fit_output = 0
    call.targets = targets
    var label_words = List[Float64]()
    if meta_fit.encoded():
        call.y = meta_fit.y_codes()
        call.classes = meta_fit.classes()
        call.class_counts = meta_fit.counts_address()
        # (lane w1177) and what the codes stand for, as the C fit says it (core/member_state_ops.mojo): the door keeps codes
        # that lie in a slot there only for a fit told so, and brought every carrier's labels home; and a `scoring` below
        # that reads the label 1 was told the codes were the labels
        label_words = member_label_words(meta_fit.labels, call.classes)
        call.labels_told = MemberMatrix(Int(label_words.unsafe_ptr()), len(label_words), 1, MEMBER_F64)
    call.groups = meta_fit.groups_view()
    var kept = MemberFitKept()
    try:
        member_host_fit(entry[].plan, entry[].record, call, keys, values, kept)
    except error:
        if meta_fit.encoded() and kept.labels_set:
            swap(kept.labels, meta_fit.labels)
        entry[].record.keep_fit(kept)
        raise error^
    if meta_fit.encoded():
        kept.labels_set = True
        swap(kept.labels, meta_fit.labels)
    entry[].record.keep_fit(kept)
    _ = len(meta_fit.codes)  # read through the call's views: alive past the fit
    _ = len(label_words)
    _ = len(meta_fit.groups)
    _ = len(meta_fit.counts)
    _ = len(meta_fit.left)  # (labels coded on the device: their slot, read by the fit)
    _ = len(lent)  # (the lent arrays' slots: each goes when this list does, after the fit)
    _ = len(x_home)
    _ = len(y_home)


def _tool(keep: Bool, respond: Int, rows: Bool, dst: Int, width: Int, dtype: Int, log: Bool) -> List[Float64]:
    var words = List[Float64](capacity=_TOOL_WORDS)
    words.append(1.0 if keep else 0.0)
    words.append(Float64(respond))
    words.append(1.0 if rows else 0.0)
    words.append(Float64(dst))
    words.append(Float64(width))
    words.append(Float64(dtype))
    words.append(1.0 if log else 0.0)
    return words^


# ---------------------------------------------------------------- the carrier's answer


struct _Scores(Movable):
    """The fitted carrier's search words (core/ensemble_member.mojo `_fit_search`'s layout), read once: per scorer
    table its test (and train) scores candidate-major (c * folds + f), and the tool tail."""
    var folds: Int
    var m: Int
    var tables: Int
    var train: Bool
    var test_scores: List[List[Float64]]
    var train_scores: List[List[Float64]]
    var fit_seconds: List[Float64]
    var score_seconds: List[Float64]
    var fold_train: List[List[Int64]]
    var fold_test: List[List[Int64]]

    def __init__(out self):
        self.folds = 0
        self.m = 0
        self.tables = 0
        self.train = False
        self.test_scores = List[List[Float64]]()
        self.train_scores = List[List[Float64]]()
        self.fit_seconds = List[Float64]()
        self.score_seconds = List[Float64]()
        self.fold_train = List[List[Int64]]()
        self.fold_test = List[List[Int64]]()


def _scores(handle: Int, tool: Bool, rows: Bool) raises -> _Scores:
    """The carrier's tables and (with `tool`) its tool tail (`_search_tool_words`: units, their fit and test-score
    seconds; with `rows` each fold's train and test rows)."""
    var entry = member_state_find(handle)
    var w = meta_search_fitted_words(entry)
    var out = _Scores()
    out.folds = Int(w[1])
    out.m = Int(w[3])
    out.train = w[4] != 0.0
    out.tables = Int(w[6])
    var m = out.m
    var folds = out.folds
    var per = m * (2 * folds + 4) if out.train else m * (folds + 3)
    var at = META_SEARCH_HEAD
    if len(w) < at + out.tables * per:
        raise Error("RuntimeError: mojolearn: the carrier search's tables are malformed")
    for _ in range(out.tables):  # small-loop(the scorers' tables)
        var te = List[Float64](capacity=m * folds)
        for i in range(m * folds):  # driver-loop: over the units (their test scores)
            te.append(w[at + i])
        out.test_scores.append(te^)
        var tr = List[Float64]()
        if out.train:
            var t0 = at + m * folds + 3 * m
            tr = List[Float64](capacity=m * folds)
            for i in range(m * folds):  # driver-loop: over the units (their train scores)
                tr.append(w[t0 + i])
        out.train_scores.append(tr^)
        at += per
    if not tool:
        return out^
    if at >= len(w):
        raise Error("RuntimeError: mojolearn: the carrier search kept no cv tool answer")
    var units = Int(w[at])
    at += 1
    if len(w) < at + 2 * units:
        raise Error("RuntimeError: mojolearn: the carrier search's cv tool answer is malformed")
    for u in range(units):  # driver-loop: over the units (their fits' seconds)
        out.fit_seconds.append(w[at + u])
    at += units
    for u in range(units):  # driver-loop: over the units (their test scores' seconds)
        out.score_seconds.append(w[at + u])
    at += units
    if rows:
        for _ in range(folds):  # driver-loop: over the folds (their rows)
            var ntr = Int(w[at])
            var nte = Int(w[at + 1])
            at += 2
            var tr = List[Int64](capacity=ntr)
            for i in range(ntr):  # native output marshaling: one fold's row numbers out of the float64 words
                tr.append(Int64(Int(w[at + i])))
            at += ntr
            var te = List[Int64](capacity=nte)
            for i in range(nte):  # native output marshaling: one fold's row numbers out of the float64 words
                te.append(Int64(Int(w[at + i])))
            at += nte
            out.fold_train.append(tr^)
            out.fold_test.append(te^)
    return out^


def _f64_field(name: String, values: List[Float64], start: Int, count: Int) -> ResultArray:
    """A float64 vector field of `count` values from `start`."""
    var data = field_bytes(count, MEMBER_F64)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(count):  # driver-loop: over one field's values (units or folds)
        dst[unsafe_offset=i] = values[start + i]
    return field_vector(name, MEMBER_F64, count, data^)


def _f64_block(name: String, values: List[Float64], rows: Int, cols: Int) -> ResultArray:
    """A float64 rows x cols field of row-major `values`."""
    var data = field_bytes(rows * cols, MEMBER_F64)
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(rows * cols):  # driver-loop: over the block's values (units)
        dst[unsafe_offset=i] = values[i]
    return field_matrix(name, MEMBER_F64, rows, cols, data^)


def _i64_field(name: String, values: List[Int64]) -> ResultArray:
    var data = field_bytes(len(values), MEMBER_I64)
    if len(values) > 0:
        unsafe_memcpy(dest=_I64P(unsafe_from_address=Int(data.unsafe_ptr())), src=values.unsafe_ptr(),
                      count=len(values))
    return field_vector(name, MEMBER_I64, len(values), data^)


def _carrier_notices(handle: Int, mut notices: List[String], mut categories: List[Int]) raises:
    """The carrier's warnings for the tool's result (model_selection/meta_admit_search.mojo `meta_search_tool_notices`:
    its fits' own warnings, scikit-learn's "Scoring failed" UserWarning and FitFailedWarning under a numeric
    error_score, each permuted target's), after the tool's own notices; once per tool call, after its one fit."""
    meta_search_tool_notices(member_state_find(handle), notices, categories)


def _carrier_told(handle: Int, mut notices: List[String], mut categories: List[Int]):
    """`_carrier_notices` of a carrier whose fit, or a later step, refused: those given before the refusal. None for a
    carrier that was not made. The refusal path; never raises (the refusal stands)."""
    try:
        if handle != 0:
            _carrier_notices(handle, notices, categories)
    except:
        pass


def _tool_refused(handle: Int, error: Error, mut notices: List[String], mut categories: List[Int],
                  own: Int = 0) -> Error:
    """THE REFUSAL OF A TOOL: its carrier `handle` freed, and the warnings given before the refusal at the end of its text
    (core/refusal_fields.mojo `refusal_notices`), for the tool's caller has no state to read them from: the tool's `own`
    first ones, then its carrier's, unless `notices` holds these already. scikit-learn's tools warn as they fit, so a
    caller there has seen them when the exception comes."""
    if len(notices) == own:
        _carrier_told(handle, notices, categories)
    _free(handle)
    return Error(String(error) + refusal_notices(notices, categories))


def _mint(var fields: List[ResultArray], notices: List[String], categories: List[Int]) raises -> Int:
    result_notices_append(fields, notices, categories)
    return result_mint(-1, fields^)


# ---------------------------------------------------------------- 0 cross_val_score, 1 cross_validate


def _cross_val_score(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`msel_cross_val_score`: the carrier over the tool's cv, its one table's test scores. With `devices` given on a
    GPU library: the folds spread over the devices (`_cross_val_score_devices`, lane w520-d2)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=_A_DEVICES] != 0 and q[unsafe_offset=_I_DEVICES] == 1:
            # lane w520-d2a (ONE DEVICE, core/member_devices.mojo `_one_device`): one device is the ordinary call
            # below, instruction for instruction (no fold driver). Device 0 only: another single device is refused
            var one = _F64P(unsafe_from_address=a[unsafe_offset=_A_DEVICES])[unsafe_offset=0]
            if one != 0.0:
                raise Error("ValueError: devices=[" + String(Int(one)) + "] names one device other than 0; one "
                    + "device runs on device 0: pass devices=None (or [0]), or list several devices")
        elif a[unsafe_offset=_A_DEVICES] != 0 and q[unsafe_offset=_I_DEVICES] > 1:
            return _cross_val_score_devices(a, q, f)
    var r = _score_request(a, q)
    _refuse_groups_without_splitter(r)
    var handle = _carrier(r, _cv_value(r.cv), _error_score(q, f), False)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var categories = List[Int]()
    try:
        _carrier_fit(handle, r, List[Float64](), 0)
        var s = _scores(handle, False, False)
        fields.append(_f64_field(String("scores"), s.test_scores[0], 0, s.folds))
        _carrier_notices(handle, notices, categories)
    except error:
        raise _tool_refused(handle, error, notices, categories)
    _free(handle)
    return _mint(fields^, notices, categories)


def _cross_validate(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`msel_cross_validate` (`_tool_scores_dict`'s keys, in its order): fit_time, score_time, test_<name>
    (train_<name>), estimator, indices."""
    var r = _Request(a, q)
    _refuse_groups_without_splitter(r)
    var return_train = q[unsafe_offset=11] != 0
    var return_estimator = q[unsafe_offset=12] != 0
    var return_indices = q[unsafe_offset=13] != 0
    var handle = _carrier(r, _cv_value(r.cv), _error_score(q, f), return_train)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var categories = List[Int]()
    try:
        _carrier_fit(handle, r, _tool(return_estimator, -1, return_indices, 0, 1, MEMBER_F64, False), 0)
        _carrier_notices(handle, notices, categories)
        var s = _scores(handle, True, return_indices)
        var k = s.folds
        fields.append(_f64_field(String("fit_time"), s.fit_seconds, 0, k))
        fields.append(_f64_field(String("score_time"), s.score_seconds, 0, k))
        for j in range(s.tables):  # small-loop(the scorers' tables)
            var name = r.names[j] if r.many and j < len(r.names) else String("score")
            fields.append(_f64_field("test_" + name, s.test_scores[j], 0, k))
            if return_train:
                fields.append(_f64_field("train_" + name, s.train_scores[j], 0, k))
        if return_estimator:
            var handles = _kept_estimators(handle)
            # one family word per handle: the call pairs them into (family, handle) rows by position
            # (core/member_result.mojo `member_result_state_rows`, which refuses two counts that differ; a rank-0 family
            # refused every call of more than one fold)
            var family = member_state_find(r.estimator)[].family
            var families = List[Int64](length=len(handles), fill=Int64(family))
            fields.append(_i64_field(String("estimator"), handles))
            fields.append(_i64_field(String("estimator_family"), families))
        if return_indices:
            var tr = List[Int64]()
            var tr_ends = List[Int64]()
            var te = List[Int64]()
            var te_ends = List[Int64]()
            for fo in range(len(s.fold_test)):  # driver-loop: over the folds (their rows end to end)
                tr.extend(Span(s.fold_train[fo]))
                tr_ends.append(Int64(len(tr)))
                te.extend(Span(s.fold_test[fo]))
                te_ends.append(Int64(len(te)))
            fields.append(_i64_field(String("indices_train"), tr))
            fields.append(_i64_field(String("indices_train_ends"), tr_ends))
            fields.append(_i64_field(String("indices_test"), te))
            fields.append(_i64_field(String("indices_test_ends"), te_ends))
    except error:
        raise _tool_refused(handle, error, notices, categories)
    _free(handle)
    return _mint(fields^, notices, categories)


def _kept_estimators(handle: Int) raises -> List[Int64]:
    """return_estimator: each kept unit state (the carrier's fold states, unit order) as a NEW C state of the base's
    class made by name with the base's values, the unit's fitted blocks copied in and the fit's labels kept
    (core/meta_admit_result.mojo `meta_fitted_clone_shaped`, best_estimator_'s one clone body); 0 for a failed fit. The
    caller owns each handle."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if len(record.nested_index) != 1:
        raise Error("RuntimeError: mojolearn: the carrier search does not match its estimator")
    var states = meta_state_kept_units(entry[].state)
    var plan = meta_state_base_plan(entry[].state)
    # owed-core audit: every output's classes of a carrier fitted on a 2-D y (the clone keeps them all, as
    # best_estimator_'s does); a one-output fit's one table as before. Once per read, outside the units' loop
    var labels = record.labels.copy()
    var out = List[Int64](capacity=len(states))
    for u in range(len(states)):  # driver-loop: over the kept unit states (one clone each)
        if states[u] == 0:
            out.append(Int64(0))
            continue
        # lane w80-shapes: with the carrier's fitted shape (each fold saw X's columns and y's outputs as given), kept
        # by a META unit and by a leaf of a from-fit family that reads none from its blocks (an SVC fold estimator
        # refused n_features_in_)
        out.append(Int64(meta_fitted_clone_shaped(record.nested_index[0], record.nested_keys[0],
                                                  record.nested_values[0], plan, states[u], labels,
                                                  record.fitted_shape, record.y_dtype)))
    return out^


# ---------------------------------------------------------------- 2 cross_val_predict


def _cross_val_predict(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`msel_cross_val_predict`: the carrier with a response (its RESULT BUFFER made here), then a classifier's
    predict decoded into its labels."""
    var r = _Request(a, q)
    _refuse_groups_without_splitter(r)
    var method = q[unsafe_offset=14]
    var respond = MEMBER_OP_PREDICT
    var log = False
    if method == 1:
        respond = MEMBER_OP_PREDICT_PROBA
    elif method == 2:
        respond = MEMBER_OP_DECISION
    elif method == 3:
        respond = MEMBER_OP_PREDICT_PROBA
        log = True
    var n = r.n
    var width = 1
    var two_d = False
    var integral = False
    var outputs = r.y_cols if r.y != 0 else 1
    # lane w27-core (wave24-w24-audit item 3): a multi-output CLASSIFIER's predict_proba / predict_log_proba answer
    # scikit-learn's LIST of per-output (n, classes_j) arrays: "predictions.<j>", "predictions" a LIST in the RESULT's
    # nesting (core/result_store.mojo), sized by the carrier's admission (`_carrier_fit_sized`'s blocks)
    # a ClassifierChain's are one array, a column an output, as its decision_function is; no other estimator of several
    # outputs has a decision_function, and no regressor any of the three
    var joint = outputs > 1 and r.classifier and respond != MEMBER_OP_PREDICT and _ends_in_chain(_asked_plan(r.estimator))
    var listed = outputs > 1 and r.classifier and respond == MEMBER_OP_PREDICT_PROBA and not joint
    if outputs > 1 and respond != MEMBER_OP_PREDICT and not listed and not joint:
        raise Error("AttributeError: '" + member_state_find(r.estimator)[].record.name + "' object has no attribute '"
                    + (String("decision_function") if method == 2 else (String("predict_log_proba") if method == 3
                       else String("predict_proba"))) + "'")
    # a classifier's response other than predict: its width is the class count, which the carrier's fit-time
    # admission counts in its one encode of y (`_carrier_fit_sized`; audit-misc: no second encode here)
    var sized = r.classifier and respond != MEMBER_OP_PREDICT
    if respond == MEMBER_OP_PREDICT:
        integral = r.classifier
        if outputs > 1:
            # lane w22-meta: every output's prediction at each row (rows x outputs, row-major), as the RUN writes a
            # multi-output unit's response (core/msel_search_run.mojo `_map_multi_codes`)
            width = outputs
            two_d = True
    elif not r.classifier:
        # lane w22-meta (GaussianMixture / BayesianGaussianMixture predict_proba: "a cv tool response of 2 columns for 1
        # placed"): the width is asked of the estimator's plan WITH its construction words (the record's: what its
        # NEW read; the table entry's plan need not carry them), so a member that sizes an unfitted response from its
        # words (a mixture's n_components columns) answers it, over X's columns
        width = max(member_outputs(_asked_plan(r.estimator), respond, r.d, outputs), 1)
        two_d = width > 1 or respond == MEMBER_OP_PREDICT_PROBA
    var answers_ids = False
    if respond == MEMBER_OP_PREDICT and not r.classifier and outputs == 1:
        # lane w22-meta: a clusterer's predict (a mixture's component ids, int32) placed as int64 words, as
        # scikit-learn's cross_val_predict answers its labels (was float64)
        var plan_dtype = member_output_dtype(_asked_plan(r.estimator), respond, r.d, 1, MEMBER_F32)
        answers_ids = plan_dtype == MEMBER_I32 or plan_dtype == MEMBER_I64
    var dtype = MEMBER_I64 if integral or answers_ids else MEMBER_F64
    var buffer = List[UInt8]()  # (made by `_carrier_fit_sized`, which knows whether the answer needs one)
    var blocks = List[List[UInt8]]()  # a listed response's per-output blocks (`_carrier_fit_sized`)
    var left = MemberLeft(MemberHandoff())  # the answer where a lent X lies (lane w1177), in the place of both
    var tool = _tool(False, respond, False, 0, width, dtype, log)
    # cv None / int with no error_score (cross_val_predict raises every failure, as scikit-learn's)
    var handle = _carrier(r, _cv_value(r.cv), SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("raise")), False)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var categories = List[Int]()
    try:
        _carrier_fit_sized(handle, r, tool, 0, sized, respond == MEMBER_OP_PREDICT_PROBA, buffer, blocks, left, joint=joint)
        _carrier_notices(handle, notices, categories)
        if sized and not listed:
            width = Int(tool[4])
            two_d = width > 1 or respond == MEMBER_OP_PREDICT_PROBA
        if left.slot.given():
            var entry = member_state_find(handle)
            _predictions_there(entry[].plan.route, left.slot, entry[].record.labels, integral, listed, two_d, answers_ids,
                               fields)
        elif listed:
            # each output's block moved into its own field (no copy), "predictions" listed as their LIST
            if len(blocks) != outputs:
                raise Error("RuntimeError: cross_val_predict invariant: a multi-output classifier carrier sized "
                            + String(len(blocks)) + " blocks for " + String(outputs) + " outputs")
            var entry = member_state_find(handle)
            ref labels = entry[].record.labels
            if len(labels) != outputs:
                raise Error("RuntimeError: cross_val_predict invariant: a multi-output classifier carrier kept "
                            + String(len(labels)) + " label lists for " + String(outputs) + " outputs")
            var nesting = ResultNesting()
            for j in range(outputs):  # small-loop(the outputs: one field each)
                var data = List[UInt8]()
                swap(data, blocks[j])
                fields.append(field_matrix(String("predictions.") + String(j), MEMBER_F64, n, labels[j].count(),
                                           data^))
            nesting.as_list(String("predictions"), outputs)
            fields.extend(nesting.fields())
        elif integral:
            var entry = member_state_find(handle)
            ref labels = entry[].record.labels
            if len(labels) == 0:
                raise Error("RuntimeError: cross_val_predict invariant: a classifier carrier kept no fit labels")
            if outputs > 1:
                # lane w22-meta: each output's column decoded with that output's labels, in one pass
                # (core/member_labels.mojo `member_labels_decode_columns`, the MultiOutputClassifier predict's body)
                if len(labels) != outputs:
                    raise Error("RuntimeError: cross_val_predict invariant: a multi-output classifier carrier kept "
                                + String(len(labels)) + " label lists for " + String(outputs) + " outputs")
                var codes_at = Int(buffer.unsafe_ptr())
                if labels[0].is_text():
                    fields.append(member_result_text_labels(String("predictions"), labels, codes_at, MEMBER_I64, n,
                                                            outputs, member_present_text_form(entry[].record)))
                else:
                    var out_dtype = MEMBER_F64
                    var every_int = True
                    for j in range(outputs):  # small-loop(the outputs: their labels' dtype)
                        every_int = every_int and labels[j].dtype == MEMBER_I64
                    if every_int:
                        out_dtype = MEMBER_I64
                    var data = field_bytes(n * outputs, out_dtype)
                    member_labels_decode_columns(labels, codes_at, Int(data.unsafe_ptr()), out_dtype, n, outputs, False,
                                                 MEMBER_I64)
                    fields.append(field_matrix(String("predictions"), out_dtype, n, outputs, data^))
            elif labels[0].is_text():
                # (the one writer of TEXT labels, over the host's cores, in the text form predict answers: was a String a
                # row in a serial loop, answered as objects)
                fields.append(member_result_text_labels(String("predictions"), labels, Int(buffer.unsafe_ptr()),
                                                        MEMBER_I64, n, 1, member_present_text_form(entry[].record)))
            else:
                var out_dtype = MEMBER_I64 if labels[0].dtype == MEMBER_I64 else MEMBER_F64
                var data = field_bytes(n, out_dtype)
                member_labels_decode_rows(labels[0], Int(buffer.unsafe_ptr()), Int(data.unsafe_ptr()), out_dtype, n,
                                          1, False, MEMBER_I64)
                fields.append(field_vector(String("predictions"), out_dtype, n, data^))
        elif two_d:
            var data = List[UInt8]()
            swap(data, buffer)
            fields.append(field_matrix(String("predictions"), dtype, n, width, data^))
        else:
            var data = List[UInt8]()
            swap(data, buffer)
            fields.append(field_vector(String("predictions"), dtype, n, data^))
    except error:
        raise _tool_refused(handle, error, notices, categories)
    _free(handle)
    _ = len(buffer)  # written by the RUN through the tail's address: alive past the fit
    _ = left.slot.given()
    return _mint(fields^, notices, categories)


def _predictions_there(route: DeviceRoute, left: MemberHandoff, labels: List[MemberLabels], integral: Bool, listed: Bool,
                       two_d: Bool, ids: Bool, mut fields: List[ResultArray]) raises:
    """cross_val_predict's answer as device fields of the RESULT (lane w1177), of the elements the host form answers: the slot
    `left` holds every row's response in the caller's order, in the estimator's own type. `integral`: a classifier's int32
    codes, read as its fit's labels, a column an output; `listed`: a classifier's probabilities of several outputs, a field an
    output; `ids`: cluster numbers, as int64; else float64, exactly. Only the labels' table goes up. Once per call."""
    var n = left.rows
    var cols = left.cols
    var shape: List[Int] = [n]
    if two_d:
        shape.append(cols)
    if listed:
        var nesting = ResultNesting()
        var words = 2 if left.dtype == MEMBER_F64 else 1  # (the store's words an element)
        var cells = left.view()
        cells.cols = cols * words
        cells.dtype = MEMBER_F32
        var first = 0
        for j in range(len(labels)):  # small-loop(the outputs: one field each)
            var k = labels[j].count()
            var takes = List[Int32](capacity=k * words)
            for c in range(k * words):  # small-loop(the output's columns)
                takes.append(Int32(first * words + c))
            var answer = MemberAnswer(route, n, k, MEMBER_F64)
            if words == 2:
                var into = answer.view()
                into.cols = k * words
                into.dtype = MEMBER_F32
                member_handoff_columns(route, cells, takes, into, 0, 1.0)
            else:
                var own = MemberLeft(member_handoff_new(route, n, k))
                member_handoff_columns(route, cells, takes, own.slot.view(), 0, 1.0)
                answer.widened_of(own.slot)
                _ = own.slot.given()  # read by the launch above
            fields.append(answer.field(String("predictions.") + String(j), [n, k]))
            first += k
        if first != cols:
            raise Error("RuntimeError: cross_val_predict invariant: a multi-output classifier carrier answered "
                        + String(cols) + " columns for " + String(first) + " classes")
        nesting.as_list(String("predictions"), len(labels))
        fields.extend(nesting.fields())
        return
    if integral:
        if len(labels) != cols:
            raise Error("RuntimeError: cross_val_predict invariant: a classifier carrier kept " + String(len(labels))
                        + " label lists for " + String(cols) + " outputs")
        var dtype = MEMBER_I64
        for j in range(cols):  # small-loop(the outputs: their labels' dtype)
            if labels[j].dtype != MEMBER_I64:
                dtype = MEMBER_F64
        var classes = 0
        var table = member_labels_table(labels, cols, dtype, classes)
        var answer = MemberAnswer(route, n, cols, dtype)
        if not answer.labels_of(left, False, table, classes):
            raise Error("mojolearn: internal error (please report it): cross_val_predict was answered a class its fits did "
                        + "not see")
        fields.append(answer.field(String("predictions"), shape))
        return
    var answer = MemberAnswer(route, n, cols, MEMBER_I64 if ids else MEMBER_F64)
    if ids:
        _ = answer.labels_of(left, False, List[Int32](), 0)  # (no table: the int32 words, widened)
    elif left.dtype == MEMBER_F64:
        answer.copied_of(left.view())
    elif left.dtype == MEMBER_I32:
        var wide = MemberLeft(member_y_floats(route, left.view(), True))  # (whole numbers of several outputs)
        answer.copied_of(wide.slot.view())
        _ = wide.slot.given()  # read by the copy above
    else:
        answer.widened_of(left)
    fields.append(answer.field(String("predictions"), shape))


def _ends_in_chain(var plan: MemberPlan) raises -> Bool:
    """Whether the classifier `plan` answers its outputs as a ClassifierChain does, one array: a chain, or a Pipeline that
    ends in one, at any depth. Once per call."""
    while plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) >= 2:  # small-loop(the Pipelines one inside another)
        var kind = Int(plan.params[0])
        if kind == META_CHAIN_CLASSIFIER:
            return True
        if kind != META_PIPE_CLASSIFIER or Int(plan.params[1]) == 0:
            return False
        plan = meta_plan_last(Int(plan.params[1]))
    return False


def _asked_plan(handle: Int) raises -> MemberPlan:
    """The estimator state's plan with its construction words (the record's `words`: what its NEW read), for a width
    or dtype asked before any fit (core/member_abi.mojo `member_outputs`); once per call (lane w22-meta)."""
    var entry = member_state_find(handle)
    var plan = entry[].plan.copy()
    if len(entry[].record.words) > 0:
        plan.params = entry[].record.words.copy()
    return plan^


# ---------------------------------------------------------------- 3 validation_curve


def _one_scorer(r: _Request, caller: String) raises:
    """validate_params' scoring constraint (the door's `_one_scorer_check`): several names are refused before any
    fold or fit."""
    if r.many:
        var shown = String("[")
        for j in range(len(r.names)):  # small-loop(the scorer names)
            shown += ("" if j == 0 else ", ") + "'" + r.names[j] + "'"
        raise Error("ValueError: The 'scoring' parameter of " + caller + " must be a str among the scorer names, a "
            + "callable or None. Got " + shown + "] instead.")


def _range_values(address: Int, count: Int, exact: Bool) -> List[SchemaValue]:
    """param_range's candidates in the kind they were given (lane misc-a2, D-MSEL-1): an INTEGERS value (`exact`, its
    int64 words lent by `aux_exact`) gives int values, a NUMBERS value float values (Python sets each as given: 1.0
    stays a float)."""
    var out = List[SchemaValue](capacity=count)
    if exact:
        var words = _I64P(unsafe_from_address=address)
        for i in range(count):  # small-loop(the parameter's values)
            var v = words[unsafe_offset=i]
            out.append(SchemaValue(SCHEMA_VALUE_INT, Float64(Int(v)), v, String("")))
        return out^
    var given = fn_numbers(address, count)
    for i in range(len(given)):  # small-loop(the parameter's values)
        out.append(SchemaValue(SCHEMA_VALUE_FLOAT, given[i], String("")))
    return out^


def _validation_curve(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`msel_validation_curve`: the grid search over {param_name: param_range}, return_train_score, refit False; its
    split scores are the curve's (m candidates x k folds). X and y LENT ON THE DEVICE (lane w1090h) as cross_val_score's
    are: the carrier's fit reads them in slots (`_carrier_fit_sized`), and nothing else here reads a row."""
    var r = _Request(a, q)
    var name = fn_text(a[unsafe_offset=4], q[unsafe_offset=15])
    _one_scorer(r, String("validation_curve"))
    _refuse_groups_without_splitter(r)
    var values = _range_values(a[unsafe_offset=5], q[unsafe_offset=16], q[unsafe_offset=24] == 1)
    var handle = _carrier(r, _cv_value(r.cv), _error_score(q, f), True)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var categories = List[Int]()
    try:
        if len(values) == 0:
            # scikit-learn 1.9 (model_selection/_validation.py 2493-2510): the split runs, no fit, then
            # `_aggregate_score_dicts([])` reads `scores[0]`
            raise Error("IndexError: list index out of range")
        var carrier = member_state_find(handle)
        member_host_grid(carrier[].record, 0, name, values)
        _carrier_fit(handle, r, List[Float64](), 0)
        var s = _scores(handle, False, False)
        fields.append(_f64_block(String("train_scores"), s.train_scores[0], s.m, s.folds))
        fields.append(_f64_block(String("test_scores"), s.test_scores[0], s.m, s.folds))
        _carrier_notices(handle, notices, categories)
    except error:
        raise _tool_refused(handle, error, notices, categories)
    _free(handle)
    return _mint(fields^, notices, categories)


# ---------------------------------------------------------------- the base folds (4, 5)


def _folds_there(r: _Request, spec: MselSplitSpec, whole: Bool, mut sides: MselSides) -> Bool:
    """The folds of the stratifying splitter `spec` over a y lent on the device (lane w1090i), drawn where its labels lie: y
    copied device to device into a hand-off slot, coded there by the one label-coding launch and split as class codes in
    a slot are (model_selection/msel_split_spec_run.mojo `msel_spec_sides`, `msel_spec_sides_targets`): the folds a host y
    gives, no row of it home. `whole`: only labels that are whole numbers are stratified (an int cv). False, and `sides`
    unmade, where that is not possible: an estimator on the CPU, programs that do not read the store that holds the slot,
    labels that are no classes, any refusal of the split. The caller then brings y home and draws them there, so every
    refusal is said once, in the host path's own words. Once per call."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        try:
            var entry = member_state_find(r.estimator)
            var route = entry[].plan.route
            if (not r.y_lent or r.y_cols != 1 or not member_handoff_route(route)
                    or not msel_spec_slot_ok(spec, route.mode, route.vendor)):
                return False
            var groups = MselGroupCodes()
            if r.groups != 0:
                groups = msel_fn_group_codes(r.groups, r.groups_dtype, r.n)
            var lent = MemberLent(route, r.y, r.n, 1)
            var made = MselSides()
            if r.y_dtype == MEMBER_F32 and not whole:
                made = msel_spec_sides_targets(spec, r.n, member_x_word(lent.slot.view()), 0, 0, groups)
            else:
                var view = lent.slot.view()
                view.dtype = r.y_dtype
                var classes = List[UInt64]()
                var codes = HandedSlot()
                codes.slot = member_handoff_label_codes(route, view, classes)
                if not codes.given():
                    return False
                made = msel_spec_sides(spec, r.n, codes.word(), len(classes), groups)
                _ = codes.given()  # the plans read the codes through their slot's word
            _ = lent.slot.given()  # (and the labels through theirs)
            _ = len(groups.codes)
            swap(sides, made)
            return True
        except:
            return False
    return False


def _base_folds(mut r: _Request) raises -> MselSides:
    """`msel_cv_folds` / `msel_fold_source` (bindings/msel_cv_door.mojo): cv None / int: the default folds (a
    classifier's stratified when y is discrete: `msel_fn_default_folds`); a splitter handle: its split over
    X's rows, y and groups (core/split_member.mojo `split_spec_of_handle`, `msel_spec_sides`). msel_fn_entry.mojo
    `_descriptor_folds`' steps, over this request. A y LENT ON THE DEVICE (lane w1090i): stratified folds are drawn where
    it lies (`_folds_there`; an int cv's are StratifiedKFold's, the same allocation), else y comes home here, once and
    counted; folds of the rows alone read none of it."""
    if r.y_lent:
        var asked = MselSplitSpec()
        if r.cv >= MSEL_FN_HANDLE_FLOOR:
            asked = split_spec_of_handle(r.cv)
        elif r.classifier and r.y_cols == 1:
            asked.kind = MSEL_SPEC_STRATIFIED_KFOLD
            asked.k = 5 if r.cv == 0 else r.cv
            asked.route = meta_route_entries().split
        if msel_spec_stratified(asked.kind):
            var there = MselSides()
            var given = r.cv >= MSEL_FN_HANDLE_FLOOR  # (an int cv's own refusals are below)
            if ((given or (asked.k >= 2 and asked.k <= r.n and r.groups == 0))
                    and _folds_there(r, asked, not given, there)):
                return there^
            r.host(False, True)
    var n = r.n
    var route = meta_route_entries().split
    if r.cv < MSEL_FN_HANDLE_FLOOR:
        _refuse_groups_without_splitter(r)
        var k = msel_fn_fold_count(r.cv, n)
        # (a y of several columns is never stratified: scikit-learn's check_cv)
        return msel_fn_default_folds(route, n, k, r.y, r.y_dtype, r.classifier and r.y != 0 and r.y_cols == 1)
    var spec = split_spec_of_handle(r.cv)
    return _spec_folds(spec, r)


def _columns_codes(spec: MselSplitSpec, r: _Request) raises -> MselTargetCodes:
    """The classes a stratified splitter reads of a y of several columns, as a search's fit reads them
    (ensemble/ensemble_member.mojo `_fit_search_body`): StratifiedShuffleSplit each row's joined words, the others none, in
    scikit-learn's words. Once per call."""
    if r.classifier:
        var fit = MetaAdmitFit()
        meta_admit_encode_outputs(MemberMatrix(r.y, r.n, r.y_cols, r.y_dtype), String("cross_val_score"), fit)
        if spec.kind != MSEL_SPEC_STRATIFIED_SHUFFLE:
            raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got '"
                        + _multi_target_type(fit) + "' instead.")
        var labels = _Labels()
        for j in range(len(fit.labels)):  # small-loop(the outputs)
            _label_set(labels, fit.labels[j], False)
        var joined = meta_joined_labels(Int(fit.codes.unsafe_ptr()), labels.joined, 0, fit.counts, r.n, r.y_cols)
        _ = len(fit.codes)  # read through its address above
        return msel_joined_row_codes(joined)
    if spec.kind != MSEL_SPEC_STRATIFIED_SHUFFLE:
        var count = r.n * r.y_cols
        var values = List[Float32](capacity=count)
        for i in range(count):  # driver-loop: over a refused target's values
            values.append(Float32(_at(r.y, r.y_dtype, i)))
        var words = msel_multi_output_type(Int(values.unsafe_ptr()), count)
        _ = len(values)
        raise Error("ValueError: Supported target types are: ('binary', 'multiclass'). Got '" + words + "' instead.")
    return msel_joined_row_codes(meta_joined_values(r.y, r.y_dtype, r.n, r.y_cols))


def _spec_folds(spec: MselSplitSpec, r: _Request) raises -> MselSides:
    var held = MselTargetCodes()
    var codes = 0
    var classes = 0
    if msel_spec_stratified(spec.kind):
        held = msel_fn_codes(r.y, r.y_dtype, r.n) if r.y_cols == 1 else _columns_codes(spec, r)
        codes = Int(held.codes.unsafe_ptr())
        classes = held.m
    var groups = MselGroupCodes()
    if r.groups != 0:
        groups = msel_fn_group_codes(r.groups, r.groups_dtype, r.n)
    elif msel_spec_grouped(spec.kind):
        raise Error("ValueError: The 'groups' parameter should not be None.")
    var sides = msel_spec_sides(spec, r.n, codes, classes, groups)
    _ = len(held.codes)  # the plans and fills read the codes through their address
    _ = len(groups.codes)
    return sides^


# ---------------------------------------------------------------- 4 learning_curve


struct _Curve(Movable):
    """learning_curve's scores and seconds, size-major (size si, fold fo: si * folds + fo)."""
    var train: List[Float64]
    var test: List[Float64]
    var fit_seconds: List[Float64]
    var score_seconds: List[Float64]

    def __init__(out self, units: Int):
        self.train = List[Float64](length=units, fill=0.0)
        self.test = List[Float64](length=units, fill=0.0)
        self.fit_seconds = List[Float64](length=units, fill=0.0)
        self.score_seconds = List[Float64](length=units, fill=0.0)


struct _Partial(Movable):
    """What every partial_fit of an incremental learning curve is given beside its rows: y's codes and classes (a
    classifier's; none otherwise), whether the estimator's partial_fit reads y, and its keyword `classes`, every class of
    y as scikit-learn's `classes=np.unique(y)`."""
    var codes: List[Int32]
    var items: List[List[UInt8]]  # each TEXT class's bytes; empty for numbers
    var reads_y: Bool
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.codes = List[Int32]()
        self.items = List[List[UInt8]]()
        self.reads_y = False
        self.keys = List[String]()
        self.values = List[SchemaValue]()


def _partial_of(mut r: _Request) raises -> _Partial:
    """The estimator's partial_fit, or scikit-learn's refusal of one that has none. Once per call."""
    var out = _Partial()
    var entry = member_state_find(r.estimator)
    var inputs = -1
    if entry[].record.named():
        ref e = schema_estimator_ref(entry[].record.index)[]
        for i in range(len(e.methods)):  # small-loop(the estimator's methods)
            if e.methods[i].op == MEMBER_OP_PARTIAL_FIT and e.methods[i].name == "partial_fit":
                inputs = e.methods[i].inputs
    if inputs < 0 or (entry[].family == MEMBER_FAMILY_ENSEMBLE and (entry[].record.mask & MEMBER_CAN_PARTIAL_FIT) == 0):
        raise Error("ValueError: An estimator must support the partial_fit interface to exploit incremental learning")
    if len(r.fit.weights) > 0 and (inputs & SCHEMA_INPUT_WEIGHTS) == 0:
        raise Error("TypeError: " + entry[].record.name + ".partial_fit() got an unexpected keyword argument 'sample_weight'")
    if r.x_dtype == FORM_DOCUMENTS:
        raise Error(admission_rank_text("X", 1, ADMIT_RANK_2))  # (nor documents: a Pipeline has no partial_fit)
    if (r.x_dtype & SPARSE_LAYOUT_BIT) != 0:
        # (no estimator with a partial_fit reads a sparse X in the folds' scoring: MEMBER_CAN_X_CSR's kinds have none)
        raise Error(sparse_refuse_text(entry[].record.name))
    out.reads_y = r.y != 0 and (inputs & SCHEMA_INPUT_Y) != 0
    if not (r.classifier and out.reads_y):
        return out^
    var fit = MetaAdmitFit()
    if not r.y_lent or not _partial_labels_there(r, fit):
        r.host(False, True)  # (nothing for a host y)
        meta_admit_encode(MemberMatrix(r.y, r.n, 1, r.y_dtype), String("learning_curve"), fit)
    ref labels = fit.labels[0]
    var given = SchemaValue(List[Float64]())
    if labels.is_text():
        var text = String("")
        for c in range(labels.count()):  # small-loop(the classes)
            var item = labels.text_item(c)
            if c > 0:
                text += _SEPARATOR
            out.items.append(item.copy())
            _ = item.pop()  # its NUL
            text += String(from_utf8=Span(item))
        given = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)
    else:
        for c in range(labels.count()):  # small-loop(the classes)
            if labels.dtype == MEMBER_I64:
                given.exact.append(bitcast[DType.int64](labels.words[c]))
            else:
                given.numbers.append(bitcast[DType.float64](labels.words[c]))
    if (inputs & SCHEMA_INPUT_CLASSES) != 0:
        out.keys.append(String("classes"))
        out.values.append(given^)
    out.codes = fit.codes.copy()
    return out^


def _partial_x_there(r: _Request, mut y_too: Bool) raises -> Bool:
    """Whether every partial_fit of an incremental curve reads its rows of a lent X in a hand-off slot (lane w1090i), as its
    kind answers (core/member_abi.mojo MEMBER_DEVICE_X_STEP; lane w1108: it was the SGD family's name), and each size's
    scores read the rows there too, so that X is never brought home fold by fold. `y_too` (lane w1108): and a lent y beside
    it, whose batches are coded where they lie. Not a y whose scores read it on the host (scoring None over a
    meta-estimator, whose own `score` does: ensemble/ensemble_member.mojo `_search_y_stays`): it comes home once, before
    the steps, not once a score. Once per call."""
    y_too = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if r.x_lent:
            var entry = member_state_find(r.estimator)
            var mask = member_host_mask(entry[].plan, entry[].state)
            if (member_device_x(mask, MEMBER_OP_PARTIAL_FIT) and member_device_x(mask, MEMBER_OP_PREDICT)
                    and member_handoff_route(entry[].plan.route)):
                y_too = (r.y_lent and r.y_cols == 1 and (mask & MEMBER_DEVICE_Y_FIT) != 0
                         and (entry[].family != MEMBER_FAMILY_ENSEMBLE or r.scoring.kind != SCHEMA_VALUE_NONE))
                return True
    return False


def _partial_labels_there(r: _Request, mut fit: MetaAdmitFit) raises -> Bool:
    """The classes of a y lent on the device, coded where it lies (lane w1108), into `fit`, as `meta_admit_encode` finds a
    host y's: they come home, no row does. False where the labels are no classes: the caller brings y home, whose coding
    says so. Once per incremental curve."""
    var route = member_state_find(r.estimator)[].plan.route
    var lent = MemberLent(route, r.y, r.n, 1)
    var view = lent.slot.view()
    view.dtype = r.y_dtype
    var words = List[UInt64]()
    var codes = HandedSlot()  # (freed here: each batch is coded against the classes by its partial_fit)
    codes.slot = member_handoff_label_codes(route, view, words)
    _ = lent.slot.given()  # read by the coding above
    if not codes.given():
        return False
    fit.labels.append(MemberLabels(MEMBER_I64 if r.y_dtype == MEMBER_I32 else MEMBER_F64, words^))
    return True


def _partial_step(r: _Request, with_partial: _Partial, handle: Int, order: List[Int64], begin: Int, end: Int,
                  x_there: Int, y_there: Int) raises -> Float64:
    """One more partial_fit of the state `handle`, on X's rows order[begin:end]; its seconds. `x_there`: the word of the
    slot that holds the whole X (0: host rows at `r.x`); the step's rows are then one gather on the device. `y_there` (lane
    w1108): y's, the same way."""
    var rows = List[Int64](capacity=max(end - begin, 0))
    if end > begin:
        rows.extend(Span(order)[begin:end])
    var n = len(rows)
    var x = List[UInt8]()
    var taken = HandedSlot()
    var y = List[UInt8]()
    var w = List[UInt8]()
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    if x_there < 0 and n > 0:
        taken.slot = member_handoff_rows(member_handoff_adopt(entry[].plan.route, member_word_view(x_there, r.n, r.d)), rows)
        call.x = taken.slot.view()
    else:
        x = _gather_rows(r.x, rows, r.d, 4) if x_there == 0 else List[UInt8](length=4, fill=UInt8(0))
        call.x = MemberMatrix(Int(x.unsafe_ptr()), n, r.d, MEMBER_F32)
    var taken_y = HandedSlot()
    if with_partial.reads_y and y_there < 0 and n > 0:
        taken_y.slot = member_handoff_rows(member_handoff_adopt(entry[].plan.route, member_word_view(y_there, r.n, 1)), rows)
        call.y = taken_y.slot.view()
        call.y.dtype = r.y_dtype
        call.classes = MEMBER_CLASSES_LABELS if r.classifier else 0
    elif with_partial.reads_y:
        if len(with_partial.items) > 0:
            for i in range(n):  # driver-loop: over one step's TEXT labels (packed one after another)
                y.extend(Span(with_partial.items[Int(with_partial.codes[Int(rows[i])])]))
        else:
            y = _gather_rows(r.y, rows, 1, member_dtype_bytes(r.y_dtype))
        call.y = MemberMatrix(Int(y.unsafe_ptr()), n, 1, r.y_dtype)
        call.classes = MEMBER_CLASSES_LABELS if r.classifier else 0
    if len(r.fit.weights) > 0:
        w = _gather_rows(Int(r.fit.weights.unsafe_ptr()), rows, 1, 4)
        call.weights = MemberMatrix(Int(w.unsafe_ptr()), n, 1, MEMBER_F32)
    var started = perf_counter_ns()
    member_state_fit(entry, call, MEMBER_OP_PARTIAL_FIT, n, r.d, with_partial.keys, with_partial.values)
    var seconds = Float64(perf_counter_ns() - started) / 1e9
    _ = len(x)  # read by the call through its views
    _ = taken.given()
    _ = taken_y.given()
    _ = len(y)
    _ = len(w)
    return seconds


def _step_told(entry: MemberStatePtr, mut notices: List[String], mut categories: List[Int]):
    """The warnings of the state's last partial_fit, whether it returned or refused, as the C library answers a state's
    (capi/mojolearn_core_capi.mojo `_estimator_notice_locked`: the call's own channel, else the member's). Once a fold's
    step: one length test, then `_member_told`'s. Never raises."""
    if len(entry[].record.call_notice_texts) > 0:
        notices.extend(entry[].record.call_notice_texts.copy())
        categories.extend(entry[].record.call_notice_categories.copy())
        return
    _member_told(entry[].plan, entry[].state, entry[].record, notices, categories)


def _member_told(plan: MemberPlan, state: Int, record: MemberSchemaRecord, mut notices: List[String],
                 mut categories: List[Int], scores: Bool = True):
    """The warnings of the last fit of the member state `state`, whether it returned or refused; without `scores`, less a
    failed score's, which the caller words. Once a fold: the record's mask tested, then, for a kind that keeps notices,
    whether this fit left any (one member call that answers rows 0 when it left none); no text is made unless it did.
    Never raises."""
    if (record.mask & MEMBER_CAN_NOTICES) == 0:
        return
    try:
        var words = List[Float64]()
        member_notices_read(plan, state, words)
        if len(words) == 0 and not member_notice_beside(record):
            return
        if not scores:
            var kept = List[Float64]()
            for i in range(len(words) // MEMBER_NOTICE_WORDS):  # small-loop(a warned fold's notices: a few)
                if Int(words[MEMBER_NOTICE_WORDS * i]) != MEMBER_NOTICE_SCORE_FAILED:
                    for j in range(MEMBER_NOTICE_WORDS):  # small-loop(one notice's words)
                        kept.append(words[MEMBER_NOTICE_WORDS * i + j])
            swap(words, kept)
        var found = member_notice_words_told(words, record)
        notices.extend(found.texts.copy())
        categories.extend(found.categories.copy())
    except:
        pass  # (a kind that answers none before its first fit returns; a refusal stands)


def _incremental_curve(mut r: _Request, with_partial: _Partial, train: List[List[Int64]], test: List[List[Int64]],
                       sizes: List[Int], error_score: SchemaValue, mut notices: List[String],
                       mut categories: List[Int]) raises -> _Curve:
    """exploit_incremental_learning (scikit-learn 1.9.1 model_selection/_validation.py `_incremental_fit_estimator`): one
    unfitted copy of the estimator a fold, given at each size the rows that size adds (`train[prev:size]`) by partial_fit,
    then scored on the fold's first `size` rows and on its test rows. A partial_fit's refusal is raised, whatever
    error_score says, as there; a failed score is error_score's.

    A size continues from the one before it, so the sizes follow one another; the folds' partial_fits of one size run
    side by side, one a worker, where the kind answers from several threads at once (the search RUN's rule:
    MEMBER_GIL_FREE, never on Metal) and draws from no RandomStream (whose draws are taken in fold order). Each score is
    this module's own fold scoring over the FROZEN copy (nothing is fitted), one carrier after another: a carrier's sides
    run together and its metric programs one at a time (model_selection/msel_search_run.mojo)."""
    var folds = len(test)
    var out = _Curve(len(sizes) * folds)
    var entry = member_state_find(r.estimator)
    var together = (entry[].record.mask & MEMBER_GIL_FREE) != 0 and entry[].record.seeds == 0 and len(entry[].record.devices) == 0
    comptime if TARGET_HAS_APPLE_GPU:
        together = False
    var frozen_index = schema_find(String("FrozenEstimator"))
    var states = List[Int](length=folds, fill=0)
    var weights = MselFitParams()
    # X still lent here (`_partial_x_there`): one slot of the whole of it, which every fold's every step gathers from
    var x_whole = List[MemberLent]()
    var x_there = 0
    if r.x_lent:
        x_whole.append(MemberLent(entry[].plan.route, r.x, r.n, r.d))
        x_there = member_x_word(x_whole[0].slot.view())
    var y_whole = List[MemberLent]()  # (lane w1108: and one of the whole y)
    var y_there = 0
    if x_there < 0 and r.y_lent:
        y_whole.append(MemberLent(entry[].plan.route, r.y, r.n, r.y_cols))
        y_there = member_x_word(y_whole[0].slot.view())
    r.x_slot = x_there  # (each size's scores read the two there: `_carrier_fit_sized`)
    r.y_slot = y_there
    r.slot_mode = entry[].plan.route.mode
    r.slot_vendor = entry[].plan.route.vendor
    try:
        var family = 0
        var copies = List[MemberStatePtr](capacity=folds)  # (their entries, found once: `_step_told` reads one a step)
        for fo in range(folds):  # small-loop(the folds: one unfitted copy each)
            states[fo] = member_state_clone(entry, family)
            copies.append(member_state_find(states[fo]))
        var cap = meta_admit_cap(Int(r.n_jobs.integer) if r.n_jobs.kind == SCHEMA_VALUE_INT else -1)
        var workers = min(folds, max(native_unit_cores(), 1))
        if cap > 0:
            workers = min(workers, cap)
        var errors = List[String](length=folds, fill=String(""))
        for si in range(len(sizes)):  # driver-loop: over the sizes (each goes on from the one before it)
            var begin = sizes[si - 1] if si > 0 else 0
            var size = sizes[si]
            var seconds = List[Float64](length=folds, fill=0.0)

            def _fold_steps(t: Int) {imm r, imm with_partial, imm train, imm states, mut errors, mut seconds, imm begin,
                                     imm size, imm folds, imm workers, imm x_there, imm y_there}:
                for fo in range(t, folds, workers):  # driver-loop: over this worker's folds (one partial_fit each)
                    try:
                        var held = len(train[fo])
                        seconds[fo] = _partial_step(r, with_partial, states[fo], train[fo], min(begin, held),
                                                    min(size, held), x_there, y_there)
                    except error:
                        errors[fo] = String(error)

            if together and workers > 1:
                host_parallelize(_fold_steps, workers)
            else:
                for t in range(workers):  # driver-loop: over the folds of a kind that answers one call at a time
                    _fold_steps(t)
            for fo in range(folds):  # small-loop(the folds: their steps' warnings, to the first refusal in their order)
                _step_told(copies[fo], notices, categories)
                if errors[fo].byte_length() > 0:
                    raise Error(errors[fo])
                out.fit_seconds[si * folds + fo] = seconds[fo]
            var estimator = r.estimator
            swap(r.fit, weights)  # (the weights are partial_fit's: a frozen copy's fit and the scores read none)
            try:
                for fo in range(folds):  # driver-loop: over the folds (one scoring each, its sides together)
                    _frozen_scores(r, states[fo], frozen_index, train[fo], size, test[fo], error_score, si * folds + fo,
                                   out, notices, categories)
            except error:
                r.estimator = estimator
                swap(r.fit, weights)
                raise error^
            r.estimator = estimator
            swap(r.fit, weights)
    except error:
        for fo in range(folds):  # small-loop(the folds' copies)
            _free(states[fo])
        raise error^
    for fo in range(folds):  # small-loop(the folds' copies)
        _free(states[fo])
    _ = len(x_whole)  # every step gathered its rows from it through `x_there`
    _ = len(y_whole)
    return out^


def _frozen_scores(mut r: _Request, state: Int, frozen_index: Int, order: List[Int64], size: Int, test: List[Int64],
                   error_score: SchemaValue, unit: Int, mut out: _Curve, mut notices: List[String],
                   mut categories: List[Int]) raises:
    """The fitted `state`'s scores on X's rows order[:size] and `test`: the carrier over a FrozenEstimator of it, that one
    fold as its explicit folds. Leaves `r.estimator` at the frozen copy it frees; the caller puts its own back."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("estimator"))
    values.append(_handle_value(state))
    var frozen = member_state_new_named(frozen_index, keys, values)
    var carrier = 0
    try:
        r.estimator = frozen
        carrier = _carrier(r, SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")), error_score, True)
        var one = MselSides()
        var head = List[Int64](capacity=min(size, len(order)))
        head.extend(Span(order)[0 : min(size, len(order))])
        one.train.append(head^)
        one.test.append(test.copy())
        _explicit_folds(carrier, one)
        _carrier_fit(carrier, r, _tool(False, -1, False, 0, 1, MEMBER_F64, False), 0)
        var s = _scores(carrier, True, False)
        out.train[unit] = s.train_scores[0][0]
        out.test[unit] = s.test_scores[0][0]
        out.score_seconds[unit] = s.score_seconds[0]
        _carrier_notices(carrier, notices, categories)
    except error:
        _carrier_told(carrier, notices, categories)
        _free(carrier)
        _free(frozen)
        raise error^
    _free(carrier)
    _free(frozen)


def _progressive_val_score(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """streaming.progressive_val_score: one unfitted copy of the estimator takes the rows in their order, `batch_size` at a time, by partial_fit, and
    every batch behind the first is scored before it is learned. THE STEPS ARE AN INCREMENTAL CURVE'S (`_partial_of`, `_partial_step`,
    `_frozen_scores`): a size a batch, one fold, whose test rows are the next batch. A batch goes on from the one before it, so they follow one
    another. Fields scores (F64, one a batch behind the first) and score, their mean by the batches' rows."""
    var r = _Request(a, q)
    _one_scorer(r, String("progressive_val_score"))
    var batch = q[unsafe_offset=_I_BATCH]
    if batch < 1 or batch >= r.n:
        raise Error("ValueError: progressive_val_score: batch_size must be from 1 to " + String(r.n - 1)
                    + ", so that a row is left behind the first batch, got " + String(batch))
    var y_there_too = False
    var x_steps = _partial_x_there(r, y_there_too)
    r.host(not x_steps, not y_there_too)
    var with_partial = _partial_of(r)
    var entry = member_state_find(r.estimator)
    var frozen_index = schema_find(String("FrozenEstimator"))
    var x_whole = List[MemberLent]()
    var y_whole = List[MemberLent]()
    var x_there = 0
    var y_there = 0
    if r.x_lent:
        x_whole.append(MemberLent(entry[].plan.route, r.x, r.n, r.d))
        x_there = member_x_word(x_whole[0].slot.view())
    if x_there < 0 and r.y_lent:
        y_whole.append(MemberLent(entry[].plan.route, r.y, r.n, r.y_cols))
        y_there = member_x_word(y_whole[0].slot.view())
    r.x_slot = x_there
    r.y_slot = y_there
    r.slot_mode = entry[].plan.route.mode
    r.slot_vendor = entry[].plan.route.vendor
    var notices = List[String]()
    var categories = List[Int]()
    var order = List[Int64](capacity=r.n)
    for i in range(r.n):  # driver-loop: over the row numbers, once a call
        order.append(Int64(i))
    var batches = (r.n + batch - 1) // batch
    var curve = _Curve(batches - 1)
    var estimator = r.estimator
    var family = 0
    var state = member_state_clone(entry, family)
    try:
        var copied = member_state_find(state)
        for b in range(batches - 1):  # driver-loop: over the batches (each goes on from the one before it)
            _ = _partial_step(r, with_partial, state, order, b * batch, (b + 1) * batch, x_there, y_there)
            _step_told(copied, notices, categories)
            var learned = List[Int64](capacity=batch)
            learned.extend(Span(order)[b * batch : (b + 1) * batch])
            var next = List[Int64](capacity=batch)
            next.extend(Span(order)[(b + 1) * batch : min((b + 2) * batch, r.n)])
            try:
                _frozen_scores(r, state, frozen_index, learned, batch, next, SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("raise")), b, curve, notices,
                               categories)
            except error:
                r.estimator = estimator
                raise error^
            r.estimator = estimator
    except error:
        _free(state)
        raise Error(String(error) + refusal_notices(notices, categories))
    _free(state)
    _ = len(x_whole)  # every step gathered its rows from it through `x_there`
    _ = len(y_whole)
    var total = 0.0
    for b in range(batches - 1):  # small-loop(the batches' scores)
        total += curve.test[b] * Float64(min(batch, r.n - (b + 1) * batch))
    var fields = List[ResultArray]()
    fields.append(field_f64(String("score"), total / Float64(r.n - batch)))
    fields.append(_f64_field(String("scores"), curve.test, 0, batches - 1))
    return _mint(fields^, notices, categories)


def _learning_curve(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`msel_learning_curve` in its order: one scorer, the folds, n_max (the FIRST fold's train size), the sizes
    (their refusals and the duplicates' RuntimeWarning), the shuffled orders, the size-major units as the carrier's
    explicit folds, the scores (s x k blocks) and with return_times the units' seconds."""
    var r = _Request(a, q)
    _one_scorer(r, String("learning_curve"))
    # X AND y LENT ON THE DEVICE (lane w1090h), as cross_val_score's: the carrier's fit reads them in slots, and (lane
    # w1090i) stratified folds are drawn where y lies (`_base_folds`). AN INCREMENTAL CURVE: each step's rows of X, and
    # (lane w1108) of y, are gathered on the device for a kind whose partial_fit reads them there (`_partial_x_there`); for
    # any other each comes home, once and counted
    var incremental = q[unsafe_offset=12] != 0
    if incremental:
        var y_steps = False
        var x_steps = _partial_x_there(r, y_steps)
        r.host(not x_steps, not y_steps)
    var with_partial = _partial_of(r) if q[unsafe_offset=12] != 0 else _Partial()  # (refused first, as there)
    var shuffle = q[unsafe_offset=21] != 0
    var return_times = q[unsafe_offset=22] != 0
    var folds = _base_folds(r)
    var nf = len(folds.test)
    if nf == 0:
        raise Error("ValueError: cv must produce at least one fold")
    var n_max = len(folds.train[0])
    # Python's rule (scikit-learn `_translate_train_sizes`: the array's dtype kind): an int list is absolute sizes, a
    # float list fractions. The kind survives C (lane misc-a2, D-MSEL-1): an INTEGERS value is lent as its int64
    # words with flag int 2 (`aux_exact`): `[1]` is one row, `[1.0]` every row
    var asked = msel_requested_sizes(a[unsafe_offset=6], q[unsafe_offset=17], q[unsafe_offset=2] == 1)
    if len(asked.values) == 0:
        raise Error("ValueError: zero-size array to reduction operation minimum which has no identity")
    var requested = asked.values.copy()
    var got = msel_train_sizes_run(asked.fractions, requested, asked.counts, n_max)
    if got.status == MSEL_TRAIN_SIZES_FRACTIONS:
        raise Error("ValueError: train_sizes has been interpreted as fractions of the maximum number of training"
            + " samples and must be within (0, 1], but is within [" + schema_float_fixed(got.low, 6) + ", "
            + schema_float_fixed(got.high, 6) + "].")
    if got.status == MSEL_TRAIN_SIZES_ABSOLUTE:
        raise Error("ValueError: train_sizes has been interpreted as absolute numbers of training samples and"
            + " must be within (0, " + String(n_max) + "], but is within [" + String(got.low_count) + ", "
            + String(got.high_count) + "].")
    var sizes = got.sizes.copy()
    var notices = List[String]()
    var categories = List[Int]()
    if len(sizes) < len(requested):
        notices.append("Removed duplicate entries from 'train_sizes'. Number of ticks will be less than the size of"
            + " 'train_sizes': " + String(len(sizes)) + " instead of " + String(len(requested)) + ".")
        categories.append(2)  # RuntimeWarning
    # the orders: each fold's train rows, or (shuffle) the fold's rows taken by one draw per fold (the door's
    # permute stages, in fold order: core/msel_split_plan_run.mojo `msel_draw_rows`)
    var orders = List[List[Int64]]()
    if shuffle:
        var seed = _seed(q, SEED_NONE_SPLITTER)
        var rng = MselCounterRng(seed, UInt64(0))
        var draw_sizes = List[Int](capacity=nf)
        for fo in range(nf):  # small-loop(the folds' train sizes)
            draw_sizes.append(len(folds.train[fo]))
        var arena = MetricArenaOwner(0)
        var offsets = msel_draw_rows(meta_route_entries().split, rng, draw_sizes, arena)
        var base = arena.base()
        for fo in range(nf):  # driver-loop: over the folds (one gather of its train rows by its draw)
            var size = draw_sizes[fo]
            var perm = _I64P(unsafe_from_address=base + 4 * offsets[fo])
            var order = List[Int64](capacity=size)
            for i in range(size):  # driver-loop: over one fold's train rows (TAB[IDX[i]], the door's take_rows64)
                order.append(folds.train[fo][Int(perm[unsafe_offset=i])])
            orders.append(order^)
        _ = arena.base()  # the draws are read through its address above
    if q[unsafe_offset=12] != 0:  # exploit_incremental_learning
        if not shuffle:
            swap(orders, folds.train)
        try:
            var curve = _incremental_curve(r, with_partial, orders, folds.test, sizes, _error_score(q, f), notices, categories)
            return _curve_answer(sizes, nf, curve, return_times, notices, categories)
        except error:
            raise Error(String(error) + refusal_notices(notices, categories))
    # lane misc-a2: the pure step (core/msel_cv_units.mojo); unshuffled, the folds' own train rows are the orders,
    # read in place (audit-misc: they were copied into `orders` first)
    var unit_train = msel_size_major(sizes, orders) if shuffle else msel_size_major(sizes, folds.train)
    var cv_none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var handle = _carrier(r, cv_none, _error_score(q, f), True)
    var curve = _Curve(0)
    try:
        # unit si * nf + fo tests on fold fo's rows, read in place (audit-misc: no copy per size)
        _explicit_units(handle, unit_train, folds.test)
        _carrier_fit(handle, r, _tool(False, -1, False, 0, 1, MEMBER_F64, False), 0)
        var s = _scores(handle, True, False)
        swap(curve.train, s.train_scores[0])
        swap(curve.test, s.test_scores[0])
        swap(curve.fit_seconds, s.fit_seconds)
        swap(curve.score_seconds, s.score_seconds)
        _carrier_notices(handle, notices, categories)
    except error:
        raise _tool_refused(handle, error, notices, categories, len(notices))
    _free(handle)
    return _curve_answer(sizes, nf, curve, return_times, notices, categories)


def _curve_answer(sizes: List[Int], folds: Int, curve: _Curve, times: Bool, notices: List[String],
                  categories: List[Int]) raises -> Int:
    """learning_curve's RESULT."""
    var fields = List[ResultArray]()
    var size_words = List[Int64](capacity=len(sizes))
    for si in range(len(sizes)):  # small-loop(the sizes)
        size_words.append(Int64(sizes[si]))
    fields.append(_i64_field(String("train_sizes_abs"), size_words))
    fields.append(_f64_block(String("train_scores"), curve.train, len(sizes), folds))
    fields.append(_f64_block(String("test_scores"), curve.test, len(sizes), folds))
    if times:
        fields.append(_f64_block(String("fit_times"), curve.fit_seconds, len(sizes), folds))
        fields.append(_f64_block(String("score_times"), curve.score_seconds, len(sizes), folds))
    return _mint(fields^, notices, categories)


def _seed(q: _IntP, group: Int) raises -> UInt64:
    """`MselRng(random_state)`'s seed: the int as given (a negative one refused in its words), None what the caller's
    `group` of core/seed_none.mojo says: a new seed for learning_curve's shuffle, the fixed one for
    permutation_test_score."""
    if fn_given(q, 20):
        if fn_word_int(q, 19) < 0:
            raise Error("ValueError: random_state must be None or a non-negative native integer")
        return UInt64(fn_word_int(q, 19))
    # lane seeds: None is core/seed_none.mojo `seed_of_none` (the one meaning of a None seed; was its own
    # /dev/urandom read, a file open per call and a short read taken silently)
    return seed_of_none(group, String(""))


# ---------------------------------------------------------------- 5 permutation_test_score


def _group_order(r: _Request) raises -> MselGroupOrder:
    """`_GroupOrder(groups, n)` (bindings/msel_search_door.mojo :760-795): the codes (sorted-group order, the split
    member's encoder: `msel_fn_group_codes`), then their stable order (core/msel_group_order.mojo)."""
    var gc = msel_fn_group_codes(r.groups, r.groups_dtype, r.n)
    return msel_group_order(gc.codes, r.n)


def _y_free(spec: MselSplitSpec, seeded: Bool) -> Bool:
    """`_y_free(splitter)` (bindings/msel_search_door.mojo :644-659) over the splitter's spec: its split cannot read y
    and draws the same folds on every call."""
    var kind = spec.kind
    if (kind == MSEL_SPEC_LOGO or kind == MSEL_SPEC_LPGO or kind == MSEL_SPEC_TIME_SERIES or kind == MSEL_SPEC_LOO
            or kind == MSEL_SPEC_LPO or kind == MSEL_SPEC_PREDEFINED):
        return True
    if kind == MSEL_SPEC_KFOLD or kind == MSEL_SPEC_GROUP_KFOLD:
        return not spec.shuffle or seeded
    if kind == MSEL_SPEC_SHUFFLE or kind == MSEL_SPEC_GROUP_SHUFFLE:
        return seeded
    return False


def _splitter_draws(spec: MselSplitSpec) -> Bool:
    """Whether a split of `spec` draws from its seed (the door's `_splitter_draws`)."""
    var kind = spec.kind
    if (kind == MSEL_SPEC_KFOLD or kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_GROUP_KFOLD
            or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD):
        return spec.shuffle
    return (kind == MSEL_SPEC_SHUFFLE or kind == MSEL_SPEC_GROUP_SHUFFLE or kind == MSEL_SPEC_STRATIFIED_SHUFFLE
            or kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD)


def _seeded(handle: Int) raises -> Bool:
    """The splitter state's random_state is an int (its named values; None: not seeded)."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    for k in range(len(record.keys)):  # small-loop(the splitter's named values)
        if record.keys[k] == "random_state":
            return record.values[k].kind == SCHEMA_VALUE_INT
    return False


def _splitter_of(r: _Request, mut made: Int) raises -> Int:
    """`msel_cv_splitter(estimator, y, cv)`: a splitter handle as given; an int / None cv made into a KFold, or a
    StratifiedKFold for a classifier with discrete y (check_cv's rule; `msel_fn_mint_named`), its handle in
    `made` for the caller to free. (A classifier's y still lent on the device here was coded there as whole numbers by
    the base folds, `_folds_there`: discrete.)"""
    if r.cv >= MSEL_FN_HANDLE_FLOOR:
        return r.cv
    var k = 5 if r.cv == 0 else r.cv
    var stratify = r.classifier and r.y != 0 and (r.y_lent or msel_fn_all_whole(r.y, r.y_dtype, r.n))
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("n_splits"))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(k), String("")))
    made = msel_fn_mint_named(String("StratifiedKFold") if stratify else String("KFold"), keys, values)
    return made


def _permutation_test_score(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`msel_permutation_test_score`: the base target's search and every permutation's search as ONE carrier fit with
    THE TARGETS descriptor (error_score nan, as scikit-learn's), the folds of the base target explicit."""
    var r = _Request(a, q)
    if r.y == 0:
        raise Error("TypeError: permutation_test_score() missing 1 required positional argument: 'y'")
    var count = max(q[unsafe_offset=18], 0)
    var folds = _base_folds(r)
    var nan = nan_f64()
    var words = List[Int](length=MSEL_TARGETS_WORDS, fill=0)
    var means = List[Float64](length=max(count, 1), fill=0.0)
    var seeds = List[Int]()
    var spec = MselSplitSpec()
    var route = meta_route_entries().split
    var order = MselGroupOrder()
    var made = 0
    if count > 0:
        var seed = _seed(q, SEED_NONE_SAMPLER)  # (lane w1460: None was a new seed a call)
        if r.groups != 0:
            order = _group_order(r)
        try:
            var splitter = _splitter_of(r, made)
            var sspec = split_spec_of_handle(splitter)
            if not _y_free(sspec, _seeded(splitter)):
                spec = sspec.copy()
                words[MSEL_TARGETS_SPEC] = Int(Pointer(to=spec))
                if _splitter_draws(spec) and not _seeded(splitter):
                    seeds = List[Int](length=count, fill=0)
                    for t in range(count):  # driver-loop: over the permutations (one seed word each)
                        seeds[t] = msel_mix_seed(spec.seed.value, t)
                    words[MSEL_TARGETS_SEEDS] = Int(seeds.unsafe_ptr())
        finally:
            _free(made)
        words[MSEL_TARGETS_COUNT] = count
        words[MSEL_TARGETS_N] = r.n
        words[MSEL_TARGETS_SEED] = Int(seed)
        words[MSEL_TARGETS_ROUTE] = Int(Pointer(to=route))
        words[MSEL_TARGETS_MEANS] = Int(means.unsafe_ptr())
        if r.groups != 0:
            words[MSEL_TARGETS_GROUPS] = order.m
            words[MSEL_TARGETS_GROUP_KEY] = Int(order.codes.unsafe_ptr())
            words[MSEL_TARGETS_GROUP_ORDER] = Int(order.order.unsafe_ptr())
            words[MSEL_TARGETS_GROUP_OFFSETS] = Int(order.offsets.unsafe_ptr())
            words[MSEL_TARGETS_GROUP_INVERSE] = Int(order.inverse.unsafe_ptr())
    elif r.groups != 0:
        _ = msel_fn_group_codes(r.groups, r.groups_dtype, r.n)  # the admission alone (the door's, with no permutation)
    var cv_none = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var handle = _carrier(r, cv_none, SchemaValue(SCHEMA_VALUE_FLOAT, nan, String("")), False)
    var fields = List[ResultArray]()
    var notices = List[String]()
    var categories = List[Int]()
    try:
        _explicit_folds(handle, folds)
        # a RandomStream given as the estimator's seed: the carrier's admission draws one seed per fit of the base
        # target's run and of every permutation's (core/seed_stream.mojo EVERY FIT DRAWS); one store for every call
        member_state_find(handle)[].record.seed_runs = max(count, 0) + 1
        _carrier_fit(handle, r, List[Float64](), Int(words.unsafe_ptr()) if count > 0 else 0)
        var s = _scores(handle, False, False)
        var one = List[List[Float64]]()
        one.append(s.test_scores[0].copy())
        var score = msel_row_means(one)[0]
        if count > 0:
            # (read, not handed over: the targets' own warnings are the carrier's, `_carrier_notices` below)
            var failure = meta_state_search_target_failure(member_state_find(handle)[].state)
            if failure.byte_length() > 0:
                raise Error(failure)
        var perm = List[Float64](capacity=count)
        for t in range(count):  # driver-loop: over the permutations (their means, read back once)
            perm.append(means[t])
        fields.append(field_f64(String("score"), score))
        fields.append(_f64_field(String("permutation_scores"), perm, 0, count))
        fields.append(field_f64(String("pvalue"), msel_pvalue(perm, score, q[unsafe_offset=18])))
        _carrier_notices(handle, notices, categories)  # the base's, then each permuted target's
    except error:
        raise _tool_refused(handle, error, notices, categories)
    _free(handle)
    # keep-alive: the RUN read these through the descriptor's addresses
    _ = len(words)
    _ = len(seeds)
    _ = len(means)
    _ = spec.kind
    _ = route.ranges
    _ = len(order.codes)
    _ = len(order.order)
    _ = len(order.offsets)
    _ = len(order.inverse)
    return _mint(fields^, notices, categories)


def msel_carrier_fit_words(error: String) -> String:
    """A ONE-UNIT carrier's fit failure under a numeric error_score (audit doors-meta, doors-audit-ADDITIONS.md P2:
    the parallel cross_val_score's `_cv_scored`): the search raises scikit-learn's "All the 1 fits failed" words
    around the fit's own (core/msel_search_run.mojo `msel_all_fits_failed_words`); the fit's own words are what the
    caller's fold rule reports, so the head that function writes for one failure is taken off (the same function
    makes it: no second copy of the words). Any other error (an admission's, raised before the fit) is kept."""
    var none: List[String] = [String("")]
    var head = msel_all_fits_failed_words(1, none)
    if error.startswith(head) and error.byte_length() > head.byte_length():
        return String(error[byte=head.byte_length():])
    return error.copy()


def msel_carrier_score_failed(handle: Int) raises -> String:
    """The words of a ONE-UNIT carrier's failed score under a numeric error_score (the search kept them,
    `meta_state_search_failures_read`), empty when its score did not fail (audit doors-meta: the parallel
    cross_val_score tells a failed score from a failed fit, as scikit-learn and the deleted door
    e8b04101e1^ bindings/parallel_cv_native_door.mojo:548-549 did). Once per fold."""
    var fit_failed = List[String]()
    var score_failed = List[String]()
    meta_state_search_failures_read(member_state_find(handle)[].state, fit_failed, score_failed)
    if len(score_failed) > 0:
        return score_failed[0].copy()
    return String("")


# ---------------------------------------------------------------- the entry


# ---------------------------------------------------------------- cross_val_score over `devices` (lane w520-d2)
# NO_DUPLICATES P3 (Andrew, 2026-12-20: "things that can should be parameters should be parameters"): the function
# parallel_model_selection.cross_val_score was this tool with the folds' fits spread over explicit devices. Its driver
# (the deleted parallel/parallel_fn_entry.mojo `_cross_val_score`, `_cv_scored`, `_cv_devices`, `_gather_rows`,
# recoverable at the lane's base commit) moved here, body for body, reading this tool's own request words; `devices`
# is a parameter of cross_val_score. Every fold f on device f mod D, one fold at a time per device, the devices together
# (parallel/parallel_drive.mojo `par_dispatch`); each fold a FRESH clone of the estimator fitted on its train rows and
# scored by the estimator's own score (scoring=None), or by this tool's own FOLD SCORING (a scorer: its carrier over
# that one fold). The folds are this tool's fold source (`_base_folds`), the scores float64 in fold order, the
# error_score rule this tool's: the one-device answer.


def _cv_devices(a: _IntP, q: _IntP) raises -> List[Int]:
    """The devices in the CV route's own words (a CPU library never asks: `_cross_val_score`)."""
    var count = q[unsafe_offset=_I_DEVICES]
    var devices = List[Int](capacity=max(count, 1))
    if a[unsafe_offset=_A_DEVICES] == 0 or count <= 0:
        raise Error("ValueError: devices must not be empty")
    var src = _F64P(unsafe_from_address=a[unsafe_offset=_A_DEVICES])
    # a repeat is admitted on the thread of the verify's multi-driver check (core/device_plan.mojo THE MULTI-DRIVER
    # CHECK'S LOGICAL RANKS); one read per call
    var logical = count > 1 and device_plan_logical() > 0
    for i in range(count):  # small-loop(explicit worker indices, before any fit)
        var w = src[unsafe_offset=i]
        if w != w or w < 0.0 or w != Float64(Int(w)):
            raise Error("ValueError: devices must contain distinct nonnegative integers")
        var index = Int(w)
        for j in range(0 if logical else len(devices)):  # small-loop(earlier worker indices)
            if devices[j] == index:
                raise Error("ValueError: devices must not repeat a worker index")
        devices.append(index)
    # (0,), or device 0 once per rank on the thread of the verify's multi-driver check
    if par_vendor_name() == "metal" and not plan_one_gpu_admits(devices):
        raise Error("NotImplementedError: Metal cross-validation supports devices=(0,) only")
    return devices^


def _gather_rows(src: Int, rows: List[Int64], width: Int, item: Int) -> List[UInt8]:
    """The listed rows of a row-major block (`width` elements of `item` bytes each): one row copy per row, the fold's
    gather."""
    var out = List[UInt8](length=max(len(rows) * width * item, 1), fill=UInt8(0))
    var dst = Int(out.unsafe_ptr())
    var row_bytes = width * item
    var count = len(rows)
    var rows_at = Int(rows.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(count, count * width), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _part(t: Int) {imm src, imm dst, imm rows_at, imm row_bytes, imm count, imm chunk}:
        var picks = _I64P(unsafe_from_address=rows_at)
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # native input marshaling: one host task's rows
            unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + i * row_bytes),
                          src=_U8P(unsafe_from_address=src + Int(picks[unsafe_offset=i]) * row_bytes), count=row_bytes)

    host_parallelize(_part, tasks)
    return out^


def _fold_seeds(r: _Request, folds: MselSides) raises -> List[SeedFitWords]:
    """THE SEED OF EVERY FIT over several devices (core/seed_fit_words.mojo THE RULE): every fold's seed, dealt here in
    fold order on the calling thread, before a device starts, by the one-device call's own admission (its carrier over
    all the folds, which draws one seed per stream for each fold; nothing is fitted), so a seed is a function of the
    fold's place and of the fits below it, never of the device the fold runs on. Empty when no fold draws (a Bagging
    seeds its members itself). A refusal of the admission is raised, as on one device: folds fitted after one would run
    on the seeds their plans hold, the same for every fold (lane w859: it was dropped, and an inner search whose splitter
    reads the groups was always refused here, for the groups were not given). Once per call of an estimator given a
    stream: one admission."""
    var seeds = List[SeedFitWords]()
    var keys = List[String]()
    var values = List[SchemaValue]()
    var groups = _groups_numbers(r)
    if len(groups) > 0:
        keys.append(String("groups"))  # (as `_carrier_fit_sized` gives them)
        values.append(SchemaValue(groups^))
    var carrier = _carrier(r, SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")),
                           SchemaValue(SCHEMA_VALUE_FLOAT, nan_f64(), String("")), False)
    try:
        _explicit_folds(carrier, folds)
        var entry = member_state_find(carrier)
        var y_view = MemberMatrix(r.y, r.n, r.y_cols, r.y_dtype) if r.y != 0 else MemberMatrix()
        var admitted = meta_admit_renew(entry, y_view, MEMBER_CLASSES_LABELS if r.classifier and r.y != 0 else 0, r.n,
                                        r.d, keys, values)
        seeds = meta_state_search_seeds(entry[].state)
        _ = len(admitted.codes)
    except error:
        _free(carrier)
        raise error^
    _free(carrier)
    return seeds^


def _cv_scored_devices(mut r: _Request, mut folds: MselSides, devices: List[Int], scores_at: Int, failed_at: Int,
                       score_failed_at: Int, streams: Bool, texts_at: Int, kinds_at: Int) raises:
    """cross_val_score over the devices WITH A SCORER (or with what the plain route gathers none of: a y of several columns,
    fit weights, a precomputed matrix, whose fold is its rows at its train rows' columns): every fold f on device f mod
    D, one fold at a time per device, the devices together, each fold scored by this tool's own FOLD SCORING: its CARRIER over the one candidate with
    the estimator and the scorer, that ONE fold as its explicit folds, fitted and read back, freed. The carrier runs
    under a numeric error_score and tells a failed fit from a failed score, so the caller's error_score rule decides as
    for scoring=None. Writes `scores_at[f]`, `failed_at[f]` (a failed fit's words) or `score_failed_at[f]`, and the fold's
    warnings, `texts_at[f]` with their categories `kinds_at[f]` (a List each; a failed score's is the caller's to word)."""
    var k = len(folds.test)
    var n_dev = len(devices)
    var r_at = Int(MutPointer(to=r))
    var folds_at = Int(MutPointer(to=folds))
    var devices_at = Int(devices.unsafe_ptr())
    # THE SEED OF EVERY FIT: with `streams` (an estimator given a RandomStream) fold f's one fit takes `seeds[f]`, dealt
    # here before a device starts (`_fold_seeds`); no carrier of a fold draws. One compare a fold otherwise
    var seeds = _fold_seeds(r, folds) if streams else List[SeedFitWords]()
    var seeds_at = Int(seeds.unsafe_ptr())
    var seeded_folds = len(seeds)

    def _unit(dev: Int) {imm r_at, imm folds_at, imm devices_at, imm scores_at, imm failed_at, imm score_failed_at,
                         imm k, imm n_dev, imm seeds_at, imm seeded_folds, imm streams, imm texts_at, imm kinds_at}:
        if dev >= k:
            return
        ref req = MutPointer[_Request, MutUntrackedOrigin](unsafe_from_address=r_at)[]
        ref fs = MutPointer[MselSides, MutUntrackedOrigin](unsafe_from_address=folds_at)[]
        try:
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=dev])
        except error:
            for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds (each fails alike)
                (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=failed_at).unsafe_offset(fold))[] = String(error)
            return
        for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds, one after another
            var carrier = 0
            try:
                carrier = _carrier(req, SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")),
                                   SchemaValue(SCHEMA_VALUE_FLOAT, nan_f64(), String("")), False)
                var seed = Optional[SeedFitWords]()
                if streams:
                    member_state_find(carrier)[].record.seed_runs = 0
                    if fold < seeded_folds:
                        seed = MutPointer[SeedFitWords, MutUntrackedOrigin](unsafe_from_address=seeds_at)[unsafe_offset=fold].copy()
                var one = MselSides()
                one.train.append(fs.train[fold].copy())
                one.test.append(fs.test[fold].copy())
                _explicit_folds(carrier, one)
                var fitted = True
                try:
                    _carrier_fit(carrier, req, List[Float64](), 0, seed)
                except fit_error:
                    fitted = False
                    (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=failed_at).unsafe_offset(fold))[] = (
                        msel_carrier_fit_words(String(fit_error)))
                ref texts = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=texts_at)[unsafe_offset=fold]
                ref kinds = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=kinds_at)[unsafe_offset=fold]
                var carried = member_state_find(carrier)
                _member_told(carried[].plan, carried[].state, carried[].record, texts, kinds, scores=False)
                if fitted:
                    var lost = msel_carrier_score_failed(carrier)
                    if lost.byte_length() > 0:
                        (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=score_failed_at).unsafe_offset(fold))[] = lost^
                    else:
                        var s = _scores(carrier, False, False)
                        (_F64P(unsafe_from_address=scores_at).unsafe_offset(fold))[] = s.test_scores[0][0]
            except error:
                (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=failed_at).unsafe_offset(fold))[] = String(error)
            _free(carrier)
        try:
            par_unit_exit()
        except:
            pass

    par_dispatch(_unit, n_dev)
    _ = r.n  # read through r_at by the units: alive past the dispatch
    _ = len(seeds)
    _ = len(devices)


def _cross_val_score_devices(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """cross_val_score with `devices` (the section's note): the devices, the folds of this tool's fold source, every
    fold a fresh clone fitted on its train rows and scored on its test rows (or the scorer's fold scoring), fold f on
    device f mod D; a failed fit or score raised (error_score='raise': the first in fold order) or scored as
    error_score with scikit-learn's warning; when every fit fails, its ValueError. Float64 scores in fold order."""
    var devices = _cv_devices(a, q)
    var handle = q[unsafe_offset=5]
    if handle == 0:
        raise Error("TypeError: estimator must be a Mojolearn estimator (a state handle of this library)")
    var entry = member_state_find(handle)
    if len(entry[].record.devices) > 0:
        # lane w520-d2a (item 2: two plans conflict, refused in words that say which to set): this call spreads the
        # FOLDS over its devices, one fold per device, and the estimator (or an estimator nested in it) names devices
        # that would spread each fold's fit too; one thread holds one device plan (core/device_plan.mojo)
        raise Error("ValueError: cross_val_score(devices=...) spreads the folds over the devices, one fold per device, "
            + "and " + entry[].record.name + " also names devices; set devices on cross_val_score to run the folds "
            + "side by side, or on the estimator (devices=None here) to spread each fold's fit")
    par_named_admit(entry, "cross_val_score")
    var r = _score_request(a, q)
    r.host()  # (lane w1090h: the folds over several devices are gathered from host rows; a lent X or y comes home once)
    var folds = _base_folds(r)  # (with the tool's own rule of groups, as on one device)
    ref record = entry[].record
    # what only a fold's carrier serves (`_cv_scored_devices`)
    var by_carrier = (q[unsafe_offset=7] != 0 or q[unsafe_offset=8] > 0 or r.y_cols > 1 or r.fit.weighed()
                      or len(r.fit.groups) > 0 or (r.x_dtype & SPARSE_LAYOUT_BIT) != 0
                      or meta_pairwise(record.name, entry[].family, entry[].plan.kind, record.keys, record.values))
    var which = fn_word_int(q, 23)
    var raise_errors = which == 1
    var error_score = f[unsafe_offset=0] if which == 0 else nan_f64()
    var k = len(folds.test)
    var n_dev = len(devices)
    var scores = List[Float64](length=max(k, 1), fill=0.0)
    var fit_failed = List[String](length=max(k, 1), fill=String(""))
    var score_failed = List[String](length=max(k, 1), fill=String(""))
    var scores_at = Int(scores.unsafe_ptr())
    var fit_at = Int(fit_failed.unsafe_ptr())
    var score_at = Int(score_failed.unsafe_ptr())
    var fold_texts = List[List[String]](length=max(k, 1), fill=List[String]())  # each fold's fit's warnings
    var fold_kinds = List[List[Int]](length=max(k, 1), fill=List[Int]())
    var texts_at = Int(fold_texts.unsafe_ptr())
    var kinds_at = Int(fold_kinds.unsafe_ptr())
    var folds_at = Int(MutPointer(to=folds))
    var devices_at = Int(devices.unsafe_ptr())
    var entry_at = Int(entry)
    # (the request's, never its raw words: a lent X or y was brought home above and its words name device memory)
    var x = r.x
    var y = r.y
    var d = r.d
    var y_dtype = r.y_dtype
    var y_item = member_dtype_bytes(y_dtype)
    var classifier = entry[].record.role == SCHEMA_ESTIMATOR_CLASSIFIER
    # THE SEED OF EVERY FIT (core/seed_fit_words.mojo THE RULE): the folds of an estimator given a RandomStream run
    # through their carriers, as on one device, whatever the scoring: a copy made from settings holds no stream, and the
    # fits inside a fold (a meta-estimator's, a search's) take seeds of their own only from the fold's
    var streams = entry[].record.seeds != 0

    def _unit(dev: Int) {imm scores_at, imm fit_at, imm score_at, imm folds_at, imm devices_at, imm entry_at,
                         imm n_dev, imm k, imm x, imm y, imm d, imm y_dtype, imm y_item, imm classifier, imm texts_at,
                         imm kinds_at}:
        var fs = MutPointer[MselSides, MutUntrackedOrigin](unsafe_from_address=folds_at)
        var src = MemberStatePtr(unsafe_from_address=entry_at)
        try:
            if dev >= k:
                return
            par_unit_enter(_IntP(unsafe_from_address=devices_at)[unsafe_offset=dev])
        except error:
            for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds (each fails alike)
                (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=fit_at).unsafe_offset(fold))[] = String(error)
            return
        for fold in range(dev, k, n_dev):  # driver-loop: over this device's folds, one after another
            try:
                var twin = par_twin_unfitted(src)
                try:
                    var train = _gather_rows(x, fs[].train[fold], d, 4)
                    var train_y = _gather_rows(y, fs[].train[fold], 1, y_item)
                    var n_train = len(fs[].train[fold])
                    var call = MemberCall(twin.plan.route, twin.state)
                    call.x = MemberMatrix(Int(train.unsafe_ptr()), n_train, d, MEMBER_F32)
                    call.y = MemberMatrix(Int(train_y.unsafe_ptr()), n_train, 1, y_dtype)
                    call.classes = MEMBER_CLASSES_LABELS if classifier else 0
                    call.flags = 0
                    var kept = MemberFitKept()
                    try:
                        member_host_fit(twin.plan, twin.record, call, List[String](), List[SchemaValue](), kept)
                        twin.record.keep_fit(kept)
                        twin.record.fitted = True
                    except fit_error:
                        (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=fit_at).unsafe_offset(fold))[] = String(fit_error)
                    _ = len(train)
                    _ = len(train_y)
                    ref texts = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=texts_at)[unsafe_offset=fold]
                    ref kinds = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=kinds_at)[unsafe_offset=fold]
                    _member_told(twin.plan, twin.state, twin.record, texts, kinds)
                    if (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=fit_at).unsafe_offset(fold))[].byte_length() == 0:
                        var test = _gather_rows(x, fs[].test[fold], d, 4)
                        var test_y = _gather_rows(y, fs[].test[fold], 1, y_item)
                        var n_test = len(fs[].test[fold])
                        var ask = MemberCall(twin.plan.route, twin.state)
                        ask.x = MemberMatrix(Int(test.unsafe_ptr()), n_test, d, MEMBER_F32)
                        ask.y = MemberMatrix(Int(test_y.unsafe_ptr()), n_test, 1, y_dtype)
                        ask.flags = 0
                        try:
                            member_host_apply(twin.plan, twin.record, MEMBER_OP_SCORE, ask)
                            (_F64P(unsafe_from_address=scores_at).unsafe_offset(fold))[] = ask.value
                        except score_error:
                            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=score_at).unsafe_offset(fold))[] = (
                                String(score_error))
                        _ = len(test)
                        _ = len(test_y)
                finally:
                    par_twin_free(twin)
            except error:
                (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=fit_at).unsafe_offset(fold))[] = String(error)
        try:
            par_unit_exit()
        except:
            pass

    if by_carrier or streams:
        _cv_scored_devices(r, folds, devices, Int(scores.unsafe_ptr()), Int(fit_failed.unsafe_ptr()),
                           Int(score_failed.unsafe_ptr()), streams, texts_at, kinds_at)
    else:
        par_dispatch(_unit, n_dev)
    _ = len(r.x_home)  # (a lent X's and y's words, read by the units through `x` and `y`)
    _ = len(r.y_home)
    _ = len(devices)
    _ = len(folds.test)
    var notices = List[String]()
    var categories = List[Int]()
    var failed = List[String]()
    for fold in range(k):  # driver-loop: over the folds' outcomes, in fold order
        notices.extend(fold_texts[fold].copy())
        categories.extend(fold_kinds[fold].copy())
        if fit_failed[fold].byte_length() > 0:
            if raise_errors:
                raise Error(fit_failed[fold] + refusal_notices(notices, categories))
            failed.append(fit_failed[fold].copy())
            scores[fold] = error_score
        elif score_failed[fold].byte_length() > 0:
            if raise_errors:
                raise Error(score_failed[fold] + refusal_notices(notices, categories))
            scores[fold] = error_score
            notices.append(msel_score_failed_words(String(error_score), score_failed[fold]))
            categories.append(1)
    if len(failed) > 0:
        if len(failed) == k:
            raise Error(msel_all_fits_failed_words(k, failed) + refusal_notices(notices, categories))
        # scikit-learn's FitFailedWarning: its own category 8 (core/member_notice_text.mojo
        # MEMBER_NOTICE_CATEGORY_FIT_FAILED)
        notices.append(msel_some_fits_failed_words(k, failed, String(error_score)))
        categories.append(8)
    var fields = List[ResultArray]()
    fields.append(_f64_field(String("scores"), scores, 0, k))
    return _mint(fields^, notices, categories)


def _clone(q: _IntP) raises -> Int:
    """`clone(estimator, *, safe=True)` (scikit-learn's sklearn.base.clone; lane w818): a new unfitted state with the
    parameters of the one at int 5, by the body of the C library's own clone call (core/member_state_ops.mojo
    `member_state_clone`). The RESULT's int64 fields `estimator` (the new handle, the caller's to free) and
    `estimator_family`, one row, as cross_validate answers its fold estimators."""
    if q[unsafe_offset=5] == 0:
        raise Error("TypeError: clone(): estimator is a Mojolearn estimator (a state handle of this library)")
    var family = 0
    var made = member_state_clone(member_state_find(q[unsafe_offset=5]), family)
    var fields = List[ResultArray]()
    fields.append(_i64_field(String("estimator"), [Int64(made)]))
    fields.append(_i64_field(String("estimator_family"), [Int64(family)]))
    return result_mint(-1, fields^)


def msel_cv_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The cross-validation tools' entry (module note)."""
    try:
        if (na != MSEL_CV_ADDRESSES or np != MSEL_CV_INTS or nf != MSEL_CV_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: cross-validation tools entry: the request layout differs")
        if operation < 0 or operation >= MSEL_CV_OPERATION_COUNT:
            raise Error("RuntimeError: unknown cross-validation tool " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var word = 0
        if operation == MSEL_CV_SCORE:
            word = _cross_val_score(a, q, f)
        elif operation == MSEL_CV_VALIDATE:
            word = _cross_validate(a, q, f)
        elif operation == MSEL_CV_PREDICT:
            word = _cross_val_predict(a, q, f)
        elif operation == MSEL_CV_VALIDATION:
            word = _validation_curve(a, q, f)
        elif operation == MSEL_CV_LEARNING:
            word = _learning_curve(a, q, f)
        elif operation == MSEL_CV_PROGRESSIVE:
            word = _progressive_val_score(a, q, f)  # lane w1368
        elif operation == MSEL_CV_PERMUTATION_IMPORTANCE:
            word = inspection_permutation_importance(a, q, f)  # lane w550-a7
        elif operation == MSEL_CV_PARTIAL_DEPENDENCE:
            word = inspection_partial_dependence(a, q, f)  # lane w550-a7
        elif operation == MSEL_CV_CLONE:
            word = _clone(q)  # lane w818
        elif operation == MSEL_CV_EXPORT_TEXT:
            word = tree_export_text(a, q)  # lane w818
        elif operation == MSEL_CV_EXPORT_GRAPHVIZ:
            word = tree_export_graphviz(a, q)  # lane w818
        else:
            word = _permutation_test_score(a, q, f)
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
