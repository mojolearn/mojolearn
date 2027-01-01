# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPROCESSING FUNCTIONS' TYPED ENTRY (lane P3-F2a FN-STATS, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
4.4 "a RUN the door sequences", row F2a of 7.1): the work the preprocessing doors do between their UNPACK and PACK
for the eight public preprocessing functions, moved into core, Python-free. The generic C function call reaches it
through the route row of metricsfn/function_rows_prep_fn.mojo. ONE BODY: every program, member, encoder and check below is the
doors' own core code (x_prep/select_member.mojo, core/labels_prepare.mojo, x_prep/prep_select_run.mojo,
x_prep/prep_rankdata_run.mojo, x_prep/prep_markers_run.mojo), called, never copied; the Python pass switches the doors
to this entry and deletes their sequences.

  PREP_FN_F_CLASSIF (0) / PREP_FN_CHI2 (1) / PREP_FN_F_REGRESSION (2) / PREP_FN_R_REGRESSION (3)
      bindings/prep_encode_native_door.mojo `prep_encode_scores_call`: SelectKBest's scoring program on THIS
      LIBRARY'S Select member (x_prep/select_member.mojo, SELECT_SCORES_IN_ARENA | SELECT_PROGRAM_GIVEN, every column
      kept), the labels encoded by THE one encoder (core/labels_prepare.mojo `labels_prepare_targets`, the door's
      `classical_encode_words`: no continuous-label refusal, a NaN label refused in its words)
  PREP_FN_MI_CLASSIF (4) / PREP_FN_MI_REGRESSION (5)
      bindings/prep_mutual_info_native_door.mojo `prep_mutual_info_call`: the Select member's mutual-information
      program (x_prep/select_member.mojo `_fit_kbest_mi` / `_fit_mi_discrete`), its words in the door's order
  PREP_FN_RANKDATA (6)
      bindings/prep_rankdata_native_door.mojo `prep_rankdata_call`: ONE x_prep program (x_prep/prep_rankdata_run.mojo
      `rankdata_stages`) on this library's x_prep transport (x_prep/fn_prog_run.mojo)
  PREP_FN_RANK_GENES_GROUPS (7)
      bindings/prep_markers_native_door.mojo `prep_rank_genes_call` (dense X; method 'wilcoxon', 't-test',
      't-test_overestim_var'): ONE x_prep program (x_prep/prep_markers_run.mojo `marker_stage`, moved out of
      bindings/ by this lane, Q11), the float64 p-values (`marker_pvalues`), the row selection
      (`marker_compact_rows`); the result dict is a RESULT the entry mints (SHARED NEED S10)
  PREP_FN_SCALE (8) .. PREP_FN_QUANTILE_TRANSFORM (15) (lane w520-s5, 2026-12-20)
      scikit-learn's function forms scale, minmax_scale, maxabs_scale, robust_scale, normalize, binarize,
      power_transform, quantile_transform: their class (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler,
      Normalizer, Binarizer, PowerTransformer, QuantileTransformer) made by name and fitted with fit_transform into the
      caller's dst (`_form`): one body, the class's; bits are the class's fit_transform bits. Along the other axis
      (scikit-learn's `axis`) the same body runs on the transpose, made and undone where X lies (`_form_turned`,
      `_normalize_lines`)
  PREP_FN_LABEL_BINARIZE (16), PREP_FN_ADD_DUMMY_FEATURE (17) (lane w520-s5a, 2026-12-20)
      label_binarize: LabelBinarizer's label_binarize_unit over codes in the caller's class order (`_label_binarize`);
      add_dummy_feature: a constant column and the row concat (`_add_dummy_feature`); each mints its RESULT

The Select member and the x_prep transport are this library's (core/member_route_rows_fam2f.mojo `fam2f_route`: the
route the Python door's `prep_function_route` derives for the same column), so the same programs run on the same
column as under Python: bits unchanged.

THE REQUEST (all words borrowed until return):
  addresses (PREP_FN_ADDRESSES):
    0 X (float32 n x d, row-major; rank_genes_groups: or the C library's CSR descriptor, ints 12 carrying
      MEMBER_LAYOUT_SPARSE: core/member_csr_input.mojo) / rankdata's `a` (float32 rows x cols)
    1 y / groupby: labels (float32, float64, int32 or int64 numbers, or TEXT: m NUL-ended UTF-8 values, as given:
      their dtype in ints 3) or a float32 target
    2 out 0: the scores (f_statistic, chi2, correlation, mi: float32 d)
    3 out 1: the p-values (float32 d)
    4 mutual_info's discrete_features given as column indices (float64 values, their count in ints 9; 0: none)
    5 rank_genes_groups' `groups` labels given as numbers (float64 values, or their exact int64 words when ints 17
      is 1; their count in ints 11; 0: not given as numbers)
    6 rank_genes_groups' `reference` given as TEXT (its UTF-8 bytes, length in ints 15; 0: a number)
    7 rank_genes_groups' `groups` given as TEXT ('all', or the labels joined by "\x1f"; length in ints 16)
  ints (PREP_FN_INTS):
    0 1 X's rows and columns (a: rows, cols; a vector n, 1), 2 y's rows, 3 y's MEMBER dtype code, 4 a's rank,
    5 center / rankdata method (PREP_FN_RD_*) / rank_genes_groups method (PREP_FN_RG_*),
    6 force_finite / rankdata nan_policy (PREP_FN_NP_*) / corr_method (0 benjamini-hochberg, 1 bonferroni),
    7 n_neighbors / rankdata axis (None: ints 8 is 0) / n_genes (None: 0, its flag ints 4),
    8 random_state (int(); None 0) / rankby_abs / rankdata axis' none flag (nonzero: given), 9 discrete_features' index count / pts, 10 tie_correct,
    11 groups' label count, 12 X's dtype word (every operation; AN ARRAY LENT ON THE DEVICE below) / rankdata a's dtype as
    the caller gave it,
    13 reference's exact integer (when ints 14 is 1), 14 reference given as an integer, 15 16 the TEXT lengths of
    addresses 6 and 7, 17 groups' words are int64,
    18 a TEXT label array's byte count (its second symbol), 19 rank_genes_groups' LogisticRegression state handle
    (method='logreg': Scanpy's **kwds as that estimator's construction; 0: none, a default LogisticRegression)
  floats (PREP_FN_FLOATS): 0 discrete_features as a bool (1.0: every column discrete; 'auto' and False 0.0) /
    rank_genes_groups' reference label as a float (NaN: 'rest'), 1 reserved
THE RESULT: rankdata a RESULT handle (field "ranks", SciPy's dtype since lane w656 / audit w656a: float32 for a float32
a, else float64, in Python's shape: (n,) for a vector
or axis=None, else a's (rows, cols); audit-p3-f2a: the lane wrote a rows x cols dst, a vector as n x 1);
rank_genes_groups a RESULT handle (fields "groups", "names", "scores", "pvals", "pvals_adj", "logfoldchanges", and
with pts "pts", "pts_groups", "pts_rest"; "groups" / "pts_groups" in the labels' own form: int64, float64 or TEXT),
every other function 0.

TEXT LABELS AND EXACT INTEGERS (audit-p3-f2a, 2026-12-06: the lane refused text labels and matched integer group
labels as float64): a TEXT y / groupby is encoded by core/member_labels.mojo `member_labels_encode_text` (the Python
door's str encoder, code-point order); `reference` and `groups` given as TEXT are matched byte for byte against the
text classes; given as integers they are matched exactly (int64 words) against integer classes, and Python's
int == float rule against float classes (an integral float equal to the integer).

A CSR X (rank_genes_groups, as the Python door's `_SpX`): admitted by `member_csr_admit` (the C form of
docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1: int32 / int64 offsets, one-based, float64 data converted once), its
structure checked once (core/csr_structure_check.mojo, the door's `csr_structure_code` words), its offsets narrowed
to the program's int32 words over the host's cores; the same `marker_stage` program on the CSR owners.

AN ARRAY LENT ON THE DEVICE (lane w925; the schema's "device_read": X's dtype word is ints 12 in every operation, a
float32 y's ints 3, or the values' word of a CSR descriptor) is read there and the float32 / int32 answers are device
fields, by the SAME programs: the Select member's scoring program and the transformers' fit programs are built as they are
for host arrays and run with X's owner a slot of the resident store (x_prep/fn_prog_lent.mojo, `_run_there`,
`_programs_there`); StandardScaler and MinMaxScaler read and write hand-off slots themselves (`_scaler_there`). An output the
caller gave memory for (its address is not 0) is written there. Read on the host in every call: labels (encoded and sorted
there), label_binarize's classes, every parameter. rank_genes_groups answers host fields: its p-values are float64
numbers the host works out from the scores.

CARE: once per call: the encoder's pass (the door's), one scoring program and one member FIT (the door's), one
program run, the PACK copies of the doors (a field per output). Nothing per row here but those, each split over the
host's workers inside its core body. A call over host arrays pays one bit test per array for the lent form. State: none
(the member state is made and freed in the call, as the door's).
"""
from std.memory import bitcast, unsafe_memcpy
from std.math import isnan
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray, result_mint
from x_prep.host_zero_arena import HostZeroArena
from core.host_parallel import host_parallelize, host_widen_index_i64
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_labels import member_labels_encode_text, MEMBER_LABELS_ANY_NUMBER, MEMBER_LABELS_TEXT
from x_prep.lent_labels import lent_class_order, lent_label_codes
from core.member_csr_input import MemberCsr, member_csr_admit, member_csr_offsets_check, MEMBER_LAYOUT_SPARSE
from core.csr_structure_check import csr_structure_code_of, csr_structure_words, CSR_STRUCTURE_OK
from core.abi.abi_core import (
    MemberMatrix, member_new, member_free, member_call, MEMBER_OP_FIT, MemberCall, member_block_view, MEMBER_BLOCK_COEF,
    MEMBER_CAN_EXPORT, MEMBER_CAN_COEF, MEMBER_CAN_NOTICES,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
# lane parity-large-b (parity-main G14 OPEN-LARGE): rank_genes_groups(method='logreg') fits a LogisticRegression
# state through the C fit's core steps (`_rank_logreg`)
from core.member_labels import MEMBER_CLASSES_LABELS
from core.member_state_drop import member_state_unmade  # its state is freed when the call ends (lane w904)
from core.member_host_make import MemberNamed, member_host_new_named, member_host_mask
from core.host_door_make_api import member_host_clone
from core.host_door_api import member_host_fit
from core.member_schema_state import MemberFitKept
from core.member_schema_types import SchemaValue
from core.member_schema import schema_find
from core.estimator_form import EstimatorForm  # lane w520-s3a: the function forms' one helper (`_form`)
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_LOGISTIC
from core.member_notice_text import MemberNoticeTexts, member_notices_render
from core.result_store import result_notices_append
from x_prep.rank_logreg_rows import rank_tested_rows, rank_csr_dense, rank_rows_sorted
from core.admitted_rows_gather import admitted_gather_rows_f32
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from x_prep.code_counts import codes_first_small_group_of
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from core.env_switches import xprep_r3  # audit layer-ens: moved from x_prep/x_prep_native_owner_run.mojo
from x_prep.prep_select_run import mi_check_neighbors, mi_check_shape, mi_mask_of_indices, mi_columns
from x_prep.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT, RD_RAISE
from x_prep.prep_scprep_run import SpInput, csr_answer_stage
from core.sparse_result import sparse_csr_fields  # label_binarize(sparse_output=True)
from core.member_families import MEMBER_FAMILY_SELECT
from metricsfn.member_route_rows_fam2f import (
    fam2f_route_words, FAM2F_IDN_FAM, FAM2F_LABEL_PACKED, FAM2F_LABEL_FALLBACK,
)
from x_prep.select_member import (
    SELECT_KIND_KBEST, SELECT_KBEST_SCORE_COUNT, SELECT_KBEST_PARAM_COUNT, SELECT_MI_FUNCTION_HEAD,
    SELECT_SCORE_F_CLASSIF, SELECT_SCORE_CHI2, SELECT_SCORE_F_REGRESSION, SELECT_SCORE_R_REGRESSION,
    SELECT_SCORE_MI_CLASSIF, SELECT_SCORE_MI_REGRESSION, SELECT_SCORES_IN_ARENA, SELECT_PROGRAM_GIVEN,
    select_kbest_build, KbestBuilt, KbestStaged,
)
from x_prep.sc_prep import SP_RD_AVERAGE, SP_RD_MIN, SP_RD_MAX, SP_RD_DENSE, SP_RD_ORDINAL
from x_prep.prep_markers_run import (
    MarkerRun, marker_stage, marker_rows_out, marker_pvalues_rows, marker_compact_rows, MARKER_WILCOXON, MARKER_T_TEST,
    MARKER_T_TEST_OV,
)
from x_prep.fn_prog_run import fn_prog_run, fn_select_plan
# lane w520-s5a: label_binarize's and add_dummy_feature's programs (the encoders' category words and the stage writer)
from x_prep.preprocessing_program import prep_program_stage
from x_prep.common import canon, key, canonical_nan
from checks.numerics import ftz
from core.fn_words import fn_given, fn_word_int  # lane AUDIT-W2-CORE: rankdata axis' none flag and union word
from core.fn_entry_kit import fn_numbers  # lane w520-s5: the function forms' (min, max) pairs
from core.abi.abi_core import MEMBER_OP_TRANSFORM  # lane w520-s5: the function forms run their class's fit_transform
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
# lane w925: the arrays lent on the device (module note)
from core.admitted_refusals import admitted_finite_wording
from core.host_finite_scan import host_all_finite_f32  # normalize's return_norm: the finite test of an X in host memory
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, LentSlots, lent_home, lent_marks, publish_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_F32, FN_I32, FnResult, fn_lent
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.io.io_core import MemberHandoff, member_device_x, member_handoff_free, member_handoff_route
from core.io.io_columns import member_handoff_rows
from core.host_door_api import member_host_fit_checks
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.lent_sparse import HomeSparse, sparse_values_lent
from core.sparse_admit import SPARSE_CSR
from core.store_entry_table import xp_store_ref
from x_prep.fn_prog_lent import FnProgLent
from x_prep.fn_prog_run import fn_prog_run_kept
from core.device_route import VENDOR_METAL
from x_prep.maxabs_native_run import MAXABS_FUSED_LIMIT, maxabs_fit_plan, maxabs_fit_program, maxabs_fit_refuse
from x_prep.prep_select_run import mi_class_check, mi_class_count_stage, mi_int_words
from x_prep.prep_stateless_native_run import (
    OP_BINARIZE, OP_NORMALIZE, OP_PERM_ROWS, OP_PT_APPLY, OP_QT_APPLY, OP_RGATHER, OP_TRANSPOSE, PrepLayout, _place_scratch,
    _power_program, _quantile_program,
)
from x_prep.prep_x_record import PREP_ROUTE_OUT, PREP_ROUTE_SCRATCH
from x_prep.robust_native_run import ROBUST_FUSED_LIMIT, robust_fill_fractions, robust_fit_plan, robust_fit_program
from x_prep.select_member import _kbest_counts_into
from x_prep.x_prep_native_owner_run import XprepInput

comptime PREP_FN_ABI = "mojolearn.preprocessing.functions.v1"
comptime PREP_FN_F_CLASSIF = 0
comptime PREP_FN_CHI2 = 1
comptime PREP_FN_F_REGRESSION = 2
comptime PREP_FN_R_REGRESSION = 3
comptime PREP_FN_MI_CLASSIF = 4
comptime PREP_FN_MI_REGRESSION = 5
comptime PREP_FN_RANKDATA = 6
comptime PREP_FN_RANK_GENES_GROUPS = 7
# lane w520-s5 (2026-12-20): scikit-learn's preprocessing FUNCTION FORMS, each its class made by name and fitted with
# fit_transform (`_form`): one body, the class's (core/schema/functions/preprocessing.json)
comptime PREP_FN_SCALE = 8
comptime PREP_FN_MINMAX_SCALE = 9
comptime PREP_FN_MAXABS_SCALE = 10
comptime PREP_FN_ROBUST_SCALE = 11
comptime PREP_FN_NORMALIZE = 12
comptime PREP_FN_BINARIZE = 13
comptime PREP_FN_POWER_TRANSFORM = 14
comptime PREP_FN_QUANTILE_TRANSFORM = 15
# lane w520-s5a: scikit-learn's label_binarize (LabelBinarizer's body, label_binarize_unit, over codes in the CALLER's
# class order: the one difference) and add_dummy_feature (two copy stages: a constant column, then the row concat)
comptime PREP_FN_LABEL_BINARIZE = 16
comptime PREP_FN_ADD_DUMMY_FEATURE = 17
comptime PREP_FN_OPERATION_COUNT = 18
comptime PREP_FN_ADDRESSES = 8
comptime PREP_FN_INTS = 20
comptime PREP_FN_FLOATS = 2
#: The operation list a later tool reads (code, public name, the float word's parameter).
comptime PREP_FN_OPERATIONS = "0 f_classif -;1 chi2 -;2 f_regression -;3 r_regression -;4 mutual_info_classif discrete_features;5 mutual_info_regression discrete_features;6 rankdata -;7 rank_genes_groups reference;8 scale -;9 minmax_scale -;10 maxabs_scale -;11 robust_scale -;12 normalize -;13 binarize threshold;14 power_transform -;15 quantile_transform -;16 label_binarize -;17 add_dummy_feature value"
#: None of an int word (rankdata's axis)
comptime PREP_FN_NONE = -9223372036854775808
#: rankdata's method words (the schema's spellings; the door's SP_RD_* words)
comptime PREP_FN_RD_AVERAGE = 0
comptime PREP_FN_RD_MIN = 1
comptime PREP_FN_RD_MAX = 2
comptime PREP_FN_RD_DENSE = 3
comptime PREP_FN_RD_ORDINAL = 4
#: rankdata's nan_policy words
comptime PREP_FN_NP_PROPAGATE = 0
comptime PREP_FN_NP_OMIT = 1
comptime PREP_FN_NP_RAISE = 2
#: rank_genes_groups' method words
comptime PREP_FN_RG_WILCOXON = 0
comptime PREP_FN_RG_T_TEST = 1
comptime PREP_FN_RG_T_TEST_OV = 2
comptime PREP_FN_RG_LOGREG = 3  # lane parity-large-b: Scanpy's logistic-regression scores (`_rank_logreg`)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I32_MAX = 2147483647

#: the kinds of a call's classes (`_Labels.kind`)
comptime _LABELS_INT = 0
comptime _LABELS_FLOAT = 1
comptime _LABELS_TEXT = 2

comptime _ROWS_TEXT = "mojolearn: X and y have different numbers of rows"


# ---------------------------------------------------------------- the labels (the door's numeric encoder)


struct _Labels(Movable):
    """One encode: an int32 code per label and the k sorted classes, `kind` _LABELS_INT (int64 words),
    _LABELS_FLOAT (float64 bit patterns) or _LABELS_TEXT (`classes[c]` the byte offset of class c in `text`, the
    classes' UTF-8 bytes each followed by a NUL, code-point order: core/member_labels.mojo `MemberLabels`)."""
    var codes: List[Int32]
    var classes: List[UInt64]
    var kind: Int
    var text: List[UInt8]

    def __init__(out self, var codes: List[Int32], var classes: List[UInt64], kind: Int, var text: List[UInt8]):
        self.codes = codes^
        self.classes = classes^
        self.kind = kind
        self.text = text^

    def count(self) -> Int:
        return len(self.classes)

    def is_text(self) -> Bool:
        return self.kind == _LABELS_TEXT

    def int_value(self, c: Int) -> Int64:
        return bitcast[DType.int64](self.classes[c])

    def float_value(self, c: Int) -> Float64:
        return bitcast[DType.float64](self.classes[c])

    def text_span(self, c: Int) -> Tuple[Int, Int]:
        """TEXT class c's first byte in `text` and its byte count (its NUL not counted)."""
        var start = Int(self.classes[c])
        var stop = Int(self.classes[c + 1]) - 1 if c + 1 < len(self.classes) else len(self.text) - 1
        return (start, stop - start)

    # lane AUDIT-W2-CORE: was `text`, the name of the field above (a method and a field of one name do not compile)
    def label_text(self, c: Int) -> String:
        """Class c as Python's str() prints it (an integer, a float, or the text itself). Refusals only."""
        if self.kind == _LABELS_FLOAT:
            return String(self.float_value(c))
        if self.kind == _LABELS_INT:
            return String(self.int_value(c))
        var span = self.text_span(c)
        var item = List[UInt8](capacity=max(span[1], 1))
        for b in range(span[0], span[0] + span[1]):  # small-loop(the bytes of one class, a refusal's words only)
            item.append(self.text[b])
        var one = String(StringSlice(unsafe_from_utf8=Span(item)))  # the form of core/split_member.mojo:774
        _ = len(item)  # read through the span above
        return one^


def _labels_vector(q: _IntP) raises:
    """A label array's shape "[m] or [m,t]" (t: a TEXT array's byte count, ints 18): numbers are one column (a vector
    binds t to 1), as scikit-learn's `column_or_1d`, in its words."""
    if q[unsafe_offset=3] != MEMBER_LABELS_TEXT and q[unsafe_offset=18] != 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(q[unsafe_offset=2]) + ", "
                    + String(q[unsafe_offset=18]) + ") instead.")


def _encode(address: Int, dtype: Int, n: Int) raises -> _Labels:
    """bindings/classical_labels_door.mojo `classical_encode_words` over `n` labels at `address`: numbers by ONE
    `labels_prepare_targets` call (the sorted classes, one int32 code per label), a NaN label refused in the door's
    words; TEXT labels (dtype MEMBER_LABELS_TEXT, `n` NUL-ended UTF-8 values) by core/member_labels.mojo
    `member_labels_encode_text`, the Python door's str encoder (audit-p3-f2a: the lane refused them). Once per call."""
    if dtype == MEMBER_LABELS_TEXT:
        var text_codes = List[Int32]()
        var held = member_labels_encode_text(MemberMatrix(address, n, 1, MEMBER_LABELS_TEXT), "mojolearn", text_codes)
        return _Labels(text_codes^, held.words.copy(), _LABELS_TEXT, held.text.copy())
    var code = -1
    if dtype == MEMBER_F32:
        code = 0
    elif dtype == MEMBER_F64:
        code = 1
    elif dtype == MEMBER_I32:
        code = 2
    elif dtype == MEMBER_I64:
        code = 3
    if code < 0:
        raise Error("TypeError: mojolearn core: labels of dtype code " + String(dtype) + " are not accepted (float32, "
            + "float64, int32 and int64 labels are)")
    var codes = List[Int32](unsafe_uninit_length=max(n, 1))  # the encoder writes every code
    var wide = List[UInt64](unsafe_uninit_length=max(n, 1))  # up to n classes; k are read
    var k = 0
    try:
        k = labels_prepare_targets[LabelsHostKernels](LabelsPrepareRequest(address, Int(wide.unsafe_ptr()),
                                                                           Int(codes.unsafe_ptr()), 0, code, n, 0, 0))
    except error:
        var message = String(error)
        if message.find("NaN label") >= 0 and not message.startswith("ValueError: "):
            raise Error("ValueError: " + message)
        raise error^
    var classes = List[UInt64](capacity=max(k, 1))
    for i in range(k):  # small-loop(the distinct classes, once per call)
        classes.append(wide[i])
    _ = len(wide)  # written through its address above
    return _Labels(codes^, classes^, _LABELS_FLOAT if code < 2 else _LABELS_INT, List[UInt8]())


def _encode_there(address: Int, dtype: Int, n: Int, mut rooms: LentAnswers, mut codes_at: Int) raises -> _Labels:
    """`_encode` of labels lent on the device (x_prep/lent_labels.mojo): the classes, and into `codes_at` the device address
    of the codes, which `rooms` owns; the value holds no code."""
    try:
        var held = lent_label_codes(rooms, address, dtype, n, "mojolearn", codes_at, MEMBER_LABELS_ANY_NUMBER)
        return _Labels(List[Int32](), held.words.copy(), _LABELS_FLOAT if held.dtype == MEMBER_F64 else _LABELS_INT, List[UInt8]())
    except error:
        var message = String(error)
        if message.find("NaN label") >= 0:
            raise Error("ValueError: " + message)
        raise error^


def _copy_f32(src: Int, dst: Int, count: Int):
    """`count` float32 words (a PACK copy: the door's `_take1`)."""
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src), count=count)


# ---------------------------------------------------------------- arrays lent on the device (lane w925; module note)
#: ints 12, X's dtype word, and ints 3, y's: the device bit says the address is device memory
comptime _X_DTYPE = 12
comptime _Y_DTYPE = 3
#: the axis of the function forms that have one (`_form`)
comptime _AXIS = 14
#: what a call says of a lent CSC or COO matrix (core/host_ran.mojo `host_ran_text`)
comptime SPARSE_GROUPING_PART: StaticString = "the grouping by row of a CSC or COO matrix"
comptime SPARSE_GROUPING_WHY: StaticString = "its repeated entries are summed by the CPU's admission; give the matrix as CSR"


def _run_there(mut prog: EncProgram, owners: List[Int], mut lent: FnProgLent, names: List[String], ats: List[Int],
               to: List[Int], shape: List[Int], refuse_at: Int = -1) raises -> Int:
    """One run of a program over lent inputs (`lent.source` named them) whose float32 answers are the words at the arena
    offsets `ats`: answer k stays on the device as the field `names[k]` of the RESULT returned (0: none does), or is
    written to the caller's memory `to[k]` where it is not 0. `refuse_at`: an int word that refuses the call as chi2 does
    when it is not 0 (-1: none)."""
    var kept = List[String]()
    var dtypes = List[Int]()
    for k in range(len(names)):  # small-loop(the call's outputs: one or two)
        if to[k] == 0:
            kept.append(names[k].copy())
            dtypes.append(FN_F32)
    var fields = FnResult(kept^, dtypes^)
    var words = 1
    for k in range(len(shape)):  # small-loop(the axes)
        words *= shape[k]
    var at = List[Int]()
    for k in range(len(names)):  # small-loop(the call's outputs)
        at.append(to[k] if to[k] != 0 else lent.answer(fields, len(fields.fields) + len(lent.answers.made), shape, ats[k]))
    var ran = lent.run(fn_select_plan().route, prog, owners, fields)
    if refuse_at >= 0 and _I32P(unsafe_from_address=ran.address())[unsafe_offset=refuse_at] != 0:
        raise Error("ValueError: mojolearn: Input X must be non-negative.")
    for k in range(len(names)):  # small-loop(the call's outputs)
        lent.land(ran, ats[k], at[k], words)
    _ = ran^  # read above
    return fields.mint()


# ---------------------------------------------------------------- f_classif, chi2, f_regression, r_regression


def _scores(operation: Int, a: _IntP, q: _IntP) raises -> Int:
    """`prep_encode_scores_call`: the Select member's scoring program, every column kept; the scores (and the
    p-values) into the caller's outputs, or, with X or a float32 y lent on the device, the same program run over them
    there and its answers kept there (`_run_there`: the RESULT's handle, else 0)."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var plan = fn_select_plan()
    plan.kind = SELECT_KIND_KBEST
    var classif = operation == PREP_FN_F_CLASSIF or operation == PREP_FN_CHI2
    var words = List[Float64](length=SELECT_KBEST_SCORE_COUNT, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[5] = 1.0  # every column kept: the scores only
    words[7] = 1.0
    words[8] = 1.0
    var y_view = MemberMatrix()
    var classes = 0
    var labels = _Labels(List[Int32](), List[UInt64](), _LABELS_INT, List[UInt8]())
    var rooms = LentAnswers(True)  # (the codes of labels lent on the device; nothing for host ones)
    if classif:
        words[1] = Float64(SELECT_SCORE_CHI2 if operation == PREP_FN_CHI2 else SELECT_SCORE_F_CLASSIF)
        _labels_vector(q)
        var codes_at = 0
        if on_device(q[unsafe_offset=_Y_DTYPE]) and q[unsafe_offset=2] > 0:
            labels = _encode_there(a[unsafe_offset=1], q[unsafe_offset=_Y_DTYPE], q[unsafe_offset=2], rooms, codes_at)
        else:
            labels = _encode(a[unsafe_offset=1], q[unsafe_offset=3] & ~DEVICE_ARRAY_BIT, q[unsafe_offset=2])
            codes_at = Int(labels.codes.unsafe_ptr())
        if q[unsafe_offset=2] != n:
            raise Error(_ROWS_TEXT)
        y_view = MemberMatrix(codes_at, n, 1, MEMBER_I32)
        classes = labels.count()
    else:
        words[1] = Float64(SELECT_SCORE_R_REGRESSION if operation == PREP_FN_R_REGRESSION
                           else SELECT_SCORE_F_REGRESSION)
        words[7] = 1.0 if q[unsafe_offset=5] != 0 else 0.0
        words[8] = 1.0 if q[unsafe_offset=6] != 0 else 0.0
        if q[unsafe_offset=2] != n:
            raise Error(_ROWS_TEXT)
        y_view = MemberMatrix(a[unsafe_offset=1], n, 1)
    words[3] = Float64(FAM2F_IDN_FAM)
    words[4] = 1.0 if xprep_r3("work") else 0.0
    plan.params = words^
    plan.classes = classes
    var built = select_kbest_build(n, d, plan.params, classes, plan.route.flags)
    var x_there = on_device(q[unsafe_offset=_X_DTYPE])
    var y_there = on_device(q[unsafe_offset=_Y_DTYPE])
    if x_there or y_there:
        var lent = FnProgLent()
        if x_there and n * d > 0:
            lent.source(0, a[unsafe_offset=0], n * d)
        if y_there and n > 0:
            lent.source(1, y_view.data, n)  # (of a classifier's labels, their codes)
        var owners: List[Int] = [a[unsafe_offset=0], y_view.data]
        var names: List[String] = [String("f_statistic"), String("p_values")]
        var ats: List[Int] = [built.staged.scores, built.staged.pvalues]
        var to: List[Int] = [a[unsafe_offset=2], a[unsafe_offset=3]]
        if operation == PREP_FN_CHI2:
            names[0] = String("chi2")
        elif operation == PREP_FN_R_REGRESSION:
            names = [String("correlation")]
            ats = [built.staged.scores]
            to = [a[unsafe_offset=2]]
        var word = _run_there(built.prog, owners, lent, names, ats, to, [d],
                              built.staged.extra if operation == PREP_FN_CHI2 else -1)
        _ = built^  # the program's own words live past the run
        _ = len(labels.codes)  # the codes live past the run
        _ = rooms^
        return word
    var arena_words = max(built.words, 1)
    var storage = HostZeroArena(arena_words)
    var call = member_new(plan)
    var scores_at = -1
    var pvalues_at = -1
    try:
        call.x = MemberMatrix(a[unsafe_offset=0], n, d)
        call.row_index = MemberMatrix()
        call.y = y_view
        call.classes = classes
        call.dst = MemberMatrix(Int(storage.unsafe_ptr()), 1, arena_words)
        call.flags |= SELECT_SCORES_IN_ARENA | SELECT_PROGRAM_GIVEN
        call.block = Int(MutPointer(to=built))
        call.value = -1.0
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
        scores_at = Int(call.value)
        pvalues_at = call.out_cols
    finally:
        member_free(plan, call)
    _ = built^  # the given program lives past the run
    _ = len(labels.codes)  # the codes live past the run
    var base = Int(storage.unsafe_ptr())
    _copy_f32(base + 4 * scores_at, a[unsafe_offset=2], d)
    if operation != PREP_FN_R_REGRESSION:
        if pvalues_at < 0:
            raise Error("RuntimeError: preprocessing function entry: the scoring program wrote no p-values")
        _copy_f32(base + 4 * pvalues_at, a[unsafe_offset=3], d)
    _ = storage^  # read above
    return 0


# ---------------------------------------------------------------- mutual_info_classif / mutual_info_regression


def _mutual_info(classif: Bool, a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`prep_mutual_info_call`: the Select member's mutual-information program (its words in the door's order). With X
    or a float32 y lent on the device: the class counts' program, then the one scoring program over the lent words, its
    scores kept there; with a discrete column, whose categories the member fits from host words between its programs,
    the lent arrays come to the host once and the call says so."""
    var k = q[unsafe_offset=7]
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var plan = fn_select_plan()
    plan.kind = SELECT_KIND_KBEST
    mi_check_shape(n, d)
    # discrete_features (`_discrete_mask`): 'auto' or False none, True every column, else column indices
    var mask: List[Bool]
    if a[unsafe_offset=4] != 0:
        var src = _F64P(unsafe_from_address=a[unsafe_offset=4])
        var indices = List[Int](capacity=max(q[unsafe_offset=9], 1))
        for i in range(q[unsafe_offset=9]):  # driver-loop: over the discrete_features indices (the caller's list)
            var v = src[unsafe_offset=i]
            if not (v == v) or v >= 9.2233720368547758e18 or v < -9.2233720368547758e18 or v != Float64(Int(v)):
                # an earlier index out of bounds is refused first, as the door's admission loop refused it
                _ = mi_mask_of_indices(indices, d)
                raise Error("mojolearn: discrete_features must be 'auto', a bool, a bool mask or indices")
            indices.append(Int(v))
        mask = mi_mask_of_indices(indices, d)
    else:
        mask = List[Bool](length=d, fill=f[unsafe_offset=0] != 0.0)
    var columns = mi_columns(mask)
    var cont = columns[0].copy()
    var disc = columns[1].copy()
    mi_check_neighbors(k, classif, n, len(cont))
    var seed = q[unsafe_offset=8] & 0x3FFFFFFF
    # the mutual-information work words as scratch: the route word SelectKBest's NEW words take (fast and
    # MOJOLEARN_MI_WORK, the door's `_MI_WORK` and mode), from the one body of the route words
    var route_words = List[Float64](length=SELECT_KBEST_PARAM_COUNT, fill=0.0)
    fam2f_route_words(MEMBER_FAMILY_SELECT, SELECT_KIND_KBEST, route_words)
    var words = List[Float64](length=SELECT_MI_FUNCTION_HEAD + d, fill=0.0)
    words[0] = Float64(SELECT_KIND_KBEST)
    words[1] = Float64(SELECT_SCORE_MI_CLASSIF if classif else SELECT_SCORE_MI_REGRESSION)
    words[4] = 1.0 if xprep_r3("work") else 0.0
    words[5] = 1.0  # every column kept: the scores only
    words[6] = route_words[6]
    words[7] = 1.0
    words[8] = 1.0
    words[9] = Float64(k)
    words[10] = Float64(seed)
    if len(cont) > 0 or not classif:
        words[3] = Float64(FAM2F_IDN_FAM)
    if len(disc) > 0:
        words[11] = Float64(FAM2F_LABEL_PACKED)
        words[12] = Float64(FAM2F_LABEL_FALLBACK)
        for i in range(len(disc)):  # driver-loop: over the discrete columns (feature count)
            words[SELECT_MI_FUNCTION_HEAD + disc[i]] = 1.0
    var y_view = MemberMatrix()
    var classes = 0
    var labels = _Labels(List[Int32](), List[UInt64](), _LABELS_INT, List[UInt8]())
    var rooms = LentAnswers(True)  # (the codes of labels lent on the device; nothing for host ones)
    var y_there = on_device(q[unsafe_offset=_Y_DTYPE])
    var y_home = List[Float32]()
    if classif:
        _labels_vector(q)
        var codes_at = 0
        if y_there and len(disc) == 0 and q[unsafe_offset=2] > 0:
            labels = _encode_there(a[unsafe_offset=1], q[unsafe_offset=_Y_DTYPE], q[unsafe_offset=2], rooms, codes_at)
        else:
            var labels_at = a[unsafe_offset=1]
            if y_there:
                # (a discrete column's categories are fitted from host words: the labels' 4-byte words come home once)
                y_home = lent_home(a[unsafe_offset=1], q[unsafe_offset=2])
                labels_at = Int(y_home.unsafe_ptr())
            labels = _encode(labels_at, q[unsafe_offset=3] & ~DEVICE_ARRAY_BIT, q[unsafe_offset=2])
            codes_at = Int(labels.codes.unsafe_ptr())
        if q[unsafe_offset=2] != n:
            raise Error(_ROWS_TEXT)
        classes = labels.count()
        y_view = MemberMatrix(codes_at, n, 1, MEMBER_I32)
    else:
        if q[unsafe_offset=2] != n:
            raise Error(_ROWS_TEXT)
        y_view = MemberMatrix(a[unsafe_offset=1], n, 1)
    plan.params = words^
    plan.classes = classes
    var in_arena = len(disc) == 0  # the scoring arena's size is known before the run only with no discrete column
    var built = KbestBuilt(EncProgram(False), KbestStaged(-1, -1, -1, -1), 0, 0, 0, 0)
    var arena_words = 1
    if in_arena:
        built = select_kbest_build(n, d, plan.params, classes, plan.route.flags)
        arena_words = max(built.words, 1)
    var x_there = on_device(q[unsafe_offset=_X_DTYPE])
    var x_at = a[unsafe_offset=0]
    var scores_at = a[unsafe_offset=2]
    var x_home = List[Float32]()
    var fields = FnResult(List[String](), List[Int]())
    if x_there or y_there:
        if in_arena:
            var lent = FnProgLent()
            if x_there:
                lent.source(0, a[unsafe_offset=0], n * d)
            if y_there:
                lent.source(1, y_view.data, n)  # (of a classifier's labels, their codes)
            if classif:
                # the class counts, their check and their place in the program, as the member's fit makes them
                # (x_prep/select_member.mojo `_fit_kbest_mi`); the codes are owner 1
                var count = EncProgram(xprep_r3("work"))
                var total_at = mi_class_count_stage(count, 1, n, n, classes)
                var coded: List[Int] = [-1, lent.sources[1] if y_there else -1]
                var counted = fn_prog_run_kept(plan.route, count, [0, y_view.data], coded, List[Int]())
                var counts = mi_int_words(counted.address(), total_at, classes)
                _ = counted^  # read above
                mi_class_check(counts, d > 0)
                _kbest_counts_into(built.prog, counts)
            var word = _run_there(built.prog, [a[unsafe_offset=0], y_view.data], lent, [String("mi")], [built.staged.scores], [a[unsafe_offset=2]], [d])
            _ = built^  # the program's own words live past the run
            _ = len(labels.codes)  # the codes live past the run
            _ = rooms^
            return word
        if x_there:
            x_home = lent_home(a[unsafe_offset=0], n * d)
            x_at = Int(x_home.unsafe_ptr())
        if y_there and not classif:
            y_home = lent_home(a[unsafe_offset=1], n)
            y_view = MemberMatrix(Int(y_home.unsafe_ptr()), n, 1)
        if scores_at == 0:
            _ = fields.named(String("mi"), FN_F32)
            scores_at = fields.alloc(0, [d])
        comptime if HOST_RAN_REPORTS:
            fields.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text("mutual_info", "the grouping of the discrete columns",
                          "their categories are found from host words; X came to the host once"))
    var storage = HostZeroArena(unallocated=True)
    if in_arena:
        storage = HostZeroArena(arena_words)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(x_at, n, d)
        call.row_index = MemberMatrix()
        call.y = y_view
        call.classes = classes
        if in_arena:
            call.dst = MemberMatrix(Int(storage.unsafe_ptr()), 1, arena_words)
            call.flags |= SELECT_PROGRAM_GIVEN
            call.block = Int(MutPointer(to=built))
        else:
            # the member scatters the scores straight into the caller's output (the door's result Array)
            call.dst = MemberMatrix(scores_at, 1, d)
        call.flags |= SELECT_SCORES_IN_ARENA
        call.value = -1.0
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
        if in_arena:
            _copy_f32(Int(storage.unsafe_ptr()) + 4 * Int(call.value), a[unsafe_offset=2], d)
    finally:
        member_free(plan, call)
    _ = built^  # the given program lives past the run
    _ = len(labels.codes)  # the codes live past the run
    _ = storage^  # read above
    _ = len(x_home)  # read by the run through their addresses
    _ = len(y_home)
    return fields.mint()  # (0: the scores were written to the caller's memory)


# ---------------------------------------------------------------- rankdata


def _rankdata(a: _IntP, q: _IntP) raises -> Int:
    """`prep_rankdata_call`: ONE program; the ranks in a's C order (float32 for a float32 a, else float64), minted as
    the RESULT field `ranks` in the door's PACK shape (`_take1`: (rows * cols,) for axis=None or a vector; `_take2`:
    (rows, cols))."""
    var method: Int
    if q[unsafe_offset=5] == PREP_FN_RD_AVERAGE:
        method = SP_RD_AVERAGE
    elif q[unsafe_offset=5] == PREP_FN_RD_MIN:
        method = SP_RD_MIN
    elif q[unsafe_offset=5] == PREP_FN_RD_MAX:
        method = SP_RD_MAX
    elif q[unsafe_offset=5] == PREP_FN_RD_DENSE:
        method = SP_RD_DENSE
    elif q[unsafe_offset=5] == PREP_FN_RD_ORDINAL:
        method = SP_RD_ORDINAL
    else:
        raise Error("RuntimeError: preprocessing function entry: rankdata method word " + String(q[unsafe_offset=5]))
    var policy: Int
    if q[unsafe_offset=6] == PREP_FN_NP_PROPAGATE:
        policy = RD_PROPAGATE
    elif q[unsafe_offset=6] == PREP_FN_NP_OMIT:
        policy = RD_OMIT
    elif q[unsafe_offset=6] == PREP_FN_NP_RAISE:
        policy = RD_RAISE
    else:
        raise Error("RuntimeError: preprocessing function entry: rankdata nan_policy word " + String(q[unsafe_offset=6]))
    var nd = 2 if q[unsafe_offset=4] >= 2 else 1
    var rows = q[unsafe_offset=0] if nd == 2 else 1
    var cols = q[unsafe_offset=1] if nd == 2 else q[unsafe_offset=0]
    var total = rows * cols
    # lane AUDIT-W2-CORE: prep.json packs axis None as 0 into int 7 with its none_flag_word 8 (the PREP_FN_NONE
    # sentinel is never written: None read as axis 0); the int form's word through fn_word_int
    var flat = not fn_given(q, 8)
    var by_column = False
    if not flat:
        var axis = fn_word_int(q, 7)
        if axis < -nd or axis >= nd:
            raise Error("ValueError: rankdata: axis " + String(axis) + " is out of bounds for an array of dimension "
                        + String(nd))
        if axis < 0:
            axis += nd
        by_column = nd == 2 and axis == 0
    var nb_rows = 1 if flat else rows
    var nb_cols = total if flat else cols
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, total, 0)
    # audit w656a: SciPy 1.18's ranks take the input's floating type (scipy/stats/_stats_py.py `_rankdata`: dtype =
    # xp_result_type(x, force_floating=True)): a float32 `a` (the caller's dtype, ints 12: prep.json's dtype_pack)
    # answers float32, every other dtype (float64, the integers, bool) float64. Read once per call
    var there = on_device(q[unsafe_offset=_X_DTYPE])
    var wide = (q[unsafe_offset=_X_DTYPE] & ~DEVICE_ARRAY_BIT) != MEMBER_F32
    var plan = rankdata_stages(prog, xo, nb_rows, nb_cols, by_column, method, policy, wide)
    var shape: List[Int] = [total]
    if not flat and nd != 1:
        shape = [rows, cols]
    var fields = FnResult([String("ranks")], [MEMBER_F64 if wide else MEMBER_F32])
    var lent = FnProgLent()
    if there and total > 0:
        lent.source(0, a[unsafe_offset=0], total)
    var to = lent.answer(fields, 0, shape, plan.out)
    var ran = lent.run(fn_select_plan().route, prog, owners, fields)
    if plan.total >= 0:
        var ranked = Int(_I32P(unsafe_from_address=ran.address() + 4 * plan.total)[unsafe_offset=0])
        if ranked < total:
            raise Error("ValueError: The input contains nan values")
    # PACK: one copy of the ranks into the field's bytes (the door's `_take1` / `_take2` made one Array). Lane w656:
    # the program writes the ranks in the answer's dtype (binary64 word pairs, or float32 words), so nothing is converted
    # here; the ranks of an `a` lent on the device stay there (lane w925)
    lent.land(ran, plan.out, to, total * (2 if wide else 1))
    _ = ran^  # read above
    return fields.mint()


# ---------------------------------------------------------------- rank_genes_groups


def _bytes_of(address: Int, count: Int, item: Int) -> List[UInt8]:
    """`count` items of `item` bytes at `address`, copied into a result field's bytes (one copy, the door's PACK)."""
    var data = List[UInt8](unsafe_uninit_length=max(count * item, 8))  # every item is copied below (no zero pass)
    if count > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address),
                      count=count * item)
    return data^


def _label_field(var name: String, labels: _Labels, rows: List[Int]) -> ResultArray:
    """The group labels of `rows` (class indices) as a result vector in the labels' own form: int64, float64, or TEXT
    (MEMBER_LABELS_TEXT: the values' UTF-8 bytes each followed by a NUL, rows = the value count: the RESULT's TEXT
    field form, wiring-contracts.md W1C-CORE "result TEXT")."""
    if labels.is_text():
        var text = List[UInt8]()
        for i in range(len(rows)):  # small-loop(the result's groups)
            var span = labels.text_span(rows[i])
            for b in range(span[0], span[0] + span[1] + 1):  # small-loop(the bytes of one label and its NUL)
                text.append(labels.text[b])
        if len(text) == 0:
            text.append(UInt8(0))
        return ResultArray(name^, MEMBER_LABELS_TEXT, 1, len(rows), 0, text^)
    var data = List[UInt8](length=max(8 * len(rows), 8), fill=UInt8(0))
    var words = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(len(rows)):  # small-loop(the result's groups)
        words[unsafe_offset=i] = labels.classes[rows[i]]
    return ResultArray(name^, MEMBER_F64 if labels.kind == _LABELS_FLOAT else MEMBER_I64, 1, len(rows), 0, data^)


def _f64_rows(values: List[Float64], d: Int, keep: List[Int], width: Int) -> List[UInt8]:
    """The kept rows' first `width` values of a rows x d float64 block (the door's `_f64_rows`: one block copy per
    kept row)."""
    var kept = len(keep)
    var data = List[UInt8](unsafe_uninit_length=max(kept * width * 8, 8))  # every kept row is copied below
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(kept):  # small-loop(rows: the kept result rows, one block copy each)
        unsafe_memcpy(dest=dst.unsafe_offset(i * width), src=values.unsafe_ptr().unsafe_offset(keep[i] * d), count=width)
    return data^


def _group_of(labels: _Labels, value: Float64) -> Int:
    """The class whose label equals the float `value` (the door's `py_contains(Python.tuple(classes[g]), label)`:
    Python compares an int class and a float exactly, so an integer class matches only an integral float of the
    same value), -1: none (a TEXT class never equals a number)."""
    if labels.kind == _LABELS_FLOAT:
        for g in range(labels.count()):  # small-loop(classes: the group labels)
            if labels.float_value(g) == value:
                return g
        return -1
    if labels.kind == _LABELS_INT:
        # an integral float within int64's range compared as the integer it is (no rounding of the class)
        if not (value == value) or value >= 9.2233720368547758e18 or value < -9.2233720368547758e18:
            return -1
        if Float64(Int(value)) != value:
            return -1
        return _group_of_int(labels, Int64(Int(value)))
    return -1


def _group_of_int(labels: _Labels, value: Int64) -> Int:
    """The class whose label equals the integer `value` exactly (an int64 class compared as int64; a float class
    by Python's int == float rule: the float is integral and equal), -1: none."""
    for g in range(labels.count()):  # small-loop(classes: the group labels)
        if labels.kind == _LABELS_INT:
            if labels.int_value(g) == value:
                return g
        elif labels.kind == _LABELS_FLOAT:
            var c = labels.float_value(g)
            if (c == c and c < 9.2233720368547758e18 and c >= -9.2233720368547758e18 and Float64(Int(c)) == c
                    and Int64(Int(c)) == value):
                return g
    return -1


def _group_of_text(labels: _Labels, address: Int, length: Int) -> Int:
    """The TEXT class whose bytes equal the `length` UTF-8 bytes at `address` (Python's str ==), -1: none (a number
    class never equals a str)."""
    if not labels.is_text():
        return -1
    var src = _U8P(unsafe_from_address=address)
    for g in range(labels.count()):  # small-loop(classes: the group labels)
        var span = labels.text_span(g)
        if span[1] != length:
            continue
        var same = True
        for b in range(length):  # small-loop(the bytes of one label)
            if labels.text[span[0] + b] != src[unsafe_offset=b]:
                same = False
                break
        if same:
            return g
    return -1


def _text_is(address: Int, length: Int, word: StaticString) -> Bool:
    """The `length` bytes at `address` are `word` ('rest', 'all')."""
    var bytes = word.as_bytes()
    if length != len(bytes):
        return False
    var src = _U8P(unsafe_from_address=address)
    for b in range(length):  # small-loop(a few bytes)
        if src[unsafe_offset=b] != bytes[b]:
            return False
    return True


def _offsets_i32(held: MemberCsr, rows: Int) -> List[Int32]:
    """The admitted CSR's int64 offsets (checked: 0 .. nnz, nondecreasing, nnz within int32) as the program's int32
    words (the door's `_i32_vector`), over the host's cores."""
    var count = rows + 1
    var dst = List[Int32](unsafe_uninit_length=max(count, 1))
    var src = held.words[0]
    var out_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, 2 * count)  # an offset: one conversion, one store of its own
    var chunk = host_predict_chunk(count, tasks)

    def _task(t: Int) {imm src, imm out_at, imm count, imm chunk}:
        var s = _I64P(unsafe_from_address=src)
        var o = _I32P(unsafe_from_address=out_at)
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's offsets
            o[unsafe_offset=i] = Int32(s[unsafe_offset=i])

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)
    return dst^


def _subset_given(a: _IntP, q: _IntP) -> Bool:
    """`groups` names a subset: numbers (address 5) or TEXT labels joined by "\\x1f" (address 7) other than 'all'."""
    if a[unsafe_offset=5] != 0:
        return True
    return a[unsafe_offset=7] != 0 and q[unsafe_offset=16] > 0 and not _text_is(a[unsafe_offset=7], q[unsafe_offset=16], "all")


def _subset_found(a: _IntP, q: _IntP, labels: _Labels) raises -> List[Int]:
    """The groups `groups` names (`_subset_given`), each once, in the caller's order (Scanpy's `groups_order`):
    numbers (address 5; exact int64 words when ints 17 is 1, else float64 values, their count in ints 11) or TEXT
    labels joined by "\\x1f" (address 7, its length in ints 16); a label that is no group refused in the door's
    words. Once per call (moved out of `_rank_genes_groups`, lane parity-large-b: one body for every method)."""
    var by_text = a[unsafe_offset=5] == 0
    var starts = List[Int]()
    var lengths = List[Int]()
    var count = q[unsafe_offset=11]
    if by_text:
        var src = _U8P(unsafe_from_address=a[unsafe_offset=7])
        var start = 0
        for b in range(q[unsafe_offset=16] + 1):  # small-loop(the bytes of the subset's labels: split at "\x1f")
            if b == q[unsafe_offset=16] or src[unsafe_offset=b] == UInt8(0x1F):
                starts.append(start)
                lengths.append(b - start)
                start = b + 1
        count = len(starts)
    var exact = q[unsafe_offset=17] == 1
    var seen = List[Bool](length=max(labels.count(), 1), fill=False)
    var found_rows = List[Int](capacity=max(count, 1))
    for i in range(count):  # small-loop(the subset's labels, in the caller's order: each must be a group)
        var found: Int
        if by_text:
            found = _group_of_text(labels, a[unsafe_offset=7] + starts[i], lengths[i])
        elif exact:
            found = _group_of_int(labels, _I64P(unsafe_from_address=a[unsafe_offset=5])[unsafe_offset=i])
        else:
            found = _group_of(labels, _F64P(unsafe_from_address=a[unsafe_offset=5])[unsafe_offset=i])
        if found < 0:
            raise Error("ValueError: rank_genes_groups: groups names a label that is not a group")
        if seen[found]:
            continue
        seen[found] = True
        found_rows.append(found)
    return found_rows^


def _keywords_text(handle: Int) -> String:
    """Python's `str(list(kwds))` of the keywords a LogisticRegression state was made with (the names its record
    keeps, in the caller's order): the old door's refusal of **kwds with another method
    (bindings/prep_markers_native_door.mojo:86-89). Refusal words only."""
    var text = String("[")
    try:
        var entry = member_state_find(handle)
        ref keys = entry[].record.keys
        for i in range(len(keys)):  # small-loop(the state's named values: a refusal's words only)
            if i > 0:
                text += ", "
            text += "'" + keys[i] + "'"
    except:
        pass
    return text + "]"


def _rank_logreg(a: _IntP, q: _IntP, labels: _Labels, held: MemberCsr, offsets32: List[Int32], n: Int, d: Int,
                 n_genes: Int, rankby_abs: Bool, values_there: Bool) raises -> Int:
    """rank_genes_groups(method='logreg') (origin/main bindings/prep_rank_logreg_door.mojo `prep_rank_logreg_call`,
    Scanpy's `_RankGenes.logreg`), moved into core (lane parity-large-b, parity-main G14 OPEN-LARGE): ONE multinomial
    LogisticRegression fit over the tested groups' cells (every cell for groups='all'), each tested group's scores its
    row of `coef_`; with two groups the fit is binary and the ONE result row is the first tested group's, scored by
    `coef_[0]`. The estimator is a CLONE of the caller's LogisticRegression state (ints 19; Scanpy's **kwds are its
    construction, WIRING W7) or, without one, a default LogisticRegression made by name: its own parameter checks,
    class_weight table and solver apply (core/member_host_door.mojo `member_host_fit`, the C fit's core steps). The
    result holds `groups`, `names` and `scores` only (Scanpy's logreg computes no p-values, fold changes or pts),
    plus the fit's warnings as the RESULT's notices.
    CARE: once per call: one encode (the caller's), one row gather (rows of a subset, or the CSR densified once over
    the tested rows, split over the host's cores), one clone, one FIT, one EXPORT, one sort per result row on its own
    host task (`rank_rows_sorted`). Nothing here is reached by another method (one compare in the caller). A dense X
    lent on the device is the fit's hand-off X: its slot, or the tested rows taken from it there; a lent CSR's values
    come to the host, where the rows are laid out, and the call says so."""
    var k = labels.count()
    # the tested groups: label indices in the result's row order (the caller's `groups` order, or label order)
    var order = List[Int]()
    var wanted = List[Bool]()  # the tested groups (a subset only; empty for 'all')
    var all_groups = not _subset_given(a, q)
    if not all_groups:
        order = _subset_found(a, q, labels)
        wanted = List[Bool](length=k, fill=False)
        for i in range(len(order)):  # small-loop(the tested groups)
            wanted[order[i]] = True
    var remap = List[Int32](length=k, fill=Int32(-1))
    var kc = 0
    for g in range(k):  # small-loop(classes: the tested groups in label order)
        if all_groups or wanted[g]:
            remap[g] = Int32(kc)
            kc += 1
            if all_groups:
                order.append(g)
    if kc < 2:
        raise Error("ValueError: rank_genes_groups: cannot perform logistic regression on a single cluster; "
                    + "groups must name at least two groups")
    var codes_address = Int(labels.codes.unsafe_ptr())
    # Scanpy's refusal of a tested group with fewer than two cells (every method, logreg included)
    var small = codes_first_small_group_of(codes_address, n, k, 2, wanted)
    if small >= 0:
        raise Error("ValueError: rank_genes_groups: could not calculate statistics for group " + labels.label_text(small)
                    + " since it holds fewer than two cells")
    # the fit's cells: every cell, or the tested groups' (gathered once)
    var rows = List[Int32]()
    var sub_codes = List[Int32]()
    var m = n
    var y_codes = codes_address
    if kc != k:
        rank_tested_rows(codes_address, n, remap, rows, sub_codes)
        m = len(rows)
        y_codes = Int(sub_codes.unsafe_ptr())
    var csr = (q[unsafe_offset=_X_DTYPE] & MEMBER_LAYOUT_SPARSE) != 0
    var x_there = not csr and on_device(q[unsafe_offset=_X_DTYPE])
    var block = List[Float32]()
    var x_address = a[unsafe_offset=0]
    if csr:
        block = List[Float32](length=max(m * d, 1), fill=Float32(0))
        var values = List[Float32]()
        var values_at = held.words[2]
        if values_there and held.nnz > 0:
            values = lent_home(held.words[2], held.nnz)
            values_at = Int(values.unsafe_ptr())
        if held.nnz > 0:
            rank_csr_dense(Int(offsets32.unsafe_ptr()), held.words[1], values_at, d,
                           Int(rows.unsafe_ptr()) if kc != k else 0, m, Int(block.unsafe_ptr()))
        _ = len(values)  # read through its address above
        x_address = Int(block.unsafe_ptr())
    elif x_there:
        pass  # (`_logreg_slot`, once the estimator is made)
    elif kc != k:
        block = List[Float32](unsafe_uninit_length=max(m * d, 1))  # every gathered row is written
        # the member refuses a non-finite X itself: the gather's finite flag is not read
        _ = admitted_gather_rows_f32[DType.int32](a[unsafe_offset=0], n, d, Int(rows.unsafe_ptr()), m, Int(block.unsafe_ptr()))
        x_address = Int(block.unsafe_ptr())
    # y: numeric labels in their own form (the fit encodes them: a class_weight dict keyed by group label applies, as
    # the old door's table over the tested labels), TEXT labels as the tested groups' codes with their count
    var y_words = List[UInt64]()
    var y_view = MemberMatrix(y_codes, m, 1, MEMBER_I32)
    var y_classes = kc
    if not labels.is_text():
        # each row's label word from its code: a subset's codes are the tested groups' (0 .. kc-1), mapped back to
        # their class through `tested` (made once, kc words)
        var tested = List[UInt64](capacity=kc)
        for g in range(k):  # small-loop(classes: the tested ones in code order)
            if Int(remap[g]) >= 0:
                tested.append(labels.classes[g])
        y_words = List[UInt64](unsafe_uninit_length=max(m, 1))  # every row's label is written
        var yc = _I32P(unsafe_from_address=y_codes)
        for r in range(m):  # driver-loop: over the fit's cells (one label word each, once per call)
            y_words[r] = tested[Int(yc[unsafe_offset=r])]
        y_view = MemberMatrix(Int(y_words.unsafe_ptr()), m, 1, MEMBER_F64 if labels.kind == _LABELS_FLOAT else MEMBER_I64)
        y_classes = MEMBER_CLASSES_LABELS
    # the estimator: the caller's LogisticRegression cloned (unfitted, its named values), or a default one by name
    var made = _logreg_made(q[unsafe_offset=19])
    var targets = 1 if kc == 2 else kc
    var coef = List[Float32](length=targets * d, fill=Float32(0))
    var warned = MemberNoticeTexts()
    var slots = LentSlots()
    var taken = MemberHandoff()
    try:
        var mask = member_host_mask(made.plan, made.state)
        if (mask & (MEMBER_CAN_EXPORT | MEMBER_CAN_COEF)) != (MEMBER_CAN_EXPORT | MEMBER_CAN_COEF):
            raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg'): the LogisticRegression member "
                        + "does not export its coefficients")
        # RUN: the member's one fit (the C fit's core steps: casts, admission, label encode, FIT) and its coef block
        var call = MemberCall(made.plan.route, made.state)
        call.x = MemberMatrix(x_address, m, d, MEMBER_F32)
        if x_there:
            call.x = _logreg_slot(made, mask, a[unsafe_offset=0], n, d, rows, kc != k, slots, taken, block)
        call.y = y_view
        call.classes = y_classes
        call.weights = MemberMatrix()
        call.flags = 0
        call.fit_output = 0
        var kept = MemberFitKept()
        member_host_fit(made.plan, made.record, call, List[String](), List[SchemaValue](), kept)
        if (mask & MEMBER_CAN_NOTICES) != 0:
            # the plan made by name carries no capability mask (core/member_route_resolve.mojo: resolved with no
            # probe), and core/member_notices.mojo `member_notices_take` asks MEMBER_CAN_NOTICES of it: the kind-exact
            # mask read above goes on a copy, as capi `mojolearn_estimator_notice` renders a state's fit notices (audit
            # w90a-seq: rendered on the kept plan, a member that keeps fit notices would have had every one dropped;
            # LogisticRegression keeps none today). Once per call; a member without notices copies nothing.
            var rendered = made.plan.copy()
            rendered.member.capabilities = mask
            warned = member_notices_render(rendered, made.state)
        var view = member_block_view(made.plan, made.state, MEMBER_BLOCK_COEF)
        if view.cols != d or view.rows != targets or not view.dense_host(MEMBER_F32):
            raise Error("RuntimeError: mojolearn: rank_genes_groups: the LogisticRegression member exported "
                        + String(view.rows) + " x " + String(view.cols) + " coefficients, expected "
                        + String(targets) + " x " + String(d))
        unsafe_memcpy(dest=coef.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=targets * d)
    finally:
        member_state_unmade(made.plan, made.state)
        if taken.given():  # (the rows taken on the device: none for host arrays)
            member_handoff_free(taken)
    slots.keep()  # the lent X's slot lives until the fit returned
    _ = len(block)  # the fit's X, y and row ids live until the fit returned
    _ = len(y_words)
    _ = len(sub_codes)
    _ = len(rows)
    _ = len(offsets32)
    _ = len(held.words)
    # PACK: Scanpy's rows (two groups: ONE row, the first tested group's, scored by coef_[0]); rows in the caller's
    # group order, each group's coef_ row copied into place once (label order, the common case, copies nothing)
    var out_rows = targets
    if targets > 1:
        var moved = False
        for i in range(out_rows):  # small-loop(rows: is the row order the label order)
            if Int(remap[order[i]]) != i:
                moved = True
        if moved:
            var placed = List[Float32](length=targets * d, fill=Float32(0))
            for i in range(out_rows):  # small-loop(rows: one memcpy of d words each)
                unsafe_memcpy(dest=placed.unsafe_ptr().unsafe_offset(i * d), src=coef.unsafe_ptr().unsafe_offset(Int(remap[order[i]]) * d),
                              count=d)
            coef = placed^
    var names_words = List[Int32](length=max(out_rows * n_genes, 1), fill=Int32(0))
    var score_words = List[Float32](length=max(out_rows * n_genes, 1), fill=Float32(0))
    rank_rows_sorted(Int(coef.unsafe_ptr()), out_rows, d, rankby_abs, n_genes, Int(names_words.unsafe_ptr()),
                     Int(score_words.unsafe_ptr()))
    _ = len(coef)
    var group_rows = List[Int](capacity=out_rows)
    for i in range(out_rows):  # small-loop(rows: the group label of each result row)
        group_rows.append(order[i])
    var fields = List[ResultArray]()
    fields.append(_label_field(String("groups"), labels, group_rows))
    fields.append(ResultArray(String("names"), MEMBER_I32, 2, out_rows, n_genes,
                              _bytes_of(Int(names_words.unsafe_ptr()), out_rows * n_genes, 4)))
    fields.append(ResultArray(String("scores"), MEMBER_F32, 2, out_rows, n_genes,
                              _bytes_of(Int(score_words.unsafe_ptr()), out_rows * n_genes, 4)))
    _ = len(names_words)
    _ = len(score_words)
    comptime if HOST_RAN_REPORTS:
        if values_there:
            warned.texts.append(host_ran_text("rank_genes_groups", "the dense layout of a CSR X's tested rows",
                                              "method='logreg' fits dense rows; give a dense X"))
            warned.categories.append(MEMBER_NOTICE_CATEGORY_USER)
    result_notices_append(fields, warned.texts, warned.categories)
    return result_mint(-1, fields^)


def _logreg_slot(made: MemberNamed, mask: Int, address: Int, n: Int, d: Int, rows: List[Int32], some: Bool,
                 mut slots: LentSlots, mut taken: MemberHandoff, mut block: List[Float32]) raises -> MemberMatrix:
    """The fit's X where the n x d float32 X at device `address` lies: its slot, or with `some` the rows `rows` of it
    taken on the device (`taken`, which the caller frees). An estimator whose fit reads host rows is given them (`block`).
    Once per call given an X on the device."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        if (made.plan.route.vendor == VENDOR_METAL or not member_device_x(mask, MEMBER_OP_FIT)
                or not member_handoff_route(made.plan.route)):  # (a Metal context copies no buffer of another)
            var whole = lent_home(address, n * d)
            if not some:
                swap(block, whole)
                return MemberMatrix(Int(block.unsafe_ptr()), n, d, MEMBER_F32)
            block = List[Float32](unsafe_uninit_length=max(len(rows) * d, 1))  # every gathered row is written
            _ = admitted_gather_rows_f32[DType.int32](Int(whole.unsafe_ptr()), n, d, Int(rows.unsafe_ptr()), len(rows),
                                                      Int(block.unsafe_ptr()))
            _ = len(whole)  # read through its address above
            return MemberMatrix(Int(block.unsafe_ptr()), len(rows), d, MEMBER_F32)
        sequence_ctx().synchronize()  # the fit copies the words on its own queue
        var x = MemberHandoff()
        x.store = xp_store_ref(made.plan.route.mode, made.plan.route.vendor)
        x.slot = slots.slot(address, n * d)
        x.rows = n
        x.cols = d
        if not some:
            return x.view()
        var wide = List[Int64](unsafe_uninit_length=len(rows))  # the tested cells' row numbers, over the host's cores
        host_widen_index_i64(Int(rows.unsafe_ptr()), Int(wide.unsafe_ptr()), len(rows))
        taken = member_handoff_rows(x, wide)
        return taken.view()


def _logreg_made(handle: Int) raises -> MemberNamed:
    """The fit's LogisticRegression: a CLONE of the caller's state `handle` (unfitted, from its named values:
    core/member_host_door.mojo `member_host_clone`, the old door's `prep_estimator_clone` then set_params(**kwds)), or,
    with no handle (no **kwds), a default one made by name. The caller frees it. Once per call."""
    if handle != 0:
        var entry = member_state_find(handle)
        if entry[].plan.family != MEMBER_FAMILY_LOGISTIC or not entry[].record.named():
            raise Error("TypeError: rank_genes_groups: method='logreg' fits a mojolearn LogisticRegression; the "
                        + "estimator given is not a LogisticRegression made by name")
        return member_host_clone(entry[].record)
    var index = schema_find(String("LogisticRegression"))
    if index < 0:
        raise Error("ImportError: mojolearn: rank_genes_groups(method='logreg') needs LogisticRegression, which is "
                    + "not in this library's schema")
    return member_host_new_named(index, List[String](), List[SchemaValue]())


def _rank_genes_groups(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`prep_rank_genes_call` (module note): a dense or CSR X, numeric or TEXT labels, `reference` / `groups` as
    numbers (integers exact), TEXT or their spellings; the result dict as a minted RESULT. method='logreg' is
    `_rank_logreg` after the shared admission (labels, X, rows)."""
    var method: Int
    var logreg = False
    if q[unsafe_offset=5] == PREP_FN_RG_WILCOXON:
        method = MARKER_WILCOXON
    elif q[unsafe_offset=5] == PREP_FN_RG_T_TEST:
        method = MARKER_T_TEST
    elif q[unsafe_offset=5] == PREP_FN_RG_T_TEST_OV:
        method = MARKER_T_TEST_OV
    elif q[unsafe_offset=5] == PREP_FN_RG_LOGREG:
        method = MARKER_T_TEST  # unread: the logreg form leaves before the marker program
        logreg = True
    else:
        raise Error("RuntimeError: preprocessing function entry: rank_genes_groups method word " + String(q[unsafe_offset=5]))
    if logreg:
        # the old door's order: reference, then pts, before the labels (origin/main bindings/prep_rank_logreg_door.mojo
        # :89-101); corr_method is checked by its enum, tie_correct changes nothing (no p-values)
        var rest = True
        if a[unsafe_offset=6] != 0 and q[unsafe_offset=15] > 0:
            rest = _text_is(a[unsafe_offset=6], q[unsafe_offset=15], "rest")
        elif q[unsafe_offset=14] == 1 or not isnan(f[unsafe_offset=0]):
            rest = False
        if not rest:
            raise Error("ValueError: rank_genes_groups: method='logreg' fits one multinomial model over the cells and "
                        + "takes no reference group; use reference='rest'")
        if q[unsafe_offset=9] != 0:
            raise Error("ValueError: rank_genes_groups: pts=True is not offered with method='logreg' (Scanpy's logreg "
                        + "returns no pts); use method='wilcoxon' or 't-test' for the fractions")
    elif q[unsafe_offset=19] != 0:
        # Scanpy passes **kwds to LogisticRegression; another method has no use for them (never silently ignored)
        raise Error("TypeError: rank_genes_groups: keyword arguments are passed to LogisticRegression and are read "
                    + "only with method='logreg'; got " + _keywords_text(q[unsafe_offset=19]))
    var bonferroni = q[unsafe_offset=6] == 1
    var tie_correct = q[unsafe_offset=10] != 0
    _labels_vector(q)
    var labels = _encode(a[unsafe_offset=1], q[unsafe_offset=3], q[unsafe_offset=2])
    var k = labels.count()
    var reference = -1
    # reference: TEXT (address 6: 'rest' or a text label), an integer (exact, ints 13 / 14), else the float word
    # (NaN: 'rest'), in the door's order (before the group count)
    if a[unsafe_offset=6] != 0 and q[unsafe_offset=15] > 0:
        if not _text_is(a[unsafe_offset=6], q[unsafe_offset=15], "rest"):
            reference = _group_of_text(labels, a[unsafe_offset=6], q[unsafe_offset=15])
            if reference < 0:
                raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    elif q[unsafe_offset=14] == 1:
        reference = _group_of_int(labels, Int64(q[unsafe_offset=13]))
        if reference < 0:
            raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    elif not isnan(f[unsafe_offset=0]):
        reference = _group_of(labels, f[unsafe_offset=0])
        if reference < 0:
            raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    if k < 2:
        raise Error("ValueError: rank_genes_groups: groupby must hold at least two different labels")
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    # X: a CSR descriptor (the door's `_SpX` CSR branch: offsets, columns, values admitted once, the structure
    # checked once in the door's words) or dense float32 rows
    var csr = (q[unsafe_offset=12] & MEMBER_LAYOUT_SPARSE) != 0
    var held = MemberCsr()
    var offsets32 = List[Int32]()
    var grouped = HomeSparse()  # (made for a lent CSC or COO matrix only)
    var values_there = csr and sparse_values_lent(a[unsafe_offset=0])
    if csr:
        var x_at = a[unsafe_offset=0]
        if values_there and Int(fn_lent[DType.int64](x_at, 1)[0]) != SPARSE_CSR:
            x_at = grouped.address_of(x_at)  # grouped by row on the host: its values come home
            values_there = False
        held = member_csr_admit(MemberMatrix(x_at, n, d, q[unsafe_offset=12]), "rank_genes_groups")
        member_csr_offsets_check(held, "rank_genes_groups")
        if held.nnz > _I32_MAX:
            raise Error("ValueError: rank_genes_groups: X holds " + String(held.nnz) + " stored entries; its offsets"
                        + " are int32 words (at most " + String(_I32_MAX) + ")")
        var structure = csr_structure_code_of[DType.int64, DType.int32](held.words[0], held.words[1], n, d,
                                                                         held.nnz)
        if structure != CSR_STRUCTURE_OK:
            raise Error("ValueError: " + csr_structure_words(structure, n, d, held.nnz))
        offsets32 = _offsets_i32(held, n)
    if q[unsafe_offset=2] != n:
        raise Error("ValueError: rank_genes_groups: X has " + String(n) + " rows but groupby has " + String(q[unsafe_offset=2])
                    + " labels")
    if d < 1:
        raise Error("ValueError: rank_genes_groups: X must have at least one gene (column)")
    var ko = marker_rows_out(k, reference)
    var n_genes = d
    if q[unsafe_offset=7] >= 1:
        n_genes = min(q[unsafe_offset=7], d)
    var rankby_abs = q[unsafe_offset=8] != 0
    if logreg:
        var word = _rank_logreg(a, q, labels, held, offsets32, n, d, n_genes, rankby_abs, values_there)
        _ = grouped^  # its values are the admitted CSR's: read by the call above
        return word
    var want_pts = q[unsafe_offset=9] != 0
    # the result rows kept, in Scanpy's order (the door's, file bindings/prep_markers_native_door.mojo:132-177)
    var keep = List[Int]()
    var pts_rows = List[Int]()
    var in_order = True
    var seen = List[Bool]()
    # groups: numbers (address 5; int64 words when ints 17 is 1), TEXT labels joined by "\x1f" (address 7), or 'all'
    if not _subset_given(a, q):
        for j in range(ko):  # small-loop(rows: the result rows)
            keep.append(j)
        if want_pts:
            for g in range(k):  # small-loop(classes: every group is a pts group, the reference too)
                pts_rows.append(g)
    else:
        # the subset's groups, each once, in the caller's order (`_subset_found`, one body with method='logreg')
        var subset = _subset_found(a, q, labels)
        seen = List[Bool](length=k, fill=False)
        for i in range(len(subset)):  # small-loop(the subset's groups, in the caller's order)
            var found = subset[i]
            seen[found] = True
            pts_rows.append(found)
            if found != reference:
                var j = found if reference < 0 or found < reference else found - 1
                if len(keep) > 0 and j < keep[len(keep) - 1]:
                    in_order = False
                keep.append(j)
        if reference >= 0 and not seen[reference]:
            pts_rows.append(reference)
        if len(keep) == 0:
            raise Error("ValueError: rank_genes_groups: groups leaves no group to test (the reference is "
                        + "not tested)")
        if reference >= 0:
            seen[reference] = True
    var small = codes_first_small_group_of(Int(labels.codes.unsafe_ptr()), n, k, 2, seen)
    if small >= 0:
        raise Error("ValueError: rank_genes_groups: could not calculate statistics for group " + labels.label_text(small)
                    + " since it holds fewer than two cells")
    var kept = len(keep)
    # RUN: ONE program; X's owners first (dense: owner 0; CSR: indptr 0, indices 1, data 2), then the codes (the
    # door's `x.own(fin)` then `fin.own(codes)`)
    var prog = EncProgram(xprep_r3("work"))
    var owners = List[Int]()
    var xin = SpInput(n, d, False, 0, -1, -1, -1, 0)
    if csr:
        owners = [Int(offsets32.unsafe_ptr()), held.words[1], held.words[2], Int(labels.codes.unsafe_ptr())]
        xin = SpInput(n, d, True, -1, 0, 1, 2, held.nnz)
    else:
        owners = [a[unsafe_offset=0], Int(labels.codes.unsafe_ptr())]
    var codes_owner = len(owners) - 1
    var final_plan = marker_stage(prog, MarkerRun(xin^, k, reference, codes_owner, method, tie_correct, bonferroni,
                                                  rankby_abs, want_pts))
    # X's words lent on the device: owner 0 of a dense X, the values (owner 2) of a CSR one
    var lent = FnProgLent()
    if csr:
        if values_there and held.nnz > 0:
            lent.source(2, held.words[2], held.nnz)
    elif on_device(q[unsafe_offset=_X_DTYPE]) and n * d > 0:
        lent.source(0, a[unsafe_offset=0], n * d)
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, owners, lent.sources, lent.kept)
    lent.slots.keep()  # read by the run above
    _ = len(labels.codes)  # read by the run above
    _ = len(offsets32)  # the CSR's words are read by the run above
    _ = len(held.words)  # the admitted CSR's converted vectors live past the run
    var came_home = len(grouped.words) > 0
    _ = grouped^  # its values are the admitted CSR's: read by the run above
    var arena = ran.address()
    var names_at = final_plan.names
    var total = ko * d
    var pv64 = List[Float64](length=max(total, 1), fill=0.0)
    var adj64 = List[Float64](length=max(total, 1), fill=0.0)
    # the kept rows' p-values only (care-series: a `groups` subset's other rows were computed and dropped); the
    # adjustment of a kept row is over all d genes, as before
    marker_pvalues_rows(arena, names_at + total, names_at + 2 * total, keep, d, method == MARKER_WILCOXON,
                        bonferroni, _F64P(unsafe_from_address=Int(pv64.unsafe_ptr())),
                        _F64P(unsafe_from_address=Int(adj64.unsafe_ptr())))
    # PACK
    var block = total
    if kept != ko or n_genes != d or not in_order:
        marker_compact_rows(arena + 4 * names_at, 5, ko, d, keep, n_genes, in_order)
        block = kept * n_genes
    var group_rows = List[Int](capacity=max(kept, 1))
    for i in range(kept):  # small-loop(rows: the group of each result row)
        var j = keep[i]
        group_rows.append(j if reference < 0 or j < reference else j + 1)
    var fields = List[ResultArray]()
    fields.append(_label_field(String("groups"), labels, group_rows))
    fields.append(ResultArray(String("names"), MEMBER_I32, 2, kept, n_genes, _bytes_of(arena + 4 * names_at, block, 4)))
    fields.append(ResultArray(String("scores"), MEMBER_F32, 2, kept, n_genes,
                              _bytes_of(arena + 4 * (names_at + block), block, 4)))
    fields.append(ResultArray(String("pvals"), MEMBER_F64, 2, kept, n_genes, _f64_rows(pv64, d, keep, n_genes)))
    fields.append(ResultArray(String("pvals_adj"), MEMBER_F64, 2, kept, n_genes, _f64_rows(adj64, d, keep, n_genes)))
    fields.append(ResultArray(String("logfoldchanges"), MEMBER_F32, 2, kept, n_genes,
                              _bytes_of(arena + 4 * (names_at + 4 * block), block, 4)))
    if want_pts:
        var np_ = len(pts_rows)
        var pts_sorted = True
        for i in range(1, np_):  # small-loop(the pts groups: whether they ascend)
            if pts_rows[i] < pts_rows[i - 1]:
                pts_sorted = False
        marker_compact_rows(arena + 4 * final_plan.pts, 2, k, d, pts_rows, d, pts_sorted)
        fields.append(ResultArray(String("pts"), MEMBER_F32, 2, np_, d, _bytes_of(arena + 4 * final_plan.pts, np_ * d, 4)))
        fields.append(_label_field(String("pts_groups"), labels, pts_rows))
        if reference < 0:
            fields.append(ResultArray(String("pts_rest"), MEMBER_F32, 2, np_, d,
                                      _bytes_of(arena + 4 * (final_plan.pts + np_ * d), np_ * d, 4)))
    _ = ran^  # read above
    comptime if HOST_RAN_REPORTS:
        # (lane w925: the p-values, one a kept group and gene, were finished on the host without a word)
        var said: List[String] = [host_ran_text("rank_genes_groups", "the p-values and their adjustment",
                                                "they are float64 numbers worked out from the scores the device ranked")]
        var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
        if came_home:
            said.append(host_ran_text("rank_genes_groups", String(SPARSE_GROUPING_PART), String(SPARSE_GROUPING_WHY)))
            kinds.append(MEMBER_NOTICE_CATEGORY_USER)
        result_notices_append(fields, said, kinds)
    return result_mint(-1, fields^)


# ---------------------------------------------------------------- 8-15 the function forms (lane w520-s5)


@always_inline
def _flag(word: Int) -> SchemaValue:
    """A truthy word as the BOOL value a class's constructor reads."""
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if word != 0 else 0.0, String(""))


@always_inline
def _int_value(word: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(word), String(""))


@always_inline
def _text_value(text: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text.copy())


def _pair(address: Int, low: Float64, high: Float64) -> List[Float64]:
    """A (min, max) pair lent by address (two float64 words); not given (address 0): the function's default."""
    if address != 0:
        return fn_numbers(address, 2)
    var pair: List[Float64] = [low, high]
    return pair^


def _given_int(q: _IntP, slot: Int, flag_slot: Int) -> SchemaValue:
    """An int-or-None param: its int word when its given flag is set, else None."""
    if fn_given(q, flag_slot):
        return _int_value(q[unsafe_offset=slot])
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _normalize_lines(a: _IntP, q: _IntP) raises -> Int:
    """normalize(return_norm=True) or normalize(axis=0): the normalized rows, or columns (int 14 is 0), at address 2, and, asked
    for (int 6), the norm each was divided by (1 for a line of zeros, as scikit-learn returns it), a field of the RESULT.
    Both come from the ONE stage of Normalizer (x_prep/transform.mojo `normalize_unit`), which writes the divisor beside the
    row; the columns are its rows in the transpose, which the program makes before the stage and undoes after it. An answer
    without a dst is a field of the RESULT, on the device when X is lent there.

    CARE: once per call: the finite test Normalizer's own admission makes, one program of one to three stages."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var columns = q[unsafe_offset=_AXIS] == 0
    var asked = q[unsafe_offset=6] != 0
    var lines = d if columns else n
    var words = n * d
    var there = on_device(q[unsafe_offset=_X_DTYPE])
    var finite: Bool
    if there:
        finite = (lent_marks(sequence_ctx(), a[unsafe_offset=0], words) & (LENT_NAN | LENT_INFINITE)) == 0
    else:
        finite = host_all_finite_f32(_F32P(unsafe_from_address=a[unsafe_offset=0]), words)
    if not finite:
        raise Error("ValueError: " + admitted_finite_wording(String("Normalizer"), "X"))
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var x = enc_input(prog, words, 0)
    var source = x
    if columns:
        source = prog.work(words)
        prep_program_stage(prog.program, OP_TRANSPOSE, words, x, n, d, source)
    var rows_at = prog.alloc(words)
    var norms_at = prog.alloc(lines)
    var normed = prog.work(words) if columns else rows_at
    prep_program_stage(prog.program, OP_NORMALIZE, lines, source, lines, words // lines, q[unsafe_offset=10], normed, norms_at)
    if columns:
        prep_program_stage(prog.program, OP_TRANSPOSE, words, normed, d, n, rows_at)
    var fields = FnResult([String("X_tr"), String("norms")], [FN_F32, FN_F32])
    var lent = FnProgLent()
    if there:
        lent.source(0, a[unsafe_offset=0], words)
    var rows_to = a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else lent.answer(fields, 0, [n, d], rows_at)
    var norms_to = lent.answer(fields, 1, [lines], norms_at) if asked else 0
    var ran = lent.run(fn_select_plan().route, prog, owners, fields)
    lent.land(ran, rows_at, rows_to, words)
    if asked:
        lent.land(ran, norms_at, norms_to, lines)
    _ = ran^  # read above
    return fields.mint()


def _form(operation: Int, a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """scikit-learn's preprocessing function forms (core/schema/functions/preprocessing.json): the class the function
    names, made BY NAME with the function's settings (core/estimator_form.mojo `EstimatorForm`, the one helper of every
    estimator function form: the class's own construction and refusals through the C functions), then ONE fit with
    fit_output TRANSFORM writing X's transform into the caller's n x d float32 dst (address 2), then the state freed.
    ONE BODY: the same member, the same words as Class(...).fit_transform(X); no copy of any transformer's math here.

    The request (PREP_FN_* layout): addresses 0 X (float32 n x d), 2 the dst (float32 n x d), 4 a (min, max) pair
    (minmax_scale's feature_range, robust_scale's quantile_range: two float64 words); ints 0 n, 1 d, 5 the first flag
    (with_mean, with_centering, standardize, ignore_implicit_zeros), 6 the second (with_std, with_scaling),
    7 unit_variance / n_quantiles, 8 random_state (its given flag ints 9), 10 the spelling's code (normalize's norm,
    power_transform's method, quantile_transform's output_distribution), 11 subsample (its given flag ints 13), 14 the
    axis (the forms that have one: the class works along 0, Normalizer along 1; the other: `_form_turned`,
    `_normalize_lines`); floats 0 binarize's threshold.

    CARE: once per call: one construction, one fit (the class's own program, parallel inside), one free; nothing per
    row or element here. State: none kept (made and freed in the call)."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var turned = q[unsafe_offset=_AXIS] == (0 if operation == PREP_FN_NORMALIZE else 1)
    if operation == PREP_FN_NORMALIZE and (q[unsafe_offset=6] != 0 or turned) and n * d > 0:
        return _normalize_lines(a, q)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var name = String("")
    var public = String("")
    if operation == PREP_FN_SCALE:
        name = String("StandardScaler")
        public = String("scale")
        keys.append(String("with_mean"))
        values.append(_flag(q[unsafe_offset=5]))
        keys.append(String("with_std"))
        values.append(_flag(q[unsafe_offset=6]))
    elif operation == PREP_FN_MINMAX_SCALE:
        name = String("MinMaxScaler")
        public = String("minmax_scale")
        keys.append(String("feature_range"))
        values.append(SchemaValue(_pair(a[unsafe_offset=4], 0.0, 1.0)))
    elif operation == PREP_FN_MAXABS_SCALE:
        name = String("MaxAbsScaler")
        public = String("maxabs_scale")
    elif operation == PREP_FN_ROBUST_SCALE:
        name = String("RobustScaler")
        public = String("robust_scale")
        keys.append(String("with_centering"))
        values.append(_flag(q[unsafe_offset=5]))
        keys.append(String("with_scaling"))
        values.append(_flag(q[unsafe_offset=6]))
        keys.append(String("quantile_range"))
        values.append(SchemaValue(_pair(a[unsafe_offset=4], 25.0, 75.0)))
        keys.append(String("unit_variance"))
        values.append(_flag(q[unsafe_offset=7]))
    elif operation == PREP_FN_NORMALIZE:
        name = String("Normalizer")
        public = String("normalize")
        var code = q[unsafe_offset=10]
        keys.append(String("norm"))
        values.append(_text_value(String("l1") if code == 0 else (String("max") if code == 2 else String("l2"))))
    elif operation == PREP_FN_BINARIZE:
        name = String("Binarizer")
        public = String("binarize")
        keys.append(String("threshold"))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, f[unsafe_offset=0], String("")))
    elif operation == PREP_FN_POWER_TRANSFORM:
        name = String("PowerTransformer")
        public = String("power_transform")
        keys.append(String("method"))
        values.append(_text_value(String("box-cox") if q[unsafe_offset=10] == 1 else String("yeo-johnson")))
        keys.append(String("standardize"))
        values.append(_flag(q[unsafe_offset=5]))
    else:
        name = String("QuantileTransformer")
        public = String("quantile_transform")
        keys.append(String("n_quantiles"))
        values.append(_int_value(q[unsafe_offset=7]))
        keys.append(String("output_distribution"))
        values.append(_text_value(String("normal") if q[unsafe_offset=10] == 1 else String("uniform")))
        keys.append(String("ignore_implicit_zeros"))
        values.append(_flag(q[unsafe_offset=5]))
        keys.append(String("subsample"))
        values.append(_given_int(q, 11, 13))
        keys.append(String("random_state"))
        values.append(_given_int(q, 8, 9))
    if turned:
        if n * d > 0:
            return _form_turned(operation, a, on_device(q[unsafe_offset=_X_DTYPE]), n, d, name, public, keys, values)
        n = d  # (no element: the class refuses the transpose's shape in its words)
        d = q[unsafe_offset=0]
    if on_device(q[unsafe_offset=_X_DTYPE]) and n * d > 0:
        return _form_there(operation, a, n, d, name, public, keys, values)
    # lane w520-s3a: the one helper every estimator function form uses (core/estimator_form.mojo: made, fitted and
    # freed through the library's own C functions, so a form compiled into a unit reaches no host door either)
    var form = EstimatorForm(name, public, keys, values)
    form.fit(MemberMatrix(a[unsafe_offset=0], n, d, MEMBER_F32), MemberMatrix(), MemberMatrix(), MEMBER_OP_TRANSFORM,
             MemberMatrix(a[unsafe_offset=2], n, d, MEMBER_F32), List[String](), List[SchemaValue]())
    return 0


def _fused_past(operation: Int, words: Int) -> Bool:
    """MaxAbsScaler and RobustScaler fuse their fit and apply stages below their own word limit; an X past it takes the class's
    ordinary fit."""
    return ((operation == PREP_FN_MAXABS_SCALE and words >= MAXABS_FUSED_LIMIT)
            or (operation == PREP_FN_ROBUST_SCALE and words >= ROBUST_FUSED_LIMIT))


def _turn(source: Int, slot: Int, rows: Int, cols: Int, to: Int, kept: Int) raises:
    """The transpose of the rows x cols float32 words at host address `source`, or in slot `slot` (-1: none), at host address
    `to`, or in slot `kept` (-1: none): one program of one stage, a unit an element."""
    var words = rows * cols
    var prog = EncProgram(xprep_r3("work"))
    var x = enc_input(prog, words, 0)
    var turned = prog.alloc(words)
    prep_program_stage(prog.program, OP_TRANSPOSE, words, x, rows, cols, turned)
    var stays = List[Int]()
    if kept >= 0:
        stays = [turned, words, kept]
    var ran = fn_prog_run_kept(fn_select_plan().route, prog, [source], [slot], stays)
    if kept < 0:
        _copy_f32(ran.address() + 4 * turned, to, words)
    _ = ran^  # read above


def _form_turned(operation: Int, a: _IntP, lent: Bool, n: Int, d: Int, name: String, public: String, keys: List[String],
                 values: List[SchemaValue]) raises -> Int:
    """`_form` along the other axis (scikit-learn's axis=1 of the scalers and of quantile_transform): the class's
    fit_transform of X's transpose, transposed. On a GPU column the transpose, the class's stages and the transpose back run
    where the words lie, in device memory this call owns: X goes there once (`lent`: it lies there) and the answer comes home
    once, or stays, a field of the RESULT (address 2 is 0). An X past the fused limit (`_fused_past`) comes to the host for
    the class's ordinary fit, as in `_form_there`. Once per call that asks for the other axis."""
    var words = n * d
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var x = List[Float32](length=words, fill=Float32(0))
        var y = List[Float32](length=words, fill=Float32(0))
        _turn(a[unsafe_offset=0], -1, n, d, Int(x.unsafe_ptr()), -1)
        var form = EstimatorForm(name, public, keys, values)
        form.fit(MemberMatrix(Int(x.unsafe_ptr()), d, n, MEMBER_F32), MemberMatrix(), MemberMatrix(), MEMBER_OP_TRANSFORM,
                 MemberMatrix(Int(y.unsafe_ptr()), d, n, MEMBER_F32), List[String](), List[SchemaValue]())
        _turn(Int(y.unsafe_ptr()), -1, d, n, a[unsafe_offset=2], -1)
        _ = len(x) + len(y)  # read through their addresses above
        return 0
    else:
        var fields = FnResult([String("X_tr")], [FN_F32])
        var own = LentAnswers(True)  # the two transposes' device words: freed with this value, never handed over
        var answers = LentAnswers(True)
        var x_at = own.make("X", FN_F32, [d, n], 4 * words, 0)
        var slots = LentSlots()
        var x = slots.slot(x_at, words)
        _turn(a[unsafe_offset=0], slots.slot(a[unsafe_offset=0], words) if lent else -1, n, d, 0, x)
        var home = List[Float32]()
        var y_at = 0
        var y = -1
        if _fused_past(operation, words):
            var turned = lent_home(x_at, words)
            home = List[Float32](length=words, fill=Float32(0))
            y_at = Int(home.unsafe_ptr())
            var form = EstimatorForm(name, public, keys, values)
            form.fit(MemberMatrix(Int(turned.unsafe_ptr()), d, n, MEMBER_F32), MemberMatrix(), MemberMatrix(),
                     MEMBER_OP_TRANSFORM, MemberMatrix(y_at, d, n, MEMBER_F32), List[String](), List[SchemaValue]())
            _ = len(turned)  # read by the fit through its address
        else:
            y_at = own.make("Y", FN_F32, [d, n], 4 * words, 0)
            y = slots.slot(y_at, words)
            _class_there(operation, x_at, x, y, y_at, d, n, name, public, keys, values)
        if a[unsafe_offset=2] != 0:
            _turn(y_at, y, d, n, a[unsafe_offset=2], -1)
        else:
            var to = answers.alloc(fields, 0, [n, d])
            _turn(y_at, y, d, n, 0, slots.slot(to, words))
            var ctx = sequence_ctx()
            publish_words(ctx, to, words, FN_F32)
            ctx.synchronize()
        _ = len(home)  # read by the last program through its address
        slots.keep()  # the views of every device word above: past the runs
        answers.give(fields)
        _ = own^  # (the words the slots view: past the slots' last reader)
        return fields.mint()


def _class_there(operation: Int, address: Int, x: Int, kept: Int, to: Int, n: Int, d: Int, name: String, public: String,
                 keys: List[String], values: List[SchemaValue]) raises:
    """The class made by name, its fit_transform of the n x d words in slot `x` (at device `address`) into slot `kept`, or
    (-1) to host address `to`, and its state freed: StandardScaler and MinMaxScaler by their own hand-off form
    (`_scaler_there`), the others by their fit programs (`_programs_there`)."""
    var index = schema_find(name)
    if index < 0:
        raise Error("ImportError: mojolearn: " + public + " needs " + name + ", which is not in this library's schema")
    var made = member_host_new_named(index, keys, values)
    try:
        if operation == PREP_FN_SCALE or operation == PREP_FN_MINMAX_SCALE:
            _scaler_there(made, x, kept, to, n, d)
        else:
            member_host_fit_checks(made.record, MEMBER_OP_FIT)
            _programs_there(operation, made, address, x, kept, to, n, d)
    finally:
        member_state_unmade(made.plan, made.state)


def _form_there(operation: Int, a: _IntP, n: Int, d: Int, name: String, public: String, keys: List[String],
                values: List[SchemaValue]) raises -> Int:
    """`_form` of an X lent on the device (lane w925): the class made by name as there (its construction and its
    refusals), then its fit_transform where X lies: StandardScaler and MinMaxScaler by their own hand-off form
    (`_scaler_there`), the others by their fit programs with the affine or apply stage behind them (`_programs_there`).
    The transform stays on the device, a field of the RESULT returned, or is written to the caller's memory (address 2)
    and 0 returned. MaxAbsScaler and RobustScaler fuse the two stages below their own word limit; an X past it comes to
    the host for the class's ordinary fit. Once per call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var fields = FnResult([String("X_tr")], [FN_F32])
        if _fused_past(operation, n * d):
            var home = lent_home(a[unsafe_offset=0], n * d)
            var to = a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else fields.alloc(0, [n, d])
            var form = EstimatorForm(name, public, keys, values)
            form.fit(MemberMatrix(Int(home.unsafe_ptr()), n, d, MEMBER_F32), MemberMatrix(), MemberMatrix(),
                     MEMBER_OP_TRANSFORM, MemberMatrix(to, n, d, MEMBER_F32), List[String](), List[SchemaValue]())
            _ = len(home)  # read by the fit through its address
            return fields.mint()
        var slots = LentSlots()
        var answers = LentAnswers(True)
        var there = a[unsafe_offset=2] == 0
        var x = slots.slot(a[unsafe_offset=0], n * d)
        var to = answers.alloc(fields, 0, [n, d]) if there else a[unsafe_offset=2]
        var kept = slots.slot(to, n * d) if there else -1
        _class_there(operation, a[unsafe_offset=0], x, kept, to, n, d, name, public, keys, values)
        if there:
            var ctx = sequence_ctx()
            publish_words(ctx, to, n * d, FN_F32)
            ctx.synchronize()
        slots.keep()  # the views of X and of the answer: past the runs
        answers.give(fields)
        return fields.mint()


def _scaler_there(made: MemberNamed, x: Int, kept: Int, to: Int, n: Int, d: Int) raises:
    """StandardScaler / MinMaxScaler fit_transform with X in slot `x`, its transform in slot `kept`, or (-1) in the
    caller's memory at `to`: the member's hand-off form (preprocessing/scaler_member.mojo `_rows_for`), which a Pipeline
    of device steps runs. Its queue is the session's (core/session_queue.mojo PREPROCESSING_CTX_SLOT; lane w999), so X is
    read where it lies, after what wrote it, with no wait; the answer is complete when it returns."""
    var call = MemberCall(made.plan.route, made.state)
    call.x = MemberMatrix(x, n, d, MEMBER_F32)
    call.x.home = MEMBER_HOME_HANDOFF
    call.dst = MemberMatrix(kept if kept >= 0 else to, n, d, MEMBER_F32)
    if kept >= 0:
        call.dst.home = MEMBER_HOME_HANDOFF
    call.fit_output = MEMBER_OP_TRANSFORM
    var fitted = MemberFitKept()
    member_host_fit(made.plan, made.record, call, List[String](), List[SchemaValue](), fitted)


def _own_floats(mut prog: EncProgram, offset: Int, var values: List[Float32]):
    """The program's own float words at arena `offset`, which a fit's plan placed: the program keeps them past its run."""
    prog.inputs.append(XprepInput(offset, len(values), Int(values.unsafe_ptr()), -1))
    prog.consts_f.append(values^)


def _programs_there(operation: Int, made: MemberNamed, address: Int, x: Int, kept: Int, to: Int, n: Int, d: Int) raises:
    """fit_transform of MaxAbsScaler, RobustScaler, Normalizer, Binarizer, PowerTransformer or QuantileTransformer over an
    X in slot `x` (its words at device `address`), the answer in slot `kept` or (-1) in the caller's memory at `to`: ONE
    program, the class's own fit stages (the builders its member calls, x_prep/prep_member.mojo) and its own apply stage
    reading the fitted words where the fit left them. `made`: the class made by name, whose parameter words these are.
    Run as every other lent program is (x_prep/fn_prog_run.mojo `fn_prog_run_kept`), on the class's route."""
    ref w = made.record.words
    var route = made.plan.route
    var route_scratch = (route.flags & (PREP_ROUTE_OUT | PREP_ROUTE_SCRATCH)) != 0
    var words = n * d
    var prog = EncProgram(False)
    prog.inputs.append(XprepInput(0, words, 0, 0))  # X, owner 0: read from its slot
    prog.host = words
    var dest: Int
    var refuse = -1  # maxabs: the column maxima; Box-Cox: the column minima
    if operation == PREP_FN_NORMALIZE:
        if (lent_marks(sequence_ctx(), address, words) & (LENT_NAN | LENT_INFINITE)) != 0:
            raise Error(admitted_finite_wording(String("Normalizer"), "X"))
        dest = prog.alloc(words)
        prep_program_stage(prog.program, OP_NORMALIZE, n, 0, n, d, Int(w[1]), dest)
    elif operation == PREP_FN_BINARIZE:
        var threshold = prog.put_floats([w[1]])
        dest = prog.alloc(words)
        prep_program_stage(prog.program, OP_BINARIZE, words, 0, words, threshold, dest)
    elif operation == PREP_FN_MAXABS_SCALE:
        var plan = maxabs_fit_plan(n, d, w[2] != 0.0, True, route_scratch)
        maxabs_fit_program(prog.program, plan, len(w) > 3 and w[3] != 0.0)
        prog.host = plan.host
        prog.scratch_size = plan.scratch
        dest = plan.dest
        refuse = plan.ma
    elif operation == PREP_FN_ROBUST_SCALE:
        var plan = robust_fit_plan(n, d, w[8] != 0.0, w[6] != 0.0, True, route_scratch)
        var fractions = List[Float32](length=3, fill=Float32(0))
        robust_fill_fractions(_F32P(unsafe_from_address=Int(fractions.unsafe_ptr())), w[3], w[4])
        _own_floats(prog, plan.fractions, fractions^)
        robust_fit_program(prog.program, plan, w[5] != 0.0, w[1] != 0.0, w[2] != 0.0)
        prog.host = plan.host
        prog.scratch_size = plan.scratch
        dest = plan.dest
    else:
        var layout = PrepLayout(words, w[7] != 0.0)
        if operation == PREP_FN_QUANTILE_TRANSFORM:
            var rows = n
            var xo = 0
            var subsample = Int(w[3])
            if subsample >= 0 and n > subsample:
                rows = subsample
                var order = layout.work_words(rows)
                xo = layout.work_words(rows * d)
                var so = layout.alloc(2)
                var seeds: List[Int32] = [bitcast[DType.int32](UInt32(Int(w[4]))), bitcast[DType.int32](UInt32(Int(w[5])))]
                prog.inputs.append(XprepInput(so, 2, Int(seeds.unsafe_ptr()), -1))
                prog.consts_i.append(seeds^)  # (kept by the program past its run)
                prep_program_stage(prog.program, OP_PERM_ROWS, rows, so, n, order)
                prep_program_stage(prog.program, OP_RGATHER, rows * d, 0, d, order, xo)
            var nq = max(1, min(Int(w[2]), rows))
            var placed = _quantile_program(prog.program, layout, Int(w[6]), xo, rows, d, nq)
            _own_floats(prog, placed[1], [Float32(nq - 1)])
            dest = layout.alloc(words)
            prep_program_stage(prog.program, OP_QT_APPLY, words, 0, n, d, placed[2], nq, placed[0], 1 if w[1] != 0.0 else 0, dest)
        else:
            var method = Int(w[1])
            var standardize = w[2] != 0.0
            var placed = _power_program(prog.program, layout, Int(w[3]), Int(w[4]), w[5] != 0.0, w[6] != 0.0, n, d, method,
                                        standardize)
            var anchored = placed[6] and standardize
            dest = layout.alloc(words)
            prep_program_stage(prog.program, OP_PT_APPLY, words, 0, n, d, placed[1], method, placed[4] if standardize else -1,
                               placed[5] if standardize else -1, dest, placed[2] if anchored else -1,
                               placed[3] if anchored else -1)
            if method == 1:
                refuse = placed[0] + 3 * d
        prog.host = layout.host
        prog.scratch_size = layout.scratch
        _place_scratch(prog.program, layout.host)
    var stays = List[Int]()
    if kept >= 0:
        stays = [dest, words, kept]
    var ran = fn_prog_run_kept(route, prog, [address], [x], stays)
    _ = prog^  # its own words are read by the run through their addresses
    var ap = _F32P(unsafe_from_address=ran.address())
    if operation == PREP_FN_MAXABS_SCALE:
        maxabs_fit_refuse(ap.unsafe_offset(refuse), d)
    elif refuse >= 0:
        for j in range(d):  # driver-loop: over the per-column minima (feature metadata)
            if ap[unsafe_offset=refuse + j] <= 0:
                raise Error("ValueError: mojolearn: The Box-Cox transformation can only be applied to strictly positive data")
    if kept < 0:
        _copy_f32(ran.address() + 4 * dest, to, words)
    _ = ran^  # read above


# ---------------------------------------------------------------- 16 label_binarize, 17 add_dummy_feature (lane w520-s5a)
#: x_prep op ids (x_prep/units.mojo): the categories' lookup, the code remap, LabelBinarizer's binarize, the NaN fill,
#: the row concat
comptime _OP_LOOKUP = 7
comptime _OP_FILL = 24
comptime _OP_LABEL_BINARIZE = 51
comptime _OP_REMAP_CODES = 89
comptime _OP_HCAT = 140


def _label_binarize(a: _IntP, q: _IntP) raises -> Int:
    """scikit-learn's label_binarize(y, *, classes, neg_label=0, pos_label=1, sparse_output=False) on LabelBinarizer's
    one body (x_prep/prims.mojo `label_binarize_unit`, the op LabelBinarizer's transform runs) with ONE difference, a
    parameter of that body: the codes index the classes in the CALLER's order (LabelBinarizer's are its sorted
    classes_). Three stages of one program: each y found among the classes sorted by the encoders' total order
    (`lookup_unit`, the encoders' category lookup), its sorted index mapped to the caller's position (`remap_codes_unit`;
    a label in no class stays -1, a row of neg_label), then pos_label where the code is the column, else neg_label: one
    column (the last class given) for at most two classes, else one per class in the caller's order. Int32 out; with
    sparse_output the entries that are not zero, as a CSR matrix ("Y.data" .. "Y.shape").

    The request: addresses 0 y (float32 n), 1 classes (float32 k); ints 0 n, 1 k, 5 neg_label, 6 pos_label, 7
    sparse_output.
    CARE: once per call: a sort of the k classes on the host (class metadata, never the rows) and one program; every
    row and element is a stage's unit."""
    var n = q[unsafe_offset=0]
    var k = q[unsafe_offset=1]
    var neg = q[unsafe_offset=5]
    var pos = q[unsafe_offset=6]
    if n <= 0:
        raise Error("ValueError: y has 0 samples: array([], dtype=float32)")
    if neg >= pos:
        raise Error("ValueError: neg_label=" + String(neg) + " must be strictly less than pos_label=" + String(pos) + ".")
    var sparse = q[unsafe_offset=7] != 0
    if sparse and (pos == 0 or neg != 0):
        raise Error("ValueError: Sparse binarization is only supported with non zero pos_label and zero neg_label, got "
                    + "pos_label=" + String(pos) + " and neg_label=" + String(neg))
    if k <= 0:
        raise Error("ValueError: label_binarize: classes holds no class")
    # the classes in the encoders' order (canonical words: -0.0 as +0.0, one NaN; `key`), each with its position in
    # the caller's list: an insertion sort over the k classes (class metadata, once per call); classes lent on the device
    # (ints 3 their dtype word) are put in that order there
    var classes_there = on_device(q[unsafe_offset=_Y_DTYPE])
    var src = _F32P(unsafe_from_address=a[unsafe_offset=1])
    var words = List[Float32](capacity=k)
    var place = List[Int](capacity=k)
    for c in range(0 if classes_there else k):  # driver-loop: over the classes given (their canonical words, once per call)
        var w = canon(ftz(src[unsafe_offset=c]))
        var at = len(words)
        words.append(w)
        place.append(c)
        while at > 0 and key(words[at - 1]) > key(w):  # small-loop(one class's place among those sorted before it)
            words[at] = words[at - 1]
            place[at] = place[at - 1]
            at -= 1
        words[at] = w
        place[at] = c
    var table = List[Float64](capacity=k)
    var order = List[Float64](capacity=k)
    for s in range(len(words)):  # driver-loop: over the sorted classes (their words and caller positions)
        table.append(Float64(words[s]))
        order.append(Float64(place[s]))
    var binary = k <= 2
    var width = 1 if binary else k
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var yo = enc_input(prog, n, 0)
    var lent = FnProgLent()
    var rooms = LentAnswers(True)  # (the lent classes' two lists; nothing for host ones)
    var u: Int
    var remap: Int
    if classes_there:
        var table_at = 0
        var order_at = 0
        lent_class_order(rooms, a[unsafe_offset=1], k, table_at, order_at)
        owners.append(table_at)
        owners.append(order_at)
        lent.source(1, table_at, k)
        lent.source(2, order_at, k)
        u = enc_input(prog, k, 1)
        remap = enc_input(prog, k, 2)
    else:
        u = prog.put_floats(table)
        remap = prog.put_floats(order)
    var count: List[Float64] = [Float64(k)]
    var cnt = prog.put_floats(count)
    var nmap = prog.put_floats(count)
    var sorted_codes = prog.work(n)
    var codes = prog.work(n)
    # (sparse_output: the dense words stay with the program, every one of them written by the stage below)
    var out = prog.work(n * width) if sparse else prog.alloc(n * width)
    prep_program_stage(prog.program, _OP_LOOKUP, n, yo, n, 1, u, k, cnt, sorted_codes)
    prep_program_stage(prog.program, _OP_REMAP_CODES, n, sorted_codes, n, 1, remap, k, nmap, -1, codes)
    # BINARY (at most two classes): one column, pos where the code is 1 (the second class given; with one class no
    # code is 1, scikit-learn's column of neg_label)
    prep_program_stage(prog.program, _OP_LABEL_BINARIZE, n * width, codes, n, k, 1 if binary else 0, neg, pos, width,
                       out)
    var fields = FnResult([String("Y")], [FN_I32])
    if on_device(q[unsafe_offset=_X_DTYPE]):
        lent.source(0, a[unsafe_offset=0], n)
    if sparse:
        # LabelBinarizer's CSR body: the counts, the offsets and the entries (one a row at most) by the program's stages
        var plan = csr_answer_stage(prog, out, n, width, n, False)
        var made = lent.run(fn_select_plan().route, prog, owners, fields)
        var base = made.address()
        sparse_csr_fields(fields.fields, n, width, base + 4 * plan.indptr, base + 4 * plan.indices, base + 4 * plan.data,
                          FN_I32, "Y.")
        _ = made^  # read above
        _ = rooms^
        return fields.mint()
    var to = lent.answer(fields, 0, [n, width], out)
    var ran = lent.run(fn_select_plan().route, prog, owners, fields)
    lent.land(ran, out, to, n * width)  # int32 words, copied as their bytes
    _ = ran^  # read above
    _ = rooms^
    return fields.mint()


def _add_dummy_feature(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """scikit-learn's add_dummy_feature(X, value=1.0): X with a first column of `value`, float32 (n, d + 1). Two copy
    stages of one program, no arithmetic: the constant column (`fill_unit` reading one NaN word for every row, so each
    takes STAT, the value) and the row concat (`hcat_unit`, [column | X] row by row). The same words on every column.

    The request: addresses 0 X (float32 n x d); ints 0 n, 1 d; floats 0 value.
    CARE: once per call: one program of two element stages; nothing per row on the host."""
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var prog = EncProgram(xprep_r3("work"))
    var owners: List[Int] = [a[unsafe_offset=0]]
    var xo = enc_input(prog, n * d, 0)
    var nan_word: List[Float64] = [Float64(canonical_nan())]
    var nan_at = prog.put_floats(nan_word)
    var value: List[Float64] = [f[unsafe_offset=0]]
    var stat = prog.put_floats(value)
    var zero: List[Float64] = [0.0]
    var keep = prog.put_floats(zero)
    var column = prog.work(n)
    var out = prog.alloc(n * (d + 1))
    if n > 0:
        # fill_unit q = [X, n, d, STAT, OUT, KEEP, dout]: X the one NaN word read with stride 0, one output column
        prep_program_stage(prog.program, _OP_FILL, n, nan_at, n, 0, stat, column, keep, 1)
        # hcat_unit q = [A, pa, B, pb, OUT]
        prep_program_stage(prog.program, _OP_HCAT, n * (d + 1), column, 1, xo, d, out)
    var fields = FnResult([String("X")], [FN_F32])
    var lent = FnProgLent()
    if on_device(q[unsafe_offset=_X_DTYPE]) and n * d > 0:
        lent.source(0, a[unsafe_offset=0], n * d)
    var to = lent.answer(fields, 0, [n, d + 1], out)
    var ran = lent.run(fn_select_plan().route, prog, owners, fields)
    lent.land(ran, out, to, n * (d + 1))
    _ = ran^  # read above
    return fields.mint()


# ---------------------------------------------------------------- the entry


def prep_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != PREP_FN_ADDRESSES or np != PREP_FN_INTS or nf != PREP_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: preprocessing function entry: the request layout differs")
        if operation < 0 or operation >= PREP_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown preprocessing function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=0] and q[unsafe_offset=0] * q[unsafe_offset=1] > 0:
            raise Error("RuntimeError: preprocessing function entry: the request layout differs (no first array)")
        var word = 0
        if operation <= PREP_FN_R_REGRESSION:
            word = _scores(operation, a, q)
        elif operation == PREP_FN_MI_CLASSIF or operation == PREP_FN_MI_REGRESSION:
            word = _mutual_info(operation == PREP_FN_MI_CLASSIF, a, q, f)
        elif operation == PREP_FN_RANKDATA:
            word = _rankdata(a, q)
        elif operation == PREP_FN_RANK_GENES_GROUPS:
            word = _rank_genes_groups(a, q, f)
        elif operation == PREP_FN_LABEL_BINARIZE:
            word = _label_binarize(a, q)  # lane w520-s5a
        elif operation == PREP_FN_ADD_DUMMY_FEATURE:
            word = _add_dummy_feature(a, q, f)  # lane w520-s5a
        else:
            word = _form(operation, a, q, f)  # lane w520-s5: the function forms (8-15), their class's fit_transform
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
