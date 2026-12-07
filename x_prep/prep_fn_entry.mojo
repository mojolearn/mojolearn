# SPDX-License-Identifier: Apache-2.0
"""THE PREPROCESSING FUNCTIONS' TYPED ENTRY (lane P3-F2a FN-STATS, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
4.4 "a RUN the door sequences", row F2a of 7.1): the work the preprocessing doors do between their UNPACK and PACK
for the eight public preprocessing functions, moved into core, Python-free. The generic C function call reaches it
through the route row of core/function_rows_f2a.mojo. ONE BODY: every program, member, encoder and check below is the
doors' own core code (core/select_member.mojo, core/labels_prepare.mojo, core/prep_select_run.mojo,
core/prep_rankdata_run.mojo, x_prep/prep_markers_run.mojo), called, never copied; the Python pass switches the doors
to this entry and deletes their sequences.

  PREP_FN_F_CLASSIF (0) / PREP_FN_CHI2 (1) / PREP_FN_F_REGRESSION (2) / PREP_FN_R_REGRESSION (3)
      bindings/prep_encode_native_door.mojo `prep_encode_scores_call`: SelectKBest's scoring program on THIS
      LIBRARY'S Select member (core/select_member.mojo, SELECT_SCORES_IN_ARENA | SELECT_PROGRAM_GIVEN, every column
      kept), the labels encoded by THE one encoder (core/labels_prepare.mojo `labels_prepare_targets`, the door's
      `classical_encode_words`: no continuous-label refusal, a NaN label refused in its words)
  PREP_FN_MI_CLASSIF (4) / PREP_FN_MI_REGRESSION (5)
      bindings/prep_mutual_info_native_door.mojo `prep_mutual_info_call`: the Select member's mutual-information
      program (core/select_member.mojo `_fit_kbest_mi` / `_fit_mi_discrete`), its words in the door's order
  PREP_FN_RANKDATA (6)
      bindings/prep_rankdata_native_door.mojo `prep_rankdata_call`: ONE x_prep program (core/prep_rankdata_run.mojo
      `rankdata_stages`) on this library's x_prep transport (x_prep/fn_prog_run.mojo)
  PREP_FN_RANK_GENES_GROUPS (7)
      bindings/prep_markers_native_door.mojo `prep_rank_genes_call` (dense X; method 'wilcoxon', 't-test',
      't-test_overestim_var'): ONE x_prep program (x_prep/prep_markers_run.mojo `marker_stage`, moved out of
      bindings/ by this lane, Q11), the float64 p-values (`marker_pvalues`), the row selection
      (`marker_compact_rows`); the result dict is a RESULT the entry mints (SHARED NEED S10)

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
    11 groups' label count, 12 X's dtype word (rank_genes_groups), 13 reference's exact integer (when ints 14 is 1),
    14 reference given as an integer, 15 16 the TEXT lengths of addresses 6 and 7, 17 groups' words are int64,
    18 a TEXT label array's byte count (its second symbol)
  floats (PREP_FN_FLOATS): 0 discrete_features as a bool (1.0: every column discrete; 'auto' and False 0.0) /
    rank_genes_groups' reference label as a float (NaN: 'rest'), 1 reserved
THE RESULT: rankdata a RESULT handle (field "ranks", float32, in Python's shape: (n,) for a vector or axis=None, else
a's (rows, cols); audit-p3-f2a: the lane wrote a rows x cols dst, a vector as n x 1); rank_genes_groups a RESULT
handle (fields "groups", "names", "scores", "pvals", "pvals_adj", "logfoldchanges", and with pts "pts",
"pts_groups", "pts_rest"; "groups" / "pts_groups" in the labels' own form: int64, float64 or TEXT), every other
function 0.

TEXT LABELS AND EXACT INTEGERS (audit-p3-f2a, 2026-12-06: the lane refused text labels and matched integer group
labels as float64): a TEXT y / groupby is encoded by core/member_labels.mojo `member_labels_encode_text` (the Python
door's str encoder, code-point order); `reference` and `groups` given as TEXT are matched byte for byte against the
text classes; given as integers they are matched exactly (int64 words) against integer classes, and Python's
int == float rule against float classes (an integral float equal to the integer).

A CSR X (rank_genes_groups, as the Python door's `_SpX`): admitted by `member_csr_admit` (the C form of
docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.1: int32 / int64 offsets, one-based, float64 data converted once), its
structure checked once (core/csr_structure_check.mojo, the door's `csr_structure_code` words), its offsets narrowed
to the program's int32 words over the host's cores; the same `marker_stage` program on the CSR owners.

CARE: once per call: the encoder's pass (the door's), one scoring program and one member FIT (the door's), one
program run, the PACK copies of the doors (a field per output). Nothing per row here but those, each split over the
host's workers inside its core body. State: none (the member state is made and freed in the call, as the door's).
"""
from std.memory import bitcast, unsafe_memcpy
from std.math import isnan
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray, result_mint
from core.host_zero_arena import HostZeroArena
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_labels import member_labels_encode_text, MEMBER_LABELS_TEXT
from core.member_csr_input import MemberCsr, member_csr_admit, member_csr_offsets_check, MEMBER_LAYOUT_SPARSE
from core.csr_structure_check import csr_structure_code_of, csr_structure_words, CSR_STRUCTURE_OK
from core.member_abi import (
    MemberMatrix, member_new, member_free, member_call, MEMBER_OP_FIT, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_I64,
)
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.code_counts import codes_first_small_group_of
from core.prep_encode_prog_run import EncProgram, enc_input
from core.x_prep_native_owner_run import xprep_r3
from core.prep_select_run import mi_check_neighbors, mi_check_shape, mi_mask_of_indices, mi_columns
from core.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT, RD_RAISE
from core.prep_scprep_run import SpInput
from core.member_families import MEMBER_FAMILY_SELECT
from core.member_route_rows_fam2f import (
    fam2f_route_words, FAM2F_IDN_FAM, FAM2F_LABEL_PACKED, FAM2F_LABEL_FALLBACK,
)
from core.select_member import (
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
from core.fn_entry_kit import fn_given, fn_word_int  # lane AUDIT-W2-CORE: rankdata axis' none flag and union word

comptime PREP_FN_ABI = "mojolearn.preprocessing.functions.v1"
comptime PREP_FN_F_CLASSIF = 0
comptime PREP_FN_CHI2 = 1
comptime PREP_FN_F_REGRESSION = 2
comptime PREP_FN_R_REGRESSION = 3
comptime PREP_FN_MI_CLASSIF = 4
comptime PREP_FN_MI_REGRESSION = 5
comptime PREP_FN_RANKDATA = 6
comptime PREP_FN_RANK_GENES_GROUPS = 7
comptime PREP_FN_OPERATION_COUNT = 8
comptime PREP_FN_ADDRESSES = 8
comptime PREP_FN_INTS = 19
comptime PREP_FN_FLOATS = 2
#: The operation list a later tool reads (code, public name, the float word's parameter).
comptime PREP_FN_OPERATIONS = "0 f_classif -;1 chi2 -;2 f_regression -;3 r_regression -;4 mutual_info_classif discrete_features;5 mutual_info_regression discrete_features;6 rankdata -;7 rank_genes_groups reference"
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
    if q[3] != MEMBER_LABELS_TEXT and q[18] != 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(q[2]) + ", "
                    + String(q[18]) + ") instead.")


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


def _copy_f32(src: Int, dst: Int, count: Int):
    """`count` float32 words (a PACK copy: the door's `_take1`)."""
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=_F32P(unsafe_from_address=src), count=count)


# ---------------------------------------------------------------- f_classif, chi2, f_regression, r_regression


def _scores(operation: Int, a: _IntP, q: _IntP) raises:
    """`prep_encode_scores_call`: the Select member's scoring program, every column kept; the scores (and the
    p-values) into the caller's outputs."""
    var n = q[0]
    var d = q[1]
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
    if classif:
        words[1] = Float64(SELECT_SCORE_CHI2 if operation == PREP_FN_CHI2 else SELECT_SCORE_F_CLASSIF)
        _labels_vector(q)
        labels = _encode(a[1], q[3], q[2])
        if q[2] != n:
            raise Error(_ROWS_TEXT)
        y_view = MemberMatrix(Int(labels.codes.unsafe_ptr()), n, 1, MEMBER_I32)
        classes = labels.count()
    else:
        words[1] = Float64(SELECT_SCORE_R_REGRESSION if operation == PREP_FN_R_REGRESSION
                           else SELECT_SCORE_F_REGRESSION)
        words[7] = 1.0 if q[5] != 0 else 0.0
        words[8] = 1.0 if q[6] != 0 else 0.0
        if q[2] != n:
            raise Error(_ROWS_TEXT)
        y_view = MemberMatrix(a[1], n, 1)
    words[3] = Float64(FAM2F_IDN_FAM)
    words[4] = 1.0 if xprep_r3("work") else 0.0
    plan.params = words^
    plan.classes = classes
    var built = select_kbest_build(n, d, plan.params, classes, plan.route.flags)
    var arena_words = max(built.words, 1)
    var storage = HostZeroArena(arena_words)
    var call = member_new(plan)
    var scores_at = -1
    var pvalues_at = -1
    try:
        call.x = MemberMatrix(a[0], n, d)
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
    _copy_f32(base + 4 * scores_at, a[2], d)
    if operation != PREP_FN_R_REGRESSION:
        if pvalues_at < 0:
            raise Error("RuntimeError: preprocessing function entry: the scoring program wrote no p-values")
        _copy_f32(base + 4 * pvalues_at, a[3], d)
    _ = storage^  # read above


# ---------------------------------------------------------------- mutual_info_classif / mutual_info_regression


def _mutual_info(classif: Bool, a: _IntP, q: _IntP, f: _F64P) raises:
    """`prep_mutual_info_call`: the Select member's mutual-information program (its words in the door's order)."""
    var k = q[7]
    mi_check_neighbors(k)
    var n = q[0]
    var d = q[1]
    var plan = fn_select_plan()
    plan.kind = SELECT_KIND_KBEST
    mi_check_shape(n, d)
    # discrete_features (`_discrete_mask`): 'auto' or False none, True every column, else column indices
    var mask: List[Bool]
    if a[4] != 0:
        var src = _F64P(unsafe_from_address=a[4])
        var indices = List[Int](capacity=max(q[9], 1))
        for i in range(q[9]):  # driver-loop: over the discrete_features indices (the caller's list)
            var v = src[i]
            if not (v == v) or v >= 9.2233720368547758e18 or v < -9.2233720368547758e18 or v != Float64(Int(v)):
                # an earlier index out of bounds is refused first, as the door's admission loop refused it
                _ = mi_mask_of_indices(indices, d)
                raise Error("mojolearn: discrete_features must be 'auto', a bool, a bool mask or indices")
            indices.append(Int(v))
        mask = mi_mask_of_indices(indices, d)
    else:
        mask = List[Bool](length=d, fill=f[0] != 0.0)
    var columns = mi_columns(mask)
    var cont = columns[0].copy()
    var disc = columns[1].copy()
    var seed = q[8] & 0x3FFFFFFF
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
    if classif:
        _labels_vector(q)
        labels = _encode(a[1], q[3], q[2])
        if q[2] != n:
            raise Error(_ROWS_TEXT)
        classes = labels.count()
        y_view = MemberMatrix(Int(labels.codes.unsafe_ptr()), n, 1, MEMBER_I32)
    else:
        if q[2] != n:
            raise Error(_ROWS_TEXT)
        y_view = MemberMatrix(a[1], n, 1)
    plan.params = words^
    plan.classes = classes
    var in_arena = len(disc) == 0  # the scoring arena's size is known before the run only with no discrete column
    var built = KbestBuilt(EncProgram(False), KbestStaged(-1, -1, -1, -1), 0, 0, 0, 0)
    var arena_words = 1
    if in_arena:
        built = select_kbest_build(n, d, plan.params, classes, plan.route.flags)
        arena_words = max(built.words, 1)
    var storage = HostZeroArena(unallocated=True)
    if in_arena:
        storage = HostZeroArena(arena_words)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(a[0], n, d)
        call.row_index = MemberMatrix()
        call.y = y_view
        call.classes = classes
        if in_arena:
            call.dst = MemberMatrix(Int(storage.unsafe_ptr()), 1, arena_words)
            call.flags |= SELECT_PROGRAM_GIVEN
            call.block = Int(MutPointer(to=built))
        else:
            # the member scatters the scores straight into the caller's output (the door's result Array)
            call.dst = MemberMatrix(a[2], 1, d)
        call.flags |= SELECT_SCORES_IN_ARENA
        call.value = -1.0
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
        if in_arena:
            _copy_f32(Int(storage.unsafe_ptr()) + 4 * Int(call.value), a[2], d)
    finally:
        member_free(plan, call)
    _ = built^  # the given program lives past the run
    _ = len(labels.codes)  # the codes live past the run
    _ = storage^  # read above


# ---------------------------------------------------------------- rankdata


def _rankdata(a: _IntP, q: _IntP) raises -> Int:
    """`prep_rankdata_call`: ONE program; the float32 ranks in a's C order, minted as the RESULT field `ranks` in the
    door's PACK shape (`_take1`: (rows * cols,) for axis=None or a vector; `_take2`: (rows, cols))."""
    var method: Int
    if q[5] == PREP_FN_RD_AVERAGE:
        method = SP_RD_AVERAGE
    elif q[5] == PREP_FN_RD_MIN:
        method = SP_RD_MIN
    elif q[5] == PREP_FN_RD_MAX:
        method = SP_RD_MAX
    elif q[5] == PREP_FN_RD_DENSE:
        method = SP_RD_DENSE
    elif q[5] == PREP_FN_RD_ORDINAL:
        method = SP_RD_ORDINAL
    else:
        raise Error("RuntimeError: preprocessing function entry: rankdata method word " + String(q[5]))
    var policy: Int
    if q[6] == PREP_FN_NP_PROPAGATE:
        policy = RD_PROPAGATE
    elif q[6] == PREP_FN_NP_OMIT:
        policy = RD_OMIT
    elif q[6] == PREP_FN_NP_RAISE:
        policy = RD_RAISE
    else:
        raise Error("RuntimeError: preprocessing function entry: rankdata nan_policy word " + String(q[6]))
    var nd = 2 if q[4] >= 2 else 1
    var rows = q[0] if nd == 2 else 1
    var cols = q[1] if nd == 2 else q[0]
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
    var owners: List[Int] = [a[0]]
    var xo = enc_input(prog, total, 0)
    var plan = rankdata_stages(prog, xo, nb_rows, nb_cols, by_column, method, policy)
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    if plan.total >= 0:
        var ranked = Int(_I32P(unsafe_from_address=ran.address() + 4 * plan.total)[0])
        if ranked < total:
            raise Error("ValueError: The input contains nan values")
    # PACK: one copy of the ranks into the field's bytes (the door's `_take1` / `_take2` made one Array)
    var data = List[UInt8](unsafe_uninit_length=max(total * 4, 8))  # every rank is copied below (no zero pass)
    _copy_f32(ran.address() + 4 * plan.out, Int(data.unsafe_ptr()), total)
    _ = ran^  # read above
    var fields = List[ResultArray]()
    if flat or nd == 1:
        fields.append(ResultArray(String("ranks"), MEMBER_F32, 1, total, 0, data^))
    else:
        fields.append(ResultArray(String("ranks"), MEMBER_F32, 2, rows, cols, data^))
    return result_mint(-1, fields^)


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
        words[i] = labels.classes[rows[i]]
    return ResultArray(name^, MEMBER_F64 if labels.kind == _LABELS_FLOAT else MEMBER_I64, 1, len(rows), 0, data^)


def _f64_rows(values: List[Float64], d: Int, keep: List[Int], width: Int) -> List[UInt8]:
    """The kept rows' first `width` values of a rows x d float64 block (the door's `_f64_rows`: one block copy per
    kept row)."""
    var kept = len(keep)
    var data = List[UInt8](unsafe_uninit_length=max(kept * width * 8, 8))  # every kept row is copied below
    var dst = _F64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for i in range(kept):  # small-loop(rows: the kept result rows, one block copy each)
        unsafe_memcpy(dest=dst + i * width, src=values.unsafe_ptr() + keep[i] * d, count=width)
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
            if labels.text[span[0] + b] != src[b]:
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
        if src[b] != bytes[b]:
            return False
    return True


def _offsets_i32(held: MemberCsr, rows: Int) -> List[Int32]:
    """The admitted CSR's int64 offsets (checked: 0 .. nnz, nondecreasing, nnz within int32) as the program's int32
    words (the door's `_i32_vector`), over the host's cores."""
    var count = rows + 1
    var dst = List[Int32](unsafe_uninit_length=max(count, 1))
    var src = held.words[0]
    var out_at = Int(dst.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)

    def _task(t: Int) {imm src, imm out_at, imm count, imm chunk}:
        var s = _I64P(unsafe_from_address=src)
        var o = _I32P(unsafe_from_address=out_at)
        var lo = t * chunk
        var hi = min(lo + chunk, count)
        for i in range(lo, hi):  # native input marshaling: this task's offsets
            o[i] = Int32(s[i])

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)
    return dst^


def _rank_genes_groups(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`prep_rank_genes_call` (module note): a dense or CSR X, numeric or TEXT labels, `reference` / `groups` as
    numbers (integers exact), TEXT or their spellings; the result dict as a minted RESULT."""
    var method: Int
    if q[5] == PREP_FN_RG_WILCOXON:
        method = MARKER_WILCOXON
    elif q[5] == PREP_FN_RG_T_TEST:
        method = MARKER_T_TEST
    elif q[5] == PREP_FN_RG_T_TEST_OV:
        method = MARKER_T_TEST_OV
    else:
        raise Error("RuntimeError: preprocessing function entry: rank_genes_groups method word " + String(q[5]))
    var bonferroni = q[6] == 1
    var tie_correct = q[10] != 0
    _labels_vector(q)
    var labels = _encode(a[1], q[3], q[2])
    var k = labels.count()
    var reference = -1
    # reference: TEXT (address 6: 'rest' or a text label), an integer (exact, ints 13 / 14), else the float word
    # (NaN: 'rest'), in the door's order (before the group count)
    if a[6] != 0 and q[15] > 0:
        if not _text_is(a[6], q[15], "rest"):
            reference = _group_of_text(labels, a[6], q[15])
            if reference < 0:
                raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    elif q[14] == 1:
        reference = _group_of_int(labels, Int64(q[13]))
        if reference < 0:
            raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    elif not isnan(f[0]):
        reference = _group_of(labels, f[0])
        if reference < 0:
            raise Error("ValueError: rank_genes_groups: reference must be 'rest' or one of the groups")
    if k < 2:
        raise Error("ValueError: rank_genes_groups: groupby must hold at least two different labels")
    var n = q[0]
    var d = q[1]
    # X: a CSR descriptor (the door's `_SpX` CSR branch: offsets, columns, values admitted once, the structure
    # checked once in the door's words) or dense float32 rows
    var csr = (q[12] & MEMBER_LAYOUT_SPARSE) != 0
    var held = MemberCsr()
    var offsets32 = List[Int32]()
    if csr:
        held = member_csr_admit(MemberMatrix(a[0], n, d, q[12]), "rank_genes_groups")
        member_csr_offsets_check(held, "rank_genes_groups")
        if held.nnz > _I32_MAX:
            raise Error("ValueError: rank_genes_groups: X holds " + String(held.nnz) + " stored entries; its offsets"
                        + " are int32 words (at most " + String(_I32_MAX) + ")")
        var structure = csr_structure_code_of[DType.int64, DType.int32](held.words[0], held.words[1], n, d,
                                                                         held.nnz)
        if structure != CSR_STRUCTURE_OK:
            raise Error("ValueError: " + csr_structure_words(structure, n, d, held.nnz))
        offsets32 = _offsets_i32(held, n)
    if q[2] != n:
        raise Error("ValueError: rank_genes_groups: X has " + String(n) + " rows but groupby has " + String(q[2])
                    + " labels")
    if d < 1:
        raise Error("ValueError: rank_genes_groups: X must have at least one gene (column)")
    var ko = marker_rows_out(k, reference)
    var n_genes = d
    if q[7] >= 1:
        n_genes = min(q[7], d)
    var rankby_abs = q[8] != 0
    var want_pts = q[9] != 0
    # the result rows kept, in Scanpy's order (the door's, file bindings/prep_markers_native_door.mojo:132-177)
    var keep = List[Int]()
    var pts_rows = List[Int]()
    var in_order = True
    var seen = List[Bool]()
    # groups: numbers (address 5; int64 words when ints 17 is 1), TEXT labels joined by "\x1f" (address 7), or 'all'
    var by_numbers = a[5] != 0
    var by_text = not by_numbers and a[7] != 0 and q[16] > 0 and not _text_is(a[7], q[16], "all")
    if not by_numbers and not by_text:
        for j in range(ko):  # small-loop(rows: the result rows)
            keep.append(j)
        if want_pts:
            for g in range(k):  # small-loop(classes: every group is a pts group, the reference too)
                pts_rows.append(g)
    else:
        # the subset's labels, each a (start, length) of the TEXT or an index into the numbers
        var starts = List[Int]()
        var lengths = List[Int]()
        var count = q[11]
        if by_text:
            var src = _U8P(unsafe_from_address=a[7])
            var start = 0
            for b in range(q[16] + 1):  # small-loop(the bytes of the subset's labels: split at "\x1f")
                if b == q[16] or src[b] == UInt8(0x1F):
                    starts.append(start)
                    lengths.append(b - start)
                    start = b + 1
            count = len(starts)
        var exact = q[17] == 1
        seen = List[Bool](length=k, fill=False)
        for i in range(count):  # small-loop(the subset's labels, in the caller's order: each must be a group)
            var found: Int
            if by_text:
                found = _group_of_text(labels, a[7] + starts[i], lengths[i])
            elif exact:
                found = _group_of_int(labels, _I64P(unsafe_from_address=a[5])[i])
            else:
                found = _group_of(labels, _F64P(unsafe_from_address=a[5])[i])
            if found < 0:
                raise Error("ValueError: rank_genes_groups: groups names a label that is not a group")
            if seen[found]:
                continue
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
        owners = [a[0], Int(labels.codes.unsafe_ptr())]
    var codes_owner = len(owners) - 1
    var final_plan = marker_stage(prog, MarkerRun(xin^, k, reference, codes_owner, method, tie_correct, bonferroni,
                                                  rankby_abs, want_pts))
    var ran = fn_prog_run(fn_select_plan().route, prog, owners)
    _ = len(labels.codes)  # read by the run above
    _ = len(offsets32)  # the CSR's words are read by the run above
    _ = len(held.words)  # the admitted CSR's converted vectors live past the run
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
    return result_mint(-1, fields^)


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
        if not a[0] and q[0] * q[1] > 0:
            raise Error("RuntimeError: preprocessing function entry: the request layout differs (no first array)")
        var word = 0
        if operation <= PREP_FN_R_REGRESSION:
            _scores(operation, a, q)
        elif operation == PREP_FN_MI_CLASSIF or operation == PREP_FN_MI_REGRESSION:
            _mutual_info(operation == PREP_FN_MI_CLASSIF, a, q, f)
        elif operation == PREP_FN_RANKDATA:
            word = _rankdata(a, q)
        else:
            word = _rank_genes_groups(a, q, f)
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
