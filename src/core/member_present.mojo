# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW AN OUTPUT, AN ATTRIBUTE AND A TARGET ARE PRESENTED, DECIDED ONCE IN CORE (lane core-labels-out, 2026-12-07;
docs/plans/NOT_IN_CORE_2026-12-07.md rows 4-9, 24, 25; Andrew: "can we just have everything go in core?").
Python-free.

Every adapter (python_capi `_runtime.py`, Julia, Go, Rust, C++, R, MATLAB, the Mojo API) carried its own copy of these
decisions; each is now the core's, so an adapter lays bytes out and computes nothing:

  y's role (row 4)        `member_present_y_role`: a fit given y with MEMBER_CLASSES_GIVEN (capi
                          MOJOLEARN_CLASSES_GIVEN) is routed by the fit method's schema inputs (labels encoded, targets
                          cast, as given kept, codes-only refused in the old adapter's words); an integer target is cast
                          by the core (core/member_host_door.mojo `member_host_cast` with `ints` for classes 0)
  y's rank (row 7)        MEMBER_Y_MATRIX or-ed into y's dtype word: the caller's y is a MATRIX even of one column (the
                          array's rank: layout). `member_present_take_y_matrix` strips it once per fit; the record keeps
                          it (core/member_schema_state.mojo `y_matrix`)
  labels out (rows 5-6)   `member_present_text_coded`: a class-coded output of a fit on TEXT labels is written as the
                          labels themselves in a RESULT (core/member_result.mojo `member_result_text_labels` /
                          `member_result_labels`); numeric labels are written in the fit's y dtype
                          (`member_present_label_dtype`)
  output form (row 7)     `member_present_rank`: rank and extents of a rows output from the schema's shape form
                          (core/member_schema_types.mojo SCHEMA_SHAPE_FORM_*), the fit's y rank and X's steps;
                          core/member_present_entry.mojo `member_present_output` answers the whole form
  attribute form (8, 9)   `member_present_attribute`: [kind, rank, extents, dtype] of a fitted attribute: a scalar, an
                          array, a bool array (U8), a list of texts, a list of arrays, an optional-int list (a sentinel
                          attribute), Python's None, one state or a list of states
  RESULT form (24, 25)    core/member_result.mojo `member_result_form` (the "@form" field) and
                          `member_result_sparse_same` (a result with X's structure carries it)

COST (CARE): every answer here is once per sizing call, once per fit or once per first attribute read (an adapter
keeps the value until the next fit), exactly where each adapter made the same decision; nothing runs per row or per
step. The y-matrix bit costs one AND per fit.
"""
from core.abi.abi_core import (
    MemberPlan, MemberMatrix, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_OP_PARTIAL_FIT, MEMBER_CAN_CLASSIFIER, member_keeps_label_dtype,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.abi.abi_given import MEMBER_LABEL_TRANSFORMER
from core.abi.abi_core import MEMBER_OP_TRANSFORM
from core.member_families import MEMBER_FAMILY_SEQUENCE  # a leaf of family numbers
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_kinds import PREP_KIND_KBINS, PREP_KIND_ORDINAL, PREP_KIND_ONEHOT  # a leaf of kind numbers
from core.member_labels_types import MEMBER_CLASSES_GIVEN, MEMBER_CLASSES_LABELS, MEMBER_TEXT_OBJECTS
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SCHEMA_INPUT_Y_CODES, SCHEMA_INPUT_Y_LABELS, SCHEMA_ROLE_CLASS_CODES, SCHEMA_DTYPE_TEXT,
    SCHEMA_ATTR_NONE, SCHEMA_ATTR_STATE, SCHEMA_ATTR_LIST, SCHEMA_ATTR_LABELS, SCHEMA_SHAPE_FORM_UNSET, SCHEMA_SHAPE_FORM_VECTOR,
    SCHEMA_SHAPE_FORM_MATRIX, SCHEMA_SHAPE_FORM_BY_Y, SCHEMA_SHAPE_FORM_X3, SCHEMA_SHAPE_FORM_SERIES_BY_Y,
    SCHEMA_PRESENT_SCALAR_WHEN_ONE, SCHEMA_PRESENT_RANK_BY_Y,
    SCHEMA_PRESENT_RANK_BY_Y_LAST, SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW,
)
from core.member_schema_run import (
    schema_attribute_read, schema_attribute_items, schema_attribute_rank, schema_attribute_shape,
    schema_sentinel_count,
)
from core.member_schema_run import schema_attribute_item  # lane r8-core: a multi-output classes_ as one RESULT
from core.result_array import ResultArray, ResultNesting  # lane r8-core (`member_present_label_list`)
from std.memory import unsafe_memcpy  # lane r8-core
from core.member_dtypes import MEMBER_BOOL, MEMBER_BOOL32, member_dtype_bytes  # audit r8-core: classes_ in y's dtype
from core.member_convert import member_convert  # audit r8-core (a leaf: member_abi and the host pool only)

#: Or-ed into y's dtype word of a fit (and into the `y_dtype` of a sizing ask, core/member_present_entry.mojo): y is a
#: MATRIX (rank 2) even with one column (capi MOJOLEARN_LAYOUT_Y_MATRIX; beside MOJOLEARN_LAYOUT_COLUMN_MAJOR 256,
#: MOJOLEARN_ARRAY_INOUT 512 and MOJOLEARN_LAYOUT_SPARSE 1024). Taken off by `member_present_take_y_matrix` before
#: anything reads the word. Lane wire5-core (interface version 14): 4096, not the lane's 2048, which is
#: MOJOLEARN_LAYOUT_STRIDED (core/admission_array.mojo ADMIT_LAYOUT_STRIDED) in the same y_dtype word; a strided y
#: carries its rank in its descriptor, so the bit applies to a dense y only.
comptime MEMBER_Y_MATRIX = 4096

# (MEMBER_TEXT_OBJECTS, the other form word of TEXT labels, is core/member_labels_types.mojo's: lane w755)
#: A TEXT field's or TEXT attribute's form word (capi MOJOLEARN_TEXT_FIXED; ResultArray.unit of a TEXT field, word 3 of
#: a PRESENT_TEXTS attribute form): the values are a fixed-width text array; any other value: objects
comptime MEMBER_TEXT_FIXED = 1
#: lane w14-core item 3 (capi MOJOLEARN_FIELD_BYTES): word 14 of a U8 rank-1 RESULT field (ResultArray.unit): the field is
#: ONE BYTE STRING (Python's bytes; its pointer and length, as an array travels), never NUL-ended text: an item of a BYTES
#: value (core/answer_fields.mojo `answer_byte_string`) or of a list of byte strings (a ragged attribute). A language whose
#: byte string is its uint8 vector reads the field as it reads every U8 field
comptime MEMBER_FIELD_BYTES = 2

#: `member_present_attribute`'s kind (capi MOJOLEARN_PRESENT_*): how the adapter hands the attribute to its language
comptime PRESENT_ARRAY = 0       # rank 1 .. 3 array of `dtype` with the extents given (mojolearn_estimator_attribute)
comptime PRESENT_SCALAR = 1      # one number of `dtype` (an int for I32 / I64, else a float)
comptime PRESENT_TEXTS = 2       # a list of e0 texts (a TEXT attribute: split its NUL-ended values)
comptime PRESENT_BOOL = 3        # U8 bytes as booleans, rank 0 (one bool), 1 or 2 with the extents given
comptime PRESENT_LIST = 4        # a list of e0 arrays (mojolearn_estimator_attribute_item, each by its own form)
comptime PRESENT_NONE = 5        # Python's None (no copy)
comptime PRESENT_STATE = 6       # one new state (mojolearn_estimator_result)
comptime PRESENT_STATES = 7      # a list of e0 new states (mojolearn_estimator_result)
comptime PRESENT_OPTIONAL = 8    # a list of e0 integers, an item MOJOLEARN_DTYPE_NONE read as None (by item)
comptime PRESENT_RESULT = 9      # lane adapters-thin: a container (tuple / list / csr): mojolearn_estimator_result

#: capi MOJOLEARN_DTYPE_NONE: Python's None as an attribute value
comptime _DTYPE_NONE = 14


def member_present_take_y_matrix(mut y: MemberMatrix) -> Bool:
    """Whether the caller's y is a matrix even of one column (MEMBER_Y_MATRIX in its dtype word), the bit taken off so
    no later step reads it. One AND per fit."""
    if (y.dtype & MEMBER_Y_MATRIX) == 0:
        return False
    y.dtype = y.dtype & ~MEMBER_Y_MATRIX
    return True


def member_present_take_text_objects(mut y: MemberMatrix) -> Int:
    """MEMBER_TEXT_OBJECTS when the caller's TEXT labels are objects (the bit taken off y's dtype word so no later step
    reads it), else 0: the word the fit keeps beside y's dtype in the record (lane w14-core item 1). One AND per fit."""
    if (y.dtype & MEMBER_TEXT_OBJECTS) == 0:
        return 0
    y.dtype = y.dtype & ~MEMBER_TEXT_OBJECTS
    return MEMBER_TEXT_OBJECTS


def member_present_text_form(record: MemberSchemaRecord) -> Int:
    """The TEXT form word of the labels a fit on TEXT labels answers (predict's labels, classes_): MEMBER_TEXT_FIXED for
    a fixed-width text y (the default), -1 for objects (MEMBER_TEXT_OBJECTS kept in `record.y_dtype`). One AND, once
    per TEXT answer. Lane w15-audit (item 2): a record whose fit's y word is unknown (-1: a model file loaded, a nested
    copy made without one) is the default, fixed-width text; -1 has every bit set, so the AND alone answered objects."""
    return -1 if (record.y_dtype >= 0 and (record.y_dtype & MEMBER_TEXT_OBJECTS) != 0) else MEMBER_TEXT_FIXED


def _fit_method(e: SchemaEstimator, operation: Int, fit_output: Int) -> Int:
    """The index of `e`'s fit method of `operation` (FIT with this fit_output, or PARTIAL_FIT), -1 none."""
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit given y as held)
        ref m = e.methods[i]
        if m.op == operation and (operation == MEMBER_OP_PARTIAL_FIT or m.fit_output == fit_output):
            return i
    return -1


def member_present_y_role(e: SchemaEstimator, named: Bool, operation: Int, fit_output: Int, y_raw: Bool,
                          y_given: Bool, mut classes: Int) raises:
    """THE ROLE OF A FIT'S y (NOT_IN_CORE row 4; was python_capi `_fit` 3242-3257 and `_target_in`, julia `_fit_y`,
    go, rust, C++, R, MATLAB): `classes` MEMBER_CLASSES_GIVEN (the caller hands y as it holds it) becomes the word the
    fit path reads, by the fit method's schema inputs in the old adapter's order: no y, or y as given (Harmony's
    batch, `y_raw`): 0; a method of class codes that takes labels: MEMBER_CLASSES_LABELS (the core encodes them); a
    method of class codes that takes no labels: refused in words (no class has such a fit: the generator refuses a schema
    that declares one, tools/ops/gen_member_schema.py); any other: 0,
    TARGETS (an integer y then cast by the core with the float ones: `member_host_cast` with `ints` for classes 0).
    Any other `classes` is left as given (codes with their count, labels). Once per fit given y as held."""
    if classes != MEMBER_CLASSES_GIVEN:
        return
    if not y_given or y_raw:
        classes = 0
        return
    if not named:
        raise Error("ValueError: mojolearn core: a y given as held (MOJOLEARN_CLASSES_GIVEN) is routed by the schema: "
            + "make the state by name")
    var m = _fit_method(e, operation, fit_output)
    if m < 0:
        raise Error("ValueError: mojolearn core: " + e.name + " has no fit method of operation " + String(operation))
    var inputs = e.methods[m].inputs
    if (inputs & SCHEMA_INPUT_Y_CODES) == 0:
        classes = 0  # targets: cast by the core, an integer y included
        return
    if (inputs & SCHEMA_INPUT_Y_LABELS) == 0:
        raise Error("NotImplementedError: " + e.name + "." + e.methods[m].name + " takes class codes, not labels, "
            + "through the C library")
    classes = MEMBER_CLASSES_LABELS


def member_present_text_coded(record: MemberSchemaRecord, operation: Int, query: Int, role: Int) -> Bool:
    """A class-coded output of a fit on TEXT labels: written as the labels themselves (a TEXT RESULT field), never as
    class indices an adapter maps through classes_ (NOT_IN_CORE row 5). The method's role says class codes; or a
    classifier's PREDICT; or a label transformer's inverse_transform. One length test for every other state."""
    if len(record.labels) == 0 or not record.labels[0].is_text():
        return False
    if role == SCHEMA_ROLE_CLASS_CODES:
        return True
    if operation == MEMBER_OP_PREDICT and query < 0 and (record.mask & MEMBER_CAN_CLASSIFIER) != 0:
        return True
    return operation == MEMBER_OP_INVERSE_TRANSFORM and query < 0 and (record.mask & MEMBER_LABEL_TRANSFORMER) != 0


def member_present_label_dtype(y_dtype: Int, fallback: Int) -> Int:
    """The dtype a class-coded output of a fit on NUMERIC labels is written in: the fit's y dtype (float32, float64,
    int32 or int64: the old adapters gave predict back in the dtype the fit's labels had), TEXT for TEXT labels, else
    `fallback` (the member's answer). `y_dtype` the y dtype word of the fit (its dtype part)."""
    var d = y_dtype & 255
    if d == MEMBER_F32 or d == MEMBER_F64 or d == MEMBER_I32 or d == MEMBER_I64 or d == SCHEMA_DTYPE_TEXT:
        return d
    # lane doors-data (D1; the deleted door gp_labels_native_door.mojo:246 and scikit-learn's np.unique): labels of
    # bool, int8 / int16, uint8 / 16 / 32 / 64 or float16 keep that dtype in classes_ and predict (the fit's y was
    # converted once at admission to int64 / float64 for the encoder; capi `_StridedHeld.y_source` keeps its own)
    if member_present_keeps_label_dtype(d):
        return d
    return fallback


def member_present_keeps_label_dtype(d: Int) -> Bool:
    """A label dtype beyond the four core reals that classes_ and predict answer in (lane doors-data D1): bool, int8,
    int16, uint8, uint16, uint32, uint64, float16 (core/member_abi.mojo `member_keeps_label_dtype`, the one list)."""
    return member_keeps_label_dtype(d)


def member_present_rank(shape_form: Int, rows: Int, cols: Int, steps: Int, y_matrix: Bool) -> List[Int]:
    """[rank, extent0, extent1, extent2] of a rows output of `rows` x `cols` (NOT_IN_CORE row 7; was python_capi
    `_apply` 3441-3447 / `_fit` 3282, julia `_out_vector`, go `output`, every adapter): "[n]" a vector; "[n,t]" a
    vector when one column and the fit's y was a vector, else a matrix; "[n,t,f]" of a rank-3 X (`steps` > 0, cols a
    multiple of it) rank 3 (rows, steps, cols / steps); "[n,k]" a matrix; a table without the form: a matrix unless one
    column. Pure layout rule, once per sizing call."""
    var rank = 0
    var e0 = 0
    var e1 = 0
    var e2 = 0
    member_present_rank_words(shape_form, rows, cols, steps, y_matrix, rank, e0, e1, e2)
    var answer: List[Int] = [rank, e0, e1, e2]
    return answer^


def member_present_rank_words(shape_form: Int, rows: Int, cols: Int, steps: Int, y_matrix: Bool, mut rank: Int,
                              mut e0: Int, mut e1: Int, mut e2: Int):
    """`member_present_rank` into four locals (lane audit-move-a: the sizing call of every predict allocates no list)."""
    e2 = 0
    if shape_form == SCHEMA_SHAPE_FORM_X3 and steps > 0 and cols % steps == 0:
        rank = 3
        e0 = rows
        e1 = steps
        e2 = cols // steps
        return
    var vector = shape_form == SCHEMA_SHAPE_FORM_VECTOR or (shape_form == SCHEMA_SHAPE_FORM_BY_Y and cols == 1
                                                            and not y_matrix) or (
        shape_form == SCHEMA_SHAPE_FORM_UNSET and cols == 1) or (
        shape_form == SCHEMA_SHAPE_FORM_SERIES_BY_Y and rows == 1 and not y_matrix)  # (round 2: one series of a 1-D y)
    if vector:
        rank = 1
        e0 = rows * cols
        e1 = 0
        return
    rank = 2
    e0 = rows
    e1 = cols


#: the recurrent estimators' fit option word of `output` (core/schema/sequence.json "fit_option": 1; 1.0 'sequence')
comptime _SEQUENCE_OUTPUT_WORD = 1


def member_present_step_rank(family: Int, fit_words: List[Float64], operation: Int, query: Int, cols: Int,
                             steps: Int) -> Int:
    """The rank of a recurrent estimator's predict / predict_proba answered ONE ROW A STEP (constructed with
    output='sequence': its fit option word 1, the record's `fit_words`), 0 for every other output. The member writes
    rows x (steps width) (sequence/sequence_member.mojo `_outputs`); it is presented as Python's (n, T) when each
    step holds one value (a classifier's labels, a regressor of one output) and (n, T, width) otherwise (a classifier's
    class probabilities, a regressor of several outputs), never the flat (n T,) / (n, T C) the schema's "I32[n]" /
    "F32[n,c]" gave. `steps`: the coming X's steps (rank 3). A query method (`query` >= 0: `step`, whose outputs are
    the member's blocks) keeps its own form. Two compares for every other family, once per sizing call or RESULT
    call."""
    if family != MEMBER_FAMILY_SEQUENCE or len(fit_words) <= _SEQUENCE_OUTPUT_WORD:
        return 0
    if fit_words[_SEQUENCE_OUTPUT_WORD] == 0.0 or steps < 2 or cols < steps or cols % steps != 0 or query >= 0:
        return 0
    if operation != MEMBER_OP_PREDICT and operation != MEMBER_OP_PREDICT_PROBA:
        return 0
    return 2 if cols == steps else 3


#: the encoders' fit option word of `dtype` (core/schema/prep.json KBinsDiscretizer, OrdinalEncoder, OneHotEncoder
#: "fit_option": 0): 0 None, 1 float32, 2 float64, 3 int32, 4 int64
comptime _ENCODER_DTYPE_WORD = 0


def member_present_asked_dtype(family: Int, kind: Int, fit_words: List[Float64], operation: Int) -> Int:
    """The dtype an encoder was asked to answer its transform in (`dtype`), -1 when none was: every other estimator,
    another method, dtype=None. The member computes float32; the answer is written in this dtype by the door's one
    conversion (core/member_host_door.mojo `_out_open`). One family compare for every other estimator, once per sizing
    call and once per call."""
    if family != MEMBER_FAMILY_PREP or operation != MEMBER_OP_TRANSFORM or len(fit_words) <= _ENCODER_DTYPE_WORD:
        return -1
    if kind != PREP_KIND_KBINS and kind != PREP_KIND_ORDINAL and kind != PREP_KIND_ONEHOT:
        return -1
    var code = Int(fit_words[_ENCODER_DTYPE_WORD])
    if code == 1:
        return MEMBER_F32
    if code == 2:
        return MEMBER_F64
    if code == 3:
        return MEMBER_I32
    if code == 4:
        return MEMBER_I64
    return -1


def _text_values(read_cols: Int, read_data: Int) -> Int:
    """The number of NUL-ended values in `read_cols` bytes at `read_data`."""
    var count = 0
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=read_data)
    for b in range(read_cols):  # small-loop(the bytes of one text attribute, once per read)
        if src[unsafe_offset=b] == 0:
            count += 1
    return count


def member_present_attribute(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                             which: Int) raises -> List[Int]:
    """THE PRESENTED FORM of fitted attribute `which` of `state` (NOT_IN_CORE rows 8 and 9; was python_capi
    `_read_attribute` / `_read_one` / `_SentinelAttribute`, julia `_sentinel_attribute`, go, rust, C++, R, MATLAB,
    mojo_api): [kind (PRESENT_*), rank, extent0, extent1, extent2, dtype]. The rules are the old adapter's: a list of
    arrays by its item count; a TEXT attribute a list of its values; U8 bytes booleans (a matrix at rank 2, or rank
    unknown and more than one row; one bool at rank 0 of one byte); an attribute whose rank the state decides by its
    shape (mojolearn_estimator_attribute_shape's); rank 0 of one element a scalar; rank 2 (or unknown and not one
    row) a matrix; else a vector. A sentinel attribute: empty is None, holding its sentinel an optional list. The
    dtype is the read's own (classes_ of a fit on numeric labels: the labels' dtype, read so by the core). Once per
    first read after a fit: one attribute read (an export), as the adapter's own read."""
    if which < 0 or which >= len(e.attributes):
        raise Error("ValueError: mojolearn core: " + e.name + " has no attribute " + String(which))
    ref a = e.attributes[which]
    var answer: List[Int] = [PRESENT_ARRAY, 0, 0, 0, 0, a.dtype]
    if a.source == SCHEMA_ATTR_NONE:
        answer[0] = PRESENT_NONE
        answer[5] = _DTYPE_NONE
        return answer^
    if a.source == SCHEMA_ATTR_STATE or a.source == SCHEMA_ATTR_LIST:
        var items = schema_attribute_items(plan, record, state, e, which)
        # audit w743a: the one item of a "vector_when_one_row" list is that array, presented by the rules below
        # (DummyClassifier.class_prior_ of a fit on one output)
        if (a.source == SCHEMA_ATTR_STATE or items != 1
                or (a.present_bits & SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW) == 0):
            if a.source == SCHEMA_ATTR_STATE:
                answer[0] = PRESENT_STATES if items >= 0 else PRESENT_STATE
                answer[1] = 1 if items >= 0 else 0
            elif items < 0:
                answer[0] = PRESENT_NONE  # lane w983: a "none_unless_word" list (OneVsOneClassifier.pairwise_indices_)
                answer[5] = _DTYPE_NONE
            else:
                answer[0] = PRESENT_LIST
                answer[1] = 1
            answer[2] = items if items > 0 else 0
            return answer^
    var outputs = member_present_label_outputs(plan, record, state, e, which)
    if outputs > 1:
        # lane labels-2d: a multi-output fit's classes_ is scikit-learn's list of each output's classes, read item by
        # item (core/member_schema_run.mojo `schema_attribute_item`), or whole as a RESULT of the items "<j>"
        # (`member_present_label_list`, mojolearn_estimator_result). Lane r8-core: a multi-output fit on CLASS CODES
        # (no labels kept) is the same list, as `schema_attribute_items` already counts it; it was presented as one
        # array of every output's codes in turn. One compare for every other attribute
        answer[0] = PRESENT_LIST
        answer[1] = 1
        answer[2] = outputs
        if len(record.labels) > 0 and record.labels[0].is_text():
            # TEXT classes: each item's values, in the form word a one-output fit's classes_ has (below)
            answer[3] = member_present_text_form(record)
            answer[5] = SCHEMA_DTYPE_TEXT
        return answer^
    var read = schema_attribute_read(plan, record, state, e, which)
    if read.none:
        answer[0] = PRESENT_NONE
        answer[5] = _DTYPE_NONE
        return answer^
    if read.text:
        answer[0] = PRESENT_TEXTS
        answer[1] = 1
        answer[2] = _text_values(read.cols, Int(read.owned.unsafe_ptr()))
        # lane w14-core item 1: word 3 (no extent of a rank-1 list) the TEXT form: classes_ of a fit on object labels is
        # objects, every other TEXT attribute (and classes_ of fixed-width labels) a fixed-width text array, as before
        answer[3] = member_present_text_form(record) if a.source == SCHEMA_ATTR_LABELS else MEMBER_TEXT_FIXED
        answer[5] = SCHEMA_DTYPE_TEXT
        _ = len(read.owned)  # read through its address above
        return answer^
    var n = read.rows * read.cols
    answer[5] = read.dtype
    # ---- lane parity-wiring (wave 3): the schema's presented forms, decided here once for every adapter
    # ("none_when_empty" is the read's own None since lane w698c: core/member_schema_run.mojo `schema_attribute_read`)
    if (a.present_bits & SCHEMA_PRESENT_SCALAR_WHEN_ONE) != 0 and n == 1 and read.dtype != MEMBER_U8:
        # "scalar_when_one" (parity-main G04 W4, G10 W1, G12 W2, G15 W1: SVC n_support_ / n_iter_ of two classes, DART
        # init_score_ of one output, an explainer's expected_value of one output, GPC n_iter_): one element is the scalar
        answer[0] = PRESENT_SCALAR
        return answer^
    if (a.present_bits & SCHEMA_PRESENT_RANK_BY_Y) != 0 and not record.y_matrix and read.rows == 1:
        # "rank_by_y" (parity-main G09 W5: Ridge coef_ "[t,d]" is (d,) and intercept_ "[t]" a scalar after a fit on a
        # vector y), the SCHEMA_SHAPE_FORM_BY_Y rule of an output, applied to an attribute's one target row
        # (lane w708b: "[t,d]" of one feature stays the vector (1,), as scikit-learn's coef_; only "[t]" is a scalar)
        if n == 1 and schema_attribute_rank(record, a) < 2:
            answer[0] = PRESENT_SCALAR
            return answer^
        answer[1] = 1
        answer[2] = n
        return answer^
    if (a.present_bits & SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW) != 0 and read.rows == 1:
        # "vector_when_one_row" (lane w708b: Ridge, RidgeCV, RidgeClassifier and RidgeClassifierCV coef_, which
        # scikit-learn ravels for one target, a y of shape (n, 1) included)
        answer[1] = 1
        answer[2] = n
        return answer^
    if (a.present_bits & SCHEMA_PRESENT_RANK_BY_Y_LAST) != 0 and not record.y_matrix and read.cols == 1:
        # "rank_by_y_last" (audit deleted-api-audit: KernelRidge dual_coef_ "[n,t]" is (n,) after a fit on a vector
        # y, as scikit-learn's and the old package's bindings/mojolearn KernelRidge at e8b04101e1^): the one target
        # column dropped, a vector even of one row
        answer[1] = 1
        answer[2] = n
        return answer^
    if a.source == SCHEMA_ATTR_LABELS:
        # classes_ of a fit on numeric labels in the dtype the fit's labels had (python_capi `_read_attribute`'s
        # `want = labels`): the caller copies it with that dst_dtype and the core converts once
        answer[5] = member_present_label_dtype(record.y_dtype, read.dtype)
    if a.has_none_sentinel and schema_sentinel_count(read, a.none_sentinel) > 0:
        answer[0] = PRESENT_OPTIONAL
        answer[1] = 1
        answer[2] = n
        answer[5] = MEMBER_I64
        return answer^
    var rank = schema_attribute_rank(record, a)
    var bools = read.dtype == MEMBER_U8
    if bools:
        answer[0] = PRESENT_BOOL
        if rank == 0 and n == 1:
            answer[1] = 0
        elif rank == 2 or (rank < 0 and read.rows > 1):
            answer[1] = 2
            answer[2] = read.rows
            answer[3] = read.cols
        else:
            answer[1] = 1
            answer[2] = n
        return answer^
    if a.rank_at >= 0 or rank >= 3 or a.shape_block >= 0:  # (shape_block: parity-large-c W5, the state's full shape)
        # the state's own rank and extents (GaussianMixture covariances_ by covariance_type; a rank-3 attribute)
        var shape = schema_attribute_shape(plan, record, state, e, which)
        if shape[0] == 0 and n == 1:
            answer[0] = PRESENT_SCALAR
            return answer^
        answer[1] = shape[0]
        if shape[0] == 0:
            answer[1] = 1
            answer[2] = n
            return answer^
        # (lane parity-wiring, parity-large-c W5: a "shape_block" attribute may have up to eight extents; the form holds
        # three, the caller reads every one with mojolearn_estimator_attribute_shape_n; the dtype word is never
        # overwritten)
        for k in range(min(shape[0], 3)):  # small-loop(the extents: up to three in the form)
            answer[2 + k] = shape[1 + k]
        return answer^
    if rank == 0 and n == 1:
        answer[0] = PRESENT_SCALAR
        return answer^
    if rank == 2 or (rank < 0 and read.rows != 1):
        answer[1] = 2
        answer[2] = read.rows
        answer[3] = read.cols
        return answer^
    answer[1] = 1
    answer[2] = n
    return answer^


def member_present_label_outputs(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                                 which: Int) raises -> Int:
    """The output count of a MULTI-OUTPUT fit's classes_ (lane r8-core), -1 for any other attribute or a one-output
    fit: a labelled fit's label lists, or a fit on class codes counted by `schema_attribute_items` (its
    n_classes_per_output_). One compare for an attribute that is not the labels; one export at most for a code fit,
    once per read."""
    ref a = e.attributes[which]
    if a.source != SCHEMA_ATTR_LABELS or not record.is_class(e.name):
        return -1
    if len(record.labels) > 1:
        return len(record.labels)
    if len(record.labels) == 0:
        var items = schema_attribute_items(plan, record, state, e, which)
        return items if items > 1 else -1
    return -1


def member_present_label_list(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                              which: Int) raises -> List[ResultArray]:
    """THE CLASSES OF A MULTI-OUTPUT FIT AS ONE RESULT (lane r8-core; smoke round 8 owed_core.classes_per_output_*:
    the C runner's read of classes_ found no item "0"): the items "<j>", output j's classes (numbers in the labels'
    own dtype, int64 codes 0 .. k_j-1 of a fit on codes, TEXT values), and "@nesting" declaring the root a LIST of the
    outputs, the form MultiOutputClassifier.classes_ answers (core/member_result.mojo `member_result_cut_by`; spec
    docs/plans/CONFORMANCE_MEMBER_CASES.md section 5: a read of one value answers it at the RESULT's root). The caller
    (capi mojolearn_estimator_result) appends "@form". Refused in words for a one-output fit (read it with
    mojolearn_estimator_attribute). Each class word copied once; once per RESULT read, never on a fit or a call."""
    var outputs = member_present_label_outputs(plan, record, state, e, which)
    if outputs <= 1:
        raise Error("ValueError: mojolearn core C API: " + e.name + "." + e.attributes[which].name + " of a one-output "
            + "fit is not handle-valued: read it with mojolearn_estimator_attribute")
    var arrays = List[ResultArray](capacity=outputs + 3)
    for j in range(outputs):  # small-loop(the outputs of one fit)
        if j < len(record.labels) and record.labels[j].is_text():
            var count = record.labels[j].count()
            var text = record.labels[j].text_bytes()
            if len(text) == 0:
                text.append(UInt8(0))  # (no value: one byte of storage, as the cut writes an empty part)
            var values = ResultArray(String(j), SCHEMA_DTYPE_TEXT, 1, count, 0, text^)
            values.unit = member_present_text_form(record)
            arrays.append(values^)
            continue
        var item = schema_attribute_item(plan, record, state, e, which, j)
        var k = len(item.owned)  # int64 / float64 words (the labels' or the codes'), never a view of the state
        # audit r8-core: each output's classes in the dtype of the fit's y (scikit-learn's np.unique keeps y's dtype),
        # as the one-output classes_ is presented (`member_present_label_dtype`, read in `member_present_attribute`);
        # R's 4-byte logical as one-byte booleans (the RESULT's bool form). The table's int64 / float64 words
        # converted once (core/member_convert.mojo, the label dtypes it writes from those two sources)
        var shown = member_present_label_dtype(record.y_dtype, item.dtype)
        if shown == MEMBER_BOOL32:
            shown = MEMBER_BOOL
        elif shown == SCHEMA_DTYPE_TEXT:
            shown = item.dtype  # (numeric words of a TEXT-word fit: none today; kept as stored)
        var width = member_dtype_bytes(shown)
        var data = List[UInt8](length=max(k * width, 8), fill=UInt8(0))
        if k > 0 and shown == item.dtype:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(item.owned.unsafe_ptr())),
                          count=k * 8)
        elif k > 0:
            member_convert(Int(item.owned.unsafe_ptr()), item.dtype, k, Int(data.unsafe_ptr()), shown, 1, k, False)
        _ = len(item.owned)  # read through its address above
        _ = len(data)  # written through its address above
        arrays.append(ResultArray(String(j), shown, 1, k, 0, data^))
    var nesting = ResultNesting()
    nesting.as_list(String(""), outputs)
    var declared = nesting.fields()
    for d in range(len(declared)):  # small-loop(the nesting fields)
        arrays.append(declared[d].copy())
    return arrays^
