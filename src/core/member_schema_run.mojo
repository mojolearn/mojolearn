# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEMA'S METHODS AND ATTRIBUTES, EXECUTED BY CORE (lane ADAPTER-GEN, 2026-12-05). Python-free.

core/schema/*.json describes each estimator's methods and fitted attributes; tools/ops/gen_member_schema.py writes
them into core/member_schema_table.mojo as words (core/member_schema_types.mojo SchemaMethod / SchemaAttribute).
This file resolves a NAME to those words and reads an attribute from a fitted member state, so that no adapter
(the C library, the R package through it, the Mojo API) knows where an attribute is stored:

  schema_method_find(e, name)            the index of method `name` of estimator `e`, -1 when none
  schema_attribute_find(e, name)         the index of attribute `name`, -1 when none
  schema_attribute_read(plan, record, state, e, which)
                                         where attribute `which` of the fitted `state` is: its shape, dtype and a
                                         view of the state's own words (an export block, one row or one element
                                         of it), or the value of a fitted-shape entry (n_features_in_ ...)
  schema_attribute_copy(read, dst, dst_bytes)
                                         the attribute as dense row-major elements into the caller's buffer
  schema_attribute_items(plan, record, state, e, which), schema_attribute_item(..., item)
                                         a LIST attribute's item count (-1: not a list) and one item (lane R1
                                         READER-3, ABI 9: coefs_, category_count_, graph_); a TEXT attribute
                                         (model_) reads as NUL-ended UTF-8 values (`SchemaAttributeRead.text`)
  (`classes_` of a classifier fitted on numeric labels is the labels the state's record keeps:
  core/member_schema_state.mojo, encoded by core/member_labels.mojo)

The state must be of the estimator's own kind (its capability mask names the same public class): an attribute of
a LinearRegression is never read from a Ridge state.

Cost: an attribute read is one capability probe and one export (or the fitted-shape read), once per read; a copy
is one memcpy per row of the attribute. Nothing here runs on a fit, predict or transform. Serial by nature.
"""
from std.memory import unsafe_memcpy, bitcast
from core.abi.abi_core import MemberCall, MemberPlan, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS
from core.member_dtypes import MEMBER_I64, MEMBER_I32, MEMBER_F32, MEMBER_F64, MEMBER_U8, MEMBER_NONE
from core.member_dtypes import MEMBER_ESTIMATOR  # w5-python: an ESTIMATOR attribute's int64 handle storage
from core.abi.abi_core import MEMBER_OP_IMPORT  # lane thin7-core (item 2): `schema_attribute_assign`
from core.abi.abi_archive import MEMBER_IMPORT_SET  # lane w14-core item 2: the assignment's live set
from core.member_host_surface import member_host_shape
from core.member_families import MEMBER_FAMILY_NN_BLOCK, MEMBER_FAMILY_LM_TOKENIZER, MEMBER_FAMILY_EXPLAIN
# the same word as core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (256), read from the light result store so
# this module imports no door (lane W1C-CORE: the host door now calls this module for get_feature_names_out and the
# per-state attribute shape; a door import here would make the two modules import each other)
from core.result_array import RESULT_LAYOUT_COLUMN_MAJOR as MEMBER_LAYOUT_COLUMN_MAJOR
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_text import schema_class_named  # the class put into a refusal's `{estimator}` (lane w754)
from core.state_copy_words import state_attribute_refusal  # a member's refusal of a block, in the words of the attribute
from core.member_schema_types import (
    SchemaEstimator, SchemaAttribute, SCHEMA_ATTR_BLOCK, SCHEMA_ATTR_BLOCK_ROW, SCHEMA_ATTR_BLOCK_AT,
    SCHEMA_ATTR_SHAPE, SCHEMA_ATTR_LABELS, SCHEMA_ATTR_COLUMN, SCHEMA_ATTR_STRIDE,
    SCHEMA_ATTR_COLUMNS, SCHEMA_ATTR_BLOCK_DIM, SCHEMA_ATTR_CONSTANT, SCHEMA_ATTR_CODES_AS_LABELS, SCHEMA_ATTR_PART,
    SCHEMA_ATTR_PENDING, SCHEMA_ATTR_LIST_FROM, SCHEMA_AS_BOOL, SCHEMA_ATTR_LIST, SCHEMA_ATTR_TEXT_CODES,
    SCHEMA_DTYPE_TEXT, SCHEMA_ATTR_NEW_WORDS, SCHEMA_ATTR_REPEAT, SCHEMA_ATTR_MODE_TEXT, SCHEMA_ATTR_FIT_COPIED,
    SCHEMA_ATTR_STATE, SCHEMA_ATTR_NONE,
    SCHEMA_PRESENT_NONE_UNLESS_WORD, SCHEMA_PRESENT_NONE_WHEN_EMPTY, SCHEMA_RANK3_FEATURES, SCHEMA_RANK3_LEAD_WORD,
    SCHEMA_PRESENT_RANK_BY_Y, SCHEMA_PRESENT_RANK_BY_Y_MIDDLE, SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW,  # lane w708b
    SCHEMA_VALUE_TEXT,  # lane leftovers-b (`_given_spelling`)
)
from core.member_convert import member_convert
from core.member_convert import member_convert_published  # 2026-12-17: an attribute read writes the one NaN word
from core.nan_canon import NAN_CANON_ON, nan_canon_dtype, nan_canon_words
from core.admitted_values import admitted_values_finite  # lane w15-audit: an assigned attribute's finite scan
from core.admitted_refusals import admitted_finite_wording  # (its words, the one non-finite text)

comptime _BYTES = MutPointer[UInt8, MutUntrackedOrigin]


def schema_method_find(e: SchemaEstimator, name: String) -> Int:
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per lookup)
        if e.methods[i].name == name:
            return i
    return -1


def schema_attribute_find(e: SchemaEstimator, name: String) -> Int:
    for i in range(len(e.attributes)):  # small-loop(the estimator's attributes, once per lookup)
        if e.attributes[i].name == name:
            return i
    return -1


def schema_attribute_index(e: SchemaEstimator, name: String) raises -> Int:
    """The index of attribute `name` of `e`, or THE core's one refusal of an unknown attribute in Python's words (lane
    thin7-core, thin6-g3 T11: the C root's `_attribute_index` and the Mojo API's three copies of the text call this).
    Once per attribute read."""
    var which = schema_attribute_find(e, name)
    if which < 0:
        raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "'")
    return which


struct SchemaAttributeRead(Copyable, Movable):
    """Where an attribute is: `rows` x `cols` elements of `dtype`; `held` True: the one int64 `value` (a
    fitted-shape entry); else row i at `data + (i * stride) * element size` (a view of the state's words, valid
    until the next operation on that state)."""
    var rows: Int
    var cols: Int
    var dtype: Int
    var data: Int
    var stride: Int
    var held: Bool
    var value: Int64
    var owned: List[UInt64]  # the words themselves when they are no state's (the classes of a labelled fit)
    # lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 2.6): the bytes (dtype MEMBER_U8) are TEXT values, each followed by
    # a NUL byte (the C library answers MOJOLEARN_DTYPE_TEXT 5)
    var text: Bool
    # Python's None (SCHEMA_ATTR_NONE, audit-p3-n-rand N-1): rows 0, cols 0, nothing copied (capi answers
    # MOJOLEARN_DTYPE_NONE 14)
    var none: Bool

    def __init__(out self, rows: Int, cols: Int, dtype: Int, data: Int, stride: Int):
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.data = data
        self.stride = stride
        self.held = False
        self.value = Int64(0)
        self.owned = List[UInt64]()
        self.text = False
        self.none = False

    def __init__(out self, value: Int):
        self.rows = 1
        self.cols = 1
        self.dtype = MEMBER_I64
        self.data = 0
        self.stride = 1
        self.held = True
        self.value = Int64(value)
        self.owned = List[UInt64]()
        self.text = False
        self.none = False

    def __init__(out self, var owned: List[UInt64], dtype: Int):
        """A vector of 8-byte words the read owns (int64 or float64 by `dtype`)."""
        self.rows = 1
        self.cols = len(owned)
        self.dtype = dtype
        self.data = 0
        self.stride = len(owned)
        self.held = False
        self.value = Int64(0)
        self.owned = owned^
        self.text = False
        self.none = False

    def element_bytes(self) -> Int:
        return MemberMatrix(0, 1, 1, self.dtype).element_bytes()

    def bytes(self) -> Int:
        return self.rows * self.cols * self.element_bytes()


def schema_attribute_item_rank(attr: SchemaAttributeRead) -> Int:
    """THE RANK OF A LIST ITEM as the languages present it (lane thin7-core, item 1 (d); was python_capi `_read_item`'s
    "one row is a vector" and Lean's `rows <= 1 ? 1 : 2`): -1 None, 0 one held integer, 1 a single-row item (its
    `cols` values), else 2 (rows x cols; a TEXT item's NUL-ended values as stored). Once per item read."""
    if attr.none:
        return -1
    if attr.held:
        return 0
    if not attr.text and attr.rows == 1:
        return 1
    return 2


def schema_attribute_item_shape(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                                which: Int, item: Int, attr: SchemaAttributeRead) raises -> List[Int]:
    """THE PRESENTED SHAPE OF LIST ITEM `item` (already read as `attr`): [rank, extent 0, ...]. An attribute whose items'
    shapes another list attribute holds (SchemaAttribute.item_shapes_at, GEN "item_shapes_from": a CNN's weights by
    weight_shapes_; lane thin7-core, item 1, was python_capi `_MethodAttribute`'s reshape) answers that item's shape,
    its element count checked against the read (refused in words, never reshaped wrong); any other item the
    `schema_attribute_item_rank` rule ([cols] or [rows, cols]; [] one integer; [-1] None). Once per item read."""
    var out = List[Int]()
    ref a = e.attributes[which]
    if a.item_shapes_at >= 0 and not attr.none and not attr.text:
        var shape_read = schema_attribute_item(plan, record, state, e, a.item_shapes_at, item)
        var r = shape_read.rows * max(shape_read.cols, 1)
        var dims = List[Int64](length=max(r, 1), fill=Int64(0))
        if r > 0:
            schema_attribute_copy(shape_read, Int(dims.unsafe_ptr()), r * 8, MEMBER_I64)
        var count = 1
        out.append(r)
        for k in range(r):  # small-loop(one item's axes: at most 8)
            count *= Int(dims[k])
            out.append(Int(dims[k]))
        if r > 8 or count != attr.rows * max(attr.cols, 1):
            raise Error("ValueError: mojolearn core: " + e.name + "." + a.name + " item " + String(item) + " holds "
                + String(attr.rows * max(attr.cols, 1)) + " values; its stated shape holds " + String(count))
        return out^
    var rank = schema_attribute_item_rank(attr)
    out.append(rank)
    if rank == 1:
        out.append(attr.cols)
    elif rank == 2:
        out.append(attr.rows)
        out.append(attr.cols)
    return out^


def schema_attribute_assign(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                            which: Int, src: Int, rows: Int, cols: Int, dtype: Int) raises:
    """ASSIGN fitted attribute `which` of `state` (lane thin7-core, item 2; the old package's IncrementalPCA /
    KernelPCA took an assigned components_ / eigenvectors_ into their next call, e8b04101e1^ bindings/mojolearn/
    _decomp_ipca.py): only an attribute the schema declares "assignable" (a whole numeric export block); the new
    values are `rows` x `cols` dense float32 / float64 / int32 / int64 words at `src` (row-major, or column-major with
    MEMBER_LAYOUT_COLUMN_MAJOR in `dtype`), the attribute's CURRENT shape (read once here, the state's own refusal when
    unfitted). They are imported into the state's block by the member's IMPORT (the one op a model load writes blocks
    with), converted once to float32 row-major unless they are that already. Every refusal is in Python's words
    (AttributeError for an attribute that is not assignable, ValueError for a shape, TypeError for a dtype). Once per
    assignment; nothing on any call path."""
    if which < 0 or which >= len(e.attributes):
        raise Error("ValueError: mojolearn core: " + e.name + " has no attribute " + String(which))
    ref a = e.attributes[which]
    if not a.assignable or a.source != SCHEMA_ATTR_BLOCK:
        raise Error("AttributeError: " + e.name + "." + a.name + " is a fitted attribute the core holds and is read-only:"
            + " fit again (or set the parameter it comes from with set_params) to change it")
    if src == 0 or rows < 0 or cols < 0:
        raise Error("ValueError: " + e.name + "." + a.name + ": the assigned array is NULL or has a negative extent")
    var now = schema_attribute_read(plan, record, state, e, which)  # the fitted shape (unfitted: the state's words)
    var rows_in = rows
    var cols_in = cols
    if now.rows == 1 and rows == now.cols and cols == 1 and rows != 1:
        # lane core11 (thin9-g2 FOR core11 3): a VECTOR attribute (one row) assigned a column (n x 1, MATLAB's matrix as
        # given) is the same n contiguous values in either order: taken as the row. One compare per assignment
        rows_in = 1
        cols_in = rows
    if now.rows != rows_in or now.cols != cols_in:
        raise Error("ValueError: " + e.name + "." + a.name + " has shape (" + String(now.rows) + ", "
            + String(now.cols) + "); the assigned array has shape (" + String(rows) + ", " + String(cols) + ")")
    var n = rows_in * cols_in
    var held = List[Float32]()
    var address = src
    var kind = dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and rows_in > 1 and cols_in > 1
    if kind != MEMBER_F32 and kind != MEMBER_F64 and kind != MEMBER_I32 and kind != MEMBER_I64:
        raise Error("TypeError: " + e.name + "." + a.name + " takes real numbers (float32, float64, int32, int64)")
    if kind != MEMBER_F32 or column_major:
        # one conversion of the assigned values into float32 row-major (once per assignment), by the core's one
        # converter (core/member_convert.mojo: row tasks over the host's cores; lane core-audit: was a serial loop of
        # its own over every element). A column-major src is the row-major (cols x rows) matrix of stride `rows`,
        # written COLUMN-major as (cols x rows): element (c, r) at c + r * cols, i.e. (r, c) row-major
        held = List[Float32](length=max(n, 1), fill=Float32(0))
        if column_major:
            member_convert(src, kind, rows_in, Int(held.unsafe_ptr()), MEMBER_F32, cols_in, rows_in, True)
        else:
            member_convert(src, kind, cols_in, Int(held.unsafe_ptr()), MEMBER_F32, rows_in, cols_in, False)
        address = Int(held.unsafe_ptr())
    if not admitted_values_finite(address, n):
        # lane w15-audit (w14-core item 4): a NaN or an infinity is refused BEFORE the member's IMPORT, so the state keeps
        # its fitted block unchanged (the strided and the dense C forms alike; neither scanned before). One scan of the
        # assigned values over the host's cores, once per assignment
        raise Error("ValueError: " + admitted_finite_wording(e.name, a.name))
    var call = MemberCall(plan.route, state)
    call.block = a.block
    # one block into a fitted state as THE SETTABLE ATTRIBUTE's live set (lane w14-core item 2: MEMBER_IMPORT_SET, the one
    # flag `_set_live` sends too): the member replaces that block at its fitted size and the state stays fitted; never
    # MEMBER_IMPORT_DONE. The record is untouched (no forget_fit): its fitted word stays true
    call.flags = MEMBER_IMPORT_SET
    call.x = MemberMatrix(address, rows_in, cols_in, MEMBER_F32)
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = len(held)  # read through `address` by the IMPORT above: alive past it


def _code_fit_output_counts(plan: MemberPlan, state: Int, e: SchemaEstimator) raises -> List[Int]:
    """Each output's class count of a MULTI-OUTPUT fit on class codes (lane owed-core, 2026-12-10; fix-round2-AUDIT
    doubt), empty for a one-output fit: the estimator's `n_classes_per_output_` block (the y_outputs classifiers:
    ensemble/forest_member_run.mojo FM_BLOCK_CLASSES_PER_OUTPUT, cluster/neighbors_member.mojo
    NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT; int64 1 x outputs, Python's None (MEMBER_NONE) for one output), exported
    directly (no call back into `schema_attribute_read`: no recursion on this path). An estimator without that
    attribute fits one output. One name scan and one export, once per classes_ read of a code fit."""
    var counts = List[Int]()
    var which = schema_attribute_find(e, String("n_classes_per_output_"))
    if which < 0:
        return counts^
    var call = MemberCall(plan.route, state)
    call.block = e.attributes[which].block
    try:
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    except error:
        # owed-core audit: a state of the class that has no such block for THIS kind (a k-NN regressor's slot answers
        # "has no attribute 'n_classes_per_output_'") fits one output; classes_ then answers in its own words, never
        # in n_classes_per_output_'s. Any other refusal stands
        if String(error).startswith("AttributeError:"):
            return counts^
        raise error^
    var view = call.dst
    if view.dtype == MEMBER_NONE or view.rows * view.cols < 2:
        return counts^
    if view.dtype != MEMBER_I64 or (view.rows != 1 and view.cols != 1):
        raise Error("RuntimeError: mojolearn core: " + e.name + ".n_classes_per_output_ is stored with dtype "
            + String(view.dtype) + " as " + String(view.rows) + " x " + String(view.cols) + ", the schema says int64 1 x "
            + "outputs")
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride * 8)
    var step = 1 if view.rows == 1 else view.stride
    for j in range(view.rows * view.cols):  # small-loop(the outputs)
        counts.append(Int(words[unsafe_offset=j * step]))
    return counts^


def _code_fit_classes(count: Int) -> List[UInt64]:
    """The classes of one output of a fit on class codes: the codes 0 .. count-1 as int64 words."""
    var codes = List[UInt64](capacity=max(count, 0))
    for c in range(count):  # small-loop(one output's fitted classes)
        codes.append(UInt64(c))
    return codes^


def schema_attribute_read(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                          which: Int) raises -> SchemaAttributeRead:
    """Attribute `which` (an index of `e.attributes`) of the fitted `state`, whose owner holds `record`
    (core/member_schema_state.mojo) (module note). An unfitted state is refused by its export or its shape read, in
    the member's words."""
    if which < 0 or which >= len(e.attributes):
        raise Error("ValueError: mojolearn core: " + e.name + " has no attribute " + String(which))
    # the state's mask and public class (the schema estimator it was made from, spec C30, else the capability mask's
    # rule), read in its record (lane CAPI-STATE: were a metadata call and a locked scan of every live state)
    var mask = record.mask
    if not record.is_class(e.name):
        raise Error("ValueError: mojolearn core: this state is a " + record.name + ", not a " + e.name)
    ref a = e.attributes[which]  # read in place (lane LOOP-SPINE: was a copy of the attribute per read)
    if a.source == SCHEMA_ATTR_NONE:
        # Python's None (audit-p3-n-rand N-1): no value, nothing to copy, fitted or not
        var absent = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
        absent.none = True
        return absent^
    if a.source == SCHEMA_ATTR_PENDING:
        raise Error(a.text)  # not served by the C library yet (spec C26), in the schema's words
    if record.cleared and a.source != SCHEMA_ATTR_CONSTANT:
        # decision (p): a refused refit of a class that forgets its fit (the forests): every fitted attribute is
        # scikit-learn's NotFittedError until a fit succeeds (the record's kept words); one Bool for every other read
        raise Error(record.call_refusal)
    for k in range(len(record.absent_attributes)):  # small-loop(the attributes a loaded file does not hold: empty unless loaded)
        if record.absent_attributes[k] == a.name:
            # a model file that does not hold it (audit-p3-s1 SN2): Python's loaded model has no such attribute
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "'")
    if a.when_at >= 0:
        # "when_word" (lane AUDIT-RSCE): an attribute the Python class sets only for some values of a parameter
        # (HighlyVariableGenes: dispersions_ for 'seurat' / 'cell_ranger', variances_ for 'seurat_v3', which share
        # a block); read from the record's NEW words, once per read
        var present = False
        if a.when_at < len(record.words):
            var word = Int(record.words[a.when_at])
            for k in range(len(a.when_in)):  # small-loop(the values of one attribute's condition, once per read)
                if a.when_in[k] == word:
                    present = True
        if not present and a.when2_at >= 0 and a.when2_at < len(record.words):
            # (round 2) the second condition, OR-ed (StandardScaler mean_: with_mean or with_std)
            var word2 = Int(record.words[a.when2_at])
            for k in range(len(a.when2_in)):  # small-loop(the values of the second condition)
                if a.when2_in[k] == word2:
                    present = True
        if not present and (a.present_bits & SCHEMA_PRESENT_NONE_UNLESS_WORD) != 0:
            # "none_unless_word" (lane parity-wiring; parity-main G11 W2, G12 W3): the condition's None form, as the
            # Python class set the attribute to None (StandardScaler mean_ with with_mean=False, SelfOrganizingMap
            # labels_ with map=False)
            var unset = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
            unset.none = True
            return unset^
        if not present:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "'")
    if a.source == SCHEMA_ATTR_LIST and ((a.present_bits & SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW) == 0
                                         or _listed_items(plan, state, e, a) != 1):
        # a list of arrays (lane R1 READER-3): its count by `schema_attribute_items`, each item by
        # `schema_attribute_item` (the C library's mojolearn_estimator_attribute_info / _item). Audit w743a: the one
        # item of a "vector_when_one_row" list is the attribute itself, its first block read whole below
        # (DummyClassifier.class_prior_ of a fit on one output)
        raise Error("TypeError: mojolearn core C API: " + e.name + "." + a.name + " is a list of arrays: read its count "
            + "with mojolearn_estimator_attribute_info and each item with mojolearn_estimator_attribute_item")
    if a.source == SCHEMA_ATTR_STATE:
        # decision (d): a NEW state handle the caller owns, made by core/member_host_door.mojo
        # `member_host_attribute_state` and minted by the C library (one form with best_estimator_'s)
        raise Error("TypeError: mojolearn core C API: " + e.name + "." + a.name + " is an estimator: read it with "
            + "mojolearn_estimator_result (an int64 state handle the caller frees)")
    if a.source == SCHEMA_ATTR_CONSTANT:
        # a fixed value is still a FITTED attribute (Ridge.solver_ 'eig', precision_, fit_status_: Python sets each at
        # fit and has none before; audit-p3-m-nb SN6): an unfitted state is refused by its shape read, in the
        # member's words
        if plan.family != MEMBER_FAMILY_NN_BLOCK and plan.family != MEMBER_FAMILY_LM_TOKENIZER:
            # lane smoke-rest (smoke 17b5d89640: the mamba model-file lanes' weight_format, the lm_corpus lanes'
            # ENDOFTEXT refused "no fitted-shape reading for the NnBlock / LmTokenizer member family"): a state of
            # these two families is made whole by its construction (a block's weights by load_state_dict, a
            # tokenizer's vocabulary by its loader), never fitted, and has no fitted shape; its class constants exist
            # on every state. Two compares per constant read
            _ = member_host_shape(plan, state, mask, record.fitted_shape)
        if a.text.byte_length() > 0:
            # a constant text (dtype text): its UTF-8 bytes and a NUL, the one form of every TEXT read (audit-p3-m-nb
            # SN6: it answered MEMBER_U8 bytes with no NUL, unlike every other text attribute)
            var shown = List[UInt8]()
            var bytes = a.text.as_bytes()
            for b in range(len(bytes)):  # small-loop(the bytes of one constant text, once per read)
                shown.append(bytes[b])
            shown.append(UInt8(0))
            return _text_read(shown^)
        # a number in its DECLARED dtype (M-MANI SN5: input_copied_ U8 was answered float64, xneighbors fit_status_
        # I64 likewise): U8 one byte 0 / 1, I64 / I32 an int64 word, else float64
        if a.dtype == MEMBER_U8 or a.as_dtype == SCHEMA_AS_BOOL:
            var bits = List[UInt64](length=1, fill=UInt64(1) if a.constant != 0.0 else UInt64(0))
            var flag = SchemaAttributeRead(bits^, MEMBER_U8)
            flag.cols = 1
            flag.stride = 1
            return flag^
        if a.dtype == MEMBER_I64 or a.dtype == MEMBER_I32 or a.as_dtype == MEMBER_I64:
            return SchemaAttributeRead(Int(a.constant))
        var one = List[UInt64](length=1, fill=bitcast[DType.uint64](a.constant))
        return SchemaAttributeRead(one^, MEMBER_F64)
    if a.source == SCHEMA_ATTR_MODE_TEXT:
        # numeric_mode_ (lane M-NB SN3): the state's route mode as TEXT, a fitted attribute (the route's mode word: 1
        # identical, 0 fast, core/device_route.mojo `DeviceRoute`)
        _ = member_host_shape(plan, state, mask, record.fitted_shape)
        var word = String("identical") if plan.route.mode == 1 else String("fast")
        var shown = List[UInt8]()
        var mode_bytes = word.as_bytes()
        for b in range(len(mode_bytes)):  # small-loop(the bytes of the mode's name)
            shown.append(mode_bytes[b])
        shown.append(UInt8(0))
        return _text_read(shown^)
    if a.source == SCHEMA_ATTR_FIT_COPIED:
        # input_copied_ / fortran_copied_ (lanes M-NB SN4, M-SVM SN3, M-FCST SN5, M-XDEC G3): whether the core's cast
        # copied the fit's input (core/member_host_door.mojo `_fit_steps`), one byte 0 / 1, a fitted attribute
        _ = member_host_shape(plan, state, mask, record.fitted_shape)
        var copied = List[UInt64](length=1, fill=UInt64(1) if record.copied else UInt64(0))
        var copied_read = SchemaAttributeRead(copied^, MEMBER_U8)
        copied_read.cols = 1
        copied_read.stride = 1
        return copied_read^
    if a.source == SCHEMA_ATTR_NEW_WORDS:
        # the state's NEW words (lane M-XNB SN1: LogisticRegressionCV's Cs_, the grid core/xlinear_schema.mojo
        # `xlinear_schema_finish` wrote once at construction, which the door publishes from the same words), present
        # after a fit as Python publishes them: an unfitted state is refused by its shape read, in the member's words
        if not record.fitted:
            # Python publishes NEW-word attributes at fit (LogisticRegressionCV.Cs_): absent before it (sfix-misc 3,
            # applied by SFIX-CORE: the XLinear shape read answered "NotImplementedError ... no fitted-shape reading")
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "'")
        _ = member_host_shape(plan, state, mask, record.fitted_shape)
        var count = Int(record.words[a.arg1]) if a.arg1 >= 0 and a.arg1 < len(record.words) else -1
        if count < 0 or a.arg0 + count > len(record.words):
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads NEW words the state does "
                + "not hold")
        var owned = List[UInt64](capacity=count)
        for k in range(count):  # small-loop(the words of one attribute, once per read)
            owned.append(bitcast[DType.uint64](record.words[a.arg0 + k]))
        return SchemaAttributeRead(owned^, MEMBER_F64)
    if a.source == SCHEMA_ATTR_REPEAT:
        # element arg0 of the block, repeated once per row of block arg1 (audit-p3-m-xnb SN3: LogisticRegressionCV C_,
        # the chosen C once per row of coef_, bindings/member_xlinear_boundary_door.mojo:870-873); two exports, once
        # per read
        var rows_of = MemberCall(plan.route, state)
        rows_of.block = a.arg1
        _ = member_call(plan.member, MEMBER_OP_EXPORT, rows_of)
        var count = rows_of.dst.rows
        var one = MemberCall(plan.route, state)
        one.block = a.block
        _ = member_call(plan.member, MEMBER_OP_EXPORT, one)
        var v = one.dst
        if v.dtype != MEMBER_F64 or v.cols <= 0 or a.arg0 >= v.rows * v.cols or count < 1:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads element " + String(a.arg0)
                + " of a float64 block the state does not hold")
        var at = v.data + (v.offset * v.stride + (a.arg0 // v.cols) * v.stride + a.arg0 % v.cols) * 8
        var word = bitcast[DType.uint64](MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
        return SchemaAttributeRead(List[UInt64](length=count, fill=word), MEMBER_F64)
    if a.source == SCHEMA_ATTR_SHAPE:
        var shape = member_host_shape(plan, state, mask, record.kind, record.fitted_shape)
        if a.index >= len(shape) or shape[a.index] < 0:
            raise Error("AttributeError: mojolearn core C API: " + e.name + "." + a.name + " is not served yet (the "
                + "fitted state does not say its training rows)")
        return SchemaAttributeRead(shape[a.index])
    if a.source == SCHEMA_ATTR_LABELS:
        # the classes of a fit on numeric labels (core/member_labels.mojo; lane CORE-ADMIT), in their own dtype; an
        # unfitted state is refused by its shape read, in the member's words
        # an IMPORTED tree model (ImportedTreeModel, the Explain family) is never fitted: its labels are kept at the
        # construction (core/member_host_door.mojo `_imported_labels`) and it has no fitted shape to read, so the
        # read that refuses an unfitted state is skipped for it (it refused classes_ 'no fitted-shape reading for the
        # Explain member family'). One compare for every other read
        var fitted = List[Int]()
        if len(record.labels) == 0 or plan.family != MEMBER_FAMILY_EXPLAIN:
            fitted = member_host_shape(plan, state, mask, record.fitted_shape)
        if len(record.labels) == 0:
            # A FIT ON CLASS CODES (lane fix-round2; DECIDED, wave6_common: class labels are the core's): its classes
            # are the codes themselves, 0 .. k-1 as int64 (np.unique of the int codes), k the fitted class count (the
            # shape read above, entry 2: the fit's class count or the member's own), as SCHEMA_ATTR_CODES_AS_LABELS
            # already answers a code fit's codes (below). It was refused ("its labels are the adapter's own"), so
            # logistic_inference refused every LogisticRegression fitted on codes. One small list per read.
            # Lane owed-core (fix-round2-AUDIT doubt): a MULTI-OUTPUT fit on codes answered ONE list 0..k-1; it answers
            # the form a multi-output fit on labels answers (below): every output's classes in turn, 0 .. k_j-1 for
            # output j (k_j its `n_classes_per_output_`), and one list per output by item (`schema_attribute_items`,
            # `schema_attribute_item`). One export more per read of a code fit; nothing for a labelled fit
            var per = _code_fit_output_counts(plan, state, e)
            if len(per) > 1:
                var joined = List[UInt64]()
                for j in range(len(per)):  # small-loop(the outputs)
                    for c in range(per[j]):  # small-loop(one output's fitted classes)
                        joined.append(UInt64(c))
                return SchemaAttributeRead(joined^, MEMBER_I64)
            var k = fitted[2] if len(fitted) > 2 else 0
            if k <= 0:
                # owed-core audit (measured on the box, round 6 C smoke: 26 lines): a state with no labels and no class
                # count (a label transformer's fit, a search over a REGRESSOR, which has no classes_ at all) answered a
                # RuntimeError here since fix-round2, which refused mojolearn_member_digest (it skips only an
                # AttributeError, core/member_digest.mojo) of LabelEncoder / LabelBinarizer / MultiLabelBinarizer and
                # five GridSearchCV verify lanes. Such a state's classes_ is ABSENT, in the words it had before
                raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "': it "
                    + "was not fitted on class labels")
            return SchemaAttributeRead(_code_fit_classes(k), MEMBER_I64)
        if record.labels[0].is_text():
            # TEXT classes (lane P3-W1B): the classes' UTF-8 values, each followed by a NUL, in class order (rows 1,
            # cols their byte count, as every TEXT attribute); item c by `schema_attribute_item`. A multi-output fit's
            # are every output's classes in turn, as its numeric ones below
            var shown = record.labels[0].text_bytes()
            for j in range(1, len(record.labels)):  # small-loop(the other outputs)
                shown.extend(record.labels[j].text_bytes())
            return _text_read(shown^)
        if len(record.labels) > 1:
            # audit labels-2d D5: a MULTI-OUTPUT fit's whole classes_ is every output's classes in turn (the columns of
            # its predict_proba, sum k_j), never output 0's alone; each output's by item (`schema_attribute_item`,
            # classes_ presented as a list). One length test for every other read
            var joined = List[UInt64]()
            for j in range(len(record.labels)):  # small-loop(the outputs)
                for c in range(len(record.labels[j].words)):  # small-loop(one output's classes)
                    joined.append(record.labels[j].words[c])
            return SchemaAttributeRead(joined^, record.labels[0].dtype)
        return SchemaAttributeRead(record.labels[0].words.copy(), record.labels[0].dtype)
    var call = MemberCall(plan.route, state)
    call.block = a.block
    try:
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    except error:
        # "'{estimator}' object has no attribute ..." of a member that does not know the caller's class (the
        # forecasters' info_ / model_ / seasonal_states_; audit-p3-m-fcst SN A); the raise edge only
        raise Error(state_attribute_refusal(e.name, a.name, schema_class_named(String(error), e.name)))
    var view = call.dst
    if view.dtype == MEMBER_NONE:
        # the member answered Python's None for THIS state (core/member_abi.mojo MEMBER_NONE, rows 0: SCVI
        # validation_curve_ without validation data, an NN layer's grads before a backward), as SCHEMA_ATTR_NONE answers
        # it (rt-classical: it was refused as "stored with dtype 14, the schema says 0", which refused SCVI's training
        # digest). One compare per read
        var none_read = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
        none_read.none = True
        return none_read^
    # lane wiring-rows (parity-main G05 W5): a `dtype_from_block` attribute's block is TEXT only when the member marks
    # it TEXT (SCHEMA_DTYPE_TEXT: mixedmodels groups_ of text labels); its U8 block is a uint8 / bool block of numbers
    # (Sequential classes_ of a uint8 / bool y), answered in its own dtype below. A schema TEXT attribute keeps reading
    # a U8 block as text. One compare more per read
    # A block the MEMBER marks TEXT (SCHEMA_DTYPE_TEXT, never a numeric dtype word) is text whatever the schema's dtype:
    # CoxPHFitter.strata_ of a fit on TEXT strata (survival/survival_member.mojo export; a numeric fit's is float64)
    # was refused 'stored with dtype 4, the schema says 1'. A U8 block stays text only where the schema says TEXT
    # (lane w971a: or a codes_as_labels attribute whose member answers the labels themselves, as texts)
    if ((a.source == SCHEMA_ATTR_BLOCK and ((view.dtype == MEMBER_U8 and a.dtype == SCHEMA_DTYPE_TEXT)
                                            or view.dtype == SCHEMA_DTYPE_TEXT))
            or (a.source == SCHEMA_ATTR_CODES_AS_LABELS and view.dtype == SCHEMA_DTYPE_TEXT)):
        # a TEXT export block (audit-p3-n-surv SN-TEXT: label_, ci_labels_, param_names_, a TEXT fit's strata_;
        # audit-p3-n-mixbayes R1-G: groups_ of text labels): the member's UTF-8 values, each followed by a NUL (rows x
        # cols bytes; 0 x 0: no value, Python's None), copied into the one TEXT form; one compare for every other read
        var count = view.rows * view.cols if view.rows > 0 and view.cols > 0 else 0
        var shown = List[UInt8](length=count, fill=UInt8(0))
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride)
        for b in range(count):  # small-loop(the bytes of one text attribute, once per read)
            shown[b] = src[unsafe_offset=b]
        return _text_read(shown^)
    # "as": "I32" is a relabel of float32 slots (`_converted`): its block must still be stored as the schema's F32
    var converted = ((a.as_dtype != -1 and a.as_dtype != MEMBER_I32) or a.negate
                     or a.source == SCHEMA_ATTR_CODES_AS_LABELS)
    # a block_dim attribute is the block's row or column count (below), whatever the block's dtype: its schema
    # dtype is the count's (lane cfix-d SHARED FIX 2: LocalOutlierFactor.n_neighbors_, the cols of a float32 block); a
    # `dtype_from_block` attribute answers the block's own dtype (audit-p3-n-mixbayes R1-G)
    # w5-python: an ESTIMATOR attribute (a state handle: a decode session's state, an optimizer's lr_schedule) is stored
    # as its int64 C handle, as core/result_store.mojo stores a MEMBER_ESTIMATOR field; was refused "stored with dtype
    # 3, the schema says 13" at every read (Python's DecodeSession.close answers its state). One compare more per read
    var handle = a.dtype == MEMBER_ESTIMATOR and view.dtype == MEMBER_I64
    if (view.dtype != a.dtype and not converted and not handle and a.source != SCHEMA_ATTR_BLOCK_DIM
            and a.source != SCHEMA_ATTR_TEXT_CODES and not a.dtype_from_block):
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is stored with dtype "
            + String(view.dtype) + ", the schema says " + String(a.dtype))
    var element = view.element_bytes()
    var first = view.data + view.offset * view.stride * element
    if a.zero_at >= 0:
        # refuse_unless_zero (spec C26): a word of the block that must be 0 for the attribute to exist
        if view.dtype != MEMBER_F64 or a.zero_at >= view.rows * view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads word " + String(a.zero_at)
                + " of a block that has none")
        var word = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=first)[unsafe_offset=a.zero_at]
        if word != 0.0:
            raise Error(a.text.replace("{value}", String(Int(word))))
    if a.source == SCHEMA_ATTR_BLOCK_DIM:
        return SchemaAttributeRead(view.rows if a.arg0 == 0 else view.cols)
    if a.source == SCHEMA_ATTR_TEXT_CODES:
        if a.spelling_of.byte_length() > 0 and view.rows * view.cols == 1:
            # lane leftovers-b (parity-main G07 W2): the named parameter AS GIVEN when it is the answer up to case
            var spelled = _given_spelling(record, a, view, first)
            if spelled.byte_length() > 0:
                var bytes = List[UInt8](capacity=spelled.byte_length() + 1)
                var span = spelled.as_bytes()
                for b in range(len(span)):  # small-loop(the bytes of one text value)
                    bytes.append(span[b])
                bytes.append(UInt8(0))
                return _text_read(bytes^)
        return _text_codes(e, a, view, first)
    if a.source == SCHEMA_ATTR_COLUMN:
        if a.arg0 >= view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is column " + String(a.arg0)
                + " of a block of " + String(view.cols) + " columns")
        return _converted(a, SchemaAttributeRead(view.rows, 1, view.dtype, first + a.arg0 * element, view.stride))
    if a.source == SCHEMA_ATTR_COLUMNS:
        # the first SCALARS[arg0] columns
        var scalars = MemberCall(plan.route, state)
        scalars.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, scalars)
        if scalars.dst.dtype != MEMBER_F64 or a.arg0 >= scalars.dst.rows * scalars.dst.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads SCALARS["
                + String(a.arg0) + "], which the state does not hold")
        var count = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.dst.data)[unsafe_offset=a.arg0])
        if count < 0 or count > view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is " + String(count)
                + " columns of a block of " + String(view.cols))
        return _converted(a, SchemaAttributeRead(view.rows, count, view.dtype, first, view.stride))
    if a.source == SCHEMA_ATTR_LIST_FROM:
        # the elements of a dense block from element arg0 to its end, a vector (afam1-e2 A6: DictionaryLearning /
        # SparsePCA error_ from SCALARS 4)
        var total = view.rows * view.cols
        if view.rows > 1 and view.stride != view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads a dense block")
        var count = total - a.arg0 if total > a.arg0 else 0
        return _converted(a, SchemaAttributeRead(1, count, view.dtype, first + a.arg0 * element, count))
    if a.source == SCHEMA_ATTR_STRIDE or a.source == SCHEMA_ATTR_PART:
        # elements of a 1 x m block: every arg1-th from arg0 (STRIDE), or the arg0-th of arg1 equal parts (PART)
        var m = view.rows * view.cols
        if view.rows > 1 and view.stride != view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads a dense block")
        if a.source == SCHEMA_ATTR_STRIDE:
            var step = a.arg1 if a.arg1 > 0 else 1
            var count = (m - a.arg0 + step - 1) // step if m > a.arg0 else 0
            return _converted(a, SchemaAttributeRead(count, 1, view.dtype, first + a.arg0 * element, step))
        var parts = a.arg1 if a.arg1 > 0 else 1
        var size = m // parts
        return _converted(a, SchemaAttributeRead(1, size, view.dtype, first + a.arg0 * size * element, size))
    if a.source == SCHEMA_ATTR_CODES_AS_LABELS:
        # the block's class codes printed as the fit's labels (core/member_labels.mojo)
        if view.rows * view.cols <= 0:
            # lack-b3 W-NONE (lane wire-core2): an empty codes block is Python's None (RadiusNeighborsClassifier's
            # outlier_label_ with no outlier label), as SCHEMA_ATTR_NONE answers it. One compare per read
            var none_read = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
            none_read.none = True
            return none_read^
        if view.dtype == MEMBER_I64 and (call.out_dtype == MEMBER_I64 or call.out_dtype == MEMBER_F64):
            # lane w971a: the labels themselves, `out_dtype` their type: a member whose codes name labels that classes_
            # does not hold (SelfTrainingClassifier's transduction_ over a frozen classifier: y's own beside that
            # classifier's). Codes are int32 or float64 words. One compare per read
            return SchemaAttributeRead(view.rows, view.cols, call.out_dtype, first, view.stride)
        if len(record.labels) == 0:
            return _converted(a, SchemaAttributeRead(view.rows, view.cols, view.dtype, first, view.stride))
        ref found = record.labels
        if found[0].is_text():
            # TEXT classes (lane P3-W1B): each code printed as its class's text, NUL-ended, row-major
            var shown = List[UInt8]()
            for i in range(view.rows):  # small-loop(the rows of one fitted attribute, once per read)
                for j in range(view.cols):  # small-loop(the columns of one row)
                    var at = first + (i * view.stride + j) * element
                    var code = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[]) if view.dtype == MEMBER_I32 else Int(
                        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
                    if code < 0 or code >= found[0].count():
                        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " holds the code "
                            + String(code) + ", which names none of the fit's " + String(found[0].count()) + " classes")
                    var one = found[0].text_item(code)
                    for b in range(len(one)):  # small-loop(the bytes of one class)
                        shown.append(one[b])
            return _text_read(shown^)
        var n = view.rows * view.cols
        var labels = List[UInt64](length=n, fill=UInt64(0))
        for i in range(view.rows):  # small-loop(the rows of one fitted attribute, once per read)
            for j in range(view.cols):  # small-loop(the columns of one row)
                var at = first + (i * view.stride + j) * element
                var code = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[]) if view.dtype == MEMBER_I32 else Int(
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
                if code >= 0 and code < found[0].count():
                    labels[i * view.cols + j] = found[0].words[code]
                elif code == -1:
                    # lane w550-a7: the code -1 of a row still unlabelled (SelfTrainingClassifier's transduction_) is
                    # scikit-learn's marker, the label -1, in the labels' own type; no other attribute holds it
                    labels[i * view.cols + j] = bitcast[DType.uint64](Int64(-1)) if found[0].dtype == MEMBER_I64 else (
                        bitcast[DType.uint64](Float64(-1.0)))
        var as_labels = SchemaAttributeRead(labels^, found[0].dtype)
        as_labels.rows = view.rows
        as_labels.cols = view.cols
        as_labels.stride = view.cols
        return as_labels^
    # the original sources, then C26's modifiers (`as`, `negate`; none: the view as it is, no copy)
    if a.source == SCHEMA_ATTR_BLOCK_ROW:
        if view.rows == 0:
            # the member exported an EMPTY block: this fit has no such attribute (LinearDiscriminantAnalysis'
            # explained_variance_ratio_ under a solver that computes none), which Python answers with AttributeError;
            # the digest then leaves it out (core/member_digest.mojo `_absent`) instead of refusing (found by the
            # round-2 smoke, 2026-12-06). One compare per read.
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "'")
        if a.index >= view.rows:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is row " + String(a.index)
                + " of a block of " + String(view.rows) + " rows")
        return _converted(a, SchemaAttributeRead(1, view.cols, view.dtype, first + a.index * view.stride * element,
                                                 view.stride))
    if a.source == SCHEMA_ATTR_BLOCK_AT:
        if view.cols <= 0 or a.index >= view.rows * view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is element " + String(a.index)
                + " of a block of " + String(view.rows) + " x " + String(view.cols))
        var row = a.index // view.cols
        var col = a.index % view.cols
        var word_at = first + (row * view.stride + col) * element
        if a.none_negative and ((view.dtype == MEMBER_F64 and MutPointer[Float64, MutUntrackedOrigin](
                unsafe_from_address=word_at)[] < 0.0) or (view.dtype == MEMBER_I64 and MutPointer[
                Int64, MutUntrackedOrigin](unsafe_from_address=word_at)[] < 0)):
            # (lane integ2, nn2b2: an int64 word too, an optimizer's packed_ before its first step)
            # (lane lack-a3) Python's int-or-None: a negative word is None (a loaded GradientBoosting's best_iteration_
            # saved as -1); one Bool for every other read
            var none_read = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
            none_read.none = True
            return none_read^
        return _converted(a, SchemaAttributeRead(1, 1, view.dtype, word_at, 1))
    if (a.has_none_sentinel or (a.present_bits & SCHEMA_PRESENT_NONE_WHEN_EMPTY) != 0) and view.rows * view.cols <= 0:
        # lane core-labels-out (NOT_IN_CORE row 9): an EMPTY sentinel attribute is Python's None (OneHotEncoder.
        # drop_idx_ with drop=None), answered as SCHEMA_ATTR_NONE answers it; one Bool for every other read. Lane
        # w698c: THE ONE PLACE of "none_when_empty" too (MLP best_loss_ / best_validation_score_ / validation_scores_,
        # history_, DRLearner coef_): the plain read, the presented form, the container RESULT and the digest all see
        # the None (only the presented form did: a container one read as an empty list, a scalar one as a wrong size)
        var empty_read = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
        empty_read.none = True
        return empty_read^
    return _converted(a, SchemaAttributeRead(view.rows, view.cols, view.dtype, first, view.stride))


def schema_attribute_rank(record: MemberSchemaRecord, a: SchemaAttribute) -> Int:
    """The attribute's rank for THIS state (decision (f), audit-p3-m-mix S1 "shape_by_word"): `a.rank`, unless its rank
    follows the state's NEW word `rank_at` (`rank_by[words[rank_at]]` when that word is a valid index: GaussianMixture
    covariances_ by covariance_type). Once per read."""
    if a.rank_at >= 0 and a.rank_at < len(record.words):
        var at = Int(record.words[a.rank_at])
        if at >= 0 and at < len(a.rank_by):
            return a.rank_by[at]
    return a.rank


def schema_attribute_shape(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                           which: Int) raises -> List[Int]:
    """[rank, extent0, extent1, extent2] of attribute `which` of the fitted `state` (decision (f), the C library's
    mojolearn_estimator_attribute_shape): the read's rows x cols (no copy: `schema_attribute_read`'s view) with the
    state's rank (`schema_attribute_rank`): rank 0 none; 1 rows * cols; 2 rows, cols; 3 rows, f, cols / f with f the
    state's n_features_in_ (the fitted shape's features), refused in words when cols is not a multiple of f. Once per
    shape read."""
    var read = schema_attribute_read(plan, record, state, e, which)
    if e.attributes[which].shape_block >= 0 and not read.none and read.rows * read.cols > 0:
        # lane parity-large-c (G18): the state's own FULL shape of the attribute (SchemaAttribute.shape_block: Conv2d
        # weight_ (out, in / groups, kh, kw), a pool's indices_ in the last forward's shape), as origin/main's layer
        # doors shaped those arrays (bindings/xcnn_conv_native_door.mojo:207-215, xcnn_pool_native_door.mojo:736):
        # one export of a few float64 words, checked against the read's element count. Once per shape read
        var full = _shape_of_block(plan, state, e, which, read.rows * read.cols)
        var bits = e.attributes[which].present_bits
        if not record.y_matrix and (bits & (SCHEMA_PRESENT_RANK_BY_Y | SCHEMA_PRESENT_RANK_BY_Y_MIDDLE)) != 0:
            # lane w708b: the block states the shape of a y given as a matrix, whose target axis a vector y drops
            # (RidgeCV: intercept_ and best_score_ [1] a scalar, cv_results_ [n, 1, A] is [n, A])
            if (bits & SCHEMA_PRESENT_RANK_BY_Y) != 0 and full[0] == 1 and full[1] == 1:
                full = [0]
            elif (bits & SCHEMA_PRESENT_RANK_BY_Y_MIDDLE) != 0 and full[0] == 3 and full[2] == 1:
                full = [2, full[1], full[3]]
        return full^
    if (e.attributes[which].present_bits & SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW) != 0 and read.rows == 1:
        var row: List[Int] = [1, read.cols, 0, 0]  # lane w708b: one target's coefficients are a vector
        return row^
    var rank = schema_attribute_rank(record, e.attributes[which])
    var answer: List[Int] = [rank, 0, 0, 0]
    if rank == 1:
        answer[1] = read.rows * read.cols
    elif rank == 2:
        answer[1] = read.rows
        answer[2] = read.cols
    elif rank == 3 and e.attributes[which].rank3_kind != SCHEMA_RANK3_FEATURES:
        # lane parity-wiring (parity-main G19 W5, G05 W1): the extents from the state's own words, once per shape read
        ref a3 = e.attributes[which]
        var k = 0
        if a3.rank3_kind == SCHEMA_RANK3_LEAD_WORD:
            k = Int(record.words[a3.rank3_at]) if a3.rank3_at >= 0 and a3.rank3_at < len(record.words) else 0
            if k <= 0 or read.rows % k != 0:
                raise Error("RuntimeError: mojolearn core: " + e.name + "." + a3.name + " has " + String(read.rows)
                    + " rows, not a multiple of the state's " + String(k))
            answer[1] = k
            answer[2] = read.rows // k
            answer[3] = read.cols
        else:
            var v = schema_attribute_read(plan, record, state, e, a3.rank3_at)
            var bits = Int(_element_any(v, 0, 0)) if (v.held or v.rows * v.cols > 0) else -1
            k = 1 << bits if bits >= 0 and bits < 31 else 0
            if k <= 0 or read.rows % k != 0:
                raise Error("RuntimeError: mojolearn core: " + e.name + "." + a3.name + " has " + String(read.rows)
                    + " rows, not a multiple of 2**" + String(bits))
            # IVFPQIndex codebooks_ stored (pq_dim * 2**pq_bits) x pq_len: presented (pq_dim, 2**pq_bits, pq_len)
            answer[1] = read.rows // k
            answer[2] = k
            answer[3] = read.cols
    elif rank == 3:
        var f = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[0]
        if f <= 0 or read.cols % f != 0:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + e.attributes[which].name + " has "
                + String(read.cols) + " columns, not a multiple of the state's " + String(f) + " features")
        answer[1] = read.rows
        answer[2] = f
        answer[3] = read.cols // f
    return answer^


def _shape_of_block(plan: MemberPlan, state: Int, e: SchemaEstimator, which: Int, count: Int) raises -> List[Int]:
    """[rank, e0, .., e_{rank-1}] from the export block `shape_block` of attribute `which` (its float64 extents, at
    most eight), refused in words when their product is not the attribute's `count` elements. Once per shape read."""
    ref a = e.attributes[which]
    var call = MemberCall(plan.route, state)
    call.block = a.shape_block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var v = call.dst
    var n = v.rows * v.cols
    if v.dtype != MEMBER_F64 or n < 1 or n > 8 or (v.rows > 1 and v.stride != v.cols):
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + "'s shape block is not 1 .. 8 float64 "
            + "extents")
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=v.data + v.offset * v.stride * 8)
    if n == 1 and words[unsafe_offset=0] < 0.0:
        # lane wiring-rows (parity-main G11 W3): one negative extent is a SCALAR (rank 0: StandardScaler's
        # n_samples_seen_ of an int or a float seen kind), one element
        if count != 1:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " holds " + String(count)
                + " values, its shape block says a scalar")
        var scalar: List[Int] = [0]
        return scalar^
    var answer = List[Int](capacity=n + 1)
    answer.append(n)
    var product = 1
    for k in range(n):  # small-loop(the extents: at most eight)
        var extent = abs(Int(words[unsafe_offset=k]))
        answer.append(extent)
        product *= extent
    if product != count:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " holds " + String(count)
            + " values, its shape block says " + String(product))
    if words[unsafe_offset=0] < 0.0:
        # lane w999: a negative first extent of several is the number of class labels' tables, each of the extents after
        # it (LogisticRegressionCV's scores_ and coefs_paths_ of an l1_ratios list): one word more after the extents,
        # which the {label: table} container reads (core/member_container_result.mojo `_labels_dict`)
        answer.append(1)
    return answer^


def schema_attribute_given_text(record: MemberSchemaRecord, e: SchemaEstimator, which: Int) -> String:
    """Lane core10 (core-audit mechanism 9; was python_capi `_Contained`'s AttributeError -> get_params fallback): an
    attribute named like a constructor parameter that the state holds only for some of the parameter's forms
    ("when_word": Conv padding as sizes) answers the parameter AS GIVEN when it was given as a text and the condition
    is unmet ('same' / 'valid'), as origin/main kept the str; "" otherwise (the read goes on: the value, None, or the
    AttributeError). Only an attribute with a when_word pays the scan of the state's few named values."""
    ref a = e.attributes[which]
    if a.when_at < 0 or a.when_at >= len(record.words):
        return String("")
    var word = Int(record.words[a.when_at])
    for k in range(len(a.when_in)):  # small-loop(the values of one attribute's condition, once per read)
        if a.when_in[k] == word:
            return String("")
    if a.when2_at >= 0 and a.when2_at < len(record.words):
        var word2 = Int(record.words[a.when2_at])
        for k in range(len(a.when2_in)):  # small-loop(the values of the second condition)
            if a.when2_in[k] == word2:
                return String("")
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == a.name and record.values[k].kind == SCHEMA_VALUE_TEXT:
            return record.values[k].text.copy()
    return String("")


def _given_spelling(record: MemberSchemaRecord, a: SchemaAttribute, view: MemberMatrix, first: Int) -> String:
    """Lane leftovers-b (parity-main G07 W2; was the Python adapter's `_SpellingOf`): the text the caller gave the
    parameter `a.spelling_of` when it names the one code of this read up to ASCII case (metric='L2' -> 'L2', as
    origin/main's door answered the caller's spelling, bindings/radius_estimators_door.mojo `_effective_metric`); ""
    when the parameter was not given as a text or names another word (a substitution: 'manhattan' stays as read). A
    scan of the record's few named values and one compare, once per read."""
    var code: Int
    if view.dtype == MEMBER_F64:
        code = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=first)[])
    elif view.dtype == MEMBER_I32:
        code = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=first)[])
    else:
        return String("")
    # (a code outside the texts: the member kept no code for a metric of its own route, the fingerprint metrics of the
    # radius kinds (parity-large-a doubt): the caller's text is the effective metric, as origin/main answered it)
    var coded = code >= 0 and code < len(a.texts)
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] != a.spelling_of:
            continue
        ref given = record.values[k]
        if given.kind != SCHEMA_VALUE_TEXT or (coded and given.text.lower() != a.texts[code]):
            return String("")
        return given.text.copy()
    return String("")


def _text_codes(e: SchemaEstimator, a: SchemaAttribute, view: MemberMatrix, first: Int) raises -> SchemaAttributeRead:
    """SCHEMA_ATTR_TEXT_CODES (lane R1 READER-3, C_LIBRARY_PASS3_SPEC.md 2.6): each code of the block (float64 or
    int32 words, row-major) printed as `a.texts[code]`, every value followed by a NUL byte (Theta's model_ per series:
    'STM', 'OTM', ...). A code outside the texts is refused in words. One pass over the block, once per read."""
    if view.dtype != MEMBER_F64 and view.dtype != MEMBER_I32:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " reads text codes from a float64 or "
            + "int32 block, not dtype " + String(view.dtype))
    var element = view.element_bytes()
    var shown = List[UInt8]()
    for i in range(view.rows):  # small-loop(the rows of one text attribute, once per read)
        for j in range(view.cols):  # small-loop(the codes of one row)
            var at = first + (i * view.stride + j) * element
            var code: Int
            if view.dtype == MEMBER_F64:
                code = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
            else:
                code = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[])
            if code < 0 or code >= len(a.texts):
                raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " holds the code " + String(code)
                    + ", which names none of its " + String(len(a.texts)) + " texts")
            var bytes = a.texts[code].as_bytes()
            for b in range(len(bytes)):  # small-loop(the bytes of one text value)
                shown.append(bytes[b])
            shown.append(UInt8(0))
    return _text_read(shown^)


#: lane core-admission W-ADM8 (applied by lane wire5-core): the reserved attribute of the kept feature names
comptime SCHEMA_FEATURE_NAMES_ATTRIBUTE = "feature_names_in_"


def schema_feature_names_read(record: MemberSchemaRecord) raises -> SchemaAttributeRead:
    """"feature_names_in_" of a state whose schema has no such attribute (lane core-admission W-ADM8, NOT_IN_CORE row 32):
    the names its last fit was given (core/admission_feature_names.mojo `feature_names_kept`, kept on the record) as a
    TEXT list (`_text_read`'s form); none kept: Python's AttributeError words. Once per read."""
    if len(record.feature_names) == 0:
        raise Error("AttributeError: '" + record.name + "' object has no attribute '" + SCHEMA_FEATURE_NAMES_ATTRIBUTE
            + "'")
    var shown = List[UInt8]()
    for k in range(len(record.feature_names)):  # small-loop(the kept names, once per read)
        var bytes = record.feature_names[k].as_bytes()
        for b in range(len(bytes)):  # small-loop(the bytes of one name)
            shown.append(bytes[b])
        shown.append(UInt8(0))
    return _text_read(shown^)


def schema_text_read(var shown: List[UInt8]) -> SchemaAttributeRead:
    """`_text_read` for a reserved attribute answered outside this module (core/model_sha256.mojo's model_sha256):
    the NUL-ended UTF-8 values `shown` as the one TEXT form. Once per read."""
    return _text_read(shown^)


def _text_read(var shown: List[UInt8]) -> SchemaAttributeRead:
    """A TEXT attribute (or item) the read owns: its NUL-ended UTF-8 values `shown`, as rows 1 x cols = their byte
    count (every NUL counted) of MEMBER_U8 with `text` set (the C library answers MOJOLEARN_DTYPE_TEXT). The one form
    of every TEXT read (lane P3-W1B: was inline in `_text_codes`). Once per read."""
    var words = List[UInt64](length=(len(shown) + 7) // 8 + 1, fill=UInt64(0))
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    for b in range(len(shown)):  # small-loop(the bytes of one text attribute)
        dst[unsafe_offset=b] = shown[b]
    var read = SchemaAttributeRead(words^, MEMBER_U8)
    read.cols = len(shown)
    read.stride = len(shown)
    read.text = True
    return read^


def schema_attribute_items(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                           which: Int) raises -> Int:
    """The item count of LIST attribute `which` (lane R1 READER-3, C_LIBRARY_PASS3_SPEC.md 2.6
    `mojolearn_estimator_attribute_info`'s *items), -1 for an attribute that is not a list: `list_count`, or the
    float64 word SCALARS[list_count_at] of the fitted state (an unfitted state is refused by its export, in the
    member's words). Once per read."""
    if which < 0 or which >= len(e.attributes):
        raise Error("ValueError: mojolearn core: " + e.name + " has no attribute " + String(which))
    ref a = e.attributes[which]
    # (lane lack-a3) a LIST OF STATES (SCHEMA_ATTR_STATE with "list": survx fitters_, GaussianProcessClassifier
    # estimators_): counted as a list too. Its items are `list_step` > 1 blocks apart (the spec block and its fitted
    # blocks) or a fixed `list_count`; a single state attribute has neither (step 1, count 0). Was: -1, so
    # mojolearn_estimator_result made ONE state from the first item's blocks (cause 0 of fitters_ only)
    var state_list = a.source == SCHEMA_ATTR_STATE and (a.list_count > 0 or a.list_step > 1)
    if a.has_none_sentinel:
        # lane core-labels-out (NOT_IN_CORE row 9): a sentinel attribute HOLDING its sentinel is an OPTIONAL list, one
        # item per entry (the sentinel's items read as None); one holding none is no list (-1: read it whole)
        var read = schema_attribute_read(plan, record, state, e, which)
        if read.none or schema_sentinel_count(read, a.none_sentinel) == 0:
            return -1
        return read.rows * read.cols
    if a.source != SCHEMA_ATTR_LIST and not state_list:
        if a.source == SCHEMA_ATTR_LABELS and record.is_class(e.name) and len(record.labels) > 1:
            # lane labels-2d: a multi-output fit's classes_ is scikit-learn's list, one item per output (its classes)
            return len(record.labels)
        if a.source == SCHEMA_ATTR_LABELS and record.is_class(e.name) and len(record.labels) == 0:
            # lane owed-core: a multi-output fit on CLASS CODES is the same list, one item per output (its codes);
            # one output: not a list (-1). One export per items read of a code fit. An UNFITTED state (no labels
            # either) answers -1 here, so its read refuses in the member's words by its shape read, as before
            var outputs = 0
            try:
                outputs = len(_code_fit_output_counts(plan, state, e))
            except:
                outputs = 0
            return outputs if outputs > 1 else -1
        if (a.source == SCHEMA_ATTR_LABELS and record.is_class(e.name) and len(record.labels) > 0
                and record.labels[0].is_text()):
            return record.labels[0].count()  # TEXT classes_ read item by item (lane P3-W1B)
        return -1
    if not record.is_class(e.name):
        raise Error("ValueError: mojolearn core: this state is a " + record.name + ", not a " + e.name)
    if a.when_at >= 0:
        # "when_word" on a LIST attribute (lane parity-main G04: QuadraticDiscriminantAnalysis covariance_, set by
        # origin/main's door only with store_covariance): absent as in `schema_attribute_read`, once per read
        var present = False
        if a.when_at < len(record.words):
            var word = Int(record.words[a.when_at])
            for k in range(len(a.when_in)):  # small-loop(the values of one attribute's condition, once per read)
                if a.when_in[k] == word:
                    present = True
        if not present and (a.present_bits & SCHEMA_PRESENT_NONE_UNLESS_WORD) != 0:
            return -1  # lane w983: None, no list: read whole, as `schema_attribute_read` answers it
        if not present:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "'")
    return _listed_items(plan, state, e, a)


def _listed_items(plan: MemberPlan, state: Int, e: SchemaEstimator, a: SchemaAttribute) raises -> Int:
    """The items of a "list" attribute of a state: `list_count`, or the float64 word SCALARS[list_count_at]. One export
    at most."""
    if a.list_count > 0:
        return a.list_count
    var scalars = MemberCall(plan.route, state)
    scalars.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, scalars)
    if scalars.dst.dtype != MEMBER_F64 or a.list_count_at >= scalars.dst.rows * scalars.dst.cols:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " counts its items at SCALARS["
            + String(a.list_count_at) + "], which the state does not hold")
    var count = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.dst.data)[unsafe_offset=a.list_count_at])
    return count if count > 0 else 0


def schema_attribute_item(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                          which: Int, item: Int) raises -> SchemaAttributeRead:
    """Item `item` of LIST attribute `which` (lane R1 READER-3; C_LIBRARY_PASS3_SPEC.md 2.6
    `mojolearn_estimator_attribute_item`): the whole export block `block + item * list_step` of the fitted state,
    in its dtype (`list_dtypes[item]`, else the attribute's), a view valid until the next operation on the state
    (`schema_attribute_copy` writes it out). Once per item read."""
    var count = schema_attribute_items(plan, record, state, e, which)
    if count < 0:
        raise Error("TypeError: mojolearn core C API: " + e.name + "." + e.attributes[which].name + " is not a list")
    if item < 0 or item >= count:
        raise Error("IndexError: list index out of range (" + e.name + "." + e.attributes[which].name + " has "
            + String(count) + " items, item " + String(item) + " was asked)")
    ref a = e.attributes[which]
    if a.source == SCHEMA_ATTR_LABELS:
        if len(record.labels) == 0:
            # lane owed-core: output `item`'s codes 0 .. k_item-1 of a multi-output fit on class codes (`count` > 0
            # above: only such a fit is a list here)
            var per = _code_fit_output_counts(plan, state, e)
            return SchemaAttributeRead(_code_fit_classes(per[item]), MEMBER_I64)
        if len(record.labels) > 1:
            # lane labels-2d: output `item`'s classes of a multi-output fit; TEXT classes as their NUL-ended values
            if record.labels[item].is_text():
                return _text_read(record.labels[item].text_bytes())
            return SchemaAttributeRead(record.labels[item].words.copy(), record.labels[item].dtype)
        return _text_read(record.labels[0].text_item(item))  # one TEXT class, NUL-ended (lane P3-W1B)
    if a.has_none_sentinel:
        # lane core-labels-out (NOT_IN_CORE row 9): entry `item` of an OPTIONAL integer list: Python's None (rows 0,
        # cols 0: MOJOLEARN_DTYPE_NONE) where it holds the sentinel, else the integer (one int64 word)
        var whole = schema_attribute_read(plan, record, state, e, which)
        var value = Int(_element_any(whole, item // whole.cols, item % whole.cols))
        if value == a.none_sentinel:
            var absent = SchemaAttributeRead(0, 0, a.dtype, 0, 0)
            absent.none = True
            return absent^
        return SchemaAttributeRead(value)
    if a.source == SCHEMA_ATTR_STATE:
        # (lane lack-a3) a list of states is counted here, its items are NEW states (as `schema_attribute_read` says)
        raise Error("TypeError: mojolearn core C API: " + e.name + "." + a.name + " is a list of estimators: read it "
            + "with mojolearn_estimator_result (an int64 state handle per item, the caller frees each)")
    var call = MemberCall(plan.route, state)
    call.block = a.block + item * (a.list_step if a.list_step > 0 else 1)
    try:
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    except error:
        # as `schema_attribute_read` (the raise edge only)
        raise Error(state_attribute_refusal(e.name, a.name, schema_class_named(String(error), e.name)))
    var view = call.dst
    var want = a.list_dtypes[item] if item < len(a.list_dtypes) else a.dtype
    if a.list_cycle and len(a.list_dtypes) > 0:
        want = a.list_dtypes[item % len(a.list_dtypes)]  # a dict's items: name, value, ... (audit-p3-n-prophet X5)
    # an item the MEMBER marks TEXT is text whatever the schema's dtype, as a whole attribute is (`schema_attribute_read`):
    # categories_[j] of an encoder's column of texts beside columns of numbers (lane w938)
    if view.dtype == SCHEMA_DTYPE_TEXT or (want == SCHEMA_DTYPE_TEXT and view.dtype == MEMBER_U8):
        # a member-held TEXT item: its UTF-8 bytes and their NUL (view.cols bytes), copied into the one TEXT form
        var shown = List[UInt8](capacity=max(view.cols, 0))
        for b in range(view.cols):  # small-loop(the bytes of one text item, once per read)
            shown.append(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data + b)[])
        return _text_read(shown^)
    # a `dtype_from_block` list answers each item in its block's own dtype, as a whole attribute does
    # (`schema_attribute_read`): MLPRegressor.coefs_, float64 for a model fitted with operand_format='float64'
    if view.dtype != want and not a.dtype_from_block:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + "[" + String(item) + "] is stored with "
            + "dtype " + String(view.dtype) + ", the schema says " + String(want))
    var first = view.data + view.offset * view.stride * view.element_bytes()
    # lane w738: a list's items take the attribute's own modifiers, as its whole read does (biclusters_, "as": "BOOL");
    # an attribute with none gets the view as it is
    return _converted(a, SchemaAttributeRead(view.rows, view.cols, view.dtype, first, view.stride))


def _element(view: SchemaAttributeRead, i: Int, j: Int) -> Float64:
    """Element (i, j) of a view, as a float64 (float32 / float64 / int32 / int64 words)."""
    var width = view.element_bytes()
    var at = view.data + (i * view.stride + j) * width
    if view.dtype == MEMBER_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[]
    if view.dtype == MEMBER_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[])
    if view.dtype == MEMBER_I32:
        return Float64(Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[]))
    return Float64(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[]))


def _element_any(rd: SchemaAttributeRead, i: Int, j: Int) -> Float64:
    """Element (i, j) of any read: a held value, the read's own words (row stride `cols`), or a view of the state."""
    if rd.held:
        return Float64(Int(rd.value))
    if len(rd.owned) > 0:
        var at = Int(rd.owned.unsafe_ptr()) + (i * rd.cols + j) * rd.element_bytes()
        if rd.dtype == MEMBER_F64:
            return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[]
        return Float64(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[]))
    return _element(rd, i, j)


def schema_sentinel_count(rd: SchemaAttributeRead, sentinel: Int) -> Int:
    """How many entries of an integer attribute read equal `sentinel` (lane core-labels-out, NOT_IN_CORE row 9: the
    entries an adapter answered as None). One pass over the attribute (a handful of columns), once per read."""
    var found = 0
    for i in range(rd.rows):  # small-loop(the rows of one fitted attribute, once per read)
        for j in range(rd.cols):  # small-loop(the columns of one row)
            if Int(_element_any(rd, i, j)) == sentinel:
                found += 1
    return found


def _converted(a: SchemaAttribute, var view: SchemaAttributeRead) -> SchemaAttributeRead:
    """The C26 modifiers of a view: `negate` (float64 words, negated), `as_dtype` MEMBER_I64 (a float64 word
    given as a Python int) or MEMBER_U8 (as a bool, one byte 0 / 1), or MEMBER_I32 (int32 words in float32 slots:
    the view relabelled, no copy); none: the view as it is. One copy of the attribute's elements, once per
    attribute read (none for MEMBER_I32)."""
    if not a.negate and a.as_dtype == -1:
        return view^
    if a.as_dtype == MEMBER_I32 and not a.negate:
        # "as": "I32" (lane AUDIT-RSCE): a float32 block whose slots hold int32 words (HighlyVariableGenes'
        # highly_variable_ and highly_variable_nbatches_, x_prep/prep_member.mojo `_hvg_i32_block`): the same words,
        # relabelled; no copy. The generator allows it on a dtype "F32" attribute only, and `schema_attribute_read`
        # refuses a block not stored as float32 (same element width) before this.
        return SchemaAttributeRead(view.rows, view.cols, MEMBER_I32, view.data, view.stride)
    var n = view.rows * view.cols
    # "as": "BOOL" is SCHEMA_AS_BOOL (-2) in the generated table (lane AUDIT-READER: this tested MEMBER_U8 only, so a
    # BOOL attribute fell through to the dtype refusal); MEMBER_U8 is read the same way
    if a.as_dtype == SCHEMA_AS_BOOL or a.as_dtype == MEMBER_U8:
        var bits = List[UInt64](length=(n + 7) // 8 + 1, fill=UInt64(0))
        var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bits.unsafe_ptr()))
        for i in range(view.rows):  # small-loop(the rows of one fitted attribute, once per attribute read)
            for j in range(view.cols):  # small-loop(the columns of one row)
                dst[unsafe_offset=i * view.cols + j] = UInt8(1) if _element(view, i, j) != 0.0 else UInt8(0)
        var flags = SchemaAttributeRead(bits^, MEMBER_U8)
        flags.rows = view.rows
        flags.cols = view.cols
        flags.stride = view.cols
        return flags^
    var words = List[UInt64](length=n, fill=UInt64(0))
    for i in range(view.rows):  # small-loop(the rows of one fitted attribute, once per attribute read)
        for j in range(view.cols):  # small-loop(the columns of one row)
            var v = _element(view, i, j)
            if a.negate:
                v = -v
            if a.as_dtype == MEMBER_I64:
                words[i * view.cols + j] = bitcast[DType.uint64](Int64(Int(v)))
            else:
                words[i * view.cols + j] = bitcast[DType.uint64](v)
    var held = SchemaAttributeRead(words^, MEMBER_I64 if a.as_dtype == MEMBER_I64 else MEMBER_F64)
    held.rows = view.rows
    held.cols = view.cols
    held.stride = view.cols
    return held^


#: MOJOLEARN_DTYPE_BOOL (core/member_abi.mojo MEMBER_BOOL 16), restated so this module's import list stays as it is
comptime _SCHEMA_READ_BOOL = 16


def schema_attribute_read_dtype(attr: SchemaAttributeRead, ragged: Bool) -> Int:
    """THE DTYPE A RAW READ ANSWERS (wave 2, w2-core-b item 1: one rule for flag attributes): TEXT for NUL-ended UTF-8
    values; BOOL for a uint8 read that is not a list of byte strings (`ragged`: the attribute's "ragged_lengths",
    LMTokenizer tokens), so the raw read (mojolearn_estimator_attribute / _item / _item_shaped) answers the kind the
    presented read (core/member_present.mojo PRESENT_BOOL, core/answer_fields.mojo) answers: every such uint8 attribute
    is a flag (input_copied_, fortran_copied_, resident_, kept_, an "as": "BOOL" view). The storage stays one byte 0 / 1:
    no conversion pass, the copy as stored is the same bytes. Else the read's own dtype. One compare per read."""
    if attr.text:
        return SCHEMA_DTYPE_TEXT
    if attr.dtype == MEMBER_U8 and not ragged:
        return _SCHEMA_READ_BOOL
    return attr.dtype


def schema_attribute_copy(attr: SchemaAttributeRead, dst: Int, dst_bytes: Int, dst_dtype: Int = -1,
                          publish: Bool = True) raises:
    """The attribute as dense row-major elements into `dst` (`dst_bytes` must hold `attr.bytes()`). `dst_dtype`
    (lane CORE-ADMIT, ABI 6): -1 (every caller before it) the stored dtype, row-major; else the dtype the caller
    wants (float32 / float64 / int32 / int64), or-ed with MEMBER_LAYOUT_COLUMN_MAJOR for a column-major dst, written
    once by core/member_convert.mojo (`dst_bytes` must then hold rows x cols of that dtype). A TEXT attribute (lane
    P3-W1B) is copied as stored only: dst_dtype -1 or SCHEMA_DTYPE_TEXT; any other is refused in words."""
    if attr.text and dst_dtype >= 0 and dst_dtype != SCHEMA_DTYPE_TEXT:
        raise Error("TypeError: mojolearn core: a TEXT attribute (NUL-ended UTF-8 values) is copied as stored: pass "
            + "dst_dtype -1 or MOJOLEARN_DTYPE_TEXT, not " + String(dst_dtype))
    if dst_dtype >= 0 and not attr.text:
        _copy_converted(attr, dst, dst_bytes, dst_dtype)
        return
    var need = attr.bytes()
    if dst_bytes < need:
        raise Error("ValueError: mojolearn core: the attribute needs " + String(need) + " bytes, dst holds "
            + String(dst_bytes))
    if need == 0:
        return
    if attr.held:
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)[] = attr.value
        return
    if len(attr.owned) > 0:
        unsafe_memcpy(dest=_BYTES(unsafe_from_address=dst), src=_BYTES(unsafe_from_address=Int(attr.owned.unsafe_ptr())),
                      count=need)
        _publish_copy(attr, dst, need, publish)
        return
    var element = attr.element_bytes()
    var row_bytes = attr.cols * element
    if attr.stride == attr.cols or attr.rows == 1:
        unsafe_memcpy(dest=_BYTES(unsafe_from_address=dst), src=_BYTES(unsafe_from_address=attr.data), count=need)
        _publish_copy(attr, dst, need, publish)
        return
    for i in range(attr.rows):  # small-loop(the rows of one fitted attribute, once per read)
        unsafe_memcpy(dest=_BYTES(unsafe_from_address=dst + i * row_bytes),
                      src=_BYTES(unsafe_from_address=attr.data + i * attr.stride * element), count=row_bytes)
    _publish_copy(attr, dst, need, publish)


@always_inline
def _publish_copy(attr: SchemaAttributeRead, dst: Int, need: Int, publish: Bool):
    """A fitted attribute copied as stored into the reader's buffer leaves with the one NaN word of its float format
    (core/nan_canon.mojo publishing pass over the `need` bytes just copied: a NaN the fit computed on the device or the
    host, or a caller's NaN kept in the state). A text, integer or flag attribute pays one dtype compare; `fast`
    compiles nothing. Once per attribute read. `publish` False: a copy that becomes a RESULT field (its mint publishes
    it, core/result_store.mojo) or an internal copy published where it leaves (lane w451a-audit: such a read was passed
    twice)."""
    comptime if NAN_CANON_ON:
        if publish and not attr.text and nan_canon_dtype(attr.dtype):
            _ = nan_canon_words(dst, attr.dtype, need // max(attr.element_bytes(), 1))


def _copy_converted(attr: SchemaAttributeRead, dst: Int, dst_bytes: Int, dst_dtype: Int) raises:
    """`schema_attribute_copy` in the caller's dtype and layout (one conversion pass, core/member_convert.mojo)."""
    var dtype = dst_dtype & (MEMBER_LAYOUT_COLUMN_MAJOR - 1)
    var column_major = (dst_dtype & MEMBER_LAYOUT_COLUMN_MAJOR) != 0 and attr.rows > 1 and attr.cols > 1
    var need = attr.rows * attr.cols * MemberMatrix(0, 1, 1, dtype).element_bytes()
    if dst_bytes < need:
        raise Error("ValueError: mojolearn core: the attribute needs " + String(need) + " bytes, dst holds "
            + String(dst_bytes))
    if need == 0:
        return
    if attr.held:
        var value = List[Int64](length=1, fill=attr.value)
        member_convert(Int(value.unsafe_ptr()), MEMBER_I64, 1, dst, dtype, 1, 1, False)
        _ = len(value)
        return
    var src = Int(attr.owned.unsafe_ptr()) if len(attr.owned) > 0 else attr.data
    # lane thin7-core (item 1, bool attributes; was python_capi `_read_present`'s astype(bool) and MATLAB's as_dtypes -2
    # map): a PRESENT_BOOL attribute's one-byte flags asked as MEMBER_BOOL are written v != 0 by member_convert's row
    # tasks (lane core-audit: its U8 / BOOL source into a BOOL dst; was a serial loop here)
    # published: a float NaN written as its format's one word in this copy (core/nan_canon.mojo)
    member_convert_published(src, attr.dtype, attr.stride, dst, dtype, attr.rows, attr.cols, column_major)
