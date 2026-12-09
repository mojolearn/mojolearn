# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S ONE GENERIC OWNER (lane MOJOAPI, 2026-12-05): `Member`, a member state of the core's member
layer (core/member_abi.mojo), owned by a Mojo value and freed exactly once by its destructor.

The Mojo adapter is core-side: it imports core and the family directories, never bindings/ (the Python adapter),
never capi/ (the C adapter) and never Python (tools/ops/check_python_only_in_adapter.py --adapter-imports). It
is the same path the C API takes, with the same functions, so a Mojo or MAX user gets exactly the behaviour,
admission, refusal texts and fixes every other adapter gets:

  route       core/member_route_resolve.mojo `member_route` (the compiled-in kernel tables of the binary's column: the
              CPU with -D MOJOLEARN_COLUMN_CPU, else the GPU of its accelerator target, in the binary's numeric mode;
              device= / numeric_mode= of a state made by name follow core/member_route_rule.mojo; the families it
              routes: its MEMBER_ROUTE_FAMILIES; any other refused in words), resolved ONCE per state with its kind
              and kept in the state's table entry (`Member.entry[].plan`)
  digest      core/member_digest.mojo `member_digest_hex` (`Member.digest`: the core's digest_, lane M-DIGEST;
              `training_digest`: its training records); `used` (core/member_used.mojo, lane F9); `save` (the model
              file's bytes, core/archive_member_entry.mojo, lane S1)
  admission   core/member_host_door.mojo `member_host_fit` / `member_host_apply` (the Python doors' words,
              core/member_host_surface.mojo `member_host_admit`), and THE LIFETIME RULE after a fit
  by name     core/member_host_door.mojo `member_host_new_named` / `member_host_fit` (its record named): a state of a schema
              estimator from NAMED values (the core's defaults, checks, refusal texts and stages, as the C path);
              the typed wrappers are GENERATED from capi/mojolearn_api.json into mojo_api/estimators_generated.mojo
              (python3 tools/ops/gen_adapters.py --lang mojo, lane ADAPTER-GEN)
  attributes  core/member_schema_run.mojo: a fitted attribute read BY NAME (no wrapper knows its storage)
  defaults    core/member_host_surface.mojo `member_host_defaults` (positional callers of `Member(family, params)`)
  shape       core/member_host_surface.mojo `member_host_shape`
  sizing      core/member_host_door.mojo `member_host_outputs_sized` (`Member.outputs`: THE TWO-CALL PROTOCOL of ABI 9
              amended: a query method by its schema rule, a fit output asked of the unfitted state; no width guessed here)
  labels      THE LABELS RULE (ABI 9 amended; adapters3, NOT_IN_CORE rows 4, 5, 7): no adapter encodes or maps labels.
              y goes as held with MEMBER_CLASSES_GIVEN, routed by the core (`_route_y`, member_present_y_role); TEXT
              labels (`fit_text`, `score_text`) packed once into one buffer of NUL-ended UTF-8 values (`text_labels`);
              `predict_text` answers the labels the core writes into a RESULT field (member_present_output's call form).
  ABI 10      (lane A3-R) the C API's new entries on the same core functions: `Member.load` / `format` (model files,
              core/archive_member_entry.mojo), `clone` (`member_state_clone`), `fit_outputs` (a fit output sized from
              THIS input, the C API's MOJOLEARN_SIZE_FIT_OUTPUT), `attribute_shape` / `attribute_items` /
              `attribute_item_f64` (setting-shaped and list attributes), `attribute_state` (a handle-valued attribute as a
              new Member), `get_param`, `call_named` (keywords, two outputs, a RESULT: `NamedOutputs`, methods without
              X), `fit_result` (a fit whose outputs are a RESULT), `partial_fit` with keywords (classes), the INTEGERS /
              TEXTS values (`named_integers`, `named_texts`) and sparse X (`SparseInput`, the header's descriptor).
  ABI 11      (lane W2-CAPI; decision (r), audit-a3-r SHARED NEED 7) `get_param` and `set_params` are the core's one body
              (core/member_host_params.mojo `member_host_param_value` / `member_host_set_params`, the C API's too: the
              copy that was here is gone); `call_result` (every output of a method in a RESULT, sized by the core:
              core/member_host_door.mojo `member_host_call_result`); `model_format` (a class's model file format).
              adapters5 (core-asks CA-3): a Member passed as an estimator argument (GradScaler.step's optimizer, a
              meta-estimator's base) is one through `estimator_value` (its own table handle).
  table       (lane thin4-g3) every Member is a STATE-TABLE state (core/member_state_table.mojo), as a C caller's, and
              its construction by name, fit, partial fit, RESULT fit and free are the C root's own core bodies
              (core/member_state_ops.mojo `member_state_new_named`, `member_state_fit`, `member_state_fit_result`,
              `member_state_mint_made`, `member_state_free`); its entry is resolved once at construction.

THREADS (capi/mojolearn_core.h "THREADS"; decided item 5, 2026-12-09: the process lock is the core's,
core/process_lock.mojo): one Member is used from one thread at a time (Movable, not Copyable: its owner's). THE CORE
takes the one process-wide lock itself, re-entrant, for every call naming a state of a kind without
MOJOLEARN_GIL_FREE, a meta-estimator's construction, a load, a function call (core/function_route.mojo
`function_run`) and the verify; an adapter takes no process-wide lock and decides nothing about it. This file holds
no lock of its own and starts no thread (the state table's mint and free take its own lock word, as for a C caller);
the core's device lock covers the device. (Lane thin6-g3: the C entries and `function_run` are the core's take sites;
a Member's calls reach the core's bodies below those entries, so until they take it too (FOR orchestrator in
thin6-g3-RESULT.md) a Mojo program calling Members of such kinds from several threads serializes those calls itself.)

Ownership: `Member` is Movable and not Copyable, so exactly one value owns a state; its `__del__` frees its table
handle once (`member_state_free`: a state another state holds is freed by its last holder; a refusal there is
dropped: a destructor cannot raise). Buffers lent to the state (`lend_f32`) are pinned by this value and its clones,
for the STATE's life: a state another state still holds after this value goes keeps them parked until its last
holder's free has run (`_ParkedPins`, lane thin5-g3). A view a fit or a call reads is the
caller's for that call only (the lifetime rule copies what a fitted state would read later). A view `export`
returns is the state's own words: valid until the next operation on this member or its end.

Errors: every refusal raises an `Error` whose text is the core's (the member's or the admission's words); an
argument error of this file starts "ValueError: mojolearn Mojo API: ".

One member operation per call (serial by nature); the member's RUN is parallel inside as its family is.
"""
from std.memory import unsafe_memcpy
from core.native_string import unsafe_string_from_utf8_cstr
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.member_abi import (
    MemberCall, MemberMatrix, member_call,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64,
    MEMBER_FAMILY_QUERY, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_FIT,
)
from std.collections import Optional
from core.member_route_resolve import member_route
from core.member_host_door import (
    member_host_apply, member_host_outputs_sized,
    MemberNamed, member_host_fit_outputs_sized, member_host_call,
    member_host_attribute_state, member_host_call_result,
    member_host_adopt, member_host_named_refusal,
)
# ABI 11 (decision (r), lane W2-CORE's core/member_host_params.mojo: the C API's and this API's one body)
from core.member_host_params import member_host_param_value, member_host_set_params
from core.member_host_params import member_host_estimator_value
# lane thin4-g3 (D2; thin3-core FOR THE LANGUAGE LANES "MOJO API"): a Member is a STATE-TABLE state and calls the C
# root's own bodies: the construction by name, the raw construction and the clone (lane thin5-g3), the mint, the fit /
# partial fit, the RESULT fit, the free. (Deleted, lane thin5-g3: the imports of MEMBER_OP_NEW / _FREE,
# member_route_new_kind, member_host_record, member_host_clone, member_state_mint and member_host_apply_pending, used
# only by the local copies of member_state_new / _clone / the RESULT fit's pending step.)
from core.member_state_table import MemberStatePtr, member_state_find, member_state_find_held
from core.shared_slot import SharedSlot
from core.member_state_ops import (
    member_state_new_named, member_state_mint_made, member_state_fit, member_state_fit_result, member_state_free,
    member_state_hold_callers, member_state_new, member_state_clone,
)
from core.member_meta_archive import meta_state_bytes, meta_state_load
from core.archive_member_common import ARCHIVE_DEVICE_DEFAULT

# ABI 14 (lane wire5-gen): the C API version a state blob records (capi/capi_abi.mojo CAPI_ABI_VERSION; the Mojo API
# links the core, not the C library, so the number is restated here: tools/ops/check_capi_header.py's MOVE_DEFINES
# pins the header's to the same; 15 since wave 3, lane parity-wiring)
comptime MOJO_API_STATE_ABI = 15
# lane wire-gen2 (lack-a2 W10): the fit's keyword arrays, read by the core's one reading
from core.member_fit_arrays import member_fit_arrays, FitArraysHeld
# lane wire-gen2 (contract A10.3): the late-bound member entries (PARALLEL, NN_SCVI), published before a construction
from core.member_state_ops import member_state_publish_late, member_state_schema_of, member_state_route_y
# (lane thin4-g3: the column-vector y's steps, the construction dispatch, the spec check and the META release are
# imported by the core bodies above, no longer here)
from core.member_families import MEMBER_FAMILY_GBDT
from core.archive_member_entry import archive_class_format
# lane forms-c (capi/mojolearn_core.h "A TABLE X"): THE TABLE X admitted by the core's one table admission (the C
# library's), and the state's warnings read by the core's renderer (mojolearn_estimator_notice's sources)
from core.admission_table import (
    table_admit, table_family_refusal, TABLE_X, TABLE_INFO_WORDS, TABLE_WORDS, TABLE_COLUMN_WORDS,
    TABLE_COLUMN_NUMBERS, TABLE_COLUMN_CELLS, TABLE_COLUMN_CODES, TABLE_CELL_NONE, TABLE_CELL_TEXT, table_call_in,
)
from core.admission_array import ADMIT_STRIDED_WORDS
from core.member_abi import MEMBER_CAN_NOTICES
from core.member_abi import MEMBER_COLS_ZERO_WIDTH  # parity-api: an (n, 0) output
from core.member_notice_text import member_notices_render_named  # lane doors-meta D4: a notice naming a state value
from core.member_notice_text import member_notice_category_name  # lane thin3-g3: the one category table
from core.member_digest import member_digest_hex, member_training_digest_hex
# ABI 10 (lane W1C-CAPI): what a state runs on (lane F9), the model file's bytes (lane S1)
from core.member_used import member_used
from core.archive_member_entry import archive_model_save, archive_model_format
from core.member_meta_archive import meta_model_load_as  # lane thin6-g3: the C root's load-as body
from core.member_labels import MEMBER_CLASSES_LABELS, MEMBER_LABELS_TEXT, MEMBER_CLASSES_GIVEN
from core.member_host_surface import member_host_shape
from core.member_schema import schema_find
from core.member_schema_table import schema_estimator
from core.member_schema_cache import schema_estimator_ref, SchemaEstimatorPtr
from core.member_schema_run import (
    schema_attribute_find, schema_attribute_read, schema_attribute_copy, schema_attribute_shape,
    schema_attribute_items, schema_attribute_item,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_ATTR_STATE, SCHEMA_VALUE_BYTES,
)
# ABI 10 (lane A3-R): RESULT fields of a method (get_feature_names_out's names, a splitter's folds, radius_neighbors),
# the sparse descriptor's layout word (core/member_csr_input.mojo: the header's MOJOLEARN_LAYOUT_SPARSE)
from core.result_store import ResultArray, result_copy, RESULT_DTYPE_TEXT
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.device_route import DEVICE_INSTALL
# ABI 14 (lane adapters2): the presented form of an attribute (NOT_IN_CORE rows 8, 9)
from core.member_present import member_present_attribute, PRESENT_NONE
# adapters3 (item 4, NOT_IN_CORE rows 4, 5, 7 in the in-process API): y's role routed by the core (MEMBER_CLASSES_GIVEN),
# the presented form of an output (its call form: TEXT labels answered in a RESULT field), the one-call construction
from core.member_present_entry import member_present_output, PRESENT_CALL_RESULT
from core.member_construct_steps import member_construct_steps
from core.process_setup import process_setup  # the once-per-process setup (P6, audit of lane lost-mechanisms)
# lane forms-b (ABI 15): the NN blocks' in-place float32 state lent from a buffer this adapter pins (`lend_f32`), a
# DATETIMES parameter in the caller's tick (`get_param_times`: the C API's mojolearn_estimator_get_param_times body)
from std.memory import ArcPointer
from core.member_lent import lent_view_f32
# lane adapters-thin (K4, K5, K7): the core's container RESULT, the TREE value kinds and the folds reading of a TREE (the
# functions the C entries call: capi mojolearn_estimator_result, `_c_named_into`)
from core.member_container_result import member_container_result
from core.member_host_door import member_host_list_refuse
# lane thin3-g3 (thin2-core item 3): THE LIST FORM IN PLACE, the C library's mojolearn_member_list_counts and its
# n_dst == t call (the same core functions the C root calls)
from core.member_host_door import member_host_list_attribute, member_host_list_sizes, member_host_call_list_dsts
from core.member_param_tree import (
    SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT, TREE_ARRAY, TREE_BYTES, TREE_BIGINT, TREE_RECORD, TREE_OTHER,
    tree_fold_words,
)
from core.member_schema_types import SCHEMA_VALUE_DATETIMES
from core.member_schema_types import SCHEMA_INTEGERS_BOOLS  # lane wiring-rows: a boolean mask's INTEGERS value
from core.admission_array import (
    admission_ns_per_tick, admission_ns_ticks, admission_epoch_shift_ticks, ADMIT_DTYPE_DATETIME,
    ADMIT_STRIDED_EPOCH_RATA_DIE,
)

comptime _ARGS = "ValueError: mojolearn Mojo API: "


def mojo_api_error(text: String) -> Error:
    """An argument refusal of the Mojo adapter itself (not the core's)."""
    return Error(_ARGS + text)


def host_matrix(data: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32) raises -> MemberMatrix:
    """A dense row-major host view of `rows` x `cols` elements of `dtype` at address `data` (no copy): the
    zero-copy door for a caller holding its own memory (a pointer from a MAX host buffer, an UnsafePointer). Rows
    0 is a view of no rows (the admission refuses an empty X in the Python door's words)."""
    if rows < 0 or cols < 0:
        raise mojo_api_error("negative shape (" + String(rows) + ", " + String(cols) + ")")
    if rows > 0 and cols > 0 and data == 0:
        raise mojo_api_error("a NULL address with shape (" + String(rows) + ", " + String(cols) + ")")
    return MemberMatrix(data, rows, cols, dtype)


def f32_matrix(x: List[Float32], rows: Int, cols: Int, name: String) raises -> MemberMatrix:
    """`x` (row-major, `rows` x `cols`) as a host view, for the duration of the caller's call."""
    if rows < 0 or cols < 0:
        raise mojo_api_error(name + ": negative shape (" + String(rows) + ", " + String(cols) + ")")
    if len(x) != rows * cols:
        raise mojo_api_error(name + " holds " + String(len(x)) + " values; shape (" + String(rows) + ", "
            + String(cols) + ") needs " + String(rows * cols))
    return MemberMatrix(Int(x.unsafe_ptr()) if len(x) > 0 else 0, rows, cols, MEMBER_F32)


def i32_matrix(y: List[Int32], rows: Int, name: String) raises -> MemberMatrix:
    """`y` (one int32 class code a row) as a host column view."""
    if len(y) != rows:
        raise mojo_api_error(name + " holds " + String(len(y)) + " values; " + String(rows) + " rows need "
            + String(rows))
    return MemberMatrix(Int(y.unsafe_ptr()) if len(y) > 0 else 0, rows, 1, MEMBER_I32)


def labels_matrix(y: List[Float64], rows: Int, name: String) raises -> MemberMatrix:
    """`y` (one NUMERIC class label a row, float64) as a host column view: the core encodes the labels (fit with
    `classes` MEMBER_CLASSES_LABELS; core/member_labels.mojo), predicts and scores them back (lane CORE-ADMIT)."""
    if len(y) != rows:
        raise mojo_api_error(name + " holds " + String(len(y)) + " values; " + String(rows) + " rows need "
            + String(rows))
    return MemberMatrix(Int(y.unsafe_ptr()) if len(y) > 0 else 0, rows, 1, MEMBER_F64)


def text_labels(y: List[String]) raises -> List[UInt8]:
    """`y` (one TEXT class label a row) packed ONCE into one buffer of the values' UTF-8 bytes, each followed by a NUL:
    the core's TEXT form (capi/mojolearn_core.h "THE LABELS RULE", ABI 9 amended; core/member_labels.mojo
    MEMBER_LABELS_TEXT). The core encodes them as Python encodes str labels (sorted by code point), keeps classes_ and
    predicts the class index. The one copy of the labels this adapter makes (a Mojo String holds its bytes without a
    NUL). A label holding a NUL byte is REFUSED here in words (the header: the adapter refuses it in its one packing
    copy, the one check the core cannot make, which reads each value up to its NUL; a Mojo String can hold one; lane
    AUDIT-A2-R: was passed, and the core would have read it as two values). The caller keeps the buffer alive past the
    call that reads it (`text_matrix`)."""
    var total = 0
    for i in range(len(y)):  # the labels' lengths (the one pass that sizes the buffer)
        total += y[i].byte_length() + 1
    var packed = List[UInt8](length=total, fill=0)  # the NULs are the fill
    var base = Int(packed.unsafe_ptr())
    var at = 0
    for i in range(len(y)):  # the one copy of each label's bytes
        var view = y[i].as_bytes()
        var n = len(view)
        for j in range(n):  # the NUL check the core cannot make, over the bytes this loop copies anyway
            if view[j] == 0:
                raise mojo_api_error("y[" + String(i) + "] holds a NUL byte: a text label is passed up to its NUL, "
                    + "so it cannot hold one")
        if n > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(view.unsafe_ptr())),
                          count=n)
        at += n + 1
    return packed^


def text_matrix(packed: List[UInt8], rows: Int) -> MemberMatrix:
    """A `text_labels` buffer of `rows` values as y's view (rows x 1, MEMBER_LABELS_TEXT)."""
    return MemberMatrix(Int(packed.unsafe_ptr()) if len(packed) > 0 else 0, rows, 1, MEMBER_LABELS_TEXT)


def text_values(bytes: List[UInt8]) raises -> List[String]:
    """NUL-ended UTF-8 values packed one after the other (a TEXT attribute as the core copies it: classes_ of a fit
    on text labels) as Strings, split at the NULs. Once per read (Member reads classes_ once after a fit)."""
    var out = List[String]()
    var base = Int(bytes.unsafe_ptr())
    var start = 0
    for i in range(len(bytes)):  # small-loop(the bytes of one TEXT attribute, once per read)
        if bytes[i] == 0:
            # the value's bytes up to its NUL, copied once (core/native_string.mojo: the compiled Mojo 1.2 spelling;
            # lane AUDIT-A2-R: was a Span / String(from_utf8=) form no core file uses)
            out.append(unsafe_string_from_utf8_cstr(
                Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=base + start)))
            start = i + 1
    if start != len(bytes):
        raise mojo_api_error("a TEXT attribute does not end with a NUL")
    _ = len(bytes)
    return out^


def weights_matrix(w: List[Float32], rows: Int) raises -> MemberMatrix:
    """sample_weight: empty = not given, else one float32 a row."""
    if len(w) == 0:
        return MemberMatrix()
    if len(w) != rows:
        raise mojo_api_error("sample_weight holds " + String(len(w)) + " values; X has " + String(rows) + " rows")
    return MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)


def out_matrix(dst: List[Float32], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    """A caller's output List as the dst view (written during the call; the caller names it again after)."""
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


def out_matrix(dst: List[Int32], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


def out_matrix(dst: List[Float64], rows: Int, cols: Int, dtype: Int) -> MemberMatrix:
    return MemberMatrix(Int(dst.unsafe_ptr()) if len(dst) > 0 else 0, rows, cols, dtype)


# ---- named values (the generated wrappers turn each typed argument into one; lane ADAPTER-GEN)


def named_bool(value: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String(""))


def named_int(value: Int) -> SchemaValue:
    """An int, exact (an int64 travels whole: core/member_schema_types.mojo SchemaValue.integer)."""
    return SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String(""))


def named_float(value: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, value, String(""))


def named_text(value: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy())


def named_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def named_numbers(values: List[Float64]) -> SchemaValue:
    """A tuple of numbers (MinMaxScaler's feature_range; core/member_schema_types.mojo SCHEMA_VALUE_NUMBERS)."""
    return SchemaValue(values.copy())


def named_array(values: List[Float64], cols: Int) -> SchemaValue:
    """An ARRAY (ABI 8, spec C5): `values` row-major, `cols` its columns (0: a vector; KMeans' init centres)."""
    return SchemaValue(SCHEMA_VALUE_ARRAY, values.copy(), cols, List[String]())


def named_dict(keys: List[String], values: List[Float64]) -> SchemaValue:
    """A DICT with text keys (ABI 8, spec C5): `values[k]` of `keys[k]` (KernelDensity's metric_params)."""
    return SchemaValue(SCHEMA_VALUE_DICT, values.copy(), 0, keys.copy())


def named_dict(keys: List[Float64], values: List[Float64]) -> SchemaValue:
    """A DICT with numeric keys (ABI 8, spec C5: class_weight {label: weight}): the keys then the values."""
    var both = keys.copy()
    for k in range(len(values)):  # small-loop(the entries of one dict value)
        both.append(values[k])
    return SchemaValue(SCHEMA_VALUE_DICT, both^, 0, List[String]())


def named_integers(values: List[Int64], cols: Int) raises -> SchemaValue:
    """ABI 10 (decision (c)): an EXACT int64 list (C MOJOLEARN_VALUE_INTEGERS): a vector (`cols` 0) or a matrix of
    `cols` columns row-major, its float64 views beside the int64 elements themselves (`exact`), as the C library
    decodes it (naive Bayes classes above 2**53, a GBDT's index lists)."""
    if cols < 0 or (cols > 0 and len(values) % cols != 0):
        raise mojo_api_error("an integers value of " + String(len(values)) + " elements in " + String(cols) + " columns")
    var views = List[Float64](capacity=len(values))
    for k in range(len(values)):  # small-loop(the elements of one parameter value, once per value)
        views.append(Float64(values[k]))
    var whole: SchemaValue
    if cols == 0:
        whole = SchemaValue(views^)
    else:
        whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, cols, List[String]())
    whole.exact = values.copy()
    return whole^


def named_bools(values: List[Bool]) raises -> SchemaValue:
    """Lane wiring-rows (ABI 15; modelled on `named_integers` above): a BOOLEAN MASK, the INTEGERS value of its 0 / 1
    marked as a boolean array's (C MOJOLEARN_VALUE_BOOLS; core/member_schema_types.mojo SCHEMA_INTEGERS_BOOLS), as the
    C library decodes it: a parameter that takes a mask or indices (TotalCountNormalizer's columns) reads a mask."""
    var words = List[Int64](capacity=len(values))
    var views = List[Float64](capacity=len(values))
    for k in range(len(values)):  # small-loop(the elements of one parameter value, once per value)
        words.append(Int64(1) if values[k] else Int64(0))
        views.append(1.0 if values[k] else 0.0)
    # an ARRAY vector, as capi `_c_named_into` decodes a BOOLS value (a bool array reaches every other reader as the
    # float64 ARRAY of 0 / 1 it always did)
    var whole = SchemaValue(SCHEMA_VALUE_ARRAY, views^, 0, List[String]())
    whole.exact = words^
    whole.integer = Int64(SCHEMA_INTEGERS_BOOLS)
    return whole^


def named_texts(values: List[String]) raises -> SchemaValue:
    """ABI 10 (decision (c)): a LIST OF TEXTS (C MOJOLEARN_VALUE_TEXTS: Harmony's reference values, a categories
    list, a partial_fit's text classes): kind TEXT, `texts` the items and `text` them joined by "\\x1f", as the C
    library decodes it. A value holding a NUL byte is refused (the C form cannot pass one)."""
    var joined = String("")
    for k in range(len(values)):  # small-loop(the items of one parameter value, once per value)
        var view = values[k].as_bytes()
        for j in range(len(view)):  # the NUL check of the C form, over the item's bytes
            if view[j] == 0:
                raise mojo_api_error("texts[" + String(k) + "] holds a NUL byte")
        if k > 0:
            joined += chr(31)
        joined += values[k]
    var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
    listed.texts = values.copy()
    return listed^


def named_tuple_texts(tuples: List[List[String]]) raises -> SchemaValue:
    """Lane adapt2 (nn1b W4, offer.tuple_texts: a keyword whose Python value is a list of tuples): ONE TEXTS value, each
    tuple one text of its fields joined by the unit separator "\\x1f" (an int field as its decimal text). The core
    splits them."""
    var joined = List[String](capacity=len(tuples))
    for k in range(len(tuples)):  # small-loop(the tuples of one parameter value, once per value)
        var t = String("")
        for j in range(len(tuples[k])):
            if j > 0:
                t += chr(31)
            t += tuples[k][j]
        joined.append(t^)
    return named_texts(joined)


def named_tensors(ids: List[Int64]) -> SchemaValue:
    """Lane wire-gen (C52): a list of session tensor ids (C MOJOLEARN_VALUE_TENSORS), as the C library decodes it
    (WIRE_WAVE1_CONTRACT.md A3.3): a NUMBERS value, cols 0, its float64 views beside the exact ids (`exact`). One id
    alone is `named_int`."""
    var views = List[Float64](capacity=len(ids))
    for k in range(len(ids)):  # small-loop(the ids of one parameter value, once per value)
        views.append(Float64(ids[k]))
    var listed = SchemaValue(views^)
    listed.exact = ids.copy()
    return listed^


def named_bytes(items: List[List[UInt8]]) -> SchemaValue:
    """Lane wire-gen2 (lm1; C MOJOLEARN_VALUE_BYTES 15, WIRE_WAVE1_CONTRACT.md A3.3): byte strings that may hold NUL, as
    the C library decodes them: SCHEMA_VALUE_BYTES, `texts` each item's raw bytes, `exact` their lengths, `integer` the
    count. Read only by a param that takes bytes; any other refuses it."""
    var value = SchemaValue(SCHEMA_VALUE_BYTES, Float64(len(items)), Int64(len(items)), String(""))
    for k in range(len(items)):  # small-loop(the items of one parameter value, once per value)
        var raw = items[k].copy()
        value.exact.append(Int64(len(raw)))
        # (the form of core/native_json_value.mojo:460; the bytes are kept as they are, NUL included)
        value.texts.append(String(StringSlice(unsafe_from_utf8=Span(raw))))
        _ = len(raw)
    return value^


struct SparseInput(Movable):
    """A SPARSE X (ABI 10, decision (g); capi/mojolearn_core.h `mojolearn_sparse`): the twelve int64 words of the
    header's descriptor, held here, pointing at the CALLER's arrays (no copy: the caller keeps them alive past every
    call that reads `matrix()`). layout MOJOLEARN_SPARSE_CSR 1 / _CSC 2 / _COO 3; `data` 0 for a pattern matrix (every
    stored value 1); dtypes MEMBER_F32 / _F64 / _I32 / _I64; flags MOJOLEARN_SPARSE_ONE_BASED 1, _CANONICAL 2. The core
    takes it where the method's X may be sparse (UMAP's precomputed graph) and refuses it in words elsewhere."""

    var words: List[Int64]

    def __init__(out self, layout: Int, rows: Int, cols: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int,
                 index_dtype: Int, pointers: Int, pointer_dtype: Int, flags: Int):
        self.words = [Int64(layout), Int64(rows), Int64(cols), Int64(nnz), Int64(data), Int64(data_dtype),
                      Int64(indices), Int64(index_dtype), Int64(pointers), Int64(pointer_dtype), Int64(flags),
                      Int64(0)]

    @staticmethod
    def counted(layout: Int, rows: Int, cols: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int,
                index_dtype: Int, pointers: Int, pointer_dtype: Int, flags: Int, pointer_count: Int, index_count: Int,
                data_count: Int) -> SparseInput:
        """ABI 15 (capi/mojolearn_core.h MOJOLEARN_SPARSE_COUNTED 8): the descriptor with its arrays' element counts
        (`pointers`, `indices`, `data`; 0 for a NULL array) in three words after the twelve, so the core refuses a part
        shorter than the shape and nnz say, in words, before reading it. A caller that knows its arrays' lengths (a
        List's len) passes them here."""
        var made = SparseInput(layout, rows, cols, nnz, data, data_dtype, indices, index_dtype, pointers, pointer_dtype,
                               flags | _SPARSE_COUNTED)
        made.words.append(Int64(pointer_count))
        made.words.append(Int64(index_count))
        made.words.append(Int64(data_count))
        return made^

    def matrix(self) -> MemberMatrix:
        """X's view: the descriptor's address with the layout word (the core's input cast passes it through)."""
        return MemberMatrix(Int(self.words.unsafe_ptr()), Int(self.words[1]), Int(self.words[2]), MEMBER_LAYOUT_SPARSE)


#: capi/mojolearn_core.h MOJOLEARN_SPARSE_COUNTED (core/member_csr_input.mojo reads the flag): the descriptor is fifteen
#: words, its arrays' counts after the twelve
comptime _SPARSE_COUNTED = 8


# ---- lane forms-c: THE TABLE X (capi/mojolearn_core.h "A TABLE X"; tools/ops/adapter_templates/plan.py TABLE_FORM)

comptime _TABLE_F32 = 0     # a column of numbers held as List[Float32]
comptime _TABLE_F64 = 1     # ... List[Float64]
comptime _TABLE_I64 = 2     # ... List[Int64]
comptime _TABLE_TEXT = 3    # text cells, laid out once (a CELLS piece)
comptime _TABLE_CODES = 4   # int32 codes (0-based, -1 missing) and a CELLS piece of their categories


struct Table(Movable):
    """THE TABLE X (lane forms-c; capi/mojolearn_core.h "A TABLE X"): an X whose columns are not all numbers, as the
    typed columns a Mojo program holds, in feature order: numbers (`add_numbers`: a List[Float32], List[Float64] or
    List[Int64], MOVED in and lent to the core by pointer as a rank-1 strided descriptor, no copy), texts with missing
    values (`add_texts`: List[Optional[String]], laid out ONCE here as one CELLS piece: a tag per row, TEXT or NONE, an
    int64 word per row, the UTF-8 bytes back to back and rows + 1 offsets) and categoricals (`add_codes`: int32 codes
    counting from 0, -1 missing, MOVED in and lent by pointer, with their categories as one CELLS piece). `matrix()` is
    the X view every Member call and every generated method takes where its X may be a table (MemberMatrix with the
    TABLE_X word; the core admits it once: core/admission_table.mojo `table_admit`, the C library's). Nothing is
    encoded, sorted, hashed or parsed here: the core keys the categories, and only GradientBoosting (its
    cat_features) reads a text or categorical column; any other estimator refuses one in words. LIFETIME: the view
    points into this Table: keep it alive and unchanged until the call that reads it returns (the core copies what a
    fitted model keeps, its category map)."""

    var n_rows: Int
    var kinds: List[Int]        # per feature: _TABLE_*
    var slots: List[Int]        # per feature: its index in its kind's storage
    var cats: List[Int]         # per feature: a codes column's categories (a cells slot); -1 otherwise
    var f32: List[List[Float32]]
    var f64: List[List[Float64]]
    var i64: List[List[Int64]]
    var codes: List[List[Int32]]
    var cell_rows: List[Int]
    var cell_tags: List[List[UInt8]]
    var cell_words: List[List[Int64]]
    var cell_text: List[List[UInt8]]
    var cell_offsets: List[List[Int64]]
    var desc: List[Int64]       # the descriptor words `matrix()` lays out (table, pieces, category pieces, strided)

    def __init__(out self):
        self.n_rows = -1
        self.kinds = List[Int]()
        self.slots = List[Int]()
        self.cats = List[Int]()
        self.f32 = List[List[Float32]]()
        self.f64 = List[List[Float64]]()
        self.i64 = List[List[Int64]]()
        self.codes = List[List[Int32]]()
        self.cell_rows = List[Int]()
        self.cell_tags = List[List[UInt8]]()
        self.cell_words = List[List[Int64]]()
        self.cell_text = List[List[UInt8]]()
        self.cell_offsets = List[List[Int64]]()
        self.desc = List[Int64]()

    def rows(self) -> Int:
        return self.n_rows if self.n_rows > 0 else 0

    def cols(self) -> Int:
        return len(self.kinds)

    def _rows_of(mut self, n: Int) raises:
        """Every column holds the table's rows (the first column says how many)."""
        if self.n_rows < 0:
            self.n_rows = n
        elif n != self.n_rows:
            raise mojo_api_error("table column " + String(len(self.kinds)) + " holds " + String(n) + " rows; the table has "
                + String(self.n_rows))

    def add_numbers(mut self, var values: List[Float32]) raises:
        """A column of numbers (float32), moved into this Table and lent by pointer."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_F32)
        self.slots.append(len(self.f32))
        self.cats.append(-1)
        self.f32.append(values^)

    def add_numbers(mut self, var values: List[Float64]) raises:
        """A column of numbers (float64; NaN missing), moved into this Table and lent by pointer."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_F64)
        self.slots.append(len(self.f64))
        self.cats.append(-1)
        self.f64.append(values^)

    def add_numbers(mut self, var values: List[Int64]) raises:
        """A column of numbers (int64), moved into this Table and lent by pointer."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_I64)
        self.slots.append(len(self.i64))
        self.cats.append(-1)
        self.i64.append(values^)

    def add_texts(mut self, values: List[Optional[String]]) raises:
        """A column of texts, None missing: its cells laid out ONCE (`_cells`)."""
        self._rows_of(len(values))
        self.kinds.append(_TABLE_TEXT)
        self.slots.append(self._cells(values))
        self.cats.append(-1)

    def add_codes(mut self, var codes: List[Int32], categories: List[String]) raises:
        """A categorical column: `codes[r]` the 0-based index of row r's category in `categories`, -1 (any negative
        code) missing; the codes moved in and lent by pointer, the categories laid out once as text cells. Nothing is
        checked or shifted here: the core reads the codes and refuses one outside the categories in words."""
        self._rows_of(len(codes))
        var names = List[Optional[String]](capacity=len(categories))
        for k in range(len(categories)):  # small-loop(the column's categories, once per column)
            names.append(Optional[String](categories[k].copy()))
        self.kinds.append(_TABLE_CODES)
        self.slots.append(len(self.codes))
        self.cats.append(self._cells(names))
        self.codes.append(codes^)

    def _cells(mut self, values: List[Optional[String]]) -> Int:
        """`values` laid out ONCE as a CELLS piece's buffers (capi/mojolearn_core.h MOJOLEARN_COLUMN_CELLS): a uint8 tag
        per row (TEXT, or NONE for a missing value), an int64 word per row (0 for these tags), the texts' UTF-8 bytes
        back to back and rows + 1 int64 offsets; their slot. Serial by nature: one String at a time, each copied once
        (modelled on `text_labels`)."""
        var n = len(values)
        var total = 0
        for r in range(n):  # the texts' lengths (the one pass that sizes the buffer)
            if values[r]:
                total += values[r].value().byte_length()
        var tags = List[UInt8](length=n if n > 0 else 1, fill=UInt8(TABLE_CELL_NONE))
        var words = List[Int64](length=n if n > 0 else 1, fill=0)
        var offsets = List[Int64](length=n + 1, fill=0)
        var text = List[UInt8](length=total if total > 0 else 1, fill=0)
        var base = Int(text.unsafe_ptr())
        var at = 0
        for r in range(n):  # one cell: its tag and its bytes, copied once
            if values[r]:
                var view = values[r].value().as_bytes()
                var k = len(view)
                if k > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(view.unsafe_ptr())),
                                  count=k)
                at += k
                tags[r] = UInt8(TABLE_CELL_TEXT)
            offsets[r + 1] = Int64(at)
        var slot = len(self.cell_tags)
        self.cell_rows.append(n)
        self.cell_tags.append(tags^)
        self.cell_words.append(words^)
        self.cell_text.append(text^)
        self.cell_offsets.append(offsets^)
        return slot

    def _cells_piece(mut self, at: Int, feature: Int, slot: Int):
        """The twelve words of the CELLS piece of cells `slot` at word `at` of `desc`."""
        self.desc[at] = Int64(TABLE_COLUMN_CELLS)
        self.desc[at + 1] = Int64(feature)
        self.desc[at + 2] = Int64(self.cell_rows[slot])
        self.desc[at + 4] = Int64(Int(self.cell_tags[slot].unsafe_ptr()))
        self.desc[at + 5] = Int64(Int(self.cell_words[slot].unsafe_ptr()))
        self.desc[at + 6] = Int64(Int(self.cell_text[slot].unsafe_ptr()))
        self.desc[at + 7] = Int64(Int(self.cell_offsets[slot].unsafe_ptr()))

    def matrix(mut self) raises -> MemberMatrix:
        """X's view: the mojolearn_table words laid out in `desc` (the table, a piece per column, a codes column's
        category piece, a rank-1 strided descriptor per numbers or codes column), its address with the TABLE_X word.
        Laid out per call to this method (a few words a column); the columns' buffers are lent, never copied."""
        var n = len(self.kinds)
        if n == 0:
            raise mojo_api_error("a table X has at least one column")
        var n_codes = len(self.codes)
        var n_strided = 0
        for j in range(n):  # driver-loop: over the table's columns
            if self.kinds[j] != _TABLE_TEXT:
                n_strided += 1
        var at_pieces = TABLE_WORDS
        var at_cats = at_pieces + TABLE_COLUMN_WORDS * n
        var at_strided = at_cats + TABLE_COLUMN_WORDS * n_codes
        # sized once (no growth after the addresses below are taken)
        self.desc = List[Int64](length=at_strided + ADMIT_STRIDED_WORDS * n_strided, fill=0)
        var base = Int(self.desc.unsafe_ptr())
        var rows = self.rows()
        self.desc[0] = Int64(rows)
        self.desc[1] = Int64(n)
        self.desc[2] = Int64(n)
        self.desc[3] = Int64(base + 8 * at_pieces)
        var s = 0
        var c = 0
        for j in range(n):  # driver-loop: over the table's columns
            var p = at_pieces + TABLE_COLUMN_WORDS * j
            var kind = self.kinds[j]
            var slot = self.slots[j]
            if kind == _TABLE_TEXT:
                self._cells_piece(p, j, slot)
                continue
            var data: Int = 0
            var dtype: Int = MEMBER_F32
            var elem: Int = 4
            if kind == _TABLE_F32:
                data = Int(self.f32[slot].unsafe_ptr())
            elif kind == _TABLE_F64:
                data = Int(self.f64[slot].unsafe_ptr())
                dtype = MEMBER_F64
                elem = 8
            elif kind == _TABLE_I64:
                data = Int(self.i64[slot].unsafe_ptr())
                dtype = MEMBER_I64
                elem = 8
            else:
                data = Int(self.codes[slot].unsafe_ptr())
                dtype = MEMBER_I32
            var d = at_strided + ADMIT_STRIDED_WORDS * s
            s += 1
            self.desc[d] = Int64(data if rows > 0 else base)
            self.desc[d + 1] = Int64(dtype)
            self.desc[d + 2] = 1           # rank
            self.desc[d + 6] = Int64(rows)  # extent 0
            self.desc[d + 14] = Int64(elem)  # stride 0, in bytes
            self.desc[p] = Int64(TABLE_COLUMN_CODES) if kind == _TABLE_CODES else Int64(TABLE_COLUMN_NUMBERS)
            self.desc[p + 1] = Int64(j)
            self.desc[p + 2] = Int64(rows)
            self.desc[p + 4] = Int64(base + 8 * d)
            if kind == _TABLE_CODES:
                var q = at_cats + TABLE_COLUMN_WORDS * c
                c += 1
                self._cells_piece(q, j, self.cats[j])
                self.desc[p + 5] = Int64(base + 8 * q)  # aux: the category piece
                self.desc[p + 10] = 1                   # count: one category piece
        return MemberMatrix(base, rows, n, TABLE_X)


def table_x_in(mut call: MemberCall, family: Int, mut held: List[UInt64]) raises:
    """THE TABLE X of an in-process call (lane forms-c): an X whose dtype carries TABLE_X (`Table.matrix`) admitted ONCE
    by the core's table admission (core/admission_table.mojo `table_admit`: the dense float32 X, and the keyed
    columns' keys and info rows, which only the Gbdt member reads; any other family refused in words when a column is
    not numbers), the same steps capi/mojolearn_core_capi.mojo `_strided_in` takes at the C boundary (WIRING: one core
    body for both). `held` keeps the admitted words alive past the member call (the caller names it again after). One
    bit test for every other X. (The body is the core's one, core/admission_table.mojo `table_call_in`.)"""
    if (call.x.dtype & TABLE_X) == 0 or call.x.data == 0:
        return
    table_call_in(call, family, held)


# ---- lane forms-c (item 2): the state's warnings, in the Mojo form (no warnings module: read, never raised)

#: Python's warning class of each capi/mojolearn_estimators.h MOJOLEARN_NOTICE_CATEGORY_* (1 .. 8)
def notice_category_name(category: Int) -> String:
    """The Python warning class of a notice category (MOJOLEARN_NOTICE_CATEGORY_*): 1 UserWarning, 2 RuntimeWarning, 3
    UndefinedMetricWarning, 4 DataConversionWarning, 5 DeprecationWarning, 6 ComplexWarning, 7
    NumericProfileSpeedWarning, 8 FitFailedWarning; any other "Warning". (Lane thin3-g3: the core's one table,
    core/member_notice_text.mojo `member_notice_category_name`; was a copy of it here.)"""
    var name = member_notice_category_name(category)
    if name.byte_length() == 0:
        return String("Warning")
    return name^


struct Notices(Movable):
    """The warnings a state holds, in Python's order (`Member.notices`): `texts[k]` in the Python door's words,
    `categories[k]` its MOJOLEARN_NOTICE_CATEGORY_* (`notice_category_name`)."""

    var texts: List[String]
    var categories: List[Int]

    def __init__(out self):
        self.texts = List[String]()
        self.categories = List[Int]()

    def count(self) -> Int:
        return len(self.texts)


def result_nested_count(fields: List[ResultArray], path: String) raises -> Int:
    """THE NESTING OF A DOTTED RESULT (core/result_store.mojo; lane adapters-thin, K1, the one grammar every adapter
    reads): the item count of `path` when the RESULT's "@nesting" lists it (a LIST / TUPLE: its items "<path>.0" ..;
    "" the root), else -1. A scan of the few names, once per read."""
    var at = -1
    var counts_at = -1
    for k in range(len(fields)):  # small-loop(the result's fields)
        if fields[k].name == "@nesting":
            at = k
        elif fields[k].name == "@nesting_counts":
            counts_at = k
    if at < 0 or counts_at < 0:
        return -1
    var paths = text_values(fields[at].data)
    var counts = List[Int64](length=fields[counts_at].count(), fill=0)
    if len(counts) > 0:
        result_copy(fields[counts_at], Int(counts.unsafe_ptr()), len(counts) * 8, MEMBER_I64)
    for k in range(min(len(paths), len(counts))):  # small-loop(the nested paths)
        if paths[k] == path:
            return Int(counts[k])
    return -1


def result_field_f64(fields: List[ResultArray], name: String) raises -> List[Float64]:
    """Field `name`'s elements as float64 row-major (one copy by the core: result_copy), empty when the RESULT has no
    such field (a nested item with no field)."""
    for k in range(len(fields)):  # small-loop(the result's fields)
        if fields[k].name == name:
            var out = List[Float64](length=fields[k].count(), fill=0.0)
            if len(out) > 0:
                result_copy(fields[k], Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
            return out^
    return List[Float64]()


struct NamedOutputs(Movable):
    """What one `Member.call_named` answers: the call's value (a score-like method's number) and the fields of the
    RESULT a method keeps (its data-sized or text outputs: get_feature_names_out's names, a splitter's train / test,
    radius_neighbors' rows), by name; a method writing into the caller's dsts keeps none."""

    var value: Float64
    var fields: List[ResultArray]

    def __init__(out self, value: Float64, var fields: List[ResultArray]):
        self.value = value
        self.fields = fields^

    def index(self, name: String) -> Int:
        """The position of field `name`, -1 when there is none (a scan of the few fields, once per read)."""
        for k in range(len(self.fields)):  # small-loop(the result's fields)
            if self.fields[k].name == name:
                return k
        return -1

    def f64(self, name: String) raises -> List[Float64]:
        """Field `name`'s elements as float64, row-major (int64 indices and counts exact below 2**53), copied once by
        the core (core/result_store.mojo `result_copy`)."""
        var k = self.index(name)
        if k < 0:
            raise mojo_api_error("no field named '" + name + "' in this call's result")
        ref field = self.fields[k]
        if field.dtype == RESULT_DTYPE_TEXT:
            raise mojo_api_error("field '" + name + "' is text: read it with texts()")
        var out = List[Float64](length=field.count(), fill=0.0)
        if len(out) > 0:
            result_copy(field, Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
        return out^

    def ints(self, name: String) raises -> List[Int]:
        """Lane forms-b (plan.container_of, item type "int": Session.shape): field `name`'s elements as Python's ints,
        copied once by the core as int64 (exact)."""
        var k = self.index(name)
        if k < 0:
            raise mojo_api_error("no field named '" + name + "' in this call's result")
        ref field = self.fields[k]
        if field.dtype == RESULT_DTYPE_TEXT:
            raise mojo_api_error("field '" + name + "' is text: read it with texts()")
        var words = List[Int64](length=field.count(), fill=0)
        if len(words) > 0:
            result_copy(field, Int(words.unsafe_ptr()), len(words) * 8, MEMBER_I64)
        var out = List[Int](capacity=len(words))
        for i in range(len(words)):  # small-loop(the field's elements, once per read)
            out.append(Int(words[i]))
        return out^

    def texts(self, name: String) raises -> List[String]:
        """A TEXT field (get_feature_names_out's names) as Strings, split at its NULs."""
        var k = self.index(name)
        if k < 0:
            raise mojo_api_error("no field named '" + name + "' in this call's result")
        if self.fields[k].dtype != RESULT_DTYPE_TEXT:
            raise mojo_api_error("field '" + name + "' is not text: read it with f64()")
        return text_values(self.fields[k].data)

    def text(self, name: String) raises -> String:
        """adapters3 (wire6 W6-3): a TEXT field the core declares of rank 0 (Sequential.layers' layer name) as ONE
        String; a field of any other rank is refused (read it with texts())."""
        var k = self.index(name)
        if k < 0:
            raise mojo_api_error("no field named '" + name + "' in this call's result")
        if self.fields[k].dtype != RESULT_DTYPE_TEXT or self.fields[k].rank != 0:
            raise mojo_api_error("field '" + name + "' is not one text: read it with texts() or f64()")
        var values = text_values(self.fields[k].data)
        if len(values) == 0:
            return String("")
        return values[0].copy()

    # ---- lane adapters-thin (K1, K2, K4): the core's NESTED RESULT read by name (a typed wrapper's fixed types)

    def count(self, path: String) raises -> Int:
        """The item count of `path` ("" the root) when the core lists it as a LIST / TUPLE in "@nesting" (a container
        attribute's items, a list answer's outputs), else -1 (core/result_store.mojo THE NESTING OF A DOTTED RESULT)."""
        return result_nested_count(self.fields, path)

    def int_at(self, name: String) raises -> Int:
        """A rank-0 field (an item the core wrote in its stated type "int") as an Int, exact (int64)."""
        var v = self.ints(name)
        if len(v) != 1:
            raise mojo_api_error("field '" + name + "' holds " + String(len(v)) + " values, not one")
        return v[0]

    def f64_at(self, name: String) raises -> Float64:
        """A rank-0 field (an item of type "float") as a Float64."""
        var v = self.f64(name)
        if len(v) != 1:
            raise mojo_api_error("field '" + name + "' holds " + String(len(v)) + " values, not one")
        return v[0]

    def bool_at(self, name: String) raises -> Bool:
        """A rank-0 field (an item of type "bool") as a Bool."""
        return self.f64_at(name) != 0.0

    # (Deleted, lane thin3-g3: list_f64 / list_f32, the readers of THE LIST FORM's RESULT fields "<name>.<j>"; the
    # list form is written in place now: `list_float32` / `list_float64` below.)


struct CSRAnswer(Movable):
    """Lane adapt2 (C60 "output" "same" / "csr", contract A3.6): a method's answer for a SparseInput X, in CSR form, over
    the call's RESULT fields: `data`, and `indices` / `indptr` / `shape` where the core gives them (none: the answer
    keeps X's own structure, `same_structure`, its data in X's stored order). Each read is one copy out (`f64`)."""

    var fields: NamedOutputs

    def __init__(out self, var fields: NamedOutputs):
        self.fields = fields^

    def same_structure(self) -> Bool:
        return self.fields.index("indices") < 0

    def data(self) raises -> List[Float64]:
        return self.fields.f64("data")

    def indices(self) raises -> List[Float64]:
        return self.fields.f64("indices")

    def indptr(self) raises -> List[Float64]:
        return self.fields.f64("indptr")

    def shape(self) raises -> List[Float64]:
        return self.fields.f64("shape")


@always_inline
def put(mut keys: List[String], mut values: List[SchemaValue], key: StaticString, var value: SchemaValue):
    """One named value of a construction (lane adapters-thin Layer 2: the generated constructors make one call per
    parameter, `put(keys, values, "n_clusters", named_int(n_clusters))`; the same key and value as the two appends it
    replaces, so the same work). (thin-g3 audit: `key` a StaticString, as core/verify_run.mojo `_trace_lane` takes a
    literal: one body, not one parametric StringLiteral instance per key across the generated constructors.)"""
    keys.append(String(key))
    values.append(value^)


def named_opt_int(value: Optional[Int]) -> SchemaValue:
    if value:
        return named_int(value.value())
    return named_none()


def named_opt_float(value: Optional[Float64]) -> SchemaValue:
    if value:
        return named_float(value.value())
    return named_none()


def named_opt_text(value: Optional[String]) -> SchemaValue:
    if value:
        return named_text(value.value())
    return named_none()


struct Value(Copyable, Movable):
    """A parameter value of more than one type (RandomForest's max_features: a name, a count, a fraction or None):
    `Value.text("sqrt")`, `Value.integer(3)`, `Value.number(0.5)`, `Value.boolean(True)`, `Value.none()`,
    `Value.numbers([0.0, 1.0])`."""

    var held: SchemaValue

    def __init__(out self, var held: SchemaValue):
        self.held = held^

    @staticmethod
    def none() -> Value:
        return Value(named_none())

    @staticmethod
    def boolean(value: Bool) -> Value:
        return Value(named_bool(value))

    @staticmethod
    def integer(value: Int) -> Value:
        return Value(named_int(value))

    @staticmethod
    def number(value: Float64) -> Value:
        return Value(named_float(value))

    @staticmethod
    def text(value: String) -> Value:
        return Value(named_text(value))

    @staticmethod
    def numbers(values: List[Float64]) -> Value:
        """A list of numbers (adapters4, genfix4 G4-3: Sequential.fit's devices=[0, 1], NUMBERS as Python's list)."""
        return Value(named_numbers(values))

    @staticmethod
    def integers(values: List[Int64]) raises -> Value:
        """Lane forms-b (the named-value array parameter: MultiLabelBinarizer's classes): exact integers (INTEGERS),
        read back as given."""
        return Value(named_integers(values, 0))

    @staticmethod
    def bools(values: List[Bool]) raises -> Value:
        """Lane wiring-rows: a boolean mask (INTEGERS of 0 / 1 marked as a boolean array's), as Python's NumPy bool
        array: TotalCountNormalizer's columns reads a mask."""
        return Value(named_bools(values))

    @staticmethod
    def texts(values: List[String]) raises -> Value:
        """Lane forms-b (the named-value array parameter): a list of texts (TEXTS), read back as given."""
        return Value(named_texts(values))

    @staticmethod
    def array(values: List[Float64], cols: Int) -> Value:
        """Lane forms-b (the named-value array parameter, or any array a union takes): numbers row-major, `cols` 0 a
        vector (ARRAY)."""
        return Value(named_array(values, cols))

    def named(self) -> SchemaValue:
        return self.held.copy()


def lend_f32(mut pins: List[ArcPointer[List[Float32]]], var values: List[Float32], cols: Int) raises -> SchemaValue:
    """Lane forms-b (ABI 15, PW-4: the NN blocks' in-place float32 state, Mamba / Transformer h and conv_window): THE
    LENT FLOAT32 VALUE of a construction. The caller's List moves into a pin (`pins`, an ArcPointer the Member keeps for
    the state's life and shares with its clones: the header's LENT rule), and the core gets a VIEW of its elements
    (core/member_lent.mojo `lent_view_f32`): no copy, the state writes them in place; read them back through the state's
    attributes. Lane adapters-thin (row 9): EVERY such value is lent, whatever its size (the core alone decides view or
    copy: capi/mojolearn_core.h "THE CORE ALONE DECIDES VIEW OR COPY"; the size test against LENT_MIN_ELEMENTS is
    gone). Moving a List moves its pointer, never its elements, so the view stays valid when the pin moves."""
    if cols < 0 or (cols > 0 and len(values) % cols != 0):
        raise mojo_api_error("a float32 value of " + String(len(values)) + " elements in " + String(cols) + " columns")
    var held = ArcPointer[List[Float32]](values^)
    var address = Int(held[].unsafe_ptr())
    var count = len(held[])
    pins.append(held^)  # (the address and count read first: the pin moves into the list)
    return lent_view_f32(address, count, cols)


struct _ParkedPins(Defaultable, Movable):
    """THE LENT BUFFERS OF A STATE WHOSE FREE THE CORE DEFERRED (lane thin5-g3, D2 (d)). A state another state holds
    (a decode session's block, a conformal class's caller estimator, a C53 "keep" param's state) outlives its `Member`:
    `member_state_free` only marks it free-pending and the LAST HOLDER's free frees it (core/member_state_table.mojo
    `member_state_defer_free`, `_let_go`). Until then the state still reads the buffers lent to it (the header's LENT
    rule: "until the state is freed"), so its `Member`'s pins are parked here under its handle and dropped once the
    table no longer holds the handle live or free-pending (`member_state_find_held` refuses it)."""

    var handles: List[Int]
    var pins: List[List[ArcPointer[List[Float32]]]]

    def __init__(out self):
        self.handles = List[Int]()
        self.pins = List[List[ArcPointer[List[Float32]]]]()


comptime _PARKED = SharedSlot[_ParkedPins, "MojolearnMojoApiParkedPinsV1", 1]


def _parked_sweep(var handle: Int, var pins: List[ArcPointer[List[Float32]]]):
    """Park `pins` under `handle` (none when `pins` is empty) and drop the parked pins of every handle whose deferred
    free has run since. Once per `Member` destruction: one slot fetch and one length test when nothing is parked; a
    parked handle pays one `member_state_find_held` (the table's lock when the state is not live). Never raises (a
    destructor's helper): a failure keeps the pins parked, never drops them early."""
    try:
        var parked = _PARKED.get_or_create_ptr()
        if len(pins) > 0:
            parked[].handles.append(handle)
            parked[].pins.append(pins^)
        var k = 0
        while k < len(parked[].handles):  # small-loop(the parked states: those still held by another state, a few)
            var gone = False
            try:
                _ = member_state_find_held(parked[].handles[k])
            except:
                gone = True  # released by its last holder's free: its lent buffers are free to go
            if gone:
                _ = parked[].handles.pop(k)
                _ = parked[].pins.pop(k)  # the ArcPointers dropped here (a clone sharing them keeps its own)
            else:
                k += 1
    except:
        pass


struct Member(Movable):
    """One member state of a routed family, owned by this value (module note), with its record
    (core/member_schema_state.mojo: its capability mask and class name, and for a state made BY NAME its schema
    estimator index and named values, so its fit runs the schema's fit stages, the C path's timing, and its
    attributes are read by name; the labels of a fit on numeric labels and its fitted shape). The record is this
    value's own, read in place by every call (lane CAPI-STATE: the process-wide stores it was looked up in are
    gone)."""

    # lane thin4-g3 (D2; thin3-core FOR THE LANGUAGE LANES "MOJO API"): this value's state is a STATE-TABLE state, as
    # every C caller's (core/member_state_table.mojo): `handle` its table handle, `entry` its entry, resolved ONCE at
    # construction (the table's chunks never move and an entry stays at its slot until `member_state_free`, so the
    # pointer is valid for this value's life; a set_params or a waiting replacement swaps the entry's plan, state word
    # and record IN PLACE). Every call reads `entry[].plan` / `entry[].state` / `entry[].record`: no lookup per call
    # (the C root pays one `member_state_at` per call). (Deleted: the `plan`, `state` and `record` fields this value
    # held itself, and `registered`, the table entry minted beside them for an ESTIMATOR value.)
    var handle: Int
    var entry: MemberStatePtr
    # (adapters3, NOT_IN_CORE rows 5, 7: `classes_text`, the classes_ read after a fit on TEXT labels and the index map
    # of predict_text, is deleted: the core answers the labels themselves in a RESULT field)
    # lane adapt2 (nn2b2 W1, offer.held_arrays): the arrays the construction keeps (an optimizer's params: the caller's
    # float32 buffers, viewed; the core writes them in place at every step), passed as every "held" array of a later
    # call (`construct_block`, `held`)
    var held: List[MemberMatrix]
    # lane forms-b (ABI 15, PW-4): the float32 buffers lent to this state (`lend_f32`: an NN block's in-place state),
    # alive as long as this Member and every clone sharing them (the header's LENT rule); empty for every other state
    var pins: List[ArcPointer[List[Float32]]]

    def __init__(out self, estimator: String, var keys: List[String], var values: List[SchemaValue]) raises:
        """A state of the schema estimator `estimator` (its Python class name) from named values: the construct
        stage refuses here (an unknown or repeated name, the constructor's checks), the later stages at `fit`."""
        # the Mojo adapter has no C handshake: the core's once-per-process setup runs at its first construction, call
        # or verify (core/process_setup.mojo; one slot lookup after the first)
        process_setup()
        var index = schema_find(estimator)
        if index < 0:
            raise mojo_api_error("no estimator named '" + estimator + "' in the core schema")
        # the C root's refusal of a c_pending estimator or an unrouted family, before anything else (capi `_new_named`)
        var first = member_host_named_refusal(schema_estimator_ref(index)[])
        if first.byte_length() > 0:
            raise Error(first)
        # lane thin4-g3 (D2): THE C ROOT'S CONSTRUCTION BY NAME, its one body (core/member_state_ops.mojo
        # `member_state_new_named`, capi `_new_named` after its argument decoding): the late-bound entries published,
        # torch's param groups lifted into owned states, the core's one construction dispatch (a META by its
        # admission), the one mint, SCVI.load's settings and device, from_nmtran's / from_config's records, a PARALLEL
        # holder's attach, a specification's fit-stage values, the lent-specification mark, a conformal class's /
        # explainer's held estimators, a CAUSAL state's own nested copies, the "keep" params held, a construction's
        # warnings. (Deleted: this file's partial copy of those steps: late publish, `member_host_named_state`, the spec
        # check and its free.)
        self.handle = member_state_new_named(index, keys, values)
        self.entry = member_state_find(self.handle)  # once (the state's OWN family: HostForest mints another class's)
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()

    def __init__(out self, family: Int, params: List[Float64]) raises:
        """MEMBER_OP_NEW of `family` on this binary's column with the NEW words `params` (the family's documented
        order; core/member_host_surface.mojo `member_host_defaults` gives the library's defaults)."""
        process_setup()  # the core's once-per-process setup (see the named constructor)
        # lane thin5-g3 (D2 (e)): THE C ROOT'S RAW CONSTRUCTION, its one body (core/member_state_ops.mojo
        # `member_state_new`, which mojolearn_member_new calls): the late-bound entries published, the route of the
        # kind NEW word 0 names resolved once and kept in the entry's plan, MEMBER_OP_NEW, the record read once, the
        # mint (a refused mint frees the NEW state first). (Deleted: this file's copy of those steps.)
        var address = Int(params.unsafe_ptr()) if len(params) > 0 else 0
        self.handle = member_state_new(family, address, len(params), MEMBER_ROUTE_DEVICE_DEFAULT)
        _ = len(params)  # read through `address` by the NEW call above (AGENTS.md part 6)
        self.entry = member_state_find(self.handle)
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()

    def __init__(out self, var made: MemberNamed) raises:
        """A state the core made and handed over (a clone, a loaded model file, a handle-valued attribute's
        estimator): minted into the state table (core/member_state_ops.mojo `member_state_mint_made`, the C root's
        `_mint`: a refused mint frees the state) and owned by this value from here (freed once by `__del__`)."""
        process_setup()  # the core's once-per-process setup (see the named constructor)
        self.handle = member_state_mint_made(made^)
        self.entry = member_state_find(self.handle)
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()

    def __init__(out self, *, minted: Int) raises:
        """A table state the core already minted (`member_state_clone`'s handle), owned by this value from here
        (freed once by `__del__`). Its entry resolved once."""
        self.handle = minted
        self.entry = member_state_find(minted)
        self.held = List[MemberMatrix]()
        self.pins = List[ArcPointer[List[Float32]]]()

    @staticmethod
    def load(bytes: List[UInt8]) raises -> Member:
        """ABI 10 (lane S1; the C API's mojolearn_model_load): a FITTED Member from a model file's bytes (the file the
        Python package's save writes, or `save` here), on this binary's column, of any class. Its class is
        `estimator()`."""
        return Member.load_as(bytes, String(""))

    @staticmethod
    def load_as(bytes: List[UInt8], expected: String) raises -> Member:
        """The C API's mojolearn_model_load_as, its one body (core/member_meta_archive.mojo `meta_model_load_as`: the
        file loaded, a META file included, then a state of another class than `expected` freed and refused in the
        core's words; "" any class). Lane thin6-g3 (decided item 1): the generated `load` of each class calls this;
        was `archive_model_load` and a class compare with its own refusal in every generated struct."""
        process_setup()  # before the load opens a device (the core's once-per-process setup; see the named constructor)
        var made = meta_model_load_as(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes), DEVICE_INSTALL,
                                      expected)
        _ = len(bytes)  # read by the load above: alive past it (AGENTS.md part 6)
        # (adapters3, rows 5, 7: a loaded fit on TEXT labels predicts its labels themselves through `predict_text`; no
        # classes_ read here)
        return Member(made^)

    @staticmethod
    def format(bytes: List[UInt8]) raises -> String:
        """The format tag of a model file's bytes ("mojolearn-kmeans-1", ...), without loading it."""
        var tag = archive_model_format(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes))
        _ = len(bytes)
        return tag^

    def clone(self) raises -> Member:
        """ABI 10 (decision (e); the C API's mojolearn_estimator_clone): scikit-learn's clone, a NEW UNFITTED Member
        with this state's parameters. Lane thin5-g3 (D2 (e)): the C root's one body (core/member_state_ops.mojo
        `member_state_clone`): a causal / parallel / conformal / explainer class made by name again (holding the
        caller's estimators as the original does), every other state, META ones included, through the settings
        hand-over; a state not made by name refused in the core's words. (Deleted: the local named check and the
        `member_host_clone` copy, which refused a META and missed the four by-name classes.)"""
        var family = self.entry[].plan.family
        var made = Member(minted=member_state_clone(self.entry, family))
        # lane forms-b (the LENT rule): a clone borrows the same lent memory, so it shares this state's pins
        made.pins = self.pins.copy()
        return made^

    def __del__(deinit self):
        # lane thin4-g3 (D2): THE ONE FREE of a table state, the C library's mojolearn_member_free
        # (core/member_state_ops.mojo `member_state_free`): a state another state holds waits for its last holder, a
        # waiting replacement goes with it, the member FREE, a META's plan store entry, the states it held and kept,
        # the record, a parallel driver's device copies. (Deleted: this file's copy: the pending drop, the
        # registration's release, the FREE and the META release.) Lane thin5-g3 (D2 (d)): `pins` (the lent buffers)
        # go with the STATE, not with this value: a state another state holds (its free deferred) parks them until its
        # last holder's free has run (`_ParkedPins`); every other state's pins go after this body, after the FREE.
        var parked = List[ArcPointer[List[Float32]]]()
        if self.handle != 0:
            # (read before the free, as member_state_free reads it: a holder means the free is deferred)
            var held = self.entry[].holders > 0
            try:
                member_state_free(self.entry[].family, self.handle)
            except:
                pass  # a destructor cannot raise; the table's generation check refuses any later use
            if held:
                swap(parked, self.pins)
        _parked_sweep(self.handle, parked^)

    def estimator_value(self) raises -> SchemaValue:
        """This state as an ESTIMATOR value (adapters5, core-asks CA-3: GradScaler.step's `optimizer`), resolved as the
        C library resolves a caller's handle (core/member_host_params.mojo `member_host_estimator_value`): this value's
        own table handle, so a holder sees its later set_params and fits. (Lane thin4-g3: the registration, a second
        table entry minted beside the state with a copy of its record and re-pointed after each set_params, is
        deleted, with `_refresh_registration`.)"""
        return member_host_estimator_value(self.handle)

    # (Deleted, lane thin5-g3, D2 (e): `_take_pending`, the waiting replacement taken before a RESULT fit:
    # core/member_state_ops.mojo `member_state_fit_result` takes it itself now, as `member_state_fit` does.)

    def family(self) -> Int:
        return self.entry[].plan.family

    def estimator(self) -> String:
        """The public class name of this state's kind (the name the refusal texts use): its schema estimator for a
        state made by name, else the capability mask's rule (kept in the record at construction)."""
        return self.entry[].record.name.copy()

    def notices(self) raises -> Notices:
        """lane forms-c (item 2): the warnings this state holds, in Python's order (the sources the C library's
        mojolearn_estimator_notice reads): the last call's or a model load's warnings when the state holds any (a loaded
        model file's DeprecationWarning, held until its first call or fit: read it once after `load`), else the fitted
        family's own fit notices (core/member_notice_text.mojo `member_notices_render`). Mojo has no warnings module:
        the caller reads them (`notice_category_name` gives each one's Python class). A search's own warnings are the C
        library's entry's (WIRING: one core body for this choice). Rendered per read (a handful)."""
        var out = Notices()
        var n = len(self.entry[].record.call_notice_texts)
        if n > 0:
            for k in range(n):  # small-loop(the state's held warnings: a few)
                out.texts.append(self.entry[].record.call_notice_texts[k].copy())
                out.categories.append(self.entry[].record.call_notice_categories[k])
            return out^
        if (self.entry[].record.mask & MEMBER_CAN_NOTICES) == 0:
            return out^  # (a family that keeps no notices: no plan copy, no member call)
        # the kept plan's member carries no capability mask; the record's is given to a copy (as the C entry does)
        var plan = self.entry[].plan.copy()
        plan.member.capabilities = self.entry[].record.mask
        var found = member_notices_render_named(plan, self.entry[].state, self.entry[].record)
        for k in range(found.count()):  # small-loop(the fit's notices: a few)
            out.texts.append(found.texts[k].copy())
            out.categories.append(found.categories[k])
        return out^

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """Admit and fit on host views (y, weights: `MemberMatrix()` when not given; classes 0 unless a
        classifier: its class count with int32 codes, or MEMBER_CLASSES_LABELS with numeric labels the core
        encodes). A y whose dtype word carries MEMBER_Y_MATRIX (core/member_present.mojo) is a matrix even of one
        column: a fit whose y is a vector ravels it and leaves the DataConversionWarning in `notices`, as the C fit."""
        self.fit(x, y, weights, classes, List[String](), List[SchemaValue]())

    def fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
            fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """`fit` with the fit method's keywords by name (lane CORE-ADMIT: RandomForest's feature_importances),
        checked by the schema at their stages (a state made by name)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        self._fit(call, fit_keys, fit_values)

    def fit_arrays(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                   fit_keys: List[String], fit_values: List[SchemaValue], array_keys: List[String],
                   arrays: List[MemberMatrix]) raises:
        """Lane wire-gen2 (lack-a2 W10; contract A3.1 (b)): `fit` with the fit's keyword ARRAYS (GradientBoosting's
        eval_set items under the repeated key "eval_set", group_id, pairs, pairs_weight): `array_keys[k]` names
        `arrays[k]`, a rows x cols view borrowed for the call; the core's one reading (core/member_fit_arrays.mojo
        `member_fit_arrays`, the C library's) puts them in the call before the fit."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        var held = FitArraysHeld()
        member_fit_arrays(self.entry[].record, array_keys, arrays, call, held)
        self._fit(call, fit_keys, fit_values)
        _ = len(held.eval_x)  # (read by the member through the call's views: alive past the fit, AGENTS.md part 6)

    def _fit(mut self, mut call: MemberCall, fit_keys: List[String], fit_values: List[SchemaValue]) raises:
        """THE FIT OF A TABLE STATE, the C library's one body (core/member_state_ops.mojo `member_state_fit`, which
        mojolearn_member_fit and mojolearn_member_call_named's fits call): a waiting set_params takes the state's
        place, y's rank and role routed (MEMBER_CLASSES_GIVEN), a MultiOutput meta-estimator's 1-D y refused in
        scikit-learn's words, the column-vector y raveled, THE META FIT-TIME ADMISSION (a search, Stacking, Calibrated,
        MultiOutputClassifier's labels), the fit (a state made by name runs its schema fit stages), a refused manifold /
        neighbors / PLS fit reworded, what the fit changed kept in the entry's record on both paths, the
        DataConversionWarning, a density's size-1 DeprecationWarning and Prophet's ComplexWarning. Lane thin4-g3 (D2):
        was a partial copy of those steps here, without the 1-D y refusal, the META admission, the rewording and the
        size-1 / complex warnings."""
        if not self.entry[].record.named() and len(fit_keys) > 0:
            raise mojo_api_error("fit keywords need a state made by name")
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c: THE TABLE X (one bit test otherwise)
        member_state_fit(self.entry, call, MEMBER_OP_FIT, call.x.rows, call.x.cols, fit_keys, fit_values)
        _ = len(tables)  # (read through call.x during the fit: alive past it, AGENTS.md part 6)

    def fit_text(mut self, x: MemberMatrix, y: List[String], weights: MemberMatrix, fit_keys: List[String],
                 fit_values: List[SchemaValue]) raises:
        """`fit` on TEXT labels (ABI 9 amended, THE LABELS RULE): `y` packed once (`text_labels`) and handed AS GIVEN
        (adapters3, row 4: MEMBER_CLASSES_GIVEN, the core routes it by the fit method's schema: a classifier's labels
        encoded, Python's str encoder, sorted by code point). (Deleted: the classes_ read into `classes_text`.)"""
        var packed = text_labels(y)
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = text_matrix(packed, len(y))
        call.weights = weights
        call.classes = MEMBER_CLASSES_GIVEN
        self._fit(call, fit_keys, fit_values)
        _ = len(packed)  # read through call.y above: alive past the fit (AGENTS.md part 6)

    def predict_text(mut self, operation: Int, x: MemberMatrix) raises -> List[String]:
        """PREDICT (or a label transformer's inverse_transform) of a fit on TEXT labels: the labels themselves, as the
        core presents the output (adapters3, rows 5, 7: `member_present_output`'s call form RESULT; the core writes
        them into a TEXT field of the call's RESULT, `member_host_call`). No index map here."""
        var form = member_present_output(self.entry[].plan, self.entry[].record, self.entry[].state, operation, -1,
                                         False, x.steps, x.rows, x.cols, 0, -1)
        if form[7] != PRESENT_CALL_RESULT:
            raise mojo_api_error("predict_text answers the labels of a fit on text labels (fit with a List[String] y); "
                + "this output is numeric: read it with apply")
        var answer = self.call_named(operation, -1, x, MemberMatrix(), MemberMatrix(), List[String](),
                                     List[SchemaValue](), MemberMatrix(), MemberMatrix())
        for k in range(len(answer.fields)):  # small-loop(the result's fields: one)
            if answer.fields[k].dtype == RESULT_DTYPE_TEXT:
                return text_values(answer.fields[k].data)
        raise mojo_api_error("the core answered no labels field for this call")

    def _route_y(self, mut call: MemberCall, operation: Int) raises:
        """adapters3 (NOT_IN_CORE row 4, the in-process form of the C library's rule): a y handed AS GIVEN
        (MEMBER_CLASSES_GIVEN) becomes the classes word the fit path reads, by the fit method's schema inputs
        (core/member_present.mojo `member_present_y_role`: labels encoded by the core, targets cast, a y taken as given
        kept, the codes-only refusal in its words). Any other word is left as given. Once per fit; one compare when
        not given."""
        if call.classes != MEMBER_CLASSES_GIVEN:
            return
        # lane care-spine: the C path's one body (core/member_state_ops.mojo `member_state_route_y`: bit tests on the
        # fit inputs the record read at construction); this copy paid a schema lookup and a method scan per fit and
        # per partial step
        call.classes = member_state_route_y(self.entry[].record, self.entry[].plan.family, operation, call.fit_output,
                                            call.y.supplied())

    def score_text(mut self, operation: Int, x: MemberMatrix, y: List[String], weights: MemberMatrix) raises -> Float64:
        """SCORE of a fit on TEXT labels with its y as TEXT (packed once; a label the fit did not see is a miss)."""
        var packed = text_labels(y)
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = text_matrix(packed, len(y))
        call.weights = weights
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        member_host_apply(self.entry[].plan, self.entry[].record, operation, call)
        _ = len(packed)  # read through call.y above
        _ = len(tables)
        return call.value

    def fit_output(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                   operation: Int, dst: MemberMatrix) raises:
        """`fit` that also writes `operation`'s output for the training rows into `dst` (fit_predict,
        fit_transform) in the same call."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        call.fit_output = operation
        call.dst = dst
        self._fit(call, List[String](), List[SchemaValue]())

    def apply(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix) raises -> Float64:
        """Admit and run PREDICT, PREDICT_PROBA, DECISION, TRANSFORM, INVERSE_TRANSFORM, PREDICT_STD or
        SCORE_SAMPLES from `x` into `dst`; returns `call.value` (0 for these)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.dst = dst
        # lane adapters-thin (K2): a dst call of a list-form fit of several outputs refused in the core's words, as the
        # C entry does (one compare for every other operation)
        member_host_list_refuse(self.entry[].plan, self.entry[].record, self.entry[].state, operation, -1)
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        member_host_apply(self.entry[].plan, self.entry[].record, operation, call)
        _ = len(tables)
        return call.value

    def call(mut self, operation: Int, x: MemberMatrix, dst: MemberMatrix, query: Int) raises -> Float64:
        """`apply` of a method with a QUERY word (ABI 8, spec C24: predict_log_proba, kneighbors, sample, ...: the
        base operation with MEMBER_FAMILY_QUERY and `call.block` = query; the schema method's `query`, -1 none)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.dst = dst
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        # (lane adapters-thin, K2)
        member_host_list_refuse(self.entry[].plan, self.entry[].record, self.entry[].state, operation, query)
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        member_host_apply(self.entry[].plan, self.entry[].record, operation, call)
        _ = len(tables)
        return call.value

    def update(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int) raises:
        """Admit and run a training operation over the fitted state that returns nothing (PARTIAL_FIT: the C path's
        partial fit, core/member_state_ops.mojo `member_state_fit`: the casts, admission, weights and a named state's
        fit stages of a fit, then one more batch)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        if operation == MEMBER_OP_PARTIAL_FIT:
            # lane thin4-g3 (D2): the C library's one body of a partial step (core/member_state_ops.mojo
            # `member_state_fit` with MEMBER_OP_PARTIAL_FIT: a waiting set_params refused in the core's words, y's rank
            # and role, the column-vector y, the step, what it changed kept, the size-1 / complex warnings). Was a
            # partial copy of those steps here.
            member_state_fit(self.entry, call, MEMBER_OP_PARTIAL_FIT, call.x.rows, call.x.cols, List[String](),
                             List[SchemaValue]())
        else:
            if call.classes == MEMBER_CLASSES_GIVEN:
                call.classes = 0  # (adapters3: a non-fit call reads y as the core's door reads it; no role word)
            member_host_apply(self.entry[].plan, self.entry[].record, operation, call)
        _ = len(tables)

    def score(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix) raises -> Float64:
        """Admit and run SCORE: x (and y: `MemberMatrix()` when the estimator scores X alone) -> the value."""
        return self.score(operation, x, y, MemberMatrix())

    def score(mut self, operation: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix) raises -> Float64:
        """`score` with sample_weight (`MemberMatrix()`: none): the weighted accuracy or R^2 the estimator's score
        computes."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        member_host_apply(self.entry[].plan, self.entry[].record, operation, call)
        _ = len(tables)
        return call.value

    def attribute(self, name: String) raises -> List[UInt8]:
        """Fitted attribute `name` of a state made by name, as dense row-major bytes (the core says where it is
        stored: core/member_schema_run.mojo); the typed accessors below read them."""
        if not self.entry[].record.named():
            raise mojo_api_error("attribute " + name + ": this state was not made by name (no schema estimator)")
        ref e = schema_estimator_ref(self.entry[].record.index)[]  # read in place (lane LOOP-SPINE: was built per read)
        var which = schema_attribute_find(e, name)
        if which < 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "'")
        # never `read` (AGENTS.md part 6)
        var attr = schema_attribute_read(self.entry[].plan, self.entry[].record, self.entry[].state, e, which)
        var bytes = List[UInt8](length=attr.bytes(), fill=0)
        if len(bytes) > 0:
            schema_attribute_copy(attr, Int(bytes.unsafe_ptr()), len(bytes))
        return bytes^

    def attribute_f32(self, name: String) raises -> List[Float32]:
        var bytes = self.attribute(name)
        var out = List[Float32](length=len(bytes) // 4, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=bytes.unsafe_ptr().bitcast[Float32](), count=len(out))
        _ = len(bytes)
        return out^

    def attribute_f64(self, name: String) raises -> List[Float64]:
        var bytes = self.attribute(name)
        var out = List[Float64](length=len(bytes) // 8, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=bytes.unsafe_ptr().bitcast[Float64](), count=len(out))
        _ = len(bytes)
        return out^

    def attribute_as_f64(self, name: String) raises -> List[Float64]:
        """Attribute `name` as float64 values whatever its stored dtype (core/member_convert.mojo: the classes_ of a
        fit on numeric labels, float64 or int64 as the labels were; lane CORE-ADMIT)."""
        if not self.entry[].record.named():
            raise mojo_api_error("attribute " + name + ": this state was not made by name (no schema estimator)")
        ref e = schema_estimator_ref(self.entry[].record.index)[]  # read in place (lane LOOP-SPINE: was built per read)
        var which = schema_attribute_find(e, name)
        if which < 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "'")
        # never `read` (AGENTS.md part 6)
        var attr = schema_attribute_read(self.entry[].plan, self.entry[].record, self.entry[].state, e, which)
        var out = List[Float64](length=attr.rows * attr.cols, fill=0.0)
        if len(out) > 0:
            schema_attribute_copy(attr, Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
        return out^

    def attribute_int(self, name: String) raises -> Int:
        """A scalar int64 attribute (n_features_in_, n_classes_)."""
        var bytes = self.attribute(name)
        if len(bytes) != 8:
            raise mojo_api_error("attribute " + name + " is not one int64")
        var value = Int(bytes.unsafe_ptr().bitcast[Int64]()[])
        _ = len(bytes)
        return value

    def attribute_float(self, name: String) raises -> Float64:
        """A scalar float64 attribute (intercept_)."""
        var values = self.attribute_f64(name)
        if len(values) != 1:
            raise mojo_api_error("attribute " + name + " is not one float64")
        return values[0]

    def outputs(self, operation: Int, query: Int, rows: Int, features: Int, targets: Int) raises -> List[Int]:
        """[rows, columns, dtype] of the dst of (`operation`, `query`: -1 none) for a coming call of `rows` x
        `features` X and `targets` y columns: THE TWO-CALL PROTOCOL (ask, allocate, call; ABI 9 amended,
        core/member_host_door.mojo `member_host_outputs_sized`, the C API's mojolearn_member_outputs). A query method
        is sized by its schema rule (predict_log_proba as predict_proba; a query whose size the inputs do not give is
        refused in words, never answered with its base operation's width). Asked of an UNFITTED state with a fit's
        fit_output operation it sizes a fit output (KMeans' fit_transform: n_clusters from its constructor words), or
        the member refuses in its words. The labels' dtype for a classifier fitted on numeric labels; int32 (the class
        index) on text labels. A ZERO-WIDTH output (scikit-learn's (n, 0): core/member_abi.mojo
        MEMBER_COLS_ZERO_WIDTH) is answered as rows x 0: an empty List the call writes nothing into (parity-api)."""
        var sized = member_host_outputs_sized(self.entry[].plan, self.entry[].record, self.entry[].state, operation,
                                              query, rows, features, targets)
        if sized[1] == MEMBER_COLS_ZERO_WIDTH:
            sized[1] = 0  # one compare per sizing call
        return sized^

    def export(self, block: Int) raises -> MemberMatrix:
        """The fitted block `block` as a view of the state's own words (no copy; module note)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.block = block
        _ = member_call(self.entry[].plan.member, MEMBER_OP_EXPORT, call)
        return call.dst

    def export_f32(self, block: Int) raises -> List[Float32]:
        """A copy of a float32 block, row-major."""
        var view = self.export(block)
        _require_dense(view, MEMBER_F32, block)
        var out = List[Float32](length=view.rows * view.cols, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(),
                          src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data), count=len(out))
        return out^

    def export_f64(self, block: Int) raises -> List[Float64]:
        """A copy of a float64 block (SCALARS), row-major."""
        var view = self.export(block)
        _require_dense(view, MEMBER_F64, block)
        var out = List[Float64](length=view.rows * view.cols, fill=0.0)
        if len(out) > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(),
                          src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data), count=len(out))
        return out^

    def shape(self) raises -> List[Int]:
        """[features, outputs, classes] of the fitted state."""
        return member_host_shape(self.entry[].plan, self.entry[].state, self.entry[].record.mask,
                                 self.entry[].record.fitted_shape)

    def digest(self) raises -> String:
        """The fitted digest: 64 lowercase hex digits over the fitted attributes that decide the answers and the
        settings (core/member_digest.mojo; the C API's mojolearn_member_digest), or refused in words. The same fit
        gives the same digest on every column."""
        return member_digest_hex(self.entry[].plan, self.entry[].record, self.entry[].state)

    def training_digest(self) raises -> String:
        """The training digest: 64 lowercase hex digits over the fitted state's training records
        (core/member_digest.mojo `member_training_digest_hex`; the C API's mojolearn_member_training_digest)."""
        return member_training_digest_hex(self.entry[].plan, self.entry[].record, self.entry[].state)

    def used(self) -> List[Int]:
        """[device, vendor, mode] this state runs on (core/member_used.mojo; the C API's mojolearn_member_used):
        Python's numeric_mode_used() is mode 1 'identical' / 0 'fast', vendor_used() 0 cpu / 1 metal / 2 cuda / 3 hip."""
        var words = member_used(self.entry[].plan.route)
        var out: List[Int] = [words.device, words.vendor, words.mode]
        return out^

    def save(self) raises -> List[UInt8]:
        """The model file's bytes of this fitted state made by name (core/archive_member_entry.mojo
        `archive_model_save`: the file the Python package's save writes; the C API's mojolearn_model_save)."""
        return archive_model_save(self.entry[].plan, self.entry[].record, self.entry[].state)

    def state_save(self) raises -> List[UInt8]:
        """ABI 14 (lane wire5-gen; core-state row 15): THE STATE BLOB of this state made by name, fitted or not
        (core/member_meta_archive.mojo `meta_state_bytes`; the C API's mojolearn_state_save): the one saved-state form
        of every language. `Member.state_load` makes it again."""
        return meta_state_bytes(self.entry[].plan, self.entry[].record, self.entry[].state, MOJO_API_STATE_ABI)

    @staticmethod
    def state_load(bytes: List[UInt8], expected: String) raises -> Member:
        """ABI 14 (core-state row 15): the Member a state blob holds (`meta_state_load`; the C API's
        mojolearn_state_load): `expected` the class restored into ("" any); another class or another library build
        refused in the core's words."""
        var made = meta_state_load(Int(bytes.unsafe_ptr()) if len(bytes) > 0 else 0, len(bytes),
                                   ARCHIVE_DEVICE_DEFAULT, expected, MOJO_API_STATE_ABI)
        _ = len(bytes)  # read by the load above: alive past it (AGENTS.md part 6)
        return Member(made^)

    # ---- ABI 10 (lane A3-R): the C API's new entries, on the same core functions

    def fit_outputs(self, operation: Int, rows: Int, features: Int, targets: Int) raises -> List[Int]:
        """[rows, columns, dtype] of a FIT OUTPUT (fit_transform / fit_predict: `operation` the fit's fit_output) for
        a coming fit of `rows` x `features` X and `targets` y columns, from the constructor settings and THIS input,
        fitted or not (decision (e), the C API's MOJOLEARN_SIZE_FIT_OUTPUT; core/member_host_door.mojo
        `member_host_fit_outputs_sized`): a refit on wider X is never sized by the last fit."""
        return member_host_fit_outputs_sized(self.entry[].plan, self.entry[].record, self.entry[].state, operation,
                                             rows, features, targets)

    def attribute_shape(self, name: String) raises -> List[Int]:
        """[rank, extent0, extent1, ...] of attribute `name` of this fitted state (decision (f); the C API's
        mojolearn_estimator_attribute_shape, and since ABI 15 mojolearn_estimator_attribute_shape_n: every extent of a
        rank up to 8, Conv2d weight_'s four): the state's own rank for an attribute a setting shapes (GaussianMixture's
        covariances_ by covariance_type); a rank-3 one is rows x n_features_in_ x (cols / n_features_in_) of the
        row-major words `attribute` copies."""
        ref e = self._schema(name)[]
        return schema_attribute_shape(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                      schema_attribute_find(e, name))

    def attribute_items(self, name: String) raises -> Int:
        """The item count of LIST attribute `name` (MLPClassifier's coefs_; the C API's
        mojolearn_estimator_attribute_items), -1 for an attribute that is not a list."""
        ref e = self._schema(name)[]
        return schema_attribute_items(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                      schema_attribute_find(e, name))

    def attribute_item_f64(self, name: String, item: Int) raises -> List[Float64]:
        """Item `item` of LIST attribute `name` as float64 values, row-major (the C API's
        mojolearn_estimator_attribute_item with dst_dtype float64: one conversion by the core)."""
        ref e = self._schema(name)[]
        var attr = schema_attribute_item(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                         schema_attribute_find(e, name), item)
        var out = List[Float64](length=attr.rows * attr.cols, fill=0.0)
        if len(out) > 0:
            schema_attribute_copy(attr, Int(out.unsafe_ptr()), len(out) * 8, MEMBER_F64)
        return out^

    def attribute_item_bytes(self, name: String, item: Int) raises -> List[UInt8]:
        """Lane wire-gen2 (lm1 G5): item `item` of LIST attribute `name` as its stored bytes (a list of byte strings the
        core splits by its lengths block: TrainedBpeVocabulary.tokens). One copy of the item."""
        ref e = self._schema(name)[]
        var attr = schema_attribute_item(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                         schema_attribute_find(e, name), item)
        var out = List[UInt8](length=attr.bytes(), fill=0)
        if len(out) > 0:
            schema_attribute_copy(attr, Int(out.unsafe_ptr()), len(out))
        return out^

    def attribute_text(self, name: String) raises -> String:
        """Lane wire-gen2 (lm1 G2): a U8 attribute holding UTF-8 text (or a JSON document, returned as its text), the
        core's trailing NUL left out. One copy."""
        var raw = self.attribute(name)
        var n = len(raw)
        while n > 0 and raw[n - 1] == 0:  # small-loop(the trailing end marks, once per read)
            n -= 1
        var text = String(StringSlice(unsafe_from_utf8=Span(raw)[:n]))
        _ = len(raw)
        return text^

    def attribute_state(self, name: String, item: Int) raises -> Member:
        """A HANDLE-VALUED attribute (decision (d); the C API's mojolearn_estimator_result: best_estimator_, a GP's
        kernel_, a meta-estimator's estimators_): item `item` of a list attribute (-1: the attribute itself) as a NEW
        fitted Member this caller owns (core/member_host_door.mojo `member_host_attribute_state`). Its class is
        `estimator()`. Refused in words for an attribute that is not handle-valued."""
        ref e = self._schema(name)[]
        var which = schema_attribute_find(e, name)
        if e.attributes[which].source != SCHEMA_ATTR_STATE:
            raise Error("ValueError: mojolearn Mojo API: " + e.name + "." + name + " is not a handle-valued attribute: "
                + "read it with attribute()")
        return Member(member_host_attribute_state(self.entry[].plan, self.entry[].record, self.entry[].state, e, which,
                                                  item))

    def get_param(self, key: String) raises -> SchemaValue:
        """scikit-learn's get_params()[key] of a state made by name (the C API's mojolearn_estimator_get_param /
        _get_param_items): the value it was made with (its INTEGERS' `exact`, its TEXTS' `texts` as given), else the
        parameter's default; an unknown key refused with Python's KeyError words. ABI 11 (decision (r)): the core's
        one body, core/member_host_params.mojo `member_host_param_value` (this file's copy is gone)."""
        return member_host_param_value(self.entry[].record, key)

    def set_params(mut self, keys: List[String], values: List[SchemaValue]) raises:
        """ABI 11 (decision (r); the C API's mojolearn_estimator_set_params): scikit-learn's set_params of a state made
        by name, the core's one body (core/member_host_params.mojo `member_host_set_params`): the values replace or join
        the state's own, the state is made again from them, a fitted state keeps its fit (carried) or is refused in
        words and left as it was; this Member keeps owning the (new) state."""
        # (the fit carried, labels included; the entry's plan, state word and record handed over in place, so this
        # value's handle and its holders stay: the C API's mojolearn_estimator_set_params steps)
        member_host_set_params(self.entry[].plan, self.entry[].state, self.entry[].record, keys, values)
        # lane thin4-g3 (D2): a conformal class / explainer holds the caller's estimators its new values name, as the C
        # entry (two compares for every other family). (Deleted: the registration's refresh.)
        member_state_hold_callers(self.entry)

    @staticmethod
    def model_format(estimator: String) raises -> String:
        """ABI 11 (the C API's mojolearn_estimator_model_format): the model file format class `estimator` saves ("" when
        it has none: save its blocks instead); core/archive_member_entry.mojo `archive_class_format`."""
        if schema_find(estimator) < 0:
            raise mojo_api_error("no estimator named '" + estimator + "' in the core schema")
        return archive_class_format(estimator)

    def call_result(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                    keys: List[String], values: List[SchemaValue]) raises -> NamedOutputs:
        """ABI 11 (decision (m); the C API's mojolearn_member_call_named with no output buffers and a RESULT): every
        output of the method (several, keyword-sized, X-less: kneighbors, sample, a forecaster's predict(h)) sized and
        allocated by the core and returned as the RESULT's fields (core/member_host_door.mojo
        `member_host_call_result`)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.flags = 0
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        var kept = List[ResultArray]()
        member_host_call_result(self.entry[].plan, self.entry[].record, operation, call, keys, values, kept)
        _ = len(tables)
        return NamedOutputs(call.value, kept^)

    def call_admit(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                   arrays: List[MemberMatrix], word_outputs: List[Bool], mut words: List[Int64]) raises -> NamedOutputs:
        """The admit call (`_admit`) whose outputs are words and RESULT fields (no "state" output, no named block)."""
        var made = List[Int]()
        return self._admit(operation, query, keys, values, arrays, List[String](), word_outputs, words, made)

    def call_admit_named(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                         arrays: List[MemberMatrix], array_keys: List[String], word_outputs: List[Bool],
                         mut words: List[Int64]) raises -> NamedOutputs:
        """Lane wire-gen2 (C54 `"named": true`): the admit call with the caller's NAMES for its array block
        (`array_keys[k]` names `arrays[k]`: a state_dict's names), passed as call.array_keys."""
        var made = List[Int]()
        return self._admit(operation, query, keys, values, arrays, array_keys, word_outputs, words, made)

    def call_admit_state(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                         arrays: List[MemberMatrix], class_name: String) raises -> Member:
        """Lane wire-gen2 (C55 "state"): an admit method whose output is a NEW state the member made (a decode state,
        a stream, a Program): adopted as a Member of schema class `class_name` (core/member_host_door.mojo
        `member_host_adopt`, the C library's one adoption) that this caller owns. Its member may read this state:
        keep this value alive while the new one is used (the C library holds it for you; Mojo values do not)."""
        var words = List[Int64]()
        var made = List[Int]()
        var flags = List[Bool]()
        _ = self._admit(operation, query, keys, values, arrays, List[String](), flags, words, made)
        if len(made) < 2 or made[0] == 0:
            raise mojo_api_error("the core answered no new state for " + class_name)
        var index = schema_find(class_name)
        if index < 0:
            raise mojo_api_error("no estimator named '" + class_name + "' in the core schema")
        var plan = self.entry[].plan.copy()
        return Member(member_host_adopt(index, plan^, made[0]))

    def _admit(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
               arrays: List[MemberMatrix], array_keys: List[String], word_outputs: List[Bool], mut words: List[Int64],
               mut made: List[Int]) raises -> NamedOutputs:
        """Lane wire-gen (C59; WIRE_WAVE1_CONTRACT.md A2-A3, ABI 13): an ADMIT method (a typed core admission:
        ops.Session, a block, a tokenizer). No X; the KEYWORDS by name (the core checks them in Python's order and
        words); the ARRAY BLOCK `arrays` in the declared order (a variadic list last; `MemberMatrix()` an absent
        optional one), each a rows x cols view (rank 2, or rank 1 when cols is 0), borrowed for the call;
        `word_outputs[k]` True for an output of one int64 word (a tensor id, an int), written into `words[k]` (dst k;
        every other output's dst is NULL); the RESULT's fields (tensors,
        data) and the call's value returned. A "state" output is the C library's (a new C handle): not this form.
        The words the core reads (the pointers, ranks, shapes, dtypes) live in this frame for the call."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.flags = 0
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        var n = len(arrays)
        var words_out = len(word_outputs)
        words = List[Int64](length=words_out, fill=0)
        # lane care-spine: the call's words in ONE buffer of 8-byte words (an admit call runs per session step / per
        # decoded token; this built eleven lists, ten heap blocks a call): [ptrs n | ranks n | dtypes n | extents 2n |
        # shape addresses n | dsts w | dst ranks w | dst dtypes w | dst shape addresses w | the one-element shape 1].
        # Int and Int64 are the same 8-byte word: the core reads ptrs / shapes / dsts as Int, the rest as Int64. Sized
        # once (no growth), so the addresses taken below stay valid
        var at_ext = 3 * n
        var at_shape = 5 * n
        var at_dst = 6 * n
        var at_one = at_dst + 4 * words_out
        var scratch = List[Int](length=at_one + 1, fill=0)
        var base = Int(scratch.unsafe_ptr())
        for k in range(n):  # driver-loop: over the method's arrays (a few)
            scratch[k] = arrays[k].data
            scratch[n + k] = 1 if arrays[k].cols == 0 else 2
            scratch[2 * n + k] = arrays[k].dtype
            scratch[at_ext + 2 * k] = arrays[k].rows
            scratch[at_ext + 2 * k + 1] = arrays[k].cols
            scratch[at_shape + k] = base + 8 * (at_ext + 2 * k)
        scratch[at_one] = 1
        for k in range(words_out):  # driver-loop: over the method's outputs (a few)
            if word_outputs[k]:
                scratch[at_dst + k] = Int(words.unsafe_ptr()) + 8 * k
                scratch[at_dst + words_out + k] = 1
                scratch[at_dst + 3 * words_out + k] = base + 8 * at_one
            scratch[at_dst + 2 * words_out + k] = MEMBER_I64
        # ABI 13 (wire-core A2): the appended MemberCall words, borrowed for the call
        call.arrays = base if n > 0 else 0
        call.array_count = n
        call.array_ranks = base + 8 * n if n > 0 else 0
        call.array_shapes = base + 8 * at_shape if n > 0 else 0
        call.array_dtypes = base + 8 * (2 * n) if n > 0 else 0
        call.dsts = base + 8 * at_dst if words_out > 0 else 0
        call.dst_count = words_out
        call.dst_ranks = base + 8 * (at_dst + words_out) if words_out > 0 else 0
        call.dst_shapes = base + 8 * (at_dst + 3 * words_out) if words_out > 0 else 0
        call.dst_dtypes = base + 8 * (at_dst + 2 * words_out) if words_out > 0 else 0
        # lane wire-gen2 (C54 "named": true): the caller's names, NUL-ended in one byte buffer, their addresses in
        # `key_ptrs` (call.array_keys, `const char *const *`); built once per call, over the names (a few)
        var key_bytes = List[UInt8]()
        var key_offsets = List[Int](capacity=len(array_keys))
        for k in range(len(array_keys)):  # driver-loop: over the caller's array names
            key_offsets.append(len(key_bytes))
            var raw = array_keys[k].as_bytes()
            for b in range(len(raw)):
                key_bytes.append(raw[b])
            key_bytes.append(0)
        var key_ptrs = List[Int](capacity=len(array_keys))
        for k in range(len(array_keys)):  # driver-loop: the addresses, after `key_bytes` is full
            key_ptrs.append(Int(key_bytes.unsafe_ptr()) + key_offsets[k])
        if len(array_keys) > 0:
            call.array_keys = Int(key_ptrs.unsafe_ptr())
        var kept = List[ResultArray]()
        member_host_call(self.entry[].plan, self.entry[].record, operation, call, keys, values, MemberMatrix(), kept)
        # (named again after the call: Mojo frees a local at its last named use, AGENTS.md part 6)
        _ = len(scratch) + len(words)
        _ = len(key_bytes) + len(key_offsets) + len(key_ptrs)
        # lane wire-gen2 (C55 "state"): the member's new state and its kind (call.out_state / out_state_kind); lane
        # adapt2 (nn1b W1, several states of one call): then each later state's [member handle, kind], from the
        # member's int64 pairs [kind, member handle] (call.out_states / out_state_count)
        made = [call.out_state, call.out_state_kind]
        if call.out_states != 0:
            var pairs = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.out_states)
            for k in range(call.out_state_count):  # driver-loop: over the call's later new states (a few)
                made.append(Int(pairs[2 * k + 1]))
                made.append(Int(pairs[2 * k]))
        return NamedOutputs(call.value, kept^)

    # ---- lane adapt2 (2026-12-07): the second wave's forms (tools/ops/adapter_templates/plan.py names each) ----------

    def construct_block(mut self, var arrays: List[MemberMatrix], array_keys: List[String], keep: Bool) raises:
        """adapters3 (NOT_IN_CORE row 28, the in-process one-call construction): the construction's ARRAY BLOCK handed
        to every method the schema delivers it to, by the C library's rule and order (core/member_construct_steps.mojo
        `member_construct_steps`, as mojolearn_estimator_new_with_block: an optimizer's params -> its bind method, a
        dict param's delivering method, construct_with's weights), each through the admit call with the block
        (`array_keys` the caller's names; empty: the declared order). `keep`: the arrays are the model's held arrays
        (passed as every later "held" array). (Replaces the generated code's own choice of the delivering method.)
        Once per construction."""
        if not self.entry[].record.named():
            raise mojo_api_error("a construction's arrays are delivered by the schema: this state was not made by name")
        if keep:
            self.held = arrays.copy()
        var steps = member_construct_steps(self.entry[].record.index, self.entry[].record.index, len(arrays) > 0)
        var ops = List[Int]()
        var queries = List[Int]()
        ref e = schema_estimator_ref(self.entry[].record.index)[]
        for k in range(len(steps)):  # driver-loop: over the methods the block goes to (one or two)
            ref m = e.methods[steps[k]]
            ops.append(m.op)
            queries.append(m.query)
        for k in range(len(ops)):  # driver-loop: over the methods the block goes to (one or two)
            var words = List[Int64]()
            var made = List[Int]()
            var flags = List[Bool]()
            _ = self._admit(ops[k], queries[k], List[String](), List[SchemaValue](), arrays, array_keys, flags, words,
                            made)
        _ = len(arrays)  # (the caller's views, read by the calls above)

    # (adapters3, row 28: `bind_held`, the generated code's own bind call, deleted: `construct_block` delivers the kept
    # arrays by the core's construction steps)

    def call_admit_states(mut self, operation: Int, query: Int, keys: List[String], values: List[SchemaValue],
                          arrays: List[MemberMatrix], word_outputs: List[Bool], mut words: List[Int64],
                          mut made: List[Int]) raises -> NamedOutputs:
        """Lane adapt2 (nn1b W1 several states of one call; lm3c (2) a state of another family): the admit call whose
        outputs include NEW states: `made[2 * k]` the k-th state's member handle (0: not made this call), `made[2 * k +
        1]` its kind; adopt each with `adopt_made(made[2 * k], class_name)` (the class the manifest names)."""
        return self._admit(operation, query, keys, values, arrays, List[String](), word_outputs, words, made)

    def adopt_made(self, handle: Int, class_name: String) raises -> Member:
        """Lane adapt2: a NEW state a call of this Member made (`call_admit_states`), adopted as a Member of schema
        class `class_name` this caller owns; a class of another family takes that family's route on this binary's
        column (lm3c (2): a causal model's block, a session's program)."""
        if handle == 0:
            raise mojo_api_error("the core answered no new state for " + class_name)
        var index = schema_find(class_name)
        if index < 0:
            raise mojo_api_error("no estimator named '" + class_name + "' in the core schema")
        ref e = schema_estimator_ref(index)[]
        if e.family == self.entry[].plan.family:
            var same = self.entry[].plan.copy()
            return Member(member_host_adopt(index, same^, handle))
        member_state_publish_late(e.family)
        var other = member_route(e.family, e.kind, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)
        return Member(member_host_adopt(index, other^, handle))

    def adopt_made_kind(self, handle: Int, family: Int, kind: Int) raises -> Member:
        """Lane adapt2 (lm3c (2)): `adopt_made` of a state the manifest names no one class of (a block of one of several
        kinds): its class the schema's estimator of `family` and the state's `kind` (`call_admit_states`' made[2k+1])."""
        var index = member_state_schema_of(family, kind)
        if index < 0:
            raise mojo_api_error("no estimator of family " + String(family) + " and kind " + String(kind))
        return self.adopt_made(handle, schema_estimator_ref(index)[].name)

    def attribute_dict(self, name: String, keys: List[String]) raises -> List[Float64]:
        """lack-b3 W-DICT (attribute "dict_keys"): the float64 values read, one per key of `keys` in order (Python's
        dict over those keys; fewer values: the first ones). Decoding only."""
        var values = self.attribute_as_f64(name)
        var out = List[Float64](capacity=len(keys))
        for k in range(min(len(keys), len(values))):  # driver-loop: over the manifest's keys (a few)
            out.append(values[k])
        return out^

    # (Deleted, lane adapters-thin K2: split_counts / split_refuse, the read of a list-form method's counts attribute
    # and the refusal of its one-array answer. The core refuses a dst call of a several-output fit in its words
    # (core/member_host_door.mojo `member_host_list_refuse`) and cuts the RESULT call's answer (`list_outputs`).)

    # (Deleted, lane thin3-g3: list_outputs, THE LIST FORM's RESULT call, whose answer the core cut into the RESULT's
    # fields and `NamedOutputs.list_f32` / `list_f64` copied again. `list_float32` / `list_float64` below write each
    # output straight into its List: one copy of the answer.)

    def list_counts(self, operation: Int) raises -> List[Int]:
        """THE LIST FORM IN PLACE, its sizing half (lane thin3-g3; thin2-core item 3, the C API's
        mojolearn_member_list_counts): each output's column count when the fit has SEVERAL outputs and `operation`
        answers one array per output, else empty (a fit of one output: the plain call). One attribute read."""
        var attribute = member_host_list_attribute(self.entry[].record, operation, -1)
        if attribute < 0:
            return List[Int]()
        return member_host_list_sizes(self.entry[].plan, self.entry[].record, self.entry[].state, attribute)

    def call_list(mut self, operation: Int, x: MemberMatrix, counts: List[Int], dsts: List[MemberMatrix]) raises:
        """THE LIST FORM IN PLACE (lane thin3-g3; the C API's mojolearn_member_call_named with one dst per output):
        output j written by the core straight into dst j (rows x counts[j], the method's output dtype; core/
        member_host_door.mojo `member_host_call_list_dsts`), no RESULT kept. Any other dst refused in the core's words."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        member_host_call_list_dsts(self.entry[].plan, self.entry[].record, operation, call, List[String](),
                                   List[SchemaValue](), counts, dsts)
        _ = len(tables)

    def attribute_result(self, name: String) raises -> NamedOutputs:
        """A CONTAINER ATTRIBUTE (lane adapters-thin, K4; capi MOJOLEARN_PRESENT_RESULT, mojolearn_estimator_result): the
        nested RESULT the core writes (core/member_container_result.mojo `member_container_result`: a tuple / list as
        the fields "0" .. "n-1" in their stated types, rows as "<i>.<j>", a csr as data / indices / indptr / shape),
        read by name (`count`, `int_at`, `f64_at`, `bool_at`, `text`). Once per read."""
        ref e = self._schema(name)[]
        var fields = member_container_result(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                             schema_attribute_find(e, name))
        return NamedOutputs(0.0, fields^)

    def attribute_optional(self, name: String) raises -> List[Optional[Int]]:
        """ABI 14 (NOT_IN_CORE rows 8, 9; lane adapters2): an int attribute whose items may be Python's None, in the
        core's PRESENTED FORM (core/member_present.mojo `member_present_attribute`): PRESENT_NONE an empty list
        (Python's None); PRESENT_OPTIONAL read by item, an item the core reads as None (no values) None. No sentinel
        here: the core decides which items are None."""
        ref e = self._schema(name)[]
        var form = member_present_attribute(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                            schema_attribute_find(e, name))
        if form[0] == PRESENT_NONE:
            return List[Optional[Int]]()
        var n = self.attribute_items(name)
        var out = List[Optional[Int]](capacity=n if n > 0 else 0)
        for k in range(n):  # driver-loop: over the attribute's items (one read each)
            var one = self.attribute_item_f64(name, k)
            if len(one) == 0:
                out.append(Optional[Int](None))
            else:
                out.append(Optional[Int](Int(one[0])))
        return out^

    # ---- lane forms-b: the containers of the plan (tools/ops/adapter_templates/plan.py `container_of`) and ABI 15

    def attribute_ints(self, name: String) raises -> List[Int]:
        """Attribute `name`'s elements as Python's ints (a tuple / list of ints: kernel_size, Cs_ indices), read as int64
        by the core (one conversion there, exact)."""
        ref e = self._schema(name)[]
        var attr = schema_attribute_read(self.entry[].plan, self.entry[].record, self.entry[].state, e,
                                         schema_attribute_find(e, name))
        var words = List[Int64](length=attr.rows * attr.cols, fill=0)
        if len(words) > 0:
            schema_attribute_copy(attr, Int(words.unsafe_ptr()), len(words) * 8, MEMBER_I64)
        var out = List[Int](capacity=len(words))
        for k in range(len(words)):  # small-loop(the attribute's elements, once per read)
            out.append(Int(words[k]))
        return out^

    # (Deleted, lane thin5-g3: attribute_bools, read only by the ff270fa293 container accessors the template no longer
    # writes; a container's bool items are the core's nested RESULT, `NamedOutputs.bool_at`.)

    def attribute_texts(self, name: String) raises -> List[String]:
        """A TEXT attribute's values (a tuple / list of texts: ci_labels_), split at their NULs."""
        return text_values(self.attribute(name))

    # (Deleted, lane adapters-thin K4: attribute_csr, the CSR record built from the three items and the named shape. A
    # "csr" attribute is the core's RESULT_FORM_CSR: `CSRAnswer(member.attribute_result(name))`.)

    def get_param_times(self, key: String, unit: Int, unit_count: Int, flags: Int) raises -> List[Int64]:
        """ABI 15 (the C API's mojolearn_estimator_get_param_times, the same conversion): a DATETIMES get_params()[key]
        as int64 ticks of `unit` x `unit_count` (the mojolearn_strided unit words: D 4, h 5, m 6, s 7, ms 8, us 9, ns
        10; floored as numpy's astype) from 1970-01-01, or from 0000-12-31 with ADMIT_STRIDED_EPOCH_RATA_DIE in
        `flags`; NaT stays INT64_MIN. A value that is not DATETIMES is refused in words. The core converts; the caller
        wraps the ticks in its own date-time type."""
        var value = self.get_param(key)
        if value.kind != SCHEMA_VALUE_DATETIMES:
            raise mojo_api_error("get_param_times: " + key + " does not hold date-times")
        var exact = len(value.exact) > 0
        var n = len(value.exact) if exact else len(value.numbers)
        var per = admission_ns_per_tick(unit, unit_count, "get_param_times")
        var shift = Int64(0)
        if (flags & ADMIT_STRIDED_EPOCH_RATA_DIE) != 0:
            shift = admission_epoch_shift_ticks(ADMIT_DTYPE_DATETIME, unit, unit_count, "get_param_times")
        var out = List[Int64](capacity=n)
        for k in range(n):  # small-loop(the value's date-times, once per read)
            out.append(admission_ns_ticks(value.exact[k] if exact else Int64(Int(value.numbers[k])), per, shift))
        return out^

    def call_named(mut self, operation: Int, query: Int, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix,
                   keys: List[String], values: List[SchemaValue], dst: MemberMatrix,
                   second: MemberMatrix) raises -> NamedOutputs:
        """One method with its KEYWORDS (by name), up to TWO OUTPUTS (`dst`, `second`: `MemberMatrix()` none) and a
        RESULT (the C API's mojolearn_member_call_named; core/member_host_door.mojo `member_host_call`): x may be
        `MemberMatrix()` (a method without X: get_depth, sample, __len__), a sparse view (`SparseInput.matrix`) or a
        rank-3 view (`x.steps` its step count); `query` the method's query word (-1 none). Returns the call's value and
        the fields of the RESULT the method keeps (get_feature_names_out's TEXT names, a splitter's folds)."""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.dst = dst
        call.flags = 0
        if query >= 0:
            call.flags = MEMBER_FAMILY_QUERY
            call.block = query
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        var kept = List[ResultArray]()
        member_host_call(self.entry[].plan, self.entry[].record, operation, call, keys, values, second, kept)
        _ = len(tables)
        return NamedOutputs(call.value, kept^)

    def fit_result(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, fit_output: Int,
                   keys: List[String], values: List[SchemaValue]) raises -> NamedOutputs:
        """A FIT METHOD WHOSE OUTPUTS ARE A RESULT (RandomTreesEmbedding's fit_transform: its width known only after
        the fit; the C API's mojolearn_member_call_named with op FIT): the fit with `fit_output` and no dst, its
        outputs as the RESULT's fields (core/member_host_door.mojo `member_host_fit_result`). What the fit changed is
        kept in the record on both paths, as `fit` keeps it."""
        # lane thin4-g3 (D2): a sparse X's fit output of a new structure (HighlyVariableGenes.fit_transform) is the
        # member's CSR RESULT, as the C root sends it (capi `_call_named_body`: a sparse X, no dst, a fit_output the
        # record does not list); every other RESULT fit is one the record lists
        var sparse = (x.dtype & MEMBER_LAYOUT_SPARSE) != 0 and not self.entry[].record.returns_result(MEMBER_OP_FIT,
                                                                                                      fit_output)
        if not sparse and not self.entry[].record.returns_result(MEMBER_OP_FIT, fit_output):
            raise mojo_api_error(self.entry[].record.name + " has no fit method with fit_output " + String(fit_output)
                + " whose outputs are a RESULT (any other fit is fit / fit_output)")
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        if y.supplied():
            call.classes = MEMBER_CLASSES_GIVEN  # (adapters3, row 4: y as given, routed by the core)
        # (lane thin5-g3, D2 (e): the waiting set_params replacement and y's routing are `member_state_fit_result`'s own
        # first steps now (thin4-core 34b73869ac), as the C root's RESULT fit takes them. Deleted here: the local
        # `_take_pending` call, the call's state / route re-read after it, and `_route_y`.)
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        var fields = List[ResultArray]()
        # lane thin4-g3 (D2): THE C ROOT'S RESULT FIT, its one body (core/member_state_ops.mojo
        # `member_state_fit_result`: y's rank, the column-vector y, the fit with no dst, the outputs copied once, what
        # the fit changed kept on both paths, the DataConversionWarning). Was a copy of those steps here.
        _ = member_state_fit_result(self.entry, call, fit_output, sparse, keys, values, fields)
        _ = len(tables)
        return NamedOutputs(call.value, fields^)

    def partial_fit(mut self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix, classes: Int,
                    keys: List[String], values: List[SchemaValue]) raises:
        """PARTIAL_FIT with the partial_fit method's KEYWORDS (ABI 10: a classifier's labels travel as the keyword
        `classes`, `named_array` / `named_integers` / `named_texts`, on the first call; `classes`
        MEMBER_CLASSES_GIVEN with y as held, routed by the core: adapters3, row 4), one more batch over this state
        (core/member_host_door.mojo `member_host_partial_fit`). (Deleted: the classes_ read after a text-labelled step:
        `predict_text` answers the core's labels.)"""
        var call = MemberCall(self.entry[].plan.route, self.entry[].state)
        call.x = x
        call.y = y
        call.weights = weights
        call.classes = classes
        var tables = List[UInt64]()
        table_x_in(call, self.entry[].plan.family, tables)  # lane forms-c
        # lane thin4-g3 (D2): the C library's one body of a partial step with its keywords (core/member_state_ops.mojo
        # `member_state_fit` with MEMBER_OP_PARTIAL_FIT, as mojolearn_member_fit: a waiting set_params refused in the
        # core's words, y's rank and role, the column-vector y, the step, what it changed kept, the size-1 / complex
        # warnings). Was a partial copy of those steps here.
        member_state_fit(self.entry, call, MEMBER_OP_PARTIAL_FIT, call.x.rows, call.x.cols, keys, values)
        _ = len(tables)

    def _schema(self, name: String) raises -> SchemaEstimatorPtr:
        """The schema estimator of this state made by name, refused in words otherwise; `name` an attribute it has
        (Python's AttributeError words otherwise). Once per read."""
        if not self.entry[].record.named():
            raise mojo_api_error("attribute " + name + ": this state was not made by name (no schema estimator)")
        var at = schema_estimator_ref(self.entry[].record.index)
        if schema_attribute_find(at[], name) < 0:
            raise Error("AttributeError: '" + at[].name + "' object has no attribute '" + name + "'")
        return at


struct TreeValue(Movable):
    """ONE NESTED VALUE as the core's TREE (capi MOJOLEARN_VALUE_TREE; lane adapters-thin, K5 / K7: the Mojo adapter's
    one tree packer). Mojo holds no dynamic value, so the caller writes the value's nodes in pre-order (a list's,
    tuple's, dict's or record's count, then its items; a dict's key before its value): the layout core/member_param_tree
    .mojo reads (per node: two words, kind | count << 8 and an INT's exact value or an ARRAY's item index; a number; a
    text). The leaves of any value (TREE_BYTES its raw bytes, TREE_BIGINT its digits, TREE_RECORD its class, TREE_OTHER its
    type's name) let digest() take any value; the arrays inside it go as the call's "items" list (`items`). Nothing is
    computed here: the core writes the digest's structure text and reads explicit folds from it."""

    var words: List[Int64]
    var numbers: List[Float64]
    var texts: List[String]

    def __init__(out self):
        self.words = List[Int64]()
        self.numbers = List[Float64]()
        self.texts = List[String]()

    def _node(mut self, kind: Int, count: Int, word: Int64, number: Float64, var text: String):
        self.words.append(Int64(kind | (count << 8)))
        self.words.append(word)
        self.numbers.append(number)
        self.texts.append(text^)

    def none(mut self):
        self._node(SCHEMA_VALUE_NONE, 0, 0, 0.0, String(""))

    def boolean(mut self, value: Bool):
        self._node(SCHEMA_VALUE_BOOL, 0, Int64(1) if value else Int64(0), Float64(1.0 if value else 0.0), String(""))

    def integer(mut self, value: Int):
        self._node(SCHEMA_VALUE_INT, 0, Int64(value), Float64(value), String(""))

    def big_integer(mut self, digits: String):
        """An int outside int64, as its decimal text (an optional '-', no leading zeros)."""
        self._node(TREE_BIGINT, 0, 0, 0.0, digits.copy())

    def real(mut self, value: Float64):
        self._node(SCHEMA_VALUE_FLOAT, 0, 0, value, String(""))

    def text_value(mut self, value: String):
        """A text leaf (a NUL byte inside it is part of the text). Its word is its UTF-8 byte length + 1, as the C
        contract's "A TEXT LEAF WITH ITS LENGTH" (lane thin2-g3): the core reads this value in-process as whole Strings,
        so the word only keeps the layout the same as every adapter's."""
        self._node(SCHEMA_VALUE_TEXT, 0, Int64(value.byte_length() + 1), 0.0, value.copy())

    def bytes(mut self, value: List[UInt8]):
        """A byte string (MOJOLEARN_TREE_BYTES): its RAW bytes with word 2 = their count + 1, a NUL among them kept; the
        core writes their hex (core/member_param_tree.mojo `tree_digest_structure`; thin3-core NEEDS 1). (Lane thin4-g3:
        the hex writer that was here, two chr() Strings per byte, is deleted.) One copy of the bytes."""
        self._node(TREE_BYTES, 0, Int64(len(value) + 1), 0.0, String(StringSlice(unsafe_from_utf8=Span(value))))

    def list(mut self, count: Int):
        """A list of `count` items: write the items next."""
        self._node(TREE_LIST, count, 0, 0.0, String(""))

    def tuple(mut self, count: Int):
        """A tuple of `count` items: write the items next."""
        self._node(TREE_TUPLE, count, 0, 0.0, String(""))

    def dict(mut self, count: Int):
        """A dict of `count` entries: write each key, then its value, next."""
        self._node(TREE_DICT, count, 0, 0.0, String(""))

    def record(mut self, class_name: String, count: Int):
        """An object (a class instance) of `count` fields: write each field's name (a text), then its value, next."""
        self._node(TREE_RECORD, count, 0, 0.0, class_name.copy())

    def other(mut self, type_name: String):
        """Any other value, by its type's name (refused by the core in Python's words where it is reached)."""
        self._node(TREE_OTHER, 0, 0, 0.0, type_name.copy())

    def array(mut self, index: Int):
        """An array inside the value: item `index` of the call's "items" array list."""
        self._node(TREE_ARRAY, 0, Int64(index), 0.0, String(""))

    def value(self) -> SchemaValue:
        """The TREE as a named value (one copy of the node words)."""
        var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
        v.exact = self.words.copy()
        v.numbers = self.numbers.copy()
        v.texts = self.texts.copy()
        return v^


def count_value(answer: NamedOutputs, name: String) raises -> Int:
    """The count a count method answers (thin-g3; LeavePOut.get_n_splits): its int64 field `name`'s one value, else the
    call's number."""
    if answer.index(name) >= 0:
        var v = answer.ints(name)
        if len(v) != 1:
            raise mojo_api_error("field '" + name + "' holds " + String(len(v)) + " values, not one count")
        return v[0]
    return Int(answer.value)


@fieldwise_init
struct Split(Copyable, Movable):
    """One (train, test) split of a splitter, as the core answers it: the rows of each side (lane thin3-g3)."""

    var train: List[Int]
    var test: List[Int]


struct Windows(Movable):
    """A METHOD'S ANSWER READ A WINDOW AT A TIME (thin-g3; the manifest's "iterated": LeavePOut.split over split_window,
    as Python's generator, C++'s and Rust's `Windows` and Julia's lazy sequence): `next` asks the core for the next
    `chunk` splits through the window method (Member.call_named with its `start` / `count` keywords) and answers them
    as the core gives them, (train, test) pairs (lane thin3-g3; thin2-core item 2: the core answers a window as a list
    of (train, test) tuples, fields "<j>.0" / "<j>.1"; no cut here). The count is the core's, read once when the walk
    is made. X is read through its view at every `next`: the caller keeps it alive while walking. Only the window
    starts are counted here; the splits are the core's.

        var w = model.split(x, rows, cols)
        while w.has_next():
            var splits = w.next(model.member, f32_matrix(x, rows, cols, "X"))
            for s in range(len(splits)):
                ref split = splits[s]  # split.train, split.test
    """

    var total: Int
    var chunk: Int
    var start: Int
    var operation: Int
    var query: Int

    def __init__(out self, total: Int, chunk: Int, operation: Int, query: Int):
        self.total = total
        self.chunk = chunk if chunk > 0 else 1
        self.start = 0
        self.operation = operation
        self.query = query

    def has_next(self) -> Bool:
        """True while a split is left to read."""
        return self.start < self.total

    def next(mut self, mut member: Member, x: MemberMatrix) raises -> List[Split]:
        """The next window's splits: ONE call of the window method (`start`, `count` = chunk; the core cuts at the last
        split), each split read once from the core's (train, test) pair."""
        if self.start >= self.total:
            raise mojo_api_error("no window past the last of " + String(self.total) + " splits")
        var keys: List[String] = ["start", "count"]
        var values = List[SchemaValue]()
        values.append(named_int(self.start))
        values.append(named_int(self.chunk))
        self.start += self.chunk
        var window = member.call_named(self.operation, self.query, x, MemberMatrix(), MemberMatrix(), keys, values,
                                       MemberMatrix(), MemberMatrix())
        var n = window.count(String(""))
        if n < 0:  # (thin4-g3 audit: an answer that is not the core's list of pairs is refused, never read as empty)
            raise mojo_api_error("the window answer is not a list of (train, test) splits")
        var out = List[Split](capacity=max(n, 1))
        for j in range(n):  # driver-loop: over the window's splits (two copies each, one per side)
            out.append(Split(window.ints(String(j) + ".0"), window.ints(String(j) + ".1")))
        return out^


struct FoldPairs(Movable):
    """EXPLICIT CROSS-VALIDATION FOLDS, a `cv` given as (train, test) row-index pairs counted from 0, as the core's
    `_IterableCV` splitter made BY NAME, owned by this value. Lane adapters-thin (rows 7, 8): the folds are laid out as
    any nested value (`TreeValue`: a list of (train, test) tuples, each side a list of ints) and the core reads the
    folds from it (core/member_param_tree.mojo `tree_fold_words`, the C entry's reading; a pair of other than two sides
    refused in scikit-learn's words): no folds words here. Pass `value()` as the `cv` of a function call, or
    `Value(folds.value())` to a constructor's `cv`; keep this value alive past the call."""

    var member: Member

    def __init__(out self, trains: List[List[Int]], tests: List[List[Int]]) raises:
        # (thin-g3 audit: one pair per fold of EITHER list, a missing side left out, so a trains / tests length mismatch
        # is a pair of one side, refused by the core in its words as before; was: extra tests silently dropped)
        var pairs = max(len(trains), len(tests))
        var tree = TreeValue()
        tree.list(pairs)
        for k in range(pairs):  # driver-loop: over the folds (a handful)
            tree.tuple((1 if k < len(trains) else 0) + (1 if k < len(tests) else 0))
            if k < len(trains):
                tree.list(len(trains[k]))
                for j in range(len(trains[k])):  # small-loop(one side's row indices, one node each)
                    tree.integer(trains[k][j])
            if k < len(tests):
                tree.list(len(tests[k]))
                for j in range(len(tests[k])):  # small-loop(one side's row indices)
                    tree.integer(tests[k][j])
        var words = tree_fold_words(tree.value(), False)
        if len(words) == 0:
            raise Error("ValueError: each explicit fold must contain exactly train and test indices")
        var keys: List[String] = ["cv"]
        var values = List[SchemaValue]()
        values.append(named_numbers(words))
        self.member = Member(String("_IterableCV"), keys^, values^)

    def value(mut self) raises -> SchemaValue:
        """The splitter as an ESTIMATOR value (Member.estimator_value: its state-table entry minted once)."""
        return self.member.estimator_value()


def apply_float32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
    """`operation` into a new float32 List of the core's size (the two-call protocol: `Member.outputs`)."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, -1, rows, cols, 1)
    # (lane adapters-cost: the core writes every word of a sized dst, as numpy.empty's callers rely on: no fill pass)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])
    _ = member.apply(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32))
    return out^


# (Deleted, lane adapters-thin K2: split_columns_float32 / _float64 / _split_columns, the per-output cut of a list-form
# answer. The core cuts it: `list_float32` / `list_float64` below.)


def list_float32(mut member: Member, operation: Int, x: List[Float32], rows: Int,
                 cols: Int) raises -> List[List[Float32]]:
    """THE LIST FORM IN PLACE (lane thin3-g3; thin2-core item 3): a fit of SEVERAL outputs answers one float32 List per
    output, rows x counts[j], each written by the core straight into it (`Member.list_counts`, `Member.call_list`: one
    copy of the answer, no RESULT); a fit of one output its one answer (`apply_float32`). Nothing cut here."""
    var counts = member.list_counts(operation)
    var out = List[List[Float32]](capacity=max(len(counts), 1))
    if len(counts) == 0:
        out.append(apply_float32(member, operation, x, rows, cols))
        return out^
    for j in range(len(counts)):  # small-loop(the fit's outputs: one List each, written whole by the core)
        out.append(List[Float32](unsafe_uninit_length=rows * counts[j]))
    var dsts = List[MemberMatrix](capacity=len(counts))
    for j in range(len(counts)):  # small-loop(the fit's outputs)
        dsts.append(out_matrix(out[j], rows, counts[j], MEMBER_F32))
    member.call_list(operation, f32_matrix(x, rows, cols, "X"), counts, dsts)
    _ = len(x)  # the X view above reads x's bytes: alive past the call (AGENTS.md part 6)
    _ = len(out)  # the dsts point into out's Lists
    return out^


def list_float64(mut member: Member, operation: Int, x: List[Float32], rows: Int,
                 cols: Int) raises -> List[List[Float64]]:
    """`list_float32` for a float64 output (the classifiers whose probabilities are float64)."""
    var counts = member.list_counts(operation)
    var out = List[List[Float64]](capacity=max(len(counts), 1))
    if len(counts) == 0:
        out.append(apply_float64(member, operation, x, rows, cols))
        return out^
    for j in range(len(counts)):  # small-loop(the fit's outputs: one List each, written whole by the core)
        out.append(List[Float64](unsafe_uninit_length=rows * counts[j]))
    var dsts = List[MemberMatrix](capacity=len(counts))
    for j in range(len(counts)):  # small-loop(the fit's outputs)
        dsts.append(out_matrix(out[j], rows, counts[j], MEMBER_F64))
    member.call_list(operation, f32_matrix(x, rows, cols, "X"), counts, dsts)
    _ = len(x)
    _ = len(out)
    return out^


def apply_float64(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float64]:
    """`operation` into a new float64 List of the core's size, written by the core (a classifier fitted on numeric
    labels predicts the labels; a float32 output widened once: core/member_host_door.mojo)."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, -1, rows, cols, 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64))
    return out^


def query_float32(mut member: Member, operation: Int, query: Int, x: List[Float32], rows: Int,
                  cols: Int) raises -> List[Float32]:
    """A QUERY method (ABI 8, spec C24: the base operation with its query word, `Member.call`) into a new float32
    List of the size its schema rule gives (the two-call protocol; refused in words where the inputs do not size it)."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, query, rows, cols, 1)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32), query)
    return out^


def query_float64(mut member: Member, operation: Int, query: Int, x: List[Float32], rows: Int,
                  cols: Int) raises -> List[Float64]:
    """`query_float32` into float64."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, query, rows, cols, 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64), query)
    return out^


def query_int32(mut member: Member, operation: Int, query: Int, x: List[Float32], rows: Int,
                cols: Int) raises -> List[Int32]:
    """`query_float32` into int32."""
    var view = f32_matrix(x, rows, cols, "X")
    var size = member.outputs(operation, query, rows, cols, 1)
    var out = List[Int32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_I32), query)
    return out^


def apply_int32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
    """`operation` (one int32 a row: labels, codes) into a new List."""
    var view = f32_matrix(x, rows, cols, "X")
    var out = List[Int32](length=rows, fill=-1)
    _ = member.apply(operation, view, out_matrix(out, rows, 1, MEMBER_I32))
    return out^


# ---- lane forms-c: the helpers above with a TABLE X (the generated table overloads call these; modelled on them)


def apply_float32(mut member: Member, operation: Int, mut x: Table) raises -> List[Float32]:
    """`apply_float32` of a table X (THE TABLE X: `Table.matrix`, admitted by Member through the core)."""
    var view = x.matrix()
    var size = member.outputs(operation, -1, x.rows(), x.cols(), 1)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32))
    return out^


def apply_float64(mut member: Member, operation: Int, mut x: Table) raises -> List[Float64]:
    """`apply_float64` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, -1, x.rows(), x.cols(), 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.apply(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64))
    return out^


def apply_int32(mut member: Member, operation: Int, mut x: Table) raises -> List[Int32]:
    """`apply_int32` of a table X."""
    var view = x.matrix()
    var out = List[Int32](length=x.rows(), fill=-1)
    _ = member.apply(operation, view, out_matrix(out, x.rows(), 1, MEMBER_I32))
    return out^


def query_float32(mut member: Member, operation: Int, query: Int, mut x: Table) raises -> List[Float32]:
    """`query_float32` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, query, x.rows(), x.cols(), 1)
    var out = List[Float32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F32), query)
    return out^


def query_float64(mut member: Member, operation: Int, query: Int, mut x: Table) raises -> List[Float64]:
    """`query_float64` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, query, x.rows(), x.cols(), 1)
    var out = List[Float64](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_F64), query)
    return out^


def query_int32(mut member: Member, operation: Int, query: Int, mut x: Table) raises -> List[Int32]:
    """`query_int32` of a table X."""
    var view = x.matrix()
    var size = member.outputs(operation, query, x.rows(), x.cols(), 1)
    var out = List[Int32](unsafe_uninit_length=size[0] * size[1])  # (written whole by the core: no fill pass)
    _ = member.call(operation, view, out_matrix(out, size[0], size[1], MEMBER_I32), query)
    return out^


def _require_dense(view: MemberMatrix, dtype: Int, block: Int) raises:
    if view.dtype != dtype:
        raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " has dtype " + String(view.dtype)
            + ", expected " + String(dtype))
    if view.stride != view.cols or view.offset != 0:
        raise Error("RuntimeError: mojolearn Mojo API: block " + String(block) + " is not a dense row-major view")
