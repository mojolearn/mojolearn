# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
#
# THE INTERFACE A MOJO CALLER OF THIS LIBRARY USES (audit lane w630a, 2026-12-23; for lane w631's writer,
# formats/h5ad_write.mojo, which reads a container in place, never through `get`):
#   scd_state_of(member) -> MutPointer[ScdState]   the container behind a MEMBER handle (the C state's member word)
#   ScdState.elements: List[ScdElement]            in the order read or first set; skip `live` False (taken by get)
#   ScdState.n_obs / n_vars / n_raw                -1 until an element states them (raw: raw.X / raw.var's width)
#   scd_element_names(s) -> List[String]           each live element's .h5ad path ("X", "obs", "obs/cell_type")
#   scd_keys(s, slot) -> List[String]              a slot's keys in order, "" first where the slot's own value is set
#   scd_find(s, slot, key) -> Int                  a live element's position, or -1 (the container's index: one Dict
#                                                  lookup, the index made once per container)
#   scd_store(s, element)                          (lane w657) an owned element put in place under THE SHAPE RULE: the
#                                                  writes of the workflow the core executes (formats/single_cell_exec.mojo)
#   scd_drop_under(s, slot, root)                  (lane w657) the elements at or below a key let go (an uns entry reset)
#   scd_describe(s, container, modalities)         the `contents` the single-cell planner reads
#   ScdElement: slot (SCD_SLOT_*: X 0, obs 1, var 2, obsm 3, varm 4, obsp 5, varp 6, layers 7, uns 8, raw.X 9,
#     raw.var 10, raw.varm 11), key ("" = X itself / raw.X, or a frame's index in obs / var / raw.var), kind (SCD_*:
#     the encoding-type words, scd_kind_word; uns also SCD_DICT, a group with no parts, and SCD_DATAFRAME, a frame in
#     uns: data its index, categories its column order, its columns the elements "<key>/<column>"), shape, ordered,
#     and the parts data / indices / indptr / categories / mask (ScdBuf: `present`; `address()` its first byte, the
#     container's own or the caller's; `nbytes`; `field` its dtype (MEMBER_*: a bool part is MEMBER_BOOL 16, one byte
#     each), rank and extents; a TEXT part's values are NUL-ended unless `offsets` != 0, then Arrow offsets (int64 when
#     `wide`) into the caller's bytes). Nothing here is thread-safe on its own: the C library's process lock orders the
#     calls of one container.
"""THE NATIVE ANNDATA-COMPATIBLE CONTAINER: family SINGLE_CELL_DATA (80), the state `SingleCellData` (lane w630, task
L7 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, item 5 and Design 3). One container for every language:
an AnnData object's slots held by the core, behind the C interface (core/schema/single_cell_data.json; every
language's class is generated from that schema), so a researcher reads, builds and keeps an AnnData-shaped dataset in
C, C++, Rust, Go, Julia, MATLAB, R, Mojo, Lean or Python without Python. `adapters.h5ad.read_h5ad` answers one
(formats/h5ad_entry.mojo: the file's elements MOVED in, no copy: `scd_from_h5ad`); lane w631's write_h5ad reads one
through the accessors below.

THE SLOTS (the `slot` word of every method; AnnData's attribute names): X, obs, var, obsm, varm, obsp, varp, layers,
uns, raw.X, raw.var, raw.varm. Each holds ELEMENTS by `key` (a text). The key "" names the slot's own value: X itself
(and raw.X), the index of a data frame slot (obs, var, raw.var). In obs / var / raw.var every other key is a column,
in column order (the order the columns were read or first set); in obsm / varm / raw.varm / obsp / varp / layers a
key names one matrix; in uns a key is the element's path below uns ("neighbors/params/n_neighbors").

AN ELEMENT: its kind (AnnData's encoding-type words: array, numeric-scalar, string-array, string, csr_matrix,
csc_matrix, categorical, nullable-integer, nullable-boolean, nullable-string-array; in uns also dict, a group; in uns,
obsm, varm and raw.varm dataframe, a data frame whose columns are the elements "<key>/<column>") and its PARTS:
  data        the values: a dense array in its own dtype and shape (any rank; a bool array is MEMBER_BOOL); a
              sparse matrix's stored values; a categorical's codes (-1 a missing value); a nullable array's values;
              a text column's values (TEXT); a data frame in uns: its index
  indices     a sparse matrix's minor indices        indptr     a sparse matrix's pointers (major extent + 1)
  categories  a categorical's categories (TEXT or numbers); a data frame in uns: its column order (TEXT)
  mask        a nullable array's mask (bool, True = missing)
  shape       the element's logical shape (a dense array's extents, a sparse matrix's (rows, columns), a text
              column's [count]); ordered: a categorical's ordered flag.

THE SHAPE RULE (AnnData's): the first element that states n_obs or n_vars fixes it (X: both; obs's index or a column:
n_obs; var's: n_vars; raw.X / raw.var fix the raw width). X and every layer are (n_obs, n_vars); an obs column has
n_obs values, a var column n_vars; obsm rows n_obs, varm rows n_vars; obsp (n_obs, n_obs), varp (n_vars, n_vars);
raw.X (n_obs, n_raw), raw.var n_raw, raw.varm rows n_raw. A set that breaks it is refused in AnnData's words. One
compare per element, never per value.

OWNED AND BORROWED BUFFERS (capi/mojolearn_core.h OWNERSHIP AND LIFETIME: an input is borrowed for the call only,
with named exceptions the caller opts into; this is one). By default (`copy` True) a part set from the caller's array
is COPIED once at the set and OWNED by the container (a release given is called at once). With copy=False it is
BORROWED (the mojolearn_dlpack_lend rule): the container keeps its address and descriptor (dtype, shape), never copies
it to wrap it, and reads it in place; the caller keeps it alive and unchanged while the container holds it, and
`release(release_context)`, when given (a C function pointer `void (*)(void *)` as an integer, 0 none), is called
EXACTLY ONCE when the container lets the element go (the element set again, the element taken by get(take=True), the
container freed), never on a refused set (the caller still owns its arrays then). Each set is its own lend: an array
set under two keys, or into two containers, is let go (and released) once per set; setting a key again lets the
element it replaces go first. An array the core CONVERTED for the call (another dtype, layout or stride:
MemberCall.array_copied) is never borrowed: that part is made owned at the set (audit lane w630a: it died with the
call and was read after it). A part MADE BY THE CORE (read_h5ad, a later operation's output) is OWNED.
THE LIFETIME RULE PER LANGUAGE (core/schema/single_cell_data.json `set` says it in each language's docs): with the
default every language is safe (the core's copy). copy=False: Python holds every array it lent on the object until
the element's key is set again or the object is freed (python_template `keeps_arrays` / `keeps_unless`: nothing for
the caller to do; a get(take=True) leaves the holding until then); C, C++, Rust, Mojo and Lean keep the array alive
until the release is called or the container is freed; Julia keeps it referenced as long; R, MATLAB and Go keep the
default (their glue lends an array for one call only: R's and MATLAB's may convert it, and cgo forbids C keeping an
unpinned Go pointer past a call; r/mojolearn/R/single_cell.R passes copy = TRUE).

A PART READ OUT (`get`) is a RESULT field of its own (exportable through mojolearn_result_dlpack / _arrow): an owned
part is copied into it once (memcpy), or with take=True MOVED into it (no copy; the element leaves the container); a
borrowed part is copied once (it stays the caller's). A borrowed text column in Arrow form (offsets + bytes) is
written once as the RESULT's NUL-ended TEXT, split across the host's cores.

TEXT COLUMNS cross as bytes, never one object per value: `data` U8 with `offsets` (Arrow utf8 / large_utf8: int32
or int64, count + 1 values, the first need not be 0) or, without offsets, the core's own TEXT form (each value
followed by one NUL byte, back to back); the same for categories with `category_offsets` (U8 categories without
offsets are the NUL-ended form). A value holding a NUL byte is refused (the TEXT form cannot carry it).
A LIST OF STR (lane w669, task L2 (A): `set("obs", "cell_type", ["a", "bb", "", "ccc"])` in every language) is given
as `data` (or `categories`) itself: the array block's TEXT entry, the form every adapter sends a list of str in where an
array goes (`_text_list`), with no offsets; it is ALWAYS copied once into the container's own TEXT form, whatever
`copy` says (the adapter's packed buffer lives for the call only), the same form read_h5ad holds a file's string
column in, so the two are one element to get, describe and write_h5ad. A MISSING value of the list (Python's None, R's
NA: the TEXT form's one-byte mark 0xFF, capi MOJOLEARN_TEXT_NA) makes the column a nullable-string-array, its mask made
here (lane w711; was refused, and before it the adapters wrote the text "None", "nan" or "NA"). A NUL-ended uint8 column
given with shape=(count,) is held to that count, so a value holding a NUL is refused instead of read as two values.

THE CALLER'S CONVENTIONS ARE PARAMETERS (lane w711, 2026-12-22; Andrew: "We should be able to add another programming
language without having to reimplement any scientific or numerical functionality"; was R/single_cell.R's codes minus
one, its NA replacement and its t() copies). The container has ONE form, AnnData's; a caller whose language keeps another
says so and the core converts while it copies, or reads in place where the bytes already are that form:
  code_base     the code of the first category in the caller's codes: 0 (pandas, the default) or 1 (R's factor, Julia's
                and MATLAB's categorical arrays)
  missing_code  the caller's code of a missing value. None: on set, every code below code_base (-1 from pandas, 0 from
                Julia, R's NA_integer_); on get, code_base - 1
  transpose     the matrix given (or asked for) is the element's transpose. A column-major genes x cells matrix IS the
                cells x genes matrix in C order, and a CSC matrix IS the CSR matrix of its transpose: read in place
With the defaults nothing is converted and no pass is made (three finals read once per call).

METHODS (admit methods, C59: `call.values` the finals in the schema's order, `call.arrays` the array block in its
declared order; flags MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN, `call.block` the query):
  q0 set(slot, key, data, indices, indptr, offsets, categories, category_offsets, mask; kind, shape, ordered,
     copy, release, release_context, code_base, missing_code, transpose) -> None
  q1 get(slot, key, take, code_base, missing_code, transpose) -> RESULT kind, data, indices, indptr, categories, mask,
     shape, ordered (an absent part: an empty int64 field)
  q2 keys(slot) -> RESULT keys (TEXT: the slot's element keys in order, "" first where the slot's own value is set)
  q3 describe(container, modalities) -> RESULT contents (JSON: the `contents` formats/single_cell_plan.mojo reads,
     under the container's slot names, single_cell_containers.json: what every front-end wrote by hand before)

CARE (AGENTS.md "Care"; Andrew 2026-12-23: no call inside a loop). Per call: one store lookup, the finals read once,
the element found through the container's index (a Dict made once per container at its first keyed call, kept in
step by set; never a scan per call). Nothing runs per value except the copies a caller asks for (get, copy=True) and
the one NUL check of a borrowed Arrow text column (a check that catches a wrong answer), each split across the
host's cores. read_h5ad's fields are moved in by position (`H5adRead.starts`), no lookup by name. State: the store,
one process slot by name (`MojolearnSingleCellDataStoreV1`): compiled into the C library only (its formats unit), so
a second library in the process has its own handles. No device code: the same entry on every column and mode (a
container holds host buffers; the operations that read it place them on their device)."""
from std.memory import unsafe_memcpy
from std.sys.info import size_of
from std.collections import Dict
from core.abi.abi_core import (
    MemberCall, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_CAN_PREDICT, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
    MEMBER_OP_EXPORT,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.saved_parts import MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK  # lane w776: a container's save, refused in words
from core.member_dtypes import (
    MEMBER_BOOL, MEMBER_I8, MEMBER_I16, MEMBER_DTYPE_MASK, MEMBER_ESTIMATOR, MEMBER_NONE, member_dtype_bytes,
    MEMBER_U16, MEMBER_U32, MEMBER_U64, MEMBER_F16,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_store import MemberStore
from core.admission_array import ADMIT_LAYOUT_COLUMN_MAJOR
from core.member_family_single_cell_data import MEMBER_FAMILY_SINGLE_CELL_DATA
from core.checked_size import checked_mul
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import (
    JsonDoc, JSON_TRUE, json_parse, json_member, json_string, json_kind, json_add_bool, json_add_int, json_add_float,
    json_add_string, json_add_array, json_add_object, json_push, json_put, json_write,
)
from core.result_array import ResultArray, RESULT_DTYPE_TEXT
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.py_str_repr import py_str_repr
from core.text_utf8 import text_utf8_values_end  # lane w669 / w669a: a list of str set as a column, read in one pass
from core.text_utf8 import text_utf8_first_invalid  # audit lane w669a: a NUL-ended uint8 column's bytes checked once
from core.text_column import text_column_admit  # audit lane w669a: an Arrow column's offsets and UTF-8, the one body
from formats.framework_tables_data import CONTAINERS_TABLE_JSON
from formats.h5ad_read import H5adRead

#: the family's number: its leaf core/member_family_single_cell_data.mojo (audit lane w630a: lane w622's form; was a
#: literal 80 here and a PASS3_FAMILIES row in tools/ops/gen_member_schema.py, now read from the leaf by the tools)
comptime SCD_FAMILY = MEMBER_FAMILY_SINGLE_CELL_DATA
comptime SCD_KIND_DATA = 0

# ---- the slots (module note, THE SLOTS)
comptime SCD_SLOT_X = 0
comptime SCD_SLOT_OBS = 1
comptime SCD_SLOT_VAR = 2
comptime SCD_SLOT_OBSM = 3
comptime SCD_SLOT_VARM = 4
comptime SCD_SLOT_OBSP = 5
comptime SCD_SLOT_VARP = 6
comptime SCD_SLOT_LAYERS = 7
comptime SCD_SLOT_UNS = 8
comptime SCD_SLOT_RAW_X = 9
comptime SCD_SLOT_RAW_VAR = 10
comptime SCD_SLOT_RAW_VARM = 11
comptime SCD_SLOT_COUNT = 12
comptime SCD_SLOT_WORDS = "X, obs, var, obsm, varm, obsp, varp, layers, uns, raw.X, raw.var, raw.varm"

# ---- the element kinds (AnnData's encoding-type words)
comptime SCD_ARRAY = 0
comptime SCD_NUMERIC_SCALAR = 1
comptime SCD_STRING_ARRAY = 2
comptime SCD_STRING = 3
comptime SCD_CSR = 4
comptime SCD_CSC = 5
comptime SCD_CATEGORICAL = 6
comptime SCD_NULLABLE_INTEGER = 7
comptime SCD_NULLABLE_BOOLEAN = 8
comptime SCD_NULLABLE_STRING = 9
comptime SCD_DICT = 10
comptime SCD_DATAFRAME = 11
comptime SCD_KIND_COUNT = 12

# ---- the queries
comptime SCD_Q_SET = 0
comptime SCD_Q_GET = 1
comptime SCD_Q_KEYS = 2
comptime SCD_Q_DESCRIBE = 3

# ---- the finals' positions (core/schema/single_cell_data.json, each method's params in order)
comptime _SET_SLOT = 0
comptime _SET_KEY = 1
comptime _SET_KIND = 2
comptime _SET_SHAPE = 3
comptime _SET_ORDERED = 4
comptime _SET_COPY = 5
comptime _SET_RELEASE = 6
comptime _SET_CONTEXT = 7
comptime _SET_CODE_BASE = 8
comptime _SET_MISSING_CODE = 9
comptime _SET_TRANSPOSE = 10
comptime _GET_SLOT = 0
comptime _GET_KEY = 1
comptime _GET_TAKE = 2
comptime _GET_CODE_BASE = 3
comptime _GET_MISSING_CODE = 4
comptime _GET_TRANSPOSE = 5
comptime _KEYS_SLOT = 0
comptime _DESCRIBE_CONTAINER = 0
comptime _DESCRIBE_MODALITIES = 1
# ---- the set's array block, in its declared order
comptime _A_DATA = 0
comptime _A_INDICES = 1
comptime _A_INDPTR = 2
comptime _A_OFFSETS = 3
comptime _A_CATEGORIES = 4
comptime _A_CATEGORY_OFFSETS = 5
comptime _A_MASK = 6

comptime _CAPABILITIES = MEMBER_CAN_PREDICT
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
#: a release callback: void (*)(void *) (core/interchange_out.mojo ExportCallback's form)
comptime ScdRelease = def(Int) thin abi("C") -> NoneType
#: the separator of the index's keys (slot word, unit separator, key: no key or slot word holds it)
comptime _KEY_JOIN = "\x1f"


def scd_slot_word(slot: Int) -> String:
    if slot == SCD_SLOT_X:
        return String("X")
    if slot == SCD_SLOT_OBS:
        return String("obs")
    if slot == SCD_SLOT_VAR:
        return String("var")
    if slot == SCD_SLOT_OBSM:
        return String("obsm")
    if slot == SCD_SLOT_VARM:
        return String("varm")
    if slot == SCD_SLOT_OBSP:
        return String("obsp")
    if slot == SCD_SLOT_VARP:
        return String("varp")
    if slot == SCD_SLOT_LAYERS:
        return String("layers")
    if slot == SCD_SLOT_UNS:
        return String("uns")
    if slot == SCD_SLOT_RAW_X:
        return String("raw.X")
    if slot == SCD_SLOT_RAW_VAR:
        return String("raw.var")
    return String("raw.varm")


def scd_slot_code(word: String) raises -> Int:
    """A slot word (module note, THE SLOTS) as its code; refused in words naming every slot. Once per call."""
    for s in range(SCD_SLOT_COUNT):  # small-loop(the twelve slot words, once per call)
        if scd_slot_word(s) == word:
            return s
    raise Error("ValueError: SingleCellData: slot must be one of " + String(SCD_SLOT_WORDS) + ", got "
        + py_str_repr(word))


def scd_kind_word(kind: Int) -> String:
    if kind == SCD_ARRAY:
        return String("array")
    if kind == SCD_NUMERIC_SCALAR:
        return String("numeric-scalar")
    if kind == SCD_STRING_ARRAY:
        return String("string-array")
    if kind == SCD_STRING:
        return String("string")
    if kind == SCD_CSR:
        return String("csr_matrix")
    if kind == SCD_CSC:
        return String("csc_matrix")
    if kind == SCD_CATEGORICAL:
        return String("categorical")
    if kind == SCD_NULLABLE_INTEGER:
        return String("nullable-integer")
    if kind == SCD_NULLABLE_BOOLEAN:
        return String("nullable-boolean")
    if kind == SCD_NULLABLE_STRING:
        return String("nullable-string-array")
    if kind == SCD_DICT:
        return String("dict")
    return String("dataframe")


def scd_kind_code(word: String) raises -> Int:
    for k in range(SCD_KIND_COUNT):  # small-loop(the twelve kind words, once per element)
        if scd_kind_word(k) == word:
            return k
    raise Error("ValueError: SingleCellData: kind must be one of array, numeric-scalar, string-array, string, "
        + "csr_matrix, csc_matrix, categorical, nullable-integer, nullable-boolean, nullable-string-array, dict, "
        + "dataframe, got " + py_str_repr(word))


def _is_text_kind(kind: Int) -> Bool:
    return kind == SCD_STRING_ARRAY or kind == SCD_STRING or kind == SCD_NULLABLE_STRING


def _is_sparse(kind: Int) -> Bool:
    return kind == SCD_CSR or kind == SCD_CSC


# ---------------------------------------------------------------------------------------------------- the parts

struct ScdBuf(Movable):
    """One part of an element (module note, AN ELEMENT). `field` describes it (dtype, rank, rows, cols, shape: the
    RESULT field it is read out as) and, OWNED, holds its bytes; BORROWED (`lent` != 0) `field.data` is empty and the
    bytes are the caller's at `lent`. `nbytes` the part's bytes (a TEXT part: its values' bytes as stored: NUL-ended,
    or the Arrow values' bytes when `offsets` is the caller's offsets array, `wide` int64)."""
    var field: ResultArray
    var lent: Int
    var nbytes: Int
    var offsets: Int
    var wide: Bool
    var present: Bool

    def __init__(out self):
        self.field = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
        self.lent = 0
        self.nbytes = 0
        self.offsets = 0
        self.wide = False
        self.present = False

    def address(self) -> Int:
        """The part's first byte (owned: its own bytes; borrowed: the caller's)."""
        if self.lent != 0:
            return self.lent
        return Int(self.field.data.unsafe_ptr())

    def count(self) -> Int:
        """The part's element count (a TEXT part: its value count)."""
        return self.field.count() if self.present else 0


def scd_owned(var field: ResultArray) -> ScdBuf:
    """An OWNED part over `field` (moved in, never copied)."""
    var b = ScdBuf()
    b.nbytes = field.byte_count()
    b.field = field^
    b.present = True
    return b^


def _described(dtype: Int, shape: List[Int]) -> ResultArray:
    """A field descriptor of `shape` in `dtype` with no bytes (a borrowed part's): rank len(shape), rows / cols as
    core/result_array.mojo `result_shaped` makes them."""
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for k in range(1, rank):  # small-loop(the part's axes: at most 8)
            cols *= shape[k]
    var f = ResultArray(String(""), dtype, rank, rows, cols, List[UInt8]())
    if rank > 2:
        f.shape = shape.copy()
    return f^


struct ScdElement(Movable):
    """One element (module note, AN ELEMENT). `live` False once taken (get(take=True)): kept in place so no position
    moves; `release` / `context` the caller's release of a set's borrowed parts (0: none, or owned)."""
    var slot: Int
    var key: String
    var kind: Int
    var live: Bool
    var shape: List[Int]
    var ordered: Bool
    var data: ScdBuf
    var indices: ScdBuf
    var indptr: ScdBuf
    var categories: ScdBuf
    var mask: ScdBuf
    var release: Int
    var context: Int

    def __init__(out self, slot: Int, var key: String, kind: Int):
        self.slot = slot
        self.key = key^
        self.kind = kind
        self.live = True
        self.shape = List[Int]()
        self.ordered = False
        self.data = ScdBuf()
        self.indices = ScdBuf()
        self.indptr = ScdBuf()
        self.categories = ScdBuf()
        self.mask = ScdBuf()
        self.release = 0
        self.context = 0


def _let_go(mut e: ScdElement):
    """The container lets element `e`'s borrowed parts go: the caller's release, EXACTLY ONCE (module note); the
    word is cleared first so no path calls it twice. Never raises."""
    var code = e.release
    e.release = 0
    if code != 0:
        var word = code
        var callback = Pointer(to=word).unsafe_bitcast[ScdRelease]()[]
        _ = word
        callback(e.context)


struct ScdState(Movable, Defaultable):
    """A container: its elements in the order read or first set, n_obs / n_vars / the raw width (-1 until an element
    states them), and the index (slot, key) -> position, made once at the first keyed call (`indexed`) and kept in
    step by every set after it."""
    var elements: List[ScdElement]
    var n_obs: Int
    var n_vars: Int
    var n_raw: Int
    var index: Dict[String, Int]
    var indexed: Bool

    def __init__(out self):
        self.elements = List[ScdElement]()
        self.n_obs = -1
        self.n_vars = -1
        self.n_raw = -1
        self.index = Dict[String, Int]()
        self.indexed = False


comptime _STORE = MemberStore[ScdState, "MojolearnSingleCellDataStoreV1", 1, "SINGLE_CELL_DATA"]
comptime _StatePtr = MutPointer[ScdState, MutUntrackedOrigin]


def _name(slot: Int, key: String) -> String:
    return scd_slot_word(slot) + _KEY_JOIN + key


def _find(mut s: ScdState, slot: Int, key: String) raises -> Int:
    """The live element (slot, key)'s position, or -1. The index is made here once per container (one pass over its
    elements), then read: one Dict lookup per call."""
    if not s.indexed:
        s.index = Dict[String, Int]()
        for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per container
            if s.elements[i].live:
                s.index[_name(s.elements[i].slot, s.elements[i].key)] = i
        s.indexed = True
    var name = _name(slot, key)
    if name not in s.index:
        return -1
    var at = s.index[name]
    if not s.elements[at].live:
        return -1
    return at


def _put(mut s: ScdState, var e: ScdElement) raises:
    """Element `e` into the container: in the place of a live element of its (slot, key), whose borrowed parts are let
    go once, else appended (a new column at the end of its frame's column order)."""
    var at = _find(s, e.slot, e.key)
    if at >= 0 and s.elements[at].kind == SCD_DATAFRAME and scd_takes_frames(e.slot):
        scd_drop_under(s, e.slot, e.key)  # a frame of obsm / varm goes with its columns
        at = -1
    if at >= 0:
        _let_go(s.elements[at])
        s.elements[at] = e^
        return
    var name = _name(e.slot, e.key)
    s.elements.append(e^)
    s.index[name] = len(s.elements) - 1


# ---------------------------------------------------------------------------------------------------- the shape rule

def _dims_refusal(slot: Int, key: String, what: String, want: Int, got: Int) -> Error:
    """AnnData's words for a dimension that does not match (anndata/_core/aligned_mapping.py, anndata.py)."""
    var shown = scd_slot_word(slot) + ("" if key.byte_length() == 0 else "['" + key + "']")
    return Error("ValueError: Value passed for key " + py_str_repr(key) + " is of incorrect shape. Values of "
        + scd_slot_word(slot) + " must match dimensions " + what + " of parent. Value had shape (" + String(got)
        + ",) while it should have had (" + String(want) + ",). (" + shown + ")")


def _fix(mut held: Int, got: Int, slot: Int, key: String, what: String) raises:
    """`held` fixed to `got` by the first element that states it, then required equal."""
    if held < 0:
        held = got
    elif held != got:
        raise _dims_refusal(slot, key, what, held, got)


def _rows_cols(e: ScdElement) -> Tuple[Int, Int]:
    """The element's rows and columns (a vector or text column: (count, 0); a scalar (0, 0))."""
    if len(e.shape) == 0:
        return (0, 0)
    if len(e.shape) == 1:
        return (e.shape[0], 0)
    return (e.shape[0], e.shape[1])


def _check_shape(mut s: ScdState, e: ScdElement) raises:
    """THE SHAPE RULE (module note) for element `e`: once per element, no read of a value. All or nothing (audit lane
    w630a): the dimensions are fixed on copies and stored only when every check passed, so a refused element (an obsp
    entry of two different extents, an X whose rows fit and columns do not) fixes none of them."""
    var n_obs = s.n_obs
    var n_vars = s.n_vars
    var n_raw = s.n_raw
    _check_dims(n_obs, n_vars, n_raw, e)
    s.n_obs = n_obs
    s.n_vars = n_vars
    s.n_raw = n_raw


def _check_dims(mut n_obs: Int, mut n_vars: Int, mut n_raw: Int, e: ScdElement) raises:
    """`_check_shape`'s body over copies of the container's three dimensions (no element value is read)."""
    if e.slot == SCD_SLOT_UNS:
        return
    var rc = _rows_cols(e)
    var rows = rc[0]
    var cols = rc[1]
    var matrix = len(e.shape) == 2
    if e.slot == SCD_SLOT_X or e.slot == SCD_SLOT_LAYERS:
        if not matrix:
            raise Error("ValueError: SingleCellData: " + scd_slot_word(e.slot) + " must be a two-dimensional array "
                + "or sparse matrix, got " + String(len(e.shape)) + " dimensions")
        _fix(n_obs, rows, e.slot, e.key, "0")
        _fix(n_vars, cols, e.slot, e.key, "1")
    elif e.slot == SCD_SLOT_RAW_X:
        if not matrix:
            raise Error("ValueError: SingleCellData: raw.X must be a two-dimensional array or sparse matrix")
        _fix(n_obs, rows, e.slot, e.key, "0")
        _fix(n_raw, cols, e.slot, e.key, "1")
    elif e.slot == SCD_SLOT_OBS:
        if len(e.shape) != 1:
            raise Error("ValueError: SingleCellData: an obs column or index is one-dimensional, got "
                + String(len(e.shape)) + " dimensions")
        _fix(n_obs, rows, e.slot, e.key, "0")
    elif e.slot == SCD_SLOT_VAR:
        if len(e.shape) != 1:
            raise Error("ValueError: SingleCellData: a var column or index is one-dimensional, got "
                + String(len(e.shape)) + " dimensions")
        _fix(n_vars, rows, e.slot, e.key, "0")
    elif e.slot == SCD_SLOT_RAW_VAR:
        if len(e.shape) != 1:
            raise Error("ValueError: SingleCellData: a raw.var column or index is one-dimensional")
        _fix(n_raw, rows, e.slot, e.key, "0")
    elif e.slot == SCD_SLOT_OBSM:
        if len(e.shape) < 1:
            raise Error("ValueError: SingleCellData: an obsm entry has at least one dimension")
        _fix(n_obs, rows, e.slot, e.key, "0")
    elif e.slot == SCD_SLOT_VARM:
        if len(e.shape) < 1:
            raise Error("ValueError: SingleCellData: a varm entry has at least one dimension")
        _fix(n_vars, rows, e.slot, e.key, "0")
    elif e.slot == SCD_SLOT_RAW_VARM:
        if len(e.shape) < 1:
            raise Error("ValueError: SingleCellData: a raw.varm entry has at least one dimension")
        _fix(n_raw, rows, e.slot, e.key, "0")
    elif e.slot == SCD_SLOT_OBSP:
        if not matrix:
            raise Error("ValueError: SingleCellData: an obsp entry is a two-dimensional array or sparse matrix")
        _fix(n_obs, rows, e.slot, e.key, "0")
        _fix(n_obs, cols, e.slot, e.key, "1")
    elif e.slot == SCD_SLOT_VARP:
        if not matrix:
            raise Error("ValueError: SingleCellData: a varp entry is a two-dimensional array or sparse matrix")
        _fix(n_vars, rows, e.slot, e.key, "0")
        _fix(n_vars, cols, e.slot, e.key, "1")


# ---------------------------------------------------------------------------------------------------- the call

struct _Arr(Copyable, Movable):
    """One array of the set's block: its address (0: not given), its dtype code and extents, and `copied`: the address
    is the core's conversion of the caller's array for this call (another dtype, layout or stride:
    MemberCall.array_copied, core/member_array_block.mojo THE LIFETIME RULE), which dies with the call, so it is never
    borrowed (audit lane w630a)."""
    var address: Int
    var dtype: Int
    var shape: List[Int]
    var copied: Bool
    var colmajor: Bool

    def __init__(out self):
        self.address = 0
        self.dtype = -1
        self.shape = List[Int]()
        self.copied = False
        self.colmajor = False

    def given(self) -> Bool:
        return self.address != 0

    def count(self) -> Int:
        var n = 1
        for k in range(len(self.shape)):  # small-loop(the array's axes: at most 8)
            n *= self.shape[k]
        return n


def _array(call: _CallPtr, i: Int, what: String) raises -> _Arr:
    """Array `i` of the call's block (C54 / C59: borrowed for the call; a set with copy=False keeps the address). A
    dense column-major matrix (the admission's ADMIT_LAYOUT_COLUMN_MAJOR: R's matrices, a Fortran-order NumPy array,
    taken by pointer) is marked `colmajor` and laid out in C order once at the set (`_numbers`; audit lane w630a: it
    was refused, so every R matrix was); any other layout bit is refused (a sparse descriptor: give a sparse matrix as
    data, indices and indptr). Its element type must be a number or bool. Once per array per call."""
    var a = _Arr()
    if i >= call[].array_count or call[].arrays == 0:
        return a^
    var address = _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if address == 0:
        return a^
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if call[].array_dtypes != 0 else MEMBER_F32
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) if call[].array_ranks != 0 else 0
    var layout = word & ~MEMBER_DTYPE_MASK
    if layout == ADMIT_LAYOUT_COLUMN_MAJOR and rank == 2:
        a.colmajor = True
    elif layout != 0:
        raise Error("TypeError: SingleCellData.set: " + what + " must be a dense array (row-major, or a column-major "
            + "matrix); give a sparse matrix as data, indices and indptr")
    var dtype = word & MEMBER_DTYPE_MASK
    # lane w669 (task L2 (A)): a TEXT entry (a list of str, every language's block form of one) is taken as `data` and
    # `categories` only (`_text_list`; the schema declares TEXT for those two, so the block admission refuses it for
    # any other array before this); two compares, once per array per call
    var text_part = dtype == RESULT_DTYPE_TEXT and (i == _A_DATA or i == _A_CATEGORIES)
    if (member_dtype_bytes(dtype) == 0 or (dtype == RESULT_DTYPE_TEXT and not text_part) or dtype == MEMBER_ESTIMATOR
            or dtype == MEMBER_NONE):
        raise Error("TypeError: SingleCellData.set: " + what + " has element type code " + String(dtype)
            + ", which is no number or bool")
    if rank > 0:
        var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])
        for k in range(rank):  # small-loop(the array's axes: at most 8)
            a.shape.append(Int(extents[unsafe_offset=k]))
    a.address = address
    a.dtype = dtype
    a.copied = call[].array_is_copy(i)  # (one bit test)
    return a^


def _value(call: _CallPtr, i: Int) raises -> MutPointer[SchemaValue, MutUntrackedOrigin]:
    """Final `i` in place (no copy). Valid for the call."""
    if i < 0 or i >= call[].value_count or call[].values == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a SingleCellData method reads its keywords by name: make the state with mojolearn_estimator_new_named")
    return MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=call[].values + i * size_of[SchemaValue]())


def _text(call: _CallPtr, i: Int, what: String) raises -> String:
    var p = _value(call, i)
    if p[].kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: SingleCellData: " + what + " must be a str")
    return p[].text.copy()


def _given(call: _CallPtr, i: Int) raises -> Bool:
    return _value(call, i)[].kind != SCHEMA_VALUE_NONE


def _flag(call: _CallPtr, i: Int, what: String) raises -> Bool:
    var p = _value(call, i)
    if p[].kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: SingleCellData: " + what + " must be a bool")
    return p[].integer != 0


def _word(call: _CallPtr, i: Int, what: String) raises -> Int:
    """An int final (a release pointer or its context: the C caller's address as an integer)."""
    var p = _value(call, i)
    if p[].kind == SCHEMA_VALUE_NONE:
        return 0
    if p[].kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: SingleCellData.set: " + what + " must be an int (an address, 0 for none)")
    return Int(p[].integer)


struct _CodeRule(Copyable, Movable):
    """How the caller's categorical codes count (module note, THE CALLER'S CONVENTIONS): `base` the first category's
    code, `missing` the missing value's code when `missing_given`. `plain`: the container's own form (from 0, no missing
    code given): the codes are taken, or answered, as they are."""
    var base: Int
    var missing: Int
    var missing_given: Bool

    def __init__(out self, base: Int, missing: Int, missing_given: Bool):
        self.base = base
        self.missing = missing
        self.missing_given = missing_given

    def plain(self) -> Bool:
        return self.base == 0 and not self.missing_given


def _code_rule(call: _CallPtr, base_at: Int, missing_at: Int, what: String) raises -> _CodeRule:
    """The call's code_base and missing_code finals (read once per call)."""
    var bp = _value(call, base_at)
    if bp[].kind != SCHEMA_VALUE_INT or (bp[].integer != 0 and bp[].integer != 1):
        raise Error("ValueError: SingleCellData." + what + ": code_base must be 0 or 1 (the code of the first category)")
    var mp = _value(call, missing_at)
    if mp[].kind == SCHEMA_VALUE_NONE:
        return _CodeRule(Int(bp[].integer), 0, False)
    if mp[].kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: SingleCellData." + what + ": missing_code must be an int or None")
    return _CodeRule(Int(bp[].integer), Int(mp[].integer), True)


# ---------------------------------------------------------------------------------------------------- text columns

@always_inline
def _char_start(address: Int, i: Int, n: Int) -> Int:
    """The first byte at or after `i` that is not a UTF-8 continuation byte (at most three further: no valid sequence
    has more), so a task of a split UTF-8 check starts and ends on a character (audit lane w669a)."""
    var p = _U8P(unsafe_from_address=address)
    var at = i
    while at < n and at < i + 3 and (Int(p[unsafe_offset=at]) & 0xC0) == 0x80:  # small-loop(at most 3 continuation bytes)
        at += 1
    return at


def _nul_count(address: Int, nbytes: Int) raises -> Int:
    """The value count of a NUL-ended TEXT form at `address`: its NUL bytes, the last byte a NUL, and the bytes checked
    as valid UTF-8 (core/text_utf8.mojo, THE TEXT RULE: a text is checked once where it enters the core; audit lane
    w669a: a column set in this form was kept and answered unchecked). One pass, split across the host's cores: each
    task counts its bytes' NULs and checks its range as UTF-8 from and to a character start (`_char_start`; a NUL is
    a character, so the values are checked as the one text they are back to back)."""
    if nbytes == 0:
        return 0
    var p = _U8P(unsafe_from_address=address)
    if p[unsafe_offset=nbytes - 1] != 0:
        raise Error("ValueError: SingleCellData.set: a text column without offsets is its values each followed by a "
            + "NUL byte; the last byte is not NUL")
    var tasks = max(host_predict_task_count_work(nbytes, nbytes), 1)
    var chunk = host_predict_chunk(nbytes, tasks)
    var counts = List[Int](length=2 * tasks, fill=0)  # [t] task t's NULs, [tasks + t] 1 when its range is not UTF-8
    var at = Int(counts.unsafe_ptr())

    def _task(t: Int) {imm address, imm nbytes, imm chunk, imm at, imm tasks}:
        var src = _U8P(unsafe_from_address=address)
        var n = 0
        for b in range(t * chunk, min(nbytes, t * chunk + chunk)):  # this task's bytes
            if src[unsafe_offset=b] == 0:
                n += 1
        _IntP(unsafe_from_address=at)[unsafe_offset=t] = n
        var lo = 0 if t == 0 else _char_start(address, min(nbytes, t * chunk), nbytes)
        var hi = nbytes if t * chunk + chunk >= nbytes else _char_start(address, t * chunk + chunk, nbytes)
        if hi > lo and text_utf8_first_invalid(address + lo, hi - lo) >= 0:
            _IntP(unsafe_from_address=at)[unsafe_offset=tasks + t] = 1

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)
    var total = 0
    for t in range(tasks):  # small-loop(the tasks' counts)
        total += counts[t]
        if counts[tasks + t] != 0:
            raise Error("ValueError: SingleCellData.set: a text column holds a value that is not valid UTF-8 (a text "
                + "column is UTF-8 bytes)")
    return total


def _offset_at(offsets: Int, wide: Bool, i: Int) -> Int:
    if wide:
        return Int(_I64P(unsafe_from_address=offsets)[unsafe_offset=i])
    return Int(_I32P(unsafe_from_address=offsets)[unsafe_offset=i])


def _arrow_text(bytes: _Arr, offsets: _Arr, what: String) raises -> ScdBuf:
    """A BORROWED Arrow text column (module note, TEXT COLUMNS): `bytes` U8, `offsets` int32 / int64 of count + 1
    nondecreasing values inside the bytes. Refused: a NUL byte among the values (one pass over them, split across the
    host's cores: the check that the TEXT form can carry them)."""
    if offsets.dtype != MEMBER_I32 and offsets.dtype != MEMBER_I64:
        raise Error("TypeError: SingleCellData.set: " + what + " offsets must be int32 or int64")
    if bytes.dtype != MEMBER_U8:
        raise Error("TypeError: SingleCellData.set: a text column's bytes are uint8 (" + what + ")")
    var n = offsets.count() - 1
    if n < 0:
        raise Error("ValueError: SingleCellData.set: " + what + " offsets hold count + 1 values; got none")
    var wide = offsets.dtype == MEMBER_I64
    var first = _offset_at(offsets.address, wide, 0)
    var last = _offset_at(offsets.address, wide, n)
    if first < 0 or last < first or last > bytes.count():
        raise Error("ValueError: SingleCellData.set: " + what + " offsets run from " + String(first) + " to "
            + String(last) + ", outside the " + String(bytes.count()) + " bytes")
    var span = last - first
    # audit lane w669a (THE TEXT RULE, core/text_utf8.mojo: a text is checked once where it enters the core): the
    # offsets non-decreasing and the values valid UTF-8, each starting on a character, by the ONE admission of an Arrow
    # text column (core/text_column.mojo `text_column_admit`, one parallel pass); was: only the first and last offsets
    # read, so a decreasing offset or a byte that is no UTF-8 was kept and answered. An empty column's bytes may be
    # NULL: no byte of it is read (every value is empty), so the offsets' own address stands in
    text_column_admit(bytes.address if bytes.address != 0 else offsets.address, offsets.address, 8 if wide else 4, n,
                      what)
    if span > 0:
        var base = bytes.address + first
        var tasks = max(host_predict_task_count_work(span, span), 1)
        var chunk = host_predict_chunk(span, tasks)
        var bad = List[Int](length=tasks, fill=0)
        var at = Int(bad.unsafe_ptr())

        def _task(t: Int) {imm base, imm span, imm chunk, imm at}:
            var src = _U8P(unsafe_from_address=base)
            for b in range(t * chunk, min(span, t * chunk + chunk)):  # this task's bytes
                if src[unsafe_offset=b] == 0:
                    _IntP(unsafe_from_address=at)[unsafe_offset=t] = 1
                    return

        if tasks <= 1:
            _task(0)
        else:
            host_parallelize(_task, tasks)
        for t in range(tasks):  # small-loop(the tasks' flags)
            if bad[t] != 0:
                raise Error("ValueError: SingleCellData.set: a value of " + what + " holds a NUL byte, which a text "
                    + "column cannot carry")
    var b = ScdBuf()
    var shape: List[Int] = [n]
    b.field = _described(RESULT_DTYPE_TEXT, shape)
    b.lent = bytes.address
    b.nbytes = span
    b.offsets = offsets.address
    b.wide = wide
    b.present = True
    return b^


def _nul_text(bytes: _Arr, what: String, stated: Int = -1) raises -> ScdBuf:
    """A BORROWED text column in the core's own TEXT form (each value NUL-ended, back to back). `stated` (lane w711: the
    set's shape=(count,), -1 not given): the caller's value count, which the bytes must hold: a value with a NUL of its
    own would read as two. One compare."""
    if bytes.dtype != MEMBER_U8:
        raise Error("TypeError: SingleCellData.set: a text column's bytes are uint8 (" + what + ")")
    var nbytes = bytes.count()
    var n = _nul_count(bytes.address, nbytes)
    if stated >= 0 and n != stated:
        raise Error("ValueError: SingleCellData.set: " + what + " holds " + String(n) + " NUL-ended values where its "
            + "shape states " + String(stated) + ": a value holds a NUL character, which a text column cannot carry")
    var b = ScdBuf()
    var shape: List[Int] = [n]
    b.field = _described(RESULT_DTYPE_TEXT, shape)
    b.lent = bytes.address
    b.nbytes = nbytes
    b.present = True
    return b^


def _element_word(what: String, slot: Int, key: String) -> String:
    """`what` of the element being set, for a refusal (audit lane w669a: the list-of-str refusals name the slot and the
    key): "data of obs['cell_type']", "data of obs's index". Built on a refusal only."""
    if key.byte_length() == 0:
        var matrix = slot == SCD_SLOT_X or slot == SCD_SLOT_RAW_X
        return what + " of " + scd_slot_word(slot) + ("" if matrix else "'s index")
    return what + " of " + scd_slot_word(slot) + "[" + py_str_repr(key) + "]"


#: the one-byte value every adapter writes for a missing text (capi MOJOLEARN_TEXT_NA, core/member_labels_types.mojo
#: MEMBER_LABELS_TEXT_NA); never UTF-8, so it is no text
comptime _TEXT_NA = 0xFF


def _text_list_refusal(what: String, slot: Int, key: String, offset: Int) -> Error:
    """THE ONE REFUSAL of a list of str whose byte `offset` (of the values and their NULs, from 0) begins no UTF-8,
    with a missing value in the list or none (lane w724: `_text_list_missing`, which a list whose bad byte is 0xFF
    reaches too, had words of its own). Reached only on a refusal."""
    return Error("ValueError: SingleCellData.set: " + _element_word(what, slot, key) + " holds a value that is no str "
        + "or is not valid UTF-8 (byte " + String(offset) + "); a text column holds str values")


def _text_list_missing(a: _Arr, count: Int, limit: Int, what: String, slot: Int, key: String,
                       mut missing: List[UInt8]) raises -> ScdBuf:
    """`_text_list` of a list that holds a missing value (module note, TEXT COLUMNS): the values owned in the TEXT form,
    a missing one the empty text, `missing` one byte a value (1 missing). Any other byte that is no UTF-8 is refused as
    `_text_list` refuses it. Reached only from its refusal path: a list with no missing value never pays it. Serial by
    nature: value k starts after value k - 1's NUL."""
    var p = _U8P(unsafe_from_address=a.address)
    var bound = limit if limit >= 0 else Int.MAX
    missing = List[UInt8](length=count, fill=UInt8(0))
    var holes = List[Int]()  # the byte offset of each missing value's mark
    var at = 0
    for k in range(count):  # this column's values, once per set
        var end = at
        while end < bound and p[unsafe_offset=end] != 0:  # one value's bytes
            end += 1
        if end >= bound:
            raise Error("ValueError: SingleCellData.set: " + _element_word(what, slot, key) + " holds fewer than its "
                + String(count) + " NUL-ended values in its " + String(limit) + " bytes")
        if end == at + 1 and Int(p[unsafe_offset=at]) == _TEXT_NA:
            missing[k] = UInt8(1)
            holes.append(at)
        else:
            var first = text_utf8_first_invalid(a.address + at, end - at)
            if first >= 0:
                raise _text_list_refusal(what, slot, key, at + first)
        at = end + 1
    # the bytes without the marks (each missing value's NUL stays: the empty text): one block copy per run between them
    var bytes = List[UInt8](unsafe_uninit_length=at - len(holes))  # every byte is written below
    var dst = Int(bytes.unsafe_ptr())
    var from_at = 0
    for h in range(len(holes)):  # over the missing values
        _copy_bytes(dst + from_at - h, a.address + from_at, holes[h] - from_at)
        from_at = holes[h] + 1
    _copy_bytes(dst + from_at - len(holes), a.address + from_at, at - from_at)
    _ = len(bytes)  # written through `dst` above
    return scd_owned(ResultArray(String(""), RESULT_DTYPE_TEXT, 1, count, 0, bytes^))


def _text_list_whole(a: _Arr, what: String, slot: Int, key: String) raises -> ScdBuf:
    """`_text_list` where no value may be missing: a frame's index, a categorical's categories."""
    var missing = List[UInt8]()
    var b = _text_list(a, what, slot, key, missing)
    if len(missing) != 0:
        raise Error("ValueError: SingleCellData.set: " + _element_word(what, slot, key) + " holds a missing value; an "
            + "index and a categorical's categories hold none")
    return b^


def _text_list(a: _Arr, what: String, slot: Int, key: String, mut missing: List[UInt8]) raises -> ScdBuf:
    """A text column given as a LIST OF STR (lane w669, task L2 (A); module note, TEXT COLUMNS): the array block's TEXT
    entry, the form every language's adapter already sends its list of str in wherever an array is given (Python's
    list, C++'s std::vector<std::string>, Go's Labels, Rust's and Julia's string vectors, R's character vector,
    MATLAB's cell array of text, Lean's Array String, Mojo's List[String]): each value's UTF-8 followed by one NUL
    byte, back to back, rank 1 [count] (or rank 2 [count, bytes], or [count, 1]). Made an OWNED part, ALWAYS copied once,
    whatever `copy` says (the adapter's packed buffer lives for the call only): the TEXT form read_h5ad's string
    columns are held in, so a column set from a list and one read from a file are the same element.

    ONE serial pass finds the bytes' end AND checks them as UTF-8 (core/text_utf8.mojo `text_utf8_values_end`: the end
    of value k is known only after value k - 1's NUL, and a rank-1 TEXT entry carries no byte count: serial by nature;
    audit lane w669a: was a pass to the end, then a second pass for the UTF-8 check), then one copy split across the
    host's cores. The adapters' marks for a missing value and for a value that is no str (a leading byte 0xFF / 0xFE)
    are never UTF-8: a list holding a missing value is read by `_text_list_missing` (lane w711: `missing` one byte a
    value; empty when none is missing, the common list, which pays nothing for it); a value that is no str is refused
    here in words naming the slot and key, never stored. A value holding a NUL: a rank-1 list
    cannot show it (the core reads `count` values and every adapter refuses such a value where it packs the list); a
    rank-2 [values, bytes] one whose bytes hold more values than `count` is refused here. Once per set of a text part.
    The cost against the Arrow form (U8 bytes with offsets), for n values of mean length L: this form is n * (L + 1)
    bytes in one adapter buffer (no padding in any language), the Arrow form n * L bytes plus 4 or 8 * (n + 1) of
    offsets in two; both are copied once here (the adapter's buffer lives for the call only); this form pays the one
    serial read above where the Arrow form pays an offsets check, so it stays every adapter's list-of-str form."""
    # THE LAYOUT of a TEXT array (capi/mojolearn_core.h; core/function_call.mojo reads a function's the same way): rank
    # 1 [values], or rank 2 [values, bytes] (its byte count bounds the read) or the labels' [values, 1]. ([1, 1] is
    # read unbounded: as one value of the labels' form or as one empty value in its one byte, the same answer)
    if len(a.shape) != 1 and len(a.shape) != 2:
        raise Error("ValueError: SingleCellData.set: " + _element_word(what, slot, key) + " is a list of texts of "
            + String(len(a.shape)) + " dimensions; a text column is one-dimensional")
    var count = a.shape[0]
    var limit = a.shape[1] if len(a.shape) == 2 and a.shape[1] > 1 and a.shape[1] >= a.shape[0] else -1
    var bad = -1
    var nbytes = text_utf8_values_end(a.address, count, limit, bad)
    if bad >= 0:
        if Int(_U8P(unsafe_from_address=a.address)[unsafe_offset=bad]) == _TEXT_NA:  # (the refusal path only: one byte read)
            return _text_list_missing(a, count, limit, what, slot, key, missing)
        raise _text_list_refusal(what, slot, key, bad)
    if nbytes < 0:
        raise Error("ValueError: SingleCellData.set: " + _element_word(what, slot, key) + " holds fewer than its "
            + String(count) + " NUL-ended values in its " + String(limit) + " bytes")
    if limit >= 0 and nbytes != limit:
        raise Error("ValueError: SingleCellData.set: " + _element_word(what, slot, key) + " holds more NUL bytes than "
            + "its " + String(count) + " values: a value holds a NUL, which a text column cannot carry (every TEXT "
            + "answer of get ends a value at its NUL)")
    var bytes = List[UInt8](unsafe_uninit_length=nbytes)  # every byte is written below
    _copy_bytes(Int(bytes.unsafe_ptr()), a.address, nbytes)
    _ = len(bytes)  # written through its address above
    return scd_owned(ResultArray(String(""), RESULT_DTYPE_TEXT, 1, count, 0, bytes^))


def _numbers(a: _Arr) -> ScdBuf:
    """A BORROWED numeric part: the caller's array as it is (its dtype, its shape); a column-major matrix an OWNED part
    in C order (`_c_order`, one pass: the container's parts are row-major)."""
    if a.colmajor:
        return _c_order(a)
    var b = ScdBuf()
    b.field = _described(a.dtype, a.shape)
    b.lent = a.address
    b.nbytes = a.count() * member_dtype_bytes(a.dtype)
    b.present = True
    return b^


def _c_order(a: _Arr) -> ScdBuf:
    """A column-major (rows, cols) matrix as an OWNED row-major part: element (i, j) from src[j * rows + i] to
    dst[i * cols + j], split by rows across the host's cores (the one copy the layout needs; the element width chosen
    once per task, never per element). Audit lane w630a."""
    var rows = a.shape[0]
    var cols = a.shape[1]
    var width = member_dtype_bytes(a.dtype)
    var n = rows * cols
    var bytes = List[UInt8](unsafe_uninit_length=max(n * width, 8))  # every element is written below
    if n > 0:
        var dst = Int(bytes.unsafe_ptr())
        var src = a.address
        var tasks = max(host_predict_task_count_work(rows, n), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def _task(t: Int) {imm dst, imm src, imm rows, imm cols, imm width, imm chunk}:
            var lo = t * chunk
            var hi = min(rows, lo + chunk)
            if width == 8:
                var d8 = _I64P(unsafe_from_address=dst)
                var s8 = _I64P(unsafe_from_address=src)
                for i in range(lo, hi):  # this task's rows
                    for j in range(cols):  # one row's elements
                        d8[unsafe_offset=i * cols + j] = s8[unsafe_offset=j * rows + i]
            elif width == 4:
                var d4 = _I32P(unsafe_from_address=dst)
                var s4 = _I32P(unsafe_from_address=src)
                for i in range(lo, hi):  # this task's rows
                    for j in range(cols):  # one row's elements
                        d4[unsafe_offset=i * cols + j] = s4[unsafe_offset=j * rows + i]
            elif width == 2:
                var d2 = MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=dst)
                var s2 = MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=src)
                for i in range(lo, hi):  # this task's rows
                    for j in range(cols):  # one row's elements
                        d2[unsafe_offset=i * cols + j] = s2[unsafe_offset=j * rows + i]
            else:
                # one byte, or any other width byte by byte
                var d1 = _U8P(unsafe_from_address=dst)
                var s1 = _U8P(unsafe_from_address=src)
                for i in range(lo, hi):  # this task's rows
                    for j in range(cols):  # one row's elements
                        for b in range(width):  # small-loop(one element's bytes)
                            d1[unsafe_offset=(i * cols + j) * width + b] = s1[unsafe_offset=(j * rows + i) * width + b]

        if tasks <= 1:
            _task(0)
        else:
            host_parallelize(_task, tasks)
    _ = len(bytes)  # written through `dst` above
    var f = _described(a.dtype, a.shape)
    f.data = bytes^
    return scd_owned(f^)


def _transpose_view(mut a: _Arr):
    """The caller's matrix `a` read as its transpose (module note, `transpose`): the extents exchanged and the order with
    them, the same bytes: a column-major (genes, cells) matrix is the C-order (cells, genes) one in place; a C-order one
    becomes column-major, laid out in C order once by `_numbers`. Nothing is read."""
    var rows = a.shape[0]
    a.shape[0] = a.shape[1]
    a.shape[1] = rows
    a.colmajor = not a.colmajor


# ---------------------------------------------------------------------------------------------------- categorical codes

@always_inline
def _codes_in_rows[D: DType](lo: Int, hi: Int, src: Int, dst: Int, base: Int, missing: Int, missing_given: Bool,
                             categories: Int) -> Int:
    """One task's codes from the caller's convention into the container's (from 0, -1 missing), in their own dtype; the
    first item whose code names no category, -1 none (`_codes_in`)."""
    var s = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=src)
    var d = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
    for i in range(lo, hi):  # this task's cells
        var c = Int(s[unsafe_offset=i])
        if (c == missing) if missing_given else (c < base):
            d[unsafe_offset=i] = Scalar[D](-1)
            continue
        c -= base
        if c < 0 or c >= categories:
            return i
        d[unsafe_offset=i] = Scalar[D](c)
    return -1


def _codes_in(a: _Arr, rule: _CodeRule, categories: Int, shown: String) raises -> ScdBuf:
    """A categorical's codes given in the caller's convention (module note, THE CALLER'S CONVENTIONS) as an OWNED part in
    the container's: from 0, -1 missing, in the caller's dtype. One pass split across the host's cores, the dtype chosen
    once outside it; it is the copy the set makes, so nothing is copied twice. A code that names no category is refused
    naming its item. Never reached for the container's own form (`_CodeRule.plain`)."""
    var n = a.count()
    var width = member_dtype_bytes(a.dtype)
    var bytes = List[UInt8](unsafe_uninit_length=max(n * width, 8))  # every code is written below
    var dst = Int(bytes.unsafe_ptr())
    var src = a.address
    var dtype = a.dtype
    var base = rule.base
    var missing = rule.missing
    var given = rule.missing_given
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(max(1, n), tasks)
    var bad = List[Int](length=tasks, fill=-1)
    var at = Int(bad.unsafe_ptr())

    def _task(t: Int) {imm src, imm dst, imm dtype, imm base, imm missing, imm given, imm categories, imm n, imm chunk,
                       imm at}:
        var lo = t * chunk
        var hi = min(n, lo + chunk)
        var found: Int
        if dtype == MEMBER_I8:
            found = _codes_in_rows[DType.int8](lo, hi, src, dst, base, missing, given, categories)
        elif dtype == MEMBER_I16:
            found = _codes_in_rows[DType.int16](lo, hi, src, dst, base, missing, given, categories)
        elif dtype == MEMBER_I32:
            found = _codes_in_rows[DType.int32](lo, hi, src, dst, base, missing, given, categories)
        else:
            found = _codes_in_rows[DType.int64](lo, hi, src, dst, base, missing, given, categories)
        _IntP(unsafe_from_address=at)[unsafe_offset=t] = found

    if n > 0:
        if tasks <= 1:
            _task(0)
        else:
            host_parallelize(_task, tasks)
    _ = len(bytes)  # written through `dst` above
    for t in range(tasks):  # small-loop(the tasks' marks)
        if bad[t] >= 0:
            raise Error("ValueError: SingleCellData.set: item " + String(bad[t] + 1) + " of " + shown + " is a code that "
                + "names none of the " + String(categories) + " categories (code_base " + String(base) + ")")
    var f = _described(dtype, a.shape)
    f.data = bytes^
    return scd_owned(f^)


@always_inline
def _codes_out_rows[D: DType](lo: Int, hi: Int, src: Int, dst: Int, base: Int, missing: Int32):
    """One task's codes into the caller's convention, as int32 (`_codes_out`)."""
    var s = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=src)
    var d = _I32P(unsafe_from_address=dst)
    for i in range(lo, hi):  # this task's cells
        var c = Int(s[unsafe_offset=i])
        d[unsafe_offset=i] = missing if c < 0 else Int32(c + base)


def _codes_out(b: ScdBuf, var name: String, rule: _CodeRule) raises -> ResultArray:
    """A categorical's codes in the caller's convention as an int32 RESULT field (module note): one pass split across the
    host's cores, in place of the copy a read out makes, the dtype chosen once outside it."""
    var n = b.count()
    var dtype = b.field.dtype
    if dtype != MEMBER_I8 and dtype != MEMBER_I16 and dtype != MEMBER_I32 and dtype != MEMBER_I64 and dtype != MEMBER_U8:
        raise Error("TypeError: SingleCellData.get: the codes are not integers")
    var missing = rule.missing if rule.missing_given else rule.base - 1
    if missing < -2147483648 or missing > 2147483647:
        raise Error("ValueError: SingleCellData.get: missing_code must be an int32, got " + String(missing))
    var word = Int32(missing)
    var base = rule.base
    var bytes = List[UInt8](unsafe_uninit_length=max(n * 4, 8))  # every code is written below
    var dst = Int(bytes.unsafe_ptr())
    var src = b.address()
    var tasks = max(host_predict_task_count_work(n, n), 1)
    var chunk = host_predict_chunk(max(1, n), tasks)

    def _task(t: Int) {imm src, imm dst, imm dtype, imm base, imm word, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(n, lo + chunk)
        if dtype == MEMBER_I8:
            _codes_out_rows[DType.int8](lo, hi, src, dst, base, word)
        elif dtype == MEMBER_I16:
            _codes_out_rows[DType.int16](lo, hi, src, dst, base, word)
        elif dtype == MEMBER_I32:
            _codes_out_rows[DType.int32](lo, hi, src, dst, base, word)
        elif dtype == MEMBER_I64:
            _codes_out_rows[DType.int64](lo, hi, src, dst, base, word)
        else:
            _codes_out_rows[DType.uint8](lo, hi, src, dst, base, word)

    if n > 0:
        if tasks <= 1:
            _task(0)
        else:
            host_parallelize(_task, tasks)
    _ = len(bytes)  # written through `dst` above
    return ResultArray(name^, MEMBER_I32, 1, n, 0, bytes^)


# ---------------------------------------------------------------------------------------------------- read out

def _empty(var name: String) -> ResultArray:
    """An absent part: an int64 field of no element."""
    return ResultArray(name^, MEMBER_I64, 1, 0, 0, List[UInt8]())


def _copy_bytes(dst: Int, src: Int, n: Int):
    """`n` bytes from `src` to `dst`, split across the host's cores past the grain (a copy a caller asked for)."""
    if n <= 0:
        return
    var tasks = max(host_predict_task_count_work(n, n // 8), 1)
    var chunk = host_predict_chunk(n, tasks)

    def _task(t: Int) {imm dst, imm src, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(n, lo + chunk)
        if hi > lo:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + lo), src=_U8P(unsafe_from_address=src + lo),
                          count=hi - lo)

    if tasks <= 1:
        _task(0)
    else:
        host_parallelize(_task, tasks)


def _arrow_out(b: ScdBuf, var name: String) -> ResultArray:
    """A borrowed Arrow text column as the RESULT's NUL-ended TEXT: value i's bytes land at (its offset - the first
    offset) + i, then its NUL: no scan, each task its values."""
    var n = b.field.rows
    var total = b.nbytes + n
    var bytes = List[UInt8](unsafe_uninit_length=total)  # every byte is written below
    if n > 0:
        var dst = Int(bytes.unsafe_ptr())
        var src = b.lent
        var offsets = b.offsets
        var wide = b.wide
        var first = _offset_at(offsets, wide, 0)
        var tasks = max(host_predict_task_count_work(n, total), 1)
        var chunk = host_predict_chunk(n, tasks)

        def _task(t: Int) {imm dst, imm src, imm offsets, imm wide, imm first, imm n, imm chunk}:
            for i in range(t * chunk, min(n, t * chunk + chunk)):  # this task's values
                var lo = _offset_at(offsets, wide, i)
                var hi = _offset_at(offsets, wide, i + 1)
                var at = dst + (lo - first) + i
                if hi > lo:
                    unsafe_memcpy(dest=_U8P(unsafe_from_address=at), src=_U8P(unsafe_from_address=src + lo),
                                  count=hi - lo)
                _U8P(unsafe_from_address=at + (hi - lo))[] = 0

        if tasks <= 1:
            _task(0)
        else:
            host_parallelize(_task, tasks)
    _ = len(bytes)  # written through `dst` above
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, n, 0, bytes^)


def _read_out(mut b: ScdBuf, var name: String, take: Bool) -> ResultArray:
    """Part `b` as the RESULT field `name` (module note, A PART READ OUT): owned and taken, moved (no copy); owned,
    copied once; borrowed, copied once (an Arrow text column written as the NUL-ended TEXT)."""
    if not b.present:
        return _empty(name^)
    if b.lent == 0:
        if take:
            var moved = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
            swap(moved, b.field)
            b.present = False
            moved.name = name^
            return moved^
        var copied = b.field.copy()
        copied.name = name^
        return copied^
    if b.offsets != 0:
        return _arrow_out(b, name^)
    var n = b.nbytes
    var bytes = List[UInt8](unsafe_uninit_length=n if b.field.dtype == RESULT_DTYPE_TEXT else max(n, 8))
    _copy_bytes(Int(bytes.unsafe_ptr()), b.lent, n)
    _ = len(bytes)  # written through its address above
    var f = ResultArray(name^, b.field.dtype, b.field.rank, b.field.rows, b.field.cols, bytes^)
    f.shape = b.field.shape.copy()
    return f^


def _owned_copy(mut b: ScdBuf):
    """copy=True: part `b` made the container's own (one copy of the caller's bytes, as a read out makes it)."""
    if not b.present or b.lent == 0:
        return
    var f = _read_out(b, String(""), False)
    b = scd_owned(f^)


def _text_field(var name: String, items: List[String]) -> ResultArray:
    """A TEXT field of `items` (each NUL-ended)."""
    var total = 0
    for i in range(len(items)):  # small-loop(a slot's keys: one per element, once per keys call)
        total += items[i].byte_length() + 1
    var bytes = List[UInt8](capacity=total)
    for i in range(len(items)):  # small-loop(a slot's keys)
        var view = items[i].as_bytes()
        for k in range(len(view)):  # small-loop(one key's bytes)
            bytes.append(view[k])
        bytes.append(UInt8(0))
    return ResultArray(name^, RESULT_DTYPE_TEXT, 1, len(items), 0, bytes^)


def _int_field(var name: String, values: List[Int], scalar: Bool) -> ResultArray:
    var bytes = List[UInt8](length=max(len(values), 1) * 8, fill=UInt8(0))
    var p = _I64P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a shape's extents)
        p[unsafe_offset=i] = Int64(values[i])
    if scalar:
        return ResultArray(name^, MEMBER_I64, 0, 1, 0, bytes^)
    return ResultArray(name^, MEMBER_I64, 1, len(values), 0, bytes^)


def _sink(call: _CallPtr) raises -> MutPointer[List[ResultArray], MutUntrackedOrigin]:
    if call[].result_sink == 0:
        raise Error("mojolearn: internal error (please report it): a SingleCellData method answers in a RESULT; the call kept none")
    return MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=call[].result_sink)


# ---------------------------------------------------------------------------------------------------- set

def _shape_pair(call: _CallPtr) raises -> List[Int]:
    """The set's `shape` as (rows, columns), two nonnegative ints (a sparse matrix's; lane w657a: or a flat dense
    array's), refused in words otherwise. Once per set."""
    var sv = _value(call, _SET_SHAPE)
    if (sv[].kind != SCHEMA_VALUE_NUMBERS and sv[].kind != SCHEMA_VALUE_ARRAY) or len(sv[].numbers) != 2:
        raise Error("TypeError: SingleCellData.set: shape must be a tuple of two ints (rows, columns)")
    var rows = Int(sv[].numbers[0])
    var cols = Int(sv[].numbers[1])
    if rows < 0 or cols < 0 or Float64(rows) != sv[].numbers[0] or Float64(cols) != sv[].numbers[1]:
        raise Error("ValueError: SingleCellData.set: shape must be two nonnegative ints, got ("
            + String(sv[].numbers[0]) + ", " + String(sv[].numbers[1]) + ")")
    var pair: List[Int] = [rows, cols]
    return pair^


def _stated_count(call: _CallPtr) raises -> Int:
    """The value count a text column's `shape=(count,)` states (lane w711), -1 when no shape is given. Once per set."""
    if not _given(call, _SET_SHAPE):
        return -1
    var sv = _value(call, _SET_SHAPE)
    if (sv[].kind != SCHEMA_VALUE_NUMBERS and sv[].kind != SCHEMA_VALUE_ARRAY) or len(sv[].numbers) != 1:
        raise Error("TypeError: SingleCellData.set: a text column's shape is a tuple of one int (its value count)")
    var count = Int(sv[].numbers[0])
    if count < 0 or Float64(count) != sv[].numbers[0]:
        raise Error("ValueError: SingleCellData.set: a text column's shape must be one nonnegative int, got ("
            + String(sv[].numbers[0]) + ",)")
    return count


def _set(s: _StatePtr, call: _CallPtr) raises:
    """q0 set (module note): the element built from the caller's arrays (BORROWED: their addresses kept, no copy),
    its kind given or stated by the parts given, the shape rule checked, then put in place."""
    var slot = scd_slot_code(_text(call, _SET_SLOT, "slot"))
    var key = _text(call, _SET_KEY, "key")
    var data = _array(call, _A_DATA, "data")
    var indices = _array(call, _A_INDICES, "indices")
    var indptr = _array(call, _A_INDPTR, "indptr")
    var offsets = _array(call, _A_OFFSETS, "offsets")
    var categories = _array(call, _A_CATEGORIES, "categories")
    var category_offsets = _array(call, _A_CATEGORY_OFFSETS, "category_offsets")
    var mask = _array(call, _A_MASK, "mask")
    if not data.given():
        raise Error("TypeError: SingleCellData.set() missing 1 required positional argument: 'data'")
    # the kind: given, else stated by the parts given (one rule, read once)
    var kind: Int
    if _given(call, _SET_KIND):
        kind = scd_kind_code(_text(call, _SET_KIND, "kind"))
    elif indptr.given():
        kind = SCD_CSR
    elif categories.given():
        kind = SCD_CATEGORICAL
    elif mask.given():
        kind = SCD_NULLABLE_STRING if (offsets.given() or data.dtype == RESULT_DTYPE_TEXT) else (
            SCD_NULLABLE_BOOLEAN if data.dtype == MEMBER_BOOL else SCD_NULLABLE_INTEGER)
    elif offsets.given() or data.dtype == RESULT_DTYPE_TEXT:
        # (lane w669: a list of str, the block's TEXT entry, is a text column too)
        kind = SCD_STRING_ARRAY
    elif len(data.shape) == 0:
        kind = SCD_NUMERIC_SCALAR
    else:
        kind = SCD_ARRAY
    if kind == SCD_DICT:
        # lane w657 (task L9): an EMPTY dict of uns (Squidpy's uns['spatial'] = {'library': {}}, whose presence a
        # workflow step reads) is set as a group of no members: its `data` is not read (give an empty array); a dict
        # with members is the group of its members' keys
        if slot != SCD_SLOT_UNS or key.byte_length() == 0:
            raise Error("ValueError: SingleCellData.set: a dict is the group of its members' keys ('a/b' under uns): "
                + "set the members (kind 'dict' sets an empty dict of uns)")
        _put(s[], ScdElement(SCD_SLOT_UNS, key.copy(), SCD_DICT))
        return
    if kind == SCD_DATAFRAME and slot != SCD_SLOT_UNS and not scd_takes_frames(slot):
        raise Error("ValueError: SingleCellData.set: kind 'dataframe' is a data frame stored in uns, obsm, varm or raw.varm; "
            + "obs and var are the container's frames (set their columns)")
    var listed = data.dtype == RESULT_DTYPE_TEXT  # lane w669: data given as a list of str (`_text_list`)
    if listed and not (_is_text_kind(kind) or kind == SCD_DATAFRAME):
        raise Error("TypeError: SingleCellData.set: data is a list of str, which is a text column (kind 'string-array', "
            + "'string', 'nullable-string-array', or a categorical's categories), not kind "
            + py_str_repr(scd_kind_word(kind)))
    if listed and offsets.given():
        raise Error("TypeError: SingleCellData.set: offsets go with a text column given as its uint8 bytes; a list "
            + "of str is given alone")
    var frame = slot == SCD_SLOT_OBS or slot == SCD_SLOT_VAR or slot == SCD_SLOT_RAW_VAR
    if (slot == SCD_SLOT_X or slot == SCD_SLOT_RAW_X) and key.byte_length() != 0:
        raise Error("ValueError: SingleCellData.set: " + scd_slot_word(slot) + " holds one matrix: its key is '', got "
            + py_str_repr(key))
    if not frame and slot != SCD_SLOT_X and slot != SCD_SLOT_RAW_X and key.byte_length() == 0:
        raise Error("ValueError: SingleCellData.set: an element of " + scd_slot_word(slot) + " needs a key")
    var e = ScdElement(slot, key.copy(), kind)
    e.ordered = _flag(call, _SET_ORDERED, "ordered")
    # lane w711 (module note, THE CALLER'S CONVENTIONS): read once per set; the defaults change nothing below
    var rule = _code_rule(call, _SET_CODE_BASE, _SET_MISSING_CODE, "set")
    if not rule.plain() and kind != SCD_CATEGORICAL:
        raise Error("TypeError: SingleCellData.set: code_base and missing_code go with a categorical's codes, not kind "
            + py_str_repr(scd_kind_word(kind)))
    var transpose = _flag(call, _SET_TRANSPOSE, "transpose")
    if transpose and not (_is_sparse(kind) or kind == SCD_ARRAY):
        raise Error("TypeError: SingleCellData.set: transpose goes with a matrix, not kind "
            + py_str_repr(scd_kind_word(kind)))
    if _is_sparse(kind):
        if not indices.given() or not indptr.given():
            raise Error("TypeError: SingleCellData.set: a sparse matrix needs data, indices and indptr")
        if (indices.dtype != MEMBER_I32 and indices.dtype != MEMBER_I64) or (
                indptr.dtype != MEMBER_I32 and indptr.dtype != MEMBER_I64):
            raise Error("TypeError: SingleCellData.set: a sparse matrix's indices and indptr are int32 or int64")
        if not _given(call, _SET_SHAPE):
            raise Error("TypeError: SingleCellData.set: a sparse matrix needs its shape (rows, columns)")
        var pair = _shape_pair(call)
        var rows = pair[0]
        var cols = pair[1]
        var major = rows if kind == SCD_CSR else cols
        if indptr.count() != major + 1:
            raise Error("ValueError: index pointer size " + String(indptr.count()) + " should be " + String(major + 1))
        if indices.count() != data.count():
            raise Error("ValueError: indices and data should have the same size")
        e.shape = [rows, cols]
        if transpose:
            # the same three arrays are the transpose's in the other layout: nothing is read or moved
            e.shape = [cols, rows]
            e.kind = SCD_CSC if kind == SCD_CSR else SCD_CSR
        e.data = _numbers(data)
        e.indices = _numbers(indices)
        e.indptr = _numbers(indptr)
    elif _is_text_kind(kind):
        if listed:
            # lane w669: a list of str, owned (one copy); lane w711: `missing` its missing values (none: empty)
            var missing = List[UInt8]()
            e.data = _text_list(data, "data", slot, key, missing)
            if len(missing) != 0:
                var stated_kind = _given(call, _SET_KIND)
                if (stated_kind and kind != SCD_NULLABLE_STRING) or mask.given() or (frame and key.byte_length() == 0):
                    raise Error("ValueError: SingleCellData.set: " + _element_word("data", slot, key) + " holds a missing "
                        + "value: a column with missing values is kind 'nullable-string-array' (kind None says so by "
                        + "itself) given without a mask; an index and a string hold none")
                kind = SCD_NULLABLE_STRING
                e.kind = kind
                var values = len(missing)
                e.mask = scd_owned(ResultArray(String(""), MEMBER_BOOL, 1, values, 0, missing^))
        else:
            e.data = _arrow_text(data, offsets, "data") if offsets.given() else _nul_text(data, "data",
                                                                                          _stated_count(call))
        if kind == SCD_STRING and e.data.count() != 1:
            raise Error("ValueError: SingleCellData.set: kind 'string' holds one value, got " + String(e.data.count()))
        if kind != SCD_STRING:
            e.shape.append(e.data.count())
    elif kind == SCD_DATAFRAME and (offsets.given() or data.dtype == MEMBER_U8 or listed):
        # a data frame in uns: data its index, text here as a frame's index read from a file is (audit lane w630a:
        # was kept as uint8 numbers, so get answered a set frame's index as bytes and a read one's as text)
        if listed:
            e.data = _text_list_whole(data, "data", slot, key)
        else:
            e.data = _arrow_text(data, offsets, "data") if offsets.given() else _nul_text(data, "data",
                                                                                          _stated_count(call))
        e.shape.append(e.data.count())
    else:
        if offsets.given():
            raise Error("TypeError: SingleCellData.set: offsets are given with a text column only (kind "
                + py_str_repr(scd_kind_word(kind)) + ")")
        if kind == SCD_ARRAY and _given(call, _SET_SHAPE):
            # lane w657a: a FLAT array of rows x columns values in C order given with its shape, read in place as that
            # matrix. One compare of the counts, once per set. (R's assays, lent so until lane w711, are given as the
            # matrices they are with transpose=True.)
            if len(data.shape) != 1:
                raise Error("ValueError: SingleCellData.set: shape is given with a sparse matrix or a flat array; data "
                    + "has " + String(len(data.shape)) + " dimensions")
            var flat = _shape_pair(call)
            # (the product cannot wrap: a wrapped one could equal the count and the matrix be read past its values)
            if checked_mul(flat[0], flat[1], "SingleCellData.set: the shape") != data.count():
                raise Error("ValueError: SingleCellData.set: cannot reshape an array of size " + String(data.count())
                    + " into shape (" + String(flat[0]) + ", " + String(flat[1]) + ")")
            data.shape = flat^
        if transpose:
            if len(data.shape) != 2:
                raise Error("ValueError: SingleCellData.set: transpose goes with a two-dimensional matrix; data has "
                    + String(len(data.shape)) + " dimensions")
            _transpose_view(data)
        e.data = _numbers(data)
        e.shape = data.shape.copy()
    if kind == SCD_CATEGORICAL or kind == SCD_DATAFRAME:
        if not categories.given():
            raise Error("TypeError: SingleCellData.set: a categorical needs its categories (a data frame in uns its "
                + "column order)")
        if len(data.shape) != 1:
            raise Error("ValueError: SingleCellData.set: a categorical's codes are one-dimensional")
        var codes = data.dtype
        if kind == SCD_CATEGORICAL and not (codes == MEMBER_I8 or codes == MEMBER_I16 or codes == MEMBER_I32
                                            or codes == MEMBER_I64):
            raise Error("TypeError: SingleCellData.set: a categorical's codes are signed integers (-1 a missing "
                + "value)")
        if category_offsets.given():
            if categories.dtype == RESULT_DTYPE_TEXT:
                raise Error("TypeError: SingleCellData.set: category_offsets go with categories given as their uint8 "
                    + "bytes; a list of str is given alone")
            e.categories = _arrow_text(categories, category_offsets, "categories")
        elif categories.dtype == RESULT_DTYPE_TEXT:
            # lane w669: a list of str, owned (one copy)
            e.categories = _text_list_whole(categories, "categories", slot, key)
        elif categories.dtype == MEMBER_U8:
            e.categories = _nul_text(categories, "categories")
        else:
            e.categories = _numbers(categories)
        if not rule.plain():
            # lane w711: the codes of a caller that counts otherwise, converted once into the part the set makes (the
            # caller's own array is not kept then: `e.data` is owned, whatever `copy` says)
            e.data = _codes_in(data, rule, e.categories.count(), _element_word("data", slot, key))
    if (kind == SCD_NULLABLE_INTEGER or kind == SCD_NULLABLE_BOOLEAN or kind == SCD_NULLABLE_STRING) and (
            not e.mask.present):
        if not mask.given():
            raise Error("TypeError: SingleCellData.set: a nullable array needs its mask")
        if mask.count() != e.data.count():
            raise Error("ValueError: SingleCellData.set: the mask has " + String(mask.count()) + " values, the array "
                + String(e.data.count()))
        e.mask = _numbers(mask)
    # (audit lane w630a: every final is read BEFORE the shape rule commits n_obs / n_vars / the raw width, so a set
    # refused for its release or copy word fixes no dimension; the shape rule is the set's last refusal)
    var release = _word(call, _SET_RELEASE, "release")
    var context = _word(call, _SET_CONTEXT, "release_context")
    var own = _flag(call, _SET_COPY, "copy")
    _check_shape(s[], e)
    if own:
        _owned_copy(e.data)
        _owned_copy(e.indices)
        _owned_copy(e.indptr)
        _owned_copy(e.categories)
        _owned_copy(e.mask)
        _put(s[], e^)
        # the caller's arrays are not held: its release now, once (after the put, so a refusal above calls none)
        var done = ScdElement(slot, String(""), kind)
        done.release = release
        done.context = context
        _let_go(done)
        return
    # copy=False BORROWS, but never the core's own conversion of an array for this call (audit lane w630a: a strided,
    # column-major or other-dtype array the admission converted lives in the call's block and dies with the call; it
    # was kept by address, a read of freed storage at the next get): such a part is made the container's own, one copy
    # of the conversion (the caller's array was not usable in place anyway). Five flag tests, once per set.
    if data.copied or offsets.copied:
        _owned_copy(e.data)
    if indices.copied:
        _owned_copy(e.indices)
    if indptr.copied:
        _owned_copy(e.indptr)
    if categories.copied or category_offsets.copied:
        _owned_copy(e.categories)
    if mask.copied:
        _owned_copy(e.mask)
    e.release = release
    e.context = context
    _put(s[], e^)


# ---------------------------------------------------------------------------------------------------- get / keys

def _missing(slot: Int, key: String) -> Error:
    """AnnData's (pandas') KeyError for a key its slot does not hold."""
    if key.byte_length() == 0:
        return Error("KeyError: " + py_str_repr(scd_slot_word(slot)))
    return Error("KeyError: " + py_str_repr(key))


def _transposed_out(b: ScdBuf, var name: String) -> ResultArray:
    """A dense matrix part answered as its transpose, C order (module note, `transpose`): the one copy a read out makes,
    made in the other order (`_c_order` over the same bytes read as the column-major matrix they are)."""
    var a = _Arr()
    a.address = b.address()
    a.dtype = b.field.dtype
    a.shape = [b.field.extent(1), b.field.extent(0)]
    a.colmajor = True
    var made = _c_order(a)
    var f = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
    swap(f, made.field)
    f.name = name^
    return f^


def _flags_field(var f: ResultArray) -> ResultArray:
    """A part of flags (a mask, a nullable-boolean's values) as bools whether it was given, or stored in a file, as bool
    or as uint8 0 / 1: the same bytes under the bool dtype, so no language converts them. One compare."""
    if f.dtype == MEMBER_U8:
        f.dtype = MEMBER_BOOL
    return f^


def _get(s: _StatePtr, call: _CallPtr) raises:
    """q1 get (module note, A PART READ OUT)."""
    var slot = scd_slot_code(_text(call, _GET_SLOT, "slot"))
    var key = _text(call, _GET_KEY, "key")
    var take = _flag(call, _GET_TAKE, "take")
    # lane w711 (module note, THE CALLER'S CONVENTIONS): read once per get; the defaults change nothing below
    var rule = _code_rule(call, _GET_CODE_BASE, _GET_MISSING_CODE, "get")
    var transpose = _flag(call, _GET_TRANSPOSE, "transpose")
    var at = _find(s[], slot, key)
    if at < 0:
        raise _missing(slot, key)
    var held = s[].elements[at].kind
    var shape = s[].elements[at].shape.copy()
    if transpose:
        # a sparse matrix is its transpose in the other layout (the same three arrays); a dense one is laid out once
        if not _is_sparse(held) and (held != SCD_ARRAY or len(shape) != 2):
            raise Error("ValueError: SingleCellData.get: transpose goes with a two-dimensional matrix; "
                + _element_word("data", slot, key) + " is kind " + py_str_repr(scd_kind_word(held)) + " of "
                + String(len(shape)) + " dimensions")
        shape = [shape[1], shape[0]]
        if _is_sparse(held):
            held = SCD_CSC if held == SCD_CSR else SCD_CSR
    # (code_base and missing_code speak of a categorical's codes: any other element is answered as it is)
    var coded = held == SCD_CATEGORICAL and not rule.plain()
    var sink = _sink(call)
    var kinds: List[String] = [scd_kind_word(held)]
    var kind = _text_field(String("kind"), kinds)
    kind.rank = 0  # one string (a rank-0 TEXT field: the language's str)
    sink[].append(kind^)
    if coded:
        sink[].append(_codes_out(s[].elements[at].data, String("data"), rule))
    elif transpose and held == SCD_ARRAY:
        sink[].append(_transposed_out(s[].elements[at].data, String("data")))
    elif held == SCD_NULLABLE_BOOLEAN:
        sink[].append(_flags_field(_read_out(s[].elements[at].data, String("data"), take)))
    else:
        sink[].append(_read_out(s[].elements[at].data, String("data"), take))
    sink[].append(_read_out(s[].elements[at].indices, String("indices"), take))
    sink[].append(_read_out(s[].elements[at].indptr, String("indptr"), take))
    sink[].append(_read_out(s[].elements[at].categories, String("categories"), take))
    sink[].append(_flags_field(_read_out(s[].elements[at].mask, String("mask"), take)))
    sink[].append(_int_field(String("shape"), shape, False))
    var ordered: List[Int] = [1 if s[].elements[at].ordered else 0]
    sink[].append(_int_field(String("ordered"), ordered, True))
    if take:
        # the element leaves the container (kept in place, not live: no position moves); its borrowed parts are let go
        _let_go(s[].elements[at])
        s[].elements[at].live = False
        _ = s[].index.pop(_name(slot, key))


def scd_find(mut s: ScdState, slot: Int, key: String) raises -> Int:
    """The live element (slot, key)'s position, or -1, for this library's own readers (lane w631's writer, the native
    checks): `_find`, one Dict lookup (the index made once per container). Audit lane w630a."""
    return _find(s, slot, key)


def scd_store(mut s: ScdState, var e: ScdElement) raises:
    """Element `e` (its parts owned: made by the core) into the container under THE SHAPE RULE, in the place of a
    live element of its (slot, key) (whose borrowed parts are let go once), else appended: the write of a workflow
    step the core executes (lane w657, task L9: formats/single_cell_exec.mojo). One shape check and one index lookup
    per element."""
    _check_shape(s, e)
    _put(s, e^)


def scd_drop_under(mut s: ScdState, slot: Int, root: String) raises:
    """The live elements of `slot` whose key is `root` or lies under it ("root/..."), let go (their borrowed parts
    released once) and left out: a metadata entry reset before a workflow step writes it again (Python's
    `adata.uns[root] = {}`; lane w657). One pass over the elements, once per reset."""
    var below = root + "/"
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per reset
        if not s.elements[i].live or s.elements[i].slot != slot:
            continue
        var key = s.elements[i].key.copy()
        if key == root or key.startswith(below):
            _let_go(s.elements[i])
            s.elements[i].live = False
            if s.indexed:
                _ = s.index.pop(_name(slot, key))


def scd_takes_frames(slot: Int) -> Bool:
    """The slots of matrices by key whose entry may be a data frame (AnnData's axis arrays): obsm, varm, raw.varm. The frame is
    an element as one in uns is: data its index, categories its column order, its columns the elements "<key>/<column>"."""
    return slot == SCD_SLOT_OBSM or slot == SCD_SLOT_VARM or slot == SCD_SLOT_RAW_VARM


def scd_frames(s: ScdState) -> List[String]:
    """The data frames of those slots, each as "<slot word>/<key>/". One pass over the elements, once per write or describe."""
    var frames = List[String]()
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per call
        if s.elements[i].live and s.elements[i].kind == SCD_DATAFRAME and scd_takes_frames(s.elements[i].slot):
            frames.append(scd_slot_word(s.elements[i].slot) + "/" + s.elements[i].key + "/")
    return frames^


def scd_frame_root(frames: List[String], slot: Int, key: String) -> Int:
    """The bytes of `key` before the column's name when it is a column of one of `frames` (`scd_frames`), else 0. Nothing is
    compared for a key without a slash."""
    if len(frames) == 0 or key.find("/") < 0:
        return 0
    var word = scd_slot_word(slot)
    var name = word + "/" + key
    for k in range(len(frames)):  # small-loop(the container's data frames in obsm and varm: a few)
        if name.startswith(frames[k]):
            return frames[k].byte_length() - word.byte_length() - 1
    return 0


def scd_keys(s: ScdState, slot: Int) -> List[String]:
    """The keys of `slot`'s live elements in order (module note, THE SLOTS: "" first where the slot's own value is
    set). One pass over the elements, once per keys call."""
    var out = List[String]()
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per call
        if s.elements[i].live and s.elements[i].slot == slot and s.elements[i].key.byte_length() == 0:
            out.append(String(""))
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per call
        if s.elements[i].live and s.elements[i].slot == slot and s.elements[i].key.byte_length() > 0:
            out.append(s.elements[i].key.copy())
    return out^


# ---------------------------------------------------------------------------------------------------- describe

def _scalar_node(mut doc: JsonDoc, e: ScdElement) -> Int:
    """A scalar element (numeric-scalar, string) as its JSON value; -1 for any other element (Python's `_scalar`:
    None, bool, str and numbers are scalars)."""
    if e.kind == SCD_STRING:
        var p = _U8P(unsafe_from_address=e.data.address())
        var k = 0
        var end = e.data.nbytes
        if e.data.offsets != 0:
            # a borrowed Arrow value: its bytes between the two offsets, no NUL after it
            k = _offset_at(e.data.offsets, e.data.wide, 0)
            end = _offset_at(e.data.offsets, e.data.wide, 1)
        var raw = List[UInt8]()
        while k < end and p[unsafe_offset=k] != 0:  # small-loop(one string's bytes)
            raw.append(p[unsafe_offset=k])
            k += 1
        return json_add_string(doc, String(StringSlice(unsafe_from_utf8=Span(raw))))
    if e.kind != SCD_NUMERIC_SCALAR or e.data.count() != 1:
        return -1
    var at = e.data.address()
    var d = e.data.field.dtype
    if d == MEMBER_BOOL:
        return json_add_bool(doc, _U8P(unsafe_from_address=at)[] != 0)
    if d == MEMBER_F64:
        return json_add_float(doc, MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
    if d == MEMBER_F32:
        return json_add_float(doc, Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[]))
    if d == MEMBER_I64:
        return json_add_int(doc, Int(_I64P(unsafe_from_address=at)[]))
    if d == MEMBER_I32:
        return json_add_int(doc, Int(_I32P(unsafe_from_address=at)[]))
    if d == MEMBER_U8:
        return json_add_int(doc, Int(_U8P(unsafe_from_address=at)[]))
    # lane w675: read_h5ad keeps a scalar's own width (formats/h5ad_read.mojo THE WIDTHS; int8 / int16 / uint16 were
    # int32 before, float16 float32), and a set may hold any of them: each described as its value. Once per scalar.
    if d == MEMBER_I16:
        return json_add_int(doc, Int(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=at)[]))
    if d == MEMBER_I8:
        return json_add_int(doc, Int(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=at)[]))
    if d == MEMBER_U16:
        return json_add_int(doc, Int(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=at)[]))
    if d == MEMBER_U32:
        return json_add_int(doc, Int(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[]))
    if d == MEMBER_U64:
        var u = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)[]
        if u > UInt64(9223372036854775807):
            # (lane w675a: the description's integer node holds an Int, where a value past int64 would read negative;
            # such a value is described as its nearest float64, never as a negative number)
            return json_add_float(doc, Float64(u))
        return json_add_int(doc, Int(u))
    if d == MEMBER_F16:
        return json_add_float(doc, Float64(MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=at)[]))
    return -1


def _slot_name(doc: JsonDoc, slots: Int, role: String) -> String:
    return json_string(doc, json_member(doc, slots, role))


def scd_describe(s: ScdState, container: String, modalities: List[String]) raises -> List[UInt8]:
    """The `contents` formats/single_cell_plan.mojo reads (its module note, THE REQUEST), made from the container's
    elements under `container`'s slot names (single_cell_containers.json: each ROLE's slot): the embeddings' keys
    (obsm), the graphs' keys with whether each is sparse (obsp), the cell columns with whether each is categorical
    (obs), the feature columns (var), the matrices' keys (layers), the metadata entries (uns: a dict entry's scalar
    members and the scalar members of its dict members, any other entry true) and, given, the modalities. Keys and
    flags only: no value is read but uns's scalars. One pass over the elements per role, once per call."""
    var doc = JsonDoc()
    var table = json_parse(doc, _bytes(String(CONTAINERS_TABLE_JSON)))
    var held = json_member(doc, json_member(doc, table, "containers"), container)
    if held < 0:
        raise Error("ValueError: SingleCellData.describe: container must be 'anndata', 'mudata' or 'sce', got "
            + py_str_repr(container))
    var slots = json_member(doc, held, "slots")
    var box = json_add_object(doc)
    var embeddings = json_add_array(doc)
    var graphs = json_add_object(doc)
    var cells = json_add_object(doc)
    var features = json_add_array(doc)
    var matrices = json_add_array(doc)
    var metadata = json_add_object(doc)
    var frames = scd_frames(s)
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per call
        ref e = s.elements[i]
        if not e.live:
            continue
        if e.slot == SCD_SLOT_OBSM:
            if scd_frame_root(frames, e.slot, e.key) == 0:  # (a data frame is one entry, its columns none)
                json_push(doc, embeddings, json_add_string(doc, e.key))
        elif e.slot == SCD_SLOT_OBSP:
            _append_member(doc, graphs, e.key, json_add_bool(doc, _is_sparse(e.kind)))
        elif e.slot == SCD_SLOT_OBS and e.key.byte_length() > 0:
            _append_member(doc, cells, e.key, json_add_bool(doc, e.kind == SCD_CATEGORICAL))
        elif e.slot == SCD_SLOT_VAR and e.key.byte_length() > 0:
            json_push(doc, features, json_add_string(doc, e.key))
        elif e.slot == SCD_SLOT_LAYERS:
            json_push(doc, matrices, json_add_string(doc, e.key))
        elif e.slot == SCD_SLOT_UNS:
            _describe_uns(doc, metadata, s, i)
    json_put(doc, box, _slot_name(doc, slots, "embeddings"), embeddings)
    json_put(doc, box, _slot_name(doc, slots, "graphs"), graphs)
    json_put(doc, box, _slot_name(doc, slots, "cell_columns"), cells)
    json_put(doc, box, _slot_name(doc, slots, "feature_columns"), features)
    json_put(doc, box, _slot_name(doc, slots, "matrices"), matrices)
    json_put(doc, box, _slot_name(doc, slots, "metadata"), metadata)
    if len(modalities) > 0:
        var mods = json_add_array(doc)
        for m in range(len(modalities)):  # small-loop(a MuData object's modality names)
            json_push(doc, mods, json_add_string(doc, modalities[m]))
        json_put(doc, box, String("modalities"), mods)
    var out = List[UInt8]()
    json_write(doc, box, out)
    return out^


def _bytes(text: String) -> List[UInt8]:
    var view = text.as_bytes()
    var out = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the table's bytes, once per describe)
        out.append(view[i])
    return out^


def _describe_uns(mut doc: JsonDoc, metadata: Int, s: ScdState, i: Int) raises:
    """uns element `i` into the metadata description (scd_describe): a top-level entry `k` is a dict when it is a
    dict element or any key starts with "k/"; a dict's scalar member "k/m" and the scalar members "k/m/n" of its dict
    members are written under it, every other top-level entry is true (Python's `_uns_entry` and `_describe`)."""
    ref e = s.elements[i]
    var parts = e.key.split("/")
    var top = String(parts[0])
    var node = json_member(doc, metadata, top)
    if len(parts) == 1:
        if e.kind == SCD_DICT:
            if node < 0:
                json_put(doc, metadata, top, json_add_object(doc))
        elif node < 0:
            json_put(doc, metadata, top, json_add_bool(doc, True))
        return
    # a member under `top`: `top` is a dict
    if node < 0 or _is_true(doc, node):
        var fresh = json_add_object(doc)
        json_put(doc, metadata, top, fresh)
        node = fresh
    var scalar = _scalar_node(doc, e)
    if len(parts) == 2:
        if scalar >= 0:
            json_put(doc, node, String(parts[1]), scalar)
        elif e.kind == SCD_DICT and json_member(doc, node, String(parts[1])) < 0:
            json_put(doc, node, String(parts[1]), json_add_object(doc))
    elif len(parts) == 3 and scalar >= 0:
        var inner = json_member(doc, node, String(parts[1]))
        if inner < 0:
            inner = json_add_object(doc)
            json_put(doc, node, String(parts[1]), inner)
        json_put(doc, inner, String(parts[2]), scalar)


def _is_true(doc: JsonDoc, node: Int) -> Bool:
    """The placeholder `true` of an entry first seen as a non-dict (core/native_json_value JSON_TRUE)."""
    return json_kind(doc, node) == JSON_TRUE


def _append_member(mut doc: JsonDoc, target: Int, name: String, value: Int):
    """A member whose name the object cannot hold yet (the container's keys of one slot are distinct): appended with
    no scan, where json_put compares every member (a frame of many columns described in one pass, not quadratic)."""
    doc.names[target].append(name.copy())
    doc.kids[target].append(value)


# ---------------------------------------------------------------------------------------------------- read_h5ad

def _place(path: String) raises -> Tuple[Int, String, Bool]:
    """An .h5ad element path as (slot, key, kept): `kept` False for a group the slot itself is (obsm, uns, raw, ...).
    Module note, THE SLOTS; refused: a path in no AnnData slot, or below an entry of obsp, varp or layers."""
    var parts = path.split("/")
    var head = String(parts[0])
    var n = len(parts)
    if head == "X" and n == 1:
        return (SCD_SLOT_X, String(""), True)
    if head == "obs" or head == "var":
        var slot = SCD_SLOT_OBS if head == "obs" else SCD_SLOT_VAR
        if n == 1:
            return (slot, String(""), True)
        if n == 2:
            return (slot, String(parts[1]), True)
    if head == "uns":
        if n == 1:
            return (SCD_SLOT_UNS, String(""), False)
        return (SCD_SLOT_UNS, String(path[byte=4:path.byte_length()]), True)
    if head == "raw":
        if n == 1:
            return (SCD_SLOT_RAW_X, String(""), False)
        var second = String(parts[1])
        if second == "X" and n == 2:
            return (SCD_SLOT_RAW_X, String(""), True)
        if second == "var":
            if n == 2:
                return (SCD_SLOT_RAW_VAR, String(""), True)
            if n == 3:
                return (SCD_SLOT_RAW_VAR, String(parts[2]), True)
        if second == "varm":
            if n == 2:
                return (SCD_SLOT_RAW_VARM, String(""), False)
            if n == 3:
                return (SCD_SLOT_RAW_VARM, String(parts[2]), True)
            if n == 4:  # (a data frame's column: `scd_from_h5ad` asks for the frame)
                return (SCD_SLOT_RAW_VARM, String(parts[2]) + "/" + String(parts[3]), True)
    var mapped = -1
    if head == "obsm":
        mapped = SCD_SLOT_OBSM
    elif head == "varm":
        mapped = SCD_SLOT_VARM
    elif head == "obsp":
        mapped = SCD_SLOT_OBSP
    elif head == "varp":
        mapped = SCD_SLOT_VARP
    elif head == "layers":
        mapped = SCD_SLOT_LAYERS
    if mapped >= 0:
        if n == 1:
            return (mapped, String(""), False)
        if n == 2:
            return (mapped, String(parts[1]), True)
        if n == 3 and scd_takes_frames(mapped):
            return (mapped, String(parts[1]) + "/" + String(parts[2]), True)
        raise Error("ValueError: SingleCellData: '" + path + "' lies in a group in " + head
            + ", whose entries are arrays, sparse matrices or, in obsm and varm, data frames")
    raise Error("ValueError: SingleCellData: the file's element '" + path + "' is in no AnnData slot ("
        + String(SCD_SLOT_WORDS) + ")")


def _take_field(mut read: H5adRead, at: Int) -> ScdBuf:
    """Field `at` of the read MOVED into an owned part (swapped with an empty field: the read stays destructible)."""
    var f = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
    swap(f, read.r.fields[at])
    return scd_owned(f^)


def _shape_of(b: ScdBuf) -> List[Int]:
    """A part's shape as its field states it (rank 0 a scalar)."""
    var out = List[Int]()
    for a in range(b.field.rank):  # small-loop(the part's axes: at most 8)
        out.append(b.field.extent(a))
    return out^


def scd_from_h5ad(var read: H5adRead) raises -> ScdState:
    """The container of an .h5ad file's read (formats/h5ad_read.mojo, THE READ'S ANSWER): each element's fields MOVED
    into its parts by position (no copy, no lookup by name), the shape rule checked once per element. A data frame's
    `KEY.columns` field is not kept: its columns are its elements, in the file's column order. Once per read_h5ad."""
    var s = ScdState()
    var frame = String("/")  # the last data frame of obsm / varm, whose columns follow it ("/": none, no name starts so)
    var n = len(read.keys)
    for i in range(n):  # driver-loop: over the file's elements, once per read
        var place = _place(read.keys[i])
        if not place[2]:
            continue
        var kind_word = read.kinds[i].copy()
        var lo = read.starts[i]
        var hi = read.starts[i + 1] if i + 1 < n else len(read.r.fields)
        var slot = place[0]
        if kind_word == "dataframe":
            if slot != SCD_SLOT_UNS and place[1].byte_length() == 0:
                # obs / var / raw.var: fields index then columns (the columns are the elements after it)
                if lo >= hi or not read.r.fields[lo].name.endswith(".index"):
                    raise Error("ValueError: SingleCellData: the frame '" + read.keys[i] + "' has no index")
                var ix = ScdElement(slot, String(""), SCD_ARRAY)
                ix.data = _take_field(read, lo)
                if ix.data.field.dtype == RESULT_DTYPE_TEXT:
                    ix.kind = SCD_STRING_ARRAY
                ix.shape = _shape_of(ix.data)
                _check_shape(s, ix)
                s.elements.append(ix^)
                continue
            if slot != SCD_SLOT_UNS and not scd_takes_frames(slot):
                raise Error("ValueError: SingleCellData: '" + read.keys[i] + "' is a data frame in "
                    + scd_slot_word(slot) + ", whose entries are arrays or sparse matrices")
            # a data frame in uns, obsm or varm: data its index (when it has one), categories its column order
            var fr = ScdElement(slot, place[1].copy(), SCD_DATAFRAME)
            if hi - lo >= 2:
                fr.data = _take_field(read, lo)
                fr.categories = _take_field(read, lo + 1)
            elif hi - lo == 1:
                fr.categories = _take_field(read, lo)
            fr.shape = _shape_of(fr.data) if fr.data.present else List[Int]()
            if slot != SCD_SLOT_UNS:
                _check_shape(s, fr)
                frame = scd_slot_word(slot) + "/" + place[1] + "/"
            s.elements.append(fr^)
            continue
        if scd_takes_frames(slot) and place[1].find("/") >= 0 and not (scd_slot_word(slot) + "/" + place[1]).startswith(frame):
            raise Error("ValueError: SingleCellData: '" + read.keys[i] + "' lies in a group that is no data frame")
        var kind = scd_kind_code(kind_word)
        var e = ScdElement(slot, place[1].copy(), kind)
        if kind == SCD_DICT:
            s.elements.append(e^)
            continue
        if _is_sparse(kind):
            # data, indices, indptr, shape (formats/h5ad_read.mojo `_element_at`)
            e.data = _take_field(read, lo)
            e.indices = _take_field(read, lo + 1)
            e.indptr = _take_field(read, lo + 2)
            var sp = _I64P(unsafe_from_address=Int(read.r.fields[lo + 3].data.unsafe_ptr()))
            e.shape = [Int(sp[unsafe_offset=0]), Int(sp[unsafe_offset=1])]
        elif kind == SCD_CATEGORICAL:
            # codes, categories, ordered
            e.data = _take_field(read, lo)
            e.categories = _take_field(read, lo + 1)
            e.ordered = _I64P(unsafe_from_address=Int(read.r.fields[lo + 2].data.unsafe_ptr()))[] != 0
            e.shape = _shape_of(e.data)
        elif kind == SCD_NULLABLE_INTEGER or kind == SCD_NULLABLE_BOOLEAN or kind == SCD_NULLABLE_STRING:
            # values, mask
            e.data = _take_field(read, lo)
            e.mask = _take_field(read, lo + 1)
            e.shape = _shape_of(e.data)
        else:
            e.data = _take_field(read, lo)
            e.shape = _shape_of(e.data)
            if e.data.field.dtype == RESULT_DTYPE_TEXT and kind == SCD_ARRAY:
                e.kind = SCD_STRING_ARRAY
            if kind == SCD_STRING:
                e.shape = List[Int]()  # one string: a scalar, as a set of kind 'string' holds it
        _check_shape(s, e)
        s.elements.append(e^)
    return s^


def scd_element_names(s: ScdState) -> List[String]:
    """Each live element's name in order, as its .h5ad path names it: the slot word, then "/" and the key when the
    key is not "" ("X", "obs" (the index), "obs/cell_type", "uns/neighbors/params"). For the native checks and the
    writer's order (lane w631); once per call, one pass."""
    var out = List[String]()
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per call
        if not s.elements[i].live:
            continue
        var name = scd_slot_word(s.elements[i].slot)
        if s.elements[i].key.byte_length() > 0:
            name += "/" + s.elements[i].key
        out.append(name^)
    return out^


def scd_mint(var s: ScdState) raises -> Int:
    """A container as a member state of this family (its MEMBER handle; core/member_state_ops.mojo
    member_state_output_mint makes it a C state)."""
    return _STORE.mint(s^)


def scd_state_of(member: Int) raises -> _StatePtr:
    """The container behind a member handle (for this library's own readers: lane w631's writer, the native check)."""
    return _StatePtr(unsafe_from_address=_STORE.lookup(member))


# ---------------------------------------------------------------------------------------------------- the entry

def _modalities(call: _CallPtr) raises -> List[String]:
    var p = _value(call, _DESCRIBE_MODALITIES)
    if p[].kind == SCHEMA_VALUE_NONE:
        return List[String]()
    if p[].kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: SingleCellData.describe: modalities must be a list of str or None")
    if len(p[].texts) > 0:
        return p[].texts.copy()
    var one: List[String] = [p[].text.copy()]
    return one^


def _scd_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        if call[].param_count >= 1 and call[].params != 0:
            var kind = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0])
            if kind != SCD_KIND_DATA:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown SINGLE_CELL_DATA member kind " + String(kind))
        call[].state = _STORE.mint(ScdState())
        return 0
    if operation == MEMBER_OP_FREE:
        var dropped = _STORE.release(call[].state)
        call[].state = 0
        for i in range(len(dropped.elements)):  # driver-loop: over the container's elements, once at its free
            _let_go(dropped.elements[i])
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: a SingleCellData member's outputs are data-sized: call the "
            + "method with mojolearn_member_call_named and read its RESULT")
    var s = _StatePtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_EXPORT and call[].block >= MEMBER_BLOCK_SAVED:
        # lane w776 (core/saved_parts.mojo): the container has its own files, which hold every element; its blob held
        # nothing and loaded as an empty container, so one with elements is refused where it would be saved
        if (call[].flags & MEMBER_SAVED_ASK) != 0 and len(s[].elements) > 0:
            raise Error("TypeError: cannot save the state of a SingleCellData that holds elements: write it with "
                + "write_h5ad and read it again with read_h5ad")
        call[].out_cols = 0
        return 0
    if (operation != MEMBER_OP_PREDICT and operation != MEMBER_OP_TRANSFORM) or (
            call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(String("SingleCellData"), operation)
    var query = call[].block
    if query == SCD_Q_SET:
        _set(s, call)
    elif query == SCD_Q_GET:
        _get(s, call)
    elif query == SCD_Q_KEYS:
        var slot = scd_slot_code(_text(call, _KEYS_SLOT, "slot"))
        _sink(call)[].append(_text_field(String("keys"), scd_keys(s[], slot)))
    elif query == SCD_Q_DESCRIBE:
        var container = _text(call, _DESCRIBE_CONTAINER, "container")
        var contents = scd_describe(s[], container, _modalities(call))
        var n = len(contents)
        _sink(call)[].append(ResultArray(String("contents"), MEMBER_U8, 1, n, 0, contents^))
    else:
        member_unsupported(String("SingleCellData"), operation)
    return 0


def scd_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the SINGLE_CELL_DATA family (80; module note). No MEMBER_GIL_FREE: a container's calls
    take the C library's process lock, so a set and a get of one container never race."""
    try:
        var word = _scd_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
