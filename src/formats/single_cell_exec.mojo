# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SINGLE-CELL WORKFLOW EXECUTED IN THE CORE (lane w657, task L9 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md,
item 5 and Design 3; Andrew, 2026-12-23: "every integration is implemented once in Mojo and accessible through every
supported language wherever technically applicable. Only the handling of language-specific objects should remain
language-specific"). The C function `adapters.single_cell.run(function, arguments, container, *, container_type,
modalities)` (core/schema/functions/single_cell.json): one Scanpy / Squidpy step ('pp.pca', 'tl.leiden',
'gr.spatial_neighbors', ...) on a SingleCellData (formats/single_cell_data.mojo), its outputs written INTO THAT
CONTAINER under Scanpy's keys, and the list of what it wrote answered. Before this lane the Python AnnData front-end
(`_run`, `_read`, `_resolve`, `_input`, `_pack`, `_write`) and the R SingleCellExperiment front-end (`sce_run`,
`.sce_read`, `.sce_resolve`, `.sce_call`, `.sce_pack`, `.sce_write`) each interpreted the plan; both are deleted.

ONE RUN:
  1. the container resolved ONCE (its C state to the store's ScdState), described by the core (`scd_describe`, under
     the vocabulary `container_type` names: 'anndata', 'mudata' with the modalities, 'sce') or, given `contents`, by
     the caller's description of the object it stands for (lane w657a: a front-end lends only the elements the
     plan's `reads` names, so the container holds those and the description says what the object holds), and
     PLANNED by the one planner (formats/single_cell_plan.mojo `single_cell_plan_build`, its node read in place: no
     JSON text between);
  2. every READ of the plan resolved against the container's elements, in place: a dense part by its address and
     dtype (no copy), a CSR / CSC element as the `mojolearn_sparse` descriptor over its three parts (no copy), the
     first `n_pcs` columns of a representation as a strided descriptor (the core's admission copies that view once, as
     it did for the front-ends' NumPy view), a categorical column's codes (widened to int64 once when they are
     narrower, and refused when one is missing: ONE rule for every language, parity row P28), several cell columns
     stacked once (P33), names' positions through formats/single_cell_names.mojo `name_positions` (natively);
  3. the ONE estimator or function call made through THE LIBRARY'S OWN C FUNCTIONS (the published entries of
     core/verify_c.mojo, as core/estimator_form.mojo makes its classes: the construction, admission, refusals and
     fit are the class's own, word for word, and a unit compiles no host door): mojolearn_estimator_new_named, then
     mojolearn_member_call_named (FIT; fit_transform's output asked as a RESULT), each attribute through
     mojolearn_estimator_present; a function through mojolearn_function_find and mojolearn_function_call;
  4. each output laid out in the container's form and MOVED into the container (the RESULT's fields swapped out, no
     copy): an array, a CSR matrix (its parts), a categorical (codes and categories), a bool column (P27: the 0 / 1
     words of HighlyVariableGenes' highly_variable_ made one byte each, once, here), a transposed attribute (PCs), the
     uns entries (JSON values as scalars, strings, arrays and dicts; an entry's first path part reset once per run),
     rank_genes_groups' frames, Ripley's long frames and the autocorrelation frame (uns data frames). An optional
     statistic answered empty is not written (P03).

THE ANSWER: three TEXT lists of one entry per thing written, in order: `slots` (the container's slot word: X, obs,
var, obsm, varm, obsp, varp, layers, uns), `keys` (the element's key; for uns the entry's ROOT, whose whole subtree the
step wrote) and `forms`: 'element' (read it back with get(slot, key)), 'uns' (an uns subtree: its paths below the key)
or 'recarray' (an uns data frame that Scanpy stores as a NumPy record array: rank_genes_groups' names, scores, ...).
An adapter that owns a language object (Python's AnnData, R's SingleCellExperiment) packages exactly those back; the
other languages read the container.

A VALUE THAT IS NO JSON VALUE (an `adjacency=` matrix, ...) is given by the caller as the marker {"@object": i} in
`arguments` with its array set in the container under uns '@object/<i>' (a matrix, sparse or dense); the run reads it
there and drops those entries at its end. A marker whose entry is absent is refused in words.

CARE (AGENTS.md "Care", "No refactor adds cost on a hot path"; Andrew 2026-12-23: no call inside a loop). Per run: one
store lookup, one description (keys and flags), one plan (the tables parsed once, a few dozen members), one
construction and one fit (or one function call), one RESULT read per output; nothing per cell or gene but what the old
front-ends also paid per cell or gene, each split across the host's cores and resolved outside its loop (the dtype of
a part chosen once per column, never per value): the codes' widening and missing check, the stacking of covariates,
the mask's bytes, the PCs' transpose, a frame's text columns. What the front-ends paid in Python calls and copies per
step and what this pays is ~/mojolearn-evidence/w657/cost_rows.tsv. Serial by nature: one step is one call; its
inner passes are parallel. State: none kept between runs (the C state of the call is freed at its end)."""
from std.memory import unsafe_memcpy
from std.math import inf, nan
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse,
    json_member, json_kind, json_count, json_item, json_string, json_number_int,
)
from core.fn_entry_kit import fn_text, FnIntPtr, field_text, fields_mint
from core.fn_words import fn_given
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM
from core.member_dtypes import (
    MEMBER_BOOL, MEMBER_I8, MEMBER_I16, MEMBER_NONE, member_dtype_bytes, MEMBER_U16, MEMBER_U32, MEMBER_U64, MEMBER_F16,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.admission_array import ADMIT_LAYOUT_STRIDED
from core.member_state_entry import member_state_find
from core.result_array import ResultArray, RESULT_DTYPE_TEXT
from core.result_store import result_at
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.labels_score_keys import ScoreLabelKey, SCORE_UTF8
from core.py_str_repr import py_str_repr
from core.verify_c import (
    verify_c_new, verify_c_call, verify_c_present, verify_c_free, verify_c_result_free, verify_c_function_call,
    verify_c_function_find,
)
from formats.framework_tables_data import CONTAINERS_TABLE_JSON
from formats.single_cell_plan import single_cell_plan_build
from formats.single_cell_names import (
    name_positions, long_frame_into, names_tasks, names_text_list, names_column_keys, NAMES_F32, NAMES_F64,
)
from core.text_column import TEXT_COLUMN_NARROW, TEXT_COLUMN_WIDE
from formats.single_cell_data import (
    ScdState, ScdElement, ScdBuf, scd_owned, scd_state_of, scd_find, scd_store, scd_drop_under, scd_describe,
    scd_slot_code, SCD_FAMILY, SCD_SLOT_VAR, SCD_SLOT_VARM, SCD_SLOT_UNS, SCD_ARRAY, SCD_NUMERIC_SCALAR,
    SCD_STRING_ARRAY, SCD_STRING, SCD_CSR, SCD_CSC, SCD_CATEGORICAL, SCD_DICT, SCD_DATAFRAME,
)

comptime SC_RUN_ABI = "mojolearn.single_cell.run.v1"
comptime SC_RUN_OPERATION_COUNT = 1
comptime SC_RUN_OPERATIONS = "0 run -"
comptime SC_RUN_ADDRESSES = 5
comptime SC_RUN_INTS = 8
comptime SC_RUN_FLOATS = 0

# the request (core/schema/functions/single_cell.json `run`)
comptime _A_FUNCTION = 0
comptime _A_ARGUMENTS = 1
comptime _A_CONTAINER_TYPE = 2
comptime _A_MODALITIES = 3
comptime _A_CONTENTS = 4  # lane w657a: the description of the object a front-end lends only the read elements of
comptime _Q_FUNCTION_LEN = 0
comptime _Q_ARGUMENTS_LEN = 1
comptime _Q_CONTAINER = 2
comptime _Q_CONTAINER_TYPE_LEN = 3
comptime _Q_MODALITIES_LEN = 4
comptime _Q_MODALITIES_COUNT = 5
comptime _Q_MODALITIES_GIVEN = 6
comptime _Q_CONTENTS_LEN = 7

#: capi MOJOLEARN_LAYOUT_SPARSE (core/member_csr_input.mojo MEMBER_LAYOUT_SPARSE), restated so this unit's import list
#: stays at the floor's light modules (the descriptor's twelve words: capi/mojolearn_core.h `mojolearn_sparse`)
comptime _LAYOUT_SPARSE = 1024
comptime _SPARSE_CSR = 1
comptime _SPARSE_CSC = 2
comptime _SPARSE_WORDS = 12
comptime _STRIDED_WORDS = 22
#: the visible scalar outputs a function step may write into the call's values buffer (none of the workflow's
#: functions has one: their answers are arrays; a larger count is refused by the call in words)
comptime _SCALARS = 64
#: where a caller sets a value that is no JSON value ({"@object": i}): uns '@object/<i>' (module note)
comptime _OBJECTS_ROOT = "@object"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I16P = MutPointer[Int16, MutUntrackedOrigin]
comptime _I8P = MutPointer[Int8, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _StatePtr = MutPointer[ScdState, MutUntrackedOrigin]


def _bytes(text: String) -> List[UInt8]:
    var view = text.as_bytes()
    var dst = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(one text's bytes, once per run)
        dst.append(view[i])
    return dst^


def _text_of(bytes: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


# ---------------------------------------------------------------------------------------------------- the run's state


struct _Arr(Copyable, Movable):
    """One array a call reads: `address` its first element or its descriptor (`dtype` then carries
    _LAYOUT_SPARSE / ADMIT_LAYOUT_STRIDED), `dtype` the MEMBER_* word, `shape` its logical extents; `given` False: an
    absent input (null)."""
    var address: Int
    var dtype: Int
    var shape: List[Int]
    var given: Bool

    def __init__(out self):
        self.address = 0
        self.dtype = MEMBER_F32
        self.shape = List[Int]()
        self.given = False

    def rows(self) -> Int:
        return self.shape[0] if len(self.shape) > 0 else 0

    def cols(self) -> Int:
        if len(self.shape) < 2:
            return 0
        var c = 1
        for k in range(1, len(self.shape)):  # small-loop(an array's axes: at most 8)
            c *= self.shape[k]
        return c


struct _Run(Movable):
    """What one run keeps alive until its call returns (descriptors, widened codes, stacked columns, the names a
    lookup's keys point into) and what it wrote (the answer)."""
    var words: List[List[Int64]]
    var bytes: List[List[UInt8]]
    var texts: List[String]
    var slots: List[String]
    var keys: List[String]
    var forms: List[String]
    var roots: List[String]
    var n_obs: Int

    def __init__(out self):
        self.words = List[List[Int64]]()
        self.bytes = List[List[UInt8]]()
        self.texts = List[String]()
        self.slots = List[String]()
        self.keys = List[String]()
        self.forms = List[String]()
        self.roots = List[String]()
        self.n_obs = -1

    def keep_words(mut self, var w: List[Int64]) -> Int:
        """Words kept for the run; their address (a List's buffer stays where it is when this list grows)."""
        var at = Int(w.unsafe_ptr())
        self.words.append(w^)
        return at

    def keep_bytes(mut self, var b: List[UInt8]) -> Int:
        var at = Int(b.unsafe_ptr())
        self.bytes.append(b^)
        return at

    def wrote(mut self, slot: Int, key: String, form: String):
        """One answer row (module note, THE ANSWER); an uns root once per run."""
        var word = _slot_word(slot)
        if slot == SCD_SLOT_UNS and form == "uns":
            for i in range(len(self.roots)):  # small-loop(the uns roots this run wrote: a few)
                if self.roots[i] == key:
                    return
            self.roots.append(key.copy())
        self.slots.append(word^)
        self.keys.append(key.copy())
        self.forms.append(form.copy())


def _slot_word(slot: Int) -> String:
    """The container's slot word (formats/single_cell_data.mojo THE SLOTS)."""
    var words: List[String] = ["X", "obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns", "raw.X", "raw.var",
                               "raw.varm"]
    if slot >= 0 and slot < len(words):
        return words[slot].copy()
    return String("")


# ---------------------------------------------------------------------------------------------------- the vocabulary


struct _Vocabulary(Movable):
    """The container type's slot words (single_cell_containers.json "containers"[type].slots) and the container's slot
    each one is (the anndata vocabulary's slot of the same role: the container holds AnnData's slots). The roles are
    read in a fixed order so a word two roles share (an SCE's 'assays': matrix and matrices; 'rowData': feature
    columns and feature embeddings) is the slot that holds KEYED elements (layers; var)."""
    var words: List[String]
    var slots: List[Int]

    def __init__(out self, container_type: String) raises:
        self.words = List[String]()
        self.slots = List[Int]()
        var doc = JsonDoc()
        var table = json_parse(doc, _bytes(String(CONTAINERS_TABLE_JSON)))
        var listed = json_member(doc, table, "containers")
        var held = json_member(doc, listed, container_type)
        if held < 0:
            raise Error("ValueError: run: container_type must be 'anndata', 'mudata' or 'sce', got "
                + py_str_repr(container_type))
        var own = json_member(doc, held, "slots")
        var anndata = json_member(doc, json_member(doc, listed, "anndata"), "slots")
        var roles: List[String] = ["matrices", "embeddings", "graphs", "cell_columns", "feature_columns", "metadata",
                                   "feature_embeddings", "matrix"]
        for r in range(len(roles)):  # small-loop(the eight roles)
            var word = json_string(doc, json_member(doc, own, roles[r]))
            var seen = False
            for k in range(len(self.words)):  # small-loop(the words so far: at most eight)
                if self.words[k] == word:
                    seen = True
            if not seen:
                self.slots.append(scd_slot_code(json_string(doc, json_member(doc, anndata, roles[r]))))
                self.words.append(word^)

    def slot(self, word: String) raises -> Int:
        for k in range(len(self.words)):  # small-loop(the vocabulary's words: at most eight)
            if self.words[k] == word:
                return self.slots[k]
        raise Error("RuntimeError: run: the plan names a slot the container type has no word for: " + word)


# ---------------------------------------------------------------------------------------------------- the elements


def _element_at(s: _StatePtr, slot: Int, key: String, what: String) raises -> Int:
    var at = scd_find(s[], slot, key)
    if at < 0:
        var shown = _slot_word(slot) + ("" if key.byte_length() == 0 else "[" + py_str_repr(key) + "]")
        raise Error("KeyError: run: " + what + ": the container holds no " + shown)
    return at


def _part_arr(mut run: _Run, s: _StatePtr, at: Int, pattern: Bool) raises -> _Arr:
    """Element `at` as the array a call reads, IN PLACE: a dense part by its address (no copy), a CSR / CSC element as
    the sparse descriptor over its parts (`pattern`: every stored value 1, the data NULL: an unweighted graph's
    structure)."""
    ref e = s[].elements[at]
    var a = _Arr()
    a.given = True
    if e.kind == SCD_CSR or e.kind == SCD_CSC:
        var w = List[Int64](length=_SPARSE_WORDS, fill=Int64(0))
        w[0] = Int64(_SPARSE_CSR if e.kind == SCD_CSR else _SPARSE_CSC)
        w[1] = Int64(e.shape[0])
        w[2] = Int64(e.shape[1])
        w[3] = Int64(e.data.count())
        w[4] = Int64(0 if pattern else e.data.address())
        w[5] = Int64(e.data.field.dtype)
        w[6] = Int64(e.indices.address())
        w[7] = Int64(e.indices.field.dtype)
        w[8] = Int64(e.indptr.address())
        w[9] = Int64(e.indptr.field.dtype)
        a.address = run.keep_words(w^)
        a.dtype = _LAYOUT_SPARSE
        a.shape = e.shape.copy()
        return a^
    if pattern:
        raise Error("ValueError: use_weights=False needs a sparse graph")
    if e.data.field.dtype == RESULT_DTYPE_TEXT or e.kind == SCD_CATEGORICAL or e.kind == SCD_DICT:
        raise Error("TypeError: run: " + _slot_word(e.slot) + "[" + py_str_repr(e.key) + "] holds no numbers")
    a.address = e.data.address()
    a.dtype = e.data.field.dtype
    a.shape = e.shape.copy()
    return a^


def _columns_view(mut run: _Run, var a: _Arr, columns: Int) raises -> _Arr:
    """The first `columns` columns of a C-order matrix as a strided descriptor over it (a view; the call's admission
    copies it once, as it copied the front-ends' NumPy view). The whole matrix when `columns` covers it."""
    if (a.dtype & _LAYOUT_SPARSE) != 0 or len(a.shape) != 2 or columns >= a.shape[1]:
        return a^
    if columns < 0:
        raise Error("ValueError: n_pcs must be a non-negative int, got " + String(columns))
    var width = member_dtype_bytes(a.dtype)
    var w = List[Int64](length=_STRIDED_WORDS, fill=Int64(0))
    w[0] = Int64(a.address)
    w[1] = Int64(a.dtype)
    w[2] = Int64(2)
    w[6] = Int64(a.shape[0])
    w[7] = Int64(columns)
    w[14] = Int64(a.shape[1] * width)
    w[15] = Int64(width)
    var v = _Arr()
    v.given = True
    v.address = run.keep_words(w^)
    v.dtype = a.dtype | ADMIT_LAYOUT_STRIDED
    v.shape = [a.shape[0], columns]
    return v^


def _codes(mut run: _Run, s: _StatePtr, at: Int) raises -> _Arr:
    """A categorical cell column's codes as int64 (in place when they are int64 already), a missing value (-1)
    refused: ONE rule for every language (parity row P28: Python passed -1 on as a label, R read NA). One pass over
    the cells, split across the host's cores, the dtype chosen once outside it."""
    ref e = s[].elements[at]
    if e.kind != SCD_CATEGORICAL:
        raise Error("ValueError: run: " + _slot_word(e.slot) + "[" + py_str_repr(e.key) + "] is not categorical")
    var n = e.data.count()
    var dtype = e.data.field.dtype
    var src = e.data.address()
    var widen = dtype != MEMBER_I64
    var dst_at = src
    if widen:
        dst_at = run.keep_bytes(List[UInt8](length=max(n * 8, 8), fill=UInt8(0)))
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)
    var flags = List[Int](length=units, fill=0)
    var fp = _IntP(unsafe_from_address=Int(flags.unsafe_ptr()))
    var dst = _I64P(unsafe_from_address=dst_at)

    def task(unit: Int) {imm chunk, imm n, imm src, imm dtype, imm widen, imm dst, imm fp}:
        var lo = unit * chunk
        var hi = min((unit + 1) * chunk, n)
        if not widen:
            for i in range(lo, hi):
                if dst[i] < 0:
                    fp[unit] = 1
            return
        if dtype == MEMBER_I8:
            var p = _I8P(unsafe_from_address=src)
            for i in range(lo, hi):
                dst[i] = Int64(p[i])
        elif dtype == MEMBER_I16:
            var p = _I16P(unsafe_from_address=src)
            for i in range(lo, hi):
                dst[i] = Int64(p[i])
        elif dtype == MEMBER_I32:
            var p = _I32P(unsafe_from_address=src)
            for i in range(lo, hi):
                dst[i] = Int64(p[i])
        else:
            var p = _U8P(unsafe_from_address=src)
            for i in range(lo, hi):
                dst[i] = Int64(p[i])
        for i in range(lo, hi):
            if dst[i] < 0:
                fp[unit] = 1

    if dtype != MEMBER_I64 and dtype != MEMBER_I32 and dtype != MEMBER_I16 and dtype != MEMBER_I8 and dtype != MEMBER_U8:
        raise Error("TypeError: run: the codes of " + _slot_word(e.slot) + "[" + py_str_repr(e.key)
            + "] are not integers")
    host_parallelize(task, units)
    for unit in range(units):  # small-loop(the task flags)
        if flags[unit] != 0:
            raise Error("ValueError: " + _slot_word(e.slot) + "[" + py_str_repr(e.key) + "] has missing values; fill "
                + "them (a category of their own) or drop those cells first")
    var a = _Arr()
    a.given = True
    a.address = dst_at
    a.dtype = MEMBER_I64
    a.shape = [n]
    return a^


def _stack_column(at: Int, n: Int, k: Int, j: Int, src: Int, from_dtype: Int, dtype: Int):
    """Column `j` of the (n, k) stack at `at` from the n values at `src` (`from_dtype`, chosen once for the column),
    the rows split across the host's cores."""
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)

    def column(unit: Int) {imm chunk, imm n, imm k, imm j, imm src, imm from_dtype, imm dtype, imm at}:
        var lo = unit * chunk
        var hi = min((unit + 1) * chunk, n)
        if dtype == MEMBER_I64:
            var d = _I64P(unsafe_from_address=at)
            var p = _I64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = p[i]
            return
        var d = _F64P(unsafe_from_address=at)
        if from_dtype == MEMBER_F64:
            var p = _F64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = p[i]
        elif from_dtype == MEMBER_F32:
            var p = _F32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(p[i])
        elif from_dtype == MEMBER_I64:
            var p = _I64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))
        elif from_dtype == MEMBER_I32:
            var p = _I32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))
        # lane w675: the widths read_h5ad now keeps (formats/h5ad_read.mojo THE WIDTHS) and a set may hold; chosen once
        # per worker, after the old words (whose columns pay no compare more per value)
        elif from_dtype == MEMBER_I16:
            var p = MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))
        elif from_dtype == MEMBER_I8:
            var p = MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))
        elif from_dtype == MEMBER_U16:
            var p = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))
        elif from_dtype == MEMBER_U32:
            var p = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))
        elif from_dtype == MEMBER_U64:
            var p = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(p[i])
        elif from_dtype == MEMBER_F16:
            var p = MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(p[i])
        else:
            var p = _U8P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i * k + j] = Float64(Int(p[i]))

    host_parallelize(column, units)


def _stack(mut run: _Run, parts: List[_Arr], dtype: Int) raises -> _Arr:
    """Several one-dimensional arrays of n values as ONE (n, k) C-order matrix in `dtype` (MEMBER_F64 or MEMBER_I64),
    made once (the stacking core/member_call_forms.mojo `member_call_columns` did for the Python front-end and R did
    itself: parity row P33). A driver loop over the k columns, each column's dtype chosen once, its rows split across
    the host's cores."""
    var k = len(parts)
    if k == 0:
        raise Error("ValueError: run: no columns to stack")
    var n = parts[0].rows()
    var at = run.keep_bytes(List[UInt8](length=max(n * k * 8, 8), fill=UInt8(0)))
    for j in range(k):  # driver-loop: over the stacked columns (a few)
        if parts[j].rows() != n or len(parts[j].shape) != 1:
            raise Error("ValueError: run: the columns to stack are one-dimensional and of one length")
        var from_dtype = parts[j].dtype
        if dtype == MEMBER_I64 and from_dtype != MEMBER_I64:
            raise Error("RuntimeError: run: integer columns are stacked from int64 codes")
        if (dtype == MEMBER_F64 and from_dtype != MEMBER_F64 and from_dtype != MEMBER_F32 and from_dtype != MEMBER_I64
                and from_dtype != MEMBER_I32 and from_dtype != MEMBER_U8 and from_dtype != MEMBER_BOOL
                and from_dtype != MEMBER_I16 and from_dtype != MEMBER_I8 and from_dtype != MEMBER_U16
                and from_dtype != MEMBER_U32 and from_dtype != MEMBER_U64 and from_dtype != MEMBER_F16):
            raise Error("TypeError: run: a covariate column is not numeric")
        _stack_column(at, n, k, j, parts[j].address, from_dtype, dtype)
    var a = _Arr()
    a.given = True
    a.address = at
    a.dtype = dtype
    a.shape = [n, k]
    return a^


# ---------------------------------------------------------------------------------------------------- text keys


def _text_keys(b: ScdBuf) raises -> List[ScoreLabelKey]:
    """A TEXT part's values as UTF-8 keys over the container's bytes (no copy): by its Arrow offsets, or (the core's
    own form) by the NUL after each value, found by two parallel passes (each task counts the NULs of its bytes, then
    writes the start of every value its range begins)."""
    var n = b.count()
    var keys = List[ScoreLabelKey]()
    if n == 0:
        return keys^
    var base = b.address()
    if b.offsets != 0:
        # lane w663 (task L2): the Arrow form is a text column: the one key body over offsets + bytes
        # (formats/single_cell_names.mojo `names_column_keys`, the width read once; was a copy here that tested the
        # width twice per value)
        return names_column_keys(base, b.offsets, TEXT_COLUMN_WIDE if b.wide else TEXT_COLUMN_NARROW, n)
    keys = List[ScoreLabelKey](unsafe_uninit_length=n)
    var kp = MutPointer[ScoreLabelKey, MutUntrackedOrigin](unsafe_from_address=Int(keys.unsafe_ptr()))
    var length = b.nbytes
    var src = _U8P(unsafe_from_address=base)
    var units = names_tasks(length, length)
    var chunk = host_predict_chunk(max(1, length), units)
    var counts = List[Int](length=units, fill=0)
    var cp = _IntP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def tally(unit: Int) {imm chunk, imm length, imm src, imm cp}:
        var total = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, length)):
            if src[i] == 0:
                total += 1
        cp[unit] = total

    host_parallelize(tally, units)
    var seen = 0
    for unit in range(units):  # small-loop(the task summaries, not the values)
        var amount = counts[unit]
        counts[unit] = seen
        seen += amount
    if seen != n:
        raise Error("RuntimeError: run: a text part holds " + String(seen) + " values, its shape says " + String(n))
    var starts = List[Int](length=n + 1, fill=0)
    var sp = _IntP(unsafe_from_address=Int(starts.unsafe_ptr()))
    sp[n] = length

    def mark(unit: Int) {imm chunk, imm length, imm src, imm cp, imm sp, imm n}:
        var item = cp[unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, length)):
            if src[i] == 0:
                item += 1
                if item < n:
                    sp[item] = i + 1

    host_parallelize(mark, units)
    var key_units = names_tasks(n, n)
    var key_chunk = host_predict_chunk(n, key_units)

    def fill(unit: Int) {imm key_chunk, imm n, imm sp, imm kp, imm base}:
        for k in range(unit * key_chunk, min((unit + 1) * key_chunk, n)):
            (kp + k).unsafe_write(ScoreLabelKey(SCORE_UTF8, 0, base + sp[k], sp[k + 1] - 1 - sp[k], False))

    host_parallelize(fill, key_units)
    _ = counts^
    _ = starts^
    return keys^


def _taken_texts(keys: List[ScoreLabelKey], positions: Int, count: Int) raises -> ResultArray:
    """The texts of `keys` at the `count` int64 `positions` as one TEXT field (each value NUL-ended): Scanpy's
    `var_names.take(...)` and a categorical's `categories.take(...)`. Two parallel passes (each task's bytes, then
    each task writes its own range after a prefix over the tasks)."""
    var n = len(keys)
    var pos = _I64P(unsafe_from_address=positions)
    var kp = MutPointer[ScoreLabelKey, MutUntrackedOrigin](unsafe_from_address=Int(keys.unsafe_ptr()))
    var units = names_tasks(count, count)
    var chunk = host_predict_chunk(max(1, count), units)
    var sizes = List[Int](length=units + 1, fill=0)
    var zp = _IntP(unsafe_from_address=Int(sizes.unsafe_ptr()))
    var outside = List[Int](length=units, fill=0)
    var op = _IntP(unsafe_from_address=Int(outside.unsafe_ptr()))

    def size(unit: Int) {imm chunk, imm count, imm pos, imm kp, imm zp, imm n, imm op}:
        var total = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):
            var at = Int(pos[i])
            if at < 0 or at >= n:
                op[unit] = 1  # a position no name has: refused before any copy (a check that catches a wrong answer)
                return
            total += kp[at].count + 1
        zp[unit] = total

    host_parallelize(size, units)
    for unit in range(units):  # small-loop(the task flags)
        if outside[unit] != 0:
            raise Error("RuntimeError: run: an answer's position is outside the " + String(n) + " names")
    var total = 0
    for unit in range(units):  # small-loop(the task summaries)
        var amount = sizes[unit]
        sizes[unit] = total
        total += amount
    var data = List[UInt8](length=max(total, 1), fill=UInt8(0))
    var dp = Int(data.unsafe_ptr())

    def copy(unit: Int) {imm chunk, imm count, imm pos, imm kp, imm zp, imm dp}:
        var at = zp[unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, count)):
            ref key = kp[Int(pos[i])]
            if key.count > 0:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dp + at), src=_U8P(unsafe_from_address=key.address),
                              count=key.count)
            at += key.count
            _U8P(unsafe_from_address=dp + at)[] = 0
            at += 1

    host_parallelize(copy, units)
    _ = sizes^
    if total == 0:
        data = List[UInt8]()
    return ResultArray(String(""), RESULT_DTYPE_TEXT, 1, count, 0, data^)


def _string_keys(mut run: _Run, doc: JsonDoc, names: Int) -> List[ScoreLabelKey]:
    """A JSON list of names as keys over texts the run keeps (the strings live in `run.texts` until the run ends)."""
    var keys = List[ScoreLabelKey]()
    var first = len(run.texts)
    for i in range(json_count(doc, names)):  # small-loop(the names a step looks up: a few)
        run.texts.append(json_string(doc, json_item(doc, names, i)))
    for i in range(first, len(run.texts)):  # small-loop(the same names)
        keys.append(ScoreLabelKey(SCORE_UTF8, 0, Int(run.texts[i].unsafe_ptr()), run.texts[i].byte_length(), False))
    return keys^


def _positions(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, doc: JsonDoc, node: Int) raises -> List[Int64]:
    """A positions READ (formats/single_cell_plan.mojo THE PLAN): name_positions over the feature names (genes) or
    over a categorical cell column's categories (codes), natively; 0-based (the call takes them in the core's base)."""
    var where = json_member(doc, node, "in")
    var index_at = -1
    if json_kind(doc, where) == JSON_STRING:
        index_at = _element_at(s, SCD_SLOT_VAR, String(""), "the feature names")
    else:
        var slot = vocab.slot(json_string(doc, json_member(doc, where, "slot")))
        index_at = _element_at(s, slot, json_string(doc, json_member(doc, where, "categories")), "a categorical column")
    var index = List[ScoreLabelKey]()
    if json_kind(doc, where) == JSON_STRING:
        index = _text_keys(s[].elements[index_at].data)
    else:
        if s[].elements[index_at].kind != SCD_CATEGORICAL:
            raise Error("ValueError: run: " + json_string(doc, json_member(doc, where, "categories"))
                + " is not categorical")
        index = _text_keys(s[].elements[index_at].categories)
    var names_node = json_member(doc, node, "names")
    var names_given = names_node >= 0 and json_kind(doc, names_node) == JSON_ARRAY
    var names = List[ScoreLabelKey]()
    if names_given:
        names = _string_keys(run, doc, names_node)
    var mask = json_member(doc, node, "mask")
    var mask_address = 0
    var mask_count = 0
    var mask_given = mask >= 0 and json_kind(doc, mask) == JSON_OBJECT
    if mask_given:
        var slot = vocab.slot(json_string(doc, json_member(doc, mask, "slot")))
        var at = _element_at(s, slot, json_string(doc, json_member(doc, mask, "key")), "the mask column")
        var dtype = s[].elements[at].data.field.dtype
        if dtype != MEMBER_BOOL and dtype != MEMBER_U8:
            raise Error("TypeError: run: the mask column " + py_str_repr(s[].elements[at].key)
                + " is not boolean (bool or uint8 0 / 1)")
        mask_address = s[].elements[at].data.address()
        mask_count = s[].elements[at].data.count()
    var text = json_string(doc, json_member(doc, node, "text"))
    return name_positions(index, names, names_given, mask_address, mask_count, mask_given, text)


# ---------------------------------------------------------------------------------------------------- values


def _is_integer_token(token: String) -> Bool:
    var view = token.as_bytes()
    if len(view) == 0:
        return False
    for i in range(len(view)):  # small-loop(one number token's bytes)
        var c = Int(view[i])
        if not ((c >= 48 and c <= 57) or (c == 45 and i == 0)):
            return False
    return True


def _number(token: String) raises -> Float64:
    """A JSON number token as float64 (the core's writer spells infinity and NaN as Python writes them)."""
    if token == "Infinity":
        return inf[DType.float64]()
    if token == "-Infinity":
        return -inf[DType.float64]()
    if token == "NaN":
        return nan[DType.float64]()
    return atof(token)


def _as_i64(var f: ResultArray) raises -> ResultArray:
    """An integer field as int64 (in place when it is int64): positions and labels an answer gives in its own width.
    One pass split across the host's cores, the dtype chosen once outside it."""
    if f.dtype == MEMBER_I64:
        return f^
    var n = f.count()
    var dtype = f.dtype
    if dtype != MEMBER_I32 and dtype != MEMBER_U8 and dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("TypeError: run: an answer's positions or labels are not integers")
    var data = List[UInt8](length=max(n * 8, 8), fill=UInt8(0))
    var src = Int(f.data.unsafe_ptr())
    var dst = Int(data.unsafe_ptr())
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)

    def task(unit: Int) {imm chunk, imm n, imm dtype, imm src, imm dst}:
        var d = _I64P(unsafe_from_address=dst)
        var lo = unit * chunk
        var hi = min((unit + 1) * chunk, n)
        if dtype == MEMBER_I32:
            var p = _I32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = Int64(p[i])
        elif dtype == MEMBER_F32:
            var p = _F32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = Int64(Int(p[i]))
        elif dtype == MEMBER_F64:
            var p = _F64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = Int64(Int(p[i]))
        else:
            var p = _U8P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = Int64(p[i])

    host_parallelize(task, units)
    _ = len(f.data)
    var out = ResultArray(String(""), MEMBER_I64, f.rank, f.rows, f.cols, data^)
    out.shape = f.shape.copy()
    return out^


def _iota(n: Int) -> List[Int64]:
    """0 .. n - 1 as int64 (every position of an index), split across the host's cores."""
    var out = List[Int64](length=max(n, 1), fill=Int64(0))
    var at = Int(out.unsafe_ptr())
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)

    def task(unit: Int) {imm chunk, imm n, imm at}:
        var d = _I64P(unsafe_from_address=at)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):
            d[i] = Int64(i)

    host_parallelize(task, units)
    return out^


def _array_value(a: _Arr) raises -> SchemaValue:
    """An array read where the call takes a VALUE (UMAP's init embedding, a library's codes): its elements copied
    once into the value (float64 views; int64 exactly), as the C decoder copies a caller's array value."""
    var n = a.rows() * max(a.cols(), 1)
    var dtype = a.dtype
    if (dtype & (_LAYOUT_SPARSE | ADMIT_LAYOUT_STRIDED)) != 0:
        raise Error("TypeError: run: a sparse matrix or a view cannot be given as a value")
    if dtype != MEMBER_F32 and dtype != MEMBER_F64 and dtype != MEMBER_I64 and dtype != MEMBER_I32:
        raise Error("TypeError: run: an array value is float32, float64, int32 or int64")
    var integers = dtype == MEMBER_I64 or dtype == MEMBER_I32
    var numbers = List[Float64](length=n, fill=0.0)
    var exact = List[Int64](length=n if integers else 0, fill=Int64(0))
    var src = a.address
    var np_at = Int(numbers.unsafe_ptr())
    var ex_at = Int(exact.unsafe_ptr())
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)

    def task(unit: Int) {imm chunk, imm n, imm dtype, imm src, imm np_at, imm ex_at}:
        var d = _F64P(unsafe_from_address=np_at)
        var lo = unit * chunk
        var hi = min((unit + 1) * chunk, n)
        if dtype == MEMBER_F32:
            var p = _F32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = Float64(p[i])
        elif dtype == MEMBER_F64:
            var p = _F64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = p[i]
        elif dtype == MEMBER_I64:
            var p = _I64P(unsafe_from_address=src)
            var e = _I64P(unsafe_from_address=ex_at)
            for i in range(lo, hi):
                d[i] = Float64(Int(p[i]))
                e[i] = p[i]
        else:
            var p = _I32P(unsafe_from_address=src)
            var e = _I64P(unsafe_from_address=ex_at)
            for i in range(lo, hi):
                d[i] = Float64(Int(p[i]))
                e[i] = Int64(p[i])

    if n > 0:
        host_parallelize(task, units)
    var v = SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, a.cols(), List[String]())
    v.exact = exact^
    return v^


def _json_value(doc: JsonDoc, node: Int, name: String) raises -> SchemaValue:
    """A JSON value of the plan as the call's named value (None, bool, int exactly, float, str, a list of str, a list
    of numbers)."""
    var kind = json_kind(doc, node) if node >= 0 else JSON_NULL
    if kind == JSON_NULL:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if kind == JSON_TRUE or kind == JSON_FALSE:
        return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if kind == JSON_TRUE else 0.0, String(""))
    if kind == JSON_NUMBER:
        var token = doc.text[node].copy()
        if _is_integer_token(token):
            var i = json_number_int(doc, node)
            return SchemaValue(SCHEMA_VALUE_INT, Float64(i), Int64(i), String(""))
        return SchemaValue(SCHEMA_VALUE_FLOAT, _number(token), String(""))
    if kind == JSON_STRING:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, json_string(doc, node))
    if kind == JSON_ARRAY:
        var n = json_count(doc, node)
        var texts = 0
        for i in range(n):  # small-loop(a list argument's items)
            if json_kind(doc, json_item(doc, node, i)) == JSON_STRING:
                texts += 1
        if n > 0 and texts == n:
            var v = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
            var joined = String("")
            for i in range(n):  # small-loop(a list argument's items)
                var t = json_string(doc, json_item(doc, node, i))
                if i > 0:
                    joined += "\x1f"
                joined += t
                v.texts.append(t^)
            v.text = joined^
            return v^
        var numbers = List[Float64](capacity=n)
        var exact = List[Int64](capacity=n)
        var whole = True
        for i in range(n):  # small-loop(a list argument's items)
            var item = json_item(doc, node, i)
            var k = json_kind(doc, item)
            if k == JSON_TRUE or k == JSON_FALSE:
                numbers.append(1.0 if k == JSON_TRUE else 0.0)
                exact.append(Int64(1) if k == JSON_TRUE else Int64(0))
            elif k == JSON_NUMBER and _is_integer_token(doc.text[item]):
                var w = json_number_int(doc, item)
                numbers.append(Float64(w))
                exact.append(Int64(w))
            elif k == JSON_NUMBER:
                numbers.append(_number(doc.text[item].copy()))
                whole = False
            else:
                raise Error("TypeError: run: " + name + " must be a list of str or of numbers")
        var v = SchemaValue(numbers^)
        if whole and n > 0:
            v.exact = exact^
        return v^
    raise Error("TypeError: run: " + name + " is a dict, which no step of the workflow takes as a value")


def _object_at(s: _StatePtr, doc: JsonDoc, node: Int) raises -> Int:
    """The element a caller set for a value that is no JSON value ({"@object": i}: uns '@object/<i>')."""
    var i = json_number_int(doc, json_member(doc, node, "@object"))
    var key = String(_OBJECTS_ROOT) + "/" + String(i)
    var at = scd_find(s[], SCD_SLOT_UNS, key)
    if at < 0:
        raise Error("ValueError: run: the argument {\"@object\": " + String(i) + "} names no value: set the array in "
            + "the container under uns['" + key + "'] first")
    return at


def _read_arr(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, doc: JsonDoc, node: Int) raises -> _Arr:
    """A READ (or an @object marker) where the call takes an ARRAY (module note, step 2)."""
    if json_member(doc, node, "@object") >= 0:
        return _part_arr(run, s, _object_at(s, doc, node), False)
    var kind = json_string(doc, json_member(doc, node, "@read"))
    if kind == "matrix" or kind == "embedding" or kind == "graph" or kind == "rep":
        var slot = vocab.slot(json_string(doc, json_member(doc, node, "slot")))
        var key_node = json_member(doc, node, "key")
        var key = String("") if json_kind(doc, key_node) == JSON_NULL else json_string(doc, key_node)
        var a = _part_arr(run, s, _element_at(s, slot, key, kind), False)
        var columns = json_member(doc, node, "columns")
        if kind == "rep" and columns >= 0 and json_kind(doc, columns) == JSON_NUMBER:
            return _columns_view(run, a^, json_number_int(doc, columns))
        return a^
    if kind == "structure":
        var graph = json_member(doc, node, "graph")
        if json_member(doc, graph, "@object") >= 0:
            return _part_arr(run, s, _object_at(s, doc, graph), True)
        var slot = vocab.slot(json_string(doc, json_member(doc, graph, "slot")))
        return _part_arr(run, s, _element_at(s, slot, json_string(doc, json_member(doc, graph, "key")), "graph"), True)
    if kind == "codes":
        var slot = vocab.slot(json_string(doc, json_member(doc, node, "slot")))
        return _codes(run, s, _element_at(s, slot, json_string(doc, json_member(doc, node, "key")), "codes"))
    if kind == "columns":
        var slot = vocab.slot(json_string(doc, json_member(doc, node, "slot")))
        var keys = json_member(doc, node, "keys")
        var parts = List[_Arr]()
        for i in range(json_count(doc, keys)):  # small-loop(the named cell columns: a few)
            var key = json_string(doc, json_item(doc, keys, i))
            parts.append(_part_arr(run, s, _element_at(s, slot, key, "a covariate"), False))
        return _stack(run, parts, MEMBER_F64)
    if kind == "positions":
        var found = _positions(run, s, vocab, doc, node)
        var a = _Arr()
        a.given = True
        a.dtype = MEMBER_I64
        a.shape = [len(found)]
        var bytes = List[UInt8](length=max(len(found) * 8, 8), fill=UInt8(0))
        if len(found) > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(bytes.unsafe_ptr())),
                          src=_U8P(unsafe_from_address=Int(found.unsafe_ptr())), count=len(found) * 8)
        _ = len(found)  # read through its address above
        a.address = run.keep_bytes(bytes^)
        return a^
    raise Error("RuntimeError: run: the plan names a read the core does not know: " + kind)


def _input_arr(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, doc: JsonDoc, node: Int) raises -> _Arr:
    """One positional input: null (absent), a READ, an @object, or a LIST OF READS (Harmony's several batch keys:
    their codes stacked once into (n_cells, n_keys))."""
    if node < 0 or json_kind(doc, node) == JSON_NULL:
        return _Arr()
    if json_kind(doc, node) == JSON_ARRAY:
        var parts = List[_Arr]()
        for i in range(json_count(doc, node)):  # small-loop(the named obs keys)
            parts.append(_read_arr(run, s, vocab, doc, json_item(doc, node, i)))
        return _stack(run, parts, MEMBER_I64)
    return _read_arr(run, s, vocab, doc, node)


def _value(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, doc: JsonDoc, node: Int, name: String) raises -> SchemaValue:
    """A plan value where the call takes a VALUE: a JSON value, a positions READ (one int, or a list of exact ints:
    rank_genes_groups' reference / groups), any other READ (an array value), an @object (an array value)."""
    if node >= 0 and json_kind(doc, node) == JSON_OBJECT:
        if json_member(doc, node, "@read") >= 0 and json_string(doc, json_member(doc, node, "@read")) == "positions":
            var found = _positions(run, s, vocab, doc, node)
            var one = json_kind(doc, json_member(doc, node, "one")) == JSON_TRUE
            if one:
                if len(found) == 0:
                    raise Error("ValueError: run: " + name + " names nothing")
                return SchemaValue(SCHEMA_VALUE_INT, Float64(Int(found[0])), found[0], String(""))
            var numbers = List[Float64](capacity=len(found))
            for i in range(len(found)):  # small-loop(the names looked up: a few)
                numbers.append(Float64(Int(found[i])))
            var v = SchemaValue(numbers^)
            v.exact = found^
            return v^
        if json_member(doc, node, "@read") >= 0 or json_member(doc, node, "@object") >= 0:
            return _array_value(_read_arr(run, s, vocab, doc, node))
    return _json_value(doc, node, name)


# ---------------------------------------------------------------------------------------------------- the call


struct _Block(Movable):
    """An array block (named arrays) of a call: each array's name, address, rank, extents (kept) and dtype word."""
    var keys: List[String]
    var datas: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]
    var extents: List[List[Int64]]

    def __init__(out self):
        self.keys = List[String]()
        self.datas = List[Int]()
        self.ranks = List[Int64]()
        self.shapes = List[Int]()
        self.dtypes = List[Int64]()
        self.extents = List[List[Int64]]()

    def add(mut self, name: String, a: _Arr):
        if not a.given:
            return
        var e = List[Int64](capacity=max(len(a.shape), 1))
        for k in range(len(a.shape)):  # small-loop(an array's axes)
            e.append(Int64(a.shape[k]))
        self.shapes.append(Int(e.unsafe_ptr()))
        self.extents.append(e^)
        self.keys.append(name.copy())
        self.datas.append(a.address)
        self.ranks.append(Int64(len(a.shape)))
        self.dtypes.append(Int64(a.dtype))


def _named(doc: JsonDoc, names: Int, name: String) -> Bool:
    if names < 0 or json_kind(doc, names) != JSON_ARRAY:
        return False
    for i in range(json_count(doc, names)):  # small-loop(a row's array keywords: one or two)
        if json_string(doc, json_item(doc, names, i)) == name:
            return True
    return False


struct _Called(Movable):
    """The step's call: the estimator's C state (0: a function) and its family, and the RESULT the call answered."""
    var family: Int
    var state: Int
    var result: Int

    def __init__(out self):
        self.family = 0
        self.state = 0
        self.result = 0

    def __del__(deinit self):
        verify_c_result_free(self.result)
        if self.state != 0:
            try:
                verify_c_free(self.family, self.state)
            except:
                pass


def _call(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, doc: JsonDoc, plan: Int, mut called: _Called) raises:
    """THE ONE CALL (module note, step 3)."""
    var api = json_string(doc, json_member(doc, plan, "api"))
    var method_node = json_member(doc, plan, "method")
    var names = json_member(doc, plan, "input_names")
    var arrays = json_member(doc, plan, "array_keywords")
    var inputs = json_member(doc, plan, "inputs")
    var keywords = json_member(doc, plan, "keywords")
    var extra = json_member(doc, plan, "extra")
    var keys = List[String]()
    var values = List[SchemaValue]()
    var block = _Block()
    var is_function = method_node < 0 or json_kind(doc, method_node) == JSON_NULL
    if not is_function:
        # the estimator's construction keywords: values
        for i in range(json_count(doc, keywords)):  # small-loop(the estimator's keywords: a few dozen at most)
            var name = doc.names[keywords][i].copy()
            values.append(_value(run, s, vocab, doc, doc.kids[keywords][i], name))
            keys.append(name^)
        called.state = verify_c_new(api, keys, values, called.family)
        keys = List[String]()
        values = List[SchemaValue]()
    else:
        for i in range(json_count(doc, keywords)):  # small-loop(the function's keywords)
            var name = doc.names[keywords][i].copy()
            var node = doc.kids[keywords][i]
            if _named(doc, arrays, name):
                block.add(name, _input_arr(run, s, vocab, doc, node))
            else:
                values.append(_value(run, s, vocab, doc, node, name))
                keys.append(name^)
    for i in range(json_count(doc, extra)):  # small-loop(the method's keywords: one or two)
        var name = doc.names[extra][i].copy()
        var node = doc.kids[extra][i]
        if _named(doc, arrays, name):
            block.add(name, _input_arr(run, s, vocab, doc, node))
        else:
            values.append(_value(run, s, vocab, doc, node, name))
            keys.append(name^)
    var x = _Arr()
    var y = _Arr()
    for i in range(json_count(doc, inputs)):  # small-loop(the step's positional inputs: one to three)
        var a = _input_arr(run, s, vocab, doc, json_item(doc, inputs, i))
        if i == 0 and a.given:
            run.n_obs = a.rows()
        var name = json_string(doc, json_item(doc, names, i)) if i < json_count(doc, names) else String("")
        if name == "":
            raise Error("RuntimeError: run: the table names no input " + String(i) + " of " + api)
        if is_function:
            block.add(name, a)
        elif name == "X":
            x = a^
        elif name == "y":
            y = a^
        else:
            block.add(name, a)
    if is_function:
        var id = verify_c_function_find(api)
        var scalars = List[Float64](length=_SCALARS, fill=0.0)
        called.result = verify_c_function_call(id, keys, values, block.keys, block.datas, block.ranks, block.shapes,
                                               block.dtypes, Int(scalars.unsafe_ptr()), _SCALARS)
        _ = len(scalars)  # written through its address during the call
        _ = len(block.extents)  # read through their addresses during the call (AGENTS.md part 6)
        return
    var method = json_string(doc, method_node)
    var flags = 0
    if method == "fit_transform":
        flags = MEMBER_OP_TRANSFORM  # the fit's output asked as a RESULT (capi `_fit_output_result`)
    elif method != "fit":
        raise Error("RuntimeError: run: the table names a method the core does not run: " + method)
    called.result = verify_c_call(called.family, called.state, MEMBER_OP_FIT, x.address, x.rows(), x.cols(), x.dtype,
                                  y.address, y.rows(), y.cols(), y.dtype, 0, 0, MEMBER_F32, keys, values, block.keys,
                                  block.datas, block.ranks, block.shapes, block.dtypes, 0, 0, 0, 0, flags)
    _ = len(block.extents)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(x.shape)
    _ = len(y.shape)


# ---------------------------------------------------------------------------------------------------- the answers


def _take_named(handle: Int, name: String) raises -> ResultArray:
    """Field `name` of RESULT `handle` MOVED out (swapped with an empty field of the SAME NAME: the RESULT stays
    destructible and its outputs keep their order for `_bases`). Lane w695b: the field left behind was unnamed, so
    after a step's first output was moved out `_bases` counted the unnamed fields as an output of their own and every
    later output index named the one before it (pp.neighbors: output 1, the connectivities, read 'distances' again
    and was refused "the answer has no field 'distances.data'"). One short name copy per moved field."""
    var held = result_at(handle)
    for k in range(len(held[].arrays)):  # small-loop(one answer's fields: a handful)
        if held[].arrays[k].name == name:
            var f = ResultArray(name.copy(), MEMBER_I64, 1, 0, 0, List[UInt8]())
            swap(f, held[].arrays[k])
            return f^
    raise Error("RuntimeError: run: the answer has no field " + py_str_repr(name))


def _has(handle: Int, name: String) raises -> Bool:
    var held = result_at(handle)
    for k in range(len(held[].arrays)):  # small-loop(one answer's fields)
        if held[].arrays[k].name == name:
            return True
    return False


def _bases(handle: Int) raises -> List[String]:
    """The answer's outputs in order: each field's name before its first '.', the reserved '@' fields left out."""
    var out = List[String]()
    var held = result_at(handle)
    for k in range(len(held[].arrays)):  # small-loop(one answer's fields)
        var name = held[].arrays[k].name.copy()
        if name.startswith("@"):
            continue
        var parts = name.split(".")
        var base = String(parts[0])
        if len(out) == 0 or out[len(out) - 1] != base:
            out.append(base^)
    return out^


def _shape(f: ResultArray) -> List[Int]:
    var out = List[Int]()
    for a in range(f.rank):  # small-loop(a field's axes: at most 8)
        out.append(f.extent(a))
    return out^


def _array_element(slot: Int, key: String, var f: ResultArray) -> ScdElement:
    """A dense field as an owned element (moved, no copy): an array, a rank-0 field a numeric scalar."""
    var e = ScdElement(slot, key.copy(), SCD_NUMERIC_SCALAR if f.rank == 0 else SCD_ARRAY)
    e.shape = _shape(f)
    if f.dtype == RESULT_DTYPE_TEXT and f.rank > 0:
        e.kind = SCD_STRING_ARRAY
    e.data = scd_owned(f^)
    return e^


def _csr_element(handle: Int, prefix: String, slot: Int, key: String, shape: List[Int]) raises -> ScdElement:
    """The CSR parts `<prefix>data`, `indices`, `indptr` (and `shape`, unless `shape` is given) of RESULT `handle` as
    an owned CSR element (moved, no copy)."""
    var e = ScdElement(slot, key.copy(), SCD_CSR)
    e.data = scd_owned(_take_named(handle, prefix + "data"))
    e.indices = scd_owned(_take_named(handle, prefix + "indices"))
    e.indptr = scd_owned(_take_named(handle, prefix + "indptr"))
    if len(shape) == 2:
        e.shape = shape.copy()
    elif _has(handle, prefix + "shape"):
        var sh = _take_named(handle, prefix + "shape")
        var p = _I64P(unsafe_from_address=Int(sh.data.unsafe_ptr()))
        e.shape = [Int(p[0]), Int(p[1])]
        # (lane w686a) named again past the two reads through `p`: the address was `sh`'s last named use, so Mojo
        # freed it before the reads, which then took the allocator's free-list words (the first 16 bytes) as the shape
        _ = len(sh.data)
    else:
        var n = e.indptr.count() - 1
        e.shape = [n, n]  # a square graph (PAGA's groups, PhenoGraph's cells: the schema's csr_shape)
    return e^


def _item_element(handle: Int, which: Int, slot: Int, key: String, sparse: Bool, shape: List[Int]) raises -> ScdElement:
    """Output `which` of a function's answer (its outputs in order): dense, or (`sparse`) its CSR parts."""
    var bases = _bases(handle)
    if which < 0 or which >= len(bases):
        raise Error("RuntimeError: run: the answer has no output " + String(which))
    if sparse:
        return _csr_element(handle, bases[which] + ".", slot, key, shape)
    return _array_element(slot, key, _take_named(handle, bases[which]))


def _whole_element(handle: Int, slot: Int, key: String) raises -> ScdElement:
    """The call's one answer: a CSR record (data / indices / indptr / shape at its root, or under its one output's
    name), else its first field."""
    if _has(handle, String("indptr")):
        return _csr_element(handle, String(""), slot, key, List[Int]())
    var bases = _bases(handle)
    if len(bases) == 0:
        raise Error("RuntimeError: run: the call answered nothing")
    if _has(handle, bases[0] + ".indptr"):
        return _csr_element(handle, bases[0] + ".", slot, key, List[Int]())
    return _array_element(slot, key, _take_named(handle, bases[0]))


def _present(state: Int, name: String) raises -> Int:
    """Fitted attribute `name` as presented: a RESULT handle (the caller frees it)."""
    return verify_c_present(state, name)


struct _Held(Movable):
    """A RESULT freed when it goes. Mojo frees a local at its LAST NAMED USE (AGENTS.md part 6), and reading `handle`
    is a use: every reader names the guard again (`_ = held.handle`) after its last read THROUGH the handle, or the
    RESULT is freed before that read (lane w695b: every attribute output of a run was refused "result ... is not a
    live result", pp.pca's varm['PCs'] first)."""
    var handle: Int

    def __init__(out self, handle: Int):
        self.handle = handle

    def __del__(deinit self):
        verify_c_result_free(self.handle)


def _attr_element(state: Int, name: String, slot: Int, key: String) raises -> ScdElement:
    var held = _Held(_present(state, name))
    var f = _take_named(held.handle, name)
    _ = held.handle
    return _array_element(slot, key, f^)


def _attr_csr(state: Int, name: String, slot: Int, key: String) raises -> ScdElement:
    """A CSR attribute (PAGA's connectivities_, PhenoGraph's graph_) as presented: its parts by name (`<name>.data`,
    ...), else its three items in the order the C library presents a CSR container (indptr, indices, data)."""
    var held = _Held(_present(state, name))
    if _has(held.handle, name + ".indptr"):
        var parts = _csr_element(held.handle, name + ".", slot, key, List[Int]())
        _ = held.handle
        return parts^
    var r = result_at(held.handle)
    var at = List[Int]()
    for k in range(len(r[].arrays)):  # small-loop(the attribute's fields: three)
        if not r[].arrays[k].name.startswith("@"):
            at.append(k)
    if len(at) != 3:
        raise Error("RuntimeError: run: the attribute " + py_str_repr(name) + " is not a CSR matrix")
    var e = ScdElement(slot, key.copy(), SCD_CSR)
    var f0 = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
    var f1 = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
    var f2 = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
    swap(f0, r[].arrays[at[0]])
    swap(f1, r[].arrays[at[1]])
    swap(f2, r[].arrays[at[2]])
    _ = held.handle  # the RESULT lives past the reads and swaps through `r`
    e.indptr = scd_owned(f0^)
    e.indices = scd_owned(f1^)
    e.data = scd_owned(f2^)
    var n = e.indptr.count() - 1
    e.shape = [n, n]
    return e^


def _transposed(var f: ResultArray) raises -> ResultArray:
    """A (rows, cols) field as its (cols, rows) transpose in C order (Scanpy's `components_.T`, varm['PCs']): one
    pass, the output's rows split across the host's cores."""
    if f.rank != 2:
        return f^
    var rows = f.rows
    var cols = f.cols
    var width = member_dtype_bytes(f.dtype)
    var data = List[UInt8](length=max(rows * cols * width, 8), fill=UInt8(0))
    var src = Int(f.data.unsafe_ptr())
    var dst = Int(data.unsafe_ptr())
    var units = names_tasks(cols, rows * cols)
    var chunk = host_predict_chunk(max(1, cols), units)

    def task(unit: Int) {imm chunk, imm cols, imm rows, imm width, imm src, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, cols)):
            for i in range(rows):
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + (j * rows + i) * width),
                              src=_U8P(unsafe_from_address=src + (i * cols + j) * width), count=width)

    host_parallelize(task, units)
    _ = len(f.data)
    return ResultArray(String(""), f.dtype, 2, cols, rows, data^)


def _as_bool(var f: ResultArray) raises -> ResultArray:
    """A 0 / 1 field (HighlyVariableGenes' highly_variable_: int32 words) as one byte per element, the bool column
    Scanpy stores (parity row P27; was NumPy's astype(bool) in Python and as.logical in R). One pass, split across the
    host's cores, the dtype chosen once outside it."""
    if f.dtype == MEMBER_BOOL:
        return f^
    var n = f.count()
    var data = List[UInt8](length=max(n, 1), fill=UInt8(0))
    var src = Int(f.data.unsafe_ptr())
    var dst = Int(data.unsafe_ptr())
    var dtype = f.dtype
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)

    def task(unit: Int) {imm chunk, imm n, imm dtype, imm src, imm dst}:
        var d = _U8P(unsafe_from_address=dst)
        var lo = unit * chunk
        var hi = min((unit + 1) * chunk, n)
        if dtype == MEMBER_I32:
            var p = _I32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = UInt8(1) if p[i] != 0 else UInt8(0)
        elif dtype == MEMBER_F32:
            var p = _F32P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = UInt8(1) if p[i] != 0 else UInt8(0)
        elif dtype == MEMBER_F64:
            var p = _F64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = UInt8(1) if p[i] != 0 else UInt8(0)
        elif dtype == MEMBER_I64:
            var p = _I64P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = UInt8(1) if p[i] != 0 else UInt8(0)
        else:
            var p = _U8P(unsafe_from_address=src)
            for i in range(lo, hi):
                d[i] = UInt8(1) if p[i] != 0 else UInt8(0)

    host_parallelize(task, units)
    _ = len(f.data)
    var out = ResultArray(String(""), MEMBER_BOOL, f.rank, f.rows, f.cols, data^)
    out.shape = f.shape.copy()
    return out^


def _field_int(f: ResultArray, i: Int) -> Int:
    """Element `i` of an integer field as an Int (a label, a count)."""
    var at = Int(f.data.unsafe_ptr())
    if f.dtype == MEMBER_I64:
        return Int(_I64P(unsafe_from_address=at)[i])
    if f.dtype == MEMBER_I32:
        return Int(_I32P(unsafe_from_address=at)[i])
    if f.dtype == MEMBER_F64:
        return Int(_F64P(unsafe_from_address=at)[i])
    if f.dtype == MEMBER_F32:
        return Int(_F32P(unsafe_from_address=at)[i])
    return Int(_U8P(unsafe_from_address=at)[i])


def _text_field(values: List[String]) -> ResultArray:
    return field_text(String(""), values)


def _labels_element(state: Int, slot: Int, key: String, numbered: Bool) raises -> ScdElement:
    """A clustering's labels_ as the categorical Scanpy writes: `numbered` (tl.leiden / tl.louvain) codes = the labels,
    categories '0' .. str(n_communities_ - 1); else (PhenoGraph) Categorical(labels_): the distinct labels ascending
    as numeric categories and each cell's code among them (one pass over the cells for the codes; the categories from
    a presence table over the labels' range, which is the community count)."""
    var held = _Held(_present(state, String("labels_")))
    var labels = _take_named(held.handle, String("labels_"))
    _ = held.handle
    var n = labels.count()
    var e = ScdElement(slot, key.copy(), SCD_CATEGORICAL)
    e.shape = [n]
    if numbered:
        var count_held = _Held(_present(state, String("n_communities_")))
        var count_field = _take_named(count_held.handle, String("n_communities_"))
        _ = count_held.handle
        var count = _field_int(count_field, 0)
        var names = List[String](capacity=max(count, 1))
        for c in range(count):  # small-loop(the communities: their names, once per run)
            names.append(String(c))
        e.data = scd_owned(labels^)
        e.categories = scd_owned(_text_field(names))
        return e^
    var wide = _as_i64(labels^)
    var src = Int(wide.data.unsafe_ptr())
    var units = names_tasks(n, n)
    var chunk = host_predict_chunk(max(1, n), units)
    # the labels' range: each task's least and greatest, then the few task answers
    var lows = List[Int64](length=units, fill=Int64(9223372036854775807))
    var highs = List[Int64](length=units, fill=Int64(-9223372036854775807))
    var lp = _I64P(unsafe_from_address=Int(lows.unsafe_ptr()))
    var hp = _I64P(unsafe_from_address=Int(highs.unsafe_ptr()))

    def bounds(unit: Int) {imm chunk, imm n, imm src, imm lp, imm hp}:
        var p = _I64P(unsafe_from_address=src)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):
            if p[i] < lp[unit]:
                lp[unit] = p[i]
            if p[i] > hp[unit]:
                hp[unit] = p[i]

    host_parallelize(bounds, units)
    var lo = Int64(9223372036854775807)
    var hi = Int64(-9223372036854775807)
    for unit in range(units):  # small-loop(the task answers)
        lo = min(lo, lows[unit])
        hi = max(hi, highs[unit])
    var span = Int(hi - lo) + 1 if n > 0 else 0
    # which labels occur: one flag table per task (the labels' span is the community count), merged after
    var seen = List[UInt8](length=max(units * span, 1), fill=UInt8(0))
    var sp = Int(seen.unsafe_ptr())

    def presence(unit: Int) {imm chunk, imm n, imm src, imm sp, imm span, imm lo}:
        var p = _I64P(unsafe_from_address=src)
        var flags = _U8P(unsafe_from_address=sp + unit * span)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):
            flags[Int(p[i] - lo)] = 1

    if n > 0:
        host_parallelize(presence, units)
    var code_of = List[Int64](length=max(span, 1), fill=Int64(-1))
    var categories = List[UInt8](length=max(span * 8, 8), fill=UInt8(0))
    var cp = _I64P(unsafe_from_address=Int(categories.unsafe_ptr()))
    var m = 0
    for v in range(span):  # small-loop(the distinct labels, ascending: the communities)
        var any = False
        for unit in range(units):  # small-loop(the task tables)
            if seen[unit * span + v] != 0:
                any = True
                break
        if any:
            code_of[v] = Int64(m)
            cp[m] = Int64(v) + lo
            m += 1
    var codes = List[UInt8](length=max(n * 8, 8), fill=UInt8(0))
    var dst = Int(codes.unsafe_ptr())
    var cop = Int(code_of.unsafe_ptr())

    def code(unit: Int) {imm chunk, imm n, imm src, imm dst, imm cop, imm lo}:
        var p = _I64P(unsafe_from_address=src)
        var d = _I64P(unsafe_from_address=dst)
        var table = _I64P(unsafe_from_address=cop)
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):
            d[i] = table[Int(p[i] - lo)]

    if n > 0:
        host_parallelize(code, units)
    _ = len(wide.data)  # read through its address by the passes above
    _ = len(seen)
    _ = len(code_of)
    e.data = scd_owned(ResultArray(String(""), MEMBER_I64, 1, n, 0, codes^))
    e.categories = scd_owned(ResultArray(String(""), MEMBER_I64, 1, m, 0, categories^))
    return e^


# ---------------------------------------------------------------------------------------------------- writing


def _ensure_parents(mut s: ScdState, key: String) raises:
    """Every parent path of an uns key held as a dict element (the h5ad writer's groups; AnnData's nested dicts)."""
    var parts = key.split("/")
    var path = String("")
    for p in range(len(parts) - 1):  # small-loop(the parts of one uns path)
        if p > 0:
            path += "/"
        path += String(parts[p])
        if scd_find(s, SCD_SLOT_UNS, path) < 0:
            scd_store(s, ScdElement(SCD_SLOT_UNS, path.copy(), SCD_DICT))


def _store(mut run: _Run, s: _StatePtr, var e: ScdElement, form: String) raises:
    """An output into the container (module note, step 4) and its answer row: uns entries by their root (form 'uns'),
    every other element by its key. A matrix written to the feature columns is a feature embedding (an SCE's rowData
    names both: its PCs go to varm, which the R front-end packages as a rowData matrix column)."""
    if e.slot == SCD_SLOT_VAR and len(e.shape) == 2:
        e.slot = SCD_SLOT_VARM
    var slot = e.slot
    var key = e.key.copy()
    if slot == SCD_SLOT_UNS:
        _ensure_parents(s[], key)
    scd_store(s[], e^)
    if slot == SCD_SLOT_UNS:
        var root = String(key.split("/")[0])
        run.wrote(slot, root, String("uns"))
        if form == "recarray":
            run.wrote(slot, key, form)
    else:
        run.wrote(slot, key, String("element"))


def _scalar_bytes(dtype: Int, value: Int, number: Float64) -> List[UInt8]:
    var data = List[UInt8](length=8, fill=UInt8(0))
    var at = Int(data.unsafe_ptr())
    if dtype == MEMBER_I64:
        _I64P(unsafe_from_address=at)[] = Int64(value)
    elif dtype == MEMBER_F64:
        _F64P(unsafe_from_address=at)[] = number
    else:
        _U8P(unsafe_from_address=at)[] = UInt8(value)
    return data^


def _put_json(mut run: _Run, s: _StatePtr, key: String, doc: JsonDoc, node: Int, member: Bool) raises:
    """A JSON answer of the plan (args, params, const, key, spatial_meta, ...) as uns entries under `key`: a dict as
    its members, a scalar as a numeric scalar, a str as a string, a list of numbers as an array, a list of str as a
    string array. A None answer is not written (Python's front-end skipped a None output); a None MEMBER of a dict
    answer is kept as a numeric scalar of dtype MEMBER_NONE (Scanpy's uns['log1p'] = {'base': None}: the language's
    null when read back)."""
    var kind = json_kind(doc, node) if node >= 0 else JSON_NULL
    if kind == JSON_NULL:
        if member:
            var none = ScdElement(SCD_SLOT_UNS, key.copy(), SCD_NUMERIC_SCALAR)
            none.data = scd_owned(ResultArray(String(""), MEMBER_NONE, 0, 0, 0, List[UInt8]()))
            _store(run, s, none^, String("uns"))
        return
    if kind == JSON_OBJECT:
        if scd_find(s[], SCD_SLOT_UNS, key) < 0:
            _store(run, s, ScdElement(SCD_SLOT_UNS, key.copy(), SCD_DICT), String("uns"))
        for i in range(json_count(doc, node)):  # small-loop(a dict answer's members)
            _put_json(run, s, key + "/" + doc.names[node][i], doc, doc.kids[node][i], True)
        return
    if kind == JSON_STRING:
        var values: List[String] = [json_string(doc, node)]
        var e = ScdElement(SCD_SLOT_UNS, key.copy(), SCD_STRING)
        e.data = scd_owned(_text_field(values))
        _store(run, s, e^, String("uns"))
        return
    if kind == JSON_TRUE or kind == JSON_FALSE or kind == JSON_NUMBER:
        var dtype = MEMBER_BOOL
        var whole = 1 if kind == JSON_TRUE else 0
        var number = 0.0
        if kind == JSON_NUMBER:
            var token = doc.text[node].copy()
            if _is_integer_token(token):
                dtype = MEMBER_I64
                whole = json_number_int(doc, node)
            else:
                dtype = MEMBER_F64
                number = _number(token)
        var e = ScdElement(SCD_SLOT_UNS, key.copy(), SCD_NUMERIC_SCALAR)
        e.data = scd_owned(ResultArray(String(""), dtype, 0, 1, 0, _scalar_bytes(dtype, whole, number)))
        _store(run, s, e^, String("uns"))
        return
    # a list
    var v = _json_value(doc, node, key)
    if v.kind == SCHEMA_VALUE_TEXT:
        var e = ScdElement(SCD_SLOT_UNS, key.copy(), SCD_STRING_ARRAY)
        e.data = scd_owned(_text_field(v.texts))
        e.shape = [len(v.texts)]
        _store(run, s, e^, String("uns"))
        return
    var n = len(v.numbers)
    var exact = len(v.exact) == n and n > 0
    var data = List[UInt8](length=max(n * 8, 8), fill=UInt8(0))
    for i in range(n):  # small-loop(a list answer's numbers)
        if exact:
            _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[i] = v.exact[i]
        else:
            _F64P(unsafe_from_address=Int(data.unsafe_ptr()))[i] = v.numbers[i]
    var e = ScdElement(SCD_SLOT_UNS, key.copy(), SCD_ARRAY)
    e.data = scd_owned(ResultArray(String(""), MEMBER_I64 if exact else MEMBER_F64, 1, n, 0, data^))
    e.shape = [n]
    _store(run, s, e^, String("uns"))


def _frame(mut run: _Run, s: _StatePtr, key: String, var index: ResultArray, has_index: Bool, columns: List[String],
           form: String) raises:
    """An uns data frame (formats/single_cell_data.mojo: data its index, categories its column order); its columns are
    stored by the caller as the elements '<key>/<column>' (`_store`)."""
    var e = ScdElement(SCD_SLOT_UNS, key.copy(), SCD_DATAFRAME)
    if has_index:
        e.shape = [index.count()]
        e.data = scd_owned(index^)
    e.categories = scd_owned(_text_field(columns))
    _store(run, s, e^, form)


def _row_field(f: ResultArray, row: Int) -> ResultArray:
    """Row `row` of a (rows, cols) field as a vector field (one block copy of the row)."""
    var width = member_dtype_bytes(f.dtype)
    var n = f.cols
    var data = List[UInt8](length=max(n * width, 8), fill=UInt8(0))
    if n > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr())),
                      src=_U8P(unsafe_from_address=Int(f.data.unsafe_ptr()) + row * n * width), count=n * width)
    return ResultArray(String(""), f.dtype, 1, n, 0, data^)


def _rank_genes(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, key: String, doc: JsonDoc, pack: Int,
                handle: Int) raises:
    """Scanpy's uns layout of rank_genes_groups (the old `_rank_genes` of both front-ends): params; names, scores,
    pvals, pvals_adj, logfoldchanges as frames whose columns are the groups (the categories of obs[groupby] at the
    answer's codes; NumPy record arrays in Python: form 'recarray'), names' values the gene names; pts / pts_rest as
    frames indexed by the genes, their columns the pts groups."""
    var params = json_member(doc, pack, "params")
    _put_json(run, s, key + "/params", doc, params, False)
    var slot = vocab.slot(json_string(doc, json_member(doc, pack, "slot")))
    var column = _element_at(s, slot, json_string(doc, json_member(doc, pack, "groupby")), "the groupby column")
    if s[].elements[column].kind != SCD_CATEGORICAL:
        raise Error("ValueError: run: the groupby column is not categorical")
    var categories = _text_keys(s[].elements[column].categories)
    var genes = _text_keys(s[].elements[_element_at(s, SCD_SLOT_VAR, String(""), "the feature names")].data)
    var groups = _take_named(handle, String("groups"))
    var group_names = _names_at(categories, groups)
    var stats: List[String] = ["names", "scores", "pvals", "pvals_adj", "logfoldchanges"]
    for k in range(len(stats)):  # small-loop(the five statistics)
        if not _has(handle, stats[k]):
            continue
        var table = _take_named(handle, stats[k])
        var frame_key = key + "/" + stats[k]
        _frame(run, s, frame_key, ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]()), False, group_names,
               String("recarray"))
        for g in range(len(group_names)):  # driver-loop: over the groups (a frame's columns)
            var row = _row_field(table, g)
            if stats[k] == "names":
                var positions = _as_i64(row^)
                row = _taken_texts(genes, Int(positions.data.unsafe_ptr()), positions.count())
                _ = len(positions.data)  # read through its address above
            var e = _array_element(SCD_SLOT_UNS, frame_key + "/" + group_names[g], row^)
            _store(run, s, e^, String("uns"))
    if _has(handle, String("pts")):
        var pts_groups = _names_at(categories, _take_named(handle, String("pts_groups")))
        var all = _iota(len(genes))
        var which: List[String] = ["pts", "pts_rest"]
        for k in range(2):  # small-loop(the two frames)
            if not _has(handle, which[k]):
                continue
            var table = _take_named(handle, which[k])
            var frame_key = key + "/" + which[k]
            _frame(run, s, frame_key, _taken_texts(genes, Int(all.unsafe_ptr()), len(genes)), True, pts_groups,
                   String("uns"))
            for g in range(len(pts_groups)):  # driver-loop: over the pts groups (a frame's columns)
                var e = _array_element(SCD_SLOT_UNS, frame_key + "/" + pts_groups[g], _row_field(table, g))
                _store(run, s, e^, String("uns"))
        _ = len(all)


def _names_at(categories: List[ScoreLabelKey], codes: ResultArray) raises -> List[String]:
    """The category names at the codes (a few groups)."""
    var out = List[String]()
    for i in range(codes.count()):  # small-loop(the groups: a few)
        var c = _field_int(codes, i)
        if c < 0 or c >= len(categories):
            raise Error("RuntimeError: run: a group code " + String(c) + " is outside the categories")
        var bytes = List[UInt8](capacity=categories[c].count)
        var p = _U8P(unsafe_from_address=categories[c].address)
        for b in range(categories[c].count):  # small-loop(one group name's bytes)
            bytes.append(p[b])
        out.append(_text_of(bytes))
    return out^


def _long(values: ResultArray, bins: ResultArray, mut tiled: ResultArray, mut rows: ResultArray,
          mut flat: ResultArray) raises:
    """The core's long frame of a (rows, bins) table (formats/single_cell_names.mojo `long_frame_into`, natively)."""
    if values.rank != 2 or bins.count() != values.cols:
        raise Error("RuntimeError: run: a Ripley table is (rows, bins) with one bin per column")
    var cells = values.rows * values.cols
    var wv = member_dtype_bytes(values.dtype)
    var wb = member_dtype_bytes(bins.dtype)
    tiled = ResultArray(String(""), bins.dtype, 1, cells, 0, List[UInt8](length=max(cells * wb, 8), fill=UInt8(0)))
    rows = ResultArray(String(""), MEMBER_I64, 1, cells, 0, List[UInt8](length=max(cells * 8, 8), fill=UInt8(0)))
    flat = ResultArray(String(""), values.dtype, 1, cells, 0, List[UInt8](length=max(cells * wv, 8), fill=UInt8(0)))
    long_frame_into(Int(values.data.unsafe_ptr()), NAMES_F64 if values.dtype == MEMBER_F64 else NAMES_F32,
                    values.rows, values.cols, Int(bins.data.unsafe_ptr()),
                    NAMES_F64 if bins.dtype == MEMBER_F64 else NAMES_F32, Int(tiled.data.unsafe_ptr()),
                    Int(rows.data.unsafe_ptr()), Int(flat.data.unsafe_ptr()))


def _ripley(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, key: String, doc: JsonDoc, pack: Int,
            handle: Int) raises:
    """Squidpy's uns layout of gr.ripley (the old `_ripley_frames`): '<mode>_stat' a long frame (bins, the cluster as
    a categorical of the clusters' names, stats), 'sims_stat' a long frame (bins, the simulation as a categorical of
    its number, stats), 'bins' and 'pvalues'."""
    var mode = json_string(doc, json_member(doc, pack, "mode"))
    var cluster_key = json_string(doc, json_member(doc, pack, "cluster_key"))
    var slot = vocab.slot(json_string(doc, json_member(doc, pack, "slot")))
    var column = _element_at(s, slot, cluster_key, "the cluster column")
    if s[].elements[column].kind != SCD_CATEGORICAL:
        raise Error("ValueError: run: the cluster column is not categorical")
    var categories = _text_keys(s[].elements[column].categories)
    var bins = _take_named(handle, String("bins"))
    var cluster_names = _names_at(categories, _take_named(handle, String("clusters")))
    var frames: List[String] = [mode + "_stat", String("sims_stat")]
    var label_columns: List[String] = [cluster_key.copy(), String("simulations")]
    for k in range(2):  # small-loop(the two long frames)
        var table = _take_named(handle, frames[k])
        var tiled = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
        var rows = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
        var flat = ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]())
        _long(table, bins, tiled, rows, flat)
        var frame_key = key + "/" + frames[k]
        var order: List[String] = [String("bins"), label_columns[k].copy(), String("stats")]
        _frame(run, s, frame_key, ResultArray(String(""), MEMBER_I64, 1, 0, 0, List[UInt8]()), False, order,
               String("uns"))
        var n = tiled.count()
        _store(run, s, _array_element(SCD_SLOT_UNS, frame_key + "/bins", tiled^), String("uns"))
        var cat = ScdElement(SCD_SLOT_UNS, frame_key + "/" + label_columns[k], SCD_CATEGORICAL)
        cat.shape = [n]
        if k == 0:
            cat.categories = scd_owned(_text_field(cluster_names))
        else:
            var count = table.rows
            var numbers = List[UInt8](length=max(count * 8, 8), fill=UInt8(0))
            for r in range(count):  # small-loop(the simulations' numbers: their categories, once per run)
                _I64P(unsafe_from_address=Int(numbers.unsafe_ptr()))[r] = Int64(r)
            cat.categories = scd_owned(ResultArray(String(""), MEMBER_I64, 1, count, 0, numbers^))
        cat.data = scd_owned(rows^)
        _store(run, s, cat^, String("uns"))
        _store(run, s, _array_element(SCD_SLOT_UNS, frame_key + "/stats", flat^), String("uns"))
    _store(run, s, _array_element(SCD_SLOT_UNS, key + "/bins", bins^), String("uns"))
    _store(run, s, _array_element(SCD_SLOT_UNS, key + "/pvalues", _take_named(handle, String("pvalues"))),
           String("uns"))


def _autocorr(mut run: _Run, s: _StatePtr, key: String, doc: JsonDoc, pack: Int, handle: Int) raises:
    """Squidpy's gr.spatial_autocorr frame: one row per tested gene (index: the gene names at the answer's 'genes'),
    the plan's columns in its order, each the answer holds (the core chose them: lane w603)."""
    var genes = _text_keys(s[].elements[_element_at(s, SCD_SLOT_VAR, String(""), "the feature names")].data)
    var positions = _as_i64(_take_named(handle, String("genes")))
    var columns = json_member(doc, pack, "columns")
    var held = List[String]()
    for i in range(json_count(doc, columns)):  # small-loop(the frame's thirteen columns)
        var name = json_string(doc, json_item(doc, columns, i))
        if _has(handle, name):
            held.append(name^)
    _frame(run, s, key, _taken_texts(genes, Int(positions.data.unsafe_ptr()), positions.count()), True, held,
           String("uns"))
    # (lane w686a) named again past the read: `positions.count()` was its last named use, so Mojo freed its words
    # before `_taken_texts` read the gene positions through the address (AGENTS.md part 6; `_rank_genes` above does the
    # same). One length read per call, outside every loop.
    _ = len(positions.data)
    for i in range(len(held)):  # driver-loop: over the frame's columns
        _store(run, s, _array_element(SCD_SLOT_UNS, key + "/" + held[i], _take_named(handle, held[i])), String("uns"))


def _output(mut run: _Run, s: _StatePtr, vocab: _Vocabulary, doc: JsonDoc, o: Int, called: _Called) raises:
    """One output of the plan written (module note, step 4)."""
    var slot = vocab.slot(json_string(doc, json_member(doc, o, "slot")))
    var key_node = json_member(doc, o, "key")
    var key = String("") if json_kind(doc, key_node) == JSON_NULL else json_string(doc, key_node)
    var pack = json_member(doc, o, "pack")
    var kind = json_string(doc, json_member(doc, pack, "kind"))
    var what = json_member(doc, pack, "what")
    if slot == SCD_SLOT_UNS:
        if json_kind(doc, json_member(doc, o, "reset")) == JSON_TRUE:
            # the entry's first part reset once per run (Python's `adata.uns[root] = {}`)
            var root = String(key.split("/")[0])
            scd_drop_under(s[], SCD_SLOT_UNS, root)
            _store(run, s, ScdElement(SCD_SLOT_UNS, root^, SCD_DICT), String("uns"))
        # the entry itself replaced whole (Python's `node[path[-1]] = item`): what lay under its key goes first
        scd_drop_under(s[], SCD_SLOT_UNS, key)
    if kind == "json":
        if slot != SCD_SLOT_UNS:
            raise Error("RuntimeError: run: the plan writes a JSON answer outside uns: " + _slot_word(slot))
        _put_json(run, s, key, doc, json_member(doc, pack, "value"), False)
        return
    if kind == "result":
        _store(run, s, _whole_element(called.result, slot, key), String("element"))
        return
    if kind == "attr" or kind == "attr?":
        var name = json_string(doc, what)
        if kind == "attr?":
            # an optional statistic: absent for these settings, or answered EMPTY ("empty when there is none"), is not
            # written (parity row P03)
            var e = ScdElement(slot, key.copy(), SCD_ARRAY)
            var present = True
            try:
                e = _attr_element(called.state, name, slot, key)
            except problem:
                # absent for these settings: the class's AttributeError (Python's getattr(model, what, None)); any
                # other refusal is the run's
                if not String(problem).startswith("AttributeError"):
                    raise problem^
                present = False
            if not present or e.data.count() == 0:
                return
            _store(run, s, e^, String("element"))
            return
        _store(run, s, _attr_element(called.state, name, slot, key), String("element"))
        return
    if kind == "attr_T":
        var name = json_string(doc, what)
        var held = _Held(_present(called.state, name))
        var f = _take_named(held.handle, name)
        _ = held.handle
        _store(run, s, _array_element(slot, key, _transposed(f^)), String("element"))
        return
    if kind == "mask":
        var name = json_string(doc, what)
        var held = _Held(_present(called.state, name))
        var f = _take_named(held.handle, name)
        _ = held.handle
        _store(run, s, _array_element(slot, key, _as_bool(f^)), String("element"))
        return
    if kind == "labels" or kind == "label_values":
        _store(run, s, _labels_element(called.state, slot, key, kind == "labels"), String("element"))
        return
    if kind == "csr_item":
        var shape: List[Int] = [run.n_obs, run.n_obs]
        _store(run, s, _item_element(called.result, json_number_int(doc, what), slot, key, True, shape),
               String("element"))
        return
    if kind == "csr_result":
        _store(run, s, _whole_element(called.result, slot, key), String("element"))
        return
    if kind == "csr_attr":
        _store(run, s, _attr_csr(called.state, json_string(doc, what), slot, key), String("element"))
        return
    if kind == "csr_result_item" or kind == "result_item":
        _store(run, s, _item_element(called.result, json_number_int(doc, what), slot, key, kind == "csr_result_item",
                                     List[Int]()), String("element"))
        return
    if kind == "dict_result":
        var bases = _bases(called.result)
        for i in range(len(bases)):  # small-loop(the answer's outputs)
            _store(run, s, _array_element(slot, key + "/" + bases[i], _take_named(called.result, bases[i])),
                   String("element"))
        return
    if kind == "attrs":
        for i in range(json_count(doc, what)):  # small-loop(the named attributes: two)
            var pair = json_item(doc, what, i)
            var name = json_string(doc, json_item(doc, pair, 0))
            var attr = json_string(doc, json_item(doc, pair, 1))
            _store(run, s, _attr_element(called.state, attr, slot, key + "/" + name), String("element"))
        return
    if kind == "rank_genes":
        _rank_genes(run, s, vocab, key, doc, pack, called.result)
        return
    if kind == "ripley_frames":
        _ripley(run, s, vocab, key, doc, pack, called.result)
        return
    if kind == "autocorr_frame":
        _autocorr(run, s, key, doc, pack, called.result)
        return
    raise Error("RuntimeError: run: the plan names an output form the core does not know: " + kind)


# ---------------------------------------------------------------------------------------------------- the run


struct SingleCellWritten(Movable):
    """THE ANSWER (module note): one row per thing a run wrote."""
    var slots: List[String]
    var keys: List[String]
    var forms: List[String]

    def __init__(out self, var slots: List[String], var keys: List[String], var forms: List[String]):
        self.slots = slots^
        self.keys = keys^
        self.forms = forms^


def single_cell_run(s: _StatePtr, function: String, arguments: String, container_type: String,
                    modalities: List[String], given: String) raises -> SingleCellWritten:
    """ONE RUN of `function` with `arguments` (JSON text, Scanpy's names) on the container `s` under the vocabulary
    `container_type` (module note). `given`: '' (the container described by the core, `scd_describe`), else the
    caller's description of the object the container stands for (lane w657a: a front-end that lends only the elements
    single_cell_plan's 'reads' names describes the whole object, so the plan here is the plan it asked for)."""
    var contents = List[UInt8]()
    if given.byte_length() == 0:
        contents = scd_describe(s[], container_type, modalities)
    else:
        contents = _bytes(given)
    var doc = JsonDoc()
    var plan = single_cell_plan_build(doc, function, arguments, contents, container_type)
    var vocab = _Vocabulary(container_type)
    var run = _Run()
    run.n_obs = s[].n_obs
    var called = _Called()
    _call(run, s, vocab, doc, plan, called)
    var outputs = json_member(doc, plan, "outputs")
    for k in range(json_count(doc, outputs)):  # small-loop(the plan's output slots: a few)
        _output(run, s, vocab, doc, json_item(doc, outputs, k), called)
    # the caller's values that were no JSON values leave the container with the run (module note)
    scd_drop_under(s[], SCD_SLOT_UNS, String(_OBJECTS_ROOT))
    _ = len(run.words)  # read through their addresses by the call above (AGENTS.md part 6)
    _ = len(run.bytes)
    _ = len(run.texts)
    return SingleCellWritten(run.slots.copy(), run.keys.copy(), run.forms.copy())


def single_cell_run_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                             result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """adapters.single_cell.run's typed entry (table mojolearn.single_cell.run.v1, operation 0). addresses
    (SC_RUN_ADDRESSES 5): 0 function's text, 1 arguments' JSON text, 2 container_type's text, 3 modalities (TEXTS),
    4 contents' JSON text; ints (SC_RUN_INTS 8): 0 / 1 the two texts' byte lengths, 2 the container's C state, 3
    container_type's byte length, 4 / 5 modalities' byte length and item count, 6 modalities given, 7 contents' byte
    length (0: the container is described by the core). THE RESULT WORD: the RESULT minted, the TEXT fields slots, keys
    and forms (module note, THE ANSWER)."""
    try:
        if na != SC_RUN_ADDRESSES or np != SC_RUN_INTS or nf != SC_RUN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: single-cell run entry: the request layout differs")
        if operation != 0:
            raise Error("RuntimeError: unknown single-cell run operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var function = fn_text(a[_A_FUNCTION], q[_Q_FUNCTION_LEN])
        var arguments = fn_text(a[_A_ARGUMENTS], q[_Q_ARGUMENTS_LEN])
        var container_type = fn_text(a[_A_CONTAINER_TYPE], q[_Q_CONTAINER_TYPE_LEN])
        var given = String("")
        if q[_Q_CONTENTS_LEN] > 0:
            given = fn_text(a[_A_CONTENTS], q[_Q_CONTENTS_LEN])
        var modalities = List[String]()
        if fn_given(q, _Q_MODALITIES_GIVEN):
            modalities = names_text_list(a[_A_MODALITIES], q[_Q_MODALITIES_LEN], q[_Q_MODALITIES_COUNT])
        # the container resolved ONCE for the run (as write_h5ad resolves it: formats/h5ad_entry.mojo)
        var entry = member_state_find(q[_Q_CONTAINER])
        if entry[].family != SCD_FAMILY:
            raise Error("TypeError: run: container must be a mojolearn SingleCellData, got a state of family "
                + String(entry[].family))
        var s = scd_state_of(entry[].state)
        var written = single_cell_run(s, function, arguments, container_type, modalities, given)
        var fields = List[ResultArray]()
        fields.append(field_text(String("slots"), written.slots))
        fields.append(field_text(String("keys"), written.keys))
        fields.append(field_text(String("forms"), written.forms))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields_mint(fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
