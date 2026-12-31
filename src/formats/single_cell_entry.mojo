# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FRAMEWORK FRONT-ENDS' TYPED ENTRIES (lane extras-into-core, 2026-12-09; Andrew: "The [torch] and [anndata]
extras: these need to be put into core"): the planner (formats/single_cell_plan.mojo) and the name and layout functions
(formats/single_cell_names.mojo) through the generic C function call (core/schema/functions/single_cell.json; route
rows formats/function_rows_single_cell.mojo), so the AnnData / MuData front-end of every language decides nothing.

TABLE mojolearn.single_cell.plan.v1 (single_cell_plan_entry_v1)
  0 single_cell_plan
  addresses (SC_PLAN_ADDRESSES 5): 0 the plan out (UTF-8 JSON bytes), 1 function's text, 2 arguments' JSON text,
    3 contents' JSON text (the container's description), 4 the container's word ('anndata', 'mudata', 'sce')
  ints (SC_PLAN_INTS 5): 0 the output's capacity, 1 .. 4 the four texts' byte lengths
  THE RESULT WORD: the plan's byte count.

TABLE mojolearn.single_cell.functions.v1 (single_cell_fn_entry_v1)
  0 name_positions  1 intersect_names  2 long_frame  3 category_codes
  addresses (SC_FN_ADDRESSES 7): 0 the first TEXT COLUMN's bytes (name_positions' / category_codes' index,
    intersect_names' names), 1 name_positions' / category_codes' names' bytes, 2 missing_text's text, 3 the first array
    (name_positions' mask U8, intersect_names' counts I64, long_frame's values F32 / F64), 4 long_frame's bins (F32 /
    F64), 5 the first column's offsets, 6 the names' offsets (lane w663, task L2: each list of str is lent as ONE
    offsets + bytes block, core/text_column.mojo; was the items joined by chr(31))
  ints (SC_FN_INTS 29): 0 / 1 the first column's byte span and value count, 2 / 3 the names', 4 names given (the
    none_flag_word), 5 missing_text's byte length, 6 missing_text given, 7 the first array's rank, 8 .. 15 its
    extents, 16 its dtype (MEMBER code), 17 the bins' rank, 18 .. 25 their extents, 26 their dtype, 27 the first
    column's offset width (4 int32, 8 int64), 28 the names'
  THE RESULT WORD: the RESULT this entry mints (core/fn_entry_kit.mojo FnResult): name_positions' `positions`
  (int64; the schema marks them positions, so the C library gives them in the caller's index base); category_codes'
  `codes` (int64, the same lookup over a column's categories: codes are values, 0-based in every language);
  intersect_names' `keep` (uint8, one per name), `starts` (int64, one per list and the total), `subset`
  (uint8, one per list); long_frame's `bins` (the bins' dtype), `rows` (int64), `values` (the values' dtype), each
  rows * cols.

Host code on every column and mode (names and a small table: no kernel, no device state); the same entry is the
device row's. CARE: once per call; the texts are read in place (no copy but the planner's three JSON texts); every
pass over names or cells is split across the host's workers (formats/single_cell_names.mojo). State: none."""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnArray, fn_array, fn_text, FnResult, FnIntPtr, FN_F32, FN_F64, FN_I64, FN_U8
from core.fn_words import fn_given
from core.device_lent import LentAnswers
from core.device_write import DEVICE_ARRAY_BIT, on_device
from formats.long_frame_lent import long_frame_there
from core.host_ran import HOST_RAN_REPORTS
from core.result_array import result_ran_on_cpu
from core.member_dtypes import MEMBER_BOOL
from core.tensor_view import shape_text
from core.labels_score_keys import ScoreLabelKey
from formats.single_cell_plan import single_cell_plan
from formats.single_cell_names import (
    names_column_keys, name_positions, intersect_names, long_frame_into, NAMES_MISSING_TEXT, NAMES_F32, NAMES_F64,
)

comptime SC_PLAN_ABI = "mojolearn.single_cell.plan.v1"
comptime SC_PLAN_OPERATION_COUNT = 1
comptime SC_PLAN_OPERATIONS = "0 single_cell_plan -"
comptime SC_PLAN_ADDRESSES = 5
comptime SC_PLAN_INTS = 5
comptime SC_PLAN_FLOATS = 0

comptime SC_FN_ABI = "mojolearn.single_cell.functions.v1"
comptime SC_FN_OPERATION_COUNT = 4
comptime SC_FN_OPERATIONS = "0 name_positions -;1 intersect_names -;2 long_frame -;3 category_codes -"
comptime SC_FN_ADDRESSES = 7
comptime SC_FN_INTS = 29
comptime SC_FN_FLOATS = 0

comptime _OP_NAME_POSITIONS = 0
comptime _OP_INTERSECT_NAMES = 1
comptime _OP_LONG_FRAME = 2
comptime _OP_CATEGORY_CODES = 3

comptime _A_FIRST = 0
comptime _A_NAMES = 1
comptime _A_MISSING = 2
comptime _A_ARRAY = 3
comptime _A_BINS = 4
comptime _A_FIRST_OFFSETS = 5
comptime _A_NAMES_OFFSETS = 6
comptime _Q_FIRST_LEN = 0
comptime _Q_FIRST_COUNT = 1
comptime _Q_NAMES_LEN = 2
comptime _Q_NAMES_COUNT = 3
comptime _Q_NAMES_GIVEN = 4
comptime _Q_MISSING_LEN = 5
comptime _Q_MISSING_GIVEN = 6
comptime _Q_ARRAY_RANK = 7
comptime _Q_ARRAY_DTYPE = 16
comptime _Q_BINS_RANK = 17
comptime _Q_BINS_DTYPE = 26
comptime _Q_FIRST_WIDTH = 27
comptime _Q_NAMES_WIDTH = 28

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _plan(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """single_cell_plan: the plan's JSON bytes into the output (address 0, capacity int 0); their count."""
    var function = fn_text(a[unsafe_offset=1], q[unsafe_offset=1])
    var arguments = fn_text(a[unsafe_offset=2], q[unsafe_offset=2])
    var contents = fn_text(a[unsafe_offset=3], q[unsafe_offset=3])
    var container = fn_text(a[unsafe_offset=4], q[unsafe_offset=4])
    var bytes = single_cell_plan(function, arguments, contents, container)
    var length = len(bytes)
    if length > q[unsafe_offset=0]:
        raise Error("ValueError: mojolearn core: the single-cell plan has " + String(length)
            + " bytes, more than its output bound " + String(q[unsafe_offset=0]))
    if length > 0:
        if not a[unsafe_offset=0]:
            raise Error("RuntimeError: single-cell plan entry: no output")
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
    _ = bytes
    return length


def single_cell_plan_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                              result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The planner's typed entry (module note). The result word: the plan's byte count."""
    try:
        if na != SC_PLAN_ADDRESSES or np != SC_PLAN_INTS or nf != SC_PLAN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: single-cell plan entry: the request layout differs")
        if operation != 0:
            raise Error("RuntimeError: unknown single-cell plan operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        _IntP(unsafe_from_address=result)[] = _plan(a, q)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def _int64_field(mut r: FnResult, which: Int, values: List[Int64]) raises:
    """Field `which`: the int64 values, copied once (one block copy)."""
    var shape: List[Int] = [len(values)]
    var dst = r.alloc(which, shape)
    if len(values) > 0:
        var to = _U8P(unsafe_from_address=dst)
        var source = _U8P(unsafe_from_address=Int(values.unsafe_ptr()))
        unsafe_memcpy(dest=to, src=source, count=len(values) * 8)
    _ = values


def _uint8_field(mut r: FnResult, which: Int, values: List[UInt8]) raises:
    """Field `which`: the uint8 values, copied once (one block copy)."""
    var shape: List[Int] = [len(values)]
    var dst = r.alloc(which, shape)
    if len(values) > 0:
        var to = _U8P(unsafe_from_address=dst)
        var source = _U8P(unsafe_from_address=Int(values.unsafe_ptr()))
        unsafe_memcpy(dest=to, src=source, count=len(values))
    _ = values




def _name_positions(a: FnIntPtr, q: FnIntPtr, output: String) raises -> Int:
    """name_positions: the positions of the names (or of the mask's set entries, or every position) in the index,
    answered as `output` "positions". category_codes: the same lookup over a column's categories, answered as `output`
    "codes" (its schema gives it no mask). The two differ only in the C library's index base, which applies to the
    first (the schema marks it positions) and never to the second (codes are values): one body."""
    var index = names_column_keys(a[unsafe_offset=_A_FIRST], a[unsafe_offset=_A_FIRST_OFFSETS], q[unsafe_offset=_Q_FIRST_WIDTH], q[unsafe_offset=_Q_FIRST_COUNT])
    var names_given = fn_given(q, _Q_NAMES_GIVEN)
    var names = List[ScoreLabelKey]()
    if names_given:
        names = names_column_keys(a[unsafe_offset=_A_NAMES], a[unsafe_offset=_A_NAMES_OFFSETS], q[unsafe_offset=_Q_NAMES_WIDTH], q[unsafe_offset=_Q_NAMES_COUNT])
    var text = String(NAMES_MISSING_TEXT)
    if fn_given(q, _Q_MISSING_GIVEN):
        text = fn_text(a[unsafe_offset=_A_MISSING], q[unsafe_offset=_Q_MISSING_LEN])
    var mask = fn_array(a, q, _A_ARRAY, _Q_ARRAY_RANK, _Q_ARRAY_DTYPE)
    # lane w603 (2026-12-22): a one-byte boolean mask (MEMBER_BOOL, 0 false) is read as the same bytes as uint8 0 / 1
    # (single_cell_names.mojo `name_positions` counts entries != 0); no adapter converts its bool array any more
    if mask.given() and mask.dtype != FN_U8 and mask.dtype != MEMBER_BOOL:
        raise Error("TypeError: name_positions: the mask is a boolean or uint8 array of 0 / 1 entries")
    var positions = name_positions(index, names, names_given, mask.address, mask.count(), mask.given(), text)
    var out_names: List[String] = [output.copy()]
    var out_dtypes: List[Int] = [FN_I64]
    var r = FnResult(out_names^, out_dtypes^)
    _int64_field(r, 0, positions)
    _ = index^
    _ = names^
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(r.fields, "names are texts, looked up in host memory")
    return r.mint()


def _intersect_names(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """intersect_names: the keep flag of every name, each list's start, and which lists lose names."""
    var names = names_column_keys(a[unsafe_offset=_A_FIRST], a[unsafe_offset=_A_FIRST_OFFSETS], q[unsafe_offset=_Q_FIRST_WIDTH], q[unsafe_offset=_Q_FIRST_COUNT])
    var counts_array = fn_array(a, q, _A_ARRAY, _Q_ARRAY_RANK, _Q_ARRAY_DTYPE)
    if not counts_array.given() or counts_array.dtype != FN_I64 or counts_array.rank() != 1:
        raise Error("TypeError: intersect_names: counts is a one-dimensional int64 array (each list's length)")
    var lists = counts_array.dims[0]
    var counts = List[Int](capacity=lists)
    var src = _I64P(unsafe_from_address=counts_array.address)
    for j in range(lists):  # small-loop(the lists: a few modalities)
        counts.append(Int(src[unsafe_offset=j]))
    var answer = intersect_names(names, counts)
    var out_names: List[String] = [String("keep"), String("starts"), String("subset")]
    var out_dtypes: List[Int] = [FN_U8, FN_I64, FN_U8]
    var r = FnResult(out_names^, out_dtypes^)
    _uint8_field(r, 0, answer.keep)
    _int64_field(r, 1, answer.starts)
    _uint8_field(r, 2, answer.subset)
    _ = names^
    _ = answer^
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(r.fields, "names are texts, compared in host memory")
    return r.mint()


def _long_frame(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """long_frame: a (rows, cols) table and its cols bins as the three columns of a long frame."""
    var values = fn_array(a, q, _A_ARRAY, _Q_ARRAY_RANK, _Q_ARRAY_DTYPE)
    var bins = fn_array(a, q, _A_BINS, _Q_BINS_RANK, _Q_BINS_DTYPE)
    if not values.given() or values.rank() != 2:
        raise Error("ValueError: long_frame: values must be a two-dimensional array (rows, bins); got shape "
            + shape_text(values.dims))
    if not bins.given() or bins.rank() != 1 or bins.dims[0] != values.dims[1]:
        raise Error("ValueError: long_frame: bins must be a one-dimensional array of " + String(values.dims[1])
            + " values (one per column of values); got shape " + shape_text(bins.dims))
    var values_lent = on_device(values.dtype)
    var bins_lent = on_device(bins.dtype)
    values.dtype &= ~DEVICE_ARRAY_BIT
    bins.dtype &= ~DEVICE_ARRAY_BIT
    if (values.dtype != FN_F32 and values.dtype != FN_F64) or (bins.dtype != FN_F32 and bins.dtype != FN_F64):
        raise Error("TypeError: long_frame: values and bins are float32 or float64 arrays")
    var rows = values.dims[0]
    var cols = values.dims[1]
    var shape: List[Int] = [rows * cols]
    var out_names: List[String] = [String("bins"), String("rows"), String("values")]
    # the bins and the values keep their own dtypes (np.tile / reshape(-1) of the old `_ripley_frames`)
    var out_dtypes: List[Int] = [bins.dtype, FN_I64, values.dtype]
    var r = FnResult(out_names^, out_dtypes^)
    if (values_lent or bins_lent) and rows * cols > 0:  # an array lent on the device: the columns are laid out there and stay
        var left = LentAnswers(True)
        var bins_at = left.alloc(r, 0, shape)
        var rows_at = left.alloc(r, 1, shape)
        var values_at = left.alloc(r, 2, shape)
        long_frame_there(values.address, values_lent, values.dtype, bins.address, bins_lent, bins.dtype, rows, cols, bins_at,
                         rows_at, values_at)
        left.give(r)
        return r.mint()
    var bins_out = r.alloc(0, shape)
    var rows_out = r.alloc(1, shape)
    var values_out = r.alloc(2, shape)
    long_frame_into(values.address, NAMES_F64 if values.dtype == FN_F64 else NAMES_F32, rows, cols, bins.address,
                    NAMES_F64 if bins.dtype == FN_F64 else NAMES_F32, bins_out, rows_out, values_out)
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(r.fields, "the columns are laid out for the host's data frame")
    return r.mint()


def single_cell_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                            result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The name and layout functions' typed entry (module note). The result word: the RESULT minted."""
    try:
        if na != SC_FN_ADDRESSES or np != SC_FN_INTS or nf != SC_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: single-cell function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var handle = 0
        if operation == _OP_NAME_POSITIONS:
            handle = _name_positions(a, q, String("positions"))
        elif operation == _OP_CATEGORY_CODES:
            handle = _name_positions(a, q, String("codes"))
        elif operation == _OP_INTERSECT_NAMES:
            handle = _intersect_names(a, q)
        elif operation == _OP_LONG_FRAME:
            handle = _long_frame(a, q)
        else:
            raise Error("RuntimeError: unknown single-cell function " + String(operation))
        _IntP(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
