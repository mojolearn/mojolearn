# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S FUNCTION CALL (lane A2-R, 2026-12-06): one call of a public function of the core
(core/function_route.mojo: the plan of the function found once by its path, the call, its RESULT), the same path the C
API's mojolearn_function_call takes (capi/mojolearn_core_capi.mojo), so a Mojo user gets the same admission, refusal
texts and outputs. Core-side like mojo_api/member.mojo: it imports core only (never bindings/, capi/ or Python).

  id        `function_id(path)`: core/function_route.mojo `function_find`, ONCE per path (keep the id; a call looks
            nothing up by name)
  call      `function_call(id, keys, values, array_keys, arrays)`: named values (mojo_api/member.mojo named_*), arrays
            by key (`FunctionArray`: the caller's elements in one of the dtypes the core takes, row-major, a vector
            with cols 0), the visible scalars into one buffer and every array output kept in the call's RESULT
            (core/result_store.mojo), read back once each as float64 (one conversion by the core: result_copy) and
            the RESULT released before the call returns
  outputs   `FunctionOutputs`: each visible output by name, row-major float64 elements and its shape; an output
            absent for these values (`present` False) holds nothing; ABI 11: a complex output as its (re, im) parts,
            an entry-minted output read from the RESULT, and the call's warnings (`notices`, `notice_categories`)

THREADS (capi/mojolearn_core.h "THREADS"): a function is called one call at a time per process unless its plan says
MOJOLEARN_GIL_FREE (no function does yet): the caller serializes calls of this module; the core's device lock covers
the device. Serial by nature (one call); the function's body is parallel inside as its family is.
"""
from core.function_route import function_find, function_sizes, function_run, function_plan_at
from core.function_call import FunctionView, FUNCTION_SIZE_WORDS, FUNCTION_OUTPUT_SCALAR
from core.result_store import result_at, result_field, result_copy, result_release, RESULT_DTYPE_TEXT
from core.result_store import result_notice_at
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
# THE ONE dtype table's complex codes (lane W2-CORE's core/member_abi.mojo; capi/mojolearn_core.h MOJOLEARN_DTYPE_C64 /
# _C128)
from core.member_abi import MEMBER_C64 as _DTYPE_C64, MEMBER_C128 as _DTYPE_C128
from core.member_schema_types import SchemaValue
from mojo_api.member import mojo_api_error, text_labels, text_values


struct FunctionArray(Copyable, Movable):
    """One array argument: `rows` x `cols` (cols 0: a vector of `rows` elements) of `dtype` (MEMBER_F32 / _F64 / _I32 /
    _I64), row-major, held in the one list of its dtype. The caller's List is MOVED in (`FunctionArray.f64(xs^, ...)`):
    no copy of the elements (the Care rule: an adapter adds no copy of the data per call); a caller that keeps its list
    passes `xs.copy()`, its own choice. The view points at the list this value owns, alive for the call (lane
    AUDIT-A2-R: was one copy of every array into a byte buffer)."""

    var f32s: List[Float32]
    var f64s: List[Float64]
    var i32s: List[Int32]
    var i64s: List[Int64]
    # ABI 10 (decision (c)): TEXT labels (a metric's y_true / y_pred on str labels), packed once (`text_labels`: the
    # values' UTF-8 bytes, each NUL-ended, a NUL inside one refused), a vector of `rows` values
    var texts: List[UInt8]
    var rows: Int
    var cols: Int
    var dtype: Int

    def __init__(out self, rows: Int, cols: Int, dtype: Int):
        self.f32s = List[Float32]()
        self.f64s = List[Float64]()
        self.i32s = List[Int32]()
        self.i64s = List[Int64]()
        self.texts = List[UInt8]()
        self.rows = rows
        self.cols = cols
        self.dtype = dtype

    @staticmethod
    def text(values: List[String]) raises -> FunctionArray:
        """A TEXT array of labels (MOJOLEARN_DTYPE_TEXT, rank 1): the one packing copy of the values, the labels' form."""
        var a = FunctionArray(len(values), 0, RESULT_DTYPE_TEXT)
        a.texts = text_labels(values)
        return a^

    @staticmethod
    def _check(count: Int, rows: Int, cols: Int) raises:
        var want = rows * (cols if cols > 0 else 1)
        if rows < 0 or cols < 0 or count != want:
            raise mojo_api_error("an array of shape (" + String(rows) + ", " + String(cols) + ") holds "
                + String(want) + " elements, got " + String(count))

    @staticmethod
    def f64(var values: List[Float64], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_F64)
        a.f64s = values^
        return a^

    @staticmethod
    def f32(var values: List[Float32], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_F32)
        a.f32s = values^
        return a^

    @staticmethod
    def i32(var values: List[Int32], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_I32)
        a.i32s = values^
        return a^

    @staticmethod
    def i64(var values: List[Int64], rows: Int, cols: Int) raises -> FunctionArray:
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_I64)
        a.i64s = values^
        return a^

    def _address(self) -> Int:
        """The address of the elements (0 when there are none: a given array of no elements)."""
        if self.dtype == MEMBER_F64:
            return Int(self.f64s.unsafe_ptr()) if len(self.f64s) > 0 else 0
        if self.dtype == MEMBER_I32:
            return Int(self.i32s.unsafe_ptr()) if len(self.i32s) > 0 else 0
        if self.dtype == MEMBER_I64:
            return Int(self.i64s.unsafe_ptr()) if len(self.i64s) > 0 else 0
        if self.dtype == RESULT_DTYPE_TEXT:
            return Int(self.texts.unsafe_ptr()) if len(self.texts) > 0 else 0
        return Int(self.f32s.unsafe_ptr()) if len(self.f32s) > 0 else 0

    def view(self) -> FunctionView:
        """The core's view of it (no copy): valid while this value lives."""
        return FunctionView(self._address(), self.rows, self.cols, self.dtype)


struct FunctionOutputs(Movable):
    """The visible outputs of one call, in the function's order: `names[k]`, `present[k]` (False: absent for these
    values), `values[k]` its elements row-major as float64 (a scalar: one), `rows[k]` x `cols[k]` (cols 0: a vector;
    a rank above 2 is its row-major flat view)."""

    var names: List[String]
    var present: List[Bool]
    var values: List[List[Float64]]
    var rows: List[Int]
    var cols: List[Int]
    # ABI 10 (decision (a)): a TEXT output's values (get_feature_names_out's names; empty for every other output, whose
    # `values` hold its numbers)
    var texts: List[List[String]]
    # ABI 11 (THE ONE LIST row 2): the warnings the call left on its RESULT, in Python's order, and their categories
    # (1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning): the C API's mojolearn_result_notice
    var notices: List[String]
    var notice_categories: List[Int]

    def __init__(out self):
        self.names = List[String]()
        self.present = List[Bool]()
        self.values = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.texts = List[List[String]]()
        self.notices = List[String]()
        self.notice_categories = List[Int]()

    def text(self, name: String) raises -> List[String]:
        """TEXT output `name`'s values; refused in words when the function has no such output or it is absent."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        return self.texts[k].copy()

    def index(self, name: String) -> Int:
        """The position of output `name`, -1 when the function has none (a scan of its few outputs, once per read)."""
        for k in range(len(self.names)):  # small-loop(the function's visible outputs)
            if self.names[k] == name:
                return k
        return -1

    def get(self, name: String) raises -> List[Float64]:
        """Output `name`'s elements (row-major float64); refused in words when the function has no such output or it
        is absent for the call's values."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        return self.values[k].copy()


def function_id(path: String) raises -> Int:
    """The id of the public function at `path` ("metrics.r2_score"; a top-level one its bare name), refused in the
    core's words when the library has none: resolve it ONCE and keep it."""
    return function_find(path)


def function_call(id: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                  arrays: List[FunctionArray]) raises -> FunctionOutputs:
    """ONE CALL of function `id` (module note): refused in the core's words (the Python function's) as raised."""
    var views = List[FunctionView](capacity=len(arrays))
    for i in range(len(arrays)):  # small-loop(the call's arrays)
        views.append(arrays[i].view())
    var plan = function_plan_at(id)
    var n_scalars = len(plan[].scalars)
    var scalars = List[Float64](length=n_scalars if n_scalars > 0 else 1, fill=0.0)
    # the sizes say which outputs exist for these values (dtype -1: absent); no data is read
    var sizes = function_sizes(id, keys, values, array_keys, views)
    # no dst: every array output is kept in the RESULT (as the C smoke reads them) and copied out once below
    var handle = function_run(id, keys, values, array_keys, views, List[FunctionView](), Int(scalars.unsafe_ptr()),
                              n_scalars)
    _ = len(arrays)  # the views above read the arrays' bytes: alive past the call (AGENTS.md part 6)
    var out = FunctionOutputs()
    try:
        var s = 0
        for k in range(len(plan[].visible)):  # small-loop(the function's visible outputs)
            ref o = plan[].layout.outputs[plan[].visible[k]]
            var dtype = sizes[FUNCTION_SIZE_WORDS * k + 1]
            out.names.append(o.name.copy())
            out.texts.append(List[String]())
            if o.kind == FUNCTION_OUTPUT_SCALAR:
                var one: List[Float64] = [scalars[s] if s < len(scalars) else 0.0]
                s += 1
                out.present.append(dtype >= 0)
                out.values.append(one^)
                out.rows.append(1)
                out.cols.append(0)
                continue
            if dtype < 0 or handle == 0:
                out.present.append(False)
                out.values.append(List[Float64]())
                out.rows.append(0)
                out.cols.append(0)
                continue
            var kept = result_at(handle)
            ref field = kept[].arrays[result_field(kept, o.name)]
            if field.dtype == RESULT_DTYPE_TEXT:
                # a TEXT output (ABI 10, decision (a)): its NUL-ended values, split once
                out.texts[len(out.texts) - 1] = text_values(field.data)
                out.present.append(True)
                out.values.append(List[Float64]())
                out.rows.append(field.rows)
                out.cols.append(0)
                continue
            var count = field.rows * (field.cols if field.cols > 0 else 1)
            if field.dtype == _DTYPE_C64 or field.dtype == _DTYPE_C128:
                count *= 2  # ABI 11: a complex field read as its (re, im) parts (the header's DTYPES)
            var elements = List[Float64](length=count, fill=0.0)
            if count > 0:
                result_copy(field, Int(elements.unsafe_ptr()), count * 8, MEMBER_F64)
            out.present.append(True)
            out.values.append(elements^)
            out.rows.append(field.rows)
            out.cols.append(field.cols)
        if handle != 0:
            # ABI 11: the call's warnings (core/result_store.mojo `result_notice_at`, the C API's mojolearn_result_notice)
            var at = 0
            while True:  # small-loop(the call's warnings: a handful)
                var category = -1
                var text = String("")
                if not result_notice_at(handle, at, category, text):
                    break
                out.notices.append(text^)
                out.notice_categories.append(category)
                at += 1
    finally:
        if handle != 0:
            result_release(handle)
    _ = len(scalars)
    return out^
