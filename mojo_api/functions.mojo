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
            absent for these values (`present` False) holds nothing

THREADS (capi/mojolearn_core.h "THREADS"): a function is called one call at a time per process unless its plan says
MOJOLEARN_GIL_FREE (no function does yet): the caller serializes calls of this module; the core's device lock covers
the device. Serial by nature (one call); the function's body is parallel inside as its family is.
"""
from std.memory import unsafe_memcpy
from core.function_route import function_find, function_sizes, function_run, function_plan_at
from core.function_call import FunctionView, FUNCTION_SIZE_WORDS, FUNCTION_OUTPUT_SCALAR
from core.result_store import result_at, result_field, result_copy, result_release
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_schema_types import SchemaValue
from mojo_api.member import mojo_api_error


struct FunctionArray(Copyable, Movable):
    """One array argument: its elements' bytes (row-major), `rows` x `cols` (cols 0: a vector of `rows` elements) of
    `dtype` (MEMBER_F32 / _F64 / _I32 / _I64). Made once from the caller's List (one copy into the byte buffer the
    view points at, kept alive by this value for the call)."""

    var bytes: List[UInt8]
    var rows: Int
    var cols: Int
    var dtype: Int

    def __init__(out self, var bytes: List[UInt8], rows: Int, cols: Int, dtype: Int):
        self.bytes = bytes^
        self.rows = rows
        self.cols = cols
        self.dtype = dtype

    @staticmethod
    def _of[T: DType](values: List[Scalar[T]], rows: Int, cols: Int, dtype: Int) raises -> FunctionArray:
        var count = rows * (cols if cols > 0 else 1)
        if rows < 0 or cols < 0 or len(values) != count:
            raise mojo_api_error("an array of shape (" + String(rows) + ", " + String(cols) + ") holds "
                + String(count) + " elements, got " + String(len(values)))
        var size = count * (8 if dtype == MEMBER_F64 or dtype == MEMBER_I64 else 4)
        var bytes = List[UInt8](length=size, fill=0)
        if size > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())),
                          count=size)
        return FunctionArray(bytes^, rows, cols, dtype)

    @staticmethod
    def f64(values: List[Float64], rows: Int, cols: Int) raises -> FunctionArray:
        return FunctionArray._of[DType.float64](values, rows, cols, MEMBER_F64)

    @staticmethod
    def f32(values: List[Float32], rows: Int, cols: Int) raises -> FunctionArray:
        return FunctionArray._of[DType.float32](values, rows, cols, MEMBER_F32)

    @staticmethod
    def i32(values: List[Int32], rows: Int, cols: Int) raises -> FunctionArray:
        return FunctionArray._of[DType.int32](values, rows, cols, MEMBER_I32)

    @staticmethod
    def i64(values: List[Int64], rows: Int, cols: Int) raises -> FunctionArray:
        return FunctionArray._of[DType.int64](values, rows, cols, MEMBER_I64)

    def view(self) -> FunctionView:
        """The core's view of it (no copy): valid while this value lives."""
        return FunctionView(Int(self.bytes.unsafe_ptr()) if len(self.bytes) > 0 else 0, self.rows, self.cols,
                            self.dtype)


struct FunctionOutputs(Movable):
    """The visible outputs of one call, in the function's order: `names[k]`, `present[k]` (False: absent for these
    values), `values[k]` its elements row-major as float64 (a scalar: one), `rows[k]` x `cols[k]` (cols 0: a vector;
    a rank above 2 is its row-major flat view)."""

    var names: List[String]
    var present: List[Bool]
    var values: List[List[Float64]]
    var rows: List[Int]
    var cols: List[Int]

    def __init__(out self):
        self.names = List[String]()
        self.present = List[Bool]()
        self.values = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()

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
            var count = field.rows * (field.cols if field.cols > 0 else 1)
            var elements = List[Float64](length=count, fill=0.0)
            if count > 0:
                result_copy(field, Int(elements.unsafe_ptr()), count * 8, MEMBER_F64)
            out.present.append(True)
            out.values.append(elements^)
            out.rows.append(field.rows)
            out.cols.append(field.cols)
    finally:
        if handle != 0:
            result_release(handle)
    _ = len(scalars)
    return out^
