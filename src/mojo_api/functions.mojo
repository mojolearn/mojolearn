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
MOJOLEARN_GIL_FREE (no function does yet): THE CORE takes that process-wide lock itself (core/function_route.mojo
`function_run`, core/process_lock.mojo), so a caller may call from any thread and serializes nothing; the core's
device lock covers the device. Serial by nature (one call); the function's body is parallel inside as its family is.
"""
from core.function_route import function_find, function_run, function_plan_at
from core.function_call import FunctionView, FUNCTION_OUTPUT_SCALAR
from core.result_store import result_at, result_copy, result_release, RESULT_DTYPE_TEXT, ResultArray
from core.result_store import result_notice_at
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
# THE ONE dtype table's complex codes (lane W2-CORE's core/member_abi.mojo; capi/mojolearn_core.h MOJOLEARN_DTYPE_C64 /
# _C128)
from core.member_abi import MEMBER_C64, MEMBER_C128
from core.member_abi import MEMBER_U8, MEMBER_I8, MEMBER_U32, MEMBER_BF16
# lane forms-b round 2: a state handle a function answers, owned by an AnsweredState and freed once
from core.member_abi import MEMBER_ESTIMATOR
from core.member_state_ops import member_state_free
from core.member_host_params import member_host_estimator_value
from core.member_schema_types import SchemaValue
from mojo_api.member import mojo_api_error, text_labels, text_values, named_text
# lane adapters-thin (K3, K5): the one nested-RESULT reading and the one tree packer
from mojo_api.member import result_nested_count, result_field_f64, TreeValue
from std.memory import bitcast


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
    # ABI 11 (THE ONE dtype table; GEN's Mojo API need, lane AUDIT-W2-CAPI): uint8 / int8 / uint32 / bfloat16-bits
    # elements (complex64 travels in `f32s`, complex128 in `f64s`, as their (re, im) parts)
    var u8s: List[UInt8]
    var i8s: List[Int8]
    var u32s: List[UInt32]
    var bf16s: List[UInt16]
    var rows: Int
    var cols: Int
    var dtype: Int
    # a rank above 2 (`with_shape`): its int64 extents (empty: the rows / cols form, rank 1 or 2)
    var shape: List[Int64]

    def __init__(out self, rows: Int, cols: Int, dtype: Int):
        self.f32s = List[Float32]()
        self.f64s = List[Float64]()
        self.i32s = List[Int32]()
        self.i64s = List[Int64]()
        self.texts = List[UInt8]()
        self.u8s = List[UInt8]()
        self.i8s = List[Int8]()
        self.u32s = List[UInt32]()
        self.bf16s = List[UInt16]()
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.shape = List[Int64]()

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

    @staticmethod
    def u8(var values: List[UInt8], rows: Int, cols: Int) raises -> FunctionArray:
        """uint8 elements (a mask, a fingerprint: MOJOLEARN_DTYPE_U8), moved in."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_U8)
        a.u8s = values^
        return a^

    @staticmethod
    def i8(var values: List[Int8], rows: Int, cols: Int) raises -> FunctionArray:
        """int8 codes (the low-bit tensors: MOJOLEARN_DTYPE_I8), moved in."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_I8)
        a.i8s = values^
        return a^

    @staticmethod
    def u32(var values: List[UInt32], rows: Int, cols: Int) raises -> FunctionArray:
        """uint32 elements (MOJOLEARN_DTYPE_U32), moved in."""
        FunctionArray._check(len(values), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_U32)
        a.u32s = values^
        return a^

    @staticmethod
    def bf16(var bits: List[UInt16], rows: Int, cols: Int) raises -> FunctionArray:
        """bfloat16 elements as their 16-bit words (MOJOLEARN_DTYPE_BF16, taken as given), moved in."""
        FunctionArray._check(len(bits), rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_BF16)
        a.bf16s = bits^
        return a^

    @staticmethod
    def c64(var parts: List[Float32], rows: Int, cols: Int) raises -> FunctionArray:
        """complex64 elements as their interleaved (re, im) float32 parts (2 x rows x cols parts: MOJOLEARN_DTYPE_C64;
        rows / cols count ELEMENTS), moved in."""
        if len(parts) % 2 != 0:
            raise mojo_api_error("a complex64 array holds (re, im) pairs, got " + String(len(parts)) + " parts")
        FunctionArray._check(len(parts) // 2, rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_C64)
        a.f32s = parts^
        return a^

    @staticmethod
    def c128(var parts: List[Float64], rows: Int, cols: Int) raises -> FunctionArray:
        """complex128 elements as their interleaved (re, im) float64 parts (MOJOLEARN_DTYPE_C128), moved in."""
        if len(parts) % 2 != 0:
            raise mojo_api_error("a complex128 array holds (re, im) pairs, got " + String(len(parts)) + " parts")
        FunctionArray._check(len(parts) // 2, rows, cols)
        var a = FunctionArray(rows, cols, MEMBER_C128)
        a.f64s = parts^
        return a^

    def with_shape(var self, extents: List[Int]) raises -> FunctionArray:
        """This array as rank len(extents) (3 .. 8; numpy.fft's `a`, a volume), its elements row-major: the extents'
        product must be the element count. The C API's ranks / shapes words (core/function_call.mojo
        `FunctionView.ranked`)."""
        if len(extents) < 3 or len(extents) > 8:
            raise mojo_api_error("with_shape takes 3 .. 8 extents (rank 1 and 2 are rows / cols), got "
                + String(len(extents)))
        var count = 1
        for axis in range(len(extents)):  # small-loop(the array's axes: at most 8)
            if extents[axis] < 0:
                raise mojo_api_error("an extent is >= 0, got " + String(extents[axis]))
            count *= extents[axis]
        var have = self.rows * (self.cols if self.cols > 0 else 1)
        if count != have:
            raise mojo_api_error("a shape of " + String(count) + " elements for an array of " + String(have))
        self.shape = List[Int64](capacity=len(extents))
        for axis in range(len(extents)):  # small-loop(the array's axes)
            self.shape.append(Int64(extents[axis]))
        return self^

    def _address(self) -> Int:
        """The address of the elements (0 when there are none: a given array of no elements)."""
        if self.dtype == MEMBER_F64 or self.dtype == MEMBER_C128:
            return Int(self.f64s.unsafe_ptr()) if len(self.f64s) > 0 else 0
        if self.dtype == MEMBER_I32:
            return Int(self.i32s.unsafe_ptr()) if len(self.i32s) > 0 else 0
        if self.dtype == MEMBER_I64:
            return Int(self.i64s.unsafe_ptr()) if len(self.i64s) > 0 else 0
        if self.dtype == RESULT_DTYPE_TEXT:
            return Int(self.texts.unsafe_ptr()) if len(self.texts) > 0 else 0
        if self.dtype == MEMBER_U8:
            return Int(self.u8s.unsafe_ptr()) if len(self.u8s) > 0 else 0
        if self.dtype == MEMBER_I8:
            return Int(self.i8s.unsafe_ptr()) if len(self.i8s) > 0 else 0
        if self.dtype == MEMBER_U32:
            return Int(self.u32s.unsafe_ptr()) if len(self.u32s) > 0 else 0
        if self.dtype == MEMBER_BF16:
            return Int(self.bf16s.unsafe_ptr()) if len(self.bf16s) > 0 else 0
        return Int(self.f32s.unsafe_ptr()) if len(self.f32s) > 0 else 0

    def view(self) raises -> FunctionView:
        """The core's view of it (no copy): valid while this value lives. A rank above 2 (`with_shape`) is the C API's
        ranked form (its extents read from this value's `shape`)."""
        if len(self.shape) > 0:
            return FunctionView.ranked(self._address(), len(self.shape), Int(self.shape.unsafe_ptr()), self.dtype)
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
    # (MOJOLEARN_NOTICE_CATEGORY_* 1 .. 7, named by mojo_api/member.mojo `notice_category_name`: UserWarning,
    # RuntimeWarning, UndefinedMetricWarning, DataConversionWarning, DeprecationWarning, ComplexWarning,
    # NumericProfileSpeedWarning): the C API's mojolearn_result_notice
    var notices: List[String]
    var notice_categories: List[Int]
    # lane forms-b round 2: an int64 output's words exact (a state handle of 2**53 and above is not a float64), empty
    # for any other output: the handles `take_state` / `take_handle` adopt and `handle` reads
    var exact: List[List[Int64]]
    # lane adapters-thin (K3): a nested output's items (the core's "<output>.<i>" fields, a LIST in "@nesting"), one
    # float64 List each; empty for every other output (aligned with the names)
    var lists: List[List[List[Float64]]]

    def __init__(out self):
        self.names = List[String]()
        self.present = List[Bool]()
        self.values = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.texts = List[List[String]]()
        self.notices = List[String]()
        self.notice_categories = List[Int]()
        self.exact = List[List[Int64]]()
        self.lists = List[List[List[Float64]]]()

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

    def ints(self, name: String) raises -> List[Int]:
        """Lane forms-b (plan.container_of, item type "int"): output `name`'s elements as Python's ints (a change of
        type: the core's float64 holds each exactly)."""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        ref values = self.values[k]
        var out = List[Int](capacity=len(values))
        for i in range(len(values)):  # small-loop(the output's elements, once per read)
            out.append(Int(values[i]))
        return out^

    def flag(self, name: String) raises -> Bool:
        """A scalar flag output (has_fused's `available`, is_packed's `packed`: the core answers it as
        MOJOLEARN_DTYPE_BOOL, its value word 0 / 1; thin6-core M3) as Python's bool."""
        var values = self.get(name)
        return len(values) > 0 and values[0] != 0.0

    def handle(self, name: String) raises -> Int:
        """Lane forms-b round 2: a scalar state-handle output's handle, exact (0: None). Compare it with the handle of
        the estimator you gave (the generated FN_<PATH>_<OUTPUT>_GIVEN_PARAM names that param): the same handle is your
        own object, never taken."""
        var k = self.index(name)
        if k < 0 or not self.present[k] or k >= len(self.exact) or len(self.exact[k]) == 0:
            raise mojo_api_error("no state-handle output named '" + name + "' in this call's outputs")
        return Int(self.exact[k][0])

    def take_handle(mut self, name: String, family: Int) raises -> AnsweredState:
        """Lane forms-b round 2 (the manifest's "handle_family": check_cv's splitter, get_scorer's specification): the
        NEW state a scalar output answers, of member family `family` (the generated FN_<PATH>_<OUTPUT>_HANDLE_FAMILY),
        owned by the AnsweredState (freed once); taken once (the output then holds 0)."""
        var h = self.handle(name)
        self.exact[self.index(name)][0] = 0
        return AnsweredState(family, h)

    def state_count(self, name: String) raises -> Int:
        """The number of states an output of NEW states holds (the manifest's "state_family": cross_validate's
        estimator): its (family, handle) rows."""
        var k = self.index(name)
        if k < 0 or not self.present[k] or k >= len(self.exact):
            raise mojo_api_error("no state output named '" + name + "' in this call's outputs")
        return len(self.exact[k]) // 2

    def take_state(mut self, name: String, item: Int) raises -> AnsweredState:
        """Lane forms-b round 2 (the manifest's "state_family": cross_validate's estimator): item `item` of an output
        of NEW states, which the core answers as int64 rows (family, handle) (lane thin3-g3; thin2-core rows 16-17: was
        the handle here and its family read from the families output, which the core now leaves out), owned by the
        AnsweredState (handle 0, a failed fit: an empty one); taken once (the item's handle then holds 0)."""
        var k = self.index(name)
        if k < 0 or k >= len(self.exact) or item < 0 or 2 * item + 1 >= len(self.exact[k]):
            raise mojo_api_error("no state item " + String(item) + " of output '" + name + "' in this call's outputs")
        var family = Int(self.exact[k][2 * item])
        var h = Int(self.exact[k][2 * item + 1])
        self.exact[k][2 * item + 1] = 0
        return AnsweredState(family, h)

    def list(self, name: String) raises -> List[List[Float64]]:
        """Lane adapters-thin (K3, plan output "nested"): output `name` as the list the core answers it as (a "split_by"
        output the core cut by its sizes, a "list" / "per_item" output): one float64 row-major List per item, read
        from the RESULT's "<name>.<i>" fields by the nesting the core wrote (core/result_store.mojo THE NESTING OF A
        DOTTED RESULT). No cut here. (Was `split`, the cut by FN_<PATH>_<OUTPUT>_SPLIT_* constants.)"""
        var k = self.index(name)
        if k < 0 or not self.present[k]:
            raise mojo_api_error("no output named '" + name + "' in this call's outputs")
        return self.lists[k].copy()


struct AnsweredState(Movable):
    """Lane forms-b round 2: a NEW state a function answered (cross_validate's fitted estimators, check_cv's splitter),
    owned by this value and freed exactly once when it goes (core/member_state_ops.mojo `member_state_free`, the C
    library's mojolearn_member_free). `value()` passes it on as an ESTIMATOR value; handle 0 (a failed fit, None) holds
    nothing."""

    var family: Int
    var handle: Int

    def __init__(out self, family: Int, handle: Int):
        self.family = family
        self.handle = handle

    def __del__(deinit self):
        if self.handle != 0:
            try:
                member_state_free(self.family, self.handle)
            except:
                pass  # a destructor cannot raise; the table's generation check refuses any later use

    def value(self) raises -> SchemaValue:
        """This state as an ESTIMATOR value of a later call (its table handle, as the C library resolves one)."""
        if self.handle == 0:
            raise mojo_api_error("this answered state is None (no state was made)")
        return member_host_estimator_value(self.handle)


struct DigestOf(Movable):
    """Lane adapters-thin (K5, plan `tree_filled`): digest(value) of ANY value as ONE TREE (the adapter's one tree packer,
    mojo_api/member.mojo `TreeValue`, written node by node in Python's walk order) and the arrays inside it, moved in as
    the call's "items" list (an ARRAY node's word is its item index; a bool array's bytes with the BOOL dtype). The core
    writes the structure text from the TREE (core/member_param_tree.mojo `tree_digest_structure`). (Deleted: DigestText,
    the structure encoder, and digest_value / digest_array; a numeric array alone goes as `digest(array)`.)"""

    var tree: TreeValue
    var items: List[FunctionArray]

    def __init__(out self):
        self.tree = TreeValue()
        self.items = List[FunctionArray]()

    def array(mut self, var a: FunctionArray):
        """An array inside the value (a bool one holds its uint8 0 / 1 bytes; moved in: no copy of its elements)."""
        self.tree.array(len(self.items))
        self.items.append(a^)


def digest(var value: DigestOf) raises -> FunctionOutputs:
    """digest(value) of the value `value` holds: its TREE under the `structure` param and its arrays as `items` (the one
    function call)."""
    var keys: List[String] = ["structure"]
    var values = List[SchemaValue]()
    values.append(value.tree.value())
    var array_keys = List[String](length=len(value.items), fill=String("items"))
    var items = List[FunctionArray]()
    swap(items, value.items)
    return function_call(function_id("digest"), keys, values, array_keys, items)


def digest(var a: FunctionArray) raises -> FunctionOutputs:
    """digest(value) of one float32 / float64 / int32 / int64 array (Python's own array path: the array as `value`)."""
    var arrays = List[FunctionArray]()
    arrays.append(a^)
    var array_keys: List[String] = ["value"]
    return function_call(function_id("digest"), List[String](), List[SchemaValue](), array_keys, arrays)


def function_id(path: String) raises -> Int:
    """The id of the public function at `path` ("metrics.r2_score"; a top-level one its bare name), refused in the
    core's words when the library has none: resolve it ONCE and keep it."""
    return function_find(path)


def function_call(id: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                  arrays: List[FunctionArray]) raises -> FunctionOutputs:
    """ONE CALL of function `id` (module note): refused in the core's words (the Python function's) as raised."""
    return function_call_by_key(id, keys, values, array_keys, arrays, String(""))


def _field_index(fields: List[ResultArray], name: String) -> Int:
    """The position of RESULT field `name`, -1 when there is none (a scan of the few fields, once per output read)."""
    for k in range(len(fields)):  # small-loop(the result's fields)
        if fields[k].name == name:
            return k
    return -1


def _push_field(mut out: FunctionOutputs, field: ResultArray) raises:
    """adapters4 (genfix4 G4-1): one RESULT field appended to `out` under its own name (a TEXT field as its values,
    every other dtype as its float64 elements row-major, a complex one as its (re, im) parts)."""
    out.names.append(field.name.copy())
    out.exact.append(List[Int64]())  # (lane forms-b round 2: aligned with the names)
    out.lists.append(List[List[Float64]]())  # (lane adapters-thin: aligned with the names)
    if field.dtype == RESULT_DTYPE_TEXT:
        out.texts.append(text_values(field.data))
        out.present.append(True)
        out.values.append(List[Float64]())
        out.rows.append(field.rows)
        out.cols.append(0)
        return
    out.texts.append(List[String]())
    var count = field.rows * (field.cols if field.cols > 0 else 1)
    if field.dtype == MEMBER_C64 or field.dtype == MEMBER_C128:
        count *= 2
    var elements = List[Float64](length=count, fill=0.0)
    if count > 0:
        result_copy(field, Int(elements.unsafe_ptr()), count * 8, MEMBER_F64)
    out.present.append(True)
    out.values.append(elements^)
    out.rows.append(field.rows)
    out.cols.append(field.cols)


def function_call_by_key(id: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                         arrays: List[FunctionArray], by_key: String) raises -> FunctionOutputs:
    """ONE CALL of function `id` whose output `by_key` (the generated FN_<PATH>_BY_KEY: the manifest's
    "fields_by_key", read_h5ad's "elements"; "" none) is ONE RESULT FIELD PER KEY (adapters4, genfix4 G4-1): that
    output is present with no values of its own, and every RESULT field no visible output names follows the visible
    outputs, named by its key and read in its own form (`get(key)` / `text(key)`)."""
    # the core's once-per-process setup runs where the function's plan is first built (core/function_route.mojo
    # `_plan_build`, audit2-core-2): a call of a built plan pays nothing for it (was a named-slot lookup per call)
    var views = List[FunctionView](capacity=len(arrays))
    for i in range(len(arrays)):  # small-loop(the call's arrays)
        views.append(arrays[i].view())
    var plan = function_plan_at(id)
    var n_scalars = len(plan[].scalars)
    var scalars = List[Float64](length=n_scalars if n_scalars > 0 else 1, fill=0.0)
    # which outputs exist for these values: one byte per visible output, written by the call itself (lane care-spine:
    # was a sizing pass, `function_sizes`, before every call: a second reading of the keywords and arrays)
    var present = List[UInt8](length=max(len(plan[].visible), 1), fill=UInt8(0))
    # no dst: every array output is kept in the RESULT (as the C smoke reads them) and copied out once below
    var handle = function_run(id, keys, values, array_keys, views, List[FunctionView](), Int(scalars.unsafe_ptr()),
                              n_scalars, Int(present.unsafe_ptr()))
    _ = len(arrays)  # the views above read the arrays' bytes: alive past the call (AGENTS.md part 6)
    var out = FunctionOutputs()
    var mapped = List[String]()  # (lane thin6-g3: the mapping outputs' "<name>." prefixes, read after the visible ones)
    try:
        var s = 0
        for k in range(len(plan[].visible)):  # small-loop(the function's visible outputs)
            ref o = plan[].layout.outputs[plan[].visible[k]]
            var exists = present[k] != 0
            out.names.append(o.name.copy())
            out.texts.append(List[String]())
            out.exact.append(List[Int64]())  # (lane forms-b round 2: filled below for an int64 / state field)
            out.lists.append(List[List[Float64]]())  # (lane adapters-thin: filled below for a nested output)
            if o.kind == FUNCTION_OUTPUT_SCALAR:
                var one: List[Float64] = [scalars[s] if s < len(scalars) else 0.0]
                s += 1
                out.present.append(exists)
                out.values.append(one^)
                out.rows.append(1)
                out.cols.append(0)
                continue
            if len(by_key) > 0 and o.name == by_key:
                # adapters4 (genfix4 G4-1): its fields follow the visible outputs (below)
                out.present.append(handle != 0)
                out.values.append(List[Float64]())
                out.rows.append(0)
                out.cols.append(0)
                continue
            if not exists or handle == 0:
                out.present.append(False)
                out.values.append(List[Float64]())
                out.rows.append(0)
                out.cols.append(0)
                continue
            var kept = result_at(handle)
            # lane thin6-g3 (thin6-core M1, the core's function-output containers): a field of the output's own name is
            # read as its values even when "@nesting" lists it (a rank-1 LEAF listed TUPLE / LIST: causal's band, its
            # numbers ARE the container's items; was read as items "band.0" .. that do not exist)
            var at = _field_index(kept[].arrays, o.name)
            var items = result_nested_count(kept[].arrays, o.name) if at < 0 else -1
            if items >= 0:
                # lane adapters-thin (K3): an output the core cut by its sizes or listed by item ("<name>.<i>" fields,
                # "<name>" a LIST in "@nesting"): one float64 List per item (an item with no field is empty)
                var parts = List[List[Float64]](capacity=items)
                for j in range(items):  # driver-loop: over the output's items (one copy each)
                    parts.append(result_field_f64(kept[].arrays, o.name + "." + String(j)))
                out.lists[len(out.lists) - 1] = parts^
                out.present.append(True)
                out.values.append(List[Float64]())
                out.rows.append(items)
                out.cols.append(0)
                continue
            if at < 0:
                # lane thin6-g3 (thin6-core M1): a MAPPING the core nests by name (fields "<name>.<field>": npde's
                # npde_tests / npd_tests, the output's own field gone): present with no values of its own; its fields
                # follow the visible outputs, each under its dotted name (`get("npde_tests.mean")`), read below
                out.present.append(True)
                out.values.append(List[Float64]())
                out.rows.append(0)
                out.cols.append(0)
                mapped.append(o.name + ".")
                continue
            ref field = kept[].arrays[at]
            if field.dtype == RESULT_DTYPE_TEXT:
                # a TEXT output (ABI 10, decision (a)): its NUL-ended values, split once
                out.texts[len(out.texts) - 1] = text_values(field.data)
                out.present.append(True)
                out.values.append(List[Float64]())
                out.rows.append(field.rows)
                out.cols.append(0)
                continue
            var count = field.rows * (field.cols if field.cols > 0 else 1)
            if field.dtype == MEMBER_C64 or field.dtype == MEMBER_C128:
                count *= 2  # ABI 11: a complex field read as its (re, im) parts (the header's DTYPES)
            var elements = List[Float64](length=count, fill=0.0)
            if count > 0:
                result_copy(field, Int(elements.unsafe_ptr()), count * 8, MEMBER_F64)
            if (field.dtype == MEMBER_I64 or field.dtype == MEMBER_ESTIMATOR) and count > 0:
                # lane forms-b round 2 (wiring-core's "state_family" / "handle_family"): the int64 words exact, once
                var words = List[Int64](length=count, fill=0)
                result_copy(field, Int(words.unsafe_ptr()), count * 8, MEMBER_I64)
                out.exact[len(out.exact) - 1] = words^
            out.present.append(True)
            out.values.append(elements^)
            out.rows.append(field.rows)
            out.cols.append(field.cols)
        if len(by_key) > 0 and handle != 0:
            # adapters4 (genfix4 G4-1): every RESULT field no visible output names, by its key, in the RESULT's order
            var kept = result_at(handle)
            var visible = len(out.names)
            # (lane adapters-thin, K1: the core's PUBLIC fields, FunctionResult.public: no '@' or notice name filter
            # here)
            for p in range(len(kept[].public)):  # small-loop(the RESULT's fields: one per key read)
                ref field = kept[].arrays[kept[].public[p]]
                var named = False
                for q in range(visible):  # small-loop(the function's visible outputs)
                    if out.names[q] == field.name:
                        named = True
                        break
                if not named:
                    _push_field(out, field)
        if len(mapped) > 0:
            # lane thin6-g3 (thin6-core M1): a mapping output's fields, each under its dotted name, in the RESULT's order
            var kept = result_at(handle)
            for p in range(len(kept[].public)):  # small-loop(the RESULT's public fields)
                ref field = kept[].arrays[kept[].public[p]]
                for q in range(len(mapped)):  # small-loop(the call's mapping outputs: one or two)
                    if field.name.startswith(mapped[q]):
                        _push_field(out, field)
                        break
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
