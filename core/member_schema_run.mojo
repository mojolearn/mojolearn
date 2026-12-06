# SPDX-License-Identifier: Apache-2.0
"""THE SCHEMA'S METHODS AND ATTRIBUTES, EXECUTED BY CORE (lane ADAPTER-GEN, 2026-12-05). Python-free.

core/schema/*.json describes each estimator's methods and fitted attributes; tools/ops/gen_member_schema.py writes
them into core/member_schema_table.mojo as words (core/member_schema_types.mojo SchemaMethod / SchemaAttribute).
This file resolves a NAME to those words and reads an attribute from a fitted member state, so that no adapter
(the C library, the R package through it, the Mojo API) knows where an attribute is stored:

  schema_method_find(e, name)            the index of method `name` of estimator `e`, -1 when none
  schema_attribute_find(e, name)         the index of attribute `name`, -1 when none
  schema_attribute_read(plan, state, e, which)
                                         where attribute `which` of the fitted `state` is: its shape, dtype and a
                                         view of the state's own words (an export block, one row or one element
                                         of it), or the value of a fitted-shape entry (n_features_in_ ...)
  schema_attribute_copy(read, dst, dst_bytes)
                                         the attribute as dense row-major elements into the caller's buffer
  (`classes_` of a classifier fitted on numeric labels is the core's label table: core/member_labels.mojo)

The state must be of the estimator's own kind (its capability mask names the same public class): an attribute of
a LinearRegression is never read from a Ridge state.

Cost: an attribute read is one capability probe and one export (or the fitted-shape read), once per read; a copy
is one memcpy per row of the attribute. Nothing here runs on a fit, predict or transform. Serial by nature.
"""
from std.memory import unsafe_memcpy
from core.member_abi import MemberCall, MemberPlan, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_I64
from core.member_host_surface import member_host_shape, member_host_estimator
from core.member_host_door import member_host_mask, MEMBER_LAYOUT_COLUMN_MAJOR
from core.member_schema_types import (
    SchemaEstimator, SCHEMA_ATTR_BLOCK, SCHEMA_ATTR_BLOCK_ROW, SCHEMA_ATTR_BLOCK_AT, SCHEMA_ATTR_SHAPE,
    SCHEMA_ATTR_BLOCK_LEAD, SCHEMA_ATTR_LABELS,
)
from core.member_labels import member_labels_get
from core.member_convert import member_convert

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

    def __init__(out self, rows: Int, cols: Int, dtype: Int, data: Int, stride: Int):
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.data = data
        self.stride = stride
        self.held = False
        self.value = Int64(0)
        self.owned = List[UInt64]()

    def __init__(out self, value: Int):
        self.rows = 1
        self.cols = 1
        self.dtype = MEMBER_I64
        self.data = 0
        self.stride = 1
        self.held = True
        self.value = Int64(value)
        self.owned = List[UInt64]()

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

    def element_bytes(self) -> Int:
        return MemberMatrix(0, 1, 1, self.dtype).element_bytes()

    def bytes(self) -> Int:
        return self.rows * self.cols * self.element_bytes()


def schema_attribute_read(plan: MemberPlan, state: Int, e: SchemaEstimator, which: Int) raises -> SchemaAttributeRead:
    """Attribute `which` (an index of `e.attributes`) of the fitted `state` (module note). An unfitted state is
    refused by its export or its shape read, in the member's words."""
    if which < 0 or which >= len(e.attributes):
        raise Error("ValueError: mojolearn core: " + e.name + " has no attribute " + String(which))
    var mask = member_host_mask(plan, state)
    var kind = member_host_estimator(plan.family, mask)
    if kind != e.name:
        raise Error("ValueError: mojolearn core: this state is a " + kind + ", not a " + e.name)
    var a = e.attributes[which].copy()
    if a.source == SCHEMA_ATTR_SHAPE:
        var shape = member_host_shape(plan, state, mask)
        return SchemaAttributeRead(shape[a.index])
    if a.source == SCHEMA_ATTR_LABELS:
        # the classes of a fit on numeric labels (core/member_labels.mojo; lane CORE-ADMIT), in their own dtype; an
        # unfitted state is refused by its shape read, in the member's words
        _ = member_host_shape(plan, state, mask)
        var found = member_labels_get(plan.family, state)
        if len(found) == 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + a.name + "' in the core: it "
                + "was fitted on class codes, so its labels are the adapter's own")
        return SchemaAttributeRead(found[0].words.copy(), found[0].dtype)
    var lead = 0
    if a.source == SCHEMA_ATTR_BLOCK_LEAD:
        lead = member_host_shape(plan, state, mask)[1]  # read BEFORE the export: its view is kept below
    var call = MemberCall(plan.route, state)
    call.block = a.block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var view = call.dst
    if view.dtype != a.dtype:
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is stored with dtype "
            + String(view.dtype) + ", the schema says " + String(a.dtype))
    var element = view.element_bytes()
    var first = view.data + view.offset * view.stride * element
    if a.source == SCHEMA_ATTR_BLOCK_ROW:
        if a.index >= view.rows:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is row " + String(a.index)
                + " of a block of " + String(view.rows) + " rows")
        return SchemaAttributeRead(1, view.cols, view.dtype, first + a.index * view.stride * element, view.stride)
    if a.source == SCHEMA_ATTR_BLOCK_AT:
        if view.cols <= 0 or a.index >= view.rows * view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is element " + String(a.index)
                + " of a block of " + String(view.rows) + " x " + String(view.cols))
        var row = a.index // view.cols
        var col = a.index % view.cols
        return SchemaAttributeRead(1, 1, view.dtype, first + (row * view.stride + col) * element, 1)
    if a.source == SCHEMA_ATTR_BLOCK_LEAD:
        # one element per fitted output from element `index` of one row (Ridge's intercept_: the targets'
        # intercepts lead the SCALARS row; lane CORE-ADMIT: "at 0" read the first target's only)
        var count = lead
        var col = a.index % view.cols if view.cols > 0 else 0
        if view.cols <= 0 or count < 1 or col + count > view.cols:
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + a.name + " is " + String(count)
                + " elements from element " + String(a.index) + " of a block of " + String(view.rows) + " x "
                + String(view.cols))
        var row = a.index // view.cols
        return SchemaAttributeRead(1, count, view.dtype, first + (row * view.stride + col) * element, count)
    return SchemaAttributeRead(view.rows, view.cols, view.dtype, first, view.stride)


def schema_attribute_copy(attr: SchemaAttributeRead, dst: Int, dst_bytes: Int, dst_dtype: Int = -1) raises:
    """The attribute as dense row-major elements into `dst` (`dst_bytes` must hold `attr.bytes()`). `dst_dtype`
    (lane CORE-ADMIT, ABI 6): -1 (every caller before it) the stored dtype, row-major; else the dtype the caller
    wants (float32 / float64 / int32 / int64), or-ed with MEMBER_LAYOUT_COLUMN_MAJOR for a column-major dst, written
    once by core/member_convert.mojo (`dst_bytes` must then hold rows x cols of that dtype)."""
    if dst_dtype >= 0:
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
        return
    var element = attr.element_bytes()
    var row_bytes = attr.cols * element
    if attr.stride == attr.cols or attr.rows == 1:
        unsafe_memcpy(dest=_BYTES(unsafe_from_address=dst), src=_BYTES(unsafe_from_address=attr.data), count=need)
        return
    for i in range(attr.rows):  # small-loop(the rows of one fitted attribute, once per read)
        unsafe_memcpy(dest=_BYTES(unsafe_from_address=dst + i * row_bytes),
                      src=_BYTES(unsafe_from_address=attr.data + i * attr.stride * element), count=row_bytes)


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
    member_convert(src, attr.dtype, attr.stride, dst, dtype, attr.rows, attr.cols, column_major)
