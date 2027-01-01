# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESULT A METRICS OP MINTS (audit-p3-f1b, 2026-12-06; ~/mojolearn-evidence/briefs-20261206/audit-p3-f1b-RESULT.md
THE ONE LIST: "entry-minted RESULT" and "notices on a RESULT").

An op of core/metrics_fn_entry.mojo whose outputs the ENTRY decides (a per-label vector, a k x k matrix, a curve, a
float or an array by `average`, an int or a float by the weights, a TEXT report) or which warns, gathers its fields
here in Python's own shapes and dtypes and MINTS the RESULT itself (core/result_store.mojo `result_mint`); the entry's
result word is then the handle (the function's layout `entry_result`, its outputs `entry`: the call keeps nothing).
Python's return types are kept: a float is a rank-0 F64 field, an int a rank-0 I64 field, an array its rank and dtype,
a str a TEXT field (dtype 5: `rows` values, cols 0, rank 1, NUL-ended UTF-8 values back to back; decision (a) of
~/mojolearn-evidence/briefs-20261206/wiring-contracts.md).

NOTICES: each warning the Python door raises (warnings.warn: its class and its exact words, in the door's order) is
one value of the TEXT field "notices" and one I64 of the field "notice_categories" (FN_NOTICE_*: the categories of
capi `mojolearn_estimator_notice`: 1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning); a call without a
warning has neither field. An adapter raises them in order with that class (THE ONE LIST "notices on a RESULT").

CARE: once per call: one small allocation per field, the warning texts (a warning only); nothing per row. No state.
"""
from std.memory import unsafe_memcpy
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_dtypes import MEMBER_NONE  # audit runtime-decisions: FnOut.absent
from core.member_labels import MEMBER_LABELS_TEXT
from core.result_store import ResultArray, result_mint

#: The notice categories (capi MOJOLEARN_NOTICE_CATEGORY_*: the same numbers as a fitted state's notices).
comptime FN_NOTICE_USER = 1
comptime FN_NOTICE_RUNTIME = 2
comptime FN_NOTICE_UNDEFINED_METRIC = 3
#: The two reserved field names of a RESULT's notices (THE ONE LIST).
comptime FN_NOTICES_FIELD = "notices"
comptime FN_NOTICE_CATEGORIES_FIELD = "notice_categories"
#: The function id of a RESULT an entry mints (core/result_store.mojo keeps it; nothing reads it).
comptime FN_ENTRY_MINTED = -1


@always_inline
def _item(dtype: Int) -> Int:
    return 4 if dtype == MEMBER_F32 or dtype == MEMBER_I32 else (1 if dtype == MEMBER_LABELS_TEXT else 8)


struct FnOut(Movable):
    """The fields and notices of one call's RESULT (module note)."""
    var fields: List[ResultArray]
    var texts: List[UInt8]
    var count: Int
    var categories: List[Int64]

    def __init__(out self):
        self.fields = List[ResultArray]()
        self.texts = List[UInt8]()
        self.count = 0
        self.categories = List[Int64]()

    def f64(mut self, name: String, value: Float64):
        """A Python float: a rank-0 F64 field."""
        var data = List[UInt8](length=8, fill=UInt8(0))
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = value
        self.fields.append(ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^))

    def absent(mut self, name: String):
        """An EXPLICIT ABSENT answer (audit runtime-decisions; capi MOJOLEARN_DTYPE_NONE, rows 0: Python's None, every
        adapter's null): a field the call has no value for, which the generated wrapper may stand an argument in for
        (the schema's "undefined_returns": cohen_kappa_score's replace_undefined_by). Nothing allocated."""
        self.fields.append(ResultArray(name.copy(), MEMBER_NONE, 0, 0, 0, List[UInt8]()))

    def i64(mut self, name: String, value: Int):
        """A Python int: a rank-0 I64 field."""
        var data = List[UInt8](length=8, fill=UInt8(0))
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
        self.fields.append(ResultArray(name.copy(), MEMBER_I64, 0, 1, 0, data^))

    def vector(mut self, name: String, dtype: Int, count: Int) -> Int:
        """A rank-1 field of `count` elements of `dtype`, zero-filled; answers its data address (the buffer is moved
        into the field: its heap block never moves, so the address stays valid while this collector lives)."""
        var data = List[UInt8](length=max(count * _item(dtype), 8), fill=UInt8(0))
        var at = Int(data.unsafe_ptr())
        self.fields.append(ResultArray(name.copy(), dtype, 1, count, 0, data^))
        return at

    def matrix(mut self, name: String, dtype: Int, rows: Int, cols: Int) -> Int:
        """A rank-2 row-major field (`rows` x `cols`), zero-filled; its data address (as `vector`)."""
        var data = List[UInt8](length=max(rows * cols * _item(dtype), 8), fill=UInt8(0))
        var at = Int(data.unsafe_ptr())
        self.fields.append(ResultArray(name.copy(), dtype, 2, rows, cols, data^))
        return at

    def cube(mut self, name: String, dtype: Int, rows: Int, cols: Int, depth: Int) -> Int:
        """A rank-3 row-major field (multilabel_confusion_matrix's k x 2 x 2): its flat view rows x (cols * depth)
        with every extent kept (core/result_store.mojo ResultArray.shape); its data address (as `vector`)."""
        var data = List[UInt8](length=max(rows * cols * depth * _item(dtype), 8), fill=UInt8(0))
        var at = Int(data.unsafe_ptr())
        var field = ResultArray(name.copy(), dtype, 3, rows, cols * depth, data^)
        field.shape.append(rows)
        field.shape.append(cols)
        field.shape.append(depth)
        self.fields.append(field^)
        return at

    def cut(mut self, name: String, rows: Int):
        """Field `name` (a vector allocated at its bound) keeps its first `rows` elements (no copy: the RESULT reads
        only that prefix, core/result_store.mojo ResultArray)."""
        for i in range(len(self.fields)):  # small-loop(the call's few fields)
            if self.fields[i].name == name:
                self.fields[i].rows = rows

    def copy_in(mut self, name: String, dtype: Int, src: Int, count: Int):
        """A rank-1 field holding `count` elements of `dtype` copied once from `src`."""
        var dst = self.vector(name, dtype, count)
        if count > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=count * _item(dtype))

    def f64_values(mut self, name: String, values: List[Float64], first: Int, count: Int):
        """A rank-1 F64 field holding values[first .. first + count), copied once."""
        self.copy_in(name, MEMBER_F64, Int(values.unsafe_ptr()) + 8 * first, count)
        _ = len(values)  # read through its address above

    def i64_values(mut self, name: String, counts: List[Float64]):
        """A rank-1 I64 field of whole numbers held as binary64 (a count a label)."""
        var whole = List[Int64](capacity=len(counts))
        for i in range(len(counts)):  # small-loop(the labels)
            whole.append(Int64(Int(counts[i])))
        self.copy_in(name, MEMBER_I64, Int(whole.unsafe_ptr()), len(counts))
        _ = len(whole)  # read through its address above

    def text_values(mut self, name: String, var bytes: List[UInt8], values: Int):
        """A TEXT field of `values` NUL-ended UTF-8 values back to back (`bytes`, moved in)."""
        self.fields.append(ResultArray(name.copy(), MEMBER_LABELS_TEXT, 1, values, 0, bytes^))

    def text(mut self, name: String, value: String):
        """A Python str: a TEXT field of one value."""
        # care-classical (2026-12-08): one block of the known size and one copy (was an append per byte, the List
        # growing as it went; classification_report's text is k rows long)
        var length = value.byte_length()
        var bytes = List[UInt8](length=length + 1, fill=UInt8(0))  # the last byte is the NUL
        if length > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(value.unsafe_ptr())),
                          count=length)
        _ = value.byte_length()  # read through its address above
        self.text_values(name, bytes^, 1)

    def notice(mut self, category: Int, text: String):
        """One warning the Python door raises here (its class, its exact words), in the door's order."""
        # care-classical (2026-12-08): the List grown once to its known size and one copy (was an append per byte)
        var length = text.byte_length()
        var at = len(self.texts)
        self.texts.resize(at + length + 1, UInt8(0))  # the last byte is the NUL
        if length > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(self.texts.unsafe_ptr()) + at),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(text.unsafe_ptr())),
                          count=length)
        _ = text.byte_length()  # read through its address above
        self.count += 1
        self.categories.append(Int64(category))

    def mint(mut self) raises -> Int:
        """The RESULT: every field, then the notices' two fields when there is a warning; its handle (the entry's
        result word). The collector is empty afterwards."""
        if self.count > 0:
            var texts = List[UInt8]()
            swap(texts, self.texts)
            self.text_values(String(FN_NOTICES_FIELD), texts^, self.count)
            var at = self.vector(String(FN_NOTICE_CATEGORIES_FIELD), MEMBER_I64, self.count)
            unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at),
                          src=self.categories.unsafe_ptr(), count=self.count)
            self.count = 0
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        return result_mint(FN_ENTRY_MINTED, fields^)
