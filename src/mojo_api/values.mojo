# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MOJO ADAPTER'S OWN VALUES (lane mojo-link-c, 2026-12-11): the Mojo forms a caller builds and the runtime lays out
as the C words (mojo_api/capi_pack.mojo), and the names Mojo gives the header's codes. Nothing here is the core's: the
core is reached only through the built C library (mojo_api/capi_extern.mojo), and no value here crosses the C boundary
as a struct (capi_pack passes the header's flat arguments).

  MemberMatrix   one array argument as the header's words: its address, rows, cols, dtype word and (an X only) its
                 step count (MOJOLEARN_X_STEPS); rows 0 is "not given"
  SchemaValue    one named value of a construction, fit, call or function as the Mojo API builds it (named_* in
                 mojo_api/member.mojo); `CNamed.add` writes its C form
  word tables    `dtype_bytes`, `member_used_mode_name` / `member_used_vendor_name` (warning classes: member.mojo):
                 the words every adapter's runtime gives the header's codes (the Rust runtime's Vendor and
                 WarningCategory, the Python adapter's warning classes)
  process slots  `slot_lock` / `slot_unlock`: the lock word of a process-wide value of this adapter (a std `_Global`,
                 named `MojolearnMojoApi<What>V<n>`: the function outputs met so far, the parked pins)

Was: these came from the core's own modules (core/member_abi.mojo MemberMatrix and member_dtype_bytes,
core/member_schema_types.mojo SchemaValue, core/member_lent.mojo lent_view_f32, core/member_used.mojo,
core/member_notice_text.mojo, core/shared_slot.mojo), so every Mojo program compiled the core. The forms are the
adapter's: MemberMatrix keeps the five words a C call takes (the core's view also has stride, offset and home, which no
C argument carries), SchemaValue the fields the packer reads (the core's also has the resolver's `nested`).
"""
from std.atomic import Atomic, Ordering
from mojo_api.capi_extern import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, CAPI_DTYPE_TEXT, MEMBER_F16, MEMBER_BF16, MEMBER_U32,
    MEMBER_I8, MEMBER_C64, MEMBER_C128, MEMBER_ESTIMATOR, MEMBER_DATETIME_NS, MEMBER_BOOL, MEMBER_I16, MEMBER_U16,
    MEMBER_U64, MEMBER_DATETIME, MEMBER_DATETIME_F64, MEMBER_BOOL32,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR,
    MODE_IDENTICAL,
    # lane w687 (L4; ABI 17): the direct DLPack form and a DLPack tensor's deleter (DLPackTensor below)
    CAPI_LAYOUT_DLPACK, CAPI_DLPACK_VERSIONED, CAPI_ARRAY_INOUT, mojolearn_dlpack_free,
)
from mojo_api.words_generated import vendor_word

#: The adapter's mark in an INTEGERS value's `integer`: its elements are a boolean mask's 0 / 1 (`named_bools`); the
#: packer sends the value with MOJOLEARN_VALUE_BOOLS (mojo_api/capi_pack.mojo `CNamed.add`).
comptime SCHEMA_INTEGERS_BOOLS = 1


struct DLPackTensor(Movable):
    """Lane w687 (task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; ABI 17): THE OWNER OF ONE DLPACK
    MANAGED TENSOR (a `DLManagedTensor *`, or with `versioned` a `DLManagedTensorVersioned *`, as its address: a MAX
    driver buffer's or any producer's export), in both directions. IN: `view()` where an estimator's or model's array
    goes (a Program's run on CUDA / ROCm tensors, X): the tensor itself, MOJOLEARN_LAYOUT_DLPACK, which the core
    describes at the call's entry (refusing in its words what it cannot read); `output_view()` a run's own output the
    core writes (MOJOLEARN_ARRAY_INOUT). OUT: a run's device output, `capi_pack.result_dlpack(result, "output<k>")`.
    `__del__` calls mojolearn_dlpack_free (the producer's deleter) EXACTLY ONCE; `release()` hands the address to
    another DLPack consumer and disarms it. Synchronization: give the run the producer's stream (its `stream` keyword),
    or synchronize first and give 0. Nothing here waits or polls."""

    var managed: Int
    var flags: Int

    def __init__(out self, managed: Int, versioned: Bool = False):
        self.managed = managed
        self.flags = CAPI_DLPACK_VERSIONED if versioned else 0

    def __deinit__(deinit self):
        if self.managed != 0:
            _ = mojolearn_dlpack_free(self.managed, self.flags)

    def address(self) -> Int:
        """The managed tensor's address (0 once released)."""
        return self.managed

    def release(mut self) -> Int:
        """The address for another DLPack consumer, which then calls the deleter; this owner frees nothing."""
        var managed = self.managed
        self.managed = 0
        return managed

    def view(self) -> MemberMatrix:
        """The tensor where an array goes (the direct form: rows and columns are not read for it). Borrowed for the
        call: Mojo ends a value at its last named use, so name the owner again after the call that reads the view
        (`_ = owner.address()`), or its `__del__` may free the tensor before the call reads it."""
        return MemberMatrix(self.managed, 1, 1, CAPI_LAYOUT_DLPACK | self.flags)

    def output_view(self) -> MemberMatrix:
        """The tensor as a run's own output, written by the core (MOJOLEARN_ARRAY_INOUT)."""
        return MemberMatrix(self.managed, 1, 1, CAPI_LAYOUT_DLPACK | self.flags | CAPI_ARRAY_INOUT)


struct MemberMatrix(ImplicitlyCopyable, Movable):
    """One array argument of a C entry: `rows` x `cols` elements of dtype word `dtype` (a MOJOLEARN_DTYPE_* code, or-ed
    with a layout bit where the header allows one) at address `data`, dense row-major (a vector is `cols` 0 or 1);
    `steps` the inner shape of an X row (0: a matrix; s > 1: s steps of cols / s features, MOJOLEARN_X_STEPS). The
    caller's memory, for the call that reads it."""

    var data: Int
    var rows: Int
    var cols: Int
    var dtype: Int
    var steps: Int
    # lane w651a (a parity defect: a generated admit method of the Mojo API took arrays of rank 1 or 2 only, so an
    # imported model's rank-4 input or a convolution's weight could not be given to its generated `run`, while the
    # other nine languages pass any rank): an array of a method's ARRAY BLOCK of rank 3 .. 8 (`with_shape`): the
    # address of the caller's extents (Int words, axis 0 first) and their count; 0 / 0 is the rows / cols form (rank 1
    # when cols is 0, else 2). Read by capi_pack's CArrays once per call, as the elements are read: the caller's memory
    var extents: Int
    var rank: Int

    def __init__(out self):
        self.data = 0
        self.rows = 0
        self.cols = 0
        self.dtype = MEMBER_F32
        self.steps = 0
        self.extents = 0
        self.rank = 0

    def __init__(out self, data: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32):
        self.data = data
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.steps = 0
        self.extents = 0
        self.rank = 0

    def given(self) -> Bool:
        """Rows at an address (an absent optional array is rows 0)."""
        return self.rows > 0 and self.data != 0

    def with_shape(var self, extents: List[Int]) raises -> MemberMatrix:
        """This view as an array of rank len(extents) (3 .. 8) of a method's array block (an imported model's
        (1, 1, 28, 28) input, a convolution's weight), its rows x cols elements row-major: the extents' product must be
        that element count. The extents are read by address when the call is made, as the elements are: keep the
        list alive (name it again after the call) as you keep the data."""
        if len(extents) < 3 or len(extents) > 8:
            raise Error("ValueError: mojolearn Mojo API: with_shape takes 3 .. 8 extents (rank 1 and 2 are rows / "
                + "cols), got " + String(len(extents)))
        var count = 1
        for axis in range(len(extents)):  # small-loop(the array's axes: at most 8)
            if extents[axis] < 0:
                raise Error("ValueError: mojolearn Mojo API: an extent is >= 0, got " + String(extents[axis]))
            count *= extents[axis]
        var have = self.rows * (self.cols if self.cols > 0 else 1)
        if count != have:
            raise Error("ValueError: mojolearn Mojo API: a shape of " + String(count) + " elements for an array of "
                + String(have))
        self.extents = Int(extents.unsafe_ptr())
        self.rank = len(extents)
        return self^


struct WritableMatrix(ImplicitlyCopyable, Movable):
    """A host view the core WRITES IN PLACE (lane w682c): a method's array of role "inout" in the manifest (an
    optimizer's parameters, at construction and at every step; its gradients clipped or zeroed in place;
    add_param_group's parameters). The Mojo analogue of Rust's `ArrayMut` and C++'s `mojolearn::InOut`: made only
    from a MUTABLE borrow of the caller's own list (mojo_api/member.mojo `writable_f32`, `writable_vector`), so a list
    the caller holds immutably cannot be lent where the core writes; a read-only array stays a MemberMatrix. `view` is
    the MemberMatrix the call hands over (the caller's elements by address, any layout the core takes: it writes a
    copied one back itself). The caller's list, for as long as a call writes it: name it again after its last call
    when nothing else reads it (AGENTS.md part 6)."""

    var view: MemberMatrix

    def __init__(out self, *, lent_mutably: MemberMatrix):
        """Only for the makers that hold the caller's `mut` borrow (`writable_f32`, `writable_vector`)."""
        self.view = lent_mutably


struct SchemaValue(Copyable, Movable):
    """A named value. `integer` is the EXACT value of an INT (and the 0 / 1 of a BOOL): an int64 travels whole (a
    float64 alone rounds a whole number above 2**53); `number` is its float64 view. `numbers` holds a NUMBERS value's
    elements; an ARRAY its elements row-major and its column count in `cols` (0: a vector); a DICT its text keys in
    `keys` and their values in `numbers` (or `texts`), or (numeric keys, `keys` empty) n keys then n values; an
    ESTIMATOR / ESTIMATOR_LIST its state handles in `handles` (a list's names in `keys`). `exact` holds an INTEGERS
    value's int64 elements (and a TREE's node words, a BYTES value's lengths), `texts` a TEXTS value's items (a TREE's
    node texts, a BYTES value's items). THE LENT FORM (capi/mojolearn_core.h MOJOLEARN_VALUE_LENT): an ARRAY whose
    `lent_count` elements of `lent_dtype`, `cols` columns, are at the caller's `lent_data`, kept alive by the Member
    for the state's life; `numbers` and `exact` are then empty. 0 / -1 / 0: not lent."""

    var kind: Int
    var number: Float64
    var integer: Int64
    var text: String
    var numbers: List[Float64]
    var cols: Int
    var keys: List[String]
    var handles: List[Int64]
    var exact: List[Int64]
    var texts: List[String]
    var lent_data: Int
    var lent_dtype: Int
    var lent_count: Int
    # lane w560-array-params (`named_shaped`): an ARRAY of any rank and element type, its extents (axis 0 first) and its
    # MOJOLEARN_DTYPE_* word, which the packer DESCRIBES (mojo_api/capi_pack.mojo `CNamed.add`); empty / -1 otherwise
    var shape: List[Int]
    var elem_dtype: Int

    def __init__(out self, kind: Int, number: Float64, var text: String):
        """A value from its float64 view: an INT or BOOL takes `integer` from it (exact within 2**53; a larger integer
        is given exactly with the form below)."""
        self.kind = kind
        self.number = number
        self.integer = Int64(0)
        if (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL) and number > -9.2e18 and number < 9.2e18:
            self.integer = Int64(Int(number))
        self.text = text^
        self.numbers = List[Float64]()
        self.cols = 0
        self.keys = List[String]()
        self.handles = List[Int64]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1

    def __init__(out self, kind: Int, number: Float64, integer: Int64, var text: String):
        """A value with its exact integer: an INT's `number` is set to the float64 view of `integer` here."""
        self.kind = kind
        self.number = Float64(Int(integer)) if kind == SCHEMA_VALUE_INT else number
        self.integer = integer
        self.text = text^
        self.numbers = List[Float64]()
        self.cols = 0
        self.keys = List[String]()
        self.handles = List[Int64]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1

    def __init__(out self, var numbers: List[Float64]):
        """A NUMBERS value (a tuple of numbers), owning its elements."""
        self.kind = SCHEMA_VALUE_NUMBERS
        self.number = 0.0
        self.integer = Int64(0)
        self.text = String("")
        self.numbers = numbers^
        self.cols = 0
        self.keys = List[String]()
        self.handles = List[Int64]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1

    def __init__(out self, kind: Int, var numbers: List[Float64], cols: Int, var keys: List[String]):
        """An ARRAY (`numbers` row-major, `cols` columns, 0 a vector) or a DICT (`keys` text keys and their values in
        `numbers`; numeric keys: `keys` empty, `numbers` n keys then n values), owning its elements."""
        self.kind = kind
        self.number = 0.0
        self.integer = Int64(0)
        self.text = String("")
        self.numbers = numbers^
        self.cols = cols
        self.keys = keys^
        self.handles = List[Int64]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1

    def __init__(out self, kind: Int, var handles: List[Int64], var keys: List[String]):
        """An ESTIMATOR (`kind` SCHEMA_VALUE_ESTIMATOR, one handle) or an ESTIMATOR_LIST (n handles; `keys` the n names,
        empty for an unnamed list): `integer` the one handle (an ESTIMATOR) or the count n (a list)."""
        self.kind = kind
        self.number = 0.0
        self.integer = Int64(len(handles))
        if kind == SCHEMA_VALUE_ESTIMATOR and len(handles) > 0:
            self.integer = handles[0]
        self.text = String("")
        self.numbers = List[Float64]()
        self.cols = 0
        self.keys = keys^
        self.handles = handles^
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1


def lent_view_f32(address: Int, count: Int, cols: Int) -> SchemaValue:
    """A LENT float32 ARRAY: `count` float32 elements at the caller's `address`, `cols` columns (0 a vector). The packer
    sends it as a LENT float32 `mojolearn_strided` descriptor and the core alone decides view or copy. No copy here."""
    var value = SchemaValue(SCHEMA_VALUE_ARRAY, List[Float64](), cols, List[String]())
    value.lent_data = address
    value.lent_dtype = MEMBER_F32
    value.lent_count = count
    return value^


# ---- the names of the header's codes


def dtype_bytes(dtype: Int) -> Int:
    """The bytes of one element of a MOJOLEARN_DTYPE_* code (its layout bits ignored): U8 / TEXT / I8 / BOOL 1, F16 /
    BF16 / I16 / U16 2, F32 / I32 / U32 / BOOL32 4, F64 / I64 / C64 / DATETIME_NS / U64 / DATETIME / DATETIME_F64 and an
    ESTIMATOR (its state handle word) 8, C128 16; 0 for NONE and a code with no elements. Once per array sized."""
    var d = dtype & 255
    if d == MEMBER_F32 or d == MEMBER_I32 or d == MEMBER_U32 or d == MEMBER_BOOL32:
        return 4
    if (d == MEMBER_F64 or d == MEMBER_I64 or d == MEMBER_C64 or d == MEMBER_DATETIME_NS or d == MEMBER_U64
            or d == MEMBER_DATETIME or d == MEMBER_DATETIME_F64 or d == MEMBER_ESTIMATOR):
        return 8
    if d == MEMBER_U8 or d == CAPI_DTYPE_TEXT or d == MEMBER_I8 or d == MEMBER_BOOL:
        return 1
    if d == MEMBER_F16 or d == MEMBER_BF16 or d == MEMBER_I16 or d == MEMBER_U16:
        return 2
    if d == MEMBER_C128:
        return 16
    return 0


def member_used_mode_name(mode: Int) -> String:
    """Python's numeric-mode word of mode word `mode` (MOJOLEARN_MODE_*): 'identical' or 'fast'."""
    return String("identical") if mode == MODE_IDENTICAL else String("fast")


def member_used_vendor_name(vendor: Int) raises -> String:
    """Python's vendor word of vendor word `vendor` (MOJOLEARN_VENDOR_*): 'cpu' / 'metal' / 'cuda' / 'hip', 'unknown'
    for a code the manifest does not name (as every other adapter answers; was a refusal here). The words are the
    manifest's vendor_codes (mojo_api/words_generated.mojo), not a table of this file's own."""
    return vendor_word(vendor)


# (Deleted: member_notice_category_name, a copy of the core's warning classes: mojo_api/member.mojo
# notice_category_name reads the manifest's notice_categories, mojo_api/words_generated.mojo `category_word`.)


# ---- process slots


@always_inline
def slot_word(words: List[Int64]) -> MutPointer[Int64, MutUntrackedOrigin]:
    """The lock word of a process slot (its `List[Int64]` of one word, allocated once with the slot, never moved) as
    the pointer `slot_lock`, `slot_unlock` and the atomics take."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))


@always_inline
def slot_lock(word: MutPointer[Int64, MutUntrackedOrigin]):
    """Spin until this thread holds the lock word of a process slot (0 free, 1 held). Held for a few list reads."""
    while True:  # driver-loop: spin on a slot's lock word
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, Int64(1)):
            return


@always_inline
def slot_unlock(word: MutPointer[Int64, MutUntrackedOrigin]):
    """Release a lock word taken by `slot_lock`."""
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))
