# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S OWN VALUES (lane mojo-link-c, 2026-12-11): the Mojo forms a caller builds and the runtime lays out
as the C words (mojo_api/capi_pack.mojo), and the names Mojo gives the header's codes. Nothing here is the core's: the
core is reached only through the built C library (mojo_api/capi_extern.mojo), and no value here crosses the C boundary
as a struct (capi_pack passes the header's flat arguments).

  MemberMatrix   one array argument as the header's words: its address, rows, cols, dtype word and (an X only) its
                 step count (MOJOLEARN_X_STEPS); rows 0 is "not given"
  SchemaValue    one named value of a construction, fit, call or function as the Mojo API builds it (named_* in
                 mojo_api/member.mojo); `CNamed.add` writes its C form
  word tables    `dtype_bytes`, `member_used_mode_name` / `member_used_vendor_name`, `member_notice_category_name`:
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
    MODE_IDENTICAL, VENDOR_CPU, VENDOR_METAL, VENDOR_CUDA, VENDOR_HIP,
    NOTICE_CATEGORY_USER, NOTICE_CATEGORY_RUNTIME, NOTICE_CATEGORY_UNDEFINED_METRIC, NOTICE_CATEGORY_DATA_CONVERSION,
    NOTICE_CATEGORY_DEPRECATION, NOTICE_CATEGORY_COMPLEX, NOTICE_CATEGORY_NUMERIC_SPEED, NOTICE_CATEGORY_FIT_FAILED,
)

#: The adapter's mark in an INTEGERS value's `integer`: its elements are a boolean mask's 0 / 1 (`named_bools`); the
#: packer sends the value with MOJOLEARN_VALUE_BOOLS (mojo_api/capi_pack.mojo `CNamed.add`).
comptime SCHEMA_INTEGERS_BOOLS = 1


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

    def __init__(out self):
        self.data = 0
        self.rows = 0
        self.cols = 0
        self.dtype = MEMBER_F32
        self.steps = 0

    def __init__(out self, data: Int, rows: Int, cols: Int, dtype: Int = MEMBER_F32):
        self.data = data
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.steps = 0

    def given(self) -> Bool:
        """Rows at an address (an absent optional array is rows 0)."""
        return self.rows > 0 and self.data != 0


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
    """Python's vendor word of vendor word `vendor` (MOJOLEARN_VENDOR_*): 'cpu' / 'metal' / 'cuda' / 'hip'; another
    word is refused."""
    if vendor == VENDOR_CPU:
        return String("cpu")
    if vendor == VENDOR_METAL:
        return String("metal")
    if vendor == VENDOR_CUDA:
        return String("cuda")
    if vendor == VENDOR_HIP:
        return String("hip")
    raise Error("RuntimeError: unknown compiled vendor")


def member_notice_category_name(category: Int) -> String:
    """The Python class name of a warning's category (MOJOLEARN_NOTICE_CATEGORY_*; "" for an unknown one)."""
    if category == NOTICE_CATEGORY_USER:
        return String("UserWarning")
    if category == NOTICE_CATEGORY_RUNTIME:
        return String("RuntimeWarning")
    if category == NOTICE_CATEGORY_UNDEFINED_METRIC:
        return String("UndefinedMetricWarning")
    if category == NOTICE_CATEGORY_DATA_CONVERSION:
        return String("DataConversionWarning")
    if category == NOTICE_CATEGORY_DEPRECATION:
        return String("DeprecationWarning")
    if category == NOTICE_CATEGORY_COMPLEX:
        return String("ComplexWarning")
    if category == NOTICE_CATEGORY_NUMERIC_SPEED:
        return String("NumericProfileSpeedWarning")
    if category == NOTICE_CATEGORY_FIT_FAILED:
        return String("FitFailedWarning")
    return String("")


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
