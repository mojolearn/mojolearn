# SPDX-License-Identifier: Apache-2.0
"""THE VERIFY THROUGH THE C FUNCTIONS (lane w110-verify-c-interface, 2026-12-14; Andrew: "verify tests at the C
INTERFACE, in ONE fit per lane"; docs/plans/VERIFY_THROUGH_THE_PUBLIC_FUNCTIONS.md). A verify lane hands its inputs
over AS A CALLER DOES (raw arrays with rows, cols and dtype words; settings as the named-value arrays of
capi/mojolearn_core.h "NAMED VALUES"; earlier states as handles) to THE EXPORTED C FUNCTIONS every adapter calls
(mojolearn_estimator_new_named / _new_with_handles, mojolearn_estimator_grid, mojolearn_member_fit,
mojolearn_member_digest, mojolearn_member_free, mojolearn_function_call, mojolearn_result_free), so the lane's digest
proves the C layer's
decoding (capi/mojolearn_core_capi.mojo `_c_named`, `_call_named_body`'s views and words, `_c_views`) AND the core
together, on the column. core/verify_run.mojo calls the wrappers below; its module note says which lanes take them.

WHERE THE ENTRIES COME FROM (the layering: only capi/ imports capi/, and core/verify_run.mojo is core, compiled into
the front). The C root PUBLISHES the addresses of its own entries into THIS library's slot (capi/mojolearn_core_capi.mojo
`verify_publish_c_entries`, run by `_publish_verify_commands`, which every way into the verify runs first:
mojolearn_verify_run, mojolearn_verify_multi_gpu, and the function lookups every verify command's call needs before its
late-bound entry exists), the same mechanism core/member_late_entry.mojo uses for the late-bound member entries, and
the calls go through those addresses with the C entries' own words (core/column_forward.mojo `column_call*`, the form
the CPU column's forward uses). So the core imports nothing of capi/, and in a SPLIT library the addresses are the
FRONT's entries, whose calls reach a lane's family through the front's resolver and seams exactly as a caller's call
does. A process whose image holds no C root never published the table: every wrapper refuses in words (no core
fallback: the verify has one path for each lane).

THE SLOT. One process-wide named slot per (vendor, numeric mode) of the library (core/shared_slot.mojo: a name is
shared by every module of the process, so a CPU and a GPU library, or an identical and a fast one, each keep their own
entries and never call another library's), as core/member_late_entry.mojo keeps them. Written with release stores,
read with acquire loads; a repeated publication writes the same words.

THE NAMED VALUES (`_CNamed`): a call's keys and core `SchemaValue`s in the C form the entries decode, value kind by
value kind, the inverse of capi `_c_named_into` (the form src/mojo_api/capi_pack.mojo `CNamed` writes for the Mojo
adapter; restated here for the core's own SchemaValue, because the core cannot import an adapter). A value's elements
are passed BY ADDRESS (its numbers, exact words, handles, node words: the caller keeps the values alive and unchanged
until the entry returns); only texts are laid out (each needs its NUL). The kinds the verify tables hold
(core/verify_decode.mojo `verify_value_decode`) all have a form; ESTIMATOR / ESTIMATOR_LIST values carry the handles
of states the lane made. `verify_c_values_carried` answers whether a value list has a C form at all (a NUMBERS tuple
the C decoder caps at 4096 doubles, a LENT view, a kind of no form): such a lane keeps the core's steps, listed.

COST: nothing on any other path (only the verify calls these, and the C root's publication is one slot fetch and one
acquire load per verify entry call once published). Per lane: one construction, one fit, one digest and one free
through the C entries (or one function call), plus the C decoding of the lane's few values and its tiny arrays.
Serial by nature per call: each wrapper is one C call of one lane; the lanes themselves run on the verify's pool
(core/core_verify.mojo PARALLEL PLAN).
"""
from std.atomic import Atomic, Ordering
from std.memory import unsafe_memcpy
from core.shared_slot import SharedSlot
from core.member_route_rule import MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
    SCHEMA_VALUE_BYTES, SCHEMA_INTEGERS_BOOLS,
)
from core.last_error import last_error_get
from core.column_forward import column_call2, column_call5, column_call10, column_call11, column_call23, column_call27

comptime _WORDS = "mojolearn core verify: "

# ---- the C entries' types (every word an int64 or an address; capi/mojolearn_core.h), for the C root's publication

comptime VerifyC1 = def(Int) thin abi("C") -> Int
comptime VerifyC2 = def(Int, Int) thin abi("C") -> Int
comptime VerifyC5 = def(Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC10 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC11 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime VerifyC23 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int,
) thin abi("C") -> Int
comptime VerifyC27 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int, Int, Int, Int, Int,
) thin abi("C") -> Int

#: The published entries, in the slot's order (capi/mojolearn_core_capi.mojo `verify_publish_c_entries` writes them).
comptime VERIFY_C_NEW_NAMED = 0  # mojolearn_estimator_new_named (VerifyC10)
comptime VERIFY_C_NEW_WITH_HANDLES = 1  # mojolearn_estimator_new_with_handles (VerifyC11)
comptime VERIFY_C_FIT = 2  # mojolearn_member_fit (VerifyC27)
comptime VERIFY_C_DIGEST = 3  # mojolearn_member_digest (VerifyC5)
comptime VERIFY_C_FREE = 4  # mojolearn_member_free (VerifyC2)
comptime VERIFY_C_FUNCTION_CALL = 5  # mojolearn_function_call (VerifyC23)
comptime VERIFY_C_RESULT_FREE = 6  # mojolearn_result_free (VerifyC1)
comptime VERIFY_C_GRID = 7  # mojolearn_estimator_grid (VerifyC10)
comptime VERIFY_C_ENTRIES = 8

#: The C interface's words this module writes (capi/capi_abi.mojo; restated so the core imports nothing of capi/: the
#: C root asserts each equal to its own in `verify_publish_c_entries`).
comptime VERIFY_C_OK = 0  # CAPI_OK
comptime VERIFY_C_NOTICED = 3  # CAPI_NOTICED: a success that left a warning
comptime VERIFY_C_VALUE_INTEGERS = 11  # CAPI_VALUE_INTEGERS
comptime VERIFY_C_VALUE_TEXTS = 12  # CAPI_VALUE_TEXTS
comptime VERIFY_C_VALUE_TREE = 16  # CAPI_VALUE_TREE
comptime VERIFY_C_VALUE_BYTES = 15  # CAPI_VALUE_BYTES
comptime VERIFY_C_VALUE_BOOLS = 128  # CAPI_VALUE_BOOLS
comptime VERIFY_C_X_STEPS_SHIFT = 16  # CAPI_X_STEPS_SHIFT: X's step count in a fit's flags
#: The C decoder's caps (capi `_c_named_into`): a NUMBERS tuple, an ARRAY / DICT / INTEGERS / BYTES value
comptime _NUMBERS_MAX = 4096
comptime _ELEMENTS_MAX = 16777216
#: MOJOLEARN_DTYPE_F32 (core/member_abi.mojo MEMBER_F32): the weights' dtype word of a fit given no weights
comptime _F32 = 0


struct VerifyCEntries(Defaultable, Movable):
    """The published C entries of one library: `words[k]` the address of entry k (VERIFY_C_*), 0 until published."""
    var words: List[Int64]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo FIRST CREATION: the init may run more than once)
        self.words = List[Int64](length=VERIFY_C_ENTRIES, fill=Int64(0))


comptime _V0M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV0M0V1", 1]
comptime _V0M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV0M1V1", 1]
comptime _V1M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV1M0V1", 1]
comptime _V1M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV1M1V1", 1]
comptime _V2M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV2M0V1", 1]
comptime _V2M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV2M1V1", 1]
comptime _V3M0 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV3M0V1", 1]
comptime _V3M1 = SharedSlot[VerifyCEntries, "MojolearnVerifyCEntriesV3M1V1", 1]

comptime _EntriesPtr = MutPointer[VerifyCEntries, MutUntrackedOrigin]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


def _slot() raises -> _EntriesPtr:
    """This library's slot (its vendor and mode are compile-time words: one branch is compiled)."""
    var at = 0
    comptime if MEMBER_ROUTE_VENDOR == 0 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V0M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 0 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V0M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 1 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V1M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 1 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V1M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 2 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V2M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR == 2 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V2M0.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR >= 3 and MEMBER_ROUTE_MODE == 1:
        at = Int(_V3M1.get_or_create_ptr())
    comptime if MEMBER_ROUTE_VENDOR >= 3 and MEMBER_ROUTE_MODE != 1:
        at = Int(_V3M0.get_or_create_ptr())
    return _EntriesPtr(unsafe_from_address=at)


def verify_c_published() raises -> Bool:
    """Whether this library's C entries are published (one acquire load of the first word): the C root's early-out."""
    var slot = _slot()
    var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](words)) != 0


def verify_c_publish(new_named: Int, new_with_handles: Int, fit: Int, digest: Int, state_free: Int,
                     function_call: Int, result_free: Int, grid: Int) raises:
    """THE PUBLICATION (the C root's `verify_publish_c_entries`, the addresses of its own exported entries): written
    once per library per process (a repeat writes the same words). The first word is written LAST, so a reader that
    sees it published sees every entry."""
    var given: List[Int] = [new_named, new_with_handles, fit, digest, state_free, function_call, result_free, grid]
    for j in range(VERIFY_C_ENTRIES):  # small-loop(the eight entries, once per publication)
        if given[j] == 0:
            raise Error("RuntimeError: " + _WORDS + "the C root published no address for entry " + String(j))
    var slot = _slot()
    var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var left = VERIFY_C_ENTRIES
    while left > 0:  # small-loop(the eight entries, the first word last)
        left -= 1
        Atomic.store[ordering=Ordering.RELEASE](words + left, Int64(given[left]))


def _entry(which: Int) raises -> Int:
    """The published address of entry `which`, refused in words when the C root never published the table (a process
    whose image holds no C root: the verify runs through the C functions only). One slot fetch and one acquire load."""
    var slot = _slot()
    var words = _WordPtr(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](words + which))
    if address == 0:
        raise Error("RuntimeError: " + _WORDS + "a verify lane runs through the C library's functions, and this "
            + "process's C library published none (run the verify through mojolearn_verify_run or a verify command "
            + "of the C library; a program that imports the core without its C root calls "
            + "capi/mojolearn_core_capi.mojo verify_publish_c_entries first)")
    return address


def _call1(address: Int, a0: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[VerifyC1]()[]
    _ = word
    return callee(a0)


# ---- the refusal a caller reads


def verify_c_refusal() -> String:
    """The calling thread's last refusal text as a caller reads it (mojolearn_core_last_error: the slot
    core/last_error.mojo keeps, with the class word the C layer put in front). Refusal path only."""
    var length = last_error_get(0, 0)
    if length <= 0:
        return String("RuntimeError: ") + _WORDS + "a C entry refused and left no text"
    var bytes = List[UInt8](length=length + 1, fill=UInt8(0))
    _ = last_error_get(Int(bytes.unsafe_ptr()), len(bytes))
    var kept = List[UInt8](capacity=length)
    for i in range(length):  # small-loop(the bytes of one refusal text, refusal path only)
        kept.append(bytes[i])
    _ = len(bytes)  # written through its address above
    return String(StringSlice(unsafe_from_utf8=Span(kept)))


@always_inline
def _check(rc: Int) raises:
    """An entry's return word: 0, or MOJOLEARN_NOTICED (a success that left a warning) passes; any other raises the
    refusal text a caller reads. One compare per call."""
    if rc != VERIFY_C_OK and rc != VERIFY_C_NOTICED:
        raise Error(verify_c_refusal())


def _c_text(text: String) -> List[UInt8]:
    """`text`'s UTF-8 bytes and a NUL: a `const char *` for one call. Once per name passed."""
    var view = text.as_bytes()
    var n = len(view)
    var out = List[UInt8](length=n + 1, fill=UInt8(0))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=view.unsafe_ptr(), count=n)
    return out^


# ---- the named values in the C form (capi/mojolearn_core.h "NAMED VALUES"; capi `_c_named_into`)


def verify_c_values_carried(values: List[SchemaValue], handles_ok: Bool) -> Bool:
    """Whether every value of `values` has a C form `_CNamed.add` writes and the C decoder admits: the kinds of the
    verify tables (core/verify_decode.mojo), a NUMBERS tuple of at most 4096 doubles (its exact form, INTEGERS, any
    length up to the decoder's cap), no LENT view; a TREE, BYTES, ESTIMATOR or ESTIMATOR_LIST value only where the
    entry takes `handles` (`handles_ok`: a construction with handles, a function call; never a fit's keywords). A
    scan of the lane's few values, once per lane run."""
    for i in range(len(values)):  # small-loop(the lane's values: a few)
        ref v = values[i]
        var kind = v.kind
        if v.lent_data != 0:
            return False
        if (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL
                or kind == SCHEMA_VALUE_TEXT or kind == SCHEMA_VALUE_NONE):
            continue
        if kind == SCHEMA_VALUE_NUMBERS:
            if len(v.exact) > 0:
                if len(v.exact) > _ELEMENTS_MAX:
                    return False
            elif len(v.numbers) > _NUMBERS_MAX:
                return False
            continue
        if kind == SCHEMA_VALUE_ARRAY or kind == SCHEMA_VALUE_DICT:
            if len(v.numbers) > 2 * _ELEMENTS_MAX or len(v.exact) > _ELEMENTS_MAX:
                return False
            continue
        if (kind == VERIFY_C_VALUE_TREE or kind == SCHEMA_VALUE_BYTES or kind == SCHEMA_VALUE_ESTIMATOR
                or kind == SCHEMA_VALUE_ESTIMATOR_LIST):
            if not handles_ok:
                return False
            continue
        return False  # a kind the verify tables never hold (DATETIMES, CALLABLE, ...): no form written here
    return True


struct _CKeys(Movable):
    """Names as a C `const char *const *`: ONE buffer of 8-byte words sized once, the n addresses first and the names'
    bytes after them, each NUL-ended by the fill; none: nothing allocated and `keys_at` 0."""
    var n: Int
    var words: List[Int]

    def __init__(out self, names: List[String]):
        self.n = len(names)
        self.words = List[Int]()
        if self.n == 0:
            return
        var total = 0
        for i in range(self.n):  # small-loop(the call's names)
            total += names[i].byte_length() + 1
        self.words = List[Int](length=self.n + (total + 7) // 8, fill=0)
        var base = Int(self.words.unsafe_ptr())
        var at = base + 8 * self.n  # the bytes, after the addresses
        for i in range(self.n):  # small-loop(the call's names): one copy of each name's bytes, NUL-ended by the fill
            var view = names[i].as_bytes()
            var m = len(view)
            if m > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at),
                              src=view.unsafe_ptr(), count=m)
            self.words[i] = at
            at += m + 1

    @always_inline
    def keys_at(self) -> Int:
        return Int(self.words.unsafe_ptr()) if self.n > 0 else 0


@always_inline
def _address_f64(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


@always_inline
def _address_i64(values: List[Int64]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) > 0 else 0


struct _CNamed(Movable):
    """The n named values of one call in the C form (module note THE NAMED VALUES): `keys` NUL-ended, and the six
    arrays in ONE buffer of 8-byte words sized once: [kinds n | numbers n (float64 words) | integers n | texts n |
    tuples n | handles n]. `takes_handles`: some value needs an entry that takes `handles`."""
    var n: Int
    var keys: _CKeys
    var words: List[Int64]
    var text_store: List[List[UInt8]]
    var takes_handles: Bool

    def __init__(out self, keys: List[String]):
        self.n = len(keys)
        self.keys = _CKeys(keys)
        self.words = List[Int64]()
        if self.n > 0:
            self.words = List[Int64](length=6 * self.n, fill=Int64(0))
        self.text_store = List[List[UInt8]]()
        self.takes_handles = False

    @always_inline
    def _at(self, part: Int) -> Int:
        """The address of array `part` (0 kinds .. 5 handles); 0 for a call with no values."""
        return Int(self.words.unsafe_ptr()) + 8 * self.n * part if self.n > 0 else 0

    @always_inline
    def keys_at(self) -> Int:
        return self.keys.keys_at()

    @always_inline
    def kinds_at(self) -> Int:
        return self._at(0)

    @always_inline
    def numbers_at(self) -> Int:
        return self._at(1)

    @always_inline
    def integers_at(self) -> Int:
        return self._at(2)

    @always_inline
    def texts_at(self) -> Int:
        return self._at(3)

    @always_inline
    def tuples_at(self) -> Int:
        return self._at(4)

    @always_inline
    def handles_at(self) -> Int:
        return self._at(5)

    def _keep_bytes(mut self, var bytes: List[UInt8]) -> Int:
        """Keep `bytes` for the call; its address (moving a List moves its pointer, never its elements)."""
        var at = Int(bytes.unsafe_ptr())
        self.text_store.append(bytes^)
        return at

    def _texts(mut self, items: List[String], nul: Bool) -> Int:
        """Items back to back, each followed by a NUL (`nul`: a TEXTS value, a TREE's node texts) or not (BYTES, read
        by their lengths), in one buffer sized once."""
        var total = 0
        for k in range(len(items)):  # small-loop(the items of one value, once per call)
            total += items[k].byte_length() + (1 if nul else 0)
        var bytes = List[UInt8](length=max(total, 1), fill=UInt8(0))
        var base = Int(bytes.unsafe_ptr())
        var at = 0
        for k in range(len(items)):  # small-loop(the items of one value): one copy of each item's bytes
            var view = items[k].as_bytes()
            var m = len(view)
            if m > 0:
                unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + at),
                              src=view.unsafe_ptr(), count=m)
            at += m + (1 if nul else 0)
        return self._keep_bytes(bytes^)

    def add(mut self, i: Int, v: SchemaValue):
        """Value `v` in its C form as value `i` (capi `_c_named_into`, kind by kind; `verify_c_values_carried` said
        it has one). Never copies a value's elements: they are read through their addresses during the call."""
        var kind = v.kind
        var number = v.number
        var integer = Int64(0)
        var text = 0
        var tuple_at = 0
        var handle = 0
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            integer = v.integer  # the exact int64 (a BOOL is decoded from its number, 1.0 / 0.0)
        elif kind == SCHEMA_VALUE_TEXT:
            if len(v.texts) > 0:
                kind = VERIFY_C_VALUE_TEXTS  # a list of texts: its items NUL-ended back to back
                integer = Int64(len(v.texts))
                text = self._texts(v.texts, True)
            else:
                text = self._keep_bytes(_c_text(v.text))
        elif kind == SCHEMA_VALUE_NUMBERS:
            if len(v.exact) > 0:
                kind = VERIFY_C_VALUE_INTEGERS  # exact int64 elements (a vector: numbers 0 columns)
                number = 0.0
                integer = Int64(len(v.exact))
                tuple_at = _address_i64(v.exact)
            else:
                integer = Int64(len(v.numbers))
                tuple_at = _address_f64(v.numbers)
        elif kind == SCHEMA_VALUE_ARRAY:
            number = Float64(v.cols)
            if len(v.exact) > 0:
                kind = VERIFY_C_VALUE_INTEGERS  # exact int64 elements in `cols` columns
                if v.integer == Int64(SCHEMA_INTEGERS_BOOLS):
                    kind |= VERIFY_C_VALUE_BOOLS  # a boolean mask's 0 / 1
                integer = Int64(len(v.exact))
                tuple_at = _address_i64(v.exact)
            else:
                integer = Int64(len(v.numbers))
                tuple_at = _address_f64(v.numbers)
        elif kind == SCHEMA_VALUE_DICT:
            tuple_at = _address_f64(v.numbers)
            if len(v.keys) > 0:
                integer = Int64(len(v.keys))
                var joined = String("")
                for k in range(len(v.keys)):  # small-loop(the keys of one dict value)
                    if k > 0:
                        joined += chr(31)
                    joined += v.keys[k]
                if len(v.texts) > 0:
                    joined += chr(30)  # the value texts after the record separator (a DICT with TEXT values)
                    for k in range(len(v.texts)):  # small-loop(the values of one dict value)
                        if k > 0:
                            joined += chr(31)
                        joined += v.texts[k]
                text = self._keep_bytes(_c_text(joined))
            else:
                integer = Int64(len(v.numbers) // 2)  # numeric keys: n keys then n values
        elif kind == SCHEMA_VALUE_ESTIMATOR:
            integer = v.handles[0] if len(v.handles) > 0 else v.integer
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            integer = Int64(len(v.handles))
            handle = _address_i64(v.handles)
            if len(v.keys) > 0:
                var names = String("")
                for k in range(len(v.keys)):  # small-loop(the names of one list value)
                    if k > 0:
                        names += chr(31)
                    names += v.keys[k]
                text = self._keep_bytes(_c_text(names))
            self.takes_handles = True
        elif kind == SCHEMA_VALUE_BYTES:
            kind = VERIFY_C_VALUE_BYTES
            integer = Int64(len(v.texts))
            text = self._texts(v.texts, False)
            handle = _address_i64(v.exact)  # the items' int64 lengths
            self.takes_handles = True
        elif kind == VERIFY_C_VALUE_TREE:
            integer = Int64(len(v.numbers))  # n nodes: 2n words, n doubles, n texts
            handle = _address_i64(v.exact)
            tuple_at = _address_f64(v.numbers)
            text = self._texts(v.texts, True)
            self.takes_handles = True
        var n = self.n
        self.words[i] = Int64(kind)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=self.numbers_at() + 8 * i)[] = number
        self.words[2 * n + i] = integer
        self.words[3 * n + i] = Int64(text)
        self.words[4 * n + i] = Int64(tuple_at)
        self.words[5 * n + i] = Int64(handle)


def _c_named(keys: List[String], values: List[SchemaValue], handles_ok: Bool) raises -> _CNamed:
    """`keys` and `values` (one key per value) in the C form; refused in words when a value has none
    (`verify_c_values_carried`). Once per call that has named values; none allocates nothing."""
    var n = len(values)
    if len(keys) != n:
        raise Error("RuntimeError: " + _WORDS + String(len(keys)) + " keys for " + String(n) + " values")
    if not verify_c_values_carried(values, handles_ok):
        raise Error("RuntimeError: " + _WORDS + "a value of the lane has no form the C entry takes")
    var out = _CNamed(keys)
    for i in range(n):  # small-loop(the call's values)
        out.add(i, values[i])
    return out^


# ---- the entries a lane calls


def verify_c_new(name: String, keys: List[String], values: List[SchemaValue], mut family: Int) raises -> Int:
    """Estimator `name` made by name through mojolearn_estimator_new_named (or, when a value names states or needs
    `handles`, mojolearn_estimator_new_with_handles), as a caller makes it: its state handle, the family the entry
    answered into `family`. Refused in the caller's words. Once per construction."""
    var named = _c_named(keys, values, True)
    var text = _c_text(name)
    var out = List[Int64](length=2, fill=Int64(0))  # *family, *state
    var at = Int(out.unsafe_ptr())
    var rc: Int
    if named.takes_handles:
        rc = column_call11(_entry(VERIFY_C_NEW_WITH_HANDLES), Int(text.unsafe_ptr()), named.n, named.keys_at(),
                           named.kinds_at(), named.numbers_at(), named.integers_at(), named.texts_at(),
                           named.tuples_at(), named.handles_at(), at, at + 8)
    else:
        rc = column_call10(_entry(VERIFY_C_NEW_NAMED), Int(text.unsafe_ptr()), named.n, named.keys_at(),
                           named.kinds_at(), named.numbers_at(), named.integers_at(), named.texts_at(),
                           named.tuples_at(), at, at + 8)
    _ = len(text)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(named.words)
    _ = len(named.text_store)
    _ = named.keys.n
    _ = len(values)
    _check(rc)
    family = Int(out[0])
    var state = Int(out[1])
    _ = len(out)  # written through its address above
    if state == 0:
        raise Error("RuntimeError: " + _WORDS + "mojolearn_estimator_new_named answered no state for " + name)
    return state


def verify_c_fit(family: Int, state: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int, y_rows: Int,
                 y_cols: Int, y_dtype: Int, weights: Int, weights_len: Int, classes: Int, flags: Int,
                 keys: List[String], values: List[SchemaValue]) raises:
    """mojolearn_member_fit of C state `state` as a caller fits it: X `rows` x `cols` of `x_dtype` at `x` (0: none), y
    `y_rows` x `y_cols` of `y_dtype` at `y` (0: none), `weights_len` float32 weights at `weights` (0: none), `classes`
    the y role word (a code count, 0, MOJOLEARN_CLASSES_LABELS), `flags` 0 or MOJOLEARN_OP_PARTIAL_FIT with X's step
    count (MOJOLEARN_X_STEPS), the fit's keywords as named values (no handles: the fit entry takes none); no fit output.
    Refused in the caller's words. Once per fit."""
    var named = _c_named(keys, values, False)
    var rc = column_call27(_entry(VERIFY_C_FIT), family, state, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype,
                           weights, weights_len, _F32, classes, flags, 0, 0, 0, 0, 0, named.n, named.keys_at(),
                           named.kinds_at(), named.numbers_at(), named.integers_at(), named.texts_at(),
                           named.tuples_at())
    _ = len(named.words)  # read through their addresses during the call
    _ = len(named.text_store)
    _ = named.keys.n
    _ = len(values)
    _check(rc)


def verify_c_digest(family: Int, state: Int) raises -> String:
    """The fitted digest of C state `state` through mojolearn_member_digest (64 lowercase hex digits), as a caller
    reads it. Refused in the caller's words. Once per digested state."""
    var buf = List[UInt8](length=65, fill=UInt8(0))
    var length = List[Int64](length=1, fill=Int64(0))
    var rc = column_call5(_entry(VERIFY_C_DIGEST), family, state, Int(buf.unsafe_ptr()), len(buf),
                          Int(length.unsafe_ptr()))
    _check(rc)
    var n = Int(length[0])
    _ = len(length)  # written through its address above
    if n <= 0 or n >= len(buf):
        raise Error("RuntimeError: " + _WORDS + "mojolearn_member_digest answered a digest of " + String(n) + " bytes")
    var kept = List[UInt8](capacity=n)
    for i in range(n):  # small-loop(the 64 hex digits of one digest)
        kept.append(buf[i])
    _ = len(buf)  # written through its address above
    return String(StringSlice(unsafe_from_utf8=Span(kept)))


def verify_c_free(family: Int, state: Int) raises:
    """Free C state `state` through mojolearn_member_free, as a caller frees it. Refused in the caller's words."""
    _check(column_call2(_entry(VERIFY_C_FREE), family, state))


def verify_c_grid(state: Int, which: Int, key: String, values: List[SchemaValue]) raises:
    """One param_grid / param_distributions entry of search state `state` through mojolearn_estimator_grid, as a caller
    gives it: dict `which`, key `key`, its candidate values as named values without names (positional: the entry names
    each by the key). Refused in the caller's words. Once per (dict, key) of a lane's grid."""
    var names = List[String](capacity=max(len(values), 1))
    for _ in range(len(values)):  # small-loop(the candidates of one grid entry)
        names.append(key.copy())
    var named = _c_named(names, values, True)
    var text = _c_text(key)
    var rc = column_call10(_entry(VERIFY_C_GRID), state, which, Int(text.unsafe_ptr()), named.n, named.kinds_at(),
                           named.numbers_at(), named.integers_at(), named.texts_at(), named.tuples_at(),
                           named.handles_at())
    _ = len(text)  # read through their addresses during the call
    _ = len(named.words)
    _ = len(named.text_store)
    _ = named.keys.n
    _ = len(values)
    _check(rc)


def verify_c_function_call(function: Int, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                           datas: List[Int], ranks: List[Int64], shapes: List[Int], dtypes: List[Int64],
                           scalars: Int, n_scalars: Int) raises -> Int:
    """mojolearn_function_call of function `function` as a caller calls it: its values as named values (handles
    allowed: the states a lane made), its arrays as the block of `array_keys`, element addresses `datas`, ranks,
    extents addresses `shapes` and dtype words (each array read in place), no dsts (every output kept in the RESULT),
    `n_scalars` doubles at `scalars` for its visible scalar outputs, and a RESULT asked: its handle (free it with
    `verify_c_result_free`; 0 none). Refused in the caller's words. Once per call."""
    var n_arrays = len(datas)
    if len(array_keys) != n_arrays or len(ranks) != n_arrays or len(shapes) != n_arrays or len(dtypes) != n_arrays:
        raise Error("RuntimeError: " + _WORDS + "a function call's array block is not one word per array")
    var named = _c_named(keys, values, True)
    var akeys = _CKeys(array_keys)
    var result = List[Int64](length=1, fill=Int64(0))
    var rc = column_call23(_entry(VERIFY_C_FUNCTION_CALL), function, named.n, named.keys_at(), named.kinds_at(),
                           named.numbers_at(), named.integers_at(), named.texts_at(), named.tuples_at(),
                           named.handles_at(), n_arrays, akeys.keys_at(),
                           Int(datas.unsafe_ptr()) if n_arrays > 0 else 0,
                           Int(ranks.unsafe_ptr()) if n_arrays > 0 else 0,
                           Int(shapes.unsafe_ptr()) if n_arrays > 0 else 0,
                           Int(dtypes.unsafe_ptr()) if n_arrays > 0 else 0,
                           0, 0, 0, 0, 0, scalars, n_scalars, Int(result.unsafe_ptr()))
    _ = len(named.words)  # read through their addresses during the call
    _ = len(named.text_store)
    _ = named.keys.n
    _ = akeys.n
    _ = len(values)
    _ = len(datas)
    _ = len(ranks)
    _ = len(shapes)
    _ = len(dtypes)
    _check(rc)
    var handle = Int(result[0])
    _ = len(result)  # written through its address above
    return handle


def verify_c_result_free(result: Int):
    """Free RESULT `result` through mojolearn_result_free (the states it owns with it), as a caller frees it; 0:
    nothing. Never raises (a release path: an unpublished table leaves the RESULT to the process)."""
    if result == 0:
        return
    try:
        _ = _call1(_entry(VERIFY_C_RESULT_FREE), result)
    except:
        pass
