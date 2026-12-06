# SPDX-License-Identifier: Apache-2.0
"""THE RESULT STORE (lane P3-F0, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.2): the outputs of a public
function call that the core KEEPS for the caller, read back BY NAME. Python-free.

WHAT IS KEPT. An output whose size depends on the data (roc_curve's three rows, unique labels, connected
components: the schema's output kind "data"), every field of a Python result object (BootstrapResult, OptimizeResult,
PortfolioResult, OverlapResult, QPResult, QPInfo, PermutationTestResult, MonteCarloResult: the function's layout
`result_object`), and an array output the caller gave no destination for. The core allocates each such buffer ONCE,
at the output's bound, before the entry call; the entry writes into it; the buffer is then MOVED into the result
(no copy) with the row count the entry reported. A read copies it once into the caller's buffer, in the dtype and
layout the caller names (core/member_convert.mojo `member_convert`, row tasks over the host's cores).

  result_mint(function, arrays)        once per call that keeps a result (locked): its handle, never 0
  result_at(handle)                    every read (NO lock): the live result, generation-checked
  result_field(result, name)           the field named `name` (a scan of its few fields, once per read)
  result_copy(field, dst, dst_bytes, dst_dtype)   the field into the caller's buffer
  result_release(handle)               once per free (locked); a stale handle is a no-op

THE HANDLE is opaque to every adapter: (1 << 62) | (generation << 32) | (slot + 1), never 0. The tag bit 62 tells a
result handle from a member state handle (core/member_state_table.mojo: (generation << 32) | (slot + 1), the same
form without the tag; audit P3-F0-AUDIT: without it a state handle given as a result read whatever result held the
same slot and generation), so the generation wraps below 2^30. A freed, stale, foreign or made-up handle is refused
in words, never a dangling pointer. A result may be read from any thread; reading a result concurrently with its
free stays the caller's contract (as for a member state). A read answers a pointer into the result's own heap
block (allocated once at mint, never moved: a later mint allocates its own block and only appends chunk words),
valid until that handle is freed.

SHAPES (the function surface's rule, capi SHARED NEEDS in the lane's RESULT): `rows` x `cols` elements, row-major;
`cols` 0 is a vector of `rows` elements (rank 1); a scalar is rank 0 (`rows` 1, `cols` 0). The element count is
rows * max(cols, 1). A field of rank 3 .. 8 (ABI 9's ranks, lane RECONCILE) is its row-major flat view (rows the
first extent, cols the product of the others) with every extent in `ResultArray.shape`.

THE STORE: one process-wide named slot (`MojolearnFunctionResultsV1`, core/shared_slot.mojo) of fixed chunks of 256
entries that never move, found through `addresses` (sized once at creation, never grown), so a reader takes no lock;
one lock word, taken only by mint and release. Each entry holds the address of its result, allocated once at mint
(`alloc`) and freed at release. Two C libraries in one process (a CPU and a GPU column) share the slot by name: a
result holds plain host bytes only (no route, no kernel state), so either library may read or free it.

Cost: mint and release are one locked free-list operation and one allocation / free each; `result_at` is one
named-slot fetch and three compares. Serial by nature (one result per call); the copy out is parallel inside.
"""
from std.memory import alloc, unsafe_memcpy
from std.sys.info import size_of
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_convert import member_convert
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime _CHUNK = 256
#: The chunk words of the store, fixed at creation: at most _CHUNKS * _CHUNK (1,048,576) live results at once.
comptime _CHUNKS = 4096
comptime _INDEX_SPAN = 4294967296  # 2^32: the slot field of a handle
#: Bit 62: every result handle carries it, no member state handle does (module note).
comptime _RESULT_TAG = 4611686018427387904
#: The generation wraps below 2^30, so the generation field never reaches the tag bit.
comptime _GENERATION_WRAP = 1073741823
#: Or-ed into a dst dtype word: the caller's buffer is column-major (core/member_host_door.mojo
#: MEMBER_LAYOUT_COLUMN_MAJOR, capi MOJOLEARN_LAYOUT_COLUMN_MAJOR; the same word, restated so this light file
#: imports no door).
comptime RESULT_LAYOUT_COLUMN_MAJOR = 256


#: A TEXT field (decision (a), lane W1C-CORE; core/member_schema_types.mojo SCHEMA_DTYPE_TEXT and capi
#: MOJOLEARN_DTYPE_TEXT, restated so this light file imports no schema module): `rows` NUL-ended UTF-8 values back
#: to back in `data` (cols 0); its size is its BYTES (`ResultArray.byte_count`), copied as stored.
comptime RESULT_DTYPE_TEXT = 5


@always_inline
def result_item_bytes(dtype: Int) -> Int:
    """The bytes of one element of `dtype` (MEMBER_F32 .. MEMBER_I64, MEMBER_U8 one: lane P3-F9 SN6, runtime
    outputs as UTF-8 JSON bytes; 0 for any other)."""
    if dtype == MEMBER_F32 or dtype == MEMBER_I32:
        return 4
    if dtype == MEMBER_F64 or dtype == MEMBER_I64:
        return 8
    if dtype == MEMBER_U8:
        return 1
    return 0


struct ResultArray(Copyable, Movable):
    """One field of a result: its name (the Python field / return name), dtype (MEMBER_*), rank (0 scalar, 1
    vector, 2 matrix), `rows` x `cols` (`cols` 0: a vector; module note) and its bytes, row-major. `data` may hold
    more bytes than rows * max(cols, 1) elements (a data-sized output allocated at its bound): only that prefix is
    the field. ABI 9 RANKS (lane RECONCILE): a field of rank 3 .. 8 keeps every extent in `shape` (rows = shape[0],
    cols = the product of the others: its row-major flat view); `shape` is empty for rank 0-2 (no allocation)."""
    var name: String
    var dtype: Int
    var rank: Int
    var rows: Int
    var cols: Int
    var data: List[UInt8]
    var shape: List[Int]

    def __init__(out self, var name: String, dtype: Int, rank: Int, rows: Int, cols: Int, var data: List[UInt8]):
        self.name = name^
        self.dtype = dtype
        self.rank = rank
        self.rows = rows
        self.cols = cols
        self.data = data^
        self.shape = List[Int]()

    def count(self) -> Int:
        """The field's element count (a TEXT field: its value count)."""
        return self.rows * (self.cols if self.cols > 0 else 1)

    def byte_count(self) -> Int:
        """The field's bytes as a read copies them: a TEXT field's whole `data` (its NUL-ended values), else its
        element count times the element's bytes."""
        if self.dtype == RESULT_DTYPE_TEXT:
            return len(self.data)
        return self.count() * result_item_bytes(self.dtype)

    def extent(self, axis: Int) -> Int:
        """Extent `axis` (0 .. rank - 1): rows / cols for rank 0-2 (a scalar: 1), `shape[axis]` above."""
        if self.rank > 2:
            return self.shape[axis]
        if self.rank == 0:
            return 1
        return self.rows if axis == 0 else self.cols


struct FunctionResult(Movable):
    """A kept result: the public function it came from (its id in the function table) and its fields."""
    var function: Int
    var arrays: List[ResultArray]

    def __init__(out self, function: Int, var arrays: List[ResultArray]):
        self.function = function
        self.arrays = arrays^


comptime FunctionResultPtr = MutPointer[FunctionResult, MutUntrackedOrigin]


struct ResultEntry(Copyable, Movable, Defaultable):
    """One slot of the store: its generation (bumped at every mint), whether it is live, and its result's address."""
    var generation: Int
    var live: Bool
    var address: Int

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.address = 0


struct ResultStore(Defaultable, Movable):
    var lock: List[Int64]
    var chunks: List[List[ResultEntry]]
    var addresses: List[Int]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION); `addresses` is sized
        # here once and never grows, so a reader may index it with no lock
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.chunks = List[List[ResultEntry]]()
        self.addresses = List[Int](length=_CHUNKS, fill=0)
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[ResultStore, "MojolearnFunctionResultsV1", 1]
comptime _EntryPtr = MutPointer[ResultEntry, MutUntrackedOrigin]


def _refused(handle: Int) -> Error:
    return Error("ValueError: mojolearn core C API: result " + String(handle) + " is not a live result")


def result_mint(function: Int, var arrays: List[ResultArray]) raises -> Int:
    """Keep `arrays` (moved, never copied) as a result of `function` and return its handle (never 0). Once per call
    that keeps a result."""
    var kept = alloc[FunctionResult](1)
    kept.unsafe_write(FunctionResult(function, arrays^))
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _CHUNKS * _CHUNK:
                raise Error("RuntimeError: mojolearn core C API: more than " + String(_CHUNKS * _CHUNK)
                    + " live results (free them with mojolearn_result_free)")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[ResultEntry](length=_CHUNK, fill=ResultEntry()))
                # the new chunk's buffer never moves (the chunk is never grown); its address is published here
                store[].addresses[len(store[].chunks) - 1] = Int(store[].chunks[len(store[].chunks) - 1].unsafe_ptr())
            index = store[].count
            store[].count += 1
        var entry = _EntryPtr(unsafe_from_address=store[].addresses[index // _CHUNK]
            + (index % _CHUNK) * size_of[ResultEntry]())
        entry[].generation += 1
        if entry[].generation >= _GENERATION_WRAP:
            entry[].generation = 1  # wraps far beyond any stale handle's lifetime
        entry[].address = Int(kept)
        entry[].live = True
        return _RESULT_TAG + entry[].generation * _INDEX_SPAN + index + 1
    except error:
        kept.unsafe_deinit_pointee()
        kept.free()
        raise error
    finally:
        shared_slot_unlock(lock)


def result_at(handle: Int) raises -> FunctionResultPtr:
    """The live result of `handle` (NO lock: the chunk words never move); a stale, freed or made-up handle is
    refused in words (a handle without the result tag: a member state's, or made up). Every read."""
    if handle <= _RESULT_TAG:
        raise _refused(handle)
    var index = handle % _INDEX_SPAN - 1
    var generation = (handle - _RESULT_TAG) // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        raise _refused(handle)
    var store = _STORE.get_or_create_ptr()
    var base = store[].addresses.unsafe_ptr()[index // _CHUNK]
    if base == 0:
        raise _refused(handle)
    var entry = _EntryPtr(unsafe_from_address=base + (index % _CHUNK) * size_of[ResultEntry]())
    if not entry[].live or entry[].generation != generation or entry[].address == 0:
        raise _refused(handle)
    return FunctionResultPtr(unsafe_from_address=entry[].address)


def result_release(handle: Int):
    """Free `handle`'s result (its fields' bytes with it) and its slot for a later mint. Never raises; a handle that
    is not live is left alone (a second free is a no-op; a handle without the result tag is never a result's). Once
    per free."""
    if handle <= _RESULT_TAG:
        return
    var index = handle % _INDEX_SPAN - 1
    var generation = (handle - _RESULT_TAG) // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        return
    var address = 0
    try:
        var store = _STORE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        var base = store[].addresses.unsafe_ptr()[index // _CHUNK]
        if base != 0:
            var entry = _EntryPtr(unsafe_from_address=base + (index % _CHUNK) * size_of[ResultEntry]())
            if entry[].live and entry[].generation == generation:
                address = entry[].address
                entry[].live = False
                entry[].address = 0
                store[].free.append(index)
        shared_slot_unlock(lock)
    except:
        pass
    if address != 0:
        # freed outside the lock: the bytes are this result's alone once its slot is no longer live
        var kept = FunctionResultPtr(unsafe_from_address=address)
        kept.unsafe_deinit_pointee()
        kept.free()


def result_field(result: FunctionResultPtr, name: String) raises -> Int:
    """The index of `result`'s field `name`; refused in words naming the fields it has. A scan of the result's few
    fields, once per read (never per element)."""
    for i in range(len(result[].arrays)):  # small-loop(the fields of one result, once per read)
        if result[].arrays[i].name == name:
            return i
    var names = String("")
    for i in range(len(result[].arrays)):  # small-loop(the fields' names, for the refusal only)
        names += (", " if i > 0 else "") + result[].arrays[i].name
    raise Error("KeyError: mojolearn core: the result has no field '" + name + "' (its fields: " + names + ")")


def result_copy(field: ResultArray, dst: Int, dst_bytes: Int, dst_dtype: Int) raises:
    """`field` into the caller's dense `dst` of `dst_bytes` bytes: `dst_dtype` -1 as stored (row-major), else
    MEMBER_F32 / _F64 / _I32 / _I64, or-ed with RESULT_LAYOUT_COLUMN_MAJOR for a column-major matrix. A buffer too
    small is refused before anything is written. One copy (a same-dtype row-major read is one memcpy; any other
    form one conversion pass over row tasks)."""
    if field.dtype == RESULT_DTYPE_TEXT:
        # a TEXT field (decision (a): get_feature_names_out's names) is copied as stored: its NUL-ended values
        if dst_dtype >= 0 and dst_dtype != RESULT_DTYPE_TEXT:
            raise Error("TypeError: mojolearn core: result field '" + field.name + "' is TEXT (NUL-ended UTF-8 values): "
                + "read it with dtype -1 or MOJOLEARN_DTYPE_TEXT, not " + String(dst_dtype))
        var need = len(field.data)
        if dst == 0 or dst_bytes < need:
            raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' needs " + String(need)
                + " bytes, the buffer holds " + String(dst_bytes))
        if need > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr())),
                          count=need)
        return
    var wanted = field.dtype if dst_dtype < 0 else (dst_dtype & (RESULT_LAYOUT_COLUMN_MAJOR - 1))
    var column_major = dst_dtype >= 0 and (dst_dtype & RESULT_LAYOUT_COLUMN_MAJOR) != 0 and field.rows > 1 and field.cols > 1
    if column_major and field.rank > 2:
        # lane RECONCILE (ABI 9 ranks): a field of rank above 2 is read row-major (C order) only
        raise Error("TypeError: mojolearn core C API: result field '" + field.name + "' has rank " + String(field.rank)
            + "; it is read row-major")
    var item = result_item_bytes(wanted)
    if item == 0:
        raise Error("TypeError: mojolearn core: a result field is read as float32, float64, int32 or int64, not dtype "
            + String(wanted))
    var count = field.count()
    if dst == 0 or dst_bytes < count * item:
        raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' needs " + String(count * item)
            + " bytes, the buffer holds " + String(dst_bytes))
    if count == 0:
        return
    var src = Int(field.data.unsafe_ptr())
    if wanted == field.dtype and not column_major:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=count * item)
    else:
        var cols = field.cols if field.cols > 0 else 1
        member_convert(src, field.dtype, cols, dst, wanted, field.rows, cols, column_major)
    _ = len(field.data)  # read through `src` above
