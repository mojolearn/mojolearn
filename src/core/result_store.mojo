# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  result_hold(handle) / result_drop    lane interchange: a DLPack / Arrow export holds the bytes it reads in place; the
                                       last holder (the handle's free or an export's deleter) frees them, once

THE HANDLE is opaque to every adapter: (1 << 62) | (generation << 32) | (slot + 1), never 0. The tag bit 62 tells a
result handle from a member state handle (core/member_state_table.mojo: (generation << 32) | (slot + 1), the same
form without the tag; audit P3-F0-AUDIT: without it a state handle given as a result read whatever result held the
same slot and generation), so the generation wraps below 2^30.

DEVICE BUFFERS (lane care-spine, care-classical WIRING W1): a result may OWN image pool buffers (`ResultDevice`:
the image entry, its free operation and the buffer id; `result_hold_device` at mint, `result_device` to read one),
freed through that entry at its release and never copied to the host unless a reader asks for host bytes (lu_factor's
resident pair: lu_solve solves on them, as the old Python pair's device holders did). The core keeps words only, no
device code. A freed, stale, foreign or made-up handle is refused
in words, never a dangling pointer. A result may be read from any thread; reading a result concurrently with its
free stays the caller's contract (as for a member state). A read answers a pointer into the result's own heap
block (allocated once at mint, never moved: a later mint allocates its own block and only appends chunk words),
valid until that handle is freed.

SHAPES (the function surface's rule, capi SHARED NEEDS in the lane's RESULT): `rows` x `cols` elements, row-major;
`cols` 0 is a vector of `rows` elements (rank 1); a scalar is rank 0 (`rows` 1, `cols` 0). The element count is
rows * max(cols, 1). A field of rank 3 .. 8 (ABI 9's ranks, lane RECONCILE) is its row-major flat view (rows the
first extent, cols the product of the others) with every extent in `ResultArray.shape`.

THE STORE: one process-wide named slot (`MojolearnFunctionResultsV2`, core/shared_slot.mojo) of fixed chunks of 256
entries that never move, found through `addresses` (sized once at creation, never grown), so a reader takes no lock;
one lock word, taken only by mint and release. Each entry holds the address of its result, allocated once at mint
(`alloc`) and freed at release. Two C libraries in one process (a CPU and a GPU column) share the slot by name: a
result holds host bytes and, for a device-resident result, entry words (no route, no kernel state), so either
library may read or free it. A free on ANY thread is safe for the device too (lane concurrency, settling care-spine's
doubt): an owned device buffer is freed through its image's published GPU entry, which holds the device-work lock
around its body (`DeviceWorkHold(device_work_entry())`, e.g. x_decomp/descriptor_device.mojo `x_decomp_device_v1`),
and the store's lock is released before that call (no spin lock is held across device work).

Cost: mint and release are one locked free-list operation and one allocation / free each; `result_at` is one
named-slot fetch and three compares. Serial by nature (one result per call); the copy out is parallel inside.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast, unsafe_memcpy
from std.atomic import Atomic  # lane interchange: the result's holders word (`result_hold` / `result_drop`)
from std.sys.info import size_of
# (the dtype words from their leaf, core/member_dtypes.mojo, 2026-12-14: the same names core/member_abi.mojo re-exports;
# this store then compiles none of the member ABI's tables)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_C64, MEMBER_C128, MEMBER_ESTIMATOR,
)
from core.member_dtypes import MEMBER_BOOL  # lane thin3-core: a bool field read column-major
from core.member_dtypes import MEMBER_DATETIME, MEMBER_TIMEDELTA  # lane w8-core: tick fields read as their int64 ticks
from core.checked_size import checked_mul  # lane w711a: a described dst's reach (`result_copy_times`)
from core.member_convert import member_convert
from core.member_dtypes import member_dtype_bytes
from core.nan_canon import NAN_CANON_ON, nan_canon_dtype, nan_canon_words  # the publishing pass, at mint
from core.host_parallel import host_parallelize  # lane thin2-core (row 37): the column-major N-d read
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.entry_table import EntryRef, entry_ref_call

comptime _CHUNK = 256
#: The chunk words of the store, fixed at creation: at most _CHUNKS * _CHUNK (1,048,576) live results at once.
comptime _CHUNKS = 4096
comptime _INDEX_SPAN = 4294967296  # 2^32: the slot field of a handle
#: Bit 62: every result handle carries it, no member state handle does (module note).
comptime _RESULT_TAG = 4611686018427387904
#: The generation wraps below 2^30, so the generation field never reaches the tag bit.
comptime _GENERATION_WRAP = 1073741823

# THE FIELDS OF A RESULT AS VALUES live in core/result_array.mojo (moved unchanged, lane w57-decls, 2026-12-13): the
# structs `ResultArray` and `ResultNesting`, `result_shaped`, `result_zero_width`, `result_item_bytes`,
# `result_notices_append`, and the result words (RESULT_DTYPE_TEXT, RESULT_LAYOUT_COLUMN_MAJOR, the notices' names, the
# nesting and form words). A unit that only builds fields imports that module and compiles no store. Every name is
# imported back here, so an importer of this module finds them where they were.
from core.result_array import (
    ResultArray, ResultNesting, result_shaped, result_zero_width, result_item_bytes, result_notices_append,
    RESULT_LAYOUT_COLUMN_MAJOR, RESULT_DTYPE_TEXT, RESULT_NOTICES, RESULT_NOTICE_CATEGORIES, RESULT_NESTING,
    RESULT_NESTING_FORMS, RESULT_NESTING_COUNTS, RESULT_FORM_LIST, RESULT_FORM_TUPLE, RESULT_FORM_MAPPING,
    RESULT_KEY_ESCAPE, RESULT_FORM_FIELD, RESULT_ANSWER_VALUE, RESULT_ANSWER_FIELDS, RESULT_ANSWER_CSR,
    RESULT_SHARED_TABLE, RESULT_LAYOUT_DEVICE, RESULT_DEVICE_WORDS, result_device_field,
)

#: lane w683: a device field's free callback (header word 4; core/result_array.mojo RESULT_DEVICE_WORDS): void (*)(owner)
#: WHY A SECOND WAY BESIDE `ResultDevice` (audit w683a, AGENTS.md "No duplicates": the reason written beside it): a
#: `ResultDevice` is an IMAGE POOL BUFFER ID a later call of the same family reads (lu_factor's resident pair), attached
#: after the mint by `result_hold_device` with the image entry that frees it, and it has no address, dtype or shape. A
#: device FIELD is a public output a caller hands to its framework through mojolearn_result_dlpack: it needs its device
#: address, element dtype, extents and device id beside the free, it is put in the sink before the RESULT exists (the
#: session's run has no handle to attach to), and its owner is the allocating library's DeviceBuffer, freed by that
#: library's function on whichever thread drops the last hold (a DLPack deleter). One field header carries all of it; the
#: pool-id form keeps its own reader (`result_device`)
comptime ResultDeviceFree = def(Int) thin abi("C") -> NoneType


def _device_free_of(code: Int) -> ResultDeviceFree:
    var word = code
    var callback = Pointer(to=word).unsafe_bitcast[ResultDeviceFree]()[]
    _ = word
    return callback


def result_field_free(field: ResultArray):
    """A DEVICE FIELD's device words (core/result_array.mojo RESULT_LAYOUT_DEVICE) freed by the callback of the library that
    allocated them (header words 3 and 4), for the field's one owner as it ends: a RESULT's last holder (`result_drop`), or an
    entry's fields that no RESULT took (core/fn_entry_kit.mojo `FnResult`). One bit test for any other field. Never raises."""
    if field.on_device():
        var owner = field.device_word(3)
        var code = field.device_word(4)
        if owner != 0 and code != 0:
            _device_free_of(code)(owner)


def result_notice_at(handle: Int, index: Int, mut category: Int, mut text: String) raises -> Bool:
    """Notice `index` (0, 1, ...) of RESULT `handle` (capi mojolearn_result_notice): its category and text; False past
    the end (index >= count, or no notices field: the adapter's loop end); a negative index refused. One scan of the
    result's few fields and of the TEXT field's bytes up to the index, once per read (no lock, no copy of the field)."""
    if index < 0:
        raise Error("ValueError: mojolearn core C API: a notice index is 0 or more, got " + String(index))
    var result = result_at(handle)
    var at_text = -1
    var at_category = -1
    for i in range(len(result[].arrays)):  # small-loop(the fields of one result)
        if result[].arrays[i].name == RESULT_NOTICES:
            at_text = i
        elif result[].arrays[i].name == RESULT_NOTICE_CATEGORIES:
            at_category = i
    if at_text < 0 or at_category < 0:
        return False
    ref texts = result[].arrays[at_text]
    ref categories = result[].arrays[at_category]
    if index >= texts.rows or index >= categories.rows:
        return False
    var start = 0
    var seen = 0
    var k = 0
    while k < len(texts.data) and seen < index:  # small-loop(the notices' bytes before the one asked)
        if texts.data[k] == 0:
            seen += 1
            start = k + 1
        k += 1
    var stop = start
    while stop < len(texts.data) and texts.data[stop] != 0:  # small-loop(one notice's bytes)
        stop += 1
    var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=Int(texts.data.unsafe_ptr()) + start),
                    length=stop - start)
    text = String(from_utf8=span)
    category = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(categories.data.unsafe_ptr()))[unsafe_offset=index])
    return True


struct ResultDevice(Copyable, Movable):
    """A DEVICE BUFFER A RESULT OWNS (lane care-spine, care-classical WIRING W1): an image's pool buffer `handle`, freed
    with the result through the image entry that made it (`entry`, operation `free_op`: the image's own free, e.g.
    x_decomp's XD_DEV_FREE). `name` names it for the readers (`result_device`); its words never come to the host unless
    a reader asks (a field holds the host bytes a reader of host words gets). The core holds the entry and the handle
    only: no device code here, so the CPU column builds this file unchanged (a CPU library never mints one)."""
    var name: String
    var entry: EntryRef
    var free_op: Int
    var handle: Int

    def __init__(out self, var name: String, entry: EntryRef, free_op: Int, handle: Int):
        self.name = name^
        self.entry = entry
        self.free_op = free_op
        self.handle = handle


struct FunctionResult(Movable):
    """A kept result: the public function it came from (its id in the function table), its fields and the device
    buffers it owns (empty for every result but a device-resident one; freed at its release)."""
    var function: Int
    var arrays: List[ResultArray]
    var devices: List[ResultDevice]
    # lane wiring-core (parity-wiring's W6 defect): the table states this result OWNS (the `_IterableCV` splitters the
    # C entry made from a FOLD_PAIRS value of the call that kept it); handed back by `result_release_states` so the C
    # library frees them exactly once with the result (this file cannot free a table state: the state ops import it)
    var states: List[Int]
    # lane adapters-thin (rows 11-15; capi mojolearn_result_form, mojolearn_result_count / _name): THE PUBLIC FIELDS (the
    # indexes of every field whose name does not start with '@' and is not a notice field, in order) and THE FORM (the
    # "@form" word the core wrote, else RESULT_FORM_VALUE for one public field, else _FIELDS; `nested` when "@nesting" is
    # held), made ONCE at mint (one pass over the few names), so every read is an index, never a name filter in an adapter
    var public: List[Int]
    var form: Int
    var nested: Bool
    # lane fields-form (2026-12-11; capi mojolearn_result_read): THE FORM FIELDS (the indexes of every field whose name
    # starts with '@': "@form", "@handles", "@names", "@nesting", "@nesting_forms", "@nesting_counts"), in order, made in
    # the same pass at mint, so the one read call lists them after the public fields and no reader asks one by name
    var formed: List[Int]
    # lane interchange (2026-12-10; capi mojolearn_result_dlpack / _arrow): THE HOLDERS of the result's bytes, one int64
    # word changed atomically: 1 for the handle, plus one per field handed out as a DLPack tensor or an Arrow array (the
    # export reads the field's own bytes in place: no copy). The bytes are freed by whichever holder goes last
    # (`_result_drop`): the handle's mojolearn_result_free, or the last export's deleter / release. A result never handed
    # out pays one word and one atomic decrement at its free
    var holders: List[Int64]

    def __init__(out self, function: Int, var arrays: List[ResultArray], single_form: Int = RESULT_ANSWER_VALUE):
        self.function = function
        self.arrays = arrays^
        self.devices = List[ResultDevice]()
        self.states = List[Int]()
        self.public = List[Int]()
        self.form = -1
        self.nested = False
        self.formed = List[Int]()
        self.holders = List[Int64](length=1, fill=Int64(1))
        self.reindex(single_form)

    def reindex(mut self, single_form: Int = RESULT_ANSWER_VALUE):
        """The public fields, the form and the nested mark made from the fields (module note on `public`): at mint, and
        again by a caller that adds fields to a minted result (core/function_call.mojo: an entry-minted RESULT that the
        call's own fields join). One pass over the few names, read in place (thin-core audit: no String copy per field:
        the mint runs on every RESULT call); the words are written to `self` after the pass."""
        var public = List[Int](capacity=len(self.arrays))
        var formed = List[Int]()
        var form = -1
        var nested = False
        for i in range(len(self.arrays)):  # small-loop(the fields of one result, once at mint)
            var bytes = self.arrays[i].name.as_bytes()
            if len(bytes) > 0 and bytes[0] == UInt8(64):  # '@': a form word, never public
                formed.append(i)  # lane fields-form: listed after the public fields by mojolearn_result_read
                if self.arrays[i].name == RESULT_NESTING:
                    nested = True
                elif (self.arrays[i].name == RESULT_FORM_FIELD and len(self.arrays[i].data) >= 8
                      and self.arrays[i].dtype == MEMBER_I64):
                    form = Int(MutPointer[Int64, MutUntrackedOrigin](
                        unsafe_from_address=Int(self.arrays[i].data.unsafe_ptr()))[unsafe_offset=0])
                continue
            if self.arrays[i].name == RESULT_NOTICES or self.arrays[i].name == RESULT_NOTICE_CATEGORIES:
                continue
            public.append(i)
        if form < 0:
            # (thin-core audit: a NESTED RESULT of one public field, a container of one item, is a structure: FIELDS,
            # so the one nested reader answers the 1-tuple / 1-list, never the bare item)
            form = single_form if len(public) == 1 and not nested else RESULT_ANSWER_FIELDS
        self.public = public^
        self.formed = formed^
        self.form = form
        self.nested = nested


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


# V2 (lane care-spine): FunctionResult gained `devices`; two libraries of one process must agree on its layout.
# Version 2 with the name (lane concurrency, core/shared_slot.mojo THE RULE: name and version move together).
# V3 (lane wiring-core): FunctionResult gained `states`
# V4 (lane adapters-thin): FunctionResult gained `public`, `form`, `nested` (made at mint)
# V5 (lane interchange): FunctionResult gained `holders` (the exports that read its bytes in place)
# V6 (lane fields-form): FunctionResult gained `formed` (its '@' form fields, listed by mojolearn_result_read)
# V7 (lane core-owed-f): ResultArray lost `zero_width` (read from the shape: `is_zero_width()`)
# V8 (lane w683): no layout change, a MEANING change two libraries of one process must agree on: a field whose dtype
# word carries RESULT_LAYOUT_DEVICE is a device field whose words `result_drop` frees through its header's callback (a
# V7 library freeing such a result would leak the device words); name and version move together
comptime _STORE = SharedSlot[ResultStore, "MojolearnFunctionResultsV8", 8]
comptime _EntryPtr = MutPointer[ResultEntry, MutUntrackedOrigin]


def _refused(handle: Int) -> Error:
    return Error("ValueError: mojolearn core C API: result " + String(handle) + " is not a live result")


def result_fields_publish(mut arrays: List[ResultArray]):
    """THE PUBLISHING PASS (core/nan_canon.mojo) over a result's fields: every NaN word of a float field (float32,
    float64, float16, bfloat16, complex) becomes its format's one word, in place, before any reader sees it (a read
    into the caller's buffer, mojolearn_result_read, a DLPack / Arrow export of the bytes in place, a digest of the
    fields). Integer, bool, text and handle fields pay one dtype compare. `identical` only. Once per result, the
    fields' words over the host's cores; a store only where a NaN is. A field already published (its `published`
    mark: by an earlier call of this, or by the producer that wrote it, core/member_host_door.mojo) is not read again,
    one Bool test; every field leaves marked."""
    comptime if NAN_CANON_ON:
        for i in range(len(arrays)):  # small-loop(the fields of one result, once at mint)
            if arrays[i].published:
                continue
            if nan_canon_dtype(arrays[i].dtype):
                var item = member_dtype_bytes(arrays[i].dtype)
                var n = min(arrays[i].count(), len(arrays[i].data) // max(item, 1))
                _ = nan_canon_words(Int(arrays[i].data.unsafe_ptr()), arrays[i].dtype, n)
            arrays[i].published = True


def result_mint(function: Int, var arrays: List[ResultArray], single_form: Int = RESULT_ANSWER_VALUE) raises -> Int:
    """Keep `arrays` (moved, never copied) as a result of `function` and return its handle (never 0). Once per call
    that keeps a result. A mapping producer sets single_form to RESULT_ANSWER_FIELDS so its sole key is retained.
    Every float field leaves with the one NaN word of its format (`result_fields_publish`, here, so every producer's
    RESULT is covered: the C functions', the function call's, every image entry's own mint); a field its producer
    published already (core/function_call.mojo before its digest outputs, a core-held member output) carries the
    `published` mark and is not read twice."""
    result_fields_publish(arrays)
    var kept = unsafe_alloc[FunctionResult](1)
    kept.unsafe_write(FunctionResult(function, arrays^, single_form))
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    var minted = 0
    var refusal = String("")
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
        minted = _RESULT_TAG + entry[].generation * _INDEX_SPAN + index + 1
    except error:
        refusal = String(error)
    shared_slot_unlock(lock)
    if minted == 0:
        # (`arrays` came in whole: no caller holds a field any more, so the device words of a refused mint are freed here.
        # Outside the lock, as `result_release_states` frees: a device free waits for the device-work lock, whose holder may be
        # minting)
        for i in range(len(kept[].arrays)):  # small-loop(the fields of one result, at a refused mint only)
            result_field_free(kept[].arrays[i])
        kept.unsafe_deinit_pointee()
        kept.unsafe_free()
        raise Error(refusal)
    return minted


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
    var base = store[].addresses.unsafe_ptr()[unsafe_offset=index // _CHUNK]
    if base == 0:
        raise _refused(handle)
    var entry = _EntryPtr(unsafe_from_address=base + (index % _CHUNK) * size_of[ResultEntry]())
    if not entry[].live or entry[].generation != generation or entry[].address == 0:
        raise _refused(handle)
    return FunctionResultPtr(unsafe_from_address=entry[].address)


def result_release(handle: Int):
    """Free `handle`'s result (its fields' bytes with it) and its slot for a later mint. Never raises; a handle that
    is not live is left alone (a second free is a no-op; a handle without the result tag is never a result's). Once
    per free. A result that owns table states (`result_hold_states`) is released by `result_release_states` (the C
    library's mojolearn_result_free), which hands them back to be freed."""
    _ = result_release_states(handle)


def result_hold_states(handle: Int, states: List[Int]) raises:
    """Lane wiring-core (parity-wiring's W6 defect): result `handle` OWNS the table states `states` from here on; they
    come back once from `result_release_states` at its release. The minting caller attaches them before it hands the
    handle out (no reader runs concurrently). Once per call that kept a result and made states (none: not called)."""
    if len(states) == 0:
        return
    var kept = result_at(handle)  # (lane w1351: the store read once, not once a state)
    for k in range(len(states)):  # small-loop(the states one call made: none or one)
        kept[].states.append(states[k])


def result_release_states(handle: Int) -> List[Int]:
    """`result_release`, answering the table states the result owned (empty for every other result), moved out before
    its bytes go: the caller frees each exactly once. Never raises."""
    var owned = List[Int]()
    if handle <= _RESULT_TAG:
        return owned^
    var index = handle % _INDEX_SPAN - 1
    var generation = (handle - _RESULT_TAG) // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        return owned^
    var address = 0
    try:
        var store = _STORE.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        var base = store[].addresses.unsafe_ptr()[unsafe_offset=index // _CHUNK]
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
        # freed outside the lock: the slot is no longer live, so no new holder can come (`result_hold` reads a live slot)
        var kept = FunctionResultPtr(unsafe_from_address=address)
        swap(owned, kept[].states)  # (lane wiring-core) the owned states go back to the caller, once
        # lane interchange: the handle's hold dropped; the bytes go now unless a DLPack / Arrow export still reads them
        result_drop(address)
    return owned^


def result_hold(handle: Int) raises -> Int:
    """Lane interchange (capi mojolearn_result_dlpack / _arrow): one more holder of `handle`'s bytes (an export that reads
    a field in place), answered as the result's address, which the export gives back once to `result_drop`. The handle
    must be live (refused in words otherwise). One locked check and one atomic increment per export.
    Audit interchange (two threads): taken UNDER THE STORE LOCK that `result_release_states` takes to mark the slot
    dead, so a hold either comes before the free (the free's drop then leaves the bytes to the export) or after it
    (refused: the slot is dead); without the lock a free between the live check and the increment freed the bytes
    the increment then wrote."""
    if handle <= _RESULT_TAG:
        raise _refused(handle)
    var index = handle % _INDEX_SPAN - 1
    var generation = (handle - _RESULT_TAG) // _INDEX_SPAN
    if index < 0 or index >= _CHUNKS * _CHUNK:
        raise _refused(handle)
    var address = 0
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    var base = store[].addresses.unsafe_ptr()[unsafe_offset=index // _CHUNK]
    if base != 0:
        var entry = _EntryPtr(unsafe_from_address=base + (index % _CHUNK) * size_of[ResultEntry]())
        if entry[].live and entry[].generation == generation and entry[].address != 0:
            address = entry[].address
            var kept = FunctionResultPtr(unsafe_from_address=address)
            _ = Atomic.fetch_add(rebind[MutPointer[Int64, MutUntrackedOrigin]](kept[].holders.unsafe_ptr()), Int64(1))
    shared_slot_unlock(lock)
    if address == 0:
        raise _refused(handle)
    return address


def result_drop(address: Int):
    """Lane interchange: one holder of the result at `address` gone (the handle's free, or an export's deleter /
    release); the last one frees its device buffers and its bytes, EXACTLY ONCE (the atomic decrement that leaves 0).
    Never raises."""
    if address == 0:
        return
    var kept = FunctionResultPtr(unsafe_from_address=address)
    var before = Atomic.fetch_add(rebind[MutPointer[Int64, MutUntrackedOrigin]](kept[].holders.unsafe_ptr()), Int64(-1))
    if before != Int64(1):
        return
    for d in range(len(kept[].devices)):  # driver-loop: over the result's device buffers (none or a few)
        # lane care-spine (W1): each owned device buffer freed through the image that made it; never raises
        try:
            var word: List[Int] = [kept[].devices[d].handle]
            _ = entry_ref_call(kept[].devices[d].entry, kept[].devices[d].free_op, List[Int](), word,
                               List[Float64]())
        except:
            pass  # a free that fails leaves the pool buffer to the image's teardown; the result goes regardless
    for i in range(len(kept[].arrays)):  # small-loop(the fields of one result, once at its last release)
        # lane w683: a DEVICE FIELD's device words freed here, once
        result_field_free(kept[].arrays[i])
    kept.unsafe_deinit_pointee()
    kept.unsafe_free()


def result_hold_device(handle: Int, var name: String, entry: EntryRef, free_op: Int, device: Int) raises:
    """Lane care-spine (care-classical WIRING W1): result `handle` OWNS device buffer `device` of the image behind
    `entry` from here on, freed at its release (`free_op` the image's free). The minting caller attaches it before it
    hands the handle out (no reader runs concurrently). Once per owned buffer, at mint."""
    result_at(handle)[].devices.append(ResultDevice(name^, entry, free_op, device))


def result_device(result: FunctionResultPtr, name: String) -> Int:
    """The device buffer `name` the result owns, -1 when it owns none of that name (a result made on another route).
    A scan of its few device holds, once per read."""
    for d in range(len(result[].devices)):  # small-loop(the result's device buffers: none or a few)
        if result[].devices[d].name == name:
            return result[].devices[d].handle
    return -1


def result_field(result: FunctionResultPtr, name: String) raises -> Int:
    """The index of `result`'s field `name`; refused in words naming the fields it has. A scan of the result's few
    fields, once per read (never per element)."""
    for i in range(len(result[].arrays)):  # small-loop(the fields of one result, once per read)
        if result[].arrays[i].name == name:
            if result[].form == RESULT_SHARED_TABLE and name != "@form":
                return result[].public[0]
            return i
    var names = String("")
    for i in range(len(result[].arrays)):  # small-loop(the fields' names, for the refusal only)
        names += (", " if i > 0 else "") + result[].arrays[i].name
    raise Error("KeyError: mojolearn core: the result has no field '" + name + "' (its fields: " + names + ")")


def _result_copy_column_major_nd(field: ResultArray, dst: Int, dst_bytes: Int, wanted: Int) raises:
    """A field of rank above 2 (stored row-major, C order) into `dst` in COLUMN-MAJOR order (lane thin2-core, row 37:
    the order MATLAB and Julia hold an N-d array in), in dtype `wanted`. Element q of the dst is the element at the
    coordinates q unravels to with the first axis fastest. ONE pass across the host's cores by element chunks (lane
    thin3-core, audit of thin2-core: a dtype that differs is converted inside the same pass, a task's chunk gathered
    into its own small buffer and converted straight into the dst by `member_convert`, never a whole row-major scratch
    copy first); only a column-major read of such a field pays it. A buffer too small is refused before anything is
    written."""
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
    var extents = List[Int](capacity=field.rank)
    for a in range(field.rank):  # small-loop(the field's axes: at most 8)
        extents.append(field.extent(a))
    column_major_nd_copy(Int(field.data.unsafe_ptr()), field.dtype, field.byte_count() // count, extents, dst, wanted,
                         "result field '" + field.name + "'")
    _ = len(field.data)


struct AxisWalk(Movable):
    """Where each element of a pass over an N-d array lies, one after another (audit w1374; lane w1351's T9): `offset` is the
    sum of index x stride over the axes, which are given the fastest first. Made once a task, at the task's first element
    `q`, where its index on each axis is unravelled with one divide and one modulo an axis; `step` moves it to the next
    element: one addition, and a carry where an axis ends. Each element was unravelled whole before (two divisions an
    axis an element) at the three passes below, which wrote the loop each for themselves. No extent is 0."""
    var extents: List[Int]
    var strides: List[Int]
    var at: List[Int]
    var offset: Int

    def __init__(out self, q: Int, var extents: List[Int], var strides: List[Int]):
        var at = List[Int](capacity=max(len(extents), 1))
        var offset = 0
        var rest = q
        for a in range(len(extents)):  # small-loop(the axes, once a task)
            var index = rest % extents[a]
            rest //= extents[a]
            at.append(index)
            offset += index * strides[a]
        self.extents = extents^
        self.strides = strides^
        self.at = at^
        self.offset = offset

    @always_inline
    def step(mut self):
        """To the next element (past the last one: back to the first)."""
        for a in range(len(self.extents)):  # small-loop(the axes that end at this element: most often the first alone)
            self.at[a] += 1
            self.offset += self.strides[a]
            if self.at[a] < self.extents[a]:
                return
            self.offset -= self.at[a] * self.strides[a]
            self.at[a] = 0


def column_major_nd_copy(src: Int, src_dtype: Int, src_item: Int, extents: List[Int], dst: Int, wanted: Int,
                         what: String) raises:
    """Row-major (C order) elements at `src` of `src_dtype` (`src_item` bytes each), of the given extents, into `dst`
    in COLUMN-MAJOR order (the first axis fastest) in dtype `wanted`: `_result_copy_column_major_nd`'s pass, shared by a
    fitted attribute's column-major read at any rank (lane core-forms, B6: capi mojolearn_estimator_attribute; MATLAB's
    `ml_reorder` second copy). The caller checked the dst's bytes. One pass over the host's cores by element chunks."""
    var item = result_item_bytes(wanted)
    var count = 1
    for a in range(len(extents)):  # small-loop(the axes: at most 8)
        count *= extents[a]
    if count <= 0:
        return
    var convert = wanted != src_dtype
    var failed = List[Int](length=1, fill=0)  # a task's conversion refusal, raised after the pass
    var at_failed = Int(failed.unsafe_ptr())
    var rank = len(extents)
    var strides = List[Int](length=rank, fill=1)  # the row-major stride of each axis, in elements
    for a in range(rank - 2, -1, -1):  # small-loop(the field's axes)
        strides[a] = strides[a + 1] * extents[a + 1]
    var at_extents = Int(extents.unsafe_ptr())
    var at_strides = Int(strides.unsafe_ptr())
    var tasks = max(host_predict_task_count_work(count, count * item), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _part(task: Int) {imm src, imm dst, imm item, imm src_item, imm src_dtype, imm wanted, imm convert, imm rank,
                          imm at_extents, imm at_strides, imm at_failed, imm count, imm chunk}:
        var e = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_extents)
        var s = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_strides)
        var lo = task * chunk
        var hi = min(count, lo + chunk)
        if lo >= hi:
            return
        # the same dtype: straight into the dst; another: into this task's own buffer, converted below in one call
        var held = List[UInt8](unsafe_uninit_length=max((hi - lo) * src_item, 8) if convert else 8)
        var out = Int(held.unsafe_ptr()) - lo * src_item if convert else dst
        var step = src_item if convert else item
        var axes = List[Int](capacity=max(rank, 1))
        var jumps = List[Int](capacity=max(rank, 1))
        for a in range(rank):  # small-loop(the field's axes, the first fastest: at most 8)
            axes.append(e[unsafe_offset=a])
            jumps.append(s[unsafe_offset=a])
        var walk = AxisWalk(lo, axes^, jumps^)
        for q in range(lo, hi):  # native data loop (this task's elements)
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=out + q * step),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src + walk.offset * src_item),
                          count=step)
            walk.step()
        if convert:
            try:
                member_convert(Int(held.unsafe_ptr()), src_dtype, hi - lo, dst + lo * item, wanted, 1, hi - lo, False)
            except:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at_failed)[] = 1
        _ = len(held)  # read through `out` above

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)
    _ = len(extents)  # read through their addresses by the tasks
    _ = len(strides)
    if failed[0] != 0:
        raise Error("TypeError: mojolearn core: " + what + " of dtype " + String(src_dtype)
            + " cannot be read as dtype " + String(wanted))


#: lane core-forms (B7; capi MOJOLEARN_LAYOUT_STRIDED in a result read's dst_dtype, MOJOLEARN_STRIDED_IMAG_PLANE in the
#: descriptor's flags; core/admission_array.mojo ADMIT_LAYOUT_STRIDED / ADMIT_STRIDED_IMAG_PLANE, restated: this light
#: file imports no admission)
comptime RESULT_LAYOUT_STRIDED = 2048
comptime RESULT_STRIDED_IMAG_PLANE = 8


def result_copy_planes(field: ResultArray, desc: Int) raises:
    """A COMPLEX field into the caller's TWO PLANES (lane core-forms, B7; was MATLAB's write-back of a complex output,
    mojolearn_mex.c: its (re, im) pairs read, reordered and split once by the gateway): `desc` a `mojolearn_strided`
    with MOJOLEARN_STRIDED_IMAG_PLANE in its flags, dtype C64 (float32 planes) or C128 (float64 planes), the field's
    rank and extents, `data` the real plane, the word `count` the imaginary plane's address, the byte strides those of
    ONE part (any order: MATLAB's column-major planes are its strides). The core writes both planes once, converting the
    part precision where it differs. Refused in words before anything is written: another dtype, flag, rank or extent.
    One pass across the host's cores by element chunks."""
    if field.dtype != MEMBER_C64 and field.dtype != MEMBER_C128:
        raise Error("TypeError: mojolearn core C API: result field '" + field.name + "' is not complex: a strided dst "
            + "(MOJOLEARN_LAYOUT_STRIDED) is taken for a complex field written as two planes only")
    if desc == 0:
        raise Error("ValueError: mojolearn core C API: the two-plane dst descriptor is NULL")
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)
    var real = Int(w[unsafe_offset=0])
    var part_dtype = Int(w[unsafe_offset=1])
    var rank = Int(w[unsafe_offset=2])
    var imag = Int(w[unsafe_offset=5])
    if (Int(w[unsafe_offset=4]) & RESULT_STRIDED_IMAG_PLANE) == 0 or (part_dtype != MEMBER_C64 and part_dtype != MEMBER_C128):
        raise Error("TypeError: mojolearn core C API: result field '" + field.name + "': a strided dst is a complex "
            + "array given as two planes (dtype C64 / C128 with MOJOLEARN_STRIDED_IMAG_PLANE)")
    if rank != field.rank:
        raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' has rank " + String(field.rank)
            + ", the dst descriptor " + String(rank))
    var count = field.count()
    for a in range(rank):  # small-loop(the field's axes: at most 8)
        if Int(w[unsafe_offset=6 + a]) != field.extent(a):
            raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' has extent "
                + String(field.extent(a)) + " on axis " + String(a) + ", the dst descriptor " + String(Int(w[unsafe_offset=6 + a])))
    if count == 0:
        return
    if real == 0 or imag == 0:
        raise Error("ValueError: mojolearn core C API: the two-plane dst needs both planes (data and count words)")
    var src = Int(field.data.unsafe_ptr())
    var in_f32 = field.dtype == MEMBER_C64
    var out_f32 = part_dtype == MEMBER_C64
    var tasks = max(host_predict_task_count_work(count, count * 16), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _planes(task: Int) {imm desc, imm src, imm real, imm imag, imm rank, imm in_f32, imm out_f32, imm count,
                            imm chunk}:
        var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)
        var lo = task * chunk
        var hi = min(count, lo + chunk)
        if lo >= hi:
            return
        var axes = List[Int](capacity=max(rank, 1))
        var jumps = List[Int](capacity=max(rank, 1))
        for axis in range(rank - 1, -1, -1):  # small-loop(the field's axes, the last fastest: at most eight)
            axes.append(Int(words[unsafe_offset=6 + axis]))
            jumps.append(Int(words[unsafe_offset=14 + axis]))
        var walk = AxisWalk(lo, axes^, jumps^)
        for q in range(lo, hi):  # native data loop (this task's elements, row-major)
            var off = walk.offset
            walk.step()
            var re: Float64
            var im: Float64
            if in_f32:
                var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src + q * 8)
                re = Float64(p[unsafe_offset=0])
                im = Float64(p[unsafe_offset=1])
            else:
                var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src + q * 16)
                re = p[unsafe_offset=0]
                im = p[unsafe_offset=1]
            if out_f32:
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=real + off)[] = Float32(re)
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=imag + off)[] = Float32(im)
            else:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=real + off)[] = re
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=imag + off)[] = im

    if tasks <= 1:
        _planes(0)
    else:
        host_parallelize(_planes, tasks)
    _ = len(field.data)  # read through `src` by the tasks


def result_copy_times(field: ResultArray, desc: Int, per: Int64) raises:
    """A DATE-TIME field (int64 nanoseconds since 1970) into the caller's FLOAT64 ticks of `per` nanoseconds (lane w711;
    R's POSIXct seconds, which the R glue divided and floored itself): `desc` a `mojolearn_strided` of dtype
    MOJOLEARN_DTYPE_DATETIME_F64 with the field's rank and extents, its byte strides any order. The whole ticks and the
    fraction apart, the inverse of the input's rule (core/admission_array.mojo `admission_datetime_f64_ns`), so a time
    given in that unit reads back as given; NaT is NaN. The caller (capi/result_c.mojo) checked the dtype and read the
    unit. One pass across the host's cores by element chunks."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=desc)
    var data = Int(w[unsafe_offset=0])
    var rank = Int(w[unsafe_offset=2])
    if rank != field.rank:
        raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' has rank " + String(field.rank)
            + ", the dst descriptor " + String(rank))
    for a in range(rank):  # small-loop(the field's axes: at most 8)
        if Int(w[unsafe_offset=6 + a]) != field.extent(a):
            raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' has extent "
                + String(field.extent(a)) + " on axis " + String(a) + ", the dst descriptor " + String(Int(w[unsafe_offset=6 + a])))
        # THE BOUND of the writes below: element q lies at data + the sum of its index x stride per axis, each axis's
        # reach held here once (as many elements as the field stores; the descriptor states the memory they go to)
        var stride = Int(w[unsafe_offset=14 + a])
        _ = checked_mul(field.extent(a), stride if stride >= 0 else -stride, "a date-time dst's offsets")
    var count = field.count()
    if count == 0:
        return
    if data == 0:
        raise Error("ValueError: mojolearn core C API: the date-time dst's data is NULL")
    var ns = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    var tasks = max(host_predict_task_count_work(count, count * 16), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _times(task: Int) {imm w, imm ns, imm data, imm rank, imm count, imm chunk, imm per}:
        var lo = task * chunk
        var hi = min(count, lo + chunk)
        if lo >= hi:
            return
        var axes = List[Int](capacity=max(rank, 1))
        var jumps = List[Int](capacity=max(rank, 1))
        for axis in range(rank - 1, -1, -1):  # small-loop(the field's axes, the last fastest: at most eight)
            axes.append(Int(w[unsafe_offset=6 + axis]))
            jumps.append(Int(w[unsafe_offset=14 + axis]))
        var walk = AxisWalk(lo, axes^, jumps^)
        for q in range(lo, hi):  # native data loop (this task's elements)
            var off = walk.offset
            walk.step()
            var t = ns[unsafe_offset=q]
            var ticks = Float64(t // per) + Float64(t % per) / Float64(per)  # (floored: the remainder is never negative)
            if t == Int64(-9223372036854775807) - Int64(1):  # NaT
                ticks = bitcast[DType.float64](UInt64(0x7FF8000000000000))
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=data + off)[] = ticks

    if tasks <= 1:
        _times(0)
    else:
        host_parallelize(_times, tasks)
    _ = len(field.data)  # read through `ns` by the tasks


def result_copy(field: ResultArray, dst: Int, dst_bytes: Int, dst_dtype: Int) raises:
    """`field` into the caller's dense `dst` of `dst_bytes` bytes: `dst_dtype` -1 as stored (row-major), else
    MEMBER_F32 / _F64 / _I32 / _I64, or-ed with RESULT_LAYOUT_COLUMN_MAJOR for a column-major matrix. A buffer too
    small is refused before anything is written. One copy (a same-dtype row-major read is one memcpy; any other
    form one conversion pass over row tasks)."""
    if field.on_device():
        # lane w683: a device field's elements are in device memory; the core never copies them to the host (one bit
        # test per read)
        raise Error("TypeError: mojolearn core C API: result field '" + field.name + "' lives on the device (a run on "
            + "device arrays): hand it out with mojolearn_result_dlpack (a CUDA / ROCm DLPack tensor, no copy), or run "
            + "on host arrays for host outputs")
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
    # audit adopt-rust-mojo: an ESTIMATOR field (dtype 13: core/answer_fields.mojo `answer_i64` writes ONE int64 handle
    # per element: get_params' / present's estimator a parameter holds, a function's state output) is copied as its
    # int64 words, read as stored or asked as int64 / 13 (was refused: result_item_bytes answers 0 for 13, "a result
    # field is read as float32, float64, int32 or int64, not dtype 13", so every adapter's as-stored read of it failed)
    # lane w8-core: a DATETIME / TIMEDELTA field (ticks of its unit word, ResultArray.unit) is its int64 ticks the same
    # way: as stored, or asked as int64, its own code, or any real dst (a language with no time type reads the ticks
    # and the unit word)
    var ticks = field.dtype == MEMBER_DATETIME or field.dtype == MEMBER_TIMEDELTA
    var stored = MEMBER_I64 if field.dtype == MEMBER_ESTIMATOR or ticks else field.dtype
    var wanted = stored if dst_dtype < 0 else (dst_dtype & (RESULT_LAYOUT_COLUMN_MAJOR - 1))
    if wanted == MEMBER_ESTIMATOR or (ticks and wanted == field.dtype):
        wanted = MEMBER_I64
    if (field.dtype == MEMBER_C64 or field.dtype == MEMBER_C128) and (wanted == MEMBER_F32 or wanted == MEMBER_F64
                                                                        or (field.dtype == MEMBER_C64 and wanted == MEMBER_C128)):
        # a complex field read as its PARTS (audit-p3-f3b SN4, audit-p3-f4 S-SIG-4): 2 x count float32 (C64) or float64
        # (C128) words, (re, im) interleaved, converted once; a C64 field into a C128 dst is its parts widened to
        # float64. Row-major only (a complex matrix has no column-major parts form)
        var parts = field.count() * 2
        var part_dtype = MEMBER_F32 if field.dtype == MEMBER_C64 else MEMBER_F64
        var into = MEMBER_F64 if wanted == MEMBER_C128 else wanted
        if dst == 0 or dst_bytes < parts * result_item_bytes(into):
            raise Error("ValueError: mojolearn core C API: result field '" + field.name + "' needs "
                + String(parts * result_item_bytes(into)) + " bytes, the buffer holds " + String(dst_bytes))
        if parts > 0:
            member_convert(Int(field.data.unsafe_ptr()), part_dtype, parts, dst, into, 1, parts, False)
        _ = len(field.data)
        return
    var column_asked = dst_dtype >= 0 and (dst_dtype & RESULT_LAYOUT_COLUMN_MAJOR) != 0
    var column_major = column_asked and field.rows > 1 and field.cols > 1
    # lane thin3-core (thin3-g2 NEEDS 3): a field of rank above 2 is read column-major whatever its first extent (a
    # (1, a, b) field was answered row-major by the rows > 1 gate), and a uint8 / bool field of any rank too (read in
    # its own dtype by the N-d pass: member_convert's column pass takes the four reals)
    # audit adopt-r-matlab: every dtype read AS STORED that is not one of the four reals member_convert's column pass
    # takes goes through the same N-d pass, by element size: uint8 and bool as before, and int8, int16, uint16, uint32,
    # uint64, datetime ns (was MATLAB's gateway reorder of a narrow-integer matrix): one copy, no conversion
    var four_reals = field.dtype == MEMBER_F32 or field.dtype == MEMBER_F64 or field.dtype == MEMBER_I32 or (
        field.dtype == MEMBER_I64)
    var bytes_field = wanted == field.dtype and not four_reals and result_item_bytes(wanted) > 0
    if column_asked and (field.rank > 2 or (bytes_field and column_major)):
        # lane thin2-core (row 37; was MATLAB's mex copy loop and Julia's PermutedDimsArray): a field of rank above 2
        # read COLUMN-MAJOR (Fortran order: the first axis fastest), written by the core in one pass
        _result_copy_column_major_nd(field, dst, dst_bytes, wanted)
        return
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
    if wanted == stored and not column_major:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=count * item)
    else:
        var cols = field.cols if field.cols > 0 else 1
        member_convert(src, stored, cols, dst, wanted, field.rows, cols, column_major)
    _ = len(field.data)  # read through `src` above
