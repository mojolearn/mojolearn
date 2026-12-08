# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CROSS-VENDOR FUNCTIONS THROUGH C (lane P1c, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row P1c, section
4): `cross_vendor.ordered_fold`, `cross_vendor.fold_pair` and `cross_vendor.state_hash` of
bindings/mojolearn/cross_vendor.py as ONE typed function entry (`mojolearn.cross_vendor.functions.v1`), Python-free.

ONE BODY. The fold is the door's (bindings/cross_vendor_native_door.mojo `cross_vendor_fold` :158-231): dst = a copy
of `prefix` (or of the first gradient), then every remaining gradient folded into it in logical order, each element
independently, with the per-element recurrence `ordered_fold_step` (ftz(ftz(acc) + ftz(value)), one float32 rounding,
a NaN stored as the canonical word). On the CPU column that is core/hotpath_impl_rows.mojo `ordered_fold_f32` (the
elements in tasks over the host's cores); on a GPU column core/hotpath_device_run.mojo `ordered_fold_f32_device_run`,
the body of the GPU base image's `PB_ORDERED_FOLD_F32` the door reaches for device None / 'gpu' (element-parallel, the
shard order fixed per element, dst resident). Same bits on every column. `fold_pair(total, shard)` is the door's
`pair`: the fold of [total, shard] with no prefix. `state_hash(state)` is the door's `cross_vendor_state_hash`
:234-251: SHA-256 over the raw bytes of state['parameters'], ['m'], ['v'] and ['flags'], in that order.

`trainer_state_hash(trainer)` (lane old-python-core r2 F2; bindings/mojolearn/cross_vendor.py:60) is the door's
`trainer_hash` (bindings/cross_vendor_native_door.mojo :423-424 over `_cross_vendor_trainer` :868-879): replica 0's
raw state export (export_raw(rank=0): the session opened, no admission pass) hashed by the same `state_hash` body.

THE OPERATIONS (the operation word): CV_FN_ORDERED_FOLD 0, CV_FN_FOLD_PAIR 1, CV_FN_STATE_HASH 2,
CV_FN_TRAINER_STATE_HASH 3 (int 0: the trainer's C state handle).
THE REQUEST (all words borrowed until return; core/function_call.mojo lends them):
  addresses (CV_FN_ADDRESSES 4):
    0 ordered_fold's `gradients`: an ARRAY LIST table (core/function_call.mojo, unnamed any_rank items: per item
      [address, cols, MEMBER dtype, the address of its 9-word shape block]; word 0 the item count; 0: not given)
    1 ordered_fold's `prefix` / fold_pair's `total` (0: not given)
    2 fold_pair's `shard`
    3 state_hash's `state`: a NAMED ARRAY LIST table (per item [address, cols, MEMBER dtype, name address, name bytes,
      shape block address]; the names are the rest of the key "state.<name>")
  ints (CV_FN_INTS 20): 0 the rank of address 1, 1..8 its extents (rank_pack 0, extents_pack 1); 9 the rank of
    address 2, 10..17 its extents; 18 the MEMBER dtype of address 1, 19 of address 2
  floats (CV_FN_FLOATS 0)
THE RESULT (the result word): the RESULT this entry mints (core/fn_entry_kit.mojo `fields_mint`; the schema's
`"entry": true` outputs): `total` (float32, n: Python's bytes of n float32 words) for the folds; `sha256` (TEXT, the
64 hex digits) for state_hash.

DEVIATIONS FROM THE DOOR, each a C form of the same capability (core/schema/functions/cross_vendor.json says so):
- Python reads ANY buffer's bytes as float32 (`cast('B').cast('f')`); C takes float32 arrays (the same bytes, typed),
  so another dtype is refused by the schema in words that name the form, before this entry.
- Python's `gradients` is a list / tuple / range; C's is the ARRAY LIST (the key repeated once per item, in order).
- state_hash: Python requires a dict whose other values are JSON (cv_state); a C named list carries arrays only, so
  names other than the four are ignored as Python ignores their values for the digest.

Cost (AGENTS.md "Care"): per call the shard address table (one Int64 per shard), one output buffer of n float32 words
(the door allocates its `array('f')` once too) and ONE fold call over every shard (the door's one call, lane
vdf-linalg); state_hash streams the four buffers through one SHA-256, no copy. Nothing per element here: the elements
are the fold body's parallel tasks / device threads.
SECOND BINARY: compiled into the C library only (the function rows of core/function_rows_p1c.mojo); no state.
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.hotpath_impl_rows import ordered_fold_f32
from core.hotpath_device_run import ordered_fold_f32_device_run
from core.sha256 import Sha256
from core.result_store import ResultArray
from core.fn_entry_kit import FN_F32, FN_SHAPE_WORDS, fn_item_bytes, field_bytes, field_vector, field_text, fields_mint
from core.member_state_table import member_state_find
from core.member_families import MEMBER_FAMILY_CROSS_VENDOR
from core.cross_vendor_member import cross_vendor_slot
from core.cross_vendor_trainer_member import CROSS_KIND_TRAINER, cross_trainer, cross_trainer_open
from core.parallel_byte_native_run import parallel_session_export

comptime CV_FN_ABI = "mojolearn.cross_vendor.functions.v1"
comptime CV_FN_ORDERED_FOLD = 0
comptime CV_FN_FOLD_PAIR = 1
comptime CV_FN_STATE_HASH = 2
comptime CV_FN_TRAINER_STATE_HASH = 3
comptime CV_FN_OPERATION_COUNT = 4
comptime CV_FN_ADDRESSES = 4
comptime CV_FN_INTS = 20
comptime CV_FN_FLOATS = 0
#: The operation list a later tool reads to generate adapters (code, public name, the float words' parameters).
comptime CV_FN_OPERATIONS = "0 cross_vendor.ordered_fold -; 1 cross_vendor.fold_pair -; 2 cross_vendor.state_hash -; 3 cross_vendor.trainer_state_hash -"
#: the door's refusal of anything but a ParallelByteLanguageModelTrainer (bindings/cross_vendor_native_door.mojo:873;
#: its unprefixed door error is a ValueError)
comptime _TRAINER_TEXT = "ValueError: cross_vendor: trainer must be an exact ParallelByteLanguageModelTrainer; Python trainer protocols are not accepted"

# address slots
comptime _A_LIST = 0
comptime _A_FIRST = 1
comptime _A_SECOND = 2
comptime _A_STATE = 3
# int slots
comptime _Q_FIRST_RANK = 0
comptime _Q_SECOND_RANK = 9
comptime _Q_FIRST_DTYPE = 18
comptime _Q_SECOND_DTYPE = 19
# an ARRAY LIST item's words (core/function_call.mojo THE ARRAY LISTs' tables)
comptime _ITEM_WORDS = 4         # unnamed any_rank: address, cols, dtype, shape block
comptime _NAMED_ITEM_WORDS = 6   # named any_rank: address, cols, dtype, name address, name bytes, shape block

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _block_count(block: Int) raises -> Int:
    """The element count of a 9-word shape block (rank, then the extents)."""
    if block == 0:
        raise Error("RuntimeError: cross_vendor function entry: an item lends no shape block")
    var w = _I64P(unsafe_from_address=block)
    var rank = Int(w[0])
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: cross_vendor function entry: an item of rank " + String(rank))
    var n = 1
    for k in range(rank):  # small-loop(the item's axes: at most 8)
        n *= Int(w[1 + k])
    return n


def _words_count(q: _IntP, rank_slot: Int) raises -> Int:
    """The element count of an array given by its rank_pack / extents_pack words."""
    var rank = q[rank_slot]
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: cross_vendor function entry: an array of rank " + String(rank))
    var n = 1
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        n *= q[rank_slot + 1 + k]
    return n


def _require_f32(dtype: Int) raises:
    # the schema refuses every other dtype in its words first; this is the entry's own guard
    if dtype != FN_F32:
        raise Error("ValueError: ordered_fold: gradients must be contiguous float32")


def cross_vendor_fold_run(total: Int, table: Int, shards: Int, n: Int) raises:
    """The ordered fold of `shards` buffers (an Int64 address table) into `total` (n float32 words, already the
    prefix): this library's column's body (module note). Once per call."""
    if shards <= 0 or n <= 0:
        return
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _ = ordered_fold_f32(total, table, shards, n)
    else:
        _ = ordered_fold_f32_device_run(total, table, shards, n)


def _fold(a: _IntP, q: _IntP, pair: Bool) raises -> Int:
    """ordered_fold / fold_pair (the door's `cross_vendor_fold`, its order and words)."""
    var first_address = a[_A_FIRST]
    var first_count = 0
    var shards = List[Int64]()
    var first = 0  # the list item the fold starts after
    if pair:
        if first_address == 0 or a[_A_SECOND] == 0:
            raise Error("RuntimeError: cross_vendor function entry: fold_pair lends no total or shard")
        _require_f32(q[_Q_FIRST_DTYPE])
        _require_f32(q[_Q_SECOND_DTYPE])
        first_count = _words_count(q, _Q_FIRST_RANK)
        if _words_count(q, _Q_SECOND_RANK) != first_count:
            raise Error("ValueError: ordered_fold: gradients differ in length")
        shards.append(Int64(a[_A_SECOND]))
    else:
        var table = a[_A_LIST]
        var items = Int(_I64P(unsafe_from_address=table)[0]) if table != 0 else 0
        var w = _I64P(unsafe_from_address=table)
        if first_address == 0:
            if items == 0:
                raise Error("ValueError: ordered_fold needs at least one gradient")
            first_address = Int(w[1])
            _require_f32(Int(w[1 + 2]))
            first_count = _block_count(Int(w[1 + 3]))
            first = 1
        else:
            _require_f32(q[_Q_FIRST_DTYPE])
            first_count = _words_count(q, _Q_FIRST_RANK)
        shards = List[Int64](capacity=max(items - first, 1))
        for k in range(first, items):  # driver-loop: over logical shard gradient buffers in immutable order
            var at = 1 + k * _ITEM_WORDS
            _require_f32(Int(w[at + 2]))
            if _block_count(Int(w[at + 3])) != first_count:
                raise Error("ValueError: ordered_fold: gradients differ in length")
            shards.append(w[at])
    # dst: a copy of the prefix (or of the first gradient), the door's `array('f').frombytes`
    var data = field_bytes(first_count, FN_F32)
    var total = Int(data.unsafe_ptr())
    if first_count > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=total), src=_U8P(unsafe_from_address=first_address),
                      count=first_count * 4)
    cross_vendor_fold_run(total, Int(shards.unsafe_ptr()), len(shards), first_count)
    _ = len(shards)  # the address table outlives the fold above
    var fields = List[ResultArray]()
    fields.append(field_vector("total", FN_F32, first_count, data^))
    return fields_mint(fields^)


def cross_vendor_state_digest(addresses: List[Int], bytes: List[Int]) -> String:
    """SHA-256 over the four state buffers' raw bytes in order (the door's `cross_vendor_state_hash`). Serial by
    nature: one digest chain over those bytes in that order."""
    var hasher = Sha256()
    for k in range(len(addresses)):  # small-loop(four state keys): one digest update per named state field
        hasher.update(addresses[k], bytes[k])
    return hasher.hexdigest()


def _state_hash(a: _IntP) raises -> Int:
    """state_hash(state): parameters, m, v, flags, in that order; a missing one is Python's KeyError of `state[key]`."""
    var table = a[_A_STATE]
    var items = Int(_I64P(unsafe_from_address=table)[0]) if table != 0 else 0
    var w = _I64P(unsafe_from_address=table)
    var names: List[String] = [String("parameters"), String("m"), String("v"), String("flags")]
    var addresses = List[Int](length=4, fill=0)
    var counts = List[Int](length=4, fill=-1)
    for k in range(items):  # small-loop(the state's named arrays)
        var at = 1 + k * _NAMED_ITEM_WORDS
        var name_bytes = Int(w[at + 4])
        var name = String(capacity_bytes=max(name_bytes, 1))
        var src = _U8P(unsafe_from_address=Int(w[at + 3]))
        for b in range(name_bytes):  # small-loop(one name's bytes)
            name += chr(Int(src[b]))
        for j in range(4):  # small-loop(four state keys)
            if names[j] == name:
                addresses[j] = Int(w[at])
                counts[j] = _block_count(Int(w[at + 5])) * fn_item_bytes(Int(w[at + 2]))
    for j in range(4):  # small-loop(four state keys): Python's `state[key]` in the digest's order
        if counts[j] < 0:
            raise Error("KeyError: '" + names[j] + "'")
    var digest = cross_vendor_state_digest(addresses, counts)
    var fields = List[ResultArray]()
    var values: List[String] = [digest]
    fields.append(field_text("sha256", values))
    return fields_mint(fields^)


def _trainer_state_hash(q: _IntP) raises -> Int:
    """trainer_state_hash(trainer): the door's `trainer_hash` (module note). The trainer's C handle is resolved once
    (the C state table, then the family's store); replica 0 is exported into the cell's kept export buffers (the ones
    export_raw without `into` writes; sized once per trainer) after the session is opened, then the four buffers'
    raw bytes go through `cross_vendor_state_digest` in the digest's order. Once per call; nothing per element."""
    var handle = q[0]
    if handle <= 0:
        raise Error(_TRAINER_TEXT)
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_CROSS_VENDOR:
        raise Error(_TRAINER_TEXT)
    var slot = cross_vendor_slot(entry[].state, False)
    if slot[].kind != CROSS_KIND_TRAINER:
        raise Error(_TRAINER_TEXT)
    var c = cross_trainer(slot[].cell)
    var n = c[].session.n_total
    var nt = c[].session.n_tensors
    if len(c[].export_p) != n:
        c[].export_p = List[Float32](length=n, fill=0.0)
    if len(c[].export_m) != n:
        c[].export_m = List[Float32](length=n, fill=0.0)
    if len(c[].export_v) != n:
        c[].export_v = List[Float32](length=n, fill=0.0)
    if len(c[].export_flags) != nt:
        c[].export_flags = List[Int32](length=nt, fill=0)
    var targets: List[Int] = [Int(c[].export_p.unsafe_ptr()), Int(c[].export_m.unsafe_ptr()),
                              Int(c[].export_v.unsafe_ptr()), Int(c[].export_flags.unsafe_ptr())]
    cross_trainer_open(c)
    parallel_session_export(c[].session, 0, False, targets)
    var bytes: List[Int] = [n * 4, n * 4, n * 4, nt * 4]
    var digest = cross_vendor_state_digest(targets, bytes)
    var fields = List[ResultArray]()
    var values: List[String] = [digest]
    fields.append(field_text("sha256", values))
    return fields_mint(fields^)


def cross_vendor_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                             result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The cross-vendor functions (module note); answers the minted RESULT in the result word."""
    try:
        if na != CV_FN_ADDRESSES or np != CV_FN_INTS or nf != CV_FN_FLOATS or aa == 0 or pp == 0 or result == 0:
            raise Error("RuntimeError: cross_vendor function entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var minted = 0
        if operation == CV_FN_ORDERED_FOLD:
            minted = _fold(a, q, False)
        elif operation == CV_FN_FOLD_PAIR:
            minted = _fold(a, q, True)
        elif operation == CV_FN_STATE_HASH:
            minted = _state_hash(a)
        elif operation == CV_FN_TRAINER_STATE_HASH:
            minted = _trainer_state_hash(q)
        else:
            raise Error("RuntimeError: unknown cross_vendor function " + String(operation))
        _IntP(unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
