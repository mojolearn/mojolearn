# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CROSS-VENDOR FUNCTIONS THROUGH C (lane P1c, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row P1c, section
4): `cross_vendor.ordered_fold` and `cross_vendor.state_hash` of
bindings/mojolearn/cross_vendor.py as ONE typed function entry (`mojolearn.cross_vendor.functions.v1`), Python-free.

ONE BODY. The fold is the door's (bindings/cross_vendor_native_door.mojo `cross_vendor_fold` :158-231): dst = a copy
of `prefix` (or of the first gradient), then every remaining gradient folded into it in logical order, each element
independently, with the per-element recurrence `ordered_fold_step` (ftz(ftz(acc) + ftz(value)), one float32 rounding,
a NaN stored as the canonical word). On the CPU column that is core/hotpath_impl_rows.mojo `ordered_fold_f32` (the
elements in tasks over the host's cores); on a GPU column core/hotpath_device_run.mojo `ordered_fold_f32_device_run`,
the body of the GPU base image's `PB_ORDERED_FOLD_F32` the door reaches for device None / 'gpu' (element-parallel, the
shard order fixed per element, dst resident). Same bits on every column. (fold_pair, the door's
`pair`, was this fold of [total, shard]: deleted by lane w520-d1.) `state_hash(state)` is the door's
`cross_vendor_state_hash` :234-251: SHA-256 over the raw bytes of state['parameters'], ['m'], ['v'] and ['flags'], in
that order.

`state_hash(trainer=...)` (was trainer_state_hash, lane old-python-core r2 F2, folded in by lane w520-d1) is the door's
`trainer_hash` (bindings/cross_vendor_native_door.mojo :423-424 over `_cross_vendor_trainer` :868-879): replica 0's
raw state export (export_raw(rank=0): the session opened, no admission pass) hashed by the same `state_hash` body.

`parallel_training.ordered_sum_gradients(parts, *, device)` (lane old-python-core r2 F2; bindings/mojolearn/
parallel_training.py:209) is the door's `neural_ordered_sum_on` (bindings/parallel_mlp_native_door.mojo :176-268) in
its order and words: the ordered left fold of the same per-element step (`ordered_fold_step`). CPU column: every shard
copied ONCE into one [shards, count] float32 block, then training/ordered_gradient_sum_host.mojo
`ordered_gradient_sum_cpu` (its finite scans and fold). GPU column: training/ordered_sum_device.mojo, the same scans and
the folds' one kernel over the words on the device, no block on the host; the same recurrence, so the same bits on every
column. It lives in this table because it is the same
fold body as ordered_fold (one entry, no second row).

THE OPERATIONS (the operation word): CV_FN_ORDERED_FOLD 0, CV_FN_STATE_HASH 2 (int 0:
the trainer's C state handle, 0 for a state), CV_FN_ORDERED_SUM 4 (address 0: `parts`, an ARRAY
LIST of every shard's tensors, shard after shard; address 1: `shard_tensors`' float64 elements (0: one tensor per
shard), int 0 their count).
THE REQUEST (all words borrowed until return; core/function_call.mojo lends them):
  addresses (CV_FN_ADDRESSES 4):
    0 ordered_fold's `gradients`: an ARRAY LIST table (core/function_call.mojo, unnamed any_rank items: per item
      [address, cols, MEMBER dtype, the address of its 9-word shape block]; word 0 the item count; 0: not given)
    1 ordered_fold's `prefix` (0: not given)
    2 unused (was fold_pair's `shard`)
    3 state_hash's `state`: a NAMED ARRAY LIST table (per item [address, cols, MEMBER dtype, name address, name bytes,
      shape block address]; the names are the rest of the key "state.<name>")
  ints (CV_FN_INTS 20): 0 the rank of address 1 (ordered_fold) or state_hash's trainer handle, 1..8 the extents of
    address 1 (rank_pack 0, extents_pack 1); 9..17 and 19 unused (were fold_pair's shard); 18 the MEMBER dtype of
    address 1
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
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_LM_BYTE
# lane w540-p4 (NO_DUPLICATES P4): state_hash(trainer=) takes a LanguageModelTrainer made with devices; its training
# cell is asked of the LmByte member through its seam (was the retired multi-device byte LM trainer class state of family 77)
from training.seam_byte_lm_state import byte_lm_parallel_cell
from training.cross_vendor_trainer_member import cross_trainer, cross_trainer_open
from parallel.parallel_byte_native_run import parallel_session_export
from training.cross_vendor_trainer_member import _classed
from training.ordered_gradient_sum_host import ordered_gradient_sum_cpu
from training.ordered_sum_device import ordered_fold_lent, ordered_sum_device  # lane w923
from core.device_write import DEVICE_ARRAY_BIT
from core.lent_call import LentCall
from parallel.parallel_mlp_native_run import mlp_registry_extent, mlp_shards_admit, mlp_fold_admit, mlp_tensor_count_admit

comptime CV_FN_ABI = "mojolearn.cross_vendor.functions.v1"
comptime CV_FN_ORDERED_FOLD = 0
# (1 fold_pair and 3 trainer_state_hash were deleted by lane w520-d1, plan NO_DUPLICATES T8 / T9)
# TOMBSTONE: W520_D1_WAVE1_SECOND_PATHS (removed API) deleted 2026-12-20 by lane w520-d1; code recoverable at
# 064887f131: cross_vendor.fold_pair, op 1, and cross_vendor.trainer_state_hash, op 3.
# Restore: ~/mojolearn-evidence/experiments-removed/W520_D1_WAVE1_SECOND_PATHS.patch (docs/TOMBSTONES.md).
comptime CV_FN_STATE_HASH = 2
comptime CV_FN_ORDERED_SUM = 4
comptime CV_FN_OPERATION_COUNT = 5
comptime CV_FN_ADDRESSES = 4
comptime CV_FN_INTS = 20
comptime CV_FN_FLOATS = 0
#: The operation list a later tool reads to generate adapters (code, public name, the float words' parameters).
comptime CV_FN_OPERATIONS = "0 cross_vendor.ordered_fold -; 2 cross_vendor.state_hash -; 4 parallel_training.ordered_sum_gradients -"
#: the door's refusal of anything but the multi-device trainer (bindings/cross_vendor_native_door.mojo:873; its
#: unprefixed door error is a ValueError); lane w540-p4: that trainer is LanguageModelTrainer(devices=), the same words
#: as training/byte_lm_member.mojo `byte_lm_parallel_cell_of`
comptime _TRAINER_TEXT = "ValueError: cross_vendor: trainer must be a LanguageModelTrainer made with devices; Python trainer protocols are not accepted"

# address slots
comptime _A_LIST = 0
comptime _A_FIRST = 1
comptime _A_STATE = 3
# int slots
comptime _Q_FIRST_RANK = 0
comptime _Q_TRAINER = 0       # state_hash's trainer handle (its int 0; 0: not given)
comptime _Q_FIRST_DTYPE = 18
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
    var rank = Int(w[unsafe_offset=0])
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: cross_vendor function entry: an item of rank " + String(rank))
    var n = 1
    for k in range(rank):  # small-loop(the item's axes: at most 8)
        n *= Int(w[unsafe_offset=1 + k])
    return n


def _words_count(q: _IntP, rank_slot: Int) raises -> Int:
    """The element count of an array given by its rank_pack / extents_pack words."""
    var rank = q[unsafe_offset=rank_slot]
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: cross_vendor function entry: an array of rank " + String(rank))
    var n = 1
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        n *= q[unsafe_offset=rank_slot + 1 + k]
    return n


def _require_f32(dtype: Int) raises:
    # the schema refuses every other dtype in its words first; this is the entry's own guard
    if dtype & ~DEVICE_ARRAY_BIT != FN_F32:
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


def _fold(a: _IntP, q: _IntP) raises -> Int:
    """ordered_fold (the door's `cross_vendor_fold`, its order and words). (fold_pair, the door's `pair`, was this fold
    of [total, shard]; lane w520-d1 deleted it, plan NO_DUPLICATES T8.)"""
    var lent = LentCall()
    var first_address = a[unsafe_offset=_A_FIRST]
    var first_count = 0
    var first = 0  # the list item the fold starts after
    var table = a[unsafe_offset=_A_LIST]
    var items = Int(_I64P(unsafe_from_address=table)[unsafe_offset=0]) if table != 0 else 0
    var w = _I64P(unsafe_from_address=table)
    if first_address == 0:
        if items == 0:
            raise Error("ValueError: ordered_fold needs at least one gradient")
        first_address = Int(w[unsafe_offset=1])
        _require_f32(Int(w[unsafe_offset=1 + 2]))
        first_count = _block_count(Int(w[unsafe_offset=1 + 3]))
        first_address = lent.lend(first_address, first_count, Int(w[unsafe_offset=1 + 2]))
        first = 1
    else:
        _require_f32(q[unsafe_offset=_Q_FIRST_DTYPE])
        first_count = _words_count(q, _Q_FIRST_RANK)
        first_address = lent.lend(first_address, first_count, q[unsafe_offset=_Q_FIRST_DTYPE])
    var shards = List[Int64](capacity=max(items - first, 1))
    for k in range(first, items):  # driver-loop: over logical shard gradient buffers in immutable order
        var at = 1 + k * _ITEM_WORDS
        _require_f32(Int(w[unsafe_offset=at + 2]))
        if _block_count(Int(w[unsafe_offset=at + 3])) != first_count:
            raise Error("ValueError: ordered_fold: gradients differ in length")
        shards.append(Int64(lent.lend(Int(w[unsafe_offset=at]), first_count, Int(w[unsafe_offset=at + 2]))))
    if lent.made.there and first_count > 0:
        # (lane w923) a gradient or the prefix was lent on the device: folded there, and the total stays there
        var kept = List[ResultArray]()
        var there = lent.field(kept, "total", FN_F32, [first_count], False)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            ordered_fold_lent(there, first_address, Int(shards.unsafe_ptr()), len(shards), first_count)
        _ = len(shards)  # the address table outlives the fold above
        lent.end(kept)
        lent.keep()
        return fields_mint(kept^)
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
    var table = a[unsafe_offset=_A_STATE]
    var items = Int(_I64P(unsafe_from_address=table)[unsafe_offset=0]) if table != 0 else 0
    var w = _I64P(unsafe_from_address=table)
    var names: List[String] = [String("parameters"), String("m"), String("v"), String("flags")]
    var addresses = List[Int](length=4, fill=0)
    var counts = List[Int](length=4, fill=-1)
    for k in range(items):  # small-loop(the state's named arrays)
        var at = 1 + k * _NAMED_ITEM_WORDS
        var name_bytes = Int(w[unsafe_offset=at + 4])
        var name = String(capacity_bytes=max(name_bytes, 1))
        var src = _U8P(unsafe_from_address=Int(w[unsafe_offset=at + 3]))
        for b in range(name_bytes):  # small-loop(one name's bytes)
            name += chr(Int(src[unsafe_offset=b]))
        for j in range(4):  # small-loop(four state keys)
            if names[j] == name:
                addresses[j] = Int(w[unsafe_offset=at])
                counts[j] = _block_count(Int(w[unsafe_offset=at + 5])) * fn_item_bytes(Int(w[unsafe_offset=at + 2]))
    for j in range(4):  # small-loop(four state keys): Python's `state[key]` in the digest's order
        if counts[j] < 0:
            raise Error("KeyError: '" + names[j] + "'")
    var digest = cross_vendor_state_digest(addresses, counts)
    var fields = List[ResultArray]()
    var values: List[String] = [digest]
    fields.append(field_text("sha256", values))
    return fields_mint(fields^)


def _trainer_state_hash(q: _IntP) raises -> Int:
    """state_hash(trainer=...): the door's `trainer_hash` (module note). The trainer's C handle is resolved once
    (the C state table, then the family's store); replica 0 is exported into the cell's kept export buffers (the ones
    export_raw without `into` writes; sized once per trainer) after the session is opened, then the four buffers'
    raw bytes go through `cross_vendor_state_digest` in the digest's order. Once per call; nothing per element."""
    var handle = q[unsafe_offset=0]
    if handle <= 0:
        raise Error(_TRAINER_TEXT)
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_LM_BYTE:
        raise Error(_TRAINER_TEXT)
    var c = cross_trainer(byte_lm_parallel_cell(entry[].state))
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


def _state_hash_call(a: _IntP, q: _IntP) raises -> Int:
    """state_hash(state=None, *, trainer=None) (lane w520-d1, plan NO_DUPLICATES T9: trainer_state_hash's trainer
    form folded in): a state dict (address 3) or a trainer handle (int 0), exactly one. Once per call: two word
    reads, then the one body of that form (both hash through `cross_vendor_state_digest`)."""
    var table = a[unsafe_offset=_A_STATE]
    var state_given = False
    if table != 0:
        state_given = Int(_I64P(unsafe_from_address=table)[unsafe_offset=0]) > 0
    if q[unsafe_offset=_Q_TRAINER] != 0:
        if state_given:
            raise Error("TypeError: state_hash() takes a state or a trainer, not both")
        return _trainer_state_hash(q)
    if not state_given:
        raise Error("TypeError: state_hash() missing 1 required positional argument: 'state'")
    return _state_hash(a)


comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32_TEXT = "TypeError: parallel input requires exact float32 or int32 buffer dtype"


def _block_axes(block: Int) raises -> List[Int]:
    """The extents of a 9-word shape block (rank, then the extents)."""
    if block == 0:
        raise Error("RuntimeError: cross_vendor function entry: an item lends no shape block")
    var w = _I64P(unsafe_from_address=block)
    var rank = Int(w[unsafe_offset=0])
    if rank < 0 or rank > FN_SHAPE_WORDS - 1:
        raise Error("RuntimeError: cross_vendor function entry: an item of rank " + String(rank))
    var axes = List[Int](capacity=max(rank, 1))
    for k in range(rank):  # small-loop(the item's axes: at most 8)
        axes.append(Int(w[unsafe_offset=1 + k]))
    return axes^


def _shaped_field(name: String, axes: List[Int], var data: List[UInt8]) -> ResultArray:
    """A float32 field of the first shard's tensor shape (rank 0 .. 8)."""
    var rank = len(axes)
    if rank == 0:
        return ResultArray(name.copy(), FN_F32, 0, 1, 0, data^)
    if rank == 1:
        return ResultArray(name.copy(), FN_F32, 1, axes[0], 0, data^)
    var cols = 1
    for k in range(1, rank):  # small-loop(the tensor's axes: at most 8)
        cols *= axes[k]
    var field = ResultArray(name.copy(), FN_F32, rank, axes[0], cols, data^)
    if rank > 2:
        field.shape = axes.copy()
    return field^


def _ordered_sum_device(items: List[Int], counts: List[Int], dims: List[List[Int]], shards: Int, count: Int,
                        mut lent: LentCall) raises -> Int:
    """The GPU column's sum and its RESULT (training/ordered_sum_device.mojo): every tensor uploaded from where the caller
    has it, or read where it was lent; the totals host fields, or device fields for a call that was lent a tensor."""
    var fields = List[ResultArray]()
    var outs = List[Int](capacity=len(counts))
    for j in range(len(counts)):  # driver-loop: over the owned output tensors
        outs.append(lent.field(fields, "total_" + String(j), FN_F32, dims[j], False))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        ordered_sum_device(items, counts, shards, count, outs)
    lent.end(fields)
    lent.keep()
    return fields_mint(fields^)


def _ordered_sum(a: _IntP, q: _IntP) raises -> Int:
    """ordered_sum_gradients(parts, *, device): the door's `neural_ordered_sum_on` order and words (module note).
    Once per call. CPU column: one copy of every shard into the block, one fold, one copy of the total out per tensor. GPU
    column (lane w923): `_ordered_sum_device`; no block, scan or fold on the host."""
    var lent = LentCall()
    var words = List[Int]()
    var table = a[unsafe_offset=_A_LIST]
    var items = Int(_I64P(unsafe_from_address=table)[unsafe_offset=0]) if table != 0 else 0
    var w = _I64P(unsafe_from_address=table)
    # the shards' tensor counts: `shard_tensors` (the C form of Python's nesting), else one tensor per shard
    var sizes = List[Int]()
    if a[unsafe_offset=_A_FIRST] != 0:
        var given = _F64P(unsafe_from_address=a[unsafe_offset=_A_FIRST])
        var listed = 0
        for k in range(q[unsafe_offset=0]):  # small-loop(one tensor count per logical shard)
            var v = given[unsafe_offset=k]
            if v != v or v != Float64(Int(v)):
                raise Error("TypeError: shard_tensors must be a list of integers")
            if Int(v) < 0:
                raise Error("ValueError: shard_tensors must be >= 0")
            sizes.append(Int(v))
            listed += Int(v)
        if listed != items:
            raise Error("ValueError: mojolearn core C API: ordered_sum_gradients(): shard_tensors must add up to the "
                        + "number of arrays in parts (" + String(items) + "), got " + String(listed))
    else:
        for _ in range(items):  # small-loop(one tensor per shard)
            sizes.append(1)
    var shards = len(sizes)
    mlp_shards_admit(shards)
    var tensors = sizes[0]
    var dims = List[List[Int]](capacity=max(tensors, 1))
    var counts = List[Int](capacity=max(tensors, 1))
    var count = 0
    for j in range(tensors):  # driver-loop: over the caller's gradient tensor registry
        var at = 1 + j * _ITEM_WORDS
        if Int(w[unsafe_offset=at + 2]) & ~DEVICE_ARRAY_BIT != FN_F32:
            raise Error(_F32_TEXT)
        var axes = _block_axes(Int(w[unsafe_offset=at + 3]))
        var n = mlp_registry_extent(axes, count)
        count += n
        counts.append(n)
        dims.append(axes^)
    var fields = List[ResultArray]()
    if shards == 1:
        # one shard: its tensors' copies (the door returns them unfolded)
        for j in range(tensors):  # driver-loop: over the caller's gradient tensors (one bit test each)
            var at = 1 + j * _ITEM_WORDS
            words.append(lent.lend(Int(w[unsafe_offset=at]), counts[j], Int(w[unsafe_offset=at + 2])))
        if lent.made.there:
            return _ordered_sum_device(words, counts, dims, 1, count, lent)
        for j in range(tensors):  # driver-loop: over the owned output tensors
            var data = field_bytes(counts[j], FN_F32)
            if counts[j] > 0:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr())),
                              src=_U8P(unsafe_from_address=Int(w[unsafe_offset=1 + j * _ITEM_WORDS])), count=counts[j] * 4)
            fields.append(_shaped_field("total_" + String(j), dims[j], data^))
        return fields_mint(fields^)
    mlp_fold_admit(tensors, count)
    # CPU column: every shard copied ONCE into one [shards, count] block (slot k = shard k), as the door's
    var stack = List[Float32](length=shards * count if MEMBER_ROUTE_COLUMN_HOST else 1, fill=0.0)
    var base = Int(stack.unsafe_ptr())
    var item = 0
    for shard in range(shards):  # driver-loop: over logical gradient shards (one copy each)
        if shard > 0:
            mlp_tensor_count_admit(sizes[shard], tensors)
        var offset = 0
        for j in range(tensors):  # driver-loop: over this shard's gradient tensors
            var at = 1 + item * _ITEM_WORDS
            if shard > 0:
                if Int(w[unsafe_offset=at + 2]) & ~DEVICE_ARRAY_BIT != FN_F32:
                    raise Error(_F32_TEXT)
                var axes = _block_axes(Int(w[unsafe_offset=at + 3]))
                if len(axes) != len(dims[j]):
                    raise Error("parallel input has wrong rank")
                for k in range(len(axes)):  # small-loop(the tensor's axes: at most 8)
                    if axes[k] != dims[j][k]:
                        raise Error("parallel input has wrong shape")
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=base + 4 * (shard * count + offset)),
                              src=_U8P(unsafe_from_address=Int(w[unsafe_offset=at])), count=counts[j] * 4)
            else:
                words.append(lent.lend(Int(w[unsafe_offset=at]), counts[j], Int(w[unsafe_offset=at + 2])))
            offset += counts[j]
            item += 1
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        return _ordered_sum_device(words, counts, dims, shards, count, lent)
    var last = ordered_gradient_sum_cpu(base, count, shards)
    var source = base + 4 * last * count
    var read_at = 0
    for j in range(tensors):  # driver-loop: over the owned folded output tensors
        var data = field_bytes(counts[j], FN_F32)
        if counts[j] > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr())),
                          src=_U8P(unsafe_from_address=source + 4 * read_at), count=counts[j] * 4)
        fields.append(_shaped_field("total_" + String(j), dims[j], data^))
        read_at += counts[j]
    _ = len(stack)  # the block is read by the fold and the copies above: keep it alive through them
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
            minted = _fold(a, q)
        elif operation == CV_FN_STATE_HASH:
            minted = _state_hash_call(a, q)
        elif operation == CV_FN_ORDERED_SUM:
            try:
                minted = _ordered_sum(a, q)
            except problem:
                # the door's words without a class word are ValueError (bindings/py_error_raise.mojo)
                raise _classed(problem)
        else:
            raise Error("RuntimeError: unknown cross_vendor function " + String(operation))
        _IntP(unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
