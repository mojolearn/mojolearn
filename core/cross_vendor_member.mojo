# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CROSS_VENDOR FAMILY (77) AS A MEMBER (lane P1c, pass 3 wave 2, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md
5.4, 7.1 row P1c and Q5's recommendation, taken: the coordination is product logic, so it lives in core). The classes
of bindings/mojolearn/cross_vendor.py as states of the C library made by name (core/schema/cross_vendor.json), with no
Python object and no table a Python image publishes:

  kind 0 BatchFeed           int32[steps, logical_shards, batch, length + 1] kept by the state (a copy made once at
                             construction, as the door keeps its admitted Array); __call__(step, shard) one batch
  kind 1 LearningRateTable   positive float32 rates by absolute step; __call__(step) one rate
  kind 2 Coordinator         accepts `workers` connections and drives `steps` lockstep steps: run() returns one row per
                             step (the same frames, folds, digests and refusals as the door: the protocol is
                             core/cross_vendor_native_run.mojo's, the sockets core/cross_vendor_socket_run.mojo's)
Worker and ParallelByteLanguageModelTrainer are kinds 3 and 4 (core/cross_vendor_trainer_member.mojo, where served).

ONE BODY. Every check, frame and fold is the door's RUN: the feed's address rule `cross_feed_address`, the rate rule
`cross_rate`, the coordinator's `cross_coordinator_admit` / `cross_coordinator_step_with` / `cross_coordinator_done` /
`cross_coordinator_refuse` (the door's own functions; this file replaces only its Python UNPACK / PACK: the hello
read from the frame instead of a dict, the rows written as RESULT blocks instead of dicts). The gathered fold is the
base entry compiled into this library for its column (core/parallel_base_entry_host.mojo `parallel_base_host_v1`
on the CPU column, core/parallel_base_entry_device.mojo `parallel_base_device_v1` on a GPU column: the entries the
Python image publishes for the door), so a C coordinator and a Python one fold the same bits.

NEW WORDS (core/schema/cross_vendor.json "source" gives the same table):
  BatchFeed            [0] 0, [1] start_step. Its data is the constructor's `batches`, given to fit (construct_input)
                       as the method's ARRAY BLOCK (docs/plans/C_LIBRARY_NN_SURFACE.md 6.2 D2): the MemberCall words
                       `arrays` / `array_count` / `array_ranks` / `array_shapes` / `array_dtypes`, the C caller's
                       words in the declared order (lane wire-core: ONE form, lane NN1's; docs/plans/
                       WIRE_WAVE1_CONTRACT.md A2).
  LearningRateTable    [0] 1, [1] start_step, [2] the rate count, then the rates (float64 words, each admitted as the
                       door's float32)
  Coordinator          [0] 2, [1] port, [2] workers, [3] logical_shards, [4] steps, [5] timeout, [6] accept_timeout,
                       [7] max_gradient_bytes, [8] chained, [9] host's byte count, [10] log_path's byte count (-1
                       None); then the host's bytes and the log path's (core/cross_vendor_schema.mojo
                       `cross_vendor_text_hook`)
METHODS (op TRANSFORM, flags = query + 1, X-less, keywords in the option words, outputs a RESULT read from blocks):
  BatchFeed.__call__ (query 0): [0] step, [1] shard -> batch (FAMILY, int32 batch x (length + 1))
  LearningRateTable.__call__ (query 0): [0] step -> rate (FAMILY+1, float64 1 x 1: the float32 rate, Python's float)
  Coordinator.run (query 0) -> the run's rows: step (FAMILY+2, int64 n), losses (FAMILY+3, float64 n x K), state
      (FAMILY+4, TEXT n), total_sha256 (FAMILY+5, TEXT n), protocol (FAMILY+6, TEXT n), workers (FAMILY+7, TEXT W:
      the names in the steps' order), worker_states (FAMILY+8, TEXT n x W, row-major), vendors (FAMILY+9, TEXT W),
      timing_keys (FAMILY+10, TEXT T), timing (FAMILY+11, float64 n x T, rounded to 3 decimals as the door does)
  Coordinator.drain_events (query 1) -> the rows committed since the last drain, as the same ten outputs at FAMILY+12
      .. FAMILY+21 (Python's list of row dicts; drained once: the next drain starts empty)
MEMBER_BLOCK_SCALARS (Coordinator): [bound_port, workers, logical_shards, steps] (float64; bound_port -1 before run).

THE ROW DICTS. Python's row is {"step", "losses", "state", "workers": {name: state}, "vendors": {name: vendor},
"total_sha256", "protocol", "timing": {key: seconds}}; the C RESULT gives the same values as parallel arrays (a name's
state is worker_states[row, k] for workers[k]). log_path appends each row as the door's one JSON line (keys sorted, no
spaces, ASCII), so the log file is the same bytes but for the timing values.

SECOND BINARY: compiled into the C library only (the route rows of core/member_route_rows_p1c.mojo). Its state store is
a process slot by name, `MojolearnCrossVendorMemberStoreV1`: a second C library in the process has its own store and
handles (a handle of the other library is refused by the generation check of its own store). The core RUN functions
it calls keep no state of their own; the base fold entry it calls keeps the device context slot of the GPU column
(core/parallel_base_entry_device.mojo CORE_DEVCTX_SLOT, a process slot each library resolves by name).

Cost (AGENTS.md "Care"): NEW copies a feed's int32 block once (the door keeps its Array once); a call is one store
lookup under the store's lock, the option words read once, one output copy of the batch (the door copies it into a
new Array too). A coordinator step is the door's step: the row's blocks are appended once per step (the door builds
its row dict once per step), nothing per element; the sockets are opened once per run. The member entry holds no
device-work lock (its route's work word is 0): a run waits on the network for its whole length, as the door's does.
"""
from std.memory import alloc, unsafe_memcpy
from std.ffi import c_int, c_uint, external_call
from std.math import isfinite
from std.sys.info import CompilationTarget
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_I32, MEMBER_F32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans,
    member_unsupported,
)
from core.member_schema_types import SCHEMA_DTYPE_TEXT
from core.member_schema_text import schema_float_repr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.parallel_entry_table import PB_OPERATION_COUNT
from core.parallel_base_entry_host import parallel_base_host_v1
from core.parallel_base_entry_device import parallel_base_device_v1
from core.cluster_member_words import member_words_byte_slots, member_words_take_text
from core.native_json_value import json_escape_into
from core.native_posix_transport_run import posix_close, posix_errno, posix_failure
from core.native_transport_run import transport_receive_into
from core.transport_header import (
    transport_header_find, transport_header_has, transport_header_text, transport_header_words,
    transport_header_int, transport_header_bool,
)
from core.cross_vendor_native_run import (
    CROSS_DEFECT_NONE, CROSS_DEFECT_NAME, CROSS_DEFECT_IDS, CROSS_DEFECT_ID,
    CrossFeed, CrossRates, CrossCoordinatorState, cross_feed_address, cross_rate, cross_coordinator_clear,
    cross_coordinator_admit, cross_coordinator_step_with, cross_coordinator_done,
)
from core.cross_vendor_socket_run import cross_socket_open, cross_socket_accept, cross_socket_port

# ---- kinds (NEW word 0)
comptime CROSS_KIND_FEED = 0
comptime CROSS_KIND_RATES = 1
comptime CROSS_KIND_COORDINATOR = 2

# ---- NEW words
comptime CV_W_KIND = 0
comptime CV_W_START = 1          # BatchFeed / LearningRateTable start_step
comptime CV_W_RATE_COUNT = 2     # LearningRateTable: the count, then the rates
comptime CV_RATE_WORDS = 3
comptime CO_W_PORT = 1
comptime CO_W_WORKERS = 2
comptime CO_W_SHARDS = 3
comptime CO_W_STEPS = 4
comptime CO_W_TIMEOUT = 5
comptime CO_W_ACCEPT_TIMEOUT = 6
comptime CO_W_MAX_BYTES = 7
comptime CO_W_CHAINED = 8
comptime CO_W_HOST_BYTES = 9
comptime CO_W_LOG_BYTES = 10
comptime CO_WORDS = 11

# ---- queries (the C call's flags = query + 1)
comptime CV_Q_CALL = 0
comptime CO_Q_RUN = 0
comptime CO_Q_DRAIN = 1

# ---- the option words of the calls
comptime CV_O_STEP = 0
comptime CV_O_SHARD = 1

# ---- export blocks
comptime CV_BLOCK_BATCH = MEMBER_BLOCK_FAMILY
comptime CV_BLOCK_RATE = MEMBER_BLOCK_FAMILY + 1
comptime CV_BLOCK_RAN = MEMBER_BLOCK_FAMILY + 2      # the run's ten row outputs
comptime CV_BLOCK_DRAINED = MEMBER_BLOCK_FAMILY + 12 # drain_events' ten row outputs
comptime CV_ROW_OUTPUTS = 10
comptime CV_BLOCK_COUNT = 23                         # 22 family blocks and MEMBER_BLOCK_SCALARS (index 22)

comptime _CAPABILITIES = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
#: the coordinator's hello header buffer (the door's transport_receive bound of 1 MiB)
comptime _HELLO_BYTES = 1048576


def cross_vendor_kind_name(kind: Int) -> String:
    if kind == CROSS_KIND_FEED:
        return String("BatchFeed")
    if kind == CROSS_KIND_RATES:
        return String("LearningRateTable")
    if kind == CROSS_KIND_COORDINATOR:
        return String("Coordinator")
    return String("cross_vendor member")


# ---------------------------------------------------------------- the rows of a run (Python's row dicts)


struct CrossRows(Movable):
    """The rows of committed steps as parallel arrays (module note THE ROW DICTS)."""
    var step: List[Int64]
    var losses: List[Float64]
    var shards: Int
    var state: List[UInt8]
    var total_sha256: List[UInt8]
    var protocol: List[UInt8]
    var workers: List[UInt8]
    var worker_states: List[UInt8]
    var vendors: List[UInt8]
    var timing_keys: List[UInt8]
    var timing: List[Float64]
    var timing_count: Int
    var count: Int

    def __init__(out self):
        self.step = List[Int64]()
        self.losses = List[Float64]()
        self.shards = 0
        self.state = List[UInt8]()
        self.total_sha256 = List[UInt8]()
        self.protocol = List[UInt8]()
        self.workers = List[UInt8]()
        self.worker_states = List[UInt8]()
        self.vendors = List[UInt8]()
        self.timing_keys = List[UInt8]()
        self.timing = List[Float64]()
        self.timing_count = 0
        self.count = 0


def _text_append(mut dst: List[UInt8], text: String):
    """One NUL-ended UTF-8 value of a TEXT block."""
    var view = text.as_bytes()
    for b in range(len(view)):  # small-loop(the bytes of one short value: a name or a digest)
        dst.append(view[b])
    dst.append(UInt8(0))


def _round3(x: Float64) -> Float64:
    """Python's round(x, 3) of a timing value (the door's PACK): to the nearest thousandth."""
    var scaled = x * 1000.0
    var whole = Float64(Int(scaled))
    var frac = scaled - whole
    if frac > 0.5 or (frac == 0.5 and Int(whole) % 2 != 0):
        whole += 1.0
    elif frac < -0.5 or (frac == -0.5 and Int(whole) % 2 != 0):
        whole -= 1.0
    return whole / 1000.0


def cross_rows_append(mut rows: CrossRows, c: CrossCoordinatorState, names: List[String], vendors: List[String],
                      step: Int) raises:
    """The row of the step `c` just drove (the door's `_cross_row`), appended once per step; `names` / `vendors` in
    the steps' order (c.order)."""
    if rows.count == 0:
        rows.shards = len(c.row_losses)
        rows.timing_count = len(c.timing_keys)
        for i in range(len(names)):  # small-loop(the group's workers)
            _text_append(rows.workers, names[i])
            _text_append(rows.vendors, vendors[i])
        for i in range(len(c.timing_keys)):  # small-loop(timing marks of one step)
            _text_append(rows.timing_keys, c.timing_keys[i])
    rows.step.append(Int64(step + 1))
    for k in range(len(c.row_losses)):  # driver-loop: over logical shard losses in fixed order
        rows.losses.append(c.row_losses[k])
    _text_append(rows.state, c.row_agreed)
    _text_append(rows.total_sha256, c.row_total_hash)
    _text_append(rows.protocol, String("chained") if c.chained else String("gathered"))
    for i in range(len(c.row_states)):  # driver-loop: over committed worker state witnesses
        _text_append(rows.worker_states, c.row_states[i])
    for i in range(rows.timing_count):  # small-loop(timing marks of one step)
        rows.timing.append(_round3(c.timing_values[i]) if i < len(c.timing_values) else 0.0)
    rows.count += 1


def cross_row_json(c: CrossCoordinatorState, names: List[String], vendors: List[String], step: Int) raises -> List[UInt8]:
    """The door's log line of one row (`cross_vendor_log`: `_transport_json(row)` + newline): keys sorted, no spaces,
    ASCII (json_escape_into), floats in Python's repr."""
    var line = List[UInt8]()
    _put(line, "{\"losses\":[")
    for k in range(len(c.row_losses)):  # driver-loop: over logical shard losses in fixed order
        if k != 0:
            line.append(UInt8(44))
        _put(line, schema_float_repr(c.row_losses[k]))
    _put(line, "],\"protocol\":")
    json_escape_into(line, String("chained") if c.chained else String("gathered"))
    _put(line, ",\"state\":")
    json_escape_into(line, c.row_agreed)
    _put(line, ",\"step\":" + String(step + 1) + ",\"timing\":{")
    var order = _sorted_order(c.timing_keys)
    for i in range(len(order)):  # small-loop(timing marks of one step)
        if i != 0:
            line.append(UInt8(44))
        json_escape_into(line, c.timing_keys[order[i]])
        line.append(UInt8(58))
        _put(line, schema_float_repr(_round3(c.timing_values[order[i]])))
    _put(line, "},\"total_sha256\":")
    json_escape_into(line, c.row_total_hash)
    _put(line, ",\"vendors\":{")
    var by_name = _sorted_order(names)
    for i in range(len(by_name)):  # small-loop(the group's workers)
        if i != 0:
            line.append(UInt8(44))
        json_escape_into(line, names[by_name[i]])
        line.append(UInt8(58))
        json_escape_into(line, vendors[by_name[i]])
    _put(line, "},\"workers\":{")
    for i in range(len(by_name)):  # small-loop(the group's workers)
        if i != 0:
            line.append(UInt8(44))
        json_escape_into(line, names[by_name[i]])
        line.append(UInt8(58))
        json_escape_into(line, c.row_states[by_name[i]])
    _put(line, "}}\n")
    return line^


def _put(mut dst: List[UInt8], text: String):
    var view = text.as_bytes()
    for b in range(len(view)):  # small-loop(the bytes of one short piece of a log line)
        dst.append(view[b])


def _less(a: String, b: String) -> Bool:
    """Code-point order (Python's sorted of str keys)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(the bytes of two short keys)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _sorted_order(keys: List[String]) -> List[Int]:
    """The indexes of `keys` in sorted order (a stable insertion: a handful of keys)."""
    var order = List[Int]()
    for i in range(len(keys)):  # small-loop(a handful of keys)
        order.append(i)
        var j = len(order) - 1
        while j > 0 and _less(keys[order[j]], keys[order[j - 1]]):  # small-loop(keys placed so far)
            var held = order[j - 1]
            order[j - 1] = order[j]
            order[j] = held
            j -= 1
    return order^


def cross_log_append(path: String, line: List[UInt8]) raises:
    """Append one line to the log (the door opens with 'ab', writes, closes: one write per row)."""
    var flags = 0x441  # O_WRONLY | O_CREAT | O_APPEND (Linux)
    comptime if CompilationTarget.is_macos():
        flags = 0x209  # O_WRONLY | O_CREAT | O_APPEND (Darwin)
    var owned = path.copy()
    var fd = Int(external_call["open", c_int, num_fixed_args=2](owned.as_c_string_slice().unsafe_ptr(), c_int(flags),
                                                                 c_uint(438)))
    if fd < 0:
        posix_failure("open " + path, posix_errno())
    var written = external_call["write", Int](c_int(fd), line.unsafe_ptr(), len(line))
    var number = posix_errno()
    posix_close(fd)
    _ = len(line)
    _ = owned^
    if written != len(line):
        if written < 0:
            posix_failure("write " + path, number)
        raise Error("ValueError: cross_vendor: short event log write")


# ---------------------------------------------------------------- the state store


struct CrossSlot(Movable):
    var kind: Int
    var feed: CrossFeed
    var feed_data: List[Int32]
    var rates: CrossRates
    var coordinator: CrossCoordinatorState
    var host: String
    var log_path: String
    var has_log: Bool
    var bound_port: Int
    var ran: CrossRows
    var events: CrossRows
    var drained: CrossRows
    var batch: List[Int32]
    var rate: List[Float64]
    var scalars: List[Float64]

    def __init__(out self, kind: Int):
        self.kind = kind
        self.feed = CrossFeed()
        self.feed_data = List[Int32]()
        self.rates = CrossRates()
        self.coordinator = CrossCoordinatorState()
        self.host = String("")
        self.log_path = String("")
        self.has_log = False
        self.bound_port = -1
        self.ran = CrossRows()
        self.events = CrossRows()
        self.drained = CrossRows()
        self.batch = List[Int32]()
        self.rate = List[Float64](length=1, fill=0.0)
        self.scalars = List[Float64](length=4, fill=0.0)


struct CrossStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var addresses: List[Int]
    var generations: List[Int]
    var free: List[Int]

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.addresses = List[Int]()
        self.generations = List[Int]()
        self.free = List[Int]()


comptime _STORE = SharedSlot[CrossStore, "MojolearnCrossVendorMemberStoreV1", 2]
comptime CrossSlotPtr = MutPointer[CrossSlot, MutUntrackedOrigin]


def _mint(var slot_in: CrossSlot) raises -> Int:
    """A new state's handle; the slot is heap-held, so its address never moves while it lives."""
    var p = alloc[CrossSlot](1)
    p.unsafe_write(slot_in^)
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if len(store[].addresses) >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live CROSS_VENDOR member states")
            store[].addresses.append(0)
            store[].generations.append(0)
            index = len(store[].addresses) - 1
        store[].generations[index] += 1
        store[].addresses[index] = Int(p)
        return store[].generations[index] * _INDEX_SPAN + index + 1
    except error:
        p.unsafe_deinit_pointee()
        p.free()
        raise error^
    finally:
        shared_slot_unlock(lock)


def cross_vendor_slot(handle: Int, release: Bool) raises -> CrossSlotPtr:
    """The slot of a live handle; a released, foreign or made-up handle is refused (never a stale read). With
    `release`, the slot leaves the store and the caller destroys it."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= len(store[].addresses):
            raise Error("NotFittedError: this member state was released or never created")
        var address = store[].addresses[index]
        if address == 0 or store[].generations[index] != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            store[].addresses[index] = 0
            store[].free.append(index)
        return CrossSlotPtr(unsafe_from_address=address)
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------- words


@fieldwise_init
struct _Words(ImplicitlyCopyable, Movable):
    """Float64 words at `address` (NEW words or a call's option words): `count` 0 when none were given."""
    var address: Int
    var count: Int

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[k]

    def int_word(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))


def _options(call: _CallPtr) -> _Words:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Words(0, 0)
    return _Words(call[].params, call[].param_count)


def _missing(method: String, name: String) -> Error:
    """Python's words for a required argument not given."""
    return Error("TypeError: " + method + "() missing 1 required positional argument: '" + name + "'")


struct _Texts:
    """The texts packed after the fixed words by `cross_vendor_text_hook`, read back in the params' order."""
    var address: Int
    var at: Int

    def __init__(out self, w: _Words, fixed: Int):
        self.address = w.address
        self.at = fixed

    def take(mut self, count: Int) raises -> String:
        """The next text of `count` bytes (-1 None, 0 empty: "")."""
        if count <= 0:
            return String("")
        var text = member_words_take_text(self.address, self.at, count)
        self.at += member_words_byte_slots(count)
        return text^


# ---------------------------------------------------------------- BatchFeed and LearningRateTable


def _range_int(value: Float64, low: Int, high: Int, label: String) raises -> Int:
    """The door's `_parallel_int(value, low, high, label, False)` range check (its kind check is the schema's)."""
    var n = Int(value)
    if n < low or n > high:
        raise Error("ValueError: " + label + " outside admitted range")
    return n


def _feed_fit(slot: CrossSlotPtr, call: _CallPtr) raises:
    """BatchFeed(batches): the door's `cross_vendor_feed_init` (bindings/cross_vendor_native_door.mojo:797-820): rank 4,
    the four dimensions' ranges, an exact int32 block, copied once into the state."""
    # lane wire-core (docs/plans/WIRE_WAVE1_CONTRACT.md A2): the array block is lane NN1's ONE form, the C caller's
    # words in the method's declared order (pointers, ranks, row-major shapes, dtype words), borrowed for the call
    var n = call[].array_count if call[].arrays != 0 else 0
    var address = _IntP(unsafe_from_address=call[].arrays)[0] if n >= 1 else 0
    if address == 0:
        raise _missing("BatchFeed", "batches")
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[0]) if call[].array_ranks != 0 else 0
    var dtype = Int(_I64P(unsafe_from_address=call[].array_dtypes)[0]) & 255 if call[].array_dtypes != 0 else -1
    if rank != 4 or call[].array_shapes == 0 or _IntP(unsafe_from_address=call[].array_shapes)[0] == 0:
        raise Error("ValueError: BatchFeed requires int32[steps,logical_shards,batch,length+1]")
    var shape = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[0])
    var dims = List[Int]()
    for i in range(4):  # small-loop(four batch-feed dimensions): steps, shards, batch, length + 1
        dims.append(_range_int(Float64(Int(shape[i])), 0 if i == 0 else 1, 2147483647, "batch feed dimension"))
    if dtype != MEMBER_I32:
        raise Error("TypeError: parallel input requires exact float32 or int32 buffer dtype")
    var count = dims[0] * dims[1] * dims[2] * dims[3]
    slot[].feed_data = List[Int32](length=max(count, 1), fill=Int32(0))
    if count > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(slot[].feed_data.unsafe_ptr())),
                      src=_U8P(unsafe_from_address=address), count=count * 4)
    slot[].feed.steps = dims[0]
    slot[].feed.shards = dims[1]
    slot[].feed.batch = dims[2]
    slot[].feed.width = dims[3]
    slot[].feed.address = Int(slot[].feed_data.unsafe_ptr())


def _feed_call(slot: CrossSlotPtr, call: _CallPtr) raises:
    """BatchFeed.__call__(step, shard): an owned copy of one batch (the door's `cross_vendor_feed_batch`)."""
    var o = _options(call)
    if o.count < 1:
        raise _missing("BatchFeed.__call__", "step")
    if o.count < 2:
        raise _missing("BatchFeed.__call__", "shard")
    if slot[].feed.address == 0:
        raise Error("NotFittedError: this BatchFeed holds no batches (give `batches` to its fit)")
    var address = cross_feed_address(slot[].feed, o.int_word(CV_O_STEP, 0), o.int_word(CV_O_SHARD, 0))
    var count = slot[].feed.batch * slot[].feed.width
    slot[].batch = List[Int32](length=max(count, 1), fill=Int32(0))
    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(slot[].batch.unsafe_ptr())), src=_U8P(unsafe_from_address=address),
                  count=count * 4)


def _rates_new(var slot: CrossSlot, w: _Words) raises -> CrossSlot:
    """LearningRateTable(rates, start_step): the door's `cross_vendor_rates_init` (:839-856), its order and words."""
    var n = w.int_word(CV_W_RATE_COUNT, 0)
    if n < 1:
        raise Error("ValueError: LearningRateTable requires at least one rate")
    for i in range(n):  # driver-loop: over the declared learning-rate schedule
        var value = w.word(CV_RATE_WORDS + i, 0.0)
        if not isfinite(value):
            raise Error("ValueError: learning rate must be finite")
        if abs(value) > Float64(3.4028234663852886e38):
            raise Error("ValueError: learning rate must be finite float32")
        var rate = Float32(value)
        if rate <= 0:
            raise Error("ValueError: learning rates must be positive")
        slot.rates.values.append(rate)
    slot.rates.start = _range_int(w.word(CV_W_START, 0.0), 0, 999999, "start_step")
    return slot^


# ---------------------------------------------------------------- Coordinator


def _coordinator_new(var slot: CrossSlot, w: _Words) raises -> CrossSlot:
    """Coordinator(...): the door's `cross_vendor_coordinator_init` (:531-580) after the schema's kind checks, its
    value checks in its order and words (on_step is refused by the schema)."""
    var c = CrossCoordinatorState()
    c.workers = w.int_word(CO_W_WORKERS, 0)
    c.shards = w.int_word(CO_W_SHARDS, 0)
    if c.workers < 1 or c.shards < c.workers:
        raise Error("ValueError: need 1 <= workers <= logical_shards")
    c.port = w.int_word(CO_W_PORT, 0)
    c.steps = w.int_word(CO_W_STEPS, 0)
    if c.port < 0 or c.port > 65535 or c.steps < 0:
        raise Error("ValueError: coordinator requires port in [0,65535] and nonnegative steps")
    var texts = _Texts(w, CO_WORDS)
    slot.host = texts.take(w.int_word(CO_W_HOST_BYTES, 0))
    c.host = slot.host.copy()
    c.timeout = w.word(CO_W_TIMEOUT, 3600.0)
    if not isfinite(c.timeout):
        raise Error("ValueError: timeout must be finite")
    c.accept_timeout = w.word(CO_W_ACCEPT_TIMEOUT, 3600.0)
    if not isfinite(c.accept_timeout):
        raise Error("ValueError: accept_timeout must be finite")
    c.max_bytes = w.int_word(CO_W_MAX_BYTES, 2147483648)
    if c.timeout <= 0 or c.accept_timeout <= 0 or c.max_bytes < 0:
        raise Error("ValueError: coordinator timeouts must be positive and byte limit nonnegative")
    c.chained = w.word(CO_W_CHAINED, 0.0) != 0.0
    var log_bytes = w.int_word(CO_W_LOG_BYTES, -1)
    slot.has_log = log_bytes >= 0
    slot.log_path = texts.take(log_bytes)
    slot.scalars[1] = Float64(c.workers)
    slot.scalars[2] = Float64(c.shards)
    slot.scalars[3] = Float64(c.steps)
    slot.coordinator = c^
    return slot^


def cross_fold_entry() -> EntryRef:
    """The base entry compiled into this library for its column (module note): the gathered fold's body."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(parallel_base_host_v1, entry_ref_word(m, v, PB_OPERATION_COUNT))
    else:
        return EntryRef(parallel_base_device_v1, entry_ref_word(m, v, PB_OPERATION_COUNT))


def _span_text(head: Int, count: Int, key: String) raises -> String:
    """A hello field's raw JSON text ("null" when absent): what Python's == compares, field for field."""
    var span = transport_header_find(head, count, key)
    if span[0] < 0:
        return String("null")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=head + span[0]),
                     length=span[1] - span[0])
    return String(from_utf8=bytes)


struct _Hello(Copyable, Movable):
    """One worker's hello, read from its frame (the door's peer dict)."""
    var fd: Int
    var name: String
    var name_ok: Bool
    var protocol: String
    var vendor: String
    var ids: List[Int]
    var ids_defect: Int
    var state: String
    var completed: String
    var n_total: String
    var chained: Bool

    def __init__(out self, fd: Int):
        self.fd = fd
        self.name = String("")
        self.name_ok = False
        self.protocol = String("None")
        self.vendor = String("")
        self.ids = List[Int]()
        self.ids_defect = CROSS_DEFECT_NONE
        self.state = String("null")
        self.completed = String("null")
        self.n_total = String("null")
        self.chained = False


def _hello_read(fd: Int, timeout: Float64, mut head: List[UInt8]) raises -> _Hello:
    """The door's `transport_receive(socket, 0)` of one hello and its UNPACK (`_cross_unpack_peers`): the typed
    fields, and each declaration's defect as the door records it (a wrong kind is the peer's defect, refused by
    the admission in the door's order and words)."""
    var got = transport_receive_into(fd, timeout, Int(head.unsafe_ptr()), len(head), 0, 0)
    var at = Int(head.unsafe_ptr())
    var count = got[0]
    var hello = _Hello(fd)
    try:
        hello.name = transport_header_text(at, count, "name")
        hello.name_ok = True
    except:
        hello.name_ok = False
    if transport_header_has(at, count, "protocol"):
        try:
            hello.protocol = transport_header_text(at, count, "protocol")
        except:
            hello.protocol = _span_text(at, count, "protocol")
    if transport_header_has(at, count, "vendor"):
        try:
            hello.vendor = transport_header_text(at, count, "vendor")
        except:
            hello.vendor = _span_text(at, count, "vendor")
    var listed = transport_header_find(at, count, "shards")
    if listed[0] < 0 or Int(_U8P(unsafe_from_address=at)[listed[0]]) != 91:
        hello.ids_defect = CROSS_DEFECT_IDS
    else:
        try:
            hello.ids = transport_header_words(at, count, "shards")
            if len(hello.ids) == 0:
                hello.ids_defect = CROSS_DEFECT_IDS
        except:
            hello.ids_defect = CROSS_DEFECT_ID
    hello.state = _span_text(at, count, "state")
    hello.completed = _span_text(at, count, "completed")
    hello.n_total = _span_text(at, count, "n_total")
    try:
        hello.chained = transport_header_bool(at, count, "chained")
    except:
        hello.chained = False
    _ = len(head)
    return hello^


def _whole(text: String) -> Int:
    """A JSON integer's value, -1 when the text is no integer (the door's `py_type(x) is int` test)."""
    var view = text.as_bytes()
    if len(view) == 0:
        return -1
    var n = 0
    for i in range(len(view)):  # small-loop(the digits of one hello number)
        var b = Int(view[i])
        if b < 48 or b > 57:
            return -1
        n = n * 10 + (b - 48)
    return n


def _group(mut c: CrossCoordinatorState, hellos: List[_Hello]) raises:
    """The door's `_cross_unpack_peers(peers, state, True)`: the connected group as typed words."""
    cross_coordinator_clear(c)
    c.n_total = -1
    c.completed = -1
    for i in range(len(hellos)):  # driver-loop: over worker protocol and shard ownership declarations
        ref h = hellos[i]
        c.fds.append(h.fd)
        c.timeouts.append(c.timeout)
        var defect = CROSS_DEFECT_NONE
        if h.name_ok:
            c.names.append(h.name.copy())
        else:
            c.names.append(String(""))
            defect = CROSS_DEFECT_NAME
        c.protocols.append(h.protocol.copy())
        if h.ids_defect != CROSS_DEFECT_NONE and defect == CROSS_DEFECT_NONE:
            defect = h.ids_defect
        if h.ids_defect == CROSS_DEFECT_NONE:
            for k in range(len(h.ids)):  # driver-loop: over one worker's declared shard IDs
                c.ids.append(h.ids[k])
        c.starts.append(len(c.ids))
        var same = 0
        if h.state == hellos[0].state:
            same |= 1
        if h.completed == hellos[0].completed:
            same |= 2
        if h.n_total == hellos[0].n_total:
            same |= 4
        c.same.append(same)
        c.defects.append(defect)
        c.peer_chained.append(h.chained)
    if len(hellos) != 0:
        c.n_total = _whole(hellos[0].n_total)
        c.completed = _whole(hellos[0].completed)


def _close_all(hellos: List[_Hello], server: Int):
    for i in range(len(hellos)):  # driver-loop: over native socket cleanup
        posix_close(hellos[i].fd)
    posix_close(server)


def _coordinator_run(slot: CrossSlotPtr) raises:
    """Coordinator.run(): the door's `cross_vendor_coordinator_run` (:761-795) and `cross_vendor_drive` (:694-750):
    listen, accept every worker's hello, admit the group, drive the steps, tell every worker done."""
    ref c = slot[].coordinator
    var server = cross_socket_open(c.host, c.port, c.accept_timeout, True)
    var hellos = List[_Hello]()
    slot[].ran = CrossRows()
    try:
        slot[].bound_port = cross_socket_port(server)
        slot[].scalars[0] = Float64(slot[].bound_port)
        var head = List[UInt8](length=_HELLO_BYTES, fill=UInt8(0))
        while len(hellos) < c.workers:  # driver-loop: over admitted worker connections
            var child = cross_socket_accept(server, c.timeout)
            try:
                hellos.append(_hello_read(child, c.timeout, head))
            except error:
                posix_close(child)
                raise error^
        _group(c, hellos)
        cross_coordinator_admit(c)
        if c.completed < 0:
            raise Error("ValueError: cross_vendor: worker hello requires an integer completed step")
        # the steps' order (by first shard when chained): the names and vendors the rows carry
        var names = List[String]()
        var vendors = List[String]()
        for i in range(len(hellos)):  # driver-loop: over worker blocks in immutable shard order
            names.append(c.names[c.order[i]].copy())
            vendors.append(hellos[c.order[i]].vendor.copy())
        var fold = Optional[EntryRef](cross_fold_entry())
        for step in range(c.completed, c.steps):  # driver-loop: over requested lockstep training rounds
            cross_coordinator_step_with(c, step, fold)
            cross_rows_append(slot[].ran, c, names, vendors, step)
            cross_rows_append(slot[].events, c, names, vendors, step)
            if slot[].has_log:
                cross_log_append(slot[].log_path, cross_row_json(c, names, vendors, step))
        cross_coordinator_done(c)
    except error:
        _close_all(hellos, server)
        raise error^
    _close_all(hellos, server)


# ---------------------------------------------------------------- export


def _view_i64(values: List[Int64]) -> MemberMatrix:
    return MemberMatrix(Int(values.unsafe_ptr()), 1, len(values), MEMBER_I64)


def _view_f64(values: List[Float64], rows: Int, cols: Int) -> MemberMatrix:
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, MEMBER_F64)


def _view_text(values: List[UInt8]) -> MemberMatrix:
    """A TEXT block: its NUL-ended values (1 x bytes; 0 x 0 none)."""
    if len(values) == 0:
        return MemberMatrix(Int(values.unsafe_ptr()), 0, 0, SCHEMA_DTYPE_TEXT)
    return MemberMatrix(Int(values.unsafe_ptr()), 1, len(values), SCHEMA_DTYPE_TEXT)


def _row_view(rows: CrossRows, which: Int) -> MemberMatrix:
    """Output `which` (0 .. 9) of a row set (module note)."""
    if which == 0:
        return _view_i64(rows.step)
    if which == 1:
        return _view_f64(rows.losses, rows.count, rows.shards)
    if which == 2:
        return _view_text(rows.state)
    if which == 3:
        return _view_text(rows.total_sha256)
    if which == 4:
        return _view_text(rows.protocol)
    if which == 5:
        return _view_text(rows.workers)
    if which == 6:
        return _view_text(rows.worker_states)
    if which == 7:
        return _view_text(rows.vendors)
    if which == 8:
        return _view_text(rows.timing_keys)
    return _view_f64(rows.timing, rows.count, rows.timing_count)


def _export(slot: CrossSlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= CV_BLOCK_COUNT:
            raise Error("member ABI: a CROSS_VENDOR member has " + String(CV_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == CV_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    if block == CV_BLOCK_BATCH:
        var rows = slot[].feed.batch if len(slot[].batch) > 0 and slot[].feed.width > 0 else 0
        call[].dst = MemberMatrix(Int(slot[].batch.unsafe_ptr()), rows, slot[].feed.width, MEMBER_I32)
    elif block == CV_BLOCK_RATE:
        call[].dst = MemberMatrix(Int(slot[].rate.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block >= CV_BLOCK_RAN and block < CV_BLOCK_RAN + CV_ROW_OUTPUTS:
        call[].dst = _row_view(slot[].ran, block - CV_BLOCK_RAN)
    elif block >= CV_BLOCK_DRAINED and block < CV_BLOCK_DRAINED + CV_ROW_OUTPUTS:
        call[].dst = _row_view(slot[].drained, block - CV_BLOCK_DRAINED)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 4, MEMBER_F64)
    else:
        raise Error("member ABI: a CROSS_VENDOR member has no block " + String(block))
    call[].block = block
    call[].out_cols = CV_BLOCK_COUNT


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: a CROSS_VENDOR member takes its NEW words")
    var w = _Words(call[].params, call[].param_count)
    var kind = w.int_word(CV_W_KIND, -1)
    var slot = CrossSlot(kind)
    if kind == CROSS_KIND_FEED:
        slot.feed.start = _range_int(w.word(CV_W_START, 0.0), 0, 999999, "start_step")
    elif kind == CROSS_KIND_RATES:
        slot = _rates_new(slot^, w)
    elif kind == CROSS_KIND_COORDINATOR:
        slot = _coordinator_new(slot^, w)
    else:
        raise Error("member ABI: unknown CROSS_VENDOR member kind " + String(kind))
    call[].state = _mint(slot^)


def _release(handle: Int) raises:
    var p = cross_vendor_slot(handle, True)
    p.unsafe_deinit_pointee()
    p.free()


def _cross_vendor_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _release(call[].state)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: a CROSS_VENDOR member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = cross_vendor_slot(call[].state, False)
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation == MEMBER_OP_FIT and kind == CROSS_KIND_FEED:
        _feed_fit(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(cross_vendor_kind_name(kind), operation)
    var query = call[].block
    if kind == CROSS_KIND_FEED and query == CV_Q_CALL:
        _feed_call(slot, call)
    elif kind == CROSS_KIND_RATES and query == CV_Q_CALL:
        var o = _options(call)
        if o.count < 1:
            raise _missing("LearningRateTable.__call__", "step")
        slot[].rate[0] = Float64(cross_rate(slot[].rates, o.int_word(CV_O_STEP, 0)))
    elif kind == CROSS_KIND_COORDINATOR and query == CO_Q_RUN:
        _coordinator_run(slot)
    elif kind == CROSS_KIND_COORDINATOR and query == CO_Q_DRAIN:
        # Python's drain_events: the events since the last drain, then none
        slot[].drained = CrossRows()
        swap(slot[].drained, slot[].events)
    else:
        member_unsupported(cross_vendor_kind_name(kind), operation)
    return 0


def cross_vendor_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                           result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the CROSS_VENDOR family (schema `MEMBER_ABI`)."""
    try:
        var word = _cross_vendor_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
