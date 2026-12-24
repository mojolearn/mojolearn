# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  kind 3 Worker              one device's part of every step: connects to a Coordinator and serves its commands
  (kind 4, the retired multi-device byte LM trainer class, retired by lane w540-p4, NO_DUPLICATES P4, 2026-12-20, no alias: it is
  LanguageModelTrainer(devices=...), the LmByte family's, training/byte_lm_member.mojo module note THE DEVICES)
Kind 3 (lane P1c2) lives in core/cross_vendor_trainer_member.mojo: this file keeps its slot (`CrossSlot.cell`, the
address of the cell made there), admits its NEW words, resolves the states a Worker names (its BatchFeed and
LearningRateTable of this family; its `trainer`, a LanguageModelTrainer made with devices, whose training cell it asks
through training/seam_byte_lm_state.mojo `byte_lm_parallel_cell`) once per run, and hands its admit methods (op
PREDICT, MEMBER_FAMILY_QUERY | MEMBER_VALUES_GIVEN, queries 60-61) to that file.
NEW WORDS of kind 3: [0] 3, [1 .. 5] state, [6 .. 10] batches, [11 .. 15] trainer, [16 .. 20] lr_for_step (estimator
words: [given, member word low32, high32, C handle low32, high32]), [21] device, [22] connect_timeout, [23] timeout, [24] chained, [25] retain_gradients, [26]
hash_scheme (0 sha256.v1, 1 sliced-sha256-8.v2), [27] shards' count, [28] address's byte count ("host:port"), [29]
name's, [30] log_path's, [31] checkpoint_dir's (-1 None), [32] checkpoint_steps' count, [33] expected_commits' byte
count (-1 none); the tails in the params' order (shards, address, name, log_path, checkpoint_dir, checkpoint_steps,
expected_commits): an int list one word an element, a text eight bytes a word (core/cross_vendor_schema.mojo).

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
a process slot by name, `MojolearnCrossVendorMemberStoreV3`: a second C library in the process has its own store and
handles (a handle of the other library is refused by the generation check of its own store). The core RUN functions
it calls keep no state of their own; the base fold entry it calls keeps the device context slot of the GPU column
(core/parallel_base_entry_device.mojo CORE_DEVCTX_SLOT, a process slot each library resolves by name).

Cost (AGENTS.md "Care"): NEW copies a feed's int32 block once (the door keeps its Array once); a call is one store
lookup under the store's lock, the option words read once, one output copy of the batch (the door copies it into a
new Array too). A coordinator step is the door's step: the row's blocks are appended once per step (the door builds
its row dict once per step), nothing per element; the sockets are opened once per run. The member entry holds no
device-work lock (its route's work word is 0): a run waits on the network for its whole length, as the door's does.
"""
from std.memory import unsafe_memcpy
from std.math import isfinite
from std.atomic import Atomic, Ordering
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_I32, MEMBER_F32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS,
    MEMBER_OP_EXPORT, MEMBER_OP_PREDICT, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_PREDICT,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
    MEMBER_VALUES_GIVEN, member_call_from_spans, member_unsupported, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE,
    MEMBER_NEW_LOADED,
)
# lane w776: a feed, a coordinator's events and a worker handed whole to a save and taken back from it
from core.member_walk import walk_row_f64, walk_row_i32, walk_take_f64, walk_take_i32, walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, saved_part, saved_row_i64, saved_row_u8, saved_take_u8,
    saved_damaged, saved_texts_count,
)
from training.cross_vendor_trainer_member import (
    CROSS_WORKER_PARTS, cross_worker_holds, cross_worker_saved_drop, cross_worker_export_saved, cross_worker_import_saved,
)
from core.native_transport_run import transport_hostname
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_VENDOR
from core.member_result import member_result_array
from core.result_store import ResultArray
from training.cross_vendor_native_run import CrossWorkerState, CROSS_SCHEME_V1, CROSS_SCHEME_SLICED
from training.cross_vendor_trainer_member import (
    CROSS_KIND_WORKER, cross_log_append, cross_fold_entry, cross_lm_state_copy, cross_trainer_new, cross_trainer,
    cross_worker_new, cross_worker_free, cross_worker_cell, cross_worker_run, cross_worker_drain, cross_worker_scalars,
    cross_trainer_weights,
    cross_worker_expected,
)
# lane w540-p4 (NO_DUPLICATES P4): a Worker's `trainer` is a LanguageModelTrainer made with devices; its training cell
# is asked of the LmByte member through this seam (a split build: the lmbyte unit), never by importing that member
from training.seam_byte_lm_state import byte_lm_parallel_cell
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_LM_BYTE
from core.member_schema_types import SCHEMA_DTYPE_TEXT
from core.member_schema_text import schema_float_repr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import EntryRef
from core.cluster_member_words import member_words_byte_slots, member_words_take_text
from core.native_json_value import (
    json_escape_into, JsonDoc, json_parse, json_kind, json_count, json_item, json_string, json_number_int,
    json_number_equals, JSON_ARRAY, JSON_STRING, JSON_NUMBER,
)
from core.native_posix_transport_run import posix_close
from core.native_transport_run import transport_receive_into
from core.transport_header import (
    transport_header_find, transport_header_has, transport_header_text, transport_header_words,
    transport_header_int, transport_header_bool,
)
from training.cross_vendor_native_run import (
    CROSS_DEFECT_NONE, CROSS_DEFECT_NAME, CROSS_DEFECT_IDS, CROSS_DEFECT_ID,
    CrossFeed, CrossRates, CrossCoordinatorState, cross_feed_address, cross_rate, cross_coordinator_clear,
    cross_coordinator_admit, cross_coordinator_step_with, cross_coordinator_done,
)
from training.cross_vendor_socket_run import cross_socket_open, cross_socket_accept, cross_socket_port
# lane untangle-nn (2026-12-09): `cross_vendor_text` moved UNCHANGED to training/cross_vendor_words.mojo (the program
# states and NnOptim read it without this member); imported back here
from training.cross_vendor_words import cross_vendor_text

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
# (FAMILY + 22 was the retired multi-device byte LM trainer class.has_device_fold: retired with the class by lane w540-p4)
comptime CV_BLOCK_NAME = MEMBER_BLOCK_FAMILY + 23    # Worker.name (TEXT)
comptime CV_BLOCK_SHARDS = MEMBER_BLOCK_FAMILY + 24  # Worker.shards (int64; was also the retired trainer's devices)
# rt4r2-rest (2026-12-08): the digest's private blocks of a Worker's trainer state (its own or its `trainer`'s), by name:
# _parameters, _m, _v (float32[n_total]), _flags (int32[n_tensors]), _lr (float64 1 x 1), in that order
# (core/cross_vendor_trainer_member.mojo `cross_trainer_weights`, `which` = block - CV_BLOCK_WEIGHTS)
# By name only: they are outside the by-index span below (a by-index walk never gathers a trainer's weights).
comptime CV_BLOCK_WEIGHTS = MEMBER_BLOCK_FAMILY + 25
comptime CV_WEIGHT_BLOCKS = 5
comptime CV_BLOCK_COUNT = 26                         # 25 family blocks and MEMBER_BLOCK_SCALARS (index 25)

comptime _CAPABILITIES = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_PREDICT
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
    if kind == CROSS_KIND_WORKER:
        return String("Worker")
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


# lane P1c2: `cross_log_append` and `cross_fold_entry` moved to core/cross_vendor_trainer_member.mojo (the Worker writes
# the same log lines and folds through the same entry; one body, imported here; that file imports nothing of this one)


# ---------------------------------------------------------------- the state store


struct CrossSlot(Movable, Defaultable):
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
    # kinds 3 / 4 (lane P1c2): the address of the cell core/cross_vendor_trainer_member.mojo made (freed at FREE)
    var cell: Int
    var text: List[UInt8]
    var ints: List[Int64]

    def __init__(out self):
        """An empty state (kind -1: no kind; the store's free cells hold one)."""
        self = Self(-1)

    def __init__(out self, kind: Int):
        self.kind = kind
        self.cell = 0
        self.text = List[UInt8]()
        self.ints = List[Int64]()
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


#: the store's cells per chunk: a cross-vendor process holds a few states (a Coordinator, its Workers, their feeds,
#: rate tables and trainers), so a chunk is kept small (16 cells allocated at once)
comptime _CHUNK = 16

# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as CrossStore /
# _mint / the lookup of cross_vendor_slot (same lock, same handle words, same refusals, same family word). A state
# lives in its store cell, which never moves while the state lives (a chunk is allocated once and never grown), so the
# address of a Coordinator's `bound_port` stays valid while it lives, as the old heap-held slot's did (the store-
# rollout lane's obstacle "a cell move breaks it" does not hold: a cell moves only at mint, in, and at release, out).
# FREE's state comes back from the release and its trainer / worker cell is freed from it after the unlock (as
# before); there is no per-state heap allocation any more. V3 / 3: the store became
# MemberStoreTable[CrossSlot] (was: heap slots addressed from a list); V2 / 2: lane concurrency.
comptime _STORE = MemberStore[CrossSlot, "MojolearnCrossVendorMemberStoreV3", 3, "CROSS_VENDOR", _CHUNK, _INDEX_SPAN]
comptime CrossSlotPtr = MutPointer[CrossSlot, MutUntrackedOrigin]


def cross_vendor_slot(handle: Int) raises -> CrossSlotPtr:
    """The state of a live handle; a released, foreign or made-up handle is refused (never a stale read)."""
    return CrossSlotPtr(unsafe_from_address=_STORE.lookup(handle))


def cross_vendor_port_word(handle: Int) raises -> Int:
    """The address of a live Coordinator's `bound_port` word (core/core_verify.mojo `_peer_port` polls it with acquire
    loads). The state's store cell never moves while it lives, so the address stays valid while the state lives. Once
    per loopback lane run (the front's call is core/seam_cross_vendor.mojo `seam_cross_vendor_port_word`)."""
    var slot = cross_vendor_slot(handle)
    return Int(UnsafePointer(to=slot[].bound_port))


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
    _feed_over(slot, dims)


def _feed_over(slot: CrossSlotPtr, dims: List[Int]):
    """The feed over the words the state holds (`feed_data`), of [steps, shards, batch, length + 1]: a fit's or a load's."""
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
    # bound_port -1 before run, as the module note and the schema say (rt-classical: SCALARS[0] kept the list's 0 fill)
    slot.scalars[0] = -1.0
    slot.scalars[1] = Float64(c.workers)
    slot.scalars[2] = Float64(c.shards)
    slot.scalars[3] = Float64(c.steps)
    slot.coordinator = c^
    return slot^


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
        var bound = cross_socket_port(server)
        slot[].scalars[0] = Float64(bound)
        # published with a release (lane leftovers3): the core verify's loopback peer polls it from another thread
        # (core/core_verify.mojo `_peer_port`); one store per run
        Atomic.store[ordering=Ordering.RELEASE](
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot[].bound_port))),
            Int64(bound))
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
    elif (block >= CV_BLOCK_WEIGHTS and block < CV_BLOCK_WEIGHTS + CV_WEIGHT_BLOCKS
            and slot[].kind == CROSS_KIND_WORKER):
        # rt4r2-rest (2026-12-08): the digest's weights, by name only (a view of up to n_total words, as the forest's
        # model_sha256 is by name only): a Worker's trainer (its own cell, or its `trainer`'s training cell resolved
        # once here: lane w540-p4, a LanguageModelTrainer made with devices, through its seam)
        var w = cross_worker_cell(slot[].cell)
        var trainer_cell = w[].own_trainer
        if w[].trainer != 0:
            trainer_cell = _trainer_cell(w[].trainer)
        call[].dst = cross_trainer_weights(trainer_cell, block - CV_BLOCK_WEIGHTS)
    elif block == CV_BLOCK_NAME and slot[].kind == CROSS_KIND_WORKER:
        var c = cross_worker_cell(slot[].cell)
        slot[].text = List[UInt8]()
        _text_append(slot[].text, c[].w.name)
        call[].dst = MemberMatrix(Int(slot[].text.unsafe_ptr()), 1, len(slot[].text), SCHEMA_DTYPE_TEXT)
    elif block == CV_BLOCK_SHARDS and slot[].kind == CROSS_KIND_WORKER:
        slot[].ints = List[Int64]()
        var c = cross_worker_cell(slot[].cell)
        for i in range(len(c[].w.shards)):  # small-loop(the worker's shard ids, once per read)
            slot[].ints.append(Int64(c[].w.shards[i]))
        call[].dst = MemberMatrix(Int(slot[].ints.unsafe_ptr()), 1, len(slot[].ints), MEMBER_I64)
    elif block == MEMBER_BLOCK_SCALARS:
        if slot[].kind == CROSS_KIND_WORKER:
            cross_worker_scalars(cross_worker_cell(slot[].cell), slot[].scalars)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    else:
        raise Error("member ABI: a CROSS_VENDOR member has no block " + String(block))
    call[].block = block
    call[].out_cols = CV_BLOCK_COUNT


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   a BatchFeed    part 0 int64 [steps, shards, batch, length + 1]; part 1 int32 its batches
#   a Coordinator  part 0 int64 [bound_port, the event count, their shards, their timing count]; then the ten row arrays of
#                  the events no drain has taken (its sockets are a run's own)
#   a Worker       training/cross_vendor_trainer_member.mojo's section
# A LearningRateTable is its settings.


def _export_saved(slot: CrossSlotPtr, call: _CallPtr) raises:
    var kind = slot[].kind
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        var holds = False
        if kind == CROSS_KIND_FEED:
            holds = slot[].feed.address != 0
        elif kind == CROSS_KIND_COORDINATOR:
            holds = slot[].scalars[0] != -1.0 or slot[].events.count > 0
        elif kind == CROSS_KIND_WORKER:
            holds = cross_worker_holds(cross_worker_cell(slot[].cell))
        call[].out_cols = 1 if holds else 0
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        if kind == CROSS_KIND_WORKER:
            cross_worker_saved_drop(cross_worker_cell(slot[].cell))
        return
    var part = saved_part(call[])
    if kind == CROSS_KIND_WORKER:
        call[].dst = cross_worker_export_saved(cross_worker_cell(slot[].cell), part)
        call[].out_cols = CROSS_WORKER_PARTS
    elif kind == CROSS_KIND_FEED:
        call[].out_cols = 2
        if part == 0:
            slot[].ints = [Int64(slot[].feed.steps), Int64(slot[].feed.shards), Int64(slot[].feed.batch),
                           Int64(slot[].feed.width)]
            call[].dst = saved_row_i64(slot[].ints)
        else:
            call[].dst = walk_row_i32(slot[].feed_data)
    elif kind == CROSS_KIND_COORDINATOR:
        call[].out_cols = 1 + CV_ROW_OUTPUTS
        if part == 0:
            slot[].ints = [Int64(Int(slot[].scalars[0])), Int64(slot[].events.count), Int64(slot[].events.shards),
                           Int64(slot[].events.timing_count)]
            call[].dst = saved_row_i64(slot[].ints)
        else:
            call[].dst = _saved_row(slot[].events, part - 1)
    else:
        raise saved_damaged(cross_vendor_kind_name(kind), "it holds nothing beside its settings")


def _saved_row(rows: CrossRows, which: Int) -> MemberMatrix:
    """Array `which` of a row set in `_row_view`'s order, as one row."""
    if which == 0:
        return saved_row_i64(rows.step)
    if which == 1:
        return walk_row_f64(rows.losses)
    if which == 2:
        return saved_row_u8(rows.state)
    if which == 3:
        return saved_row_u8(rows.total_sha256)
    if which == 4:
        return saved_row_u8(rows.protocol)
    if which == 5:
        return saved_row_u8(rows.workers)
    if which == 6:
        return saved_row_u8(rows.worker_states)
    if which == 7:
        return saved_row_u8(rows.vendors)
    if which == 8:
        return saved_row_u8(rows.timing_keys)
    return walk_row_f64(rows.timing)


def _import_saved(slot: CrossSlotPtr, call: _CallPtr) raises:
    """The saved parts into the state the load made (section note), checked with the last."""
    var kind = slot[].kind
    var owner = cross_vendor_kind_name(kind)
    var part = saved_part(call[])
    var last = (call[].flags & MEMBER_IMPORT_DONE) != 0
    if kind == CROSS_KIND_WORKER:
        cross_worker_import_saved(cross_worker_cell(slot[].cell), call[].x, part, last)
        return
    if kind == CROSS_KIND_FEED:
        if last != (part == 1) or part > 1:
            raise saved_damaged(owner, "it has not its two parts")
        if part == 0:
            slot[].ints = walk_take_i64(call[].x, owner, "dimensions")
            return
        slot[].feed_data = walk_take_i32(call[].x, owner, "batches")
        if len(slot[].ints) != 4 or slot[].ints[0] < 0:
            raise saved_damaged(owner, "it has no dimensions")
        var count = Int(slot[].ints[0])
        for i in range(1, 4):  # small-loop(shards, batch, length + 1)
            var e = Int(slot[].ints[i])
            if e < 1 or count > len(slot[].feed_data) // e:
                raise saved_damaged(owner, "its batches are not of its dimensions")
            count *= e
        if len(slot[].feed_data) != max(count, 1):
            raise saved_damaged(owner, "its batches are not of its dimensions")
        var dims = List[Int](capacity=4)
        for i in range(4):  # small-loop(the four dimensions)
            dims.append(Int(slot[].ints[i]))
        _feed_over(slot, dims)
        return
    if kind != CROSS_KIND_COORDINATOR:
        raise saved_damaged(owner, "it holds nothing beside its settings")
    if last != (part == CV_ROW_OUTPUTS) or part > CV_ROW_OUTPUTS:
        raise saved_damaged(owner, "it has not its " + String(1 + CV_ROW_OUTPUTS) + " parts")
    ref rows = slot[].events
    if part == 0:
        slot[].ints = walk_take_i64(call[].x, owner, "words")
    elif part == 1:
        rows.step = walk_take_i64(call[].x, owner, "events")
    elif part == 2:
        rows.losses = walk_take_f64(call[].x, owner, "events")
    elif part == 3:
        rows.state = saved_take_u8(call[].x, owner, "events")
    elif part == 4:
        rows.total_sha256 = saved_take_u8(call[].x, owner, "events")
    elif part == 5:
        rows.protocol = saved_take_u8(call[].x, owner, "events")
    elif part == 6:
        rows.workers = saved_take_u8(call[].x, owner, "events")
    elif part == 7:
        rows.worker_states = saved_take_u8(call[].x, owner, "events")
    elif part == 8:
        rows.vendors = saved_take_u8(call[].x, owner, "events")
    elif part == 9:
        rows.timing_keys = saved_take_u8(call[].x, owner, "events")
    else:
        rows.timing = walk_take_f64(call[].x, owner, "events")
    if not last:
        return
    var whole = len(slot[].ints) == 4
    for k in range(4 if whole else 0):  # small-loop(the four words)
        whole = whole and Int(slot[].ints[k]) >= (-1 if k == 0 else 0) and Int(slot[].ints[k]) <= 2147483647
    if whole:
        var count = Int(slot[].ints[1])
        # (lane w784: the texts too, as a Worker's: one row a step, one name a worker, one key a timing)
        var workers = saved_texts_count(rows.workers)
        var states = saved_texts_count(rows.worker_states)
        whole = (saved_texts_count(rows.state) == count and saved_texts_count(rows.total_sha256) == count
                 and saved_texts_count(rows.protocol) == count and workers >= 0 and saved_texts_count(rows.vendors) == workers
                 and states >= 0 and (states % count == 0 if count > 0 else states == 0)
                 and saved_texts_count(rows.timing_keys) == Int(slot[].ints[3]))
        whole = whole and (len(rows.step) == count and len(rows.losses) == count * Int(slot[].ints[2])
                 and len(rows.timing) == count * Int(slot[].ints[3]))
    if not whole:
        raise saved_damaged(owner, "its events are not of their count")
    rows.count = Int(slot[].ints[1])
    rows.shards = Int(slot[].ints[2])
    rows.timing_count = Int(slot[].ints[3])
    # the attribute only: `bound_port`, the word a peer polls, is the next run's
    slot[].scalars[0] = Float64(Int(slot[].ints[0]))


# ---------------------------------------------------------------- the entry


# ---------------------------------------------------------------- kind 3: NEW words (module note; kind 4's retired
# by lane w540-p4 with the retired multi-device byte LM trainer class)

comptime WK_W_STATE = 1
comptime WK_W_BATCHES = 6
comptime WK_W_TRAINER = 11
comptime WK_W_RATES = 16
comptime WK_W_DEVICE = 21
comptime WK_W_CONNECT_TIMEOUT = 22
comptime WK_W_TIMEOUT = 23
comptime WK_W_CHAINED = 24
comptime WK_W_RETAIN = 25
comptime WK_W_SCHEME = 26
comptime WK_W_SHARDS = 27
comptime WK_W_ADDRESS = 28
comptime WK_W_NAME = 29
comptime WK_W_LOG = 30
comptime WK_W_CHECKPOINT_DIR = 31
comptime WK_W_CHECKPOINT_STEPS = 32
comptime WK_W_EXPECTED = 33
comptime WK_WORDS = 34


def _state_word(w: _Words, at: Int) -> Int:
    """An estimator value's MEMBER state word from its five words [given, low32, high32, handle low32, high32]
    (the reader's `state_words` pack); 0 when None."""
    if w.word(at, 0.0) == 0.0:
        return 0
    return Int(w.word(at + 1, 0.0)) + Int(w.word(at + 2, 0.0)) * 4294967296


def _state_handle(w: _Words, at: Int) -> Int:
    """(lane w540-p4) An estimator value's C HANDLE from the same five words; 0 when None. A Worker keeps its
    `trainer` by handle (a LanguageModelTrainer of the LmByte family, not this family's store): resolved through the C
    state table at each use (`_trainer_cell`), so a freed trainer is refused, never read."""
    if w.word(at, 0.0) == 0.0:
        return 0
    return Int(w.word(at + 3, 0.0)) + Int(w.word(at + 4, 0.0)) * 4294967296


def _trainer_cell(handle: Int) raises -> Int:
    """(lane w540-p4, NO_DUPLICATES P4) The training cell of the LanguageModelTrainer made with devices whose C handle a
    Worker keeps: the C state table's live entry (family LM_BYTE), then the LmByte member's cell through
    training/seam_byte_lm_state.mojo. Refused in the door's words for anything else. Once per Worker construction,
    run and digest read."""
    var entry = member_state_find(handle)
    if not entry[].live or entry[].family != MEMBER_FAMILY_LM_BYTE:
        raise Error("ValueError: cross_vendor: trainer must be a LanguageModelTrainer made with devices; Python "
                    + "trainer protocols are not accepted")
    return byte_lm_parallel_cell(entry[].state)


struct _Tail:
    """The tails after the fixed words, read back in the params' order: a text (`cross_vendor_text_hook`) or an int
    list (`cross_vendor_ints_hook`, one word an element)."""
    var w: _Words
    var at: Int

    def __init__(out self, w: _Words, fixed: Int):
        self.w = w
        self.at = fixed

    def text(mut self, count: Int) raises -> String:
        if count <= 0:
            return String("")
        var text = member_words_take_text(self.w.address, self.at, count)
        self.at += member_words_byte_slots(count)
        return text^

    def ints(mut self, count: Int, label: String) raises -> List[Int]:
        """`count` words as ints (the door's `cv_int` / `_parallel_int`: a whole number)."""
        var values = List[Int](capacity=max(count, 0))
        for i in range(count):  # small-loop(a short configured list, once per construction)
            var value = self.w.word(self.at + i, 0.0)
            var n = Int(value)
            if Float64(n) != value:
                raise Error("ValueError: " + label + " must be an integer")
            values.append(n)
        if count > 0:
            self.at += count
        return values^


def _slot_kind(handle: Int, kind: Int, refusal: String) raises -> CrossSlotPtr:
    """A family-77 state this one names (a Worker's BatchFeed, LearningRateTable or trainer), of `kind`."""
    var p = cross_vendor_slot(handle)
    if p[].kind != kind:
        raise Error(refusal)
    return p


# (lane w540-p4: `_trainer_new`, the retired multi-device byte LM trainer class(state, ...) and its from_checkpoint, is gone with
# the class: training/byte_lm_member.mojo `_parallel_build` makes the training cell of LanguageModelTrainer(devices=))


def _integer_token(token: String) -> Bool:
    """True when a JSON number token is an integer literal (no '.', no exponent): Python's json.dumps writes an int as
    `7000` and a float as `7000.0` (lane parity29)."""
    var view = token.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one number token, once per construction)
        var b = view[i]
        if b == UInt8(46) or b == UInt8(101) or b == UInt8(69):
            return False
    return True


def _worker_address_pair(mut s: CrossWorkerState, address: String) raises:
    """Worker `address` as the JSON text of Python's (host, port) pair, `["host", port]` (lane parity-par): exactly
    two items, a text host and a whole port in [1, 65535], refused in the door's words (`cross_vendor_worker_init`
    :1009-1015: cv_sequence, cv_text("worker host"), cv_int("worker port")). Once per construction."""
    var raw = List[UInt8](capacity=address.byte_length())
    var view = address.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one address, once per construction)
        raw.append(view[i])
    var doc = JsonDoc()
    var root = -1
    try:
        root = json_parse(doc, raw)
    except:
        raise Error("ValueError: address requires list, tuple or range; Python iteration hooks are not accepted")
    if json_kind(doc, root) != JSON_ARRAY:
        raise Error("ValueError: address requires list, tuple or range; Python iteration hooks are not accepted")
    if json_count(doc, root) != 2:
        raise Error("ValueError: worker address requires host and port in [1,65535]")
    var host_node = json_item(doc, root, 0)
    var port_node = json_item(doc, root, 1)
    if json_kind(doc, host_node) != JSON_STRING:
        raise Error("ValueError: worker host requires str; Python string hooks are not accepted")
    if json_kind(doc, port_node) != JSON_NUMBER or not _integer_token(doc.text[port_node]):
        # (lane parity29, the orchestrator's item: a port given as a float, 7000.0, is refused as the old door's
        # cv_int refuses any non-int, even one denoting a whole number; its JSON token has a '.' or an exponent)
        raise Error("ValueError: worker port requires a native int; Python conversion hooks are not accepted")
    var port = json_number_int(doc, port_node)
    if not json_number_equals(doc, port_node, port):
        raise Error("ValueError: worker port requires a native int; Python conversion hooks are not accepted")
    if port < 1 or port > 65535:
        raise Error("ValueError: worker address requires host and port in [1,65535]")
    s.host = json_string(doc, host_node)
    s.port = port


def _worker_new(var slot: CrossSlot, w: _Words, loaded: Bool) raises -> CrossSlot:
    """Worker(state, *, shards, batches, address, name, device, trainer, connect_timeout, timeout, chained,
    lr_for_step, on_commit, log_path, checkpoint_dir, checkpoint_steps, expected_commits, retain_gradients,
    hash_scheme): the door's `cross_vendor_worker_init` (:987-1061) in its order and words; on_commit and every kind
    are refused by the schema first. `loaded` (lane w776, MEMBER_NEW_LOADED): the saved parts follow and bring the
    trainer it owns, which was made from `state` once and has stepped since."""
    # lane w540-p4: `trainer` is a LanguageModelTrainer made with devices, kept by its C handle (`_trainer_cell`)
    var trainer_word = _state_handle(w, WK_W_TRAINER)
    var batches_word = _state_word(w, WK_W_BATCHES)
    var rates_word = _state_word(w, WK_W_RATES)
    if trainer_word != 0:
        _ = _trainer_cell(trainer_word)  # refused in words unless a trainer made with devices
    if batches_word == 0:
        raise Error("ValueError: cross_vendor: batches must be an exact BatchFeed; Python batch callbacks are not accepted")
    _ = _slot_kind(batches_word, CROSS_KIND_FEED, "ValueError: cross_vendor: batches must be an exact BatchFeed; "
                   + "Python batch callbacks are not accepted")
    if rates_word != 0:
        _ = _slot_kind(rates_word, CROSS_KIND_RATES, "ValueError: cross_vendor: lr_for_step must be an exact "
                       + "LearningRateTable; Python schedules are not accepted")
    var s = CrossWorkerState()
    var tail = _Tail(w, WK_WORDS)
    var shards = tail.ints(w.int_word(WK_W_SHARDS, 0), "shard")
    for i in range(len(shards)):  # driver-loop: over the worker's logical shard ids
        var shard = shards[i]
        if shard < 0:
            raise Error("ValueError: cross_vendor: shards must be nonnegative")
        # kept ascending: a stable insertion of one id
        s.shards.append(shard)
        var at = len(s.shards) - 1
        while at > 0 and s.shards[at - 1] > s.shards[at]:  # small-loop(ids admitted so far)
            var moved = s.shards[at - 1]
            s.shards[at - 1] = s.shards[at]
            s.shards[at] = moved
            at -= 1
    # address: the C form of the (host, port) pair is the text "host:port" (the last colon splits it), or the pair's
    # JSON text ["host", port] (lane parity-par: the Python adapter json-encodes the old (host, port) tuple once,
    # schema "json_text"; the door's `cv_sequence` / `cv_text` / `cv_int` checks, :1009-1015). Once per construction.
    var address = tail.text(w.int_word(WK_W_ADDRESS, -1))
    var address_view = address.as_bytes()
    if len(address_view) > 0 and Int(address_view[0]) == 91:  # '[': the pair's JSON text
        _worker_address_pair(s, address)
    else:
        var colon = -1
        for i in range(len(address_view)):  # small-loop(the bytes of one address)
            if Int(address_view[i]) == 58:
                colon = i
        if colon < 0:
            raise Error("ValueError: worker address requires host and port in [1,65535]")
        s.host = String(address[byte=0:colon])
        var port_text = String(address[byte=colon + 1:])
        var port = 0
        var digits = port_text.as_bytes()
        if len(digits) == 0 or len(digits) > 5:
            raise Error("ValueError: worker address requires host and port in [1,65535]")
        for i in range(len(digits)):  # small-loop(the digits of one port)
            var d = Int(digits[i])
            if d < 48 or d > 57:
                raise Error("ValueError: worker port requires a native int; Python conversion hooks are not accepted")
            port = port * 10 + (d - 48)
        if port < 1 or port > 65535:
            raise Error("ValueError: worker address requires host and port in [1,65535]")
        s.port = port
    var name_bytes = w.int_word(WK_W_NAME, -1)
    var name = tail.text(name_bytes)
    s.connect_timeout = w.word(WK_W_CONNECT_TIMEOUT, 600.0)
    if not isfinite(s.connect_timeout):
        raise Error("ValueError: connect_timeout must be finite")
    s.timeout = w.word(WK_W_TIMEOUT, 3600.0)
    if not isfinite(s.timeout):
        raise Error("ValueError: timeout must be finite")
    if s.connect_timeout <= 0 or s.timeout <= 0:
        raise Error("ValueError: worker timeouts must be positive")
    s.chained = w.word(WK_W_CHAINED, 0.0) != 0.0
    var device_value = w.word(WK_W_DEVICE, 0.0)
    if Float64(Int(device_value)) != device_value:
        raise Error("ValueError: device requires a native int; Python conversion hooks are not accepted")
    var log_bytes = w.int_word(WK_W_LOG, -1)
    slot.has_log = log_bytes >= 0
    slot.log_path = tail.text(log_bytes)
    # the commit policy (the door's `cross_vendor_commit_configuration`)
    var dir_bytes = w.int_word(WK_W_CHECKPOINT_DIR, -1)
    var checkpoint_dir = tail.text(dir_bytes)
    var steps = tail.ints(w.int_word(WK_W_CHECKPOINT_STEPS, 0), "checkpoint step")
    for i in range(len(steps)):  # driver-loop: over explicit native checkpoint steps
        if steps[i] < 1:
            raise Error("ValueError: cross_vendor: checkpoint steps must be positive")
        var seen = False
        for j in range(len(s.checkpoint_steps)):  # small-loop(checkpoint steps admitted so far)
            seen = seen or s.checkpoint_steps[j] == steps[i]
        if not seen:
            s.checkpoint_steps.append(steps[i])
    if len(s.checkpoint_steps) != 0 and dir_bytes < 0:
        raise Error("ValueError: cross_vendor: checkpoint_steps requires checkpoint_dir")
    s.retain = w.word(WK_W_RETAIN, 0.0) != 0.0
    s.scheme = CROSS_SCHEME_V1 if w.int_word(WK_W_SCHEME, 0) == 0 else CROSS_SCHEME_SLICED
    var expected_bytes = w.int_word(WK_W_EXPECTED, -1)
    if expected_bytes >= 0:
        cross_worker_expected(s, tail.text(expected_bytes))
    var own = 0
    if trainer_word == 0 and not loaded:
        var lm = _state_word(w, WK_W_STATE)
        if lm == 0:
            raise Error("ValueError: cross_vendor: state requires a native dict")
        var devices: List[Int] = [Int(device_value)]
        own = cross_trainer_new(cross_lm_state_copy(lm), devices, 1, True, False, 0)
    s.name = name.copy() if name.byte_length() > 0 else transport_hostname()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        s.vendor = String("cpu")
    else:
        s.vendor = cross_vendor_text(MEMBER_ROUTE_VENDOR)
    var cell = cross_worker_new(s^)
    var c = cross_worker_cell(cell)
    c[].batches = batches_word
    c[].rates = rates_word
    c[].trainer = trainer_word
    c[].own_trainer = own
    c[].log_path = slot.log_path.copy()
    c[].has_log = slot.has_log
    c[].checkpoint_dir = checkpoint_dir^
    c[].has_checkpoint_dir = dir_bytes >= 0
    slot.cell = cell
    return slot^


def _worker_run(slot: CrossSlotPtr, call: _CallPtr) raises:
    """Worker.run(): its BatchFeed, LearningRateTable and trainer resolved ONCE per run (the door re-admits them by
    exact class at each run), then the core run; the committed count as a RESULT."""
    var c = cross_worker_cell(slot[].cell)
    var feed = _slot_kind(c[].batches, CROSS_KIND_FEED, "ValueError: cross_vendor: batches must be an exact BatchFeed; "
                          + "Python batch callbacks are not accepted")
    var has_rates = c[].rates != 0
    var rates_slot = slot
    if has_rates:
        rates_slot = _slot_kind(c[].rates, CROSS_KIND_RATES, "ValueError: cross_vendor: lr_for_step must be an exact "
                                + "LearningRateTable; Python schedules are not accepted")
    var trainer_cell = c[].own_trainer
    if c[].trainer != 0:
        trainer_cell = _trainer_cell(c[].trainer)  # lane w540-p4: the trainer's training cell, once per run
    var committed = cross_worker_run(c, cross_trainer(trainer_cell), feed[].feed, has_rates, rates_slot[].rates)
    var word = List[Int64](length=1, fill=Int64(committed))
    MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=call[].result_sink)[].append(
        member_result_array(String("committed"), MemberMatrix(Int(word.unsafe_ptr()), 1, 1, MEMBER_I64), 0))
    _ = len(word)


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
    elif kind == CROSS_KIND_WORKER:
        slot = _worker_new(slot^, w, (call[].flags & MEMBER_NEW_LOADED) != 0)
    else:
        # (kind 4, the retired multi-device byte LM trainer class, retired by lane w540-p4: LanguageModelTrainer(devices=))
        raise Error("member ABI: unknown CROSS_VENDOR member kind " + String(kind))
    var cell = slot.cell
    var kept_kind = slot.kind
    try:
        call[].state = _STORE.mint(slot^)
    except error:
        # a refused mint (too many live states) destroyed the state: its cell goes with it
        if kept_kind == CROSS_KIND_WORKER:
            cross_worker_free(cell)
        raise error^


def _release(handle: Int) raises:
    """FREE: the state swapped out under the store's lock; its worker cell freed from it after the unlock, then the
    state dropped."""
    var gone = _STORE.release(handle)
    if gone.kind == CROSS_KIND_WORKER:
        cross_worker_free(gone.cell)
    gone.cell = 0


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
    var slot = cross_vendor_slot(call[].state)
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(slot, call)
        else:
            _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(slot, call)
        return 0
    if operation == MEMBER_OP_FIT and kind == CROSS_KIND_FEED:
        _feed_fit(slot, call)
        return 0
    if kind == CROSS_KIND_WORKER:
        # lane P1c2: admit methods (grammar C59) of core/cross_vendor_trainer_member.mojo
        if operation != MEMBER_OP_PREDICT or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported(cross_vendor_kind_name(kind), operation)
        var method = call[].block
        if method == 60:
            _worker_run(slot, call)
        elif method == 61:
            cross_worker_drain(cross_worker_cell(slot[].cell), call)
        else:
            member_unsupported(cross_vendor_kind_name(kind), operation)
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
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock; the base fold entries are API tables published once; the states a Worker names are of this
            # family (a BatchFeed and a LearningRateTable: words fixed at construction, only read; the trainer: handed
            # to the Worker's run, as the old door did) and the byte LM trainer's session is a heap cell it owns. And
            # it MUST take no process lock: a Coordinator's run waits on its sockets for its Workers, so a Coordinator
            # and a Worker on two threads of one process deadlocked under the process lock. So its C calls take none.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
