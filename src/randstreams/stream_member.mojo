# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDSTREAM FAMILY (53) AS A MEMBER (lane N-RAND, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1,
7.1 row N-RAND): `RandomStream`, `Sobol` and `Halton` of bindings/mojolearn/randstreams.py as states of the C library
made by name (core/schema/randstream.json), with no Python object and no table a Python image publishes.

ONE BODY. Every draw is one request of randstreams/run.mojo (`RsRequest`, the words the Python door writes) run by
the SAME bodies the door runs: `rs_run_host` on the CPU column, `rs_run_device` on a GPU column (randstreams/
device.mojo; the former GPU image's typed table over it is gone). So a C state and a Python object of
the same seed, stream and calls draw the same bits on the same column, and the columns agree with each other as the
family's contract says (randstreams/INTERFACE.md: a draw is a function of (seed, stream, call, element) only). The
door's value checks are randstreams/stream_admit.mojo (the Python pass switches the door to them); the Sobol / Halton
tables are randstreams/qmc.mojo `sobol_table` / `halton_table`, built ONCE at NEW as the door builds them at
__init__.

KINDS (NEW word 0) AND NEW WORDS (core/schema/randstream.json "source" gives the same table):
  0 RandomStream  [1] [2] seed (split32: low, high 32 bits), [3] stream
  1 Sobol         [1] d, [2] scramble, [3] [4] seed (split32)
  2 Halton        [1] d, [2] scramble, [3] [4] seed (split32)
The state holds what the door keeps as the object's attributes: RandomStream's seed, stream and call counter (each
call k draws from stream id (stream << 32) | k: calls never share a block); Sobol / Halton's table, point limit and
`num_generated`.

METHODS: op TRANSFORM with a query (`flags` = query + 1 on the C call), X-less, keywords in the call's option words
(the method's view of the schema packs them: core/schema/randstream.json gives each method's word layout), the
outputs a RESULT (export blocks read right after the call):
  RandomStream  0 random  1 uniform  2 normal  3 standard_normal  4 exponential  5 standard_exponential  6 gamma
                7 standard_gamma  -> values (FAMILY, float32), shape (FAMILY+1, int64)
                8 integers  9 permutation -> values (FAMILY+2, int64), shape (FAMILY+1)
                10 state_dict -> seed (FAMILY+3), stream (FAMILY+4), counter (FAMILY+5), int64 words
                11 load_state_dict -> counter (FAMILY+5)
  Sobol, Halton 0 random  1 random_base2 (Sobol)  -> points (FAMILY+6, n x d float32)
                2 reset  3 fast_forward -> num_generated (FAMILY+7, int64)
`values` is the draw row-major whatever its shape; `shape` the dimensions of `size` (empty for size=None, whose one
value is Python's scalar). MEMBER_BLOCK_SCALARS: [num_generated, d, limit] (float64; Sobol / Halton's
`num_generated` attribute).

EXACT 64-BIT VALUES (lane AUDIT-P3-N-RAND; the lane refused both): a seed in [2**63, 2**64) travels as its decimal
text (a C INT is an int64), read exactly by randstreams/stream_schema.mojo `rs_seed_hook`; load_state_dict takes
state_dict's three int64 words as a MOJOLEARN_VALUE_INTEGERS value (exact for every seed) beside Python's dict (whose
C values are doubles, exact to 2**53; an entry past it is refused in words naming the exact form). `integers(dtype=)`
other than int64 is refused (Python refuses it too). Everything of the three classes is served.

ONE STREAM, SEVERAL THREADS. A stream's seed, stream id and call counter are read and advanced under the state's own
lock word (`_turn`), so every call and every seed drawn for a `random_state` parameter (query 12,
core/seed_stream_words.mojo) takes its own call index: two threads on one stream never draw the same values, in
whatever order they arrive, and no draw is lost or handed out twice. The word is a leaf: nothing else is locked while it
is held. The answer's buffers belong to the state, so its public calls also hold the state's lock to the end of the call
(MEMBER_STATE_LOCKED). A draw is never given back (core/seed_stream_words.mojo NO GIVING BACK).
A FORKED PROCESS: the lock word holds the process id of its holder (`_turn_lock`), so a child forked while a thread of its
parent held the word (that thread does not exist in the child) takes the word over instead of spinning forever; the
child's stream is a copy of its parent's and goes on from the same place (as a forked NumPy Generator does: give the
child its own stream id). ANOTHER LIBRARY OF THE PROCESS (the GPU library beside the CPU one): a seed drawn there for one
of its estimators calls THIS library's member entry on this store's state (core/seed_stream.mojo LIBRARIES), so both
take this one word.

SECOND BINARY: compiled into the C library only (it imports the C library's column constant); its state store is a
process slot by name, `MojolearnRandStreamMemberStoreV4` (core/member_store.mojo): a second C library in the process has its own store and
handles (a handle of the other library is refused by the generation check of its own store). Nothing here publishes a
member entry. The bodies it calls are the Python images' too; they keep no state but the device context slot of the
GPU image (randstreams/device.mojo `_RS_DEVCTX_SLOT`, one per binding name: the C library's GPU column compiles its
own copy under the same name rule, a process slot each library resolves by name, which the device-work lock
(core/member_abi.mojo `member_call`) serializes per device).

Cost (AGENTS.md "Care"): per call one store lookup under the store's lock, the option words read once, one output
buffer of the draw's size (the door allocates the returned Array once too) and one request; the draw itself is the
family's parallel body (every host core on the CPU column, the device fill on a GPU column). Nothing per element here.
"""
from std.memory import bitcast
from core.member_abi import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED
from std.atomic import Atomic, Ordering
from std.ffi import c_int, external_call
from core.seed_stream_words import SEED_STREAM_TAKE, SEED_STREAM_SPAN
from randstreams.stream import rs_stream, rs_integer_at
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_F32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from randstreams.run import RsRequest, RS_RUN_DRAW, RS_RUN_INT, RS_RUN_PERM, RS_RUN_QMC, rs_run_host
from randstreams.device import rs_run_device
from randstreams.fill import RS_UNIFORM, RS_NORMAL, RS_EXPONENTIAL, RS_GAMMA
from randstreams.qmc import sobol_table, halton_table, QMC_SOBOL, QMC_HALTON
from randstreams.stream_admit import (
    RS_TWO_POW_32, rs_draw_who, rs_check_stream_state, rs_draw_params, rs_shape_count, rs_integers_range,
    rs_permutation_count, rs_load_state_check, rs_qmc_take, rs_qmc_base2_count, rs_qmc_forward_check,
)

# ---- kinds (NEW word 0)
comptime RANDSTREAM_KIND_STREAM = 0
comptime RANDSTREAM_KIND_SOBOL = 1   # = QMC_SOBOL
comptime RANDSTREAM_KIND_HALTON = 2  # = QMC_HALTON

# ---- NEW words
comptime RS_W_KIND = 0
comptime RS_W_SEED = 1      # RandomStream: [1] [2] the seed's low / high 32 bits
comptime RS_W_STREAM = 3    # RandomStream: the stream id
comptime RS_STREAM_WORDS = 4
comptime QMC_W_D = 1
comptime QMC_W_SCRAMBLE = 2
comptime QMC_W_SEED = 3     # Sobol / Halton: [3] [4] the seed's low / high 32 bits
comptime QMC_WORDS = 5

# ---- queries (the C call's flags = query + 1)
comptime RS_Q_RANDOM = 0
comptime RS_Q_UNIFORM = 1
comptime RS_Q_NORMAL = 2
comptime RS_Q_STANDARD_NORMAL = 3
comptime RS_Q_EXPONENTIAL = 4
comptime RS_Q_STANDARD_EXPONENTIAL = 5
comptime RS_Q_GAMMA = 6
comptime RS_Q_STANDARD_GAMMA = 7
comptime RS_Q_INTEGERS = 8
comptime RS_Q_PERMUTATION = 9
comptime RS_Q_STATE_DICT = 10
comptime RS_Q_LOAD_STATE_DICT = 11
comptime QMC_Q_RANDOM = 0
comptime QMC_Q_RANDOM_BASE2 = 1
comptime QMC_Q_RESET = 2
comptime QMC_Q_FAST_FORWARD = 3

# ---- the option words of each method (core/schema/randstream.json packs them in these places; a size's dimensions
# are its count word's tail, so its count word is each method's last word)
comptime RS_O_A = 0          # low / loc / scale (exponential) / shape (gamma)
comptime RS_O_B = 1          # high / scale (normal, gamma)
comptime RS_O_SIZE_GIVEN = 2
comptime RS_O_SIZE = 3       # the size's rank, then its dimensions
comptime RS_O_INT_LOW = 0    # integers: [0] [1] low (split32), [2] [3] high (split32), [4] high given, [5] endpoint,
comptime RS_O_INT_HIGH = 2   # [7] size given, [8] the size's rank then its dimensions
comptime RS_O_INT_HIGH_GIVEN = 4
comptime RS_O_INT_ENDPOINT = 5
comptime RS_O_INT_SIZE_GIVEN = 7
comptime RS_O_INT_SIZE = 8
comptime RS_O_PERM_X = 0     # permutation: [0] [1] x (split32)
comptime RS_O_LOAD_SEED = 0  # load_state_dict(state): the hook's words (randstreams/stream_schema.mojo rs_state_hook):
comptime RS_O_LOAD_STREAM = 2  # [0] [1] seed, [2] stream, [3] counter, [4] 1: the state was read
comptime RS_O_LOAD_COUNTER = 3
comptime RS_O_LOAD_READ = 4
comptime QMC_O_N = 0         # random(n) / random_base2(m) / fast_forward(n)

# ---- export blocks
comptime RS_BLOCK_VALUES = MEMBER_BLOCK_FAMILY          # float32 draws, 1 x n
comptime RS_BLOCK_SHAPE = MEMBER_BLOCK_FAMILY + 1       # int64 dimensions of `size`
comptime RS_BLOCK_INTS = MEMBER_BLOCK_FAMILY + 2        # int64 draws (integers, permutation), 1 x n
comptime RS_BLOCK_SEED = MEMBER_BLOCK_FAMILY + 3        # int64 1 x 1 (the seed's 64 bits)
comptime RS_BLOCK_STREAM = MEMBER_BLOCK_FAMILY + 4
comptime RS_BLOCK_COUNTER = MEMBER_BLOCK_FAMILY + 5
comptime RS_BLOCK_POINTS = MEMBER_BLOCK_FAMILY + 6      # float32 n x d
comptime RS_BLOCK_GENERATED = MEMBER_BLOCK_FAMILY + 7   # int64 1 x 1
comptime RS_BLOCK_COUNT = 9                             # 8 family blocks and MEMBER_BLOCK_SCALARS (index 8)

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def randstream_kind_name(kind: Int) -> String:
    if kind == RANDSTREAM_KIND_SOBOL:
        return String("Sobol")
    if kind == RANDSTREAM_KIND_HALTON:
        return String("Halton")
    return String("RandomStream")


# ---------------------------------------------------------------- the state store


struct RandStreamSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    var seed: UInt64
    var stream: UInt64
    var counter: UInt64
    var d: Int
    var table: List[UInt32]
    var limit: Int
    var generated: Int
    var values: List[Float32]
    var ints: List[Int64]
    var shape: List[Int64]
    var state: List[Int64]
    var scalars: List[Float64]
    # the lock word of seed / stream / counter (module note, ONE STREAM, SEVERAL THREADS)
    var turn_lock: List[Int64]

    def __init__(out self):
        self.turn_lock = List[Int64](length=1, fill=Int64(0))
        self.kind = 0
        self.seed = 0
        self.stream = 0
        self.counter = 0
        self.d = 0
        self.table = List[UInt32]()
        self.limit = 0
        self.generated = 0
        self.values = List[Float32]()
        self.ints = List[Int64]()
        self.shape = List[Int64]()
        self.state = List[Int64](length=4, fill=Int64(0))
        self.scalars = List[Float64](length=3, fill=0.0)


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# RandStreamStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V3: the store became MemberStoreTable[RandStreamSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together. V4: the state gained `turn_lock`.
comptime _STORE = MemberStore[RandStreamSlot, "MojolearnRandStreamMemberStoreV4", 4, "RANDSTREAM", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[RandStreamSlot, MutUntrackedOrigin]


def _mint(var slot_in: RandStreamSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_in^)


# ---------------------------------------------------------------- the call's option words


@fieldwise_init
struct _Options(ImplicitlyCopyable, Movable):
    """The call's option words (the method's keywords packed by its schema view): `count` 0 when the caller gave no
    keyword (every keyword at its default)."""
    var address: Int
    var count: Int

    def given(self) -> Bool:
        return self.count > 0

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[k]

    def bits(self, k: Int) -> UInt64:
        """A split32 pair (low 32 bits at k, high at k + 1) as its 64-bit word."""
        var lo = UInt64(Int(self.word(k, 0.0))) & UInt64(0xFFFFFFFF)
        var hi = UInt64(Int(self.word(k + 1, 0.0))) & UInt64(0xFFFFFFFF)
        return (hi << 32) | lo

    def dims(self, given_at: Int, count_at: Int, mut dims: List[Int]) raises -> Bool:
        """`size` (none_flag_word `given_at`, count_tail `count_at`): False for None (one draw, Python's scalar),
        else its dimensions into `dims`."""
        dims = List[Int]()
        if self.word(given_at, 0.0) == 0.0:
            return False
        var rank = Int(self.word(count_at, 0.0))
        if rank < 0 or count_at + rank >= self.count:
            raise Error("member ABI: a RANDSTREAM call's size words are short")
        for k in range(rank):  # driver-loop: over the size's rank
            dims.append(Int(self.word(count_at + 1 + k, 0.0)))
        return True


def _options(call: _CallPtr) -> _Options:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Options(0, 0)
    return _Options(call[].params, call[].param_count)


def _missing(method: String, name: String) -> Error:
    """Python's words for a required argument not given (no keyword at all on the C call)."""
    return Error("TypeError: " + method + "() missing 1 required positional argument: '" + name + "'")


def _signed(bits: UInt64) -> Int64:
    """A split32 pair's 64 bits as the int64 the C caller gave (two's complement)."""
    return bitcast[DType.int64](bits)


# ---------------------------------------------------------------- RUN of one request on this library's column


def _rs_run(q: RsRequest) raises:
    """The request on this library's column: the CPU column's host body or the GPU column's device body (the same
    bodies the Python door reaches through the host image and the GPU image's typed table). The words are named
    again after the call: the body reads them by address."""
    var words = q.write()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        rs_run_host(Int(words.unsafe_ptr()), len(words))
    else:
        rs_run_device(Int(words.unsafe_ptr()), len(words))
    _ = len(words)


# ---------------------------------------------------------------- RandomStream


@fieldwise_init
struct _Turn(ImplicitlyCopyable, Movable):
    """One call's place in the stream: the seed, the stream id the call draws from, (stream << 32) | index, and the
    index itself."""
    var seed: UInt64
    var stream: UInt64
    var index: UInt64


def _turn_word(slot: _SlotPtr) -> MutPointer[Int64, MutUntrackedOrigin]:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].turn_lock.unsafe_ptr()))


def _turn_lock(word: MutPointer[Int64, MutUntrackedOrigin]):
    """Spin until this thread holds the stream's lock word: 0 free, else the process id of its holder (module note, A
    FORKED PROCESS). A word held by another process id was copied from the parent at a fork while a parent thread held
    it: no thread here will let it go, so it is taken over. One getpid and one compare-exchange when free."""
    var me = Int64(Int(external_call["getpid", c_int]()))
    while True:  # driver-loop: spin on a stream's lock word (held for a few loads and stores)
        var expected = Int64(0)
        if Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.RELAXED](
                word, expected, me):
            return
        if expected != me and expected != Int64(0):
            var stale = expected
            if Atomic.compare_exchange[success_ordering=Ordering.SEQUENTIAL, failure_ordering=Ordering.RELAXED](
                    word, stale, me):
                return


def _turn_unlock(word: MutPointer[Int64, MutUntrackedOrigin]):
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))


def _turn(slot: _SlotPtr, who: String, advance: Bool = True) raises -> _Turn:
    """The stream's next call index, taken and counted under its lock word (module note); refused in the stream's words
    when its 2**32 calls are made. `advance` False: the place as it is (state_dict, a read). One uncontended lock per
    call of a stream."""
    var word = _turn_word(slot)
    _turn_lock(word)
    var t = _Turn(slot[].seed, (slot[].stream << 32) | slot[].counter, slot[].counter)
    var stream = slot[].stream
    if advance and stream < UInt64(RS_TWO_POW_32) and t.index < UInt64(RS_TWO_POW_32):
        slot[].counter = t.index + 1
    _turn_unlock(word)
    rs_check_stream_state(stream, t.index, who)  # (nothing was counted when this refuses)
    return t


def _seed_take(slot: _SlotPtr, call: _CallPtr) raises:
    """SEED_STREAM_TAKE (core/seed_stream_words.mojo): the seed of one `random_state` parameter, the value
    `integers(0, 2**31)` returns at this place of the stream; `call.classes` the place. Host integer arithmetic on every
    column."""
    var t = _turn(slot, String("RandomStream"))
    call[].value = Float64(Int(rs_integer_at(rs_stream(t.seed, t.stream), UInt64(0), Int64(0), SEED_STREAM_SPAN)))
    call[].classes = Int(t.index)


def _shape_words(mut slot: RandStreamSlot, dims: List[Int], sized: Bool):
    slot.shape = List[Int64](capacity=max(len(dims), 1))
    if sized:
        for k in range(len(dims)):  # driver-loop: over the size's rank
            slot.shape.append(Int64(dims[k]))


def _draw(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """random / uniform / normal / standard_normal / exponential / standard_exponential / gamma / standard_gamma
    (bindings/randstreams_door.mojo `rs_draw` :214-283, its order): the stream's state, the size, the parameters,
    one request, the call counter advanced."""
    var o = _options(call)
    var kind = RS_UNIFORM
    var a = 0.0
    var b = 1.0
    if query == RS_Q_UNIFORM:
        a = o.word(RS_O_A, 0.0)
        b = o.word(RS_O_B, 1.0)
    elif query == RS_Q_NORMAL or query == RS_Q_STANDARD_NORMAL:
        kind = RS_NORMAL
        if query == RS_Q_NORMAL:
            a = o.word(RS_O_A, 0.0)
            b = o.word(RS_O_B, 1.0)
    elif query == RS_Q_EXPONENTIAL or query == RS_Q_STANDARD_EXPONENTIAL:
        kind = RS_EXPONENTIAL
        a = 1.0
        b = 0.0
        if query == RS_Q_EXPONENTIAL:
            a = o.word(RS_O_A, 1.0)
    elif query == RS_Q_GAMMA or query == RS_Q_STANDARD_GAMMA:
        kind = RS_GAMMA
        var method = String("RandomStream.gamma") if query == RS_Q_GAMMA else String("RandomStream.standard_gamma")
        if not o.given():
            raise _missing(method, "shape")
        a = o.word(RS_O_A, 0.0)
        b = o.word(RS_O_B, 1.0) if query == RS_Q_GAMMA else 1.0
    var who = rs_draw_who(kind)
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var dims = List[Int]()
    var sized = o.dims(RS_O_SIZE_GIVEN, RS_O_SIZE, dims)
    var n = rs_shape_count(dims, who) if sized else 1
    var p = rs_draw_params(kind, a, b, who)
    var t = _turn(slot, who)
    var q = RsRequest(RS_RUN_DRAW)
    q.n = n
    q.seed = t.seed
    q.stream = t.stream
    q.kind = kind
    q.a = p.a
    q.b = p.b
    slot[].values = List[Float32](unsafe_uninit_length=n)
    q.out = Int(slot[].values.unsafe_ptr())
    if n > 0:
        _rs_run(q)
    _shape_words(slot[], dims, sized)


def _integers(slot: _SlotPtr, call: _CallPtr) raises:
    """integers(low, high=None, size=None, dtype='int64', endpoint=False) (bindings/randstreams_door.mojo
    `rs_integers` :297-349, its order: the stream's state, the range, the size). dtype is the schema's (only int64)."""
    var o = _options(call)
    var who = String("RandomStream.integers")
    if not o.given():
        raise _missing(who, "low")
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var r = rs_integers_range(_signed(o.bits(RS_O_INT_LOW)), _signed(o.bits(RS_O_INT_HIGH)),
                              o.word(RS_O_INT_HIGH_GIVEN, 0.0) != 0.0, o.word(RS_O_INT_ENDPOINT, 0.0) != 0.0, who)
    var dims = List[Int]()
    var sized = o.dims(RS_O_INT_SIZE_GIVEN, RS_O_INT_SIZE, dims)
    var n = rs_shape_count(dims, who) if sized else 1
    var t = _turn(slot, who)
    var q = RsRequest(RS_RUN_INT)
    q.n = n
    q.seed = t.seed
    q.stream = t.stream
    q.low = r.low
    q.width = r.width
    slot[].ints = List[Int64](unsafe_uninit_length=n)
    q.out = Int(slot[].ints.unsafe_ptr())
    if n > 0:
        _rs_run(q)
    _shape_words(slot[], dims, sized)


def _permutation(slot: _SlotPtr, call: _CallPtr) raises:
    """permutation(x) (bindings/randstreams_door.mojo `rs_permutation` :352-381): x an int (the schema refuses any
    other kind in the door's words), the stream's state, n in [0, 2**32], a permutation of range(n)."""
    var o = _options(call)
    var who = String("RandomStream.permutation")
    if not o.given():
        raise _missing(who, "x")
    rs_check_stream_state(slot[].stream, slot[].counter, who)
    var n = rs_permutation_count(_signed(o.bits(RS_O_PERM_X)), who)
    slot[].ints = List[Int64](unsafe_uninit_length=n)
    var t = _turn(slot, who)
    if n > 0:
        var q = RsRequest(RS_RUN_PERM)
        q.n = n
        q.seed = t.seed
        q.stream = t.stream
        q.out = Int(slot[].ints.unsafe_ptr())
        _rs_run(q)
    var dims: List[Int] = [n]
    _shape_words(slot[], dims, True)


def _state_dict(slot: _SlotPtr) raises:
    """state_dict() (bindings/randstreams_door.mojo `rs_state` :384-394): the state's three words, after the door's
    `_stream_state` checks. The seed is its 64 bits as an int64 word."""
    var t = _turn(slot, String("RandomStream.state_dict"), False)
    slot[].state[0] = _signed(t.seed)
    slot[].state[1] = Int64(Int(t.stream >> 32))
    slot[].state[2] = Int64(Int(t.index))


def _load_state_dict(slot: _SlotPtr, call: _CallPtr) raises:
    """load_state_dict(state) (bindings/randstreams_door.mojo `rs_load_state` :397-417): `state` the dict state_dict
    returns (a C DICT value with text keys), read and refused in the door's order by the schema's hook
    (randstreams/stream_schema.mojo `rs_state_hook`) into the option words; here the words become the state."""
    var o = _options(call)
    var who = String("RandomStream.load_state_dict")
    if not o.given() or o.word(RS_O_LOAD_READ, 0.0) == 0.0:
        raise _missing(who, "state")
    var stream = UInt64(Int(o.word(RS_O_LOAD_STREAM, 0.0)))
    var counter = UInt64(Int(o.word(RS_O_LOAD_COUNTER, 0.0)))
    rs_load_state_check(stream, counter, who)  # the hook checked it; one compare keeps a hand-made word list honest
    var word = _turn_word(slot)
    _turn_lock(word)
    slot[].seed = o.bits(RS_O_LOAD_SEED)
    slot[].stream = stream
    slot[].counter = counter
    _turn_unlock(word)
    slot[].state[2] = Int64(Int(counter))


# ---------------------------------------------------------------- Sobol and Halton


def _qmc_who(slot: _SlotPtr, method: String) -> String:
    return randstream_kind_name(slot[].kind) + "." + method


def _qmc_draw(slot: _SlotPtr, n: Int, who: String) raises:
    """Points num_generated .. num_generated + n - 1 (bindings/randstreams_door.mojo `_qmc_draw` :462-494) as an
    n x d float32 block; num_generated advanced."""
    var first = slot[].generated
    rs_qmc_take(first, n, slot[].limit, who)
    slot[].values = List[Float32](unsafe_uninit_length=n * slot[].d)
    if n > 0:
        var q = RsRequest(RS_RUN_QMC)
        q.n = n
        q.first = UInt64(first)
        q.kind = slot[].kind
        q.d = slot[].d
        q.limit = UInt64(slot[].limit)
        q.table = Int(slot[].table.unsafe_ptr())
        q.table_words = len(slot[].table)
        q.out = Int(slot[].values.unsafe_ptr())
        _rs_run(q)
    slot[].generated = first + n


def _qmc_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var o = _options(call)
    if query == QMC_Q_RANDOM:
        _qmc_draw(slot, Int(o.word(QMC_O_N, 1.0)), _qmc_who(slot, "random"))
    elif query == QMC_Q_RANDOM_BASE2 and slot[].kind == RANDSTREAM_KIND_SOBOL:
        var who = String("Sobol.random_base2")
        if not o.given():
            raise _missing(who, "m")
        _qmc_draw(slot, rs_qmc_base2_count(slot[].generated, Int(o.word(QMC_O_N, 0.0)), who), who)
    elif query == QMC_Q_RESET:
        slot[].generated = 0
    elif query == QMC_Q_FAST_FORWARD:
        if not o.given():
            raise _missing(_qmc_who(slot, "fast_forward"), "n")
        var n = Int(o.word(QMC_O_N, 0.0))
        rs_qmc_forward_check(slot[].generated, n, slot[].limit)
        slot[].generated += n
    else:
        member_unsupported(randstream_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)
    slot[].state[3] = Int64(slot[].generated)


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    """NEW from the schema's words (module note): a RandomStream's seed and stream as given (the schema refused what
    the door refuses, in its words); a Sobol / Halton table built once (`sobol_table` / `halton_table`: the door's
    d range refusal, its words)."""
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: a RANDSTREAM member takes its NEW words")
    var w = _Options(call[].params, call[].param_count)
    var kind = Int(w.word(RS_W_KIND, -1.0))
    var slot = RandStreamSlot()
    slot.kind = kind
    if kind == RANDSTREAM_KIND_STREAM:
        if call[].param_count < RS_STREAM_WORDS:
            raise Error("member ABI: a RandomStream takes " + String(RS_STREAM_WORDS) + " words")
        slot.seed = w.bits(RS_W_SEED)
        slot.stream = UInt64(Int(w.word(RS_W_STREAM, 0.0)))
        slot.counter = 0
    elif kind == RANDSTREAM_KIND_SOBOL or kind == RANDSTREAM_KIND_HALTON:
        if call[].param_count < QMC_WORDS:
            raise Error("member ABI: a Sobol / Halton state takes " + String(QMC_WORDS) + " words")
        var d = Int(w.word(QMC_W_D, 0.0))
        var scramble = w.word(QMC_W_SCRAMBLE, 1.0) != 0.0
        var seed = w.bits(QMC_W_SEED)
        var table = sobol_table(d, scramble, seed) if kind == RANDSTREAM_KIND_SOBOL else halton_table(d, scramble,
                                                                                                        seed)
        slot.d = d
        slot.seed = seed
        slot.limit = Int(table.limit)
        swap(slot.table, table.words)
        slot.generated = 0
    else:
        raise Error("member ABI: unknown RANDSTREAM member kind " + String(kind))
    call[].state = _mint(slot^)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= RS_BLOCK_COUNT:
            raise Error("member ABI: a RANDSTREAM member has " + String(RS_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == RS_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    var state_at = Int(slot[].state.unsafe_ptr())
    if block == RS_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F32)
    elif block == RS_BLOCK_SHAPE:
        call[].dst = MemberMatrix(Int(slot[].shape.unsafe_ptr()), 1, len(slot[].shape), MEMBER_I64)
    elif block == RS_BLOCK_INTS:
        call[].dst = MemberMatrix(Int(slot[].ints.unsafe_ptr()), 1, len(slot[].ints), MEMBER_I64)
    elif block == RS_BLOCK_SEED:
        # rt4r2-walk (2026-12-08): the words refreshed from the slot at the read, as RS_BLOCK_GENERATED is (they were
        # written only by a draw or state_dict, so a read after load_state_dict or construction saw stale words)
        slot[].state[0] = _signed(slot[].seed)
        call[].dst = MemberMatrix(state_at, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_STREAM:
        slot[].state[1] = Int64(Int(slot[].stream))
        call[].dst = MemberMatrix(state_at + 8, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_COUNTER:
        slot[].state[2] = Int64(Int(slot[].counter))
        call[].dst = MemberMatrix(state_at + 16, 1, 1, MEMBER_I64)
    elif block == RS_BLOCK_POINTS:
        var rows = len(slot[].values) // slot[].d if slot[].d > 0 else 0
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), rows, slot[].d, MEMBER_F32)
    elif block == RS_BLOCK_GENERATED:
        slot[].state[3] = Int64(slot[].generated)
        call[].dst = MemberMatrix(state_at + 24, 1, 1, MEMBER_I64)
    elif block == MEMBER_BLOCK_SCALARS:
        slot[].scalars[0] = Float64(slot[].generated)
        slot[].scalars[1] = Float64(slot[].d)
        slot[].scalars[2] = Float64(slot[].limit)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
    else:
        raise Error("member ABI: a RANDSTREAM member has no block " + String(block))
    call[].block = block
    call[].out_cols = RS_BLOCK_COUNT


def _randstream_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: a RANDSTREAM member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(randstream_kind_name(kind), operation)
    var query = call[].block
    if kind == RANDSTREAM_KIND_STREAM:
        if query >= RS_Q_RANDOM and query <= RS_Q_STANDARD_GAMMA:
            _draw(slot, call, query)
        elif query == RS_Q_INTEGERS:
            _integers(slot, call)
        elif query == RS_Q_PERMUTATION:
            _permutation(slot, call)
        elif query == RS_Q_STATE_DICT:
            _state_dict(slot)
        elif query == RS_Q_LOAD_STATE_DICT:
            _load_state_dict(slot, call)
        elif query == SEED_STREAM_TAKE:
            _seed_take(slot, call)
        else:
            member_unsupported(randstream_kind_name(kind), operation)
    else:
        _qmc_call(slot, call, query)
    return 0


def randstream_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the RANDSTREAM family (schema `MEMBER_ABI`)."""
    try:
        var word = _randstream_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock, the stream entries are API tables published once, a stream's counter is its state's own;
            # no other state is reached. So its C calls take no process lock.
            # MEMBER_STATE_LOCKED: the draws a call answers are the state's own buffers, read after the member returned;
            # two threads calling one stream (or one Sobol / Halton) wait for each other, two streams never do. The seed
            # queries touch no buffer and take the stream's lock word only (`_turn`), from inside any other call.
            word |= MEMBER_GIL_FREE | MEMBER_STATE_LOCKED
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
