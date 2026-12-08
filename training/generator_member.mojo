# SPDX-License-Identifier: Apache-2.0
"""THE NN_GENERATOR FAMILY (68) AS A MEMBER (lane NN2b OPTIM-FN, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.3, 8):
`training.Generator` of bindings/mojolearn/_training_impl.py as a state of the C library made by name
(core/schema/nn_generator.json), with no Python object and no table a Python image publishes.

ONE BODY. Every draw is ONE call of neural primitive operation 6 (core/generator_draw_run.mojo `generator_draw_run`,
the RUN the Python door calls: bindings/generator_draw_native_door.mojo `_generator_emit`) on this library's column's
primitive table (training/host/native_primitive_dispatch.mojo `host_primitive_v1` on the CPU column,
training/native_primitive_dispatch.mojo `native_primitive_v1` on a GPU column), so a C state and a Python Generator of
the same seed and calls draw the same bits on the same column; the initializers' bounds are the same binary64 RUN
(`generator_kaiming_uniform_bound`, `generator_xavier_scale`, `generator_kaiming_normal_std`), the stream rule
`generator_stream_next`, the refusals the door's words in the door's order.

NEW WORDS: [0] kind 0, [1] [2] seed (low, high 32 bits: randstreams/stream_schema.mojo `rs_seed_hook`, a seed in
[2**63, 2**64) given as its decimal text). The state holds the door's fields: seed and the next-stream counter.

METHODS: op TRANSFORM with a query (`flags` = query + 1), keywords in the call's option words (the schema packs them as
GEN_O_* below), the outputs a RESULT (export blocks):
  0 uniform  1 normal  2 kaiming_uniform  3 xavier_uniform  4 kaiming_normal  5 xavier_normal
      -> values (FAMILY, float32 1 x n), shape (FAMILY+1, int64)
  6 dropout(x, p, offset, stream) (X: x, any shape given as rows x cols)
      -> values, shape, and the key: seed (FAMILY+2, int64 bits), stream (+3), offset (+4), p (+5, float64),
         scale (+6, float64)
  7 dropout_backward(dy, key) (X: dy; key the dict dropout returned: training/generator_schema.mojo gen_key_hook)
      -> values, shape
  8 state_dict -> seed (+2), counter (+7)        9 load_state_dict(state) -> counter (+7)
  10 next_stream -> stream (+3)
MEMBER_BLOCK_SCALARS: [counter] (float64).

SECOND BINARY: compiled into the C library only (it imports the C library's column constant); its state store is a
process slot by name, `MojolearnNnGeneratorMemberStoreV1` (a second C library has its own store; a handle of the
other is refused by the generation check). The primitive tables keep only the neural context slot the Python images
use too (named per tier; the device-work lock serializes it per device).

Cost (Care): per call one store lookup under the store's lock, the option words read once, one output buffer of the
draw's size (the door allocates its returned Array once too), one table call; the draw is the table's parallel kernel.
Nothing per element here (dropout of a strided X copies it once, row by row).
"""
from std.sys.info import size_of
from std.memory import bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_F32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.samba_entry_table import SAMBA_PRIMITIVE_OPERATIONS
from core.generator_draw_run import (
    GeneratorDrawRequest, generator_draw_run, generator_stream_next, generator_kaiming_uniform_bound,
    generator_xavier_scale, generator_kaiming_normal_std, generator_uniform_span, generator_dropout_scale,
    GENERATOR_UNIFORM, GENERATOR_NORMAL, GENERATOR_DROPOUT, GENERATOR_DROPOUT_BACKWARD,
)
from training.generator_schema import gen_state_check
from training.host.native_primitive_dispatch import host_primitive_v1
from training.native_primitive_dispatch import native_primitive_v1

# ---- kinds and NEW words
comptime GENERATOR_KIND = 0
comptime GEN_W_KIND = 0
comptime GEN_W_SEED = 1     # [1] [2] the seed's low / high 32 bits
comptime GEN_WORDS = 3

# ---- queries (the C call's flags = query + 1)
comptime GEN_Q_UNIFORM = 0
comptime GEN_Q_NORMAL = 1
comptime GEN_Q_KAIMING_UNIFORM = 2
comptime GEN_Q_XAVIER_UNIFORM = 3
comptime GEN_Q_KAIMING_NORMAL = 4
comptime GEN_Q_XAVIER_NORMAL = 5
comptime GEN_Q_DROPOUT = 6
comptime GEN_Q_DROPOUT_BACKWARD = 7
comptime GEN_Q_STATE_DICT = 8
comptime GEN_Q_LOAD_STATE_DICT = 9
comptime GEN_Q_NEXT_STREAM = 10

# ---- the option words (core/schema/nn_generator.json packs each method's keywords in these places; a shape's count
# word is its method's last word, its dimensions its tail)
comptime GEN_O_A = 0             # uniform low / normal mean / the initializers' fan_in
comptime GEN_O_B = 1             # uniform high / normal std / xavier fan_out / kaiming's a or gain
comptime GEN_O_SHAPE2 = 2        # uniform / normal: the shape's rank, then its dimensions
comptime GEN_O_C = 2             # xavier gain / kaiming's a-or-gain given flag
comptime GEN_O_SHAPE3 = 3        # the initializers: the shape's rank, then its dimensions
comptime GEN_O_DROP_P = 0        # dropout: [0] p, [1] offset, [2] stream, [3] stream given
comptime GEN_O_DROP_OFFSET = 1
comptime GEN_O_DROP_STREAM = 2
comptime GEN_O_DROP_STREAM_GIVEN = 3
comptime GEN_O_KEY = 0           # dropout_backward's key (training/generator_schema.mojo gen_key_hook): 7 words
comptime GEN_O_STATE = 0         # load_state_dict's state (gen_state_hook): 4 words

# ---- export blocks
comptime GEN_BLOCK_VALUES = MEMBER_BLOCK_FAMILY          # float32 draws, 1 x n
comptime GEN_BLOCK_SHAPE = MEMBER_BLOCK_FAMILY + 1       # int64 dimensions
comptime GEN_BLOCK_SEED = MEMBER_BLOCK_FAMILY + 2        # int64 (the seed's 64 bits)
comptime GEN_BLOCK_STREAM = MEMBER_BLOCK_FAMILY + 3      # int64
comptime GEN_BLOCK_OFFSET = MEMBER_BLOCK_FAMILY + 4      # int64
comptime GEN_BLOCK_P = MEMBER_BLOCK_FAMILY + 5           # float64
comptime GEN_BLOCK_SCALE = MEMBER_BLOCK_FAMILY + 6       # float64
comptime GEN_BLOCK_COUNTER = MEMBER_BLOCK_FAMILY + 7     # int64
comptime GEN_BLOCK_COUNT = 9                             # 8 family blocks and MEMBER_BLOCK_SCALARS (index 8)

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


# ---------------------------------------------------------------- the state store


struct GeneratorSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var seed: UInt64
    var counter: Int
    var values: List[Float32]
    var shape: List[Int64]
    var words: List[Int64]      # [seed bits, stream, offset, counter]
    var reals: List[Float64]    # [p, scale]
    var scalars: List[Float64]  # [counter]

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.seed = 0
        self.counter = 0
        self.values = List[Float32]()
        self.shape = List[Int64]()
        self.words = List[Int64](length=4, fill=Int64(0))
        self.reals = List[Float64](length=2, fill=0.0)
        self.scalars = List[Float64](length=1, fill=0.0)


struct GeneratorStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[GeneratorSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[GeneratorSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[GeneratorStore, "MojolearnNnGeneratorMemberStoreV2", 2]  # name V2 with version 2 (lane concurrency, THE RULE)
comptime _SlotPtr = MutPointer[GeneratorSlot, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk's buffer never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[GeneratorSlot]()


def _mint(var slot_in: GeneratorSlot) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live NN_GENERATOR member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[GeneratorSlot](length=_CHUNK, fill=GeneratorSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot_in.generation = slot[].generation + 1
        slot_in.live = True
        slot[] = slot_in^
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up handle is refused (never a stale read)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            var empty = GeneratorSlot()
            empty.generation = slot[].generation
            slot[] = empty^
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------- the call's option words


@fieldwise_init
struct _Options(ImplicitlyCopyable, Movable):
    var address: Int
    var count: Int

    def given(self) -> Bool:
        return self.count > 0

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[k]

    def int_word(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))

    def bits(self, k: Int) -> UInt64:
        """A split32 pair (low 32 bits at k, high at k + 1) as its 64-bit word."""
        var lo = UInt64(Int(self.word(k, 0.0))) & UInt64(0xFFFFFFFF)
        var hi = UInt64(Int(self.word(k + 1, 0.0))) & UInt64(0xFFFFFFFF)
        return (hi << 32) | lo

    def dims(self, count_at: Int, mut dims: List[Int]) raises:
        """The shape (count word `count_at`, its dimensions after it), refused in the door's words when a dimension
        is below 1 (`_generator_shape`)."""
        dims = List[Int]()
        var rank = Int(self.word(count_at, 0.0))
        if rank < 0 or count_at + rank >= self.count:
            raise Error("member ABI: an NN_GENERATOR call's shape words are short")
        for k in range(rank):  # driver-loop: over the shape's rank
            var d = Int(self.word(count_at + 1 + k, 0.0))
            if d < 1:
                raise Error("Generator: shape must be positive")
            dims.append(d)


def _options(call: _CallPtr) -> _Options:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Options(0, 0)
    return _Options(call[].params, call[].param_count)


def _missing(method: String, name: String) -> Error:
    """Python's words for a required argument not given (no keyword at all on the C call)."""
    return Error("TypeError: Generator." + method + "() missing 1 required positional argument: '" + name + "'")


# ---------------------------------------------------------------- RUN on this library's column


def _primitive_entry() -> EntryRef:
    """This library's column's primitive table (the column is the library's: no lookup, a compile-time choice)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(host_primitive_v1, entry_ref_word(m, v, SAMBA_PRIMITIVE_OPERATIONS))
    else:
        return EntryRef(native_primitive_v1, entry_ref_word(m, v, SAMBA_PRIMITIVE_OPERATIONS))


def _emit(target: Int, source: Int, count: Int, kind: Int, offset: Int, seed: UInt64, stream: Int, a: Float64,
          b: Float64) raises:
    """`_generator_emit`'s RUN: the request's words from the public values, the draw; a refusal of the RUN in the
    door's words ("Exception: ...")."""
    var request = GeneratorDrawRequest(_primitive_entry(), target, source, count, offset,
                                       Int(seed & UInt64(0xFFFFFFFF)), Int((seed >> 32) & UInt64(0xFFFFFFFF)),
                                       stream, kind, a, b)
    try:
        _ = generator_draw_run(request)
    except error:
        raise Error("Exception: " + String(error))


def _count_of(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the shape's axes)
        n *= dims[k]
    return n


def _shape_words(mut slot: GeneratorSlot, dims: List[Int]):
    slot.shape = List[Int64](capacity=max(len(dims), 1))
    for k in range(len(dims)):  # driver-loop: over the shape's rank
        slot.shape.append(Int64(dims[k]))


def _next(slot: _SlotPtr) raises -> Int:
    """`generator_next`: the stream id at the counter, the counter advanced."""
    var stream = generator_stream_next(slot[].counter)
    slot[].counter = stream + 1
    return stream


def _fresh(slot: _SlotPtr, dims: List[Int], kind: Int, a: Float64, b: Float64) raises:
    """`_generator_fresh`: the next stream drawn into a new float32 output of the shape."""
    var stream = _next(slot)
    var n = _count_of(dims)
    slot[].values = List[Float32](unsafe_uninit_length=max(n, 1))
    var scratch = List[Float32](length=1, fill=Float32(0))
    _emit(Int(slot[].values.unsafe_ptr()), Int(scratch.unsafe_ptr()), n, kind, 0, slot[].seed, stream, a, b)
    _ = len(scratch)  # read through its address above
    _shape_words(slot[], dims)


def _uniform(slot: _SlotPtr, dims: List[Int], low: Float32, high: Float32) raises:
    var span = generator_uniform_span(low, high)
    _fresh(slot, dims, GENERATOR_UNIFORM, Float64(low), Float64(span))


def _normal(slot: _SlotPtr, dims: List[Int], mean: Float32, deviation: Float32) raises:
    if not (deviation >= 0):
        raise Error("Generator.normal: std must be >= 0")
    _fresh(slot, dims, GENERATOR_NORMAL, Float64(mean), Float64(deviation))


def _draws(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """The draws and initializers (bindings/generator_draw_native_door.mojo `generator_draw`, its order)."""
    var o = _options(call)
    var dims = List[Int]()
    if query == GEN_Q_UNIFORM or query == GEN_Q_NORMAL:
        var method = String("uniform") if query == GEN_Q_UNIFORM else String("normal")
        if not o.given():
            raise _missing(method, "shape")
        o.dims(GEN_O_SHAPE2, dims)
        if query == GEN_Q_UNIFORM:
            _uniform(slot, dims, Float32(o.word(GEN_O_A, 0.0)), Float32(o.word(GEN_O_B, 1.0)))
        else:
            _normal(slot, dims, Float32(o.word(GEN_O_A, 0.0)), Float32(o.word(GEN_O_B, 1.0)))
        return
    var names: List[String] = [String("kaiming_uniform"), String("xavier_uniform"), String("kaiming_normal"),
                               String("xavier_normal")]
    var method = names[query - GEN_Q_KAIMING_UNIFORM].copy()
    if not o.given():
        raise _missing(method, "shape")
    # float(int(fan)), as `_generator_fan` (the schema reads the int)
    var fan_in = Float64(o.int_word(GEN_O_A, 0))
    if query == GEN_Q_KAIMING_UNIFORM:
        var has_slope = o.word(GEN_O_C, 0.0) != 0.0
        var bound = generator_kaiming_uniform_bound(has_slope, o.word(GEN_O_B, 0.0) if has_slope else 0.0, fan_in)
        o.dims(GEN_O_SHAPE3, dims)
        _uniform(slot, dims, Float32(-bound), Float32(bound))
    elif query == GEN_Q_XAVIER_UNIFORM or query == GEN_Q_XAVIER_NORMAL:
        var gain = o.word(GEN_O_C, 1.0)
        var fan = Float64(o.int_word(GEN_O_A, 0) + o.int_word(GEN_O_B, 0))
        var scale = generator_xavier_scale(query == GEN_Q_XAVIER_UNIFORM, gain, fan)
        o.dims(GEN_O_SHAPE3, dims)
        if query == GEN_Q_XAVIER_UNIFORM:
            _uniform(slot, dims, Float32(-scale), Float32(scale))
        else:
            _normal(slot, dims, Float32(0.0), Float32(scale))
    else:
        var has_gain = o.word(GEN_O_C, 0.0) != 0.0
        var deviation = generator_kaiming_normal_std(has_gain, o.word(GEN_O_B, 0.0) if has_gain else 0.0, fan_in)
        o.dims(GEN_O_SHAPE3, dims)
        _normal(slot, dims, Float32(0.0), Float32(deviation))


def _input(call: _CallPtr, mut held: List[Float32]) raises -> Int:
    """`_generator_input`: the call's X as C-order float32 words (borrowed when row-major and packed, else copied
    once row by row), refused when empty."""
    var x = call[].x.copy()
    var n = x.rows * x.cols
    if x.data == 0 or n <= 0:
        raise Error("Generator input is empty; at least one element is required")
    if x.dtype != MEMBER_F32:
        raise Error("TypeError: mojolearn core: Generator input must be float32 (the call casts X to float32)")
    if x.stride == x.cols and x.offset == 0:
        return x.data
    held = List[Float32](unsafe_uninit_length=n)
    var src = _F32P(unsafe_from_address=x.data)
    for r in range(x.rows):  # driver-loop: over a strided X's rows (one copy per call)
        for c in range(x.cols):  # small-loop(one row's columns)
            held[r * x.cols + c] = src[x.offset + r * x.stride + c]
    return Int(held.unsafe_ptr())


def _dropout(slot: _SlotPtr, call: _CallPtr) raises:
    """dropout(x, p, offset=0, stream=None): the door's order: p and its scale, x, the stream (the next one when
    None), the key, the draw."""
    var o = _options(call)
    if not o.given():
        raise _missing("dropout", "p")
    var probability = Float32(o.word(GEN_O_DROP_P, 0.0))
    var scale = generator_dropout_scale(probability)
    var held = List[Float32]()
    var source = _input(call, held)
    var stream = _next(slot) if o.word(GEN_O_DROP_STREAM_GIVEN, 0.0) == 0.0 else o.int_word(GEN_O_DROP_STREAM, 0)
    var offset = o.int_word(GEN_O_DROP_OFFSET, 0)
    var rows = call[].x.rows
    var cols = call[].x.cols
    slot[].values = List[Float32](unsafe_uninit_length=rows * cols)
    _emit(Int(slot[].values.unsafe_ptr()), source, rows * cols, GENERATOR_DROPOUT, offset, slot[].seed, stream,
          Float64(probability), Float64(scale))
    _ = len(held)  # read through its address above
    var dims: List[Int] = [rows, cols]
    _shape_words(slot[], dims)
    slot[].words[0] = bitcast[DType.int64](slot[].seed)
    slot[].words[1] = Int64(stream)
    slot[].words[2] = Int64(offset)
    slot[].reals[0] = Float64(probability)
    slot[].reals[1] = Float64(scale)


def _dropout_backward(slot: _SlotPtr, call: _CallPtr) raises:
    """dropout_backward(dy, key): dy admitted, then the key (read by the schema's hook), the draw on the key's
    words."""
    var o = _options(call)
    var held = List[Float32]()
    var source = _input(call, held)
    if not o.given() or o.word(GEN_O_KEY + 6, 0.0) == 0.0:
        raise _missing("dropout_backward", "key")
    var rows = call[].x.rows
    var cols = call[].x.cols
    slot[].values = List[Float32](unsafe_uninit_length=rows * cols)
    _emit(Int(slot[].values.unsafe_ptr()), source, rows * cols, GENERATOR_DROPOUT_BACKWARD,
          o.int_word(GEN_O_KEY + 3, 0), o.bits(GEN_O_KEY), o.int_word(GEN_O_KEY + 2, 0), o.word(GEN_O_KEY + 4, 0.0),
          o.word(GEN_O_KEY + 5, 0.0))
    _ = len(held)  # read through its address above
    var dims: List[Int] = [rows, cols]
    _shape_words(slot[], dims)


def _state_dict(slot: _SlotPtr) raises:
    """`generator_snapshot`: {'seed', 'counter'} after `generator_validate`."""
    gen_state_check(False, slot[].counter)
    slot[].words[0] = bitcast[DType.int64](slot[].seed)
    slot[].words[3] = Int64(slot[].counter)


def _load_state_dict(slot: _SlotPtr, call: _CallPtr) raises:
    """`generator_restore`: the hook read and checked the state (training/generator_schema.mojo gen_state_hook)."""
    var o = _options(call)
    if not o.given() or o.word(GEN_O_STATE + 3, 0.0) == 0.0:
        raise _missing("load_state_dict", "state")
    var counter = o.int_word(GEN_O_STATE + 2, 0)
    gen_state_check(False, counter)  # the hook checked it; one compare keeps a hand-made word list honest
    slot[].seed = o.bits(GEN_O_STATE)
    slot[].counter = counter
    slot[].words[3] = Int64(counter)


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    """NEW from the schema's words (module note): the seed as given (the schema refused what the door refuses, in its
    words), the counter 0."""
    if call[].param_count < GEN_WORDS or not call[].params:
        raise Error("member ABI: an NN_GENERATOR member takes " + String(GEN_WORDS) + " NEW words")
    var w = _Options(call[].params, call[].param_count)
    var kind = Int(w.word(GEN_W_KIND, -1.0))
    if kind != GENERATOR_KIND:
        raise Error("member ABI: unknown NN_GENERATOR member kind " + String(kind))
    var slot = GeneratorSlot()
    slot.seed = w.bits(GEN_W_SEED)
    slot.counter = 0
    call[].state = _mint(slot^)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= GEN_BLOCK_COUNT:
            raise Error("member ABI: an NN_GENERATOR member has " + String(GEN_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == GEN_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    var words_at = Int(slot[].words.unsafe_ptr())
    var reals_at = Int(slot[].reals.unsafe_ptr())
    if block == GEN_BLOCK_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F32)
    elif block == GEN_BLOCK_SHAPE:
        call[].dst = MemberMatrix(Int(slot[].shape.unsafe_ptr()), 1, len(slot[].shape), MEMBER_I64)
    elif block == GEN_BLOCK_SEED:
        call[].dst = MemberMatrix(words_at, 1, 1, MEMBER_I64)
    elif block == GEN_BLOCK_STREAM:
        call[].dst = MemberMatrix(words_at + 8, 1, 1, MEMBER_I64)
    elif block == GEN_BLOCK_OFFSET:
        call[].dst = MemberMatrix(words_at + 16, 1, 1, MEMBER_I64)
    elif block == GEN_BLOCK_P:
        call[].dst = MemberMatrix(reals_at, 1, 1, MEMBER_F64)
    elif block == GEN_BLOCK_SCALE:
        call[].dst = MemberMatrix(reals_at + 8, 1, 1, MEMBER_F64)
    elif block == GEN_BLOCK_COUNTER:
        slot[].words[3] = Int64(slot[].counter)
        call[].dst = MemberMatrix(words_at + 24, 1, 1, MEMBER_I64)
    elif block == MEMBER_BLOCK_SCALARS:
        slot[].scalars[0] = Float64(slot[].counter)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("member ABI: an NN_GENERATOR member has no block " + String(block))
    call[].block = block
    call[].out_cols = GEN_BLOCK_COUNT


def _generator_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: an NN_GENERATOR member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported("Generator", operation)
    var query = call[].block
    if query >= GEN_Q_UNIFORM and query <= GEN_Q_XAVIER_NORMAL:
        _draws(slot, call, query)
    elif query == GEN_Q_DROPOUT:
        _dropout(slot, call)
    elif query == GEN_Q_DROPOUT_BACKWARD:
        _dropout_backward(slot, call)
    elif query == GEN_Q_STATE_DICT:
        _state_dict(slot)
    elif query == GEN_Q_LOAD_STATE_DICT:
        _load_state_dict(slot, call)
    elif query == GEN_Q_NEXT_STREAM:
        slot[].words[1] = Int64(_next(slot))
    else:
        member_unsupported("Generator", operation)
    return 0


def generator_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NN_GENERATOR family (schema `MEMBER_ABI`)."""
    try:
        var word = _generator_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
