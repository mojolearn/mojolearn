# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A GENERATOR'S STATE AND ITS STREAM COUNTER (lane w713; moved unchanged out of training/generator_member.mojo): the
slot, its process store and the one step that consumes a stream (`generator_next`), read by the member's methods
(training/generator_member.mojo) and by mojolearn.nn.init's draws from a caller's Generator
(training/nn_init_run.mojo `generator_take_streams`). A leaf: imports only the floor and training/generator_draw_run.mojo,
so the unit that holds nn.init (nntrain) compiles no member, no primitive table and no op executor for it.

SECOND BINARY: compiled into the unit that holds the NN_GENERATOR family and into nntrain, as before the move; the store
is a process slot by name, `MojolearnNnGeneratorMemberStoreV4` (core/member_store.mojo), so both read one table.
"""
from core.member_store import MemberStore
from core.member_state_entry import member_state_find
from core.member_families import MEMBER_FAMILY_NN_GENERATOR
from training.generator_draw_run import generator_stream_next

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct GeneratorSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var seed: UInt64
    var counter: Int
    var values: List[Float32]
    var shape: List[Int64]
    var words: List[Int64]      # [seed bits, stream, offset, counter]
    var reals: List[Float64]    # [p, scale]
    var scalars: List[Float64]  # [counter]
    var seed_now: List[Int64]   # rt4r2-walk: [the seed in use], GEN_BLOCK_SEED_NOW's word (filled at its export)

    def __init__(out self):
        self.seed = 0
        self.counter = 0
        self.values = List[Float32]()
        self.shape = List[Int64]()
        self.words = List[Int64](length=4, fill=Int64(0))
        self.reals = List[Float64](length=2, fill=0.0)
        self.scalars = List[Float64](length=1, fill=0.0)
        self.seed_now = List[Int64](length=1, fill=Int64(0))


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# GeneratorStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V4: the store became MemberStoreTable[GeneratorSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together.
# name V2 with version 2 (lane concurrency, THE RULE); V3 (rt4r2-walk): seed_now
comptime GENERATOR_STORE = MemberStore[GeneratorSlot, "MojolearnNnGeneratorMemberStoreV4", 4, "NN_GENERATOR", _CHUNK, _INDEX_SPAN]
comptime GeneratorSlotPtr = MutPointer[GeneratorSlot, MutUntrackedOrigin]


def generator_next(slot: GeneratorSlotPtr) raises -> Int:
    """The stream id at the counter, the counter advanced."""
    var stream = generator_stream_next(slot[].counter)
    slot[].counter = stream + 1
    return stream


def generator_take_streams(handle: Int, count: Int, mut seed: UInt64, mut first: Int) raises:
    """mojolearn.nn.init's draws from a caller's Generator (lane w682; torch's `generator=`): `count` consecutive
    streams consumed as `count` method draws consume them (`generator_next`: `generator_stream_next`, the counter
    advanced past each), `first` the first of them, `seed` the seed in use. `handle` is the C handle the call was given
    (the schema admitted a Generator of this family); another state is refused. The call holds the process lock and this
    state's own lock (a function given a MEMBER_STATE_LOCKED state: capi `_named_state_locks`), as a method call holds
    its state's. Once per nn.init call: one store lookup, at most two counter steps."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_NN_GENERATOR:
        raise Error("TypeError: generator must be a mojolearn Generator or None")
    var slot = GeneratorSlotPtr(unsafe_from_address=GENERATOR_STORE.lookup(entry[].state))
    seed = slot[].seed
    first = generator_next(slot)
    for _ in range(1, count):  # small-loop(the call's streams: at most two)
        _ = generator_next(slot)
