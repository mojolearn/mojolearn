# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed words of the CausalLM core model (transformer/causal_lm_core.mojo): what its position rule, its state
check and its route rule read, the build's generation counter, and the lease on its kept resident sessions.
"""
from transformer.causal_layer_run import CAUSAL_LAYER_TRANSFORMER, CAUSAL_LAYER_OTHER
from core.shared_slot import SharedSlot
from std.atomic import Atomic, Ordering


struct CausalGenerations(Defaultable, Movable):
    # The process counter of model owner generations (one slot for every
    # image that holds the causal door). Moved from the door
    # (bindings/causal_operation_owner_door.mojo, lane FW-LM1): the same
    # slot name and layout, so every image still shares the one counter.
    var last: Int

    def __init__(out self):
        self.last = 0


comptime CAUSAL_GENERATIONS = SharedSlot[CausalGenerations, "MojolearnCausalGenerationsV1"]


def causal_generation_next() raises -> Int:
    """The next model owner generation word (from 1; 0 means "not built").
    Once per model generation (transformer/causal_lm_core.mojo's build).

    lane lock-audit-c (2026-12-10): ONE atomic add. The CausalLM member is
    MEMBER_GIL_FREE (lane lock-device), so two builds on two threads reach
    this counter with no process lock; the old `last += 1; return last` (a
    plain read-modify-write, "with the GIL held by the caller") could hand
    both the same word, and a state kept for one model would then pass
    `causal_state_admit`'s generation compare on the other. `last` is the
    struct's only field, so the slot's address is the word's; the layout and
    the slot name are unchanged. Same cost as before: one add per build."""
    var counter = CAUSAL_GENERATIONS.get_or_create_ptr()
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(counter))
    return Int(Atomic.fetch_add(word, Int64(1))) + 1


struct CausalModelWords(Copyable, Movable):
    """What is fixed for one build of a model."""

    # The model's layer kind (transformer/causal_layer_run.mojo CAUSAL_LAYER_*).
    var kind: Int
    var layers: Int
    # The model has a position limit (`max_positions` is not None).
    var limited: Bool
    var max_positions: Int
    # The model has a final norm.
    var norm: Bool
    # The head is the packed (int15) plane triple.
    var head_packed: Bool
    # The layers are placed on several devices.
    var parallel: Bool
    # The column has the resident sessions, and its vendor is CUDA.
    var resident: Bool
    var resident_cuda: Bool

    def __init__(out self):
        self.kind = CAUSAL_LAYER_OTHER
        self.layers = 0
        self.limited = False
        self.max_positions = 0
        self.norm = False
        self.head_packed = False
        self.parallel = False
        self.resident = False
        self.resident_cuda = False


def causal_positions_admit(words: CausalModelWords, has_state: Bool, have: Int, capacity: Int, length: Int) raises:
    """The position check of an allocation (`has_state` False, `have` 0) or
    of a forward on a state at `have` tokens with room for `capacity`."""
    if length < 0 or have < 0:
        raise Error("CausalLM: negative sequence position")
    if words.limited and have + length > words.max_positions:
        raise Error("CausalLM: max_tokens or sequence exceeds max_positions")
    if has_state and have + length > capacity:
        raise Error("CausalLM: sequence exceeds allocated state capacity")


def causal_resident_candidate(words: CausalModelWords) -> Bool:
    """The model-only half of the resident forward's admission: a
    Transformer stack with a final norm, the resident entries, and a head
    the resident session takes (a packed head only on CUDA)."""
    if words.kind != CAUSAL_LAYER_TRANSFORMER or not words.norm:
        return False
    if not words.resident:
        return False
    if words.head_packed and not words.resident_cuda:
        return False
    return True


def causal_state_refusals(model: CausalModelWords, same_model: Bool, usable: Bool, state_batch: Int,
                          state_layers: Int, positions: Int, capacity: Int, batch: Int, length: Int) raises:
    """The state check of a forward of `length` tokens for `batch` rows: four
    refusals in their order (transformer/causal_lm_core.mojo
    `causal_core_admit`)."""
    if not same_model:
        raise Error("CausalLM: state belongs to another model")
    if not usable:
        raise Error("CausalLM: state lost after a failed call; reset or restore it")
    if state_batch != batch or state_layers != model.layers:
        raise Error("CausalLM: state batch/layer counts disagree with model and input")
    causal_positions_admit(model, True, positions, capacity, length)


# The resident session lease of one model: ONE word, read and written only
# through the functions below. The bits:
#   CAUSAL_LEASE_BUSY     a holder has the model's kept resident sessions
#                         (a resident forward, a resident generate, a read
#                         that keeps them across its tokens);
#   CAUSAL_LEASE_EXPOSED  `parameters()` handed the live arrays out
#                         (monotonic for the lease's life): nothing is kept
#                         any more, every call opens and closes its own.
# The rule: taking the lease is one compare-and-set (free -> busy). The
# caller that wins uses the model's kept sessions. A caller that loses
# (another holder has them, or the model is exposed) holds no lease: it
# opens a private session set of its own, proceeds, and closes it when
# done; it never takes, loads, closes or republishes the kept sessions.
# Two threads generating on one model both work. No lock is held across a
# forward: the word is the whole test-and-set.
comptime CAUSAL_LEASE_BUSY = 1
comptime CAUSAL_LEASE_EXPOSED = 2

comptime CAUSAL_LEASE_TAKEN = 0
comptime CAUSAL_LEASE_HELD = 1
comptime CAUSAL_LEASE_PRIVATE = 2

comptime CausalLeaseWord = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def causal_lease_load(word: CausalLeaseWord) -> Int:
    """The live lease word."""
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](word))


def causal_lease_take(word: CausalLeaseWord) -> Int:
    """The test-and-set: CAUSAL_LEASE_TAKEN when this caller now holds the
    kept sessions (the word went free -> busy in one step),
    CAUSAL_LEASE_PRIVATE when the model is exposed and CAUSAL_LEASE_HELD
    when another holder has it: in both this caller holds no lease and runs
    on private sessions of its own."""
    var expected = Int64(0)
    if Atomic.compare_exchange[
        success_ordering=Ordering.SEQUENTIAL,
        failure_ordering=Ordering.RELAXED,
    ](word, expected, Int64(CAUSAL_LEASE_BUSY)):
        return CAUSAL_LEASE_TAKEN
    # Exposure is monotonic, so a word seen exposed stays exposed; a word
    # seen busy and not exposed was another holder's at the test.
    if (causal_lease_load(word) & CAUSAL_LEASE_EXPOSED) != 0:
        return CAUSAL_LEASE_PRIVATE
    return CAUSAL_LEASE_HELD


def causal_lease_release(word: CausalLeaseWord) -> Bool:
    """The holder gives the lease back. True when the model was exposed
    while it held (or before): the holder then closes its sessions instead
    of leaving them kept; no taker can reach them, because an exposed word
    is never taken."""
    var exposed = False
    while True:  # driver-loop: compare-and-set retry on the one lease word
        var current = Atomic.load[ordering=Ordering.ACQUIRE](word)
        var expected = current
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, current & ~Int64(CAUSAL_LEASE_BUSY)):
            exposed = (Int(current) & CAUSAL_LEASE_EXPOSED) != 0
            break
    return exposed


def causal_lease_expose(word: CausalLeaseWord) -> Bool:
    """Mark the model exposed. True when the word was free and this caller
    now ALSO holds it busy (it drops the kept sessions and then calls
    `causal_lease_release`); False when a holder is running: that holder
    sees the bit at its next test and at its release, and closes."""
    var held = False
    while True:  # driver-loop: compare-and-set retry on the one lease word
        var current = Atomic.load[ordering=Ordering.ACQUIRE](word)
        var expected = current
        var free = (Int(current) & CAUSAL_LEASE_BUSY) == 0
        var wanted = current | Int64(CAUSAL_LEASE_EXPOSED)
        if free:
            wanted = wanted | Int64(CAUSAL_LEASE_BUSY)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, wanted):
            held = free
            break
    return held
