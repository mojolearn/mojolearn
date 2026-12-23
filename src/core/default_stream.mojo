# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROCESS'S DEFAULT GENERATOR (lane w710a, 2026-12-22; the layers: lane w714): what a draw takes its numbers from
when the caller names no seed and no generator. PyTorch's default generator moves on between calls, so two layers of
one shape start with different weights; this one does too, from the fixed seed of core/seed_none.mojo instead of a seed
that differs between runs: a program's unseeded draws are the same on every run and every vendor.

WHO DRAWS, in one sequence, in the order of the calls:
  `mojolearn.nn.init` with generator=None (training/nn_init_run.mojo `NnInitStream.take`): the call's `count` streams of
      ONE Generator(0);
  a layer made on its own with random_state=None (`default_stream_layer_seed`: Conv1d, Conv2d, BasicBlock and Dropout2d
      in x_cnn/nn_cnn_layer_member.mojo; GCNConv, SAGEConv and MoEBlock in sequence/nn_graph_layer_member.mojo, and
      its Embedding made with no table): one stream per construction, whose number gives the layer its own 64-bit seed.
So one more unseeded layer or nn.init call moves every later one, as in PyTorch. A layer whose weights a model file
brings (MEMBER_NEW_LOADED) draws nothing. An estimator's fit is not a caller: its missing seed is the fixed number
itself, the same at every fit. A Session does not read this sequence: it counts its own draws (autograd/ops_api.mojo
`OpsSession.draws`; the seed of one: core/seed_none.mojo SESSION_DRAW_SEED_HIGH).

THE STATE is one word: the next stream's number. One value per process by name (core/shared_slot.mojo), so the front,
the units and a CPU library beside a GPU one count one sequence.

THE ORDER of the draws is the order the calls take the lock (lane w714a), whatever thread each call is on: a program
whose calls follow one another draws the same on every run, a goroutine that moves between OS threads included. Threads
that draw AT THE SAME TIME each get a stream of their own, no two the same, and which thread gets which is the order
the program's own scheduling gives, as with PyTorch's default generator: such a program passes seeds or Generators.
(The first drawing thread owned the sequence before and another was refused: it refused correct Go programs.)

THE LOCK. A function call holds the process lock, a layer's construction does not, so the read and the advance are one
step under the slot's own registry lock (core/registry_lock.mojo: a leaf; nothing is called under it). Cost: one slot
lookup and one uncontended lock per unseeded nn.init call or layer construction, nothing per element, nothing for a
call that names its seed or generator, nothing for a load.

VERIFY gives each of its tests that may draw a new sequence and puts the caller's back (core/verify_run.mojo
`_lane_digest_run`), so a test's answer does not depend on what the process drew before it, and running verify moves no
draw of the caller."""
from core.registry_lock import RegistryLock, RegistryHold
from core.seed_none import seed_of_none, SEED_NONE_MODEL
from core.shared_slot import SharedSlot
from sequence.xseq_native_common_run import xseq_stream_child_seed


struct DefaultStreamSlot(Defaultable, Movable):
    """The process's one sequence (`next`: the stream the next draw takes) and the lock its reads and writes hold."""
    var lock: RegistryLock
    var next: Int

    def __init__(out self):
        self.lock = RegistryLock()
        self.next = 0


comptime _SLOT = SharedSlot[DefaultStreamSlot, "MojolearnDefaultStreamV1", 1]


def default_stream_get() raises -> Int:
    """The stream the process's next draw takes."""
    var slot = _SLOT.get_or_create_ptr()
    var hold = RegistryHold(slot[].lock.at())
    var next = slot[].next
    hold.give()
    return next


def default_stream_put(next: Int) raises:
    """The process's sequence set to stream `next` (0: a new sequence)."""
    var slot = _SLOT.get_or_create_ptr()
    var hold = RegistryHold(slot[].lock.at())
    slot[].next = next
    hold.give()


def default_stream_take(count: Int) raises -> Int:
    """The first of the next `count` streams of the process's sequence, which moves past them (module note, THE
    ORDER)."""
    var slot = _SLOT.get_or_create_ptr()
    var hold = RegistryHold(slot[].lock.at())
    var first = slot[].next
    slot[].next = first + count
    hold.give()
    return first


def default_stream_layer_seed() raises -> UInt64:
    """The seed of a layer made with none of its own: the process's sequence moves on by one stream, and the seed is
    splitmix64 of the model group's fixed seed (core/seed_none.mojo) and that stream's number, so two layers share no
    stream. Host integer arithmetic, once per construction."""
    return xseq_stream_child_seed(seed_of_none(SEED_NONE_MODEL, String("")), default_stream_take(1))
