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
      its Embedding made with no table): one stream per construction, whose number gives the layer its own 64-bit seed
      (`default_draw_seed`).
A layer whose weights a model file brings (MEMBER_NEW_LOADED) draws nothing. An estimator's fit is not a caller: its
missing seed is the fixed number itself, the same at every fit. A Session counts its own draws (autograd/ops_api.mojo
`OpsSession.draws`) and uses `default_draw_seed` only.

THE STATE is two words: the next stream's number and the thread that draws. One value per process by name
(core/shared_slot.mojo), so the front, the units and a CPU library beside a GPU one count one sequence.

THE ORDER of the draws is the call order of ONE thread. Two threads drawing from one sequence would take its streams in
the order the scheduler ran them, another assignment on another run, so the first thread that draws owns the sequence
and a call from another thread is refused in words that name the way out (a seed or a Generator of its own). A thread
is known by `pthread_self`; an equal word is the same thread or one started after the first ended, whose calls are
ordered too.

THE LOCK. A function call holds the process lock, a layer's construction does not, so the owner's test and the advance
are one step under the slot's own registry lock (core/registry_lock.mojo: a leaf; nothing is called under it). Cost: one
slot lookup and one uncontended lock per unseeded nn.init call or layer construction, nothing per element, nothing for
a call that names its seed or generator.

VERIFY gives each of its tests that may draw a new sequence and puts the caller's back (core/verify_run.mojo
`_lane_digest_run`), so a test's answer does not depend on what the process drew before it, and running verify moves no
draw of the caller."""
from core.device_work_lock import _me  # the calling thread's word (a module every unit already compiles)
from core.registry_lock import RegistryLock, RegistryHold
from core.seed_none import seed_of_none, SEED_NONE_MODEL
from core.shared_slot import SharedSlot
from sequence.xseq_native_common_run import xseq_stream_child_seed


struct DefaultStream(Defaultable, ImplicitlyCopyable, Movable):
    """`next`: the stream the next draw takes. `owner`: the drawing thread's `pthread_self` word, 0 before any draw."""
    var next: Int
    var owner: Int64

    def __init__(out self):
        self.next = 0
        self.owner = 0


struct DefaultStreamSlot(Defaultable, Movable):
    """The process's one sequence and the lock its reads and writes hold."""
    var lock: RegistryLock
    var state: DefaultStream

    def __init__(out self):
        self.lock = RegistryLock()
        self.state = DefaultStream()


comptime _SLOT = SharedSlot[DefaultStreamSlot, "MojolearnDefaultStreamV1", 1]


def default_stream_get() raises -> DefaultStream:
    """The process's sequence as it stands."""
    var slot = _SLOT.get_or_create_ptr()
    var hold = RegistryHold(slot[].lock.at())
    var state = slot[].state
    hold.give()
    return state


def default_stream_put(state: DefaultStream) raises:
    """The process's sequence set to `state`."""
    var slot = _SLOT.get_or_create_ptr()
    var hold = RegistryHold(slot[].lock.at())
    slot[].state = state
    hold.give()


def default_stream_take(count: Int, who: String, missing: String, instead: String) raises -> Int:
    """The first of the next `count` streams of the process's sequence, which moves past them (module note, THE ORDER).
    Another thread than the sequence's is refused and takes nothing: `who` begins the refusal, `missing` is the
    argument not given ("generator=None") and `instead` what to pass."""
    var me = _me()
    var slot = _SLOT.get_or_create_ptr()
    var hold = RegistryHold(slot[].lock.at())
    var owner = slot[].state.owner
    var first = slot[].state.next
    var mine = owner == 0 or owner == me
    if mine:
        slot[].state.owner = me
        slot[].state.next = first + count
    hold.give()
    if not mine:
        raise Error("RuntimeError: " + who + ": " + missing + " draws from one sequence per process, which another "
                    + "thread already uses; the order of draws from two threads would change between runs. Pass "
                    + instead)
    return first


def default_draw_seed(group: Int, index: Int) raises -> UInt64:
    """The 64-bit seed of draw `index` of a sequence with no seed of the caller's: splitmix64 of caller group `group`'s
    fixed seed (core/seed_none.mojo) and the index, so two draws of a sequence share no stream. Host integer
    arithmetic, once per draw."""
    return xseq_stream_child_seed(seed_of_none(group, String("")), index)


def default_stream_layer_seed(who: String, missing: String = "random_state=None",
                              instead: String = "random_state=an integer") raises -> UInt64:
    """The seed of a layer `who` made with none of its own: the process's sequence moves on by one stream. `missing` /
    `instead`: `default_stream_take`'s words. Once per construction."""
    return default_draw_seed(SEED_NONE_MODEL, default_stream_take(1, who, missing, instead))
