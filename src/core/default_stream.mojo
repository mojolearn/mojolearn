# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROCESS'S DEFAULT GENERATOR of mojolearn.nn.init (lane w710a, 2026-12-22): what `generator=None` draws from
(training/nn_init_run.mojo `NnInitStream.take`). PyTorch's default generator moves on between calls, so two layers of
one shape start with different weights; this one does too, from the fixed seed of core/seed_none.mojo (SEED_NONE_MODEL)
instead of a seed that differs between runs: a program's unseeded initialisations are the draws of ONE Generator(0)
given to each of them in turn, the same on every run and every vendor.

THE STATE is two words: the next stream's number and the thread that draws. One value per process by name
(core/shared_slot.mojo), so the front, the units and a CPU library beside a GPU one count one sequence.

THE ORDER of the draws is the call order of ONE thread. Two threads drawing from one sequence would take its streams in
the order the scheduler ran them, another assignment on another run, so the first thread that draws owns the sequence
and a call from another thread is refused in words that name the way out (a Generator of its own). A thread is known by
`pthread_self`; an equal word is the same thread or one started after the first ended, whose calls are ordered too.

NO LOCK AND NO ATOMIC: every function call holds the process lock from its admission to its result
(core/function_route.mojo `function_run`, core/process_lock.mojo), so a read and the write after it are one step.
Cost: one slot lookup to read and one to write per unseeded nn.init call (once per tensor), nothing per element.

VERIFY gives each of its tests a new sequence and puts the caller's back (core/verify_run.mojo `_lane_digest_run`), so a
test's answer does not depend on what the process drew before it, and running verify moves no draw of the caller."""
from core.device_work_lock import _me  # the calling thread's word (a module every unit already compiles)
from core.shared_slot import SharedSlot


struct DefaultStream(Defaultable, ImplicitlyCopyable, Movable):
    """`next`: the stream the next draw takes. `owner`: the drawing thread's `pthread_self` word, 0 before any draw."""
    var next: Int
    var owner: Int64

    def __init__(out self):
        self.next = 0
        self.owner = 0


comptime _SLOT = SharedSlot[DefaultStream, "MojolearnNnInitDefaultStreamV1", 1]


def default_stream_get() raises -> DefaultStream:
    """The process's sequence as it stands (the caller holds the process lock: module note)."""
    return _SLOT.get_or_create_ptr()[]


def default_stream_put(state: DefaultStream) raises:
    """The process's sequence set to `state` (the caller holds the process lock)."""
    _SLOT.get_or_create_ptr()[] = state


def default_stream_admit(mut state: DefaultStream, who: String) raises:
    """`state` owned by the calling thread (module note, THE ORDER): taken when nobody drew yet, refused when another
    thread did. `who` begins the refusal."""
    var me = _me()
    if state.owner == 0:
        state.owner = me
    elif state.owner != me:
        raise Error("RuntimeError: " + who + ": generator=None draws from one sequence per process, which another "
                    + "thread already uses; the order of draws from two threads would change between runs. Pass "
                    + "generator=Generator(seed), one per thread")
