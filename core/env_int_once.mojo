# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN INTEGER ENVIRONMENT LEVER READ ONCE PER PROCESS (lane loop-calls, 2026-12-02).

For check levers that a hot loop consulted with `String(getenv(...))` at every
launch (gbdt/methods/pointwise_kernels.mojo `MOJOLEARN_PW_INT_SLOTS_FORCE`: an
environ scan and a heap string per histogram launch, per level, per tree).
`env_int_once[slot](name, unset)` reads the variable the first time any thread
of the process asks and never again: the lever is set in the environment of
the process a check starts, never inside a running process (the
core/device_plan.mojo `_env_once` rule). The value lives in the process-wide
slot `slot` (core/shared_slot.mojo), so every binding of the process agrees.
Two threads racing on the first read store the same words; the state word is
published last with a release store.
"""
from std.atomic import Atomic, Ordering
from std.os import getenv

from core.shared_slot import SharedSlot

comptime _UNREAD = 0
comptime _READ = 1


struct _EnvIntOnce(Defaultable, Movable):
    # words[0]: _UNREAD / _READ; words[1]: 1 when the text parsed as an
    # integer; words[2]: that integer. Sized once, never resized.
    var words: List[Int64]

    def __init__(out self):
        self.words = List[Int64](length=3, fill=Int64(0))


def env_int_once[slot: StaticString](name: String, unset: Int) -> Int:
    """The integer value of environment variable `name`, read once per
    process; `unset` when it is empty, absent or not an integer (the old
    `Int(String(getenv(name)))` under `try`, whose failure kept the default)."""
    try:
        var box = SharedSlot[_EnvIntOnce, slot, 1].get_or_create_ptr()
        var words = rebind[MutPointer[Int64, MutUntrackedOrigin]](box[].words.unsafe_ptr())
        if Atomic.load[ordering=Ordering.ACQUIRE](words) != Int64(_READ):
            var text = String(getenv(name))
            var parsed = Int64(0)
            var value = Int64(0)
            if text != "":
                try:
                    value = Int64(Int(text))
                    parsed = Int64(1)
                except:
                    pass
            words[1] = parsed
            words[2] = value
            Atomic.store[ordering=Ordering.RELEASE](words, Int64(_READ))
        if words[1] == Int64(1):
            return Int(words[2])
        return unset
    except:
        return unset
