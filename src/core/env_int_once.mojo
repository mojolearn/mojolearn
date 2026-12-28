# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ENVIRONMENT SWITCHES READ ONCE PER PROCESS (lane loop-calls, 2026-12-02).

`env_int_once` (an integer lever), `env_is_once` (a switch compared with one
value) and `env_text_once` (the raw text) read their variable the first time
any thread of the process asks and never again. Route switches the UNPACK
doors consulted with `String(getenv(...).strip())` at every public call
(MOJOLEARN_XPREP_PROFILE, MOJOLEARN_XPREP_R3_OFF, ...)
use them: tests and A/B tools set a switch in the environment of the process
they start (python/mojolearn/tests/_fresh_env.py), never inside a running
process (AGENTS.md: verify and its tools never steer the product).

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

from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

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
            words[unsafe_offset=1] = parsed
            words[unsafe_offset=2] = value
            Atomic.store[ordering=Ordering.RELEASE](words, Int64(_READ))
        if words[unsafe_offset=1] == Int64(1):
            return Int(words[unsafe_offset=2])
        return unset
    except:
        return unset


def env_is_once[slot: StaticString](name: String, value: StaticString, strip: Bool) -> Bool:
    """Whether environment variable `name` (unset reads as "") equals
    `value`, its text stripped of surrounding whitespace first when `strip`;
    read once per process. Every caller of one `slot` passes the same
    `name`, `value` and `strip`. The old forms map as:
    `String(getenv(X, "1").strip()) != "0"` -> `not env_is_once[..](X, "0", True)`;
    `getenv(X, "0") == "1"` and `getenv(X) == "1"` -> `env_is_once[..](X, "1", False)`."""
    try:
        var box = SharedSlot[_EnvIntOnce, slot, 1].get_or_create_ptr()
        var words = rebind[MutPointer[Int64, MutUntrackedOrigin]](box[].words.unsafe_ptr())
        if Atomic.load[ordering=Ordering.ACQUIRE](words) != Int64(_READ):
            var text = String(getenv(name))
            if strip:
                var stripped = String(text.strip())
                text = stripped^
            words[unsafe_offset=1] = Int64(1) if text == String(value) else Int64(0)
            Atomic.store[ordering=Ordering.RELEASE](words, Int64(_READ))
        return words[unsafe_offset=1] == Int64(1)
    except:
        return String(getenv(name)) == String(value)


struct _EnvTextOnce(Defaultable, Movable):
    # words[0]: _UNREAD / _READ (published last); words[1]: the fill lock.
    var words: List[Int64]
    var text: String

    def __init__(out self):
        self.words = List[Int64](length=2, fill=Int64(0))
        self.text = String("")


def env_text_once[slot: StaticString](name: String) -> String:
    """The text of environment variable `name` ("" when unset), read once
    per process. For a switch whose text is parsed (a name list); a test of
    one value takes `env_is_once`, which copies nothing."""
    try:
        var box = SharedSlot[_EnvTextOnce, slot, 1].get_or_create_ptr()
        var words = rebind[MutPointer[Int64, MutUntrackedOrigin]](box[].words.unsafe_ptr())
        if Atomic.load[ordering=Ordering.ACQUIRE](words) != Int64(_READ):
            shared_slot_lock(words.unsafe_offset(1))
            if words[unsafe_offset=0] != Int64(_READ):
                box[].text = String(getenv(name))
                Atomic.store[ordering=Ordering.RELEASE](words, Int64(_READ))
            shared_slot_unlock(words.unsafe_offset(1))
        return box[].text.copy()
    except:
        return String(getenv(name))
