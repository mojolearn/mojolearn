# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Room for a text whose length its packed form does not say, asked of the system before it is taken (core/memory_room.mojo): a
few bytes can stand for more than a machine holds, which is an error to answer, not an end of the process. Leaf; no state."""
from core.memory_room import memory_room


def unpack_room(mut dst: List[UInt8], more: Int, what: String) raises:
    """`dst` with room for `more` bytes behind its length: doubled, or what is asked where the system will not double it. Its
    bytes may move."""
    var want = len(dst) + more
    if want <= dst.capacity():
        return
    var twice = max(want, 2 * dst.capacity())
    if not memory_room(twice):
        twice = want
        if not memory_room(want):
            raise Error("MemoryError: " + what + ": unable to allocate " + String(want) + " bytes for its unpacked text")
    dst.reserve(twice)
