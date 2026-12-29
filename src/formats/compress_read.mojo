# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A `.Z` FILE'S BYTES: what compress(1) writes, which AFNI keeps BRIKs in. Written from the method (T. A. Welch, "A Technique for
High-Performance Data Compression", IEEE Computer 17(6), 1984) and the file's layout as public descriptions of it give it; no
source of compress or gzip was read.

THE FILE: 1f 9d, a byte whose low five bits are the most bits a code has (9 to 16) and whose high bit says that the code 256
clears the table, then the codes, each from the low bit of a byte up.
A CODE below 256 is that byte. Every other is a text of the table: each code read after the first adds one, the text of the code
before it and the first byte of its own, numbered from 257 (256 where no code clears). A code may be the one it adds itself.
THE WIDTH is 9 bits, and one more each time the table has a code too large for it, up to the most. Codes are written eight at a
time: where the width changes, and behind a 256, the next code starts at a whole number of eight codes from the last such place.
A file of at most 9 bits widens to 10 once, as compress itself does.

THE TABLE IS THE TEXT: what a code adds lies in the text already written, the text of the code before it and the byte behind it,
so an entry is a place and a length, and a code is one copy.

EVERY READ AND WRITE IS INSIDE ITS BUFFER, whatever the bytes: a code is read where all its bits are in the file, is held to the
codes the table has, and room for its text is taken before a byte is written. The file says neither its text's length nor a sum of
it: one cut short is a shorter text, which the reader of the volume refuses. Serial by nature: a code's meaning depends on every one
before it. Leaf; no state."""
from core.step_words import StepWords
from formats.unpack_room import unpack_room

comptime _Bytes = StepWords[DType.uint8]


def _bad(what: String, why: String) -> Error:
    return Error("OSError: " + what + ": Invalid data stream (compress: " + why + ")")


@always_inline
def _boundary(at: Int, group: Int, width: Int) -> Int:
    """The first bit from `at` on that lies a whole number of eight codes behind the bit `group`."""
    var eight = 8 * width
    return group + (at - group + eight - 1) // eight * eight


def lzw_unpacked(data: List[UInt8], what: String) raises -> List[UInt8]:
    """The bytes a `.Z` file holds (module note); `what` names the file in a refusal."""
    if len(data) < 3:
        if (len(data) < 1 or data[0] == UInt8(0x1F)) and (len(data) < 2 or data[1] == UInt8(0x9D)):
            raise Error("EOFError: Compressed file ended before the end-of-stream marker was reached")
        raise _bad(what, "it does not start as a .Z file does")
    if data[0] != UInt8(0x1F) or data[1] != UInt8(0x9D):
        raise _bad(what, "it does not start as a .Z file does")
    var most = Int(data[2]) & 31
    var clears = Int(data[2]) >= 128
    if most < 9 or most > 16:
        raise _bad(what, "codes of at most " + String(most) + " bits (9 to 16)")
    var first = 257 if clears else 256
    var starts = List[Int](length=1 << most, fill=0)
    var sizes = List[Int](length=1 << most, fill=0)
    var text = List[UInt8]()
    unpack_room(text, 4 * len(data), what)
    var words = _Bytes(text.unsafe_ptr())
    var room = text.capacity()
    var o = 0  # the text written
    var end = 8 * (len(data) - 3)
    var at = 0  # the next code's first bit
    var group = 0  # the bit the codes of this width are counted from
    var width = 9
    var limit = 511  # the largest code of this width
    var free = first  # the code the table adds next
    var last_at = 0  # the text of the code before
    var last = 0
    while True:  # driver-loop: over the codes, each read when the one before it is known
        if free > limit:
            at = _boundary(at, group, width)
            group = at
            width += 1
            limit = 1 << most if width == most else (1 << width) - 1
        if at + width > end:
            break
        var b = 3 + (at >> 3)
        var turn = at & 7
        var code = Int(data[b]) | (Int(data[b + 1]) << 8)
        if turn + width > 16:
            code |= Int(data[b + 2]) << 16
        code = (code >> turn) & ((1 << width) - 1)
        at += width
        if code == 256 and clears:
            at = _boundary(at, group, width)
            group = at
            width = 9
            limit = 511
            free = 256  # (the next code adds one that is never read: 256 clears)
            continue
        var from_at = last_at
        var n = last + 1
        if code < 256:
            n = 1
        elif code < free and last > 0:
            from_at = starts[code]
            n = sizes[code]
        elif code > free or last == 0:
            raise _bad(what, "a code the table does not have yet")
        if n > room - o:
            text.resize(unsafe_uninit_length=o)
            unpack_room(text, n, what)
            words = _Bytes(text.unsafe_ptr())
            room = text.capacity()
        if code < 256:
            words.store(o, UInt8(code))
        else:
            for k in range(n):  # small-loop(one code's text; in order: a code that adds itself reads its own first byte)
                words.store(o + k, words.load(from_at + k))
        if last > 0 and free < 1 << most:
            starts[free] = last_at
            sizes[free] = last + 1
            free += 1
        last_at = o
        last = n
        o += n
    text.resize(unsafe_uninit_length=o)
    return text^
