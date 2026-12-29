# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LZF CODE of an HDF5 chunk (h5py's `compression='lzf'`, filter 32000), read and written from the format's public
description; no LZF source was read.

THE FORM: operations end to end, each led by a byte c.
  c < 32          the c + 1 bytes behind it are the text's
  c >= 32         a copy of text already written: its length is (c >> 5) + 2, and where c >> 5 is 7 the next byte is added to
                  it (3 to 264 bytes); its distance back is (c & 31) * 256 + the next byte + 1 (1 to 8192). The copy may reach
                  into itself: it is taken byte by byte.

EVERY READ AND WRITE IS INSIDE ITS BUFFER, whatever the bytes: an operation is held to the bytes left of the code, to the room
left of the text and to the text already written before a byte of it is moved.

The writer is ours: the last place of each 3 bytes met, by a hash, and the longest copy from there. The same bytes give the
same code on every host. Leaf; no state."""
from core.step_words import StepWords

comptime LzfBytes = StepWords[DType.uint8]
comptime _HASH_BITS = 13
#: the entries of the writer's table of places (one table a worker, cleared for each chunk)
comptime LZF_PLACES = 1 << _HASH_BITS
comptime _FAR = 8192
comptime _LONG = 264
#: the most text one byte of the code can stand for: 264 bytes from 3
comptime LZF_RATIO = 88


def _cut() -> Error:
    return Error("holds a corrupt LZF stream (it ends inside an operation)")


def lzf_decoded(src: LzfBytes, count: Int, dst: LzfBytes, room: Int) raises -> Int:
    """The text of the `count` bytes of code at `src` written to `dst`, which holds `room` bytes; the text's length."""
    var i = 0
    var o = 0
    while i < count:  # serial by nature: an operation's place is known when the one before it is read
        var c = Int(src.load(i))
        i += 1
        if c < 32:
            var n = c + 1
            if n > count - i:
                raise _cut()
            if n > room - o:
                raise Error("holds a corrupt LZF stream (more text than a chunk)")
            for k in range(n):  # small-loop(at most 32 bytes)
                dst.store(o + k, src.load(i + k))
            i += n
            o += n
            continue
        var n = (c >> 5) + 2
        if n == 9:
            if i >= count:
                raise _cut()
            n += Int(src.load(i))
            i += 1
        if i >= count:
            raise _cut()
        var from_at = o - (((c & 31) << 8) + Int(src.load(i)) + 1)
        i += 1
        if from_at < 0:
            raise Error("holds a corrupt LZF stream (a copy from before the text)")
        if n > room - o:
            raise Error("holds a corrupt LZF stream (more text than a chunk)")
        for k in range(n):  # small-loop(at most 264 bytes; in order: the copy may reach into itself)
            dst.store(o + k, dst.load(from_at + k))
        o += n
    return o


def _plain(src: LzfBytes, begin: Int, end: Int, dst: LzfBytes, at: Int, room: Int) -> Int:
    """Text bytes begin ..< end written as they are, at most 32 an operation; the place after them, -1 without the room."""
    var i = begin
    var o = at
    while i < end:  # small-loop(the bytes between two copies)
        var n = min(end - i, 32)
        if n + 1 > room - o:
            return -1
        dst.store(o, UInt8(n - 1))
        for k in range(n):  # small-loop(at most 32 bytes)
            dst.store(o + 1 + k, src.load(i + k))
        o += n + 1
        i += n
    return o


def lzf_encoded(src: LzfBytes, count: Int, dst: LzfBytes, room: Int, mut places: List[Int32]) -> Int:
    """The code of the `count` bytes at `src` written to `dst`, which holds `room` bytes; its length, 0 where it does not fit.
    `places`: LZF_PLACES words, whatever they hold."""
    for h in range(LZF_PLACES):
        places[h] = Int32(-1)
    var i = 0
    var o = 0
    var plain = 0  # the first byte not yet written
    while i + 2 < count:  # serial by nature: where a copy ends says where the next is looked for
        var a = src.load(i)
        var b = src.load(i + 1)
        var c = src.load(i + 2)
        var word = UInt32(a) | (UInt32(b) << UInt32(8)) | (UInt32(c) << UInt32(16))
        var h = Int((word * UInt32(2654435761)) >> UInt32(32 - _HASH_BITS))
        var was = Int(places[h])
        places[h] = Int32(i)
        if was < 0 or i - was > _FAR or src.load(was) != a or src.load(was + 1) != b or src.load(was + 2) != c:
            i += 1
            continue
        o = _plain(src, plain, i, dst, o, room)
        if o < 0 or room - o < 3:
            return 0
        var most = min(count - i, _LONG)
        var n = 3
        while n < most and src.load(was + n) == src.load(i + n):  # small-loop(at most 264 bytes)
            n += 1
        var back = i - was - 1
        if n < 9:
            dst.store(o, UInt8(((n - 2) << 5) | (back >> 8)))
            o += 1
        else:
            dst.store(o, UInt8((7 << 5) | (back >> 8)))
            dst.store(o + 1, UInt8(n - 9))
            o += 2
        dst.store(o, UInt8(back & 255))
        o += 1
        i += n
        plain = i
    o = _plain(src, plain, count, dst, o, room)
    return max(o, 0)
