# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A BZIP2 FILE'S BYTES (lane w1063, 2026-12-30): what Python's bz2.open reads for the `.bz2` files nibabel's and
scikit-learn's readers open. Written from the format (a move-to-front, run-length and Huffman code over the
Burrows-Wheeler transform: M. Burrows and D. J. Wheeler, SRC Research Report 124, 1994; the stream's layout as public
descriptions of it give it); no bzip2 source was read.

THE STREAM, bits from the high end of each byte: "BZh" and a digit 1 .. 9 (blocks of at most that many times 100,000 bytes),
the blocks, then the end word 0x177245385090 and the CRC of the blocks' CRCs, padded to a byte. Another stream may follow;
bytes after a stream that start none are left unread, as Python leaves them; a file that ends inside a stream's first four
bytes, an empty one too, is cut short.
A BLOCK: 0x314159265359, its CRC-32 (polynomial 0x04C11DB7, high bit first), a bit that is 0, the row of the transform its
text starts at (24 bits); which byte values it holds; 2 to 6 Huffman codes and which of them codes each run of 50 symbols; the
symbols: two that spell the length of a run of the front byte, one a place in the move-to-front list, one that ends the block.
The bytes that come out hold every run of 4 equal bytes with the count of the further ones behind it.

REFUSED: a stream cut short (EOFError) or whose words or CRC are wrong (OSError), in Python's words and what was wrong; a
block with the bit set. That one is by design: bzip2 before 0.9.5 wrote such blocks, some of their bytes turned by a table of
512 numbers, and no current tool writes one to hold the table against.

EVERY READ AND WRITE IS INSIDE ITS BUFFER, whatever the bytes. The file is read through `_Bits` alone, which ends at its
last byte. A code's length is held to 1 .. 20 and a run of symbols to a code that was read, so a symbol is one of the block's.
A run's length and the block's bytes are held to the block's most before a byte is appended, and the row the text starts at to
the block's bytes; the successors of the rows are then an arrangement of them. The text's length is counted by the walk that
writes it, and its CRC compared before the memory for it is taken.

IN PARALLEL: where a block starts is known when the one before it is read, so the symbols are read in order; from them on the
blocks are apart, and the transform, the CRC and the runs are undone a block a task, up to _WAVE blocks at a time, of one
stream or of many (a parallel bzip2 writes a stream a block); at most 5 bytes of scratch a byte of a block. Leaf; no state."""
from core.host_parallel import host_parallelize
from core.step_words import StepWords
from formats.unpack_room import unpack_room

comptime _WAVE = 32
#: the bits `_Code.quick` is read by: a longer code word is a symbol met less than once in 2^_QUICK, 2 KB a table
comptime _QUICK = 10
comptime _Bytes = StepWords[DType.uint8]
comptime _Places = StepWords[DType.uint32]
comptime _Counts = StepWords[DType.int64]
comptime _LARGE = "a block larger than the stream states"
comptime _CUT = "EOFError: Compressed file ended before the end-of-stream marker was reached"


def _bad(what: String, why: String) -> Error:
    return Error("OSError: " + what + ": Invalid data stream (bzip2: " + why + ")")


struct _Bits(Movable):
    """The place in the file's bits."""
    var at: Int  # the next byte to take in
    var word: UInt64  # the bits taken in, the last `have` of them unread
    var have: Int

    def __init__(out self, at: Int):
        self.at = at
        self.word = UInt64(0)
        self.have = 0

    @always_inline
    def take(mut self, data: List[UInt8], n: Int) raises -> Int:
        """The next n bits (at most 32)."""
        while self.have < n:  # small-loop(at most five bytes)
            if self.at >= len(data):
                raise Error(_CUT)
            self.word = (self.word << UInt64(8)) | UInt64(data[self.at])
            self.at += 1
            self.have += 8
        self.have -= n
        return Int((self.word >> UInt64(self.have)) & ((UInt64(1) << UInt64(n)) - UInt64(1)))

    @always_inline
    def ahead(mut self, data: List[UInt8]) -> Int:
        """The next _QUICK bits, still unread; -1 where the file ends before them."""
        while self.have < _QUICK:  # small-loop(at most two bytes)
            if self.at >= len(data):
                return -1
            self.word = (self.word << UInt64(8)) | UInt64(data[self.at])
            self.at += 1
            self.have += 8
        return Int((self.word >> UInt64(self.have - _QUICK)) & UInt64((1 << _QUICK) - 1))

    def byte_place(self) -> Int:
        """The first whole unread byte."""
        return self.at - self.have // 8


struct _Code(Copyable, Movable):
    """One Huffman code: of each length, its first code word, how many it has and where they start in `symbols`; and `quick`, for
    every _QUICK bits the symbol whose code word they start with and its length (symbol * 32 + length), 0 where it is longer."""
    var first: List[Int]
    var count: List[Int]
    var start: List[Int]
    var symbols: List[Int]
    var quick: List[UInt16]

    def __init__(out self, lengths: List[Int]):
        self.first = List[Int](length=21, fill=0)
        self.count = List[Int](length=21, fill=0)
        self.start = List[Int](length=21, fill=0)
        self.symbols = List[Int](capacity=len(lengths))
        for s in range(len(lengths)):  # small-loop(at most 258 symbols)
            self.count[lengths[s]] += 1
        var word = 0
        for n in range(1, 21):  # small-loop(the code lengths)
            self.first[n] = word
            self.start[n] = len(self.symbols)
            for s in range(len(lengths)):  # small-loop(at most 258 symbols)
                if lengths[s] == n:
                    self.symbols.append(s)
            word = (word + self.count[n]) << 1
        self.quick = List[UInt16](length=1 << _QUICK, fill=UInt16(0))
        for n in range(1, _QUICK + 1):  # small-loop(the short code lengths)
            var each = 1 << (_QUICK - n)
            for k in range(self.count[n]):  # small-loop(at most 258 symbols)
                var at = (self.first[n] + k) * each
                if at >= 1 << _QUICK:
                    break  # (lengths that are no code: a word of more than n bits is never met)
                var held = UInt16(self.symbols[self.start[n] + k] * 32 + n)
                for e in range(at, at + each):  # small-loop(the bits behind the word)
                    self.quick[e] = held

    @always_inline
    def next(self, data: List[UInt8], mut bits: _Bits, what: String) raises -> Int:
        """The next symbol: one read of `quick`, or a bit at a time for a longer code word and at the file's end."""
        var ahead = bits.ahead(data)
        if ahead >= 0:
            var held = Int(self.quick[ahead])
            if held != 0:
                bits.have -= held & 31
                return held >> 5
        var word = 0
        for n in range(1, 21):  # small-loop(the code lengths)
            word = (word << 1) | bits.take(data, 1)
            var place = word - self.first[n]
            if place >= 0 and place < self.count[n]:
                return self.symbols[self.start[n] + place]
        raise _bad(what, "bits that are no symbol of the block's code")


def _crc_table() -> List[UInt32]:
    var table = List[UInt32](capacity=256)
    for b in range(256):  # small-loop(256)
        var c = UInt32(b) << UInt32(24)
        for _ in range(8):  # small-loop(8)
            c = (c << UInt32(1)) ^ (UInt32(0x04C11DB7) if (c >> UInt32(31)) != UInt32(0) else UInt32(0))
        table.append(c)
    return table^


@always_inline
def _crc_step(table: List[UInt32], crc: UInt32, value: Int) -> UInt32:
    return (crc << UInt32(8)) ^ table[Int(crc >> UInt32(24)) ^ value]


def _symbols(data: List[UInt8], mut bits: _Bits, most: Int, what: String, mut places: List[UInt32]) raises:
    """One block's transformed bytes appended to `places`, at most `most` of them."""
    var order = List[UInt32](capacity=256)  # the move-to-front list
    var pages = bits.take(data, 16)
    for i in range(16):  # small-loop(16)
        if (pages >> (15 - i)) & 1 == 1:
            var page = bits.take(data, 16)
            for j in range(16):  # small-loop(16)
                if (page >> (15 - j)) & 1 == 1:
                    order.append(UInt32(16 * i + j))
    var groups = bits.take(data, 3)
    var runs = bits.take(data, 15)
    if len(order) == 0 or groups < 2 or groups > 6 or runs < 1:
        raise _bad(what, "a block without a byte value, or with other than 2 to 6 codes")
    var recent = List[Int](capacity=6)
    for g in range(groups):  # small-loop(at most 6)
        recent.append(g)
    var chosen = List[Int](capacity=runs)
    for _ in range(runs):  # (at most 32,767 by its 15 bits)
        var j = 0
        while bits.take(data, 1) == 1:  # small-loop(at most 6)
            j += 1
            if j >= groups:
                raise _bad(what, "a run of symbols in a code the block does not have")
        var g = recent[j]
        while j > 0:  # small-loop(at most 6)
            recent[j] = recent[j - 1]
            j -= 1
        recent[0] = g
        chosen.append(g)
    var end = len(order) + 1
    var codes = List[_Code](capacity=groups)
    for _ in range(groups):  # small-loop(at most 6)
        var lengths = List[Int](capacity=end + 1)
        var n = bits.take(data, 5)
        for _s in range(end + 1):  # small-loop(at most 258 symbols)
            while True:  # (ends: each turn moves the length by one inside 1 .. 20, and the file's bits run out)
                if n < 1 or n > 20:
                    raise _bad(what, "a code word of other than 1 to 20 bits")
                if bits.take(data, 1) == 0:
                    break
                n += 1 if bits.take(data, 1) == 0 else -1
            lengths.append(n)
        codes.append(_Code(lengths))
    var begin = len(places)
    var run = 0
    var weight = 1
    var turn = 0
    var left = 0
    var g = 0
    while True:  # serial by nature: a symbol's place in the bits is known when the one before it is read
        if left == 0:
            if turn >= len(chosen):
                raise _bad(what, "a block without its end")
            g = chosen[turn]
            turn += 1
            left = 50
        left -= 1
        var s = codes[g].next(data, bits, what)
        if s <= 1:  # a digit, 1 or 2, of the run's length in the base 2
            if weight > most:
                raise _bad(what, _LARGE)
            run += (s + 1) * weight
            weight *= 2
            continue
        if run > 0:
            if len(places) - begin + run > most:
                raise _bad(what, _LARGE)
            places.resize(len(places) + run, order[0])
            run = 0
        weight = 1
        if s == end:
            break
        if len(places) - begin >= most:
            raise _bad(what, _LARGE)
        var k = s - 1
        var value = order[k]
        while k > 0:  # small-loop(the move-to-front list)
            order[k] = order[k - 1]
            k -= 1
        order[0] = value
        places.append(value)


def _texts(mut places: List[UInt32], starts: List[Int], origins: List[Int], wanted: List[UInt32], table: List[UInt32], what: String,
           mut dst: List[UInt8]) raises:
    """The blocks' texts appended to `dst`: block b is places[starts[b] .. starts[b + 1]]. Two passes of a task a block: the
    transform undone with the text's length and CRC, then the text written where the lengths place it."""
    var blocks = len(origins)
    if blocks == 0:
        return
    var turned = List[UInt8](length=len(places), fill=UInt8(0))
    var sizes = List[Int64](length=blocks, fill=Int64(0))
    var sums = List[UInt32](length=blocks, fill=UInt32(0))
    var place = _Places(places.unsafe_ptr())
    var byte = _Bytes(turned.unsafe_ptr())
    var size_of = _Counts(sizes.unsafe_ptr())
    var sum_of = _Places(sums.unsafe_ptr())

    def undo(b: Int) {imm place, imm byte, imm size_of, imm sum_of, imm starts, imm origins, imm table}:
        var lo = starts[b]
        var n = starts[b + 1] - lo
        # the place of a value's first row among the sorted ones, then each row's successor behind its value's byte
        var next = List[Int](length=257, fill=0)
        for i in range(n):
            next[Int(place.load(lo + i) & UInt32(255)) + 1] += 1
        for v in range(1, 257):
            next[v] += next[v - 1]
        for i in range(n):
            var v = Int(place.load(lo + i) & UInt32(255))
            var row = lo + next[v]
            next[v] += 1
            place.store(row, place.load(row) | (UInt32(i) << UInt32(8)))
        var at = Int(place.load(lo + origins[b]) >> UInt32(8))
        var crc = UInt32(0xFFFFFFFF)
        var size = 0
        var last = -1
        var same = 0
        for i in range(n):
            var word = place.load(lo + at)
            var v = Int(word & UInt32(255))
            at = Int(word >> UInt32(8))
            byte.store(lo + i, UInt8(v))
            if same == 4:  # the count of the run's further bytes
                for _ in range(v):
                    crc = _crc_step(table, crc, last)
                size += v
                same = 0
                last = -1
            else:
                same = same + 1 if v == last else 1
                last = v
                crc = _crc_step(table, crc, v)
                size += 1
        size_of.store(b, Int64(size))
        sum_of.store(b, ~crc)

    host_parallelize(undo, blocks)
    var begins = List[Int](capacity=blocks)
    var total = len(dst)
    for b in range(blocks):  # small-loop(at most _WAVE)
        if sums[b] != wanted[b]:
            raise _bad(what, "a block's CRC is not its text's")
        begins.append(total)
        total += Int(sizes[b])
    # (doubled: a wave of a long file does not move all the text before it; 40 bytes can stand for 45 MB, so the system is asked)
    unpack_room(dst, total - len(dst), what)
    dst.resize(unsafe_uninit_length=total)  # every byte is written below
    var text = _Bytes(dst.unsafe_ptr())

    def write(b: Int) {imm byte, imm text, imm starts, imm begins}:
        var to = begins[b]
        var last = -1
        var same = 0
        for i in range(starts[b], starts[b + 1]):
            var v = Int(byte.load(i))
            if same == 4:
                for _ in range(v):
                    text.store(to, UInt8(last))
                    to += 1
                same = 0
                last = -1
            else:
                same = same + 1 if v == last else 1
                last = v
                text.store(to, UInt8(v))
                to += 1

    host_parallelize(write, blocks)
    _ = len(turned)  # read and written through their words above
    _ = len(sizes)
    _ = len(sums)
    _ = len(places)


def _stream_at(data: List[UInt8], at: Int) -> Bool:
    return (len(data) - at >= 4 and data[at] == UInt8(66) and data[at + 1] == UInt8(90) and data[at + 2] == UInt8(104)
            and data[at + 3] >= UInt8(49) and data[at + 3] <= UInt8(57))


def _stream_cut(data: List[UInt8], at: Int) -> Bool:
    """The file ends at `at` or inside the four bytes a stream there would start with."""
    var left = len(data) - at
    return (left < 4 and (left < 1 or data[at] == UInt8(66)) and (left < 2 or data[at + 1] == UInt8(90))
            and (left < 3 or data[at + 2] == UInt8(104)))


struct _Blocks(Movable):
    """The blocks read whose texts are not yet written, at most _WAVE of them, of one stream or of several: `_texts`' words."""
    var places: List[UInt32]
    var starts: List[Int]
    var origins: List[Int]
    var wanted: List[UInt32]

    def __init__(out self):
        self.places = List[UInt32]()
        self.starts = [0]
        self.origins = List[Int]()
        self.wanted = List[UInt32]()

    def write(mut self, table: List[UInt32], what: String, mut dst: List[UInt8]) raises:
        """Their texts appended to `dst`, and none left; the lists keep their memory for the next ones."""
        _texts(self.places, self.starts, self.origins, self.wanted, table, what, dst)
        self.places.clear()
        self.starts.clear()
        self.starts.append(0)
        self.origins.clear()
        self.wanted.clear()


def _stream(data: List[UInt8], at: Int, table: List[UInt32], what: String, mut blocks: _Blocks, mut dst: List[UInt8]) raises -> Int:
    """The blocks of the stream at byte `at` into `blocks`, written to `dst` whenever _WAVE of them are held; the byte after
    the stream."""
    var bits = _Bits(at + 4)
    var most = 100000 * (Int(data[at + 3]) - 48)
    var folded = UInt32(0)
    while True:  # driver-loop: over the stream's blocks, read in order
        var high = bits.take(data, 24)
        var low = bits.take(data, 24)
        if high == 0x177245 and low == 0x385090:
            break
        if high != 0x314159 or low != 0x265359:
            raise _bad(what, "neither a block nor the stream's end where one must be")
        var wanted = UInt32(bits.take(data, 32))
        folded = ((folded << UInt32(1)) | (folded >> UInt32(31))) ^ wanted
        if bits.take(data, 1) != 0:
            raise Error("NotImplementedError: " + what + " holds a randomised block, written by bzip2 before 0.9.5; recompress "
                + "it with a current bzip2")
        var origin = bits.take(data, 24)
        _symbols(data, bits, most, what, blocks.places)
        if origin >= len(blocks.places) - blocks.starts[len(blocks.starts) - 1]:
            raise _bad(what, "a text that starts at a row past its block's")
        blocks.origins.append(origin)
        blocks.wanted.append(wanted)
        blocks.starts.append(len(blocks.places))
        if len(blocks.origins) == _WAVE:
            blocks.write(table, what, dst)
    if UInt32(bits.take(data, 32)) != folded:
        raise _bad(what, "the stream's CRC is not its blocks'")
    return bits.byte_place()


def bz2_unpacked(data: List[UInt8], what: String) raises -> List[UInt8]:
    """The bytes a bzip2 file holds, its streams end to end (module note); `what` names the file in a refusal."""
    if not _stream_at(data, 0) and not _stream_cut(data, 0):
        raise _bad(what, "it does not start as a bzip2 file does")
    var table = _crc_table()
    var unpacked = List[UInt8]()
    var blocks = _Blocks()
    var at = 0
    while _stream_at(data, at):  # driver-loop: over the file's streams
        at = _stream(data, at, table, what, blocks, unpacked)
    if at == 0 or (at < len(data) and _stream_cut(data, at)):
        raise Error(_CUT)
    blocks.write(table, what, unpacked)
    return unpacked^
