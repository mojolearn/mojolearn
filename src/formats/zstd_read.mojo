# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A ZSTANDARD FILE'S BYTES: what Python's compression.zstd reads for the `.zst` volumes nibabel's opener opens. Written from
RFC 8878, "Zstandard Compression and the 'application/zstd' Media Type" (its sections are named below); no zstd source was read.

THE FILE (3.1): frames end to end; a skippable frame (184D2A50 to 184D2A5F and a length) is passed over. A frame is its magic
number FD2FB528, a header, blocks, and where the header says so the low 32 bits of the XXH64 of its text. A block is a copy, one
byte many times, or compressed: its literals (3.1.1.3.1: a copy, one byte many times, or a Huffman code in one or four streams,
its tree new or the last block's), then its sequences (3.1.1.3.2), each a number of literals to copy, and a length and a distance
of text already written to copy, three symbols of three FSE codes, whose tables are the RFC's, new, one symbol, or the last
block's. A distance may be one of the last three (3.1.1.5).
A BIT STREAM is written forward and read backward (4.1): its last byte's highest set bit ends it, and the bits below that are
read from the high end down.

EVERY READ AND WRITE IS INSIDE ITS BUFFER, whatever the bytes. The frames' and blocks' places are walked first, each held to the
file's end, so a block is read inside its own bytes: a header's bytes are held to them before they are read, and a bit stream
(`_Back`) answers zeros past its start and is refused where it did not end there. A table's symbols are held to the symbols its
code can have, a tree's lengths to 11 bits. A block's text is held to its 128 KiB before a byte is written, a distance to the
frame's text, a sequence's literals to the block's.

REFUSED: a file cut short (EOFError); a frame that needs a dictionary; what the RFC calls corrupt, and a text whose length or
checksum is not the header's.

IN PARALLEL: the frames are apart (a parallel writer writes many), a task each. A frame's blocks need the text and the tables of
the ones before them, and are read in order; every symbol is one read of a table. Leaf; no state."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.step_words import StepWords
from formats.unpack_room import unpack_room

comptime _Bytes = StepWords[DType.uint8]
comptime _MAGIC = 0xFD2FB528
#: the most text a block has (3.1.1.2.4)
comptime _BLOCK = 131072


def _cut() -> Error:
    return Error("EOFError: Compressed file ended before the end-of-stream marker was reached")


def _bad(why: String) -> Error:
    return Error("ValueError: Unable to decompress Zstandard data: " + why)


@always_inline
def _log2(v: Int) -> Int:
    """The place of the highest set bit of v, at least 1."""
    var n = 0
    var left = v >> 1
    while left > 0:  # small-loop(a table's size: at most 12 bits)
        n += 1
        left >>= 1
    return n


@always_inline
def _le(data: List[UInt8], at: Int, count: Int) -> Int:
    """`count` bytes from the low one up (at most 8; the caller has held them to the file)."""
    var v = 0
    for k in range(count):  # small-loop(one word's bytes)
        v |= Int(data[at + k]) << (8 * k)
    return v


# ---- where the frames and the blocks lie


struct _Frame(Copyable, Movable):
    """A frame's header (3.1.1.1) and where its blocks start and end."""
    var blocks: Int
    var end: Int  # the byte behind the last block
    var content: Int  # the text's length, -1 where the header does not say
    var checked: Bool
    var count: Int  # the blocks

    def __init__(out self):
        self.blocks = 0
        self.end = 0
        self.content = -1
        self.checked = False
        self.count = 0


def _frame_at(data: List[UInt8], start: Int) raises -> _Frame:
    """The frame whose header lies behind the magic number, at `start`; every byte of it is in the file."""
    var f = _Frame()
    if start >= len(data):
        raise _cut()
    var says = Int(data[start])
    var single = (says >> 5) & 1 == 1
    if (says >> 3) & 1 == 1:
        raise _bad("a frame header with its reserved bit set")
    f.checked = (says >> 2) & 1 == 1
    var named = says & 3
    var id_bytes = 4 if named == 3 else named
    var length_bytes = 1 << (says >> 6) if says >> 6 > 0 else (1 if single else 0)
    var at = start + 1 + (0 if single else 1)  # (a window's size: this reader keeps the whole text)
    if id_bytes + length_bytes > len(data) - at:
        raise _cut()
    if _le(data, at, id_bytes) != 0:
        raise _bad("the frame was written with a dictionary, which a file does not carry")
    at += id_bytes
    if length_bytes > 0:
        f.content = _le(data, at, length_bytes) + (256 if length_bytes == 2 else 0)
        if f.content < 0:
            raise _bad("a frame of 2**63 bytes or more")
        at += length_bytes
    f.blocks = at
    while True:  # driver-loop: over the frame's blocks (their headers)
        if len(data) - at < 3:
            raise _cut()
        var head = _le(data, at, 3)
        var kind = (head >> 1) & 3
        var size = head >> 3
        if kind == 3:
            raise _bad("a block of the reserved type")
        if size > _BLOCK:
            raise _bad("a block of more than 128 KiB")
        var held = 1 if kind == 1 else size
        at += 3
        if held > len(data) - at:
            raise _cut()
        at += held
        f.count += 1
        if head & 1 == 1:
            break
    f.end = at
    if f.checked and len(data) - at < 4:
        raise _cut()
    return f^


# ---- the bit stream and the FSE codes


struct _Back(Movable):
    """A bit stream read backward (4.1): the `left` bits still unread lie at `src` from byte `begin` on."""
    var src: _Bytes
    var begin: Int
    var size: Int
    var left: Int

    def __init__(out self, src: _Bytes, begin: Int, size: Int) raises:
        self.src = src
        self.begin = begin
        self.size = size
        self.left = 0
        if size < 1 or src.load(begin + size - 1) == UInt8(0):
            raise _bad("a bit stream without its end")
        self.left = 8 * size - 8 + _log2(Int(src.load(begin + size - 1)))

    @always_inline
    def _at(self, low: Int, n: Int) -> Int:
        """The n bits (at most 32) from bit `low` on, all inside the stream."""
        var b = low >> 3
        var word = UInt64(0)
        if b + 8 <= self.size:
            word = bitcast[DType.uint64, 1](self.src.lanes[8](self.begin + b))
        else:
            for k in range(self.size - b):  # small-loop(at most seven bytes)
                word |= UInt64(self.src.load(self.begin + b + k)) << UInt64(8 * k)
        return Int((word >> UInt64(low & 7)) & ((UInt64(1) << UInt64(n)) - UInt64(1)))

    @always_inline
    def peek(self, n: Int) -> Int:
        """The next n bits (at most 32), zeros past the stream's start."""
        if n <= self.left:
            return self._at(self.left - n, n)
        if self.left <= 0:
            return 0
        return self._at(0, self.left) << (n - self.left)

    @always_inline
    def take(mut self, n: Int) -> Int:
        var v = self.peek(n)
        self.left -= n
        return v


struct _Fse(Movable):
    """An FSE decoding table (4.1.1): a state's symbol, the bits to read for the next state, and what they are added to, in one
    word: symbol | bits << 8 | base << 16. `log` its states' bits, -1 for no table yet."""
    var log: Int
    var cells: List[UInt32]

    def __init__(out self):
        self.log = -1
        self.cells = List[UInt32]()

    @staticmethod
    def one(symbol: Int) -> _Fse:
        """The table of a code of one symbol, which reads no bits."""
        var t = _Fse()
        t.log = 0
        t.cells.append(UInt32(symbol))
        return t^

    @staticmethod
    def of(norm: List[Int], log: Int) -> _Fse:
        """The table of the distribution `norm`, whose shares (-1: less than one, a state of its own) sum to 2^log."""
        var size = 1 << log
        var t = _Fse()
        t.log = log
        t.cells = List[UInt32](length=size, fill=UInt32(0))
        var next = List[Int](length=len(norm), fill=1)
        var high = size - 1
        for s in range(len(norm)):  # small-loop(at most 53 symbols)
            if norm[s] == -1:
                t.cells[high] = UInt32(s)
                high -= 1
            else:
                next[s] = norm[s]
        var step = (size >> 1) + (size >> 3) + 3
        var at = 0
        for s in range(len(norm)):  # small-loop(at most 53 symbols)
            for _ in range(norm[s]):  # small-loop(the symbol's states: at most 512 in all)
                t.cells[at] = UInt32(s)
                at = (at + step) & (size - 1)
                while at > high:  # small-loop(the states taken above: the step meets every state once)
                    at = (at + step) & (size - 1)
        for u in range(size):  # small-loop(at most 512 states)
            var s = Int(t.cells[u])
            var n = next[s]
            next[s] += 1
            var bits = log - _log2(n)
            t.cells[u] = UInt32(s | (bits << 8) | (((n << bits) - size) << 16))
        return t^


def _fore(src: _Bytes, begin: Int, size: Int, bit: Int, n: Int) -> Int:
    """The n bits (at most 10) from bit `bit` on of the `size` bytes at `begin`, zeros behind them."""
    var word = 0
    for k in range(3):  # small-loop(three bytes)
        var b = (bit >> 3) + k
        if b < size:
            word |= Int(src.load(begin + b)) << (8 * k)
    return (word >> (bit & 7)) & ((1 << n) - 1)


def _fse_read(src: _Bytes, at: Int, end: Int, symbols: Int, most: Int, mut t: _Fse) raises -> Int:
    """The table a block describes at byte `at` (4.1.1), of a code of at most `symbols` symbols and 2^most states; the byte
    behind the description."""
    var size = end - at
    var log = _fore(src, at, size, 0, 4) + 5
    if log > most:
        raise _bad("an FSE table of more states than its code can have")
    var bit = 4
    var norm = List[Int](capacity=symbols)
    var left = (1 << log) + 1
    var share = 1 << log
    var width = log + 1
    while left > 1:  # small-loop(each turn names a symbol, held to `symbols`)
        var spare = 2 * share - 1 - left
        var v = _fore(src, at, size, bit, width)
        if v & (share - 1) < spare:
            v &= share - 1
            bit += width - 1
        else:
            if v >= share:
                v -= spare
            bit += width
        v -= 1
        left -= abs(v)
        if left < 1 or len(norm) >= symbols:
            raise _bad("an FSE table whose shares are not its states")
        norm.append(v)
        while v == 0:  # small-loop(the symbols without a share, held to `symbols`)
            var more = _fore(src, at, size, bit, 2)
            bit += 2
            for _ in range(more):  # small-loop(at most three)
                norm.append(0)
            if len(norm) > symbols:
                raise _bad("an FSE table of more symbols than its code has")
            if more != 3:
                break
        while left < share:  # small-loop(the share's bits)
            width -= 1
            share >>= 1
    var behind = at + (bit + 7) // 8
    if behind > end:
        raise _bad("an FSE table cut short")
    t = _Fse.of(norm, log)
    return behind


# ---- the literals


struct _Tree(Movable):
    """A Huffman decoding table (4.2.1): for every `log` bits the symbol whose code word they start with and its length,
    symbol | bits << 8. `log` -1 for no tree yet."""
    var log: Int
    var cells: List[UInt16]

    def __init__(out self):
        self.log = -1
        self.cells = List[UInt16]()


def _tree_read(src: _Bytes, at: Int, end: Int, mut tree: _Tree) raises -> Int:
    """The tree a block describes at byte `at`; the byte behind the description."""
    if at >= end:
        raise _bad("a Huffman tree cut short")
    var head = Int(src.load(at))
    var begin = at + 1
    var weights = List[Int](capacity=256)
    var held = head if head < 128 else (head - 126) // 2
    if held > end - begin:
        raise _bad("a Huffman tree cut short")
    if head >= 128:  # four bits a weight, the high ones first
        for k in range(head - 127):  # small-loop(at most 128 weights)
            weights.append((Int(src.load(begin + (k >> 1))) >> (0 if k & 1 == 1 else 4)) & 15)
    else:  # an FSE code of two states by turns
        var t = _Fse()
        var bits_at = _fse_read(src, begin, begin + held, 13, 6, t)
        var bits = _Back(src, bits_at, begin + held - bits_at)
        var now = bits.take(t.log)
        var other = bits.take(t.log)
        if bits.left < 0:
            raise _bad("a Huffman tree cut short")
        while True:  # small-loop(at most 255 weights)
            var cell = Int(t.cells[now])
            weights.append(cell & 255)
            if len(weights) > 254:
                raise _bad("a Huffman tree of more than 256 symbols")
            var n = (cell >> 8) & 255
            if n > bits.left:
                weights.append(Int(t.cells[other]) & 255)
                break
            now = (cell >> 16) + bits.take(n)
            swap(now, other)
    var total = 0
    for s in range(len(weights)):  # small-loop(at most 255 symbols)
        if weights[s] > 11:
            raise _bad("a Huffman code word of more than 11 bits")
        if weights[s] > 0:
            total += 1 << (weights[s] - 1)
    if total == 0:
        raise _bad("a Huffman tree without a symbol")
    # the last symbol's weight is what the others leave of the next power of two
    var log = _log2(total) + 1
    var rest = (1 << log) - total
    if log > 11 or rest != 1 << _log2(rest):
        raise _bad("a Huffman tree whose weights do not fill it")
    weights.append(_log2(rest) + 1)
    tree.log = log
    tree.cells = List[UInt16](length=1 << log, fill=UInt16(0))
    var place = 0
    for w in range(1, log + 1):  # small-loop(at most 11 weights, the longest code words first)
        for s in range(len(weights)):  # small-loop(at most 256 symbols)
            if weights[s] == w:
                var cell = UInt16(s | ((log + 1 - w) << 8))
                for _ in range(1 << (w - 1)):  # small-loop(the symbol's places: at most 2048 in all)
                    tree.cells[place] = cell
                    place += 1
    return begin + held


def _huffman(src: _Bytes, at: Int, size: Int, tree: _Tree, dst: _Bytes, first: Int, count: Int) raises:
    """`count` symbols of one stream (4.2.2) into dst[first ..]."""
    var bits = _Back(src, at, size)
    var log = tree.log
    for k in range(first, first + count):  # serial by nature: a symbol's place is known when the one before it is read
        var cell = Int(tree.cells[bits.peek(log)])
        dst.store(k, UInt8(cell & 255))
        bits.left -= cell >> 8
    if bits.left != 0:
        raise _bad("a Huffman stream that does not end with its symbols")


struct _Literals(Movable):
    """A block's literals: `count` bytes from `first` on, of the file or of `held`, their own bytes."""
    var count: Int
    var first: Int
    var own: Bool
    var held: List[UInt8]

    def __init__(out self):
        self.count = 0
        self.first = 0
        self.own = False
        self.held = List[UInt8]()  # (_BLOCK bytes from the frame's first compressed block on)


def _literals(src: _Bytes, at: Int, end: Int, mut tree: _Tree, mut lits: _Literals) raises -> Int:
    """The literals section at byte `at` (3.1.1.3.1); the byte behind it."""
    if at >= end:
        raise _bad("a block without its literals")
    if len(lits.held) == 0:
        lits.held.resize(_BLOCK, UInt8(0))
    var head = Int(src.load(at))
    var kind = head & 3
    var form = (head >> 2) & 3
    # the header's bytes, and the bits its two lengths have
    var bytes = (1 if form & 1 == 0 else (2 if form == 1 else 3)) if kind < 2 else (3 if form < 2 else form + 2)
    if bytes > end - at:
        raise _bad("a literals header cut short")
    var word = 0
    for k in range(bytes):  # small-loop(at most five bytes)
        word |= Int(src.load(at + k)) << (8 * k)
    var begin = at + bytes
    if kind < 2:
        lits.count = word >> (3 if bytes == 1 else 4)
        if lits.count > _BLOCK:
            raise _bad("more literals than a block has text")
        lits.own = kind == 1
        lits.first = 0 if lits.own else begin
        var stored = 1 if lits.own else lits.count
        if stored > end - begin:
            raise _bad("literals cut short")
        if lits.own:
            var value = src.load(begin)
            for k in range(lits.count):
                lits.held[k] = value
        return begin + stored
    var width = 10 if form < 2 else (14 if form == 2 else 18)
    lits.count = (word >> 4) & ((1 << width) - 1)
    var size = word >> (4 + width)
    if lits.count > _BLOCK:
        raise _bad("more literals than a block has text")
    if size > end - begin:
        raise _bad("literals cut short")
    var behind = begin + size
    lits.own = True
    lits.first = 0
    if kind == 2:
        begin = _tree_read(src, begin, behind, tree)
    elif tree.log < 0:
        raise _bad("literals in the tree of a block before them, which has none")
    var dst = _Bytes(lits.held.unsafe_ptr())
    if form == 0:
        _huffman(src, begin, behind - begin, tree, dst, 0, lits.count)
        return behind
    # four streams, the lengths of the first three in front of them
    if behind - begin < 6:
        raise _bad("literals cut short")
    var each = (lits.count + 3) // 4
    var stream = begin + 6
    if 3 * each > lits.count:
        raise _bad("four streams of fewer literals than they hold")
    for k in range(4):  # small-loop(the four streams)
        var held = behind - stream
        if k < 3:
            held = Int(src.load(begin + 2 * k)) | (Int(src.load(begin + 2 * k + 1)) << 8)
        if held > behind - stream:
            raise _bad("literals cut short")
        _huffman(src, stream, held, tree, dst, k * each, each if k < 3 else lits.count - 3 * each)
        stream += held
    return behind


# ---- the sequences


def _length_codes() -> List[UInt32]:
    """The literals length codes 0 to 35 (3.1.1.3.2.1.1): the baseline | the extra bits << 24."""
    var out = List[UInt32](capacity=36)
    for c in range(16):  # small-loop(the codes that are the length)
        out.append(UInt32(c))
    var more: List[Int] = [16, 1, 18, 1, 20, 1, 22, 1, 24, 2, 28, 2, 32, 3, 40, 3, 48, 4, 64, 6, 128, 7, 256, 8, 512, 9, 1024, 10,
        2048, 11, 4096, 12, 8192, 13, 16384, 14, 32768, 15, 65536, 16]
    for k in range(0, len(more), 2):  # small-loop(20 codes)
        out.append(UInt32(more[k] | (more[k + 1] << 24)))
    return out^


def _match_codes() -> List[UInt32]:
    """The match length codes 0 to 52, likewise."""
    var out = List[UInt32](capacity=53)
    for c in range(32):  # small-loop(the codes that are the length less 3)
        out.append(UInt32(c + 3))
    var more: List[Int] = [35, 1, 37, 1, 39, 1, 41, 1, 43, 2, 47, 2, 51, 3, 59, 3, 67, 4, 83, 4, 99, 5, 131, 7, 259, 8, 515, 9,
        1027, 10, 2051, 11, 4099, 12, 8195, 13, 16387, 14, 32771, 15, 65539, 16]
    for k in range(0, len(more), 2):  # small-loop(21 codes)
        out.append(UInt32(more[k] | (more[k + 1] << 24)))
    return out^


def _default(which: Int) -> _Fse:
    """The RFC's own tables (3.1.1.3.2.2): 0 the literals lengths', 1 the distances', 2 the match lengths'."""
    var norm: List[Int]
    if which == 0:
        norm = [4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1]
    elif which == 1:
        norm = [1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1]
    else:
        norm = [1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1]
    return _Fse.of(norm, 5 if which == 1 else 6)


def _table_read(src: _Bytes, at: Int, end: Int, mode: Int, which: Int, mut t: _Fse) raises -> Int:
    """The table of the code `which` (`_default`'s numbers) in the block's `mode` (3.1.1.3.2.1); the byte behind it."""
    if mode == 0:
        t = _default(which)
        return at
    if mode == 3:
        if t.log < 0:
            raise _bad("sequences in the table of a block before them, which has none")
        return at
    var symbols = 36 if which == 0 else (32 if which == 1 else 53)
    if mode == 2:
        return _fse_read(src, at, end, symbols, 8 if which == 1 else 9, t)
    if at >= end or Int(src.load(at)) >= symbols:
        raise _bad("a sequence code of one symbol, which is none of its symbols")
    t = _Fse.one(Int(src.load(at)))
    return at + 1


struct _Held(Movable):
    """What a frame's block leaves to the next (3.1.1.5): the tree, the three tables, the last three distances."""
    var tree: _Tree
    var lengths: _Fse
    var distances: _Fse
    var matches: _Fse
    var recent: List[Int]
    var lits: _Literals
    var length_codes: List[UInt32]
    var match_codes: List[UInt32]

    def __init__(out self):
        self.tree = _Tree()
        self.lengths = _Fse()
        self.distances = _Fse()
        self.matches = _Fse()
        self.recent = [1, 4, 8]
        self.lits = _Literals()
        self.length_codes = _length_codes()
        self.match_codes = _match_codes()


@always_inline
def _copy(src: _Bytes, from_at: Int, dst: _Bytes, to: Int, count: Int):
    """`count` bytes, in order: the two may be one text whose places lie nearer than `count`."""
    var k = 0
    if to - from_at >= 8 or src.at != dst.at:
        while count - k >= 8:
            dst.put_lanes[8](to + k, src.lanes[8](from_at + k))
            k += 8
    while k < count:  # small-loop(the rest, or a pattern of fewer than eight bytes)
        dst.store(to + k, src.load(from_at + k))
        k += 1


def _block(src: _Bytes, at: Int, end: Int, mut held: _Held, dst: _Bytes, start: Int) raises -> Int:
    """A compressed block (3.1.1.3), the bytes at ..< end, written to `dst` from `start` on, where there is room for _BLOCK bytes;
    the place behind its text."""
    var p = _literals(src, at, end, held.tree, held.lits)
    var lits = _Bytes(held.lits.held.unsafe_ptr()) if held.lits.own else src
    var lit = held.lits.first
    var lit_end = lit + held.lits.count
    var most = start + _BLOCK
    var o = start
    if p >= end:
        raise _bad("a block without its sequences")
    var count = Int(src.load(p))
    var bytes = 1 if count < 128 else (2 if count < 255 else 3)
    if bytes > end - p:
        raise _bad("a sequences header cut short")
    if bytes == 2:
        count = ((count - 128) << 8) + Int(src.load(p + 1))
    elif bytes == 3:
        count = Int(src.load(p + 1)) + (Int(src.load(p + 2)) << 8) + 0x7F00
    p += bytes
    if count == 0 and p != end:
        raise _bad("a block with bytes behind its end")
    if count > 0:
        if p >= end:
            raise _bad("a sequences header cut short")
        var modes = Int(src.load(p))
        if modes & 3 != 0:
            raise _bad("a sequences header with its reserved bits set")
        p = _table_read(src, p + 1, end, modes >> 6, 0, held.lengths)
        p = _table_read(src, p, end, (modes >> 4) & 3, 1, held.distances)
        p = _table_read(src, p, end, (modes >> 2) & 3, 2, held.matches)
        var bits = _Back(src, p, end - p)
        var ll = bits.take(held.lengths.log)
        var of = bits.take(held.distances.log)
        var ml = bits.take(held.matches.log)
        for i in range(count):  # serial by nature: a sequence's bits start where the last one's end
            var ll_cell = Int(held.lengths.cells[ll])
            var of_cell = Int(held.distances.cells[of])
            var ml_cell = Int(held.matches.cells[ml])
            var shift = of_cell & 255
            var distance = (1 << shift) + bits.take(shift)
            var ml_code = Int(held.match_codes[ml_cell & 255])
            var length = (ml_code & 0xFFFFFF) + bits.take(ml_code >> 24)
            var ll_code = Int(held.length_codes[ll_cell & 255])
            var plain = (ll_code & 0xFFFFFF) + bits.take(ll_code >> 24)
            if distance > 3:
                distance -= 3
                held.recent[2] = held.recent[1]
                held.recent[1] = held.recent[0]
                held.recent[0] = distance
            else:  # one of the last three, or, without literals, of the one after it: the third stands for the first less 1
                var k = distance - (0 if plain == 0 else 1)
                if k > 0:
                    distance = held.recent[k] if k < 3 else held.recent[0] - 1
                    if k > 1:
                        held.recent[2] = held.recent[1]
                    held.recent[1] = held.recent[0]
                    held.recent[0] = distance
                else:
                    distance = held.recent[0]
            if bits.left < 0:
                raise _bad("sequences cut short")
            if plain > lit_end - lit or plain + length > most - o:
                raise _bad("a sequence of more bytes than its block has")
            _copy(lits, lit, dst, o, plain)
            lit += plain
            o += plain
            if distance < 1 or distance > o:
                raise _bad("a copy from before the frame's text")
            _copy(dst, o - distance, dst, o, length)
            o += length
            if i + 1 < count:
                ll = (ll_cell >> 16) + bits.take((ll_cell >> 8) & 255)
                ml = (ml_cell >> 16) + bits.take((ml_cell >> 8) & 255)
                of = (of_cell >> 16) + bits.take((of_cell >> 8) & 255)
        if bits.left != 0:
            raise _bad("sequences that do not end with their bits")
    var rest = lit_end - lit
    if rest > most - o:
        raise _bad("more text than a block has")
    _copy(lits, lit, dst, o, rest)
    return o + rest


# ---- the checksum


comptime _P1 = UInt64(0x9E3779B185EBCA87)
comptime _P2 = UInt64(0xC2B2AE3D27D4EB4F)
comptime _P3 = UInt64(0x165667B19E3779F9)
comptime _P4 = UInt64(0x85EBCA77C2B2AE63)
comptime _P5 = UInt64(0x27D4EB2F165667C5)


@always_inline
def _turned(v: UInt64, n: Int) -> UInt64:
    return (v << UInt64(n)) | (v >> UInt64(64 - n))


@always_inline
def _round(acc: UInt64, word: UInt64) -> UInt64:
    return _turned(acc + word * _P2, 31) * _P1


def xxh64(text: List[UInt8]) -> UInt64:
    """The XXH64 of `text` with the seed 0 (Y. Collet, the XXH64 algorithm's specification): four sums over the whole 32-byte
    stripes, folded, then the bytes left. Each stripe needs the one before it."""
    var words = _Bytes(text.unsafe_ptr().unsafe_mut_cast[True]())
    var n = len(text)
    var at = 0
    var h = _P5
    if n >= 32:
        var a = _P1 + _P2
        var b = _P2
        var c = UInt64(0)
        var d = UInt64(0) - _P1
        while n - at >= 32:
            var stripe = bitcast[DType.uint64, 4](words.lanes[32](at))
            a = _round(a, stripe[0])
            b = _round(b, stripe[1])
            c = _round(c, stripe[2])
            d = _round(d, stripe[3])
            at += 32
        h = _turned(a, 1) + _turned(b, 7) + _turned(c, 12) + _turned(d, 18)
        h = (h ^ _round(UInt64(0), a)) * _P1 + _P4
        h = (h ^ _round(UInt64(0), b)) * _P1 + _P4
        h = (h ^ _round(UInt64(0), c)) * _P1 + _P4
        h = (h ^ _round(UInt64(0), d)) * _P1 + _P4
    h += UInt64(n)
    while n - at >= 8:  # small-loop(at most three words)
        h = _turned(h ^ _round(UInt64(0), bitcast[DType.uint64, 1](words.lanes[8](at))), 27) * _P1 + _P4
        at += 8
    if n - at >= 4:
        h = _turned(h ^ (UInt64(bitcast[DType.uint32, 1](words.lanes[4](at))) * _P1), 23) * _P2 + _P3
        at += 4
    while at < n:  # small-loop(at most three bytes)
        h = _turned(h ^ (UInt64(words.load(at)) * _P5), 11) * _P1
        at += 1
    h = (h ^ (h >> UInt64(33))) * _P2
    h = (h ^ (h >> UInt64(29))) * _P3
    _ = len(text)  # read through its words above
    return h ^ (h >> UInt64(32))


# ---- the frames


def _frame_text(data: List[UInt8], src: _Bytes, f: _Frame, what: String) raises -> List[UInt8]:
    """A frame's text."""
    var text = List[UInt8]()
    if f.content > 0:  # (what the header says, held to what the blocks can hold)
        unpack_room(text, min(f.content, f.count * _BLOCK), what)
    var held = _Held()
    var at = f.blocks
    var o = 0
    for _ in range(f.count):  # driver-loop: over the frame's blocks, each on the text and the tables of those before it
        var head = _le(data, at, 3)
        var kind = (head >> 1) & 3
        var size = head >> 3
        at += 3
        text.resize(unsafe_uninit_length=o)
        unpack_room(text, _BLOCK if kind == 2 else size, what)
        var dst = _Bytes(text.unsafe_ptr())
        if kind == 0:
            _copy(src, at, dst, o, size)
            o += size
        elif kind == 1:
            var value = data[at]
            for k in range(size):
                dst.store(o + k, value)
            o += size
        else:
            o = _block(src, at, at + size, held, dst, o)
        at += 1 if kind == 1 else size
        if f.content >= 0 and o > f.content:  # (a frame longer than it says is not unpacked to its end)
            raise _bad("a frame of more than the " + String(f.content) + " bytes its header says")
    text.resize(unsafe_uninit_length=o)
    if f.content >= 0 and f.content != o:
        raise _bad("a frame of " + String(o) + " bytes whose header says " + String(f.content))
    if f.checked and Int(xxh64(text) & UInt64(0xFFFFFFFF)) != _le(data, f.end, 4):
        raise _bad("a frame whose checksum is not its text's")
    return text^


def zstd_unpacked(data: List[UInt8], what: String) raises -> List[UInt8]:
    """The bytes a Zstandard file holds, its frames end to end (module note); `what` names the file in a refusal."""
    var frames = List[_Frame]()
    var at = 0
    while at < len(data) or at == 0:  # driver-loop: over the file's frames (where they lie)
        if len(data) - at < 4:
            raise _cut()
        var magic = _le(data, at, 4)
        at += 4
        if magic >> 4 == 0x184D2A5:
            if len(data) - at < 4 or _le(data, at, 4) > len(data) - at - 4:
                raise _cut()
            at += 4 + _le(data, at, 4)
            continue
        if magic != _MAGIC:
            raise Error("ValueError: " + what + ": Unable to decompress Zstandard data: no frame starts at byte " + String(at - 4))
        var f = _frame_at(data, at)
        at = f.end + (4 if f.checked else 0)
        frames.append(f^)
    var n = len(frames)
    if n == 0:
        return List[UInt8]()
    var texts = List[List[UInt8]](length=n, fill=List[UInt8]())
    var errors = List[String](length=n, fill=String(""))
    var src = _Bytes(data.unsafe_ptr().unsafe_mut_cast[True]())

    def task(k: Int) {mut texts, mut errors, imm data, imm frames, imm src, imm what}:
        try:
            texts[k] = _frame_text(data, src, frames[k], what)
        except error:
            errors[k] = String(error)

    host_parallelize(task, n)
    _ = len(data)  # read through its words above
    for k in range(n):  # driver-loop: over the frames, the first refusal in the file's order
        if errors[k].byte_length() > 0:
            raise Error(errors[k] + " (" + what + ")")
    var whole = List[UInt8]()
    swap(whole, texts[0])
    var more = 0
    for k in range(1, n):  # driver-loop: over the frames (their lengths)
        more += len(texts[k])
    if more > 0:
        unpack_room(whole, more, what)
        for k in range(1, n):  # driver-loop: over the frames (a block copy each)
            whole.extend(Span(texts[k]))
    return whole^
