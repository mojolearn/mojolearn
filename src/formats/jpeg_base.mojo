# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SHARED BASE OF THE JPEG-FAMILY DECODERS (lane dicom-jpeg, 2026-12-07; Andrew: "lets do everything including 12
bit but exclude jpeg 2000"): what every decoder of medimg/jpeg_dct.mojo (ITU-T T.81 sequential DCT, baseline and
extended, 8 and 12 bit), medimg/jpeg_lossless.mojo (T.81 Process 14, the seven predictors) and medimg/jpeg_ls.mojo
(ITU-T T.87 JPEG-LS) reads with, written once:

  the marker and segment parser (`JpegState`, `jpeg_open`, `jpeg_next_scan`): SOI; the frame header of every SOF the
    decoders take (C0 baseline, C1 extended, C3 lossless, F7 JPEG-LS), the others refused by name (progressive,
    hierarchical, arithmetic coding); DQT (8- and 16-bit entries, kept in zig-zag order), DHT, DRI, the JFIF APP0 and
    Adobe APP14 markers (libjpeg's colour-space rule reads them), the JPEG-LS LSE preset parameters (id 1; mapping
    tables and the size extension refused), COM and every other APPn skipped by their lengths, DNL refused; each SOS
    read into the scan's components and its Ss, Se, Ah, Al, the entropy data's first byte kept;
  the bit reader (`JpegBits`): T.81's byte stuffing (0xFF 0x00 is one 0xFF data byte) or T.87's bit stuffing (after
    a 0xFF data byte the next byte carries seven bits), a marker stopping the data with zero bits after it (libjpeg's
    behaviour at a marker), the restart-interval step (`restart`: the bits left in the byte discarded, the next
    marker must be RSTn with n the interval's number modulo 8), and the scan's end (`end_of_scan`);
  the Huffman table reader and decoder (`JpegHuff`, `jpeg_huff_build`, `jpeg_huff_decode`): libjpeg's
    jpeg_make_d_derived_tbl (the canonical codes of BITS / HUFFVAL, a table whose codes overflow their length refused,
    maxcode / valoffset per length and an eight-bit lookahead), `jpeg_extend` (T.81's EXTEND).

The decoders write their samples as little-endian words of the DICOM pixel's size (`jpeg_put`).

CARE: a frame is decoded once (at the file's read); the parser reads each byte of the headers once and the entropy
data through the bit reader once; tables are built once per DHT. State: none outside a decode."""

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: what a refusal of a JPEG form says to do (pydicom reads it with one of its plugins and writes it back uncompressed)
comptime JPEG_CONVERT = ("Convert the file first: in Python, pydicom with its plugin pylibjpeg or gdcm reads it "
    + "(ds = pydicom.dcmread(path); ds.decompress(); ds.save_as(path_out)), or run gdcmconv --raw")

comptime M_SOF0 = 0xC0
comptime M_SOF1 = 0xC1
comptime M_SOF2 = 0xC2
comptime M_SOF3 = 0xC3
comptime M_DHT = 0xC4
comptime M_DAC = 0xCC
comptime M_RST0 = 0xD0
comptime M_SOI = 0xD8
comptime M_EOI = 0xD9
comptime M_SOS = 0xDA
comptime M_DQT = 0xDB
comptime M_DNL = 0xDC
comptime M_DRI = 0xDD
comptime M_APP0 = 0xE0
comptime M_APP14 = 0xEE
comptime M_SOF55 = 0xF7
comptime M_LSE = 0xF8

def jpeg_natural_order() -> List[Int]:
    """T.81 figure A.6: the zig-zag order (zig-zag index -> natural row-major index); built once per frame."""
    var order: List[Int] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
        21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60,
        61, 54, 47, 55, 62, 63,
    ]
    return order^


def _hex2(m: Int) -> String:
    """A marker byte as two upper-case hex digits."""
    var digits = String("0123456789ABCDEF")
    var hi = (m >> 4) & 15
    var lo = m & 15
    return String(digits[byte=hi:hi + 1]) + String(digits[byte=lo:lo + 1])


@always_inline
def jpeg_byte(addr: Int, at: Int) -> Int:
    return Int(_U8P(unsafe_from_address=addr)[unsafe_offset=at])


@always_inline
def jpeg_put(dst: Int, index: Int, item: Int, value: Int):
    """Sample `index` of the output as a little-endian word of `item` bytes (1, 2 or 4)."""
    var p = _U8P(unsafe_from_address=dst + index * item)
    p[unsafe_offset=0] = UInt8(value & 255)
    if item >= 2:
        p[unsafe_offset=1] = UInt8((value >> 8) & 255)
    if item == 4:
        p[unsafe_offset=2] = UInt8((value >> 16) & 255)
        p[unsafe_offset=3] = UInt8((value >> 24) & 255)


@always_inline
def jpeg_extend(r: Int, s: Int) -> Int:
    """T.81 F.2.2.1 EXTEND: the `s`-bit magnitude field `r` as the signed difference."""
    if s == 0:
        return 0
    if r < (1 << (s - 1)):
        return r - (1 << s) + 1
    return r


# ---- the Huffman tables


struct JpegHuff(Copyable, Movable):
    """One derived decoding table (libjpeg's d_derived_tbl): `maxcode[l]` the largest code of length l (-1 none;
    index 17 a sentinel), `valoffset[l]` the value index of a code of length l minus that code, `values` HUFFVAL,
    `look_len` / `look_sym` the eight-bit lookahead (length 0: the code is longer than eight bits)."""
    var defined: Bool
    var maxcode: List[Int]
    var valoffset: List[Int]
    var values: List[Int]
    var look_len: List[Int]
    var look_sym: List[Int]

    def __init__(out self):
        self.defined = False
        self.maxcode = List[Int](length=18, fill=-1)
        self.valoffset = List[Int](length=18, fill=0)
        self.values = List[Int]()
        self.look_len = List[Int](length=256, fill=0)
        self.look_sym = List[Int](length=256, fill=0)


def jpeg_huff_build(counts: List[Int], var values: List[Int], what: String) raises -> JpegHuff:
    """libjpeg's jpeg_make_d_derived_tbl of BITS (`counts[l]`, l = 1 .. 16) and HUFFVAL."""
    var size = List[Int]()
    for l in range(1, 17):  # small-loop(the sixteen code lengths)
        for _i in range(counts[l]):  # small-loop(the codes of one length: at most 256 in all)
            size.append(l)
    var count = len(size)
    if count > 256 or count > len(values):
        raise Error("ValueError: " + what + ": a JPEG Huffman table holds more codes than values")
    size.append(0)
    var code_of = List[Int](length=count + 1, fill=0)
    var code = 0
    var si = size[0]
    var p = 0
    while size[p] != 0:  # small-loop(the code lengths, canonical code generation)
        while size[p] == si:  # small-loop(the codes of one length)
            code_of[p] = code
            code += 1
            p += 1
        if code >= (1 << si):
            raise Error("ValueError: " + what + ": a JPEG Huffman table is malformed (its codes overflow length "
                + String(si) + ")")
        code <<= 1
        si += 1
    var t = JpegHuff()
    p = 0
    for l in range(1, 17):  # small-loop(the sixteen code lengths)
        if counts[l] > 0:
            t.valoffset[l] = p - code_of[p]
            p += counts[l]
            t.maxcode[l] = code_of[p - 1]
        else:
            t.maxcode[l] = -1
    t.maxcode[17] = 0xFFFFF
    p = 0
    for l in range(1, 9):  # small-loop(the code lengths the lookahead covers)
        for _i in range(counts[l]):  # small-loop(the codes of one length)
            var look = code_of[p] << (8 - l)
            for _c in range(1 << (8 - l)):  # small-loop(the lookahead entries of one code)
                t.look_len[look] = l
                t.look_sym[look] = values[p]
                look += 1
            p += 1
    t.values = values^
    t.defined = True
    return t^


# ---- the bit reader


struct JpegBits(Movable):
    """The entropy-coded data of one scan, read most significant bit first. `acc` holds `nbits` unread bits in its
    low bits. A marker (0xFF and a byte that is not stuffing) stops the data: `marker` its byte, `marker_at` its 0xFF;
    after it the reader gives zero bits. `ls` selects T.87's bit stuffing; `after_ff` marks a pending seven-bit byte."""
    var addr: Int
    var end: Int
    var pos: Int
    var acc: UInt64
    var nbits: Int
    var marker: Int
    var marker_at: Int
    var ls: Bool
    var after_ff: Bool
    var next_rst: Int
    var what: String

    def __init__(out self, addr: Int, end: Int, start: Int, ls: Bool, what: String):
        self.addr = addr
        self.end = end
        self.pos = start
        self.acc = 0
        self.nbits = 0
        self.marker = 0
        self.marker_at = -1
        self.ls = ls
        self.after_ff = False
        self.next_rst = 0
        self.what = what.copy()

    @always_inline
    def _feed(mut self, value: Int, count: Int):
        self.acc = (self.acc << UInt64(count)) | UInt64(value)
        self.nbits += count

    def fill(mut self):
        """At least 57 bits in `acc` (zero bits past a marker or the end)."""
        while self.nbits <= 56:  # driver-loop: over the bytes of one refill (at most eight)
            if self.marker != 0 or self.pos >= self.end:
                self._feed(0, 8)
                continue
            var b = jpeg_byte(self.addr, self.pos)
            if self.after_ff:
                # T.87: the byte after a 0xFF data byte carries seven bits (its top bit is the stuffed zero)
                self._feed(b & 0x7F, 7)
                self.after_ff = False
                self.pos += 1
                continue
            if b != 0xFF:
                self._feed(b, 8)
                self.pos += 1
                continue
            var nxt = jpeg_byte(self.addr, self.pos + 1) if self.pos + 1 < self.end else 0xD9
            if self.ls:
                if nxt >= 0x80:
                    self.marker = nxt
                    self.marker_at = self.pos
                    continue
                self._feed(0xFF, 8)
                self.after_ff = True
                self.pos += 1
                continue
            if nxt == 0:
                self._feed(0xFF, 8)
                self.pos += 2
                continue
            self.marker = nxt
            self.marker_at = self.pos

    @always_inline
    def get(mut self, n: Int) -> Int:
        """The next `n` bits (0 .. 32) as an unsigned number."""
        if n == 0:
            return 0
        if self.nbits < n:
            self.fill()
        self.nbits -= n
        return Int(self.acc >> UInt64(self.nbits)) & ((1 << n) - 1)

    @always_inline
    def peek(mut self, n: Int) -> Int:
        if self.nbits < n:
            self.fill()
        return Int(self.acc >> UInt64(self.nbits - n)) & ((1 << n) - 1)

    @always_inline
    def skip(mut self, n: Int):
        self.nbits -= n

    @always_inline
    def bit(mut self) -> Int:
        return self.get(1)

    def _marker_from(self, start: Int) -> Int:
        """The offset of the first marker at or after `start` (`end` when none)."""
        var p = start
        while p + 1 < self.end:  # driver-loop: over the bytes left in a restart interval or a scan (padding only)
            if jpeg_byte(self.addr, p) == 0xFF:
                var nxt = jpeg_byte(self.addr, p + 1)
                if self.ls:
                    if nxt >= 0x80:
                        return p
                elif nxt != 0:
                    return p
            p += 1
        return self.end

    def restart(mut self) raises:
        """The restart-interval step: the bits left discarded, the next marker must be RSTn (n counting modulo 8)."""
        var at = self.marker_at if self.marker != 0 else self._marker_from(self.pos)
        while at + 1 < self.end and jpeg_byte(self.addr, at + 1) == 0xFF:  # small-loop(fill bytes before a marker)
            at += 1
        if at + 1 >= self.end or jpeg_byte(self.addr, at + 1) != M_RST0 + self.next_rst:
            raise Error("ValueError: " + self.what + ": the JPEG data lacks restart marker RST"
                + String(self.next_rst) + " where its restart interval ends")
        self.next_rst = (self.next_rst + 1) & 7
        self.pos = at + 2
        self.acc = 0
        self.nbits = 0
        self.marker = 0
        self.marker_at = -1
        self.after_ff = False

    def end_of_scan(self) -> Int:
        """The offset of the marker after the scan's data (RSTn markers inside it are passed over)."""
        var at = self.marker_at if self.marker != 0 else self._marker_from(self.pos)
        while at + 1 < self.end:  # driver-loop: over a scan's trailing restart markers and padding (a few)
            var m = jpeg_byte(self.addr, at + 1)
            if m == 0xFF:
                at += 1
                continue
            if m >= M_RST0 and m <= M_RST0 + 7:
                at = self._marker_from(at + 2)
                continue
            return at
        return self.end


@always_inline
def jpeg_huff_decode(mut bits: JpegBits, t: JpegHuff) -> Int:
    """One symbol (libjpeg's HUFF_DECODE: the lookahead, then the code lengths 9 .. 16; a code longer than 16 bits
    is corrupt data and decodes as 0, libjpeg's answer)."""
    var look = bits.peek(8)
    var l = t.look_len[look]
    if l != 0:
        bits.skip(l)
        return t.look_sym[look]
    l = 9
    var code = bits.get(9)
    while l <= 16 and code > t.maxcode[l]:  # small-loop(the code lengths past the lookahead: at most 8)
        code = (code << 1) | bits.get(1)
        l += 1
    if l > 16:
        return 0
    var at = code + t.valoffset[l]
    if at < 0 or at >= len(t.values):
        return 0
    return t.values[at]


# ---- the marker and segment parser


struct JpegComp(Copyable, Movable):
    """One frame component: its identifier, sampling factors, quantization table, and the entropy tables its last
    scan named."""
    var id: Int
    var h: Int
    var v: Int
    var tq: Int
    var td: Int
    var ta: Int
    var ls_table: Int

    def __init__(out self, id: Int, h: Int, v: Int, tq: Int):
        self.id = id
        self.h = h
        self.v = v
        self.tq = tq
        self.td = 0
        self.ta = 0
        self.ls_table = 0


struct JpegState(Movable):
    """The frame and the tables in force, and the current scan (module note)."""
    var addr: Int
    var size: Int
    var pos: Int
    var what: String
    var sof: Int
    var precision: Int
    var height: Int
    var width: Int
    var comps: List[JpegComp]
    var qt: List[Int]
    var qt_defined: List[Bool]
    var dc: List[JpegHuff]
    var ac: List[JpegHuff]
    var restart: Int
    var jfif: Bool
    var adobe: Int
    var ls_maxval: Int
    var ls_t1: Int
    var ls_t2: Int
    var ls_t3: Int
    var ls_reset: Int
    var scan: List[Int]
    var ss: Int
    var se: Int
    var ah: Int
    var al: Int
    var data_at: Int

    def __init__(out self, addr: Int, size: Int, what: String):
        self.addr = addr
        self.size = size
        self.pos = 0
        self.what = what.copy()
        self.sof = -1
        self.precision = 0
        self.height = 0
        self.width = 0
        self.comps = List[JpegComp]()
        self.qt = List[Int](length=4 * 64, fill=0)
        self.qt_defined = List[Bool](length=4, fill=False)
        self.dc = List[JpegHuff]()
        self.ac = List[JpegHuff]()
        for _k in range(4):  # small-loop(the four table slots)
            self.dc.append(JpegHuff())
            self.ac.append(JpegHuff())
        self.restart = 0
        self.jfif = False
        self.adobe = -1
        self.ls_maxval = 0
        self.ls_t1 = 0
        self.ls_t2 = 0
        self.ls_t3 = 0
        self.ls_reset = 0
        self.scan = List[Int]()
        self.ss = 0
        self.se = 0
        self.ah = 0
        self.al = 0
        self.data_at = 0

    @always_inline
    def byte(self, at: Int) -> Int:
        return jpeg_byte(self.addr, at)

    @always_inline
    def u16(self, at: Int) -> Int:
        return (self.byte(at) << 8) | self.byte(at + 1)

    def fail(self, text: String) -> Error:
        return Error("ValueError: " + self.what + ": " + text)

    def other_form(self, form: String) -> Error:
        """A form of JPEG or JPEG-LS this decoder is not for, refused by its name. By design: pydicom decodes no JPEG form
        itself, each takes a plugin the user installs."""
        return Error("NotImplementedError: " + self.what + ": " + form + "; Mojolearn decodes Huffman-coded baseline, "
            + "extended sequential and lossless JPEG and JPEG-LS without interleave or interleaved by line. " + JPEG_CONVERT)


def jpeg_open(addr: Int, size: Int, what: String) raises -> JpegState:
    """The frame's parser at its SOI (a JPEG frame starts with 0xFF 0xD8)."""
    var st = JpegState(addr, size, what)
    if size < 4 or st.byte(0) != 0xFF or st.byte(1) != M_SOI:
        raise st.fail("the compressed frame does not start with a JPEG SOI marker")
    st.pos = 2
    return st^


def _sof_name(m: Int) -> String:
    if m == M_SOF2 or m == 0xC6 or m == 0xCA or m == 0xCE:
        return String("progressive")
    if m == 0xC5 or m == 0xC7 or m == 0xCD or m == 0xCF:
        return String("hierarchical (differential)")
    if m >= 0xC9:
        return String("arithmetic-coded")
    return String("unknown")


def _read_sof(mut st: JpegState, at: Int, length: Int, marker: Int) raises:
    if st.sof >= 0:
        raise st.fail("the JPEG frame holds more than one frame header (a hierarchical frame)")
    if length < 8:
        raise st.fail("the JPEG frame header is too short")
    st.sof = marker
    st.precision = st.byte(at)
    st.height = st.u16(at + 1)
    st.width = st.u16(at + 3)
    var nf = st.byte(at + 5)
    if length < 6 + 3 * nf or nf == 0:
        raise st.fail("the JPEG frame header's component list is malformed")
    for k in range(nf):  # small-loop(the frame's components: 1 .. 4)
        var c = at + 6 + 3 * k
        var hv = st.byte(c + 1)
        var h = hv >> 4
        var v = hv & 15
        if marker != M_SOF55 and (h < 1 or h > 4 or v < 1 or v > 4):
            raise st.fail("a JPEG component has sampling factors outside 1 .. 4")
        st.comps.append(JpegComp(st.byte(c), max(h, 1), max(v, 1), st.byte(c + 2) & 3))


def _read_dqt(mut st: JpegState, at: Int, length: Int) raises:
    var p = at
    var stop = at + length - 2
    while p < stop:  # small-loop(the tables of one DQT segment: at most four)
        var pq = st.byte(p) >> 4
        var tq = st.byte(p) & 15
        if tq > 3 or pq > 1:
            raise st.fail("a JPEG quantization table names slot " + String(tq) + " with precision " + String(pq))
        p += 1
        # T.81 B.2.4.1: 64 entries of 8 (Pq 0) or 16 (Pq 1) bits; the segment must hold them (a read past it could
        # pass the frame's end)
        if p + (64 if pq == 0 else 128) > stop:
            raise st.fail("a JPEG quantization table runs past its segment")
        for k in range(64):  # small-loop(one table's 64 entries, zig-zag order)
            if pq == 0:
                st.qt[64 * tq + k] = st.byte(p + k)
            else:
                st.qt[64 * tq + k] = st.u16(p + 2 * k)
        p += 64 if pq == 0 else 128
        st.qt_defined[tq] = True


def _read_dht(mut st: JpegState, at: Int, length: Int) raises:
    var p = at
    var stop = at + length - 2
    while p + 17 <= stop:  # small-loop(the tables of one DHT segment: at most eight)
        var tc = st.byte(p) >> 4
        var th = st.byte(p) & 15
        if tc > 1 or th > 3:
            raise st.fail("a JPEG Huffman table names class " + String(tc) + " slot " + String(th))
        var counts = List[Int](length=17, fill=0)
        var total = 0
        for l in range(1, 17):  # small-loop(the sixteen code-length counts)
            counts[l] = st.byte(p + l)
            total += counts[l]
        p += 17
        if total > 256 or p + total > stop:
            raise st.fail("a JPEG Huffman table runs past its segment")
        var values = List[Int](capacity=total)
        for k in range(total):  # small-loop(one table's values: at most 256)
            values.append(st.byte(p + k))
        p += total
        var t = jpeg_huff_build(counts, values^, st.what)
        if tc == 0:
            st.dc[th] = t^
        else:
            st.ac[th] = t^


def _read_sos(mut st: JpegState, at: Int, length: Int) raises:
    if st.sof < 0:
        raise st.fail("the JPEG scan comes before the frame header")
    if length < 3:
        raise st.fail("the JPEG scan header is malformed")
    var ns = st.byte(at)
    # T.81 B.2.3: Ls = 6 + 2 Ns exactly
    if ns < 1 or ns > 4 or length < 6 + 2 * ns:
        raise st.fail("the JPEG scan header is malformed")
    st.scan = List[Int]()
    for k in range(ns):  # small-loop(the scan's components)
        var cs = st.byte(at + 1 + 2 * k)
        var tables = st.byte(at + 2 + 2 * k)
        var which = -1
        for c in range(len(st.comps)):  # small-loop(the frame's components)
            if st.comps[c].id == cs:
                which = c
        if which < 0:
            raise st.fail("the JPEG scan names component " + String(cs) + ", which the frame does not have")
        st.comps[which].td = tables >> 4
        st.comps[which].ta = tables & 15
        st.comps[which].ls_table = tables
        st.scan.append(which)
    var tail = at + 1 + 2 * ns
    st.ss = st.byte(tail)
    st.se = st.byte(tail + 1)
    st.ah = st.byte(tail + 2) >> 4
    st.al = st.byte(tail + 2) & 15


def _read_lse(mut st: JpegState, at: Int, length: Int) raises:
    if length < 3:
        raise st.fail("the JPEG-LS preset parameters segment is too short")
    var id = st.byte(at)
    if id == 1:
        if length < 13:
            raise st.fail("the JPEG-LS preset parameters segment is too short")
        st.ls_maxval = st.u16(at + 1)
        st.ls_t1 = st.u16(at + 3)
        st.ls_t2 = st.u16(at + 5)
        st.ls_t3 = st.u16(at + 7)
        st.ls_reset = st.u16(at + 9)
        return
    if id == 2 or id == 3:
        raise st.other_form("the JPEG-LS frame has a mapping table (a palette)")
    raise st.other_form("the JPEG-LS frame has an LSE segment of type " + String(id))


def jpeg_next_scan(mut st: JpegState) raises -> Bool:
    """The segments from `st.pos` up to the next SOS (read into the scan fields; True) or EOI (False). The end of the
    data without EOI ends the frame too."""
    while st.pos + 1 < st.size:  # driver-loop: over the frame's marker segments
        if st.byte(st.pos) != 0xFF:
            raise st.fail("the JPEG data holds a byte where a marker belongs (offset " + String(st.pos) + ")")
        var m = st.byte(st.pos + 1)
        if m == 0xFF:
            st.pos += 1  # a fill byte
            continue
        if m == M_EOI:
            st.pos += 2
            return False
        if m == M_SOI or (m >= M_RST0 and m <= M_RST0 + 7) or m == 0x01:
            st.pos += 2  # a standalone marker (a stray RSTn, TEM)
            continue
        if st.pos + 4 > st.size:
            raise st.fail("the JPEG data ends inside a marker segment")
        var length = st.u16(st.pos + 2)
        var at = st.pos + 4
        if length < 2 or st.pos + 2 + length > st.size:
            raise st.fail("a JPEG marker segment runs past the end of the frame")
        st.pos += 2 + length
        if m == M_SOF0 or m == M_SOF1 or m == M_SOF3 or m == M_SOF55:
            _read_sof(st, at, length, m)
        elif (m >= 0xC5 and m <= 0xCF and m != M_DAC and m != 0xC8) or m == M_SOF2:
            raise st.other_form("the JPEG frame is " + _sof_name(m) + " (SOF marker 0xFF" + _hex2(m) + ")")
        elif m == 0xF9 or m == 0xC8:
            raise st.other_form("the JPEG frame uses an extension process (marker 0xFF" + _hex2(m) + ")")
        elif m == M_DQT:
            _read_dqt(st, at, length)
        elif m == M_DHT:
            _read_dht(st, at, length)
        elif m == M_DAC:
            raise st.other_form("the JPEG frame is arithmetic-coded")
        elif m == M_DRI:
            # T.81 B.2.4.4: Lr = 4, Ri two bytes
            if length < 4:
                raise st.fail("the JPEG restart interval segment is too short")
            st.restart = st.u16(at)
        elif m == M_DNL:
            raise st.other_form("the JPEG frame gives its height in a DNL marker")
        elif m == M_LSE:
            _read_lse(st, at, length)
        elif m == M_APP0:
            if length >= 7 and st.byte(at) == 0x4A and st.byte(at + 1) == 0x46 and st.byte(at + 2) == 0x49 and (
                    st.byte(at + 3) == 0x46 and st.byte(at + 4) == 0):
                st.jfif = True
        elif m == M_APP14:
            if length >= 14 and st.byte(at) == 0x41 and st.byte(at + 1) == 0x64 and st.byte(at + 2) == 0x6F and (
                    st.byte(at + 3) == 0x62 and st.byte(at + 4) == 0x65):
                st.adobe = st.byte(at + 11)
        elif m == M_SOS:
            _read_sos(st, at, length)
            st.data_at = st.pos
            return True
        # COM, the other APPn and unknown segments: skipped by their lengths
    return False


def jpeg_check_frame(st: JpegState, rows: Int, cols: Int, samples: Int, item: Int) raises:
    """The frame against the DICOM pixel description: the same size and samples, a precision the word holds."""
    if st.sof < 0:
        raise st.fail("the JPEG data has no frame header")
    if st.width < 1 or st.height < 1:
        raise st.fail("the JPEG frame is " + String(st.height) + " x " + String(st.width) + " (an empty frame)")
    if st.width != cols or st.height != rows:
        raise st.fail("the JPEG frame is " + String(st.height) + " x " + String(st.width) + ", the DICOM image "
            + String(rows) + " x " + String(cols))
    if len(st.comps) != samples:
        raise st.fail("the JPEG frame has " + String(len(st.comps)) + " components, the DICOM image "
            + String(samples) + " samples per pixel")
    if st.precision > 8 * item or st.precision < 2 or st.precision > 16:
        raise st.fail("the JPEG sample precision " + String(st.precision) + " does not fit the image's "
            + String(8 * item) + "-bit words")


@always_inline
def jpeg_ceil_div(a: Int, b: Int) -> Int:
    return (a + b - 1) // b
