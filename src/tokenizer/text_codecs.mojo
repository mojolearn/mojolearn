# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CODECS OF BYTES DOCUMENTS (lane w1373; scikit-learn's `encoding` of the text vectorizers, tokenizer/
text_features_member.mojo `_documents`): bytes of latin-1, ASCII or UTF-16 as UTF-8, which the analysis reads. A codec is
named as Python names it (any case, '-', ' ' and '_' alike). UTF-8 has no decoder here: the analysis reads it.

  latin-1     every byte is the character of its number
  ascii       below 128; another byte is an error
  utf-16      a byte order mark says the order and is no character; without one little-endian (Python: the machine's order,
              which is little-endian on every machine the library runs on, and is stated here so that no machine changes it)
  utf-16-le, utf-16-be    the order named; a mark is the character U+FEFF

An error is `decode_error`'s: 'strict' raises Python's UnicodeDecodeError words, 'replace' gives U+FFFD, 'ignore' nothing.

PARALLEL: a document is one unit (`text_docs_decoded`), decoded across the host's cores; one document is a left-to-right scan.
"""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from tokenizer.tokenizer_text import UTF8_IGNORE, UTF8_REPLACE, UTF8_STRICT

comptime CODEC_UTF8 = 0
comptime CODEC_LATIN1 = 1
comptime CODEC_ASCII = 2
comptime CODEC_UTF16 = 3
comptime CODEC_UTF16_LE = 4
comptime CODEC_UTF16_BE = 5

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def text_codec(name: String) -> Int:
    """The CODEC_* of a codec's name, -1 for one not served. Once per call."""
    var plain = name.lower().replace("-", "_").replace(" ", "_")
    if plain == "utf_8" or plain == "utf8" or plain == "u8" or plain == "utf" or plain == "cp65001":
        return CODEC_UTF8
    if (plain == "latin_1" or plain == "latin1" or plain == "latin" or plain == "l1" or plain == "iso_8859_1"
            or plain == "iso8859_1" or plain == "iso8859" or plain == "8859" or plain == "cp819"):
        return CODEC_LATIN1
    if plain == "ascii" or plain == "us_ascii" or plain == "646":
        return CODEC_ASCII
    if plain == "utf_16" or plain == "utf16" or plain == "u16":
        return CODEC_UTF16
    if plain == "utf_16_le" or plain == "utf_16le":
        return CODEC_UTF16_LE
    if plain == "utf_16_be" or plain == "utf_16be":
        return CODEC_UTF16_BE
    return -1


def _put(mut dst: List[UInt8], cp: Int):
    """Character `cp` as UTF-8."""
    if cp < 0x80:
        dst.append(UInt8(cp))
    elif cp < 0x800:
        dst.append(UInt8(0xC0 | (cp >> 6)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        dst.append(UInt8(0xE0 | (cp >> 12)))
        dst.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        dst.append(UInt8(0xF0 | (cp >> 18)))
        dst.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        dst.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        dst.append(UInt8(0x80 | (cp & 0x3F)))


def _bad(codec: String, src: _U8P, start: Int, end: Int, reason: String, policy: Int, mut dst: List[UInt8]) raises:
    """The undecodable bytes [start, end) by the policy; strict: Python's words, one byte by its value, several by their
    places."""
    if policy == UTF8_REPLACE:
        _put(dst, 0xFFFD)
        return
    if policy == UTF8_IGNORE:
        return
    var text = "UnicodeDecodeError: '" + codec + "' codec can't decode "
    if end - start == 1:
        var b = Int(src[unsafe_offset=start])
        var digits = String("0123456789abcdef").as_bytes()
        var two: List[UInt8] = [digits[b >> 4], digits[b & 15]]
        text += "byte 0x" + String(StringSlice(unsafe_from_utf8=Span(two))) + " in position " + String(start)
    else:
        text += "bytes in position " + String(start) + "-" + String(end - 1)
    raise Error(text + ": " + reason)


def _utf16(src: _U8P, n: Int, codec: Int, policy: Int, mut dst: List[UInt8]) raises:
    var at = 0
    var big = codec == CODEC_UTF16_BE
    if codec == CODEC_UTF16 and n >= 2:
        var first = Int(src[unsafe_offset=0]) | (Int(src[unsafe_offset=1]) << 8)
        if first == 0xFEFF or first == 0xFFFE:
            big = first == 0xFFFE
            at = 2
    var high = 0 if big else 1  # the place of a unit's high byte
    var name = String("utf-16-be") if big else String("utf-16-le")
    while at + 1 < n:  # serial by nature: a surrogate takes the unit after it
        var unit = (Int(src[unsafe_offset=at + high]) << 8) | Int(src[unsafe_offset=at + 1 - high])
        if unit < 0xD800 or unit > 0xDFFF:
            _put(dst, unit)
            at += 2
            continue
        if unit > 0xDBFF:
            _bad(name, src, at, at + 2, "illegal encoding", policy, dst)
            at += 2
            continue
        if at + 3 >= n:
            _bad(name, src, at, n, "unexpected end of data", policy, dst)
            return
        var low = (Int(src[unsafe_offset=at + 2 + high]) << 8) | Int(src[unsafe_offset=at + 3 - high])
        if low < 0xDC00 or low > 0xDFFF:
            _bad(name, src, at, at + 2, "illegal UTF-16 surrogate", policy, dst)
            at += 2
            continue
        _put(dst, 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00))
        at += 4
    if at < n:
        _bad(name, src, at, n, "truncated data", policy, dst)


def text_decode_into(address: Int, n: Int, codec: Int, policy: Int, mut dst: List[UInt8]) raises:
    """The `n` bytes at `address` in `codec` (not CODEC_UTF8), appended to `dst` as UTF-8."""
    if n <= 0:
        return
    var src = _U8P(unsafe_from_address=address)
    dst.reserve(len(dst) + n)  # (a character above 127 may still grow it)
    if codec >= CODEC_UTF16:
        _utf16(src, n, codec, policy, dst)
        return
    for i in range(n):  # native data loop (one document's bytes)
        var b = Int(src[unsafe_offset=i])
        if b >= 0x80 and codec == CODEC_ASCII:
            _bad(String("ascii"), src, i, i + 1, "ordinal not in range(128)", policy, dst)
        else:
            _put(dst, b)


def text_docs_decoded(at: Int, sizes: Int, count: Int, codec: Int, policy: Int, mut starts: List[Int],
                      mut counts: List[Int]) raises -> List[UInt8]:
    """The `count` documents whose addresses lie at `at` and byte counts at `sizes`, decoded one behind another; `starts` and
    `counts` become their addresses in the answer and their byte counts. The first document in order that 'strict' refuses is
    the one raised, whatever the cores. Once per call with another codec than UTF-8."""
    var made = List[List[UInt8]](capacity=count)
    for _ in range(count):  # driver-loop: over the documents' empty lists
        made.append(List[UInt8]())
    var refused = List[Int](length=max(count, 1), fill=0)
    var total = 0
    var size_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes)
    for k in range(count):  # small-loop(the documents: one size each, the work of the pass below)
        total += size_words[unsafe_offset=k]
    var into = rebind[MutPointer[List[UInt8], MutUntrackedOrigin]](made.unsafe_ptr())
    var flags = Int(refused.unsafe_ptr())

    def _one(k: Int) {imm at, imm sizes, imm into, imm flags, imm codec, imm policy}:
        try:
            text_decode_into(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k],
                             MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes)[unsafe_offset=k], codec, policy,
                             into[unsafe_offset=k])
        except:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=flags)[unsafe_offset=k] = 1

    host_parallelize(_one, count, 4 * total)
    counts = List[Int](length=count, fill=0)
    var places = List[Int](length=count, fill=0)
    var bytes = 0
    for k in range(count):  # small-loop(the documents: one place each)
        if refused[k] != 0:
            var again = List[UInt8]()
            text_decode_into(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k],
                             size_words[unsafe_offset=k], codec, UTF8_STRICT, again)  # raises the document's own words
        places[k] = bytes
        counts[k] = len(made[k])
        bytes += counts[k]
    var joined = List[UInt8](length=max(bytes, 1), fill=UInt8(0))
    var base = Int(joined.unsafe_ptr())
    var places_at = Int(places.unsafe_ptr())

    def _move(k: Int) {imm into, imm base, imm places_at}:
        ref one = into[unsafe_offset=k]
        unsafe_memcpy(dest=_U8P(unsafe_from_address=base + MutPointer[Int, MutUntrackedOrigin](
            unsafe_from_address=places_at)[unsafe_offset=k]), src=one.unsafe_ptr(), count=len(one))

    host_parallelize(_move, count, bytes)
    for k in range(count):  # small-loop(the documents: one address each)
        places[k] += base
    _ = len(made)  # read through its address by the tasks above
    swap(starts, places)
    return joined^
