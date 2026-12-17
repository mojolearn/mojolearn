# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DICOM ENCAPSULATED PIXEL DATA AND THE JPEG-FAMILY DISPATCH (lane dicom-jpeg, 2026-12-07).

THE TRANSFER SYNTAXES (`jpeg_ts_decoded`, `jpeg_ts_is_jpeg2000`): decoded are JPEG Baseline (Process 1,
1.2.840.10008.1.2.4.50), JPEG Extended (Process 2 and 4, .51), JPEG Lossless (Process 14, .57), JPEG Lossless
first-order prediction (Process 14 SV1, .70), JPEG-LS Lossless (.80) and JPEG-LS Near-Lossless (.81); JPEG 2000
(.90, .91, Part 2 .92, .93, High-Throughput .201, .202, .203) is refused by name: the JPEG 2000 codec is not included.

THE FRAMES (`encap_frame_spans`, DICOM PS3.5 A.4): the encapsulated value is a sequence of items, the first the Basic
Offset Table (empty or one 32-bit little-endian offset per frame, each from the first fragment's item tag), the
others the fragments, ended by the Sequence Delimitation Item. Frame k is the fragments whose item offsets lie in
[offset k, offset k + 1) when the table is given; else every fragment for a single frame; else one fragment per frame
when their counts agree; else (JPEG only) a frame ends with the fragment whose data, less its trailing zero padding,
ends in the EOI marker 0xFF 0xD9 (pydicom's rule). A frame is a list of (start, length) spans of the file's bytes.

THE DISPATCH (`jpeg_decode_frame`): the frame's own SOF picks the decoder (medimg/jpeg_dct.mojo for SOF0 / SOF1,
medimg/jpeg_lossless.mojo for SOF3, medimg/jpeg_ls.mojo for SOF55); its size, components and precision must fit the
DICOM image (jpeg_check_frame). A frame of several fragments is joined once into one buffer; a frame of one fragment
is decoded where it lies.

CARE: each frame is one independent unit; the caller (medimg/formats_dicom.mojo `_decode_all`) runs every frame of
every file of a read as one parallel split, once per file at the read."""
from formats.jpeg_base import (
    jpeg_open, jpeg_next_scan, jpeg_check_frame, jpeg_byte, M_SOF0, M_SOF1, M_SOF3, M_SOF55,
)
from formats.jpeg_dct import jpeg_dct_decode
from formats.jpeg_lossless import jpeg_lossless_decode
from formats.jpeg_ls import jpeg_ls_decode
from std.memory import unsafe_memcpy

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def jpeg_ts_decoded(ts: String) -> Bool:
    """A JPEG-family transfer syntax this lane decodes (module note)."""
    return (ts == "1.2.840.10008.1.2.4.50" or ts == "1.2.840.10008.1.2.4.51" or ts == "1.2.840.10008.1.2.4.57"
            or ts == "1.2.840.10008.1.2.4.70" or ts == "1.2.840.10008.1.2.4.80" or ts == "1.2.840.10008.1.2.4.81")


def jpeg_ts_samples_per_byte(ts: String) -> Int:
    """The most samples one byte of a complete frame of this transfer syntax decodes to (SAFE INPUT, w462,
    2026-12-17: the frame buffer is sized from the 16-bit Rows x Columns only when the frame's bytes can hold them).
    Sequential DCT: every 8 x 8 block takes a DC code and an AC code (Huffman codes are at least one bit), 64 samples
    per two bits; lossless: a Huffman code per sample, eight per byte; JPEG-LS: in run mode one bit covers up to
    2^J samples, J at most 15 (T.87 table A.1)."""
    if ts == "1.2.840.10008.1.2.4.50" or ts == "1.2.840.10008.1.2.4.51":
        return 256
    if ts == "1.2.840.10008.1.2.4.57" or ts == "1.2.840.10008.1.2.4.70":
        return 8
    return 8 * 32768


def jpeg_ts_is_jpeg2000(ts: String) -> Bool:
    """A JPEG 2000 transfer syntax (refused by name)."""
    return (ts == "1.2.840.10008.1.2.4.90" or ts == "1.2.840.10008.1.2.4.91" or ts == "1.2.840.10008.1.2.4.92"
            or ts == "1.2.840.10008.1.2.4.93" or ts == "1.2.840.10008.1.2.4.201" or ts == "1.2.840.10008.1.2.4.202"
            or ts == "1.2.840.10008.1.2.4.203")


@always_inline
def _u32le(addr: Int, at: Int) -> Int:
    return (jpeg_byte(addr, at) | (jpeg_byte(addr, at + 1) << 8) | (jpeg_byte(addr, at + 2) << 16)
            | (jpeg_byte(addr, at + 3) << 24))


def _ends_with_eoi(addr: Int, start: Int, length: Int) -> Bool:
    """The fragment's data, less its trailing zero padding, ends with 0xFF 0xD9."""
    var last = start + length - 1
    while last > start and jpeg_byte(addr, last) == 0:  # small-loop(a fragment's trailing padding: a byte or two)
        last -= 1
    return last > start and jpeg_byte(addr, last) == 0xD9 and jpeg_byte(addr, last - 1) == 0xFF


def encap_frame_spans(addr: Int, value_at: Int, end: Int, frames: Int, jpeg: Bool, what: String) raises -> List[
        List[Int]]:
    """The frames of the encapsulated value starting at `value_at` (module note, THE FRAMES): frame k's spans as
    [start, length, start, length, ...]."""
    var offsets = List[Int]()
    var frag_start = List[Int]()
    var frag_len = List[Int]()
    var frag_item = List[Int]()
    var pos = value_at
    var index = 0
    var first_item = -1
    while pos + 8 <= end:  # driver-loop: over the encapsulated value's items (the offset table and the fragments)
        var tag = (((jpeg_byte(addr, pos + 1) << 8) | jpeg_byte(addr, pos)) << 16) | (
            (jpeg_byte(addr, pos + 3) << 8) | jpeg_byte(addr, pos + 2))
        var n = _u32le(addr, pos + 4)
        if tag == 0xFFFEE0DD:
            break
        if tag != 0xFFFEE000 or n == 0xFFFFFFFF or pos + 8 + n > end:
            raise Error("ValueError: " + what + ": the encapsulated Pixel Data holds a malformed item")
        if index == 0:
            for k in range(n // 4):  # small-loop(the Basic Offset Table: one word per frame)
                offsets.append(_u32le(addr, pos + 8 + 4 * k))
        else:
            if first_item < 0:
                first_item = pos
            frag_item.append(pos - first_item)
            frag_start.append(pos + 8)
            frag_len.append(n)
        index += 1
        pos += 8 + n
    var count = len(frag_start)
    if count == 0:
        raise Error("ValueError: " + what + ": the encapsulated Pixel Data holds no fragment")
    var out = List[List[Int]]()
    if len(offsets) > 0:
        if len(offsets) < frames:
            raise Error("ValueError: " + what + ": the Basic Offset Table gives " + String(len(offsets))
                + " offsets for " + String(frames) + " frames")
        # the fragments' item offsets ascend: one walk over them for all frames (was every fragment per frame); an
        # offset below the previous frame's starts the walk again
        var f0 = 0
        for k in range(frames):  # driver-loop: over the frames
            var lo = offsets[k]
            var hi = offsets[k + 1] if k + 1 < len(offsets) else -1
            if k > 0 and lo < offsets[k - 1]:
                f0 = 0
            while f0 < count and frag_item[f0] < lo:  # driver-loop: over the fragments before this frame
                f0 += 1
            var spans = List[Int]()
            var f = f0
            while f < count and (hi < 0 or frag_item[f] < hi):  # driver-loop: over this frame's fragments
                spans.append(frag_start[f])
                spans.append(frag_len[f])
                f += 1
            if len(spans) == 0:
                raise Error("ValueError: " + what + ": the Basic Offset Table's frame " + String(k)
                    + " starts at no fragment")
            out.append(spans^)
        return out^
    if frames == 1:
        var spans = List[Int]()
        for f in range(count):  # driver-loop: over the fragments
            spans.append(frag_start[f])
            spans.append(frag_len[f])
        out.append(spans^)
        return out^
    if count == frames:
        for f in range(count):  # driver-loop: over the fragments, one frame each
            var spans: List[Int] = [frag_start[f], frag_len[f]]
            out.append(spans^)
        return out^
    if not jpeg:
        raise Error("ValueError: " + what + ": the encapsulated Pixel Data has " + String(count) + " fragments for "
            + String(frames) + " frames and no Basic Offset Table")
    var spans = List[Int]()
    for f in range(count):  # driver-loop: over the fragments
        spans.append(frag_start[f])
        spans.append(frag_len[f])
        if _ends_with_eoi(addr, frag_start[f], frag_len[f]):
            out.append(spans^)
            spans = List[Int]()
    if len(spans) > 0 or len(out) != frames:
        raise Error("ValueError: " + what + ": the encapsulated Pixel Data's fragments hold " + String(len(out))
            + " JPEG frames, the image " + String(frames))
    return out^


def encap_frame_bytes(addr: Int, spans: List[Int]) -> List[UInt8]:
    """A frame of several fragments joined (one copy, once per frame)."""
    var total = 0
    for s in range(len(spans) // 2):  # small-loop(the frame's fragments)
        total += spans[2 * s + 1]
    # one block copy per fragment (was one append per byte); unfilled, every byte is copied
    var out = List[UInt8](unsafe_uninit_length=total)
    var at = 0
    for s in range(len(spans) // 2):  # small-loop(the frame's fragments)
        var n = spans[2 * s + 1]
        if n > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(out.unsafe_ptr()) + at),
                          src=_U8P(unsafe_from_address=addr + spans[2 * s]), count=n)
        at += n
    return out^


def jpeg_decode_frame(addr: Int, size: Int, rows: Int, cols: Int, samples: Int, item: Int, photometric: String,
                      dst: Int, what: String) raises:
    """One JPEG-family frame (`size` bytes at `addr`) into `dst`: rows x cols pixels of `samples` little-endian words
    of `item` bytes (module note, THE DISPATCH)."""
    var st = jpeg_open(addr, size, what)
    if not jpeg_next_scan(st):
        raise st.fail("the JPEG data holds no scan")
    jpeg_check_frame(st, rows, cols, samples, item)
    if st.sof == M_SOF0 or st.sof == M_SOF1:
        jpeg_dct_decode(st, dst, item, photometric)
    elif st.sof == M_SOF3:
        jpeg_lossless_decode(st, dst, item)
    elif st.sof == M_SOF55:
        jpeg_ls_decode(st, dst, item)
    else:
        raise st.fail("the JPEG frame's process is not decoded")
