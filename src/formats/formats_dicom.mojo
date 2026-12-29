# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DICOM SERIES READ AND WRITE IN CORE (lane core-formats, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 39):
what bindings/mojolearn/adapters/medimage.py did through pydicom and nibabel.nicom (`_dicom_files`, `_dicom`,
`write_dicom`), Python-free.

READ (pydicom's dcmread without force, nibabel's dicomwrappers.Wrapper):
  the files: a directory's regular files in sorted name order except DICOMDIR, a list of files, or one file; each a
    DICOM Part 10 file (128-byte preamble, "DICM", the group 0002 meta in Explicit VR Little Endian), its dataset in
    Implicit VR Little Endian, Explicit VR Little Endian, Deflated Explicit VR Little Endian (the dataset inflated
    once), Explicit VR Big Endian, or RLE Lossless (lane formats2: the encapsulated frame's fragments joined, its
    64-byte RLE header's segments PackBits-decoded, most significant byte first, as pydicom's RLE decoder), or (lane
    dicom-jpeg) JPEG Baseline, JPEG Extended (12-bit), JPEG Lossless (Process 14 and SV1) or JPEG-LS (lossless and
    near-lossless), decoded by the Mojo decoders medimg/jpeg_*.mojo (no third-party codec; medimg/jpeg_frames.mojo
    names the syntaxes and splits the frames); JPEG 2000 is refused by name (its codec is not included), the other
    compressed syntaxes as needing a codec. An encapsulated file's frames are decoded once per file at the read, every
    frame of every file of the read one task of one parallel split (`_decode_all`);
  the series: every file `is_same_series` as the first (SeriesInstanceUID, SeriesNumber, ImageType equal; (Rows,
    Columns) equal; ImageOrientationPatient and the voxel sizes numpy-allclose), else refused in Python's words;
  the order: with more than one file, by `slice_indicator` (ImagePositionPatient . the slice normal, the normal
    cross(column cosines, row cosines)), Python's stable sort; a file with no position or orientation is refused;
  the voxels: one 2-D plane per file (SamplesPerPixel 1, one frame, no per-frame groups, not a mosaic; else refused
    in Python's words), BitsAllocated 1 / 8 / 16 / 32 / 64, PixelRepresentation the sign, or Float (32) or Double Float
    (64) Pixel Data, the forms pydicom reads into an array (`_bits_check`), then nibabel's `_scale_data`:
    float(RescaleSlope, 1), float(RescaleIntercept, 0); x * slope (+ inter) in float64 when either is not identity.
    An image is that rounded once to float32, (n_slices, 1, rows, columns); a mask (n_slices, rows, columns) int64
    when unscaled (its stored type named in `dtype`), else float64;
  the geometry of the first file: the affine [R * (row spacing, column spacing, slice spacing) | position] with R's
    columns the column cosines, the row cosines and the normal (nibabel's rotation_matrix, refused when R R^T is not
    within 5e-5 of the identity), the slice spacing SpacingBetweenSlices, else SliceThickness, else 1; the
    orientation aff2axcodes with the LPS labels; slice_axis 2.
WRITE (`write_dicom`): one file per slice, `mask_00000.dcm` ..., each the source slice's dataset (re-read from the
  file the series was read from) with the source's pixel description elements left out (Python's
  `_SOURCE_PIXEL_ELEMENTS`), its pixel module set as pydicom's `set_pixel_data(pixels, "MONOCHROME2", 16)` sets it
  (unsigned 16-bit, one sample, the labels' words as numpy's astype(uint16) gives them), RescaleSlope 1 and
  RescaleIntercept 0 when the source has either, a new series (SeriesInstanceUID, SeriesDescription, ImageType
  DERIVED\\SECONDARY), a new SOPInstanceUID and a SourceImageSequence item naming the source image; the file meta's
  MediaStorage UIDs follow, its transfer syntax is the source's (lane formats2: a deflated source is written deflated,
  as pydicom's save_as deflates a Deflated dataset (raw deflate, zlib's default level, padded to an even length); an
  RLE or JPEG-family source is written Explicit VR Little Endian, as set_pixel_data sets it for a compressed syntax
  (its pixels are not decoded for the write); a big-endian
  source is refused, as set_pixel_data refuses a big-endian dataset). THE UIDS are "2.25." UUID-form OIDs derived from a SHA-256 of the source
  instances, the description and the labels (pydicom's `generate_uid(entropy_srcs=...)` form, under the
  registration-free 2.25 root instead of pydicom's own): the same call writes the same files on every column.

CARE: once per file: one read, one parse of its top-level elements (values skipped by length, never decoded but the
few the series needs); the plane decode and the file writes split across the host's workers by file
(`host_parallelize`: independent slices). State: none."""
from std.memory import bitcast
from std.os import listdir
from std.os.path import isfile
from std.builtin.sort import sort
# contraction census (lane w95-census-d, 2026-12-14; cpc1-0018: _normal 3/0): the geometry's products that feed an add
# or a subtract (the slice normal, the slice order key, the orthogonality check, allclose's tolerance) are pinned
# (two roundings, numpy's); bits change on every column together (host code, once per file)
from checks.numerics import pinned_mul_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.tensor_view import shape_text
from core.member_schema_text import schema_repr_text, schema_parse_float, schema_parse_int
from core.sha256 import sha256_hex, sha256_hex_addr
from formats.formats_io import (
    MiVolume, MI_OUT_F32, MI_OUT_F64, MI_OUT_I64, mi_file_bytes, mi_write_file, mi_make_dirs, mi_join, mi_inflate,
    mi_deflate, mi_ascii, mi_text_bytes, mi_u16, mi_u32, mi_append_u16, mi_append_u32,
)
from formats.formats_orient import mi_axcodes
from formats.jpeg_base import JPEG_CONVERT
from formats.jpeg_frames import (
    jpeg_ts_decoded, jpeg_ts_is_jpeg2000, encap_frame_spans, encap_frame_bytes, jpeg_decode_frame,
    jpeg_ts_samples_per_byte,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

comptime TS_IMPLICIT_LE = "1.2.840.10008.1.2"
comptime TS_EXPLICIT_LE = "1.2.840.10008.1.2.1"
comptime TS_DEFLATED_LE = "1.2.840.10008.1.2.1.99"
comptime TS_EXPLICIT_BE = "1.2.840.10008.1.2.2"
comptime TS_RLE = "1.2.840.10008.1.2.5"

# the tags this reader and writer name (group << 16 | element)
comptime T_IMAGE_TYPE = 0x00080008
comptime T_SOP_CLASS = 0x00080016
comptime T_SOP_INSTANCE = 0x00080018
comptime T_SERIES_DESCRIPTION = 0x0008103E
comptime T_REF_SOP_CLASS = 0x00081150
comptime T_REF_SOP_INSTANCE = 0x00081155
comptime T_SOURCE_IMAGE_SEQUENCE = 0x00082112
comptime T_SLICE_THICKNESS = 0x00180050
comptime T_SPACING_BETWEEN = 0x00180088
comptime T_SERIES_INSTANCE = 0x0020000E
comptime T_SERIES_NUMBER = 0x00200011
comptime T_POSITION = 0x00200032
comptime T_ORIENTATION = 0x00200037
comptime T_SAMPLES = 0x00280002
comptime T_PHOTOMETRIC = 0x00280004
comptime T_PLANAR = 0x00280006
comptime T_FRAMES = 0x00280008
comptime T_ROWS = 0x00280010
comptime T_COLUMNS = 0x00280011
comptime T_PIXEL_SPACING = 0x00280030
comptime T_BITS_ALLOCATED = 0x00280100
comptime T_BITS_STORED = 0x00280101
comptime T_HIGH_BIT = 0x00280102
comptime T_PIXEL_REPRESENTATION = 0x00280103
comptime T_RESCALE_INTERCEPT = 0x00281052
comptime T_RESCALE_SLOPE = 0x00281053
comptime T_PER_FRAME = 0x52009230
comptime T_FLOAT_PIXEL_DATA = 0x7FE00008
comptime T_DOUBLE_PIXEL_DATA = 0x7FE00009
comptime T_PIXEL_DATA = 0x7FE00010
comptime T_ITEM = 0xFFFEE000
comptime T_ITEM_END = 0xFFFEE00D
comptime T_SEQUENCE_END = 0xFFFEE0DD
comptime _UNDEFINED = 0xFFFFFFFF


@always_inline
def _long_vr(vr: String) -> Bool:
    """The explicit VRs with a reserved word and a 32-bit length."""
    return (vr == "OB" or vr == "OW" or vr == "OF" or vr == "OD" or vr == "OL" or vr == "OV" or vr == "SQ"
            or vr == "UN" or vr == "UT" or vr == "UC" or vr == "UR" or vr == "SV" or vr == "UV")


@always_inline
def _source_pixel_element(tag: Int) -> Bool:
    """Python's `_SOURCE_PIXEL_ELEMENTS`: WindowCenter, WindowWidth, WindowCenterWidthExplanation, VOILUTSequence,
    ModalityLUTSequence, RescaleType, SmallestImagePixelValue, LargestImagePixelValue, PixelPaddingValue,
    PixelPaddingRangeLimit."""
    return (tag == 0x00281050 or tag == 0x00281051 or tag == 0x00281055 or tag == 0x00283010 or tag == 0x00283000
            or tag == 0x00281054 or tag == 0x00280106 or tag == 0x00280107 or tag == 0x00280120 or tag == 0x00280121)


struct DcmElem(Copyable, Movable):
    """One top-level element: its tag, its VR ("" in an implicit dataset), the byte where its header starts, where
    its value starts, its value length (-1 undefined) and the byte after it."""
    var tag: Int
    var vr: String
    var start: Int
    var value_at: Int
    var length: Int
    var end: Int

    def __init__(out self, tag: Int, var vr: String, start: Int, value_at: Int, length: Int, end: Int):
        self.tag = tag
        self.vr = vr^
        self.start = start
        self.value_at = value_at
        self.length = length
        self.end = end


struct DcmFile(Movable):
    """One DICOM file: `data` its bytes, `meta` its group 0002 elements (in `data`), `body` the dataset's bytes (a
    deflated dataset inflated; else `data` again from `body_at`), `elems` the dataset's top-level elements (in
    `body`)."""
    var path: String
    var data: List[UInt8]
    var body: List[UInt8]
    var inflated: Bool
    var body_at: Int
    var meta: List[DcmElem]
    var elems: List[DcmElem]
    var ts: String
    var explicit: Bool
    var big: Bool
    var encapsulated: Bool
    var pixels: List[UInt8]

    def __init__(out self, var path: String):
        self.path = path^
        self.data = List[UInt8]()
        self.body = List[UInt8]()
        self.inflated = False
        self.body_at = 0
        self.meta = List[DcmElem]()
        self.elems = List[DcmElem]()
        self.ts = String("")
        self.explicit = True
        self.big = False
        self.encapsulated = False
        self.pixels = List[UInt8]()

    def bytes_addr(self) -> Int:
        """The address of the dataset's byte 0 (element offsets are from here)."""
        if self.inflated:
            return Int(self.body.unsafe_ptr())
        return Int(self.data.unsafe_ptr())

    def find(self, tag: Int) -> Int:
        """The index of top-level element `tag`, -1 when absent (a scan of the top-level elements; once per value
        read, a few per file)."""
        for k in range(len(self.elems)):  # small-loop(one file's top-level elements, once per value asked)
            if self.elems[k].tag == tag:
                return k
            if self.elems[k].tag > tag:
                return -1
        return -1


@always_inline
def _byte(addr: Int, at: Int) -> Int:
    return Int(_U8P(unsafe_from_address=addr)[unsafe_offset=at])


@always_inline
def _w16(addr: Int, at: Int, big: Bool) -> Int:
    if big:
        return (_byte(addr, at) << 8) | _byte(addr, at + 1)
    return _byte(addr, at) | (_byte(addr, at + 1) << 8)


@always_inline
def _w32(addr: Int, at: Int, big: Bool) -> Int:
    if big:
        return (_w16(addr, at, True) << 16) | _w16(addr, at + 2, True)
    return _w16(addr, at, False) | (_w16(addr, at + 2, False) << 16)


def _element_head(addr: Int, size: Int, at: Int, explicit: Bool, big: Bool) raises -> DcmElem:
    """The header of the element that starts at `at`: its value's span checked inside `size` when its length is
    defined (`length` -1 and `end` its value's first byte when undefined: the caller skips the items)."""
    if at + 8 > size:
        raise Error("ValueError: the DICOM data set ends inside an element header")
    var tag = (_w16(addr, at, big) << 16) | _w16(addr, at + 2, big)
    if tag == T_ITEM or tag == T_ITEM_END or tag == T_SEQUENCE_END:
        var n = _w32(addr, at + 4, big)
        return DcmElem(tag, String(""), at, at + 8, -1 if n == _UNDEFINED else n, at + 8)
    var vr = String("")
    var value_at = at + 8
    var length = 0
    if explicit:
        var raw = List[UInt8]()
        raw.append(UInt8(_byte(addr, at + 4)))
        raw.append(UInt8(_byte(addr, at + 5)))
        vr = String(StringSlice(unsafe_from_utf8=Span(raw)))
        if _long_vr(vr):
            if at + 12 > size:
                raise Error("ValueError: the DICOM data set ends inside an element header")
            length = _w32(addr, at + 8, big)
            value_at = at + 12
        else:
            length = _w16(addr, at + 6, big)
    else:
        length = _w32(addr, at + 4, big)
    if length == _UNDEFINED:
        return DcmElem(tag, vr^, at, value_at, -1, value_at)
    if value_at + length > size:
        raise Error("ValueError: the DICOM element (" + _tag_text(tag) + ") runs past the end of the file")
    return DcmElem(tag, vr^, at, value_at, length, value_at + length)


def _element_at(addr: Int, size: Int, at: Int, explicit: Bool, big: Bool) raises -> DcmElem:
    """The element whose header starts at `at`; its end found by skipping an undefined length's items."""
    var e = _element_head(addr, size, at, explicit, big)
    if e.length == -1 and e.tag != T_ITEM and e.tag != T_ITEM_END and e.tag != T_SEQUENCE_END:
        # a sequence, encapsulated pixel data, or an explicit UN holding implicit VR Little Endian items
        e.end = _skip_items(addr, size, e.value_at, explicit and e.vr != "UN", big and e.vr != "UN")
    return e^


def _skip_items(addr: Int, size: Int, at: Int, explicit: Bool, big: Bool) raises -> Int:
    """The byte after the Sequence Delimitation Item of the undefined-length value starting at `at`: each item
    skipped by its length, or element by element up to its Item Delimitation.

    SAFE INPUT (w462, 2026-12-17): nested undefined-length sequences are walked with an explicit stack (was one
    recursion through _element_at per level: a file of nested empty sequences, twenty bytes a level, overflowed the
    stack). Every step moves `pos` forward by at least eight bytes, so the walk ends within size / 8 steps."""
    # one level per open undefined-length value: kind 0 a sequence (its items), kind 1 an item (its elements), with
    # the byte order and VR form its contents are read in
    var kinds = List[Int]()
    var forms = List[Int]()  # bit 0 explicit, bit 1 big-endian
    kinds.append(0)
    forms.append((1 if explicit else 0) | (2 if big else 0))
    var pos = at
    while len(kinds) > 0:  # driver-loop: over the items and elements of one undefined-length value, every level
        var top = len(kinds) - 1
        var ex = (forms[top] & 1) != 0
        var bg = (forms[top] & 2) != 0
        if pos + 8 > size:
            if kinds[top] == 0:
                raise Error("ValueError: the DICOM data set ends inside a sequence")
            raise Error("ValueError: the DICOM data set ends inside a sequence item")
        var tag = (_w16(addr, pos, bg) << 16) | _w16(addr, pos + 2, bg)
        if kinds[top] == 0:
            var n = _w32(addr, pos + 4, bg)
            if tag == T_SEQUENCE_END:
                pos += 8
                _ = kinds.pop()
                _ = forms.pop()
                continue
            if tag != T_ITEM:
                raise Error("ValueError: the DICOM sequence holds element (" + _tag_text(tag)
                    + ") where an item belongs")
            pos += 8
            if n != _UNDEFINED:
                pos += n
                continue
            kinds.append(1)
            forms.append(forms[top])
            continue
        if tag == T_ITEM_END:
            pos += 8
            _ = kinds.pop()
            _ = forms.pop()
            continue
        var e = _element_head(addr, size, pos, ex, bg)
        pos = e.end
        if e.length == -1 and e.tag != T_ITEM and e.tag != T_SEQUENCE_END:
            kinds.append(0)
            forms.append((1 if ex and e.vr != "UN" else 0) | (2 if bg and e.vr != "UN" else 0))
    return pos


def _tag_text(tag: Int) -> String:
    """A tag as pydicom prints it: (gggg,eeee) in upper-case hex."""
    var digits = String("0123456789ABCDEF")
    var out = String("")
    for k in range(8):  # small-loop(eight hex digits)
        var d = (tag >> (4 * (7 - k))) & 15
        out += String(digits[byte=d:d + 1])
        if k == 3:
            out += ","
    return out


def dicom_open(path: String) raises -> DcmFile:
    """The file at `path` parsed: its meta and its dataset's top-level elements (module note, READ), an encapsulated
    file's pixels decoded."""
    return dicom_parse(path, True)


def _rle_decode(addr: Int, size: Int, rows: Int, cols: Int, bits: Int, dst: Int, path: String) raises:
    """One RLE Lossless frame (DICOM PS3.5 annex G; `size` bytes at `addr`) as little-endian pixel words into `dst`
    (every byte written here, or refused): the header's segment count must be the bytes per pixel; segment s (most significant byte
    first) PackBits-decoded into byte (item - 1 - s) of each pixel; a segment shorter than the plane refused in
    pydicom's words, a longer one cut."""
    var item = bits // 8
    var plane = rows * cols
    var out = _U8P(unsafe_from_address=dst)
    if size < 64:
        raise Error("ValueError: " + path + ": the RLE frame is shorter than its 64-byte header")
    var count = _w32(addr, 0, False)
    if count != item:
        raise Error("ValueError: The number of RLE segments (" + String(count) + ") doesn't match the expected "
            + "number of segments (" + String(item) + ") for " + path)
    var offsets = List[Int](length=count + 1, fill=size)
    for s in range(count):  # small-loop(the segments' offsets)
        offsets[s] = _w32(addr, 4 + 4 * s, False)
    for s in range(count):  # small-loop(the segments: one per byte of a pixel)
        var p = offsets[s]
        var stop = min(offsets[s + 1] if s + 1 < count else size, size)
        var lane = item - 1 - s
        var written = 0
        while p < stop and written < plane:  # driver-loop: over one segment's runs
            var n = _byte(addr, p)
            p += 1
            if n < 128:
                var copy = min(n + 1, stop - p)
                for k in range(copy):  # small-loop(one literal run: at most 128 bytes)
                    if written < plane:
                        out[unsafe_offset=written * item + lane] = UInt8(_byte(addr, p + k))
                        written += 1
                p += n + 1
            elif n > 128:
                if p >= stop:
                    break
                var value = UInt8(_byte(addr, p))
                p += 1
                for _k in range(257 - n):  # small-loop(one replicate run: at most 128 bytes)
                    if written < plane:
                        out[unsafe_offset=written * item + lane] = value
                        written += 1
        if written < plane:
            raise Error("ValueError: The amount of decoded RLE segment data doesn't match the expected amount ("
                + String(written) + " vs. " + String(plane) + " bytes) in " + path)


def _pixel_plan(mut f: DcmFile) raises -> List[List[Int]]:
    """The frames of an encapsulated file to decode (their fragments' spans, medimg/jpeg_frames.mojo
    encap_frame_spans), `f.pixels` sized for them; none for an uncompressed file or one _plane_check will
    refuse (no pixels, other bits, several samples or frames: it is left undecoded for that refusal)."""
    if not f.encapsulated:
        return List[List[Int]]()
    var k = f.find(T_PIXEL_DATA)
    var bits = dicom_us(f, T_BITS_ALLOCATED, 0)
    var samples = dicom_us(f, T_SAMPLES, 1)
    var frames = dicom_numbers(f, T_FRAMES)
    var one_frame = len(frames) == 0 or frames[0] <= 1.0
    if k < 0 or not (bits == 8 or bits == 16 or bits == 32 or (bits == 64 and f.ts == TS_RLE)) or samples != 1 or not one_frame:
        return List[List[Int]]()
    var n_frames = 1
    var spans = encap_frame_spans(f.bytes_addr(), f.elems[k].value_at, f.elems[k].end, n_frames, f.ts != TS_RLE,
                                  f.path)
    # 16-bit Rows and Columns, one sample of at most eight bytes: the product cannot wrap
    var frame_bytes = n_frames * dicom_us(f, T_ROWS, 0) * dicom_us(f, T_COLUMNS, 0) * samples * (bits // 8)
    # SAFE INPUT (w462, 2026-12-17): the buffer is allocated only when the frame's bytes can decode to it (the codec's
    # largest ratio: RLE's replicate run gives 128 bytes for 2, the JPEG family jpeg_ts_samples_per_byte); a header
    # naming 65535 x 65535 pixels over a few bytes of data is refused here, before a 17 GB allocation
    var held = 0
    for s in range(len(spans[0]) // 2):  # small-loop(the frame's fragments)
        held += spans[0][2 * s + 1]
    var ratio = 64 if f.ts == TS_RLE else jpeg_ts_samples_per_byte(f.ts) * (bits // 8)
    if frame_bytes > ratio * held:
        raise Error("ValueError: " + f.path + ": the compressed frame's " + String(held) + " bytes cannot hold the "
            + String(dicom_us(f, T_ROWS, 0)) + " x " + String(dicom_us(f, T_COLUMNS, 0)) + " image")
    # unfilled: a decoded frame writes every byte of its place (RLE: each segment its whole byte lane, else refused;
    # the JPEG decoders: every sample's whole word), and a frame that fails refuses the file before any read
    f.pixels = List[UInt8](unsafe_uninit_length=frame_bytes)
    return spans^


def _decode_frame(f: DcmFile, frame: Int, spans: List[Int]) raises:
    """Frame `frame` of the encapsulated file into its place in `f.pixels` (RLE here, the JPEG family through
    medimg/jpeg_frames.mojo jpeg_decode_frame). A frame of one fragment is decoded where it lies in the file."""
    var rows = dicom_us(f, T_ROWS, 0)
    var cols = dicom_us(f, T_COLUMNS, 0)
    var bits = dicom_us(f, T_BITS_ALLOCATED, 0)
    var samples = dicom_us(f, T_SAMPLES, 1)
    var frame_bytes = rows * cols * samples * (bits // 8)
    var dst = Int(f.pixels.unsafe_ptr()) + frame * frame_bytes
    var joined = List[UInt8]()
    var addr = f.bytes_addr() + spans[0]
    var size = spans[1]
    if len(spans) > 2:
        joined = encap_frame_bytes(f.bytes_addr(), spans)
        addr = Int(joined.unsafe_ptr())
        size = len(joined)
    if f.ts == TS_RLE:
        _rle_decode(addr, size, rows, cols, bits, dst, f.path)
    else:
        jpeg_decode_frame(addr, size, rows, cols, samples, bits // 8, dicom_text(f, T_PHOTOMETRIC), dst, f.path)
    _ = joined.unsafe_ptr()


def _decode_all(mut files: List[DcmFile], mut errors: List[String]):
    """Every frame of every encapsulated file of `files` (those without an error yet) decoded: one task per frame
    across the host's workers (independent units), each file's first refusal in frame order into `errors`."""
    var n = len(files)
    var unit_file = List[Int]()
    var unit_frame = List[Int]()
    var unit_spans = List[List[Int]]()
    for k in range(n):  # driver-loop: over the files (their frame plans)
        if errors[k].byte_length() > 0:
            continue
        try:
            var spans = _pixel_plan(files[k])
            for j in range(len(spans)):  # driver-loop: over one file's frames
                unit_file.append(k)
                unit_frame.append(j)
                unit_spans.append(spans[j].copy())
        except error:
            errors[k] = String(error)
    var units = len(unit_file)
    if units == 0:
        return
    var unit_errors = List[String](length=units, fill=String(""))
    var files_at = Int(files.unsafe_ptr())
    var file_at = Int(unit_file.unsafe_ptr())
    var frame_at = Int(unit_frame.unsafe_ptr())
    var spans_at = Int(unit_spans.unsafe_ptr())
    var unit_errors_at = Int(unit_errors.unsafe_ptr())

    def task(i: Int) {imm files_at, imm file_at, imm frame_at, imm spans_at, imm unit_errors_at}:
        var k = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=file_at)[unsafe_offset=i]
        var j = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=frame_at)[unsafe_offset=i]
        ref f = (MutPointer[DcmFile, MutUntrackedOrigin](unsafe_from_address=files_at).unsafe_offset(k))[]
        ref spans = (MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=spans_at).unsafe_offset(i))[]
        try:
            _decode_frame(f, j, spans)
        except error:
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=unit_errors_at)[unsafe_offset=i] = String(error)

    host_parallelize(task, units)
    _ = files.unsafe_ptr()
    _ = unit_file.unsafe_ptr()
    _ = unit_frame.unsafe_ptr()
    _ = unit_spans.unsafe_ptr()
    for i in range(units):  # driver-loop: over the frames, each file's first refusal in frame order
        if unit_errors[i].byte_length() > 0 and errors[unit_file[i]].byte_length() == 0:
            errors[unit_file[i]] = unit_errors[i].copy()


def dicom_parse(path: String, decode: Bool) raises -> DcmFile:
    """dicom_open; `decode` False leaves an encapsulated file's pixels encoded (write_dicom re-reads its sources for
    their elements only; dicom_open_all decodes every file's frames in one split after the parse)."""
    var f = DcmFile(path.copy())
    f.data = mi_file_bytes(path, "FileNotFoundError: [Errno 2] No such file or directory: " + schema_repr_text(path))
    if len(f.data) < 132 or mi_ascii(f.data, 128, 4) != "DICM":
        raise Error("ValueError: pydicom.errors.InvalidDicomError: File is missing DICOM File Meta Information header "
            + "or the 'DICM' prefix is missing from the header. Use force=True to force reading. (" + path + ")")
    var addr = Int(f.data.unsafe_ptr())
    var size = len(f.data)
    var pos = 132
    while pos + 8 <= size and _w16(addr, pos, False) == 2:  # driver-loop: over the file meta elements
        var e = _element_at(addr, size, pos, True, False)
        pos = e.end
        if e.tag == 0x00020010:
            var ts = mi_ascii(f.data, e.value_at, e.length)
            f.ts = String(ts.strip())
        f.meta.append(e^)
    if f.ts.byte_length() == 0:
        f.ts = String(TS_IMPLICIT_LE)
    f.body_at = pos
    if f.ts == TS_IMPLICIT_LE:
        f.explicit = False
    elif f.ts == TS_EXPLICIT_BE:
        f.big = True
    elif f.ts == TS_DEFLATED_LE:
        f.body = mi_inflate(f.data, pos, -15, schema_repr_text(path))
        f.inflated = True
        f.body_at = 0
    elif f.ts == TS_RLE or jpeg_ts_decoded(f.ts):
        f.encapsulated = True
    elif jpeg_ts_is_jpeg2000(f.ts):
        raise Error("NotImplementedError: " + path + " stores its pixels as JPEG 2000 (transfer syntax " + f.ts
            + "); the JPEG 2000 codec is not included in Mojolearn, which reads uncompressed, Deflated, RLE Lossless, "
            + "JPEG Baseline, JPEG Extended, JPEG Lossless and JPEG-LS DICOM. " + JPEG_CONVERT)
    elif f.ts != TS_EXPLICIT_LE:
        raise Error("NotImplementedError: " + path + " stores its pixels in the compressed transfer syntax " + f.ts
            + ", which needs a codec; Mojolearn reads Implicit or Explicit VR Little Endian, Deflated Explicit VR "
            + "Little Endian, Explicit VR Big Endian, RLE Lossless, JPEG Baseline, JPEG Extended, JPEG Lossless and "
            + "JPEG-LS DICOM")
    var base = f.bytes_addr()
    var end = len(f.body) if f.inflated else size
    pos = f.body_at
    while pos + 8 <= end:  # driver-loop: over the dataset's top-level elements
        var e = _element_at(base, end, pos, f.explicit, f.big)
        pos = e.end
        f.elems.append(e^)
    _ = f.data.unsafe_ptr()
    _ = f.body.unsafe_ptr()
    if not (f.encapsulated and decode):
        return f^
    # one file: its frames through the same split as a series' (_decode_all)
    var one = List[DcmFile]()
    one.append(f^)
    var errors = List[String](length=1, fill=String(""))
    _decode_all(one, errors)
    if errors[0].byte_length() > 0:
        raise Error(errors[0].copy())
    return one.pop()


def _value_text(f: DcmFile, k: Int) -> String:
    """Element k's value as text, ASCII, without the padding spaces and NULs (a string VR's value)."""
    ref e = f.elems[k]
    if e.length <= 0:
        return String("")
    var out = List[UInt8]()
    var base = f.bytes_addr()
    for i in range(e.length):  # small-loop(one short string value)
        var b = UInt8(_byte(base, e.value_at + i))
        if b != 0 and b < 128:
            out.append(b)
    var text = String(StringSlice(unsafe_from_utf8=Span(out)))
    return String(text.strip())


def dicom_text(f: DcmFile, tag: Int) -> String:
    """A string element's value ("" when absent)."""
    var k = f.find(tag)
    if k < 0:
        return String("")
    return _value_text(f, k)


def dicom_has(f: DcmFile, tag: Int) -> Bool:
    return f.find(tag) >= 0


def dicom_us(f: DcmFile, tag: Int, default: Int) -> Int:
    """An unsigned 16-bit element's value (US: the VR this reader's tags have), `default` when absent or empty."""
    var k = f.find(tag)
    if k < 0 or f.elems[k].length < 2:
        return default
    return _w16(f.bytes_addr(), f.elems[k].value_at, f.big)


def dicom_numbers(f: DcmFile, tag: Int) -> List[Float64]:
    """A decimal-string (DS / IS) element's values, Python's float of each; empty when absent, empty or unreadable."""
    var out = List[Float64]()
    var k = f.find(tag)
    if k < 0:
        return out^
    var text = _value_text(f, k)
    if text.byte_length() == 0:
        return out^
    var parts = text.split("\\")
    for i in range(len(parts)):  # small-loop(a multi-valued decimal string's values: at most 6)
        var parsed = schema_parse_float(String(parts[i]))
        if not parsed.ok:
            return List[Float64]()
        out.append(parsed.number)
    return out^


def _signature_text(f: DcmFile, tag: Int) -> String:
    """A series signature value as Python compares it: absent "<absent>" (no DICOM value holds '<'), else its text
    (IS as its integer)."""
    var k = f.find(tag)
    if k < 0:
        return String("<absent>")
    var text = _value_text(f, k)
    if tag == T_SERIES_NUMBER:
        var parsed = schema_parse_int(text)
        if parsed.ok:
            return String(parsed.integer)
    return text^


def _allclose(a: List[Float64], b: List[Float64]) -> Bool:
    """numpy.allclose(a, b): |a - b| <= 1e-8 + 1e-5 |b|, every element (both empty: None == None)."""
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(a few geometry values)
        if not (abs(a[k] - b[k]) <= 1e-8 + pinned_mul_f64(1e-5, abs(b[k]))):
            return False
    return True


def _voxel_sizes(f: DcmFile) -> List[Float64]:
    """nibabel's voxel_sizes: (row spacing, column spacing, slice spacing), empty for None (no PixelSpacing)."""
    var spacing = dicom_numbers(f, T_PIXEL_SPACING)
    if len(spacing) < 2:
        return List[Float64]()
    var zs = dicom_numbers(f, T_SPACING_BETWEEN)
    var z = 1.0
    if len(zs) > 0:
        z = zs[0]
    else:
        var thickness = dicom_numbers(f, T_SLICE_THICKNESS)
        if len(thickness) > 0:
            z = thickness[0]
    var out: List[Float64] = [spacing[0], spacing[1], z]
    return out^


def _same_series(a: DcmFile, b: DcmFile) -> Bool:
    """nibabel's Wrapper.is_same_series: the series signature (module note)."""
    if _signature_text(a, T_SERIES_INSTANCE) != _signature_text(b, T_SERIES_INSTANCE):
        return False
    if _signature_text(a, T_SERIES_NUMBER) != _signature_text(b, T_SERIES_NUMBER):
        return False
    if _signature_text(a, T_IMAGE_TYPE) != _signature_text(b, T_IMAGE_TYPE):
        return False
    if dicom_us(a, T_ROWS, -1) != dicom_us(b, T_ROWS, -1) or dicom_us(a, T_COLUMNS, -1) != dicom_us(b, T_COLUMNS, -1):
        return False
    var ia = dicom_numbers(a, T_ORIENTATION)
    var ib = dicom_numbers(b, T_ORIENTATION)
    if not _allclose(ia, ib):
        return False
    return _allclose(_voxel_sizes(a), _voxel_sizes(b))


def _normal(iop: List[Float64]) -> List[Float64]:
    """nibabel's slice_normal: cross(column cosines (IOP[3:6]), row cosines (IOP[0:3]))."""
    var out: List[Float64] = [pinned_mul_f64(iop[4], iop[2]) - pinned_mul_f64(iop[5], iop[1]),
                              pinned_mul_f64(iop[5], iop[0]) - pinned_mul_f64(iop[3], iop[2]),
                              pinned_mul_f64(iop[3], iop[1]) - pinned_mul_f64(iop[4], iop[0])]
    return out^


def _slice_indicator(f: DcmFile, mut ok: Bool) -> Float64:
    var ipp = dicom_numbers(f, T_POSITION)
    var iop = dicom_numbers(f, T_ORIENTATION)
    if len(ipp) < 3 or len(iop) < 6:
        ok = False
        return 0.0
    var n = _normal(iop)
    return pinned_mul_f64(ipp[0], n[0]) + pinned_mul_f64(ipp[1], n[1]) + pinned_mul_f64(ipp[2], n[2])


def dicom_files(source: List[String], directory: Bool) raises -> List[String]:
    """Python's `_dicom_files`: the given files, or a directory's regular files in sorted name order except DICOMDIR;
    refused when there is none."""
    var files = List[String]()
    if directory:
        var root = source[0].copy()
        var names = listdir(root)
        sort(names)
        for k in range(len(names)):  # driver-loop: over the directory's entries (files, once per read)
            var upper = names[k].upper()
            var full = mi_join(root, names[k])
            if upper != "DICOMDIR" and isfile(full):
                files.append(full^)
        if len(files) == 0:
            raise Error("ValueError: no DICOM files in " + schema_repr_text(root))
        return files^
    for k in range(len(source)):  # driver-loop: over the files given
        files.append(source[k].copy())
    if len(files) == 0:
        raise Error("ValueError: no DICOM files in []")
    return files^


struct DicomSeries(Movable):
    """A series read: its files parsed (in the order they were given) and `order`, the file of each array slice
    (the slice order; no file's bytes are moved or copied to put them in it)."""
    var files: List[DcmFile]
    var order: List[Int]

    def __init__(out self):
        self.files = List[DcmFile]()
        self.order = List[Int]()

    def count(self) -> Int:
        return len(self.files)


def dicom_open_all(paths: List[String], decode: Bool) raises -> List[DcmFile]:
    """Every file of `paths` parsed (dicom_parse), one task per file across the host's workers; with `decode`, then
    every frame of every encapsulated file decoded, one task per frame (`_decode_all`); the first refusal in the
    files' order is raised."""
    var n = len(paths)
    var parsed = List[DcmFile](capacity=n)
    for k in range(n):  # driver-loop: over the files (the parse below fills each slot)
        parsed.append(DcmFile(paths[k].copy()))
    var errors = List[String](length=n, fill=String(""))
    var parsed_at = Int(parsed.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())
    var paths_at = Int(paths.unsafe_ptr())

    def task(k: Int) {imm parsed_at, imm errors_at, imm paths_at}:
        var slot = MutPointer[DcmFile, MutUntrackedOrigin](unsafe_from_address=parsed_at).unsafe_offset(k)
        var path = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=paths_at)[unsafe_offset=k].copy()
        try:
            slot[] = dicom_parse(path, False)
        except error:
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=k] = String(error)

    host_parallelize(task, n)
    _ = paths.unsafe_ptr()
    _ = parsed.unsafe_ptr()
    _ = errors.unsafe_ptr()
    if decode:
        _decode_all(parsed, errors)
    for k in range(n):  # driver-loop: over the files, the first refusal in file order
        if errors[k].byte_length() > 0:
            raise Error(errors[k].copy())
    return parsed^


def dicom_series(paths: List[String]) raises -> DicomSeries:
    """The files read, checked as one series and put in slice order (module note, READ). The parse runs per file
    across the host's workers."""
    var n = len(paths)
    var series = DicomSeries()
    series.files = dicom_open_all(paths, True)
    for k in range(1, n):  # driver-loop: over the files
        if not _same_series(series.files[0], series.files[k]):
            raise Error("ValueError: the DICOM files belong to more than one series; read each series on its own")
    for k in range(n):  # driver-loop: over the files
        series.order.append(k)
    if n == 1:
        return series^
    var keys = List[Float64](length=n, fill=0.0)
    for k in range(n):  # driver-loop: over the files
        var ok = True
        keys[k] = _slice_indicator(series.files[k], ok)
        if not ok:
            raise Error("ValueError: a DICOM slice has no ImagePositionPatient or ImageOrientationPatient, so the "
                + "series cannot be put in order")
    var key_at = Int(keys.unsafe_ptr())

    def less(a: Int, b: Int) {imm key_at} -> Bool:
        var ka = _F64P(unsafe_from_address=key_at)[unsafe_offset=a]
        var kb = _F64P(unsafe_from_address=key_at)[unsafe_offset=b]
        return ka < kb or (ka == kb and a < b)  # Python's sorted is stable: ties keep file order

    var span = Span(unsafe_ptr=series.order.unsafe_ptr(), length=n)
    sort(span, less)
    _ = keys.unsafe_ptr()
    return series^


def _pixel_element(f: DcmFile) -> Int:
    """The element that holds the file's pixels: Pixel Data, Float Pixel Data or Double Float Pixel Data; -1 for none."""
    var k = f.find(T_PIXEL_DATA)
    if k < 0:
        k = f.find(T_FLOAT_PIXEL_DATA)
    if k < 0:
        k = f.find(T_DOUBLE_PIXEL_DATA)
    return k


def _float_pixels(f: DcmFile, k: Int) -> Bool:
    """Element k holds floating-point pixels."""
    return f.elems[k].tag != T_PIXEL_DATA


def _bits_check(f: DcmFile, k: Int, bits: Int) raises:
    """BitsAllocated against element k, in pydicom's words (pydicom/pixels/common.py)."""
    if bits != 1 and (bits < 8 or bits > 64 or bits % 8 != 0):
        raise Error("ValueError: " + f.path + ": A (0028,0100) 'Bits Allocated' value of '" + String(bits)
            + "' is invalid, it must be 1 or a multiple of 8 and in the range (1, 64)")
    if _float_pixels(f, k):
        var want = 32 if f.elems[k].tag == T_FLOAT_PIXEL_DATA else 64
        if bits != want:
            raise Error("ValueError: " + f.path + ": a (0028,0100) 'Bits Allocated' value of '" + String(bits)
                + "' does not fit its " + String(want) + "-bit floating-point pixels")
    elif bits != 1 and bits != 8 and bits != 16 and bits != 32 and bits != 64:
        raise Error("NotImplementedError: " + f.path + ": The data type '" + dicom_type_name(f)
            + "' needed to contain the pixel data is not supported")
    if f.encapsulated and (bits == 1 or _float_pixels(f, k)):
        raise Error("ValueError: " + f.path + ": the transfer syntax " + f.ts + " compresses pixels of whole bytes; "
            + ("1-bit" if bits == 1 else "floating-point") + " pixels are stored uncompressed")


def _plane_check(f: DcmFile) raises:
    """Python's refusal of a file that is not one 2-D plane (and nibabel's of a file with no pixels)."""
    var samples = dicom_us(f, T_SAMPLES, 1)
    var frames = dicom_numbers(f, T_FRAMES)
    var image_type = dicom_text(f, T_IMAGE_TYPE)
    if samples != 1 or (len(frames) > 0 and frames[0] > 1.0) or dicom_has(f, T_PER_FRAME) or (
            image_type.find("MOSAIC") >= 0):
        raise Error("ValueError: each DICOM file must hold one 2-D image (multi-frame and mosaic files are not read)")
    var k = _pixel_element(f)
    if k < 0:
        raise Error("ValueError: nibabel.nicom.dicomwrappers.WrapperError: Cannot find data in DICOM")
    var bits = dicom_us(f, T_BITS_ALLOCATED, 0)
    _bits_check(f, k, bits)
    var need = (dicom_us(f, T_ROWS, 0) * dicom_us(f, T_COLUMNS, 0) * bits + 7) // 8  # (1-bit pixels: eight a byte)
    if bits == 1 and f.big:
        need += need % 2  # (packed in 16-bit words, whose bytes stand the other way round)
    if f.encapsulated:
        if len(f.pixels) < need:
            raise Error("ValueError: " + f.path + ": the compressed frame decodes to " + String(len(f.pixels))
                + " bytes, the plane needs " + String(need))
        return
    if f.elems[k].length < need:
        raise Error("ValueError: The length of the pixel data in the dataset (" + String(f.elems[k].length)
            + " bytes) doesn't match the expected length (" + String(need) + " bytes). The dataset may be corrupted "
            + "or there may be an issue with the pixel data handler.")


def _scale(f: DcmFile) -> Tuple[Float64, Float64]:
    """nibabel's `_scale_data` words: float(RescaleSlope, 1), float(RescaleIntercept, 0)."""
    var slope = dicom_numbers(f, T_RESCALE_SLOPE)
    var inter = dicom_numbers(f, T_RESCALE_INTERCEPT)
    return (slope[0] if len(slope) > 0 else 1.0, inter[0] if len(inter) > 0 else 0.0)


def dicom_type_name(f: DcmFile) -> String:
    """numpy's name of the plane's stored type (pydicom's pixel_array dtype)."""
    var bits = dicom_us(f, T_BITS_ALLOCATED, 16)
    var k = _pixel_element(f)
    if k >= 0 and _float_pixels(f, k):
        return "float" + String(bits)
    if bits == 1:
        return String("uint8")
    var signed = dicom_us(f, T_PIXEL_REPRESENTATION, 0) == 1
    return (String("int") if signed else String("uint")) + String(bits)


def _past_int64(f: DcmFile) raises:
    """Refuse unsigned 64-bit pixels asked for as they are stored (a mask) that hold a value past 2**63 - 1, which int64
    would read negative. The plane split over the host's workers; called for such a file alone."""
    var src = f.bytes_addr() + f.elems[_pixel_element(f)].value_at if not f.encapsulated else Int(f.pixels.unsafe_ptr())
    var top = 0 if f.big and not f.encapsulated else 7  # the word's highest byte
    var n = dicom_us(f, T_ROWS, 0) * dicom_us(f, T_COLUMNS, 0)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var marks = List[Bool](length=max(tasks, 1), fill=False)

    def task(worker: Int) {mut marks, imm src, imm top, imm n, imm chunk}:
        var found = False
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):  # this worker's pixels
            if _byte(src, 8 * i + top) >= 128:
                found = True
        if found:
            marks[worker] = True

    host_parallelize(task, tasks)
    _ = f.data.unsafe_ptr()
    for k in range(tasks):  # small-loop(the workers' marks)
        if marks[k]:
            raise Error("ValueError: " + f.path + " holds a pixel past 2**63 - 1, which no label is")


def dicom_volume(series: DicomSeries, image: Bool) raises -> MiVolume:
    """A MedicalImage's fields of the series (module note, READ): the first file's geometry, the array's shape and
    type. Every file's plane is checked here, before any voxel is written."""
    ref first = series.files[series.order[0]]
    var n = len(series.files)
    var scaled = False
    var floats = False
    for k in range(n):  # driver-loop: over the files
        _plane_check(series.files[k])
        var s = _scale(series.files[k])
        if s[0] != 1.0 or s[1] != 0.0:
            scaled = True
        if _float_pixels(series.files[k], _pixel_element(series.files[k])):
            floats = True
    if not (image or scaled or floats):
        for k in range(n):  # driver-loop: over the files
            if dicom_type_name(series.files[k]) == "uint64":
                _past_int64(series.files[k])
    var rows = dicom_us(first, T_ROWS, 0)
    var cols = dicom_us(first, T_COLUMNS, 0)
    var v = MiVolume(String("dicom"))
    # nibabel's affine of the first file (its rotation matrix, voxel sizes and position), refused without them
    var iop = dicom_numbers(first, T_ORIENTATION)
    var vox = _voxel_sizes(first)
    var ipp = dicom_numbers(first, T_POSITION)
    if len(iop) < 6 or len(vox) < 3 or len(ipp) < 3:
        raise Error("ValueError: nibabel.nicom.dicomwrappers.WrapperError: Not enough information for affine")
    var normal = _normal(iop)
    var r = List[Float64](length=9, fill=0.0)
    for i in range(3):  # small-loop(the rotation's three rows)
        r[3 * i] = iop[3 + i]
        r[3 * i + 1] = iop[i]
        r[3 * i + 2] = normal[i]
    for i in range(3):  # small-loop(R R^T against the identity)
        for j in range(3):  # small-loop(R R^T against the identity)
            var acc = (pinned_mul_f64(r[3 * i], r[3 * j]) + pinned_mul_f64(r[3 * i + 1], r[3 * j + 1])
                       + pinned_mul_f64(r[3 * i + 2], r[3 * j + 2]))
            var eye = 1.0 if i == j else 0.0
            if not (abs(acc - eye) <= 5e-5 + pinned_mul_f64(1e-5, eye)):
                raise Error("ValueError: nibabel.nicom.dicomwrappers.WrapperPrecisionError: Rotation matrix not "
                    + "nearly orthogonal")
    for i in range(3):  # small-loop(the affine's rows)
        for j in range(3):  # small-loop(the affine's columns)
            v.affine[4 * i + j] = r[3 * i + j] * vox[j]
        v.affine[4 * i + 3] = ipp[i]
    v.affine[15] = 1.0
    v.spacing = vox.copy()
    v.orientation = mi_axcodes(v.affine, True)
    v.slice_axis = 2
    v.voxel_shape = [rows, cols, n]
    for k in range(n):  # driver-loop: over the files (array order)
        v.files.append(series.files[series.order[k]].path.copy())
    if image:
        v.shape = [n, 1, rows, cols]
        v.out_dtype = MI_OUT_F32
        v.dtype_name = String("float32")
    else:
        v.shape = [n, rows, cols]
        if scaled:
            v.out_dtype = MI_OUT_F64
            v.dtype_name = String("float64")
        elif floats:
            v.out_dtype = MI_OUT_F64
            v.dtype_name = dicom_type_name(first)
        else:
            v.out_dtype = MI_OUT_I64
            v.dtype_name = dicom_type_name(first)
    return v^


@always_inline
def _put_scaled(dst: Int, at: Int, out_dtype: Int, raw: Float64, identity: Bool, slope: Float64, inter: Float64):
    """Voxel `at` of a floating-point answer: the stored value rescaled."""
    var y = raw
    if not identity:
        # nibabel's _apply_scale_offset: data * scale, then + offset when it is not 0 (float64)
        # w95a-census-cd (2026-12-14): the rescale product pinned (lane w95-census-d's open doubt): with
        # both branches taken it is `raw * slope + inter`, the compiler's to fuse once the loop is
        # unswitched; one instruction per voxel, the loop decodes byte words and is not vectorized
        if slope != 1.0:
            y = pinned_mul_f64(y, slope)
        if inter != 0.0:
            y = y + inter
    if out_dtype == MI_OUT_F32:
        _F32P(unsafe_from_address=dst)[unsafe_offset=at] = Float32(y)
    else:
        _F64P(unsafe_from_address=dst)[unsafe_offset=at] = y


# the stored forms `_other_plane` reads
comptime _BITS = 0
comptime _LONGS = 1
comptime _ULONGS = 2
comptime _FLOATS = 3
comptime _DOUBLES = 4


def _other_plane[form: Int](src: Int, plane: Int, big: Bool, first: Int, out_dtype: Int, identity: Bool, slope: Float64,
                            inter: Float64, dst: Int):
    """A plane of 1-bit, 64-bit or floating-point pixels into the voxels from `first` on, as dicom_fill writes the others.
    1-bit pixels lie eight a byte from the low bit up (DICOM PS3.5 8.1.1, annex D), a big-endian file's in 16-bit words whose
    bytes stand the other way round."""
    var turned = 1 if big else 0
    for i in range(plane):
        var whole = Int64(0)
        var y = 0.0
        comptime if form == _BITS:
            whole = Int64((_byte(src, (i >> 3) ^ turned) >> (i & 7)) & 1)
            y = Float64(whole)
        elif form == _FLOATS:
            y = Float64(bitcast[DType.float32](UInt32(_w32(src, 4 * i, big))))
        else:
            var word = (UInt64(_w32(src, 8 * i + (0 if big else 4), big)) << UInt64(32)) | UInt64(
                _w32(src, 8 * i + (4 if big else 0), big))
            comptime if form == _DOUBLES:
                y = bitcast[DType.float64](word)
            else:
                whole = bitcast[DType.int64](word)
                y = Float64(whole) if form == _LONGS else Float64(word)
        if out_dtype == MI_OUT_I64:  # (never asked of floating-point pixels: dicom_volume)
            _I64P(unsafe_from_address=dst)[unsafe_offset=first + i] = whole
        else:
            _put_scaled(dst, first + i, out_dtype, y, identity, slope, inter)


def dicom_fill(series: DicomSeries, v: MiVolume, dst: Int):
    """Every file's plane into `dst` (v.out_dtype words; plane k at k * rows * cols), as nibabel's get_data gives it
    (module note). One task per file."""
    var n = len(series.files)
    var plane = v.shape[len(v.shape) - 1] * v.shape[len(v.shape) - 2]
    var out_dtype = v.out_dtype
    var files_at = Int(series.files.unsafe_ptr())
    var order_at = Int(series.order.unsafe_ptr())

    def task(k: Int) {imm files_at, imm order_at, imm plane, imm out_dtype, imm dst}:
        var which = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=order_at)[unsafe_offset=k]
        ref f = (MutPointer[DcmFile, MutUntrackedOrigin](unsafe_from_address=files_at).unsafe_offset(which))[]
        var e = _pixel_element(f)
        var src = f.bytes_addr() + f.elems[e].value_at
        var big = f.big
        if f.encapsulated:
            src = Int(f.pixels.unsafe_ptr())  # the frame decoded at the read: little-endian words
            big = False
        var bits = dicom_us(f, T_BITS_ALLOCATED, 16)
        var signed = dicom_us(f, T_PIXEL_REPRESENTATION, 0) == 1
        var s = _scale(f)
        var slope = s[0]
        var inter = s[1]
        var identity = slope == 1.0 and inter == 0.0
        var item = bits // 8
        if bits == 1:
            _other_plane[_BITS](src, plane, big, k * plane, out_dtype, identity, slope, inter, dst)
            return
        if _float_pixels(f, e):
            if bits == 32:
                _other_plane[_FLOATS](src, plane, big, k * plane, out_dtype, identity, slope, inter, dst)
            else:
                _other_plane[_DOUBLES](src, plane, big, k * plane, out_dtype, identity, slope, inter, dst)
            return
        if bits == 64:
            if signed:
                _other_plane[_LONGS](src, plane, big, k * plane, out_dtype, identity, slope, inter, dst)
            else:
                _other_plane[_ULONGS](src, plane, big, k * plane, out_dtype, identity, slope, inter, dst)
            return
        for i in range(plane):
            var p = src + i * item
            var raw = 0
            if item == 1:
                raw = _byte(p, 0)
                if signed and raw >= 128:
                    raw -= 256
            elif item == 2:
                raw = _w16(p, 0, big)
                if signed and raw >= 32768:
                    raw -= 65536
            else:
                raw = _w32(p, 0, big)
                if signed and raw >= 2147483648:
                    raw -= 4294967296
            var at = k * plane + i
            if out_dtype == MI_OUT_I64:
                _I64P(unsafe_from_address=dst)[unsafe_offset=at] = Int64(raw)
                continue
            _put_scaled(dst, at, out_dtype, Float64(raw), identity, slope, inter)

    host_parallelize(task, n)
    _ = series.files.unsafe_ptr()
    _ = series.order.unsafe_ptr()


# ---- write_dicom


def _decimal_of_hex(digest: String, digits: Int) -> String:
    """The decimal text of the integer whose big-endian hex digits are the first `digits` of `digest`."""
    var limbs = List[UInt64]()  # 32-bit limbs, most significant first
    var b = digest.as_bytes()
    var word = UInt64(0)
    var count = 0
    for k in range(digits):  # small-loop(at most 32 hex digits)
        var c = Int(b[k])
        var d = c - 48 if c <= 57 else (c - 87 if c >= 97 else c - 55)
        word = (word << 4) | UInt64(d)
        count += 1
        if count == 8:
            limbs.append(word)
            word = 0
            count = 0
    if count > 0:
        limbs.append(word)
    var out = List[UInt8]()
    while True:  # small-loop(the decimal digits of a 128-bit number: at most 39)
        var zero = True
        var rem = UInt64(0)
        for k in range(len(limbs)):  # small-loop(four limbs)
            var cur = (rem << 32) | limbs[k]
            limbs[k] = cur // 10
            rem = cur % 10
            if limbs[k] != 0:
                zero = False
        out.append(UInt8(48 + Int(rem)))
        if zero:
            break
    var text = List[UInt8](capacity=len(out))
    for k in range(len(out)):  # small-loop(the digits, most significant first)
        text.append(out[len(out) - 1 - k])
    return String(StringSlice(unsafe_from_utf8=Span(text)))


def dicom_uid(seed: String) -> String:
    """A "2.25." OID (ISO/IEC 9834-8: a 128-bit number under the registration-free root) from the SHA-256 of `seed`."""
    return String("2.25.") + _decimal_of_hex(sha256_hex(mi_text_bytes(seed)), 32)


def _element(tag: Int, vr: String, var value: List[UInt8], explicit: Bool) -> List[UInt8]:
    """One element in Little Endian, its value padded to an even length (UI with a NUL, a string with a space, a
    binary value with a zero)."""
    if len(value) % 2 == 1:
        if vr == "UI":
            value.append(UInt8(0))
        elif vr == "OB" or vr == "OW" or vr == "US" or vr == "SQ":
            value.append(UInt8(0))
        else:
            value.append(UInt8(32))
    var out = List[UInt8](capacity=len(value) + 12)
    mi_append_u16(out, (tag >> 16) & 0xFFFF)
    mi_append_u16(out, tag & 0xFFFF)
    if explicit:
        var vb = vr.as_bytes()
        out.append(vb[0])
        out.append(vb[1])
        if _long_vr(vr):
            mi_append_u16(out, 0)
            mi_append_u32(out, len(value))
        else:
            mi_append_u16(out, len(value))
    else:
        mi_append_u32(out, len(value))
    out.extend(value^)
    return out^


def _us(value: Int) -> List[UInt8]:
    var out = List[UInt8]()
    mi_append_u16(out, value)
    return out^


struct _Piece(Copyable, Movable):
    var tag: Int
    var bytes: List[UInt8]

    def __init__(out self, tag: Int, var bytes: List[UInt8]):
        self.tag = tag
        self.bytes = bytes^


def _piece_order(pieces: List[_Piece]) -> List[Int]:
    """The pieces' indices in ascending tag order (a stable insertion pass over the indices, as the old pass over the
    pieces themselves: equal tags keep their order). Sorting indices moves no element bytes."""
    var order = List[Int](capacity=len(pieces))
    for i in range(len(pieces)):  # small-loop(one file's elements)
        order.append(i)
    for i in range(1, len(order)):  # small-loop(one file's elements)
        var j = i
        while j > 0 and pieces[order[j]].tag < pieces[order[j - 1]].tag:  # small-loop(one file's elements)
            var keep = order[j]
            order[j] = order[j - 1]
            order[j - 1] = keep
            j -= 1
    return order^


def _piece_take(mut dst: List[UInt8], mut pieces: List[_Piece], index: Int):
    """Piece `index`'s bytes appended to `dst`, moved out of the piece (swapped with an empty list), never copied: the
    pieces are not read again after they are written."""
    var taken = List[UInt8]()
    swap(taken, pieces[index].bytes)
    dst.extend(taken^)


def _source_bytes(f: DcmFile, e: DcmElem) -> List[UInt8]:
    """A top-level element's bytes as the source holds them (header and value)."""
    var base = f.bytes_addr()
    var out = List[UInt8](capacity=e.end - e.start)
    for k in range(e.start, e.end):  # small-loop(one element's bytes, copied once per written file)
        out.append(UInt8(_byte(base, k)))
    return out^


def _dicom_bytes(f: DcmFile, var pixels: List[UInt8], rows: Int, cols: Int, series_uid: String, sop_uid: String,
                 description: String, implementation: String) raises -> List[UInt8]:
    """One written file (module note, WRITE)."""
    if f.big:
        raise Error("NotImplementedError: " + f.path + " is Explicit VR Big Endian (a retired transfer syntax); "
            + "write_dicom writes Little Endian files from Little Endian sources")
    var explicit = f.explicit
    var ts = String(TS_EXPLICIT_LE) if explicit else String(TS_IMPLICIT_LE)
    var deflate = f.ts == TS_DEFLATED_LE
    if deflate:
        ts = String(TS_DEFLATED_LE)
    var sop_class = dicom_text(f, T_SOP_CLASS)
    var source_instance = dicom_text(f, T_SOP_INSTANCE)
    var rescale = dicom_has(f, T_RESCALE_SLOPE) or dicom_has(f, T_RESCALE_INTERCEPT)
    var pieces = List[_Piece]()
    for k in range(len(f.elems)):  # driver-loop: over the source's top-level elements
        ref e = f.elems[k]
        var tag = e.tag
        if (tag & 0xFFFF) == 0 or _source_pixel_element(tag):
            continue  # group lengths (rewritten nowhere: optional) and the source's pixel description
        if (tag == T_IMAGE_TYPE or tag == T_SOP_INSTANCE or tag == T_SERIES_DESCRIPTION or tag == T_SERIES_INSTANCE
                or tag == T_SOURCE_IMAGE_SEQUENCE or tag == T_SAMPLES or tag == T_PHOTOMETRIC or tag == T_PLANAR
                or tag == T_FRAMES or tag == T_ROWS or tag == T_COLUMNS or tag == T_BITS_ALLOCATED
                or tag == T_BITS_STORED or tag == T_HIGH_BIT or tag == T_PIXEL_REPRESENTATION
                or tag == T_RESCALE_SLOPE or tag == T_RESCALE_INTERCEPT or tag == T_PIXEL_DATA
                or tag == T_FLOAT_PIXEL_DATA or tag == T_DOUBLE_PIXEL_DATA):
            continue  # written new below
        pieces.append(_Piece(tag, _source_bytes(f, e)))
    pieces.append(_Piece(T_IMAGE_TYPE, _element(T_IMAGE_TYPE, "CS", mi_text_bytes("DERIVED\\SECONDARY"), explicit)))
    pieces.append(_Piece(T_SOP_INSTANCE, _element(T_SOP_INSTANCE, "UI", mi_text_bytes(sop_uid), explicit)))
    pieces.append(_Piece(T_SERIES_DESCRIPTION, _element(T_SERIES_DESCRIPTION, "LO", mi_text_bytes(description),
                                                        explicit)))
    pieces.append(_Piece(T_SERIES_INSTANCE, _element(T_SERIES_INSTANCE, "UI", mi_text_bytes(series_uid), explicit)))
    # SourceImageSequence: one item naming the source image (defined lengths)
    var item_value = _element(T_REF_SOP_CLASS, "UI", mi_text_bytes(sop_class), explicit)
    item_value.extend(_element(T_REF_SOP_INSTANCE, "UI", mi_text_bytes(source_instance), explicit))
    var item = List[UInt8]()
    mi_append_u16(item, 0xFFFE)
    mi_append_u16(item, 0xE000)
    mi_append_u32(item, len(item_value))
    item.extend(item_value^)
    pieces.append(_Piece(T_SOURCE_IMAGE_SEQUENCE, _element(T_SOURCE_IMAGE_SEQUENCE, "SQ", item^, explicit)))
    pieces.append(_Piece(T_SAMPLES, _element(T_SAMPLES, "US", _us(1), explicit)))
    pieces.append(_Piece(T_PHOTOMETRIC, _element(T_PHOTOMETRIC, "CS", mi_text_bytes("MONOCHROME2"), explicit)))
    pieces.append(_Piece(T_ROWS, _element(T_ROWS, "US", _us(rows), explicit)))
    pieces.append(_Piece(T_COLUMNS, _element(T_COLUMNS, "US", _us(cols), explicit)))
    pieces.append(_Piece(T_BITS_ALLOCATED, _element(T_BITS_ALLOCATED, "US", _us(16), explicit)))
    pieces.append(_Piece(T_BITS_STORED, _element(T_BITS_STORED, "US", _us(16), explicit)))
    pieces.append(_Piece(T_HIGH_BIT, _element(T_HIGH_BIT, "US", _us(15), explicit)))
    pieces.append(_Piece(T_PIXEL_REPRESENTATION, _element(T_PIXEL_REPRESENTATION, "US", _us(0), explicit)))
    if rescale:
        pieces.append(_Piece(T_RESCALE_INTERCEPT, _element(T_RESCALE_INTERCEPT, "DS", mi_text_bytes("0"), explicit)))
        pieces.append(_Piece(T_RESCALE_SLOPE, _element(T_RESCALE_SLOPE, "DS", mi_text_bytes("1"), explicit)))
    pieces.append(_Piece(T_PIXEL_DATA, _element(T_PIXEL_DATA, "OW", pixels^, explicit)))
    # the dataset's elements in ascending tag order: an insertion pass over their indices (a few dozen per file); the
    # bytes are moved out once when written, never copied (the pixel element is a whole slice)
    var piece_order = _piece_order(pieces)
    # the file meta: the source's other group 0002 elements kept, the four the file names rewritten
    var meta = List[_Piece]()
    var version = List[UInt8]()
    version.append(UInt8(0))
    version.append(UInt8(1))
    meta.append(_Piece(0x00020001, _element(0x00020001, "OB", version^, True)))
    meta.append(_Piece(0x00020002, _element(0x00020002, "UI", mi_text_bytes(sop_class), True)))
    meta.append(_Piece(0x00020003, _element(0x00020003, "UI", mi_text_bytes(sop_uid), True)))
    meta.append(_Piece(0x00020010, _element(0x00020010, "UI", mi_text_bytes(ts), True)))
    var has_implementation = False
    for k in range(len(f.meta)):  # small-loop(the source's file meta elements)
        ref e = f.meta[k]
        if e.tag == 0x00020000 or e.tag == 0x00020001 or e.tag == 0x00020002 or e.tag == 0x00020003 or (
                e.tag == 0x00020010):
            continue
        if e.tag == 0x00020012:
            has_implementation = True
        var raw = List[UInt8](capacity=e.end - e.start)
        for i in range(e.start, e.end):  # small-loop(one meta element's bytes)
            raw.append(f.data[i])
        meta.append(_Piece(e.tag, raw^))
    if not has_implementation:
        meta.append(_Piece(0x00020012, _element(0x00020012, "UI", mi_text_bytes(implementation), True)))
    var meta_order = _piece_order(meta)
    var meta_length = 0
    for k in range(len(meta)):  # small-loop(the meta elements)
        meta_length += len(meta[k].bytes)
    var out = List[UInt8](length=128, fill=UInt8(0))
    out.extend(mi_text_bytes("DICM"))
    var group_length = List[UInt8]()
    mi_append_u32(group_length, meta_length)
    out.extend(_element(0x00020000, "UL", group_length^, True))
    for k in range(len(meta)):  # small-loop(the meta elements)
        _piece_take(out, meta, meta_order[k])
    if not deflate:
        for k in range(len(pieces)):  # small-loop(one file's top-level elements)
            _piece_take(out, pieces, piece_order[k])
        return out^
    # a Deflated source: the dataset as pydicom's save_as writes it (raw deflate, padded to an even length)
    var dataset = List[UInt8]()
    for k in range(len(pieces)):  # small-loop(one file's top-level elements)
        _piece_take(dataset, pieces, piece_order[k])
    var packed = mi_deflate(dataset, -15, -1)
    if len(packed) % 2 == 1:
        packed.append(UInt8(0))
    out.extend(packed^)
    return out^


def dicom_write(labels: Int, label_dtype: Int, dims: List[Int], files: List[String], voxel_shape: List[Int],
                directory: String, description: String) raises -> List[String]:
    """`write_dicom`'s files (module note, WRITE): the paths written, in array order."""
    var shape = dims.copy()
    if len(shape) == 4 and shape[1] == 1:
        shape = [shape[0], shape[2], shape[3]]
    if len(shape) != 3:
        raise Error("ValueError: labels must be (n_slices, height, width); got shape " + shape_text(dims))
    var n = len(files)
    if len(voxel_shape) < 2 or shape[0] != n or shape[1] != voxel_shape[0] or shape[2] != voxel_shape[1]:
        var plane_shape: List[Int] = [voxel_shape[0] if len(voxel_shape) > 0 else 0,
                                      voxel_shape[1] if len(voxel_shape) > 1 else 0]
        raise Error("ValueError: labels of shape " + shape_text(shape) + " do not match the series' " + String(n)
            + " slices of " + shape_text(plane_shape))
    mi_make_dirs(directory)
    var rows = shape[1]
    var cols = shape[2]
    var plane = rows * cols
    # the series' UID from the source instances, the description and the labels (module note, THE UIDS)
    var item = 1 if label_dtype == 4 else (4 if label_dtype == 2 or label_dtype == 0 else 8)
    var seed = String("mojolearn.write_dicom\n") + description + "\n" + sha256_hex_addr(labels, n * plane * item)
    var implementation = dicom_uid(String("mojolearn DICOM writer"))
    var paths = List[String](capacity=n)
    for k in range(n):  # driver-loop: over the slices (their names)
        var number = String(k)
        while number.byte_length() < 5:  # small-loop(zero padding of one file name)
            number = "0" + number
        paths.append(mi_join(directory, "mask_" + number + ".dcm"))
    # the source files in the RESULT's slice order, parsed one task per file
    var sources = dicom_open_all(files, False)
    for k in range(n):  # driver-loop: over the source files (their instance UIDs, for the seed)
        seed += "\n" + dicom_text(sources[k], T_SOP_INSTANCE)
    var series_uid = dicom_uid(seed)
    var errors = List[String](length=n, fill=String(""))
    var sources_at = Int(sources.unsafe_ptr())
    var paths_at = Int(paths.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def task(k: Int) {imm sources_at, imm paths_at, imm errors_at, imm labels, imm label_dtype, imm plane, imm rows,
                      imm cols, imm series_uid, imm description, imm implementation}:
        try:
            ref f = (MutPointer[DcmFile, MutUntrackedOrigin](unsafe_from_address=sources_at).unsafe_offset(k))[]
            # the plane as numpy's astype(uint16): integers wrap modulo 2**16, floats truncate toward zero
            var pixels = List[UInt8](length=2 * plane, fill=UInt8(0))
            for i in range(plane):
                var at = k * plane + i
                var word = 0
                if label_dtype == 2:
                    word = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
                elif label_dtype == 3:
                    word = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
                elif label_dtype == 4:
                    word = Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at])
                else:
                    var x = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at]) if (
                        label_dtype == 0) else MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=labels)[unsafe_offset=at]
                    if x > -9.2e18 and x < 9.2e18:
                        word = Int(x)
                word = word & 0xFFFF
                pixels[2 * i] = UInt8(word & 255)
                pixels[2 * i + 1] = UInt8(word >> 8)
            var sop_uid = dicom_uid(series_uid + "." + String(k))
            var data = _dicom_bytes(f, pixels^, rows, cols, series_uid, sop_uid, description, implementation)
            mi_write_file(MutPointer[String, MutUntrackedOrigin](unsafe_from_address=paths_at)[unsafe_offset=k], data)
        except error:
            MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at)[unsafe_offset=k] = String(error)

    host_parallelize(task, n)
    _ = sources.unsafe_ptr()
    _ = paths.unsafe_ptr()
    for k in range(n):  # driver-loop: over the slices, the first refusal in array order
        if errors[k].byte_length() > 0:
            raise Error(errors[k].copy())
    return paths^
