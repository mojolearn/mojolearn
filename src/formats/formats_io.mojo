# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MEDICAL IMAGE FILES' BYTES (lane core-formats, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 39): the
file reads, the writes, the gzip layer of a `.nii.gz` file and the byte-order words that medimg/formats_nifti.mojo and
medimg/formats_dicom.mojo read and write with. Python-free. The old package handed these to nibabel's and pydicom's
openers (bindings/mojolearn/adapters/medimage.py `_nifti`, `_dicom`, `write_nifti`, `write_dicom`).

ONE MECHANISM: the system zlib is the one the archive reader and writer already load (core/native_archive_write.mojo
`archive_zlib`, its SharedSlot: opened once per process, never per file); a file is written by the corpus writer's
one POSIX writer (core/lm_corpus_files_run.mojo `corpus_run_write_bytes`, `corpus_run_mkdirs`), never a second.

CARE: once per file: one read of its bytes, one inflate (or deflate) over them in place of nibabel's gzip stream. No
loop here runs over voxels but the byte-order words a caller asks for, one at a time, inside the caller's own loop.
State: none of its own (the zlib handle is the archive slot's)."""
from std.memory import bitcast
from std.os.path import isfile, isdir
from core.native_archive_write import ArchiveLibraries, archive_zlib
from formats.bz2_read import bz2_unpacked
from formats.compress_read import lzw_unpacked
from formats.zstd_read import zstd_unpacked
from tokenizer.lm_corpus_files_run import corpus_run_write_bytes, corpus_run_mkdirs, corpus_run_join
from core.member_schema_text import schema_repr_text

comptime MiU8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _ZSTREAM_WORDS = 14  # the z_stream of the public zlib.h LP64 ABI: 112 bytes, aligned to 8

#: the array kinds a read writes (the MEMBER dtype codes of core/fn_entry_kit.mojo: FN_F32 0, FN_F64 1, FN_I64 3)
comptime MI_OUT_F32 = 0
comptime MI_OUT_F64 = 1
comptime MI_OUT_I64 = 3


struct MiVolume(Movable):
    """What one read answers besides its voxels: a MedicalImage's fields (bindings/mojolearn/adapters/medimage.py
    `MedicalImage`) as the RESULT carries them. `shape` the array's shape; `slice_axis` -1 for Python's None; `order`
    empty for Python's None (a 2-D file); `header` a NIfTI file's header and extension bytes (its vox_offset bytes:
    the bytes write_nifti starts from), empty for DICOM; `files` the DICOM files in array order (the slices
    write_dicom copies), empty for NIfTI; `dtype_name` the numpy name of the array's dtype as Python returned it;
    `out_dtype` the RESULT field's dtype (MI_OUT_*)."""
    var format: String
    var shape: List[Int]
    var affine: List[Float64]
    var spacing: List[Float64]
    var orientation: List[String]
    var slice_axis: Int
    var header: List[UInt8]
    var files: List[String]
    var order: List[Int]
    var voxel_shape: List[Int]
    var dtype_name: String
    var out_dtype: Int

    def __init__(out self, var format: String):
        self.format = format^
        self.shape = List[Int]()
        self.affine = List[Float64](length=16, fill=0.0)
        self.spacing = List[Float64]()
        self.orientation = List[String]()
        self.slice_axis = -1
        self.header = List[UInt8]()
        self.files = List[String]()
        self.order = List[Int]()
        self.voxel_shape = List[Int]()
        self.dtype_name = String("float32")
        self.out_dtype = MI_OUT_F32

    def count(self) -> Int:
        var n = 1
        for k in range(len(self.shape)):  # small-loop(the array's axes: at most 4)
            n *= self.shape[k]
        return n


def mi_file_bytes(path: String, missing_text: String) raises -> List[UInt8]:
    """The whole file at `path`; `missing_text` when no file is there (the reader's own words)."""
    if not isfile(path):
        raise Error(missing_text)
    var data = List[UInt8]()
    try:
        with open(path, "r") as f:
            data = f.read_bytes()
    except error:
        raise Error("OSError: cannot read " + schema_repr_text(path) + ": " + String(error))
    return data^


def mi_write_file(path: String, data: List[UInt8]) raises:
    """`data` as the file at `path` (the corpus writer's one POSIX writer: created or truncated, every byte written,
    an OSError in errno's words)."""
    corpus_run_write_bytes(path, data)


def mi_make_dirs(path: String) raises:
    """`os.makedirs(path, exist_ok=True)`: the directory and its missing parents."""
    corpus_run_mkdirs(path)


def mi_join(directory: String, leaf: String) -> String:
    """`os.path.join(directory, leaf)` for a relative leaf."""
    return corpus_run_join(directory, leaf)


def mi_is_dir(path: String) -> Bool:
    return isdir(path)


def mi_ends_with(text: String, suffix: String) -> Bool:
    """`text.lower().endswith(suffix)` for an ASCII lower-case suffix."""
    var t = text.as_bytes()
    var s = suffix.as_bytes()
    if len(s) > len(t):
        return False
    var base = len(t) - len(s)
    for k in range(len(s)):  # small-loop(the suffix's bytes)
        var b = Int(t[base + k])
        if b >= 65 and b <= 90:
            b += 32
        if b != Int(s[k]):
            return False
    return True


def mi_ascii(data: List[UInt8], start: Int, count: Int) -> String:
    """The bytes [start, start + count) as text, ASCII only (a byte above 127 or a NUL ends nothing: it is dropped),
    for the header and element values these readers compare (magic words, UIDs, decimal strings)."""
    var kept = List[UInt8](capacity=max(count, 0))
    for k in range(start, min(start + count, len(data))):  # small-loop(one short header or element value)
        var b = data[k]
        if b != 0 and b < 128:
            kept.append(b)
    return String(StringSlice(unsafe_from_utf8=Span(kept)))


def mi_text_bytes(text: String) -> List[UInt8]:
    """A text's UTF-8 bytes as a list (no NUL)."""
    var view = text.as_bytes()
    var out = List[UInt8](capacity=len(view))
    for k in range(len(view)):  # small-loop(one short text)
        out.append(view[k])
    return out^


# ---- byte-order words: `big` True reads / writes big-endian (a swapped NIfTI header, DICOM Explicit VR Big Endian)


@always_inline
def mi_u16(data: List[UInt8], at: Int, big: Bool) -> Int:
    if big:
        return (Int(data[at]) << 8) | Int(data[at + 1])
    return Int(data[at]) | (Int(data[at + 1]) << 8)


@always_inline
def mi_u32(data: List[UInt8], at: Int, big: Bool) -> Int:
    if big:
        return (Int(data[at]) << 24) | (Int(data[at + 1]) << 16) | (Int(data[at + 2]) << 8) | Int(data[at + 3])
    return Int(data[at]) | (Int(data[at + 1]) << 8) | (Int(data[at + 2]) << 16) | (Int(data[at + 3]) << 24)


@always_inline
def mi_u64(data: List[UInt8], at: Int, big: Bool) -> UInt64:
    var v = UInt64(0)
    for k in range(8):  # small-loop(one word's eight bytes)
        var b = UInt64(data[at + (k if big else 7 - k)])
        v = (v << 8) | b
    return v


@always_inline
def mi_i16(data: List[UInt8], at: Int, big: Bool) -> Int:
    var v = mi_u16(data, at, big)
    return v - 65536 if v >= 32768 else v


@always_inline
def mi_i32(data: List[UInt8], at: Int, big: Bool) -> Int:
    var v = mi_u32(data, at, big)
    return v - 4294967296 if v >= 2147483648 else v


@always_inline
def mi_i64(data: List[UInt8], at: Int, big: Bool) -> Int:
    return Int(bitcast[DType.int64](mi_u64(data, at, big)))


@always_inline
def mi_f32(data: List[UInt8], at: Int, big: Bool) -> Float64:
    return Float64(bitcast[DType.float32](UInt32(mi_u32(data, at, big))))


@always_inline
def mi_f64(data: List[UInt8], at: Int, big: Bool) -> Float64:
    return bitcast[DType.float64](mi_u64(data, at, big))


@always_inline
def mi_put_u16(mut data: List[UInt8], at: Int, value: Int, big: Bool):
    var v = value & 0xFFFF
    if big:
        data[at] = UInt8(v >> 8)
        data[at + 1] = UInt8(v & 255)
    else:
        data[at] = UInt8(v & 255)
        data[at + 1] = UInt8(v >> 8)


@always_inline
def mi_put_u32(mut data: List[UInt8], at: Int, value: Int, big: Bool):
    var v = value & 0xFFFFFFFF
    for k in range(4):  # small-loop(one word's four bytes)
        var b = UInt8((v >> (8 * k)) & 255)
        data[at + (3 - k if big else k)] = b


@always_inline
def mi_put_u64(mut data: List[UInt8], at: Int, value: UInt64, big: Bool):
    for k in range(8):  # small-loop(one word's eight bytes)
        var b = UInt8((value >> UInt64(8 * k)) & 255)
        data[at + (7 - k if big else k)] = b


@always_inline
def mi_put_f32(mut data: List[UInt8], at: Int, value: Float64, big: Bool):
    mi_put_u32(data, at, Int(bitcast[DType.uint32](Float32(value))), big)


@always_inline
def mi_put_f64(mut data: List[UInt8], at: Int, value: Float64, big: Bool):
    mi_put_u64(data, at, bitcast[DType.uint64](value), big)


def mi_append_u16(mut data: List[UInt8], value: Int):
    """A little-endian 16-bit word appended (the DICOM writer's elements)."""
    data.append(UInt8(value & 255))
    data.append(UInt8((value >> 8) & 255))


def mi_append_u32(mut data: List[UInt8], value: Int):
    """A little-endian 32-bit word appended."""
    for k in range(4):  # small-loop(one word's four bytes)
        data.append(UInt8((value >> (8 * k)) & 255))


# ---- gzip (a `.nii.gz` file), through the archive slot's zlib


def mi_is_gzip(data: List[UInt8]) -> Bool:
    return len(data) >= 2 and Int(data[0]) == 0x1F and Int(data[1]) == 0x8B


def mi_gunzip(data: List[UInt8], what: String) raises -> List[UInt8]:
    """The decompressed bytes of a gzip file (one member or several back to back, as Python's gzip reads them):
    zlib's inflate with the gzip wrapper (windowBits 15 + 16), the output grown as it fills. Refused in zlib's
    words naming `what` when the stream is corrupt or cut short."""
    return mi_inflate(data, 0, 31, what)


def mi_inflate(data: List[UInt8], start: Int, window_bits: Int, what: String) raises -> List[UInt8]:
    """The decompressed bytes of the stream that starts at byte `start` of `data`: windowBits 31 a gzip file (its
    members back to back), -15 a raw deflate stream (a Deflated Explicit VR Little Endian DICOM dataset)."""
    var slot = MutPointer[ArchiveLibraries, MutUntrackedOrigin](unsafe_from_address=archive_zlib())
    ref library = slot[].zlib.value()
    var state = List[UInt64](length=_ZSTREAM_WORDS, fill=0)
    var ptr = state.unsafe_ptr()
    var u32 = ptr.unsafe_bitcast[UInt32]()
    var version = library.get_function[Int]("zlibVersion")()
    var status = library.get_function[Int32]("inflateInit2_")(ptr, Int32(window_bits), version, Int32(112))
    if status != 0:
        raise Error("OSError: zlib initialization failed: " + String(status))
    # the first size guess is a gzip file's last ISIZE (the uncompressed length mod 2**32), else four times the input
    var guess = 4 * (len(data) - start) + 1024
    if window_bits > 15 and len(data) - start >= 18:
        var isize = mi_u32(data, len(data) - 4, False)
        if isize > 0:
            # the file's word, capped by deflate's largest ratio (1032 : 1): a forged ISIZE allocates no more than the
            # stream can produce (the buffer still grows when a multi-member file needs it)
            guess = min(isize + 1, 1032 * (len(data) - start) + 1024)
    # unfilled (audit-move-b): inflate writes every byte the read keeps (`out` is cut to `output_at`); a fill here was
    # one more pass over the whole decompressed volume
    var out = List[UInt8](unsafe_uninit_length=guess)
    var input_at = start
    # zlib's inflate and inflateReset resolved once per stream, not per inflate call (core/hdf5_data.mojo's form)
    var inflate = library.get_function[Int32]("inflate")
    var reset = library.get_function[Int32]("inflateReset")
    var output_at = 0
    try:
        while True:  # driver-loop: over the inflate calls of one file (each fills or ends a stretch of output)
            if output_at == len(out):
                out.resize(2 * len(out) + 1024, UInt8(0))
            var input_size = min(len(data) - input_at, 0xFFFFFFFF)
            var output_size = min(len(out) - output_at, 0xFFFFFFFF)
            state[0] = UInt64(Int(data.unsafe_ptr()) + input_at)
            u32[unsafe_offset=2] = UInt32(input_size)
            state[3] = UInt64(Int(out.unsafe_ptr()) + output_at)
            u32[unsafe_offset=8] = UInt32(output_size)
            status = inflate(ptr, Int32(0))
            var consumed = input_size - Int(u32[unsafe_offset=2])
            var produced = output_size - Int(u32[unsafe_offset=8])
            input_at += consumed
            output_at += produced
            if status == 1:
                # a member ended: another gzip member may follow (Python's gzip reads them all)
                if (window_bits > 15 and input_at + 2 <= len(data) and Int(data[input_at]) == 0x1F
                        and Int(data[input_at + 1]) == 0x8B):
                    _ = reset(ptr)
                    continue
                break
            if status != 0 and status != -5:
                raise Error("OSError: " + what + (String(" is not a valid gzip file") if window_bits > 15 else String(
                    " holds a corrupt deflate stream")) + " (zlib status " + String(status) + ")")
            if consumed == 0 and produced == 0 and output_at < len(out):
                raise Error("EOFError: Compressed file ended before the end-of-stream marker was reached")
    finally:
        _ = library.get_function[Int32]("inflateEnd")(ptr)
        _ = state
    _ = data.unsafe_ptr()
    out.resize(output_at, UInt8(0))
    return out^


def mi_gzip(data: List[UInt8]) raises -> List[UInt8]:
    """`data` as one gzip member (zlib's deflate, level 1: nibabel's own compresslevel for `.gz` images; windowBits
    15 + 16 writes the gzip header and the CRC-32 / ISIZE trailer)."""
    return mi_deflate(data, 31, 1)


def mi_file_unzipped(path: String) raises -> List[UInt8]:
    """The bytes of the file at `path`, inflated when they are a gzip file (nibabel's opener for `.gz`, `.mgz`) or the file is
    named `.bz2`, `.zst` or `.Z` (formats/bz2_read.mojo, zstd_read.mojo, compress_read.mojo), refused in nibabel's words when
    no file is there (lane formats2: the one reader every volume format shares)."""
    var raw = mi_file_bytes(path, "FileNotFoundError: No such file or no access: '" + path + "'")
    if mi_ends_with(path, ".bz2"):
        return bz2_unpacked(raw, schema_repr_text(path))
    if mi_ends_with(path, ".zst"):
        return zstd_unpacked(raw, schema_repr_text(path))
    if mi_ends_with(path, ".z"):
        return lzw_unpacked(raw, schema_repr_text(path))
    if mi_is_gzip(raw):
        return mi_gunzip(raw, schema_repr_text(path))
    return raw^


def mi_deflate(data: List[UInt8], window_bits: Int, level: Int) raises -> List[UInt8]:
    """`data` deflated by zlib (memLevel 8, the default strategy): windowBits 31 a gzip member, -15 a raw stream (a
    Deflated Explicit VR Little Endian DICOM dataset: pydicom's zlib.compressobj(wbits=-15), level -1 the default)."""
    var slot = MutPointer[ArchiveLibraries, MutUntrackedOrigin](unsafe_from_address=archive_zlib())
    ref library = slot[].zlib.value()
    var state = List[UInt64](length=_ZSTREAM_WORDS, fill=0)
    var ptr = state.unsafe_ptr()
    var u32 = ptr.unsafe_bitcast[UInt32]()
    var version = library.get_function[Int]("zlibVersion")()
    var status = library.get_function[Int32]("deflateInit2_")(ptr, Int32(level), Int32(8), Int32(window_bits),
                                                                Int32(8), Int32(0), version, Int32(112))
    if status != 0:
        raise Error("OSError: zlib initialization failed: " + String(status))
    var bound = Int(library.get_function[UInt64]("deflateBound")(ptr, UInt64(len(data))))
    var out = List[UInt8](unsafe_uninit_length=bound + 64)  # unfilled: deflate writes what is kept (cut to output_at)
    var deflate = library.get_function[Int32]("deflate")  # resolved once per stream, not per deflate call
    var input_at = 0
    var output_at = 0
    try:
        while True:  # driver-loop: over the deflate calls of one file (a uInt-sized stretch each)
            var input_size = min(len(data) - input_at, 0xFFFFFFFF)
            var output_size = min(len(out) - output_at, 0xFFFFFFFF)
            state[0] = UInt64(Int(data.unsafe_ptr()) + input_at)
            u32[unsafe_offset=2] = UInt32(input_size)
            state[3] = UInt64(Int(out.unsafe_ptr()) + output_at)
            u32[unsafe_offset=8] = UInt32(output_size)
            var last = input_at + input_size == len(data)
            status = deflate(ptr, Int32(4 if last else 0))
            input_at += input_size - Int(u32[unsafe_offset=2])
            output_at += output_size - Int(u32[unsafe_offset=8])
            if status == 1:
                break
            if status != 0 and status != -5:
                raise Error("OSError: zlib deflate failed: " + String(status))
            if output_at == len(out):
                out.resize(2 * len(out) + 1024, UInt8(0))
    finally:
        _ = library.get_function[Int32]("deflateEnd")(ptr)
        _ = state
    _ = data.unsafe_ptr()
    out.resize(output_at, UInt8(0))
    return out^
