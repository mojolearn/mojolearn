# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed NPY/ZIP_STORED encoding; Python only owns admitted input/output.

Independent member preparation uses the existing host pool. File offsets
and output order are dependent and remain ordered in the caller's PACK.
The zlib C ABI is cached through SharedSlot and OwnedDLHandle, the existing
native library mechanism. Supported wheel hosts are LP64 Linux/macOS:
libz.so.1 and /usr/lib/libz.1.dylib respectively. No Python codec fallback.
"""
from std.ffi import OwnedDLHandle, c_uint
from std.memory import bitcast, unsafe_memcpy
from std.sys.info import CompilationTarget
from core.nan_canon import NAN_CANON_ON, nan_canon_npy_dtype, nan_canon_words, nan_words_any
from core.host_parallel import host_parallelize
from core.native_archive_copy import archive_copy_bytes
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock


struct ArchiveLibraries(Defaultable, Movable):
    var zlib: Optional[OwnedDLHandle]
    var lock: List[Int64]
    var ready: Bool

    def __init__(out self):
        self.zlib = None
        self.lock = List[Int64](length=1, fill=0)
        self.ready = False


comptime _ARCHIVE_LIBRARIES = SharedSlot[ArchiveLibraries, "MojolearnArchiveLibrariesV1"]


def archive_zlib() raises -> Int:
    var slot = _ARCHIVE_LIBRARIES.get_or_create_ptr()
    var lock = slot[].lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    shared_slot_lock(lock)
    try:
        if not slot[].ready:
            var name = String("libz.so.1")
            comptime if CompilationTarget.is_macos():
                name = "/usr/lib/libz.1.dylib"
            var library = OwnedDLHandle(name, flags=2)
            if not library.check_symbol("crc32"):
                raise Error("native archive: system zlib does not export crc32")
            slot[].zlib = library^
            slot[].ready = True
    finally:
        shared_slot_unlock(lock)
    return Int(slot)


def archive_crc32(library: Int, seed: UInt32, address: Int, count: Int) raises -> UInt32:
    var slot = MutPointer[ArchiveLibraries, MutUntrackedOrigin](unsafe_from_address=library)
    var value = UInt64(seed)
    var at = 0
    # crc32 takes uInt lengths even on LP64. Never truncate a wide buffer.
    while at < count:
        var size = min(count - at, 0xFFFFFFFF)
        value = slot[].zlib.value().get_function[UInt64]("crc32")(
            value, MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address + at), c_uint(size))
        at += size
    return UInt32(value)


def archive_uint(mut dst: List[UInt8], value: UInt64, width: Int):
    for k in range(width):
        dst.append(UInt8((value >> UInt64(8 * k)) & 255))


def archive_append(mut dst: List[UInt8], source: List[UInt8]):
    dst.extend(source.copy())


def archive_text_bytes(text: String) -> List[UInt8]:
    var view = text.as_bytes()
    var result = List[UInt8](capacity=len(view))
    for byte in view:
        result.append(byte)
    return result^


struct NativeArchiveMember(Movable):
    var name: String
    var dtype: String
    var shape: List[Int]
    var strides: List[Int]
    var source: Int
    var size: Int
    var width: Int
    var owned: List[UInt8]

    def __init__(out self, var name: String, var dtype: String, var shape: List[Int],
                 var strides: List[Int], source: Int, size: Int, width: Int, var owned: List[UInt8]):
        self.name = name^
        self.dtype = dtype^
        self.shape = shape^
        self.strides = strides^
        self.size = size
        self.width = width
        self.owned = owned^
        # The address of owned bytes is read from the field, after the move.
        self.source = source if source else Int(self.owned.unsafe_ptr())

    def prepare(mut self):
        var step = self.width
        var contiguous = True
        for axis in range(len(self.shape) - 1, -1, -1):
            if self.shape[axis] > 1 and self.strides[axis] != step:
                contiguous = False
            step *= self.shape[axis]
        if self.size == 0:
            return
        if contiguous:
            self._publish()
            return
        var storage = List[UInt8](length=self.size, fill=0)
        archive_copy_bytes(self.source, self.shape, self.strides, self.size // self.width,
                           self.width, Int(storage.unsafe_ptr()))
        # fx-digest-order (2026-11-21): the C-order bytes go into the field
        # by swap and `source` is read back from the field. Before, the
        # field was assigned with `self.owned = storage^` while `source` held
        # the address taken from the local: a member that OWNED its strided
        # bytes then kept them unlinearized (fitted_digest fixtures 14, 16:
        # owned bytes failed, borrowed bytes passed). The old bytes are freed
        # with `storage` after the swap.
        swap(self.owned, storage)
        self.source = Int(self.owned.unsafe_ptr())
        _ = storage
        _ = self.shape
        _ = self.strides
        self._publish()

    def _publish(mut self):
        """THE PUBLISHING PASS (core/nan_canon.mojo) over a float member's C-order bytes, so two machines' saved files
        (and every hash of them) are equal: each NaN word becomes its format's one word. Bytes the member owns are
        rewritten in place; a VIEW of words it was lent (a fitted state's own words, a caller's array) is never
        modified: it is read once and copied into `owned` only when it holds a NaN. A non-float member pays one text
        compare chain; `fast` compiles nothing. Once per member per save."""
        comptime if NAN_CANON_ON:
            var code = nan_canon_npy_dtype(self.dtype)
            if code < 0 or self.size == 0 or self.width <= 0:
                return
            var count = self.size // self.width
            if len(self.owned) > 0 and self.source == Int(self.owned.unsafe_ptr()):
                _ = nan_canon_words(self.source, code, count)
                return
            if not nan_words_any(self.source, code, count):
                return
            var copy = List[UInt8](length=self.size, fill=0)
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(copy.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=self.source),
                          count=self.size)
            swap(self.owned, copy)
            self.source = Int(self.owned.unsafe_ptr())
            _ = copy
            _ = nan_canon_words(self.source, code, count)


def archive_owned(name: String, dtype: String, var shape: List[Int], width: Int,
                  var bytes: List[UInt8]) -> NativeArchiveMember:
    var strides = List[Int](length=len(shape), fill=0)
    var step = width
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = step
        step *= shape[axis]
    return NativeArchiveMember(name, dtype, shape^, strides^, 0, len(bytes), width, bytes^)


def archive_contiguous_strides(shape: List[Int], width: Int, fortran: Bool) raises -> List[Int]:
    var strides = List[Int](length=len(shape), fill=0)
    var step = width
    for k in range(len(shape)):
        var axis = k if fortran else len(shape) - 1 - k
        var dimension = shape[axis]
        if dimension < 0 or (dimension > 0 and step > 9223372036854775807 // dimension):
            raise Error("OverflowError: checkpoint Array shape exceeds native storage")
        strides[axis] = step
        step *= dimension
    return strides^


def archive_unicode(name: String, values: List[List[UInt32]]) -> NativeArchiveMember:
    var width = 1
    for item in values:
        width = max(width, len(item))
    var bytes = List[UInt8](length=len(values) * width * 4, fill=0)
    var source = values.unsafe_ptr()
    var dst = bytes.unsafe_ptr()
    def encode(unit: Int) {imm source, imm dst, imm width}:
        for i in range(len(source[unsafe_offset=unit])):
            var word = source[unsafe_offset=unit][i]
            for byte in range(4):
                dst[unsafe_offset=(unit * width + i) * 4 + byte] = UInt8((word >> UInt32(8 * byte)) & 255)
    host_parallelize(encode, len(values))
    _ = values
    return archive_owned(name, "<U" + String(width), [len(values)], width * 4, bytes^)


def archive_string(name: String, text: String) -> NativeArchiveMember:
    var bytes = List[UInt8]()
    var count = 0
    for point in text.codepoints():
        archive_uint(bytes, UInt64(Int(point)), 4)
        count += 1
    if count == 0:
        archive_uint(bytes, 0, 4)
        count = 1
    return archive_owned(name, "<U" + String(count), [1], count * 4, bytes^)


def archive_f64(name: String, value: Float64) -> NativeArchiveMember:
    var bytes = List[UInt8]()
    archive_uint(bytes, bitcast[DType.uint64](value), 8)
    return archive_owned(name, "<f8", [1], 8, bytes^)


def archive_linear_members(var coef: NativeArchiveMember, estimator: String, mode: String,
    features: Int, intercepts: List[Float64], fit_intercept: Bool, ridge: Bool, alpha: Float64) -> List[NativeArchiveMember]:
    """`mojolearn-linear-2`: `coef` is features words (one target) or a
    targets x features Ridge, `intercepts` one value per target."""
    var members = List[NativeArchiveMember]()
    # Deterministic lexical order is the existing archive's member order.
    if ridge:
        members.append(archive_f64("alpha", alpha))
    members.append(coef^)
    members.append(archive_string("estimator", estimator))
    members.append(archive_string("format", "mojolearn-linear-2"))
    if len(intercepts) == 1:
        members.append(archive_f64("intercept", intercepts[0]))
    else:
        var words = List[UInt8]()
        for t in range(len(intercepts)):  # small-loop(the targets' intercepts)
            archive_uint(words, bitcast[DType.uint64](intercepts[t]), 8)
        members.append(archive_owned("intercept", "<f8", [len(intercepts)], 8, words^))
    var meta = List[UInt8]()
    archive_uint(meta, bitcast[DType.uint64](Int64(features)), 8)
    archive_uint(meta, UInt64(fit_intercept), 8)
    members.append(archive_owned("meta", "<i8", [2], 8, meta^))
    members.append(archive_string("numeric_mode", mode))
    return members^


struct NativeZipRecord(Defaultable, Movable):
    var filename: List[UInt8]
    var header: List[UInt8]
    var crc: UInt32
    var size: Int
    var offset: Int

    def __init__(out self):
        self.filename = List[UInt8]()
        self.header = List[UInt8]()
        self.crc = 0
        self.size = 0
        self.offset = 0


def archive_prepare_member(mut member: NativeArchiveMember, library: Int) raises -> NativeZipRecord:
    member.prepare()
    var result = NativeZipRecord()
    result.filename = archive_text_bytes(member.name + ".npy")
    for byte in result.filename:
        if byte > 127:
            raise Error("archive member names require ASCII")
    var shape = String("(")
    for i in range(len(member.shape)):
        if i:
            shape += ", "
        shape += String(member.shape[i])
    if len(member.shape) == 1:
        shape += ","
    shape += ")"
    var text = "{'descr': '" + member.dtype + "', 'fortran_order': False, 'shape': " + shape + ", }"
    var body = archive_text_bytes(text)
    var padding = 64 - ((10 + len(body) + 1) % 64)
    var length = len(body) + padding + 1
    if length >= 65536:
        raise Error("npy header too long for format 1.0")
    result.header.append(147)
    archive_append(result.header, archive_text_bytes("NUMPY"))
    result.header.append(1)
    result.header.append(0)
    archive_uint(result.header, UInt64(length), 2)
    archive_append(result.header, body)
    for i in range(padding):
        result.header.append(32)
    result.header.append(10)
    result.size = len(result.header) + member.size
    if result.size > 2147483647:
        raise Error("RuntimeError: File size too large, try using force_zip64")
    result.crc = archive_crc32(library, 0, Int(result.header.unsafe_ptr()), len(result.header))
    result.crc = archive_crc32(library, result.crc, member.source, member.size)
    _ = member
    return result^


def archive_prepare(mut members: List[NativeArchiveMember]) raises -> List[NativeZipRecord]:
    var records = List[NativeZipRecord]()
    if len(members) == 0:
        return records^
    var library = archive_zlib()
    var errors = List[String](length=len(members), fill=String(""))
    for i in range(len(members)):
        records.append(NativeZipRecord())
    var mp = members.unsafe_ptr()
    var rp = records.unsafe_ptr()
    var ep = errors.unsafe_ptr()
    def prepare(unit: Int) {imm mp, imm rp, imm ep, imm library}:
        try:
            rp[unsafe_offset=unit] = archive_prepare_member(mp[unsafe_offset=unit], library)
        except problem:
            ep[unsafe_offset=unit] = String(problem)
    host_parallelize(prepare, len(members))
    for error in errors:
        if error.byte_length():
            raise Error(error)
    _ = members
    return records^


def archive_local(mut record: NativeZipRecord, offset: Int) -> List[UInt8]:
    record.offset = offset
    var bytes = List[UInt8]()
    archive_uint(bytes, 0x04034B50, 4)
    var words: List[UInt64] = [20, 0, 0, 0, 33]
    for word in words:
        archive_uint(bytes, word, 2)
    archive_uint(bytes, UInt64(record.crc), 4)
    archive_uint(bytes, UInt64(record.size), 4)
    archive_uint(bytes, UInt64(record.size), 4)
    archive_uint(bytes, UInt64(len(record.filename)), 2)
    archive_uint(bytes, 0, 2)
    archive_append(bytes, record.filename)
    archive_append(bytes, record.header)
    return bytes^


def archive_central(record: NativeZipRecord) -> List[UInt8]:
    var wide = record.offset > 2147483647
    var version = UInt64(45 if wide else 20)
    var bytes = List[UInt8]()
    archive_uint(bytes, 0x02014B50, 4)
    var words: List[UInt64] = [(3 << 8) | version, version, 0, 0, 0, 33]
    for word in words:
        archive_uint(bytes, word, 2)
    archive_uint(bytes, UInt64(record.crc), 4)
    archive_uint(bytes, UInt64(record.size), 4)
    archive_uint(bytes, UInt64(record.size), 4)
    archive_uint(bytes, UInt64(len(record.filename)), 2)
    archive_uint(bytes, UInt64(12 if wide else 0), 2)
    archive_uint(bytes, 0, 2)
    archive_uint(bytes, 0, 2)
    archive_uint(bytes, 0, 2)
    archive_uint(bytes, 0o644 << 16, 4)
    archive_uint(bytes, UInt64(0xFFFFFFFF if wide else record.offset), 4)
    archive_append(bytes, record.filename)
    if wide:
        archive_uint(bytes, 1, 2)
        archive_uint(bytes, 8, 2)
        archive_uint(bytes, UInt64(record.offset), 8)
    return bytes^


def archive_footer(count: Int, directory: Int, end: Int) -> List[UInt8]:
    var size = end - directory
    var bytes = List[UInt8]()
    if count > 65535 or directory > 2147483647 or size > 2147483647:
        archive_uint(bytes, 0x06064B50, 4)
        archive_uint(bytes, 44, 8)
        archive_uint(bytes, 45, 2)
        archive_uint(bytes, 45, 2)
        archive_uint(bytes, 0, 4)
        archive_uint(bytes, 0, 4)
        archive_uint(bytes, UInt64(count), 8)
        archive_uint(bytes, UInt64(count), 8)
        archive_uint(bytes, UInt64(size), 8)
        archive_uint(bytes, UInt64(directory), 8)
        archive_uint(bytes, 0x07064B50, 4)
        archive_uint(bytes, 0, 4)
        archive_uint(bytes, UInt64(end), 8)
        archive_uint(bytes, 1, 4)
    archive_uint(bytes, 0x06054B50, 4)
    archive_uint(bytes, 0, 2)
    archive_uint(bytes, 0, 2)
    archive_uint(bytes, UInt64(min(count, 65535)), 2)
    archive_uint(bytes, UInt64(min(count, 65535)), 2)
    archive_uint(bytes, UInt64(min(size, 0xFFFFFFFF)), 4)
    archive_uint(bytes, UInt64(min(directory, 0xFFFFFFFF)), 4)
    archive_uint(bytes, 0, 2)
    return bytes^
