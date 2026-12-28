# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HDF5 FILE, READ ONCE (lane hdf5, 2026-12-07; Andrew: everything behind the C interface, no third-party library):
the bytes of one HDF5 file, its superblock and the words every other part of the reader shares. Python-free; no HDF5
library: the layouts are the HDF5 File Format Specification's (version 3.0), written here from it.

THE FILES (module per part, each importing only the ones above it):
  core/hdf5_file.mojo   H5File (the bytes, the superblock's sizes and root, the datatype arena), the little-endian
                        words, the refusals
  core/hdf5_heap.mojo   the local heap, the global heap (variable-length data), the fractal heap and the version 2
                        B-tree (new-style groups' dense links and dense attributes)
  core/hdf5_read.mojo   object headers v1 / v2 and their messages (dataspace, datatype, fill value, layout, filter
                        pipeline, attributes, links, link / attribute info, symbol table, continuation), groups (symbol
                        table + B-tree v1 + local heap; link messages; fractal heap + v2 B-tree), paths, attributes
  core/hdf5_data.mojo   dataset bytes: compact, contiguous, chunked (B-tree v1; the v4 indexes single chunk, implicit
                        and fixed array), the deflate and shuffle filters (chunks inflated in parallel across the host's
                        cores), and the element conversions (integers, floats, strings, compound members, enums)

THE SUPERBLOCK: searched at byte 0, 512, 1024, 2048, ... (the format's rule); versions 0 and 1 (sizes of offsets and
lengths, the base address, the root group's symbol table entry with its cached B-tree and local heap) and versions 2
and 3 (sizes, base address, the root group's object header). Every address in the file is relative to the base
address; the "undefined address" (all bits set) is H5_UNDEF here.

REFUSED BY NAME (the feature and where): a superblock version above 3, sizes of offsets or lengths other than 2, 4
or 8, a file driver other than the default (a driver information block), and every feature the other parts name.
METADATA CHECKSUMS (audit-dist, 2026-12-07; was: not verified): the Jenkins lookup3 sum the format stores after a
version 2 / 3 superblock, a version 2 object header and each of its continuation blocks, a version 2 B-tree's header
and nodes, a fractal heap's header, indirect blocks and (when its header says so) direct blocks is computed
(`h5_lookup3`, libhdf5's H5_checksum_lookup3: `hashlittle` read byte by byte, initval 0) and compared; a mismatch is
refused by name ("... metadata checksum does not match"), never read as it lies. Each structure is summed once per
time the reader parses it (no element loop sums anything).
BOUNDS (audit-dist): every length and offset taken from the file is checked before use in a form that cannot overflow
(`need`: count <= file length - at); a walk over a structure that points to other structures (B-trees, continuation
chains, fractal heap blocks) refuses a structure it meets twice or a depth its header does not allow.

CARE: the file is read from disk ONCE per public read (one `read_bytes`); every later step reads these bytes in place.
No state outside the H5File the caller holds."""
from std.os.path import isfile
from core.member_schema_text import schema_repr_text

comptime H5_UNDEF = -1
comptime H5U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: datatype classes (the datatype message's class field)
comptime H5T_FIXED = 0
comptime H5T_FLOAT = 1
comptime H5T_TIME = 2
comptime H5T_STRING = 3
comptime H5T_BITFIELD = 4
comptime H5T_OPAQUE = 5
comptime H5T_COMPOUND = 6
comptime H5T_REFERENCE = 7
comptime H5T_ENUM = 8
comptime H5T_VLEN = 9
comptime H5T_ARRAY = 10


def h5_class_name(cls: Int) -> String:
    if cls == H5T_FIXED:
        return "fixed-point"
    if cls == H5T_FLOAT:
        return "floating-point"
    if cls == H5T_TIME:
        return "time"
    if cls == H5T_STRING:
        return "string"
    if cls == H5T_BITFIELD:
        return "bitfield"
    if cls == H5T_OPAQUE:
        return "opaque"
    if cls == H5T_COMPOUND:
        return "compound"
    if cls == H5T_REFERENCE:
        return "reference"
    if cls == H5T_ENUM:
        return "enumeration"
    if cls == H5T_VLEN:
        return "variable-length"
    if cls == H5T_ARRAY:
        return "array"
    return "class " + String(cls)


struct H5Type(Copyable, Movable):
    """One datatype of the file's arena (H5File.types): `cls` its class, `size` its element bytes, `big` big-endian,
    `signed` a signed integer, `pad` / `charset` a string's padding (0 null-terminated, 1 null-padded, 2 space-padded)
    and character set; `vlen_string` a variable-length string (else a sequence) of `base`; a compound's members
    (`names`, `offsets`, `members`: arena indices) or an enumeration's (`names`, `values`) over `base`."""
    var cls: Int
    var size: Int
    var big: Bool
    var signed: Bool
    var pad: Int
    var charset: Int
    var vlen_string: Bool
    var base: Int
    var names: List[String]
    var offsets: List[Int]
    var members: List[Int]
    var values: List[Int]

    def __init__(out self, cls: Int, size: Int):
        self.cls = cls
        self.size = size
        self.big = False
        self.signed = False
        self.pad = 0
        self.charset = 0
        self.vlen_string = False
        self.base = -1
        self.names = List[String]()
        self.offsets = List[Int]()
        self.members = List[Int]()
        self.values = List[Int]()


struct H5File(Movable):
    """One HDF5 file read whole (module note). `so` / `sl` the sizes of offsets and lengths; `base` the base address
    (absolute byte of address 0); `root` the root group's object header (absolute); `root_btree` / `root_heap` the
    symbol table a version 0 / 1 superblock caches for the root group (H5_UNDEF when none); `types` the datatype
    arena (every datatype message parsed once, its index kept by the object that holds it)."""
    var path: String
    var data: List[UInt8]
    var version: Int
    var so: Int
    var sl: Int
    var base: Int
    var root: Int
    var root_btree: Int
    var root_heap: Int
    var types: List[H5Type]

    def __init__(out self, var path: String, var data: List[UInt8]):
        self.path = path^
        self.data = data^
        self.version = 0
        self.so = 8
        self.sl = 8
        self.base = 0
        self.root = H5_UNDEF
        self.root_btree = H5_UNDEF
        self.root_heap = H5_UNDEF
        self.types = List[H5Type]()

    def need(self, at: Int, count: Int, what: String) raises:
        """Refused when bytes [at, at + count) are not all in the file (a structure cut short or an address past
        the end)."""
        # audit-dist: `count > len - at`, never `at + count > len` (a length word near 2**63 wrapped the sum negative
        # and passed the old test)
        if at < 0 or count < 0 or at > len(self.data) or count > len(self.data) - at:
            raise Error("ValueError: " + schema_repr_text(self.path) + " is not a readable HDF5 file: " + what
                + " at byte " + String(at) + " (" + String(count) + " bytes) runs past the end of the file ("
                + String(len(self.data)) + " bytes)")

    def refuse(self, feature: String, where: String, at: Int) -> Error:
        """THE ONE REFUSAL BY NAME: the feature and where it is in the file."""
        return Error("NotImplementedError: " + schema_repr_text(self.path) + ": " + feature + " (" + where
            + ", byte " + String(at) + ") is not read by Mojolearn's HDF5 reader")

    def bad(self, what: String, at: Int) -> Error:
        """A structure that is not what the format says it is (a wrong signature, an impossible field)."""
        return Error("ValueError: " + schema_repr_text(self.path) + " is not a readable HDF5 file: " + what
            + " at byte " + String(at))

    @always_inline
    def u8(self, at: Int) -> Int:
        return Int(self.data[at])

    @always_inline
    def le(self, at: Int, count: Int) -> Int:
        """An unsigned little-endian word of `count` bytes (1 .. 8) at byte `at` (the caller checked the bytes)."""
        var v = 0
        for k in range(count):  # small-loop(one field's bytes: at most 8)
            v |= Int(self.data[at + k]) << (8 * k)
        return v

    def u16(self, at: Int) raises -> Int:
        self.need(at, 2, "a 16-bit field")
        return self.le(at, 2)

    def u32(self, at: Int) raises -> Int:
        self.need(at, 4, "a 32-bit field")
        return self.le(at, 4)

    def length(self, at: Int) raises -> Int:
        """A "size of lengths" word."""
        self.need(at, self.sl, "a length field")
        var v = self.le(at, self.sl)
        if v < 0:
            raise self.bad("a length above 2**63", at)
        return v

    def address(self, at: Int) raises -> Int:
        """A "size of offsets" word as an absolute byte (base + address); H5_UNDEF for the undefined address."""
        self.need(at, self.so, "an address field")
        var undefined = True
        for k in range(self.so):  # small-loop(one address's bytes)
            if self.data[at + k] != 255:
                undefined = False
        if undefined:
            return H5_UNDEF
        var v = self.le(at, self.so)
        if v < 0:
            raise self.bad("an address above 2**63", at)
        return self.base + v

    def signature(self, at: Int, sig: String) raises -> Bool:
        var s = sig.as_bytes()
        if at < 0 or at + len(s) > len(self.data):
            return False
        for k in range(len(s)):  # small-loop(a 4-byte signature)
            if self.data[at + k] != s[k]:
                return False
        return True

    def expect(self, at: Int, sig: String, what: String) raises:
        if not self.signature(at, sig):
            raise self.bad(what + " without its signature \"" + sig + "\"", at)

    def cstring(self, at: Int, what: String) raises -> String:
        """The NUL-terminated text at byte `at`."""
        if at < 0 or at >= len(self.data):  # audit-dist: a name offset outside the file was read before the test
            raise self.bad(what + " outside the file", at)
        var end = at
        while end < len(self.data) and self.data[end] != 0:  # small-loop(one name's bytes)
            end += 1
        if end >= len(self.data):
            raise self.bad(what + " without its terminating NUL", at)
        return self.text(at, end - at)

    def text(self, at: Int, count: Int) raises -> String:
        self.need(at, count, "a name")
        if count == 0:
            return String("")
        var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=self.at_address() + at),
                         length=count)
        return String(from_utf8=bytes)

    def at_address(self) -> Int:
        """The address of the file's first byte (for pointer reads in place)."""
        return Int(self.data.unsafe_ptr())

    def verify_sum(self, start: Int, count: Int, what: String, zero_at: Int = -1) raises:
        """THE METADATA CHECKSUM (module note): the lookup3 sum of bytes [start, start + count) against the 32-bit
        little-endian word stored at start + count; `zero_at` (an offset from `start`) the four bytes summed as 0
        (a direct block's own checksum field, inside the summed range: then the stored word is read there)."""
        var stored_at = start + count if zero_at < 0 else start + zero_at
        self.need(start, count, what)
        self.need(stored_at, 4, what + "'s checksum")
        var stored = self.le(stored_at, 4)
        var computed = Int(h5_lookup3(self.at_address() + start, count, zero_at))
        if stored != computed:
            raise self.bad(what + "'s metadata checksum does not match (stored " + String(stored) + ", computed "
                + String(computed) + ")", start)

    def mul(self, a: Int, b: Int, what: String, at: Int) raises -> Int:
        """a * b for sizes read from the file (a, b >= 0), refused when the product passes 2**62 (audit-dist: an
        element count times an item size wrapped)."""
        if a < 0 or b < 0:
            raise self.bad(what + " of a negative size", at)
        if a != 0 and b > (1 << 62) // a:
            raise self.bad(what + " larger than 2**62 bytes", at)
        return a * b


# ---- the metadata checksum: Bob Jenkins' lookup3 (public domain), as libhdf5's H5_checksum_lookup3 computes it


@always_inline
def _rot(x: UInt32, k: Int) -> UInt32:
    return (x << UInt32(k)) | (x >> UInt32(32 - k))


@always_inline
def _word(p: H5U8P, at: Int, end: Int, zero_at: Int) -> UInt32:
    """The little-endian word of bytes at .. at + 3 (a byte at or past `end` counts 0: the last block's fall-through;
    a byte in [zero_at, zero_at + 4) counts 0)."""
    var v = UInt32(0)
    for k in range(4):  # small-loop(one word's bytes)
        var i = at + k
        if i < end and not (zero_at >= 0 and i >= zero_at and i < zero_at + 4):
            v |= UInt32(p[unsafe_offset=i]) << UInt32(8 * k)
    return v


def h5_lookup3(address: Int, count: Int, zero_at: Int = -1, initval: UInt32 = 0) -> UInt32:
    """`hashlittle(key, count, initval)` of lookup3.c over the `count` bytes at memory `address`, the bytes read one at
    a time (libhdf5 H5checksum.c H5_checksum_lookup3; endianness-free). Known answers (lookup3.c driver5):
    "" -> 0xdeadbeef; "Four score and seven years ago" (30 bytes) -> 0x17770551, with initval 1 -> 0xcd628161.
    `zero_at` >= 0: the four bytes from that offset summed as 0. Wrapping 32-bit arithmetic throughout."""
    var p = H5U8P(unsafe_from_address=address)
    var a = UInt32(0xDEADBEEF) + UInt32(count & 0xFFFFFFFF) + initval
    var b = a
    var c = a
    var at = 0
    var length = count
    while length > 12:  # small-loop(a metadata structure's 12-byte blocks)
        a += _word(p, at, count, zero_at)
        b += _word(p, at + 4, count, zero_at)
        c += _word(p, at + 8, count, zero_at)
        # mix(a, b, c)
        a -= c
        a ^= _rot(c, 4)
        c += b
        b -= a
        b ^= _rot(a, 6)
        a += c
        c -= b
        c ^= _rot(b, 8)
        b += a
        a -= c
        a ^= _rot(c, 16)
        c += b
        b -= a
        b ^= _rot(a, 19)
        a += c
        c -= b
        c ^= _rot(b, 4)
        b += a
        length -= 12
        at += 12
    if length == 0:
        return c
    # the last block (1 .. 12 bytes; the bytes past the end count 0), then final(a, b, c)
    a += _word(p, at, count, zero_at)
    b += _word(p, at + 4, count, zero_at)
    c += _word(p, at + 8, count, zero_at)
    c ^= b
    c -= _rot(b, 14)
    a ^= c
    a -= _rot(c, 11)
    b ^= a
    b -= _rot(a, 25)
    c ^= b
    c -= _rot(b, 16)
    a ^= c
    a -= _rot(c, 4)
    b ^= a
    b -= _rot(a, 14)
    c ^= b
    c -= _rot(b, 24)
    return c


@always_inline
def h5_pad8(n: Int) -> Int:
    return (n + 7) // 8 * 8


@always_inline
def h5_log2(value: Int) -> Int:
    """floor(log2(value)) for value >= 1 (0 for 0)."""
    var v = value
    var r = 0
    while v > 1:  # small-loop(a word's bits)
        v >>= 1
        r += 1
    return r


@always_inline
def h5_enc_size(value: Int) -> Int:
    """H5VM_limit_enc_size: the bytes that encode `value` (log2(value) / 8 + 1)."""
    return h5_log2(value) // 8 + 1


def h5_open(path: String) raises -> H5File:
    """The HDF5 file at `path`, read once, its superblock parsed (module note)."""
    if not isfile(path):
        raise Error("FileNotFoundError: [Errno 2] Unable to open file (unable to open file: name = '" + path
            + "', errno = 2, error message = 'No such file or directory')")
    var data = List[UInt8]()
    try:
        with open(path, "r") as fh:
            data = fh.read_bytes()
    except error:
        raise Error("OSError: cannot read " + schema_repr_text(path) + ": " + String(error))
    return h5_from_bytes(path, data^)


def h5_from_bytes(path: String, var data: List[UInt8]) raises -> H5File:
    """An HDF5 file's bytes (already in memory) with its superblock parsed; `path` names it in refusals."""
    var f = H5File(path.copy(), data^)
    var at = 0
    var found = False
    while at + 8 <= len(f.data):  # small-loop(the superblock's candidate places: 0, 512, 1024, 2048, ...)
        if (f.u8(at) == 0x89 and f.u8(at + 1) == 0x48 and f.u8(at + 2) == 0x44 and f.u8(at + 3) == 0x46
                and f.u8(at + 4) == 0x0D and f.u8(at + 5) == 0x0A and f.u8(at + 6) == 0x1A and f.u8(at + 7) == 0x0A):
            found = True
            break
        at = 512 if at == 0 else 2 * at
    if not found:
        raise Error("OSError: Unable to open file (file signature not found): " + schema_repr_text(path)
            + " is not an HDF5 file")
    f.need(at, 12, "the superblock")
    f.version = f.u8(at + 8)
    if f.version == 0 or f.version == 1:
        f.need(at, 24, "the superblock")
        f.so = f.u8(at + 13)
        f.sl = f.u8(at + 14)
        _sizes(f, at)
        var p = at + (24 if f.version == 0 else 28)
        f.need(p, 4 * f.so, "the superblock's addresses")
        # the base address: the superblock's own place (libhdf5's H5F__super_read moves the stored base address to
        # the superblock when they differ: a file with a user block counts its addresses from the superblock)
        f.base = at
        var driver = f.address(p + 3 * f.so)
        if driver != H5_UNDEF:
            raise f.refuse("a file driver information block (a non-default file driver)", "superblock", p + 3 * f.so)
        # the root group's symbol table entry: link name offset, object header address, cache type, reserved,
        # scratch-pad (cache type 1: the group's B-tree and local heap)
        var entry = p + 4 * f.so
        f.need(entry, 2 * f.so + 24, "the root group's symbol table entry")
        f.root = f.address(entry + f.so)
        var cache = f.le(entry + 2 * f.so, 4)
        if cache == 1:
            f.root_btree = f.address(entry + 2 * f.so + 8)
            f.root_heap = f.address(entry + 3 * f.so + 8)
    elif f.version == 2 or f.version == 3:
        f.so = f.u8(at + 9)
        f.sl = f.u8(at + 10)
        _sizes(f, at)
        var p = at + 12
        f.need(p, 4 * f.so + 4, "the superblock")
        # audit-dist: the superblock's checksum (its 12 + 4 offsets' bytes, the sum after them)
        f.verify_sum(at, 12 + 4 * f.so, "the superblock")
        f.base = at
        f.root = f.address(p + 3 * f.so)
    else:
        raise f.refuse("superblock version " + String(f.version), "superblock", at + 8)
    if f.root == H5_UNDEF:
        raise f.bad("a superblock without a root group", at)
    return f^


def _sizes(f: H5File, at: Int) raises:
    if (f.so != 2 and f.so != 4 and f.so != 8) or (f.sl != 2 and f.sl != 4 and f.sl != 8):
        raise f.refuse("sizes of offsets " + String(f.so) + " and lengths " + String(f.sl)
            + " (2, 4 or 8 are read)", "superblock", at)
