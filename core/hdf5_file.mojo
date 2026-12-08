# SPDX-License-Identifier: Apache-2.0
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
Metadata checksums (Jenkins lookup3 of version 2 structures) are not verified: a structure is read as it lies.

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
    arena; `gcol_slot` the global heap collections indexed so far (absolute address -> slot of `gcol_objects`, each
    slot [absolute data offset, size] per object index, -1 for an absent index)."""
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
    var gcol_address: List[Int]
    var gcol_objects: List[List[Int]]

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
        self.gcol_address = List[Int]()
        self.gcol_objects = List[List[Int]]()

    def need(self, at: Int, count: Int, what: String) raises:
        """Refused when bytes [at, at + count) are not all in the file (a structure cut short or an address past
        the end)."""
        if at < 0 or count < 0 or at + count > len(self.data):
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
