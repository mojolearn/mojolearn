# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HDF5 OBJECTS, GROUPS AND ATTRIBUTES (lane hdf5, 2026-12-07; core/hdf5_file.mojo has the module map): a READ-ONLY
reader of the subset real files use, from the HDF5 File Format Specification 3.0 (section IV, the object header and
its messages). Python-free, no library.

OBJECT HEADERS: version 1 (16-byte prefix, 8-byte aligned messages, continuation blocks of bare messages) and version 2
  ("OHDR": the optional times and attribute phase words, chunk 0's size in 1 / 2 / 4 / 8 bytes, 4- or 6-byte message
  headers with the creation order, continuation blocks "OCHK"). An object header is parsed once per object a read
  visits; its messages are kept as places in the file's bytes (nothing copied).
MESSAGES READ: dataspace (0x01, versions 1 and 2: scalar, simple, null), datatype (0x03), fill value (0x04 old,
  0x05 versions 1-3), link (0x06), data layout (0x08, versions 1-4), filter pipeline (0x0B, versions 1 and 2),
  attribute (0x0C, versions 1-3), continuation (0x10), symbol table (0x11), link info (0x02), attribute info (0x15).
  Every other message is skipped (it changes no value a read returns: group info, modification times, comments,
  B-tree 'K' values, reference counts, ...). REFUSED BY NAME: a shared (committed) message, external data files
  (0x07, refused when the dataset is read).
DATATYPES: fixed-point (1, 2, 4, 8 bytes, either byte order, signed or not; bit offset 0 and full precision),
  floating-point (IEEE half, single and double, either byte order), strings (fixed-length: null-terminated,
  null-padded or space-padded; ASCII or UTF-8), compound (member versions 1-3; a member with array dimensions is
  refused), enumeration (over a fixed-point base: h5py's bool is one), variable-length strings and sequences.
  An object reference (an address: h5py's Reference) is read where its value is an attribute's (formats/h5ad_read.mojo).
  REFUSED BY NAME: time, bitfield, opaque, region reference, array, VAX floats, a fixed-point with padding bits.
GROUPS: old-style (the symbol table message: B-tree version 1 of group nodes "TREE" type 0, symbol nodes "SNOD",
  names in the local heap) and new-style (link messages in the header; dense: the link info message's fractal heap
  through its name-index version 2 B-tree). Children are listed in name order (h5py's default iteration order).
  Hard, soft and external links are followed (`h5_find`: a soft link's path from its group or the root, an external link's
  file beside this one or below its directory and nowhere else), at most H5_MAX_LINKS of the last two to one object.
ATTRIBUTES: compact (attribute messages) and dense (the attribute info message's fractal heap through its name-index
  B-tree); a shared datatype or dataspace inside an attribute is refused by name.

CARE: each object header is parsed once per object the caller asks for; a group's links once per listing; no element
loop here (the dataset's elements are core/hdf5_data.mojo's). State: the datatype arena of the H5File."""
from std.builtin.sort import sort
from std.collections import Dict
from std.os.path import isfile
from formats.hdf5_file import (
    H5File, H5Type, H5_UNDEF, h5_open, h5_pad8, h5_log2, h5_enc_size, h5_class_name, H5T_FIXED, H5T_FLOAT, H5T_STRING,
    H5T_COMPOUND, H5T_ENUM, H5T_VLEN, H5T_REFERENCE,
)
from formats.hdf5_heap import h5_local_heap_data, H5FHeap, h5_btree2_records

comptime _STRP = MutPointer[String, MutUntrackedOrigin]

#: dataspace kinds
comptime H5S_SCALAR = 0
comptime H5S_SIMPLE = 1
comptime H5S_NULL = 2

#: data layout classes
comptime H5D_COMPACT = 0
comptime H5D_CONTIGUOUS = 1
comptime H5D_CHUNKED = 2

#: chunk indexes (the layout message version 4's types; 0 the version 1 B-tree of versions 1-3)
comptime H5I_BTREE1 = 0
comptime H5I_SINGLE = 1
comptime H5I_IMPLICIT = 2
comptime H5I_FIXED_ARRAY = 3
comptime H5I_EXT_ARRAY = 4
comptime H5I_BTREE2 = 5

#: h5py's lzf filter (the HDF Group's registry of filters)
comptime H5Z_LZF = 32000
#: the checksum filter: four bytes behind each chunk
comptime H5Z_FLETCHER32 = 3
#: the most filters a pipeline has
comptime H5Z_MAX_FILTERS = 32

#: the soft and external links followed to one object (HDF5's own default)
comptime H5_MAX_LINKS = 16


# ---- datatypes


comptime H5_TYPE_MAX_DEPTH = 32  # nested compound / enumeration / variable-length bases a datatype may hold


def h5_parse_type(mut f: H5File, at: Int, where: String, depth: Int = 0) raises -> Tuple[Int, Int]:
    """The datatype message at byte `at`: (its index in f.types, its encoded bytes). Members and bases are parsed
    first (their indices are smaller). audit-dist: the nesting is bounded (a file of nested compounds recursed once
    per eight bytes, deep enough to exhaust the stack), a compound member must lie inside its element, and a
    variable-length element must hold its length, collection address and index."""
    if depth > H5_TYPE_MAX_DEPTH:
        raise f.refuse("a datatype nested more than " + String(H5_TYPE_MAX_DEPTH) + " levels deep", where, at)
    f.need(at, 8, "a datatype message")
    var first = f.u8(at)
    var cls = first & 15
    var version = first >> 4
    var bits = f.le(at + 1, 3)
    var size = f.le(at + 4, 4)
    if size < 1:  # (elements of no bytes: a dataset of any count of them lies in no bytes, and nothing bounds the count)
        raise f.bad("a datatype of 0 bytes", at)
    var t = H5Type(cls, size)
    var p = at + 8
    if cls == H5T_FIXED:
        f.need(p, 4, "a fixed-point datatype")
        t.big = (bits & 1) != 0
        t.signed = (bits & 8) != 0
        var offset = f.le(p, 2)
        var precision = f.le(p + 2, 2)
        p += 4
        if size != 1 and size != 2 and size != 4 and size != 8:
            raise f.refuse("a " + String(size) + "-byte fixed-point datatype", where, at)
        if offset != 0 or precision != 8 * size:
            raise f.refuse("a fixed-point datatype with padding bits (offset " + String(offset) + ", precision "
                + String(precision) + ")", where, at)
    elif cls == H5T_FLOAT:
        f.need(p, 12, "a floating-point datatype")
        if (bits & 0x40) != 0:
            raise f.refuse("a VAX-order floating-point datatype", where, at)
        t.big = (bits & 1) != 0
        var precision = f.le(p + 2, 2)
        var exp_at = f.u8(p + 4)
        var exp_size = f.u8(p + 5)
        var mant_at = f.u8(p + 6)
        var mant_size = f.u8(p + 7)
        var bias = f.le(p + 8, 4)
        p += 12
        var ieee = (size == 2 and precision == 16 and exp_at == 10 and exp_size == 5 and mant_at == 0
                    and mant_size == 10 and bias == 15) or (
                    size == 4 and precision == 32 and exp_at == 23 and exp_size == 8 and mant_at == 0
                    and mant_size == 23 and bias == 127) or (
                    size == 8 and precision == 64 and exp_at == 52 and exp_size == 11 and mant_at == 0
                    and mant_size == 52 and bias == 1023)
        if not ieee or f.le(p - 12, 2) != 0:
            raise f.refuse("a " + String(size) + "-byte non-IEEE floating-point datatype", where, at)
    elif cls == H5T_STRING:
        t.pad = bits & 15
        t.charset = (bits >> 4) & 15
    elif cls == H5T_COMPOUND:
        var n = bits & 0xFFFF
        for _ in range(n):  # small-loop(the compound's members)
            var name = f.cstring(p, "a compound member's name")
            var name_bytes = name.byte_length() + 1
            p += h5_pad8(name_bytes) if version < 3 else name_bytes
            var offset = 0
            if version == 1:
                f.need(p, 32, "a compound member")
                offset = f.le(p, 4)
                var rank = f.u8(p + 4)
                if rank != 0:
                    raise f.refuse("a compound member with array dimensions ('" + name + "')", where, p)
                p += 32
            elif version == 2:
                f.need(p, 4, "a compound member")
                offset = f.le(p, 4)
                p += 4
            else:
                var w = h5_enc_size(size)
                f.need(p, w, "a compound member")
                offset = f.le(p, w)
                p += w
            var member = h5_parse_type(f, p, where, depth + 1)
            p += member[1]
            if offset < 0 or f.types[member[0]].size > size - offset:
                raise f.bad("a compound member ('" + name + "') past its element's " + String(size) + " bytes", p)
            t.names.append(name^)
            t.offsets.append(offset)
            t.members.append(member[0])
    elif cls == H5T_ENUM:
        var n = bits & 0xFFFF
        var base = h5_parse_type(f, p, where, depth + 1)
        p += base[1]
        t.base = base[0]
        if f.types[base[0]].cls != H5T_FIXED:
            raise f.refuse("an enumeration over a " + h5_class_name(f.types[base[0]].cls) + " base", where, at)
        if f.types[base[0]].size != size:  # (an element is read as its base: a wider one would be read past the last)
            raise f.bad("an enumeration of " + String(size) + " bytes over a base of " + String(f.types[base[0]].size), at)
        for _ in range(n):  # small-loop(the enumeration's names)
            var name = f.cstring(p, "an enumeration name")
            var name_bytes = name.byte_length() + 1
            p += h5_pad8(name_bytes) if version < 3 else name_bytes
            t.names.append(name^)
        var item = f.types[base[0]].size
        f.need(p, n * item, "an enumeration's values")
        var big = f.types[base[0]].big
        var signed = f.types[base[0]].signed
        for k in range(n):  # small-loop(the enumeration's values)
            t.values.append(h5_int_at(f.data, p + k * item, item, big, signed))
        p += n * item
    elif cls == H5T_VLEN:
        t.vlen_string = (bits & 15) == 1
        t.pad = (bits >> 4) & 15
        t.charset = (bits >> 8) & 15
        var base = h5_parse_type(f, p, where, depth + 1)
        p += base[1]
        t.base = base[0]
        if size < 8 + f.so:
            raise f.bad("a variable-length element of " + String(size) + " bytes (its length, collection address and "
                + "index take " + String(8 + f.so) + ")", at)
    elif cls == H5T_REFERENCE and (bits & 15) == 0 and size == f.so:
        pass  # an object reference: the object's address, no properties
    else:
        raise f.refuse("an HDF5 " + h5_class_name(cls) + " datatype", where, at)
    f.types.append(t^)
    return (len(f.types) - 1, p - at)


@always_inline
def h5_int_at(data: List[UInt8], at: Int, size: Int, big: Bool, signed: Bool) -> Int:
    """An integer element of `size` bytes (1, 2, 4, 8) at byte `at` (uint64 above 2**63 wraps)."""
    var u = 0
    for k in range(size):  # small-loop(one element's bytes)
        var b = Int(data[at + (k if big else size - 1 - k)])
        u = (u << 8) | b
    if signed and size < 8 and (u >> (8 * size - 1)) & 1 == 1:
        u -= 1 << (8 * size)
    return u


# ---- dataspace


struct H5Space(Copyable, Movable):
    """A dataspace: `kind` (H5S_*; -1 none), `dims`, and `maxdims` (the maximum dimensions when the message holds
    them, an unlimited one as -1; else equal to `dims`)."""
    var kind: Int
    var dims: List[Int]
    var maxdims: List[Int]

    def __init__(out self):
        self.kind = -1
        self.dims = List[Int]()
        self.maxdims = List[Int]()

    def count(self) -> Int:
        if self.kind == H5S_NULL:
            return 0
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the dataspace's axes)
            n *= self.dims[k]
        return n


def h5_parse_space(f: H5File, at: Int, where: String) raises -> H5Space:
    f.need(at, 8, "a dataspace message")
    var version = f.u8(at)
    var rank = f.u8(at + 1)
    var s = H5Space()
    var p = at
    if version == 1:
        s.kind = H5S_SIMPLE if rank > 0 else H5S_SCALAR
        p = at + 8
    elif version == 2:
        s.kind = f.u8(at + 3)
        p = at + 4
        if s.kind > 2:
            raise f.bad("a dataspace of an unknown type", at)
    else:
        raise f.refuse("dataspace message version " + String(version), where, at)
    var flags = f.u8(at + 2)
    f.need(p, rank * f.sl, "a dataspace's dimensions")
    var elements = 1
    for k in range(rank):  # small-loop(the dataspace's axes)
        var n = f.length(p + k * f.sl)
        # audit-dist: the element count fits in 2**62 (H5Space.count multiplied the dims unchecked and wrapped)
        elements = f.mul(elements, n, "a dataspace", at)
        s.dims.append(n)
    p += rank * f.sl
    if (flags & 1) != 0:
        f.need(p, rank * f.sl, "a dataspace's maximum dimensions")
        for k in range(rank):  # small-loop(the dataspace's axes)
            var undefined = True
            for b in range(f.sl):  # small-loop(one length's bytes)
                if f.data[p + k * f.sl + b] != 255:
                    undefined = False
            s.maxdims.append(-1 if undefined else f.le(p + k * f.sl, f.sl))
    else:
        s.maxdims = s.dims.copy()
    return s^


# ---- object headers


struct H5Object(Movable):
    """One object header's messages (module note), kept as places in the file's bytes."""
    var addr: Int
    var type_index: Int
    var space: H5Space
    var layout: Int
    var layout_at: Int
    var data_at: Int
    var data_size: Int
    var chunk: List[Int]
    var index: Int
    var page_bits: Int
    var single_size: Int
    var single_mask: Int
    var chunk_flags: Int
    var filter_ids: List[Int]
    var filter_value: List[Int]
    var filter_optional: List[Bool]
    var filters_at: Int
    var fill_at: Int
    var fill_size: Int
    var attr_at: List[Int]
    var link_at: List[Int]
    var link_heap: Int
    var link_names: Int
    var attr_heap: Int
    var attr_names: Int
    var symtab_btree: Int
    var symtab_heap: Int
    var external_at: Int
    var group: Bool

    def __init__(out self, addr: Int):
        self.addr = addr
        self.type_index = -1
        self.space = H5Space()
        self.layout = -1
        self.layout_at = -1
        self.data_at = H5_UNDEF
        self.data_size = 0
        self.chunk = List[Int]()
        self.index = H5I_BTREE1
        self.page_bits = 0
        self.single_size = 0
        self.single_mask = 0
        self.chunk_flags = 0
        self.filter_ids = List[Int]()
        self.filter_value = List[Int]()
        self.filter_optional = List[Bool]()
        self.filters_at = -1
        self.fill_at = -1
        self.fill_size = 0
        self.attr_at = List[Int]()
        self.link_at = List[Int]()
        self.link_heap = H5_UNDEF
        self.link_names = H5_UNDEF
        self.attr_heap = H5_UNDEF
        self.attr_names = H5_UNDEF
        self.symtab_btree = H5_UNDEF
        self.symtab_heap = H5_UNDEF
        self.external_at = -1
        self.group = False

    def is_dataset(self) -> Bool:
        return self.layout >= 0 and self.type_index >= 0


def h5_object(mut f: H5File, addr: Int) raises -> H5Object:
    """The object header at absolute byte `addr` (module note)."""
    var o = H5Object(addr)
    f.need(addr, 16, "an object header")
    var starts = List[Int]()
    var ends = List[Int]()
    var v2 = f.signature(addr, "OHDR")
    var header = 8
    if v2:
        if f.u8(addr + 4) != 2:
            raise f.refuse("object header version " + String(f.u8(addr + 4)), "an object header", addr + 4)
        var flags = f.u8(addr + 5)
        var p = addr + 6
        if (flags & 0x20) != 0:
            p += 16
        if (flags & 0x10) != 0:
            p += 4
        var width = 1 << (flags & 3)
        f.need(p, width, "an object header")
        var size = f.le(p, width)
        p += width
        if size < 0:
            raise f.bad("an object header chunk above 2**63 bytes", addr)
        # audit-dist: chunk 0's checksum (the prefix and the messages; the sum follows them)
        f.verify_sum(addr, p - addr + size, "an object header")
        starts.append(p)
        ends.append(p + size)
        header = 6 if (flags & 0x04) != 0 else 4
    else:
        if f.u8(addr) != 1:
            raise f.refuse("object header version " + String(f.u8(addr)), "an object header", addr)
        var size = f.le(addr + 8, 4)
        starts.append(addr + 16)
        ends.append(addr + 16 + size)
    var block = 0
    while block < len(starts):  # driver-loop: over the header's blocks (chunk 0, then each continuation)
        var p = starts[block]
        var end = ends[block]
        f.need(p, end - p, "an object header block")
        while p + header <= end:  # driver-loop: over one block's messages
            var mtype = 0
            var size = 0
            var mflags = 0
            if v2:
                mtype = f.u8(p)
                size = f.le(p + 1, 2)
                mflags = f.u8(p + 3)
            else:
                # every block is read to its end (a NIL message fills a gap), whatever the header's message count
                mtype = f.le(p, 2)
                size = f.le(p + 2, 2)
                mflags = f.u8(p + 4)
            var body = p + header
            if body + size > end:
                raise f.bad("an object header message past its block", p)
            if mtype == 0x10:
                var at = f.address(body)
                var length = f.length(body + f.so)
                var first = at + 4 if v2 else at
                # audit-dist: a continuation naming a block already read (or chunk 0) is a cycle: the walk appended
                # blocks forever
                for b in range(len(starts)):  # small-loop(the header's blocks so far)
                    if starts[b] == first:
                        raise f.bad("an object header continuation that points back into the header", p)
                if v2:
                    if length < 8:
                        raise f.bad("an object header continuation block of " + String(length) + " bytes", p)
                    f.need(at, length, "an object header continuation block")
                    f.expect(at, "OCHK", "an object header continuation block")
                    # audit-dist: the continuation block's checksum (its last four bytes)
                    f.verify_sum(at, length - 4, "an object header continuation block")
                    starts.append(at + 4)
                    ends.append(at + length - 4)
                else:
                    f.need(at, length, "an object header continuation block")
                    starts.append(at)
                    ends.append(at + length)
            elif mtype != 0:
                _message(f, o, mtype, body, size, mflags)
            p = body + size
        block += 1
    if not o.group:
        # a group: a symbol table or link info message (set by _message), link messages, or no dataset message at all
        o.group = len(o.link_at) > 0 or (o.layout < 0 and o.type_index < 0 and o.space.kind < 0)
    return o^


def _message(mut f: H5File, mut o: H5Object, mtype: Int, body: Int, size: Int, mflags: Int) raises:
    """One message of an object header (module note, MESSAGES READ)."""
    var shared = (mflags & 2) != 0
    if mtype == 0x01:
        if shared:
            raise f.refuse("a shared dataspace message", "an object header", body)
        o.space = h5_parse_space(f, body, "a dataspace message")
    elif mtype == 0x03:
        if shared:
            raise f.refuse("a shared (committed) datatype", "an object header", body)
        o.type_index = h5_parse_type(f, body, "a dataset's datatype")[0]
    elif mtype == 0x05:
        if shared:
            raise f.refuse("a shared fill value message", "an object header", body)
        f.need(body, 4, "a fill value message")  # audit-dist: the fields below were read before any test
        var version = f.u8(body)
        if version == 1 or version == 2:
            var defined = f.u8(body + 3)
            if version == 1 or defined != 0:
                var n = f.u32(body + 4)
                o.fill_at = body + 8
                o.fill_size = n
        elif version == 3:
            var flags = f.u8(body + 1)
            if (flags & 0x20) != 0:
                o.fill_at = body + 6
                o.fill_size = f.u32(body + 2)
        else:
            raise f.refuse("fill value message version " + String(version), "an object header", body)
        if o.fill_at >= 0:
            f.need(o.fill_at, o.fill_size, "a fill value")  # audit-dist: the value is read where it lies
    elif mtype == 0x04:
        if o.fill_at < 0:
            o.fill_size = f.u32(body)
            o.fill_at = body + 4
            f.need(o.fill_at, o.fill_size, "a fill value")
    elif mtype == 0x06:
        o.link_at.append(body)
    elif mtype == 0x07:
        o.external_at = body
    elif mtype == 0x08:
        _layout(f, o, body)
    elif mtype == 0x0B:
        if shared:
            raise f.refuse("a shared filter pipeline message", "an object header", body)
        _pipeline(f, o, body)
    elif mtype == 0x0C:
        if shared:
            raise f.refuse("a shared attribute message", "an object header", body)
        o.attr_at.append(body)
    elif mtype == 0x11:
        o.symtab_btree = f.address(body)
        o.symtab_heap = f.address(body + f.so)
        o.group = True
    elif mtype == 0x02:
        o.group = True
        f.need(body, 2, "a link info message")
        if f.u8(body) != 0:
            raise f.refuse("link info message version " + String(f.u8(body)), "an object header", body)
        var flags = f.u8(body + 1)
        var p = body + 2 + (8 if (flags & 1) != 0 else 0)
        o.link_heap = f.address(p)
        o.link_names = f.address(p + f.so)
    elif mtype == 0x15:
        f.need(body, 2, "an attribute info message")
        if f.u8(body) != 0:
            raise f.refuse("attribute info message version " + String(f.u8(body)), "an object header", body)
        var flags = f.u8(body + 1)
        var p = body + 2 + (2 if (flags & 1) != 0 else 0)
        o.attr_heap = f.address(p)
        o.attr_names = f.address(p + f.so)


def _layout(f: H5File, mut o: H5Object, body: Int) raises:
    """The data layout message (versions 1-4)."""
    f.need(body, 3, "a data layout message")
    var version = f.u8(body)
    o.layout_at = body
    if version == 1 or version == 2:
        f.need(body, 8, "a data layout message")
        var rank = f.u8(body + 1)
        o.layout = f.u8(body + 2)
        var p = body + 8
        if o.layout != H5D_COMPACT:
            o.data_at = f.address(p)
            p += f.so
        f.need(p, 4 * rank, "a data layout message")
        var dims = List[Int]()
        for k in range(rank):  # small-loop(the layout's dimensions)
            dims.append(f.le(p + 4 * k, 4))
        p += 4 * rank
        if o.layout == H5D_CHUNKED:
            for k in range(rank - 1):  # small-loop(the chunk's axes: the last dimension is the element size)
                o.chunk.append(dims[k])
            o.index = H5I_BTREE1
        elif o.layout == H5D_COMPACT:
            o.data_size = f.u32(p)
            o.data_at = p + 4
        elif o.layout == H5D_CONTIGUOUS:
            o.data_size = -1  # the dataspace and the datatype size it
        else:
            raise f.refuse("data layout class " + String(o.layout), "a data layout message", body + 2)
        return
    if version != 3 and version != 4:
        raise f.refuse("data layout message version " + String(version), "a data layout message", body)
    o.layout = f.u8(body + 1)
    var p = body + 2
    if o.layout == H5D_COMPACT:
        o.data_size = f.u16(p)
        o.data_at = p + 2
    elif o.layout == H5D_CONTIGUOUS:
        o.data_at = f.address(p)
        o.data_size = f.length(p + f.so)
    elif o.layout == H5D_CHUNKED and version == 3:
        f.need(p, 1, "a data layout message")
        var rank = f.u8(p)
        o.data_at = f.address(p + 1)
        var q = p + 1 + f.so
        f.need(q, 4 * rank, "a data layout message")
        for k in range(rank - 1):  # small-loop(the chunk's axes)
            o.chunk.append(f.le(q + 4 * k, 4))
        o.index = H5I_BTREE1
    elif o.layout == H5D_CHUNKED:
        f.need(p, 3, "a data layout message")
        o.chunk_flags = f.u8(p)
        var rank = f.u8(p + 1)
        var w = f.u8(p + 2)
        p += 3
        if w < 1 or w > 8:  # audit-dist: a dimension word of more than 8 bytes shifted past the Int
            raise f.bad("a chunk dimension of " + String(w) + "-byte words", p - 1)
        f.need(p, w * rank + 1, "a data layout message")
        for k in range(rank - 1):  # small-loop(the chunk's axes; the last dimension is the element size)
            o.chunk.append(f.le(p + w * k, w))
        p += w * rank
        o.index = f.u8(p)
        p += 1
        if o.index == H5I_SINGLE:
            if (o.chunk_flags & 2) != 0:
                o.single_size = f.length(p)
                o.single_mask = f.u32(p + f.sl)
                p += f.sl + 4
        elif o.index == H5I_IMPLICIT:
            pass
        elif o.index == H5I_FIXED_ARRAY:
            f.need(p, 1, "a data layout message")
            o.page_bits = f.u8(p)
            p += 1
        elif o.index == H5I_EXT_ARRAY:
            p += 5
        elif o.index == H5I_BTREE2:
            p += 6
        else:
            raise f.refuse("chunk index type " + String(o.index), "a data layout message", p - 1)
        o.data_at = f.address(p)
    elif o.layout == 3:
        raise f.refuse("a virtual dataset layout", "a data layout message", body + 1)
    else:
        raise f.refuse("data layout class " + String(o.layout), "a data layout message", body + 1)


def _pipeline(f: H5File, mut o: H5Object, body: Int) raises:
    """The filter pipeline message (versions 1 and 2): each filter's id, its optional flag and its first client
    value (the shuffle filter's element size)."""
    f.need(body, 2, "a filter pipeline message")
    var version = f.u8(body)
    var n = f.u8(body + 1)
    o.filters_at = body
    var p = body + (8 if version == 1 else 2)
    if version != 1 and version != 2:
        raise f.refuse("filter pipeline message version " + String(version), "a filter pipeline message", body)
    if n > H5Z_MAX_FILTERS:  # (a chunk's filter mask has a bit for each)
        raise f.bad("a pipeline of " + String(n) + " filters (at most " + String(H5Z_MAX_FILTERS) + ")", body)
    for _ in range(n):  # small-loop(the pipeline's filters)
        f.need(p, 2, "a filter")
        var fid = f.le(p, 2)
        p += 2
        var name_len = 0
        if version == 1 or fid >= 256:
            name_len = f.u16(p)
            p += 2
        f.need(p, 4, "a filter")
        var flags = f.le(p, 2)
        var values = f.le(p + 2, 2)
        p += 4
        p += h5_pad8(name_len) if version == 1 else name_len
        f.need(p, 4 * values, "a filter's client data")
        o.filter_ids.append(fid)
        o.filter_optional.append((flags & 1) != 0)
        o.filter_value.append(f.le(p, 4) if values > 0 else 0)
        p += 4 * values
        if version == 1 and values % 2 == 1:
            p += 4


def h5_filter_name(fid: Int) -> String:
    """A filter's registered name (the HDF Group's filter registry), for a refusal."""
    if fid == 1:
        return "deflate"
    if fid == 2:
        return "shuffle"
    if fid == H5Z_FLETCHER32:
        return "fletcher32"
    # szip: by design. HDF5 reads and writes it through a library of its own that a build may leave out; h5py/_hl/filters.py:
    # "SZIP is a non-mainstream compression format used in space science on integer and float datasets. SZIP is subject to
    # license requirements, which means the encoder is not guaranteed to be always available."
    if fid == 4:
        return "szip"
    if fid == 5:
        return "nbit"
    if fid == 6:
        return "scaleoffset"
    if fid == 307:
        return "bzip2"
    if fid == H5Z_LZF:
        return "lzf"
    if fid == 32001:
        return "blosc"
    if fid == 32004:
        return "lz4"
    if fid == 32008:
        return "bitshuffle"
    if fid == 32015:
        return "zstd"
    return "filter " + String(fid)


# ---- links and groups


struct H5Link(Copyable, Movable):
    """A group member: its name, its object header (absolute; H5_UNDEF for a soft or external link), its link type (0 hard,
    1 soft, 64 external), the path a soft or external link names, the file an external one names, and the object header of
    the group the link is in (a soft link's path starts there)."""
    var name: String
    var addr: Int
    var kind: Int
    var target: String
    var file: String
    var group: Int

    def __init__(out self, var name: String, addr: Int, kind: Int, group: Int):
        self.name = name^
        self.addr = addr
        self.kind = kind
        self.target = String("")
        self.file = String("")
        self.group = group


def _link(f: H5File, at: Int, group: Int) raises -> H5Link:
    """The link message's body at byte `at` of the group at `group`."""
    f.need(at, 2, "a link message")
    if f.u8(at) != 1:
        raise f.refuse("link message version " + String(f.u8(at)), "a link message", at)
    var flags = f.u8(at + 1)
    var p = at + 2
    var kind = 0
    if (flags & 8) != 0:
        f.need(p, 1, "a link message")  # audit-dist: the link type byte was read before any test
        kind = f.u8(p)
        p += 1
    if (flags & 4) != 0:
        p += 8
    if (flags & 16) != 0:
        p += 1
    var width = 1 << (flags & 3)
    f.need(p, width, "a link message")
    var n = f.le(p, width)
    p += width
    var name = f.text(p, n)
    p += n
    if kind == 0:
        return H5Link(name^, f.address(p), 0, group)
    var link = H5Link(name^, H5_UNDEF, kind, group)
    if kind == 1:  # its path, counted
        link.target = f.text(p + 2, f.u16(p))
    elif kind == 64:  # a byte of version and flags, the file's name and the object's path, each ended by a NUL
        f.need(p, 2 + f.u16(p), "an external link")
        link.file = f.cstring(p + 3, "an external link's file")
        link.target = f.cstring(p + 4 + link.file.byte_length(), "an external link's path")
    return link^


def h5_links(f: H5File, o: H5Object) raises -> List[H5Link]:
    """The members of the group `o` in name order (module note, GROUPS)."""
    var out = List[H5Link]()
    if o.symtab_btree != H5_UNDEF:
        var heap = h5_local_heap_data(f, o.symtab_heap)
        # audit-dist: each child must stand one level below its parent and no node may be met twice (a node pointing
        # back up looped forever; children shared between parents multiplied the walk)
        var seen = Dict[Int, Bool]()
        var stack: List[Int] = [o.symtab_btree]
        var levels: List[Int] = [-1]  # the level the node must have (-1: the root, any)
        while len(stack) > 0:  # driver-loop: over the group B-tree's nodes
            var node = stack.pop()
            var want = levels.pop()
            if node in seen:
                raise f.bad("a group B-tree node reached twice (a cycle)", node)
            seen[node] = True
            f.need(node, 8 + 2 * f.so, "a group B-tree node")
            f.expect(node, "TREE", "a group B-tree node")
            if f.u8(node + 4) != 0:
                raise f.bad("a group B-tree node of another tree type", node)
            var level = f.u8(node + 5)
            if want >= 0 and level != want:
                raise f.bad("a group B-tree node at level " + String(level) + " under a node of level "
                    + String(want + 1), node)
            var used = f.le(node + 6, 2)
            var entries = node + 8 + 2 * f.so
            f.need(entries, used * (f.sl + f.so) + f.sl, "a group B-tree node's entries")
            for i in range(used):  # small-loop(one node's children)
                var child = f.address(entries + i * (f.sl + f.so) + f.sl)
                if level > 0:
                    stack.append(child)
                    levels.append(level - 1)
                    continue
                if child in seen:
                    raise f.bad("a symbol table node reached twice (a cycle)", child)
                seen[child] = True
                f.need(child, 8, "a symbol table node")
                f.expect(child, "SNOD", "a symbol table node")
                var count = f.le(child + 6, 2)
                var entry_size = 2 * f.so + 24
                f.need(child + 8, count * entry_size, "a symbol table node's entries")
                for k in range(count):  # small-loop(one symbol node's entries)
                    var e = child + 8 + k * entry_size
                    var name = f.cstring(heap + f.le(e, f.so), "a link name")
                    out.append(H5Link(name^, f.address(e + f.so), 0, o.addr))
                    if f.le(e + 2 * f.so, 4) == 2:  # a soft link: its path's place in the heap, in the entry's scratch pad
                        ref soft = out[len(out) - 1]
                        soft.kind = 1
                        soft.addr = H5_UNDEF
                        soft.target = f.cstring(heap + f.le(e + 2 * f.so + 8, 4), "a soft link's path")
    for k in range(len(o.link_at)):  # small-loop(a compact group's link messages)
        out.append(_link(f, o.link_at[k], o.addr))
    if o.link_heap != H5_UNDEF and o.link_names != H5_UNDEF:
        var heap = H5FHeap(f, o.link_heap)
        var records = h5_btree2_records(f, o.link_names)
        var btype = f.u8(o.link_names + 5)
        if btype != 5 and btype != 6:  # audit-dist: another tree's records were read as links
            raise f.bad("a link index B-tree of type " + String(btype) + " (5 or 6)", o.link_names)
        var id_at = 4 if btype == 5 else 8  # type 5: hash then heap ID; type 6: creation order then heap ID
        for k in range(len(records)):  # driver-loop: over the dense links
            var place = heap.object(f, records[k] + id_at)
            out.append(_link(f, place[0], o.addr))
    return _sorted(out^)


def _sorted(var links: List[H5Link]) -> List[H5Link]:
    """`links` in name order (byte order of the UTF-8 names: h5py's default iteration over the name index)."""
    var n = len(links)
    if n < 2:
        return links^
    var names = List[String](capacity=n)
    var order = List[Int](capacity=n)
    for k in range(n):  # small-loop(the group's members)
        names.append(links[k].name.copy())
        order.append(k)
    var names_at = Int(names.unsafe_ptr())

    def less(a: Int, b: Int) {imm names_at} -> Bool:
        ref na = _STRP(unsafe_from_address=names_at)[unsafe_offset=a]
        ref nb = _STRP(unsafe_from_address=names_at)[unsafe_offset=b]
        return na < nb or (na == nb and a < b)

    var span = Span(unsafe_ptr=order.unsafe_ptr(), length=n)
    sort(span, less)
    _ = names.unsafe_ptr()
    var out = List[H5Link](capacity=n)
    for k in range(n):  # small-loop(the group's members)
        out.append(links[order[k]].copy())
    return out^


def h5_root(mut f: H5File) raises -> H5Object:
    """The root group's object header; a version 0 / 1 superblock's cached symbol table when its header has none."""
    var o = h5_object(f, f.root)
    if o.symtab_btree == H5_UNDEF and f.root_btree != H5_UNDEF and o.link_heap == H5_UNDEF and len(o.link_at) == 0:
        o.symtab_btree = f.root_btree
        o.symtab_heap = f.root_heap
        o.group = True
    return o^


def h5_link_index(links: List[H5Link], name: String) -> Int:
    """The place of the member `name` in a group's links, -1 where it has none."""
    for k in range(len(links)):  # small-loop(the group's members)
        if links[k].name == name:
            return k
    return -1


def _push_parts(path: String, mut parts: List[String]):
    """The names of `path` on the stack `parts`, its first on top ("" and "." name the group itself)."""
    var names = path.split("/")
    for k in range(len(names) - 1, -1, -1):  # small-loop(the path's names)
        var name = String(names[k])
        if name.byte_length() > 0 and name != ".":
            parts.append(name^)


def h5_parts(path: String) -> List[String]:
    """The names of `path` as `h5_find` takes them."""
    var parts = List[String]()
    _push_parts(path, parts)
    return parts^


def _external_file(f: H5File, name: String) raises -> String:
    """The path of the file an external link of `f` names: beside `f`, or in a directory below the one `f` is in. h5py opens
    whatever path the link holds (an absolute one, one with '..', one from the working directory); here a data file does
    not choose which file of the machine is opened, so those are refused. One file has one path: '.' and empty names are
    dropped."""
    var parts = name.split("/")
    var inside = not name.startswith("/")
    var below = String("")
    for k in range(len(parts)):  # small-loop(the path's names)
        var part = String(parts[k])
        if part == "..":
            inside = False
        if part.byte_length() == 0 or part == ".":
            continue
        if below.byte_length() > 0:
            below += "/"
        below += part
    if not inside or below.byte_length() == 0:
        raise Error("ValueError: " + f.path + ": an external link names '" + name + "', a file outside the directory of the "
            + "file that holds it, which is not opened; put the file beside it and link to its name")
    var slash = f.path.rfind("/")
    if slash < 0:
        return below^
    return String(f.path[byte=0:slash + 1]) + below


def h5_find(mut f: H5File, start: Int, var parts: List[String], mut other: Optional[H5File], met: Int = 0) raises -> Int:
    """The object header reached from the group at `start` by the names of the stack `parts`, following links as HDF5
    does; H5_UNDEF where a name is of no member. Where an external link leads to another file, that file is `other` and
    the object is there. At most H5_MAX_LINKS soft and external links are followed (`met`: those before), so a circle of
    them ends."""
    var at = start
    var follows = met
    while len(parts) > 0:  # small-loop(the path's names and those of the links on it)
        var o = H5Object(at)
        if at == f.root:
            o = h5_root(f)
        else:
            o = h5_object(f, at)
        if not o.group:
            return H5_UNDEF
        var name = parts.pop()
        var links = h5_links(f, o)
        var k = h5_link_index(links, name)
        if k < 0:
            return H5_UNDEF
        if links[k].kind == 0:
            at = links[k].addr
            continue
        follows += 1
        if follows > H5_MAX_LINKS:
            raise Error("KeyError: " + f.path + ": unable to open object (too many links: '" + name + "' is on a path of more "
                + "than " + String(H5_MAX_LINKS) + " soft and external links)")
        if links[k].kind == 1:
            if links[k].target.startswith("/"):
                at = f.root
            _push_parts(links[k].target, parts)
            continue
        if links[k].kind != 64:
            raise f.refuse("a link of the user-defined type " + String(links[k].kind) + " ('" + name + "')", "a group", at)
        var path = _external_file(f, links[k].file)
        if not isfile(path):
            raise Error("KeyError: " + f.path + ": unable to open the external file '" + links[k].file + "' that the link '"
                + name + "' names")
        var file = h5_open(path)
        _push_parts(links[k].target, parts)
        var found = h5_find(file, file.root, parts^, other, follows)
        if not other:
            other = file^
        return found
    return at


def h5_path(mut f: H5File, path: String) raises -> Int:
    """The object header of the object at `path` ('/' or '' the root; 'a/b/c' from the root), H5_UNDEF when the
    file has none there; an object an external link names in another file is refused."""
    var other: Optional[H5File] = None
    var found = h5_find(f, f.root, h5_parts(path), other)
    if other:
        raise f.refuse("an external link on the path '" + path + "'", "a group", f.root)
    return found


# ---- attributes


struct H5Attr(Copyable, Movable):
    """An attribute: its name, datatype (arena index; -1 when its datatype is refused, `refusal` then holding the
    refusal its value's read raises: an object's other attributes stay readable), dataspace and the absolute offset
    of its value's bytes."""
    var name: String
    var type_index: Int
    var space: H5Space
    var data_at: Int
    var refusal: String

    def __init__(out self, var name: String, type_index: Int, var space: H5Space, data_at: Int):
        self.name = name^
        self.type_index = type_index
        self.space = space^
        self.data_at = data_at
        self.refusal = String("")


def _attribute(mut f: H5File, at: Int) raises -> H5Attr:
    """An attribute message's body at byte `at` (versions 1-3)."""
    f.need(at, 8, "an attribute message")
    var version = f.u8(at)
    var flags = f.u8(at + 1)
    var name_len = f.le(at + 2, 2)
    var type_len = f.le(at + 4, 2)
    var space_len = f.le(at + 6, 2)
    var p = at + 8
    if version == 3:
        p += 1
    elif version != 1 and version != 2:
        raise f.refuse("attribute message version " + String(version), "an attribute message", at)
    if (flags & 3) != 0:
        raise f.refuse("an attribute with a shared datatype or dataspace", "an attribute message", at + 1)
    var name = f.cstring(p, "an attribute name")
    p += h5_pad8(name_len) if version == 1 else name_len
    var t = -1
    var refusal = String("")
    try:
        t = h5_parse_type(f, p, "attribute '" + name + "'")[0]
    except error:
        refusal = String(error)
    p += h5_pad8(type_len) if version == 1 else type_len
    var space = h5_parse_space(f, p, "attribute '" + name + "'")
    p += h5_pad8(space_len) if version == 1 else space_len
    var a = H5Attr(name^, t, space^, p)
    a.refusal = refusal^
    return a^


def h5_attributes(mut f: H5File, o: H5Object) raises -> List[H5Attr]:
    """Every attribute of `o`: its compact attribute messages, then its dense ones (module note, ATTRIBUTES)."""
    var out = List[H5Attr]()
    for k in range(len(o.attr_at)):  # small-loop(the object's attribute messages)
        out.append(_attribute(f, o.attr_at[k]))
    if o.attr_heap != H5_UNDEF and o.attr_names != H5_UNDEF:
        var heap = H5FHeap(f, o.attr_heap)
        var records = h5_btree2_records(f, o.attr_names)
        var btype = f.u8(o.attr_names + 5)
        if btype != 8 and btype != 9:  # audit-dist: another tree's records were read as attributes
            raise f.bad("an attribute index B-tree of type " + String(btype) + " (8 or 9)", o.attr_names)
        for k in range(len(records)):  # driver-loop: over the dense attributes
            # type 8 (name index) and type 9 (creation order) both lead with the 8-byte heap ID
            var place = heap.object(f, records[k])
            out.append(_attribute(f, place[0]))
    return out^


def h5_attribute(mut f: H5File, o: H5Object, name: String) raises -> Int:
    """The index in h5_attributes(o) of the attribute `name`, -1 when `o` has none (callers list once and look up by
    this index; see h5_find_attr)."""
    var attrs = h5_attributes(f, o)
    return h5_find_attr(attrs, name)


def h5_find_attr(attrs: List[H5Attr], name: String) -> Int:
    for k in range(len(attrs)):  # small-loop(one object's attributes)
        if attrs[k].name == name:
            return k
    return -1
