# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NETCDF CLASSIC, READ (lane hdf5, 2026-12-07; brief item 2: MINC1 is NetCDF classic): the classic format's header
as the NetCDF specification (Unidata, "The NetCDF Classic Format Specification") lays it out, all words big-endian:

  magic 'C' 'D' 'F' version (1: 32-bit offsets; 2: 64-bit offsets), numrecs,
  dim_list   (NC_DIMENSION 0x0A, count, each: name, length; length 0 the record dimension) or ABSENT (0, 0),
  gatt_list  (NC_ATTRIBUTE 0x0C, count, each attribute) or ABSENT,
  var_list   (NC_VARIABLE 0x0B, count, each: name, dimension ids, its attributes, nc_type, vsize, begin) or ABSENT;
  a name is its byte count then its bytes padded to 4; an attribute is name, nc_type, count, values padded to 4;
  nc_type 1 BYTE, 2 CHAR, 3 SHORT, 4 INT, 5 FLOAT, 6 DOUBLE; a non-record variable's values lie at `begin`,
  C order, big-endian.
REFUSED BY NAME: the 64-bit data format (CDF5, version 5), record (unlimited-dimension) variables when their values
are read. A character attribute's value loses its trailing NULs (scipy.io.netcdf's rule, which nibabel reads with).

CARE: the file's bytes are read once by the caller; the header is parsed once; values are read in place. No state."""
from std.memory import bitcast
from core.member_schema_text import schema_repr_text

comptime NC_BYTE = 1
comptime NC_CHAR = 2
comptime NC_SHORT = 3
comptime NC_INT = 4
comptime NC_FLOAT = 5
comptime NC_DOUBLE = 6


def nc_type_size(t: Int) -> Int:
    if t == NC_BYTE or t == NC_CHAR:
        return 1
    if t == NC_SHORT:
        return 2
    if t == NC_INT or t == NC_FLOAT:
        return 4
    if t == NC_DOUBLE:
        return 8
    return 0


struct NcAttr(Copyable, Movable):
    var name: String
    var nc_type: Int
    var count: Int
    var at: Int

    def __init__(out self, var name: String, nc_type: Int, count: Int, at: Int):
        self.name = name^
        self.nc_type = nc_type
        self.count = count
        self.at = at


struct NcVar(Copyable, Movable):
    var name: String
    var dimids: List[Int]
    var attrs: List[NcAttr]
    var nc_type: Int
    var begin: Int

    def __init__(out self, var name: String):
        self.name = name^
        self.dimids = List[Int]()
        self.attrs = List[NcAttr]()
        self.nc_type = 0
        self.begin = 0


struct NcFile(Movable):
    """A NetCDF classic file's bytes and header (module note)."""
    var path: String
    var data: List[UInt8]
    var version: Int
    var dim_names: List[String]
    var dim_lens: List[Int]
    var attrs: List[NcAttr]
    var vars: List[NcVar]

    def __init__(out self, var path: String, var data: List[UInt8]):
        self.path = path^
        self.data = data^
        self.version = 1
        self.dim_names = List[String]()
        self.dim_lens = List[Int]()
        self.attrs = List[NcAttr]()
        self.vars = List[NcVar]()

    def need(self, at: Int, count: Int) raises:
        # audit-dist: `count > len - at` (a 64-bit begin word near 2**63 wrapped `at + count`)
        if at < 0 or count < 0 or at > len(self.data) or count > len(self.data) - at:
            raise Error("ValueError: " + schema_repr_text(self.path) + " is not a readable NetCDF file: its header "
                + "runs past the end of the file at byte " + String(at))

    def be(self, at: Int, count: Int) raises -> Int:
        """An unsigned big-endian word of `count` bytes."""
        self.need(at, count)
        var v = 0
        for k in range(count):  # small-loop(one word's bytes)
            v = (v << 8) | Int(self.data[at + k])
        return v

    def name(self, at: Int) raises -> Tuple[String, Int]:
        """A name at `at`: (the text, the byte after its padding)."""
        var n = self.be(at, 4)
        self.need(at + 4, n)
        var text = String("")
        if n > 0:
            var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
                unsafe_from_address=Int(self.data.unsafe_ptr()) + at + 4), length=n)
            text = String(from_utf8=bytes)
        return (text^, at + 4 + (n + 3) // 4 * 4)

    def var_index(self, name: String) -> Int:
        for k in range(len(self.vars)):  # small-loop(the file's variables)
            if self.vars[k].name == name:
                return k
        return -1

    def dims_of(self, v: NcVar) -> List[Int]:
        var out = List[Int]()
        for k in range(len(v.dimids)):  # small-loop(the variable's dimensions)
            out.append(self.dim_lens[v.dimids[k]])
        return out^

    def dim_names_of(self, v: NcVar) -> List[String]:
        var out = List[String]()
        for k in range(len(v.dimids)):  # small-loop(the variable's dimensions)
            out.append(self.dim_names[v.dimids[k]].copy())
        return out^

    def attr_text(self, a: NcAttr) raises -> String:
        """A character attribute's value without its trailing NULs (scipy's rule)."""
        var n = a.count
        self.need(a.at, n)
        while n > 0 and self.data[a.at + n - 1] == 0:  # small-loop(the trailing NULs)
            n -= 1
        if n == 0:
            return String("")
        var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
            unsafe_from_address=Int(self.data.unsafe_ptr()) + a.at), length=n)
        return String(from_utf8=bytes)

    def attr_numbers(self, a: NcAttr) raises -> List[Float64]:
        var size = nc_type_size(a.nc_type)
        self.need(a.at, a.count * size)
        var out = List[Float64]()
        for k in range(a.count):  # small-loop(an attribute's values)
            out.append(self.number(a.nc_type, a.at + k * size))
        return out^

    def number(self, t: Int, at: Int) raises -> Float64:
        """One big-endian value of nc_type `t` (BYTE signed, as NetCDF defines it)."""
        var size = nc_type_size(t)
        var u = self.be(at, size)
        if t == NC_FLOAT:
            return Float64(bitcast[DType.float32](UInt32(u)))
        if t == NC_DOUBLE:
            return bitcast[DType.float64](UInt64(u))
        if (u >> (8 * size - 1)) & 1 == 1 and t != NC_CHAR:
            return Float64(u - (1 << (8 * size)))
        return Float64(u)


def nc_attr_index(attrs: List[NcAttr], name: String) -> Int:
    for k in range(len(attrs)):  # small-loop(one variable's attributes)
        if attrs[k].name == name:
            return k
    return -1


def _attr_list(f: NcFile, at: Int) raises -> Tuple[List[NcAttr], Int]:
    var tag = f.be(at, 4)
    var n = f.be(at + 4, 4)
    var p = at + 8
    var out = List[NcAttr]()
    if tag == 0 and n == 0:
        return (out^, p)
    if tag != 0x0C:
        raise Error("ValueError: " + schema_repr_text(f.path) + " is not a readable NetCDF file: an attribute list "
            + "without its tag at byte " + String(at))
    for _ in range(n):  # small-loop(a list's attributes)
        var named = f.name(p)
        p = named[1]
        var t = f.be(p, 4)
        var count = f.be(p + 4, 4)
        p += 8
        var size = nc_type_size(t)
        if size == 0:
            raise Error("ValueError: " + schema_repr_text(f.path) + ": NetCDF type " + String(t) + " at byte "
                + String(p - 8))
        f.need(p, count * size)
        out.append(NcAttr(named[0].copy(), t, count, p))
        p += (count * size + 3) // 4 * 4
    return (out^, p)


def nc_from_bytes(path: String, var data: List[UInt8]) raises -> NcFile:
    """A NetCDF classic file's header parsed (module note)."""
    var f = NcFile(path.copy(), data^)
    f.need(0, 8)
    if not (f.data[0] == 67 and f.data[1] == 68 and f.data[2] == 70):
        raise Error("TypeError: Error: " + path + " is not a valid NetCDF 3 file")
    f.version = Int(f.data[3])
    if f.version == 5:
        raise Error("NotImplementedError: " + schema_repr_text(path) + ": the NetCDF 64-bit data format (CDF5) "
            + "(header, byte 3) is not read by Mojolearn's NetCDF reader")
    if f.version != 1 and f.version != 2:
        raise Error("TypeError: Error: " + path + " is not a valid NetCDF 3 file")
    var p = 8
    var tag = f.be(p, 4)
    var n = f.be(p + 4, 4)
    p += 8
    if not (tag == 0 and n == 0):
        if tag != 0x0A:
            raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: a dimension list "
                + "without its tag")
        for _ in range(n):  # small-loop(the file's dimensions)
            var named = f.name(p)
            p = named[1]
            f.dim_names.append(named[0].copy())
            f.dim_lens.append(f.be(p, 4))
            p += 4
    var gatts = _attr_list(f, p)
    f.attrs = gatts[0].copy()
    p = gatts[1]
    tag = f.be(p, 4)
    n = f.be(p + 4, 4)
    p += 8
    if not (tag == 0 and n == 0):
        if tag != 0x0B:
            raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: a variable list "
                + "without its tag")
        var offset = 4 if f.version == 1 else 8
        for _ in range(n):  # small-loop(the file's variables)
            var named = f.name(p)
            p = named[1]
            var v = NcVar(named[0].copy())
            var rank = f.be(p, 4)
            p += 4
            for _d in range(rank):  # small-loop(the variable's dimensions)
                var id = f.be(p, 4)
                if id >= len(f.dim_names):
                    raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: variable '"
                        + v.name + "' names dimension " + String(id))
                v.dimids.append(id)
                p += 4
            var atts = _attr_list(f, p)
            v.attrs = atts[0].copy()
            p = atts[1]
            v.nc_type = f.be(p, 4)
            p += 8  # nc_type, vsize
            v.begin = f.be(p, offset)
            p += offset
            f.vars.append(v^)
    return f^


def nc_values_at(f: NcFile, v: NcVar) raises -> Int:
    """The byte where a non-record variable's values begin (its bytes checked); a record variable refused by name."""
    var size = nc_type_size(v.nc_type)
    if size == 0:  # audit-dist: an unknown type sized its values 0 bytes and passed the test below
        raise Error("ValueError: " + schema_repr_text(f.path) + ": NetCDF type " + String(v.nc_type) + " of variable '"
            + v.name + "'")
    var count = 1
    for k in range(len(v.dimids)):  # small-loop(the variable's dimensions)
        var n = f.dim_lens[v.dimids[k]]
        if n == 0:
            raise Error("NotImplementedError: " + schema_repr_text(f.path) + ": a NetCDF record variable ('" + v.name
                + "', on the unlimited dimension '" + f.dim_names[v.dimids[k]] + "') is not read by Mojolearn's "
                + "NetCDF reader")
        # audit-dist: the product checked (32-bit lengths multiplied past 2**63 wrapped to a size the test passed)
        if count > (1 << 58) // n:  # (times at most 8 bytes a value stays under 2**62)
            raise Error("ValueError: " + schema_repr_text(f.path) + " is not a readable NetCDF file: variable '"
                + v.name + "' holds more values than a file can")
        count *= n
    f.need(v.begin, count * size)
    return v.begin
