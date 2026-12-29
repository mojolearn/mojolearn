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
RECORD VARIABLES (the first dimension the record dimension, of `numrecs` positions): record r of a variable lies at
`begin` + r * (the record size), the record size the sum of every record variable's bytes a record, each padded to 4;
a file with ONE record variable holds its records with no padding. `nc_values` gathers them into one C-order run.
THE 64-BIT DATA FORMAT (version 5, CDF5; "NetCDF 64-bit Data Format Specification"): the same header whose counts, lengths,
  dimension ids and vsizes are 8 bytes and not 4 (`NcFile.wide`; its tags and types stay 4, its offsets are 8 as version
  2's), and five types more: 7 UBYTE, 8 USHORT, 9 UINT, 10 INT64, 11 UINT64.
REFUSED BY NAME: a record count left open by a writer still streaming. A character attribute's value loses its trailing NULs
(scipy.io.netcdf's rule, which nibabel reads with).

CARE: the file's bytes are read once by the caller; the header is parsed once; values are read in place. No state."""
from std.memory import bitcast
from core.member_schema_text import schema_repr_text

comptime NC_BYTE = 1
comptime NC_CHAR = 2
comptime NC_SHORT = 3
comptime NC_INT = 4
comptime NC_FLOAT = 5
comptime NC_DOUBLE = 6
comptime NC_UBYTE = 7
comptime NC_USHORT = 8
comptime NC_UINT = 9
comptime NC_INT64 = 10
comptime NC_UINT64 = 11


def nc_type_size(t: Int) -> Int:
    if t == NC_BYTE or t == NC_CHAR or t == NC_UBYTE:
        return 1
    if t == NC_SHORT or t == NC_USHORT:
        return 2
    if t == NC_INT or t == NC_FLOAT or t == NC_UINT:
        return 4
    if t == NC_DOUBLE or t == NC_INT64 or t == NC_UINT64:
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
    var wide: Int  # the bytes of a count, a length or a dimension id: 8 in version 5, else 4
    var dim_names: List[String]
    var dim_lens: List[Int]  # (the record dimension's is the file's record count)
    var record_dim: Int  # the record dimension's index, -1 for none
    var record_size: Int  # bytes from one record to the next (module note), 0 without record variables
    var attrs: List[NcAttr]
    var vars: List[NcVar]

    def __init__(out self, var path: String, var data: List[UInt8]):
        self.path = path^
        self.data = data^
        self.version = 1
        self.wide = 4
        self.dim_names = List[String]()
        self.dim_lens = List[Int]()
        self.record_dim = -1
        self.record_size = 0
        self.attrs = List[NcAttr]()
        self.vars = List[NcVar]()

    def need(self, at: Int, count: Int) raises:
        # audit-dist: `count > len - at` (a 64-bit begin word near 2**63 wrapped `at + count`)
        if at < 0 or count < 0 or at > len(self.data) or count > len(self.data) - at:
            raise Error("ValueError: " + schema_repr_text(self.path) + " is not a readable NetCDF file: it ends "
                + "before the " + String(count) + " bytes it states at byte " + String(at))

    def be(self, at: Int, count: Int) raises -> Int:
        """An unsigned big-endian word of `count` bytes."""
        self.need(at, count)
        var v = 0
        for k in range(count):  # small-loop(one word's bytes)
            v = (v << 8) | Int(self.data[at + k])
        return v

    def length(self, at: Int) raises -> Int:
        """A length word (`wide` bytes)."""
        var n = self.be(at, self.wide)
        if n < 0:
            raise Error("ValueError: " + schema_repr_text(self.path) + " is not a readable NetCDF file: a length of 2**63 or "
                + "more at byte " + String(at))
        return n

    def entries(self, at: Int) raises -> Int:
        """The count of what the header lists behind byte `at`, each at least a byte: more than the file has is refused
        before a size is made of it."""
        var n = self.length(at)
        if n > len(self.data):
            raise Error("ValueError: " + schema_repr_text(self.path) + " is not a readable NetCDF file: it ends before the "
                + String(n) + " entries it states at byte " + String(at))
        return n

    def name(self, at: Int) raises -> Tuple[String, Int]:
        """A name at `at`: (the text, the byte after its padding)."""
        var n = self.entries(at)
        var start = at + self.wide
        self.need(start, n)
        var text = String("")
        if n > 0:
            text = String(from_utf8=Span(self.data)[start : start + n])
        return (text^, start + (n + 3) // 4 * 4)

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
        if t == NC_UINT64:
            return Float64(UInt64(u))
        if size < 8 and (u >> (8 * size - 1)) & 1 == 1 and t < NC_UBYTE and t != NC_CHAR:
            return Float64(u - (1 << (8 * size)))
        return Float64(u)


def nc_attr_index(attrs: List[NcAttr], name: String) -> Int:
    for k in range(len(attrs)):  # small-loop(one variable's attributes)
        if attrs[k].name == name:
            return k
    return -1


def _attr_list(f: NcFile, at: Int) raises -> Tuple[List[NcAttr], Int]:
    var tag = f.be(at, 4)
    var n = f.entries(at + 4)
    var p = at + 4 + f.wide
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
        var count = f.entries(p + 4)
        var size = nc_type_size(t)
        if size == 0 or (t > NC_DOUBLE and f.version != 5):
            raise Error("ValueError: " + schema_repr_text(f.path) + ": NetCDF type " + String(t) + " at byte " + String(p))
        p += 4 + f.wide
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
    if f.version != 1 and f.version != 2 and f.version != 5:
        raise Error("TypeError: Error: " + path + " is not a valid NetCDF 3 file")
    if f.version == 5:
        f.wide = 8
    var p = 4 + f.wide
    var tag = f.be(p, 4)
    var n = f.entries(p + 4)
    p += 4 + f.wide
    if not (tag == 0 and n == 0):
        if tag != 0x0A:
            raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: a dimension list "
                + "without its tag")
        for _ in range(n):  # small-loop(the file's dimensions)
            var named = f.name(p)
            p = named[1]
            f.dim_names.append(named[0].copy())
            var length = f.length(p)
            if length == 0:  # the record dimension: at most one a file
                if f.record_dim >= 0:
                    raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: it has two "
                        + "record dimensions, '" + f.dim_names[f.record_dim] + "' and '" + named[0] + "'")
                f.record_dim = len(f.dim_lens)
                length = f.be(4, f.wide)
                if length == (0xFFFFFFFF if f.wide == 4 else -1):
                    raise Error("ValueError: " + schema_repr_text(path) + " does not state how many records it holds: "
                        + "it was left open by the program that wrote it")
                length = f.length(4)
            f.dim_lens.append(length)
            p += f.wide
    var gatts = _attr_list(f, p)
    f.attrs = gatts[0].copy()
    p = gatts[1]
    tag = f.be(p, 4)
    n = f.entries(p + 4)
    p += 4 + f.wide
    if not (tag == 0 and n == 0):
        if tag != 0x0B:
            raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: a variable list "
                + "without its tag")
        var offset = 4 if f.version == 1 else 8
        for _ in range(n):  # small-loop(the file's variables)
            var named = f.name(p)
            p = named[1]
            var v = NcVar(named[0].copy())
            var rank = f.entries(p)
            p += f.wide
            for _d in range(rank):  # small-loop(the variable's dimensions)
                var id = f.length(p)
                if id >= len(f.dim_names):
                    raise Error("ValueError: " + schema_repr_text(path) + " is not a readable NetCDF file: variable '"
                        + v.name + "' names dimension " + String(id))
                v.dimids.append(id)
                p += f.wide
            var atts = _attr_list(f, p)
            v.attrs = atts[0].copy()
            p = atts[1]
            v.nc_type = f.be(p, 4)
            if v.nc_type > NC_DOUBLE and f.version != 5:
                v.nc_type = 0  # (no type of versions 1 and 2: refused where its values are asked for)
            p += 4 + f.wide  # nc_type, vsize
            v.begin = f.be(p, offset)
            p += offset
            f.vars.append(v^)
        _record_layout(f)
    return f^


def _is_record(f: NcFile, v: NcVar) -> Bool:
    return f.record_dim >= 0 and len(v.dimids) > 0 and v.dimids[0] == f.record_dim


def _run_values(f: NcFile, v: NcVar, first: Int) raises -> Int:
    """The product of the lengths of `v`'s dimensions from its `first` on, held under 2**58."""
    var count = 1
    for k in range(first, len(v.dimids)):  # small-loop(the variable's dimensions)
        var n = f.dim_lens[v.dimids[k]]
        if n == 0:
            return 0
        # audit-dist: the product checked (32-bit lengths multiplied past 2**63 wrapped to a size the test passed)
        if count > (1 << 58) // n:  # (times at most 8 bytes a value stays under 2**62)
            raise Error("ValueError: " + schema_repr_text(f.path) + " is not a readable NetCDF file: variable '"
                + v.name + "' holds more values than a file can")
        count *= n
    return count


def _record_layout(mut f: NcFile) raises:
    """`record_size` from the file's record variables (module note). Each one's bytes a record are held to the file's
    length, so the sum cannot wrap. Once per file."""
    var total = 0
    var alone = 0
    var held = 0
    for k in range(len(f.vars)):  # small-loop(the file's variables)
        ref v = f.vars[k]
        for d in range(1, len(v.dimids)):  # small-loop(the variable's dimensions)
            if v.dimids[d] == f.record_dim:
                raise Error("ValueError: " + schema_repr_text(f.path) + " is not a readable NetCDF file: variable '"
                    + v.name + "' has the record dimension in a place other than its first")
        if not _is_record(f, v):
            continue
        var bytes = _run_values(f, v, 1) * nc_type_size(v.nc_type)
        if f.dim_lens[f.record_dim] > 0 and bytes > len(f.data):
            raise Error("ValueError: " + schema_repr_text(f.path) + " is not a readable NetCDF file: a record of "
                + "variable '" + v.name + "' runs past the end of the file")
        held += 1
        alone = bytes
        total += min(bytes, len(f.data)) + 3  # (padded to 4 below)
        total = total // 4 * 4
    f.record_size = alone if held == 1 else total


struct NcRuns(Movable):
    """Where a variable's values lie: `runs` runs of `values` values each, run r at byte `begin + r * stride`; one run
    for a variable without the record dimension, one a record with it. Every byte of every run is in the file."""
    var begin: Int
    var runs: Int
    var values: Int
    var stride: Int

    def __init__(out self, begin: Int, runs: Int, values: Int, stride: Int):
        self.begin = begin
        self.runs = runs
        self.values = values
        self.stride = stride


def nc_runs(f: NcFile, v: NcVar) raises -> NcRuns:
    """The runs of `v`'s values, held to the file's bytes once for the whole variable."""
    var size = nc_type_size(v.nc_type)
    if size == 0:  # audit-dist: an unknown type sized its values 0 bytes and passed the test below
        raise Error("ValueError: " + schema_repr_text(f.path) + ": NetCDF type " + String(v.nc_type) + " of variable '"
            + v.name + "'")
    if not _is_record(f, v):
        var count = _run_values(f, v, 0)
        f.need(v.begin, count * size)
        return NcRuns(v.begin, 1, count, 0)
    var records = f.dim_lens[f.record_dim]
    var values = _run_values(f, v, 1)
    if records > 0:
        # the last record's end: record_size is at most the file's length for each of the file's variables, and the
        # records are any count below 2**63, so the product is tested before it is taken
        if records - 1 > len(f.data) // max(f.record_size, 1):
            raise Error("ValueError: " + schema_repr_text(f.path) + " is not a readable NetCDF file: it states "
                + String(records) + " records and ends before the last of them")
        f.need(v.begin, (records - 1) * f.record_size + values * size)
    return NcRuns(v.begin, records, values, f.record_size)


def nc_gathered(f: NcFile, v: NcVar, r: NcRuns) -> List[UInt8]:
    """A record variable's bytes end to end, one copy of a run a record (`r` is `nc_runs`'s, which held every run to the
    file's bytes)."""
    var size = r.values * nc_type_size(v.nc_type)
    var held = List[UInt8](capacity=r.runs * size)
    for k in range(r.runs):  # small-loop(one block copy a record)
        var at = r.begin + k * r.stride
        held.extend(Span(f.data)[at : at + size])
    return held^
