# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NETCDF FILES OF THE CLASSIC FORMATS as arrays (scipy.io's netcdf_file): read through formats/netcdf_read.mojo, the one parser, whose
module note has the layout; and written here in versions 1 (32-bit offsets) and 2 (64-bit offsets).

READ. The dimensions, every variable as an array in its own type, the names of its dimensions, and the attributes of the file and of
each variable: a text, or numbers. NetCDF's characters come as their codes, uint8. With maskandscale a variable that has a
scale_factor, an add_offset or a missing value is float64, scaled, with NaN where SciPy's masked array has its mask.

WRITTEN. Each array of the caller's with its dimensions' names, texts as attributes. A variable whose first dimension is the record
dimension is laid out a record at a time with the others of its kind, each padded to four bytes but where it is the only one. The
bytes of an array are turned to the format's order, the greatest first, over the host's cores. No state."""
from std.memory import bitcast
from checks.numerics import pinned_mul_f64
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FN_U8, FnArray, fn_item_bytes, fn_lent
from core.host_column import host_items
from core.member_dtypes import MEMBER_I16, MEMBER_I8, MEMBER_U16, MEMBER_U64
from core.result_array import result_shaped
from core.result_keys import answer_text_key
from core.result_words import result_words
from formats.formats_io import mi_f32, mi_f64, mi_i16, mi_i32, mi_i64, mi_u16, mi_u32, mi_u64
from formats.io_words import IoAnswer
from formats.netcdf_read import (
    NC_BYTE, NC_CHAR, NC_DOUBLE, NC_FLOAT, NC_INT, NC_INT64, NC_SHORT, NC_UINT, NC_UINT64, NC_USHORT, NcAttr, NcFile, NcVar,
    nc_attr_index, nc_from_bytes, nc_gathered, nc_runs, nc_type_size,
)

comptime _I32_MOST = 2147483647


def _dtype_of(nc_type: Int) -> Int:
    if nc_type == NC_BYTE:
        return MEMBER_I8
    if nc_type == NC_SHORT:
        return MEMBER_I16
    if nc_type == NC_INT:
        return FN_I32
    if nc_type == NC_FLOAT:
        return FN_F32
    if nc_type == NC_DOUBLE:
        return FN_F64
    if nc_type == NC_USHORT:
        return MEMBER_U16
    if nc_type == NC_UINT:
        return FN_U32
    if nc_type == NC_INT64:
        return FN_I64
    return MEMBER_U64 if nc_type == NC_UINT64 else FN_U8  # (characters and unsigned bytes)


def _turned(source: Span[UInt8, _], count: Int, item: Int) -> List[UInt8]:
    """The numbers' bytes the other way about."""
    var got = List[UInt8](length=max(count * item, 8), fill=UInt8(0))

    def one(i: Int) {mut got, imm source, imm item}:
        for b in range(item):  # small-loop(a number's bytes)
            got[i * item + b] = source[i * item + item - 1 - b]

    host_items(one, count, count * item)
    return got^


def _attributes(mut answer: IoAnswer, path: String, f: NcFile, attrs: List[NcAttr]) raises:
    """A mapping of an attribute's name to its text or its numbers (float64)."""
    if len(attrs) == 0:
        answer.nesting.as_empty_mapping(path)
    for k in range(len(attrs)):  # small-loop(the attributes)
        var name = path + "." + answer_text_key(attrs[k].name)
        if attrs[k].nc_type == NC_CHAR:
            answer.text(name, f.attr_text(attrs[k]))
        else:
            var numbers = f.attr_numbers(attrs[k])
            if len(numbers) == 1:
                answer.real(name, numbers[0])
            else:
                answer.put(result_words(name^, numbers))


struct _Scale(ImplicitlyCopyable, Movable):
    """What maskandscale=True applies to a variable: its attributes' numbers, each if it has them."""
    var scaled: Bool
    var factor: Float64
    var offset: Float64
    var masked: Bool
    var missing: Float64

    def __init__(out self, f: NcFile, v: NcVar) raises:
        self.scaled = False
        self.factor = 1.0
        self.offset = 0.0
        self.masked = False
        self.missing = 0.0
        if v.nc_type == NC_CHAR:
            return
        var names: List[String] = [String("scale_factor"), String("add_offset"), String("missing_value"), String("_FillValue")]
        for k in range(len(names)):  # small-loop(the four attributes)
            var at = nc_attr_index(v.attrs, names[k])
            if at < 0 or v.attrs[at].nc_type == NC_CHAR or v.attrs[at].count != 1:
                continue
            var number = f.attr_numbers(v.attrs[at])[0]
            if k == 0:
                self.factor = number
                self.scaled = True
            elif k == 1:
                self.offset = number
                self.scaled = True
            else:  # (_FillValue, the last, goes before missing_value)
                self.missing = number
                self.masked = True

    def any(self) -> Bool:
        return self.scaled or self.masked


@always_inline
def _number_at(data: List[UInt8], nc_type: Int, i: Int) -> Float64:
    """Number i of a variable's bytes, the greatest byte first."""
    if nc_type == NC_DOUBLE:
        return mi_f64(data, 8 * i, True)
    if nc_type == NC_FLOAT:
        return mi_f32(data, 4 * i, True)
    if nc_type == NC_INT:
        return Float64(mi_i32(data, 4 * i, True))
    if nc_type == NC_SHORT:
        return Float64(mi_i16(data, 2 * i, True))
    if nc_type == NC_BYTE:
        var b = Int(data[i])
        return Float64(b - 256 if b >= 128 else b)
    if nc_type == NC_USHORT:
        return Float64(mi_u16(data, 2 * i, True))
    if nc_type == NC_UINT:
        return Float64(mi_u32(data, 4 * i, True))
    if nc_type == NC_INT64:
        return Float64(mi_i64(data, 8 * i, True))
    if nc_type == NC_UINT64:
        return Float64(mi_u64(data, 8 * i, True))
    return Float64(Int(data[i]))


def _scaled(data: List[UInt8], count: Int, nc_type: Int, s: _Scale) -> List[UInt8]:
    """The numbers as float64: number * scale_factor + add_offset, NaN for the missing value."""
    var got = List[UInt8](length=max(8 * count, 8), fill=UInt8(0))

    def one(i: Int) {mut got, imm data, imm nc_type, imm s}:
        var x = _number_at(data, nc_type, i)
        var gone = s.masked and (x == s.missing or (x != x and s.missing != s.missing))
        if s.scaled:
            x = pinned_mul_f64(x, s.factor) + s.offset
        var word = UInt64(0x7FF8000000000000) if gone else bitcast[DType.uint64](x)
        for b in range(8):  # small-loop(a number's bytes)
            got[8 * i + b] = UInt8((word >> UInt64(8 * b)) & 255)

    host_items(one, count, 8 * count)
    return got^


def netcdf_read_all(mut answer: IoAnswer, path: String, var data: List[UInt8], scale: Bool) raises:
    """netcdf_file(filename, 'r'): the five mappings and the record dimension's name; `scale`: maskandscale."""
    var f = nc_from_bytes(path, data^)
    if len(f.dim_names) == 0:
        answer.nesting.as_empty_mapping("dimensions")
    for k in range(len(f.dim_names)):  # small-loop(the dimensions)
        answer.whole("dimensions." + answer_text_key(f.dim_names[k]), f.dim_lens[k])
    if len(f.vars) == 0:
        answer.nesting.as_empty_mapping("variables")
        answer.nesting.as_empty_mapping("variable_dimensions")
        answer.nesting.as_empty_mapping("variable_attributes")
    for k in range(len(f.vars)):  # driver-loop: over the variables
        ref v = f.vars[k]
        var key = answer_text_key(v.name)
        var runs = nc_runs(f, v)
        var dtype = _dtype_of(v.nc_type)
        var bytes = nc_gathered(f, v, runs)
        var asked = _Scale(f, v)
        if scale and asked.any():
            answer.put(result_shaped("variables." + key, FN_F64, f.dims_of(v), _scaled(bytes, runs.runs * runs.values, v.nc_type, asked)))
        else:
            answer.put(result_shaped("variables." + key, dtype, f.dims_of(v),
                                     _turned(Span(bytes), runs.runs * runs.values, nc_type_size(v.nc_type))))
        answer.texts("variable_dimensions." + key, f.dim_names_of(v))
        _attributes(answer, "variable_attributes." + key, f, v.attrs)
    _attributes(answer, "attributes", f, f.attrs)
    answer.text("record_dimension", f.dim_names[f.record_dim] if f.record_dim >= 0 else String())


# ---------------------------------------------------------------- writing


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.netcdf_write: " + text)


struct NcText(Copyable, Movable):
    """An attribute to write: a name and its text."""
    var name: String
    var value: String

    def __init__(out self, var name: String, var value: String):
        self.name = name^
        self.value = value^


struct NcArray(Copyable, Movable):
    """One variable to write."""
    var name: String
    var x: FnArray
    var dims: List[Int]  #: its dimensions, numbers of the file's
    var record: Bool
    var texts: List[NcText]

    def __init__(out self, var name: String, var x: FnArray):
        self.name = name^
        self.x = x^
        self.dims = List[Int]()
        self.record = False
        self.texts = List[NcText]()

    def bytes(self) -> Int:
        """The bytes of its values, or of those of one record."""
        var n = fn_item_bytes(self.x.dtype)
        for k in range(1 if self.record else 0, self.x.rank()):  # small-loop(the axes)
            n *= self.x.dims[k]
        return n


def _nc_type(name: String, dtype: Int) raises -> Int:
    if dtype == FN_F64:
        return NC_DOUBLE
    if dtype == FN_F32:
        return NC_FLOAT
    if dtype == FN_I32:
        return NC_INT
    if dtype == MEMBER_I16:
        return NC_SHORT
    if dtype == MEMBER_I8:
        return NC_BYTE
    raise Error("TypeError: mojolearn.io.netcdf_write: the classic format holds float64, float32, int32, int16 and int8 numbers; '"
                + name + "' has dtype code " + String(dtype))


def _word(mut dst: List[UInt8], value: Int, size: Int = 4):
    """A number, its greatest byte first."""
    for b in range(size):  # small-loop(a word's bytes)
        dst.append(UInt8((value >> (8 * (size - 1 - b))) & 255))


def _padded(mut dst: List[UInt8], text: String):
    """A text's bytes and the zeros to a multiple of four."""
    dst.extend(text.as_bytes())
    for _ in range((4 - text.byte_length() % 4) % 4):  # small-loop(at most 3 zeros)
        dst.append(UInt8(0))


def _texts_list(mut dst: List[UInt8], texts: List[NcText]):
    """An attribute list, every value a text."""
    _word(dst, 0x0C if len(texts) > 0 else 0)
    _word(dst, len(texts))
    for k in range(len(texts)):  # small-loop(the attributes)
        _word(dst, texts[k].name.byte_length())
        _padded(dst, texts[k].name)
        _word(dst, NC_CHAR)
        _word(dst, texts[k].value.byte_length())
        _padded(dst, texts[k].value)


def _head(arrays: List[NcArray], names: List[String], lengths: List[Int], record: Int, records: Int, texts: List[NcText],
          version: Int, begins: List[Int]) raises -> List[UInt8]:
    """The header, with where each variable begins."""
    var dst: List[UInt8] = [UInt8(67), UInt8(68), UInt8(70), UInt8(version)]
    _word(dst, records)
    _word(dst, 0x0A if len(names) > 0 else 0)
    _word(dst, len(names))
    for k in range(len(names)):  # small-loop(the dimensions)
        _word(dst, names[k].byte_length())
        _padded(dst, names[k])
        _word(dst, 0 if k == record else lengths[k])
    _texts_list(dst, texts)
    _word(dst, 0x0B if len(arrays) > 0 else 0)
    _word(dst, len(arrays))
    for k in range(len(arrays)):  # small-loop(the variables)
        ref v = arrays[k]
        _word(dst, v.name.byte_length())
        _padded(dst, v.name)
        _word(dst, len(v.dims))
        for d in range(len(v.dims)):  # small-loop(its dimensions)
            _word(dst, v.dims[d])
        _texts_list(dst, v.texts)
        _word(dst, _nc_type(v.name, v.x.dtype))
        _word(dst, min((v.bytes() + 3) // 4 * 4, 0xFFFFFFFF))
        _word(dst, begins[k], 8 if version == 2 else 4)
    return dst^


def _named(name: String) raises:
    if name.byte_length() == 0 or name.find("/") >= 0 or name.find(":") >= 0 or name.find("=") >= 0 or name.find(",") >= 0:
        raise _refused("'" + name + "' is no name: it is empty or holds one of / : = ,")


def netcdf_written(var arrays: List[NcArray], dimensions: List[String], attributes: List[String], record: String,
                   version: Int) raises -> List[UInt8]:
    """netcdf_write's bytes. `dimensions`: of each variable the names of its dimensions, commas between them (none: dim_0, dim_1, .. by
    their lengths). `attributes`: 'name=text' of the file, 'variable:name=text' of a variable."""
    var names = List[String]()
    var lengths = List[Int]()
    var record_at = -1
    if len(dimensions) != 0 and len(dimensions) != len(arrays):
        raise _refused(String(len(dimensions)) + " items of dimensions for " + String(len(arrays)) + " variables")
    for k in range(len(arrays)):  # small-loop(the variables)
        _named(arrays[k].name)
        for j in range(k):  # small-loop(those before it)
            if arrays[j].name == arrays[k].name:
                raise _refused("the variable '" + arrays[k].name + "' is given twice")
        var own = List[String]()
        if len(dimensions) > 0 and arrays[k].x.rank() > 0:
            for part in dimensions[k].split(","):  # small-loop(its dimensions)
                own.append(String(String(part).strip()))
        elif len(dimensions) == 0:
            for d in range(arrays[k].x.rank()):  # small-loop(its dimensions)
                var at = -1
                for j in range(len(lengths)):  # small-loop(the dimensions so far)
                    if lengths[j] == arrays[k].x.dims[d]:
                        at = j
                own.append("dim_" + String(at if at >= 0 else len(lengths)))
                if at < 0:
                    names.append(own[len(own) - 1])
                    lengths.append(arrays[k].x.dims[d])
        if len(own) != arrays[k].x.rank():
            raise _refused("'" + arrays[k].name + "' has " + String(arrays[k].x.rank()) + " dimensions and " + String(len(own)) + " names of them")
        for d in range(len(own)):  # small-loop(its dimensions)
            _named(own[d])
            var n = arrays[k].x.dims[d]
            var at = -1
            for j in range(len(names)):  # small-loop(the dimensions so far)
                if names[j] == own[d]:
                    at = j
            if at < 0:
                names.append(own[d])
                lengths.append(n)
                at = len(names) - 1
            if lengths[at] != n:
                raise _refused("the dimension '" + own[d] + "' is " + String(lengths[at]) + " long, and " + String(n) + " in '" + arrays[k].name + "'")
            if n > _I32_MOST:
                raise _refused("a dimension of " + String(n) + " does not fit the format")
            if own[d] == record:
                if d != 0:
                    raise _refused("the record dimension '" + record + "' is the first of a variable's, not one behind it: '" + arrays[k].name + "'")
                arrays[k].record = True
                record_at = at
            elif n == 0:
                raise _refused("the dimension '" + own[d] + "' has length 0, which only the record dimension may have")
            arrays[k].dims.append(at)
    if record.byte_length() > 0 and record_at < 0:
        raise _refused("no variable has the record dimension '" + record + "'")
    var texts = List[NcText]()
    for k in range(len(attributes)):  # small-loop(the attributes)
        var cut = attributes[k].find("=")
        if cut < 0:
            raise _refused("the attribute '" + attributes[k] + "' is not name=text or variable:name=text")
        var name = String(attributes[k][byte=0:cut])
        var value = String(attributes[k][byte=cut + 1:attributes[k].byte_length()])
        var colon = name.find(":")
        if colon < 0:
            _named(name)
            texts.append(NcText(name^, value^))
            continue
        var of = String(name[byte=0:colon])
        var own = String(name[byte=colon + 1:name.byte_length()])
        _named(own)
        var at = -1
        for j in range(len(arrays)):  # small-loop(the variables)
            if arrays[j].name == of:
                at = j
        if at < 0:
            raise _refused("the attribute '" + attributes[k] + "' is of no variable given")
        arrays[at].texts.append(NcText(own^, value^))
    return _laid_out(arrays, names, lengths, record_at, texts, version)


def _laid_out(arrays: List[NcArray], names: List[String], lengths: List[Int], record: Int, texts: List[NcText],
              version: Int) raises -> List[UInt8]:
    """The header, the variables without records, then the records."""
    var records = lengths[record] if record >= 0 else 0
    var held = 0
    for k in range(len(arrays)):  # small-loop(the variables)
        held += 1 if arrays[k].record else 0
    var begins = List[Int](length=len(arrays), fill=0)
    var at = len(_head(arrays, names, lengths, record, records, texts, version, begins))
    for k in range(len(arrays)):  # small-loop(the variables without records)
        if not arrays[k].record:
            begins[k] = at
            at += (arrays[k].bytes() + 3) // 4 * 4
    var stride = 0
    for k in range(len(arrays)):  # small-loop(those with them)
        if arrays[k].record:
            begins[k] = at + stride
            stride += arrays[k].bytes() if held == 1 else (arrays[k].bytes() + 3) // 4 * 4
    var stop = at + stride * records
    for k in range(len(begins)):  # small-loop(the variables)
        if version == 1 and begins[k] > _I32_MOST:
            raise _refused("the file does not fit 32-bit offsets; give version=2")
    var file = _head(arrays, names, lengths, record, records, texts, version, begins)
    file.resize(stop, UInt8(0))
    for k in range(len(arrays)):  # driver-loop: over the variables
        var item = fn_item_bytes(arrays[k].x.dtype)
        var size = arrays[k].bytes()
        var rows = records if arrays[k].record else 1
        var step = stride if arrays[k].record else 0
        var source = fn_lent[DType.uint8](arrays[k].x.address, rows * size)
        var first = begins[k]
        var count = rows * size // item
        var a_row = max(size // item, 1)

        def one(i: Int) {mut file, imm source, imm item, imm step, imm first, imm a_row, imm size}:
            var to = first + (i // a_row) * (step if step > 0 else size) + (i % a_row) * item
            for b in range(item):  # small-loop(a number's bytes)
                file[to + b] = source[i * item + item - 1 - b]

        host_items(one, count, count * item)
    return file^
