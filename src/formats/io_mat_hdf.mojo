# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""READING .mat FILES OF VERSION 7.3 (loadmat and whosmat), which SciPy refuses: a header of 128 bytes as version 5 has, then, from byte
512, an HDF5 file (formats/hdf5_read.mojo, hdf5_data.mojo: the library's own reader) in the layout MATLAB gives it.

THE LAYOUT. A variable is a member of the root group; its attribute MATLAB_class says what it is. An array is a dataset whose extents
stand in the opposite order, so its numbers lie column after column; a complex one is a compound of `real` and `imag`; characters are
UTF-16 units. An array without elements has the attribute MATLAB_empty, and its dataset holds the extents. A sparse matrix is a group
with the attribute MATLAB_sparse, its count of rows, and the members data, ir (row numbers) and jc (column starts). A cell array is a
dataset of references to its cells, which stand in the group #refs#. A struct is a group with a member a field; an array of structs is a
group whose members are datasets of references, a reference a struct.

THE ANSWER is that of formats/io_mat_read.mojo, field by field; a struct's fields come in the order of their names.

REFUSED IN WORDS: objects, function handles and tables (MATLAB's own classes), what the HDF5 reader refuses (its words say it), and
characters or cells of more than two axes.

The numbers are read and put in order across the host's cores. No state."""
from std.memory import bitcast
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I64, fn_item_bytes
from core.result_array import result_shaped
from core.result_keys import answer_text_key
from formats.hdf5_data import (
    H5Data, h5_attr_data, h5_f64_values, h5_is_text, h5_natural, h5_numbers_into, h5_read_data, h5_texts,
)
from formats.hdf5_file import H5File, H5T_COMPOUND, H5T_REFERENCE, h5_from_bytes
from formats.hdf5_read import H5Attr, H5Link, H5Object, h5_attributes, h5_find_attr, h5_link_index, h5_links, h5_object, h5_root
from formats.io_mat_read import (
    MatAsk, mat_header_put, mat_item_paths, mat_pairs, mat_points, mat_rows_and_cols, mat_shape_asked, mat_texts_put,
)
from formats.io_mat_words import MAT_HEADER, MX_CELL, MX_CHAR, MX_STRUCT, MX_UINT64, MX_UINT8, class_name, mi_dtype, mx_mi
from formats.io_words import IoAnswer, io_reordered
from formats.sparse_make_run import Entries

comptime _DEEPEST = 64
comptime _I32_MOST = 2147483647


def _refused(text: String) -> Error:
    return Error("MatReadError: mojolearn.io.loadmat: " + text)


def mat_is_hdf(data: List[UInt8]) -> Bool:
    """Whether the header says version 7.3 (2 in the byte of the version, in either order of bytes)."""
    if len(data) < MAT_HEADER:
        return False
    if data[126] == UInt8(73) and data[127] == UInt8(77):  # IM
        return data[125] == UInt8(2)
    return data[126] == UInt8(77) and data[127] == UInt8(73) and data[124] == UInt8(2)


struct _Item(Movable):
    """One object of the file: its header, its attributes and the class they say."""
    var o: H5Object
    var attrs: List[H5Attr]
    var says: String

    def __init__(out self, mut f: H5File, addr: Int) raises:
        self.o = h5_object(f, addr)
        self.attrs = h5_attributes(f, self.o)
        self.says = String()
        var k = h5_find_attr(self.attrs, "MATLAB_class")
        if k >= 0 and self.attrs[k].type_index >= 0 and h5_is_text(f, self.attrs[k].type_index):
            var d = h5_attr_data(f, self.attrs[k])
            var texts = h5_texts(f, d, self.attrs[k].type_index)
            if len(texts) > 0:
                self.says = texts[0]

    def number(self, f: H5File, name: String) raises -> Int:
        """The attribute `name` as a whole number, or -1 where the object has none."""
        var k = h5_find_attr(self.attrs, name)
        if k < 0:
            return -1
        var values = h5_f64_values(f, h5_attr_data(f, self.attrs[k]), self.attrs[k].type_index)
        return Int(values[0]) if len(values) > 0 else -1


def _bytes_of(f: H5File, d: H5Data, type_index: Int, offset: Int, dtype: Int) raises -> List[UInt8]:
    """The numbers of a dataset, or of one member of its compound, as `dtype`."""
    var got = List[UInt8](length=max(d.count * fn_item_bytes(dtype), 8), fill=UInt8(0))
    h5_numbers_into(f, d, type_index, d.item, offset, Int(got.unsafe_ptr()), dtype)
    _ = got.unsafe_ptr()  # written through the address above
    return got^


def _reals_of(f: H5File, d: H5Data, type_index: Int, offset: Int) raises -> List[Float64]:
    """The numbers of a dataset, or of one member of its compound, as float64."""
    var got = List[Float64](length=max(d.count, 1), fill=0.0)
    h5_numbers_into(f, d, type_index, d.item, offset, Int(got.unsafe_ptr()), FN_F64)
    _ = got.unsafe_ptr()  # written through the address above
    return got^


def _wholes_of(f: H5File, d: H5Data) raises -> List[Int]:
    """The numbers of a dataset of integers."""
    var words = List[Int64](length=max(d.count, 1), fill=Int64(0))
    h5_numbers_into(f, d, d.type_index, d.item, 0, Int(words.unsafe_ptr()), FN_I64)
    var got = List[Int](capacity=max(d.count, 1))
    for k in range(d.count):  # native data loop (one pass)
        got.append(Int(words[k]))
    return got^


def _references(f: H5File, d: H5Data) -> List[Int]:
    """The objects a dataset of references names, as places in the file."""
    var got = List[Int](capacity=max(d.count, 1))
    for k in range(d.count):  # small-loop(the cells)
        var word = 0
        for b in range(f.so):  # small-loop(an address's bytes)
            var c = f.data[d.at + k * d.item + b] if d.at >= 0 else d.owned[k * d.item + b]
            word |= Int(c) << (8 * b)
        got.append(f.base + word)
    return got^


def _turned(dims: List[Int]) -> List[Int]:
    """MATLAB's extents of a dataset's: the other way about, two at least."""
    var got = List[Int]()
    for k in range(len(dims) - 1, -1, -1):  # small-loop(the axes)
        got.append(dims[k])
    while len(got) < 2:  # small-loop(at most two)
        got.append(1)
    return got^


def _extents(f: H5File, item: _Item) raises -> List[Int]:
    """The extents of an array: its dataset's, or what the dataset of an empty one holds."""
    if item.number(f, "MATLAB_empty") > 0:
        var dims = _wholes_of(f, h5_read_data(f, item.o, "an empty array"))
        var none = False
        for k in range(len(dims)):  # small-loop(the axes)
            none = none or dims[k] == 0
            if dims[k] < 0:
                raise _refused("an empty array has an extent below 0")
        if len(dims) < 2 or len(dims) > 8 or not none:
            raise _refused("an array that is said to be empty has extents that are not")
        return dims^
    return _turned(item.o.space.dims)


def _class_code(says: String) -> Int:
    """The class of version 5 (formats/io_mat_words.mojo MX_*) that MATLAB_class names, or 0."""
    if says == "logical":
        return MX_UINT8
    for k in range(1, MX_UINT64 + 1):  # small-loop(the classes)
        if class_name(k, 0) == says:
            return k
    return 0


# ---------------------------------------------------------------- one variable, and those in it


struct _Reader(Movable):
    """The file, and how many of its objects have been read: a file whose references go round in a circle ends."""
    var f: H5File
    var visits: Int

    def __init__(out self, var data: List[UInt8]) raises:
        self.f = h5_from_bytes("the .mat file", data^)
        self.visits = 0

    def item(mut self, addr: Int) raises -> _Item:
        self.visits += 1
        if self.visits > len(self.f.data):
            raise _refused("the file names more arrays than it has bytes")
        return _Item(self.f, addr)

    def value_into(mut self, mut answer: IoAnswer, path: String, name: String, addr: Int, ask: MatAsk, depth: Int) raises:
        """The object at `addr` as the fields under `path`. A cell's and a struct's are read by this method again, at most _DEEPEST
        deep."""
        if depth > _DEEPEST:
            raise _refused("cells and structs are nested more than " + String(_DEEPEST) + " deep")
        var item = self.item(addr)
        if item.o.group:
            if item.number(self.f, "MATLAB_sparse") >= 0:
                self.sparse_into(answer, path, name, item)
                return
            if item.says != "struct":
                raise Error("NotImplementedError: mojolearn.io.loadmat: '" + name + "' is a " + (item.says if item.says != "" else String("group"))
                            + ", which is not read; leave it out with variable_names")
            self.struct_into(answer, path, name, item, ask, depth)
            return
        var code = _class_code(item.says)
        if code == 0 or not item.o.is_dataset():
            raise Error("NotImplementedError: mojolearn.io.loadmat: '" + name + "' is a " + (item.says if item.says != "" else String("dataset"))
                        + ", which is not read; leave it out with variable_names")
        var dims = _extents(self.f, item)
        var count = 1
        for k in range(len(dims)):  # small-loop(the axes)
            count *= dims[k]
        if mx_mi(code) != 0:
            self.numbers_into(answer, path, name, item, dims, count, code, ask)
            return
        if code == MX_CHAR:
            var units = List[Int]()
            if count > 0:
                var d = h5_read_data(self.f, item.o, name)
                units = _wholes_of(self.f, d)
            mat_texts_put(answer, path, name, dims, mat_points(units, True), ask.squeeze)
            return
        if code != MX_CELL and code != MX_STRUCT:
            raise Error("NotImplementedError: mojolearn.io.loadmat: '" + name + "' is a " + item.says + ", which is not read; leave it out with "
                        + "variable_names")
        var size = mat_rows_and_cols(dims, name, "cell array" if code == MX_CELL else "struct array")
        var paths = mat_item_paths(answer, path, size[0], size[1], ask.squeeze and (size[0] == 1 or size[1] == 1))
        if count == 0:
            return
        if self.f.types[item.o.type_index].cls != H5T_REFERENCE:
            raise _refused("the cells of '" + name + "' are no references")
        var there = _references(self.f, h5_read_data(self.f, item.o, name))
        for k in range(count):  # driver-loop: over the cells
            self.value_into(answer, paths[k], name, there[k], ask, depth + 1)

    def numbers_into(mut self, mut answer: IoAnswer, path: String, name: String, item: _Item, dims: List[Int], count: Int, code: Int,
                     ask: MatAsk) raises:
        """A numeric or a logical array, real or complex."""
        var shape = mat_shape_asked(dims, ask.squeeze)
        var dtype = mi_dtype(mx_mi(code))
        if count == 0:
            answer.put(result_shaped(path.copy(), dtype, shape, List[UInt8](length=8, fill=UInt8(0))))
            return
        var d = h5_read_data(self.f, item.o, name)
        var kind = item.o.type_index
        if self.f.types[kind].cls != H5T_COMPOUND:
            if h5_natural(self.f, kind) < 0:
                raise _refused("the numbers of '" + name + "' are of no type that is read")
            var words = _bytes_of(self.f, d, kind, 0, dtype)
            answer.put(result_shaped(path.copy(), dtype, shape, io_reordered(Span(words), dims, fn_item_bytes(dtype), True)))
            return
        var parts = self.complex_parts(kind, name)
        var single = h5_natural(self.f, parts[0]) == FN_F32 and h5_natural(self.f, parts[2]) == FN_F32
        var part = FN_F32 if single else FN_F64
        var pairs = mat_pairs(_bytes_of(self.f, d, parts[0], parts[1], part), _bytes_of(self.f, d, parts[2], parts[3], part), count,
                              fn_item_bytes(part))
        answer.put(result_shaped(path.copy(), FN_C64 if single else FN_C128, shape,
                                 io_reordered(Span(pairs), dims, 2 * fn_item_bytes(part), True)))

    def complex_parts(self, kind: Int, name: String) raises -> List[Int]:
        """The types and the places in an element of the numbers of `name`: the real part's, then the imaginary one's, -1 where the
        numbers are real."""
        ref t = self.f.types[kind]
        if t.cls != H5T_COMPOUND:
            return [kind, 0, -1, 0]
        var re = -1
        var im = -1
        for k in range(len(t.names)):  # small-loop(the compound's members)
            re = k if t.names[k] == "real" else re
            im = k if t.names[k] == "imag" else im
        if re < 0 or im < 0:
            raise _refused("the numbers of '" + name + "' have no real and imaginary parts")
        return [t.members[re], t.offsets[re], t.members[im], t.offsets[im]]

    def member(mut self, links: List[H5Link], name: String, of: String) raises -> Optional[H5Data]:
        """The numbers of the member `name` of a group, or nothing where it has none."""
        var k = h5_link_index(links, name)
        if k < 0 or links[k].kind != 0:
            return None
        var o = h5_object(self.f, links[k].addr)
        return h5_read_data(self.f, o, of + "/" + name)

    def sparse_into(mut self, mut answer: IoAnswer, path: String, name: String, item: _Item) raises:
        """A sparse matrix as its CSR parts."""
        var links = h5_links(self.f, item.o)
        var rows = item.number(self.f, "MATLAB_sparse")
        var starts = List[Int]()
        var jc = self.member(links, "jc", name)
        if jc:
            starts = _wholes_of(self.f, jc.value())
        var cols = len(starts) - 1
        if cols < 0 or rows > _I32_MOST or cols > _I32_MOST:
            raise _refused("the sparse matrix '" + name + "' has no column starts, or extents that are no matrix's")
        var n = starts[cols]
        var entries = Entries(rows, cols, True)
        if n > 0:
            var ir = self.member(links, "ir", name)
            var data = self.member(links, "data", name)
            if not ir or not data or ir.value().count < n or data.value().count < n:
                raise _refused("the sparse matrix '" + name + "' has fewer entries than its columns state")
            var places = _wholes_of(self.f, ir.value())
            var kind = data.value().type_index
            var parts = self.complex_parts(kind, name)
            var values = _reals_of(self.f, data.value(), parts[0], parts[1])
            for j in range(cols):  # the columns, in order
                if starts[j] < 0 or starts[j + 1] < starts[j] or starts[j + 1] > n:
                    raise _refused("the column starts of the sparse matrix '" + name + "' fall")
                for k in range(starts[j], starts[j + 1]):  # small-loop(a column's entries)
                    if places[k] < 0 or places[k] >= rows:
                        raise _refused("a row number of the sparse matrix '" + name + "' is outside it")
                    entries.row.append(Int32(places[k]))
                    entries.col.append(Int32(j))
                    entries.value.append(bitcast[DType.uint64](values[k]))
            if starts[0] != 0:
                raise _refused("the column starts of the sparse matrix '" + name + "' do not begin at 0")
            if parts[2] >= 0:
                var others = _reals_of(self.f, data.value(), parts[2], parts[3])
                var imaginary = List[UInt64](capacity=n)
                for k in range(n):  # the entries, in the order above
                    imaginary.append(bitcast[DType.uint64](others[k]))
                answer.complex_matrix(path, entries, imaginary^)
                return
        answer.matrix(path, entries)

    def struct_into(mut self, mut answer: IoAnswer, path: String, name: String, item: _Item, ask: MatAsk, depth: Int) raises:
        """A struct, a mapping of its fields; or an array of structs, whose every member is a dataset of references of no class."""
        var links = h5_links(self.f, item.o)
        if len(links) == 0:
            answer.nesting.as_empty_mapping(path)
            return
        var fields = List[List[Int]]()
        var dims = List[Int]()
        for k in range(len(links)):  # small-loop(the fields)
            if links[k].kind != 0:
                raise _refused("the field '" + links[k].name + "' of '" + name + "' is a link to another place")
            var own = self.item(links[k].addr)
            if (own.o.group or own.says != "" or not own.o.is_dataset()
                    or self.f.types[own.o.type_index].cls != H5T_REFERENCE):
                break
            var here = _turned(own.o.space.dims)
            if k > 0 and (len(here) != 2 or here[0] != dims[0] or here[1] != dims[1]):
                raise _refused("the fields of the struct array '" + name + "' have not one size")
            dims = here^
            fields.append(_references(self.f, h5_read_data(self.f, own.o, name)))
        if len(fields) == 0:
            for k in range(len(links)):  # driver-loop: over the fields
                self.value_into(answer, path + "." + answer_text_key(links[k].name), links[k].name, links[k].addr, ask, depth + 1)
            return
        if len(fields) != len(links):
            raise _refused("the fields of '" + name + "' are neither one struct's nor an array's")
        var size = mat_rows_and_cols(dims, name, "struct array")
        var paths = mat_item_paths(answer, path, size[0], size[1], ask.squeeze and (size[0] == 1 or size[1] == 1))
        for i in range(size[0] * size[1]):  # driver-loop: over the structs
            for k in range(len(links)):  # driver-loop: over the fields
                self.value_into(answer, paths[i] + "." + answer_text_key(links[k].name), links[k].name, fields[k][i], ask, depth + 1)


# ---------------------------------------------------------------- the file


def mat_hdf_read(mut answer: IoAnswer, var data: List[UInt8], ask: MatAsk) raises:
    """loadmat of a version 7.3 file: the mapping `mdict`."""
    mat_header_put(answer, data, "2.0")
    var reader = _Reader(data^)
    var root = h5_root(reader.f)
    var links = h5_links(reader.f, root)
    var globals = List[String]()
    for k in range(len(links)):  # driver-loop: over the variables
        # (#refs# holds the cells and #subsystem# the data of MATLAB's own classes: no name of a variable has a #)
        if links[k].name.startswith("#") or links[k].kind != 0 or not ask.wants(links[k].name):
            continue
        if reader.item(links[k].addr).number(reader.f, "MATLAB_global") > 0:
            globals.append(links[k].name)
        reader.value_into(answer, "mdict." + answer_text_key(links[k].name), links[k].name, links[k].addr, ask, 0)
    answer.texts("mdict.__globals__", globals)


def mat_hdf_listing(mut answer: IoAnswer, var data: List[UInt8]) raises:
    """whosmat of a version 7.3 file: a list of (name, shape, class)."""
    var reader = _Reader(data^)
    var root = h5_root(reader.f)
    var links = h5_links(reader.f, root)
    var found = 0
    for k in range(len(links)):  # driver-loop: over the variables
        if links[k].name.startswith("#") or links[k].kind != 0:
            continue
        var item = reader.item(links[k].addr)
        var says = item.says if item.says != "" else String("unknown")
        var dims: List[Int] = [1, 1]
        if item.o.group:
            var inside = h5_links(reader.f, item.o)
            var rows = item.number(reader.f, "MATLAB_sparse")
            if rows >= 0:
                says = "sparse"
                var jc = reader.member(inside, "jc", links[k].name)
                dims = [rows, jc.value().count - 1 if jc else 0]
            elif len(inside) > 0:  # (an array of structs: the size of a field's references)
                var own = reader.item(inside[0].addr)
                if own.says == "" and own.o.is_dataset() and reader.f.types[own.o.type_index].cls == H5T_REFERENCE:
                    dims = _turned(own.o.space.dims)
        elif item.o.is_dataset():
            dims = _extents(reader.f, item)
        var path = "variables." + String(found)
        answer.text(path + ".0", links[k].name)
        answer.wholes(path + ".1", dims)
        answer.nesting.as_tuple(path + ".1", len(dims))
        answer.text(path + ".2", says)
        answer.nesting.as_tuple(path, 3)
        found += 1
    answer.nesting.as_list("variables", found)
