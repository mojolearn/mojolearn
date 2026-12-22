# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN ANNDATA .h5ad FILE, WRITTEN IN CORE (lane w631, 2026-12-23; plan docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md
item 5, Design 3, task L8): `write_h5ad` of the native AnnData-compatible container, so every language writes a file
that AnnData, Scanpy and our own reader read, with no Python library. On formats/hdf5_write.mojo (the one HDF5 writer,
sharing the reader's codes and checksum).

THE SPECIFICATION READ (anndata 0.14.0's own source, read and never imported: anndata/_io/specs/methods.py, registry.py,
_io/h5ad.py, _core/anndata.py write_h5ad, compat/__init__.py _read_attr_hdf5, _io/utils.py df_children): each element
carries the string attributes `encoding-type` and `encoding-version`, and the forms are
  anndata 0.1.0          the file's root group
  raw 0.1.0              the group "raw" (X, var, varm)
  dict 0.1.0             a group of named elements (obsm, varm, obsp, varp, layers, uns and every dict in uns)
  dataframe 0.2.0        a group: attribute `_index` (the index dataset's name, "_index" for an unnamed index),
                         attribute `column-order` (the column names; an empty float64 array for none, as h5py writes
                         `[]`), the index dataset and one element per column
  array 0.2.0            a numeric dataset (h5py's bool: the FALSE / TRUE enumeration)
  string-array 0.2.0     a dataset of variable-length UTF-8 strings
  numeric-scalar 0.2.0   a scalar numeric dataset; string 0.2.0 a scalar string dataset
  csr_matrix / csc_matrix 0.1.0   a group: attribute `shape` (int64, 2), datasets data, indices, indptr (no attributes
                         of their own: methods.py write_cs uses create_dataset)
  categorical 0.2.0      a group: attribute `ordered` (bool), the element `codes` (an array) and `categories` (an array
                         or a string-array)
  nullable-integer, nullable-boolean, nullable-string-array 0.1.0   a group: the element `values` and the element
                         `mask` (bool; a nullable-boolean's values bool too: pandas' BooleanArray and IntegerArray take
                         only bool masks)
THE INPUT is read_h5ad's own form (formats/h5ad_read.mojo THE ELEMENTS): an element list of (key, kind) and fields named
by key (KEY; KEY.data / .indices / .indptr / .shape; KEY.codes / .categories / .ordered; KEY and KEY.mask; KEY.index /
KEY.columns): the form the container is built from (Design 3: "L7 builds the container from this RESULT") and the form
its `get` answers. Every element read is written in the same form, so OUR reader reads the file back to the same fields,
bit for bit (the round trip). A bool field (MEMBER_BOOL) is written as h5py's bool; the reader's uint8 view of a bool
stays uint8, except a nullable array's mask (and a nullable-boolean's values), which AnnData reads only as bool.
THE OPTIONS (AnnData.write_h5ad / anndata.io.write_h5ad):
  compression None (contiguous datasets) or 'gzip' with compression_opts 0-9 (h5py's default 4): every non-scalar,
    non-empty dataset chunked by h5py's chunk guess and deflated (scalars uncompressed, as AnnData removes the
    compression arguments for them); 'lzf' is refused in words (no LZF encoder in the core); any other filter h5py's
    ValueError
  as_dense ('X', 'raw/X'; 'raw.X' read as 'raw/X'): that sparse matrix written as a dense array (scipy's toarray:
    duplicate entries summed)
  convert_strings_to_categoricals (default True, AnnData's): each string column of obs, var and raw/var whose values
    repeat is written as a categorical (categories sorted, codes int8 / int16 / int32 / int64 by pandas' rule).
    DIFFERENCE FROM ANNDATA: AnnData converts the object in memory too; the container is not changed (the file is).
DETERMINISTIC (formats/hdf5_write.mojo): the elements are written in byte order of their paths' parts, each group's
links in name order; the same container gives the same bytes on every column (compression None).

CARE: once per call: the elements listed once (a dictionary of the field names), every numeric dataset LENT to the file
from the container's buffer (no copy), every string dataset's heap built in parallel passes, the string columns'
conversions (only when asked: AnnData's default) one sort a column, the columns in parallel, as_dense only for the
names asked. Nothing is added to the reader or any other operation. State: none."""
from std.builtin.sort import sort
from std.collections import Dict
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.result_store import ResultArray
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_F16, MEMBER_BOOL,
    MEMBER_I16, MEMBER_U16, MEMBER_U64, member_dtype_bytes,
)
from formats.hdf5_file import H5U8P
from formats.hdf5_write import (
    H5WFile, H5WAttr, H5WData, H5W_TEXT, H5WA_TEXT, H5WA_TEXTS, H5WA_INTS, H5WA_BOOL, H5WA_EMPTY,
    h5w_attr_text, h5w_attr_strings, h5w_group, h5w_dataset, h5w_text_places, h5w_strings, h5w_finish, h5w_write,
    h5w_item,
)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _STRP = MutPointer[String, MutUntrackedOrigin]


# ---- the input: elements and their arrays, borrowed


struct H5adArray(Copyable, Movable):
    """One array of an element, BORROWED (never copied): its dtype (MEMBER_*; H5W_TEXT for strings: NUL-ended UTF-8
    values back to back), its dims (C order; `scalar` a rank 0 value), the address of its first byte, its bytes and
    its element count (a TEXT array: its value count)."""
    var dtype: Int
    var dims: List[Int]
    var scalar: Bool
    var address: Int
    var nbytes: Int
    var count: Int

    def __init__(out self, dtype: Int, var dims: List[Int], scalar: Bool, address: Int, nbytes: Int, count: Int):
        self.dtype = dtype
        self.dims = dims^
        self.scalar = scalar
        self.address = address
        self.nbytes = nbytes
        self.count = count


def h5ad_array_of(ref field: ResultArray) -> H5adArray:
    """A RESULT field as a borrowed array (its bytes in place: valid while the field lives)."""
    var dims = List[Int]()
    if field.rank == 1:
        dims.append(field.rows)
    elif field.rank == 2:
        dims.append(field.rows)
        dims.append(field.cols)
    elif field.rank > 2:
        dims = field.shape.copy()
    return H5adArray(field.dtype, dims^, field.rank == 0, Int(field.data.unsafe_ptr()), field.byte_count(),
                     field.count())


struct H5adElement(Copyable, Movable):
    """One element to write: its key (its path in the file), its kind (encoding-type), its arrays by their dataset
    names ("" the element's own value; data / indices / indptr; codes / categories; values / mask; _index), a frame's
    column names, a sparse matrix's shape, a categorical's `ordered`, and the buffers this write made for it (a
    conversion's codes and categories, a dense X): the arrays point into them."""
    var key: String
    var kind: String
    var names: List[String]
    var parts: List[H5adArray]
    var columns: List[String]
    var shape: List[Int]
    var ordered: Bool
    var owned: List[List[UInt8]]

    def __init__(out self, var key: String, var kind: String):
        self.key = key^
        self.kind = kind^
        self.names = List[String]()
        self.parts = List[H5adArray]()
        self.columns = List[String]()
        self.shape = List[Int]()
        self.ordered = False
        self.owned = List[List[UInt8]]()

    def part(self, name: String) -> Int:
        for k in range(len(self.names)):  # small-loop(an element's arrays: at most three)
            if self.names[k] == name:
                return k
        return -1


def _texts(ref field: ResultArray) -> List[String]:
    """A TEXT field's values (a frame's column names, a RESULT's keys and kinds): once per field."""
    var out = List[String]()
    var start = 0
    for k in range(len(field.data)):  # small-loop(a few names' bytes)
        if field.data[k] == 0:
            var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](
                unsafe_from_address=Int(field.data.unsafe_ptr()) + start), length=k - start)
            out.append(String(StringSlice(unsafe_from_utf8=span)))
            start = k + 1
    return out^


def _i64_word(ref field: ResultArray, k: Int) -> Int:
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))[k])


def h5ad_elements_add(mut elements: List[H5adElement], keys: List[String], kinds: List[String],
                      ref arrays: List[ResultArray]) raises:
    """The elements `keys` / `kinds` names, their arrays BORROWED from `arrays` (read_h5ad's form: module note, THE
    INPUT; `arrays` must outlive the write). The fields are looked up by name in a dictionary made once."""
    var at = Dict[String, Int]()
    for f in range(len(arrays)):  # small-loop(the RESULT's fields, once per call)
        at[arrays[f].name.copy()] = f
    if len(keys) != len(kinds):
        raise Error("ValueError: write_h5ad: " + String(len(keys)) + " keys and " + String(len(kinds)) + " kinds")
    for e in range(len(keys)):  # driver-loop: over the elements (each its fields found by name)
        ref key = keys[e]
        ref kind = kinds[e]
        var el = H5adElement(key.copy(), kind.copy())
        if kind == "csr_matrix" or kind == "csc_matrix":
            var sparse: List[String] = [String("data"), String("indices"), String("indptr")]
            for k in range(3):  # small-loop(a sparse matrix's arrays)
                el.names.append(sparse[k].copy())
                el.parts.append(h5ad_array_of(arrays[_need(at, key + "." + sparse[k])]))
            ref s = arrays[_need(at, key + ".shape")]
            if s.count() != 2:
                raise Error("ValueError: write_h5ad: sparse matrix '" + key + "' has a shape of " + String(s.count())
                    + " values")
            el.shape.append(_i64_word(s, 0))
            el.shape.append(_i64_word(s, 1))
        elif kind == "categorical":
            el.names.append(String("codes"))
            el.parts.append(h5ad_array_of(arrays[_need(at, key + ".codes")]))
            el.names.append(String("categories"))
            el.parts.append(h5ad_array_of(arrays[_need(at, key + ".categories")]))
            if key + ".ordered" in at:
                el.ordered = _i64_word(arrays[at[key + ".ordered"]], 0) != 0
        elif kind == "nullable-integer" or kind == "nullable-boolean" or kind == "nullable-string-array":
            el.names.append(String("values"))
            el.parts.append(h5ad_array_of(arrays[_need(at, key)]))
            el.names.append(String("mask"))
            el.parts.append(h5ad_array_of(arrays[_need(at, key + ".mask")]))
            if el.parts[0].count != el.parts[1].count:
                raise Error("ValueError: write_h5ad: nullable array '" + key + "' has " + String(el.parts[0].count)
                    + " values and a mask of " + String(el.parts[1].count))
        elif kind == "dataframe":
            el.names.append(String("_index"))
            el.parts.append(h5ad_array_of(arrays[_need(at, key + ".index")]))
            if key + ".columns" in at:
                el.columns = _texts(arrays[at[key + ".columns"]])
            for c in range(len(el.columns)):  # small-loop(the frame's column names)
                if el.columns[c] == "_index":
                    raise Error("ValueError: write_h5ad: dataframe '" + key + "' has a column named '_index', the "
                        + "name of its index dataset")
        elif kind == "dict":
            pass
        elif kind == "array" or kind == "string-array" or kind == "numeric-scalar" or kind == "string":
            el.names.append(String(""))
            el.parts.append(h5ad_array_of(arrays[_need(at, key)]))
        else:
            raise Error("NotImplementedError: write_h5ad: element '" + key + "' has AnnData encoding-type '" + kind
                + "', which Mojolearn's .h5ad writer does not write")
        elements.append(el^)


def _need(at: Dict[String, Int], name: String) raises -> Int:
    if name not in at:
        raise Error("KeyError: write_h5ad: no field '" + name + "' for the element it belongs to")
    return at[name]


# ---- the options


struct H5adWriteOptions(Copyable, Movable):
    """AnnData.write_h5ad's options (module note, THE OPTIONS): `level` the gzip level (-1: no compression),
    `as_dense` the sparse matrices to write dense ('X', 'raw/X'), `convert` convert_strings_to_categoricals."""
    var level: Int
    var as_dense: List[String]
    var convert: Bool

    def __init__(out self):
        self.level = -1
        self.as_dense = List[String]()
        self.convert = True


def h5ad_compression_level(compression: String, given: Bool, opts: Int, opts_given: Bool) raises -> Int:
    """compression / compression_opts as h5py reads them (h5py/_hl/filters.py `fill_dcpl`, read for its words): None
    (-1), 'gzip' at level compression_opts (default 4, 0-9); compression_opts alone h5py's TypeError; 'lzf' refused
    (no encoder in the core); any other filter h5py's ValueError."""
    if not given:
        if opts_given:
            raise Error("TypeError: Compression method must be specified")
        return -1
    if compression == "gzip":
        var level = opts if opts_given else 4
        if level < 0 or level > 9:
            raise Error("ValueError: GZIP setting must be an integer from 0-9, not " + String(level))
        return level
    if compression == "lzf":
        raise Error("NotImplementedError: write_h5ad: compression='lzf' is not written by Mojolearn's HDF5 writer "
            + "(the core has no LZF encoder); pass compression='gzip' or None")
    raise Error("ValueError: Compression filter \"" + compression + "\" is unavailable")


def h5ad_as_dense(names: List[String]) raises -> List[String]:
    """as_dense in AnnData's words (anndata/_io/h5ad.py write_h5ad): 'raw.X' is 'raw/X'; any other name refused."""
    var out = List[String]()
    for k in range(len(names)):  # small-loop(as_dense: at most two names)
        var n = names[k].copy()
        if n == "raw.X":
            n = String("raw/X")
        if n != "X" and n != "raw/X":
            raise Error("NotImplementedError: Currently, only `X` and `raw/X` are supported values in `as_dense`")
        out.append(n^)
    return out^


# ---- the tree of groups


struct _Node(Copyable, Movable):
    """A group or dataset of the file: its name in its parent, its element (-1: a group no element names, a dict),
    and its children (node indexes)."""
    var name: String
    var path: String
    var element: Int
    var children: List[Int]

    def __init__(out self, var name: String, var path: String, element: Int):
        self.name = name^
        self.path = path^
        self.element = element
        self.children = List[Int]()


def _order(names: List[String]) -> List[Int]:
    """The indexes of `names` in byte order of the UTF-8 names (h5py's listing order; the reader's `_sorted`)."""
    var n = len(names)
    var order = List[Int](capacity=max(n, 1))
    for k in range(n):  # small-loop(a group's members)
        order.append(k)
    if n < 2:
        return order^
    var names_at = Int(names.unsafe_ptr())

    def less(a: Int, b: Int) {imm names_at} -> Bool:
        ref na = _STRP(unsafe_from_address=names_at)[a]
        ref nb = _STRP(unsafe_from_address=names_at)[b]
        return na < nb or (na == nb and a < b)

    sort(Span(unsafe_ptr=order.unsafe_ptr(), length=n), less)
    _ = names.unsafe_ptr()
    return order^


struct H5adWriter(Movable):
    """One write (module note): the elements, the tree, the file and its attribute strings."""
    var elements: List[H5adElement]
    var nodes: List[_Node]
    var file: H5WFile
    var level: Int

    def __init__(out self, var elements: List[H5adElement], level: Int):
        self.elements = elements^
        self.nodes = List[_Node]()
        self.file = H5WFile()
        self.level = level

    def tree(mut self) raises:
        """The groups of every element's path (a parent no element names: a dict group), node 0 the root."""
        self.nodes.append(_Node(String(""), String(""), -1))
        var at = Dict[String, Int]()
        at[String("")] = 0
        for e in range(len(self.elements)):  # driver-loop: over the elements (each its path's parts)
            var key = self.elements[e].key.copy()
            var parts = key.split("/")
            var path = String("")
            var parent = 0
            for k in range(len(parts)):  # small-loop(the path's parts: the file's nesting depth)
                var part = String(parts[k])
                if part.byte_length() == 0:
                    raise Error("ValueError: write_h5ad: element key '" + key + "' has an empty part")
                path = part.copy() if path.byte_length() == 0 else path + "/" + part
                if path in at:
                    parent = at[path]
                    continue
                var node = len(self.nodes)
                self.nodes.append(_Node(part^, path.copy(), -1))
                self.nodes[parent].children.append(node)
                at[path.copy()] = node
                parent = node
            if self.nodes[parent].element >= 0:
                raise Error("ValueError: write_h5ad: element '" + key + "' is given twice")
            self.nodes[parent].element = e

    def plan(mut self) raises:
        """Every attribute string of the file added once (module note: the shared collection), before any header."""
        var vocabulary: List[String] = [
            String("encoding-type"), String("encoding-version"), String("anndata"), String("raw"), String("dict"),
            String("dataframe"), String("csr_matrix"), String("csc_matrix"), String("categorical"),
            String("nullable-integer"), String("nullable-boolean"), String("nullable-string-array"), String("array"),
            String("string-array"), String("numeric-scalar"), String("string"), String("0.1.0"), String("0.2.0"),
            String("_index"),
        ]
        for k in range(len(vocabulary)):  # small-loop(the encodings' words)
            self.file.strings.add(vocabulary[k])
        for e in range(len(self.elements)):  # driver-loop: over the elements (a frame's column names)
            for c in range(len(self.elements[e].columns)):  # small-loop(the frame's column names)
                self.file.strings.add(self.elements[e].columns[c])
        h5w_attr_strings(self.file)

    def write_node(mut self, n: Int) raises -> Int:
        """Node `n` and everything under it (post-order: the children first, their addresses in its links); the
        address of its header."""
        var e = self.nodes[n].element
        if e >= 0 and self.elements[e].part("") >= 0:
            # an array element: one dataset (its view copied: a few words, never its bytes)
            var value = self.elements[e].parts[self.elements[e].part("")].copy()
            var element_kind = self.elements[e].kind.copy()
            if (element_kind == "string" or element_kind == "numeric-scalar") and value.count == 1:
                # a scalar element read back as a one-value array (the reader's TEXT field is rank 1): a scalar again
                value.scalar = True
                value.dims = List[Int]()
            return self.dataset(value, List[H5WAttr](), -1)
        var names = List[String]()
        var addresses = List[Int]()
        var attrs = List[H5WAttr]()
        var kind = String("dict")
        if n == 0:
            kind = String("anndata")
        elif e >= 0:
            kind = self.elements[e].kind.copy()
        if kind == "dict" and self.nodes[n].path == "raw":
            kind = String("raw")  # AnnData's raw group (read back as a dict, named or not)
        attrs.append(h5w_attr_text(String("encoding-type"), kind.copy()))
        var version = String("0.2.0") if (kind == "dataframe" or kind == "categorical") else String("0.1.0")
        attrs.append(h5w_attr_text(String("encoding-version"), version^))
        if e >= 0:
            # the element's words (its arrays' views: a few words each, never their bytes; not its owned buffers)
            var parts = self.elements[e].parts.copy()
            var part_names = self.elements[e].names.copy()
            if kind == "dataframe":
                var index = h5w_attr_text(String("_index"), String("_index"))
                attrs.append(index^)
                if len(self.elements[e].columns) > 0:
                    var order = H5WAttr(String("column-order"), H5WA_TEXTS)
                    order.texts = self.elements[e].columns.copy()
                    attrs.append(order^)
                else:
                    attrs.append(H5WAttr(String("column-order"), H5WA_EMPTY))
                names.append(String("_index"))
                addresses.append(self.dataset(parts[0], List[H5WAttr](), -1))
            elif kind == "csr_matrix" or kind == "csc_matrix":
                var shape = H5WAttr(String("shape"), H5WA_INTS)
                shape.ints = self.elements[e].shape.copy()
                attrs.append(shape^)
                for k in range(3):  # small-loop(data, indices, indptr)
                    names.append(part_names[k].copy())
                    addresses.append(self.plain(parts[k]))
            elif kind == "categorical":
                var ordered = H5WAttr(String("ordered"), H5WA_BOOL)
                ordered.ints.append(1 if self.elements[e].ordered else 0)
                attrs.append(ordered^)
                for k in range(2):  # small-loop(codes, categories)
                    names.append(part_names[k].copy())
                    addresses.append(self.dataset(parts[k], List[H5WAttr](), -1))
            elif kind == "nullable-integer" or kind == "nullable-boolean" or kind == "nullable-string-array":
                names.append(String("values"))
                addresses.append(self.dataset(parts[0], List[H5WAttr](), MEMBER_BOOL if kind == "nullable-boolean"
                                              else -1))
                names.append(String("mask"))
                addresses.append(self.dataset(parts[1], List[H5WAttr](), MEMBER_BOOL))
        for c in range(len(self.nodes[n].children)):  # driver-loop: over the group's member elements
            var child = self.nodes[n].children[c]
            names.append(self.nodes[child].name.copy())
            addresses.append(self.write_node(child))
        var order = _order(names)
        var sorted_names = List[String](capacity=len(names))
        var sorted_addresses = List[Int](capacity=len(names))
        for k in range(len(order)):  # small-loop(the group's members)
            if k > 0 and names[order[k]] == names[order[k - 1]]:
                raise Error("ValueError: write_h5ad: '" + self.nodes[n].path + "' holds two members named '"
                    + names[order[k]] + "'")
            sorted_names.append(names[order[k]].copy())
            sorted_addresses.append(addresses[order[k]])
        return h5w_group(self.file, sorted_names, sorted_addresses, attrs)

    def dataset(mut self, a: H5adArray, var attrs: List[H5WAttr], as_dtype: Int) raises -> Int:
        """An array element (or an element's part written through write_elem: codes, categories, values, mask, the
        index) with its encoding attributes; `as_dtype` MEMBER_BOOL writes one-byte values as h5py's bool."""
        var text = a.dtype == H5W_TEXT
        var kind = String("string") if (text and a.scalar) else (String("string-array") if text else (
            String("numeric-scalar") if a.scalar else String("array")))
        attrs.append(h5w_attr_text(String("encoding-type"), kind^))
        attrs.append(h5w_attr_text(String("encoding-version"), String("0.2.0")))
        return self.stored(a, attrs, as_dtype)

    def plain(mut self, a: H5adArray) raises -> Int:
        """A dataset with no attributes (a sparse matrix's data, indices, indptr)."""
        return self.stored(a, List[H5WAttr](), -1)

    def stored(mut self, a: H5adArray, attrs: List[H5WAttr], as_dtype: Int) raises -> Int:
        var dtype = a.dtype
        if as_dtype == MEMBER_BOOL:
            if member_dtype_bytes(dtype) != 1 and dtype != MEMBER_BOOL:
                raise Error("TypeError: write_h5ad: a mask or a nullable boolean's values are bool or uint8 0 / 1, got "
                    + "a dtype code " + String(dtype))
            dtype = MEMBER_BOOL
        if dtype == H5W_TEXT:
            var places = h5w_text_places(a.address, a.nbytes, a.count, "a string array")
            var records = h5w_strings(self.file, a.address, places[0], places[1], a.count)
            var d = H5WData(H5W_TEXT, a.dims.copy(), a.scalar, 0, len(records))
            d.own = True
            d.owned = records^
            return h5w_dataset(self.file, d, attrs, self.level)
        if h5w_item(dtype) == 0:
            raise Error("TypeError: write_h5ad: a dtype code " + String(dtype) + " is not written to an .h5ad file")
        var d = H5WData(dtype, a.dims.copy(), a.scalar, a.address, a.nbytes)
        return h5w_dataset(self.file, d, attrs, self.level)


# ---- convert_strings_to_categoricals (AnnData.strings_to_categoricals, on the file only)


def _is_frame_column(key: String) -> Bool:
    """A column of obs, var or raw/var: the keys AnnData's strings_to_categoricals walks."""
    var parts = key.split("/")
    if len(parts) == 2:
        return String(parts[0]) == "obs" or String(parts[0]) == "var"
    return len(parts) == 3 and String(parts[0]) == "raw" and String(parts[1]) == "var"


def _categorize(mut el: H5adElement) raises:
    """A string column whose values repeat, written as pandas' Categorical of it: categories its distinct values in
    sorted order (Python's str order: the UTF-8 bytes'), codes their positions, int8 / int16 / int32 / int64 by
    pandas' coerce_indexer_dtype (fewer than 127, 32767, 2147483647 categories). All distinct: left a string column
    (AnnData converts only when len(categories) < len(values)). One sort of the column's values; the codes found by
    one scan of the sorted order (each depends on the last); the codes and categories written in parallel."""
    ref a = el.parts[0]
    var n = a.count
    if n < 2:
        return
    var places = h5w_text_places(a.address, a.nbytes, n, el.key)
    var starts_at = Int(places[0].unsafe_ptr())
    var lengths_at = Int(places[1].unsafe_ptr())
    var base = a.address
    var order = List[Int](capacity=n)
    for k in range(n):  # driver-loop: over the values (the order's initial indexes)
        order.append(k)

    def less(x: Int, y: Int) {imm starts_at, imm lengths_at, imm base} -> Bool:
        var c = _compare(base, starts_at, lengths_at, x, y)
        return c < 0 or (c == 0 and x < y)

    sort(Span(unsafe_ptr=order.unsafe_ptr(), length=n), less)
    var codes = List[Int](length=n, fill=0)
    var firsts = List[Int]()
    for k in range(n):  # driver-loop: over the sorted values (a scan: each code depends on the last)
        var i = order[k]
        if k == 0 or _compare(base, starts_at, lengths_at, order[k - 1], i) != 0:
            firsts.append(i)
        codes[i] = len(firsts) - 1
    var m = len(firsts)
    if m >= n:
        _ = places[0].unsafe_ptr()
        return
    var code_dtype = MEMBER_I8 if m < 127 else (MEMBER_I16 if m < 32767 else (
        MEMBER_I32 if m < 2147483647 else MEMBER_I64))
    var item = member_dtype_bytes(code_dtype)
    var code_bytes = List[UInt8](length=max(n * item, 1), fill=UInt8(0))
    var cat_places = List[Int](length=m + 1, fill=0)
    for c in range(m):  # driver-loop: over the categories (a running sum of their bytes)
        cat_places[c + 1] = cat_places[c] + _IntP(unsafe_from_address=lengths_at)[firsts[c]] + 1
    var cat_bytes = List[UInt8](length=max(cat_places[m], 1), fill=UInt8(0))
    var codes_at = Int(codes.unsafe_ptr())
    var code_at = Int(code_bytes.unsafe_ptr())
    var firsts_at = Int(firsts.unsafe_ptr())
    var cat_places_at = Int(cat_places.unsafe_ptr())
    var cat_at = Int(cat_bytes.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n)
    var per = host_predict_chunk(n, tasks)

    def put_codes(worker: Int) {imm per, imm n, imm codes_at, imm code_at, imm item}:
        var begin = worker * per
        var end = min(begin + per, n)
        for i in range(begin, end):
            var v = _IntP(unsafe_from_address=codes_at)[i]
            var d = H5U8P(unsafe_from_address=code_at + i * item)
            for j in range(item):  # small-loop(one code's bytes, little-endian)
                d[j] = UInt8((v >> (8 * j)) & 255)

    host_parallelize(put_codes, tasks)
    var ctasks = host_predict_task_count_work(m, cat_places[m])
    var cper = host_predict_chunk(m, ctasks)

    def put_categories(worker: Int) {imm cper, imm m, imm firsts_at, imm cat_places_at, imm cat_at, imm base,
                                     imm starts_at, imm lengths_at}:
        var begin = worker * cper
        var end = min(begin + cper, m)
        for c in range(begin, end):
            var i = _IntP(unsafe_from_address=firsts_at)[c]
            var len_i = _IntP(unsafe_from_address=lengths_at)[i]
            if len_i > 0:
                unsafe_memcpy(dest=H5U8P(unsafe_from_address=cat_at + _IntP(unsafe_from_address=cat_places_at)[c]),
                              src=H5U8P(unsafe_from_address=base + _IntP(unsafe_from_address=starts_at)[i]),
                              count=len_i)

    host_parallelize(put_categories, ctasks)
    _ = places[0].unsafe_ptr()
    _ = places[1].unsafe_ptr()
    _ = codes.unsafe_ptr()
    _ = firsts.unsafe_ptr()
    _ = cat_places.unsafe_ptr()
    var dims = a.dims.copy()
    var codes_view = H5adArray(code_dtype, dims^, False, Int(code_bytes.unsafe_ptr()), n * item, n)
    var cat_dims: List[Int] = [m]
    var cats_view = H5adArray(H5W_TEXT, cat_dims^, False, Int(cat_bytes.unsafe_ptr()), cat_places[m], m)
    el.owned.append(code_bytes^)  # the heap blocks the views name: moved, never reallocated
    el.owned.append(cat_bytes^)
    el.kind = String("categorical")
    el.names = List[String]()
    el.names.append(String("codes"))
    el.names.append(String("categories"))
    el.parts = List[H5adArray]()
    el.parts.append(codes_view^)
    el.parts.append(cats_view^)
    el.ordered = False


@always_inline
def _compare(base: Int, starts_at: Int, lengths_at: Int, x: Int, y: Int) -> Int:
    """Byte order of values x and y (-1, 0, 1)."""
    var lx = _IntP(unsafe_from_address=lengths_at)[x]
    var ly = _IntP(unsafe_from_address=lengths_at)[y]
    var px = H5U8P(unsafe_from_address=base + _IntP(unsafe_from_address=starts_at)[x])
    var py = H5U8P(unsafe_from_address=base + _IntP(unsafe_from_address=starts_at)[y])
    for j in range(min(lx, ly)):  # small-loop(one value's bytes)
        if px[j] != py[j]:
            return -1 if px[j] < py[j] else 1
    return -1 if lx < ly else (1 if lx > ly else 0)


def _convert_strings(mut elements: List[H5adElement]) raises:
    """convert_strings_to_categoricals: every string column of obs, var and raw/var (module note), the columns in
    parallel (independent units), each by `_categorize`."""
    var which = List[Int]()
    for e in range(len(elements)):  # driver-loop: over the elements (the frame columns that hold strings)
        ref el = elements[e]
        if (el.kind == "string-array" or el.kind == "array") and _is_frame_column(el.key) and len(el.parts) == 1 and (
                el.parts[0].dtype == H5W_TEXT and not el.parts[0].scalar and len(el.parts[0].dims) == 1):
            which.append(e)
    var n = len(which)
    if n == 0:
        return
    var errors = List[String](length=n, fill=String(""))
    var elements_at = Int(elements.unsafe_ptr())
    var which_at = Int(which.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def column(k: Int) {imm elements_at, imm which_at, imm errors_at}:
        ref el = MutPointer[H5adElement, MutUntrackedOrigin](unsafe_from_address=elements_at)[
            _IntP(unsafe_from_address=which_at)[k]]
        try:
            _categorize(el)
        except error:
            _STRP(unsafe_from_address=errors_at)[k] = String(error)

    host_parallelize(column, n)
    _ = which.unsafe_ptr()
    _ = elements.unsafe_ptr()
    for k in range(n):  # small-loop(the columns, the first refusal)
        if errors[k].byte_length() > 0:
            raise Error(errors[k].copy())


# ---- as_dense


@always_inline
def _index_at(address: Int, dtype: Int, k: Int) -> Int:
    """Integer k of an index array of any integer dtype."""
    if dtype == MEMBER_I64 or dtype == MEMBER_U64:
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[k])
    if dtype == MEMBER_I32:
        return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[k])
    if dtype == MEMBER_U32:
        return Int(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)[k])
    if dtype == MEMBER_I16:
        return Int(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=address)[k])
    if dtype == MEMBER_U16:
        return Int(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=address)[k])
    if dtype == MEMBER_I8:
        return Int(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=address)[k])
    return Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[k])


def _densify(mut el: H5adElement) raises:
    """A CSR / CSC matrix as the dense array scipy's toarray gives (duplicate entries summed; float32, float64, int32
    and int64 data), the rows (CSR) or columns (CSC) filled in parallel: each owns its own elements of the output.
    An index outside the shape is refused."""
    var rows = el.shape[0]
    var cols = el.shape[1]
    var csr = el.kind == "csr_matrix"
    ref data = el.parts[0]
    ref indices = el.parts[1]
    ref indptr = el.parts[2]
    var dtype = data.dtype
    if dtype != MEMBER_F32 and dtype != MEMBER_F64 and dtype != MEMBER_I32 and dtype != MEMBER_I64:
        raise Error("TypeError: write_h5ad: as_dense writes float32, float64, int32 or int64 data; '" + el.key
            + "' holds a dtype code " + String(dtype))
    var major = rows if csr else cols
    if indptr.count != major + 1:
        raise Error("ValueError: write_h5ad: '" + el.key + "' has an indptr of " + String(indptr.count)
            + " values for " + String(major) + " " + ("rows" if csr else "columns"))
    var item = member_dtype_bytes(dtype)
    var dense = List[UInt8](length=max(rows * cols * item, 1), fill=UInt8(0))
    var dst = Int(dense.unsafe_ptr())
    var src = data.address
    var ia = indices.address
    var idt = indices.dtype
    var pa = indptr.address
    var pdt = indptr.dtype
    var nnz = data.count
    var bad = List[Int](length=1, fill=-1)
    var bad_at = Int(bad.unsafe_ptr())
    var minor = cols if csr else rows
    var tasks = host_predict_task_count_work(major, nnz + major)
    var per = host_predict_chunk(major, tasks)

    def fill(worker: Int) {imm per, imm major, imm minor, imm csr, imm cols, imm dst, imm src, imm ia, imm idt, imm pa,
                           imm pdt, imm nnz, imm dtype, imm bad_at}:
        var begin = worker * per
        var end = min(begin + per, major)
        for r in range(begin, end):
            var lo = _index_at(pa, pdt, r)
            var hi = _index_at(pa, pdt, r + 1)
            if lo < 0 or hi > nnz or lo > hi:
                _IntP(unsafe_from_address=bad_at)[0] = r
                continue
            for j in range(lo, hi):
                var c = _index_at(ia, idt, j)
                if c < 0 or c >= minor:
                    _IntP(unsafe_from_address=bad_at)[0] = r
                    continue
                var at = r * cols + c if csr else c * cols + r
                if dtype == MEMBER_F32:
                    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)[at] += MutPointer[
                        Float32, MutUntrackedOrigin](unsafe_from_address=src)[j]
                elif dtype == MEMBER_F64:
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[at] += MutPointer[
                        Float64, MutUntrackedOrigin](unsafe_from_address=src)[j]
                elif dtype == MEMBER_I32:
                    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)[at] += MutPointer[
                        Int32, MutUntrackedOrigin](unsafe_from_address=src)[j]
                else:
                    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)[at] += MutPointer[
                        Int64, MutUntrackedOrigin](unsafe_from_address=src)[j]

    host_parallelize(fill, tasks)
    _ = dense.unsafe_ptr()
    if bad[0] >= 0:
        raise Error("ValueError: write_h5ad: '" + el.key + "' has an index outside its shape (" + String(rows) + ", "
            + String(cols) + ") at " + ("row " if csr else "column ") + String(bad[0]))
    var dims: List[Int] = [rows, cols]
    var view = H5adArray(dtype, dims^, False, Int(dense.unsafe_ptr()), rows * cols * item, rows * cols)
    el.owned.append(dense^)
    el.kind = String("array")
    el.names = List[String]()
    el.names.append(String(""))
    el.parts = List[H5adArray]()
    el.parts.append(view^)
    el.shape = List[Int]()


# ---- the write


def h5ad_write(path: String, var elements: List[H5adElement], options: H5adWriteOptions) raises:
    """The .h5ad file of `elements` at `path` (module note): as_dense, then the string conversion (when asked), the
    tree, the attribute strings, every node post-order, the superblock, then one gather write. The arrays the
    elements borrow must live until this returns."""
    for k in range(len(options.as_dense)):  # small-loop(as_dense: at most two names)
        var found = False
        for e in range(len(elements)):  # driver-loop: over the elements (the one named)
            if elements[e].key == options.as_dense[k]:
                found = True
                if elements[e].kind == "csr_matrix" or elements[e].kind == "csc_matrix":
                    _densify(elements[e])
        if not found and options.as_dense[k] == "raw/X":
            raise Error("ValueError: Cannot specify writing `raw/X` to dense if it doesn’t exist.")
    if options.convert:
        _convert_strings(elements)
    var w = H5adWriter(elements^, options.level)
    w.tree()
    w.plan()
    var root = w.write_node(0)
    h5w_finish(w.file, root)
    h5w_write(path, w.file)
    _ = len(w.elements)  # the elements' own buffers (a conversion's, a dense X) named past the write
