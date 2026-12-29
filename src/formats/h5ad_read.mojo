# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN ANNDATA .h5ad FILE, READ IN CORE (lane hdf5, 2026-12-07; brief item 3): every language reads an .h5ad file's
elements through the one C library, with no Python library (the old package left the file to anndata's own reader;
core/schema/adapters/anndata.json names the slots the framework adapters map). On core/hdf5_*.mojo.

THE ELEMENTS (AnnData's on-disk format, its `encoding-type` attributes; anndata 0.7 and later, and the older forms
named below). An element's KEY is its path in the file ("X", "obs", "obs/cell_type", "obsm/X_pca", "layers/counts",
"uns/neighbors/params/n_neighbors", "raw/X"). Each element read adds its key to the RESULT's `keys` and its kind to
`kinds` (its encoding-type; "array" for a dataset that names none), and its values as RESULT fields named by the key:
  array, string-array, numeric-scalar, string   the dataset as field KEY: numbers in the file's own width (THE
                    WIDTHS below), the dataset's shape (a scalar rank 0); strings as a TEXT field (one value per
                    element, C order; a string array's shape is its element count)
  csr_matrix, csc_matrix   KEY.data (its own width), KEY.indices and KEY.indptr (each int32 or int64: THE WIDTHS),
                    KEY.shape (int64, 2: the `shape` attribute); the older h5sparse form (attributes h5sparse_format /
                    h5sparse_shape) the same way, its kind "csr_matrix" / "csc_matrix"
  categorical       KEY.codes (a signed integer as stored: THE WIDTHS; -1 a missing value), KEY.categories (TEXT or
                    numbers), KEY.ordered (int64 scalar 0 / 1)
  nullable-integer, nullable-boolean, nullable-string-array   KEY (the values) and KEY.mask (uint8)
  dataframe         KEY.index (the `_index` attribute's dataset: TEXT or numbers; or, as anndata with pandas 3 writes
                    a str index, the `values` of its nullable-string-array group, a missing name refused), KEY.columns
                    (TEXT: the `column-order` attribute), then each column in that order as its own element
                    KEY/<column>
  dict (and the file's root, "raw")   kind "dict", then each member in name order as its own element
  a compound dataset (AnnData before 0.7 wrote obs / var as one): kind "dataframe", KEY.index from its member
                    "index", KEY.columns its other members, each member as the element KEY/<member> (its codes as
                    stored: the old form kept categories in uns, read as their own elements)
THE WIDTHS (lane w675; anndata's own reader, _io/specs/methods.py read_sparse / read_array, read never imported: h5py
hands back each dataset's stored dtype, so a file's round trip keeps every integer width; before, indices, indptr and
codes were widened to int64 and int8 / int16 / uint16 to int32, so write_h5ad then read_h5ad of int32 indices gave
int64 ones). Each dataset is read ONCE straight into a buffer of the word chosen for it, once per dataset
(formats/hdf5_data.mojo h5_numbers_into: a contiguous little-endian dataset in its own word is one memcpy):
  numbers           their own word: float16, float32, float64, int8, int16, int32, int64, uint8 (h5py's bool:
                    MEMBER_BOOL), uint16, uint32, uint64; an integer of another byte width the smallest of int32 /
                    int64 holding it
  indices, indptr   int32 and int64 as stored (the widths SingleCellData.set and every sparse admission take); any other
                    stored integer (other writers': int8, uint8, int16, uint16 -> int32; uint32, uint64 -> int64) the
                    smallest of int32 / int64 that holds every value exactly; floating-point refused by name; a
                    uint64 dataset holding a value past 2**63 - 1 (here as for the codes) refused by name (lane
                    w675a: it would read negative; no array is addressed past int64)
  codes             int8, int16, int32, int64 as stored (the codes SingleCellData.set takes); an unsigned one (other
                    writers') the smallest signed word holding it (uint8 -> int16, uint16 -> int32, uint32 / uint64 ->
                    int64); floating-point refused by name
  shape             the attribute's two values as int64 (a container's shape words), unchanged
AnnData 0.7's frames (dataframe 0.1.0) keep a categorical column's codes as a dataset whose attribute `categories` is an
HDF5 object reference to its categories (`_legacy_categorical`): kind "categorical", the fields a categorical group gives.
LINKS: an element, or a member dataset of one, that is a soft or an external link is what the link leads to
(formats/hdf5_read.mojo `h5_find`), as h5py reads it; a link to nothing is h5py's KeyError. An external link names a file
beside this one or below its directory: h5py opens any path a file names, and here that is refused. A link back to a group
that holds it, in this file or through others, is refused, as are more than H5AD_MAX_DEPTH groups one inside the other and
links that lead to more elements than the files have bytes.
REFUSED, as AnnData refuses it: awkward-array (AnnData reads it with the awkward package, which it does not install; no
array of a C interface holds one), an encoding-type AnnData registers no reader for, a dataset of a datatype the HDF5
reader refuses, variable-length sequences of numbers (AnnData writes none), a key the file does not hold (h5py's
KeyError).

THE REQUEST: `keys` None reads every element of the file (the root's members in name order, each in full); a list of
keys reads those elements (each in full: a dataframe with its columns, a dict with its members).

CARE: the file is read from disk ONCE per call (core/hdf5_file.mojo h5_open) and every element is decoded once,
straight into its field: numbers converted in parallel, strings placed in parallel, a chunked dataset's chunks
inflated in parallel. Nothing is kept between calls. State: none.

THE READ'S ANSWER (lane w630, task L7 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 3: read_h5ad
returns the native AnnData-compatible container). `h5ad_read` answers the H5adRead itself: `keys` / `kinds` (each
element read, in order), `r.fields` (every element's fields, named as above, in the order read) and `starts` (the
index in `r.fields` of each element's first field: an element's fields are `r.fields[starts[i] : starts[i + 1]]`, in
the order its kind lists them above). formats/single_cell_data.mojo `scd_from_h5ad` MOVES those fields into the
container's elements by position (no copy, no lookup by name). A bool dataset (h5py's FALSE / TRUE enumeration) is
its field in MEMBER_BOOL (16, the same one-byte words it had as uint8), so the container keeps a bool column bool
and a write gives the file back with its datatype. (Deleted with the move: `H5adRead.finish`, the mint of the RESULT
of fields by element path that read_h5ad answered before; its one caller was this file's `h5ad_read`.)"""
from core.fn_entry_kit import FnResult, FN_F32, FN_F64, FN_I32, FN_I64, FN_U8, FN_U32, FN_TEXT
from core.member_dtypes import MEMBER_BOOL, MEMBER_F16, MEMBER_I8, MEMBER_I16, MEMBER_U16, MEMBER_U64
from core.result_store import ResultArray
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from formats.hdf5_file import H5File, H5_UNDEF, h5_open, H5T_COMPOUND, H5T_STRING, H5T_VLEN, H5T_REFERENCE
from formats.hdf5_read import (
    H5Object, H5Attr, H5Link, H5_MAX_LINKS, h5_object, h5_root, h5_find, h5_parts, h5_link_index, h5_links, h5_attributes,
    h5_find_attr,
)
from formats.hdf5_data import (
    H5Data, h5_read_data, h5_attr_data, h5_numbers_into, h5_text_bytes, h5_texts, h5_f64_values, h5_natural,
    h5_is_text, h5_is_bool,
)


def _attr_text(f: H5File, attrs: List[H5Attr], name: String) raises -> String:
    """A string attribute's (first) value; "" when the object has no such attribute."""
    var k = h5_find_attr(attrs, name)
    if k < 0:
        return String("")
    var d = h5_attr_data(f, attrs[k])
    if not h5_is_text(f, attrs[k].type_index):
        return String("")
    var texts = h5_texts(f, d, attrs[k].type_index)
    return texts[0].copy() if len(texts) > 0 else String("")


def _attr_texts(f: H5File, attrs: List[H5Attr], name: String) raises -> List[String]:
    """A string array attribute's values (an empty numeric array, as anndata writes an empty column-order: none)."""
    var k = h5_find_attr(attrs, name)
    if k < 0:
        return List[String]()
    var d = h5_attr_data(f, attrs[k])
    if not h5_is_text(f, attrs[k].type_index):
        return List[String]()
    return h5_texts(f, d, attrs[k].type_index)


def _attr_numbers(f: H5File, attrs: List[H5Attr], name: String) raises -> List[Float64]:
    var k = h5_find_attr(attrs, name)
    if k < 0:
        return List[Float64]()
    var d = h5_attr_data(f, attrs[k])
    return h5_f64_values(f, d, attrs[k].type_index)


def _child(path: String, name: String) -> String:
    if path.byte_length() == 0:
        return name.copy()
    return path + "/" + name


struct H5adRead(Movable):
    """One call's read (module note, THE READ'S ANSWER): every element's key and kind, and its fields, added by name
    (core/fn_entry_kit.mojo FnResult.named) in the order read; `starts[i]` the index of element i's first field."""
    var r: FnResult
    var keys: List[String]
    var kinds: List[String]
    var starts: List[Int]
    var trail: List[Int]  # audit-dist: the object headers of the element being read and its ancestors (cycle guard)
    var within: List[Int]  # the file each of them is in, by its place in `paths`
    var paths: List[String]  # the files met: the one asked for and those external links name
    var file: Int  # the one being read
    var files: Int  # the external links the element being read lies behind
    var visits: Int  # the elements read, each time a link leads to one
    var held: Int  # the bytes of the files met

    def __init__(out self):
        self.r = FnResult(List[String](), List[Int]())
        self.keys = List[String]()
        self.kinds = List[String]()
        self.starts = List[Int]()
        self.trail = List[Int]()
        self.within = List[Int]()
        self.paths = List[String]()
        self.file = 0
        self.files = 0
        self.visits = 0
        self.held = 0

    def enter(mut self, f: H5File):
        """`f` is the file read from here on (once per file opened)."""
        for k in range(len(self.paths)):  # small-loop(the files met)
            if self.paths[k] == f.path:
                self.file = k
                return
        self.file = len(self.paths)
        self.paths.append(f.path.copy())
        self.held += len(f.data)

    def element(mut self, var key: String, var kind: String):
        """One more element: its fields are the ones added from here to the next element's (once per element)."""
        self.keys.append(key^)
        self.kinds.append(kind^)
        self.starts.append(len(self.r.fields))

    def text_field(mut self, var name: String, var bytes: List[UInt8], count: Int):
        var which = self.r.named(name.copy(), FN_TEXT)
        var field = ResultArray(name^, FN_TEXT, 1, count, 0, bytes^)
        self.r.fields.append(field^)
        self.r.taken[which] = True

    def mark_bool(mut self, f: H5File, type_index: Int):
        """The field just added is h5py's bool (module note): its dtype word MEMBER_BOOL, its bytes unchanged. Once
        per numeric dataset (one compare of the datatype's class, a two-name test for an enumeration)."""
        if len(self.r.fields) > 0 and h5_is_bool(f, type_index):
            self.r.fields[len(self.r.fields) - 1].dtype = MEMBER_BOOL


#: the groups an element may lie in, one inside the other: the read calls itself once a level, and a file's nesting must not
#: use up the stack (anndata's own recursion ends at Python's limit)
comptime H5AD_MAX_DEPTH = 64

#: How a dataset's numbers are worded (module note, THE WIDTHS; lane w675): as stored, as a sparse matrix's index (int32
#: or int64), as a categorical's codes (a signed integer).
comptime _AS_STORED = 0
comptime _AS_INDEX = 1
comptime _AS_CODES = 2


def _word(f: H5File, type_index: Int, rule: Int, name: String) raises -> Int:
    """The word a numeric dataset is read into (module note, THE WIDTHS): its own (h5_natural), or for an index / the
    codes the smallest admitted word that holds every stored value exactly. Once per dataset, never per element."""
    var code = h5_natural(f, type_index)
    if rule == _AS_STORED or code < 0:
        return code
    if code == FN_F32 or code == FN_F64 or code == MEMBER_F16:
        raise Error("TypeError: " + f.path + ": '" + name + "' holds floating-point numbers; " + (
            String("a sparse matrix's indices and indptr") if rule == _AS_INDEX else String("a categorical's codes"))
            + " are integers")
    if rule == _AS_INDEX:
        if code == FN_I32 or code == FN_I64:
            return code
        if code == FN_U32 or code == MEMBER_U64:
            return FN_I64  # (uint64: its eight bytes, then `_past_int64` refuses a value past 2**63 - 1 by name)
        return FN_I32  # int8, uint8, int16, uint16
    if code == MEMBER_I8 or code == MEMBER_I16 or code == FN_I32 or code == FN_I64:
        return code
    if code == FN_U8:
        return MEMBER_I16
    if code == MEMBER_U16:
        return FN_I32
    return FN_I64  # uint32, uint64


def _values(mut out: H5adRead, f: H5File, d: H5Data, type_index: Int, name: String, rule: Int) raises:
    """One dataset's (or member's) elements as the field `name` (module note, array; `rule` THE WIDTHS)."""
    if h5_is_text(f, type_index):
        var bytes = h5_text_bytes(f, d, type_index, f.types[type_index].size, 0, name)
        out.text_field(name.copy(), bytes^, d.count)
        return
    var code = _word(f, type_index, rule, name)
    if code < 0:
        var t = f.types[type_index].cls
        raise Error("NotImplementedError: " + f.path + ": element '" + name + "' holds " + (
            String("variable-length sequences (a ragged array)") if t == H5T_VLEN else String(
            "elements of HDF5 datatype class " + String(t))) + ", which Mojolearn's .h5ad reader does not read")
    var which = out.r.named(name.copy(), code)
    var dst = out.r.alloc(which, d.dims)
    h5_numbers_into(f, d, type_index, f.types[type_index].size, 0, dst, code)
    if code == FN_U8:
        out.mark_bool(f, type_index)
    if rule != _AS_STORED and code == FN_I64 and h5_natural(f, type_index) == MEMBER_U64:
        _past_int64(f, dst, d.count, name, rule)


def _past_int64(f: H5File, dst: Int, n: Int, name: String, rule: Int) raises:
    """Refuse an index, pointer or codes dataset stored as uint64 that holds a value past 2**63 - 1 (lane w675a: its
    eight bytes were placed as int64, where such a value would read negative: a silent wrong value). No array here is
    addressed past int64, so the file is refused by the dataset's name. One parallel pass over the n words, only for a
    uint64 dataset read under the index or codes rule (any other dataset never comes here)."""
    if n <= 0:
        return
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var flags = List[UInt8](length=max(tasks, 1), fill=UInt8(0))
    var flag_at = Int(flags.unsafe_ptr())

    def task(worker: Int) {imm chunk, imm n, imm dst, imm flag_at}:
        var begin = worker * chunk
        var end = min(begin + chunk, n)
        var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        var negative = False
        for i in range(begin, end):
            if p[unsafe_offset=i] < 0:
                negative = True
        if negative:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=flag_at)[unsafe_offset=worker] = UInt8(1)

    host_parallelize(task, tasks)
    for k in range(tasks):  # small-loop(the workers' flags)
        if flags[k] != 0:
            raise Error("ValueError: " + f.path + ": '" + name + "' is stored as uint64 and holds a value past 2**63 - 1, "
                + "which " + (String("a sparse matrix's index or pointer") if rule == _AS_INDEX else String(
                "a categorical's code")) + " cannot be (no array is addressed past int64)")


def _missing(path: String) -> Error:
    return Error("KeyError: \"Unable to synchronously open object (object '" + path + "' doesn't exist)\"")


def _found(links: List[H5Link], name: String, path: String) raises -> Int:
    """A group member's place in the group's links, listed once."""
    var k = h5_link_index(links, name)
    if k < 0:
        raise _missing(path)
    return k


def _member(links: List[H5Link], name: String, path: String) raises -> Int:
    """A group member's object header."""
    return links[_found(links, name, path)].addr


def _followed(mut f: H5File, group: Int, name: String, path: String, mut other: Optional[H5File]) raises -> Int:
    """The object header the link `name` of the group at `group` leads to, in `other` where that is another file."""
    var parts: List[String] = [name.copy()]
    var addr = h5_find(f, group, parts^, other)
    if addr == H5_UNDEF:
        raise _missing(path)
    return addr


def _dataset(mut f: H5File, mut out: H5adRead, links: List[H5Link], key: String, member: String, name: String,
             rule: Int) raises:
    """The group element `key`'s member dataset `member` as the field `name` (`rule` THE WIDTHS)."""
    var path = _child(key, member)
    var k = _found(links, member, path)
    if links[k].kind != 0:
        var other: Optional[H5File] = None
        var addr = _followed(f, links[k].group, member, path, other)
        var direct: List[H5Link] = [H5Link(member.copy(), addr, 0, addr)]
        if other:
            _dataset(other.value(), out, direct, key, member, name, rule)
        else:
            _dataset(f, out, direct, key, member, name, rule)
        return
    var o = h5_object(f, links[k].addr)
    var d = h5_read_data(f, o, path)
    _values(out, f, d, o.type_index, name, rule)


def _index(mut f: H5File, mut out: H5adRead, links: List[H5Link], key: String, index: String) raises:
    """The frame `key`'s index, its member `index`, as the field KEY.index. A dataset is read as before (one test of the
    object already parsed). Lane w855: anndata writes the index as its pandas array (_io/specs/methods.py
    `_prepare_dataframe`, `write_nullable`), so with pandas 3, whose text index is a `str` array, `_index` is a
    nullable-string-array GROUP of `values` and `mask`; it was refused as "not a dataset". Once per frame."""
    var path = _child(key, index)
    var k = _found(links, index, path)
    if links[k].kind != 0:
        var other: Optional[H5File] = None
        var addr = _followed(f, links[k].group, index, path, other)
        var direct: List[H5Link] = [H5Link(index.copy(), addr, 0, addr)]
        if other:
            _index(other.value(), out, direct, key, index)
        else:
            _index(f, out, direct, key, index)
        return
    var o = h5_object(f, links[k].addr)
    if o.is_dataset():
        var d = h5_read_data(f, o, path)
        _values(out, f, d, o.type_index, key + ".index", _AS_STORED)
        return
    var attrs = h5_attributes(f, o)
    var enc = _attr_text(f, attrs, "encoding-type")
    if enc != "nullable-string-array" and enc != "nullable-integer" and enc != "nullable-boolean":
        raise _refuse(f, path, enc)
    var parts = h5_links(f, o)
    var mask_path = _child(path, "mask")
    var mask = h5_object(f, _member(parts, "mask", mask_path))
    var marked = h5_read_data(f, mask, mask_path)
    _none_missing(f, h5_f64_values(f, marked, mask.type_index), path)
    _dataset(f, out, parts, path, "values", key + ".index", _AS_STORED)


def _none_missing(f: H5File, missing: List[Float64], path: String) raises:
    """Refuse a frame's index whose mask marks a value missing: the container's index holds a name for every row, and the
    file's placeholder ("" or 0) would pass as one. One parallel pass, only for an index stored with a mask."""
    var n = len(missing)
    if n <= 0:
        return
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var marks = List[UInt8](length=max(tasks, 1), fill=UInt8(0))

    def task(worker: Int) {mut marks, imm missing, imm chunk, imm n}:
        var found = False
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):  # this worker's rows
            if missing[i] != 0.0:
                found = True
        if found:
            marks[worker] = UInt8(1)

    host_parallelize(task, tasks)
    for k in range(tasks):  # small-loop(the workers' marks)
        if marks[k] != 0:
            raise Error("ValueError: " + f.path + ": the index '" + path + "' has a missing value; a frame's index "
                + "holds a value for every row")


def h5ad_element(mut f: H5File, mut out: H5adRead, key: String) raises:
    """The element at `key` with everything under it (module note, THE ELEMENTS): its path resolved once."""
    var other: Optional[H5File] = None
    var addr = h5_find(f, f.root, h5_parts(key), other)
    if addr == H5_UNDEF:
        raise _missing(key)
    out.enter(f)
    if other:
        out.enter(other.value())
        _element_at(other.value(), out, key, addr)
    else:
        _element_at(f, out, key, addr)


def _ordered(mut out: H5adRead, f: H5File, attrs: List[H5Attr], key: String) raises:
    """A categorical's field KEY.ordered, from the attribute `ordered` of `attrs` (without it: not ordered)."""
    var ordered = _attr_numbers(f, attrs, "ordered")
    var which = out.r.named(key + ".ordered", FN_I64)
    var dims = List[Int]()
    var dst = out.r.alloc(which, dims)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=0] = Int64(
        1 if len(ordered) > 0 and ordered[0] != 0.0 else 0)


def _legacy_categorical(mut f: H5File, mut out: H5adRead, o: H5Object, categories: H5Attr, key: String) raises:
    """A column of AnnData 0.7 whose codes are the dataset `o` and whose `categories` attribute is an HDF5 object reference
    to the dataset of its categories (anndata/_io/specs/methods.py read_series): the element a categorical group gives.
    `ordered` is an attribute of the categories."""
    var at = h5_attr_data(f, categories).at
    var addr = f.address(at)
    var path = "the categories of '" + key + "'"
    if addr == H5_UNDEF or addr == f.base:  # (a reference never set is 0)
        raise Error("ValueError: Unable to dereference object: " + f.path + ": " + path + " are a reference to nothing")
    out.element(key.copy(), String("categorical"))
    var codes = h5_read_data(f, o, key)
    _values(out, f, codes, o.type_index, key + ".codes", _AS_CODES)
    var c = h5_object(f, addr)
    var texts = h5_read_data(f, c, path)
    _values(out, f, texts, c.type_index, key + ".categories", _AS_STORED)
    var attrs = h5_attributes(f, c)
    _ordered(out, f, attrs, key)


def _element_at(mut f: H5File, mut out: H5adRead, key: String, addr: Int) raises:
    """The element at `key` whose object header is at `addr`: the header parsed once, a group's links listed once,
    each member reached through them (no path walked again). audit-dist (2026-12-07): a hard link back to a group on
    the element's own path recursed without end (a stack overflow); it is refused by name (`out.trail` holds the
    groups whose members are being read). An object reached by two separate paths (two hard links to one dataset)
    is read under each, as h5py lists it."""
    for k in range(len(out.trail)):  # small-loop(the element's ancestors: the file's nesting depth)
        if out.trail[k] == addr and out.within[k] == out.file:
            raise Error("ValueError: " + f.path + ": '" + key + "' is a link back to a group that holds it (a "
                + "cycle), which Mojolearn's .h5ad reader does not follow")
    if len(out.trail) >= H5AD_MAX_DEPTH:
        raise Error("ValueError: " + f.path + ": '" + key + "' lies in " + String(len(out.trail)) + " groups one inside the "
            + "other; Mojolearn's .h5ad reader reads " + String(H5AD_MAX_DEPTH))
    # an object takes bytes of its file, so links that lead to the same few again and again are met here (thirty groups of two
    # links to the next are 2^30 elements)
    out.visits += 1
    if out.visits > out.held:
        raise Error("ValueError: " + f.path + ": its links lead to more elements than its " + String(out.held)
            + " bytes hold")
    var o = H5Object(addr)
    if key.byte_length() == 0:
        o = h5_root(f)  # the root: a version 0 / 1 superblock's cached symbol table when its header names none
    else:
        o = h5_object(f, addr)
    var attrs = h5_attributes(f, o)
    var enc = _attr_text(f, attrs, "encoding-type")
    if o.is_dataset():
        if f.types[o.type_index].cls == H5T_COMPOUND:
            _legacy_frame(f, out, o, key)
            return
        var cat = h5_find_attr(attrs, "categories")
        if cat >= 0 and attrs[cat].type_index < 0:
            raise Error(attrs[cat].refusal.copy())
        if cat >= 0 and f.types[attrs[cat].type_index].cls == H5T_REFERENCE and attrs[cat].space.count() == 1:
            _legacy_categorical(f, out, o, attrs[cat], key)
            return
        if not (enc.byte_length() == 0 or enc == "array" or enc == "string-array" or enc == "numeric-scalar"
                or enc == "string"):
            raise _refuse(f, key, enc)
        out.element(key.copy(), enc.copy() if enc.byte_length() > 0 else String("array"))
        var d = h5_read_data(f, o, key)
        _values(out, f, d, o.type_index, key, _AS_STORED)
        return
    var legacy = _attr_text(f, attrs, "h5sparse_format")
    var links = h5_links(f, o)
    if enc == "csr_matrix" or enc == "csc_matrix" or legacy == "csr" or legacy == "csc":
        var kind = enc.copy() if enc.byte_length() > 0 else legacy + "_matrix"
        out.element(key.copy(), kind^)
        var shape = _attr_numbers(f, attrs, "shape" if enc.byte_length() > 0 else "h5sparse_shape")
        if len(shape) != 2:
            raise Error("ValueError: " + f.path + ": sparse matrix '" + key + "' has no two-value shape attribute")
        _dataset(f, out, links, key, "data", key + ".data", _AS_STORED)
        _dataset(f, out, links, key, "indices", key + ".indices", _AS_INDEX)
        _dataset(f, out, links, key, "indptr", key + ".indptr", _AS_INDEX)
        var which = out.r.named(key + ".shape", FN_I64)
        var dims: List[Int] = [2]
        var dst = out.r.alloc(which, dims)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=0] = Int64(shape[0])
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)[unsafe_offset=1] = Int64(shape[1])
        return
    if enc == "categorical":
        out.element(key.copy(), String("categorical"))
        _dataset(f, out, links, key, "codes", key + ".codes", _AS_CODES)
        _dataset(f, out, links, key, "categories", key + ".categories", _AS_STORED)
        _ordered(out, f, attrs, key)
        return
    if enc == "nullable-integer" or enc == "nullable-boolean" or enc == "nullable-string-array":
        out.element(key.copy(), enc.copy())
        _dataset(f, out, links, key, "values", key.copy(), _AS_STORED)
        _dataset(f, out, links, key, "mask", key + ".mask", _AS_STORED)
        return
    var members = List[Int]()  # the links whose elements follow this one's, by their place in `links`
    if enc == "dataframe":
        out.element(key.copy(), String("dataframe"))
        var index = _attr_text(f, attrs, "_index")
        if index.byte_length() == 0:
            raise Error("KeyError: \"Unable to synchronously open attribute (can't locate attribute: '_index')\" ("
                + f.path + ", dataframe '" + key + "')")
        _index(f, out, links, key, index)
        var columns = _attr_texts(f, attrs, "column-order")
        var bytes = List[UInt8]()
        for c in range(len(columns)):  # small-loop(the frame's column names)
            var b = columns[c].as_bytes()
            for k in range(len(b)):  # small-loop(one name's bytes)
                bytes.append(b[k])
            bytes.append(UInt8(0))
        out.text_field(key + ".columns", bytes^, len(columns))
        for c in range(len(columns)):  # small-loop(the frame's columns, in their order)
            var k = h5_link_index(links, columns[c])
            if k < 0:
                raise _missing(_child(key, columns[c]))
            members.append(k)
    elif enc.byte_length() == 0 or enc == "dict" or enc == "anndata" or enc == "raw":
        if key.byte_length() > 0:
            out.element(key.copy(), String("dict"))
        for k in range(len(links)):  # small-loop(the group's members)
            members.append(k)
    else:
        raise _refuse(f, key, enc)
    out.trail.append(addr)
    out.within.append(out.file)
    for m in range(len(members)):  # driver-loop: over the frame's columns or the group's members (each its own element)
        ref link = links[members[m]]
        var path = _child(key, link.name)
        if link.kind == 0:
            _element_at(f, out, path, link.addr)
            continue
        var other: Optional[H5File] = None
        var at = _followed(f, addr, link.name, path, other)
        if not other:
            _element_at(f, out, path, at)
            continue
        # another file, held whole in memory while it is read
        if out.files >= H5_MAX_LINKS:
            raise Error("ValueError: " + f.path + ": '" + path + "' is an external link inside " + String(out.files)
                + " others; at most " + String(H5_MAX_LINKS) + " files are open at once")
        var was = out.file
        out.enter(other.value())
        out.files += 1
        _element_at(other.value(), out, path, at)
        out.files -= 1
        out.file = was
    _ = out.trail.pop()
    _ = out.within.pop()


def _refuse(f: H5File, key: String, enc: String) -> Error:
    if enc == "awkward-array":
        return Error("NotImplementedError: " + f.path + ": element '" + key + "' is an awkward array (AnnData encoding-type "
            + "'awkward-array'), rows of different lengths, which no array holds: AnnData reads it where the awkward package "
            + "is installed; write its rows as a sparse matrix or as columns of one length (awkward.to_regular, "
            + "awkward.fill_none) and read that")
    return Error("NotImplementedError: No read method registered for element '" + key + "' of AnnData encoding-type '" + enc
        + "' (" + f.path + ")")


def _legacy_frame(mut f: H5File, mut out: H5adRead, o: H5Object, key: String) raises:
    """A dataframe stored as one compound dataset (AnnData before 0.7): module note."""
    out.element(key.copy(), String("dataframe"))
    var d = h5_read_data(f, o, key)
    var t = o.type_index
    var names = f.types[t].names.copy()
    var offsets = f.types[t].offsets.copy()
    var members = f.types[t].members.copy()
    var stride = f.types[t].size
    var columns = List[String]()
    for m in range(len(names)):  # small-loop(the compound's members)
        if names[m] == "index":
            if h5_is_text(f, members[m]):
                var bytes = h5_text_bytes(f, d, members[m], stride, offsets[m], key + ".index")
                out.text_field(key + ".index", bytes^, d.count)
            else:
                _member_numbers(f, out, d, members[m], stride, offsets[m], key + ".index")
        else:
            columns.append(names[m].copy())
    var bytes = List[UInt8]()
    for c in range(len(columns)):  # small-loop(the frame's column names)
        var b = columns[c].as_bytes()
        for k in range(len(b)):  # small-loop(one name's bytes)
            bytes.append(b[k])
        bytes.append(UInt8(0))
    out.text_field(key + ".columns", bytes^, len(columns))
    for m in range(len(names)):  # driver-loop: over the compound's members (each its own element)
        if names[m] == "index":
            continue
        var ck = _child(key, names[m])
        out.element(ck.copy(), String("array"))
        if h5_is_text(f, members[m]):
            var tb = h5_text_bytes(f, d, members[m], stride, offsets[m], ck)
            out.text_field(ck^, tb^, d.count)
        else:
            _member_numbers(f, out, d, members[m], stride, offsets[m], ck)
    _ = d.owned.unsafe_ptr()


def _member_numbers(f: H5File, mut out: H5adRead, d: H5Data, member: Int, stride: Int, offset: Int,
                    name: String) raises:
    var code = h5_natural(f, member)
    if code < 0:
        raise Error("NotImplementedError: " + f.path + ": compound member '" + name + "' is not a number or a "
            + "string, which Mojolearn's .h5ad reader does not read")
    var which = out.r.named(name.copy(), code)
    var dst = out.r.alloc(which, d.dims)
    h5_numbers_into(f, d, member, stride, offset, dst, code)
    if code == FN_U8:
        out.mark_bool(f, member)


def h5ad_read(path: String, keys: List[String], every: Bool) raises -> H5adRead:
    """An .h5ad file's elements (module note, THE REQUEST and THE READ'S ANSWER): every element when `every`, else
    the elements `keys` names. The caller moves the fields into the container (formats/single_cell_data.mojo)."""
    var f = h5_open(path)
    var out = H5adRead()
    if every:
        h5ad_element(f, out, String(""))
    else:
        for k in range(len(keys)):  # driver-loop: over the keys asked for
            var key = keys[k].copy()
            while key.startswith("/"):  # small-loop(a leading slash)
                var rest = String(key[byte=1:key.byte_length()])
                key = rest^
            h5ad_element(f, out, key)
    return out^
