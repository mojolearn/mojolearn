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
  (a nullable-string-array also carries `na-value` "NA": write_nullable writes it for pandas' default pd.NA, and
  _read_nullable_string reads it, "NA" when absent)
THE INPUT IS THE CONTAINER, READ IN PLACE (lane w631a, 2026-12-23, reconciled with lane w630's pushed
formats/single_cell_data.mojo): `h5ad_elements_of` walks the ScdState's live elements once, in their order, and
lends every part to the file by address (`ScdBuf.address()`: the container's own bytes, or the caller's a set
borrowed), never through `get` (which copies every part into a RESULT: a copy of X to write it). The slots map to the
file as AnnData's write_anndata lays them out: X -> X; obs / var / raw.var -> the dataframes obs / var / raw/var
(their "" element the index, every other key a column, in the container's column order: `column-order`); obsm, varm,
obsp, varp, layers -> groups of one element per key; raw.X -> raw/X, raw.varm -> raw/varm/<key>; uns -> uns/<key>
(a key is a path below uns: its parts are the nested dicts; a dict element an (empty) group; a data frame in uns its
index and its column order). obs and var are always written, as AnnData writes them; a frame with no index set gets
AnnData's default names "0" .. "n-1" (n the container's n_obs / n_vars / raw width). A bool part (MEMBER_BOOL) is
written as h5py's bool; a mask (and a nullable-boolean's values) always as bool, which AnnData reads only as bool.
Refused in AnnData's words: X or a layer of more than 2 dimensions (_check_x_and_layers_are_2d_on_write), a key with
a forward slash outside uns (_check_has_no_slash_key / _check_child_key), a frame column named "_index"
(_prepare_dataframe).
THE OPTIONS (AnnData.write_h5ad / anndata.io.write_h5ad):
  compression None (contiguous datasets) or 'gzip' with compression_opts 0-9 (h5py's default 4): every non-scalar,
    non-empty dataset chunked by h5py's chunk guess and deflated (scalars uncompressed, as AnnData removes the
    compression arguments for them); 'lzf' the same chunks in h5py's lzf code (formats/lzf.mojo), which takes no
    compression_opts; any other filter h5py's ValueError
  as_dense ('X', 'raw/X'; 'raw.X' read as 'raw/X'): that sparse matrix written as a dense array (scipy's toarray:
    duplicate entries summed)
  convert_strings_to_categoricals (default True, AnnData's): each string column of obs, var and raw/var whose values
    repeat is written as a categorical (categories sorted, codes int8 / int16 / int32 / int64 by pandas' rule).
    DIFFERENCE FROM ANNDATA: AnnData converts the object in memory too; the container is not changed (the file is).
DETERMINISTIC (formats/hdf5_write.mojo): the elements are written in the container's order (a group's members in the
order its elements come), each group's links in byte order of their names, every attribute string in order of first
use; dictionaries are only looked up, never iterated; the same container gives the same bytes on every column
(compression None).

CARE: once per call: the container's elements walked once (no lookup by name), every numeric dataset LENT to the file
from the container's buffer (no copy), every string dataset's heap built in parallel passes (an Arrow column's places
from its offsets, no scan), the string columns'
conversions (only when asked: AnnData's default) one sort a column, the columns in parallel, as_dense only for the
names asked. Nothing is added to the reader or any other operation. State: none."""
from std.builtin.sort import sort
from std.collections import Dict
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_F16, MEMBER_BOOL,
    MEMBER_I16, MEMBER_U16, MEMBER_U64, MEMBER_NONE, member_dtype_bytes,
)
from core.py_str_repr import py_str_repr
from formats.hdf5_file import H5U8P
from formats.hdf5_write import (
    H5WFile, H5WAttr, H5WData, H5W_TEXT, H5WA_TEXT, H5WA_TEXTS, H5WA_INTS, H5WA_BOOL, H5WA_EMPTY,
    h5w_attr_text, h5w_attr_strings, h5w_group, h5w_dataset, h5w_text_places, h5w_arrow_places, h5w_strings,
    h5w_finish, h5w_write, h5w_item, H5W_LZF,
)
# lane w630's container (formats/single_cell_data.mojo, pushed at 349c25c7c0): read in place, never through `get`
from formats.single_cell_data import (
    ScdState, ScdBuf, scd_frame_root, scd_frames, scd_kind_word, scd_slot_word, SCD_SLOT_X, SCD_SLOT_OBS, SCD_SLOT_VAR, SCD_SLOT_OBSM,
    SCD_SLOT_VARM, SCD_SLOT_OBSP, SCD_SLOT_VARP, SCD_SLOT_LAYERS, SCD_SLOT_UNS, SCD_SLOT_RAW_X, SCD_SLOT_RAW_VAR,
    SCD_SLOT_RAW_VARM, SCD_CSR, SCD_CSC, SCD_CATEGORICAL, SCD_NULLABLE_INTEGER,
    SCD_NULLABLE_BOOLEAN, SCD_NULLABLE_STRING, SCD_DICT, SCD_DATAFRAME, SCD_NUMERIC_SCALAR,
)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _STRP = MutPointer[String, MutUntrackedOrigin]


# ---- the input: elements and their arrays, borrowed


struct H5adArray(Copyable, Movable):
    """One array of an element, BORROWED (never copied): its dtype (MEMBER_*; H5W_TEXT for strings: NUL-ended UTF-8
    values back to back, or Arrow's form when `offsets` is not 0: count + 1 int32 offsets, int64 when `wide`), its dims
    (C order; `scalar` a rank 0 value), the address of its first byte, its bytes and its element count (a TEXT array:
    its value count)."""
    var dtype: Int
    var dims: List[Int]
    var scalar: Bool
    var address: Int
    var nbytes: Int
    var count: Int
    var offsets: Int
    var wide: Bool

    def __init__(out self, dtype: Int, var dims: List[Int], scalar: Bool, address: Int, nbytes: Int, count: Int):
        self.dtype = dtype
        self.dims = dims^
        self.scalar = scalar
        self.address = address
        self.nbytes = nbytes
        self.count = count
        self.offsets = 0
        self.wide = False


def _buf(b: ScdBuf) -> H5adArray:
    """A container part as a borrowed array: its bytes in place (the container's own, or the caller's a set lent:
    valid while the container holds the element), its dtype and extents (rank 0 a scalar), an Arrow text part's
    offsets kept (module note, THE INPUT). A few words a part, never its bytes."""
    var dims = List[Int]()
    for k in range(b.field.rank):  # small-loop(the part's axes: at most 8)
        dims.append(b.field.extent(k))
    var a = H5adArray(b.field.dtype, dims^, b.field.rank == 0, b.address(), b.nbytes, b.count())
    a.offsets = b.offsets
    a.wide = b.wide
    return a^


def _places(a: H5adArray, what: String) raises -> Tuple[List[Int], List[Int]]:
    """Each value's byte offset (from a.address) and length of a TEXT array: from its offsets (Arrow's form, no scan)
    or from its NULs (formats/hdf5_write.mojo h5w_text_places). Once per string dataset."""
    if a.offsets != 0:
        return h5w_arrow_places(a.offsets, a.wide, a.count, what)
    return h5w_text_places(a.address, a.nbytes, a.count, what)


struct H5adElement(Copyable, Movable):
    """One element to write: its key (its path in the file), its kind (encoding-type), its arrays by their dataset
    names ("" the element's own value; data / indices / indptr; codes / categories; values / mask; _index), a frame's
    column names, a sparse matrix's shape, a categorical's `ordered`, and the buffers this write made for it (a
    conversion's codes and categories, a dense X, a frame's default index): the arrays point into them."""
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


def _part_texts(a: H5adArray, what: String) raises -> List[String]:
    """A small TEXT part's values as strings (a data frame's column order in uns): once per element."""
    var places = _places(a, what)
    var out = List[String](capacity=max(a.count, 1))
    for k in range(a.count):  # small-loop(a frame's column names)
        var n = places[1][k]
        if n == 0:
            out.append(String(""))
            continue
        var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=a.address + places[0][k]),
                        length=n)
        out.append(String(StringSlice(unsafe_from_utf8=span)))
    return out^


@always_inline
def _frame_of(slot: Int) -> Int:
    """0 obs, 1 var, 2 raw.var (the data frame slots), -1 another slot."""
    if slot == SCD_SLOT_OBS:
        return 0
    if slot == SCD_SLOT_VAR:
        return 1
    if slot == SCD_SLOT_RAW_VAR:
        return 2
    return -1


def _path_of(slot: Int, key: String, root: Int) raises -> String:
    """The .h5ad path of a container element that is not a frame's index (module note, THE INPUT); `root`: how many bytes of
    the key name the data frame of obsm / varm it is a column of (`scd_frame_root`), 0 for any other element; refused in
    AnnData's words: a key with a forward slash outside uns (anndata/_io/utils.py _check_has_no_slash_key), an empty
    key in a mapping slot (anndata/_io/specs/registry.py _check_child_key)."""
    var word = scd_slot_word(slot)
    if slot == SCD_SLOT_X or slot == SCD_SLOT_RAW_X:
        if key.byte_length() > 0:
            raise Error("ValueError: write_h5ad: " + word + " holds an element keyed " + py_str_repr(key) + "; " + word
                + " is one matrix, key ''")
        return String("X") if slot == SCD_SLOT_X else String("raw/X")
    if key.byte_length() == 0:
        raise Error("ValueError: Empty keys are not allowed in " + word)
    if slot == SCD_SLOT_UNS:
        return "uns/" + key  # a path below uns: its parts are nested dicts (an empty part is refused by the tree)
    if key.find("/", root) >= 0:
        raise Error("ValueError: Forward slashes are not allowed in keys in " + word)
    var head = word.copy()
    if slot == SCD_SLOT_RAW_VAR:
        head = String("raw/var")
    elif slot == SCD_SLOT_RAW_VARM:
        head = String("raw/varm")
    return head + "/" + key


@always_inline
def _digits(v: Int) -> Int:
    var d = 1
    var x = v
    while x >= 10:  # small-loop(one number's decimal digits)
        x //= 10
        d += 1
    return d


@always_inline
def _names_bytes(i: Int) -> Int:
    """The bytes of the NUL-ended decimal names "0" .. str(i - 1), back to back (a closed form per decimal width)."""
    # (a `for` over the widths, not `while lo < i` with `hi *= 10`: Mojo 1.2.0's code generation segfaults on that
    # loop, with no source location: first compile, 2026-12-23; reproducer and the ask for Modular:
    # ~/mojolearn-evidence/w631-compiler-crash/. Same values: 1 -> 2, 11 -> 23, 105 -> 310.)
    var total = 0
    var lo = 0
    var hi = 10
    for d in range(1, 20):  # small-loop(the decimal widths of an Int)
        if lo >= i:
            break
        var top = i if i < hi else hi
        total += (top - lo) * (d + 1)
        lo = hi
        hi = hi * 10
    return total


def _default_index(mut el: H5adElement, n: Int):
    """AnnData's default names of a frame with no index set: "0" .. str(n - 1) (an AnnData made from X alone names its
    obs and var so and writes them), as one TEXT block filled in parallel: each task writes its values' digits at
    their offset (no string per value). Paid only by a container with no index."""
    var total = _names_bytes(n)
    var bytes = List[UInt8](length=max(total, 1), fill=UInt8(0))  # zero-filled: every name's NUL is already there
    var at = Int(bytes.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, total)
    var per = host_predict_chunk(n, tasks)

    def names(worker: Int) {imm at, imm n, imm per}:
        var begin = worker * per
        var end = min(begin + per, n)
        var p = at + _names_bytes(begin)
        for i in range(begin, end):
            var d = _digits(i)
            var v = i
            var q = H5U8P(unsafe_from_address=p)
            for j in range(d - 1, -1, -1):  # small-loop(one name's digits)
                q[unsafe_offset=j] = UInt8(48 + v % 10)
                v //= 10
            p += d + 1

    if n > 0:
        host_parallelize(names, tasks)
    _ = bytes.unsafe_ptr()
    var dims: List[Int] = [n]
    var view = H5adArray(H5W_TEXT, dims^, False, Int(bytes.unsafe_ptr()), total, n)
    el.owned.append(bytes^)  # the block the view names: moved, never reallocated
    el.parts.append(view^)


def _shape_repr(dims: List[Int]) -> String:
    """Python's repr of a shape tuple: (2, 3, 4)."""
    var out = String("(")
    for k in range(len(dims)):  # small-loop(the array's axes)
        if k > 0:
            out += ", "
        out += String(dims[k])
    if len(dims) == 1:
        out += ","
    return out + ")"


def h5ad_elements_of(s: ScdState) raises -> List[H5adElement]:
    """The elements to write of container `s` (module note, THE INPUT), every part BORROWED from it in place (`s` and
    the arrays it borrows stay unchanged until the write returns: the C library's process lock holds every call on a
    container). One walk of its elements, in their order: the frames obs, var (always) and raw/var (when raw is set)
    first, each with its index (or AnnData's default names) and its columns in the container's order; then every
    other element. A few words per element, never its bytes."""
    var out = List[H5adElement]()
    var frame_index = List[Int](length=3, fill=-1)
    var frame_columns = List[List[String]](length=3, fill=List[String]())
    var others = List[Int]()
    var has_raw = s.n_raw >= 0
    for i in range(len(s.elements)):  # driver-loop: over the container's elements, once per write
        ref e = s.elements[i]
        if not e.live:
            continue
        if e.slot == SCD_SLOT_RAW_X or e.slot == SCD_SLOT_RAW_VAR or e.slot == SCD_SLOT_RAW_VARM:
            has_raw = True
        var f = _frame_of(e.slot)
        if f >= 0 and e.key.byte_length() == 0:
            frame_index[f] = i
            continue
        if f >= 0:
            if e.key == "_index":
                raise Error("ValueError: '_index' is a reserved name for dataframe columns.")
            frame_columns[f].append(e.key.copy())
        if e.kind == SCD_NUMERIC_SCALAR and e.data.field.dtype == MEMBER_NONE:
            # lane w657a: a None member of uns (Scanpy's uns['log1p'] = {'base': None}, which the workflow the core
            # runs keeps as the language's null) is not written, as anndata's write_elem writes nothing for None
            continue
        others.append(i)
    var frame_keys: List[String] = [String("obs"), String("var"), String("raw/var")]
    var frame_rows: List[Int] = [s.n_obs, s.n_vars, s.n_raw]
    for f in range(3):  # small-loop(the three data frame slots)
        if f == 2 and not has_raw:
            continue
        var el = H5adElement(frame_keys[f].copy(), String("dataframe"))
        el.names.append(String("_index"))
        if frame_index[f] >= 0:
            el.parts.append(_buf(s.elements[frame_index[f]].data))
        else:
            _default_index(el, max(frame_rows[f], 0))
        el.columns = frame_columns[f].copy()
        out.append(el^)
    var frames = scd_frames(s)
    for k in range(len(others)):  # driver-loop: over the other elements (a few words each, never their bytes)
        ref e = s.elements[others[k]]
        var path = _path_of(e.slot, e.key, scd_frame_root(frames, e.slot, e.key))
        var el = H5adElement(path.copy(), scd_kind_word(e.kind))
        if e.kind == SCD_CSR or e.kind == SCD_CSC:
            el.names.append(String("data"))
            el.parts.append(_buf(e.data))
            el.names.append(String("indices"))
            el.parts.append(_buf(e.indices))
            el.names.append(String("indptr"))
            el.parts.append(_buf(e.indptr))
            if len(e.shape) != 2:
                raise Error("ValueError: write_h5ad: sparse matrix '" + path + "' has a shape of " + String(len(e.shape))
                    + " values")
            el.shape = e.shape.copy()
        elif e.kind == SCD_CATEGORICAL:
            el.names.append(String("codes"))
            el.parts.append(_buf(e.data))
            el.names.append(String("categories"))
            el.parts.append(_buf(e.categories))
            el.ordered = e.ordered
        elif e.kind == SCD_NULLABLE_INTEGER or e.kind == SCD_NULLABLE_BOOLEAN or e.kind == SCD_NULLABLE_STRING:
            el.names.append(String("values"))
            el.parts.append(_buf(e.data))
            el.names.append(String("mask"))
            el.parts.append(_buf(e.mask))
            if el.parts[0].count != el.parts[1].count:
                raise Error("ValueError: write_h5ad: nullable array '" + path + "' has " + String(el.parts[0].count)
                    + " values and a mask of " + String(el.parts[1].count))
        elif e.kind == SCD_DICT:
            pass
        elif e.kind == SCD_DATAFRAME:
            # a data frame stored in uns: its index the data part, its column order the categories part (TEXT); its
            # columns are the uns elements below its key
            if not e.data.present:
                raise Error("ValueError: write_h5ad: the data frame '" + path + "' has no index")
            el.names.append(String("_index"))
            el.parts.append(_buf(e.data))
            if e.categories.present:
                el.columns = _part_texts(_buf(e.categories), path)
            for c in range(len(el.columns)):  # small-loop(the frame's column names)
                if el.columns[c] == "_index":
                    raise Error("ValueError: '_index' is a reserved name for dataframe columns.")
        else:
            el.names.append(String(""))
            el.parts.append(_buf(e.data))
            var rank = len(el.parts[0].dims)
            if (e.slot == SCD_SLOT_X or e.slot == SCD_SLOT_LAYERS) and rank > 2:
                # anndata/_core/storage.py _non_2d_message, through _check_x_and_layers_are_2d_on_write
                var name = String("X") if e.slot == SCD_SLOT_X else "Layer " + py_str_repr(e.key)
                raise Error("ValueError: " + name + " must be 2-dimensional, but got an array with shape "
                    + _shape_repr(el.parts[0].dims) + " (ndim=" + String(rank) + "). Storing higher-dimensional "
                    + "arrays in `X` or `layers` violates the AnnData specification, and cannot be written to disk.")
        out.append(el^)
    return out^


# ---- the options


struct H5adWriteOptions(Copyable, Movable):
    """AnnData.write_h5ad's options (module note, THE OPTIONS): `level` the gzip level (-1: no compression, H5W_LZF: lzf),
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
    (-1), 'gzip' at level compression_opts (default 4, 0-9), 'lzf' (H5W_LZF; compression_opts with it h5py's ValueError);
    compression_opts alone h5py's TypeError; any other filter h5py's ValueError."""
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
        if opts_given:
            raise Error("ValueError: LZF compression filter accepts no options")
        return H5W_LZF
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
        ref na = _STRP(unsafe_from_address=names_at)[unsafe_offset=a]
        ref nb = _STRP(unsafe_from_address=names_at)[unsafe_offset=b]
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
                if kind == "nullable-string-array":
                    # write_nullable's `na-value` for pandas' default StringDtype (na_value pd.NA): "NA"
                    attrs.append(h5w_attr_text(String("na-value"), String("NA")))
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
            var places = _places(a, "a string array")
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
    var places = _places(a, el.key)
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
        cat_places[c + 1] = cat_places[c] + _IntP(unsafe_from_address=lengths_at)[unsafe_offset=firsts[c]] + 1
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
            var v = _IntP(unsafe_from_address=codes_at)[unsafe_offset=i]
            var d = H5U8P(unsafe_from_address=code_at + i * item)
            for j in range(item):  # small-loop(one code's bytes, little-endian)
                d[unsafe_offset=j] = UInt8((v >> (8 * j)) & 255)

    host_parallelize(put_codes, tasks)
    var ctasks = host_predict_task_count_work(m, cat_places[m])
    var cper = host_predict_chunk(m, ctasks)

    def put_categories(worker: Int) {imm cper, imm m, imm firsts_at, imm cat_places_at, imm cat_at, imm base,
                                     imm starts_at, imm lengths_at}:
        var begin = worker * cper
        var end = min(begin + cper, m)
        for c in range(begin, end):
            var i = _IntP(unsafe_from_address=firsts_at)[unsafe_offset=c]
            var len_i = _IntP(unsafe_from_address=lengths_at)[unsafe_offset=i]
            if len_i > 0:
                unsafe_memcpy(dest=H5U8P(unsafe_from_address=cat_at + _IntP(unsafe_from_address=cat_places_at)[unsafe_offset=c]),
                              src=H5U8P(unsafe_from_address=base + _IntP(unsafe_from_address=starts_at)[unsafe_offset=i]),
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
    var lx = _IntP(unsafe_from_address=lengths_at)[unsafe_offset=x]
    var ly = _IntP(unsafe_from_address=lengths_at)[unsafe_offset=y]
    var px = H5U8P(unsafe_from_address=base + _IntP(unsafe_from_address=starts_at)[unsafe_offset=x])
    var py = H5U8P(unsafe_from_address=base + _IntP(unsafe_from_address=starts_at)[unsafe_offset=y])
    for j in range(min(lx, ly)):  # small-loop(one value's bytes)
        if px[unsafe_offset=j] != py[unsafe_offset=j]:
            return -1 if px[unsafe_offset=j] < py[unsafe_offset=j] else 1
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
            unsafe_offset=_IntP(unsafe_from_address=which_at)[unsafe_offset=k]]
        try:
            _categorize(el)
        except error:
            _STRP(unsafe_from_address=errors_at)[unsafe_offset=k] = String(error)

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
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])
    if dtype == MEMBER_I32:
        return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])
    if dtype == MEMBER_U32:
        return Int(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])
    if dtype == MEMBER_I16:
        return Int(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])
    if dtype == MEMBER_U16:
        return Int(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])
    if dtype == MEMBER_I8:
        return Int(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])
    return Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=k])


@always_inline
def _is_index_dtype(dtype: Int) -> Bool:
    return (dtype == MEMBER_I64 or dtype == MEMBER_U64 or dtype == MEMBER_I32 or dtype == MEMBER_U32
            or dtype == MEMBER_I16 or dtype == MEMBER_U16 or dtype == MEMBER_I8 or dtype == MEMBER_U8)


@fieldwise_init
struct _DensePlan(Copyable, Movable):
    """One as_dense fill: the output, the sparse arrays' addresses, indptr's dtype (read once a row), the major and
    minor extents, the output's columns, the orientation, the stored entries and the refusal word."""
    var dst: Int
    var src: Int
    var ia: Int
    var pa: Int
    var pdt: Int
    var major: Int
    var minor: Int
    var cols: Int
    var csr: Bool
    var nnz: Int
    var bad_at: Int


def _dense_by_index[D: DType](p: _DensePlan, idt: Int):
    """The indices' dtype chosen once (a uint64 index read as int64: an index past 2**63 is refused as negative)."""
    if idt == MEMBER_I64 or idt == MEMBER_U64:
        _dense_fill[D, DType.int64](p)
    elif idt == MEMBER_I32:
        _dense_fill[D, DType.int32](p)
    elif idt == MEMBER_U32:
        _dense_fill[D, DType.uint32](p)
    elif idt == MEMBER_I16:
        _dense_fill[D, DType.int16](p)
    elif idt == MEMBER_U16:
        _dense_fill[D, DType.uint16](p)
    elif idt == MEMBER_I8:
        _dense_fill[D, DType.int8](p)
    else:
        _dense_fill[D, DType.uint8](p)


def _dense_fill[D: DType, I: DType](p: _DensePlan):
    """THE ONE BODY of as_dense: the rows (CSR) or columns (CSC) in parallel, each owning its own output elements; one
    add per stored entry (scipy's toarray sums duplicates), its data and index words typed at compile time."""
    var per_tasks = host_predict_task_count_work(p.major, p.nnz + p.major)
    var per = host_predict_chunk(p.major, per_tasks)
    var dst = p.dst
    var src = p.src
    var ia = p.ia
    var pa = p.pa
    var pdt = p.pdt
    var major = p.major
    var minor = p.minor
    var cols = p.cols
    var csr = p.csr
    var nnz = p.nnz
    var bad_at = p.bad_at

    def fill(worker: Int) {imm per, imm major, imm minor, imm csr, imm cols, imm dst, imm src, imm ia, imm pa,
                           imm pdt, imm nnz, imm bad_at}:
        var out_p = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
        var data_p = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=src)
        var index_p = MutPointer[Scalar[I], MutUntrackedOrigin](unsafe_from_address=ia)
        var begin = worker * per
        var end = min(begin + per, major)
        for r in range(begin, end):
            var lo = _index_at(pa, pdt, r)  # indptr: two reads a row, not per entry
            var hi = _index_at(pa, pdt, r + 1)
            if lo < 0 or hi > nnz or lo > hi:
                _IntP(unsafe_from_address=bad_at)[unsafe_offset=0] = r
                continue
            for j in range(lo, hi):
                var c = Int(index_p[unsafe_offset=j])
                if c < 0 or c >= minor:
                    _IntP(unsafe_from_address=bad_at)[unsafe_offset=0] = r
                    continue
                var at = r * cols + c if csr else c * cols + r
                out_p[unsafe_offset=at] += data_p[unsafe_offset=j]

    host_parallelize(fill, per_tasks)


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
    if indices.count != data.count:
        raise Error("ValueError: write_h5ad: '" + el.key + "' has " + String(data.count) + " stored values and "
            + String(indices.count) + " indices")
    var idt = indices.dtype
    if not _is_index_dtype(idt) or not _is_index_dtype(indptr.dtype):
        raise Error("TypeError: write_h5ad: as_dense reads integer indices and indptr; '" + el.key + "' holds dtype "
            + "codes " + String(idt) + " and " + String(indptr.dtype))
    var item = member_dtype_bytes(dtype)
    var dense = List[UInt8](length=max(rows * cols * item, 1), fill=UInt8(0))
    var bad = List[Int](length=1, fill=-1)
    var plan = _DensePlan(Int(dense.unsafe_ptr()), data.address, indices.address, indptr.address, indptr.dtype, major,
                          cols if csr else rows, cols, csr, data.count, Int(bad.unsafe_ptr()))
    # the data and index dtypes chosen ONCE here (compile-time variants of one body): no dtype test per stored entry
    if dtype == MEMBER_F32:
        _dense_by_index[DType.float32](plan, idt)
    elif dtype == MEMBER_F64:
        _dense_by_index[DType.float64](plan, idt)
    elif dtype == MEMBER_I32:
        _dense_by_index[DType.int32](plan, idt)
    else:
        _dense_by_index[DType.int64](plan, idt)
    _ = dense.unsafe_ptr()
    _ = bad.unsafe_ptr()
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


def h5ad_write_state(path: String, s: ScdState, options: H5adWriteOptions) raises:
    """write_h5ad of the container `s` (module note, THE INPUT): its elements lent in place (`h5ad_elements_of`),
    written by `h5ad_write`. The one body every caller reaches: the C entry (formats/h5ad_entry.mojo) and the native
    check."""
    h5ad_write(path, h5ad_elements_of(s), options)
    _ = len(s.elements)  # the container whose parts the file was written from, named past the write
