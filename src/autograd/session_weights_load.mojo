# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Session.load_weights's RECORDS BUILT IN CORE (lane nn1b, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 10).

What the Python door did over Python objects (bindings/autograd_weight_frontend_pyapi_pack.mojo `_checkpoint`,
`_file_header`, `_record` for a checkpoint path, `ops_weights_native_py`'s per-name checks) is here over typed values,
and the door now calls `weights_checkpoint_load` for a path. The records are autograd/weight_import.mojo's (one record
of WI_RECORD_HEAD + 2 * rank integers per source tensor, the session tensor handle in word 0); the check and the copy
are autograd/session_weights.mojo `session_load_weights`, unchanged: every record is checked before any tensor is
written, then one cast launch per tensor (float16 / bfloat16 exactly, float64 rounded to the nearest float32).

  weights_checkpoint_load(sid, path, handles, names, layouts)   a safetensors file or checkpoint directory (one
                                       file, `model.safetensors`, or `model.safetensors.index.json` and its shards):
                                       each file's header admitted once (transformer/safetensors_core.mojo
                                       `st_file_open`, THE ONE header reader) and the file MAPPED read-only (the door's
                                       mmap: no byte of a tensor is copied on the host; the cast reads the mapping)
  session_weights_checkpoint(sid, path, source, names)          the C form of a path: `source` checked, the
                                       (handle, name[, 'transpose']) tuples read, then the load above
  session_weights_named_arrays(sid, source, names, block...)    the C form of Python's mapping (source='torch', a
                                       state_dict of tensors): the caller's NAMED array block (C54 "named": each array
                                       a tensor, its name the caller's key), each array read in place by its address,
                                       shape and dtype word (no copy)

THE NAMES (C form): one TREE value (core/member_param_tree.mojo), a list of (handle, name[, 'transpose']) tuples as
the caller holds it, the handle an INT node or, from a language whose tuple holds texts alone, its decimal text. The
fields are read from their nodes, so a tensor's name may hold any character (lane w712a: every tuple's fields were joined
by "\\x1f" and split at it again, here and in Python, so a name holding that character was refused).

THE WORDS are the door's (bindings/autograd_weight_frontend_pyapi_pack.mojo, its file:line beside each), so a C caller
is refused as a Python caller is. A malformed header is refused in the one header reader's words
(transformer/safetensors_core.mojo), which a Python caller now sees too.

COST (Care): once per load_weights call: one header read and one mapping per file, one dictionary of the checkpoint's
names, one record per requested tensor; nothing per element on the host (the door: the same mapping, a Python dict of
the headers, Python lists of records converted to Mojo lists word by word). The mappings are released when the call
ends (the door released its mmap objects at the same point). Serial by nature: metadata of one call.
"""
from std.os import listdir
from std.os.path import getsize, isdir, isfile
from std.ffi import c_int, external_call
from std.sys.info import CompilationTarget
from std.memory import Pointer
from sequence.exec_trait import Exec
from core.native_json_value import JsonDoc, JSON_OBJECT, JSON_STRING, json_parse, json_member, json_count, json_item
from core.import_formats_table import IMPORT_SAFETENSORS_INDEX_NAME, IMPORT_SAFETENSORS_SINGLE_NAME
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_BF16, MEMBER_DTYPE_MASK
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from transformer.safetensors_core import StFile, st_file_open
from autograd.autograd_weight_frontend_run import _dtype
from autograd.weight_import import (
    WI_LAYOUT_AS_IS, WI_LAYOUT_TRANSPOSE, WI_STRIDE_C, WI_STRIDE_ITEMS, WI_DTYPE_BF16,
)
from autograd.session_weights import session_load_weights

comptime _IP = Pointer[Int, MutUntrackedOrigin]
comptime _I64P = Pointer[Int64, MutUntrackedOrigin]
comptime _U8P = Pointer[UInt8, MutUntrackedOrigin]
#: capi/mojolearn_core.h MOJOLEARN_DTYPE_F16 and MOJOLEARN_LAYOUT_COLUMN_MAJOR (the C dtype word of an array)
comptime _DTYPE_F16 = 6
comptime _LAYOUT_COLUMN_MAJOR = 256
#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE (restated as transformer/causal_member.mojo
#: does: that module imports the host door, which this module does not take)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
#: a tensor of the session inside a nested value (lane w885: TREE_TENSOR)
comptime _TREE_TENSOR = 28
comptime _NAMES_FORM = "ValueError: names takes (handle, name) or (handle, name, 'transpose') pairs"


struct WeightsNames(Movable):
    """The (handle, name, layout) triples of load_weights' `names`, in the order given."""
    var handles: List[Int]
    var names: List[String]
    var layouts: List[Int]

    def __init__(out self):
        self.handles = List[Int]()
        self.names = List[String]()
        self.layouts = List[Int]()


def _names_handle(v: SchemaValue, leaf: Int) raises -> Int:
    """A pair's tensor handle: its TENSOR or INT node, or its TEXT node's decimal digits."""
    var kind = Int(v.exact[2 * leaf]) & 255
    if kind == _TREE_TENSOR or kind == SCHEMA_VALUE_INT:
        return Int(v.exact[2 * leaf + 1])
    if kind == SCHEMA_VALUE_TEXT:
        try:
            return Int(atol(v.texts[leaf]))
        except:
            pass
    raise Error("TypeError: handle must be an integer")


def weights_names_parse(v: SchemaValue) raises -> WeightsNames:
    """The C form of `names` (module note) as typed triples, refused in the door's words
    (bindings/autograd_weight_frontend_pyapi_pack.mojo:192-210). Once per call, one read per field."""
    var n = len(v.numbers)
    if v.kind != _VALUE_TREE:
        if v.kind == SCHEMA_VALUE_TEXT or n > 0:
            raise Error(_NAMES_FORM)  # (a text, a list of texts or of numbers)
        raise Error("ValueError: names must hold at least one (handle, name) pair")
    if n == 0 or len(v.exact) != 2 * n or len(v.texts) != n:
        raise Error(_NAMES_FORM)
    var root = Int(v.exact[0]) & 255
    if root != _TREE_LIST and root != _TREE_TUPLE:
        raise Error(_NAMES_FORM)
    var pairs = Int(v.exact[0]) >> 8
    if pairs == 0:
        raise Error("ValueError: names must hold at least one (handle, name) pair")
    var out = WeightsNames()
    var at = 1
    for _ in range(pairs):  # driver-loop: over the requested named tensors (metadata)
        if at >= n:
            raise Error(_NAMES_FORM)
        var kind = Int(v.exact[2 * at]) & 255
        var fields = Int(v.exact[2 * at]) >> 8
        if (kind != _TREE_LIST and kind != _TREE_TUPLE) or (fields != 2 and fields != 3) or at + fields >= n:
            raise Error(_NAMES_FORM)
        var handle = _names_handle(v, at + 1)
        if handle < 1:
            raise Error("ValueError: handle must be >= 1")
        if (Int(v.exact[2 * (at + 2)]) & 255) != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: a tensor name must be a string")
        var layout = WI_LAYOUT_AS_IS
        if fields == 3:
            if (Int(v.exact[2 * (at + 3)]) & 255) != SCHEMA_VALUE_TEXT or v.texts[at + 3] != "transpose":
                raise Error("ValueError: the third item of a names entry must be 'transpose'")
            layout = WI_LAYOUT_TRANSPOSE
        out.handles.append(handle)
        out.names.append(v.texts[at + 2].copy())
        out.layouts.append(layout)
        at += 1 + fields
    return out^


def _source_kind(source: String, path: Bool) raises -> String:
    """The door's source rule (:181-186): None takes 'safetensors' for a path and 'torch' for a mapping."""
    var kind = source.copy()
    if kind.byte_length() == 0:
        kind = String("safetensors") if path else String("torch")
    if kind != "torch" and kind != "safetensors":
        raise Error("ValueError: source must be 'torch' or 'safetensors'")
    if (kind == "safetensors") != path:
        raise Error("TypeError: safetensors takes a path; torch takes a mapping of names to tensors")
    return kind^


def _weights_record(mut recs: List[Int], target: Int, layout: Int, addr: Int, offset: Int, dtype: Int, size: Int,
                    dims: List[Int], unit: Int, strides: List[Int]) raises:
    """One import record (autograd/weight_import.mojo: [target, 0, layout, address, offset, dtype, item size, rank,
    dims..., stride unit, strides...]; the door's `_record` :155-171)."""
    var nd = len(dims)
    if nd < 1:
        raise Error("ValueError: a weight must have one or more dimensions")
    recs.append(target)
    recs.append(0)
    recs.append(layout)
    recs.append(addr)
    recs.append(offset)
    recs.append(dtype)
    recs.append(size)
    recs.append(nd)
    for k in range(nd):  # small-loop(nd: the weight's rank): metadata only
        if dims[k] < 1:
            raise Error("ValueError: dimension must be >= 1")
        recs.append(dims[k])
    recs.append(unit)
    for k in range(nd):  # small-loop(nd: the weight's rank): metadata only
        recs.append(strides[k] if unit != WI_STRIDE_C else 0)


# ---------------------------------------------------------------- a checkpoint path


struct _Mapped(Movable):
    """The files of one load, mapped read-only (the door's `mapped_byte_array`), unmapped when the load ends."""
    var addresses: List[Int]
    var sizes: List[Int]

    def __init__(out self):
        self.addresses = List[Int]()
        self.sizes = List[Int]()

    def __deinit__(deinit self):
        for k in range(len(self.addresses)):  # small-loop(the mapped checkpoint files: one to a few shards)
            if self.addresses[k] != 0:
                _ = external_call["munmap", c_int](self.addresses[k], self.sizes[k])


def _map_file(path: String, size: Int) raises -> Int:
    """`path` mapped read-only (PROT_READ, MAP_PRIVATE): its address, 0 for an empty file."""
    if size <= 0:
        return 0
    var target = path.copy()
    var cwd_fd = -100  # AT_FDCWD
    var flags = 0x80000  # O_RDONLY | O_CLOEXEC
    comptime if CompilationTarget.is_macos():
        cwd_fd = -2
        flags = 0x1000000
    var fd = Int(external_call["openat", c_int, num_fixed_args=3](c_int(cwd_fd),
        target.as_c_string_span().ptr(), c_int(flags), c_int(0)))
    if fd < 0:
        raise Error("FileNotFoundError: safetensors file does not exist: " + path)
    var address = external_call["mmap", Int](Int(0), size, c_int(1), c_int(2), c_int(fd), Int(0))
    _ = external_call["close", c_int](c_int(fd))
    if address == -1 or address == 0:
        raise Error("OSError: cannot map the safetensors file " + path)
    return address


def _strip_slash(path: String) -> String:
    # the end past the trailing slashes found first, then ONE slice (no string rebuilt per slash)
    var end = path.byte_length()
    var bytes = path.as_bytes()
    while end > 1 and bytes[end - 1] == UInt8(ord("/")):  # small-loop(the trailing slashes of one path)
        end -= 1
    return String(path[byte=0:end])


def _checkpoint_files(path: String, mut expected: List[String]) raises -> List[String]:
    """The door's `_checkpoint` (:44-78) file list: a directory's index shards (in the index's order, each once), its
    `model.safetensors`, or its one .safetensors file; else the path itself. `expected`: the index's tensor names."""
    var files = List[String]()
    if not isdir(path):
        files.append(path.copy())
        return files^
    var base = _strip_slash(path)
    var index = base + "/" + IMPORT_SAFETENSORS_INDEX_NAME
    if isfile(index):
        var raw = List[UInt8]()
        with open(index, "r") as fh:
            raw = fh.read_bytes()
        var doc = JsonDoc()
        var root = json_parse(doc, raw)
        var wm = json_member(doc, root, "weight_map") if doc.kind[root] == JSON_OBJECT else -1
        if wm < 0 or doc.kind[wm] != JSON_OBJECT or json_count(doc, wm) == 0:
            raise Error("ValueError: safetensors index has no weight_map")
        var seen = Dict[String, Int]()
        for k in range(json_count(doc, wm)):  # driver-loop: over the index's weight names
            var node = json_item(doc, wm, k)
            if doc.kind[node] != JSON_STRING:
                raise Error("ValueError: safetensors index has no weight_map")
            var full = base + "/" + doc.text[node]
            expected.append(doc.names[wm][k].copy())
            if full not in seen:
                seen[full] = 1
                files.append(full^)
    elif isfile(base + "/" + IMPORT_SAFETENSORS_SINGLE_NAME):
        files.append(base + "/" + IMPORT_SAFETENSORS_SINGLE_NAME)
    else:
        for entry in listdir(path):  # driver-loop: over the checkpoint directory's entries
            if entry.endswith(".safetensors"):
                files.append(base + "/" + entry)
        if len(files) != 1:
            raise Error("FileNotFoundError: checkpoint directory needs one safetensors file or "
                        "model.safetensors.index.json")
    return files^


struct WeightsCheckpoint(Movable):
    """An opened checkpoint (the door's `_checkpoint` :44-97 result, typed): its files' headers, the files mapped
    read-only (released with this value: keep it alive until the cast that reads the records is done), and every
    tensor's (file, record) by name, `names` in the door's dict order (shard order, then each header's order).
    Session.load_weights and Sequential.load_state_dict open one per call."""
    var mapped: _Mapped
    var files: List[StFile]
    var names: List[String]
    var where_file: Dict[String, Int]
    var where_info: Dict[String, Int]

    def __init__(out self):
        self.mapped = _Mapped()
        self.files = List[StFile]()
        self.names = List[String]()
        self.where_file = Dict[String, Int]()
        self.where_info = Dict[String, Int]()

    def has(self, name: String) -> Bool:
        return name in self.where_file

    def record(self, name: String, target: Int, slot: Int, layout: Int) raises -> List[Int]:
        """The import record of tensor `name` (the door's `_record` checkpoint branch :111-127): its dtype, its
        extent checked against the shape and the file, its address in the mapping; `slot` word 1 (a model's weight
        or bias slot; 0 for a session)."""
        var at = self.where_file.get(name)
        if not at:
            raise Error("ValueError: load_weights source has no tensor '" + name + "'")
        var f = at.value()
        ref info = self.files[f].infos[self.where_info[name]]
        var dt = _dtype(info.dtype)
        var n = 1
        for d in range(len(info.shape)):  # small-loop(the weight's rank): byte extent validation
            if info.shape[d] < 1:
                raise Error("ValueError: dimension must be >= 1")
            n *= info.shape[d]
        var first = self.files[f].data_start + info.begin
        if info.end - info.begin != n * dt[1] or self.files[f].data_start + info.end > self.mapped.sizes[f]:
            raise Error("ValueError: safetensors tensor extent disagrees with shape or file length: " + name)
        var recs = List[Int]()
        _weights_record(recs, target, layout, self.mapped.addresses[f], first, dt[0], dt[1], info.shape,
                        WI_STRIDE_C, List[Int]())
        recs[1] = slot
        return recs^


def weights_checkpoint_open(path: String) raises -> WeightsCheckpoint:
    """The checkpoint at `path` opened once (module note): the files found, each header admitted by the one reader,
    each file mapped, the names merged (a name in two shards and an index naming an absent tensor refused in the
    door's words)."""
    if path.byte_length() == 0:
        raise Error("ValueError: path must be a non-empty path")
    var expected = List[String]()
    var files = _checkpoint_files(path, expected)
    var ck = WeightsCheckpoint()
    for f in range(len(files)):  # driver-loop: over the checkpoint's files (one header read and one mapping each)
        if not isfile(files[f]):
            raise Error("FileNotFoundError: safetensors file does not exist: " + files[f])
        var size = getsize(files[f])
        if size < 8:
            raise Error("ValueError: safetensors file has no header")
        var header = st_file_open(files[f])
        ck.mapped.addresses.append(_map_file(files[f], size))
        ck.mapped.sizes.append(size)
        for i in range(len(header.infos)):  # driver-loop: over one shard's tensor metadata
            var name = header.infos[i].name.copy()
            if name in ck.where_file:
                raise Error("ValueError: tensor appears in two checkpoint shards: " + name)
            ck.where_file[name] = f
            ck.where_info[name] = i
            ck.names.append(name^)
        ck.files.append(header^)
    for k in range(len(expected)):  # driver-loop: over the index's declarations
        if expected[k] not in ck.where_file:
            raise Error("ValueError: safetensors index names a tensor absent from its shards: " + expected[k])
    return ck^


def weights_checkpoint_load[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, path: String, handles: List[Int], names: List[String], layouts: List[Int],
) raises -> List[Int]:
    """The checkpoint at `path` into the session's tensors `handles` (module note): opened once, one record per
    requested name, then `session_load_weights`. Answers the handles in the order given. The Python door calls this
    for a path (its own (handle, name) parsing first: Python objects)."""
    var ck = weights_checkpoint_open(path)
    var recs = List[Int]()
    for k in range(len(names)):  # driver-loop: over the requested named tensors (one record each, metadata)
        var one = ck.record(names[k], handles[k], 0, layouts[k])
        for w in range(len(one)):  # small-loop(one record's words: 9 + 2 * rank)
            recs.append(one[w])
    _ = session_load_weights[E, KIND](sid, recs, names)
    _ = len(ck.names)  # the cast read the mappings: they are released only after it (the door's owners)
    _ = ck^
    return handles.copy()


def session_weights_checkpoint[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, path: String, source: String, names: SchemaValue,
) raises -> List[Int]:
    """Session.load_weights(path, names, source=) through the C library for a path: the door's source rule, the names'
    C form parsed, then `weights_checkpoint_load`."""
    _ = _source_kind(source, True)
    var parsed = weights_names_parse(names)
    return weights_checkpoint_load[E, KIND](sid, path, parsed.handles, parsed.names, parsed.layouts)


# ---------------------------------------------------------------- the caller's named arrays (source='torch')


def _array_name(keys: Int, i: Int) raises -> String:
    """The caller's name of array i (a NUL-ended UTF-8 key)."""
    var at = _IP(unsafe_from_address=keys)[unsafe_offset=i]
    if at == 0:
        raise Error("TypeError: a tensor name must be a string")
    var p = _U8P(unsafe_from_address=at)
    var n = 0
    while p[unsafe_offset=n] != 0:  # small-loop(one name's bytes)
        n += 1
    var bytes = List[UInt8](capacity=n)
    for b in range(n):  # small-loop(one name's bytes)
        bytes.append(p[unsafe_offset=b])
    return String(unsafe_from_utf8=bytes^)


def session_weights_named_arrays[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, source: String, names: SchemaValue, arrays: Int, count: Int, ranks: Int, shapes: Int, dtypes: Int,
    keys: Int,
) raises -> List[Int]:
    """Session.load_weights(None, names, source='torch') through the C library: Python's mapping of names to tensors
    is the caller's NAMED array block (module note); each array is read in place (its address, its row-major or
    column-major extents, its dtype word), one record each, then `session_load_weights`. The door's words for a
    mapping (:181-210; a non-float array as the door refuses a non-float tensor)."""
    _ = _source_kind(source, False)
    if keys == 0 or arrays == 0 or count == 0:
        raise Error("TypeError: source='torch' takes a mapping of names to tensors")
    var by_name = Dict[String, Int]()
    for j in range(count):  # driver-loop: over the caller's named arrays (their names, once)
        by_name[_array_name(keys, j)] = j
    var parsed = weights_names_parse(names)
    var recs = List[Int]()
    for k in range(len(parsed.names)):  # driver-loop: over the requested named tensors (one record each, metadata)
        var at = by_name.get(parsed.names[k])
        if not at:
            raise Error("ValueError: load_weights source has no tensor '" + parsed.names[k] + "'")
        var j = at.value()
        var word = Int(_I64P(unsafe_from_address=dtypes)[unsafe_offset=j])
        var code = word & MEMBER_DTYPE_MASK
        var dtype = 0
        var size = 0
        if code == MEMBER_F32:
            dtype = 11
            size = 4
        elif code == MEMBER_F64:
            dtype = 12
            size = 8
        elif code == _DTYPE_F16:
            dtype = 23
            size = 2
        elif code == MEMBER_BF16:
            dtype = WI_DTYPE_BF16
            size = 2
        else:
            raise Error("TypeError: a weight must be float16, bfloat16, float32 or float64")
        var rank = Int(_I64P(unsafe_from_address=ranks)[unsafe_offset=j]) if ranks != 0 else 0
        var dims = List[Int](capacity=max(rank, 0))
        if rank > 0:
            var extents = _I64P(unsafe_from_address=_IP(unsafe_from_address=shapes)[unsafe_offset=j])
            for d in range(rank):  # small-loop(the array's rank): metadata only
                dims.append(Int(extents[unsafe_offset=d]))
        var unit = WI_STRIDE_C
        var strides = List[Int]()
        if (word & _LAYOUT_COLUMN_MAJOR) != 0 and rank > 1:
            # a column-major array: its item strides (axis 0 fastest), read through them as the door reads a
            # NumPy array's strides
            unit = WI_STRIDE_ITEMS
            strides = List[Int](length=rank, fill=0)
            var step = 1
            for d in range(rank):  # small-loop(the array's rank): metadata only
                strides[d] = step
                step *= dims[d]
        _weights_record(recs, parsed.handles[k], parsed.layouts[k], _IP(unsafe_from_address=arrays)[unsafe_offset=j], 0, dtype,
                        size, dims, unit, strides)
    _ = session_load_weights[E, KIND](sid, recs, parsed.names)
    return parsed.handles.copy()
