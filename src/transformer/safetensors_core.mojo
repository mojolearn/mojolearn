# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SAFETENSORS READER IN CORE (lane LM3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.7, 10): the work of
bindings/causal_checkpoint_door.mojo (`safetensors_init_binding` :315, `_safetensors_read` :437,
`checkpoint_open_binding` :499, `_checkpoint_index` :589, `checkpoint_read_binding` :643) as typed Mojo with no Python
object: models.SafetensorsFile, models.Checkpoint and models.safetensors.TensorInfo of the C library
(transformer/causal_member.mojo).

ONE BODY. Every decision is transformer/checkpoint_plan.mojo's (the door's RUN, moved into core by this lane): the
header length and its bound, a tensor's offsets inside the data section, a TensorInfo's count and byte size, the read
plan (dtype by name, widen or bits, the storage code); the half widening is core/causal_checkpoint_impl.mojo
`checkpoint_widen_halves` (the door's). The dtype rows are the generated core/import_formats_table.mojo's.

  st_file_open(path)                    the header read and admitted (the door's init): the TensorInfo records in the
                                        header's order (`__metadata__` popped, kept as its JSON text)
  st_file_read(file, name, bf16)        one tensor read from the file (the door reads an mmap slice; this reads the same
                                        byte range with one seek and one read): F32 / I32 / I64 as stored, F16 and BF16
                                        widened to float32, BF16 with bf16="bits" as its uint16 bits (dtype BF16)
  st_checkpoint_open(path)              a directory (model.safetensors.index.json and its shards, or model.safetensors,
                                        or its one .safetensors file) or one file, as the door's `checkpoint_open`
  st_checkpoint_index(ck)               the shards opened and their records merged once (the door's `_checkpoint_index`)
  st_checkpoint_read(ck, name, bf16)    the tensor from its shard

THE WORDS are the door's (FileNotFoundError, KeyError, TypeError, ValueError texts), so a C caller sees what a Python
caller sees.

Cost (AGENTS.md "Care"): the header once per file open (the door's); a read is one seek and one read of exactly the
tensor's bytes into the buffer that becomes the caller's RESULT field (no second copy for a stored dtype; the half
widening writes the float32 buffer once, across the host's cores, as the door's). The shards are opened once per
checkpoint and kept. Serial by nature: one file's header, one tensor's bytes per call (the widening is parallel).
"""
from std.builtin.sort import sort
from std.os import listdir
from std.os.path import getsize, isdir, isfile
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_parse, json_member, json_count,
    json_item, json_number_int, json_write,
)
from transformer.causal_checkpoint_impl import checkpoint_widen_halves
from core.import_formats_table import IMPORT_SAFETENSORS_INDEX_NAME, IMPORT_SAFETENSORS_SINGLE_NAME
from transformer.checkpoint_plan import (
    checkpoint_header_length, checkpoint_offsets_check, checkpoint_info_count, checkpoint_read_plan,
    checkpoint_row_major, checkpoint_itemsize,
)

#: the dtype words of a read tensor (core/member_abi.mojo MEMBER_F32 / _I32 / _I64 and THE ONE dtype table's BF16)
comptime ST_F32 = 0
comptime ST_I32 = 2
comptime ST_I64 = 3
comptime ST_BF16 = 7


struct StInfo(Copyable, Movable):
    """One header entry (Python's TensorInfo): name, dtype (the safetensors spelling), shape, begin / end (offsets
    into the data section), file (the path), count (the element count `checkpoint_info_count` admitted)."""
    var name: String
    var dtype: String
    var shape: List[Int]
    var begin: Int
    var end: Int
    var file: String
    var count: Int

    def __init__(out self):
        """An empty record (a state slot that holds none)."""
        self.name = String()
        self.dtype = String()
        self.shape = List[Int]()
        self.begin = 0
        self.end = 0
        self.file = String()
        self.count = 0

    def __init__(out self, var name: String, var dtype: String, var shape: List[Int], begin: Int, end: Int,
                 var file: String) raises:
        self.count = checkpoint_info_count(dtype, shape, begin, end)
        self.name = name^
        self.dtype = dtype^
        self.shape = shape^
        self.begin = begin
        self.end = end
        self.file = file^

    def nbytes(self) -> Int:
        """TensorInfo.nbytes: end - begin."""
        return self.end - self.begin


struct StTensor(Movable):
    """One tensor read: its dtype word (ST_*), its shape and its row-major bytes."""
    var dtype: Int
    var shape: List[Int]
    var data: List[UInt8]

    def __init__(out self):
        self.dtype = ST_F32
        self.shape = List[Int]()
        self.data = List[UInt8]()


struct StFile(Copyable, Movable):
    """One .safetensors file (Python's SafetensorsFile): its records in the header's order and by name, the data
    section's start and size, the `__metadata__` JSON text ("" for none)."""
    var path: String
    var infos: List[StInfo]
    var by_name: Dict[String, Int]
    var data_start: Int
    var data_size: Int
    var metadata: String

    def __init__(out self):
        self.path = String()
        self.infos = List[StInfo]()
        self.by_name = Dict[String, Int]()
        self.data_start = 0
        self.data_size = 0
        self.metadata = String()

    def find(self, name: String) -> Int:
        """The record index of `name`, -1 for none."""
        var at = self.by_name.get(name)
        if at:
            return at.value()
        return -1


def _st_read_range(path: String, first: Int, count: Int) raises -> List[UInt8]:
    """`count` bytes of `path` from byte `first` (one open, one seek, one read)."""
    var data = List[UInt8]()
    if count == 0:
        return data^
    with open(path, "r") as fh:
        if first > 0:
            _ = fh.seek(first)
        data = fh.read_bytes(count)
    if len(data) != count:
        raise Error("ValueError: safetensors file changed after header admission")
    return data^


def _st_string(doc: JsonDoc, node: Int) raises -> String:
    if node < 0 or doc.kind[node] != JSON_STRING:
        raise Error("TypeError: model metadata requires an exact string")
    return doc.text[node].copy()


def _st_int(doc: JsonDoc, node: Int) raises -> Int:
    if node < 0 or doc.kind[node] != JSON_NUMBER:
        raise Error("TypeError: model metadata requires an exact integer")
    return json_number_int(doc, node)


def st_file_open(path: String) raises -> StFile:
    """The door's `safetensors_init_binding` (:315-378): the header read once, every entry admitted, in order."""
    if path.byte_length() == 0:
        raise Error("ValueError: path must be a non-empty path")
    if not isfile(path):
        raise Error("FileNotFoundError: safetensors file does not exist")
    var total = getsize(path)
    var head = _st_read_range(path, 0, 8) if total >= 8 else List[UInt8]()
    var n = checkpoint_header_length(head)
    if 8 + n > total:
        raise Error("safetensors: header is truncated")
    var raw = _st_read_range(path, 8, n)
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if doc.kind[root] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    var f = StFile()
    f.path = path
    f.data_start = 8 + n
    f.data_size = total - 8 - n
    for k in range(json_count(doc, root)):  # driver-loop: over the header's entries (validated before publishing)
        var name = doc.names[root][k].copy()
        var entry = json_item(doc, root, k)
        if name == "__metadata__":
            if doc.kind[entry] != JSON_NULL:
                var text = List[UInt8]()
                json_write(doc, entry, text)
                f.metadata = String(StringSlice(unsafe_from_utf8=Span(text)))
            continue
        if doc.kind[entry] != JSON_OBJECT:
            raise Error("TypeError: model metadata requires an exact dictionary")
        var dtype_node = json_member(doc, entry, "dtype")
        var shape_node = json_member(doc, entry, "shape")
        var offsets = json_member(doc, entry, "data_offsets")
        if dtype_node < 0 or shape_node < 0 or offsets < 0:
            raise Error("safetensors: tensor " + name + " lacks dtype/shape/data_offsets")
        if doc.kind[offsets] != JSON_ARRAY:
            raise Error("TypeError: model metadata requires exact list or tuple storage")
        if json_count(doc, offsets) != 2:
            raise Error("safetensors: data_offsets requires a pair")
        var begin = _st_int(doc, json_item(doc, offsets, 0))
        var end = _st_int(doc, json_item(doc, offsets, 1))
        checkpoint_offsets_check(name, begin, end, total, n)
        if doc.kind[shape_node] != JSON_ARRAY:
            raise Error("TypeError: model metadata requires exact list or tuple storage")
        var shape = List[Int](capacity=json_count(doc, shape_node))
        for j in range(json_count(doc, shape_node)):  # small-loop(one tensor's dimensions)
            shape.append(_st_int(doc, json_item(doc, shape_node, j)))
        f.by_name[name] = len(f.infos)
        f.infos.append(StInfo(name, _st_string(doc, dtype_node), shape^, begin, end, path))
    _st_spans_disjoint(f)
    return f^


def _st_spans_disjoint(f: StFile) raises:
    """No two tensors' data ranges overlap (lane w464, 2026-12-17: the format lays them end to end and the reference
    library refuses any other layout, so no valid file is refused; two names over one range would let a write through
    one tensor show in another). Once per file open, after every entry is admitted (`checkpoint_offsets_check` has put
    each range inside the data section): the begins and the ends sorted apart, then one pass. The ranges are disjoint
    exactly when every begin after the first is at or past the end before it in sorted order (a zero-length tensor
    overlaps nothing)."""
    var n = len(f.infos)
    if n < 2:
        return
    var begins = List[Int](capacity=n)
    var ends = List[Int](capacity=n)
    for i in range(n):  # driver-loop: over the header's tensors, once per file open
        begins.append(f.infos[i].begin)
        ends.append(f.infos[i].end)
    sort(begins)
    sort(ends)
    for i in range(1, n):  # driver-loop: over the header's tensors, once per file open
        if begins[i] < ends[i - 1]:
            raise Error("ValueError: safetensors: two tensors' data_offsets overlap")


def st_read_info(info: StInfo, data_start: Int, data_size: Int, bf16: String) raises -> StTensor:
    """The door's `_safetensors_read` (:437-471) of one admitted record: the plan (`checkpoint_read_plan`), the bytes
    of its range, then the widening or the bits form."""
    var plan = checkpoint_read_plan(info.name, info.dtype, bf16, info.begin, info.end, data_start, data_size,
                                    len(info.shape))
    var t = StTensor()
    t.shape = info.shape.copy()
    var raw = _st_read_range(info.file, plan.first, plan.last - plan.first)
    # the door's PACK check (`_checkpoint_array_from`): the C-order shape holds exactly the stored elements
    var itemsize = checkpoint_itemsize(info.dtype)
    _ = checkpoint_row_major(info.shape, itemsize, len(raw) // itemsize)
    if plan.widen:
        t.dtype = ST_F32
        # every word is written by the widening below: no zero fill first (audit-lm)
        t.data = List[UInt8](unsafe_uninit_length=info.count * 4)
        if info.count != 0:
            var source = MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
            var dest = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(t.data.unsafe_ptr()))
            checkpoint_widen_halves(source, dest, info.count, info.dtype)
        _ = len(raw)  # named after the widening read it
        return t^
    if plan.code == "f":
        t.dtype = ST_F32
    elif plan.code == "q":
        t.dtype = ST_I64
    elif plan.code == "H":
        t.dtype = ST_BF16  # the uint16 bits (bf16="bits"; a 2-D tensor is Python's BF16Weight of these bits)
    else:
        t.dtype = ST_I32
    t.data = raw^
    return t^


def st_file_read(f: StFile, name: String, bf16: String) raises -> StTensor:
    """SafetensorsFile.read(name, bf16=...)."""
    var at = f.find(name)
    if at < 0:
        raise Error("KeyError: safetensors holds no tensor " + name)
    return st_read_info(f.infos[at], f.data_start, f.data_size, bf16)


struct StCheckpoint(Copyable, Movable):
    """Python's Checkpoint: the shard paths (sorted), the index's weight map (name -> shard path, in the index's
    order), the root, the opened shards (kept until `close`) and the merged records (built once)."""
    var root: String
    var paths: List[String]
    var map_names: List[String]
    var map_files: List[String]
    var files: List[StFile]
    var file_of: Dict[String, Int]
    var indexed: Bool
    var names: List[String]
    var where_file: List[Int]
    var where_info: List[Int]
    var by_name: Dict[String, Int]

    def __init__(out self):
        self.root = String()
        self.paths = List[String]()
        self.map_names = List[String]()
        self.map_files = List[String]()
        self.files = List[StFile]()
        self.file_of = Dict[String, Int]()
        self.indexed = False
        self.names = List[String]()
        self.where_file = List[Int]()
        self.where_info = List[Int]()
        self.by_name = Dict[String, Int]()


def _st_strip_slash(path: String) -> String:
    # the end past the trailing slashes found first, then ONE slice (no string rebuilt per slash)
    var end = path.byte_length()
    var bytes = path.as_bytes()
    while end > 1 and bytes[end - 1] == UInt8(ord("/")):  # small-loop(the trailing slashes of one path)
        end -= 1
    return String(path[byte=0:end])


def _st_sorted(var names: List[String]) -> List[String]:
    """Python's `list.sort()` of str paths (code-point order: UTF-8 byte order is the same)."""
    for i in range(1, len(names)):  # small-loop(a checkpoint's shard paths: an insertion sort of a handful)
        var j = i
        while j > 0 and names[j] < names[j - 1]:
            var t = names[j].copy()
            names[j] = names[j - 1].copy()
            names[j - 1] = t^
            j -= 1
    return names^


def st_checkpoint_open(path: String) raises -> StCheckpoint:
    """The door's `checkpoint_open_binding` (:499-567)."""
    if path.byte_length() == 0:
        raise Error("ValueError: path must be a non-empty path")
    var ck = StCheckpoint()
    ck.root = path
    if isdir(path):
        var base = _st_strip_slash(path)
        var index = base + "/" + IMPORT_SAFETENSORS_INDEX_NAME
        var single = base + "/" + IMPORT_SAFETENSORS_SINGLE_NAME
        if isfile(index):
            var raw = _st_read_range(index, 0, getsize(index))
            var doc = JsonDoc()
            var root = json_parse(doc, raw)
            if doc.kind[root] != JSON_OBJECT:
                raise Error("TypeError: model metadata requires an exact dictionary")
            var wm = json_member(doc, root, "weight_map")
            if wm < 0 or doc.kind[wm] != JSON_OBJECT:
                raise Error("TypeError: model metadata requires an exact dictionary")
            if json_count(doc, wm) == 0:
                raise Error("safetensors: index has no weight_map")
            var unique = List[String]()
            var seen = Dict[String, Int]()
            for k in range(json_count(doc, wm)):  # driver-loop: over the index's weight names
                var filename = _st_string(doc, json_item(doc, wm, k))
                if not filename.startswith("/"):
                    filename = base + "/" + filename
                if not isfile(filename):
                    raise Error("FileNotFoundError: checkpoint index names shard that does not exist: " + filename)
                ck.map_names.append(doc.names[wm][k].copy())
                ck.map_files.append(filename)
                if filename not in seen:
                    seen[filename] = 1
                    unique.append(filename)
            ck.paths = _st_sorted(unique^)
        elif isfile(single):
            ck.paths.append(single)
        else:
            var found = List[String]()
            for entry in listdir(path):  # driver-loop: over the directory's entries (one .safetensors file wanted)
                if entry.endswith(".safetensors"):
                    found.append(base + "/" + entry)
            if len(found) != 1:
                raise Error("FileNotFoundError: checkpoint holds neither model.safetensors nor "
                            "model.safetensors.index.json (shard files alone are not an index)")
            ck.paths = found^
    elif isfile(path):
        ck.paths.append(path)
        var cut = path.rfind("/")
        ck.root = String(path[byte = 0 : cut]) if cut > 0 else (String("/") if cut == 0 else String("."))
    else:
        raise Error("FileNotFoundError: checkpoint path does not exist")
    return ck^


def st_checkpoint_direct(files_raw: List[UInt8], map_raw: List[UInt8], root: String) raises -> StCheckpoint:
    """Python's direct `Checkpoint(files, weight_map, root)` (bindings/causal_checkpoint_door.mojo
    `checkpoint_init_binding` :480-496; lane parity-nn): the shard paths as given, the weight map (tensor name ->
    shard path) as given, the root; nothing is opened here (a shard opens on first use, as for `st_checkpoint_open`).
    The list and the dict cross the C library as their JSON texts (HFConfig's data rule), parsed once here."""
    var ck = StCheckpoint()
    ck.root = root
    var fdoc = JsonDoc()
    var files = json_parse(fdoc, files_raw)
    if fdoc.kind[files] != JSON_ARRAY:
        raise Error("TypeError: model metadata requires an exact list")
    for k in range(json_count(fdoc, files)):  # driver-loop: over the shard paths (construction, once)
        ck.paths.append(_st_string(fdoc, json_item(fdoc, files, k)))
    var mdoc = JsonDoc()
    var wm = json_parse(mdoc, map_raw)
    if mdoc.kind[wm] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    for k in range(json_count(mdoc, wm)):  # driver-loop: over the weight names (construction, once)
        ck.map_names.append(mdoc.names[wm][k].copy())
        ck.map_files.append(_st_string(mdoc, json_item(mdoc, wm, k)))
    return ck^


def _st_checkpoint_file(mut ck: StCheckpoint, path: String) raises -> Int:
    """The shard at `path`, opened once and kept (the door's `_checkpoint_file`)."""
    var at = ck.file_of.get(path)
    if at:
        return at.value()
    ck.files.append(st_file_open(path))
    ck.file_of[path] = len(ck.files) - 1
    return len(ck.files) - 1


def st_checkpoint_index(mut ck: StCheckpoint) raises:
    """The door's `_checkpoint_index` (:589-619): every shard's records merged in shard order, once; each index entry
    checked against the shard holding it."""
    if ck.indexed:
        return
    for p in range(len(ck.paths)):  # driver-loop: load and index each shard once
        var path = ck.paths[p].copy()  # one path per shard, once per checkpoint: the call mutates ck
        var fi = _st_checkpoint_file(ck, path)
        for i in range(len(ck.files[fi].infos)):  # driver-loop: merge one shard's records
            var name = ck.files[fi].infos[i].name.copy()
            if name in ck.by_name:
                raise Error("safetensors: tensor " + name + " appears in both shards")
            ck.by_name[name] = len(ck.names)
            ck.names.append(name)
            ck.where_file.append(fi)
            ck.where_info.append(i)
    for k in range(len(ck.map_names)):  # driver-loop: validate each weight-to-shard index reference
        var at = ck.by_name.get(ck.map_names[k])
        if not at or ck.files[ck.where_file[at.value()]].path != ck.map_files[k]:
            raise Error("safetensors: index maps " + ck.map_names[k] + " to a shard that does not hold it")
    ck.indexed = True


def st_checkpoint_info(mut ck: StCheckpoint, name: String) raises -> StInfo:
    """Checkpoint.info(name)."""
    st_checkpoint_index(ck)
    var at = ck.by_name.get(name)
    if not at:
        raise Error("KeyError: checkpoint holds no tensor " + name)
    var k = at.value()
    return ck.files[ck.where_file[k]].infos[ck.where_info[k]].copy()


def st_checkpoint_read(mut ck: StCheckpoint, name: String, bf16: String) raises -> StTensor:
    """Checkpoint.read(name, bf16=...): the record's shard, then its read."""
    st_checkpoint_index(ck)
    var at = ck.by_name.get(name)
    if not at:
        raise Error("KeyError: checkpoint holds no tensor " + name)
    var k = at.value()
    ref f = ck.files[ck.where_file[k]]
    return st_read_info(f.infos[ck.where_info[k]], f.data_start, f.data_size, bf16)


def st_checkpoint_close(mut ck: StCheckpoint):
    """Checkpoint.close(): the opened shards dropped (a later read opens them again, as the door's)."""
    ck.files = List[StFile]()
    ck.file_of = Dict[String, Int]()
    ck.indexed = False
    ck.names = List[String]()
    ck.where_file = List[Int]()
    ck.where_info = List[Int]()
    ck.by_name = Dict[String, Int]()
