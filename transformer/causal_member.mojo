# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HUGGING FACE MODEL FAMILY (72, LM_CAUSAL) AS A MEMBER (lane LM3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md
2.7, 3, 8, 10, 14 row LM3): the readers and records of `mojolearn.models` as states of the C library made by name
(core/schema/lm_causal.json), with no Python object and no table a Python image publishes.

THE KINDS (NEW word 0, the schema's "fixed"):
  3 Checkpoint          `Checkpoint.open(path)` (the named constructor, grammar C56; its path a C58 "read" path): a
                        single file, a directory holding model.safetensors, model.safetensors.index.json and its shards,
                        or its one .safetensors file (transformer/safetensors_core.mojo `st_checkpoint_open`)
  4 SafetensorsFile     `SafetensorsFile(path)`: the header read and admitted at construction (`st_file_open`)
  6 HFConfig            `HFConfig(data, path=None)` (data: the config dict's JSON text) and `HFConfig.from_json(path)`
                        (config.json, or the directory holding it): the JSON document parsed once and kept
  8 TensorInfo          `TensorInfo(name, dtype, shape, begin, end, file)` (the door's `_info_validate`), or minted by
                        a reader's `info(name)` (a C55 "state" output of this family, kind 8)
  0 CausalLM, 1 CausalLMState, 2 GenerationStream, 5 models.Tokenizer, 7 ModelPlan, 9 ParallelCausalLM: c_pending in
                        the schema (refused by the reader before this member, in the words written there); a NEW of
                        one of them is refused here in the same words should a caller reach it

THE METHODS (grammar C59: `call.block` the query, `call.values` the finals in the Python signature's order; the "data"
outputs appended to the caller's result sink, an "int" output written to dst 0, a "state" output minted in this store
and handed back as `call.out_state` / `call.out_state_kind`):
  Checkpoint / SafetensorsFile   0 names()  1 info(name)  2 contains(name) (Python's `in`)  3 read(name, *, bf16)
                                 4 close()
  HFConfig                       0 get(key, default=None)  1 getitem(key) (Python's [])  2 contains(key)  3 keys()
                                 4 to_dict()
THE ATTRIBUTES (EXPORT blocks, read by name today): HFConfig model_type (TEXT: the door's refusal when it is not a
str), path (TEXT, None: 0 x 0); TensorInfo name, dtype, file (TEXT), shape (I64 vector), begin, end, nbytes, size
(I64 scalars); SafetensorsFile path (TEXT); Checkpoint root (TEXT).

ONE BODY: every decision is the core's (transformer/safetensors_core.mojo, transformer/checkpoint_plan.mojo,
core/native_json_value.mojo); this file is the member's state store and its dispatch.

SECOND BINARY: compiled into the C library only. Its store is a process slot by name, `MojolearnLmCausalMemberStoreV1`
(a handle of another library's store is refused by its generation check). It holds host bytes only (paths, parsed
JSON, header records): no route, no device state, so a CPU and a GPU library in one process each keep their own
states and never read each other's.

Cost (AGENTS.md "Care"): every method is once per call (a name looked up in the record dictionary, one tensor read, one
JSON document written); nothing per element but the read's one copy into the RESULT buffer (and the widening of a
half tensor, parallel inside). Serial by nature: one file, one name, one document per call.
"""
from std.sys.info import size_of
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_I64, MEMBER_U8,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT,
    MEMBER_OP_OUTPUTS, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_DTYPE_TEXT,
)
from core.member_schema_text import schema_float_repr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import (
    JsonDoc, JSON_STRING, JSON_OBJECT, json_parse, json_member, json_count, json_item, json_write, json_escape_into,
)
from core.result_store import ResultArray
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from std.os.path import isdir, isfile, getsize
from transformer.hf_config_plan import hf_str_repr
from transformer.safetensors_core import (
    StInfo, StFile, StTensor, StCheckpoint, st_file_open, st_file_read, st_read_info, st_checkpoint_open,
    st_checkpoint_index, st_checkpoint_info, st_checkpoint_read, st_checkpoint_close,
)

comptime LM_CAUSAL_KIND_CAUSAL_LM = 0
comptime LM_CAUSAL_KIND_STATE = 1
comptime LM_CAUSAL_KIND_STREAM = 2
comptime LM_CAUSAL_KIND_CHECKPOINT = 3
comptime LM_CAUSAL_KIND_SAFETENSORS = 4
comptime LM_CAUSAL_KIND_TOKENIZER = 5
comptime LM_CAUSAL_KIND_HFCONFIG = 6
comptime LM_CAUSAL_KIND_PLAN = 7
comptime LM_CAUSAL_KIND_TENSOR_INFO = 8
comptime LM_CAUSAL_KIND_PARALLEL = 9

#: the reader methods (Checkpoint and SafetensorsFile: the same queries)
comptime LM_Q_NAMES = 0
comptime LM_Q_INFO = 1
comptime LM_Q_CONTAINS = 2
comptime LM_Q_READ = 3
comptime LM_Q_CLOSE = 4
#: HFConfig's methods
comptime LM_Q_GET = 0
comptime LM_Q_GETITEM = 1
comptime LM_Q_HAS = 2
comptime LM_Q_KEYS = 3
comptime LM_Q_TO_DICT = 4

#: the EXPORT blocks (MEMBER_BLOCK_FAMILY + k): see the module note; one numbering for every kind
comptime LM_B_NAME = 0       # TensorInfo name / HFConfig model_type / SafetensorsFile path / Checkpoint root (TEXT)
comptime LM_B_DTYPE = 1      # TensorInfo dtype / HFConfig path (TEXT)
comptime LM_B_FILE = 2       # TensorInfo file (TEXT)
comptime LM_B_SHAPE = 3      # TensorInfo shape (I64 vector)
comptime LM_B_BEGIN = 4      # TensorInfo begin (I64 scalar)
comptime LM_B_END = 5        # TensorInfo end
comptime LM_B_NBYTES = 6     # TensorInfo nbytes
comptime LM_B_SIZE = 7       # TensorInfo size
comptime LM_BLOCK_COUNT = 8

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT
comptime _CHUNK = 64
comptime _INDEX_SPAN = 4294967296
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def lm_causal_kind_name(kind: Int) -> String:
    """The Python class name of a kind (the refusal words' class)."""
    if kind == LM_CAUSAL_KIND_CAUSAL_LM:
        return String("CausalLM")
    if kind == LM_CAUSAL_KIND_STATE:
        return String("CausalLMState")
    if kind == LM_CAUSAL_KIND_STREAM:
        return String("GenerationStream")
    if kind == LM_CAUSAL_KIND_CHECKPOINT:
        return String("Checkpoint")
    if kind == LM_CAUSAL_KIND_SAFETENSORS:
        return String("SafetensorsFile")
    if kind == LM_CAUSAL_KIND_TOKENIZER:
        return String("Tokenizer")
    if kind == LM_CAUSAL_KIND_HFCONFIG:
        return String("HFConfig")
    if kind == LM_CAUSAL_KIND_PLAN:
        return String("ModelPlan")
    if kind == LM_CAUSAL_KIND_TENSOR_INFO:
        return String("TensorInfo")
    return String("ParallelCausalLM")


# ---------------------------------------------------------------- the state store


struct LmCausalSlot(Copyable, Movable, Defaultable):
    """One state: its kind and whichever of the records it holds (empty for the others: an empty List or String
    allocates nothing). `text` holds the kind's TEXT words for an EXPORT view (kept until the next call)."""
    var live: Bool
    var generation: Int
    var kind: Int
    var path: String
    var file: StFile
    var checkpoint: StCheckpoint
    var info: StInfo
    var has_info: Bool
    var config_text: String
    var config_path: String
    var has_config_path: Bool
    var view_bytes: List[UInt8]
    var view_ints: List[Int64]

    def __init__(out self):
        self.live = False
        self.generation = 0
        self.kind = -1
        self.path = String()
        self.file = StFile()
        self.checkpoint = StCheckpoint()
        self.info = StInfo()
        self.has_info = False
        self.config_text = String()
        self.config_path = String()
        self.has_config_path = False
        self.view_bytes = List[UInt8]()
        self.view_ints = List[Int64]()


struct LmCausalStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[LmCausalSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[LmCausalSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[LmCausalStore, "MojolearnLmCausalMemberStoreV1", 2]
comptime _SlotPtr = MutPointer[LmCausalSlot, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk's buffer never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[LmCausalSlot]()


def _mint(var slot_in: LmCausalSlot) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live LM_CAUSAL member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[LmCausalSlot](length=_CHUNK, fill=LmCausalSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot_in.generation = slot[].generation + 1
        slot_in.live = True
        slot[] = slot_in^
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up handle is refused (never a stale read)."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            var empty = LmCausalSlot()
            empty.generation = slot[].generation
            slot[] = empty^
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------- the call's values (grammar C59)


struct LmCall(Movable):
    """The C59 delivery of one call, read once (the only place this member reads the appended MemberCall words
    `values` / `value_count` / `result_sink` / `dsts` / `dst_count`: NN1's wiring names them; one edit here if a
    name differs). `finals[i]` is the i-th param's given-or-default value, in the schema's (Python's) order."""
    var values: Int
    var count: Int
    var sink: Int
    var dsts: Int
    var dst_count: Int

    def __init__(out self, call: _CallPtr):
        self.values = call[].values
        self.count = call[].value_count
        self.sink = call[].result_sink
        self.dsts = call[].dsts
        self.dst_count = call[].dst_count

    def at(self, i: Int) raises -> SchemaValue:
        if i < 0 or i >= self.count or self.values == 0:
            raise Error("member ABI: an LM_CAUSAL method reads value " + String(i) + " of " + String(self.count))
        var p = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=self.values + i * size_of[SchemaValue]())
        return p[].copy()

    def text(self, i: Int, what: String) raises -> String:
        var v = self.at(i)
        if v.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: model metadata requires an exact string (" + what + ")")
        return v.text^

    def put(self, var field: ResultArray) raises:
        """A C55 "data" output appended to the caller's result sink."""
        if self.sink == 0:
            raise Error("member ABI: an LM_CAUSAL method answers in a RESULT; the call kept none")
        var sink = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=self.sink)
        sink[].append(field^)

    def put_int(self, k: Int, value: Int) raises:
        """A C55 "int" output: one int64 into dst `k` (NULL: not written)."""
        if k >= self.dst_count or self.dsts == 0:
            return
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=self.dsts + k * size_of[Int]())[]
        if at != 0:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[] = Int64(value)


def _bytes(s: String) -> List[UInt8]:
    var view = s.as_bytes()
    var out = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the bytes of one short text)
        out.append(view[i])
    return out^


def _json_field(var name: String, var bytes: List[UInt8]) -> ResultArray:
    """A JSON document as a U8 RESULT field (the schema's "text": "json")."""
    var n = len(bytes)
    return ResultArray(name^, MEMBER_U8, 1, n, 0, bytes^)


def _text_list_field(var name: String, names: List[String]) -> ResultArray:
    """A list of str as one TEXT RESULT field: the values NUL-ended, back to back (core/result_store.mojo)."""
    var data = List[UInt8]()
    for ref s in names:  # small-loop(the names of one file or document)
        var view = s.as_bytes()
        for i in range(len(view)):  # small-loop(the bytes of one name)
            data.append(view[i])
        data.append(UInt8(0))
    return ResultArray(name^, SCHEMA_DTYPE_TEXT, 1, len(names), 0, data^)


def _tensor_field(var t: StTensor) -> ResultArray:
    """A read tensor as the RESULT field `tensor`: its dtype, rank and extents (rows the first, cols the product of the
    others: the store's flat view; every extent kept for rank above 2)."""
    var rank = len(t.shape)
    var rows = t.shape[0] if rank > 0 else 1
    var cols = 0
    if rank > 1:
        cols = 1
        for k in range(1, rank):  # small-loop(the tensor's dimensions)
            cols *= t.shape[k]
    # the bytes leave the tensor by swap (AGENTS.md part 6: an owned field leaves its aggregate by swap, never `^`)
    var data = List[UInt8]()
    swap(data, t.data)
    var field = ResultArray(String("tensor"), t.dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = t.shape.copy()
    return field^


# ---------------------------------------------------------------- JSON of a value (HFConfig.get's default)


def _value_json(v: SchemaValue) raises -> List[UInt8]:
    """json.dumps of the default a C caller gave (a scalar, a text, None or a list of numbers)."""
    var out = List[UInt8]()
    if v.kind == SCHEMA_VALUE_NONE:
        return _bytes(String("null"))
    if v.kind == SCHEMA_VALUE_BOOL:
        return _bytes(String("true") if v.integer != 0 else String("false"))
    if v.kind == SCHEMA_VALUE_INT:
        return _bytes(String(Int(v.integer)))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return _bytes(schema_float_repr(v.number))
    if v.kind == SCHEMA_VALUE_TEXT:
        json_escape_into(out, v.text)  # the quotes are its own
        return out^
    if v.kind == SCHEMA_VALUE_NUMBERS:
        var s = String("[")
        for k in range(len(v.numbers)):  # small-loop(the elements of one default)
            if k > 0:
                s += ", "
            s += schema_float_repr(v.numbers[k])
        s += "]"
        return _bytes(s)
    raise Error("TypeError: HFConfig.get: a default of this kind has no JSON form through the C API")


# ---------------------------------------------------------------- NEW


def _strip(path: String) -> String:
    var out = path
    while out.byte_length() > 1 and out.endswith("/"):  # small-loop(the trailing slashes of one path)
        out = String(out[byte = 0 : out.byte_length() - 1])
    return out^


def _read_text(path: String) raises -> String:
    var data = List[UInt8]()
    with open(path, "r") as fh:
        data = fh.read_bytes()
    return String(StringSlice(unsafe_from_utf8=Span(data)))


def _config_doc(text: String, mut doc: JsonDoc) raises -> Int:
    """The configuration's document (the door's `model_dict` admission: an object)."""
    var raw = _bytes(text)
    var root = -1
    try:
        root = json_parse(doc, raw)
    except error:
        raise Error("ValueError: HFConfig: the config is not JSON text (" + String(error) + ")")
    if doc.kind[root] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    return root


def _new(call: _CallPtr) raises:
    """NEW (module note): the kind from NEW word 0; the constructor's finals from the C59 delivery."""
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: an LM_CAUSAL member takes its NEW words")
    var kind = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[0])
    var v = LmCall(call)
    var slot = LmCausalSlot()
    slot.kind = kind
    if kind == LM_CAUSAL_KIND_SAFETENSORS:
        slot.path = v.text(0, "path")
        slot.file = st_file_open(slot.path)
    elif kind == LM_CAUSAL_KIND_CHECKPOINT:
        # Checkpoint.open(path) (C56); the direct Checkpoint(files, weight_map, root) is c_pending in the schema
        slot.path = v.text(0, "path")
        slot.checkpoint = st_checkpoint_open(slot.path)
    elif kind == LM_CAUSAL_KIND_HFCONFIG:
        # HFConfig(data, path=None): finals [data, path]; HFConfig.from_json(path): finals [path] with NEW word 1 = 1
        var from_json = call[].param_count > 1 and MutPointer[Float64, MutUntrackedOrigin](
            unsafe_from_address=call[].params)[1] != 0.0
        if from_json:
            var path = v.text(0, "path")
            if isdir(path):
                path = _strip(path) + "/config.json"
            if not isfile(path):
                raise Error("FileNotFoundError: config.json does not exist")
            slot.config_text = _read_text(path)
            slot.config_path = path
            slot.has_config_path = True
        else:
            slot.config_text = v.text(0, "data")
            var p = v.at(1)
            if p.kind == SCHEMA_VALUE_TEXT:
                slot.config_path = p.text
                slot.has_config_path = True
            elif p.kind != SCHEMA_VALUE_NONE:
                raise Error("TypeError: expected str, bytes or os.PathLike object, not int")
        var doc = JsonDoc()
        _ = _config_doc(slot.config_text, doc)
    elif kind == LM_CAUSAL_KIND_TENSOR_INFO:
        var shape_value = v.at(2)
        var shape = List[Int](capacity=len(shape_value.numbers))
        if len(shape_value.exact) > 0:
            for k in range(len(shape_value.exact)):  # small-loop(one tensor's dimensions)
                shape.append(Int(shape_value.exact[k]))
        else:
            for k in range(len(shape_value.numbers)):  # small-loop(one tensor's dimensions)
                shape.append(Int(shape_value.numbers[k]))
        var begin = v.at(3)
        var end = v.at(4)
        if begin.kind != SCHEMA_VALUE_INT or end.kind != SCHEMA_VALUE_INT:
            raise Error("TypeError: model metadata requires an exact integer")
        var file = v.at(5)
        var file_text = file.text if file.kind == SCHEMA_VALUE_TEXT else String("")
        slot.info = StInfo(v.text(0, "name"), v.text(1, "dtype"), shape^, Int(begin.integer), Int(end.integer),
                           file_text)
        slot.has_info = True
        slot.has_config_path = file.kind == SCHEMA_VALUE_TEXT  # the file's presence (None: no file)
    else:
        raise Error("NotImplementedError: mojolearn core C API: models." + lm_causal_kind_name(kind)
                    + " is not served by the C library yet (core/schema/lm_causal.json c_pending)")
    call[].state = _mint(slot^)


# ---------------------------------------------------------------- the reader methods


def _reader_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    var checkpoint = slot[].kind == LM_CAUSAL_KIND_CHECKPOINT
    if query == LM_Q_NAMES:
        if checkpoint:
            st_checkpoint_index(slot[].checkpoint)
            v.put(_text_list_field(String("names"), slot[].checkpoint.names))
        else:
            var names = List[String](capacity=len(slot[].file.infos))
            for ref info in slot[].file.infos:  # small-loop(the file's records, once per call)
                names.append(info.name)
            v.put(_text_list_field(String("names"), names))
        return
    if query == LM_Q_CLOSE:
        if checkpoint:
            st_checkpoint_close(slot[].checkpoint)
        return  # a SafetensorsFile keeps no open handle between reads (each read opens, seeks, reads, closes)
    var name = v.text(0, "name")
    if query == LM_Q_CONTAINS:
        var has: Bool
        if checkpoint:
            st_checkpoint_index(slot[].checkpoint)
            has = name in slot[].checkpoint.by_name
        else:
            has = slot[].file.find(name) >= 0
        v.put_int(0, 1 if has else 0)
        return
    if query == LM_Q_INFO:
        var info: StInfo
        if checkpoint:
            info = st_checkpoint_info(slot[].checkpoint, name)
        else:
            var at = slot[].file.find(name)
            if at < 0:
                raise Error("KeyError: safetensors holds no tensor " + name)
            info = slot[].file.infos[at].copy()
        var made = LmCausalSlot()
        made.kind = LM_CAUSAL_KIND_TENSOR_INFO
        made.info = info^
        made.has_info = True
        made.has_config_path = True
        call[].out_state = _mint(made^)
        call[].out_state_kind = LM_CAUSAL_KIND_TENSOR_INFO
        return
    if query == LM_Q_READ:
        var bf16 = v.text(1, "bf16")
        var t: StTensor
        if checkpoint:
            t = st_checkpoint_read(slot[].checkpoint, name, bf16)
        else:
            t = st_file_read(slot[].file, name, bf16)
        v.put(_tensor_field(t^))
        return
    member_unsupported(lm_causal_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- HFConfig's methods


def _config_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    var doc = JsonDoc()
    var root = _config_doc(slot[].config_text, doc)
    if query == LM_Q_KEYS:
        v.put(_text_list_field(String("keys"), doc.names[root]))
        return
    if query == LM_Q_TO_DICT:
        var out = List[UInt8]()
        json_write(doc, root, out)
        v.put(_json_field(String("value"), out^))
        return
    var key = v.text(0, "key")
    var node = json_member(doc, root, key)
    if query == LM_Q_HAS:
        v.put_int(0, 1 if node >= 0 else 0)
        return
    if query == LM_Q_GET or query == LM_Q_GETITEM:
        if node < 0:
            if query == LM_Q_GETITEM:
                # the door's words: "KeyError: " + repr(key) (bindings/causal_model_config_door.mojo:309)
                raise Error("KeyError: " + hf_str_repr(key))
            v.put(_json_field(String("value"), _value_json(v.at(1))))
            return
        var out = List[UInt8]()
        json_write(doc, node, out)
        v.put(_json_field(String("value"), out^))
        return
    member_unsupported("HFConfig", MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- EXPORT (the attributes)


def _text_view(slot: _SlotPtr, call: _CallPtr, text: String, present: Bool):
    """A TEXT block: the UTF-8 value NUL-ended (1 x bytes), or 0 x 0 for None (core/member_schema_run.mojo's TEXT
    block reading)."""
    slot[].view_bytes = List[UInt8]()
    if not present:
        call[].dst = MemberMatrix(Int(slot[].view_bytes.unsafe_ptr()), 0, 0, MEMBER_U8)
        return
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one attribute)
        slot[].view_bytes.append(view[i])
    slot[].view_bytes.append(UInt8(0))
    call[].dst = MemberMatrix(Int(slot[].view_bytes.unsafe_ptr()), 1, len(slot[].view_bytes), MEMBER_U8)


def _int_view(slot: _SlotPtr, call: _CallPtr, values: List[Int]):
    slot[].view_ints = List[Int64](capacity=len(values))
    for k in range(len(values)):  # small-loop(the words of one attribute)
        slot[].view_ints.append(Int64(values[k]))
    call[].dst = MemberMatrix(Int(slot[].view_ints.unsafe_ptr()), 1, len(values), MEMBER_I64)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= LM_BLOCK_COUNT:
            raise Error("member ABI: an LM_CAUSAL member has " + String(LM_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_FAMILY + block
    var k = block - MEMBER_BLOCK_FAMILY
    var kind = slot[].kind
    if kind == LM_CAUSAL_KIND_HFCONFIG:
        if k == LM_B_NAME:
            var doc = JsonDoc()
            var root = _config_doc(slot[].config_text, doc)
            var mt = json_member(doc, root, "model_type")
            if mt < 0 or doc.kind[mt] != JSON_STRING:
                raise Error("UnsupportedModel: model config has no string model_type")
            _text_view(slot, call, doc.text[mt], True)
        elif k == LM_B_DTYPE:
            _text_view(slot, call, slot[].config_path, slot[].has_config_path)
        else:
            raise Error("member ABI: an HFConfig has no block " + String(block))
    elif kind == LM_CAUSAL_KIND_TENSOR_INFO:
        ref info = slot[].info
        if k == LM_B_NAME:
            _text_view(slot, call, info.name, True)
        elif k == LM_B_DTYPE:
            _text_view(slot, call, info.dtype, True)
        elif k == LM_B_FILE:
            _text_view(slot, call, info.file, slot[].has_config_path)
        elif k == LM_B_SHAPE:
            _int_view(slot, call, info.shape)
        elif k == LM_B_BEGIN:
            _int_view(slot, call, [info.begin])
        elif k == LM_B_END:
            _int_view(slot, call, [info.end])
        elif k == LM_B_NBYTES:
            _int_view(slot, call, [info.nbytes()])
        elif k == LM_B_SIZE:
            _int_view(slot, call, [info.count])
        else:
            raise Error("member ABI: a TensorInfo has no block " + String(block))
    elif kind == LM_CAUSAL_KIND_SAFETENSORS and k == LM_B_NAME:
        _text_view(slot, call, slot[].file.path, True)
    elif kind == LM_CAUSAL_KIND_CHECKPOINT and k == LM_B_NAME:
        _text_view(slot, call, slot[].checkpoint.root, True)
    else:
        raise Error("member ABI: a " + lm_causal_kind_name(kind) + " has no block " + String(block))
    call[].block = block
    call[].out_cols = LM_BLOCK_COUNT


# ---------------------------------------------------------------- the entry


def _lm_causal_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: an LM_CAUSAL member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if (operation != MEMBER_OP_TRANSFORM and operation != MEMBER_OP_PREDICT) or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(lm_causal_kind_name(slot[].kind), operation)
    var query = call[].block
    var kind = slot[].kind
    if kind == LM_CAUSAL_KIND_CHECKPOINT or kind == LM_CAUSAL_KIND_SAFETENSORS:
        _reader_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_HFCONFIG:
        _config_call(slot, call, query)
    else:
        member_unsupported(lm_causal_kind_name(kind), operation)
    return 0


def lm_causal_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LM_CAUSAL family (72)."""
    try:
        var word = _lm_causal_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
