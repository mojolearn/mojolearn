# SPDX-License-Identifier: Apache-2.0
# Stable whole-operation model/state metadata. Original records are retained
# only for identity and native dictionary publication, never runtime attributes.
from std.python import Python, PythonObject
from bindings.numeric_profile_mask_unpack import profile_parts_mask
from std.collections import Dict
from bindings.native_identity_key_door import NativeIdentityKey
from std.python._cpython import PyObjectPtr
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from bindings.causal_model_config_door import model_record_fields, model_plan_snapshot
from bindings.neural_block_admission_door import neural_plain_value, neural_string_keys, neural_metadata_snapshot, neural_block_snapshot, neural_native_scalar, neural_block_fields
from bindings.mode_metadata_native_door import _fields
from bindings.generation_buffers_door import generation_array_snapshot, generation_buffer_view
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put, prepared_drop
from core.shared_slot import SharedSlot
from bindings.py_optional import py_present
# RUN (lane rs-neural): the live field names, no Python import.
from training.causal_operation_owner_run import _causal_model_runtime_names, _causal_block_runtime_names, _causal_model_copied_names
from core.causal_owner import (
    CausalLeaseWord, causal_lease_load, causal_lease_expose, causal_lease_release,
    CAUSAL_LEASE_BUSY, CAUSAL_LEASE_EXPOSED,
)
from bindings.causal_keys_unpack import causal_keys, CausalKeys
from bindings.py_balanced import py_item
from bindings.generation_metadata_pyapi_door import GenerationOperationSnapshot
from core.causal_owner import (
    CausalModelWords, CausalStateWords, CausalLayerStateWords, CausalBufferWords,
    CAUSAL_STATE_BUFFERS, causal_state_buffer_used, causal_generation_next,
)
from bindings.generation_buffers_door import GENERATION_BOUNDARY
from core.causal_layer_run import causal_layer_kind, CAUSAL_LAYER_TRANSFORMER, CAUSAL_LAYER_MAMBA1


struct CausalFieldNames(Defaultable, Movable):
    # Immutable interface schema only: no model, state or mutable user data.
    # Retain the exact Python names once because record admission consumes
    # Python string keys; rebuilding them in every layer/token adds no work.
    var model: PythonObject
    var layer_scalars: PythonObject
    var layer_buffers: PythonObject
    var layer_all: PythonObject
    var resident: PythonObject

    def __init__(out self):
        self.model = PythonObject(None)
        self.layer_scalars = PythonObject(None)
        self.layer_buffers = PythonObject(None)
        self.layer_all = PythonObject(None)
        self.resident = PythonObject(None)


comptime CAUSAL_FIELD_NAMES = SharedSlot[CausalFieldNames, "MojolearnCausalFieldNamesV2"]


def causal_snapshot_fields(mut mods: NativeModules, value: PythonObject) raises -> PythonObject:
    if py_type(value) is not mods.module("types").SimpleNamespace:
        raise Error("TypeError: causal operation metadata requires its native namespace")
    ref cpy = Python().cpython()
    var raw = cpython_table()[].PyObject_GenericGetDict(value._obj_ptr, PyObjectPtr())
    if not raw:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=raw)


def _causal_namespace(mut mods: NativeModules, fields: PythonObject) raises -> PythonObject:
    var value = py_call(mods.module("types").SimpleNamespace)
    _ = py_call(causal_snapshot_fields(mods, value).update, fields)
    return value


def _causal_native_plain(mut mods: NativeModules, value: PythonObject, context: PythonObject) raises -> PythonObject:
    var bi = mods.module("builtins")
    var cls = py_type(value)
    if value is None or cls is bi.str or cls is bi.int or cls is bi.float or cls is bi.bool:
        return value
    if cls is bi.list or cls is bi.tuple:
        var result = Python.list()
        for i in range(len(value)):  # driver-loop: over already admitted scalar metadata containers
            _ = py_call(result.append, _causal_native_plain(mods, value[i], context))
        return py_call(bi.tuple, result) if cls is bi.tuple else result
    if cls is bi.dict:
        neural_string_keys(mods, value)
        var result = Python.dict()
        var keys = py_call(bi.list, value.keys())
        for i in range(len(keys)):  # driver-loop: over captured passive metadata dictionary fields
            py_setitem(result, keys[i], _causal_native_plain(mods, value[keys[i]], context))
        return result
    if neural_native_scalar(mods, value, context, True):
        return py_call(bi.int, value)
    if neural_native_scalar(mods, value, context):
        return py_call(bi.float, value)
    raise Error("TypeError: causal metadata requires native scalar/container values")


def _causal_buffer(value: PythonObject, context: PythonObject, nk: UnsafePointer[CausalKeys, MutUntrackedOrigin]) raises -> PythonObject:
    if value is None:
        return value
    if py_type(value) is py_item(context, nk[].k_array_class):
        return generation_array_snapshot(value)
    return generation_buffer_view(value)


def causal_model_origin(mut mods: NativeModules, model: PythonObject) raises -> PythonObject:
    if py_type(model) is mods.module("types").SimpleNamespace:
        var nk = causal_keys()
        return py_get(causal_snapshot_fields(mods, model), nk[].k__causal_original, model)
    return model


def causal_state_origin(mut mods: NativeModules, state: PythonObject) raises -> PythonObject:
    if py_type(state) is mods.module("types").SimpleNamespace:
        var nk = causal_keys()
        return py_get(causal_snapshot_fields(mods, state), nk[].k__causal_original, state)
    return state


def causal_state_fields(mut mods: NativeModules, state: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = causal_keys()
    if py_type(state) is mods.module("types").SimpleNamespace:
        var fields = causal_snapshot_fields(mods, state)
        if not py_contains(fields, nk[].k__causal_original):
            raise Error("TypeError: causal state requires its retained native owner")
        return fields
    return model_record_fields(mods, state, py_item(context, nk[].k_generation_classes)[1],
        Python.tuple("batch_size", "max_tokens", "positions", "layers", "_owner", "_usable"))


struct CausalExecutionEntries(Movable, Writable):
    var entries: PythonObject

    def __init__(out self, mut mods: NativeModules, entries: PythonObject) raises:
        self.entries = py_call(mods.module("builtins").dict, entries)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("CausalExecutionEntries(native)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


# The process counter of model owner generations (`CausalGenerations`,
# `CAUSAL_GENERATIONS`) moved to core/causal_owner.mojo (`causal_generation_next`,
# lane FW-LM1): same slot name, same layout, same increments.


struct CausalModelOwner(Movable, Writable):
    """The native owner of one generation of a CausalLM model (lane
    dw-causal, 2026-11-21; design: docs of the lane result, section 1.2 A).

    Python-held (registered once, by the tokenizer host binding) and kept in
    the model's prepared record (`_CAUSAL_MODEL_SLOT`), inside the template,
    so a capture whose identity key still matches hands this same owner to
    the operation with no added read. A changed model drops the record and
    this owner with it; CPython's reference count is the finaliser.

    It owns the typed words and, from the model's first local forward on,
    the weights as typed views (`snapshot`: addresses, layouts, layer words,
    the layer route, and the pins of the storage they address). The tensors
    stay the public blocks' (a replaced one changes the identity key, so the
    generation). `snapshot` is written ONCE (`causal_model_snapshot_keep`,
    GIL held) and never replaced or cleared while the owner lives, so a
    reader may hold a reference into it across a GIL release for as long as
    it holds the owner's handle. It keeps no capture and no public object.
    It keeps no checkpoint fingerprint: that hash covers weight CONTENTS, which
    the identity key does not watch, so it is taken at every snapshot and
    resume (fx-audit 21)."""

    var words: CausalModelWords
    var snapshot: Optional[GenerationOperationSnapshot]
    # The handle of the model's lease (`CausalLease`), None until the first
    # operation that needs it (`causal_model_lease`, GIL held). The lease is
    # the MODEL's, not this generation's: every owner of one model holds the
    # same one, so exposure and a running holder are seen across generations.
    var lease: PythonObject

    def __init__(out self, var words: CausalModelWords):
        self.words = words^
        self.snapshot = None
        self.lease = PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("CausalModelOwner(generation=", self.words.generation, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


comptime _CAUSAL_LEASE_SLOT = "causal_lease_v1"


struct CausalLease(Movable, Writable):
    """The resident session lease of one public CausalLM model (lane
    causal-lease, 2026-11-25): who may use the model's kept resident
    sessions, as ONE live word, and the kept sessions themselves.

    Handle: Python-held (registered once, by the tokenizer host binding),
    kept in the model's prepared records (`_CAUSAL_LEASE_SLOT`, weakly keyed
    by the public model) for the model's life, and held by each model owner
    that used it. `load_state_dict` drops it with the model record (the
    arrays handed out before are no longer the model's).

    The rule is the word's (core/causal_owner.mojo `causal_lease_take`,
    `causal_lease_release`, `causal_lease_expose`): one compare-and-set
    takes it; a caller that loses runs on a private session set of its own
    and never touches the kept one; an exposed model keeps nothing. No reader tests a copy taken at operation entry.

    `kept` is read and written only by the caller that holds the word busy
    (and with the GIL held, as every Python reference is): None, or the
    tuple (key, model session owner, layer sessions) a holder left for the
    next one. The model's `_resident_busy`, `_parameters_exposed` and
    `_resident_sessions` attributes are a published mirror of this value
    (`causal_lease_publish`, at the PACK of each public operation that used
    it); nothing reads them back except the exposure bit of a new lease."""

    # One word at a fixed heap address for the lease's life (a struct move
    # moves the list header, not its storage).
    var word: List[Int64]
    var live: CausalLeaseWord
    var kept: PythonObject

    def __init__(out self):
        var word = List[Int64](length=1, fill=0)
        self.live = CausalLeaseWord(unsafe_from_address=Int(word.unsafe_ptr()))
        self.word = word^
        self.kept = PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("CausalLease(native)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def _causal_lease_of(mut mods: NativeModules, model: PythonObject, live: PythonObject) raises -> PythonObject:
    # The lease of the public model `model`: its prepared record, or a new
    # one put there. Once per model owner (and per call of the cold public
    # doors that hold no owner); never per token. `live` is the model's own
    # field dictionary or None: a new lease takes the exposure it shows, so
    # a model whose record cannot be kept (no weak reference) stays exposed.
    var held = prepared_get(mods, _CAUSAL_LEASE_SLOT, model)
    if held is not None:
        return held
    held = PythonObject(alloc=CausalLease())
    if live is not None:
        var nk = causal_keys()
        if py_get(live, nk[].k__parameters_exposed, PythonObject(False)) is PythonObject(True):
            _ = causal_lease_expose(held.downcast_value_ptr[CausalLease]()[].live)
            _ = causal_lease_release(held.downcast_value_ptr[CausalLease]()[].live)
    prepared_put(mods, _CAUSAL_LEASE_SLOT, model, held)
    return held


def causal_model_lease(mut mods: NativeModules, model: PythonObject) raises -> PythonObject:
    """UNPACK: the handle of the model's lease. `model` is an operation's
    capture (one interned read for its owner, then the owner's own field;
    the prepared record is read once per owner) or the public model (the
    prepared record). The caller reads
    `handle.downcast_value_ptr[CausalLease]()` and keeps the handle named
    past its last use of the pointer. Call with the GIL held."""
    if py_type(model) is not mods.module("types").SimpleNamespace:
        return _causal_lease_of(mods, model, PythonObject(None))
    var held = causal_model_owner(mods, model)
    var owner = held.downcast_value_ptr[CausalModelOwner]()
    if owner[].lease is None:
        var nk = causal_keys()
        var fields = causal_snapshot_fields(mods, model)
        owner[].lease = _causal_lease_of(mods, py_item(fields, nk[].k__causal_original), py_get(fields, nk[].k__causal_live_fields))
    var lease = owner[].lease
    _ = held
    return lease


def causal_lease_publish(lease_held: PythonObject, live: PythonObject) raises:
    """PACK: the read-only mirror of the lease on the model's own field
    dictionary: `_resident_busy`, `_parameters_exposed`, `_resident_sessions`
    as the LIVE word and kept sessions are now. Three writes by interned
    key, once per public operation that used the lease; never per token."""
    var nk = causal_keys()
    var lease = lease_held.downcast_value_ptr[CausalLease]()
    var word = causal_lease_load(lease[].live)
    py_setitem(live, nk[].k__resident_busy, PythonObject((word & CAUSAL_LEASE_BUSY) != 0))
    py_setitem(live, nk[].k__parameters_exposed, PythonObject((word & CAUSAL_LEASE_EXPOSED) != 0))
    py_setitem(live, nk[].k__resident_sessions, lease[].kept)
    _ = lease_held


def causal_lease_mirror(mut mods: NativeModules, model: PythonObject) raises:
    """PACK of a public operation: publish the mirror when this operation's
    capture used the lease (its owner holds the handle); nothing otherwise."""
    if model is None or py_type(model) is not mods.module("types").SimpleNamespace:
        return
    var fields = causal_snapshot_fields(mods, model)
    var nk = causal_keys()
    var held = py_get(fields, nk[].k__causal_native_model)
    if held is None:
        return
    var lease_held = held.downcast_value_ptr[CausalModelOwner]()[].lease
    if lease_held is None:
        return
    var live = py_get(fields, nk[].k__causal_live_fields)
    if live is None:
        return
    causal_lease_publish(lease_held, live)
    _ = held


def causal_model_generating(mut mods: NativeModules, model: PythonObject) raises -> Bool:
    """Whether a holder has the public model's lease right now (the live
    word; `load_state_dict` refuses on it). A model that never used its
    lease has none and is not generating."""
    var held = prepared_get(mods, _CAUSAL_LEASE_SLOT, model)
    if held is None:
        return False
    var busy = (causal_lease_load(held.downcast_value_ptr[CausalLease]()[].live) & CAUSAL_LEASE_BUSY) != 0
    _ = held
    return busy


def causal_model_owner_build(fields: PythonObject) raises -> PythonObject:
    """UNPACK, once per model generation: the captured model record's fixed
    words as a `CausalModelOwner`. `fields` is the dictionary of a capture
    (`_causal_model_capture_full`): every word read here is covered by the
    record's identity key, so the owner holds for as long as the record
    matches. Not on any per-call path of a stored model."""
    var words = CausalModelWords()
    words.generation = causal_generation_next()
    words.kind = causal_layer_kind(String(py_item(fields, PythonObject("kind"))))
    words.width = Int(py=py_item(fields, PythonObject("d_model")))
    words.vocab = Int(py=py_item(fields, PythonObject("vocab_size")))
    words.layers = len(py_item(fields, PythonObject("_blocks")))
    var limit = py_get(fields, PythonObject("max_positions"))
    words.limited = limit is not None
    if words.limited:
        words.max_positions = Int(py=limit)
    words.norm = py_get(fields, PythonObject("_norm")) is not None
    words.head_packed = py_get(fields, PythonObject("_head_int15")) is not None
    # Any part under fixed15_v1: the head, or the model's resolved spec
    # (every block of a model shares it); read once per owner generation.
    words.fixed15 = words.head_packed
    if not words.fixed15 and words.kind == CAUSAL_LAYER_TRANSFORMER:
        words.fixed15 = profile_parts_mask(py_get(fields, PythonObject("numeric_profile"), PythonObject("fp32_v1"))) != 0
    var entries = py_item(fields, PythonObject("_native_entries"))
    words.parallel = py_get(entries, PythonObject("parallel_call")) is not None
    words.primitives = py_get(entries, PythonObject("native_primitives")) is not None
    words.block_operations = py_get(entries, PythonObject("native_block_operations")) is not None
    if words.kind == CAUSAL_LAYER_TRANSFORMER:
        words.provider = words.block_operations
    else:
        words.provider = py_get(entries, PythonObject("native_mamba")) is not None
    if words.kind == CAUSAL_LAYER_MAMBA1:
        var profile = py_get(entries, PythonObject(CAUSAL_ENTRY_MAMBA1_PROFILE))
        if profile is not None:
            words.mamba1_profile = Int(py=profile)
    words.resident = py_contains(entries, PythonObject(CAUSAL_ENTRY_RESIDENT))
    var vendor = py_get(entries, PythonObject(CAUSAL_ENTRY_RESIDENT_VENDOR))
    words.planes = py_contains(entries, PythonObject(CAUSAL_ENTRY_FORWARD15))
    var program = py_get(entries, PythonObject(CAUSAL_ENTRY_PROGRAM_READ))
    if program is not None:
        words.program_read = Int(py=program)
    if words.norm:
        # A norm_eps that is not a number reads as 0 here: the decode
        # program then refuses the read ("a final norm with eps 0") and
        # every other route meets the value where it reads it.
        try:
            words.norm_eps = Float64(py=py_item(fields, PythonObject("norm_eps")))
        except:
            words.norm_eps = 0.0
    if vendor is not None:
        words.resident_cuda = String(vendor) == "cuda"
    return PythonObject(alloc=CausalModelOwner(words^))


def causal_model_snapshot_keep(held: PythonObject, var built: GenerationOperationSnapshot) raises:
    """Give the model owner its weight snapshot, once per generation. Call
    with the GIL held, on a snapshot built from a capture of this owner's
    generation. A snapshot already kept wins (another operation built it
    while this one was building): the kept one is never replaced, because a
    running operation may be reading it."""
    var owner = held.downcast_value_ptr[CausalModelOwner]()
    if not owner[].snapshot:
        built.detach()
        owner[].snapshot = Optional(built^)


def causal_model_owner(mut mods: NativeModules, model: PythonObject) raises -> PythonObject:
    """UNPACK: the native owner of a captured model: one interned-key read of
    the capture's dictionary. A capture that carries none (a parallel model,
    whose capture is never stored, or a model whose record could not be
    keyed) gets one built here and kept on this capture. The caller reads
    `handle.downcast_value_ptr[CausalModelOwner]()[].words` and keeps the
    handle named past its last use of the words."""
    var fields = causal_snapshot_fields(mods, model)
    var nk = causal_keys()
    var held = py_get(fields, nk[].k__causal_native_model)
    if held is None:
        held = causal_model_owner_build(fields)
        py_setitem(fields, nk[].k__causal_native_model, held)
    return held


comptime _CAUSAL_STATE_SLOT = "causal_state_owner_v1"


struct CausalStateOwner(Movable, Writable):
    """The native owner of one public decode state (lane dw-causal,
    2026-11-21; design: the lane result, section 1.2 B).

    Handle: Python-held (registered once, by the tokenizer host binding), kept
    in the state's prepared record (`_CAUSAL_STATE_SLOT`, weakly keyed by the
    public state) and handed to each operation's state capture under
    `_causal_native_state`.

    Generation check, once per public operation (`causal_state_owner_bind`):
    the kept owner holds while it was bound to the model owner's current
    generation and the state still has the same layer state objects in the
    same order; otherwise a new owner is built and the old one dropped. Per
    layer call, each buffer's words hold while the capture hands over the
    same storage pin (`causal_state_layer_unpack`); a replaced buffer is
    re-admitted alone.

    Owns: the state words, and per unique layer state object (two layers may
    share one) where each state buffer is and its shape, with the storage
    pin the address was read from. The buffers stay the Arrays the user
    sees: same storage, nothing copied.

    Frees: CPython's reference count is the finaliser. The record lets go
    when the public state dies or a new owner replaces this one, each capture
    when its operation ends; the destructor then drops the pins (GIL held,
    as every handle's). It holds the layer state objects, never the state
    itself or a capture, so it cannot keep its own key alive."""

    var words: CausalStateWords
    # One per unique layer state object.
    var layers: List[CausalLayerStateWords]
    # Layer index -> index into `layers`.
    var slots: List[Int]
    # The public layer state objects, in layer order (the generation check).
    var originals: List[PythonObject]
    # `CAUSAL_STATE_BUFFERS` per entry of `layers`: the storage pin each
    # buffer's words were read from (None: not admitted, or no buffer).
    var pins: List[PythonObject]

    def __init__(out self, generation: Int):
        var words = CausalStateWords()
        words.model_generation = generation
        self.words = words^
        self.layers = List[CausalLayerStateWords]()
        self.slots = List[Int]()
        self.originals = List[PythonObject]()
        self.pins = List[PythonObject]()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("CausalStateOwner(layers=", self.words.layers, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def _causal_state_owner_build(generation: Int, layers: PythonObject) raises -> PythonObject:
    # Once per state generation: the slots (aliased layers share one). No
    # buffer is read here; each is admitted at its first layer call.
    var owner = CausalStateOwner(generation)
    var seen = Dict[Int, Int]()
    for i in range(len(layers)):  # driver-loop: over the state's layer state objects, once per state generation
        var item = layers[i]
        var identity = Int(item._obj_ptr)
        var slot = seen.get(identity, -1)
        if slot < 0:
            slot = len(owner.layers)
            owner.layers.append(CausalLayerStateWords())
            for _ in range(CAUSAL_STATE_BUFFERS):  # small-loop(the fixed state buffer slots)
                owner.pins.append(PythonObject(None))
            seen[identity] = slot
        owner.slots.append(slot)
        owner.originals.append(item)
    owner.words.layers = len(layers)
    return PythonObject(alloc=owner^)


def _causal_state_owner_kept(record: PythonObject, generation: Int, layers: PythonObject) -> Bool:
    # The generation check: one word, then one pointer compare per layer.
    # Returns from inside its try and its loop (no PythonObject reassigned).
    if record is None:
        return False
    try:
        var owner = record.downcast_value_ptr[CausalStateOwner]()
        if owner[].words.model_generation != generation or len(owner[].originals) != len(layers):
            return False
        for i in range(len(layers)):  # driver-loop: over the state's layer state identities
            if owner[].originals[i] is not layers[i]:
                return False
        return True
    except:
        return False


def _causal_state_flags_refresh(record: PythonObject) raises:
    # Once per public operation, on a kept owner (lane fx-audit, audit-neural
    # finding 3): re-read the read-only flag of every admitted float32 buffer.
    # The flag CAN flip in place on a live Array (the product does it: the
    # fitted freeze `p3nc_fitted_freeze_unpack._fitted_mark`, the carried
    # worker state `parallel_shard_native_door._freeze_carried`, the archive
    # load; and `_readonly` is a plain writable slot), so words admitted by an
    # earlier operation must not carry it. Shape, order, dtype and address are
    # fixed for a pinned Array (its storage is never resized; the product
    # writes those slots only on Arrays it is constructing), so they stay
    # admitted. Cost: one slot read per admitted buffer per operation (2 to 5
    # per unique layer state), never per token; the old path read the flag on
    # every read.
    var owner = record.downcast_value_ptr[CausalStateOwner]()
    for li in range(len(owner[].layers)):  # driver-loop: over the state's unique layer state objects
        var base = li * CAUSAL_STATE_BUFFERS
        for j in range(CAUSAL_STATE_BUFFERS):  # small-loop(the fixed state buffer slots)
            if not owner[].layers[li].buffers[j].admitted or not owner[].layers[li].buffers[j].float32:
                continue
            var pin = owner[].pins[base + j]
            owner[].layers[li].buffers[j].writable = not Bool(py=pin._readonly)


def causal_state_owner_bind(mut mods: NativeModules, state: PythonObject, fields: PythonObject,
                            layers: PythonObject, generation: Int) raises:
    """UNPACK, once per public operation, at the end of the state capture:
    put the state's native owner on the capture (`fields`). `layers` is the
    public state's own layer list; `generation` the model owner's."""
    var record = prepared_get(mods, _CAUSAL_STATE_SLOT, state)
    var nk = causal_keys()
    if _causal_state_owner_kept(record, generation, layers):
        _causal_state_flags_refresh(record)
        py_setitem(fields, nk[].k__causal_native_state, record)
        return
    var held = _causal_state_owner_build(generation, layers)
    # Nothing is stored for a state that takes no weak reference: its owner
    # then lives for this one operation.
    prepared_put(mods, _CAUSAL_STATE_SLOT, state, held)
    py_setitem(fields, nk[].k__causal_native_state, held)


def causal_state_owner(mut mods: NativeModules, state: PythonObject) raises -> PythonObject:
    """The native owner of a captured state, or None (an uncaptured state, a
    parallel model's state): one interned-key read. The caller keeps the
    handle named past its last use of the owner's words."""
    if py_type(state) is not mods.module("types").SimpleNamespace:
        return PythonObject(None)
    var nk = causal_keys()
    return py_get(causal_snapshot_fields(mods, state), nk[].k__causal_native_state)


def causal_state_layer_unpack(mut mods: NativeModules, held: PythonObject, index: Int, st: PythonObject, kind: Int) raises -> PythonObject:
    """UNPACK of one layer call's state: the captured layer state's field
    dictionary when the owner's words of layer `index` are current for it,
    else None (the layer then takes the object route: a layer whose capture
    failed, a buffer that is not an Array and needs the copy-in / write-back
    pair).

    Per layer per forward: one pointer compare per buffer of the layer kind
    (2 to 5). A buffer is read (layout, shape, span, address) only at its
    first call and after the user replaced it. Before, every call rebuilt a
    metadata snapshot of each state buffer (twice for a Transformer cache)
    and re-read its layout and shape as text."""
    if held is None or py_type(st) is not mods.module("types").SimpleNamespace:
        return PythonObject(None)
    var fields = causal_snapshot_fields(mods, st)
    var nk = causal_keys()
    if py_get(fields, nk[].k__causal_admission_failure) is not None:
        return PythonObject(None)
    var owner = held.downcast_value_ptr[CausalStateOwner]()
    if index >= len(owner[].slots):
        return PythonObject(None)
    var slot = owner[].slots[index]
    var base = slot * CAUSAL_STATE_BUFFERS
    var names = CAUSAL_FIELD_NAMES.get_or_create_ptr()[].layer_buffers
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    for j in range(CAUSAL_STATE_BUFFERS):  # small-loop(the fixed state buffer slots)
        if not causal_state_buffer_used(kind, j):
            continue
        var value = py_get(fields, names[j])
        if owner[].layers[slot].buffers[j].admitted and value is owner[].pins[base + j]:
            continue
        var words = CausalBufferWords()
        if value is not None:
            if py_type(value) is not g[].array_cls:
                return PythonObject(None)
            var shape = value.shape
            words.present = True
            words.contiguous = String(value.order) == "C"
            words.float32 = String(value.dtype) == "<f4"
            words.writable = words.float32 and not Bool(py=value._readonly)
            for k in range(len(shape)):  # small-loop(state buffer shape dims)
                words.shape.append(Int(py=shape[k]))
            words.shape_text = String(shape)
            words.nbytes = Int(py=value._mv.nbytes)
            words.address = Int(py=value._addr)
        words.admitted = True
        owner[].layers[slot].buffers[j] = words^
        owner[].pins[base + j] = value
    return fields


def _causal_counter_key(kind: Int) raises -> PythonObject:
    # The interned name of a layer kind's one progress counter.
    var nk = causal_keys()
    if kind == CAUSAL_LAYER_TRANSFORMER:
        return nk[].k_cached_tokens
    if kind == CAUSAL_LAYER_MAMBA1:
        return nk[].k_absolute_position
    return nk[].k_buffered_tokens


def causal_state_counters_load(mut mods: NativeModules, held: PythonObject, layers: PythonObject,
                               state_fields: PythonObject, kind: Int) raises:
    """UNPACK of a typed run (lane LMS, wave 6, part 2), once per public
    read: each unique layer state's progress counter (`_causal_counter_key`)
    and the state's `positions` become owner words, read from the captured
    dictionaries (`layers`: the capture's layer list; `state_fields`: the
    captured state's dictionary). Those carry what the user set before the
    call (the capture copies them once per operation), so a counter the user
    edited is honoured. From here to `causal_state_counters_publish` the
    words are the authority: the caller runs nothing else that reads or
    writes those entries in between. Cost: one dictionary read per unique
    layer state and one for the position, once per read (before: one read
    and one write per layer per token, and two per token for the position)."""
    var owner = held.downcast_value_ptr[CausalStateOwner]()
    var key = _causal_counter_key(kind)
    var nk = causal_keys()
    # A word left loaded by an earlier read whose PACK did not finish is not
    # current: every unique layer state is read again from its dictionary
    # (the flag below only skips the second layer of a shared state within
    # this one load). Audit ALMS.
    for slot in range(len(owner[].layers)):  # driver-loop: over the state's unique layer states, once per public read
        owner[].layers[slot].counter_loaded = False
    for i in range(len(layers)):  # driver-loop: over the state's layers, once per public read
        var slot = owner[].slots[i]
        if owner[].layers[slot].counter_loaded:
            continue
        owner[].layers[slot].counter = Int(py=py_item(causal_snapshot_fields(mods, layers[i]), key))
        owner[].layers[slot].counter_loaded = True
    owner[].words.positions = Int(py=py_item(state_fields, nk[].k_positions))
    owner[].words.positions_loaded = True


def causal_state_counters_publish(mut mods: NativeModules, held: PythonObject, layers: PythonObject,
                                  state_fields: PythonObject, kind: Int) raises:
    """PACK of a typed run, once per public read, on success AND on failure:
    each loaded word goes back into its captured dictionary under the same
    name (one int object per unique layer state and one for the position;
    the old per-step writes made one per layer per token), and the authority
    returns to the dictionaries. The operation's own publication
    (`causal_state_publish`) then carries them to the public state as
    before. On failure the words hold the progress of every layer that ran,
    which is what the per-step writes had left."""
    var owner = held.downcast_value_ptr[CausalStateOwner]()
    var key = _causal_counter_key(kind)
    var nk = causal_keys()
    for i in range(len(layers)):  # driver-loop: over the state's layers, once per public read
        var slot = owner[].slots[i]
        if not owner[].layers[slot].counter_loaded:
            continue
        py_setitem(causal_snapshot_fields(mods, layers[i]), key, PythonObject(owner[].layers[slot].counter))
        owner[].layers[slot].counter_loaded = False
    if owner[].words.positions_loaded:
        py_setitem(state_fields, nk[].k_positions, PythonObject(owner[].words.positions))
        owner[].words.positions_loaded = False


# The plain (non-callable) values the CausalLM admission writes into the
# execution registry (bindings/causal_lm_public_door.mojo causal_lm_admit_binding,
# bindings/parallel_causal_native_door.mojo). The builder writes these names
# through the constants below and _causal_entries admits exactly them as plain
# metadata; every other entry must be a compiled module function or a retained
# native provider. One table, so a new plain entry cannot be written without
# being admitted (fix-smoke-refusals, 2026-11-14: "resident" and "program_read"
# became plain words in 8f441d6496 and every GPU generate was refused).
# entry_mode/entry_vendor: the CausalLM entry table key words
# (core/causal_lm_entry_table.mojo). block_session/forward15: the GPU
# Transformer session route flags (lane transformer-session-native).
# resident/resident_vendor: the resident GPU session route flag and its vendor;
# program_read: the decode program's session family word
# (core/causal_lm_entry_table_sessions.mojo, lane causal-lm-sessions-native).
comptime CAUSAL_ENTRY_CPU = "cpu"
comptime CAUSAL_ENTRY_WEIGHT_NAMES = "weight_names"
comptime CAUSAL_ENTRY_MAMBA1_PROFILE = "mamba1_profile"
comptime CAUSAL_ENTRY_NATIVE_ENABLED = "native_enabled"
comptime CAUSAL_ENTRY_MODE = "entry_mode"
comptime CAUSAL_ENTRY_VENDOR = "entry_vendor"
comptime CAUSAL_ENTRY_BLOCK_SESSION = "block_session"
comptime CAUSAL_ENTRY_FORWARD15 = "forward15"
comptime CAUSAL_ENTRY_RESIDENT = "resident"
comptime CAUSAL_ENTRY_RESIDENT_VENDOR = "resident_vendor"
comptime CAUSAL_ENTRY_PROGRAM_READ = "program_read"
# The GPU Transformer block image's arithmetic profile label (str) and its
# changed flag (bool), read ONCE at admission from the image's exports of the
# same names (audit lane ALM, wave 6; before: the export function objects were
# kept here and called by name, boxed, by every resident route check, i.e. per
# public forward).
comptime CAUSAL_ENTRY_PROFILE = "transformer_arithmetic_profile"
comptime CAUSAL_ENTRY_PROFILE_CHANGED = "transformer_arithmetic_profile_changed"


def causal_entry_is_plain(name: String) -> Bool:
    # Compares against the static table; no allocation per entry.
    return (name == CAUSAL_ENTRY_CPU or name == CAUSAL_ENTRY_WEIGHT_NAMES
        or name == CAUSAL_ENTRY_MAMBA1_PROFILE or name == CAUSAL_ENTRY_NATIVE_ENABLED
        or name == CAUSAL_ENTRY_MODE or name == CAUSAL_ENTRY_VENDOR
        or name == CAUSAL_ENTRY_BLOCK_SESSION or name == CAUSAL_ENTRY_FORWARD15
        or name == CAUSAL_ENTRY_RESIDENT or name == CAUSAL_ENTRY_RESIDENT_VENDOR
        or name == CAUSAL_ENTRY_PROGRAM_READ or name == CAUSAL_ENTRY_PROFILE
        or name == CAUSAL_ENTRY_PROFILE_CHANGED)


def causal_pin_entries(mut mods: NativeModules, fields: PythonObject, entries: PythonObject) raises:
    neural_string_keys(mods, fields)
    neural_string_keys(mods, entries)
    var nk = causal_keys()
    py_setitem(fields, nk[].k__causal_entries_owner, PythonObject(alloc=CausalExecutionEntries(mods, entries)))


def _causal_entries(mut mods: NativeModules, entries: PythonObject, pinned: PythonObject, context: PythonObject) raises -> PythonObject:
    neural_string_keys(mods, entries)
    var bi = mods.module("builtins")
    var types = mods.module("types")
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var original = Optional[PythonObject]()
    var nk = causal_keys()
    if pinned is not None:
        original = py_present(pinned.downcast_value_ptr[CausalExecutionEntries]()[].entries)
        if len(original.value()) != len(entries):
            raise Error("TypeError: CausalLM native execution registry changed after admission")
    elif py_get(entries, nk[].k_parallel_call) is not None:
        ref cpy = Python().cpython()
        var runtime = py_item(context, nk[].k_runtime)
        if py_type(runtime) is not types.ModuleType:
            raise Error("TypeError: parallel execution requires its connected native runtime")
        var raw = cpython_table()[].PyModule_GetDict(runtime._obj_ptr)
        if not raw:
            raise cpy.unsafe_get_error()
        var connected = PythonObject(from_owned=cpy.Py_NewRef(raw))
        neural_string_keys(mods, connected)
        if py_item(entries, nk[].k_parallel_call) is not py_item(connected, nk[].k_parallel_causal_call):
            raise Error("TypeError: parallel execution entry changed after native connection")
    else:
        raise Error("TypeError: CausalLM execution requires its constructed native entry owner")
    var result = Python.dict()
    var names = py_call(bi.list, entries.keys())
    for i in range(len(names)):  # driver-loop: over capture the admitted execution registry once
        var name = String(names[i])
        var item = entries[names[i]]
        if Bool(original) and (not py_contains(original.value(), names[i]) or item is not original.value()[names[i]]):
            raise Error("TypeError: CausalLM native execution entry changed after admission")
        if (name == "native_primitives" or name == "native_block_operations" or name == "native_mamba"
                or name == "block_binding"):
            # Typed provider/lifetime admission occurs at its native boundary;
            # these values are retained, never called or traversed as Python.
            py_setitem(result, names[i], item)
        elif causal_entry_is_plain(name):
            # The plain entries named in CAUSAL_ENTRY_* above (one table with
            # the builder, causal_lm_admit_binding).
            neural_plain_value(mods, item, 0, context)
            py_setitem(result, names[i], neural_metadata_snapshot(mods, item))
        else:
            if py_type(item) is not py_type(bi.len) or py_type(item.__self__) is not types.ModuleType:
                raise Error("TypeError: CausalLM execution entries must remain native compiled functions")
            if item.__self__ is bi:
                raise Error("TypeError: CausalLM execution cannot substitute builtin callbacks")
            py_setitem(result, names[i], item)
    return result


def _causal_model_capture_full(mut mods: NativeModules, model: PythonObject, context: PythonObject) raises -> PythonObject:
    var names = _causal_model_names()
    var nk = causal_keys()
    var live = model_record_fields(mods, model, py_item(context, nk[].k_model_class), names)
    var bi = mods.module("builtins")
    var fields = Python.dict()
    for i in range(len(names)):  # driver-loop: over retain only fields consumed by this operation
        if py_contains(live, names[i]):
            py_setitem(fields, names[i], live[names[i]])
    py_setitem(fields, nk[].k__causal_original, model)
    py_setitem(fields, nk[].k__causal_live_fields, live)
    for name in ["kind", "d_model", "vocab_size", "n_layers", "norm_eps", "numeric_profile", "device", "weight_format", "max_positions", "_native_vendor", "_native_numeric_mode", "_closed", "_failed"]:  # driver-loop: over captured model scalar metadata
        if py_contains(fields, name):
            neural_plain_value(mods, fields[name], 0, context)
            py_setitem(fields, name, _causal_native_plain(mods, fields[name], context))
    py_setitem(fields, nk[].k_plan, _causal_namespace(mods, model_plan_snapshot(mods, py_item(fields, nk[].k_plan))))
    py_setitem(fields, nk[].k__runtime, py_item(context, nk[].k_runtime))
    py_setitem(fields, nk[].k__causal_entries_identity, py_item(fields, nk[].k__native_entries))
    var entries = _causal_entries(mods, py_item(fields, nk[].k__native_entries), py_get(fields, nk[].k__causal_entries_owner), context)
    py_setitem(fields, nk[].k__native_entries, entries)
    var buffers = Python.dict()
    var original_parameters = Python.dict()
    for name in ["_embed", "_norm", "_head"]:  # small-loop(retained model head buffers, preserving tied-weight identity)
        var original = fields[name]
        py_setitem(original_parameters, name, original)
        var identity = PythonObject(Int(original._obj_ptr))  # id(original), read natively (no builtins.id event)
        var captured = py_get(buffers, identity)
        if captured is None and original is not None:
            captured = _causal_buffer(original, context, nk)
            py_setitem(buffers, identity, captured)
        py_setitem(fields, name, captured)
    py_setitem(fields, nk[].k__causal_original_parameters, original_parameters)
    var packed = py_get(fields, nk[].k__head_int15)
    if packed is not None:
        if (py_type(packed) is not bi.list and py_type(packed) is not bi.tuple) or len(packed) != 3:
            raise Error("TypeError: CausalLM packed head requires three native planes")
        var copied = Python.list()
        for i in range(3):  # small-loop(retained int15 head planes)
            _ = py_call(copied.append, _causal_buffer(packed[i], context, nk))
        py_setitem(fields, nk[].k__head_int15, copied)
    var blocks = py_item(fields, nk[].k__blocks)
    if py_type(blocks) is not bi.list and py_type(blocks) is not bi.tuple:
        raise Error("TypeError: CausalLM blocks require an ordinary owner sequence")
    py_setitem(fields, nk[].k__blocks, py_call(bi.list, blocks))
    var parallel = py_get(entries, nk[].k_parallel_call)
    if parallel is not None:
        var routing = py_call(parallel, "capture_model", Python.list(model, fields))
        mods.released()
        neural_string_keys(mods, routing)
        _ = py_call(fields.update, routing)
    else:
        var captured = Python.list()
        var seen = Dict[Int, PythonObject]()
        for i in range(len(blocks)):  # driver-loop: over capture unique block owners before execution
            var identity = Int(blocks[i]._obj_ptr)
            var block = seen.get(identity, PythonObject(None))
            if block is None:
                block = neural_block_snapshot(mods, blocks[i], context)
                for name in ["d_model", "d_inner", "nheads", "conv_dim", "d_in_proj", "dt_rank", "n_heads", "n_kv_heads", "head_dim", "intermediate", "window", "max_positions", "_opts_tail", "_extended", "dt_limit", "numeric_profile", "_arithmetic_profile", "_arithmetic_profile_changed"]:  # small-loop(normalize captured block launch words)
                    if py_contains(block, name):
                        py_setitem(block, name, _causal_native_plain(mods, block[name], context))
                seen[identity] = block
            _ = py_call(captured.append, block)
        py_setitem(fields, nk[].k__native_block_fields, captured)
    return _causal_namespace(mods, fields)


comptime _CAUSAL_MODEL_SLOT = "causal_model_capture_v1"


def causal_model_record_drop(mut mods: NativeModules, model: PythonObject) raises:
    """Drop the model's prepared record and the model owner it carries
    (`load_state_dict`, lane api-torch round 3): the next operation captures
    the model again and builds a new owner, so the generation moves on and the
    checkpoint fingerprint is hashed again from the weights it then holds."""
    prepared_drop(mods, _CAUSAL_MODEL_SLOT, model)
    # The lease goes with it: the load replaced every array, so the arrays
    # `parameters()` handed out earlier are no longer the model's and the
    # kept sessions hold the old weights.
    prepared_drop(mods, _CAUSAL_LEASE_SLOT, model)


def _causal_model_names() raises -> PythonObject:
    var names = CAUSAL_FIELD_NAMES.get_or_create_ptr()
    if names[].model is None:
        names[].model = Python.tuple("plan", "config", "kind", "d_model", "vocab_size", "n_layers", "norm_eps",
        "numeric_profile", "device", "weight_format", "max_positions", "_embed", "_norm", "_head", "_blocks",
        "_native_entries", "_native_vendor", "_native_numeric_mode", "_head_int15", "_runtime",
        "_decode_program", "_closed", "_failed", "layer_devices", "_worker_index", "_pool", "_pools", "_causal_entries_owner")
    return names[].model


def _causal_model_key(mut mods: NativeModules, model: PythonObject, live: PythonObject, context: PythonObject) raises -> PythonObject:
    # Everything the full capture reads: the model's class and stored
    # fields (weights, plan, entries, block list) and each block's class and
    # stored fields. Runtime-owned words are excluded (read live per call).
    var bi = mods.module("builtins")
    var key = NativeIdentityKey(mods)
    key.add(py_type(model))
    key.add_identity(context)
    key.fields(live, _causal_model_runtime_names())
    var nk = causal_keys()
    var blocks = py_get(live, nk[].k__blocks)
    if blocks is None or (py_type(blocks) is not bi.list and py_type(blocks) is not bi.tuple):
        return PythonObject(None)
    for i in range(len(blocks)):  # driver-loop: over each model layer's identity and setup inputs once
        key.add(py_type(blocks[i]))
        key.fields(_fields(mods, blocks[i]), _causal_block_runtime_names())
    key.watch_arrays(mods, context)
    # A self-referential field must not make the cache retain its weak key.
    if key.retains(model):
        return PythonObject(None)
    return PythonObject(alloc=key^)


def _causal_model_matches(mut mods: NativeModules, saved: PythonObject, model: PythonObject, live: PythonObject, context: PythonObject) raises -> Bool:
    # Walk live storage against retained native identities. No Python key
    # list, dictionary items list, or integer object is built on a cache hit.
    var key = saved.downcast_value_ptr[NativeIdentityKey]()
    var offset = 0
    if not key[].matches(py_type(model), offset) or not key[].matches_identity(context, offset):
        return False
    if not key[].matches_fields(live, _causal_model_runtime_names(), offset):
        return False
    var bi = mods.module("builtins")
    var nk = causal_keys()
    var blocks = py_get(live, nk[].k__blocks)
    if blocks is None or (py_type(blocks) is not bi.list and py_type(blocks) is not bi.tuple):
        return False
    for i in range(len(blocks)):  # driver-loop: over model layer setup inputs compared in place
        if not key[].matches(py_type(blocks[i]), offset):
            return False
        if not key[].matches_fields(_fields(mods, blocks[i]), _causal_block_runtime_names(), offset):
            return False
    return key[].complete(offset) and key[].arrays_match(mods, context)


def _causal_view_retained(mut mods: NativeModules, view: PythonObject, original: PythonObject, context: PythonObject,
                          nk: UnsafePointer[CausalKeys, MutUntrackedOrigin]) raises -> Bool:
    # True when `view` is a passive view of the Array `original` (same
    # storage), never a converted copy or a foreign exporter.
    if view is None or original is None:
        return view is None and original is None
    return py_type(original) is py_item(context, nk[].k_array_class) and view._base is original


def _causal_block_retained(mut mods: NativeModules, snap: PythonObject, live: PythonObject, context: PythonObject) raises -> Bool:
    var nk = causal_keys()
    for name in [String("_w"), String("_wopt")]:  # small-loop(weight slot lists)
        if py_contains(snap, name):
            var views = snap[name]
            var originals = snap[String("_neural_original") + name]
            if len(views) != len(originals):
                return False
            for i in range(len(views)):  # driver-loop: over the block's weight slots, identity only
                if not _causal_view_retained(mods, views[i], originals[i], context, nk):
                    return False
    var packed = py_get(live, nk[].k__int15)
    if packed is not None:
        var planes = py_item(snap, nk[].k__int15)
        for i in range(len(packed)):  # driver-loop: over packed weight planes, identity only
            if packed[i] is None or planes[i] is None:
                if packed[i] is not planes[i]:
                    return False
                continue
            for j in range(len(packed[i])):  # small-loop(packed: weight plane slots): identity only, no hooks
                if not _causal_view_retained(mods, planes[i][j], packed[i][j], context, nk):
                    return False
    return True


def _causal_runtime_word(mut mods: NativeModules, fields: PythonObject, live: PythonObject, name: String, context: PythonObject) raises:
    # The full capture's per-name copy and normalization of one runtime word.
    if py_contains(live, name):
        py_setitem(fields, name, live[name])
        # `_decode_program` holds the model's native
        # session owner (core/causal_session_handles.mojo CausalSessionHandles,
        # None before the first generation): retained, never scanned as plain
        # metadata. 2026-11-14: the second generate() of a model was refused
        # ("neural metadata requires native scalar/container values") because
        # the first had cached its decode program here (L40S smoke,
        # causal-lm-generate 162m).
        if name != "_decode_program":
            neural_plain_value(mods, fields[name], 0, context)
            py_setitem(fields, name, _causal_native_plain(mods, fields[name], context))
    else:
        _ = py_call(fields.pop, name, PythonObject(None))


def _causal_block_class_record(mut mods: NativeModules, cls: PythonObject) raises -> PythonObject:
    # Identity record of one admitted block class: the class, its MRO tuple
    # and, per ancestor, the live namespace proxy with its key and value
    # identities in insertion order. Taken right after a full capture admitted
    # the class (string keys, no field descriptors, connected ancestry).
    var bi = mods.module("builtins")
    var nk = causal_keys()
    var mro = py_call(py_item(bi.type.__dict__, nk[].k___mro__).__get__, cls)
    var get_namespace = py_item(bi.type.__dict__, nk[].k___dict__).__get__
    var rows = Python.list()
    for i in range(len(mro)):  # driver-loop: over the block class ancestry
        var row = py_call(get_namespace, mro[i])
        _ = py_call(rows.append, Python.tuple(row, py_call(bi.tuple, row.keys()), py_call(bi.tuple, row.values())))
    return Python.tuple(cls, mro, py_call(bi.type, cls), rows)


def _causal_block_class_unchanged(mut mods: NativeModules, record: PythonObject, cls: PythonObject) raises -> Bool:
    # True when the class, its metaclass, its MRO and every ancestor namespace
    # (same keys in the same order, same values) are exactly as admitted. Live
    # keys are compared by identity before any keyed lookup, so no foreign key
    # hook can run; any edit sends the block through full admission again.
    var bi = mods.module("builtins")
    if record[0] is not cls or py_type(cls) is not record[2]:
        return False
    var nk = causal_keys()
    if py_call(py_item(bi.type.__dict__, nk[].k___mro__).__get__, cls) is not record[1]:
        return False
    ref cpy = Python().cpython()
    # perf2-neural: typed pointers resolved once per process (the standard
    # handle's PyObject_GetIter / PyIter_Next, the table's PyObject_GetItem),
    # not three dlsym lookups per class per operation.
    var table = cpython_table()
    var rows = record[3]
    for i in range(len(rows)):  # driver-loop: over the block class ancestry
        var row = rows[i][0]
        var keys = rows[i][1]
        var values = rows[i][2]
        var count = len(keys)
        if len(row) != count:
            return False
        var iter_table = cpython_table()
        var iterator_raw = iter_table[].PyObject_GetIter(row._obj_ptr)
        if not iterator_raw:
            cpython_table()[].PyErr_Clear()
            return False
        var iterator = PythonObject(from_owned=iterator_raw)
        for j in range(count):  # driver-loop: over live class namespace key identities before lookup
            var key_raw = iter_table[].PyIter_Next(iterator._obj_ptr)
            if not key_raw:
                cpython_table()[].PyErr_Clear()
                return False
            var key = PythonObject(from_owned=key_raw)
            if key is not keys[j]:
                return False
        for j in range(count):  # driver-loop: over retained class namespace values
            var raw = table[].PyObject_GetItem(row._obj_ptr, keys[j]._obj_ptr)
            if not raw:
                cpython_table()[].PyErr_Clear()
                return False
            var current = PythonObject(from_owned=raw)
            if current is not values[j]:
                return False
    return True


def _causal_block_class_admitted(mut mods: NativeModules, classes: PythonObject, cls: PythonObject,
                                 mut checked: Dict[Int, Bool]) raises -> Bool:
    # Per call, each distinct block class is compared with its record once.
    var identity = Int(cls._obj_ptr)
    var known = checked.get(identity)
    if known:
        return known.value()
    var result = False
    for i in range(len(classes)):  # driver-loop: over the distinct block classes of the model
        if classes[i][0] is cls:
            result = _causal_block_class_unchanged(mods, classes[i], cls)
            break
    checked[identity] = result
    return result


def causal_model_capture(mut mods: NativeModules, model: PythonObject, context: PythonObject) raises -> PythonObject:
    # Prepared model capture: the full capture (_causal_model_capture_full:
    # every block snapshot, head buffers, plan, entries) runs on first use and
    # whenever anything it read changed; otherwise its result is reused and
    # only runtime words, entries and block fields are taken live. Record
    # admission runs first on every call, so a refusal keeps its type,
    # message and position.
    var bi = mods.module("builtins")
    var nk = causal_keys()
    var live = model_record_fields(mods, model, py_item(context, nk[].k_model_class), _causal_model_names())
    var record = prepared_get(mods, _CAUSAL_MODEL_SLOT, model)
    var matches = False
    if record is not None:
        try:
            matches = _causal_model_matches(mods, record[0], model, live, context)
        except:
            matches = False
    if matches:
        # perf2-neural: fill the returned namespace's own dictionary from the
        # template instead of copying the template into a temporary dict and
        # that dict into the namespace (one dict copy per operation fewer; the
        # same keys in the same order).
        var captured_model = py_call(mods.module("types").SimpleNamespace)
        var fields = causal_snapshot_fields(mods, captured_model)
        _ = py_call(fields.update, record[1])
        py_setitem(fields, nk[].k__causal_original, model)
        py_setitem(fields, nk[].k__causal_live_fields, live)
        # The private original-parameter mapping is read-only after capture;
        # the shallow template copy already retains it without another dict.
        # The lease words are not copied (lane causal-lease): three reads,
        # a metadata snapshot of the kept key and a list copy of the kept
        # sessions left every public operation's capture.
        var runtime_names = _causal_model_copied_names()
        for name in runtime_names:  # small-loop(runtime-owned model words)
            _causal_runtime_word(mods, fields, live, name, context)
        py_setitem(fields, nk[].k__causal_entries_identity, py_item(live, nk[].k__native_entries))
        # perf2-neural: the identity key walked `_native_entries` (the dict and
        # every key and value) and `_causal_entries_owner`, so the registry is
        # the one the full capture admitted through `_causal_entries`; reuse
        # that admitted copy instead of re-admitting every entry per operation.
        # Operations only read the registry; a fresh shallow copy keeps each
        # capture's dict its own. Parallel registries are never stored.
        py_setitem(fields, nk[].k__native_entries, py_call(bi.dict, py_item(record[1], nk[].k__native_entries)))
        var blocks = py_item(live, nk[].k__blocks)
        py_setitem(fields, nk[].k__blocks, py_call(bi.list, blocks))
        var derived = record[2]
        var classes = record[3]
        var checked = Dict[Int, Bool]()
        var captured = Python.list()
        var seen = Dict[Int, PythonObject]()
        for i in range(len(blocks)):  # driver-loop: over unique block owners, admitted per call
            var identity = Int(blocks[i]._obj_ptr)
            var block = seen.get(identity, PythonObject(None))
            if block is None:
                var block_live: PythonObject
                if _causal_block_class_admitted(mods, classes, py_type(blocks[i]), checked):
                    # The identity key matched every stored block field and the
                    # class record matched the class namespaces, so the earlier
                    # admission still holds; only the words a call writes back
                    # are admitted again, in neural_block_fields' order.
                    block_live = _fields(mods, blocks[i])
                    for name in ["_arithmetic_profile", "_arithmetic_profile_mode", "_arithmetic_profile_changed"]:  # small-loop(runtime launch words admitted per call)
                        if py_contains(block_live, name):
                            neural_plain_value(mods, block_live[name], 0, context)
                else:
                    block_live = neural_block_fields(mods, blocks[i], context)
                block = py_call(bi.dict, block_live)
                _ = py_call(block.update, derived[i])
                py_setitem(block, nk[].k__neural_live_fields, block_live)
                for name in ["_arithmetic_profile", "_arithmetic_profile_changed"]:  # small-loop(runtime launch words normalized per call)
                    if py_contains(block, name):
                        py_setitem(block, name, _causal_native_plain(mods, block[name], context))
                seen[identity] = block
            _ = py_call(captured.append, block)
        py_setitem(fields, nk[].k__native_block_fields, captured)
        return captured_model
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var key = Optional[PythonObject]()
    try:
        key = py_present(_causal_model_key(mods, model, live, context))
    except:
        key = Optional[PythonObject]()
    var result = _causal_model_capture_full(mods, model, context)
    if not key:
        return result
    var fields = causal_snapshot_fields(mods, result)
    var entries = py_item(fields, nk[].k__native_entries)
    if py_get(entries, nk[].k_parallel_call) is not None:
        return result
    for name in ["_embed", "_norm", "_head"]:  # small-loop(head buffers)
        if not _causal_view_retained(mods, fields[name], py_item(fields, nk[].k__causal_original_parameters)[name], context, nk):
            return result
    var packed = py_get(live, nk[].k__head_int15)
    if packed is not None:
        for i in range(3):  # small-loop(int15 head planes)
            if not _causal_view_retained(mods, py_item(fields, nk[].k__head_int15)[i], packed[i], context, nk):
                return result
    var derived = Python.list()
    var blocks = py_item(live, nk[].k__blocks)
    var captured = py_item(fields, nk[].k__native_block_fields)
    for i in range(len(blocks)):  # driver-loop: over unique block owners, setup-derived words
        var snap = captured[i]
        var block_live = py_item(snap, nk[].k__neural_live_fields)
        if not _causal_block_retained(mods, snap, block_live, context):
            return result
        var words = bi.dict()
        var items = py_call(bi.list, py_call(snap.items))
        for j in range(len(items)):  # driver-loop: over the captured block words, identity only
            var name = items[j][0]
            if String(name) == "_neural_live_fields" or String(name) == "_arithmetic_profile" or String(name) == "_arithmetic_profile_changed":
                continue
            if not py_contains(block_live, name) or block_live[name] is not items[j][1]:
                py_setitem(words, name, items[j][1])
        _ = py_call(derived.append, words)
    var unchanged = False
    try:
        unchanged = _causal_model_matches(mods, key.value(), model, live, context)
    except:
        unchanged = False
    if not unchanged:
        prepared_drop(mods, _CAUSAL_MODEL_SLOT, model)
        return result
    # Lane dw-causal: the model's native owner is built here, once per stored
    # record, and rides in the template: every later capture that matches
    # this record receives it through the template update that already runs.
    # A record whose words cannot be read keeps no owner; the operation that
    # needs one builds it at its own position and reports there.
    var native_owner = PythonObject(None)
    try:
        native_owner = causal_model_owner_build(fields)
    except:
        native_owner = PythonObject(None)
    if native_owner is not None:
        py_setitem(fields, nk[].k__causal_native_model, native_owner)
    var template = py_call(bi.dict, fields)
    for name in ["_native_block_fields", "_causal_live_fields", "_causal_original"]:  # small-loop(per-call capture slots)
        _ = py_call(template.pop, name, PythonObject(None))
    var classes = Python.list()
    var class_seen = Dict[Int, Bool]()
    for i in range(len(blocks)):  # driver-loop: over the model's blocks, one record per distinct class
        var cls = py_type(blocks[i])
        if Int(cls._obj_ptr) not in class_seen:
            class_seen[Int(cls._obj_ptr)] = True
            _ = py_call(classes.append, _causal_block_class_record(mods, cls))
    prepared_put(mods, _CAUSAL_MODEL_SLOT, model, Python.list(key.value(), template, derived, classes))
    return result


def causal_model_publish(mut mods: NativeModules, model: PythonObject) raises:
    if model is None or py_type(model) is not mods.module("types").SimpleNamespace:
        return
    var fields = causal_snapshot_fields(mods, model)
    var nk = causal_keys()
    var live = py_get(fields, nk[].k__causal_live_fields)
    if live is None:
        return
    neural_string_keys(mods, live)
    # Lifecycle transitions already publish through causal_model_cache_set at
    # the operation that owns them, before any GIL release. A captured value is
    # not a pending write: another read may have cleared busy, replaced its
    # sessions, or exposed parameters since this snapshot was admitted. Replaying
    # the snapshot here restored busy=True after overlapping private reads.
    # Preserve live-field admission, but never replay another operation's state.
    var blocks = py_get(fields, nk[].k__native_block_fields)
    if blocks is not None:
        for i in range(len(blocks)):  # driver-loop: validate retained live block owners without replay
            var block = blocks[i]
            var original = py_item(block, nk[].k__neural_live_fields)
            neural_string_keys(mods, original)
            # The causal forward writes these lifecycle/report fields through
            # causal_block_cache_set. Replaying an untouched block snapshot can
            # likewise replace a newer owner or report from another operation.


comptime _CAUSAL_LAYER_SLOT = "causal_layer_buffers_v1"


def _causal_prepared_views(mut mods: NativeModules, record: PythonObject, buffers: PythonObject,
                           fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """The views an earlier call prepared for this state when its stamp and
    every buffer identity still match, else None. A single Array class/slot
    stamp covers every buffer in this state. Check original identities before
    taking views, so replacement triggers a fresh combined stamp rather than
    nine repeated class-namespace scans."""
    if record is None or len(record) != 2:
        return PythonObject(None)
    var matched = False
    try:
        matched = record[1].downcast_value_ptr[NativeIdentityKey]()[].arrays_match(mods, context)
    except:
        matched = False
    if not matched:
        return PythonObject(None)
    var prepared = record[0]
    if prepared is None:
        return prepared
    var nk = causal_keys()
    for i in range(len(buffers)):  # driver-loop: over current state buffer identities
        var value = py_get(fields, buffers[i])
        var hit = py_get(prepared, buffers[i])
        if value is not None and py_type(value) is py_item(context, nk[].k_array_class):
            if hit is None or hit[0] is not value:
                return PythonObject(None)
        elif hit is not None:
            return PythonObject(None)
    return prepared


def causal_layer_capture(mut mods: NativeModules, state: PythonObject, kind: PythonObject, context: PythonObject) raises -> PythonObject:
    var names = CAUSAL_FIELD_NAMES.get_or_create_ptr()
    if names[].layer_scalars is None:
        var scalars = Python.tuple("batch_size", "n_kv_heads", "head_dim", "max_tokens", "window", "cached_tokens",
        "arithmetic_profile", "_numeric_profile", "profile_id", "absolute_position", "_nn34_usable", "buffered_tokens")
        names[].layer_buffers = Python.tuple("k_cache", "v_cache", "conv_window", "h", "affine_boundary", "affine_a", "affine_b", "buffer_xbc", "buffer_dtraw")
        names[].resident = Python.tuple("_resident_session")
        names[].layer_all = scalars + names[].layer_buffers + names[].resident
        names[].layer_scalars = scalars
    var scalar_names = names[].layer_scalars
    var buffers = names[].layer_buffers
    var nk = causal_keys()
    # Admit the union once: repeating the same class/namespace walk for
    # scalar, buffer and session groups adds no protection between reads.
    var live = model_record_fields(mods, state, py_item(context, nk[].k_generation_classes)[2][kind], names[].layer_all)
    var bi = mods.module("builtins")
    # perf2-neural: fill the returned namespace's own dictionary (one dict
    # copy per layer per operation fewer; same keys in the same order).
    var captured_layer = py_call(mods.module("types").SimpleNamespace)
    var fields = causal_snapshot_fields(mods, captured_layer)
    for i in range(len(scalar_names)):  # driver-loop: over retain declared layer state words
        if py_contains(live, scalar_names[i]):
            py_setitem(fields, scalar_names[i], live[scalar_names[i]])
    for i in range(len(buffers)):  # driver-loop: over retain declared layer state buffers
        if py_contains(live, buffers[i]):
            py_setitem(fields, buffers[i], live[buffers[i]])
    if py_contains(live, nk[].k__resident_session):
        py_setitem(fields, nk[].k__resident_session, py_item(live, nk[].k__resident_session))
    for i in range(len(scalar_names)):  # driver-loop: over capture layer state scalars before conversion
        if py_contains(fields, scalar_names[i]):
            neural_plain_value(mods, fields[scalar_names[i]], 0, context)
            py_setitem(fields, scalar_names[i], _causal_native_plain(mods, fields[scalar_names[i]], context))
    var original_buffers = Python.dict()
    # Prepared state views: an Array buffer still stored under the same name
    # reuses the passive view captured for it on an earlier call (same
    # storage); a new or replaced buffer, or a foreign exporter, is captured
    # as before.
    var record = prepared_get(mods, _CAUSAL_LAYER_SLOT, state)
    # The prepared views are decided in `_causal_prepared_views`, which
    # returns from inside its try and its loop: no PythonObject is reassigned
    # in a loop or a try here (modular/modular#7546 family;
    # runtime-fix-save-forest sweep). Same reads, same order.
    var prepared = _causal_prepared_views(mods, record, buffers, fields, context)
    # The stamp is built only when the prepared views missed (a hit needs no
    # new identity key).
    var stamp = Optional[NativeIdentityKey](None)
    var stamped = False
    if prepared is None:
        stamp = NativeIdentityKey(mods)
        try:
            for i in range(len(buffers)):  # driver-loop: over state buffers retained in the native metadata stamp
                var value = py_get(fields, buffers[i])
                if value is not None and py_type(value) is py_item(context, nk[].k_array_class):
                    stamp.value().add_identity(value)
            stamp.value().watch_arrays(mods, context)
            stamped = True
        except:
            stamped = False
    var views = bi.dict() if prepared is None else prepared
    for i in range(len(buffers)):  # driver-loop: over retain each mutable state buffer exporter
        if py_contains(fields, buffers[i]):
            var value = fields[buffers[i]]
            var captured = PythonObject(None)
            if value is not None and py_type(value) is py_item(context, nk[].k_array_class):
                var hit = PythonObject(None) if prepared is None else py_get(prepared, buffers[i])
                if hit is not None:
                    captured = hit[1]
                else:
                    captured = _causal_buffer(value, context, nk)
                    py_setitem(views, buffers[i], Python.list(value, captured))
            else:
                captured = _causal_buffer(value, context, nk)
            py_setitem(original_buffers, buffers[i], captured)
            py_setitem(fields, buffers[i], captured)
    if prepared is None and stamped:
        var unchanged = False
        try:
            unchanged = stamp.value().arrays_match(mods, context)
        except:
            unchanged = False
        if unchanged and not stamp.value().retains(state):
            prepared_put(mods, _CAUSAL_LAYER_SLOT, state, Python.list(views, PythonObject(alloc=stamp.take())))
    py_setitem(fields, nk[].k__causal_original, state)
    py_setitem(fields, nk[].k__native_state_identity, state)
    py_setitem(fields, nk[].k__causal_live_fields, live)
    py_setitem(fields, nk[].k__causal_initial_buffers, original_buffers)
    return captured_layer


def causal_state_capture(mut mods: NativeModules, state: PythonObject, model: PythonObject, context: PythonObject) raises -> PythonObject:
    if state is None:
        return state
    var nk = causal_keys()
    var live = model_record_fields(mods, state, py_item(context, nk[].k_generation_classes)[1],
        Python.tuple("batch_size", "max_tokens", "positions", "layers", "_owner", "_usable"))
    var bi = mods.module("builtins")
    # perf2-neural: fill the returned namespace's own dictionary directly.
    var captured_state = py_call(mods.module("types").SimpleNamespace)
    var fields = causal_snapshot_fields(mods, captured_state)
    for name in ["batch_size", "max_tokens", "positions", "_usable", "_owner", "layers"]:  # small-loop(retain only outer-state schema fields)
        if py_contains(live, name):
            py_setitem(fields, name, live[name])
    for name in ["batch_size", "max_tokens", "positions", "_usable"]:  # small-loop(capture outer decode-state words)
        if py_contains(fields, name):
            neural_plain_value(mods, fields[name], 0, context)
            py_setitem(fields, name, _causal_native_plain(mods, fields[name], context))
    if py_item(fields, nk[].k__owner) is not causal_model_origin(mods, model):
        raise Error("CausalLM: state belongs to another model")
    var layers = py_item(fields, nk[].k_layers)
    if py_type(layers) is not bi.list and py_type(layers) is not bi.tuple:
        raise Error("TypeError: CausalLM state layers require an ordinary sequence")
    var parallel = py_get(model._native_entries, nk[].k_parallel_call)
    var captured = Python.list()
    var seen = Dict[Int, PythonObject]()
    for i in range(len(layers)):  # driver-loop: over capture each unique state identity once
        var identity = Int(layers[i]._obj_ptr)
        var layer = seen.get(identity, PythonObject(None))
        if layer is None:
            try:
                if parallel is not None:
                    layer = py_call(parallel, "capture_state", Python.list(layers[i], model))
                    mods.released()
                else:
                    layer = causal_layer_capture(mods, layers[i], model.kind, context)
            except problem:
                mods.released()
                # Retain the original execution position of invalid layer
                # state. Native execution raises here only when it reaches
                # this layer, preserving earlier partial progress.
                var failed = Python.dict()
                py_setitem(failed, nk[].k__causal_original, layers[i])
                py_setitem(failed, nk[].k__native_state_identity, layers[i])
                py_setitem(failed, nk[].k__causal_admission_failure, PythonObject(String(problem)))
                py_setitem(failed, nk[].k__causal_live_fields, PythonObject(None))
                layer = _causal_namespace(mods, failed)
            seen[identity] = layer
        _ = py_call(captured.append, layer)
    py_setitem(fields, nk[].k_layers, captured)
    py_setitem(fields, nk[].k__causal_initial_layers, captured)
    py_setitem(fields, nk[].k__causal_original, state)
    py_setitem(fields, nk[].k__native_state_identity, state)
    py_setitem(fields, nk[].k__causal_live_fields, live)
    if parallel is None and py_type(model) is mods.module("types").SimpleNamespace:
        # The state's native owner, bound to this model generation (`_owner
        # is origin` was checked above for this very capture). A parallel
        # model's layer states are the parallel door's.
        var model_held = causal_model_owner(mods, model)
        causal_state_owner_bind(mods, state, fields, layers,
                                model_held.downcast_value_ptr[CausalModelOwner]()[].words.generation)
        _ = model_held
    return captured_state


def causal_layer_publish(mut mods: NativeModules, value: PythonObject) raises:
    if py_type(value) is not mods.module("types").SimpleNamespace:
        return
    var layer = causal_snapshot_fields(mods, value)
    var nk = causal_keys()
    var target = py_item(layer, nk[].k__causal_live_fields)
    if target is None:
        return
    neural_string_keys(mods, target)
    var initial = py_get(layer, nk[].k__causal_initial_buffers, Python.dict())
    for name in ["cached_tokens", "arithmetic_profile", "_numeric_profile", "profile_id", "absolute_position", "_nn34_usable", "buffered_tokens", "_resident_session", "k_cache", "v_cache", "conv_window", "h", "affine_boundary", "affine_a", "affine_b", "buffer_xbc", "buffer_dtraw", "token", "_lifetime"]:  # driver-loop: over consumed state fields only
        if not py_contains(layer, name):
            continue
        if py_contains(initial, name) and layer[name] is initial[name]:
            continue
        py_setitem(target, name, layer[name])


def causal_state_publish(mut mods: NativeModules, state: PythonObject) raises:
    if state is None or py_type(state) is not mods.module("types").SimpleNamespace:
        return
    var fields = causal_snapshot_fields(mods, state)
    var nk = causal_keys()
    var live = py_item(fields, nk[].k__causal_live_fields)
    neural_string_keys(mods, live)
    # The engine's route words (`_native_execution_route`,
    # `_native_engine_forwards`, written by its PACK on the capture) reach
    # the caller's state with the progress words (w3-integrate-11: they
    # stayed on the capture, so no public state ever carried them).
    for name in ["positions", "_usable", "_native_execution_route", "_native_engine_forwards"]:  # small-loop(success/failure publication)
        if py_contains(fields, name):
            py_setitem(live, name, fields[name])
    var layers = py_item(fields, nk[].k_layers)
    var bi = mods.module("builtins")
    if layers is not py_item(fields, nk[].k__causal_initial_layers):
        # reset_state installed freshly allocated state owners.
        var published = Python.list()
        for i in range(len(layers)):  # driver-loop: over reset publishes fresh public state owners
            causal_layer_publish(mods, layers[i])
            _ = py_call(published.append, causal_state_origin(mods, layers[i]))
        py_setitem(live, nk[].k_layers, published)
        return
    var seen = Dict[Int, Bool]()
    for i in range(len(layers)):  # driver-loop: over publish one result per original aliased state
        var layer = causal_snapshot_fields(mods, layers[i])
        var identity = Int(py_item(layer, nk[].k__causal_original)._obj_ptr)
        if identity in seen:
            continue
        seen[identity] = True
        causal_layer_publish(mods, layers[i])


def causal_model_cache_set(mut mods: NativeModules, model: PythonObject, fields: PythonObject, name: String, value: PythonObject) raises:
    # Busy and close/install transitions must be visible before GIL release,
    # just as they were when execution mutated the public dictionary directly.
    py_setitem(fields, name, value)
    var nk = causal_keys()
    var live = py_get(fields, nk[].k__causal_live_fields)
    if live is not None:
        neural_string_keys(mods, live)
        py_setitem(live, name, value)


def causal_block_cache_set(mut mods: NativeModules, fields: PythonObject, name: String, value: PythonObject) raises:
    py_setitem(fields, name, value)
    var nk = causal_keys()
    var live = py_get(fields, nk[].k__neural_live_fields)
    if live is not None:
        neural_string_keys(mods, live)
        py_setitem(live, name, value)


def causal_checkpoint_capture(mut mods: NativeModules, checkpoint: PythonObject, context: PythonObject) raises -> PythonObject:
    neural_string_keys(mods, checkpoint)
    var bi = mods.module("builtins")
    var result = Python.dict()
    var keys = py_call(bi.list, checkpoint.keys())
    var nk = causal_keys()
    for i in range(len(keys)):  # driver-loop: over capture public checkpoint fields before checksum or restoration
        var name = String(keys[i])
        var value = checkpoint[keys[i]]
        if name == "prompt" or name == "current":
            py_setitem(result, keys[i], _causal_buffer(value, context, nk))
        elif name == "pending_bytes":
            if py_type(value) is not bi.bytes and py_type(value) is not bi.bytearray:
                raise Error("TypeError: generation checkpoint pending bytes require native byte storage")
            py_setitem(result, keys[i], py_call(bi.bytes, value))
        elif name == "layers":
            if py_type(value) is not bi.list and py_type(value) is not bi.tuple:
                raise Error("TypeError: generation checkpoint layers require native records")
            var layers = Python.list()
            for j in range(len(value)):  # driver-loop: over capture every saved layer record
                neural_string_keys(mods, value[j])
                var fields = Python.dict()
                var names = py_call(bi.list, value[j].keys())
                for k in range(len(names)):  # driver-loop: over captured checkpoint scalars and state bytes
                    var item = value[j][names[k]]
                    if py_type(item) is py_item(context, nk[].k_array_class):
                        item = generation_array_snapshot(item)
                    else:
                        neural_plain_value(mods, item, 0, context)
                        item = neural_metadata_snapshot(mods, item)
                    py_setitem(fields, names[k], item)
                _ = py_call(layers.append, fields)
            py_setitem(result, keys[i], layers)
        else:
            neural_plain_value(mods, value, 0, context)
            py_setitem(result, keys[i], neural_metadata_snapshot(mods, value))
    return result
