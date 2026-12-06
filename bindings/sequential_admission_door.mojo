# SPDX-License-Identifier: Apache-2.0
# No Python-defined protocols are invoked by native Sequential execution.
# Admission compares exact type identities before reading attributes or
# walking containers, so subclass properties/iterators cannot run first.
from bindings.family_int_float_pack import family_callable
from bindings.batch_source_class_door import batch_source_is_handle  # lane stream-fits
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from std.collections import Dict
from std.python import Python, PythonObject
from bindings.native_torch_admission_door import native_torch_exact, native_torch_admit
from bindings.py_balanced import py_call, py_type, py_fields, py_contains, py_get, py_setitem
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put
from bindings.native_identity_key_door import NativeIdentityKey
from bindings.native_owner_registry_unpack import registered_native_owner_pins
from core.shared_slot import SharedSlot
from bindings.py_optional import py_present
from bindings.sequential_keys_unpack import (
    sequential_keys,
    SEQUENTIAL_OPN_FORWARD,
    SEQUENTIAL_OPN_INITIALIZE,
    SEQUENTIAL_OPN_LAYERS,
    SEQUENTIAL_OPN_LOAD_CHECKPOINT,
    SEQUENTIAL_OPN_PREDICT,
    SEQUENTIAL_OPN_PREDICT_PROBA,
    SEQUENTIAL_OPN_PROGRAM,
    SEQUENTIAL_OPN_TABLE,
    SEQUENTIAL_OPN_TO,
    SEQUENTIAL_OPN_UNET,  # lane nn-unet-2
    SEQUENTIAL_OPN_LAYER_SPEC,  # lane nn-layers-3d
    SEQUENTIAL_OPN_COMPILE,  # lane tfix2-misc: the scale_fn refusal's words
    NN_SCALE_FN_WORDS,
)
from bindings.py_balanced import py_item


def _one_of(cls: PythonObject, types: PythonObject) raises -> Bool:
    for k in range(len(types)):  # driver-loop: over connected native ABI type identities
        if cls is types[k]:
            return True
    return False


def _ctypes_array_owner(mut mods: NativeModules, owner_type: PythonObject, context: PythonObject) raises -> Bool:
    """A class made directly from the connected `ctypes.Array` that defines
    no Python buffer hook of its own: its buffer export is ctypes' C
    implementation. The library's uninitialized native output store
    (`_buffer._output_store`, a per-(code, length) ctypes array class) is
    one: Arrays from `astype`, the label encoders and the float64 to float32
    converters own one, and an estimator that kept such an Array as a fitted
    field could not be saved (ARIMA `llf_`, AMD verify of 7c6e0dade)."""
    var nk = sequential_keys()
    var base = py_get(context, nk[].k_ctypes_array_base)
    if base is None:
        return False
    var b = mods.module("builtins")
    var bases = py_call(py_item(b.type.__dict__, nk[].k___bases__).__get__, owner_type)
    if len(bases) != 1 or bases[0] is not base:
        return False
    var own = py_call(py_item(b.type.__dict__, nk[].k___dict__).__get__, owner_type)
    return not py_contains(own, nk[].k___buffer__) and not py_contains(own, nk[].k___release_buffer__)


def _ctypes_array_owner(owner_type: PythonObject, context: PythonObject) raises -> Bool:
    # Classical and other callers keep their per-call module checks.
    var mods = NativeModules()
    return _ctypes_array_owner(mods, owner_type, context)


def sequential_integer(value: PythonObject, context: PythonObject) raises -> Bool:
    var nk = sequential_keys()
    return _one_of(py_type(value), py_item(context, nk[].k_integer_types))


def _ordinary_torch(cls: PythonObject, context: PythonObject) raises -> Bool:
    return native_torch_exact(cls)


struct _SequentialValueTypes(Copyable, Movable):
    # Capture fixed import-time admission metadata once per public scan. Nested
    # lists used to allocate two empty Python containers and reread the same
    # context dictionaries for every element. Native identity vectors avoid
    # both costs; public values are still visited and admitted on every scan.
    var list_type: PythonObject
    var tuple_type: PythonObject
    var memoryview_type: PythonObject
    var defaultdict_type: PythonObject
    var native_types: List[PythonObject]
    var scalar_types: List[PythonObject]
    var mapping_types: List[PythonObject]
    var factory_types: List[PythonObject]
    var buffer_types: List[PythonObject]

    def __init__(out self, mut mods: NativeModules, context: PythonObject) raises:
        var nk = sequential_keys()
        var b = mods.module("builtins")
        self.list_type = b.list
        self.tuple_type = b.tuple
        self.memoryview_type = b.memoryview
        self.defaultdict_type = py_get(context, nk[].k_defaultdict_class)
        self.native_types = _value_types(py_get(context, nk[].k_native_value_types))
        self.scalar_types = _value_types(py_get(context, nk[].k_scalar_types))
        self.mapping_types = _value_types(py_get(context, nk[].k_mapping_types))
        self.factory_types = _value_types(py_get(context, nk[].k_native_default_factories))
        self.buffer_types = _value_types(py_get(context, nk[].k_buffer_owner_types))


struct _SequentialValueTypesCache(Defaultable, Movable):
    # Per-value public entries (sequential_admit_value) used to rebuild the
    # five type vectors from the context tuples on every value. The vectors
    # are kept here per admission context (a few connected module contexts,
    # retained, so an identity cannot be reused) together with the exact
    # context entries they came from. A hit re-reads those six entries and
    # compares identities; entries are cached only when each one is an exact
    # tuple (immutable) or None, so an identity match means equal contents.
    var contexts: List[PythonObject]
    var sources: List[List[PythonObject]]
    var types: List[_SequentialValueTypes]

    def __init__(out self):
        self.contexts = List[PythonObject]()
        self.sources = List[List[PythonObject]]()
        self.types = List[_SequentialValueTypes]()


comptime _SEQUENTIAL_VALUE_TYPES = SharedSlot[_SequentialValueTypesCache, "MojolearnSequentialValueTypesV2"]

comptime _VALUE_TYPE_CONTEXTS = 8


def _cached_value_types(mut mods: NativeModules, context: PythonObject) raises -> _SequentialValueTypes:
    # The connection check the uncached path runs first (same refusal when a
    # builtins export was replaced), then the six context entries the type
    # vectors are read from, in _SequentialValueTypes order.
    _ = mods.module("builtins")
    var current = List[PythonObject]()
    for key in ["defaultdict_class", "native_value_types", "scalar_types", "mapping_types", "native_default_factories", "buffer_owner_types"]:  # small-loop(six fixed context entry names)
        current.append(py_get(context, PythonObject(key)))
    var saved = _SEQUENTIAL_VALUE_TYPES.get_or_create_ptr()
    for i in range(len(saved[].contexts)):  # driver-loop: over cached connected admission contexts (at most _VALUE_TYPE_CONTEXTS)
        if saved[].contexts[i] is not context:
            continue
        var same = True
        for k in range(len(current)):  # small-loop(six fixed context entries)
            same = same and saved[].sources[i][k] is current[k]
        if same:
            # A copy: a later admission may replace this slot while the
            # caller's walk is still running.
            return saved[].types[i].copy()
        break
    var types = _SequentialValueTypes(mods, context)
    var tuple_type = types.tuple_type
    var cacheable = True
    for k in range(1, len(current)):  # small-loop(five fixed type-tuple entries)
        cacheable = cacheable and (current[k] is None or py_type(current[k]) is tuple_type)
    if cacheable:
        var slot = -1
        for i in range(len(saved[].contexts)):  # driver-loop: over cached connected admission contexts (at most _VALUE_TYPE_CONTEXTS)
            if saved[].contexts[i] is context:
                slot = i
        if slot < 0 and len(saved[].contexts) < _VALUE_TYPE_CONTEXTS:
            saved[].contexts.append(context)
            saved[].sources.append(current^)
            saved[].types.append(types.copy())
        elif slot >= 0:
            saved[].sources[slot] = current^
            saved[].types[slot] = types.copy()
    return types^


def _value_types(values: PythonObject) raises -> List[PythonObject]:
    var result = List[PythonObject]()
    if values is not None:
        for i in range(len(values)):  # driver-loop: over fixed connected admission type identities captured once
            result.append(values[i])
    return result^


def _native_one_of(cls: PythonObject, types: List[PythonObject]) -> Bool:
    for i in range(len(types)):  # driver-loop: over native retained type identities
        if cls is types[i]:
            return True
    return False


def _layer_spec_object(value: PythonObject, context: PythonObject) raises -> Bool:
    """True for an exact Sequential layer object (lane nn-layers-3d: Conv3d, ConvTranspose2d, ConvTranspose3d,
    Upsample, which python/mojolearn/_x_sequence_layers.py puts in the context's `layer_spec_classes`). Read only
    on refusal paths; a context without the key (another door's) answers False."""
    var classes = py_get(context, sequential_keys()[].k_layer_spec_classes)
    if classes is None:
        return False
    return py_contains(classes, py_type(value))


def _sequential_admit_value(mut mods: NativeModules, value: PythonObject, context: PythonObject,
                            types: _SequentialValueTypes, depth: Int) raises:
    if depth > 64:
        raise Error("TypeError: Sequential input containers exceed the supported nesting depth")
    var cls = py_type(value)
    if cls is types.list_type or cls is types.tuple_type:
        for k in range(len(value)):  # driver-loop: over native input container owners and metadata
            _sequential_admit_value(mods, value[k], context, types, depth + 1)
        return
    if _native_one_of(cls, types.native_types) or _native_one_of(cls, types.scalar_types):
        return
    if _native_one_of(cls, types.mapping_types):
        if cls is types.defaultdict_type:
            # An exact C defaultdict can still call a Python default_factory
            # on a later missing lookup. Admit only connected C constructors.
            var factory = value.default_factory
            if factory is not None and not _native_one_of(factory, types.factory_types) and not _native_one_of(factory, types.scalar_types):
                raise Error("TypeError: Sequential defaultdict requires a native builtin default factory or None")
        var pairs = py_call(types.list_type, value.items())
        mods.released()
        # Re-admit the connection after a release window before reusing its
        # retained type handles, once for the window rather than every item.
        _ = mods.module("builtins")
        for k in range(len(pairs)):  # driver-loop: over native mapping keys and buffer owners
            var pair = pairs[k]
            _sequential_admit_value(mods, pair[0], context, types, depth + 1)
            _sequential_admit_value(mods, pair[1], context, types, depth + 1)
        return
    if cls is types.memoryview_type:
        # A custom Python exporter may carry release callbacks. The standard
        # buffer types connected at import expose their buffers in native C.
        var owner = value.obj
        var owner_type = py_type(owner)
        if not _native_one_of(owner_type, types.buffer_types) and not _ctypes_array_owner(mods, owner_type, context):
            raise Error("TypeError: Sequential requires a memoryview over a native buffer owner")
        return
    if _ordinary_torch(cls, context):
        mods.released()
        native_torch_admit(value)
        mods.released()
        _ = mods.module("builtins")
        return
    if registered_native_owner_pins(cls):
        # An exact registered compiled owner (a resident holder in a fitted
        # field): a C type with no Python hooks, registered by identity
        # (90c1fdb86b). A reset that drops it admits its retained pins through
        # native_release_admit. Reached only after every ordinary type check.
        return
    # the other doors that share this admission (trees, prep, xcnn, model selection) have no Sequential in their
    # context: read the key with py_get, so their unknown types reach the TypeError below (nn-integrate: py_item
    # raised KeyError 'sequential_class' for every non-Mojolearn member of a meta-estimator)
    if batch_source_is_handle(value):
        # lane stream-fits: Sequential.fit(source=) takes an exact connected mojolearn.ops.BatchSource; its door
        # reads only its plain `_spec` and `_position` tuples (bindings/batch_source_pyapi_door.mojo)
        return
    if cls is py_get(context, sequential_keys()[].k_sequential_class):
        # An exact Sequential given as an argument (gated, residual_block, parallel: lane seq-blocks-3). The
        # containers read only its layer list, plain tuples of ints and floats, admitted here.
        _sequential_admit_value(mods, py_item(py_fields(value), sequential_keys()[].k__layers), context, types,
                                depth + 1)
        return
    # lane nn-layers-3d: an exact Sequential layer object (Sequential.add(Conv3d(...))): its door reads only its
    # plain `_sequential_layer` record (kind, ints, tuples, a dict of scalars), admitted here. Reached only after
    # every other type check, so every other value pays nothing new.
    if _layer_spec_object(value, context):
        var record = py_get(py_fields(value), sequential_keys()[].k__sequential_layer)
        if record is not None:
            _sequential_admit_value(mods, record, context, types, depth + 1)
        return
    mods.released()
    raise Error("TypeError: Sequential requires native input types; Python-defined protocols and subclasses are not supported")


def sequential_admit_value(mut mods: NativeModules, value: PythonObject, context: PythonObject, depth: Int = 0) raises:
    # Type vectors come from the per-context cache, not rebuilt per value.
    var types = _cached_value_types(mods, context)
    _sequential_admit_value(mods, value, context, types, depth)


def sequential_admit_value(value: PythonObject, context: PythonObject, depth: Int = 0) raises:
    # Classical and other callers keep their per-call module checks.
    var mods = NativeModules()
    sequential_admit_value(mods, value, context, depth)


struct SequentialValueAdmitter(Movable):
    """`sequential_admit_value` for many values of one operation (a label
    loop): the module view and the fixed admission type identities are read
    once, not once per value. Each value is still walked and admitted."""
    var mods: NativeModules
    var types: _SequentialValueTypes

    def __init__(out self, context: PythonObject) raises:
        self.mods = NativeModules()
        self.types = _cached_value_types(self.mods, context)

    def admit(mut self, value: PythonObject, context: PythonObject) raises:
        _sequential_admit_value(self.mods, value, context, self.types, 0)


struct _SequentialFieldNames(Defaultable, Movable):
    # Fixed operation metadata is built once; execution never recreates the
    # tuple whose identity participates in prepared admission. Mutable model
    # fields and call arguments still receive their normal admission.
    var names: List[PythonObject]

    def __init__(out self):
        self.names = List[PythonObject]()


comptime _SEQUENTIAL_FIELD_NAMES = SharedSlot[_SequentialFieldNames, "MojolearnSequentialFieldNamesV3"]


def _read_fields(operation: Int) raises -> PythonObject:
    var slot = -1
    if operation == SEQUENTIAL_OPN_LAYERS or operation == SEQUENTIAL_OPN_TABLE or operation == SEQUENTIAL_OPN_PROGRAM:
        slot = 0
    elif operation == SEQUENTIAL_OPN_FORWARD:
        slot = 1
    elif operation == SEQUENTIAL_OPN_PREDICT or operation == SEQUENTIAL_OPN_PREDICT_PROBA:
        slot = 2
    if slot < 0:
        return PythonObject(None)
    var saved = _SEQUENTIAL_FIELD_NAMES.get_or_create_ptr()
    if len(saved[].names) == 0:
        # Publish only a complete inventory if initialization raises.
        var names = List[PythonObject]()
        names.append(_read_fields_full(SEQUENTIAL_OPN_LAYERS))
        names.append(_read_fields_full(SEQUENTIAL_OPN_FORWARD))
        names.append(_read_fields_full(SEQUENTIAL_OPN_PREDICT))
        saved[].names = names^
    return saved[].names[slot]


def _read_fields_full(operation: Int) raises -> PythonObject:
    """The model fields a read-only operation reads, in inventory order, or
    None for an operation that gets the full inventory walk.

    Each list is the exact set of fields the operation's native path reads
    (sequential_description, sequential_weights, sequential_execution):
    layers/table/program read `_layers`; forward also reads the fitted metadata and
    `params_`; predict/predict_proba also read `_fit_loss`, `_y_1d` and
    `classes_`. Optimizer state, training history and the other fit fields
    are never read by these operations, so walking them only re-admitted
    values the operation ignores. fit, save, load_weights, targets and the
    description edits (construct/add/append/compile) mutate or serialize
    the whole model and keep the full walk.
    """
    if operation == SEQUENTIAL_OPN_LAYERS or operation == SEQUENTIAL_OPN_TABLE or operation == SEQUENTIAL_OPN_PROGRAM:
        return Python.tuple("_layers")
    if operation == SEQUENTIAL_OPN_FORWARD:
        return Python.tuple("numeric_mode", "_layers", "params_", "n_features_in_", "n_outputs_", "_sample_shape")
    if operation == SEQUENTIAL_OPN_PREDICT or operation == SEQUENTIAL_OPN_PREDICT_PROBA:
        return Python.tuple("numeric_mode", "_layers", "params_", "n_features_in_", "n_outputs_", "_sample_shape",
                            "_fit_loss", "_y_1d", "classes_")
    return PythonObject(None)


struct SequentialAdmissions(Movable, Writable):
    # Keyed by the operation code (bindings/sequential_keys_unpack.mojo).
    var operations: Dict[Int, PythonObject]

    def __init__(out self):
        self.operations = Dict[Int, PythonObject]()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SequentialAdmissions(native)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


# v4: SequentialAdmissions is keyed by the operation code (was the name).
comptime _SEQUENTIAL_ADMIT_SLOT = "sequential_admit_v4"


def sequential_admit(mut mods: NativeModules, model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises:
    var nk = sequential_keys()
    var types = _cached_value_types(mods, context)
    if operation == SEQUENTIAL_OPN_LOAD_CHECKPOINT:
        if model is not py_item(context, nk[].k_sequential_class):
            raise Error("TypeError: Sequential checkpoint loading requires the native Sequential class")
    elif operation != SEQUENTIAL_OPN_INITIALIZE:
        if py_type(model) is not py_item(context, nk[].k_sequential_class):
            # lane nn-unet-2: UNet(...) passes the class itself, as checkpoint loading does, and reads no model
            # field; its arguments take the walk every operation's arguments take (the end of this function).
            # Tested only on this refusal's path: every other operation pays nothing new.
            if operation == SEQUENTIAL_OPN_UNET and model is py_item(context, nk[].k_sequential_class):
                _sequential_admit_value(mods, args, context, types, 0)
                return
            # lane nn-layers-3d: a layer object's construction passes the new object (an exact Conv3d,
            # ConvTranspose2d, ConvTranspose3d or Upsample) and reads no Sequential field; on this refusal path only
            if operation == SEQUENTIAL_OPN_LAYER_SPEC and _layer_spec_object(model, context):
                _sequential_admit_value(mods, args, context, types, 0)
                return
            # lane p090n-bytelm: LanguageModel(...) passes the class itself, as UNet does, on the no-match path (-1)
            # with its own context (the Sequential context and the config class: bindings/mojolearn/
            # _x_sequence_language_model.py). The config is admitted by exact type (None or the connected
            # LanguageModelConfig class: its fields are read natively), the other arguments by the walk. On this
            # refusal path only; the door dispatches the name and refuses any other no-match name.
            if (operation == -1 and model is py_item(context, nk[].k_sequential_class)
                    and py_contains(context, PythonObject("language_model_config_class"))):
                var config = args[0]
                if config is not None and py_type(config) is not py_item(
                        context, PythonObject("language_model_config_class")):
                    raise Error("TypeError: config must be a LanguageModelConfig or None")
                for k in range(1, len(args)):  # driver-loop: over the call's arguments (at most eight)
                    _sequential_admit_value(mods, args[k], context, types, 0)
                return
            raise Error("TypeError: Sequential requires its native public class, without Python subclass hooks")
        var fields = py_fields(model)
        # One admission per public call, before any native read and before the
        # provider call releases the GIL; nothing re-reads a field after it.
        var names = _read_fields(operation)
        if names is None:
            names = py_item(context, nk[].k_model_fields)
        # Prepared admission: the model's fields are admitted once and again
        # only when one of them, or any container item within the admitted
        # depth, changed identity (fit, set_params, load). Arguments are
        # admitted on every call.
        var cache = prepared_get(mods, _SEQUENTIAL_ADMIT_SLOT, model)
        # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
        var seen = Optional[PythonObject]()
        if cache is not None:
            var admitted = cache.downcast_value_ptr[SequentialAdmissions]()
            if operation in admitted[].operations:
                seen = py_present(admitted[].operations[operation])
        var hit = False
        if Bool(seen):
            try:
                var retained = seen.value().downcast_value_ptr[NativeIdentityKey]()
                var offset = 0
                hit = retained[].matches_identity(context, offset) and retained[].matches(names, offset)
                for k in range(len(names)):  # driver-loop: over admitted model field identities
                    if not hit:
                        break
                    var present = py_contains(fields, names[k])
                    hit = retained[].matches_identity(PythonObject(present), offset)
                    if hit and present:
                        hit = retained[].matches(fields[names[k]], offset, 0, 65)
                hit = hit and retained[].complete(offset)
            except:
                hit = False
        if not hit:
            var key = NativeIdentityKey(mods)
            var stable = True
            try:
                key.add_identity(context)
                key.add(names)
                for k in range(len(names)):  # driver-loop: over model fields captured before admission
                    var present = py_contains(fields, names[k])
                    key.add_identity(PythonObject(present))
                    if present:
                        key.add(fields[names[k]], 0, 65)
            except:
                # Uncacheable nesting still follows ordinary public admission.
                stable = False
            for k in range(len(names)):  # driver-loop: over model metadata and native buffer owners used by execution
                if py_contains(fields, names[k]):
                    _sequential_admit_value(mods, fields[names[k]], context, types, 0)
            var factory_class = py_get(context, nk[].k_defaultdict_class)
            for k in range(len(key.objects)):  # driver-loop: over captured field ownership references
                if factory_class is not None and py_type(key.objects[k]) is factory_class:
                    stable = False
                    break
            if stable and not key.retains(model):
                if cache is None:
                    cache = PythonObject(alloc=SequentialAdmissions())
                var admitted = cache.downcast_value_ptr[SequentialAdmissions]()
                admitted[].operations[operation] = PythonObject(alloc=key^)
                prepared_put(mods, _SEQUENTIAL_ADMIT_SLOT, model, cache)
    # `to()` takes a torch.dtype or NumPy dtype, which the input-type walk
    # refuses; its arguments are admitted by exact type in
    # bindings/torch_to_unpack.mojo before anything reads them.
    if operation != SEQUENTIAL_OPN_TO:
        try:
            _sequential_admit_value(mods, args, context, types, 0)
        except refused:
            # A Python scale_fn (CyclicLR's callable) is refused by name, in compile's own words (lane tfix2-misc;
            # test_sequential_optim2_boundary refusals[scale_fn]): the walk meets the callable before compile's
            # cyclic branch and answered the generic 'native input types' text, naming no parameter ("a parameter we
            # cannot honour is refused with a message that names the supported alternative"). Refusal path only:
            # an admitted call pays one try.
            if (operation == SEQUENTIAL_OPN_COMPILE and len(args) == 4 and len(args[3]) > 9
                    and args[3][9] is not None
                    and family_callable(args[3][9])):
                raise Error(NN_SCALE_FN_WORDS)
            raise refused^
