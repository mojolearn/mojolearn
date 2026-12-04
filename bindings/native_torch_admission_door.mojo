# SPDX-License-Identifier: Apache-2.0
# Torch's ordinary Tensor type can still dispatch to Python mode hooks.
# Read only Torch's native thread-local stack/dispatch-key metadata before
# touching a Tensor. Never disable modes or call Python torch.overrides /
# torch.utils._python_dispatch helpers. The C entries are the ones used by
# those helpers in the supported installed Torch, and are checked before cache.
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem
from core.shared_slot import SharedSlot
from bindings.native_keys_unpack import native_keys
from bindings.py_balanced import py_item


struct NativeTorchBoundary(Defaultable, Movable):
    var module: PythonObject
    var base: PythonObject
    var tensor: PythonObject
    var parameter: PythonObject
    var entries: PythonObject
    var methods: PythonObject
    var mode_keys: PythonObject
    var pre_dispatch: PythonObject

    def __init__(out self):
        self.module = PythonObject(None)
        self.base = PythonObject(None)
        self.tensor = PythonObject(None)
        self.parameter = PythonObject(None)
        self.entries = PythonObject(None)
        self.methods = PythonObject(None)
        self.mode_keys = PythonObject(None)
        self.pre_dispatch = PythonObject(None)


comptime NATIVE_TORCH = SharedSlot[NativeTorchBoundary, "MojolearnNativeTorchAdmissionV2"]


def _torch_type_fields(cls: PythonObject) raises -> PythonObject:
    var bi = builtin_types()
    # Use type's native dictionary descriptor, bypassing a custom metaclass's
    # __getattribute__ and any user property named __dict__.
    var nk = native_keys()
    return py_call(py_item(bi[].t_type.__dict__, nk[].k___dict__).__get__, cls)


def native_torch_exact(cls: PythonObject) raises -> Bool:
    var bi = builtin_types()
    var sys = native_loaded_module("sys")
    var module = py_get(sys.modules, "torch._tensor")
    if module is None or py_type(module) is not py_type(sys):
        return False
    var fields = py_fields(module)
    var nk = native_keys()
    if cls is py_get(fields, nk[].k_Tensor):
        return True
    var parameter = py_get(sys.modules, "torch.nn.parameter")
    if parameter is not None and py_type(parameter) is py_type(sys):
        return cls is py_get(py_fields(parameter), nk[].k_Parameter)
    return False


def _torch_connect() raises:
    var cache = NATIVE_TORCH.get_or_create_ptr()
    var bi = native_loaded_module("builtins")
    var sys = native_loaded_module("sys")
    var module = py_get(sys.modules, "torch._C")
    if module is None or py_type(module) is not py_type(sys):
        raise Error("TypeError: Torch native mode admission requires its compiled extension")
    if cache[].module is module:
        return
    var fields = py_fields(module)
    var entries = Python.dict()
    # small-loop(the three fixed Torch mode metadata entry names)
    for name in [String("_len_torch_function_stack"), String("_len_torch_dispatch_stack"),
                 String("_dispatch_tls_is_dispatch_key_included")]:
        var entry = py_get(fields, name)
        if entry is None or py_type(entry) is not py_type(bi.len):
            raise Error("TypeError: Torch lacks compiled mode metadata entry " + name)
        if String(entry.__module__) != "torch._C" or String(entry.__name__) != name:
            raise Error("TypeError: Torch mode metadata entry provenance differs: " + name)
        py_setitem(entries, name, entry)
    var nk = native_keys()
    var base = py_get(fields, nk[].k_TensorBase)
    if base is None:
        # Torch 2.1 registers the same native tensor descriptor family only
        # under _TensorBase. Later releases export both names. Admission below
        # still verifies the native methods and the actual Tensor ancestry.
        base = py_get(fields, nk[].k__TensorBase)
    if base is None:
        raise Error("TypeError: Torch lacks native TensorBase metadata")
    var base_fields = _torch_type_fields(base)
    var methods = Python.dict()
    for name in [String("detach"), String("numpy"), String("data_ptr"), String("stride"),  # small-loop(the fixed native tensor method names)
                 String("contiguous"), String("cpu"), String("to"), String("item"), String("numel")]:
        var entry = py_get(base_fields, name)
        if entry is None or py_type(entry) is not py_type(bi.list.append):
            raise Error("TypeError: Torch tensor conversion requires native method " + name)
        py_setitem(methods, name, entry)
    for name in [String("device"), String("dtype"), String("shape")]:  # small-loop(the three fixed tensor descriptor names)
        var entry = py_get(base_fields, name)
        if entry is None or py_type(entry) is not py_type(bi.memoryview.obj):
            raise Error("TypeError: Torch tensor metadata requires native descriptor " + name)
        py_setitem(methods, name, entry)
    var mode_type = py_get(fields, nk[].k__TorchDispatchModeKey)
    var dispatch_type = py_get(fields, nk[].k_DispatchKey)
    if dispatch_type is None:
        raise Error("TypeError: Torch lacks native dispatch key metadata")
    var keys = Python.list()
    var get_mode = py_get(fields, nk[].k__get_dispatch_mode)
    if mode_type is None and get_mode is None:
        # Verified Torch 2.1 native TLS stores every dispatch mode in stack_.
        # Its C stack length therefore covers the modes that modern Torch
        # stores in separate infrastructure slots. Never infer this layout
        # merely from missing APIs in a newer/unknown release.
        # Source: pytorch/v2.1.0/c10/core/impl/TorchDispatchModeTLS.h; actual
        # 2.1.2 C-entry probe retained in the internal compatibility evidence.
        var version_module = py_get(sys.modules, "torch.version")
        if version_module is None or py_type(version_module) is not py_type(sys):
            raise Error("TypeError: Torch unified dispatch metadata requires verified version metadata")
        var version = py_get(py_fields(version_module), nk[].k___version__)
        if py_type(version) is not bi.str or not Bool(py=py_call(version.startswith, "2.1.")):
            raise Error("TypeError: Torch lacks native infrastructure mode metadata for this API family")
    else:
        if mode_type is None or get_mode is None or py_type(get_mode) is not py_type(bi.len):
            raise Error("TypeError: Torch lacks compiled infrastructure mode metadata")
        if String(get_mode.__module__) != "torch._C" or String(get_mode.__name__) != "_get_dispatch_mode":
            raise Error("TypeError: Torch infrastructure mode metadata provenance differs")
        py_setitem(entries, nk[].k__get_dispatch_mode, get_mode)
        var modes = _torch_type_fields(mode_type)
        for name in [String("FAKE"), String("PROXY"), String("FUNCTIONAL")]:  # small-loop(the three fixed dispatch mode keys)
            var key = py_get(modes, name)
            if key is None or py_type(key) is not mode_type:
                raise Error("TypeError: Torch lacks native dispatch mode key " + name)
            py_call(keys.append, key)
    var dispatch = _torch_type_fields(dispatch_type)
    var pre = py_get(dispatch, nk[].k_PreDispatch)
    if pre is None or py_type(pre) is not dispatch_type:
        raise Error("TypeError: Torch lacks native PreDispatch key metadata")
    var torch = py_get(sys.modules, "torch._tensor")
    if torch is None or py_type(torch) is not py_type(sys):
        raise Error("TypeError: Torch native Tensor class metadata is unavailable")
    var public = py_fields(torch)
    cache[].tensor = py_get(public, nk[].k_Tensor)
    cache[].base = base
    var parameter = py_get(sys.modules, "torch.nn.parameter")
    cache[].parameter = PythonObject(None)
    if parameter is not None and py_type(parameter) is py_type(sys):
        cache[].parameter = py_get(py_fields(parameter), nk[].k_Parameter)
    cache[].entries = entries
    cache[].methods = methods
    cache[].mode_keys = keys
    cache[].pre_dispatch = pre
    cache[].module = module


comptime _TORCH_BASE_SLOT = "native_torch_tensor_base_v1"


def native_torch_admit(value: PythonObject) raises:
    _torch_connect()
    var cache = NATIVE_TORCH.get_or_create_ptr()
    var cls = py_type(value)
    if cls is not cache[].tensor and cls is not cache[].parameter:
        raise Error("TypeError: Torch buffers require an exact Tensor or Parameter without Python subclass hooks")
    # The ancestry verdict is kept per class state (class_record; payload
    # True, so the record never retains the class): the type watcher drops it
    # when the class or an ancestor changes (lane ne1-e-table, row N232).
    # The thread-local mode checks below stay per call.
    var mods = NativeModules()
    if class_record(mods, _TORCH_BASE_SLOT, cls) is None:
        var nk = native_keys()
        var bi = builtin_types()
        var hierarchy = py_call(py_item(bi[].t_type.__dict__, nk[].k___mro__).__get__, cls)
        var has_base = False
        for i in range(len(hierarchy)):  # driver-loop: over native Tensor class ancestry metadata
            has_base = has_base or hierarchy[i] is cache[].base
        if not has_base:
            raise Error("TypeError: Torch Tensor class metadata does not derive from its native TensorBase")
        class_admit(mods, _TORCH_BASE_SLOT, cls, PythonObject(True))
    native_torch_modes_admit()


def native_torch_modes_admit() raises:
    _torch_connect()
    var cache = NATIVE_TORCH.get_or_create_ptr()
    var nk = native_keys()
    if Int(py=py_item(cache[].entries, nk[].k__len_torch_function_stack)()) != 0:
        raise Error("TypeError: Torch buffers cannot be used while a Python TorchFunctionMode is active")
    if Int(py=py_item(cache[].entries, nk[].k__len_torch_dispatch_stack)()) != 0:
        raise Error("TypeError: Torch buffers cannot be used while a Python TorchDispatchMode is active")
    for i in range(len(cache[].mode_keys)):  # driver-loop: over native Torch infrastructure mode keys
        if py_call(py_item(cache[].entries, nk[].k__get_dispatch_mode), cache[].mode_keys[i]) is not None:
            raise Error("TypeError: Torch buffers cannot be used while a Python infrastructure dispatch mode is active")
    # Torch's _ops.py sets this native TLS key whenever its Python pre-dispatch
    # stack is nonempty. Refusing the included key needs no Python stack walk.
    if Bool(py=py_call(py_item(cache[].entries, nk[].k__dispatch_tls_is_dispatch_key_included), cache[].pre_dispatch)):
        raise Error("TypeError: Torch buffers cannot be used while Python PreDispatch is active")


def _torch_storage_metadata_admitted(value: PythonObject) raises -> PythonObject:
    # Called only after native_torch_admit. Device was captured separately by
    # callers that choose a transfer route; do not read that metadata twice.
    var methods = NATIVE_TORCH.get_or_create_ptr()[].methods
    var nk = native_keys()
    var dtype = py_call(py_item(methods, nk[].k_dtype).__get__, value)
    var shape = py_call(py_item(methods, nk[].k_shape).__get__, value)
    var address = py_call(py_item(methods, nk[].k_data_ptr), value)
    var strides = py_call(py_item(methods, nk[].k_stride), value)
    return Python.tuple(dtype, shape, strides, address)


def native_torch_storage_metadata(value: PythonObject) raises -> PythonObject:
    native_torch_admit(value)
    return _torch_storage_metadata_admitted(value)


def native_torch_metadata(value: PythonObject) raises -> PythonObject:
    native_torch_admit(value)
    var cache = NATIVE_TORCH.get_or_create_ptr()
    # Invoke native base descriptors directly: an instance can shadow a
    # non-data Tensor method with a Python callable despite having exact type.
    var nk = native_keys()
    var device = py_call(py_item(cache[].methods, nk[].k_device).__get__, value)
    var info = _torch_storage_metadata_admitted(value)
    return Python.tuple(info[0], device.type, info[1], info[2], info[3])


def native_torch_numpy(value: PythonObject) raises -> PythonObject:
    native_torch_admit(value)
    var cache = NATIVE_TORCH.get_or_create_ptr()
    var nk = native_keys()
    var device = py_call(py_item(cache[].methods, nk[].k_device).__get__, value)
    if String(device.type) != "cpu":
        raise Error("TypeError: Torch input must be a host buffer; copy device tensors to CPU explicitly")
    var detached = py_call(py_item(cache[].methods, nk[].k_detach), value)
    var result = py_call(py_item(cache[].methods, nk[].k_numpy), detached)
    _ = detached^
    return result


def native_torch_scalar(value: PythonObject) raises -> Tuple[PythonObject, String]:
    """UNPACK one scalar metadata value using retained native descriptors.

    Calling TensorBase directly avoids mutable instance methods. The same
    thread-local mode admission runs before extraction; a device scalar has
    the synchronization already required by the previous truth conversion.
    No tensor comparison, elementwise allocation or Python operator runs.
    """
    native_torch_admit(value)
    var methods = NATIVE_TORCH.get_or_create_ptr()[].methods
    var nk = native_keys()
    var count = Int(py=py_call(py_item(methods, nk[].k_numel), value))
    if count == 0:
        raise Error("RuntimeError: Boolean value of Tensor with no values is ambiguous")
    if count != 1:
        raise Error("RuntimeError: Boolean value of Tensor with more than one value is ambiguous")
    var dtype = py_call(py_item(methods, nk[].k_dtype).__get__, value)
    var result = py_call(py_item(methods, nk[].k_item), value)
    var name = String(dtype)
    _ = value
    _ = dtype^
    return (result^, name^)


def native_torch_device(value: PythonObject) raises -> PythonObject:
    native_torch_admit(value)
    var nk = native_keys()
    return py_call(py_item(NATIVE_TORCH.get_or_create_ptr()[].methods, nk[].k_device).__get__, value)


def native_torch_contiguous(value: PythonObject, host: Bool) raises -> PythonObject:
    """Detach and prepare a Tensor using only admitted native base entries."""
    native_torch_admit(value)
    var methods = NATIVE_TORCH.get_or_create_ptr()[].methods
    var nk = native_keys()
    var tensor = py_call(py_item(methods, nk[].k_detach), value)
    if host:
        tensor = py_call(py_item(methods, nk[].k_cpu), tensor)
    return py_call(py_item(methods, nk[].k_contiguous), tensor)


def native_torch_to(value: PythonObject, device: PythonObject) raises -> PythonObject:
    native_torch_admit(value)
    var nk = native_keys()
    return py_call(py_item(NATIVE_TORCH.get_or_create_ptr()[].methods, nk[].k_to), value, device)
