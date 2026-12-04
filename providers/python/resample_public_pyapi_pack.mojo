# SPDX-License-Identifier: Apache-2.0
# Import-connected resampling binding selection inside the public operation.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from bindings.native_loaded_module_door import native_loaded_module
from bindings.resample_keys_unpack import resample_keys
from bindings.py_balanced import py_item
from bindings.operation_names_linops import (
    LINOPS_OPN_FAMILY_RS_BOOTSTRAP, LINOPS_OPN_FAMILY_RS_PERMUTATION_TEST, LINOPS_OPN_FAMILY_RS_MONTE_CARLO_INTEGRATE,
)


# The resampling functions have a device image (`_mojolearn_resample` of the
# GPU set) and a CPU identical image (its host route, connected beside it at
# import: python/mojolearn/resample.py `connect_bindings`).
comptime RS_HAS_GPU = True
comptime RS_HAS_CPU = True


def resample_device(word: PythonObject, name: String, context: PythonObject) raises -> FunctionDevice:
    """UNPACK of a resampling function's `device=` (lane vdf-misc): the shared
    admission (providers/python/function_device_boundary_door.mojo), once per
    public call, before any work. None is one identity compare."""
    if word is None:
        return function_device_default()
    return function_device_admit(word, name, RS_HAS_GPU, RS_HAS_CPU, context, native_loaded_module("builtins"))


def resample_arguments(operation: Int, args: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    if len(args) == 0 or args[0] is not None:
        return args
    # A public call's last item is its `device` (lane vdf-misc), the item
    # before it its numeric_mode (two before it for bootstrap and
    # permutation_test, which end with paired / permutation_type).
    var last = len(args) - 1
    var index = last - 1
    var name = String("monte_carlo_integrate")
    # bw2-linalg: `operation` is a leaf code of bindings/operation_names_linops.mojo.
    if operation == LINOPS_OPN_FAMILY_RS_BOOTSTRAP or operation == LINOPS_OPN_FAMILY_RS_PERMUTATION_TEST:
        index -= 1
        name = "bootstrap" if operation == LINOPS_OPN_FAMILY_RS_BOOTSTRAP else "permutation_test"
    elif operation != LINOPS_OPN_FAMILY_RS_MONTE_CARLO_INTEGRATE:
        name = "resample_indices"
    var device = resample_device(args[last], name, context)
    var binding = estimator_binding_device(device, args[index], "_mojolearn_resample", context, False)
    # One tuple concatenation (perf3-nbr-msel-trees), not a list built by
    # one append per argument and copied into a tuple; the device item is
    # not handed on (RUN never sees the word).
    from bindings.py_slice_native import py_slice
    return Python.tuple(binding) + py_slice(args, 1, last)


def resample_result_layout(index: Int, context: PythonObject) raises -> PythonObject:
    var nk = resample_keys()
    from bindings.mode_metadata_native_door import _class_fields
    from bindings.py_balanced import py_get
    from bindings.native_loaded_module_door import native_loaded_module, NativeModules
    from bindings.native_class_admission_door import class_record, class_admit
    var b = native_loaded_module("builtins")
    var cls = py_item(context, nk[].k_family_rs_result_classes)[index]
    if py_type(cls) is not b.type:
        raise Error("TypeError: resampling result metadata requires the connected ordinary type")
    # perf3-nbr-msel-trees: the ancestry and finalizer checks read class
    # state only; they run once per class state (native_class_admission type
    # watcher record, payload the layout index), not on every result. Without
    # type watchers (Python < 3.12) they run every time, as before.
    var mods = NativeModules()
    var held = class_record(mods, "resample_result_layout_v1", cls)
    if held is not None and Int(py=held) == index:
        return cls
    var bases = py_call(py_item(b.type.__dict__, nk[].k___bases__).__get__, cls)
    if len(bases) != 1 or bases[0] is not (b.tuple if index == 3 else b.object):
        raise Error("TypeError: resampling result class ancestry changed")
    var fields = _class_fields(cls)
    if py_get(fields, nk[].k___del__) is not None:
        raise Error("TypeError: resampling result storage cannot invoke Python finalizers")
    class_admit(mods, "resample_result_layout_v1", cls, PythonObject(index))
    return cls


def resample_result_initialize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = resample_keys()
    from bindings.mode_metadata_native_door import _fields, _class_fields
    from bindings.py_balanced import py_contains, py_setitem, py_get
    from bindings.native_owner_lifetime_door import native_release_admit, native_release_weakrefs
    from bindings.native_instance_item_pack import native_instance_item
    from bindings.classical_attributes_door import classical_connect_numpy
    from bindings.py_attr import py_attr
    from bindings.native_loaded_module_door import native_loaded_module
    var b = builtin_types()
    var model = args[0]
    if py_type(args[1]) is not b[].t_str:
        raise Error("TypeError: resampling result kind must be a native string")
    var kind = String(args[1])
    var classes = py_item(context, nk[].k_family_rs_result_classes)
    var index = 0 if kind == "bootstrap" else 1 if kind == "permutation" else 2
    if kind != "bootstrap" and kind != "permutation" and kind != "monte_carlo":
        raise Error("ValueError: unknown resampling result kind")
    if py_type(model) is not classes[index]:
        raise Error("TypeError: resampling result initialization requires the connected result class")
    var names = (Python.tuple("point_estimate", "distribution", "sorted_distribution", "standard_error", "confidence_interval", "order_low", "order_high")
                 if index == 0 else (Python.tuple("statistic", "null_distribution", "pvalue", "count_less", "count_greater")
                 if index == 1 else Python.tuple("integral", "mean", "volume", "closed_form")))
    _ = resample_result_layout(index, context)
    var namespace = _class_fields(classes[index])
    for i in range(len(names)):  # driver-loop: fixed result fields cannot invoke replacement descriptors
        if py_contains(namespace, names[i]):
            raise Error("TypeError: resampling result fields require ordinary instance storage")
    var fields = _fields(model)
    var replacements = Python.list()
    # Prepare every incoming owner, including the interval, before examining
    # releases. A late refusal cannot leave a partially initialized result.
    if index == 0:
        for i in range(4):  # driver-loop: fixed BootstrapResult fields
            py_call(replacements.append, args[i + 2])
        var interval = py_call(b[].t_tuple.__new__, resample_result_layout(3, context), Python.tuple(args[6], args[7]))
        py_call(replacements.append, interval)
        py_call(replacements.append, args[8])
        py_call(replacements.append, args[9])
    else:
        for i in range(len(names)):  # driver-loop: fixed PermutationTestResult/MonteCarloResult fields
            py_call(replacements.append, args[i + 2])
    classical_connect_numpy(context)
    for i in range(len(names)):  # driver-loop: admit every replaced owner before the first field mutation
        if not py_contains(fields, names[i]):
            continue
        var previous = native_instance_item(fields, names[i])
        if previous is replacements[i]:
            continue
        if py_type(previous) is classes[3]:
            # ConfidenceInterval is the package's tuple subclass. Inspect its
            # native tuple storage and class finalizer rather than invoking
            # its Python namedtuple accessors or broadening owner admission.
            var interval_fields = _class_fields(classes[3])
            if py_get(interval_fields, nk[].k___del__) is not None:
                raise Error("TypeError: resampling result replacement cannot release interval finalizers")
            native_release_weakrefs(previous, context)
            var count = Int(py=py_call(py_attr(b[].t_tuple, "__len__"), previous))
            for j in range(count):  # driver-loop: native interval elements can own callback-bearing values
                native_release_admit(py_call(py_attr(b[].t_tuple, "__getitem__"), previous, j), context)
        else:
            native_release_admit(previous, context)
    for i in range(len(names)):  # driver-loop: commit only after all old owners passed release admission
        py_setitem(fields, names[i], replacements[i])
    return PythonObject(None)
