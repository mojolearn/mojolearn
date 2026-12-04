# SPDX-License-Identifier: Apache-2.0
# One admitted device-program request through the existing whole-model provider.
# Framework capture/registration is separate; this boundary retains the program,
# selected Session owner, descriptors and caller storage through synchronous run.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_fields, py_type, py_get
from bindings.native_loaded_module_door import native_loaded_module
from providers.python.autograd_program_arrays_pyapi_door import program_admit_value
from providers.python.neural_descriptor_pyapi_door import NativeDescriptorResource, NeuralDescriptorProvider, neural_descriptor_execute, neural_descriptor_entry
from sequence.neural_model_dispatch import PROGRAM_DEVICE_RUN
from autograd.autograd_device_provider_run import _descriptor_kind
from bindings.autograd_keys_unpack import autograd_keys
from bindings.py_balanced import py_item


def _metadata_sequence(value: PythonObject) raises:
    var b = builtin_types()
    if py_type(value) is not b[].t_list and py_type(value) is not b[].t_tuple:
        raise Error("TypeError: program descriptors require native list or tuple metadata")


def imported_device_provider_run(snapshot: PythonObject, descriptors: PythonObject,
                                 output_addresses: PythonObject) raises:
    var fields = snapshot[0]
    var session_fields = snapshot[1]
    var nk = autograd_keys()
    if py_item(session_fields, nk[].k__id) is None:
        raise Error("ValueError: this session is closed")
    var b = native_loaded_module("builtins")
    if py_type(py_item(session_fields, nk[].k__id)) is not b.int or py_type(py_item(fields, nk[].k__id)) is not b.int:
        raise Error("TypeError: program and Session handles require native integers")
    var lifetime = py_item(session_fields, nk[].k__lifetime)
    var owner = lifetime.downcast_value_ptr[NativeDescriptorResource]()
    if owner[].handle == 0 or owner[].handle != Int(py=py_item(session_fields, nk[].k__id)):
        raise Error("TypeError: Session handle differs from its native registry owner")
    var provider = owner[].provider.downcast_value_ptr[NeuralDescriptorProvider]()
    var binding = py_item(session_fields, nk[].k__b)
    # _b can be the supported Python module facade. Compare its retained native
    # factory, rather than requiring that facade to be the extension module.
    if py_type(binding) is not py_type(b):
        raise Error("TypeError: Session binding requires exact module storage")
    if py_get(py_fields(binding), nk[].k_model_native_api_v1) is not provider[].factory:
        raise Error("TypeError: Session binding differs from its native provider")
    if provider[].factory is not neural_descriptor_entry(provider[].module, "model_native_api_v1"):
        raise Error("TypeError: Session provider factory changed; reconnect the compiled binding")
    var inputs = snapshot[2]
    var outputs = snapshot[3]
    program_admit_value(descriptors)
    program_admit_value(output_addresses)
    _metadata_sequence(inputs)
    _metadata_sequence(outputs)
    _metadata_sequence(descriptors)
    _metadata_sequence(output_addresses)
    if len(inputs) != len(descriptors):
        raise Error("ValueError: the model takes " + String(len(inputs)) + " inputs, got " + String(len(descriptors)))
    if len(outputs) != len(output_addresses):
        raise Error("ValueError: the model returns " + String(len(outputs)) + " outputs, got " + String(len(output_addresses)) + " output buffers")
    var addresses = List[Int]()
    var words = owner[].context.copy()
    words.append(owner[].handle)
    words.append(Int(py=py_item(fields, nk[].k__id)))
    words.append(len(inputs))
    words.append(len(outputs))
    for k in range(len(inputs)):  # driver-loop: over admitted device input metadata
        var descriptor = descriptors[k]
        _metadata_sequence(descriptor)
        _metadata_sequence(inputs[k])
        if len(descriptor) != 3:
            raise Error("TypeError: device input descriptor requires address, shape and dtype")
        if len(inputs[k]) != 3 or py_type(descriptor[2]) is not b.str:
            raise Error("TypeError: program input metadata requires name, shape and native dtype text")
        _metadata_sequence(descriptor[1])
        _metadata_sequence(inputs[k][1])
        # Row N142: the dims are compared as native Ints (the declared ones
        # are the kept spec tuples of exact ints, imported_program_snapshot);
        # the Python tuple build and `==` run only to spell a mismatch.
        var given = descriptor[1]
        var wanted = inputs[k][1]
        var rank = len(given)
        var same = rank == len(wanted)
        var dims = List[Int]()
        if same:
            for axis in range(rank):  # small-loop(given: admitted input rank, at most eight)
                if py_type(given[axis]) is not b.int:
                    same = False
                    break
                var d = Int(py=given[axis])
                if d != Int(py=wanted[axis]):
                    same = False
                    break
                dims.append(d)
        if not same:
            var given_t = py_call(b.tuple, given)
            var wanted_t = py_call(b.tuple, wanted)
            if not Bool(py=given_t == wanted_t):
                raise Error("ValueError: input " + String(py=py_call(b.repr, inputs[k][0])) + " must have the shape "
                    + String(py=py_call(b.repr, wanted_t)) + ", got " + String(py=py_call(b.repr, given_t)))
            dims.clear()
            for axis in range(len(given_t)):  # small-loop(given: admitted input rank, at most eight)
                dims.append(Int(py=given_t[axis]))
        var kind = _descriptor_kind(String(descriptor[2]))
        if len(dims) > 8:
            raise Error("ValueError: program descriptor rank must be at most eight")
        addresses.append(Int(py=descriptor[0]))
        words.append(kind[0])
        words.append(kind[1])
        words.append(len(dims))
        for axis in range(len(dims)):  # small-loop(dims: admitted input rank, at most eight)
            words.append(dims[axis])
    for k in range(len(outputs)):  # driver-loop: over admitted device output metadata
        _metadata_sequence(outputs[k])
        if len(outputs[k]) != 3:
            raise Error("TypeError: program output metadata requires name, shape and dtype")
        _metadata_sequence(outputs[k][1])
        var dims = outputs[k][1]
        if len(dims) > 8:
            raise Error("ValueError: program descriptor rank must be at most eight")
        addresses.append(Int(py=output_addresses[k]))
        words.append(len(dims))
        for axis in range(len(dims)):  # small-loop(dims: admitted output rank, at most eight)
            words.append(Int(py=dims[axis]))
    # Keep the GIL as the original packed device-program door did: the Session
    # registry and tape are not silently given new concurrent mutation semantics.
    _ = neural_descriptor_execute(owner[].provider, PROGRAM_DEVICE_RUN, addresses, words, List[Float64](), False)
    _ = lifetime
    _ = snapshot
    _ = descriptors
    _ = output_addresses
