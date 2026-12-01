# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image of one mixed-models call (GPU-gap round, lane cov-nf-b, 2026-12-01): the model's `device` admitted
(None: the installation's device; "gpu"; "cpu"), then the binding that runs it (the device image
`_mojolearn_x_mixedmodels`, or its host twin for device="cpu" beside a GPU set and on a CPU-only install) and that
binding's table "mojolearn.mixedmodels.v1". Read once per call, after every refusal of the call's own arguments
(astro's door form). No module state."""
from std.python import PythonObject
from core.function_device import FunctionDevice, function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once
from mixedmodels.plan import MM_NATIVE_ABI_NAME, MM_NATIVE_OPERATIONS

#: The family's device image (bindings/_mojolearn_x_mixedmodels.mojo); its host twin is `_mojolearn_x_mixedmodels_host`.
comptime MM_BINDING = "_mojolearn_x_mixedmodels"
#: Every fit and read has both columns, so device="cpu" beside a GPU set runs the host image.
comptime MM_HAS_GPU = True
comptime MM_HAS_CPU = True


def mm_call_device(word: PythonObject, where: String, context: PythonObject, b: PythonObject) raises -> FunctionDevice:
    """The admitted `device` of a call (UNPACK: refuses a bad value by name)."""
    if word is None:
        return function_device_default()
    return function_device_admit(word, where, MM_HAS_GPU, MM_HAS_CPU, context, b)


def mm_provider(device: FunctionDevice, context: PythonObject) raises -> PythonObject:
    """The table of the image that runs the call."""
    var binding = estimator_binding_device(device, PythonObject(None), MM_BINDING, context, True)
    return neural_descriptor_connect_once(binding, "mixedmodels_native_api_v1", MM_NATIVE_ABI_NAME,
                                          MM_NATIVE_OPERATIONS)
