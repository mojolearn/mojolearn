# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONFORMAL FAMILY'S GPU BINDING (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round; release family
conformal).

`x_conformal_native_api_v1` (operation 0, conformal/native_entry.mojo; lane typed-core-L8 wave 5, was the by-name
`x_conformal_run` export) is RUN of one conformal request on this image's device: the Int64 words at an address that
the family's doors (bindings/conformal_array_door.mojo, bindings/conformal_estimator_door.mojo, in the host binding
`_mojolearn_x_conformal_host`) wrote and keep alive for the call (conformal/request.mojo), run by
conformal/device.mojo. The doors call it with the GIL released; a refusal propagates as the native error in the
family's words. Typed Mojo only: no Python object is read here.

The doors stay in the host binding: python/mojolearn/_conformal_door.py connects this image once, at import, into
the family's context (`conformal_gpu_image`), and the doors call it for a call whose admitted device is the GPU.
Module state: the DeviceContext slot of conformal/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from conformal.native_entry import CONFORMAL_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_conformal_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_conformal_native_api_v1`, conformal/native_entry.mojo, the same body) deleted 2026-12-04 by lane
# typed-core-L8 wave 5; code recoverable at 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_conformal.mojo


def x_conformal_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (conformal/native_entry.mojo) as a descriptor capsule."""
    var api = CONFORMAL_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_conformal.mojo (the per-binding
# build, written by tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_conformal() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_conformal")
        m.def_function[x_conformal_native_api_v1_binding]("x_conformal_native_api_v1")
        m.def_function[entry_numeric_mode]("x_conformal_numeric_mode")
        m.def_function[entry_vendor]("x_conformal_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_conformal: ", e))
