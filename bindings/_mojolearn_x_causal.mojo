# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CAUSAL FAMILY'S GPU BINDING (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round; release family causal).

`x_causal_native_api_v1` (operation 0, causal/native_entry.mojo; was `x_causal_run`) is RUN of one causal device request on this image's device: the Int64 words at address
`words` that the family's doors (bindings/causal_*_door.mojo, in the host binding `_mojolearn_x_causal_host`) wrote
and keep alive for the call (causal/request.mojo). It runs causal/device.mojo with the GIL released and returns None,
or the error's text (the door raises it in the family's words). Typed Mojo only: no Python object is read here but
the two integers.

The doors stay in the host binding: python/mojolearn/_causal_door.py connects this image once, at import, into the
family's context (`causal_gpu_image`), and a door calls it for a call whose admitted device is the GPU. Module state:
the DeviceContext slot of causal/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from causal.native_entry import CAUSAL_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_causal_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_causal_native_api_v1`, causal/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 4f; code recoverable at 8eac0d111d.
# Restore: git show 8eac0d111d:bindings/_mojolearn_x_causal.mojo


def x_causal_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (causal/native_entry.mojo) as a descriptor capsule."""
    var api = CAUSAL_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_causal.mojo (the per-binding build,
# written by tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_causal() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_causal")
        m.def_function[x_causal_native_api_v1_binding]("x_causal_native_api_v1")
        m.def_function[entry_numeric_mode]("x_causal_numeric_mode")
        m.def_function[entry_vendor]("x_causal_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_causal: ", e))
