# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SURVX FAMILY'S GPU BINDING (lane cov-nf-b, GPU-gap round, 2026-12-01; release family survx).

`x_survx_native_api_v1` (operation 0, survx/native_entry.mojo; lane typed-core-L8 wave 5, was the by-name
`x_survx_run` export) is RUN of one survx request (a read, or an accelerated failure time / Aalen-Johansen /
Fine-Gray fit request) on this image's device: the Int words at an address that the family's doors
(bindings/survx_aj_door.mojo, survx_cr_door.mojo, survx_aft_door.mojo, in the host binding `_mojolearn_x_survx_host`)
wrote and keep alive for the call (survx/reads.mojo `ReadWords`), run by survx/survx_device.mojo. The doors call it
with the GIL released; a refusal propagates as the native error in the family's words. Typed Mojo only: no Python
object is read here. The pattern is the survival family's GPU image (bindings/_mojolearn_x_survival.mojo).

python/mojolearn/_survx_door.py connects this image once, at import, into the family's context (`survx_gpu_image`),
and the doors call it for a read whose admitted device is the GPU. The fits' Cox steps run on the survival family's
GPU image (`survival_gpu_image`, the same context). Module state: the DeviceContext slot of
survx/survx_device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from survx.native_entry import SURVX_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_survx_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_survx_native_api_v1`, survx/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 5; code recoverable at d65148101f.
# Restore: git show d65148101f:bindings/_mojolearn_x_survx.mojo


def x_survx_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (survx/native_entry.mojo) as a descriptor capsule."""
    var api = SURVX_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_survx.mojo (the per-binding build)
# and in the merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_survx() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_survx")
        m.def_function[x_survx_native_api_v1_binding]("x_survx_native_api_v1")
        m.def_function[entry_numeric_mode]("x_survx_numeric_mode")
        m.def_function[entry_vendor]("x_survx_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_survx: ", e))
