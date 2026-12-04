# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GEOSTAT FAMILY'S GPU BINDING `_mojolearn_geostat` (lane nf-kriging, 2026-12-01; release family `geostat`).
The module body; the integrator re-exports it from bindings/_mojolearn_geostat.mojo (geostat/REGISTRATION.md).

`x_geostat_native_api_v1` (operation 0, geostat/native_entry.mojo; was `x_geostat_run`) is RUN of one geostat request on this image's device: the Int64 words at address
`words` that the family's door (bindings/geostat_door.mojo, in the host binding `_mojolearn_geostat_host`) wrote
and keeps alive for the call (geostat/run.mojo). It runs geostat/device.mojo with the GIL released and returns
None, or the error's text. Typed Mojo only: no Python object is read here but the two integers.
Module state: the DeviceContext slot of geostat/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from geostat.native_entry import GEOSTAT_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_geostat_run` export (made unnecessary: the door calls operation 0 of this image's typed
# table `x_geostat_native_api_v1`, geostat/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 4g; code recoverable at 178e7c24d6.
# Restore: git show 178e7c24d6:bindings/_mojolearn_geostat.mojo


def x_geostat_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (geostat/native_entry.mojo) as a descriptor capsule."""
    var api = GEOSTAT_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def build__mojolearn_geostat() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_geostat")
        m.def_function[x_geostat_native_api_v1_binding]("x_geostat_native_api_v1")
        m.def_function[entry_numeric_mode]("geostat_numeric_mode")
        m.def_function[entry_vendor]("geostat_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_geostat: ", e))
