# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GEOSTAT FAMILY'S GPU BINDING `_mojolearn_geostat` (lane nf-kriging, 2026-12-01; release family `geostat`).
The module body; the integrator re-exports it from bindings/_mojolearn_geostat.mojo (geostat/REGISTRATION.md).

`x_geostat_run(words, count)` is RUN of one geostat request on this image's device: the Int64 words at address
`words` that the family's door (bindings/geostat_door.mojo, in the host binding `_mojolearn_geostat_host`) wrote
and keeps alive for the call (geostat/run.mojo). It runs geostat/device.mojo with the GIL released and returns
None, or the error's text. Typed Mojo only: no Python object is read here but the two integers.
Module state: the DeviceContext slot of geostat/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from geostat.device import run_device


def x_geostat_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the request of `count` Int64 words at address `words`."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with GILReleased(Python()):
        try:
            run_device(address, n)
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def x_geostat_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_geostat_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


def build__mojolearn_geostat() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_geostat")
        m.def_function[x_geostat_run_binding]("x_geostat_run")
        m.def_function[x_geostat_numeric_mode_binding]("x_geostat_numeric_mode")
        m.def_function[x_geostat_vendor_binding]("x_geostat_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_geostat: ", e))
