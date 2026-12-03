# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONFORMAL FAMILY'S GPU BINDING (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round; release family
conformal).

`x_conformal_run(words, count)` is RUN of one conformal request on this image's device: the Int64 words at address
`words` that the family's doors (bindings/conformal_array_door.mojo, bindings/conformal_estimator_door.mojo, in the
host binding `_mojolearn_x_conformal_host`) wrote and keep alive for the call (conformal/request.mojo). It runs
conformal/device.mojo with the GIL released and returns None, or the error's text (the door raises it in the
family's words). Typed Mojo only: no Python object is read here but the two integers.

The doors stay in the host binding: python/mojolearn/_conformal_door.py connects this image once, at import, into
the family's context (`conformal_gpu_image`), and the doors call it for a call whose admitted device is the GPU.
Module state: the DeviceContext slot of conformal/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from conformal.device import run_device


def x_conformal_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def x_conformal_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_conformal_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_conformal.mojo (the per-binding
# build, written by tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_conformal() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_conformal")
        m.def_function[x_conformal_run_binding]("x_conformal_run")
        m.def_function[x_conformal_numeric_mode_binding]("x_conformal_numeric_mode")
        m.def_function[x_conformal_vendor_binding]("x_conformal_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_conformal: ", e))
