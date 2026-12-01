# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SURVX FAMILY'S GPU BINDING (lane cov-nf-b, GPU-gap round, 2026-12-01; release family survx).

`x_survx_run(words, count)` is RUN of one survx request (a read, or an accelerated failure time fit) on this image's
device: the Int words at address
`words` that the family's doors (bindings/survx_aj_door.mojo, survx_cr_door.mojo, survx_aft_door.mojo, in the host
binding `_mojolearn_x_survx_host`) wrote and keep alive for the call (survx/reads.mojo `ReadWords`). It runs
survx/survx_device.mojo with the GIL released and returns None, or the error's text (the door raises it in the
family's words). Typed Mojo only: no Python object is read here but the two integers. The pattern is the survival
family's GPU image (bindings/_mojolearn_x_survival.mojo).

python/mojolearn/_survx_door.py connects this image once, at import, into the family's context (`survx_gpu_image`),
and the doors call it for a read whose admitted device is the GPU. The fits' Cox steps run on the survival family's
GPU image (`survival_gpu_image`, the same context). Module state: the DeviceContext slot of
survx/survx_device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from survx.survx_device import survx_run_device


def x_survx_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN: the request of `count` Int words at address `words` (a read, or an AFT fit)."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with GILReleased(Python()):
        try:
            survx_run_device(address, n)
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def x_survx_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_survx_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_survx.mojo (the per-binding build)
# and in the merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_x_survx() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_survx")
        m.def_function[x_survx_run_binding]("x_survx_run")
        m.def_function[x_survx_numeric_mode_binding]("x_survx_numeric_mode")
        m.def_function[x_survx_vendor_binding]("x_survx_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_survx: ", e))
