# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CHEM FAMILY'S GPU BINDING (lane nf-chem, 2026-12-01; release family chem). Named _mojolearn_chem (the PUBLISH
pattern tools/python_free_dirs.sh admits).

`chem_run(words, count)` is RUN of one fingerprint, descriptor, Butina or MaxMin request on this image's device: the Int64 words at
address `words` that the family's door (bindings/chem_door.mojo, in the host binding `_mojolearn_chem_host`) wrote
and keeps alive for the call (chem/run.mojo). It runs chem/chem_dev.mojo with the GIL released and returns None, or
the error's text. Typed Mojo only: no Python object is read here but the two integers.

python/mojolearn/_chem_door.py connects this image once, at import, into the family's context (`chem_gpu_image`);
the door calls it for a call whose admitted device is the GPU. Module state: the DeviceContext slot of
chem/chem_dev.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from chem.run_device import run_device


def chem_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def chem_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def chem_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_chem.mojo (generated) and in the
# merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_chem() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_chem")
        m.def_function[chem_run_binding]("chem_run")
        m.def_function[chem_numeric_mode_binding]("chem_numeric_mode")
        m.def_function[chem_vendor_binding]("chem_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_chem: ", e))
