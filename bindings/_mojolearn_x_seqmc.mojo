# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENTIAL-MODELS FAMILY'S GPU BINDING (lane nf-particle-hmm, 2026-12-01; release family seqmc).

`x_seqmc_run(words, count)` is RUN of one hidden-Markov-model or particle-filter request on this image's device:
the Int64 words at address `words` that the family's door (bindings/seqmc_hmm_door.mojo, bindings/seqmc_pf_door.mojo,
in the host binding `_mojolearn_x_seqmc_host`) wrote and keeps alive for the call (seqmc/words.mojo). It runs
seqmc/device.mojo with the GIL released and returns None, or the error's text (the door raises it in the family's
words). Typed Mojo only: no Python object is read here but the two integers.

The door stays in the host binding: python/mojolearn/_seqmc_door.py connects this image once, at import, into the
family's context (`seqmc_gpu_image`), and the door calls it for a request whose admitted device is the GPU.
Module state: the DeviceContext slot of seqmc/hmm_device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from seqmc.device import run_device


def x_seqmc_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def x_seqmc_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_seqmc_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_seqmc.mojo (written by
# tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_seqmc() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_seqmc")
        m.def_function[x_seqmc_run_binding]("x_seqmc_run")
        m.def_function[x_seqmc_numeric_mode_binding]("x_seqmc_numeric_mode")
        m.def_function[x_seqmc_vendor_binding]("x_seqmc_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_seqmc: ", e))
