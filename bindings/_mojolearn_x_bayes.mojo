# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BAYESIAN SAMPLING FAMILY'S GPU BINDING (lane nf-mcmc, 2026-12-01; release family bayes).

`x_bayes_run(words, count)` is RUN of one sampling request on this image's device: the Int64 words at address
`words` that the family's door (bindings/bayes_mcmc_door.mojo, in the host binding `_mojolearn_x_bayes_host`) wrote
and keeps alive for the call (bayes/run.mojo). It runs bayes/device.mojo with the GIL released and returns None, or
the error's text (the door raises it in the family's words). Typed Mojo only: no Python object is read here but the
two integers.

`x_bayes_diag(words, count)` is RUN of one diagnostics request on the device (bayes/diag_device.mojo; lane
cov-nf-c-gpu-bayesbe, 2026-12-01): 8 Int64 words, the same contract.

The doors stay in the host binding: python/mojolearn/_bayes_door.py connects this image once, at
import, into the family's context (`bayes_gpu_image`), and the door calls it for a run whose admitted device is the
GPU. Module state: the DeviceContext slot of bayes/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.python.bindings import PythonModuleBuilder
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from bayes.device import run_device
from bayes.diag_device import diag_run_device


def x_bayes_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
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


def x_bayes_diag_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN of the convergence diagnostics on this image's device (bayes/diag_device.mojo; lane cov-nf-c-gpu-bayesbe,
    2026-12-01): the 8 Int64 words at address `words` the diagnostics door wrote (bindings/bayes_diag_door.mojo
    `_DIAG_WORDS`: which, method, relative, draws address, chains, draws, parameters, answers address). None, or
    the error's text."""
    var address = Int(py=words)
    var n = Int(py=count)
    if n != 8:
        return PythonObject("RuntimeError: x_bayes_diag takes 8 request words, got " + String(n))
    var failure = String("")
    with GILReleased(Python()):
        try:
            var r = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
            var which = Int(r[0])
            var method = Int(r[1])
            var relative = r[2] != Int64(0)
            var addr = Int(r[3])
            var m = Int(r[4])
            var draws = Int(r[5])
            var k = Int(r[6])
            var dst = Int(r[7])
            diag_run_device(which, method, relative, addr, m, draws, k, dst)
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def x_bayes_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_bayes_vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_bayes.mojo (the per-binding build,
# written by tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_bayes() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_bayes")
        m.def_function[x_bayes_run_binding]("x_bayes_run")
        m.def_function[x_bayes_diag_binding]("x_bayes_diag")
        m.def_function[x_bayes_numeric_mode_binding]("x_bayes_numeric_mode")
        m.def_function[x_bayes_vendor_binding]("x_bayes_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_bayes: ", e))
