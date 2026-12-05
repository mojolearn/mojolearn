# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BAYESIAN SAMPLING FAMILY'S GPU BINDING (lane nf-mcmc, 2026-12-01; release family bayes).

`x_bayes_native_api_v1` (bayes/native_entry.mojo; lane typed-core-L8 wave 5, was the by-name `x_bayes_run` and
`x_bayes_diag` exports) is this image's typed table. Operation 0 is RUN of one sampling request on this image's
device: the Int64 words at an address that the family's door (bindings/bayes_mcmc_door.mojo, in the host binding
`_mojolearn_x_bayes_host`) wrote and keeps alive for the call (bayes/run.mojo), run by bayes/device.mojo. Operation 1
is RUN of one diagnostics request on the device (bayes/diag_device.mojo; lane cov-nf-c-gpu-bayesbe, 2026-12-01): 8
Int64 words. The doors call it with the GIL released; a refusal propagates as the native error in the family's
words. Typed Mojo only: no Python object is read here.

The doors stay in the host binding: python/mojolearn/_bayes_door.py connects this image once, at
import, into the family's context (`bayes_gpu_image`), and the door calls it for a run whose admitted device is the
GPU. Module state: the DeviceContext slot of bayes/device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bayes.native_entry import BAYES_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_bayes_run` and `x_bayes_diag` exports (made unnecessary: the doors call operations 0 and 1
# of this image's typed table `x_bayes_native_api_v1`, bayes/native_entry.mojo, the same bodies) deleted 2026-12-04 by
# lane typed-core-L8 wave 5; code recoverable at 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_bayes.mojo


def x_bayes_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (bayes/native_entry.mojo) as a descriptor capsule."""
    var api = BAYES_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_bayes.mojo (the per-binding build,
# written by tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_bayes() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_bayes")
        m.def_function[x_bayes_native_api_v1_binding]("x_bayes_native_api_v1")
        m.def_function[entry_numeric_mode]("x_bayes_numeric_mode")
        m.def_function[entry_vendor]("x_bayes_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_bayes: ", e))
