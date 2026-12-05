# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENTIAL-MODELS FAMILY'S GPU BINDING (lane nf-particle-hmm, 2026-12-01; release family seqmc).

`x_seqmc_native_api_v1` (operation 0, seqmc/native_entry.mojo; lane typed-core-L8 wave 5, was the by-name
`x_seqmc_run` export) is RUN of one hidden-Markov-model or particle-filter request on this image's device: the Int64
words at an address that the family's door (bindings/seqmc_hmm_door.mojo, bindings/seqmc_pf_door.mojo, in the host
binding `_mojolearn_x_seqmc_host`) wrote and keeps alive for the call (seqmc/words.mojo), run by seqmc/device.mojo.
The door calls it with the GIL released; a refusal propagates as the native error in the family's words. Typed Mojo
only: no Python object is read here.

The door stays in the host binding: python/mojolearn/_seqmc_door.py connects this image once, at import, into the
family's context (`seqmc_gpu_image`), and the door calls it for a request whose admitted device is the GPU.
Module state: the DeviceContext slot of seqmc/hmm_device.mojo.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from seqmc.native_entry import SEQMC_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `x_seqmc_run` export (made unnecessary: the door calls operation 0 of this image's typed
# table `x_seqmc_native_api_v1`, seqmc/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 5; code recoverable at c5e9cee502.
# Restore: git show c5e9cee502:bindings/_mojolearn_x_seqmc.mojo


def x_seqmc_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (seqmc/native_entry.mojo) as a descriptor capsule."""
    var api = SEQMC_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_seqmc.mojo (written by
# tools/merged_bindings.py entry, at build time) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_seqmc() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_seqmc")
        m.def_function[x_seqmc_native_api_v1_binding]("x_seqmc_native_api_v1")
        m.def_function[entry_numeric_mode]("x_seqmc_numeric_mode")
        m.def_function[entry_vendor]("x_seqmc_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_seqmc: ", e))
