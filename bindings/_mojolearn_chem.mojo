# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CHEM FAMILY'S GPU BINDING (lane nf-chem, 2026-12-01; release family chem). Named _mojolearn_chem (the PUBLISH
pattern tools/python_free_dirs.sh admits).

`chem_native_api_v1` (operation 0, chem/native_entry.mojo; was `chem_run`) is RUN of one fingerprint, descriptor, Butina or MaxMin request on this image's device: the Int64 words at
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
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from chem.native_entry import CHEM_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


# TOMBSTONE: the by-name `chem_run` export (made unnecessary: the door calls operation 0 of this image's typed table
# `chem_native_api_v1`, chem/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code
# recoverable at 4e95d4772a.
# Restore: git show 4e95d4772a:bindings/_mojolearn_chem.mojo


def chem_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (chem/native_entry.mojo) as a descriptor capsule."""
    var api = CHEM_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_chem.mojo (generated) and in the
# merged roots tools/merged_bindings.py writes from bindings/merged_groups.json.
def build__mojolearn_chem() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_chem")
        m.def_function[chem_native_api_v1_binding]("chem_native_api_v1")
        m.def_function[entry_numeric_mode]("chem_numeric_mode")
        m.def_function[entry_vendor]("chem_vendor")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_chem: ", e))
