# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding of the image expansion lane (lane image-resample, 2026-11-29): `mojolearn.image` on the host
column.

HOST ONLY: no DeviceContext, no kernel. THE EXPORTED NAMES ARE THE GPU BINDING'S (the door `x_image_call`,
bindings/x_image_door.mojo, the same file the GPU binding compiles; `image_native_api_v1`, the
same table "mojolearn.image.v1" over image/host/image_native.mojo; `x_image_vendor` answering "cpu",
`x_image_numeric_mode`), so the door runs unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_x_image": "_mojolearn_x_image_host"`) and with `device="cpu"` beside a GPU set. The read-back probes
`x_image_host_*` are the host loader's (`_backend.load_host_module`). Module state: the host table slot
(`IMAGE_NATIVE_TABLE`, its own name, never written after creation).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from image.host.image_native import IMAGE_NATIVE_TABLE
from image.host.resample_host import IMAGE_HOST_SABOTAGE
from bindings.x_image_door import x_image_c


def x_image_native_api_v1_binding() raises -> PythonObject:
    var table = IMAGE_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_image_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_image_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_image_host")
        m.def_py_c_function(x_image_c, "x_image_call")
        m.def_function[entry_host_numeric_mode]("x_image_host_numeric_mode")
        m.def_function[entry_host_vendor]("x_image_host_vendor")
        m.def_function[entry_host_column]("x_image_host_column")
        m.def_function[entry_flag[IMAGE_HOST_SABOTAGE]]("x_image_host_sabotage")
        m.def_function[entry_host_numeric_mode]("x_image_numeric_mode")
        m.def_function[entry_host_vendor]("x_image_vendor")
        m.def_function[x_image_native_api_v1_binding]("image_native_api_v1")
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_image_host: ", e))
