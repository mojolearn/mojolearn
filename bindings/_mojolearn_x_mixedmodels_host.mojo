# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The mixed-models family's host binding (lane nf-mixed, 2026-12-01): release family `mixedmodels`
(bindings/release_families.json, mixedmodels/REGISTRATION.md), expansion lane `mixedmodels`
(python/mojolearn/_surface_mixedmodels.py, written by the integrator from REGISTRATION.md).

`x_mixedmodels_call` is the family's one entry (bindings/mixedmodels_family_door.mojo): every public operation of
python/mojolearn/mixedmodels.py is one call of it. GEE, the linear mixed model and the generalized linear mixed
model run here on the host cores in float64 (the CPU column). GPU-gap round (lane cov-nf-b, 2026-12-01): the family
also has a device image, `_mojolearn_x_mixedmodels` (bindings/_mojolearn_x_mixedmodels.mojo); THE EXPORTED NAMES
ARE ITS NAMES too (`x_mixedmodels_vendor` answering "cpu", `x_mixedmodels_numeric_mode`, the table
`mixedmodels_native_api_v1` "mojolearn.mixedmodels.v1" over mixedmodels/host/native.mojo), so the GEE door runs
unchanged on a CPU-only install through `_backend._HOST_MODULES` and with `device="cpu"` beside a GPU set, as the
astro family's host image does.

THE READ-BACKS `_backend.load_host_module` checks: `x_mixedmodels_host_vendor` ("cpu"),
`x_mixedmodels_host_numeric_mode` (1, identical), `x_mixedmodels_host_column` ("cpu", the comptime assert's
witness) and `x_mixedmodels_host_sabotage`. No native exposed type is registered here. Module state: the host
table slot (`MIXEDMODELS_NATIVE_TABLE`, its own name, never written after creation).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.sys.compile import is_defined
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from mixedmodels.host.native import MIXEDMODELS_NATIVE_TABLE
from bindings.mixedmodels_family_door import x_mixedmodels_c

comptime X_MIXEDMODELS_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def x_mixedmodels_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "mixed-models host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_mixedmodels_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def x_mixedmodels_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "mixed-models host requires MOJOLEARN_COLUMN_CPU (bindings/build_x_mixedmodels_host.sh passes it)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def x_mixedmodels_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_MIXEDMODELS_HOST_SABOTAGE)


def x_mixedmodels_native_api_v1_binding() raises -> PythonObject:
    var table = MIXEDMODELS_NATIVE_TABLE.get_or_create_ptr()
    return neural_descriptor_capsule(table[].name, table[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_mixedmodels_host.mojo (the
# per-binding build; tools/merged_bindings.py entry, at build time writes it) and in the merged root tools/merged_bindings.py
# writes from bindings/merged_groups.json.
def build__mojolearn_x_mixedmodels_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_mixedmodels_host")
        module.def_py_c_function(x_mixedmodels_c, "x_mixedmodels_call")
        module.def_function[x_mixedmodels_host_numeric_mode_binding]("x_mixedmodels_host_numeric_mode")
        module.def_function[x_mixedmodels_host_vendor_binding]("x_mixedmodels_host_vendor")
        module.def_function[x_mixedmodels_host_column_binding]("x_mixedmodels_host_column")
        module.def_function[x_mixedmodels_host_sabotage_binding]("x_mixedmodels_host_sabotage")
        module.def_function[x_mixedmodels_host_numeric_mode_binding]("x_mixedmodels_numeric_mode")
        module.def_function[x_mixedmodels_host_vendor_binding]("x_mixedmodels_vendor")
        module.def_function[x_mixedmodels_native_api_v1_binding]("mixedmodels_native_api_v1")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_x_mixedmodels_host: ", error))
