# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for NonlinearMixedEffects (release family nlme; lane nlme-1).

HOST ONLY. No DeviceContext, no kernel launch. The same entry name as the GPU
binding (`nlme_native_call`, bindings/nlme_native_door.mojo, here over
nlme/route_host.mojo: one task per subject across the host's cores), and the
GPU binding's metadata names (`nlme_vendor` answering "cpu",
`nlme_numeric_mode`), so the estimator runs unchanged on a CPU-only install
through `_backend._HOST_MODULES` (`"_mojolearn_nlme": "_mojolearn_nlme_host"`).
The read-back probes `nlme_host_*` are the host loader's
(`_backend.load_host_module`).

The sabotage probe answers for this binary's arithmetic: under
-D MOJOLEARN_HOST_SABOTAGE=1 the host column scales every objective sum by
(1 + 2^-20) (nlme/host_backend.mojo NLME_HOST_SABOTAGE), the gate's negative
control: every fitted value of the CPU column moves. Each host unit binary
answers its own probe (they compile the same backend under the same define).

THE UNITS (lane nlme-light-1, nlme/unit_abi.mojo). This binary compiles the
door and the base unit (MK every method; MK3 FO / FOCE / FOCEI / SAEM,
predict, simulate: nlme/route_host.mojo `NlmeHostRoute`). The MK3 Laplace fit,
the MKX operations and the MKX Laplace fit run in
`_mojolearn_nlme_three_laplace_host`, `_mojolearn_nlme_ext_host` and
`_mojolearn_nlme_ext_laplace_host`, one native call each. It also publishes
the base unit's entry (nlme/unit_base_host.mojo) for the GPU binary's
`device='cpu'` route, so the GPU binary compiles no host body. Laplace is
deferred (lane laplace-defer-1, 2026-11-30; nlme/layout.mojo
NLME_LAPLACE_BUILT): without -D MOJOLEARN_NLME_LAPLACE the two Laplace units
are not built and this door refuses method='laplace' by name.

MODULE STATE: the base unit's one-entry table and its publisher word (named
SharedSlots, published once at module init, never replaced; nlme/unit_abi.mojo).
Nothing else (no cache or once-flag).
"""
from std.os import abort
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.nlme_native_door import nlme_door
from nlme.route_host import NlmeHostRoute
from nlme.unit_base_host import nlme_unit_base_host_publish
from nlme.host_backend import NLME_HOST_SABOTAGE


def nlme_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def nlme_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def nlme_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`: "cpu". THE COLUMN IS THE CPU COLUMN, OR
    THIS DOES NOT BUILD (bindings/build_nlme_host.sh passes
    -D MOJOLEARN_COLUMN_CPU through bindings/build_host_family.sh)."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "nlme host: this binding compiles the CPU column only; pass -D MOJOLEARN_COLUMN_CPU"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def nlme_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(NLME_HOST_SABOTAGE)


def nlme_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def nlme_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def nlme_host_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    return nlme_door[NlmeHostRoute, NlmeHostRoute, False](args_ptr)


def build__mojolearn_nlme_host() -> PythonObject:
    try:
        var module = PythonModuleBuilder("_mojolearn_nlme_host")
        module.def_function[nlme_host_numeric_mode_binding]("nlme_host_numeric_mode")
        module.def_function[nlme_host_vendor_binding]("nlme_host_vendor")
        module.def_function[nlme_host_column_binding]("nlme_host_column")
        module.def_function[nlme_host_sabotage_binding]("nlme_host_sabotage")
        module.def_function[nlme_vendor_binding]("nlme_vendor")
        module.def_function[nlme_numeric_mode_binding]("nlme_numeric_mode")
        module.def_py_c_function(nlme_host_c, "nlme_native_call")
        # the base unit's entry, for the GPU binary's device='cpu' route (lane nlme-light-1)
        nlme_unit_base_host_publish()
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_nlme_host: ", error))
