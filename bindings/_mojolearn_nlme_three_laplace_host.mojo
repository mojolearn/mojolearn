# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The K3L unit of NonlinearMixedEffects on the CPU (release family nlme; lane nlme-light-1, nlme/unit_abi.mojo):
the three-compartment (width MK3) Laplace fit, its own compile unit.

HOST ONLY. No DeviceContext, no kernel launch. No Python entry computes anything: the module init publishes the
unit's one native entry (nlme/unit_k3l_host.mojo, vendor word 0), which `_mojolearn_nlme_host` (nlme/route_host.mojo)
and the GPU binary's `device='cpu'` route (nlme/route_cpu.mojo) call once per such fit with the GIL released. The
read-back probes `nlme_three_laplace_host_*` are the host loader's (`_backend.load_host_module`); the GPU binding's
metadata names (`nlme_three_laplace_vendor` answering "cpu", `nlme_three_laplace_numeric_mode`) serve the CPU-only
route (`_backend._HOST_MODULES`). The sabotage probe answers for this binary's arithmetic
(nlme/host_backend.mojo NLME_HOST_SABOTAGE, the same backend and define as `_mojolearn_nlme_host`).

MODULE STATE: the unit's one-entry table and its publisher word (named SharedSlots, published once at module init,
never replaced). Nothing else.
"""
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from nlme.unit_k3l_host import nlme_unit_k3l_host_publish
from nlme.host_backend import NLME_HOST_SABOTAGE


def nlme_three_laplace_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def nlme_three_laplace_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def nlme_three_laplace_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`: "cpu". THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD
    (bindings/build_nlme_three_laplace_host.sh passes -D MOJOLEARN_COLUMN_CPU through bindings/build_host_family.sh)."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "nlme three_laplace host: this binding compiles the CPU column only; pass -D MOJOLEARN_COLUMN_CPU"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def nlme_three_laplace_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(NLME_HOST_SABOTAGE)


def nlme_three_laplace_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


def nlme_three_laplace_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def build__mojolearn_nlme_three_laplace_host() -> PythonObject:
    try:
        var module = PythonModuleBuilder("_mojolearn_nlme_three_laplace_host")
        module.def_function[nlme_three_laplace_host_numeric_mode_binding]("nlme_three_laplace_host_numeric_mode")
        module.def_function[nlme_three_laplace_host_vendor_binding]("nlme_three_laplace_host_vendor")
        module.def_function[nlme_three_laplace_host_column_binding]("nlme_three_laplace_host_column")
        module.def_function[nlme_three_laplace_host_sabotage_binding]("nlme_three_laplace_host_sabotage")
        module.def_function[nlme_three_laplace_vendor_binding]("nlme_three_laplace_vendor")
        module.def_function[nlme_three_laplace_numeric_mode_binding]("nlme_three_laplace_numeric_mode")
        nlme_unit_k3l_host_publish()
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_nlme_three_laplace_host: ", error))
