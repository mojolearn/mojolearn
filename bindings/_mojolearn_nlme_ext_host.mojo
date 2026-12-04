# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The KX unit of NonlinearMixedEffects on the CPU (release family nlme; lane nlme-light-1, nlme/unit_abi.mojo):
the extended width MKX (ALAG1 / F1, error='combined1') FO / FOCE / FOCEI and SAEM fits, predict and simulate, its own
compile unit.

HOST ONLY. No DeviceContext, no kernel launch. No Python entry computes anything: the module init publishes the
unit's one native entry (nlme/unit_kx_host.mojo, vendor word 0), which `_mojolearn_nlme_host` (nlme/route_host.mojo)
and the GPU binary's `device='cpu'` route (nlme/route_cpu.mojo) call once per such call with the GIL released. The
read-back probes `nlme_ext_host_*` are the host loader's (`_backend.load_host_module`); the GPU binding's metadata
names (`nlme_ext_vendor` answering "cpu", `nlme_ext_numeric_mode`) serve the CPU-only route
(`_backend._HOST_MODULES`). The sabotage probe answers for this binary's arithmetic (nlme/host_backend.mojo
NLME_HOST_SABOTAGE, the same backend and define as `_mojolearn_nlme_host`).

MODULE STATE: the unit's one-entry table and its publisher word (named SharedSlots, published once at module init,
never replaced). Nothing else.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from nlme.unit_kx_host import nlme_unit_kx_host_publish
from nlme.host_backend import NLME_HOST_SABOTAGE


def build__mojolearn_nlme_ext_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_nlme_ext_host")
        module.def_function[entry_numeric_mode]("nlme_ext_host_numeric_mode")
        module.def_function[entry_host_vendor]("nlme_ext_host_vendor")
        module.def_function[entry_host_column]("nlme_ext_host_column")
        module.def_function[entry_flag[NLME_HOST_SABOTAGE]]("nlme_ext_host_sabotage")
        module.def_function[entry_host_vendor]("nlme_ext_vendor")
        module.def_function[entry_numeric_mode]("nlme_ext_numeric_mode")
        nlme_unit_kx_host_publish()
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_nlme_ext_host: ", error))
