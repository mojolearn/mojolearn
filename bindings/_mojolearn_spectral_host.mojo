# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_spectral` family: SpectralClustering and
SpectralEmbedding on the host column (release family cluster).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. Moved out of
`bindings/_mojolearn_metrics_host.mojo` (lane binding-split-3, 2026-11-28),
where `spectral_native_api_v1` sat beside the metric functions and UMAP, so a
change to any of those families rebuilt and re-recorded all of them. The entry
and SpectralClustering's member publication are that file's, character for
character, over `spectral/spectral_native_host.mojo` (the host oracle
`spectral/host/spectral_oracle.mojo` the device arm is gated against, and
`spectral/host/spectral_predict_host.mojo`); `python/mojolearn/_spectral_impl.py`
runs unchanged.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES (`bindings/_mojolearn_spectral.mojo`;
`spectral_vendor` answering "cpu", `spectral_numeric_mode`), so the spectral
owners run unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_spectral": "_mojolearn_spectral_host"`). The read-back probes
`spectral_host_*` are the host loader's (`_backend.load_host_module`). The
sabotage probe answers for the arithmetic this binary carries (-D
MOJOLEARN_HOST_SABOTAGE=1: the spectral recluster seeded one draw off and
spectral predict's first non-trivial embedding column negated, the latter also
alone under -D MOJOLEARN_SPECTRAL_PREDICT_SABOTAGE=1).
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from spectral.host.spectral_oracle import (
    SPECTRAL_ORACLE_HOST_SABOTAGE,
)
from spectral.host.spectral_predict_host import (
    SPECTRAL_PREDICT_HOST_SABOTAGE,
)


def spectral_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def spectral_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def spectral_host_column_binding() raises -> PythonObject:
    """`column_name(TARGET_COLUMN)`, the comptime assert's witness: "cpu".
    THE COLUMN IS THE CPU COLUMN, OR THIS DOES NOT BUILD; the assert lives
    in a function body PyInit registers, so it is compiled in every build.
    `bindings/build_spectral_host.sh` passes -D MOJOLEARN_COLUMN_CPU."""
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "spectral host: this binding compiles the CPU column only; pass"
        " -D MOJOLEARN_COLUMN_CPU (bindings/build_spectral_host.sh does)"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def spectral_host_sabotage_binding() raises -> PythonObject:
    """Whether this binary was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the
    gate's negative control): the spectral recluster seeded one draw off and
    spectral predict's first non-trivial embedding column negated (also alone
    under -D MOJOLEARN_SPECTRAL_PREDICT_SABOTAGE=1); the metrics host binding's
    probe answered these with the metric and UMAP perturbations until lane
    binding-split-3."""
    return PythonObject(SPECTRAL_ORACLE_HOST_SABOTAGE or SPECTRAL_PREDICT_HOST_SABOTAGE)


def spectral_vendor_binding() raises -> PythonObject:
    """"cpu". On a CPU-only install `_backend.vendor()` is "cpu" and the
    read-back cross-check expects that string from every host binding."""
    return PythonObject(String("cpu"))


def spectral_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER as the `NUMERIC_*` code: always 1 here, a host
    binding is IDENTICAL only (the build script refuses any other)."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


from core.shared_slot import SharedSlot
from spectral.spectral_native_provider import SpectralProviderAPI
from spectral.spectral_member import spectral_member_publish
from spectral.spectral_native_host import SpectralHostKernels
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from checks.numerics import NUMERIC_IDENTICAL as _SPECTRAL_IDENTICAL

comptime _SPECTRAL_API_SLOT = "MojolearnSpectralHostIdenticalV1" if GLOBAL_NUMERIC_MODE == _SPECTRAL_IDENTICAL else "MojolearnSpectralHostFastV1"
comptime SPECTRAL_API = SharedSlot[SpectralProviderAPI[SpectralHostKernels], _SPECTRAL_API_SLOT]


def spectral_native_api_v1_binding() raises -> PythonObject:
    var api = SPECTRAL_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_spectral_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_spectral_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_spectral_host")
        module.def_function[spectral_native_api_v1_binding]("spectral_native_api_v1")
        module.def_function[spectral_host_numeric_mode_binding]("spectral_host_numeric_mode")
        module.def_function[spectral_host_vendor_binding]("spectral_host_vendor")
        module.def_function[spectral_host_column_binding]("spectral_host_column")
        module.def_function[spectral_host_sabotage_binding]("spectral_host_sabotage")
        module.def_function[spectral_vendor_binding]("spectral_vendor")
        module.def_function[spectral_numeric_mode_binding]("spectral_numeric_mode")
        var published_module = module.finalize()
        # SpectralClustering's member entry (spectral/spectral_member.mojo): its predict runs on this
        # image's spectral queries.
        spectral_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(SPECTRAL_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        return published_module
    except error:
        abort(String("failed to create _mojolearn_spectral_host: ", error))


