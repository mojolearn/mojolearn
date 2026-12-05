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
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag

from checks.numerics import GLOBAL_NUMERIC_MODE
from spectral.host.spectral_oracle import (
    SPECTRAL_ORACLE_HOST_SABOTAGE,
)
from spectral.host.spectral_predict_host import (
    SPECTRAL_PREDICT_HOST_SABOTAGE,
)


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


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_spectral_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_spectral_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_spectral_host")
        module.def_function[spectral_native_api_v1_binding]("spectral_native_api_v1")
        module.def_function[entry_numeric_mode]("spectral_host_numeric_mode")
        module.def_function[entry_host_vendor]("spectral_host_vendor")
        module.def_function[entry_host_column]("spectral_host_column")
        module.def_function[entry_flag[SPECTRAL_ORACLE_HOST_SABOTAGE or SPECTRAL_PREDICT_HOST_SABOTAGE]]("spectral_host_sabotage")
        module.def_function[entry_host_vendor]("spectral_vendor")
        module.def_function[entry_numeric_mode]("spectral_numeric_mode")
        var published_module = module.finalize()
        # SpectralClustering's member entry (spectral/spectral_member.mojo): its predict runs on this
        # image's spectral queries.
        spectral_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(SPECTRAL_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        return image_identity_register(published_module, image_identity_host("spectral"))
    except error:
        abort(String("failed to create _mojolearn_spectral_host: ", error))


from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host


