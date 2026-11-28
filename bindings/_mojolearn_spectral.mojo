# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for SpectralClustering and SpectralEmbedding (release
family cluster).

These entries left `bindings/_mojolearn_metrics.mojo` for this binding (lane
binding-split-3, 2026-11-28): that binding held them beside the metric
kernels, so a change to either release family rebuilt and re-recorded both.
`spectral_native_api_v1` and `spectral_predict_count` are the metrics
binding's, character for character, under the same Python-visible names; the
read-back probes are this binding's own (`spectral_vendor`,
`spectral_numeric_mode`). SpectralClustering's member entry
(spectral/spectral_member.mojo) is published here at init over this image's
spectral table, as the metrics binding published it.

THE RESIDENT STORE. The image's resident store (metrics/metrics_store.mojo) is
shared with UMAP (`bindings/_mojolearn_umap.mojo`): its store, its transport
entry table (`METRICS_STORE_API`) and the process DeviceContext they launch on
(`MojolearnMetricsContext*V3`) are named SharedSlots, one per process
whichever binary creates them. Both bindings publish the store under the same
(mode, vendor) key with the entry the shared table holds (`api[].entries[0]`,
not this binary's own copy of `metrics_store_v1`), so the second binding to
load publishes exactly the first one's pointers and the publication is the
idempotent repeat `core/entry_table.mojo` accepts; one scope keeps X once for
both members, as it did when one binding held them.

Compiled with the metrics binding's flags (a `darwin_metal1` member, as that
binding is). `spectral/` has run on ONE Apple M4 and NOWHERE ELSE; its
contract says so in section 10 ("no cross-vendor result of any kind"), and
neither that sentence nor this one may be softened without a leg to point at.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.neighbors_entry_table import neighbors_vendor_word
from spectral.impl.spectral_predict_resident import spectral_resident_count


def spectral_predict_count_binding() raises -> PythonObject:
    """The number of live resident spectral handles (tests only)."""
    return PythonObject(spectral_resident_count())


from core.shared_slot import SharedSlot
from spectral.spectral_native_provider import SpectralProviderAPI
from spectral.spectral_member import spectral_member_publish
from spectral.spectral_native_device import SpectralDeviceKernels
from metrics.metrics_store import METRICS_STORE_API
from core.metrics_store_ref import metrics_store_publish
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from checks.numerics import NUMERIC_IDENTICAL as _SPECTRAL_IDENTICAL

comptime _SPECTRAL_API_SLOT = "MojolearnSpectralDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == _SPECTRAL_IDENTICAL else "MojolearnSpectralDeviceFastV1"
comptime SPECTRAL_API = SharedSlot[SpectralProviderAPI[SpectralDeviceKernels], _SPECTRAL_API_SLOT]


def spectral_native_api_v1_binding() raises -> PythonObject:
    var api = SPECTRAL_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def spectral_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL; the same read-back as `metrics_numeric_mode`."""
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def spectral_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none' (`checks/vendor.mojo`), as `metrics_vendor` answers for
    the metrics binding. `python/mojolearn/_backend.py` refuses at import
    when this disagrees with the vendor directory the set was loaded from;
    the spectral doors read it for the image's vendor word."""
    return PythonObject(String(COMPILED_VENDOR))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_spectral.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_spectral() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_spectral")
        m.def_function[spectral_native_api_v1_binding]("spectral_native_api_v1")
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[spectral_vendor_binding]("spectral_vendor")
        m.def_function[spectral_numeric_mode_binding]("spectral_numeric_mode")
        m.def_function[spectral_predict_count_binding]("spectral_predict_count")
        var published_module = m.finalize()
        # SpectralClustering's member entry (spectral/spectral_member.mojo): its predict runs on this
        # image's spectral queries. A build with no GPU vendor ("none") publishes nothing.
        spectral_member_publish(Int(GLOBAL_NUMERIC_MODE), neighbors_vendor_word(COMPILED_VENDOR),
                                Int(SPECTRAL_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        # The image's resident store (metrics/metrics_store.mojo, lane vdf-scope-cluster4), published where the
        # SpectralClustering and UMAP members resolve it by their route's (mode, vendor)
        # (core/metrics_store_ref.mojo). A build with no GPU vendor publishes nothing. The entry is the
        # shared table's (lane binding-split-3, module docstring): the UMAP binding publishes the same one.
        var store_api = METRICS_STORE_API.get_or_create_ptr()
        metrics_store_publish(Int(GLOBAL_NUMERIC_MODE), neighbors_vendor_word(COMPILED_VENDOR),
                              Int(store_api[].entries.unsafe_ptr()), store_api[].entries[0])
        return published_module
    except e:
        abort(String("failed to create _mojolearn_spectral: ", e))


