# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the Gaussian mixture lane (workstream D, 2026-09-14).

A separate extension module, for `bindings/_mojolearn_gp.mojo`'s reason.
`mixture/estimator.mojo` is reached and nothing is re-decided: the
covariance_type and init_params STRINGS cross as strings and are decoded
by `covariance_type_from_name` / `init_params_from_name` on the Mojo side,
so every by-name refusal there ('tied', 'diag', 'spherical', 'k-means++',
'random_from_data') fires from Python with its own sentence. Every
parameter refusal (`gmm_validate_params`, DEVIATION 1738), every data
refusal (`gmm_validate_data`) and the collapsed-component raise
(DEVIATION 1723) live one layer down.

THE ABI IS THE GP'S: two length-checked lists per entry point, orders
written out here and mirrored in `python/mojolearn/mixture.py`.

THE MODEL CROSSES AS ITS ARRAYS. `GaussianMixtureModel` is a
`fieldwise_init` struct of host lists and scalars; fit writes every field
into caller-sized buffers and the sample entry rebuilds the struct from
the same buffers (fit and scoring cross through the typed transport,
`mixture_native_api_v1`). `n_iter`, `converged` and `lower_bound` cross too, because
the estimator's header says a model that does not carry them cannot be
compared with another model.

THE GIL is released around every device call, and nothing inside a
`GILReleased` block touches a `PythonObject`.
"""

from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_log_binding, device_plan_native_api_v1_binding
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from mixture.gmm_native_device import GMM_NATIVE_DEVICE_API
from mixture.mixture_store import MIXTURE_STORE_API

from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.device_route import device_vendor_code
from mixture.mixture_member import mixture_member_publish


# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch


# TOMBSTONE: `_rebuild_model` and the Python `gmm_sample` entry (`gmm_sample_binding`, its registration below)
# deleted by lane typed-core-L4 wave 5b: GaussianMixture.sample runs the typed transport's MIXTURE_NATIVE_SAMPLE
# (mixture/gmm_native_device.mojo `GmmNativeDeviceBackend.sample`: the same `rebuild_model_run` model and
# `_gmm_sample_run`) through the mixture member; nothing calls the Python entry (whole-repo rg). Recoverable at
# the parent of the commit that removed them.


def mixture_native_api_v1_binding() raises -> PythonObject:
    """The typed GaussianMixture transport (core/mixture_native_api.mojo)
    the mixture door (bindings/mixture_public_native_pack.mojo) and the
    mixture member call for fit, fit_predict, every score and sample."""
    var api = GMM_NATIVE_DEVICE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def mixture_store_v1_binding() raises -> PythonObject:
    """The image's resident store as a scope transport entry (mixture/mixture_store.mojo, lane
    vdf-scope-cluster2b): the member boundary (providers/python/member_mixture_boundary_door.mojo)
    connects it once and hands it to the member in `route.second`."""
    var api = MIXTURE_STORE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_mixture.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_mixture() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_mixture")
        # TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
        m.def_function[device_plan_native_api_v1_binding]("device_plan_native_api_v1")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[entry_vendor]("mixture_vendor")
        m.def_function[entry_numeric_mode]("mixture_numeric_mode")
        # TOMBSTONE: the GaussianMixture Python entries gmm_fit, gmm_fit_predict, gmm_score_samples, gmm_predict_proba, gmm_predict and gmm_score_bic_aic (dead: the mixture door calls mixture_native_api_v1 and no Python, tool or verify code calls them) deleted 2026-11-11 by 04229c83d5; code recoverable at 04229c83d5^.
        # Restore: git apply experiments/removed/dead_entries_gmm_python.patch
        m.def_function[mixture_native_api_v1_binding]("mixture_native_api_v1")
        m.def_function[mixture_store_v1_binding]("mixture_store_v1")
        var published_module = m.finalize()
        # The GaussianMixture member entry (mixture/mixture_member.mojo) beside its kernel table.
        mixture_member_publish(Int(GLOBAL_NUMERIC_MODE), device_vendor_code(String(COMPILED_VENDOR)), Int(GMM_NATIVE_DEVICE_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        return image_identity_register(published_module, image_identity_gpu("mixture"))
    except e:
        abort(String("failed to create _mojolearn_mixture: ", e))


from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_gpu
