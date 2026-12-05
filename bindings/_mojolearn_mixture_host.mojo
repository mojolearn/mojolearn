# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_mixture` family: GaussianMixture (CPU
training for the workstream D estimators, 2026-09-15).

HOST ONLY. No DeviceContext, no kernel launch. The fit and the four scoring
entries are `mixture/host/gmm_host_oracle.mojo`, the device path of
`mixture/estimator.mojo` restated on the host over the gemm profile's
normative answer, the Cholesky host profile and the k-means host oracle. So
every model array, `n_iter_`, `converged_` and `lower_bound_` are meant to
be the GPU columns' bytes.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES, with the GPU binding's
address and params contract word for word (`bindings/_mojolearn_mixture.mojo`,
mirrored in `python/mojolearn/mixture.py`), so `GaussianMixture` runs
unchanged on a CPU-only install through `_backend._HOST_MODULES`
(`"_mojolearn_mixture": "_mojolearn_mixture_host"`): the typed transport
`mixture_native_api_v1` (fit, the four scores and sample: MIXTURE_NATIVE_SAMPLE;
the Python `gmm_sample` entry is deleted), `mixture_vendor` answering "cpu" and
`mixture_numeric_mode`. ABSENT, and so refused BY NAME through
`_HostBinding`: `gmm_parallel_available`, the multi-GPU driver's probe.

The sabotage arm (`mixture_host_sabotage`) is
`gemm/host/gemm_oracle.mojo::GEMM_ORACLE_HOST_SABOTAGE`
(`-D MOJOLEARN_HOST_SABOTAGE=1`): every GEMM leaf walks descending.
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from mixture.host.gmm_native_host import GMM_NATIVE_HOST_API
from mixture.mixture_member import mixture_member_publish

from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from gemm.host.identical_gemm import GEMM_ORACLE_HOST_SABOTAGE


def mixture_native_api_v1_binding() raises -> PythonObject:
    """The typed GaussianMixture transport (core/mixture_native_api.mojo)
    the mixture door (bindings/mixture_public_native_pack.mojo) calls for the fit and
    every score, and the mixture member for sample (MIXTURE_NATIVE_SAMPLE; the
    Python `gmm_sample` entry and its door are deleted)."""
    var api = GMM_NATIVE_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_mixture_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_mixture_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_mixture_host")
        module.def_function[entry_numeric_mode]("mixture_host_numeric_mode")
        module.def_function[entry_host_vendor]("mixture_host_vendor")
        module.def_function[entry_host_column]("mixture_host_column")
        module.def_function[entry_flag[GEMM_ORACLE_HOST_SABOTAGE]]("mixture_host_sabotage")
        module.def_function[entry_host_vendor]("mixture_vendor")
        module.def_function[entry_numeric_mode]("mixture_numeric_mode")
        # TOMBSTONE: the GaussianMixture Python entries gmm_fit, gmm_score_samples, gmm_predict_proba, gmm_predict and gmm_score_bic_aic (dead: the mixture door calls mixture_native_api_v1) deleted 2026-11-11 by 04229c83d5; code recoverable at 04229c83d5^.
        # Restore: git apply experiments/removed/dead_entries_gmm_python.patch
        # TOMBSTONE: the Python `gmm_sample` entry (bindings/mixture_host_scoring_pack.mojo) deleted by lane
        # typed-core-L4 wave 5b: sample is the typed transport's MIXTURE_NATIVE_SAMPLE (the same body), run by the
        # mixture member. Recoverable at the parent of the commit that removed it.
        module.def_function[mixture_native_api_v1_binding]("mixture_native_api_v1")
        var published_module = module.finalize()
        # The GaussianMixture member entry (mixture/mixture_member.mojo) beside its host kernel table.
        mixture_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(GMM_NATIVE_HOST_API.get_or_create_ptr()[].entries.unsafe_ptr()))
        return image_identity_register(published_module, image_identity_host("mixture"))
    except e:
        abort(String("failed to create _mojolearn_mixture_host: ", e))


from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host
