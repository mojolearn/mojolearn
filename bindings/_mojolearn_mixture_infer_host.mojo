# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""INFERENCE-ONLY CPU binding for the `_mojolearn_mixture` family: a saved
GaussianMixture's score_samples, predict_proba, predict, score, bic, aic and
sample
on a CPU-only install (the neighbors and density inference lane,
2026-09-15).

This is the mixture binary a wheel ships. It registers the typed transport
`mixture_native_api_v1` the mixture door scores through
(mixture/host/gmm_native_infer_host.mojo, the reference binding's scoring
body; sample is its MIXTURE_NATIVE_SAMPLE operation, the Python `gmm_sample` entry is deleted), and no
fit: `gmmh_fit`, the EM loop, the k-means and random starts are not
imported, so they are not compiled into this file. `mojolearn.host_model`
loads a saved GaussianMixture into a host class that binds this file
(`python/mojolearn/_classical_host.py`); there is no `gmm_fit` to reach,
beside the public CPU fit guard. It publishes the GaussianMixture member
entry (mixture/mixture_member.mojo) over its table, so the public door's
held member state scores a saved model here too (lane typed-core-L4 wave
4h); the member's fit reaches this table's refusing fit.

The sabotage arm (`mixture_infer_host_sabotage`) is the reference binding's:
`gemm/host/gemm_oracle.mojo::GEMM_ORACLE_HOST_SABOTAGE`
(`-D MOJOLEARN_HOST_SABOTAGE=1`), every GEMM leaf walked descending, which
the scoring E step reaches through the whitened distance.
"""
from core.experiment_guards_cluster import CLUSTER_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag

from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule
from mixture.host.gmm_native_infer_host import GMM_NATIVE_INFER_HOST_API
from mixture.mixture_member import mixture_member_publish
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from gemm.host.identical_gemm import GEMM_ORACLE_HOST_SABOTAGE


def mixture_native_api_v1_binding() raises -> PythonObject:
    """The typed GaussianMixture transport (core/mixture_native_api.mojo)
    the mixture door (bindings/mixture_public_native_pack.mojo) scores a saved model
    through; its fit refuses (this binding compiles none)."""
    var api = GMM_NATIVE_INFER_HOST_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_mixture_infer_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_mixture_infer_host() -> PythonObject:
    comptime assert CLUSTER_GUARDS_OK, "invalid integrated experiment configuration (cluster guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_mixture_infer_host")
        module.def_function[entry_numeric_mode]("mixture_infer_host_numeric_mode")
        module.def_function[entry_host_vendor]("mixture_infer_host_vendor")
        module.def_function[entry_host_column]("mixture_infer_host_column")
        module.def_function[entry_flag[GEMM_ORACLE_HOST_SABOTAGE]]("mixture_infer_host_sabotage")
        module.def_function[entry_host_vendor]("mixture_vendor")
        module.def_function[entry_numeric_mode]("mixture_numeric_mode")
        # TOMBSTONE: the GaussianMixture Python scoring entries gmm_score_samples, gmm_predict_proba, gmm_predict and gmm_score_bic_aic (dead: the mixture door scores through mixture_native_api_v1, registered below) deleted 2026-11-11 by 04229c83d5; code recoverable at 04229c83d5^.
        # Restore: git apply experiments/removed/dead_entries_gmm_python.patch
        # TOMBSTONE: the Python `gmm_sample` entry (bindings/mixture_host_scoring_pack.mojo) deleted by lane
        # typed-core-L4 wave 5b: a saved model samples through the typed transport's MIXTURE_NATIVE_SAMPLE (the same
        # body, mixture/host/gmm_native_host_score.mojo), run by the mixture member published below. Recoverable at
        # the parent of the commit that removed it.
        module.def_function[mixture_native_api_v1_binding]("mixture_native_api_v1")
        var published_module = module.finalize()
        # NO member publication here (first test run, 2026-12-05): the CPU member entry for (mode, vendor 0) is
        # published by the fitting host image `_mojolearn_mixture_host`; a second publication from this
        # inference-only image is a different publisher for the same table and ABORTED the process whenever both
        # images loaded ("native entry table: conflicting publication: MojolearnMemberMixtureIdenticalCPUV2"). The
        # other inference-only images (gp, hdbscan, embedding) publish nothing either; mixture/mixture_member.mojo's
        # header says the same.
        return image_identity_register(published_module, image_identity_host("mixture"))
    except e:
        abort(String("failed to create _mojolearn_mixture_infer_host: ", e))


from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host
