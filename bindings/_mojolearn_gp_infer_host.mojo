# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""INFERENCE-ONLY CPU binding for the `_mojolearn_gp` family: a saved
GaussianProcessRegressor's predictive mean and std and a saved
GaussianProcessClassifier's latent mean, variance and class probability on a
CPU-only install (the
neighbors and density inference lane, 2026-09-15).

This is the gp binary a wheel ships. It registers
`bindings/gp_host_predict.mojo`'s `gpr_predict` and `gpc_predict`, the
functions the reference binding `bindings/_mojolearn_gp_host.mojo` registers,
and no fit: `gpr_host_fit`, `gpc_host_fit` (the Laplace Newton loop), the log
marginal likelihood and the Cholesky door are not imported, so they are not
compiled into this file. The classifier's label decoding is host Python. normalize_y's scale-back is host Python in
`GaussianProcessRegressor.predict`, shared with the GPU class. `mojolearn.host_model`
loads a saved model into a host class that binds this file
(`python/mojolearn/_classical_host.py`).

The sabotage arm (`gp_infer_host_sabotage`) is the reference binding's:
`gaussian_process/host/gpr_oracle.mojo::GPR_ORACLE_HOST_SABOTAGE`
(`-D MOJOLEARN_HOST_SABOTAGE=1`).
"""
from gaussian_process.gp_native_provider import GPProviderAPI
from core.gp_entry_table import GPEntryKey, GP_COLUMN_HOST_INFER, gp_table_publish
from bindings.py_balanced import py_setattr
from gaussian_process.gp_native_host_infer import GPHostInferenceKernels
from core.shared_slot import SharedSlot
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from core.experiment_guards_kernel import KERNEL_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_host

from bindings.gp_host_predict_pack import gpc_ovr_combine_binding, gpc_predict_binding, gpr_predict_binding
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from gaussian_process.host.gpr_oracle import GPR_ORACLE_HOST_SABOTAGE


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_gp_infer_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).

comptime GP_HOST_INFER_NATIVE_API = SharedSlot[GPProviderAPI[GPHostInferenceKernels], "MojolearnGPHostInferenceKernelsV1"]


# The capsule factory stays only for the Python import prerequisite that
# names it (python/mojolearn/host_surface.py); no native caller connects
# through it (the GP owners read the table below, core/gp_entry_table.mojo).
def gp_native_api_v1_binding() raises -> PythonObject:
    var api = GP_HOST_INFER_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def _publish_gp_table(module: PythonObject) raises:
    # The _mojolearn_gp_infer_host column of the GP table (core/gp_entry_table.mojo), CPU
    # vendor word 0; the key is recorded as the module attribute
    # `gp_native_key` for the GP owners (bindings/gp_native_boundary_door.mojo).
    var key = GPEntryKey(Int(GLOBAL_NUMERIC_MODE), 0, GP_COLUMN_HOST_INFER)
    var api = GP_HOST_INFER_NATIVE_API.get_or_create_ptr()
    gp_table_publish(key, Int(api[].entries.unsafe_ptr()), api[].entries[0])
    py_setattr(module, "gp_native_key", Python.tuple(PythonObject(key.mode), PythonObject(key.vendor),
                                                     PythonObject(key.column)))

def build__mojolearn_gp_infer_host() -> PythonObject:
    comptime assert KERNEL_GUARDS_OK, "invalid integrated experiment configuration (kernel guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_gp_infer_host")
        module.def_function[gp_native_api_v1_binding]("gp_native_api_v1")
        module.def_function[entry_numeric_mode]("gp_infer_host_numeric_mode")
        module.def_function[entry_host_vendor]("gp_infer_host_vendor")
        module.def_function[entry_host_column]("gp_infer_host_column")
        module.def_function[entry_flag[GPR_ORACLE_HOST_SABOTAGE]]("gp_infer_host_sabotage")
        module.def_function[entry_host_vendor]("gp_vendor")
        module.def_function[entry_numeric_mode]("gp_numeric_mode")
        module.def_function[gpr_predict_binding]("gpr_predict")
        module.def_function[gpc_predict_binding]("gpc_predict")
        var published = module.finalize()
        _publish_gp_table(published)
        return image_identity_register(published, image_identity_host("gp_infer_host,gp"))
    except e:
        abort(String("failed to create _mojolearn_gp_infer_host: ", e))
