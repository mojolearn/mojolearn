# SPDX-License-Identifier: Apache-2.0
# The compiled owner of the fits of DBSCAN (python/mojolearn/density.py), AgglomerativeClustering (_hierarchy_impl.py), SpectralClustering and SpectralEmbedding / spectral_embedding (_spectral_impl.py): one native call per public method,
# reached from bindings/family_native.mojo for every `family_cfb_*` operation.
from std.python import Python, PythonObject
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.dbscan_public_native_pack import cfb_dbscan_operation
from bindings.cfb_agglo_door import cfb_agglo_operation, cfb_agglo_vendor_used, cfb_agglo_numeric_mode_used
from bindings.cfb_spectral_door import (
    cfb_spectral_operation, cfb_spectral_vendor_used, cfb_diffmap_operation, cfb_dpt_operation,
    cfb_spectral_numeric_mode_used,
)
from bindings.operation_names_cfb import (
    CFB_OPN_FAMILY_XC_DBSCAN_PREDICT, CFB_OPN_FAMILY_CFB_AGGLO_SETSTATE, CFB_OPN_FAMILY_CFB_COO_TRIPLES,
    CFB_OPN_FAMILY_CFB_AGGLO_VENDOR_USED, CFB_OPN_FAMILY_CFB_SPECTRAL_VENDOR_USED, CFB_OPN_FAMILY_CFB_DM_FIT,
    CFB_OPN_FAMILY_CFB_DM_FIT_TRANSFORM, CFB_OPN_FAMILY_CFB_DM_PSEUDOTIME,
    CFB_OPN_FAMILY_CFB_AGGLO_NUMERIC_MODE_USED, CFB_OPN_FAMILY_CFB_SPECTRAL_NUMERIC_MODE_USED)


def cluster_fit_b_unknown_operation(operation: String) raises:
    """A `family_cfb_*` name the operation table does not hold (the shells
    pass table names only): the text the name chain raised, chosen by the
    same prefixes (each sub-owner's last line named the operation)."""
    if operation.startswith("family_cfb_dbscan_"):
        raise Error("RuntimeError: unknown DBSCAN operation " + operation)
    if operation.startswith("family_cfb_agglo_"):
        raise Error("RuntimeError: unknown AgglomerativeClustering operation " + operation)
    if operation.startswith("family_cfb_sc_") or operation.startswith("family_cfb_se_"):
        raise Error("RuntimeError: unknown spectral operation " + operation)
    raise Error("RuntimeError: unknown family operation " + operation)


def cluster_fit_b_operation(model: PythonObject, operation: Int, args: PythonObject,
         context: PythonObject) raises -> PythonObject:
    """`operation` is the leaf code of bindings/operation_names_cfb.mojo,
    numbered by sub-owner (lane bw2-cluster): one range test picks the owner
    (it was three prefix tests and three name compares per call). The x_cluster
    DBSCAN predict reaches here as CFB_OPN_FAMILY_XC_DBSCAN_PREDICT."""
    classical_connect_numpy(context)
    if operation == CFB_OPN_FAMILY_CFB_AGGLO_VENDOR_USED:
        return cfb_agglo_vendor_used(model, context)
    if operation == CFB_OPN_FAMILY_CFB_SPECTRAL_VENDOR_USED:
        return cfb_spectral_vendor_used(model, context)
    if operation <= CFB_OPN_FAMILY_XC_DBSCAN_PREDICT:
        return cfb_dbscan_operation(model, operation, args, context)
    if operation <= CFB_OPN_FAMILY_CFB_AGGLO_SETSTATE:
        return cfb_agglo_operation(model, operation, args, context)
    if operation <= CFB_OPN_FAMILY_CFB_COO_TRIPLES:
        return cfb_spectral_operation(model, operation, args, context)
    # DiffusionMap (lane perf-fix-12a, perf-audit-11 A4: after the ranges, so DBSCAN, agglomerative and spectral
    # pay no compare for it). Safe to move past them: CFB_OPN_FAMILY_CFB_DM_FIT = 21 and
    # CFB_OPN_FAMILY_CFB_DM_FIT_TRANSFORM = 22 are above CFB_OPN_FAMILY_XC_DBSCAN_PREDICT = 3,
    # CFB_OPN_FAMILY_CFB_AGGLO_SETSTATE = 8 and CFB_OPN_FAMILY_CFB_COO_TRIPLES = 18 (bindings/operation_names_cfb.mojo),
    # so no range above takes them.
    if operation == CFB_OPN_FAMILY_CFB_DM_FIT or operation == CFB_OPN_FAMILY_CFB_DM_FIT_TRANSFORM:
        return cfb_diffmap_operation(model, operation, args, context)
    # lane sc-dpt-1: last, after every existing test (its code is above every range)
    if operation == CFB_OPN_FAMILY_CFB_DM_PSEUDOTIME:
        return cfb_dpt_operation(args, context)
    # lane mode-readback-2: the two tier read-backs, after every existing test (codes 24, 25: above every range)
    if operation == CFB_OPN_FAMILY_CFB_AGGLO_NUMERIC_MODE_USED:
        return cfb_agglo_numeric_mode_used(model, context)
    if operation == CFB_OPN_FAMILY_CFB_SPECTRAL_NUMERIC_MODE_USED:
        return cfb_spectral_numeric_mode_used(model, context)
    raise Error("RuntimeError: unknown family operation code " + String(operation))
