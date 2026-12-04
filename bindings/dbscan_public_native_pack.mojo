# SPDX-License-Identifier: Apache-2.0
# DBSCAN `fit`, `fit_predict` and `predict`, one native call each
# (python/mojolearn/density.py): the dispatch to the public adapter over the
# density member (providers/python/member_density_boundary_door.mojo
# `dbscan_public_fit` / `dbscan_public_predict`, the view hold). The image is
# the estimator's binding route, handed over by the density lifecycle.
# TOMBSTONE: `_dbscan_fit` and `_dbscan_predict` (the door's own UNPACK -> RUN
# -> PACK and its per-model resident core rows) deleted by lane typed-core-L4
# wave 4c; the member state runs the same requests and owns the resident rows.
# Restore: code recoverable at 1d40b36423 (git show 1d40b36423:bindings/dbscan_public_native_pack.mojo).
from std.python import PythonObject
from bindings.py_balanced import py_fields, py_item
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.operation_names_cfb import (
    CFB_OPN_FAMILY_CFB_DBSCAN_FIT, CFB_OPN_FAMILY_CFB_DBSCAN_FIT_PREDICT, CFB_OPN_FAMILY_CFB_DBSCAN_PREDICT,
    CFB_OPN_FAMILY_XC_DBSCAN_PREDICT)
from bindings.cluster_keys_unpack import cluster_keys
from providers.python.member_density_boundary_door import dbscan_public_fit, dbscan_public_predict


def cfb_dbscan_operation(model: PythonObject, operation: Int, args: PythonObject,
                         context: PythonObject) raises -> PythonObject:
    """args: (binding, X[, sample_weight[, admitted]]), unpacked here once.
    `operation` is the leaf code of bindings/operation_names_cfb.mojo
    (DBSCAN block; lane bw2-cluster: it was the name, four String compares)."""
    lifecycle_admit_fields(py_fields(model))
    if operation == CFB_OPN_FAMILY_CFB_DBSCAN_FIT:
        dbscan_public_fit(model, args, context)
        return model
    if operation == CFB_OPN_FAMILY_CFB_DBSCAN_FIT_PREDICT:
        var nk = cluster_keys()
        dbscan_public_fit(model, args, context)
        return py_item(py_fields(model), nk[].k_labels_)
    if operation == CFB_OPN_FAMILY_CFB_DBSCAN_PREDICT:
        return dbscan_public_predict(model, args[0], args[1], context, True)
    if operation == CFB_OPN_FAMILY_XC_DBSCAN_PREDICT:
        # The historical internal entry always used direct reference uploads.
        return dbscan_public_predict(model, args[0], args[1], context, False)
    raise Error("RuntimeError: unknown DBSCAN operation code " + String(operation))
