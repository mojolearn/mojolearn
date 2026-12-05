# SPDX-License-Identifier: Apache-2.0
# SVR `score`'s y checks and R^2 PACK (bindings/svc_kernel_native_door.mojo
# sequences the operation; the prediction is the member's,
# providers/python/kernel_svm_member_public_door.mojo). Lane typed-core-L2
# wave 5b: `svr_fit_pack` and `svr_query_output` deleted with the door they
# served (recoverable at the conversion commit's parent); `svr_score_unpack`
# moved here word for word from bindings/svc_kernel_svr_unpack.mojo (deleted).
from std.python import Python, PythonObject
from bindings.family_common_unpack import family_repr
from bindings.svc_common_door import svc_r2_sums
from bindings.svc_common_unpack import svc_shape_of


def svr_score_unpack(rows: Int, y: PythonObject, context: PythonObject) raises:
    """`SVR.score`: the shape checks of y against the predicted rows, made
    after the prediction, as before."""
    var shape = svc_shape_of(y, context)
    if len(shape) != 1:
        raise Error("mojolearn SVR: y must be 1-D, got " + String(len(shape)) + "-D shape " + family_repr(shape))
    if Int(py=shape[0]) != rows:
        raise Error("mojolearn SVR: y has " + String(Int(py=shape[0])) + " entries, X has " + String(rows) + " rows")


def svr_score_pack(pred: PythonObject, y: PythonObject, context: PythonObject) raises -> PythonObject:
    """`SVR.score`: R^2, 1.0 for a perfect constant fit, 0.0 otherwise."""
    var sums = svc_r2_sums(pred, y, context)
    var ss_res = Float64(py=sums[0])
    var ss_tot = Float64(py=sums[1])
    if ss_tot == 0.0:
        return PythonObject(1.0 if ss_res == 0.0 else 0.0)
    return PythonObject(1.0 - ss_res / ss_tot)
