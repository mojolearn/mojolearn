# SPDX-License-Identifier: Apache-2.0
# UNPACK of the online fits (SGDRegressor, PassiveAggressiveRegressor,
# SGDClassifier, Perceptron, PassiveAggressiveClassifier, SGDOneClassSVM)
# (python/mojolearn/_linear_sgd.py): the
# refusals in the order and words the Python made them, X through the one
# admission, the targets or the encoded class codes, the checked weights,
# and the typed fit request (x_linear/door_run.mojo `XlFitRequest`), one
# function per public operation. RUN (`xl_fit_run`) holds no Python object;
# PACK is bindings/x_linear_sgd_pack.mojo.
#
# The class weights (`class_weight`) are computed by the binding
# (XL_OP_CLASS_PREP). UNPACK builds that step's typed request
# (`XlClassPrepRequest`: the class-weight words read from a dict, the codes,
# the checked sample weights, where the row weights land) and RUN makes the
# call before the fit (x_linear/door_run.mojo `xl_class_fit_run`): SGD takes
# the k class weights as its last float parameters, RidgeClassifier reads
# the row weights behind its class codes. No native call is made here.
from bindings.x_linear_common_unpack import XlFit, xl_fit_build, xl_class_weights_unpack, _xl_scope
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from x_linear.door_run import (
    ALGO_SGD, xl_sgd_sizes, xl_seed_halves, XlClassPrepRequest, xl_class_prep_none, xl_class_fit_run,
)
from bindings.device_rows_door import door_rows_refuse
from bindings.x_linear_route_unpack import XLinearOps, xl_ops_require
from bindings.x_linear_common_unpack import (
    _b, _op, _truth, _float, _int, _repr, _gt, _lt, _le, _eq, _isinstance, _is_int, _name,
    _sorted_repr, _xl_matrix, _xl_vector, _xl_with_weights,
)
from bindings.py_balanced import py_call, py_contains
from bindings.admitted_input_unpack import admitted_words, admitted_vector
from bindings.admitted_input_run import AdmittedXView
from bindings.x_linear_keys_unpack import (
    x_linear_keys, X_LINEAR_OPN_FIT_PA_CLASSIFIER, X_LINEAR_OPN_FIT_PERCEPTRON, X_LINEAR_OPN_FIT_SGD_CLASSIFIER,
)
from bindings.py_balanced import py_item
from bindings.classical_labels_door import ClassicalLabels, labels_address, labels_cast, classical_encode_labels


# TOMBSTONE (lane typed-core-L1, wave 4g, 2026-12-04): `XlClassFit` and
# `xl_class_fit_released` are deleted: every classifier fit that used them
# (SGDClassifier, Perceptron, PassiveAggressiveClassifier; RidgeClassifier in
# wave 4f) runs on its member. Code recoverable at the parent of this commit.


def _xl_sgd_refuse(model: PythonObject, early_stopping: PythonObject, average: PythonObject,
                   warm_start: PythonObject) raises:
    """`_sgd_refuse`."""
    var name = _name(model)
    if _truth(early_stopping):
        raise Error("mojolearn " + name + ": early_stopping is not implemented (x_linear/NOT_IMPLEMENTED.tsv)")
    if _truth(average):
        raise Error("mojolearn " + name + ": average is not implemented (x_linear/NOT_IMPLEMENTED.tsv)")
    if _truth(warm_start):
        raise Error("mojolearn " + name + ": warm_start is not implemented (x_linear/NOT_IMPLEMENTED.tsv)")


def _xl_seed(random_state: PythonObject) raises -> Tuple[Int, Int]:
    """`_seed`: the seed's two Int32 halves (None -> 0)."""
    if random_state is None:
        return (0, 0)
    if not _is_int(random_state) or _lt(random_state, PythonObject(0)):
        raise Error("mojolearn: random_state must be None or a non-negative int")
    var op = _op()
    var mask = py_call(op.sub, py_call(op.lshift, PythonObject(1), PythonObject(64)), PythonObject(1))
    var s = py_call(op.and_, random_state, mask)
    var lo = Int(py=py_call(op.and_, s, PythonObject(4294967295)))
    var hi = Int(py=py_call(op.rshift, s, PythonObject(32)))
    return xl_seed_halves(lo, hi)


def _xl_sgd_auto_sum(batch_size: PythonObject, loss: PythonObject, learning_rate: PythonObject,
                     context: PythonObject) raises -> Bool:
    """`_sgd_auto_sum`."""
    var nk = x_linear_keys()
    return (_isinstance(batch_size, _b().str) and _eq(batch_size, PythonObject("auto"))
            and py_contains(py_item(context, nk[].k_xl_sgd_sum_losses), loss)
            and not py_contains(Python.tuple("pa1", "pa2"), learning_rate))


# TOMBSTONE (lane typed-core-L1, wave 4g, 2026-12-04): `_xl_sgd_build`,
# `xl_fit_sgd_regressor_unpack` and `xl_fit_one_class_unpack` are deleted: the
# six Sgd classes fit on core/sgd_member.mojo (the same request words,
# providers/python/member_sgd_boundary_door.mojo `sgd_member_words`;
# providers/python/member_xlinear_boundary_door.mojo `xl_sgd_public_fit`).
# Code recoverable at the parent of this commit.
# The batch-size words it built moved with it; its inline marker is kept here:
    # TOMBSTONE: MOJOLEARN_SGD_BATCH_SUM (env override, the B arm of MOJOLEARN_SGD_AUTO_STEPS_256_OFF, whose old path was
    # deleted 2026-11-15 by lane/expdel2-21-linear) deleted 2026-11-18 by lane/fx-env-dead; code recoverable at 0c65d61fed.
    # Restore: git apply experiments/removed/MOJOLEARN_SGD_BATCH_SUM.patch


def _xl_class_codes(model: PythonObject, source: PythonObject, n: Int, context: PythonObject) raises -> ClassicalLabels:
    """`_class_codes(est, y, n)`: the labels encoded once at entry."""
    var labels = classical_encode_labels(source, context)
    if labels.n != n:
        raise Error("mojolearn " + _name(model) + ": X and y lengths differ")
    if len(labels.classes) < 2:
        raise Error("mojolearn " + _name(model) + ": y has one class")
    return labels^


# TOMBSTONE (lane typed-core-L1, wave 4g, 2026-12-04): `xl_fit_sgd_classifier_unpack`
# is deleted (as above). Code recoverable at the parent of this commit.


# TOMBSTONE (lane typed-core-L1, wave 4f, 2026-12-04): `xl_fit_ridge_classifier_unpack` is deleted:
# RidgeClassifier.fit runs on its XLinear member (providers/python/member_xlinear_boundary_door.mojo
# `xl_ridge_classifier_public_fit`; the device fold and the class-weight table moved in as member routes).
# Code recoverable at 0d7b756748.
