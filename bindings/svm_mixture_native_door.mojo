# SPDX-License-Identifier: Apache-2.0
# LinearSVC `decision_function` and LinearSVR `predict`, one native call
# each (python/mojolearn/svm.py). (GaussianMixture `sample` left this door,
# lane typed-core-L4 wave 5b: see the tombstone below.)
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type
from providers.python.member_linear_svm_boundary_door import linear_svm_public_scores
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.family_common_unpack import (
    family_isinstance,
)
from bindings.family_common_pack import (
    family_call,
    family_entry,
)
from providers.python.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from providers.python.family_public_lifecycle_run import FamilyLifecycle
from bindings.operation_names_svm import (
    SVM_OPN_FAMILY_SVM_LINEAR_SVC_DECISION, SVM_OPN_FAMILY_SVM_LINEAR_SVR_PREDICT,
)
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal


# LinearSVC decision_function and LinearSVR predict run the LinearSvm member
# over the estimator's held state (lane typed-core-L2, wave 4:
# providers/python/member_linear_svm_boundary_door.mojo `linear_svm_public_scores`);
# the old `_qn_score_input` / `_qn_scores` / `_qn_scores_native` are deleted
# (recoverable at f2ed0dbf1e).


def _class_count(classes: PythonObject) raises -> Int:
    """`len(classes_)` of a list, a tuple or an array, read natively."""
    var b = native_loaded_module("builtins")
    if py_type(classes) is b.list or py_type(classes) is b.tuple:
        return len(classes)
    # an array has a shape; a list subclass (`_labels.ClassLabels`) does not
    if Bool(py=py_call(b.hasattr, classes, PythonObject("shape"))):
        return Int(py=classes.shape[0])
    return len(classes)


# TOMBSTONE: `_gmm_sample` (GaussianMixture.sample's own door: the fitted fields read by address into the
# binding's Python `gmm_sample` entry) and its `family_svm_gmm_sample` operation deleted by lane typed-core-L4
# wave 5b: the public `family_mix_gmm_public_sample` (bindings/mixture_public_native_pack.mojo, its one caller)
# runs the adapter over the default fit's held mixture member state
# (providers/python/member_xcluster_public_door.mojo `gmm_default_public_sample`: the same reads and refusals in
# order, the image's MIXTURE_NATIVE_SAMPLE, the same body). Recoverable at the parent of the commit that removed it.


def _svm_mixture_operation_route(model: PythonObject, operation: Int, args: PythonObject,
                                 context: PythonObject) raises -> PythonObject:
    """The linear machines take their driver from the estimator's route
    (args[0] is None for them)."""
    classical_connect_numpy(context)
    var b = native_loaded_module("builtins")
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVC_DECISION:
        if not Bool(py=family_call(b.hasattr, model, PythonObject("_w"))):
            raise Error("mojolearn LinearSVC: call fit first")
        var n_classes = _class_count(py_call(b.getattr, model, PythonObject("classes_")))
        return linear_svm_public_scores(model, args[1], 1 if n_classes == 2 else n_classes, False, context)
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVR_PREDICT:
        if not Bool(py=family_call(b.hasattr, model, PythonObject("_w"))):
            raise Error("mojolearn LinearSVR: call fit before predict")
        return linear_svm_public_scores(model, args[1], 1, True, context)
    raise Error("RuntimeError: unknown svm/mixture operation " + String(operation))


def svm_mixture_unknown_operation(operation: String) raises:
    """A `family_svm_*` name the operation table does not hold (the shells
    pass table names only): the text the name chain raised."""
    raise Error("RuntimeError: unknown svm/mixture operation " + operation)


def _svm_lifecycle(operation: Int) -> FamilyLifecycle:
    """The lifecycle of LinearSVC's decision and LinearSVR's predict (lane
    bw2-svm: moved from the shared name chain of
    providers/python/family_public_lifecycle_run.mojo, same flags)."""
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVC_DECISION:
        return FamilyLifecycle("decision_function", scan=True, replace=False)
    if operation == SVM_OPN_FAMILY_SVM_LINEAR_SVR_PREDICT:
        return FamilyLifecycle("predict", scan=True, replace=False)
    return FamilyLifecycle("")


def svm_mixture_operation(model: PythonObject, operation: Int, args: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """The public operation: the estimators that formerly took the `_mode`
    class-creation wrappers run their whole lifecycle around the owner
    (providers/python/family_public_lifecycle_pyapi.mojo); every other
    operation goes straight to the owner. `operation` is the leaf code of
    bindings/operation_names_svm.mojo."""
    var lifecycle = _svm_lifecycle(operation)
    if lifecycle.method.byte_length() == 0:
        return _svm_mixture_operation_route(model, operation, args, context)
    # The lifecycle's operation parameter is not read (its text is the spec's method).
    var call = family_lifecycle_begin(model, "", lifecycle, args, 1, context)
    var result = PythonObject(None)
    try:
        result = _svm_mixture_operation_route(model, operation, call.args, context)
    except error:
        var failure = neighbors_public_refusal(error, call, model)
        raise failure^
    finally:
        neighbors_public_end(model, call)
    return family_lifecycle_finish(model, lifecycle, result, call, context)
