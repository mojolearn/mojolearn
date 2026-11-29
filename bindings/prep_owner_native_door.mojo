# SPDX-License-Identifier: Apache-2.0
# The public door of the x_prep family (registered as prep_encode_native_call).
# Every public preprocessing operation is one call here. The classes the
# encode owner serves (bindings/prep_encode_native_door.mojo) go on to
# prep_encode_c unchanged; the label encoders (bindings/prep_labels_native_door.mojo),
# the mutual-information functions (bindings/prep_mutual_info_native_door.mojo)
# and the univariate score functions (below) are dispatched by the model's class
# (`prep_owner_kinds`) or, for a module-level function (model None), by the
# operation name. Each owner builds the x_prep programs the Python built (the
# same stages, operands and order, so the same bits).
# IterativeImputer and RFE hold a member of any family: their branches of this
# door are bindings/prep_composition_native_door.mojo's, registered as
# prep_composition_native_call by the composition host (lane host-split-1,
# 2026-11-28), so that the prep host compiles its own family only. Their kinds
# stay in `prep_owner_kinds`; one reaching this door is refused.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_class_admission_door import class_record, class_admit, class_watch_ready
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_type, py_get
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.prep_encode_native_door import prep_encode_c, prep_encode_scores_call
from bindings.prep_labels_native_door import prep_labels_call
from bindings.prep_owner_route_unpack import prep_route_context, prep_route_vendor_used, prep_cpu_scope
from providers.python.function_device_boundary_door import function_device_admit
from bindings.prep_mutual_info_native_door import prep_mutual_info_call
from bindings.prep_markers_native_door import prep_rank_genes_call
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end, lifecycle_complete, lifecycle_result
from bindings.prep_keys_unpack import (
    prep_keys,
    PREP_OPN_CHI2, PREP_OPN_FIT, PREP_OPN_FIT_TRANSFORM, PREP_OPN_F_CLASSIF, PREP_OPN_F_REGRESSION,
    PREP_OPN_INVERSE_TRANSFORM, PREP_OPN_MUTUAL_INFO_CLASSIF, PREP_OPN_MUTUAL_INFO_REGRESSION,
    PREP_OPN_R_REGRESSION, PREP_OPN_TRANSFORM, PREP_OPN_RANK_GENES_GROUPS,
    PREP_OPN_SURVIVAL_KM_FIT, PREP_OPN_SURVIVAL_LOGRANK_TWO,
)
from bindings.prep_keys_unpack import PREP_OPN_STATS_MANNWHITNEYU, PREP_OPN_STATS_MULTIPLETESTS
from bindings.stats_tests_native_door import stats_call
from bindings.survival_native_door import survival_call
# lane scorecard-1 (2026-11-29): the scorecard and inference functions, one range test after the others
from bindings.prep_keys_unpack import PREP_OPN_SCORECARD_FIRST, PREP_OPN_SCORECARD_LAST
from bindings.prep_scorecard_native_door import prep_scorecard_call
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item


def _owner_kind(model: PythonObject, context: PythonObject) raises -> String:
    var nk = prep_keys()
    # The owner kind of this model's class (or a base, by its MRO); "" when
    # the encode owner serves it (or model is None: a module function).
    if model is None:
        return ""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        raise Error("TypeError: native preprocessing refuses Python metaclass hooks")
    var kinds = py_item(context, nk[].k_prep_owner_kinds)
    # The model's own class is the MRO's first row: an exact owner class is
    # answered by that one lookup (perf3-prep-shared; same as the encode
    # owner's `_kind`). Any other class (the encode classes: the common
    # case) used to read its MRO and look up every row per call; the answer
    # depends only on the class rows and the connected kinds table, so it is
    # kept per class state (native_class_admission type watchers) and per
    # kinds-table identity.
    var own = py_get(kinds, cls)
    if own is not None:
        return String(own)
    var record = class_record(mods, _OWNER_KIND_SLOT, cls)
    if record is not None and record[0] is kinds:
        return String(record[1])
    var mro = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    var found = String("")
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        var kind = py_get(kinds, mro[k])
        if kind is not None:
            found = String(kind)
            break
    # The payload holds the kinds table (import-time public classes), never
    # `cls` itself. Not built where no record can be kept (Python 3.10/3.11).
    if class_watch_ready():
        class_admit(mods, _OWNER_KIND_SLOT, cls, Python.tuple(kinds, PythonObject(found)))
    return found


comptime _OWNER_KIND_SLOT = "prep_owner_kind_v1"

# The score functions have a device image (the x_prep programs a GPU set runs)
# and a CPU identical image (the family's host x_prep image beside it,
# `prep_cpu_bindings`, the one SelectKBest(device="cpu") runs).
comptime _SCORES_HAS_GPU = True
comptime _SCORES_HAS_CPU = True


def _function_context(word: PythonObject, operation: String, context: PythonObject) raises -> PythonObject:
    """UNPACK of a score function's `device=` (lane vdf-misc): admitted once,
    before any work, in the shared words
    (providers/python/function_device_boundary_door.mojo). The context the
    function's programs run in: `context` itself for every value but an
    explicit "cpu" beside a GPU set, which runs in the family's CPU context
    (bindings/prep_owner_route_unpack.mojo `prep_cpu_scope`, the one a
    device="cpu" SelectKBest runs in). None costs one identity compare."""
    if word is None:
        return context
    var device = function_device_admit(word, operation, _SCORES_HAS_GPU, _SCORES_HAS_CPU, context,
                                       native_loaded_module("builtins"))
    if not device.host_beside:
        return context
    var run = prep_cpu_scope(context)
    # the CPU context beside a device set: its own NumPy cells
    classical_connect_numpy(run)
    return run


def prep_owner_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a prep owner's error: the class its text
    names, once without the prefix (ValueError for a text that names none).
    The error mapping of `prep_owner_c`, shared with the composition door
    (bindings/prep_composition_native_door.mojo `prep_composition_c`)."""
    if String(error) == PYTHON_ERROR_PENDING:
        return optimizer_python_error(error^)
    if String(error).startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if String(error).startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"), ExceptionType("PyExc_NotImplementedError"))
    if String(error).startswith("AttributeError:"):
        return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
    if String(error).startswith("IndexError:"):
        return raise_python_exception(error_without_class(error, "IndexError"), ExceptionType("PyExc_IndexError"))
    if String(error).startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if String(error).startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def prep_owner_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var operation = String(call[1])
        var args = call[2]
        var context = call[3]
        var kind = _owner_kind(model, context)
        if kind == "" and model is not None:
            # SimpleImputer, KBinsDiscretizer, the encoders, SplineTransformer, SelectKBest
            return prep_encode_c(py_self, args_ptr)
        # The code of the operation (one lookup with the caller's str); the
        # name String stays for the lifecycle owner and the refusal texts.
        var op = py_op_code(prep_keys()[].ops, call[1])
        classical_connect_numpy(context)
        var result = PythonObject(None)
        if kind == "label_encoder" or kind == "label_binarizer" or kind == "multilabel_binarizer":
            # The label encoders' public lifecycle (the former `_mode`
            # wrappers): NotFittedError, fit bookkeeping and NumPy results;
            # their input is y, so no X table checks.
            var public = (op == PREP_OPN_FIT or op == PREP_OPN_FIT_TRANSFORM or op == PREP_OPN_TRANSFORM
                          or op == PREP_OPN_INVERSE_TRANSFORM)
            # The connected context of this estimator's device route (one
            # record read and one pointer compare; resolved once per
            # estimator, bindings/prep_owner_route_unpack.mojo). The label
            # owner reads no `device`.
            var run = prep_route_context(model, context)
            if run is not context:
                # the CPU context beside a device set: its own NumPy cells
                classical_connect_numpy(run)
            var depth = lifecycle_begin(model, operation, args[0], False, False, True, run) if public else 0
            try:
                if not public and operation == "vendor_used":
                    # the image of this estimator's device route, read back
                    result = prep_route_vendor_used(model, context)
                else:
                    result = prep_labels_call(model, kind, op, operation, args, run)
            finally:
                if public:
                    lifecycle_end(model, operation, depth)
            if public:
                lifecycle_complete(model, operation, PythonObject(None), False, run)
                result = lifecycle_result(model, operation, result, "", run)
        elif kind != "":
            raise Error("TypeError: the native prep owner does not serve this class")
        elif op == PREP_OPN_MUTUAL_INFO_CLASSIF or op == PREP_OPN_MUTUAL_INFO_REGRESSION:
            # mutual_info_*(X, y, discrete_features, n_neighbors, random_state, device)
            # (SelectKBest's own call hands device None: it already runs in its route's context)
            var run = _function_context(args[5], operation, context)
            result = prep_mutual_info_call(op, args, run)
        elif op == PREP_OPN_F_CLASSIF or op == PREP_OPN_CHI2 or op == PREP_OPN_F_REGRESSION or op == PREP_OPN_R_REGRESSION:
            # f_classif / chi2(X, y, device); f_regression / r_regression(X, y, center, force_finite, device)
            var at = 2 if op == PREP_OPN_F_CLASSIF or op == PREP_OPN_CHI2 else 4
            var run = _function_context(args[at], operation, context)
            result = prep_encode_scores_call(operation, args, run)
        elif op == PREP_OPN_RANK_GENES_GROUPS:
            # rank_genes_groups(X, groups, method, reference, tie_correct, corr_method, device)
            var run = _function_context(args[6], operation, context)
            result = prep_rank_genes_call(args, run)
        elif op >= PREP_OPN_SURVIVAL_KM_FIT and op <= PREP_OPN_SURVIVAL_LOGRANK_TWO:
            # the survival functions (lane survival-1; bindings/survival_native_door.mojo): reached after every
            # older code, so no older call pays this test; each reads its own `device` (CPU only)
            result = survival_call(op, args, context)
        elif op >= PREP_OPN_SCORECARD_FIRST and op <= PREP_OPN_SCORECARD_LAST:
            # lane scorecard-1: the scorecard and inference functions (bindings/prep_scorecard_native_door.mojo),
            # tested after every existing operation (after the survival range); each takes device= as its last argument
            var run = _function_context(args[len(args) - 1], operation, context)
            result = prep_scorecard_call(op, args, run)
        elif op >= PREP_OPN_STATS_MANNWHITNEYU and op <= PREP_OPN_STATS_MULTIPLETESTS:
            # the statistics functions (lane stats-kit-1; bindings/stats_tests_native_door.mojo): reached after
            # every older code, so no older call pays this test; args = (result, device, ...), device= admitted
            # once as the score functions'
            var run = _function_context(args[1], operation, context)
            result = stats_call(op, args, run)
        else:
            raise Error("unknown native prep operation")
        return result.steal_data()
    except error:
        return prep_owner_python_error(error^)
