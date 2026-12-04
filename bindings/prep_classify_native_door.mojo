# SPDX-License-Identifier: Apache-2.0
# The native owner of the prep lane's classifiers: GaussianNB, MultinomialNB,
# BernoulliNB, ComplementNB, CategoricalNB, LinearDiscriminantAnalysis and
# QuadraticDiscriminantAnalysis. Each public fit, partial_fit, predict,
# predict_proba, predict_log_proba, predict_joint_log_proba, score,
# decision_function, transform and fit_transform is one call into
# prep_classify_c, which runs the class's lifecycle and hands the operation to
# its member adapter (providers/python/gnb_member_public_door.mojo,
# dnb_member_public_door.mojo, cat_member_public_door.mojo,
# da_member_public_door.mojo: UNPACK, one member call over the x_prep programs
# the old door built, PACK as views of the member state; lane typed-core-L2,
# waves 4h to 5).
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.prep_lda_admission_door import (
    lda_native_labels, lda_native_context, lda_native_initialize,
    lda_native_get_params, lda_native_set_params, lda_require_fitted,
    lda_native_fields_plain, prep_plain_classes,
)
from bindings.classifier_public_lifecycle_door import classifier_after_fit
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end, lifecycle_complete, lifecycle_result
from bindings.public_lifecycle_owner_run import lifecycle_fitting
from bindings.classical_validate_unpack import classical_estimator_name
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_pandas_door import classical_admit_value
from bindings.msel_fixed_owner_unpack import fixed_owner_context, fixed_owner_fields
from bindings.msel_fixed_owner_pack import fixed_owner_set_params
from bindings.public_result_door import _public_result, _predict_result
from bindings.scaler_route_unpack import scaler_route_context, scaler_route_clear
from providers.python.dnb_member_public_door import dnb_public_fit, dnb_public_partial_fit, dnb_public_query
from providers.python.cat_member_public_door import cat_public_fit, cat_public_partial_fit, cat_public_query
from providers.python.gnb_member_public_door import (
    gnb_public_fit, gnb_public_partial_fit, gnb_public_query,
    GNB_PREDICT, GNB_PROBA, GNB_LOG_PROBA, GNB_JOINT, GNB_SCORE,
)
from providers.python.da_member_public_door import da_public_fit, da_public_transform, da_public_query, DA_DECISION
from bindings.x_prep_native_inputs_door import _rows_fields
from bindings.arena_cache_release_door import arena_cache_release_operation
from bindings.prep_classify_common_door import (
    cls_builtins, cls_kind, cls_mode, cls_entry,
    cls_vendor_used, cls_numeric_mode_used,
    idn_int, check_fitted, cls_x2d, is_sparse,
    IDN_NB_CSR,
)
from bindings.prep_keys_unpack import (
    prep_keys,
    PREP_OPN_CV_SET_PARAMS, PREP_OPN_DECISION_FUNCTION, PREP_OPN_FIT, PREP_OPN_FIT_TRANSFORM, PREP_OPN_GET_PARAMS,
    PREP_OPN_INITIALIZE, PREP_OPN_IS_FITTED, PREP_OPN_NB_CSR_READY, PREP_OPN_PARTIAL_FIT, PREP_OPN_PREDICT,
    PREP_OPN_PREDICT_JOINT_LOG_PROBA, PREP_OPN_PREDICT_LOG_PROBA, PREP_OPN_PREDICT_PROBA, PREP_OPN_SCORE,
    PREP_OPN_SET_PARAMS, PREP_OPN_TRANSFORM,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_IMPORT, ERR_INDEX, ERR_NOT_IMPLEMENTED, ERR_PENDING, ERR_RUNTIME, ERR_TYPE, ERR_ZERO_DIVISION

# ---------------------------------------------------------------- the CSR route probes


def _csr_ready(kind: String, context: PythonObject) raises -> Bool:
    """`_DiscreteNB._nb_csr_ready` (MultinomialNB, ComplementNB)."""
    if kind != "mnb" and kind != "cnb":
        return False
    return _csr_route_ready(context)


def _nb_csr_ready_op(csr_ok: Bool, context: PythonObject) -> Bool:
    """The public classmethod `_DiscreteNB._nb_csr_ready` (operation
    "nb_csr_ready", lane py-msel-prep-cnn: was a Python body over the
    binding probes): False for a class without `_csr_ok`, and False on any
    refusal of the probes, as the Python body's `except Exception` gave."""
    if not csr_ok:
        return False
    try:
        return _csr_route_ready(context)
    except:
        return False


def _csr_route_ready(context: PythonObject) raises -> Bool:
    """FAST with the `x_prep_nb_csr_fit` export, or IDENTICAL with the
    IDN_NB_CSR bit of the device binding."""
    var mode = cls_mode(context)
    if String(mode) == "identical":
        return (idn_int(mode, context) & IDN_NB_CSR) != 0
    if String(mode) != "fast":
        return False
    return cls_entry(mode, "x_prep_nb_csr_fit", context) is not None


# Moved (not an experiment, no tombstone): LinearDiscriminantAnalysis / QuadraticDiscriminantAnalysis scoring
# (predict, predict_proba, predict_log_proba, predict_joint_log_proba, score, decision_function) runs over the
# Discriminant member, providers/python/da_member_public_door.mojo (lane typed-core-L2, wave 5). The door's
# ScoreAttrs, _attr, _score_attrs, _proba64_on, _base_scores, _scores, _predict, _predict_proba,
# _predict_log_proba, _joint_log_proba, _score and _decision_function are recoverable at the parent of the commit
# that removed them.


# ---------------------------------------------------------------- GaussianNB


# Moved (not an experiment, no tombstone): GaussianNB's fit, partial_fit and scoring run over its member,
# providers/python/gnb_member_public_door.mojo (lane typed-core-L2, wave 4h). The door's `_gnb_publish`,
# `_gnb_fit`, `_gnb_partial_fit` and the "gnb" fitted-block read of `_score_attrs` are recoverable at the parent
# of the commit that removed them.


# ---------------------------------------------------------------- discrete naive Bayes
# Moved (not an experiment, no tombstone): MultinomialNB / BernoulliNB / ComplementNB fit, partial_fit, scoring
# and their CSR route run over the NaiveBayes member, providers/python/dnb_member_public_door.mojo (lane
# typed-core-L2, wave 4i). The door's Counts, _prior_stages, _kind_word, _binarize, _fit_counts, _fit_counts_csr,
# _check_nonnegative, _params, _no_partial, _dnb_fit, _dnb_partial_fit, _tail, _no_csr, the CSR branch of _scores
# and the mnb / bnb / cnb reads of _score_attrs are recoverable at the parent of the commit that removed them.


def resident_enter_min(context: PythonObject, min_words: PythonObject) raises -> PythonObject:
    """`with _arena_io.resident(min_words):` entered natively: inputs of at
    least `min_words` words keep one device copy for the scope (RFE's rounds
    pass n * d, so only X is held; lane ne2-b-rounds, N059). Inside an
    enclosing scope the enclosing one is used and this one closes nothing."""
    var nk = prep_keys()
    var scope = py_call(cls_builtins().object.__new__, py_item(context, nk[].k_resident_class))
    # the floor goes to the native scope state with the enter call; no
    # attribute of the `resident` object is written
    # the arena rows owner connects its context when model_selection imports
    _ = arena_cache_release_operation(scope, "scope_enter", Python.tuple(min_words), py_item(py_item(context, nk[].k_arena_io_fields), nk[].k__ROWS_CONTEXT))
    return scope


def _resident_exit(scope: PythonObject, context: PythonObject) raises:
    var nk = prep_keys()
    _ = arena_cache_release_operation(scope, "scope_exit", Python.tuple(PythonObject(None), PythonObject(None), PythonObject(None)), py_item(py_item(context, nk[].k_arena_io_fields), nk[].k__ROWS_CONTEXT))


# Moved (not an experiment, no tombstone): CategoricalNB fit, partial_fit and scoring run over the NaiveBayes member,
# providers/python/cat_member_public_door.mojo (lane typed-core-L2, wave 4j). The door's _prev_block, _check_alpha,
# DnbPrior, _dnb_prior, _resident_enter, _int_list, _cat_blocks, _cat_fit_programs, _cat_fit, _cat_fit_op,
# _cat_partial_fit, _ncat_address, _score_refusals and the "cat" read of _score_attrs are recoverable at the parent
# of the commit that removed them.


# ---------------------------------------------------------------- discriminant analysis


# TOMBSTONE: the per-class Python `est.fit` loop (QDA/LDA
# covariance_estimator objects) deleted 2026-10-24 by lane
# fix-round2-host-20261024 (no Python in the runtime); code recoverable at
# 809a28acb. Restore: none; no compiled covariance-estimator API exists.
# (Its refusal guard `_estimator_covs` went with the door's discriminant fits, below: the refusal is
# providers/python/member_discriminant_boundary_door.mojo `discriminant_member_words`, before any stage.)
# Moved (not an experiment, no tombstone): LinearDiscriminantAnalysis and QuadraticDiscriminantAnalysis fit,
# fit_transform and transform run over the Discriminant member, providers/python/da_member_public_door.mojo
# (lane typed-core-L2, wave 5). The door's _estimator_covs, _prior_list, _sized_attr, _lda_publish_coef, _lda_fit,
# _lda_cov_solver, _lda_transform and _qda_fit are recoverable at the parent of the commit that removed them.


# ---------------------------------------------------------------- the door


def _kind_of(model: PythonObject, context: PythonObject) raises -> String:
    var nk = prep_keys()
    # `cls_kind`: an exact public class is the MRO's first row, answered by
    # one lookup without the MRO read; a subclass walks the MRO (perf2-prep).
    var own = py_get(py_item(context, nk[].k_cls_kinds), py_type(model))
    if own is not None:
        return String(own)
    return cls_kind(model, context)


def _dispatch(model: PythonObject, op: Int, operation: String, var args: PythonObject, var context: PythonObject,
              known: String = "", given: Optional[PythonObject] = None) raises -> PythonObject:
    var nk = prep_keys()
    # `known`: the kind the caller already resolved for this model (the
    # public naive Bayes / QDA door), so the MRO is not read twice.
    if py_type(py_type(model)) is not py_type(py_type(PythonObject(0))):
        raise Error("TypeError: native classifiers cannot invoke Python metaclass hooks")
    var kind = known if known != "" else _kind_of(model, context)
    var fields: PythonObject
    if kind == "lda":
        context = lda_native_context(context)
        if op == PREP_OPN_INITIALIZE:
            var built = lda_native_initialize(model, args, context)
            # A constructor run again on a live instance: its next data
            # operation resolves the device route from the new `device`.
            scaler_route_clear(model)
            return built
        # One admission pass per fitted state (a per-model record), and the
        # plain classes_ list it read is reused below instead of a second copy.
        var admitted = lda_native_fields_plain(model, context, op == PREP_OPN_IS_FITTED or op == PREP_OPN_GET_PARAMS or op == PREP_OPN_SET_PARAMS)
        fields = admitted[0]
        if op == PREP_OPN_IS_FITTED:
            return classical_is_fitted(model)
        if op == PREP_OPN_GET_PARAMS:
            return lda_native_get_params(fields, context)
        if op == PREP_OPN_SET_PARAMS:
            var updated = lda_native_set_params(model, fields, args[0], context)
            # The device may have changed (checked before it was stored):
            # the next data operation resolves the route again.
            scaler_route_clear(model)
            return updated
        if op == PREP_OPN_FIT or op == PREP_OPN_FIT_TRANSFORM or op == PREP_OPN_SCORE:
            args = Python.tuple(args[0], prep_plain_classes(args[1], context))
            lda_native_labels(args[1], context, op != PREP_OPN_SCORE)
        if op != PREP_OPN_FIT and op != PREP_OPN_FIT_TRANSFORM:
            lda_require_fitted(model, operation, context)
            var plain = admitted[1]
            fields = py_call(builtin_types()[].t_dict, fields)
            if plain is None:
                plain = prep_plain_classes(py_item(fields, nk[].k_classes_), context)
            py_setitem(fields, nk[].k_classes_, plain)
    elif kind == "gnb" and py_get(context, nk[].k_cv_fixed_owner) is not None:
        context = fixed_owner_context(context)
        fields = fixed_owner_fields(model, context)
        if op == PREP_OPN_CV_SET_PARAMS:
            return fixed_owner_set_params(model, args[0], context)
        for i in range(len(args)):  # driver-loop: fixed public arguments, including native resident-fold handles
            if i == 0 and py_type(args[i]) is py_item(context, nk[].k_maxabs_rows_class):
                _ = _rows_fields(args[i], context)
            else:
                classical_admit_value(args[i], context)
        if op == PREP_OPN_FIT or op == PREP_OPN_SCORE:
            lda_native_labels(args[1], context, op == PREP_OPN_FIT, "GaussianNB")
    elif given:
        # A read-only public operation's private fields view (classes_ as the
        # plain list), never written back into the model (p3-prep).
        fields = given.value()
    else:
        fields = py_fields(model)
    if kind == "gnb":
        # GaussianNB over its member with the view hold (the public door and
        # the fixed owner's fold calls alike).
        if op == PREP_OPN_FIT:
            return gnb_public_fit(model, fields, args, context)
        if op == PREP_OPN_PARTIAL_FIT:
            return gnb_public_partial_fit(model, fields, args, context)
        if op == PREP_OPN_PREDICT:
            return gnb_public_query(model, fields, args[0], PythonObject(None), GNB_PREDICT, context)
        if op == PREP_OPN_PREDICT_PROBA:
            return gnb_public_query(model, fields, args[0], PythonObject(None), GNB_PROBA, context)
        if op == PREP_OPN_PREDICT_LOG_PROBA:
            return gnb_public_query(model, fields, args[0], PythonObject(None), GNB_LOG_PROBA, context)
        if op == PREP_OPN_PREDICT_JOINT_LOG_PROBA:
            return gnb_public_query(model, fields, args[0], PythonObject(None), GNB_JOINT, context)
        if op == PREP_OPN_SCORE:
            return gnb_public_query(model, fields, args[0], args[1], GNB_SCORE, context)
    if kind == "mnb" or kind == "bnb" or kind == "cnb":
        # MultinomialNB / BernoulliNB / ComplementNB over their member with the
        # view hold; the CSR route decided as the old `_dnb_fit` / `_scores` did.
        if op == PREP_OPN_FIT:
            return dnb_public_fit(model, fields, kind, args,
                                  args[2] is None and is_sparse(args[0]) and _csr_ready(kind, context), context)
        if op == PREP_OPN_PARTIAL_FIT:
            return dnb_public_partial_fit(model, fields, kind, args, context)
        if (op == PREP_OPN_PREDICT or op == PREP_OPN_PREDICT_PROBA or op == PREP_OPN_PREDICT_LOG_PROBA
                or op == PREP_OPN_PREDICT_JOINT_LOG_PROBA or op == PREP_OPN_SCORE):
            var csr = is_sparse(args[0]) and _csr_ready(kind, context)
            if op == PREP_OPN_PREDICT:
                return dnb_public_query(model, fields, kind, args[0], PythonObject(None), GNB_PREDICT, csr, context)
            if op == PREP_OPN_PREDICT_PROBA:
                return dnb_public_query(model, fields, kind, args[0], PythonObject(None), GNB_PROBA, csr, context)
            if op == PREP_OPN_PREDICT_LOG_PROBA:
                return dnb_public_query(model, fields, kind, args[0], PythonObject(None), GNB_LOG_PROBA, csr, context)
            if op == PREP_OPN_PREDICT_JOINT_LOG_PROBA:
                return dnb_public_query(model, fields, kind, args[0], PythonObject(None), GNB_JOINT, csr, context)
            return dnb_public_query(model, fields, kind, args[0], args[1], GNB_SCORE, csr, context)
    if kind == "cat":
        # CategoricalNB over its member with the view hold (lane typed-core-L2, wave 4j).
        if op == PREP_OPN_FIT:
            return cat_public_fit(model, fields, args, context)
        if op == PREP_OPN_PARTIAL_FIT:
            return cat_public_partial_fit(model, fields, args, context)
        if op == PREP_OPN_PREDICT:
            return cat_public_query(model, fields, args[0], PythonObject(None), GNB_PREDICT, context)
        if op == PREP_OPN_PREDICT_PROBA:
            return cat_public_query(model, fields, args[0], PythonObject(None), GNB_PROBA, context)
        if op == PREP_OPN_PREDICT_LOG_PROBA:
            return cat_public_query(model, fields, args[0], PythonObject(None), GNB_LOG_PROBA, context)
        if op == PREP_OPN_PREDICT_JOINT_LOG_PROBA:
            return cat_public_query(model, fields, args[0], PythonObject(None), GNB_JOINT, context)
        if op == PREP_OPN_SCORE:
            return cat_public_query(model, fields, args[0], args[1], GNB_SCORE, context)
    if kind == "lda" or kind == "qda":
        # LinearDiscriminantAnalysis / QuadraticDiscriminantAnalysis over their member with the view hold
        # (lane typed-core-L2, wave 5): the same programs, refusals and published fields as the old door.
        if op == PREP_OPN_PREDICT:
            return da_public_query(model, fields, kind, args[0], PythonObject(None), GNB_PREDICT, context)
        if op == PREP_OPN_PREDICT_PROBA:
            return da_public_query(model, fields, kind, args[0], PythonObject(None), GNB_PROBA, context)
        if op == PREP_OPN_PREDICT_LOG_PROBA:
            return da_public_query(model, fields, kind, args[0], PythonObject(None), GNB_LOG_PROBA, context)
        if op == PREP_OPN_PREDICT_JOINT_LOG_PROBA:
            return da_public_query(model, fields, kind, args[0], PythonObject(None), GNB_JOINT, context)
        if op == PREP_OPN_SCORE:
            return da_public_query(model, fields, kind, args[0], args[1], GNB_SCORE, context)
        if op == PREP_OPN_DECISION_FUNCTION:
            return da_public_query(model, fields, kind, args[0], PythonObject(None), DA_DECISION, context)
        if op == PREP_OPN_FIT:
            _ = da_public_fit(model, fields, kind, args[0], args[1], context)
            return model
        if kind == "lda" and op == PREP_OPN_TRANSFORM:
            check_fitted(model, fields)
            return da_public_transform(model, fields, cls_x2d(args[0], context), context)
        if kind == "lda" and op == PREP_OPN_FIT_TRANSFORM:
            # The X converted for the fit is the transform's input.
            var arr = da_public_fit(model, fields, kind, args[0], args[1], context)
            return da_public_transform(model, fields, arr, context)
    raise Error("TypeError: unknown native classifier operation " + operation)


def _public_kind(model: PythonObject, context: PythonObject) raises -> String:
    """The kind of a naive Bayes / QDA model whose public operation runs the
    native lifecycle here ("" for LDA, which keeps its own, and a metaclass
    the door refuses). The caller answers "" itself for the CV fixed owner's
    private calls (its one read of that context key)."""
    var b = builtin_types()
    if py_type(py_type(model)) is not b[].t_type:
        return ""
    var kind = _kind_of(model, context)
    if kind == "gnb" or kind == "mnb" or kind == "bnb" or kind == "cnb" or kind == "cat" or kind == "qda":
        return kind
    return ""


def _classifier_public(model: PythonObject, kind: String, op: Int, operation: String, args: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB and
    QDA: the former `_mode` wrappers (NotFittedError, X refusals, width and
    feature names, y admission, fit bookkeeping with ClassLabels `classes_`,
    NumPy results outside the package) around the algorithm. The solvers read
    `classes_` as a plain list. A read-only operation (predict*, score,
    decision_function) gets a private copy of the fields dict holding the
    plain list, so the model is never mutated and a concurrent caller never
    sees a swapped state (p3-prep); a fit / partial_fit swaps it in the
    model (its solvers write the fitted fields there) and back after."""
    var nk = prep_keys()
    var source = args[0] if len(args) > 0 else PythonObject(None)
    # MultinomialNB and ComplementNB take CSR X (`_DiscreteNB._csr_ok`).
    var sparse_ok = kind == "mnb" or kind == "cnb"
    var depth = lifecycle_begin(model, operation, source, True, sparse_ok, True, context)
    var fields = py_fields(model)
    var public_labels = py_get(fields, nk[].k_classes_)
    var plain = prep_plain_classes(public_labels, context)
    var fitting = lifecycle_fitting(operation)
    var swapped = plain is not public_labels and not (
        op == PREP_OPN_PREDICT or op == PREP_OPN_PREDICT_PROBA or op == PREP_OPN_PREDICT_LOG_PROBA
        or op == PREP_OPN_PREDICT_JOINT_LOG_PROBA or op == PREP_OPN_SCORE or op == PREP_OPN_DECISION_FUNCTION)
    var result = PythonObject(None)
    try:
        if fitting and len(args) > 1 and depth == 0:
            lda_native_labels(args[1], lda_native_context(context), True, classical_estimator_name(model))
        if swapped:
            py_setitem(fields, nk[].k_classes_, plain)
        var reading = (op == PREP_OPN_PREDICT or op == PREP_OPN_PREDICT_PROBA or op == PREP_OPN_PREDICT_LOG_PROBA
                       or op == PREP_OPN_PREDICT_JOINT_LOG_PROBA or op == PREP_OPN_SCORE
                       or op == PREP_OPN_DECISION_FUNCTION)
        if reading and plain is not public_labels:
            var view = py_call(builtin_types()[].t_dict, fields)
            py_setitem(view, nk[].k_classes_, plain)
            result = _dispatch(model, op, operation, args, context, kind, view)
        else:
            result = _dispatch(model, op, operation, args, context, kind)
    finally:
        lifecycle_end(model, operation, depth)
        if swapped:
            var after = py_fields(model)
            if py_get(after, nk[].k_classes_) is plain:
                py_setitem(after, nk[].k_classes_, public_labels)
    lifecycle_complete(model, operation, source, True, context)
    return lifecycle_result(model, operation, result, "classifier", context)


def prep_classify_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var model = call[0]
        var nk = prep_keys()
        # The code of the operation (one lookup with the caller's str); the
        # name String stays for the lifecycle owner and the refusal texts.
        var op = py_op_code(nk[].ops, call[1])
        var operation = String(call[1])
        var args = call[2]
        var context = call[3]
        if op == PREP_OPN_NB_CSR_READY:
            # a class-level probe: `model` is the class, args[0] its `_csr_ok`
            return PythonObject(_nb_csr_ready_op(Bool(py=args[0]), context)).steal_data()
        # The connected context of the estimator's device route: the
        # owner's own, or the CPU one import connected beside it on a GPU
        # installation (resolved once per estimator; a hit is one record
        # read and one pointer compare). The door reads no device and no
        # process vendor; every image below is selected from this context.
        # Not routed: the CV fixed owner's private calls (its own context;
        # the member's device is that owner's), the constructor (the device
        # is not stored yet) and set_params (a new device is checked against
        # the installation, not the route); the route is cleared after both.
        var fixed = py_get(context, nk[].k_cv_fixed_owner) is not None
        if not fixed and op != PREP_OPN_INITIALIZE and op != PREP_OPN_SET_PARAMS:
            context = scaler_route_context(model, context)
        classical_connect_numpy(context)
        if not fixed and op < 0:
            # `vendor_used()`: the image of this estimator's device route,
            # read back (a name outside the operation table: one integer
            # test on a data operation; no input, no lifecycle step).
            # `numeric_mode_used()` (lane mode-readback-2) after it, inside
            # the same test: no table operation pays it.
            if operation == "vendor_used":
                return cls_vendor_used(model, context).steal_data()
            if operation == "numeric_mode_used":
                return cls_numeric_mode_used(model, context).steal_data()
        var public_kind = String("") if fixed else _public_kind(model, context)
        if public_kind != "":
            return _classifier_public(model, public_kind, op, operation, args, context).steal_data()
        var result = _dispatch(model, op, operation, args, context)
        if py_type(model) is py_get(context, nk[].k_lda_native_class):
            if op == PREP_OPN_FIT or op == PREP_OPN_FIT_TRANSFORM:
                classifier_after_fit(py_fields(model), args[0], context)
            # predict: one result for every caller (lane predict-dtype, 2026-11-22).
            result = _predict_result(result, context) if op == PREP_OPN_PREDICT else _public_result(result, context)
        return result.steal_data()
    except error:
        return native_error_raise(error, ERR_PENDING | ERR_ZERO_DIVISION | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_INDEX | ERR_ATTRIBUTE
                                  | ERR_IMPORT | ERR_RUNTIME)
