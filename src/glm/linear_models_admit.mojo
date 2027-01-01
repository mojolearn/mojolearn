# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INPUT ADMISSION OF THE LINEAR-MODEL MEMBER FAMILIES ON THE C PATH (lane fam1-a, 2026-12-06): Logistic (1),
XLinear (2), Sgd (3), Cd (4) and LinearSvm (5). The checks the Python doors make on the data before the member call
and the members do NOT repeat, with the doors' words, so a C / R / Mojo caller is refused as Python refuses
(fam1-a-RESULT.md lists, per family, every door check and where it already lives). Python-free; no adapter import.

    linear_models_host_admit(family, kind, op, x, y, est) the X / y stage (after X and y, before the weights)
    linear_models_host_admit_weights(family, kind, w, rows) the sample weights' stage (after X and y, as the doors)
    (the member's NEW words from the schema-packed words: the generated table's `schema_finish`, spec C18)

WHO CALLS THEM: the C library's staged path (core/member_host_surface.mojo `member_host_admit` /
`member_host_admit_weights`, and core/member_schema.mojo `schema_words_staged` / `schema_words`) is a shared file
this lane does not edit: the wiring lines are in fam1-a-RESULT.md ("SCHEMA READER NEEDS" and "WIRING"). Until they
are added nothing calls this module, so no existing caller pays anything.

The words the doors raise (each read from its source):
  * sample weights (bindings/admitted_input_unpack.mojo:835 `admit_weights`, through `admit_weight_words`: every
    family of this lane that takes weights; bindings/admitted_family_door.mojo:470 `admit_family_weights` with
    allow_negative False: LinearSVC / LinearSVR), in that order: the shape (more than one column; a length other
    than X's rows), a NaN or an infinity, a negative weight, all zero. The values in ONE pass
    (core/admitted_weights.mojo `admitted_weight_status`, split over the host's cores), once per fit.
  * QNRegressor's y (bindings/member_qn_regressor_boundary_door.mojo:336 `admit_x(view, 1, "y", context)`, finite
    by default: core/admitted_input.mojo:322's words). The QN entry tests X itself (its status word) but never y.
Not here, because the member already refuses it in the door's words (no second scan): X's finiteness (the QN, x_linear
and solver entries' status words; LogisticRegression MEMBER_CAN_TEST_ROWS), a length mismatch, a single class,
ElasticNet's two-row floor, ARDRegression's two-sample rule; the classes of a numeric-label fit are encoded by core
(core/member_labels.mojo) before the member call.
"""
from core.admitted_weights import admitted_weight_status, WEIGHTS_NONFINITE, WEIGHTS_NEGATIVE, WEIGHTS_ALL_ZERO
from core.admitted_weights import WEIGHTS_WORDS_NONFINITE, WEIGHTS_WORDS_NEGATIVE, WEIGHTS_WORDS_ZERO, WEIGHTS_WORDS_RANK
from core.host_finite_scan import host_all_finite_f32
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32
from core.member_admit_words import member_value_error_finite
from core.member_families import (
    MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD, MEMBER_FAMILY_LINEAR_SVM,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The doors' words (bindings/admitted_family_door.mojo:73-75 FAMILY_*_WEIGHTS; core/admitted_input.mojo:372 and
#: core/admitted_f32_plan.mojo:194 for the admit_weights path: the same three texts).
#: (lane w1090c: the texts themselves are core/admitted_weights.mojo's, which weights admitted in a device slot say too)
comptime LINEAR_MODELS_NONFINITE_WEIGHTS: StaticString = WEIGHTS_WORDS_NONFINITE
comptime LINEAR_MODELS_NEGATIVE_WEIGHTS: StaticString = WEIGHTS_WORDS_NEGATIVE
comptime LINEAR_MODELS_ZERO_WEIGHTS: StaticString = WEIGHTS_WORDS_ZERO
#: The weights' shape, checked first (core/admitted_f32_plan.mojo:183, the doors' words).
comptime LINEAR_MODELS_WEIGHTS_RANK: StaticString = WEIGHTS_WORDS_RANK

# The kinds read here (each family's member file; repeated as numbers so this module does not import the members).
comptime _QN_REGRESSOR = 1        # glm/logistic_member.mojo kind 1 (core/qn_regressor_member.mojo)
comptime _LINEAR_SVR = 1          # glm/linear_svm_member.mojo LINEAR_SVM_MEMBER_SVR
comptime _SGD_PA_REGRESSOR = 1    # core/sgd_member.mojo SGD_MEMBER_PA_REGRESSOR (its fit takes no weights)
comptime _SGD_PA_CLASSIFIER = 4   # core/sgd_member.mojo SGD_MEMBER_PA_CLASSIFIER (its fit takes no weights)
comptime _XL_ARD = 5              # core/xlinear_member.mojo XL_MEMBER_ARD / LARS / LASSO_LARS: no weights
comptime _XL_LASSO_LARS = 7


# TOMBSTONE-NOTE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C30): `linear_models_host_estimator`
# (the kinds' class names) is gone: a state made by name carries its schema estimator (core/member_schema_state.mojo,
# one source: the JSON's "name"); recoverable at the parent of the commit that removed it.


def linear_models_host_admit(family: Int, kind: Int, fitting: Bool, x: MemberMatrix, y: MemberMatrix,
                             est: String) raises:
    """The X / y stage of a FIT (`fitting`) for the checks only a door makes: the finite y of QNRegressor and of LinearSVR
    (lane w1090c), whose QN entry tests X's words and never y's: a NaN target was fitted (one parallel scan of the
    float32 targets, once per fit of either). Every other check of this stage is the member's own (module note).
    Refused as the device test of a y in a slot refuses it (core/member_handed_y.mojo `handed_targets`; lane w1090d): the
    same words, and X's first where X is not finite either (X is scanned here on this refusal path alone)."""
    if not fitting:
        return
    if (((family == MEMBER_FAMILY_LOGISTIC and kind == _QN_REGRESSOR)
            or (family == MEMBER_FAMILY_LINEAR_SVM and kind == _LINEAR_SVR)) and y.dense_host(MEMBER_F32)):
        if not host_all_finite_f32(_F32P(unsafe_from_address=y.data), y.rows * y.cols):
            if x.dense_host(MEMBER_F32) and not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
                raise Error(member_value_error_finite(est, "X"))
            raise Error(member_value_error_finite(est, "y"))


def linear_models_weights_admit(weights: MemberMatrix, rows: Int) raises:
    """A fit's float32 sample weights as the doors admit them (`rows`: X's rows): first their shape (more than one
    column: "Sample weights must be 1D array or scalar"; another length: "sample_weight.shape == (k,), expected
    (n,)!", core/admitted_f32_plan.mojo:181 `admitted_weight_shape`, the words of both doors,
    bindings/admitted_family_door.mojo:448-450 too), then a NaN or an infinity, a negative weight, all zero, with
    the doors' words. The values in one pass split over the host's cores (`admitted_weight_status`); nothing for an
    absent view (the unweighted fit) or one of another dtype (the member refuses it in its words)."""
    if not weights.dense_host(MEMBER_F32):
        return
    if weights.cols != 1:
        raise Error(LINEAR_MODELS_WEIGHTS_RANK)
    if weights.rows != rows:
        raise Error("sample_weight.shape == (" + String(weights.rows) + ",), expected (" + String(rows) + ",)!")
    var status = admitted_weight_status[DType.float32](_F32P(unsafe_from_address=weights.data),
                                                        weights.rows * weights.cols, False)
    if status == WEIGHTS_NONFINITE:
        raise Error(LINEAR_MODELS_NONFINITE_WEIGHTS)
    if status == WEIGHTS_NEGATIVE:
        raise Error(LINEAR_MODELS_NEGATIVE_WEIGHTS)
    if status == WEIGHTS_ALL_ZERO:
        raise Error(LINEAR_MODELS_ZERO_WEIGHTS)


def linear_models_host_admit_weights(family: Int, kind: Int, weights: MemberMatrix, rows: Int) raises:
    """The sample weights' stage of a fit of `family` / `kind` (after X and y, as every door of this lane admits
    them; `rows`: X's rows). A kind whose fit takes no weights (PassiveAggressive*, ARDRegression, Lars, LassoLars)
    is left to its member, which refuses a given weight in its own words."""
    if family == MEMBER_FAMILY_SGD and (kind == _SGD_PA_REGRESSOR or kind == _SGD_PA_CLASSIFIER):
        return
    if family == MEMBER_FAMILY_XLINEAR and kind >= _XL_ARD and kind <= _XL_LASSO_LARS:
        return
    if (family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_XLINEAR or family == MEMBER_FAMILY_SGD
            or family == MEMBER_FAMILY_CD or family == MEMBER_FAMILY_LINEAR_SVM):
        linear_models_weights_admit(weights, rows)


# TOMBSTONE-NOTE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C18): `linear_models_schema_finish`
# (the four-family finish dispatcher) is gone: the generated table's `schema_finish` names logistic_schema_finish,
# linear_svm_schema_finish, sgd_schema_finish and xlinear_schema_finish directly (one source: each JSON's "finish");
# recoverable at the parent of the commit that removed it.
