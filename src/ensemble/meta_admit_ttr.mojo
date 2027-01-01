# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION OF TRANSFORMEDTARGETREGRESSOR, BY NAME (lane w25-pipeline, 2026-12-12): scikit-learn's
TransformedTargetRegressor(regressor=None, *, transformer=None, func=None, inverse_func=None, check_inverse=True) made
by the C library from its checked named values (ensemble/meta_admit_named.mojo), the regressor (None: the schema's
default LinearRegression(), scikit-learn's) and the transformer cloned here. The plan: THE TRANSFORMED-TARGET KIND's
words (ensemble/meta_ttr_run.mojo: transformer given, check_inverse), the regressor's plan then the transformer's.

THE CHECKS, scikit-learn's `_fit_transformer` in its order and words, raised by the FIT first (`meta_plan_refuse`):
a transformer together with func or inverse_func; func without inverse_func; then func / inverse_func themselves
(Python callables: no Python runs in the core; refused in words that name the native alternative, a transformer).
A regressor or transformer handle the clone refuses: at construction, in the C library's words.

SECOND BINARY: compiled into the C library only; no state of its own. Cost: once per construction (two clones at
most); nothing per fit, call or row.
"""
from core.abi.abi_core import (
    MemberPlan, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema import schema_given
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_INT,
)
from core.meta_words import MetaNested, META_TTR
from ensemble.meta_admit import meta_admit_cap, meta_numbered
from ensemble.meta_admit_vote import _admitted, _refused, _clone, _clone_default, _final, _handle, _of_type
from model_selection.msel_split_spec_run import MselSplitSpec

comptime _TTR_CALLABLE = (
    "NotImplementedError: mojolearn core: TransformedTargetRegressor's func and inverse_func are Python callables, "
    "which do not run in the core; give the target transform as a transformer (transformer=...) instead"
)


def meta_admit_ttr_serves(e: SchemaEstimator) -> Bool:
    """Whether this admission serves `e`: TransformedTargetRegressor (family ENSEMBLE, kind 21)."""
    return e.family == MEMBER_FAMILY_ENSEMBLE and e.kind == META_TTR


def _truthy(v: SchemaValue) -> Bool:
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_BOOL or v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    return True


def meta_admit_ttr(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                   mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of a TransformedTargetRegressor (module note). Once per construction."""
    var given = schema_given(e, keys, values)
    var cap = meta_admit_cap(-1)
    var made = List[MetaNested]()
    var transformer = _final(e, given, "transformer")
    var func = _final(e, given, "func")
    var inverse = _final(e, given, "inverse_func")
    var has_transformer = transformer.kind == SCHEMA_VALUE_ESTIMATOR
    var has_func = func.kind != SCHEMA_VALUE_NONE
    var has_inverse = inverse.kind != SCHEMA_VALUE_NONE
    if has_transformer and (has_func or has_inverse):
        return _refused(META_TTR, cap, String("ValueError: 'transformer' and functions 'func'/'inverse_func' cannot "
                        + "both be set."), made, nested)
    if not has_transformer and has_func and not has_inverse:
        return _refused(META_TTR, cap, String("ValueError: When 'func' is provided, 'inverse_func' must also be "
                        + "provided. If 'inverse_func' is not provided, it is assumed to be the identity function."),
                        made, nested)
    if has_func or has_inverse:
        return _refused(META_TTR, cap, String(_TTR_CALLABLE), made, nested)
    var regressor = _final(e, given, "regressor")
    if regressor.kind == SCHEMA_VALUE_ESTIMATOR:
        _clone(_handle(regressor), made)
    else:
        _clone_default(e, "regressor", made)
    if not made[0].has(MEMBER_CAN_FIT | MEMBER_CAN_PREDICT):
        var t = made[0].name.copy()
        return _refused(META_TTR, cap, "AttributeError: '" + t + "' object has no attribute 'predict'", made, nested)
    if _of_type(made[0], True):
        # a classifier is handed the transformed y as any regressor is (compose/_target.py), and its labels are inverted
        var unread = meta_numbered(made, 0)
        if unread.byte_length() > 0:
            return _refused(META_TTR, cap, unread^, made, nested)
    if has_transformer:
        _clone(_handle(transformer), made)
        if not made[1].has(MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_INVERSE_TRANSFORM):
            var t = made[1].name.copy()
            return _refused(META_TTR, cap, "AttributeError: '" + t + "' object has no attribute 'inverse_transform'",
                            made, nested)
    var words: List[Float64] = [1.0 if has_transformer else 0.0,
                                1.0 if _truthy(_final(e, given, "check_inverse")) else 0.0]
    return _admitted(META_TTR, 0.0, 0, cap, made, List[Float64](), List[Int](), words^, String(""), nested,
                     MselSplitSpec())
