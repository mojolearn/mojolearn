# SPDX-License-Identifier: Apache-2.0
# The coordinate-descent pair's (Lasso, ElasticNet;
# python/mojolearn/_solver_impl.py) own refusals, word for word
# (`_xl_cd_validate`, the refusal constants) and the explicit host class's
# words and prediction. Fit and predict are UNPACK -> member_call -> PACK over
# the Cd member: providers/python/member_cd_boundary_door.mojo
# `xl_cd_public_fit` / `xl_cd_public_predict` (lane typed-core-L1, wave 4).
from std.python import Python, PythonObject
from bindings.x_linear_common_unpack import (
    _b, _truth, _repr, _str, _gt, _lt, _eq, _isinstance, _name, _xl_join,
)
from bindings.py_balanced import py_call, py_contains
from bindings.py_typed_call import py_call_typed
from bindings.admitted_input_unpack import admit_f32
from bindings.x_linear_keys_unpack import x_linear_keys
from bindings.py_balanced import py_item

# ElasticNet / Lasso refusals by name, word for word.
comptime _CD_COPY_X = "mojolearn ElasticNet: copy_X=False is refused. The design crosses to the device as a copy and the caller's array is never written (DEVIATION 880); there is no in-place arm to select"
comptime _CD_POSITIVE = "mojolearn ElasticNet: positive=True is not supported (cuML raises UnsupportedOnGPU for it too, elastic_net.py:143)"
comptime _CD_PRECOMPUTE = "mojolearn ElasticNet: precompute is not supported (cuML raises UnsupportedOnGPU for it too, elastic_net.py:149)"
comptime _CD_QN = "mojolearn ElasticNet: solver='qn' is not implemented. cuML's solver='auto' picks 'qn' only for SPARSE input (elastic_net.py:243-244), and 'qn' under an l1 penalty is OWL-QN (min_owlqn, qn_solvers.cuh), which glm/NOT_IMPLEMENTED.tsv lists as not implemented. solver='cd' (cuML's 'auto' for dense input) is the implemented arm; see solver/NOT_IMPLEMENTED.tsv"
comptime _CD_RANDOM = "mojolearn ElasticNet: selection='random' is REFUSED BY NAME. cuML seeds std::mt19937(0) and shuffles the coordinate order with std::shuffle each epoch (cd.cuh:198-199, :222), and the C++ standard does not specify std::shuffle's algorithm, so their permutation is a function of the toolchain rather than of the seed and cannot be gated bitwise or certified across vendors. An exact implementation is DEVIATION 611, reserved and not spent; see solver/NOT_IMPLEMENTED.tsv"
comptime _CD_SPARSE = "mojolearn ElasticNet: sparse X is refused. cdFit is dense only; cuML routes sparse input to solver='qn' and raises for solver='cd' (elastic_net.py:265-269), and 'qn' is not implemented"
comptime _CD_WARM = "mojolearn ElasticNet: warm_start=True is not supported (cuML raises UnsupportedOnGPU for it too, elastic_net.py:146). cdFit reads coef as its starting point and solver/estimator.mojo zeroes it on every fit"


def _xl_cd_validate(fields: PythonObject, context: PythonObject) raises:
    """ElasticNet._validate_params: cuML's guards first, in their order and
    with their messages, then this implementation's refusals by name."""
    var nk = x_linear_keys()
    var alpha = py_item(fields, nk[].k_alpha)
    var l1_ratio = py_item(fields, nk[].k_l1_ratio)
    var solver = py_item(fields, nk[].k_solver)
    var selection = py_item(fields, nk[].k_selection)
    if _lt(alpha, PythonObject(0.0)):
        raise Error("Expected alpha >= 0, got " + _str(alpha))
    if not py_contains(py_item(context, nk[].k_cd_selection), selection):
        raise Error("selection " + _repr(selection) + " is not supported")
    if _lt(l1_ratio, PythonObject(0.0)) or _gt(l1_ratio, PythonObject(1.0)):
        raise Error("Expected 0.0 <= l1_ratio <= 1.0, got " + _str(l1_ratio))
    if not py_contains(Python.tuple("auto", "cd", "qn"), solver):
        raise Error("solver=" + _repr(solver) + " is not supported")
    if _eq(solver, PythonObject("qn")):
        raise Error("NotImplementedError: " + _CD_QN)
    if _eq(selection, PythonObject("random")):
        raise Error("NotImplementedError: " + _CD_RANDOM)
    if _truth(py_item(fields, nk[].k_positive)):
        raise Error("NotImplementedError: " + _CD_POSITIVE)
    if _truth(py_item(fields, nk[].k_warm_start)):
        raise Error("NotImplementedError: " + _CD_WARM)
    if not (py_item(fields, nk[].k_precompute) is PythonObject(False)):
        raise Error("NotImplementedError: " + _CD_PRECOMPUTE)
    if not _truth(py_item(fields, nk[].k_copy_X)):
        raise Error("NotImplementedError: " + _CD_COPY_X)
    var rs = py_item(fields, nk[].k_random_state)
    var b = _b()
    if rs is not None and (_isinstance(rs, b.bool) or not (_isinstance(rs, b.int)
                                                           or Bool(py=py_call(b.hasattr, rs, PythonObject("randint")))
                                                           or Bool(py=py_call(b.hasattr, rs, PythonObject("integers"))))):
        raise Error("random_state=" + _repr(rs) + ": None, an int or a numpy random state")


def xl_cd_host_fit_words(model: PythonObject) raises -> String:
    """The fit refusal of an explicit host class (HostLasso, HostElasticNet:
    it predicts a saved model only), in one place: the fit door below and
    the member admission (providers/python/member_cd_boundary_door.mojo,
    lane mf-lin6) raise it."""
    return ("ImportError: mojolearn: no CPU implementation of the " + _name(model)
            + " fit on the host class; the host model predicts a saved model only")


# TOMBSTONE (lane typed-core-L1, wave 4, 2026-12-04): `XlCdFit`, `XlCdPredict`,
# `xl_cd_fit_unpack` and `xl_cd_predict_unpack` are deleted: ElasticNet /
# Lasso fit and predict are UNPACK -> member_call -> PACK over the Cd member
# (providers/python/member_cd_boundary_door.mojo `xl_cd_public_fit`,
# `xl_cd_public_predict`: the same admissions and refusals in the same
# order). Code recoverable at a360e990f9.


def xl_cd_host_prediction_unpack(model: PythonObject, source: PythonObject,
                                 context: PythonObject) raises -> PythonObject:
    """The prediction an explicit host class scores: its own native host
    entry (`host_infer_predict`) over X, as one float32 vector."""
    var nk = x_linear_keys()
    var host = py_item(context, nk[].k_cd_host_predict)
    var published = py_call_typed(host[0], model, PythonObject("host_infer_predict"), Python.tuple(source), host[1])
    var cast = admit_f32(published, 1, "predictions", context, finite=False)
    var prediction = _xl_join(cast.address, cast.rows, 0, 0, context)
    _ = cast^
    return prediction
