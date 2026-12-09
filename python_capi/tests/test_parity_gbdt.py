# SPDX-License-Identifier: Apache-2.0
"""GradientBoosting's `min_child_hessian` and `min_split_gain` at the Python boundary of the generated adapter: the
construction refusals (the core's words, src/gbdt/gbdt_schema.mojo gbdt_store R17 / R23), their exception class,
the accepted values kept as given, and the requested numeric mode kept.

Moved from the old package's tests (audit parity-tests E, 2026-12-09):
bindings/mojolearn/tests/test_min_child_hessian.py and test_min_split_gain.py at e8b04101e1^, with each test's
inputs and expected words as they were. The old tests of the binding's parameter-word tail (`_params(8, 2, 0)`) are
not moved: that tail was the old door's ABI (the core packs its own words, gbdt_schema.mojo `_put_words`).
The child-Hessian and split-gain numerics are the native checks src/checks/min_child_hessian_check.mojo and
src/checks/min_split_gain_check.mojo.

PARALLEL PLAN: every test constructs its own estimator; nothing is shared, so `pytest -n <cores>` splits them.
"""
import pytest

import mojolearn_capi as ml
from mojolearn_capi import core_text

np = pytest.importorskip("numpy")

_F32_MAX = float(np.finfo(np.float32).max)


def _model(**kwargs):
    options = dict(grow_policy="Lossguide", score_function="NewtonL2")
    options.update(kwargs)
    return ml.GradientBoosting(**options)


def _refused(make, words):
    with pytest.raises(Exception) as info:
        make()
    text = core_text(info.value)
    assert words in text, "expected %r in %r" % (words, text)
    return info.value


# ---- min_child_hessian (old test_min_child_hessian.py)

@pytest.mark.parametrize("value", [
    -1, -0.01, float("nan"), float("inf"), float("-inf"), True, np.bool_(False),
    "1", [1], 1 + 0j, 10**400,
    float(np.nextafter(_F32_MAX, np.inf)),
])
def test_invalid_child_hessian_refused(value):
    _refused(lambda: _model(min_child_hessian=value), "min_child_hessian")


def test_child_hessian_refusal_is_value_error():
    # the old package raised ValueError for every refusal above (pytest.raises(ValueError, match=...))
    e = _refused(lambda: _model(min_child_hessian=-1),
                 "min_child_hessian must be finite nonnegative and <= Float32.MAX_FINITE or None")
    assert isinstance(e, ValueError), "%s: %s" % (type(e).__name__, core_text(e))


@pytest.mark.parametrize("value", [
    0, np.int64(1), np.float32(0.5), np.float64(1.00000001), float(np.nextafter(0.0, 1.0)), _F32_MAX,
])
def test_child_hessian_bound_is_kept_as_given(value):
    model = _model(min_child_hessian=value)
    assert model.min_child_hessian == float(value)
    assert model.get_params()["min_child_hessian"] == float(value)


@pytest.mark.parametrize("policy", ["Depthwise", "Lossguide"])
@pytest.mark.parametrize("score", ["NewtonL2", "NewtonCosine"])
@pytest.mark.parametrize("loss", ["RMSE", "Logloss", "CrossEntropy"])
def test_supported_curvature_profiles(policy, score, loss):
    model = _model(grow_policy=policy, score_function=score, loss=loss, min_child_hessian=0.25)
    assert model.min_child_hessian == 0.25


@pytest.mark.parametrize("score", ["L2", "Cosine"])
def test_first_order_weights_are_not_hessians(score):
    _refused(lambda: _model(score_function=score, min_child_hessian=0), "NewtonL2 or NewtonCosine")


def test_symmetric_policy_refuses_child_hessian():
    _refused(lambda: _model(grow_policy="SymmetricTree", min_child_hessian=0), "Depthwise or Lossguide")


@pytest.mark.parametrize("loss", ["Poisson", "MAE", "MAPE"])
def test_unaudited_objective_curvature_refused(loss):
    _refused(lambda: _model(loss=loss, min_child_hessian=0),
             "RMSE, Logloss, CrossEntropy, lambdarank and rank_xendcg")


@pytest.mark.parametrize("weights", [None, [1.25, 2.5]])
@pytest.mark.parametrize("gain", [None, 2.125])
def test_child_hessian_with_class_weights_and_gain_constructs(weights, gain):
    # the public half of the old tail test: the three options construct together and read back as given
    model = _model(loss="Logloss", class_weights=weights, min_split_gain=gain, min_child_hessian=0.125)
    assert model.min_child_hessian == 0.125
    assert model.min_split_gain == gain
    explicit_off = _model(loss="Logloss", class_weights=weights, min_split_gain=gain, min_child_hessian=None)
    assert explicit_off.min_child_hessian is None


@pytest.mark.parametrize("mode", ["fast", "identical"])
def test_child_hessian_keeps_requested_numeric_mode(mode):
    model = _model(min_child_hessian=0.25, numeric_mode=mode)
    assert model.numeric_mode == mode


# ---- min_split_gain (old test_min_split_gain.py)

@pytest.mark.parametrize("value", [-1, -0.1, float("nan"), float("inf"), float("-inf"), True, "1", [1], 10**400])
def test_bad_gain_refused(value):
    _refused(lambda: ml.GradientBoosting(grow_policy="Lossguide", min_split_gain=value), "min_split_gain")


def test_gain_refusal_is_value_error():
    e = _refused(lambda: ml.GradientBoosting(grow_policy="Lossguide", min_split_gain=-1),
                 "min_split_gain must be finite and nonnegative or None")
    assert isinstance(e, ValueError), "%s: %s" % (type(e).__name__, core_text(e))


def test_symmetric_gain_refused():
    _refused(lambda: ml.GradientBoosting(min_split_gain=0), "Depthwise and Lossguide")


@pytest.mark.parametrize("policy", ["Depthwise", "Lossguide"])
@pytest.mark.parametrize("weights", [None, [1.25, 2.5]])
def test_gain_with_class_weights_constructs(policy, weights):
    model = ml.GradientBoosting(loss="Logloss", grow_policy=policy, class_weights=weights, min_split_gain=2.125)
    assert model.min_split_gain == 2.125


@pytest.mark.parametrize("value", [0, np.float32(0.5), np.float64(1e100)])
def test_finite_nonnegative_gain_accepted(value):
    model = ml.GradientBoosting(grow_policy="Depthwise", min_split_gain=value)
    assert model.min_split_gain == float(value)
