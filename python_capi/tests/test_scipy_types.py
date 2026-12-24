# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS OF scipy.stats' OWN TYPES (lane w805): make_distribution given a distribution in the place of its name, the type of
the quasi-Monte Carlo engines, FitError and the three warnings. Adapter glue only: which call is made and which class is
raised; what the core computes is its verify tests'. Each check is a function of what it checks, so its fault, the wrong
type or the wrong call, is given to it too."""
import types

import pytest

import mojolearn_capi as ml
from mojolearn_capi import _runtime as rt

LAWS = {"stats.gamma": (("a", "shape1"), ("loc", "loc"), ("scale", "scale"), ("device", "device"))}


class _Gamma(rt._Frozen):
    __slots__ = ()

    @staticmethod
    def _bind(a, loc=0, scale=1, device=None):
        """The held arguments."""


def _module(path):
    module = types.ModuleType("package." + path)
    module.__class__ = rt._FrozenModule
    module._frozen = type("frozen", (_Gamma,), {"__slots__": (), "dist": module})
    return module


def _maker(laws=LAWS):
    calls = []

    def make_distribution(dist, *shapes, **named):
        calls.append((dist, shapes, named))
        return "made"
    return rt._takes_frozen(make_distribution, "dist", "law", laws, "package"), calls


def check_calls(laws):
    """What make_distribution is called with for each form of the gamma distribution."""
    make, calls = _maker(laws)
    gamma = _module("stats.gamma")
    assert make("gamma", 2.0) == "made" and calls.pop() == ("gamma", (2.0,), {})
    assert make(gamma)(a=2.0) == "made" and calls.pop() == ("gamma", (), {"shape1": 2.0})
    assert make(gamma(2.0, scale=3.0)) == "made" and calls.pop() == ("gamma", (), {"shape1": 2.0, "scale": 3.0})
    assert make(dist=gamma(a=2.0, loc=1.0)) == "made" and calls.pop() == ("gamma", (), {"shape1": 2.0, "loc": 1.0})
    law = object.__new__(type("Law", (rt._FittedObject,), {"_stands_for": "law"}))
    assert make(law) is law and calls == []


def test_make_distribution_takes_a_distribution_itself():
    check_calls(LAWS)
    with pytest.raises(AssertionError):  # the fault: a shape sent as the shift
        check_calls({"stats.gamma": (("a", "loc"), ("loc", "loc"), ("scale", "scale"), ("device", "device"))})
    make, _ = _maker()
    with pytest.raises(TypeError, match="distributions of one variable"):
        make(_module("stats.dirichlet"))
    with pytest.raises(TypeError):  # the shapes stand in the frozen form
        make(_module("stats.gamma")(2.0), 3.0)
    with pytest.raises(TypeError):
        make(_module("stats.gamma"))(b=2.0)


def check_engine_type(engine, kinds, others):
    assert all(issubclass(k, engine) for k in kinds) and not any(issubclass(k, engine) for k in others)
    with pytest.raises(TypeError, match="no function of yours is called"):
        engine(2)
    with pytest.raises(TypeError, match="cannot subclass QMCEngine"):
        type("Own", (engine,), {})


def test_the_engines_are_of_the_type_qmcengine():
    qmc = ml.stats.qmc
    kinds = [qmc.Sobol, qmc.Halton, qmc.LatinHypercube, qmc.PoissonDisk, qmc.MultivariateNormalQMC, qmc.MultinomialQMC]
    others = [ml.RandomStream, dict]
    check_engine_type(qmc.QMCEngine, kinds, others)
    with pytest.raises(AssertionError):  # the fault: a type no engine is registered with
        check_engine_type(type("QMCEngine", (), {}), kinds, others)
    with pytest.raises(AssertionError):  # the fault: a type everything is an instance of
        check_engine_type(object, kinds, others)


def check_two_calls(result):
    """Twenty draws and then thirty are fifty, as SciPy's SobolResult.bootstrap adds to its `_bootstrap_result`."""
    whole = result().bootstrap(n_resamples=50)
    twice = result()
    first = twice.bootstrap(n_resamples=20)
    second = twice.bootstrap(n_resamples=30)
    for order in ("first_order", "total_order"):
        a, b, c = (getattr(r, order) for r in (first, second, whole))
        assert a.bootstrap_distribution.shape == (2, 20) and b.bootstrap_distribution.shape == (2, 50)
        assert (b.bootstrap_distribution[:, :20] == a.bootstrap_distribution).all()
        assert (b.bootstrap_distribution == c.bootstrap_distribution).all()
        assert (b.standard_error == c.standard_error).all()
        for end in ("low", "high"):  # (as text: an interval of a constant index is NaN in both)
            assert repr(getattr(b.confidence_interval, end).tolist()) == repr(getattr(c.confidence_interval, end).tolist())


def test_a_second_bootstrap_of_sobol_indices_adds_to_the_first():
    def result():
        return ml.stats.sobol_indices(func=None, n=4, f_A=[0.0, 2.0, 1.0, 5.0], f_B=[2.0, 0.0, 4.0, 1.0],
                                      f_AB=[[2.0, 1.0, 1.5, 4.0], [1.0, 2.0, 3.0, 2.0]])
    check_two_calls(result)

    class Forgets:
        """The fault: every call starts anew."""

        def bootstrap(self, **named):
            return result().bootstrap(**named)
    with pytest.raises(AssertionError):
        check_two_calls(Forgets)


def test_fit_error_and_the_warnings():
    error = rt._exception("FitError: Optimization failed")
    assert isinstance(error, ml.stats.FitError) and isinstance(error, RuntimeError) and str(error) == "Optimization failed"
    assert not isinstance(rt._exception("RuntimeError: Optimization failed"), ml.stats.FitError)
    for name in ("ConstantInputWarning", "NearConstantInputWarning"):
        assert issubclass(getattr(ml.stats, name), ml.stats.DegenerateDataWarning)
    assert issubclass(ml.stats.DegenerateDataWarning, RuntimeWarning)
