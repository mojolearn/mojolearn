# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASSES OF mojolearn.manifoldopt AS PYTHON OBJECTS (lane w1312), in Pymanopt's forms: each manifold's class is made and its methods called, Product
takes a list, Problem holds a cost over a manifold and an optimizer's run takes it. The numbers are the core's, judged by its verify tests
(src/core/schema/verify_lanes.d/manifoldopt_w1300.json, manifoldopt_w1312.json); those here are worked by hand to tell one class from another."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

# class, its arguments, its dimension by hand
MANIFOLDS = [
    ("Euclidean", (3,), 3),
    ("Positive", (2, 2), 4),
    ("Sphere", (3,), 2),
    ("Oblique", (3, 2), 4),
    ("Stiefel", (3, 2), 3),
    ("Grassmann", (4, 2), 4),
    ("SpecialOrthogonalGroup", (3,), 3),
    ("UnitaryGroup", (2,), 4),
    ("SymmetricPositiveDefinite", (2,), 3),
    ("PSDFixedRank", (3, 2), 5),
    ("Elliptope", (3, 2), 2),
    ("FixedRankEmbedded", (3, 2, 1), 4),
]


@pytest.fixture
def cost(tmp_path):
    """a1 x1^2 + a2 x2^2, x the point and a the args."""
    s = ml.ops.Session(record=False)
    x, a = s.full([2], 0.0), s.full([2], 0.0)
    s.capture(inputs=[x, a], outputs=[s.sum(s.mul(s.mul(x, x), a))]).save(str(tmp_path / "cost.prog"))
    return ml.optimize.UserObjective(str(tmp_path / "cost.prog"))


@pytest.mark.parametrize("name, arguments, dimension", MANIFOLDS)
def test_a_manifold_is_made_and_its_methods_are_called(name, arguments, dimension):
    m = getattr(ml.manifoldopt, name)(*arguments)
    assert int(m.dim) == dimension and float(m.typical_dist) > 0.0
    x = m.random_point(random_state=1)
    u = m.random_tangent_vector(x, random_state=2)
    assert float(np.ravel(m.norm(x, u))[0]) == pytest.approx(1.0, abs=1e-12)
    assert np.shape(m.retraction(x, u)) == np.shape(x)


def test_a_product_takes_a_list_of_manifolds():
    o = ml.manifoldopt
    m = o.Product([o.Sphere(3), o.Stiefel(4, 2), o.Euclidean(2)])
    assert int(m.dim) == 2 + 5 + 2
    assert int(o.Product([m, o.Sphere(2)]).dim) == 10
    assert np.shape(m.random_point(random_state=1)) == (3 + 8 + 2,)


def test_a_problem_has_the_derivatives_of_its_cost(cost):
    p = ml.manifoldopt.Problem(ml.manifoldopt.Sphere(2), cost, args=[1.0, 2.0])
    # 2 a x = (1.2, 3.2) at (0.6, 0.8), less 3.28 times the point; the second derivative along the circle is -0.56
    assert np.allclose(p.riemannian_gradient([0.6, 0.8]), [-0.768, 0.576], atol=1e-13)
    assert np.allclose(p.riemannian_hessian([0.6, 0.8], [-0.8, 0.6]), [0.448, -0.336], atol=1e-13)


@pytest.mark.parametrize("name, settings, near", [
    ("SteepestDescent", {}, 1e-10), ("ConjugateGradient", {"beta_rule": "PolakRibiere"}, 1e-10), ("TrustRegions", {}, 1e-11),
    ("ParticleSwarm", {"max_iterations": 40}, 0.2), ("NelderMead", {"max_iterations": 40}, 0.2)])
def test_an_optimizer_runs_a_problem(cost, name, settings, near):
    o = ml.manifoldopt
    found = getattr(o, name)(**settings).run(o.Problem(o.Sphere(2), cost, args=[3.0, 1.0]), [0.6, 0.8])
    assert float(np.ravel(found.cost)[0]) == pytest.approx(1.0, abs=near)  # (the smaller of the two weights)
    assert np.shape(found.point) == (2,)
    assert isinstance(found.stopping_criterion, str) and found.stopping_criterion


def test_the_settings_stand_in_pymanopt_order(cost):
    o = ml.manifoldopt
    found = o.SteepestDescent("backtracking", None, 1).run(o.Problem(o.Sphere(2), cost, args=[3.0, 1.0]), [0.6, 0.8])
    # one step of length 1 along the circle's tangent: past the minimum, to the cost 1.04
    assert found.stopping_criterion == "max_iterations was reached" and float(found.step_size) == pytest.approx(1.0, abs=1e-12)
    assert float(found.cost) == pytest.approx(1.04, abs=1e-12)
    with pytest.raises(TypeError):
        o.Positive(2)


def test_an_optimizer_without_a_problem_is_refused_in_words():
    with pytest.raises(TypeError, match="problem"):
        ml.manifoldopt.SteepestDescent().run(None)
