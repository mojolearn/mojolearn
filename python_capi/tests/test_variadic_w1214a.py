# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A CALL OF SEVERAL ARRAYS SENDS AND ANSWERS (lane w1214a), over the real library: a Python list given to a function
of *args is its values, not its row numbers; a function of several results answers them; a list the reference takes as one
argument is one argument. Every number is worked by hand or a published constant, and differs from what the row numbers
0 .. n-1 would give. The numbers themselves are judged by the core's verify tests."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("kind", [list, tuple, np.array], ids=["list", "tuple", "array"])
def test_f_oneway_of_values(kind):
    # means 2 and 5, the whole 3.5: between 2 * 3 * 1.5^2 = 13.5 over 1, within 2 + 2 over 4; F(1, 4)'s tail is
    # 1 - x (1 + (1 - x^2) / 2) with x^2 = 13.5 / 17.5. (Row numbers: two equal samples, F = 0.)
    answer = ml.stats.f_oneway(kind([1, 2, 3]), kind([4, 5, 6]))
    assert float(answer.statistic) == pytest.approx(13.5, rel=1e-5)
    assert float(answer.pvalue) == pytest.approx(0.0213116, rel=1e-4)


@pytest.mark.parametrize("kind", [list, tuple, np.array], ids=["list", "tuple", "array"])
def test_kruskal_of_values(kind):
    # rank sums 25 and 30: 12 / 110 * (25^2 / 5 + 30^2 / 5) - 33 = 3 / 11. (Row numbers: every pair tied, H = 0.)
    answer = ml.stats.kruskal(kind([1, 3, 5, 7, 9]), kind([2, 4, 6, 8, 10]))
    assert float(answer.statistic) == pytest.approx(3.0 / 11.0, rel=1e-5)
    assert float(answer.pvalue) == pytest.approx(0.6015081, rel=1e-4)


def test_block_diag_of_lists_and_arrays():
    want = [[1.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
    assert np.asarray(ml.linalg.block_diag([[1.0, 2.0]], [[3.0]])).tolist() == want
    assert np.asarray(ml.linalg.block_diag(np.array([[1.0, 2.0]]), np.array([[3.0]]))).tolist() == want
    assert np.asarray(ml.linalg.block_diag([1.0, 2.0], 3.0)).tolist() == want  # (one row, and a number)


def test_obrientransform_of_lists():
    # n = 3, mean 4, sum of squares 8: ((n - 1.5) n d^2 - 8 / 2) / ((n - 1) (n - 2)) is 7 for d = 2 and -2 for d = 0
    first, second = ml.stats.obrientransform([2.0, 4.0, 6.0], [6.0, 4.0, 2.0])
    assert np.asarray(first).tolist() == pytest.approx([7.0, -2.0, 7.0])
    assert np.asarray(second).tolist() == pytest.approx([7.0, -2.0, 7.0])


def test_crosstab_of_lists():
    elements, count = ml.stats.contingency.crosstab([5, 7, 7], [1, 1, 2])
    assert [np.asarray(x).tolist() for x in elements] == [[5.0, 7.0], [1.0, 2.0]]
    assert np.asarray(count).tolist() == [[1, 0], [1, 1]]


def test_airy_answers_its_four_functions():
    # Ai(0) = 3^(-2/3) / Gamma(2/3), Ai'(0) = -3^(-1/3) / Gamma(1/3), Bi(0) = sqrt(3) Ai(0), Bi'(0) = -sqrt(3) Ai'(0)
    want = [0.3550280538878172, -0.2588194037928068, 0.6149266274460007, 0.4482883573538264]
    assert [float(x) for x in ml.special.airy(0.0)] == pytest.approx(want, rel=1e-12)
    held = tuple(np.zeros(1) for _ in range(4))
    ml.special.airy(np.array([0.0]), out=held)
    assert [float(x[0]) for x in held] == pytest.approx(want, rel=1e-12)


def test_one_argument_of_several_arrays_is_one_argument():
    square = [[True, False], [False, True]]
    crossed = [[False, True], [True, False]]
    assert float(ml.metrics.consensus_score((square, crossed), (crossed, square))) == 1.0
    for x in ([[0.0, 3.0, 3.0], [0.0, 0.0, 4.0]], (np.array([0.0, 3.0, 3.0]), np.array([0.0, 0.0, 4.0]))):
        answer = ml.interpolate.make_splprep(x, k=1)  # legs of 3 and 4: the middle point is at 3 / 7
        assert np.asarray(answer[3]).tolist() == pytest.approx([0.0, 3.0 / 7.0, 1.0])


def test_args_is_a_sequence_or_one_value(tmp_path):
    # x^2 - c with c = 4 has the root 2 between 0 and 3. SciPy's args: one value alone is a tuple of it, and an array's
    # items are its first axis'
    s = ml.ops.Session(record=False)
    x, c = s.full([1], 1.0), s.full([1], 1.0)
    s.capture(inputs=[x, c], outputs=[s.sub(s.mul(x, x), c)]).save(str(tmp_path / "square.prog"))
    f = ml.optimize.UserObjective(str(tmp_path / "square.prog"))
    for args in (4.0, np.float64(4.0), np.array(4.0), (4.0,), [4.0], (np.array([4.0]),), np.array([4.0])):
        found = ml.optimize.elementwise.find_root(f, (0.0, 3.0), args=args)
        assert np.asarray(found.x).ravel().tolist() == pytest.approx([2.0], abs=2e-15)
    with pytest.raises(ValueError, match="takes 2 numbers"):
        ml.optimize.elementwise.find_root(f, (0.0, 3.0), args=np.array([1.0, 4.0]))


def test_the_tensor_product_objects_are_made_and_called():
    knots = ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0])
    surface = ml.interpolate.NdBSpline(knots, np.array([[0.0, 1.0], [2.0, 3.0]]), 1)  # 2 x + y
    assert float(np.ravel(surface(np.array([[0.5, 0.25]])))[0]) == pytest.approx(1.25)
    flat = ml.interpolate.NdPPoly(np.array([[[[2.0]]]]), ([0.0, 1.0], [0.0, 1.0]))
    assert float(np.ravel(flat(np.array([[0.5, 0.5]])))[0]) == pytest.approx(2.0)


def test_get_support_answers_the_positions_as_an_array():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 2.0], [0.0, 3.0]])  # (y is the second column, so that one is kept)
    chosen = ml.RFE(ml.LinearRegression(), n_features_to_select=1).fit(X, X[:, 1])
    assert np.asarray(chosen.get_support()).tolist() == [False, True]
    assert np.asarray(chosen.get_support(indices=True)).tolist() == [1]


def test_rows_of_a_list_are_the_callers_own_objects():
    rows = ["a", "b", "c", "d"]
    train, test = ml.model_selection.train_test_split(rows, test_size=0.25, shuffle=False)
    assert train == ["a", "b", "c"] and test == ["d"]
    drawn = ml.utils.shuffle(rows, random_state=7)
    assert sorted(drawn) == rows and all(any(x is y for y in rows) for x in drawn)
