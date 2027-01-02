# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS PYTHON GETS BACK (audit w1215a): a scan over one state answers that state's one tensor, over a list a list; an
operation of the caller's own answers a tensor for each of its outputs; find_peaks answers SciPy's pair (peaks, properties). The
numbers are the core's, judged by its verify tests; those here are worked by hand to tell one form from another."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")


def test_a_scan_over_one_state_answers_one_tensor():
    one = np.zeros((1, 1), np.float32)
    steps = np.array([1.0, 2.0, 3.0], np.float32).reshape(3, 1, 1)
    with ml.ops.Session() as c:
        h, x = c.tensor(one), c.tensor(one)
        total = c.add(h, x)
        cell = c.capture(inputs=[h, x], outputs=[total, total])  # the running sum, and what it was at each step
        with ml.ops.Session(record=True) as s:
            sums, last = s.scan(cell, s.tensor(steps), s.tensor(one))
            assert s.numpy(sums).ravel().tolist() == [1.0, 3.0, 6.0]
            assert s.numpy(last).ravel().tolist() == [6.0]
            _, states = s.scan(cell, s.tensor(steps), [s.tensor(one)])
            assert type(states) is list and s.numpy(states[0]).ravel().tolist() == [6.0]


def test_an_operation_of_your_own_answers_a_list():
    zero = np.zeros(2, np.float32)
    with ml.ops.Session() as c:
        x, g = c.tensor(zero), c.tensor(zero)
        forward = c.capture(inputs=[x], outputs=[c.scale(x, 2.0)])
        backward = c.capture(inputs=[g], outputs=[c.scale(g, 2.0)])
        with ml.ops.Session(record=True) as s:
            answer = s.custom(s.custom_op(forward, backward), s.tensor(np.array([1.0, 3.0], np.float32)))
            assert type(answer) is list and len(answer) == 1
            assert s.numpy(answer[0]).tolist() == [2.0, 6.0]


@pytest.mark.parametrize("shape", [(), (2,), (2, 1), (1, 2, 1)])
def test_a_number_beside_a_tensor_keeps_its_shape(shape):
    """Lane w1451, as PyTorch: for every rank, on either side, in every operator. The tensor holds 3 (and 5)."""
    with ml.ops.Session() as s:
        x = s.tensor(np.array([3.0, 5.0], np.float32).reshape(shape)) if shape else s.tensor(np.array([3.0], np.float32)).sum()
        assert x.shape == shape
        first = lambda t: float(np.asarray(s.numpy(t)).ravel()[0])  # noqa: E731
        for answer, value in ((x + 1, 4.0), (1 + x, 4.0), (x - 1.0, 2.0), (1.0 - x, -2.0), (x * 2.0, 6.0), (2 * x, 6.0),
                              (x / 2, 1.5), (6.0 / x, 2.0), (x // 2, 1.0), (7 // x, 2.0), (x ** 2, 9.0), (2.0 ** x, 8.0),
                              (x < 4, 1.0), (x <= 3, 1.0), (x > 3, 0.0), (x >= 4, 0.0), (4 > x, 1.0), (x.eq(3), 1.0),
                              (np.float64(2.0) * x, 6.0), (np.float32(1.0) - x, -2.0)):
            assert type(answer) is ml.ops.Tensor and answer.shape == shape, (value, answer.shape)
            assert first(answer) == pytest.approx(value, abs=1e-5)
        kept = y = x
        y *= 2.0
        y += 1.0
        assert y.shape == shape and first(y) == 7.0 and first(kept) == 3.0  # (a new tensor under the name)
        for refused in (lambda: x @ 2.0, lambda: 2.0 @ x, lambda: x % 2):
            with pytest.raises(TypeError):
                refused()


def test_a_tensor_of_one_element_is_the_truth_value_it_holds():
    with ml.ops.Session() as s:
        x = s.tensor(np.array([3.0, 5.0], np.float32))
        assert bool(x.sum() < 9) is True and bool(x.sum() < 8) is False
        with pytest.raises(Exception, match="a tensor of one value"):
            bool(x < 4)
        assert x == x and x in [x] and len({x, x}) == 1  # (== and hash are the handle's)


def test_numbers_and_slices_join():
    with ml.ops.Session() as s:
        y = s.tensor(np.array([3.0, 5.0], np.float32))
        joined = s.cat([y[1:2] * 2.0, -9.81 + 0.0 * y[0:1]], 0)
        assert joined.shape == (2,) and np.asarray(s.numpy(joined)).tolist() == pytest.approx([10.0, -9.81])


def test_a_design_from_a_program_takes_no_derivatives(tmp_path):
    """Lane w1451: jac may be left out, as fisher_information's: the values 1 p, 3 p and 2 p tell of p by their slopes, 3 the most."""
    with ml.ops.Session() as s:
        p = s.tensor(np.array([0.5], np.float32))
        s.capture([p], [s.cat([1.0 * p, 3.0 * p, 2.0 * p], 0)]).save(str(tmp_path / "seen.prog"))
    f = ml.optimize.UserObjective(str(tmp_path / "seen.prog"))
    best = ml.sensitivity.design.select(k=1, func=f, x=[0.5])
    assert np.asarray(best["indices"]).tolist() == [1]
    with pytest.raises(ValueError, match="give k, how many measurements to take"):
        ml.sensitivity.design.select(func=f, x=[0.5])


def test_an_output_absent_for_these_values_is_not_read():
    """make_multilabel_classification answers Y as a matrix, dense or sparse, or as lists: two things each time, never the parts of
    one that is absent. (A mean of 100000 labels where there are two classes: every sample has both.)"""
    ask = dict(n_samples=3, n_features=1, n_classes=2, n_labels=100000, random_state=0)
    make = ml.datasets.make_multilabel_classification
    for sparse in (False, True):
        X, Y = make(return_indicator=False, sparse=sparse, **ask)
        assert [np.asarray(row).tolist() for row in Y] == [[0, 1]] * 3 and tuple(X.shape) == (3, 1)
        X, Y = make(sparse=sparse, **ask)
        assert np.asarray(Y).tolist() == [[1, 1]] * 3 and tuple(X.shape) == (3, 1)
        X, Y = make(return_indicator="sparse", sparse=sparse, **ask)
        assert Y.shape == (3, 2) and np.asarray(Y.indptr).tolist() == [0, 2, 4, 6]
        assert np.asarray(Y.indices).tolist() == [0, 1] * 3 and np.asarray(Y.data).tolist() == [1] * 6


def test_find_peaks_answers_peaks_and_properties():
    x = [0.0, 1.0, 0.0, 3.0, 0.0]
    peaks, properties = ml.signal.find_peaks(x)
    assert np.asarray(peaks).tolist() == [1, 3] and properties == {}
    peaks, properties = ml.signal.find_peaks(x, height=2)
    assert np.asarray(peaks).tolist() == [3] and sorted(properties) == ["peak_heights"]
    assert np.asarray(properties["peak_heights"]).tolist() == [3.0]
