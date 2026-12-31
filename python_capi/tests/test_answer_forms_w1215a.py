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
