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


def test_find_peaks_answers_peaks_and_properties():
    x = [0.0, 1.0, 0.0, 3.0, 0.0]
    peaks, properties = ml.signal.find_peaks(x)
    assert np.asarray(peaks).tolist() == [1, 3] and properties == {}
    peaks, properties = ml.signal.find_peaks(x, height=2)
    assert np.asarray(peaks).tolist() == [3] and sorted(properties) == ["peak_heights"]
    assert np.asarray(properties["peak_heights"]).tolist() == [3.0]
