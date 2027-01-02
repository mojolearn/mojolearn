# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN OBJECT OF mojolearn.dmd HANDS ON (lane S10ea), over the real library: the dtype of its constructor to its fit and to every
method and property after it. Every number is worked by hand; the numbers themselves are judged by the core's verify tests
(identity.s10e.dmd-float64-rank-two makes the same calls)."""
import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")

#: 0.1 halves and 0.3 is quartered a step: the map diag(1/2, 1/4)
SNAPSHOTS = np.array([[0.1, 0.05, 0.025, 0.0125], [0.3, 0.075, 0.01875, 0.0046875]])


def test_an_object_of_float64_answers_float64():
    model = ml.dmd.DMD(svd_rank=2, sorted_eigs="abs", dtype="float64").fit(SNAPSHOTS)
    eigs = np.asarray(model.eigs)
    assert eigs.dtype == np.complex128 and np.asarray(model.modes).dtype == np.complex128
    assert np.abs(eigs - [0.25, 0.5]).max() < 3e-13  # (float32's rounding of 0.3 alone is 1e-8)
    ahead = np.asarray(model.forecast(np.array([4.0])))
    assert ahead.dtype == np.complex128
    assert np.abs(ahead - [[0.1 / 16.0], [0.3 / 256.0]]).max() < 5e-14
    again = np.asarray(model.reconstructed_data)
    assert again.dtype == np.complex128 and np.abs(again - SNAPSHOTS).max() < 1e-13
    # log(1/4) and log(1/2)
    assert np.abs(np.asarray(model.growth_rate) - [-1.3862943611198906, -0.6931471805599453]).max() < 3e-12


def test_an_object_by_default_answers_float32():
    model = ml.dmd.DMD(svd_rank=2, sorted_eigs="abs").fit(SNAPSHOTS)
    eigs = np.asarray(model.eigs)
    assert eigs.dtype == np.complex64
    assert np.abs(eigs - [0.25, 0.5]).max() < 1e-4


def test_an_object_of_another_word_is_refused():
    with pytest.raises(ValueError, match="is not one of None, 'float32' and 'float64'"):
        ml.dmd.DMD(dtype="float16").fit(SNAPSHOTS)
