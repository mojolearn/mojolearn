# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What Python hands over for a data frame, and for a fitted estimator of the caller's own, given to an estimator of a Session
(lane w907a, 2026-12-25). The answers are worked by hand."""
import numpy as np
import pytest

import mojolearn_capi as ml
from mojolearn_capi import _runtime as rt

pd = pytest.importorskip("pandas")


def test_a_frame_of_numbers_is_its_matrix_and_names():
    x = pd.DataFrame({"age": [0.0, 4.0], "height": [4, 6]})
    given = rt._frame_given(x)
    assert given["@table"] == ["age", "height"] and given["@array"] is x


def test_a_frame_of_numbers_without_text_names_is_as_it_was():
    x = pd.DataFrame([[0.0, 4.0], [4.0, 6.0]])
    assert rt._frame_given(x) is x


def test_a_frame_with_texts_goes_by_its_columns():
    x = pd.DataFrame({"town": ["b", None], "size": [1, 2]})
    given = rt._frame_given(x)
    assert given["@table"] == ["town", "size"]
    assert given["@columns"][0] == ["b", None] and given["@columns"][1].tolist() == [1, 2]


def test_a_frame_with_texts_and_other_names_has_none():
    given = rt._frame_given(pd.DataFrame({0: ["b", "a"], 1: [1.0, 2.0]}))
    assert given["@table"] is None and len(given["@columns"]) == 2


def test_two_columns_of_one_name():
    x = pd.DataFrame([["b", 1.0], ["a", 2.0]], columns=["v", "v"])
    given = rt._frame_given(x)
    assert given["@table"] == ["v", "v"] and given["@columns"][1].tolist() == [1.0, 2.0]


def test_numbers_of_a_category_are_numbers():
    x = pd.DataFrame({"a": pd.Categorical([3, 1]), "b": ["u", "v"]})
    assert rt._frame_given(x)["@columns"][0].tolist() == [3, 1]


def test_a_frame_with_a_date_is_as_it_was():
    x = pd.DataFrame({"when": pd.to_datetime(["2026-01-01"]), "b": ["u"]})
    assert rt._frame_given(x) is x


def test_the_callers_own_fitted_estimator_keeps_its_fit():
    """The line through (1, 2) and (2, 4) is 2 x; a FrozenEstimator fits nothing, so 3 is 6."""
    line = ml.LinearRegression().fit(np.array([[1.0], [2.0]], np.float32), np.array([2.0, 4.0], np.float32))
    s = ml.Session(record=False)
    frozen = s.FrozenEstimator(line)
    frozen.fit(np.array([[1.0], [2.0]], np.float32), np.array([0.0, 0.0], np.float32))
    z = s.numpy(frozen.predict(np.array([[3.0]], np.float32)))
    assert np.allclose(z, [6.0], atol=1e-5)
