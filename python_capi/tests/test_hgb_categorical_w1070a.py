# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What Python hands the HistGradientBoosting pair for categorical_features that no case file has a form for: a
NumPy boolean mask (it must reach the core as a mask, never as the column indices 0 and 1) and a data frame's
categorical column under the default 'from_dtype' (pandas hands it by its codes and its categories; the core reads the
column's kind). The answers are worked by hand, in src/core/schema/verify_lanes.d/boosting_categorical_w1070.json:
thirty rows, ten of each category 0, 1, 2 with y = 0, 12, 3. The start is 5. As a categorical feature the split is
{1} against {0, 2}: predict is 1.5, 12, 1.5. As an ordered column it is 0 against {1, 2}: 0, 7.5, 7.5."""
import numpy as np
import pytest

import mojolearn_capi as mojolearn

C = np.repeat(np.array([0.0, 1.0, 2.0], dtype=np.float32), 10)
Y = np.repeat(np.array([0.0, 12.0, 3.0], dtype=np.float32), 10)
#: the columns (n, c): n is 0 in every row
X2 = np.stack([np.zeros(30, dtype=np.float32), C], axis=1)
ASK2 = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]], dtype=np.float32)
AS_SET = [1.5, 12.0, 1.5]
AS_ORDERED = [0.0, 7.5, 7.5]


def _model(**settings):
    return mojolearn.HistGradientBoostingRegressor(
        max_iter=1, learning_rate=1.0, max_leaf_nodes=2, min_samples_leaf=1, early_stopping=False, **settings)


def test_a_boolean_mask_is_a_mask():
    model = _model(categorical_features=np.array([False, True])).fit(X2, Y)
    assert np.allclose(model.predict(ASK2), AS_SET, atol=1e-4)
    assert list(model.is_categorical_) == [False, True]


def test_a_mask_without_a_set_flag_is_the_fit_without_the_parameter():
    model = _model(categorical_features=np.array([False, False])).fit(X2, Y)
    assert np.allclose(model.predict(ASK2), AS_ORDERED, atol=1e-4)
    assert model.is_categorical_ is None


def test_a_mask_of_another_length_is_refused_in_scikit_learns_words():
    with pytest.raises(ValueError, match=r"boolean mask must have shape \(n_features,\)"):
        _model(categorical_features=np.array([False, False, False])).fit(X2, Y)


def test_from_dtype_on_an_array_has_no_categorical_feature():
    model = _model().fit(C.reshape(30, 1), Y)
    assert np.allclose(model.predict(np.array([[0.0], [1.0], [2.0]], dtype=np.float32)), AS_ORDERED, atol=1e-4)
    assert model.is_categorical_ is None


def test_from_dtype_reads_a_frames_categorical_column():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"c": pd.Categorical(C.astype(int).tolist(), categories=[0, 1, 2])})
    model = _model().fit(frame, Y)
    ask = pd.DataFrame({"c": pd.Categorical([0, 1, 2], categories=[0, 1, 2])})
    assert np.allclose(model.predict(ask), AS_SET, atol=1e-4)
    assert list(model.is_categorical_) == [True]


def test_from_dtype_reads_an_arrow_dictionary_of_numbers():
    # a dictionary column is a categorical whatever its values are (scikit-learn reads the dtype): the numbers 0, 1, 2
    # are three categories, not an ordered column
    pa = pytest.importorskip("pyarrow")
    table = pa.table({"c": pa.array(C.astype(np.int64)).dictionary_encode()})
    model = _model().fit(table, Y)
    ask = pa.table({"c": pa.array(np.array([0, 1, 2], dtype=np.int64)).dictionary_encode()})
    assert np.allclose(model.predict(ask), AS_SET, atol=1e-4)
    assert list(model.is_categorical_) == [True]


def test_a_warm_fit_in_a_pipeline_reads_a_kept_missing_category_off_its_rows():
    # identity.w1070a.hgb-categorical-warm-missing-absent's two fits (its note works the answers), behind a first step
    # that hands its rows on unchanged: on a GPU library the boosting step is handed a device slot, and whether the
    # kept missing category is among the second fit's rows is read there
    nan = float("nan")
    first_x = np.array([0.0] * 10 + [1.0] * 10 + [2.0] * 10 + [nan] * 10, dtype=np.float32).reshape(40, 1)
    first_y = np.array([0.0] * 10 + [12.0] * 10 + [2.0] * 10 + [4.0] * 10, dtype=np.float32)
    second_x = np.array([0.0] * 20 + [2.0] * 10, dtype=np.float32).reshape(30, 1)
    second_y = np.array([5.0] * 20 + [-1.0] * 10, dtype=np.float32)
    boost = _model(categorical_features=[0], warm_start=True)
    pipe = mojolearn.Pipeline([("pass", mojolearn.StandardScaler(with_mean=False, with_std=False)), ("boost", boost)])
    pipe.fit(first_x, first_y)
    pipe.set_params(boost__max_iter=2)
    pipe.fit(second_x, second_y)
    ask = np.array([[0.0], [1.0], [2.0], [nan], [9.0]], dtype=np.float32)
    assert np.allclose(pipe.predict(ask), [5.0, 9.0, -1.0, 5.0, 5.0], atol=1e-4)


def test_from_dtype_leaves_a_frames_number_column_ordered():
    pd = pytest.importorskip("pandas")
    model = _model().fit(pd.DataFrame({"c": C}), Y)
    assert np.allclose(model.predict(pd.DataFrame({"c": [0.0, 1.0, 2.0]})), AS_ORDERED, atol=1e-4)
    assert model.is_categorical_ is None
