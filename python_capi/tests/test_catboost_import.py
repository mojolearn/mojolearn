# SPDX-License-Identifier: Apache-2.0
"""The Python adapter's mixed numeric and UTF-8 inputs to the C tree-model importer."""
from pathlib import Path

import numpy as np
import pytest

import mojolearn_capi as ml


MODELS = Path(__file__).resolve().parents[2] / "src/checks/oracle_fixtures/catboost_import"


def test_catboost_path_and_text_with_mixed_features():
    path = MODELS / "onehot.json"
    rows = [[0, "rouge"], [0, "blå"], [1, "緑"], [0, "new"]]
    matrix = np.array(rows, dtype=object)
    with ml.ImportedTreeModel(model_file=str(path)) as from_path, ml.ImportedTreeModel(
        model_str=path.read_text(), format="catboost"
    ) as from_text:
        assert from_path.format_ == from_text.format_ == "catboost"
        assert from_path.n_features_in_ == matrix.shape[1]
        margins = from_path.predict(rows, output_margin=True)
        leaves = from_text.predict(matrix, pred_leaf=True)
        assert margins.shape == (len(rows),)
        assert leaves.shape == (len(rows), from_text.n_trees_)
        strict = from_path.predict(rows, output_margin=True, strict_shape=True)
        assert strict.shape == (len(rows), 1)
        np.testing.assert_array_equal(strict[:, 0], margins)
        assert margins.dtype == np.float32
        assert leaves.dtype == np.int32
        np.testing.assert_array_equal(from_path.predict(rows, pred_leaf=True), leaves)
        np.testing.assert_array_equal(from_text.predict(matrix, output_margin=True), margins)


@pytest.mark.parametrize("model_format", ["auto", "catboost"])
def test_catboost_malformed_json_reaches_python_as_value_error(model_format):
    with pytest.raises(ValueError):
        ml.ImportedTreeModel(model_str='{"features_info":{', format=model_format)


def test_multiclass_catboost_returns_one_leaf_per_tree_and_one_score_per_class():
    rows = np.array([[-2], [0], [4]], dtype=np.float32)
    with ml.ImportedTreeModel(model_file=str(MODELS / "multiclass.json")) as model:
        assert model.n_classes_ == 3
        assert model.n_trees_ == 2
        assert model.predict(rows, pred_leaf=True).shape == (3, 2)
        assert model.predict(rows, output_margin=True).shape == (3, 3)
        proba = model.predict(rows)
        assert proba.shape == (3, 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=2e-6)
