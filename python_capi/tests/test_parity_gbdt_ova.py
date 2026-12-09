# SPDX-License-Identifier: Apache-2.0
"""Parity audit E (chunk 3): GradientBoosting with loss='MultiClassOneVsAll' at the Python boundary, as the old
test_multiclass_ova_surface.py checked it (bindings/mojolearn/tests/ at e8b04101e1^): save / load keeps the loss,
the identical mode and the answers bit for bit; unsafe labels are refused; the loss stays symmetric-tree only. The
dimensions, the sigmoid link, the argmax and the sample-weight effect are checked natively
(src/checks/native_tests/gbdt_ova_link.mojo). The old n_classes_ / approx_dim_ attributes are not served by this
package (python_capi/mojolearn_capi/_generated_estimators.py GradientBoosting._ATTRIBUTE_NAMES), so the class count
is read from predict_proba's width.

(test_parity_gbdt.py belongs to another family audit; this file is the OVA rows only.)

PARALLEL PLAN: independent tests (own estimators; the save test writes only under its own tmp_path):
`pytest -n <cores>`."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _ova(classes, **fit_kw):
    X = np.random.default_rng(0).random((30, 2), dtype=np.float32)
    y = np.arange(30) % classes
    model = ml.GradientBoosting(loss="MultiClassOneVsAll", n_estimators=3, max_depth=2, bootstrap_type="No",
                                random_strength=0.0, class_weights=[float(k + 1) for k in range(classes)],
                                numeric_mode="identical")
    return model.fit(X, y, **fit_kw), X


@pytest.mark.parametrize("classes", [2, 3])
def test_ova_save_load_keeps_identical_mode(classes, tmp_path):
    model, X = _ova(classes, sample_weight=np.arange(1, 31, dtype=np.float32) / 2)
    raw, probability = np.asarray(model.predict(X)), np.asarray(model.predict_proba(X))
    assert raw.dtype == probability.dtype == np.float32
    path = tmp_path / "ova"
    model.save(path)
    restored = ml.GradientBoosting.load(path)
    assert restored.get_params()["loss"] == "MultiClassOneVsAll"
    assert restored.get_params()["numeric_mode"] == "identical"
    again = np.asarray(restored.predict_proba(X))
    assert again.shape[1] == classes
    np.testing.assert_array_equal(np.asarray(restored.predict(X)).view(np.uint32), raw.view(np.uint32))
    np.testing.assert_array_equal(again.view(np.uint32), probability.view(np.uint32))


@pytest.mark.parametrize("labels", [[-1, 0, 1], [0, 0.5, 1], [0, np.nan, 1], [0, np.inf, 1], [0, 0, 0]])
def test_unsafe_ova_labels_refused(labels):
    model = ml.GradientBoosting(loss="MultiClassOneVsAll", class_weights=[1, 2])
    with pytest.raises(ValueError, match="class"):
        model.fit(np.zeros((3, 2), np.float32), labels)


@pytest.mark.parametrize("policy", ["Depthwise", "Lossguide"])
def test_ova_remains_symmetric_only(policy):
    with pytest.raises(NotImplementedError, match="optimization scheme"):
        ml.GradientBoosting(loss="MultiClassOneVsAll", grow_policy=policy).fit(
            np.zeros((4, 2), np.float32), np.array([0, 1, 0, 1]))
