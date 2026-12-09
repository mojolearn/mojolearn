# SPDX-License-Identifier: Apache-2.0
"""TargetEncoder's `cv` forms and chi2's refusal class at the Python boundary: what the old package's tests asserted
and no current test does (audit parity-tests E, chunk 4, 2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/
test_native_prep_scores_door.py `test_target_encoder_splitters`, `test_chi2_negative_refusal` and
test_native_prep_no_callbacks.py `test_target_encoder_never_calls_the_splitter_split_method`).

A Mojolearn splitter, its folds as a list of array pairs and the same folds as a tuple of list pairs give the same
words; a foreign splitter is refused without its `split` being called; folds that do not cover every row once, or whose
training rows are not every other row, are refused in the old words and classes. No reference is computed here.

Independent tests, no shared state (pytest -n <cores>)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402


def _fixtures():
    rng = np.random.default_rng(3)
    X = rng.random((300, 7), dtype=np.float32)
    Xb = rng.integers(0, 6, (300, 7)).astype(np.float32)
    y3 = rng.integers(0, 3, 300)
    yr = (2 * X[:, 0] + rng.random(300)).astype(np.float32)
    return X, Xb, y3, yr


def test_target_encoder_splitter_and_explicit_folds_agree():
    _, Xb, _, yr = _fixtures()
    pairs = list(ml.KFold(4).split(Xb, yr))
    assert len(pairs) == 4
    a = np.asarray(ml.TargetEncoder(cv=ml.KFold(4)).fit_transform(Xb, yr))
    b = np.asarray(ml.TargetEncoder(cv=pairs).fit_transform(Xb, yr))
    c = np.asarray(ml.TargetEncoder(cv=tuple((list(map(int, tr)), list(map(int, te))) for tr, te in pairs))
                   .fit_transform(Xb, yr))
    assert a.shape == (Xb.shape[0], Xb.shape[1])
    assert a.tobytes() == b.tobytes() == c.tobytes()


def test_target_encoder_class_target_with_a_splitter_and_its_folds():
    rng = np.random.default_rng(7)
    X = rng.integers(0, 4, (200, 2)).astype(np.int64)
    y = (X[:, 0] + rng.random(200) > 2).astype(np.int64)
    out = np.asarray(ml.TargetEncoder(cv=ml.KFold(4), smooth=2.0).fit_transform(X, y))
    pairs = list(ml.KFold(4).split(X, y))
    assert out.tobytes() == np.asarray(ml.TargetEncoder(cv=pairs, smooth=2.0).fit_transform(X, y)).tobytes()


def test_target_encoder_refuses_a_foreign_splitter_without_calling_it():
    _, Xb, _, yr = _fixtures()
    pairs = list(ml.KFold(4).split(Xb, yr))
    calls = []

    class Splits:
        def split(self, X, y=None):
            calls.append(1)
            yield from pairs

    Splits.__module__ = "user_splitters"
    with pytest.raises(TypeError, match="Splits"):
        ml.TargetEncoder(cv=Splits()).fit_transform(Xb, yr)
    assert calls == []


def test_target_encoder_folds_must_cover_every_row_once():
    _, Xb, _, yr = _fixtures()
    with pytest.raises(ValueError, match="cover each sample index exactly once"):
        ml.TargetEncoder(cv=[(np.arange(150, 300), np.arange(150))]).fit_transform(Xb, yr)


def test_target_encoder_folds_must_train_on_every_other_row():
    _, Xb, _, yr = _fixtures()
    pairs = list(ml.KFold(4).split(Xb, yr))
    bad = [(np.arange(10), te) for _, te in pairs]
    with pytest.raises(NotImplementedError, match="training rows are not every"):
        ml.TargetEncoder(cv=bad).fit_transform(Xb, yr)


def test_chi2_refuses_negative_values():
    X, _, y3, _ = _fixtures()
    with pytest.raises(ValueError, match="Input X must be non-negative"):
        ml.chi2(X - 0.5, y3)
