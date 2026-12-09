# SPDX-License-Identifier: Apache-2.0
"""The streamed fits at the Python boundary: Sequential.fit(source=, steps=) and the recurrent estimators'
fit(source=) / partial_fit(source=, steps=), what the old package's bindings/mojolearn/tests/
test_stream_fits_boundary.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E,
chunk 7): the refusals in the user's words with their classes, the returned fields, classes_ from class indices,
resumes through a checkpoint file or pickling equal to the uninterrupted run, and step-by-step loops equal to one call.

The numerics (resumed words, class and sample weights, h_0, 'balanced', early stopping and its resumed monitor,
restore_best, sequential validation) are the native check src/checks/native_tests/stream_fits.mojo (units 0 to 4).
No expected value is computed with NumPy: NumPy only writes the shards and inputs; expected values are literals,
equalities of two fits, or the invariants the old test asserted. PARALLEL PLAN: every test is independent and writes
only under its own tmp_path (`pytest -n <cores>`)."""
import os
import pickle

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

ops = ml.ops
F = 2
LENGTHS = ((1, 3, 2, 4), (2, 1, 3))
LONGEST = 4


def _write(root, k, lengths, steps, targets):
    np.save(os.path.join(root, f"p{k}.steps.npy"), np.ascontiguousarray(steps, np.float32))
    offsets = [0]
    for n in lengths:  # driver-loop: over a shard's records (layout of the offsets)
        offsets.append(offsets[-1] + n)
    np.save(os.path.join(root, f"p{k}.offsets.npy"), np.asarray(offsets, np.int64))
    np.save(os.path.join(root, f"p{k}.targets.npy"), np.ascontiguousarray(targets, np.float32))


def _index(root, seal):
    lines = ["mojolearn-batch-shards v1"] + [f"shard p{k}" for k in range(len(LENGTHS))]
    with open(os.path.join(root, "index.txt"), "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    if seal:
        assert ops.BatchSource.seal(root) == len(LENGTHS)
    return root


def _shards(root, targets="dense", width=1, seal=True, scale=1.0):
    """Two shards of 7 records (lengths 1 to 4, F = 2) with a target row each: `dense` (width floats), `classes`
    (one class index in [0, 3)) or `steps` (width floats a step, padded to the longest record). Input layout only."""
    os.makedirs(root, exist_ok=True)
    for k, lengths in enumerate(LENGTHS):
        n, total = len(lengths), sum(lengths)
        steps = scale * (np.arange(total * F, dtype=np.float32).reshape(-1, F) % 7 - 3) / 4.0 + k
        if targets == "dense":
            t = (np.arange(n * width, dtype=np.float32).reshape(n, width) % 5) / 5.0
        elif targets == "classes":
            t = (np.arange(n, dtype=np.float32).reshape(n, 1) + k) % 3
        else:
            t = (np.arange(n * width * LONGEST, dtype=np.float32).reshape(n, -1) % 5) / 5.0
        _write(root, k, lengths, steps, t)
    return _index(root, seal)


def _classes_by_step(root):
    """The classes fixture with one class index a step (output='sequence'), padded to the longest record. Its
    valid-step class counts are 8, 5 and 3 (shard 0: 5, 3, 2; shard 1: 3, 2, 1)."""
    os.makedirs(root, exist_ok=True)
    for k, lengths in enumerate(LENGTHS):
        n, total = len(lengths), sum(lengths)
        steps = (np.arange(total * F, dtype=np.float32).reshape(-1, F) % 7 - 3) / 4.0 + k
        t = (np.arange(n * LONGEST, dtype=np.float32).reshape(n, LONGEST) * 5 + k) % 3
        _write(root, k, lengths, steps, t)
    return _index(root, True)


def _source(root, **kw):
    kw = dict(dict(inputs=("steps",), target="targets", shuffle=True, seed=5, bucket_batches=2), **kw)
    return ops.BatchSource(root, 2, **kw)


def _regressor(width=1):
    return (ml.Sequential().gru(3, output="final").flatten().linear(width)
            .compile(loss="mse", optimizer="adam", lr=0.05))


def _gru():
    return ml.GRURegressor(hidden_size=4, output="sequence", learning_rate=0.05, random_state=0)


def _tagger(**kw):
    return ml.GRUClassifier(hidden_size=4, output="sequence", learning_rate=0.05, random_state=0, max_epochs=2, **kw)


def _same(a, b):
    return np.asarray(a).tobytes() == np.asarray(b).tobytes()


def _same_state(a, b):
    """Two state_dicts with the same keys and the same words in every value."""
    if isinstance(a, dict):
        return isinstance(b, dict) and sorted(a) == sorted(b) and all(_same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same_state(x, y) for x, y in zip(a, b))
    if hasattr(a, "__array__") or hasattr(b, "__array__"):
        return _same(a, b)
    return a == b


def _finite(values):
    return all(v == v and abs(v) != float("inf") for v in np.asarray(values, np.float64).reshape(-1).tolist())


def _validation():
    xv = (np.arange(3 * LONGEST * F, dtype=np.float32).reshape(3, LONGEST, F) % 5 - 2) / 3.0
    yv = (np.arange(3 * LONGEST).reshape(3, LONGEST) * 7) % 3
    return xv, yv, np.array([4, 2, 3])


def _sequential_validation():
    xv = (np.arange(3 * LONGEST * F, dtype=np.float32).reshape(3, LONGEST, F) % 5 - 2) / 3.0
    return xv, np.array([0.2, -0.1, 0.4], np.float32), np.array([4, 2, 3])


# ---------------------------------------------------------------- Sequential

def test_sequential_streamed_fit_sets_the_fitted_fields(tmp_path):
    src = _source(_shards(str(tmp_path)))
    m = _regressor().fit(source=src, epochs=2)
    assert m.n_iter_ == 2 and len(m.loss_curve_) == 2 and _finite(m.loss_curve_)
    assert m.n_features_in_ == LONGEST * F and m.optimizer_w_ is None
    assert src.state_dict()["epoch"] == 1 and src.state_dict()["consumed"] == src.n_batches
    assert np.asarray(m.predict(np.zeros((3, LONGEST, F), np.float32), lengths=np.array([1, 2, 4]))).shape == (3,)


def test_sequential_streamed_resume_equals_the_uninterrupted_fit(tmp_path):
    root = _shards(str(tmp_path / "s"))
    whole = _regressor().fit(source=_source(root), epochs=2)
    part = _regressor().fit(source=_source(root), epochs=2, steps=3)
    path = str(tmp_path / "m.ckpt")
    part.save_checkpoint(path)
    back = ml.Sequential.from_checkpoint(path)
    back.fit(source=_source(root), epochs=2, steps=5, resume=True)
    for name in ("params_", "optimizer_m_", "optimizer_v_"):  # driver-loop: over three fitted fields
        assert _same(getattr(back, name), getattr(whole, name)), name


def test_sequential_streamed_classifier_reads_class_indices(tmp_path):
    src = _source(_shards(str(tmp_path), targets="classes"))
    m = (ml.Sequential().gru(3, output="final").flatten().linear(3)
         .compile(loss="cross_entropy", optimizer="adam", lr=0.05).fit(source=src, epochs=1))
    assert list(np.asarray(m.classes_).tolist()) == [0, 1, 2]


@pytest.mark.parametrize("kw, words", [
    (dict(batch_size=4), "no batch_size or shuffle"),
    (dict(lengths=np.ones(7)), "no lengths or target_lengths"),
    (dict(restore_best_weights=True), "restore_best_weights requires validation_data"),
    (dict(validation_data=(np.zeros((2, 4, 2), np.float32), np.zeros(2, np.float32))), "takes \\(X, y, lengths\\)"),
])
def test_sequential_streamed_refusals(tmp_path, kw, words):
    src = _source(_shards(str(tmp_path)))
    with pytest.raises((TypeError, ValueError), match=words):
        _regressor().fit(source=src, **kw)


def test_sequential_source_with_arrays_or_other_fields_is_refused(tmp_path):
    root = _shards(str(tmp_path))
    with pytest.raises(TypeError, match="no X or y"):
        _regressor().fit(np.zeros((7, 4, 2), np.float32), np.zeros(7, np.float32), source=_source(root))
    with pytest.raises(ValueError, match="inputs=\\('steps',\\)"):
        _regressor().fit(source=_source(root, inputs=("steps", "lengths")))
    with pytest.raises(ValueError, match="outputs"):
        _regressor(width=2).fit(source=_source(root))


def test_sequential_resume_on_other_data_or_unsealed_shards_is_refused(tmp_path):
    root = _shards(str(tmp_path / "a"))
    m = _regressor().fit(source=_source(root), epochs=1, steps=2)
    twin = _shards(str(tmp_path / "b"), scale=2.0)
    with pytest.raises(ValueError, match="not the data the checkpoint was saved with"):
        m.fit(source=_source(twin), epochs=1, resume=True)
    loose = _shards(str(tmp_path / "c"), seal=False)
    with pytest.raises(ValueError, match="records no content digest"):
        m.fit(source=_source(loose), epochs=1, resume=True)


def test_sequential_streamed_validation_and_restore_best(tmp_path):
    root = _shards(str(tmp_path))
    plain = _regressor().fit(source=_source(root), epochs=3)
    seen = _regressor().fit(source=_source(root), epochs=3, validation_data=_sequential_validation())
    assert _same(seen.params_, plain.params_)
    assert seen.epochs_run_ == 3 and _finite(seen.validation_loss_curve_)
    kept = _regressor().fit(source=_source(root), epochs=3, validation_data=_sequential_validation(),
                            restore_best_weights=True)
    reference = _regressor().fit(source=_source(root), epochs=int(kept.best_epoch_))
    assert _same(kept.params_, reference.params_)


def test_sequential_streamed_monitors_need_validation(tmp_path):
    root = _shards(str(tmp_path))
    early = (ml.Sequential().gru(3, output="final").flatten().linear(1)
             .compile(loss="mse", optimizer="adam", lr=0.05, n_iter_no_change=2))
    with pytest.raises(ValueError, match="monitors validation_data"):
        early.fit(source=_source(root), epochs=2)


def test_sequential_streamed_nll_reads_class_indices(tmp_path):
    root = _shards(str(tmp_path), targets="classes")
    m = (ml.Sequential().gru(3, output="final").flatten().linear(3).log_softmax()
         .compile(loss="nll", optimizer="adam", lr=0.05).fit(source=_source(root), epochs=2))
    assert list(np.asarray(m.classes_).tolist()) == [0, 1, 2] and _finite(m.loss_curve_)


# ---------------------------------------------------------------- the recurrent estimators

def test_recurrent_partial_fit_resume_after_pickling_equals_the_uninterrupted_run(tmp_path):
    root = _shards(str(tmp_path), targets="steps")
    whole = _gru().partial_fit(source=_source(root), steps=8)
    part = _gru().partial_fit(source=_source(root), steps=3)
    back = pickle.loads(pickle.dumps(part))
    back.partial_fit(source=_source(root), steps=5)
    assert _same(back.params_, whole.params_)
    assert _same_state(back.state_dict(), whole.state_dict())  # the optimizer state with the parameters
    assert len(whole.loss_curve_) == 8 and whole.n_iter_ == 8 and back.n_iter_ == 8


def test_recurrent_streamed_fit_and_refusals(tmp_path):
    root = _shards(str(tmp_path), targets="steps")
    est = ml.GRURegressor(hidden_size=4, output="sequence", max_epochs=2).fit(source=_source(root))
    assert len(est.loss_curve_) == 2 * _source(root).n_batches and est.n_timesteps_ == LONGEST
    with pytest.raises(TypeError, match="no lengths"):
        _gru().fit(source=_source(root), lengths=np.ones(7))
    with pytest.raises(ValueError, match="one weight a record of the source"):
        _gru().fit(source=_source(root), sample_weight=np.ones(6, np.float32))
    with pytest.raises(ValueError, match="h_0 must have shape"):
        _gru().fit(source=_source(root), h_0=np.zeros((1, 6, 4), np.float32))
    with pytest.raises(ValueError, match="early_stopping needs validation_data"):
        ml.GRURegressor(hidden_size=4, output="sequence", early_stopping=True).fit(source=_source(root))
    with pytest.raises(ValueError, match="one class index a record"):
        ml.GRUClassifier(hidden_size=4).fit(source=_source(root))


def test_recurrent_streamed_classifier_classes_are_the_indices(tmp_path):
    root = _shards(str(tmp_path), targets="classes")
    est = ml.GRUClassifier(hidden_size=4, max_epochs=1).fit(source=_source(root))
    assert list(np.asarray(est.classes_).tolist()) == [0, 1, 2] and est.n_outputs_ == 3


def test_recurrent_streamed_class_weights_per_step(tmp_path):
    root = _classes_by_step(str(tmp_path))
    plain = _tagger().fit(source=_source(root))
    ones = _tagger(class_weight={0: 1.0, 1: 1.0, 2: 1.0}).fit(source=_source(root))
    assert _same(ones.params_, plain.params_)
    weighted = _tagger(class_weight={0: 1.0, 1: 3.0, 2: 0.5}).fit(source=_source(root))
    assert not _same(weighted.params_, plain.params_)
    assert _finite(weighted.loss_curve_)
    with pytest.raises(ValueError, match="class_weight is for classifiers"):
        ml.GRURegressor(hidden_size=4, class_weight={0: 2.0}).fit(source=_source(_shards(str(tmp_path / "r"))))


def test_recurrent_streamed_validation_per_epoch(tmp_path):
    root = _classes_by_step(str(tmp_path))
    xv, yv, lv = _validation()
    plain = _tagger().fit(source=_source(root))
    seen = _tagger().fit(source=_source(root), validation_data=(xv, yv, lv), restore_best=False)
    assert _same(seen.params_, plain.params_)
    losses = np.asarray(seen.validation_loss_, np.float64).reshape(-1).tolist()
    assert len(losses) == 2 and _finite(losses)
    assert seen.best_epoch_ == 1 + losses.index(min(losses))
    with pytest.raises(ValueError, match="needs the validation sequences' lengths"):
        _tagger().fit(source=_source(root), validation_data=(xv, yv))
    with pytest.raises(ValueError, match="padded to the source's max_length"):
        _tagger().fit(source=_source(root), validation_data=(xv[:, :3], yv[:, :3], np.array([3, 2, 3])))


def test_recurrent_streamed_balanced_is_the_counted_dict(tmp_path):
    root = _classes_by_step(str(tmp_path))
    # 'balanced' is n / (classes * count) over the valid steps: 16 steps, counts 8, 5, 3 (_classes_by_step)
    weights = {0: float(np.float32(16.0 / 24.0)), 1: float(np.float32(16.0 / 15.0)), 2: float(np.float32(16.0 / 9.0))}
    balanced = _tagger(class_weight="balanced").fit(source=_source(root))
    given = _tagger(class_weight=weights).fit(source=_source(root))
    assert _same(balanced.params_, given.params_)


def test_recurrent_streamed_sample_weight_and_h0_per_record(tmp_path):
    root = _classes_by_step(str(tmp_path))
    n = _source(root).n_records
    plain = _tagger().fit(source=_source(root))
    ones = _tagger().fit(source=_source(root), sample_weight=np.ones(n, np.float32))
    assert _same(ones.params_, plain.params_)
    w = (np.arange(n, dtype=np.float32) + 1) / 4
    by_record = _tagger().fit(source=_source(root), sample_weight=w)
    by_step = _tagger().fit(source=_source(root), sample_weight=np.repeat(w[:, None], LONGEST, axis=1))
    assert _same(by_record.params_, by_step.params_)
    assert not _same(by_record.params_, plain.params_)
    h0 = (np.arange(n * 4, dtype=np.float32).reshape(1, n, 4) % 5 - 2) / 4
    started = _tagger().fit(source=_source(root), h_0=h0)
    assert _finite(started.loss_curve_) and not _same(started.params_, plain.params_)


def test_recurrent_streamed_early_stopping_and_restore_best(tmp_path):
    root = _classes_by_step(str(tmp_path))
    nb = _source(root).n_batches
    stopped = _tagger(early_stopping=True, n_iter_no_change=1, tol=1e9).fit(
        source=_source(root), validation_data=_validation(), restore_best=False)
    assert len(stopped.validation_loss_) == 2 and len(stopped.loss_curve_) == 2 * nb
    kept = _tagger().fit(source=_source(root), validation_data=_validation(), restore_best=True)
    reference = ml.GRUClassifier(hidden_size=4, output="sequence", learning_rate=0.05, random_state=0,
                                 max_epochs=int(kept.best_epoch_)).fit(source=_source(root))
    assert _same(kept.params_, reference.params_)


def test_recurrent_streamed_early_stopping_resumed_after_pickling(tmp_path):
    root = _classes_by_step(str(tmp_path))

    def est():
        return _tagger(early_stopping=True, n_iter_no_change=1, tol=1e9)

    whole = est().partial_fit(source=_source(root), steps=12, validation_data=_validation())
    part = est().partial_fit(source=_source(root), steps=3, validation_data=_validation())
    back = pickle.loads(pickle.dumps(part))
    back.partial_fit(source=_source(root), steps=9, validation_data=_validation())
    assert whole.n_iter_ == 8 and back.n_iter_ == 8
    assert _same(back.params_, whole.params_)
    assert _same_state(back.state_dict(), whole.state_dict())  # the monitor with the parameters


def test_streamed_step_loops_equal_one_call(tmp_path):
    """Sequential.fit(source=, steps=1) and partial_fit(source=, steps=1) loops over one source train the words of
    one call of the same steps; a position loaded from outside a fit is then taken (the old package's opened-source
    cache `_owner` is not a public name)."""
    root = _shards(str(tmp_path / "s"))
    whole = _regressor().fit(source=_source(root), epochs=2)
    src = _source(root)
    m = _regressor().fit(source=src, epochs=2, steps=1)
    for _ in range(2 * src.n_batches - 1):  # driver-loop: over the single steps
        m.fit(source=src, epochs=2, steps=1, resume=True)
    for name in ("params_", "optimizer_m_", "optimizer_v_"):  # driver-loop: over three fitted fields
        assert _same(getattr(m, name), getattr(whole, name)), name
    state = src.state_dict()
    src.load_state_dict(dict(state, epoch=0, consumed=0))
    assert src.state_dict()["epoch"] == 0 and src.state_dict()["consumed"] == 0
    root_r = _shards(str(tmp_path / "r"), targets="steps")
    once = _gru().partial_fit(source=_source(root_r), steps=4)
    rsrc = _source(root_r)
    est = _gru()
    for _ in range(4):  # driver-loop: over the single steps
        est.partial_fit(source=rsrc, steps=1)
    assert _same(est.params_, once.params_)
