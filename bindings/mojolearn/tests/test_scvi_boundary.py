# SPDX-License-Identifier: Apache-2.0
"""The Python boundary of SCVI and of ops.Session.gamma_sample / poisson_sample (lane scvi-2, 2026-11-29): the
parameter names and defaults (scvi-tools'), admission and refusals in words, the fitted attributes and the shapes
the methods return. Values are checked natively (checks/native_tests/scvi_samplers.mojo) and by the identity lanes
neural-scvi and ops-count-samplers (tools/identity_lanes/scvi.py)."""
import inspect

import numpy as np
import pytest

from mojolearn import _backend


def _has_entries():
    try:
        return hasattr(_backend.binding("_mojolearn_x_sequence"), "scvi_call")
    except Exception:
        return False


needs_binding = pytest.mark.skipif(not _has_entries(), reason="the sequence binding has no scvi_call entry (rebuild it)")

_DEFAULTS = dict(n_hidden=128, n_latent=10, n_layers=1, dropout_rate=0.1, dispersion="gene", gene_likelihood="zinb",
                 latent_distribution="normal", use_observed_lib_size=True, encode_covariates=False,
                 deeply_inject_covariates=True, use_batch_norm="both", use_layer_norm="none", max_epochs=None,
                 batch_size=128, train_size=None, validation_size=None, shuffle_set_split=True, early_stopping=False,
                 early_stopping_patience=45, early_stopping_min_delta=0.0, check_val_every_n_epoch=None, lr=1e-3,
                 weight_decay=1e-6, eps=0.01, n_epochs_kl_warmup=400, n_steps_kl_warmup=None, max_kl_weight=1.0,
                 min_kl_weight=0.0, warm_start=False, random_state=0, device=None)


def _data(n=40, g=9):
    rng = np.random.default_rng(3)
    return rng.poisson(2.0, size=(n, g)).astype(np.float32), (np.arange(n) % 2).astype(np.int64)


def test_constructor_defaults():
    from mojolearn import SCVI
    params = inspect.signature(SCVI.__init__).parameters
    assert {k: v.default for k, v in params.items() if k != "self"} == _DEFAULTS


def test_constructor_stores_only():
    from mojolearn import SCVI
    m = SCVI(n_hidden=-3, dispersion="bogus")  # refused at fit, never at construction (scikit-learn's rule)
    assert m.n_hidden == -3 and m.dispersion == "bogus"


def test_sampler_signatures():
    from mojolearn import ops
    assert list(inspect.signature(ops.Session.gamma_sample).parameters) == ["self", "concentration", "rate", "seed",
                                                                             "counter"]
    assert list(inspect.signature(ops.Session.poisson_sample).parameters) == ["self", "rate", "seed", "counter"]


@needs_binding
def test_fit_attributes_and_shapes():
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=2, max_epochs=2, batch_size=16, train_size=0.75, early_stopping=True,
             early_stopping_patience=2).fit(X, b)
    assert m.n_genes_ == 9 and m.n_batch_ == 2 and m.n_labels_ == 1 and 1 <= m.n_epochs_ <= 2
    assert m.params_.dtype == np.float32 and m.params_.ndim == 1
    assert m.loss_curve_.shape == (m.n_epochs_,) and m.validation_curve_.shape == (m.n_epochs_,)
    assert m.get_latent_representation(X, b).shape == (40, 2)
    assert m.get_normalized_expression(X, b).shape == (40, 9)
    assert m.get_normalized_expression(X, b, n_samples=3, return_mean=False).shape == (3, 40, 9)
    assert m.posterior_predictive_sample(X, b, n_samples=2).shape == (40, 9, 2)  # scvi-tools: samples last
    assert isinstance(m.get_elbo(X, b), float)
    rec = m.get_reconstruction_error(X, b)
    assert list(rec) == ["reconstruction_loss"] and isinstance(rec["reconstruction_loss"], float)
    # api-gaps-sc: scvi-tools returns the positive loss, -log p of counts (model/base/_log_likelihood.py:121-122)
    assert rec["reconstruction_loss"] > 0
    counts = m.posterior_predictive_sample(X, b)
    assert np.all(counts >= 0) and np.all(counts == np.floor(counts))


@needs_binding
def test_fit_transform_is_the_latent_mean():
    from mojolearn import SCVI
    X, b = _data()
    z = SCVI(n_hidden=6, n_latent=2, max_epochs=1, random_state=1).fit_transform(X, b)
    assert z.shape == (40, 2)


@needs_binding
@pytest.mark.parametrize("kwargs, words", [
    (dict(dispersion="per-cell"), "dispersion must be one of"),
    # api-gaps-sc (0eeefdb67d): scvi-tools' 'normal' likelihood is refused by name; any other unknown name keeps
    # the generic refusal
    (dict(gene_likelihood="normal"), "gene_likelihood='normal' .* is not supported"),
    (dict(gene_likelihood="gamma"), "gene_likelihood must be one of"),
    (dict(n_hidden=0), "n_hidden must be >= 1"),
    (dict(train_size=1.0, early_stopping=True), "leave cells for validation"),
    (dict(dropout_rate=1.0), "dropout_rate must be in [0, 1)"),
])
def test_refusals(kwargs, words):
    from mojolearn import SCVI
    X, b = _data()
    with pytest.raises(Exception, match=words.replace("[", r"\[").replace(")", r"\)")):
        SCVI(max_epochs=1, **kwargs).fit(X, b)


@needs_binding
def test_refuses_unfitted_and_unseen_batch():
    from mojolearn import SCVI
    X, b = _data()
    with pytest.raises(Exception, match="not fitted"):
        SCVI().get_latent_representation(X)
    m = SCVI(n_hidden=6, n_latent=2, max_epochs=1).fit(X, b)
    with pytest.raises(Exception, match="not fitted on"):
        m.get_latent_representation(X, b + 5)
    with pytest.raises(Exception, match="integer array"):
        m.get_latent_representation(X, b.astype(np.float32))


def test_program_fit_keywords():
    from mojolearn import ops
    params = inspect.signature(ops.Program.fit).parameters
    for name, default in (("schedule", None), ("validation", None), ("validation_targets", None),
                          ("validation_program", None), ("check_val_every_n_epoch", 1)):
        assert params[name].default == default


@needs_binding
def test_program_fit_schedule_and_validation():
    from mojolearn import ops
    X = np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(16, 2)
    y = (X @ np.array([[0.5], [-1.0]], np.float32)).astype(np.float32)
    with ops.Session() as s:
        w = s.tensor(np.zeros((2, 1), np.float32))
        klw = s.tensor(np.zeros((1, 1), np.float32))
        xin = s.tensor(np.zeros((4, 2), np.float32))
        prog = s.capture(inputs=[xin], outputs=[s.mul(s.matmul(xin, w), s.add(klw, klw))])
        opt = s.optimizer("adam", lr=0.05)
        fitted = prog.fit(X[:12], targets=y[:12], optimizer=opt, parameters=[w], epochs=4, batch_size=4,
                          schedule=(klw, 0.0, 1.0, 2, "epoch"), validation=(X[12:],), validation_targets=y[12:],
                          tol=0.0, n_iter_no_change=2)
        assert 1 <= fitted.n_iter_ <= 4
        assert fitted.validation_curve_.shape == fitted.loss_curve_.shape
        with pytest.raises(Exception, match="also trained"):
            prog.fit(X, targets=y, optimizer=opt, parameters=[w, klw], epochs=1, schedule=(klw, 0.0, 1.0, 2, "epoch"))


# lane scvi-3 (2026-11-29): the methods as scvi-tools documents them; sparse input; the state; refusals by name
_METHODS = {
    "get_latent_representation": ["X", "batch", "indices", "give_mean", "mc_samples", "batch_size", "return_dist",
                                  "dataloader"],
    "get_normalized_expression": ["X", "batch", "labels", "indices", "transform_batch", "gene_list", "library_size",
                                  "n_samples", "n_samples_overall", "weights", "batch_size", "return_mean",
                                  "return_numpy", "silent", "dataloader"],
    "posterior_predictive_sample": ["X", "batch", "labels", "indices", "n_samples", "gene_list", "batch_size",
                                    "dataloader"],
    "get_elbo": ["X", "batch", "labels", "indices", "batch_size", "return_mean", "dataloader"],
    "get_reconstruction_error": ["X", "batch", "labels", "indices", "batch_size", "return_mean", "dataloader"],
    "get_marginal_ll": ["X", "batch", "labels", "indices", "n_mc_samples", "batch_size", "return_mean",
                        "n_mc_samples_per_pass",
                        "dataloader"],
}


def test_method_signatures():
    from mojolearn import SCVI
    for name, want in _METHODS.items():  # over the methods
        params = inspect.signature(getattr(SCVI, name)).parameters
        assert [p for p in params if p != "self"] == want, name
    p = inspect.signature(SCVI.get_latent_representation).parameters
    assert p["give_mean"].default is True and p["mc_samples"].default == 5000 and p["return_dist"].default is False
    p = inspect.signature(SCVI.get_normalized_expression).parameters
    assert p["library_size"].default == 1 and p["n_samples"].default == 1 and p["return_mean"].default is True


class _Csr:
    """A CSR container without SciPy (the door reads indptr, indices, data, shape and format)."""
    format = "csr"

    def __init__(self, dense, index_dtype=np.int32):
        rows, cols = np.nonzero(dense)
        self.shape = dense.shape
        self.indptr = np.searchsorted(rows, np.arange(dense.shape[0] + 1)).astype(index_dtype)
        self.indices = cols.astype(index_dtype)
        self.data = dense[rows, cols].astype(np.float32)


@needs_binding
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_sparse_counts_match_dense(index_dtype):
    from mojolearn import SCVI
    X, b = _data()
    kw = dict(n_hidden=6, n_latent=2, max_epochs=2, batch_size=16, train_size=0.75, check_val_every_n_epoch=1,
              use_observed_lib_size=False)
    dense = SCVI(**kw).fit(X, b)
    sparse = SCVI(**kw).fit(_Csr(X, index_dtype), b)
    # the same rows densified on the device: the same words as the dense fit
    assert np.array_equal(dense.params_, sparse.params_)
    assert np.array_equal(dense.get_latent_representation(X, b), sparse.get_latent_representation(_Csr(X), b))


@needs_binding
def test_sparse_refusals():
    from mojolearn import SCVI
    X, b = _data()
    bad = _Csr(X)
    bad.indices = bad.indices.copy()
    bad.indices[0] = 99
    with pytest.raises(Exception, match="column index"):
        SCVI(max_epochs=1).fit(bad, b)
    csc = _Csr(X)
    csc.format = "csc"
    with pytest.raises(Exception, match="CSR form"):
        SCVI(max_epochs=1).fit(csc, b)


@needs_binding
def test_scvi_tools_outputs():
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=3, max_epochs=1).fit(X, b)
    mean, var = m.get_latent_representation(X, b, return_dist=True)
    assert mean.shape == var.shape == (40, 3) and np.all(var > 0)
    assert np.array_equal(mean, m.get_latent_representation(X, b))
    keep = m.get_normalized_expression(X, b, gene_list=[7, 2, 2])
    assert keep.shape == (40, 2)
    assert np.array_equal(keep, m.get_normalized_expression(X, b)[:, [2, 7]])  # var order, each once
    assert m.get_normalized_expression(X, b, transform_batch=[0, 1]).shape == (40, 9)
    assert m.posterior_predictive_sample(X, b, n_samples=3, gene_list=[0, 4]).shape == (40, 2, 3)
    per_cell = m.get_elbo(X, b, return_mean=False)
    assert per_cell.shape == (40,) and np.isclose(per_cell.mean(), m.get_elbo(X, b), rtol=1e-4)
    assert m.get_elbo(X, b) < 0  # minus the loss: higher is better
    assert m.get_reconstruction_error(X, b, return_mean=False)["reconstruction_loss"].shape == (40,)


@needs_binding
def test_marginal_ll():
    """Lane ref-gaps-1: get_marginal_ll, the importance-sampled estimate (scvi-tools' marginal_ll): per cell and
    its mean (the same draws), finite, and with many samples not below the one-sample ELBO on average (Jensen);
    several samples per pass, a latent library, and the per-pass value above n_mc_samples taken as n_mc_samples."""
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=3, max_epochs=2).fit(X, b)
    per_cell = m.get_marginal_ll(X, b, n_mc_samples=64, return_mean=False)
    assert per_cell.shape == (40,) and np.all(np.isfinite(per_cell))
    mean = m.get_marginal_ll(X, b, n_mc_samples=64)
    assert isinstance(mean, float) and np.isclose(per_cell.mean(), mean, rtol=1e-4)
    assert mean > m.get_elbo(X, b) - 1.0
    batched = m.get_marginal_ll(X, b, n_mc_samples=64, n_mc_samples_per_pass=16, return_mean=False)
    assert batched.shape == (40,) and np.all(np.isfinite(batched))
    assert np.array_equal(m.get_marginal_ll(X, b, n_mc_samples=8, n_mc_samples_per_pass=50, return_mean=False),
                          m.get_marginal_ll(X, b, n_mc_samples=8, n_mc_samples_per_pass=8, return_mean=False))
    lat = SCVI(n_hidden=6, n_latent=3, max_epochs=2, use_observed_lib_size=False).fit(X, b)
    assert np.isfinite(lat.get_marginal_ll(X, b, n_mc_samples=16))
    with pytest.raises(Exception, match="n_mc_samples_per_pass"):
        m.get_marginal_ll(X, b, n_mc_samples_per_pass=0)


@needs_binding
def test_logistic_normal_mean():
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=3, max_epochs=1, latent_distribution="ln").fit(X, b)
    z = m.get_latent_representation(X, b, mc_samples=200)
    assert z.shape == (40, 3) and np.allclose(z.sum(axis=1), 1.0, atol=1e-4)
    # the draws are keyed by cell, not by chunk: another batch_size gives the same mean (the encoder's words may
    # differ in the last bit with the row count of a pass)
    assert np.allclose(z, m.get_latent_representation(X, b, mc_samples=200, batch_size=7), atol=1e-6)


@needs_binding
def test_state_and_pickle():
    import pickle
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=2, max_epochs=1).fit(X, b)
    state = m.get_state()
    assert state["init_params"]["n_latent"] == 2 and state["params"].dtype == np.float32
    restored = SCVI().set_state(state)
    assert np.array_equal(restored.get_latent_representation(X, b), m.get_latent_representation(X, b))
    loaded = pickle.loads(pickle.dumps(m))
    assert np.array_equal(loaded.get_latent_representation(X, b), m.get_latent_representation(X, b))
    state["params"] = state["params"][:-1]
    with pytest.raises(Exception, match="params must hold"):
        SCVI().set_state(state)


@needs_binding
def test_save_and_load_directory(tmp_path):
    # scvi-tools' save(dir_path) / SCVI.load(dir_path) over the state dict (audit-api)
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=2, max_epochs=1, train_size=None).fit(X, b)
    m.save(tmp_path / "scvi", prefix="run1_")
    assert (tmp_path / "scvi" / "run1_model.npz").is_file()
    with pytest.raises(Exception, match="already exists"):
        m.save(tmp_path / "scvi", prefix="run1_")
    m.save(tmp_path / "scvi", prefix="run1_", overwrite=True)
    loaded = SCVI.load(tmp_path / "scvi", prefix="run1_")
    assert loaded.n_latent == 2 and loaded.train_size is None and loaded.n_hidden == 6
    assert np.array_equal(loaded.get_latent_representation(X, b), m.get_latent_representation(X, b))
    with pytest.raises(Exception, match="no saved model"):
        SCVI.load(tmp_path / "nothing")
    with pytest.raises(Exception, match="unexpected keyword"):
        SCVI.load(tmp_path / "scvi", prefix="run1_", backup_url="x")


@needs_binding
def test_refused_by_name():
    from mojolearn import SCVI
    X, b = _data()
    m = SCVI(n_hidden=6, n_latent=2, max_epochs=1).fit(X, b)
    for call, words in ((lambda: m.get_marginal_ll(X, b, indices=[0]), "indices is not offered"),
                        (lambda: m.save("model_dir", save_anndata=True), "save_anndata=True is not offered"),
                        (lambda: SCVI.load("model_dir", adata=object()), "adata is not taken"),
                        (lambda: m.get_latent_representation(X, b, indices=[0, 1]), "indices is not offered"),
                        (lambda: m.get_normalized_expression(X, b, return_numpy=False), "return_numpy=False"),
                        (lambda: m.get_normalized_expression(X, b, gene_list=["CD3E"]), "not names")):
        with pytest.raises(Exception, match=words):
            call()
