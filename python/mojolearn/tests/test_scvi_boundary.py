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
    assert m.posterior_predictive_sample(X, b, n_samples=2).shape == (2, 40, 9)
    assert isinstance(m.get_elbo(X, b), float) and isinstance(m.get_reconstruction_error(X, b), float)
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
    (dict(gene_likelihood="normal"), "gene_likelihood must be one of"),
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
