# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE scvi-2's IDENTITY LANES (2026-11-29): the count samplers of ops.Session (gamma_sample, poisson_sample) and the
# SCVI estimator (autograd/scvi_model.mojo): its fit on Program.fit's EXTRAS instance (the KL warm-up, a validation
# split with early stopping) and its inference methods.
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): no `device=` is passed, so the same lane runs the
# host column and the device column. LIGHT fixtures (AGENTS.md "Verification has light fixtures"): 48 cells of 12
# genes, two batches, a 3-unit latent space, n_hidden 8, three epochs; the samplers on a (4, 6) block whose rates
# reach both Poisson branches (below 10: inversion; 40: PTRS) and both gamma branches (alpha below and above 1).
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace (np, _h, _fit, _hw,
# _batch_decl and `lane` are the harness's; helpers here are prefixed `_scvi_`). Reference OWED (recorded once,
# at the release's one verification). Sabotage arms (tools/identity_lanes/coverage_sabotage.tsv, the scvi-2
# group: autograd/scvi_sabotage.mojo KL and SAMPLE_COUNTER, each on one side) move these lanes on that side.
# Lane scvi-3 adds CSR_ROWS and LN_MEAN (neural-scvi's third fit: its CSR minibatches and its ln latent mean).


def _scvi_counts():
    lam = _hw((48, 12), "scvi:lam", 0.2, 6.0)
    X = np.asarray(np.floor(lam * _hw((48, 12), "scvi:u", 0.0, 2.0)), np.float32)
    X[0, :] = 0.0  # a cell of zeros, and a large count: the zero-inflated likelihood's both branches
    X[1, 0] = 150.0
    batch = (np.arange(48) % 2).astype(np.int32)
    return X, batch


class _ScviCsr:
    """lane scvi-3: the fixture's counts as a CSR container (indptr, indices, data, shape, format), no SciPy."""
    format = "csr"

    def __init__(self, dense):
        rows, cols = np.nonzero(dense)
        self.shape = dense.shape
        self.indptr = np.searchsorted(rows, np.arange(dense.shape[0] + 1)).astype(np.int64)
        self.indices = cols.astype(np.int32)
        self.data = dense[rows, cols].astype(np.float32)


@lane("ops-count-samplers")
def _(ml, X_, yc, yr, Xh=None):
    """ops.Session gamma_sample and poisson_sample on (4, 6) blocks at two counters: concentrations 0.4 and 3.0
    (the boost and the plain method), rates 0.5, 4.0 (inversion) and 40.0 (PTRS)."""
    parts = {}
    alpha = np.array([[0.4, 3.0, 0.4, 3.0, 1.0, 7.5]] * 4, np.float32)
    rate = np.array([[0.5, 4.0, 40.0, 0.5, 4.0, 40.0]] * 4, np.float32)
    with ml.ops.Session(numeric_mode="identical") as s:
        a = s.tensor(alpha)
        r = s.tensor(rate)
        parts["gamma"] = _h(np.asarray(s.numpy(s.gamma_sample(a, r, seed=11, counter=0))),
                            np.asarray(s.numpy(s.gamma_sample(a, r, seed=11, counter=2))))
        parts["poisson"] = _h(np.asarray(s.numpy(s.poisson_sample(r, seed=11, counter=0))),
                              np.asarray(s.numpy(s.poisson_sample(r, seed=11, counter=5))))
    return _fit(parts)


@lane("neural-scvi")
def _(ml, X_, yc, yr, Xh=None):
    """SCVI (zinb, gene dispersion, batch norm) fit for three epochs with a KL warm-up over two epochs, a 25 %
    validation split and early stopping (patience 1), then its latent mean, normalized expression of batch 1,
    posterior predictive sample and ELBO; a second fit with dispersion 'gene-batch', nb, layer norm and the
    library as a latent variable (its per-batch prior). Parts: the curves and fitted vector of each fit, and each
    method's output. Lane scvi-3: a third fit on the counts as CSR (logistic-normal latent space, latent library,
    validation every epoch) with its ln latent mean, posterior distribution and gene / batch subsets."""
    X, batch = _scvi_counts()
    parts = {}
    m = ml.SCVI(n_hidden=8, n_latent=3, max_epochs=3, batch_size=16, train_size=0.75, early_stopping=True,
                early_stopping_patience=1, n_epochs_kl_warmup=2, random_state=4)
    m.fit(X, batch)
    parts["fit"] = _h(np.asarray(m.loss_curve_, np.float32), np.asarray(m.validation_curve_, np.float32),
                      np.asarray(m.params_, np.float32))
    parts["latent"] = _h(np.asarray(m.get_latent_representation(X, batch)))
    parts["normalized"] = _h(np.asarray(m.get_normalized_expression(X, batch, transform_batch=1, n_samples=2)))
    parts["predictive"] = _h(np.asarray(m.posterior_predictive_sample(X, batch, n_samples=2)))
    parts["elbo"] = _h(np.asarray([m.get_elbo(X, batch)], np.float32))
    # lane ref-gaps-1: get_marginal_ll, each cell's estimate (16 samples, 4 per pass: one replay over 4 x the rows)
    parts["marginal"] = _h(np.asarray(m.get_marginal_ll(X, batch, n_mc_samples=16, n_mc_samples_per_pass=4,
                                                        return_mean=False), np.float32))
    # lane audit-verify (2026-11-29): the two public methods no part reached, the reconstruction term (its own native
    # operation) and the state round trip (the restored model's latent mean)
    parts["recon"] = _h(np.asarray(m.get_reconstruction_error(X, batch)["reconstruction_loss"], np.float32).reshape(-1))
    parts["state"] = _h(np.asarray(ml.SCVI().set_state(m.get_state()).get_latent_representation(X, batch)))
    m2 = ml.SCVI(n_hidden=8, n_latent=3, max_epochs=2, batch_size=16, dispersion="gene-batch",
                 gene_likelihood="nb", use_batch_norm="none", use_layer_norm="both", use_observed_lib_size=False,
                 n_epochs_kl_warmup=None, n_steps_kl_warmup=3, random_state=4)
    m2.fit(X, batch)
    parts["fit2"] = _h(np.asarray(m2.loss_curve_, np.float32), np.asarray(m2.params_, np.float32))
    # lane verify-endpoints-1: fit_transform (its own native operation, 6), which no part called: one epoch, the
    # posterior mean it returns and the fitted vector
    m4 = ml.SCVI(n_hidden=8, n_latent=3, max_epochs=1, batch_size=16, random_state=4)
    parts["fit_transform"] = _h(np.asarray(m4.fit_transform(X, batch)), np.asarray(m4.params_, np.float32))
    # lane scvi-3: a CSR fit (int64 offsets, int32 columns) with a logistic-normal latent space, the library as a
    # latent variable and a validation pass every epoch (every minibatch, held-out minibatch and inference chunk
    # densified on the device), then its latent mean (64 draws in one launch), the posterior mean and variance,
    # and gene_list / transform-batch-list outputs (samples last for the predictive sample)
    S = _ScviCsr(X)
    m3 = ml.SCVI(n_hidden=8, n_latent=3, max_epochs=2, batch_size=16, latent_distribution="ln",
                 use_observed_lib_size=False, train_size=0.75, check_val_every_n_epoch=1, random_state=5)
    m3.fit(S, batch)
    parts["fit3_csr"] = _h(np.asarray(m3.loss_curve_, np.float32), np.asarray(m3.validation_curve_, np.float32),
                           np.asarray(m3.params_, np.float32))
    parts["ln_mean"] = _h(np.asarray(m3.get_latent_representation(S, batch, mc_samples=64, batch_size=20)))
    parts["dist"] = _h(*[np.asarray(a) for a in m3.get_latent_representation(S, batch, return_dist=True)])
    parts["subset"] = _h(np.asarray(m3.get_normalized_expression(S, batch, transform_batch=[0, 1],
                                                                 gene_list=[1, 5, 11], n_samples=2)),
                         np.asarray(m3.posterior_predictive_sample(S, batch, n_samples=3, gene_list=[0, 7])))
    return _fit(parts)


_batch_decl("n/a:training-step (the fixture hashes a seeded optimizer update and seeded draws)",
            "ops-count-samplers", "neural-scvi")
